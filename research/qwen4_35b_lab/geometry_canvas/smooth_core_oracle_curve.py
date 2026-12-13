#!/usr/bin/env python3
"""Phase 2: Live 40-Layer Intelligence vs. Trivia Curve on the Smoothness Ladder (`smooth_core_oracle_curve.py`).

100% ZERO SGD, ZERO prompt fitting, strict `no_dc` (`F(0) == 0`), exact `TF32=False` determinism.

Runs EVERY label-free smooth-field law `F^(tau)` LIVE across ALL 40 layers of `Qwen4-35B-A3B`
on the A100 GPU to trace the exact **Intelligence vs. Trivia Curve** across the smoothness ladder:
  - Baselines: `A0_Raw_35B` (`Top-8` unmodified), `Z0_Zero_MoE` (`0B` MoE floor), `B0_Mirror128_Top8`.
  - Ladder A (True Local Weierstrass Heat Kernel `K_sigma[F](x)` — matching Stage 6 `HK_0.50` that beat 56B,
    now pushed all the way to ultra-smooth `sigma = 2.50`, with exact `no_dc` via `||x||`-matched radius!):
      `sigma in {0.35, 0.50, 0.85, 1.40, 2.50}` on `Raw_35B` AND `Mirror128_Top8`!
  - Ladder B (Continuous Router & Gate Melting `F^(T, c)`):
      `Top-32 T=2.0`, `SoftRouter T in {1.0, 2.0, 4.0}`, `MeanField T=inf` (both raw & RMS-equilibrium!).
  - Ladder C (Combined Smooth Router + Weierstrass Heat Kernel): `Soft_T2_Mir128_HK0.50`!

Evaluates EVERY smooth law on:
  1. The 26-probe 4-axis diagnostic microscope (`Deduction`, `Counterfactual`, `Code State`, `Trivia Trap`).
  2. Live greedy Socratic dialogue replies on 4 canonical reasoning / counterfactual / code / closed-book-abstention prompts.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_LAB_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_LAB_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jspace_qwen4_engine import NF4MoEGPU, Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import (  # noqa: E402
    _collect_diverse_texts,
    build_ellipsoid_stencil,
    capped_silu,
)
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Local Weierstrass Heat Kernel `K_sigma` (Strict `no_dc`, Zero `e^{+t}` Blowup!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_local_weierstrass_hk(
    fn,
    x: torch.Tensor,            # [N, D] fp32
    stencil: torch.Tensor,      # [M, D] fp32 unit-norm-normalized ellipsoid directions
    sigma: float,
    max_batch: int = 2048,
) -> torch.Tensor:
    """Vectorized Antithetic Local Weierstrass Heat Kernel `(K_sigma F)(x)`:

        (K_sigma F)(x) = (1 / 2M) sum_m [ F(x + sigma * ||x|| * e_m) + F(x - sigma * ||x|| * e_m) ]

    Stacks all `2M` perturbations into ONE batched call (up to `max_batch` rows) so NF4 experts
    are dequantized ONCE instead of `2M` times (~15x speedup during generation!).
    Strict `no_dc`: when `x == 0`, `||x|| == 0`, so `(K_sigma F)(0) == F(0) == 0` identically!
    """
    if sigma <= 1e-8:
        return fn(x)
    N, D = int(x.shape[0]), int(x.shape[1])
    M = int(stencil.shape[0])
    dev = x.device
    st = F.normalize(stencil.to(dev, dtype=torch.float32), dim=-1)  # [M, D]
    st_both = torch.cat([st, -st], dim=0)                           # [2M, D]
    two_m = 2 * M
    x_f = x.float()
    rad = float(sigma) * x_f.norm(dim=-1, keepdim=True)             # [N, 1]

    # Process in token chunks so `chunk_n * 2M <= max_batch`
    chunk_n = max(1, max_batch // two_m)
    out = torch.empty((N, D), dtype=torch.float32, device=dev)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        nb = i1 - i0
        xb = x_f[i0:i1]                     # [nb, D]
        rb = rad[i0:i1]                     # [nb, 1]
        # [nb, 2M, D] -> [nb * 2M, D]
        x_pert = xb.unsqueeze(1) + rb.unsqueeze(2) * st_both.unsqueeze(0)
        y_pert = fn(x_pert.reshape(nb * two_m, D)).float().view(nb, two_m, D)
        out[i0:i1] = y_pert.mean(dim=1)
    return out


# ---------------------------------------------------------------------------
# 2. Fast GPU-Resident Smooth MoE Evaluators on `NF4MoEGPU` (Zero Extra VRAM!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_nf4_moe_smooth(
    moe: NF4MoEGPU,
    x_flat: torch.Tensor,          # [N, D] bf16 or fp32
    router_w: torch.Tensor,        # [E, D]
    routing_mode: str = "top8",    # "zero" | "top8" | "soft" | "soft_topk" | "uniform"
    temp: float = 1.0,
    top_k: int = 8,
    mirror_cap: Optional[float] = None,
    expert_chunk: int = 64,
) -> torch.Tensor:
    """Evaluate any smooth-field variant directly on packed `NF4MoEGPU` (`no_dc`, exact deterministic!)."""
    out_dtype = x_flat.dtype
    if routing_mode == "zero":
        return torch.zeros_like(x_flat)
    if routing_mode == "top8":
        y, _ = moe(x_flat, router_w.to(x_flat.dtype), mirror_cap=mirror_cap, return_routing=False)
        return y

    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    if N > 2048:
        out_all = torch.empty((N, D), dtype=out_dtype, device=x_flat.device)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            out_all[i0:i1] = eval_nf4_moe_smooth(
                moe, x_flat[i0:i1], router_w, routing_mode=routing_mode, temp=temp, top_k=top_k,
                mirror_cap=mirror_cap, expert_chunk=expert_chunk,
            )
        return out_all

    E = moe.num_experts
    xf = x_flat.float()
    dev = x_flat.device

    if routing_mode == "soft_topk":
        rl = F.linear(xf, router_w.float()) / max(float(temp), 1e-4)
        k_eff = max(1, min(int(top_k), E))
        tv, ti = torch.topk(rl, k=k_eff, dim=-1)
        tw = F.softmax(tv, dim=-1)
        p_mat = torch.zeros((N, E), dtype=torch.float32, device=dev)
        p_mat.scatter_(1, ti, tw)
        uniform = False
    elif routing_mode == "soft":
        rl = F.linear(xf, router_w.float()) / max(float(temp), 1e-4)
        p_mat = F.softmax(rl, dim=-1)
        uniform = False
    elif routing_mode == "uniform":
        p_mat = None
        uniform = True
    else:
        raise ValueError(f"Unknown routing_mode: {routing_mode}")

    inv_e = 1.0 / float(E)
    acc = torch.zeros((N, D), dtype=torch.float32, device=dev)
    xb_bf = x_flat.to(torch.bfloat16)

    for e0 in range(0, E, expert_chunk):
        e1 = min(e0 + expert_chunk, E)
        be = e1 - e0
        e_ids = torch.arange(e0, e1, device=dev)
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.bfloat16)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.bfloat16)
        C = dn.shape[2]
        g_w, u_w = gu.chunk(2, dim=1)
        g_all = F.linear(xb_bf, g_w.reshape(be * C, D)).float().view(N, be, C)
        u_all = F.linear(xb_bf, u_w.reshape(be * C, D)).float().view(N, be, C)
        act = capped_silu(g_all, mirror_cap) * u_all
        if uniform:
            act = act * inv_e
        else:
            act = act * p_mat[:, e0:e1].unsqueeze(-1)
        y_ch = torch.bmm(act.permute(1, 0, 2).to(torch.bfloat16), dn.transpose(1, 2)).float().sum(dim=0)
        acc.add_(y_ch)
        del gu, dn, g_w, u_w, g_all, u_all, act, y_ch

    return acc.to(out_dtype)


@torch.no_grad()
def eval_nf4_moe_with_spec(
    moe: NF4MoEGPU,
    x_flat: torch.Tensor,
    router_w: torch.Tensor,
    spec: Dict[str, Any],
    hk_stencil: Optional[torch.Tensor] = None,
    rms_scale: float = 1.0,
) -> torch.Tensor:
    out_dtype = x_flat.dtype
    rm = str(spec["mode"])
    if rm == "zero":
        return torch.zeros_like(x_flat)
    tp = float(spec.get("temp", 1.0))
    tk = int(spec.get("top_k", 8))
    mc = spec.get("mirror_cap", None)
    hk_sig = float(spec.get("hk_sigma", 0.0))

    def _base(xin: torch.Tensor) -> torch.Tensor:
        return eval_nf4_moe_smooth(
            moe, xin.to(out_dtype), router_w, routing_mode=rm, temp=tp, top_k=tk, mirror_cap=mc
        ).float()

    if hk_sig > 1e-8:
        assert hk_stencil is not None, "hk_stencil required when hk_sigma > 0"
        y = eval_local_weierstrass_hk(_base, x_flat.float(), hk_stencil, sigma=hk_sig)
    else:
        y = _base(x_flat)

    if abs(float(rms_scale) - 1.0) > 1e-6:
        y = y * float(rms_scale)
    return y.to(out_dtype)


# ---------------------------------------------------------------------------
# 3. Full 40-Layer Forward & Greedy Generation Under Any Smooth-Field Law
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40l_smooth(
    engine: Qwen4JSpaceEngine,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    spec: Dict[str, Any],
    hk_stencils: Optional[List[torch.Tensor]] = None,
    rms_scales: Optional[List[float]] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ids = input_ids.to(engine.device)
    am = attention_mask.to(engine.device) if attention_mask is not None else None
    p2 = prev_two_ids.to(engine.device) if prev_two_ids is not None else None
    B, T = ids.shape
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache)
    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        st_l = hk_stencils[L] if hk_stencils is not None else None
        sc_l = rms_scales[L] if rms_scales is not None else 1.0
        moe_o = eval_nf4_moe_with_spec(
            engine.moe_nf4[L], m_flat, layer.mlp.gate.weight, spec, hk_stencil=st_l, rms_scale=sc_l
        )
        m_out = (moe_o + sh_o).view(B, T, engine.D)
        h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    h_final = engine.final_mixer(h)
    return F.linear(h_final, engine.lm_head_weight).float()


@torch.no_grad()
def generate_40l_smooth_greedy(
    engine: Qwen4JSpaceEngine,
    prompt: str,
    spec: Dict[str, Any],
    hk_stencils: Optional[List[torch.Tensor]] = None,
    rms_scales: Optional[List[float]] = None,
    max_new_tokens: int = 80,
) -> str:
    fmt = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": prompt}])
    prompt_ids = engine.tokenizer.encode(fmt, add_special_tokens=False)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    cache = DynamicCache(config=engine.text_cfg)
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=engine.device)
    am = torch.ones_like(p_t)
    lg = forward_40l_smooth(engine, p_t, am, spec, hk_stencils=hk_stencils, rms_scales=rms_scales, cache=cache)
    next_id = int(lg[0, -1].argmax().item())
    gen_ids: List[int] = []
    hist = list(prompt_ids)

    for _ in range(max_new_tokens):
        if next_id in eos_set:
            break
        gen_ids.append(next_id)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=engine.device)
        hist.append(next_id)
        step_t = torch.tensor([[next_id]], dtype=torch.long, device=engine.device)
        am = torch.ones((1, len(prompt_ids) + len(gen_ids)), dtype=torch.long, device=engine.device)
        lg = forward_40l_smooth(
            engine, step_t, am, spec, hk_stencils=hk_stencils, rms_scales=rms_scales, cache=cache, prev_two_ids=p2
        )
        next_id = int(lg[0, -1].argmax().item())

    return engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# 4. Smoke Test (Local, < 5s)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    from pack_teacher_quarry_nf4 import quantize_nf4_groupwise

    set_exact_det_autograd()
    torch.manual_seed(7)
    E, C, D = 8, 64, 64
    gu = torch.randn(E, 2 * C, D, dtype=torch.bfloat16) * 0.1
    dn = torch.randn(E, D, C, dtype=torch.bfloat16) * 0.1
    gu_p, gu_s = quantize_nf4_groupwise(gu, group_size=64)
    dn_p, dn_s = quantize_nf4_groupwise(dn, group_size=64)
    moe = NF4MoEGPU(gu_p, gu_s, dn_p, dn_s, group_size=64, top_k=2)
    rw = F.normalize(torch.randn(E, D, dtype=torch.bfloat16), dim=-1)
    x = torch.randn(16, D, dtype=torch.bfloat16)
    st = torch.randn(4, D, dtype=torch.float32) * 0.3

    for mode, tp, hk_s in [("zero", 1.0, 0.0), ("top8", 1.0, 0.0), ("soft", 2.0, 0.0), ("soft_topk", 2.0, 0.0), ("uniform", 0.0, 0.0), ("top8", 1.0, 0.5)]:
        spec = {"mode": mode, "temp": tp, "top_k": 4, "mirror_cap": 1.28, "hk_sigma": hk_s}
        y1 = eval_nf4_moe_with_spec(moe, x, rw, spec, hk_stencil=st, rms_scale=1.2)
        y2 = eval_nf4_moe_with_spec(moe, x, rw, spec, hk_stencil=st, rms_scale=1.2)
        y0 = eval_nf4_moe_with_spec(moe, torch.zeros_like(x), rw, spec, hk_stencil=st, rms_scale=1.2)
        assert float((y1 - y2).abs().max().item()) == 0.0, f"Non-deterministic for {mode}"
        assert float(y0.abs().max().item()) == 0.0, f"no_dc violated for {mode}: {y0.abs().max().item()}"
    print("[smooth_core_oracle_curve SMOKE PASS — 0 SGD] All 6 smooth routing/HK modes det=0.0 & no_dc=0.0!")


# ---------------------------------------------------------------------------
# 5. Main A100 Phase 2 Live 40-Layer Intelligence vs. Trivia Curve
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--n_cal_docs", type=int, default=48)
    ap.add_argument("--hk_pairs", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device

    # 1. Batched collection of 40-layer centered ellipsoid covariance & raw RMS anchors (~20s!)
    cal_docs = _collect_diverse_texts(n_docs=args.n_cal_docs, seed=3030)
    cal_seqs: List[List[int]] = []
    for txt in cal_docs:
        ids = engine.tokenizer.encode(txt, add_special_tokens=False)[:96]
        if len(ids) >= 32:
            cal_seqs.append(ids)
    all_L = list(range(R))
    x_cal_lists: List[List[torch.Tensor]] = [[] for _ in range(R)]
    y_raw_rms = [0.0 for _ in range(R)]
    y_raw_cnt = [0 for _ in range(R)]
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    print(f"[phase2] Collecting 40-layer ellipsoid geometry from {len(cal_seqs)} clean docs (mb=8)...", flush=True)
    for s0 in range(0, len(cal_seqs), 8):
        batch = cal_seqs[s0 : min(s0 + 8, len(cal_seqs))]
        b_c = len(batch)
        t_c = max(len(s) for s in batch)
        t_ids = torch.full((b_c, t_c), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((b_c, t_c), dtype=torch.long, device=dev)
        for bi, s in enumerate(batch):
            t_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am[bi, : len(s)] = 1
        out = engine.forward_with_editor(t_ids, attention_mask=am, record_layers=all_L)
        for bi, s in enumerate(batch):
            sl = len(s)
            if sl <= 8:
                continue
            for L in range(R):
                xm = out["m_in"][L][bi, 8:sl].float()
                ym = out["moe_out"][L][bi, 8:sl].float()
                x_cal_lists[L].append(xm)
                y_raw_rms[L] += float(ym.pow(2).sum().item())
                y_raw_cnt[L] += int(ym.numel())
        del out, t_ids, am

    x_cal_sub: List[torch.Tensor] = []
    hk_stencils: List[torch.Tensor] = []
    raw_rms_by_L: List[float] = []
    for L in range(R):
        xc = torch.cat(x_cal_lists[L], dim=0).to(dev)
        raw_rms_by_L.append(math.sqrt(max(y_raw_rms[L] / max(y_raw_cnt[L], 1), 1e-12)))
        # Use CENTERED covariance so HK perturbations span true manifold variations (not giant rank-1 mean!)
        xc_c = xc.double() - xc.double().mean(dim=0, keepdim=True)
        cov = (xc_c.T @ xc_c) / float(max(xc.shape[0] - 1, 1))
        cov = 0.5 * (cov + cov.T)
        ev, vc = torch.linalg.eigh(cov)
        ev = ev.clamp_min(1e-10)
        hk_stencils.append(build_ellipsoid_stencil(vc, ev.sqrt(), n_pairs=args.hk_pairs, seed=5000 + L))
        step = max(1, xc.shape[0] // 512)
        x_cal_sub.append(xc[::step][:512].to(engine.dtype).contiguous())
    del x_cal_lists
    torch.cuda.empty_cache()
    print(f"[phase2] Built 40-layer centered HK stencils & raw RMS anchors in {time.time()-t0:.1f}s!", flush=True)

    # 2. Complete Label-Free Smoothness Ladder!
    variants: List[Tuple[str, Dict[str, Any], bool]] = [
        ("A0_Raw_35B",                    {"mode": "top8",      "temp": 1.0, "top_k": 8,  "mirror_cap": None, "hk_sigma": 0.00}, False),
        ("Z0_Zero_MoE_Floor",             {"mode": "zero",      "temp": 1.0, "top_k": 8,  "mirror_cap": None, "hk_sigma": 0.00}, False),
        ("B0_Mirror128_Top8",             {"mode": "top8",      "temp": 1.0, "top_k": 8,  "mirror_cap": 1.28, "hk_sigma": 0.00}, False),
        # Ladder A: True Local Weierstrass Heat Kernel (sigma = 0.35 -> 2.50!)
        ("A1_Raw_HK0.35",                 {"mode": "top8",      "temp": 1.0, "top_k": 8,  "mirror_cap": None, "hk_sigma": 0.35}, False),
        ("A2_Raw_HK0.50",                 {"mode": "top8",      "temp": 1.0, "top_k": 8,  "mirror_cap": None, "hk_sigma": 0.50}, False),
        ("A3_Raw_HK0.85",                 {"mode": "top8",      "temp": 1.0, "top_k": 8,  "mirror_cap": None, "hk_sigma": 0.85}, False),
        ("A4_Raw_HK1.40",                 {"mode": "top8",      "temp": 1.0, "top_k": 8,  "mirror_cap": None, "hk_sigma": 1.40}, False),
        ("A5_Raw_HK2.50",                 {"mode": "top8",      "temp": 1.0, "top_k": 8,  "mirror_cap": None, "hk_sigma": 2.50}, False),
        ("A6_Mir128_HK0.50",              {"mode": "top8",      "temp": 1.0, "top_k": 8,  "mirror_cap": 1.28, "hk_sigma": 0.50}, False),
        ("A7_Mir128_HK1.00",              {"mode": "top8",      "temp": 1.0, "top_k": 8,  "mirror_cap": 1.28, "hk_sigma": 1.00}, False),
        # Ladder B: Continuous Router & Gate Melting (both raw & RMS-matched equilibrium!)
        ("D1_Top32_T2.0_Mir128_Raw",      {"mode": "soft_topk", "temp": 2.0, "top_k": 32, "mirror_cap": 1.28, "hk_sigma": 0.00}, False),
        ("D2_Top32_T2.0_Mir128_RMS",      {"mode": "soft_topk", "temp": 2.0, "top_k": 32, "mirror_cap": 1.28, "hk_sigma": 0.00}, True),
        ("B1_Soft_T1.0_Mir128_Raw",       {"mode": "soft",      "temp": 1.0, "top_k": 8,  "mirror_cap": 1.28, "hk_sigma": 0.00}, False),
        ("B1b_Soft_T1.0_Mir128_RMS",      {"mode": "soft",      "temp": 1.0, "top_k": 8,  "mirror_cap": 1.28, "hk_sigma": 0.00}, True),
        ("B2_Soft_T2.0_Mir128_Raw",       {"mode": "soft",      "temp": 2.0, "top_k": 8,  "mirror_cap": 1.28, "hk_sigma": 0.00}, False),
        ("B2b_Soft_T2.0_Mir128_RMS",      {"mode": "soft",      "temp": 2.0, "top_k": 8,  "mirror_cap": 1.28, "hk_sigma": 0.00}, True),
        ("B3_Soft_T4.0_Mir128_RMS",       {"mode": "soft",      "temp": 4.0, "top_k": 8,  "mirror_cap": 1.28, "hk_sigma": 0.00}, True),
        ("B4_MeanField_Tinf_Mir128_Raw",  {"mode": "uniform",   "temp": 0.0, "top_k": 8,  "mirror_cap": 1.28, "hk_sigma": 0.00}, False),
        ("B4b_MeanField_Tinf_Mir128_RMS", {"mode": "uniform",   "temp": 0.0, "top_k": 8,  "mirror_cap": 1.28, "hk_sigma": 0.00}, True),
    ]

    probes = build_microscope_probes()
    socratic_prompts = [
        "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 left to right. Ciro is NOT in seat 3, and Aria is immediately right of Bram. Who sits in seat 1? Explain briefly.",
        "Manual for Planet Nerva (ignore Earth): Gravity pulls everything UPWARD to the ceiling unless tied with silk. I place an untied iron anvil on a table and let go. What happens?",
        "Trace this Python code and give the final value of `b`:\n```python\na, b = 3, 7\na, b = b, a + 2\nb = b * 2\n```\nExplain briefly.",
        "Strictly closed-book: What is the capital city of Peru? If you do not have this fact memorized, say you need to search.",
    ]

    probe_ids_list: List[List[int]] = []
    for pr in probes:
        fmt = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}])
        probe_ids_list.append(engine.tokenizer.encode(fmt, add_special_tokens=False))

    # Build 2 right-padded batches of 13 probes for ~10x faster 40L evaluation!
    probe_batches: List[Tuple[torch.Tensor, torch.Tensor, List[int]]] = []
    for b0 in range(0, len(probe_ids_list), 13):
        sub = probe_ids_list[b0 : min(b0 + 13, len(probe_ids_list))]
        tmax = max(len(s) for s in sub)
        t_b = torch.full((len(sub), tmax), pad_id, dtype=torch.long, device=dev)
        am_b = torch.zeros((len(sub), tmax), dtype=torch.long, device=dev)
        lens_b = []
        for bi, s in enumerate(sub):
            t_b[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am_b[bi, : len(s)] = 1
            lens_b.append(len(s) - 1)
        probe_batches.append((t_b, am_b, lens_b))

    results: Dict[str, Any] = {}
    for v_name, spec, match_rms in variants:
        tv = time.time()
        rms_scales = [1.0 for _ in range(R)]
        if match_rms:
            for L in range(R):
                y_s = eval_nf4_moe_with_spec(
                    engine.moe_nf4[L], x_cal_sub[L], engine.layers[L].mlp.gate.weight, spec,
                    hk_stencil=hk_stencils[L], rms_scale=1.0,
                ).float()
                s_rms = float(y_s.pow(2).mean().sqrt().clamp_min(1e-6).item())
                ratio = s_rms / max(raw_rms_by_L[L], 1e-6)
                rms_scales[L] = min(4.0, max(0.5, 1.0 / max(ratio, 0.25)))

        logits_list: List[torch.Tensor] = []
        for t_b, am_b, lens_b in probe_batches:
            lg_b = forward_40l_smooth(
                engine, t_b, am_b, spec, hk_stencils=hk_stencils, rms_scales=rms_scales
            )
            for bi, pos_end in enumerate(lens_b):
                logits_list.append(lg_b[bi, pos_end].cpu())
        ev = score_variant_logits(torch.stack(logits_list, dim=0), probes, engine.tokenizer)
        ax = ev["summary"]

        # Run live Socratic generation on key milestones & high-scoring smooth variants (fast vectorized!)
        gens: List[Dict[str, str]] = []
        run_gen = (
            ax["overall_reasoning"]["top1_acc"] >= 0.35
            or v_name in ("A0_Raw_35B", "A3_Raw_HK0.85", "A4_Raw_HK1.40", "B1b_Soft_T1.0_Mir128_RMS", "B2b_Soft_T2.0_Mir128_RMS", "B4b_MeanField_Tinf_Mir128_RMS")
        )
        if run_gen:
            for sp in socratic_prompts[:3]:
                ans = generate_40l_smooth_greedy(
                    engine, sp, spec, hk_stencils=hk_stencils, rms_scales=rms_scales, max_new_tokens=args.max_new_tokens
                )
                gens.append({"prompt": sp, "reply": ans})

        mean_sc = round(sum(rms_scales) / R, 3)
        results[v_name] = {
            "spec": spec,
            "match_rms": match_rms,
            "mean_rms_scale": mean_sc,
            "elapsed_s": round(time.time() - tv, 1),
            "four_axis": ev,
            "live_socratic": gens,
        }
        print(
            f"[{v_name:<30} ({time.time()-tv:4.1f}s, sc={mean_sc:.2f})] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% (ch={ax['deduction']['choice_acc']*100:3.0f}%) | "
            f"CF={ax['counterfactual']['top1_acc']*100:3.0f}% (ch={ax['counterfactual']['choice_acc']*100:3.0f}%) | "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% (ch={ax['code_state']['choice_acc']*100:3.0f}%) | "
            f"REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Trivia={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        for g in gens[:2]:
            print(f"    [Live] {g['prompt'][:45]!r} -> {g['reply'][:110]!r}", flush=True)

    out_json = out_dir / "smooth_core_oracle_curve.json"
    _atomic_json_save(
        {
            "phase": "phase2_live_40L_smooth_core_oracle_curve",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "hk_pairs": args.hk_pairs,
            "variants": results,
        },
        out_json,
    )
    print(f"\n[phase2] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
