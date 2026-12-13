#!/usr/bin/env python3
"""Iteration 58 (~7 min on A100):
PART 1 (~2 min) — IMMEDIATE REPETITION-LOOP CURE AUTOPSY ON `zo_iter47` (`72.2%`) & `T7` (`77.8%`!):
  - Tests turning OFF `dW_o_proj` (DeltaNet recurrent loop attractor!) and `dW_sh_down` on our ALREADY-forged `72.2%` / `77.8%` standalone models,
    running FULL 4-Room Multi-Turn Socratic on the cleanest `PureCore` (`o_proj=OFF, sh_down=OFF`) winner!

PART 2 (~5 min) — BRAND-NEW 40-LAYER `< 2.96B` STANDALONE ANCHORED-`ExactPrune` RCM (`0` SGD, `0` of 256 Rooms, `o_proj=OFF, sh_down=OFF`!):
  - Exact pretrained `(G_m, U_m)` + exact 1-hot parent router `r_mat` (ZERO `(G, U, R)` corpus overfit!).
  - Exact pretrained `D_0` + tightly ridge-anchored `Delta_D` + global linear spine `W_0` (solved via exact closed-form Cholesky CV on clean river + fresh river-ellipsoid points!).
  - ZERO `o_proj / out_proj` mutation, ZERO `shared_expert` mutation (full repetition-loop cure!).
  - ONLY lossless sink-inclusive `HCOnly (0.995)` (`-172M`, verified 0.000 loss on live 40L RCM in Iter 50b!).
  - Verified Super-Teacher Target: `L00-09: T=0.50 NoCap`, `L10-19: T=0.60 NoCap`, `L20-39: T=1.25 + Mir=1.28` (`77.8% top1, +5.27m`, cuts unpruned trivia `100% -> 12.5%`!).
  - Saves standalone `.safetensors` checkpoint (`UniSwiGLUCoreOp` native format, `det == 0.0`, `no_dc == 0.0`), runs 26 probes (`mult=1.00` fixed),
    FULL 4-Room Multi-Turn Socratic Interview, AND Strictly Sealed Blind Verification if clean!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import UniSwiGLUCoreOp, load_rcm_core_file  # noqa: E402
from fast_slice_foundry import parse_m_schedule  # noqa: E402
from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from iter41_backbone_svd_and_m7_sobolev_xray import (  # noqa: E402
    factorize_weighted_from_input_cov,
    factorize_weighted_from_output_cov,
    sqrt_psd_fp64,
)
from iter48_preblock_transport_and_mhead_xray import fold_input_transport  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from public_clean_river_and_full256_router_xray import (  # noqa: E402
    PUBLIC_RIVER_CACHE,
    build_or_load_public_clean_river,
)
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from sealed_unseen_socratic_eval import run_sealed_blind_socratic_gpu  # noqa: E402
from smooth_core_frontier_xray import capped_silu, eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import (  # noqa: E402
    build_river_geometry,
    draw_weight_anchored_river_batch,
)
from zero_overfit_rcm_foundry import pack_us_op_v2, parse_target_schedule  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact 0-SGD Anchored `ExactPrune` Layer Solver (`~5s/layer`, `no_dc == 0.0`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_exact_prune_neurons(
    chunks: List[Dict[str, torch.Tensor]],
    x_sub: torch.Tensor,      # [N_sub, D]
    p_sub: torch.Tensor,      # [N_sub, E]
    M: int,
    mirror_cap: float = 0.0,
    scale_L: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select exact top-`M` highest-energy neurons `(G0 [M,D], U0 [M,D], D0 [D,M], e_idx [M])` from all 131,072 neurons!"""
    dev = x_sub.device
    N, D = int(x_sub.shape[0]), int(x_sub.shape[1])
    C = int(chunks[0]["dn_full"].shape[2])
    xb = x_sub.to(torch.bfloat16)

    en_list = []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act_sq = (capped_silu(ga, mirror_cap) * ua * p_sub[:, e0:e1].unsqueeze(-1)).pow(2).mean(dim=0)
        dn_sq = ch["dn_full"].float().pow(2).sum(dim=1)
        en_list.append((act_sq * dn_sq).reshape(-1))
        del ga, ua, act_sq, dn_sq
    en_all = torch.cat(en_list, dim=0)
    M_eff = min(int(M), int(en_all.numel()))
    _, top_flat = torch.topk(en_all, k=M_eff)
    top_e = top_flat // C
    top_c = top_flat % C

    G0 = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    U0 = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    D0 = torch.empty((D, M_eff), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mask = (top_e >= e0) & (top_e < e1)
        if not bool(mask.any().item()):
            continue
        le, lc = top_e[mask] - e0, top_c[mask]
        G0[mask] = ch["g_full"][le, lc].float()
        U0[mask] = ch["u_full"][le, lc].float()
        D0[:, mask] = (ch["dn_full"][le, :, lc].float() * float(scale_L)).T
    return G0.contiguous(), U0.contiguous(), D0.contiguous(), top_e.contiguous()


@torch.no_grad()
def fit_anchored_exact_prune_layer(
    x_tr: torch.Tensor, p_tr: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, p_va: torch.Tensor, y_va: torch.Tensor,
    G0: torch.Tensor, U0: torch.Tensor, D0: torch.Tensor, e_idx: torch.Tensor,
    mirror_cap: float = 0.0,
    x_extra: Optional[torch.Tensor] = None,
    p_extra: Optional[torch.Tensor] = None,
    y_extra: Optional[torch.Tensor] = None,
    chunk_n: int = 8192,
) -> Dict[str, Any]:
    """Exact 0-SGD Anchored `D_0 + Delta_D` + Global Linear Spine `W_0` (`no_dc == 0.0`, `~4s/layer` on A100!).

    1. Evaluate exact pruned output `y0 = D0 @ h(x, p)` where `h_m = p_{e_m} * capped_silu(g_m^T x) * (u_m^T x)`.
    2. Fit global linear spine `W_0` on residual `r0 = y_target - y0` via exact ridge CV.
    3. Fit tightly anchored `Delta_D` on `r1 = r0 - W_0 x` via fast Cholesky CV (`rel in {2e-3..1.0}`),
       so off-manifold inputs smoothly fall back to exact pretrained `D_0`!
    4. Refresh `W_0` once against `y_target - (D0 + Delta_D) h` (`0` extra params!).
    """
    dev = x_tr.device
    M, D = int(G0.shape[0]), int(G0.shape[1])
    use_tc = (dev.type == "cuda")
    m_dt = torch.float16 if use_tc else torch.float32
    Gb, Ub, D0b = G0.to(m_dt), U0.to(m_dt), D0.to(m_dt)

    if x_extra is not None and p_extra is not None and y_extra is not None:
        xs = torch.cat([x_tr, x_extra], dim=0)
        ps = torch.cat([p_tr, p_extra], dim=0)
        ys = torch.cat([y_tr, y_extra], dim=0)
    else:
        xs, ps, ys = x_tr, p_tr, y_tr
    N_s = int(xs.shape[0])
    N_va = int(x_va.shape[0])

    def _eval_h(xi: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
        xb = xi.to(m_dt)
        return pi[:, e_idx].float() * capped_silu(F.linear(xb, Gb).float(), mirror_cap) * F.linear(xb, Ub).float()

    # Pass 1: Compute exact pretrained pruned output `y0_s`, `y0_va` + column RMS for conditioning
    y0_s = torch.empty((N_s, D), dtype=torch.float32, device=dev)
    col_sq = torch.zeros((M,), dtype=torch.float64, device=dev)
    for i0 in range(0, N_s, chunk_n):
        i1 = min(i0 + chunk_n, N_s)
        hb = _eval_h(xs[i0:i1], ps[i0:i1])
        col_sq.add_(hb.double().pow(2).sum(dim=0))
        h_sc = float(hb.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        y0_s[i0:i1] = F.linear((hb / h_sc).to(m_dt), D0b).float() * h_sc
        del hb
    col_inv = (1.0 / (col_sq / float(max(N_s, 1))).sqrt().clamp_min(1e-6)).float()

    Hv = torch.empty((N_va, M), dtype=torch.float32, device=dev)
    y0_va = torch.empty((N_va, D), dtype=torch.float32, device=dev)
    for i0 in range(0, N_va, chunk_n):
        i1 = min(i0 + chunk_n, N_va)
        hb = _eval_h(x_va[i0:i1], p_va[i0:i1])
        h_sc = float(hb.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        y0_va[i0:i1] = F.linear((hb / h_sc).to(m_dt), D0b).float() * h_sc
        Hv[i0:i1] = hb * col_inv.unsqueeze(0)
        del hb

    r0_s = ys - y0_s
    r0_va = y_va - y0_va
    # Step 1: Fit `W_0` on `y - D_0 h`
    w0, _ = solve_ridge_eigen_cv(xs, r0_s, x_va, r0_va)
    r1_s = r0_s - F.linear(xs, w0)
    r1_va = r0_va - F.linear(x_va, w0)
    del r0_s, r0_va, y0_s, y0_va

    # Step 2: Fit anchored `Delta_D` on `r1_s` via fast Cholesky CV!
    Gram = torch.zeros((M, M), dtype=torch.float32, device=dev)
    HtR = torch.zeros((M, D), dtype=torch.float32, device=dev)
    for i0 in range(0, N_s, chunk_n):
        i1 = min(i0 + chunk_n, N_s)
        hb = _eval_h(xs[i0:i1], ps[i0:i1]) * col_inv.unsqueeze(0)
        if use_tc:
            hs = float(hb.abs().max().clamp_min(1e-6).item()) / 16.0
            rs = float(r1_s[i0:i1].abs().max().clamp_min(1e-6).item()) / 16.0
            hh = (hb / hs).half()
            rh = (r1_s[i0:i1] / rs).half()
            Gram.add_((hh.T @ hh).float() * (hs * hs))
            HtR.add_((hh.T @ rh).float() * (hs * rs))
            del hh, rh
        else:
            Gram.addmm_(hb.T, hb)
            HtR.addmm_(hb.T, r1_s[i0:i1])
        del hb
    Gram = 0.5 * (Gram + Gram.T)
    md = max(float(torch.diagonal(Gram).mean().item()), 1e-12)
    d_idx = torch.arange(M, device=dev)
    orig_diag = Gram[d_idx, d_idx].clone()

    base_mse = float(r1_va.pow(2).sum().item())
    best_dD = torch.zeros((D, M), dtype=torch.float32, device=dev)
    best_mse = base_mse
    best_rel = 1e9
    for rel in (2e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0):
        Gram[d_idx, d_idx] = orig_diag + float(rel) * md
        try:
            Lc = torch.linalg.cholesky(Gram)
            W_try = torch.cholesky_solve(HtR, Lc).T.float()  # [D, M] normalized
        except RuntimeError:
            continue
        mse = float((r1_va - F.linear(Hv, W_try)).pow(2).sum().item())
        if mse < best_mse:
            best_mse, best_rel, best_dD = mse, rel, (W_try * col_inv.unsqueeze(0)).contiguous()
        del Lc, W_try
    del Gram, HtR, Hv, r1_s, r1_va

    D_final = (D0 + best_dD).contiguous()
    # Step 3: Refresh `W_0` once against `y - D_final h`!
    Dfb = D_final.to(m_dt)
    nl_s = torch.empty((N_s, D), dtype=torch.float32, device=dev)
    for i0 in range(0, N_s, chunk_n):
        i1 = min(i0 + chunk_n, N_s)
        hb = _eval_h(xs[i0:i1], ps[i0:i1])
        h_sc = float(hb.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        nl_s[i0:i1] = F.linear((hb / h_sc).to(m_dt), Dfb).float() * h_sc
        del hb
    nl_va = torch.empty((N_va, D), dtype=torch.float32, device=dev)
    for i0 in range(0, N_va, chunk_n):
        i1 = min(i0 + chunk_n, N_va)
        hb = _eval_h(x_va[i0:i1], p_va[i0:i1])
        h_sc = float(hb.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        nl_va[i0:i1] = F.linear((hb / h_sc).to(m_dt), Dfb).float() * h_sc
        del hb
    w0, _ = solve_ridge_eigen_cv(xs, ys - nl_s, x_va, y_va - nl_va)
    va_m = eval_field_metrics(y_va, F.linear(x_va, w0) + nl_va)
    del nl_s, nl_va
    return {
        "w0": w0.contiguous(),
        "D_mat": D_final,
        "best_rel": best_rel,
        "va_r2": round(float(va_m["r2"]), 4),
        "va_rms": round(float(va_m["rms_ratio"]), 3),
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(58)
    N, D, E, M = 600, 24, 8, 16
    x = torch.randn(N, D)
    p = F.softmax(torch.randn(N, E), dim=-1)
    G0, U0 = torch.randn(M, D) * 0.4, torch.randn(M, D) * 0.4
    D0 = torch.randn(D, M) * 0.3
    e_idx = torch.arange(M) % E
    h = p[:, e_idx] * F.silu(F.linear(x, G0)) * F.linear(x, U0)
    W_t = torch.randn(D, D) * 0.2
    dD_t = torch.randn(D, M) * 0.1
    y = F.linear(x, W_t) + F.linear(h, D0 + dD_t)
    fit = fit_anchored_exact_prune_layer(x[:480], p[:480], y[:480], x[480:], p[480:], y[480:], G0, U0, D0, e_idx, mirror_cap=0.0)
    assert fit["va_r2"] > 0.99, f"Anchored ExactPrune smoke failed: {fit}"
    # Verify exact packing into UniSwiGLUCoreOp with `no_dc == 0.0` and `det == 0.0`!
    R_1hot = torch.zeros((M, E), dtype=torch.float32)
    R_1hot[torch.arange(M), e_idx] = 1.0
    op = UniSwiGLUCoreOp(
        w0=fit["w0"].bfloat16(), g_mat=G0.bfloat16(), u_mat=U0.bfloat16(), d_mat=fit["D_mat"].bfloat16(),
        r_mat=R_1hot.bfloat16(), p_bar=torch.zeros(E), c_route=torch.empty((0,)), inv_pc_rms=1.0,
        chart_temp=1.0, mirror_cap=0.0, out_scale=1.0,
    )
    z0 = torch.zeros(4, D, dtype=torch.bfloat16)
    dc = float(op(z0, z0, torch.zeros(4, E, dtype=torch.bfloat16)).abs().max().item())
    assert dc == 0.0
    print(f"[iter58 SMOKE PASS] Anchored ExactPrune va_r2={fit['va_r2']:.5f} no_dc={dc}!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--ckpt47", type=str, default="/content/out/smooth_core/rcm_zo_iter47_soft050_m7680_softback_2p92B_40L.safetensors")
    ap.add_argument("--ckpt52", type=str, default="/content/out/smooth_core/rcm_zo_iter52_clean_inloop_transport_2p96B_40L.safetensors")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--tag", type=str, default="ep_iter58_purecore_hc995_2p96B")
    ap.add_argument("--skip_part1", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "iter58_loop_cure_and_exactprune_40L.json"

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    E = int(engine.moe_nf4[0].num_experts)
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    probes = build_microscope_probes()
    p_seqs = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": p["prompt"]}]), add_special_tokens=False) for p in probes]
    Bp, Tp = len(p_seqs), max(len(s) for s in p_seqs)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos: List[int] = []
    for i, s in enumerate(p_seqs):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)

    def _save_orig_mods() -> Dict[Tuple[int, str], torch.Tensor]:
        orig: Dict[Tuple[int, str], torch.Tensor] = {}
        for L in range(R):
            lay = engine.layers[L]
            om = lay.linear_attn.out_proj if lay.layer_type == "linear_attention" else lay.self_attn.o_proj
            orig[(L, "o")] = om.weight.data.detach().cpu().clone()
            orig[(L, "sh")] = lay.mlp.shared_expert.down_proj.weight.data.detach().cpu().clone()
            orig[(L, "mlp_gate")] = lay.mlp.gate.weight.data.detach().cpu().clone()
            orig[(L, "sh_gate")] = lay.mlp.shared_expert_gate.weight.data.detach().cpu().clone()
            orig[(L, "sh_g")] = lay.mlp.shared_expert.gate_proj.weight.data.detach().cpu().clone()
            orig[(L, "sh_u")] = lay.mlp.shared_expert.up_proj.weight.data.detach().cpu().clone()
            if lay.layer_type == "linear_attention":
                for nm, m in [("qkv", lay.linear_attn.in_proj_qkv), ("z", lay.linear_attn.in_proj_z), ("a", lay.linear_attn.in_proj_a), ("b", lay.linear_attn.in_proj_b)]:
                    orig[(L, nm)] = m.weight.data.detach().cpu().clone()
            else:
                for nm, m in [("q", lay.self_attn.q_proj), ("k", lay.self_attn.k_proj), ("v", lay.self_attn.v_proj)]:
                    orig[(L, nm)] = m.weight.data.detach().cpu().clone()
                if hasattr(lay.self_attn, "indexer") and hasattr(lay.self_attn.indexer, "index_qk_proj"):
                    orig[(L, "idx")] = lay.self_attn.indexer.index_qk_proj.weight.data.detach().cpu().clone()
        return orig

    orig_w = _save_orig_mods()

    def _restore_orig() -> None:
        for L in range(R):
            lay = engine.layers[L]
            om = lay.linear_attn.out_proj if lay.layer_type == "linear_attention" else lay.self_attn.o_proj
            om.weight.data.copy_(orig_w[(L, "o")].to(dev, dtype=engine.dtype))
            lay.mlp.shared_expert.down_proj.weight.data.copy_(orig_w[(L, "sh")].to(dev, dtype=engine.dtype))
            lay.mlp.gate.weight.data.copy_(orig_w[(L, "mlp_gate")].to(dev, dtype=engine.dtype))
            lay.mlp.shared_expert_gate.weight.data.copy_(orig_w[(L, "sh_gate")].to(dev, dtype=engine.dtype))
            lay.mlp.shared_expert.gate_proj.weight.data.copy_(orig_w[(L, "sh_g")].to(dev, dtype=engine.dtype))
            lay.mlp.shared_expert.up_proj.weight.data.copy_(orig_w[(L, "sh_u")].to(dev, dtype=engine.dtype))
            if lay.layer_type == "linear_attention":
                for nm, m in [("qkv", lay.linear_attn.in_proj_qkv), ("z", lay.linear_attn.in_proj_z), ("a", lay.linear_attn.in_proj_a), ("b", lay.linear_attn.in_proj_b)]:
                    m.weight.data.copy_(orig_w[(L, nm)].to(dev, dtype=engine.dtype))
            else:
                for nm, m in [("q", lay.self_attn.q_proj), ("k", lay.self_attn.k_proj), ("v", lay.self_attn.v_proj)]:
                    m.weight.data.copy_(orig_w[(L, nm)].to(dev, dtype=engine.dtype))
                if (L, "idx") in orig_w:
                    lay.self_attn.indexer.index_qk_proj.weight.data.copy_(orig_w[(L, "idx")].to(dev, dtype=engine.dtype))

    @torch.no_grad()
    def _eval_probes_ops(ops_list: List[Any]) -> Dict[str, Any]:
        h = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_i, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_i, hm, mi = lay.mlp_hyper_connection(hpa)
            mf = m_i.reshape(-1, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            co = ops_list[L](mf, mf, F.linear(mf, lay.mlp.gate.weight)).to(engine.dtype)
            h = hm + ((co + sh).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        lp = F.linear(engine.final_mixer(h)[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        return score_variant_logits(lp, probes, engine.tokenizer)["summary"]

    part1_res: Dict[str, Any] = {}
    if not args.skip_part1:
        print("\n" + "=" * 96, flush=True)
        print("PART 1: IMMEDIATE LOOP-CURE AUTOPSY (`o_proj=OFF, sh_down=OFF`) ON `zo_iter47` (72.2%) & `T7` (77.8%)!", flush=True)
        print("=" * 96, flush=True)
        tp1 = time.time()
        ops47, meta47 = load_rcm_core_file(Path(args.ckpt47), dtype=engine.dtype)
        ops52, meta52 = load_rcm_core_file(Path(args.ckpt52), dtype=engine.dtype)
        ops47 = [op.to(dev) for op in ops47]
        ops52 = [op.to(dev) for op in ops52]
        ops_t7 = ops52[:6] + ops47[6:]

        for pname, ops_use, use_o, use_sh, use_52_tr in [
            ("P0_zo47_oON_shON", ops47, True, True, False),
            ("P1_zo47_oOFF_shON", ops47, False, True, False),
            ("P2_zo47_PureCore_oOFF_shOFF", ops47, False, False, False),
            ("P3_T7_PureCore_oOFF_shOFF", ops_t7, False, False, True),
        ]:
            _restore_orig()
            if use_52_tr:
                for L in range(6):
                    lay = engine.layers[L]
                    ma = meta52.get("M_a_folds", [None] * R)[L]
                    if ma is not None:
                        Ma = ma.to(dev).float()
                        mods = (lay.linear_attn.in_proj_qkv, lay.linear_attn.in_proj_z, lay.linear_attn.in_proj_a, lay.linear_attn.in_proj_b) if lay.layer_type == "linear_attention" else (lay.self_attn.q_proj, lay.self_attn.k_proj, lay.self_attn.v_proj)
                        for m in mods:
                            m.weight.data.copy_(fold_input_transport(m.weight.data, Ma))
                        if lay.layer_type != "linear_attention" and hasattr(lay.self_attn, "indexer") and hasattr(lay.self_attn.indexer, "index_qk_proj"):
                            lay.self_attn.indexer.index_qk_proj.weight.data.copy_(fold_input_transport(lay.self_attn.indexer.index_qk_proj.weight.data, Ma))
                    mm = meta52.get("M_m_folds", [None] * R)[L]
                    if mm is not None:
                        Mm = mm.to(dev).float()
                        for m in (lay.mlp.gate, lay.mlp.shared_expert_gate, lay.mlp.shared_expert.gate_proj, lay.mlp.shared_expert.up_proj):
                            m.weight.data.copy_(fold_input_transport(m.weight.data, Mm))
            for L in range(R):
                lay = engine.layers[L]
                meta_l = meta52 if (use_52_tr and L < 6) else meta47
                if use_o and meta_l.get("o_proj_deltas", [None] * R)[L] is not None:
                    om = lay.linear_attn.out_proj if lay.layer_type == "linear_attention" else lay.self_attn.o_proj
                    om.weight.data.add_(meta_l["o_proj_deltas"][L].to(dev, dtype=engine.dtype))
                if use_sh and meta_l.get("sh_down_deltas", [None] * R)[L] is not None:
                    lay.mlp.shared_expert.down_proj.weight.data.add_(meta_l["sh_down_deltas"][L].to(dev, dtype=engine.dtype))
            sc = _eval_probes_ops(ops_use)
            ov, tr = sc["overall_reasoning"], sc["trivia_trap"]
            print(
                f"  [{pname:30s}] REAS={ov['choice_acc']*100:5.1f}% (Ded={sc['deduction']['choice_acc']*100:3.0f} CF={sc['counterfactual']['choice_acc']*100:3.0f} Code={sc['code_state']['choice_acc']*100:3.0f}) "
                f"p={ov['mean_prob']:.2f} col={ov['top1_collapse_rate']*100:4.1f}% | Triv={tr['top1_acc']*100:3.0f}% (m={tr['mean_margin']:+.2f})",
                flush=True,
            )
            iv = None
            if pname in ("P2_zo47_PureCore_oOFF_shOFF", "P3_T7_PureCore_oOFF_shOFF"):
                iv = run_full_4room_socratic_gpu(engine, ops_use, label=pname, max_new_tokens=96)
            part1_res[pname] = {"probe_summary": sc, "interview_4room": iv}

        _restore_orig()
        del ops47, meta47, ops52, meta52, ops_t7
        torch.cuda.empty_cache()
        print(f"  Part 1 complete in {time.time() - tp1:.1f}s!", flush=True)
    del orig_w

    # =========================================================================
    # PART 2: BRAND-NEW 40L `< 2.96B` STANDALONE ANCHORED-`ExactPrune` FORGE (`o_proj=OFF, sh_down=OFF`, `HCOnly 0.995`!)
    # =========================================================================
    print("\n" + "=" * 96, flush=True)
    print(f"PART 2: 40L `< 2.96B` ANCHORED-EXACTPRUNE FORGE [{args.tag}] (`o_proj=OFF, sh_down=OFF, HCOnly=-172M`!)", flush=True)
    print("=" * 96, flush=True)
    tp2 = time.time()
    river = build_or_load_public_clean_river(engine.tokenizer, cache_path=PUBLIC_RIVER_CACHE)
    ids_all, am_all = river["ids"], river["am"]
    n_tr_d, n_va_d = int(river["n_tr"]), int(river["n_va"])
    B, T_max = int(ids_all.shape[0]), int(ids_all.shape[1])

    # 2A. Lossless Sink-Inclusive `HCOnly (0.995)` Backbone SVD (`-172M`, leaves ALL QKV/Z/Q/O/SharedExpert 100.0% PRISTINE!)
    cov_ahc_dy = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_ahc_ux = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_dy = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cov_mhc_ux = [torch.zeros((256, 256), dtype=torch.float64, device=dev) for _ in range(R)]
    cur_m: List[Any] = [None]
    n_tok_bb = 0
    hks = []
    def _mk_oh(st_l: List[torch.Tensor], li: int):
        def _h(_m, _i, o):
            if cur_m[0] is not None:
                y = o.reshape(-1, 256)[cur_m[0]].double()
                st_l[li].addmm_(y.T, y)
        return _h

    def _mk_ih(st_l: List[torch.Tensor], li: int):
        def _h(_m, i, _o):
            if cur_m[0] is not None:
                x = i[0].reshape(-1, 256)[cur_m[0]].double()
                st_l[li].addmm_(x.T, x)
        return _h

    for L in range(R):
        lay = engine.layers[L]
        hks.append(lay.attn_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_ahc_dy, L)))
        hks.append(lay.attn_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_ahc_ux, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_down.register_forward_hook(_mk_oh(cov_mhc_dy, L)))
        hks.append(lay.mlp_hyper_connection.input_mix_weight_up.register_forward_hook(_mk_ih(cov_mhc_ux, L)))
    for i0 in range(0, min(96, n_tr_d), 16):
        i1 = min(i0 + 16, min(96, n_tr_d))
        ib, ab = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
        cur_m[0] = (ab > 0).reshape(-1)
        n_tok_bb += int(cur_m[0].sum().item())
        _ = engine.forward_with_editor(ib, attention_mask=ab, record_layers=())
        cur_m[0] = None
    for hk in hks:
        hk.remove()
    inv_nb = 1.0 / float(max(n_tok_bb, 1))
    bb_export_sd: Dict[str, torch.Tensor] = {}
    bb_saved_params = 0
    for L in range(R):
        lay = engine.layers[L]
        for nm, mod, kind, cm in [
            ("ahc_down", lay.attn_hyper_connection.input_mix_weight_down, "out", cov_ahc_dy[L] * inv_nb),
            ("ahc_up", lay.attn_hyper_connection.input_mix_weight_up, "in", sqrt_psd_fp64(cov_ahc_ux[L] * inv_nb)),
            ("mhc_down", lay.mlp_hyper_connection.input_mix_weight_down, "out", cov_mhc_dy[L] * inv_nb),
            ("mhc_up", lay.mlp_hyper_connection.input_mix_weight_up, "in", sqrt_psd_fp64(cov_mhc_ux[L] * inv_nb)),
        ]:
            Bf, Af, st = factorize_weighted_from_input_cov(mod.weight.data, cm, 0.995) if kind == "in" else factorize_weighted_from_output_cov(mod.weight.data, cm, 0.995)
            if Bf is not None and Af is not None:
                mod.weight.data.copy_((Bf @ Af).to(dev, dtype=engine.dtype))
                bb_export_sd[f"L{L:02d}.bb_{nm}_B"] = Bf.to(torch.bfloat16).cpu().contiguous()
                bb_export_sd[f"L{L:02d}.bb_{nm}_A"] = Af.to(torch.bfloat16).cpu().contiguous()
            bb_saved_params += int(st["raw_p"] - st["kept_p"])
    del cov_ahc_dy, cov_ahc_ux, cov_mhc_dy, cov_mhc_ux
    print(f"  [HCOnly 0.995 SVD] saved -{bb_saved_params/1e9:.4f}B (1.7872B -> {(1_787_200_000 - bb_saved_params)/1e9:.4f}B!)", flush=True)

    # 2B. Schedule & Target RMS Calibration (`0-9: T=0.50, 10-19: T=0.60, 20-39: T=1.25 Mir=1.28`)
    m_sched = parse_m_schedule("0-0:4096,1-9:7680,10-19:4352,20-29:1536,30-39:768", R=R)
    t_sched = parse_target_schedule("0-9:0.50:0.0,10-19:0.60:0.0,20-39:1.25:1.28", R=R)

    cal_x_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    raw_sq = [0.0] * R
    raw_cnt = [0] * R
    for i0 in range(0, min(96, n_tr_d), 16):
        i1 = min(i0 + 16, min(96, n_tr_d))
        ro = engine.forward_with_editor(ids_all[i0:i1].to(dev), attention_mask=am_all[i0:i1].to(dev), record_layers=list(range(R)))
        mm = am_all[i0:i1].clone()
        mm[:, :4] = 0
        vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
        if vi.numel() > 0:
            for L in range(R):
                ym = ro["moe_out"][L].reshape(-1, D)[vi].float()
                raw_sq[L] += float(ym.pow(2).sum().item())
                raw_cnt[L] += int(ym.numel())
                cal_x_L[L].append(ro["m_in"][L].reshape(-1, D)[vi].to(torch.bfloat16).cpu())
        del ro
    scs_target: List[float] = []
    for L in range(R):
        tp_L, mc_L = t_sched[L]
        mc_opt = None if mc_L <= 0.0 else mc_L
        xc = torch.cat(cal_x_L[L], dim=0)[:4096].float().to(dev)
        cal_x_L[L].clear()
        ch_L = _dequant_chunks(engine.moe_nf4[L], dev)
        y_s = eval_chunks_mode(ch_L, xc, engine.layers[L].mlp.gate.weight, "soft", tp_L, mc_opt, 1.0)
        r_raw = math.sqrt(max(raw_sq[L] / max(raw_cnt[L], 1), 1e-12))
        scs_target.append(min(10.0, max(0.5, r_raw / float(y_s.pow(2).mean().sqrt().clamp_min(1e-6).item()))))
        del ch_L, xc, y_s
    print(f"  Calibrated 40L target scales (mean={sum(scs_target)/R:.2f}) in {time.time() - tp2:.1f}s!", flush=True)

    # 2C. Build valid token index maps (`keep_sink_stride=16` on clean river)
    mb = 32
    n_mb = (B + mb - 1) // mb
    tr_idx, va_idx, ood_idx = [], [], []
    off = 0
    for k in range(n_mb):
        i0, i1 = k * mb, min((k + 1) * mb, B)
        ba = am_all[i0:i1]
        v_loc = ba.reshape(-1).bool()
        nv = int(v_loc.sum().item())
        doc_g = torch.arange(i0, i1).unsqueeze(1).expand(i1 - i0, T_max).reshape(-1)[v_loc]
        pos_g = torch.arange(T_max).unsqueeze(0).expand(i1 - i0, T_max).reshape(-1)[v_loc]
        keep = (pos_g >= 4) | ((doc_g % 16) == 0)
        tr_idx.append(off + torch.nonzero(keep & (doc_g < n_tr_d), as_tuple=False).squeeze(-1))
        va_idx.append(off + torch.nonzero(keep & (doc_g >= n_tr_d) & (doc_g < n_tr_d + n_va_d), as_tuple=False).squeeze(-1))
        ood_idx.append(off + torch.nonzero((pos_g >= 4) & (doc_g >= n_tr_d + n_va_d), as_tuple=False).squeeze(-1))
        off += nv
    N_tot = off
    tr_v, va_v, ood_v = torch.cat(tr_idx), torch.cat(va_idx), torch.cat(ood_idx)

    # 2D. 40-Layer Clean Anchored-`ExactPrune` Forge (`o_proj=OFF, sh_down=OFF`, `h_ora := h_rcm` at L20 only for clean back-20!)
    h_ora_mb: List[torch.Tensor] = []
    h_rcm_mb: List[torch.Tensor] = []
    for k in range(n_mb):
        i0, i1 = k * mb, min((k + 1) * mb, B)
        h0 = engine.embed_tokens(ids_all[i0:i1].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        h_ora_mb.append(h0)
        h_rcm_mb.append(h0.clone())

    ops_ep: List[UniSwiGLUCoreOp] = []
    export_sd: Dict[str, torch.Tensor] = {}
    layer_reps: List[Dict[str, Any]] = []
    tot_core_params = 0

    for L in range(R):
        t_L = time.time()
        lay = engine.layers[L]
        rw_L = lay.mlp.gate.weight
        rw_f = rw_L.float()
        se = lay.mlp.shared_expert
        tp_L, mc_L = t_sched[L]
        mc_opt = None if mc_L <= 0.0 else mc_L
        sc_L = scs_target[L]
        M_L = m_sched[L]

        if L == 20:
            h_ora_mb = [t.clone() for t in h_rcm_mb]
            print("  [BRANCH-ORACLE SYNC @ L20] h_ora := h_rcm", flush=True)

        chunks_L = _dequant_chunks(engine.moe_nf4[L], dev)
        tfn = lambda xi, _tp=tp_L, _mc=mc_opt, _sc=sc_L: eval_chunks_mode(chunks_L, xi, rw_L, "soft", _tp, _mc, _sc)
        pfn = lambda xi, _tp=tp_L: F.softmax(F.linear(xi.float(), rw_f) / float(_tp), dim=-1)

        # Roll Oracle & RCM cleanly (ZERO o_proj / shared_expert mutation!)
        x_ora_v = torch.empty((N_tot, D), dtype=torch.float32)
        y_ora_v = torch.empty((N_tot, D), dtype=torch.float32)
        x_rcm_v = torch.empty((N_tot, D), dtype=torch.float32)
        rcm_hm, rcm_mi, rcm_min = [], [], []
        vc = 0
        for k in range(n_mb):
            i0, i1 = k * mb, min((k + 1) * mb, B)
            bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            v_loc = ba.reshape(-1).bool()
            nv = int(v_loc.sum().item())

            ho = h_ora_mb[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                ho = ho + engine.ple_absorber(bi, ho, engine.embed_tokens.weight).to(engine.dtype)
            ao_in, ha_o, ai_o = lay.attn_hyper_connection(ho)
            ao = lay.linear_attn(ao_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(ao_in, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa_o = ha_o + (ao.unsqueeze(-2) * ai_o.unsqueeze(-1)).flatten(-2)
            mo_in, hm_o, mi_o = lay.mlp_hyper_connection(hpa_o)
            mo_f = mo_in.reshape(-1, D)
            sh_o = (F.sigmoid(lay.mlp.shared_expert_gate(mo_f)) * se(mo_f)).float()
            yo_all = tfn(mo_f)
            h_ora_mb[k] = (hm_o + ((yo_all + sh_o).to(engine.dtype).view(i1 - i0, T_max, D).unsqueeze(-2) * mi_o.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            x_ora_v[vc : vc + nv] = mo_f[v_loc].float().cpu()
            y_ora_v[vc : vc + nv] = yo_all[v_loc].cpu()

            hr = h_rcm_mb[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
            ar_in, ha_r, ai_r = lay.attn_hyper_connection(hr)
            ar = lay.linear_attn(ar_in, cache=None, attention_mask=conv_b) if lay.layer_type == "linear_attention" else lay.self_attn(ar_in, pe_b, attention_mask=idx_b, cache=None)[0]
            hpa_r = ha_r + (ar.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2)
            mr_in, hm_r, mi_r = lay.mlp_hyper_connection(hpa_r)
            mr_f = mr_in.reshape(-1, D)
            x_rcm_v[vc : vc + nv] = mr_f[v_loc].float().cpu()
            rcm_hm.append(hm_r.to(torch.float16).cpu())
            rcm_mi.append(mi_r.to(torch.float16).cpu())
            rcm_min.append(mr_f.to(torch.float16).cpu())
            vc += nv

        in_h = eval_field_metrics(x_ora_v[ood_v], x_rcm_v[ood_v])
        x_ora_tr = x_ora_v[tr_v].to(dev)
        y_ora_tr = y_ora_v[tr_v].to(dev)
        x_rcm_tr = x_rcm_v[tr_v].to(dev)
        x_va_L = x_rcm_v[va_v].to(dev)
        x_od_L = x_rcm_v[ood_v].to(dev)
        y_od_L = y_ora_v[ood_v].to(dev)
        if L > 0:
            use_r = (torch.arange(tr_v.numel(), device=dev) % 2 == 0)
            x_tr_L = torch.where(use_r.unsqueeze(1), x_rcm_tr, x_ora_tr)
            y_tr_L = y_ora_tr
            y_va_L = y_ora_v[va_v].to(dev)
            y_va_fn_L = tfn(x_va_L)
        else:
            x_tr_L, y_tr_L = x_ora_tr, y_ora_tr
            y_va_L = y_ora_v[va_v].to(dev)
            y_va_fn_L = y_va_L

        p_tr_L, p_va_L = pfn(x_tr_L), pfn(x_va_L)
        mu_L, S_half_L = build_river_geometry(x_tr_L)
        xe = draw_weight_anchored_river_batch(x_tr_L, mu_L, S_half_L, n_local=32768, n_global=8192, sigma_local=0.25, seed=5800 + L)
        pe, ye = pfn(xe), tfn(xe)

        G0, U0, D0, e_idx = select_exact_prune_neurons(chunks_L, x_tr_L[:8192], p_tr_L[:8192], M=M_L, mirror_cap=mc_L, scale_L=sc_L)
        del chunks_L
        fit = fit_anchored_exact_prune_layer(
            x_tr_L, p_tr_L, y_tr_L, x_va_L, p_va_L, y_va_L, G0, U0, D0, e_idx,
            mirror_cap=mc_L, x_extra=xe, p_extra=pe, y_extra=ye,
        )
        del xe, pe, ye, D0

        # Pack natively into `UniSwiGLUCoreOp` (exact 1-hot `r_mat`, `full_router_probs=True`, `no_dc == 0.0`!)
        R_1hot = torch.zeros((int(G0.shape[0]), E), dtype=torch.bfloat16, device=dev)
        R_1hot[torch.arange(int(G0.shape[0]), device=dev), e_idx] = 1.0
        op_L = UniSwiGLUCoreOp(
            w0=fit["w0"].to(torch.bfloat16), g_mat=G0.to(torch.bfloat16), u_mat=U0.to(torch.bfloat16),
            d_mat=fit["D_mat"].to(torch.bfloat16), r_mat=R_1hot,
            p_bar=torch.zeros((E,), dtype=torch.float32, device=dev),
            c_route=torch.empty((0,), dtype=torch.float32, device=dev),
            inv_pc_rms=1.0, chart_temp=tp_L, mirror_cap=mc_L, out_scale=1.0,
        ).to(dev)
        del G0, U0, R_1hot, e_idx

        # Calibrate gentle `out_scale` (`rms_power=0.35, max_out_scale=1.12`) strictly on clean river `x_va_L`!
        pred_va = torch.empty_like(x_va_L)
        for i0 in range(0, int(x_va_L.shape[0]), 4096):
            i1 = min(i0 + 4096, int(x_va_L.shape[0]))
            xb = x_va_L[i0:i1].bfloat16()
            pred_va[i0:i1] = op_L(xb, xb, F.linear(xb, rw_L)).float()
        va_fn_m = eval_field_metrics(y_va_fn_L, pred_va)
        out_sc = min(1.12, max(1.0, (1.0 / va_fn_m["rms_ratio"]) ** 0.35)) if va_fn_m["rms_ratio"] > 0.35 else 1.0
        op_L.out_scale = float(out_sc)

        z0 = torch.zeros((2, D), dtype=engine.dtype, device=dev)
        assert float(op_L(z0, z0, F.linear(z0, rw_L)).abs().max().item()) == 0.0

        pred_od = torch.empty_like(x_od_L)
        for i0 in range(0, int(x_od_L.shape[0]), 4096):
            i1 = min(i0 + 4096, int(x_od_L.shape[0]))
            xb = x_od_L[i0:i1].bfloat16()
            pred_od[i0:i1] = op_L(xb, xb, F.linear(xb, rw_L)).float()
        od_m = eval_field_metrics(y_od_L, pred_od)

        pack_us_op_v2(op_L, L, export_sd, dW_sh_down=None, dW_o_proj=None)
        tot_core_params += sum(b.numel() for b in op_L.buffers())

        for k in range(n_mb):
            i0, i1 = k * mb, min((k + 1) * mb, B)
            m_f = rcm_min[k].to(dev, dtype=engine.dtype)
            c_f = op_L(m_f, m_f, F.linear(m_f, rw_L)).float()
            sh_f = (F.sigmoid(lay.mlp.shared_expert_gate(m_f)) * se(m_f)).float()
            mo_tot = (c_f + sh_f).to(engine.dtype).view(i1 - i0, T_max, D)
            h_rcm_mb[k] = (rcm_hm[k].to(dev, dtype=engine.dtype) + (mo_tot.unsqueeze(-2) * rcm_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
        ops_ep.append(op_L.cpu())

        dt_L = time.time() - t_L
        rep = {
            "L": L, "M": M_L, "T": tp_L, "cap": mc_L, "in_cos": round(in_h["cos"], 4),
            "fn_va_r2": round(va_fn_m["r2"], 4), "rms": round(va_fn_m["rms_ratio"], 3),
            "sc": round(out_sc, 3), "ood_r2": round(od_m["r2"], 4), "rel": fit["best_rel"], "s": round(dt_L, 1),
        }
        layer_reps.append(rep)
        print(
            f"  [EP L{L:02d}/39 M={M_L:<4d} T={tp_L:.2f} c={mc_L:.2f} ({dt_L:4.1f}s)] "
            f"in_cos={rep['in_cos']:.4f} | fn_va={rep['fn_va_r2']:.4f} (rms={rep['rms']:.3f}, sc={rep['sc']:.2f}) | ood_R2={rep['ood_r2']:.4f}",
            flush=True,
        )
        del rcm_hm, rcm_mi, rcm_min, x_ora_v, y_ora_v, x_rcm_v, x_ora_tr, y_ora_tr, x_rcm_tr, x_tr_L, y_tr_L, x_va_L, y_va_L, y_va_fn_L, x_od_L, y_od_L, pred_va, pred_od
        torch.cuda.empty_cache()

    del h_ora_mb, h_rcm_mb
    export_sd.update(bb_export_sd)
    bb_B = round((1_787_200_000 - bb_saved_params) / 1e9, 4)
    core_B = round(tot_core_params / 1e9, 4)
    total_B = round(bb_B + 0.2826 + core_B, 4)
    ckpt_p = out_dir / f"rcm_{args.tag}_40L.safetensors"
    save_safetensors(export_sd, str(ckpt_p))
    print(f"\n[EP FORGE COMPLETE in {(time.time()-tp2)/60.0:.2f} min] bb={bb_B}B + vocab/ple=0.2826B + core={core_B}B => TOTAL={total_B}B -> {ckpt_p}", flush=True)

    ops_ep = [op.to(dev) for op in ops_ep]
    # Exact determinism + 26 probes (`mult=1.00` FIXED!)
    sc1 = _eval_probes_ops(ops_ep)
    sc2 = _eval_probes_ops(ops_ep)
    assert sc1["overall_reasoning"]["mean_prob"] == sc2["overall_reasoning"]["mean_prob"]
    ov, tr = sc1["overall_reasoning"], sc1["trivia_trap"]
    print(
        f"  >>> [{args.tag} ({total_B}B, mult=1.00 FIXED)] Ded={sc1['deduction']['choice_acc']*100:3.0f}% CF={sc1['counterfactual']['choice_acc']*100:3.0f}% "
        f"Code={sc1['code_state']['choice_acc']*100:3.0f}% | REAS={ov['choice_acc']*100:5.1f}% (p={ov['mean_prob']:.2f}, col={ov['top1_collapse_rate']*100:3.0f}%) | "
        f"Triv={tr['top1_acc']*100:3.0f}% (p={tr['mean_prob']:.2f}, m={tr['mean_margin']:+.2f})",
        flush=True,
    )
    ep_4room = run_full_4room_socratic_gpu(engine, ops_ep, label=f"{args.tag} ({total_B}B)", max_new_tokens=96)
    ep_sealed = None
    if ep_4room["mean_rep4"] < 0.12 and (not ep_4room["trivia_leaked"]):
        print(f"\n  [EP PASSED FLUENCY & 0%-TRIVIA GATE (rep4={ep_4room['mean_rep4']:.3f}) -> RUNNING STRICTLY SEALED BLIND VERIFICATION!]", flush=True)
        ep_sealed = run_sealed_blind_socratic_gpu(engine, ops_ep, label=f"{args.tag} ({total_B}B)", max_new_tokens=112)

    payload = {
        "phase": "iter58_loop_cure_and_exactprune_40L",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "part1_loop_cure_autopsy": part1_res,
        "part2_exactprune": {
            "tag": args.tag,
            "total_params_B": total_B,
            "core_params_B": core_B,
            "backbone_B": bb_B,
            "ckpt_path": str(ckpt_p),
            "probe_summary": sc1,
            "layers": layer_reps,
            "interview_4room": ep_4room,
            "sealed_blind_interview": ep_sealed,
        },
    }
    _atomic_json_save(payload, out_json)
    print(f"\n[iter58] ALL COMPLETE in {(time.time()-t_all)/60.0:.2f} min! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
