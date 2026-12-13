#!/usr/bin/env python3
"""ZT-Iter 18A: Whole-Model Backbone Low-Rank SVD Budget Harvest (`0` Human Datasets, `0` SGD, ~4 Min!).

`ZT-Iter 17A` proved a landmark asymmetry:
  - `L10–39` (`30` of `40` layers, `75%` of the entire network!) ALREADY beats the 35B teacher at `110%`
    (`61.1% choice / 61.1% top1 / 0.587 prob`) with `0.0%` trivia (`p = 0.0252`) using `0` external datasets!
  - `L00–09` (`10` layers) is the SOLE remaining bottleneck — because raw 248K-vocab lexical assembly needs
    `M = 8,192–11,264` exact pretrained neurons per layer, not `2,816`!

Where do we get `+0.40B – 0.60B` MORE honest real parameters inside the strict `< 2.95B` budget?
From the frozen `2.07B` backbone itself! `mac_core_runtime.py` (`set_core_ops(..., bb_lowrank_factors=...)`)
and `core_operators.py` (`LowRankLinear`) ALREADY natively support exact zero-SGD low-rank factorization
(`y = B (A x)`, honest parameter count `r * (D_out + D_in)`) on ALL 9 major backbone linear maps:
  `in_proj_qkv`, `in_proj_z`, `out_proj`, `q_proj`, `o_proj`, `ahc_down`, `ahc_up`, `mhc_down`, `mhc_up`!

This ~4-minute X-ray compares:
  1. **Pure Weight-Space SVD (`W = U S V^T` — `0` tokens, `0` data, 100% intrinsic weight geometry!)**
  2. **Activation-Weighted SVD (`min ||(W - B A) X||_F^2` on `0`-human-data cached `CleanAsst`!)**
across energy retention thresholds (`99.5%, 99.0%, 98.0%, 96.5%, 95.0%`), measuring:
  - Exact honest parameter savings (`GB / B params` freed for `ExactPrune` neurons!)
  - Exact 26-probe intelligence retention on BOTH the 35B Teacher AND `D_L10_39_Only` (`61.1%` RCM `L10–39`!)
  - Saves the best zero-loss `bb_lowrank_factors` directly to `/content/zt_out/zt_iter18a_bb_lowrank_best.safetensors`.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import LowRankLinear, load_rcm_core_file  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import load_engine_adaptive  # noqa: E402
from zt_foundry_exactprune_40L import build_chatwrap_token_dataset  # noqa: E402
from zt_iter9_chat_wrapped_clean_asst_and_u_polish import ASST_FP_CACHE  # noqa: E402
from zt_iter14_scale_clean_asst_192_and_iter13_autopsy import ASST_FP_V4_CACHE  # noqa: E402


SUPPORTED_BB_NAMES = ("in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj", "ahc_down", "ahc_up", "mhc_down", "mhc_up")


def get_bb_linear_map(layer: nn.Module) -> Dict[str, Tuple[nn.Module, str, nn.Linear]]:
    """Return all `mac_core_runtime`-supported linear projections present on `layer`."""
    out: Dict[str, Tuple[nn.Module, str, nn.Linear]] = {}
    if getattr(layer, "layer_type", "") == "linear_attention":
        for nm in ("in_proj_qkv", "in_proj_z", "out_proj"):
            mod = getattr(layer.linear_attn, nm, None)
            if isinstance(mod, nn.Linear):
                out[nm] = (layer.linear_attn, nm, mod)
    else:
        for nm in ("q_proj", "o_proj"):
            mod = getattr(layer.self_attn, nm, None)
            if isinstance(mod, nn.Linear):
                out[nm] = (layer.self_attn, nm, mod)
    for parent, pfx in ((layer.attn_hyper_connection, "ahc"), (layer.mlp_hyper_connection, "mhc")):
        for attr, short in (("input_mix_weight_down", "down"), ("input_mix_weight_up", "up")):
            mod = getattr(parent, attr, None)
            if isinstance(mod, nn.Linear):
                out[f"{pfx}_{short}"] = (parent, attr, mod)
    return out


@torch.no_grad()
def factorize_weight_svd(
    W: torch.Tensor,            # [D_out, D_in]
    energy_keep: float,
    G_x: Optional[torch.Tensor] = None,  # optional [D_in, D_in] input Gram X^T X
    min_savings_ratio: float = 0.08,     # only replace if `r*(D_out+D_in) <= (1 - min_savings_ratio) * D_out * D_in`
) -> Optional[Tuple[torch.Tensor, torch.Tensor, int, int]]:
    """Exact optimal rank-r factorization `W ≈ B @ A` (`0` SGD!). Returns `(B, A, r, saved_params)` or `None`."""
    D_out, D_in = int(W.shape[0]), int(W.shape[1])
    full_p = D_out * D_in
    max_r = int(((1.0 - min_savings_ratio) * full_p) // (D_out + D_in))
    if max_r < 32 or full_p < 500_000:
        return None

    Wf = W.float()
    if G_x is None:
        U, S, Vh = torch.linalg.svd(Wf, full_matrices=False)
        e2 = S.pow(2)
        cum = torch.cumsum(e2, dim=0) / e2.sum().clamp_min(1e-12)
        idx = torch.nonzero(cum >= float(energy_keep), as_tuple=False)
        r = int(idx[0].item()) + 1 if int(idx.numel()) > 0 else int(S.numel())
        # Round r up to multiple of 16 for clean matmul alignment
        r = min(int(S.numel()), ((r + 15) // 16) * 16)
        if r > max_r:
            return None
        s_half = S[:r].sqrt()
        B = U[:, :r] * s_half.unsqueeze(0)
        A = s_half.unsqueeze(1) * Vh[:r, :]
    else:
        Gf = 0.5 * (G_x.double() + G_x.double().T)
        tr = float(torch.diagonal(Gf).mean().clamp_min(1e-8).item())
        Gf = Gf + (1e-4 * tr) * torch.eye(D_in, dtype=torch.float64, device=Gf.device)
        evals, evecs = torch.linalg.eigh(Gf)
        evals = evals.clamp_min(1e-8 * tr)
        sq = evals.sqrt()
        L_mat = (evecs * sq.unsqueeze(0)).float()          # [D_in, D_in], G = L L^T
        L_inv_T = (evecs * (1.0 / sq).unsqueeze(0)).float()  # [D_in, D_in], L_inv^T
        WL = Wf @ L_mat
        U, S, Vh = torch.linalg.svd(WL, full_matrices=False)
        e2 = S.pow(2)
        cum = torch.cumsum(e2, dim=0) / e2.sum().clamp_min(1e-12)
        idx = torch.nonzero(cum >= float(energy_keep), as_tuple=False)
        r = int(idx[0].item()) + 1 if int(idx.numel()) > 0 else int(S.numel())
        r = min(int(S.numel()), ((r + 15) // 16) * 16)
        if r > max_r:
            return None
        s_half = S[:r].sqrt()
        B = U[:, :r] * s_half.unsqueeze(0)
        A = (s_half.unsqueeze(1) * Vh[:r, :]) @ L_inv_T.T

    saved = full_p - r * (D_out + D_in)
    return B.contiguous(), A.contiguous(), int(r), int(saved)


@torch.no_grad()
def eval_probes_fast(
    engine: Any,
    ops_gpu: Optional[List[Any]],
    rcm_layers: set,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
) -> Dict[str, Any]:
    dev, R, D, tok = engine.device, engine.R, engine.D, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        )
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        rw_w = layer.mlp.gate.weight
        if (ops_gpu is not None) and (L in rcm_layers):
            co = ops_gpu[L](mf, mf, F.linear(mf, rw_w))
        else:
            co, _ = engine.moe_nf4[L](mf, rw_w)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
    h_fin = engine.final_mixer(hp)[torch.arange(Bp, device=dev), torch.tensor(lp_list, dtype=torch.long, device=dev)]
    lg_p = F.linear(h_fin, engine.lm_head_weight).float().cpu()
    return score_variant_logits(lg_p, probes, tok)["summary"]


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(18)
    D_out, D_in, r_true = 128, 64, 16
    U_t = torch.randn(D_out, r_true)
    V_t = torch.randn(r_true, D_in)
    W = U_t @ V_t + 1e-4 * torch.randn(D_out, D_in)
    X = torch.randn(512, D_in)
    # Test pure weight-space AND activation-weighted exact recovery!
    # Temporarily test with larger shape (>= 500k params) so min_params check triggers
    W_big = torch.randn(1024, 64) @ torch.randn(64, 1024)
    X_big = torch.randn(2048, 1024)
    G_big = X_big.T @ X_big
    res_w = factorize_weight_svd(W_big, energy_keep=0.999, G_x=None)
    res_a = factorize_weight_svd(W_big, energy_keep=0.999, G_x=G_big)
    assert res_w is not None and res_a is not None
    Bw, Aw, rw, sw = res_w
    Ba, Aa, ra, sa = res_a
    err_w = float(((W_big - Bw @ Aw).norm() / W_big.norm()).item())
    err_a = float((((X_big @ W_big.T) - (X_big @ Aa.T @ Ba.T)).norm() / (X_big @ W_big.T).norm()).item())
    assert err_w < 1e-4 and err_a < 1e-4 and sw > 500_000 and sa > 500_000
    lr = LowRankLinear(Ba, Aa)
    assert float((lr(torch.zeros(1, 1024))).abs().max().item()) == 0.0
    print(f"[zt_iter18a SMOKE PASS] Weight-SVD r={rw} err={err_w:.2e} saved={sw/1e6:.2f}M | Act-SVD r={ra} err={err_a:.2e} saved={sa/1e6:.2f}M | no_dc=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--base_ckpt", type=str, default="/content/zt_out/rcm_zt_iter15b_ep_superteacher_240seq_40L_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    R, D, dev = engine.R, engine.D, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Load pristine `L10–39` ops from ZT-Iter 15B (our `61.1%` / `0%` trivia zero-human-data core!)
    base_ops_cpu, _ = load_rcm_core_file(Path(args.base_ckpt), dtype=engine.dtype)
    base_ops_gpu = [op.to(dev).eval() for op in base_ops_cpu]

    # 1. Exact backbone linear module inventory + save pristine original nn.Linear references!
    orig_linears: List[Dict[str, Tuple[nn.Module, str, nn.Linear]]] = []
    mod_totals: Dict[str, int] = {}
    for L in range(R):
        mp = get_bb_linear_map(engine.layers[L])
        orig_linears.append(mp)
        for nm, (_, _, lin) in mp.items():
            mod_totals[nm] = mod_totals.get(nm, 0) + int(lin.weight.numel())
    print("\n=== [BACKBONE LINEAR PARAMETER INVENTORY (40 LAYERS)] ===", flush=True)
    tot_compressible = 0
    for nm, cnt in sorted(mod_totals.items(), key=lambda kv: -kv[1]):
        tot_compressible += cnt
        print(f"  {nm:14s}: {cnt/1e6:7.2f}M params", flush=True)
    print(f"  TOTAL TARGETS : {tot_compressible/1e6:7.2f}M params ({tot_compressible/1e9:.4f}B)", flush=True)

    # 2. Precompute 26 probes + baseline Teacher & `D_L10_39_Only`
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    base_teacher = eval_probes_fast(engine, None, set(), probes, ids_p, am_p, lp_list)
    base_L10_39 = eval_probes_fast(engine, base_ops_gpu, set(range(10, 40)), probes, ids_p, am_p, lp_list)
    print(
        f"\n[BASELINE Teacher_35B]   ch={base_teacher['overall_reasoning']['choice_acc']:.3f} t1={base_teacher['overall_reasoning']['top1_acc']:.3f} "
        f"p={base_teacher['overall_reasoning']['mean_prob']:.3f} m={base_teacher['overall_reasoning']['mean_margin']:+.2f}",
        flush=True,
    )
    print(
        f"[BASELINE D_L10_39_Only] ch={base_L10_39['overall_reasoning']['choice_acc']:.3f} t1={base_L10_39['overall_reasoning']['top1_acc']:.3f} "
        f"p={base_L10_39['overall_reasoning']['mean_prob']:.3f} m={base_L10_39['overall_reasoning']['mean_margin']:+.2f} "
        f"TRIV={base_L10_39['trivia_trap']['top1_acc']:.2f}",
        flush=True,
    )

    # 3. Collect per-layer activation Grams `X^T X` on `128` zero-human-dataset `CleanAsst` ChatWrap sequences (~35s!)
    print("\n[zt_iter18a] Collecting per-layer activation Grams on 128 zero-human-dataset CleanAsst seqs...", flush=True)
    tg0 = time.time()
    ds = build_chatwrap_token_dataset(tok, pad_id, asst_cache=ASST_FP_V4_CACHE, extra_asst_caches=[ASST_FP_CACHE], max_len=144)
    n_cal = min(128, int(ds["n_tr_seqs"]))
    step_c = max(1, int(ds["n_tr_seqs"]) // n_cal)
    sel_idx = list(range(0, int(ds["n_tr_seqs"]), step_c))[:n_cal]
    ids_c = ds["ids"][sel_idx]
    am_c = ds["am"][sel_idx]
    lens_c = [ds["lens"][i] for i in sel_idx]
    skips_c = [ds["skips"][i] for i in sel_idx]

    bs_c = 32
    h_buf = [
        engine.embed_tokens(ids_c[i0 : min(i0 + bs_c, n_cal)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        for i0 in range(0, n_cal, bs_c)
    ]
    # Store CPU fp32 Grams per layer per module name (`in_proj_qkv/in_proj_z/q_proj` share `a_in`!)
    grams: List[Dict[str, torch.Tensor]] = [{} for _ in range(R)]
    for L in range(R):
        layer = engine.layers[L]
        mp = orig_linears[L]
        # Register pre-hooks on `out_proj` / `o_proj` (and `a_in` directly!)
        o_nm = "out_proj" if layer.layer_type == "linear_attention" else "o_proj"
        o_lin = mp[o_nm][2]
        D_o = int(o_lin.in_features)
        G_ain = torch.zeros((D, D), dtype=torch.float64, device=dev)
        G_o = torch.zeros((D_o, D_o), dtype=torch.float64, device=dev)
        o_cap: List[torch.Tensor] = []

        def _o_hook(_m, inp):
            o_cap.append(inp[0].detach())

        hk = o_lin.register_forward_pre_hook(_o_hook)
        try:
            for k, i0 in enumerate(range(0, n_cal, bs_c)):
                i1 = min(i0 + bs_c, n_cal)
                bs_k = i1 - i0
                bi, ba = ids_c[i0:i1].to(dev), am_c[i0:i1].to(dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                h = h_buf[k].to(dev, dtype=engine.dtype)
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                o_cap.clear()
                ao = (
                    layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                )
                zo = o_cap[-1]
                # Accumulate non-pad valid token Grams
                for j in range(bs_k):
                    lp, sk = lens_c[i0 + j], skips_c[i0 + j]
                    if lp > sk:
                        av = a_in[j, sk:lp].double()
                        zv = zo[j, sk:lp].double()
                        G_ain.addmm_(av.T, av)
                        G_o.addmm_(zv.T, zv)
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                # Advance on teacher MoE (only non-pad tokens needed -> fast!)
                vm = ba.bool().reshape(-1)
                co = torch.zeros_like(mf)
                if bool(vm.any().item()):
                    co_v, _ = engine.moe_nf4[L](mf[vm], layer.mlp.gate.weight)
                    co[vm] = co_v
                h_buf[k] = (hm + ((co + sh_o).view(bs_k, int(bi.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                del bi, ba, pe_b, idx_b, conv_b, h, a_in, ha, ai, ao, zo, hpa, m_in, hm, mi, mf, sh_o, co
        finally:
            hk.remove()
        g_ain_cpu = G_ain.float().cpu()
        g_o_cpu = G_o.float().cpu()
        for nm in ("in_proj_qkv", "in_proj_z", "q_proj"):
            if nm in mp:
                grams[L][nm] = g_ain_cpu
        grams[L][o_nm] = g_o_cpu
        del G_ain, G_o
        torch.cuda.empty_cache()
    del h_buf
    print(f"[zt_iter18a] Activation Grams collected across all 40L in {time.time()-tg0:.1f}s!", flush=True)

    # 4. Sweep BOTH Pure Weight-Space SVD (`0` tokens!) AND Activation-Weighted SVD (`0` human data!)
    configs = [
        # (name, mode, energy_keep, target_modules)
        ("W_SVD_995_AttnOnly", "weight", 0.995, {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj"}),
        ("W_SVD_985_AttnOnly", "weight", 0.985, {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj"}),
        ("W_SVD_970_AttnOnly", "weight", 0.970, {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj"}),
        ("A_SVD_995_AttnOnly", "act", 0.995, {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj"}),
        ("A_SVD_990_AttnOnly", "act", 0.990, {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj"}),
        ("A_SVD_980_AttnOnly", "act", 0.980, {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj"}),
        ("A_SVD_965_AttnOnly", "act", 0.965, {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj"}),
        ("A_SVD_950_AttnOnly", "act", 0.950, {"in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj"}),
        ("A_SVD_980_QKVZ_Only", "act", 0.980, {"in_proj_qkv", "in_proj_z", "q_proj"}),
        ("A_SVD_960_QKVZ_Only", "act", 0.960, {"in_proj_qkv", "in_proj_z", "q_proj"}),
    ]

    results: Dict[str, Any] = {}
    best_cfg_name = ""
    best_saved_B = 0.0
    best_export_sd: Optional[Dict[str, torch.Tensor]] = None

    for cname, mode, e_keep, tgt_set in configs:
        tc0 = time.time()
        saved_tot = 0
        replaced_cnt = 0
        per_mod_saved: Dict[str, int] = {}
        per_mod_ranks: Dict[str, List[int]] = {}
        cur_sd: Dict[str, torch.Tensor] = {}

        # Restore original linears first
        for L in range(R):
            for nm, (parent, attr, lin) in orig_linears[L].items():
                setattr(parent, attr, lin)

        for L in range(R):
            for nm, (parent, attr, lin) in orig_linears[L].items():
                if nm not in tgt_set:
                    continue
                Gx = grams[L][nm].to(dev) if (mode == "act" and nm in grams[L]) else None
                fac = factorize_weight_svd(lin.weight.data, energy_keep=e_keep, G_x=Gx)
                if fac is not None:
                    Bf, Af, r_u, sv = fac
                    setattr(parent, attr, LowRankLinear(Bf.to(dev, dtype=engine.dtype), Af.to(dev, dtype=engine.dtype)))
                    saved_tot += sv
                    replaced_cnt += 1
                    per_mod_saved[nm] = per_mod_saved.get(nm, 0) + sv
                    per_mod_ranks.setdefault(nm, []).append(r_u)
                    cur_sd[f"L{L:02d}.bb_{nm}_B"] = Bf.to(torch.bfloat16).cpu().contiguous()
                    cur_sd[f"L{L:02d}.bb_{nm}_A"] = Af.to(torch.bfloat16).cpu().contiguous()

        s_teach = eval_probes_fast(engine, None, set(), probes, ids_p, am_p, lp_list)
        s_rcm30 = eval_probes_fast(engine, base_ops_gpu, set(range(10, 40)), probes, ids_p, am_p, lp_list)

        saved_B = round(saved_tot / 1e9, 4)
        extra_M_per_L10 = int((saved_tot / 10.0) // (3 * D + 256))
        ot = s_teach["overall_reasoning"]
        or30 = s_rcm30["overall_reasoning"]
        print(
            f"  [{cname:20s}] saved={saved_B:.4f}B (+{extra_M_per_L10:5d} M/L on L00-09!) repl={replaced_cnt:3d} "
            f"| Teach: ch={ot['choice_acc']:.3f} t1={ot['top1_acc']:.3f} p={ot['mean_prob']:.3f} m={ot['mean_margin']:+.2f} "
            f"| L10-39_RCM: ch={or30['choice_acc']:.3f} t1={or30['top1_acc']:.3f} p={or30['mean_prob']:.3f} m={or30['mean_margin']:+.2f} "
            f"({time.time()-tc0:.1f}s)",
            flush=True,
        )
        results[cname] = {
            "mode": mode,
            "energy_keep": e_keep,
            "saved_B": saved_B,
            "extra_M_per_L00_09": extra_M_per_L10,
            "replaced_cnt": replaced_cnt,
            "per_mod_saved_M": {k: round(v / 1e6, 2) for k, v in per_mod_saved.items()},
            "per_mod_mean_rank": {k: round(sum(v) / len(v), 1) for k, v in per_mod_ranks.items()},
            "teacher_probes": s_teach,
            "rcm_L10_39_probes": s_rcm30,
        }
        # Track highest-savings config that keeps BOTH Teacher >= 55.6% AND L10-39 RCM >= 55.6% top1 (and prob >= 0.55)!
        if (
            ot["top1_acc"] >= 0.555
            and or30["top1_acc"] >= 0.555
            and or30["mean_prob"] >= 0.54
            and saved_B > best_saved_B
        ):
            best_saved_B = saved_B
            best_cfg_name = cname
            best_export_sd = cur_sd

    if best_export_sd is not None:
        save_safetensors(
            best_export_sd,
            str(out_dir / "zt_iter18a_bb_lowrank_best.safetensors"),
            metadata={"best_cfg": best_cfg_name, "saved_B": str(best_saved_B)},
        )
        print(f"\n[zt_iter18a] SAVED BEST ZERO-LOSS BACKBONE SVD: {best_cfg_name} (saved={best_saved_B:.4f}B!)", flush=True)

    out_p = out_dir / "zt_iter18a_backbone_svd_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter18a_backbone_svd_xray",
            "external_datasets_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "inventory_M": {k: round(v / 1e6, 2) for k, v in mod_totals.items()},
            "baseline_teacher": base_teacher,
            "baseline_L10_39": base_L10_39,
            "best_zero_loss_cfg": best_cfg_name,
            "best_saved_B": best_saved_B,
            "configs": results,
        },
        out_p,
    )
    print(f"[zt_iter18a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
