#!/usr/bin/env python3
"""ZT-Iter 11+: Full 40-Layer `< 2.94B` Zero-External-Dataset `ExactPrune` RCM Foundry (`zt_foundry_exactprune_40L.py`).

100% ZERO External Human Datasets (`0` TinyStories, `0` Python, `0` Alpaca, `0` hand-written puzzles),
100% ZERO SGD, ZERO `best_mult` probe tuning (`core_mult = 1.0` fixed), exact `no_dc` (`F(0) == 0.0`),
exact `det = 0.0`, and 100% plug-and-play `UniSwiGLUCoreOp` export for native Apple M5 `rcm_interview.py --int4_vocab`!

Built directly on our ZT-Iter 9 + ZT-Iter 10 breakthroughs:
  - Uses Qwen4's OWN cached `loss_mask=1` Clean Assistant trajectories (`zt_asst_fp_v3.pt`, `fw_hits = 0`)
    wrapped in Qwen4's native multi-turn chat template (`format_qwen4_chat`) -> 1-turn prompt, 1-turn continuation,
    and 2-turn dialogue (`152` train / `40` val sequences, strictly source-disjoint, `0` external text!).
  - Keeps exact pretrained `(G_m, U_m)` + exact 1-hot parent router `p[:, e_idx]` (ZERO `R` distortion,
    ZERO `(G, U)` overfitting!) + scale-invariant (`p=0.5`) ridge `W_0` + tightly anchored `D_init + Delta_D`.
  - Runs a full 40-layer closed-loop rollout (`h_ora` + `h_rcm`) in **~6 MINUTES** on Colab L4,
    saves the standalone `< 2.94B` `.safetensors` checkpoint, and immediately evaluates:
      1. Full 26-probe microscope (`deduction`, `counterfactual`, `code_state`, `trivia_trap`).
      2. Full 4-Room Interactive Multi-Turn Socratic Interview on GPU (`fast_socratic_gpu_eval.py`).
      3. Optional Layer-Band Diagnostics (`Front20` vs `Back20` vs `L00_09`) if needed.
      4. Strictly Sealed Blind Suite (`sealed_unseen_socratic_eval.py`) ONLY when 4-Room Socratic passes cleanly!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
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

from core_operators import LowRankLinear, UniSwiGLUCoreOp  # noqa: E402
from fast_socratic_gpu_eval import run_full_4room_socratic_gpu  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from sealed_unseen_socratic_eval import run_sealed_blind_socratic_gpu  # noqa: E402
from smooth_core_frontier_xray import capped_silu, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_foundry_40L import pack_uniswiglu_layer, parse_schedule_int, parse_schedule_target  # noqa: E402
from zt_iter8_scale_invariant_sink_and_allocation import compute_scale_inv_weights, select_mask_balanced  # noqa: E402
from zt_iter9_chat_wrapped_clean_asst_and_u_polish import ASST_FP_CACHE, split_words_clean  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import (  # noqa: E402
    eval_true_top8_chunks,
    router_probs_any,
    score_neurons_general,
)


def build_chatwrap_token_dataset(
    tok: Any,
    pad_id: int,
    asst_cache: Path = ASST_FP_CACHE,
    extra_asst_caches: Optional[List[Path]] = None,
    max_len: int = 160,
) -> Dict[str, Any]:
    """Build strictly source-disjoint ChatWrap + Raw-Assistant sequences (`0` external human datasets!)."""
    caches = [Path(asst_cache)]
    if extra_asst_caches:
        for p in extra_asst_caches:
            if Path(p).exists() and Path(p) != Path(asst_cache):
                caches.append(Path(p))

    tr_seqs: List[Tuple[List[int], int, bool]] = []  # (token_ids, skip_prefix, has_dec_end)
    va_seqs: List[Tuple[List[int], int, bool]] = []

    for cp in caches:
        raw = torch.load(str(cp), map_location="cpu", weights_only=False)
        ids_raw = raw["ids"]
        plen = int(raw["plen"])
        n_tot = int(ids_raw.shape[0])
        n_tr_src = int(raw["n_tr"])
        for i in range(n_tot):
            dst = tr_seqs if i < n_tr_src else va_seqs
            # Include raw CleanAsstFP sequence (`skip_prefix = 2`, keeps `</think>\n\n` + full clean reasoning!)
            raw_seq = ids_raw[i].tolist()[:max_len]
            dst.append((raw_seq, 2, False))

            body_ids = ids_raw[i, plen - 1 :].tolist()
            txt = tok.decode(body_ids, skip_special_tokens=True).strip()
            if not txt:
                continue
            p1, p2 = split_words_clean(txt, (0.45,))
            q1, q2, q3 = split_words_clean(txt, (0.33, 0.67))
            s_a = format_qwen4_chat(tok, [{"role": "user", "content": txt}])
            s_b = format_qwen4_chat(tok, [{"role": "user", "content": p1}]) + p2
            s_c = format_qwen4_chat(
                tok,
                [
                    {"role": "user", "content": q1},
                    {"role": "assistant", "content": q2},
                    {"role": "user", "content": q3},
                ],
            )
            for s_txt, has_dec in ((s_a, True), (s_b, False), (s_c, True)):
                tids = tok.encode(s_txt, add_special_tokens=False)[:max_len]
                if len(tids) >= 12:
                    dst.append((tids, 4, has_dec))

    all_seqs = tr_seqs + va_seqs
    B = len(all_seqs)
    T = max(len(t) for t, _, _ in all_seqs)
    ids_all = torch.full((B, T), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T), dtype=torch.long)
    lens: List[int] = []
    skips: List[int] = []
    has_decs: List[bool] = []
    for i, (tids, sk, hd) in enumerate(all_seqs):
        ids_all[i, : len(tids)] = torch.tensor(tids, dtype=torch.long)
        am_all[i, : len(tids)] = 1
        lens.append(len(tids))
        skips.append(sk)
        has_decs.append(hd)

    return {
        "ids": ids_all,
        "am": am_all,
        "lens": lens,
        "skips": skips,
        "has_decs": has_decs,
        "n_tr_seqs": len(tr_seqs),
        "n_va_seqs": len(va_seqs),
    }


@torch.no_grad()
def fit_exactprune_layer_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    x_tr: torch.Tensor,         # [Ntr, D] fp32
    x_va: torch.Tensor,         # [Nva, D] fp32
    y_tr: torch.Tensor,         # [Ntr, D] fp32
    y_va: torch.Tensor,         # [Nva, D] fp32
    rw: torch.Tensor,           # [256, D] fp32
    M_L: int,
    chart_temp: float,
    mcap: float,
    d_init_scale: float,
    scale_inv_power: float = 0.5,
    op_dtype: torch.dtype = torch.bfloat16,
    rms_power: float = 0.35,
    max_out_scale: float = 1.15,
    u_ent_proj: Optional[torch.Tensor] = None,  # optional `[D, K_ent]` pure-entity subspace to project out of output!
) -> Tuple[UniSwiGLUCoreOp, Dict[str, Any]]:
    """Solve one layer's ExactPrune operator and pack it 100% identically into `UniSwiGLUCoreOp`!"""
    dev = x_tr.device
    D = int(x_tr.shape[1])
    mc_opt = float(mcap) if mcap > 0.0 else None

    # 1. Score all 256 x 512 pretrained neurons & select exact top-M_L mask!
    # Stride cleanly to <= 24,576 tokens for scoring (~1.5s even on 80k+ corpora!) while using ALL tokens for W0 + D_refit!
    n_tr_tot = int(x_tr.shape[0])
    if n_tr_tot > 24576:
        idx_sc = torch.linspace(0, n_tr_tot - 1, steps=24576, device=dev).long()
        x_sc, y_sc = x_tr[idx_sc], y_tr[idx_sc]
    else:
        x_sc, y_sc = x_tr, y_tr
    sc_mat, p_mean = score_neurons_general(chunks_L, x_sc, y_sc, rw, chart_temp, mc_opt, scale_inv_power=scale_inv_power)
    keep_mask, astats = select_mask_balanced(sc_mat, p_mean, M=M_L, alpha_debias=0.0, min_per_expert=0)

    idx_ec = torch.nonzero(keep_mask, as_tuple=False)
    e_idx, c_idx = idx_ec[:, 0], idx_ec[:, 1]
    M = int(e_idx.shape[0])
    G_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    U_f = torch.empty((M, D), dtype=torch.float32, device=dev)
    D_init = torch.empty((M, D), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mk = (e_idx >= e0) & (e_idx < e1)
        if not bool(mk.any().item()):
            continue
        pos = torch.nonzero(mk, as_tuple=False).squeeze(-1)
        le, lc = e_idx[pos] - e0, c_idx[pos]
        G_f[pos] = ch["g_full"][le, lc].float()
        U_f[pos] = ch["u_full"][le, lc].float()
        D_init[pos] = ch["dn_full"][le, :, lc].float() * float(d_init_scale)

    def _hidden(xi: torch.Tensor) -> torch.Tensor:
        p = router_probs_any(xi, rw, chart_temp)
        return capped_silu(F.linear(xi.float(), G_f), float(mcap)) * F.linear(xi.float(), U_f) * p[:, e_idx]

    def _eval(xi: torch.Tensor, W0: Optional[torch.Tensor], D_mat: torch.Tensor) -> torch.Tensor:
        N = int(xi.shape[0])
        y = torch.zeros((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, 4096):
            i1 = min(i0 + 4096, N)
            y[i0:i1] = _hidden(xi[i0:i1]) @ D_mat
        if W0 is not None:
            y = y + F.linear(xi.float(), W0.float())
        return y

    sw_tr = compute_scale_inv_weights(y_tr, power=scale_inv_power) if scale_inv_power > 0.0 else torch.ones((int(x_tr.shape[0]),), device=dev)
    sw_va = compute_scale_inv_weights(y_va, power=scale_inv_power) if scale_inv_power > 0.0 else torch.ones((int(x_va.shape[0]),), device=dev)

    # 2. W_0 residual -> Anchored Delta_D -> Final W_0!
    res_tr = y_tr - _eval(x_tr, None, D_init)
    res_va = y_va - _eval(x_va, None, D_init)
    W0_1, _ = solve_ridge_eigen_cv(
        x_tr * sw_tr.unsqueeze(1), res_tr * sw_tr.unsqueeze(1),
        x_va * sw_va.unsqueeze(1), res_va * sw_va.unsqueeze(1),
    )

    res2_tr = res_tr - F.linear(x_tr.float(), W0_1.float())
    res2_va = res_va - F.linear(x_va.float(), W0_1.float())
    Gram = torch.zeros((M, M), dtype=torch.float64, device=dev)
    rhs = torch.zeros((M, D), dtype=torch.float64, device=dev)
    for i0 in range(0, int(x_tr.shape[0]), 4096):
        i1 = min(i0 + 4096, int(x_tr.shape[0]))
        swb = sw_tr[i0:i1].unsqueeze(1)
        hb = (_hidden(x_tr[i0:i1]) * swb).double()
        Gram.addmm_(hb.T, hb)
        rhs.addmm_(hb.T, (res2_tr[i0:i1] * swb).double())
        del hb
    Gram = 0.5 * (Gram + Gram.T)
    tr_g = float(torch.diagonal(Gram).mean().clamp_min(1e-8).item())

    H_va_w = torch.empty((int(x_va.shape[0]), M), dtype=torch.float32, device=dev)
    for v0 in range(0, int(x_va.shape[0]), 4096):
        v1 = min(v0 + 4096, int(x_va.shape[0]))
        H_va_w[v0:v1] = _hidden(x_va[v0:v1]) * sw_va[v0:v1].unsqueeze(1)
    r2_va_w = res2_va * sw_va.unsqueeze(1)
    best_err = float(r2_va_w.pow(2).mean().item())
    best_D = D_init
    best_lam = 0.0
    for lam_rel in (0.02, 0.1, 0.5, 2.0, 8.0, 32.0):
        A = Gram + (lam_rel * tr_g) * torch.eye(M, dtype=torch.float64, device=dev)
        try:
            dD = torch.cholesky_solve(rhs, torch.linalg.cholesky(A)).float()
        except RuntimeError:
            continue
        ev = float((r2_va_w - H_va_w @ dD).pow(2).mean().item())
        if ev < best_err:
            best_err = ev
            best_D = D_init + dD
            best_lam = float(lam_rel)

    res_p_tr = y_tr - _eval(x_tr, None, best_D)
    res_p_va = y_va - _eval(x_va, None, best_D)
    W0_f, _ = solve_ridge_eigen_cv(
        x_tr * sw_tr.unsqueeze(1), res_p_tr * sw_tr.unsqueeze(1),
        x_va * sw_va.unsqueeze(1), res_p_va * sw_va.unsqueeze(1),
    )

    # Optional zero-text anti-entity projection directly onto output weights `(W0_f, best_D)` (preserves exact no_dc!)
    if u_ent_proj is not None:
        Ue = u_ent_proj.float().to(dev)
        W0_f = W0_f - Ue @ (Ue.T @ W0_f)
        best_D = best_D - (best_D @ Ue) @ Ue.T

    pred_va = _eval(x_va, W0_f, best_D)
    va_mse = float((y_va - pred_va).pow(2).sum().item())
    va_tot = max(float(y_va.pow(2).sum().item()), 1e-12)
    va_r2 = round(1.0 - va_mse / va_tot, 4)
    va_rms_ratio = round(float(pred_va.pow(2).mean().sqrt().item() / max(float(y_va.pow(2).mean().sqrt().item()), 1e-8)), 4)
    out_sc = 1.0
    if rms_power > 0.0 and va_rms_ratio < 0.99:
        out_sc = min(float(max_out_scale), max(1.0, (1.0 / max(va_rms_ratio, 0.35)) ** float(rms_power)))

    # 3. Pack 100% EXACTLY into `UniSwiGLUCoreOp` (1-hot `r_mat`, `d_mat = best_D.T` [D, M]!)
    r_mat = torch.zeros((M, 256), dtype=torch.float32, device=dev)
    r_mat[torch.arange(M, device=dev), e_idx] = 1.0

    op_L = UniSwiGLUCoreOp(
        w0=W0_f.to(op_dtype).contiguous(),
        g_mat=G_f.to(op_dtype).contiguous(),
        u_mat=U_f.to(op_dtype).contiguous(),
        d_mat=best_D.T.to(op_dtype).contiguous(),
        r_mat=r_mat.to(op_dtype).contiguous(),
        p_bar=torch.full((256,), 1.0 / 256.0, dtype=torch.float32, device=dev),
        c_route=torch.empty((0,), dtype=torch.float32, device=dev),
        inv_pc_rms=1.0,
        chart_temp=float(chart_temp),
        mirror_cap=float(mcap),
        out_scale=float(out_sc),
    ).to(dev).eval()

    return op_L, {
        "M": M,
        "va_r2": va_r2,
        "va_rms_ratio": va_rms_ratio,
        "out_scale": round(out_sc, 4),
        "best_lam_D": best_lam,
        "n_zero_experts": astats["n_zero_experts"],
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(11)
    # 1. Verify exact mathematical equivalence of 1-hot `UniSwiGLUCoreOp` vs explicit `ExactPrune` (for BOTH Top-8 & Soft!)
    N, D, M = 16, 64, 32
    x = torch.randn(N, D)
    rw = torch.randn(256, D) * 0.1
    W0 = torch.randn(D, D) * 0.05
    G = torch.randn(M, D) * 0.1
    U = torch.randn(M, D) * 0.1
    D_md = torch.randn(M, D) * 0.1
    e_idx = torch.randint(0, 256, (M,))
    R_1hot = torch.zeros(M, 256)
    R_1hot[torch.arange(M), e_idx] = 1.0

    for ctp, mc in ((-1.0, 0.0), (0.50, 0.0), (0.75, 1.28)):
        op = UniSwiGLUCoreOp(
            w0=W0, g_mat=G, u_mat=U, d_mat=D_md.T.contiguous(), r_mat=R_1hot,
            p_bar=torch.full((256,), 1.0 / 256.0), c_route=torch.empty((0,)),
            inv_pc_rms=1.0, chart_temp=ctp, mirror_cap=mc, out_scale=1.0,
        )
        rl = F.linear(x, rw)
        y_op = op(x, x, rl)
        y_op2 = op(x, x, rl)
        assert float((y_op - y_op2).abs().max().item()) == 0.0, "Determinism failed!"
        y_zero = op(torch.zeros(1, D), torch.zeros(1, D), torch.zeros(1, 256))
        assert float(y_zero.abs().max().item()) == 0.0, "Strict no_dc failed!"

        p = router_probs_any(x, rw, ctp)
        y_ref = F.linear(x, W0) + (capped_silu(F.linear(x, G), mc) * F.linear(x, U) * p[:, e_idx]) @ D_md
        diff = float((y_op - y_ref).abs().max().item())
        assert diff < 1e-5, f"1-hot UniSwiGLUCoreOp parity mismatch for T={ctp}: {diff}"

    # 2. Verify parameter budget for default non-uniform schedule!
    ms = parse_schedule_int("0-19:3328,20-35:2304,36-39:1536", 40)
    core_p = sum(2048 * 2048 + m * (3 * 2048 + 256) for m in ms) / 1e9
    tot_B = 2.07 + core_p
    assert tot_B < 2.95, f"Budget exceeded: {tot_B:.4f}B"
    print(f"[zt_foundry_exactprune_40L SMOKE PASS] 1-hot Top8/Soft parity <1e-5 | det=0.0 | no_dc=0.0 | core={core_p:.4f}B -> total={tot_B:.4f}B < 2.95B!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--tag", type=str, default="zt_iter11_ep_top8_40L")
    ap.add_argument("--m_sched", type=str, default="0-19:3328,20-35:2304,36-39:1536")
    ap.add_argument("--target_sched", type=str, default="0-39:-1.0:0.0")
    ap.add_argument("--scale_inv_power", type=float, default=0.75)
    ap.add_argument("--rms_power", type=float, default=0.35)
    ap.add_argument("--max_out_scale", type=float, default=1.12)
    ap.add_argument("--reanchor_layers", type=str, default="10,20,30")
    ap.add_argument("--asst_cache", type=str, default=str(ASST_FP_CACHE))
    ap.add_argument("--extra_asst_caches", type=str, default="")
    ap.add_argument("--open_loop", action="store_true")
    ap.add_argument("--coadapt_sh_down", action="store_true")
    ap.add_argument("--coadapt_oproj", action="store_true")
    ap.add_argument("--bb_svd_energy", type=float, default=0.0)
    ap.add_argument("--bb_svd_modules", type=str, default="in_proj_qkv,in_proj_z,q_proj")
    ap.add_argument("--bb_svd_cal_seqs", type=int, default=192)
    ap.add_argument("--vocab_lex_seqs", type=int, default=0)
    ap.add_argument("--max_total_B", type=float, default=2.942)
    ap.add_argument("--bs_roll", type=int, default=24)
    ap.add_argument("--out_json", type=str, default="zt_iter11_ep_top8_40L.json")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    from zt_iter18a_backbone_svd_xray import eval_probes_fast, factorize_weight_svd, get_bb_linear_map  # noqa: E402

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stream NF4 from CPU so we always have >= 16 GiB GPU headroom for all 40 layers + eval!
    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    R, D, dev = engine.R, engine.D, engine.device
    m_sched = parse_schedule_int(args.m_sched, R)
    t_sched = parse_schedule_target(args.target_sched, R)
    reanchor_set = {int(s.strip()) for s in args.reanchor_layers.split(",") if s.strip()}

    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    extra_c = [Path(s.strip()) for s in args.extra_asst_caches.split(",") if s.strip()]
    ds = build_chatwrap_token_dataset(tok, pad_id, asst_cache=Path(args.asst_cache), extra_asst_caches=extra_c, max_len=160)
    ids_all, am_all = ds["ids"], ds["am"]
    lens, skips, has_decs = list(ds["lens"]), list(ds["skips"]), list(ds["has_decs"])
    n_tr_cw = int(ds["n_tr_seqs"])
    n_va_seqs = int(ds["n_va_seqs"])
    T_seq = int(ids_all.shape[1])

    # Optional zero-human-dataset VocabLex train-only blocks (`64` distinct ASCII vocab tokens per seq!)
    n_voc_seqs = 0
    if int(args.vocab_lex_seqs) > 0:
        n_tok_need = int(args.vocab_lex_seqs) * 64
        vocab = tok.get_vocab()
        clean_vids = [
            tid for s, tid in sorted(vocab.items(), key=lambda kv: kv[1])
            if tid < engine.V and 2 <= len(s) <= 16 and all(32 <= ord(c) < 127 for c in s)
        ]
        step_v = max(1, len(clean_vids) // n_tok_need)
        sel_v = clean_vids[::step_v][:n_tok_need]
        n_voc_seqs = len(sel_v) // 64
        if n_voc_seqs > 0:
            voc_ids = torch.full((n_voc_seqs, T_seq), pad_id, dtype=torch.long)
            voc_am = torch.zeros((n_voc_seqs, T_seq), dtype=torch.long)
            for k in range(n_voc_seqs):
                voc_ids[k, :64] = torch.tensor(sel_v[k * 64 : (k + 1) * 64], dtype=torch.long)
                voc_am[k, :64] = 1
            ids_all = torch.cat([ids_all[:n_tr_cw], voc_ids, ids_all[n_tr_cw:]], dim=0)
            am_all = torch.cat([am_all[:n_tr_cw], voc_am, am_all[n_tr_cw:]], dim=0)
            lens = lens[:n_tr_cw] + [64] * n_voc_seqs + lens[n_tr_cw:]
            skips = skips[:n_tr_cw] + [2] * n_voc_seqs + skips[n_tr_cw:]
            has_decs = has_decs[:n_tr_cw] + [False] * n_voc_seqs + has_decs[n_tr_cw:]
    n_tr_seqs = n_tr_cw + n_voc_seqs
    B = int(ids_all.shape[0])
    print(
        f"[zt_ep_40L] Zero-External-Dataset corpus: {n_tr_cw} ChatWrap + {n_voc_seqs} VocabLex train / {n_va_seqs} val seqs "
        f"(shape={tuple(ids_all.shape)}, 0 external human datasets, 0 SGD!)",
        flush=True,
    )

    export_sd: Dict[str, torch.Tensor] = {
        "num_layers": torch.tensor(R, dtype=torch.int32),
        "uniswiglu_mode_code": torch.tensor(1, dtype=torch.int32),
        "chart_temp": torch.tensor(float(t_sched[0][0]), dtype=torch.float32),
        "mirror_cap": torch.tensor(float(t_sched[0][1]), dtype=torch.float32),
    }

    # Precompute 26 probes (used for optional backbone-SVD verification + final eval!)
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

    # Optional Phase 0: Causal Activation-Weighted Backbone SVD (`0` human data, `0` SGD!)
    saved_bb_params = 0
    bb_svd_info: Dict[str, Any] = {}
    if float(args.bb_svd_energy) > 0.0:
        tsvd = time.time()
        bb_mods = {s.strip() for s in args.bb_svd_modules.split(",") if s.strip()}
        n_cal = min(int(args.bb_svd_cal_seqs), n_tr_cw)
        step_c = max(1, n_tr_cw // n_cal)
        sel_c = list(range(0, n_tr_cw, step_c))[:n_cal]
        ids_c, am_c = ids_all[sel_c], am_all[sel_c]
        lens_c = [lens[i] for i in sel_c]
        skips_c = [skips[i] for i in sel_c]
        bs_c = 32
        hc_buf = [
            engine.embed_tokens(ids_c[i0 : min(i0 + bs_c, n_cal)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
            for i0 in range(0, n_cal, bs_c)
        ]
        repl_cnt = 0
        mod_saved_M: Dict[str, float] = {}
        print(f"\n[zt_ep_40L] Phase 0: Causal Backbone SVD (energy={args.bb_svd_energy}, mods={sorted(bb_mods)}, cal={n_cal} seqs)...", flush=True)
        for L in range(R):
            layer = engine.layers[L]
            mp = get_bb_linear_map(layer)
            G_ain = torch.zeros((D, D), dtype=torch.float64, device=dev)
            # 1. Gather exact `a_in` Gram on layer L's inputs
            for k, i0 in enumerate(range(0, n_cal, bs_c)):
                i1 = min(i0 + bs_c, n_cal)
                bi, ba = ids_c[i0:i1].to(dev), am_c[i0:i1].to(dev)
                h = hc_buf[k].to(dev, dtype=engine.dtype)
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, _, _ = layer.attn_hyper_connection(h)
                for j in range(i1 - i0):
                    lp, sk = lens_c[i0 + j], skips_c[i0 + j]
                    if lp > sk:
                        av = a_in[j, sk:lp].double()
                        G_ain.addmm_(av.T, av)
                del bi, ba, h, a_in
            # 2. Factorize & install `LowRankLinear` on layer L BEFORE propagating to L+1 (100% causal!)
            for nm in ("in_proj_qkv", "in_proj_z", "q_proj"):
                if nm in bb_mods and nm in mp:
                    parent, attr, lin = mp[nm]
                    fac = factorize_weight_svd(lin.weight.data, energy_keep=float(args.bb_svd_energy), G_x=G_ain)
                    if fac is not None:
                        Bf, Af, r_u, sv = fac
                        setattr(parent, attr, LowRankLinear(Bf.to(dev, dtype=engine.dtype), Af.to(dev, dtype=engine.dtype)))
                        saved_bb_params += sv
                        repl_cnt += 1
                        mod_saved_M[nm] = round(mod_saved_M.get(nm, 0.0) + sv / 1e6, 2)
                        export_sd[f"L{L:02d}.bb_{nm}_B"] = Bf.to(torch.bfloat16).cpu().contiguous()
                        export_sd[f"L{L:02d}.bb_{nm}_A"] = Af.to(torch.bfloat16).cpu().contiguous()
            del G_ain
            # 3. Advance `hc_buf` through the NOW-COMPRESSED layer L + Teacher MoE (pad-masked!)
            if L < R - 1:
                for k, i0 in enumerate(range(0, n_cal, bs_c)):
                    i1 = min(i0 + bs_c, n_cal)
                    bs_k = i1 - i0
                    bi, ba = ids_c[i0:i1].to(dev), am_c[i0:i1].to(dev)
                    pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                    h = hc_buf[k].to(dev, dtype=engine.dtype)
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(bi, h, engine.embed_tokens.weight).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = (
                        layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                        if layer.layer_type == "linear_attention"
                        else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                    )
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    vm = ba.bool().reshape(-1)
                    co = torch.zeros_like(mf)
                    if bool(vm.any().item()):
                        co[vm] = engine.moe_nf4[L](mf[vm], layer.mlp.gate.weight)[0]
                    hc_buf[k] = (hm + ((co + sh_o).view(bs_k, T_seq, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
                    del bi, ba, pe_b, idx_b, conv_b, h, a_in, ha, ai, ao, hpa, m_in, hm, mi, mf, sh_o, co
            torch.cuda.empty_cache()
        del hc_buf
        saved_bb_B = round(saved_bb_params / 1e9, 4)
        bb_teach_probes = eval_probes_fast(engine, None, set(), probes, ids_p, am_p, lp_list)
        ot = bb_teach_probes["overall_reasoning"]
        print(
            f"[zt_ep_40L] Causal Backbone SVD DONE in {time.time()-tsvd:.1f}s | saved={saved_bb_B:.4f}B (repl={repl_cnt}, {mod_saved_M}) "
            f"| Compressed-Backbone Teacher: ch={ot['choice_acc']:.3f} t1={ot['top1_acc']:.3f} p={ot['mean_prob']:.3f} m={ot['mean_margin']:+.2f}!",
            flush=True,
        )
        bb_svd_info = {"saved_B": saved_bb_B, "repl_cnt": repl_cnt, "per_mod_saved_M": mod_saved_M, "teacher_probes": bb_teach_probes}

    # Honest strict `< max_total_B` budget verification & auto-clamp on `L00–09` if needed!
    saved_bb_B = saved_bb_params / 1e9
    est_core_B = sum(D * D + m * (3 * D + 256) for m in m_sched) / 1e9
    est_tot_B = (2.07 - saved_bb_B) + est_core_B
    if est_tot_B > float(args.max_total_B):
        excess_M = int(((est_tot_B - float(args.max_total_B)) * 1e9) // (3 * D + 256)) + 16
        per_l_cut = ((excess_M + 9) // 10 + 127) // 128 * 128
        for L in range(10):
            m_sched[L] = max(2048, m_sched[L] - per_l_cut)
        est_core_B = sum(D * D + m * (3 * D + 256) for m in m_sched) / 1e9
        est_tot_B = (2.07 - saved_bb_B) + est_core_B
        print(f"[zt_ep_40L] Auto-clamped L00-09 M by -{per_l_cut} -> est_tot_B={est_tot_B:.4f}B <= {args.max_total_B}B", flush=True)
    else:
        print(f"[zt_ep_40L] Budget OK: backbone={2.07-saved_bb_B:.4f}B + core={est_core_B:.4f}B = {est_tot_B:.4f}B < 2.95B!", flush=True)

    # Initialize 4-stream hidden states on CPU fp16 in batches of `bs_roll` (tiny GPU footprint!)
    bs_roll = int(args.bs_roll)
    h_ora_buf: List[torch.Tensor] = []
    h_rcm_buf: List[torch.Tensor] = []
    for i0 in range(0, B, bs_roll):
        i1 = min(i0 + bs_roll, B)
        hi = engine.embed_tokens(ids_all[i0:i1].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        h_ora_buf.append(hi)
        h_rcm_buf.append(hi.clone())
    ops_gpu: List[UniSwiGLUCoreOp] = []
    layer_logs: List[Dict[str, Any]] = []
    tot_core_params = 0

    for L in range(R):
        tl = time.time()
        M_L = m_sched[L]
        tp_L, mc_L = t_sched[L]
        mc_opt = float(mc_L) if mc_L > 0.0 else None
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        se = layer.mlp.shared_expert
        o_mod = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
        P_o = int(o_mod.in_features)

        # TRUE BRANCH-ORACLE RE-ANCHOR: Sync `h_ora := h_rcm` so `h_rcm` NEVER teleports!
        if L in reanchor_set and not args.open_loop:
            for k in range(len(h_ora_buf)):
                h_ora_buf[k] = h_rcm_buf[k].clone()

        # 1A. Propagate `h_ora` through UNMODIFIED Attention + HyperConnection at layer L!
        ora_hm, ora_mi, ora_min, ora_aout = [], [], [], []
        for k, i0 in enumerate(range(0, B, bs_roll)):
            i1 = min(i0 + bs_roll, B)
            bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            ho = h_ora_buf[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                ho = ho + engine.ple_absorber(bi, ho, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(ho)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_o, hm_o, mi_o = layer.mlp_hyper_connection(hpa)
            ora_hm.append(hm_o.to(torch.float16).cpu())
            ora_mi.append(mi_o.to(torch.float16).cpu())
            ora_min.append(m_o.reshape(-1, D).to(torch.float16).cpu())
            if args.coadapt_oproj and (not args.open_loop) and L > 0 and (L not in reanchor_set):
                ora_aout.append(ao.to(torch.float16).cpu())
            del bi, ba, pe_b, idx_b, conv_b, ho, a_in, ha, ai, ao, hpa, m_o, hm_o, mi_o

        # 1B. Optional ZERO-PARAM Attention `o_proj / out_proj` Co-Adaptation BEFORE MLP!
        dW_o: Optional[torch.Tensor] = None
        o_gain = 0.0
        if args.coadapt_oproj and (not args.open_loop) and L > 0 and (L not in reanchor_set):
            z_tr_l, e_tr_l, z_va_l, e_va_l = [], [], [], []
            cap_buf: List[torch.Tensor] = []

            def _pre_hook(_mod, inp):
                cap_buf.append(inp[0].detach())

            hk = o_mod.register_forward_pre_hook(_pre_hook)
            try:
                for k, i0 in enumerate(range(0, B, bs_roll)):
                    i1 = min(i0 + bs_roll, B)
                    bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
                    pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                    hr = h_rcm_buf[k].to(dev, dtype=engine.dtype)
                    if L == 1 and engine.ple_absorber is not None:
                        hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
                    ar_in, _, _ = layer.attn_hyper_connection(hr)
                    cap_buf.clear()
                    ar = (
                        layer.linear_attn(ar_in, cache=None, attention_mask=conv_b)
                        if layer.layer_type == "linear_attention"
                        else layer.self_attn(ar_in, pe_b, attention_mask=idx_b, cache=None)[0]
                    )
                    zp = cap_buf[-1]  # [bs, T, P_o]
                    ao_ref = ora_aout[k].to(dev, dtype=torch.float32)
                    aerr = ao_ref - ar.float()
                    for j in range(i1 - i0):
                        idx_g = i0 + j
                        lp, sk = lens[idx_g], skips[idx_g]
                        if lp <= sk:
                            continue
                        if idx_g < n_tr_seqs:
                            z_tr_l.append(zp[j, sk:lp].float().cpu())
                            e_tr_l.append(aerr[j, sk:lp].cpu())
                        else:
                            z_va_l.append(zp[j, sk:lp].float().cpu())
                            e_va_l.append(aerr[j, sk:lp].cpu())
                    del bi, ba, pe_b, idx_b, conv_b, hr, ar_in, ar, zp, ao_ref, aerr
            finally:
                hk.remove()
            ora_aout.clear()

            # Streaming fp64 Gram solve for `dW_o [D, P_o]` (fits easily even for 80k tokens!)
            G_o = torch.zeros((P_o, P_o), dtype=torch.float64, device=dev)
            XtY_o = torch.zeros((P_o, D), dtype=torch.float64, device=dev)
            for zb, eb in zip(z_tr_l, e_tr_l):
                zg, eg = zb.to(dev).double(), eb.to(dev).double()
                G_o.addmm_(zg.T, zg)
                XtY_o.addmm_(zg.T, eg)
                del zg, eg
            G_o = 0.5 * (G_o + G_o.T)
            tr_o = float(torch.diagonal(G_o).mean().clamp_min(1e-8).item())
            z_va_cat = torch.cat(z_va_l, dim=0)
            e_va_cat = torch.cat(e_va_l, dim=0)
            base_mse_o = float(e_va_cat.pow(2).sum().item())
            best_mse_o = base_mse_o
            best_dW_o: Optional[torch.Tensor] = None
            eye_o = torch.eye(P_o, dtype=torch.float64, device=dev)
            for rel_o in (0.1, 0.5, 2.0, 8.0, 32.0, 128.0):
                try:
                    dW_T = torch.cholesky_solve(XtY_o, torch.linalg.cholesky(G_o + (rel_o * tr_o) * eye_o)).float()
                except RuntimeError:
                    continue
                mse_o = 0.0
                for v0 in range(0, int(z_va_cat.shape[0]), 4096):
                    v1 = min(v0 + 4096, int(z_va_cat.shape[0]))
                    mse_o += float((e_va_cat[v0:v1].to(dev) - z_va_cat[v0:v1].to(dev) @ dW_T).pow(2).sum().item())
                if mse_o < best_mse_o:
                    best_mse_o = mse_o
                    best_dW_o = dW_T.T.contiguous()
            o_gain = max(0.0, 1.0 - best_mse_o / max(base_mse_o, 1e-12))
            if best_dW_o is not None and o_gain >= 0.01:
                dW_o = best_dW_o.to(engine.dtype).contiguous()
                o_mod.weight.data.add_(dW_o)
            else:
                o_gain = 0.0
            del z_tr_l, e_tr_l, z_va_l, e_va_l, z_va_cat, e_va_cat, G_o, XtY_o, eye_o, best_dW_o
            torch.cuda.empty_cache()

        # 1C. Propagate `h_rcm` through (now co-adapted!) Attention + HyperConnection to gather `(x_tr, x_va)`!
        x_ora_tr_l, x_rcm_tr_l, x_dec_tr_l = [], [], []
        x_va_l, x_dec_va_l = [], []
        rcm_hm, rcm_mi, rcm_min = [], [], []
        cos_sum, cos_cnt = 0.0, 0
        for k, i0 in enumerate(range(0, B, bs_roll)):
            i1 = min(i0 + bs_roll, B)
            bs_k = i1 - i0
            m_o = ora_min[k].view(bs_k, T_seq, D).float()
            if args.open_loop or L == 0 or (L in reanchor_set):
                rcm_hm.append(ora_hm[k])
                rcm_mi.append(ora_mi[k])
                rcm_min.append(ora_min[k])
                m_r = m_o
            else:
                bi, ba = ids_all[i0:i1].to(dev), am_all[i0:i1].to(dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
                hr = h_rcm_buf[k].to(dev, dtype=engine.dtype)
                if L == 1 and engine.ple_absorber is not None:
                    hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
                ar_in, ha_r, ai_r = layer.attn_hyper_connection(hr)
                ar = (
                    layer.linear_attn(ar_in, cache=None, attention_mask=conv_b)
                    if layer.layer_type == "linear_attention"
                    else layer.self_attn(ar_in, pe_b, attention_mask=idx_b, cache=None)[0]
                )
                hpa_r = ha_r + (ar.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2)
                m_r_g, hm_r, mi_r = layer.mlp_hyper_connection(hpa_r)
                rcm_hm.append(hm_r.to(torch.float16).cpu())
                rcm_mi.append(mi_r.to(torch.float16).cpu())
                rcm_min.append(m_r_g.reshape(-1, D).to(torch.float16).cpu())
                m_r = m_r_g.float().cpu()
                del bi, ba, pe_b, idx_b, conv_b, hr, ar_in, ha_r, ai_r, ar, hpa_r, m_r_g, hm_r, mi_r

            for j in range(bs_k):
                idx_g = i0 + j
                lp, sk = lens[idx_g], skips[idx_g]
                if lp <= sk:
                    continue
                mo_s = m_o[j, sk:lp]
                mr_s = m_r[j, sk:lp]
                cos_sum += float(F.cosine_similarity(mo_s, mr_s, dim=-1).mean().item())
                cos_cnt += 1
                if idx_g < n_tr_seqs:
                    x_rcm_tr_l.append(mr_s)
                    if (not args.open_loop) and L > 0 and (L not in reanchor_set):
                        x_ora_tr_l.append(mo_s)
                    if has_decs[idx_g]:
                        x_dec_tr_l.append(mr_s[-1:])
                else:
                    x_va_l.append(mr_s)
                    if has_decs[idx_g]:
                        x_dec_va_l.append(mr_s[-1:])

        in_cos = round(cos_sum / max(cos_cnt, 1), 4)
        # Train primarily on REAL RCM stream (`m_in_rcm`) + gentle anchor from `m_in_ora` (strided cleanly for fast OOM-proof solves!)
        x_rcm_cat = torch.cat(x_rcm_tr_l, dim=0)
        if int(x_rcm_cat.shape[0]) > 49152:
            st_r = torch.linspace(0, int(x_rcm_cat.shape[0]) - 1, steps=49152).long()
            x_rcm_cat = x_rcm_cat[st_r]
        tr_parts = [x_rcm_cat]
        if x_ora_tr_l:
            x_ora_cat = torch.cat(x_ora_tr_l, dim=0)
            if int(x_ora_cat.shape[0]) > 16384:
                st_i = torch.linspace(0, int(x_ora_cat.shape[0]) - 1, steps=16384).long()
                x_ora_cat = x_ora_cat[st_i]
            tr_parts.append(x_ora_cat)
        if x_dec_tr_l:
            tr_parts.append(torch.cat(x_dec_tr_l, dim=0).repeat(4, 1))
        x_tr = torch.cat(tr_parts, dim=0).to(dev)
        va_parts = [torch.cat(x_va_l, dim=0)]
        if x_dec_va_l:
            va_parts.append(torch.cat(x_dec_va_l, dim=0).repeat(4, 1))
        x_va = torch.cat(va_parts, dim=0).to(dev)

        # 2. Dequantize layer L's NF4 MoE ONCE on GPU -> compute exact target & fit `ExactPrune` in ~6s!
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        if tp_L < 0.0:
            sc_L = 1.0
            y_tr = eval_true_top8_chunks(chunks_L, x_tr, rw_f, mcap=mc_opt)
            y_va = eval_true_top8_chunks(chunks_L, x_va, rw_f, mcap=mc_opt)
        else:
            # Calibrate exact smooth RMS scale on `x_tr[:4096]`!
            y_raw_c = eval_true_top8_chunks(chunks_L, x_tr[:4096], rw_f, mcap=None)
            y_sm_c = eval_chunks_mode(chunks_L, x_tr[:4096], rw_f, "soft", tp_L, mc_opt, 1.0)
            sc_L = min(10.0, max(0.5, float(y_raw_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(y_sm_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
            del y_raw_c, y_sm_c
            y_tr = eval_chunks_mode(chunks_L, x_tr, rw_f, "soft", tp_L, mc_opt, sc_L)
            y_va = eval_chunks_mode(chunks_L, x_va, rw_f, "soft", tp_L, mc_opt, sc_L)

        op_L, st_L = fit_exactprune_layer_op(
            chunks_L, x_tr, x_va, y_tr, y_va, rw_f,
            M_L=M_L, chart_temp=tp_L, mcap=mc_L, d_init_scale=sc_L,
            scale_inv_power=float(args.scale_inv_power), op_dtype=engine.dtype,
            rms_power=float(args.rms_power), max_out_scale=float(args.max_out_scale),
        )

        # Optional zero-extra-param `shared_expert.down_proj` co-adaptation!
        dW_sh: Optional[torch.Tensor] = None
        if args.coadapt_sh_down:
            def _op_chunked(xi: torch.Tensor) -> torch.Tensor:
                out_c = torch.empty((int(xi.shape[0]), D), dtype=torch.float32, device=dev)
                for c0 in range(0, int(xi.shape[0]), 4096):
                    c1 = min(c0 + 4096, int(xi.shape[0]))
                    xb_c = xi[c0:c1].to(engine.dtype)
                    out_c[c0:c1] = op_L(xb_c, xb_c, F.linear(xi[c0:c1], rw_f)).float()
                return out_c

            res_sh_tr = y_tr - _op_chunked(x_tr)
            res_sh_va = y_va - _op_chunked(x_va)
            xb_tr, xb_va = x_tr.to(engine.dtype), x_va.to(engine.dtype)
            # Exact shared expert hidden pre-down: `sig(g_sh(x)) * silu(gate(x)) * up(x)`
            sh_h_tr = (F.sigmoid(layer.mlp.shared_expert_gate(xb_tr)) * F.silu(se.gate_proj(xb_tr)) * se.up_proj(xb_tr)).float()
            sh_h_va = (F.sigmoid(layer.mlp.shared_expert_gate(xb_va)) * F.silu(se.gate_proj(xb_va)) * se.up_proj(xb_va)).float()
            dW_sh_f, _ = solve_ridge_eigen_cv(sh_h_tr, res_sh_tr, sh_h_va, res_sh_va, ridge_grid=(0.5, 2.0, 8.0, 32.0, 128.0))
            # Guard: only accept if val MSE strictly improves!
            e0_sh = float(res_sh_va.pow(2).mean().item())
            e1_sh = float((res_sh_va - F.linear(sh_h_va, dW_sh_f)).pow(2).mean().item())
            if e1_sh < e0_sh:
                dW_sh = dW_sh_f.to(engine.dtype).contiguous()
                se.down_proj.weight.data.add_(dW_sh)
                st_L["sh_coadapt_pct"] = round(100.0 * (e0_sh - e1_sh) / max(e0_sh, 1e-12), 2)
            del res_sh_tr, res_sh_va, sh_h_tr, sh_h_va, dW_sh_f, xb_tr, xb_va

        ops_gpu.append(op_L)
        pack_uniswiglu_layer(op_L, L, export_sd, dW_sh=dW_sh)
        if dW_o is not None:
            export_sd[f"L{L:02d}.us_dW_o_proj"] = dW_o.detach().to(torch.bfloat16).cpu().contiguous()
        tot_core_params += sum(b.numel() for b in op_L.buffers())

        # 3. Advance BOTH `h_ora_buf` (pad-masked 2x speedup!) and `h_rcm_buf` (our standalone core!)
        if L < R - 1:
            for k, i0 in enumerate(range(0, B, bs_roll)):
                bs_k = min(bs_roll, B - i0)
                vm = am_all[i0 : i0 + bs_k].bool().reshape(-1).to(dev)
                mf_o = ora_min[k].to(dev, dtype=engine.dtype)
                sh_o_raw = F.sigmoid(layer.mlp.shared_expert_gate(mf_o)) * (
                    F.linear(F.silu(se.gate_proj(mf_o)) * se.up_proj(mf_o), se.down_proj.weight - dW_sh)
                    if dW_sh is not None
                    else se(mf_o)
                )
                y_ora_moe = torch.zeros((int(mf_o.shape[0]), D), dtype=torch.float32, device=dev)
                if bool(vm.any().item()):
                    mf_v = mf_o[vm].float()
                    y_ora_moe[vm] = (
                        eval_true_top8_chunks(chunks_L, mf_v, rw_f, mcap=mc_opt)
                        if tp_L < 0.0
                        else eval_chunks_mode(chunks_L, mf_v, rw_f, "soft", tp_L, mc_opt, sc_L)
                    )
                yo = y_ora_moe.to(engine.dtype) + sh_o_raw
                h_ora_buf[k] = (
                    ora_hm[k].to(dev, dtype=engine.dtype)
                    + (yo.view(bs_k, T_seq, D).unsqueeze(-2) * ora_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)
                ).to(torch.float16).cpu()

                mf_r = rcm_min[k].to(dev, dtype=engine.dtype)
                sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * se(mf_r)
                rl_r = F.linear(mf_r.float(), rw_f)
                yr = op_L(mf_r, mf_r, router_logits=rl_r).to(engine.dtype) + sh_r
                h_rcm_buf[k] = (
                    rcm_hm[k].to(dev, dtype=engine.dtype)
                    + (yr.view(bs_k, T_seq, D).unsqueeze(-2) * rcm_mi[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)
                ).to(torch.float16).cpu()

        dt_l = round(time.time() - tl, 1)
        layer_logs.append({"L": L, "M": M_L, "T": tp_L, "cap": mc_L, "sc": round(sc_L, 3), "in_cos": in_cos, "o_gain": round(o_gain, 4), **st_L, "time_s": dt_l})
        print(
            f"  [L{L:02d}/{R-1} M={M_L:4d} T={tp_L:+5.2f} cap={mc_L:4.2f}] "
            f"in_cos={in_cos:.4f} | o+={100.0*o_gain:4.1f}% | va_r2={st_L['va_r2']:.4f} | rms={st_L['va_rms_ratio']:.3f} | sc={st_L['out_scale']:.3f} | "
            f"lamD={st_L['best_lam_D']} | sh+={st_L.get('sh_coadapt_pct', 0.0):.1f}% | 0exp={st_L['n_zero_experts']:3d} ({dt_l:4.1f}s)",
            flush=True,
        )
        del chunks_L, x_tr, x_va, y_tr, y_va, ora_hm, ora_mi, ora_min, rcm_hm, rcm_mi, rcm_min
        torch.cuda.empty_cache()

    del h_ora_buf, h_rcm_buf
    gc.collect()
    torch.cuda.empty_cache()

    ckpt_path = out_dir / f"rcm_{args.tag}_40L.safetensors"
    save_safetensors(export_sd, str(ckpt_path))
    core_B = round(tot_core_params / 1e9, 4)
    saved_bb_B_r = round(saved_bb_params / 1e9, 4)
    tot_B = round((2.07 - saved_bb_B_r) + core_B, 4)
    print(f"\n[zt_ep_40L] Forged {ckpt_path.name}: bb={2.07-saved_bb_B_r:.4f}B (svd_saved={saved_bb_B_r:.4f}B) + core={core_B:.4f}B = total_int4={tot_B:.4f}B in {(time.time()-t0)/60:.2f} min!", flush=True)

    # 4. Honest 26-Probe Microscope (`core_mult = 1.0` FIXED — ZERO tuning!) + Exact Determinism Check + Band X-Ray!
    def _run_probes() -> torch.Tensor:
        with torch.no_grad():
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
                rl = F.linear(mf, layer.mlp.gate.weight)
                co = ops_gpu[L](mf, mf, rl)
                hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_fin = engine.final_mixer(hp)[torch.arange(Bp, device=dev), torch.tensor(lp_list, dtype=torch.long, device=dev)]
            return F.linear(h_fin, engine.lm_head_weight).float().cpu()

    lg_p1 = _run_probes()
    lg_p2 = _run_probes()
    det_diff = float((lg_p1 - lg_p2).abs().max().item())
    probes_eval = score_variant_logits(lg_p1, probes, tok)["summary"]
    print(f"\n[zt_ep_40L PROBES (det={det_diff})] {probes_eval}", flush=True)

    # Quick 15s Band X-Ray (`L00_09_Only` and `L10_39_Only`) on the exact same backbone!
    band_L00_09 = eval_probes_fast(engine, ops_gpu, set(range(10)), probes, ids_p, am_p, lp_list)
    band_L10_39 = eval_probes_fast(engine, ops_gpu, set(range(10, 40)), probes, ids_p, am_p, lp_list)
    print(f"[zt_ep_40L BAND L00_09_Only] {band_L00_09['overall_reasoning']}", flush=True)
    print(f"[zt_ep_40L BAND L10_39_Only] {band_L10_39['overall_reasoning']} | TRIV={band_L10_39['trivia_trap']['top1_acc']:.2f}", flush=True)

    # 5. Live 4-Room Interactive Multi-Turn Socratic Interview directly on GPU (`core_mult = 1.0` FIXED!)
    socratic_eval = run_full_4room_socratic_gpu(engine, ops_gpu, label=args.tag, max_new_tokens=96, core_mult=1.0)
    print(f"\n[zt_ep_40L 4-ROOM SOCRATIC] mean_rep4={socratic_eval.get('mean_rep4')} | trivia_leaked={socratic_eval.get('trivia_leaked')}", flush=True)

    # 6. Strictly Sealed Blind Verification ONLY when 4-Room Socratic is genuinely clean & strong!
    sealed_eval = None
    reas_acc = float(probes_eval.get("overall_reasoning", {}).get("choice_acc", 0.0))
    if float(socratic_eval.get("mean_rep4", 1.0)) < 0.12 and not bool(socratic_eval.get("trivia_leaked", True)) and reas_acc >= 0.66:
        sealed_eval = run_sealed_blind_socratic_gpu(engine, ops_gpu, label=args.tag, max_new_tokens=112)

    payload = {
        "tag": args.tag,
        "external_datasets_used": 0,
        "training_steps": 0,
        "det_diff": det_diff,
        "args": vars(args),
        "saved_bb_B": saved_bb_B_r,
        "bb_svd_info": bb_svd_info,
        "core_B": core_B,
        "total_int4_B": tot_B,
        "ckpt_path": str(ckpt_path),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "probes_m100": probes_eval,
        "band_L00_09": band_L00_09,
        "band_L10_39": band_L10_39,
        "socratic_4room": socratic_eval,
        "sealed_blind": sealed_eval,
        "layers": layer_logs,
    }
    _atomic_json_save(payload, out_dir / args.out_json)
    print(f"\n[zt_ep_40L] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_dir / args.out_json}", flush=True)


if __name__ == "__main__":
    main()
