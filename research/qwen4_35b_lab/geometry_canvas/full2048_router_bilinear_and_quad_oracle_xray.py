#!/usr/bin/env python3
"""Iteration 14: Live 40L `W0 + PureQuad` Oracles + Full-2048-D Smooth-Router Bilinear Bake-Off (`0` SGD!).

Tests the two massive discoveries from Iteration 13 (~5.5 min on A100!):
  1. Iteration 13 proved `W0 x + a * Q_router(x)` (ZERO `SiLU`!) achieves `0.955 OOD R^2` on `L04` and
     `0.948 OOD R^2` on `L12` (`0.887` on `L20`, `0.784` on `L28`)!
  2. Iteration 13 proved our previous `K=256/512` output truncation dropped `+11%` of `L12` variance AND
     omitting smooth-router modulation dropped `+16%..+23%` of `L04..L12` variance!

PART 1 (~55s — Live 40-Layer Oracles WITH `W0` Linear Spine restored!):
  - `V0_SoftT0.75_Oracle`        (67% baseline)
  - `V1_W0_Plus_Q_Router`        (**ZERO SiLU!** Pure `W0 x + a * Q_router(x)` — the `0.955 R^2` law!)
  - `V2_W0_Plus_Q_Pbar`          (**ZERO ROUTER + ZERO SiLU!** Pure `W0 x + a * Q_pbar(x)`)
  - `V3_W0_Plus_Pbar_SwiGLU`     (**ZERO ROUTER!** `W0 x + a * Pbar_SwiGLU(x)`)
  - `V4_W0_Linear_Floor`         (0.17B linear spine floor)

PART 2 (~3.5 min — 8-Way Full-2048-D-Output & Full-2048-D-Input Smooth-Router Bake-Off on `L04, L12, L20, L28`!):
  Targets `Soft_T0.75_Mir128` (and checks unified `MoE + SharedExpert`!), ZERO `K=256/512` output choke point:
    - `B0_Poly128_K512`             (9.0M/L): Iteration-10 baseline
    - `B1_Poly128_Full2048`         (21.1M/L): Exact same `Poly128` with **FULL 2048-D OUTPUT**!
    - `B2_RouterFullX_R8_Exact`     (37.7M/L -> 21.0M/L @ rank-512): 8 router modes x **FULL 2048-D IN x FULL 2048-D OUT**!
    - `B3_RouterFullX_R16_Rank256`  (21.0M/L): 16 router modes x **FULL 2048-D IN x FULL 2048-D OUT** (`M=4096` width!)
    - `B4_RouterFullX_R32_Rank128`  (21.0M/L): 32 router modes x **FULL 2048-D IN x FULL 2048-D OUT** (`M=4096` width!)
    - `B4b_RouterFullX_R48_Rank128` (29.4M/L): 48 router modes x **FULL 2048-D IN x FULL 2048-D OUT** (`M=6144` width — fits `L00..L19` `< 2.85B`!)
    - `B5_RouterLin_R64x128_F2048`  (21.0M/L): 64 router modes x `r_x=128` -> **FULL 2048-D OUTPUT**!
    - `B6_RouterQuad_R16xP32_F2048` (21.5M/L): 16 router modes x `Poly2(32)` -> **FULL 2048-D OUTPUT** (degree-3!)
    - `B7_Combo_R32Rank128_Plus_P128` (25.8M/L): **FRONT-LOADED CHAMPION** (`B4_RouterFullX_R32_Rank128` + `Poly128(K=512)`!)
    - `B8_Unified_MoEPlusShared_B4` (checks unifying `MoE + shared_expert` into ONE field!)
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
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hybrid_kernel_poly_foundry import build_clean_rich_3split_corpus  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import eval_field_metrics, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from surgical_autopsy_and_jspace_attn_poly_xray import eval_j_r2, solve_feat_ridge_clean  # noqa: E402
from unified_weight_hessian_xray import eval_moe_unified_variant  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact 0-SGD Stagewise Full-2048-D Smooth-Router Bilinear Solver!
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_router_pca_basis(
    p_tr: torch.Tensor,   # [N_tr, E] smooth router probs
    max_r: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact centered smooth-router principal directions `(p_bar [E], C_route [E, R], a_scale [R])`!

    `alpha(x) = ((p(x) - p_bar) @ C_route) * a_scale` has zero mean and exact unit RMS per component!
    """
    pb = p_tr.double().mean(dim=0)  # [E]
    pc = p_tr.double() - pb.unsqueeze(0)
    cov = (pc.T @ pc) / float(max(int(p_tr.shape[0]), 1))
    cov = 0.5 * (cov + cov.T)
    evals, evecs = torch.linalg.eigh(cov)
    r = min(int(max_r), int(p_tr.shape[1]))
    C = evecs[:, -r:].flip(1).float().contiguous()  # [E, r]
    ev_top = evals[-r:].flip(0).clamp_min(1e-10)
    a_sc = (1.0 / ev_top.sqrt()).float().contiguous()  # [r]
    return pb.float().contiguous(), C, a_sc


@torch.no_grad()
def fit_full2048_router_bilinear_stagewise(
    x_tr: torch.Tensor,      # [N_tr, D]
    a_tr: torch.Tensor,      # [N_tr, R_c] standardized router PCs
    y_tr: torch.Tensor,      # [N_tr, D]
    x_va: torch.Tensor,
    a_va: torch.Tensor,
    y_va: torch.Tensor,
    x_od: torch.Tensor,
    a_od: torch.Tensor,
    r_charts: int = 32,
    rank_per_chart: int = 128,
    charts_per_stage: int = 4,
    n_backfit_passes: int = 1,
    chunk_n: int = 4096,
) -> Dict[str, Any]:
    """Exact 0-SGD closed-form solver for FULL-2048-D IN x FULL-2048-D OUT Smooth-Router Bilinear:

        F(x) = W_0 x + sum_{c=0}^{R_c-1} alpha_c(x) * U_c (V_c x)

    where `U_c [D, s]`, `V_c [s, D]` (`s = rank_per_chart`) span ALL `D = 2048` input & output dimensions!
    Exact `no_dc` (`F(0) == 0.0` since `x` enters linearly!), exact `bf16` parity verified!
    """
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    N_va, N_od = int(x_va.shape[0]), int(x_od.shape[0])
    R_c = min(int(r_charts), int(a_tr.shape[1]))
    s_rank = min(int(rank_per_chart), D)
    blk = max(1, int(charts_per_stage))

    # Stage 0: initial full-2048-D linear spine W_0
    w0, _ = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    pred_tr = F.linear(x_tr, w0)
    pred_va = F.linear(x_va, w0)
    pred_od = F.linear(x_od, w0)

    U_list: List[torch.Tensor] = [torch.zeros((D, s_rank), dtype=torch.float32, device=dev) for _ in range(R_c)]
    V_list: List[torch.Tensor] = [torch.zeros((s_rank, D), dtype=torch.float32, device=dev) for _ in range(R_c)]

    def _eval_block(x: torch.Tensor, a: torch.Tensor, c0: int, c1: int, bf16_sim: bool = False) -> torch.Tensor:
        bc = c1 - c0
        V_blk = torch.cat(V_list[c0:c1], dim=0)  # [bc*s, D]
        U_blk = torch.cat(U_list[c0:c1], dim=1)  # [D, bc*s]
        if bf16_sim:
            V_blk, U_blk = V_blk.to(torch.bfloat16), U_blk.to(torch.bfloat16)
        N = int(x.shape[0])
        out = torch.empty((N, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb = x[i0:i1].to(torch.bfloat16) if bf16_sim else x[i0:i1].float()
            ab = a[i0:i1, c0:c1].to(torch.bfloat16) if bf16_sim else a[i0:i1, c0:c1].float()
            h = F.linear(xb, V_blk).view(i1 - i0, bc, s_rank) * ab.unsqueeze(-1)
            out[i0:i1] = F.linear(h.reshape(i1 - i0, bc * s_rank), U_blk).float()
        return out

    # Solve blocks of `blk` full-2048x2048 router matrices via streaming fp64 ridge CV, then exact SVD -> rank `s_rank`!
    for p_idx in range(n_backfit_passes):
        for c0 in range(0, R_c, blk):
            c1 = min(c0 + blk, R_c)
            bc = c1 - c0
            P = bc * D

            if p_idx > 0:
                # Backfit: remove old block contribution before re-solving!
                pred_tr = pred_tr - _eval_block(x_tr, a_tr, c0, c1)
                pred_va = pred_va - _eval_block(x_va, a_va, c0, c1)
                pred_od = pred_od - _eval_block(x_od, a_od, c0, c1)

            r_tr = y_tr - pred_tr
            r_va = y_va - pred_va

            # Streaming Gram G [P, P] and XtY [P, D] in fp64!
            G = torch.zeros((P, P), dtype=torch.float64, device=dev)
            XtY = torch.zeros((P, D), dtype=torch.float64, device=dev)
            for i0 in range(0, N_tr, chunk_n):
                i1 = min(i0 + chunk_n, N_tr)
                xb = x_tr[i0:i1].double()
                ab = a_tr[i0:i1, c0:c1].double()
                fb = (ab.unsqueeze(2) * xb.unsqueeze(1)).reshape(i1 - i0, P)
                G.addmm_(fb.T, fb)
                XtY.addmm_(fb.T, r_tr[i0:i1].double())
                del fb, xb, ab
            G = 0.5 * (G + G.T)
            md = max(float(torch.diagonal(G).mean().item()), 1e-12)
            evals, evecs = torch.linalg.eigh(G)
            del G
            evals = evals.clamp_min(0.0)
            qt_xty = evecs.T @ XtY
            del XtY

            # Fast exact validation CV across ridge grid
            xv_q = torch.empty((N_va, P), dtype=torch.float64, device=dev)
            for i0 in range(0, N_va, chunk_n):
                i1 = min(i0 + chunk_n, N_va)
                fb = (a_va[i0:i1, c0:c1].double().unsqueeze(2) * x_va[i0:i1].double().unsqueeze(1)).reshape(i1 - i0, P)
                xv_q[i0:i1] = fb @ evecs
                del fb
            best_rel, best_mse = 1e-2, float("inf")
            for rel in (1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 5e-1, 2.0, 10.0):
                coef = (1.0 / (evals + rel * md)).unsqueeze(1) * qt_xty
                mse = 0.0
                for i0 in range(0, N_va, chunk_n):
                    i1 = min(i0 + chunk_n, N_va)
                    mse += float((r_va[i0:i1].double() - xv_q[i0:i1] @ coef).pow(2).sum().item())
                if mse < best_mse:
                    best_mse, best_rel = mse, rel
            del xv_q
            W_blk = (evecs @ ((1.0 / (evals + best_rel * md)).unsqueeze(1) * qt_xty)).T.float()  # [D, bc*D]
            del evals, evecs, qt_xty

            # Exact SVD truncation of each chart matrix W_c [D, D] -> U_c [D, s_rank], V_c [s_rank, D]
            for j in range(bc):
                Wc = W_blk[:, j * D : (j + 1) * D]  # [D, D]
                if s_rank < D:
                    u_s, sv_s, vh_s = torch.linalg.svd(Wc, full_matrices=False)
                    sq_s = sv_s[:s_rank].sqrt()
                    U_list[c0 + j] = (u_s[:, :s_rank] * sq_s.unsqueeze(0)).contiguous()
                    V_list[c0 + j] = (sq_s.unsqueeze(1) * vh_s[:s_rank, :]).contiguous()
                else:
                    U_list[c0 + j] = Wc.contiguous()
                    V_list[c0 + j] = torch.eye(D, dtype=torch.float32, device=dev)
            del W_blk

            pred_tr = pred_tr + _eval_block(x_tr, a_tr, c0, c1)
            pred_va = pred_va + _eval_block(x_va, a_va, c0, c1)
            pred_od = pred_od + _eval_block(x_od, a_od, c0, c1)

        # Exact linear spine re-centering after full sweep!
        nl_tr = pred_tr - F.linear(x_tr, w0)
        nl_va = pred_va - F.linear(x_va, w0)
        nl_od = pred_od - F.linear(x_od, w0)
        w0, _ = solve_ridge_eigen_cv(x_tr, y_tr - nl_tr, x_va, y_va - nl_va)
        pred_tr = F.linear(x_tr, w0) + nl_tr
        pred_va = F.linear(x_va, w0) + nl_va
        pred_od = F.linear(x_od, w0) + nl_od

    # Exact bf16 parity check!
    pred_od_bf16 = F.linear(x_od.to(torch.bfloat16), w0.to(torch.bfloat16)).float() + _eval_block(x_od, a_od, 0, R_c, bf16_sim=True)
    params_M = (D * D + 2 * R_c * s_rank * D + 256 * R_c) / 1e6
    return {
        "w0": w0,
        "U_all": torch.cat(U_list, dim=1).contiguous(),   # [D, R_c * s_rank]
        "V_all": torch.cat(V_list, dim=0).contiguous(),   # [R_c * s_rank, D]
        "pred_tr": pred_tr,
        "pred_va": pred_va,
        "pred_od": pred_od,
        "pred_od_bf16": pred_od_bf16,
        "params_M_per_L": round(params_M, 2),
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(88)
    N_tr, N_va, N_od, D, E, R_c, s = 1200, 300, 300, 32, 16, 4, 6
    rw = torch.randn(E, D) * 0.4
    x_all = torch.randn(N_tr + N_va + N_od, D)
    p_all = F.softmax(F.linear(x_all, rw) / 0.75, dim=-1)
    p_bar, C_r, a_sc = fit_router_pca_basis(p_all[:N_tr], max_r=R_c)
    a_all = ((p_all - p_bar) @ C_r) * a_sc

    # Ground-truth smooth-router bilinear field
    W0_t = torch.randn(D, D) * 0.2
    U_t = [torch.randn(D, s) * 0.25 for _ in range(R_c)]
    V_t = [torch.randn(s, D) * 0.25 for _ in range(R_c)]
    y_all = F.linear(x_all, W0_t)
    for c in range(R_c):
        y_all = y_all + a_all[:, c : c + 1] * F.linear(F.linear(x_all, V_t[c]), U_t[c])

    xtr, xva, xod = x_all[:N_tr], x_all[N_tr : N_tr + N_va], x_all[N_tr + N_va :]
    atr, ava, aod = a_all[:N_tr], a_all[N_tr : N_tr + N_va], a_all[N_tr + N_va :]
    ytr, yva, yod = y_all[:N_tr], y_all[N_tr : N_tr + N_va], y_all[N_tr + N_va :]

    res = fit_full2048_router_bilinear_stagewise(
        xtr, atr, ytr, xva, ava, yva, xod, aod,
        r_charts=R_c, rank_per_chart=s, charts_per_stage=2, n_backfit_passes=2,
    )
    r2_fp32 = eval_field_metrics(yod, res["pred_od"])["r2"]
    r2_bf16 = eval_field_metrics(yod, res["pred_od_bf16"])["r2"]
    # Verify exact no_dc (`F(0) == 0`)
    zero_x = torch.zeros(2, D)
    zero_a = torch.randn(2, R_c)
    h0 = F.linear(zero_x, res["V_all"]).view(2, R_c, s) * zero_a.unsqueeze(-1)
    y0 = F.linear(zero_x, res["w0"]) + F.linear(h0.reshape(2, R_c * s), res["U_all"])
    assert r2_fp32 > 0.99, f"Expected near-exact recovery, got {r2_fp32}"
    assert abs(r2_fp32 - r2_bf16) < 0.005, f"bf16 parity drift: {r2_fp32} vs {r2_bf16}"
    assert float(y0.abs().max()) == 0.0
    print(f"[iter14 SMOKE PASS — 0 SGD] RouterBilinear OOD_R2={r2_fp32:.5f} | bf16={r2_bf16:.5f} | no_dc=0.0!")


# ---------------------------------------------------------------------------
# 2. Main A100 Iteration-14 Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--j_lens_path", type=str, default="/content/out/jspace/j_lens_40L.safetensors")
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
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    j_lens_p = Path(args.j_lens_path)
    j_sd = load_safetensors(str(j_lens_p), device="cpu") if j_lens_p.exists() else None

    tr_seqs, va_seqs, ood_seqs, c_meta = build_clean_rich_3split_corpus(engine.tokenizer, engine.V, n_chat=240, n_py=240, n_prose=140, max_len=160)
    all_seqs = tr_seqs + va_seqs + ood_seqs
    n_tr_d, n_va_d = len(tr_seqs), len(va_seqs)
    B = len(all_seqs)
    T_max = max(len(s) for s in all_seqs)
    ids_all = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        ids_all[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_all[i, : len(s)] = 1

    probe_L = [4, 12, 20, 28]
    skip_sink = 4
    p_x_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p_x_od: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    cal_x_L: List[List[torch.Tensor]] = [[] for _ in range(R)]
    raw_sq = [0.0] * R
    tcnt = [0] * R

    # Collect 64 calibration docs across ALL 40 layers (~7,500 tokens/layer for exact W0 fit!) + full 637 docs on probe_L!
    for i0 in range(0, B, 16):
        i1 = min(i0 + 16, B)
        ids_b = ids_all[i0:i1].to(dev)
        am_b = am_all[i0:i1].to(dev)
        rec = list(range(R)) if i0 < 64 else probe_L
        out = engine.forward_with_editor(ids_b, attention_mask=am_b, record_layers=rec)
        for bi in range(i1 - i0):
            di = i0 + bi
            sl = int(am_all[di].sum().item())
            if sl <= skip_sink:
                continue
            for L in probe_L:
                xm = out["m_in"][L][bi, skip_sink:sl].float()
                if di < n_tr_d:
                    p_x_tr[L].append(xm)
                elif di < n_tr_d + n_va_d:
                    p_x_va[L].append(xm)
                else:
                    p_x_od[L].append(xm)
        if i0 < 64:
            mm = am_all[i0:i1].clone()
            mm[:, :skip_sink] = 0
            vi = (mm.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            if vi.numel() > 0:
                for L in range(R):
                    ym = out["moe_out"][L].reshape(-1, D)[vi].float()
                    raw_sq[L] += float(ym.pow(2).sum().item())
                    tcnt[L] += int(ym.numel())
                    cal_x_L[L].append(out["m_in"][L].reshape(-1, D)[vi].to(torch.bfloat16).cpu())
        del out, ids_b, am_b
    print(f"[iter14] Collected states in {time.time()-t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # PART 1: LIVE 40-LAYER `W0 + PURE QUAD` ORACLES (IS `SiLU` EVEN NEEDED?!)
    # -------------------------------------------------------------------------
    print("\n=== PART 1: LIVE 40-LAYER `W0 + PURE QUAD` ORACLES (Testing the 0.955 R^2 Zero-SiLU Law Live!) ===", flush=True)
    tp1 = time.time()
    probes = build_microscope_probes()
    p_toks = [engine.tokenizer.encode(format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp = len(p_toks)
    Tp = max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    last_pos = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        last_pos.append(len(s) - 1)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)

    v_names = ["V0_SoftT0.75_Oracle", "V1_W0_Plus_Q_Router", "V2_W0_Plus_Q_Pbar", "V3_W0_Plus_Pbar_SwiGLU", "V4_W0_Linear_Floor"]
    h_init = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
    h_vars: Dict[str, torch.Tensor] = {v: h_init.clone() for v in v_names}
    r2_avg: Dict[str, List[float]] = {v: [] for v in v_names}

    for L in range(R):
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight
        moe = engine.moe_nf4[L]
        chunks_L: List[Dict[str, torch.Tensor]] = []
        for e0 in range(0, int(moe.num_experts), 64):
            e1 = min(e0 + 64, int(moe.num_experts))
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.bfloat16)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.bfloat16)
            g_w, u_w = gu.chunk(2, dim=1)
            chunks_L.append({"e0": e0, "e1": e1, "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous()})
            del gu

        xc = torch.cat(cal_x_L[L], dim=0)[:6144].float().to(dev)
        n_c_tr = int(0.82 * int(xc.shape[0]))
        xc_tr, xc_va = xc[:n_c_tr], xc[n_c_tr:]
        p_bar_L = F.softmax(F.linear(xc_tr, rw.float()) / 0.75, dim=-1).mean(dim=0)

        # Target Soft_T0.75 scaled to exact raw RMS
        y_s_all = eval_moe_unified_variant(chunks_L, xc.bfloat16(), rw, p_bar_L, mode="soft_silu", temp=0.75).float()
        r_raw = math.sqrt(max(raw_sq[L] / max(tcnt[L], 1), 1e-12))
        sc_soft = min(7.0, max(0.5, r_raw / float(y_s_all.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        y_s_tr, y_s_va = y_s_all[:n_c_tr] * sc_soft, y_s_all[n_c_tr:] * sc_soft
        del y_s_all

        w0_y, _ = solve_ridge_eigen_cv(xc_tr, y_s_tr, xc_va, y_s_va)
        r_va = y_s_va - F.linear(xc_va, w0_y)
        r2_avg["V4_W0_Linear_Floor"].append(eval_field_metrics(y_s_va, F.linear(xc_va, w0_y))["r2"])

        # Fit exact W_lin_eff + scalar alpha for Q_router, Q_pbar, Pbar_SwiGLU on this layer!
        def _fit_law(mode_s: str, vkey: str) -> Tuple[torch.Tensor, float]:
            z_all = eval_moe_unified_variant(chunks_L, xc.bfloat16(), rw, p_bar_L, mode=mode_s, temp=0.75).float()
            z_tr, z_va = z_all[:n_c_tr], z_all[n_c_tr:]
            wz, _ = solve_ridge_eigen_cv(xc_tr, z_tr, xc_va, z_va)
            rz_va = z_va - F.linear(xc_va, wz)
            a = float((rz_va * r_va).sum() / rz_va.pow(2).sum().clamp_min(1e-12))
            w_eff = (w0_y - a * wz).contiguous()
            p_va = F.linear(xc_va, w_eff) + a * z_va
            r2_avg[vkey].append(eval_field_metrics(y_s_va, p_va)["r2"])
            del z_all, wz, rz_va
            return w_eff, a

        w_rt, a_rt = _fit_law("soft_quad", "V1_W0_Plus_Q_Router")
        w_pb, a_pb = _fit_law("pbar_quad", "V2_W0_Plus_Q_Pbar")
        w_ps, a_ps = _fit_law("pbar_silu", "V3_W0_Plus_Pbar_SwiGLU")

        # Advance all 5 live 40-layer variants!
        for vname in v_names:
            h = h_vars[vname]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids_p, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            if vname == "V0_SoftT0.75_Oracle":
                y_m = eval_moe_unified_variant(chunks_L, m_flat, rw, p_bar_L, mode="soft_silu", temp=0.75).float() * sc_soft
            elif vname == "V1_W0_Plus_Q_Router":
                y_m = F.linear(m_flat.float(), w_rt) + a_rt * eval_moe_unified_variant(chunks_L, m_flat, rw, p_bar_L, mode="soft_quad", temp=0.75).float()
            elif vname == "V2_W0_Plus_Q_Pbar":
                y_m = F.linear(m_flat.float(), w_pb) + a_pb * eval_moe_unified_variant(chunks_L, m_flat, rw, p_bar_L, mode="pbar_quad", temp=0.75).float()
            elif vname == "V3_W0_Plus_Pbar_SwiGLU":
                y_m = F.linear(m_flat.float(), w_ps) + a_ps * eval_moe_unified_variant(chunks_L, m_flat, rw, p_bar_L, mode="pbar_silu", temp=0.75).float()
            else:
                y_m = F.linear(m_flat.float(), w0_y)
            m_out = (y_m + sh_o.float()).to(engine.dtype).view(Bp, Tp, D)
            h_vars[vname] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        del chunks_L, xc, w0_y, w_rt, w_pb, w_ps
        if (L + 1) % 10 == 0 or L == R - 1:
            print(f"  [Part 1 layer-major] L{L:02d}/39 done ({time.time()-tp1:.1f}s)", flush=True)

    p1_res: Dict[str, Any] = {}
    idx_ar = torch.arange(Bp, device=dev)
    lp_t = torch.tensor(last_pos, dtype=torch.long, device=dev)
    for vname in v_names:
        h_fin = engine.final_mixer(h_vars[vname])
        logits_last = F.linear(h_fin[idx_ar, lp_t], engine.lm_head_weight).float().cpu()
        ev = score_variant_logits(logits_last, probes, engine.tokenizer)
        ax = ev["summary"]
        mr2 = sum(r2_avg[vname]) / max(len(r2_avg[vname]), 1) if r2_avg[vname] else 1.0
        print(
            f"  [{vname:<24} (40L_R2={mr2:.3f})] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% CF={ax['counterfactual']['top1_acc']*100:3.0f}% "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% | REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        p1_res[vname] = {"mean_40L_val_r2": round(mr2, 4), "four_axis": ev}

    del h_vars, h_init, ids_p, am_p, pe_p, idx_p, conv_p, cal_x_L
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART 2: 8-WAY FULL-2048-D-OUTPUT & FULL-2048-D-INPUT SMOOTH-ROUTER BAKE-OFF!
    # -------------------------------------------------------------------------
    print("\n=== PART 2: FULL-2048-D SMOOTH-ROUTER BILINEAR BAKE-OFF ON L04, L12, L20, L28 (ZERO K=512 BOTTLENECK!) ===", flush=True)
    p2_res: Dict[str, Any] = {}
    for L in probe_L:
        xtr = torch.cat(p_x_tr[L], dim=0).to(dev)
        xva = torch.cat(p_x_va[L], dim=0).to(dev)
        xod = torch.cat(p_x_od[L], dim=0).to(dev)
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight.float().to(dev)
        moe = engine.moe_nf4[L]

        J_mlp_half = None
        if j_sd is not None and "J_mlp" in j_sd:
            Jm = j_sd["J_mlp"][L].double().to(dev)
            ev_jm, vc_jm = torch.linalg.eigh(0.5 * (Jm + Jm.T))
            J_mlp_half = (vc_jm * ev_jm.clamp_min(0.0).sqrt().unsqueeze(0) @ vc_jm.T).float()
            del Jm, ev_jm, vc_jm

        chunks_L: List[Dict[str, torch.Tensor]] = []
        for e0 in range(0, int(moe.num_experts), 64):
            e1 = min(e0 + 64, int(moe.num_experts))
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.bfloat16)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.bfloat16)
            g_w, u_w = gu.chunk(2, dim=1)
            chunks_L.append({"e0": e0, "e1": e1, "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous()})
            del gu

        p_tr = F.softmax(F.linear(xtr, rw) / 0.75, dim=-1)
        p_va = F.softmax(F.linear(xva, rw) / 0.75, dim=-1)
        p_od = F.softmax(F.linear(xod, rw) / 0.75, dim=-1)
        p_bar, C_r, a_sc = fit_router_pca_basis(p_tr, max_r=64)
        a_tr = ((p_tr - p_bar) @ C_r) * a_sc
        a_va = ((p_va - p_bar) @ C_r) * a_sc
        a_od = ((p_od - p_bar) @ C_r) * a_sc

        ytr = eval_moe_unified_variant(chunks_L, xtr.bfloat16(), rw, p_bar, mode="soft_silu", temp=0.75).float()
        yva = eval_moe_unified_variant(chunks_L, xva.bfloat16(), rw, p_bar, mode="soft_silu", temp=0.75).float()
        yod = eval_moe_unified_variant(chunks_L, xod.bfloat16(), rw, p_bar, mode="soft_silu", temp=0.75).float()
        del chunks_L, p_tr, p_va, p_od
        torch.cuda.empty_cache()

        l_rec: Dict[str, Any] = {}
        print(f"\n  ==================== LAYER L{L:02d} (N_tr={xtr.shape[0]:,}, N_ood={xod.shape[0]:,}) ====================", flush=True)

        w0_init, _ = solve_ridge_eigen_cv(xtr, ytr, xva, yva)
        rtr, rva = ytr - F.linear(xtr, w0_init), yva - F.linear(xva, w0_init)
        w0_e, w0_j = eval_field_metrics(yod, F.linear(xod, w0_init))["r2"], eval_j_r2(yod, F.linear(xod, w0_init), J_mlp_half)
        l_rec["W0_Linear"] = {"params_M_per_L": 4.19, "euc_ood": w0_e, "j_ood": w0_j}
        print(f"    [{'W0_Linear':<28} ( 4.2M/L)] Euc={w0_e:.4f} | J_OOD={w0_j:.4f}", flush=True)

        # Input PCA basis V_x128 & output K=512 basis for B0/B1/B5/B6/B7
        c_x = (xtr.double().T @ xtr.double()) / float(int(xtr.shape[0]))
        _, vx = torch.linalg.eigh(0.5 * (c_x + c_x.T))
        V_x128 = vx[:, -128:].flip(1).T.float().contiguous()
        del c_x, vx
        zsc128 = 1.0 / F.linear(xtr, V_x128).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        ti128, tj128 = torch.triu_indices(128, 128, device=dev)

        c_r = (rtr.double().T @ rtr.double()) / float(int(xtr.shape[0]))
        _, vr = torch.linalg.eigh(0.5 * (c_r + c_r.T))
        u512 = vr[:, -512:].flip(1).float().contiguous()
        del c_r, vr

        def _f_p128(xb, ab):
            z = F.linear(xb, V_x128) * zsc128.unsqueeze(0)
            return z[:, ti128] * z[:, tj128]

        # B0: Poly128 with K=512 (baseline)
        ta = time.time()
        p_tr0, p_va0, p_od0, _ = solve_feat_ridge_clean(_f_p128, int(ti128.numel()), xtr, a_tr, rtr @ u512, xva, a_va, rva @ u512, xod, a_od)
        nl0_tr, nl0_va, nl0_od = p_tr0 @ u512.T, p_va0 @ u512.T, p_od0 @ u512.T
        w0_b0, _ = solve_ridge_eigen_cv(xtr, ytr - nl0_tr, xva, yva - nl0_va)
        pod_b0 = F.linear(xod, w0_b0) + nl0_od
        l_rec["B0_Poly128_K512"] = {"params_M_per_L": 9.1, "euc_ood": eval_field_metrics(yod, pod_b0)["r2"], "j_ood": eval_j_r2(yod, pod_b0, J_mlp_half)}
        print(f"    [{'B0_Poly128_K512':<28} ( 9.1M/L, {time.time()-ta:4.1f}s)] Euc={l_rec['B0_Poly128_K512']['euc_ood']:.4f} | J_OOD={l_rec['B0_Poly128_K512']['j_ood']:.4f}", flush=True)
        del p_tr0, p_va0, p_od0, nl0_tr, nl0_va, nl0_od

        # B1: Poly128 with FULL 2048-D OUTPUT!
        ta = time.time()
        p_tr1, p_va1, p_od1, _ = solve_feat_ridge_clean(_f_p128, int(ti128.numel()), xtr, a_tr, rtr, xva, a_va, rva, xod, a_od)
        w0_b1, _ = solve_ridge_eigen_cv(xtr, ytr - p_tr1, xva, yva - p_va1)
        pod_b1 = F.linear(xod, w0_b1) + p_od1
        l_rec["B1_Poly128_Full2048"] = {"params_M_per_L": 21.1, "euc_ood": eval_field_metrics(yod, pod_b1)["r2"], "j_ood": eval_j_r2(yod, pod_b1, J_mlp_half)}
        print(f"    [{'B1_Poly128_Full2048':<28} (21.1M/L, {time.time()-ta:4.1f}s)] Euc={l_rec['B1_Poly128_Full2048']['euc_ood']:.4f} | J_OOD={l_rec['B1_Poly128_Full2048']['j_ood']:.4f}", flush=True)
        del p_tr1, p_va1, p_od1

        # B2: RouterFullX R=8, rank=512 (FULL 2048-D IN x FULL 2048-D OUT!)
        ta = time.time()
        b2 = fit_full2048_router_bilinear_stagewise(xtr, a_tr, ytr, xva, a_va, yva, xod, a_od, r_charts=8, rank_per_chart=512, charts_per_stage=2, n_backfit_passes=1)
        l_rec["B2_RouterFullX_R8_Rank512"] = {"params_M_per_L": b2["params_M_per_L"], "euc_ood": eval_field_metrics(yod, b2["pred_od"])["r2"], "euc_bf16": eval_field_metrics(yod, b2["pred_od_bf16"])["r2"], "j_ood": eval_j_r2(yod, b2["pred_od"], J_mlp_half)}
        print(f"    [{'B2_RouterFullX_R8_Rank512':<28} ({b2['params_M_per_L']:4.1f}M/L, {time.time()-ta:4.1f}s)] Euc={l_rec['B2_RouterFullX_R8_Rank512']['euc_ood']:.4f} (bf16={l_rec['B2_RouterFullX_R8_Rank512']['euc_bf16']:.4f}) | J_OOD={l_rec['B2_RouterFullX_R8_Rank512']['j_ood']:.4f}", flush=True)
        del b2

        # B3: RouterFullX R=16, rank=256 (M=4096 width!)
        ta = time.time()
        b3 = fit_full2048_router_bilinear_stagewise(xtr, a_tr, ytr, xva, a_va, yva, xod, a_od, r_charts=16, rank_per_chart=256, charts_per_stage=2, n_backfit_passes=1)
        l_rec["B3_RouterFullX_R16_Rank256"] = {"params_M_per_L": b3["params_M_per_L"], "euc_ood": eval_field_metrics(yod, b3["pred_od"])["r2"], "euc_bf16": eval_field_metrics(yod, b3["pred_od_bf16"])["r2"], "j_ood": eval_j_r2(yod, b3["pred_od"], J_mlp_half)}
        print(f"    [{'B3_RouterFullX_R16_Rank256':<28} ({b3['params_M_per_L']:4.1f}M/L, {time.time()-ta:4.1f}s)] Euc={l_rec['B3_RouterFullX_R16_Rank256']['euc_ood']:.4f} (bf16={l_rec['B3_RouterFullX_R16_Rank256']['euc_bf16']:.4f}) | J_OOD={l_rec['B3_RouterFullX_R16_Rank256']['j_ood']:.4f}", flush=True)
        del b3

        # B4: RouterFullX R=32, rank=128 (M=4096 width — 21.0M/L!)
        ta = time.time()
        b4 = fit_full2048_router_bilinear_stagewise(xtr, a_tr, ytr, xva, a_va, yva, xod, a_od, r_charts=32, rank_per_chart=128, charts_per_stage=2, n_backfit_passes=1)
        l_rec["B4_RouterFullX_R32_Rank128"] = {"params_M_per_L": b4["params_M_per_L"], "euc_ood": eval_field_metrics(yod, b4["pred_od"])["r2"], "euc_bf16": eval_field_metrics(yod, b4["pred_od_bf16"])["r2"], "j_ood": eval_j_r2(yod, b4["pred_od"], J_mlp_half)}
        print(f"    [{'B4_RouterFullX_R32_Rank128':<28} ({b4['params_M_per_L']:4.1f}M/L, {time.time()-ta:4.1f}s)] Euc={l_rec['B4_RouterFullX_R32_Rank128']['euc_ood']:.4f} (bf16={l_rec['B4_RouterFullX_R32_Rank128']['euc_bf16']:.4f}) | J_OOD={l_rec['B4_RouterFullX_R32_Rank128']['j_ood']:.4f}", flush=True)

        # B4b: RouterFullX R=48, rank=128 (M=6144 width — 29.4M/L!)
        ta = time.time()
        b4b = fit_full2048_router_bilinear_stagewise(xtr, a_tr, ytr, xva, a_va, yva, xod, a_od, r_charts=48, rank_per_chart=128, charts_per_stage=2, n_backfit_passes=1)
        l_rec["B4b_RouterFullX_R48_Rank128"] = {"params_M_per_L": b4b["params_M_per_L"], "euc_ood": eval_field_metrics(yod, b4b["pred_od"])["r2"], "euc_bf16": eval_field_metrics(yod, b4b["pred_od_bf16"])["r2"], "j_ood": eval_j_r2(yod, b4b["pred_od"], J_mlp_half)}
        print(f"    [{'B4b_RouterFullX_R48_Rank128':<28} ({b4b['params_M_per_L']:4.1f}M/L, {time.time()-ta:4.1f}s)] Euc={l_rec['B4b_RouterFullX_R48_Rank128']['euc_ood']:.4f} (bf16={l_rec['B4b_RouterFullX_R48_Rank128']['euc_bf16']:.4f}) | J_OOD={l_rec['B4b_RouterFullX_R48_Rank128']['j_ood']:.4f}", flush=True)

        # B5: RouterLin R=64 x r_x=128 -> FULL 2048-D OUTPUT (21.0M/L)
        ta = time.time()
        def _f_b5(xb, ab):
            z = F.linear(xb, V_x128) * zsc128.unsqueeze(0)
            return (ab[:, :64].unsqueeze(2) * z.unsqueeze(1)).reshape(int(xb.shape[0]), 64 * 128)
        p_tr5, p_va5, p_od5, _ = solve_feat_ridge_clean(_f_b5, 8192, xtr, a_tr, rtr, xva, a_va, rva, xod, a_od)
        w0_b5, _ = solve_ridge_eigen_cv(xtr, ytr - p_tr5, xva, yva - p_va5)
        pod_b5 = F.linear(xod, w0_b5) + p_od5
        l_rec["B5_RouterLin_R64x128_F2048"] = {"params_M_per_L": 21.0, "euc_ood": eval_field_metrics(yod, pod_b5)["r2"], "j_ood": eval_j_r2(yod, pod_b5, J_mlp_half)}
        print(f"    [{'B5_RouterLin_R64x128_F2048':<28} (21.0M/L, {time.time()-ta:4.1f}s)] Euc={l_rec['B5_RouterLin_R64x128_F2048']['euc_ood']:.4f} | J_OOD={l_rec['B5_RouterLin_R64x128_F2048']['j_ood']:.4f}", flush=True)
        del p_tr5, p_va5, p_od5

        # B6: RouterQuad R=16 x Poly2(32) -> FULL 2048-D OUTPUT (21.5M/L, degree-3!)
        ta = time.time()
        ti32, tj32 = torch.triu_indices(32, 32, device=dev)
        V_x32, zsc32 = V_x128[:32], zsc128[:32]
        def _f_b6(xb, ab):
            z = F.linear(xb, V_x32) * zsc32.unsqueeze(0)
            q = z[:, ti32] * z[:, tj32]  # [N, 528]
            return (ab[:, :16].unsqueeze(2) * q.unsqueeze(1)).reshape(int(xb.shape[0]), 16 * 528)
        p_tr6, p_va6, p_od6, _ = solve_feat_ridge_clean(_f_b6, 16 * 528, xtr, a_tr, rtr, xva, a_va, rva, xod, a_od)
        w0_b6, _ = solve_ridge_eigen_cv(xtr, ytr - p_tr6, xva, yva - p_va6)
        pod_b6 = F.linear(xod, w0_b6) + p_od6
        l_rec["B6_RouterQuad_R16xP32_F2048"] = {"params_M_per_L": 21.5, "euc_ood": eval_field_metrics(yod, pod_b6)["r2"], "j_ood": eval_j_r2(yod, pod_b6, J_mlp_half)}
        print(f"    [{'B6_RouterQuad_R16xP32_F2048':<28} (21.5M/L, {time.time()-ta:4.1f}s)] Euc={l_rec['B6_RouterQuad_R16xP32_F2048']['euc_ood']:.4f} | J_OOD={l_rec['B6_RouterQuad_R16xP32_F2048']['j_ood']:.4f}", flush=True)
        del p_tr6, p_va6, p_od6

        # B7: COMBO FRONT-LOADED CHAMPION = B4b_RouterFullX_R48_Rank128 (or B4) + Poly128(K=512)!
        ta = time.time()
        rem_tr = (ytr - b4["pred_tr"]) @ u512
        rem_va = (yva - b4["pred_va"]) @ u512
        pp_tr, pp_va, pp_od, _ = solve_feat_ridge_clean(_f_p128, int(ti128.numel()), xtr, a_tr, rem_tr, xva, a_va, rem_va, xod, a_od)
        pod_b7 = b4["pred_od"] + pp_od @ u512.T
        l_rec["B7_Combo_B4_Plus_Poly128"] = {"params_M_per_L": round(b4["params_M_per_L"] + 4.9, 2), "euc_ood": eval_field_metrics(yod, pod_b7)["r2"], "j_ood": eval_j_r2(yod, pod_b7, J_mlp_half)}
        print(f"    [{'B7_Combo_B4_Plus_Poly128':<28} ({l_rec['B7_Combo_B4_Plus_Poly128']['params_M_per_L']:4.1f}M/L, {time.time()-ta:4.1f}s)] Euc={l_rec['B7_Combo_B4_Plus_Poly128']['euc_ood']:.4f} | J_OOD={l_rec['B7_Combo_B4_Plus_Poly128']['j_ood']:.4f}", flush=True)

        # B7b: B4b (R48 x rank-128) + Poly128(K=512) -> 34.3M/L on L00..L19!
        rem_tr_b = (ytr - b4b["pred_tr"]) @ u512
        rem_va_b = (yva - b4b["pred_va"]) @ u512
        pp_tr_b, pp_va_b, pp_od_b, _ = solve_feat_ridge_clean(_f_p128, int(ti128.numel()), xtr, a_tr, rem_tr_b, xva, a_va, rem_va_b, xod, a_od)
        pod_b7b = b4b["pred_od"] + pp_od_b @ u512.T
        l_rec["B7b_Combo_B4b_Plus_Poly128"] = {"params_M_per_L": round(b4b["params_M_per_L"] + 4.9, 2), "euc_ood": eval_field_metrics(yod, pod_b7b)["r2"], "j_ood": eval_j_r2(yod, pod_b7b, J_mlp_half)}
        print(f"    [{'B7b_Combo_B4b_Plus_Poly128':<28} ({l_rec['B7b_Combo_B4b_Plus_Poly128']['params_M_per_L']:4.1f}M/L)] Euc={l_rec['B7b_Combo_B4b_Plus_Poly128']['euc_ood']:.4f} | J_OOD={l_rec['B7b_Combo_B4b_Plus_Poly128']['j_ood']:.4f}", flush=True)

        # B8: Unified (MoE + shared_expert) check using B4!
        sh_tr = (F.sigmoid(layer.mlp.shared_expert_gate(xtr.bfloat16())) * layer.mlp.shared_expert(xtr.bfloat16())).float()
        sh_va = (F.sigmoid(layer.mlp.shared_expert_gate(xva.bfloat16())) * layer.mlp.shared_expert(xva.bfloat16())).float()
        sh_od = (F.sigmoid(layer.mlp.shared_expert_gate(xod.bfloat16())) * layer.mlp.shared_expert(xod.bfloat16())).float()
        b8 = fit_full2048_router_bilinear_stagewise(xtr, a_tr, ytr + sh_tr, xva, a_va, yva + sh_va, xod, a_od, r_charts=32, rank_per_chart=128, charts_per_stage=2, n_backfit_passes=1)
        l_rec["B8_Unified_MoEPlusSh_B4"] = {"params_M_per_L": b8["params_M_per_L"], "euc_ood": eval_field_metrics(yod + sh_od, b8["pred_od"])["r2"], "j_ood": eval_j_r2(yod + sh_od, b8["pred_od"], J_mlp_half)}
        print(f"    [{'B8_Unified_MoEPlusSh_B4':<28} ({b8['params_M_per_L']:4.1f}M/L)] Euc={l_rec['B8_Unified_MoEPlusSh_B4']['euc_ood']:.4f} | J_OOD={l_rec['B8_Unified_MoEPlusSh_B4']['j_ood']:.4f}", flush=True)

        p2_res[f"L{L:02d}"] = l_rec
        del xtr, xva, xod, ytr, yva, yod, a_tr, a_va, a_od, b4, b4b, b8, sh_tr, sh_va, sh_od, J_mlp_half
        p_x_tr[L] = p_x_va[L] = p_x_od[L] = []
        torch.cuda.empty_cache()

    out_json = out_dir / "iter14_full2048_router_bilinear_and_quad_oracle.json"
    _atomic_json_save(
        {
            "phase": "iter14_full2048_router_bilinear_and_quad_oracle",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "corpus_meta": c_meta,
            "part1_w0_plus_quad_oracles_40L": p1_res,
            "part2_full2048_router_bilinear": p2_res,
        },
        out_json,
    )
    print(f"\n[iter14] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
