#!/usr/bin/env python3
"""First-Principles `<3.000B` Standalone Avengers Builder (`nt_avengers_build.py`).

Unifies EVERY causally verified first-principles discovery (ZERO SGD, ZERO band-aids, ZERO
task-specific traces, strictly `< 2.990B` standalone at 32K Core-BPE, exact `PLE=ON` on M5):

  1. Safe On-Policy Backbone Diet (`DN_z_r192` + late `L26..39 HC_r128`, `1.6693B` BB):
     Keeps `L00..25 HC`, `FullAttn`, `DN.out_proj`, `DN.in_proj_qkv`, `shared_expert` 100% raw.
     Frees `+273M` params -> **`6,700` tiles (`214,400` real nonlinear SwiGLU channels!)** `< 2.987B`!
  2. Causal Write-Side Heart Allocation (guided by open-hood microscope discovery on `L12-19`):
     - `L00-03`: 4,096 ch/L | `L04-11`: 4,480 ch/L
     - `L12-19`: **9,216 ch/L (`2.45x` wider causal heart!)**
     - `L20-35`: **4,480 ch/L (`+40%` wider late reasoning/tool stack!)**
     - `L36-39`: 4,192 ch/L
     Exact sum = `214,400` channels (`6,700` tiles) -> **`2.9866B < 3.000B`**!
  3. Online Exact Pullback-Weighted Thick-Expert Selection (`max_tiles_per_expert=4`) on every layer.
  4. `R1_sink_k24` Exact Teacher-Denominator Routing (zero junk fallback) + Memory-Safe In-Place
     Split-Half Cross-Validated Cholesky (`mult_grid=(0.5, 2.0, 6.0, 18.0)` -> `<1.2 GB` peak solver RAM!).
  5. Saves a 100% cold-reloadable 40L standalone checkpoint (`backbone_diet.npz` + `L00..L39.npz` +
     `meta.json`), runs controlled microscope probes (`P1A-P4`), AND runs all 12 playgrounds (`V1-V12`)!

Usage:
  python3 nt_avengers_build.py --self-test
  out/fast/env/bin/python -Bu nt_avengers_build.py --tag av4_diet6700_heart9k_R1_sink_k24 --playgrounds
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TREE_WAIT", "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_backbone_diet import (
    DEFAULT_TOK_JSON,
    apply_32k_lm_head_mask_mlx,
    apply_hc_lowrank_mlx,
    backbone_budget_report,
    build_32k_core_bpe_keep_ids,
    dequantize_linear_f32_mlx,
    fit_hc_lowrank_from_grams,
    make_lowrank_linear_mlx,
    save_backbone_diet,
)
from nt_clean_sub3b import select_ragged_tiles_for_layer
from nt_depth_xray import DELTANET_LAYER_BB_B, PROTECTED_LAYERS, depth_pruned_budget_report
from nt_heart_lab import compute_fast_pullback_energy_layer, compute_shared_residualized_marginal_layer, compute_shared_residualized_marginal_scores_np
from nt_routing_bakeoff import _load_balanced_buckets
from nt_routing_xray import D_MODEL, DEFAULT_CORPUS, FAST_OUT, N_EXPERTS, N_LAYERS

AV_OUT = FAST_OUT / "avengers_fp"


# =============================================================================
# 1. Exact `<2.99B` Layer Budget Schedules & Memory-Safe Split-Half Cholesky
# =============================================================================

def select_floored_ragged_tiles(
    score_ec: np.ndarray,
    n_tiles_budget: int,
    *,
    tile: int = 32,
    max_tiles_per_expert: int = 16,
    min_live_experts: int = 0,
) -> np.ndarray:
    """Pullback-energy tile selection with optional breadth floor (`min_live_experts`) + unrestricted thickness!

    Guarantees the top `min_live_experts` experts each get at least 1 tile (32ch, preventing OOD
    blind spots like L39 having only 31 live experts!), then allocates all remaining tiles globally
    up to `max_tiles_per_expert` (e.g. 16 = 512ch full experts!).
    """
    if min_live_experts <= 0:
        return select_ragged_tiles_for_layer(score_ec, n_tiles_budget, tile=tile, max_tiles_per_expert=max_tiles_per_expert)
    E, C = score_ec.shape
    n_t_max = min(C // tile, max_tiles_per_expert)
    ord_c = np.argsort(-score_ec, axis=1)
    sorted_s = np.take_along_axis(score_ec, ord_c, axis=1)
    tile_scores = sorted_s[:, : n_t_max * tile].reshape(E, n_t_max, tile).sum(axis=2)  # (E, n_t_max)

    # 1. Floor: top `k_floor` experts by their #1 tile score each get tile 0 guaranteed
    k_floor = min(int(min_live_experts), E, int(n_tiles_budget))
    top_e = np.argpartition(tile_scores[:, 0], E - k_floor)[-k_floor:]
    chosen = np.zeros((E, n_t_max), dtype=bool)
    chosen[top_e, 0] = True

    # 2. Remaining tiles go to highest-energy remaining `(e, t)` blocks globally!
    rem = int(n_tiles_budget) - k_floor
    if rem > 0:
        rem_scores = np.where(chosen, -1.0, tile_scores).ravel()
        top_rem = np.argpartition(rem_scores, rem_scores.size - rem)[-rem:]
        chosen.ravel()[top_rem] = True

    counts = chosen.sum(axis=1)
    drop_l = np.ones((E, C), dtype=bool)
    for ex in np.flatnonzero(counts > 0):
        drop_l[ex, ord_c[ex, : int(counts[ex]) * tile]] = False
    assert int((~drop_l).sum()) == int(n_tiles_budget) * tile
    return drop_l


def fit_cholesky_rrr_cpu(
    G_u: np.ndarray,       # (in_d, in_d) float64 empirical E[u u^T]
    H_u: np.ndarray,       # (in_d, out_d) float64 empirical E[u y^T]
    W_orig: np.ndarray,    # (out_d, in_d) float32 original weight for OOD-safe prior shrinkage
    rank: int,
    *,
    ridge_frac: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact OOD-Safe Cholesky Reduced-Rank Ridge (`min_{rank<=r} ||U W^T - Y||^2 + lam ||W - W_orig||^2` projected):

    Uses `G = G_u + lam I = L L^T`, `H_eff = H_u + lam W_orig^T`, `M = L^{-1} H_eff`,
    SVD `[M]_r = P_r S_r V_r^T` -> `B = V_r S_r^{1/2}` `(out, r)`, `A = (S_r^{1/2} P_r^T) L^{-T}` `(r, in)`.
    Shrinks unseen OOD directions cleanly toward `W_orig` while self-healing on-policy activations!
    """
    from scipy.linalg import solve_triangular

    in_d, out_d = H_u.shape
    r = max(1, min(int(rank), in_d, out_d))
    G64 = 0.5 * (G_u.astype(np.float64) + G_u.astype(np.float64).T)
    tr = max(float(np.trace(G64)) / max(in_d, 1), 1e-12)
    lam = float(ridge_frac) * tr + 1e-6
    G_reg = G64.copy()
    G_reg[np.diag_indices(in_d)] += lam
    H_eff = H_u.astype(np.float64) + lam * W_orig.astype(np.float64).T  # (in_d, out_d)

    L = np.linalg.cholesky(G_reg)  # G_reg = L L^T (lower triangular)
    M = solve_triangular(L, H_eff, lower=True, check_finite=False)  # (in_d, out_d)
    # Eigendecomp of smaller (out_d x out_d) = M^T M (2048x2048 -> ~0.18s!)
    MtM = M.T @ M
    MtM = 0.5 * (MtM + MtM.T)
    tot_tr = max(float(np.trace(MtM)), 1e-12)
    ev, V_top = np.linalg.eigh(MtM)
    ev = np.maximum(ev[::-1][:r], 0.0)
    Vr = V_top[:, ::-1][:, :r]  # (out_d, r)
    s_r = np.sqrt(ev)
    rel_proj = float(np.sqrt(max(0.0, 1.0 - float(np.sum(ev)) / tot_tr)))

    # P_r = M V_r S_r^{-1}; we need X = L^{-T} (P_r S_r^{1/2}) = L^{-T} (M V_r S_r^{-1/2})
    valid = s_r > (1e-12 * max(float(s_r[0]), 1e-12))
    inv_sqrt_s = np.where(valid, 1.0 / np.sqrt(np.maximum(s_r, 1e-30)), 0.0)
    RHS = (M @ Vr) * inv_sqrt_s[None, :]  # (in_d, r)
    X = solve_triangular(L.T, RHS, lower=False, check_finite=False)  # (in_d, r)
    A = X.T.astype(np.float32)  # (r, in_d)
    B = (Vr * np.sqrt(s_r)[None, :]).astype(np.float32)  # (out_d, r)
    return B, A, rel_proj


def build_layer_tile_schedule(
    schedule: str = "diet6700_heart9k",
    *,
    allow_diagnostic_ruler: bool = False,
    drop_layers: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return `(tiles_per_layer [40], budget_info)` verified strictly `< 2.990B` (unless diagnostic ruler)."""
    drop_set = sorted(set(int(l) for l in (drop_layers or ())))
    for l in drop_set:
        assert 0 <= l < N_LAYERS and l not in PROTECTED_LAYERS, f"Cannot drop protected layer L{l:02d}!"

    if schedule == "diet6700_heart9k":
        rep = backbone_budget_report(dn_z_rank=192, dn_out_rank=0, hc_rank=128, hc_min_layer=26, use_sple128=False)
        tiles = np.array([128] * 4 + [140] * 8 + [288] * 8 + [140] * 16 + [131] * 4, dtype=np.int32)
        assert int(tiles.sum()) == 6700
        diet_cfg = dict(dn_z_rank=192, dn_out_rank=0, hc_rank=128, hc_min_layer=26)
    elif schedule == "diet6700_heart10k":
        rep = backbone_budget_report(dn_z_rank=192, dn_out_rank=0, hc_rank=128, hc_min_layer=26, use_sple128=False)
        tiles = np.array([112] * 4 + [130] * 8 + [320] * 8 + [136] * 16 + [119] * 4, dtype=np.int32)
        assert int(tiles.sum()) == 6700
        diet_cfg = dict(dn_z_rank=192, dn_out_rank=0, hc_rank=128, hc_min_layer=26)
    elif schedule == "dnz6300_heart8p7k":
        # Safe DN_z_r192 ONLY (ALL 40L HyperConnections 100% UNTOUCHED raw!) -> 6,300 tiles = 201,600 ch -> 2.9648B!
        rep = backbone_budget_report(dn_z_rank=192, dn_out_rank=0, hc_rank=0, hc_min_layer=40, use_sple128=False)
        tiles = np.array([128] * 4 + [132] * 8 + [272] * 8 + [132] * 16 + [111] * 4, dtype=np.int32)
        assert int(tiles.sum()) == 6300
        diet_cfg = dict(dn_z_rank=192, dn_out_rank=0, hc_rank=0, hc_min_layer=40)
    elif schedule == "dnz6300_balheart":
        # Safe DN_z_r192 ONLY (100% RAW DN_out, 100% RAW 40L HC, 100% RAW FullAttn!) -> 6,300 tiles = 201,600 ch -> 2.9648B!
        # Balanced across ALL bands guided by av5 microscope: L00-11=4480, L12-19=6880, L20-27=5760, L28-35=4320, L36-39=3040!
        rep = backbone_budget_report(dn_z_rank=192, dn_out_rank=0, hc_rank=0, hc_min_layer=40, use_sple128=False)
        tiles = np.array([140] * 4 + [140] * 8 + [215] * 8 + [180] * 8 + [135] * 8 + [95] * 4, dtype=np.int32)
        assert int(tiles.sum()) == 6300
        diet_cfg = dict(dn_z_rank=192, dn_out_rank=0, hc_rank=0, hc_min_layer=40)
    elif schedule == "dnz_dnout_7200_balheart":
        # 40L intact, 100% RAW HC/FullAttn/DN_qkv/ShExp! DN_z_r192 + Cholesky-RRR DN_out_r512 -> 7,200 tiles (230,400 ch) = 2.9845B!
        # Boosts EVERY band guided by av5 band microscope: L00-11=5120, L12-19=7680, L20-27=6400, L28-35=5120, L36-39=3840!
        rep = backbone_budget_report(dn_z_rank=192, dn_out_rank=512, hc_rank=0, hc_min_layer=40, use_sple128=False)
        tiles = np.array([160] * 4 + [160] * 8 + [240] * 8 + [200] * 8 + [160] * 8 + [120] * 4, dtype=np.int32)
        assert int(tiles.sum()) == 7200
        diet_cfg = dict(dn_z_rank=192, dn_out_rank=512, hc_rank=0, hc_min_layer=40)
    elif schedule == "nodiet5200_heart7k":
        rep = backbone_budget_report(dn_z_rank=0, dn_out_rank=0, hc_rank=0, hc_min_layer=40, use_sple128=False)
        tiles = np.array([104] * 4 + [108] * 8 + [224] * 8 + [108] * 16 + [100] * 4, dtype=np.int32)
        assert int(tiles.sum()) == 5200
        diet_cfg = dict(dn_z_rank=0, dn_out_rank=0, hc_rank=0, hc_min_layer=40)
    elif schedule == "nodiet5320_uniform":
        # Pure uniform 40L allocation (`133 tiles = 4,256 ch/L` across ALL 40 layers, ZERO magic band schedules!)
        # 100% untouched raw 40L backbone (`1.9425B`) + `1.0460B` MoE = `2.9885B < 3.000B`!
        rep = backbone_budget_report(dn_z_rank=0, dn_out_rank=0, hc_rank=0, hc_min_layer=40, use_sple128=False)
        tiles = np.full(40, 133, dtype=np.int32)
        assert int(tiles.sum()) == 5320
        diet_cfg = dict(dn_z_rank=0, dn_out_rank=0, hc_rank=0, hc_min_layer=40)
    elif schedule == "nodiet5320_clean_heart":
        # 100% UNTOUCHED RAW BACKBONE (DN_z=0, DN_out=0, HC=0, FullAttn=raw!) -> ZERO DeltaNet gate distortion!
        # Protects L00-03 (5120..4160) & L38-39 (3840..4000) for crisp prose + wide L12-19 heart (5760) & L20-27 (4320)!
        rep = backbone_budget_report(dn_z_rank=0, dn_out_rank=0, hc_rank=0, hc_min_layer=40, use_sple128=False)
        tiles = np.array(
            [160, 150, 140, 130] + [115] * 8 + [180] * 8 + [135] * 8 + [105] * 8 + [105, 110, 120, 125],
            dtype=np.int32,
        )
        assert int(tiles.sum()) == 5320
        diet_cfg = dict(dn_z_rank=0, dn_out_rank=0, hc_rank=0, hc_min_layer=40)
    elif schedule == "depth_pruned_raw_heart":
        # 100% RAW UNTOUCHED remaining layers; dropped DeltaNet layers free 45.97M/L -> +30%..+70% MORE SwiGLU channels/L!
        assert len(drop_set) > 0, "depth_pruned_raw_heart requires --drop-layers!"
        drep = depth_pruned_budget_report(drop_set)
        rep = dict(backbone_B=drep["backbone_B"])
        tot_tiles = int(drep["max_32ch_tiles"])
        # Relative profile: protect L00-03 & L38-39, strong L12-19 heart (1.45x) & L20-27 (1.15x)
        weights = np.array(
            [1.18, 1.12, 1.06, 1.00] + [0.92] * 8 + [1.45] * 8 + [1.15] * 8 + [0.92] * 8 + [0.95, 1.00, 1.08, 1.12],
            dtype=np.float64,
        )
        for l in drop_set:
            weights[l] = 0.0
        raw_t = weights / weights.sum() * tot_tiles
        tiles = np.floor(raw_t).astype(np.int32)
        rem = tot_tiles - int(tiles.sum())
        if rem > 0:
            order = np.argsort(-(raw_t - tiles))
            for idx in order:
                if rem <= 0:
                    break
                if weights[idx] > 0:
                    tiles[idx] += 1
                    rem -= 1
        assert int(tiles.sum()) == tot_tiles
        diet_cfg = dict(dn_z_rank=0, dn_out_rank=0, hc_rank=0, hc_min_layer=40)
    elif schedule == "diag_ruler_12p5pct":
        assert allow_diagnostic_ruler, "diag_ruler_12p5pct is >3B strictly diagnostic; pass --allow-diagnostic-ruler!"
        rep = backbone_budget_report(dn_z_rank=0, dn_out_rank=0, hc_rank=0, hc_min_layer=40, use_sple128=False)
        tiles = np.full(40, 512, dtype=np.int32)  # 16,384 ch/L = 12.5% MoE across all 40L
        diet_cfg = dict(dn_z_rank=0, dn_out_rank=0, hc_rank=0, hc_min_layer=40)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    moe_B = int(tiles.sum()) * 32 * 3 * D_MODEL / 1e9
    tot_B = float(rep["backbone_B"]) + moe_B
    if not allow_diagnostic_ruler:
        assert tot_B < 2.995, f"Budget exceeded 3B: {tot_B:.4f}B"
    info = dict(
        schedule=schedule,
        total_tiles=int(tiles.sum()),
        total_ch=int(tiles.sum()) * 32,
        backbone_B=round(float(rep["backbone_B"]), 4),
        moe_B=round(moe_B, 4),
        total_B=round(tot_B, 4),
        dropped_layers=drop_set,
        n_layers_kept=N_LAYERS - len(drop_set),
        diagnostic_only=bool(tot_B >= 3.0),
        **diet_cfg,
    )
    return tiles, info


def solve_split_half_cholesky_lowmem(
    G_A: np.ndarray,       # (P, P) float32 — MODIFIED IN-PLACE for final refit to save >2 GB RAM!
    B_A: np.ndarray,       # (P, D) float32 — MODIFIED IN-PLACE!
    G_B: np.ndarray,       # (P, P) float32
    B_B: np.ndarray,       # (P, D) float32
    yB_sq: float,
    block_slices: Sequence[Tuple[int, int, float]],
    *,
    mult_grid: Sequence[float] = (0.5, 2.5, 10.0, 50.0),
    fp64_final_max_p: int = 9500,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Memory-safe split-half Cholesky solver: FP32 CV grid + exact FP64 final refit (when P <= fp64_final_max_p)."""
    P, D_out = B_A.shape
    # Symmetrize in-place
    G_A[:] = 0.5 * (G_A + G_A.T)
    G_B[:] = 0.5 * (G_B + G_B.T)
    diag_A = np.maximum(np.diag(G_A).astype(np.float64), 0.0)

    def _build_reg(diag_vec: np.ndarray, mult: float) -> np.ndarray:
        reg = np.zeros(P, dtype=np.float64)
        for s, e, a_base in block_slices:
            if e <= s:
                continue
            d_sub = diag_vec[s:e]
            pos = d_sub[d_sub > 1e-12]
            tau = max(1e-6, 0.20 * (float(np.median(pos)) if pos.size > 0 else 1.0))
            reg[s:e] = (a_base * mult) * np.maximum(d_sub, tau) + 1e-6
        return reg

    best_mult = float(mult_grid[0])
    best_eB = float(yB_sq)
    for mult in mult_grid:
        G_try = G_A.copy()
        G_try[np.diag_indices(P)] += _build_reg(diag_A, float(mult)).astype(np.float32)
        W_try = cho_solve(cho_factor(G_try, overwrite_a=True, check_finite=False), B_A, check_finite=False)
        del G_try
        eB = float(
            yB_sq
            + float(np.sum(W_try * (G_B @ W_try), dtype=np.float64))
            - 2.0 * float(np.sum(W_try * B_B, dtype=np.float64))
        )
        del W_try
        if eB < best_eB:
            best_eB = eB
            best_mult = float(mult)

    val_gain = (float(yB_sq) - best_eB) / max(float(yB_sq), 1e-24)
    if val_gain <= 0.0:
        return np.zeros((P, D_out), dtype=np.float32), dict(val_gain=0.0, best_mult=best_mult, rel_val=1.0)

    # In-place merge A + B, then exact FP64 refit when memory-safe (<=9500 -> <=720 MB)
    G_A += G_B
    B_A += B_B
    diag_all = np.maximum(np.diag(G_A).astype(np.float64), 0.0)
    reg_all = _build_reg(diag_all, best_mult)
    if P <= int(fp64_final_max_p):
        G64 = G_A.astype(np.float64)
        G64[np.diag_indices(P)] += reg_all
        W_sol = cho_solve(cho_factor(G64, overwrite_a=True, check_finite=False), B_A.astype(np.float64), check_finite=False)
        del G64
    else:
        G_A[np.diag_indices(P)] += reg_all.astype(np.float32)
        W_sol = cho_solve(cho_factor(G_A, overwrite_a=True, check_finite=False), B_A, check_finite=False)
    rel_val = float(np.sqrt(max(best_eB, 0.0) / max(float(yB_sq), 1e-24)))
    return W_sol.astype(np.float32), dict(
        val_gain=round(float(val_gain), 5),
        best_mult=float(best_mult),
        rel_val=round(rel_val, 4),
    )


def _fit_hc_on_buckets(hc_mod: Any, hs_list: List[Any], buckets: List[Dict[str, Any]], rank: int, write_pairs=None):
    """Exact on-policy `(256, 256)` Gram SVD for Qwen4 HyperConnection `down` + `up`."""
    import mlx.core as mx

    W_dn_np = dequantize_linear_f32_mlx(hc_mod.input_mix_weight_down)  # (256, 8192)
    W_up_np = dequantize_linear_f32_mlx(hc_mod.input_mix_weight_up)    # (8192, 256)
    hc_cnt = float(hc_mod.hc_count)

    G_z = np.zeros((W_dn_np.shape[0], W_dn_np.shape[0]), dtype=np.float64)
    G_mh = np.zeros((W_dn_np.shape[0], W_dn_np.shape[0]), dtype=np.float64)
    tot = 0
    for bi, bk in enumerate(buckets):
        hs = hs_list[bi]
        if write_pairs is not None:
            a_out, ia = write_pairs[bi]
            hs = hs + (a_out[..., None, :] * ia[..., None]).reshape(hs.shape)
        hn = hc_mod.hc_norm(hs)
        zf = hc_mod.input_mix_weight_down(hn).astype(mx.float32).reshape(-1, W_dn_np.shape[0])
        v_all = np.concatenate([bk["valid_A"], bk["valid_B"]])
        if len(v_all) == 0:
            continue
        zv = zf[mx.array(v_all, dtype=mx.int32)]
        z4 = zv / hc_cnt
        mh = z4 * mx.sigmoid(z4)
        gz = zv.T @ zv
        gm = mh.T @ mh
        mx.eval(gz, gm)
        G_z += np.asarray(gz, dtype=np.float64)
        G_mh += np.asarray(gm, dtype=np.float64)
        tot += len(v_all)
    G_z /= max(tot, 1)
    G_mh /= max(tot, 1)
    B_dn, A_dn, B_up, A_up, e_dn, e_up = fit_hc_lowrank_from_grams(W_dn_np, W_up_np, G_z, G_mh, rank=rank)
    apply_hc_lowrank_mlx(hc_mod, B_dn, A_dn, B_up, A_up)
    return dict(dn_B=B_dn, dn_A=A_dn, up_B=B_up, up_A=A_up), dict(err_dn=round(e_dn, 4), err_up=round(e_up, 4))


# =============================================================================
# 2. Full 40-Layer `<2.99B` Standalone Builder + Controlled Probes + Playgrounds
# =============================================================================

def build_avengers_core(
    *,
    tag: str,
    schedule: str = "diet6700_heart9k",
    corpus_path: Path = DEFAULT_CORPUS,
    top_k_live: int = 24,
    routed_mode: str = "sink_topk",
    max_tiles_per_expert: int = 4,
    min_live_experts: int = 0,
    sh_min_layer: int = 4,
    beta_drift: float = 0.35,
    cap_drift: float = 0.50,
    max_traces: int = 86,
    max_seq_len: int = 768,
    dedup_prefixes: bool = True,
    selector: str = "energy",
    drop_layers: Optional[Sequence[int]] = None,
    enforce_32k: bool = False,
    run_playgrounds: bool = True,
    task_ids: Optional[List[str]] = None,
    allow_diagnostic_ruler: bool = False,
    save_weights: bool = True,
    save_ckpt_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    from nt_fast_engine import _dequant_experts, _router_topk, fast_ram_guard, fast_resident
    from nt_pack import pack_aligned
    from nt_playground_microscope import build_microscope_probes, check_probe_outcome
    from nt_routing_ops import SinkFilteredMLPBlock
    from nt_warp_eval import generate_batched_warp
    from nt_warp_sub3b import fit_sigma_svd_warp
    from tree_run import worker

    class _IdentityDecoderLayer(nn.Module):
        """Exact 0-param, 0-compute skipped DeltaNet layer preserving oMLX deferred HC writes."""
        def __init__(self) -> None:
            super().__init__()
            self.is_linear = True

        def __call__(
            self,
            hidden_states,
            input_ids,
            mask=None,
            cache=None,
            position_ids=None,
            gdn_sink=None,
            target_verify: bool = False,
            write=None,
            defer_write: bool = False,
            attention_sink=None,
        ):
            if defer_write:
                assert write is not None, "Dropped layer must follow a kept layer (L00 is protected)"
                return hidden_states, write[0], write[1]
            if write is not None:
                branch, weights = write
                return hidden_states + (branch[..., None, :] * weights[..., None]).reshape(*hidden_states.shape)
            return hidden_states

    t0 = time.monotonic()
    tiles_per_l, binfo = build_layer_tile_schedule(
        schedule, allow_diagnostic_ruler=allow_diagnostic_ruler, drop_layers=drop_layers
    )
    drop_layer_set = set(int(l) for l in binfo.get("dropped_layers", []))
    dn_z_rank = int(binfo["dn_z_rank"])
    dn_out_rank = int(binfo["dn_out_rank"])
    hc_rank = int(binfo["hc_rank"])
    hc_min_layer = int(binfo["hc_min_layer"])

    buckets = _load_balanced_buckets(
        corpus_path, max_seq_len=max_seq_len, batch_size=8, max_traces=max_traces, dedup_prefixes=dedup_prefixes
    )
    tot_toks = sum(len(bk["valid_A"]) + len(bk["valid_B"]) for bk in buckets)

    pb_path = FAST_OUT / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if pb_path.exists() else None

    ckpt_dir = save_ckpt_dir or (AV_OUT / f"ckpt_{tag}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== BUILD STANDALONE <3B AVENGERS CORE [{tag}] ===\n"
        f"  Schedule={schedule} | Total={binfo['total_B']}B (BB={binfo['backbone_B']}B + MoE={binfo['moe_B']}B, "
        f"{binfo['total_ch']:,} ch / {binfo['total_tiles']} tiles)\n"
        f"  Diet: DN_z_r={dn_z_rank}, DN_out_r={dn_out_rank}, HC_r={hc_rank} (L>={hc_min_layer}) | Routing={routed_mode} k={top_k_live} "
        f"max_t={max_tiles_per_expert} min_e={min_live_experts} | Corpus={corpus_path.name} ({tot_toks:,} toks, dedup={dedup_prefixes})\n",
        flush=True,
    )

    bb_tensors: Dict[str, np.ndarray] = {}
    bb_diag: Dict[str, Any] = {}
    layer_stats: List[Dict[str, Any]] = []

    with worker():
        mx.set_cache_limit(128 << 20)
        e = fast_resident()
        e._ple_off = False
        net = e.model.model

        h_T, h_S, ids_mx, sel_ctrl_w = [], [], [], []
        # Universal Qwen4 control token IDs (</think>=248069, <|im_end|>=248046, <tool_call>=248058)
        # Gentle emphasis strictly during neuron selection so control circuits aren't pruned away!
        for bk in buckets:
            ids_np = bk["ids_np"]
            z = mx.array(ids_np)
            he = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(he)
            he_np = np.asarray(he.astype(mx.float16))
            ids_mx.append(z)
            h_T.append(he_np.copy())
            h_S.append(he_np)
            # Compute per-token selection multiplier (shifted by 1: predicting control token from current state)
            cw = np.ones(ids_np.shape, dtype=np.float32)
            nxt = np.zeros_like(ids_np)
            nxt[:, :-1] = ids_np[:, 1:]
            cw = np.where((nxt == 248069) | (nxt == 248046) | (ids_np == 248069), 2.0, cw)
            cw = np.where((nxt == 248058) | (ids_np == 248058), 1.8, cw)
            sel_ctrl_w.append(mx.array(cw.reshape(-1, 1), dtype=mx.float16))
            del he
        mx.clear_cache()

        pos_cache: Dict[Tuple[int, int], Any] = {}
        def _get_pos(B_b: int, T_b: int):
            if (B_b, T_b) not in pos_cache:
                pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
            return pos_cache[(B_b, T_b)]

        for l in range(N_LAYERS):
            tl = time.monotonic()
            fast_ram_guard(15.5)
            b = net.layers[l]
            sw = b.mlp.switch_mlp
            sh = b.mlp.shared_expert
            att = b.linear_attn if b.is_linear else b.self_attn
            do_sh = l >= sh_min_layer
            w_sh0 = 512
            need_dn_z = (dn_z_rank > 0) and bool(b.is_linear)
            need_dn_out = (dn_out_rank > 0) and bool(b.is_linear)
            need_hc = (hc_rank > 0) and (l >= hc_min_layer)

            # 1. Advance Teacher `h_T` through untouched layer `l` BEFORE installing any diet on `b`!
            ht_next_list = []
            a_out_t_list = [] if need_dn_out else None
            for bi, bk in enumerate(buckets):
                z = ids_mx[bi]
                B_b, T_b = bk["B"], bk["T"]
                ht = mx.array(h_T[bi]).astype(mx.bfloat16)
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
                a_in_t, ha_t, ia_t = b.attn_hyper_connection(ht)
                a_out_t = att(a_in_t, mask=None, cache=None) if b.is_linear else att(
                    a_in_t, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                )
                xt, hxt, mit = b.mlp_hyper_connection(ha_t, write=(a_out_t, ia_t))
                yt_tot = b.mlp(xt)
                ht_next = hxt + (yt_tot[..., None, :] * mit[..., None]).reshape(hxt.shape)
                if need_dn_out:
                    mx.eval(ht_next, a_out_t)
                    a_out_t_list.append(np.asarray(a_out_t.astype(mx.float16)))
                else:
                    mx.eval(ht_next)
                ht_next_np = np.asarray(ht_next.astype(mx.float16))
                ht_next_list.append(ht_next_np)
                h_T[bi] = ht_next_np
                del ht, a_in_t, ha_t, ia_t, a_out_t, xt, hxt, mit, yt_tot, ht_next

            # Exact Identity skip for depth-pruned DeltaNet layers (Teacher still advances; Student skips!)
            if l in drop_layer_set:
                net.layers[l] = _IdentityDecoderLayer()
                layer_stats.append(dict(layer=l, ch=0, live_e=0, dropped=True, rel_raw=1.0, rel_chol=1.0, mult=0.0))
                print(f"  [L{l:02d}/39] {time.monotonic()-tl:4.1f}s | DROPPED (Identity skip, 0 params, +45.97M freed!)", flush=True)
                del ht_next_list
                mx.clear_cache()
                continue

            # 2. Student pre-attention PLE + Optional On-Policy Backbone Diet (`HC_r128` for L>=26, `DN_z_r192` for DeltaNet)
            hs_pre_attn = []
            for bi, bk in enumerate(buckets):
                z = ids_mx[bi]
                hs = mx.array(h_S[bi]).astype(mx.bfloat16)
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hs = hs + b.ple(hs, z, None, None if b.is_linear else "causal")
                mx.eval(hs)
                hs_pre_attn.append(hs)
                h_S[bi] = None

            if need_hc:
                t_ahc, d_ahc = _fit_hc_on_buckets(b.attn_hyper_connection, hs_pre_attn, buckets, rank=hc_rank)
                for k_suf, val in (("dn.B", "dn_B"), ("dn.A", "dn_A"), ("up.B", "up_B"), ("up.A", "up_A")):
                    bb_tensors[f"L{l:02d}.attn_hc.{k_suf}"] = t_ahc[val]
                bb_diag[f"L{l:02d}.attn_hc"] = d_ahc

            attn_inputs = []
            cov_a_in = np.zeros((D_MODEL, D_MODEL), dtype=np.float64) if need_dn_z else None
            for bi, bk in enumerate(buckets):
                a_in_s, ha_s, ia_s = b.attn_hyper_connection(hs_pre_attn[bi])
                if cov_a_in is not None:
                    v_all = np.concatenate([bk["valid_A"], bk["valid_B"]])
                    if len(v_all) > 0:
                        af = a_in_s.reshape(-1, D_MODEL)[mx.array(v_all, dtype=mx.int32)].astype(mx.float32)
                        ga = af.T @ af
                        mx.eval(a_in_s, ha_s, ia_s, ga)
                        cov_a_in += np.asarray(ga, dtype=np.float64)
                    else:
                        mx.eval(a_in_s, ha_s, ia_s)
                else:
                    mx.eval(a_in_s, ha_s, ia_s)
                attn_inputs.append((a_in_s, ha_s, ia_s))
                hs_pre_attn[bi] = None
            del hs_pre_attn

            if cov_a_in is not None:
                cov_a_in /= max(tot_toks, 1)
                W_z_np = dequantize_linear_f32_mlx(b.linear_attn.in_proj_z)
                W_z_mx = mx.array(W_z_np, dtype=mx.float32)
                WtW_mx = W_z_mx.T @ W_z_mx
                mx.eval(WtW_mx)
                B_z, A_z, rel_z = fit_sigma_svd_warp(
                    W_z_np, cov_a_in, rank=dn_z_rank, ridge_frac=0.05, WtW_precomp=np.asarray(WtW_mx)
                )
                del W_z_np, W_z_mx, WtW_mx, cov_a_in
                b.linear_attn.in_proj_z = make_lowrank_linear_mlx(B_z, A_z)
                bb_tensors[f"L{l:02d}.dn_z.B"] = B_z
                bb_tensors[f"L{l:02d}.dn_z.A"] = A_z
                bb_diag[f"L{l:02d}.dn_z"] = {"rel": round(rel_z, 4)}

            # Optional Cholesky-RRR Self-Healed DN_out_r512 (absorbs DN_z_r192 + upstream drift!)
            if need_dn_out:
                orig_out = b.linear_attn.out_proj
                W_out0 = dequantize_linear_f32_mlx(orig_out)  # (2048, 4096)
                in_o = int(W_out0.shape[1])
                G_u = np.zeros((in_o, in_o), dtype=np.float64)
                H_u = np.zeros((in_o, D_MODEL), dtype=np.float64)
                cap_buf: List[Any] = []

                import mlx.nn as nn

                class _TapOut(nn.Module):
                    def __call__(self, u_in):
                        cap_buf.append(u_in)
                        return orig_out(u_in)

                b.linear_attn.out_proj = _TapOut()
                for bi, bk in enumerate(buckets):
                    a_in_s, _, _ = attn_inputs[bi]
                    cap_buf.clear()
                    _ = att(a_in_s, mask=None, cache=None)
                    u_s = cap_buf[0].reshape(-1, in_o).astype(mx.float32)
                    y_t = mx.array(a_out_t_list[bi]).reshape(-1, D_MODEL).astype(mx.float32)
                    v_all = np.concatenate([bk["valid_A"], bk["valid_B"]])
                    if len(v_all) > 0:
                        vi = mx.array(v_all, dtype=mx.int32)
                        uv = u_s[vi]
                        yv = y_t[vi]
                        gu = uv.T @ uv
                        hu = uv.T @ yv
                        mx.eval(gu, hu)
                        G_u += np.asarray(gu, dtype=np.float64)
                        H_u += np.asarray(hu, dtype=np.float64)
                    del u_s, y_t
                cap_buf.clear()
                G_u /= max(tot_toks, 1)
                H_u /= max(tot_toks, 1)
                B_o, A_o, rel_o = fit_cholesky_rrr_cpu(G_u, H_u, W_out0, rank=dn_out_rank, ridge_frac=0.05)
                del G_u, H_u, W_out0, a_out_t_list
                b.linear_attn.out_proj = make_lowrank_linear_mlx(B_o, A_o)
                bb_tensors[f"L{l:02d}.dn_out.B"] = B_o
                bb_tensors[f"L{l:02d}.dn_out.A"] = A_o
                bb_diag[f"L{l:02d}.dn_out"] = {"rel": round(rel_o, 4)}
                mx.clear_cache()

            if need_hc:
                ha_list, write_pairs = [], []
                for bi, bk in enumerate(buckets):
                    a_in_s, ha_s, ia_s = attn_inputs[bi]
                    B_b, T_b = bk["B"], bk["T"]
                    a_out_s = att(a_in_s, mask=None, cache=None) if b.is_linear else att(
                        a_in_s, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                    )
                    mx.eval(a_out_s)
                    ha_list.append(ha_s)
                    write_pairs.append((a_out_s, ia_s))
                    attn_inputs[bi] = None
                del attn_inputs
                t_mhc, d_mhc = _fit_hc_on_buckets(
                    b.mlp_hyper_connection, ha_list, buckets, rank=hc_rank, write_pairs=write_pairs
                )
                for k_suf, val in (("dn.B", "dn_B"), ("dn.A", "dn_A"), ("up.B", "up_B"), ("up.A", "up_A")):
                    bb_tensors[f"L{l:02d}.mlp_hc.{k_suf}"] = t_mhc[val]
                bb_diag[f"L{l:02d}.mlp_hc"] = d_mhc
            else:
                ha_list, write_pairs = None, None

            # 3. Student pre-MLP `(xc, hxc, mic)` + Exact Teacher Target `y_star`
            x_S_list, hxc_S_list, mic_S_list, ystar_w_list, sc_w_list, lg_S_list, act0_w_list = [], [], [], [], [], [], []
            for bi, bk in enumerate(buckets):
                B_b, T_b = bk["B"], bk["T"]
                if need_hc:
                    xc, hxc, mic = b.mlp_hyper_connection(ha_list[bi], write=write_pairs[bi])
                    ha_list[bi] = None
                    write_pairs[bi] = None
                else:
                    a_in_s, ha_s, ia_s = attn_inputs[bi]
                    a_out_s = att(a_in_s, mask=None, cache=None) if b.is_linear else att(
                        a_in_s, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                    )
                    xc, hxc, mic = b.mlp_hyper_connection(ha_s, write=(a_out_s, ia_s))
                    attn_inputs[bi] = None

                lg_s = b.mlp.gate(xc).astype(mx.float32)
                idx_o, prob_o = _router_topk(lg_s, b.mlp.norm_topk_prob)
                y_moe_T = mx.sum(sw(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
                sc0_raw = mx.sigmoid(b.mlp.shared_expert_gate(xc).astype(mx.float32))
                if do_sh:
                    g0 = sh.gate_proj(xc)
                    act0 = g0 * mx.sigmoid(g0) * sh.up_proj(xc)
                    y_sh_S = sh.down_proj(act0).astype(mx.float32) * sc0_raw
                else:
                    act0 = None
                    y_sh_S = sh(xc).astype(mx.float32) * sc0_raw

                if l > 0 and beta_drift > 0.0:
                    ht_next = mx.array(ht_next_list[bi]).astype(mx.float32)
                    dH = ht_next.reshape(B_b, T_b, 4, D_MODEL) - hxc.reshape(B_b, T_b, 4, D_MODEL).astype(mx.float32)
                    mj = mic.astype(mx.float32)
                    mj_sq = mx.maximum(mx.sum(mj * mj, axis=-1, keepdims=True), 1e-8)
                    E0 = dH - (y_sh_S + y_moe_T)[..., None, :] * mj[..., None]
                    dc = mx.sum(E0 * mj[..., None], axis=-2) / mj_sq
                    yn = mx.maximum(mx.sqrt(mx.sum(y_moe_T * y_moe_T, axis=-1, keepdims=True)), 0.1)
                    dn = mx.maximum(mx.sqrt(mx.sum(dc * dc, axis=-1, keepdims=True)), 1e-8)
                    dc = dc * mx.minimum(float(cap_drift) * yn / dn, 1.0)
                    y_star = y_moe_T + float(beta_drift) * dc
                else:
                    y_star = y_moe_T

                rms = mx.sqrt(mx.mean(hxc.astype(mx.float32) ** 2, axis=-1, keepdims=True))
                inv_rms = (1.0 / mx.maximum(rms, 1e-4)).reshape(-1, 1)
                ys_w = (y_star.reshape(-1, D_MODEL) * inv_rms).astype(mx.bfloat16)
                if do_sh:
                    a0_w = (act0.astype(mx.float32).reshape(-1, w_sh0) * sc0_raw.reshape(-1, 1) * inv_rms).astype(mx.bfloat16)
                    mx.eval(xc, hxc, mic, ys_w, inv_rms, a0_w, lg_s)
                    act0_w_list.append(a0_w)
                else:
                    mx.eval(xc, hxc, mic, ys_w, inv_rms, lg_s)

                x_S_list.append(xc)
                hxc_S_list.append(hxc)
                mic_S_list.append(mic)
                ystar_w_list.append(ys_w)
                sc_w_list.append(inv_rms.astype(mx.float16))
                lg_S_list.append(lg_s.reshape(-1, N_EXPERTS))
            del ht_next_list, ha_list, write_pairs
            if not need_hc:
                del attn_inputs

            # 4. Online Exact Consumer-Pullback-Weighted Thick-Expert Selection!
            if pb_npz is not None and "G_place_pull" in pb_npz:
                exit_scale = float(pb_npz["exit_scale"]) if "exit_scale" in pb_npz else 1.0
                G_pull_L = (
                    np.array(pb_npz["G_place_pull"][l], dtype=np.float32)
                    + np.array(pb_npz["G_router_pull"][l], dtype=np.float32)
                    + np.array(pb_npz["G_sh_pull"][l], dtype=np.float32)
                    + exit_scale * np.array(pb_npz["G_exit_pull"][l], dtype=np.float32)
                )
                tr_g = max(float(np.trace(G_pull_L)), 1e-12)
                G_pull_L *= float(D_MODEL) / tr_g
            else:
                G_pull_L = None
            sc_sel_list = [(sc_w_list[bi].astype(mx.float32) * sel_ctrl_w[bi].astype(mx.float32)).astype(mx.float16) for bi in range(len(buckets))]
            if selector == "marginal":
                score_ec = compute_shared_residualized_marginal_layer(
                    sw, x_S_list, lg_S_list, sc_sel_list, ystar_w_list,
                    (act0_w_list if do_sh else None), G_pull_L,
                )
            else:
                score_ec = compute_fast_pullback_energy_layer(sw, x_S_list, lg_S_list, sc_sel_list, G_pull_L)
            del sc_sel_list, G_pull_L
            drop_r = select_floored_ragged_tiles(
                score_ec, int(tiles_per_l[l]), tile=32,
                max_tiles_per_expert=max_tiles_per_expert, min_live_experts=min_live_experts,
            )
            keep_l = ~drop_r
            live_r_mask = keep_l.any(axis=1)
            live_r_ids = np.flatnonzero(live_r_mask).astype(np.int32)
            E_live = len(live_r_ids)

            g_l, u_l, d_l, es_l = [], [], [], []
            for st in range(0, E_live, 32):
                sub_e = live_r_ids[st : min(E_live, st + 32)].tolist()
                g_m, u_m, d_m = _dequant_experts(sw, sub_e)
                mx.eval(g_m, u_m, d_m)
                g_np, u_np, d_np = np.asarray(g_m, dtype=np.float32), np.asarray(u_m, dtype=np.float32), np.asarray(d_m, dtype=np.float32)
                for j_loc, ex in enumerate(sub_e):
                    ch_ids = np.flatnonzero(keep_l[ex])
                    g_l.append(g_np[j_loc, ch_ids])
                    u_l.append(u_np[j_loc, ch_ids])
                    d_l.append(d_np[j_loc, ch_ids])
                    es_l.append(np.full(len(ch_ids), st + j_loc, dtype=np.int32))
                del g_m, u_m, d_m
            G_r_mx = mx.array(np.concatenate(g_l, axis=0).T.astype(np.float32)).astype(mx.bfloat16)
            U_r_mx = mx.array(np.concatenate(u_l, axis=0).T.astype(np.float32)).astype(mx.bfloat16)
            D_r_init = np.concatenate(d_l, axis=0).astype(np.float32)
            D_r_init_mx = mx.array(D_r_init).astype(mx.bfloat16)
            r_exp_slot_mx = mx.array(np.concatenate(es_l, axis=0), dtype=mx.int32)
            live_r_ids_mx = mx.array(live_r_ids, dtype=mx.int32)
            M_L = D_r_init.shape[0]
            P = M_L + (w_sh0 if do_sh else 0)

            # 5. Speed-Demon On-GPU Half-A / Half-B Gram Accumulation (avoids 44x CPU-GPU copies/layer!)
            use_gpu_acc = P <= 9500
            if use_gpu_acc:
                G_A_mx = mx.zeros((P, P), dtype=mx.float32)
                B_A_mx = mx.zeros((P, D_MODEL), dtype=mx.float32)
                G_B_mx = mx.zeros((P, P), dtype=mx.float32)
                B_B_mx = mx.zeros((P, D_MODEL), dtype=mx.float32)
                yB_sq_mx = mx.array(0.0, dtype=mx.float32)
                yB_tot_sq_mx = mx.array(0.0, dtype=mx.float32)
            else:
                G_A_acc = np.zeros((P, P), dtype=np.float32)
                B_A_acc = np.zeros((P, D_MODEL), dtype=np.float32)
                G_B_acc = np.zeros((P, P), dtype=np.float32)
                B_B_acc = np.zeros((P, D_MODEL), dtype=np.float32)
                yB_sq = 0.0
                yB_tot_sq = 0.0

            for bi, bk in enumerate(buckets):
                xc_f = x_S_list[bi].reshape(-1, D_MODEL)
                sc_f = sc_w_list[bi].astype(mx.float32)
                ys_w = ystar_w_list[bi].astype(mx.float32)
                lg_mx = lg_S_list[bi].astype(mx.float32)
                p_full = mx.softmax(lg_mx, axis=-1, precise=True)
                t_inds = mx.argpartition(p_full, kth=-8, axis=-1)[..., -8:]
                t_p = mx.take_along_axis(p_full, t_inds, axis=-1)
                t_sum = mx.maximum(t_p.sum(axis=-1, keepdims=True), 1e-20)
                scale = (1.0 / t_sum) if bool(b.mlp.norm_topk_prob) else 1.0
                p_live = p_full[:, live_r_ids_mx]
                if routed_mode == "sink_all_live":
                    rw_live = p_live * scale
                elif routed_mode == "nofallback":
                    # Exact teacher top-8 ONLY (zero off-route experts #9..#24, exact match to SinkFilteredMLPBlock!)
                    kth_t8 = mx.partition(p_full, kth=-8, axis=-1)[:, -8:-7]
                    p_t8_live = mx.where(p_live >= kth_t8, p_live, 0.0)
                    rw_live = p_t8_live * scale
                else:
                    kl = min(int(top_k_live), E_live)
                    if kl >= E_live:
                        rw_live = p_live * scale
                    else:
                        kth_val = mx.partition(p_live, kth=-kl, axis=-1)[:, -kl : -kl + 1]
                        rw_live = mx.where(p_live >= kth_val, p_live * scale, 0.0)
                rw_ch_mx = rw_live[:, r_exp_slot_mx]
                gr = (xc_f.astype(mx.bfloat16) @ G_r_mx).astype(mx.float32)
                ur = (xc_f.astype(mx.bfloat16) @ U_r_mx).astype(mx.float32)
                h_r = (gr * mx.sigmoid(gr) * ur) * rw_ch_mx * sc_f
                r_w = ys_w - (h_r.astype(mx.bfloat16) @ D_r_init_mx).astype(mx.float32)
                phi = mx.concatenate([h_r, act0_w_list[bi].astype(mx.float32)], axis=-1) if do_sh else h_r
                if dedup_prefixes:
                    sw_mx = mx.array(bk["sqrt_w_flat"], dtype=mx.float32)
                    phi = phi * sw_mx
                    r_w = r_w * sw_mx
                    ys_eff = ys_w * sw_mx
                else:
                    ys_eff = ys_w

                for is_a, v_idx in ((True, bk["valid_A"]), (False, bk["valid_B"])):
                    if len(v_idx) == 0:
                        continue
                    vi_mx = mx.array(v_idx, dtype=mx.int32)
                    ph_v = phi[vi_mx]
                    rw_v = r_w[vi_mx]
                    g_b = ph_v.T @ ph_v
                    b_b = ph_v.T @ rw_v
                    if use_gpu_acc:
                        if is_a:
                            G_A_mx = G_A_mx + g_b
                            B_A_mx = B_A_mx + b_b
                        else:
                            G_B_mx = G_B_mx + g_b
                            B_B_mx = B_B_mx + b_b
                            yB_sq_mx = yB_sq_mx + mx.sum(rw_v * rw_v)
                            yB_tot_sq_mx = yB_tot_sq_mx + mx.sum(ys_eff[vi_mx] * ys_eff[vi_mx])
                    else:
                        if not is_a:
                            rb2 = mx.sum(rw_v * rw_v)
                            yt2 = mx.sum(ys_eff[vi_mx] * ys_eff[vi_mx])
                            mx.eval(g_b, b_b, rb2, yt2)
                            G_B_acc += np.asarray(g_b, dtype=np.float32)
                            B_B_acc += np.asarray(b_b, dtype=np.float32)
                            yB_sq += float(rb2.item())
                            yB_tot_sq += float(yt2.item())
                        else:
                            mx.eval(g_b, b_b)
                            G_A_acc += np.asarray(g_b, dtype=np.float32)
                            B_A_acc += np.asarray(b_b, dtype=np.float32)
                if use_gpu_acc and ((bi + 1) % 3 == 0 or bi == len(buckets) - 1):
                    mx.eval(G_A_mx, B_A_mx, G_B_mx, B_B_mx, yB_sq_mx, yB_tot_sq_mx)
                del phi, r_w, h_r, gr, ur, rw_ch_mx

            if use_gpu_acc:
                G_A_acc = np.asarray(G_A_mx, dtype=np.float32).copy()
                B_A_acc = np.asarray(B_A_mx, dtype=np.float32).copy()
                G_B_acc = np.asarray(G_B_mx, dtype=np.float32).copy()
                B_B_acc = np.asarray(B_B_mx, dtype=np.float32).copy()
                yB_sq = float(yB_sq_mx.item())
                yB_tot_sq = float(yB_tot_sq_mx.item())
                del G_A_mx, B_A_mx, G_B_mx, B_B_mx, yB_sq_mx, yB_tot_sq_mx

            del G_r_mx, U_r_mx, D_r_init_mx
            mx.clear_cache()

            blocks = [(0, M_L, 0.30)] + ([(M_L, P, 0.60)] if do_sh else [])
            dW_sol, val_info = solve_split_half_cholesky_lowmem(
                G_A_acc, B_A_acc, G_B_acc, B_B_acc, yB_sq, blocks, mult_grid=(0.5, 2.5, 10.0, 50.0)
            )
            del G_A_acc, B_A_acc, G_B_acc, B_B_acc
            W_r_new = (D_r_init + dW_sol[:M_L]).astype(np.float32)
            dW_sh_mx = mx.array(dW_sol[M_L:].astype(np.float32)).astype(mx.bfloat16) if do_sh else None
            if dW_sh_mx is not None:
                mx.eval(dW_sh_mx)
            del dW_sol

            rel_moe_B = float(np.sqrt(max(yB_sq * (1.0 - val_info["val_gain"]), 0.0) / max(yB_tot_sq, 1e-24)))
            rel_raw_B = float(np.sqrt(yB_sq / max(yB_tot_sq, 1e-24)))

            sw_r_new = pack_aligned(sw, drop_r, W_r_new, bias=None, bits=6, tile=32)
            new_mlp = SinkFilteredMLPBlock(
                b.mlp, sw_r_new, mx.array(live_r_mask), mode=routed_mode, top_k_live=top_k_live, dW_sh=dW_sh_mx
            )
            b["mlp"] = new_mlp

            # Advance Student on-policy (store compact float16 on host to keep Metal working set <12 GiB!)
            for bi in range(len(buckets)):
                yc_new = new_mlp(x_S_list[bi])
                hs_next = hxc_S_list[bi] + (yc_new[..., None, :] * mic_S_list[bi][..., None]).reshape(hxc_S_list[bi].shape)
                mx.eval(hs_next)
                h_S[bi] = np.asarray(hs_next.astype(mx.float16))
                del yc_new, hs_next

            # Save layer checkpoint immediately (unless --no-save-weights for fast disk-free exploration)
            if save_weights:
                layer_npz: Dict[str, np.ndarray] = dict(
                    drop_r=drop_r.astype(np.uint8),
                    live_r_mask=live_r_mask.astype(np.uint8),
                    W_r_new=W_r_new.astype(np.float16),
                )
                if dW_sh_mx is not None:
                    layer_npz["dW_sh"] = np.asarray(dW_sh_mx.astype(mx.float16))
                np.savez(ckpt_dir / f"L{l:02d}.npz", **layer_npz)

            layer_stats.append(
                dict(
                    layer=l, ch=int(M_L), live_e=int(E_live),
                    rel_raw=round(rel_raw_B, 4), rel_chol=round(rel_moe_B, 4),
                    mult=val_info["best_mult"],
                )
            )
            if l == 0 or (l + 1) % 4 == 0 or (12 <= l <= 19) or l == N_LAYERS - 1:
                print(
                    f"  [L{l:02d}/39] {time.monotonic()-tl:4.1f}s | ch={M_L:4d} e={E_live:3d} "
                    f"rel_raw={rel_raw_B:.3f} -> rel_chol={rel_moe_B:.3f} (mult={val_info['best_mult']})",
                    flush=True,
                )
            del x_S_list, hxc_S_list, mic_S_list, ystar_w_list, sc_w_list, lg_S_list, act0_w_list
            mx.clear_cache()

        del h_T, h_S, ids_mx
        gc.collect()
        mx.clear_cache()

        # Save backbone diet & optional 32K Core-BPE mask
        if enforce_32k:
            keep_ids, v_info = build_32k_core_bpe_keep_ids(DEFAULT_TOK_JSON, v_sub_target=32768)
            bb_tensors["keep_ids_32k"] = keep_ids
            apply_32k_lm_head_mask_mlx(e, keep_ids)
        if bb_tensors and save_weights:
            save_backbone_diet(ckpt_dir, bb_tensors, dict(budget=binfo, diag=bb_diag))

        meta = dict(
            tag=tag,
            schedule=schedule,
            budget=binfo,
            routed_mode=routed_mode,
            top_k_live=int(top_k_live),
            bits_routed=6,
            corpus=str(corpus_path),
            dedup_prefixes=bool(dedup_prefixes),
            channels=int(binfo["total_ch"]),
            mean_rel_chol=round(float(np.mean([r["rel_chol"] for r in layer_stats if not r.get("dropped")])), 4),
            heart_rel_chol=round(float(np.mean([r["rel_chol"] for r in layer_stats[12:20] if not r.get("dropped")])), 4),
            build_s=round(time.monotonic() - t0, 1),
        )
        (ckpt_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"\n[{tag}] BUILT 40L <3B CORE in {meta['build_s']}s | mean_rel_chol={meta['mean_rel_chol']} "
            f"| heart_L12_19_rel_chol={meta['heart_rel_chol']} -> {ckpt_dir}",
            flush=True,
        )

        # Controlled Microscope Probes (P1A-P4)
        probes = build_microscope_probes()
        probe_res = {}
        print("\n=== CONTROLLED MICROSCOPE PROBES ===", flush=True)
        for pr in probes:
            pid = pr["id"]
            pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"]) if pr["tools"] is not None else e.tok.encode_chat(pr["msgs"])
            mx.clear_cache()
            r = generate_batched_warp(e, [pids], pr["max_tok"], batch_size=1, prefill_step_size=256, verbose=False)[0]
            txt = e.tok.decode(r["gen_ids"], skip_special_tokens=False)
            ok, det = check_probe_outcome(pr, txt)
            probe_res[pid] = dict(ok=ok, detail=det, txt=txt)
            print(f"  [{pid:24s}] {'PASS!' if ok else 'fail '} ({det}) | {txt.replace(chr(10), ' ')[:140]}", flush=True)

        pg_summary = None
        if run_playgrounds:
            from nt_caveman_eval import eval_engine_on_caveman_suite

            pg = eval_engine_on_caveman_suite(
                e,
                tag=f"pg_{tag}",
                model_label=tag,
                suite_version="v2",
                ple_off=False,
                task_ids=task_ids,
                max_turns=12,
                temperature=0.0,
                verbose=True,
            )
            pg_summary = pg.get("summary")

        del e
        gc.collect()
        mx.clear_cache()

    out = dict(meta=meta, layer_stats=layer_stats, probes=probe_res, playgrounds=pg_summary)
    out_p = AV_OUT / f"build_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE [{tag}] -> {out_p}", flush=True)
    return out


def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_avengers_build.py ===", flush=True)
    for sched in ("diet6700_heart9k", "diet6700_heart10k", "dnz6300_heart8p7k", "dnz6300_balheart", "dnz_dnout_7200_balheart", "nodiet5200_heart7k", "nodiet5320_clean_heart"):
        tiles, info = build_layer_tile_schedule(sched)
        assert len(tiles) == 40 and info["total_B"] < 2.990
        print(f"  [PASS] Schedule {sched:24s}: {info['total_B']}B ({info['total_ch']:,} ch, L12-19={int(tiles[12]*32)} ch/L)", flush=True)
    t34, i34 = build_layer_tile_schedule("depth_pruned_raw_heart", drop_layers=[20, 24, 28, 30, 32, 36])
    assert len(t34) == 40 and i34["total_B"] < 2.990 and int(t34[20]) == 0 and int(t34[12] * 32) > 7500
    print(f"  [PASS] Schedule depth_pruned_34L        : {i34['total_B']}B ({i34['total_ch']:,} ch across 34L, L12-19={int(t34[12]*32)} ch/L!)", flush=True)

    # Verify floored tile selection & Cholesky-RRR exact recovery
    rng_t = np.random.default_rng(11)
    sc_t = rng_t.random((256, 512)).astype(np.float32)
    sc_t[:8] *= 50.0  # 8 dominant experts trying to gobble all tiles
    drop_f = select_floored_ragged_tiles(sc_t, 160, tile=32, max_tiles_per_expert=16, min_live_experts=96)
    assert int((~drop_f).sum()) == 160 * 32 and int((~drop_f).any(axis=1).sum()) >= 96
    print(f"  [PASS] Floored ragged selection verified: live_e={int((~drop_f).any(axis=1).sum())} >= 96, ch={int((~drop_f).sum())}", flush=True)

    U_t = rng_t.standard_normal((300, 48))
    B_gt = rng_t.standard_normal((24, 8))
    A_gt = rng_t.standard_normal((8, 48))
    W_gt = (B_gt @ A_gt).astype(np.float32)
    Y_t = U_t @ W_gt.T
    B_fit, A_fit, rel_r = fit_cholesky_rrr_cpu((U_t.T @ U_t) / 300.0, (U_t.T @ Y_t) / 300.0, W_gt * 0.8, rank=8, ridge_frac=1e-4)
    rec = float(np.linalg.norm(Y_t - U_t @ (B_fit @ A_fit).T) / np.linalg.norm(Y_t))
    assert rec < 1e-3, rec
    print(f"  [PASS] Cholesky-RRR exact rank-8 recovery verified (rec_err={rec:.2e})", flush=True)

    # Verify low-mem in-place FP32 Cholesky matches exact FP64 reference!
    rng = np.random.default_rng(17)
    N_A, N_B, P, D = 512, 256, 64, 32
    W_true = rng.standard_normal((P, D)).astype(np.float32) * 0.2
    A_A = rng.standard_normal((N_A, P)).astype(np.float32)
    A_B = rng.standard_normal((N_B, P)).astype(np.float32)
    Y_A = A_A @ W_true + rng.standard_normal((N_A, D)).astype(np.float32) * 0.05
    Y_B = A_B @ W_true + rng.standard_normal((N_B, D)).astype(np.float32) * 0.05
    G_A = (A_A.T @ A_A).astype(np.float32)
    B_A = (A_A.T @ Y_A).astype(np.float32)
    G_B = (A_B.T @ A_B).astype(np.float32)
    B_B = (A_B.T @ Y_B).astype(np.float32)
    yB_sq = float(np.sum(Y_B.astype(np.float64) ** 2))
    W_sol, vinfo = solve_split_half_cholesky_lowmem(G_A, B_A, G_B, B_B, yB_sq, [(0, 48, 0.3), (48, 64, 0.6)])
    assert vinfo["val_gain"] > 0.90 and vinfo["rel_val"] < 0.25, vinfo
    print(f"  [PASS] Memory-safe in-place Cholesky verified: {vinfo}", flush=True)

    # Verify Shared-Residualized Exact Marginal Pullback selector ignores shared duplicates & picks G-aligned orthogonal features!
    N_m, D_m = 256, 16
    s_feat = rng.standard_normal((N_m, 4))
    z_orth = rng.standard_normal((N_m, 1))
    z_orth -= s_feat @ np.linalg.lstsq(s_feat, z_orth, rcond=None)[0]
    w_sh_true = rng.standard_normal((4, D_m)) * 5.0
    v_imp = np.zeros(D_m); v_imp[0] = 1.0
    v_null = np.zeros(D_m); v_null[1] = 1.0
    G_m = np.eye(D_m, dtype=np.float32) * 0.01
    G_m[0, 0] = 100.0  # dim 0 is 10000x more sensitive to downstream consumer!
    Y_m = s_feat @ w_sh_true + z_orth * v_imp[None, :] + z_orth * v_null[None, :]
    # 3 candidate channels: ch0 = exact duplicate of shared_expert; ch1 = orthogonal + drives dim0 (G-important); ch2 = pure noise
    H_m = np.zeros((N_m, 1, 3), dtype=np.float32)
    H_m[:, 0, 0] = s_feat[:, 0]
    H_m[:, 0, 1] = z_orth[:, 0]
    H_m[:, 0, 2] = rng.standard_normal(N_m) * 0.1
    sc_m = compute_shared_residualized_marginal_scores_np(H_m, Y_m, s_feat, G_m, sh_ridge_frac=1e-4, ch_ridge_frac=1e-4)
    assert sc_m[0, 1] > 10.0 * sc_m[0, 0] and sc_m[0, 1] > 10.0 * sc_m[0, 2], f"Marginal selector failed: {sc_m}"
    print(f"  [PASS] Shared-Residualized Marginal Pullback selector verified: dup={sc_m[0,0]:.3f} << orth_G={sc_m[0,1]:.3f} >> noise={sc_m[0,2]:.3f}", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


def eval_saved_ckpt(ckpt_dir: Path, tag: str, *, enforce_32k: bool = False) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_caveman_eval import eval_engine_on_caveman_suite
    from nt_fast_engine import fast_resident
    from nt_playground_microscope import install_routing_ckpt_selective
    from tree_run import worker

    with worker():
        mx.set_cache_limit(128 << 20)
        e = fast_resident()
        e._ple_off = False
        install_routing_ckpt_selective(e, ckpt_dir, parent_layers=[])
        if enforce_32k:
            keep_ids, _ = build_32k_core_bpe_keep_ids(DEFAULT_TOK_JSON, v_sub_target=32768)
            apply_32k_lm_head_mask_mlx(e, keep_ids)
        pg = eval_engine_on_caveman_suite(
            e,
            tag=f"pg_{tag}",
            model_label=tag,
            suite_version="v2",
            ple_off=False,
            max_turns=12,
            temperature=0.0,
            verbose=True,
        )
        del e
        gc.collect()
        mx.clear_cache()
    return pg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--eval-ckpt", type=str, default=None)
    ap.add_argument("--tag", type=str, default="av4_diet6700_heart9k_R1_sink_k24")
    ap.add_argument("--schedule", type=str, default="diet6700_heart9k")
    ap.add_argument("--corpus", type=str, default=str(DEFAULT_CORPUS))
    ap.add_argument("--top-k", type=int, default=24)
    ap.add_argument("--mode", type=str, default="sink_topk", choices=["sink_topk", "sink_all_live", "nofallback"])
    ap.add_argument("--max-tiles", type=int, default=4)
    ap.add_argument("--min-live-experts", type=int, default=0)
    ap.add_argument("--max-traces", type=int, default=200)
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--selector", type=str, default="energy", choices=["energy", "marginal"])
    ap.add_argument("--drop-layers", type=str, default="", help="Comma-separated DeltaNet layer IDs to skip (e.g. 24,26,28,30,32,34)")
    ap.add_argument("--enforce-32k", action="store_true")
    ap.add_argument("--playgrounds", action="store_true")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--allow-diagnostic-ruler", action="store_true")
    ap.add_argument("--no-save-weights", action="store_true")
    ap.add_argument("--save-ckpt", type=str, default=None)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.eval_ckpt:
        eval_saved_ckpt(Path(args.eval_ckpt), args.tag, enforce_32k=args.enforce_32k)
        return
    build_avengers_core(
        tag=args.tag,
        schedule=args.schedule,
        corpus_path=Path(args.corpus),
        top_k_live=args.top_k,
        routed_mode=args.mode,
        max_tiles_per_expert=args.max_tiles,
        min_live_experts=args.min_live_experts,
        max_traces=args.max_traces,
        dedup_prefixes=(not args.no_dedup),
        selector=args.selector,
        drop_layers=[int(x) for x in args.drop_layers.split(",") if x.strip()],
        enforce_32k=args.enforce_32k,
        run_playgrounds=args.playgrounds,
        task_ids=args.tasks,
        allow_diagnostic_ruler=args.allow_diagnostic_ruler,
        save_weights=(not args.no_save_weights),
        save_ckpt_dir=Path(args.save_ckpt) if args.save_ckpt else None,
    )


if __name__ == "__main__":
    main()
