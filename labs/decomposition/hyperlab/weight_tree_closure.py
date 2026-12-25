#!/usr/bin/env python3
"""Simple Stage-2 Pure Static-Weight Swiss-Cheese Hole Filling (`weight_tree_closure.py`).

Stage 1 (traces) already gave us a reasoning-heavy 6B seed (`R2_FullH_a05`, 25% + floor=4).
Stage 2 uses ZERO token traces in the loop — ONLY the fixed weight matrices of `Qwen4-35B-A3B`:

  - Every neuron `(l, e, c)` writes along a fixed direction `d = W_down[l, e, :, c]`.
  - Every downstream switch reads along fixed directions (`W_gate`, `W_up`, `W_router`).

Each static-weight pass (~4s on Mac Studio, zero trace inbreeding!):
  1. Forward Supply (`L00 -> L39`):
       Compare upstream `W_down` covariance of our kept core (`C_kept[l]`) against full 35B
       (`C_full[l]`). For every kept downstream reader `w_i`, compute its exact fractional
       starvation (Swiss-cheese hole):
           `hole_i = 1 - (w_i^T C_kept w_i) / (w_i^T C_full w_i)`
  2. Backward Reader Demand (`L39 -> L00`):
       - Starved-Reader Gram `G_hole` (weighted by `hole_i / S_full_i`): scores every deleted
         neuron `j` by how well its fixed `W_down` fills starved kept switches (`d_j^T G_hole d_j`).
       - Total-Reader Gram `G_sup` (weighted by `1 / S_full_i`): scores every kept neuron `k` by
         how much ANY kept downstream switch reads from it (`d_k^T G_sup d_k`), protecting sole
         parents of already-healthy switches while flagging useless dead-ends.
  3. Pure 1-In / 1-Out Swap (`floor=4/expert`, zero traces):
       Pull IN top missing parents, pop OFF lowest downstream-support dead-ends, repeat until
       static-weight starvation plateaus.
  4. Read-Only Report Card (strictly observer — NEVER touches swaps):
       Measures 3s Live Cascaded Held-Out Closure and checks cached vault/recovery stats on
       swapped-in vs. swapped-out neurons to immediately diagnose trivia chaff vs. dormant experts.

Usage:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/weight_tree_closure.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx
from .gate_tree_closure import _dequant_all_experts_bf16
from .hardware_profile import apply_metal_profile, maybe_clear_cache
from .m5_recovery_dagger_lab import select_flat_floor4_mask_np

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))


# =============================================================================
# 1. Pure-CPU Reference Math (Unit-Tested via `--self-test`, Zero MLX Required)
# =============================================================================

def compute_starvation_np(
    C_full: np.ndarray,
    C_kept: np.ndarray,
    W_read: np.ndarray,
    *,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact per-reader static-weight starvation `hole_i` and full supply `S_full_i`.

    Args:
      C_full: `(D, D)` upstream `W_down` covariance of full 35B (`sum d d^T`).
      C_kept: `(D, D)` upstream `W_down` covariance of currently kept core (`sum_{kept} d d^T`).
      W_read: `(M, D)` fixed read vectors (`W_gate`, `W_up`, or centered `W_router`).

    Returns:
      hole:   `(M,)` in `[0, 1]`, `1 - (w^T C_kept w) / (w^T C_full w)`.
      s_full: `(M,)` positive full upstream supply `w^T C_full w`.
    """
    Cf = np.asarray(C_full, dtype=np.float64)
    Ck = np.asarray(C_kept, dtype=np.float64)
    W = np.asarray(W_read, dtype=np.float64)
    s_full = np.maximum(np.einsum("md,dk,mk->m", W, Cf, W), eps)
    s_kept = np.maximum(np.einsum("md,dk,mk->m", W, Ck, W), 0.0)
    hole = np.clip(1.0 - (s_kept / s_full), 0.0, 1.0)
    return hole, s_full


def static_hole_swap_step_np(
    keep_mask_40: np.ndarray,
    fill_hole_40: np.ndarray,
    down_use_40: np.ndarray,
    *,
    step_frac: float = 0.025,
    floor: int = 4,
    tabu_in_40: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Pure static-weight 1-in / 1-out swap per layer (ZERO traces, ZERO noisy linear term!).

    - Dropped neuron `j` is ranked by `fill_hole_40[l, e, c] = d_j^T G_hole_l d_j`
      (how strongly its fixed write vector feeds STARVED kept switches downstream).
    - Kept neuron `k` is ranked by `down_use_40[l, e, c] = d_k^T G_sup_l d_k`
      (how weakly ANY kept switch downstream listens to its fixed write vector).
    - Respects `floor` kept neurons per expert and swaps strictly improving pairs
      (`fill_hole(j) > 0` and `fill_hole(j) > down_use_rel(k)`? Wait: since `G_hole <= G_sup`
      elementwise in reader weights (`hole_i <= 1`), requiring `fill_hole(j) > kept_hole_use(k)`
      guarantees strict first-order descent on squared starvation; using `down_use_40` for pop
      ordering also protects sole parents of already-healthy switches!).
    """
    km = np.asarray(keep_mask_40, dtype=bool).copy()
    L, E, C = km.shape
    new_km = km.copy()

    tot_swapped = 0
    tot_kept = int(km.sum())
    per_layer_swapped: List[int] = []

    for l in range(L):
        kl = km[l]
        fl = np.maximum(np.asarray(fill_hole_40[l], dtype=np.float64), 0.0)
        ul = np.maximum(np.asarray(down_use_40[l], dtype=np.float64), 0.0)

        prom = fl.copy()
        if tabu_in_40 is not None:
            prom = np.where(tabu_in_40[l], 0.0, prom)

        n_kept_l = int(kl.sum())
        max_k = max(1, int(round(float(step_frac) * n_kept_l)))

        drop_flat = np.flatnonzero((~kl).reshape(-1) & (prom.reshape(-1) > 1e-18))
        if drop_flat.size == 0:
            per_layer_swapped.append(0)
            continue

        prom_flat = prom.reshape(-1)
        if drop_flat.size > max_k * 2:
            top_sub = np.argpartition(-prom_flat[drop_flat], kth=max_k * 2 - 1)[: max_k * 2]
            drop_cand = drop_flat[top_sub]
        else:
            drop_cand = drop_flat
        drop_cand = drop_cand[np.argsort(-prom_flat[drop_cand])]

        ex_counts = kl.sum(axis=1).astype(np.int64)
        kept_flat = np.flatnonzero(kl.reshape(-1))
        use_flat = ul.reshape(-1)
        n_pull_kept = min(kept_flat.size, max(max_k * 4, 512))
        if kept_flat.size > n_pull_kept:
            low_sub = np.argpartition(use_flat[kept_flat], kth=n_pull_kept - 1)[:n_pull_kept]
            kept_cand = kept_flat[low_sub]
        else:
            kept_cand = kept_flat
        kept_cand = kept_cand[np.argsort(use_flat[kept_cand])]

        n_sw_l = 0
        ki_ptr = 0
        di_ptr = 0
        kl_new = kl.copy()

        while n_sw_l < max_k and di_ptr < drop_cand.size and ki_ptr < kept_cand.size:
            d_idx = int(drop_cand[di_ptr])
            d_val = float(prom_flat[d_idx])
            if d_val <= 1e-18:
                break

            while ki_ptr < kept_cand.size:
                k_idx = int(kept_cand[ki_ptr])
                ke = k_idx // C
                de = d_idx // C
                if ex_counts[ke] > floor or ke == de:
                    break
                ki_ptr += 1
            if ki_ptr >= kept_cand.size:
                break

            k_idx = int(kept_cand[ki_ptr])
            k_use = float(use_flat[k_idx])

            # Strict improvement gate: pulled-in neuron's hole-filling value must exceed
            # popped neuron's total downstream support!
            if d_val <= k_use:
                break

            ke, kc = divmod(k_idx, C)
            de, dc = divmod(d_idx, C)
            kl_new[ke, kc] = False
            kl_new[de, dc] = True
            ex_counts[ke] -= 1
            ex_counts[de] += 1

            n_sw_l += 1
            di_ptr += 1
            ki_ptr += 1

        new_km[l] = kl_new
        tot_swapped += n_sw_l
        per_layer_swapped.append(n_sw_l)

    stats = dict(
        total_swapped=int(tot_swapped),
        swapped_pct=round(100.0 * tot_swapped / max(tot_kept, 1), 3),
        min_swapped_layer=int(min(per_layer_swapped)) if per_layer_swapped else 0,
        max_swapped_layer=int(max(per_layer_swapped)) if per_layer_swapped else 0,
    )
    return new_km, stats


def build_readonly_swap_report_card_np(
    keep_seed_40: np.ndarray,
    keep_final_40: np.ndarray,
    score_vault_40: np.ndarray,
    score_rec_40: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Strictly read-only diagnostic comparing swapped-IN vs. swapped-OUT neurons on cached stats.

    Answers immediately if Stage 2 underperforms:
      - Did static weights pull in DORMANT experts (bottom-10% or zero vault energy)?
      - Or did it pull in active non-reasoning/trivia neurons while dropping recovery neurons?
    """
    ks = np.asarray(keep_seed_40, dtype=bool)
    kf = np.asarray(keep_final_40, dtype=bool)
    sv = np.asarray(score_vault_40, dtype=np.float64)

    swapped_in = kf & (~ks)
    swapped_out = ks & (~kf)
    kept_stay = ks & kf
    n_in = int(swapped_in.sum())
    n_out = int(swapped_out.sum())
    n_kept = int(kf.sum())

    # Per-layer 10th & 50th percentiles of vault energy across ALL 35B neurons
    p10_l = np.percentile(sv.reshape(sv.shape[0], -1), 10.0, axis=1)[:, None, None]
    p50_l = np.percentile(sv.reshape(sv.shape[0], -1), 50.0, axis=1)[:, None, None]

    dormant_in_zero = float(np.mean(sv[swapped_in] <= 1e-12)) * 100.0 if n_in > 0 else 0.0
    dormant_in_p10 = float(np.mean(sv[swapped_in] <= np.broadcast_to(p10_l, sv.shape)[swapped_in])) * 100.0 if n_in > 0 else 0.0
    below_med_in = float(np.mean(sv[swapped_in] <= np.broadcast_to(p50_l, sv.shape)[swapped_in])) * 100.0 if n_in > 0 else 0.0
    below_med_out = float(np.mean(sv[swapped_out] <= np.broadcast_to(p50_l, sv.shape)[swapped_out])) * 100.0 if n_out > 0 else 0.0

    # Relative median energy normalized by kept-stay median
    stay_med = max(float(np.median(sv[kept_stay])), 1e-12) if int(kept_stay.sum()) > 0 else 1.0
    in_med_ratio = float(np.median(sv[swapped_in])) / stay_med if n_in > 0 else 0.0
    out_med_ratio = float(np.median(sv[swapped_out])) / stay_med if n_out > 0 else 0.0

    band_swaps: Dict[str, float] = {}
    L = ks.shape[0]
    step_b = max(1, L // 5)
    for b0 in range(0, L, step_b):
        b1 = min(L, b0 + step_b)
        band_in = int(swapped_in[b0:b1].sum())
        band_k = max(int(ks[b0:b1].sum()), 1)
        band_swaps[f"L{b0:02d}-{b1-1:02d}"] = round(100.0 * band_in / band_k, 2)

    card: Dict[str, Any] = dict(
        n_swapped_in=n_in,
        n_swapped_out=n_out,
        cumulative_swapped_pct=round(100.0 * n_in / max(n_kept, 1), 2),
        swapped_in_zero_energy_pct=round(dormant_in_zero, 2),
        swapped_in_bottom10_dormant_pct=round(dormant_in_p10, 2),
        swapped_in_below_median_35b_pct=round(below_med_in, 2),
        swapped_out_below_median_35b_pct=round(below_med_out, 2),
        swapped_in_vs_stay_median_energy=round(in_med_ratio, 4),
        swapped_out_vs_stay_median_energy=round(out_med_ratio, 4),
        band_swapped_pct=band_swaps,
    )

    if score_rec_40 is not None:
        sr = np.asarray(score_rec_40, dtype=np.float64)
        top2_thr = np.percentile(sr.reshape(L, -1), 98.0, axis=1)[:, None, None]
        is_top2_rec = sr >= top2_thr
        tot_top2 = max(int(is_top2_rec.sum()), 1)
        card.update(
            top2_rec_swapped_in=int((swapped_in & is_top2_rec).sum()),
            top2_rec_swapped_out=int((swapped_out & is_top2_rec).sum()),
            top2_rec_pruned_seed_pct=round(100.0 * int(((~ks) & is_top2_rec).sum()) / tot_top2, 2),
            top2_rec_pruned_final_pct=round(100.0 * int(((~kf) & is_top2_rec).sum()) / tot_top2, 2),
        )
    return card


# =============================================================================
# 2. Fast 40-Layer Static-Weight Closure Loops on Mac Studio (`pure/rms/med/cofire`)
# =============================================================================

VALID_WT_MODES = ("pure", "rms", "med", "cofire", "cofire_rec")


def _compute_down_cov_from_bf16_mlx(
    D_bf: Any,
    mask_ec: Optional[np.ndarray] = None,
    vol_ec: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute exact `(D, D)` weighted `sum_{(e,c) in mask} (v_{e,c} d_{e,c})(v_{e,c} d_{e,c})^T` on GPU."""
    C_acc = mx.zeros((D_MODEL, D_MODEL), dtype=mx.float32)
    vol_arr = np.asarray(vol_ec, dtype=np.float32) if vol_ec is not None else None

    if mask_ec is None:
        for e0 in range(0, N_EXPERTS, 32):
            e1 = min(e0 + 32, N_EXPERTS)
            M = mx.transpose(D_bf[e0:e1], (0, 2, 1)).reshape(-1, D_MODEL).astype(mx.float32)
            if vol_arr is not None:
                v_chunk = mx.array(vol_arr[e0:e1].reshape(-1), dtype=mx.float32)
                M = M * v_chunk[:, None]
            C_acc = C_acc + (M.T @ M)
    else:
        km = np.asarray(mask_ec, dtype=bool)
        for e0 in range(0, N_EXPERTS, 32):
            e1 = min(e0 + 32, N_EXPERTS)
            idx_flat = np.flatnonzero(km[e0:e1].reshape(-1))
            if idx_flat.size == 0:
                continue
            M_all = mx.transpose(D_bf[e0:e1], (0, 2, 1)).reshape(-1, D_MODEL)
            M_k = M_all[mx.array(idx_flat.astype(np.int32))].astype(mx.float32)
            if vol_arr is not None:
                v_k = mx.array(vol_arr[e0:e1].reshape(-1)[idx_flat], dtype=mx.float32)
                M_k = M_k * v_k[:, None]
            C_acc = C_acc + (M_k.T @ M_k)

    mx.eval(C_acc)
    out = np.asarray(C_acc, dtype=np.float32)
    del C_acc
    return out


def _compute_down_cov_layer_mlx(
    d_mod: Any,
    mask_ec: Optional[np.ndarray] = None,
    vol_ec: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute exact `(D, D)` weighted `sum_{(e,c) in mask} (v_{e,c} d_{e,c})(v_{e,c} d_{e,c})^T` on GPU."""
    D_bf = _dequant_all_experts_bf16(d_mod)  # (256, D, 512)
    out = _compute_down_cov_from_bf16_mlx(D_bf, mask_ec=mask_ec, vol_ec=vol_ec)
    del D_bf
    return out


def _quad_form_rows_mlx(W_rows: Any, C_mat: Any) -> Any:
    """Compute per-row `w_i^T C w_i` for `(M, D)` `W_rows` and `(D, D)` `C_mat`."""
    WC = W_rows @ C_mat
    return mx.sum(WC * W_rows, axis=-1)


def _run_static_weight_pass_40l_mlx(
    parent_mlps: List[Any],
    keep_mask_40: np.ndarray,
    C_full_prefix_40: List[np.ndarray],
    *,
    vol_40: Optional[np.ndarray] = None,
    alpha_up: float = 0.25,
    alpha_route: float = 0.25,
    alpha_canopy: float = 0.10,
) -> Dict[str, Any]:
    """ONE static-weight forward+backward pass (`~4s` on Mac Studio, ZERO per-round traces!).

    When `vol_40` is None (`wt_tree_pure`): uses raw write wire `d`.
    When `vol_40` is `(40, 256, 512)` (`wt_tree_rms` or `wt_tree_med`): uses `v * d` so muted
    experts stay muted (`v = 0` -> zero starvation credit and zero supply!).
    """
    t0 = time.monotonic()

    G_hole_list: List[np.ndarray] = [np.zeros((D_MODEL, D_MODEL), dtype=np.float32) for _ in range(N_LAYERS)]
    G_sup_list: List[np.ndarray] = [np.zeros((D_MODEL, D_MODEL), dtype=np.float32) for _ in range(N_LAYERS)]

    C_kept_cum = np.zeros((D_MODEL, D_MODEL), dtype=np.float64)
    hole_sum_all = 0.0
    hole_cnt_all = 0
    hole_sum_l24 = 0.0
    hole_cnt_l24 = 0
    rtr_hole_sum = 0.0
    rtr_hole_cnt = 0
    tr_sup_list: List[float] = []

    # ---- FORWARD (L00 -> L39): Kept Upstream Supply -> Starvation on Kept Readers ----
    for l in range(N_LAYERS):
        sw = parent_mlps[l].switch_mlp
        km_l = keep_mask_40[l]  # (256, 512) bool

        if l >= 1:
            Cf_mx = mx.array(C_full_prefix_40[l], dtype=mx.float32)
            Ck_mx = mx.array(C_kept_cum.astype(np.float32), dtype=mx.float32)
            kept_idx = np.flatnonzero(km_l.reshape(-1)).astype(np.int32)
            k_mx = mx.array(kept_idx)

            # 1. Kept W_gate switches (the primary conditional tree switches!)
            Wg_bf = _dequant_all_experts_bf16(sw.gate_proj).reshape(-1, D_MODEL)
            Wg_k = Wg_bf[k_mx].astype(mx.float32)  # (N_kept, D)
            sf_g = mx.maximum(_quad_form_rows_mlx(Wg_k, Cf_mx), 1e-12)
            sk_g = mx.maximum(_quad_form_rows_mlx(Wg_k, Ck_mx), 0.0)
            hole_g = mx.clip(1.0 - sk_g / sf_g, 0.0, 1.0)
            inv_sf_g = 1.0 / sf_g
            G_hole_g = (Wg_k * (hole_g * inv_sf_g)[:, None]).T @ Wg_k
            G_sup_g = (Wg_k * inv_sf_g[:, None]).T @ Wg_k
            hg_sum = mx.sum(hole_g)
            del Wg_bf, Wg_k

            # 2. Kept W_up payload readers
            Wu_bf = _dequant_all_experts_bf16(sw.up_proj).reshape(-1, D_MODEL)
            Wu_k = Wu_bf[k_mx].astype(mx.float32)
            sf_u = mx.maximum(_quad_form_rows_mlx(Wu_k, Cf_mx), 1e-12)
            sk_u = mx.maximum(_quad_form_rows_mlx(Wu_k, Ck_mx), 0.0)
            hole_u = mx.clip(1.0 - sk_u / sf_u, 0.0, 1.0)
            inv_sf_u = 1.0 / sf_u
            G_hole_u = (Wu_k * (hole_u * inv_sf_u)[:, None]).T @ Wu_k
            G_sup_u = (Wu_k * inv_sf_u[:, None]).T @ Wu_k
            del Wu_bf, Wu_k

            # 3. Frozen centered W_router (256 rows, shift-invariant!)
            Wr_raw = parent_mlps[l].gate.weight.astype(mx.float32)
            Wr = Wr_raw - mx.mean(Wr_raw, axis=0, keepdims=True)
            sf_r = mx.maximum(_quad_form_rows_mlx(Wr, Cf_mx), 1e-12)
            sk_r = mx.maximum(_quad_form_rows_mlx(Wr, Ck_mx), 0.0)
            hole_r = mx.clip(1.0 - sk_r / sf_r, 0.0, 1.0)
            inv_sf_r = 1.0 / sf_r
            G_hole_r = (Wr * (hole_r * inv_sf_r)[:, None]).T @ Wr
            G_sup_r = (Wr * inv_sf_r[:, None]).T @ Wr
            hr_sum = mx.sum(hole_r)

            r_scale = float(alpha_route) * (float(kept_idx.size) / float(N_EXPERTS))
            G_hole_l = G_hole_g + float(alpha_up) * G_hole_u + r_scale * G_hole_r
            G_sup_l = G_sup_g + float(alpha_up) * G_sup_u + r_scale * G_sup_r
            tr_sup = mx.sum(mx.diag(G_sup_l))

            mx.eval(G_hole_l, G_sup_l, hg_sum, hr_sum, tr_sup)
            G_hole_list[l] = np.asarray(G_hole_l, dtype=np.float32)
            G_sup_list[l] = np.asarray(G_sup_l, dtype=np.float32)
            tr_sup_list.append(float(tr_sup.item()))

            hgs = float(hg_sum.item())
            nk = int(kept_idx.size)
            hole_sum_all += hgs
            hole_cnt_all += nk
            if 24 <= l < 32:
                hole_sum_l24 += hgs
                hole_cnt_l24 += nk
            rtr_hole_sum += float(hr_sum.item())
            rtr_hole_cnt += N_EXPERTS

            del Cf_mx, Ck_mx, G_hole_g, G_sup_g, G_hole_u, G_sup_u, G_hole_r, G_sup_r, G_hole_l, G_sup_l

        if l < N_LAYERS - 1:
            vl = vol_40[l] if vol_40 is not None else None
            C_kept_cum += _compute_down_cov_layer_mlx(sw.down_proj, mask_ec=km_l, vol_ec=vl).astype(np.float64)

    # ---- BACKWARD (L39 -> L00): Score All 5.24M Neurons Against Downstream Grams ----
    mean_tr = float(np.mean(tr_sup_list)) if tr_sup_list else 1.0
    c_canopy = float(alpha_canopy) * (mean_tr / float(D_MODEL))
    H_down = (c_canopy * np.eye(D_MODEL, dtype=np.float64))
    S_down = (c_canopy * np.eye(D_MODEL, dtype=np.float64))

    fill_hole_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    down_use_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)

    for l in range(N_LAYERS - 1, -1, -1):
        H_mx = mx.array(H_down.astype(np.float32), dtype=mx.float32)
        S_mx = mx.array(S_down.astype(np.float32), dtype=mx.float32)
        D_bf = _dequant_all_experts_bf16(parent_mlps[l].switch_mlp.down_proj)  # (256, D, 512)

        f_parts = []
        u_parts = []
        for e0 in range(0, N_EXPERTS, 64):
            e1 = min(e0 + 64, N_EXPERTS)
            D_ch = mx.swapaxes(D_bf[e0:e1], -1, -2).astype(mx.float32)  # (64, 512, D)
            f_parts.append(mx.maximum(mx.sum((D_ch @ H_mx) * D_ch, axis=-1), 0.0))
            u_parts.append(mx.maximum(mx.sum((D_ch @ S_mx) * D_ch, axis=-1), 0.0))
        f_l = mx.concatenate(f_parts, axis=0)
        u_l = mx.concatenate(u_parts, axis=0)
        mx.eval(f_l, u_l)
        f_np = np.asarray(f_l, dtype=np.float32)
        u_np = np.asarray(u_l, dtype=np.float32)
        if vol_40 is not None:
            v2 = (vol_40[l].astype(np.float32)) ** 2
            f_np = f_np * v2
            u_np = u_np * v2
        fill_hole_40[l] = f_np
        down_use_40[l] = u_np
        del D_bf, H_mx, S_mx, f_parts, u_parts, f_l, u_l

        H_down += G_hole_list[l].astype(np.float64)
        S_down += G_sup_list[l].astype(np.float64)

    maybe_clear_cache()
    return dict(
        fill_hole_40=fill_hole_40,
        down_use_40=down_use_40,
        mean_gate_starvation_pct=round(100.0 * hole_sum_all / max(hole_cnt_all, 1), 3),
        l24_31_starvation_pct=round(100.0 * hole_sum_l24 / max(hole_cnt_l24, 1), 3),
        mean_router_starvation_pct=round(100.0 * rtr_hole_sum / max(rtr_hole_cnt, 1), 3),
        pass_s=round(time.monotonic() - t0, 2),
    )


def _precompute_cofire_sf_full_40l_mlx(
    parent_mlps: List[Any],
    v_rms_reg: np.ndarray,
    *,
    k_chunk: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact per-regime full-35B upstream supply `sf = w^T C_full_k w` ONCE (`~18s`).

    Uses only `k_chunk * (D, D)` running matrices (~67 MB GPU RAM) and stores compact scalar
    supply tables (`sf_gate`, `sf_up`, `sf_rtr`: ~670 MB CPU RAM for K=16) instead of 10.7 GB
    of `(K, 40, D, D)` covariances!
    """
    K = int(v_rms_reg.shape[0])
    sf_gate = np.ones((K, N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    sf_up = np.ones((K, N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    sf_rtr = np.ones((K, N_LAYERS, N_EXPERTS), dtype=np.float32)

    for k0 in range(0, K, int(k_chunk)):
        k1 = min(k0 + int(k_chunk), K)
        kc = k1 - k0
        C_cum = [np.zeros((D_MODEL, D_MODEL), dtype=np.float64) for _ in range(kc)]

        for l in range(N_LAYERS):
            sw = parent_mlps[l].switch_mlp
            if l >= 1:
                Wg_all = _dequant_all_experts_bf16(sw.gate_proj).reshape(-1, D_MODEL)
                Wu_all = _dequant_all_experts_bf16(sw.up_proj).reshape(-1, D_MODEL)
                Wr_raw = parent_mlps[l].gate.weight.astype(mx.float32)
                Wr = Wr_raw - mx.mean(Wr_raw, axis=0, keepdims=True)
                for j in range(kc):
                    Cf_mx = mx.array(C_cum[j].astype(np.float32), dtype=mx.float32)
                    # Evaluate W_gate and W_up in 2 halves (65,536 rows each) to keep peak GPU RAM tiny
                    sg_parts = []
                    su_parts = []
                    for r0 in range(0, N_EXPERTS * N_CHANNELS, 65536):
                        r1 = min(r0 + 65536, N_EXPERTS * N_CHANNELS)
                        wg_c = Wg_all[r0:r1].astype(mx.float32)
                        wu_c = Wu_all[r0:r1].astype(mx.float32)
                        sg_parts.append(mx.maximum(_quad_form_rows_mlx(wg_c, Cf_mx), 1e-12))
                        su_parts.append(mx.maximum(_quad_form_rows_mlx(wu_c, Cf_mx), 1e-12))
                    sg_j = mx.concatenate(sg_parts, axis=0)
                    su_j = mx.concatenate(su_parts, axis=0)
                    sr_j = mx.maximum(_quad_form_rows_mlx(Wr, Cf_mx), 1e-12)
                    mx.eval(sg_j, su_j, sr_j)
                    sf_gate[k0 + j, l] = np.asarray(sg_j, dtype=np.float32).reshape(N_EXPERTS, N_CHANNELS)
                    sf_up[k0 + j, l] = np.asarray(su_j, dtype=np.float32).reshape(N_EXPERTS, N_CHANNELS)
                    sf_rtr[k0 + j, l] = np.asarray(sr_j, dtype=np.float32)
                    del Cf_mx, sg_parts, su_parts, sg_j, su_j, sr_j
                del Wg_all, Wu_all, Wr_raw, Wr

            if l < N_LAYERS - 1:
                D_bf = _dequant_all_experts_bf16(sw.down_proj)
                for j in range(kc):
                    C_cum[j] += _compute_down_cov_from_bf16_mlx(D_bf, mask_ec=None, vol_ec=v_rms_reg[k0 + j, l]).astype(np.float64)
                del D_bf
        del C_cum
        maybe_clear_cache()

    return sf_gate, sf_up, sf_rtr


def _run_cofire_weight_pass_40l_mlx(
    parent_mlps: List[Any],
    keep_mask_40: np.ndarray,
    v_rms_reg: np.ndarray,
    q_exp_reg: np.ndarray,
    pi_reg: np.ndarray,
    sf_gate_full: np.ndarray,
    sf_up_full: np.ndarray,
    sf_rtr_full: np.ndarray,
    *,
    k_chunk: int = 4,
    alpha_up: float = 0.25,
    alpha_route: float = 0.25,
    alpha_canopy: float = 0.10,
) -> Dict[str, Any]:
    """ONE `K`-regime co-firing forward+backward pass (`~16s` on Studio, exact `K=1` parity with `wt_tree_rms`).

    Processes `k_chunk` regimes at a time so peak CPU RAM stays modest (~5 GB at k_chunk=4)
    while maintaining pure float32 precision and exact mathematical equivalence to all K regimes.
    """
    t0 = time.monotonic()
    K = int(v_rms_reg.shape[0])
    fill_hole_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    down_use_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)

    hole_sum_all = 0.0
    hole_cnt_all = 0
    hole_sum_l24 = 0.0
    hole_cnt_l24 = 0
    rtr_hole_sum = 0.0
    rtr_hole_cnt = 0

    for k0 in range(0, K, int(k_chunk)):
        k1 = min(k0 + int(k_chunk), K)
        kc = k1 - k0

        G_hole_list = [np.zeros((kc, D_MODEL, D_MODEL), dtype=np.float32) for _ in range(N_LAYERS)]
        G_sup_list = [np.zeros((kc, D_MODEL, D_MODEL), dtype=np.float32) for _ in range(N_LAYERS)]
        C_kept_cum = [np.zeros((D_MODEL, D_MODEL), dtype=np.float64) for _ in range(kc)]
        tr_sup_per_k = [[] for _ in range(kc)]

        # ---- FORWARD (L00 -> L39) for chunk of kc regimes ----
        for l in range(N_LAYERS):
            sw = parent_mlps[l].switch_mlp
            km_l = keep_mask_40[l]

            if l >= 1:
                kept_idx = np.flatnonzero(km_l.reshape(-1)).astype(np.int32)
                kept_e = kept_idx // N_CHANNELS
                k_mx = mx.array(kept_idx)
                nk = int(kept_idx.size)
                if k0 == 0:
                    hole_cnt_all += nk
                    if 24 <= l < 32:
                        hole_cnt_l24 += nk
                    rtr_hole_cnt += N_EXPERTS

                Wg_k = _dequant_all_experts_bf16(sw.gate_proj).reshape(-1, D_MODEL)[k_mx].astype(mx.float32)
                Wu_k = _dequant_all_experts_bf16(sw.up_proj).reshape(-1, D_MODEL)[k_mx].astype(mx.float32)
                Wr_raw = parent_mlps[l].gate.weight.astype(mx.float32)
                Wr = Wr_raw - mx.mean(Wr_raw, axis=0, keepdims=True)
                r_scale = float(alpha_route) * (float(nk) / float(N_EXPERTS))

                for j in range(kc):
                    rk = k0 + j
                    Ck_mx = mx.array(C_kept_cum[j].astype(np.float32), dtype=mx.float32)
                    # Conditional regime weight per kept switch: P(regime=rk | expert fired)
                    q_sw = mx.array(q_exp_reg[rk, l, kept_e].astype(np.float32), dtype=mx.float32)
                    pi_k = float(pi_reg[rk])

                    sf_g = mx.array(sf_gate_full[rk, l].reshape(-1)[kept_idx], dtype=mx.float32)
                    sk_g = mx.maximum(_quad_form_rows_mlx(Wg_k, Ck_mx), 0.0)
                    hole_g = mx.clip(1.0 - sk_g / sf_g, 0.0, 1.0)
                    w_sup_g = q_sw / sf_g
                    G_hole_g = (Wg_k * (hole_g * w_sup_g)[:, None]).T @ Wg_k
                    G_sup_g = (Wg_k * w_sup_g[:, None]).T @ Wg_k
                    hg_wsum = mx.sum(q_sw * hole_g)

                    sf_u = mx.array(sf_up_full[rk, l].reshape(-1)[kept_idx], dtype=mx.float32)
                    sk_u = mx.maximum(_quad_form_rows_mlx(Wu_k, Ck_mx), 0.0)
                    hole_u = mx.clip(1.0 - sk_u / sf_u, 0.0, 1.0)
                    w_sup_u = q_sw / sf_u
                    G_hole_u = (Wu_k * (hole_u * w_sup_u)[:, None]).T @ Wu_k
                    G_sup_u = (Wu_k * w_sup_u[:, None]).T @ Wu_k

                    sf_r = mx.array(sf_rtr_full[rk, l], dtype=mx.float32)
                    sk_r = mx.maximum(_quad_form_rows_mlx(Wr, Ck_mx), 0.0)
                    hole_r = mx.clip(1.0 - sk_r / sf_r, 0.0, 1.0)
                    w_sup_r = pi_k / sf_r
                    G_hole_r = (Wr * (hole_r * w_sup_r)[:, None]).T @ Wr
                    G_sup_r = (Wr * w_sup_r[:, None]).T @ Wr
                    hr_wsum = mx.sum(pi_k * hole_r)

                    G_hole_l = G_hole_g + float(alpha_up) * G_hole_u + r_scale * G_hole_r
                    G_sup_l = G_sup_g + float(alpha_up) * G_sup_u + r_scale * G_sup_r
                    tr_sup = mx.sum(mx.diag(G_sup_l))

                    mx.eval(G_hole_l, G_sup_l, hg_wsum, hr_wsum, tr_sup)
                    G_hole_list[l][j] = np.asarray(G_hole_l, dtype=np.float32)
                    G_sup_list[l][j] = np.asarray(G_sup_l, dtype=np.float32)
                    tr_sup_per_k[j].append(float(tr_sup.item()))

                    hgs = float(hg_wsum.item())
                    hole_sum_all += hgs
                    if 24 <= l < 32:
                        hole_sum_l24 += hgs
                    rtr_hole_sum += float(hr_wsum.item())

                    del Ck_mx, q_sw, G_hole_g, G_sup_g, G_hole_u, G_sup_u, G_hole_r, G_sup_r, G_hole_l, G_sup_l

                del Wg_k, Wu_k, Wr_raw, Wr

            if l < N_LAYERS - 1:
                D_bf = _dequant_all_experts_bf16(sw.down_proj)
                idx_kept_all = np.flatnonzero(km_l.reshape(-1)).astype(np.int32)
                if idx_kept_all.size > 0:
                    M_kept_f32 = (
                        mx.transpose(D_bf, (0, 2, 1)).reshape(-1, D_MODEL)[mx.array(idx_kept_all)].astype(mx.float32)
                    )
                    for j in range(kc):
                        v_k = mx.array(v_rms_reg[k0 + j, l].reshape(-1)[idx_kept_all], dtype=mx.float32)
                        Mv = M_kept_f32 * v_k[:, None]
                        C_j = Mv.T @ Mv
                        mx.eval(C_j)
                        C_kept_cum[j] += np.asarray(C_j, dtype=np.float64)
                        del v_k, Mv, C_j
                    del M_kept_f32
                del D_bf

        del C_kept_cum

        # ---- BACKWARD (L39 -> L00) for chunk of kc regimes ----
        H_down = []
        S_down = []
        for j in range(kc):
            mean_tr_j = float(np.mean(tr_sup_per_k[j])) if tr_sup_per_k[j] else 1.0
            c_can_j = float(alpha_canopy) * (mean_tr_j / float(D_MODEL))
            H_down.append(c_can_j * np.eye(D_MODEL, dtype=np.float64))
            S_down.append(c_can_j * np.eye(D_MODEL, dtype=np.float64))

        for l in range(N_LAYERS - 1, -1, -1):
            D_bf = _dequant_all_experts_bf16(parent_mlps[l].switch_mlp.down_proj)
            H_mxs = [mx.array(H_down[j].astype(np.float32), dtype=mx.float32) for j in range(kc)]
            S_mxs = [mx.array(S_down[j].astype(np.float32), dtype=mx.float32) for j in range(kc)]
            f_parts_k: List[List[Any]] = [[] for _ in range(kc)]
            u_parts_k: List[List[Any]] = [[] for _ in range(kc)]
            for e0 in range(0, N_EXPERTS, 64):
                e1 = min(e0 + 64, N_EXPERTS)
                D_ch = mx.swapaxes(D_bf[e0:e1], -1, -2).astype(mx.float32)
                for j in range(kc):
                    f_parts_k[j].append(mx.maximum(mx.sum((D_ch @ H_mxs[j]) * D_ch, axis=-1), 0.0))
                    u_parts_k[j].append(mx.maximum(mx.sum((D_ch @ S_mxs[j]) * D_ch, axis=-1), 0.0))
                del D_ch
            for j in range(kc):
                rk = k0 + j
                f_l = mx.concatenate(f_parts_k[j], axis=0)
                u_l = mx.concatenate(u_parts_k[j], axis=0)
                mx.eval(f_l, u_l)
                v2 = (v_rms_reg[rk, l].astype(np.float32)) ** 2
                fill_hole_40[l] += np.asarray(f_l, dtype=np.float32) * v2
                down_use_40[l] += np.asarray(u_l, dtype=np.float32) * v2
                H_down[j] += G_hole_list[l][j].astype(np.float64)
                S_down[j] += G_sup_list[l][j].astype(np.float64)
                del f_l, u_l
            del D_bf, H_mxs, S_mxs, f_parts_k, u_parts_k

        del G_hole_list, G_sup_list, H_down, S_down
        maybe_clear_cache()

    return dict(
        fill_hole_40=fill_hole_40,
        down_use_40=down_use_40,
        mean_gate_starvation_pct=round(100.0 * hole_sum_all / max(hole_cnt_all, 1), 3),
        l24_31_starvation_pct=round(100.0 * hole_sum_l24 / max(hole_cnt_l24, 1), 3),
        mean_router_starvation_pct=round(100.0 * rtr_hole_sum / max(rtr_hole_cnt, 1), 3),
        pass_s=round(time.monotonic() - t0, 2),
    )


def purify_tree_static_40l_mlx(
    e: Any,
    parent_mlps: List[Any],
    vault_dir: Path,
    *,
    mode: str = "pure",
    n_regimes: int = 16,
    seed_mask: str = "r2",
    max_rounds: int = 10,
    step_frac: float = 0.025,
    min_starve_drop_pct: float = 0.05,
    hot_vault: Optional[Any] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run Stage-2 Zero-Inbreeding Wire-Closure Hole Filling on Mac Studio.

    Supported single-variable modes (all ZERO per-round traces, frozen Stage-1 stats only):
      - `pure`   : raw static wires (`v = 1`, `K = 1`)
      - `rms`    : Stage-1 RMS average loudness (`v = sqrt(m0 / N_A)`, `K = 1`)
      - `med`    : Stage-1 conditional median loudness (`v = sqrt(p_route) * median_routed(|a*w|)`, `K = 1`)
      - `cofire` : Stage-1 RMS loudness split across `K = 16` fixed routing regimes (`wt_tree_rms` = exact `K=1` case!)
    """
    assert HAS_MLX
    assert mode in VALID_WT_MODES, f"Unknown weight closure mode {mode!r}; expected one of {VALID_WT_MODES}"
    from .hardware_profile import get_hardware_profile
    from .studio_cache import (
        ensure_cofire_regimes_40_mlx,
        ensure_cofire_regimes_with_rec_40_mlx,
        ensure_compact_hot_vault,
        ensure_depth_moments_40_mlx,
        ensure_median_loudness_40_mlx,
    )
    from .tree_purifier import (
        _capture_heldout_35b_ref_mlx,
        _live_cascaded_audit_mlx,
        _load_shake_and_heldout_batches,
    )

    t_all = time.monotonic()
    apply_metal_profile(verbose=False)
    prof = get_hardware_profile()
    law_name = f"wt_tree_{mode}"

    rec_dir = HYPERLAB_OUT / "recovery_dagger_m5"
    rec_cache_dir = rec_dir / "rec_cache_v1"
    rec_transcripts_p = rec_dir / "harvest_transcripts.json"

    # 1. Stage-1 Seed Mask M_0 (`R2_FullH_a05` default, or `P0`)
    if hot_vault is None and mode in ("rms", "med", "cofire", "cofire_rec"):
        hot_vault = ensure_compact_hot_vault(vault_dir, verbose=True)

    if hot_vault is not None:
        score_vault_40 = hot_vault.score_energy_40
    else:
        score_vault_40 = np.stack(
            [np.array(np.load(vault_dir / f"L{l:02d}.npz")["score_energy"], dtype=np.float32) for l in range(N_LAYERS)],
            axis=0,
        )
    score_rec_40: Optional[np.ndarray] = None
    if (rec_cache_dir / "score_rec_energy_40.npy").exists():
        score_rec_40 = np.load(rec_cache_dir / "score_rec_energy_40.npy")

    if seed_mask == "r2" and score_rec_40 is not None:
        v_norm = score_vault_40 / np.maximum(score_vault_40.sum(axis=(1, 2), keepdims=True), 1e-18)
        r_norm = score_rec_40 / np.maximum(score_rec_40.sum(axis=(1, 2), keepdims=True), 1e-18)
        drop_seed_40 = select_flat_floor4_mask_np((v_norm + 0.5 * r_norm).astype(np.float32), ch_per_layer=32768, floor=4)
        seed_label = "R2_FullH_a05"
    else:
        drop_seed_40 = select_flat_floor4_mask_np(score_vault_40, ch_per_layer=32768, floor=4)
        seed_label = "P0_Flat32K"
    keep_seed_40 = ~drop_seed_40
    keep_cur_40 = keep_seed_40.copy()

    # 2. Load Frozen Stage-1 Volume / Co-Firing Stats + Precompute Full-35B Upstream Supply ONCE
    t_pre = time.monotonic()
    vol_40: Optional[np.ndarray] = None
    extra_diag: Dict[str, Any] = {}
    C_full_prefix_40: Optional[List[np.ndarray]] = None
    cofire_pack: Optional[Dict[str, Any]] = None
    sf_gate_full = sf_up_full = sf_rtr_full = None
    k_chunk = 4 if prof.keep_parent_resident else 2

    if mode == "rms":
        assert hot_vault is not None
        moments = ensure_depth_moments_40_mlx(parent_mlps, hot_vault, verbose=True)
        vol_40 = np.sqrt(np.maximum(moments["m0"].astype(np.float64) / float(max(hot_vault.n_A, 1)), 0.0)).astype(np.float32)
    elif mode == "med":
        assert hot_vault is not None
        med_pack = ensure_median_loudness_40_mlx(parent_mlps, hot_vault, verbose=True)
        vol_40 = med_pack["v_med"]
        extra_diag["spike_stats"] = med_pack.get("spike_stats", {})
    elif mode in ("cofire", "cofire_rec"):
        assert hot_vault is not None
        if mode == "cofire_rec":
            cofire_pack = ensure_cofire_regimes_with_rec_40_mlx(
                parent_mlps, hot_vault, rec_cache_dir, n_regimes=int(n_regimes), a_rec=0.50, verbose=True
            )
        else:
            cofire_pack = ensure_cofire_regimes_40_mlx(parent_mlps, hot_vault, n_regimes=int(n_regimes), verbose=True)
        extra_diag["cofire_meta"] = cofire_pack.get("meta", {})
        sf_gate_full, sf_up_full, sf_rtr_full = _precompute_cofire_sf_full_40l_mlx(
            parent_mlps, cofire_pack["v_rms_reg"], k_chunk=k_chunk
        )

    if mode not in ("cofire", "cofire_rec"):
        C_full_prefix_40 = [np.zeros((D_MODEL, D_MODEL), dtype=np.float32)]
        C_full_cum = np.zeros((D_MODEL, D_MODEL), dtype=np.float64)
        for l in range(N_LAYERS - 1):
            vl = vol_40[l] if vol_40 is not None else None
            C_full_cum += _compute_down_cov_layer_mlx(parent_mlps[l].switch_mlp.down_proj, mask_ec=None, vol_ec=vl).astype(np.float64)
            C_full_prefix_40.append(C_full_cum.astype(np.float32))
    pre_s = round(time.monotonic() - t_pre, 2)

    # 3. Prepare Read-Only Held-Out Referee (NEVER feeds into swaps!)
    _, ho_batches, bank_info = _load_shake_and_heldout_batches(
        e, vault_dir, rec_transcripts_p, target_shake_tokens=256, target_heldout_tokens=768
    )
    ho_refs = _capture_heldout_35b_ref_mlx(e, ho_batches)

    def _run_pass(km: np.ndarray) -> Dict[str, Any]:
        if mode in ("cofire", "cofire_rec"):
            assert cofire_pack is not None and sf_gate_full is not None and sf_up_full is not None and sf_rtr_full is not None
            return _run_cofire_weight_pass_40l_mlx(
                parent_mlps,
                km,
                cofire_pack["v_rms_reg"],
                cofire_pack["q_exp_reg"],
                cofire_pack["pi_reg"],
                sf_gate_full,
                sf_up_full,
                sf_rtr_full,
                k_chunk=k_chunk,
            )
        assert C_full_prefix_40 is not None
        return _run_static_weight_pass_40l_mlx(parent_mlps, km, C_full_prefix_40, vol_40=vol_40)

    print(
        f"\n[WeightTreeClosure] Stage-2 `{law_name}` Hole Filling from `{seed_label}` "
        f"(ZERO per-round traces | precompute={pre_s}s | max_rounds={max_rounds} | step={100*step_frac:.1f}%)\n"
        f"[WeightTreeClosure] Read-Only Held-Out Referee: {bank_info['heldout_tokens_total']:,} assistant tokens (observer only!)",
        flush=True,
    )

    p0 = _run_pass(keep_cur_40)
    ho0 = _live_cascaded_audit_mlx(e, ho_refs, keep_cur_40)

    print(
        f"\n{'Pass':>4} | {'Swap%':>6} | {'WtStarv%':>8} | {'L24-31%':>7} | {'RtrStrv%':>8} | "
        f"{'LiveClos%':>9} | {'LiveL24%':>8} | {'RtrTop8%':>8} | {'HO_Rel':>7} | {'Time':>6}",
        flush=True,
    )
    print(
        f"{0:4d} | {'0.000':>6} | {p0['mean_gate_starvation_pct']:8.3f} | {p0['l24_31_starvation_pct']:7.3f} | "
        f"{p0['mean_router_starvation_pct']:8.3f} | {ho0['live_gate_closure_pct']:9.3f} | "
        f"{ho0['live_l24_31_closure_pct']:8.3f} | {ho0['live_router_top8_pct']:8.2f} | "
        f"{ho0['live_final_rel_err']:7.4f} | {p0['pass_s']:5.1f}s (SEED)",
        flush=True,
    )

    trajectory: List[Dict[str, Any]] = [
        dict(
            round=0,
            swapped_pct=0.0,
            mean_gate_starvation_pct=p0["mean_gate_starvation_pct"],
            l24_31_starvation_pct=p0["l24_31_starvation_pct"],
            mean_router_starvation_pct=p0["mean_router_starvation_pct"],
            pass_s=p0["pass_s"],
            **ho0,
        )
    ]

    cur_p = p0
    cur_ho = ho0
    prev_popped_40 = np.zeros_like(keep_cur_40, dtype=bool)
    stop_reason = "max_rounds"

    for r in range(1, int(max_rounds) + 1):
        cand_km, sw_st = static_hole_swap_step_np(
            keep_cur_40,
            cur_p["fill_hole_40"],
            cur_p["down_use_40"],
            step_frac=step_frac,
            floor=4,
            tabu_in_40=prev_popped_40,
        )
        if sw_st["total_swapped"] == 0:
            stop_reason = "zero_improving_swaps"
            break

        next_p = _run_pass(cand_km)
        next_ho = _live_cascaded_audit_mlx(e, ho_refs, cand_km)

        starv_drop = cur_p["mean_gate_starvation_pct"] - next_p["mean_gate_starvation_pct"]
        prev_popped_40 = keep_cur_40 & (~cand_km)
        keep_cur_40 = cand_km
        cur_p = next_p
        cur_ho = next_ho

        row = dict(
            round=r,
            swapped_pct=sw_st["swapped_pct"],
            total_swapped=sw_st["total_swapped"],
            mean_gate_starvation_pct=next_p["mean_gate_starvation_pct"],
            l24_31_starvation_pct=next_p["l24_31_starvation_pct"],
            mean_router_starvation_pct=next_p["mean_router_starvation_pct"],
            starvation_drop_pct=round(starv_drop, 4),
            pass_s=next_p["pass_s"],
            **next_ho,
        )
        trajectory.append(row)
        print(
            f"{r:4d} | {sw_st['swapped_pct']:6.3f} | {next_p['mean_gate_starvation_pct']:8.3f} | "
            f"{next_p['l24_31_starvation_pct']:7.3f} | {next_p['mean_router_starvation_pct']:8.3f} | "
            f"{next_ho['live_gate_closure_pct']:9.3f} | {next_ho['live_l24_31_closure_pct']:8.3f} | "
            f"{next_ho['live_router_top8_pct']:8.2f} | {next_ho['live_final_rel_err']:7.4f} | {next_p['pass_s']:5.1f}s",
            flush=True,
        )

        # Pure wire-starvation stopping rule (ZERO trace feedback!)
        if starv_drop < float(min_starve_drop_pct):
            stop_reason = f"static_starvation_plateau (drop={starv_drop:+.3f}% < {min_starve_drop_pct:.2f}%)"
            break

    # 4. Read-Only Report Card (trivia chaff vs. dormant experts!)
    report_card = build_readonly_swap_report_card_np(keep_seed_40, keep_cur_40, score_vault_40, score_rec_40)

    print(
        f"\n[WeightTreeClosure `{law_name}` DONE] stop={stop_reason} | total_s={time.monotonic()-t_all:.1f}s\n"
        f"  Wire Starvation:       {p0['mean_gate_starvation_pct']:.3f}% -> {cur_p['mean_gate_starvation_pct']:.3f}% "
        f"(L24-31: {p0['l24_31_starvation_pct']:.3f}% -> {cur_p['l24_31_starvation_pct']:.3f}%)\n"
        f"  Read-Only Held-Out:    LiveClos {ho0['live_gate_closure_pct']:.3f}% -> {cur_ho['live_gate_closure_pct']:.3f}% "
        f"| RtrTop8 {ho0['live_router_top8_pct']:.2f}% -> {cur_ho['live_router_top8_pct']:.2f}% "
        f"| HO_Rel {ho0['live_final_rel_err']:.4f} -> {cur_ho['live_final_rel_err']:.4f}\n"
        f"  Read-Only Report Card: {json.dumps(report_card)}",
        flush=True,
    )

    out_dir = HYPERLAB_OUT / "neuron_law_lab"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"keep_{law_name}_{seed_mask}_40.npy", keep_cur_40)

    meta = dict(
        law=law_name,
        mode=mode,
        seed_mask=seed_label,
        stop_reason=stop_reason,
        n_rounds=len(trajectory) - 1,
        precompute_s=pre_s,
        seed_starvation_pct=p0["mean_gate_starvation_pct"],
        final_starvation_pct=cur_p["mean_gate_starvation_pct"],
        seed_heldout=ho0,
        final_heldout=cur_ho,
        report_card=report_card,
        trajectory=trajectory,
        score_s=round(time.monotonic() - t_all, 2),
        **extra_diag,
    )
    (out_dir / f"{law_name}_trajectory_{seed_mask}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del C_full_prefix_40, sf_gate_full, sf_up_full, sf_rtr_full, ho_refs, cur_p
    gc.collect()
    maybe_clear_cache(force=True)
    return keep_cur_40, meta


# =============================================================================
# 3. Pure-CPU Unit Self-Test (`--self-test`, Zero MLX Required)
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(42)

    # Test 1: Exact starvation identity (0 when all writers kept, 1 when all writers deleted)
    D = 32
    d_true = rng.normal(size=(4, D))
    d_true, _ = np.linalg.qr(d_true.T)
    d_true = d_true.T  # (4, D) orthonormal basis
    C_full = d_true.T @ d_true
    C_half = d_true[:2].T @ d_true[:2]
    h_full, _ = compute_starvation_np(C_full, C_full, d_true)
    h_zero, _ = compute_starvation_np(C_full, np.zeros((D, D)), d_true)
    h_half, _ = compute_starvation_np(C_full, C_half, d_true)
    np.testing.assert_allclose(h_full, np.zeros(4), atol=1e-12)
    np.testing.assert_allclose(h_zero, np.ones(4), atol=1e-12)
    np.testing.assert_allclose(h_half, np.array([0.0, 0.0, 1.0, 1.0]), atol=1e-12)

    # Test 2: Synthetic 3-layer Swiss-cheese static-weight tree (70% circuit + 30% orthogonal dead-ends)
    # Must recover 100% of missing multi-hop parents using ZERO tokens while keeping exact budget & floor=4!
    L_t, E_t, C_t, D_t = 3, 4, 16, 48
    Q, _ = np.linalg.qr(rng.normal(size=(D_t, D_t)))
    # Reserve first 24 orthonormal directions for the true connected tree; last 24 for orthogonal trivia!
    W_down = np.zeros((L_t, E_t, D_t, C_t), dtype=np.float64)
    W_gate = np.zeros((L_t, E_t, C_t, D_t), dtype=np.float64)

    true_blue = np.zeros((L_t, E_t, C_t), dtype=bool)
    true_blue[:, 0, :8] = True
    true_blue[:, 1:, :4] = True  # 20 kept neurons/layer, floor=4/expert

    # Layer 0 true blue neurons write to dirs 0..19; Layer 1 true blue read dirs 0..19 & write dirs 0..19;
    # Layer 2 true blue read dirs 0..19 & write dirs 0..19 (canopy reads dirs 0..19).
    # Orthogonal dead-ends (not in true_blue) write to dirs 24..47 which NO blue neuron reads!
    for l in range(L_t):
        b_idx = 0
        t_idx = 0
        for e in range(E_t):
            for c in range(C_t):
                if true_blue[l, e, c]:
                    W_down[l, e, :, c] = Q[:, b_idx]
                    W_gate[l, e, c, :] = Q[:, b_idx]
                    b_idx += 1
                else:
                    W_down[l, e, :, c] = Q[:, 24 + (t_idx % 24)]
                    W_gate[l, e, c, :] = Q[:, 24 + (t_idx % 24)]
                    t_idx += 1

    # Corrupt layers 0 and 1: delete 4 true blue neurons in expert 0 and replace with 4 orthogonal dead-ends!
    km = true_blue.copy()
    for l in (0, 1):
        km[l, 0, 4:8] = False
        km[l, 0, 8:12] = True

    # Precompute C_full prefix
    C_full_pre = [np.zeros((D_t, D_t), dtype=np.float64)]
    acc_f = np.zeros((D_t, D_t), dtype=np.float64)
    for l in range(L_t - 1):
        Dm = W_down[l].transpose(0, 2, 1).reshape(-1, D_t)
        acc_f = acc_f + Dm.T @ Dm
        C_full_pre.append(acc_f.copy())

    prev_pop = np.zeros_like(km)
    for _ in range(10):
        # Forward supply
        G_h = [np.zeros((D_t, D_t), dtype=np.float64) for _ in range(L_t)]
        G_s = [np.zeros((D_t, D_t), dtype=np.float64) for _ in range(L_t)]
        acc_k = np.zeros((D_t, D_t), dtype=np.float64)
        for l in range(L_t):
            if l >= 1:
                Wg_k = W_gate[l][km[l]]  # (M, D_t)
                hl, sf = compute_starvation_np(C_full_pre[l], acc_k, Wg_k)
                G_h[l] = (Wg_k * (hl / sf)[:, None]).T @ Wg_k
                G_s[l] = (Wg_k * (1.0 / sf)[:, None]).T @ Wg_k
            if l < L_t - 1:
                Dk = W_down[l].transpose(0, 2, 1)[km[l]]
                acc_k = acc_k + Dk.T @ Dk

        # Backward demand
        Hd = np.zeros((D_t, D_t), dtype=np.float64)
        Sd = np.zeros((D_t, D_t), dtype=np.float64)
        fill_40 = np.zeros((L_t, E_t, C_t), dtype=np.float64)
        use_40 = np.zeros((L_t, E_t, C_t), dtype=np.float64)
        for l in range(L_t - 1, -1, -1):
            Dm = W_down[l].transpose(0, 2, 1)  # (E, C, D)
            fill_40[l] = np.einsum("ecd,dk,eck->ec", Dm, Hd, Dm)
            use_40[l] = np.einsum("ecd,dk,eck->ec", Dm, Sd, Dm)
            Hd = Hd + G_h[l]
            Sd = Sd + G_s[l]

        km_next, st = static_hole_swap_step_np(km, fill_40, use_40, step_frac=0.15, floor=4, tabu_in_40=prev_pop)
        assert int(km_next.sum()) == int(km.sum()), "Exact budget must be preserved!"
        assert int(km_next.sum(axis=2).min()) >= 4, "floor=4 must be preserved!"
        if st["total_swapped"] == 0:
            break
        prev_pop = km & (~km_next)
        km = km_next

    rec = float((km & true_blue).sum()) / float(true_blue.sum())
    assert rec == 1.0, f"Expected 100% static-weight recovery, got {rec}"

    # Test 3: Read-only report card sanity check
    sv = np.where(true_blue, 10.0, 0.0)
    card = build_readonly_swap_report_card_np(true_blue, km, sv, sv)
    assert card["n_swapped_in"] == 0 and card["top2_rec_pruned_final_pct"] == 0.0

    # Test 4: Muted-Expert Immunity (wt_tree_rms vs wt_tree_pure)
    # Dormant expert has 10x thicker copper wire along the exact starved direction, but volume v = 0!
    D4 = 16
    q4, _ = np.linalg.qr(rng.normal(size=(D4, D4)))
    W_d4 = np.zeros((2, 2, D4, 8), dtype=np.float64)
    W_g4 = np.zeros((2, 2, 8, D4), dtype=np.float64)
    # Layer 1 kept switches read dir 0..3
    for c in range(4):
        W_g4[1, 0, c, :] = q4[:, c]
    # Layer 0: Expert 0 ch 0..3 = real active parents (norm 1.0, vol 1.0);
    #          Expert 1 ch 4..7 = dormant fake parents (norm 10.0, vol 0.0)!
    vol4 = np.zeros((2, 2, 8), dtype=np.float64)
    for c in range(4):
        W_d4[0, 0, :, c] = q4[:, c]
        vol4[0, 0, c] = 1.0
        W_d4[0, 1, :, 4 + c] = 10.0 * q4[:, c]
        vol4[0, 1, 4 + c] = 0.0
    # Seed keeps Expert 0 ch 4..7 (orthogonal dead-ends) + Expert 1 ch 0..3 (floor=4)
    for c in range(4, 8):
        W_d4[0, 0, :, c] = q4[:, 4 + c]
        vol4[0, 0, c] = 1.0
    km4 = np.zeros((2, 2, 8), dtype=bool)
    km4[0, 0, 4:8] = True
    km4[0, 1, 0:4] = True
    km4[1, 0, 0:4] = True
    km4[1, 1, 0:4] = True

    Dm4 = W_d4[0].transpose(0, 2, 1)  # (2, 8, D4)
    # Pure static (vol=1): dormant 10x wire dominates!
    Cf_p = Dm4.reshape(-1, D4).T @ Dm4.reshape(-1, D4)
    Ck_p = Dm4[km4[0]].T @ Dm4[km4[0]]
    hp, sfp = compute_starvation_np(Cf_p, Ck_p, W_g4[1, 0, :4])
    Gh_p = (W_g4[1, 0, :4] * (hp / sfp)[:, None]).T @ W_g4[1, 0, :4]
    fill_p = np.einsum("ecd,dk,eck->ec", Dm4, Gh_p, Dm4)
    assert fill_p[1, 4] > 50.0 * fill_p[0, 0], "Pure static wires should be fooled by 10x muted expert"

    # Volume-weighted (wt_tree_rms): dormant expert scores 0, real active parent wins 100%!
    Dm4_v = Dm4 * vol4[0, :, :, None]
    Cf_v = Dm4_v.reshape(-1, D4).T @ Dm4_v.reshape(-1, D4)
    Ck_v = Dm4_v[km4[0]].T @ Dm4_v[km4[0]]
    hv, sfv = compute_starvation_np(Cf_v, Ck_v, W_g4[1, 0, :4])
    Gh_v = (W_g4[1, 0, :4] * (hv / sfv)[:, None]).T @ W_g4[1, 0, :4]
    fill_v = np.einsum("ecd,dk,eck->ec", Dm4_v, Gh_v, Dm4_v)
    assert fill_v[1, 4] == 0.0 and fill_v[0, 0] > 0.0, "Muted expert must have exact 0 fill score under volume knob!"

    # Test 5: Disjoint Co-Firing Separation (K=1 vs K=2 on identical copper wires!)
    # Regime 0 (Python): Expert 0 fires at L0 and L1; Regime 1 (English): Expert 1 fires at L0 and L1.
    # BOTH write & read the EXACT same copper wire `q4[:, 0]`!
    # Seed keeps L0 Expert 1 (English) + L1 Expert 0 (Python) -> Python switch at L1 is 100% starved!
    # K=1 thinks English L0 already supplies Python L1 (starvation = 0.5, picks wrong parent if English is louder).
    # K=2 sees Python L1 is 100% starved in Regime 0 (starvation = 1.0) and pulls ONLY Python L0 Expert 0!
    v_reg = np.zeros((2, 2, 2, 1), dtype=np.float64)  # (K, L, E, C)
    v_reg[0, 0, 0, 0] = 1.0   # Regime 0: L0 E0 active
    v_reg[1, 0, 1, 0] = 2.0   # Regime 1: L0 E1 active (2x louder!)
    q_reg = np.array([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]], dtype=np.float64)  # (K, L, E)
    d_same = q4[:, 0:1].T  # (1, D4)
    # Kept: L0 E1 only (Python L0 E0 is deleted!). Kept switch at L1: E0 (Python, q_reg=[1, 0]).
    # Under K=1 (global): C_kept has E1's variance (4.0), C_full has E0+E1 (5.0) -> hole = 1 - 4/5 = 0.2!
    # Under K=2 (cofire): in Regime 0, C_kept=0, C_full=1.0 -> hole = 1.0; E0 gets fill=1.0, E1 gets fill=0.0!
    fill_cof = np.zeros(2, dtype=np.float64)
    for k in range(2):
        Cf_k = (v_reg[k, 0, 0, 0] ** 2 + v_reg[k, 0, 1, 0] ** 2) * (d_same.T @ d_same)
        Ck_k = (v_reg[k, 0, 1, 0] ** 2) * (d_same.T @ d_same)
        hk, sfk = compute_starvation_np(Cf_k, Ck_k, d_same)
        Gh_k = (d_same * (q_reg[k, 1, 0] * hk / sfk)[:, None]).T @ d_same
        for ex in range(2):
            fill_cof[ex] += (v_reg[k, 0, ex, 0] ** 2) * float((d_same @ Gh_k @ d_same.T).item())
    assert abs(fill_cof[0] - 1.0) < 1e-9 and abs(fill_cof[1]) < 1e-9, (
        f"K=2 co-firing must give 1.0 to true co-firing parent and 0.0 to non-co-firing parent, got {fill_cof}"
    )

    print(
        f"[weight_tree_closure --self-test] ALL PASSED! "
        f"(starvation_id=EXACT, static_multihop_recovery={100*rec:.0f}%, "
        f"muted_expert_immunity=EXACT, cofire_separation=EXACT, report_card=OK)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 Pure Static-Weight Swiss-Cheese Hole Filling")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    print("Use via neuron_law_lab.py --law wt_tree_pure --use-daemon, or pass --self-test.")


if __name__ == "__main__":
    main()
