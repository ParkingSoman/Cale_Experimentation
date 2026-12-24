"""Build & Screen Principled 97% (<3B) Masks Curing the L00-19 Scale-Starvation Bug.

Uses ONLY already-computed 7-pillar philosophical channel scores (`nt_philo5` breadth +
`nt_philo_eos14` 14/14 complete-to-EOS arcs) — ZERO benchmark data, ZERO overfitting!

Tests 3 clean, zero-hack fixes for the L00-03 / L12-15 starvation revealed by our autopsy:
  1. `nt_eos14_layerbal_97`: Within-layer standardized union4 on `philo_eos14` (exact 3.0%
     per layer, eliminating the 2.5x late-layer raw scale bias).
  2. `nt_fused_layerbal_97`: 50/50 union of `philo5` (112 diverse prompts) + `philo_eos14`
     (14/14 full-to-EOS arcs), within-layer standardized (3.0% per layer).
  3. `nt_fused_cascade_97`: Same 50/50 fused 7-pillar score with smooth causal-depth
     allocation (more budget in early/mid cascade layers L00-19 + L26/L39 exit hinge,
     exact 97.00% global cut!).
"""

import gc
import time
import numpy as np
import mlx.core as mx

from tree_run import worker, save
from nt_fast_engine import probe_fast, ensure_ref_probs, FAST_OUT
from nt_fold import build_delete_model
from nt_sub3b_screen import build_clean_model

IMP_OUT = FAST_OUT / "importance"


def _layer_log_std_sigmoid(arr):
    """Within-layer log-standardized sigmoid (eliminates cross-layer raw scale bias!)."""
    out = np.zeros_like(arr, dtype=np.float64)
    for l in range(arr.shape[0]):
        x = np.maximum(arr[l].astype(np.float64), 0.0)
        nz = x > 0
        if nz.sum() < 8:
            continue
        lx = np.zeros_like(x)
        lx[nz] = np.log(x[nz])
        sd = float(lx[nz].std())
        if sd < 1e-12:
            out[l, nz] = 0.5
            continue
        z = (lx - float(lx[nz].mean())) / sd
        out[l] = np.where(nz, 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), 0.0)
    return out


def _union4_within_layer(sc_npz):
    with np.load(sc_npz) as f:
        Sp, Sr, Se, Ss = f["S_place"], f["S_router"], f["S_exit"], f["S_schur"]
    Rp = _layer_log_std_sigmoid(Sp)
    Rr = _layer_log_std_sigmoid(Sr)
    Rs = _layer_log_std_sigmoid(Ss)
    Re = _layer_log_std_sigmoid(Se)

    has_p = (Sp.max(axis=(1, 2), keepdims=True) > 0).astype(np.float64)
    has_r = (Sr.max(axis=(1, 2), keepdims=True) > 0).astype(np.float64)
    n_act = has_p + has_r + 2.0
    comp = (
        np.where(has_p > 0, 1.0 - Rp**2, 1.0)
        * np.where(has_r > 0, 1.0 - Rr**2, 1.0)
        * (1.0 - Rs**2)
        * (1.0 - Re**2)
    )
    return 1.0 - np.power(np.maximum(comp, 1e-30), 1.0 / n_act) + 1e-6 * Rs


def _topk_per_layer(score_3d, keep_fracs):
    """Exact per-layer top-k selection matching exact keep_fracs[0..39]."""
    L, E, W = score_3d.shape
    keep = np.zeros((L, E, W), dtype=bool)
    for l in range(L):
        flat = score_3d[l].ravel()
        k = max(1, int(round(flat.size * float(keep_fracs[l]))))
        thr = flat.size - k
        part = np.argpartition(flat, thr)
        kl = np.zeros(flat.size, dtype=bool)
        kl[part[thr:]] = True
        keep[l] = kl.reshape(E, W)
    return ~keep  # drop mask


def main():
    sc_v5 = IMP_OUT / "channel_scores_nt_philo5_uncond_coherent.npz"
    sc_eos = IMP_OUT / "channel_scores_nt_philo_eos14_uncond_coherent.npz"

    u_v5 = _union4_within_layer(sc_v5)
    u_eos = _union4_within_layer(sc_eos)
    # 50/50 probabilistic OR fusion (keeps channels critical to EITHER broad 112-prompt 7-pillar OR full EOS arcs!)
    u_fused = 1.0 - np.sqrt(np.maximum((1.0 - u_v5) * (1.0 - u_eos), 1e-30))

    # 1. Exact uniform 3.0% per layer on eos14
    f_unif = np.full(40, 0.03, dtype=np.float64)
    # 2. Smooth causal-depth cascade allocation (early layers compound across 40-l layers + L39 exit hinge!)
    #    Normalized to exact mean == 0.030000 (97.00% cut!)
    l_idx = np.arange(40, dtype=np.float64)
    raw_w = 1.0 + 1.2 * np.exp(-l_idx / 12.0) + 0.4 * np.exp(-((l_idx - 39.0) ** 2) / 4.0)
    f_cascade = 0.03 * raw_w / raw_w.mean()

    masks = {
        "nt_eos14_layerbal_97": _topk_per_layer(u_eos, f_unif),
        "nt_fused_layerbal_97": _topk_per_layer(u_fused, f_unif),
        "nt_fused_cascade_97": _topk_per_layer(u_fused, f_cascade),
    }

    with worker():
        ref = ensure_ref_probs()
        print(f"\n{'Mask':<26} {'Drop%':>6} {'L00-03':>7} {'L12-15':>7} {'L24-27':>7} {'L36-39':>7} {'KL':>8} {'NLL':>7} {'Hits':>7}", flush=True)
        print("-" * 92, flush=True)
        for name, drop in masks.items():
            np.savez_compressed(IMP_OUT / f"{name}.npz", drop=drop)
            e, info = build_delete_model(drop, bits=6, tile=64)
            pr = probe_fast(e, ref)
            kept = (~drop).mean(axis=(1, 2)) * 100.0
            print(
                f"{name:<26} {drop.mean()*100:6.2f} {kept[0:4].mean():6.2f}% {kept[12:16].mean():6.2f}% "
                f"{kept[24:28].mean():6.2f}% {kept[36:40].mean():6.2f}% "
                f"{pr['kl']:8.5f} {pr['nll']:7.4f} {pr['hits']:3d}/{pr['total']:<3d}",
                flush=True,
            )
            del e
            gc.collect()
            mx.clear_cache()

            # Also check with rmask!
            e2, info2 = build_clean_model(drop, router_mask=True, scalar_gain=False)
            pr2 = probe_fast(e2, ref)
            print(
                f"  + rmask                  {drop.mean()*100:6.2f} {'':>7} {'':>7} {'':>7} {'':>7} "
                f"{pr2['kl']:8.5f} {pr2['nll']:7.4f} {pr2['hits']:3d}/{pr2['total']:<3d}",
                flush=True,
            )
            del e2
            gc.collect()
            mx.clear_cache()


if __name__ == "__main__":
    main()
