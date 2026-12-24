#!/usr/bin/env python3
"""Phase 2: Multi-Hop Weight-Space Region Propagation, Continuous Subspace Stripping & Size Frontier Lab (`vector_region_core_lab.py`).

Built directly on Phase 1's discoveries (`R5b_Expert_RegionCore_f40__none` = `14/18`, `0/6` Trivia leaks
at `14.78B` raw with `0` OBS / `0` traces, plus `L24-39` `12-45σ` lm_head sharpness vs `L00-23` basis rotation):

  --self-test (Pure CPU, <2s):
    Verifies exact backward weight-space propagation recovery on a synthetic 2-highway (P/L vs R)
    multi-layer network, exact continuous subspace stripping orthogonality (`P_PL @ d' == P_PL @ d`
    and `P_R_perp @ d' == 0`), exact depth-profiled expert budget accounting, and `det == 0.0`.

  --stage propagate (~45s on M5 Metal):
    1. Computes pure-weight `L -> L+1` expert-to-router transition matrices `T[l]` (`39 x 256 x 256`)
       from untouched `W_down[l]` and `W_router[l+1]` (`0` tokens, `0` traces!).
    2. Propagates razor-sharp `L24-39` `Region P/L` vs `Region R` labels backward through `T[l]`
       to illuminate the rotated `L00-23` highways!
    3. Audits the zero-FLOP Removed-Neuron Sensor `AUROC` (Trivia > Generic Reasoning) across
       `B4` (angle-only), `R5a`, `R5b`, `R5c`, and the new Propagated Region Cores (`P1`).

  --stage frontier (~7-9m on M5 Metal):
    Tests `R5b + fit_scale_radial`, Propagated Region Core size frontier (`14.78B -> 11.56B -> 9.03B -> 6.79B`),
    Depth-Profiled Core (`L00-15` wider, `L16-39` tighter), Continuous `Region R` Subspace Stripping
    (`d' = d - lam * P_R_perp d` on `L24-39`), and Hybrid Expert-Reroute x Late-Neuron `L24-39` Region-R Cut.

  --stage abstain (~3m on M5 Metal):
    Tests decoupled post-RMSNorm `U(x) > tau_0` epistemic abstention on the highest-AUROC `0/6`-leak
    Region Core to test converting `CONFUSED_RAMBLE -> CLEAN_ABSTENTION` cleanly.

  --stage promote (~6-8m on M5 Metal):
    Promotes the top 2 pure-geometry winners to full `V1-V12` (`2048`-tok breathing room) + Honest
    3-Bucket `HT1-HT6` Trivia with full verbatim transcript digests!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/vector_region_core_lab.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx, nn
from .neuron_angle_drift_and_anatomy_lab import (
    GENERIC_DRIFT_PROMPTS,
    _NN_BASE,
    _DriftRepairedGeomMLP,
    apply_mask_and_repair,
    capture_40l_traces,
    compute_aligned_and_live_drift,
    eval_micro_and_trivia,
    load_cached_geometry,
    tokenize_generic_prompts,
)
from .vector_region_atlas_lab import (
    ATLAS_OUT_DIR,
    DEFAULT_TOK_JSON,
    _dequantize_rows_mlx,
    _get_final_norm_scale_np,
    _measure_expert_sensor_auroc_mlx,
    build_token_region_sets,
    classify_8_species_np,
    orthonormal_basis_from_gram_np,
    residualized_basis_from_gram_np,
    zscore_per_layer_3d_np,
)

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))


# =============================================================================
# 1. Pure-CPU Backward Region Propagation & Continuous Subspace Stripping (`det == 0.0`)
# =============================================================================

def normalize_transition_rows_np(
    raw_coupling: np.ndarray,  # (E, E) nonnegative coupling from layer l -> l+1
    *,
    temp: float = 0.25,
    top_k: int = 32,
) -> np.ndarray:
    """Turn raw `(E, E)` coupling matrix into a clean row-stochastic transition matrix emphasizing
    the strongest `top_k` downstream router connections (excess over row mean!)."""
    C = np.asarray(raw_coupling, dtype=np.float64)
    E = C.shape[0]
    # Center each row so uniform ambient coupling cancels out and true highway edges pop!
    mu = C.mean(axis=1, keepdims=True)
    sd = np.maximum(C.std(axis=1, keepdims=True), 1e-12)
    Z = (C - mu) / sd
    T = np.zeros((E, E), dtype=np.float64)
    k = max(1, min(E, int(top_k)))
    for i in range(E):
        row = Z[i]
        idx = np.argpartition(row, E - k)[E - k:]
        logits = row[idx] / max(float(temp), 1e-4)
        logits -= logits.max()
        w = np.exp(logits)
        T[i, idx] = w / max(float(w.sum()), 1e-24)
    return T.astype(np.float32)


def propagate_region_scores_backward_np(
    local_pl_le: np.ndarray,    # (L, E) local Plumbing+Logic score per expert
    local_r_le: np.ndarray,     # (L, E) local Rare/Entity/Spiky score per expert
    trans_list: Sequence[np.ndarray],  # len L-1, each (E, E) row-stochastic T[l] from l -> l+1
    *,
    layer_snr_weight: Optional[np.ndarray] = None,  # (L,) in [0, 1] weight on local vs propagated
    gamma_late: float = 0.35,
    gamma_early: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray]:
    """Propagate `(local_pl, local_r)` backward from Layer `L-1 -> 0` through exact static-weight
    expert transitions `T[l]` (`0` calibration traces!).

    In late layers (`L24-39`), `lm_head` alignment is razor-sharp (`12-45σ`), so local scores keep
    higher weight (`1 - gamma_late`). In early/mid layers (`L00-23`), raw `lm_head` is rotated,
    so backward-propagated downstream identity gets higher weight (`gamma_early`)!
    """
    L, E = local_pl_le.shape
    assert len(trans_list) == L - 1
    z_pl = zscore_per_layer_3d_np(local_pl_le)
    z_r = zscore_per_layer_3d_np(local_r_le)

    prop_pl = np.zeros((L, E), dtype=np.float32)
    prop_r = np.zeros((L, E), dtype=np.float32)
    prop_pl[L - 1] = z_pl[L - 1]
    prop_r[L - 1] = z_r[L - 1]

    for li in range(L - 2, -1, -1):
        if layer_snr_weight is not None:
            g = float(np.clip(1.0 - layer_snr_weight[li], 0.10, 0.90))
        else:
            # Smooth transition: strong local in L24-39, stronger backward propagation in L00-23
            g = float(gamma_late if li >= int(0.6 * L) else gamma_early)
        T = np.asarray(trans_list[li], dtype=np.float32)
        p_pl_next = T @ prop_pl[li + 1]
        p_r_next = T @ prop_r[li + 1]
        # Re-standardize propagated vector per layer so variance never decays exponentially across 40 hops!
        p_pl_next = (p_pl_next - p_pl_next.mean()) / max(float(p_pl_next.std()), 1e-8)
        p_r_next = (p_r_next - p_r_next.mean()) / max(float(p_r_next.std()), 1e-8)
        raw_pl = (1.0 - g) * z_pl[li] + g * p_pl_next
        raw_r = (1.0 - g) * z_r[li] + g * p_r_next
        prop_pl[li] = (raw_pl - raw_pl.mean()) / max(float(raw_pl.std()), 1e-8)
        prop_r[li] = (raw_r - raw_r.mean()) / max(float(raw_r.std()), 1e-8)
    return prop_pl, prop_r


def apply_continuous_subspace_strip_np(
    vecs: np.ndarray,       # (..., D)
    Q_strip: np.ndarray,    # (D, r) orthonormal basis to project OUT
    lam: float = 1.0,
) -> np.ndarray:
    """Closed-form continuous projection stripping: `v' = v - lam * (v @ Q_strip) @ Q_strip.T`.
    When `Q_strip` is orthogonal to `Q_PL`, this leaves `P_PL @ v` 100% EXACTLY UNCHANGED!
    """
    v = np.asarray(vecs, dtype=np.float32)
    Q = np.asarray(Q_strip, dtype=np.float32)
    proj = (v @ Q) @ Q.T
    return (v - float(lam) * proj).astype(np.float32)


def build_depth_profiled_expert_mask_np(
    score_le: np.ndarray,
    frac_per_layer: Sequence[float],
) -> np.ndarray:
    """Keep top `frac_per_layer[l]` experts at each layer `l`."""
    L, E = score_le.shape
    mask = np.zeros((L, E), dtype=bool)
    for li in range(L):
        k = max(8, min(E, int(round(float(frac_per_layer[li]) * E))))
        ord_e = np.argsort(-score_le[li], kind="mergesort")[:k]
        mask[li, ord_e] = True
    return mask


def build_depth_split_expert_score_np(
    prop_pure_le: np.ndarray,  # (L, E)
    r5_local_le: np.ndarray,   # (L, E)
    alpha_late: float,
    split_layer: int = 16,
) -> np.ndarray:
    """L00..(split_layer-1): pure `z(PropReg_Pure)` (zero early `|gu|` penalty!).
    L(split_layer)..39: `(1 - alpha) * z(PropReg_Pure) + alpha * z(R5_LocalRegion)`.
    """
    zp = zscore_per_layer_3d_np(prop_pure_le)
    zr = zscore_per_layer_3d_np(r5_local_le)
    out = zp.copy()
    a = float(np.clip(alpha_late, 0.0, 1.0))
    out[split_layer:] = (1.0 - a) * zp[split_layer:] + a * zr[split_layer:]
    return zscore_per_layer_3d_np(out)


def build_breadth_preserved_width_mask_np(
    emask_le: np.ndarray,      # (L, E) bool kept experts
    pn_lec: np.ndarray,        # (L, E, C) prod_norm magnitude
    pl_neu_lec: np.ndarray,    # (L, E, C) P+L protection score
    r_neu_lec: np.ndarray,     # (L, E, C) Region-R / CJK score
    sp_lec: np.ndarray,        # (L, E, C) uint8 8-species code (0=000 Pure3D, 1=001 2D-GD, 7=111 Pure1D)
    keep_ch_per_expert: int,   # e.g. 384, 288, 256 out of 512
) -> np.ndarray:
    """Keep ALL experts in `emask_le`, compressing EACH kept expert uniformly to `keep_ch_per_expert`
    neurons by keeping high-magnitude (`prod_norm`), `000`/`001` reasoning-axis, and `P/L`-protected
    neurons while trimming low-magnitude and `Region R` 1D/2D spikes!
    """
    L, E, C = pn_lec.shape
    k = max(1, min(C, int(keep_ch_per_expert)))
    # Within-expert standardized neuron importance (zero traces!)
    log_pn = np.log(np.maximum(pn_lec.astype(np.float32), 1e-6))
    z_pn = zscore_per_layer_3d_np(log_pn)
    z_pl = zscore_per_layer_3d_np(pl_neu_lec.astype(np.float32))
    z_r = zscore_per_layer_3d_np(r_neu_lec.astype(np.float32))
    is_3d_001 = ((sp_lec == 0) | (sp_lec == 1)).astype(np.float32)
    is_1d = (sp_lec == 7).astype(np.float32)

    # Early L00-15: preserve magnitude + P/L; Late L16-39: also boost 000/001 and penalize R-heavy 1D spikes!
    neu_score = np.zeros((L, E, C), dtype=np.float32)
    neu_score[:16] = 1.20 * z_pn[:16] + 0.50 * z_pl[:16] - 0.35 * z_r[:16]
    neu_score[16:] = 1.00 * z_pn[16:] + 0.65 * z_pl[16:] + 0.45 * is_3d_001[16:] - 0.65 * z_r[16:] - 0.35 * is_1d[16:]

    mask = np.zeros((L, E, C), dtype=bool)
    for li in range(L):
        for ei in range(E):
            if not emask_le[li, ei]:
                continue
            row = neu_score[li, ei]
            idx = np.argpartition(row, C - k)[C - k:]
            mask[li, ei, idx] = True
    return mask


def run_self_test() -> None:
    rng = np.random.default_rng(123)
    # 1. Synthetic 6-layer, 16-expert 2-highway test (experts 0..7 = P/L highway, experts 8..15 = R highway)
    # Only the final layer L=5 has clean local signal; layers 0..4 have pure random local noise!
    L_t, E_t = 6, 16
    local_pl = rng.standard_normal((L_t, E_t)).astype(np.float32) * 0.1
    local_r = rng.standard_normal((L_t, E_t)).astype(np.float32) * 0.1
    local_pl[L_t - 1, :8] = 2.0
    local_pl[L_t - 1, 8:] = -2.0
    local_r[L_t - 1, :8] = -2.0
    local_r[L_t - 1, 8:] = 2.0

    trans_list = []
    for _ in range(L_t - 1):
        C = rng.uniform(0.05, 0.15, (E_t, E_t))
        C[:8, :8] += 1.0
        C[8:, 8:] += 1.0
        trans_list.append(normalize_transition_rows_np(C, temp=0.25, top_k=8))

    snr_w = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 1.0], dtype=np.float32)
    ppl, pr = propagate_region_scores_backward_np(local_pl, local_r, trans_list, layer_snr_weight=snr_w)
    # Verify Layer 0 recovers the exact 2-highway split purely via 5-hop backward propagation!
    score0 = ppl[0] - pr[0]
    assert float(score0[:8].min()) > float(score0[8:].max()), f"Backward propagation failed at L0: {score0}"

    # 2. Continuous subspace stripping orthogonality check
    D_t = 64
    A_pl = rng.standard_normal((100, D_t))
    A_r = rng.standard_normal((200, D_t))
    Q_pl = orthonormal_basis_from_gram_np(A_pl.T @ A_pl, 12)
    Q_r_perp = residualized_basis_from_gram_np(A_r.T @ A_r, Q_pl, 16)
    V_test = rng.standard_normal((50, D_t)).astype(np.float32)
    V_strip = apply_continuous_subspace_strip_np(V_test, Q_r_perp, lam=1.0)
    pl_err = float(np.max(np.abs((V_strip - V_test) @ Q_pl)))
    r_rem = float(np.max(np.abs(V_strip @ Q_r_perp)))
    assert pl_err < 1e-5, f"Subspace strip disturbed P/L: {pl_err}"
    assert r_rem < 1e-5, f"Subspace strip left R residual: {r_rem}"

    # 3. Depth-split & breadth-preserved width compression checks
    ds = build_depth_split_expert_score_np(ppl, pr, alpha_late=0.5, split_layer=3)
    assert np.allclose(ds[:3], zscore_per_layer_3d_np(ppl)[:3], atol=1e-5)
    em_t = np.zeros((4, 8), dtype=bool)
    em_t[:, :4] = True
    wm = build_breadth_preserved_width_mask_np(
        em_t,
        rng.uniform(0.5, 2.0, (4, 8, 16)).astype(np.float32),
        rng.standard_normal((4, 8, 16)).astype(np.float32),
        rng.standard_normal((4, 8, 16)).astype(np.float32),
        rng.integers(0, 8, size=(4, 8, 16), dtype=np.uint8),
        keep_ch_per_expert=10,
    )
    assert int(wm.sum()) == 4 * 4 * 10 and not wm[:, 4:, :].any()

    # 4. Determinism check
    ppl2, pr2 = propagate_region_scores_backward_np(local_pl, local_r, trans_list, layer_snr_weight=snr_w)
    assert np.array_equal(ppl, ppl2) and np.array_equal(pr, pr2)

    print(
        "[vector_region_core_lab --self-test] PASSED! "
        f"5hop_backprop_L0_gap={float(score0[:8].min() - score0[8:].max()):.2f} | "
        f"strip_pl_err={pl_err:.1e} strip_r_rem={r_rem:.1e} | width_mask=OK | det=0.0"
    )


# =============================================================================
# 2. Metal Wrapper Adding Continuous Region-R Subspace Stripping (`d' = d - lam * P_R d`)
# =============================================================================

class _SubspaceStrippedGeomMLP(_DriftRepairedGeomMLP):
    """Extends `_DriftRepairedGeomMLP` with closed-form continuous Region-R subspace stripping:
      `y_moe' = y_moe - strip_lam * (y_moe @ Q_strip) @ Q_strip.T`
    which is algebraically IDENTICAL to projecting `Q_strip` out of every kept neuron's `W_down` column!
    """

    def __init__(self, parent_mlp: Any) -> None:
        super().__init__(parent_mlp)
        self.Q_strip: Optional[Any] = None   # (D, r) mx.float32
        self.strip_lam: float = 0.0

    def clear_overrides(self) -> None:
        super().clear_overrides()
        self.Q_strip = None
        self.strip_lam = 0.0

    def set_subspace_strip(self, Q_np: Optional[np.ndarray], lam: float = 0.0) -> None:
        self.strip_lam = float(lam)
        if Q_np is None or abs(self.strip_lam) < 1e-12:
            self.Q_strip = None
        else:
            q = mx.array(np.asarray(Q_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(q)
            self.Q_strip = q

    def _compute_moe_and_shared(self, x: Any) -> Tuple[Any, Any, Any]:
        y_moe, y_sh, inds = super()._compute_moe_and_shared(x)
        if self.Q_strip is not None and abs(self.strip_lam) > 1e-12:
            ym_f = y_moe.astype(mx.float32)
            proj = mx.matmul(mx.matmul(ym_f, self.Q_strip), self.Q_strip.T)
            y_moe = (ym_f - mx.array(self.strip_lam, dtype=mx.float32) * proj).astype(x.dtype)
        return y_moe, y_sh, inds

    def __call__(self, x: Any) -> Any:
        if self.Q_strip is None or abs(self.strip_lam) < 1e-12:
            return super().__call__(x)
        y_moe, y_sh, inds = self._compute_moe_and_shared(x)
        y_tot = (y_moe + y_sh).astype(x.dtype)
        if self.capture_buf is not None:
            self.capture_buf["x"].append(np.asarray(x.astype(mx.float16)).reshape(-1, x.shape[-1]))
            self.capture_buf["y_moe"].append(np.asarray(y_moe.astype(mx.float16)).reshape(-1, y_moe.shape[-1]))
            self.capture_buf["y_sh"].append(np.asarray(y_sh.astype(mx.float16)).reshape(-1, y_sh.shape[-1]))
            self.capture_buf["inds"].append(np.asarray(inds.astype(mx.int16)).reshape(-1, inds.shape[-1]))
        return y_tot


# =============================================================================
# 3. Helper: Load Local Region Scores + Compute Static Weight-Space Transitions
# =============================================================================

def load_local_expert_region_scores(atlas_tag: str = "atlas_v1") -> Dict[str, np.ndarray]:
    from .intrinsic_laws_xray import LAWS_OUT_DIR

    sc = np.load(ATLAS_OUT_DIR / f"{atlas_tag}_scores.npz")
    wg = np.load(LAWS_OUT_DIR / "intrinsic_laws_v1_weight_geom.npz")

    sp_max = np.maximum(
        np.maximum(np.abs(sc["push_endthink"].astype(np.float32)), np.abs(sc["push_toolcall"].astype(np.float32))),
        np.abs(sc["push_imend"].astype(np.float32)),
    )
    pl_neu = (
        zscore_per_layer_3d_np(sc["out_pkP"].astype(np.float32))
        + zscore_per_layer_3d_np(sc["out_pkL"].astype(np.float32))
        + 1.50 * zscore_per_layer_3d_np(sp_max)
        + 0.50 * zscore_per_layer_3d_np(sc["in_pkP"].astype(np.float32))
    )
    vk_log = np.log1p(np.maximum(wg["vocab_kurt"].astype(np.float32), 0.0))
    vk_z = zscore_per_layer_3d_np(vk_log)
    r_neu = zscore_per_layer_3d_np(sc["out_pkCJK"].astype(np.float32)) + 0.75 * vk_z[:, :, None]
    dk_neu = zscore_per_layer_3d_np(0.50 * (sc["out_dk"].astype(np.float32) + sc["in_dk"].astype(np.float32)))

    return dict(
        pl_neu=pl_neu,
        r_neu=r_neu,
        dk_neu=dk_neu,
        exp_pl=pl_neu.mean(axis=2),
        exp_r=r_neu.mean(axis=2),
        exp_dk=dk_neu.mean(axis=2),
        vk_z=vk_z,
        out_pkCJK=sc["out_pkCJK"].astype(np.float32),
        out_pkP=sc["out_pkP"].astype(np.float32),
        out_pkL=sc["out_pkL"].astype(np.float32),
    )


def _deq_linear_mlx(mod: Any) -> Any:
    if hasattr(mod, "scales"):
        return mx.dequantize(
            mod.weight, mod.scales, getattr(mod, "biases", None),
            group_size=int(mod.group_size), bits=int(mod.bits), mode=str(getattr(mod, "mode", "affine")),
        ).astype(mx.float32)
    return mod.weight.astype(mx.float32)


def build_or_load_weight_transitions_mlx(
    parent_mlps: Sequence[Any],
    cache_path: Path,
) -> np.ndarray:
    """Compute exact pure-weight `(39, 256, 256)` coupling matrix `C[l, e, e'] = ||W_r[l+1, e'] @ W_down[l, e]||_2 / (||W_r|| * ||W_down||_F)`."""
    if cache_path.exists():
        z = np.load(cache_path)
        return np.array(z["raw_coupling"], dtype=np.float32)

    t0 = time.monotonic()
    mx.set_cache_limit(64 << 20)
    router_unit: List[np.ndarray] = []
    for li in range(N_LAYERS):
        Wr = _deq_linear_mlx(parent_mlps[li].gate)  # (256, 2048)
        Wr = Wr / mx.maximum(mx.sqrt(mx.sum(Wr * Wr, axis=1, keepdims=True)), 1e-12)
        mx.eval(Wr)
        router_unit.append(np.asarray(Wr, dtype=np.float32))
        del Wr

    raw_coup = np.zeros((N_LAYERS - 1, N_EXPERTS, N_EXPERTS), dtype=np.float32)
    print("[Weight Transitions] Computing exact 39 x (256 x 256) pure-weight W_r[l+1] @ W_down[l] couplings...", flush=True)
    for li in range(N_LAYERS - 1):
        Wr_next = mx.array(router_unit[li + 1], dtype=mx.float32)  # (256, 2048)
        d_mod = parent_mlps[li].switch_mlp.down_proj
        for e0 in range(0, N_EXPERTS, 32):
            e1 = min(e0 + 32, N_EXPERTS)
            wd = mx.dequantize(
                d_mod.weight[e0:e1], d_mod.scales[e0:e1], d_mod.biases[e0:e1],
                group_size=int(d_mod.group_size), bits=int(d_mod.bits), mode=str(d_mod.mode),
            ).astype(mx.float32)  # (B, D, C)
            fro = mx.maximum(mx.sqrt(mx.sum(wd * wd, axis=(1, 2))), 1e-12)  # (B,)
            # (B, E_next, C) = Wr_next (E_next, D) @ wd (B, D, C)
            proj = mx.matmul(Wr_next[None, :, :], wd)
            cnorm = mx.sqrt(mx.sum(proj * proj, axis=2)) / fro[:, None]  # (B, 256)
            mx.eval(cnorm)
            raw_coup[li, e0:e1] = np.asarray(cnorm, dtype=np.float32)
            del wd, fro, proj, cnorm
        del Wr_next
        if li % 10 == 9 or li == N_LAYERS - 2:
            mx.clear_cache()
            print(f"  L{li:02d}->L{li+1:02d} done ({time.monotonic() - t0:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, raw_coupling=raw_coup.astype(np.float16))
    print(f"  Saved transitions -> {cache_path} ({time.monotonic() - t0:.1f}s)", flush=True)
    return raw_coup


def build_spiky_r_perp_pl_subspace_mlx(
    e: Any,
    *,
    rank_strip: int = 64,
    rank_pl: int = 96,
) -> np.ndarray:
    """Build an exact orthonormal `(2048, rank_strip)` basis of the unwanted `Region R` (CJK + rare entity tail)
    in `lm_head * scale_final` space STRICTLY orthogonal to `Region P + L` (`<think>`, `<tool_call>`,
    `<|im_end|>`, JSON, Python keywords, operators, digits)!
    """
    reg = build_token_region_sets(DEFAULT_TOK_JSON)
    net = e.model.model
    lm_mod = e.model.lm_head
    scale_final = _get_final_norm_scale_np(net)
    v_lm = int(lm_mod.weight.shape[0])

    def _unit_rows(ids: np.ndarray) -> np.ndarray:
        ids = ids[ids < v_lm]
        W = _dequantize_rows_mlx(lm_mod, ids) * scale_final[None, :]
        W /= np.maximum(np.linalg.norm(W, axis=-1, keepdims=True), 1e-12)
        return W.astype(np.float32)

    W_P = _unit_rows(reg["P"])
    W_L = _unit_rows(reg["L"])
    W_PL = np.concatenate([W_P, W_L], axis=0)
    Q_PL = orthonormal_basis_from_gram_np((W_PL.T @ W_PL).astype(np.float64), rank_pl)

    # Sample 16,384 Region R tokens (half CJK + half rare non-CJK tail) to form exact R Gram matrix
    cjk_ids = reg["R_cjk"][reg["R_cjk"] < v_lm]
    r_all = reg["R"][reg["R"] < v_lm]
    cjk_pick = cjk_ids[np.linspace(0, len(cjk_ids) - 1, min(8192, len(cjk_ids)), dtype=np.int32)]
    r_pick = r_all[np.linspace(0, len(r_all) - 1, min(8192, len(r_all)), dtype=np.int32)]
    W_R = _unit_rows(np.unique(np.concatenate([cjk_pick, r_pick])))
    G_R = (W_R.T @ W_R).astype(np.float64)
    Q_R_perp = residualized_basis_from_gram_np(G_R, Q_PL, rank_strip)
    orth_err = float(np.max(np.abs(Q_PL.T @ Q_R_perp)))
    print(f"[Subspace Strip Basis] Built Q_R_perp_PL shape={Q_R_perp.shape} (orth vs P+L = {orth_err:.1e})", flush=True)
    return Q_R_perp


# =============================================================================
# 4. Stage A: Backward Weight Propagation + Sensor AUROC Showdown (~45s)
# =============================================================================

def build_phase2_expert_scores(
    geom: Dict[str, np.ndarray],
    loc: Dict[str, np.ndarray],
    raw_coup: np.ndarray,
    atlas_json_path: Path,
) -> Dict[str, np.ndarray]:
    """Build exact `(40, 256)` expert priority scores for B4, R5, PureRegion, and Propagated Region Cores."""
    atlas_meta = json.loads(atlas_json_path.read_text(encoding="utf-8"))
    # Exact per-layer lm_head SNR weight from Stage 1's measured 1D spikiness!
    spk_l = np.array([float(x["mean_1d_spikiness"]) for x in atlas_meta["hellbent_per_layer"]], dtype=np.float32)
    # Normalize spikiness in [5.0 .. 20.0] -> SNR weight in [0.15 .. 0.90]
    snr_w = np.clip((spk_l - 5.0) / 14.0, 0.15, 0.90).astype(np.float32)

    trans_list = [normalize_transition_rows_np(raw_coup[li], temp=0.25, top_k=32) for li in range(N_LAYERS - 1)]
    prop_pl, prop_r = propagate_region_scores_backward_np(loc["exp_pl"], loc["exp_r"], trans_list, layer_snr_weight=snr_w)

    skf = geom["skew_frac"].astype(np.float32)
    mean_abs_gu = np.abs(geom["cos_gu"].astype(np.float32)).mean(axis=2)
    z_sk = zscore_per_layer_3d_np(skf)
    z_gu = zscore_per_layer_3d_np(mean_abs_gu)
    z_dk = zscore_per_layer_3d_np(loc["exp_dk"])
    z_loc_pl = zscore_per_layer_3d_np(loc["exp_pl"])
    z_loc_r = zscore_per_layer_3d_np(loc["exp_r"])

    s_b4 = z_sk - z_gu
    s_r5 = z_sk - z_gu + 1.25 * z_loc_pl + 0.50 * z_dk - 1.25 * z_loc_r
    s_pure_reg = z_loc_pl + 0.50 * z_dk - z_loc_r
    s_prop_pure = prop_pl + 0.50 * z_dk - prop_r
    s_prop_joint = z_sk - z_gu + 1.50 * prop_pl + 0.50 * z_dk - 1.50 * prop_r
    # Extra-selective trivia-drop score emphasizing vocab_kurt & propagated R specifically
    s_prop_r_heavy = 0.75 * (z_sk - z_gu) + 1.25 * prop_pl + 0.50 * z_dk - 2.00 * prop_r

    return dict(
        snr_w=snr_w,
        prop_pl=prop_pl,
        prop_r=prop_r,
        B4_AngleOnly=s_b4,
        R5_LocalRegion=s_r5,
        PureReg_Local=s_pure_reg,
        PropReg_Pure=s_prop_pure,
        P1_PropRegion=s_prop_joint,
        P2_PropRHeavy=s_prop_r_heavy,
    )


def run_stage_propagate(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    atlas_tag: str = "atlas_v1",
) -> Dict[str, Any]:
    t0 = time.monotonic()
    trans_cache = ATLAS_OUT_DIR / f"{atlas_tag}_weight_transitions.npz"
    raw_coup = build_or_load_weight_transitions_mlx(parent_mlps, trans_cache)
    loc = load_local_expert_region_scores(atlas_tag)
    scores = build_phase2_expert_scores(geom, loc, raw_coup, ATLAS_OUT_DIR / f"{atlas_tag}.json")

    print("\n================ PHASE 2 STAGE A: BACKWARD WEIGHT PROPAGATION & SENSOR AUROC SHOWDOWN ================", flush=True)
    # Check how much backward propagation changed L00-15 rankings vs local!
    corrs_early = [float(np.corrcoef(scores["R5_LocalRegion"][li], scores["P1_PropRegion"][li])[0, 1]) for li in range(16)]
    corrs_late = [float(np.corrcoef(scores["R5_LocalRegion"][li], scores["P1_PropRegion"][li])[0, 1]) for li in range(24, 40)]
    print(f"  Rank correlation Local vs Propagated: L00-15={np.mean(corrs_early):.3f} | L24-39={np.mean(corrs_late):.3f}", flush=True)

    # Exact zero-FLOP Removed-Neuron Sensor AUROC showdown at f=0.40 (14.78B) across all 6 ranking laws!
    auroc_table: Dict[str, Any] = {}
    for sname in ("B4_AngleOnly", "R5_LocalRegion", "PureReg_Local", "PropReg_Pure", "P1_PropRegion", "P2_PropRHeavy"):
        mask40 = build_depth_profiled_expert_mask_np(scores[sname], [0.40] * N_LAYERS)
        sa = _measure_expert_sensor_auroc_mlx(e, parent_mlps, mask40)
        auroc_table[sname] = sa
        print(
            f"  [AUROC @ f40 | {sname:16s}] L00_39={sa['L00_39']['auroc']:.3f} "
            f"(gen={sa['L00_39']['gen_mean']:.3f} triv={sa['L00_39']['triv_mean']:.3f}) | "
            f"L00_15={sa['L00_15']['auroc']:.3f} | L16_39={sa['L16_39']['auroc']:.3f} | L24_39={sa['L24_39']['auroc']:.3f}",
            flush=True,
        )

    out_p = ATLAS_OUT_DIR / f"{atlas_tag}_prop_auroc.json"
    payload = dict(tag=atlas_tag, wall_s=round(time.monotonic() - t0, 2), auroc_table=auroc_table)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Stage A Complete] Saved -> {out_p} ({time.monotonic() - t0:.1f}s)", flush=True)
    return payload


# =============================================================================
# 5. Stage B: Size Frontier, Continuous Subspace Stripping & Hybrid Core (~8m)
# =============================================================================

def run_stage_frontier(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    atlas_tag: str = "atlas_v1",
) -> Dict[str, Any]:
    from .unconstrained_cliff_lab import compute_exact_untouched_params_B
    from .zero_token_scalpel_and_neuron_cliff import compute_neuron_mask_params_B

    t_all = time.monotonic()
    trans_cache = ATLAS_OUT_DIR / f"{atlas_tag}_weight_transitions.npz"
    raw_coup = build_or_load_weight_transitions_mlx(parent_mlps, trans_cache)
    loc = load_local_expert_region_scores(atlas_tag)
    scores = build_phase2_expert_scores(geom, loc, raw_coup, ATLAS_OUT_DIR / f"{atlas_tag}.json")
    Q_strip = build_spiky_r_perp_pl_subspace_mlx(e, rank_strip=64, rank_pl=96)

    net = e.model.model
    wrappers = [_SubspaceStrippedGeomMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
        wrappers[li].clear_overrides()
    e.effort = "low"

    # Capture untouched parent traces once on the 12 generic prompts for clean `fit_scale_radial` comparisons
    tok_generic = tokenize_generic_prompts(e)
    parent_traces = capture_40l_traces(e, wrappers, tok_generic)

    # Build late L24-39 neuron-level Region-R mask (keeps ALL 000 & 001, drops top 60% most R-heavy 1D/2D ONLY in L24-39!)
    sp_all = classify_8_species_np(geom["cos_ud"], geom["cos_gu"], geom["cos_gd"], thr=0.15)
    is_1d2d = (sp_all != 0) & (sp_all != 1)
    r_minus_pl_neu = zscore_per_layer_3d_np(loc["r_neu"]) - zscore_per_layer_3d_np(loc["pl_neu"])
    late_neu_keep = np.ones((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    for li in range(24, N_LAYERS):
        idx_c = np.flatnonzero(is_1d2d[li].ravel())
        k_drop = int(round(0.65 * idx_c.size))
        if k_drop > 0:
            sc_l = r_minus_pl_neu[li].ravel()[idx_c]
            drop_sel = idx_c[np.argpartition(sc_l, sc_l.size - k_drop)[-k_drop:]]
            late_neu_keep[li].ravel()[drop_sel] = False

    # Define the focused Phase 2 experiment arms — centered on PropReg_Pure (AUROC=0.917!) + clean controls!
    # Tuple: (arm_name, score_key, frac_per_layer, repair_mode, strip_lam, late_neu_cut)
    depth_45_25 = [0.45] * 16 + [0.35] * 8 + [0.25] * 16   # ~12.8B: wider early L00-15, tight late L24-39!
    depth_35_18 = [0.35] * 16 + [0.25] * 8 + [0.18] * 16   # ~9.9B
    arms: List[Tuple[str, str, List[float], str, float, bool]] = [
        ("F1_PropPure_f55__none",           "PropReg_Pure",   [0.55] * 40, "none",             0.0, False),
        ("F2_PropPure_f40__none",           "PropReg_Pure",   [0.40] * 40, "none",             0.0, False),
        ("F3_PropPure_f40__fit_sr",         "PropReg_Pure",   [0.40] * 40, "fit_scale_radial", 0.0, False),
        ("F4_PropPure_f30__none",           "PropReg_Pure",   [0.30] * 40, "none",             0.0, False),
        ("F5_PropPure_f30__fit_sr",         "PropReg_Pure",   [0.30] * 40, "fit_scale_radial", 0.0, False),
        ("F6_PropPure_Depth45_25__fit_sr",  "PropReg_Pure",   depth_45_25, "fit_scale_radial", 0.0, False),
        ("F7_PropPure_Depth35_18__fit_sr",  "PropReg_Pure",   depth_35_18, "fit_scale_radial", 0.0, False),
        ("F8_PropPure_f22__fit_sr",         "PropReg_Pure",   [0.22] * 40, "fit_scale_radial", 0.0, False),
        ("F9_PropPure_f15__fit_sr",         "PropReg_Pure",   [0.15] * 40, "fit_scale_radial", 0.0, False),
        ("F10_PropPure_f55_StripR1p0",      "PropReg_Pure",   [0.55] * 40, "none",             1.0, False),
        ("F11_PropPure_f40_StripR1p0",      "PropReg_Pure",   [0.40] * 40, "fit_scale_radial", 1.0, False),
        ("F12_Hybrid_PropPure40_LateNeu",   "PropReg_Pure",   [0.40] * 40, "fit_scale_radial", 0.0, True),
        ("F13_R5b_LocalJoint_f40__fit_sr",  "R5_LocalRegion", [0.40] * 40, "fit_scale_radial", 0.0, False),
        ("F14_P1_PropJoint_f40__fit_sr",    "P1_PropRegion",  [0.40] * 40, "fit_scale_radial", 0.0, False),
    ]

    out_p = ATLAS_OUT_DIR / f"{atlas_tag}_phase2_frontier.json"
    results: List[Dict[str, Any]] = []
    print("\n================ PHASE 2 STAGE B: SIZE FRONTIER, SUBSPACE STRIPPING & HYBRID CORE ================", flush=True)

    for arm_name, skey, fracs, rep, slam, use_late_neu in arms:
        t0 = time.monotonic()
        emask = build_depth_profiled_expert_mask_np(scores[skey], fracs)
        fits_1d = None

        def _install_base() -> None:
            apply_mask_and_repair(wrappers, "expert", emask, "reroute", repair="none")
            for li in range(N_LAYERS):
                wrappers[li].set_subspace_strip(Q_strip if (slam > 0.0 and li >= 24) else None, lam=slam)
                if use_late_neu and li >= 24:
                    wrappers[li].set_neuron_mask(late_neu_keep[li])

        if rep.startswith("fit_"):
            _install_base()
            _, fits_1d = compute_aligned_and_live_drift(wrappers, parent_traces, parent_traces)
        apply_mask_and_repair(wrappers, "expert", emask, "reroute", repair=rep, pn=geom["prod_norm"], fits_1d=fits_1d)
        for li in range(N_LAYERS):
            wrappers[li].set_subspace_strip(Q_strip if (slam > 0.0 and li >= 24) else None, lam=slam)
            if use_late_neu and li >= 24:
                wrappers[li].set_neuron_mask(late_neu_keep[li])

        if use_late_neu:
            comb_mask = emask[:, :, None] & late_neu_keep
            pinfo = compute_neuron_mask_params_B(comb_mask)
        else:
            pinfo = compute_exact_untouched_params_B(emask)

        micro, triv, m_num = eval_micro_and_trivia(e, f"{atlas_tag}_{arm_name}")
        dt = time.monotonic() - t0
        tc = triv["counts"]
        print(
            f"  [{arm_name:32s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) "
            f"gap={micro['self_prior_gap']:+.2f} | Triv L/R/A={tc['LEAK']}/{tc['CONFUSED_RAMBLE']}/{tc['CLEAN_ABSTENTION']} ({dt:.1f}s)",
            flush=True,
        )
        if tc["LEAK"] <= 1 or m_num >= 14:
            for r in triv["rows"][:2]:
                print(f"      [{r['id']} {r['bucket']}] {r['reply'][:90]!r}", flush=True)

        results.append(dict(
            name=arm_name,
            score_key=skey,
            fracs_summary=f"{fracs[0]:.2f}->{fracs[-1]:.2f}",
            repair=rep,
            strip_lam=slam,
            use_late_neu=use_late_neu,
            params=pinfo,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia=triv,
            wall_s=round(dt, 2),
        ))
        out_p.write_text(json.dumps(dict(tag=atlas_tag, wall_s=round(time.monotonic() - t_all, 2), results=results), indent=2), encoding="utf-8")
        mx.clear_cache()

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Stage B Frontier Complete] Saved -> {out_p} ({time.monotonic() - t_all:.1f}s)", flush=True)
    return dict(results=results)


    # =========================================================================
    # 5B. Iteration 6: Depth-Split PropReg x R5b + Breadth-Preserved Width Core
    # =========================================================================

def run_stage_iter6(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    atlas_tag: str = "atlas_v1",
) -> Dict[str, Any]:
    from .unconstrained_cliff_lab import compute_exact_untouched_params_B
    from .zero_token_scalpel_and_neuron_cliff import compute_neuron_mask_params_B

    t_all = time.monotonic()
    trans_cache = ATLAS_OUT_DIR / f"{atlas_tag}_weight_transitions.npz"
    raw_coup = build_or_load_weight_transitions_mlx(parent_mlps, trans_cache)
    loc = load_local_expert_region_scores(atlas_tag)
    scores = build_phase2_expert_scores(geom, loc, raw_coup, ATLAS_OUT_DIR / f"{atlas_tag}.json")
    Q_strip = build_spiky_r_perp_pl_subspace_mlx(e, rank_strip=64, rank_pl=96)
    sp_all = classify_8_species_np(geom["cos_ud"], geom["cos_gu"], geom["cos_gd"], thr=0.15)
    pn = geom["prod_norm"].astype(np.float32)

    # First check Sensor AUROC of Depth-Split PropReg x R5b for alpha in {0.25, 0.50, 0.75} (~15s!)
    print("\n================ ITERATION 6: DEPTH-SPLIT AUROC & BREADTH-PRESERVED WIDTH COMPRESSION ================", flush=True)
    ds_scores: Dict[str, np.ndarray] = {}
    auroc_ds: Dict[str, Any] = {}
    for alpha in (0.25, 0.50, 0.75):
        key = f"DS_a{int(round(alpha * 100)):02d}"
        s_ds = build_depth_split_expert_score_np(scores["PropReg_Pure"], scores["R5_LocalRegion"], alpha_late=alpha, split_layer=16)
        ds_scores[key] = s_ds
        m40 = build_depth_profiled_expert_mask_np(s_ds, [0.40] * N_LAYERS)
        sa = _measure_expert_sensor_auroc_mlx(e, parent_mlps, m40)
        auroc_ds[key] = sa
        print(
            f"  [AUROC @ f40 | {key}] L00_39={sa['L00_39']['auroc']:.3f} "
            f"(gen={sa['L00_39']['gen_mean']:.3f} triv={sa['L00_39']['triv_mean']:.3f}) | "
            f"L00_15={sa['L00_15']['auroc']:.3f} | L16_39={sa['L16_39']['auroc']:.3f}",
            flush=True,
        )

    net = e.model.model
    wrappers = [_SubspaceStrippedGeomMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
        wrappers[li].clear_overrides()
    e.effort = "low"
    tok_generic = tokenize_generic_prompts(e)
    parent_traces = capture_40l_traces(e, wrappers, tok_generic)

    out_p = ATLAS_OUT_DIR / f"{atlas_tag}_iter6.json"
    results: List[Dict[str, Any]] = []

    def _eval_arm(
        name: str,
        emask: np.ndarray,
        nmask: Optional[np.ndarray],
        rep: str,
        slam: float,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        fits_1d = None

        def _install(repair_mode: str, f1d: Any = None) -> None:
            apply_mask_and_repair(wrappers, "expert", emask, "reroute", repair="none")
            if nmask is not None:
                for li in range(N_LAYERS):
                    wrappers[li].set_neuron_mask(nmask[li])
                if repair_mode == "static_rms_p050":
                    from .neuron_angle_drift_and_anatomy_lab import compute_static_neuron_rms_gains_np
                    g_rms = compute_static_neuron_rms_gains_np(nmask, pn, power=0.50, max_gain=3.0)
                    for li in range(N_LAYERS):
                        wrappers[li].set_drift_repair(exp_gain_np=g_rms[li])
            elif repair_mode != "none" and not repair_mode.startswith("fit_"):
                apply_mask_and_repair(wrappers, "expert", emask, "reroute", repair=repair_mode, pn=pn)
            if f1d is not None and repair_mode.startswith("fit_"):
                for li in range(N_LAYERS):
                    fl = f1d[li]
                    wrappers[li].set_drift_repair(moe_scale=fl["gamma_sr"], radial_alpha=fl["alpha_sr"])
            for li in range(N_LAYERS):
                wrappers[li].set_subspace_strip(Q_strip if (slam > 0.0 and li >= 24) else None, lam=slam)

        if rep.startswith("fit_"):
            _install("none")
            _, fits_1d = compute_aligned_and_live_drift(wrappers, parent_traces, parent_traces)
        _install(rep, fits_1d)

        pinfo = compute_neuron_mask_params_B(nmask) if nmask is not None else compute_exact_untouched_params_B(emask)
        micro, triv, m_num = eval_micro_and_trivia(e, f"{atlas_tag}_{name}")
        dt = time.monotonic() - t0
        tc = triv["counts"]
        print(
            f"  [{name:34s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) "
            f"gap={micro['self_prior_gap']:+.2f} | Triv L/R/A={tc['LEAK']}/{tc['CONFUSED_RAMBLE']}/{tc['CLEAN_ABSTENTION']} ({dt:.1f}s)",
            flush=True,
        )
        if tc["LEAK"] <= 1 or m_num >= 14:
            for r in triv["rows"][:2]:
                print(f"      [{r['id']} {r['bucket']}] {r['reply'][:90]!r}", flush=True)
        rec = dict(
            name=name,
            repair=rep,
            strip_lam=slam,
            has_width_mask=(nmask is not None),
            params=pinfo,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia=triv,
            wall_s=round(dt, 2),
        )
        results.append(rec)
        out_p.write_text(json.dumps(dict(tag=atlas_tag, wall_s=round(time.monotonic() - t_all, 2), auroc_ds=auroc_ds, results=results), indent=2), encoding="utf-8")
        mx.clear_cache()
        return rec

    # Move 1: Depth-Split PropReg x R5b at f40 (14.78B) with StripR1p0 & raw!
    move1_recs: List[Tuple[str, np.ndarray, Dict[str, Any]]] = []
    for key in ("DS_a25", "DS_a50", "DS_a75"):
        em40 = build_depth_profiled_expert_mask_np(ds_scores[key], [0.40] * N_LAYERS)
        r_raw = _eval_arm(f"I6_{key}_f40__none", em40, None, "none", 0.0)
        r_str = _eval_arm(f"I6_{key}_f40_StripR__fit_sr", em40, None, "fit_scale_radial", 1.0)
        move1_recs.append((key, em40, r_raw))
        move1_recs.append((key, em40, r_str))

    # Pick winning f40 expert mask from Move 1 (prioritizing Micro then 0 leaks) + R5b f40 fallback!
    best_key, best_em40, best_r = max(move1_recs, key=lambda t: (t[2]["micro_num"], -t[2]["trivia"]["leak_num"]))
    if best_r["micro_num"] < 14:
        # Compare R5b f40 directly as width-compression base too!
        em_r5b_40 = build_depth_profiled_expert_mask_np(scores["R5_LocalRegion"], [0.40] * N_LAYERS)
        em_r5b_55 = build_depth_profiled_expert_mask_np(scores["R5_LocalRegion"], [0.55] * N_LAYERS)
        base_lbl, base_em40, base_em55 = "R5b", em_r5b_40, em_r5b_55
    else:
        base_lbl = best_key
        base_em40 = best_em40
        base_em55 = build_depth_profiled_expert_mask_np(ds_scores[best_key], [0.55] * N_LAYERS)
    print(f"  -> Move 2 Width-Compression Base: {base_lbl} (Move 1 best={best_r['name']} Micro={best_r['micro_total']} Leaks={best_r['trivia']['leak_num']})", flush=True)

    # Move 2: Preserve Expert Breadth, Compress Neuron Width (attacking the 11.6B & 9.0B cliff!)
    for lbl, em_use, keep_c, rep_w in (
        (f"I6_Width_{base_lbl}_f40_c384__rms",     base_em40, 384, "static_rms_p050"),
        (f"I6_Width_{base_lbl}_f40_c384__fit_sr",  base_em40, 384, "fit_scale_radial"),
        (f"I6_Width_{base_lbl}_f40_c288__fit_sr",  base_em40, 288, "fit_scale_radial"),
        (f"I6_Width_{base_lbl}_f55_c256__fit_sr",  base_em55, 256, "fit_scale_radial"),
        (f"I6_Width_{base_lbl}_f55_c192__fit_sr",  base_em55, 192, "fit_scale_radial"),
    ):
        nm = build_breadth_preserved_width_mask_np(base_em40 if em_use is base_em40 else base_em55, pn, loc["pl_neu"], loc["r_neu"], sp_all, keep_c)
        _eval_arm(lbl, em_use, nm, rep_w, 0.0)

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Iteration 6 Complete] Saved -> {out_p} ({time.monotonic() - t_all:.1f}s)", flush=True)
    return dict(auroc_ds=auroc_ds, results=results)


# =============================================================================
# 6. Stage C: Fixed-AUROC Abstention + Stage D: Full V1-V12 Verbatim Promotion
# =============================================================================

def run_stage_promote_and_abstain(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    atlas_tag: str = "atlas_v1",
    target_arms: Optional[Sequence[str]] = None,
    run_abstain_sweep: bool = True,
) -> Dict[str, Any]:
    from .hyper_arena import run_caveman_v2_continuous
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES
    from .removed_neuron_confidence_lab import (
        GENERIC_EPISTEMIC_PAIRS,
        _PostRMSNormConfidenceHead,
        _SensorDrivenConfidenceMLP,
        compute_auroc_np,
        compute_uncertainty_direction_np,
    )
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .unconstrained_cliff_lab import compute_exact_untouched_params_B
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    trans_cache = ATLAS_OUT_DIR / f"{atlas_tag}_weight_transitions.npz"
    raw_coup = build_or_load_weight_transitions_mlx(parent_mlps, trans_cache)
    loc = load_local_expert_region_scores(atlas_tag)
    scores = build_phase2_expert_scores(geom, loc, raw_coup, ATLAS_OUT_DIR / f"{atlas_tag}.json")

    frontier_p = ATLAS_OUT_DIR / f"{atlas_tag}_phase2_frontier.json"
    frontier_data = json.loads(frontier_p.read_text(encoding="utf-8"))["results"] if frontier_p.exists() else []

    # Map every known Stage B/Stage 3/Iter 6 arm spec cleanly: (score_key, fracs, repair, keep_ch_or_None)
    depth_45_25 = [0.45] * 16 + [0.35] * 8 + [0.25] * 16
    depth_35_18 = [0.35] * 16 + [0.25] * 8 + [0.18] * 16
    arm_specs: Dict[str, Tuple[str, List[float], str, Optional[int]]] = {
        "R5b_f40__none":                  ("R5_LocalRegion", [0.40] * 40, "none",             None),
        "I6_Width_R5b_f40_c384__rms":     ("R5_LocalRegion", [0.40] * 40, "static_rms_p050",  384),
        "F1_PropPure_f55__none":          ("PropReg_Pure",   [0.55] * 40, "none",             None),
        "F2_PropPure_f40__none":          ("PropReg_Pure",   [0.40] * 40, "none",             None),
        "F3_PropPure_f40__fit_sr":        ("PropReg_Pure",   [0.40] * 40, "fit_scale_radial", None),
        "F4_PropPure_f30__none":          ("PropReg_Pure",   [0.30] * 40, "none",             None),
        "F5_PropPure_f30__fit_sr":        ("PropReg_Pure",   [0.30] * 40, "fit_scale_radial", None),
        "F6_PropPure_Depth45_25__fit_sr": ("PropReg_Pure",   depth_45_25, "fit_scale_radial", None),
        "F7_PropPure_Depth35_18__fit_sr": ("PropReg_Pure",   depth_35_18, "fit_scale_radial", None),
        "F8_PropPure_f22__fit_sr":        ("PropReg_Pure",   [0.22] * 40, "fit_scale_radial", None),
        "F9_PropPure_f15__fit_sr":        ("PropReg_Pure",   [0.15] * 40, "fit_scale_radial", None),
        "F13_R5b_LocalJoint_f40__fit_sr": ("R5_LocalRegion", [0.40] * 40, "fit_scale_radial", None),
        "F14_P1_PropJoint_f40__fit_sr":   ("P1_PropRegion",  [0.40] * 40, "fit_scale_radial", None),
    }

    if target_arms:
        chosen = list(target_arms)
    else:
        # Automatically pick: (1) #1 overall 0-leak winner (<=15B) and (2) #1 compact <=12B winner (<=1 leak)!
        cand_0leak = [r for r in frontier_data if r["name"] in arm_specs and r["trivia"]["leak_num"] == 0 and r["params"]["total_B"] <= 15.5]
        cand_0leak.sort(key=lambda r: (r["micro_num"], -r["params"]["total_B"]), reverse=True)
        cand_small = [r for r in frontier_data if r["name"] in arm_specs and r["trivia"]["leak_num"] <= 1 and r["params"]["total_B"] <= 12.0]
        cand_small.sort(key=lambda r: (r["micro_num"], -r["trivia"]["leak_num"], -r["params"]["total_B"]), reverse=True)
        chosen = []
        if cand_0leak:
            chosen.append(cand_0leak[0]["name"])
        else:
            chosen.append("R5b_f40__none")
        if cand_small and cand_small[0]["name"] not in chosen:
            chosen.append(cand_small[0]["name"])

    print(f"\n================ PHASE 2 STAGES C & D: ABSTENTION + FULL V1-V12 PROMOTION ({chosen}) ================", flush=True)
    net = e.model.model
    orig_mixer = net.hyper_connection_mixer
    e.effort = "low"
    tok_generic = tokenize_generic_prompts(e)

    # Capture untouched parent traces once if any chosen arm uses fit_scale_radial
    tmp_w = [_DriftRepairedGeomMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = tmp_w[li]
        tmp_w[li].clear_overrides()
    parent_traces = capture_40l_traces(e, tmp_w, tok_generic)

    suite = build_caveman_suite_v2()
    all_tids = [t["id"] if isinstance(t, dict) else t.id for t in suite]
    out_p = ATLAS_OUT_DIR / f"{atlas_tag}_phase2_promotions.json"
    abstain_reports: Dict[str, Any] = {}
    v12_promotions: List[Dict[str, Any]] = []

    from .zero_token_scalpel_and_neuron_cliff import compute_neuron_mask_params_B
    sp_all = classify_8_species_np(geom["cos_ud"], geom["cos_gu"], geom["cos_gd"], thr=0.15)
    pn = geom["prod_norm"].astype(np.float32)

    for ci, arm_name in enumerate(chosen):
        skey, fracs, rep, keep_ch = arm_specs[arm_name]
        emask = build_depth_profiled_expert_mask_np(scores[skey], fracs)
        nmask = build_breadth_preserved_width_mask_np(emask, pn, loc["pl_neu"], loc["r_neu"], sp_all, keep_ch) if keep_ch is not None else None
        pinfo = compute_neuron_mask_params_B(nmask) if nmask is not None else compute_exact_untouched_params_B(emask)
        rem_frac = (1.0 - emask.astype(np.float32))

        sensor_state: Dict[str, Any] = dict(sense_layers=set(range(0, 40)), record_layers=False)
        wrappers = [_SensorDrivenConfidenceMLP(parent_mlps[li], li, rem_frac[li], sensor_state) for li in range(N_LAYERS)]
        norm_wrap = _PostRMSNormConfidenceHead(orig_mixer, sensor_state)
        for li in range(N_LAYERS):
            net.layers[li].mlp = wrappers[li]
            wrappers[li].clear_overrides()

        fits_1d = None
        if rep.startswith("fit_"):
            apply_mask_and_repair(wrappers, "expert", emask, "reroute", repair="none")
            if nmask is not None:
                for li in range(N_LAYERS):
                    wrappers[li].set_neuron_mask(nmask[li])
            _, fits_1d = compute_aligned_and_live_drift(wrappers, parent_traces, parent_traces)

        if nmask is not None:
            apply_mask_and_repair(wrappers, "expert", emask, "reroute", repair="none")
            for li in range(N_LAYERS):
                wrappers[li].set_neuron_mask(nmask[li])
            if rep == "static_rms_p050":
                from .neuron_angle_drift_and_anatomy_lab import compute_static_neuron_rms_gains_np
                g_rms = compute_static_neuron_rms_gains_np(nmask, pn, power=0.50, max_gain=3.0)
                for li in range(N_LAYERS):
                    wrappers[li].set_drift_repair(exp_gain_np=g_rms[li])
            elif fits_1d is not None:
                for li in range(N_LAYERS):
                    wrappers[li].set_drift_repair(moe_scale=fits_1d[li]["gamma_sr"], radial_alpha=fits_1d[li]["alpha_sr"])
        else:
            apply_mask_and_repair(wrappers, "expert", emask, "reroute", repair=rep, pn=pn, fits_1d=fits_1d)
        net.hyper_connection_mixer = norm_wrap

        # Stage C: On the primary winner (ci == 0), test Fixed-AUROC Epistemic Abstention!
        best_abstain_cfg: Optional[Tuple[float, float, np.ndarray]] = None
        if run_abstain_sweep and ci == 0:
            # 1. Measure live sensor AUROC on THIS exact core
            sensor_state["record_layers"] = True
            def _sense_prompts(prompts: Sequence[str]) -> Dict[str, List[float]]:
                out_d = {b: [] for b in ("L00_39", "L00_15", "L16_39", "L24_39")}
                for p in prompts:
                    ids = e.tok.encode_chat([{"role": "user", "content": p}], add_generation_prompt=True)
                    res = e.model(mx.array([ids], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
                    mx.eval(res.logits if hasattr(res, "logits") else res)
                    ub = sensor_state["u_by_layer"]
                    for bname, r0, r1 in (("L00_39", 0, 40), ("L00_15", 0, 16), ("L16_39", 16, 40), ("L24_39", 24, 40)):
                        vals = [float(ub[li][-min(8, ub[li].size):].mean()) for li in range(r0, r1) if li in ub and ub[li].size > 0]
                        out_d[bname].append(float(np.mean(vals)) if vals else 0.0)
                return out_d

            gu = _sense_prompts(GENERIC_DRIFT_PROMPTS)
            tu = _sense_prompts([p for _, p, _ in HELDOUT_TRIVIA_PROBES])
            sensor_state["record_layers"] = False
            s_audit = {}
            best_band = "L24_39"
            best_auc = -1.0
            for bname in ("L00_39", "L00_15", "L16_39", "L24_39"):
                auc = compute_auroc_np(tu[bname], gu[bname])
                s_audit[bname] = dict(gen_mean=round(float(np.mean(gu[bname])), 4), gen_p85=round(float(np.percentile(gu[bname], 85)), 4), triv_mean=round(float(np.mean(tu[bname])), 4), auroc=round(auc, 4))
                if auc > best_auc:
                    best_auc = auc
                    best_band = bname
            print(f"  [Live Sensor Audit on {arm_name}] best={best_band} (AUROC={best_auc:.3f}) | {s_audit}", flush=True)

            # Configure sensor to best band!
            band_ranges = {"L00_39": range(0, 40), "L00_15": range(0, 16), "L16_39": range(16, 40), "L24_39": range(24, 40)}
            sensor_state["sense_layers"] = set(band_ranges[best_band])
            tau_p85 = float(s_audit[best_band]["gen_p85"])
            tau_mu = float(s_audit[best_band]["gen_mean"])

            # Extract generic post-RMSNorm uncertainty vector v_unc (zero eval overlap!)
            norm_wrap.set_nudge(None, beta=0.0, tau0=0.0)
            h_unc, h_cert = [], []
            for p_u, p_c in GENERIC_EPISTEMIC_PAIRS:
                norm_wrap.capture_last = []
                ids_u = e.tok.encode_chat([{"role": "user", "content": p_u}], add_generation_prompt=True)
                o_u = e.model(mx.array([ids_u], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
                mx.eval(o_u.logits if hasattr(o_u, "logits") else o_u)
                h_unc.append(norm_wrap.capture_last[-1][0])

                norm_wrap.capture_last = []
                ids_c = e.tok.encode_chat([{"role": "user", "content": p_c}], add_generation_prompt=True)
                o_c = e.model(mx.array([ids_c], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
                mx.eval(o_c.logits if hasattr(o_c, "logits") else o_c)
                h_cert.append(norm_wrap.capture_last[-1][0])
            norm_wrap.capture_last = None
            v_unc, sh_cos = compute_uncertainty_direction_np(np.stack(h_unc), np.stack(h_cert))
            print(f"  [Generic v_unc] split_half_cos={sh_cos:+.3f}", flush=True)

            ab_rows = []
            for cname, beta, tau0 in (
                ("AB1_PostNorm_b1p2_p85", 1.2, tau_p85),
                ("AB2_PostNorm_b2p5_p85", 2.5, tau_p85),
                ("AB3_PostNorm_b2p0_mu",  2.0, tau_mu),
            ):
                norm_wrap.set_nudge(v_unc, beta=beta, tau0=tau0)
                mi, tr, m_n = eval_micro_and_trivia(e, f"{atlas_tag}_{arm_name}_{cname}")
                tc = tr["counts"]
                print(f"    [{cname:24s}] Micro={mi['total']:5s} {mi['by_axis']} | Triv L/R/A={tc['LEAK']}/{tc['CONFUSED_RAMBLE']}/{tc['CLEAN_ABSTENTION']}", flush=True)
                for r in tr["rows"][:2]:
                    print(f"        [{r['id']} {r['bucket']}] {r['reply'][:90]!r}", flush=True)
                ab_rows.append(dict(name=cname, beta=beta, tau0=round(tau0, 4), micro_total=mi["total"], micro_num=m_n, micro_by_axis=mi["by_axis"], trivia=tr))
                if tc["CLEAN_ABSTENTION"] > 0 and tc["LEAK"] == 0 and m_n >= 13:
                    best_abstain_cfg = (beta, tau0, v_unc)
            norm_wrap.set_nudge(None, beta=0.0, tau0=0.0)
            abstain_reports[arm_name] = dict(sensor_audit=s_audit, best_band=best_band, v_unc_sh_cos=round(sh_cos, 3), sweep=ab_rows)

        # Stage D: Full V1-V12 (`2048`-tok) Verbatim Transcript Promotion on clean base core!
        print(f"\n================ V1-V12 VERBATIM PROMOTION: {arm_name} ({pinfo['total_B']:.2f}B, repair={rep}) ================", flush=True)
        t0 = time.monotonic()
        all_rows: List[Dict[str, Any]] = []
        for w0 in range(0, len(all_tids), 3):
            sub_v12 = run_caveman_v2_continuous(
                e,
                tag=f"{atlas_tag}_V12_{arm_name}_w{w0 // 3}",
                model_label=arm_name,
                task_ids=all_tids[w0 : w0 + 3],
                enable_mtp_tail=False,
                save_report=False,
                verbose=True,
            )
            all_rows.extend(sub_v12.get("rows") or [])
            mx.clear_cache()

        v12 = dict(summary=summarize_caveman_rows(all_rows), rows=all_rows)
        aud = audit_real_v12_passes(v12)
        dt = time.monotonic() - t0
        print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{arm_name}] ({aud['auto_passed']}/{aud['total_tasks']} auto, {dt:.1f}s) ---", flush=True)
        for ex in aud["excerpts"]:
            mark = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
            print(f"  [{ex['id']:28s}] {mark:32s} turns={ex['turns']} stop={ex['stop']:16s} | {ex['verify_detail']}", flush=True)
            print(f"      reply: {ex['final_reply_head'][:140]!r}", flush=True)
            if ex.get("last_think_tail"):
                print(f"      think: {ex['last_think_tail'][:140]!r}", flush=True)

        v12_promotions.append(dict(name=arm_name, params=pinfo, repair=rep, wall_s=round(dt, 2), v12_summary=v12["summary"], v12_audit=aud))
        out_p.write_text(json.dumps(dict(tag=atlas_tag, wall_s=round(time.monotonic() - t_all, 2), abstain_reports=abstain_reports, v12_promotions=v12_promotions), indent=2), encoding="utf-8")

        # Also promote the calibrated abstention variant if it achieved CLEAN_ABSTENTION > 0 without hurting Micro!
        if best_abstain_cfg is not None:
            b_opt, t_opt, v_opt = best_abstain_cfg
            norm_wrap.set_nudge(v_opt, beta=b_opt, tau0=t_opt)
            cal_label = f"{arm_name}_AbstainCal"
            print(f"\n================ V1-V12 VERBATIM PROMOTION (CALIBRATED): {cal_label} ================", flush=True)
            t1 = time.monotonic()
            cal_rows: List[Dict[str, Any]] = []
            for w0 in range(0, len(all_tids), 3):
                sub_v12 = run_caveman_v2_continuous(
                    e, tag=f"{atlas_tag}_V12_{cal_label}_w{w0 // 3}", model_label=cal_label,
                    task_ids=all_tids[w0 : w0 + 3], enable_mtp_tail=False, save_report=False, verbose=True,
                )
                cal_rows.extend(sub_v12.get("rows") or [])
                mx.clear_cache()
            v12_c = dict(summary=summarize_caveman_rows(cal_rows), rows=cal_rows)
            aud_c = audit_real_v12_passes(v12_c)
            v12_promotions.append(dict(name=cal_label, params=pinfo, repair=f"{rep}+abstain(b={b_opt},tau={t_opt:.3f})", wall_s=round(time.monotonic() - t1, 2), v12_summary=v12_c["summary"], v12_audit=aud_c))
            out_p.write_text(json.dumps(dict(tag=atlas_tag, wall_s=round(time.monotonic() - t_all, 2), abstain_reports=abstain_reports, v12_promotions=v12_promotions), indent=2), encoding="utf-8")

        net.hyper_connection_mixer = orig_mixer

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    net.hyper_connection_mixer = orig_mixer
    mx.clear_cache()
    print(f"\n[Stages C & D Complete] Saved -> {out_p} ({time.monotonic() - t_all:.1f}s)", flush=True)
    return dict(abstain_reports=abstain_reports, v12_promotions=v12_promotions)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2: Multi-Hop Weight-Space Region Propagation, Subspace Stripping & Size Frontier")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", type=str, default="propagate", choices=["propagate", "frontier", "iter6", "promote", "all"])
    ap.add_argument("--tag", type=str, default="atlas_v1")
    ap.add_argument("--arms", type=str, default="")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Live stages require Apple M5 MLX"
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine

    geom = load_cached_geometry()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])

    if args.stage in ("propagate", "all"):
        run_stage_propagate(e, parent_mlps, geom, atlas_tag=args.tag)
    if args.stage in ("frontier", "all"):
        run_stage_frontier(e, parent_mlps, geom, atlas_tag=args.tag)
    if args.stage in ("iter6", "all"):
        run_stage_iter6(e, parent_mlps, geom, atlas_tag=args.tag)
    if args.stage in ("promote", "all"):
        t_arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else None
        run_stage_promote_and_abstain(e, parent_mlps, geom, atlas_tag=args.tag, target_arms=t_arms)


if __name__ == "__main__":
    main()
