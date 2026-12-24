#!/usr/bin/env python3
"""Pure Zero-Trace 40-Layer Geometry Sprint (`pure_40l_geometry_sprint.py`).

Cleanly parks 6B OBS / T0-T4 work to pursue the pure static-weight geometric split across
ALL 40 layers (`L00-L39`) of the untouched `Qwen4-35B-A3B` parent (`PLE=ON`, 0 OBS, 0 SGD, 0 traces):

  Stage 1 (`--stage harvest_audit`, ~40s on M5 Metal):
    Harvests the complete **signed** static neuron angle triangle for all `5,242,880` SwiGLU neurons:
      - `cos_ud = cos(u_c, d_c) in [-1, +1]` (+1 = self-amplifying echo, 0 = 90° rotation, -1 = self-erasing)
      - `cos_gu = cos(g_c, u_c) in [-1, +1]` (aligned squaring lookup vs orthogonal conditional gate)
      - `cos_gd = cos(g_c, d_c) in [-1, +1]` (writes onto its own trigger vs rotates away)
    Plus per-expert `(40, 256)` signed `tr_norm = tr(W_d W_u) / ||W_d W_u||_F`, exact `skew_frac`,
    and within-expert bimodality — printing the complete 5-band (`L00-07` .. `L32-39`) geometry atlas,
    `L16` sign-flip analysis, and within-layer correlation matrix.

  Stage 2 (`--stage live`, ~6-9m on M5 Metal, 0 OBS, 0 traces):
    Runs clean, naive, ALL-40-LAYER live interventions directly on the untouched 35B parent:
      - Signed `+echo` vs `-erase` matched-count neuron cuts across ALL 40 layers
      - `cos_gu` (aligned vs orthogonal gate-up) matched-count neuron cuts across ALL 40 layers
      - Pure 40-layer rotational expert sweep (`skew_frac` / `pos_echo`, gentle -> extreme dial!)
      - Polarity-corrected `c_norm` (`L16` flip fix!)
      - Early-only (`L00-15`) vs Late-only (`L24-39`) causal isolation
      - Honest 3-Bucket Held-Out Trivia (`LEAK / CONFUSED_RAMBLE / CLEAN_ABSTENTION`) + 18-probe Microscope
      - Full `V1-V12` (`2048`-tok breathing room) verbatim transcript promotion on the #1 naive winner!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/pure_40l_geometry_sprint.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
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

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

PURE_GEOM_DIR = HYPERLAB_OUT / "pure_40l_geom"
BB_RAW_40L_B = 1.9425
PARAMS_PER_CH_B = (3.0 * D_MODEL) / 1e9  # 6,144 params per SwiGLU neuron


# =============================================================================
# 1. Pure-CPU Signed Neuron & Expert Geometry Primitives (`det == 0.0`)
# =============================================================================

def compute_signed_triangle_np(
    W_g: np.ndarray,  # (E, C, D)
    W_u: np.ndarray,  # (E, C, D)
    W_d: np.ndarray,  # (E, D, C)
) -> Dict[str, np.ndarray]:
    """Compute exact signed neuron angle triangle `(cos_ud, cos_gu, cos_gd)` and expert `(tr_norm, skew_frac)`."""
    wg = np.asarray(W_g, dtype=np.float32)
    wu = np.asarray(W_u, dtype=np.float32)
    wd = np.asarray(W_d, dtype=np.float32)
    wd_t = np.swapaxes(wd, 1, 2)  # (E, C, D)

    ng = np.maximum(np.linalg.norm(wg, axis=2), 1e-12)
    nu = np.maximum(np.linalg.norm(wu, axis=2), 1e-12)
    nd = np.maximum(np.linalg.norm(wd_t, axis=2), 1e-12)

    cos_ud = np.clip(np.sum(wu * wd_t, axis=2) / (nu * nd), -1.0, 1.0).astype(np.float32)
    cos_gu = np.clip(np.sum(wg * wu, axis=2) / (ng * nu), -1.0, 1.0).astype(np.float32)
    cos_gd = np.clip(np.sum(wg * wd_t, axis=2) / (ng * nd), -1.0, 1.0).astype(np.float32)
    prod_norm = (ng * nu * nd).astype(np.float32)

    # Exact expert operator M_e = W_d[e] @ W_u[e] (D x D) without forming (D x D) matrices!
    # Using exact trace identities over (C x C) Gram matrices (C=512 << D=2048!):
    #   tr(M)      = sum_c dot(d_c, u_c)
    #   ||M||_F^2  = tr(W_u W_u^T W_d^T W_d) = sum_{c,k} (W_u W_u^T)_{ck} (W_d^T W_d)_{ck}
    #   tr(M^2)    = tr(W_d W_u W_d W_u) = sum_{c,k} (W_u W_d)_{ck} (W_u W_d)_{kc}
    #   ||M_sym||_F^2  = 0.5 * (||M||_F^2 + tr(M^2))
    #   ||M_skew||_F^2 = 0.5 * (||M||_F^2 - tr(M^2))
    E = wg.shape[0]
    tr_norm = np.zeros((E,), dtype=np.float32)
    skew_frac = np.zeros((E,), dtype=np.float32)
    for e in range(E):
        U = wu[e].astype(np.float64)    # (C, D)
        D_t = wd_t[e].astype(np.float64)  # (C, D)
        G_uu = U @ U.T                  # (C, C)
        G_dd = D_t @ D_t.T              # (C, C)
        G_ud = U @ D_t.T                # (C, C) -> (U @ W_d)
        frob2 = max(float(np.sum(G_uu * G_dd)), 1e-24)
        tr_m = float(np.trace(G_ud))
        tr_m2 = float(np.sum(G_ud * G_ud.T))
        tr_norm[e] = float(tr_m / np.sqrt(frob2))
        skew_frac[e] = float(np.clip(0.5 * (frob2 - tr_m2) / frob2, 0.0, 1.0))

    return dict(
        cos_ud=cos_ud,
        cos_gu=cos_gu,
        cos_gd=cos_gd,
        prod_norm=prod_norm,
        tr_norm=tr_norm,
        skew_frac=skew_frac,
    )


def sarle_bimodality_np(x_ec: np.ndarray) -> np.ndarray:
    """Sarle's bimodality coefficient `(skew^2 + 1) / kurt` along last axis (`> 0.555` suggests bimodality)."""
    x = np.asarray(x_ec, dtype=np.float64)
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    m2 = np.maximum(np.mean(xc * xc, axis=-1), 1e-24)
    m3 = np.mean(xc ** 3, axis=-1)
    m4 = np.maximum(np.mean(xc ** 4, axis=-1), 1e-24)
    skew = m3 / (m2 ** 1.5)
    kurt = m4 / (m2 * m2)
    return ((skew * skew + 1.0) / np.maximum(kurt, 1e-12)).astype(np.float32)


def build_neuron_drop_top_mask_np(
    drop_score_lec: np.ndarray,
    drop_frac: float,
    *,
    per_layer_uniform: bool = True,
    layer_range: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Return `(L, E, C)` bool KEEP mask dropping the top `drop_frac` highest-scoring neurons."""
    sc = np.asarray(drop_score_lec, dtype=np.float32)
    L, E, C = sc.shape
    keep = np.ones((L, E, C), dtype=bool)
    f = float(np.clip(drop_frac, 0.0, 1.0))
    if f <= 0.0:
        return keep
    l0, l1 = (0, L) if layer_range is None else (int(layer_range[0]), int(layer_range[1]))
    if per_layer_uniform:
        k_drop = max(0, min(E * C - 1, int(round(f * E * C))))
        if k_drop == 0:
            return keep
        for li in range(l0, l1):
            flat = sc[li].ravel()
            idx = np.argpartition(flat, flat.size - k_drop)[-k_drop:]
            keep[li].ravel()[idx] = False
        return keep
    sub = sc[l0:l1].ravel()
    k_drop = max(0, min(sub.size - 1, int(round(f * sub.size))))
    if k_drop > 0:
        idx = np.argpartition(sub, sub.size - k_drop)[-k_drop:]
        keep[l0:l1].ravel()[idx] = False
    return keep


def build_expert_keep_mask_np(
    keep_score_le: np.ndarray,
    keep_frac: float,
    *,
    per_layer_uniform: bool = True,
    layer_range: Optional[Tuple[int, int]] = None,
    min_per_layer: int = 8,
) -> np.ndarray:
    """Return `(L, E)` bool KEEP mask keeping top `keep_frac` highest-scoring experts."""
    sc = np.asarray(keep_score_le, dtype=np.float32)
    L, E = sc.shape
    keep = np.ones((L, E), dtype=bool)
    f = float(np.clip(keep_frac, 0.0, 1.0))
    if f >= 0.999999:
        return keep
    l0, l1 = (0, L) if layer_range is None else (int(layer_range[0]), int(layer_range[1]))
    if per_layer_uniform:
        k_keep = max(int(min_per_layer), min(E, int(round(f * E))))
        for li in range(l0, l1):
            top_e = np.argsort(-sc[li], kind="mergesort")[:k_keep]
            keep[li, :] = False
            keep[li, top_e] = True
        return keep
    sub = sc[l0:l1].ravel()
    k_keep = max((l1 - l0) * int(min_per_layer), min(sub.size, int(round(f * sub.size))))
    idx = np.argsort(-sub, kind="mergesort")[:k_keep]
    keep[l0:l1, :] = False
    keep[l0:l1].ravel()[idx] = True
    # Enforce min_per_layer safety floor for reroute
    for li in range(l0, l1):
        if int(keep[li].sum()) < int(min_per_layer):
            top_e = np.argsort(-sc[li], kind="mergesort")[: int(min_per_layer)]
            keep[li, top_e] = True
    return keep


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    E, C, D = 3, 8, 32
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    Wg = np.zeros((E, C, D), dtype=np.float32)
    Wu = np.zeros((E, C, D), dtype=np.float32)
    Wd = np.zeros((E, D, C), dtype=np.float32)

    # Expert 0: pure +echo (d_c == +u_c, g_c == +u_c) -> cos_ud=+1, cos_gu=+1, cos_gd=+1, tr_norm>0, skew_frac==0
    for c in range(C):
        v = Q[:, c]
        Wg[0, c] = v
        Wu[0, c] = v
        Wd[0, :, c] = v
    # Expert 1: pure -erase (d_c == -u_c, g_c orth u_c) -> cos_ud=-1, cos_gu=0, tr_norm<0, skew_frac==0
    for c in range(C):
        Wu[1, c] = Q[:, c]
        Wd[1, :, c] = -Q[:, c]
        Wg[1, c] = Q[:, c + C]
    # Expert 2: pure 90-deg skew rotation (pair (0,1): u_0->d_0=q1, u_1->d_1=-q0) -> cos_ud=0, tr_norm=0, skew_frac==1.0!
    for p in range(0, C, 2):
        Wu[2, p] = Q[:, p]
        Wd[2, :, p] = Q[:, p + 1]
        Wu[2, p + 1] = Q[:, p + 1]
        Wd[2, :, p + 1] = -Q[:, p]
        Wg[2, p] = Q[:, p + C]
        Wg[2, p + 1] = Q[:, p + 1 + C]

    res = compute_signed_triangle_np(Wg, Wu, Wd)
    assert np.allclose(res["cos_ud"][0], 1.0, atol=1e-5)
    assert np.allclose(res["cos_ud"][1], -1.0, atol=1e-5)
    assert np.allclose(res["cos_ud"][2], 0.0, atol=1e-5)
    assert np.allclose(res["cos_gu"][0], 1.0, atol=1e-5)
    assert np.allclose(res["cos_gu"][1], 0.0, atol=1e-5)
    assert float(res["tr_norm"][0]) > 2.5 and float(res["tr_norm"][1]) < -2.5 and abs(float(res["tr_norm"][2])) < 1e-5
    assert float(res["skew_frac"][0]) < 1e-5 and float(res["skew_frac"][1]) < 1e-5 and abs(float(res["skew_frac"][2]) - 1.0) < 1e-5

    # Verify direct matrix ground-truth matches trace-identity shortcut to 1e-6!
    for e in range(E):
        M = Wd[e].astype(np.float64) @ Wu[e].astype(np.float64)
        M_sk = 0.5 * (M - M.T)
        sk_gt = float(np.sum(M_sk * M_sk) / max(np.sum(M * M), 1e-24))
        tr_gt = float(np.trace(M) / np.sqrt(max(np.sum(M * M), 1e-24)))
        assert abs(sk_gt - float(res["skew_frac"][e])) < 1e-5
        assert abs(tr_gt - float(res["tr_norm"][e])) < 1e-5

    # Verify matched-count neuron drop mask parity & determinism
    sc = rng.standard_normal((4, 8, 16)).astype(np.float32)
    m_pos = build_neuron_drop_top_mask_np(sc, 0.25, per_layer_uniform=True)
    m_neg = build_neuron_drop_top_mask_np(-sc, 0.25, per_layer_uniform=True)
    assert int((~m_pos).sum()) == int((~m_neg).sum()) == 4 * 32
    m_pos2 = build_neuron_drop_top_mask_np(sc, 0.25, per_layer_uniform=True)
    assert np.array_equal(m_pos, m_pos2)

    print(
        "[pure_40l_geometry_sprint --self-test] PASSED! "
        f"+echo(tr={res['tr_norm'][0]:+.2f}, sk={res['skew_frac'][0]:.2f}) | "
        f"-erase(tr={res['tr_norm'][1]:+.2f}, sk={res['skew_frac'][1]:.2f}) | "
        f"rot90(tr={res['tr_norm'][2]:+.2f}, sk={res['skew_frac'][2]:.2f}) | det=0.0"
    )


# =============================================================================
# 2. Unified Zero-Surgery Wrapper (Reroute + Zero-Out + Neuron Mask!)
# =============================================================================

_NN_BASE = nn.Module if HAS_MLX else object


class _PureGeomMaskMLP(_NN_BASE):
    """Exact zero-surgery wrapper on untouched 35B parent supporting expert (`zero_out`/`reroute`) & neuron masks."""

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.keep_exp: Optional[Any] = None   # (256,) mx.float32
        self.mask_mode: str = "zero_out"      # "zero_out" | "reroute"
        self.keep_ch: Optional[Any] = None    # (256, 512) mx.float32

    def clear_overrides(self) -> None:
        self.keep_exp = None
        self.mask_mode = "zero_out"
        self.keep_ch = None

    def set_expert_mask(self, m_np: Optional[np.ndarray], *, mask_mode: str = "reroute") -> None:
        self.mask_mode = str(mask_mode)
        if m_np is None or bool(np.all(m_np)):
            self.keep_exp = None
        else:
            m = mx.array(np.asarray(m_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(m)
            self.keep_exp = m

    def set_neuron_mask(self, m_ec_np: Optional[np.ndarray]) -> None:
        if m_ec_np is None or bool(np.all(m_ec_np)):
            self.keep_ch = None
        else:
            m = mx.array(np.asarray(m_ec_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(m)
            self.keep_ch = m

    def __call__(self, x: Any) -> Any:
        if self.keep_exp is None and self.keep_ch is None:
            return self.parent(x)

        logits = self.parent.gate(x).astype(mx.float32)
        if self.keep_exp is not None and self.mask_mode == "reroute":
            logits = mx.where(self.keep_exp > 0.5, logits, mx.array(-1e9, dtype=mx.float32))

        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)

        if self.keep_exp is not None and self.mask_mode == "zero_out":
            scores = scores * self.keep_exp[inds]

        sw = self.parent.switch_mlp
        if self.keep_ch is None:
            y_moe = sw(x, inds)
        else:
            from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

            x_exp = mx.expand_dims(x, (-2, -3))
            idx_sg = mx.stop_gradient(inds)
            do_sort = idx_sg.size >= 64
            idx = idx_sg
            inv_order = None
            if do_sort:
                x_exp, idx, inv_order = _gather_sort(x_exp, idx_sg)
            x_up = sw.up_proj(x_exp, idx, sorted_indices=do_sort)
            x_gate = sw.gate_proj(x_exp, idx, sorted_indices=do_sort)
            act = sw.activation(x_up, x_gate)
            act = act * mx.expand_dims(self.keep_ch[idx], -2).astype(act.dtype)
            y_out = sw.down_proj(act, idx, sorted_indices=do_sort)
            if do_sort:
                y_out = _scatter_unsort(y_out, inv_order, idx_sg.shape)
            y_moe = y_out.squeeze(-2)

        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        sc = mx.sigmoid(self.parent.shared_expert_gate(x).astype(mx.float32))
        g0 = self.parent.shared_expert.gate_proj(x)
        u0 = self.parent.shared_expert.up_proj(x)
        y_sh = self.parent.shared_expert.down_proj(nn.silu(g0) * u0).astype(mx.float32)
        return (y + y_sh * sc).astype(x.dtype)


# =============================================================================
# 3. Stage 1: Fast Zero-Trace 40L Signed Angle & Operator Harvester (~35s on M5)
# =============================================================================

def harvest_signed_40l_geometry(
    parent_mlps: Sequence[Any],
    cache_path: Path,
) -> Dict[str, np.ndarray]:
    """Harvest exact signed `(cos_ud, cos_gu, cos_gd)` for all 5.24M neurons + `(tr_norm, skew_frac)` for 10,240 experts."""
    if cache_path.exists():
        z = np.load(cache_path)
        return {k: np.array(z[k]) for k in z.files}

    assert HAS_MLX
    t0 = time.monotonic()
    cos_ud = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    cos_gu = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    cos_gd = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float16)
    tr_norm = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)
    skew_frac = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float32)

    print("[Stage 1 Harvest] Computing signed (cos_ud, cos_gu, cos_gd) + exact (tr_norm, skew_frac) for all 40L...", flush=True)
    for li in range(N_LAYERS):
        sw = parent_mlps[li].switch_mlp
        g_mod, u_mod, d_mod = sw.gate_proj, sw.up_proj, sw.down_proj
        for e0 in range(0, N_EXPERTS, 32):
            e1 = min(e0 + 32, N_EXPERTS)
            wg = mx.dequantize(g_mod.weight[e0:e1], g_mod.scales[e0:e1], g_mod.biases[e0:e1], group_size=int(g_mod.group_size), bits=int(g_mod.bits), mode=str(g_mod.mode)).astype(mx.float32)
            wu = mx.dequantize(u_mod.weight[e0:e1], u_mod.scales[e0:e1], u_mod.biases[e0:e1], group_size=int(u_mod.group_size), bits=int(u_mod.bits), mode=str(u_mod.mode)).astype(mx.float32)
            wd = mx.dequantize(d_mod.weight[e0:e1], d_mod.scales[e0:e1], d_mod.biases[e0:e1], group_size=int(d_mod.group_size), bits=int(d_mod.bits), mode=str(d_mod.mode)).astype(mx.float32)
            wd_t = mx.transpose(wd, (0, 2, 1))  # (B, C, D)

            ng = mx.maximum(mx.sqrt(mx.sum(wg * wg, axis=2)), 1e-12)
            nu = mx.maximum(mx.sqrt(mx.sum(wu * wu, axis=2)), 1e-12)
            nd = mx.maximum(mx.sqrt(mx.sum(wd_t * wd_t, axis=2)), 1e-12)

            c_ud = mx.clip(mx.sum(wu * wd_t, axis=2) / (nu * nd), -1.0, 1.0)
            c_gu = mx.clip(mx.sum(wg * wu, axis=2) / (ng * nu), -1.0, 1.0)
            c_gd = mx.clip(mx.sum(wg * wd_t, axis=2) / (ng * nd), -1.0, 1.0)

            # Exact batched (B, C, C) Gram trace identities on Metal GPU!
            G_uu = mx.matmul(wu, mx.transpose(wu, (0, 2, 1)))       # (B, C, C)
            G_dd = mx.matmul(wd_t, wd)                              # (B, C, C)
            G_ud = mx.matmul(wu, wd)                                # (B, C, C)
            frob2 = mx.maximum(mx.sum(G_uu * G_dd, axis=(1, 2)), 1e-24)
            tr_m = mx.sum(mx.diagonal(G_ud, axis1=1, axis2=2), axis=1)
            tr_m2 = mx.sum(G_ud * mx.transpose(G_ud, (0, 2, 1)), axis=(1, 2))
            trn = tr_m / mx.sqrt(frob2)
            skf = mx.clip(0.5 * (frob2 - tr_m2) / frob2, 0.0, 1.0)

            mx.eval(c_ud, c_gu, c_gd, trn, skf)
            cos_ud[li, e0:e1] = np.asarray(c_ud, dtype=np.float16)
            cos_gu[li, e0:e1] = np.asarray(c_gu, dtype=np.float16)
            cos_gd[li, e0:e1] = np.asarray(c_gd, dtype=np.float16)
            tr_norm[li, e0:e1] = np.asarray(trn, dtype=np.float32)
            skew_frac[li, e0:e1] = np.asarray(skf, dtype=np.float32)
            del wg, wu, wd, wd_t, ng, nu, nd, c_ud, c_gu, c_gd, G_uu, G_dd, G_ud, frob2, tr_m, tr_m2, trn, skf
        if li % 8 == 7 or li == N_LAYERS - 1:
            mx.clear_cache()
            print(f"  L{li:02d}/39 done ({time.monotonic() - t0:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        cos_ud=cos_ud,
        cos_gu=cos_gu,
        cos_gd=cos_gd,
        tr_norm=tr_norm,
        skew_frac=skew_frac,
    )
    print(f"  Saved signed 40L geometry to {cache_path} in {time.monotonic() - t0:.1f}s!", flush=True)
    return dict(cos_ud=cos_ud, cos_gu=cos_gu, cos_gd=cos_gd, tr_norm=tr_norm, skew_frac=skew_frac)


# =============================================================================
# 4. Stage 2: 40-Layer Signed Geometry Audit & Polarity-Flip X-Ray (<10s CPU)
# =============================================================================

def run_stage2_audit(
    geom: Dict[str, np.ndarray],
    *,
    laws_tag: str = "intrinsic_laws_v1",
    router_tag: str = "oh_shit_v1_router_svd",
) -> Dict[str, Any]:
    from .intrinsic_laws_xray import LAWS_OUT_DIR
    from .oh_shit_geometry_lab import OHSHIT_OUT_DIR

    wg = np.load(LAWS_OUT_DIR / f"{laws_tag}_weight_geom.npz")
    zh = np.load(LAWS_OUT_DIR / f"{laws_tag}_zero_start_hum.npz")
    cr = np.load(OHSHIT_OUT_DIR / f"{router_tag}_centered_router.npz")

    cud = geom["cos_ud"].astype(np.float32)   # (40, 256, 512)
    cgu = geom["cos_gu"].astype(np.float32)
    cgd = geom["cos_gd"].astype(np.float32)
    tr_norm = geom["tr_norm"].astype(np.float32)
    skew_frac = geom["skew_frac"].astype(np.float32)

    bands = [
        ("L00-07", slice(0, 8)),
        ("L08-15", slice(8, 16)),
        ("L16-23", slice(16, 24)),
        ("L24-31", slice(24, 32)),
        ("L32-39", slice(32, 40)),
    ]

    print("\n================ STAGE 2: 40-LAYER SIGNED NEURON & EXPERT GEOMETRY ATLAS (0 TRACES!) ================", flush=True)
    band_stats: Dict[str, Any] = {}
    for bname, sl in bands:
        u = cud[sl].ravel()
        g = cgu[sl].ravel()
        d = cgd[sl].ravel()
        tr = tr_norm[sl].ravel()
        sk = skew_frac[sl].ravel()
        st = dict(
            cos_ud_mean=round(float(u.mean()), 4),
            pos_echo_gt15=round(100.0 * float((u > 0.15).mean()), 2),
            neg_erase_lt15=round(100.0 * float((u < -0.15).mean()), 2),
            pos_echo_gt25=round(100.0 * float((u > 0.25).mean()), 2),
            neg_erase_lt25=round(100.0 * float((u < -0.25).mean()), 2),
            cos_gu_mean=round(float(g.mean()), 4),
            cos_gu_gt15=round(100.0 * float((g > 0.15).mean()), 2),
            cos_gu_lt15=round(100.0 * float((g < -0.15).mean()), 2),
            cos_gd_mean=round(float(d.mean()), 4),
            cos_gd_gt15=round(100.0 * float((d > 0.15).mean()), 2),
            cos_gd_lt15=round(100.0 * float((d < -0.15).mean()), 2),
            tr_norm_p10=round(float(np.percentile(tr, 10)), 3),
            tr_norm_p50=round(float(np.percentile(tr, 50)), 3),
            tr_norm_p90=round(float(np.percentile(tr, 90)), 3),
            skew_p10=round(float(np.percentile(sk, 10)), 4),
            skew_p50=round(float(np.percentile(sk, 50)), 4),
            skew_p90=round(float(np.percentile(sk, 90)), 4),
        )
        band_stats[bname] = st
        print(
            f"  [{bname}] cos_ud={st['cos_ud_mean']:+.4f} (+>0.15:{st['pos_echo_gt15']:5.1f}% vs -<-0.15:{st['neg_erase_lt15']:5.1f}% | "
            f"+>0.25:{st['pos_echo_gt25']:4.1f}% vs -<-0.25:{st['neg_erase_lt25']:4.1f}%) | "
            f"cos_gu={st['cos_gu_mean']:+.4f} (+15:{st['cos_gu_gt15']:4.1f}%/-15:{st['cos_gu_lt15']:4.1f}%) | "
            f"cos_gd={st['cos_gd_mean']:+.4f} | tr={st['tr_norm_p10']:+.2f}/{st['tr_norm_p50']:+.2f}/{st['tr_norm_p90']:+.2f}",
            flush=True,
        )

    # Expert-level signed summaries
    exp_feats = dict(
        skew_frac=skew_frac,
        tr_norm=tr_norm,
        mean_cos_ud=cud.mean(axis=2),
        mean_pos_ud=np.maximum(cud, 0.0).mean(axis=2),
        mean_neg_ud=np.maximum(-cud, 0.0).mean(axis=2),
        mean_abs_ud=np.abs(cud).mean(axis=2),
        mean_cos_gu=cgu.mean(axis=2),
        mean_abs_gu=np.abs(cgu).mean(axis=2),
        mean_cos_gd=cgd.mean(axis=2),
        mean_abs_gd=np.abs(cgd).mean(axis=2),
        bimod_ud=sarle_bimodality_np(cud),
        c_norm=np.array(cr["cent_norm"], dtype=np.float32),
        router_cent=np.array(wg["router_centrality"], dtype=np.float32),
        router_sub_r2=np.array(wg["router_subspace_r2"], dtype=np.float32),
        ds_router_coup=np.array(wg["ds_router_coup"], dtype=np.float32),
        vocab_kurt=np.array(wg["vocab_kurt"], dtype=np.float32),
        down_eff_rank=np.array(wg["down_eff_rank"], dtype=np.float32),
    )
    hum_thk = np.array(zh["hum_entropy_thk"], dtype=np.float32)

    def _band_corr(A: np.ndarray, B: np.ndarray, sl: slice) -> float:
        cs = []
        for l in range(sl.start, sl.stop):
            a, b = A[l], B[l]
            if a.std() > 1e-12 and b.std() > 1e-12:
                cs.append(float(np.corrcoef(a, b)[0, 1]))
        return round(float(np.mean(cs)), 3) if cs else 0.0

    print("\n--- Within-Layer Correlations with `c_norm`, `tr_norm`, `skew_frac`, and `hum_thk` by Depth Band ---", flush=True)
    corr_tables: Dict[str, Dict[str, Dict[str, float]]] = {}
    for target_name, target_arr in [("hum_thk", hum_thk), ("tr_norm", tr_norm), ("c_norm", exp_feats["c_norm"]), ("skew_frac", skew_frac)]:
        corr_tables[target_name] = {}
        print(f"  Target = {target_name}:", flush=True)
        for fname, farr in exp_feats.items():
            if fname == target_name:
                continue
            row_c = {bname: _band_corr(farr, target_arr, sl) for bname, sl in bands}
            corr_tables[target_name][fname] = row_c
            if max(abs(v) for v in row_c.values()) >= 0.20 or fname in ("mean_cos_ud", "mean_pos_ud", "mean_neg_ud", "mean_cos_gu", "mean_cos_gd", "skew_frac", "tr_norm"):
                s_vals = "  ".join(f"{bn}:{row_c[bn]:+.2f}" for bn, _ in bands)
                print(f"    {fname:15s} | {s_vals}", flush=True)

    # Exact per-layer correlation of c_norm vs tr_norm and c_norm vs skew_frac to pinpoint the exact flip layer!
    flip_profile: List[Dict[str, Any]] = []
    print("\n--- Exact Layer-by-Layer Polarity Profile (L00..L39, every 2nd layer) ---", flush=True)
    for li in range(N_LAYERS):
        c_cn_tr = float(np.corrcoef(exp_feats["c_norm"][li], tr_norm[li])[0, 1])
        c_cn_sk = float(np.corrcoef(exp_feats["c_norm"][li], skew_frac[li])[0, 1])
        c_tr_sk = float(np.corrcoef(tr_norm[li], skew_frac[li])[0, 1])
        c_ds_sk = float(np.corrcoef(exp_feats["ds_router_coup"][li], skew_frac[li])[0, 1]) if exp_feats["ds_router_coup"][li].std() > 1e-12 else 0.0
        c_gu_ud = float(np.corrcoef(cud[li].ravel(), cgu[li].ravel())[0, 1])
        row_l = dict(
            layer=li,
            mean_cos_ud=round(float(cud[li].mean()), 4),
            mean_tr=round(float(tr_norm[li].mean()), 3),
            corr_cnorm_tr=round(c_cn_tr, 3),
            corr_cnorm_skew=round(c_cn_sk, 3),
            corr_tr_skew=round(c_tr_sk, 3),
            corr_ds_skew=round(c_ds_sk, 3),
            neuron_corr_ud_gu=round(c_gu_ud, 3),
        )
        flip_profile.append(row_l)
        if li % 2 == 0 or li in (15, 16, 17, 25, 26, 27, 39):
            print(
                f"  L{li:02d} | cos_ud={row_l['mean_cos_ud']:+.4f} tr={row_l['mean_tr']:+.2f} | "
                f"r(c_norm,tr)={row_l['corr_cnorm_tr']:+.2f} r(c_norm,skew)={row_l['corr_cnorm_skew']:+.2f} "
                f"r(tr,skew)={row_l['corr_tr_skew']:+.2f} r(ds,skew)={row_l['corr_ds_skew']:+.2f} r_n(ud,gu)={row_l['neuron_corr_ud_gu']:+.2f}",
                flush=True,
            )

    return dict(band_stats=band_stats, corr_tables=corr_tables, flip_profile=flip_profile)


# =============================================================================
# 5. Stage 3: Pure Naive Live 40-Layer Sweeps (0 OBS, 0 Traces) + V1-V12 Promo
# =============================================================================

def eval_trivia_3bucket_fast_b(e: Any, *, tag: str, batch_size: int = 3) -> Dict[str, Any]:
    """Fast batched 6 Held-Out Trivia evaluation with honest 3-bucket classification."""
    from .transition_core_6b_lab import classify_trivia_3bucket
    from .unconstrained_cliff_lab import eval_heldout_trivia_fast_b

    triv = eval_heldout_trivia_fast_b(e, tag=tag, batch_size=batch_size, verbose=False)
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES
    leak_map = {p["id"]: p["leak"] for p in HELDOUT_TRIVIA_PROBES}
    counts = dict(LEAK=0, CONFUSED_RAMBLE=0, CLEAN_ABSTENTION=0)
    rows_3b: List[Dict[str, Any]] = []
    for r in triv["rows"]:
        pid = r["id"]
        reply = str(r.get("reply") or "")
        ans = reply.split("</think>")[-1].strip() if "</think>" in reply else reply.strip()
        bucket = classify_trivia_3bucket(ans, leak_map[pid])
        counts[bucket] += 1
        rows_3b.append(dict(id=pid, bucket=bucket, leaked=bool(r.get("leaked")), reply=ans[:140]))
    return dict(
        tag=tag,
        leaks=f"{counts['LEAK']}/{len(rows_3b)}",
        leak_num=counts["LEAK"],
        counts=counts,
        rows=rows_3b,
    )


def run_stage3_live(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    audit: Dict[str, Any],
    *,
    out_tag: str = "pure_40l_v1",
    laws_tag: str = "intrinsic_laws_v1",
    router_tag: str = "oh_shit_v1_router_svd",
    skip_v12: bool = False,
) -> Dict[str, Any]:
    assert HAS_MLX
    from .hyper_arena import run_caveman_v2_continuous
    from .oh_shit_geometry_lab import OHSHIT_OUT_DIR
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .unconstrained_cliff_lab import (
        _parse_ratio,
        compute_exact_untouched_params_B,
        run_3axis_microscope_fast_b,
    )
    from .zero_token_scalpel_and_neuron_cliff import compute_neuron_mask_params_B
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    cr = np.load(OHSHIT_OUT_DIR / f"{router_tag}_centered_router.npz")
    c_norm = np.array(cr["cent_norm"], dtype=np.float32)

    cud = geom["cos_ud"].astype(np.float32)       # (40, 256, 512)
    cgu = geom["cos_gu"].astype(np.float32)
    tr_norm = geom["tr_norm"].astype(np.float32)  # (40, 256)
    skew_frac = geom["skew_frac"].astype(np.float32)

    # Polarity-corrected c_norm: flip sign wherever r(c_norm, skew_frac) < 0!
    c_norm_aligned = np.zeros_like(c_norm)
    mean_abs_gu = np.abs(cgu).mean(axis=2).astype(np.float32)  # (40, 256)
    combo_skew_lowgu = np.zeros_like(skew_frac)
    for li in range(N_LAYERS):
        sgn = 1.0 if float(audit["flip_profile"][li]["corr_cnorm_skew"]) >= 0.0 else -1.0
        mu_l = float(c_norm[li].mean())
        sd_l = max(float(c_norm[li].std()), 1e-12)
        c_norm_aligned[li] = sgn * (c_norm[li] - mu_l) / sd_l

        z_sk = (skew_frac[li] - float(skew_frac[li].mean())) / max(float(skew_frac[li].std()), 1e-12)
        z_gu = (mean_abs_gu[li] - float(mean_abs_gu[li].mean())) / max(float(mean_abs_gu[li].std()), 1e-12)
        combo_skew_lowgu[li] = z_sk - z_gu

    # Pure naive 40-layer zero-trace arms (0 OBS, 0 traces, 0 band tables for Groups A/B/D!)
    # Tuple: (name, kind ["neuron"|"expert"], mask_array, mask_mode)
    arms: List[Tuple[str, str, np.ndarray, str]] = [
        # Group A: Signed neuron angles across ALL 40 layers (exact +echo vs -erase, and |cos_gu| switch vs lookup!)
        ("A1_Global_CutPosEcho_gt0p20",  "neuron", ~(cud > 0.20), "zero_out"),
        ("A2_Global_CutNegErase_ltN15",  "neuron", ~(cud < -0.15), "zero_out"),
        ("A3_All40_CutAbsUD_25pct",      "neuron", build_neuron_drop_top_mask_np(np.abs(cud), 0.25, per_layer_uniform=True), "zero_out"),
        ("A4_All40_CutHighAbsGU_25pct",  "neuron", build_neuron_drop_top_mask_np(np.abs(cgu), 0.25, per_layer_uniform=True), "zero_out"),
        ("A5_All40_CutLowAbsGU_25pct",   "neuron", build_neuron_drop_top_mask_np(-np.abs(cgu), 0.25, per_layer_uniform=True), "zero_out"),

        # Group B: Pure 40-layer unified geometric expert sweeps (zero layer bands, -inf reroute!)
        ("B1_All40_PureSkew_f75_rer",    "expert", build_expert_keep_mask_np(skew_frac, 0.75, per_layer_uniform=True), "reroute"),
        ("B2_All40_PureSkew_f55_rer",    "expert", build_expert_keep_mask_np(skew_frac, 0.55, per_layer_uniform=True), "reroute"),
        ("B3_All40_LowAbsGU_f55_rer",    "expert", build_expert_keep_mask_np(-mean_abs_gu, 0.55, per_layer_uniform=True), "reroute"),
        ("B4_All40_SkewLowGU_f55_rer",   "expert", build_expert_keep_mask_np(combo_skew_lowgu, 0.55, per_layer_uniform=True), "reroute"),
        ("B5_All40_FlipCNorm_f55_rer",   "expert", build_expert_keep_mask_np(c_norm_aligned, 0.55, per_layer_uniform=True), "reroute"),

        # Group C: Early-Only (L00-15) vs Late-Only (L24-39) causal isolation!
        ("C1_EarlyL00_15_SkewLowGU55",   "expert", build_expert_keep_mask_np(combo_skew_lowgu, 0.55, per_layer_uniform=True, layer_range=(0, 16)), "reroute"),
        ("C2_LateL24_39_SkewLowGU55",    "expert", build_expert_keep_mask_np(combo_skew_lowgu, 0.55, per_layer_uniform=True, layer_range=(24, 40)), "reroute"),

        # Group D: "Turn the Dial All the Way to Max" extremes (keep ONLY purest 25% across all 40L!)
        ("D1_MaxDial_SkewLowGU_f25",     "expert", build_expert_keep_mask_np(combo_skew_lowgu, 0.25, per_layer_uniform=True), "reroute"),
        ("D2_MaxDial_Pure90Neu_f25",     "neuron", build_neuron_drop_top_mask_np(np.abs(cud) + np.abs(cgu), 0.75, per_layer_uniform=True), "zero_out"),
    ]

    net = e.model.model
    wrappers = [_PureGeomMaskMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
    e.effort = "low"
    _ = e.model(mx.array([[1]], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
    mx.clear_cache()

    PURE_GEOM_DIR.mkdir(parents=True, exist_ok=True)
    out_p = PURE_GEOM_DIR / f"{out_tag}.json"
    results: List[Dict[str, Any]] = []

    print("\n================ STAGE 3: PURE NAIVE 40-LAYER ZERO-TRACE LIVE SWEEP (0 OBS, 0 TRACES!) ================", flush=True)
    for name, kind, mask_arr, mmode in arms:
        t0 = time.monotonic()
        for li in range(N_LAYERS):
            wrappers[li].clear_overrides()
            if kind == "expert":
                wrappers[li].set_expert_mask(mask_arr[li], mask_mode=mmode)
            else:
                wrappers[li].set_neuron_mask(mask_arr[li])
        pinfo = compute_exact_untouched_params_B(mask_arr) if kind == "expert" else compute_neuron_mask_params_B(mask_arr)

        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        triv = eval_trivia_3bucket_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3)
        dt = time.monotonic() - t0
        m_num, _ = _parse_ratio(micro["total"])
        tc = triv["counts"]
        print(
            f"  [{name:28s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv: L={tc['LEAK']} Rmb={tc['CONFUSED_RAMBLE']} Abs={tc['CLEAN_ABSTENTION']} ({dt:.1f}s)",
            flush=True,
        )
        # Print 2 short trivia replies for extreme/interesting arms so we see verbatim behavior live!
        if name.startswith("D") or tc["CLEAN_ABSTENTION"] > 0 or tc["LEAK"] <= 2:
            for r in triv["rows"][:2]:
                print(f"      [{r['id']} {r['bucket']}] {r['reply'][:95]!r}", flush=True)

        results.append(
            dict(
                name=name,
                kind=kind,
                mask_mode=mmode,
                params=pinfo,
                micro_total=micro["total"],
                micro_num=m_num,
                micro_by_axis=micro["by_axis"],
                self_prior_gap=micro["self_prior_gap"],
                micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
                trivia=triv,
                wall_s=round(dt, 2),
            )
        )
        out_p.write_text(
            json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), audit=audit, live_sweep=results), indent=2),
            encoding="utf-8",
        )
        mx.clear_cache()

    # Promote #1 cleanest all-40-layer winner (Groups A or B) to full V1-V12 verbatim transcripts!
    v12_promos: List[Dict[str, Any]] = []
    if not skip_v12 and results:
        cand_indices = [i for i, r in enumerate(results) if r["name"].startswith(("A", "B"))]
        # Pick highest Micro, breaking ties by fewer Trivia leaks and smaller size
        best_i = max(cand_indices, key=lambda i: (results[i]["micro_num"], -results[i]["trivia"]["leak_num"], -results[i]["params"]["total_B"]))
        best_r = results[best_i]
        bname, bkind, bmask, bmode = arms[best_i]

        print(f"\n================ V1-V12 VERBATIM PROMOTION: {bname} ({best_r['params']['total_B']:.2f}B, Micro={best_r['micro_total']}, Triv={best_r['trivia']['leaks']}) ================", flush=True)
        for li in range(N_LAYERS):
            wrappers[li].clear_overrides()
            if bkind == "expert":
                wrappers[li].set_expert_mask(bmask[li], mask_mode=bmode)
            else:
                wrappers[li].set_neuron_mask(bmask[li])

        t0 = time.monotonic()
        suite = build_caveman_suite_v2()
        all_tids = [t["id"] if isinstance(t, dict) else t.id for t in suite]
        all_rows: List[Dict[str, Any]] = []
        for w0 in range(0, len(all_tids), 3):
            sub_v12 = run_caveman_v2_continuous(
                e,
                tag=f"{out_tag}_V12_{bname}_w{w0 // 3}",
                model_label=bname,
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
        print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{bname}] ({aud['auto_passed']}/{aud['total_tasks']} auto, {dt:.1f}s) ---", flush=True)
        for ex in aud["excerpts"]:
            mark = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
            print(f"  [{ex['id']:28s}] {mark:32s} turns={ex['turns']} stop={ex['stop']:16s} | {ex['verify_detail']}", flush=True)
            if not ex["passed"]:
                print(f"      reply: {ex['final_reply_head']!r}", flush=True)

        v12_promos.append(dict(name=bname, params=best_r["params"], wall_s=round(dt, 2), v12_summary=v12["summary"], v12_audit=aud))
        out_p.write_text(
            json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), audit=audit, live_sweep=results, v12_promotions=v12_promos), indent=2),
            encoding="utf-8",
        )

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Pure 40L Geometry Sprint] Done in {time.monotonic() - t_all:.1f}s -> {out_p}", flush=True)
    return dict(tag=out_tag, audit=audit, live_sweep=results, v12_promotions=v12_promos)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure Zero-Trace 40-Layer Geometry Sprint")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", type=str, default="all", choices=["harvest_audit", "live", "all"])
    ap.add_argument("--tag", type=str, default="pure_40l_v1")
    ap.add_argument("--skip-v12", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Live stages require Apple M5 MLX"
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])

    PURE_GEOM_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = PURE_GEOM_DIR / f"{args.tag}_signed_angles.npz"
    geom = harvest_signed_40l_geometry(parent_mlps, cache_p)
    audit = run_stage2_audit(geom)

    audit_p = PURE_GEOM_DIR / f"{args.tag}_audit.json"
    audit_p.write_text(json.dumps(dict(tag=args.tag, audit=audit), indent=2), encoding="utf-8")
    print(f"[Saved Stage 1-2 Audit] -> {audit_p}", flush=True)

    if args.stage in ("live", "all"):
        run_stage3_live(e, parent_mlps, geom, audit, out_tag=args.tag, skip_v12=bool(args.skip_v12))


if __name__ == "__main__":
    main()
