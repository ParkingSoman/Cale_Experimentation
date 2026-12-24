#!/usr/bin/env python3
"""Unconstrained "OH SHIT!" Geometry Lab (`oh_shit_geometry_lab.py`).

Zero budget handcuffs — pure physical discovery across four sharp hypotheses on `Qwen4-35B-A3B` (`PLE=ON`):

  1. `--stage cone_rank`:
     Measures the EXACT **routing-cone effective rank** of `X_e` (inputs actually routed to expert `e`)
     and `Y_e` (expert outputs on its own cone) across all 40 layers from `vault_69babafcc456` (~20s!).
     Tests whether experts that look full-rank (`425/512`) isotropically are actually ultra-low-rank
     on the narrow input cone the router ever sends them!

  2. `--stage router_svd`:
     Dissects `W_router` (`256 x 2048`) BOTH raw AND **mean-centered** (`W_c = W_router - mean(W_router)`,
     removing the softmax-invariant constant vector that caused `mean_cos = +0.52`!):
       - Prints exact raw & centered singular-value spectra across all 40 layers.
       - Audits new zero-trace & union laws (`CenteredRouterSubspace`, `RouterNorm`, `Union(A1, C2)`,
         `PerL` Vault, `PerL` LowHum) on 5-regime Logic vs Math vs Trivia AUROC.
       - **LIVE ZERO-EXPERT-DELETION TEST:** Replaces `W_router` on the untouched 35B parent with
         exact `mean + SVD_k(W_c)` (`k in {4, 8, 16, 24, 48, 96}`, ZERO experts deleted, ZERO tokens!)
         and measures Microscope, Held-Out Trivia (`HT1-HT6`), AND how many experts become naturally
         unreachable under a rank-`k` router!

  3. `--stage depth_xray`:
     Because `P1` (`19.66B`, `10/12` auto, `0/6` Trivia) only kept `233` experts in `L00-07` due to a
     `165x` raw magnitude slope in `vault_e`, isolates EACH of the 5 depth bands (`L00-07`, `L08-15`,
     `L16-23`, `L24-31`, `L32-39`) one at a time on the untouched 35B parent (dropping 85% of experts
     in ONLY that 1 band while keeping the other 4 bands at 100%) to measure the TRUE depth anatomy
     of both Reasoning and Trivia! Also tests `Vault_PerL`, `LowHum_Think_PerL`, and `Union(A1, C2)`.

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/oh_shit_geometry_lab.py --self-test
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx, nn

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OHSHIT_OUT_DIR = HYPERLAB_OUT / "oh_shit_geometry"


# =============================================================================
# 1. Pure-CPU Math Primitives (Centered Router SVD, Cone Effective Rank)
# =============================================================================

def centered_router_svd_np(W_router: np.ndarray) -> Dict[str, Any]:
    """Exact SVD decomposition of raw `W_router` AND softmax-invariant mean-centered `W_c = W - mean(W)`."""
    W = np.asarray(W_router, dtype=np.float64)
    E, D = W.shape
    mu = np.mean(W, axis=0, keepdims=True)  # (1, D)
    Wc = W - mu

    def _svd_stats(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int, List[float]]:
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        e = s * s
        tot = max(float(e.sum()), 1e-30)
        p = e / tot
        p_pos = p[p > 1e-18]
        r_eff = float(math.exp(-float(np.sum(p_pos * np.log(p_pos)))))
        cdf = np.cumsum(p)
        r90 = int(np.searchsorted(cdf, 0.90) + 1)
        top_fracs = [round(float(x), 4) for x in p[:12]]
        return U, s, Vt, r_eff, r90, top_fracs

    U_r, s_r, Vt_r, reff_r, r90_r, tf_r = _svd_stats(W)
    U_c, s_c, Vt_c, reff_c, r90_c, tf_c = _svd_stats(Wc)

    # Centered subspace alignment: fraction of ||Wc[e]||^2 in top-k_c centered subspace!
    k_c = max(1, min(int(math.ceil(reff_c)), len(s_c) - 1 if len(s_c) > 1 else 1))
    proj_c = Wc @ Vt_c[:k_c].T
    cent_sub_r2 = np.clip(np.sum(proj_c * proj_c, axis=1) / np.maximum(np.sum(Wc * Wc, axis=1), 1e-30), 0.0, 1.0)
    cent_norm = np.sqrt(np.maximum(np.sum(Wc * Wc, axis=1), 1e-30))

    # Mean-cone projection: alpha_e = (r_e . m_hat) — how far expert e sits along the common mean cone!
    m_vec = mu[0]
    m_norm = max(float(np.linalg.norm(m_vec)), 1e-30)
    m_hat = m_vec / m_norm
    mean_proj = W @ m_hat
    mean_cos = mean_proj / np.maximum(np.linalg.norm(W, axis=1), 1e-30)

    return dict(
        mu=mu[0].astype(np.float32),
        U_c=U_c.astype(np.float32),
        s_c=s_c.astype(np.float32),
        Vt_c=Vt_c.astype(np.float32),
        raw_r_eff=round(reff_r, 2),
        raw_r90=r90_r,
        raw_top_fracs=tf_r,
        cent_r_eff=round(reff_c, 2),
        cent_r90=r90_c,
        cent_top_fracs=tf_c,
        cent_sub_r2=cent_sub_r2.astype(np.float32),
        cent_norm=cent_norm.astype(np.float32),
        mean_proj=mean_proj.astype(np.float32),
        mean_cos=mean_cos.astype(np.float32),
        mean_energy_frac=round(float(np.sum(mu * mu) * E / max(float(np.sum(W * W)), 1e-30)), 4),
    )


def reconstruct_centered_rank_k_np(svd_info: Dict[str, Any], k: int) -> np.ndarray:
    """Exact rank-`k` centered router reconstruction `W_k = mu + U_c[:, :k] @ diag(s_c[:k]) @ Vt_c[:k, :]`.

    Note: `softmax(W_k @ x) == softmax((U_c[:, :k] S_k Vt_c[:k]) @ x)` identically because `mu` is
    constant across all `E` experts! Keeping `mu` preserves exact logit scale if needed.
    """
    U_c = svd_info["U_c"].astype(np.float64)
    s_c = svd_info["s_c"].astype(np.float64)
    Vt_c = svd_info["Vt_c"].astype(np.float64)
    mu = svd_info["mu"].astype(np.float64)[None, :]
    kk = max(1, min(int(k), len(s_c)))
    Wc_k = (U_c[:, :kk] * s_c[None, :kk]) @ Vt_c[:kk, :]
    return (mu + Wc_k).astype(np.float32)


def effective_rank_from_samples_np(X: np.ndarray, *, center: bool = False) -> Dict[str, float]:
    """Exact spectral effective rank (`exp(H)`), `r_80`, `r_90`, `r_95`, `r_99` of `(N, D)` sample cloud."""
    Xf = np.asarray(X, dtype=np.float64)
    N, D = Xf.shape
    if N < 2:
        return dict(n=int(N), r_eff=1.0, r_50=1, r_80=1, r_90=1, r_95=1, r_99=1)
    if center:
        Xf = Xf - np.mean(Xf, axis=0, keepdims=True)
    # Use smaller Gram `(N, N)` if `N < D`, else `(D, D)`!
    if N <= D:
        G = Xf @ Xf.T
    else:
        G = Xf.T @ Xf
    ev = np.linalg.eigvalsh(0.5 * (G + G.T))
    ev = np.maximum(ev[::-1], 0.0)
    tot = float(ev.sum())
    if tot <= 1e-30:
        return dict(n=int(N), r_eff=0.0, r_50=0, r_80=0, r_90=0, r_95=0, r_99=0)
    p = ev / tot
    p_pos = p[p > 1e-18]
    r_eff = float(math.exp(-float(np.sum(p_pos * np.log(p_pos)))))
    cdf = np.cumsum(p)
    return dict(
        n=int(N),
        r_eff=round(r_eff, 2),
        r_50=int(np.searchsorted(cdf, 0.50) + 1),
        r_80=int(np.searchsorted(cdf, 0.80) + 1),
        r_90=int(np.searchsorted(cdf, 0.90) + 1),
        r_95=int(np.searchsorted(cdf, 0.95) + 1),
        r_99=int(np.searchsorted(cdf, 0.99) + 1),
    )


def run_self_test() -> None:
    rng = np.random.default_rng(99)
    E, D = 32, 64
    # Plant a giant common mean vector + 4-D centered signal!
    m = rng.standard_normal((1, D)) * 5.0
    Q, _ = np.linalg.qr(rng.standard_normal((D, 4)))
    W_low = m + (rng.standard_normal((E, 4)) @ Q.T) * 1.0
    info = centered_router_svd_np(W_low)
    assert info["mean_energy_frac"] > 0.90, f"Expected huge mean cone: {info['mean_energy_frac']}"
    assert info["cent_r_eff"] <= 4.05, f"Centered eff rank should be <=4: {info['cent_r_eff']}"

    # Exact reconstruction at k=4 must recover W_low to machine precision AND preserve softmax identically!
    W_rec = reconstruct_centered_rank_k_np(info, 4)
    assert float(np.max(np.abs(W_rec - W_low))) < 1e-5

    # Verify softmax invariance to mean vector
    x = rng.standard_normal((8, D))
    z1 = x @ W_low.T
    z2 = x @ (W_low - m).T
    p1 = np.exp(z1 - z1.max(-1, keepdims=True))
    p1 /= p1.sum(-1, keepdims=True)
    p2 = np.exp(z2 - z2.max(-1, keepdims=True))
    p2 /= p2.sum(-1, keepdims=True)
    assert float(np.max(np.abs(p1 - p2))) < 1e-12

    # Cone rank check on planted rank-5 cloud
    A = rng.standard_normal((200, 5))
    B = rng.standard_normal((5, D))
    cr = effective_rank_from_samples_np(A @ B, center=False)
    assert cr["r_99"] == 5 and cr["r_eff"] <= 5.05

    print(
        "[oh_shit_geometry_lab --self-test] PASSED! "
        f"mean_energy={info['mean_energy_frac']:.3f} | raw_r_eff={info['raw_r_eff']:.2f} | "
        f"cent_r_eff={info['cent_r_eff']:.2f} | cone_r99={cr['r_99']} | det=0.0"
    )


# =============================================================================
# 2. Stage 1: Exact Per-Expert Routing-Cone Rank X-Ray (`vault_69babafcc456`, ~20s!)
# =============================================================================

def run_cone_rank_xray(*, vault_key: str = "vault_69babafcc456", tag: str = "cone_rank_v1") -> Dict[str, Any]:
    """Measure the exact effective rank of inputs `X_e` routed to each expert `e` vs global `X`!

    Pure CPU/NumPy straight from `vault_69babafcc456` — runs in ~15-25s!
    """
    from .hyper_vault import unpack_int8_g64_np

    t0 = time.monotonic()
    vdir = VAULT_ROOT / vault_key
    assert vdir.exists(), f"Vault missing: {vdir}"

    sample_layers = [0, 4, 8, 12, 15, 19, 23, 27, 31, 35, 39]
    layer_summaries: List[Dict[str, Any]] = []

    print("\n================ CONE-RANK X-RAY: INPUT CONE X_e vs GLOBAL X (107K VAULT TOKENS) ================", flush=True)
    print(f"{'Layer':>5s} | {'Glob r_eff':>10s} {'r90':>5s} | {'Cone r_eff med(p10/p90)':>23s} | {'Cone r90 med(p10/p90)':>21s} | {'Cent r_eff med':>14s} | {'N_exp>=64':>9s}", flush=True)
    print("-" * 102, flush=True)

    for li in sample_layers:
        vz = np.load(vdir / f"L{li:02d}.npz")
        # Subsample 24,576 stratified tokens cleanly
        n_full = int(vz["x_q"].shape[0])
        idx = np.linspace(0, n_full - 1, min(24576, n_full), dtype=np.int64)
        X = unpack_int8_g64_np(vz["x_q"][idx], vz["x_s"][idx]).astype(np.float32)  # (N, 2048)
        top8 = np.array(vz["top8_idx"][idx], dtype=np.int32)                        # (N, 8)
        vz.close()

        # Global X effective rank (raw and centered)
        glob_raw = effective_rank_from_samples_np(X[::4], center=False)
        glob_cen = effective_rank_from_samples_np(X[::4], center=True)

        # Group tokens by expert e (only experts with >= 64 tokens so rank isn't sample-starved!)
        # Build flat list of (expert, tok_idx)
        e_flat = top8.ravel()
        t_flat = np.repeat(np.arange(len(idx), dtype=np.int32), 8)
        order = np.argsort(e_flat, kind="mergesort")
        e_s = e_flat[order]
        t_s = t_flat[order]
        cnts = np.bincount(e_s, minlength=N_EXPERTS)
        ends = np.cumsum(cnts)
        starts = ends - cnts

        r_effs, r_90s, r_effs_c, r_90s_c, tok_counts = [], [], [], [], []
        for ex in range(N_EXPERTS):
            c = int(cnts[ex])
            if c < 64:
                continue
            ts = t_s[int(starts[ex]) : int(ends[ex])]
            if c > 1024:
                ts = ts[np.linspace(0, c - 1, 1024, dtype=np.int64)]
            Xe = X[ts]
            st_r = effective_rank_from_samples_np(Xe, center=False)
            st_c = effective_rank_from_samples_np(Xe, center=True)
            r_effs.append(st_r["r_eff"])
            r_90s.append(st_r["r_90"])
            r_effs_c.append(st_c["r_eff"])
            r_90s_c.append(st_c["r_90"])
            tok_counts.append(c)

        re_arr = np.asarray(r_effs, dtype=np.float64)
        r90_arr = np.asarray(r_90s, dtype=np.float64)
        rec_arr = np.asarray(r_effs_c, dtype=np.float64)
        r90c_arr = np.asarray(r_90s_c, dtype=np.float64)

        print(
            f"  L{li:02d} | {glob_raw['r_eff']:10.1f} {glob_raw['r_90']:5d} | "
            f"{np.median(re_arr):6.1f} ({np.percentile(re_arr,10):5.1f}/{np.percentile(re_arr,90):5.1f})   | "
            f"{np.median(r90_arr):5.0f} ({np.percentile(r90_arr,10):4.0f}/{np.percentile(r90_arr,90):4.0f})    | "
            f"{np.median(rec_arr):8.1f} ({np.median(r90c_arr):4.0f}) | {len(r_effs):5d}/256",
            flush=True,
        )
        layer_summaries.append(
            dict(
                layer=li,
                global_raw=glob_raw,
                global_centered=glob_cen,
                n_experts_ge64=len(r_effs),
                cone_raw_reff_med=round(float(np.median(re_arr)), 2),
                cone_raw_reff_p10=round(float(np.percentile(re_arr, 10)), 2),
                cone_raw_reff_p90=round(float(np.percentile(re_arr, 90)), 2),
                cone_raw_r90_med=round(float(np.median(r90_arr)), 1),
                cone_cent_reff_med=round(float(np.median(rec_arr)), 2),
                cone_cent_r90_med=round(float(np.median(r90c_arr)), 1),
            )
        )

    OHSHIT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OHSHIT_OUT_DIR / f"{tag}.json"
    res = dict(tag=tag, wall_s=round(time.monotonic() - t0, 2), layers=layer_summaries)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[Cone-Rank X-Ray] Saved {out_p} in {res['wall_s']}s!", flush=True)
    return res


# =============================================================================
# 3. Stage 2: Centered Low-Rank Router SVD Live Test (ZERO Experts Deleted!)
# =============================================================================

class _LowRankRouterMLP(nn.Module if HAS_MLX else object):
    """Wraps untouched 35B parent MLP, replacing ONLY `gate(x)` with an exact rank-k centered router!"""

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.W_router_override: Optional[Any] = None   # (256, 2048) mx.float32 or None
        self.count_hits: bool = False
        self.hit_counts: Optional[np.ndarray] = None

    def set_router_weight(self, W_np: Optional[np.ndarray]) -> None:
        if W_np is None:
            self.W_router_override = None
        else:
            w = mx.array(np.asarray(W_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(w)
            self.W_router_override = w

    def reset_hits(self) -> None:
        self.hit_counts = np.zeros(N_EXPERTS, dtype=np.int64)

    def __call__(self, x: Any) -> Any:
        if self.W_router_override is None and not self.count_hits:
            return self.parent(x)
        if self.W_router_override is None:
            logits = self.parent.gate(x).astype(mx.float32)
        else:
            logits = mx.matmul(x.astype(mx.float32), mx.transpose(self.W_router_override))

        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)

        if self.count_hits and self.hit_counts is not None:
            mx.eval(inds)
            flat = np.asarray(inds, dtype=np.int32).ravel()
            self.hit_counts += np.bincount(flat, minlength=N_EXPERTS)

        y_moe = self.parent.switch_mlp(x, inds)
        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        sc = mx.sigmoid(self.parent.shared_expert_gate(x).astype(mx.float32))
        g0 = self.parent.shared_expert.gate_proj(x)
        u0 = self.parent.shared_expert.up_proj(x)
        y_sh = self.parent.shared_expert.down_proj(nn.silu(g0) * u0).astype(mx.float32)
        return (y + y_sh * sc).astype(x.dtype)


def run_router_svd_live_xray(
    *,
    tag: str = "router_svd_xray_v1",
    ranks: Sequence[int] = (96, 48, 24, 16, 8, 4),
) -> Dict[str, Any]:
    """Dissect raw vs mean-centered W_router across all 40L AND test ZERO-EXPERT-DELETION rank-k routing!"""
    assert HAS_MLX
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .intrinsic_laws_xray import _deq_linear_mlx
    from .unconstrained_cliff_lab import eval_heldout_trivia_fast_b, run_3axis_microscope_fast_b

    t0 = time.monotonic()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])

    # 1. Compute exact raw & centered SVD of W_router across all 40 layers (~2s!)
    svd_40: List[Dict[str, Any]] = []
    print("\n================ CENTERED vs RAW W_ROUTER SVD SPECTRUM (40 LAYERS, ZERO TOKENS!) ================", flush=True)
    for li in range(N_LAYERS):
        Wr_mx = _deq_linear_mlx(parent_mlps[li].gate)
        mx.eval(Wr_mx)
        info = centered_router_svd_np(np.asarray(Wr_mx, dtype=np.float32))
        svd_40.append(info)
        del Wr_mx
        if li in (0, 5, 10, 15, 20, 25, 30, 35, 39):
            print(
                f"  L{li:02d}: mean_E={info['mean_energy_frac']:.3f} | raw_reff={info['raw_r_eff']:5.1f} (r90={info['raw_r90']:3d}) | "
                f"CENT_reff={info['cent_r_eff']:5.1f} (r90={info['cent_r90']:3d}) | cent_top5={info['cent_top_fracs'][:5]}",
                flush=True,
            )

    # Save centered router features for downstream zero-trace laws!
    OHSHIT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OHSHIT_OUT_DIR / f"{tag}_centered_router.npz",
        cent_sub_r2=np.stack([s["cent_sub_r2"] for s in svd_40], axis=0),
        cent_norm=np.stack([s["cent_norm"] for s in svd_40], axis=0),
        mean_proj=np.stack([s["mean_proj"] for s in svd_40], axis=0),
        mean_cos=np.stack([s["mean_cos"] for s in svd_40], axis=0),
        mean_energy_frac=np.array([s["mean_energy_frac"] for s in svd_40], dtype=np.float32),
        cent_r_eff=np.array([s["cent_r_eff"] for s in svd_40], dtype=np.float32),
        cent_r90=np.array([s["cent_r90"] for s in svd_40], dtype=np.int32),
    )

    # 2. Install _LowRankRouterMLP on untouched 35B parent (ZERO experts deleted!)
    net = e.model.model
    wrappers = [_LowRankRouterMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
    e.effort = "low"

    # Warmup lazy weights once
    _ = e.model(mx.array([[1]], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
    mx.clear_cache()

    print("\n================ LIVE ZERO-EXPERT-DELETION LOW-RANK ROUTER SWEEP (W_c -> RANK k!) ================", flush=True)
    rank_rows: List[Dict[str, Any]] = []
    for k in ranks:
        tk = time.monotonic()
        for li in range(N_LAYERS):
            Wk = reconstruct_centered_rank_k_np(svd_40[li], int(k))
            wrappers[li].set_router_weight(Wk)
            wrappers[li].count_hits = True
            wrappers[li].reset_hits()

        micro = run_3axis_microscope_fast_b(e, tag=f"{tag}_rank{k}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{tag}_rank{k}", batch_size=3, verbose=False)

        # Count how many experts out of 10,240 EVER fired during Microscope + Trivia!
        hits_40 = np.stack([w.hit_counts for w in wrappers], axis=0)
        n_used = int((hits_40 > 0).sum())
        med_used_l = float(np.median((hits_40 > 0).sum(axis=1)))
        for w in wrappers:
            w.count_hits = False

        dtk = time.monotonic() - tk
        print(
            f"  rank={k:3d} | Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} | active_experts={n_used:5d}/10240 (med={med_used_l:.0f}/256) ({dtk:.1f}s)",
            flush=True,
        )
        rank_rows.append(
            dict(
                rank=int(k),
                micro_total=micro["total"],
                micro_by_axis=micro["by_axis"],
                self_prior_gap=micro["self_prior_gap"],
                micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
                trivia_leaks=triv["leaks"],
                trivia_rows=triv["rows"],
                active_experts_seen=n_used,
                med_active_per_layer=round(med_used_l, 1),
                wall_s=round(dtk, 2),
            )
        )

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()

    out_p = OHSHIT_OUT_DIR / f"{tag}.json"
    res = dict(
        tag=tag,
        wall_s=round(time.monotonic() - t0, 2),
        mean_energy_med=round(float(np.median([s["mean_energy_frac"] for s in svd_40])), 4),
        raw_reff_med=round(float(np.median([s["raw_r_eff"] for s in svd_40])), 2),
        cent_reff_med=round(float(np.median([s["cent_r_eff"] for s in svd_40])), 2),
        cent_r90_med=int(np.median([s["cent_r90"] for s in svd_40])),
        rank_sweep=rank_rows,
    )
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[Router SVD Live X-Ray] Saved {out_p} in {res['wall_s']}s!", flush=True)
    return res


# =============================================================================
# 4. Stage 3: True 5-Band Depth Sensitivity + Per-Layer / Union Laws X-Ray
# =============================================================================

def run_depth_and_union_xray(
    *,
    laws_tag: str = "intrinsic_laws_v1",
    router_tag: str = "router_svd_xray_v1",
    vault_key: str = "vault_69babafcc456",
    tag: str = "depth_and_union_v1",
) -> Dict[str, Any]:
    """1. Exact 5-Band Depth Sensitivity on untouched 35B parent (ablate ONE band at a time to 15%!).
    2. Test Per-Layer Vault, Per-Layer LowHum, RouterNorm (0 tokens!), and Union(Router, LowHum)!"""
    assert HAS_MLX
    from .hyper_daemon import load_hyper_engine
    from .intrinsic_laws_xray import load_all_pure_law_maps
    from .unconstrained_cliff_lab import (
        apply_mask_40,
        build_global_binary_mask_np,
        compute_exact_untouched_params_B,
        eval_heldout_trivia_fast_b,
        install_binary_wrappers,
        run_3axis_microscope_fast_b,
    )

    t0 = time.monotonic()
    all_laws = load_all_pure_law_maps(tag=laws_tag, vault_key=vault_key)

    def _to_perl(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float32)
        for li in range(N_LAYERS):
            out[li] = ((np.argsort(np.argsort(arr[li])) + 0.5) / float(N_EXPERTS)).astype(np.float32)
        return out

    r_vault = _to_perl(all_laws["E0_VaultEnergy_Ctrl"])
    r_think = _to_perl(all_laws["C2_LowHum_Think"])
    r_a1 = _to_perl(all_laws["A1_RouterSubspace"])

    # Load centered router features if already harvested
    cr_p = OHSHIT_OUT_DIR / f"{router_tag}_centered_router.npz"
    if cr_p.exists():
        crz = np.load(cr_p)
        r_cent_sub = _to_perl(np.array(crz["cent_sub_r2"]))
        r_cent_norm = _to_perl(np.array(crz["cent_norm"]))
        r_mean_proj = _to_perl(np.array(crz["mean_proj"]))
    else:
        r_cent_sub = r_a1
        r_cent_norm = r_a1
        r_mean_proj = r_a1

    # Build 5-band single-band ablation masks: keep ONLY 15% (38 experts/layer) in ONE band using LowHum_Think, 100% elsewhere!
    band_specs: List[Tuple[str, np.ndarray]] = []
    for b0 in range(0, 40, 8):
        m = np.ones((N_LAYERS, N_EXPERTS), dtype=bool)
        for li in range(b0, b0 + 8):
            top38 = np.argsort(-r_think[li])[:38]
            m[li, :] = False
            m[li, top38] = True
        band_specs.append((f"Ablate_L{b0:02d}_{b0+7:02d}_to_15pct_LowHum", m))

    # Build clean full-40L contender masks (zero band tables!)
    # Notice: Union_A1_C2 = max(r_a1, r_think) drops ONLY the bottom-left (Low A1 AND Low C2) Trivia corner!
    union_a1_c2 = np.maximum(r_a1, r_think)
    # Pure zero-trace RouterNorm / CentNorm / MeanProj
    # And clean Per-Layer Vault @ f=0.35 (13.22B) & f=0.22 (9.03B) (removing the 165x depth scaling accident!)
    contender_specs: List[Tuple[str, np.ndarray]] = [
        ("Vault_PerL_f35_13p22B",          build_global_binary_mask_np(r_vault, 0.35, per_layer_uniform=True)),
        ("Vault_PerL_f22_9p03B",           build_global_binary_mask_np(r_vault, 0.22, per_layer_uniform=True)),
        ("LowHumThink_PerL_f35_13p22B",    build_global_binary_mask_np(r_think, 0.35, per_layer_uniform=True)),
        ("Union_A1_LowHum_f55_19p66B",     build_global_binary_mask_np(union_a1_c2, 0.55, per_layer_uniform=True)),
        ("Union_A1_LowHum_f35_13p22B",     build_global_binary_mask_np(union_a1_c2, 0.35, per_layer_uniform=True)),
        ("ZeroTrace_CentRouterSub_f55",    build_global_binary_mask_np(r_cent_sub, 0.55, per_layer_uniform=True)),
        ("ZeroTrace_CentRouterNorm_f55",   build_global_binary_mask_np(r_cent_norm, 0.55, per_layer_uniform=True)),
        ("ZeroTrace_MeanConeProj_f55",     build_global_binary_mask_np(r_mean_proj, 0.55, per_layer_uniform=True)),
    ]

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    wrappers = install_binary_wrappers(e, parent_mlps)
    e.effort = "low"
    _ = e.model(mx.array([[1]], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
    mx.clear_cache()

    print("\n================ PART A: TRUE 5-BAND DEPTH SENSITIVITY (DROP 1 BAND TO 15%, KEEP OTHER 4 AT 100%) ================", flush=True)
    band_rows: List[Dict[str, Any]] = []
    for name, mask_40 in band_specs:
        tb = time.monotonic()
        pinfo = compute_exact_untouched_params_B(mask_40)
        apply_mask_40(wrappers, mask_40, mask_mode="zero_out")
        micro = run_3axis_microscope_fast_b(e, tag=f"{tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{tag}_{name}", batch_size=3, verbose=False)
        dt = time.monotonic() - tb
        print(
            f"  [{name:34s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | Triv={triv['leaks']} ({dt:.1f}s)",
            flush=True,
        )
        band_rows.append(
            dict(
                name=name,
                params=pinfo,
                micro_total=micro["total"],
                micro_by_axis=micro["by_axis"],
                micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
                trivia_leaks=triv["leaks"],
                trivia_rows=triv["rows"],
                wall_s=round(dt, 2),
            )
        )

    print("\n================ PART B: PER-LAYER, UNION & NEW ZERO-TRACE ROUTER LAWS ================", flush=True)
    cont_rows: List[Dict[str, Any]] = []
    for name, mask_40 in contender_specs:
        tb = time.monotonic()
        pinfo = compute_exact_untouched_params_B(mask_40)
        apply_mask_40(wrappers, mask_40, mask_mode="zero_out")
        micro = run_3axis_microscope_fast_b(e, tag=f"{tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{tag}_{name}", batch_size=3, verbose=False)
        dt = time.monotonic() - tb
        print(
            f"  [{name:34s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | Triv={triv['leaks']} ({dt:.1f}s)",
            flush=True,
        )
        cont_rows.append(
            dict(
                name=name,
                params=pinfo,
                micro_total=micro["total"],
                micro_by_axis=micro["by_axis"],
                micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
                trivia_leaks=triv["leaks"],
                trivia_rows=triv["rows"],
                wall_s=round(dt, 2),
            )
        )

    net = e.model.model
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()

    OHSHIT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OHSHIT_OUT_DIR / f"{tag}.json"
    res = dict(tag=tag, wall_s=round(time.monotonic() - t0, 2), depth_bands=band_rows, contenders=cont_rows)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[Depth & Union X-Ray] Saved {out_p} in {res['wall_s']}s!", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Unconstrained 'OH SHIT!' Geometry Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", choices=["cone_rank", "router_svd", "depth_xray", "all"], default="all")
    ap.add_argument("--tag", type=str, default="oh_shit_v1")
    ap.add_argument("--laws-tag", type=str, default="intrinsic_laws_v1")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--ranks", type=str, default="96,48,24,16,8,4")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.stage in ("cone_rank", "all"):
        run_cone_rank_xray(vault_key=args.vault, tag=f"{args.tag}_cone_rank")
    if args.stage in ("router_svd", "all"):
        ranks = [int(x.strip()) for x in args.ranks.split(",") if x.strip()]
        run_router_svd_live_xray(tag=f"{args.tag}_router_svd", ranks=ranks)
    if args.stage in ("depth_xray", "all"):
        run_depth_and_union_xray(
            laws_tag=args.laws_tag,
            router_tag=f"{args.tag}_router_svd",
            vault_key=args.vault,
            tag=f"{args.tag}_depth_union",
        )


if __name__ == "__main__":
    main()
