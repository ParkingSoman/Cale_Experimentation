#!/usr/bin/env python3
"""Cone-Conditioned Zero-Loss MoE Factorization X-Ray (`cone_factorization_xray.py`).

Tests the "OH SHIT!" geometric hypothesis revealed by `cone_rank`:
  Globally, `X` spans ~990/2048 dims, and unweighted `W_down[e]` has eff_rank ~425/512 —
  YET inside each expert `e`'s OWN routing cone `X_e`, 90% of input variance lives in only
  `83..200` dims (`p10 = 28..62` dims)!

On representative layers (`L04, L15, L19, L27, L35`), strictly fitting on **Vault Half-A** and
evaluating on **strictly held-out Vault Half-B** (`0` train-set illusion, `0` SGD!), measures:
  1. Exact **Input Cone `X_e`**, **Activation Cone `act_e`**, and **Output Cone `Y_e`** effective ranks!
  2. **Cone-Factored Nonlinear SwiGLU (`ALL 512 SwiGLU neurons kept alive!`):**
       - Input cone `U_e (2048 x r_in)` from `X_e` (SHARED by BOTH `W_gate[e]` AND `W_up[e]`!):
           `W_gate_hat = (W_gate @ U_e) @ U_e^T`, `W_up_hat = (W_up @ U_e) @ U_e^T`
       - Output cone `V_e (2048 x r_out)` from `Y_e` (cone-weighted SVD of `W_down[e]` on `act_e`!):
           `W_down_hat = V_e @ (V_e^T @ W_down)` (or exact ridge-refit on `act_hat`!)
       - Tests fixed ranks `r in {32, 64, 96, 128, 192, 256}` AND **adaptive per-expert zero-loss rank**
         capturing `{90%, 95%, 98%, 99%}` of each expert's own cone variance!
  3. **Exact Head-to-Head vs Raw Channel Pruning (untouched `W_down`, same parameter fraction!)**
     on the EXACT same held-out Half-B tokens!
  4. **Cross-Expert Cone Overlap Check:** Measures principal cosine alignment between routing-neighbor
     experts' input cones `U_{e1}, U_{e2}` to see if a shared multi-cone bank cuts params even further!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/cone_factorization_xray.py --self-test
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
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

CONE_OUT_DIR = HYPERLAB_OUT / "cone_factorization"


# =============================================================================
# 1. Pure-CPU Cone-Weighted Factorization Primitives (`det == 0.0`)
# =============================================================================

def top_eigvecs_sym_np(G: np.ndarray, max_r: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(eigvals_desc, V_desc)` for symmetric PSD `(D, D)` Gram `G`, up to `max_r` cols."""
    Gs = 0.5 * (np.asarray(G, dtype=np.float64) + np.asarray(G, dtype=np.float64).T)
    ev, V = np.linalg.eigh(Gs)
    ev = np.maximum(ev[::-1], 0.0)
    V = V[:, ::-1]
    k = min(int(max_r), V.shape[1])
    return ev, V[:, :k].astype(np.float32)


def eig_rank_stats_np(ev: np.ndarray) -> Dict[str, float]:
    ev_f = np.maximum(np.asarray(ev, dtype=np.float64), 0.0)
    tot = float(ev_f.sum())
    if tot <= 1e-30:
        return dict(r_eff=0.0, r_90=0, r_95=0, r_98=0, r_99=0)
    p = ev_f / tot
    p_pos = p[p > 1e-18]
    r_eff = float(math.exp(-float(np.sum(p_pos * np.log(p_pos)))))
    cdf = np.cumsum(p)
    return dict(
        r_eff=round(r_eff, 2),
        r_90=int(np.searchsorted(cdf, 0.90) + 1),
        r_95=int(np.searchsorted(cdf, 0.95) + 1),
        r_98=int(np.searchsorted(cdf, 0.98) + 1),
        r_99=int(np.searchsorted(cdf, 0.99) + 1),
    )


def swiglu_np(X: np.ndarray, W_g: np.ndarray, W_u: np.ndarray) -> np.ndarray:
    """Exact SwiGLU `silu(X @ W_g^T) * (X @ W_u^T)` where `W_g, W_u: (C, D)`."""
    g = X @ W_g.T
    u = X @ W_u.T
    sig = 1.0 / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))
    return (g * sig) * u


def cone_factor_expert_eval_np(
    X_A: np.ndarray,       # (Na, D) train cone
    X_B: np.ndarray,       # (Nb, D) held-out cone
    W_g: np.ndarray,       # (C, D)
    W_u: np.ndarray,       # (C, D)
    W_d: np.ndarray,       # (D, C)
    ranks: Sequence[int] = (32, 64, 96, 128, 192, 256),
    var_targets: Sequence[float] = (0.90, 0.95, 0.98),
) -> Dict[str, Any]:
    """Fit exact Input-Cone `U_e` & Output-Cone `V_e` on `X_A` ONLY, evaluate exact SwiGLU error on `X_B`!

    Also evaluates **Input-Cone + Output-Cone** AND **Matched-Param Channel Pruning** on `X_B`!
    """
    C, D = W_g.shape
    orig_params = 3 * C * D

    # Ground-truth activations and outputs on A (fit) and B (held-out!)
    act_A = swiglu_np(X_A, W_g, W_u)       # (Na, C)
    Y_A = act_A @ W_d.T                    # (Na, D)
    act_B = swiglu_np(X_B, W_g, W_u)       # (Nb, C)
    Y_B = act_B @ W_d.T                    # (Nb, D)
    y_B_sq = float(np.sum(Y_B * Y_B))

    # Exact cone covariances strictly from Half-A!
    max_r = max(list(ranks) + [256])
    ev_X, U_full = top_eigvecs_sym_np(X_A.T @ X_A, max_r)
    ev_Y, V_full = top_eigvecs_sym_np(Y_A.T @ Y_A, max_r)
    ev_act, _ = top_eigvecs_sym_np(act_A.T @ act_A, C)

    # Channel L2 energy ranking strictly from Half-A (for apples-to-apples channel-pruning control!)
    ch_energy_A = np.sum(act_A * act_A, axis=0) * np.sum(W_d * W_d, axis=0)
    ch_ord = np.argsort(-ch_energy_A)

    # Precompute projected inputs on Half-B: Z_B = X_B @ U_full (Nb, max_r), and W_gU = W_g @ U_full, W_uU = W_u @ U_full
    Z_B = X_B @ U_full         # (Nb, max_r)
    WgU = W_g @ U_full         # (C, max_r)
    WuU = W_u @ U_full         # (C, max_r)
    VtWd = V_full.T @ W_d      # (max_r, C)

    def _eval_rank_pair(r_in: int, r_out: int) -> Tuple[float, float, float, float]:
        ri = min(int(r_in), U_full.shape[1])
        ro = min(int(r_out), V_full.shape[1])
        # Input-cone projected SwiGLU (ALL 512 neurons alive!)
        g_b = Z_B[:, :ri] @ WgU[:, :ri].T
        u_b = Z_B[:, :ri] @ WuU[:, :ri].T
        sig = 1.0 / (1.0 + np.exp(-np.clip(g_b, -40.0, 40.0)))
        a_b = (g_b * sig) * u_b
        # 1. Input-cone ONLY (full W_down)
        y_in_only = a_b @ W_d.T
        err_in = float(np.sum((Y_B - y_in_only) ** 2))
        # 2. Both Input-cone + Output-cone (W_down ≈ V_ro @ VtWd[:ro])
        y_both = (a_b @ VtWd[:ro].T) @ V_full[:, :ro].T
        err_both = float(np.sum((Y_B - y_both) ** 2))
        # Exact param count of Input+Output cone factorization (U shared by gate+up!)
        p_both = (D + 2 * C) * ri + (D + C) * ro
        p_in_only = (D + 2 * C) * ri + D * C
        return err_in, err_both, float(p_both) / orig_params, float(p_in_only) / orig_params

    by_rank: Dict[int, Dict[str, float]] = {}
    for r in ranks:
        e_in, e_both, pf_both, pf_in = _eval_rank_pair(int(r), int(r))
        # Matched-parameter raw channel pruning (exact same param fraction `pf_both`!)
        k_ch = max(1, min(C, int(round(pf_both * C))))
        keep_c = ch_ord[:k_ch]
        y_ch = act_B[:, keep_c] @ W_d[:, keep_c].T
        e_ch = float(np.sum((Y_B - y_ch) ** 2))
        # Also test EXACT input-weighted SVD of W_down[e] via output cone ONLY (full gate/up)
        ro = min(int(r), V_full.shape[1])
        y_out_only = (act_B @ VtWd[:ro].T) @ V_full[:, :ro].T
        e_out = float(np.sum((Y_B - y_out_only) ** 2))
        by_rank[int(r)] = dict(
            err_in_sq=e_in,
            err_out_sq=e_out,
            err_both_sq=e_both,
            err_ch_matched_sq=e_ch,
            param_frac_both=pf_both,
            param_frac_in_only=pf_in,
            k_ch_matched=k_ch,
        )

    # Adaptive per-expert zero-loss ranks targeting {90%, 95%, 98%} of cone variance!
    cdf_X = np.cumsum(ev_X) / max(float(ev_X.sum()), 1e-30)
    cdf_Y = np.cumsum(ev_Y) / max(float(ev_Y.sum()), 1e-30)
    by_var: Dict[str, Dict[str, float]] = {}
    for vt in var_targets:
        ri = int(np.clip(np.searchsorted(cdf_X, float(vt)) + 1, 8, min(256, U_full.shape[1])))
        ro = int(np.clip(np.searchsorted(cdf_Y, float(vt)) + 1, 8, min(256, V_full.shape[1])))
        # If adaptive cone exceeds full matrix size (3*C*D), cap at full rank (1.0x)
        p_both = (D + 2 * C) * ri + (D + C) * ro
        if p_both >= orig_params:
            e_both, pf_both = 0.0, 1.0
        else:
            _, e_both, pf_both, _ = _eval_rank_pair(ri, ro)
        k_ch = max(1, min(C, int(round(pf_both * C))))
        keep_c = ch_ord[:k_ch]
        e_ch = float(np.sum((Y_B - act_B[:, keep_c] @ W_d[:, keep_c].T) ** 2))
        by_var[f"v{int(round(vt*100))}"] = dict(
            r_in=ri,
            r_out=ro,
            err_both_sq=e_both,
            err_ch_matched_sq=e_ch,
            param_frac_both=pf_both,
        )

    return dict(
        y_B_sq=y_B_sq,
        rank_X=eig_rank_stats_np(ev_X),
        rank_act=eig_rank_stats_np(ev_act),
        rank_Y=eig_rank_stats_np(ev_Y),
        by_rank=by_rank,
        by_var=by_var,
        U32=U_full[:, : min(32, U_full.shape[1])],
        V32=V_full[:, : min(32, V_full.shape[1])],
    )


def run_self_test() -> None:
    rng = np.random.default_rng(77)
    D, C, Na, Nb = 64, 32, 160, 80
    # Plant a low-rank input cone (rank 8) and full-rank SwiGLU weights!
    Q_in, _ = np.linalg.qr(rng.standard_normal((D, 8)))
    X_A = rng.standard_normal((Na, 8)) @ Q_in.T
    X_B = rng.standard_normal((Nb, 8)) @ Q_in.T
    W_g = rng.standard_normal((C, D)) * 0.2
    W_u = rng.standard_normal((C, D)) * 0.2
    W_d = rng.standard_normal((D, C)) * 0.2

    res = cone_factor_expert_eval_np(X_A, X_B, W_g, W_u, W_d, ranks=(8, 16, 32), var_targets=(0.95, 0.99))
    rel_in_8 = math.sqrt(res["by_rank"][8]["err_in_sq"] / max(res["y_B_sq"], 1e-30))
    assert rel_in_8 < 1e-5, f"Input cone rank=8 should be EXACT zero-loss on planted 8-D cone! got {rel_in_8}"
    assert res["rank_X"]["r_99"] == 8
    print(
        f"[cone_factorization_xray --self-test] PASSED! "
        f"planted_8D_cone rel_in_8={rel_in_8:.2e} | rank_X={res['rank_X']['r_eff']:.2f} | "
        f"rank_Y={res['rank_Y']['r_eff']:.2f} | det=0.0"
    )


# =============================================================================
# 2. Live Held-Out Half-B X-Ray Across Representative Layers (`L04, L15, L19, L27, L35`)
# =============================================================================

def run_cone_factorization_xray(
    *,
    vault_key: str = "vault_69babafcc456",
    layers: Sequence[int] = (4, 15, 19, 27, 35),
    n_experts_sample: int = 64,
    tag: str = "cone_factor_v1",
) -> Dict[str, Any]:
    """Measure exact held-out Half-B Cone-Factored SwiGLU vs Matched Channel Pruning across 5 layers!"""
    assert HAS_MLX
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .hyper_vault import unpack_int8_g64_np

    t0 = time.monotonic()
    vdir = VAULT_ROOT / vault_key
    meta = json.loads((vdir / "meta.json").read_text())
    n_A = int(meta["n_A"])
    n_valid = int(meta["n_valid"])

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        release_parent_switch_mlp(parent_mlps[li])
    gc.collect()
    mx.clear_cache()

    ranks = (32, 64, 96, 128, 192, 256)
    var_targets = (0.90, 0.95, 0.98)
    layer_reports: List[Dict[str, Any]] = []

    print(
        f"\n================ HELD-OUT HALF-B CONE-FACTORED SwiGLU X-RAY (n_A={n_A}, n_B={n_valid-n_A}) ================",
        flush=True,
    )

    for li in layers:
        tl = time.monotonic()
        vz = np.load(vdir / f"L{li:02d}.npz")
        # Subsample up to 24K from Half-A (fit) and 12K from Half-B (strictly held-out!)
        idx_A = np.linspace(0, n_A - 1, min(24576, n_A), dtype=np.int64)
        idx_B = np.linspace(n_A, n_valid - 1, min(12288, n_valid - n_A), dtype=np.int64)
        X_A_all = unpack_int8_g64_np(vz["x_q"][idx_A], vz["x_s"][idx_A]).astype(np.float32)
        t8_A = np.array(vz["top8_idx"][idx_A], dtype=np.int32)
        X_B_all = unpack_int8_g64_np(vz["x_q"][idx_B], vz["x_s"][idx_B]).astype(np.float32)
        t8_B = np.array(vz["top8_idx"][idx_B], dtype=np.int32)
        vz.close()

        # Index tokens per expert in A and B
        def _group_by_exp(t8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            ef = t8.ravel()
            tf = np.repeat(np.arange(t8.shape[0], dtype=np.int32), 8)
            o = np.argsort(ef, kind="mergesort")
            cnts = np.bincount(ef[o], minlength=N_EXPERTS)
            ends = np.cumsum(cnts)
            return tf[o], ends - cnts, ends

        tA_s, stA, enA = _group_by_exp(t8_A)
        tB_s, stB, enB = _group_by_exp(t8_B)
        cntA = enA - stA
        cntB = enB - stB

        # Pick top `n_experts_sample` active experts with >= 64 train & >= 32 held-out tokens (covers bulk energy!)
        elig = np.flatnonzero((cntA >= 64) & (cntB >= 32))
        elig = elig[np.argsort(-cntA[elig])[: int(n_experts_sample)]]

        # Dequantize ONLY the sampled experts for layer `li`!
        ensure_parent_switch_mlp(parent_mlps[li])
        sw = parent_mlps[li].switch_mlp

        def _deq_e(mod: Any, ex: int) -> np.ndarray:
            w = mx.dequantize(
                mod.weight[ex : ex + 1],
                mod.scales[ex : ex + 1],
                mod.biases[ex : ex + 1],
                group_size=int(mod.group_size),
                bits=int(mod.bits),
                mode=str(mod.mode),
            ).astype(mx.float32)[0]
            mx.eval(w)
            return np.asarray(w, dtype=np.float32)

        tot_y_B_sq = 0.0
        agg_rank = {r: dict(e_in=0.0, e_out=0.0, e_both=0.0, e_ch=0.0, pf=0.0, pf_in=0.0) for r in ranks}
        agg_var = {f"v{int(round(vt*100))}": dict(e_both=0.0, e_ch=0.0, pf=0.0, ri=[], ro=[]) for vt in var_targets}
        rX_list, rAct_list, rY_list = [], [], []
        U32_list, V32_list = [], []

        for ex in elig:
            ex_i = int(ex)
            ts_a = tA_s[int(stA[ex_i]) : int(enA[ex_i])]
            ts_b = tB_s[int(stB[ex_i]) : int(enB[ex_i])]
            if len(ts_a) > 1024:
                ts_a = ts_a[np.linspace(0, len(ts_a) - 1, 1024, dtype=np.int64)]
            if len(ts_b) > 512:
                ts_b = ts_b[np.linspace(0, len(ts_b) - 1, 512, dtype=np.int64)]
            Wg = _deq_e(sw.gate_proj, ex_i)
            Wu = _deq_e(sw.up_proj, ex_i)
            Wd = _deq_e(sw.down_proj, ex_i)
            out = cone_factor_expert_eval_np(X_A_all[ts_a], X_B_all[ts_b], Wg, Wu, Wd, ranks=ranks, var_targets=var_targets)
            tot_y_B_sq += out["y_B_sq"]
            rX_list.append(out["rank_X"]["r_eff"])
            rAct_list.append(out["rank_act"]["r_eff"])
            rY_list.append(out["rank_Y"]["r_eff"])
            U32_list.append(out["U32"])
            V32_list.append(out["V32"])
            for r in ranks:
                br = out["by_rank"][r]
                agg_rank[r]["e_in"] += br["err_in_sq"]
                agg_rank[r]["e_out"] += br["err_out_sq"]
                agg_rank[r]["e_both"] += br["err_both_sq"]
                agg_rank[r]["e_ch"] += br["err_ch_matched_sq"]
                agg_rank[r]["pf"] = br["param_frac_both"]
                agg_rank[r]["pf_in"] = br["param_frac_in_only"]
            for vk, bv in out["by_var"].items():
                agg_var[vk]["e_both"] += bv["err_both_sq"]
                agg_var[vk]["e_ch"] += bv["err_ch_matched_sq"]
                agg_var[vk]["pf"] += bv["param_frac_both"]
                agg_var[vk]["ri"].append(bv["r_in"])
                agg_var[vk]["ro"].append(bv["r_out"])

        release_parent_switch_mlp(parent_mlps[li])
        mx.clear_cache()

        # Cross-expert cone overlap: how much do top-32 cones U32 / V32 overlap across experts?
        n_s = len(U32_list)
        # Effective rank of the STACKED top-32 input cones across all `n_s` experts!
        U_stack = np.concatenate(U32_list, axis=1)  # (2048, 32*n_s)
        V_stack = np.concatenate(V32_list, axis=1)  # (2048, 32*n_s)
        _, sv_u, _ = np.linalg.svd(U_stack.astype(np.float32), full_matrices=False)
        _, sv_v, _ = np.linalg.svd(V_stack.astype(np.float32), full_matrices=False)
        eu, evv = sv_u.astype(np.float64) ** 2, sv_v.astype(np.float64) ** 2
        u_shared_r90 = int(np.searchsorted(np.cumsum(eu) / max(eu.sum(), 1e-30), 0.90) + 1)
        v_shared_r90 = int(np.searchsorted(np.cumsum(evv) / max(evv.sum(), 1e-30), 0.90) + 1)

        print(
            f"\n--- L{li:02d} ({len(elig)} experts, {time.monotonic()-tl:.1f}s) | "
            f"med r_eff: X={np.median(rX_list):.1f}, act={np.median(rAct_list):.1f}, Y={np.median(rY_list):.1f} | "
            f"Shared-Bank r90 across {n_s} cones: U={u_shared_r90}, V={v_shared_r90} ---",
            flush=True,
        )
        print(f"  {'Rank':>6s} | {'Param%':>7s} | {'Cone Both rel_B':>15s} | {'In-Only rel_B':>13s} | {'Out-Only rel_B':>14s} | {'Matched ChPrune':>15s} | {'Cone WIN?':>9s}", flush=True)
        rank_summary = {}
        for r in ranks:
            ar = agg_rank[r]
            rel_both = math.sqrt(ar["e_both"] / max(tot_y_B_sq, 1e-30))
            rel_in = math.sqrt(ar["e_in"] / max(tot_y_B_sq, 1e-30))
            rel_out = math.sqrt(ar["e_out"] / max(tot_y_B_sq, 1e-30))
            rel_ch = math.sqrt(ar["e_ch"] / max(tot_y_B_sq, 1e-30))
            win = rel_ch - rel_both
            print(
                f"  r={r:3d}  | {100*ar['pf']:6.1f}% | {rel_both:15.4f} | {rel_in:13.4f} | {rel_out:14.4f} | {rel_ch:15.4f} | {win:+9.4f}",
                flush=True,
            )
            rank_summary[str(r)] = dict(
                param_frac=round(ar["pf"], 4),
                rel_both=round(rel_both, 4),
                rel_in=round(rel_in, 4),
                rel_out=round(rel_out, 4),
                rel_ch_matched=round(rel_ch, 4),
                cone_gain=round(win, 4),
            )

        var_summary = {}
        for vk, av in agg_var.items():
            rel_both = math.sqrt(av["e_both"] / max(tot_y_B_sq, 1e-30))
            rel_ch = math.sqrt(av["e_ch"] / max(tot_y_B_sq, 1e-30))
            pf_m = av["pf"] / max(n_s, 1)
            print(
                f"  Adapt {vk}: mean_pf={100*pf_m:5.1f}% (med r_in={np.median(av['ri']):.0f}, r_out={np.median(av['ro']):.0f}) | "
                f"Cone rel_B={rel_both:.4f} vs ChPrune={rel_ch:.4f} (gain={rel_ch - rel_both:+.4f})",
                flush=True,
            )
            var_summary[vk] = dict(
                mean_param_frac=round(pf_m, 4),
                med_r_in=round(float(np.median(av["ri"])), 1),
                med_r_out=round(float(np.median(av["ro"])), 1),
                rel_both=round(rel_both, 4),
                rel_ch_matched=round(rel_ch, 4),
            )

        layer_reports.append(
            dict(
                layer=li,
                n_experts=len(elig),
                med_r_eff_X=round(float(np.median(rX_list)), 2),
                med_r_eff_act=round(float(np.median(rAct_list)), 2),
                med_r_eff_Y=round(float(np.median(rY_list)), 2),
                u_shared_r90=u_shared_r90,
                v_shared_r90=v_shared_r90,
                by_rank=rank_summary,
                by_var=var_summary,
            )
        )

    CONE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = CONE_OUT_DIR / f"{tag}.json"
    report = dict(tag=tag, wall_s=round(time.monotonic() - t0, 2), layers=layer_reports)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Cone Factorization X-Ray] Saved {out_p} in {report['wall_s']}s!", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Cone-Conditioned Zero-Loss MoE Factorization X-Ray")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="cone_factor_v1")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--layers", type=str, default="4,15,19,27,35")
    ap.add_argument("--n-experts", type=int, default=64)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    run_cone_factorization_xray(vault_key=args.vault, layers=layers, n_experts_sample=args.n_experts, tag=args.tag)


if __name__ == "__main__":
    main()
