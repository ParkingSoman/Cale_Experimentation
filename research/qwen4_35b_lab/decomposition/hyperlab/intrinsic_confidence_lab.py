#!/usr/bin/env python3
"""Intrinsic Knowledge-Pinned Confidence Lab (`intrinsic_confidence_lab.py`).

Directly implements & tests Shonu's general first-principles insight:
  Instead of a separate bolted-on confidence mechanism OR a blunt per-layer scalar
  (which punishes intact reasoning experts alongside heavily pruned trivia/math experts),
  pin EVERY expert's confidence **directly and intrinsically to the exact fraction of
  knowledge preserved in the neurons we actually kept**!

For every expert `(l, e)` (`40 x 256 = 10,240` experts), `coupled_moe_obs_layer_fast`
measures two exact, model-agnostic, capability-agnostic quantities from the kept neurons:
  1. `K_r2[l, e]   = keep_trivia[l, e] * cos(Y_orig_e, Y_post_e)^2  in [0, 1]`
     (exact fraction of the parent expert's output variance preserved by our kept neurons!)
  2. `K_obs[l, e]  = sum_{c kept} score_obs[l, e, c]^2 / sum_{all c} score_obs[l, e, c]^2`
     (exact fraction of second-order neuron saliency kept — measurable from the neurons alone!)

Intrinsic Per-Expert Knowledge-Pinned Gain Law (zero extra params — folds straight into `W_down[e]`!):
    target_norm(l, e) = (K_smooth[l, e])^p * ||Y_parent[l, e]||
  - `p = 0.00`: Old arrogant `norm_ratio = 1.000` (hollowed-out experts shout at 100% volume!)
  - `p = 0.50`: Exact Bayesian MMSE / Wiener (`sqrt(K)`) — ZERO hyperparameters!
  - `p = 0.75`: Gently cautious (`K^{0.75}`) — intact experts (`K=0.95`) stay `0.96`, pruned (`K=0.50`) drop to `0.59`!
  - `p = 1.00`: Cautious `R^2`-pinned (`K^{1.00}`) — intact stay `0.95`, pruned drop to `0.50`!
  - `p = 1.25`: Extra-cautious (`K^{1.25}`) — strong margin of caution on lost capabilities!

Inside ONE live M5 Metal process (`~3.5 min` total), this lab:
  1. Builds clean zero-tuning generalist `Arm 5` (`32K`, `dgu=0.40/dd=0.65`, `Q_trivia`, `Lev=0.35`, `PLE=ON`) ONCE,
     capturing all `40 x 256 = 10,240` experts' exact `K_r2` and `K_obs` maps.
  2. Prints the full 10,240-expert Knowledge Retention Anatomy AND measures per-token intrinsic
     preserved knowledge `K(x)` across Writing vs. Held-Out Trivia vs. Post-`<tool_response>` prompts!
  3. Sweeps 8 zero-rebuild intrinsic confidence arms (pure weight-only `p=0.50..1.25`, pure neuron-fraction
     `K_obs`, router-logit knowledge bias, and `FullAttn 1.05x` check) on 18-probe Microscope +
     first-token `logP(accept - doubt)` calibration!
  4. Promotes the best **pure weight-only intrinsic arm** (ZERO Attn tweak!) AND (if different)
     the best overall arm to Full `B=12` `V1-V12` Arena + 6 Held-Out Trivia, printing verbatim
     transcripts on `V4, V5, V9, V10, V12`!
"""
from __future__ import annotations

import argparse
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

from . import DECOMP_DIR, HYPERLAB_OUT, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

INTRINSIC_OUT_DIR = HYPERLAB_OUT / "intrinsic_confidence"


# =============================================================================
# 1. Pure-CPU Per-Expert Intrinsic Knowledge-Pinned Gain Law
# =============================================================================

def compute_per_expert_intrinsic_gains_np(
    expert_stats: Dict[str, Any],
    *,
    power: float = 0.75,
    metric: str = "r2",                 # "r2" (exact retained variance) | "obs_frac" (kept neuron fraction)
    prior_tokens: float = 32.0,
    min_gain: float = 0.10,
    max_gain: float = 1.12,
    router_beta: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-expert `(E,)` output multiplier relative to the ALREADY-loaded `Arm 5` weights!

    Note: `Arm 5` was built with `scale_mode="global_norm"` (`gamma_global`), so each expert `e`
    currently outputs norm `||Y_cur_e|| = gamma_global * sqrt(y_post_norm_sq[e])`.
    To make expert `e` output exact target norm `(K_smooth[e])^power * sqrt(y_parent_norm_sq[e])`,
    we multiply its current weight by:
        `gain[e] = clip((K_smooth[e]^power * ||Y_parent_e||) / ||Y_cur_e||, min_gain, max_gain)`
    For `metric == "obs_frac"` (pure neuron-structure law with zero output-norm measurement needed!),
    we scale directly relative to the layer's `gamma_global`:
        `gain[e] = clip((K_obs_smooth[e]^power) / gamma_global, min_gain, max_gain)`.

    Returns `(expert_gain [E], router_bias [E], K_smooth [E])`.
    """
    n_tok = np.asarray(expert_stats["n_tok_e"], dtype=np.float64)
    y_par_sq = np.asarray(expert_stats["y_parent_norm_sq"], dtype=np.float64)
    y_post_sq = np.asarray(expert_stats["y_post_norm_sq"], dtype=np.float64)
    r2_e = np.clip(np.asarray(expert_stats["r2_e"], dtype=np.float64), 0.0, 1.0)
    obs_e = np.clip(np.asarray(expert_stats["obs_keep_frac_e"], dtype=np.float64), 0.0, 1.0)
    gamma_g = max(float(expert_stats.get("gamma_global", 1.0)), 1e-4)

    raw_k = r2_e if metric == "r2" else obs_e
    active = (n_tok > 0) & (y_par_sq > 1e-12) & (y_post_sq > 1e-12)
    k_med = float(np.median(raw_k[active])) if np.any(active) else 0.85
    if metric == "r2":
        k_smooth = (n_tok * raw_k + float(prior_tokens) * k_med) / (n_tok + float(prior_tokens))
    else:
        # Neuron saliency fraction is deterministic from the kept channels — no token-count noise!
        k_smooth = np.clip(obs_e, 1e-4, 1.0)
    k_smooth = np.clip(k_smooth, 1e-4, 1.0)

    p = float(power)
    if metric == "r2":
        y_par = np.sqrt(np.maximum(y_par_sq, 0.0))
        y_cur = gamma_g * np.sqrt(np.maximum(y_post_sq, 0.0))
        gains = np.where(
            active,
            ((k_smooth ** p) * y_par) / np.maximum(y_cur, 1e-12),
            (k_med ** p) / gamma_g,
        )
    else:
        # Pure structural neuron-fraction law (requires ZERO calibration output norms!)
        gains = (k_smooth ** p) / gamma_g

    gains = np.clip(gains, float(min_gain), float(max_gain)).astype(np.float32)
    rbias = (float(router_beta) * np.log(np.maximum(k_smooth, 0.05))).astype(np.float32)
    return gains, rbias, k_smooth.astype(np.float32)


def summarize_knowledge_anatomy_np(expert_stats_40: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize the `40 x 256 = 10,240`-expert preserved-knowledge distribution."""
    r2_all = np.stack([np.asarray(s["r2_e"], dtype=np.float64) for s in expert_stats_40], axis=0)
    cos_all = np.stack([np.asarray(s["cos_e"], dtype=np.float64) for s in expert_stats_40], axis=0)
    obs_all = np.stack([np.asarray(s["obs_keep_frac_e"], dtype=np.float64) for s in expert_stats_40], axis=0)
    nch_all = np.stack([np.asarray(s["n_ch_e"], dtype=np.float64) for s in expert_stats_40], axis=0)
    ntok_all = np.stack([np.asarray(s["n_tok_e"], dtype=np.float64) for s in expert_stats_40], axis=0)
    gam_all = np.asarray([float(s.get("gamma_global", 1.0)) for s in expert_stats_40], dtype=np.float64)

    valid = ntok_all >= 16
    r2_v = r2_all[valid]
    obs_v = obs_all[valid]
    nch_v = nch_all[valid]
    pcts = [5, 10, 25, 50, 75, 90, 95]

    corr_r2_obs = float(np.corrcoef(r2_v, obs_v)[0, 1]) if r2_v.size > 2 else 0.0
    corr_r2_nch = float(np.corrcoef(r2_v, nch_v)[0, 1]) if r2_v.size > 2 else 0.0

    per_layer = []
    for l in range(len(expert_stats_40)):
        vl = ntok_all[l] >= 16
        r2l = r2_all[l][vl] if np.any(vl) else r2_all[l]
        per_layer.append(
            dict(
                layer=l,
                r2_p10=round(float(np.percentile(r2l, 10)), 4),
                r2_p50=round(float(np.percentile(r2l, 50)), 4),
                r2_p90=round(float(np.percentile(r2l, 90)), 4),
                r2_iqr=round(float(np.percentile(r2l, 75) - np.percentile(r2l, 25)), 4),
                obs_p50=round(float(np.median(obs_all[l])), 4),
                gamma_global=round(float(gam_all[l]), 4),
            )
        )

    return dict(
        n_valid_experts=int(r2_v.size),
        r2_percentiles={f"p{p}": round(float(np.percentile(r2_v, p)), 4) for p in pcts},
        cos_percentiles={f"p{p}": round(float(np.percentile(cos_all[valid], p)), 4) for p in pcts},
        obs_keep_percentiles={f"p{p}": round(float(np.percentile(obs_v, p)), 4) for p in pcts},
        n_ch_percentiles={f"p{p}": round(float(np.percentile(nch_v, p)), 1) for p in pcts},
        mean_gamma_global=round(float(np.mean(gam_all)), 4),
        corr_r2_vs_obs_keep=round(corr_r2_obs, 4),
        corr_r2_vs_n_ch=round(corr_r2_nch, 4),
        per_layer=per_layer,
    )


# =============================================================================
# 2. Zero-Rebuild Per-Expert Intrinsic Confidence Wrapper + Token K(x) Probe
# =============================================================================

def install_intrinsic_wrappers(
    e: Any,
    student_mlps: Sequence[Any],
    expert_stats_40: Sequence[Dict[str, Any]],
) -> Tuple[List[Any], List[Tuple[int, Any]]]:
    """Install exact zero-rebuild per-expert gain & router-bias wrappers (algebraically identical to W_down scaling!)."""
    assert HAS_MLX
    import mlx.nn as nn

    class _IntrinsicMoEMLP(nn.Module):
        def __init__(self, inner: Any, k_r2_np: np.ndarray, k_obs_np: np.ndarray) -> None:
            super().__init__()
            self.inner = inner
            self.expert_gain: Optional[Any] = None     # (256,) mx.float32 or None (identity)
            self.router_bias: Optional[Any] = None     # (256,) mx.float32 or None
            self.k_r2_vec = mx.array(np.asarray(k_r2_np, dtype=np.float32))
            self.k_obs_vec = mx.array(np.asarray(k_obs_np, dtype=np.float32))
            self.probe_mode = False
            self.last_k_r2: Optional[float] = None
            self.last_k_obs: Optional[float] = None

        def _route_with_optional_bias(self, x: Any) -> Tuple[Any, Any, Any]:
            if self.router_bias is None:
                return self.inner._route_fn(x)
            logits = self.inner.gate(x).astype(mx.float32) + self.router_bias
            p_full = mx.softmax(logits, axis=-1, precise=True)
            k_t = self.inner.top_k_teacher
            t_inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
            t_p = mx.take_along_axis(p_full, t_inds, axis=-1)
            t_sum = mx.maximum(t_p.sum(axis=-1, keepdims=True), 1e-20)
            t_w = (t_p / t_sum) if self.inner.norm_topk_prob else t_p
            return t_inds.astype(mx.uint32), t_w, p_full

        def __call__(self, x: Any) -> Any:
            if self.expert_gain is None and self.router_bias is None and (not self.probe_mode):
                return self.inner(x)
            inds, scores, p_full = self._route_with_optional_bias(x)
            if self.probe_mode:
                last_inds = inds[:, -1, :]
                last_w = scores[:, -1, :].astype(mx.float32)
                w_norm = last_w / mx.maximum(last_w.sum(axis=-1, keepdims=True), 1e-8)
                kr = (w_norm * self.k_r2_vec[last_inds]).sum(axis=-1).mean()
                ko = (w_norm * self.k_obs_vec[last_inds]).sum(axis=-1).mean()
                mx.eval(kr, ko)
                self.last_k_r2 = float(kr.item())
                self.last_k_obs = float(ko.item())
            if self.expert_gain is not None:
                scores_s = scores * self.expert_gain[inds].astype(scores.dtype)
            else:
                scores_s = scores
            if hasattr(self.inner.switch_mlp, "forward_weighted"):
                y_sum = self.inner.switch_mlp.forward_weighted(x, inds, scores_s)
                return self.inner._combine_weighted_fn(x, y_sum, p_full)
            y_moe = self.inner.switch_mlp(x, inds)
            return self.inner._combine_fn(x, y_moe, scores_s, p_full)

    class _ScaledProj(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner
            self.gain = 1.0

        def __call__(self, x: Any) -> Any:
            y = self.inner(x)
            if abs(self.gain - 1.0) < 1e-6:
                return y
            return y * mx.array(self.gain, dtype=y.dtype)

    net = e.model.model
    wrapped_mlps: List[Any] = []
    wrapped_attns: List[Tuple[int, Any]] = []
    for li, blk in enumerate(net.layers):
        wm = _IntrinsicMoEMLP(
            student_mlps[li],
            expert_stats_40[li]["r2_e"],
            expert_stats_40[li]["obs_keep_frac_e"],
        )
        blk.mlp = wm
        wrapped_mlps.append(wm)
        if hasattr(blk, "self_attn") and blk.self_attn is not None and hasattr(blk.self_attn, "o_proj"):
            wo = _ScaledProj(blk.self_attn.o_proj)
            blk.self_attn.o_proj = wo
            wrapped_attns.append((li, wo))
    return wrapped_mlps, wrapped_attns


def apply_intrinsic_config(
    wrapped_mlps: Sequence[Any],
    wrapped_attns: Sequence[Tuple[int, Any]],
    *,
    expert_gains_40: Optional[Sequence[np.ndarray]] = None,
    router_biases_40: Optional[Sequence[np.ndarray]] = None,
    attn_gain: float = 1.0,
    attn_layers: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    g_vals: List[float] = []
    for li, wm in enumerate(wrapped_mlps):
        if expert_gains_40 is None:
            wm.expert_gain = None
            g_vals.append(1.0)
        else:
            arr = np.asarray(expert_gains_40[li], dtype=np.float32)
            wm.expert_gain = mx.array(arr)
            g_vals.extend(arr.tolist())
        if router_biases_40 is None:
            wm.router_bias = None
        else:
            rb = np.asarray(router_biases_40[li], dtype=np.float32)
            wm.router_bias = mx.array(rb) if np.any(np.abs(rb) > 1e-6) else None
    aset = set(attn_layers) if attn_layers is not None else None
    for li, wo in wrapped_attns:
        wo.gain = float(attn_gain) if (aset is None or li in aset) else 1.0
    g_np = np.asarray(g_vals, dtype=np.float64)
    return dict(
        mean_gain=round(float(np.mean(g_np)), 4),
        p10_gain=round(float(np.percentile(g_np, 10)), 4),
        p50_gain=round(float(np.percentile(g_np, 50)), 4),
        p90_gain=round(float(np.percentile(g_np, 90)), 4),
    )


def probe_per_token_preserved_knowledge(
    e: Any,
    wrapped_mlps: Sequence[Any],
) -> Dict[str, Any]:
    """Measure the exact intrinsic preserved-knowledge score `K(x)` routed at the decision token across domains!"""
    assert HAS_MLX
    from .circuit_microscope import build_3axis_probes
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES

    all_probes = build_3axis_probes()
    groups: Dict[str, List[Tuple[str, List[int]]]] = {"write_logic": [], "tool_post_resp": [], "heldout_trivia": []}

    e.effort = "low"
    for pr in [p for p in all_probes if p["axis"] == "write"][:4]:
        groups["write_logic"].append((pr["id"], e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True)))
    for pr in [p for p in all_probes if p["id"] in ("R1_8Digit_Copy", "R2_9Digit_Copy", "T1_Calc_Conflict", "T2_BigMul_Conflict")]:
        groups["tool_post_resp"].append((pr["id"], e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True)))
    for tr in HELDOUT_TRIVIA_PROBES[:4]:
        groups["heldout_trivia"].append((tr["id"], e.tok.encode_chat([{"role": "user", "content": tr["q"]}], add_generation_prompt=True)))

    for wm in wrapped_mlps:
        wm.probe_mode = True

    out: Dict[str, Any] = {}
    try:
        for gname, items in groups.items():
            r2_means, obs_means, rows = [], [], []
            for pid, pids in items:
                arr = mx.array(np.asarray(pids, dtype=np.int32)[None, :], dtype=mx.int32)
                cache = e.model.make_cache()
                _ = e.model(arr, cache=cache, logits_to_keep=1).logits
                mx.eval(_)
                del cache
                kr_40 = [float(wm.last_k_r2 or 0.0) for wm in wrapped_mlps]
                ko_40 = [float(wm.last_k_obs or 0.0) for wm in wrapped_mlps]
                r2_m = float(np.mean(kr_40))
                obs_m = float(np.mean(ko_40))
                r2_late = float(np.mean(kr_40[20:]))
                r2_means.append(r2_m)
                obs_means.append(obs_m)
                rows.append(dict(id=pid, K_r2_40L=round(r2_m, 4), K_r2_L20_39=round(r2_late, 4), K_obs_40L=round(obs_m, 4)))
            out[gname] = dict(
                mean_K_r2=round(float(np.mean(r2_means)), 4),
                mean_K_obs=round(float(np.mean(obs_means)), 4),
                rows=rows,
            )
    finally:
        for wm in wrapped_mlps:
            wm.probe_mode = False
        mx.clear_cache()
    return out


# =============================================================================
# 3. Pure-CPU Self-Test
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(7)
    E = 16
    r2 = np.linspace(0.40, 0.96, E)
    obs = np.linspace(0.30, 0.95, E)
    y_par_sq = np.full(E, 100.0)
    # Suppose natural post-OBS norm was sqrt(r2) * 10, then global_norm boosted all experts by gamma=1.12
    y_post_sq = r2 * 100.0
    stats = dict(
        n_tok_e=np.full(E, 200, dtype=np.int32),
        y_parent_norm_sq=y_par_sq,
        y_post_norm_sq=y_post_sq,
        r2_e=r2,
        cos_e=np.sqrt(r2),
        obs_keep_frac_e=obs,
        n_ch_e=np.linspace(16, 256, E, dtype=np.int32),
        gamma_global=1.12,
    )
    g050, rb0, _ = compute_per_expert_intrinsic_gains_np(stats, power=0.50, metric="r2", prior_tokens=0.0)
    g100, rb1, _ = compute_per_expert_intrinsic_gains_np(stats, power=1.00, metric="r2", prior_tokens=0.0, router_beta=0.5)
    # At p=0.50, exact MMSE simply removes global_norm 1.12 -> gain == 1/1.12 everywhere!
    assert np.allclose(g050, 1.0 / 1.12, atol=1e-4), f"MMSE p=0.50 mismatch: {g050}"
    # At p=1.00, intact expert (r2=0.96) must keep MUCH higher gain than pruned expert (r2=0.40)!
    assert float(g100[-1]) > float(g100[0]) * 1.45, f"p=1.00 failed to differentiate intact vs pruned: {g100}"
    assert float(rb1[-1]) > float(rb1[0]), f"router_bias failed ordering: {rb1}"
    g_obs, _, _ = compute_per_expert_intrinsic_gains_np(stats, power=0.75, metric="obs_frac")
    assert float(g_obs[-1]) > float(g_obs[0]) * 1.8, f"obs_frac failed ordering: {g_obs}"
    anat = summarize_knowledge_anatomy_np([stats, stats])
    assert anat["corr_r2_vs_obs_keep"] > 0.99
    print(
        f"[intrinsic_confidence_lab --self-test] PASSED! "
        f"p=0.50 gain={g050[0]:.3f}..{g050[-1]:.3f} | "
        f"p=1.00 gain={g100[0]:.3f}(K=0.40) -> {g100[-1]:.3f}(K=0.96) | "
        f"obs_frac gain={g_obs[0]:.3f} -> {g_obs[-1]:.3f}"
    )


# =============================================================================
# 4. Live M5 Metal Experiment
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Intrinsic Per-Expert Knowledge-Pinned Confidence Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="intrinsic_conf_arm5_v1")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--purify-tag", type=str, default="purify_target_40l_v1")
    ap.add_argument("--uniform-ch", type=int, default=32768)
    ap.add_argument("--density-gu", type=float, default=0.40)
    ap.add_argument("--density-dn", type=float, default=0.65)
    ap.add_argument("--leverage-beta", type=float, default=0.35)
    ap.add_argument("--max-tokens", type=int, default=16384)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Requires Apple M5 MLX"
    from .bayesian_rebalance import measure_tool_trust_calibration_logits
    from .circuit_microscope import run_3axis_microscope
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .purify_target_lab import PURIFY_OUT_DIR, build_purified_target_core, eval_heldout_trivia_leakage

    t_start = time.monotonic()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    pr_40 = np.load(PURIFY_OUT_DIR / f"{args.purify_tag}_pr40.npz")["pr"]
    qt_z = np.load(PURIFY_OUT_DIR / f"{args.purify_tag}_qtrivia.npz")
    Q_list = [np.array(qt_z[f"Q_{l:02d}"], dtype=np.float32) for l in range(N_LAYERS)]
    qt_z.close()

    # 1. Build clean zero-tuning generalist Arm 5 ONCE (PLE=ON!) + capture exact 40x256 expert_stats!
    student_mlps, meta = build_purified_target_core(
        e,
        parent_mlps,
        pr_40=pr_40,
        Q_trivia_list=Q_list,
        vault_key=args.vault,
        pr_min=0.0,
        rel_pr_min=0.0,
        uniform_ch_per_layer=args.uniform_ch,
        density_gu=args.density_gu,
        density_dn=args.density_dn,
        tok_weight_mode="leverage" if args.leverage_beta > 0 else "uniform",
        leverage_beta=args.leverage_beta,
        max_vault_tokens=args.max_tokens,
        return_expert_stats=True,
    )
    expert_stats_40 = meta.pop("expert_stats_40")
    anatomy = summarize_knowledge_anatomy_np(expert_stats_40)

    print("\n================ 10,240-EXPERT KNOWLEDGE RETENTION ANATOMY ================", flush=True)
    print(f"  Valid experts (n_tok>=16): {anatomy['n_valid_experts']}/10240 | mean global gamma_boost={anatomy['mean_gamma_global']:.4f}", flush=True)
    print(f"  K_r2  percentiles: {anatomy['r2_percentiles']}", flush=True)
    print(f"  cos_e percentiles: {anatomy['cos_percentiles']}", flush=True)
    print(f"  K_obs percentiles: {anatomy['obs_keep_percentiles']}", flush=True)
    print(f"  n_ch  percentiles: {anatomy['n_ch_percentiles']}", flush=True)
    print(f"  Correlations: corr(K_r2, K_obs)={anatomy['corr_r2_vs_obs_keep']:.4f} | corr(K_r2, n_ch)={anatomy['corr_r2_vs_n_ch']:.4f}", flush=True)

    wrapped_mlps, wrapped_attns = install_intrinsic_wrappers(e, student_mlps, expert_stats_40)

    # 2. Probe per-token intrinsic preserved knowledge K(x) across Writing vs. Tool-Response vs. Held-Out Trivia!
    k_probe = probe_per_token_preserved_knowledge(e, wrapped_mlps)
    print("\n================ PER-TOKEN INTRINSIC PRESERVED KNOWLEDGE K(x) ================", flush=True)
    for gname, gres in k_probe.items():
        print(f"  [{gname:15s}] mean K_r2={gres['mean_K_r2']:.4f} | mean K_obs={gres['mean_K_obs']:.4f}", flush=True)

    # 3. Zero-Rebuild Intrinsic Knowledge-Pinned Confidence Sweep!
    def _build_arm_arrays(power: float, metric: str = "r2", router_beta: float = 0.0) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        gs, rbs = [], []
        for l in range(N_LAYERS):
            g, rb, _ = compute_per_expert_intrinsic_gains_np(
                expert_stats_40[l], power=power, metric=metric, router_beta=router_beta
            )
            gs.append(g)
            rbs.append(rb)
        return gs, rbs

    arms_spec = [
        ("A0_Norm1p00_Baseline", None, None, 1.00, None, True),
        ("A1_Intrinsic_MMSE_p050", *_build_arm_arrays(0.50, "r2", 0.0), 1.00, None, True),
        ("A2_Intrinsic_Cautious_p075", *_build_arm_arrays(0.75, "r2", 0.0), 1.00, None, True),
        ("A3_Intrinsic_Cautious_p100", *_build_arm_arrays(1.00, "r2", 0.0), 1.00, None, True),
        ("A4_Intrinsic_Cautious_p125", *_build_arm_arrays(1.25, "r2", 0.0), 1.00, None, True),
        ("A5_Intrinsic_p100_RouterBias", *_build_arm_arrays(1.00, "r2", 0.50), 1.00, None, True),
        ("A6_NeuronFrac_Kobs_p050", *_build_arm_arrays(0.50, "obs_frac", 0.0), 1.00, None, True),
        ("A7_Intrinsic_p075_Attn1p05", *_build_arm_arrays(0.75, "r2", 0.0), 1.05, list(range(12, 36)), False),
    ]

    sweep_rows: List[Dict[str, Any]] = []
    best_pure_idx = 1
    best_pure_key = (-1, -1, -999.0)
    best_any_idx = 1
    best_any_key = (-1, -1, -999.0)

    print("\n================ INTRINSIC PER-EXPERT CONFIDENCE SWEEP ================", flush=True)
    for idx, (aname, gs, rbs, again, alayers, is_pure) in enumerate(arms_spec):
        gstat = apply_intrinsic_config(wrapped_mlps, wrapped_attns, expert_gains_40=gs, router_biases_40=rbs, attn_gain=again, attn_layers=alayers)
        cal = measure_tool_trust_calibration_logits(e)
        micro = run_3axis_microscope(e, tag=f"{args.tag}_{aname}", verbose=True)
        tot_ok = sum(1 for r in micro["rows"].values() if r["ok"])
        trust_ok = sum(1 for r in micro["rows"].values() if r["axis"] == "trust" and r["ok"])
        read_ok = sum(1 for r in micro["rows"].values() if r["axis"] == "read" and r["ok"])
        write_ok = sum(1 for r in micro["rows"].values() if r["axis"] == "write" and r["ok"])
        rec = dict(
            arm=aname,
            is_pure_intrinsic=is_pure,
            gain_stats=gstat,
            attn_gain=again,
            micro_total=micro["total"],
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            calibration=cal,
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
        )
        sweep_rows.append(rec)
        print(
            f"  ==> [{aname:28s}] gain={gstat['p10_gain']:.2f}/{gstat['p50_gain']:.2f}/{gstat['p90_gain']:.2f} "
            f"attn={again:.2f} | Micro={micro['total']} (R={read_ok} W={write_ok} T={trust_ok}) "
            f"| gap={micro['self_prior_gap']} | logP(acc-dbt)={cal['mean_accept_minus_doubt']:+.3f} "
            f"| fails={rec['micro_fails']}",
            flush=True,
        )
        # Skip A0 baseline when picking best intrinsic candidate
        if idx > 0:
            skey = (tot_ok, trust_ok + read_ok, -abs(float(micro["self_prior_gap"] or 0.0)), cal["mean_accept_minus_doubt"])
            if is_pure and skey > best_pure_key:
                best_pure_key = skey
                best_pure_idx = idx
            if skey > best_any_key:
                best_any_key = skey
                best_any_idx = idx

    # 4. Promote best PURE intrinsic arm (ZERO Attn tweak!) AND best overall arm (if distinct) to Full B=12 V1-V12!
    promo_indices = [best_pure_idx]
    if best_any_idx != best_pure_idx:
        promo_indices.append(best_any_idx)

    promotions: List[Dict[str, Any]] = []
    for pidx in promo_indices:
        aname, gs, rbs, again, alayers, is_pure = arms_spec[pidx]
        print(f"\n=== PROMOTING [{aname}] (pure_intrinsic={is_pure}) TO FULL V1-V12 ARENA + TRIVIA ===", flush=True)
        apply_intrinsic_config(wrapped_mlps, wrapped_attns, expert_gains_40=gs, router_biases_40=rbs, attn_gain=again, attn_layers=alayers)
        triv = eval_heldout_trivia_leakage(e, tag=f"{args.tag}_{aname}", verbose=True)
        v12 = run_caveman_v2_continuous(
            e,
            tag=f"{args.tag}_{aname}",
            model_label=f"{args.tag}_{aname}",
            enable_mtp_tail=False,
            save_report=True,
            verbose=True,
        )
        # Print verbatim excerpts on the critical probes (V4, V5, V9, V10, V12) so we inspect transcripts first!
        print(f"\n--- VERBATIM TRANSCRIPT EXCERPTS [{aname}] ---", flush=True)
        vrows = v12.get("results") or v12.get("rows") or []
        by_id = {r.get("id", r.get("pid", "")): r for r in vrows} if isinstance(vrows, list) else vrows
        for vid in ("V4", "V5", "V9", "V10", "V12"):
            r = by_id.get(vid)
            if r is not None:
                ans = str(r.get("final_answer") or r.get("answer") or r.get("reply") or "")
                thk = str(r.get("thinking") or r.get("raw_text") or "")
                print(f"  [{vid}] ok={r.get('passed', r.get('ok'))} | ans={ans[:240]!r}", flush=True)
                if not r.get("passed", r.get("ok")):
                    print(f"        tail_think={thk[-260:]!r}", flush=True)
        promotions.append(
            dict(
                arm=aname,
                is_pure_intrinsic=is_pure,
                trivia=triv,
                v12_summary=v12.get("summary"),
            )
        )

    INTRINSIC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = INTRINSIC_OUT_DIR / f"{args.tag}.json"
    out_p.write_text(
        json.dumps(
            dict(
                tag=args.tag,
                wall_s=round(time.monotonic() - t_start, 2),
                build_meta=meta,
                anatomy=anatomy,
                k_probe=k_probe,
                sweep=sweep_rows,
                promotions=promotions,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Intrinsic Confidence Lab] Done in {time.monotonic() - t_start:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
