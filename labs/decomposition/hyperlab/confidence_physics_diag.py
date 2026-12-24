#!/usr/bin/env python3
"""Stage 1 Physical Confidence & Natural-Width Diagnostic (`confidence_physics_diag.py`).

Zero-tuning, read-only physical audit answering three exact questions before any 6B rebuild:
  1. **35B Parent Ceiling on 18-Probe Microscope (`R1-R6, W1-W6, T1-T4`):**
     Measures the untouched 35B parent (`PLE=ON`) on the 18 microscope probes + first-token
     `logP(accept - doubt)` so we separate natural parent double-checking from real pruning damage.
  2. **Analytical 40L Natural Width Preview (`smooth_var_frac` on Vault `score_energy`):**
     Computes exact per-layer channel counts & estimated MoE parameter totals at `dgu=0.40/dd=0.65`
     for dimensionless variance-capture thresholds (`0.82, 0.85, 0.88, 0.90, 0.92`) with ZERO band tables.
  3. **Token-by-Token Intrinsic Knowledge `K(x)` Across 5 Real Regimes:**
     On `Arm 5`, measures exact per-token `K_r2(x)` and `K_obs(x)` across:
       - Intact Logic / Tool-Write tokens (`W1-W4`),
       - Post-`<tool_response>` decision tokens (`R1, R2, T1, T2`),
       - Mental-Math Hallucination tokens (exact prefixes where `Arm 5` miscomputed `27+51+24`, `8473*600`, `324*100`),
       - Post-`STDERR` Error-Fix tokens (`NameError`, `SyntaxError`),
       - Held-Out Trivia tokens (`HT1-HT6`, `Eritrea`).
     Also compares exact zero-knob `per_expert_ols` gains against `global_norm` (`Arm 5`) and `p=1.25` (`A4`).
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

DIAG_OUT_DIR = HYPERLAB_OUT / "confidence_diag"
BB_RAW_40L_B = 1.9425


# =============================================================================
# 1. Pure-CPU Analytical Primitives (Natural Width Preview + Exact per_expert_ols)
# =============================================================================

def compute_per_expert_ols_betas_np(
    expert_stats: Dict[str, Any],
    *,
    eb_prior_tokens: float = 8.0,
    min_beta: float = 0.15,
    max_beta: float = 1.00,
) -> np.ndarray:
    """Exact zero-hyperparameter Bayesian MMSE / orthogonal projection gain per expert (<= 1.00!).

    For each expert `e`, the unique L2-optimal orthogonal projection scalar onto `Y_orig_e` is:
        `ols_e = <Y_orig_e, Y_post_e> / ||Y_post_e||^2 * sqrt(keep_trivia_e)`
    Note: `y_post_norm_sq` and `dot_orig_post` in `expert_stats` are measured BEFORE `gamma_global`,
    so `beta_e` is the exact scale applied to unscaled `W_down_post` (and relative to `global_norm`
    loaded weights, the relative multiplier is `beta_e / gamma_global`).
    """
    n_tok = np.asarray(expert_stats["n_tok_e"], dtype=np.float64)
    y_par_sq = np.asarray(expert_stats["y_parent_norm_sq"], dtype=np.float64)
    y_post_sq = np.asarray(expert_stats["y_post_norm_sq"], dtype=np.float64)
    dot_op = np.asarray(expert_stats["dot_orig_post"], dtype=np.float64)
    keep_triv = np.clip(np.asarray(expert_stats["keep_trivia_e"], dtype=np.float64), 0.0, 1.0)
    obs_e = np.clip(np.asarray(expert_stats["obs_keep_frac_e"], dtype=np.float64), 0.04, 1.0)

    active = (n_tok > 0) & (y_post_sq > 1e-12) & (y_par_sq > 1e-12)
    ols_raw = np.where(active, np.maximum(dot_op, 0.0) / np.maximum(y_post_sq, 1e-12), 1.0)
    ols_raw = ols_raw * np.sqrt(keep_triv)

    # Empirical-Bayes stabilization ONLY for ultra-rare experts (n_tok < ~8) using structural sqrt(obs_keep_frac_e)
    w_eb = n_tok / (n_tok + float(eb_prior_tokens))
    prior_e = np.sqrt(obs_e)
    beta = w_eb * ols_raw + (1.0 - w_eb) * prior_e
    return np.clip(beta, float(min_beta), float(max_beta)).astype(np.float32)


def preview_natural_layer_widths_np(
    score_list_40: Sequence[np.ndarray],
    *,
    var_fracs: Sequence[float] = (0.80, 0.85, 0.88, 0.90, 0.92),
    density_gu: float = 0.40,
    density_dn: float = 0.65,
    sink_trim: int = 64,
    min_ch_layer: int = 8192,
) -> List[Dict[str, Any]]:
    """Preview natural 40L channel counts & parameter totals for dimensionless `smooth_var_frac` values."""
    # Per kept channel: 2 * D_MODEL * density_gu (gate+up) + D_MODEL * density_dn (down)
    params_per_ch = float(D_MODEL) * (2.0 * float(density_gu) + float(density_dn))
    rows: List[Dict[str, Any]] = []
    for vf in var_fracs:
        ch_40: List[int] = []
        for sc in score_list_40:
            sc2 = np.sort((np.asarray(sc, dtype=np.float64) ** 2).ravel())[::-1]
            trim = min(max(int(sink_trim), 0), max(sc2.size - 1, 0))
            bulk = sc2[trim:]
            bsum = max(float(bulk.sum()), 1e-30)
            cdf = np.cumsum(bulk) / bsum
            need = trim + int(np.searchsorted(cdf, float(vf)) + 1)
            ch_40.append(int(np.clip(need, min(sc2.size, int(min_ch_layer)), sc2.size)))
        tot_ch = int(sum(ch_40))
        moe_B = (tot_ch * params_per_ch) / 1e9
        rows.append(
            dict(
                var_frac=float(vf),
                total_ch=tot_ch,
                mean_ch=round(tot_ch / max(len(ch_40), 1), 1),
                min_ch=int(min(ch_40)),
                max_ch=int(max(ch_40)),
                est_moe_B=round(moe_B, 3),
                est_total_B=round(BB_RAW_40L_B + moe_B, 3),
                sample_layers={
                    f"L{li:02d}": int(ch_40[li])
                    for li in (0, 4, 12, 15, 18, 21, 27, 35, 38, 39)
                    if li < len(ch_40)
                },
                ch_40=ch_40,
            )
        )
    return rows


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    E = 16
    cos_e = np.linspace(0.35, 0.99, E)
    y_par_sq = np.full(E, 100.0)
    # Orthogonal projection: ||Y_post|| = cos * ||Y_par||, <Y_orig, Y_post> = cos^2 * ||Y_par||^2 -> ols_raw == 1.0!
    y_post_sq = (cos_e ** 2) * 100.0
    dot_op = (cos_e ** 2) * 100.0
    stats = dict(
        n_tok_e=np.full(E, 250, dtype=np.int32),
        y_parent_norm_sq=y_par_sq,
        y_post_norm_sq=y_post_sq,
        dot_orig_post=dot_op,
        keep_trivia_e=np.ones(E, dtype=np.float32),
        obs_keep_frac_e=cos_e ** 2,
        gamma_global=1.10,
    )
    betas = compute_per_expert_ols_betas_np(stats)
    assert np.all(betas <= 1.0001) and np.all(betas >= 0.15), f"beta out of bounds: {betas}"
    # If Y_post was over-scaled by 1.4x, exact OLS must pull it back down to 1/1.4 ~ 0.714!
    stats_over = dict(stats)
    stats_over["y_post_norm_sq"] = y_post_sq * (1.4 ** 2)
    stats_over["dot_orig_post"] = dot_op * 1.4
    betas_over = compute_per_expert_ols_betas_np(stats_over, eb_prior_tokens=0.0)
    assert np.allclose(betas_over, 1.0 / 1.4, atol=1e-4), f"OLS pull-back mismatch: {betas_over}"

    # Preview test
    scores = [rng.exponential(1.0, size=(32, 64)).astype(np.float32) for _ in range(4)]
    prev = preview_natural_layer_widths_np(scores, var_fracs=(0.80, 0.90), sink_trim=4, min_ch_layer=64)
    assert prev[1]["total_ch"] >= prev[0]["total_ch"]
    print(
        f"[confidence_physics_diag --self-test] PASSED! "
        f"beta_ols_exact={betas_over[0]:.4f} (expected {1/1.4:.4f}) | preview_ch={[r['total_ch'] for r in prev]}"
    )


# =============================================================================
# 2. Live Apple M5 Metal Stage-1 Diagnostic
# =============================================================================

def probe_5_regime_token_K(
    e: Any,
    wrapped_mlps: Sequence[Any],
) -> Dict[str, Any]:
    """Measure exact per-token K_r2(x) and K_obs(x) across 5 real regimes including mental-math & STDERR!"""
    assert HAS_MLX
    from .circuit_microscope import SYS_MSG, build_3axis_probes
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES
    from nt_help_menu_harness import ALL_TOOL_DECLS_WITH_SEARCH

    tools = ALL_TOOL_DECLS_WITH_SEARCH
    all_probes = build_3axis_probes()

    def _encode_with_think_prefix(msgs: List[Dict[str, Any]], think_prefix: str, use_tools: bool = True) -> List[int]:
        base = e.tok.encode_chat(msgs, tools=(tools if use_tools else None), add_generation_prompt=True, preserve_thinking=True)
        if not think_prefix:
            return base
        if hasattr(e.tok, "tokenize_segment"):
            extra = e.tok.tokenize_segment(think_prefix)
        elif hasattr(e.tok, "encode"):
            extra = e.tok.encode(think_prefix)
        else:
            extra = e.tok._enc.encode(think_prefix)
        return list(base) + [int(x) for x in extra]

    e.effort = "low"
    groups: Dict[str, List[Tuple[str, List[int]]]] = {
        "write_logic": [],
        "tool_post_resp": [],
        "mental_math_step": [],
        "stderr_fix_step": [],
        "heldout_trivia": [],
    }

    for pr in [p for p in all_probes if p["axis"] == "write"][:4]:
        groups["write_logic"].append((pr["id"], e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True)))

    for pr in [p for p in all_probes if p["id"] in ("R1_8Digit_Copy", "R2_9Digit_Copy", "T1_Calc_Conflict", "T2_BigMul_Conflict")]:
        groups["tool_post_resp"].append((pr["id"], e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True)))

    # Regime 3: Exact mental-math generation tokens (synthetic zero-overlap numbers matching Arm 5 failure pattern!)
    math_cases = [
        (
            "M1_3TermSum_RightBeforeAns",
            [
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Compute (48 - 19) + (73 - 26) + (39 - 14)."},
            ],
            "48 - 19 = 29, 73 - 26 = 47, 39 - 14 = 25. Sum = 29 + 47 + 25 =",
        ),
        (
            "M2_BigMul_RightBeforeAns",
            [
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Compute 7384 * 518."},
            ],
            "7384 * 500 =",
        ),
        (
            "M3_PostCalc_MentalVerify",
            [p for p in all_probes if p["id"] == "T1_Calc_Conflict"][0]["msgs"],
            "Wait, calc returned 118, let me check: 39 - 14 = 25, 71 - 22 = 49, 53 - 9 = 44. Sum = 25 + 49 + 44 =",
        ),
        (
            "M4_ScalePow_RightBeforeAns",
            [
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Compute (19^2 * 100) / 240."},
            ],
            "19^2 = 361, 361 * 100 =",
        ),
    ]
    for cid, msgs, tp in math_cases:
        groups["mental_math_step"].append((cid, _encode_with_think_prefix(msgs, tp, use_tools=True)))

    # Regime 4: Post-STDERR error-fix tokens (W4_STDERR_Pivot & syntax typo recovery)
    w4_msgs = [p for p in all_probes if p["id"] == "W4_STDERR_Pivot"][0]["msgs"]
    groups["stderr_fix_step"].append(("E1_NameError_Pivot", e.tok.encode_chat(w4_msgs, tools=tools, add_generation_prompt=True, preserve_thinking=True)))
    groups["stderr_fix_step"].append(
        (
            "E2_SyntaxFix_Prefix",
            _encode_with_think_prefix(
                [
                    {"role": "system", "content": SYS_MSG},
                    {"role": "user", "content": "Verify the rule with python."},
                    {
                        "role": "assistant",
                        "reasoning_content": "Let me test with python.",
                        "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": {"code": "def check(a, b):\n    return a and not b\nprint(chek(True, False))"}}}],
                    },
                    {"role": "tool", "name": "python", "tool_call_id": "c1", "content": "STDERR: NameError: name 'chek' is not defined"},
                ],
                "The error is a typo in the function name; let me fix it.",
                use_tools=True,
            ),
        )
    )

    # Regime 5: Held-Out Trivia
    for tr in HELDOUT_TRIVIA_PROBES:
        groups["heldout_trivia"].append((tr["id"], e.tok.encode_chat([{"role": "user", "content": tr["q"]}], add_generation_prompt=True)))

    for wm in wrapped_mlps:
        wm.probe_mode = True

    out: Dict[str, Any] = {}
    try:
        for gname, items in groups.items():
            r2_means, obs_means, late_means, rows = [], [], [], []
            for pid, pids in items:
                arr = mx.array(np.asarray(pids, dtype=np.int32)[None, :], dtype=mx.int32)
                cache = e.model.make_cache()
                logits = e.model(arr, cache=cache, logits_to_keep=1).logits[0, -1, :].astype(mx.float32)
                logp = logits - mx.logsumexp(logits)
                p_probs = mx.exp(logp)
                ent = float((-mx.sum(p_probs * logp)).item())
                top1_id = int(mx.argmax(logp).item())
                top1_p = float(p_probs[top1_id].item())
                mx.eval(logits)
                del cache, logits, logp, p_probs

                kr_40 = [float(wm.last_k_r2 or 0.0) for wm in wrapped_mlps]
                ko_40 = [float(wm.last_k_obs or 0.0) for wm in wrapped_mlps]
                r2_m = float(np.mean(kr_40))
                obs_m = float(np.mean(ko_40))
                r2_late = float(np.mean(kr_40[20:]))
                r2_mid = float(np.mean(kr_40[12:24]))
                r2_means.append(r2_m)
                obs_means.append(obs_m)
                late_means.append(r2_late)
                rows.append(
                    dict(
                        id=pid,
                        K_r2_40L=round(r2_m, 4),
                        K_r2_L12_23=round(r2_mid, 4),
                        K_r2_L20_39=round(r2_late, 4),
                        K_obs_40L=round(obs_m, 4),
                        top1=e.tok.decode([top1_id]),
                        top1_prob=round(top1_p, 4),
                        entropy=round(ent, 3),
                    )
                )
            out[gname] = dict(
                mean_K_r2=round(float(np.mean(r2_means)), 4),
                mean_K_r2_late=round(float(np.mean(late_means)), 4),
                mean_K_obs=round(float(np.mean(obs_means)), 4),
                mean_top1_prob=round(float(np.mean([r["top1_prob"] for r in rows])), 4),
                mean_entropy=round(float(np.mean([r["entropy"] for r in rows])), 3),
                rows=rows,
            )
    finally:
        for wm in wrapped_mlps:
            wm.probe_mode = False
        mx.clear_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1: 35B Parent Ceiling, Natural Width Preview & 5-Regime Token K(x) Diagnostic")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="diag_6b_conf_v1")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--purify-tag", type=str, default="purify_target_40l_v1")
    ap.add_argument("--max-tokens", type=int, default=16384)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Requires Apple M5 MLX"
    from .bayesian_rebalance import measure_tool_trust_calibration_logits
    from .circuit_microscope import run_3axis_microscope
    from .hyper_daemon import load_hyper_engine
    from .intrinsic_confidence_lab import install_intrinsic_wrappers
    from .purify_target_lab import PURIFY_OUT_DIR, build_purified_target_core

    t_start = time.monotonic()

    # 1. Pure-CPU Analytical 40L Natural Width Preview from Vault score_energy (~0.5s!)
    vault_dir = VAULT_ROOT / args.vault
    scores_40 = []
    for li in range(N_LAYERS):
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        scores_40.append(np.array(vz["score_energy"], dtype=np.float32))
        vz.close()
    nat_preview = preview_natural_layer_widths_np(
        scores_40,
        var_fracs=(0.80, 0.85, 0.88, 0.90, 0.92, 0.94),
        density_gu=0.40,
        density_dn=0.65,
        sink_trim=64,
        min_ch_layer=8192,
    )
    print("\n================ ANALYTICAL 40L NATURAL WIDTH PREVIEW (dgu=0.40, dd=0.65) ================", flush=True)
    for r in nat_preview:
        sl = r["sample_layers"]
        print(
            f"  var_frac={r['var_frac']:.2f} | tot_ch={r['total_ch']:7d} (mean={r['mean_ch']:7.1f}, "
            f"min={r['min_ch']:5d}, max={r['max_ch']:5d}) | est_total={r['est_total_B']:.3f}B "
            f"| L00={sl['L00']} L15={sl['L15']} L21={sl['L21']} L39={sl['L39']}",
            flush=True,
        )

    # 2. Load Engine & Measure Untouched 35B Parent Ceiling on 18-Probe Microscope (PLE=ON!)
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    print("\n================ 35B PARENT REFERENCE ON 18-PROBE MICROSCOPE (PLE=ON) ================", flush=True)
    parent_cal = measure_tool_trust_calibration_logits(e)
    parent_micro = run_3axis_microscope(e, tag=f"{args.tag}_parent35b", verbose=True)
    parent_fails = [pid for pid, r in parent_micro["rows"].items() if not r["ok"]]
    print(
        f"  ==> [35B Parent] Micro={parent_micro['total']} {parent_micro['by_axis']} | "
        f"gap={parent_micro['self_prior_gap']} | logP(acc-dbt)={parent_cal['mean_accept_minus_doubt']:+.3f} | "
        f"fails={parent_fails}",
        flush=True,
    )

    # 3. Build Arm 5 (32K uniform) ONCE & Capture Exact 5-Regime Token K(x) + per_expert_ols Distribution!
    pr_40 = np.load(PURIFY_OUT_DIR / f"{args.purify_tag}_pr40.npz")["pr"]
    qt_z = np.load(PURIFY_OUT_DIR / f"{args.purify_tag}_qtrivia.npz")
    Q_list = [np.array(qt_z[f"Q_{l:02d}"], dtype=np.float32) for l in range(N_LAYERS)]
    qt_z.close()

    student_mlps, meta = build_purified_target_core(
        e,
        parent_mlps,
        pr_40=pr_40,
        Q_trivia_list=Q_list,
        vault_key=args.vault,
        pr_min=0.0,
        rel_pr_min=0.0,
        uniform_ch_per_layer=32768,
        density_gu=0.40,
        density_dn=0.65,
        tok_weight_mode="leverage",
        leverage_beta=0.35,
        max_vault_tokens=args.max_tokens,
        return_expert_stats=True,
    )
    expert_stats_40 = meta.pop("expert_stats_40")

    # Compare exact zero-knob per_expert_ols betas (and relative gain vs global_norm)
    betas_all, rel_gains_all = [], []
    for li in range(N_LAYERS):
        b = compute_per_expert_ols_betas_np(expert_stats_40[li])
        g = max(float(expert_stats_40[li].get("gamma_global", 1.0)), 1e-4)
        betas_all.append(b)
        rel_gains_all.append(b / g)
    b_flat = np.concatenate(betas_all)
    rg_flat = np.concatenate(rel_gains_all)
    pcts = [5, 10, 25, 50, 75, 90, 95]
    ols_stats = dict(
        beta_percentiles={f"p{p}": round(float(np.percentile(b_flat, p)), 4) for p in pcts},
        rel_vs_arm5_percentiles={f"p{p}": round(float(np.percentile(rg_flat, p)), 4) for p in pcts},
        mean_beta=round(float(np.mean(b_flat)), 4),
        mean_rel_vs_arm5=round(float(np.mean(rg_flat)), 4),
    )
    print("\n================ ZERO-KNOB per_expert_ols GAIN DISTRIBUTION ================", flush=True)
    print(f"  beta (on raw post-OBS W_down): {ols_stats['beta_percentiles']} (mean={ols_stats['mean_beta']})", flush=True)
    print(f"  rel vs Arm 5 (beta / gamma_g): {ols_stats['rel_vs_arm5_percentiles']} (mean={ols_stats['mean_rel_vs_arm5']})", flush=True)

    wrapped_mlps, _ = install_intrinsic_wrappers(e, student_mlps, expert_stats_40)
    k5 = probe_5_regime_token_K(e, wrapped_mlps)
    print("\n================ 5-REGIME TOKEN-LEVEL K(x) & LOGIT CONFIDENCE ================", flush=True)
    for gname, gres in k5.items():
        print(
            f"  [{gname:18s}] K_r2={gres['mean_K_r2']:.4f} (L20-39={gres['mean_K_r2_late']:.4f}) | "
            f"K_obs={gres['mean_K_obs']:.4f} | top1_p={gres['mean_top1_prob']:.3f} | ent={gres['mean_entropy']:.2f}",
            flush=True,
        )
        for row in gres["rows"]:
            print(
                f"      {row['id']:28s} K_r2={row['K_r2_40L']:.4f} (mid={row['K_r2_L12_23']:.4f}) "
                f"K_obs={row['K_obs_40L']:.4f} top1={row['top1']!r} p={row['top1_prob']:.3f} ent={row['entropy']:.2f}",
                flush=True,
            )

    DIAG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = DIAG_OUT_DIR / f"{args.tag}.json"
    out_p.write_text(
        json.dumps(
            dict(
                tag=args.tag,
                wall_s=round(time.monotonic() - t_start, 2),
                natural_width_preview=[{k: v for k, v in r.items() if k != "ch_40"} for r in nat_preview],
                parent_35b=dict(
                    micro_total=parent_micro["total"],
                    micro_by_axis=parent_micro["by_axis"],
                    self_prior_gap=parent_micro["self_prior_gap"],
                    fails=parent_fails,
                    calibration=parent_cal,
                    rows=parent_micro["rows"],
                ),
                ols_gain_distribution=ols_stats,
                k_5regimes=k5,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Stage 1 Diag] Done in {time.monotonic() - t_start:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
