#!/usr/bin/env python3
"""Bayesian / Wiener Internal-Prior vs. External-Evidence Gain Rebalance Lab (`bayesian_rebalance.py`).

Directly tests Shonu's Confidence-Recalibration hypothesis (ZERO prompts, ZERO SGD, ZERO hacks):
  When MoE is compressed from 32B -> ~3-4B, its signal-to-noise drops (relative error `r_l`),
  so the exact MMSE / Wiener-optimal gain is `gamma_l = sqrt(1 - r_l^2) < 1.0` — NOT `1.000`!
  Forcing `norm_ratio = 1.000` amplifies the degraded internal prior by `1 / sqrt(1 - r_l^2)`
  above its Bayesian precision, causing it to shout over external `<tool_response>` evidence
  (triggering compulsive `"Let me verify manually"` loops on `R1, R2, T1, V9, V10`).

Sweeps 5 zero-rebuild gain points in `< 75s` inside ONE live M5 Metal process:
  1. `G0_Norm1p00`       : `gamma_l = 1.00` (current over-amplified `norm_ratio = 1.000` baseline)
  2. `G1_Wiener_MMSE`    : `gamma_l = sqrt(1 - r_l^2)` (exact zero-hyperparameter Wiener MMSE gain!)
  3. `G2_Wiener_0p94`    : `gamma_l = 0.94 * sqrt(1 - r_l^2)`
  4. `G3_Wiener_0p88`    : `gamma_l = 0.88 * sqrt(1 - r_l^2)`
  5. `G4_Wiener_Attn1p05`: `gamma_l = sqrt(1 - r_l^2)` + `1.05x` gain on the 10 `FullAttn` `o_proj` layers

Tracks BOTH:
  - 18-Probe Read/Write/Tool-Trust Microscope (`R1-R6`, `W1-W6`, `T1-T4`),
  - Analytical First-Token Calibration Margin after `<tool_response>` (`log P(accept/answer)` vs `log P("Let"/"Wait")`!),
  - Full `B=12` `V1-V12` Arena + 6 Held-Out Trivia on the winning Bayesian gain!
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

REBAL_OUT_DIR = HYPERLAB_OUT / "bayesian_rebalance"


# =============================================================================
# 1. Pure-CPU Wiener / Bayesian Gain Formula
# =============================================================================

def compute_wiener_gains_np(
    layer_rels: Sequence[float],
    *,
    mult: float = 1.0,
    min_gain: float = 0.50,
    max_gain: float = 1.05,
) -> np.ndarray:
    """Exact Wiener / MMSE precision-weighted gain `gamma_l = mult * sqrt(max(1 - r_l^2, 0))`."""
    r = np.clip(np.asarray(layer_rels, dtype=np.float64), 0.0, 0.99)
    g = float(mult) * np.sqrt(np.maximum(1.0 - r * r, 0.0))
    return np.clip(g, float(min_gain), float(max_gain)).astype(np.float32)


# =============================================================================
# 2. Zero-Rebuild In-Place Gain Wrappers (`moe_gain` & `FullAttn o_proj` gain)
# =============================================================================

def install_gain_wrappers(e: Any, student_mlps: Sequence[Any]) -> Tuple[List[Any], List[Tuple[int, Any]]]:
    """Wrap each `HyperSinkMLPBlock` & `FullAttn.o_proj` with an instant 0-copy scalar gain knob."""
    assert HAS_MLX
    import mlx.nn as nn

    class _ScaledMoEMLP(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner
            self.moe_gain = 1.0

        def __call__(self, x: Any) -> Any:
            if abs(self.moe_gain - 1.0) < 1e-6:
                return self.inner(x)
            inds, scores, p_full = self.inner._route_fn(x)
            scores_s = scores * mx.array(self.moe_gain, dtype=scores.dtype)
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
        wm = _ScaledMoEMLP(student_mlps[li])
        blk.mlp = wm
        wrapped_mlps.append(wm)
        if hasattr(blk, "self_attn") and blk.self_attn is not None and hasattr(blk.self_attn, "o_proj"):
            wo = _ScaledProj(blk.self_attn.o_proj)
            blk.self_attn.o_proj = wo
            wrapped_attns.append((li, wo))
    return wrapped_mlps, wrapped_attns


def set_gains(
    wrapped_mlps: Sequence[Any],
    wrapped_attns: Sequence[Tuple[int, Any]],
    moe_gains: Sequence[float],
    attn_gain: float = 1.0,
    attn_layers: Optional[Sequence[int]] = None,
) -> None:
    for wm, g in zip(wrapped_mlps, moe_gains):
        wm.moe_gain = float(g)
    aset = set(attn_layers) if attn_layers is not None else None
    for li, wo in wrapped_attns:
        wo.gain = float(attn_gain) if (aset is None or li in aset) else 1.0


def measure_tool_trust_calibration_logits(e: Any) -> Dict[str, Any]:
    """Measure exact first-token log-prob calibration after `<tool_response>` on R1, R2, T1, T2."""
    assert HAS_MLX
    from .circuit_microscope import build_3axis_probes

    probes = {p["id"]: p for p in build_3axis_probes()}
    target_pids = ("R1_8Digit_Copy", "R2_9Digit_Copy", "T1_Calc_Conflict", "T2_BigMul_Conflict")

    def _tok_id(s: str) -> Optional[int]:
        if hasattr(e.tok, "tokenize_segment"):
            ids = e.tok.tokenize_segment(s)
        elif hasattr(e.tok, "encode"):
            ids = e.tok.encode(s)
        elif hasattr(e.tok, "_enc"):
            ids = e.tok._enc.encode(s)
        else:
            return None
        return int(ids[0]) if ids else None

    # Compare log-prob of direct acceptance ("The", "Both", "</think>") vs second-guessing ("Let", "Wait")
    id_let = _tok_id("Let")
    id_wait = _tok_id("Wait")
    id_the = _tok_id("The")
    id_both = _tok_id("Both")
    id_close = int(e.tok.control_id("</think>"))

    e.effort = "low"
    out: Dict[str, Any] = {}
    margins: List[float] = []
    for pid in target_pids:
        pr = probes[pid]
        pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True)
        arr = mx.array(np.asarray(pids, dtype=np.int32)[None, :], dtype=mx.int32)
        cache = e.model.make_cache()
        logits = e.model(arr, cache=cache, logits_to_keep=1).logits[0, -1, :].astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        top1_id = int(mx.argmax(logp).item())
        p_accept = float(max(
            logp[id_the].item() if id_the is not None else -99.0,
            logp[id_both].item() if id_both is not None else -99.0,
            logp[id_close].item(),
        ))
        p_doubt = float(max(
            logp[id_let].item() if id_let is not None else -99.0,
            logp[id_wait].item() if id_wait is not None else -99.0,
        ))
        margin = round(p_accept - p_doubt, 3)
        margins.append(margin)
        out[pid] = dict(
            top1=e.tok.decode([top1_id]),
            logp_accept=round(p_accept, 3),
            logp_doubt=round(p_doubt, 3),
            accept_minus_doubt=margin,
        )
        del cache, logits, logp
    mx.clear_cache()
    out["mean_accept_minus_doubt"] = round(float(np.mean(margins)), 3)
    return out


# =============================================================================
# 3. Pure-CPU Self-Test
# =============================================================================

def run_self_test() -> None:
    rels = [0.10, 0.30, 0.40, 0.50]
    g = compute_wiener_gains_np(rels, mult=1.0)
    expected = [math.sqrt(1 - r * r) for r in rels]
    assert np.allclose(g, expected, atol=1e-5), f"Wiener gain mismatch: {g} vs {expected}"
    g94 = compute_wiener_gains_np(rels, mult=0.94)
    assert np.all(g94 < g), "Damped gain must be strictly smaller"
    print(f"[bayesian_rebalance --self-test] PASSED! Wiener MMSE gains for rel={rels}: {[round(float(x), 4) for x in g]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Bayesian / Wiener MoE-vs-FullAttn Gain Rebalance Sweep")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="rebal_arm5_32k")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--purify-tag", type=str, default="purify_target_40l_v1")
    ap.add_argument("--uniform-ch", type=int, default=32768)
    ap.add_argument("--density-gu", type=float, default=0.40)
    ap.add_argument("--density-dn", type=float, default=0.65)
    ap.add_argument("--leverage-beta", type=float, default=0.35)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--eval-v12-best", action="store_true", default=True)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Requires Apple M5 MLX"
    from .circuit_microscope import run_3axis_microscope
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .purify_target_lab import PURIFY_OUT_DIR, build_purified_target_core, eval_heldout_trivia_leakage

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    pr_40 = np.load(PURIFY_OUT_DIR / f"{args.purify_tag}_pr40.npz")["pr"]
    qt_z = np.load(PURIFY_OUT_DIR / f"{args.purify_tag}_qtrivia.npz")
    Q_list = [np.array(qt_z[f"Q_{l:02d}"], dtype=np.float32) for l in range(N_LAYERS)]
    qt_z.close()

    # 1. Build clean zero-tuning generalist core ONCE (PLE=ON!)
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
    )
    layer_rels = [float(r["rel_post"]) for r in meta["layers"]]
    wrapped_mlps, wrapped_attns = install_gain_wrappers(e, student_mlps)

    # 2. Zero-Rebuild Bayesian / Wiener Gain Sweep (5 clean physical points!)
    wiener_1p00 = compute_wiener_gains_np(layer_rels, mult=1.00)
    wiener_0p94 = compute_wiener_gains_np(layer_rels, mult=0.94)
    wiener_0p88 = compute_wiener_gains_np(layer_rels, mult=0.88)
    ones_40 = np.ones(N_LAYERS, dtype=np.float32)

    sweep_arms = [
        ("G0_Norm1p00", ones_40, 1.00, None),
        ("G1_Wiener_MMSE", wiener_1p00, 1.00, None),
        ("G2_Wiener_0p94", wiener_0p94, 1.00, None),
        ("G3_Wiener_0p88", wiener_0p88, 1.00, None),
        ("G4_Wiener_Attn1p05_L12_35", wiener_1p00, 1.05, list(range(12, 36))),
    ]

    sweep_results: List[Dict[str, Any]] = []
    best_arm = None
    best_key = (-1, -1, -999.0)

    print("\n================ BAYESIAN / WIENER GAIN REBALANCE SWEEP ================", flush=True)
    for gname, mgains, again, alayers in sweep_arms:
        set_gains(wrapped_mlps, wrapped_attns, mgains, attn_gain=again, attn_layers=alayers)
        cal = measure_tool_trust_calibration_logits(e)
        micro = run_3axis_microscope(e, tag=f"{args.tag}_{gname}", verbose=True)
        tot_ok = sum(1 for r in micro["rows"].values() if r["ok"])
        trust_ok = sum(1 for pid, r in micro["rows"].items() if r["axis"] == "trust" and r["ok"])
        read_ok = sum(1 for pid, r in micro["rows"].items() if r["axis"] == "read" and r["ok"])
        rec = dict(
            arm=gname,
            mean_moe_gain=round(float(np.mean(mgains)), 4),
            attn_gain=again,
            micro_total=micro["total"],
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            calibration=cal,
            microscope=micro,
        )
        sweep_results.append(rec)
        print(
            f"  ==> [{gname:26s}] moe_gain={rec['mean_moe_gain']:.3f} attn={again:.2f} | "
            f"Micro={micro['total']} {micro['by_axis']} | gap={micro['self_prior_gap']} | "
            f"logP(accept-doubt)={cal['mean_accept_minus_doubt']:+.3f}",
            flush=True,
        )
        score_key = (tot_ok, read_ok + trust_ok, cal["mean_accept_minus_doubt"])
        if score_key > best_key:
            best_key = score_key
            best_arm = (gname, mgains, again, alayers)

    # 3. Run Full B=12 V1-V12 Arena + Held-Out Trivia on the Winning Bayesian Gain!
    v12 = None
    triv = None
    assert best_arm is not None
    bname, bgains, bagain, balayers = best_arm
    print(f"\n=== PROMOTING WINNING BAYESIAN GAIN [{bname}] TO FULL V1-V12 ARENA + TRIVIA ===", flush=True)
    set_gains(wrapped_mlps, wrapped_attns, bgains, attn_gain=bagain, attn_layers=balayers)
    triv = eval_heldout_trivia_leakage(e, tag=f"{args.tag}_{bname}", verbose=True)
    if args.eval_v12_best:
        v12 = run_caveman_v2_continuous(
            e,
            tag=f"{args.tag}_{bname}",
            model_label=f"{args.tag}_{bname}",
            enable_mtp_tail=False,
            save_report=True,
            verbose=True,
        )

    REBAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = REBAL_OUT_DIR / f"{args.tag}.json"
    out_p.write_text(
        json.dumps(
            dict(
                tag=args.tag,
                build_meta=meta,
                best_arm=bname,
                sweep=[{k: v for k, v in r.items() if k != "microscope"} for r in sweep_results],
                trivia=triv,
                v12_summary=(v12["summary"] if v12 else None),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Bayesian Rebalance] Saved report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
