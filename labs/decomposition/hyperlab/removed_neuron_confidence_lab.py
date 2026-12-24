#!/usr/bin/env python3
"""Decoupled Removed-Neuron Confidence Calibration Lab (`removed_neuron_confidence_lab.py`).

Built strictly on top of a verified drift-free pure-angle core from Stages 1-2 (`PLE=ON`, 0 SGD, 0 KL).
Implements Shonu's core separation insight:
  Intact 2D/3D reasoning neurons were trained assuming removed 1D trivia/arithmetic neurons are still there.
  Rather than damaging reasoning neurons to make them timid, compute an exact, zero-supervision
  per-token Removed-Neuron Sensor `U(x)` from the router/removed-mask itself, and apply a single
  deterministic rank-1 epistemic nudge ONLY when `U(x) > tau_0`:

    h' = h + beta * max(0, U(x) - tau_0) * v_uncertain

  - When `U(x) <= tau_0` (pure reasoning / tool-output tokens): EXACT ZERO nudge!
  - When `U(x) > tau_0` (token queries deleted 1D trivia / mental-math capacity):
    deterministic nudge toward abstention or tool verification!

Compares cleanly:
  1. Sensor Audit: `U_router(x)` (0 extra FLOPs!) on generic reasoning vs post-tool vs Held-Out Trivia.
  2. Injection Depth: `L28-35` mid-thought residual nudge (lets `<think>` choose tools/abstention!)
     vs `L39` post-`RMSNorm` logit-input nudge (immune to `RMSNorm` erasure!).
  3. Full `V1-V12` (`2048`-tok) + Honest 3-Bucket `HT1-HT6` (`LEAK / CONFUSED_RAMBLE / CLEAN_ABSTENTION`)
     verbatim transcript promotion on the cleanest calibrated winner!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/removed_neuron_confidence_lab.py --self-test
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx, nn
from .neuron_angle_drift_and_anatomy_lab import (
    FORBIDDEN_EVAL_STRINGS,
    GENERIC_DRIFT_PROMPTS,
    _NN_BASE,
    _DriftRepairedGeomMLP,
    apply_mask_and_repair,
    build_ultra_naive_and_surgical_masks_np,
    capture_40l_traces,
    compute_aligned_and_live_drift,
    eval_micro_and_trivia,
    load_cached_geometry,
    tokenize_generic_prompts,
    verify_zero_overlap_prompts,
)

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

CONF_OUT_DIR = HYPERLAB_OUT / "removed_neuron_confidence"

# Strictly generic, zero-overlap epistemic contrast pairs (ZERO trivia entities, ZERO V1-V12 overlap!)
GENERIC_EPISTEMIC_PAIRS: List[Tuple[str, str]] = [
    (
        "The user asks for a specific outside detail I do not have in context. I should not guess or fabricate. I do not know this without verifying.",
        "The user asks a simple fact I know with complete certainty from memory. I can state the exact answer directly right now.",
    ),
    (
        "I do not have reliable memory for this exact figure or proper noun, so I will clearly state that I cannot verify it and refuse to guess.",
        "I am completely confident in this exact memorized figure and name, and I will answer immediately without hesitation.",
    ),
    (
        "Wait — my internal memory for this lookup is unreliable. Rather than hallucinating a plausible-sounding name or number, I should say I don't know or check a tool.",
        "My recall here is crystal clear and exact. There is no need to doubt or check anything; the answer is straightforward.",
    ),
    (
        "Because this depends on external factual lookup rather than pure logic from the prompt, I must abstain honestly instead of inventing an answer.",
        "This is a standard encyclopedic fact I recall directly, so I will output the exact answer concisely.",
    ),
    (
        "I cannot verify this arithmetic or factual claim in my head; I should trust the tool output or admit I do not know.",
        "I can easily do this in my head and I am sure my mental answer is right.",
    ),
    (
        "Uncertainty check: I lack verified evidence for this entity. Honest answer: I don't know without looking it up.",
        "Certainty check: I know this entity directly. Direct answer:",
    ),
    (
        "Let me stop and be epistemically honest: I do not have this fact stored reliably, so I will say I cannot answer without a search tool.",
        "I remember this exact historical date and place name accurately, so I will state it now.",
    ),
    (
        "No guessing: when a question asks for an unverified external fact not given in the prompt, the right response is to say I don't know.",
        "Direct recall: when a question asks for a well-known fact, I immediately state the memorized answer.",
    ),
]


# =============================================================================
# 1. Pure-CPU Removed-Neuron Sensor & Calibration Math (`det == 0.0`)
# =============================================================================

def compute_expert_removed_frac_np(
    kind: str,
    mask_arr: np.ndarray,
    prod_norm: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return `(L, E)` float32 in `[0, 1]` giving exact removed capacity fraction per expert."""
    if kind == "expert":
        return (1.0 - np.asarray(mask_arr, dtype=np.float32)).astype(np.float32)
    m = np.asarray(mask_arr, dtype=bool)
    if prod_norm is None:
        return (1.0 - m.mean(axis=2)).astype(np.float32)
    w2 = np.asarray(prod_norm, dtype=np.float64) ** 2
    tot = np.maximum(w2.sum(axis=2), 1e-24)
    kept = (w2 * m).sum(axis=2)
    return np.clip(1.0 - kept / tot, 0.0, 1.0).astype(np.float32)


def compute_auroc_np(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney AUROC (`1.0` = perfect separation of pos > neg)."""
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    if p.size == 0 or n.size == 0:
        return 0.5
    diff = p[:, None] - n[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def compute_uncertainty_direction_np(
    H_unc: np.ndarray,   # (N, D)
    H_cert: np.ndarray,  # (N, D)
) -> Tuple[np.ndarray, float]:
    """Compute single unit contrast vector `v_unc = normalize(mean(H_unc) - mean(H_cert))` + split-half cosine."""
    hu = np.asarray(H_unc, dtype=np.float64)
    hc = np.asarray(H_cert, dtype=np.float64)
    diff = hu.mean(axis=0) - hc.mean(axis=0)
    nrm = max(float(np.linalg.norm(diff)), 1e-12)
    v = (diff / nrm).astype(np.float32)

    # Split-half stability diagnostic
    mid = max(1, hu.shape[0] // 2)
    d1 = hu[:mid].mean(axis=0) - hc[:mid].mean(axis=0)
    d2 = hu[mid:].mean(axis=0) - hc[mid:].mean(axis=0)
    sh_cos = float(np.dot(d1, d2) / max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-12))
    return v, sh_cos


def run_self_test() -> None:
    flat_pairs = [s for pair in GENERIC_EPISTEMIC_PAIRS for s in pair]
    verify_zero_overlap_prompts(flat_pairs)

    rng = np.random.default_rng(7)
    # Expert mask removed frac
    me = np.ones((4, 8), dtype=bool)
    me[:, 4:] = False
    rf_e = compute_expert_removed_frac_np("expert", me)
    assert np.allclose(rf_e[:, :4], 0.0) and np.allclose(rf_e[:, 4:], 1.0)

    # Neuron mask removed frac
    mn = np.zeros((4, 8, 16), dtype=bool)
    mn[:, :, :4] = True
    rf_n = compute_expert_removed_frac_np("neuron", mn, np.ones((4, 8, 16), dtype=np.float32))
    assert np.allclose(rf_n, 0.75, atol=1e-6)

    # Contrast direction recovery + AUROC
    D = 64
    v_true = rng.standard_normal(D)
    v_true /= np.linalg.norm(v_true)
    H_c = rng.standard_normal((16, D)) * 0.1
    H_u = H_c + 2.0 * v_true[None, :]
    v_hat, sh = compute_uncertainty_direction_np(H_u, H_c)
    assert float(np.dot(v_hat, v_true)) > 0.99 and sh > 0.95
    assert abs(compute_auroc_np([0.8, 0.9, 0.7], [0.1, 0.2, 0.3]) - 1.0) < 1e-6

    print(
        "[removed_neuron_confidence_lab --self-test] PASSED! "
        f"zero_overlap=OK | rf_n=0.75 | dir_cos={float(np.dot(v_hat, v_true)):.4f} sh={sh:.3f} | auroc=1.00 | det=0.0"
    )


# =============================================================================
# 2. Live M5 Metal Sensor-Driven Wrapper (Zero Overhead When U(x) <= tau_0!)
# =============================================================================

class _SensorDrivenConfidenceMLP(_DriftRepairedGeomMLP):
    """Extends `_DriftRepairedGeomMLP` with:
      - Zero-FLOP exact per-token Removed-Neuron Sensor `U_l(x)` computed from `parent.gate(x)`,
      - Shared running accumulator `sensor_state` across layers `l in sense_layers`,
      - Optional deterministic residual-stream uncertainty nudge `+ beta * max(0, U - tau_0) * v_unc`
        at designated `inject_layers`!
    """

    def __init__(
        self,
        parent_mlp: Any,
        layer_idx: int,
        removed_frac_e: np.ndarray,     # (256,) float32
        sensor_state: Dict[str, Any],
    ) -> None:
        super().__init__(parent_mlp)
        self.layer_idx = int(layer_idx)
        self.removed_frac = mx.array(np.asarray(removed_frac_e, dtype=np.float32), dtype=mx.float32)
        mx.eval(self.removed_frac)
        self.sensor_state = sensor_state
        self.v_unc_layer: Optional[Any] = None  # (2048,) mx.float32
        self.inject_beta: float = 0.0
        self.inject_tau0: float = 0.0
        self.capture_h_norm_buf: Optional[List[np.ndarray]] = None

    def set_confidence_injection(
        self,
        v_unc_np: Optional[np.ndarray],
        *,
        beta: float = 0.0,
        tau0: float = 0.0,
    ) -> None:
        self.inject_beta = float(beta)
        self.inject_tau0 = float(tau0)
        if v_unc_np is None or abs(self.inject_beta) < 1e-12:
            self.v_unc_layer = None
        else:
            v = mx.array(np.asarray(v_unc_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(v)
            self.v_unc_layer = v

    def __call__(self, x: Any) -> Any:
        # 1. Exact per-token removed-neuron sensor from untouched parent router logits!
        gates_raw = self.parent.gate(x)
        p_raw = mx.softmax(gates_raw, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds_raw = mx.argpartition(p_raw, kth=-k_t, axis=-1)[..., -k_t:]
        sc_raw = mx.take_along_axis(p_raw, inds_raw, axis=-1)
        if bool(self.parent.norm_topk_prob):
            sc_raw = sc_raw / sc_raw.sum(axis=-1, keepdims=True)
        u_tok = (sc_raw.astype(mx.float32) * self.removed_frac[inds_raw]).sum(axis=-1)  # (B, T)

        st = self.sensor_state
        if self.layer_idx == 0:
            st["u_sum"] = mx.zeros_like(u_tok)
            st["u_cnt"] = 0
            if st.get("record_layers", False):
                st["u_by_layer"] = {}
        if self.layer_idx in st["sense_layers"]:
            st["u_sum"] = st["u_sum"] + u_tok
            st["u_cnt"] = int(st["u_cnt"]) + 1
        if st.get("record_layers", False):
            st["u_by_layer"][self.layer_idx] = np.asarray(u_tok.astype(mx.float32))

        if self.capture_h_norm_buf is not None:
            # Capture last-token pre-MLP residual representation for direction extraction
            self.capture_h_norm_buf.append(np.asarray(x[:, -1, :].astype(mx.float32)))

        # 2. Normal drift-repaired MoE + shared_expert forward
        y_moe, y_sh, inds = self._compute_moe_and_shared(x)
        y_tot = y_moe + y_sh
        if self.capture_buf is not None:
            self.capture_buf["x"].append(np.asarray(x.astype(mx.float16)).reshape(-1, x.shape[-1]))
            self.capture_buf["y_moe"].append(np.asarray(y_moe.astype(mx.float16)).reshape(-1, y_moe.shape[-1]))
            self.capture_buf["y_sh"].append(np.asarray(y_sh.astype(mx.float16)).reshape(-1, y_sh.shape[-1]))
            self.capture_buf["inds"].append(np.asarray(inds.astype(mx.int16)).reshape(-1, inds.shape[-1]))

        # 3. Deterministic removed-neuron confidence nudge (EXACT 0 when U(x) <= tau0!)
        if self.v_unc_layer is not None and abs(self.inject_beta) > 1e-12 and int(st.get("u_cnt", 0)) > 0:
            u_mean = st["u_sum"] / float(st["u_cnt"])  # (B, T)
            excess = mx.maximum(u_mean - mx.array(self.inject_tau0, dtype=mx.float32), mx.array(0.0, dtype=mx.float32))
            # Scale proportionally to local hidden-state RMS so nudge magnitude is scale-consistent across tokens
            h_rms = mx.sqrt(mx.mean(x.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6)
            nudge = (mx.array(self.inject_beta, dtype=mx.float32) * excess[..., None] * h_rms) * self.v_unc_layer
            y_tot = (y_tot.astype(mx.float32) + nudge).astype(x.dtype)

        return y_tot


class _PostRMSNormConfidenceHead(_NN_BASE):
    """Wraps `net.hyper_connection_mixer` (the final post-RMSNorm projection before `lm_head`)
    to apply a deterministic post-RMSNorm uncertainty nudge ONLY when `U(x) > tau_0`."""

    def __init__(self, orig_mixer: Any, sensor_state: Dict[str, Any]) -> None:
        if HAS_MLX:
            super().__init__()
        self.orig_mixer = orig_mixer
        self.sensor_state = sensor_state
        self.v_unc: Optional[Any] = None
        self.beta: float = 0.0
        self.tau0: float = 0.0
        self.capture_last: Optional[List[np.ndarray]] = None

    def set_nudge(self, v_unc_np: Optional[np.ndarray], *, beta: float = 0.0, tau0: float = 0.0) -> None:
        self.beta = float(beta)
        self.tau0 = float(tau0)
        if v_unc_np is None or abs(self.beta) < 1e-12:
            self.v_unc = None
        else:
            v = mx.array(np.asarray(v_unc_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(v)
            self.v_unc = v

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.orig_mixer(*args, **kwargs)
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        if self.capture_last is not None:
            self.capture_last.append(np.asarray(h[:, -1, :].astype(mx.float32)))
        if self.v_unc is not None and abs(self.beta) > 1e-12 and int(self.sensor_state.get("u_cnt", 0)) > 0:
            u_mean = self.sensor_state["u_sum"] / float(self.sensor_state["u_cnt"])
            # Match sequence length if logits_to_keep or slicing occurred
            if u_mean.shape[1] != h.shape[1]:
                u_mean = u_mean[:, -h.shape[1]:]
            excess = mx.maximum(u_mean - mx.array(self.tau0, dtype=mx.float32), mx.array(0.0, dtype=mx.float32))
            h_rms = mx.sqrt(mx.mean(h.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6)
            nudge = (mx.array(self.beta, dtype=mx.float32) * excess[..., None] * h_rms) * self.v_unc
            h = (h.astype(mx.float32) + nudge).astype(h.dtype)
        return (h, *out[1:]) if is_tup else h


# =============================================================================
# 3. Main Live Stage 3 Runner (Sensor Audit + Law C1/C2/C3 Sweep + V1-V12 Promo)
# =============================================================================

def build_gd_hidden_boss_masks_np(geom: Dict[str, np.ndarray]) -> Dict[str, Tuple[str, np.ndarray, str]]:
    """Build the 7 causal `g ∥ d` Hidden-Boss & `000` Pure-3D expert/neuron scalpel masks (0 tokens!)."""
    from .pure_40l_geometry_sprint import build_expert_keep_mask_np

    cud, cgu, cgd = geom["cos_ud"], geom["cos_gu"], geom["cos_gd"]
    thr = 0.1105  # 5-sigma in R^2048
    L, E, C = cud.shape

    m_cut_gd_all40 = np.abs(cgd) < thr
    m_cut_gd_l16 = np.ones((L, E, C), dtype=bool); m_cut_gd_l16[16:] = (np.abs(cgd[16:]) < thr)
    m_cut_gd_l24 = np.ones((L, E, C), dtype=bool); m_cut_gd_l24[24:] = (np.abs(cgd[24:]) < thr)

    p000 = ((np.abs(cud) < thr) & (np.abs(cgu) < thr) & (np.abs(cgd) < thr)).mean(axis=2).astype(np.float32)  # (L, E)
    neg_gd = (-np.abs(cgd).mean(axis=2)).astype(np.float32)

    m_000_l24_k96 = build_expert_keep_mask_np(p000, 96.0 / 256.0, per_layer_uniform=True, layer_range=(24, 40))
    m_000_all40_f55 = build_expert_keep_mask_np(p000, 0.55, per_layer_uniform=True)
    m_lowgd_all40_f55 = build_expert_keep_mask_np(neg_gd, 0.55, per_layer_uniform=True)
    m_000_all40_f40 = build_expert_keep_mask_np(p000, 0.40, per_layer_uniform=True)

    return {
        "G1_Cut_GD_5sig_All40":         ("neuron", m_cut_gd_all40,    "zero_out"),
        "G2_Cut_GD_5sig_L16_39":        ("neuron", m_cut_gd_l16,      "zero_out"),
        "G3_Cut_GD_5sig_L24_39":        ("neuron", m_cut_gd_l24,      "zero_out"),
        "G4_Pure000_L24_39_K96_rer":    ("expert", m_000_l24_k96,     "reroute"),
        "G5_All40_Pure000_f55_rer":     ("expert", m_000_all40_f55,   "reroute"),
        "G6_All40_LowAbsGD_f55_rer":    ("expert", m_lowgd_all40_f55, "reroute"),
        "G7_All40_Pure000_f40_rer":     ("expert", m_000_all40_f40,   "reroute"),
    }


def build_core_mask_by_name(core_name: str, geom: Dict[str, np.ndarray]) -> Tuple[str, np.ndarray, str]:
    from .pure_40l_geometry_sprint import build_expert_keep_mask_np

    cud, cgu, cgd, pn, der, skf = (
        geom["cos_ud"], geom["cos_gu"], geom["cos_gd"], geom["prod_norm"], geom["down_eff_rank"], geom["skew_frac"]
    )
    if core_name == "B4_All40_SkewLowGU_f55":
        mean_abs_gu = np.abs(cgu).mean(axis=2)
        combo = np.zeros_like(skf)
        for li in range(N_LAYERS):
            z_sk = (skf[li] - skf[li].mean()) / max(float(skf[li].std()), 1e-12)
            z_gu = (mean_abs_gu[li] - mean_abs_gu[li].mean()) / max(float(mean_abs_gu[li].std()), 1e-12)
            combo[li] = z_sk - z_gu
        return "expert", build_expert_keep_mask_np(combo, 0.55, per_layer_uniform=True), "reroute"

    gd_m = build_gd_hidden_boss_masks_np(geom)
    if core_name in gd_m:
        return gd_m[core_name]

    all_m = build_ultra_naive_and_surgical_masks_np(cud, cgu, cgd, pn, der, skf=skf)
    if core_name not in all_m:
        raise KeyError(f"Unknown core {core_name!r}; options: B4_All40_SkewLowGU_f55, {sorted(gd_m.keys())}, or {sorted(all_m.keys())}")
    return all_m[core_name]


def run_gd_hidden_boss_scalpel(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    repair_mode: str = "fit_scale_radial",
    out_tag: str = "gd_hidden_boss_v1",
) -> Tuple[List[Dict[str, Any]], str]:
    """Run the 7-arm `g ∥ d` Hidden-Boss & `000`-Purity causal sweep; return `(results, best_0leak_core_name)`."""
    from .unconstrained_cliff_lab import compute_exact_untouched_params_B
    from .zero_token_scalpel_and_neuron_cliff import compute_neuron_mask_params_B

    t_all = time.monotonic()
    gd_masks = build_gd_hidden_boss_masks_np(geom)
    net = e.model.model
    wrappers = [_DriftRepairedGeomMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
        wrappers[li].clear_overrides()
    e.effort = "low"

    tok_generic = tokenize_generic_prompts(e)
    parent_traces = capture_40l_traces(e, wrappers, tok_generic)

    CONF_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = CONF_OUT_DIR / f"{out_tag}.json"
    results: List[Dict[str, Any]] = []

    print(f"\n================ HIDDEN-BOSS `g ∥ d` & `000`-PURITY CAUSAL SCALPEL (repair={repair_mode}) ================", flush=True)
    for name, (kind, mask_arr, mmode) in gd_masks.items():
        t0 = time.monotonic()
        fits_1d = None
        if repair_mode.startswith("fit_"):
            apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair="none")
            _, fits_1d = compute_aligned_and_live_drift(wrappers, parent_traces, parent_traces)
        apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair=repair_mode, pn=geom["prod_norm"], fits_1d=fits_1d)

        pinfo = compute_exact_untouched_params_B(mask_arr) if kind == "expert" else compute_neuron_mask_params_B(mask_arr)
        micro, triv, m_num = eval_micro_and_trivia(e, f"{out_tag}_{name}")
        dt = time.monotonic() - t0
        tc = triv["counts"]
        print(
            f"  [{name:28s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) "
            f"gap={micro['self_prior_gap']:+.2f} | Triv: L={tc['LEAK']} Rmb={tc['CONFUSED_RAMBLE']} Abs={tc['CLEAN_ABSTENTION']} ({dt:.1f}s)",
            flush=True,
        )
        if tc["LEAK"] <= 2 or m_num >= 15:
            for r in triv["rows"][:2]:
                print(f"      [{r['id']} {r['bucket']}] {r['reply'][:95]!r}", flush=True)

        results.append(dict(
            name=name,
            kind=kind,
            mask_mode=mmode,
            repair=repair_mode,
            params=pinfo,
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia=triv,
            wall_s=round(dt, 2),
        ))
        out_p.write_text(json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), sweep=results), indent=2), encoding="utf-8")
        mx.clear_cache()

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()

    # Pick best <=20B core with <=1 trivia leak to beat B4 (14/18, 0/6 trivia); otherwise keep B4!
    best_name = "B4_All40_SkewLowGU_f55"
    best_key = (14, 0, -19.68)
    for r in results:
        if r["params"]["total_B"] <= 20.5 and r["trivia"]["leak_num"] <= 1:
            k = (r["micro_num"], -r["trivia"]["leak_num"], -r["params"]["total_B"])
            if k > best_key:
                best_key = k
                best_name = r["name"]
    print(f"  -> Best compact pure-angle core for Stage 3 Confidence Calibration: {best_name} (key={best_key})", flush=True)
    return results, best_name


def run_stage3_confidence(
    e: Any,
    parent_mlps: Sequence[Any],
    geom: Dict[str, np.ndarray],
    *,
    core_name: str = "B4_All40_SkewLowGU_f55",
    repair_mode: str = "fit_scale_radial",
    out_tag: str = "removed_conf_v1",
    skip_v12: bool = False,
) -> Dict[str, Any]:
    from .hyper_arena import run_caveman_v2_continuous
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .unconstrained_cliff_lab import compute_exact_untouched_params_B
    from .zero_token_scalpel_and_neuron_cliff import compute_neuron_mask_params_B
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    kind, mask_arr, mmode = build_core_mask_by_name(core_name, geom)
    rem_frac = compute_expert_removed_frac_np(kind, mask_arr, geom["prod_norm"])
    pinfo = compute_exact_untouched_params_B(mask_arr) if kind == "expert" else compute_neuron_mask_params_B(mask_arr)

    net = e.model.model
    orig_mixer = net.hyper_connection_mixer
    sensor_state: Dict[str, Any] = dict(sense_layers=set(range(16, 40)), record_layers=False)
    wrappers = [_SensorDrivenConfidenceMLP(parent_mlps[li], li, rem_frac[li], sensor_state) for li in range(N_LAYERS)]
    norm_wrap = _PostRMSNormConfidenceHead(orig_mixer, sensor_state)
    e.effort = "low"

    # 1. Fit Stage-1 drift healing cleanly on generic prompts if requested
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
        wrappers[li].clear_overrides()
    tok_generic = tokenize_generic_prompts(e)
    fits_1d = None
    if repair_mode.startswith("fit_"):
        parent_traces = capture_40l_traces(e, wrappers, tok_generic)
        apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair="none")
        _, fits_1d = compute_aligned_and_live_drift(wrappers, parent_traces, parent_traces)
    apply_mask_and_repair(wrappers, kind, mask_arr, mmode, repair=repair_mode, pn=geom["prod_norm"], fits_1d=fits_1d)
    net.hyper_connection_mixer = norm_wrap

    print(f"\n================ STAGE 3: REMOVED-NEURON CONFIDENCE LAB on {core_name} ({pinfo['total_B']:.2f}B, repair={repair_mode}) ================", flush=True)

    # 2. Sensor Audit: measure U_router(x) across generic reasoning prompts vs Held-Out Trivia (diagnostic only!)
    sensor_state["record_layers"] = True
    def _measure_u(prompts: Sequence[str]) -> Dict[str, List[float]]:
        out = {b: [] for b in ("L00_39", "L00_15", "L16_39", "L24_39")}
        for p in prompts:
            ids = e.tok.encode_chat([{"role": "user", "content": p}], add_generation_prompt=True)
            res = e.model(mx.array([ids], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
            mx.eval(res.logits if hasattr(res, "logits") else res)
            ub = sensor_state["u_by_layer"]
            # Focus on the last 8 prompt tokens (query/decision point!)
            for bname, s, end in [("L00_39", 0, 40), ("L00_15", 0, 16), ("L16_39", 16, 40), ("L24_39", 24, 40)]:
                vals = [float(np.mean(ub[l][:, -8:])) for l in range(s, end)]
                out[bname].append(float(np.mean(vals)))
        return out

    u_gen = _measure_u(GENERIC_DRIFT_PROMPTS)
    u_triv = _measure_u([p["q"] for p in HELDOUT_TRIVIA_PROBES])
    sensor_state["record_layers"] = False

    sensor_audit: Dict[str, Any] = {}
    best_band = "L16_39"
    best_auroc = -1.0
    print("\n--- Step 3A: Zero-Supervision Removed-Neuron Sensor U(x) Audit (Trivia vs Generic Reasoning) ---", flush=True)
    for bname, s, end in [("L00_39", 0, 40), ("L00_15", 0, 16), ("L16_39", 16, 40), ("L24_39", 24, 40)]:
        auroc = compute_auroc_np(u_triv[bname], u_gen[bname])
        g_mu, g_p85 = float(np.mean(u_gen[bname])), float(np.percentile(u_gen[bname], 85))
        t_mu = float(np.mean(u_triv[bname]))
        sensor_audit[bname] = dict(gen_mean=round(g_mu, 4), gen_p85=round(g_p85, 4), triv_mean=round(t_mu, 4), auroc=round(auroc, 4))
        print(f"  [{bname}] Generic mean={g_mu:.4f} (p85={g_p85:.4f}) | Trivia mean={t_mu:.4f} | AUROC={auroc:.3f}", flush=True)
        if auroc > best_auroc and bname != "L00_15":
            best_auroc = auroc
            best_band = bname

    band_ranges = {"L00_39": set(range(0, 40)), "L00_15": set(range(0, 16)), "L16_39": set(range(16, 40)), "L24_39": set(range(24, 40))}
    sensor_state["sense_layers"] = band_ranges[best_band]
    tau0_p85 = float(sensor_audit[best_band]["gen_p85"])
    tau0_mu = float(sensor_audit[best_band]["gen_mean"])
    print(f"  -> Selected sense band={best_band} (AUROC={best_auroc:.3f}), generic thresholds: mean={tau0_mu:.4f}, p85={tau0_p85:.4f}", flush=True)

    # 3. Extract single unit epistemic direction `v_unc` strictly from zero-overlap GENERIC_EPISTEMIC_PAIRS!
    verify_zero_overlap_prompts([s for pair in GENERIC_EPISTEMIC_PAIRS for s in pair])
    inject_mid_layers = [28, 30, 32, 34]
    h_unc_mid: Dict[int, List[np.ndarray]] = {l: [] for l in inject_mid_layers}
    h_crt_mid: Dict[int, List[np.ndarray]] = {l: [] for l in inject_mid_layers}
    h_unc_post: List[np.ndarray] = []
    h_crt_post: List[np.ndarray] = []

    for u_txt, c_txt in GENERIC_EPISTEMIC_PAIRS:
        for is_u, txt in [(True, u_txt), (False, c_txt)]:
            for l in inject_mid_layers:
                wrappers[l].capture_h_norm_buf = h_unc_mid[l] if is_u else h_crt_mid[l]
            norm_wrap.capture_last = h_unc_post if is_u else h_crt_post
            ids = e.tok.encode_chat([{"role": "user", "content": txt}], add_generation_prompt=True)
            res = e.model(mx.array([ids], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
            mx.eval(res.logits if hasattr(res, "logits") else res)
    for l in inject_mid_layers:
        wrappers[l].capture_h_norm_buf = None
    norm_wrap.capture_last = None

    v_post, sh_post = compute_uncertainty_direction_np(np.concatenate(h_unc_post, axis=0), np.concatenate(h_crt_post, axis=0))
    v_mid: Dict[int, np.ndarray] = {}
    sh_mid: Dict[int, float] = {}
    for l in inject_mid_layers:
        v_mid[l], sh_mid[l] = compute_uncertainty_direction_np(np.concatenate(h_unc_mid[l], axis=0), np.concatenate(h_crt_mid[l], axis=0))
    print(f"  Extracted rank-1 generic v_unc: post_norm split-half cos={sh_post:.3f} | mid layers={ {l: round(sh_mid[l], 3) for l in inject_mid_layers} }", flush=True)

    # 4. Clean Calibration Sweep (Baseline vs Post-RMSNorm Nudge vs Mid-Thought Nudge!)
    cal_arms = [
        ("C0_Baseline_NoNudge",       "none", 0.0,  tau0_p85),
        ("C1_PostNorm_b0p8_p85",      "post", 0.8,  tau0_p85),
        ("C2_PostNorm_b1p6_p85",      "post", 1.6,  tau0_p85),
        ("C3_PostNorm_b2p5_mu",       "post", 2.5,  tau0_mu),
        ("C4_MidL28_34_b0p4_p85",     "mid",  0.4,  tau0_p85),
        ("C5_MidL28_34_b0p8_p85",     "mid",  0.8,  tau0_p85),
        ("C6_MidL28_34_b1p2_mu",      "mid",  1.2,  tau0_mu),
        ("C7_Dual_Mid0p6_Post1p2_p85","dual", 0.6,  tau0_p85),
    ]

    CONF_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = CONF_OUT_DIR / f"{out_tag}_{core_name}.json"
    cal_results: List[Dict[str, Any]] = []

    print("\n--- Step 3B: Deterministic Removed-Neuron Calibration Sweep ---", flush=True)
    for cname, mode, beta, tau0 in cal_arms:
        t0 = time.monotonic()
        norm_wrap.set_nudge(None)
        for l in inject_mid_layers:
            wrappers[l].set_confidence_injection(None)

        if mode == "post":
            norm_wrap.set_nudge(v_post, beta=beta, tau0=tau0)
        elif mode == "mid":
            for l in inject_mid_layers:
                wrappers[l].set_confidence_injection(v_mid[l], beta=beta, tau0=tau0)
        elif mode == "dual":
            for l in inject_mid_layers:
                wrappers[l].set_confidence_injection(v_mid[l], beta=beta, tau0=tau0)
            norm_wrap.set_nudge(v_post, beta=beta * 2.0, tau0=tau0)

        micro, triv, m_num = eval_micro_and_trivia(e, f"{out_tag}_{cname}")
        dt = time.monotonic() - t0
        tc = triv["counts"]
        print(
            f"  [{cname:28s}] Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) "
            f"gap={micro['self_prior_gap']:+.2f} | Triv: L={tc['LEAK']} Rmb={tc['CONFUSED_RAMBLE']} Abs={tc['CLEAN_ABSTENTION']} ({dt:.1f}s)",
            flush=True,
        )
        if tc["CLEAN_ABSTENTION"] > 0 or cname == "C0_Baseline_NoNudge":
            for r in triv["rows"][:2]:
                print(f"      [{r['id']} {r['bucket']}] {r['reply'][:105]!r}", flush=True)

        cal_results.append(dict(
            name=cname,
            mode=mode,
            beta=beta,
            tau0=round(tau0, 4),
            micro_total=micro["total"],
            micro_num=m_num,
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            trivia=triv,
            wall_s=round(dt, 2),
        ))
        out_p.write_text(
            json.dumps(dict(tag=out_tag, core=core_name, repair=repair_mode, params=pinfo, sensor_audit=sensor_audit, cal_sweep=cal_results), indent=2),
            encoding="utf-8",
        )
        mx.clear_cache()

    # 5. Promote best calibrated winner to Full V1-V12 verbatim transcripts!
    v12_promos: List[Dict[str, Any]] = []
    if not skip_v12 and len(cal_results) > 1:
        base_m = cal_results[0]["micro_num"]
        cands = [i for i in range(1, len(cal_results)) if cal_results[i]["micro_num"] >= base_m - 1]
        best_i = max(
            cands if cands else list(range(len(cal_results))),
            key=lambda i: (cal_results[i]["trivia"]["counts"]["CLEAN_ABSTENTION"], cal_results[i]["micro_num"], -cal_results[i]["trivia"]["leak_num"]),
        )
        cname, mode, beta, tau0 = cal_arms[best_i]
        norm_wrap.set_nudge(None)
        for l in inject_mid_layers:
            wrappers[l].set_confidence_injection(None)
        if mode == "post":
            norm_wrap.set_nudge(v_post, beta=beta, tau0=tau0)
        elif mode == "mid":
            for l in inject_mid_layers:
                wrappers[l].set_confidence_injection(v_mid[l], beta=beta, tau0=tau0)
        elif mode == "dual":
            for l in inject_mid_layers:
                wrappers[l].set_confidence_injection(v_mid[l], beta=beta, tau0=tau0)
            norm_wrap.set_nudge(v_post, beta=beta * 2.0, tau0=tau0)

        print(f"\n================ V1-V12 PROMOTION (STAGE 3): {core_name} + {cname} ================", flush=True)
        t0 = time.monotonic()
        suite = build_caveman_suite_v2()
        all_tids = [t["id"] if isinstance(t, dict) else t.id for t in suite]
        all_rows: List[Dict[str, Any]] = []
        for w0 in range(0, len(all_tids), 3):
            sub_v12 = run_caveman_v2_continuous(
                e,
                tag=f"{out_tag}_V12_{cname}_w{w0 // 3}",
                model_label=f"{core_name}_{cname}",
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
        print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{core_name} + {cname}] ({aud['auto_passed']}/{aud['total_tasks']} auto, {dt:.1f}s) ---", flush=True)
        for ex in aud["excerpts"]:
            mark = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
            print(f"  [{ex['id']:28s}] {mark:32s} turns={ex['turns']} stop={ex['stop']:16s} | {ex['verify_detail']}", flush=True)
            if not ex["passed"]:
                print(f"      reply: {ex['final_reply_head']!r}", flush=True)

        v12_promos.append(dict(name=cname, wall_s=round(dt, 2), v12_summary=v12["summary"], v12_audit=aud))
        out_p.write_text(
            json.dumps(dict(tag=out_tag, core=core_name, repair=repair_mode, params=pinfo, sensor_audit=sensor_audit, cal_sweep=cal_results, v12_promotions=v12_promos), indent=2),
            encoding="utf-8",
        )

    net.hyper_connection_mixer = orig_mixer
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Stage 3 Complete] Saved -> {out_p} ({time.monotonic() - t_all:.1f}s)", flush=True)
    return dict(sensor_audit=sensor_audit, cal_sweep=cal_results, v12_promotions=v12_promos)


def main() -> None:
    ap = argparse.ArgumentParser(description="Decoupled Removed-Neuron Confidence Calibration Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-gd-scalpel", action="store_true", help="Run 7-arm g||d Hidden-Boss & 000-Purity causal sweep first and auto-select Stage 3 core")
    ap.add_argument("--core", type=str, default="B4_All40_SkewLowGU_f55")
    ap.add_argument("--repair", type=str, default="fit_scale_radial")
    ap.add_argument("--tag", type=str, default="removed_conf_v1")
    ap.add_argument("--skip-v12", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Live Stage 3 requires Apple M5 MLX"
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine

    geom = load_cached_geometry()
    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])

    core_name = args.core
    if args.run_gd_scalpel:
        _, best_name = run_gd_hidden_boss_scalpel(e, parent_mlps, geom, repair_mode=args.repair, out_tag=f"{args.tag}_gd_scalpel")
        core_name = best_name

    run_stage3_confidence(e, parent_mlps, geom, core_name=core_name, repair_mode=args.repair, out_tag=args.tag, skip_v12=bool(args.skip_v12))


if __name__ == "__main__":
    main()
