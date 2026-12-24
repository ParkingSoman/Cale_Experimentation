#!/usr/bin/env python3
"""7-Pillar Union-of-Intersections Reasoning Core Discovery (Zero Folding, Zero SGD, Zero Anti-Traces).

Core Hypothesis:
    Core = Union_{p=1..7} ( Intersection_{t in Pillar p} Trace_t )

Why this fixes last session's Global Intersection vs. Global Union tradeoff:
  - Intersecting *within* each of the 7 philosophical pillars (`7..13` distinct surface
    stories sharing one irreducible reasoning primitive) strips prompt-specific surface
    noise and isolates each pillar's pure concept.
  - Taking the *Union* across all 7 pillar concepts preserves every irreducible reasoning
    primitive without forcing e.g. a Pillar-7 Formalization circuit to fire on a
    Pillar-6 Epistemic prompt.
  - Strictly ZERO anti-traces (`full_dye_v2.json` stripped of `antidye_trails`), ZERO tool
    traces in calibration, ZERO SGD, ZERO folding.

Includes the decisive **7-Random-Group Control (`RandGroup7`)**: shuffles the exact same
72 traces into 7 random buckets of matched sizes `[10, 13, 8, 7, 12, 13, 9]` and runs the
exact same Union-of-Intersections math, proving whether the 7 real pillars carve true
conceptual joints in frozen Qwen4-35B-A3B.

Usage:
  python3 nt_pillar7_uoi.py --self-test
  python3 nt_pillar7_uoi.py --measure
  python3 nt_pillar7_uoi.py --verify
  python3 nt_pillar7_uoi.py --live
  python3 nt_pillar7_uoi.py --run
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import nt_trace_intersection as nti
from nt_philo_trails import STRATA as PHILO_STRATA
from nt_trace_intersection import (
    D_MODEL,
    EVAL_OVERLAP_NEEDLES,
    FAST_OUT,
    IM_END_ID,
    LAYER_CHANNELS,
    N_CHANNELS,
    N_EXPERTS,
    N_LAYERS,
    PULLBACK_PATH,
    PY_BIN,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOTAL_CHANNELS,
    align_bool_mask_to_tiles,
    compute_layer_core_masks,
    intersection_scores_from_matrix,
    jaccard_top_k,
    params_for_channels,
    select_global_tiles,
    select_per_layer_matched_tiles,
)

PILLARS: Tuple[str, ...] = tuple(name for name, _ in PHILO_STRATA)
PILLAR_SHORT: Dict[str, str] = {
    "abstraction_form_vs_content": "P1_Abstraction",
    "deduction_constraint_propagation": "P2_Deduction",
    "abduction_hypothesis_generation": "P3_Abduction",
    "falsification_counterexamples_backtracking": "P4_Falsification",
    "causal_counterfactual_simulation": "P5_Causal",
    "epistemic_self_monitoring_socratic": "P6_Epistemic",
    "formalization_effective_expression": "P7_Formalization",
}
PILLAR_SET = set(PILLARS)

FULL_DYE_V2_JSON = FAST_OUT / "aws_rcm/full_dye_v2.json"
OUT_DIR = FAST_OUT / "pillar7_uoi"
RAND_GROUP_SEED = 202607


# =============================================================================
# 1. Pure-CPU Math Primitives & 7-Pillar Corpus Loader
# =============================================================================

def _equalize_group_maps_preserve_layer_scale(maps: List[np.ndarray]) -> np.ndarray:
    """Stack G `(M,)` non-negative maps and equalize their within-layer means while
    preserving the exact mean energy scale of the layer across all 40 layers.

    If pillar p has mean s_p(l) and the layer's average across G pillars is s_bar(l),
    then pillar p is scaled by s_bar(l) / s_p(l). Every pillar gets equal voice inside
    Max/Sum unions, AND cross-layer energy profiles remain 100% physically faithful!
    """
    arr = np.stack([np.maximum(np.asarray(m, dtype=np.float64), 0.0) for m in maps], axis=0)  # (G, M)
    means = arr.mean(axis=1)  # (G,)
    s_bar = float(means.mean())
    if s_bar <= 1e-30:
        return np.zeros_like(arr, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    for g in range(arr.shape[0]):
        if means[g] > 1e-30:
            out[g] = arr[g] * (s_bar / means[g])
    return out


def compute_uoi_layer(
    E_flat: np.ndarray,
    group_indices: Sequence[np.ndarray],
    core_mats: Dict[float, np.ndarray],
) -> Dict[str, Any]:
    """Compute within-group intersections and cross-group unions on one layer `(M, N)`.

    Works identically for the 7 real pillars AND the 7 matched-size random groups.
    Returns both continuous float32 `(M,)` UoI scores and bool hard masks + per-group arrays.
    """
    M, _ = E_flat.shape
    G = len(group_indices)
    act_mat = E_flat > 1e-24

    geo_list: List[np.ndarray] = []
    q25_list: List[np.ndarray] = []
    min_list: List[np.ndarray] = []
    cf90_list: List[np.ndarray] = []

    act_all_g = np.zeros((G, M), dtype=bool)
    act_80_g = np.zeros((G, M), dtype=bool)
    c80_all_g = np.zeros((G, M), dtype=bool)
    c90_all_g = np.zeros((G, M), dtype=bool)
    c95_all_g = np.zeros((G, M), dtype=bool)
    c90_75_g = np.zeros((G, M), dtype=bool)

    for g, idxs in enumerate(group_indices):
        k_g = int(len(idxs))
        sc_g = intersection_scores_from_matrix(E_flat[:, idxs])
        geo_list.append(sc_g["geo"])
        q25_list.append(sc_g["q25"])
        min_list.append(sc_g["min"])

        # Fractional core90 frequency inside group g (0..1) + tiny geo tie-breaker
        cf90_frac = core_mats[0.90][:, idxs].mean(axis=1).astype(np.float64)
        cf90_list.append(cf90_frac)

        act_sub = act_mat[:, idxs]
        c80_sub = core_mats[0.80][:, idxs]
        c90_sub = core_mats[0.90][:, idxs]
        c95_sub = core_mats[0.95][:, idxs]

        act_all_g[g] = act_sub.all(axis=1)
        act_80_g[g] = act_sub.sum(axis=1) >= math.ceil(0.80 * k_g)
        c80_all_g[g] = c80_sub.all(axis=1)
        c90_all_g[g] = c90_sub.all(axis=1)
        c95_all_g[g] = c95_sub.all(axis=1)
        c90_75_g[g] = c90_sub.sum(axis=1) >= math.ceil(0.75 * k_g)

    geo_eq = _equalize_group_maps_preserve_layer_scale(geo_list)  # (G, M)
    q25_eq = _equalize_group_maps_preserve_layer_scale(q25_list)
    min_eq = _equalize_group_maps_preserve_layer_scale(min_list)
    cf90_stack = np.stack(cf90_list, axis=0)  # (G, M)

    # Tiny geo tie-breaker for fractional core frequency
    geo_max = geo_eq.max(axis=0)
    g_tie = geo_max / max(float(geo_max.max()), 1e-30) * 1e-3

    return dict(
        # Continuous Union-of-Intersections scores (float32, shape (M,))
        Max_Geo=geo_eq.max(axis=0).astype(np.float32),
        Sum_Geo=geo_eq.sum(axis=0).astype(np.float32),
        Max_Q25=q25_eq.max(axis=0).astype(np.float32),
        Sum_Q25=q25_eq.sum(axis=0).astype(np.float32),
        Max_Min=min_eq.max(axis=0).astype(np.float32),
        Sum_Min=min_eq.sum(axis=0).astype(np.float32),
        Max_CoreFreq90=(cf90_stack.max(axis=0) + g_tie).astype(np.float32),
        Sum_CoreFreq90=(cf90_stack.sum(axis=0) + g_tie).astype(np.float32),
        # Natural Hard Set-Theory Union-of-Intersections masks (bool, shape (M,))
        ActiveAll=act_all_g.any(axis=0),
        Active80pct=act_80_g.any(axis=0),
        HardCore80=c80_all_g.any(axis=0),
        HardCore90=c90_all_g.any(axis=0),
        HardCore95=c95_all_g.any(axis=0),
        Core90_75pct=c90_75_g.any(axis=0),
        # Per-group arrays for 7x7 overlap & universal-vs-specialist diagnostics
        per_group_geo=geo_eq,
        per_group_act_all=act_all_g,
        per_group_c90_all=c90_all_g,
        per_group_c90_75=c90_75_g,
    )


def load_pillar7_corpus() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load strictly the 72 clean complete-to-EOS 7-pillar traces (ZERO anti-traces!)."""
    assert FULL_DYE_V2_JSON.exists(), f"Missing {FULL_DYE_V2_JSON}"
    d = json.loads(FULL_DYE_V2_JSON.read_text(encoding="utf-8"))

    # Strict Zero Anti-Trace Gate
    assert "antidye_trails" not in d, "antidye_trails must be nuked before running!"
    assert int(d.get("n_antidye", 0)) == 0, f"Expected n_antidye=0, got {d.get('n_antidye')}"
    for t in d.get("bright_trails", []):
        assert t.get("kind") != "trivia_antidye", f"Found trivia_antidye in bright_trails: {t.get('id')}"

    by_pillar: Dict[str, List[Dict[str, Any]]] = {p: [] for p in PILLARS}
    for t in d["bright_trails"]:
        k = str(t.get("kind", ""))
        if k not in PILLAR_SET:
            continue
        ids = [int(x) for x in t["ids"]]
        assert THINK_OPEN_ID in ids and THINK_CLOSE_ID in ids and ids[-1] == IM_END_ID, (
            f"Incomplete trail {t.get('id')} ({k})"
        )
        by_pillar[k].append(dict(id=str(t["id"]), pillar=k, ids=ids))

    traces: List[Dict[str, Any]] = []
    pillar_indices: List[np.ndarray] = []
    split_a_by_pillar: List[np.ndarray] = []
    split_b_by_pillar: List[np.ndarray] = []

    for p in PILLARS:
        rows = sorted(by_pillar[p], key=lambda r: r["id"])
        assert len(rows) >= 6, f"Pillar {p} has too few traces ({len(rows)})"
        start = len(traces)
        traces.extend(rows)
        idxs = np.arange(start, start + len(rows), dtype=np.int32)
        pillar_indices.append(idxs)
        split_a_by_pillar.append(idxs[0::2])
        split_b_by_pillar.append(idxs[1::2])

    N = len(traces)
    sizes = [int(len(x)) for x in pillar_indices]

    # Exact matched-size 7-Random-Group control (shuffles the SAME 72 traces into 7 fake buckets!)
    rng = np.random.default_rng(RAND_GROUP_SEED)
    perm = rng.permutation(N).astype(np.int32)
    rand_group_indices: List[np.ndarray] = []
    rand_split_a: List[np.ndarray] = []
    rand_split_b: List[np.ndarray] = []
    pos = 0
    for sz in sizes:
        grp = perm[pos : pos + sz]
        pos += sz
        rand_group_indices.append(grp)
        rand_split_a.append(grp[0::2])
        rand_split_b.append(grp[1::2])
    assert pos == N

    meta = dict(
        source=str(FULL_DYE_V2_JSON),
        antidye_count=0,
        n_total=N,
        total_tokens=int(sum(len(t["ids"]) for t in traces)),
        pillars=list(PILLARS),
        pillar_counts={p: int(len(by_pillar[p])) for p in PILLARS},
        pillar_tokens={p: int(sum(len(r["ids"]) for r in by_pillar[p])) for p in PILLARS},
        rand_group_seed=RAND_GROUP_SEED,
        rand_group_sizes=sizes,
        pillar_indices=[x.tolist() for x in pillar_indices],
        split_a_by_pillar=[x.tolist() for x in split_a_by_pillar],
        split_b_by_pillar=[x.tolist() for x in split_b_by_pillar],
        rand_group_indices=[x.tolist() for x in rand_group_indices],
        rand_split_a=[x.tolist() for x in rand_split_a],
        rand_split_b=[x.tolist() for x in rand_split_b],
        trace_ids=[t["id"] for t in traces],
        trace_pillars=[t["pillar"] for t in traces],
        trace_lens=[len(t["ids"]) for t in traces],
    )
    return traces, meta


# =============================================================================
# 2. Pure-CPU Self-Test (Ground-Truth Concept Separation + Zero Anti-Trace Hygiene)
# =============================================================================

def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_pillar7_uoi.py ===", flush=True)

    # Synthetic 7-pillar ground truth (8 traces per pillar = 56 traces, 5 channels):
    #   Ch 0: Universal reasoning substrate (energy=10 on ALL 56 traces)
    #   Ch 1: Pure Pillar-3 concept specialist (energy=10 on ALL 8 Pillar-3 traces, 0 elsewhere)
    #   Ch 2: Routing-jitter Pillar-5 concept specialist (energy=10 on 7/8 Pillar-5 traces, 0 on 1)
    #   Ch 3: Single-trace surface/trivia spike (energy=80 on 1 single trace of Pillar 0, 0 elsewhere!)
    #         Notice Ch 3 has the EXACT SAME global sum (80) as Ch 1 (8 * 10 = 80)!
    #   Ch 4: Flat background dust (energy=0.01 on all 56 traces)
    G, T_p = 7, 8
    N_syn = G * T_p
    groups = [np.arange(g * T_p, (g + 1) * T_p, dtype=np.int32) for g in range(G)]
    E_syn = np.zeros((5, N_syn), dtype=np.float64)
    E_syn[0, :] = 10.0
    E_syn[1, groups[3]] = 10.0
    E_syn[2, groups[5][:7]] = 10.0
    E_syn[3, 0] = 80.0
    E_syn[4, :] = 0.01

    cm = compute_layer_core_masks(E_syn, (0.80, 0.90, 0.95))
    uoi = compute_uoi_layer(E_syn, groups, cm)
    glob = intersection_scores_from_matrix(E_syn)

    # Random 7-group shuffle of the same 56 traces (breaks Pillar 3 & Pillar 5 coherence!)
    rng = np.random.default_rng(123)
    perm = rng.permutation(N_syn)
    rand_groups = [perm[g * T_p : (g + 1) * T_p] for g in range(G)]
    rand_uoi = compute_uoi_layer(E_syn, rand_groups, cm)

    # 1. Global Union (Sum) gets fooled by single-trace spike Ch 3 (ties Ch 1 at 80/56!)
    assert abs(glob["sum"][1] - glob["sum"][3]) < 1e-6, glob["sum"]
    # 2. Global Intersection kills pure Pillar-3 specialist Ch 1 (0 in Min/Q25, crushed in Geo!)
    assert glob["min"][1] == 0.0 and glob["q25"][1] == 0.0 and glob["geo"][1] < glob["geo"][4], glob
    # 3. UoI keeps BOTH Universal Ch 0 AND Pillar-3 specialist Ch 1 while CRUSHING Spike Ch 3 & Dust Ch 4!
    assert uoi["ActiveAll"][0] and uoi["ActiveAll"][1] and (not uoi["ActiveAll"][3]), uoi["ActiveAll"]
    assert uoi["Max_Min"][0] > 0.0 and uoi["Max_Min"][1] > 0.0 and uoi["Max_Min"][3] == 0.0, uoi["Max_Min"]
    assert uoi["Max_Q25"][0] > 0.0 and uoi["Max_Q25"][1] > 0.0 and uoi["Max_Q25"][2] > 0.0 and uoi["Max_Q25"][3] == 0.0, uoi["Max_Q25"]
    assert uoi["Max_Geo"][1] > 100.0 * uoi["Max_Geo"][3] and uoi["Max_Geo"][1] > 100.0 * uoi["Max_Geo"][4], uoi["Max_Geo"]
    # 4. Random-7-Group control kills Pillar-3 specialist Ch 1 (since its 8 active traces get scattered across 7 random groups!)
    assert not rand_uoi["ActiveAll"][1] and rand_uoi["Max_Min"][1] == 0.0, (rand_uoi["ActiveAll"], rand_uoi["Max_Min"])
    print("  [PASS] Test 1: UoI recovers Universal + Pillar-Specialist, crushes Spike & Dust, and beats Global ∩ / Global ⋃ / RandGroup7!", flush=True)

    # 5. Layer-scale preservation check
    uoi_2x = compute_uoi_layer(E_syn * 2.0, groups, cm)
    ratio = float(uoi_2x["Max_Geo"][0] / max(uoi["Max_Geo"][0], 1e-30))
    assert abs(ratio - 2.0) < 1e-5, ratio
    print("  [PASS] Test 2: Within-layer pillar equalization preserves exact cross-layer energy scale (2.000x)", flush=True)

    # 6. Real corpus hygiene check (72 traces, 0 anti-traces, 100% </think>+EOS, 0 eval overlap)
    traces, meta = load_pillar7_corpus()
    assert meta["n_total"] == 72 and meta["antidye_count"] == 0, meta
    from fast import ROOT
    from runtime import load_topia_tokenizer
    tok = load_topia_tokenizer(ROOT)
    for t in traces:
        txt = tok.decode(t["ids"]).lower()
        for nd in EVAL_OVERLAP_NEEDLES:
            assert nd not in txt, f"Eval overlap '{nd}' found in trace {t['id']} ({t['pillar']})"
    assert PULLBACK_PATH.exists(), f"Missing {PULLBACK_PATH}"
    print(
        f"  [PASS] Test 3: Real corpus verified ({meta['n_total']} 7-pillar traces, "
        f"{meta['total_tokens']:,} toks, 0 anti-traces, 100% </think>+EOS, 0 eval overlap)",
        flush=True,
    )
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


# =============================================================================
# 3. Single-Pass M5 Metal Measurement + 7-Pillar UoI & Controls
# =============================================================================

def run_measure(batch_size: int = 8) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk, fast_ram_guard, fast_resident
    from tree_run import worker

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    traces, meta = load_pillar7_corpus()
    N = len(traces)
    lens = np.array([len(t["ids"]) for t in traces], dtype=np.int32)
    valid_lens = np.maximum(lens - 1, 1).astype(np.float64)

    p_groups = [np.array(x, dtype=np.int32) for x in meta["pillar_indices"]]
    r_groups = [np.array(x, dtype=np.int32) for x in meta["rand_group_indices"]]
    p_split_a = [np.array(x, dtype=np.int32) for x in meta["split_a_by_pillar"]]
    p_split_b = [np.array(x, dtype=np.int32) for x in meta["split_b_by_pillar"]]
    r_split_a = [np.array(x, dtype=np.int32) for x in meta["rand_split_a"]]
    r_split_b = [np.array(x, dtype=np.int32) for x in meta["rand_split_b"]]
    all_a_idx = np.concatenate(p_split_a)
    all_b_idx = np.concatenate(p_split_b)

    # Length-bucketed right-padded batches (DeltaNet + causal FullAttn are strictly left-to-right!)
    sort_order = np.argsort(lens)
    batches: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for st in range(0, N, batch_size):
        b_idx = sort_order[st : min(N, st + batch_size)]
        max_len = int(lens[b_idx].max())
        pad_ids = np.full((len(b_idx), max_len), IM_END_ID, dtype=np.int32)
        for bi, ti in enumerate(b_idx):
            seq = traces[int(ti)]["ids"]
            pad_ids[bi, : len(seq)] = seq
        batches.append((b_idx.astype(np.int32), pad_ids, lens[b_idx].astype(np.int32)))

    total_padded_toks = sum(int(p.size) for _, p, _ in batches)
    print(
        f"\n=== 7-PILLAR UNION-OF-INTERSECTIONS SINGLE-PASS METAL MEASUREMENT ===\n"
        f"  Traces : {N} clean complete-to-EOS 7-pillar traces (ZERO anti-traces, ZERO tool traces)\n"
        f"  Counts : {meta['pillar_counts']}\n"
        f"  Tokens : {meta['total_tokens']:,} real ({total_padded_toks:,} bucket-padded across {len(batches)} batches)\n"
        f"  Mode   : PLE=ON (healthy parent, exact within-layer sink cure, dimensionless pullback q_tot)",
        flush=True,
    )

    with np.load(PULLBACK_PATH) as pb:
        G_place_all = pb["G_place_pull"].astype(np.float32)
        G_router_all = pb["G_router_pull"].astype(np.float32)
        G_sh_all = pb["G_sh_pull"].astype(np.float32)
        G_exit_all = pb["G_exit_pull"].astype(np.float32)
        exit_scale = float(pb["exit_scale"])

    # Score maps (float32, 20 MB each)
    score_keys = [
        # 7-Pillar Union-of-Intersections
        "UoI_Max_Geo", "UoI_Sum_Geo",
        "UoI_Max_Q25", "UoI_Sum_Q25",
        "UoI_Max_Min", "UoI_Sum_Min",
        "UoI_Max_CoreFreq90", "UoI_Sum_CoreFreq90",
        # Global baselines on exact same 72 traces
        "Global_Geo", "Global_Q10", "Global_Q25", "Global_Min", "Global_Sum",
        # 7-Random-Group Control on exact same 72 traces
        "RandGroup7_Max_Geo", "RandGroup7_Sum_Geo",
        "RandGroup7_Max_Q25", "RandGroup7_Sum_Q25",
        # Stratified Split-A vs Split-B reproducibility maps
        "SplitA_UoI_Max_Geo", "SplitB_UoI_Max_Geo",
        "SplitA_UoI_Sum_Geo", "SplitB_UoI_Sum_Geo",
        "SplitA_UoI_Max_Q25", "SplitB_UoI_Max_Q25",
        "SplitA_UoI_Sum_Q25", "SplitB_UoI_Sum_Q25",
        "SplitA_Global_Geo", "SplitB_Global_Geo",
        "SplitA_Global_Sum", "SplitB_Global_Sum",
        "SplitA_RandGroup7_Max_Geo", "SplitB_RandGroup7_Max_Geo",
        "SplitA_RandGroup7_Sum_Geo", "SplitB_RandGroup7_Sum_Geo",
    ]
    scores_3d: Dict[str, np.ndarray] = {
        k: np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32) for k in score_keys
    }

    hard_keys = [
        "UoI_ActiveAll", "UoI_Active80pct", "UoI_HardCore80", "UoI_HardCore90", "UoI_HardCore95", "UoI_Core90_75pct",
        "Global_ActiveAll", "Global_HardCore90", "Global_Core90_75pct",
        "RandGroup7_ActiveAll", "RandGroup7_HardCore90", "RandGroup7_Core90_75pct",
    ]
    hard_masks: Dict[str, np.ndarray] = {
        k: np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool) for k in hard_keys
    }

    # 7x7 Pillar-Concept Overlap & Universal-vs-Specialist accumulators
    G = len(PILLARS)
    ov_act_inter = np.zeros((G, G), dtype=np.int64)
    ov_act_union = np.zeros((G, G), dtype=np.int64)
    ov_c90_inter = np.zeros((G, G), dtype=np.int64)
    ov_c90_union = np.zeros((G, G), dtype=np.int64)
    ov_c90_75_inter = np.zeros((G, G), dtype=np.int64)
    ov_c90_75_union = np.zeros((G, G), dtype=np.int64)
    geo_dot = np.zeros((G, G), dtype=np.float64)
    geo_norm2 = np.zeros(G, dtype=np.float64)

    # Histograms of how many pillars (0..7) each channel belongs to
    hist_act_all = np.zeros(G + 1, dtype=np.int64)
    hist_c90_all = np.zeros(G + 1, dtype=np.int64)
    hist_c90_75 = np.zeros(G + 1, dtype=np.int64)
    hist_rand_act_all = np.zeros(G + 1, dtype=np.int64)
    hist_rand_c90_75 = np.zeros(G + 1, dtype=np.int64)

    # Per-pillar channel counts
    per_pillar_act = np.zeros(G, dtype=np.int64)
    per_pillar_c90 = np.zeros(G, dtype=np.int64)
    per_pillar_c90_75 = np.zeros(G, dtype=np.int64)

    # Held-out Split-B energy potency accumulators
    split_b_energy_tot = 0.0
    potency_fracs = (0.032, 0.05, 0.10, 0.20, 0.30)
    potency_methods = (
        "UoI_Max_Geo", "UoI_Sum_Geo", "UoI_Max_Q25", "UoI_Sum_Q25",
        "Global_Geo", "Global_Sum", "RandGroup7_Max_Geo", "RandGroup7_Sum_Geo",
    )
    potency_acc = {m: {f: 0.0 for f in potency_fracs} for m in potency_methods}
    layer_summary: List[Dict[str, Any]] = []

    # Flat token->trace map
    tok_trace_parts, tok_valid_parts = [], []
    for b_idx, pad_ids, b_lens in batches:
        _, T_b = pad_ids.shape
        pos_grid = np.arange(T_b, dtype=np.int32)[None, :]
        valid_grid = (pos_grid > 0) & (pos_grid < b_lens[:, None])
        tr_grid = np.repeat(b_idx[:, None], T_b, axis=1)
        tok_trace_parts.append(tr_grid.ravel())
        tok_valid_parts.append(valid_grid.ravel())
    tok_trace_all = np.concatenate(tok_trace_parts, axis=0)
    tok_valid_all = np.concatenate(tok_valid_parts, axis=0)

    with worker():
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(256 << 20)

        h_chunks, ids_chunks = [], []
        for _, pad_ids, _ in batches:
            z = mx.array(pad_ids)
            h_b = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(h_b)
            ids_chunks.append(z)
            h_chunks.append(h_b)

        for l in range(N_LAYERS):
            tl = time.monotonic()
            fast_ram_guard(15.0)
            b = net.layers[l]
            sw = b.mlp.switch_mlp
            att = b.linear_attn if b.is_linear else b.self_attn

            x_parts, ix_parts, pr_parts, rms_parts = [], [], [], []
            for bi in range(len(h_chunks)):
                z = ids_chunks[bi]
                hc = h_chunks[bi]
                B_cur, T_b = int(hc.shape[0]), int(hc.shape[1])
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
                a_in, ha, ia = b.attn_hyper_connection(hc)
                if b.is_linear:
                    a_out = att(a_in, mask=None, cache=None)
                else:
                    pos_b = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_cur, T_b))
                    a_out = att(a_in, mask="causal", cache=None, position_ids=pos_b)
                x_c, hx_c, mi_c = b.mlp_hyper_connection(ha, write=(a_out, ia))
                idx_c, prob_c = _router_topk(b.mlp.gate(x_c), b.mlp.norm_topk_prob)
                rms_c = mx.sqrt(mx.mean(hx_c.astype(mx.float32) ** 2, axis=-1))
                y_c = b.mlp(x_c)
                h_next = hx_c + (y_c[..., None, :] * mi_c[..., None]).reshape(hx_c.shape)
                mx.eval(h_next, x_c, idx_c, prob_c, rms_c)
                h_chunks[bi] = h_next
                x_parts.append(x_c.reshape(-1, D_MODEL))
                ix_parts.append(np.asarray(idx_c, dtype=np.int32).reshape(-1, 8))
                pr_parts.append(np.asarray(prob_c, dtype=np.float32).reshape(-1, 8))
                rms_parts.append(np.asarray(rms_c, dtype=np.float32).reshape(-1))

            x_gpu = mx.concatenate(x_parts, axis=0)
            ix_np = np.concatenate(ix_parts, axis=0)
            pr_np = np.concatenate(pr_parts, axis=0)
            rms_np = np.concatenate(rms_parts, axis=0)
            del x_parts, ix_parts, pr_parts, rms_parts

            med_rms = float(np.median(rms_np[tok_valid_all]))
            tok_rel = np.where(
                tok_valid_all,
                np.clip(med_rms / np.maximum(rms_np, 1e-4), 0.0, 4.0),
                0.0,
            ).astype(np.float32)
            w_np = pr_np * tok_rel[:, None]

            flat_ix = ix_np.ravel()
            order = np.argsort(flat_ix, kind="stable")
            splits = np.cumsum(np.bincount(flat_ix, minlength=N_EXPERTS))[:-1]
            rows = np.split(order, splits)
            w_flat = w_np.ravel()

            G_tot_mx = mx.array(G_place_all[l] + G_router_all[l] + G_sh_all[l] + exit_scale * G_exit_all[l])
            mx.eval(G_tot_mx)

            E_layer = np.zeros((N_EXPERTS, N_CHANNELS, N), dtype=np.float32)
            for st in range(0, N_EXPERTS, 16):
                sub = list(range(st, st + 16))
                g_m, u_m, d_m = _dequant_experts(sw, sub)
                q_tot = mx.maximum(mx.sum((d_m @ G_tot_mx) * d_m, axis=-1), 0.0)

                eval_list = [q_tot]
                batch_meta = []
                for j, ex in enumerate(sub):
                    r_idx = rows[ex]
                    if len(r_idx) == 0:
                        continue
                    we = w_flat[r_idx]
                    ok = we > 0.0
                    if not ok.any():
                        continue
                    tok_i = (r_idx[ok] // 8).astype(np.int32)
                    tr_i = tok_trace_all[tok_i]
                    we_mx = mx.array(we[ok], dtype=mx.float32)[:, None]
                    xe = x_gpu[mx.array(tok_i)].astype(mx.float32)
                    t_pre = xe @ g_m[j].T
                    z = (t_pre * mx.sigmoid(t_pre) * (xe @ u_m[j].T)) * we_mx
                    z2 = z * z
                    e_seq = mx.zeros((N, N_CHANNELS), dtype=mx.float32).at[mx.array(tr_i)].add(z2)
                    e_seq = e_seq * q_tot[j][None, :]
                    bi = len(eval_list)
                    eval_list.append(e_seq)
                    batch_meta.append((ex, bi))

                mx.eval(*eval_list)
                for ex, bi in batch_meta:
                    es = np.asarray(eval_list[bi], dtype=np.float32).T
                    E_layer[ex] = (es / valid_lens[None, :]).astype(np.float32)
                del eval_list, g_m, u_m, d_m

            net.layers[l] = None
            del x_gpu, G_tot_mx

            # =================================================================
            # Exact Float64 UoI + Controls + 7x7 Overlap on Layer l
            # =================================================================
            E_flat = E_layer.reshape(LAYER_CHANNELS, N)
            core_mats = compute_layer_core_masks(E_flat, (0.80, 0.90, 0.95))

            uoi_l = compute_uoi_layer(E_flat, p_groups, core_mats)
            rg_l = compute_uoi_layer(E_flat, r_groups, core_mats)
            gl_l = intersection_scores_from_matrix(E_flat)

            # Store UoI continuous scores
            for k in ("Max_Geo", "Sum_Geo", "Max_Q25", "Sum_Q25", "Max_Min", "Sum_Min", "Max_CoreFreq90", "Sum_CoreFreq90"):
                scores_3d[f"UoI_{k}"][l] = uoi_l[k].reshape(N_EXPERTS, N_CHANNELS)
            for k in ("Max_Geo", "Sum_Geo", "Max_Q25", "Sum_Q25"):
                scores_3d[f"RandGroup7_{k}"][l] = rg_l[k].reshape(N_EXPERTS, N_CHANNELS)
            for k_src, k_dst in (("geo", "Global_Geo"), ("q10", "Global_Q10"), ("q25", "Global_Q25"), ("min", "Global_Min"), ("sum", "Global_Sum")):
                scores_3d[k_dst][l] = gl_l[k_src].reshape(N_EXPERTS, N_CHANNELS)

            # Store Hard Masks
            for hk in ("ActiveAll", "Active80pct", "HardCore80", "HardCore90", "HardCore95", "Core90_75pct"):
                hard_masks[f"UoI_{hk}"][l] = uoi_l[hk].reshape(N_EXPERTS, N_CHANNELS)
            for hk in ("ActiveAll", "HardCore90", "Core90_75pct"):
                hard_masks[f"RandGroup7_{hk}"][l] = rg_l[hk].reshape(N_EXPERTS, N_CHANNELS)

            act_all_glob = (E_flat > 1e-24).all(axis=1)
            c90_all_glob = core_mats[0.90].all(axis=1)
            c90_75_glob = core_mats[0.90].sum(axis=1) >= math.ceil(0.75 * N)
            hard_masks["Global_ActiveAll"][l] = act_all_glob.reshape(N_EXPERTS, N_CHANNELS)
            hard_masks["Global_HardCore90"][l] = c90_all_glob.reshape(N_EXPERTS, N_CHANNELS)
            hard_masks["Global_Core90_75pct"][l] = c90_75_glob.reshape(N_EXPERTS, N_CHANNELS)

            # 7x7 Pillar-Concept Overlap & Universal-vs-Specialist Histograms
            pa = uoi_l["per_group_act_all"]    # (7, M) bool
            pc90 = uoi_l["per_group_c90_all"]  # (7, M) bool
            pc75 = uoi_l["per_group_c90_75"]   # (7, M) bool
            pgeo = uoi_l["per_group_geo"]      # (7, M) float64
            ra = rg_l["per_group_act_all"]
            rc75 = rg_l["per_group_c90_75"]

            per_pillar_act += pa.sum(axis=1)
            per_pillar_c90 += pc90.sum(axis=1)
            per_pillar_c90_75 += pc75.sum(axis=1)

            hist_act_all += np.bincount(pa.sum(axis=0), minlength=G + 1)
            hist_c90_all += np.bincount(pc90.sum(axis=0), minlength=G + 1)
            hist_c90_75 += np.bincount(pc75.sum(axis=0), minlength=G + 1)
            hist_rand_act_all += np.bincount(ra.sum(axis=0), minlength=G + 1)
            hist_rand_c90_75 += np.bincount(rc75.sum(axis=0), minlength=G + 1)

            geo_dot += pgeo @ pgeo.T
            geo_norm2 += np.sum(pgeo * pgeo, axis=1)
            for i in range(G):
                for j in range(i, G):
                    ia = int(np.logical_and(pa[i], pa[j]).sum())
                    ua = int(np.logical_or(pa[i], pa[j]).sum())
                    ov_act_inter[i, j] += ia
                    ov_act_union[i, j] += ua
                    if i != j:
                        ov_act_inter[j, i] += ia
                        ov_act_union[j, i] += ua

                    ic = int(np.logical_and(pc90[i], pc90[j]).sum())
                    uc = int(np.logical_or(pc90[i], pc90[j]).sum())
                    ov_c90_inter[i, j] += ic
                    ov_c90_union[i, j] += uc
                    if i != j:
                        ov_c90_inter[j, i] += ic
                        ov_c90_union[j, i] += uc

                    i75 = int(np.logical_and(pc75[i], pc75[j]).sum())
                    u75 = int(np.logical_or(pc75[i], pc75[j]).sum())
                    ov_c90_75_inter[i, j] += i75
                    ov_c90_75_union[i, j] += u75
                    if i != j:
                        ov_c90_75_inter[j, i] += i75
                        ov_c90_75_union[j, i] += u75

            # Split-A vs Split-B Reproducibility & Held-Out Potency
            uoi_a = compute_uoi_layer(E_flat, p_split_a, core_mats)
            uoi_b = compute_uoi_layer(E_flat, p_split_b, core_mats)
            rg_a = compute_uoi_layer(E_flat, r_split_a, core_mats)
            rg_b = compute_uoi_layer(E_flat, r_split_b, core_mats)
            gl_a = intersection_scores_from_matrix(E_flat[:, all_a_idx])
            gl_b = intersection_scores_from_matrix(E_flat[:, all_b_idx])

            for k in ("Max_Geo", "Sum_Geo", "Max_Q25", "Sum_Q25"):
                scores_3d[f"SplitA_UoI_{k}"][l] = uoi_a[k].reshape(N_EXPERTS, N_CHANNELS)
                scores_3d[f"SplitB_UoI_{k}"][l] = uoi_b[k].reshape(N_EXPERTS, N_CHANNELS)
            for k in ("Max_Geo", "Sum_Geo"):
                scores_3d[f"SplitA_RandGroup7_{k}"][l] = rg_a[k].reshape(N_EXPERTS, N_CHANNELS)
                scores_3d[f"SplitB_RandGroup7_{k}"][l] = rg_b[k].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitA_Global_Geo"][l] = gl_a["geo"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitB_Global_Geo"][l] = gl_b["geo"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitA_Global_Sum"][l] = gl_a["sum"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitB_Global_Sum"][l] = gl_b["sum"].reshape(N_EXPERTS, N_CHANNELS)

            e_b_mean = gl_b["sum"].astype(np.float64)
            split_b_energy_tot += float(e_b_mean.sum())
            split_a_candidates = dict(
                UoI_Max_Geo=uoi_a["Max_Geo"],
                UoI_Sum_Geo=uoi_a["Sum_Geo"],
                UoI_Max_Q25=uoi_a["Max_Q25"],
                UoI_Sum_Q25=uoi_a["Sum_Q25"],
                Global_Geo=gl_a["geo"],
                Global_Sum=gl_a["sum"],
                RandGroup7_Max_Geo=rg_a["Max_Geo"],
                RandGroup7_Sum_Geo=rg_a["Sum_Geo"],
            )
            for m_name, arr_a in split_a_candidates.items():
                ord_a = np.argsort(-arr_a)
                for frac in potency_fracs:
                    k_keep = max(1, int(round(frac * LAYER_CHANNELS)))
                    potency_acc[m_name][frac] += float(e_b_mean[ord_a[:k_keep]].sum())

            layer_summary.append(
                dict(
                    layer=l,
                    uoi_act_pct=round(float(uoi_l["ActiveAll"].mean() * 100.0), 2),
                    glob_act_pct=round(float(act_all_glob.mean() * 100.0), 2),
                    rand7_act_pct=round(float(rg_l["ActiveAll"].mean() * 100.0), 2),
                    uoi_c90_75_pct=round(float(uoi_l["Core90_75pct"].mean() * 100.0), 2),
                    uoi_hc90_pct=round(float(uoi_l["HardCore90"].mean() * 100.0), 2),
                )
            )

            del E_layer, E_flat, core_mats
            if (l + 1) % 4 == 0 or l == 0:
                mx.clear_cache()
                ls = layer_summary[-1]
                print(
                    f"  [L{l:02d}/39] {time.monotonic() - tl:.1f}s (tot {time.monotonic() - t0:.1f}s) | "
                    f"UoI_Act={ls['uoi_act_pct']:5.2f}% (Glob={ls['glob_act_pct']:5.2f}% Rand7={ls['rand7_act_pct']:5.2f}%) | "
                    f"UoI_C90_75={ls['uoi_c90_75_pct']:5.2f}% HC90={ls['uoi_hc90_pct']:4.2f}%",
                    flush=True,
                )

        del e, h_chunks, ids_chunks
        gc.collect()
        mx.clear_cache()

    # =========================================================================
    # Global Summaries: Hard Set Sizes, 7x7 Pillar Overlap, Reproducibility, Potency
    # =========================================================================
    hard_summary = {
        hk: params_for_channels(int(hard_masks[hk].sum())) for hk in hard_keys
    }

    def _mat_dict(inter: np.ndarray, union: np.ndarray) -> Dict[str, Dict[str, float]]:
        out_m: Dict[str, Dict[str, float]] = {}
        for i, pi in enumerate(PILLARS):
            si = PILLAR_SHORT[pi]
            out_m[si] = {}
            for j, pj in enumerate(PILLARS):
                sj = PILLAR_SHORT[pj]
                out_m[si][sj] = round(float(inter[i, j] / max(int(union[i, j]), 1)), 4)
        return out_m

    geo_cos: Dict[str, Dict[str, float]] = {}
    for i, pi in enumerate(PILLARS):
        si = PILLAR_SHORT[pi]
        geo_cos[si] = {}
        for j, pj in enumerate(PILLARS):
            sj = PILLAR_SHORT[pj]
            denom = math.sqrt(max(float(geo_norm2[i] * geo_norm2[j]), 1e-30))
            geo_cos[si][sj] = round(float(geo_dot[i, j] / denom), 4)

    def _hist_dict(h: np.ndarray) -> Dict[str, Any]:
        tot_union = int(h[1:].sum())
        return dict(
            union_channels=tot_union,
            union_pct=round(tot_union / TOTAL_CHANNELS * 100.0, 3),
            by_num_pillars={
                f"{k}_of_7": dict(
                    channels=int(h[k]),
                    pct_of_model=round(int(h[k]) / TOTAL_CHANNELS * 100.0, 3),
                    pct_of_union=round(int(h[k]) / max(tot_union, 1) * 100.0, 2),
                )
                for k in range(1, G + 1)
            },
        )

    repro = {}
    for pct in (1.0, 3.2, 5.0, 10.0, 20.0):
        k_ch = int(round(pct / 100.0 * TOTAL_CHANNELS))
        rand_j = (pct / 100.0) / (2.0 - pct / 100.0)
        repro[f"top_{pct:.1f}pct"] = dict(
            random_baseline=round(rand_j, 4),
            UoI_Max_Geo=round(jaccard_top_k(scores_3d["SplitA_UoI_Max_Geo"], scores_3d["SplitB_UoI_Max_Geo"], k_ch), 4),
            UoI_Sum_Geo=round(jaccard_top_k(scores_3d["SplitA_UoI_Sum_Geo"], scores_3d["SplitB_UoI_Sum_Geo"], k_ch), 4),
            UoI_Max_Q25=round(jaccard_top_k(scores_3d["SplitA_UoI_Max_Q25"], scores_3d["SplitB_UoI_Max_Q25"], k_ch), 4),
            UoI_Sum_Q25=round(jaccard_top_k(scores_3d["SplitA_UoI_Sum_Q25"], scores_3d["SplitB_UoI_Sum_Q25"], k_ch), 4),
            Global_Geo=round(jaccard_top_k(scores_3d["SplitA_Global_Geo"], scores_3d["SplitB_Global_Geo"], k_ch), 4),
            Global_Sum=round(jaccard_top_k(scores_3d["SplitA_Global_Sum"], scores_3d["SplitB_Global_Sum"], k_ch), 4),
            RandGroup7_Max_Geo=round(jaccard_top_k(scores_3d["SplitA_RandGroup7_Max_Geo"], scores_3d["SplitB_RandGroup7_Max_Geo"], k_ch), 4),
            RandGroup7_Sum_Geo=round(jaccard_top_k(scores_3d["SplitA_RandGroup7_Sum_Geo"], scores_3d["SplitB_RandGroup7_Sum_Geo"], k_ch), 4),
        )

    potency = {
        m: {
            f"{int(f * 1000) / 10.0:.1f}pct": round(val / max(split_b_energy_tot, 1e-24) * 100.0, 2)
            for f, val in d_m.items()
        }
        for m, d_m in potency_acc.items()
    }

    per_pillar_summary = {
        PILLAR_SHORT[p]: dict(
            n_traces=meta["pillar_counts"][p],
            tokens=meta["pillar_tokens"][p],
            ActiveAll=params_for_channels(int(per_pillar_act[i])),
            HardCore90=params_for_channels(int(per_pillar_c90[i])),
            Core90_75pct=params_for_channels(int(per_pillar_c90_75[i])),
        )
        for i, p in enumerate(PILLARS)
    }

    np.savez_compressed(OUT_DIR / "uoi_scores_f32.npz", **scores_3d)
    np.savez_compressed(OUT_DIR / "uoi_hard_masks.npz", **hard_masks)

    report = dict(
        wall_s=round(time.monotonic() - t0, 1),
        corpus=meta,
        hard_set_sizes=hard_summary,
        per_pillar_intersections=per_pillar_summary,
        universal_vs_specialist=dict(
            UoI_ActiveAll=_hist_dict(hist_act_all),
            UoI_HardCore90=_hist_dict(hist_c90_all),
            UoI_Core90_75pct=_hist_dict(hist_c90_75),
            RandGroup7_ActiveAll=_hist_dict(hist_rand_act_all),
            RandGroup7_Core90_75pct=_hist_dict(hist_rand_c90_75),
        ),
        pillar_overlap_7x7=dict(
            ActiveAll_Jaccard=_mat_dict(ov_act_inter, ov_act_union),
            HardCore90_Jaccard=_mat_dict(ov_c90_inter, ov_c90_union),
            Core90_75pct_Jaccard=_mat_dict(ov_c90_75_inter, ov_c90_75_union),
            Geo_Cosine=geo_cos,
        ),
        split_reproducibility_jaccard=repro,
        heldout_energy_potency_pct=potency,
        layer_summary=layer_summary,
    )
    (OUT_DIR / "uoi_report.json").write_text(json.dumps(report, indent=2))

    # Plain-English console summary
    print("\n================ 7-PILLAR UNION-OF-INTERSECTIONS X-RAY ================", flush=True)
    print(f"Wall time: {report['wall_s']}s | {N} clean 7-pillar traces ({meta['total_tokens']:,} toks, 0 anti-traces)", flush=True)
    print("\nNATURAL HARD FIXED POINTS (Parameter-Free Sizes):", flush=True)
    for hk in hard_keys:
        hs = hard_summary[hk]
        print(f"  {hk:26s}: {hs['keep_pct']:6.2f}% ({hs['channels']:7,d} ch | {hs['moe_B']:5.2f}B MoE | {hs['standalone_B']:5.2f}B standalone)", flush=True)

    print("\nUNIVERSAL (7/7) vs. SPECIALIST (1/7) BREAKDOWN (UoI_Core90_75pct):", flush=True)
    us = report["universal_vs_specialist"]["UoI_Core90_75pct"]
    print(f"  Total union: {us['union_pct']:.2f}% ({us['union_channels']:,d} ch)", flush=True)
    for k, v in us["by_num_pillars"].items():
        print(f"    {k:7s}: {v['channels']:7,d} ch ({v['pct_of_model']:5.2f}% model | {v['pct_of_union']:5.1f}% of union)", flush=True)

    print("\nSPLIT-A vs SPLIT-B JACCARD OVERLAP (Top 3.2% & 10.0%):", flush=True)
    for k in ("top_3.2pct", "top_10.0pct"):
        print(f"  {k}: {repro[k]}", flush=True)

    print("\nHELD-OUT SPLIT-B ENERGY POTENCY (%):", flush=True)
    for m, vals in potency.items():
        print(f"  {m:20s}: {vals}", flush=True)
    print("=======================================================================\n", flush=True)
    return report


# =============================================================================
# 4. Zero-Fold Pure-Deletion Causal Verification (Track A, Track B, Track C)
# =============================================================================

def prep_verify_masks(tile: int = 8) -> List[Dict[str, Any]]:
    """Build & stage all Track A (Natural Fixed Points) + Track B (<3B 3.2%) masks."""
    sc_path = OUT_DIR / "uoi_scores_f32.npz"
    hm_path = OUT_DIR / "uoi_hard_masks.npz"
    rep_path = OUT_DIR / "uoi_report.json"
    assert sc_path.exists() and hm_path.exists() and rep_path.exists(), "Run --measure first!"

    scores = dict(np.load(sc_path))
    hmasks = dict(np.load(hm_path))
    rng = np.random.default_rng(202607)
    rand_score = rng.uniform(0.0, 1.0, size=(N_LAYERS, N_EXPERTS, N_CHANNELS)).astype(np.float32)

    jobs: List[Dict[str, Any]] = []

    def _stage(tag: str, drop_3d: np.ndarray, *, dead_mask: bool = False, section: str = "A1") -> Path:
        mp = OUT_DIR / f"mask_{tag}.npz"
        np.savez_compressed(mp, drop=drop_3d.astype(bool))
        jobs.append(dict(tag=tag, mask=str(mp), dead_mask=bool(dead_mask), section=section))
        return mp

    # -------------------------------------------------------------------------
    # Track A1: Natural UoI_HardCore90 Fixed Point (7.91% / 4.51B — 2.09x richer than RandGroup7!)
    # -------------------------------------------------------------------------
    drop_hc90 = align_bool_mask_to_tiles(hmasks["UoI_HardCore90"], scores["UoI_Sum_Geo"], tile=tile)
    n_hc90 = int((~drop_hc90).sum())
    pct_hc90 = round(n_hc90 / TOTAL_CHANNELS * 100.0, 2)

    mp_hc90 = _stage("NatHC90_UoI_HardCore90", drop_hc90, dead_mask=False, section="A1")
    jobs.append(dict(tag="NatHC90_UoI_HardCore90_dmask", mask=str(mp_hc90), dead_mask=True, section="A1"))
    _stage("NatHC90_UoI_Max_Geo", select_global_tiles(scores["UoI_Max_Geo"], n_hc90, tile=tile), section="A1")
    _stage("NatHC90_UoI_Sum_Geo", select_global_tiles(scores["UoI_Sum_Geo"], n_hc90, tile=tile), section="A1")
    _stage("NatHC90_UoI_Sum_Q25", select_global_tiles(scores["UoI_Sum_Q25"], n_hc90, tile=tile), section="A1")
    _stage("NatHC90_Global_Geo", select_global_tiles(scores["Global_Geo"], n_hc90, tile=tile), section="A1")
    _stage("NatHC90_Global_Sum", select_global_tiles(scores["Global_Sum"], n_hc90, tile=tile), section="A1")
    _stage("NatHC90_RandGroup7_Sum_Geo", select_global_tiles(scores["RandGroup7_Sum_Geo"], n_hc90, tile=tile), section="A1")
    _stage("NatHC90_Rand", select_per_layer_matched_tiles(rand_score, drop_hc90, tile=tile), section="A1")

    # -------------------------------------------------------------------------
    # Track A2: Natural UoI_HardCore95 Fixed Point (14.05% / 6.49B — matches last session's 14.39%!)
    # -------------------------------------------------------------------------
    drop_hc95 = align_bool_mask_to_tiles(hmasks["UoI_HardCore95"], scores["UoI_Sum_Geo"], tile=tile)
    n_hc95 = int((~drop_hc95).sum())
    pct_hc95 = round(n_hc95 / TOTAL_CHANNELS * 100.0, 2)

    mp_hc95 = _stage("NatHC95_UoI_HardCore95", drop_hc95, dead_mask=False, section="A2")
    jobs.append(dict(tag="NatHC95_UoI_HardCore95_dmask", mask=str(mp_hc95), dead_mask=True, section="A2"))
    _stage("NatHC95_UoI_Sum_Geo", select_global_tiles(scores["UoI_Sum_Geo"], n_hc95, tile=tile), section="A2")
    _stage("NatHC95_Global_Sum", select_global_tiles(scores["Global_Sum"], n_hc95, tile=tile), section="A2")
    _stage("NatHC95_RandGroup7_Sum_Geo", select_global_tiles(scores["RandGroup7_Sum_Geo"], n_hc95, tile=tile), section="A2")

    # -------------------------------------------------------------------------
    # Track B: Natural UoI_HardCore80 Fixed Point (3.18% = 166,912 ch = 2.99B standalone!)
    # -------------------------------------------------------------------------
    drop_hc80 = align_bool_mask_to_tiles(hmasks["UoI_HardCore80"], scores["UoI_Sum_Geo"], tile=tile)
    n_hc80 = int((~drop_hc80).sum())
    pct_hc80 = round(n_hc80 / TOTAL_CHANNELS * 100.0, 2)

    mp_hc80 = _stage("S3p2_UoI_HardCore80", drop_hc80, dead_mask=False, section="B")
    jobs.append(dict(tag="S3p2_UoI_HardCore80_dmask", mask=str(mp_hc80), dead_mask=True, section="B"))
    b_arms = [
        ("S3p2_UoI_Max_Geo", scores["UoI_Max_Geo"]),
        ("S3p2_UoI_Sum_Geo", scores["UoI_Sum_Geo"]),
        ("S3p2_UoI_Sum_Q25", scores["UoI_Sum_Q25"]),
        ("S3p2_Global_Geo", scores["Global_Geo"]),
        ("S3p2_Global_Sum", scores["Global_Sum"]),
        ("S3p2_RandGroup7_Sum_Geo", scores["RandGroup7_Sum_Geo"]),
    ]
    for arm_tag, sc_arr in b_arms:
        _stage(arm_tag, select_global_tiles(sc_arr, n_hc80, tile=tile), section="B")

    manifest = dict(
        tile=tile,
        n_hc90=n_hc90,
        pct_hc90=pct_hc90,
        n_hc95=n_hc95,
        pct_hc95=pct_hc95,
        n_hc80=n_hc80,
        pct_hc80=pct_hc80,
        jobs=jobs,
    )
    (OUT_DIR / "verify_jobs.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"[PREP MASKS COMPLETE] Staged {len(jobs)} jobs | "
        f"UoI_HardCore90={pct_hc90:.2f}% ({n_hc90:,d} ch) | "
        f"UoI_HardCore95={pct_hc95:.2f}% ({n_hc95:,d} ch) | "
        f"UoI_HardCore80={pct_hc80:.2f}% ({n_hc80:,d} ch) -> {OUT_DIR / 'verify_jobs.json'}",
        flush=True,
    )
    return jobs


def run_verify(tile: int = 8) -> Dict[str, Any]:
    """Run all Track A + Track B zero-fold pure-deletion evaluations in clean subprocesses."""
    man_path = OUT_DIR / "verify_jobs.json"
    if not man_path.exists():
        subprocess.run(
            [str(PY_BIN), "-Bu", str(Path(__file__).resolve()), "--prep-masks"],
            check=True,
            cwd=str(THIS_DIR),
        )
    manifest = json.loads(man_path.read_text())
    jobs = manifest["jobs"]

    results: Dict[str, Any] = {}
    cur_sec = None
    for j in jobs:
        tag, mp, dmask, sec = j["tag"], j["mask"], j["dead_mask"], j["section"]
        if sec != cur_sec:
            cur_sec = sec
            if sec == "A1":
                print(
                    f"\n=== [TRACK A1: NATURAL UoI_HardCore90 ({manifest['pct_hc90']:.2f}% / 4.51B)] ZERO-FOLD SHOOTOUT (PLE=ON) ===",
                    flush=True,
                )
            elif sec == "A2":
                print(
                    f"\n=== [TRACK A2: NATURAL UoI_HardCore95 ({manifest['pct_hc95']:.2f}% / 6.49B)] ZERO-FOLD SHOOTOUT (PLE=ON) ===",
                    flush=True,
                )
            else:
                print(
                    f"\n=== [TRACK B: NATURAL UoI_HardCore80 ({manifest['pct_hc80']:.2f}% / 2.99B)] ZERO-FOLD SHOOTOUT (PLE=ON) ===",
                    flush=True,
                )
        eval_json = OUT_DIR / f"eval_{tag}.json"
        if not eval_json.exists():
            cmd = [
                str(PY_BIN), "-Bu", str(Path(__file__).resolve()),
                "--eval-one", tag, str(mp), str(tile),
                "--ple-mode", "on",
            ]
            if dmask:
                cmd.append("--dead-mask")
            subprocess.run(cmd, check=True, cwd=str(THIS_DIR))
        results[tag] = json.loads(eval_json.read_text())

    (OUT_DIR / "verify_summary.json").write_text(json.dumps(results, indent=2))
    print("\n[VERIFY COMPLETE] Saved ->", OUT_DIR / "verify_summary.json", flush=True)
    return results


def run_live(tile: int = 8) -> Dict[str, Any]:
    """Track C: Live 5-problem Reasoning+Trivia Smoke, Blind D1-D5 Tool Harness, & sPLE128."""
    vs_path = OUT_DIR / "verify_summary.json"
    assert vs_path.exists(), "Run --verify first!"
    prev = json.loads(vs_path.read_text())
    live_res: Dict[str, Any] = {}

    def _run_from_path(
        tag: str,
        mp: str,
        *,
        ple_mode: str = "on",
        dmask: bool = False,
        smoke: bool = False,
        harness: bool = False,
    ) -> Dict[str, Any]:
        eval_json = OUT_DIR / f"eval_{tag}.json"
        if not eval_json.exists():
            cmd = [
                str(PY_BIN), "-Bu", str(Path(__file__).resolve()),
                "--eval-one", tag, mp, str(tile),
                "--ple-mode", ple_mode,
            ]
            if dmask:
                cmd.append("--dead-mask")
            if smoke:
                cmd.append("--smoke")
            if harness:
                cmd.append("--harness")
            subprocess.run(cmd, check=True, cwd=str(THIS_DIR))
        return json.loads(eval_json.read_text())

    print("\n=== [TRACK C] LIVE SMOKE + BLIND D1-D5 TOOL HARNESS + sPLE128 ===", flush=True)

    # 1. Best Natural UoI_HardCore95 (14.05% / 6.49B — apples-to-apples with last session's 14.39%)
    uoi_95_keys = [k for k in prev if k.startswith("NatHC95_UoI_")]
    best_95 = max(uoi_95_keys, key=lambda k: (prev[k]["tool_probes"]["overall_p_good"], -prev[k]["probe_fast"]["kl"]))
    mp_b95 = prev[best_95]["mask"]
    dm_b95 = bool(prev[best_95]["dead_expert_mask"])
    mp_g95 = prev["NatHC95_Global_Sum"]["mask"]

    print(f"  [Natural UoI_HardCore95 (14.05%)] Winner={best_95} (dmask={dm_b95}) + NatHC95_UoI_Sum_Geo vs NatHC95_Global_Sum", flush=True)
    live_res[f"Live_{best_95}"] = _run_from_path(
        f"Live_{best_95}", mp_b95, ple_mode="on", dmask=dm_b95, smoke=True, harness=True
    )
    live_res["Live_NatHC95_UoI_Sum_Geo"] = _run_from_path(
        "Live_NatHC95_UoI_Sum_Geo", prev["NatHC95_UoI_Sum_Geo"]["mask"], ple_mode="on", dmask=False, smoke=True, harness=True
    )
    live_res["Live_NatHC95_Global_Sum"] = _run_from_path(
        "Live_NatHC95_Global_Sum", mp_g95, ple_mode="on", dmask=False, smoke=True, harness=True
    )
    live_res[f"Live_{best_95}_sPLE128"] = _run_from_path(
        f"Live_{best_95}_sPLE128", mp_b95, ple_mode="sple128", dmask=dm_b95, smoke=True, harness=False
    )

    # 2. Best Natural UoI_HardCore90 (7.91% / 4.51B) vs matched Global_Sum & RandGroup7_Sum_Geo
    uoi_90_keys = [k for k in prev if k.startswith("NatHC90_UoI_")]
    best_90 = max(uoi_90_keys, key=lambda k: (prev[k]["tool_probes"]["overall_p_good"], -prev[k]["probe_fast"]["kl"]))
    mp_b90 = prev[best_90]["mask"]
    dm_b90 = bool(prev[best_90]["dead_expert_mask"])
    mp_g90 = prev["NatHC90_Global_Sum"]["mask"]
    mp_r90 = prev["NatHC90_RandGroup7_Sum_Geo"]["mask"]

    print(f"  [Natural UoI_HardCore90 (7.91%)] Winner={best_90} (dmask={dm_b90}) vs NatHC90_Global_Sum & RandGroup7", flush=True)
    live_res[f"Live_{best_90}"] = _run_from_path(
        f"Live_{best_90}", mp_b90, ple_mode="on", dmask=dm_b90, smoke=True, harness=True
    )
    live_res["Live_NatHC90_Global_Sum"] = _run_from_path(
        "Live_NatHC90_Global_Sum", mp_g90, ple_mode="on", dmask=False, smoke=True, harness=False
    )
    live_res["Live_NatHC90_RandGroup7_Sum_Geo"] = _run_from_path(
        "Live_NatHC90_RandGroup7_Sum_Geo", mp_r90, ple_mode="on", dmask=False, smoke=True, harness=False
    )

    # 3. Best Natural UoI_HardCore80 (<3B, 3.18% / 2.99B) vs matched S3p2_Global_Sum
    uoi_3_keys = [k for k in prev if k.startswith("S3p2_UoI_")]
    best_3 = max(uoi_3_keys, key=lambda k: (prev[k]["tool_probes"]["overall_p_good"], -prev[k]["probe_fast"]["kl"]))
    mp_b3 = prev[best_3]["mask"]
    dm_b3 = bool(prev[best_3]["dead_expert_mask"])
    mp_g3 = prev["S3p2_Global_Sum"]["mask"]

    print(f"  [Natural UoI_HardCore80 (<3B, 3.18%)] Winner={best_3} (dmask={dm_b3}) vs S3p2_Global_Sum", flush=True)
    live_res[f"Live_{best_3}"] = _run_from_path(f"Live_{best_3}", mp_b3, ple_mode="on", dmask=dm_b3, smoke=True)
    if not dm_b3:
        live_res[f"Live_{best_3}_dmask"] = _run_from_path(f"Live_{best_3}_dmask", mp_b3, ple_mode="on", dmask=True, smoke=True)
    live_res["Live_S3p2_Global_Sum"] = _run_from_path("Live_S3p2_Global_Sum", mp_g3, ple_mode="on", dmask=False, smoke=True)

    (OUT_DIR / "live_summary.json").write_text(json.dumps(live_res, indent=2))
    print("\n[LIVE COMPLETE] Saved ->", OUT_DIR / "live_summary.json", flush=True)
    return live_res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--prep-masks", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--live", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--eval-one", nargs=3, metavar=("TAG", "MASK_NPZ", "TILE"))
    p.add_argument("--ple-mode", default="on", choices=("on", "sple128"))
    p.add_argument("--dead-mask", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--harness", action="store_true")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.eval_one:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        nti.OUT_DIR = OUT_DIR
        tag, mp, tile = args.eval_one
        nti.eval_one_mask(
            tag,
            Path(mp),
            tile=int(tile),
            ple_mode=args.ple_mode,
            dead_expert_mask=args.dead_mask,
            run_smoke=args.smoke,
            run_harness=args.harness,
        )
        return
    if args.prep_masks:
        prep_verify_masks()
        return
    if args.measure or args.run:
        run_measure()
    if args.verify or args.run:
        run_verify()
    if args.live or args.run:
        run_live()


if __name__ == "__main__":
    main()
