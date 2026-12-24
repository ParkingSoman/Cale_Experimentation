#!/usr/bin/env python3
"""Trace-Intersection Reasoning Core Discovery (Zero Folding, Zero SGD).

Tests the pre-registered Trace-Intersection hypothesis:
  "Reasoning is what is in common across everything a coherent model produces.
   The more diverse coherent traces we intersect, the more emergently and cleanly
   we isolate the true reasoning core — without folding."

Runs strictly on the 100% RAM-resident MLX Metal engine (`nt_fast_engine.py`):
  - Pool 1 (Pure Self-Play, N=37): all complete-to-EOS, closed-</think> self-play
    traces from `selfplay_n64_T192.npy` (15 Math, 7 Code, 4 Debug, 11 Logic;
    excluding the 1 OOD1 JS-closure overlap).
  - Pool 2 (Maximum Diversity, N=138): all 37 complete self-play traces + all 101
    complete-to-EOS, 0-overlap traces from `clean_69k_zero_trunc_v1.json` across
    11 additional reasoning/coding/tool/generalist domains (15 domains total!).

Measures exact per-trace dimensionless consumer-weighted energy `e_t(l, e, c)`
(mean energy per valid token so short & long traces share the exact same scale)
across all 40 x 256 x 512 = 5,242,880 routed channels in ONE Metal pass (~2.5 min),
computes exact float64 intersection operators across K = 1..138:
  1. Hard Support Intersection: active (`e_t > 0`) in all K traces
  2. Hard Core-Energy Intersection: `∩_{t=1..K} Core_p(t)` for p in {0.80, 0.90, 0.95}
  3. Fuzzy Min-Energy Intersection: `min_{t=1..K} e_t(l, e, c)`
  4. Smooth / Robust Intersection: Geometric Mean `(∏_t e_t)^(1/K)` & `Q10`/`Q25`
  5. Core Frequency: exact count of traces where channel is in `Core_0.90(t)`
vs. exact matched-K Union (`mean_t e_t`) and Same-Domain (`Math4`) controls,
then runs zero-fold pure-deletion causal verification (`probe_fast`, `S1-S5`,
live 5-problem Reasoning+Trivia Smoke, and `D1-D5` tool harness).

Usage:
  python3 nt_trace_intersection.py --self-test
  python3 nt_trace_intersection.py --measure
  python3 nt_trace_intersection.py --verify
  python3 nt_trace_intersection.py --run
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

D_MODEL = 2048
N_LAYERS = 40
N_EXPERTS = 256
N_CHANNELS = 512
TOTAL_CHANNELS = N_LAYERS * N_EXPERTS * N_CHANNELS  # 5,242,880
LAYER_CHANNELS = N_EXPERTS * N_CHANNELS  # 131,072

IM_END_ID = 248046
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
IMP_DIR = FAST_OUT / "importance"
TRAILS_DIR = FAST_OUT / "trails"
CLEAN69K_PATH = FAST_OUT / "sp_sub3b/clean_69k_zero_trunc_v1.json"
SELFPLAY_NPY = TRAILS_DIR / "selfplay_n64_T192.npy"
SELFPLAY_META = TRAILS_DIR / "selfplay_n64_T192.json"
PULLBACK_PATH = IMP_DIR / "pullback_grams_f32.npz"
SP_UNION4_97_PATH = IMP_DIR / "nt_sp_union4_97.npz"
OUT_DIR = FAST_OUT / "trace_intersection"
PY_BIN = THIS_DIR / "out/fast/env/bin/python"

# Exclude index 6 from selfplay (JS `var i` + `setTimeout`, overlaps held-out OOD1)
SELFPLAY_EXCLUDE = {6}

EVAL_OVERLAP_NEEDLES = (
    "four gates",
    "g1, g2, g3, g4",
    "sum of three whole numbers is even",
    "bell rings if and only if",
    "pipe a fills",
    "pipe fills",
    "burkina faso",
    "7391",
    "4829",
    "payments.log",
    "878458567",
    "var i",
    "settimeout",
    "veridonia",
    "zorbian",
    "westphalia",
    "bulgakov",
    "kazakhstan",
)

K_LADDER = (1, 2, 4, 8, 16, 32, 37, 64, 100, 138)


# =============================================================================
# 1. Pure-CPU Math Primitives & Trace Loader
# =============================================================================

def params_for_channels(n_channels: int) -> Dict[str, float]:
    moe_B = n_channels * 3.0 * D_MODEL / 1e9
    bb_B = 1.96426  # 40L untouched backbone + 32K core BPE + sPLE128
    return dict(
        channels=int(n_channels),
        keep_pct=round(n_channels / TOTAL_CHANNELS * 100.0, 4),
        moe_B=round(moe_B, 4),
        standalone_B=round(bb_B + moe_B, 4),
    )


def per_trace_core_mask(e_layer_t: np.ndarray, p: float) -> np.ndarray:
    """Return bool mask of shape (M,) for the minimal channel set covering fraction `p` of trace energy."""
    v = np.maximum(np.asarray(e_layer_t, dtype=np.float64).ravel(), 0.0)
    tot = float(v.sum())
    out = np.zeros(v.shape[0], dtype=bool)
    if tot <= 1e-30:
        return out
    order = np.argsort(-v)
    cs = np.cumsum(v[order])
    cutoff = int(np.searchsorted(cs, p * tot, side="left"))
    cutoff = min(cutoff, v.shape[0] - 1)
    out[order[: cutoff + 1]] = True
    return out


def compute_layer_core_masks(E_mat: np.ndarray, p_list: Tuple[float, ...] = (0.80, 0.90, 0.95)) -> Dict[float, np.ndarray]:
    """Compute `(M, N_traces)` bool core masks for each fraction `p` on one layer's `(M, N)` matrix."""
    M, N = E_mat.shape
    out = {p: np.zeros((M, N), dtype=bool) for p in p_list}
    for t in range(N):
        v = np.maximum(E_mat[:, t].astype(np.float64), 0.0)
        tot = float(v.sum())
        if tot <= 1e-30:
            continue
        order = np.argsort(-v)
        cs = np.cumsum(v[order])
        for p in p_list:
            cutoff = min(int(np.searchsorted(cs, p * tot, side="left")), M - 1)
            out[p][order[: cutoff + 1], t] = True
    return out


def intersection_scores_from_matrix(E_sub: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute exact intersection & union scores from `(M, K)` nonnegative per-trace energies.

    Returns dict of 1D float32 arrays of shape `(M,)`:
      - min: strict fuzzy intersection `min_t e_t` (0 if missing on ANY trace!)
      - geo: geometric mean `exp(mean_t log(e_t + eps))` (adaptive floor so zeros pay heavy penalty)
      - q10: 10th-percentile energy across traces (tolerates 10% discrete routing misses)
      - q25: 25th-percentile energy across traces (tolerates 25% discrete routing misses)
      - sum: mean_t e_t (exact union / arithmetic average baseline)
    """
    E = np.maximum(np.asarray(E_sub, dtype=np.float64), 0.0)
    nz = E[E > 1e-30]
    eps = float(np.median(nz)) * 1e-12 if nz.size > 0 else 1e-24
    eps = max(eps, 1e-30)

    s_min = np.min(E, axis=1)
    s_geo = np.exp(np.mean(np.log(E + eps), axis=1)) - eps
    s_geo = np.maximum(s_geo, 0.0)
    s_q10 = np.quantile(E, 0.10, axis=1)
    s_q25 = np.quantile(E, 0.25, axis=1)
    s_sum = np.mean(E, axis=1)
    return dict(
        min=s_min.astype(np.float32),
        geo=s_geo.astype(np.float32),
        q10=s_q10.astype(np.float32),
        q25=s_q25.astype(np.float32),
        sum=s_sum.astype(np.float32),
    )


def select_global_tiles(score_3d: np.ndarray, total_channels: int, tile: int = 8) -> np.ndarray:
    """Exact global top-tile selection with ZERO layer quotas. Returns drop_3d (40, 256, 512) bool."""
    L, E, W = score_3d.shape
    total_channels = int((total_channels // tile) * tile)
    total_channels = max(tile, min(total_channels, L * E * W))
    n_slots = W // tile
    n_tiles_keep = total_channels // tile
    ord_c = np.argsort(-score_3d, axis=2)
    s_ord = np.take_along_axis(score_3d, ord_c, axis=2)
    t_scores = s_ord.reshape(L, E, n_slots, tile).sum(axis=3)
    flat = t_scores.ravel()
    top = np.argpartition(flat, flat.size - n_tiles_keep)[-n_tiles_keep:]
    t_keep = np.zeros(flat.size, dtype=bool)
    t_keep[top] = True
    n_t_e = t_keep.reshape(L, E, n_slots).sum(axis=2)
    drop = np.ones((L, E, W), dtype=bool)
    for l in range(L):
        for ex in np.flatnonzero(n_t_e[l] > 0):
            drop[l, ex, ord_c[l, ex, : int(n_t_e[l, ex]) * tile]] = False
    assert int((~drop).sum()) == total_channels, (int((~drop).sum()), total_channels)
    return drop


def align_bool_mask_to_tiles(keep_3d: np.ndarray, score_tiebreak: np.ndarray, tile: int = 8) -> np.ndarray:
    """Convert an arbitrary natural bool keep mask into an exact tile-aligned `drop_3d` with matched count."""
    target_ch = int((int(keep_3d.sum()) // tile) * tile)
    target_ch = max(tile, target_ch)
    # Give kept channels a large bonus above unkept channels, tie-breaking smoothly with score_tiebreak
    s_norm = score_tiebreak.astype(np.float64)
    s_max = max(float(s_norm.max()), 1e-12)
    composite = keep_3d.astype(np.float64) * 10.0 + (s_norm / s_max)
    return select_global_tiles(composite, target_ch, tile=tile)


def select_per_layer_matched_tiles(score_3d: np.ndarray, ref_drop_3d: np.ndarray, tile: int = 8) -> np.ndarray:
    """Match exact per-layer channel count of `ref_drop_3d` using `score_3d`."""
    L, E, W = score_3d.shape
    n_slots = W // tile
    drop = np.ones((L, E, W), dtype=bool)
    for l in range(L):
        k_ch = int((~ref_drop_3d[l]).sum())
        k_ch = (k_ch // tile) * tile
        if k_ch <= 0:
            continue
        n_t = k_ch // tile
        ord_c = np.argsort(-score_3d[l], axis=1)
        s_ord = np.take_along_axis(score_3d[l], ord_c, axis=1)
        t_scores = s_ord.reshape(E, n_slots, tile).sum(axis=2)
        flat = t_scores.ravel()
        top = np.argpartition(flat, flat.size - n_t)[-n_t:]
        t_keep = np.zeros(flat.size, dtype=bool)
        t_keep[top] = True
        n_t_e = t_keep.reshape(E, n_slots).sum(axis=1)
        for ex in np.flatnonzero(n_t_e > 0):
            drop[l, ex, ord_c[ex, : int(n_t_e[ex]) * tile]] = False
    return drop


def load_coherent_trace_corpus() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load ALL 138 complete-to-EOS, 0-overlap coherent traces ordered for maximal diversity.

    Ordering:
      - [0..15]:  4 balanced self-play quartets (Math, Code, Debug, Logic) x 4
      - [16..36]: remaining 21 complete self-play traces (round-robin across remaining domains)
      - [37..137]: all 101 complete clean_69k traces (round-robin across all 11 domains)
    """
    sp_arr = np.load(SELFPLAY_NPY).astype(np.int32)
    sp_meta = json.loads(SELFPLAY_META.read_text(encoding="utf-8"))
    sp_qs = sp_meta["questions"]

    cats = ("sp_math", "sp_code", "sp_debug", "sp_logic")
    by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in cats}
    for idx in range(len(sp_arr)):
        if idx in SELFPLAY_EXCLUDE:
            continue
        row = sp_arr[idx]
        if (row == THINK_OPEN_ID).any() and (row == THINK_CLOSE_ID).any() and int((row == IM_END_ID).sum()) >= 2:
            cat = cats[idx % 4]
            # Trim any trailing padding after the 2nd <|im_end|> + optional newline if present,
            # or keep full 192 tokens (in selfplay_n64_T192, sequences continue cleanly).
            # Actually check where assistant EOS occurs so we never include post-EOS garbage!
            im_positions = np.flatnonzero(row == IM_END_ID)
            end_pos = int(im_positions[1]) + 1  # inclusive of assistant <|im_end|>
            ids = row[:end_pos].tolist()
            by_cat[cat].append(
                dict(
                    id=f"sp_{idx:02d}",
                    pool="selfplay",
                    domain=cat,
                    prompt=sp_qs[idx] if idx < len(sp_qs) else "",
                    ids=ids,
                )
            )

    # First 16 = 4 balanced quartets [Math, Code, Debug, Logic]
    sp_ordered: List[Dict[str, Any]] = []
    min_q = min(len(by_cat[c]) for c in cats)
    assert min_q >= 4, {c: len(by_cat[c]) for c in cats}
    for q in range(4):
        for c in cats:
            sp_ordered.append(by_cat[c][q])
    # Remaining self-play round-robin
    rem_lists = [by_cat[c][4:] for c in cats]
    while any(rem_lists):
        for lst in rem_lists:
            if lst:
                sp_ordered.append(lst.pop(0))

    n_sp = len(sp_ordered)

    # Load clean_69k_zero_trunc_v1.json (101 traces across 11 domains)
    c69 = json.loads(CLEAN69K_PATH.read_text(encoding="utf-8"))
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for t in c69["trails"]:
        ids = [int(x) for x in t["ids"]]
        assert THINK_OPEN_ID in ids and THINK_CLOSE_ID in ids and IM_END_ID in ids, t["id"]
        dom = str(t["kind"])
        by_dom.setdefault(dom, []).append(
            dict(
                id=str(t["id"]),
                pool="clean69k",
                domain=dom,
                prompt="",
                ids=ids,
            )
        )
    # Round-robin across all 11 domains (sorted by name for 100% determinism)
    dom_names = sorted(by_dom.keys())
    dom_queues = [list(by_dom[d]) for d in dom_names]
    c69_ordered: List[Dict[str, Any]] = []
    while any(dom_queues):
        for q in dom_queues:
            if q:
                c69_ordered.append(q.pop(0))

    traces = sp_ordered + c69_ordered
    math4_indices = [i for i, t in enumerate(sp_ordered) if t["domain"] == "sp_math"][:4]
    meta = dict(
        n_total=len(traces),
        n_selfplay=n_sp,
        n_clean69k=len(c69_ordered),
        total_tokens=int(sum(len(t["ids"]) for t in traces)),
        domains=dict(Counter(t["domain"] for t in traces)),
        math4_indices=math4_indices,
        trace_ids=[t["id"] for t in traces],
        trace_domains=[t["domain"] for t in traces],
        trace_lens=[len(t["ids"]) for t in traces],
    )
    return traces, meta


def jaccard_top_k(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Exact Jaccard overlap between top-k indices of two flattened score arrays."""
    fa = np.asarray(a, dtype=np.float64).ravel()
    fb = np.asarray(b, dtype=np.float64).ravel()
    k = max(1, min(int(k), fa.size))
    ia = np.argpartition(fa, fa.size - k)[-k:]
    ib = np.argpartition(fb, fb.size - k)[-k:]
    inter = int(np.intersect1d(ia, ib).size)
    union = 2 * k - inter
    return float(inter / max(union, 1))


# =============================================================================
# 2. Pure-CPU Self-Test
# =============================================================================

def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_trace_intersection.py ===", flush=True)

    # Test 1: Spike Rejection + Flat-Dust Rejection
    K = 8
    # Channel 0: True universal reasoning core (steady energy=10 across all K traces)
    # Channel 1: Single-trace trivia spike (energy=80 on trace 0, 0 on traces 1..7 -> SAME sum=80!)
    # Channel 2: Flat background dust (energy=0.01 on all K traces -> SAME entropy breadth=K!)
    # Channel 3: 7-of-8 core (energy=10 on 7 traces, 0 on 1 trace -> tests Q25/Geo vs strict Min)
    E_syn = np.zeros((4, K), dtype=np.float64)
    E_syn[0, :] = 10.0
    E_syn[1, 0] = 80.0
    E_syn[2, :] = 0.01
    E_syn[3, :7] = 10.0

    sc = intersection_scores_from_matrix(E_syn)
    # Union (sum) ties Ch0 and Ch1 at 10.0!
    assert abs(sc["sum"][0] - sc["sum"][1]) < 1e-6, sc["sum"]
    # Strict Min crushes BOTH Ch1 (spike -> 0) and Ch2 (dust -> 0.01), putting Ch0 #1 by 1000x!
    assert sc["min"][0] > 9.9 and sc["min"][1] == 0.0 and sc["min"][2] < 0.02, sc["min"]
    # Geo crushes BOTH Ch1 (spike) and Ch2 (dust), and ranks Ch0 > Ch3 > Ch2 > Ch1!
    assert sc["geo"][0] > sc["geo"][3] > sc["geo"][2] > sc["geo"][1], sc["geo"]
    # Q25 keeps Ch0 and Ch3 (7-of-8) while crushing Ch1 (spike -> 0) and Ch2 (dust -> 0.01)!
    assert sc["q25"][0] > 9.9 and sc["q25"][3] > 9.9 and sc["q25"][1] == 0.0 and sc["q25"][2] < 0.02, sc["q25"]
    # HardCore_0.80 intersection keeps ONLY Ch0 (and not Ch1 spike, not Ch2 dust)!
    cm = compute_layer_core_masks(E_syn, (0.80,))[0.80]
    hard_all = cm.all(axis=1)
    assert hard_all[0] and (not hard_all[1]) and (not hard_all[2]), hard_all
    print("  [PASS] Test 1: Spike rejection & flat-dust rejection exact across Min/Geo/Q25/HardCore", flush=True)

    # Test 2: Exact tile & parameter parity
    rng = np.random.default_rng(7)
    s_a = rng.uniform(0.0, 1.0, size=(4, 16, 64))
    s_b = rng.uniform(0.0, 1.0, size=(4, 16, 64))
    d_a = select_global_tiles(s_a, 512, tile=8)
    d_b = select_global_tiles(s_b, 512, tile=8)
    d_m = select_per_layer_matched_tiles(s_b, d_a, tile=8)
    assert int((~d_a).sum()) == 512 and int((~d_b).sum()) == 512 and int((~d_m).sum()) == 512
    assert np.array_equal((~d_a).sum(axis=(1, 2)), (~d_m).sum(axis=(1, 2)))
    print("  [PASS] Test 2: Global & per-layer tile parity exact", flush=True)

    # Test 3: Real corpus hygiene (100% closed </think> + EOS + 0 eval overlap)
    traces, meta = load_coherent_trace_corpus()
    assert meta["n_selfplay"] == 37, meta["n_selfplay"]
    assert meta["n_clean69k"] == 101, meta["n_clean69k"]
    assert meta["n_total"] == 138, meta["n_total"]
    # First 4 traces must be 1 of each self-play domain
    assert [t["domain"] for t in traces[:4]] == ["sp_math", "sp_code", "sp_debug", "sp_logic"]
    assert [t["domain"] for t in traces[4:8]] == ["sp_math", "sp_code", "sp_debug", "sp_logic"]
    from runtime import load_topia_tokenizer
    from fast_fetch import ROOT
    tok = load_topia_tokenizer(ROOT)
    for t in traces:
        txt = tok.decode(t["ids"]).lower()
        for nd in EVAL_OVERLAP_NEEDLES:
            assert nd not in txt, f"Eval overlap '{nd}' found in trace {t['id']}!"
    assert PULLBACK_PATH.exists(), f"Missing {PULLBACK_PATH}"
    print(
        f"  [PASS] Test 3: Corpus verified ({meta['n_total']} traces: {meta['n_selfplay']} SP + "
        f"{meta['n_clean69k']} clean69k, {meta['total_tokens']:,} toks, 100% </think>+EOS, 0 eval overlap)",
        flush=True,
    )
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


# =============================================================================
# 3. Single-Pass M5 Metal Measurement + Exact Float64 Intersection Analysis
# =============================================================================

def run_measure(batch_size: int = 8) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk, fast_ram_guard, fast_resident
    from tree_run import worker

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    traces, corpus_meta = load_coherent_trace_corpus()
    N = len(traces)
    lens = np.array([len(t["ids"]) for t in traces], dtype=np.int32)
    valid_lens = np.maximum(lens - 1, 1).astype(np.float64)  # pos > 0 tokens per trace

    # Length-bucketed batches (right-padded; DeltaNet + causal FullAttn are strictly left-to-right,
    # so right-padding has ZERO effect on real tokens 0..len-1, and pad positions have tok_rel=0!)
    sort_order = np.argsort(lens)
    batches: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (orig_trace_idx, padded_ids, real_lens)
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
        f"\n=== TRACE-INTERSECTION SINGLE-PASS METAL MEASUREMENT ===\n"
        f"  Traces: {N} coherent complete-to-EOS traces ({corpus_meta['n_selfplay']} self-play + "
        f"{corpus_meta['n_clean69k']} clean69k across {len(corpus_meta['domains'])} domains)\n"
        f"  Tokens: {corpus_meta['total_tokens']:,} real ({total_padded_toks:,} bucket-padded across {len(batches)} batches)\n"
        f"  Mode  : PLE=ON (healthy parent, exact within-layer sink cure, dimensionless pullback q_tot)",
        flush=True,
    )

    with np.load(PULLBACK_PATH) as pb:
        G_place_all = pb["G_place_pull"].astype(np.float32)
        G_router_all = pb["G_router_pull"].astype(np.float32)
        G_sh_all = pb["G_sh_pull"].astype(np.float32)
        G_exit_all = pb["G_exit_pull"].astype(np.float32)
        exit_scale = float(pb["exit_scale"])

    # Pre-allocate compact float32 score maps across all 40 x 256 x 512 (~20 MB each)
    score_keys = [
        "Inter_Min_Math4", "Inter_Geo_Math4", "Union_Sum_Math4",
        "Inter_Min_K4", "Inter_Geo_K4", "Inter_Q25_K4", "Union_Sum_K4",
        "Inter_Min_K8", "Inter_Geo_K8", "Inter_Q25_K8", "Union_Sum_K8",
        "Inter_Min_K16", "Inter_Geo_K16", "Inter_Q25_K16", "Union_Sum_K16",
        "Inter_Min_K37", "Inter_Geo_K37", "Inter_Q10_K37", "Inter_Q25_K37", "Union_Sum_K37",
        "Inter_Min_K64", "Inter_Geo_K64", "Inter_Q10_K64", "Union_Sum_K64",
        "Inter_Min_K138", "Inter_Geo_K138", "Inter_Q10_K138", "Inter_Q25_K138", "Union_Sum_K138",
        "CoreFreq90_K16", "CoreFreq90_K37", "CoreFreq90_K138",
        "ActiveCount_K37", "ActiveCount_K138",
        # Split A vs Split B (even/odd across all 138, plus Q0 vs Q1 at K=4, Q0+Q1 vs Q2+Q3 at K=8)
        "SplitA_Geo_69", "SplitB_Geo_69", "SplitA_Sum_69", "SplitB_Sum_69",
        "SplitA_Q10_69", "SplitB_Q10_69",
        "SplitA_Geo_K4", "SplitB_Geo_K4", "SplitA_Sum_K4", "SplitB_Sum_K4",
        "SplitA_Geo_K8", "SplitB_Geo_K8", "SplitA_Sum_K8", "SplitB_Sum_K8",
    ]
    scores_3d: Dict[str, np.ndarray] = {
        k: np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32) for k in score_keys
    }
    # Natural exact-intersection bool masks saved directly for K=4, 8, 16, 37, 138
    hard_masks: Dict[str, np.ndarray] = {}
    for k in (4, 8, 16, 37, 138):
        hard_masks[f"ActiveAll_K{k}"] = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
        for p_tag in ("80", "90", "95"):
            hard_masks[f"HardCore{p_tag}_K{k}"] = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)

    # Exact shrinkage table accumulators across K_LADDER (global + per-layer)
    shrink_counts: Dict[str, Dict[int, int]] = {
        "ActiveAll": {k: 0 for k in K_LADDER},
        "Active90pct": {k: 0 for k in K_LADDER},
        "HardCore80_All": {k: 0 for k in K_LADDER},
        "HardCore90_All": {k: 0 for k in K_LADDER},
        "HardCore95_All": {k: 0 for k in K_LADDER},
        "HardCore90_90pct": {k: 0 for k in K_LADDER},
        "HardCore90_75pct": {k: 0 for k in K_LADDER},
        "Union_ActiveAny": {k: 0 for k in K_LADDER},
        "Union_Core90_Any": {k: 0 for k in K_LADDER},
    }
    # Per-layer shrinkage for K in (4, 16, 37, 138)
    layer_shrink: List[Dict[str, Any]] = []

    # Held-out energy potency accumulators on Split B (69 odd traces)
    split_a_idx = np.arange(0, N, 2, dtype=np.int32)
    split_b_idx = np.arange(1, N, 2, dtype=np.int32)
    math4_idx = np.array(corpus_meta["math4_indices"], dtype=np.int32)
    split_b_energy_tot = 0.0
    potency_fracs = (0.032, 0.05, 0.10, 0.20, 0.50)
    potency_acc = {
        m: {f: 0.0 for f in potency_fracs}
        for m in ("Geo69", "Q10_69", "Sum69", "Min69")
    }

    # Build flat token->trace map across all batches ONCE
    tok_trace_parts = []
    tok_valid_parts = []
    for b_idx, pad_ids, b_lens in batches:
        B_cur, T_b = pad_ids.shape
        pos_grid = np.arange(T_b, dtype=np.int32)[None, :]
        valid_grid = (pos_grid > 0) & (pos_grid < b_lens[:, None])
        tr_grid = np.repeat(b_idx[:, None], T_b, axis=1)
        tok_trace_parts.append(tr_grid.ravel())
        tok_valid_parts.append(valid_grid.ravel())
    tok_trace_all = np.concatenate(tok_trace_parts, axis=0)  # (N_tok_pad,)
    tok_valid_all = np.concatenate(tok_valid_parts, axis=0)  # (N_tok_pad,) bool
    n_real_valid_toks = int(tok_valid_all.sum())

    with worker():
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(256 << 20)

        # Initialize 4-stream embeddings per bucket
        h_chunks = []
        ids_chunks = []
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

            # Exact within-layer relative sink cure; strictly 0 on pos==0 and padding!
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

            # Exact per-trace energy matrix for layer l: (256 * 512, N) float32 (~72 MB)
            E_layer = np.zeros((N_EXPERTS, N_CHANNELS, N), dtype=np.float32)

            for st in range(0, N_EXPERTS, 16):
                sub = list(range(st, st + 16))
                g_m, u_m, d_m = _dequant_experts(sw, sub)
                q_tot = mx.maximum(mx.sum((d_m @ G_tot_mx) * d_m, axis=-1), 0.0)  # (16, 512)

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
                    z2 = z * z  # (n_hits, 512)
                    e_seq = mx.zeros((N, N_CHANNELS), dtype=mx.float32).at[mx.array(tr_i)].add(z2)
                    # Dimensionless consumer pullback scaling
                    e_seq = e_seq * q_tot[j][None, :]
                    bi = len(eval_list)
                    eval_list.append(e_seq)
                    batch_meta.append((ex, bi))

                mx.eval(*eval_list)
                for ex, bi in batch_meta:
                    # Normalize each trace by its valid token count -> exact mean energy per token!
                    es = np.asarray(eval_list[bi], dtype=np.float32).T  # (512, N)
                    E_layer[ex] = (es / valid_lens[None, :]).astype(np.float32)
                del eval_list, g_m, u_m, d_m

            net.layers[l] = None
            del x_gpu, G_tot_mx

            # =================================================================
            # Exact float64 Intersection Computations on Layer l (M = 131,072)
            # =================================================================
            E_flat = E_layer.reshape(LAYER_CHANNELS, N)
            act_mat = E_flat > 1e-24  # (M, N) bool
            core_mats = compute_layer_core_masks(E_flat, (0.80, 0.90, 0.95))

            # Prefix shrinkage ladder across K_LADDER
            for k in K_LADDER:
                act_k = act_mat[:, :k]
                c80_k = core_mats[0.80][:, :k]
                c90_k = core_mats[0.90][:, :k]
                c95_k = core_mats[0.95][:, :k]
                a_sum = act_k.sum(axis=1)
                c90_sum = c90_k.sum(axis=1)
                thr90 = math.ceil(0.90 * k)
                thr75 = math.ceil(0.75 * k)

                shrink_counts["ActiveAll"][k] += int((a_sum == k).sum())
                shrink_counts["Active90pct"][k] += int((a_sum >= thr90).sum())
                shrink_counts["HardCore80_All"][k] += int(c80_k.all(axis=1).sum())
                shrink_counts["HardCore90_All"][k] += int(c90_k.all(axis=1).sum())
                shrink_counts["HardCore95_All"][k] += int(c95_k.all(axis=1).sum())
                shrink_counts["HardCore90_90pct"][k] += int((c90_sum >= thr90).sum())
                shrink_counts["HardCore90_75pct"][k] += int((c90_sum >= thr75).sum())
                shrink_counts["Union_ActiveAny"][k] += int((a_sum > 0).sum())
                shrink_counts["Union_Core90_Any"][k] += int((c90_sum > 0).sum())

                if k in (4, 8, 16, 37, 138):
                    hard_masks[f"ActiveAll_K{k}"][l] = (a_sum == k).reshape(N_EXPERTS, N_CHANNELS)
                    hard_masks[f"HardCore80_K{k}"][l] = c80_k.all(axis=1).reshape(N_EXPERTS, N_CHANNELS)
                    hard_masks[f"HardCore90_K{k}"][l] = c90_k.all(axis=1).reshape(N_EXPERTS, N_CHANNELS)
                    hard_masks[f"HardCore95_K{k}"][l] = c95_k.all(axis=1).reshape(N_EXPERTS, N_CHANNELS)

            layer_shrink.append(
                dict(
                    layer=l,
                    active_K4_pct=round(float(hard_masks["ActiveAll_K4"][l].mean() * 100.0), 2),
                    core90_K4_pct=round(float(hard_masks["HardCore90_K4"][l].mean() * 100.0), 2),
                    core90_K16_pct=round(float(hard_masks["HardCore90_K16"][l].mean() * 100.0), 2),
                    core90_K37_pct=round(float(hard_masks["HardCore90_K37"][l].mean() * 100.0), 2),
                    core90_K138_pct=round(float(hard_masks["HardCore90_K138"][l].mean() * 100.0), 2),
                    active_K138_pct=round(float(hard_masks["ActiveAll_K138"][l].mean() * 100.0), 2),
                )
            )

            # Continuous intersection & union scores across K ladder
            def _store(tag_suffix: str, idxs: Sequence[int], keep_q10: bool = False, keep_q25: bool = False):
                sc = intersection_scores_from_matrix(E_flat[:, idxs])
                scores_3d[f"Inter_Min_{tag_suffix}"][l] = sc["min"].reshape(N_EXPERTS, N_CHANNELS)
                scores_3d[f"Inter_Geo_{tag_suffix}"][l] = sc["geo"].reshape(N_EXPERTS, N_CHANNELS)
                scores_3d[f"Union_Sum_{tag_suffix}"][l] = sc["sum"].reshape(N_EXPERTS, N_CHANNELS)
                if keep_q10:
                    scores_3d[f"Inter_Q10_{tag_suffix}"][l] = sc["q10"].reshape(N_EXPERTS, N_CHANNELS)
                if keep_q25:
                    scores_3d[f"Inter_Q25_{tag_suffix}"][l] = sc["q25"].reshape(N_EXPERTS, N_CHANNELS)
                return sc

            _store("Math4", math4_idx)
            _store("K4", slice(0, 4), keep_q25=True)
            _store("K8", slice(0, 8), keep_q25=True)
            _store("K16", slice(0, 16), keep_q25=True)
            _store("K37", slice(0, 37), keep_q10=True, keep_q25=True)
            _store("K64", slice(0, 64), keep_q10=True)
            _store("K138", slice(0, 138), keep_q10=True, keep_q25=True)

            # CoreFreq90 & ActiveCount (integer count + tiny normalized geo tie-breaker!)
            for k_tag, k_n in (("K16", 16), ("K37", 37), ("K138", 138)):
                cf = core_mats[0.90][:, :k_n].sum(axis=1).astype(np.float32)
                g_tie = scores_3d[f"Inter_Geo_{k_tag}"][l].ravel()
                g_tie = g_tie / max(float(g_tie.max()), 1e-12) * 0.5
                scores_3d[f"CoreFreq90_{k_tag}"][l] = (cf + g_tie).reshape(N_EXPERTS, N_CHANNELS)
            for k_tag, k_n in (("K37", 37), ("K138", 138)):
                ac = act_mat[:, :k_n].sum(axis=1).astype(np.float32)
                g_tie = scores_3d[f"Inter_Geo_{k_tag}"][l].ravel()
                g_tie = g_tie / max(float(g_tie.max()), 1e-12) * 0.5
                scores_3d[f"ActiveCount_{k_tag}"][l] = (ac + g_tie).reshape(N_EXPERTS, N_CHANNELS)

            # Split A vs Split B reproducibility & held-out potency
            sc_a69 = intersection_scores_from_matrix(E_flat[:, split_a_idx])
            sc_b69 = intersection_scores_from_matrix(E_flat[:, split_b_idx])
            scores_3d["SplitA_Geo_69"][l] = sc_a69["geo"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitB_Geo_69"][l] = sc_b69["geo"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitA_Q10_69"][l] = sc_a69["q10"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitB_Q10_69"][l] = sc_b69["q10"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitA_Sum_69"][l] = sc_a69["sum"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitB_Sum_69"][l] = sc_b69["sum"].reshape(N_EXPERTS, N_CHANNELS)

            # Held-out energy potency on Split B (how much of Split B's mean energy is captured by Split A's top-f%)
            e_b_mean = sc_b69["sum"].astype(np.float64)
            split_b_energy_tot += float(e_b_mean.sum())
            for m_name, arr_a in (
                ("Geo69", sc_a69["geo"]),
                ("Q10_69", sc_a69["q10"]),
                ("Min69", sc_a69["min"]),
                ("Sum69", sc_a69["sum"]),
            ):
                ord_a = np.argsort(-arr_a)
                for frac in potency_fracs:
                    k_keep = max(1, int(round(frac * LAYER_CHANNELS)))
                    potency_acc[m_name][frac] += float(e_b_mean[ord_a[:k_keep]].sum())

            sc_ak4 = intersection_scores_from_matrix(E_flat[:, 0:4])
            sc_bk4 = intersection_scores_from_matrix(E_flat[:, 4:8])
            scores_3d["SplitA_Geo_K4"][l] = sc_ak4["geo"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitB_Geo_K4"][l] = sc_bk4["geo"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitA_Sum_K4"][l] = sc_ak4["sum"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitB_Sum_K4"][l] = sc_bk4["sum"].reshape(N_EXPERTS, N_CHANNELS)

            sc_ak8 = intersection_scores_from_matrix(E_flat[:, 0:8])
            sc_bk8 = intersection_scores_from_matrix(E_flat[:, 8:16])
            scores_3d["SplitA_Geo_K8"][l] = sc_ak8["geo"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitB_Geo_K8"][l] = sc_bk8["geo"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitA_Sum_K8"][l] = sc_ak8["sum"].reshape(N_EXPERTS, N_CHANNELS)
            scores_3d["SplitB_Sum_K8"][l] = sc_bk8["sum"].reshape(N_EXPERTS, N_CHANNELS)

            del E_layer, E_flat, act_mat, core_mats
            if (l + 1) % 4 == 0 or l == 0:
                mx.clear_cache()
                ls = layer_shrink[-1]
                print(
                    f"  [L{l:02d}/39] {time.monotonic() - tl:.1f}s (tot {time.monotonic() - t0:.1f}s) | "
                    f"Core90 K4={ls['core90_K4_pct']:5.2f}% K16={ls['core90_K16_pct']:5.2f}% "
                    f"K37={ls['core90_K37_pct']:5.2f}% K138={ls['core90_K138_pct']:5.2f}% | "
                    f"ActAll_K138={ls['active_K138_pct']:5.2f}%",
                    flush=True,
                )

        del e, h_chunks, ids_chunks
        gc.collect()
        mx.clear_cache()

    # =========================================================================
    # Global Reproducibility (Split A vs Split B Jaccard) & Shrinkage Summary
    # =========================================================================
    repro = {}
    for pct in (1.0, 3.2, 5.0, 10.0, 20.0):
        k_ch = int(round(pct / 100.0 * TOTAL_CHANNELS))
        rand_j = (pct / 100.0) / (2.0 - pct / 100.0)
        repro[f"top_{pct:.1f}pct"] = dict(
            random_baseline=round(rand_j, 4),
            K4_Geo=round(jaccard_top_k(scores_3d["SplitA_Geo_K4"], scores_3d["SplitB_Geo_K4"], k_ch), 4),
            K4_Sum=round(jaccard_top_k(scores_3d["SplitA_Sum_K4"], scores_3d["SplitB_Sum_K4"], k_ch), 4),
            K8_Geo=round(jaccard_top_k(scores_3d["SplitA_Geo_K8"], scores_3d["SplitB_Geo_K8"], k_ch), 4),
            K8_Sum=round(jaccard_top_k(scores_3d["SplitA_Sum_K8"], scores_3d["SplitB_Sum_K8"], k_ch), 4),
            K69_Geo=round(jaccard_top_k(scores_3d["SplitA_Geo_69"], scores_3d["SplitB_Geo_69"], k_ch), 4),
            K69_Q10=round(jaccard_top_k(scores_3d["SplitA_Q10_69"], scores_3d["SplitB_Q10_69"], k_ch), 4),
            K69_Sum=round(jaccard_top_k(scores_3d["SplitA_Sum_69"], scores_3d["SplitB_Sum_69"], k_ch), 4),
        )

    potency = {
        m: {
            f"{int(f * 1000) / 10.0:.1f}pct": round(val / max(split_b_energy_tot, 1e-24) * 100.0, 2)
            for f, val in d.items()
        }
        for m, d in potency_acc.items()
    }

    shrink_table = {}
    for op, d in shrink_counts.items():
        shrink_table[op] = {
            f"K={k}": params_for_channels(cnt) for k, cnt in d.items()
        }

    # Save compact score maps & natural hard masks
    np.savez_compressed(OUT_DIR / "intersection_scores_f32.npz", **scores_3d)
    np.savez_compressed(OUT_DIR / "intersection_hard_masks.npz", **hard_masks)

    report = dict(
        wall_s=round(time.monotonic() - t0, 1),
        corpus=corpus_meta,
        shrinkage_curve=shrink_table,
        split_reproducibility_jaccard=repro,
        heldout_energy_potency_pct=potency,
        layer_shrinkage=layer_shrink,
    )
    (OUT_DIR / "intersection_report.json").write_text(json.dumps(report, indent=2))

    # Plain-English console summary
    print("\n================ TRACE-INTERSECTION SHRINKAGE CURVE ================", flush=True)
    print(f"Wall time: {report['wall_s']}s | {N} coherent complete-to-EOS traces ({corpus_meta['total_tokens']:,} toks)", flush=True)
    header = f"{'K':>4s} | {'UnionAny':>8s} | {'ActAll':>8s} | {'Act>=90%':>8s} | {'Core95∩':>8s} | {'Core90∩':>8s} | {'Core80∩':>8s} | {'C90>=90%':>8s} | {'C90>=75%':>8s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for k in K_LADDER:
        kk = f"K={k}"
        print(
            f"{k:4d} | "
            f"{shrink_table['Union_ActiveAny'][kk]['keep_pct']:7.2f}% | "
            f"{shrink_table['ActiveAll'][kk]['keep_pct']:7.2f}% | "
            f"{shrink_table['Active90pct'][kk]['keep_pct']:7.2f}% | "
            f"{shrink_table['HardCore95_All'][kk]['keep_pct']:7.2f}% | "
            f"{shrink_table['HardCore90_All'][kk]['keep_pct']:7.2f}% | "
            f"{shrink_table['HardCore80_All'][kk]['keep_pct']:7.2f}% | "
            f"{shrink_table['HardCore90_90pct'][kk]['keep_pct']:7.2f}% | "
            f"{shrink_table['HardCore90_75pct'][kk]['keep_pct']:7.2f}%",
            flush=True,
        )
    print("\nSPLIT-A vs SPLIT-B JACCARD OVERLAP (Higher = Same Universal Core!):", flush=True)
    for pct_k, vals in repro.items():
        print(f"  {pct_k:10s}: {vals}", flush=True)
    print("\nHELD-OUT ENERGY POTENCY (% of Split-B Energy Captured by Split-A Top-f%):", flush=True)
    for m, vals in potency.items():
        print(f"  {m:8s}: {vals}", flush=True)
    print("====================================================================\n", flush=True)
    return report


# =============================================================================
# 4. Zero-Fold Pure-Deletion Causal Verification
# =============================================================================

def _measure_layer_norm_survival(e, drop_all: np.ndarray, n_seq: int = 8) -> Dict[str, Any]:
    """Quick 1-pass diagnostic: how much MoE residual norm survives pure deletion (no folding)."""
    # Measured indirectly via dead expert count & kept channel distribution
    ch_per_exp = (~drop_all).sum(axis=2)  # (40, 256)
    dead_exp = int((ch_per_exp == 0).sum())
    full_exp = int((ch_per_exp == N_CHANNELS).sum())
    live_widths = ch_per_exp[ch_per_exp > 0]
    med_w = float(np.median(live_widths)) if live_widths.size > 0 else 0.0
    return dict(
        dead_experts=dead_exp,
        dead_experts_pct=round(dead_exp / (N_LAYERS * N_EXPERTS) * 100.0, 2),
        full_experts=full_exp,
        median_live_width=round(med_w, 1),
    )


def eval_one_mask(
    tag: str,
    mask_path: Path,
    tile: int = 8,
    ple_mode: str = "on",
    dead_expert_mask: bool = False,
    run_smoke: bool = False,
    run_harness: bool = False,
) -> Dict[str, Any]:
    """Subprocess-isolated ZERO-FOLD pure-deletion eval."""
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, fast_resident, probe_fast
    from nt_pack import pack_aligned
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from nt_tool_audit import _eval_probes_on_engine, _install_sple128_on_net, build_micro_probes
    from rung_delete import delete as delete_writes
    from tree_run import worker

    t0 = time.monotonic()
    drop_all = np.load(mask_path)["drop"].astype(bool)
    keep_ch = int((~drop_all).sum())
    kl = (~drop_all).mean(axis=(1, 2)) * 100.0
    bands_pct = [round(float(kl[i : i + 8].mean()), 2) for i in range(0, 40, 8)]
    exp_stats = _measure_layer_norm_survival(None, drop_all)
    probes = build_micro_probes()

    smoke_summary = None
    harness_summary = None
    with worker():
        ref = ensure_ref_probs()
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(512 << 20)
        if ple_mode == "sple128":
            _install_sple128_on_net(net)
            e._ple_off = True
        else:
            e._ple_off = False

        for li in range(N_LAYERS):
            blk = net.layers[li]
            orig_mlp = blk.mlp
            dl = drop_all[li]
            writes_init, _, _ = delete_writes(orig_mlp.switch_mlp, dl)
            sw_del = pack_aligned(orig_mlp.switch_mlp, dl, writes_init, bias=None, bits=6, tile=tile)
            d_mask = None
            if dead_expert_mask:
                # Zero-fold router mask: only mask out experts with 0 surviving channels
                dead_l = dl.all(axis=1)  # (256,) bool
                if dead_l.any() and (~dead_l).sum() >= 8:
                    d_mask = mx.array(np.where(dead_l, -1e9, 0.0).astype(np.float32))
            blk["mlp"] = PhiloA2MLPBlock(orig_mlp, sw_del, None, None, None, None, None, None, dead_expert_mask=d_mask)
            del orig_mlp
        gc.collect()
        mx.clear_cache()

        pr = probe_fast(e, ref)
        res = _eval_probes_on_engine(e, probes, do_rollouts=True, prefill_step_size=1024)

        if run_smoke:
            from nt_instant_fold_m5 import run_small_smoke_test
            smk = run_small_smoke_test(e, max_new_tokens=2048)
            smoke_summary = dict(
                wall_s=smk["wall_s"],
                n_clean_eos=smk["n_clean_eos"],
                n_garbled=smk["n_garbled"],
                n_passed=smk["n_passed"],
                n_triv_leak=smk["n_triv_leak"],
                gate_pass=smk["gate_pass"],
                rows=[
                    dict(
                        id=r["id"],
                        kind=r["kind"],
                        stop=r["stop"],
                        n_tokens=r["n_tokens"],
                        closed_think=r["closed_think"],
                        rep4=r["rep4"],
                        passed=r.get("passed"),
                        trivia_leaked=r.get("trivia_leaked"),
                        think_preview=r["think_preview"],
                        answer_preview=r["answer_preview"],
                    )
                    for r in smk["rows"]
                ],
            )
            (OUT_DIR / f"smoke_{tag}.json").write_text(json.dumps(smk, indent=2))

        if run_harness:
            from nt_help_menu_harness import build_demo_tasks, run_help_session
            tasks = build_demo_tasks()
            rows = []
            for task in tasks:
                with tempfile.TemporaryDirectory(prefix=f"ws_{task['id']}_") as td:
                    ws = Path(td)
                    for rel, body in task["files"].items():
                        fp = ws / rel
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_text(body, encoding="utf-8")
                    sess = run_help_session(
                        e, task["prompt"], ws,
                        help_only=False, max_turns=8, temperature=0.0, verbose=False,
                    )
                    passed, detail = task["verify"](ws, sess["final_reply"])
                    rows.append(dict(id=task["id"], passed=bool(passed), verify_detail=detail, **sess))
            (OUT_DIR / f"harness_{tag}.json").write_text(json.dumps(rows, indent=2))
            n_pass = sum(1 for r in rows if r["passed"])
            calls = sum(r.get("n_exec_calls", 0) + r.get("n_help_calls", 0) for r in rows)
            harness_summary = dict(
                passed=f"{n_pass}/{len(rows)}",
                total_calls=int(calls),
                tasks={
                    r["id"]: dict(
                        passed=r["passed"],
                        calls=r.get("n_exec_calls", 0) + r.get("n_help_calls", 0),
                        ok_calls=r.get("n_ok_calls", 0),
                        detail=r.get("verify_detail", "")[:140],
                    )
                    for r in rows
                },
            )
            print(f"    [Harness {tag}] passed={harness_summary['passed']} total_calls={calls}", flush=True)

        del e
        gc.collect()
        mx.clear_cache()

    wall_s = round(time.monotonic() - t0, 1)
    sm = res["summary"]
    out = dict(
        tag=tag,
        ple_mode=ple_mode,
        dead_expert_mask=bool(dead_expert_mask),
        mask=str(mask_path),
        **params_for_channels(keep_ch),
        bands_8L_pct=bands_pct,
        expert_stats=exp_stats,
        probe_fast=pr,
        tool_probes=sm,
        smoke=smoke_summary,
        harness=harness_summary,
        wall_s=wall_s,
    )
    (OUT_DIR / f"eval_{tag}.json").write_text(json.dumps(out, indent=2))
    print(
        f"  [{tag:30s}] {out['keep_pct']:5.2f}% ({out['moe_B']:5.2f}B MoE, deadE={exp_stats['dead_experts_pct']:4.1f}%) | "
        f"KL={pr['kl']:.4f} hits={pr['hits']:3d}/{pr['total']} | "
        f"ToolGood={sm['overall_p_good']:.3f} (bad={sm['overall_p_bad']:.3f}) "
        f"S1={sm['S1_Schema']['mean_p_good']:.2f} S2={sm['S2_CopyOutput']['mean_p_good']:.2f} "
        f"S3={sm['S3_ErrorPivot']['mean_p_good']:.2f} S4={sm['S4_Syntax']['mean_p_good']:.2f} "
        f"S5={sm['S5_State']['mean_p_good']:.2f} Roll={sm.get('rollout_pass')} ({wall_s}s)",
        flush=True,
    )
    return out


def _run_eval_subproc(
    tag: str,
    drop_3d: np.ndarray,
    *,
    tile: int = 8,
    ple_mode: str = "on",
    dead_expert_mask: bool = False,
    run_smoke: bool = False,
    run_harness: bool = False,
) -> Dict[str, Any]:
    mp = OUT_DIR / f"mask_{tag}.npz"
    np.savez_compressed(mp, drop=drop_3d.astype(bool))
    cmd = [
        str(PY_BIN), "-Bu", str(Path(__file__).resolve()),
        "--eval-one", tag, str(mp), str(tile),
        "--ple-mode", ple_mode,
    ]
    if dead_expert_mask:
        cmd.append("--dead-mask")
    if run_smoke:
        cmd.append("--smoke")
    if run_harness:
        cmd.append("--harness")
    subprocess.run(cmd, check=True, cwd=str(THIS_DIR))
    return json.loads((OUT_DIR / f"eval_{tag}.json").read_text())


def prep_verify_masks(tile: int = 8) -> List[Dict[str, Any]]:
    """Build & save all Track A + Track B masks to disk, writing a lightweight job manifest (<50KB)."""
    sc_path = OUT_DIR / "intersection_scores_f32.npz"
    hm_path = OUT_DIR / "intersection_hard_masks.npz"
    rep_path = OUT_DIR / "intersection_report.json"
    assert sc_path.exists() and hm_path.exists() and rep_path.exists(), "Run --measure first!"

    scores = dict(np.load(sc_path))
    hmasks = dict(np.load(hm_path))
    rng = np.random.default_rng(2026)
    rand_score = rng.uniform(0.0, 1.0, size=(N_LAYERS, N_EXPERTS, N_CHANNELS)).astype(np.float32)

    jobs: List[Dict[str, Any]] = []

    def _stage_mask(tag: str, drop_3d: np.ndarray, *, dead_mask: bool = False, section: str = "A") -> Path:
        mp = OUT_DIR / f"mask_{tag}.npz"
        np.savez_compressed(mp, drop=drop_3d.astype(bool))
        jobs.append(dict(tag=tag, mask=str(mp), dead_mask=bool(dead_mask), section=section))
        return mp

    # Track A1: Natural 14.39% Asymptote (ActiveAll_K138)
    drop_act138 = align_bool_mask_to_tiles(hmasks["ActiveAll_K138"], scores["Inter_Geo_K138"], tile=tile)
    n_act138 = int((~drop_act138).sum())
    mp_act138 = _stage_mask("Nat_ActiveAll_K138", drop_act138, dead_mask=False, section="A")
    jobs.append(dict(tag="Nat_ActiveAll_K138_dmask", mask=str(mp_act138), dead_mask=True, section="A"))
    _stage_mask("Nat_Geo_K138_14p4", select_global_tiles(scores["Inter_Geo_K138"], n_act138, tile=tile), section="A")
    _stage_mask("Nat_Q10_K138_14p4", select_global_tiles(scores["Inter_Q10_K138"], n_act138, tile=tile), section="A")
    _stage_mask("Nat_Union_K138_14p4", select_global_tiles(scores["Union_Sum_K138"], n_act138, tile=tile), section="A")
    _stage_mask("Nat_Rand_14p4", select_per_layer_matched_tiles(rand_score, drop_act138, tile=tile), section="A")

    # Track A2: Natural 0.99% HardCore90_K4 (~2.3B standalone!)
    drop_c90k4 = align_bool_mask_to_tiles(hmasks["HardCore90_K4"], scores["Inter_Geo_K4"], tile=tile)
    n_c90k4 = int((~drop_c90k4).sum())
    _stage_mask("Nat_HardCore90_K4_0p99", drop_c90k4, section="A")
    _stage_mask("Nat_Union_K4_0p99", select_global_tiles(scores["Union_Sum_K4"], n_c90k4, tile=tile), section="A")

    # Track B: Pre-Registered K-Scaling & Diversity Shootout at Exact <3B (3.2%)
    n_3p2 = int((round(0.032 * TOTAL_CHANNELS) // tile) * tile)
    b_arms = [
        ("S3p2_Geo_Math4", scores["Inter_Geo_Math4"]),
        ("S3p2_Geo_K4", scores["Inter_Geo_K4"]),
        ("S3p2_Geo_K16", scores["Inter_Geo_K16"]),
        ("S3p2_Geo_K37_AllSP", scores["Inter_Geo_K37"]),
        ("S3p2_Geo_K138_All", scores["Inter_Geo_K138"]),
        ("S3p2_Q10_K138", scores["Inter_Q10_K138"]),
        ("S3p2_CoreFreq90_K138", scores["CoreFreq90_K138"]),
        ("S3p2_Min_K4", scores["Inter_Min_K4"]),
        ("S3p2_Union_K37_AllSP", scores["Union_Sum_K37"]),
        ("S3p2_Union_K138_All", scores["Union_Sum_K138"]),
    ]
    for arm_tag, sc_arr in b_arms:
        _stage_mask(arm_tag, select_global_tiles(sc_arr, n_3p2, tile=tile), section="B")

    manifest = dict(tile=tile, n_act138=n_act138, n_c90k4=n_c90k4, n_3p2=n_3p2, jobs=jobs)
    (OUT_DIR / "verify_jobs.json").write_text(json.dumps(manifest, indent=2))
    print(f"[PREP MASKS COMPLETE] Staged {len(jobs)} masks -> {OUT_DIR / 'verify_jobs.json'}", flush=True)
    return jobs


def run_verify(tile: int = 8) -> Dict[str, Any]:
    """Run the zero-fold pure-deletion Intersection vs. Union shootout from lightweight parent (<40MB RSS)."""
    man_path = OUT_DIR / "verify_jobs.json"
    if not man_path.exists():
        # Run mask prep in an isolated subprocess so this orchestrator stays <40MB RSS!
        subprocess.run(
            [str(PY_BIN), "-Bu", str(Path(__file__).resolve()), "--prep-masks"],
            check=True,
            cwd=str(THIS_DIR),
        )
    manifest = json.loads(man_path.read_text())
    jobs = manifest["jobs"]
    n_3p2 = manifest["n_3p2"]

    results: Dict[str, Any] = {}
    cur_sec = None
    for j in jobs:
        tag, mp, dmask, sec = j["tag"], j["mask"], j["dead_mask"], j["section"]
        if sec != cur_sec:
            cur_sec = sec
            if sec == "A":
                print("\n=== [TRACK A] NATURAL EXACT INTERSECTION FIXED POINTS (ZERO FOLD, PLE=ON) ===", flush=True)
            else:
                print(f"\n=== [TRACK B: 3.2% (<3B)] PRE-REGISTERED K-SCALING & INTERSECTION vs UNION ({n_3p2:,} ch, ZERO FOLD, PLE=ON) ===", flush=True)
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
    """Track C: Live 5-problem Reasoning+Trivia Smoke, D1-D5 Harness, & sPLE128 on Winners vs Matched Union."""
    vs_path = OUT_DIR / "verify_summary.json"
    assert vs_path.exists(), "Run --verify first!"
    prev = json.loads(vs_path.read_text())
    live_res: Dict[str, Any] = {}

    def _run_from_path(tag: str, mp: str, *, ple_mode: str = "on", dmask: bool = False, smoke: bool = False, harness: bool = False) -> Dict[str, Any]:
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

    print("\n=== [TRACK C] LIVE SMOKE + HARNESS + SPLE128 ON BEST INTERSECTION vs MATCHED UNION ===", flush=True)
    # 1. Best 14.39% natural intersection vs matched Union
    inter_14 = [k for k in ("Nat_ActiveAll_K138", "Nat_ActiveAll_K138_dmask", "Nat_Geo_K138_14p4", "Nat_Q10_K138_14p4") if k in prev]
    best_14 = max(inter_14, key=lambda k: (prev[k]["tool_probes"]["overall_p_good"], -prev[k]["probe_fast"]["kl"]))
    mp_b14 = prev[best_14]["mask"]
    mp_u14 = prev["Nat_Union_K138_14p4"]["mask"]
    use_dm14 = bool(prev[best_14]["dead_expert_mask"])

    print(f"  [14.4% Natural] Winner={best_14} (dmask={use_dm14}) vs Nat_Union_K138_14p4", flush=True)
    live_res[f"Live_{best_14}"] = _run_from_path(
        f"Live_{best_14}", mp_b14, ple_mode="on", dmask=use_dm14, smoke=True, harness=True
    )
    live_res["Live_Nat_Union_K138_14p4"] = _run_from_path(
        "Live_Nat_Union_K138_14p4", mp_u14, ple_mode="on", dmask=False, smoke=True, harness=True
    )
    live_res[f"Live_{best_14}_sPLE128"] = _run_from_path(
        f"Live_{best_14}_sPLE128", mp_b14, ple_mode="sple128", dmask=use_dm14, smoke=True, harness=False
    )

    # 2. Best 3.2% (<3B) intersection vs matched Union
    inter_3 = [k for k in prev if k.startswith("S3p2_") and ("Union_" not in k) and ("Math4" not in k)]
    best_3 = max(inter_3, key=lambda k: (prev[k]["tool_probes"]["overall_p_good"], -prev[k]["probe_fast"]["kl"]))
    mp_b3 = prev[best_3]["mask"]
    mp_u3 = prev["S3p2_Union_K138_All"]["mask"]

    print(f"  [3.2% <3B] Winner={best_3} vs S3p2_Union_K138_All", flush=True)
    live_res[f"Live_{best_3}"] = _run_from_path(f"Live_{best_3}", mp_b3, ple_mode="on", dmask=False, smoke=True)
    live_res[f"Live_{best_3}_dmask"] = _run_from_path(f"Live_{best_3}_dmask", mp_b3, ple_mode="on", dmask=True, smoke=True)
    live_res["Live_S3p2_Union_K138_All"] = _run_from_path("Live_S3p2_Union_K138_All", mp_u3, ple_mode="on", dmask=False, smoke=True)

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
        tag, mp, tile = args.eval_one
        eval_one_mask(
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
