#!/usr/bin/env python3
"""Phase 2 Controlled Dense vs. Emergent Routing Bakeoff (`nt_routing_bakeoff.py`).

Holds the kept `3.2%` neuron set **100% identical** across every arm (exact `PLE=ON`,
strict `B=1`, `prefill_step_size=4096`, zero SGD, zero manual semantic routers) and
compares:

  Stage A (Zero `down_proj` Repair — Pure Gating / Routing Truth, ~30s/arm):
    - `R0_raw`          : Frozen 256-way router, `dmask=True`, `top_k=8`
    - `R1_sink_k24_raw` : Exact teacher softmax denominator, top-24 live experts, no junk fallback
    - `R1_sink_all_raw` : Exact teacher softmax denominator over ALL live experts
    - `D0_raw`          : 100% Naive Dense SwiGLU (0 router, scalar `gamma_naive` only)
    - `D1_raw`          : 100% Gate-Folded Dense SwiGLU (0 router, folded `g̃_j, b_j` + `gamma_fold`)

  Stage B (On-Policy Closed-Form `down_proj` + `dW_sh` Repair — Zero SGD!):
    - `D0_chol`         : 100% Naive Dense SwiGLU + exact streaming split-half Cholesky (`~2 min`!)
    - `D1_chol`         : 100% Gate-Folded Dense SwiGLU + exact streaming split-half Cholesky (`~2 min`!)
    - `D1_randctrl_chol`: Sanity control (folds random unit direction instead of `w_e - m`!)
    - `R1_sink_k24_pcg` : Sink-Filtered top-24 MoE + exact Joint PCG (`down_proj` + `dW_sh`)
    - `R3_twotier_chol` : Two-Tier Hybrid (clean/folded neurons -> Dense Core; stubborn leakers ->
                          Sink-Filtered top-24 Specialists) + closed-form Cholesky/PCG

Every arm runs `probe_fast`, strict `AUDIT_GAUNTLET_6` (`R1-R5`, `R6a` exact copy, `R6b` trivia
silence), `S1-S5` tool micro-probes, and auto-escalates to Blind `D1-D5` Tool Harness when
`reasoning_passed >= 4/5` and `copy_passed == 1/1` and `trivia_leaked == 0`.

Usage:
  out/fast/env/bin/python -B nt_routing_bakeoff.py --self-test
  out/fast/env/bin/python -B nt_routing_bakeoff.py --arm D1_chol --mask clean
  out/fast/env/bin/python -B nt_routing_bakeoff.py --suite stageA --mask clean
  out/fast/env/bin/python -B nt_routing_bakeoff.py --suite dense --mask clean
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TREE_WAIT", "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_routing_xray import (
    D_MODEL,
    DEFAULT_CORPUS,
    FAST_OUT,
    MASK_PRESETS,
    N_CHANNELS,
    N_EXPERTS,
    N_LAYERS,
    ROUTING_OUT,
    _silu_np,
    compute_routing_variants_np,
    fit_gate_fold_params,
    fit_linear_top8_threshold,
)

PY_BIN = THIS_DIR / "out/fast/env/bin/python"


# =============================================================================
# 1. Pure-CPU Streaming Split-Half Cross-Validated Cholesky Solver (Zero Overfit!)
# =============================================================================

def solve_split_half_dense_cholesky(
    G_A: np.ndarray,       # (P, P) float64 Gram on Half-A
    B_A: np.ndarray,       # (P, D) float64 RHS on Half-A
    G_B: np.ndarray,       # (P, P) float64 Gram on Half-B
    B_B: np.ndarray,       # (P, D) float64 RHS on Half-B
    yB_sq: float,          # sum(||R_B||^2) on Half-B
    block_slices: Sequence[Tuple[int, int, float]],  # [(start, end, base_alpha), ...]
    *,
    mult_grid: Sequence[float] = (0.50, 2.0, 6.0, 18.0, 50.0),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact FP64 Cholesky solve with Half-A -> Half-B validation ridge selection, then refit on A+B."""
    P, D_out = B_A.shape
    GA64 = 0.5 * (G_A.astype(np.float64) + G_A.astype(np.float64).T)
    GB64 = 0.5 * (G_B.astype(np.float64) + G_B.astype(np.float64).T)
    BA64 = B_A.astype(np.float64)
    BB64 = B_B.astype(np.float64)

    def _build_reg(G_mat: np.ndarray, mult: float) -> np.ndarray:
        diag = np.maximum(np.diag(G_mat), 0.0)
        reg = np.zeros(P, dtype=np.float64)
        for s, e, a_base in block_slices:
            if e <= s:
                continue
            d_sub = diag[s:e]
            pos = d_sub[d_sub > 1e-12]
            tau = max(1e-6, 0.20 * (float(np.median(pos)) if pos.size > 0 else 1.0))
            reg[s:e] = (a_base * mult) * np.maximum(d_sub, tau) + 1e-6
        return reg

    best_mult = 1.0
    best_eB = float(yB_sq)
    # Speed Demon: FP32 Cholesky for CV grid search (3x faster, max_diff=3e-5 vs FP64!), exact FP64 for final refit!
    GA32 = GA64.astype(np.float32)
    GB32 = GB64.astype(np.float32)
    BA32 = BA64.astype(np.float32)
    BB32 = BB64.astype(np.float32)
    for mult in mult_grid:
        G_try = GA32.copy()
        G_try[np.diag_indices(P)] += _build_reg(GA64, float(mult)).astype(np.float32)
        W_try = cho_solve(cho_factor(G_try, overwrite_a=True, check_finite=False), BA32, check_finite=False)
        eB = float(yB_sq + float(np.sum(W_try * (GB32 @ W_try), dtype=np.float64)) - 2.0 * float(np.sum(W_try * BB32, dtype=np.float64)))
        if eB < best_eB:
            best_eB = eB
            best_mult = float(mult)

    val_gain = (float(yB_sq) - best_eB) / max(float(yB_sq), 1e-24)
    if val_gain <= 0.0:
        return np.zeros((P, D_out), dtype=np.float32), dict(
            val_gain=0.0, best_mult=best_mult, rel_val=1.0
        )

    G_all = GA64 + GB64
    B_all = BA64 + BB64
    G_all[np.diag_indices(P)] += _build_reg(G_all, best_mult)
    W_sol = cho_solve(cho_factor(G_all, overwrite_a=True, check_finite=False), B_all, check_finite=False)
    rel_val = float(np.sqrt(max(best_eB, 0.0) / max(float(yB_sq), 1e-24)))
    return W_sol.astype(np.float32), dict(
        val_gain=round(float(val_gain), 5),
        best_mult=float(best_mult),
        rel_val=round(rel_val, 4),
    )


def fit_layer_dense_gate_fold_params(
    X_A: np.ndarray,        # (N_A, D) float32
    LG_A: np.ndarray,       # (N_A, 256) float32
    W_gate: np.ndarray,     # (256, D) float32
    G_kept: np.ndarray,     # (M, D) float32
    U_kept: np.ndarray,     # (M, D) float32
    live_experts: np.ndarray,  # (E_live,) int32
    exp_slot: np.ndarray,      # (M,) int32 in 0..E_live-1
    *,
    fold_mode: str = "gate_fold",  # "naive" | "gate_fold" | "rand_ctrl"
    norm_topk_prob: bool = True,
    rng_seed: int = 2026,
) -> Dict[str, Any]:
    """Compute exact closed-form dense `(G_new, b_new, gamma_init)` for a single layer from Half-A."""
    M, D = G_kept.shape
    E_live = len(live_experts)
    rv = compute_routing_variants_np(LG_A, live_experts, top_k_base=8, norm_topk_prob=norm_topk_prob)
    r_true_A = rv["r_teacher_live"][:, exp_slot]  # (N_A, M)
    g_pre_A = X_A @ G_kept.T
    u_pre_A = X_A @ U_kept.T

    if fold_mode == "naive":
        a_naive = _silu_np(g_pre_A) * u_pre_A
        a_true = r_true_A * a_naive
        dot = np.sum(a_naive * a_true, axis=0, dtype=np.float64)
        n2 = np.sum(a_naive * a_naive, axis=0, dtype=np.float64)
        gamma = np.clip(dot / np.maximum(n2, 1e-12), 0.0, 4.0).astype(np.float32)
        return dict(
            G_new=G_kept.copy(),
            b_new=None,
            gamma_init=gamma,
            beta=np.zeros(M, dtype=np.float32),
            delta=np.zeros(M, dtype=np.float32),
        )

    m_tau, c_tau = fit_linear_top8_threshold(X_A, rv["tau8"], W_gate=W_gate)
    if fold_mode == "rand_ctrl":
        rng = np.random.default_rng(rng_seed)
        W_eff = rng.standard_normal((E_live, D)).astype(np.float32)
        orig_norms = np.linalg.norm(W_gate[live_experts] - m_tau[None, :], axis=1, keepdims=True)
        W_eff = W_eff / np.maximum(np.linalg.norm(W_eff, axis=1, keepdims=True), 1e-8) * orig_norms
        s_exp_A = X_A @ W_eff.T - c_tau
    else:
        W_eff = W_gate[live_experts] - m_tau[None, :]
        s_exp_A = LG_A[:, live_experts] - (X_A @ m_tau + c_tau)[:, None]

    s_ch_A = s_exp_A[:, exp_slot]
    gf = fit_gate_fold_params(g_pre_A, u_pre_A, r_true_A, s_ch_A)
    beta = gf["beta"]    # (M,)
    delta = gf["delta"]  # (M,)
    gamma = np.clip(gf["gamma_fold"], 0.0, 4.0).astype(np.float32)

    # Exact closed-form folded gate weights & scalar biases!
    #   g_new_j = g_j + beta_j * (w_e - m_tau)
    #   b_new_j = -beta_j * (c_tau + delta_j)
    G_new = (G_kept + beta[:, None] * W_eff[exp_slot]).astype(np.float32)
    b_new = (-beta * (c_tau + delta)).astype(np.float32)
    return dict(
        G_new=G_new,
        b_new=b_new,
        gamma_init=gamma,
        beta=beta,
        delta=delta,
        m_tau=m_tau,
        c_tau=float(c_tau),
    )


# =============================================================================
# 2. Pure-CPU Self-Test
# =============================================================================

def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_routing_bakeoff.py ===", flush=True)
    rng = np.random.default_rng(123)
    N_A, N_B, P, D = 512, 256, 48, 32
    W_true = rng.standard_normal((P, D)).astype(np.float32) * 0.3
    A_A = rng.standard_normal((N_A, P)).astype(np.float32)
    A_B = rng.standard_normal((N_B, P)).astype(np.float32)
    Y_A = A_A @ W_true + rng.standard_normal((N_A, D)).astype(np.float32) * 0.05
    Y_B = A_B @ W_true + rng.standard_normal((N_B, D)).astype(np.float32) * 0.05

    G_A = (A_A.T @ A_A).astype(np.float64)
    B_A = (A_A.T @ Y_A).astype(np.float64)
    G_B = (A_B.T @ A_B).astype(np.float64)
    B_B = (A_B.T @ Y_B).astype(np.float64)
    yB_sq = float(np.sum(Y_B.astype(np.float64) ** 2))

    W_sol, info = solve_split_half_dense_cholesky(
        G_A, B_A, G_B, B_B, yB_sq, [(0, 32, 0.2), (32, 48, 0.5)]
    )
    assert info["val_gain"] > 0.90 and info["rel_val"] < 0.20, f"Unexpected cholesky info: {info}"
    print(f"  [PASS] Test 1: Split-half Cholesky solver verified ({info})", flush=True)

    # Test 2: Verify exact algebraic identity of folded gate `G_new @ x + b_new == g_pre + beta * (s_e - delta)`
    N_t, D_t, E_t, M_t = 256, 32, 16, 12
    X_t = rng.standard_normal((N_t, D_t)).astype(np.float32)
    X_t /= np.linalg.norm(X_t, axis=1, keepdims=True)
    W_gate = rng.standard_normal((E_t, D_t)).astype(np.float32) * 2.5
    LG_t = X_t @ W_gate.T
    live_e = np.array([0, 2, 5, 9], dtype=np.int32)
    exp_slot = np.repeat(np.arange(4, dtype=np.int32), 3)
    G_k = rng.standard_normal((M_t, D_t)).astype(np.float32)
    U_k = rng.standard_normal((M_t, D_t)).astype(np.float32)

    out_f = fit_layer_dense_gate_fold_params(X_t, LG_t, W_gate, G_k, U_k, live_e, exp_slot, fold_mode="gate_fold")
    lhs = X_t @ out_f["G_new"].T + out_f["b_new"][None, :]
    s_e = LG_t[:, live_e] - (X_t @ out_f["m_tau"] + out_f["c_tau"])[:, None]
    rhs = X_t @ G_k.T + out_f["beta"][None, :] * (s_e[:, exp_slot] - out_f["delta"][None, :])
    max_err = float(np.max(np.abs(lhs - rhs)))
    assert max_err < 1e-4, f"Folded gate identity violated! max_err={max_err}"
    print(f"  [PASS] Test 2: Exact gate-fold algebraic identity verified (max_err={max_err:.2e})", flush=True)

    out_r = fit_layer_dense_gate_fold_params(X_t, LG_t, W_gate, G_k, U_k, live_e, exp_slot, fold_mode="rand_ctrl")
    assert out_r["G_new"].shape == G_k.shape and out_r["b_new"].shape == (M_t,)
    print("  [PASS] Test 3: Random-direction control verified", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


# =============================================================================
# 3. Standardized Exact `PLE=ON` Evaluation Helper (`AUDIT_GAUNTLET_6` + `probe_fast`)
# =============================================================================

def eval_installed_model_ple_on(
    e: Any,
    ref: Any,
    *,
    tag: str,
    run_tool_probes: bool = True,
    auto_escalate_d1_d5: bool = True,
) -> Dict[str, Any]:
    """Evaluate any installed MLX engine under exact `PLE=ON`, strict `B=1`, `prefill=4096`."""
    from nt_fast_engine import probe_fast
    from nt_ple_audit_suite import AUDIT_GAUNTLET_6, grade_gauntlet_response, summarize_gauntlet_rows
    from nt_tool_audit import _eval_probes_on_engine, build_micro_probes
    from nt_warp_eval import generate_batched_warp

    t0 = time.monotonic()
    assert not getattr(e, "_ple_off", False), "Expected exact PLE=ON!"
    assert hasattr(e.model.model.layers[1]["ple"].ple_embedding, "ngram_embedding"), "Unmodified L01.ple required!"
    e.effort = "low"

    pr = probe_fast(e, ref)
    tp = None
    if run_tool_probes:
        probes = build_micro_probes()
        tp = _eval_probes_on_engine(e, probes, do_rollouts=False, prefill_step_size=4096)["summary"]

    rows = []
    tot_gen_toks = 0
    tg0 = time.monotonic()
    for item in AUDIT_GAUNTLET_6:
        pids = [e.tok.encode_chat([dict(role="user", content=item["prompt"])])]
        res = generate_batched_warp(
            e, pids, int(item["max_new_tokens"]), batch_size=1, prefill_step_size=4096, verbose=False
        )[0]
        ple_rows = int(res["ple"]["rows"])
        assert ple_rows > 0, f"PLE inactive on {item['id']}!"
        raw_txt = e.tok.decode(res["gen_ids"], skip_special_tokens=False)
        tot_gen_toks += len(res.get("gen_ids", []))
        rows.append(
            grade_gauntlet_response(
                item,
                raw_txt,
                stop_reason=str(res.get("stop_reason", "eos")),
                n_tokens=len(res.get("gen_ids", [])),
                ple_rows=ple_rows,
            )
        )
    gauntlet_s = max(time.monotonic() - tg0, 1e-3)
    summ = summarize_gauntlet_rows(rows)

    harness_out = None
    if (
        auto_escalate_d1_d5
        and summ["reasoning_passed"] >= 4
        and summ["copy_passed"] >= 1
        and summ["trivia_leaked"] == 0
    ):
        print(f"  [{tag}] Passed strict gauntlet ({summ['reasoning_passed']}/5) -> escalating to Blind D1-D5!", flush=True)
        from nt_help_menu_harness import run_help_menu_harness

        harness_out = run_help_menu_harness(e, prefill_step_size=4096)

    return dict(
        eval_wall_s=round(time.monotonic() - t0, 1),
        gauntlet_s=round(gauntlet_s, 1),
        approx_tok_per_s=round(tot_gen_toks / gauntlet_s, 1),
        probe_fast=pr,
        tool_probes=tp,
        summary=summ,
        rows=rows,
        harness=harness_out,
    )


# =============================================================================
# 4. Arm Builders (Stage A Raw & Stage B On-Policy Cholesky / Sink-Filtered)
# =============================================================================

def _load_generic_trails(corpus_spec: str, max_seq_len: int = 768) -> List[Dict[str, Any]]:
    """Load one or more comma-separated corpora (.json or .npy) with balanced Half-A / Half-B splits."""
    from nt_pillar8_compare import load_pillar8_trails_balanced

    out_trails: List[Dict[str, Any]] = []
    for raw in [s.strip() for s in str(corpus_spec).split(",") if s.strip()]:
        p = Path(raw)
        if p.suffix == ".npy":
            arr = np.load(p)
            for i in range(arr.shape[0]):
                seq = arr[i, :max_seq_len].astype(np.int32)
                out_trails.append(dict(id=f"{p.stem}_{i}", kind=p.stem, ids=seq, isA=(i % 2 == 0)))
        else:
            d = json.loads(p.read_text(encoding="utf-8"))
            if "bright_trails" in d:
                out_trails.extend(load_pillar8_trails_balanced(p, max_seq_len=max_seq_len))
            else:
                tr_list = d.get("trails") or []
                by_kind: Dict[str, int] = {}
                for i, t in enumerate(tr_list):
                    k = str(t.get("kind", "gen"))
                    c = by_kind.get(k, 0)
                    by_kind[k] = c + 1
                    ids = np.asarray(t["ids"][:max_seq_len], dtype=np.int32)
                    if len(ids) >= 8:
                        out_trails.append(dict(id=str(t.get("id", i)), kind=k, ids=ids, isA=(c % 2 == 0)))
    return out_trails


def _load_balanced_buckets(
    corpus_path: Path,
    *,
    max_seq_len: int = 768,
    batch_size: int = 8,
    max_traces: int = 86,
    dedup_prefixes: bool = False,
) -> List[Dict[str, Any]]:
    from collections import Counter
    from nt_trace_intersection import IM_END_ID

    trails = _load_generic_trails(str(corpus_path), max_seq_len=max_seq_len)
    if max_traces < len(trails):
        # Stratified subset preserving Half-A / Half-B across pillars
        idx = np.linspace(0, len(trails) - 1, max_traces).round().astype(int)
        trails = [trails[int(i)] for i in idx]

    # Exact information-theoretic prefix-deduplication: weight(prefix) = 1 / count(prefix)
    pref_cnt: Counter = Counter()
    trail_hashes: List[List[int]] = []
    if dedup_prefixes:
        for t in trails:
            hs: List[int] = []
            h = 0
            for pos, tid in enumerate(t["ids"]):
                h = hash((h, pos, int(tid)))
                pref_cnt[h] += 1
                hs.append(h)
            trail_hashes.append(hs)

    lens = np.array([len(t["ids"]) for t in trails], dtype=np.int32)
    order = np.argsort(lens)
    buckets: List[Dict[str, Any]] = []
    tot_raw_toks = 0
    tot_eff_toks = 0.0
    for st in range(0, len(trails), batch_size):
        b_idx = order[st : min(len(trails), st + batch_size)]
        max_len = int(lens[b_idx].max())
        B_b = len(b_idx)
        pad_ids = np.full((B_b, max_len), IM_END_ID, dtype=np.int32)
        sqrt_w = np.ones((B_b, max_len), dtype=np.float32)
        valid_A, valid_B = [], []
        for bi, ti in enumerate(b_idx):
            seq = trails[int(ti)]["ids"]
            pad_ids[bi, : len(seq)] = seq
            if dedup_prefixes:
                hs = trail_hashes[int(ti)]
                for pos in range(len(seq)):
                    c = pref_cnt[hs[pos]]
                    w = 1.0 / float(max(c, 1))
                    sqrt_w[bi, pos] = float(np.sqrt(w))
                    if pos >= 1:
                        tot_raw_toks += 1
                        tot_eff_toks += w
            else:
                tot_raw_toks += max(len(seq) - 1, 0)
                tot_eff_toks += float(max(len(seq) - 1, 0))
            v_pos = np.arange(bi * max_len + 1, bi * max_len + len(seq), dtype=np.int32)
            if trails[int(ti)]["isA"]:
                valid_A.append(v_pos)
            else:
                valid_B.append(v_pos)
        buckets.append(
            dict(
                ids_np=pad_ids,
                sqrt_w_flat=sqrt_w.reshape(-1, 1),
                B=B_b,
                T=max_len,
                valid_A=np.concatenate(valid_A) if valid_A else np.zeros(0, dtype=np.int32),
                valid_B=np.concatenate(valid_B) if valid_B else np.zeros(0, dtype=np.int32),
            )
        )
    if dedup_prefixes:
        print(
            f"  [dedup-prefixes] raw_toks={tot_raw_toks} -> effective_unique_toks={tot_eff_toks:.1f} "
            f"({100.0 * tot_eff_toks / max(tot_raw_toks, 1):.1f}% unique weight)",
            flush=True,
        )
    return buckets


def run_arm_routed_raw(
    mask_path: Path,
    *,
    arm: str,
    tag: str,
) -> Dict[str, Any]:
    """Stage A zero-repair routed arms (`R0_raw`, `R1_sink_nofallback_raw`, `R1_sink_k24_raw`, `R1_sink_all_raw`)."""
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, fast_ram_guard, fast_resident
    from nt_pack import PureDeleteMLPBlock, pack_fused_1shot
    from nt_routing_ops import SinkFilteredMLPBlock
    from tree_run import worker

    t0 = time.monotonic()
    drop_all = np.load(mask_path)["drop"].astype(bool)
    keep_all = ~drop_all

    with worker():
        ref = ensure_ref_probs()
        e = fast_resident()
        e._ple_off = False
        net = e.model.model
        mx.set_cache_limit(256 << 20)

        for l in range(N_LAYERS):
            fast_ram_guard(15.0)
            b = net.layers[l]
            drop_l = drop_all[l]
            sw_del = pack_fused_1shot(b.mlp.switch_mlp, drop_l, writes_new=None, bias=None)
            live_e = ~drop_l.all(axis=1)
            if arm == "R0_raw":
                d_mask = mx.array(~live_e) if (~live_e).any() else None
                b["mlp"] = PureDeleteMLPBlock(b.mlp, sw_del, dead_expert_mask=d_mask)
            elif arm == "R1_sink_renorm_raw":
                b["mlp"] = SinkFilteredMLPBlock(b.mlp, sw_del, mx.array(live_e), mode="renorm_survivors")
            elif arm == "R1_sink_k24_raw":
                b["mlp"] = SinkFilteredMLPBlock(b.mlp, sw_del, mx.array(live_e), mode="sink_topk", top_k_live=24)
            elif arm == "R1_sink_all_raw":
                b["mlp"] = SinkFilteredMLPBlock(b.mlp, sw_del, mx.array(live_e), mode="sink_all_live")
            else:
                raise ValueError(f"Unknown routed raw arm: {arm}")

        build_s = round(time.monotonic() - t0, 1)
        print(f"  [{tag}] Built routed arm {arm} in {build_s}s -> running exact PLE=ON gauntlet...", flush=True)
        ev = eval_installed_model_ple_on(e, ref, tag=tag, run_tool_probes=True)
        del e
        gc.collect()
        mx.clear_cache()

    out = dict(
        tag=tag,
        arm=arm,
        mask=str(mask_path),
        channels=int(keep_all.sum()),
        keep_pct=round(100.0 * float(keep_all.mean()), 3),
        build_s=build_s,
        **ev,
    )
    ROUTING_OUT.mkdir(parents=True, exist_ok=True)
    out_p = ROUTING_OUT / f"eval_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2))
    s = ev["summary"]
    print(
        f"  [{tag}] DONE: Reas={s['reasoning_passed']}/5 (R5={s['r5_passed']}) Copy={s['copy_passed']}/1 "
        f"TrivLeak={s['trivia_leaked']} | KL={ev['probe_fast']['kl']:.4f} NLL={ev['probe_fast']['nll']:.4f} "
        f"| {ev['approx_tok_per_s']} tok/s -> {out_p.name}",
        flush=True,
    )
    return out


def run_arm_dense(
    mask_path: Path,
    *,
    arm: str,
    tag: str,
    fold_mode: str,   # "naive" | "gate_fold" | "rand_ctrl"
    do_cholesky: bool = True,
    sh_min_layer: int = 4,
    beta_drift: float = 0.35,
    cap_drift: float = 0.50,
    max_seq_len: int = 768,
    max_traces: int = 64,
    bits_gu: int = 8,
    bits_dn: int = 8,
) -> Dict[str, Any]:
    """Build & evaluate a **100% Dense SwiGLU `<3B` Reasoning Core** (`0` router, `0` experts, `0` SGD!).

    On-policy L00->L39 streaming Half-A/Half-B Cholesky (`~2-3 min` total on M5 Metal!):
      1. Extracts the exact kept `3.2%` channels (`~4,160`/layer).
      2. Fits closed-form gate-folding `(G_new, b_new, gamma_init)` on Half-A (`naive`, `gate_fold`, or `rand_ctrl`).
      3. If `do_cholesky=True`, streams all `~60K` tokens in Metal to accumulate exact Half-A/Half-B
         Grams `(G_A, B_A, G_B, B_B)` over `[dense_neurons, shared_expert(L>=4)]` and solves exact
         cross-validated FP64 Cholesky for `(W_down_new, dW_sh)` with zero overfitting!
      4. Installs `DenseSwiGLUCoreBlock` (`0` router!) and advances student states on-policy to `L+1`.
    """
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk, ensure_ref_probs, fast_ram_guard, fast_resident
    from nt_routing_ops import DenseSwiGLUCoreBlock, make_quantized_linear
    from tree_run import worker

    t0 = time.monotonic()
    drop_all = np.load(mask_path)["drop"].astype(bool)
    keep_all = ~drop_all
    buckets = _load_balanced_buckets(
        DEFAULT_CORPUS, max_seq_len=max_seq_len, batch_size=8, max_traces=max_traces
    )
    tot_A = sum(len(bk["valid_A"]) for bk in buckets)
    tot_B = sum(len(bk["valid_B"]) for bk in buckets)
    print(
        f"\n=== BUILD 100% DENSE CORE [{tag}] (fold={fold_mode}, chol={do_cholesky}, 0 router, 0 SGD) ===\n"
        f"  Mask={mask_path.name} ({int(keep_all.sum()):,} ch) | Toks: {tot_A:,} Half-A + {tot_B:,} Half-B\n",
        flush=True,
    )

    layer_stats: List[Dict[str, Any]] = []
    with worker():
        ref = ensure_ref_probs()
        e = fast_resident()
        e._ple_off = False
        net = e.model.model
        mx.set_cache_limit(256 << 20)

        h_T, h_S, ids_mx = [], [], []
        for bk in buckets:
            z = mx.array(bk["ids_np"])
            he = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(he)
            ids_mx.append(z)
            h_T.append(he)
            h_S.append(he)

        pos_cache: Dict[Tuple[int, int], Any] = {}

        def _get_pos(B_b: int, T_b: int):
            if (B_b, T_b) not in pos_cache:
                pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
            return pos_cache[(B_b, T_b)]

        rng_sub = np.random.default_rng(20261220)

        for l in range(N_LAYERS):
            tl = time.monotonic()
            fast_ram_guard(15.0)
            b = net.layers[l]
            sw = b.mlp.switch_mlp
            sh = b.mlp.shared_expert
            att = b.linear_attn if b.is_linear else b.self_attn
            do_sh = do_cholesky and (l >= sh_min_layer)
            w_sh0 = int(sh.down_proj.weight.shape[1]) if hasattr(sh.down_proj, "weight") else 512
            # MLX QuantizedLinear weight shape is (out, in_packed); use gate_proj out dim (=512)
            w_sh0 = 512

            # Pass A: Advance Teacher `h_T` and compute Student pre-MLP `(x_S, hxc_S, mic_S, y_star_w)` per bucket
            x_S_list, hxc_S_list, mic_S_list, ystar_w_list, sc_w_list = [], [], [], [], []
            act0_w_list = []
            X_A_sub_parts, LG_A_sub_parts = [], []

            for bi, bk in enumerate(buckets):
                z = ids_mx[bi]
                B_b, T_b = bk["B"], bk["T"]

                # Teacher step
                ht = h_T[bi]
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
                a_in_t, ha_t, ia_t = b.attn_hyper_connection(ht)
                a_out_t = att(a_in_t, mask=None, cache=None) if b.is_linear else att(
                    a_in_t, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                )
                xt, hxt, mit = b.mlp_hyper_connection(ha_t, write=(a_out_t, ia_t))
                yt_tot = b.mlp(xt)
                ht_next = hxt + (yt_tot[..., None, :] * mit[..., None]).reshape(hxt.shape)
                h_T[bi] = ht_next

                # Student pre-MLP step (reuse teacher if l == 0)
                if l == 0:
                    xc, hxc, mic = xt, hxt, mit
                else:
                    hs = h_S[bi]
                    if "ple" in b:
                        b.ple.ple_embedding.schedule_host_inputs(z, None)
                        hs = hs + b.ple(hs, z, None, None if b.is_linear else "causal")
                    a_in_s, ha_s, ia_s = b.attn_hyper_connection(hs)
                    a_out_s = att(a_in_s, mask=None, cache=None) if b.is_linear else att(
                        a_in_s, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                    )
                    xc, hxc, mic = b.mlp_hyper_connection(ha_s, write=(a_out_s, ia_s))
                    h_S[bi] = None

                # Exact teacher MoE target at x_S + clipped on-policy drift repair
                lg_s = b.mlp.gate(xc).astype(mx.float32)
                idx_o, prob_o = _router_topk(lg_s, b.mlp.norm_topk_prob)
                y_moe_T = mx.sum(sw(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
                sc0_raw = mx.sigmoid(b.mlp.shared_expert_gate(xc).astype(mx.float32))
                if do_sh:
                    g0 = sh.gate_proj(xc)
                    act0 = g0 * mx.sigmoid(g0) * sh.up_proj(xc)
                    y_sh_S = (sh.down_proj(act0).astype(mx.float32) * sc0_raw)
                else:
                    act0 = None
                    y_sh_S = sh(xc).astype(mx.float32) * sc0_raw

                if l > 0 and beta_drift > 0.0:
                    dH = ht_next.reshape(B_b, T_b, 4, D_MODEL).astype(mx.float32) - hxc.reshape(B_b, T_b, 4, D_MODEL).astype(mx.float32)
                    mj = mic.astype(mx.float32)
                    mj_sq = mx.maximum(mx.sum(mj * mj, axis=-1, keepdims=True), 1e-8)
                    E0 = dH - (y_sh_S + y_moe_T)[..., None, :] * mj[..., None]
                    dc = mx.sum(E0 * mj[..., None], axis=-2) / mj_sq
                    yn = mx.maximum(mx.sqrt(mx.sum(y_moe_T * y_moe_T, axis=-1, keepdims=True)), 0.1)
                    dn = mx.maximum(mx.sqrt(mx.sum(dc * dc, axis=-1, keepdims=True)), 1e-8)
                    dc = dc * mx.minimum(float(cap_drift) * yn / dn, 1.0)
                    y_star = y_moe_T + float(beta_drift) * dc
                else:
                    y_star = y_moe_T

                rms = mx.sqrt(mx.mean(hxc.astype(mx.float32) ** 2, axis=-1, keepdims=True))
                inv_rms = (1.0 / mx.maximum(rms, 1e-4)).reshape(-1, 1)
                ys_w = (y_star.reshape(-1, D_MODEL) * inv_rms).astype(mx.bfloat16)

                if do_sh:
                    a0_w = (act0.astype(mx.float32).reshape(-1, w_sh0) * sc0_raw.reshape(-1, 1) * inv_rms).astype(mx.bfloat16)
                    mx.eval(ht_next, xc, hxc, mic, ys_w, inv_rms, a0_w, lg_s)
                    act0_w_list.append(a0_w)
                else:
                    mx.eval(ht_next, xc, hxc, mic, ys_w, inv_rms, lg_s)

                x_S_list.append(xc)
                hxc_S_list.append(hxc)
                mic_S_list.append(mic)
                ystar_w_list.append(ys_w)
                sc_w_list.append(inv_rms.astype(mx.float16))

                # Subsample ~250 Half-A tokens per bucket (~2,500 total) for closed-form gate-fold fit!
                vA = bk["valid_A"]
                if len(vA) > 0:
                    take = min(len(vA), max(64, 2400 // max(len(buckets), 1)))
                    pick = np.sort(rng_sub.choice(vA, size=take, replace=False))
                    pick_mx = mx.array(pick, dtype=mx.int32)
                    x_p = xc.reshape(-1, D_MODEL)[pick_mx].astype(mx.float32)
                    lg_p = lg_s.reshape(-1, N_EXPERTS)[pick_mx].astype(mx.float32)
                    mx.eval(x_p, lg_p)
                    X_A_sub_parts.append(np.asarray(x_p, dtype=np.float32))
                    LG_A_sub_parts.append(np.asarray(lg_p, dtype=np.float32))

            # Extract kept 3.2% channels from live experts ONLY
            keep_l = keep_all[l]
            live_experts = np.flatnonzero(keep_l.any(axis=1)).astype(np.int32)
            E_live = len(live_experts)
            g_l, u_l, d_l, es_l = [], [], [], []
            for st in range(0, E_live, 32):
                sub_e = live_experts[st : min(E_live, st + 32)].tolist()
                g_m, u_m, d_m = _dequant_experts(sw, sub_e)
                mx.eval(g_m, u_m, d_m)
                g_np = np.asarray(g_m, dtype=np.float32)
                u_np = np.asarray(u_m, dtype=np.float32)
                d_np = np.asarray(d_m, dtype=np.float32)
                for j_loc, ex in enumerate(sub_e):
                    ch_ids = np.flatnonzero(keep_l[ex])
                    g_l.append(g_np[j_loc, ch_ids])
                    u_l.append(u_np[j_loc, ch_ids])
                    d_l.append(d_np[j_loc, ch_ids])
                    es_l.append(np.full(len(ch_ids), st + j_loc, dtype=np.int32))
                del g_m, u_m, d_m
            G_kept = np.concatenate(g_l, axis=0)   # (M_L, 2048)
            U_kept = np.concatenate(u_l, axis=0)   # (M_L, 2048)
            D_kept = np.concatenate(d_l, axis=0)   # (M_L, 2048)
            exp_slot = np.concatenate(es_l, axis=0)
            M_L = G_kept.shape[0]

            W_gate_np = np.asarray(b.mlp.gate.weight.astype(mx.float32), dtype=np.float32)
            X_A_sub = np.concatenate(X_A_sub_parts, axis=0)
            LG_A_sub = np.concatenate(LG_A_sub_parts, axis=0)
            gf = fit_layer_dense_gate_fold_params(
                X_A_sub, LG_A_sub, W_gate_np, G_kept, U_kept, live_experts, exp_slot,
                fold_mode=fold_mode, norm_topk_prob=bool(b.mlp.norm_topk_prob), rng_seed=2026 + l,
            )
            G_new = gf["G_new"]            # (M_L, 2048)
            b_new = gf["b_new"]            # (M_L,) or None
            D_init = (D_kept * gf["gamma_init"][:, None]).astype(np.float32)  # (M_L, 2048)

            # Build quantized gate_proj & up_proj right now so Cholesky uses the EXACT quantized activations!
            gate_q = make_quantized_linear(G_new, bits=bits_gu, group_size=64)
            up_q = make_quantized_linear(U_kept, bits=bits_gu, group_size=64)
            gb_mx = mx.array(b_new.astype(np.float32)) if b_new is not None else None
            D_init_mx = mx.array(D_init.astype(np.float32)).astype(mx.bfloat16)

            dW_sh_mx = None
            val_info = dict(val_gain=0.0, best_mult=0.0, rel_val=1.0)
            if do_cholesky:
                P = M_L + (w_sh0 if do_sh else 0)
                G_A_acc = np.zeros((P, P), dtype=np.float64)
                B_A_acc = np.zeros((P, D_MODEL), dtype=np.float64)
                G_B_acc = np.zeros((P, P), dtype=np.float64)
                B_B_acc = np.zeros((P, D_MODEL), dtype=np.float64)
                yB_sq = 0.0
                yB_tot_sq = 0.0

                for bi, bk in enumerate(buckets):
                    xc_f = x_S_list[bi].reshape(-1, D_MODEL)
                    sc_f = sc_w_list[bi].astype(mx.float32)
                    ys_w = ystar_w_list[bi].astype(mx.float32)

                    g_o = gate_q(xc_f).astype(mx.float32)
                    if gb_mx is not None:
                        g_o = g_o + gb_mx
                    u_o = up_q(xc_f).astype(mx.float32)
                    h_d = g_o * mx.sigmoid(g_o) * u_o  # (N_b, M_L)
                    h_dw = h_d * sc_f
                    # Residual relative to D_init (shrinkage prior!)
                    r_w = ys_w - (h_dw.astype(mx.bfloat16) @ D_init_mx).astype(mx.float32)

                    if do_sh:
                        phi = mx.concatenate([h_dw, act0_w_list[bi].astype(mx.float32)], axis=-1)
                    else:
                        phi = h_dw

                    for is_a, v_idx in ((True, bk["valid_A"]), (False, bk["valid_B"])):
                        if len(v_idx) == 0:
                            continue
                        vi_mx = mx.array(v_idx, dtype=mx.int32)
                        ph_v = phi[vi_mx]
                        rw_v = r_w[vi_mx]
                        g_b = ph_v.T @ ph_v
                        b_b = ph_v.T @ rw_v
                        if not is_a:
                            rb2 = mx.sum(rw_v * rw_v)
                            yt2 = mx.sum(ys_w[vi_mx] * ys_w[vi_mx])
                            mx.eval(g_b, b_b, rb2, yt2)
                            G_B_acc += np.asarray(g_b, dtype=np.float64)
                            B_B_acc += np.asarray(b_b, dtype=np.float64)
                            yB_sq += float(rb2.item())
                            yB_tot_sq += float(yt2.item())
                        else:
                            mx.eval(g_b, b_b)
                            G_A_acc += np.asarray(g_b, dtype=np.float64)
                            B_A_acc += np.asarray(b_b, dtype=np.float64)

                blocks = [(0, M_L, 0.30)] + ([(M_L, P, 0.60)] if do_sh else [])
                dW_sol, val_info = solve_split_half_dense_cholesky(
                    G_A_acc, B_A_acc, G_B_acc, B_B_acc, yB_sq, blocks
                )
                W_down_new = (D_init + dW_sol[:M_L]).astype(np.float32)  # (M_L, 2048)
                if do_sh:
                    dW_sh_mx = mx.array(dW_sol[M_L:].astype(np.float32)).astype(mx.bfloat16)
                    mx.eval(dW_sh_mx)
                # True held-out rel_moe relative to total Y_B energy
                rel_moe_B = float(np.sqrt(max(yB_sq * (1.0 - val_info["val_gain"]), 0.0) / max(yB_tot_sq, 1e-24)))
                rel_raw_B = float(np.sqrt(yB_sq / max(yB_tot_sq, 1e-24)))
            else:
                W_down_new = D_init
                rel_moe_B = -1.0
                rel_raw_B = -1.0

            down_q = make_quantized_linear(W_down_new.T, bits=bits_dn, group_size=64)
            new_mlp = DenseSwiGLUCoreBlock(
                b.mlp, gate_q, up_q, down_q, gate_bias=gb_mx, dW_sh=dW_sh_mx
            )
            b["mlp"] = new_mlp

            # Advance student `h_S` on-policy through the newly installed 100% Dense block!
            for bi in range(len(buckets)):
                yc_new = new_mlp(x_S_list[bi])
                hs_next = hxc_S_list[bi] + (yc_new[..., None, :] * mic_S_list[bi][..., None]).reshape(hxc_S_list[bi].shape)
                mx.eval(hs_next)
                h_S[bi] = hs_next

            layer_stats.append(
                dict(
                    layer=l,
                    M=int(M_L),
                    rel_raw_B=round(rel_raw_B, 4),
                    rel_moe_B=round(rel_moe_B, 4),
                    val_gain=val_info["val_gain"],
                    best_mult=val_info["best_mult"],
                )
            )
            if l == 0 or (l + 1) % 4 == 0 or l == N_LAYERS - 1:
                mx.clear_cache()
                print(
                    f"  [L{l:02d}/39] {time.monotonic()-tl:4.1f}s | M={M_L:4d} "
                    f"rel_raw={rel_raw_B:.3f} -> rel_chol={rel_moe_B:.3f} (gain={val_info['val_gain']:.3f}, mult={val_info['best_mult']})",
                    flush=True,
                )

            del x_S_list, hxc_S_list, mic_S_list, ystar_w_list, sc_w_list, act0_w_list, D_init_mx

        del h_T, h_S, ids_mx
        gc.collect()
        mx.clear_cache()

        build_s = round(time.monotonic() - t0, 1)
        print(f"  [{tag}] Built 40L 100% Dense model in {build_s}s -> running exact PLE=ON gauntlet...", flush=True)
        ev = eval_installed_model_ple_on(e, ref, tag=tag, run_tool_probes=True)
        del e
        gc.collect()
        mx.clear_cache()

    mean_rel_raw = round(float(np.mean([r["rel_raw_B"] for r in layer_stats if r["rel_raw_B"] >= 0])), 4) if do_cholesky else None
    mean_rel_chol = round(float(np.mean([r["rel_moe_B"] for r in layer_stats if r["rel_moe_B"] >= 0])), 4) if do_cholesky else None

    out = dict(
        tag=tag,
        arm=arm,
        fold_mode=fold_mode,
        do_cholesky=bool(do_cholesky),
        mask=str(mask_path),
        channels=int(keep_all.sum()),
        keep_pct=round(100.0 * float(keep_all.mean()), 3),
        build_s=build_s,
        mean_rel_raw_B=mean_rel_raw,
        mean_rel_chol_B=mean_rel_chol,
        layer_stats=layer_stats,
        **ev,
    )
    ROUTING_OUT.mkdir(parents=True, exist_ok=True)
    out_p = ROUTING_OUT / f"eval_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2))
    s = ev["summary"]
    print(
        f"  [{tag}] DONE: Reas={s['reasoning_passed']}/5 (R5={s['r5_passed']}) Copy={s['copy_passed']}/1 "
        f"TrivLeak={s['trivia_leaked']} | KL={ev['probe_fast']['kl']:.4f} NLL={ev['probe_fast']['nll']:.4f} "
        f"| rel_chol={mean_rel_chol} | {ev['approx_tok_per_s']} tok/s -> {out_p.name}",
        flush=True,
    )
    return out


def run_arm_routed_or_twotier_chol(
    mask_path: Path,
    *,
    arm: str,
    tag: str,
    routed_mode: str = "sink_topk",  # "dmask1" | "sink_topk" | "sink_all_live"
    top_k_live: int = 24,
    twotier_tau_rho: Optional[float] = None,  # None => pure routed; float => R3 Two-Tier!
    invert_purity: bool = False,
    sh_min_layer: int = 4,
    beta_drift: float = 0.35,
    cap_drift: float = 0.50,
    max_seq_len: int = 768,
    max_traces: int = 64,
    bits_routed: int = 6,
    corpus_path: Path = DEFAULT_CORPUS,
    dedup_prefixes: bool = False,
    run_playgrounds: bool = False,
    skip_gauntlet: bool = False,
    save_ckpt_dir: Optional[Path] = None,
    bypass_rank: int = 0,  # >0 => add closed-form p_full (256) + low-rank x @ U_r @ V_r bypass!
) -> Dict[str, Any]:
    """Apples-to-apples streaming split-half Cholesky builder for `R0_chol`, `R1_sink_k24_chol`,
    `R3_twotier_chol`, and `R3_invctrl_chol` — uses the EXACT SAME Cholesky solver & corpus as
    `D0_chol`/`D1_chol` so ZERO solver confound exists between Dense and Routed arms!"""
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk, ensure_ref_probs, fast_ram_guard, fast_resident
    from nt_pack import PureDeleteMLPBlock, pack_aligned
    from nt_routing_ops import SinkFilteredMLPBlock, TwoTierDenseRoutedBlock, make_quantized_linear
    from nt_routing_xray import eval_neuron_purity_and_corr
    from tree_run import worker

    t0 = time.monotonic()
    drop_all = np.load(mask_path)["drop"].astype(bool)
    keep_all = ~drop_all
    buckets = _load_balanced_buckets(
        corpus_path,
        max_seq_len=max_seq_len,
        batch_size=8,
        max_traces=max_traces,
        dedup_prefixes=dedup_prefixes,
    )
    print(
        f"\n=== BUILD ROUTED/TWOTIER CHOLESKY [{tag}] (mode={routed_mode}, k={top_k_live}, "
        f"tau_rho={twotier_tau_rho}, inv={invert_purity}, bypass_rank={bypass_rank}) ===",
        flush=True,
    )

    layer_stats: List[Dict[str, Any]] = []
    with worker():
        ref = ensure_ref_probs()
        e = fast_resident()
        e._ple_off = False
        net = e.model.model
        mx.set_cache_limit(256 << 20)

        h_T, h_S, ids_mx = [], [], []
        for bk in buckets:
            z = mx.array(bk["ids_np"])
            he = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(he)
            ids_mx.append(z)
            h_T.append(he)
            h_S.append(he)

        pos_cache: Dict[Tuple[int, int], Any] = {}

        def _get_pos(B_b: int, T_b: int):
            if (B_b, T_b) not in pos_cache:
                pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
            return pos_cache[(B_b, T_b)]

        rng_sub = np.random.default_rng(20261221)

        for l in range(N_LAYERS):
            tl = time.monotonic()
            fast_ram_guard(15.0)
            b = net.layers[l]
            sw = b.mlp.switch_mlp
            sh = b.mlp.shared_expert
            att = b.linear_attn if b.is_linear else b.self_attn
            do_sh = l >= sh_min_layer
            w_sh0 = 512

            x_S_list, hxc_S_list, mic_S_list, ystar_w_list, sc_w_list, lg_S_list = [], [], [], [], [], []
            act0_w_list = []
            X_A_sub_parts, LG_A_sub_parts = [], []

            for bi, bk in enumerate(buckets):
                z = ids_mx[bi]
                B_b, T_b = bk["B"], bk["T"]

                ht = h_T[bi]
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
                a_in_t, ha_t, ia_t = b.attn_hyper_connection(ht)
                a_out_t = att(a_in_t, mask=None, cache=None) if b.is_linear else att(
                    a_in_t, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                )
                xt, hxt, mit = b.mlp_hyper_connection(ha_t, write=(a_out_t, ia_t))
                yt_tot = b.mlp(xt)
                ht_next = hxt + (yt_tot[..., None, :] * mit[..., None]).reshape(hxt.shape)
                h_T[bi] = ht_next

                if l == 0:
                    xc, hxc, mic = xt, hxt, mit
                else:
                    hs = h_S[bi]
                    if "ple" in b:
                        b.ple.ple_embedding.schedule_host_inputs(z, None)
                        hs = hs + b.ple(hs, z, None, None if b.is_linear else "causal")
                    a_in_s, ha_s, ia_s = b.attn_hyper_connection(hs)
                    a_out_s = att(a_in_s, mask=None, cache=None) if b.is_linear else att(
                        a_in_s, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                    )
                    xc, hxc, mic = b.mlp_hyper_connection(ha_s, write=(a_out_s, ia_s))
                    h_S[bi] = None

                lg_s = b.mlp.gate(xc).astype(mx.float32)
                idx_o, prob_o = _router_topk(lg_s, b.mlp.norm_topk_prob)
                y_moe_T = mx.sum(sw(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
                sc0_raw = mx.sigmoid(b.mlp.shared_expert_gate(xc).astype(mx.float32))
                if do_sh:
                    g0 = sh.gate_proj(xc)
                    act0 = g0 * mx.sigmoid(g0) * sh.up_proj(xc)
                    y_sh_S = sh.down_proj(act0).astype(mx.float32) * sc0_raw
                else:
                    act0 = None
                    y_sh_S = sh(xc).astype(mx.float32) * sc0_raw

                if l > 0 and beta_drift > 0.0:
                    dH = ht_next.reshape(B_b, T_b, 4, D_MODEL).astype(mx.float32) - hxc.reshape(B_b, T_b, 4, D_MODEL).astype(mx.float32)
                    mj = mic.astype(mx.float32)
                    mj_sq = mx.maximum(mx.sum(mj * mj, axis=-1, keepdims=True), 1e-8)
                    E0 = dH - (y_sh_S + y_moe_T)[..., None, :] * mj[..., None]
                    dc = mx.sum(E0 * mj[..., None], axis=-2) / mj_sq
                    yn = mx.maximum(mx.sqrt(mx.sum(y_moe_T * y_moe_T, axis=-1, keepdims=True)), 0.1)
                    dn = mx.maximum(mx.sqrt(mx.sum(dc * dc, axis=-1, keepdims=True)), 1e-8)
                    dc = dc * mx.minimum(float(cap_drift) * yn / dn, 1.0)
                    y_star = y_moe_T + float(beta_drift) * dc
                else:
                    y_star = y_moe_T

                rms = mx.sqrt(mx.mean(hxc.astype(mx.float32) ** 2, axis=-1, keepdims=True))
                inv_rms = (1.0 / mx.maximum(rms, 1e-4)).reshape(-1, 1)
                ys_w = (y_star.reshape(-1, D_MODEL) * inv_rms).astype(mx.bfloat16)

                if do_sh:
                    a0_w = (act0.astype(mx.float32).reshape(-1, w_sh0) * sc0_raw.reshape(-1, 1) * inv_rms).astype(mx.bfloat16)
                    mx.eval(ht_next, xc, hxc, mic, ys_w, inv_rms, a0_w, lg_s)
                    act0_w_list.append(a0_w)
                else:
                    mx.eval(ht_next, xc, hxc, mic, ys_w, inv_rms, lg_s)

                x_S_list.append(xc)
                hxc_S_list.append(hxc)
                mic_S_list.append(mic)
                ystar_w_list.append(ys_w)
                sc_w_list.append(inv_rms.astype(mx.float16))
                lg_S_list.append(lg_s.reshape(-1, N_EXPERTS))

                if twotier_tau_rho is not None and len(bk["valid_A"]) > 0:
                    take = min(len(bk["valid_A"]), max(64, 2400 // max(len(buckets), 1)))
                    pick = np.sort(rng_sub.choice(bk["valid_A"], size=take, replace=False))
                    pmx = mx.array(pick, dtype=mx.int32)
                    xp = xc.reshape(-1, D_MODEL)[pmx].astype(mx.float32)
                    lp = lg_s.reshape(-1, N_EXPERTS)[pmx].astype(mx.float32)
                    mx.eval(xp, lp)
                    X_A_sub_parts.append(np.asarray(xp, dtype=np.float32))
                    LG_A_sub_parts.append(np.asarray(lp, dtype=np.float32))

            keep_l = keep_all[l]
            live_experts = np.flatnonzero(keep_l.any(axis=1)).astype(np.int32)
            E_live = len(live_experts)
            g_l, u_l, d_l, es_l, ch_l = [], [], [], [], []
            for st in range(0, E_live, 32):
                sub_e = live_experts[st : min(E_live, st + 32)].tolist()
                g_m, u_m, d_m = _dequant_experts(sw, sub_e)
                mx.eval(g_m, u_m, d_m)
                g_np, u_np, d_np = np.asarray(g_m, dtype=np.float32), np.asarray(u_m, dtype=np.float32), np.asarray(d_m, dtype=np.float32)
                for j_loc, ex in enumerate(sub_e):
                    ch_ids = np.flatnonzero(keep_l[ex])
                    g_l.append(g_np[j_loc, ch_ids])
                    u_l.append(u_np[j_loc, ch_ids])
                    d_l.append(d_np[j_loc, ch_ids])
                    es_l.append(np.full(len(ch_ids), st + j_loc, dtype=np.int32))
                    ch_l.append(ch_ids.astype(np.int32))
                del g_m, u_m, d_m
            G_kept = np.concatenate(g_l, axis=0)
            U_kept = np.concatenate(u_l, axis=0)
            D_kept = np.concatenate(d_l, axis=0)
            exp_slot = np.concatenate(es_l, axis=0)
            ch_orig = np.concatenate(ch_l, axis=0)
            M_L = G_kept.shape[0]

            # Decide dense vs routed split for Two-Tier (R3)
            if twotier_tau_rho is not None:
                X_As = np.concatenate(X_A_sub_parts, axis=0)
                LG_As = np.concatenate(LG_A_sub_parts, axis=0)
                W_gate_np = np.asarray(b.mlp.gate.weight.astype(mx.float32), dtype=np.float32)
                gf = fit_layer_dense_gate_fold_params(
                    X_As, LG_As, W_gate_np, G_kept, U_kept, live_experts, exp_slot,
                    fold_mode="gate_fold", norm_topk_prob=bool(b.mlp.norm_topk_prob),
                )
                rv_a = compute_routing_variants_np(LG_As, live_experts, top_k_base=8, norm_topk_prob=bool(b.mlp.norm_topk_prob))
                a_f = _silu_np(X_As @ gf["G_new"].T + gf["b_new"][None, :]) * (X_As @ U_kept.T)
                a_t = rv_a["r_teacher_live"][:, exp_slot] * (_silu_np(X_As @ G_kept.T) * (X_As @ U_kept.T))
                mp = eval_neuron_purity_and_corr(a_f, a_t, rv_a["on_route_live"][:, exp_slot])
                is_dense = (mp["rho"] >= float(twotier_tau_rho))
                if invert_purity:
                    is_dense = ~is_dense
                dense_idx = np.flatnonzero(is_dense)
                routed_idx = np.flatnonzero(~is_dense)
            else:
                gf = None
                dense_idx = np.zeros(0, dtype=np.int64)
                routed_idx = np.arange(M_L, dtype=np.int64)

            n_d, n_r = len(dense_idx), len(routed_idx)
            # Build dense sub-block (if any)
            if n_d > 0:
                d_gate_q = make_quantized_linear(gf["G_new"][dense_idx], bits=8, group_size=64)
                d_up_q = make_quantized_linear(U_kept[dense_idx], bits=8, group_size=64)
                d_bias_mx = mx.array(gf["b_new"][dense_idx].astype(np.float32))
                D_d_init = (D_kept[dense_idx] * gf["gamma_init"][dense_idx, None]).astype(np.float32)
            else:
                d_gate_q = d_up_q = d_bias_mx = None
                D_d_init = np.zeros((0, D_MODEL), dtype=np.float32)

            # Build routed sub-mask & pre-compute routed gate/up matrices for fast streaming Gram!
            drop_r = np.ones((N_EXPERTS, N_CHANNELS), dtype=bool)
            if n_r > 0:
                ex_r = live_experts[exp_slot[routed_idx]]
                drop_r[ex_r, ch_orig[routed_idx]] = False
                live_r_mask = ~drop_r.all(axis=1)
                live_r_ids = np.flatnonzero(live_r_mask).astype(np.int32)
                # Re-index routed channels in exact (ex asc, ch asc) order to match pack_aligned!
                r_order = np.lexsort((ch_orig[routed_idx], ex_r))
                routed_idx = routed_idx[r_order]
                ex_r = ex_r[r_order]
                # Map ex_r to slot in live_r_ids
                r_slot_map = np.full(N_EXPERTS, -1, dtype=np.int32)
                r_slot_map[live_r_ids] = np.arange(len(live_r_ids), dtype=np.int32)
                r_exp_slot = r_slot_map[ex_r]
                G_r_mx = mx.array(G_kept[routed_idx].T.astype(np.float32)).astype(mx.bfloat16)
                U_r_mx = mx.array(U_kept[routed_idx].T.astype(np.float32)).astype(mx.bfloat16)
                D_r_init = D_kept[routed_idx].astype(np.float32)
            else:
                live_r_mask = np.zeros(N_EXPERTS, dtype=bool)
                live_r_ids = np.zeros(0, dtype=np.int32)
                r_exp_slot = np.zeros(0, dtype=np.int32)
                G_r_mx = U_r_mx = None
                D_r_init = np.zeros((0, D_MODEL), dtype=np.float32)

            D_all_init = np.concatenate([D_d_init, D_r_init], axis=0)  # (M_L, 2048)
            D_all_init_mx = mx.array(D_all_init.astype(np.float32)).astype(mx.bfloat16)

            # Optional Closed-Form Bypass: `p_full @ W_p` (256->2048) + `(x @ U_x) @ V_x` (2048->r->2048)
            # Step 1 (0.05s): Fit exact Half-A ridge on `[p_full_w, x_w] -> y_star_w` to extract top-`r`
            # orthonormal input subspace `U_x` (2048 x r). Step 2 solves `(dW_r, dW_sh, W_p, V_x)` 100% jointly!
            do_byp = (int(bypass_rank) > 0) and (n_d == 0) and (routed_mode != "dmask1")
            byp_r = int(bypass_rank) if do_byp else 0
            U_x_np = None
            U_x_mx = None
            if do_byp:
                G_px = np.zeros((N_EXPERTS + D_MODEL, N_EXPERTS + D_MODEL), dtype=np.float64)
                B_px = np.zeros((N_EXPERTS + D_MODEL, D_MODEL), dtype=np.float64)
                for bi, bk in enumerate(buckets):
                    vA = bk["valid_A"]
                    if len(vA) == 0:
                        continue
                    vi_mx = mx.array(vA, dtype=mx.int32)
                    xc_f = x_S_list[bi].reshape(-1, D_MODEL).astype(mx.float32)
                    sc_f = sc_w_list[bi].astype(mx.float32)
                    ys_w = ystar_w_list[bi].astype(mx.float32)
                    p_f = mx.softmax(lg_S_list[bi].astype(mx.float32), axis=-1, precise=True)
                    px = mx.concatenate([p_f * sc_f, xc_f * sc_f], axis=-1)
                    if dedup_prefixes:
                        sw_mx = mx.array(bk["sqrt_w_flat"], dtype=mx.float32)
                        px = px * sw_mx
                        ys_w = ys_w * sw_mx
                    px_v = px[vi_mx]
                    ys_v = ys_w[vi_mx]
                    gp = px_v.T @ px_v
                    bp = px_v.T @ ys_v
                    mx.eval(gp, bp)
                    G_px += np.asarray(gp, dtype=np.float64)
                    B_px += np.asarray(bp, dtype=np.float64)
                d_px = np.maximum(np.diag(G_px), 1e-6)
                G_px[np.diag_indices(N_EXPERTS + D_MODEL)] += 1.5 * d_px + 1e-4
                W_px = cho_solve(cho_factor(G_px, overwrite_a=True, check_finite=False), B_px, check_finite=False)
                W_x_full = W_px[N_EXPERTS:].astype(np.float32)  # (2048, 2048)
                ux_svd, _, _ = np.linalg.svd(W_x_full, full_matrices=False)
                U_x_np = ux_svd[:, :byp_r].astype(np.float32)  # (2048, r), orthonormal columns!
                U_x_mx = mx.array(U_x_np).astype(mx.bfloat16)
                mx.eval(U_x_mx)

            # Streaming Half-A / Half-B exact Gram accumulation on GPU!
            n_sh = w_sh0 if do_sh else 0
            n_byp = (N_EXPERTS + byp_r) if do_byp else 0
            P = M_L + n_sh + n_byp
            G_A_acc = np.zeros((P, P), dtype=np.float64)
            B_A_acc = np.zeros((P, D_MODEL), dtype=np.float64)
            G_B_acc = np.zeros((P, P), dtype=np.float64)
            B_B_acc = np.zeros((P, D_MODEL), dtype=np.float64)
            yB_sq = 0.0
            yB_tot_sq = 0.0

            live_r_ids_mx = mx.array(live_r_ids, dtype=mx.int32) if n_r > 0 else None
            r_exp_slot_mx = mx.array(r_exp_slot, dtype=mx.int32) if n_r > 0 else None

            for bi, bk in enumerate(buckets):
                xc_f = x_S_list[bi].reshape(-1, D_MODEL)
                sc_f = sc_w_list[bi].astype(mx.float32)
                ys_w = ystar_w_list[bi].astype(mx.float32)

                parts_phi = []
                p_full_cached = None
                if n_d > 0:
                    gd = d_gate_q(xc_f).astype(mx.float32) + d_bias_mx
                    ud = d_up_q(xc_f).astype(mx.float32)
                    parts_phi.append((gd * mx.sigmoid(gd) * ud) * sc_f)
                if n_r > 0:
                    # 100% GPU Metal routing (exact match to SinkFilteredMLPBlock._route_impl, zero CPU round-trip!)
                    lg_mx = lg_S_list[bi].astype(mx.float32)
                    p_full = mx.softmax(lg_mx, axis=-1, precise=True)
                    p_full_cached = p_full
                    t_inds = mx.argpartition(p_full, kth=-8, axis=-1)[..., -8:]
                    t_p = mx.take_along_axis(p_full, t_inds, axis=-1)
                    t_sum = mx.maximum(t_p.sum(axis=-1, keepdims=True), 1e-20)
                    scale = (1.0 / t_sum) if bool(b.mlp.norm_topk_prob) else 1.0
                    p_live = p_full[:, live_r_ids_mx]
                    if routed_mode == "sink_all_live":
                        rw_live = p_live * scale
                    elif routed_mode == "sink_topk":
                        kl = min(int(top_k_live), len(live_r_ids))
                        if kl >= len(live_r_ids):
                            rw_live = p_live * scale
                        else:
                            kth_val = mx.partition(p_live, kth=-kl, axis=-1)[:, -kl : -kl + 1]
                            rw_live = mx.where(p_live >= kth_val, p_live * scale, 0.0)
                    elif routed_mode == "dmask1":
                        lg_live = lg_mx[:, live_r_ids_mx]
                        p_d = mx.softmax(lg_live, axis=-1, precise=True)
                        kd = min(8, len(live_r_ids))
                        kth_d = mx.partition(p_d, kth=-kd, axis=-1)[:, -kd : -kd + 1]
                        w_d = mx.where(p_d >= kth_d, p_d, 0.0)
                        if bool(b.mlp.norm_topk_prob):
                            w_d = w_d / mx.maximum(w_d.sum(axis=-1, keepdims=True), 1e-20)
                        rw_live = w_d
                    else:
                        raise ValueError(routed_mode)
                    rw_ch_mx = rw_live[:, r_exp_slot_mx]
                    gr = (xc_f.astype(mx.bfloat16) @ G_r_mx).astype(mx.float32)
                    ur = (xc_f.astype(mx.bfloat16) @ U_r_mx).astype(mx.float32)
                    parts_phi.append((gr * mx.sigmoid(gr) * ur) * rw_ch_mx * sc_f)

                h_comb = mx.concatenate(parts_phi, axis=-1) if len(parts_phi) > 1 else parts_phi[0]
                r_w = ys_w - (h_comb.astype(mx.bfloat16) @ D_all_init_mx).astype(mx.float32)
                phi_tail = [h_comb]
                if do_sh:
                    phi_tail.append(act0_w_list[bi].astype(mx.float32))
                if do_byp:
                    if p_full_cached is None:
                        p_full_cached = mx.softmax(lg_S_list[bi].astype(mx.float32), axis=-1, precise=True)
                    z_x = (xc_f.astype(mx.bfloat16) @ U_x_mx).astype(mx.float32)
                    phi_tail.append(p_full_cached * sc_f)
                    phi_tail.append(z_x * sc_f)
                phi = mx.concatenate(phi_tail, axis=-1) if len(phi_tail) > 1 else phi_tail[0]
                if dedup_prefixes:
                    sw_mx = mx.array(bk["sqrt_w_flat"], dtype=mx.float32)
                    phi = phi * sw_mx
                    r_w = r_w * sw_mx
                    ys_eff = ys_w * sw_mx
                else:
                    ys_eff = ys_w

                for is_a, v_idx in ((True, bk["valid_A"]), (False, bk["valid_B"])):
                    if len(v_idx) == 0:
                        continue
                    vi_mx = mx.array(v_idx, dtype=mx.int32)
                    ph_v = phi[vi_mx]
                    rw_v = r_w[vi_mx]
                    g_b = ph_v.T @ ph_v
                    b_b = ph_v.T @ rw_v
                    if not is_a:
                        rb2 = mx.sum(rw_v * rw_v)
                        yt2 = mx.sum(ys_eff[vi_mx] * ys_eff[vi_mx])
                        mx.eval(g_b, b_b, rb2, yt2)
                        G_B_acc += np.asarray(g_b, dtype=np.float64)
                        B_B_acc += np.asarray(b_b, dtype=np.float64)
                        yB_sq += float(rb2.item())
                        yB_tot_sq += float(yt2.item())
                    else:
                        mx.eval(g_b, b_b)
                        G_A_acc += np.asarray(g_b, dtype=np.float64)
                        B_A_acc += np.asarray(b_b, dtype=np.float64)

            blocks = []
            if n_d > 0:
                blocks.append((0, n_d, 0.30))
            if n_r > 0:
                blocks.append((n_d, M_L, 0.30))
            if do_sh:
                blocks.append((M_L, M_L + n_sh, 0.60))
            if do_byp:
                s_p = M_L + n_sh
                blocks.append((s_p, s_p + N_EXPERTS, 0.40))
                blocks.append((s_p + N_EXPERTS, P, 0.40))

            dW_sol, val_info = solve_split_half_dense_cholesky(
                G_A_acc, B_A_acc, G_B_acc, B_B_acc, yB_sq, blocks
            )
            W_d_new = (D_d_init + dW_sol[:n_d]).astype(np.float32) if n_d > 0 else None
            W_r_new = (D_r_init + dW_sol[n_d:M_L]).astype(np.float32) if n_r > 0 else None
            dW_sh_mx = mx.array(dW_sol[M_L : M_L + n_sh].astype(np.float32)).astype(mx.bfloat16) if do_sh else None
            W_p_mx = None
            V_x_mx = None
            if do_byp:
                s_p = M_L + n_sh
                W_p_mx = mx.array(dW_sol[s_p : s_p + N_EXPERTS].astype(np.float32)).astype(mx.bfloat16)
                V_x_mx = mx.array(dW_sol[s_p + N_EXPERTS : P].astype(np.float32)).astype(mx.bfloat16)
                mx.eval(W_p_mx, V_x_mx)
            if dW_sh_mx is not None:
                mx.eval(dW_sh_mx)

            rel_moe_B = float(np.sqrt(max(yB_sq * (1.0 - val_info["val_gain"]), 0.0) / max(yB_tot_sq, 1e-24)))
            rel_raw_B = float(np.sqrt(yB_sq / max(yB_tot_sq, 1e-24)))

            # Pack and install block
            d_down_q = make_quantized_linear(W_d_new.T, bits=8, group_size=64) if n_d > 0 else None
            sw_r_new = pack_aligned(sw, drop_r, W_r_new, bias=None, bits=bits_routed, tile=32) if n_r > 0 else None
            if n_d == 0 and routed_mode == "dmask1":
                from nt_sub3b_a2_v3 import PhiloA2MLPBlock

                d_mask_mx = mx.array(~live_r_mask) if (~live_r_mask).any() else None
                new_mlp = PhiloA2MLPBlock(
                    b.mlp, sw_r_new, None, None, None, None, None, dW_sh_mx, dead_expert_mask=d_mask_mx
                )
            elif n_d == 0:
                new_mlp = SinkFilteredMLPBlock(
                    b.mlp, sw_r_new, mx.array(live_r_mask), mode=routed_mode, top_k_live=top_k_live,
                    dW_sh=dW_sh_mx, W_p=W_p_mx, U_x=U_x_mx, V_x=V_x_mx,
                )
            else:
                new_mlp = TwoTierDenseRoutedBlock(
                    b.mlp, d_gate_q, d_up_q, d_down_q, d_bias_mx,
                    sw_r_new, mx.array(live_r_mask) if n_r > 0 else None,
                    routed_mode=routed_mode, top_k_live=top_k_live, dW_sh=dW_sh_mx,
                )
            b["mlp"] = new_mlp

            for bi in range(len(buckets)):
                yc_new = new_mlp(x_S_list[bi])
                hs_next = hxc_S_list[bi] + (yc_new[..., None, :] * mic_S_list[bi][..., None]).reshape(hxc_S_list[bi].shape)
                mx.eval(hs_next)
                h_S[bi] = hs_next

            if save_ckpt_dir is not None:
                save_ckpt_dir.mkdir(parents=True, exist_ok=True)
                layer_npz: Dict[str, np.ndarray] = dict(
                    drop_r=drop_r.astype(np.uint8),
                    live_r_mask=live_r_mask.astype(np.uint8),
                )
                if W_r_new is not None:
                    layer_npz["W_r_new"] = W_r_new.astype(np.float16)
                if dW_sh_mx is not None:
                    layer_npz["dW_sh"] = np.asarray(dW_sh_mx.astype(mx.float16))
                if do_byp and W_p_mx is not None and U_x_np is not None and V_x_mx is not None:
                    layer_npz["W_p"] = np.asarray(W_p_mx.astype(mx.float16))
                    layer_npz["U_x"] = U_x_np.astype(np.float16)
                    layer_npz["V_x"] = np.asarray(V_x_mx.astype(mx.float16))
                if n_d > 0:
                    layer_npz["G_d"] = gf["G_new"][dense_idx].astype(np.float16)
                    layer_npz["U_d"] = U_kept[dense_idx].astype(np.float16)
                    layer_npz["W_d_new"] = W_d_new.astype(np.float16)
                    if gf["b_new"] is not None:
                        layer_npz["b_d"] = gf["b_new"][dense_idx].astype(np.float32)
                np.savez(save_ckpt_dir / f"L{l:02d}.npz", **layer_npz)

            layer_stats.append(
                dict(
                    layer=l, M=int(M_L), n_dense=int(n_d), n_routed=int(n_r),
                    rel_raw_B=round(rel_raw_B, 4), rel_moe_B=round(rel_moe_B, 4),
                    val_gain=val_info["val_gain"], best_mult=val_info["best_mult"],
                )
            )
            if l == 0 or (l + 1) % 4 == 0 or l == N_LAYERS - 1:
                mx.clear_cache()
                print(
                    f"  [L{l:02d}/39] {time.monotonic()-tl:4.1f}s | D={n_d:4d} R={n_r:4d} "
                    f"rel_raw={rel_raw_B:.3f} -> rel_chol={rel_moe_B:.3f} (mult={val_info['best_mult']})",
                    flush=True,
                )
            del x_S_list, hxc_S_list, mic_S_list, ystar_w_list, sc_w_list, lg_S_list, act0_w_list, D_all_init_mx, G_r_mx, U_r_mx

        del h_T, h_S, ids_mx
        gc.collect()
        mx.clear_cache()

        if save_ckpt_dir is not None:
            (save_ckpt_dir / "meta.json").write_text(
                json.dumps(
                    dict(
                        tag=tag,
                        arm=arm,
                        routed_mode=routed_mode,
                        top_k_live=int(top_k_live),
                        twotier_tau_rho=twotier_tau_rho,
                        invert_purity=bool(invert_purity),
                        bits_routed=int(bits_routed),
                        mask=str(mask_path),
                        corpus=str(corpus_path),
                        dedup_prefixes=bool(dedup_prefixes),
                        bypass_rank=int(bypass_rank),
                        channels=int(keep_all.sum()),
                    ),
                    indent=2,
                )
            )
            print(f"  [{tag}] Saved reloadable 40L checkpoint -> {save_ckpt_dir}", flush=True)

        build_s = round(time.monotonic() - t0, 1)
        if skip_gauntlet:
            ev = dict(eval_wall_s=0.0, gauntlet_s=0.0, approx_tok_per_s=0.0, probe_fast=dict(kl=0.0, nll=0.0, hits=0, total=0), tool_probes={}, summary=dict(reasoning_passed=0, reasoning_total=5, r5_passed=False, copy_passed=0, copy_total=1, trivia_leaked=0), rows=[], harness=None)
        else:
            print(f"  [{tag}] Built 40L {arm} in {build_s}s -> running exact PLE=ON gauntlet...", flush=True)
            ev = eval_installed_model_ple_on(e, ref, tag=tag, run_tool_probes=True)
        pg_summary = None
        if run_playgrounds:
            print(f"  [{tag}] Running all 12 interactive playgrounds (v2, exact PLE=ON, T=0.0)...", flush=True)
            from nt_caveman_eval import eval_engine_on_caveman_suite

            pg_rep = eval_engine_on_caveman_suite(
                e,
                tag=f"pg_{tag}",
                model_label=tag,
                suite_version="v2",
                ple_off=False,
                max_turns=12,
                temperature=0.0,
                verbose=True,
            )
            pg_summary = pg_rep["summary"]
        del e
        gc.collect()
        mx.clear_cache()

    mean_rel_raw = round(float(np.mean([r["rel_raw_B"] for r in layer_stats])), 4)
    mean_rel_chol = round(float(np.mean([r["rel_moe_B"] for r in layer_stats])), 4)
    out = dict(
        tag=tag,
        arm=arm,
        routed_mode=routed_mode,
        top_k_live=int(top_k_live),
        twotier_tau_rho=twotier_tau_rho,
        invert_purity=bool(invert_purity),
        corpus=str(corpus_path),
        dedup_prefixes=bool(dedup_prefixes),
        mask=str(mask_path),
        channels=int(keep_all.sum()),
        keep_pct=round(100.0 * float(keep_all.mean()), 3),
        build_s=build_s,
        mean_rel_raw_B=mean_rel_raw,
        mean_rel_chol_B=mean_rel_chol,
        mean_dense_frac=round(float(np.mean([r["n_dense"] / max(r["M"], 1) for r in layer_stats])), 4),
        playgrounds_summary=pg_summary,
        layer_stats=layer_stats,
        **ev,
    )
    ROUTING_OUT.mkdir(parents=True, exist_ok=True)
    out_p = ROUTING_OUT / f"eval_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2))
    s = ev["summary"]
    print(
        f"  [{tag}] DONE: Reas={s['reasoning_passed']}/5 (R5={s['r5_passed']}) Copy={s['copy_passed']}/1 "
        f"TrivLeak={s['trivia_leaked']} | KL={ev['probe_fast']['kl']:.4f} NLL={ev['probe_fast']['nll']:.4f} "
        f"| rel_chol={mean_rel_chol} | {ev['approx_tok_per_s']} tok/s -> {out_p.name}",
        flush=True,
    )
    return out


# =============================================================================
# 5. Subprocess Suite Orchestrator (Zero RAM Leaks Between Arms!)
# =============================================================================

SUITES: Dict[str, List[str]] = {
    "stageA": ["R0_raw", "R1_sink_renorm_raw", "R1_sink_k24_raw", "D0_raw", "D1_raw"],
    "dense": ["D0_chol", "D1_chol", "D1_randctrl_chol"],
    "routed_chol": ["R0_chol", "R1_sink_k24_chol", "R3_twotier_chol", "R3_invctrl_chol"],
    "all": ["R0_chol", "D0_chol", "D1_chol", "R1_sink_k24_chol", "R3_twotier_chol"],
}


def dispatch_arm(
    arm: str,
    mask_path: Path,
    tag: str,
    *,
    corpus_path: Path = DEFAULT_CORPUS,
    dedup_prefixes: bool = False,
    run_playgrounds: bool = False,
    skip_gauntlet: bool = False,
    max_traces: int = 86,
    save_ckpt_dir: Optional[Path] = None,
    bypass_rank: int = 0,
) -> Dict[str, Any]:
    if arm in ("R0_raw", "R1_sink_renorm_raw", "R1_sink_k24_raw", "R1_sink_all_raw"):
        return run_arm_routed_raw(mask_path, arm=arm, tag=tag)
    if arm == "D0_raw":
        return run_arm_dense(mask_path, arm=arm, tag=tag, fold_mode="naive", do_cholesky=False)
    if arm == "D1_raw":
        return run_arm_dense(mask_path, arm=arm, tag=tag, fold_mode="gate_fold", do_cholesky=False)
    if arm == "D0_chol":
        return run_arm_dense(mask_path, arm=arm, tag=tag, fold_mode="naive", do_cholesky=True)
    if arm == "D1_chol":
        return run_arm_dense(mask_path, arm=arm, tag=tag, fold_mode="gate_fold", do_cholesky=True)
    if arm == "D1_randctrl_chol":
        return run_arm_dense(mask_path, arm=arm, tag=tag, fold_mode="rand_ctrl", do_cholesky=True)
    kw = dict(
        corpus_path=corpus_path,
        dedup_prefixes=dedup_prefixes,
        run_playgrounds=run_playgrounds,
        skip_gauntlet=skip_gauntlet,
        max_traces=max_traces,
        save_ckpt_dir=save_ckpt_dir,
        bypass_rank=bypass_rank,
    )
    if arm == "R0_chol":
        return run_arm_routed_or_twotier_chol(mask_path, arm=arm, tag=tag, routed_mode="dmask1", top_k_live=8, **kw)
    if arm == "R1_sink_k24_chol":
        return run_arm_routed_or_twotier_chol(mask_path, arm=arm, tag=tag, routed_mode="sink_topk", top_k_live=24, **kw)
    if arm == "R1_sink_all_chol":
        return run_arm_routed_or_twotier_chol(mask_path, arm=arm, tag=tag, routed_mode="sink_all_live", top_k_live=256, **kw)
    if arm == "R3_twotier_chol":
        return run_arm_routed_or_twotier_chol(
            mask_path, arm=arm, tag=tag, routed_mode="sink_topk", top_k_live=24, twotier_tau_rho=0.55, invert_purity=False, **kw
        )
    if arm == "R3_invctrl_chol":
        return run_arm_routed_or_twotier_chol(
            mask_path, arm=arm, tag=tag, routed_mode="sink_topk", top_k_live=24, twotier_tau_rho=0.55, invert_purity=True, **kw
        )
    raise ValueError(f"Unknown arm: {arm}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--arm", type=str, default=None)
    p.add_argument("--suite", type=str, default=None, choices=list(SUITES.keys()))
    p.add_argument("--mask", type=str, default="clean")
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--corpus", type=str, default=str(DEFAULT_CORPUS))
    p.add_argument("--dedup-prefixes", action="store_true")
    p.add_argument("--playgrounds", action="store_true")
    p.add_argument("--skip-gauntlet", action="store_true")
    p.add_argument("--max-traces", type=int, default=86)
    p.add_argument("--save-ckpt", type=str, default=None)
    p.add_argument("--bypass-rank", type=int, default=0)
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    mask_path = MASK_PRESETS[args.mask] if args.mask in MASK_PRESETS else Path(args.mask)
    mask_lbl = args.mask if args.mask in MASK_PRESETS else mask_path.stem
    assert mask_path.exists(), f"Missing mask: {mask_path}"

    if args.suite:
        summary = {}
        for arm in SUITES[args.suite]:
            tag = f"{mask_lbl}_{arm}"
            cmd = [str(PY_BIN), "-Bu", str(Path(__file__).resolve()), "--arm", arm, "--mask", str(mask_path), "--tag", tag]
            print(f"\n>>> Launching isolated subprocess: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)
            res = json.loads((ROUTING_OUT / f"eval_{tag}.json").read_text())
            summary[tag] = dict(
                arm=arm,
                reas=f"{res['summary']['reasoning_passed']}/{res['summary']['reasoning_total']}",
                r5=res["summary"]["r5_passed"],
                copy=f"{res['summary']['copy_passed']}/{res['summary']['copy_total']}",
                triv_leak=res["summary"]["trivia_leaked"],
                kl=res["probe_fast"]["kl"],
                nll=res["probe_fast"]["nll"],
                tok_s=res["approx_tok_per_s"],
                mean_rel_chol_B=res.get("mean_rel_chol_B"),
            )
        sp = ROUTING_OUT / f"suite_{args.suite}_{mask_lbl}.json"
        sp.write_text(json.dumps(summary, indent=2))
        print(f"\n=== SUITE {args.suite} ({mask_lbl}) SUMMARY ===\n{json.dumps(summary, indent=2)}", flush=True)
        return

    assert args.arm is not None, "Specify --arm or --suite or --self-test"
    tag = args.tag or f"{mask_lbl}_{args.arm}"
    dispatch_arm(
        args.arm,
        mask_path,
        tag,
        corpus_path=Path(args.corpus),
        dedup_prefixes=args.dedup_prefixes,
        run_playgrounds=args.playgrounds,
        skip_gauntlet=args.skip_gauntlet,
        max_traces=args.max_traces,
        save_ckpt_dir=Path(args.save_ckpt) if args.save_ckpt else None,
        bypass_rank=args.bypass_rank,
    )


if __name__ == "__main__":
    main()
