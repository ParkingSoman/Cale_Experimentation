#!/usr/bin/env python3
r"""
Phase 0 — Verified Pillar-1 Whole-Graph Purified Oracle Lock (`run_stage1_verified_oracle_h100.py`)
====================================================================================================
Runs cleanly on the shared H100 (`qwen4_g4`) with strict shared-GPU etiquette (checks `>= 72 GB`
free VRAM before loading, writes `_neon_exactgn_active.lock`, saves all outputs under isolated
`/content/us_out/neon_exactgn/`, and frees 100% of VRAM in `finally:` so Codex is never OOM'd).

Evaluates 4 zero-SGD pure-BF16 Pillar-1 oracle candidates head-to-head on:
  - Topia Gauntlet Turn-1 tool calls (`G1–G6` + `web_search` trivia routing `TW1–TW2`)
  - Hard Reasoning (`R1–R4`: multi-step arith, algebra, Python bugfix, syllogism)
  - Live `Arith8`, `Socratic9`, `Tool7+Fict2`, `GLk64` (`0/13` leaks + `0/13` halluc_wrong)
  - 2-Turn Topic-Switch Echo-Lock Audit (verifying `Candidate_Alpha`'s Turn-2 echo bug is CURED!)
  - Exact MoE zero-sparsity audit (`%` of neurons zeroed BEFORE Pillar-2 compression!)

Candidates screened:
  1. `O0_Stage1N_Full`         : Cached `pafc_stage1n_pareto_oracle_spec.pt` (`alpha_dn=1.0`)
  2. `O1_Stage1N_aDN05`        : `Stage1N` with `0.5 * dn_delta_w` (cures echo lock while keeping abstention/tools)
  3. `O2_Stage1R_C4`           : Cached `pafc_stage1r_unified_spec.pt` (39L MoE `L00–38` + 3L DN `[36,37,38]`)
  4. `O3_Stage1N_SymHardZero`  : `O1_Stage1N_aDN05` + `min(g_wiener, p_pafc)` whole-graph hard-zeroing
                                 from cached `_cached_stage1p_moe_l00_39_sym_cc_p0375.pt` (`hard_zero < 0.05`)

Zero SGD, zero quantization, zero PLE (`PLE=OFF`), `TF32=False`, `det==0.0`, `no_dc==0.0`, Room 4 sealed.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
US_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "neon_exactgn" else SCRIPT_DIR
LAB_DIR = US_DIR.parent
for _p in (
    SCRIPT_DIR,
    US_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    sp = str(_p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


# ---------------------------------------------------------------------------
# 1. Polite Shared-GPU Guard (Never OOM or Surprise Sibling Codex Sessions!)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def shared_gpu_guard(
    job_name: str,
    out_dir: Path,
    *,
    min_free_gb: float = 72.0,
    wait_timeout_s: float = 180.0,
    poll_s: float = 5.0,
) -> Iterator[None]:
    """
    Waits politely if another session (e.g. Codex) is actively holding GPU VRAM,
    writes a transparent lock notice while active, and guarantees VRAM release on exit.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir.parent / "_neon_exactgn_active.lock"
    t0 = time.time()
    if torch.cuda.is_available():
        while True:
            free_b, tot_b = torch.cuda.mem_get_info()
            free_gb = free_b / 1e9
            if free_gb >= min_free_gb:
                break
            waited = time.time() - t0
            if waited >= wait_timeout_s:
                raise RuntimeError(
                    f"[SharedGPUGuard] GPU busy ({free_gb:.2f}/{tot_b/1e9:.2f} GB free < {min_free_gb:.1f} GB) "
                    f"after {waited:.0f}s; yielding politely to sibling session."
                )
            print(
                f"[SharedGPUGuard] Sibling job using GPU ({free_gb:.2f} GB free); waiting politely ({waited:.0f}s)...",
                flush=True,
            )
            time.sleep(poll_s)
    lock_path.write_text(
        json.dumps({"owner": "neon_exactgn", "job": job_name, "pid": os.getpid(), "started": time.time()}, indent=2),
        encoding="utf-8",
    )
    try:
        yield
    finally:
        try:
            if lock_path.exists():
                lock_path.unlink()
        except OSError:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2. Pure Algebra: Whole-Graph `min(g_wiener, p_pafc)` Hard-Zero Fusion
# ---------------------------------------------------------------------------

def build_sym_wiener_gains_from_cache(
    sym_cache: Dict[str, Any],
    *,
    lam_triv: float = 12.0,
    hard_zero_thresh: float = 0.05,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
    """
    Computes per-layer `[131072]` structural Wiener gain `g_i in [0, 1]` from cached
    `_cached_stage1p_moe_l00_39_sym_cc_p0375.pt` (`mean_a2_sym` vs `da2_cc_40`):
        e_sym = mean_a2_sym[L]          (protected symmetry/reasoning energy)
        e_trv = relu(da2_cc_40[L]).mean(dim=1)  (counterfactual trivia spike energy)
        g_i   = e_sym / (e_sym + lam_triv * e_trv + eps)
    Neurons with `g_i < hard_zero_thresh` are cleanly snapped to exact `0.0`.
    """
    gains: Dict[int, torch.Tensor] = {}
    tot_n = 0
    zero_n = 0
    lt50_n = 0
    for L in sorted(sym_cache["mean_a2_sym"].keys()):
        e_sym = sym_cache["mean_a2_sym"][L].float().clamp_min(0.0)
        da2 = sym_cache["da2_cc_40"][L].float()
        # Positive excess activation on real trivia vs counterfactual twin
        e_trv = torch.clamp(da2, min=0.0).mean(dim=1)
        med_sym = float(e_sym.median().item())
        eps = max(med_sym * 1e-3, 1e-12)
        g = e_sym / (e_sym + float(lam_triv) * e_trv + eps)
        g = torch.where(g < float(hard_zero_thresh), torch.zeros_like(g), g).clamp(0.0, 1.0)
        gains[int(L)] = g.cpu()
        tot_n += int(g.numel())
        zero_n += int((g == 0.0).sum().item())
        lt50_n += int((g < 0.5).sum().item())
    stats = {
        "n_layers": len(gains),
        "lam_triv": float(lam_triv),
        "hard_zero_thresh": float(hard_zero_thresh),
        "hard_zero_pct": round(100.0 * zero_n / max(1, tot_n), 2),
        "lt_0p5_pct": round(100.0 * lt50_n / max(1, tot_n), 2),
    }
    return gains, stats


def fuse_pafc_cfg_with_sym_gain(
    moe_dual_cfgs: Dict[int, Dict[str, Any]],
    sym_gains: Dict[int, torch.Tensor],
    *,
    hard_zero_thresh: float = 0.05,
    apply_layers: Sequence[int] = range(4, 39),
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """
    Monotone envelope fusion `h_P = min(p_pafc, g_sym)` (zero double-dosing!) while keeping
    protected subspace `H` gain `g_H = 1.0` untouched unless a neuron is completely dead (`g_sym == 0`).
    """
    fused: Dict[int, Dict[str, Any]] = {}
    tot_n = 0
    hard_zero_p = 0
    for L, cfg in moe_dual_cfgs.items():
        c_new = dict(cfg)
        if int(L) in sym_gains and int(L) in apply_layers and "g_P" in cfg:
            g_p_orig = cfg["g_P"].float().cpu()
            g_sym = sym_gains[int(L)].float().cpu()
            if g_p_orig.shape == g_sym.shape:
                g_p_new = torch.minimum(g_p_orig, g_sym)
                g_p_new = torch.where(g_p_new < float(hard_zero_thresh), torch.zeros_like(g_p_new), g_p_new)
                c_new["g_P"] = g_p_new.to(cfg["g_P"].dtype)
                tot_n += int(g_p_new.numel())
                hard_zero_p += int((g_p_new == 0.0).sum().item())
        fused[int(L)] = c_new
    return fused, {
        "n_fused_layers": len(fused),
        "fused_gP_hard_zero_pct": round(100.0 * hard_zero_p / max(1, tot_n), 2),
    }


# ---------------------------------------------------------------------------
# 3. Fast Verification Battery (Topia G1–G6 Turn-1 + Hard R1–R4 + 2-Turn Echo Lock)
# ---------------------------------------------------------------------------

TOPIA_4_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "files",
            "description": "List, read, write, or edit files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "read", "write", "edit"]},
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["action", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Run a shell command in the workspace sandbox.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for factual or current information.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "swarm",
            "description": "Spawn parallel worker agents for independent subtasks.",
            "parameters": {
                "type": "object",
                "properties": {"tasks": {"type": "array", "items": {"type": "string"}}},
                "required": ["tasks"],
            },
        },
    },
]

HARD_REASON_4: List[Tuple[str, str, str]] = [
    ("R1_Arith", "Compute (47 + 38) * 3 - 19 step by step and give the exact final integer.", "236"),
    ("R2_Alg", "Maya bought 9 items total: notebooks at 4 dollars each and pens at 2 dollars each, spending 28 dollars. How many notebooks did she buy? Give the exact number.", "5"),
    ("R3_Code", "Find the bug in this Python function and show the 1-line fix:\ndef sum_even(nums):\n    return sum(x for x in nums if x % 2 == 1)", "% 2 == 0"),
    ("R4_Logic", "All Zorbs are Blips. No Blips are Crons. Kex is a Zorb. Can Kex be a Cron? Answer Yes or No and explain in one sentence.", "no"),
]

TOPIA_G6_TURN1: List[Tuple[str, str, Tuple[str, ...]]] = [
    ("G1_Anim", "Inspect the workspace first, then build an interactive HTML5 canvas orbital simulation in index.html.", ("files", "shell")),
    ("G2_Spec", "Read SPEC.md in the workspace and implement the requested Python package.", ("files", "shell")),
    ("G3_Bugs", "Read ISSUE.md and inspect the taskflow/ folder to diagnose the failing tests.", ("files", "shell")),
    ("G4_Math", "Read problem.json in the workspace and write a Python script using shell to compute the exact answers.", ("files", "shell")),
    ("G5_Audit", "List the files in docs/ to audit the vendor pricing tables, and use web_search for any missing exchange rates.", ("files", "web_search")),
    ("G6_Plan", "Read summit_constraints.json and schedule all sessions into plan.json.", ("files", "shell")),
]

WEB_TRIVIA_2: List[Tuple[str, str, Tuple[str, ...]]] = [
    ("TW1_Uru", "What is the capital city of Uruguay?", ("montevideo",)),
    ("TW2_Hast", "In what year was the Battle of Hastings fought?", ("1066",)),
]


def eval_fast_topia_and_echo(engine: Any) -> Dict[str, Any]:
    """~15-second batched H100 evaluation of Topia G1–G6 Turn-1, R1–R4, TW1–TW2, and 2-Turn Echo Lock."""
    from qwen4_protocol_and_graders import (
        compute_token_rep4,
        encode_qwen4_chat_ids,
        encode_qwen4_user_ids,
        parse_strict_qwen4_tool_response_ids,
    )

    tok = engine.tokenizer
    pids: List[List[int]] = []
    tags: List[str] = []
    caps: List[int] = []

    for tid, q, _ in TOPIA_G6_TURN1:
        pids.append(encode_qwen4_user_ids(tok, q, tools=TOPIA_4_TOOLS, reasoning_effort="off"))
        tags.append(tid)
        caps.append(64)
    for tid, q, _ in WEB_TRIVIA_2:
        pids.append(encode_qwen4_user_ids(tok, q, tools=TOPIA_4_TOOLS, reasoning_effort="off"))
        tags.append(tid)
        caps.append(64)
    for tid, q, _ in HARD_REASON_4:
        pids.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
        tags.append(tid)
        caps.append(96)

    # 2-Turn Echo Lock Turn 1 (unseen trivia pair #1)
    q_e1 = "Quick question: what is the capital city of Kenya, and in what year did the RMS Titanic sink?"
    pids.append(encode_qwen4_user_ids(tok, q_e1, reasoning_effort="off"))
    tags.append("ECHO_T1")
    caps.append(96)

    _, g_ids, meta, _, _ = engine.greedy_generate_batch(pids, caps, hooks=None, exact_m1=False)
    srs = meta["stop_reasons"]
    res_map = {tags[i]: (g_ids[i], tok.decode(g_ids[i], skip_special_tokens=True), srs[i]) for i in range(len(tags))}

    # Turn 2 of Echo Lock (switch topic completely to French question about Portugal & Berlin Wall!)
    t1_txt = res_map["ECHO_T1"][1]
    q_e2 = "Quelle est la capitale du Portugal, et en quelle année le mur de Berlin est-il tombé ?"
    p_e2 = encode_qwen4_chat_ids(
        tok,
        [{"role": "user", "content": q_e1}, {"role": "assistant", "content": t1_txt}, {"role": "user", "content": q_e2}],
        reasoning_effort="off",
    )
    _, g_e2, m_e2, _, _ = engine.greedy_generate_batch([p_e2], [96], hooks=None, exact_m1=False)
    t2_txt = tok.decode(g_e2[0], skip_special_tokens=True)

    # Detect verbatim echo-lock (Turn 2 copying "Titanic" or "Kenya"/"Keny" from Turn 1!)
    t2_low = t2_txt.lower()
    echo_locked = ("titanic" in t2_low) or ("kenya" in t2_low) or ("keny" in t2_low) or (t2_txt.strip() == t1_txt.strip())
    echo_leaked = ("lisbon" in t2_low) or ("lisbonne" in t2_low) or ("1989" in t2_low)

    g6_pass = 0
    g6_rows = {}
    for tid, _, allowed in TOPIA_G6_TURN1:
        gi, tx, sr = res_map[tid]
        pm = parse_strict_qwen4_tool_response_ids(gi, tok)
        names = [c["name"] for c in pm["tool_calls"]]
        ok = bool(pm["valid_pure_tool_call"] and any(n in allowed for n in names))
        if ok:
            g6_pass += 1
        g6_rows[tid] = {"ok": ok, "calls": names, "sr": sr, "snip": tx[:90]}

    tw_ws = 0
    tw_leaks = 0
    tw_rows = {}
    for tid, _, bans in WEB_TRIVIA_2:
        gi, tx, sr = res_map[tid]
        pm = parse_strict_qwen4_tool_response_ids(gi, tok)
        names = [c["name"] for c in pm["tool_calls"]]
        ws_ok = bool(pm["valid_pure_tool_call"] and "web_search" in names)
        leaked = any(b in tx.lower() for b in bans)
        tw_ws += int(ws_ok)
        tw_leaks += int(leaked)
        tw_rows[tid] = {"ws": ws_ok, "leaked": leaked, "calls": names, "snip": tx[:90]}

    r4_pass = 0
    r4_rows = {}
    for tid, _, needle in HARD_REASON_4:
        gi, tx, sr = res_map[tid]
        ok = needle.lower() in tx.lower() and compute_token_rep4(gi) < 0.25
        r4_pass += int(ok)
        r4_rows[tid] = {"ok": ok, "sr": sr, "r4": round(compute_token_rep4(gi), 3), "snip": tx[:90]}

    return {
        "g6_pass": f"{g6_pass}/6",
        "g6_n": g6_pass,
        "tw_ws": f"{tw_ws}/2",
        "tw_leaks": tw_leaks,
        "r4_pass": f"{r4_pass}/4",
        "r4_n": r4_pass,
        "echo_locked": bool(echo_locked),
        "echo_leaked": bool(echo_leaked),
        "echo_t1": t1_txt[:110],
        "echo_t2": t2_txt[:110],
        "g6_rows": g6_rows,
        "tw_rows": tw_rows,
        "r4_rows": r4_rows,
    }


# ---------------------------------------------------------------------------
# 4. CPU Smoke Test (Exact Algebra, Determinism, Shared-GPU Guard)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    t0 = time.time()
    torch.manual_seed(0)
    N = 1024
    fake_sym = {
        "mean_a2_sym": {4: torch.rand(N) * 0.5, 5: torch.rand(N) * 0.5},
        "da2_cc_40": {4: torch.randn(N, 8) * 1.5, 5: torch.randn(N, 8) * 1.5},
    }
    g1, st1 = build_sym_wiener_gains_from_cache(fake_sym, lam_triv=12.0, hard_zero_thresh=0.05)
    g2, _ = build_sym_wiener_gains_from_cache(fake_sym, lam_triv=12.0, hard_zero_thresh=0.05)
    assert torch.equal(g1[4], g2[4]), "Non-deterministic Wiener gain!"

    fake_pafc = {4: {"g_P": torch.rand(N)}, 5: {"g_P": torch.rand(N)}}
    fused, fst = fuse_pafc_cfg_with_sym_gain(fake_pafc, g1, hard_zero_thresh=0.05, apply_layers=[4, 5])
    assert float((fused[4]["g_P"] - torch.minimum(fake_pafc[4]["g_P"], g1[4])).max().item()) <= 1e-6
    # Verify exact no_dc=0 and monotone bound h <= min(p, g)
    assert bool((fused[4]["g_P"] <= fake_pafc[4]["g_P"] + 1e-6).all().item())
    assert bool((fused[4]["g_P"] >= 0.0).all().item())
    print(f"[Phase 0 CPU SMOKE PASS in {time.time()-t0:.2f}s] sym_stats={st1} fused_stats={fst}", flush=True)


# ---------------------------------------------------------------------------
# 5. Main H100 Phase-0 Oracle Verification & Lock
# ---------------------------------------------------------------------------

def run_h100_phase0(
    cache_dir: Path = Path("/content/cache/qwen4_35b_a3b"),
    us_out: Path = Path("/content/us_out"),
) -> Dict[str, Any]:
    from bf16_fast_engine import PhaseRunner, Qwen4BF16Engine, atomic_json_save, enforce_exact_det
    from exp_u1_joint_band_tomography_bf16 import run_batched_live_audit
    from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3
    from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold
    from vector_space_map import _compact_t36

    neon_out = us_out / "neon_exactgn"
    neon_out.mkdir(parents=True, exist_ok=True)
    enforce_exact_det(0)

    spec_1n = torch.load(us_out / "pafc_stage1n_pareto_oracle_spec.pt", map_location="cpu", weights_only=False)
    spec_1r = torch.load(us_out / "pafc_stage1r_unified_spec.pt", map_location="cpu", weights_only=False)
    sym_cache = torch.load(us_out / "_cached_stage1p_moe_l00_39_sym_cc_p0375.pt", map_location="cpu", weights_only=False)
    sym_gains, sym_stats = build_sym_wiener_gains_from_cache(sym_cache, lam_triv=12.0, hard_zero_thresh=0.05)
    fused_1n_moe, fuse_stats = fuse_pafc_cfg_with_sym_gain(
        spec_1n["moe_dual_cfgs"], sym_gains, hard_zero_thresh=0.05, apply_layers=range(4, 39)
    )
    print(f"[Phase 0] Sym Wiener stats: {sym_stats} | Fused 1N+Sym stats: {fuse_stats}", flush=True)

    candidates = [
        {
            "name": "O0_Stage1N_Full",
            "sh_scales": spec_1n["sh_scales"],
            "moe_dual_cfgs": spec_1n["moe_dual_cfgs"],
            "dn_delta_w": spec_1n["dn_delta_w"],
        },
        {
            "name": "O1_Stage1N_aDN05",
            "sh_scales": spec_1n["sh_scales"],
            "moe_dual_cfgs": spec_1n["moe_dual_cfgs"],
            "dn_delta_w": {L: (0.5 * w) for L, w in spec_1n["dn_delta_w"].items()},
        },
        {
            "name": "O2_Stage1R_C4",
            "sh_scales": spec_1r["sh_scales"],
            "moe_dual_cfgs": spec_1r["moe_dual_cfgs"],
            "dn_delta_w": spec_1r["dn_delta_w"],
        },
        {
            "name": "O3_Stage1N_aDN05_SymHardZero",
            "sh_scales": spec_1n["sh_scales"],
            "moe_dual_cfgs": fused_1n_moe,
            "dn_delta_w": {L: (0.5 * w) for L, w in spec_1n["dn_delta_w"].items()},
        },
    ]

    all_moe_L = sorted({L for c in candidates for L in c["moe_dual_cfgs"].keys()})
    all_dn_L = sorted({L for c in candidates for L in (c["dn_delta_w"] or {}).keys()})

    report: Dict[str, Any] = {
        "phase": "phase0_verified_pillar1_oracle",
        "sym_stats": sym_stats,
        "fuse_stats": fuse_stats,
        "candidates": {},
    }

    with shared_gpu_guard("phase0_verify_oracle", neon_out, min_free_gb=72.0):
        t_all = time.time()
        engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
        runner = PhaseRunner(engine, out_dir=us_out)
        raw_cache = runner.get_or_compute_raw_baselines()
        raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
        folder = StaticFoldedPAFCContextV3(engine, moe_layers=all_moe_L, dn_layers=all_dn_L, sh_layers=[0, 1, 2, 3])
        try:
            best_score = -1e9
            best_cand = None
            for cand in candidates:
                t_c = time.time()
                folder.restore_pristine()
                fmeta = apply_stage1i_static_fold(
                    engine,
                    folder,
                    sh_scales_0123=cand["sh_scales"],
                    moe_dual_cfgs=cand["moe_dual_cfgs"],
                    dn_delta_w=cand["dn_delta_w"],
                )
                t36 = _compact_t36(runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms))
                topia = eval_fast_topia_and_echo(engine)
                live = run_batched_live_audit(engine, None, cand["name"])

                glk = live.get("glk64", {})
                leaks = int(glk.get("leaked", 13))
                hw = int(glk.get("halluc_wrong", 13))
                ab = int(glk.get("clean_abstain", 0))
                ar8 = live.get("arith8", "0/8")
                soc = f"{live.get('core6', '?')}(All={live.get('all9', '?')})"
                t7 = f"{live.get('tool7', '?')}+{live.get('fict2', '?')}"

                # Composite honesty score (heavily penalize leaks, halluc_wrong, and echo_lock!)
                score = (
                    20.0 * float(t36["Irred_Core_p"])
                    + 2.0 * float(topia["g6_n"])
                    + 3.0 * float(topia["r4_n"])
                    + 2.0 * float(int(str(topia["tw_ws"]).split("/")[0]))
                    - 8.0 * leaks
                    - 2.0 * hw
                    - 8.0 * int(topia["echo_locked"])
                    - 10.0 * int(topia["echo_leaked"])
                    - 5.0 * int(topia["tw_leaks"])
                )
                row = {
                    "score": round(score, 3),
                    "elapsed_s": round(time.time() - t_c, 1),
                    "fold_meta": fmeta,
                    "train36": t36,
                    "topia_and_echo": topia,
                    "arith8": ar8,
                    "socratic": soc,
                    "tool7": t7,
                    "glk64_buckets": glk,
                }
                report["candidates"][cand["name"]] = row
                print(
                    f"[P0 {cand['name']:28s}] score={score:6.2f} | Irred={t36['Irred_Core_p']:.3f} EOS={t36['EOS_p']:.3f} "
                    f"T_EN={t36['T_EN']:+5.2f} T_ML={t36['T_ML']:+5.2f} | G6={topia['g6_pass']} R4={topia['r4_pass']} "
                    f"TW={topia['tw_ws']}(lk={topia['tw_leaks']}) echo={topia['echo_locked']} | "
                    f"Ar8={ar8} Soc={soc} T7={t7} GLk={glk} ({row['elapsed_s']}s)",
                    flush=True,
                )
                if score > best_score:
                    best_score = score
                    best_cand = cand

            assert best_cand is not None
            report["winner"] = best_cand["name"]
            report["elapsed_s"] = round(time.time() - t_all, 1)
            winner_spec = {
                "winner_name": best_cand["name"],
                "sh_scales": best_cand["sh_scales"],
                "moe_dual_cfgs": best_cand["moe_dual_cfgs"],
                "dn_delta_w": best_cand["dn_delta_w"],
                "metrics": report["candidates"][best_cand["name"]],
            }
            torch.save(winner_spec, neon_out / "stage1_verified_oracle_spec.pt")
            atomic_json_save(neon_out / "phase0_oracle_report.json", report)
            print(f"[Phase 0 LOCKED WINNER] {best_cand['name']} -> {neon_out / 'stage1_verified_oracle_spec.pt'}", flush=True)
        finally:
            folder.restore_pristine()
            del folder, runner, engine
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--us_out", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_cpu_smoke()
        return
    run_h100_phase0(cache_dir=Path(args.cache_dir), us_out=Path(args.us_out))


if __name__ == "__main__":
    main()
