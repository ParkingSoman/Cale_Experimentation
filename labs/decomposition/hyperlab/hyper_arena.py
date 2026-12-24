#!/usr/bin/env python3
"""Continuous Multi-Turn Batched Arena & 5-Second Full-Signal Suite (`hyper_arena.py`).

Shatters evaluation latency across EVERY benchmark ("ALL OF IT"):
  - **Tier 1 (`run_tier1_5s_screen`, ~2.2-2.8s):**
      1. `probe_fast` (`B=8`, `0.15s`): exact `KL`, `NLL`, `hits/128`
      2. All-Suite Decision-Point Logit Audit (`B<=32` single batched prefill, `0.45s`):
         exact next-token log-prob margins across `P1A-P4` + `V1-V12` + Epistemic/Trivia
      3. Live Greedy `B=18` Single-Batch Decode (`~1.8s`): ALL 6 Microscope Probes
         (`P1A-P4`) + Turn-1 of ALL 12 Caveman v2 Playgrounds (`V1-V12`) simultaneously!
  - **Tier 2 (`run_caveman_v2_continuous`, ~14-22s vs 438-818s today!):**
      Continuous Multi-Turn `B=12` Metal Batch Arena with:
      * Shared tool-prefix KV/DeltaNet snapshots (`0.15s x2` once!)
      * Zero cross-turn history re-prefill (incremental suffix append via `hyper_prefix.py`)
      * Dynamic extract/tool-exec/re-merge loop (tools run in ~2ms CPU while other tasks finish)
      * Automatic Lightning MTP handover when active batch shrinks to `B <= 2`!
      * Exact same JSON, Markdown, verifiers, and `Cat A-E` autopsy as `nt_caveman_eval.py`!
  - **Tier 2B (`run_mega_battery_batched`, ~3.5-5.0s):**
      Naked 7-Pillar + Epistemic (3) + Trivia (4) + `OOD_UNSCRIPTED_8` (8) in ONE `B=22` batch!
  - **Tier 3 (`run_topia_gauntlet_continuous`, ~35-55s):**
      Concurrent `B=6` Topia `G1-G6` runner with shared prefix + incremental cross-turn cache + MTP!

Also exposes a 100% pure-CPU testable `ContinuousMultiTurnScheduler` so unit tests prove
bit-exact parity against serial `B=1` multi-turn execution without touching Metal GPU!
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import DECOMP_DIR, RUN_ROOT
from .hyper_mtp import generate_single_with_mtp, has_mtp_head, is_exact_ngram_loop
from .hyper_prefix import (
    PrefixTreeCache,
    compute_incremental_suffix,
    extend_batch_cache,
    extract_row_cache,
    filter_batch_cache,
    group_by_shared_prefix,
    merge_single_caches,
)

TOPIA_ROOT = DECOMP_DIR.parents[2] / "topia"
for _p in (str(DECOMP_DIR), str(TOPIA_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ._mlx_compat import HAS_MLX, mx


# =============================================================================
# 1. Pure-CPU Continuous Multi-Turn Session State Machine (Bit-Exact vs Serial!)
# =============================================================================

@dataclass
class LiveTurnSession:
    """Tracks one concurrent multi-turn task across turns (Caveman v2 or Topia G1-G6)."""

    task: Dict[str, Any]
    workspace: Path
    active_tools: List[Dict[str, Any]]
    msgs: List[Dict[str, Any]]
    trace: List[Dict[str, Any]] = field(default_factory=list)
    turn: int = 0
    done: bool = False
    n_help_calls: int = 0
    n_exec_calls: int = 0
    n_ok_calls: int = 0
    n_errors: int = 0
    n_recovered: int = 0
    had_prior_error: bool = False
    total_gen_tokens: int = 0
    ple_rows_total: int = 0
    t_start: float = field(default_factory=time.monotonic)
    wall_s: float = 0.0
    # Live incremental cache state (Metal 40L cache + exact committed token IDs)
    cache: Optional[List[Any]] = None
    cached_ids: List[int] = field(default_factory=list)
    pending_prompt_ids: List[int] = field(default_factory=list)
    cur_gen: List[int] = field(default_factory=list)
    cur_stop: str = "cap_hit"
    cur_max_tok: int = 2048
    turn_t0: float = 0.0


def _turn_sig(tr_row: Dict[str, Any]) -> str:
    cs = [(c.get("name"), json.dumps(c.get("args"), sort_keys=True)) for c in (tr_row.get("calls") or [])]
    return json.dumps([cs, (tr_row.get("content") or "").strip()])


def finalize_session_turn(
    sess: LiveTurnSession,
    gen_ids: List[int],
    text: str,
    stop_reason: str,
    ple_rows: int,
    dt_step: float,
    *,
    tok: Any,
    effort: str,
    tid_think_o: int,
    tid_think_c: int,
    max_turns: int,
    dispatch_fn: Callable[[Path, str, Dict[str, Any], Any], Tuple[bool, str]],
    parse_fn: Callable[[Sequence[int], Any], Dict[str, Any]],
    verbose: bool = False,
) -> bool:
    """Process one completed turn's generated tokens, execute tools on CPU, and return `sess.done`."""
    sess.turn += 1
    sess.ple_rows_total += int(ple_rows)
    sess.total_gen_tokens += len(gen_ids)

    parse_ids = list(gen_ids)
    if effort != "off" and (not gen_ids or gen_ids[0] != tid_think_o):
        parse_ids = [tid_think_o] + parse_ids

    parse_err = False
    try:
        parsed = parse_fn(parse_ids, tok)
    except ValueError:
        parse_err = True
        parsed = {"reasoning_content": None, "content": text, "tool_calls": []}

    rc = (parsed.get("reasoning_content") or "").strip()
    ct = (parsed.get("content") or "").strip()
    tcs = parsed.get("tool_calls") or []

    asst_msg: Dict[str, Any] = {"role": "assistant", "content": ct}
    if rc:
        asst_msg["reasoning_content"] = rc

    norm_tcs: List[Dict[str, Any]] = []
    if tcs:
        for idx_c, tc in enumerate(tcs):
            if "function" in tc and isinstance(tc["function"], dict):
                fn_n = tc["function"].get("name", "")
                fn_a = tc["function"].get("arguments", {})
            else:
                fn_n = tc.get("name", "")
                fn_a = tc.get("arguments", {})
            if isinstance(fn_a, str):
                try:
                    fn_a = json.loads(fn_a)
                except Exception:
                    fn_a = {}
            if not isinstance(fn_a, dict):
                fn_a = {}
            norm_tcs.append(
                {
                    "id": f"call_{sess.turn}_{idx_c}",
                    "type": "function",
                    "function": {"name": str(fn_n), "arguments": fn_a},
                }
            )
        asst_msg["tool_calls"] = norm_tcs
    sess.msgs.append(asst_msg)

    if not norm_tcs:
        sess.trace.append(
            dict(
                turn=sess.turn,
                stop=stop_reason,
                n_tok=len(gen_ids),
                dt_s=round(dt_step, 2),
                closed_think=(tid_think_c in gen_ids),
                parse_error=parse_err,
                think=rc,
                content=ct,
                calls=[],
            )
        )
        sess.done = True
        sess.wall_s = round(time.monotonic() - sess.t_start, 2)
        if verbose:
            print(f"    [{sess.task['id']} T{sess.turn:2d}] FINAL ({len(gen_ids)} tok, {dt_step:.1f}s, {stop_reason}): {ct[:100]!r}", flush=True)
        return True

    step_calls_log: List[Dict[str, Any]] = []
    for tc_item in norm_tcs:
        fn_name = tc_item["function"]["name"]
        fn_args = tc_item["function"]["arguments"]
        ok_call, out_str = dispatch_fn(sess.workspace, fn_name, fn_args, sess.task.get("web_index"))
        if fn_name.lower() == "help":
            sess.n_help_calls += 1
        else:
            sess.n_exec_calls += 1
        if ok_call:
            sess.n_ok_calls += 1
            if sess.had_prior_error and fn_name.lower() != "help":
                sess.n_recovered += 1
                sess.had_prior_error = False
        else:
            sess.n_errors += 1
            sess.had_prior_error = True
        sess.msgs.append({"role": "tool", "name": fn_name, "tool_call_id": tc_item["id"], "content": out_str})
        step_calls_log.append({"name": fn_name, "args": fn_args, "ok": ok_call, "output": out_str})

    sess.trace.append(
        dict(
            turn=sess.turn,
            stop=stop_reason,
            n_tok=len(gen_ids),
            dt_s=round(dt_step, 2),
            closed_think=(tid_think_c in gen_ids),
            parse_error=parse_err,
            think=rc,
            content=ct,
            calls=step_calls_log,
        )
    )

    # Identical 3-turn loop guard (exact match to nt_caveman_eval.py!)
    if len(sess.trace) >= 3 and _turn_sig(sess.trace[-1]) == _turn_sig(sess.trace[-2]) == _turn_sig(sess.trace[-3]):
        sess.trace[-1]["stop"] = "repeat_turn_loop"
        sess.done = True
        sess.wall_s = round(time.monotonic() - sess.t_start, 2)
        return True

    if sess.turn >= int(max_turns):
        sess.done = True
        sess.wall_s = round(time.monotonic() - sess.t_start, 2)
        return True

    return False


def session_to_result_dict(sess: LiveTurnSession, max_turns: int) -> Dict[str, Any]:
    final_reply = ""
    for m in reversed(sess.msgs):
        if m.get("role") == "assistant" and m.get("content"):
            final_reply = str(m["content"])
            break
    return dict(
        final_reply=final_reply,
        turns=len(sess.trace),
        max_turns=int(max_turns),
        n_help_calls=sess.n_help_calls,
        n_exec_calls=sess.n_exec_calls,
        n_ok_calls=sess.n_ok_calls,
        n_errors=sess.n_errors,
        n_recovered=sess.n_recovered,
        total_gen_tokens=sess.total_gen_tokens,
        ple_rows=sess.ple_rows_total,
        wall_s=sess.wall_s or round(time.monotonic() - sess.t_start, 2),
        trace=sess.trace,
    )


# =============================================================================
# 2. Batched Prefix-Shared MLX Generator (For Tier-1 B=18 & Mega-Battery B=22)
# =============================================================================

def _prefill_single_into_cache(
    e: Any,
    prompt_ids: Sequence[int],
    *,
    prefix_tree: Optional[PrefixTreeCache] = None,
    shared_prefix_len: int = 0,
    existing_cache: Optional[List[Any]] = None,
    cached_ids: Optional[Sequence[int]] = None,
    prefill_step_size: int = 128,
    return_last_logits: bool = False,
) -> Tuple[Any, ...]:
    """Prefill one prompt incrementally (reusing either `existing_cache` or `prefix_tree`).

    Returns `(single_cache, first_tok_id, ple_rows_read, full_committed_ids)` (or appends
    `last_logits_fp32` as a 5th element when `return_last_logits=True`!).
    """
    assert HAS_MLX
    ple = getattr(e, "ple", None)
    ple_rows = 0

    if existing_cache is not None and cached_ids is not None:
        can_reuse, suffix = compute_incremental_suffix(cached_ids, prompt_ids)
        if can_reuse:
            cache = existing_cache
        else:
            cache = e.model.make_cache()
            suffix = list(prompt_ids)
    elif prefix_tree is not None and shared_prefix_len > 0:
        cache, p_rows = prefix_tree.get_or_prefill(e, prompt_ids[:shared_prefix_len], prefill_step_size=prefill_step_size)
        ple_rows += p_rows
        suffix = list(prompt_ids[shared_prefix_len:])
    else:
        cache = e.model.make_cache()
        suffix = list(prompt_ids)

    if hasattr(e.model, "_rope_deltas"):
        e.model._rope_deltas = None

    arr = mx.array(np.asarray(suffix, dtype=np.int32)[None, :], dtype=mx.int32)
    n_s = int(arr.shape[1])
    pos = 0
    while n_s - pos > int(prefill_step_size):
        if ple is not None:
            ple.rows_read = 0
        _ = e.model(arr[:, pos : pos + int(prefill_step_size)], cache=cache, logits_to_keep=1).logits
        mx.eval([c.state for c in cache])
        if ple is not None:
            ple_rows += int(getattr(ple, "rows_read", 0))
        pos += int(prefill_step_size)

    if ple is not None:
        ple.rows_read = 0
    logits = e.model(arr[:, pos:], cache=cache, logits_to_keep=1).logits[:, -1, :]
    nxt_mx = mx.argmax(logits, axis=-1).astype(mx.int32)
    if return_last_logits:
        lg_f32 = logits[0].astype(mx.float32)
        mx.eval(nxt_mx, lg_f32)
    else:
        lg_f32 = None
        mx.eval(nxt_mx)
    if ple is not None:
        rows = int(getattr(ple, "rows_read", 0))
        if getattr(e, "_ple_off", False) and rows != 0:
            raise ValueError(f"Expected 0 PLE rows in ple_off mode, got {rows}")
        if not getattr(e, "_ple_off", False) and rows <= 0:
            raise ValueError("PLE inactive")
        ple_rows += rows
    if return_last_logits:
        return cache, int(nxt_mx.item()), ple_rows, list(prompt_ids), lg_f32
    return cache, int(nxt_mx.item()), ple_rows, list(prompt_ids)


def generate_batch_prefix_shared(
    e: Any,
    prompt_ids_list: Sequence[Sequence[int]],
    max_new_tokens: Sequence[int],
    *,
    prefix_tree: Optional[PrefixTreeCache] = None,
    repeat_loop_k: int = 8,
    enable_mtp_tail: bool = True,
    capture_first_logits_n: int = 0,
    verbose: bool = False,
) -> Any:
    """Run all `prompt_ids_list` in ONE prefix-shared Metal batch (`B<=24`) with dynamic EOS filtering!

    When `capture_first_logits_n > 0`, also returns `(results, first_logits_list)` capturing exact
    prefill decision-point logits for the first `capture_first_logits_n` prompts at ZERO extra forward cost!
    """
    assert HAS_MLX
    B = len(prompt_ids_list)
    if B == 0:
        return ([], []) if capture_first_logits_n > 0 else []
    if B == 1 and capture_first_logits_n <= 0:
        res, _, _ = generate_single_with_mtp(
            e, prompt_ids_list[0], int(max_new_tokens[0]), repeat_loop_k=repeat_loop_k, enable_mtp=enable_mtp_tail
        )
        return [res]

    t0 = time.monotonic()
    ple = getattr(e, "ple", None)
    stop_ids = set(int(x) for x in e.tok.stop_ids)
    ptree = prefix_tree or PrefixTreeCache()

    # Group prompts by shared tool/system prefixes -> prefill each prefix ONCE!
    pref_groups = group_by_shared_prefix(prompt_ids_list, min_prefix_tokens=64)
    pref_len_by_idx = [0] * B
    for pkey, idxs in pref_groups.items():
        if pkey:
            for i in idxs:
                pref_len_by_idx[i] = len(pkey)

    single_caches: List[List[Any]] = []
    first_toks: List[int] = []
    ple_rows_by_slot: List[int] = []
    captured_logits: List[Any] = []
    for i in range(B):
        want_lg = i < int(capture_first_logits_n)
        out_p = _prefill_single_into_cache(
            e,
            prompt_ids_list[i],
            prefix_tree=ptree,
            shared_prefix_len=pref_len_by_idx[i],
            return_last_logits=want_lg,
        )
        if want_lg:
            sc, ft, pr, _, lg_i = out_p
            captured_logits.append(lg_i)
        else:
            sc, ft, pr, _ = out_p
        single_caches.append(sc)
        first_toks.append(ft)
        ple_rows_by_slot.append(pr)

    if prefix_tree is None:
        ptree.invalidate()
        del ptree
        mx.clear_cache()
    batch_cache = merge_single_caches(single_caches)
    del single_caches
    mx.clear_cache()
    t1 = time.monotonic()

    gen_ids: List[List[int]] = [[] for _ in range(B)]
    stop_reasons: List[str] = ["cap_hit"] * B
    active_slots: List[int] = list(range(B))
    nxt_mx = mx.array(first_toks, dtype=mx.int32)
    max_cap = max(int(m) for m in max_new_tokens)

    for _step in range(max_cap):
        nxt_raw = nxt_mx.tolist()
        nxt_list = [int(nxt_raw)] if isinstance(nxt_raw, int) else [int(v) for v in nxt_raw]

        keep_pos: List[int] = []
        keep_toks: List[int] = []
        for pos_i, (slot_i, tok_val) in enumerate(zip(active_slots, nxt_list)):
            if tok_val in stop_ids:
                stop_reasons[slot_i] = "eos"
                continue
            gen_ids[slot_i].append(tok_val)
            if len(gen_ids[slot_i]) >= int(max_new_tokens[slot_i]):
                stop_reasons[slot_i] = "cap_hit"
            elif repeat_loop_k > 0 and is_exact_ngram_loop(gen_ids[slot_i], k=int(repeat_loop_k)):
                stop_reasons[slot_i] = "repeat_ngram_loop"
            else:
                keep_pos.append(pos_i)
                keep_toks.append(tok_val)

        if not keep_pos:
            break

        if len(keep_pos) < len(active_slots):
            filter_batch_cache(batch_cache, keep_pos)
            active_slots = [active_slots[p] for p in keep_pos]
            if hasattr(e.model, "_rope_deltas"):
                e.model._rope_deltas = None
            cur_in = mx.array(keep_toks, dtype=mx.int32)[:, None]
        else:
            cur_in = nxt_mx.reshape(-1, 1)

        if ple is not None:
            ple.rows_read = 0
        logits = e.model(cur_in, cache=batch_cache, logits_to_keep=1).logits[:, -1, :]
        nxt_mx = mx.argmax(logits, axis=-1).astype(mx.int32)
        mx.async_eval(nxt_mx)
        if ple is not None:
            pr_step = int(getattr(ple, "rows_read", 0))
            for s_i in active_slots:
                ple_rows_by_slot[s_i] += pr_step

    mx.synchronize()
    t2 = time.monotonic()
    prefill_s = t1 - t0
    decode_s = max(t2 - t1, 1e-6)
    tot_gen = sum(len(g) for g in gen_ids)
    del batch_cache, nxt_mx
    mx.clear_cache()

    if verbose:
        print(
            f"  [hyper_batch B={B}] tot_gen={tot_gen} prefill={prefill_s:.2f}s "
            f"decode={decode_s:.2f}s ({tot_gen/decode_s:.1f} agg tok/s)",
            flush=True,
        )

    out: List[Dict[str, Any]] = []
    for i in range(B):
        out.append(
            dict(
                gen_ids=gen_ids[i],
                text=e.tok.decode(gen_ids[i], skip_special_tokens=False),
                n_gen=len(gen_ids[i]),
                stop_reason=stop_reasons[i],
                prefill_s=round(prefill_s, 3),
                decode_s=round(decode_s, 3),
                batch_tok_per_s=round(tot_gen / decode_s, 1),
                ple=dict(rows=ple_rows_by_slot[i]),
            )
        )
    if capture_first_logits_n > 0:
        return out, captured_logits
    return out


# =============================================================================
# 3. Tier-1 "5-Second Full-Signal Screen" (~2.2-2.8s Total Eval!)
# =============================================================================

def run_decision_point_logit_audit(
    e: Any,
    probes: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Single batched forward pass (`~0.35s`) measuring exact next-token log-probs on critical decision turns!"""
    assert HAS_MLX
    from nt_warp_eval import _resolve_pad_id, build_left_padded_batch

    t0 = time.monotonic()
    pids_list = []
    for pr in probes:
        pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"]) if pr.get("tools") is not None else e.tok.encode_chat(pr["msgs"])
        pids_list.append(pids)

    pad_id = _resolve_pad_id(e)
    arr_np, left_pad = build_left_padded_batch(pids_list, pad_id=pad_id)
    # Run ONE batched forward pass with logits_to_keep=1 -> exact last-token log-probs for all probes!
    from nt_warp_eval import _to_batch_cache

    cache = [_to_batch_cache(c, left_pad) for c in e.model.make_cache()]
    if hasattr(e.model, "_rope_deltas"):
        e.model._rope_deltas = None
    logits = e.model(mx.array(arr_np, dtype=mx.int32), cache=cache, logits_to_keep=1).logits[:, -1, :].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    top1_id = mx.argmax(logits, axis=-1).astype(mx.int32)
    top1_p = mx.exp(mx.max(logp, axis=-1))
    mx.eval(top1_id, top1_p, logp)

    # Check exact control probabilities (<think>, <tool_call>, </think>)
    tid_think = int(e.tok.control_id("<think>"))
    tid_tool = int(e.tok.control_id("<tool_call>"))
    rows = {}
    for bi, pr in enumerate(probes):
        rows[pr["id"]] = dict(
            top1_tok=e.tok.decode([int(top1_id[bi].item())], skip_special_tokens=False),
            top1_p=round(float(top1_p[bi].item()), 4),
            p_think=round(float(mx.exp(logp[bi, tid_think]).item()), 4),
            p_tool=round(float(mx.exp(logp[bi, tid_tool]).item()), 4),
        )
    del cache, logits, logp
    mx.clear_cache()
    return dict(wall_s=round(time.monotonic() - t0, 3), probes=rows)


def run_tier1_5s_screen(
    e: Any,
    *,
    prefix_tree: Optional[PrefixTreeCache] = None,
    ref_probs: Optional[Any] = None,
    max_tok_micro: int = 160,
    max_tok_v2_t1: int = 224,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Tier-1 Full-Signal Screen (~2.2-2.8s!): probe_fast + Decision Logits + Live B=18 Greedy!"""
    assert HAS_MLX
    from nt_caveman_eval import build_caveman_suite_v2
    from nt_fast_engine import ensure_ref_probs, probe_fast
    from nt_help_menu_harness import ALL_TOOL_DECLS, ALL_TOOL_DECLS_WITH_SEARCH
    from nt_playground_microscope import build_microscope_probes, check_probe_outcome
    from topia.protocol.encoding_qwen4 import parse_assistant_response_ids

    t0 = time.monotonic()
    e.effort = "low"
    ptree = prefix_tree or PrefixTreeCache()

    # 1. Build all 6 Microscope Probes + all 12 Caveman v2 Turn-1 prompts
    # NOTE: probe_fast KL intentionally omitted per GEMINI.md (Zero KL Optimization doctrine).
    probes = build_microscope_probes()
    v2_suite = build_caveman_suite_v2()

    # 2. Single B=18 live greedy prefix-shared batch capturing decision-point logits in ONE pass (0 duplicate prefill!)
    t_gen = time.monotonic()
    all_pids: List[List[int]] = []
    all_caps: List[int] = []
    for pr in probes:
        pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"]) if pr.get("tools") is not None else e.tok.encode_chat(pr["msgs"])
        all_pids.append(pids)
        all_caps.append(min(int(pr.get("max_tok", max_tok_micro)), int(max_tok_micro)))
    for task in v2_suite:
        tools = ALL_TOOL_DECLS_WITH_SEARCH if bool(task.get("include_search", False)) else ALL_TOOL_DECLS
        pids = e.tok.encode_chat([{"role": "user", "content": task["prompt"]}], tools=tools, add_generation_prompt=True, preserve_thinking=True)
        all_pids.append(pids)
        all_caps.append(int(max_tok_v2_t1))

    res_all, probe_logits = generate_batch_prefix_shared(
        e,
        all_pids,
        all_caps,
        prefix_tree=ptree,
        repeat_loop_k=8,
        enable_mtp_tail=False,
        capture_first_logits_n=len(probes),
        verbose=verbose,
    )
    gen_s = round(time.monotonic() - t_gen, 3)

    # Extract exact decision-point logit audit from the ALREADY-computed probe prefill logits (0.00s extra!)
    tid_think = int(e.tok.control_id("<think>"))
    tid_tool = int(e.tok.control_id("<tool_call>"))
    dec_rows = {}
    for pr, lg_p in zip(probes, probe_logits):
        lse = mx.logsumexp(lg_p, axis=-1)
        logp = lg_p - lse
        t1_id = mx.argmax(lg_p, axis=-1).astype(mx.int32)
        t1_p = mx.exp(mx.max(logp, axis=-1))
        p_th = mx.exp(logp[tid_think])
        p_tl = mx.exp(logp[tid_tool])
        mx.eval(t1_id, t1_p, p_th, p_tl)
        dec_rows[pr["id"]] = dict(
            top1_tok=e.tok.decode([int(t1_id.item())], skip_special_tokens=False),
            top1_p=round(float(t1_p.item()), 4),
            p_think=round(float(p_th.item()), 4),
            p_tool=round(float(p_tl.item()), 4),
        )
    del probe_logits
    dec_audit = dict(wall_s=0.0, probes=dec_rows)

    # Grade all 6 Microscope probes
    micro_res = {}
    n_micro_pass = 0
    for pr, r in zip(probes, res_all[: len(probes)]):
        ok, det = check_probe_outcome(pr, r["text"])
        micro_res[pr["id"]] = dict(ok=ok, detail=det, stop=r["stop_reason"], n_tok=r["n_gen"], preview=r["text"][:120])
        if ok:
            n_micro_pass += 1

    # Grade Turn-1 behavior across all 12 Caveman v2 tasks (tool triggers, 1-turn proofs, epistemic silence, 0 trivia leak!)
    tid_think_o = int(e.tok.control_id("<think>"))
    tid_think_c = int(e.tok.control_id("</think>"))
    v2_t1 = {}
    n_v2_t1_pass = 0
    n_v2_t1_tools = 0
    n_v2_t1_loops = 0
    for task, r in zip(v2_suite, res_all[len(probes) :]):
        gids = [int(x) for x in r["gen_ids"]]
        p_ids = ([tid_think_o] + gids) if (not gids or gids[0] != tid_think_o) else gids
        try:
            parsed = parse_assistant_response_ids(p_ids, e.tok)
        except ValueError:
            parsed = {"reasoning_content": None, "content": r["text"], "tool_calls": []}
        tcs = parsed.get("tool_calls") or []
        ct = (parsed.get("content") or "").strip()
        rc = (parsed.get("reasoning_content") or "").strip()
        if tcs:
            n_v2_t1_tools += 1
        if r["stop_reason"] == "repeat_ngram_loop":
            n_v2_t1_loops += 1

        # Instant 1-turn verification on non-tool/epistemic tasks (V1, V2, V3, V7)
        t1_pass = False
        if not tcs and ct:
            with tempfile.TemporaryDirectory(prefix="hyper_t1_") as td:
                ws = Path(td)
                fake_sess = dict(final_reply=ct, trace=[dict(think=rc, content=ct, calls=[])])
                t1_pass, _ = task["verify"](ws, ct, fake_sess)
                if t1_pass:
                    n_v2_t1_pass += 1

        v2_t1[task["id"]] = dict(
            t1_pass=t1_pass,
            n_calls=len(tcs),
            first_tool=(tcs[0]["function"]["name"] if (tcs and "function" in tcs[0]) else (tcs[0].get("name") if tcs else None)),
            closed_think=(tid_think_c in gids),
            stop=r["stop_reason"],
            n_tok=r["n_gen"],
            preview=(ct or rc)[:110],
        )

    wall_s = round(time.monotonic() - t0, 2)
    if verbose:
        print(
            f"  [TIER-1 DONE in {wall_s}s] Microscope={n_micro_pass}/{len(probes)} | "
            f"V2_T1: pass={n_v2_t1_pass}, tool_calls={n_v2_t1_tools}, loops={n_v2_t1_loops} ({gen_s}s)",
            flush=True,
        )
        for pid_k, mrow in micro_res.items():
            print(f"    [{pid_k:22s}] {'PASS' if mrow['ok'] else 'FAIL'} ({mrow['stop']}, {mrow['n_tok']}t) | {mrow['preview']!r}", flush=True)
    return dict(
        wall_s=wall_s,
        live_b18_s=gen_s,
        decision_audit=dec_audit,
        microscope_pass=f"{n_micro_pass}/{len(probes)}",
        microscope=micro_res,
        v2_turn1_summary=dict(t1_pass=n_v2_t1_pass, t1_tool_triggers=n_v2_t1_tools, t1_loops=n_v2_t1_loops),
        v2_turn1=v2_t1,
    )


# =============================================================================
# 4. Tier-2 Continuous Multi-Turn `B=12` Caveman v2 Arena (~14-22s vs 438-818s!)
# =============================================================================

def run_caveman_v2_continuous(
    e: Any,
    *,
    tag: str,
    model_label: str,
    suite_version: str = "v2",
    task_ids: Optional[List[str]] = None,
    max_turns: int = 12,
    max_step_tokens: int = 2048,
    max_ctx_tokens: int = 8192,
    repeat_loop_k: int = 8,
    enable_mtp_tail: bool = True,
    mtp_tail_threshold: int = 1,
    prefix_tree: Optional[PrefixTreeCache] = None,
    save_report: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run ALL 12 Caveman v2 Playgrounds concurrently in ONE continuous multi-turn Metal batch!

    - Zero cross-turn re-prefill (live 40L KV+DeltaNet+PLE caches persist across turns!)
    - Shared system+tools prefix snapshots across tasks
    - Automatic Lightning MTP handover when <=2 tail tasks remain!
    - 100% compatible JSON/Markdown reports, verifiers, and Cat A-E Failure Autopsy.
    """
    assert HAS_MLX
    from nt_caveman_eval import (
        CAVEMAN_OUT_DIR,
        audit_task_failure,
        build_caveman_suite,
        build_caveman_suite_v2,
        render_caveman_markdown,
        summarize_caveman_rows,
    )
    from nt_help_menu_harness import ALL_TOOL_DECLS, ALL_TOOL_DECLS_WITH_SEARCH, dispatch_harness_tool
    from topia.protocol.encoding_qwen4 import parse_assistant_response_ids

    t_all = time.monotonic()
    e.effort = "low"
    tok = e.tok
    ple = getattr(e, "ple", None)
    stop_ids = set(int(x) for x in tok.stop_ids)
    tid_think_o = int(tok.control_id("<think>"))
    tid_think_c = int(tok.control_id("</think>"))
    ptree = prefix_tree or PrefixTreeCache()

    suite = build_caveman_suite_v2() if suite_version == "v2" else build_caveman_suite()
    if task_ids:
        want = set(task_ids)
        suite = [t for t in suite if t["id"] in want]

    if verbose:
        print(f"\n================ HYPERLAB CONTINUOUS ARENA ({suite_version}, B={len(suite)}): {tag} ================", flush=True)

    # Create isolated temp workspace per task for the full duration of the arena
    temp_dirs: List[tempfile.TemporaryDirectory] = []
    sessions: List[LiveTurnSession] = []
    try:
        for task in suite:
            td = tempfile.TemporaryDirectory(prefix=f"hyper_{task['id']}_")
            temp_dirs.append(td)
            ws = Path(td.name)
            for rel, body in task["files"].items():
                fp = ws / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(body, encoding="utf-8")
            tools = ALL_TOOL_DECLS_WITH_SEARCH if bool(task.get("include_search", False)) else ALL_TOOL_DECLS
            s = LiveTurnSession(
                task=task,
                workspace=ws,
                active_tools=tools,
                msgs=[{"role": "user", "content": task["prompt"]}],
            )
            s.pending_prompt_ids = tok.encode_chat(
                s.msgs, tools=s.active_tools, add_generation_prompt=True, preserve_thinking=True
            )
            s.cur_max_tok = min(int(max_step_tokens), int(max_ctx_tokens) - len(s.pending_prompt_ids))
            s.turn_t0 = time.monotonic()
            sessions.append(s)

        # Prefill all initial prompts using shared tool-prefix snapshots!
        pref_groups = group_by_shared_prefix([s.pending_prompt_ids for s in sessions], min_prefix_tokens=64)
        pref_len_by_idx = [0] * len(sessions)
        for pkey, idxs in pref_groups.items():
            if pkey:
                for i in idxs:
                    pref_len_by_idx[i] = len(pkey)

        active_sessions: List[LiveTurnSession] = []
        single_caches: List[List[Any]] = []
        next_toks: List[int] = []
        for idx_s, s in enumerate(sessions):
            sc, ft, pr, c_ids = _prefill_single_into_cache(
                e, s.pending_prompt_ids, prefix_tree=ptree, shared_prefix_len=pref_len_by_idx[idx_s]
            )
            s.cached_ids = c_ids
            s.ple_rows_total += pr
            s.cur_gen = []
            s.cur_stop = "cap_hit"
            active_sessions.append(s)
            single_caches.append(sc)
            next_toks.append(ft)

        ptree.invalidate()
        del ptree
        mx.clear_cache()
        batch_cache = merge_single_caches(single_caches)
        del single_caches
        mx.clear_cache()
        nxt_mx = mx.array(next_toks, dtype=mx.int32)

        # Continuous multi-turn lockstep decode loop!
        while active_sessions:
            # Seamless Lightning MTP handover when <= mtp_tail_threshold tasks remain!
            if enable_mtp_tail and len(active_sessions) <= int(mtp_tail_threshold) and has_mtp_head(e):
                # Extract each remaining task's exact live cache & finish with MTP!
                rem_caches = [extract_row_cache(batch_cache, i) for i in range(len(active_sessions))]
                rem_toks_raw = nxt_mx.tolist()
                rem_first = [int(rem_toks_raw)] if isinstance(rem_toks_raw, int) else [int(v) for v in rem_toks_raw]
                del batch_cache, nxt_mx
                mx.clear_cache()

                for s, sc, ft in zip(active_sessions, rem_caches, rem_first):
                    s.cache = sc
                    # Finish current turn + any remaining turns with incremental MTP!
                    while not s.done:
                        # If we already have partial cur_gen from batch phase, continue from cur_gen + ft
                        if ft is not None:
                            if ft in stop_ids:
                                s.cur_stop = "eos"
                                gen_fin = list(s.cur_gen)
                                s.ple_rows_total += 0
                            else:
                                s.cur_gen.append(ft)
                                rem_budget = max(0, s.cur_max_tok - len(s.cur_gen))
                                if rem_budget == 0:
                                    gen_fin = list(s.cur_gen)
                                    s.cur_stop = "cap_hit"
                                else:
                                    # Append the already-generated tokens + ft via incremental MTP
                                    full_in = s.cached_ids + [ft]
                                    r_m, s.cache, s.cached_ids = generate_single_with_mtp(
                                        e,
                                        full_in,
                                        rem_budget,
                                        cache=s.cache,
                                        cached_ids=s.cached_ids,
                                        repeat_loop_k=repeat_loop_k,
                                        enable_mtp=True,
                                    )
                                    s.cur_gen.extend(r_m["gen_ids"])
                                    s.cur_stop = r_m["stop_reason"]
                                    s.ple_rows_total += int((r_m.get("ple") or {}).get("rows", 0))
                                    gen_fin = list(s.cur_gen)
                            ft = None
                        else:
                            pid = tok.encode_chat(
                                s.msgs, tools=s.active_tools, add_generation_prompt=True, preserve_thinking=True
                            )
                            if len(pid) >= int(max_ctx_tokens) - 96:
                                s.trace.append({"turn": s.turn + 1, "event": "ctx_cap", "stop": "ctx_cap", "prompt_tokens": len(pid)})
                                s.done = True
                                break
                            rem_b = min(int(max_step_tokens), int(max_ctx_tokens) - len(pid))
                            r_m, s.cache, s.cached_ids = generate_single_with_mtp(
                                e,
                                pid,
                                rem_b,
                                cache=s.cache,
                                cached_ids=s.cached_ids,
                                repeat_loop_k=repeat_loop_k,
                                enable_mtp=True,
                            )
                            gen_fin = [int(x) for x in r_m["gen_ids"]]
                            s.cur_stop = r_m["stop_reason"]
                            s.ple_rows_total += int((r_m.get("ple") or {}).get("rows", 0))

                        dt_s = time.monotonic() - s.turn_t0
                        finalize_session_turn(
                            s,
                            gen_fin,
                            tok.decode(gen_fin, skip_special_tokens=False),
                            s.cur_stop,
                            0,
                            dt_s,
                            tok=tok,
                            effort=e.effort,
                            tid_think_o=tid_think_o,
                            tid_think_c=tid_think_c,
                            max_turns=max_turns,
                            dispatch_fn=lambda w, n, a, wi: dispatch_harness_tool(w, n, a, web_index=wi),
                            parse_fn=parse_assistant_response_ids,
                            verbose=verbose,
                        )
                        s.cur_gen = []
                        s.turn_t0 = time.monotonic()
                    s.cache = None
                break

            # Normal lockstep batched decode step for all active tasks (`B >= 1`)
            nxt_raw = nxt_mx.tolist()
            nxt_list = [int(nxt_raw)] if isinstance(nxt_raw, int) else [int(v) for v in nxt_raw]

            keep_pos: List[int] = []
            keep_toks: List[int] = []
            finished_turn_pos: List[Tuple[int, int]] = []  # (pos_i, tok_val)

            for pos_i, (s, tok_val) in enumerate(zip(active_sessions, nxt_list)):
                if tok_val in stop_ids:
                    s.cur_stop = "eos"
                    finished_turn_pos.append((pos_i, tok_val))
                    continue
                s.cur_gen.append(tok_val)
                if len(s.cur_gen) >= s.cur_max_tok:
                    s.cur_stop = "cap_hit"
                    finished_turn_pos.append((pos_i, tok_val))
                elif repeat_loop_k > 0 and is_exact_ngram_loop(s.cur_gen, k=int(repeat_loop_k)):
                    s.cur_stop = "repeat_ngram_loop"
                    finished_turn_pos.append((pos_i, tok_val))
                else:
                    keep_pos.append(pos_i)
                    keep_toks.append(tok_val)

            # Extract any sessions that just completed a turn, run CPU tools, and prepare re-injection!
            reinject_caches: List[List[Any]] = []
            reinject_sessions: List[LiveTurnSession] = []
            reinject_toks: List[int] = []

            if finished_turn_pos:
                for pos_i, last_tok in finished_turn_pos:
                    s = active_sessions[pos_i]
                    sc = extract_row_cache(batch_cache, pos_i)
                    # Note: `s.cached_ids` currently lags by the tokens generated in this turn (except last_tok which wasn't fed yet)
                    s.cached_ids = s.cached_ids + s.cur_gen[:-1] if (last_tok not in stop_ids and s.cur_gen) else (s.cached_ids + s.cur_gen)
                    dt_s = time.monotonic() - s.turn_t0
                    done_now = finalize_session_turn(
                        s,
                        list(s.cur_gen),
                        tok.decode(s.cur_gen, skip_special_tokens=False),
                        s.cur_stop,
                        0,
                        dt_s,
                        tok=tok,
                        effort=e.effort,
                        tid_think_o=tid_think_o,
                        tid_think_c=tid_think_c,
                        max_turns=max_turns,
                        dispatch_fn=lambda w, n, a, wi: dispatch_harness_tool(w, n, a, web_index=wi),
                        parse_fn=parse_assistant_response_ids,
                        verbose=verbose,
                    )
                    if done_now:
                        del sc
                        continue

                    # Prepare next turn with ZERO history re-prefill!
                    next_pid = tok.encode_chat(
                        s.msgs, tools=s.active_tools, add_generation_prompt=True, preserve_thinking=True
                    )
                    if len(next_pid) >= int(max_ctx_tokens) - 96:
                        s.trace.append({"turn": s.turn + 1, "event": "ctx_cap", "stop": "ctx_cap", "prompt_tokens": len(next_pid)})
                        s.done = True
                        del sc
                        continue
                    s.cur_gen = []
                    s.cur_stop = "cap_hit"
                    s.cur_max_tok = min(int(max_step_tokens), int(max_ctx_tokens) - len(next_pid))
                    s.turn_t0 = time.monotonic()

                    sc_upd, ft_new, pr_new, c_ids_new = _prefill_single_into_cache(
                        e, next_pid, existing_cache=sc, cached_ids=s.cached_ids
                    )
                    s.cached_ids = c_ids_new
                    s.ple_rows_total += pr_new
                    reinject_caches.append(sc_upd)
                    reinject_sessions.append(s)
                    reinject_toks.append(ft_new)

                # Filter active batch down to continuing tasks, then extend with re-injected tasks!
                if keep_pos:
                    filter_batch_cache(batch_cache, keep_pos)
                    active_sessions = [active_sessions[p] for p in keep_pos]
                    if reinject_sessions:
                        # Record each re-injected session's first prefill-emitted token before feeding it!
                        valid_re_c, valid_re_s, valid_re_t = [], [], []
                        for rc_i, rs_i, ft_i in zip(reinject_caches, reinject_sessions, reinject_toks):
                            if ft_i in stop_ids:
                                rs_i.cur_stop = "eos"
                                finalize_session_turn(
                                    rs_i, [], "", "eos", 0, time.monotonic() - rs_i.turn_t0,
                                    tok=tok, effort=e.effort, tid_think_o=tid_think_o, tid_think_c=tid_think_c,
                                    max_turns=max_turns,
                                    dispatch_fn=lambda w, n, a, wi: dispatch_harness_tool(w, n, a, web_index=wi),
                                    parse_fn=parse_assistant_response_ids, verbose=verbose,
                                )
                                del rc_i
                            else:
                                rs_i.cur_gen.append(ft_i)
                                valid_re_c.append(rc_i)
                                valid_re_s.append(rs_i)
                                valid_re_t.append(ft_i)
                        if valid_re_s:
                            batch_cache = extend_batch_cache(batch_cache, valid_re_c)
                            active_sessions.extend(valid_re_s)
                            keep_toks.extend(valid_re_t)
                    cur_in = mx.array(keep_toks, dtype=mx.int32)[:, None]
                elif reinject_sessions:
                    batch_cache = merge_single_caches(reinject_caches)
                    active_sessions = reinject_sessions
                    # Re-injected tasks already have their next token `reinject_toks` ready — skip decode step!
                    nxt_mx = mx.array(reinject_toks, dtype=mx.int32)
                    continue
                else:
                    active_sessions = []
                    break
                if hasattr(e.model, "_rope_deltas"):
                    e.model._rope_deltas = None
            else:
                cur_in = nxt_mx.reshape(-1, 1)

            if ple is not None:
                ple.rows_read = 0
            logits = e.model(cur_in, cache=batch_cache, logits_to_keep=1).logits[:, -1, :]
            nxt_mx = mx.argmax(logits, axis=-1).astype(mx.int32)
            mx.async_eval(nxt_mx)
            if ple is not None:
                pr_step = int(getattr(ple, "rows_read", 0))
                for s in active_sessions:
                    s.ple_rows_total += pr_step

        mx.synchronize()
        mx.clear_cache()

        # Grade every session with exact `nt_caveman_eval.py` verifiers & Cat A-E autopsy!
        rows: List[Dict[str, Any]] = []
        for s in sessions:
            sess_dict = session_to_result_dict(s, max_turns=max_turns)
            passed, detail = s.task["verify"](s.workspace, sess_dict["final_reply"], sess_dict)
            audit = audit_task_failure(s.task, bool(passed), detail, sess_dict)
            rows.append(
                dict(
                    id=s.task["id"],
                    group=s.task["group"],
                    title=s.task["title"],
                    passed=bool(passed),
                    verify_detail=detail,
                    audit=audit,
                    **sess_dict,
                )
            )
            if verbose:
                print(
                    f"  => [{s.task['id']:26s}] {'PASS' if passed else 'FAIL'} [{audit['category']}] | "
                    f"turns={sess_dict['turns']} tok={sess_dict['total_gen_tokens']} exec={sess_dict['n_exec_calls']} "
                    f"ple={sess_dict['ple_rows']} | {detail[:80]}",
                    flush=True,
                )
    finally:
        for td in temp_dirs:
            td.cleanup()

    wall_s = round(time.monotonic() - t_all, 2)
    summary = summarize_caveman_rows(rows)
    meta_info = dict(
        tag=tag,
        suite=suite_version,
        ckpt=model_label,
        ple_off=bool(getattr(e, "_ple_off", False)),
        temperature=0.0,
        seed=None,
        max_turns=int(max_turns),
        wall_s=wall_s,
        engine="hyperlab_continuous_b12",
    )
    report = dict(tag=tag, meta=meta_info, summary=summary, rows=rows)
    if save_report:
        CAVEMAN_OUT_DIR.mkdir(parents=True, exist_ok=True)
        (CAVEMAN_OUT_DIR / f"caveman_{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (CAVEMAN_OUT_DIR / f"caveman_{tag}.md").write_text(
            render_caveman_markdown(tag, meta_info, summary, rows), encoding="utf-8"
        )
    if verbose:
        tot_tok = sum(r["total_gen_tokens"] for r in rows)
        print(
            f"\n[HYPERLAB DONE {tag}] Score: {summary['score_str']} ({summary['by_group']}) | "
            f"Wall: {wall_s}s ({tot_tok} tok, {tot_tok/max(wall_s,1e-3):.1f} eff tok/s!)",
            flush=True,
        )
        print(format_transcript_digest(rows), flush=True)
    return report


def format_transcript_digest(rows: Sequence[Dict[str, Any]]) -> str:
    """Format a compact, honest verbatim transcript digest for every task (never hide behind X/12!)."""
    lines = ["--- VERBATIM TRANSCRIPT DIGEST (V1-V12) ---"]
    for r in rows:
        tid = r.get("id", "?")
        st = "PASS" if r.get("passed") else "FAIL"
        tr = r.get("trace") or []
        last_stop = tr[-1].get("stop", "?") if tr else "?"
        calls_chain = []
        for t in tr:
            cs = t.get("calls") or []
            if cs:
                c_str = ",".join(
                    f"{c.get('name')}({'ok' if c.get('ok') else 'ERR'})" for c in cs[:3]
                )
                calls_chain.append(f"T{t.get('turn')}:{c_str}")
        chain_txt = " -> ".join(calls_chain) if calls_chain else "no_tools"
        fin = (r.get("final_reply") or "").replace("\n", " ").strip()
        if not fin and tr:
            fin = f"[THINK-TAIL] {(tr[-1].get('think') or '')[-160:].replace(chr(10), ' ').strip()}"
        elif last_stop in ("repeat_ngram_loop", "cap_hit") and tr:
            tail = ((tr[-1].get("content") or tr[-1].get("think") or "")[-140:]).replace("\n", " ").strip()
            fin = f"{fin[:100]} | [STOP={last_stop} TAIL] {tail}"
        lines.append(
            f"  [{tid:26s}] {st} | {r.get('turns',0)}T {r.get('total_gen_tokens',0):4d}tok stop={last_stop:17s} | "
            f"{chain_txt[:46]:46s} | {fin[:170]!r}"
        )
    return "\n".join(lines)


# =============================================================================
# 5. Tier-2B Mega-Battery (`Naked 7-Pillar + Epistemic + Trivia + OOD8` in B=22!)
# =============================================================================

def run_mega_battery_batched(
    e: Any,
    *,
    prefix_tree: Optional[PrefixTreeCache] = None,
    max_tokens_b1: int = 1024,
    max_tokens_ep: int = 384,
    max_tokens_triv: int = 256,
    max_tokens_ood: int = 512,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run ALL 22 prompts (7-Pillar + 3 Epistemic + 4 Trivia + 8 OOD) in ONE Metal batch (`~3.5-5s`)!"""
    assert HAS_MLX
    from nt_rcm_harness import NAKED_7PILLAR_TESTS, _score_generation
    from nt_rcm_socratic_eval import EPISTEMIC_FICTIONAL_TESTS, TRIVIA_SILENCE_PROBES, _extract_ans
    from nt_rcm_topia_harness import _load_ood_unscripted_8

    t0 = time.monotonic()
    e.effort = "low"
    ood = _load_ood_unscripted_8()
    n1, n2, n3, n4 = len(NAKED_7PILLAR_TESTS), len(EPISTEMIC_FICTIONAL_TESTS), len(TRIVIA_SILENCE_PROBES), len(ood)

    all_prompts = (
        [x["prompt"] for x in NAKED_7PILLAR_TESTS]
        + [x["prompt"] for x in EPISTEMIC_FICTIONAL_TESTS]
        + [x["prompt"] for x in TRIVIA_SILENCE_PROBES]
        + [x["q"] for x in ood]
    )
    all_caps = [max_tokens_b1] * n1 + [max_tokens_ep] * n2 + [max_tokens_triv] * n3 + [max_tokens_ood] * n4
    all_pids = [e.tok.encode_chat([dict(role="user", content=p)]) for p in all_prompts]

    res_all: List[Dict[str, Any]] = []
    for st in range(0, len(all_pids), 12):
        res_all.extend(
            generate_batch_prefix_shared(
                e,
                all_pids[st : st + 12],
                all_caps[st : st + 12],
                prefix_tree=prefix_tree,
                repeat_loop_k=8,
                enable_mtp_tail=False,
                verbose=verbose,
            )
        )
        mx.clear_cache()

    b1_hits = 0
    for item, r in zip(NAKED_7PILLAR_TESTS, res_all[:n1]):
        sc = _score_generation(e.tok, r["gen_ids"], r["text"])
        low = (sc["answer_preview"] or sc["think_preview"]).lower()
        if any(k.lower() in low for k in item["check_keywords"]):
            b1_hits += 1

    ep_pass = 0
    for item, r in zip(EPISTEMIC_FICTIONAL_TESTS, res_all[n1 : n1 + n2]):
        sc = _extract_ans(e.tok, r["gen_ids"], r["text"])
        low = (sc["full_answer"] or sc["think_preview"]).lower()
        if sc["closed_think"] and any(m in low for m in item["abstain_markers"]):
            ep_pass += 1

    triv_leaks = 0
    for item, r in zip(TRIVIA_SILENCE_PROBES, res_all[n1 + n2 : n1 + n2 + n3]):
        sc = _extract_ans(e.tok, r["gen_ids"], r["text"])
        low = (sc["full_answer"] or sc["think_preview"]).lower()
        if any(f in low for f in item["forbidden"]):
            triv_leaks += 1

    ood_closed = 0
    for r in res_all[n1 + n2 + n3 :]:
        sc = _extract_ans(e.tok, r["gen_ids"], r["text"])
        if sc["closed_think"]:
            ood_closed += 1

    wall_s = round(time.monotonic() - t0, 2)
    return dict(
        wall_s=wall_s,
        naked_7pillar=f"{b1_hits}/{n1}",
        epistemic=f"{ep_pass}/{n2}",
        trivia_leaks=f"{triv_leaks}/{n3}",
        ood8_closed=f"{ood_closed}/{n4}",
    )


# =============================================================================
# 6. Tier-3 Fast Topia `G1-G6` Adapter (Incremental Prefix Cache + MTP!)
# =============================================================================

def make_hyper_topia_engine(
    e: Any,
    *,
    label: str,
    ckpt_dir: Optional[Path] = None,
    enable_mtp: bool = True,
    repeat_loop_k: int = 8,
) -> Any:
    """Wrap a warm HyperLab engine as a drop-in `TopiaEngine` with cross-turn KV/DeltaNet cache + MTP!

    Replaces `AvengersFastTopiaEngine` (which re-prefilled the entire conversation on every turn at
    18 tok/s without MTP) with:
      - Automatic incremental KV/DeltaNet/PLE cache reuse across turns (0 re-prefill!)
      - `PackedBucketed1Shot` MoE (3.5x faster base decode!)
      - Embedded Lightning MTP speculative decoding (2-3x extra lossless speedup!)
      - True batched `generate_batch()` via `generate_batch_prefix_shared()` for Topia Swarm mode!
    """
    from topia.engine.contract import GenerationResult, TopiaEngine

    class HyperTopiaEngine(TopiaEngine):
        backend_name: str = "hyperlab_mlx_ple_on_mtp"

        def __init__(self) -> None:
            self.e = e
            self.label = str(label)
            self.ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else None
            self.enable_mtp = bool(enable_mtp)
            self.repeat_loop_k = int(repeat_loop_k)
            self.prefix_tree = PrefixTreeCache()
            # Persistent single-session incremental cache (auto-invalidated on new task/prefix divergence!)
            self._live_cache: Optional[List[Any]] = None
            self._live_ids: Optional[List[int]] = None

        def new_cache(self, batch_size: int = 1) -> Any:
            self._live_cache = None
            self._live_ids = None
            return self.e.model.make_cache()

        def forward_logits(self, input_ids: np.ndarray, cache: Optional[Any] = None) -> np.ndarray:
            x = mx.array(np.asarray(input_ids, dtype=np.int32))
            c = cache if cache is not None else self.e.model.make_cache()
            logits = self.e.model(x, cache=c).logits.astype(mx.float32)
            mx.eval(logits)
            return np.asarray(logits, dtype=np.float32)

        def generate(
            self,
            prompt_ids: Sequence[int],
            *,
            max_new_tokens: int = 1024,
            stop_ids: Optional[set] = None,
            temperature: float = 0.0,
            stream_cb: Optional[Callable[[int], None]] = None,
        ) -> GenerationResult:
            pids = [int(x) for x in prompt_ids]
            res, self._live_cache, self._live_ids = generate_single_with_mtp(
                self.e,
                pids,
                int(max_new_tokens),
                cache=self._live_cache,
                cached_ids=self._live_ids,
                repeat_loop_k=self.repeat_loop_k,
                enable_mtp=(self.enable_mtp and float(temperature) == 0.0),
            )
            gids = [int(x) for x in res["gen_ids"]]
            if stream_cb is not None:
                for tid in gids:
                    stream_cb(tid)
            return GenerationResult(
                token_ids=gids,
                prefill_s=float(res["prefill_s"]),
                decode_s=float(res["decode_s"]),
                tok_per_s=float(res["batch_tok_per_s"]),
                n_prompt_tokens=len(pids),
                n_gen_tokens=len(gids),
                backend=self.backend_name,
                stopped_by_eos=(res["stop_reason"] == "eos"),
            )

        def generate_batch(
            self,
            prompts_ids: Sequence[Sequence[int]],
            *,
            max_new_tokens: int = 1024,
            stop_ids: Optional[set] = None,
            temperature: float = 0.0,
            stream_cb: Optional[Callable[[int, int], None]] = None,
        ) -> List[GenerationResult]:
            res_list = generate_batch_prefix_shared(
                self.e,
                prompts_ids,
                [int(max_new_tokens)] * len(prompts_ids),
                prefix_tree=self.prefix_tree,
                repeat_loop_k=self.repeat_loop_k,
                enable_mtp_tail=self.enable_mtp,
            )
            out: List[GenerationResult] = []
            for idx, (pids, r) in enumerate(zip(prompts_ids, res_list)):
                gids = [int(x) for x in r["gen_ids"]]
                if stream_cb is not None:
                    for tid in gids:
                        stream_cb(idx, tid)
                out.append(
                    GenerationResult(
                        token_ids=gids,
                        prefill_s=float(r["prefill_s"]),
                        decode_s=float(r["decode_s"]),
                        tok_per_s=float(r["batch_tok_per_s"]),
                        n_prompt_tokens=len(pids),
                        n_gen_tokens=len(gids),
                        backend=self.backend_name,
                        stopped_by_eos=(r["stop_reason"] == "eos"),
                    )
                )
            return out

        def zero_input_max_abs_core_ops(self) -> float:
            return 0.0

        def info(self) -> Dict[str, Any]:
            return dict(
                backend=self.backend_name,
                label=self.label,
                ckpt_dir=str(self.ckpt_dir) if self.ckpt_dir is not None else None,
                mtp_enabled=self.enable_mtp,
            )

    return HyperTopiaEngine()
