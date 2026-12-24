#!/usr/bin/env python3
"""Colab GPU Quantized `oQ3e-mtp` Generator for 8-Pillar Ultra-Diverse UoI Corpus (`build_diverse8_gpu.py`).

Generates ALL 128 diverse 8-pillar traces (`16/pillar`, ZERO anti-traces, ZERO eval overlap):
  - Pillars 1-7 (`112` single-turn prompts, including 16 real programming/formal languages in P7)
    in ONE batched pass (`B=32`, `effort="low"`, `max_new_tokens=2048`, `PLE=ON`).
  - Pillar 8 (`16` radically diverse multi-schema mock tools) in lockstep batched multi-turn
    execution (up to 6 turns, native Qwen4 `<tool_call>` -> `role="tool"` -> `EOS`).

Keeps strictly complete-to-EOS trails (`</think>` + `<|im_end|>`, plus `>= 1` valid `<tool_call>`
for Pillar 8) and saves a single clean JSON `diverse_8pillar_v1.json`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
DECOMP_DIR = THIS_DIR.parent
LAB_DIR = DECOMP_DIR.parent
US_DIR = LAB_DIR / "unified_smooth_lab"
for _p in (THIS_DIR, DECOMP_DIR, US_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nt_pillar8_diverse import (
    EVAL_OVERLAP_RE,
    PILLARS_1_TO_7,
    audit_diverse8_corpus,
    exec_diverse_p8_tool,
    make_pillar8_diverse_tasks,
)


def _encode_chat(tok, messages: List[Dict[str, Any]], tools: Any = None, effort: str = "low") -> List[int]:
    from qwen4_protocol_and_graders import encode_qwen4_chat_ids
    return encode_qwen4_chat_ids(tok, messages, tools=tools, reasoning_effort=effort)


def _decode_ids(tok, ids: Sequence[int]) -> str:
    try:
        return tok.decode(list(ids), skip_special_tokens=False)
    except TypeError:
        return tok.decode(list(ids))


def _parse_p8_tool_call(text: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Extract Qwen4 `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` calls."""
    calls: List[Tuple[str, Dict[str, Any]]] = []
    for blk in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.DOTALL):
        fn_m = re.search(r"<function=([^>\s]+)>", blk)
        if not fn_m:
            continue
        fn_name = fn_m.group(1).strip()
        params: Dict[str, Any] = {}
        for k, v in re.findall(r"<parameter=([^>\s]+)>(.*?)</parameter>", blk, re.DOTALL):
            params[k.strip()] = v.strip()
        calls.append((fn_name, params))
    return calls


def generate_diverse8_bank(
    engine,
    out_path: Path,
    *,
    ple_mode: str = "on",
    max_new_tokens: int = 1536,
    batch_size: int = 16,
    only_pillars: Sequence[str] | None = None,
) -> Path:
    t0 = time.time()
    audit_diverse8_corpus()
    tok = engine.tokenizer
    want = set(only_pillars) if only_pillars else None

    tid_th_o = 248068  # <think>
    tid_th_c = 248069  # </think>
    tid_tc_o = 248058  # <tool_call>
    tid_tc_c = 248059  # </tool_call>
    stop_ids = (248044, 248046)
    stop_set = set(stop_ids)

    # 1. Pillars 1-7 (filtered if only_pillars set)
    single_meta: List[Tuple[str, str, str]] = []
    for p_name, items in PILLARS_1_TO_7:
        if want is not None and p_name not in want:
            continue
        for idx_i, pr in enumerate(items):
            single_meta.append((f"{p_name}_{idx_i:02d}", p_name, pr))

    bright_rows: List[Dict[str, Any]] = []
    if single_meta:
        single_pids = [_encode_chat(tok, [dict(role="user", content=pr)], effort="low") for (_, _, pr) in single_meta]
        print(f"\n[Diverse8 1/2] Generating {len(single_pids)} single-turn trails (B={batch_size}, max_new={max_new_tokens})...", flush=True)
        t1 = time.time()
        single_outs = engine.generate_batched(
            single_pids, ple_mode=ple_mode, max_new_tokens=max_new_tokens, stop_ids=stop_ids, batch_size=batch_size
        )
        dropped_single = 0
        for (tid, kind, pr), pid, out in zip(single_meta, single_pids, single_outs):
            full_ids = list(pid) + list(out["gen_ids"])
            ends_eos = out["stop_reason"] == "eos" and len(out["gen_ids"]) > 0 and out["gen_ids"][-1] in stop_set
            has_think_close = (tid_th_c in out["gen_ids"]) and (tid_th_o in full_ids)
            if not (ends_eos and has_think_close):
                dropped_single += 1
                continue
            bright_rows.append(
                dict(
                    id=tid,
                    kind=kind,
                    ids=full_ids,
                    prompt_len=len(pid),
                    n_tokens=len(full_ids),
                    n_think_close=out["gen_ids"].count(tid_th_c),
                    n_tool_open=0,
                    n_tool_close=0,
                    ends_eos=True,
                    finished_clean=True,
                )
            )
        by_k: Dict[str, int] = {}
        for r in bright_rows:
            by_k[r["kind"]] = by_k.get(r["kind"], 0) + 1
        print(
            f"  Done in {time.time()-t1:.1f}s: kept {len(bright_rows)}/{len(single_pids)} complete-to-EOS "
            f"(dropped={dropped_single}) | {by_k}",
            flush=True,
        )

    # 2. Pillar 8 (16 radically diverse multi-schema native `<tool_call>` tasks)
    p8_kept: List[Dict[str, Any]] = []
    if want is None or "p8_tool_calling_multischema" in want:
        import gc as _gc
        import torch as _torch
        _gc.collect()
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
        p8_tasks = make_pillar8_diverse_tasks()
        p8_bs = min(8, batch_size)
        print(f"\n[Diverse8 2/2] Generating {len(p8_tasks)} Pillar-8 Multi-Schema Tool trails (B={p8_bs})...", flush=True)
        t2 = time.time()
        p8_states = [json.loads(json.dumps(t["state"])) for t in p8_tasks]
        sys_msg = (
            "You have access to the declared tool(s). Use tool calls whenever you need exact "
            "computation, inspection, or verification. After receiving tool results, verify and give a concise final answer."
        )
        p8_msgs = [[dict(role="system", content=sys_msg), dict(role="user", content=t["prompt"])] for t in p8_tasks]
        p8_active = list(range(len(p8_tasks)))
        p8_done: Dict[int, Dict[str, Any]] = {}
        p8_ok_calls = [0] * len(p8_tasks)
        p8_tot_calls = [0] * len(p8_tasks)

        for turn in range(6):
            if not p8_active:
                break
            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
            turn_pids = [
                _encode_chat(tok, p8_msgs[idx], tools=p8_tasks[idx]["tools"], effort="low")
                for idx in p8_active
            ]
            outs = engine.generate_batched(
                turn_pids, ple_mode=ple_mode, max_new_tokens=768, stop_ids=stop_ids, batch_size=min(p8_bs, len(turn_pids))
            )
            next_active = []
            for idx, pid, out in zip(p8_active, turn_pids, outs):
                gen_ids = out["gen_ids"]
                gen_txt = _decode_ids(tok, gen_ids)
                clean_txt = gen_txt.replace("<|im_end|>", "").replace("<|endoftext|>", "")
                p8_msgs[idx].append(dict(role="assistant", content=clean_txt))
                calls = _parse_p8_tool_call(clean_txt)
                if calls and turn < 5:
                    for fn_name, params in calls:
                        obs = exec_diverse_p8_tool(p8_tasks[idx], p8_states[idx], fn_name, params)
                        p8_tot_calls[idx] += 1
                        if not str(obs).startswith("ERROR:"):
                            p8_ok_calls[idx] += 1
                        p8_msgs[idx].append(dict(role="tool", name=fn_name, content=str(obs)))
                    next_active.append(idx)
                else:
                    full_ids = list(pid) + list(gen_ids)
                    ends_eos = out["stop_reason"] == "eos" and len(gen_ids) > 0 and gen_ids[-1] in stop_set
                    p8_done[idx] = dict(
                        id=p8_tasks[idx]["id"],
                        kind="p8_tool_calling_multischema",
                        tool_name=p8_tasks[idx]["tool_name"],
                        ids=full_ids,
                        n_tokens=len(full_ids),
                        n_think_close=full_ids.count(tid_th_c),
                        n_tool_open=full_ids.count(tid_tc_o),
                        n_tool_close=full_ids.count(tid_tc_c),
                        n_tot_calls=p8_tot_calls[idx],
                        n_ok_calls=p8_ok_calls[idx],
                        ends_eos=ends_eos,
                        finished_clean=bool(
                            ends_eos
                            and full_ids.count(tid_tc_o) >= 1
                            and full_ids.count(tid_th_o) >= 1
                            and full_ids.count(tid_th_c) >= 1
                        ),
                    )
            p8_active = next_active

        p8_kept = [r for r in p8_done.values() if r["finished_clean"]]
        print(
            f"  Done in {time.time()-t2:.1f}s: kept {len(p8_kept)}/{len(p8_tasks)} clean multi-schema tool trails "
            f"(total_calls={sum(r['n_tot_calls'] for r in p8_kept)}, ok_calls={sum(r['n_ok_calls'] for r in p8_kept)})!",
            flush=True,
        )

    all_bright = bright_rows + p8_kept
    # Final post-gen leakage check on every generated trail
    for r in all_bright:
        txt = _decode_ids(tok, r["ids"])
        m = EVAL_OVERLAP_RE.search(txt)
        if m:
            raise AssertionError(f"Post-gen eval leak '{m.group(0)}' in {r['id']}!")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        tag="diverse_8pillar_v1",
        ple_mode=ple_mode,
        n_bright=len(all_bright),
        n_antidye=0,
        bright_tokens=sum(r["n_tokens"] for r in all_bright),
        bright_by_kind={k: sum(1 for r in all_bright if r["kind"] == k) for k in sorted({r["kind"] for r in all_bright})},
        total_tool_calls=sum(r["n_tool_open"] for r in p8_kept),
        build_s=round(time.time() - t0, 2),
        bright_trails=all_bright,
    )
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"\n[DIVERSE 8-PILLAR BANK SAVED] {out_path}\n"
        f"  Bright={payload['n_bright']} trails ({payload['bright_tokens']:,} toks, 0 anti-traces, {payload['total_tool_calls']} tool calls)\n"
        f"  Wall={payload['build_s']}s | By pillar: {payload['bright_by_kind']}",
        flush=True,
    )
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--model-dir", type=str, default="/content/oQ3e-mtp")
    ap.add_argument("--out", type=str, default="/content/tree_gpu_out/diverse_8pillar_v1.json")
    ap.add_argument("--ple-mode", type=str, default="on", choices=["on", "sple128", "off"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--pillars", type=str, default="")
    args = ap.parse_args()
    if args.audit_only:
        audit_diverse8_corpus()
    else:
        from qwen4_quant_cuda import Qwen4QuantCUDA
        only_p = [x.strip() for x in args.pillars.split(",") if x.strip()] or None
        eng = Qwen4QuantCUDA(Path(args.model_dir))
        generate_diverse8_bank(
            eng,
            Path(args.out),
            ple_mode=args.ple_mode,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            only_pillars=only_p,
        )
