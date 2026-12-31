"""Smorgasbord Studio Runner (`run.py`): Bounded, Resumable, 1-GPU-Process-at-a-Time Orchestrator.

Usage (on Mac Studio via `studio_ctl.sh run` or direct ssh):
  python -Bu -m hyperlab.smorgasbord.run audit
  python -Bu -m hyperlab.smorgasbord.run harvest <bank1,bank2,...>
  python -Bu -m hyperlab.smorgasbord.run score <bank1,bank2,...> [--k 16]
  python -Bu -m hyperlab.smorgasbord.run eval-parent <suite1,suite2,...>
  python -Bu -m hyperlab.smorgasbord.run run-model <spec_json_or_preset>
  python -Bu -m hyperlab.smorgasbord.run jev-parent <task1,task2,...>
  python -Bu -m hyperlab.smorgasbord.run jev-arm --name ... --bank ... --keep-pct 0.5 ...
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .. import VAULT_ROOT
from .._mlx_compat import HAS_MLX
from . import ACCORDION_PRESETS, SMORG_OUT
from .algebra import combine_scores
from .audit import audit_donor_eval_overlap
from .donors_catalog import JEV_BANKS, all_donor_banks, get_donor_prompts
from .eval_suites import (
    JEV_CHOICES,
    all_heldout_eval_items,
    get_specialist_eval_suite,
    grade_specialist_row,
)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _load_base_vault_scores() -> np.ndarray:
    from ..studio_cache import ensure_compact_hot_vault

    vault = ensure_compact_hot_vault(VAULT_ROOT / "vault_69babafcc456")
    return np.asarray(vault.score_energy_40, dtype=np.float32)


def _select_complete_traces(rows: Sequence[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    good = [
        r
        for r in rows
        if r.get("stop_reason") == "eos"
        and "</think>" in r.get("text", "")
        and r["text"].split("</think>")[-1].split("<|im_end|>")[0].strip()
    ]
    if len(good) < k:
        # Fallback 1: closed </think> with nonempty final body (e.g. rich long essays hitting cap)
        extra1 = [
            r
            for r in rows
            if r not in good
            and "</think>" in r.get("text", "")
            and r["text"].split("</think>")[-1].split("<|im_end|>")[0].strip()
        ]
        good.extend(extra1)
    if len(good) < k:
        # Fallback 2: any nonempty trace with >= 64 generated tokens
        extra2 = [
            r
            for r in rows
            if r not in good and len(r.get("gen_ids", [])) >= 64
        ]
        good.extend(extra2)
    assert len(good) >= k, f"Only {len(good)} usable traces found, need {k}"
    return good[:k]


def _generate_rows_mlx(
    e: Any,
    rows: Sequence[Dict[str, Any]],
    out_path: Path,
    *,
    batch: int = 24,
    max_tokens: int = 1024,
    effort: str = "low",
) -> List[Dict[str, Any]]:
    from ..hyper_arena import generate_batch_prefix_shared

    if out_path.exists():
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        if [r["prompt"] for r in cached] == [r["prompt"] for r in rows]:
            print(f"[CacheHit] {out_path.name} ({len(cached)} rows)", flush=True)
            return cached

    e.effort = effort
    results: List[Dict[str, Any]] = []
    for st in range(0, len(rows), batch):
        sub = rows[st : st + batch]
        pids = [
            e.tok.encode_chat([dict(role="user", content=r["prompt"])], tools=None, add_generation_prompt=True)
            for r in sub
        ]
        outs = generate_batch_prefix_shared(
            e,
            pids,
            [int(max_tokens)] * len(sub),
            repeat_loop_k=8,
            enable_mtp_tail=True,
            verbose=True,
        )
        for pid, r, o in zip(pids, sub, outs):
            results.append({**r, "prompt_ids": list(map(int, pid)), **o})
    _save_json(out_path, results)
    print(f"[Saved] {out_path.name} ({len(results)} rows)", flush=True)
    return results


def _format_suite_score(summary: Dict[str, Any]) -> str:
    total = summary["total"]
    return f"{summary['passed']}/{total} ({summary['pct']}%) raw, strict={summary['strict_passed']}/{total}"


def _grade_and_summarize_suite(suite_name: str, outputs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    suite = get_specialist_eval_suite(suite_name)
    by_id = {it["id"]: it for it in suite}
    graded = []
    n_pass = 0
    for row in outputs:
        it = by_id[row["id"]]
        g = grade_specialist_row(suite_name, it, row, strict=False)
        n_pass += int(bool(g["passed"]))
        graded.append({"id": row["id"], "stop_reason": row.get("stop_reason"), **g})
    return {
        "suite": suite_name,
        "passed": n_pass,  # Keep the legacy raw count and percentage.
        "raw_passed": n_pass,
        "strict_passed": sum(g["strict_passed"] for g in graded),
        "total": len(graded),
        "pct": round(100.0 * n_pass / max(len(graded), 1), 1),
        "items": graded,
    }


def _load_score_tensor(bank_spec: str, law: str = "pullback") -> np.ndarray:
    """Load `(40, 256, 512)` score tensor for a bank (or `base` for the 179-trace vault)."""
    if bank_spec == "base":
        return _load_base_vault_scores()
    sdir = SMORG_OUT / "scores" / bank_spec
    fname = {
        "pullback": "score_pullback_40.npy",
        "loudness": "score_loudness_40.npy",
        "l2": "score_l2_40.npy",
        "decision": "score_decision_40.npy",
    }[law]
    p = sdir / fname
    if not p.exists():
        raise FileNotFoundError(f"Missing score file: {p}")
    return np.load(p)


def parse_recipe(recipe: str, law: str = "pullback") -> np.ndarray:
    """Parse programmable neuron algebra strings like:
      - `base:1.0+math:2.0`
      - `math:1.0`  (100% pure donor, zero base!)
      - `creative:1.0+base:0.25-slop:0.75` (negative programming!)
    """
    terms = []
    s = recipe.replace(" ", "")
    # Split preserving leading +/- sign
    tokens: List[str] = []
    cur = ""
    for ch in s:
        if ch in "+-" and cur:
            tokens.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        tokens.append(cur)

    for tok in tokens:
        sign = -1.0 if tok.startswith("-") else 1.0
        body = tok.lstrip("+-")
        if ":" in body:
            bname, w_str = body.split(":", 1)
            w = sign * float(w_str)
        else:
            bname, w = body, sign * 1.0
        # Allow optional `@law` override per term, e.g. `jev_shell@decision:1.0`
        t_law = law
        if "@" in bname:
            bname, t_law = bname.split("@", 1)
        arr = _load_score_tensor(bname, law="pullback" if bname == "base" else t_law)
        terms.append((arr, w))
    return combine_scores(terms, norm_mode="l1", clamp_zero=True)


def cmd_audit() -> None:
    donors: Dict[str, List[str]] = {}
    for bank in all_donor_banks():
        if bank in JEV_BANKS:
            donors[bank] = [txt for txt, _ in JEV_BANKS[bank]]
        else:
            donors[bank] = [r["prompt"] for r in get_donor_prompts(bank)]
    eval_items = all_heldout_eval_items()
    res = audit_donor_eval_overlap(donors, eval_items)
    _save_json(SMORG_OUT / "audit.json", res)
    print(json.dumps(res, indent=2))
    assert res["ok"], f"Overlap audit failed with {res['n_collisions']} collisions!"


def cmd_harvest(banks: Sequence[str], max_tokens: int = 1024, batch: int = 24) -> None:
    from ..hardware_profile import apply_metal_profile
    from ..hyper_daemon import load_hyper_engine

    apply_metal_profile(verbose=True)
    e, _, _ = load_hyper_engine(enable_mtp=True)
    for bank in banks:
        rows = get_donor_prompts(bank)
        mt = 512 if bank in JEV_BANKS else max_tokens
        _generate_rows_mlx(e, rows, SMORG_OUT / "donors" / f"donor_{bank}.json", batch=batch, max_tokens=mt)


def cmd_score(
    banks: Sequence[str],
    *,
    k: int = 16,
    pos_per_trace: int = 512,
    tag_suffix: str = "",
    save_acts: bool = True,
    include_prompt: bool = False,
) -> None:
    from ..hardware_profile import apply_metal_profile
    from ..hyper_daemon import load_hyper_engine
    from .jev_eval import resolve_choice_token_ids
    from .scoring import capture_multilaw_scores

    apply_metal_profile(verbose=True)
    e, _, _ = load_hyper_engine(enable_mtp=False)

    for bank in banks:
        tag = f"{bank}{tag_suffix}"
        out_dir = SMORG_OUT / "scores" / tag
        if (out_dir / "meta.json").exists():
            m = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            if m.get("complete") and (not save_acts or (out_dir / "L39.npz").exists()):
                print(f"[CacheHit] scores/{tag}", flush=True)
                continue

        donor_path = SMORG_OUT / "donors" / f"donor_{bank}.json"
        rows = _select_complete_traces(json.loads(donor_path.read_text(encoding="utf-8")), k)
        seqs = [r["prompt_ids"] + r["gen_ids"] for r in rows]
        sizes = np.array([len(r["gen_ids"]) for r in rows], dtype=np.int64)
        # Keep every trace's response positions evenly sampled up to pos_per_trace
        counts = np.minimum(int(pos_per_trace), sizes)
        masks = []
        for r, seq, n in zip(rows, seqs, counts):
            vm = np.zeros(len(seq), dtype=bool)
            if include_prompt:
                # Score BOTH the entire prompt AND the decision/response tokens (crucial for 1-pass Jev!)
                n_use = min(len(seq), max(int(pos_per_trace), len(r["prompt_ids"])))
                vm[np.linspace(0, len(seq) - 1, n_use, dtype=int)] = True
            else:
                p_len = len(r["prompt_ids"])
                n_use = max(1, int(n))
                vm[np.linspace(p_len, len(seq) - 1, n_use, dtype=int)] = True
            masks.append(vm)
        order = np.argsort(sizes)
        choice_ids = resolve_choice_token_ids(e.tok, JEV_CHOICES[bank]) if bank in JEV_BANKS else None
        meta = dict(
            bank=bank,
            tag=tag,
            k=k,
            total_positions=int(sum(m.sum() for m in masks)),
            ids=[rows[i]["id"] for i in order],
        )
        capture_multilaw_scores(
            e,
            [seqs[i] for i in order],
            [masks[i] for i in order],
            out_dir,
            meta,
            choice_token_ids=choice_ids,
            save_layer_acts=save_acts,
            batch_size=4,
        )


def cmd_eval_parent(suites: Sequence[str], max_tokens: int = 1024) -> None:
    from ..hardware_profile import apply_metal_profile
    from ..hyper_daemon import load_hyper_engine
    from .jev_eval import evaluate_jev_task_mlx

    apply_metal_profile(verbose=True)
    e, _, _ = load_hyper_engine(enable_mtp=True)

    for s in suites:
        if s in JEV_CHOICES:
            out_p = SMORG_OUT / "jev" / f"parent__{s}.json"
            if out_p.exists():
                print(f"[CacheHit] {out_p.name}", flush=True)
                continue
            res = evaluate_jev_task_mlx(e, s)
            _save_json(out_p, res)
            print(f"[JEV parent/{s}] {res['metrics']}", flush=True)
        else:
            out_p = SMORG_OUT / "evals" / f"parent__{s}.json"
            rows = get_specialist_eval_suite(s)
            outs = _generate_rows_mlx(e, rows, out_p, batch=24, max_tokens=max_tokens)
            summary = _grade_and_summarize_suite(s, outs)
            _save_json(SMORG_OUT / "grades" / f"parent__{s}.json", summary)
            print(f"[PARENT {s}] {_format_suite_score(summary)}", flush=True)


def cmd_run_arm(args: argparse.Namespace) -> None:
    from ..hardware_profile import apply_metal_profile
    from ..hyper_daemon import load_hyper_engine
    from .builder import build_accordion_model, restore_parent_mlps
    from .jev_eval import evaluate_jev_task_mlx

    apply_metal_profile(verbose=True)
    e, parent, _ = load_hyper_engine(enable_mtp=True)

    preset = ACCORDION_PRESETS[args.preset]
    total_keep = int(args.total_keep) if args.total_keep is not None else preset.total_keep_ch
    floor = int(args.floor) if args.floor is not None else preset.floor
    layer_mode = args.layer_mode or preset.layer_mode
    gs = int(args.group_size) if args.group_size is not None else preset.group_size
    bits = int(args.bits) if args.bits is not None else preset.bits

    if total_keep == 0:
        scores_40 = np.zeros((40, 256, 512), dtype=np.float32)
    else:
        scores_40 = parse_recipe(args.recipe, law=args.law)

    donor_dir = (SMORG_OUT / "scores" / args.donor_fit_bank) if args.donor_fit_bank else None
    _, budget = build_accordion_model(
        e,
        parent,
        name=args.name,
        scores_40=scores_40,
        total_keep_ch=total_keep,
        out_dir=SMORG_OUT,
        layer_mode=layer_mode,
        floor=floor,
        fit_mode=args.fit_mode,
        donor_acts_dir=donor_dir,
        down_refit_alpha=args.alpha,
        bits=bits,
        group_size=gs,
        rng_seed=args.rng_seed,
        persist_ckpt=args.persist,
        install_inplace=True,
        base_fit_cache_root=SMORG_OUT.parent / "trace_study_v1" / "fit_cache",
    )
    print(f"[BUILT {args.name}] total_B={budget['total_B']} keep={budget['keep_pct']}% del={budget['deleted_pct']}% build_s={budget['build_s']}", flush=True)

    suites = [x.strip() for x in args.suites.split(",") if x.strip()]
    for s in suites:
        if s in JEV_CHOICES:
            res = evaluate_jev_task_mlx(e, s)
            res["build"] = budget
            _save_json(SMORG_OUT / "jev" / f"{args.name}__{s}.json", res)
            print(f"[JEV {args.name}/{s}] {res['metrics']}", flush=True)
        elif s == "super_arena":
            from ..hyper_arena import run_unified_eval_super_arena
            from ..trace_study.arena_tools import isolated_tools

            with isolated_tools():
                res = run_unified_eval_super_arena(
                    e,
                    tag=f"smorg_{args.name}",
                    model_label=args.name,
                    enable_mtp_tail=True,
                    verbose=True,
                )
            _save_json(SMORG_OUT / "arena" / f"{args.name}__super_arena.json", res)
        elif s == "python_21":
            from ..trace_study.run import suite as ts_suite

            rows = [dict(id=r["id"], prompt=r["prompt"]) for r in ts_suite() if r["skill"] == "python"]
            _generate_rows_mlx(e, rows, SMORG_OUT / "evals" / f"{args.name}__python_21.json", batch=24, max_tokens=args.max_tokens)
        else:
            rows = get_specialist_eval_suite(s)
            outs = _generate_rows_mlx(
                e, rows, SMORG_OUT / "evals" / f"{args.name}__{s}.json", batch=24, max_tokens=args.max_tokens
            )
            summary = _grade_and_summarize_suite(s, outs)
            summary["build"] = budget
            _save_json(SMORG_OUT / "grades" / f"{args.name}__{s}.json", summary)
            print(f"[EVAL {args.name}/{s}] {_format_suite_score(summary)}", flush=True)

    restore_parent_mlps(e.model, parent)


def main() -> None:
    p = argparse.ArgumentParser(description="Accordion Smorgasbord Runner")
    p.add_argument("--timeout", type=int, default=295, help="Hard per-stage wall-clock cap (s)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("audit")

    p_h = sub.add_parser("harvest")
    p_h.add_argument("banks", help="Comma-separated donor bank names")
    p_h.add_argument("--max-tokens", type=int, default=1024)
    p_h.add_argument("--batch", type=int, default=24)

    p_s = sub.add_parser("score")
    p_s.add_argument("banks", help="Comma-separated donor bank names")
    p_s.add_argument("--k", type=int, default=16)
    p_s.add_argument("--pos-per-trace", type=int, default=512)
    p_s.add_argument("--tag-suffix", type=str, default="")
    p_s.add_argument("--no-acts", action="store_true")
    p_s.add_argument("--include-prompt", action="store_true")

    p_ep = sub.add_parser("eval-parent")
    p_ep.add_argument("suites", help="Comma-separated suite or Jev task names")
    p_ep.add_argument("--max-tokens", type=int, default=1024)

    p_a = sub.add_parser("arm")
    p_a.add_argument("--name", required=True)
    p_a.add_argument("--preset", choices=sorted(ACCORDION_PRESETS.keys()), default="6b")
    p_a.add_argument("--recipe", default="base:1.0")
    p_a.add_argument("--law", choices=["pullback", "loudness", "l2", "decision"], default="pullback")
    p_a.add_argument("--fit-mode", choices=["base", "donor", "raw", "zero"], default="base")
    p_a.add_argument("--donor-fit-bank", default=None)
    p_a.add_argument("--layer-mode", choices=["flat", "adaptive_pow"], default=None)
    p_a.add_argument("--floor", type=int, default=None)
    p_a.add_argument("--total-keep", type=int, default=None)
    p_a.add_argument("--bits", type=int, default=None)
    p_a.add_argument("--group-size", type=int, default=None)
    p_a.add_argument("--alpha", type=float, default=5.0)
    p_a.add_argument("--rng-seed", type=int, default=None)
    p_a.add_argument("--persist", action="store_true")
    p_a.add_argument("--suites", required=True, help="Comma-separated suites/jev tasks to run")
    p_a.add_argument("--max-tokens", type=int, default=1024)

    args = p.parse_args()
    if args.cmd != "audit" and args.timeout > 0:
        signal.alarm(int(args.timeout))

    t0 = time.monotonic()
    if args.cmd == "audit":
        cmd_audit()
    elif args.cmd == "harvest":
        cmd_harvest([x.strip() for x in args.banks.split(",") if x.strip()], args.max_tokens, args.batch)
    elif args.cmd == "score":
        cmd_score(
            [x.strip() for x in args.banks.split(",") if x.strip()],
            k=args.k,
            pos_per_trace=args.pos_per_trace,
            tag_suffix=args.tag_suffix,
            save_acts=(not args.no_acts),
            include_prompt=args.include_prompt,
        )
    elif args.cmd == "eval-parent":
        cmd_eval_parent([x.strip() for x in args.suites.split(",") if x.strip()], args.max_tokens)
    elif args.cmd == "arm":
        cmd_run_arm(args)
    print(f"DONE {args.cmd} in {time.monotonic() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
