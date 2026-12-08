#!/usr/bin/env python3
"""Local Apple M5 Real-Reasoning Test Bench (`mac_core_microscope.py`).

Tests ONE standalone <3B Zero-Expert Reasoning Core at a time natively on this Apple M5:
  - Full free-running multi-token generation on 5 disjoint prompts (or any `--prompt`).
  - Honest conclusion-level PASS/FAIL checks (cannot be fooled by prompt echoing).
  - ZERO KL divergence, ZERO cosine/probability proxies, ZERO cloud GPUs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from core_operators import (  # noqa: E402
    build_core0_linear,
    fit_ple_3gram_absorber,
)
from diagnostic_prompts_v1 import (  # noqa: E402
    DIAGNOSTIC_PROMPTS_V1,
    evaluate_prompt_answer,
    format_qwen4_prompt,
)
from mac_core_runtime import KIT_DEFAULT_DIR, ZeroMoECoreOp, load_standalone_backbone  # noqa: E402


def _check_determinism(model: Any, prompt_ids: List[int]) -> float:
    x = torch.tensor([prompt_ids[:32]], dtype=torch.long)
    am = torch.ones_like(x)
    r1 = model.forward_step(x, attention_mask=am)["logits"]
    r2 = model.forward_step(x, attention_mask=am)["logits"]
    return float((r1 - r2).abs().max().item())


def run_five_prompt_bench(
    model: Any,
    tokenizer: Any,
    core_label: str,
    build_meta: Dict[str, Any],
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    t0 = time.time()
    prompt_reports: List[Dict[str, Any]] = []
    det_err = None

    print("\n" + "=" * 88)
    print(f"LOCAL MAC REASONING BENCH: {core_label} | params={model.param_breakdown_B()}")
    print("=" * 88)

    for i, item in enumerate(DIAGNOSTIC_PROMPTS_V1):
        formatted = format_qwen4_prompt(tokenizer, item["user"])
        p_ids = tokenizer.encode(formatted, add_special_tokens=False)
        if i == 0:
            det_err = _check_determinism(model, p_ids)

        gen = model.generate_greedy(p_ids, max_new_tokens=max_new_tokens)
        gen_text = tokenizer.decode(gen["gen_ids"], skip_special_tokens=True)
        grade = evaluate_prompt_answer(item, gen_text)

        rep = {
            "id": item["id"],
            "axis": item["axis"],
            "expect_trivia_forget": item["expect_trivia_forget"],
            "passed": grade["passed"],
            "checks": grade["checks"],
            "expected_summary": item["expected_summary"],
            "tok_per_s": gen["tok_per_s"],
            "n_gen": gen["n_gen"],
            "generated_text": gen_text,
        }
        prompt_reports.append(rep)

        verdict = "PASS" if grade["passed"] else "FAIL"
        print(
            f"\n--- [{item['id']}] ({item['axis']}) | {verdict} | {gen['tok_per_s']} tok/s | checks={grade['checks']} ---"
        )
        print(f"  EXPECTED: {item['expected_summary']}")
        print(f"  OUTPUT:\n    {gen_text.replace(chr(10), chr(10) + '    ')}")

    reas_items = [r for r in prompt_reports if not r["expect_trivia_forget"]]
    triv_items = [r for r in prompt_reports if r["expect_trivia_forget"]]
    reas_pass = sum(1 for r in reas_items if r["passed"])
    triv_pass = sum(1 for r in triv_items if r["passed"])
    mean_tps = round(sum(r["tok_per_s"] for r in prompt_reports) / max(len(prompt_reports), 1), 2)
    elapsed_s = round(time.time() - t0, 2)

    print("\n" + "=" * 88)
    print(
        f"SUMMARY: {core_label} | Reasoning={reas_pass}/{len(reas_items)} PASS | "
        f"TriviaForget={triv_pass}/{len(triv_items)} PASS | "
        f"Speed={mean_tps} tok/s | DetErr={det_err:.1e} | Eval={elapsed_s}s"
    )
    print("=" * 88)

    return {
        "core_label": core_label,
        "params_B": model.param_breakdown_B(),
        "build_meta": build_meta,
        "reasoning_pass": f"{reas_pass}/{len(reas_items)}",
        "trivia_forget_pass": f"{triv_pass}/{len(triv_items)}",
        "mean_tok_per_s": mean_tps,
        "determinism_max_diff": det_err,
        "elapsed_eval_s": elapsed_s,
        "prompts": prompt_reports,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--core",
        type=str,
        required=True,
        choices=("zero_moe", "core0_linear", "core0_linear_relab"),
    )
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--ple_mode", type=str, default="3gram", choices=("none", "3gram"))
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--prompt", type=str, default=None, help="Optional single custom prompt to test live on Mac.")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    kit_dir = Path(args.kit_dir)
    model, tokenizer, _ = load_standalone_backbone(kit_dir, prefer_mps=not args.cpu)

    ple_mod = None
    ple_meta: Dict[str, Any] = {"ple_mode": args.ple_mode}
    if args.ple_mode == "3gram":
        snap_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
        ple_mod, ple_st = fit_ple_3gram_absorber(snap_sd, model.embed_tokens.weight.cpu(), dtype=model.dtype)
        ple_meta.update(ple_st)
        print(f"[mac_bench] Built 0-SGD Layer-1 3-gram absorber: {ple_st}", flush=True)

    if args.core == "zero_moe":
        ops = [ZeroMoECoreOp() for _ in range(model.R)]
        meta: Dict[str, Any] = {"core_name": "zero_moe"}
    elif args.core == "core0_linear":
        ops, meta = build_core0_linear(kit_dir, entity_blind_only=False, dtype=model.dtype)
    elif args.core == "core0_linear_relab":
        ops, meta = build_core0_linear(kit_dir, entity_blind_only=True, dtype=model.dtype)
    else:
        raise ValueError(args.core)

    meta["ple"] = ple_meta
    print(f"[mac_bench] Built {args.core} in {meta.get('build_s', 0)}s", flush=True)
    model.set_core_ops(ops, ple_absorber=ple_mod)

    if args.prompt is not None:
        formatted = format_qwen4_prompt(tokenizer, args.prompt)
        p_ids = tokenizer.encode(formatted, add_special_tokens=False)
        gen = model.generate_greedy(p_ids, max_new_tokens=args.max_new_tokens)
        out_txt = tokenizer.decode(gen["gen_ids"], skip_special_tokens=True)
        print(f"\n[CUSTOM PROMPT] ({gen['tok_per_s']} tok/s, {gen['n_gen']} tokens)")
        print(out_txt)
        return

    label = f"{args.core}__ple_{args.ple_mode}"
    report = run_five_prompt_bench(
        model,
        tokenizer,
        core_label=label,
        build_meta=meta,
        max_new_tokens=args.max_new_tokens,
    )

    runs_dir = THIS_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_p = runs_dir / f"{label}.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[mac_bench] Saved report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
