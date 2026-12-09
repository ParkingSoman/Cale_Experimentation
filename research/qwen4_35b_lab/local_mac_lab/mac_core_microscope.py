#!/usr/bin/env python3
"""Local Apple M5 Real-Reasoning Test Bench & Live Conversation Harness (`mac_core_microscope.py`).

Tests ONE standalone <3B-feel Zero-Expert Reasoning Core at a time natively on Apple M5:
  - Full free-running multi-token generation on 5 disjoint prompts (or `--prompt` / `--chat_json`).
  - Honest conclusion-level PASS/FAIL checks (cannot be fooled by prompt echoing).
  - Supports dynamic multi-turn conversations (`--chat_json`) to directly probe reasoning!
  - ZERO KL divergence, ZERO cosine/probability proxies, ZERO cloud GPUs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from core_operators import (  # noqa: E402
    build_core0_linear,
    build_core05_spectral_spine,
    build_core1_bilinear,
    build_core2_tucker_hyper,
    fit_manifold_transport,
    fit_ple_3gram_absorber,
    fit_ple_stream_absorber,
)
from diagnostic_prompts_v1 import (  # noqa: E402
    DIAGNOSTIC_PROMPTS_V1,
    evaluate_prompt_answer,
    format_qwen4_prompt,
)
from mac_core_runtime import (  # noqa: E402
    KIT_DEFAULT_DIR,
    ZeroMoECoreOp,
    format_qwen4_chat,
    load_standalone_backbone,
)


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
    adaptive_loops: int = 0,
    margin_thresh: float = 1.5,
    context_contrast_alpha: float = 0.0,
    oracle_ple_ref: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    prompt_reports: List[Dict[str, Any]] = []
    det_err = None

    print("\n" + "=" * 88)
    print(
        f"LOCAL MAC REASONING BENCH: {core_label} | loops={adaptive_loops} "
        f"| contrast={context_contrast_alpha} | params={model.param_breakdown_B()}"
    )
    print("=" * 88)

    for i, item in enumerate(DIAGNOSTIC_PROMPTS_V1):
        formatted = format_qwen4_prompt(tokenizer, item["user"])
        p_ids = tokenizer.encode(formatted, add_special_tokens=False)
        if i == 0:
            det_err = _check_determinism(model, p_ids)

        or_ple = None
        if oracle_ple_ref is not None:
            p_len = oracle_ple_ref["prompt_lens"][i]
            or_ple = oracle_ple_ref["ple_l1_diag_delta"][i : i + 1, :p_len]

        gen = model.generate_greedy(
            p_ids,
            max_new_tokens=max_new_tokens,
            oracle_ple_prompt_delta=or_ple,
            adaptive_loops=adaptive_loops,
            margin_thresh=margin_thresh,
            context_contrast_alpha=context_contrast_alpha,
        )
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
            "n_looped_tokens": gen["n_looped_tokens"],
            "generated_text": gen_text,
        }
        prompt_reports.append(rep)

        verdict = "PASS" if grade["passed"] else "FAIL"
        print(
            f"\n--- [{item['id']}] ({item['axis']}) | {verdict} | {gen['tok_per_s']} tok/s "
            f"| looped={gen['n_looped_tokens']}/{gen['n_gen']} | checks={grade['checks']} ---"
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
        "adaptive_loops": adaptive_loops,
        "context_contrast_alpha": context_contrast_alpha,
        "reasoning_pass": f"{reas_pass}/{len(reas_items)}",
        "trivia_forget_pass": f"{triv_pass}/{len(triv_items)}",
        "mean_tok_per_s": mean_tps,
        "determinism_max_diff": det_err,
        "elapsed_eval_s": elapsed_s,
        "prompts": prompt_reports,
    }


def run_multi_turn_chat(
    model: Any,
    tokenizer: Any,
    user_turns: List[str],
    max_new_tokens: int = 160,
    adaptive_loops: int = 0,
    margin_thresh: float = 1.5,
    context_contrast_alpha: float = 0.0,
) -> List[Dict[str, str]]:
    """Run a live multi-turn conversation with the Reasoning Core and print every exchange."""
    messages: List[Dict[str, str]] = []
    print("\n" + "=" * 88)
    print("LIVE MULTI-TURN CONVERSATION WITH REASONING CORE")
    print("=" * 88)
    for turn_idx, u_txt in enumerate(user_turns):
        messages.append({"role": "user", "content": u_txt})
        formatted = format_qwen4_chat(tokenizer, messages)
        p_ids = tokenizer.encode(formatted, add_special_tokens=False)
        gen = model.generate_greedy(
            p_ids,
            max_new_tokens=max_new_tokens,
            adaptive_loops=adaptive_loops,
            margin_thresh=margin_thresh,
            context_contrast_alpha=context_contrast_alpha,
        )
        a_txt = tokenizer.decode(gen["gen_ids"], skip_special_tokens=True)
        messages.append({"role": "assistant", "content": a_txt})
        print(f"\n[TURN {turn_idx + 1} USER]:\n  {u_txt}")
        print(f"[TURN {turn_idx + 1} CORE] ({gen['tok_per_s']} tok/s, {gen['n_gen']} tok, looped={gen['n_looped_tokens']}):\n  {a_txt}")
    return messages


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--core",
        type=str,
        required=True,
        choices=(
            "zero_moe",
            "core0_linear",
            "core0_linear_relab",
            "core05_nat",
            "core05_spectral",
            "core1_bilinear",
            "core2_tucker",
        ),
    )
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--kit_v2_dir", type=str, default=str(THIS_DIR / "kit_v2"))
    ap.add_argument("--core_file", type=str, default=None, help="Optional explicit path to a Foundry-built RCM .safetensors file.")
    ap.add_argument("--ple_mode", type=str, default="stream_3gram", choices=("none", "3gram", "stream_3gram"))
    ap.add_argument("--oracle_ple_diag", action="store_true", help="Diagnostic ONLY: inject prompt L1 PLE delta.")
    ap.add_argument("--int4_vocab", action="store_true", help="Quantize embed_tokens + lm_head to groupwise INT4 (0 SGD).")
    ap.add_argument("--adaptive_loops", type=int, default=0, help="Extra Manifold-Transported latent loops on uncertain tokens.")
    ap.add_argument("--margin_thresh", type=float, default=1.5, help="Top-1/Top-2 logit margin threshold for adaptive loops.")
    ap.add_argument("--context_contrast", type=float, default=0.0, help="Bookmark Context-Contrast amplification alpha.")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--prompt", type=str, default=None, help="Single custom prompt to test live on Mac.")
    ap.add_argument("--chat_json", type=str, default=None, help="Path to JSON list of user turns for multi-turn chat.")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    kit_dir = Path(args.kit_dir)
    model, tokenizer, _ = load_standalone_backbone(
        kit_dir, prefer_mps=not args.cpu, int4_vocab=bool(args.int4_vocab)
    )

    snap_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    ple_mod = None
    ple_meta: Dict[str, Any] = {"ple_mode": args.ple_mode}
    if args.ple_mode in ("3gram", "stream_3gram"):
        # Load raw embed_tokens weight on CPU if int4_vocab compressed it
        if args.int4_vocab:
            bb_emb = load_safetensors(str(kit_dir / "qwen4_backbone_1.81B_bf16.safetensors"), device="cpu")[
                "model.language_model.embed_tokens.weight"
            ]
        else:
            bb_emb = model.embed_tokens.weight.cpu()
        if args.ple_mode == "3gram":
            ple_mod, ple_st = fit_ple_3gram_absorber(snap_sd, bb_emb, dtype=model.dtype)
        else:
            ple_mod, ple_st = fit_ple_stream_absorber(snap_sd, bb_emb, dtype=model.dtype)
        del bb_emb
        ple_meta.update(ple_st)
        print(f"[mac_bench] Built 0-SGD Layer-1 {args.ple_mode} absorber: {ple_st}", flush=True)

    transport_mod = None
    if args.adaptive_loops > 0:
        transport_mod, tr_st = fit_manifold_transport(snap_sd, l_start=7, l_end=23, dtype=model.dtype)
        print(f"[mac_bench] Built 0-SGD Manifold Re-Entry Transport: {tr_st}", flush=True)
    del snap_sd

    if args.core == "zero_moe":
        ops = [ZeroMoECoreOp() for _ in range(model.R)]
        meta: Dict[str, Any] = {"core_name": "zero_moe"}
    elif args.core == "core0_linear":
        ops, meta = build_core0_linear(kit_dir, entity_blind_only=False, dtype=model.dtype)
    elif args.core == "core0_linear_relab":
        ops, meta = build_core0_linear(kit_dir, entity_blind_only=True, dtype=model.dtype)
    elif args.core == "core05_nat":
        ops, meta = build_core05_spectral_spine(kit_dir, variance_preserve=False, dtype=model.dtype)
    elif args.core == "core05_spectral":
        ops, meta = build_core05_spectral_spine(kit_dir, variance_preserve=True, dtype=model.dtype)
    elif args.core == "core1_bilinear":
        ops, meta = build_core1_bilinear(kit_dir, variance_preserve=True, dtype=model.dtype)
    elif args.core == "core2_tucker":
        ops, meta = build_core2_tucker_hyper(
            Path(args.kit_v2_dir),
            dtype=model.dtype,
            core_file=Path(args.core_file) if args.core_file else None,
        )
    else:
        raise ValueError(args.core)

    meta["ple"] = ple_meta
    print(f"[mac_bench] Built {args.core}: {meta}", flush=True)
    model.set_core_ops(ops, ple_absorber=ple_mod, reentry_transport=transport_mod)

    if args.chat_json is not None:
        turns = json.loads(Path(args.chat_json).read_text(encoding="utf-8"))
        run_multi_turn_chat(
            model,
            tokenizer,
            turns,
            max_new_tokens=args.max_new_tokens,
            adaptive_loops=args.adaptive_loops,
            margin_thresh=args.margin_thresh,
            context_contrast_alpha=args.context_contrast,
        )
        return

    if args.prompt is not None:
        formatted = format_qwen4_prompt(tokenizer, args.prompt)
        p_ids = tokenizer.encode(formatted, add_special_tokens=False)
        gen = model.generate_greedy(
            p_ids,
            max_new_tokens=args.max_new_tokens,
            adaptive_loops=args.adaptive_loops,
            margin_thresh=args.margin_thresh,
            context_contrast_alpha=args.context_contrast,
        )
        out_txt = tokenizer.decode(gen["gen_ids"], skip_special_tokens=True)
        print(f"\n[CUSTOM PROMPT] ({gen['tok_per_s']} tok/s, {gen['n_gen']} tokens, looped={gen['n_looped_tokens']})")
        print(out_txt)
        return

    oracle_ref = None
    if args.oracle_ple_diag:
        oracle_ref = torch.load(kit_dir / "five_prompts_teacher_ref.pt", map_location="cpu", weights_only=False)

    tag_parts = [args.core, f"ple_{args.ple_mode}"]
    if args.int4_vocab:
        tag_parts.append("int4v")
    if args.adaptive_loops > 0:
        tag_parts.append(f"loop{args.adaptive_loops}")
    if args.context_contrast > 0.0:
        tag_parts.append(f"cc{args.context_contrast:g}")
    if args.oracle_ple_diag:
        tag_parts.append("oraclePLE")
    label = "__".join(tag_parts)

    report = run_five_prompt_bench(
        model,
        tokenizer,
        core_label=label,
        build_meta=meta,
        max_new_tokens=args.max_new_tokens,
        adaptive_loops=args.adaptive_loops,
        margin_thresh=args.margin_thresh,
        context_contrast_alpha=args.context_contrast,
        oracle_ple_ref=oracle_ref,
    )

    runs_dir = THIS_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_p = runs_dir / f"{label}.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[mac_bench] Saved report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
