"""Instant (~12s) Reload & Evaluation Runner for Saved `<3B` 7-Pillar A2 RCM Checkpoints.

Runs any combination of:
  - `--probe`: Batched `diagnostic8192` KL / NLL / Hits (with PLE ON or `--ple-off` 0-of-20.5B PLE!)
  - `--socratic`: Deterministic `[[CALC]]` tool loop + Epistemic Fictional Abstention + Trivia Silence
  - `--ood`: Completely unseen `OOD_UNSCRIPTED_8` generalization battery
  - `--topia`: Live Topia Gauntlet (`G4`, `G6`, seed 73) with optional Deterministic RCM Harness
               (`--grammar` for Qwen4 XML wrapper FSM + `--lexicon` for External-PLE workspace definitions)
"""

import argparse
import gc
from pathlib import Path
import mlx.core as mx
from tree_run import worker, save
from nt_fast_engine import probe_fast, ensure_ref_probs, run_work_fast, FAST_OUT
from nt_a2_ckpt import load_a2_checkpoint
from nt_rcm_topia_harness import rcm_topia_harness, run_ood_unscripted_suite
from nt_rcm_socratic_eval import run_calc_rcm_suite, run_epistemic_and_trivia_suite
from nt_rcm_coprocessor import run_coprocessor_benchmark

A2_OUT = FAST_OUT / "sub3b_a2_philo"
CLEAN_OUT = FAST_OUT / "clean_rcm"


def run_unseen_native_tools_suite(e):
    """Evaluate raw native Qwen4 `<tool_call>` -> `role='tool'` execution (ZERO crutches!)."""
    from nt_clean_dye import ARITH_TOOL, ARCHIVE_TOOL, TESTBOX_TOOL, run_native_p8_task

    tasks = [
        dict(
            id="NT_Calc_Exact",
            kind="arith",
            tools=ARITH_TOOL,
            prompt="A warehouse packs 7391 crates per ship for 4829 ships, then removes 1945 damaged crates. Use `arith` to compute the exact number of undamaged crates remaining.",
            state={},
            expected="35689194",
        ),
        dict(
            id="NT_Calc_Modulo",
            kind="arith",
            tools=ARITH_TOOL,
            prompt="A cyclic lock has 97 positions (0..96). Starting at position 0, advance by `17 ** 5` steps, then step backward by `2345` steps. Use `arith` to compute the exact position (0..96).",
            state={},
            expected="51",
        ),
        dict(
            id="NT_Archive_Revise",
            kind="archive",
            tools=ARCHIVE_TOOL,
            prompt="List entries in `archive`, read `alpha` and `beta`, compute their sum, store it in `total`, and re-read `total` to verify.",
            state={"alpha": "318", "beta": "429"},
            expected="747",
        ),
        dict(
            id="NT_Popper_Box",
            kind="test_box",
            tools=TESTBOX_TOOL,
            prompt="A sealed box takes an integer `n` and outputs `a*n + b`. Probe `test_box` on 2-3 integers to find `(a, b)`, verify on a fresh integer, and predict the output for `n = 11`.",
            state={"rule_id": "lin_3_5"},
            expected="38",
        ),
    ]
    print("\n--- Native Qwen4 <tool_call> Unseen Suite (0 Regex / 0 GrammarMask / 0 Lexicon) ---", flush=True)
    rows = []
    for task in tasks:
        r = run_native_p8_task(e, task, max_turns=6, max_step_tokens=768, max_total_tokens=1536)
        solved = task["expected"] in r["final_answer"].replace(",", "")
        row = {k: v for k, v in r.items() if k != "ids"}
        row["solved"] = solved
        row["expected"] = task["expected"]
        rows.append(row)
        print(
            f"  [{task['id']:<18}] solved={str(solved):<5} clean={str(r['finished_clean']):<5} "
            f"calls={r['n_ok_calls']}/{r['n_calls']} <tc>={r['n_tool_open']} ans={r['final_answer'][:160]!r}",
            flush=True,
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt_CLEAN_40L_STD")
    p.add_argument("--ple-off", action="store_true", help="Zero out 20.5B PLE table (0-of-20.5B PLE test!)")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--harness", action="store_true", help="Run unseen 7-pillar logic Battery 1")
    p.add_argument("--native-tools", action="store_true", help="Run raw native Qwen4 <tool_call> suite (0 crutches)")
    p.add_argument("--socratic", action="store_true")
    p.add_argument("--coproc", action="store_true")
    p.add_argument("--ood", action="store_true")
    p.add_argument("--topia", action="store_true")
    p.add_argument("--grammar", action="store_true")
    p.add_argument("--lexicon", action="store_true")
    p.add_argument("--tasks", type=int, nargs="+", default=[4])
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--cap", type=int, default=8192)
    args = p.parse_args()

    ckpt_dir = Path(args.ckpt)
    if not ckpt_dir.exists():
        if (CLEAN_OUT / args.ckpt).exists():
            ckpt_dir = CLEAN_OUT / args.ckpt
        else:
            ckpt_dir = A2_OUT / args.ckpt
    assert ckpt_dir.exists(), f"Checkpoint not found: {ckpt_dir}"
    out_base = ckpt_dir.parent

    with worker():
        ref = ensure_ref_probs() if args.probe else None
        e, meta = load_a2_checkpoint(ckpt_dir, ple_off=args.ple_off)
        e.effort = "low"
        tag = f"{ckpt_dir.name}__ple{int(not args.ple_off)}"
        report = dict(ckpt=str(ckpt_dir), meta=meta, ple_off=args.ple_off)

        if args.probe:
            pr = probe_fast(e, ref)
            print(
                f"\n[PROBE {tag} | {meta.get('total_32k_B')}B] "
                f"KL={pr['kl']:.5f} NLL={pr['nll']:.4f} (parent={pr['parent_nll']:.4f}) hits={pr['hits']}/{pr['total']}",
                flush=True,
            )
            report["probe"] = pr

        if args.harness:
            from nt_rcm_harness import NAKED_7PILLAR_TESTS, _score_generation
            print("\n--- Battery 1: Unseen Naked 7-Pillar Reasoning (0 crutches) ---", flush=True)
            b1_rows = []
            for item in NAKED_7PILLAR_TESTS:
                pid = e.tok.encode_chat([dict(role="user", content=item["prompt"])])
                res = e.generate_batched([pid], batch_size=1, max_new_tokens=1536)[0]
                sc = _score_generation(e.tok, res["gen_ids"], res["text"])
                sc["id"] = item["id"]
                sc["stop"] = res["stop_reason"]
                ans_low = (sc["answer_preview"] or sc["think_preview"]).lower()
                sc["kw_hit"] = any(k.lower() in ans_low for k in item["check_keywords"])
                b1_rows.append(sc)
                print(
                    f"  [{item['id']:<16}] stop={sc['stop']:<7} tok={sc['n_tokens']:4d} "
                    f"closed={str(sc['closed_think']):<5} kw={sc['kw_hit']}\n"
                    f"      ANS: {(sc['answer_preview'] or '(NO </think>: ' + sc['think_preview'][:160] + ')')[:240]}",
                    flush=True,
                )
            report["battery1"] = b1_rows

        if args.native_tools:
            report["native_tools"] = run_unseen_native_tools_suite(e)

        if args.socratic:
            calc_rows = run_calc_rcm_suite(e, max_tokens=1024)
            ep_rows, triv_rows = run_epistemic_and_trivia_suite(e, max_tokens=512, include_trivia=True)
            report.update(calc_suite=calc_rows, epistemic_suite=ep_rows, trivia_suite=triv_rows)

        if args.coproc:
            report["coprocessor"] = run_coprocessor_benchmark(e, max_tokens=1024)

        if args.ood:
            report["ood_unscripted"] = run_ood_unscripted_suite(e, max_tokens=768)

        save(out_base / f"eval_{tag}.json", report)

        if args.topia:
            tasks_str = "_".join(f"G{t}" for t in args.tasks)
            dest = out_base / f"topia_{tag}__gram{int(args.grammar)}__lex{int(args.lexicon)}__s{args.seed}__{tasks_str}"
            dest.mkdir(parents=True, exist_ok=True)
            save(dest / "eval_meta.json", report)
            if args.grammar or args.lexicon:
                with rcm_topia_harness(e, grammar_mask=args.grammar, external_lexicon=args.lexicon):
                    run_work_fast(e, dest, tasks=args.tasks, seed=args.seed, cap=args.cap)
            else:
                # 100% raw uncrutched Topia execution (ZERO grammar mask, ZERO external lexicon!)
                run_work_fast(e, dest, tasks=args.tasks, seed=args.seed, cap=args.cap)

        del e
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
