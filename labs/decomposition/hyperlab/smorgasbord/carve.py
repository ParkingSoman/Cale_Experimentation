#!/usr/bin/env python3
"""Dead-Simple 1-Command Custom Capability Carver (`python -m hyperlab.smorgasbord.carve task.json`).

Built specifically so humans and coding agents can carve ANY custom 6B specialist (`5.97B`,
87.5% routed neurons deleted) or 99.5%/99.9%-deleted System-1 Micro-Jev classifier (`30-40ms`)
from `Qwen4-35B-A3B` with ZERO edits to internal codebase files!

Automatically enforces every anti-LARP safeguard we learned the hard way:
  1. Zero donor/eval n-gram overlap audit (refuses to build if collisions > 0).
  2. Strict `stop_reason == "eos"` + closed `</think>` grading (unclosed loops fail).
  3. Micro-Jev automatically enables `--include-prompt`, disables `scale_comp` norm blowup,
     and calibrates class prior bias strictly on balanced donor prompts (zero test leakage).
  4. Always reports both in-domain accuracy AND repeat-loop rate so failures are unmistakable.

Usage:
  # Pure-CPU schema + zero-overlap audit (no GPU or 35B weights needed)
  HYPERLAB_CPU_ONLY=1 python3 -m hyperlab.smorgasbord.carve my_task.json --audit-only

  # Full harvest -> score -> carve -> strict eval on Apple Silicon (MLX)
  out/fast/env/bin/python -Bu -m hyperlab.smorgasbord.carve my_task.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import ACCORDION_PRESETS, SMORG_OUT
from .algebra import combine_scores
from .audit import audit_donor_eval_overlap
from .eval_suites import extract_final_reply
from .jev_eval import compute_jev_metrics, softmax_np

CUSTOM_OUT_ROOT = SMORG_OUT / "custom_carves"

MODE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "specialist_10b": {"preset": "10b", "fit_mode": "base", "base_weight": 0.35, "donor_weight": 1.0, "alpha": 5.0, "scale_comp": True, "include_prompt": False},
    "specialist_6b": {"preset": "6b", "fit_mode": "base", "base_weight": 0.35, "donor_weight": 1.0, "alpha": 5.0, "scale_comp": True, "include_prompt": False},
    "specialist_4b": {"preset": "4b", "fit_mode": "base", "base_weight": 0.35, "donor_weight": 1.0, "alpha": 5.0, "scale_comp": True, "include_prompt": False},
    "micro_jev_1p0": {"preset": "1pct_adapt", "fit_mode": "donor", "base_weight": 0.0, "donor_weight": 1.0, "alpha": 10.0, "scale_comp": False, "include_prompt": True},
    "micro_jev_0p5": {"preset": "0p5pct_adapt", "fit_mode": "donor", "base_weight": 0.0, "donor_weight": 1.0, "alpha": 10.0, "scale_comp": False, "include_prompt": True},
    "micro_jev_0p1": {"preset": "0p1pct", "fit_mode": "donor", "base_weight": 0.0, "donor_weight": 1.0, "alpha": 10.0, "scale_comp": False, "include_prompt": True},
}


def load_and_validate_spec(spec_path: Path) -> Dict[str, Any]:
    """Load, validate, and normalize a user/agent JSON carving spec (pure CPU)."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    name = str(spec.get("name", "")).strip()
    if not name or not re.fullmatch(r"[a-zA-Z0-9_-]{2,64}", name):
        raise ValueError(f"Spec `name` must be 2-64 chars of [a-zA-Z0-9_-], got {name!r}")

    mode = str(spec.get("mode", "specialist_6b")).strip()
    if mode not in MODE_DEFAULTS:
        raise ValueError(f"Unknown `mode` {mode!r}. Choose one of: {sorted(MODE_DEFAULTS)}")

    is_jev = mode.startswith("micro_jev_")
    if is_jev:
        choices = list(spec.get("choices") or [])
        if len(choices) < 2:
            raise ValueError("Micro-Jev spec requires `choices` list with >= 2 distinct labels")
        tpl = str(spec.get("prompt_template", "")).strip()
        if "{input}" not in tpl:
            raise ValueError("Micro-Jev spec requires `prompt_template` containing `{input}`")
        donors = spec.get("donors") or []
        eval_items = spec.get("eval_items") or []
        if len(donors) < 2 * len(choices):
            raise ValueError(f"Provide at least 2 donor examples per class (got {len(donors)} for {len(choices)} classes)")
        for idx, pair in enumerate(donors):
            if not (isinstance(pair, list) and len(pair) == 2 and pair[1] in choices):
                raise ValueError(f"Donor #{idx} must be [input_text, label_in_choices], got {pair!r}")
        for idx, pair in enumerate(eval_items):
            if not (isinstance(pair, list) and len(pair) == 2 and pair[1] in choices):
                raise ValueError(f"Eval item #{idx} must be [input_text, label_in_choices], got {pair!r}")
    else:
        donors = spec.get("donor_prompts") or []
        if not donors or not all(isinstance(p, str) and p.strip() for p in donors):
            raise ValueError("Specialist spec requires non-empty `donor_prompts` list of strings (1-16 recommended)")
        eval_items = spec.get("eval_prompts") or []
        for idx, it in enumerate(eval_items):
            if not (isinstance(it, dict) and isinstance(it.get("prompt"), str) and it["prompt"].strip()):
                raise ValueError(f"eval_prompts[{idx}] must be an object with non-empty `prompt` string")

    merged = dict(MODE_DEFAULTS[mode])
    merged.update(spec)
    merged["is_jev"] = is_jev
    return merged


def audit_custom_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Pure-CPU zero-overlap audit between custom donors and custom held-out eval items."""
    if spec["is_jev"]:
        donor_texts = {spec["name"]: [txt for txt, _ in spec["donors"]]}
        eval_objs = [
            {"id": f"ev-{i:03d}", "raw": txt, "gold": lbl}
            for i, (txt, lbl) in enumerate(spec.get("eval_items") or [])
        ]
    else:
        donor_texts = {spec["name"]: list(spec["donor_prompts"])}
        eval_objs = [
            {"id": str(it.get("id", f"ev-{i:03d}")), "prompt": it["prompt"]}
            for i, it in enumerate(spec.get("eval_prompts") or [])
        ]
    return audit_donor_eval_overlap(donor_texts, eval_objs)


def grade_custom_specialist_row(item: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    """Strict EOS + closed `</think>` grader supporting `must_contain`, `must_regex`, `forbid`, `exact_answer`."""
    text = str(row.get("text", ""))
    closed = "</think>" in text
    is_eos = row.get("stop_reason") == "eos"
    final = extract_final_reply(text, require_closed_think=True)
    low = final.lower()

    checks_ok = bool(final.strip())
    if "exact_answer" in item and item["exact_answer"] is not None:
        want = str(item["exact_answer"]).strip().lower()
        m = re.findall(r"final\s*:\s*([^\n]+)", low)
        got = m[-1].strip() if m else (low.splitlines()[-1].strip() if low.splitlines() else "")
        checks_ok = checks_ok and (want == got or re.search(rf"\b{re.escape(want)}\b", got) is not None)
    for sub in item.get("must_contain") or []:
        if str(sub).lower() not in low:
            checks_ok = False
    for pat in item.get("must_regex") or []:
        if re.search(str(pat), final, flags=re.MULTILINE) is None:
            checks_ok = False
    for bad in item.get("forbid") or []:
        if str(bad).lower() in low:
            checks_ok = False

    strict_passed = bool(checks_ok and closed and is_eos)
    return {
        "id": str(item.get("id", "")),
        "stop_reason": row.get("stop_reason"),
        "closed_think": closed,
        "is_eos": is_eos,
        "passed": strict_passed,
        "reply_preview": final[:280],
    }


def run_custom_carve_mlx(spec: Dict[str, Any], *, persist: bool = True, law: str = "pullback") -> Dict[str, Any]:
    """Full end-to-end harvest -> score -> carve -> strict eval on Apple Silicon (MLX)."""
    from ..hardware_profile import apply_metal_profile, maybe_clear_cache
    from ..hyper_daemon import load_hyper_engine
    from .builder import build_accordion_model, restore_parent_mlps
    from .jev_eval import encode_jev_direct_prompt, resolve_choice_token_ids
    from .run import _generate_rows_mlx, _load_base_vault_scores, _save_json, _select_complete_traces
    from .scoring import capture_multilaw_scores
    import mlx.core as mx

    t0 = time.monotonic()
    name = spec["name"]
    work_dir = CUSTOM_OUT_ROOT / name
    work_dir.mkdir(parents=True, exist_ok=True)
    apply_metal_profile(verbose=True)
    e, parent, _ = load_hyper_engine(enable_mtp=True)

    # 1. Harvest teacher demonstrations on your donor prompts
    if spec["is_jev"]:
        tpl = spec["prompt_template"]
        donor_rows_in = [
            {"id": f"{name}-d-{i:03d}", "prompt": tpl.format(input=txt), "raw": txt, "gold": lbl}
            for i, (txt, lbl) in enumerate(spec["donors"])
        ]
        max_tok = 512
    else:
        donor_rows_in = [{"id": f"{name}-d-{i:03d}", "prompt": p} for i, p in enumerate(spec["donor_prompts"])]
        max_tok = int(spec.get("max_tokens", 1024))

    donors_json = work_dir / f"donor_{name}.json"
    harvested = _generate_rows_mlx(e, donor_rows_in, donors_json, batch=min(24, len(donor_rows_in)), max_tokens=max_tok)
    selected = _select_complete_traces(harvested, len(donor_rows_in))

    # 2. Score all 5.24M routed neurons in ONE 40-layer pass
    score_dir = work_dir / "scores"
    if (score_dir / f"score_{law}_40.npy").exists():
        sc_donor = np.load(score_dir / f"score_{law}_40.npy")
    else:
        seqs = [r["prompt_ids"] + r["gen_ids"] for r in selected]
        pos_per = int(spec.get("pos_per_trace", 512))
        masks = []
        for r, seq in zip(selected, seqs):
            vm = np.zeros(len(seq), dtype=bool)
            if spec["include_prompt"]:
                n_use = min(len(seq), max(pos_per, len(r["prompt_ids"])))
                vm[np.linspace(0, len(seq) - 1, n_use, dtype=int)] = True
            else:
                p_len = len(r["prompt_ids"])
                n_use = max(1, min(pos_per, len(r["gen_ids"])))
                vm[np.linspace(p_len, len(seq) - 1, n_use, dtype=int)] = True
            masks.append(vm)
        choice_ids = resolve_choice_token_ids(e.tok, spec["choices"]) if spec["is_jev"] else None
        res_sc = capture_multilaw_scores(
            e,
            seqs,
            masks,
            score_dir,
            meta={"name": name, "mode": spec["mode"], "k": len(selected)},
            choice_token_ids=choice_ids,
            save_layer_acts=bool(spec["fit_mode"] == "donor"),
            batch_size=min(4, len(seqs)),
        )
        sc_donor = res_sc[law]

    # 3. Combine scores (optional base anchor + donor + optional negative terms)
    terms: List[Tuple[np.ndarray, float]] = [(sc_donor, float(spec["donor_weight"]))]
    if float(spec["base_weight"]) > 0.0:
        terms.insert(0, (_load_base_vault_scores(), float(spec["base_weight"])))
    scores_40 = combine_scores(terms, norm_mode="l1", clamp_zero=True)

    # 4. Carve the model (~6-22s, zero SGD!)
    preset = ACCORDION_PRESETS[spec["preset"]]
    packed, budget = build_accordion_model(
        e,
        parent,
        name=name,
        scores_40=scores_40,
        total_keep_ch=preset.total_keep_ch,
        out_dir=work_dir,
        layer_mode=preset.layer_mode,
        floor=preset.floor,
        fit_mode=spec["fit_mode"],
        donor_acts_dir=(score_dir if spec["fit_mode"] == "donor" else None),
        down_refit_alpha=float(spec["alpha"]),
        bits=preset.bits,
        group_size=preset.group_size,
        scale_comp=bool(spec["scale_comp"]),
        persist_ckpt=persist,
        install_inplace=True,
        base_fit_cache_root=SMORG_OUT.parent / "trace_study_v1" / "fit_cache",
    )

    # 5. Strictly audited evaluation on custom held-out items
    eval_report: Dict[str, Any] = {}
    if spec["is_jev"] and spec.get("eval_items"):
        tpl = spec["prompt_template"]
        choices = spec["choices"]
        choice_ids = resolve_choice_token_ids(e.tok, choices)
        c_mx = mx.array(choice_ids, dtype=mx.int32)
        pad_id = int(getattr(e.tok, "pad_token_id", None) or 0)

        def _eval_logits(pairs: Sequence[Sequence[str]]) -> np.ndarray:
            pids = [encode_jev_direct_prompt(e.tok, tpl.format(input=txt)) for txt, _ in pairs]
            rows_lg = []
            for st in range(0, len(pids), 16):
                sub = pids[st : st + 16]
                B, T = len(sub), max(len(s) for s in sub)
                arr = np.full((B, T), pad_id, dtype=np.int32)
                lp = np.zeros(B, dtype=np.int32)
                for bi, s in enumerate(sub):
                    arr[bi, : len(s)] = s
                    lp[bi] = len(s) - 1
                out = e.model(mx.array(arr, dtype=mx.int32))
                lg_all = out.logits if hasattr(out, "logits") else out
                lg = lg_all[mx.arange(B, dtype=mx.int32), mx.array(lp, dtype=mx.int32)][:, c_mx].astype(mx.float32)
                mx.eval(lg)
                rows_lg.append(np.asarray(lg, dtype=np.float64))
            return np.concatenate(rows_lg, axis=0)

        donor_lg = _eval_logits(spec["donors"])
        donor_bias = np.mean(donor_lg, axis=0, keepdims=True)
        eval_lg = _eval_logits(spec["eval_items"])
        gold_idx = [choices.index(lbl) for _, lbl in spec["eval_items"]]
        raw_m = compute_jev_metrics(eval_lg, gold_idx, choices)
        cal_m = compute_jev_metrics(eval_lg - donor_bias, gold_idx, choices)
        eval_report = {
            "raw_accuracy": raw_m["accuracy"],
            "cal_accuracy": cal_m["accuracy"],
            "auroc": raw_m["auroc"],
            "raw_brier": raw_m["brier"],
            "cal_brier": cal_m["brier"],
            "donor_bias": [round(float(x), 6) for x in donor_bias.ravel()],
            "n_eval": len(gold_idx),
        }
    elif (not spec["is_jev"]) and spec.get("eval_prompts"):
        ev_rows = [{"id": str(it.get("id", f"ev-{i:03d}")), "prompt": it["prompt"]} for i, it in enumerate(spec["eval_prompts"])]
        outs = _generate_rows_mlx(e, ev_rows, work_dir / f"eval_{name}.json", batch=min(24, len(ev_rows)), max_tokens=max_tok)
        graded = [grade_custom_specialist_row(it, r) for it, r in zip(spec["eval_prompts"], outs)]
        n_pass = sum(1 for g in graded if g["passed"])
        n_loops = sum(1 for r in outs if r.get("stop_reason") == "repeat_ngram_loop")
        eval_report = {
            "strict_eos_passed": n_pass,
            "total": len(graded),
            "strict_pct": round(100.0 * n_pass / max(len(graded), 1), 1),
            "loops": n_loops,
            "items": graded,
        }

    restore_parent_mlps(e.model, parent)
    del packed
    maybe_clear_cache(force=True)

    summary = {"name": name, "mode": spec["mode"], "law": law, "budget": budget, "eval": eval_report, "elapsed_s": round(time.monotonic() - t0, 1)}
    _save_json(work_dir / "carve_report.json", summary)
    print("\n=== CUSTOM CARVE COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Carve a custom 6B specialist or 99.5%-cut Micro-Jev from a single JSON spec.")
    ap.add_argument("spec_json", type=Path, help="Path to JSON task spec")
    ap.add_argument("--audit-only", action="store_true", help="Pure-CPU schema + zero-overlap audit only")
    ap.add_argument("--law", choices=["pullback", "loudness", "l2", "decision"], default="pullback")
    ap.add_argument("--no-persist", action="store_true", help="Do not save checkpoint weights to disk")
    args = ap.parse_args()

    spec = load_and_validate_spec(args.spec_json)
    audit = audit_custom_spec(spec)
    print("[Audit]", json.dumps(audit, indent=2))
    if not audit["ok"]:
        raise SystemExit(f"REFUSED: {audit['n_collisions']} donor/eval n-gram collisions detected! Fix overlap first.")
    if args.audit_only:
        print("[Audit-Only] Schema valid and 0 donor/eval collisions!")
        return
    run_custom_carve_mlx(spec, persist=(not args.no_persist), law=args.law)


if __name__ == "__main__":
    main()
