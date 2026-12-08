#!/usr/bin/env python3
"""Mechanical Network-Native Geometry Lens & Build-vs-Exam Firewall Guard.

Prevents any discovery file under `research/kimi_k31_lab/geometry_canvas/`
(outside `boundary/` and `sealed_exam/`) from smuggling in:
  1. Human storage boxes (layers, MoE experts, spine, raw atlas files).
  2. Human task silos (code/math/chat/rings) or grade-as-you-go benchmark leaks
     (Half B, Holdout, AUROC, giant-vector cosine).

Modes:
  --pre-tool-use  Antigravity PreToolUse hook contract (reads JSON stdin, writes JSON stdout).
  --session-start Antigravity SessionStart hook contract (injects 3-line Network-Native anchor).
  --check         CLI lint over `research/kimi_k31_lab/geometry_canvas/`.
  --self-test     Runs unit tests verifying deny/allow/exempt behavior.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
CANVAS_RELS = (
    "research/kimi_k31_lab/geometry_canvas",
    "research/qwen4_35b_lab/geometry_canvas",
)

# Banned patterns inside pure discovery code (`geometry_canvas/*.py`, excluding `boundary/` and `sealed_exam/`)
BANNED_RULES: List[Tuple[str, str, str]] = [
    (
        "human-storage-box",
        r"\b(layer_idx|expert_id|num_experts|spine_weights|always_on_spine|routed_expert|block_sparse_moe|stage1_routers|stage2_93layer)\b",
        "Human storage box detected in discovery code. Think and code strictly via UnifiedNetworkCanvas (tree_rung, fold_*, bookmark_span, edges).",
    ),
    (
        "raw-atlas-bypass",
        r"(expert_cat_agg|expert_prompts_|head_prompts_|shared_switches_|master_probe_atlas_v1|master_probe_suite)",
        "Direct raw Atlas read detected in discovery code. Import ONLY `canvas_api.load_canvas()` — raw storage lives strictly inside `boundary/`.",
    ),
    (
        "human-task-silo",
        r"\b(ring1a|ring1b|ring1c|ring2a|ring2b|ring3_coding|ring4_encyclopedia|ring5_multilingual|ring6_chat|twin_pairs)\b",
        "Human capability silo or ring label detected in discovery code. Discovery must run strictly on undifferentiated trajectories.",
    ),
    (
        "benchmark-tuning-leak",
        r"\b(half_b|holdout|auroc|auroc_exact|untouched_baseline|BlindEvalView)\b",
        "Benchmark / exam grading leak detected in discovery code. Respect the blind Build-vs-Exam firewall (zero grade-as-you-go tuning).",
    ),
]


def _is_guarded_discovery_path(path_str: str) -> bool:
    norm = path_str.replace("\\", "/")
    if not norm.endswith(".py"):
        return False
    for canvas_rel in CANVAS_RELS:
        if f"/{canvas_rel}/" in norm or norm.startswith(f"{canvas_rel}/"):
            idx = norm.find(f"{canvas_rel}/")
            rel_inside = norm[idx + len(canvas_rel) + 1 :]
            if rel_inside.startswith("boundary/") or rel_inside.startswith("sealed_exam/"):
                return False
            return True
    return False


def scan_text(text: str) -> List[Tuple[str, str, str]]:
    """Return list of `(rule_id, matched_token, message)` violations."""
    violations: List[Tuple[str, str, str]] = []
    for rule_id, pattern, msg in BANNED_RULES:
        m = re.search(pattern, text)
        if m:
            violations.append((rule_id, m.group(0), msg))
    return violations


def handle_pre_tool_use() -> None:
    try:
        raw = sys.stdin.read()
        payload: Dict = json.loads(raw) if raw.strip() else {}
    except Exception:
        print(json.dumps({"decision": "allow"}))
        return

    tool_call = payload.get("toolCall") or {}
    args = tool_call.get("args") or {}
    target_path = str(args.get("Path") or args.get("path") or "")
    if not _is_guarded_discovery_path(target_path):
        print(json.dumps({"decision": "allow"}))
        return

    content = str(args.get("Content") or args.get("Replacement") or "")
    violations = scan_text(content)
    if violations:
        details = "; ".join(f"[{rid}] matched `{tok}` — {msg}" for rid, tok, msg in violations)
        print(
            json.dumps(
                {
                    "decision": "deny",
                    "reason": (
                        f"Network-Native Geometry Guard blocked write to `{target_path}`: {details}"
                    ),
                }
            )
        )
    else:
        print(json.dumps({"decision": "allow"}))


def handle_session_start() -> None:
    msg = (
        "1000x REVOLUTIONARY LOCAL-MAC REASONING CORE LAW (GEMINI.md + research/qwen4_35b_lab/IDEAS_AND_FINDINGS.md): "
        "NEVER optimize/mask switches inside the 256 MoE rooms, NEVER sneak gradient training/distillation back in, "
        "and NEVER run 10-variant cloud GPU buffets for iteration. Delete ALL 256 experts (32.2B) and the 20.5B PLE "
        "table completely: directly calculate (0 SGD) ONE radical <3B zero-expert Reasoning Core at a time locally on "
        "this Apple M5 (research/qwen4_35b_lab/local_mac_lab/), weaponizing Attention Bookmarks (~1% control surface), "
        "smooth continuous fields, and depth/manifold collapse. Inspect its actual multi-token logical outputs AND "
        "per-rung probabilities on 5 disjoint diagnostic prompts before touching any cloud GPU or sealed exam."
    )
    print(
        json.dumps(
            {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": msg,
                        }
                    }
                ]
            }
        )
    )


def run_cli_check(root: Path = REPO_ROOT) -> int:
    bad = 0
    checked = 0
    for canvas_rel in CANVAS_RELS:
        canvas_dir = root / canvas_rel
        if not canvas_dir.exists():
            continue
        for p in sorted(canvas_dir.rglob("*.py")):
            if not _is_guarded_discovery_path(str(p)):
                continue
            checked += 1
            vs = scan_text(p.read_text(encoding="utf-8"))
            for rid, tok, msg in vs:
                bad += 1
                print(f"FAIL {p.relative_to(root)} [{rid}] `{tok}`: {msg}")
    if bad == 0:
        print(f"[geometry_lens_guard OK] checked {checked} discovery file(s), 0 violations.")
        return 0
    return 1


def run_self_test() -> None:
    # 1. Path scoping checks
    assert _is_guarded_discovery_path("/repo/research/kimi_k31_lab/geometry_canvas/walk_paths.py")
    assert _is_guarded_discovery_path("/repo/research/qwen4_35b_lab/geometry_canvas/bookmark_core.py")
    assert not _is_guarded_discovery_path("/repo/research/kimi_k31_lab/geometry_canvas/boundary/storage_to_canvas.py")
    assert not _is_guarded_discovery_path("/repo/research/qwen4_35b_lab/geometry_canvas/boundary/stage_35b.py")
    assert not _is_guarded_discovery_path("/repo/research/kimi_k31_lab/geometry_canvas/sealed_exam/run_exam.py")
    assert not _is_guarded_discovery_path("/repo/research/qwen4_35b_lab/geometry_canvas/sealed_exam/run_eval.py")
    assert not _is_guarded_discovery_path("/repo/cale/server.py")

    # 2. Violation detection checks
    for bad_snippet, expected_rule in [
        ("for layer_idx in range(93): pass", "human-storage-box"),
        ("d = np.load('expert_cat_agg.npz')", "raw-atlas-bypass"),
        ("r = rings['ring1a']", "human-task-silo"),
        ("score = auroc_exact(pred, half_b)", "benchmark-tuning-leak"),
    ]:
        vs = scan_text(bad_snippet)
        rules = {r for r, _, _ in vs}
        assert expected_rule in rules, f"Expected {expected_rule} for {bad_snippet!r}, got {vs}"

    # 3. Clean Network-Native code passes with 0 violations
    clean_snippet = (
        "from canvas_api import load_canvas\n"
        "canvas = load_canvas()\n"
        "rungs = canvas.tree_rung\n"
        "folds = canvas.fold_smoothness\n"
        "bookmarks = canvas.bookmark_span\n"
        "edges = canvas.edge_flow\n"
    )
    assert scan_text(clean_snippet) == [], f"False positive on clean code: {scan_text(clean_snippet)}"
    print("[geometry_lens_guard SELF-TEST PASS] deny/allow/exempt rules verified.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-tool-use", action="store_true")
    ap.add_argument("--session-start", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.pre_tool_use:
        handle_pre_tool_use()
    elif args.session_start:
        handle_session_start()
    elif args.self_test:
        run_self_test()
    elif args.check:
        sys.exit(run_cli_check())
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
