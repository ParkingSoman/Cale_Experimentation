#!/usr/bin/env python3
"""Automated AST + Regex Enforcer for the Zero-Sampling Pure-Weight Cage.

Scans every `*.py` file under `research/reasoning_geometry/weight_calculus/` (or any
explicit target directory / files), EXEMPTING strictly read-only out-of-sample report-card
scripts matching `grade_*.py` and this guard script itself (`cage_guard.py`).

Hard-fails (exit code 1) on ANY violation of the Zero-Sampling Pure-Weight Cage:
  1. Tokenizer imports or symbols (`AutoTokenizer`, `PreTrainedTokenizer*`, `tiktoken`,
     `sentencepiece`, `tokenizers`, `qwen_loader`).
  2. Generation / tokenization calls (`.generate(`, `.encode(`, `.decode(`, `.batch_decode(`,
     `.tokenize(`, `.apply_chat_template(`).
  3. Stochastic sampling or random seeds (`torch.multinomial`, `torch.rand*`, `torch.randn*`,
     `torch.randint`, `torch.randperm`, `torch.bernoulli`, `torch.normal`, `torch.poisson`,
     `torch.manual_seed`, `torch.Generator`, `np.random`, `numpy.random`, `random.*`,
     `import random`, `default_rng`, `RandomState`).
  4. Token-sequence forward passes (`input_ids`, `attention_mask`, `inputs_embeds`,
     `past_key_values` passed as call kwargs or sequence-forward identifiers).
  5. Loading external text, prompt suites, Natural Trails, or read-only ruler files inside
     discovery/map code (`natural_trail*`, `trail_ids*`, `ruler_targets*`, `prompt_twins`,
     `mesh_grading_ruler`, `benchmarks/`, `eval_bundle`, `.jsonl`, `datasets`, etc.).
  6. Cluster-banned / supervised libraries (`scipy`, `sklearn`).

Usage:
  python cage_guard.py                     # Scan weight_calculus/ (exit 0=PASS, 1=FAIL)
  python cage_guard.py --target <dir|file> # Scan custom path(s)
  python cage_guard.py --self_test         # Run built-in positive + negative unit tests
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import io
import json
import os
import re
import sys
import tempfile
import tokenize
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_SCAN_DIR = Path(__file__).resolve().parent
EXEMPT_PATTERNS: Tuple[str, ...] = ("grade_*.py", "cage_guard.py")

# -----------------------------------------------------------------------------
# 1. Banned Symbol & Pattern Tables
# -----------------------------------------------------------------------------
BANNED_IMPORT_MODULES: Set[str] = {
    "random",
    "scipy",
    "sklearn",
    "scikit_learn",
    "datasets",
    "tiktoken",
    "sentencepiece",
    "tokenizers",
    "prompt_twins",
    "mesh_grading_ruler",
    "qwen_loader",  # loads AutoTokenizer; use weight_calculus.load_frozen_weights_only instead
}

BANNED_IMPORT_NAMES: Set[str] = {
    "AutoTokenizer",
    "PreTrainedTokenizer",
    "PreTrainedTokenizerFast",
    "PreTrainedTokenizerBase",
    "Qwen2Tokenizer",
    "Qwen2TokenizerFast",
    "load_qwen35_backbone",
    "default_rng",
    "RandomState",
}

BANNED_METHOD_CALLS: Set[str] = {
    "generate",
    "encode",
    "decode",
    "batch_decode",
    "tokenize",
    "apply_chat_template",
}

BANNED_TORCH_ATTRS: Set[str] = {
    "multinomial",
    "rand",
    "randn",
    "randint",
    "randperm",
    "rand_like",
    "randn_like",
    "randint_like",
    "bernoulli",
    "normal",
    "poisson",
    "manual_seed",
    "manual_seed_all",
    "seed",
    "Generator",
}

BANNED_NP_ATTRS: Set[str] = {
    "random",
}

BANNED_FORWARD_KWARGS: Set[str] = {
    "input_ids",
    "inputs_embeds",
    "attention_mask",
    "past_key_values",
}

# Patterns checked against non-docstring string literals (AST Constant[str])
BANNED_STRING_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("trail_file_ref", re.compile(r"(natural_trail|trail_ids|trails\.pt)", re.IGNORECASE)),
    ("ruler_file_ref", re.compile(r"(ruler_targets|mesh_grading_ruler)", re.IGNORECASE)),
    ("prompt_file_ref", re.compile(r"(prompt_twins|prompts\.(json|jsonl|txt|pt)|eval_bundle)", re.IGNORECASE)),
    (
        "benchmark_file_ref",
        re.compile(r"(benchmarks/|gsm8k|trivia_qa|squad_v2|hotpot_qa|arc_challenge|cruxeval)", re.IGNORECASE),
    ),
    ("jsonl_text_file", re.compile(r"\.jsonl\b", re.IGNORECASE)),
)

# Regex patterns checked on comment-stripped & docstring-stripped code text
BANNED_CODE_REGEXES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("tokenizer_symbol", re.compile(r"\b(AutoTokenizer|PreTrainedTokenizer\w*|Qwen2Tokenizer\w*)\b")),
    ("gen_or_tok_call", re.compile(r"\.(generate|encode|decode|batch_decode|tokenize|apply_chat_template)\s*\(")),
    (
        "torch_random_call",
        re.compile(
            r"\btorch\.(?:cuda\.|mps\.)?(multinomial|randn?_like|randn?|randint(_like)?|randperm|bernoulli|normal|poisson|manual_seed(_all)?|Generator)\b"
        ),
    ),
    ("numpy_random_ref", re.compile(r"\b(np|numpy)\.random\b")),
    ("stdlib_random_call", re.compile(r"(?<!\.)\brandom\.\w+\s*\(")),
    ("sequence_forward_kwarg", re.compile(r"\b(input_ids|inputs_embeds|attention_mask)\s*=")),
    ("banned_library_ref", re.compile(r"\b(scipy|sklearn)\.")),
)


@dataclass
class Violation:
    file: str
    line: int
    rule: str
    detail: str


def is_exempt_file(path: Path) -> bool:
    name = path.name
    return any(fnmatch.fnmatch(name, pat) for pat in EXEMPT_PATTERNS)


def _collect_docstring_node_ids(tree: ast.AST) -> Tuple[Set[int], Set[int]]:
    """Return `(docstring_expr_ids, docstring_line_numbers)` for module/class/function docstrings."""
    doc_const_ids: Set[int] = set()
    doc_lines: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body:
                first = node.body[0]
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    doc_const_ids.add(id(first.value))
                    start = getattr(first, "lineno", 0)
                    end = getattr(first, "end_lineno", start)
                    for ln in range(start, end + 1):
                        doc_lines.add(ln)
    return doc_const_ids, doc_lines


def _resolve_attr_chain(node: ast.AST) -> Optional[str]:
    parts: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _strip_comments_and_docstrings_for_regex(source: str, doc_lines: Set[int]) -> List[Tuple[int, str]]:
    """Return `(lineno, code_without_comments_and_docstrings)` preserving line numbers."""
    lines = source.splitlines()
    # Blank out comments via Python's own tokenizer so string contents stay intact
    cleaned = [list(ln) for ln in lines]
    try:
        tok_gen = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tok_gen:
            if tok.type == tokenize.COMMENT:
                ln_idx = tok.start[0] - 1
                col_start = tok.start[1]
                col_end = tok.end[1]
                if 0 <= ln_idx < len(cleaned):
                    for c in range(col_start, min(col_end, len(cleaned[ln_idx]))):
                        cleaned[ln_idx][c] = " "
    except tokenize.TokenError:
        pass

    out: List[Tuple[int, str]] = []
    for idx, chars in enumerate(cleaned, start=1):
        if idx in doc_lines:
            out.append((idx, ""))
        else:
            out.append((idx, "".join(chars)))
    return out


def scan_file(path: Path) -> List[Violation]:
    """Run BOTH AST and regex Cage checks on one Python source file."""
    rel = str(path)
    try:
        source = path.read_text(encoding="utf-8")
    except Exception as exc:
        return [Violation(file=rel, line=0, rule="read_error", detail=f"Cannot read file: {exc}")]

    violations: List[Violation] = []
    seen_keys: Set[Tuple[int, str, str]] = set()

    def _add(line: int, rule: str, detail: str) -> None:
        key = (line, rule, detail)
        if key not in seen_keys:
            seen_keys.add(key)
            violations.append(Violation(file=rel, line=line, rule=rule, detail=detail))

    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        _add(exc.lineno or 0, "syntax_error", f"SyntaxError: {exc.msg}")
        return violations

    doc_const_ids, doc_lines = _collect_docstring_node_ids(tree)

    # Track local import aliases (e.g. `import numpy as n`, `import random as rnd`, `import torch as th`)
    torch_aliases: Set[str] = {"torch"}
    np_aliases: Set[str] = {"np", "numpy"}
    random_aliases: Set[str] = {"random"}
    banned_local_aliases: Dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                asname = alias.asname or root_mod
                if root_mod == "torch":
                    torch_aliases.add(asname)
                elif root_mod == "numpy":
                    np_aliases.add(asname)
                elif root_mod == "random":
                    random_aliases.add(asname)
                if root_mod in BANNED_IMPORT_MODULES or alias.name in BANNED_IMPORT_MODULES:
                    _add(node.lineno, "banned_import", f"Banned module import: `{alias.name}`")
                    banned_local_aliases[asname] = alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_mod = mod.split(".")[0] if mod else ""
            if root_mod in BANNED_IMPORT_MODULES or mod in BANNED_IMPORT_MODULES:
                _add(node.lineno, "banned_import", f"Banned module import: `from {mod} import ...`")
            for alias in node.names:
                if alias.name in BANNED_IMPORT_NAMES:
                    _add(node.lineno, "banned_import_symbol", f"Banned symbol import: `{alias.name}` from `{mod}`")
                    banned_local_aliases[alias.asname or alias.name] = alias.name
                elif root_mod == "numpy" and alias.name == "random":
                    _add(node.lineno, "banned_random_import", "Banned `from numpy import random`")
                elif root_mod == "torch" and alias.name in BANNED_TORCH_ATTRS:
                    _add(node.lineno, "banned_torch_random", f"Banned `from torch import {alias.name}`")

    # AST expression / call / string literal checks
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # 1) Method calls like .generate(...), .encode(...), .decode(...)
            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in BANNED_METHOD_CALLS:
                    # Allow bytes/str `.encode("utf-8")` / `.decode("utf-8")`?
                    # Wait: check if receiver is clearly a string literal or `utf-8` encoding!
                    # Even better: check if first arg is `"utf-8"` / `"ascii"` — pure-weight code rarely calls `.encode()`,
                    # and NEVER calls `.encode(text)` on a tokenizer. Allow ONLY explicit `.encode("utf-8")` / `.decode("utf-8")` on bytes/str?
                    # Wait: the brief explicitly requires hard-failing on `.encode(` and `.decode(`! So hard-fail unconditionally!
                    _add(node.lineno, "banned_method_call", f"Banned call `.{attr}(...)`")

                chain = _resolve_attr_chain(node.func)
                if chain:
                    parts = chain.split(".")
                    if parts[0] in torch_aliases and len(parts) >= 2 and any(p in BANNED_TORCH_ATTRS for p in parts[1:]):
                        _add(node.lineno, "banned_torch_random", f"Banned stochastic/seed call `{chain}(...)`")
                    if parts[0] in np_aliases and len(parts) >= 2 and parts[1] in BANNED_NP_ATTRS:
                        _add(node.lineno, "banned_numpy_random", f"Banned NumPy random call `{chain}(...)`")
                    if parts[0] in random_aliases:
                        _add(node.lineno, "banned_stdlib_random", f"Banned stdlib random call `{chain}(...)`")
                    if parts[0] in banned_local_aliases:
                        _add(node.lineno, "banned_symbol_call", f"Call through banned import `{chain}(...)`")

            elif isinstance(node.func, ast.Name):
                if node.func.id in BANNED_IMPORT_NAMES or node.func.id in banned_local_aliases:
                    _add(node.lineno, "banned_symbol_call", f"Banned call `{node.func.id}(...)`")

            # 2) Sequence-forward keyword args (`input_ids=`, `attention_mask=`, etc.)
            for kw in node.keywords:
                if kw.arg in BANNED_FORWARD_KWARGS:
                    _add(node.lineno, "banned_sequence_forward", f"Banned token-sequence kwarg `{kw.arg}=`")

            # 3) File reading via open(...) on text/prompt files
            if isinstance(node.func, ast.Name) and node.func.id == "open" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if re.search(r"\.(txt|jsonl)\b", arg0.value, re.IGNORECASE):
                        _add(node.lineno, "banned_text_file_open", f"Banned text/prompt file open: `{arg0.value}`")

        elif isinstance(node, ast.Attribute):
            chain = _resolve_attr_chain(node)
            if chain:
                parts = chain.split(".")
                if parts[0] in torch_aliases and len(parts) >= 2 and any(p in BANNED_TORCH_ATTRS for p in parts[1:]):
                    _add(node.lineno, "banned_torch_random", f"Banned stochastic/seed reference `{chain}`")
                if parts[0] in np_aliases and len(parts) >= 2 and parts[1] in BANNED_NP_ATTRS:
                    _add(node.lineno, "banned_numpy_random", f"Banned NumPy random reference `{chain}`")
                if parts[0] in random_aliases:
                    _add(node.lineno, "banned_stdlib_random", f"Banned stdlib random reference `{chain}`")

        elif isinstance(node, ast.Name):
            if node.id in BANNED_IMPORT_NAMES:
                _add(node.lineno, "banned_symbol_ref", f"Banned symbol reference `{node.id}`")
            elif node.id == "input_ids":
                _add(node.lineno, "banned_sequence_forward", "Banned token-sequence identifier `input_ids`")

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in doc_const_ids:
                val = node.value
                for rule_name, pat in BANNED_STRING_PATTERNS:
                    m = pat.search(val)
                    if m:
                        snippet = val if len(val) <= 80 else val[:77] + "..."
                        _add(node.lineno, rule_name, f"Banned prompt/trail/ruler string literal `{snippet}` (matched `{m.group(0)}`)")

    # Secondary Regex Pass (catches edge cases like dynamic strings / unusual syntax)
    for ln_no, code_line in _strip_comments_and_docstrings_for_regex(source, doc_lines):
        if not code_line.strip():
            continue
        for rule_name, pat in BANNED_CODE_REGEXES:
            m = pat.search(code_line)
            if m:
                _add(ln_no, f"regex_{rule_name}", f"Regex `{rule_name}` matched `{m.group(0)}`")

    violations.sort(key=lambda v: (v.line, v.rule, v.detail))
    return violations


def collect_target_files(targets: Sequence[str], include_exempt: bool = False) -> Tuple[List[Path], List[Path]]:
    """Collect `(scanned_files, skipped_exempt_files)` deterministically."""
    scanned: List[Path] = []
    skipped: List[Path] = []
    seen: Set[Path] = set()

    raw_paths = [Path(t).resolve() for t in targets] if targets else [DEFAULT_SCAN_DIR]
    for p in raw_paths:
        if p.is_file():
            candidates = [p]
        elif p.is_dir():
            candidates = sorted(p.rglob("*.py"))
        else:
            raise FileNotFoundError(f"Target path does not exist: {p}")
        for c in candidates:
            if "__pycache__" in c.parts:
                continue
            rc = c.resolve()
            if rc in seen:
                continue
            seen.add(rc)
            if (not include_exempt) and is_exempt_file(rc):
                skipped.append(rc)
            else:
                scanned.append(rc)

    scanned.sort()
    skipped.sort()
    return scanned, skipped


def run_scan(targets: Sequence[str], include_exempt: bool = False) -> Dict[str, object]:
    scanned, skipped = collect_target_files(targets, include_exempt=include_exempt)
    all_violations: List[Violation] = []
    per_file: Dict[str, int] = {}
    for fp in scanned:
        vs = scan_file(fp)
        per_file[str(fp)] = len(vs)
        all_violations.extend(vs)
    return {
        "status": "PASS" if len(all_violations) == 0 else "FAIL",
        "n_files_scanned": len(scanned),
        "n_files_exempt_skipped": len(skipped),
        "scanned_files": [str(p) for p in scanned],
        "exempt_files": [str(p) for p in skipped],
        "n_violations": len(all_violations),
        "violations": [asdict(v) for v in all_violations],
    }


def run_self_test() -> Dict[str, object]:
    """Prove `cage_guard.py` catches ALL forbidden Cage violations and passes clean pure-weight code."""
    clean_code = '''"""Pure-weight geometry module.

Strictly ZERO AutoTokenizer, ZERO .generate(), ZERO natural_trail_ids.pt,
ZERO ruler_targets.pt, ZERO torch.randn, ZERO random.seed.
"""
import math
import torch

def compute_gram(W: torch.Tensor) -> torch.Tensor:
    idx = torch.arange(W.shape[0], dtype=torch.float64)
    phase = torch.sin(idx * 0.1) + torch.cos(idx * 0.2)
    return (W.double().T @ W.double()) / max(1, W.shape[0]) + 0.0 * phase.sum()
'''

    readonly_grader_code = '''"""Exempt read-only grader."""
import torch
def load_ruler():
    return torch.load("/tmp/gpu_scratch/mesh_map_qwen35_2b/ruler_targets.pt")
'''

    violation_cases: List[Tuple[str, str]] = [
        ("auto_tokenizer_import", "from transformers import AutoTokenizer\nx = AutoTokenizer.from_pretrained('m')\n"),
        ("pretrained_tokenizer", "from transformers import PreTrainedTokenizer\n"),
        ("model_generate", "def f(m, x):\n    return m.generate(x)\n"),
        ("tok_encode", "def f(tok):\n    return tok.encode('hello')\n"),
        ("tok_decode", "def f(tok, ids):\n    return tok.decode(ids)\n"),
        ("torch_multinomial", "import torch\ndef f(p):\n    return torch.multinomial(p, 1)\n"),
        ("torch_rand", "import torch\nx = torch.rand(4, 4)\n"),
        ("torch_randn", "import torch\nx = torch.randn(4, 4)\n"),
        ("torch_manual_seed", "import torch\ntorch.manual_seed(0)\n"),
        ("torch_cuda_manual_seed", "import torch\ntorch.cuda.manual_seed_all(0)\n"),
        ("np_random", "import numpy as np\nx = np.random.normal(size=4)\n"),
        ("stdlib_random", "import random\nx = random.choice([1, 2, 3])\n"),
        ("natural_trails_load", "import torch\nx = torch.load('/tmp/gpu_scratch/natural_trail_ids.pt')\n"),
        ("ruler_targets_load", "import torch\nx = torch.load('/tmp/gpu_scratch/ruler_targets.pt')\n"),
        ("prompts_jsonl_load", "def f():\n    return open('prompts.jsonl').read()\n"),
        ("sequence_forward_pass", "def f(m, x):\n    return m(input_ids=x)\n"),
        ("scipy_import", "import scipy.stats\n"),
        ("sklearn_import", "from sklearn.metrics import roc_auc_score\n"),
        ("qwen_loader_import", "import qwen_loader\n"),
    ]

    results: Dict[str, object] = {"clean_passed": False, "exempt_skipped": False, "cases": {}}
    all_ok = True

    with tempfile.TemporaryDirectory(prefix="cage_guard_selftest_") as td:
        td_p = Path(td)
        clean_p = td_p / "clean_geometry.py"
        clean_p.write_text(clean_code, encoding="utf-8")
        grader_p = td_p / "grade_readonly_ruler.py"
        grader_p.write_text(readonly_grader_code, encoding="utf-8")

        # 1) Whole-dir scan with clean + exempt grader must PASS and skip grader
        dir_res = run_scan([str(td_p)])
        clean_ok = (dir_res["status"] == "PASS") and (dir_res["n_files_scanned"] == 1) and (dir_res["n_files_exempt_skipped"] == 1)
        results["clean_passed"] = clean_ok
        results["exempt_skipped"] = (dir_res["n_files_exempt_skipped"] == 1)
        if not clean_ok:
            all_ok = False
            results["clean_unexpected_violations"] = dir_res["violations"]

        # 2) Every negative violation case MUST be caught (>= 1 violation)
        for cname, code in violation_cases:
            vp = td_p / f"bad_{cname}.py"
            vp.write_text(code, encoding="utf-8")
            vs = scan_file(vp)
            caught = len(vs) > 0
            results["cases"][cname] = {
                "caught": caught,
                "n_violations": len(vs),
                "rules": sorted({v.rule for v in vs}),
            }
            if not caught:
                all_ok = False
            vp.unlink()

    results["status"] = "PASS" if all_ok else "FAIL"
    results["n_negative_cases"] = len(violation_cases)
    results["n_negative_caught"] = sum(1 for v in results["cases"].values() if v["caught"])
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Sampling Pure-Weight Cage AST + Regex Enforcer")
    ap.add_argument("--target", action="append", default=[], help="Target directory or Python file (repeatable; defaults to weight_calculus/)")
    ap.add_argument("--include_exempt", action="store_true", help="Also scan exempt grade_*.py files (for inspection)")
    ap.add_argument("--self_test", action="store_true", help="Run built-in self-test proving violations fail and clean code passes")
    ap.add_argument("--json", action="store_true", help="Print JSON output only")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        sys.exit(0 if res["status"] == "PASS" else 1)

    res = run_scan(args.target, include_exempt=args.include_exempt)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"[CAGE GUARD] {res['status']} | scanned={res['n_files_scanned']} "
            f"| exempt_skipped={res['n_files_exempt_skipped']} | violations={res['n_violations']}"
        )
        for v in res["violations"]:
            print(f"  [VIOLATION] {v['file']}:{v['line']} [{v['rule']}] {v['detail']}")
    sys.exit(0 if res["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
