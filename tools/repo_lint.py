#!/usr/bin/env python3
"""Executable repository linter replacing enforceable prose rules.

Checks:
  L1 (geometry-isolation): research/reasoning_geometry/ never imports legacy m1_llm / research.clean.
  L2 (determinism-and-grad): no torch.svd_lowrank, no top-level torch.set_grad_enabled(False),
                             no unguarded torch.cuda.is_bf16_supported() without get_device_capability,
                             no sorted(ranked)[:k] index-slice bug.
  L3 (gpu-mac-floor): no banned slow/incompatible GPU names in Slurm constraint strings.
  L4 (cale-machine-agnostic): core Cale runtime logic never hardcodes device names or model layer/size counts.
  L5 (cale-brand-and-ux): consumer UI components obey brand contrast (no white-on-carrot),
                          keep Leaf green off theme controls, and hide technical jargon.
  L6 (cli-artifact-checks): optional --uva-script, --check-discord, --check-mp4 gates.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cale.brand.tokens import (
    CARROT,
    FORBIDDEN_CONSUMER_JARGON,
    LEAF,
    ON_CARROT_TEXT,
    OUTLINE_BROWN,
    PALETTE,
    TOKENS_PATH,
)
from tools.gpu_policy import BANNED_GPUS, MAX_UPLOAD_MIB

FORBIDDEN_GEOMETRY_IMPORTS = ("m1_llm", "fast_lab_utils", "research.clean")
BANNED_DEVICE_NAMES_IN_CALE = re.compile(r"\b(MX150|RTX\s*\d{4}|i7-8550U|Apple\s+M[1-9]|GTX\s*1080)\b", re.IGNORECASE)
CONSTRAINT_DELIM = re.compile(r"\|")
RANKED_VAR_NAMES = re.compile(r"(ranked|order|idx|indices|top)", re.IGNORECASE)
DISCORD_MAX_CHARS = 1900
MP4_MAX_MIB = 8.0


@dataclass(frozen=True)
class LintIssue:
    rule: str
    path: str
    line: int
    message: str

    def format(self) -> str:
        return f"[{self.rule}] {self.path}:{self.line}: {self.message}"


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def lint_python_file(path: Path, root: Path, *, check_isolation: bool = False, check_uva: bool = False) -> list[LintIssue]:
    issues: list[LintIssue] = []
    rel = _rel(path, root)
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [LintIssue("syntax", rel, exc.lineno or 1, f"SyntaxError: {exc.msg}")]

    # L1: Isolation for research/reasoning_geometry/
    if check_isolation:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(bad in alias.name for bad in FORBIDDEN_GEOMETRY_IMPORTS):
                        issues.append(LintIssue(
                            "geometry-isolation", rel, node.lineno,
                            f"Forbidden legacy import '{alias.name}' inside isolated research/reasoning_geometry/."
                        ))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(bad in mod for bad in FORBIDDEN_GEOMETRY_IMPORTS):
                    issues.append(LintIssue(
                        "geometry-isolation", rel, node.lineno,
                        f"Forbidden legacy import from '{mod}' inside isolated research/reasoning_geometry/."
                    ))

    # L7: UVA cluster has no scipy in conda env
    if check_uva:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "scipy" or alias.name.startswith("scipy."):
                        issues.append(LintIssue(
                            "no-scipy-on-uva", rel, node.lineno,
                            "UVA cluster conda env has no scipy; use pure PyTorch equivalents."
                        ))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "scipy" or mod.startswith("scipy."):
                    issues.append(LintIssue(
                        "no-scipy-on-uva", rel, node.lineno,
                        "UVA cluster conda env has no scipy; use pure PyTorch equivalents."
                    ))

    # L2a: Module-level torch.set_grad_enabled(False) breaks downstream importers
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            chain = _attr_chain(stmt.value.func)
            if chain.endswith("set_grad_enabled") and stmt.value.args:
                arg0 = stmt.value.args[0]
                if isinstance(arg0, ast.Constant) and arg0.value is False:
                    issues.append(LintIssue(
                        "determinism-and-grad", rel, stmt.lineno,
                        "Module-level torch.set_grad_enabled(False) silently disables autograd on import; use @torch.no_grad() or place inside main()."
                    ))

    # L2b: torch.svd_lowrank uses hidden torch.randn sketching
    has_cap_check = "get_device_capability" in source or "supports_native_bf16" in source or "safe_best_dtype" in source
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            chain = _attr_chain(node.func)
            if chain.endswith("svd_lowrank"):
                issues.append(LintIssue(
                    "determinism-and-grad", rel, node.lineno,
                    "torch.svd_lowrank calls torch.randn internally; use exact deterministic torch.linalg.svd/eigh or fixed-init power iteration."
                ))
            if chain.endswith("is_bf16_supported") and not has_cap_check:
                issues.append(LintIssue(
                    "gpu-safety", rel, node.lineno,
                    "Unguarded torch.cuda.is_bf16_supported() crashes Turing RTX 6000 (sm_75); gate on get_device_capability()[0] >= 8 or use tools.gpu_policy.supports_native_bf16()."
                ))
        # L2c: sorted(ranked)[:k] bug (sorts before taking top-k)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call):
            if _attr_chain(node.value.func) == "sorted" and node.value.args:
                arg0 = node.value.args[0]
                if isinstance(arg0, ast.Name) and RANKED_VAR_NAMES.search(arg0.id):
                    if isinstance(node.slice, ast.Slice) and node.slice.upper is not None:
                        issues.append(LintIssue(
                            "topk-slice-order", rel, node.lineno,
                            f"sorted({arg0.id})[:k] sorts BEFORE slicing top-k; use sorted({arg0.id}[:k]) or tools.gpu_policy.safe_topk_sorted_indices()."
                        ))
        # L3: Banned GPU names in pipe-delimited Slurm constraint string literals
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and CONSTRAINT_DELIM.search(node.value):
            tokens = [t.strip().lower() for t in node.value.split("|")]
            if any(t in BANNED_GPUS for t in tokens):
                bad = [t for t in tokens if t in BANNED_GPUS]
                issues.append(LintIssue(
                    "gpu-mac-floor", rel, node.lineno,
                    f"Banned slow/incompatible GPU(s) {bad} in Slurm constraint string '{node.value}'."
                ))

    return issues


def lint_cale_runtime(root: Path) -> list[LintIssue]:
    """L4: Core Cale runtime files stay machine-agnostic (no hardcoded device names)."""
    issues: list[LintIssue] = []
    for rel_str in ("cale/choose.py", "cale/goals.py", "cale/predict.py", "cale/batching.py"):
        p = root / rel_str
        if not p.is_file():
            continue
        source = p.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source, filename=str(p))
        except SyntaxError as exc:
            issues.append(LintIssue("syntax", rel_str, exc.lineno or 1, str(exc)))
            continue
        for node in ast.walk(tree):
            # Inspect string literals only (ignoring docstrings/comments)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Skip long module/function docstrings (> 120 chars)
                if len(node.value) > 120:
                    continue
                m = BANNED_DEVICE_NAMES_IN_CALE.search(node.value)
                if m:
                    issues.append(LintIssue(
                        "cale-machine-agnostic", rel_str, node.lineno,
                        f"Hardcoded device name '{m.group(0)}' inside machine-agnostic runtime code."
                    ))
    return issues


def _strip_js_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def lint_cale_brand_and_ui(root: Path) -> list[LintIssue]:
    """L5: Enforce brand palette tokens, contrast rule, and jargon-free consumer UI."""
    issues: list[LintIssue] = []

    # Verify tokens.json matches tokens.py exports
    raw = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
    if raw["palette"] != PALETTE or ON_CARROT_TEXT != OUTLINE_BROWN:
        issues.append(LintIssue("cale-brand", "cale/brand/tokens.py", 1, "Brand tokens out of sync with tokens.json."))

    jsx_dir = root / "cale" / "anythingllm"
    if jsx_dir.is_dir():
        for jsx in sorted(jsx_dir.glob("*.jsx")):
            rel = _rel(jsx, root)
            raw_text = jsx.read_text(encoding="utf-8", errors="replace")
            cleaned = _strip_js_comments(raw_text)
            for lineno, line in enumerate(cleaned.splitlines(), start=1):
                low = line.lower()
                # White text on Carrot orange element (distinguish #fff white from #fff1d6 Cream!)
                if CARROT.lower() in low and ("bg-[#f58a1f]" in low or "background" in low):
                    if re.search(r"text-white|#ffffff(?![0-9a-f])|#fff(?![0-9a-f])|color:\s*white", low):
                        issues.append(LintIssue(
                            "cale-brand-contrast", rel, lineno,
                            f"White text on Carrot orange ({CARROT}) is forbidden; use Outline Brown ({OUTLINE_BROWN})."
                        ))
                # Recurring ablation failure: parsing fetch().then(r => r.json()) without checking r.ok
                if re.search(r"\.then\(\s*\(?\s*(\w+)\s*\)?\s*=>\s*\1\.json\(\)", line):
                    issues.append(LintIssue(
                        "cale-jsx-fetch-ok", rel, lineno,
                        "Check response.ok before calling .json() on fetch() responses."
                    ))
                # Leaf green used as UI theme color
                if LEAF.lower() in low and any(k in low for k in ("bg-[", "accent-[", "background", "text-[")):
                    issues.append(LintIssue(
                        "cale-brand-palette", rel, lineno,
                        f"Leaf green ({LEAF}) is for carrot mascot leaves only, never a UI theme color."
                    ))

            # Check consumer-visible strings (title=, aria-label=, and JSX inner text >...<)
            visible_spans: list[tuple[int, str]] = []
            for lineno, line in enumerate(cleaned.splitlines(), start=1):
                for m in re.finditer(r'(?:title|aria-label|placeholder)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')', line):
                    visible_spans.append((lineno, m.group(1) or m.group(2) or ""))
                for m in re.finditer(r">\s*([^<>{}]+?)\s*<", line):
                    txt = m.group(1).strip()
                    if txt:
                        visible_spans.append((lineno, txt))
            for lineno, txt in visible_spans:
                low_txt = txt.lower()
                for term in FORBIDDEN_CONSUMER_JARGON:
                    if term in low_txt:
                        issues.append(LintIssue(
                            "cale-consumer-jargon", rel, lineno,
                            f"Forbidden technical jargon '{term}' in consumer-visible UI string: {txt!r}"
                        ))
                # Standalone word "model" in consumer UI
                if re.search(r"\bmodels?\b", low_txt):
                    issues.append(LintIssue(
                        "cale-consumer-jargon", rel, lineno,
                        f"Consumer UI must not use the word 'model': {txt!r}"
                    ))

    return issues


def lint_discord_post(path: Path) -> list[LintIssue]:
    text = path.read_text(encoding="utf-8")
    issues: list[LintIssue] = []
    if len(text) >= DISCORD_MAX_CHARS:
        issues.append(LintIssue(
            "discord-limit", str(path), 1,
            f"Discord post is {len(text)} chars (must be < {DISCORD_MAX_CHARS}; hard cap 2,000)."
        ))
    for lineno, line in enumerate(text.splitlines(), start=1):
        if "\u2014" in line:
            issues.append(LintIssue("discord-style", str(path), lineno, "Em dash (\u2014) is forbidden in public Discord posts."))
        if re.search(r"\(for ml folks\)", line, re.IGNORECASE):
            issues.append(LintIssue("discord-style", str(path), lineno, "Tacked-on '(For ML folks)' jargon block is forbidden."))
    return issues


def lint_mp4_size(path: Path) -> list[LintIssue]:
    if not path.is_file():
        return [LintIssue("mp4-limit", str(path), 1, "Video file does not exist.")]
    mib = path.stat().st_size / (1024.0 * 1024.0)
    if mib >= MP4_MAX_MIB:
        return [LintIssue("mp4-limit", str(path), 1, f"Video is {mib:.2f} MiB (must be < {MP4_MAX_MIB} MiB for Discord).")]
    return []


def run_repo_lint(root: Path = ROOT) -> list[LintIssue]:
    issues: list[LintIssue] = []
    geom_dir = root / "research" / "reasoning_geometry"
    if geom_dir.is_dir():
        for py in sorted(geom_dir.glob("*.py")):
            issues.extend(lint_python_file(py, root, check_isolation=True, check_uva=True))
    issues.extend(lint_cale_runtime(root))
    issues.extend(lint_cale_brand_and_ui(root))
    return issues


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run executable repository guards.")
    ap.add_argument("--root", type=Path, default=ROOT, help="Repository root to lint.")
    ap.add_argument("--uva-script", type=Path, action="append", default=[], help="Extra UVA Python script to lint.")
    ap.add_argument("--check-discord", type=Path, action="append", default=[], help="Discord post file to lint.")
    ap.add_argument("--check-mp4", type=Path, action="append", default=[], help="MP4 video file to size-check.")
    args = ap.parse_args(argv)

    issues = run_repo_lint(args.root)
    for p in args.uva_script:
        issues.extend(lint_python_file(p, args.root, check_isolation=False, check_uva=True))
        if p.is_file() and (p.stat().st_size / (1024 * 1024)) > MAX_UPLOAD_MIB:
            issues.append(LintIssue("uva-upload-cap", str(p), 1, f"Exceeds {MAX_UPLOAD_MIB} MiB safe upload cap."))
    for p in args.check_discord:
        issues.extend(lint_discord_post(p))
    for p in args.check_mp4:
        issues.extend(lint_mp4_size(p))

    if issues:
        for issue in issues:
            print(issue.format(), file=sys.stderr)
        print(f"repo_lint FAILED: {len(issues)} issue(s).", file=sys.stderr)
        return 1
    print("repo_lint OK (0 issues).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
