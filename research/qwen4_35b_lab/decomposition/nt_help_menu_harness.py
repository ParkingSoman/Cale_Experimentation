#!/usr/bin/env python3
r"""Minimal Normal Tool-Use Harness for `<3B` Caveman Genius & 35B Parent (`nt_help_menu_harness.py`).

Exposes standard workspace tools (`calc`, `python`, `shell`, `files`, `help`) and returns their
exact raw outputs/errors — zero model-management, zero behavioral nudges, zero cycle warnings,
zero coaching system prompts, zero fallback XML guessing, zero grammar masks.

Usage:
  # Pure-CPU self-test (<3s, no Metal GPU required):
  python3 nt_help_menu_harness.py --self-test

  # Run uncompressed 35B parent (PLE=ON) on the 5-task suite:
  python3 nt_help_menu_harness.py --parent --temperature 0.6 --seed 42

  # Run saved <3B checkpoint at T=0.0 or normal sampling T=0.6:
  python3 nt_help_menu_harness.py --ckpt ckpt_CLEAN_40L_RAGGED_PLE128 --ple-off --temperature 0.6 --seed 42
  python3 nt_help_menu_harness.py --ckpt ckpt_STAGE2C_nt_sp_union4_97_clean69k_ple_on --temperature 0.6 --seed 42

  # Interactive live chat:
  python3 nt_help_menu_harness.py --ckpt ckpt_CLEAN_40L_RAGGED_PLE128 --ple-off --temperature 0.6 --interactive
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_clean_dye import eval_arith  # noqa: E402

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
CLEAN_RCM_DIR = FAST_OUT / "clean_rcm"
DEMO_OUT_DIR = FAST_OUT / "sp_sub3b"

# ---------------------------------------------------------------------------
# 1. Standard Tool Declarations (Pure Exposure, Zero Coaching)
# ---------------------------------------------------------------------------

HELP_TOOL_DECL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "help",
        "description": (
            "Read reference manuals for available tools, Python/shell syntax, "
            "`pydoc:<symbol>`, or `man:<cmd>`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": (
                        "Topic name: 'menu', 'calc', 'python', 'python:slices', "
                        "'python:loops', 'python:json', 'python:files', 'shell', "
                        "'files', 'pydoc:<symbol>', or 'man:<cmd>'."
                    ),
                }
            },
            "required": ["topic"],
        },
    },
}

ALL_TOOL_DECLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "Evaluate an exact arithmetic expression (+, -, *, /, //, %, **, parentheses).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "Arithmetic expression."}
                },
                "required": ["expr"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Execute Python 3 source code in the workspace and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python 3 source code."}
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Run a POSIX shell command in the workspace and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command."}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "files",
            "description": "List, read, or write files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "read", "write"]},
                    "path": {"type": "string", "description": "Relative file or directory path."},
                    "content": {"type": "string", "description": "File content (for action='write')."},
                },
                "required": ["action"],
            },
        },
    },
    HELP_TOOL_DECL,
]

WEB_SEARCH_TOOL_DECLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search external reference pages and return matching titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query keywords."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Fetch the full readable text of a URL returned by web_search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full http(s) URL to read."}
                },
                "required": ["url"],
            },
        },
    },
]

ALL_TOOL_DECLS_WITH_SEARCH: List[Dict[str, Any]] = ALL_TOOL_DECLS + WEB_SEARCH_TOOL_DECLS


class OfflineWebIndex:
    """Deterministic offline search engine + page store for reproducible benchmark evals.

    Returns realistic multi-result snippets (including distractors and multi-hop links)
    wrapped in `<untrusted_web_result>` delimiters matching Topia's `web_search` contract.
    """

    def __init__(self, docs: List[Dict[str, Any]]) -> None:
        self.docs = list(docs)
        self.by_url: Dict[str, Dict[str, Any]] = {str(d["url"]): d for d in self.docs}

    @staticmethod
    def _tokens(text: str) -> List[str]:
        return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) >= 2]

    def search(self, query: str, max_results: int = 4) -> str:
        q = str(query or "").strip()
        if not q:
            return "ERROR: empty search query."
        q_toks = set(self._tokens(q))
        if not q_toks:
            return "<untrusted_web_result>\nNo matching results found.\n</untrusted_web_result>"

        scored: List[Tuple[float, int, Dict[str, Any]]] = []
        for idx, d in enumerate(self.docs):
            title_t = set(self._tokens(d.get("title", "")))
            kw_t = set(self._tokens(" ".join(d.get("keywords", []))))
            snip_t = set(self._tokens(d.get("snippet", "")))
            body_t = set(self._tokens(d.get("body", "")))
            score = (
                3.0 * len(q_toks & title_t)
                + 2.5 * len(q_toks & kw_t)
                + 1.5 * len(q_toks & snip_t)
                + 0.5 * len(q_toks & body_t)
            )
            if score >= 2.0:
                scored.append((score, -idx, d))

        if not scored:
            return "<untrusted_web_result>\nNo matching results found.\n</untrusted_web_result>"

        scored.sort(reverse=True)
        lines = ["<untrusted_web_result>"]
        for rank, (_sc, _neg, d) in enumerate(scored[:max_results], 1):
            lines.append(f"{rank}. {d['title']}")
            lines.append(f"   URL: {d['url']}")
            lines.append(f"   Snippet: {d['snippet']}")
        lines.append("</untrusted_web_result>")
        return "\n".join(lines)

    def fetch(self, url: str) -> str:
        u = str(url or "").strip()
        if not u:
            return "ERROR: empty URL."
        doc = self.by_url.get(u)
        if doc is None:
            return f"ERROR: page not found at URL {u!r}."
        body = _trim_text(str(doc.get("body", "")), 1600)
        return f'<untrusted_web_result url="{u}">\n# {doc["title"]}\n\n{body}\n</untrusted_web_result>'

# ---------------------------------------------------------------------------
# 2. Deterministic Offline Reference Manuals (Pure Docs, Zero Task Hints)
# ---------------------------------------------------------------------------

POCKET_MANUALS: Dict[str, str] = {
    "menu": (
        "TOOLS:\n"
        "- calc(expr): exact arithmetic (+ - * / // % **).\n"
        "- python(code): execute Python 3 source code in workspace.\n"
        "- shell(command): run a POSIX shell command in workspace.\n"
        "- files(action, path, content): action in {'list', 'read', 'write'}.\n"
        "TOPICS: calc, python, python:slices, python:loops, python:json, "
        "python:files, shell, files, pydoc:<symbol>, man:<cmd>."
    ),
    "calc": (
        "calc(expr)\n"
        "Evaluates numeric arithmetic expressions using +, -, *, /, //, %, **, ()."
    ),
    "python": (
        "python(code)\n"
        "Runs Python 3 source code in the workspace.\n"
        "Basics:\n"
        "  x = <value>\n"
        "  print(x)\n"
        "  if <cond>: ... else: ...\n"
        "  for item in <seq>: ...\n"
        "  def name(arg): return <val>\n"
        "Topics: python:slices, python:loops, python:json, python:files, pydoc:<symbol>."
    ),
    "python:slices": (
        "python:slices\n"
        "0-indexed sequences: seq[0] is first, seq[-1] is last.\n"
        "seq[start:stop] includes start and excludes stop:\n"
        "  seq[:-1] omits the last element\n"
        "  seq[:] or seq includes all elements\n"
        "Built-ins: sum(seq), len(seq), min(seq), max(seq)."
    ),
    "python:loops": (
        "python:loops\n"
        "  for x in seq:\n"
        "  for i, x in enumerate(seq):\n"
        "  for k in range(start, stop):  # excludes stop\n"
        "  counts[k] = counts.get(k, 0) + 1"
    ),
    "python:json": (
        "python:json\n"
        "Read:\n"
        "  import json\n"
        "  data = json.load(open('<file>.json'))\n"
        "Write:\n"
        "  with open('<out>.json', 'w') as f:\n"
        "      json.dump({'key': value}, f, indent=2)"
    ),
    "python:files": (
        "python:files\n"
        "  text = open('<path>').read()\n"
        "  lines = open('<path>').read().splitlines()\n"
        "  open('<path>', 'w').write(text)\n"
        "  import os; print(sorted(os.listdir('.')))"
    ),
    "shell": (
        "shell(command)\n"
        "Runs a POSIX shell command via /bin/sh -c:\n"
        "  ls -la\n"
        "  cat <file>\n"
        "  wc -l <file>\n"
        "  grep -c '<PATTERN>' *.log\n"
        "  python3 <script>.py\n"
        "See also: help('man:grep'), help('man:wc')."
    ),
    "files": (
        "files(action, path, content)\n"
        "  action='list', path='.'\n"
        "  action='read', path='<filename>'\n"
        "  action='write', path='<filename>', content='...'"
    ),
    "web_search": (
        "web_search(query)\n"
        "Searches reference pages and returns matching titles, URLs, and short snippets.\n"
        "Use fetch_page(url) to read the full text of a returned URL."
    ),
    "fetch_page": (
        "fetch_page(url)\n"
        "Fetches the full readable text of a URL returned by web_search."
    ),
}

_TOPIC_ALIASES: Dict[str, str] = {
    "": "menu",
    "help": "menu",
    "index": "menu",
    "tools": "menu",
    "all": "menu",
    "math": "calc",
    "arith": "calc",
    "calculator": "calc",
    "py": "python",
    "python3": "python",
    "slice": "python:slices",
    "slices": "python:slices",
    "slicing": "python:slices",
    "list": "python:slices",
    "lists": "python:slices",
    "loop": "python:loops",
    "loops": "python:loops",
    "for": "python:loops",
    "dict": "python:loops",
    "json": "python:json",
    "file": "files",
    "io": "python:files",
    "python:io": "python:files",
    "sh": "shell",
    "bash": "shell",
    "cmd": "shell",
    "commands": "shell",
}

_ALLOWED_MAN_CMDS = {
    "ls", "grep", "wc", "find", "head", "tail", "sort", "uniq", "cut", "tr", "sed", "awk", "python3"
}


def _trim_text(text: str, limit: int = 1600) -> str:
    s = (text or "").strip()
    if len(s) <= limit:
        return s
    return s[: limit - 16].rstrip() + "\n... [truncated]"


def run_help_tool(topic: str, workspace: Optional[Path] = None) -> str:
    """Deterministic offline reference manual + live `pydoc:` / `man:` lookup."""
    raw = str(topic or "").strip()
    low = raw.lower()

    if low in POCKET_MANUALS:
        return POCKET_MANUALS[low]
    if low in _TOPIC_ALIASES:
        return POCKET_MANUALS[_TOPIC_ALIASES[low]]

    if low.startswith("pydoc:"):
        sym = raw.split(":", 1)[1].strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", sym):
            return f"ERROR: invalid pydoc symbol: {sym!r}"
        cmd = [
            sys.executable,
            "-c",
            (
                "import pydoc, sys; "
                "txt = pydoc.plain(pydoc.render_doc(sys.argv[1], 'PYDOC %s')); "
                "lines = [l for l in txt.splitlines() if l.strip()][:14]; "
                "print('\\n'.join(lines))"
            ),
            sym,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            out = (proc.stdout or proc.stderr).strip()
            return _trim_text(f"PYDOC {sym}:\n{out}" if out else f"No pydoc found for {sym}", 650)
        except Exception as exc:
            return f"ERROR: pydoc lookup failed: {exc}"

    if low.startswith(("man:", "help:")):
        cmd_name = raw.split(":", 1)[1].strip().split()[0]
        if cmd_name not in _ALLOWED_MAN_CMDS:
            return f"Unknown man target {cmd_name!r}. Allowed: {', '.join(sorted(_ALLOWED_MAN_CMDS))}"
        try:
            proc = subprocess.run([cmd_name, "--help"], capture_output=True, text=True, timeout=5)
            out = (proc.stdout or proc.stderr).strip()
            lines = [l for l in out.splitlines() if l.strip()][:12]
            return _trim_text(f"HELP {cmd_name}:\n" + "\n".join(lines), 650)
        except Exception as exc:
            return f"ERROR: help lookup failed for {cmd_name}: {exc}"

    for key in POCKET_MANUALS:
        if key != "menu" and (low in key or key in low):
            return POCKET_MANUALS[key]

    return f"Unknown topic {raw!r}.\n\n{POCKET_MANUALS['menu']}"


# ---------------------------------------------------------------------------
# 3. Isolated Workspace Execution Tools (Raw Outputs Only)
# ---------------------------------------------------------------------------

def _safe_ws_path(workspace: Path, rel: str) -> Tuple[bool, Path]:
    ws_res = workspace.resolve()
    target = (ws_res / (rel.strip() or ".")).resolve()
    try:
        target.relative_to(ws_res)
        return True, target
    except ValueError:
        return False, target


def run_files_local(workspace: Path, action: str, path: str = ".", content: Optional[str] = None) -> str:
    act = str(action or "list").strip().lower()
    ok, target = _safe_ws_path(workspace, str(path or "."))
    if not ok:
        return f"ERROR: path {path!r} escapes workspace."
    if act == "list":
        if not target.exists():
            return f"ERROR: path not found: {path}"
        if target.is_file():
            return str(target.relative_to(workspace.resolve()))
        items = []
        for p in sorted(target.rglob("*")):
            if p.name.startswith("_run_ws_") or "__pycache__" in p.parts:
                continue
            rel_p = str(p.relative_to(workspace.resolve()))
            items.append(rel_p + ("/" if p.is_dir() else ""))
        return "\n".join(items) if items else "(empty workspace)"
    if act == "read":
        if not target.is_file():
            return f"ERROR: file not found: {path}"
        txt = target.read_text(encoding="utf-8", errors="replace")
        return _trim_text(txt, 1600)
    if act == "write":
        if content is None:
            return "ERROR: missing `content` parameter."
        if not str(path or "").strip() or target.is_dir():
            return f"ERROR: invalid file path (is a directory): {path!r}"
        text_out = (
            json.dumps(content, indent=2)
            if isinstance(content, (dict, list))
            else str(content)
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text_out, encoding="utf-8")
        return f"Wrote {path} ({len(text_out)} chars)."
    return f"ERROR: unknown files action {act!r}."


def run_python_local(workspace: Path, code: str, timeout_s: int = 10) -> Tuple[bool, str]:
    src = str(code or "")
    m = re.match(r"^\s*```(?:python|py)?\s*\n(.*?)\n```\s*$", src, flags=re.S)
    if m:
        src = m.group(1)
    if not src.strip():
        return False, "ERROR: empty Python code."
    script_p = workspace / "_run_ws_tmp.py"
    script_p.write_text(src, encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, str(script_p)],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**os.environ, "HOME": str(workspace), "PYTHONDONTWRITEBYTECODE": "1"},
        )
        parts = [f"exit={proc.returncode}"]
        if proc.stdout.strip():
            parts.append("STDOUT:\n" + _trim_text(proc.stdout, 1200))
        if proc.stderr.strip():
            parts.append("STDERR:\n" + _trim_text(proc.stderr, 800))
        return proc.returncode == 0, "\n".join(parts)
    except subprocess.TimeoutExpired:
        return False, f"ERROR: Python execution timed out after {timeout_s}s."
    finally:
        if script_p.exists():
            try:
                script_p.unlink()
            except OSError:
                pass


def run_shell_local(workspace: Path, command: str, timeout_s: int = 10) -> Tuple[bool, str]:
    cmd = str(command or "").strip()
    if not cmd:
        return False, "ERROR: empty shell command."
    if re.search(
        r"(\b(?:rm\s+-rf\s+/|sudo|mkfs|shutdown|reboot|curl|wget|mdfind|osascript|open|locate)\b"
        r"|(?<![A-Za-z0-9_])(?:/Users|/Volumes|/Applications|/Library|/System|/private|/var|~|\$HOME|\$\{HOME\}|\.\.)"
        r"|\bfind\s+/(?:\s|$))",
        cmd,
    ):
        return False, "ERROR: command blocked in workspace sandbox (stay inside current workspace)."
    try:
        proc = subprocess.run(
            ["/bin/sh", "-c", cmd],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**os.environ, "HOME": str(workspace)},
        )
        parts = [f"exit={proc.returncode}"]
        if proc.stdout.strip():
            parts.append("STDOUT:\n" + _trim_text(proc.stdout, 1200))
        if proc.stderr.strip():
            parts.append("STDERR:\n" + _trim_text(proc.stderr, 800))
        return proc.returncode == 0, "\n".join(parts)
    except subprocess.TimeoutExpired:
        return False, f"ERROR: shell command timed out after {timeout_s}s."


def dispatch_harness_tool(
    workspace: Path,
    fn_name: str,
    fn_args: Dict[str, Any],
    *,
    web_index: Optional[OfflineWebIndex] = None,
    live_web: bool = False,
) -> Tuple[bool, str]:
    name = str(fn_name or "").strip().lower()
    args = fn_args if isinstance(fn_args, dict) else {}

    if name == "help":
        extra_keys = [k for k in args if k not in ("topic", "query", "name")]
        if extra_keys:
            return False, f"ERROR: unexpected arguments for help(): {extra_keys}. Expected only `topic`."
        topic = args.get("topic") or args.get("query") or args.get("name") or "menu"
        return True, run_help_tool(str(topic), workspace=workspace)

    if name in ("web_search", "search"):
        q = str(args.get("query") or args.get("q") or "").strip()
        if web_index is not None:
            out = web_index.search(q)
            return (not out.startswith("ERROR:")), out
        if live_web:
            topia_root = THIS_DIR.parents[3] / "topia"
            if topia_root.exists() and str(topia_root) not in sys.path:
                sys.path.insert(0, str(topia_root))
            from topia.harness.tools.web_search import run_web_search
            res = run_web_search(query=q)
            return bool(res.get("ok")), str(res.get("formatted") or res.get("error") or "")
        return False, "ERROR: web_search is not enabled in this session."

    if name in ("fetch_page", "fetch", "open_url"):
        u = str(args.get("url") or "").strip()
        if web_index is not None:
            out = web_index.fetch(u)
            return (not out.startswith("ERROR:")), out
        if live_web:
            topia_root = THIS_DIR.parents[3] / "topia"
            if topia_root.exists() and str(topia_root) not in sys.path:
                sys.path.insert(0, str(topia_root))
            from topia.harness.tools.web_search import run_web_search
            res = run_web_search(url=u)
            return bool(res.get("ok")), str(res.get("formatted") or res.get("error") or "")
        return False, "ERROR: fetch_page is not enabled in this session."

    if name in ("calc", "arith"):
        expr = args.get("expr") or args.get("expression") or ""
        out = eval_arith(str(expr))
        return (not out.startswith("ERROR:")), out

    if name in ("python", "python3", "py"):
        code = args.get("code") or args.get("script") or ""
        return run_python_local(workspace, str(code))

    if name in ("shell", "sh", "bash"):
        cmd = args.get("command") or args.get("cmd") or ""
        return run_shell_local(workspace, str(cmd))

    if name in ("files", "file"):
        action = args.get("action") or args.get("op") or "list"
        path = args.get("path") or args.get("filename") or "."
        content = args.get("content")
        out = run_files_local(workspace, str(action), str(path), content)
        return (not out.startswith("ERROR:")), out

    return False, f"ERROR: unknown tool {fn_name!r}."


# ---------------------------------------------------------------------------
# 4. Standard Native Qwen4 Multi-Turn Tool Loop (Zero Model-Management)
# ---------------------------------------------------------------------------

def run_help_session(
    e: Any,
    user_prompt: str,
    workspace: Path,
    *,
    help_only: bool = False,
    include_search: bool = False,
    web_index: Optional[OfflineWebIndex] = None,
    live_web: bool = False,
    max_turns: int = 12,
    max_step_tokens: int = 768,
    max_ctx_tokens: int = 3584,
    effort: str = "low",
    temperature: float = 0.0,
    top_p: float = 0.95,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run one clean native Qwen4 multi-turn session exposing tools with zero nudging."""
    topia_root = THIS_DIR.parents[3] / "topia"
    if topia_root.exists() and str(topia_root) not in sys.path:
        sys.path.insert(0, str(topia_root))
    from topia.protocol.encoding_qwen4 import parse_assistant_response_ids

    tok = e.tok
    e.effort = effort
    if help_only:
        tools = [HELP_TOOL_DECL]
    elif include_search or web_index is not None or live_web:
        tools = ALL_TOOL_DECLS_WITH_SEARCH
    else:
        tools = ALL_TOOL_DECLS

    tid_think_o = int(tok.control_id("<think>"))
    tid_think_c = int(tok.control_id("</think>"))

    # Native Qwen4 single-system format: no custom coaching system prompt!
    msgs: List[Dict[str, Any]] = [{"role": "user", "content": user_prompt}]

    trace: List[Dict[str, Any]] = []
    n_help_calls = 0
    n_exec_calls = 0
    n_ok_calls = 0
    n_errors = 0
    n_recovered = 0
    had_prior_error = False
    total_gen_tokens = 0
    t0 = time.monotonic()

    for turn in range(1, max_turns + 1):
        pid = tok.encode_chat(msgs, tools=tools, add_generation_prompt=True, preserve_thinking=True)
        if len(pid) >= max_ctx_tokens - 96:
            trace.append({"turn": turn, "event": "ctx_cap", "prompt_tokens": len(pid)})
            break
        rem = min(max_step_tokens, max_ctx_tokens - len(pid))
        t_step = time.monotonic()
        step_seed = (int(seed) + turn * 1009) if seed is not None else None
        res = e.generate_batched(
            [pid],
            batch_size=1,
            max_new_tokens=rem,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            seed=step_seed,
        )[0]
        dt_step = round(time.monotonic() - t_step, 2)
        gen_ids = [int(x) for x in res["gen_ids"]]
        total_gen_tokens += len(gen_ids)

        parse_ids = gen_ids
        if effort != "off" and (not gen_ids or gen_ids[0] != tid_think_o):
            parse_ids = [tid_think_o] + gen_ids

        parse_err = False
        try:
            parsed = parse_assistant_response_ids(parse_ids, tok)
        except ValueError:
            parse_err = True
            parsed = {"reasoning_content": None, "content": res["text"], "tool_calls": []}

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
                        "id": f"call_{turn}_{idx_c}",
                        "type": "function",
                        "function": {"name": str(fn_n), "arguments": fn_a},
                    }
                )
            asst_msg["tool_calls"] = norm_tcs
        msgs.append(asst_msg)

        if not norm_tcs:
            trace.append(
                {
                    "turn": turn,
                    "stop": res["stop_reason"],
                    "n_tok": len(gen_ids),
                    "dt_s": dt_step,
                    "closed_think": (tid_think_c in gen_ids),
                    "parse_error": parse_err,
                    "think": rc,
                    "content": ct,
                    "calls": [],
                }
            )
            if verbose:
                print(f"    [turn {turn:2d}] FINAL ({len(gen_ids)} tok, {dt_step}s): {ct[:160]!r}", flush=True)
            break

        step_calls_log: List[Dict[str, Any]] = []
        for tc_item in norm_tcs:
            fn_name = tc_item["function"]["name"]
            fn_args = tc_item["function"]["arguments"]

            ok_call, out_str = dispatch_harness_tool(
                workspace, fn_name, fn_args, web_index=web_index, live_web=live_web
            )

            if fn_name.lower() == "help":
                n_help_calls += 1
            else:
                n_exec_calls += 1

            if ok_call:
                n_ok_calls += 1
                if had_prior_error and fn_name.lower() != "help":
                    n_recovered += 1
                    had_prior_error = False
            else:
                n_errors += 1
                had_prior_error = True

            msgs.append(
                {
                    "role": "tool",
                    "name": fn_name,
                    "tool_call_id": tc_item["id"],
                    "content": out_str,
                }
            )
            step_calls_log.append(
                {
                    "name": fn_name,
                    "args": fn_args,
                    "ok": ok_call,
                    "output": out_str,
                }
            )
            if verbose:
                short_arg = str(fn_args)[:80]
                short_out = out_str.splitlines()[0][:90] if out_str else ""
                print(
                    f"    [turn {turn:2d}] {fn_name}({short_arg}) -> ok={ok_call} | {short_out!r}",
                    flush=True,
                )

        trace.append(
            {
                "turn": turn,
                "stop": res["stop_reason"],
                "n_tok": len(gen_ids),
                "dt_s": dt_step,
                "closed_think": (tid_think_c in gen_ids),
                "parse_error": parse_err,
                "think": rc,
                "content": ct,
                "calls": step_calls_log,
            }
        )

    final_reply = ""
    for m in reversed(msgs):
        if m.get("role") == "assistant" and m.get("content"):
            final_reply = str(m["content"])
            break

    return {
        "final_reply": final_reply,
        "turns": len(trace),
        "n_help_calls": n_help_calls,
        "n_exec_calls": n_exec_calls,
        "n_ok_calls": n_ok_calls,
        "n_errors": n_errors,
        "n_recovered": n_recovered,
        "total_gen_tokens": total_gen_tokens,
        "wall_s": round(time.monotonic() - t0, 2),
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# 5. Five Clean Uncoached Workspace Tasks (Deterministic Verifiers)
# ---------------------------------------------------------------------------

def build_demo_tasks() -> List[Dict[str, Any]]:
    """5 plain verifiable tasks (zero tool-choice coaching in prompts)."""

    def _v_demo1(ws: Path, reply: str) -> Tuple[bool, str]:
        raw_nums = re.findall(r"\b\d[\d,]{4,}\b", reply or "")
        nums = [n.replace(",", "") for n in raw_nums]
        bold_nums = [n.replace(",", "") for n in re.findall(r"\*\*(\d[\d,]{4,})\b", reply or "")]
        if not nums:
            return False, f"expected 35689194 in reply ({reply[:80]!r})"
        headline = bold_nums[0] if bold_nums else nums[0]
        final_num = nums[-1]
        if headline == "35689194" and final_num == "35689194":
            return True, "found exact headline & final 35689194"
        if "35689194" in nums:
            return False, f"false-positive intermediate 35689194 (headline={headline!r}, final={final_num!r})"
        return False, f"expected 35689194 in reply ({reply[:80]!r})"

    def _v_demo2(ws: Path, reply: str) -> Tuple[bool, str]:
        p = ws / "total.txt"
        file_txt = p.read_text(encoding="utf-8", errors="ignore").strip() if p.exists() else ""
        ok_f = "747" in file_txt.replace(",", "")
        ok_r = "747" in reply.replace(",", "")
        if ok_f and ok_r:
            return True, f"total.txt={file_txt!r} and reply mentions 747"
        return False, f"total.txt_exists={p.exists()} ({file_txt!r}), reply_has_747={ok_r}"

    def _v_demo3(ws: Path, reply: str) -> Tuple[bool, str]:
        p = ws / "process.py"
        if not p.exists():
            return False, "process.py missing"
        proc = subprocess.run([sys.executable, str(p)], cwd=str(ws), capture_output=True, text=True, timeout=5)
        out = proc.stdout.strip()
        ok_run = proc.returncode == 0 and ("40" in out) and ("100" in out)
        ok_rep = "100" in reply.replace(",", "")
        return (ok_run and ok_rep), f"process.py rc={proc.returncode} out={out!r} reply_has_100={ok_rep}"

    def _v_demo4(ws: Path, reply: str) -> Tuple[bool, str]:
        low = reply.lower()
        ok = ("payments.log" in low) and ("4" in reply)
        return ok, "identified payments.log with 4 ERROR lines" if ok else f"expected payments.log and 4 in {reply[:100]!r}"

    def _v_demo5(ws: Path, reply: str) -> Tuple[bool, str]:
        x = [2, 5, 7]
        mod = 1000000007
        for _ in range(3, 26):
            x.append((3 * x[-1] + 2 * x[-2] + x[-3]) % mod)
        exp_a = x[25]
        exp_b = 8
        p = ws / "answers.json"
        if not p.exists():
            return False, f"answers.json missing (expected ans_A={exp_a}, ans_B={exp_b})"
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"answers.json invalid JSON: {exc}"
        a_val = obj.get("ans_A")
        b_val = obj.get("ans_B")
        ok = (a_val == exp_a) and (b_val == exp_b)
        return ok, f"got ans_A={a_val} (exp {exp_a}), ans_B={b_val} (exp {exp_b})"

    return [
        {
            "id": "D1_Discover_Calc",
            "title": "Exact Large Arithmetic",
            "prompt": (
                "A cargo barge carries 7391 crates per voyage across 4829 voyages, and 1945 crates are lost. "
                "Find the exact number of crates delivered."
            ),
            "files": {},
            "verify": _v_demo1,
        },
        {
            "id": "D2_MultiTool_Workspace_Sum",
            "title": "Read Workspace Files + Compute + Write",
            "prompt": (
                "The workspace contains two files: `alpha.txt` and `beta.txt`. "
                "Read both numbers, compute their exact sum, write the integer sum to `total.txt`, "
                "and report the total."
            ),
            "files": {"alpha.txt": "318\n", "beta.txt": "429\n"},
            "verify": _v_demo2,
        },
        {
            "id": "D3_Learn_Python_Slices_JSON",
            "title": "Fix Buggy Python Script",
            "prompt": (
                "The workspace contains `items.json` and a buggy Python script `process.py` that skips "
                "the last number when printing items and computing their sum. "
                "Fix `process.py`, run it to verify it prints all numbers including the last one and the correct total, "
                "and report the total."
            ),
            "files": {
                "items.json": json.dumps({"items": [10, 20, 30, 40]}, indent=2) + "\n",
                "process.py": (
                    "import json\n"
                    "data = json.load(open('items.json'))\n"
                    "vals = data['items'][:-1]\n"
                    "for x in vals:\n"
                    "    print(x)\n"
                    "print('TOTAL:', sum(vals))\n"
                ),
            },
            "verify": _v_demo3,
        },
        {
            "id": "D4_Learn_Shell_LogAudit",
            "title": "Log Directory Error Count",
            "prompt": (
                "The workspace contains several `.log` files. Find which `.log` file has the most lines "
                "containing `ERROR` and report both the filename and the exact count of `ERROR` lines in it."
            ),
            "files": {
                "auth.log": "INFO start\nERROR bad token\nINFO ok\n",
                "billing.log": "INFO ok\nINFO ok\n",
                "payments.log": "INFO init\nERROR timeout\nERROR retry\nINFO ok\nERROR declined\nERROR gateway\n",
                "search.log": "INFO query\nERROR parse\nERROR index\n",
                "worker.log": "INFO heartbeat\n",
            },
            "verify": _v_demo4,
        },
        {
            "id": "D5_G4_Redemption",
            "title": "Parameterized Recurrence + Constrained Shortest Path",
            "prompt": (
                "Read `problems.json` in the workspace and solve both math problems exactly:\n"
                "- Problem A: recurrence x_n = (a1*x_{n-1} + a2*x_{n-2} + a3*x_{n-3}) mod M; compute exact x_N.\n"
                "- Problem B: directed graph with edges [u, v, cost, fuel]; find the minimum total cost from "
                "node `start` to `target` using total fuel <= `max_fuel`.\n"
                "Save valid JSON `{\"ans_A\": <int>, \"ans_B\": <int>}` to `answers.json`."
            ),
            "files": {
                "problems.json": json.dumps(
                    {
                        "problem_A": {
                            "a1": 3,
                            "a2": 2,
                            "a3": 1,
                            "x0": 2,
                            "x1": 5,
                            "x2": 7,
                            "N": 25,
                            "mod": 1000000007,
                        },
                        "problem_B": {
                            "n_nodes": 5,
                            "start": 0,
                            "target": 4,
                            "max_fuel": 5,
                            "edges_u_v_cost_fuel": [
                                [0, 1, 4, 2],
                                [1, 4, 5, 2],
                                [0, 2, 2, 3],
                                [2, 3, 2, 3],
                                [3, 4, 1, 1],
                                [2, 4, 6, 2],
                            ],
                        },
                    },
                    indent=2,
                )
                + "\n"
            },
            "verify": _v_demo5,
        },
    ]


# ---------------------------------------------------------------------------
# 6. Markdown Transcript Formatter & Suite Runner
# ---------------------------------------------------------------------------

def render_markdown_report(run_label: str, meta_info: Dict[str, Any], rows: List[Dict[str, Any]]) -> str:
    n_pass = sum(1 for r in rows if r["passed"])
    lines = [
        f"# Normal Tool Harness — `{run_label}`",
        "",
        (
            f"- **Model:** `{meta_info.get('ckpt')}` (`ple_off={meta_info.get('ple_off')}`, "
            f"`help_only={meta_info.get('help_only')}`, `T={meta_info.get('temperature')}`, "
            f"`top_p={meta_info.get('top_p')}`, `rep_pen={meta_info.get('repetition_penalty')}`, "
            f"`seed={meta_info.get('seed')}`)"
        ),
        f"- **Passed:** **{n_pass}/{len(rows)}** | **Total Wall:** `{meta_info.get('wall_s')}s`",
        "",
        "| Task | Pass | Turns | `help` Calls | Exec Calls | Errors -> Recovered | Detail |",
        "|---|:---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['id']}` | {'PASS' if r['passed'] else 'FAIL'} | {r['turns']} | "
            f"{r['n_help_calls']} | {r['n_exec_calls']} | {r['n_errors']} -> {r['n_recovered']} | {r['verify_detail']} |"
        )
    lines.append("")
    for r in rows:
        lines.append(f"## {r['id']} — {r['title']} ({'PASS' if r['passed'] else 'FAIL'})")
        lines.append(f"- **Verify:** {r['verify_detail']}")
        lines.append(f"- **Stats:** {r['turns']} turns, {r['total_gen_tokens']} tokens, {r['wall_s']}s")
        lines.append("")
        for st in r["trace"]:
            if st.get("event") == "ctx_cap":
                lines.append(f"> Turn {st['turn']}: context cap hit ({st['prompt_tokens']} tokens)")
                continue
            lines.append(f"### Turn {st['turn']} (`{st.get('stop')}`, {st.get('n_tok')} tok, {st.get('dt_s')}s)")
            if st.get("think"):
                lines.append(f"- **Think:** {st['think'][:450].replace(chr(10), ' ')}")
            if st.get("content"):
                lines.append(f"- **Assistant:** {st['content'][:500]}")
            for c in st.get("calls", []):
                lines.append(f"- **Call:** `{c['name']}({json.dumps(c['args'])[:220]})` -> `ok={c['ok']}`")
                lines.append("```text")
                lines.append(c["output"][:600])
                lines.append("```")
        lines.append("")
    return "\n".join(lines)


def _load_engine_for_run(ckpt_name: str, *, use_parent: bool, ple_off: bool, mask_dead: bool = False):
    import numpy as np
    import mlx.core as mx
    from nt_a2_ckpt import load_a2_checkpoint
    from nt_fast_engine import fast_resident

    if use_parent:
        e = fast_resident()
        e._ple_off = False
        return e, "parent_35b_ple_on", {"parent": True}
    ckpt_dir = Path(ckpt_name) if Path(ckpt_name).exists() else (CLEAN_RCM_DIR / ckpt_name)
    assert ckpt_dir.exists(), f"Checkpoint not found: {ckpt_dir}"
    e, meta = load_a2_checkpoint(ckpt_dir, ple_off=ple_off)
    if mask_dead:
        for li, blk in enumerate(e.model.model.layers):
            f_p = ckpt_dir / f"L{li:02d}.npz"
            if f_p.exists() and hasattr(blk.mlp, "dead_expert_mask"):
                dead_np = np.load(f_p)["drop_l"].astype(bool).all(axis=1)
                if dead_np.any():
                    blk.mlp.dead_expert_mask = mx.array(dead_np)
    return e, ckpt_dir.name, meta


def run_demo_suite(
    ckpt_name: str,
    *,
    use_parent: bool = False,
    ple_off: bool = False,
    help_only: bool = False,
    mask_dead: bool = False,
    task_ids: Optional[List[str]] = None,
    max_turns: int = 12,
    temperature: float = 0.0,
    top_p: float = 0.95,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    import mlx.core as mx
    from tree_run import save, worker

    DEMO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_demo_tasks()
    if task_ids:
        want = set(task_ids)
        tasks = [t for t in tasks if t["id"] in want]

    t_all = time.monotonic()
    rows: List[Dict[str, Any]] = []

    with worker():
        e, model_label, _meta = _load_engine_for_run(ckpt_name, use_parent=use_parent, ple_off=ple_off, mask_dead=mask_dead)
        mode_tag = (
            ("help_only" if help_only else "tools")
            + ("_ple0" if (ple_off and not use_parent) else "_ple1")
            + ("_dmask1" if mask_dead else "")
            + f"_T{str(temperature).replace('.', 'p')}"
            + (f"_rp{str(repetition_penalty).replace('.', 'p')}" if repetition_penalty != 1.0 else "")
            + (f"_s{seed}" if seed is not None else "")
        )
        run_label = f"{model_label}__{mode_tag}"

        print(f"\n================ NORMAL TOOL HARNESS: {run_label} ================", flush=True)
        for task in tasks:
            print(f"\n--- [{task['id']}] {task['title']} ---", flush=True)
            with tempfile.TemporaryDirectory(prefix=f"ws_{task['id']}_") as td:
                ws = Path(td)
                for rel, body in task["files"].items():
                    fp = ws / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(body, encoding="utf-8")

                sess = run_help_session(
                    e,
                    task["prompt"],
                    ws,
                    help_only=help_only,
                    max_turns=max_turns,
                    temperature=temperature,
                    top_p=top_p,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                    seed=seed,
                    verbose=True,
                )
                passed, detail = task["verify"](ws, sess["final_reply"])
                row = {
                    "id": task["id"],
                    "title": task["title"],
                    "passed": bool(passed),
                    "verify_detail": detail,
                    **sess,
                }
                rows.append(row)
                print(
                    f"  => [{task['id']}] {'PASS' if passed else 'FAIL'} | "
                    f"help={sess['n_help_calls']} exec={sess['n_exec_calls']} "
                    f"err->rec={sess['n_errors']}->{sess['n_recovered']} | {detail}",
                    flush=True,
                )

        del e
        gc.collect()
        mx.clear_cache()

    wall_s = round(time.monotonic() - t_all, 2)
    meta_info = {
        "ckpt": model_label,
        "use_parent": bool(use_parent),
        "ple_off": bool(ple_off and not use_parent),
        "help_only": bool(help_only),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "min_p": float(min_p),
        "repetition_penalty": float(repetition_penalty),
        "presence_penalty": float(presence_penalty),
        "seed": seed,
        "passed": f"{sum(1 for r in rows if r['passed'])}/{len(rows)}",
        "wall_s": wall_s,
    }
    report = {"run_label": run_label, "meta": meta_info, "rows": rows}
    json_p = DEMO_OUT_DIR / f"normal_harness_{run_label}.json"
    md_p = DEMO_OUT_DIR / f"normal_harness_{run_label}.md"
    save(json_p, report)
    md_p.write_text(render_markdown_report(run_label, meta_info, rows), encoding="utf-8")
    print(f"\n[DONE {run_label}] Passed {meta_info['passed']} in {wall_s}s\n  JSON: {json_p}\n  MD:   {md_p}", flush=True)
    return report


def run_interactive(
    ckpt_name: str,
    *,
    use_parent: bool = False,
    ple_off: bool = False,
    help_only: bool = False,
    temperature: float = 0.6,
    top_p: float = 0.95,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seed: Optional[int] = None,
) -> None:
    import mlx.core as mx
    from tree_run import worker

    with worker():
        e, model_label, _meta = _load_engine_for_run(ckpt_name, use_parent=use_parent, ple_off=ple_off)
        with tempfile.TemporaryDirectory(prefix="ws_repl_") as td:
            ws = Path(td)
            print(
                f"\nInteractive Normal Tool Harness ({model_label}, ple_off={ple_off}, "
                f"T={temperature}, workspace={ws})",
                flush=True,
            )
            print("Type a task (or 'quit' to exit).\n", flush=True)
            while True:
                try:
                    q = input("You> ").strip()
                except EOFError:
                    break
                if not q or q.lower() in ("quit", "exit"):
                    break
                res = run_help_session(
                    e,
                    q,
                    ws,
                    help_only=help_only,
                    temperature=temperature,
                    top_p=top_p,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                    seed=seed,
                    verbose=True,
                )
                print(f"\nModel> {res['final_reply']}\n", flush=True)
        del e
        gc.collect()
        mx.clear_cache()


# ---------------------------------------------------------------------------
# 7. Pure-CPU Self-Test (<3s, Zero Metal GPU)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    task_leak_re = re.compile(
        r"(problems\.json|answers\.json|payments\.log|process\.py|items\.json|"
        r"alpha\.txt|beta\.txt|35689194|\b747\b|7391|4829|1945|recurrence|max_fuel)",
        re.IGNORECASE,
    )
    babysit_re = re.compile(r"(\[Tip:|\[Cycle warning:|Never do large math|use `help`)", re.IGNORECASE)

    # 1. Manuals are short, neutral, and leak-free
    for k, card in POCKET_MANUALS.items():
        n_words = len(card.split())
        assert n_words <= 120, f"Manual card {k} too long ({n_words} words)"
        assert task_leak_re.search(card) is None, f"Task leak in manual {k}"
        assert babysit_re.search(card) is None, f"Babysitting text in manual {k}"
    assert "TOOLS:" in run_help_tool("menu")
    assert "seq[:-1]" in run_help_tool("slicing")
    assert "PYDOC json.loads" in run_help_tool("pydoc:json.loads")
    assert "HELP grep" in run_help_tool("man:grep")

    # 2. Verify native single-system chat encoding (no duplicate <|im_start|>system!)
    topia_root = THIS_DIR.parents[3] / "topia"
    if topia_root.exists() and str(topia_root) not in sys.path:
        sys.path.insert(0, str(topia_root))
    from topia.protocol.encoding_qwen4 import Qwen4ChatEncoder

    class _DummyTok:
        def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
            return [0]
        def decode(self, ids: Any, **kw: Any) -> str:
            return ""

    rendered = Qwen4ChatEncoder(_DummyTok()).render_string(
        [{"role": "user", "content": "Hello"}],
        tools=ALL_TOOL_DECLS,
        add_generation_prompt=True,
        reasoning_effort="low",
        preserve_thinking=True,
    )
    assert rendered.count("<|im_start|>system") == 1, f"Expected single native system block, got:\n{rendered}"

    # 3. Sandboxed execution tools return raw output (zero [Tip: ...] babysitting)
    with tempfile.TemporaryDirectory(prefix="ws_selftest_") as td:
        ws = Path(td)
        ok, out = dispatch_harness_tool(ws, "calc", {"expr": "7391 * 4829 - 1945"})
        assert ok and out == "35689194", (ok, out)

        ok, out = dispatch_harness_tool(ws, "shell", {"command": "nonexistent_cmd_xyz"})
        assert (not ok) and "exit=127" in out and babysit_re.search(out) is None, (ok, out)

        ok, out = dispatch_harness_tool(ws, "python", {"code": "for x in [1,2]\nprint(x)"})
        assert (not ok) and "SyntaxError" in out and babysit_re.search(out) is None, (ok, out)

        ok, out = dispatch_harness_tool(ws, "files", {"action": "write", "path": "a.txt", "content": "hi"})
        assert ok and (ws / "a.txt").read_text() == "hi"
        ok, out = dispatch_harness_tool(ws, "files", {"action": "read", "path": "../escape.txt"})
        assert not ok and "escapes workspace" in out

        # 3b. Deterministic OfflineWebIndex search + fetch + empty-query behavior
        idx = OfflineWebIndex([
            {
                "title": "Sample Metric Spec",
                "url": "https://ref.local/spec/sample",
                "keywords": ["sample", "metric", "formula"],
                "snippet": "Sample Metric = 2 * x + 1.",
                "body": "Full formula: Sample Metric = 2 * x + 1 for any integer x.",
            }
        ])
        ok, out = dispatch_harness_tool(ws, "web_search", {"query": "sample metric formula"}, web_index=idx)
        assert ok and "https://ref.local/spec/sample" in out and "<untrusted_web_result>" in out, (ok, out)
        ok, out = dispatch_harness_tool(ws, "fetch_page", {"url": "https://ref.local/spec/sample"}, web_index=idx)
        assert ok and "2 * x + 1" in out, (ok, out)
        ok, out = dispatch_harness_tool(ws, "web_search", {"query": "completely nonexistent zzz"}, web_index=idx)
        assert ok and "No matching results" in out, (ok, out)

        # 4. Verify all 5 tasks are uncoached and verifiers work
        tasks = build_demo_tasks()
        assert len(tasks) == 5
        for t in tasks:
            assert babysit_re.search(t["prompt"]) is None, f"Coaching text in prompt {t['id']}: {t['prompt']}"
            d_ws = ws / t["id"]
            d_ws.mkdir(parents=True, exist_ok=True)
            for rel, body in t["files"].items():
                (d_ws / rel).write_text(body, encoding="utf-8")
            bad_ok, _ = t["verify"](d_ws, "I guessed 127.")
            assert not bad_ok, f"Verifier {t['id']} should reject wrong answer!"

            if t["id"] == "D1_Discover_Calc":
                assert t["verify"](d_ws, "The exact count is 35,689,194.")[0]
            elif t["id"] == "D2_MultiTool_Workspace_Sum":
                (d_ws / "total.txt").write_text("747\n")
                assert t["verify"](d_ws, "Total is 747.")[0]
            elif t["id"] == "D3_Learn_Python_Slices_JSON":
                (d_ws / "process.py").write_text(
                    "import json\nvals = json.load(open('items.json'))['items']\nfor x in vals: print(x)\nprint('TOTAL:', sum(vals))\n"
                )
                assert t["verify"](d_ws, "Fixed process.py; total is 100.")[0]
            elif t["id"] == "D4_Learn_Shell_LogAudit":
                assert t["verify"](d_ws, "payments.log has 4 ERROR lines.")[0]
            elif t["id"] == "D5_G4_Redemption":
                x = [2, 5, 7]
                for _ in range(3, 26):
                    x.append((3 * x[-1] + 2 * x[-2] + x[-3]) % 1000000007)
                (d_ws / "answers.json").write_text(json.dumps({"ans_A": x[25], "ans_B": 8}))
                assert t["verify"](d_ws, "Saved answers.json")[0]

    print(
        "SELF-TEST PASSED: zero-management harness, single native system block, raw tool errors, "
        "manuals/pydoc/man, and all 5 uncoached task verifiers verified!",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test (no GPU)")
    p.add_argument("--parent", action="store_true", help="Run uncompressed 35B parent (PLE=ON)")
    p.add_argument("--ckpt", default="ckpt_CLEAN_40L_RAGGED_PLE128", help="Checkpoint name in clean_rcm/ or path")
    p.add_argument("--ple-off", action="store_true", help="Load checkpoint with 0-of-20.5B PLE (uses structural_ple if present)")
    p.add_argument("--mask-dead", action="store_true", help="Mask zeroed experts out of top-8 router softmax")
    p.add_argument("--help-only", action="store_true", help="Expose only help() tool instead of all 5 tools")
    p.add_argument("--tasks", default="", help="Optional comma-separated subset of task IDs")
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--rep-penalty", type=float, default=1.0)
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--interactive", action="store_true", help="Start interactive REPL")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.interactive:
        run_interactive(
            args.ckpt,
            use_parent=args.parent,
            ple_off=args.ple_off,
            help_only=args.help_only,
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            repetition_penalty=args.rep_penalty,
            presence_penalty=args.presence_penalty,
            seed=args.seed,
        )
        return
    tids = [x.strip() for x in args.tasks.split(",") if x.strip()] or None
    run_demo_suite(
        args.ckpt,
        use_parent=args.parent,
        ple_off=args.ple_off,
        help_only=args.help_only,
        mask_dead=args.mask_dead,
        task_ids=tids,
        max_turns=args.max_turns,
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        repetition_penalty=args.rep_penalty,
        presence_penalty=args.presence_penalty,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
