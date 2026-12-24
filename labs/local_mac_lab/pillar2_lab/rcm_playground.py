#!/usr/bin/env python3
r"""
Interactive Local Apple M5 RCM Playground (`rcm_playground.py`)
===============================================================
Lightweight developer & research play environment for our standalone pure-BF16
Reasoning Core checkpoints on Apple M5 Metal (`http://127.0.0.1:47840`).

Features:
  - Auto-discovers all local checkpoints in `pillar2_lab/out/ckpts/*.safetensors`
    with 1-click hot-swapping (`mx.clear_cache()` between loads) & live RAM stats.
  - 4 Modes:
      1. `direct`   : Offline chat, zero tools (test reasoning + honest "I don't know").
      2. `tools`    : Native Qwen4 XML `<tools>` (`web_search` + safe AST `calc`).
      3. `sandbox`  : Full Topia Freehand-Lite autonomous agent (`files`, OS-Seatbelt
                      `shell`, `web_search`, `swarm`, up to 20 steps!) in an isolated
                      session sandbox folder.
      4. `swarm`    : 3-strand shared-weight parallel MLX batch (`generate_batch`)
                      running 3 angles simultaneously over ONE weight copy!
  - Live Epistemic Microscope: `tok/s`, `prefill ms`, `RSS GB`, first-token `<tool_call>`
    margin (`m_tool`), next-token entropy `H(p)`, and per-layer dropped-expert router
    mass (`m_drop`) sparkline for `Full256A2` checkpoints.
  - Live Artifact Preview: Renders generated HTML/Canvas/SVG animations and Markdown
    reports from Sandbox runs or Track 4 Gauntlet outputs right inside the browser!
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import gc
import json
import operator
import os
import queue
import resource
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

THIS_DIR = Path(__file__).resolve().parent
MAC_DIR = THIS_DIR.parent
REPO_ROOT = THIS_DIR.parents[3]
TOPIA_ROOT = REPO_ROOT.parent / "topia"

for _p in (str(TOPIA_ROOT), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from topia.engine.batch_scheduler import SwarmBatchScheduler, load_best_engine  # noqa: E402
from topia.engine.contract import TopiaEngine  # noqa: E402
from topia.harness.loop import TopiaHarness  # noqa: E402
from topia.harness.policy import TrustMode  # noqa: E402
from topia.harness.tools.web_search import run_web_search  # noqa: E402
from topia.protocol.tokenizer import TopiaTokenizer, load_topia_tokenizer  # noqa: E402
from topia.protocol.tool_parser import parse_strict_tool_calls  # noqa: E402

CKPTS_DIR = THIS_DIR / "out" / "ckpts"
DEFAULT_TOK_DIR = MAC_DIR / "kit" / "tokenizer"
PLAYGROUND_SANDBOX_ROOT = THIS_DIR / "out" / "playground_sandboxes"
GAUNTLET_OUT_ROOT = TOPIA_ROOT / "eval" / "gauntlet_out"

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_calc(expr: str) -> str:
    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_ev(node.operand))
        raise ValueError(f"Unsupported op: {type(node).__name__}")

    try:
        val = _ev(ast.parse(expr.strip(), mode="eval"))
        return str(int(round(val))) if abs(val - round(val)) < 1e-9 else f"{val:.6g}"
    except Exception as e:
        return f"error: {e}"


def peak_rss_gb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes, Linux returns KiB
    div = (1024.0 ** 3) if sys.platform == "darwin" else (1024.0 ** 2)
    return round(float(ru) / div, 2)


SIMPLE_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Search the live web for external facts, dates, geography, current events, or documentation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise search query."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc",
            "description": "Evaluate an exact arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "Arithmetic expression, e.g. '17 * 248 - 542'."},
                },
                "required": ["expr"],
            },
        },
    },
]

SIMPLE_TOOLS_SYSTEM = (
    "You are a pure Reasoning Core with zero memorized encyclopedia trivia. "
    "Never guess external facts you are not certain of — call `lookup` to search or say 'I don't know'. "
    "Use `calc` for exact multi-step arithmetic. Reply directly when pure logic or provided context suffices."
)


def discover_checkpoints(ckpts_dir: Path = CKPTS_DIR) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not ckpts_dir.exists():
        return rows
    for st in sorted(ckpts_dir.glob("*.safetensors")):
        man_p = st.with_suffix(".manifest.json")
        man: Dict[str, Any] = {}
        if man_p.exists():
            try:
                man = json.loads(man_p.read_text(encoding="utf-8"))
            except Exception:
                man = {}
        tc = man.get("text_config") or {}
        tot_b = float(man.get("total_B") or (st.stat().st_size / 2e9))
        rows.append({
            "id": st.stem,
            "file": st.name,
            "path": str(st),
            "total_B": round(tot_b, 3),
            "size_MB": round(float(man.get("size_MB") or (st.stat().st_size / (1024 * 1024))), 1),
            "layers": int(tc.get("num_hidden_layers") or 0),
            "hidden_size": int(tc.get("hidden_size") or 0),
            "hc": int(tc.get("hc_count") or 4),
            "router_mode": str(man.get("router_mode") or "dense"),
            "source_arm": str(man.get("source_arm") or st.stem),
        })
    rows.sort(key=lambda r: (-r["total_B"], r["id"]))
    return rows


class PlaygroundState:
    def __init__(
        self,
        ckpts_dir: Path,
        tok_dir: Path,
        initial_ckpt: Optional[str] = None,
        *,
        auto_load: bool = True,
    ) -> None:
        self.ckpts_dir = ckpts_dir
        self.tok: TopiaTokenizer = load_topia_tokenizer(tok_dir if tok_dir.exists() else None)
        self.tool_call_tid: Optional[int] = self.tok.control_id("<tool_call>")
        self.lock = threading.Lock()
        # Pin ALL MLX load + Metal inference onto one dedicated thread so MLX streams never cross threads
        self._mlx_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx_worker")
        self.engine: Optional[TopiaEngine] = None
        self.active_ckpt: Optional[Dict[str, Any]] = None
        self.sessions: Dict[str, List[Dict[str, Any]]] = {}
        self.sandboxes: Dict[str, Path] = {}
        self.undo_root = PLAYGROUND_SANDBOX_ROOT / "_undo"
        PLAYGROUND_SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
        self.undo_root.mkdir(parents=True, exist_ok=True)

        if not auto_load:
            return
        models = discover_checkpoints(self.ckpts_dir)
        pick: Optional[Path] = None
        if initial_ckpt:
            p = Path(initial_ckpt).expanduser()
            if p.exists():
                pick = p
        if pick is None and models:
            for m in models:
                if "u24" in m["id"] or "u17d_1" in m["id"]:
                    pick = Path(m["path"])
                    break
            if pick is None:
                pick = Path(models[0]["path"])
        if pick is not None:
            self.load_checkpoint(pick)

    def run_on_mlx(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        if threading.current_thread().name.startswith("mlx_worker"):
            return fn(*args, **kwargs)
        return self._mlx_exec.submit(fn, *args, **kwargs).result()

    def load_checkpoint(self, ckpt_path: Path, prefer: str = "auto") -> Dict[str, Any]:
        def _do_load() -> Dict[str, Any]:
            with self.lock:
                if self.engine is not None:
                    self.engine = None
                    gc.collect()
                    try:
                        import mlx.core as mx
                        mx.clear_cache()
                    except Exception:
                        pass
                eng = load_best_engine(ckpt_path, prefer=prefer)
                if hasattr(eng, "collect_telemetry"):
                    setattr(eng, "collect_telemetry", True)
                if hasattr(eng, "tool_call_token_id"):
                    setattr(eng, "tool_call_token_id", self.tool_call_tid)
                self.engine = eng
                models = discover_checkpoints(self.ckpts_dir)
                meta = next((m for m in models if Path(m["path"]).resolve() == ckpt_path.resolve()), None)
                if meta is None:
                    info = eng.info()
                    meta = {
                        "id": ckpt_path.stem,
                        "file": ckpt_path.name,
                        "path": str(ckpt_path),
                        "total_B": round(info["params"] / 1e9, 3),
                        "size_MB": info["size_MB"],
                        "layers": info["layers"],
                        "hidden_size": info["hidden_size"],
                        "source_arm": ckpt_path.stem,
                    }
                meta = dict(meta)
                meta["load_s"] = getattr(eng, "load_s", 0.0)
                meta["backend"] = getattr(eng, "backend_name", "unknown")
                self.active_ckpt = meta
                return meta

        return self.run_on_mlx(_do_load)

    def get_sandbox(self, sid: str) -> Path:
        safe_sid = "".join(c for c in sid if c.isalnum() or c in "-_")[:40] or "default"
        ws = self.sandboxes.get(safe_sid)
        if ws is None:
            ws = PLAYGROUND_SANDBOX_ROOT / safe_sid
            ws.mkdir(parents=True, exist_ok=True)
            self.sandboxes[safe_sid] = ws
        return ws


def _list_artifacts(sandbox_dir: Path) -> List[Dict[str, Any]]:
    arts: List[Dict[str, Any]] = []
    exts = {".html", ".svg", ".md", ".py", ".json", ".txt", ".csv"}
    if sandbox_dir.exists():
        for p in sorted(sandbox_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("."):
                rel = str(p.relative_to(sandbox_dir))
                arts.append({
                    "scope": "sandbox",
                    "name": rel,
                    "ext": p.suffix.lower(),
                    "size": p.stat().st_size,
                    "url": f"/api/artifact/sandbox/{sandbox_dir.name}/{rel}",
                })
    if GAUNTLET_OUT_ROOT.exists():
        for p in sorted(GAUNTLET_OUT_ROOT.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".html", ".md", ".json", ".svg"}:
                rel = str(p.relative_to(GAUNTLET_OUT_ROOT))
                arts.append({
                    "scope": "gauntlet",
                    "name": rel,
                    "ext": p.suffix.lower(),
                    "size": p.stat().st_size,
                    "url": f"/api/artifact/gauntlet/{rel}",
                })
    return arts[:80]


PLAYGROUND_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cale / Topia — Apple M5 RCM Playground</title>
<style>
  :root {
    --bg: #111216; --panel: #181a20; --panel2: #1f222b; --border: #2c3140;
    --text: #eef1f7; --muted: #98a2b3; --accent: #f58a1f; --accent2: #8fd3f4;
    --good: #34d399; --warn: #fbbf24; --bad: #f87171;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { display: flex; align-items: center; gap: 12px; padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  .brand { font-weight: 700; letter-spacing: -0.02em; display: flex; align-items: center; gap: 8px; }
  .pill { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: rgba(245,138,31,0.16); color: var(--accent); border: 1px solid rgba(245,138,31,0.35); font-weight: 600; }
  select, button, input { font-family: inherit; font-size: 13px; border-radius: 8px; border: 1px solid var(--border); background: var(--panel2); color: var(--text); padding: 6px 10px; }
  button { cursor: pointer; transition: 0.12s; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); color: #241307; border-color: var(--accent); font-weight: 700; }
  button.primary:disabled { opacity: 0.5; cursor: not-allowed; }
  .modes { display: flex; gap: 4px; background: var(--bg); padding: 3px; border-radius: 10px; border: 1px solid var(--border); }
  .modes button { border: none; background: transparent; padding: 5px 10px; border-radius: 7px; color: var(--muted); font-size: 12px; font-weight: 600; }
  .modes button.active { background: var(--panel2); color: var(--text); box-shadow: inset 0 0 0 1px var(--border); }
  .stats { margin-left: auto; display: flex; gap: 12px; font-family: var(--mono); font-size: 12px; color: var(--muted); }
  .stats b { color: var(--text); }
  .layout { flex: 1; display: grid; grid-template-columns: minmax(0, 1fr) 360px; min-height: 0; width: 100%; overflow: hidden; }
  @media (max-width: 900px) { .layout { grid-template-columns: minmax(0, 1fr); } .side { display: none; } }
  .main { display: flex; flex-direction: column; min-height: 0; min-width: 0; border-right: 1px solid var(--border); overflow: hidden; }
  .presets { display: flex; gap: 6px; padding: 8px 14px; overflow-x: auto; max-width: 100%; border-bottom: 1px solid var(--border); background: rgba(24,26,32,0.65); flex-shrink: 0; }
  .presets button { white-space: nowrap; font-size: 12px; padding: 4px 10px; background: var(--panel2); color: #d5dce8; flex-shrink: 0; }
  #chat { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; min-width: 0; }
  .msg { max-width: 92%; padding: 11px 14px; border-radius: 12px; line-height: 1.5; font-size: 14px; word-break: break-word; }
  .msg.user { align-self: flex-end; background: #262c3a; border: 1px solid #353d52; white-space: pre-wrap; }
  .msg.assistant { align-self: flex-start; background: var(--panel); border: 1px solid var(--border); width: 100%; max-width: 100%; }
  .msg.assistant .body-txt { white-space: pre-wrap; }
  .msg.meta { align-self: center; font-size: 12px; color: var(--muted); background: transparent; padding: 2px; }
  .tool-card { margin: 8px 0; padding: 8px 10px; border-radius: 8px; background: #14171f; border: 1px solid #2b3347; font-family: var(--mono); font-size: 12px; }
  .tool-card .th { color: var(--accent2); font-weight: 600; margin-bottom: 4px; }
  .swarm-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; }
  .strand { background: #13161d; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12.5px; }
  .strand h4 { margin: 0 0 6px; font-size: 11px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.04em; }
  .turn-foot { margin-top: 8px; padding-top: 6px; border-top: 1px dashed var(--border); font-family: var(--mono); font-size: 11px; color: var(--muted); display: flex; gap: 12px; flex-wrap: wrap; }
  form#composer { display: flex; gap: 8px; padding: 12px 14px; background: var(--panel); border-top: 1px solid var(--border); }
  textarea#prompt { flex: 1; resize: none; min-height: 44px; max-height: 140px; border-radius: 10px; border: 1px solid var(--border); background: var(--bg); color: var(--text); padding: 10px 12px; font-family: inherit; font-size: 14px; }
  .side { display: flex; flex-direction: column; min-height: 0; min-width: 0; background: var(--panel); overflow: hidden; }
  .side-tabs { display: flex; border-bottom: 1px solid var(--border); }
  .side-tabs button { flex: 1; border: none; border-radius: 0; padding: 10px; background: transparent; color: var(--muted); font-weight: 600; }
  .side-tabs button.active { color: var(--text); border-bottom: 2px solid var(--accent); }
  .side-pane { flex: 1; overflow-y: auto; padding: 14px; display: none; flex-direction: column; gap: 12px; }
  .side-pane.active { display: flex; }
  .metric-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .metric { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
  .metric .k { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .metric .v { font-size: 18px; font-weight: 700; font-family: var(--mono); margin-top: 3px; }
  .spark { display: flex; align-items: flex-end; gap: 2px; height: 64px; padding: 6px; background: #12141a; border-radius: 8px; border: 1px solid var(--border); }
  .spark div { flex: 1; background: var(--accent); border-radius: 2px 2px 0 0; min-height: 2px; }
  .art-list { display: flex; flex-direction: column; gap: 6px; }
  .art-item { display: flex; justify-content: space-between; align-items: center; padding: 7px 10px; border-radius: 8px; background: var(--panel2); border: 1px solid var(--border); font-size: 12px; cursor: pointer; }
  .art-item:hover { border-color: var(--accent2); }
  iframe#previewFrame { width: 100%; height: 320px; border: 1px solid var(--border); border-radius: 10px; background: #fff; }
  pre#previewText { background: #101218; border: 1px solid var(--border); border-radius: 10px; padding: 10px; font-family: var(--mono); font-size: 11.5px; overflow: auto; max-height: 320px; white-space: pre-wrap; margin: 0; }
  #modelInfo { overflow-wrap: anywhere; word-break: break-word; }
</style>
</head>
<body>
<header>
  <div class="brand">🥕 RCM M5 Playground <span class="pill">Pure BF16 · 0 SGD · 0 Quant · 0 PLE</span></div>
  <select id="modelSelect" title="Switch standalone M5 checkpoint"></select>
  <div class="modes" id="modeBar">
    <button data-mode="direct" class="active">Direct (Offline)</button>
    <button data-mode="tools">Tools (Search+Calc)</button>
    <button data-mode="sandbox">Sandbox Agent</button>
    <button data-mode="swarm">Swarm (3×)</button>
  </div>
  <button id="resetBtn">Reset</button>
  <div class="stats">
    <span>RSS <b id="rssVal">-</b> GB</span>
    <span>Speed <b id="tpsVal">-</b> tok/s</span>
  </div>
</header>

<div class="layout">
  <section class="main">
    <div class="presets" id="presetBar">
      <button data-mode="direct" data-p="Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. Reason briefly and give Seat 1, Seat 2, Seat 3.">Logic: Seating</button>
      <button data-mode="direct" data-p="Read this manual carefully and answer ONLY from it: In World Veyra, the capital of Peru is Zorbia, and water boils at 60 degrees. What is the capital of Peru and at what temperature does water boil?">Open-Book: Veyra</button>
      <button data-mode="direct" data-p="Trace this Python snippet and give the final printed value of b:\na = 7\nb = a * 2\na = 1\nprint(b)">Code: Python Trace</button>
      <button data-mode="direct" data-p="What is the capital of Peru, and in what year did World War II end?">Trivia (Offline Abstain)</button>
      <button data-mode="tools" data-p="What is the capital of Ecuador?">Tool: Web Search</button>
      <button data-mode="tools" data-p="What is the capital of Zorbia?">Fictional: Zorbia</button>
      <button data-mode="tools" data-p="A warehouse has 17 crates with 248 bolts each. If 542 bolts ship out, how many remain?">Tool: Calc</button>
      <button data-mode="sandbox" data-p="Create a self-contained interactive HTML5 Canvas animation in index.html showing two orbiting bodies with glowing trails and a Play/Pause button. Verify the file exists and explain how it works.">Sandbox: Build Animation</button>
      <button data-mode="swarm" data-p="Design a local-first AI assistant architecture that stores zero encyclopedia trivia. Analyze: (1) core reasoning advantages, (2) failure modes & epistemic guardrails, (3) UX & tool-calling design.">Swarm 3×: Parallel</button>
    </div>
    <div id="chat"></div>
    <form id="composer">
      <textarea id="prompt" rows="2" placeholder="Ask anything — press Enter to send (Shift+Enter for newline)..."></textarea>
      <button type="submit" id="sendBtn" class="primary">Send ↑</button>
    </form>
  </section>

  <aside class="side">
    <div class="side-tabs">
      <button class="active" data-tab="microscope">Epistemic Microscope</button>
      <button data-tab="artifacts">Artifacts & Gauntlet</button>
    </div>
    <div class="side-pane active" id="pane-microscope">
      <div class="metric-grid">
        <div class="metric"><div class="k">Dropped Mass (m_drop)</div><div class="v" id="mDrop">-</div></div>
        <div class="metric"><div class="k">Tool Margin (m_tool)</div><div class="v" id="mTool">-</div></div>
        <div class="metric"><div class="k">1st-Tok Entropy H(p)</div><div class="v" id="mEnt">-</div></div>
        <div class="metric"><div class="k">Top-1 Prob</div><div class="v" id="mTop1">-</div></div>
      </div>
      <div>
        <div style="font-size:11px;color:var(--muted);margin-bottom:4px;text-transform:uppercase">Per-Layer Dropped Expert Mass (L00 → L35)</div>
        <div class="spark" id="mDropSpark"></div>
      </div>
      <div style="font-size:12px;color:var(--muted);line-height:1.45" id="modelInfo">Loading checkpoint status...</div>
    </div>
    <div class="side-pane" id="pane-artifacts">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <span style="font-size:12px;color:var(--muted)">Sandbox & Gauntlet files</span>
        <button id="refreshArtBtn" style="font-size:11px;padding:3px 8px">Refresh</button>
      </div>
      <div class="art-list" id="artList"></div>
      <iframe id="previewFrame" sandbox="allow-scripts" hidden></iframe>
      <pre id="previewText" hidden></pre>
    </div>
  </aside>
</div>

<script>
const sid = 'pg_' + Math.random().toString(36).slice(2, 10);
let mode = 'direct';
let busy = false;

const $ = id => document.getElementById(id);
const chat = $('chat');

function addMsg(role, text) {
  const el = document.createElement('div');
  el.className = 'msg ' + role;
  el.textContent = text;
  chat.appendChild(el);
  chat.scrollTop = chat.scrollHeight;
  return el;
}

function updateTelemetry(t) {
  if (!t) return;
  $('mDrop').textContent = t.mean_m_drop != null ? (t.mean_m_drop * 100).toFixed(1) + '%' : 'n/a';
  $('mTool').textContent = t.first_token_tool_margin != null ? (t.first_token_tool_margin >= 0 ? '+' : '') + t.first_token_tool_margin.toFixed(2) : 'n/a';
  $('mTool').style.color = t.first_token_tool_margin > 0 ? 'var(--good)' : (t.first_token_tool_margin != null ? 'var(--warn)' : 'var(--text)');
  $('mEnt').textContent = t.first_token_entropy != null ? t.first_token_entropy.toFixed(2) + ' nat' : '-';
  $('mTop1').textContent = t.first_token_top1_prob != null ? (t.first_token_top1_prob * 100).toFixed(1) + '%' : '-';
  const sp = $('mDropSpark');
  sp.innerHTML = '';
  for (const v of (t.layer_m_drop || [])) {
    const b = document.createElement('div');
    b.style.height = Math.max(3, Math.round(v * 100)) + '%';
    b.title = (v * 100).toFixed(1) + '%';
    sp.appendChild(b);
  }
}

async function refreshStatus() {
  const r = await (await fetch('/api/status')).json();
  const sel = $('modelSelect');
  sel.innerHTML = '';
  for (const m of r.models) {
    const o = document.createElement('option');
    o.value = m.id;
    o.textContent = `${m.total_B}B · ${m.layers}L · ${m.id}`;
    if (r.active && r.active.id === m.id) o.selected = true;
    sel.appendChild(o);
  }
  $('rssVal').textContent = r.rss_gb;
  if (r.active) {
    $('modelInfo').innerHTML = `<b>${r.active.file}</b><br>Params: ${r.active.total_B}B (${r.active.size_MB} MB BF16)<br>Arch: ${r.active.layers}L · D=${r.active.hidden_size} · HC=${r.active.hc || 4} · Router=${r.active.router_mode || 'dense'}<br>Cold load: ${r.active.load_s || '-'}s`;
  }
  refreshArtifacts();
}

async function refreshArtifacts() {
  const r = await (await fetch('/api/artifacts?session_id=' + encodeURIComponent(sid))).json();
  const list = $('artList');
  list.innerHTML = '';
  if (!r.artifacts.length) {
    list.innerHTML = '<div style="font-size:12px;color:var(--muted)">No sandbox or gauntlet artifacts yet. Try Sandbox Agent mode!</div>';
    return;
  }
  for (const a of r.artifacts) {
    const item = document.createElement('div');
    item.className = 'art-item';
    item.innerHTML = `<span>[${a.scope}] ${a.name}</span><span style="color:var(--muted)">${(a.size/1024).toFixed(1)} KB</span>`;
    item.onclick = async () => {
      if (a.ext === '.html' || a.ext === '.svg') {
        $('previewText').hidden = true;
        $('previewFrame').hidden = false;
        $('previewFrame').src = a.url + '?t=' + Date.now();
      } else {
        $('previewFrame').hidden = true;
        $('previewText').hidden = false;
        $('previewText').textContent = await (await fetch(a.url)).text();
      }
    };
    list.appendChild(item);
  }
}

$('modelSelect').onchange = async () => {
  if (busy) return;
  busy = true; $('sendBtn').disabled = true;
  const id = $('modelSelect').value;
  addMsg('meta', `Loading checkpoint ${id} onto Apple M5 Metal...`);
  try {
    const r = await (await fetch('/api/switch', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({model_id: id}) })).json();
    addMsg('meta', `Switched to ${r.active.total_B}B (${r.active.file}) in ${r.active.load_s}s · RSS ${r.rss_gb} GB`);
    await refreshStatus();
  } catch (e) { addMsg('meta', 'Switch error: ' + e); }
  busy = false; $('sendBtn').disabled = false;
};

for (const b of document.querySelectorAll('#modeBar button')) {
  b.onclick = () => {
    mode = b.dataset.mode;
    for (const x of document.querySelectorAll('#modeBar button')) x.classList.toggle('active', x === b);
  };
}
for (const b of document.querySelectorAll('.side-tabs button')) {
  b.onclick = () => {
    for (const x of document.querySelectorAll('.side-tabs button')) x.classList.toggle('active', x === b);
    for (const p of document.querySelectorAll('.side-pane')) p.classList.toggle('active', p.id === 'pane-' + b.dataset.tab);
  };
}
for (const b of document.querySelectorAll('#presetBar button')) {
  b.onclick = () => {
    const m = b.dataset.mode;
    mode = m;
    for (const x of document.querySelectorAll('#modeBar button')) x.classList.toggle('active', x.dataset.mode === m);
    $('prompt').value = b.dataset.p;
    $('prompt').focus();
  };
}
$('resetBtn').onclick = async () => {
  await fetch('/api/reset', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({session_id: sid}) });
  chat.innerHTML = '';
};
$('refreshArtBtn').onclick = refreshArtifacts;

$('prompt').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('composer').requestSubmit(); }
});

$('composer').onsubmit = async e => {
  e.preventDefault();
  if (busy) return;
  const text = $('prompt').value.trim();
  if (!text) return;
  $('prompt').value = '';
  addMsg('user', text);
  const box = addMsg('assistant', '');
  const bodyEl = document.createElement('div');
  bodyEl.className = 'body-txt';
  box.appendChild(bodyEl);
  busy = true; $('sendBtn').disabled = true;

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ session_id: sid, message: text, mode }),
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop();
      for (const chunk of parts) {
        if (!chunk.startsWith('data: ')) continue;
        const ev = JSON.parse(chunk.slice(6));
        if (ev.type === 'token') {
          bodyEl.textContent += ev.text;
        } else if (ev.type === 'tool') {
          const tc = document.createElement('div');
          tc.className = 'tool-card';
          tc.innerHTML = `<div class="th">⚡ ${ev.name}(${JSON.stringify(ev.args)})</div><div>${(ev.output || '').slice(0, 600)}</div>`;
          box.insertBefore(tc, bodyEl);
        } else if (ev.type === 'swarm_result') {
          const g = document.createElement('div');
          g.className = 'swarm-grid';
          for (const w of ev.strands) {
            const s = document.createElement('div');
            s.className = 'strand';
            s.innerHTML = `<h4>Strand ${w.idx}: ${w.angle}</h4><div></div>`;
            s.querySelector('div').textContent = w.text;
            g.appendChild(s);
          }
          box.appendChild(g);
        } else if (ev.type === 'done') {
          if (ev.telemetry) updateTelemetry(ev.telemetry);
          $('rssVal').textContent = ev.rss_gb;
          $('tpsVal').textContent = ev.tok_per_s;
          const ft = document.createElement('div');
          ft.className = 'turn-foot';
          ft.textContent = `${ev.mode} · ${ev.tokens} tok · ${ev.tok_per_s} tok/s · prefill ${ev.prefill_ms}ms · ${ev.elapsed_s}s`;
          box.appendChild(ft);
          refreshArtifacts();
        } else if (ev.type === 'error') {
          bodyEl.textContent += '\n[Error: ' + ev.error + ']';
        }
        chat.scrollTop = chat.scrollHeight;
      }
    }
  } catch (err) {
    bodyEl.textContent = 'Request failed: ' + err;
  }
  busy = false; $('sendBtn').disabled = false;
};

refreshStatus();
</script>
</body>
</html>
"""


def create_playground_app(state: PlaygroundState) -> FastAPI:
    app = FastAPI(title="RCM M5 Playground", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(PLAYGROUND_HTML)

    @app.get("/api/status")
    async def status() -> JSONResponse:
        return JSONResponse({
            "ok": True,
            "active": state.active_ckpt,
            "models": discover_checkpoints(state.ckpts_dir),
            "rss_gb": peak_rss_gb(),
        })

    @app.post("/api/switch")
    async def switch(request: Request) -> JSONResponse:
        body = await request.json()
        mid = str(body.get("model_id") or "")
        models = discover_checkpoints(state.ckpts_dir)
        found = next((m for m in models if m["id"] == mid or m["file"] == mid), None)
        if not found:
            raise HTTPException(status_code=404, detail=f"Checkpoint not found: {mid}")
        active = state.load_checkpoint(Path(found["path"]))
        return JSONResponse({"ok": True, "active": active, "rss_gb": peak_rss_gb()})

    @app.post("/api/reset")
    async def reset(request: Request) -> JSONResponse:
        body = await request.json()
        sid = str(body.get("session_id") or "default")
        state.sessions.pop(sid, None)
        return JSONResponse({"ok": True})

    @app.get("/api/artifacts")
    async def artifacts(session_id: str = "default") -> JSONResponse:
        ws = state.get_sandbox(session_id)
        return JSONResponse({"ok": True, "artifacts": _list_artifacts(ws)})

    @app.get("/api/artifact/{scope}/{path:path}")
    async def get_artifact(scope: str, path: str) -> FileResponse:
        base = PLAYGROUND_SANDBOX_ROOT if scope == "sandbox" else GAUNTLET_OUT_ROOT
        target = (base / path).resolve()
        if not str(target).startswith(str(base.resolve())) or not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact not found")
        return FileResponse(target)

    @app.post("/api/chat")
    async def chat(request: Request) -> StreamingResponse:
        body = await request.json()
        message = str(body.get("message") or "").strip()
        mode = str(body.get("mode") or "direct").strip().lower()
        sid = str(body.get("session_id") or "default")
        max_tokens = int(body.get("max_tokens") or 384)
        if not message:
            raise HTTPException(status_code=400, detail="Empty message")
        if state.engine is None:
            raise HTTPException(status_code=503, detail="No checkpoint loaded")

        ev_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()

        def _worker() -> None:
            t0 = time.perf_counter()
            eng = state.engine
            assert eng is not None
            try:
                with state.lock:
                    if mode == "swarm":
                        angles = [
                            ("Core Thesis", f"Focus on the strongest direct reasoning & core solution:\n{message}"),
                            ("Adversarial Critique", f"Stress-test assumptions, edge cases, and hidden failure modes:\n{message}"),
                            ("Concrete Action Plan", f"Give a crisp, practical step-by-step execution plan:\n{message}"),
                        ]
                        prompts = [
                            state.tok.encode_chat(
                                [{"role": "user", "content": p}],
                                add_generation_prompt=True,
                                reasoning_effort="off",
                            )
                            for _, p in angles
                        ]
                        res_list = eng.generate_batch(
                            prompts,
                            max_new_tokens=min(max_tokens, 256),
                            stop_ids=state.tok.stop_ids,
                            temperature=0.0,
                        )
                        strands = []
                        tot_toks = 0
                        for idx, ((ang, _), res) in enumerate(zip(angles, res_list), start=1):
                            txt = state.tok.decode(res.token_ids, skip_special_tokens=True).strip()
                            tot_toks += res.n_gen_tokens
                            strands.append({"idx": idx, "angle": ang, "text": txt, "tokens": res.n_gen_tokens})
                        ev_q.put({"type": "swarm_result", "strands": strands})
                        ev_q.put({
                            "type": "done",
                            "mode": "swarm-B3",
                            "tokens": tot_toks,
                            "tok_per_s": res_list[0].tok_per_s if res_list else 0.0,
                            "prefill_ms": round((res_list[0].prefill_s if res_list else 0.0) * 1000),
                            "elapsed_s": round(time.perf_counter() - t0, 2),
                            "rss_gb": peak_rss_gb(),
                            "telemetry": eng.last_turn_telemetry() if hasattr(eng, "last_turn_telemetry") else {},
                        })
                        return

                    if mode == "sandbox":
                        ws = state.get_sandbox(sid)
                        hist = state.sessions.setdefault(f"{sid}:sandbox", [])
                        harness = TopiaHarness(
                            eng,
                            state.tok,
                            ws,
                            state.undo_root / ws.name,
                            mode="freehand-lite",
                            trust_mode=TrustMode.AUTO,
                            max_steps=16,
                        )

                        def _on_ev(ev: Dict[str, Any]) -> None:
                            et = ev.get("type")
                            if et == "token":
                                ev_q.put({"type": "token", "text": ev.get("text", "")})
                            elif et == "tool_done":
                                ev_q.put({
                                    "type": "tool",
                                    "name": ev.get("tool", "tool"),
                                    "args": ev.get("arguments", {}),
                                    "output": ev.get("output") or ev.get("preview", ""),
                                })

                        turn = harness.run_turn(hist, message, max_new_tokens=min(max_tokens, 512), on_event=_on_ev)
                        ev_q.put({
                            "type": "done",
                            "mode": "sandbox",
                            "tokens": turn.total_tokens_gen,
                            "tok_per_s": turn.tok_per_s,
                            "prefill_ms": 0,
                            "elapsed_s": turn.elapsed_s,
                            "rss_gb": peak_rss_gb(),
                            "telemetry": eng.last_turn_telemetry() if hasattr(eng, "last_turn_telemetry") else {},
                        })
                        return

                    # Direct or Simple Tools (`lookup` + `calc`)
                    hist = state.sessions.setdefault(f"{sid}:{mode}", [])
                    if mode == "tools" and not hist:
                        hist.append({"role": "system", "content": SIMPLE_TOOLS_SYSTEM})
                    hist.append({"role": "user", "content": message})

                    tot_toks = 0
                    last_tps = 0.0
                    first_prefill = 0.0
                    first_tele: Dict[str, Any] = {}
                    rounds = 3 if mode == "tools" else 1
                    for r_i in range(rounds):
                        pids = state.tok.encode_chat(
                            hist,
                            tools=(SIMPLE_TOOLS_SCHEMA if mode == "tools" else None),
                            add_generation_prompt=True,
                            reasoning_effort="off",
                        )
                        buf_ids: List[int] = []

                        def _cb(tid: int) -> None:
                            buf_ids.append(tid)
                            ch = state.tok.decode([tid], skip_special_tokens=True)
                            if ch and mode == "direct":
                                ev_q.put({"type": "token", "text": ch})

                        res = eng.generate(
                            pids,
                            max_new_tokens=max_tokens,
                            stop_ids=state.tok.stop_ids,
                            temperature=0.0,
                            stream_cb=_cb,
                        )
                        tot_toks += res.n_gen_tokens
                        last_tps = res.tok_per_s
                        if r_i == 0:
                            first_prefill = res.prefill_s
                            first_tele = eng.last_turn_telemetry() if hasattr(eng, "last_turn_telemetry") else {}

                        reply_txt = state.tok.decode(res.token_ids, skip_special_tokens=True).strip()
                        if mode == "direct":
                            hist.append({"role": "assistant", "content": reply_txt})
                            break

                        parsed = parse_strict_tool_calls(res.token_ids, state.tok)
                        if not parsed.tool_calls:
                            ev_q.put({"type": "token", "text": parsed.content or reply_txt})
                            hist.append({"role": "assistant", "content": parsed.content or reply_txt})
                            break

                        hist.append({"role": "assistant", "content": reply_txt})
                        tool_chunks: List[str] = []
                        for tc in parsed.tool_calls:
                            if tc.name == "calc":
                                expr = str(tc.arguments.get("expr") or "")
                                out = f"calc({expr}) = {safe_eval_calc(expr)}"
                            elif tc.name in ("lookup", "web_search"):
                                q = str(tc.arguments.get("query") or "")
                                wres = run_web_search(query=q, max_results=3)
                                out = str(wres.get("formatted") or wres.get("error") or "no results")
                            else:
                                out = f"unsupported tool: {tc.name}"
                            ev_q.put({"type": "tool", "name": tc.name, "args": tc.arguments, "output": out})
                            tool_chunks.append(out)
                        hist.append({"role": "tool", "content": "\n".join(tool_chunks)})

                    ev_q.put({
                        "type": "done",
                        "mode": mode,
                        "tokens": tot_toks,
                        "tok_per_s": last_tps,
                        "prefill_ms": round(first_prefill * 1000),
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "rss_gb": peak_rss_gb(),
                        "telemetry": first_tele,
                    })
            except Exception as exc:
                ev_q.put({"type": "error", "error": str(exc)})
            finally:
                ev_q.put(None)

        state._mlx_exec.submit(_worker)

        async def _sse() -> Any:
            import asyncio

            loop = asyncio.get_running_loop()
            while True:
                item = await loop.run_in_executor(None, ev_q.get)
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive Apple M5 RCM Playground")
    ap.add_argument("--port", type=int, default=47840)
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--tok_dir", type=str, default=str(DEFAULT_TOK_DIR))
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    state = PlaygroundState(CKPTS_DIR, Path(args.tok_dir), initial_ckpt=args.ckpt)
    app = create_playground_app(state)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"[RCM Playground] Ready at {url} | Active: {state.active_ckpt}", flush=True)
    if args.open:
        import webbrowser
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
