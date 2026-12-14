#!/usr/bin/env python3
"""Minimal read-only bridge to Codex CLI 0.177.4 (gpt-6.3-astra) with thread resume."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CODEX_BIN = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_EFFORT = "xhigh"
DEFAULT_WORKDIR = "/Users/shonusengupta/Cale_Experimentation"
RETRY_BACKOFF_S = 30.0
TRANSIENT = ("429", "rate", "limit", "timeout", "temporar", "502", "503", "504", "connection", "overloaded", "unavailable")


def _parse_jsonl(raw_stdout: str) -> tuple[str | None, str]:
    tid, msgs = None, []
    for line in raw_stdout.splitlines():
        if not line.lstrip().startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "thread.started" and ev.get("thread_id"):
            tid = str(ev["thread_id"])
        elif ev.get("type") == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "agent_message" and item.get("text"):
                msgs.append(str(item["text"]))
    return tid, (msgs[-1] if msgs else "")


def run_codex(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    sandbox: str = "read-only",
    workdir: str = DEFAULT_WORKDIR,
    resume_id: str | None = None,
    timeout_s: int = 900,
) -> tuple[str, dict]:
    t0 = time.monotonic()
    for attempt in (1, 2):
        with tempfile.NamedTemporaryFile(prefix="codex_last_", suffix=".md", delete=False) as tf:
            last_path = Path(tf.name)
        try:
            if resume_id:
                cmd = [
                    CODEX_BIN, "exec", "-s", sandbox, "-C", workdir, "resume",
                    "-m", model, "-c", f'model_reasoning_effort="{effort}"',
                    "--json", "-o", str(last_path), resume_id, "-",
                ]
            else:
                cmd = [
                    CODEX_BIN, "exec", "-m", model, "-c", f'model_reasoning_effort="{effort}"',
                    "-s", sandbox, "-C", workdir, "--json", "-o", str(last_path), "-",
                ]
            proc = subprocess.run(cmd, input=prompt, text=True, capture_output=True, cwd=workdir, timeout=timeout_s, check=False)
            tid, jmsg = _parse_jsonl(proc.stdout)
            fmsg = last_path.read_text(encoding="utf-8").strip() if last_path.exists() else ""
            out_md = fmsg or jmsg.strip()
            meta = {
                "thread_id": tid, "elapsed_s": round(time.monotonic() - t0, 2),
                "exit_code": proc.returncode, "model": model, "effort": effort,
                "attempts": attempt, "resumed_from": resume_id,
            }
            if proc.returncode == 0 and out_md:
                return out_md, meta
            meta["stderr_tail"] = (proc.stderr or "").strip()[-600:]
            blob = f"{proc.stderr}\n{proc.stdout}".lower()
            if attempt == 1 and proc.returncode != 2 and (any(h in blob for h in TRANSIENT) or not out_md):
                print(f"[codex_bridge] attempt 1 failed (rc={proc.returncode}); retrying in {RETRY_BACKOFF_S:.0f}s...", file=sys.stderr)
                time.sleep(RETRY_BACKOFF_S)
                continue
            return out_md, meta
        except subprocess.TimeoutExpired:
            if attempt == 1:
                print(f"[codex_bridge] attempt 1 timeout; retrying in {RETRY_BACKOFF_S:.0f}s...", file=sys.stderr)
                time.sleep(RETRY_BACKOFF_S)
                continue
            return "", {"thread_id": None, "elapsed_s": round(time.monotonic() - t0, 2), "exit_code": 124, "model": model, "effort": effort, "attempts": attempt}
        finally:
            last_path.unlink(missing_ok=True)
    return "", {"thread_id": None, "elapsed_s": round(time.monotonic() - t0, 2), "exit_code": 1, "model": model}


def run_smoke(model: str, effort: str, workdir: str) -> int:
    out1, m1 = run_codex("Reply with exactly ASTRA_SMOKE_OK and nothing else.", model=model, effort=effort, workdir=workdir, timeout_s=180)
    tid1 = m1.get("thread_id")
    print(f"[smoke] turn1 rc={m1['exit_code']} tid={tid1} {m1['elapsed_s']}s out={out1!r}")
    if m1["exit_code"] != 0 or not tid1 or out1.strip() != "ASTRA_SMOKE_OK":
        return 1
    out2, m2 = run_codex("Reply with exactly ASTRA_RESUME_OK and nothing else.", model=model, effort=effort, workdir=workdir, resume_id=tid1, timeout_s=180)
    tid2 = m2.get("thread_id")
    print(f"[smoke] turn2 rc={m2['exit_code']} tid={tid2} {m2['elapsed_s']}s out={out2!r}")
    if m2["exit_code"] != 0 or tid2 != tid1 or out2.strip() != "ASTRA_RESUME_OK":
        return 1
    print(f"[smoke] PASS (thread_id={tid1}, total={m1['elapsed_s'] + m2['elapsed_s']:.2f}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only Codex 0.177.4 (gpt-6.3-astra) bridge.")
    ap.add_argument("--prompt")
    ap.add_argument("--prompt-file")
    ap.add_argument("--resume", dest="resume_id")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--sandbox", default="read-only")
    ap.add_argument("--workdir", default=DEFAULT_WORKDIR)
    ap.add_argument("--out-md")
    ap.add_argument("--meta-json")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        return run_smoke(args.model, args.effort or "low", args.workdir)
    prompt = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else (args.prompt or (sys.stdin.read() if not sys.stdin.isatty() else None))
    if not prompt:
        ap.error("Provide --prompt, --prompt-file, stdin, or --smoke.")
    out_md, meta = run_codex(prompt, model=args.model, effort=args.effort or DEFAULT_EFFORT, sandbox=args.sandbox, workdir=args.workdir, resume_id=args.resume_id, timeout_s=args.timeout)
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(out_md.rstrip() + "\n", encoding="utf-8")
    else:
        print(out_md)
    if args.meta_json:
        Path(args.meta_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.meta_json).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return int(meta.get("exit_code", 1))


if __name__ == "__main__":
    raise SystemExit(main())
