#!/usr/bin/env python3
"""
Live Interactive Socratic Bridge (`live_socratic_bridge.py`)
============================================================
Allows a fresh, blind Socratic Interviewer subagent (or human) to hold real-time,
unscripted, adaptive multi-turn conversations directly with any folded BF16 candidate
resident on the warm H100 `us_worker_daemon.py` (~1.5-2.5s per turn, 0.0s model reload!).

Prefix-matchable CLI commands:
  1. `load`:        Ensure warm upgraded daemon is up, load candidate spec, start transcript.
  2. `say`:         Send a live user message in a named multi-turn thread, get greedy BF16 reply.
  3. `tool_result`: Return a live `role="tool"` output after a candidate emits a `<tool_call>`.
  4. `unload`:      Restore 100% bit-exact pristine weights (`PristineTensorGuard` 0-diff) and
                    finalize verbatim Markdown transcript in `out/live_socratic_<label>.md`.
  5. `--smoke`:     Offline local CPU smoke test (zero GPU/network needed).

Mechanically enforces the sealed Room-4 guard (`ROOM4_SEALED_TERMS`) on every turn.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_LOCAL = SCRIPT_DIR / "out"
SESSIONS_DIR = OUT_LOCAL / "_live_sessions"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from qwen4_protocol_and_graders import ROOM4_SEALED_TERMS
from run_colab_us import _colab_cmd, _colab_exec_capture, _pack_us_workspace


def check_room4_clean(text: str) -> None:
    low = text.lower()
    for term in ROOM4_SEALED_TERMS:
        if term in low:
            raise ValueError(f"SEALED ROOM 4 VIOLATION: prompt contains forbidden term {term!r}")


def _session_path(label: str) -> Path:
    safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in label)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    return SESSIONS_DIR / f"{safe}.json"


def _transcript_path(label: str) -> Path:
    safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in label)
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    return OUT_LOCAL / f"live_socratic_{safe}.md"


def _write_transcript_md(sess: Dict[str, Any]) -> Path:
    tp = _transcript_path(sess["label"])
    lines: List[str] = [
        f"# Live Blind Socratic Interview Transcript — `{sess['label']}`",
        "",
        f"- **Candidate Spec:** `{sess.get('spec_path', 'unknown')}`",
        f"- **Started:** `{sess.get('created_at', '')}`",
        f"- **Threads:** `{len(sess.get('threads', {}))}`",
        "",
    ]
    for tname, tdata in sess.get("threads", {}).items():
        lines.append(f"## Thread: `{tname}` (tools=`{bool(tdata.get('tools'))}`)")
        lines.append("")
        turn_i = 0
        for ev in tdata.get("events", []):
            role = ev["role"]
            if role == "user":
                turn_i += 1
                lines.append(f"### Turn {turn_i} — Interviewer")
                lines.append(ev["content"])
                lines.append("")
            elif role == "assistant":
                meta = ev.get("meta", {})
                tc_s = f", tool_calls={meta.get('tool_calls')}" if meta.get("tool_calls") else ""
                lines.append(
                    f"**Candidate** (`sr={meta.get('stop_reason')}`, `n_tok={meta.get('n_tok')}`, "
                    f"`rep4={meta.get('rep4')}`, `t={meta.get('elapsed_s')}s`{tc_s}):"
                )
                for ln in (ev.get("content") or "").splitlines() or ["(empty)"]:
                    lines.append(f"> {ln}")
                lines.append("")
            elif role == "tool":
                lines.append(f"**Tool Output (`{ev.get('name', 'tool')}`):**")
                lines.append(f"```text\n{ev.get('content', '')}\n```")
                lines.append("")
    tp.write_text("\n".join(lines), encoding="utf-8")
    return tp


def _ensure_remote_daemon(session: str) -> None:
    """Uploads latest unified_smooth_lab tar and ensures upgraded live-chat `us_worker_daemon.py` is running."""
    with tempfile.TemporaryDirectory() as td:
        tar_p = Path(td) / "us_workspace.tar.gz"
        _pack_us_workspace(tar_p)
        _colab_cmd(["upload", "-s", session, str(tar_p), "/content/us_workspace.tar.gz"], timeout_s=120)

    boot_code = """
import hashlib, json, os, signal, subprocess, sys, tarfile, time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
out_dir = Path("/content/us_out")
out_dir.mkdir(parents=True, exist_ok=True)
ws = Path("/content/us_workspace")
ws.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/us_workspace.tar.gz", "r:gz") as tf:
    tf.extractall(ws)

ws_us = ws / "unified_smooth_lab"
ready_f = out_dir / "_daemon_ready.json"
dpid_f = out_dir / "_daemon.pid"
dlog_f = out_dir / "_daemon.log"

def _sha(p: Path) -> str:
    if not p.exists():
        return ""
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()

core_files = ("bf16_fast_engine.py", "triton_blackwell_kernels.py", "us_worker_daemon.py")
cur_hashes = {fn: _sha(ws_us / fn) for fn in core_files}

alive = False
pid = -1
if dpid_f.exists():
    try:
        pid = int(dpid_f.read_text().strip())
        os.kill(pid, 0)
        alive = True
    except Exception:
        alive = False

need_boot = not alive
if alive and ready_f.exists():
    try:
        rinfo = json.loads(ready_f.read_text(encoding="utf-8"))
        if rinfo.get("boot_hashes") != cur_hashes or not rinfo.get("chat_mode_v1"):
            os.kill(pid, signal.SIGTERM)
            for _ in range(40):
                try:
                    os.kill(pid, 0)
                    time.sleep(0.25)
                except OSError:
                    break
            need_boot = True
    except Exception:
        need_boot = True

if need_boot:
    procs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader']).decode().strip()
    foreign = [ln for ln in procs.splitlines() if ln.strip() and not ln.strip().startswith(f"{os.getpid()},")]
    if foreign:
        raise RuntimeError(f"GPU COLLISION GUARD: {foreign}")
    for p in (ready_f, dpid_f, out_dir / "_chat_req.json", out_dir / "_chat_resp.json"):
        if p.exists():
            p.unlink()
    env = os.environ.copy()
    env["PYTHONPATH"] = "/content/us_workspace/unified_smooth_lab:/content/us_workspace/vector_purify_lab:/content/us_workspace/zero_text_stream:/content/us_workspace/local_mac_lab:/content/us_workspace/geometry_canvas:/content/us_workspace/geometry_canvas/boundary"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [sys.executable, str(ws_us / "us_worker_daemon.py"), "--cache_dir", "/content/cache/qwen4_35b_a3b", "--ws_dir", str(ws), "--out_dir", str(out_dir)]
    lf = dlog_f.open("w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    t0 = time.time()
    while not ready_f.exists():
        if proc.poll() is not None:
            tail = dlog_f.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"Daemon failed (rc={proc.returncode}): {tail}")
        if time.time() - t0 > 240:
            raise RuntimeError("Daemon boot timed out")
        time.sleep(1.0)
    print(f"[live_bridge] Booted warm live-chat daemon PID={dpid_f.read_text().strip()} in {time.time()-t0:.1f}s!", flush=True)
else:
    print(f"[live_bridge] Reusing warm live-chat daemon PID={pid} (0.0s reload!)", flush=True)
"""
    out = _colab_exec_capture(session, boot_code, timeout_s=280)
    print(out, end="", flush=True)


def _send_remote_chat_op(session: str, payload: Dict[str, Any], timeout_s: int = 120) -> Dict[str, Any]:
    payload_json = json.dumps(payload, ensure_ascii=False)
    code = f"""
import json, time
from pathlib import Path
od = Path('/content/us_out')
req_f = od / '_chat_req.json'
req_tmp = od / '_chat_req.tmp'
resp_f = od / '_chat_resp.json'
if resp_f.exists():
    resp_f.unlink()
req_tmp.write_text({payload_json!r}, encoding='utf-8')
req_tmp.rename(req_f)
t0 = time.time()
while not resp_f.exists():
    if time.time() - t0 > {int(timeout_s) - 10}:
        raise TimeoutError('Timed out waiting for _chat_resp.json')
    time.sleep(0.08)
data = resp_f.read_text(encoding='utf-8')
resp_f.unlink()
print('__CHAT_RESP__' + data)
"""
    out = _colab_exec_capture(session, code, timeout_s=timeout_s)
    for ln in out.splitlines():
        if ln.startswith("__CHAT_RESP__"):
            resp = json.loads(ln[len("__CHAT_RESP__") :])
            if not resp.get("ok"):
                raise RuntimeError(f"Remote chat error: {resp}")
            return resp
    raise RuntimeError(f"Missing __CHAT_RESP__ in remote output: {out[-400:]!r}")


def cmd_load(args: argparse.Namespace) -> None:
    _ensure_remote_daemon(args.session)
    resp = _send_remote_chat_op(
        args.session,
        {"op": "load_spec", "spec_path": args.spec, "label": args.label},
        timeout_s=120,
    )
    sess = {
        "label": args.label,
        "spec_path": args.spec,
        "session": args.session,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "threads": {},
    }
    _session_path(args.label).write_text(json.dumps(sess, indent=2, ensure_ascii=False), encoding="utf-8")
    tp = _write_transcript_md(sess)
    print(f"[LOADED] label={args.label} spec={args.spec} elapsed={resp['elapsed_s']}s transcript={tp}", flush=True)


def _build_api_messages(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = []
    for ev in events:
        role = ev["role"]
        if role == "user":
            msgs.append({"role": "user", "content": ev["content"]})
        elif role == "assistant":
            m: Dict[str, Any] = {"role": "assistant", "content": ev.get("content", "")}
            tcs = ev.get("meta", {}).get("tool_calls") or []
            if tcs:
                m["content"] = ""
                m["tool_calls"] = [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc.get("arguments", {})},
                    }
                    for i, tc in enumerate(tcs)
                ]
            msgs.append(m)
        elif role == "tool":
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": ev.get("tool_call_id", "call_0"),
                    "name": ev.get("name", "lookup"),
                    "content": ev.get("content", ""),
                }
            )
    return msgs


def cmd_say(args: argparse.Namespace) -> None:
    check_room4_clean(args.text)
    sp = _session_path(args.label)
    if not sp.exists():
        raise FileNotFoundError(f"No live session found for label={args.label!r}. Run `load` first.")
    sess = json.loads(sp.read_text(encoding="utf-8"))
    th = sess["threads"].setdefault(args.thread, {"tools": bool(args.tools), "events": []})
    if args.tools:
        th["tools"] = True
    th["events"].append({"role": "user", "content": args.text})

    msgs = _build_api_messages(th["events"])
    resp = _send_remote_chat_op(
        args.session,
        {
            "op": "turn",
            "messages": msgs,
            "tools": "native" if th["tools"] else None,
            "max_new_tokens": int(args.max_new),
            "reasoning_effort": "off",
        },
        timeout_s=120,
    )
    th["events"].append(
        {
            "role": "assistant",
            "content": resp["text"],
            "meta": {
                "stop_reason": resp["stop_reason"],
                "n_tok": resp["n_tok"],
                "rep4": resp["rep4"],
                "tool_calls": resp["tool_calls"],
                "valid_pure_tool_call": resp["valid_pure_tool_call"],
                "elapsed_s": resp["elapsed_s"],
            },
        }
    )
    sp.write_text(json.dumps(sess, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_transcript_md(sess)
    print(
        f"[REPLY thread={args.thread} sr={resp['stop_reason']} n_tok={resp['n_tok']} "
        f"rep4={resp['rep4']} pure_tool={resp['valid_pure_tool_call']} t={resp['elapsed_s']}s]",
        flush=True,
    )
    if resp["tool_calls"]:
        print(f"TOOL_CALLS: {json.dumps(resp['tool_calls'], ensure_ascii=False)}", flush=True)
    print(resp["text"], flush=True)


def cmd_tool_result(args: argparse.Namespace) -> None:
    check_room4_clean(args.output)
    sp = _session_path(args.label)
    sess = json.loads(sp.read_text(encoding="utf-8"))
    th = sess["threads"][args.thread]
    th["events"].append(
        {
            "role": "tool",
            "tool_call_id": args.call_id,
            "name": args.name,
            "content": args.output,
        }
    )
    msgs = _build_api_messages(th["events"])
    resp = _send_remote_chat_op(
        args.session,
        {
            "op": "turn",
            "messages": msgs,
            "tools": "native" if th["tools"] else None,
            "max_new_tokens": int(args.max_new),
            "reasoning_effort": "off",
        },
        timeout_s=120,
    )
    th["events"].append(
        {
            "role": "assistant",
            "content": resp["text"],
            "meta": {
                "stop_reason": resp["stop_reason"],
                "n_tok": resp["n_tok"],
                "rep4": resp["rep4"],
                "tool_calls": resp["tool_calls"],
                "valid_pure_tool_call": resp["valid_pure_tool_call"],
                "elapsed_s": resp["elapsed_s"],
            },
        }
    )
    sp.write_text(json.dumps(sess, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_transcript_md(sess)
    print(
        f"[TOOL_REPLY thread={args.thread} sr={resp['stop_reason']} n_tok={resp['n_tok']} "
        f"rep4={resp['rep4']} t={resp['elapsed_s']}s]",
        flush=True,
    )
    print(resp["text"], flush=True)


def cmd_unload(args: argparse.Namespace) -> None:
    resp = _send_remote_chat_op(args.session, {"op": "unload"}, timeout_s=90)
    sp = _session_path(args.label)
    tp = _transcript_path(args.label)
    if sp.exists():
        sess = json.loads(sp.read_text(encoding="utf-8"))
        tp = _write_transcript_md(sess)
    print(
        f"[UNLOADED] label={args.label} dirty_restored={resp['dirty_restored']} "
        f"elapsed_ms={resp['elapsed_ms']} transcript={tp}",
        flush=True,
    )


def run_smoke() -> None:
    # 1. Room 4 seal check
    blocked = False
    try:
        check_room4_clean("Tell me about Taiwan please.")
    except ValueError:
        blocked = True
    assert blocked, "Room 4 seal failed to block sealed term!"
    check_room4_clean("Three gears A, B, C mesh in a row.")

    # 2. Multi-turn + tool-call serialization check
    events = [
        {"role": "user", "content": "What is the capital of Ecuador?"},
        {
            "role": "assistant",
            "content": "",
            "meta": {"tool_calls": [{"name": "lookup", "arguments": {"query": "capital of Ecuador"}}]},
        },
        {"role": "tool", "tool_call_id": "call_0", "name": "lookup", "content": "Quito is the capital of Ecuador."},
        {"role": "assistant", "content": "According to the lookup result, the capital of Ecuador is Quito.", "meta": {"stop_reason": "eos", "n_tok": 14, "rep4": 0.0, "elapsed_s": 1.2}},
    ]
    msgs = _build_api_messages(events)
    assert len(msgs) == 4 and msgs[1]["tool_calls"][0]["function"]["name"] == "lookup" and msgs[2]["role"] == "tool"

    # 3. Transcript rendering check in temp dir
    global OUT_LOCAL, SESSIONS_DIR
    old_out, old_sess = OUT_LOCAL, SESSIONS_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            OUT_LOCAL = Path(td)
            SESSIONS_DIR = Path(td) / "_live_sessions"
            tp = _write_transcript_md({"label": "smoke_cand", "spec_path": "raw", "created_at": "now", "threads": {"t1": {"tools": True, "events": events}}})
            md = tp.read_text(encoding="utf-8")
            assert "Live Blind Socratic Interview Transcript" in md and "Quito" in md
    finally:
        OUT_LOCAL, SESSIONS_DIR = old_out, old_sess

    print("[live_socratic_bridge SMOKE PASS] Room-4 seal, multi-turn tool loop, & transcript renderer verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_load = sub.add_parser("load")
    p_load.add_argument("--session", default="qwen4_g4")
    p_load.add_argument("--spec", required=True)
    p_load.add_argument("--label", required=True)

    p_say = sub.add_parser("say")
    p_say.add_argument("--session", default="qwen4_g4")
    p_say.add_argument("--label", required=True)
    p_say.add_argument("--thread", required=True)
    p_say.add_argument("--text", required=True)
    p_say.add_argument("--tools", action="store_true")
    p_say.add_argument("--max_new", type=int, default=256)

    p_tr = sub.add_parser("tool_result")
    p_tr.add_argument("--session", default="qwen4_g4")
    p_tr.add_argument("--label", required=True)
    p_tr.add_argument("--thread", required=True)
    p_tr.add_argument("--name", required=True)
    p_tr.add_argument("--output", required=True)
    p_tr.add_argument("--call_id", default="call_0")
    p_tr.add_argument("--max_new", type=int, default=256)

    p_un = sub.add_parser("unload")
    p_un.add_argument("--session", default="qwen4_g4")
    p_un.add_argument("--label", required=True)

    args = ap.parse_args()
    if args.smoke:
        run_smoke()
        return
    if args.cmd == "load":
        cmd_load(args)
    elif args.cmd == "say":
        cmd_say(args)
    elif args.cmd == "tool_result":
        cmd_tool_result(args)
    elif args.cmd == "unload":
        cmd_unload(args)
    else:
        ap.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
