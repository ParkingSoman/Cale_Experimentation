#!/usr/bin/env python3
"""Isolated Colab A100 runner for `unified_smooth_lab/`.

Uses `/content/us_workspace/` and `/content/us_out/` (reusing read-only `/content/cache/`
and read-only `/content/vp_out/stage1_vector_stats.pt`) so it NEVER collides with
`vector_purify_lab/` or any sibling folder. Includes a strict GPU collision guard.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import List

US_DIR = Path(__file__).resolve().parent
LAB_DIR = US_DIR.parent
VP_DIR = LAB_DIR / "vector_purify_lab"
MAC_DIR = LAB_DIR / "local_mac_lab"
GC_DIR = LAB_DIR / "geometry_canvas"
ZT_DIR = LAB_DIR / "zero_text_stream"
OUT_LOCAL = US_DIR / "out"
COLAB_BIN = Path.home() / ".local" / "bin" / "colab"


def _colab_bin() -> str:
    return str(COLAB_BIN) if COLAB_BIN.exists() else "colab"


def _colab_cmd(args: List[str], timeout_s: int | None = None, retries: int = 3) -> None:
    cmd = [_colab_bin()] + args
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        print(f"[run_colab_us] $ {' '.join(cmd)}" + (f" (retry {attempt}/{retries})" if attempt > 1 else ""), flush=True)
        try:
            subprocess.run(cmd, check=True, timeout=timeout_s)
            return
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(3 * attempt)
    assert last_err is not None
    raise last_err


def _colab_exec_capture(session: str, code: str, timeout_s: int = 60, retries: int = 3) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_path = tf.name
    try:
        last_msg = ""
        for attempt in range(1, retries + 1):
            cmd = [_colab_bin(), "exec", "-s", session, "-f", tmp_path, "--timeout", str(timeout_s)]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 20)
                combined = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
                if res.returncode == 0 and "Connection was lost." not in combined:
                    return res.stdout or ""
                last_msg = f"rc={res.returncode}: {combined.strip()[-400:]}"
            except subprocess.TimeoutExpired as e:
                last_msg = f"TimeoutExpired: {e}"
            if attempt < retries:
                time.sleep(3 * attempt)
        raise RuntimeError(f"colab exec failed ({last_msg})")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _pack_us_workspace(tar_path: Path) -> None:
    """Pack `unified_smooth_lab/` + minimal read-only helper `.py` modules."""
    readonly_helpers = [
        (VP_DIR / "honest_eval.py", "vector_purify_lab/honest_eval.py"),
        (VP_DIR / "behavioral_portrait_eval.py", "vector_purify_lab/behavioral_portrait_eval.py"),
        (VP_DIR / "stage1_vector_anatomy_40L.py", "vector_purify_lab/stage1_vector_anatomy_40L.py"),
        (GC_DIR / "canvas_api.py", "geometry_canvas/canvas_api.py"),
        (GC_DIR / "jspace_qwen4_engine.py", "geometry_canvas/jspace_qwen4_engine.py"),
        (GC_DIR / "boundary" / "stage_and_probe_qwen4.py", "geometry_canvas/boundary/stage_and_probe_qwen4.py"),
        (MAC_DIR / "core_operators.py", "local_mac_lab/core_operators.py"),
        (MAC_DIR / "mac_core_runtime.py", "local_mac_lab/mac_core_runtime.py"),
        (MAC_DIR / "pack_teacher_quarry_nf4.py", "local_mac_lab/pack_teacher_quarry_nf4.py"),
        (ZT_DIR / "zt_engine_utils.py", "zero_text_stream/zt_engine_utils.py"),
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(US_DIR.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            tf.add(p, arcname=str(Path("unified_smooth_lab") / p.relative_to(US_DIR)))
        for src, arc in readonly_helpers:
            if src.exists():
                tf.add(src, arcname=arc)


def _check_gpu(session: str) -> str:
    code = """
import subprocess
from pathlib import Path
print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader']).decode().strip())
procs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader']).decode().strip()
print('ACTIVE_GPU_PROCS:', procs if procs else 'NONE (100% IDLE)')
print('CACHE_MODEL:', Path('/content/cache/qwen4_35b_a3b/model.safetensors.index.json').exists())
print('CACHE_NF4:', Path('/content/cache/qwen4_nf4_gpu_cache/_nf4_cache_complete_v1.json').exists())
print('CACHE_PLE:', Path('/content/cache/ple_stream_3gram_bf16.safetensors').exists())
print('CACHE_RAW_BF16:', Path('/content/us_out/_cached_raw_bf16.json').exists())
print('CACHE_ST1:', Path('/content/vp_out/stage1_vector_stats.pt').exists())
"""
    out = _colab_exec_capture(session, code, timeout_s=45)
    print(out, end="", flush=True)
    return out


def _build_remote_bootstrap(script_rel: str, script_args: List[str], out_filename: str) -> str:
    return f"""
import os, signal, subprocess, sys, tarfile, time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
out_dir = Path("/content/us_out")
out_dir.mkdir(parents=True, exist_ok=True)
log_f = out_dir / "_us_run.log"
rc_f = out_dir / "_us_run.rc"
pid_f = out_dir / "_us_run.pid"
if pid_f.exists():
    try:
        old_pid = int(pid_f.read_text().strip())
        if old_pid > 1 and old_pid != os.getpid():
            os.killpg(os.getpgid(old_pid), signal.SIGKILL)
    except Exception:
        pass
    time.sleep(1.5)

procs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader']).decode().strip()
foreign_procs = [ln for ln in procs.splitlines() if ln.strip() and not ln.strip().startswith(f"{{os.getpid()}},")]
if foreign_procs:
    raise RuntimeError(f"GPU COLLISION GUARD: active foreign GPU process detected: {{foreign_procs}}")

ws = Path("/content/us_workspace")
ws.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/us_workspace.tar.gz", "r:gz") as tf:
    tf.extractall(ws)
print(f"[remote_us] Extracted workspace to {{ws}}", flush=True)
for old_f in (log_f, rc_f, pid_f, out_dir / {out_filename!r}):
    if old_f.exists():
        old_f.unlink()

run_cmd = [
    sys.executable,
    str(ws / "unified_smooth_lab" / {script_rel!r}),
    "--cache_dir", "/content/cache/qwen4_35b_a3b",
    "--out_dir", str(out_dir),
] + {repr(script_args)}

wrapper_py = out_dir / "_us_wrapper.py"
wrapper_src = "\\n".join([
    "import os, subprocess",
    "from pathlib import Path",
    "env = os.environ.copy()",
    "env['PYTHONPATH'] = '/content/us_workspace/unified_smooth_lab:/content/us_workspace/vector_purify_lab:/content/us_workspace/zero_text_stream:/content/us_workspace/local_mac_lab:/content/us_workspace/geometry_canvas:/content/us_workspace/geometry_canvas/boundary'",
    "env['PYTHONUNBUFFERED'] = '1'",
    "env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'",
    f"cmd = {{run_cmd!r}}",
    f"log_f = Path({{str(log_f)!r}})",
    f"rc_f = Path({{str(rc_f)!r}})",
    "with log_f.open('w', encoding='utf-8', buffering=1) as lf:",
    "    lf.write('[remote_us] Running: ' + ' '.join(cmd) + '\\\\n')",
    "    lf.flush()",
    "    p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)",
    "    rc = p.wait()",
    "    lf.write('\\\\n[remote_us] EXIT_CODE=' + str(rc) + '\\\\n')",
    "    lf.flush()",
    "rc_f.write_text(str(rc), encoding='utf-8')",
])
wrapper_py.write_text(wrapper_src, encoding="utf-8")
proc = subprocess.Popen(
    [sys.executable, str(wrapper_py)],
    start_new_session=True,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    stdin=subprocess.DEVNULL,
)
pid_f.write_text(str(proc.pid), encoding="utf-8")
print(f"[remote_us] DETACHED_PID={{proc.pid}} log={{log_f}}", flush=True)
"""


def _wait_for_detached(session: str, out_filename: str, poll_s: int = 8) -> None:
    offset = 0
    consecutive_err = 0
    t0 = time.time()
    while True:
        code = "\n".join([
            "import json, os",
            "from pathlib import Path",
            "od = Path('/content/us_out')",
            "lf = od / '_us_run.log'",
            "rf = od / '_us_run.rc'",
            "pf = od / '_us_run.pid'",
            "data, sz = '', 0",
            "if lf.exists():",
            "    b = lf.read_bytes()",
            "    sz = len(b)",
            f"    data = b[{offset}:].decode('utf-8', 'replace')",
            "rc = rf.read_text().strip() if rf.exists() else None",
            "pid = int(pf.read_text().strip()) if pf.exists() else -1",
            "alive = False",
            "if pid > 0:",
            "    try:",
            "        os.kill(pid, 0)",
            "        alive = True",
            "    except OSError:",
            "        alive = False",
            f"exists_out = (od / {out_filename!r}).exists()",
            "print('__POLL__' + json.dumps({'sz': sz, 'rc': rc, 'alive': alive, 'exists_out': exists_out, 'data': data}))",
        ])
        try:
            out = _colab_exec_capture(session, code, timeout_s=45)
            consecutive_err = 0
        except Exception as exc:
            consecutive_err += 1
            print(f"[run_colab_us] poll warning ({consecutive_err}/8): {exc}", flush=True)
            if consecutive_err >= 8:
                raise
            time.sleep(8)
            continue

        marker_line = None
        for ln in out.splitlines():
            if ln.startswith("__POLL__"):
                marker_line = ln[len("__POLL__") :]
        if marker_line is None:
            consecutive_err += 1
            if consecutive_err >= 8:
                raise RuntimeError(f"No __POLL__ payload: {out[-200:]!r}")
            time.sleep(8)
            continue

        st = json.loads(marker_line)
        if st["data"]:
            print(st["data"], end="", flush=True)
        offset = int(st["sz"])

        if st["rc"] is not None:
            rc_int = int(st["rc"])
            if rc_int != 0:
                raise RuntimeError(f"Remote script exited with code {rc_int}")
            if not st["exists_out"]:
                raise RuntimeError(f"Remote exited 0 but /content/us_out/{out_filename} missing!")
            print(f"[run_colab_us] Finished cleanly in {(time.time() - t0):.1f}s!", flush=True)
            return
        if not st["alive"]:
            raise RuntimeError("Remote detached process died without writing _us_run.rc")
        time.sleep(poll_s)


def _build_daemon_submit(script_rel: str, script_args: List[str], out_filename: str) -> str:
    return f"""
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
log_f = out_dir / "_us_run.log"
rc_f = out_dir / "_us_run.rc"
ready_f = out_dir / "_daemon_ready.json"
req_f = out_dir / "_daemon_req.json"
dpid_f = out_dir / "_daemon.pid"
dlog_f = out_dir / "_daemon.log"

def _sha(p: Path) -> str:
    if not p.exists():
        return ""
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()

core_files = ("bf16_fast_engine.py", "triton_blackwell_kernels.py", "us_worker_daemon.py")
cur_hashes = {{fn: _sha(ws_us / fn) for fn in core_files}}

daemon_alive = False
daemon_pid = -1
if dpid_f.exists():
    try:
        daemon_pid = int(dpid_f.read_text().strip())
        os.kill(daemon_pid, 0)
        daemon_alive = True
    except Exception:
        daemon_alive = False

need_boot = not daemon_alive
if daemon_alive and ready_f.exists():
    try:
        rinfo = json.loads(ready_f.read_text(encoding="utf-8"))
        if rinfo.get("boot_hashes") != cur_hashes:
            print("[remote_us] Core engine changed -> restarting persistent GPU daemon...", flush=True)
            os.kill(daemon_pid, signal.SIGTERM)
            for _ in range(40):
                try:
                    os.kill(daemon_pid, 0)
                    time.sleep(0.25)
                except OSError:
                    break
            need_boot = True
    except Exception:
        need_boot = True
elif daemon_alive:
    need_boot = False  # still booting

if need_boot:
    procs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader']).decode().strip()
    foreign_procs = [ln for ln in procs.splitlines() if ln.strip() and not ln.strip().startswith(f"{{os.getpid()}},")]
    if foreign_procs:
        raise RuntimeError(f"GPU COLLISION GUARD: active foreign GPU process detected before daemon boot: {{foreign_procs}}")
    for p in (ready_f, req_f, dpid_f):
        if p.exists():
            p.unlink()
    env = os.environ.copy()
    env["PYTHONPATH"] = "/content/us_workspace/unified_smooth_lab:/content/us_workspace/vector_purify_lab:/content/us_workspace/zero_text_stream:/content/us_workspace/local_mac_lab:/content/us_workspace/geometry_canvas:/content/us_workspace/geometry_canvas/boundary"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [sys.executable, str(ws_us / "us_worker_daemon.py"), "--cache_dir", "/content/cache/qwen4_35b_a3b", "--ws_dir", str(ws), "--out_dir", str(out_dir)]
    lf = dlog_f.open("w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    print(f"[remote_us] Booting persistent daemon PID={{proc.pid}} (one-time ~50s model load)...", flush=True)
    t_wait = time.time()
    while not ready_f.exists():
        if proc.poll() is not None:
            tail = dlog_f.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"Daemon failed to boot (rc={{proc.returncode}}): {{tail}}")
        if time.time() - t_wait > 240:
            raise RuntimeError("Daemon boot timed out after 240s")
        time.sleep(1.0)
    daemon_pid = int(dpid_f.read_text().strip())
    print(f"[remote_us] Daemon READY (PID={{daemon_pid}}) in {{time.time() - t_wait:.1f}}s!", flush=True)
else:
    print(f"[remote_us] Reusing LIVE persistent daemon (PID={{daemon_pid}}) -> 0.0s model load!", flush=True)

for old_f in (log_f, rc_f, out_dir / {out_filename!r}):
    if old_f.exists():
        old_f.unlink()

(out_dir / "_us_run.pid").write_text(str(daemon_pid), encoding="utf-8")
req_tmp = out_dir / "_daemon_req.tmp"
req_tmp.write_text(json.dumps({{
    "script_path": str(ws_us / {script_rel!r}),
    "argv": {repr(script_args)},
    "log_file": str(log_f),
    "rc_file": str(rc_f),
}}), encoding="utf-8")
req_tmp.rename(req_f)
print(f"[remote_us] DETACHED_PID={{daemon_pid}} (daemon job queued) log={{log_f}}", flush=True)
"""


def _stop_daemon(session: str) -> None:
    code = """
import os, signal, time
from pathlib import Path
od = Path('/content/us_out')
dpid_f = od / '_daemon.pid'
(od / '_daemon_stop').write_text('1', encoding='utf-8')
if dpid_f.exists():
    try:
        pid = int(dpid_f.read_text().strip())
        os.kill(pid, signal.SIGTERM)
        for _ in range(30):
            try:
                os.kill(pid, 0)
                time.sleep(0.25)
            except OSError:
                break
        print(f'[remote_us] Stopped daemon PID={pid}')
    except Exception as e:
        print(f'[remote_us] Daemon stop note: {e}')
else:
    print('[remote_us] No active daemon PID file.')
"""
    print(_colab_exec_capture(session, code, timeout_s=45), end="", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check_gpu", action="store_true")
    ap.add_argument("--daemon", action="store_true", help="Reuse persistent GPU daemon (0.0s reload between runs)")
    ap.add_argument("--stop_daemon", action="store_true", help="Cleanly stop persistent GPU daemon")
    ap.add_argument("--session", type=str, default="qwen4_g4")
    ap.add_argument("--script", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--extra_download", type=str, nargs="*", default=[])
    ap.add_argument("--poll_s", type=int, default=8)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    if args.smoke:
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "us.tar.gz"
            _pack_us_workspace(tp)
            assert tp.exists() and tp.stat().st_size > 1000
            with tarfile.open(tp, "r:gz") as tf:
                names = set(tf.getnames())
            for req in (
                "unified_smooth_lab/bf16_fast_engine.py",
                "unified_smooth_lab/balanced_binding_eval.py",
                "unified_smooth_lab/geom_attn_harness.py",
                "unified_smooth_lab/us_worker_daemon.py",
            ):
                assert req in names, f"Missing required helper module in packed workspace: {req}"
            ds = _build_daemon_submit("dummy.py", ["--foo"], "dummy.json")
            assert "DETACHED_PID=" in ds and "_daemon_req.json" in ds
        print("[run_colab_us SMOKE PASS] Isolated unified_smooth_lab tar pack + daemon submit verified!")
        return

    if args.check_gpu:
        _check_gpu(args.session)
        return

    if args.stop_daemon:
        _stop_daemon(args.session)
        return

    assert args.script and args.out, "Must pass --script <file.py> --out <out.json>"
    extra_args = list(args.extra)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tar_p = td_p / "us_workspace.tar.gz"
        _pack_us_workspace(tar_p)
        print(f"[run_colab_us] Packed isolated us_workspace ({tar_p.stat().st_size / 1024:.1f} KiB)", flush=True)
        _colab_cmd(["upload", "-s", args.session, str(tar_p), "/content/us_workspace.tar.gz"], timeout_s=120)

        run_py = td_p / "launch_us.py"
        if args.daemon:
            run_py.write_text(_build_daemon_submit(args.script, extra_args, args.out), encoding="utf-8")
            res = _colab_exec_capture(args.session, run_py.read_text(encoding="utf-8"), timeout_s=280)
        else:
            run_py.write_text(_build_remote_bootstrap(args.script, extra_args, args.out), encoding="utf-8")
            res = _colab_exec_capture(args.session, run_py.read_text(encoding="utf-8"), timeout_s=90)
        print(res, end="", flush=True)
        if "DETACHED_PID=" not in res:
            raise RuntimeError(f"Launch failed: {res[-300:]!r}")

    _wait_for_detached(args.session, args.out, poll_s=int(args.poll_s))
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    for fn in [args.out] + list(args.extra_download):
        loc = OUT_LOCAL / fn
        _colab_cmd(["download", "-s", args.session, f"/content/us_out/{fn}", str(loc)], timeout_s=300)
        print(f"[run_colab_us] Downloaded -> {loc} ({loc.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
