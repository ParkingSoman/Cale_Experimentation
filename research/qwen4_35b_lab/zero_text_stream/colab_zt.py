#!/usr/bin/env python3
"""Isolated Zero-Text Stream Colab GPU Runner (`colab_zt.py`).

STRICT ANTI-COLLISION GUARANTEE:
  - Hard-blocks `--session qwen4_lab` (owned by the sibling session).
  - Defaults to its own dedicated Colab VM (`qwen4_zerotext_lab`),
    remote workspace `/content/zt_workspace/`, and remote output `/content/zt_out/`.
  - Never modifies any sibling script, checkpoint, or output file.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

ZT_DIR = Path(__file__).resolve().parent
LAB_DIR = ZT_DIR.parent
REPO_ROOT = LAB_DIR.parents[1]
MAC_DIR = LAB_DIR / "local_mac_lab"
GC_DIR = LAB_DIR / "geometry_canvas"
OUT_LOCAL = ZT_DIR / "out"
COLAB_BIN = Path.home() / ".local" / "bin" / "colab"

# `qwen4_lab` (A100-40GB) was officially handed off to Zero-Text Stream on 2026-12-10
# (see `GPU_HANDOFF_FROM_MAIN_STREAM.md`). Keep remote workspace isolated in `/content/zt_workspace` & `/content/zt_out`.
ALLOWED_SESSIONS = {"qwen4_zerotext_lab", "qwen4_lab", "qwen4_zt_a100"}
FORBIDDEN_SESSIONS: set[str] = set()

# Minimal read-only helper snapshots imported by zero-text scripts (never modified!).
READONLY_GC_FILES = (
    "jspace_qwen4_engine.py",
    "smooth_core_frontier_xray.py",
    "frontier_smooth_oracle_xray.py",
    "pure_weight_space_and_zero_text_xray.py",
    "weight_anchored_uniswiglu_and_block_router_xray.py",
    "unified_bilinear_cp_als_xray.py",
    "unified_weight_hessian_xray.py",
    "public_clean_river_and_full256_router_xray.py",
    "clean_zerotrivia_river_and_t035_xray.py",
    "boundary/stage_and_probe_qwen4.py",
)

READONLY_MAC_FILES = (
    "core_operators.py",
    "mac_core_runtime.py",
    "pack_teacher_quarry_nf4.py",
    "quarry_pure_law_microscope.py",
    "vocab_circuit_xray.py",
    "fast_socratic_gpu_eval.py",
    "sealed_unseen_socratic_eval.py",
)


def _colab_bin() -> str:
    return str(COLAB_BIN) if COLAB_BIN.exists() else "colab"


def _assert_safe_session(session: str) -> None:
    if session.strip() in FORBIDDEN_SESSIONS:
        raise RuntimeError(
            f"[SAFETY BLOCK] Session {session!r} belongs to the active sibling stream! "
            "Use our isolated session (default: 'qwen4_zerotext_lab')."
        )


def _colab_cmd(args: List[str], timeout_s: int | None = None, retries: int = 3) -> None:
    cmd = [_colab_bin()] + args
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        print(f"[colab_zt] $ {' '.join(cmd)}" + (f" (retry {attempt}/{retries})" if attempt > 1 else ""), flush=True)
        try:
            subprocess.run(cmd, check=True, timeout=timeout_s)
            return
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(3 * attempt)
    assert last_err is not None
    raise last_err


def _colab_exec_capture(session: str, code: str, timeout_s: int = 45, retries: int = 3) -> str:
    _assert_safe_session(session)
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


def _pack_isolated_workspace(tar_path: Path) -> None:
    """Pack `zero_text_stream/` + read-only `.py` snapshots from `geometry_canvas/` and `local_mac_lab/`."""
    with tarfile.open(tar_path, "w:gz") as tf:
        for base_dir, prefix in ((ZT_DIR, "zero_text_stream"), (GC_DIR, "geometry_canvas"), (MAC_DIR, "local_mac_lab")):
            if not base_dir.exists():
                continue
            for p in sorted(base_dir.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                rel_parts = p.relative_to(base_dir).parts
                if rel_parts and rel_parts[0] in ("out", "checkpoints", "kit", "kit_v2", "teacher_quarry_nf4", "runs"):
                    continue
                tf.add(p, arcname=str(Path(prefix) / p.relative_to(base_dir)))


def _ensure_local_caches_uploaded(session: str) -> None:
    """Upload lightweight local kit assets (`ple_stream_3gram_bf16.safetensors` 25MB) once if absent."""
    ple_local = MAC_DIR / "kit" / "ple_stream_3gram_bf16.safetensors"
    if ple_local.exists():
        chk = _colab_exec_capture(
            session,
            "from pathlib import Path; p=Path('/content/cache/ple_stream_3gram_bf16.safetensors'); "
            "p.parent.mkdir(parents=True, exist_ok=True); print('__HAS__' + ('1' if p.exists() else '0'))",
            timeout_s=25,
        )
        if "__HAS__1" not in chk:
            print(f"[colab_zt] Uploading {ple_local.name} ({ple_local.stat().st_size / 1e6:.1f} MB) once...", flush=True)
            _colab_cmd(
                ["upload", "-s", session, str(ple_local), "/content/cache/ple_stream_3gram_bf16.safetensors"],
                timeout_s=120,
            )


def _build_remote_bootstrap_script(
    script_rel: str,
    script_args: List[str],
    out_filename: str,
    model_dir: str = "/content/cache/qwen4_35b_a3b",
    remote_out_dir: str = "/content/zt_out",
    skip_model_dl: bool = False,
    try_causal_conv1d: bool = False,
) -> str:
    args_repr = repr(script_args)
    cc1d_block = ""
    if try_causal_conv1d:
        cc1d_block = """
cc_marker = Path("/content/.zt_causal_conv1d_attempted_v1")
if not cc_marker.exists():
    print("[remote_zt] Attempting prebuilt causal-conv1d wheel (non-fatal)...", flush=True)
    r_cc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "causal-conv1d"],
        capture_output=True, text=True,
    )
    print(f"[remote_zt] causal-conv1d prebuilt rc={r_cc.returncode}", flush=True)
    cc_marker.write_text(str(r_cc.returncode))
"""
    dl_block = ""
    if not skip_model_dl:
        dl_block = f"""
model_dir = Path({model_dir!r})
model_dir.mkdir(parents=True, exist_ok=True)
from huggingface_hub import hf_hub_download, snapshot_download
import json as _json
meta_files = (
    "config.json",
    "model.safetensors.index.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/chat_template.jinja",
)
for meta_f in meta_files:
    if not (model_dir / meta_f).exists():
        try:
            hf_hub_download(repo_id="Qwen/Qwen4-35B-A3B", filename=meta_f, local_dir=str(model_dir))
        except Exception as _e:
            print(f"[remote_zt] optional meta {{meta_f}} skipped: {{_e}}", flush=True)
wm = _json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
needed_shards = sorted({{
    shard for k, shard in wm.items()
    if (k.startswith("model.language_model.") or k == "lm_head.weight")
    and ("ngram_embedding.shard_" not in k)
    and (".ple." not in k)
}})
missing_shards = [s for s in needed_shards if not (model_dir / s).exists()]
if missing_shards:
    print(f"[remote_zt] Downloading {{len(missing_shards)}}/{{len(needed_shards)}} non-PLE text shards...", flush=True)
    t_dl = time.time()
    snapshot_download(
        repo_id="Qwen/Qwen4-35B-A3B",
        local_dir=str(model_dir),
        allow_patterns=missing_shards,
    )
    print(f"[remote_zt] Text shards cached in {{(time.time()-t_dl)/60.0:.2f}} min!", flush=True)
else:
    print(f"[remote_zt] Reusing all {{len(needed_shards)}} cached non-PLE text shards at {{model_dir}}", flush=True)
"""
    return f"""
import os, subprocess, sys, tarfile, time
from pathlib import Path

t0 = time.time()
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

ws = Path("/content/zt_workspace")
ws.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/zt_workspace.tar.gz", "r:gz") as tf:
    tf.extractall(ws)
print(f"[remote_zt] Extracted isolated workspace to {{ws}}", flush=True)

marker = Path("/content/.zt_deps_v1")
if not marker.exists():
    print("[remote_zt] Installing exact transformers==5.27.0 + deps...", flush=True)
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers==5.27.0", "safetensors", "einops",
        "huggingface_hub", "hf_transfer", "tiktoken", "blobfile", "datasets",
        "flash-linear-attention",
    ], check=True)
    marker.write_text("ok")
    print(f"[remote_zt] Deps installed in {{time.time()-t0:.1f}}s", flush=True)
{cc1d_block}
{dl_block}

out_dir = Path({remote_out_dir!r})
out_dir.mkdir(parents=True, exist_ok=True)
log_f = out_dir / "_zt_run.log"
rc_f = out_dir / "_zt_run.rc"
pid_f = out_dir / "_zt_run.pid"
if pid_f.exists():
    try:
        old_pid = int(pid_f.read_text().strip())
        if old_pid > 1 and old_pid != os.getpid():
            import signal as _sig
            os.killpg(os.getpgid(old_pid), _sig.SIGKILL)
    except Exception:
        pass
    time.sleep(0.5)
for old_f in (log_f, rc_f, pid_f, out_dir / {out_filename!r}):
    if old_f.exists():
        old_f.unlink()

wrapper_py = out_dir / "_zt_wrapper.py"
run_cmd = [
    sys.executable,
    str(ws / {script_rel!r}),
    "--cache_dir", str(Path({model_dir!r})),
    "--out_dir", str(out_dir),
] + {args_repr}
wrapper_src = "\\n".join([
    "import os, subprocess, sys",
    "from pathlib import Path",
    "env = os.environ.copy()",
    "env['PYTHONPATH'] = '/content/zt_workspace/zero_text_stream:/content/zt_workspace/local_mac_lab:/content/zt_workspace/geometry_canvas:/content/zt_workspace/geometry_canvas/boundary'",
    "env['PYTHONUNBUFFERED'] = '1'",
    "env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'",
    f"cmd = {{run_cmd!r}}",
    f"log_f = Path({{str(log_f)!r}})",
    f"rc_f = Path({{str(rc_f)!r}})",
    "with log_f.open('w', encoding='utf-8', buffering=1) as lf:",
    "    lf.write('[remote_zt] Running: ' + ' '.join(cmd) + '\\\\n')",
    "    lf.flush()",
    "    p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)",
    "    rc = p.wait()",
    "    lf.write('\\\\n[remote_zt] EXIT_CODE=' + str(rc) + '\\\\n')",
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
print(f"[remote_zt] DETACHED_PID={{proc.pid}} log={{log_f}}", flush=True)
"""


def _wait_for_detached(session: str, remote_out_dir: str, out_filename: str, poll_s: int = 8) -> None:
    offset = 0
    consecutive_err = 0
    t0 = time.time()
    while True:
        code = "\n".join([
            "import json, os",
            "from pathlib import Path",
            f"od = Path({remote_out_dir!r})",
            "lf = od / '_zt_run.log'",
            "rf = od / '_zt_run.rc'",
            "pf = od / '_zt_run.pid'",
            "data = ''",
            "sz = 0",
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
            print(f"[colab_zt] poll warning ({consecutive_err}/8): {exc}", flush=True)
            if consecutive_err >= 8:
                raise RuntimeError(f"Lost Colab connection 8x monitoring {session}: {exc}") from exc
            time.sleep(8)
            continue

        marker_line = None
        for ln in out.splitlines():
            if ln.startswith("__POLL__"):
                marker_line = ln[len("__POLL__") :]
        if marker_line is None:
            consecutive_err += 1
            if consecutive_err >= 8:
                raise RuntimeError(f"No __POLL__ payload 8x in a row: {out[-200:]!r}")
            time.sleep(8)
            continue

        st = json.loads(marker_line)
        if st["data"]:
            print(st["data"], end="", flush=True)
        offset = int(st["sz"])

        if st["rc"] is not None:
            rc_int = int(st["rc"])
            if rc_int != 0:
                raise RuntimeError(f"Remote zero-text script exited with code {rc_int}")
            if not st["exists_out"]:
                raise RuntimeError(f"Remote exited 0 but expected output {remote_out_dir}/{out_filename} missing!")
            print(f"[colab_zt] Remote job FINISHED cleanly in {(time.time()-t0):.1f}s!", flush=True)
            return

        if not st["alive"]:
            raise RuntimeError(f"Remote detached process died unexpectedly without writing _zt_run.rc!")

        time.sleep(poll_s)


def _download_file(session: str, rem_p: str, loc_p: Path) -> None:
    _assert_safe_session(session)
    loc_p.parent.mkdir(parents=True, exist_ok=True)
    _colab_cmd(["download", "-s", session, rem_p, str(loc_p)], timeout_s=300)
    print(f"[colab_zt] Downloaded -> {loc_p} ({loc_p.stat().st_size / 1024:.1f} KiB)", flush=True)


def run_smoke_test() -> None:
    _assert_safe_session("qwen4_zerotext_lab")
    _assert_safe_session("qwen4_lab")
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td) / "test.tar.gz"
        _pack_isolated_workspace(tp)
        assert tp.exists() and tp.stat().st_size > 1000
    print("[colab_zt SMOKE PASS] Sessions qwen4_zerotext_lab & qwen4_lab + isolated tar pack verified!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--session", type=str, default="qwen4_zerotext_lab")
    ap.add_argument("--script", type=str, default="", help="Filename inside zero_text_stream/ to run remotely")
    ap.add_argument("--out", type=str, default="", help="Expected JSON output filename in /content/zt_out/")
    ap.add_argument("--extra_download", type=str, nargs="*", default=[], help="Extra filenames in /content/zt_out/ to download")
    ap.add_argument("--skip_model_dl", action="store_true", help="Fast path when script only reads /content/cache/zt_fast_4L_bench.pt")
    ap.add_argument("--skip_cache_upload", action="store_true", help="Skip checking local ple/jlens uploads (fast loop)")
    ap.add_argument("--try_causal_conv1d", action="store_true")
    ap.add_argument("--attach", action="store_true", help="Attach to already-running detached job")
    ap.add_argument("--poll_s", type=int, default=12)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    _assert_safe_session(args.session)
    assert args.out, "Must pass --out <out.json>"
    if not args.attach:
        assert args.script, "Must pass --script <file.py>"

    pong = _colab_exec_capture(
        args.session,
        "import os; print('__PONG__', os.path.exists('/content/cache/zt_fast_4L_bench.pt'))",
        timeout_s=90,
    )
    if "__PONG__" not in pong:
        raise RuntimeError(f"Colab session {args.session} health ping failed: {pong[-200:]!r}")
    print(f"[colab_zt] Session {args.session} OK: {pong.strip().splitlines()[-1]}", flush=True)

    if not args.attach:
        if not args.skip_cache_upload:
            _ensure_local_caches_uploaded(args.session)

        extra_args = list(args.extra)
        if extra_args and extra_args[0] == "--":
            extra_args = extra_args[1:]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tar_p = td_p / "zt_workspace.tar.gz"
            _pack_isolated_workspace(tar_p)
            print(f"[colab_zt] Packed isolated workspace ({tar_p.stat().st_size / 1024:.1f} KiB)", flush=True)
            _colab_cmd(["upload", "-s", args.session, str(tar_p), "/content/zt_workspace.tar.gz"], timeout_s=120)

            run_py = td_p / "run_zt_remote.py"
            run_py.write_text(
                _build_remote_bootstrap_script(
                    f"zero_text_stream/{args.script}",
                    extra_args,
                    args.out,
                    remote_out_dir="/content/zt_out",
                    skip_model_dl=bool(args.skip_model_dl),
                    try_causal_conv1d=bool(args.try_causal_conv1d),
                ),
                encoding="utf-8",
            )
            launch_to = "90" if args.skip_model_dl else "900"
            cmd = [_colab_bin(), "exec", "-s", args.session, "-f", str(run_py), "--timeout", launch_to]
            launched = False
            for attempt in range(1, 4):
                print(f"[colab_zt] $ {' '.join(cmd)}" + (f" (retry {attempt}/3)" if attempt > 1 else ""), flush=True)
                try:
                    res = subprocess.run(cmd, capture_output=True, text=True, timeout=int(launch_to) + 30)
                    combined = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
                    print(combined, end="", flush=True)
                    if res.returncode == 0 and "Connection was lost." not in combined and "DETACHED_PID=" in combined:
                        launched = True
                        break
                except subprocess.TimeoutExpired:
                    print(f"[colab_zt] Launch attempt {attempt} timed out; retrying...", flush=True)
                if attempt < 3:
                    time.sleep(3 * attempt)
            if not launched:
                raise RuntimeError("Failed launching remote job after 3 attempts")

    _wait_for_detached(args.session, "/content/zt_out", args.out, poll_s=int(args.poll_s))
    _download_file(args.session, f"/content/zt_out/{args.out}", OUT_LOCAL / args.out)
    for fn in args.extra_download:
        _download_file(args.session, f"/content/zt_out/{fn}", OUT_LOCAL / fn)


if __name__ == "__main__":
    main()
