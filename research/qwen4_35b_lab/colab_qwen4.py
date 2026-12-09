#!/usr/bin/env python3
"""Reusable Google AI Ultra Colab GPU runner (`colab_qwen4.py`) for `Qwen/Qwen4-35B-A3B`.

Uses official `google-colab-cli` against a persistent named Colab session (default: `qwen4_lab`).
Zero Modal spend! Automatically packages `geometry_canvas/` + `master_probe_suite.json`,
installs exact `transformers==5.27.0` + `flash-linear-attention` + `hf_transfer`, caches
`Qwen/Qwen4-35B-A3B` once on the persistent Colab SSD, runs the target stage script, and
downloads the JSON output back into `research/qwen4_35b_lab/out/`.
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

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parents[1]
SUITE_PATH = REPO_ROOT / "research" / "kimi_k31_lab" / "out" / "master_probe_atlas_v1" / "master_probe_suite.json"
OUT_LOCAL = LAB_DIR / "out"
COLAB_BIN = Path.home() / ".local" / "bin" / "colab"


def _colab_bin() -> str:
    return str(COLAB_BIN) if COLAB_BIN.exists() else "colab"


def _colab_cmd(args: List[str], timeout_s: int | None = None) -> None:
    cmd = [_colab_bin()] + args
    print(f"[colab_qwen4] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, timeout=timeout_s)


def _colab_exec_capture(session: str, code: str, timeout_s: int = 45) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_path = tf.name
    try:
        cmd = [_colab_bin(), "exec", "-s", session, "-f", tmp_path, "--timeout", str(timeout_s)]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 20)
        combined = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
        if res.returncode != 0 or "Connection was lost." in combined:
            raise RuntimeError(f"colab exec failed (rc={res.returncode}): {combined.strip()[-400:]}")
        return res.stdout or ""
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _pack_workspace(tar_path: Path) -> None:
    canvas_dir = LAB_DIR / "geometry_canvas"
    mac_dir = LAB_DIR / "local_mac_lab"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(canvas_dir.rglob("*")):
            if "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            rel = Path("geometry_canvas") / p.relative_to(canvas_dir)
            tf.add(p, arcname=str(rel))
        if mac_dir.exists():
            for p in sorted(mac_dir.rglob("*")):
                rel_parts = p.relative_to(mac_dir).parts
                if "__pycache__" in p.parts or p.suffix == ".pyc":
                    continue
                if rel_parts and rel_parts[0] in ("kit", "kit_v2", "teacher_quarry_nf4", "runs"):
                    continue
                if p.suffix in (".safetensors", ".pt", ".npz"):
                    continue
                rel = Path("local_mac_lab") / p.relative_to(mac_dir)
                tf.add(p, arcname=str(rel))
        tf.add(SUITE_PATH, arcname="master_probe_suite.json")


def _build_remote_bootstrap_script(
    stage_rel_script: str,
    stage_args: List[str],
    out_filename: str,
    model_dir: str = "/content/cache/qwen4_35b_a3b",
    remote_out_dir: str = "/content/out",
    quarry_only_shards: bool = False,
) -> str:
    args_repr = repr(stage_args)
    if quarry_only_shards:
        deps_and_dl = f"""
# Fast minimal deps for NF4 Quarry packing (no flash-linear-attention compile needed!)
marker = Path("/content/.qwen4_quarry_deps_v1")
if not marker.exists():
    print("[remote] Installing safetensors + huggingface_hub + hf_transfer...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "safetensors", "huggingface_hub", "hf_transfer"], check=True)
    marker.write_text("ok")

model_dir = Path({model_dir!r})
model_dir.mkdir(parents=True, exist_ok=True)
from huggingface_hub import hf_hub_download, snapshot_download
import json as _json
for meta_f in ("config.json", "model.safetensors.index.json"):
    if not (model_dir / meta_f).exists():
        hf_hub_download(repo_id="Qwen/Qwen4-35B-A3B", filename=meta_f, local_dir=str(model_dir))
wm = _json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
needed_shards = sorted({{
    shard for k, shard in wm.items()
    if ".mlp.experts." in k or ".mlp.gate.weight" in k
}})
missing_shards = [s for s in needed_shards if not (model_dir / s).exists()]
if missing_shards:
    print(f"[remote] Downloading {{len(missing_shards)}}/{{len(needed_shards)}} MoE shards (skipping 20.5B PLE & vision shards)...", flush=True)
    t_dl = time.time()
    snapshot_download(
        repo_id="Qwen/Qwen4-35B-A3B",
        local_dir=str(model_dir),
        allow_patterns=missing_shards,
    )
    print(f"[remote] MoE shards cached in {{(time.time()-t_dl)/60.0:.2f}} min!", flush=True)
else:
    print(f"[remote] Reusing all {{len(needed_shards)}} cached MoE shards at {{model_dir}}", flush=True)
"""
    else:
        deps_and_dl = f"""
# Install exact dependencies once (idempotent marker)
marker = Path("/content/.qwen4_deps_v1")
if not marker.exists():
    print("[remote] Installing exact transformers==5.27.0 + hf_transfer + flash-linear-attention...", flush=True)
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers==5.27.0", "safetensors", "einops",
        "huggingface_hub", "hf_transfer", "tiktoken", "blobfile", "datasets",
        "flash-linear-attention",
    ], check=True)
    marker.write_text("ok")
    print(f"[remote] Deps installed in {{time.time()-t0:.1f}}s", flush=True)

# Cache Qwen/Qwen4-35B-A3B weights once on local Colab SSD
model_dir = Path({model_dir!r})
idx_file = model_dir / "model.safetensors.index.json"
if not idx_file.exists():
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"[remote] Downloading Qwen/Qwen4-35B-A3B -> {{model_dir}} ...", flush=True)
    t_dl = time.time()
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id="Qwen/Qwen4-35B-A3B",
        local_dir=str(model_dir),
        ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
    )
    print(f"[remote] Model cached in {{(time.time()-t_dl)/60.0:.2f}} min!", flush=True)
else:
    print(f"[remote] Reusing cached model at {{model_dir}}", flush=True)
"""
    return f"""
import os, subprocess, sys, tarfile, time
from pathlib import Path

t0 = time.time()
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

ws = Path("/content/workspace")
ws.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/qwen4_workspace.tar.gz", "r:gz") as tf:
    tf.extractall(ws)
print(f"[remote] Extracted workspace to {{ws}}", flush=True)
{deps_and_dl}
out_dir = Path({remote_out_dir!r})
out_dir.mkdir(parents=True, exist_ok=True)
log_f = out_dir / "_remote_run.log"
rc_f = out_dir / "_remote_run.rc"
pid_f = out_dir / "_remote_run.pid"
for old_f in (log_f, rc_f, pid_f, out_dir / {out_filename!r}):
    if old_f.exists():
        old_f.unlink()

wrapper_py = out_dir / "_run_wrapper.py"
run_cmd = [
    sys.executable,
    str(ws / {stage_rel_script!r}),
    "--cache_dir", str(model_dir),
    "--suite_path", str(ws / "master_probe_suite.json"),
    "--out_dir", str(out_dir),
] + {args_repr}
wrapper_src = "\\n".join([
    "import os, subprocess, sys",
    "from pathlib import Path",
    "env = os.environ.copy()",
    "env['PYTHONPATH'] = '/content/workspace/local_mac_lab:/content/workspace/geometry_canvas:/content/workspace/geometry_canvas/boundary:/content/workspace/geometry_canvas/sealed_exam'",
    "env['PYTHONUNBUFFERED'] = '1'",
    f"cmd = {{run_cmd!r}}",
    f"log_f = Path({{str(log_f)!r}})",
    f"rc_f = Path({{str(rc_f)!r}})",
    "with log_f.open('w', encoding='utf-8', buffering=1) as lf:",
    "    lf.write('[remote] Running: ' + ' '.join(cmd) + '\\\\n')",
    "    lf.flush()",
    "    p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)",
    "    rc = p.wait()",
    "    lf.write('\\\\n[remote] EXIT_CODE=' + str(rc) + '\\\\n')",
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
print(f"[remote] DETACHED_PID={{proc.pid}} log={{log_f}}", flush=True)
"""


def _wait_for_detached_remote(session: str, remote_out_dir: str, out_filename: str, poll_s: int = 20) -> None:
    offset = 0
    consecutive_err = 0
    t0 = time.time()
    while True:
        code = "\n".join([
            "import json, os",
            "from pathlib import Path",
            f"od = Path({remote_out_dir!r})",
            "lf = od / '_remote_run.log'",
            "rf = od / '_remote_run.rc'",
            "pf = od / '_remote_run.pid'",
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
            print(f"[colab_qwen4] poll warning ({consecutive_err}/3): {exc}", flush=True)
            if consecutive_err >= 3:
                raise RuntimeError(f"Lost Colab connection 3 times in a row while monitoring {session}: {exc}") from exc
            time.sleep(5)
            continue

        marker_line = None
        for ln in out.splitlines():
            if ln.startswith("__POLL__"):
                marker_line = ln[len("__POLL__") :]
        if marker_line is None:
            consecutive_err += 1
            print(f"[colab_qwen4] malformed poll output ({consecutive_err}/3): {out[-200:]!r}", flush=True)
            if consecutive_err >= 3:
                raise RuntimeError("Colab poll returned no __POLL__ payload 3 times in a row.")
            time.sleep(5)
            continue

        st = json.loads(marker_line)
        if st["data"]:
            print(st["data"], end="", flush=True)
        offset = int(st["sz"])

        if st["rc"] is not None:
            rc_int = int(st["rc"])
            if rc_int != 0:
                raise RuntimeError(f"Remote stage script exited with code {rc_int}")
            if not st["exists_out"]:
                raise RuntimeError(f"Remote exited 0 but expected output {remote_out_dir}/{out_filename} missing!")
            print(f"[colab_qwen4] Remote detached job FINISHED cleanly in {(time.time()-t0)/60.0:.2f} min!", flush=True)
            return

        if not st["alive"]:
            raise RuntimeError(f"Remote detached process died unexpectedly without writing {remote_out_dir}/_remote_run.rc!")

        time.sleep(poll_s)


def _download_resilient(session: str, rem_p: str, loc_p: Path, chunk_mb: int = 400, max_workers: int = 3) -> None:
    """Download file from Colab; automatically chunks files > 650 MiB so Jupyter proxy never stalls."""
    loc_p.parent.mkdir(parents=True, exist_ok=True)
    sz_out = _colab_exec_capture(
        session,
        f"import json; from pathlib import Path; p=Path({rem_p!r}); print('__SZ__' + json.dumps(p.stat().st_size if p.exists() else -1))",
        timeout_s=30,
    )
    rem_sz = -1
    for ln in sz_out.splitlines():
        if ln.startswith("__SZ__"):
            rem_sz = int(json.loads(ln[len("__SZ__") :]))
    if rem_sz < 0:
        raise FileNotFoundError(f"Remote file not found on {session}: {rem_p}")

    if loc_p.exists() and loc_p.stat().st_size == rem_sz:
        print(f"[colab_qwen4] Already have {loc_p.name} ({rem_sz / (1024**2):.1f} MiB) — skipping.", flush=True)
        return

    if rem_sz <= 650 * 1024 * 1024:
        _colab_cmd(["download", "-s", session, rem_p, str(loc_p)], timeout_s=180)
        assert loc_p.stat().st_size == rem_sz, f"Size mismatch for {loc_p.name}: {loc_p.stat().st_size} != {rem_sz}"
        print(f"[colab_qwen4] Downloaded -> {loc_p} ({rem_sz / (1024**2):.1f} MiB)", flush=True)
        return

    chunk_bytes = chunk_mb * 1024 * 1024
    print(
        f"[colab_qwen4] Splitting large file {Path(rem_p).name} ({rem_sz / (1024**3):.2f} GiB) into {chunk_mb} MiB chunks...",
        flush=True,
    )
    split_code = "\n".join([
        "import json",
        "from pathlib import Path",
        f"src = Path({rem_p!r})",
        "cdir = src.parent / '_chunks'",
        "cdir.mkdir(parents=True, exist_ok=True)",
        f"csz = {chunk_bytes}",
        "parts = []",
        "with src.open('rb') as fin:",
        "    idx = 0",
        "    while True:",
        "        chunk = fin.read(csz)",
        "        if not chunk: break",
        "        pf = cdir / f'{src.name}.part{idx:03d}'",
        "        if not pf.exists() or pf.stat().st_size != len(chunk):",
        "            pf.write_bytes(chunk)",
        "        parts.append((str(pf), len(chunk)))",
        "        idx += 1",
        "print('__PARTS__' + json.dumps(parts))",
    ])
    sp_out = _colab_exec_capture(session, split_code, timeout_s=180)
    parts = None
    for ln in sp_out.splitlines():
        if ln.startswith("__PARTS__"):
            parts = json.loads(ln[len("__PARTS__") :])
    assert parts, f"Failed to split {rem_p}: {sp_out[-300:]}"

    loc_cdir = loc_p.parent / "_chunks"
    loc_cdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def _dl_one(idx_part: Tuple[int, Tuple[str, int]]) -> Path:
        idx, (r_part, p_sz) = idx_part
        l_part = loc_cdir / Path(r_part).name
        if l_part.exists() and l_part.stat().st_size == p_sz:
            return l_part
        for attempt in range(1, 4):
            try:
                cmd = [_colab_bin(), "download", "-s", session, r_part, str(l_part)]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=180)
                if l_part.exists() and l_part.stat().st_size == p_sz:
                    print(
                        f"  [chunk {idx+1:02d}/{len(parts):02d}] {l_part.name} ({p_sz/(1024**2):.1f} MiB) OK ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
                    return l_part
            except Exception as exc:
                print(f"  [chunk {idx+1:02d}/{len(parts):02d}] retry {attempt}/3: {exc}", flush=True)
                time.sleep(3)
        raise RuntimeError(f"Failed downloading chunk {r_part} after 3 attempts")

    ordered_local: List[Path] = [loc_cdir / Path(rp).name for rp, _ in parts]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_dl_one, item) for item in enumerate(parts)]
        for fut in as_completed(futs):
            fut.result()

    # Reassemble atomically & verify exact byte count
    tmp_out = loc_p.with_suffix(loc_p.suffix + ".tmp")
    with tmp_out.open("wb") as fout:
        for lp in ordered_local:
            with lp.open("rb") as fin:
                while True:
                    buf = fin.read(16 * 1024 * 1024)
                    if not buf:
                        break
                    fout.write(buf)
    assert tmp_out.stat().st_size == rem_sz, f"Reassembled size mismatch: {tmp_out.stat().st_size} != {rem_sz}"
    tmp_out.replace(loc_p)
    for lp in ordered_local:
        lp.unlink(missing_ok=True)
    # Clean remote chunks to save Colab SSD space (best-effort)
    try:
        _colab_exec_capture(
            session,
            f"import shutil; from pathlib import Path; shutil.rmtree(Path({rem_p!r}).parent / '_chunks', ignore_errors=True); print('OK')",
            timeout_s=30,
        )
    except Exception as exc:
        print(f"[colab_qwen4] remote chunk cleanup warning (non-fatal): {exc}", flush=True)
    print(
        f"[colab_qwen4] Reassembled -> {loc_p} ({rem_sz / (1024**3):.2f} GiB) in {time.time()-t0:.1f}s!",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=str, default="qwen4_lab")
    ap.add_argument("--mode", type=str, default="stage12a")
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--ctx_seqs", type=int, default=64)
    ap.add_argument("--static_vocab_n", type=int, default=4096)
    ap.add_argument("--micro_batch", type=int, default=32)
    ap.add_argument("--skip_remote_run", action="store_true", help="Only download already-extracted files")
    ap.add_argument("--attach", action="store_true", help="Attach to an already-running detached remote job")
    ap.add_argument("--layers", type=str, default="0-39", help="Layer range for pack_quarry_nf4 mode")
    ap.add_argument("--dl_workers", type=int, default=3, help="Parallel download workers for multi-file transfers")
    args = ap.parse_args()

    remote_out_dir = "/content/out"
    download_list: List[Tuple[str, Path]] = []

    if args.mode == "stage12a":
        stage_script = "geometry_canvas/sealed_exam/eval_stage12a_zero_trivia_half_b.py"
        stage_args = [
            "--per_ring_b", str(args.per_ring_b),
            "--ctx_seqs", str(args.ctx_seqs),
            "--static_vocab_n", str(args.static_vocab_n),
            "--micro_batch", str(args.micro_batch),
        ]
        out_name = "stage12a_zero_trivia_half_b.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "stage12b":
        stage_script = "geometry_canvas/sealed_exam/eval_stage12b_one_law_split.py"
        stage_args = [
            "--per_ring_b", str(args.per_ring_b),
            "--max_len", str(args.max_len),
            "--micro_batch", str(args.micro_batch),
            "--per_domain_ctx", "32",
            "--static_vocab_limit", "0",
        ]
        out_name = "stage12b_one_law_split_half_b.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "extract_mac_kit":
        stage_script = "local_mac_lab/extract_mac_lab_kit.py"
        stage_args = [
            "--per_domain_seqs", "16",
            "--seq_len", "256",
            "--snap_per_seq", "32",
            "--micro_batch", str(args.micro_batch),
            "--hk_sigma", "0.35",
        ]
        remote_out_dir = "/content/out/mac_kit"
        out_name = "kit_manifest.json"
        kit_local = LAB_DIR / "local_mac_lab" / "kit"
        kit_local.mkdir(parents=True, exist_ok=True)
        for fn in (
            "kit_manifest.json",
            "meta_and_tokenizer.tar.gz",
            "five_prompts_teacher_ref.pt",
            "qwen4_backbone_1.81B_bf16.safetensors",
            "gramians_32k_fp32.safetensors",
            "snapshots_4k_bf16.safetensors",
        ):
            download_list.append((f"{remote_out_dir}/{fn}", kit_local / fn))
    elif args.mode == "pack_quarry_nf4":
        stage_script = "local_mac_lab/pack_teacher_quarry_nf4.py"
        stage_args = [
            "--layers", str(args.layers),
            "--group_size", "64",
            "--audit_layers", "12,24",
        ]
        remote_out_dir = "/content/out/teacher_quarry_nf4"
        out_name = "quarry_manifest.json"
        q_local = LAB_DIR / "local_mac_lab" / "teacher_quarry_nf4"
        q_local.mkdir(parents=True, exist_ok=True)
        download_list.append((f"{remote_out_dir}/quarry_manifest.json", q_local / "quarry_manifest.json"))
        # Parse layer spec for local download list
        layer_ids: List[int] = []
        for part in str(args.layers).split(","):
            part = part.strip()
            if "-" in part:
                a, b = part.split("-", 1)
                layer_ids.extend(range(int(a), int(b) + 1))
            elif part:
                layer_ids.append(int(part))
        for L in sorted(set(layer_ids)):
            fn = f"quarry_L{L:02d}.safetensors"
            download_list.append((f"{remote_out_dir}/{fn}", q_local / fn))
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    if not args.skip_remote_run:
        pong = _colab_exec_capture(args.session, "print('__PONG__')", timeout_s=25)
        if "__PONG__" not in pong:
            raise RuntimeError(f"Colab session {args.session} failed health ping: {pong[-200:]!r}")
        print(f"[colab_qwen4] Session {args.session} health ping OK!", flush=True)

        if not args.attach:
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                tar_p = td_p / "qwen4_workspace.tar.gz"
                _pack_workspace(tar_p)
                print(f"[colab_qwen4] Packed workspace ({tar_p.stat().st_size / 1024:.1f} KiB)", flush=True)
                _colab_cmd(["upload", "-s", args.session, str(tar_p), "/content/qwen4_workspace.tar.gz"], timeout_s=120)

                run_py = td_p / "run_remote.py"
                run_py.write_text(
                    _build_remote_bootstrap_script(
                        stage_script,
                        stage_args,
                        out_name,
                        remote_out_dir=remote_out_dir,
                        quarry_only_shards=(args.mode == "pack_quarry_nf4"),
                    ),
                    encoding="utf-8",
                )
                cmd = [_colab_bin(), "exec", "-s", args.session, "-f", str(run_py), "--timeout", "600"]
                print(f"[colab_qwen4] $ {' '.join(cmd)}", flush=True)
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=630)
                combined = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
                print(combined, end="", flush=True)
                if res.returncode != 0 or "Connection was lost." in combined or "DETACHED_PID=" not in combined:
                    raise RuntimeError(f"Failed to launch detached remote job (rc={res.returncode})")

        _wait_for_detached_remote(args.session, remote_out_dir, out_name, poll_s=20)

    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    if args.mode == "pack_quarry_nf4" and len(download_list) > 2:
        # Download manifest first, then all 408 MiB layer files in parallel with retries (resumable!)
        man_rem, man_loc = download_list[0]
        _download_resilient(args.session, man_rem, man_loc, chunk_mb=400, max_workers=3)
        layer_items = download_list[1:]
        t_dl = time.time()

        def _dl_layer(item: Tuple[int, Tuple[str, Path]]) -> None:
            idx, (rem_p, loc_p) = item
            for attempt in range(1, 4):
                try:
                    _download_resilient(args.session, rem_p, loc_p, chunk_mb=450, max_workers=2)
                    print(
                        f"[colab_qwen4] [{idx + 1:02d}/{len(layer_items):02d}] {loc_p.name} ready ({(time.time()-t_dl)/60.0:.1f} min elapsed)",
                        flush=True,
                    )
                    return
                except Exception as exc:
                    print(f"[colab_qwen4] {loc_p.name} retry {attempt}/3: {exc}", flush=True)
                    time.sleep(3)
            raise RuntimeError(f"Failed to download {loc_p.name} after 3 attempts")

        with ThreadPoolExecutor(max_workers=max(1, int(args.dl_workers))) as pool:
            futs = [pool.submit(_dl_layer, it) for it in enumerate(layer_items)]
            for fut in as_completed(futs):
                fut.result()
        print(f"[colab_qwen4] All {len(layer_items)} NF4 Quarry layers ready in {(time.time()-t_dl)/60.0:.2f} min!", flush=True)
    else:
        for rem_p, loc_p in download_list:
            _download_resilient(args.session, rem_p, loc_p, chunk_mb=400, max_workers=3)
            if loc_p.name == "meta_and_tokenizer.tar.gz":
                with tarfile.open(loc_p, "r:gz") as tf:
                    tf.extractall(loc_p.parent)
                print(f"[colab_qwen4] Extracted config + tokenizer into {loc_p.parent}", flush=True)


if __name__ == "__main__":
    main()
