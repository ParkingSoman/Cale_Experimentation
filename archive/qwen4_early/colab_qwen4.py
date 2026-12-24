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
    text_no_ple_shards: bool = False,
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
    elif text_no_ple_shards:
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

# Cache ONLY non-PLE text shards of Qwen/Qwen4-35B-A3B (~68 GB instead of 112 GB!)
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
            print(f"[remote] optional meta {{meta_f}} skipped: {{_e}}", flush=True)
wm = _json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
needed_shards = sorted({{
    shard for k, shard in wm.items()
    if (k.startswith("model.language_model.") or k == "lm_head.weight")
    and ("ngram_embedding.shard_" not in k)
    and (".ple." not in k)
}})
missing_shards = [s for s in needed_shards if not (model_dir / s).exists()]
if missing_shards:
    print(f"[remote] Downloading {{len(missing_shards)}}/{{len(needed_shards)}} non-PLE text shards (skipping 41 GB PLE & vision)...", flush=True)
    t_dl = time.time()
    snapshot_download(
        repo_id="Qwen/Qwen4-35B-A3B",
        local_dir=str(model_dir),
        allow_patterns=missing_shards,
    )
    print(f"[remote] Text shards cached in {{(time.time()-t_dl)/60.0:.2f}} min!", flush=True)
else:
    print(f"[remote] Reusing all {{len(needed_shards)}} cached non-PLE text shards at {{model_dir}}", flush=True)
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
    "env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'",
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
            out = _colab_exec_capture(session, code, timeout_s=75)
            consecutive_err = 0
        except Exception as exc:
            consecutive_err += 1
            print(f"[colab_qwen4] poll warning ({consecutive_err}/5): {exc}", flush=True)
            if consecutive_err >= 5:
                raise RuntimeError(f"Lost Colab connection 5 times in a row while monitoring {session}: {exc}") from exc
            time.sleep(8)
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
        timeout_s=75,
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
    ap.add_argument("--skip_large_downloads", action="store_true", help="Skip downloading .safetensors checkpoints (JSON only — fast A100-only R&D!)")
    ap.add_argument("--attach", action="store_true", help="Attach to an already-running detached remote job")
    ap.add_argument("--layers", type=str, default="0-39", help="Layer range for pack_quarry_nf4 mode")
    ap.add_argument("--dl_workers", type=int, default=3, help="Parallel download workers for multi-file transfers")
    ap.add_argument("--sweeps", type=int, default=2, help="Haar-orthogonal VJP sweeps for jspace_phase1")
    ap.add_argument("--seq_len", type=int, default=96, help="Calibration sequence length for jspace_phase1 / smooth_*")
    ap.add_argument("--probe_layers", type=str, default="0,8,16,20,28,35,39", help="Probe layers for smooth_frontier")
    ap.add_argument("--n_docs", type=int, default=120, help="Diverse docs for smooth_frontier")
    ap.add_argument("--n_ellip_tr", type=int, default=20480, help="Ellipsoid train draws for smooth_frontier")
    ap.add_argument("--n_ellip_va", type=int, default=4096, help="Ellipsoid val draws for smooth_frontier")
    ap.add_argument("--ou_pairs", type=int, default=12, help="Antithetic OU stencil pairs for smooth_frontier")
    ap.add_argument("--n_jac_pts", type=int, default=192, help="Jacobian points for smooth_frontier")
    ap.add_argument("--extra_args", nargs=argparse.REMAINDER, default=[], help="Extra CLI args forwarded to remote script")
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
    elif args.mode == "jspace_phase1":
        stage_script = "geometry_canvas/jspace_lens_builder.py"
        stage_args = [
            "--sweeps", str(args.sweeps),
            "--batch_size", str(args.micro_batch),
            "--seq_len", str(args.seq_len),
            "--xray_stride", "2",
        ]
        remote_out_dir = "/content/out/jspace"
        out_name = "jspace_phase1_lens_audit.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
        ]
    elif args.mode == "jspace_phase2":
        stage_script = "geometry_canvas/jspace_firewall.py"
        stage_args = [
            "--lens_path", "/content/out/jspace/j_lens_40L.safetensors",
            "--max_new_tokens", "96",
            "--workspace_start", "22",
            "--workspace_end", "39",
        ]
        remote_out_dir = "/content/out/jspace"
        out_name = "jspace_phase2_firewall_eval.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "jspace_phase3":
        stage_script = "geometry_canvas/jspace_circuit_xray.py"
        stage_args = [
            "--lens_path", "/content/out/jspace/j_lens_40L.safetensors",
        ]
        remote_out_dir = "/content/out/jspace"
        out_name = "jspace_phase3_circuit_xray.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
            (f"{remote_out_dir}/jspace_circuit_scores_40L.safetensors", OUT_LOCAL / "jspace_circuit_scores_40L.safetensors"),
        ]
    elif args.mode == "jspace_phase4":
        stage_script = "local_mac_lab/jspace_rcm_foundry.py"
        stage_args = [
            "--lens_path", "/content/out/jspace/j_lens_40L.safetensors",
            "--circuit_path", "/content/out/jspace/jspace_circuit_scores_40L.safetensors",
        ]
        remote_out_dir = "/content/out/jspace"
        out_name = "jspace_phase4_rcm_foundry.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
            (f"{remote_out_dir}/rcm_jspace_2p9B.safetensors", LAB_DIR / "local_mac_lab" / "kit_v2" / "rcm_jspace_2p9B.safetensors"),
        ]
    elif args.mode == "smooth_frontier":
        stage_script = "geometry_canvas/smooth_core_frontier_xray.py"
        stage_args = [
            "--probe_layers", args.probe_layers,
            "--n_docs", str(args.n_docs),
            "--seq_len", str(args.seq_len),
            "--n_ellip_tr", str(args.n_ellip_tr),
            "--n_ellip_va", str(args.n_ellip_va),
            "--ou_pairs", str(args.ou_pairs),
            "--n_jac_pts", str(args.n_jac_pts),
        ]
        remote_out_dir = "/content/out/smooth_core"
        out_name = "smooth_core_frontier_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_oracle":
        stage_script = "geometry_canvas/smooth_core_oracle_curve.py"
        stage_args = [
            "--max_new_tokens", "48",
        ]
        remote_out_dir = "/content/out/smooth_core"
        out_name = "smooth_core_oracle_curve.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_tangent":
        stage_script = "geometry_canvas/tangent_atlas_and_subspace_probe.py"
        stage_args = [
            "--n_docs", str(args.n_docs),
            "--seq_len", str(args.seq_len),
            "--max_new_tokens", "56",
        ]
        remote_out_dir = "/content/out/smooth_core"
        out_name = "tangent_atlas_and_subspace_probe.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_catscan":
        stage_script = "geometry_canvas/cat_scan_smooth_core.py"
        stage_args = [
            "--n_docs", str(args.n_docs),
            "--seq_len", str(args.seq_len),
        ]
        remote_out_dir = "/content/out/smooth_core"
        out_name = "cat_scan_smooth_core.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter4":
        stage_script = "geometry_canvas/chat_manifold_catscan_and_usolve.py"
        stage_args = [
            "--n_dialogues", "200",
            "--max_len", "160",
        ]
        remote_out_dir = "/content/out/smooth_core"
        out_name = "chat_manifold_catscan_and_usolve.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter66":
        stage_script = "geometry_canvas/iter66_L25_reasdec_and_L15_sweetspot_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter66_L25_reasdec_and_L15_sweetspot_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter65":
        stage_script = "geometry_canvas/iter65_50k_zoomout_L06_19_smooth_temp_law_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter65_50k_zoomout_L06_19_smooth_temp_law_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter64":
        stage_script = "geometry_canvas/iter64_zo63_smoking_gun_autopsy.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter64_zo63_smoking_gun_autopsy.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter62":
        stage_script = "geometry_canvas/iter62_band_autopsy_g1qkvz_balanced12k_deg2_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter62_band_autopsy_g1qkvz_balanced12k_deg2_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter61":
        stage_script = "geometry_canvas/iter61_sink_fix_and_band_autopsy_pristine_40L.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter61_sink_fix_and_band_autopsy_pristine_40L.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter60":
        stage_script = "geometry_canvas/iter60_50k_zoomout_pristine_topm_w0_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter60_50k_zoomout_pristine_topm_w0_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter59":
        stage_script = "geometry_canvas/iter59_wanda_sparse_32k_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter59_wanda_sparse_32k_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter58":
        stage_script = "geometry_canvas/iter58_loop_cure_and_exactprune_40L.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter58_loop_cure_and_exactprune_40L.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter57":
        stage_script = "geometry_canvas/iter57_local_chart_subspace_atlas_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter57_local_chart_subspace_atlas_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter56":
        stage_script = "geometry_canvas/iter56_expert_functional_rank_and_jweighted_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter56_expert_functional_rank_and_jweighted_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter55":
        stage_script = "geometry_canvas/iter55_50k_zoomout_kurtosis_spikiness_law_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter55_50k_zoomout_kurtosis_spikiness_law_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter53":
        stage_script = "geometry_canvas/iter53_iter52_vs_iter47_surgical_autopsy.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter53_iter52_vs_iter47_surgical_autopsy.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter51":
        stage_script = "geometry_canvas/iter51_soft075_wide_and_multiout_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter51_soft075_wide_and_multiout_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter50b":
        stage_script = "geometry_canvas/iter50b_bbcompress_bug_and_tucker_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter50b_bbcompress_bug_and_tucker_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter50":
        stage_script = "geometry_canvas/iter50_50k_zoomout_phase_despike_tucker_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter50_50k_zoomout_phase_despike_tucker_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter49":
        stage_script = "geometry_canvas/iter49_oracle_4room_zo34_and_10kx_cores_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter49_oracle_4room_zo34_and_10kx_cores_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter48":
        stage_script = "geometry_canvas/iter48_preblock_transport_and_mhead_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter48_preblock_transport_and_mhead_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter45":
        stage_script = "geometry_canvas/iter45_50k_zoomout_subword_and_twostage_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter45_50k_zoomout_subword_and_twostage_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter44":
        stage_script = "geometry_canvas/iter44_smoking_gun_prob07_autopsy.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter44_smoking_gun_prob07_autopsy.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter42":
        stage_script = "geometry_canvas/iter42_m7_sobolev_and_backbone_sweetspot.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter42_m7_sobolev_and_backbone_sweetspot.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter41":
        stage_script = "geometry_canvas/iter41_backbone_svd_and_m7_sobolev_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter41_backbone_svd_and_m7_sobolev_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter40":
        stage_script = "geometry_canvas/iter40_50k_zoomout_m7_autopsy_scaling_and_backbone.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter40_50k_zoomout_m7_autopsy_scaling_and_backbone.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter38":
        stage_script = "geometry_canvas/iter38_inverse_blur_raw_top8_target_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter38_inverse_blur_raw_top8_target.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter35":
        stage_script = "geometry_canvas/iter35_50k_zoomout_smooth_frontier_and_autopsy.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter35_50k_zoomout_smooth_frontier_and_autopsy.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter33":
        stage_script = "geometry_canvas/iter33_contextual_sobolev_and_lexical_split_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter33_contextual_sobolev_and_lexical_split.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter32":
        stage_script = "geometry_canvas/iter32_smooth_chart_atlas_and_causal_j_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter32_smooth_chart_atlas_and_causal_j.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter31":
        stage_script = "geometry_canvas/iter31_expert_topology_and_k_curve_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter31_expert_topology_and_k_curve.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter30":
        stage_script = "geometry_canvas/iter30_1000x_architectures_and_wholesystem_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter30_1000x_architectures_and_wholesystem.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter28":
        stage_script = "geometry_canvas/public_clean_river_and_full256_router_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter28_public_clean_river_and_full256.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter27":
        stage_script = "geometry_canvas/clean_zerotrivia_river_and_t035_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter27_zerotrivia_zerocousin_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_forge_zo":
        stage_script = "local_mac_lab/zero_overfit_rcm_foundry.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "zero_overfit_foundry_latest.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter26":
        stage_script = "geometry_canvas/ten_thousand_x_physics_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter26_ten_thousand_x_physics.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter25":
        stage_script = "geometry_canvas/back_half_loop_bisect_and_bottleneck_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter25_back_half_bisect_and_bottleneck.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter24":
        stage_script = "geometry_canvas/frontier_smooth_oracle_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter24_frontier_smooth_oracle_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_fast_forge":
        stage_script = "local_mac_lab/fast_slice_foundry.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "fast_slice_foundry_latest.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter23":
        stage_script = "geometry_canvas/socratic_loop_autopsy_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter23_socratic_loop_autopsy.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter22":
        stage_script = "geometry_canvas/pure_weight_space_and_zero_text_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter22_pure_weight_space_and_zero_text.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_forge_us":
        stage_script = "local_mac_lab/uniswiglu_foundry.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "uniswiglu_foundry.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
            (f"{remote_out_dir}/rcm_uniswiglu_40L.safetensors", LAB_DIR / "local_mac_lab" / "kit_v2" / "rcm_uniswiglu_40L.safetensors"),
        ]
    elif args.mode == "smooth_iter20":
        stage_script = "geometry_canvas/weight_anchored_uniswiglu_and_block_router_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter20_weight_anchored_uniswiglu_and_block_router.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_ws_coadapt":
        stage_script = "local_mac_lab/whole_system_coadapt_foundry.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "whole_system_coadapt_foundry.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
            (f"{remote_out_dir}/ws_backbone_deltas_40L.safetensors", LAB_DIR / "local_mac_lab" / "kit_v2" / "ws_backbone_deltas_40L.safetensors"),
        ]
    elif args.mode == "smooth_iter18":
        stage_script = "geometry_canvas/decision_token_jspace_and_backbone_coadapt_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter18_decision_token_jspace_and_coadapt.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter17":
        stage_script = "geometry_canvas/ub_paradox_autopsy_and_residual_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter17_ub_paradox_autopsy.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_forge_ub":
        stage_script = "local_mac_lab/unified_bilinear_foundry.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "unified_bilinear_foundry.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
            (f"{remote_out_dir}/rcm_unified_bilinear_40L.safetensors", LAB_DIR / "local_mac_lab" / "kit_v2" / "rcm_unified_bilinear_40L.safetensors"),
        ]
    elif args.mode == "smooth_iter15":
        stage_script = "geometry_canvas/unified_bilinear_cp_als_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter15_unified_bilinear_cp_als.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter14":
        stage_script = "geometry_canvas/full2048_router_bilinear_and_quad_oracle_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter14_full2048_router_bilinear_and_quad_oracle.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter13":
        stage_script = "geometry_canvas/unified_weight_hessian_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter13_unified_weight_hessian_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter12":
        stage_script = "geometry_canvas/inside_expert_despike_and_unified_field_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter12_inside_expert_despike_and_depth2.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter11":
        stage_script = "geometry_canvas/surgical_autopsy_and_jspace_attn_poly_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter11_autopsy_and_jspace_attn_poly.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_forge_hk":
        stage_script = "local_mac_lab/hybrid_kernel_poly_foundry.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "hybrid_kernel_poly_foundry.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
            (f"{remote_out_dir}/rcm_hybrid_poly_rbf_40L.safetensors", LAB_DIR / "local_mac_lab" / "kit_v2" / "rcm_hybrid_poly_rbf_40L.safetensors"),
            (f"{remote_out_dir}/rcm_poly128_350M_40L.safetensors", LAB_DIR / "local_mac_lab" / "kit_v2" / "rcm_poly128_350M_40L.safetensors"),
        ]
    elif args.mode == "smooth_iter9":
        stage_script = "geometry_canvas/manifold_200k_active_poly_and_router_rank_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "iter9_manifold_and_router_rank_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_forge_sr":
        stage_script = "local_mac_lab/softrouter_exactweight_foundry.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "softrouter_exactweight_foundry.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
            (f"{remote_out_dir}/rcm_softrouter_40L.safetensors", LAB_DIR / "local_mac_lab" / "kit_v2" / "rcm_softrouter_40L.safetensors"),
        ]
    elif args.mode == "smooth_iter7":
        stage_script = "geometry_canvas/full2048_kernel_and_softrouter_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "full2048_kernel_and_softrouter_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_iter6":
        stage_script = "geometry_canvas/eigen_smoothness_and_100pct_core_xray.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "eigen_smoothness_xray.json"
        download_list = [(f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name)]
    elif args.mode == "smooth_eval_gb":
        stage_script = "local_mac_lab/gated_bilinear_foundry.py"
        stage_args = ["--eval_only"] + (list(args.extra_args) if args.extra_args else [])
        remote_out_dir = "/content/out/smooth_core"
        out_name = "gated_bilinear_foundry.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
            (f"{remote_out_dir}/rcm_gated_bilinear_40L.safetensors", LAB_DIR / "local_mac_lab" / "kit_v2" / "rcm_gated_bilinear_40L.safetensors"),
        ]
    elif args.mode == "smooth_forge_gb":
        stage_script = "local_mac_lab/gated_bilinear_foundry.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "gated_bilinear_foundry.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
            (f"{remote_out_dir}/rcm_gated_bilinear_40L.safetensors", LAB_DIR / "local_mac_lab" / "kit_v2" / "rcm_gated_bilinear_40L.safetensors"),
        ]
    elif args.mode == "smooth_forge":
        stage_script = "local_mac_lab/smooth_core_foundry_40L.py"
        stage_args = list(args.extra_args) if args.extra_args else []
        remote_out_dir = "/content/out/smooth_core"
        out_name = "smooth_core_foundry_40L.json"
        download_list = [
            (f"{remote_out_dir}/{out_name}", OUT_LOCAL / out_name),
            (f"{remote_out_dir}/rcm_smooth_core_40L.safetensors", LAB_DIR / "local_mac_lab" / "kit_v2" / "rcm_smooth_core_40L.safetensors"),
        ]
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    if not args.skip_remote_run:
        pong = ""
        for _attempt in range(3):
            try:
                pong = _colab_exec_capture(args.session, "print('__PONG__')", timeout_s=60)
                if "__PONG__" in pong:
                    break
            except Exception as _pe:
                if "FileExistsError" in str(_pe):
                    raise
                print(f"[colab_qwen4] health ping retry ({_attempt+1}/3): {_pe}", flush=True)
                time.sleep(5)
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
                        text_no_ple_shards=(args.mode.startswith("jspace_") or args.mode.startswith("smooth_")),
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
            if args.skip_large_downloads and loc_p.suffix == ".safetensors":
                print(f"[colab_qwen4] Skipping large checkpoint download (--skip_large_downloads): {loc_p.name}", flush=True)
                continue
            _download_resilient(args.session, rem_p, loc_p, chunk_mb=400, max_workers=3)
            if loc_p.name == "meta_and_tokenizer.tar.gz":
                with tarfile.open(loc_p, "r:gz") as tf:
                    tf.extractall(loc_p.parent)
                print(f"[colab_qwen4] Extracted config + tokenizer into {loc_p.parent}", flush=True)


if __name__ == "__main__":
    main()
