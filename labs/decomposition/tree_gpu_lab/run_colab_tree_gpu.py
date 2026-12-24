#!/usr/bin/env python3
"""Colab GPU Orchestrator for KISS Quantized `oQ3e-mtp` Neuron-Tree Lab (`run_colab_tree_gpu.py`).

Packages ONLY the minimal files needed (`tree_gpu_lab/` + minimal helper modules + `structural_ple_emb128.npz`
+ `diagnostic8192/roots.npy`), uploads to the active Colab GPU session (`qwen4_tree`), caches
`mlx-community/Qwen4-35B-A3B-oQ3e-mtp` ONCE via `hf_transfer` (~22 GiB, ~25s on Colab fiber!),
runs mandatory CUDA `--self-test` verification, and runs the requested stage!
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import List

THIS_DIR = Path(__file__).resolve().parent
DECOMP_DIR = THIS_DIR.parent
LAB_DIR = DECOMP_DIR.parent
US_DIR = LAB_DIR / "unified_smooth_lab"
COLAB_BIN = Path.home() / ".local/bin/colab"


def _colab_bin() -> str:
    return str(COLAB_BIN) if COLAB_BIN.exists() else "colab"


def _pack_minimal_bundle(tar_path: Path) -> None:
    files_to_add = [
        # New clean lab
        (THIS_DIR / "qwen4_quant_cuda.py", "tree_gpu_lab/qwen4_quant_cuda.py"),
        (THIS_DIR / "build_full_dye_gpu.py", "tree_gpu_lab/build_full_dye_gpu.py"),
        (THIS_DIR / "tree_delete_fold_gpu.py", "tree_gpu_lab/tree_delete_fold_gpu.py"),
        (THIS_DIR / "eval_and_ladder_gpu.py", "tree_gpu_lab/eval_and_ladder_gpu.py"),
        # Minimal prompt/eval helpers (zero bloat!)
        (DECOMP_DIR / "nt_philo_trails.py", "nt_philo_trails.py"),
        (DECOMP_DIR / "nt_clean_dye.py", "nt_clean_dye.py"),
        (DECOMP_DIR / "nt_rcm_harness.py", "nt_rcm_harness.py"),
        (DECOMP_DIR / "nt_rcm_socratic_eval.py", "nt_rcm_socratic_eval.py"),
        (DECOMP_DIR / "nt_rcm_topia_harness.py", "nt_rcm_topia_harness.py"),
        (DECOMP_DIR / "nt_warp_eval.py", "nt_warp_eval.py"),
        (US_DIR / "bf16_fast_engine.py", "unified_smooth_lab/bf16_fast_engine.py"),
        (US_DIR / "triton_blackwell_kernels.py", "unified_smooth_lab/triton_blackwell_kernels.py"),
        (US_DIR / "qwen4_protocol_and_graders.py", "unified_smooth_lab/qwen4_protocol_and_graders.py"),
        (US_DIR / "ultragen_corpus_and_ood.py", "unified_smooth_lab/ultragen_corpus_and_ood.py"),
        # Tiny data files (~17 MB total)
        (DECOMP_DIR / "out/neuron_tree/nt_fast/clean_rcm/structural_ple_emb128.npz", "structural_ple_emb128.npz"),
        (DECOMP_DIR / "out/neuron_tree/diagnostic8192/roots.npy", "diagnostic8192_roots.npy"),
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for src, arc in files_to_add:
            if src.exists():
                tf.add(src, arcname=arc)
            else:
                print(f"[warn] Optional file missing, skipping: {src}", flush=True)


def run_remote(session: str, stage: str, batch_size: int = 32, skip_upload: bool = False, skip_self_test: bool = False) -> None:
    cb = _colab_bin()
    if not skip_upload:
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
            tar_p = Path(tf.name)
        try:
            _pack_minimal_bundle(tar_p)
            sz_mb = tar_p.stat().st_size / (1024 * 1024)
            print(f"[run_colab_tree_gpu] Uploading bundle ({sz_mb:.1f} MB) -> {session}:/content/tree_gpu_ws.tar.gz", flush=True)
            subprocess.run([cb, "upload", "-s", session, str(tar_p), "/content/tree_gpu_ws.tar.gz"], check=True)
        finally:
            tar_p.unlink(missing_ok=True)

    remote_script = f"""
import os, subprocess, sys, tarfile, time
from pathlib import Path

t0 = time.time()
# 0. Kill any orphaned subprocesses from an interrupted prior run and print clean GPU memory
subprocess.run("pkill -9 -f 'tree_gpu_lab/' 2>/dev/null || true", shell=True)
time.sleep(0.5)
gpu_info = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
    text=True,
).strip()
print(f"[remote] GPU status: {{gpu_info}}", flush=True)

ws = Path("/content/tree_gpu_ws")
ws.mkdir(parents=True, exist_ok=True)
if Path("/content/tree_gpu_ws.tar.gz").exists():
    with tarfile.open("/content/tree_gpu_ws.tar.gz", "r:gz") as tf:
        tf.extractall(ws)

# 1. Fast one-time deps check (`transformers==5.27.0`, `flash-linear-attention`, `safetensors`, `hf_transfer`, `tiktoken`)
dep_mark = Path("/content/.tree_gpu_deps_v1")
if not dep_mark.exists():
    print("[remote] Checking / installing deps...", flush=True)
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers==5.27.0", "safetensors", "einops",
        "huggingface_hub", "hf_transfer", "tiktoken", "blobfile", "flash-linear-attention",
    ], check=True)
    dep_mark.write_text("ok")

# 2. Fast one-time HF download of EXACT `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` (~22 GiB via hf_transfer!)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
model_dir = Path("/content/oQ3e-mtp")
if not (model_dir / "model.safetensors.index.json").exists():
    print("[remote] Downloading mlx-community/Qwen4-35B-A3B-oQ3e-mtp (7 shards, ~22 GiB) via hf_transfer...", flush=True)
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id="mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
        revision="95e250a45e26d247056b33964ccea908bc3ac1cf",
        local_dir=str(model_dir),
    )
    print(f"[remote] Downloaded oQ3e-mtp in {{time.time()-t0:.1f}}s!", flush=True)

def _run_stream(cmd, env):
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={{rc}}): {{' '.join(cmd)}}")

# 3. Verify GPU + run CUDA self-tests before launching!
env = dict(os.environ)
env["PYTHONPATH"] = f"{{ws}}:{{ws / 'tree_gpu_lab'}}:{{ws / 'unified_smooth_lab'}}"
if not {skip_self_test!r}:
    for st_script in ["qwen4_quant_cuda.py", "tree_delete_fold_gpu.py"]:
        print(f"[remote] Running --self-test on {{st_script}}...", flush=True)
        _run_stream([sys.executable, str(ws / "tree_gpu_lab" / st_script), "--self-test"], env)

if {stage!r} == "self_test":
    print("[remote] SELF-TESTS COMPLETE!", flush=True)
else:
    # 4. Run requested stage!
    cmd = [
        sys.executable, str(ws / "tree_gpu_lab/eval_and_ladder_gpu.py"),
        "--stage", {stage!r},
        "--model-dir", str(model_dir),
        "--out-dir", "/content/tree_gpu_out",
        "--sple128", str(ws / "structural_ple_emb128.npz"),
        "--diag-roots", str(ws / "diagnostic8192_roots.npy"),
        "--batch-size", str({int(batch_size)}),
    ]
    print("[remote] Running:", " ".join(cmd), flush=True)
    _run_stream(cmd, env)
    print(f"[remote] STAGE {stage!r} COMPLETE in {{time.time()-t0:.1f}}s!", flush=True)
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(remote_script)
        script_p = Path(tf.name)
    try:
        subprocess.run([cb, "exec", "-s", session, "-f", str(script_p), "--timeout", "1800"], check=True)
    finally:
        script_p.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="qwen4_tree")
    ap.add_argument("--stage", choices=["self_test", "stage1_backbone", "stage2_dye", "stage3_ladder", "all"], default="stage1_backbone")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--skip-upload", action="store_true")
    ap.add_argument("--skip-self-test", action="store_true")
    args = ap.parse_args()
    run_remote(args.session, args.stage, batch_size=args.batch_size, skip_upload=args.skip_upload, skip_self_test=args.skip_self_test)
