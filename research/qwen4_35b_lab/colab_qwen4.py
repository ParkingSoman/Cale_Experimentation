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
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import List

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parents[1]
SUITE_PATH = REPO_ROOT / "research" / "kimi_k31_lab" / "out" / "master_probe_atlas_v1" / "master_probe_suite.json"
OUT_LOCAL = LAB_DIR / "out"
COLAB_BIN = Path.home() / ".local" / "bin" / "colab"


def _colab_cmd(args: List[str]) -> None:
    bin_str = str(COLAB_BIN) if COLAB_BIN.exists() else "colab"
    cmd = [bin_str] + args
    print(f"[colab_qwen4] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _pack_workspace(tar_path: Path) -> None:
    canvas_dir = LAB_DIR / "geometry_canvas"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(canvas_dir.rglob("*")):
            if "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            rel = Path("geometry_canvas") / p.relative_to(canvas_dir)
            tf.add(p, arcname=str(rel))
        tf.add(SUITE_PATH, arcname="master_probe_suite.json")


def _build_remote_bootstrap_script(
    stage_rel_script: str,
    stage_args: List[str],
    out_filename: str,
    model_dir: str = "/content/cache/qwen4_35b_a3b",
) -> str:
    args_repr = repr(stage_args)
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

out_dir = Path("/content/out")
out_dir.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["PYTHONPATH"] = "/content/workspace/geometry_canvas:/content/workspace/geometry_canvas/boundary:/content/workspace/geometry_canvas/sealed_exam"

cmd = [
    sys.executable,
    str(ws / {stage_rel_script!r}),
    "--cache_dir", str(model_dir),
    "--suite_path", str(ws / "master_probe_suite.json"),
    "--out_dir", str(out_dir),
] + {args_repr}
print("[remote] Running:", " ".join(cmd), flush=True)
proc = subprocess.Popen(
    cmd,
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Stage script failed with exit code {{rc}}")
out_f = out_dir / {out_filename!r}
assert out_f.exists(), f"Expected output missing: {{out_f}}"
print(f"[remote] DONE! Saved {{out_f}} ({{out_f.stat().st_size / 1024:.1f}} KiB)", flush=True)
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=str, default="qwen4_lab")
    ap.add_argument("--mode", type=str, default="stage12a")
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--ctx_seqs", type=int, default=64)
    ap.add_argument("--static_vocab_n", type=int, default=4096)
    ap.add_argument("--micro_batch", type=int, default=32)
    args = ap.parse_args()

    if args.mode == "stage12a":
        stage_script = "geometry_canvas/sealed_exam/eval_stage12a_zero_trivia_half_b.py"
        stage_args = [
            "--per_ring_b", str(args.per_ring_b),
            "--ctx_seqs", str(args.ctx_seqs),
            "--static_vocab_n", str(args.static_vocab_n),
            "--micro_batch", str(args.micro_batch),
        ]
        out_name = "stage12a_zero_trivia_half_b.json"
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tar_p = td_p / "qwen4_workspace.tar.gz"
        _pack_workspace(tar_p)
        print(f"[colab_qwen4] Packed workspace ({tar_p.stat().st_size / 1024:.1f} KiB)", flush=True)
        _colab_cmd(["upload", "-s", args.session, str(tar_p), "/content/qwen4_workspace.tar.gz"])

        run_py = td_p / "run_remote.py"
        run_py.write_text(_build_remote_bootstrap_script(stage_script, stage_args, out_name), encoding="utf-8")
        _colab_cmd(["exec", "-s", args.session, "-f", str(run_py), "--timeout", "0"])

    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    local_out = OUT_LOCAL / out_name
    _colab_cmd(["download", "-s", args.session, f"/content/out/{out_name}", str(local_out)])
    print(f"[colab_qwen4] Downloaded -> {local_out}", flush=True)


if __name__ == "__main__":
    main()
