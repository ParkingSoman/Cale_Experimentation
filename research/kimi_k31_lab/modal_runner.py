#!/usr/bin/env python3
"""Reusable Modal GPU runner with an ironclad $30.00 hard monthly budget guard.

Safety & Cost Guarantees:
  1. Live server-side budget check BEFORE every run via `modal billing summary --json`
     plus a local ledger (`out/modal_budget_ledger.json`).
  2. Hard stop at $28.00 / $30.00 monthly free credits ($2.00 safety buffer) AND hard
     stop if `billed_cost > $0.00` — will NEVER silently charge your card unless you
     explicitly pass `--allow-paid-overage`.
  3. Automatic timeout clamping: every job's Modal timeout is dynamically clamped so
     even a worst-case hung container cannot cross the $30.00 cap.
  4. Zero idle burn: containers scale to $0.00/hr the second a run completes.
  5. Persistent Volume (`kimi-k31-cache` at `/cache`, $0.09/GiB-month):
     caches `meta/` + `spine/` (~108.5 GiB) once on a cheap CPU container (~$0.04),
     and can be cleared anytime when idle to return storage cost to $0.00/day.

Quick Commands (using repo venv):
  # 0. Check live Modal spend & remaining free credits ($0.00, no container)
  research/clean/curves/.venv/bin/modal run research/kimi_k31_lab/modal_runner.py --mode budget

  # 1. 5-second GPU smoke test (~$0.01)
  research/clean/curves/.venv/bin/modal run research/kimi_k31_lab/modal_runner.py --mode smoke --gpu L40S

  # 2. One-time cheap CPU download of base weights (~108.5 GiB -> persistent Volume, ~$0.04)
  research/clean/curves/.venv/bin/modal run research/kimi_k31_lab/modal_runner.py --mode cache-spine

  # 3. Run full 93-layer Sealed Holdout Exam on A100-80GB or L40S and save JSON locally
  research/clean/curves/.venv/bin/modal run research/kimi_k31_lab/modal_runner.py --mode sealed-exam --gpu A100-80GB

  # 4. Run any custom Python command inside `research/kimi_k31_lab/` on GPU
  research/clean/curves/.venv/bin/modal run research/kimi_k31_lab/modal_runner.py --mode run-script --gpu L40S --cmd "python3 geometry_canvas/sealed_exam/run_sealed_holdout_exam.py --smoke"
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

LAB_DIR = Path(__file__).resolve().parent
LEDGER_PATH = LAB_DIR / "out" / "modal_budget_ledger.json"
_REPO_PARENTS = Path(__file__).resolve().parents
MODAL_BIN = (
    _REPO_PARENTS[2] / "research" / "clean" / "curves" / ".venv" / "bin" / "modal"
    if len(_REPO_PARENTS) > 2
    else Path("modal")
)

VOLUME_NAME = "kimi-k31-cache"
CACHE_MOUNT = "/cache"
KIMI_ROOT = f"{CACHE_MOUNT}/kimi_k31_lab"

# Hard budget guard constants (locked to Modal's $30/mo Starter free credits)
HARD_MONTHLY_CAP_USD = 30.00
SAFETY_BUFFER_USD = 2.00          # Refuse new jobs above $28.00 metered so card is never touched
WARN_THRESHOLD_USD = 24.00        # Loud warning at 80% of $30.00 cap
RATE_SAFETY_MULT = 1.20           # 20% conservative overestimate on worst-case timeout clamping

# Live rates verified from `modal billing rates --json` (USD / hour)
GPU_HOURLY_USD: Dict[str, float] = {
    "NONE": 0.00,
    "T4": 0.54,
    "L4": 0.74,
    "A10G": 0.99,
    "L40S": 1.99,
    "A100": 2.19,
    "A100-40GB": 2.19,
    "A100-80GB": 2.69,
    "H100": 4.29,
    "H200": 4.99,
}
CPU_HOURLY_USD = 0.04730
MEM_GIB_HOURLY_USD = 0.00800

app = modal.App("kimi-k31-lab")

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

kimi_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "numpy",
        "requests",
        "safetensors",
        "transformers",
        "tiktoken",
        "blobfile",
        "huggingface_hub",
        "matplotlib",
    )
    .add_local_dir(
        str(LAB_DIR),
        remote_path="/workspace/kimi_k31_lab",
        ignore=[
            "out",
            "out/**",
            "**/__pycache__",
            "**/__pycache__/**",
            "*.pyc",
            "*.npz",
            "*.pt",
            "*.png",
            "*.tar.gz",
            ".git",
            ".git/**",
        ],
    )
)


# ---------------------------------------------------------------------------
# Hard Budget Guard Helpers (local side, zero GPU cost)
# ---------------------------------------------------------------------------

def _current_month_key() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m")


def _query_live_modal_billing() -> Dict[str, float]:
    """Query live Modal monthly spend via `modal billing summary --json`."""
    bin_path = str(MODAL_BIN) if MODAL_BIN.exists() else "modal"
    proc = subprocess.run(
        [bin_path, "billing", "summary", "--json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(proc.stdout)
    return {
        "metered_usd": float(data.get("metered_cost", 0.0)),
        "billed_usd": float(data.get("billed_cost", 0.0)),
        "credits_usd": abs(float((data.get("adjustments") or {}).get("credits", 0.0))),
        "volumes_usd": float((data.get("metered_cost_breakdown") or {}).get("volumes", 0.0)),
    }


def _load_ledger() -> Dict[str, Any]:
    if LEDGER_PATH.exists():
        try:
            return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"hard_monthly_cap_usd": HARD_MONTHLY_CAP_USD, "months": {}}


def _save_ledger(ledger: Dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    tmp.replace(LEDGER_PATH)


def _hourly_burn_usd(gpu: str, cpu: float, mem_mib: int) -> float:
    gpu_key = (gpu or "NONE").upper()
    if gpu_key not in GPU_HOURLY_USD:
        raise ValueError(
            f"Unknown GPU '{gpu}'. Allowed: {', '.join(k for k in GPU_HOURLY_USD if k != 'NONE')}"
        )
    return GPU_HOURLY_USD[gpu_key] + float(cpu) * CPU_HOURLY_USD + (float(mem_mib) / 1024.0) * MEM_GIB_HOURLY_USD


def enforce_hard_budget_cap(
    *,
    mode: str,
    gpu: str,
    cpu: float,
    mem_mib: int,
    requested_timeout_s: int,
    allow_paid_overage: bool = False,
) -> Tuple[int, Dict[str, float], float]:
    """Verify live spend against the hard $30 cap and return `(clamped_timeout_s, live_billing, hourly_rate)`."""
    live = _query_live_modal_billing()
    ledger = _load_ledger()
    mkey = _current_month_key()
    month_rec = ledger.setdefault("months", {}).setdefault(
        mkey, {"local_est_usd": 0.0, "runs": []}
    )

    spent_usd = max(live["metered_usd"], float(month_rec.get("local_est_usd", 0.0)))
    billed_usd = live["billed_usd"]
    effective_ceiling = HARD_MONTHLY_CAP_USD - SAFETY_BUFFER_USD  # $28.00 hard stop for $30 free credits
    remaining_safe = max(0.0, effective_ceiling - spent_usd)
    remaining_total = max(0.0, HARD_MONTHLY_CAP_USD - spent_usd)

    hourly = _hourly_burn_usd(gpu, cpu, mem_mib)
    conservative_per_sec = (hourly * RATE_SAFETY_MULT) / 3600.0
    max_safe_secs = int(remaining_safe / max(conservative_per_sec, 1e-9))

    print(
        f"[BUDGET GUARD] Month {mkey}: live=${live['metered_usd']:.4f} "
        f"(billed to card=${billed_usd:.2f}) | cap=${HARD_MONTHLY_CAP_USD:.2f} "
        f"(hard stop=${effective_ceiling:.2f}) | remaining=${remaining_total:.2f}",
        flush=True,
    )

    if not allow_paid_overage:
        if billed_usd > 0.0:
            raise RuntimeError(
                f"BUDGET HARD STOP: Modal reports ${billed_usd:.2f} billed to card! "
                f"Refusing to run '{mode}' so we never silently drain your card. "
                f"Ask the user before passing --allow-paid-overage."
            )
        if spent_usd >= effective_ceiling or max_safe_secs < 60:
            raise RuntimeError(
                f"BUDGET HARD STOP: Monthly spend (${spent_usd:.2f}) has reached the "
                f"${effective_ceiling:.2f} safety ceiling of your ${HARD_MONTHLY_CAP_USD:.2f} free cap! "
                f"Refusing to run '{mode}'. Tell the user before paying for more credits."
            )

    if spent_usd >= WARN_THRESHOLD_USD:
        print(
            f"[BUDGET WARNING] You have used ${spent_usd:.2f} / ${HARD_MONTHLY_CAP_USD:.2f} "
            f"({100.0 * spent_usd / HARD_MONTHLY_CAP_USD:.1f}% of free monthly credits)!",
            flush=True,
        )

    clamped_timeout = int(requested_timeout_s)
    if not allow_paid_overage and clamped_timeout > max_safe_secs:
        clamped_timeout = max_safe_secs
        print(
            f"[BUDGET GUARD] Clamped timeout {requested_timeout_s}s -> {clamped_timeout}s "
            f"so worst-case cost cannot exceed ${effective_ceiling:.2f} cap.",
            flush=True,
        )

    worst_case_usd = (clamped_timeout / 3600.0) * hourly * RATE_SAFETY_MULT
    print(
        f"[BUDGET GUARD] Approved '{mode}' | GPU={gpu} | rate=${hourly:.2f}/hr "
        f"| timeout={clamped_timeout}s | worst-case=${worst_case_usd:.2f}",
        flush=True,
    )
    return clamped_timeout, live, hourly


def record_budget_receipt(
    *,
    mode: str,
    gpu: str,
    hourly_usd: float,
    wall_s: float,
    pre_billing: Dict[str, float],
) -> None:
    """Record run to local ledger and print live post-run receipt."""
    est_run_usd = (wall_s / 3600.0) * hourly_usd
    try:
        post = _query_live_modal_billing()
    except Exception:
        post = {
            "metered_usd": pre_billing["metered_usd"] + est_run_usd,
            "billed_usd": pre_billing["billed_usd"],
        }

    ledger = _load_ledger()
    mkey = _current_month_key()
    month_rec = ledger.setdefault("months", {}).setdefault(
        mkey, {"local_est_usd": 0.0, "runs": []}
    )
    month_rec["local_est_usd"] = round(
        max(post["metered_usd"], float(month_rec.get("local_est_usd", 0.0)) + est_run_usd),
        6,
    )
    month_rec["runs"].append(
        {
            "ts_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "gpu": gpu,
            "wall_s": round(wall_s, 2),
            "est_run_usd": round(est_run_usd, 5),
            "live_metered_usd": round(post["metered_usd"], 5),
            "live_billed_usd": round(post["billed_usd"], 5),
        }
    )
    _save_ledger(ledger)

    rem = max(0.0, HARD_MONTHLY_CAP_USD - max(post["metered_usd"], month_rec["local_est_usd"]))
    print(
        f"[BUDGET RECEIPT] Run '{mode}' ({gpu}, {wall_s:.1f}s): ~${est_run_usd:.4f} | "
        f"Month live=${post['metered_usd']:.4f} / ${HARD_MONTHLY_CAP_USD:.2f} free cap "
        f"(${post['billed_usd']:.2f} billed to card) | Remaining=${rem:.2f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Remote Modal Functions
# ---------------------------------------------------------------------------

@app.function(
    image=kimi_image,
    gpu="L40S",
    cpu=4,
    memory=16384,
    timeout=180,
    volumes={CACHE_MOUNT: vol},
)
def gpu_smoke_check() -> Dict[str, Any]:
    """Fast 5-second GPU + volume + sealed_exam --smoke verification."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    t0 = time.monotonic()
    dev_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024**3), 2)
    bf16_ok = bool(torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported())

    # Verify exact 0.0 deterministic matmul
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16 if bf16_ok else torch.float32, generator=g)
    b = torch.randn(512, 512, device="cuda", dtype=a.dtype, generator=g)
    c1 = a @ b
    c2 = a @ b
    det_diff = float((c1 - c2).abs().max().item())

    # Check persistent cache volume status
    kimi_root = Path(KIMI_ROOT)
    spine_dir = kimi_root / "spine"
    n_spine_files = len(list(spine_dir.glob("*.safetensors"))) if spine_dir.exists() else 0

    # Run sealed_exam --smoke inside container
    proc = subprocess.run(
        [sys.executable, "/workspace/kimi_k31_lab/geometry_canvas/sealed_exam/run_sealed_holdout_exam.py", "--smoke"],
        cwd="/workspace/kimi_k31_lab",
        capture_output=True,
        text=True,
        check=True,
    )

    return {
        "status": "ok",
        "gpu": dev_name,
        "vram_gb": vram_gb,
        "bf16_native": bf16_ok,
        "tf32_disabled": not torch.backends.cuda.matmul.allow_tf32,
        "det_max_diff": det_diff,
        "volume_mounted": Path(CACHE_MOUNT).exists(),
        "cached_spine_files": n_spine_files,
        "sealed_exam_smoke_tail": proc.stdout.strip().splitlines()[-3:],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


@app.function(
    image=kimi_image,
    cpu=8,
    memory=16384,
    timeout=2400,
    volumes={CACHE_MOUNT: vol},
)
def cache_kimi_spine_cpu(workers: int = 6, batch_size: int = 12) -> Dict[str, Any]:
    """Download Kimi K3.1 Pro headers + always-on spine (~108.5 GiB) on a cheap CPU container.

    Resumable: commits the Modal Volume after every batch of layers so zero work is lost.
    """
    sys.path.insert(0, "/workspace/kimi_k31_lab")
    from hf_range_fetcher import download_always_on_spine, download_metadata_and_headers

    t0 = time.monotonic()
    root = Path(KIMI_ROOT)
    root.mkdir(parents=True, exist_ok=True)

    print("[cache-spine] Step 1/2: downloading metadata & safetensors headers...", flush=True)
    download_metadata_and_headers(str(root), max_workers=max(4, workers))
    vol.commit()

    print("[cache-spine] Step 2/2: downloading embed/head + 93 spine layers in committed batches...", flush=True)
    for start in range(0, 93, batch_size):
        end = min(93, start + batch_size)
        layer_batch = list(range(start, end))
        res = download_always_on_spine(
            str(root),
            layers=layer_batch,
            include_embed_head=(start == 0),
            max_shard_workers=workers,
            max_range_workers=2,
        )
        vol.commit()
        elapsed = time.monotonic() - t0
        print(
            f"[cache-spine] Committed layers {start}..{end - 1} | elapsed={elapsed/60:.1f}m | summary={res}",
            flush=True,
        )

    spine_files = sorted((root / "spine").glob("*.safetensors"))
    total_gib = sum(p.stat().st_size for p in spine_files) / (1024**3)
    return {
        "status": "ok",
        "spine_files": len(spine_files),
        "total_gib": round(total_gib, 2),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }


@app.function(
    image=kimi_image,
    cpu=8,
    memory=16384,
    timeout=1800,
    volumes={CACHE_MOUNT: vol},
)
def cache_knee_experts_cpu(masks_bytes: bytes, workers: int = 10, batch_size: int = 12) -> Dict[str, Any]:
    """Download all `knee_routed` experts (92 clean single packed files, ~107 GiB) on a cheap CPU container (~$0.07).

    Also cleans up legacy tiny-file `tier1_exp_cache/` so Volume stays fast & spotless!
    Commits every 12 layers (100% resumable).
    """
    import concurrent.futures
    import io
    import shutil
    import numpy as np
    from safetensors.torch import save_file

    sys.path.insert(0, "/workspace/kimi_k31_lab")
    from hf_range_fetcher import fetch_tensors_by_range, load_cached_header, shard_name_for_layer

    t0 = time.monotonic()
    root = Path(KIMI_ROOT)
    # Clean legacy tiny-file folder if present
    legacy = root / "tier1_exp_cache"
    if legacy.exists():
        print("[cache-knee-cpu] Cleaning legacy tiny-file tier1_exp_cache...", flush=True)
        shutil.rmtree(legacy, ignore_errors=True)
        vol.commit()

    out_dir = root / "tier1_packed_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = np.load(io.BytesIO(masks_bytes))
    knee_routed = masks["knee_routed"]  # [92, 896] bool

    def _fetch_one_layer(l_idx: int) -> Tuple[int, int, float, bool]:
        pf = out_dir / f"layer_{l_idx:03d}_packed.safetensors"
        eids = [int(e) for e in np.flatnonzero(knee_routed[l_idx - 1])]
        if pf.exists() and pf.stat().st_size > len(eids) * 15 * 1024 * 1024:
            return l_idx, len(eids), pf.stat().st_size / (1024**3), True
        sh = shard_name_for_layer(l_idx)
        base_off, hdr = load_cached_header(root, sh)
        epre = f"language_model.model.layers.{l_idx}.block_sparse_moe.experts"
        t_names: List[str] = []
        for eid in eids:
            for proj in ("w1", "w2", "w3"):
                t_names.append(f"{epre}.{eid}.{proj}.weight_packed")
                t_names.append(f"{epre}.{eid}.{proj}.weight_scale")
        tensors = fetch_tensors_by_range(sh, hdr, base_off, t_names, max_workers=4, max_gap_bytes=2 * 1024 * 1024)
        tmp = pf.with_suffix(".tmp.safetensors")
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp))
        os.replace(tmp, pf)
        return l_idx, len(eids), pf.stat().st_size / (1024**3), False

    tot_gib = 0.0
    n_done = 0
    for start in range(1, 93, batch_size):
        end = min(93, start + batch_size)
        batch = list(range(start, end))
        tb = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(batch))) as ex:
            results = list(ex.map(_fetch_one_layer, batch))
        vol.commit()
        b_gib = sum(r[2] for r in results)
        b_skip = sum(1 for r in results if r[3])
        tot_gib += b_gib
        n_done += len(results)
        print(
            f"[cache-knee-cpu] Committed L{start:02d}..L{end-1:02d} ({len(results)} files, skip={b_skip}, "
            f"{b_gib:.1f} GiB in {time.monotonic()-tb:.1f}s) | elapsed={(time.monotonic()-t0)/60:.1f}m",
            flush=True,
        )

    return {
        "status": "ok",
        "layers_cached": n_done,
        "total_gib": round(tot_gib, 2),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }


@app.function(
    image=kimi_image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=2700,
    volumes={CACHE_MOUNT: vol},
)
def run_sealed_holdout_exam_remote(
    input_blobs: Dict[str, bytes],
    max_layers: int = 93,
) -> Dict[str, Any]:
    """Run full 93-layer Sealed Holdout Exam on GPU, committing checkpoints to Volume."""
    t0 = time.monotonic()
    root = Path(KIMI_ROOT)
    spine_dir = root / "spine"
    if not (spine_dir / "embed_head.safetensors").exists() or len(list(spine_dir.glob("layer_*.safetensors"))) < min(93, max_layers):
        raise RuntimeError(
            f"Cached spine missing in {spine_dir}! Run `--mode cache-spine` first on a cheap CPU container."
        )

    in_dir = root / "inputs_phase4"
    out_dir = root / "out_phase3_4"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname, raw in input_blobs.items():
        (in_dir / fname).write_bytes(raw)
    vol.commit()

    cmd = [
        sys.executable,
        "/workspace/kimi_k31_lab/geometry_canvas/sealed_exam/run_sealed_holdout_exam.py",
        "--kimi_root", str(root),
        "--masks_npz", str(in_dir / "physical_core_masks.npz"),
        "--dc_npz", str(in_dir / "half_a_dc_means.npz"),
        "--phase3_manifest", str(in_dir / "locked_physical_core_manifest.json"),
        "--suite_json", str(in_dir / "master_probe_suite.json"),
        "--baseline_scorecard", str(in_dir / "untouched_baseline_scorecard.json"),
        "--out_dir", str(out_dir),
        "--max_layers", str(max_layers),
    ]
    print(f"[modal-sealed-exam] Launching: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, cwd="/workspace/kimi_k31_lab", check=True)
    finally:
        vol.commit()

    res_path = out_dir / "sealed_holdout_exam_results.json"
    results = json.loads(res_path.read_text(encoding="utf-8"))
    return {
        "status": "ok",
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "results": results,
    }


@app.function(
    image=kimi_image,
    gpu="L40S",
    cpu=8,
    memory=32768,
    timeout=900,
    volumes={CACHE_MOUNT: vol},
)
def run_fast_tiered_eval_remote(
    input_blobs: Dict[str, bytes],
    tier: str = "tier1",
    max_layers: int = 93,
    variants: str = "",
    include_untouched: bool = False,
) -> Dict[str, Any]:
    """Run fast 2-5 minute Router-First Tier 0/1/2 parity check on Modal GPU."""
    t0 = time.monotonic()
    root = Path(KIMI_ROOT)
    spine_dir = root / "spine"
    if not (spine_dir / "embed_head.safetensors").exists() or len(list(spine_dir.glob("layer_*.safetensors"))) < min(93, max_layers):
        raise RuntimeError(
            f"Cached spine missing in {spine_dir}! Run `--mode cache-spine` first on a cheap CPU container (~$0.04)."
        )

    in_dir = root / "inputs_fast_tier"
    out_dir = root / "out_fast_tier"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname, raw in input_blobs.items():
        (in_dir / fname).write_bytes(raw)
    vol.commit()

    cmd = [
        sys.executable,
        "/workspace/kimi_k31_lab/geometry_canvas/sealed_exam/run_fast_tiered_eval.py",
        "--tier", tier,
        "--kimi_root", str(root),
        "--masks_npz", str(in_dir / "physical_core_masks.npz"),
        "--dc_npz", str(in_dir / "half_a_dc_means.npz"),
        "--suite_json", str(in_dir / "master_probe_suite.json"),
        "--baseline_scorecard", str(in_dir / "untouched_baseline_scorecard.json"),
        "--out_dir", str(out_dir),
        "--max_layers", str(max_layers),
    ]
    if variants.strip():
        cmd.extend(["--variants", variants.strip()])
    if include_untouched:
        cmd.append("--include_untouched")
    if tier != "diag_spine" and variants.strip() != "Spine_Only_57B":
        cmd.extend(["--exp_cache_dir", str(root / "tier1_packed_v2")])

    print(f"[modal-fast-tier] Launching: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, cwd="/workspace/kimi_k31_lab", check=True)
    finally:
        vol.commit()

    res_path = out_dir / f"fast_{tier}_results.json"
    results = json.loads(res_path.read_text(encoding="utf-8"))
    return {
        "status": "ok",
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "results": results,
    }


@app.function(
    image=kimi_image,
    gpu="A100-80GB",
    cpu=8,
    memory=65536,
    timeout=2700,
    volumes={CACHE_MOUNT: vol},
)
def run_custom_gpu_cmd(cmd: str) -> Dict[str, Any]:
    """Run any shell/Python command inside `/workspace/kimi_k31_lab` with `/cache` mounted."""
    t0 = time.monotonic()
    print(f"[modal-run-script] Executing: {cmd}", flush=True)
    try:
        proc = subprocess.run(cmd, shell=True, cwd="/workspace/kimi_k31_lab", check=True)
        rc = proc.returncode
    finally:
        vol.commit()
    return {
        "status": "ok",
        "returncode": rc,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    gpu: str = "L40S",
    tier: str = "tier1",
    variants: str = "",
    include_untouched: bool = False,
    max_layers: int = 93,
    workers: int = 12,
    cmd: str = "",
    timeout: int = 0,
    allow_paid_overage: bool = False,
) -> None:
    """Local CLI entrypoint with hard $30/mo budget enforcement before every remote call."""
    if mode == "budget":
        live = _query_live_modal_billing()
        ledger = _load_ledger()
        mkey = _current_month_key()
        rem = max(0.0, HARD_MONTHLY_CAP_USD - live["metered_usd"])
        print(
            json.dumps(
                {
                    "month": mkey,
                    "hard_monthly_cap_usd": HARD_MONTHLY_CAP_USD,
                    "hard_stop_ceiling_usd": HARD_MONTHLY_CAP_USD - SAFETY_BUFFER_USD,
                    "live_metered_usd": live["metered_usd"],
                    "live_billed_to_card_usd": live["billed_usd"],
                    "live_volumes_usd": live["volumes_usd"],
                    "remaining_free_credits_usd": round(rem, 4),
                    "local_runs_logged": len((ledger.get("months") or {}).get(mkey, {}).get("runs", [])),
                },
                indent=2,
            )
        )
        return

    if mode == "smoke":
        req_to = timeout if timeout > 0 else 180
        clamped_to, pre, hourly = enforce_hard_budget_cap(
            mode=mode, gpu=gpu, cpu=4, mem_mib=16384,
            requested_timeout_s=req_to, allow_paid_overage=allow_paid_overage,
        )
        t0 = time.monotonic()
        try:
            res = gpu_smoke_check.with_options(gpu=gpu, timeout=clamped_to).remote()
            print(json.dumps(res, indent=2))
        finally:
            record_budget_receipt(mode=mode, gpu=gpu, hourly_usd=hourly, wall_s=time.monotonic() - t0, pre_billing=pre)
        return

    if mode == "cache-spine":
        req_to = timeout if timeout > 0 else 2400
        clamped_to, pre, hourly = enforce_hard_budget_cap(
            mode=mode, gpu="NONE", cpu=8, mem_mib=16384,
            requested_timeout_s=req_to, allow_paid_overage=allow_paid_overage,
        )
        t0 = time.monotonic()
        try:
            res = cache_kimi_spine_cpu.with_options(timeout=clamped_to).remote(workers=workers)
            print(json.dumps(res, indent=2))
        finally:
            record_budget_receipt(mode=mode, gpu="NONE", hourly_usd=hourly, wall_s=time.monotonic() - t0, pre_billing=pre)
        return

    if mode == "sealed-exam":
        req_to = timeout if timeout > 0 else 2700
        clamped_to, pre, hourly = enforce_hard_budget_cap(
            mode=mode, gpu=gpu, cpu=8, mem_mib=65536,
            requested_timeout_s=req_to, allow_paid_overage=allow_paid_overage,
        )
        gc_out = LAB_DIR / "out" / "geometry_canvas"
        atlas_out = LAB_DIR / "out" / "master_probe_atlas_v1"
        required = {
            "physical_core_masks.npz": gc_out / "physical_core_masks.npz",
            "half_a_dc_means.npz": gc_out / "half_a_dc_means.npz",
            "locked_physical_core_manifest.json": gc_out / "locked_physical_core_manifest.json",
            "master_probe_suite.json": atlas_out / "master_probe_suite.json",
            "untouched_baseline_scorecard.json": atlas_out / "untouched_baseline_scorecard.json",
        }
        blobs: Dict[str, bytes] = {}
        total_mb = 0.0
        for name, path in required.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing required local input: {path}")
            raw = path.read_bytes()
            blobs[name] = raw
            total_mb += len(raw) / (1024**2)
        print(f"[modal-local] Uploading {len(blobs)} inputs ({total_mb:.2f} MiB) -> Modal {gpu}...", flush=True)

        t0 = time.monotonic()
        try:
            out = run_sealed_holdout_exam_remote.with_options(gpu=gpu, timeout=clamped_to).remote(
                blobs, max_layers=max_layers
            )
            local_dest = gc_out / "sealed_holdout_exam_results.json"
            local_dest.write_text(json.dumps(out["results"], indent=2), encoding="utf-8")
            print(
                f"[modal-local] COMPLETE in {out['elapsed_min']} min! Saved -> {local_dest}",
                flush=True,
            )
        finally:
            record_budget_receipt(mode=mode, gpu=gpu, hourly_usd=hourly, wall_s=time.monotonic() - t0, pre_billing=pre)
        return

    if mode == "cache-knee-cpu":
        req_to = timeout if timeout > 0 else 1800
        clamped_to, pre, hourly = enforce_hard_budget_cap(
            mode=mode, gpu="NONE", cpu=8, mem_mib=16384,
            requested_timeout_s=req_to, allow_paid_overage=allow_paid_overage,
        )
        masks_path = LAB_DIR / "out" / "geometry_canvas" / "physical_core_masks.npz"
        masks_bytes = masks_path.read_bytes()
        t0 = time.monotonic()
        try:
            res = cache_knee_experts_cpu.with_options(timeout=clamped_to).remote(masks_bytes, workers=workers)
            print(json.dumps(res, indent=2))
        finally:
            record_budget_receipt(mode=mode, gpu="NONE", hourly_usd=hourly, wall_s=time.monotonic() - t0, pre_billing=pre)
        return

    if mode == "fast-tier":
        req_to = timeout if timeout > 0 else 900
        clamped_to, pre, hourly = enforce_hard_budget_cap(
            mode=f"fast-{tier}", gpu=gpu, cpu=8, mem_mib=32768,
            requested_timeout_s=req_to, allow_paid_overage=allow_paid_overage,
        )
        gc_out = LAB_DIR / "out" / "geometry_canvas"
        atlas_out = LAB_DIR / "out" / "master_probe_atlas_v1"
        required = {
            "physical_core_masks.npz": gc_out / "physical_core_masks.npz",
            "half_a_dc_means.npz": gc_out / "half_a_dc_means.npz",
            "master_probe_suite.json": atlas_out / "master_probe_suite.json",
            "untouched_baseline_scorecard.json": atlas_out / "untouched_baseline_scorecard.json",
        }
        blobs: Dict[str, bytes] = {}
        total_mb = 0.0
        for name, path in required.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing required local input: {path}")
            raw = path.read_bytes()
            blobs[name] = raw
            total_mb += len(raw) / (1024**2)
        print(f"[modal-local] Uploading {len(blobs)} inputs ({total_mb:.2f} MiB) -> Modal {gpu} ({tier})...", flush=True)

        t0 = time.monotonic()
        try:
            out = run_fast_tiered_eval_remote.with_options(gpu=gpu, timeout=clamped_to).remote(
                blobs,
                tier=tier,
                max_layers=max_layers,
                variants=variants,
                include_untouched=include_untouched,
            )
            local_dest = gc_out / f"fast_{tier}_results.json"
            local_dest.write_text(json.dumps(out["results"], indent=2), encoding="utf-8")
            print(
                f"[modal-local] COMPLETE in {out['elapsed_min']} min! Saved -> {local_dest}",
                flush=True,
            )
        finally:
            record_budget_receipt(mode=f"fast-{tier}", gpu=gpu, hourly_usd=hourly, wall_s=time.monotonic() - t0, pre_billing=pre)
        return

    if mode == "run-script":
        if not cmd.strip():
            raise ValueError("--cmd is required for --mode run-script")
        req_to = timeout if timeout > 0 else 2700
        clamped_to, pre, hourly = enforce_hard_budget_cap(
            mode=mode, gpu=gpu, cpu=8, mem_mib=65536,
            requested_timeout_s=req_to, allow_paid_overage=allow_paid_overage,
        )
        t0 = time.monotonic()
        try:
            res = run_custom_gpu_cmd.with_options(gpu=gpu, timeout=clamped_to).remote(cmd)
            print(json.dumps(res, indent=2))
        finally:
            record_budget_receipt(mode=mode, gpu=gpu, hourly_usd=hourly, wall_s=time.monotonic() - t0, pre_billing=pre)
        return

    raise ValueError(f"Unknown --mode '{mode}'. Choose from: budget, smoke, cache-spine, sealed-exam, run-script.")
