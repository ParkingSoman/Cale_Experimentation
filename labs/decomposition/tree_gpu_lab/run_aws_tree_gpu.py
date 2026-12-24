#!/usr/bin/env python3
"""Minimal AWS GPU Orchestrator for `< 3B` Reasoning Core Sprint (`run_aws_tree_gpu.py`).

Uses your existing `us-east-2` project assets (`--profile shonu`, S3 bucket
`cale-stage11-us-east-2-165161123740`, instance profile `cale-stage11-ec2-profile`,
SSM Session Manager — zero SSH keys/ports, IMDSv2 required, encrypted EBS, `shutdown -h +150`
dead-man's switch + immediate automatic termination after downloading results!).

Usage:
  python3 run_aws_tree_gpu.py --stage all --instance-type g7e.2xlarge
  python3 run_aws_tree_gpu.py --preflight-only
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

THIS_DIR = Path(__file__).resolve().parent
DECOMP_DIR = THIS_DIR.parent
LAB_DIR = DECOMP_DIR.parent
US_DIR = LAB_DIR / "unified_smooth_lab"
LOCAL_OUT_DIR = DECOMP_DIR / "out" / "neuron_tree" / "nt_fast" / "aws_rcm"

AWS_BIN = Path.home() / ".local/bin/aws"
DEFAULT_PROFILE = "shonu"
DEFAULT_REGION = "us-east-2"
DEFAULT_BUCKET = "cale-stage11-us-east-2-165161123740"
DEFAULT_PROFILE_NAME = "cale-stage11-ec2-profile"
S3_PREFIX = "tree_rcm"


def _aws_cmd(args: List[str], *, profile: str, region: str) -> List[str]:
    bin_p = str(AWS_BIN) if AWS_BIN.exists() else "aws"
    return [bin_p, "--profile", profile, "--region", region, *args]


def _aws_json(args: List[str], *, profile: str, region: str) -> Any:
    out = subprocess.check_output(_aws_cmd(args + ["--output", "json"], profile=profile, region=region), text=True)
    return json.loads(out) if out.strip() else {}


def _pack_minimal_bundle(tar_path: Path) -> None:
    files_to_add = [
        (THIS_DIR / "qwen4_quant_cuda.py", "tree_gpu_lab/qwen4_quant_cuda.py"),
        (THIS_DIR / "build_full_dye_gpu.py", "tree_gpu_lab/build_full_dye_gpu.py"),
        (THIS_DIR / "tree_delete_fold_gpu.py", "tree_gpu_lab/tree_delete_fold_gpu.py"),
        (THIS_DIR / "eval_and_ladder_gpu.py", "tree_gpu_lab/eval_and_ladder_gpu.py"),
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
        (DECOMP_DIR / "out/neuron_tree/nt_fast/clean_rcm/structural_ple_emb128.npz", "structural_ple_emb128.npz"),
        (DECOMP_DIR / "out/neuron_tree/diagnostic8192/roots.npy", "diagnostic8192_roots.npy"),
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for src, arcname in files_to_add:
            if not src.exists():
                raise FileNotFoundError(f"Missing bundle file: {src}")
            tf.add(src, arcname=arcname)


DEFAULT_AMI_ID = "ami-08d0921ce72239f35"  # Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.11 (Ubuntu 24.04) 20261212


def preflight(profile: str, region: str, bucket: str) -> Dict[str, Any]:
    ident = _aws_json(["sts", "get-caller-identity"], profile=profile, region=region)
    ami_id = DEFAULT_AMI_ID
    # Verify EC2 API works (catches AuthFailure cleanly before launching!)
    vpcs = _aws_json(["ec2", "describe-vpcs", "--filters", "Name=isDefault,Values=true"], profile=profile, region=region)
    vpc_id = vpcs["Vpcs"][0]["VpcId"] if vpcs.get("Vpcs") else None
    subnets = _aws_json(["ec2", "describe-subnets", "--filters", f"Name=vpc-id,Values={vpc_id}"], profile=profile, region=region) if vpc_id else {"Subnets": []}
    print(f"[preflight] Account={ident['Account']} Region={region} AMI={ami_id} DefaultVPC={vpc_id} Subnets={len(subnets.get('Subnets', []))}", flush=True)
    return dict(account=ident["Account"], ami_id=ami_id, vpc_id=vpc_id, subnets=subnets.get("Subnets", []))


def _user_data_script(bucket: str, prefix: str, stage: str, batch_size: int, max_minutes: int) -> str:
    return f"""#!/bin/bash
set -euo pipefail
exec > >(tee /var/log/tree_rcm_run.log) 2>&1

# Hard dead-man's switch: auto-poweroff -> EC2 auto-terminates after {max_minutes} min!
shutdown -h +{max_minutes} "Cale <3B RCM safety timer"

export HOME=/root
export PATH="/opt/pytorch/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

sync_log() {{
  aws s3 cp /var/log/tree_rcm_run.log "s3://{bucket}/{prefix}/out/tree_rcm_run.log" --only-show-errors || true
}}
on_exit() {{
  rc=$?
  echo "EXIT_CODE=$rc" > /tmp/exit_status.txt
  aws s3 cp /tmp/exit_status.txt "s3://{bucket}/{prefix}/out/EXIT_STATUS.txt" --only-show-errors || true
  aws s3 sync "$WORK/out" "s3://{bucket}/{prefix}/out" --only-show-errors || true
  sync_log
  shutdown -h now "Cale <3B RCM sprint exit ($rc)"
}}
trap on_exit EXIT
(while true; do sleep 20; sync_log; done) &
LOG_PID=$!

# 1. Reuse DLAMI's pre-mounted local NVMe (/opt/dlami/nvme) or mount cleanly / fallback to /tmp
if [ -d /opt/dlami/nvme ] && mountpoint -q /opt/dlami/nvme; then
  WORK=/opt/dlami/nvme/cale_work
else
  WORK=/tmp/cale_work
fi
mkdir -p "$WORK/ws" "$WORK/out" "$WORK/oQ3e-mtp"
df -h "$WORK"

# 2. Fetch minimal code bundle from S3
aws s3 cp "s3://{bucket}/{prefix}/tree_gpu_ws.tar.gz" "$WORK/tree_gpu_ws.tar.gz"
tar -xzf "$WORK/tree_gpu_ws.tar.gz" -C "$WORK/ws"

# 3. Pick Python with CUDA PyTorch + install minimal deps (zero PyTorch reinstall!)
PYBIN=$(command -v python3 || true)
for cand in /opt/pytorch/bin/python3 /opt/conda/envs/pytorch/bin/python3 /usr/bin/python3; do
  if [ -x "$cand" ] && "$cand" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    PYBIN="$cand"
    break
  fi
done
echo "[aws] Using Python: $PYBIN"
"$PYBIN" -c "import torch; print('PyTorch:', torch.__version__, 'GPU:', torch.cuda.get_device_name(0), 'VRAM_GB:', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1))"
"$PYBIN" -m pip install -q "transformers==5.27.0" safetensors einops huggingface_hub hf_transfer tiktoken blobfile

# 4. Download exact oQ3e-mtp (~22 GiB, ~20s on AWS fiber)
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
"$PYBIN" -c '
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
    revision="95e250a45e26d247056b33964ccea908bc3ac1cf",
    local_dir="'"$WORK"'/oQ3e-mtp",
)
'

export PYTHONPATH="$WORK/ws:$WORK/ws/tree_gpu_lab:$WORK/ws/unified_smooth_lab"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Reuse existing full_dye_v2.json & core_xray.json from S3 if present (never pay twice!)
aws s3 cp "s3://{bucket}/{prefix}/out/full_dye_v2.json" "$WORK/out/full_dye_v2.json" --only-show-errors || true
aws s3 cp "s3://{bucket}/{prefix}/out/core_xray.json" "$WORK/out/core_xray.json" --only-show-errors || true

# 5. Fast startup (CUDA self-tests already verified on L40S; skip redundant 90s re-test)
# 6. Run ONE single Python process for all stages (1 model load, 1 PLE prewarm, 1 Triton JIT, live S3 sync after each stage!)
"$PYBIN" -u "$WORK/ws/tree_gpu_lab/eval_and_ladder_gpu.py" \\
  --stage "{stage}" --model-dir "$WORK/oQ3e-mtp" --out-dir "$WORK/out" \\
  --sple128 "$WORK/ws/structural_ple_emb128.npz" --diag-roots "$WORK/ws/diagnostic8192_roots.npy" \\
  --batch-size {batch_size} --s3-sync-dst "s3://{bucket}/{prefix}/out"

echo "DONE_OK" > "$WORK/out/STATUS.txt"
aws s3 sync "$WORK/out" "s3://{bucket}/{prefix}/out" --only-show-errors || true
sync_log
shutdown -h now "Cale <3B RCM sprint complete"
"""


def launch_and_wait(
    *,
    profile: str,
    region: str,
    bucket: str,
    instance_type: str,
    fallback_type: str,
    stage: str,
    batch_size: int,
    max_minutes: int,
    spot: bool,
) -> None:
    pf = preflight(profile, region, bucket)

    # 1. Pack and upload minimal bundle to S3
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tar_p = Path(tf.name)
    try:
        _pack_minimal_bundle(tar_p)
        sz_mb = tar_p.stat().st_size / (1024 * 1024)
        print(f"[aws] Uploading bundle ({sz_mb:.1f} MB) -> s3://{bucket}/{S3_PREFIX}/tree_gpu_ws.tar.gz", flush=True)
        subprocess.run(
            _aws_cmd(["s3", "cp", str(tar_p), f"s3://{bucket}/{S3_PREFIX}/tree_gpu_ws.tar.gz"], profile=profile, region=region),
            check=True,
        )
    finally:
        tar_p.unlink(missing_ok=True)

    # Clear old STATUS / EXIT markers
    for m in ("STATUS.txt", "EXIT_STATUS.txt", "tree_rcm_run.log"):
        subprocess.run(
            _aws_cmd(["s3", "rm", f"s3://{bucket}/{S3_PREFIX}/out/{m}"], profile=profile, region=region),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    ud_b64 = base64.b64encode(_user_data_script(bucket, S3_PREFIX, stage, batch_size, max_minutes).encode()).decode()

    iid: Optional[str] = None
    chosen_type = instance_type
    azs = [s["AvailabilityZone"] for s in pf.get("subnets", []) if s.get("AvailabilityZone")] or [None]
    candidates = [(instance_type, az) for az in azs] + ([(fallback_type, None)] if fallback_type else [])
    for cand_type, az in candidates:
        if not cand_type:
            continue
        run_args = [
            "ec2", "run-instances",
            "--image-id", pf["ami_id"],
            "--instance-type", cand_type,
            "--iam-instance-profile", f"Name={DEFAULT_PROFILE_NAME}",
            "--instance-initiated-shutdown-behavior", "terminate",
            "--metadata-options", "HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=1",
            "--block-device-mappings", json.dumps([{
                "DeviceName": "/dev/sda1",
                "Ebs": {"VolumeSize": 100, "VolumeType": "gp3", "Encrypted": True, "DeleteOnTermination": True},
            }]),
            "--tag-specifications", json.dumps([{
                "ResourceType": "instance",
                "Tags": [{"Key": "Name", "Value": "cale-sub3b-rcm-sprint"}],
            }]),
            "--user-data", ud_b64,
        ]
        if az:
            run_args += ["--placement", f"AvailabilityZone={az}"]
        if spot:
            run_args += ["--instance-market-options", json.dumps({"MarketType": "spot"})]
        try:
            res = _aws_json(run_args, profile=profile, region=region)
            iid = res["Instances"][0]["InstanceId"]
            chosen_type = cand_type
            print(f"[aws] Launched {iid} ({chosen_type}, az={az}, spot={spot}) in {region}!", flush=True)
            break
        except subprocess.CalledProcessError:
            print(f"[aws] No capacity for {cand_type} in az={az}, trying next...", flush=True)

    if not iid:
        raise RuntimeError("Failed to launch GPU instance (check EC2 capacity/auth).")

    t0 = time.time()
    try:
        while True:
            time.sleep(30)
            st = _aws_json(["ec2", "describe-instances", "--instance-ids", iid], profile=profile, region=region)
            state = st["Reservations"][0]["Instances"][0]["State"]["Name"]
            elapsed = (time.time() - t0) / 60.0
            print(f"[aws] {iid} ({chosen_type}) state={state} elapsed={elapsed:.1f}m", flush=True)
            # Stream latest tail from S3 log
            ls = subprocess.run(
                _aws_cmd(["s3", "ls", f"s3://{bucket}/{S3_PREFIX}/out/"], profile=profile, region=region),
                capture_output=True, text=True,
            )
            if "tree_rcm_run.log" in ls.stdout:
                tail = subprocess.run(
                    _aws_cmd(["s3", "cp", f"s3://{bucket}/{S3_PREFIX}/out/tree_rcm_run.log", "-"], profile=profile, region=region),
                    capture_output=True, text=True,
                )
                lines = [ln for ln in tail.stdout.splitlines() if ln.strip()]
                if lines:
                    print("  | " + "\n  | ".join(lines[-5:]), flush=True)
            if "STATUS.txt" in ls.stdout or "EXIT_STATUS.txt" in ls.stdout or state in ("terminated", "stopped", "shutting-down"):
                break
    finally:
        print(f"[aws] Ensuring {iid} is terminated...", flush=True)
        subprocess.run(
            _aws_cmd(["ec2", "terminate-instances", "--instance-ids", iid], profile=profile, region=region),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    # Sync all outputs & <3B checkpoints down to local Mac!
    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[aws] Downloading outputs -> {LOCAL_OUT_DIR}", flush=True)
    subprocess.run(
        _aws_cmd(["s3", "sync", f"s3://{bucket}/{S3_PREFIX}/out", str(LOCAL_OUT_DIR)], profile=profile, region=region),
        check=True,
    )
    print(f"[aws] COMPLETE in {(time.time()-t0)/60.0:.1f}m! Files in {LOCAL_OUT_DIR}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=DEFAULT_PROFILE)
    ap.add_argument("--region", default=DEFAULT_REGION)
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--instance-type", default="g7e.2xlarge")
    ap.add_argument("--fallback-type", default="g6e.2xlarge")
    ap.add_argument("--stage", choices=["stage1_backbone", "stage2_dye", "stage3_ladder", "all"], default="all")
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--max-minutes", type=int, default=90)
    ap.add_argument("--spot", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    if args.preflight_only:
        preflight(args.profile, args.region, args.bucket)
    else:
        launch_and_wait(
            profile=args.profile,
            region=args.region,
            bucket=args.bucket,
            instance_type=args.instance_type,
            fallback_type=args.fallback_type,
            stage=args.stage,
            batch_size=args.batch_size,
            max_minutes=args.max_minutes,
            spot=args.spot,
        )
