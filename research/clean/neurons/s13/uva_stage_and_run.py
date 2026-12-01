"""Helper to prepare portable CLIP bundles locally (--prepare, sandboxed) and run Exp 2+3 on UVA GPU (--submit, network).

Usage:
  1) Sandboxed prep:
     research/clean/curves/.venv/bin/python research/clean/neurons/s13/uva_stage_and_run.py --prepare
  2) Unsandboxed submit & pull:
     uv run --with httpx --with numpy python research/clean/neurons/s13/uva_stage_and_run.py --submit
"""
import argparse
import os
import shutil
import sys
import tarfile
import time

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
S13_DIR = os.path.join(CLEAN, "neurons/s13")
OUT_S13 = os.path.join(CLEAN, "neurons/out/s13")
BUNDLE_DIR = os.path.join(OUT_S13, "uva_bundle")
MAX_BYTES = 85 * 1024 * 1024


def cmd_prepare():
    import torch
    sys.path.insert(0, os.path.join(CLEAN, "distill/fanout"))
    sys.path.insert(0, os.path.join(CLEAN, "neurons/s12"))
    import board
    import s12_common as S12

    os.makedirs(BUNDLE_DIR, exist_ok=True)
    t0 = time.time()
    T = board.clip_teacher()

    # 1. Teacher metadata + 6 chunks of 2 blocks each (<60 MiB/file)
    meta = {k: T[k] for k in ("patch_w", "cls", "pos", "ln_pre", "ln_post", "proj")}
    torch.save(meta, os.path.join(BUNDLE_DIR, "T_meta.pt"))
    for a in range(0, 12, 2):
        torch.save(T["blocks"][a:a + 2], os.path.join(BUNDLE_DIR, f"T_blk_{a}_{a+1}.pt"))

    # 2. Held (100) + Test (300 split into two 150-photo chunks with fp16 images; .clone() avoids saving full storage!)
    held = S12.load_clip_data("held", n_photos=100)
    torch.save(dict(
        ids=held["ids"].copy(), labels=held["labels"].copy(), logits=held["logits"].clone().cpu(),
        cls=held["cls"].clone().cpu(), scale=held["scale"], X_img=held["X_img"].half().clone().cpu(),
    ), os.path.join(BUNDLE_DIR, "held_n100.pt"))

    test = S12.load_clip_data("test", n_photos=300)
    for tag, sl in [("a", slice(0, 150)), ("b", slice(150, 300))]:
        torch.save(dict(
            ids=test["ids"][sl].copy(), labels=test["labels"][sl].copy(), logits=test["logits"][sl].clone().cpu(),
            cls=test["cls"].clone().cpu(), scale=test["scale"], X_img=test["X_img"][sl].half().clone().cpu(),
        ), os.path.join(BUNDLE_DIR, f"test_n300_{tag}.pt"))

    # 3. Code tarball (vitgen.py + s13 scripts)
    code_tar = os.path.join(BUNDLE_DIR, "s13_code.tar.gz")
    files_to_pack = [
        (os.path.join(CLEAN, "distill/fanout/vitgen.py"), "vitgen.py"),
        (os.path.join(S13_DIR, "s13_common.py"), "s13_common.py"),
        (os.path.join(S13_DIR, "exp2_clip_global_graph.py"), "exp2_clip_global_graph.py"),
        (os.path.join(S13_DIR, "exp3_clip_12block_tree.py"), "exp3_clip_12block_tree.py"),
        (os.path.join(S13_DIR, "exp3b_clip_fixes.py"), "exp3b_clip_fixes.py"),
    ]
    with tarfile.open(code_tar, "w:gz") as tf:
        for src, arc in files_to_pack:
            tf.add(src, arcname=arc)

    print(f"Prepared UVA bundle in {BUNDLE_DIR} ({time.time() - t0:.2f}s):")
    for fn in sorted(os.listdir(BUNDLE_DIR)):
        sz = os.path.getsize(os.path.join(BUNDLE_DIR, fn))
        assert sz < MAX_BYTES, f"{fn} exceeds 85 MiB ({sz / (1024**2):.1f} MiB)"
        print(f"  {fn:<22} {sz / (1024**2):6.2f} MiB")


def cmd_submit(scripts=("exp3b_clip_fixes.py",), json_outs=("exp3b_clip_fixes.json",)):
    uva_dir = os.path.expanduser("~/uva-gpu")
    sys.path.insert(0, uva_dir)
    import relay as R
    import pick as P
    import ladder_guard as LG

    r = R.Relay()
    outbox_sub = os.path.join(uva_dir, "outbox", "s13_clip")
    os.makedirs(outbox_sub, exist_ok=True)

    # Copy bundle to ~/uva-gpu/outbox/s13_clip and upload missing files (always overwrite s13_code.tar.gz)
    for fn in sorted(os.listdir(BUNDLE_DIR)):
        shutil.copy2(os.path.join(BUNDLE_DIR, fn), os.path.join(outbox_sub, fn))
        rtarget = f"s13_clip/{fn}"
        if fn == "s13_code.tar.gz" or not R.exists(r, rtarget):
            print(f"Uploading {fn} -> {rtarget}...", flush=True)
            res = R.push(r, f"s13_clip/{fn}", remote_dir="s13_clip")
            print(" ", res, flush=True)
        else:
            print(f"Already staged: {rtarget}", flush=True)

    # Pick fastest free GPU fitting 8 GiB fp32
    snap = P.survey(r, max_age=60)
    mine = [j for j in snap.get("mine", []) if "gpu" in str(j.get("gres", ""))]
    if mine:
        raise RuntimeError(f"Active GPU job already running: {mine}")
    choice = P.pick(snap, gpu_gb=8, dtype="fp32", purpose="inference", hours=0.5, cpus=4, memory_gb=32, prefer="fastest")
    assert choice["pick"], f"No GPU choice available: {choice}"
    a = choice["submit_job_args"]
    print(f"Picked GPU: {choice['name']} (constraint={a['constraint']})", flush=True)

    run_lines = "\n".join(f"python -u {s}" for s in scripts)
    cmd = f"""# rung: Q=Run Session 13b CLIP fixes on CUDA; N=1; EST=2
set -euo pipefail
DATA=/bigtemp/$USER/s13_clip
mkdir -p "$DATA/out"
tar -xzf "$DATA/s13_code.tar.gz" -C .
export S13_DATA_DIR="$DATA"
export S13_OUT_DIR="$DATA/out"
python -u s13_common.py
{run_lines}
ls -lh "$DATA/out"
"""
    LG.check(cmd, 0.5)
    sub = R.run(
        r, cmd, name="s13b-clip", gpus=1, cpus=4, memory_gb=32, hours=0.5,
        setup="python", constraint=a["constraint"], partition=a["partition"],
    )
    jid = sub["job_id"]
    P.remember_fits(jid, choice["all_fits_constraint"])
    print(f"Submitted job {jid} (workdir={sub['workdir']})", flush=True)

    state = P.wait_start(r, jid, 45)
    if state == "PENDING" and a["constraint"] != choice["all_fits_constraint"]:
        print(f"Widening queued job {jid} -> {choice['all_fits_constraint']}", flush=True)
        P.widen(r, jid)
    res = R.wait(r, jid, max_minutes=10, poll=6, lines=120)
    print(f"Job {jid} finished: state={res['state']} finished={res['finished']}", flush=True)
    print(res["log"].get("text", "")[-4000:], flush=True)
    assert res["finished"] and "COMPLETED" in str(res["state"]), f"Job failed or timed out: {res['state']}"

    for jname in json_outs:
        R.pull(r, f"s13_clip/out/{jname}")
        shutil.copy2(os.path.join(uva_dir, "inbox", jname), os.path.join(OUT_S13, jname))
        print(f"Pulled -> {os.path.join(OUT_S13, jname)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--scripts", nargs="+", default=["exp3b_clip_fixes.py"])
    ap.add_argument("--outs", nargs="+", default=["exp3b_clip_fixes.json"])
    args = ap.parse_args()
    if args.prepare:
        cmd_prepare()
    if args.submit:
        cmd_submit(scripts=args.scripts, json_outs=args.outs)
