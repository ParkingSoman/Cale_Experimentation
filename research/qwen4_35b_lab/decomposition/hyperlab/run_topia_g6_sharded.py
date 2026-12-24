#!/usr/bin/env python3
"""Run Strictly Unseen Topia G1-G6 Gauntlet on Any Sharded HyperLab Checkpoint (`run_topia_g6_sharded.py`).

Reloads a sharded `L00..L39.safetensors` Reasoning Core in ~50ms via `load_sharded_packed_moe_fast`
on exact `PLE=ON`, wraps it with `AvengersFastTopiaEngine`, and executes Topia's unseen `G1-G6`
`real_world_gauntlet.py` suite in `single` mode with full verbatim transcript logging.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import CKPT_ROOT, DECOMP_DIR
from ._mlx_compat import HAS_MLX, mx

TOPIA_ROOT = DECOMP_DIR.parents[3] / "topia"
for _p in (str(DECOMP_DIR), str(TOPIA_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def run_self_test() -> None:
    from nt_avengers_topia_adapter import run_self_test as _adapter_test

    _adapter_test()
    assert (TOPIA_ROOT / "eval/real_world_gauntlet.py").exists(), f"Missing Topia gauntlet at {TOPIA_ROOT}"
    print(f"[run_topia_g6_sharded --self-test] PASSED! Topia root={TOPIA_ROOT}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Unseen Topia G1-G6 Gauntlet on a Sharded HyperLab Checkpoint")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt", type=str, default="", help="Checkpoint directory (absolute or relative to CKPT_ROOT)")
    ap.add_argument("--build-arm-a", action="store_true", help="Build winning zero-tuning 6.03B Arm A (32K + per_expert_ols) in-RAM (0 GB disk!)")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--purify-tag", type=str, default="purify_target_40l_v1")
    ap.add_argument("--label", type=str, default="core_6b_calibrated")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tasks", type=str, default="")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Requires Apple M5 MLX"
    import numpy as np
    from eval.real_world_gauntlet import run_gauntlet
    from nt_avengers_topia_adapter import AvengersFastTopiaEngine
    from topia.protocol.tokenizer import load_topia_tokenizer
    from . import N_LAYERS
    from .fast_obs import load_sharded_packed_moe_fast
    from .hyper_daemon import load_hyper_engine
    from .purify_target_lab import PURIFY_OUT_DIR, build_purified_target_core

    t0 = time.monotonic()
    tok_dir = DECOMP_DIR.parent / "local_mac_lab/kit/tokenizer"
    tok = load_topia_tokenizer(tok_dir if tok_dir.exists() else None)
    tfilt = [x.strip() for x in args.tasks.split(",") if x.strip()] or None

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    e._ple_off = False
    ckpt_dir = None
    if args.build_arm_a:
        pr_40 = np.load(PURIFY_OUT_DIR / f"{args.purify_tag}_pr40.npz")["pr"]
        qt_z = np.load(PURIFY_OUT_DIR / f"{args.purify_tag}_qtrivia.npz")
        Q_list = [np.array(qt_z[f"Q_{l:02d}"], dtype=np.float32) for l in range(N_LAYERS)]
        qt_z.close()
        build_purified_target_core(
            e,
            parent_mlps,
            pr_40=pr_40,
            Q_trivia_list=Q_list,
            vault_key=args.vault,
            pr_min=0.0,
            rel_pr_min=0.0,
            uniform_ch_per_layer=32768,
            density_gu=0.40,
            density_dn=0.65,
            tok_weight_mode="leverage",
            leverage_beta=0.35,
            max_vault_tokens=16384,
            scale_mode="per_expert_ols",
            use_exact_obs_channels=False,
            save_ckpt_dir=None,
            return_expert_stats=False,
        )
    else:
        ckpt_dir = Path(args.ckpt)
        if not ckpt_dir.exists():
            ckpt_dir = CKPT_ROOT / args.ckpt
        assert ckpt_dir.exists(), f"Checkpoint not found: {ckpt_dir}"
        load_sharded_packed_moe_fast(e.model, ckpt_dir, parent_mlps=parent_mlps, verbose=True)

    eng = AvengersFastTopiaEngine(e, label=args.label, ckpt_dir=ckpt_dir, repeat_loop_k=8)
    print(f"\n=== RUNNING STRICTLY UNSEEN TOPIA G1-G6 ON [{args.label}] ===", flush=True)
    run_gauntlet(
        eng,
        tok,
        label=args.label,
        seed=args.seed,
        modes=("single",),
        task_filter=tfilt,
        max_steps_override=args.max_steps,
    )
    print(f"\n[Topia G1-G6] Finished in {time.monotonic() - t0:.1f}s!", flush=True)
    del e
    gc.collect()
    mx.clear_cache()


if __name__ == "__main__":
    main()
