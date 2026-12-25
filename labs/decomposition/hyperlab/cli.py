#!/usr/bin/env python3
"""HyperLab Unified CLI (`cli.py`) — 5-Second `<3B` Reasoning Core Iterations!

Examples (run after your active session releases `native.lock`):
  # 1. Start the resident daemon once (0.0s reload between all future experiments!):
  out/fast/env/bin/python -Bu -m hyperlab.cli daemon start

  # 2. Build the Teacher Oracle Vault ONCE per corpus (~35s):
  out/fast/env/bin/python -Bu -m hyperlab.cli warm-vault

  # 3. 5-Second Full-Signal Iteration (40L Build + probe_fast + Decision Logits + Live B=18):
  out/fast/env/bin/python -Bu -m hyperlab.cli iterate --tag exp1 --schedule nodiet5320_clean_heart --selector marginal --tier 1

  # 4. Full 12/12 Multi-Turn Caveman v2 + OOD8 + Epistemic/Trivia (~20s!):
  out/fast/env/bin/python -Bu -m hyperlab.cli iterate --tag exp1 --schedule nodiet5320_clean_heart --tier 2

  # 5. Surgical L12-19 Band Sweep (~2.5s!):
  out/fast/env/bin/python -Bu -m hyperlab.cli iterate --tag heart8k --layers 12:20 --ch-per-layer 8192 --tier 1

  # 6. Instant 3.5x-25x Eval of ANY Existing Checkpoint (`ckpt_av10`, etc.):
  out/fast/env/bin/python -Bu -m hyperlab.cli eval-ckpt --ckpt out/neuron_tree/nt_fast/avengers_fp/ckpt_av10_nodiet5320_clean93_mt16f96_sink8 --suite all
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import DECOMP_DIR
from .hyper_daemon import DEFAULT_SOCK, rpc_call

DEFAULT_BALANCED_CORPUS = (
    f"{DECOMP_DIR / 'out/neuron_tree/nt_fast/pillar8_uoi/diverse_8pillar_v1.json'},"
    f"{DECOMP_DIR / 'out/neuron_tree/nt_fast/trails/clean_dye_p1to8_v1.json'}"
)


def _daemon_alive(sock: str) -> bool:
    if not os.path.exists(sock):
        return False
    try:
        r = rpc_call("ping", sock_path=sock, timeout=2.0)
        return bool(r.get("pong"))
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="HyperLab 5-Second Iteration CLI")
    ap.add_argument("--sock", default=DEFAULT_SOCK)
    sub = ap.add_subparsers(dest="cmd", required=True)

    # daemon
    p_d = sub.add_parser("daemon", help="Manage resident HyperLab daemon")
    p_d.add_argument("action", choices=["start", "status", "stop"])
    p_d.add_argument("--no-mtp", action="store_true")
    p_d.add_argument("--foreground", action="store_true")
    p_d.add_argument("--ignore-native-lock", action="store_true")
    p_d.add_argument("--slots", type=int, default=None)

    # slot (multi-slot resident child management)
    p_s = sub.add_parser("slot", help="Manage resident child slots alongside warm 35B parent")
    p_s.add_argument("action", choices=["list", "load", "swap", "save", "drop"])
    p_s.add_argument("--name", default="", help="Slot name (or 'parent_35b' for swap)")
    p_s.add_argument("--ckpt", default="", help="Checkpoint directory for 'load'")
    p_s.add_argument("--enforce-32k", action="store_true")

    # warm-vault
    p_v = sub.add_parser("warm-vault", help="Build immutable 40L Teacher Oracle Vault once (~35s)")
    p_v.add_argument("--corpus", default=DEFAULT_BALANCED_CORPUS)
    p_v.add_argument("--max-traces", type=int, default=200)
    p_v.add_argument("--max-seq-len", type=int, default=768)
    p_v.add_argument("--force", action="store_true")

    # iterate
    p_i = sub.add_parser("iterate", help="Run a 5-second Tier-1 (or Tier-2 / Tier-3) iteration")
    p_i.add_argument("--tag", default="hyper_iter")
    p_i.add_argument("--corpus", default=DEFAULT_BALANCED_CORPUS)
    p_i.add_argument("--schedule", default="nodiet5320_clean_heart")
    p_i.add_argument("--selector", choices=["energy", "marginal"], default="energy")
    p_i.add_argument("--mode", dest="routed_mode", choices=["sink_topk", "nofallback", "renorm_survivors", "sink_all_live"], default="sink_topk")
    p_i.add_argument("--top-k", type=int, default=8)
    p_i.add_argument("--max-tiles", type=int, default=16)
    p_i.add_argument("--min-live-experts", type=int, default=96)
    p_i.add_argument("--solver", choices=["fast_gpu_block", "fast_gpu_global", "local_schur", "exact_pcg", "dense_cholesky"], default="fast_gpu_block")
    p_i.add_argument("--max-vault-tokens", type=int, default=24576)
    p_i.add_argument("--layers", default="0:40", help="Layer slice start:end (e.g. 12:20 for surgical heart sweep!)")
    p_i.add_argument("--ch-per-layer", type=int, default=None)
    p_i.add_argument("--tier", type=int, choices=[0, 1, 2, 3], default=1)
    p_i.add_argument("--causal", action="store_true", help="Strict causal on-policy build (~10-14s 40L, ~1.8s band)")
    p_i.add_argument("--enforce-32k", action="store_true")
    p_i.add_argument("--save-packed", action="store_true")
    p_i.add_argument("--no-mtp", action="store_true")
    p_i.add_argument("--allow-diagnostic-ruler", action="store_true")
    p_i.add_argument("--drop-layers", type=str, default="")
    p_i.add_argument("--tasks", nargs="*", default=None)

    # eval-ckpt
    p_e = sub.add_parser("eval-ckpt", help="Evaluate any saved checkpoint (legacy ckpt_av* or hyper_*)")
    p_e.add_argument("--ckpt", required=True)
    p_e.add_argument("--tag", default="")
    p_e.add_argument("--suite", choices=["tier1", "caveman", "batteries", "topia", "all"], default="all")
    p_e.add_argument("--enforce-32k", action="store_true")
    p_e.add_argument("--no-mtp", action="store_true")
    p_e.add_argument("--tasks", nargs="*", default=None)

    # warm-studio-cache
    p_wc = sub.add_parser("warm-studio-cache", help="Build flat Studio hot vault + exact invariant caches once")
    p_wc.add_argument("--vault-name", default="vault_69babafcc456")
    p_wc.add_argument("--max-vault-tokens", type=int, default=32768)
    p_wc.add_argument("--hess-mode", default="r2", choices=["r2", "p0"])
    p_wc.add_argument("--a-hess", type=float, default=0.50)
    p_wc.add_argument("--force", action="store_true")

    # law (instant 0s-boot locked-pipeline neuron law trial via warm daemon!)
    p_law = sub.add_parser("law", help="Run a locked-pipeline neuron_law_lab trial inside warm daemon")
    p_law.add_argument("--law", default="depth_quad")
    p_law.add_argument("--hess-mode", default="r2", choices=["r2", "p0"])
    p_law.add_argument("--a-hess", type=float, default=0.50)
    p_law.add_argument("--max-vault-tokens", type=int, default=32768)
    p_law.add_argument("--bits", type=int, default=0)
    p_law.add_argument("--save-ckpt", action="store_true")
    p_law.add_argument("--no-studio-cache", action="store_true")
    p_law.add_argument("--no-unified-arena", action="store_true")
    p_law.add_argument("--no-mtp", action="store_true")

    # eval-unified (unified B=44 Studio super-arena on active slot or checkpoint)
    p_eu = sub.add_parser("eval-unified", help="Run unified B=44 Studio super-arena (Micro18+CB+HT+V12+X6)")
    p_eu.add_argument("--ckpt", default="")
    p_eu.add_argument("--tag", default="")
    p_eu.add_argument("--no-mtp", action="store_true")

    args = ap.parse_args()

    if args.cmd == "daemon":
        if args.action == "status":
            if not _daemon_alive(args.sock):
                print(json.dumps({"running": False, "sock": args.sock}, indent=2))
                return
            print(json.dumps(rpc_call("status", sock_path=args.sock), indent=2))
            return
        if args.action == "stop":
            if _daemon_alive(args.sock):
                print(json.dumps(rpc_call("shutdown", sock_path=args.sock), indent=2))
            else:
                print("Daemon not running.")
            return
        # start
        if _daemon_alive(args.sock):
            print("HyperLab daemon already running:", json.dumps(rpc_call("status", sock_path=args.sock)))
            return
        cmd = [sys.executable, "-Bu", "-m", "hyperlab.hyper_daemon", "--sock", args.sock]
        if args.no_mtp:
            cmd.append("--no-mtp")
        if args.ignore_native_lock:
            cmd.append("--ignore-native-lock")
        if args.slots is not None:
            cmd.extend(["--slots", str(args.slots)])
        if args.foreground:
            subprocess.run(cmd, cwd=str(DECOMP_DIR), check=True)
            return
        log_p = DECOMP_DIR / "out/neuron_tree/nt_fast/hyperlab/daemon.log"
        log_p.parent.mkdir(parents=True, exist_ok=True)
        with log_p.open("a") as lf:
            subprocess.Popen(cmd, cwd=str(DECOMP_DIR), stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        print(f"Starting HyperLab daemon (log: {log_p})...", flush=True)
        for _ in range(120):
            if _daemon_alive(args.sock):
                print("READY:", json.dumps(rpc_call("status", sock_path=args.sock), indent=2), flush=True)
                return
            time.sleep(0.5)
        raise RuntimeError(f"Daemon failed to come up within 60s — check {log_p}")

    if not _daemon_alive(args.sock):
        raise RuntimeError(f"HyperLab daemon not running on {args.sock}. Start it first with `daemon start`.")

    if args.cmd == "slot":
        if args.action == "list":
            print(json.dumps(rpc_call("slot_list", sock_path=args.sock), indent=2))
            return
        if not args.name:
            raise SystemExit("--name is required for slot load/swap/save/drop")
        if args.action == "load":
            if not args.ckpt:
                raise SystemExit("--ckpt is required for slot load")
            print(json.dumps(rpc_call("slot_load", dict(slot=args.name, ckpt=args.ckpt, enforce_32k=args.enforce_32k), sock_path=args.sock), indent=2))
            return
        if args.action == "swap":
            print(json.dumps(rpc_call("slot_swap", dict(slot=args.name), sock_path=args.sock), indent=2))
            return
        if args.action == "save":
            print(json.dumps(rpc_call("slot_save", dict(slot=args.name, ckpt=args.ckpt), sock_path=args.sock), indent=2))
            return
        if args.action == "drop":
            print(json.dumps(rpc_call("slot_drop", dict(slot=args.name), sock_path=args.sock), indent=2))
            return

    if args.cmd == "warm-vault":
        res = rpc_call(
            "warm_vault",
            dict(
                corpus_spec=args.corpus,
                max_traces=args.max_traces,
                max_seq_len=args.max_seq_len,
                force_rebuild=args.force,
            ),
            sock_path=args.sock,
        )
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "iterate":
        s_str, e_str = args.layers.split(":")
        res = rpc_call(
            "iterate",
            dict(
                tag=args.tag,
                corpus_spec=args.corpus,
                schedule=args.schedule,
                selector=args.selector,
                routed_mode=args.routed_mode,
                top_k_live=args.top_k,
                max_tiles_per_expert=args.max_tiles,
                min_live_experts=args.min_live_experts,
                solver_mode=args.solver,
                max_vault_tokens=args.max_vault_tokens,
                start_layer=int(s_str),
                end_layer=int(e_str),
                override_ch_per_layer=args.ch_per_layer,
                tier=args.tier,
                causal=args.causal,
                enforce_32k=args.enforce_32k,
                save_packed=args.save_packed,
                enable_mtp=(not args.no_mtp),
                allow_diagnostic_ruler=args.allow_diagnostic_ruler,
                drop_layers=[int(x) for x in args.drop_layers.split(",") if x.strip()],
                task_ids=args.tasks,
            ),
            sock_path=args.sock,
        )
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "eval-ckpt":
        res = rpc_call(
            "eval_ckpt",
            dict(
                ckpt=args.ckpt,
                tag=args.tag,
                suite=args.suite,
                enforce_32k=args.enforce_32k,
                enable_mtp=(not args.no_mtp),
                task_ids=args.tasks,
            ),
            sock_path=args.sock,
        )
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "warm-studio-cache":
        res = rpc_call(
            "warm_studio_cache",
            dict(
                vault_name=args.vault_name,
                max_vault_tokens=args.max_vault_tokens,
                hess_mode=args.hess_mode,
                a_hess=args.a_hess,
                force=args.force,
            ),
            sock_path=args.sock,
        )
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "law":
        res = rpc_call(
            "run_law_trial",
            dict(
                law=args.law,
                hess_mode=args.hess_mode,
                a_hess=args.a_hess,
                max_vault_tokens=args.max_vault_tokens,
                bits=(args.bits if args.bits > 0 else None),
                save_ckpt=args.save_ckpt,
                use_studio_cache=(not args.no_studio_cache),
                use_unified_arena=(not args.no_unified_arena),
                enable_mtp_tail=(False if args.no_mtp else None),
            ),
            sock_path=args.sock,
        )
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "eval-unified":
        res = rpc_call(
            "eval_unified",
            dict(
                ckpt=(args.ckpt or None),
                tag=args.tag,
                enable_mtp=(not args.no_mtp),
            ),
            sock_path=args.sock,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
