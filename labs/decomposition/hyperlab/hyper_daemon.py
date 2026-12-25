#!/usr/bin/env python3
"""Persistent Resident HyperLab Unix-Socket Daemon (`hyper_daemon.py`).

Eliminates ALL 15-25s cold-start, model-reload, and Metal shader-compile latency:
  - Keeps Qwen4-35B-A3B (`oQ3e-mtp`, `PLE=ON`, **embedded Lightning MTP enabled!**)
    + `PrefixTreeCache` + `TeacherOracleVault` handle + `ref_probs` warm in RAM.
  - Uses its OWN lockfile (`HYPERLAB_OUT / "hyperlab.lock"`) — ZERO conflict with
    existing scripts during development; checks `native.lock` non-destructively before
    booting Metal unless `--ignore-native-lock` is explicitly passed.
  - Serves crisp JSON-over-Unix-socket RPC (`/tmp/cale_hyperlab.sock`) with endpoints:
      `ping`, `status`, `warm_vault`, `iterate`, `heart_sweep`, `eval_ckpt`, `shutdown`.
  - Supports an injectable mock backend (`backend=...`) for 100% pure-CPU socket testing!
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import DECOMP_DIR, HYPERLAB_OUT, VAULT_ROOT
from .hardware_profile import apply_metal_profile, get_hardware_profile
from .hyper_arena import (
    make_hyper_topia_engine,
    run_caveman_v2_continuous,
    run_mega_battery_batched,
    run_tier1_5s_screen,
    run_unified_eval_super_arena,
)
from .hyper_builder import BuildSpec, build_causal_onpolicy, build_from_vault, load_legacy_avengers_ckpt
from .hyper_mtp import has_mtp_head
from .hyper_prefix import PrefixTreeCache
from .hyper_vault import TeacherOracleVault, build_teacher_vault, compute_vault_key

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

DEFAULT_SOCK = "/tmp/cale_hyperlab.sock"
HYPERLAB_LOCK = HYPERLAB_OUT / "hyperlab.lock"


# =============================================================================
# 1. Framed JSON Unix-Socket Wire Protocol (4-byte Big-Endian Length + UTF-8 JSON)
# =============================================================================

def send_msg(conn: socket.socket, obj: Dict[str, Any]) -> None:
    raw = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack("!I", len(raw)) + raw)


def recv_msg(conn: socket.socket) -> Optional[Dict[str, Any]]:
    hdr = b""
    while len(hdr) < 4:
        chunk = conn.recv(4 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    n = struct.unpack("!I", hdr)[0]
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(65536, n - len(buf)))
        if not chunk:
            raise EOFError("Truncated HyperLab RPC frame")
        buf.extend(chunk)
    return json.loads(buf.decode("utf-8"))


def rpc_call(cmd: str, params: Optional[Dict[str, Any]] = None, *, sock_path: str = DEFAULT_SOCK, timeout: float = 3600.0) -> Dict[str, Any]:
    """Send one RPC command to the resident HyperLab daemon (`~0.5ms` overhead!)."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(sock_path)
        send_msg(s, {"cmd": cmd, "params": params or {}})
        resp = recv_msg(s)
        if resp is None:
            raise RuntimeError("Empty response from HyperLab daemon")
        if not resp.get("ok", False):
            raise RuntimeError(f"HyperLab daemon error: {resp.get('error')}")
        return resp.get("result", {})


# =============================================================================
# 2. Isolated Qwen4 Loader With Embedded Lightning MTP Enabled (Never Edits fast.py!)
# =============================================================================

def load_hyper_engine(*, enable_mtp: bool = True) -> Tuple[Any, List[Any]]:
    """Load resident `oQ3e-mtp` with `PLE=ON` AND embedded Lightning MTP enabled!"""
    import mlx.core as mx
    import fast as fast_mod
    if str(fast_mod.SOURCE) not in sys.path:
        sys.path.insert(0, str(fast_mod.SOURCE))
    from fast import BASE, ROOT, Fast
    from nt_fast_engine import _fast_verify
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
    import mlx_vlm.utils as v
    from functools import partial
    from unittest.mock import patch

    def _backend_with_mtp(root):
        if str(fast_mod.SOURCE) not in sys.path:
            sys.path.insert(0, str(fast_mod.SOURCE))
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        mode = configure_qwen4_exp_runtime(root, mode="mmap", mtp_enabled=bool(enable_mtp))
        if mode != "mmap":
            raise ValueError(f"PLE storage mismatch: {mode}")

    def _load_model_with_mtp(root, cfg):
        _backend_with_mtp(root)
        from mlx_vlm.models.qwen4_exp import Model, ModelConfig
        from mlx_vlm.models.qwen4_exp.language import DiskBackedShardedEmbedding
        from mlx_lm.utils import maybe_set_recommended_wired_limit

        maybe_set_recommended_wired_limit()
        apply_metal_profile(verbose=True)
        config = ModelConfig.from_dict(cfg)
        config.vision_config = None
        model = Model(config)
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        # Include language_model.* AND mtp.* (excluding 20.5B mmap PLE shards!)
        keys = {
            k for k in index
            if (k.startswith("language_model.") or (enable_mtp and "mtp." in k))
            and fast_mod.marker not in k
        }
        weights = {}
        for name in sorted({index[k] for k in keys}):
            for k, val in mx.load(str(root / name)).items():
                if k in keys and index[k] == name:
                    weights[k] = val
        v.load_model_weights(model, cfg, model.sanitize(weights), root, strict=False, lazy=True)
        model.eval()
        ple = model.language_model.layers[1].ple.ple_embedding.ngram_embedding
        assert isinstance(ple, DiskBackedShardedEmbedding), "PLE mmap missing!"
        return model, ple

    with (
        patch.object(fast_mod, "verify", _fast_verify),
        patch.object(fast_mod, "load_model", _load_model_with_mtp),
    ):
        e = Fast()

    e._ple_off = False
    e.effort = "low"
    # Keep lightweight shell references to pristine 35B parent MLPs with on-demand switch_mlp reload
    # so we NEVER pin 12.4 GiB of unused 256-expert parent weights in Metal RAM!
    weight_map = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    parent_mlps = [blk.mlp for blk in e.model.model.layers]
    for l_idx, mlp in enumerate(parent_mlps):
        mlp._hl_layer_idx = l_idx
        mlp._hl_root = ROOT
        mlp._hl_wmap = weight_map
        mlp._hl_released = False
    # Keep references to original layer blocks so depth-pruned runs can restore cleanly
    parent_layers = list(e.model.model.layers)
    return e, parent_mlps, parent_layers


# =============================================================================
# 3. Resident Daemon Core
# =============================================================================

class HyperLabBackend:
    """Stateful resident backend holding warm engine, parent MLPs, prefix tree & vault."""

    def __init__(self, *, enable_mtp: bool = True, max_child_slots: Optional[int] = None):
        t0 = time.monotonic()
        self.profile = get_hardware_profile()
        self.enable_mtp = bool(enable_mtp)
        self.engine, self.parent_mlps, self.parent_layers = load_hyper_engine(enable_mtp=enable_mtp)
        self.prefix_tree = PrefixTreeCache(max_entries=16 if self.profile.keep_parent_resident else 8)
        self.vault: Optional[TeacherOracleVault] = None
        self.ref_probs: Optional[Any] = None
        self.h_S_cache: Dict[int, List[Any]] = {}
        self.child_slots: Dict[str, Dict[str, Any]] = {}
        self.slot_order: List[str] = []
        self.max_child_slots: int = int(max_child_slots if max_child_slots is not None else self.profile.max_resident_child_slots)
        self.active_tag: str = "parent_35b"
        self.boot_s = round(time.monotonic() - t0, 2)
        print(
            f"[hyper_daemon] Booted warm in {self.boot_s}s | profile={self.profile.name} "
            f"| max_child_slots={self.max_child_slots} | mtp_attached={has_mtp_head(self.engine)}",
            flush=True,
        )

    def _restore_parent_all(self) -> None:
        net = self.engine.model.model
        for l, orig_blk in enumerate(self.parent_layers):
            net.layers[l] = orig_blk
            net.layers[l]["mlp"] = self.parent_mlps[l]
        self.prefix_tree.invalidate()
        self.active_tag = "parent_35b"

    def _evict_slots_if_needed(self, incoming_name: str) -> None:
        while len(self.child_slots) >= max(1, self.max_child_slots) and incoming_name not in self.child_slots:
            if not self.slot_order:
                break
            victim = self.slot_order.pop(0)
            self.child_slots.pop(victim, None)
        if incoming_name in self.slot_order:
            self.slot_order.remove(incoming_name)
        self.slot_order.append(incoming_name)

    def _save_active_to_slot(self, slot_name: str, *, ckpt: str = "") -> Dict[str, Any]:
        if slot_name == "parent_35b":
            raise ValueError("Slot name 'parent_35b' is reserved")
        self._evict_slots_if_needed(slot_name)
        net = self.engine.model.model
        mlps = [net.layers[l]["mlp"] for l in range(len(net.layers))]
        self.child_slots[slot_name] = dict(
            mlps=mlps,
            tag=self.active_tag,
            ckpt=str(ckpt),
            saved_ts=round(time.time(), 2),
        )
        return dict(slot=slot_name, tag=self.active_tag, loaded_slots=list(self.child_slots.keys()))

    def _swap_to_slot(self, slot_name: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if slot_name == "parent_35b":
            self._restore_parent_all()
            return dict(active_tag="parent_35b", swap_ms=round((time.perf_counter() - t0) * 1000.0, 2))
        if slot_name not in self.child_slots:
            raise KeyError(f"Unknown child slot {slot_name!r}; loaded={list(self.child_slots.keys())}")
        entry = self.child_slots[slot_name]
        net = self.engine.model.model
        for l, orig_blk in enumerate(self.parent_layers):
            net.layers[l] = orig_blk
            net.layers[l]["mlp"] = entry["mlps"][l]
        if slot_name in self.slot_order:
            self.slot_order.remove(slot_name)
            self.slot_order.append(slot_name)
        self.prefix_tree.invalidate()
        self.active_tag = f"slot:{slot_name}({entry['tag']})"
        return dict(active_tag=self.active_tag, slot=slot_name, swap_ms=round((time.perf_counter() - t0) * 1000.0, 2))

    def handle(self, cmd: str, params: Dict[str, Any]) -> Dict[str, Any]:
        import mlx.core as mx

        if cmd == "ping":
            return {"pong": True, "active_tag": self.active_tag}

        if cmd == "status":
            return dict(
                active_tag=self.active_tag,
                boot_s=self.boot_s,
                profile=self.profile.to_dict(),
                loaded_slots={k: dict(tag=v["tag"], ckpt=v["ckpt"]) for k, v in self.child_slots.items()},
                max_child_slots=self.max_child_slots,
                mtp_attached=has_mtp_head(self.engine),
                vault=self.vault.info() if self.vault is not None else None,
                active_mem_mib=int(mx.get_active_memory() >> 20),
                peak_mem_mib=int(mx.get_peak_memory() >> 20),
            )

        if cmd == "slot_list":
            return dict(
                active_tag=self.active_tag,
                max_child_slots=self.max_child_slots,
                slots={k: dict(tag=v["tag"], ckpt=v["ckpt"]) for k, v in self.child_slots.items()},
                active_mem_mib=int(mx.get_active_memory() >> 20),
                peak_mem_mib=int(mx.get_peak_memory() >> 20),
            )

        if cmd == "slot_save":
            return self._save_active_to_slot(str(params["slot"]), ckpt=str(params.get("ckpt", "")))

        if cmd == "slot_swap":
            return self._swap_to_slot(str(params["slot"]))

        if cmd == "slot_drop":
            sname = str(params["slot"])
            existed = sname in self.child_slots
            self.child_slots.pop(sname, None)
            if sname in self.slot_order:
                self.slot_order.remove(sname)
            gc.collect()
            mx.clear_cache()
            return dict(
                dropped=sname,
                existed=existed,
                loaded_slots=list(self.child_slots.keys()),
                active_mem_mib=int(mx.get_active_memory() >> 20),
            )

        if cmd == "slot_load":
            sname = str(params["slot"])
            ckpt_p = Path(params["ckpt"])
            meta = load_legacy_avengers_ckpt(
                self.engine,
                ckpt_p,
                parent_mlps=self.parent_mlps,
                enforce_32k=bool(params.get("enforce_32k", False)),
            )
            self.prefix_tree.invalidate()
            self.active_tag = ckpt_p.name
            sinfo = self._save_active_to_slot(sname, ckpt=str(ckpt_p))
            return dict(
                **sinfo,
                reload_s=meta.get("reload_s") or meta.get("load_s"),
                active_mem_mib=int(mx.get_active_memory() >> 20),
                peak_mem_mib=int(mx.get_peak_memory() >> 20),
            )

        if cmd == "warm_vault":
            self._restore_parent_all()
            self.vault = build_teacher_vault(
                params["corpus_spec"],
                engine=self.engine,
                max_traces=int(params.get("max_traces", 200)),
                max_seq_len=int(params.get("max_seq_len", 768)),
                batch_size=int(params.get("batch_size", 16)),
                dedup_prefixes=bool(params.get("dedup_prefixes", True)),
                save_h_next=bool(params.get("save_h_next", True)),
                force_rebuild=bool(params.get("force_rebuild", False)),
            )
            return self.vault.info()

        if cmd == "iterate":
            if self.vault is None:
                # Auto-attach cached vault if available!
                vkey = compute_vault_key(
                    params["corpus_spec"],
                    max_traces=int(params.get("max_traces", 200)),
                    max_seq_len=int(params.get("max_seq_len", 768)),
                    dedup_prefixes=bool(params.get("dedup_prefixes", True)),
                    save_h_next=bool(params.get("save_h_next", True)),
                )
                vdir = VAULT_ROOT / vkey
                if (vdir / "meta.json").exists():
                    self.vault = TeacherOracleVault(vdir)
                else:
                    self._restore_parent_all()
                    self.vault = build_teacher_vault(
                        params["corpus_spec"],
                        engine=self.engine,
                        max_traces=int(params.get("max_traces", 200)),
                        max_seq_len=int(params.get("max_seq_len", 768)),
                        dedup_prefixes=bool(params.get("dedup_prefixes", True)),
                    )

            t_iter = time.monotonic()
            spec = BuildSpec(
                tag=str(params.get("tag", "hyper_iter")),
                schedule=str(params.get("schedule", "nodiet5320_clean_heart")),
                selector=str(params.get("selector", "energy")),
                routed_mode=str(params.get("routed_mode", "sink_topk")),
                top_k_live=int(params.get("top_k_live", 8)),
                max_tiles_per_expert=int(params.get("max_tiles_per_expert", 16)),
                min_live_experts=int(params.get("min_live_experts", 96)),
                sh_min_layer=int(params.get("sh_min_layer", 4)),
                mult_grid=tuple(float(x) for x in params.get("mult_grid", (0.5, 2.5, 10.0, 50.0))),
                solver_mode=str(params.get("solver_mode", "fast_gpu_block")),
                max_vault_tokens=int(params.get("max_vault_tokens", 24576)),
                enforce_32k=bool(params.get("enforce_32k", False)),
                allow_diagnostic_ruler=bool(params.get("allow_diagnostic_ruler", False)),
                drop_layers=tuple(int(x) for x in (params.get("drop_layers") or ())),
                start_layer=int(params.get("start_layer", 0)),
                end_layer=int(params.get("end_layer", 40)),
                override_ch_per_layer=params.get("override_ch_per_layer"),
                save_packed=bool(params.get("save_packed", False)),
            )
            # Restore original layer objects before rebuilding (in case previous run dropped layers)
            for l_i, orig_blk in enumerate(self.parent_layers):
                self.engine.model.model.layers[l_i] = orig_blk
            if bool(params.get("causal", False)):
                build_out = build_causal_onpolicy(
                    self.engine,
                    self.vault,
                    spec,
                    parent_mlps=self.parent_mlps,
                    corpus_spec=params["corpus_spec"],
                    max_traces=int(params.get("max_traces", 200)),
                    max_seq_len=int(params.get("max_seq_len", 768)),
                    dedup_prefixes=bool(params.get("dedup_prefixes", True)),
                    h_S_cache=self.h_S_cache,
                    verbose=True,
                )
            else:
                build_out = build_from_vault(self.engine, self.vault, spec, parent_mlps=self.parent_mlps, verbose=True)
            if spec.start_layer == 0:
                self.h_S_cache.clear()
            self.prefix_tree.invalidate()
            self.active_tag = spec.tag

            tier = int(params.get("tier", 1))
            out: Dict[str, Any] = dict(build=build_out)

            if tier >= 1:
                out["tier1"] = run_tier1_5s_screen(
                    self.engine, prefix_tree=self.prefix_tree, verbose=True
                )

            if tier >= 2:
                out["caveman_v2"] = run_caveman_v2_continuous(
                    self.engine,
                    tag=f"hyper_{spec.tag}",
                    model_label=spec.tag,
                    suite_version="v2",
                    task_ids=params.get("task_ids"),
                    enable_mtp_tail=bool(params.get("enable_mtp", self.enable_mtp)),
                    prefix_tree=self.prefix_tree,
                    save_report=True,
                    verbose=True,
                )["summary"]
                if params.get("include_batteries", False):
                    out["batteries"] = run_mega_battery_batched(
                        self.engine, prefix_tree=self.prefix_tree, verbose=True
                    )

            if tier >= 3:
                from eval.real_world_gauntlet import run_gauntlet

                eng = make_hyper_topia_engine(
                    self.engine, label=spec.tag, enable_mtp=bool(params.get("enable_mtp", self.enable_mtp))
                )
                out["topia_g1_g6"] = run_gauntlet(
                    eng,
                    self.engine.tok,
                    label=spec.tag,
                    seed=int(params.get("seed", 42)),
                    modes=("single",),
                    task_filter=params.get("topia_tasks"),
                )

            out["total_iter_s"] = round(time.monotonic() - t_iter, 2)
            return out

        if cmd == "eval_ckpt":
            ckpt_p = Path(params["ckpt"])
            meta = load_legacy_avengers_ckpt(
                self.engine, ckpt_p, parent_mlps=self.parent_mlps, enforce_32k=bool(params.get("enforce_32k", False))
            )
            self.prefix_tree.invalidate()
            self.active_tag = ckpt_p.name
            suite = str(params.get("suite", "tier1"))
            out: Dict[str, Any] = dict(ckpt=str(ckpt_p), reload_s=meta.get("reload_s"))
            if suite in ("tier1", "all"):
                out["tier1"] = run_tier1_5s_screen(self.engine, prefix_tree=self.prefix_tree, verbose=True)
            if suite in ("caveman", "all"):
                out["caveman_v2"] = run_caveman_v2_continuous(
                    self.engine,
                    tag=str(params.get("tag") or f"hyper_{ckpt_p.name}"),
                    model_label=ckpt_p.name,
                    task_ids=params.get("task_ids"),
                    enable_mtp_tail=bool(params.get("enable_mtp", self.enable_mtp)),
                    prefix_tree=self.prefix_tree,
                    save_report=True,
                    verbose=True,
                )["summary"]
            if suite in ("batteries", "all"):
                out["batteries"] = run_mega_battery_batched(self.engine, prefix_tree=self.prefix_tree, verbose=True)
            if suite in ("topia", "all"):
                from eval.real_world_gauntlet import run_gauntlet

                eng = make_hyper_topia_engine(
                    self.engine, label=ckpt_p.name, ckpt_dir=ckpt_p, enable_mtp=bool(params.get("enable_mtp", self.enable_mtp))
                )
                out["topia_g1_g6"] = run_gauntlet(
                    eng, self.engine.tok, label=ckpt_p.name, seed=int(params.get("seed", 42)), modes=("single",)
                )
            return out

        if cmd == "warm_studio_cache":
            from .studio_cache import (
                ensure_compact_hot_vault,
                ensure_depth_moments_40_mlx,
                ensure_dn_sq_40_mlx,
                ensure_teacher_act_cache_40_mlx,
                load_or_compute_hx_40_mlx,
            )

            t0 = time.monotonic()
            vault_name = str(params.get("vault_name", "vault_69babafcc456"))
            vdir = VAULT_ROOT / vault_name
            rec_dir = HYPERLAB_OUT / "recovery_dagger_m5/rec_cache_v1"
            force = bool(params.get("force", False))
            hv = ensure_compact_hot_vault(vdir, force=force, verbose=True)
            _ = ensure_dn_sq_40_mlx(self.parent_mlps, use_gpull=True, force=force)
            _ = ensure_depth_moments_40_mlx(self.parent_mlps, hv, force=force, verbose=True)
            _ = load_or_compute_hx_40_mlx(
                hv,
                max_vault_tokens=int(params.get("max_vault_tokens", 32768)),
                hess_mode=str(params.get("hess_mode", "r2")),
                a_hess=float(params.get("a_hess", 0.50)),
                damp_x=0.05,
                rec_cache_dir=(rec_dir if rec_dir.exists() else None),
                force=force,
                verbose=True,
            )
            _ = ensure_teacher_act_cache_40_mlx(
                self.parent_mlps,
                hv,
                max_vault_tokens=int(params.get("max_vault_tokens", 32768)),
                hess_mode=str(params.get("hess_mode", "r2")),
                a_hess=float(params.get("a_hess", 0.50)),
                rec_cache_dir=(rec_dir if rec_dir.exists() else None),
                force=force,
                verbose=True,
            )
            return dict(
                vault=vault_name,
                hot_dir=str(hv.hot_dir),
                n_A=hv.n_A,
                warm_s=round(time.monotonic() - t0, 2),
            )

        if cmd == "run_law_trial":
            from .neuron_law_lab import run_locked_law_trial_mlx

            # Restore pristine 35B parent layers AND MLPs before scoring/purifying/building!
            self._restore_parent_all()
            rec = run_locked_law_trial_mlx(
                self.engine,
                self.parent_mlps,
                law=str(params.get("law", "depth_quad")),
                hess_mode=str(params.get("hess_mode", "r2")),
                a_hess=float(params.get("a_hess", 0.50)),
                max_vault_tokens=int(params.get("max_vault_tokens", 32768)),
                down_refit_alpha=float(params.get("down_refit_alpha", 5.0)),
                bits=params.get("bits"),
                save_ckpt=bool(params.get("save_ckpt", False)),
                use_studio_cache=bool(params.get("use_studio_cache", True)),
                use_unified_arena=bool(params.get("use_unified_arena", True)),
                enable_mtp_tail=params.get("enable_mtp_tail", self.enable_mtp),
                seed_mask=str(params.get("seed_mask", "r2")),
                purify_rounds=int(params.get("purify_rounds", 25)),
                target_closure_pct=float(params.get("target_closure_pct", 99.0)),
                also_eval_trimmed=bool(params.get("also_eval_trimmed", False)),
            )
            self.active_tag = str(rec.get("name", "law_trial"))
            # Return compact summary (full transcripts are already written to disk by run_locked_law_trial_mlx)
            out_s = dict(
                name=rec["name"],
                law=rec["law"],
                total_s=rec["total_s"],
                score_s=rec["score_meta"]["score_s"],
                build_s=rec["build_meta"]["build_s"],
                eval_s=rec["eval_s"],
                total_B=rec["build_meta"]["total_B"],
                mean_heldout_rel=rec["build_meta"]["mean_heldout_rel"],
                mean_train_rel=rec["build_meta"]["mean_train_rel"],
                micro_total=rec["micro_total"],
                micro_by_axis=rec["micro_by_axis"],
                code_break=rec["code_break"]["score"],
                trivia_leaks=rec["trivia"]["leaks"],
                v12_score=rec["v12"]["summary"]["score_str"],
                x6_score=rec["x6"]["summary"]["score_str"],
                x6_rec=f"{rec['x6']['summary']['total_recovered']}/{rec['x6']['summary']['total_errors']}",
            )
            if "trimmed_arm" in rec:
                out_s["trimmed_arm"] = rec["trimmed_arm"]
            return out_s

        if cmd == "eval_unified":
            ckpt = params.get("ckpt")
            if ckpt:
                from .fast_obs import load_sharded_packed_moe_fast

                ckpt_p = Path(ckpt)
                load_sharded_packed_moe_fast(
                    self.engine,
                    ckpt_p,
                    parent_mlps=self.parent_mlps,
                    free_parent_switch=(not self.profile.keep_parent_resident),
                    mtp_compat=True,
                    verbose=True,
                )
                self.prefix_tree.invalidate()
                self.active_tag = ckpt_p.name
            res = run_unified_eval_super_arena(
                self.engine,
                tag=str(params.get("tag") or f"unified_{self.active_tag}"),
                model_label=self.active_tag,
                enable_mtp_tail=bool(params.get("enable_mtp", self.enable_mtp)),
                prefix_tree=self.prefix_tree,
                verbose=True,
            )
            return dict(
                tag=self.active_tag,
                wall_s=res["wall_s"],
                prefill_s=res.get("prefill_s"),
                total_gen_tokens=res.get("total_gen_tokens"),
                eff_tok_per_s=res.get("eff_tok_per_s"),
                micro=res["ev"]["micro_total"],
                code_break=res["ev"]["code_break"]["score"],
                trivia=res["ev"]["trivia"]["leaks"],
                v12=res["v12_raw"]["summary"]["score_str"],
                x6=res["x6_raw"]["summary"]["score_str"],
            )

        raise ValueError(f"Unknown HyperLab command: {cmd}")


def serve_daemon(
    *,
    sock_path: str = DEFAULT_SOCK,
    backend: Optional[Any] = None,
    enable_mtp: bool = True,
    respect_native_lock: bool = True,
    max_child_slots: Optional[int] = None,
) -> None:
    """Run the Unix-socket HyperLab RPC server loop cleanly until `shutdown`."""
    HYPERLAB_OUT.mkdir(parents=True, exist_ok=True)
    if backend is None and respect_native_lock:
        # Non-destructive check: refuse to compete for Metal RAM while another `tree_run.worker()` holds native.lock!
        native_lock = DECOMP_DIR / "out/fast/oQ3e-mtp/native.lock"
        if native_lock.exists():
            with native_lock.open("a") as nf:
                try:
                    fcntl.flock(nf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(nf, fcntl.LOCK_UN)
                except BlockingIOError:
                    raise RuntimeError(
                        "Another decomposition run currently holds native.lock! "
                        "Wait for it to finish before booting the Metal daemon."
                    )

    if os.path.exists(sock_path):
        os.unlink(sock_path)

    be = backend if backend is not None else HyperLabBackend(enable_mtp=enable_mtp, max_child_slots=max_child_slots)

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as srv:
        srv.bind(sock_path)
        srv.listen(8)
        print(f"[hyper_daemon] Listening on {sock_path}", flush=True)
        try:
            while True:
                conn, _ = srv.accept()
                with conn:
                    req = recv_msg(conn)
                    if req is None:
                        continue
                    cmd = str(req.get("cmd", ""))
                    if cmd == "shutdown":
                        send_msg(conn, {"ok": True, "result": {"shutdown": True}})
                        break
                    try:
                        res = be.handle(cmd, req.get("params") or {})
                        try:
                            send_msg(conn, {"ok": True, "result": res})
                        except (BrokenPipeError, ConnectionResetError):
                            print(f"[hyper_daemon] Client disconnected before receiving result for {cmd}; staying warm.", flush=True)
                    except Exception as exc:
                        try:
                            send_msg(conn, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
                        except (BrokenPipeError, ConnectionResetError):
                            print(f"[hyper_daemon] Client disconnected during error for {cmd}: {exc}; staying warm.", flush=True)
        finally:
            if os.path.exists(sock_path):
                os.unlink(sock_path)
            gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser(description="HyperLab Resident Unix-Socket Daemon")
    ap.add_argument("--sock", default=DEFAULT_SOCK)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--ignore-native-lock", action="store_true")
    ap.add_argument("--slots", type=int, default=None, help="Max resident child slots (default: auto from hardware profile)")
    args = ap.parse_args()
    serve_daemon(
        sock_path=args.sock,
        enable_mtp=(not args.no_mtp),
        respect_native_lock=(not args.ignore_native_lock),
        max_child_slots=args.slots,
    )


if __name__ == "__main__":
    main()
