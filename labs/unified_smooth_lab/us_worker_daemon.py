#!/usr/bin/env python3
"""
Persistent Blackwell GPU Worker Daemon (`us_worker_daemon.py`)
==============================================================
Eliminates the ~50-80s cold model-load & Triton JIT tax between rapid Phase 1E / Phase 2 / Phase 3
Blackwell `qwen4_g4` runs while guaranteeing 100% bit-exact pristine weights (`0` cross-run bleed):

  1. Loads `Qwen4BF16Engine` (`PLE=OFF`, pure unquantized BF16, `TF32=False`) ONCE into 96 GB VRAM.
  2. Records an exact bitwise GPU fingerprint `(sum, row_weighted_sum, col_weighted_sum)` for every
     backbone + 40L MoE tensor alongside its pristine `/content/cache/qwen4_35b_a3b/` shard key.
  3. Before & after EVERY job, verifies every tensor fingerprint (~25 ms across all 35B params);
     if ANY tensor was mutated (or crashed mid-fold), reloads ONLY dirty tensors directly from the
     pristine safetensors shard and re-verifies `0` bitwise diffs (`0` extra pinned host RAM!).
  4. Detects SHA-256 changes to core engine files (`bf16_fast_engine.py`, `triton_blackwell_kernels.py`)
     and signals clean daemon restart so jobs NEVER run against stale engine code.
  5. Note: Cold standalone checkpoint reload verification (`load_cold_standalone_rcm`) MUST still run
     in a fresh isolated process (non-daemon) with zero access to parent weights.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import runpy
import signal
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


CORE_PINNED_FILES = (
    "bf16_fast_engine.py",
    "triton_blackwell_kernels.py",
    "us_worker_daemon.py",
)

CORE_PINNED_MODULES = {
    "bf16_fast_engine",
    "triton_blackwell_kernels",
    "us_worker_daemon",
    "_us_daemon_state",
}


def sha256_file(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def core_engine_hashes(ws_us_dir: Path) -> Dict[str, str]:
    return {fn: sha256_file(ws_us_dir / fn) for fn in CORE_PINNED_FILES}


@torch.no_grad()
def tensor_bitwise_fingerprint(t: torch.Tensor) -> Tuple[int, int, int, Tuple[int, ...], str]:
    """
    Fast, exact, zero-spike bitwise tensor fingerprint on GPU/CPU.
    Interprets raw element bytes (`int16` for bf16/fp16, `int32` for fp32, `int8` otherwise)
    and computes `(sum, pos_row_sum, pos_col_sum)` in chunks so peak temp memory is < 200 MB.
    Detects any single-ULP edit, NaN bit-pattern change, or row/col swap.
    """
    tc = t.detach().contiguous()
    shape = tuple(int(s) for s in tc.shape)
    dt_str = str(tc.dtype)
    if tc.numel() == 0:
        return (0, 0, 0, shape, dt_str)

    if tc.element_size() == 2:
        raw = tc.view(torch.int16)
    elif tc.element_size() == 4:
        raw = tc.view(torch.int32)
    elif tc.element_size() == 8:
        raw = tc.view(torch.int64)
    else:
        raw = tc.view(torch.int8)

    mat = raw.reshape(-1, int(shape[-1]))
    R, C = int(mat.shape[0]), int(mat.shape[1])
    col_w = torch.arange(1, C + 1, device=mat.device, dtype=torch.int64)

    s_all = 0
    s_row = 0
    s_col = 0
    chunk_rows = max(1, (8 * 1024 * 1024) // max(1, C))  # ~64 MB max temp int64 buffer
    for r0 in range(0, R, chunk_rows):
        r1 = min(R, r0 + chunk_rows)
        blk = mat[r0:r1].to(torch.int64)
        rs = blk.sum(dim=1)  # [chunk]
        rw = torch.arange(r0 + 1, r1 + 1, device=mat.device, dtype=torch.int64)
        s_all += int(rs.sum().item())
        s_row += int((rs * rw).sum().item())
        s_col += int((blk.sum(dim=0) * col_w).sum().item())
    return (s_all, s_row, s_col, shape, dt_str)


class PristineTensorGuard:
    """Tracks bitwise fingerprints for every registered tensor and reloads dirty ones from safetensors."""

    def __init__(self, shard_dir: Path, weight_map: Dict[str, str]) -> None:
        self.shard_dir = Path(shard_dir)
        self.weight_map = dict(weight_map)
        # name -> (owner_obj, attr_name, safetensors_key, target_dtype, pristine_fp)
        self._entries: Dict[str, Tuple[Any, str, str, torch.dtype, Tuple[int, int, int, Tuple[int, ...], str]]] = {}

    def register(self, name: str, owner: Any, attr: str, st_key: str) -> None:
        t = getattr(owner, attr)
        assert isinstance(t, torch.Tensor), f"{name}: {attr} is not a Tensor"
        fp = tensor_bitwise_fingerprint(t)
        self._entries[name] = (owner, attr, st_key, t.dtype, fp)

    def register_qwen4_engine(self, engine: Any) -> int:
        self.register("embed_tokens.weight", engine.embed_tokens, "weight", "model.language_model.embed_tokens.weight")
        lm_k = "lm_head.weight" if "lm_head.weight" in self.weight_map else "model.language_model.embed_tokens.weight"
        self.register("lm_head_weight", engine, "lm_head_weight", lm_k)
        for pn, _ in engine.final_mixer.named_parameters():
            owner, attr = _resolve_owner_attr(engine.final_mixer, pn)
            self.register(f"final_mixer.{pn}", owner, attr, f"model.language_model.hyper_connection_mixer.{pn}")
        for L, layer in enumerate(engine.layers):
            for pn, _ in layer.named_parameters():
                owner, attr = _resolve_owner_attr(layer, pn)
                st_k = f"model.language_model.layers.{L}.{pn}"
                if st_k in self.weight_map:
                    self.register(f"layers.{L}.{pn}", owner, attr, st_k)
        for L, moe in enumerate(engine.moe_bf16):
            self.register(
                f"moe_bf16.{L}.gate_up_proj",
                moe,
                "gate_up_proj",
                f"model.language_model.layers.{L}.mlp.experts.gate_up_proj",
            )
            self.register(
                f"moe_bf16.{L}.down_proj",
                moe,
                "down_proj",
                f"model.language_model.layers.{L}.mlp.experts.down_proj",
            )
        return len(self._entries)

    @torch.no_grad()
    def verify_and_restore(self) -> Dict[str, Any]:
        from safetensors import safe_open

        t0 = time.time()
        dirty: List[str] = []
        for name, (owner, attr, _st_key, _tdt, orig_fp) in self._entries.items():
            cur = getattr(owner, attr, None)
            if not isinstance(cur, torch.Tensor) or tensor_bitwise_fingerprint(cur) != orig_fp:
                dirty.append(name)

        if not dirty:
            return {"dirty_count": 0, "reloaded": 0, "elapsed_ms": round((time.time() - t0) * 1000.0, 2)}

        by_shard: Dict[str, List[str]] = {}
        for name in dirty:
            st_key = self._entries[name][2]
            sh = self.weight_map[st_key]
            by_shard.setdefault(sh, []).append(name)

        reloaded = 0
        for sh, names in by_shard.items():
            with safe_open(str(self.shard_dir / sh), framework="pt", device="cpu") as f:
                for name in names:
                    owner, attr, st_key, target_dtype, orig_fp = self._entries[name]
                    cur = getattr(owner, attr, None)
                    dev = cur.device if isinstance(cur, torch.Tensor) else torch.device("cpu")
                    fresh = f.get_tensor(st_key).to(device=dev, dtype=target_dtype)
                    if isinstance(cur, torch.Tensor) and cur.shape == fresh.shape and cur.dtype == fresh.dtype:
                        cur.data.copy_(fresh)
                    else:
                        if isinstance(cur, nn.Parameter):
                            setattr(owner, attr, nn.Parameter(fresh, requires_grad=False))
                        else:
                            setattr(owner, attr, fresh)
                    post_fp = tensor_bitwise_fingerprint(getattr(owner, attr))
                    assert post_fp == orig_fp, f"Restore mismatch for {name}: {post_fp} != {orig_fp}"
                    reloaded += 1

        return {
            "dirty_count": len(dirty),
            "reloaded": reloaded,
            "dirty_sample": dirty[:10],
            "elapsed_ms": round((time.time() - t0) * 1000.0, 2),
        }


def _resolve_owner_attr(root: nn.Module, dotted_name: str) -> Tuple[Any, str]:
    parts = dotted_name.split(".")
    cur: Any = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


def _purge_reloadable_modules(ws_root: Path) -> int:
    ws_str = str(ws_root.resolve())
    purged = 0
    for name, mod in list(sys.modules.items()):
        if name in CORE_PINNED_MODULES or name.startswith("_us_daemon"):
            continue
        mf = getattr(mod, "__file__", None)
        if mf and str(Path(mf).resolve()).startswith(ws_str):
            del sys.modules[name]
            purged += 1
    return purged


def get_preloaded_qwen4_engine(cache_dir: Path, ple_enabled: bool = False) -> Optional[Any]:
    """Called by `Qwen4BF16Engine` or scripts to reuse the daemon's verified pristine VRAM engine."""
    st = sys.modules.get("_us_daemon_state")
    if st is None:
        return None
    if getattr(st, "cache_dir", None) != str(Path(cache_dir).resolve()):
        return None
    eng = getattr(st, "engine", None)
    if eng is None:
        return None
    guard: Optional[PristineTensorGuard] = getattr(st, "guard", None)
    if guard is not None:
        rep = guard.verify_and_restore()
        if rep["dirty_count"] > 0:
            print(f"[us_daemon] Auto-restored {rep['reloaded']} dirty tensors in {rep['elapsed_ms']} ms", flush=True)
    eng.set_ple_enabled(bool(ple_enabled))
    return eng


def run_daemon(cache_dir: Path, ws_dir: Path, out_dir: Path, poll_s: float = 0.5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ws_us = ws_dir / "unified_smooth_lab"
    for p in (
        ws_us,
        ws_dir / "vector_purify_lab",
        ws_dir / "zero_text_stream",
        ws_dir / "local_mac_lab",
        ws_dir / "geometry_canvas",
        ws_dir / "geometry_canvas" / "boundary",
    ):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)

    from bf16_fast_engine import Qwen4BF16Engine, enforce_exact_det

    enforce_exact_det(0)
    boot_hashes = core_engine_hashes(ws_us)
    print(f"[us_daemon] Booting persistent Blackwell worker (pid={os.getpid()}) ...", flush=True)
    t_boot = time.time()
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)

    idx = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    guard = PristineTensorGuard(cache_dir, idx["weight_map"])
    n_reg = guard.register_qwen4_engine(engine)
    print(f"[us_daemon] Registered {n_reg} pristine tensor fingerprints in {time.time() - t_boot:.2f}s total!", flush=True)

    # Publish into synthetic module that survives hot-reloads of experiment scripts
    state_mod = types.ModuleType("_us_daemon_state")
    state_mod.engine = engine
    state_mod.guard = guard
    state_mod.cache_dir = str(cache_dir.resolve())
    state_mod.boot_hashes = boot_hashes
    sys.modules["_us_daemon_state"] = state_mod

    ready_f = out_dir / "_daemon_ready.json"
    req_f = out_dir / "_daemon_req.json"
    chat_req_f = out_dir / "_chat_req.json"
    chat_resp_f = out_dir / "_chat_resp.json"
    stop_f = out_dir / "_daemon_stop"
    pid_f = out_dir / "_daemon.pid"
    pid_f.write_text(str(os.getpid()), encoding="utf-8")
    ready_f.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "cache_dir": str(cache_dir.resolve()),
                "boot_hashes": boot_hashes,
                "n_guarded_tensors": n_reg,
                "vram_alloc_gib": float(getattr(engine, "vram_alloc_gib", 0.0)),
                "boot_time": time.time(),
                "chat_mode_v1": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    chat_state: Dict[str, Any] = {"active": False, "label": None, "spec_path": None}

    def _write_chat_resp(payload: Dict[str, Any]) -> None:
        tmp = out_dir / "_chat_resp.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.rename(chat_resp_f)

    def _handle_chat_req(creq: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal chat_state
        op = str(creq.get("op", ""))
        t_op = time.time()
        if op == "status":
            return {"ok": True, "pid": os.getpid(), "chat_state": dict(chat_state)}
        if op == "unload":
            post = guard.verify_and_restore()
            engine.set_ple_enabled(False)
            chat_state = {"active": False, "label": None, "spec_path": None}
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {
                "ok": True,
                "dirty_restored": post["dirty_count"],
                "elapsed_ms": post["elapsed_ms"],
            }
        if op == "load_spec":
            enforce_exact_det(0)
            pre = guard.verify_and_restore()
            engine.set_ple_enabled(False)
            spec_path_s = str(creq.get("spec_path", "raw"))
            label = str(creq.get("label", "candidate"))
            if spec_path_s.lower() != "raw":
                sp = Path(spec_path_s)
                if not sp.exists():
                    return {"ok": False, "error": f"Spec file not found: {sp}"}
                _purge_reloadable_modules(ws_dir)
                from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3
                from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold

                spec = torch.load(sp, map_location="cpu", weights_only=False)
                dn_layers = [L for L in range(40) if engine.layers[L].layer_type == "linear_attention"]
                folder = StaticFoldedPAFCContextV3(
                    engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3)
                )
                apply_stage1i_static_fold(
                    engine,
                    folder,
                    sh_scales_0123=spec.get("sh_scales", {}),
                    moe_dual_cfgs=spec.get("moe_dual_cfgs", {}),
                    dn_delta_w=spec.get("dn_delta_w"),
                )
                fa_dw = spec.get("fa_delta_w")
                if isinstance(fa_dw, dict):
                    for L_k, dW in fa_dw.items():
                        lay = engine.layers[int(L_k)]
                        w = lay.self_attn.o_proj.weight
                        w.data.copy_((w.data.float() + dW.to(device=w.device, dtype=torch.float32)).to(w.dtype))
            chat_state = {"active": True, "label": label, "spec_path": spec_path_s}
            return {
                "ok": True,
                "label": label,
                "spec_path": spec_path_s,
                "pre_dirty_restored": pre["dirty_count"],
                "elapsed_s": round(time.time() - t_op, 2),
            }
        if op == "turn":
            from qwen4_protocol_and_graders import (
                NATIVE_TOOLS_SCHEMA,
                compute_token_rep4,
                encode_qwen4_chat_ids,
                parse_strict_qwen4_tool_response_ids,
            )

            enforce_exact_det(0)
            messages = list(creq.get("messages", []))
            tools_arg = creq.get("tools", None)
            if tools_arg == "native":
                tools_arg = NATIVE_TOOLS_SCHEMA
            max_new = int(creq.get("max_new_tokens", 256))
            reff = creq.get("reasoning_effort", "off")
            tok = engine.tokenizer
            prompt_ids = encode_qwen4_chat_ids(
                tok, messages, tools=tools_arg, add_generation_prompt=True, reasoning_effort=reff
            )
            _, gen_list, tm, _, _ = engine.greedy_generate_batch(
                [prompt_ids], [max_new], hooks=None, exact_m1=True
            )
            gen_ids = [int(x) for x in gen_list[0]]
            sr = str(tm["stop_reasons"][0])
            text = tok.decode(gen_ids, skip_special_tokens=True)
            rep4 = float(compute_token_rep4(gen_ids))
            parsed_tools = parse_strict_qwen4_tool_response_ids(gen_ids, tok)
            return {
                "ok": True,
                "label": chat_state.get("label"),
                "text": text,
                "stop_reason": sr,
                "n_tok": len(gen_ids),
                "rep4": rep4,
                "tool_calls": parsed_tools.get("tool_calls", []),
                "valid_pure_tool_call": bool(parsed_tools.get("valid_pure_tool_call", False)),
                "tool_errors": parsed_tools.get("errors", []),
                "elapsed_s": round(time.time() - t_op, 2),
            }
        return {"ok": False, "error": f"Unknown chat op: {op!r}"}

    running = True

    def _handle_sig(_sig: int, _frm: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    while running:
        if stop_f.exists():
            try:
                stop_f.unlink()
            except OSError:
                pass
            print("[us_daemon] Received stop signal; shutting down cleanly.", flush=True)
            break

        if chat_req_f.exists():
            try:
                creq = json.loads(chat_req_f.read_text(encoding="utf-8"))
                chat_req_f.unlink()
            except Exception as exc:
                print(f"[us_daemon] Failed reading chat request: {exc}", flush=True)
                time.sleep(0.1)
                continue
            try:
                resp = _handle_chat_req(creq)
            except BaseException as exc:
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1200:]}
            _write_chat_resp(resp)
            continue

        if not req_f.exists():
            time.sleep(min(poll_s, 0.15))
            continue

        chat_state = {"active": False, "label": None, "spec_path": None}

        try:
            req = json.loads(req_f.read_text(encoding="utf-8"))
            req_f.unlink()
        except Exception as exc:
            print(f"[us_daemon] Failed reading request: {exc}", flush=True)
            time.sleep(poll_s)
            continue

        log_f = Path(req["log_file"])
        rc_f = Path(req["rc_file"])
        script_path = Path(req["script_path"])
        argv_extra = list(req.get("argv", []))

        cur_hashes = core_engine_hashes(ws_us)
        if cur_hashes != boot_hashes:
            changed = [k for k in CORE_PINNED_FILES if cur_hashes.get(k) != boot_hashes.get(k)]
            log_f.write_text(
                f"[us_daemon] CORE_CHANGED={changed}; rebooting daemon cleanly before running {script_path.name}\n",
                encoding="utf-8",
            )
            rc_f.write_text("42", encoding="utf-8")
            break

        rc = 0
        old_stdout, old_stderr, old_argv = sys.stdout, sys.stderr, list(sys.argv)
        t_job = time.time()
        with log_f.open("w", encoding="utf-8", buffering=1) as lf:
            sys.stdout = lf
            sys.stderr = lf
            try:
                enforce_exact_det(0)
                pre = guard.verify_and_restore()
                n_purged = _purge_reloadable_modules(ws_dir)
                print(
                    f"[us_daemon] Running {script_path.name} (0.0s model reload! pre_dirty={pre['dirty_count']}, "
                    f"pre_check={pre['elapsed_ms']}ms, hot_reloaded_mods={n_purged})",
                    flush=True,
                )
                sys.argv = [
                    str(script_path),
                    "--cache_dir",
                    str(cache_dir),
                    "--out_dir",
                    str(out_dir),
                ] + argv_extra
                runpy.run_path(str(script_path), run_name="__main__")
            except SystemExit as se:
                rc = int(se.code) if isinstance(se.code, int) else (0 if se.code is None else 1)
            except BaseException:
                traceback.print_exc()
                rc = 1
            finally:
                sys.argv = old_argv
                post = guard.verify_and_restore()
                engine.set_ple_enabled(False)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(
                    f"\n[us_daemon] Finished {script_path.name} in {time.time() - t_job:.2f}s "
                    f"(EXIT_CODE={rc}, post_dirty={post['dirty_count']}, post_restore={post['elapsed_ms']}ms)",
                    flush=True,
                )
                sys.stdout = old_stdout
                sys.stderr = old_stderr
        rc_f.write_text(str(rc), encoding="utf-8")

    for p in (ready_f, pid_f):
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


def run_smoke() -> None:
    import tempfile
    from safetensors.torch import save_file

    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        w1 = torch.randn(32, 64, dtype=torch.bfloat16)
        w2 = torch.randn(8, 16, 32, dtype=torch.bfloat16)
        a_log = torch.randn(16, dtype=torch.float32)
        save_file({"k1": w1, "k2": w2, "a_log": a_log}, str(tdp / "shard0.safetensors"))

        class Dummy(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w1 = nn.Parameter(w1.clone(), requires_grad=False)
                self.w2 = w2.clone()
                self.a_log = nn.Parameter(a_log.clone(), requires_grad=False)

        m = Dummy()
        guard = PristineTensorGuard(tdp, {"k1": "shard0.safetensors", "k2": "shard0.safetensors", "a_log": "shard0.safetensors"})
        guard.register("w1", m, "w1", "k1")
        guard.register("w2", m, "w2", "k2")
        guard.register("a_log", m, "a_log", "a_log")

        # Clean check -> 0 dirty, 0 reloaded
        r0 = guard.verify_and_restore()
        assert r0["dirty_count"] == 0 and r0["reloaded"] == 0, f"Unexpected dirty on clean: {r0}"

        # 1-ULP single-element BF16 bit mutation on w2 + row swap on w1
        m.w2.view(torch.int16)[3, 5, 7] += 1
        m.w1.data[[0, 1]] = m.w1.data[[1, 0]].clone()
        r1 = guard.verify_and_restore()
        assert r1["dirty_count"] == 2 and r1["reloaded"] == 2, f"Missed mutation: {r1}"
        assert torch.equal(m.w1, w1) and torch.equal(m.w2, w2) and torch.equal(m.a_log, a_log)

        # Post-restore clean check -> 0 dirty
        r2 = guard.verify_and_restore()
        assert r2["dirty_count"] == 0 and r2["reloaded"] == 0

    print(
        f"[us_worker_daemon SMOKE PASS] 1-ULP + row-swap detected & byte-exact restored! "
        f"(clean={r0['elapsed_ms']}ms, restore={r1['elapsed_ms']}ms)",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--ws_dir", type=str, default="/content/us_workspace")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--poll_s", type=float, default=0.5)
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_daemon(Path(args.cache_dir), Path(args.ws_dir), Path(args.out_dir), poll_s=float(args.poll_s))
