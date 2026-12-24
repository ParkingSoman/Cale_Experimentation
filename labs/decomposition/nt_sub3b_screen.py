"""Rapid Physics Screen for Extreme Pure Deletion (`97% <3B`, `94% <5B`, `85% <8B`).

Tests TWO zero-folding, zero-smearing fixes cleanly head-to-head against Pure Deletion:
  1. Dead-Expert Router Masking (`-1e9` logit on experts with 0 kept channels so top-8
     never wastes slots on unplugged empty sockets).
  2. Pure 1-Scalar Amplitude Restoration (`alpha_e` per live expert, split-half certified
     on the cached `philo4` dye snapshot, clamped to [1.0, 2.5] — ZERO cross-neuron folding,
     ZERO direction change, ONLY restores signal volume against untouched `shared_expert`!).

Runs both fast probe screening AND live Topia G4/G6 execution for any winning arm.
"""

import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from tree_run import worker, save, load
from rung_capture import D
from rung_delete import delete as delete_writes
from nt_pack import pack_aligned
from nt_fast_engine import (
    fast_resident,
    fast_ram_guard,
    probe_fast,
    ensure_ref_probs,
    unpack_int8_g64,
    _dequant_experts,
    run_work_fast,
    FAST_OUT,
    SNAP_ROOT,
)

IMP_OUT = FAST_OUT / "importance"
SCREEN_OUT = FAST_OUT / "sub3b_screen"


class MaskedGate(nn.Module):
    """Wraps `b.mlp.gate` to mask dead (0-channel) experts with -1e9 before top-8."""

    def __init__(self, orig_gate, dead_mask):
        super().__init__()
        self.orig = orig_gate
        self._bias = mx.where(mx.array(dead_mask), -1e9, 0.0).astype(mx.float32)

    def __call__(self, x):
        return self.orig(x) + self._bias.astype(x.dtype)


def _compute_scalar_gains_layer(sw, mask_i, x_gpu, ix_np, w_np, split_A_tok, max_alpha=2.5):
    """Split-half certified 1-scalar volume restoration per live expert (ZERO direction change!)."""
    n_exp = len(mask_i)
    alphas = np.ones(n_exp, dtype=np.float32)
    keep_counts = (~mask_i).sum(axis=1)
    drop_counts = mask_i.sum(axis=1)

    flat_ix = ix_np.astype(np.int32).ravel()
    w_flat = w_np.astype(np.float32).ravel()
    valid = np.flatnonzero(w_flat > 0.0).astype(np.int32)
    v_ix = flat_ix[valid]
    v_tok = valid >> 3
    v_w = w_flat[valid]
    v_isA = split_A_tok[v_tok]

    ord_all = np.argsort(v_ix, kind="stable")
    sp = np.cumsum(np.bincount(v_ix, minlength=n_exp))[:-1]
    tok_by_e = np.split(v_tok[ord_all], sp)
    w_by_e = np.split(v_w[ord_all], sp)
    isA_by_e = np.split(v_isA[ord_all], sp)

    # Batch dequantize live experts in chunks of 32 for speed (<0.25s/layer)
    live_es = [e for e in range(n_exp) if keep_counts[e] > 0 and drop_counts[e] > 0 and len(tok_by_e[e]) >= 4]
    n_acc = 0
    for lo in range(0, len(live_es), 32):
        chunk = live_es[lo : lo + 32]
        g_c, u_c, d_c = _dequant_experts(sw, chunk)
        mx.eval(g_c, u_c, d_c)
        for j, ex in enumerate(chunk):
            toks = tok_by_e[ex]
            ws = w_by_e[ex]
            isA = isA_by_e[ex]
            if isA.sum() < 2 or (~isA).sum() < 2:
                continue
            x_e = x_gpu[mx.array(toks, dtype=mx.int32)].astype(mx.float32)
            # Full 512-ch SwiGLU activation
            g = x_e @ g_c[j].T
            z = g * mx.sigmoid(g) * (x_e @ u_c[j].T)  # (T_e, 512)
            d_w = d_c[j]  # (512, D)
            y_orig = z @ d_w  # (T_e, D)
            keep_m = mx.array((~mask_i[ex]).astype(np.float32))[None, :]
            y_kept = (z * keep_m) @ d_w  # (T_e, D)

            w2 = mx.array((ws * ws)[:, None], dtype=mx.float32)
            mA = mx.array(isA[:, None].astype(np.float32))
            mB = 1.0 - mA

            numA = mx.sum(w2 * mA * y_orig * y_kept)
            denA = mx.sum(w2 * mA * y_kept * y_kept)
            numB = mx.sum(w2 * mB * y_orig * y_kept)
            denB = mx.sum(w2 * mB * y_kept * y_kept)
            mx.eval(numA, denA, numB, denB)

            dA, nA = float(denA.item()), float(numA.item())
            dB, nB = float(denB.item()), float(numB.item())
            if dA <= 1e-12 or dB <= 1e-12 or nA <= dA:
                continue
            a_cand = min(max_alpha, max(1.0, nA / dA))
            # Split-half certification on Half B: ||y_orig - a*y_kept||^2 < ||y_orig - y_kept||^2
            # <=> (a^2 - 1)*denB - 2*(a - 1)*numB < 0
            delta_B = (a_cand * a_cand - 1.0) * dB - 2.0 * (a_cand - 1.0) * nB
            if delta_B < -1e-6 * dB:
                alphas[ex] = float(a_cand)
                n_acc += 1
        del g_c, u_c, d_c
    return alphas, n_acc


def build_clean_model(mask, *, router_mask=False, scalar_gain=False, snap_tag="philo4_n112_T256", bits=6, tile=64):
    t0 = time.monotonic()
    e = fast_resident()
    sdir = SNAP_ROOT / snap_tag if scalar_gain else None
    n_dead_total = 0
    n_scaled_total = 0
    alpha_means = []

    for i, b in enumerate(e.model.model.layers):
        fast_ram_guard()
        sw = b.mlp.switch_mlp
        writes, _, _ = delete_writes(sw, mask[i])
        dead = mask[i].all(axis=1)  # (256,) True where all 512 channels dropped
        n_dead_total += int(dead.sum())

        if scalar_gain:
            with np.load(sdir / f"L{i}.npz") as sn:
                x_gpu = unpack_int8_g64(mx.array(sn["x_q"]), mx.array(sn["x_s"]))
                ix_np = sn["ix"].astype(np.int32)
                w_np = sn["w"].astype(np.float32)
                rms_np = sn["rms_h"].astype(np.float32)
            n_tok_all = int(x_gpu.shape[0])
            T = 256
            n_tr = n_tok_all // T
            split_A_tok = np.repeat((np.arange(n_tr) % 2 == 0), T)
            w_eff = w_np / np.maximum(rms_np[:, None], 1e-4)
            alphas, n_acc = _compute_scalar_gains_layer(
                sw, mask[i], x_gpu, ix_np, w_eff, split_A_tok
            )
            n_scaled_total += n_acc
            if n_acc > 0:
                alpha_means.append(float(alphas[alphas > 1.0].mean()))
            counts = (~mask[i]).sum(axis=1)
            writes = writes * np.repeat(alphas, counts)[:, None]
            del x_gpu

        b.mlp["switch_mlp"] = pack_aligned(sw, mask[i], writes, bias=None, bits=bits, tile=tile)
        if router_mask and dead.any() and (~dead).sum() >= 8:
            b.mlp["gate"] = MaskedGate(b.mlp.gate, dead)
        del sw, writes

    gc.collect()
    mx.clear_cache()
    info = dict(
        router_mask=router_mask,
        scalar_gain=scalar_gain,
        dead_experts=n_dead_total,
        scaled_experts=n_scaled_total,
        mean_alpha=round(float(np.mean(alpha_means)), 3) if alpha_means else 1.0,
        build_s=round(time.monotonic() - t0, 2),
    )
    return e, info


def run_screen(masks):
    SCREEN_OUT.mkdir(parents=True, exist_ok=True)
    rec_p = SCREEN_OUT / "screen_results.json"
    rec = load(rec_p) if rec_p.exists() else {}
    ref = ensure_ref_probs()

    arms = [
        ("pure_del", False, False),
        ("rmask", True, False),
        ("sgain", False, True),
        ("rmask+sgain", True, True),
    ]
    print(f"\n{'Mask':<22} {'Arm':<13} {'KL':>8} {'NLL':>7} {'Hits':>7} {'DeadE':>6} {'ScE':>5} {'aMean':>5} {'Build':>6}", flush=True)
    print("-" * 88, flush=True)

    for mname in masks:
        mp = IMP_OUT / f"{mname}.npz"
        mask = np.load(mp)["drop"].astype(bool)
        for arm_name, rmask, sgain in arms:
            e, info = build_clean_model(mask, router_mask=rmask, scalar_gain=sgain)
            pr = probe_fast(e, ref)
            key = f"{mname}__{arm_name}"
            rec[key] = dict(probe=pr, info=info)
            save(rec_p, rec)
            print(
                f"{mname:<22} {arm_name:<13} {pr['kl']:8.5f} {pr['nll']:7.4f} "
                f"{pr['hits']:3d}/{pr['total']:<3d} {info['dead_experts']:6d} "
                f"{info['scaled_experts']:5d} {info['mean_alpha']:5.2f} {info['build_s']:5.1f}s",
                flush=True,
            )
            del e
            gc.collect()
            mx.clear_cache()


def run_work_one(mname, rmask, sgain, tasks, seed, cap):
    SCREEN_OUT.mkdir(parents=True, exist_ok=True)
    mp = IMP_OUT / f"{mname}.npz"
    mask = np.load(mp)["drop"].astype(bool)
    ref = ensure_ref_probs()
    arm_tag = ("rmask_" if rmask else "") + ("sgain" if sgain else "del")
    print(f"\n=== WORK: {mname} [{arm_tag}] tasks={tasks} seed={seed} ===", flush=True)
    e, info = build_clean_model(mask, router_mask=rmask, scalar_gain=sgain)
    pr = probe_fast(e, ref)
    print(f"  Probe: KL={pr['kl']:.5f} NLL={pr['nll']:.4f} hits={pr['hits']}/{pr['total']} info={info}", flush=True)
    dest = SCREEN_OUT / f"{mname}__{arm_tag}__s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "build_info.json", dict(probe=pr, info=info))
    run_work_fast(e, dest, tasks=tasks, seed=seed, cap=cap)
    del e
    gc.collect()
    mx.clear_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["screen", "work"])
    p.add_argument("--masks", nargs="+", default=["nt_philo4_union4_97", "nt_philo4_union4_94", "nt_philo4_union4_85"])
    p.add_argument("--mask", default="nt_philo4_union4_97")
    p.add_argument("--rmask", action="store_true")
    p.add_argument("--sgain", action="store_true")
    p.add_argument("--tasks", type=int, nargs="+", default=[4])
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--cap", type=int, default=16384)
    args = p.parse_args()
    with worker():
        if args.cmd == "screen":
            run_screen(args.masks)
        else:
            run_work_one(args.mask, args.rmask, args.sgain, args.tasks, args.seed, args.cap)


if __name__ == "__main__":
    main()
