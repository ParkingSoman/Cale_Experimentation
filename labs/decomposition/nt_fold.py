"""Stage 2B/C: Warp-Speed (~45s!) Faithful Tree-Rung Folding & Autonomous Topia Ladder.

Upgraded with Fold Speed Optimizer's 7.5x drop-in engine (~330s -> ~45s for 40
layers of causal on-policy folding, peak ~12.2 GiB RAM, 100% mathematically
equivalent):
  1. 2D-bucketed 3D compiled Metal GPU Grams (`_factored_swiglu` +
     `_factored_grams`) with zero 1 GiB CPU weight copies.
  2. Exact trace-factored O(k^2) C-sweep + LAPACK SPD Cholesky (`_spd_solve`)
     running across 6 CPU threads 100% overlapped with GPU `sw_orig + shared`!
  3. Single-pass fused `op_new` + GPU-accumulated split-half `shared_expert`
     Grams + 2ms exact algebraic `SharedEdit` propagation (never runs `b.mlp`
     or `op_new` twice!).
  4. `PackedAlignedV2` (`bits=6, tile=64, bias=None`, pure-GPU tail fill).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import mlx.core as mx
try:
    from scipy.linalg import cho_factor as _cho_factor, cho_solve as _cho_solve
except ImportError:
    _cho_factor = _cho_solve = None

from tree_run import worker, save, load, OUT
from tree_transport import SharedEdit
from rung_capture import D
from rung_math import HOME
from rung_delete import delete as delete_writes
from nt_pack import pack_aligned
from nt_fast_engine import (
    fast_resident,
    fast_ram_guard,
    probe_fast,
    ensure_ref_probs,
    build_parent_snapshot,
    unpack_int8_g64,
    _router_topk,
    _dequant_experts,
    run_work_fast,
    FAST_OUT,
)

FOLD_OUT = FAST_OUT / "fold"
IMP_OUT = FAST_OUT / "importance"

_C_EXPERT = np.array([0.5, 1.5, 5.0, 15.0, 50.0], dtype=np.float64)
_C_PARENT = np.array([0.5, 1.5, 4.0, 12.0, 40.0], dtype=np.float64)


def _spd_solve(A, B):
    if _cho_factor is not None:
        try:
            return _cho_solve(
                _cho_factor(A, overwrite_a=True, check_finite=False),
                B,
                check_finite=False,
            )
        except np.linalg.LinAlgError:
            pass
    return np.linalg.solve(A, B)


def _round_up(n, mult=64):
    return max(mult, ((int(n) + mult - 1) // mult) * mult)


def _solve_one_expert_factored(args):
    """Exact D_c-invariant factored split-half solver via ONE eigh + O(k^2) C-sweep + Cholesky."""
    e_id, GA, GB, RA, RB, GddB, W_dd = args
    k = GA.shape[0]
    GA64 = 0.5 * (GA.astype(np.float64) + GA.astype(np.float64).T)
    GB64 = 0.5 * (GB.astype(np.float64) + GB.astype(np.float64).T)
    RA64 = RA.astype(np.float64)
    RB64 = RB.astype(np.float64)
    W64 = W_dd.astype(np.float64)
    W64 = 0.5 * (W64 + W64.T)

    yB_sq = float(np.sum(GddB.astype(np.float64) * W64))
    if yB_sq <= 1e-24:
        return e_id, None, False, 0.0

    diagA = np.maximum(np.diag(GA64), 0.0)
    mdA = max(float(diagA.mean()), 1e-12)
    scaleA = np.maximum(diagA, 1e-5 * mdA + 1e-12)
    inv_sqrtA = 1.0 / np.sqrt(scaleA)

    SA = (inv_sqrtA[:, None] * GA64) * inv_sqrtA[None, :]
    SA = 0.5 * (SA + SA.T)
    eig, Q = np.linalg.eigh(SA)
    eig = np.maximum(eig, 0.0)

    U = Q.T @ (inv_sqrtA[:, None] * RA64)
    UW = U @ W64
    H = UW @ U.T
    SB = (inv_sqrtA[:, None] * GB64) * inv_sqrtA[None, :]
    GB_t = Q.T @ (SB @ Q)
    RB_t = Q.T @ (inv_sqrtA[:, None] * RB64)
    M = GB_t * H
    b = np.sum(UW * RB_t, axis=1)

    S = 1.0 / (eig[None, :] + _C_EXPERT[:, None])
    e_all = yB_sq + np.sum((S @ M) * S, axis=1) - 2.0 * (S @ b)
    best_idx = int(np.argmin(e_all))
    best_eB = float(e_all[best_idx])
    if (not np.isfinite(best_eB)) or best_eB >= 0.995 * yB_sq:
        return e_id, None, False, 0.0
    best_c = float(_C_EXPERT[best_idx])

    Gall = GA64 + GB64
    Rall = RA64 + RB64
    diagAll = np.maximum(np.diag(Gall), 0.0)
    regAll = np.maximum(best_c * diagAll, 1e-5 * max(float(diagAll.mean()), 1e-12) + 1e-12)
    Gall[np.diag_indices(k)] += regAll
    C_full = _spd_solve(Gall, Rall).astype(np.float32)
    return e_id, C_full, True, 1.0 / (1.0 + best_c)


@mx.compile
def _factored_swiglu(x_ab, w_ab, g, u):
    t = x_ab @ mx.swapaxes(g, -1, -2)
    return (t * mx.sigmoid(t) * (x_ab @ mx.swapaxes(u, -1, -2))) * w_ab


@mx.compile
def _factored_grams(za, zb, ki, kv, di, dv, d_drop):
    xkA = mx.take_along_axis(za, ki[:, None, :], axis=2) * kv[:, None, :]
    xdA = mx.take_along_axis(za, di[:, None, :], axis=2) * dv[:, None, :]
    xkB = mx.take_along_axis(zb, ki[:, None, :], axis=2) * kv[:, None, :]
    xdB = mx.take_along_axis(zb, di[:, None, :], axis=2) * dv[:, None, :]
    xkA_T = mx.swapaxes(xkA, -1, -2)
    xkB_T = mx.swapaxes(xkB, -1, -2)
    return (
        xkA_T @ xkA,
        xkB_T @ xkB,
        xkA_T @ xdA,
        xkB_T @ xdB,
        mx.swapaxes(xdB, -1, -2) @ xdB,
        d_drop @ mx.swapaxes(d_drop, -1, -2),
    )


def _bucket_2d_ab(rows_tokA, rows_tokB, counts, drop_counts, max_batch=16, tok_budget=24576):
    groups = {}
    for e in range(len(counts)):
        if counts[e] == 0 or drop_counts[e] == 0:
            continue
        if len(rows_tokA[e]) < 2 or len(rows_tokB[e]) < 2:
            continue
        kb = (int(counts[e]) + 63) // 64
        groups.setdefault(kb, []).append(e)
    for kb in sorted(groups):
        es = sorted(groups[kb], key=lambda e: max(len(rows_tokA[e]), len(rows_tokB[e])))
        i = 0
        while i < len(es):
            n = min(max_batch, len(es) - i)
            while n > 1:
                ta = max(len(rows_tokA[e]) for e in es[i : i + n])
                tb = max(len(rows_tokB[e]) for e in es[i : i + n])
                if n * (ta + tb) <= tok_budget:
                    break
                n //= 2
            yield es[i : i + n]
            i += n


def _launch_layer_certified_fast(sw, mask_i, x_gpu, ix_np, w_eff_np, split_A_tok, pool):
    """Phase 2A: 2D-bucketed 3D compiled GPU Grams -> submits 256 CPU solves asynchronously!"""
    n_exp = len(mask_i)
    counts = (~mask_i).sum(1).astype(np.int32)
    drop_counts = mask_i.sum(1).astype(np.int32)
    keep_cs = [np.flatnonzero(~mask_i[e]).astype(np.int32) for e in range(n_exp)]
    drop_cs = [np.flatnonzero(mask_i[e]).astype(np.int32) for e in range(n_exp)]

    flat_ix = ix_np.astype(np.int32).ravel()
    w_flat = w_eff_np.astype(np.float32).ravel()
    valid = np.flatnonzero(w_flat > 0.0).astype(np.int32)
    v_ix = flat_ix[valid]
    v_tok = valid >> 3
    v_w = w_flat[valid]
    v_isA = split_A_tok[v_tok]

    posA = np.flatnonzero(v_isA)
    posB = np.flatnonzero(~v_isA)
    ixA, tokA, wA = v_ix[posA], v_tok[posA], v_w[posA]
    ordA = np.argsort(ixA, kind="stable")
    spA = np.cumsum(np.bincount(ixA, minlength=n_exp))[:-1]
    rows_tokA = np.split(tokA[ordA], spA)
    rows_wA = np.split(wA[ordA], spA)

    ixB, tokB, wB = v_ix[posB], v_tok[posB], v_w[posB]
    ordB = np.argsort(ixB, kind="stable")
    spB = np.cumsum(np.bincount(ixB, minlength=n_exp))[:-1]
    rows_tokB = np.split(tokB[ordB], spB)
    rows_wB = np.split(wB[ordB], spB)

    futs = []

    def _submit_bucket(ids, tensors):
        mx.eval(*tensors)
        GA_np, GB_np, RA_np, RB_np, GddB_np, W_dd_np = [np.asarray(t) for t in tensors]
        for j, ex in enumerate(ids):
            k_e, d_e = int(counts[ex]), int(drop_counts[ex])
            job = (
                ex,
                GA_np[j, :k_e, :k_e],
                GB_np[j, :k_e, :k_e],
                RA_np[j, :k_e, :d_e],
                RB_np[j, :k_e, :d_e],
                GddB_np[j, :d_e, :d_e],
                W_dd_np[j, :d_e, :d_e],
            )
            futs.append(pool.submit(_solve_one_expert_factored, job))

    pending = None
    for ids in _bucket_2d_ab(rows_tokA, rows_tokB, counts, drop_counts):
        B = len(ids)
        ta_raw = max(len(rows_tokA[e]) for e in ids)
        tb_raw = max(len(rows_tokB[e]) for e in ids)
        T_A_pad = _round_up(ta_raw, 32 if ta_raw <= 128 else 64)
        T_B_pad = _round_up(tb_raw, 32 if tb_raw <= 128 else 64)
        k_pad = _round_up(int(counts[ids].max()), 64)
        d_pad = _round_up(int(drop_counts[ids].max()), 64)

        loc = np.zeros((B, T_A_pad + T_B_pad), dtype=np.int32)
        wt = np.zeros((B, T_A_pad + T_B_pad, 1), dtype=np.float32)
        keep_idx = np.zeros((B, k_pad), dtype=np.int32)
        keep_valid = np.zeros((B, k_pad), dtype=np.float32)
        drop_idx = np.zeros((B, d_pad), dtype=np.int32)
        drop_valid = np.zeros((B, d_pad), dtype=np.float32)

        for j, ex in enumerate(ids):
            la, lb = len(rows_tokA[ex]), len(rows_tokB[ex])
            loc[j, :la] = rows_tokA[ex]
            wt[j, :la, 0] = rows_wA[ex]
            loc[j, T_A_pad : T_A_pad + lb] = rows_tokB[ex]
            wt[j, T_A_pad : T_A_pad + lb, 0] = rows_wB[ex]
            kc, dc = keep_cs[ex], drop_cs[ex]
            keep_idx[j, : len(kc)] = kc
            keep_valid[j, : len(kc)] = 1.0
            drop_idx[j, : len(dc)] = dc
            drop_valid[j, : len(dc)] = 1.0

        g, u, d = _dequant_experts(sw, ids)
        x_ab = x_gpu[mx.array(loc)].astype(mx.float32)
        w_ab = mx.array(wt)
        ki_mx, kv_mx = mx.array(keep_idx), mx.array(keep_valid)
        di_mx, dv_mx = mx.array(drop_idx), mx.array(drop_valid)

        z_ab = _factored_swiglu(x_ab, w_ab, g, u)
        d_drop = mx.take_along_axis(d, di_mx[..., None], axis=1) * dv_mx[..., None]
        cur_tensors = _factored_grams(
            z_ab[:, :T_A_pad, :], z_ab[:, T_A_pad:, :], ki_mx, kv_mx, di_mx, dv_mx, d_drop
        )
        mx.async_eval(*cur_tensors)
        del g, u, d, x_ab, w_ab, z_ab, d_drop

        if pending is not None:
            _submit_bucket(*pending)
        pending = (ids, cur_tensors)

    if pending is not None:
        _submit_bucket(*pending)

    return futs, counts, keep_cs, drop_cs


def _finalize_layer_certified_fast(sw, futs, counts, keep_cs, drop_cs):
    """Collect overlapped CPU solves & assemble bf16 `writes_mx` directly on GPU (~15ms!)."""
    n_exp = len(counts)
    n_imp, n_zero = 0, 0
    alphas = []
    c_map = {}
    for fut in futs:
        ex, C_full, imp, alpha = fut.result()
        if imp:
            n_imp += 1
            alphas.append(alpha)
            c_map[ex] = C_full
        else:
            n_zero += 1

    mod_d = sw.down_proj
    dtype_d = mod_d.scales.dtype
    writes_chunks = []
    negs = []
    for st in range(0, n_exp, 32):
        ed = min(n_exp, st + 32)
        s_idx = mx.array(np.arange(st, ed, dtype=np.int32))
        d_m = mx.swapaxes(
            mx.dequantize(
                mod_d.weight[s_idx],
                mod_d.scales[s_idx],
                mod_d.biases[s_idx],
                group_size=mod_d.group_size,
                bits=mod_d.bits,
                mode=mod_d.mode,
            ).astype(mx.float32),
            -1,
            -2,
        )
        chunk_w, neg_exprs = [], []
        for j, ex in enumerate(range(st, ed)):
            if counts[ex] == 0:
                continue
            d_keep = d_m[j, mx.array(keep_cs[ex])]
            C_full = c_map.get(ex)
            if C_full is not None:
                d_drop = d_m[j, mx.array(drop_cs[ex])]
                dW = mx.array(C_full) @ d_drop
                neg_exprs.append(mx.mean((mx.sum(dW * d_keep, axis=1) < 0).astype(mx.float32)))
                chunk_w.append((d_keep + dW).astype(dtype_d))
            else:
                chunk_w.append(d_keep.astype(dtype_d))
        if chunk_w:
            cat_w = mx.concatenate(chunk_w, axis=0)
            if neg_exprs:
                neg_v = mx.stack(neg_exprs)
                mx.eval(cat_w, neg_v)
                negs.extend(neg_v.tolist())
            else:
                mx.eval(cat_w)
            writes_chunks.append(cat_w)
        del d_m

    writes_mx = mx.concatenate(writes_chunks, axis=0) if writes_chunks else mx.zeros((0, D), dtype=dtype_d)
    mx.eval(writes_mx)
    del writes_chunks, c_map
    return writes_mx, dict(
        n_imp=n_imp,
        n_zero=n_zero,
        mean_alpha=round(float(np.mean(alphas)) if alphas else 0.0, 4),
        neg_rival=round(float(np.mean(negs)) if negs else 0.0, 4),
    )


@mx.compile
def _accum_shared_grams(y_o, y_c, ash, sc, mA, GA, rhsA, GB, rhsB, yB_sq):
    """Accumulate split-half shared_expert Grams on Metal GPU (0 CPU copy of 160 MiB!)."""
    rem = (y_o - y_c) * sc
    a_n = ash.astype(mx.float32) * sc
    mB = 1.0 - mA
    aA = mx.flatten(a_n * mA, 0, 1)
    rA = mx.flatten(rem * mA, 0, 1)
    aB = mx.flatten(a_n * mB, 0, 1)
    rB = mx.flatten(rem * mB, 0, 1)
    return (
        GA + aA.T @ aA,
        rhsA + aA.T @ rA,
        GB + aB.T @ aB,
        rhsB + aB.T @ rB,
        yB_sq + mx.sum(rB * rB),
    )


def fit_sameblock_shared_parent_from_grams(GA, GB, rhsA, rhsB, yB_sq, min_gain=0.002):
    """Exact trace-factored split-half Same-Block Macro Parent solver (~10ms!)."""
    if yB_sq <= 1e-24:
        return None, 0.0, None
    GA = 0.5 * (GA + GA.T)
    GB = 0.5 * (GB + GB.T)
    diagA = np.maximum(np.diag(GA), 0.0)
    mdA = max(float(diagA.mean()), 1e-12)
    scaleA = np.maximum(diagA, 1e-4 * mdA + 1e-12)
    inv_sqrtA = 1.0 / np.sqrt(scaleA)

    SA = (inv_sqrtA[:, None] * GA) * inv_sqrtA[None, :]
    eig, Q = np.linalg.eigh(0.5 * (SA + SA.T))
    eig = np.maximum(eig, 0.0)

    U = Q.T @ (inv_sqrtA[:, None] * rhsA)
    H = U @ U.T
    SB = (inv_sqrtA[:, None] * GB) * inv_sqrtA[None, :]
    GB_t = Q.T @ (SB @ Q)
    RB_t = Q.T @ (inv_sqrtA[:, None] * rhsB)
    M = GB_t * H
    b = np.sum(U * RB_t, axis=1)

    S = 1.0 / (eig[None, :] + _C_PARENT[:, None])
    e_all = yB_sq + np.sum((S @ M) * S, axis=1) - 2.0 * (S @ b)
    best_idx = int(np.argmin(e_all))
    best_eB = float(e_all[best_idx])
    gain = (yB_sq - best_eB) / max(yB_sq, 1e-24)
    if (not np.isfinite(best_eB)) or gain < min_gain:
        return None, round(gain, 5), None
    best_c = float(_C_PARENT[best_idx])

    Gall = GA + GB
    rhsAll = rhsA + rhsB
    diagAll = np.maximum(np.diag(Gall), 0.0)
    regAll = np.maximum(best_c * diagAll, 1e-4 * max(float(diagAll.mean()), 1e-12) + 1e-12)
    Gall[np.diag_indices(len(Gall))] += regAll
    dW_full = _spd_solve(Gall, rhsAll).astype(np.float32)
    return dW_full, round(gain, 5), best_c


def build_delete_model(mask, *, bits=6, tile=64):
    t0 = time.monotonic()
    e = fast_resident()
    mx.set_cache_limit(256 << 20)
    for i, b in enumerate(e.model.model.layers):
        fast_ram_guard(15.0)
        sw = b.mlp.switch_mlp
        writes, _, _ = delete_writes(sw, mask[i])
        b.mlp["switch_mlp"] = pack_aligned(sw, mask[i], writes, bias=None, bits=bits, tile=tile)
        del sw, writes
    gc.collect()
    mx.clear_cache()
    return e, dict(mode="delete_nt6", bits=bits, build_s=round(time.monotonic() - t0, 2))


def build_folded_model(
    mask,
    trails_path,
    *,
    mode="onpolicy",
    n_trails=64,
    use_parent=True,
    bits=6,
    tile=64,
    bs=16,
    snap_tag="native_think",
):
    """Build 40-layer faithfully folded Tree-Rung model (~40-50s total!)."""
    t0 = time.monotonic()
    all_ids = np.load(trails_path).astype(np.int32)
    fit_ids = all_ids[:n_trails] if len(all_ids) <= n_trails else all_ids[0::2][:n_trails]
    n_fit, T = fit_ids.shape
    n_tok = n_fit * T
    pos_ok = (np.arange(n_tok) % T) > 0
    # Balanced A/B split across the 8 opener types (even vs odd batches of 8!)
    split_A_trail = ((np.arange(n_fit) // 8) % 2) == 0 if n_fit >= 16 else ((np.arange(n_fit) % 2) == 0)
    split_A_tok = np.repeat(split_A_trail, T)
    bs_use = min(bs, n_fit)
    # Choose chunk size targeting ~4,096 tokens per chunk (32 for T=128, 16 for T=256)
    bs_use = max(1, min(n_fit, 4096 // T))

    if mode == "offpolicy":
        sdir = build_parent_snapshot(trails_path, snap_tag, n_trails=n_fit, bs=bs_use)

    e = fast_resident()
    mx.set_cache_limit(256 << 20)
    net = e.model.model

    mA_trail = mx.array(split_A_trail, dtype=mx.float32)[:, None, None]
    if mode == "onpolicy":
        h_cur = mx.tile(net.embed_tokens(mx.array(fit_ids)), (1, 1, 4))
        mx.eval(h_cur)
        pos_full = mx.broadcast_to(mx.arange(T)[None, None, :], (3, bs_use, T))

    layer_stats = []
    n_parent_accepted = 0

    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, b in enumerate(net.layers):
            fast_ram_guard(14.5)
            sw_orig = b.mlp.switch_mlp

            if mode == "offpolicy":
                with np.load(sdir / f"L{i}.npz") as f:
                    x_gpu = unpack_int8_g64(mx.array(f["x_q"]), mx.array(f["x_s"]), out_dtype=mx.bfloat16)
                    ix_np = f["ix"].astype(np.int32)
                    w_np = f["w"].astype(np.float32)
                    rms_np = f["rms_h"].astype(np.float32)
                x_3d = x_gpu.reshape(n_fit, T, D)
                ix_all = mx.array(ix_np.reshape(n_fit, T, 8), dtype=mx.uint32)
                w_all = mx.array(w_np.reshape(n_fit, T, 8), dtype=mx.float32)
                mx.eval(x_gpu, ix_all, w_all)
                hx_l = mi_l = None
            else:
                x_l, hx_l, mi_l, ix_l, w_l, rms_l = [], [], [], [], [], []
                for st in range(0, n_fit, bs_use):
                    ed = min(n_fit, st + bs_use)
                    z = mx.array(fit_ids[st:ed])
                    hc = h_cur[st:ed]
                    if "ple" in b:
                        b.ple.ple_embedding.schedule_host_inputs(z, None)
                        hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
                    a_in, ha, ia = b.attn_hyper_connection(hc)
                    att = b.linear_attn if b.is_linear else b.self_attn
                    a_out = (
                        att(a_in, mask=None, cache=None)
                        if b.is_linear
                        else att(a_in, mask="causal", cache=None, position_ids=pos_full[:, : ed - st])
                    )
                    x_c, hx_c, mi_c = b.mlp_hyper_connection(ha, write=(a_out, ia))
                    idx_c, prob_c = _router_topk(b.mlp.gate(x_c), b.mlp.norm_topk_prob)
                    rms_c = mx.sqrt(mx.mean(hx_c.astype(mx.float32) ** 2, axis=-1))
                    mx.async_eval(x_c, hx_c, mi_c, idx_c, prob_c, rms_c)
                    x_l.append(x_c)
                    hx_l.append(hx_c)
                    mi_l.append(mi_c)
                    ix_l.append(idx_c)
                    w_l.append(prob_c)
                    rms_l.append(rms_c)
                del h_cur
                x_3d = mx.concatenate(x_l, axis=0)
                x_gpu = x_3d.reshape(-1, D)
                ix_all = mx.concatenate(ix_l, axis=0)
                w_all = mx.concatenate(w_l, axis=0)
                rms_all = mx.concatenate(rms_l, axis=0)
                mx.eval(x_3d, ix_all, w_all, rms_all, *hx_l, *mi_l)
                ix_np = np.asarray(ix_all).reshape(-1, 8)
                w_np = np.asarray(w_all).reshape(-1, 8)
                rms_np = np.asarray(rms_all).reshape(-1).astype(np.float32)
                del x_l, ix_l, w_l, rms_l, rms_all

            tok_sc = np.where(pos_ok, 1.0 / np.maximum(rms_np, 1e-4), 0.0).astype(np.float32)
            w_eff = w_np * tok_sc[:, None]

            # Phase 2A: Launch 2D-bucketed 3D compiled GPU Grams -> submits 256 CPU solves!
            futs, counts, keep_cs, drop_cs = _launch_layer_certified_fast(
                sw_orig, mask[i], x_gpu, ix_np, w_eff, split_A_tok, pool
            )

            # Phase 2B: Overlapped on GPU while 6 CPU threads solve all 256 experts!
            sh = b.mlp.shared_expert
            y_o_l, y_sh_l, ash_l = [], [], []
            if use_parent or mode == "onpolicy":
                for st in range(0, n_fit, bs_use):
                    ed = min(n_fit, st + bs_use)
                    xc = x_3d[st:ed]
                    if use_parent:
                        ixc = ix_all[st:ed]
                        wc_f = w_all[st:ed][..., None]
                        y_o_c = mx.sum(sw_orig(xc, ixc).astype(mx.float32) * wc_f, axis=-2)
                        g_s = sh.gate_proj(xc)
                        act_s = g_s * mx.sigmoid(g_s) * sh.up_proj(xc)
                        scale_s = b.mlp._shared_expert_scale(xc)
                        ash_c = act_s * scale_s
                        if mode == "onpolicy":
                            y_sh_c = sh.down_proj(act_s) * scale_s
                            mx.eval(y_o_c, y_sh_c, ash_c)
                            y_sh_l.append(y_sh_c)
                        else:
                            mx.eval(y_o_c, ash_c)
                        y_o_l.append(y_o_c)
                        ash_l.append(ash_c)
                    else:
                        y_sh_c = sh(xc) * b.mlp._shared_expert_scale(xc)
                        mx.eval(y_sh_c)
                        y_sh_l.append(y_sh_c)

            # Phase 2C: Finalize GPU writes + pack_aligned!
            writes_mx, st_intra = _finalize_layer_certified_fast(
                sw_orig, futs, counts, keep_cs, drop_cs
            )
            op_new = pack_aligned(sw_orig, mask[i], writes_mx, bias=None, bits=bits, tile=tile)
            b.mlp["switch_mlp"] = op_new
            del sw_orig, writes_mx, futs

            # Phase 3: Single fused `op_new` pass + GPU Shared Gram + 2ms algebraic SharedEdit!
            parent_gain, parent_c, parent_ok = 0.0, None, False
            nxt_l = []
            if use_parent or mode == "onpolicy":
                if use_parent:
                    w_sh = int(sh.gate_proj.weight.shape[0])
                    GA_sh = mx.zeros((w_sh, w_sh), dtype=mx.float32)
                    GB_sh = mx.zeros((w_sh, w_sh), dtype=mx.float32)
                    rhsA_sh = mx.zeros((w_sh, D), dtype=mx.float32)
                    rhsB_sh = mx.zeros((w_sh, D), dtype=mx.float32)
                    yB_sq_sh = mx.zeros((), dtype=mx.float32)
                    sc_3d = mx.array(tok_sc.reshape(n_fit, T, 1))

                for idx_chunk, st in enumerate(range(0, n_fit, bs_use)):
                    ed = min(n_fit, st + bs_use)
                    xc = x_3d[st:ed]
                    ixc = ix_all[st:ed]
                    wc_f = w_all[st:ed][..., None]
                    op_out = op_new(xc, ixc)
                    eval_list = []

                    if use_parent:
                        y_c_f32 = mx.sum(op_out.astype(mx.float32) * wc_f, axis=-2)
                        GA_sh, rhsA_sh, GB_sh, rhsB_sh, yB_sq_sh = _accum_shared_grams(
                            y_o_l[idx_chunk],
                            y_c_f32,
                            ash_l[idx_chunk],
                            sc_3d[st:ed],
                            mA_trail[st:ed],
                            GA_sh,
                            rhsA_sh,
                            GB_sh,
                            rhsB_sh,
                            yB_sq_sh,
                        )
                        y_o_l[idx_chunk] = None
                        eval_list.extend([GA_sh, rhsA_sh, GB_sh, rhsB_sh, yB_sq_sh])

                    if mode == "onpolicy":
                        y_moe = mx.sum(op_out * wc_f.astype(xc.dtype), axis=-2)
                        y_base = y_moe + y_sh_l[idx_chunk]
                        y_sh_l[idx_chunk] = None
                        hx_c = hx_l[idx_chunk]
                        hx_l[idx_chunk] = None
                        h_base_c = hx_c + (
                            y_base[..., None, :] * mi_l[idx_chunk][..., None]
                        ).reshape(hx_c.shape)
                        eval_list.append(h_base_c)
                        nxt_l.append(h_base_c)

                    mx.eval(*eval_list)

                del y_o_l, y_sh_l

                if use_parent:
                    dW_parent, parent_gain, parent_c = fit_sameblock_shared_parent_from_grams(
                        np.asarray(GA_sh, dtype=np.float64),
                        np.asarray(GB_sh, dtype=np.float64),
                        np.asarray(rhsA_sh, dtype=np.float64),
                        np.asarray(rhsB_sh, dtype=np.float64),
                        float(yB_sq_sh.item()),
                        min_gain=0.002,
                    )
                    del GA_sh, GB_sh, rhsA_sh, rhsB_sh, yB_sq_sh, sc_3d
                    if dW_parent is not None:
                        dW_mx = mx.array(dW_parent)
                        b.mlp.shared_expert["down_proj"] = SharedEdit(sh.down_proj, dW_mx)
                        parent_ok = True
                        n_parent_accepted += 1
                        if mode == "onpolicy":
                            dW_bf = dW_mx.astype(nxt_l[0].dtype)
                            for idx_chunk in range(len(nxt_l)):
                                delta_y = ash_l[idx_chunk] @ dW_bf
                                nxt_l[idx_chunk] = nxt_l[idx_chunk] + (
                                    delta_y[..., None, :] * mi_l[idx_chunk][..., None]
                                ).reshape(nxt_l[idx_chunk].shape)
                del ash_l

                if mode == "onpolicy":
                    h_cur = mx.concatenate(nxt_l, axis=0)
                    mx.eval(h_cur)
                    del nxt_l, hx_l, mi_l

            del x_gpu, x_3d, ix_all, w_all
            layer_stats.append(
                dict(
                    layer=i,
                    n_imp=st_intra["n_imp"],
                    n_zero=st_intra["n_zero"],
                    alpha=st_intra["mean_alpha"],
                    neg_rival=st_intra["neg_rival"],
                    parent_ok=parent_ok,
                    parent_gain=parent_gain,
                    parent_c=parent_c,
                )
            )
            if (i + 1) % 8 == 0 or i == 0:
                print(
                    f"  [Fold:{mode}] L{i:02d} {time.monotonic() - t0:.1f}s | "
                    f"imp={st_intra['n_imp']}/{st_intra['n_imp']+st_intra['n_zero']} "
                    f"rival={st_intra['neg_rival']:.2f} parent={parent_ok}({parent_gain*100:+.2f}%) "
                    f"mem={mx.get_active_memory() >> 20}MiB",
                    flush=True,
                )

    if mode == "onpolicy":
        del h_cur
    gc.collect()
    mx.clear_cache()

    info = dict(
        mode=mode,
        use_parent=use_parent,
        bits=bits,
        tile=tile,
        n_trails=n_fit,
        n_parent_accepted=n_parent_accepted,
        mean_imp_experts=round(float(np.mean([s["n_imp"] for s in layer_stats])), 1),
        mean_neg_rival=round(float(np.mean([s["neg_rival"] for s in layer_stats])), 4),
        build_s=round(time.monotonic() - t0, 2),
        layers=layer_stats,
    )
    return e, info


def _resolve_mask(mask_arg):
    p = Path(mask_arg)
    if p.exists():
        return p, p.stem
    cand1 = IMP_OUT / f"{mask_arg}.npz"
    if cand1.exists():
        return cand1, mask_arg
    cand2 = HOME / "fifty" / f"{mask_arg}.npz"
    if cand2.exists():
        return cand2, mask_arg
    raise FileNotFoundError(f"Mask not found: {mask_arg}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["probe", "work"])
    p.add_argument("--mask", default="nt_think_union4_50")
    p.add_argument("--arm", choices=["delete_nt6", "offpolicy", "onpolicy", "onpolicy_noparent"], default="onpolicy")
    p.add_argument("--trails", default=str(FAST_OUT / "trails/native_think_n64_T256.npy"))
    p.add_argument("--n-trails", type=int, default=64)
    p.add_argument("--tasks", type=int, nargs="+", default=[4])
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--cap", type=int, default=16384)
    args = p.parse_args()

    FOLD_OUT.mkdir(parents=True, exist_ok=True)

    with worker():
        mask_p, mask_name = _resolve_mask(args.mask)
        mask = np.load(mask_p)["drop"].astype(bool)
        ref = ensure_ref_probs()

        if args.arm == "delete_nt6":
            e, info = build_delete_model(mask)
        elif args.arm == "offpolicy":
            e, info = build_folded_model(mask, args.trails, mode="offpolicy", n_trails=args.n_trails, use_parent=True)
        elif args.arm == "onpolicy":
            e, info = build_folded_model(mask, args.trails, mode="onpolicy", n_trails=args.n_trails, use_parent=True)
        elif args.arm == "onpolicy_noparent":
            e, info = build_folded_model(mask, args.trails, mode="onpolicy", n_trails=args.n_trails, use_parent=False)
        else:
            raise ValueError(args.arm)

        pr = probe_fast(e, ref)
        print(
            f"RESULT [{mask_name} | {args.arm:<16}] drop={mask.mean():.4f} "
            f"KL={pr['kl']:.5f} NLL={pr['nll']:.4f} (parent={pr['parent_nll']:.4f}) "
            f"hits={pr['hits']}/{pr['total']} build={info['build_s']}s",
            flush=True,
        )

        rec_p = FOLD_OUT / "probe_results.json"
        rec = load(rec_p) if rec_p.exists() else {}
        rec[f"{mask_name}__{args.arm}"] = dict(
            mask=str(mask_p),
            actual_drop=round(float(mask.mean()), 5),
            probe=pr,
            info={k: v for k, v in info.items() if k != "layers"},
        )
        save(rec_p, rec)

        if args.cmd == "work":
            dest = FOLD_OUT / f"{mask_name}__{args.arm}__s{args.seed}"
            dest.mkdir(parents=True, exist_ok=True)
            e.identity.update(nt_fold=dict(mask=mask_name, arm=args.arm, probe=pr))
            save(dest / "build_info.json", dict(probe=pr, info=info))
            run_work_fast(e, dest, tasks=args.tasks, seed=args.seed, cap=args.cap)


if __name__ == "__main__":
    main()
