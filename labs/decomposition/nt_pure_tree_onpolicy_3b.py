#!/usr/bin/env python3
"""On-Policy `L00 -> L39` Pure Neuron-Tree `<3B` Core (Zero PCG, Zero Teacher-Logit Matching).

Fixes the two exact bottlenecks diagnosed in the offline pure-tree run (`PT_C`):
  1. **Tool-Bearing + Run-to-EOS Illumination (`clean_69k_zero_trunc_v1.json`):**
     All 152 `<tool_call>`s, 167 `</think>`s, and 521 `<|im_end|>`s stay illuminated
     instead of getting thrown into the dark/deleted `Z -> 0` bucket.
  2. **On-Policy `L00 -> L39` Wave + Overdetermined `W_up` Read Compensation:**
     Each layer `L` folds on the folded student's REAL incoming stream `x_S` (stopping
     40-layer offline compounding drift!), with `~15,000` Half-A + `~15,000` Half-B tokens
     (`~7.5x` overdetermined for `D=2048`) so linear `shared_expert.up_proj` Read Compensation
     actually activates (`gate_proj` latch 100% frozen!).

Zero PCG, zero `y_star` teacher-output drift steering, zero SGD:
  - Keep `K` (3.174% conserved mask -> 2.987B standalone w/ sPLE128)
  - Delete `Z` (bottom-energy dark/trivia dropped channels -> strictly 0.0, NEVER folded!)
  - Fold `M` (illuminated dropped channels):
      a) Same-rung signed Twins (+) & Rivals (-) on student's real `x_S` (Half-B certified)
      b) Optional One-Step Collapsed Upward Parent Write (`down_proj` only, reading untouched!)
      c) Illuminated-only same-block `shared_expert.down_proj` on `x_S` (Half-B certified)
      d) Linear `shared_expert.up_proj` Read Compensation (`W_gate` 100% frozen, Half-B certified)

Usage:
  python3 nt_pure_tree_onpolicy_3b.py --self-test
  python3 nt_pure_tree_onpolicy_3b.py --fold --eval-all
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Allow Apple AMX / Accelerate full multi-core speed for 2048x2048 Cholesky!
os.environ["VECLIB_MAXIMUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"
import numpy as np
from scipy.linalg import cho_factor, cho_solve

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_pure_tree_3b import (
    D_MODEL,
    N_CHANNELS,
    N_EXPERTS,
    N_LAYERS,
    FAST_OUT,
    DEFAULT_MASK,
    DEFAULT_SPLE,
    OUT_DIR,
    PY_BIN,
    _SYM_MAP,
    pack_sym_int16,
    unpack_sym_int16_one,
    partition_k_m_z,
    one_step_conserved_collapse,
    solve_coactive_parent_transfers,
    project_parent_write_to_down_proj,
)

CLEAN_69K_JSON = FAST_OUT / "sp_sub3b/clean_69k_zero_trunc_v1.json"
DEFAULT_CKPT = FAST_OUT / "clean_rcm/ckpt_PURE_TREE_ONPOL_69K_T8_3B"


# =============================================================================
# 1. Stratified Trail Selection & Length Bucketing + Exact Streaming W_up Solve
# =============================================================================

def load_stratified_clean_trails(
    json_path: Path = CLEAN_69K_JSON,
    *,
    max_trails: int = 56,
    max_seq_len: int = 1024,
) -> List[Dict[str, Any]]:
    """Select stratified trails covering ALL tool calls, </think>, EOS, and 7 pillars."""
    d = json.loads(json_path.read_text())
    rows = d["trails"]
    # Keep ALL tool-bearing + reasoning trails first, then fill evenly with ultragen
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_kind.setdefault(r.get("kind", "unk"), []).append(r)

    # Always prioritize tool-bearing + reasoning trails evenly up to max_trails!
    non_ug_keys = [k for k in sorted(by_kind.keys()) if k != "ultragen"]
    # Round-robin across non-ultragen kinds so every category (incl. arith/archive/test_box + 7 pillars) is covered!
    max_non_ug = max_trails - max(4, max_trails // 6)
    picked: List[Dict[str, Any]] = []
    # Guarantee tool-heavy kinds (arith, archive, test_box) come first, then all 7 pillars
    priority_keys = [k for k in ("arith", "archive", "test_box") if k in by_kind] + [
        k for k in non_ug_keys if k not in ("arith", "archive", "test_box")
    ]
    # Take up to 6 per tool kind + up to 2 per philo kind, then fill remaining
    ptr = {k: 0 for k in priority_keys}
    while len(picked) < max_non_ug:
        added = False
        for k in priority_keys:
            if len(picked) >= max_non_ug:
                break
            if ptr[k] < len(by_kind[k]):
                picked.append(by_kind[k][ptr[k]])
                ptr[k] += 1
                added = True
        if not added:
            break
    rem = max(0, max_trails - len(picked))
    ug = by_kind.get("ultragen", [])
    if rem > 0 and ug:
        step = max(1, len(ug) // rem)
        picked.extend(ug[::step][:rem])

    # Cap overly long trails keeping head + tail (so prompt + </think> + tool_calls + EOS stay intact!)
    out = []
    for idx, r in enumerate(picked):
        ids = list(r["ids"])
        if len(ids) > max_seq_len:
            half = max_seq_len // 2
            ids = ids[:half] + ids[-half:]
        out.append(dict(id=r.get("id", f"t{idx}"), kind=r.get("kind", "unk"), ids=ids))

    # Interleave by kind & length so Half A (even idx) and Half B (odd idx) are 100% balanced!
    out.sort(key=lambda x: (x["kind"], len(x["ids"])))
    for i, r in enumerate(out):
        r["isA"] = (i % 2) == 0
    return out


def build_buckets(trails: List[Dict[str, Any]], batch_size: int = 8) -> List[Dict[str, Any]]:
    """Sort trails by length into right-padded B=8 buckets with exact valid + Half-A masks."""
    order = sorted(range(len(trails)), key=lambda i: len(trails[i]["ids"]))
    buckets = []
    for st in range(0, len(order), batch_size):
        grp = [trails[i] for i in order[st : st + batch_size]]
        B = len(grp)
        max_T = max(len(r["ids"]) for r in grp)
        ids_np = np.zeros((B, max_T), dtype=np.int32)
        valid_np = np.zeros((B, max_T), dtype=bool)
        isA_np = np.zeros((B, max_T), dtype=bool)
        for bi, r in enumerate(grp):
            L = len(r["ids"])
            ids_np[bi, :L] = r["ids"]
            # Position 0 is BOS sink -> exclude from fitting
            if L > 1:
                valid_np[bi, 1:L] = True
                isA_np[bi, 1:L] = bool(r["isA"])
        v_flat = np.flatnonzero(valid_np.ravel()).astype(np.int32)
        buckets.append(dict(
            B=B,
            T=max_T,
            ids_np=ids_np,
            valid_np=valid_np,
            valid_flat=v_flat,
            isA_valid=isA_np.ravel()[v_flat],
            n_valid=int(len(v_flat)),
        ))
    return buckets


def solve_wup_from_grams(
    GA: np.ndarray,    # [D, D] float64  X_shift_A^T X_shift_A
    GB: np.ndarray,    # [D, D] float64  X_shift_B^T X_shift_B
    rhsA: np.ndarray,  # [D, H] float64  X_shift_A^T (u_orig_A - u_shift_A)
    rhsB: np.ndarray,  # [D, H] float64  X_shift_B^T (u_orig_B - u_shift_B)
    yB_sq: float,      # float           ||u_orig_B - u_shift_B||_F^2
    *,
    ridge_grid: Tuple[float, ...] = (0.15, 0.5, 1.5, 5.0),
    max_norm_ratio: float = 0.25,
    wup_orig_norm: float = 0.0,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Exact Half-B-certified linear `W_up` Read Comp directly from streaming (D, D) Grams!"""
    if yB_sq <= 1e-12:
        return None, dict(accepted=False, alpha_B=0.0, rel_gain=0.0, ridge=0.0)
    D = GA.shape[0]
    GA64 = 0.5 * (GA.astype(np.float64) + GA.astype(np.float64).T)
    GB64 = 0.5 * (GB.astype(np.float64) + GB.astype(np.float64).T)
    dA = np.maximum(np.diag(GA64), 0.0)
    mdA = max(float(dA.mean()), 1e-12)

    best = dict(rel_gain=-1.0, alpha_B=0.0, ridge=0.0)
    for c in ridge_grid:
        G_reg = GA64.copy()
        G_reg[np.diag_indices(D)] += np.maximum(c * dA, 1e-4 * mdA + 1e-12)
        dW_A = cho_solve(cho_factor(G_reg, overwrite_a=True, check_finite=False), rhsA, check_finite=False)
        num_B = float(np.sum(dW_A * rhsB))
        den_B = float(np.sum(dW_A * (GB64 @ dW_A)))
        if num_B <= 1e-18 or den_B <= 1e-18:
            continue
        alpha_B = float(np.clip(num_B / den_B, 0.0, 1.0))
        err_B = yB_sq - 2.0 * alpha_B * num_B + (alpha_B * alpha_B) * den_B
        rel_gain = (yB_sq - err_B) / yB_sq
        if rel_gain > best["rel_gain"]:
            best = dict(rel_gain=rel_gain, alpha_B=alpha_B, ridge=c)

    if best["rel_gain"] < 0.02 or best["alpha_B"] < 0.05:
        return None, dict(
            accepted=False, alpha_B=round(best["alpha_B"], 4),
            rel_gain=round(max(best["rel_gain"], 0.0), 4), ridge=best["ridge"],
        )

    Gall = GA64 + GB64
    dall = np.maximum(np.diag(Gall), 0.0)
    mdall = max(float(dall.mean()), 1e-12)
    Gall[np.diag_indices(D)] += np.maximum(best["ridge"] * dall, 1e-4 * mdall + 1e-12)
    dW_full = cho_solve(
        cho_factor(Gall, overwrite_a=True, check_finite=False),
        rhsA + rhsB,
        check_finite=False,
    )
    dW_full = best["alpha_B"] * dW_full
    if wup_orig_norm > 1e-12:
        dn = float(np.linalg.norm(dW_full))
        if dn > max_norm_ratio * wup_orig_norm:
            dW_full *= (max_norm_ratio * wup_orig_norm) / dn
    return dW_full.astype(np.float32), dict(
        accepted=True,
        alpha_B=round(best["alpha_B"], 4),
        rel_gain=round(best["rel_gain"], 4),
        ridge=best["ridge"],
    )


def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_pure_tree_onpolicy_3b.py ===", flush=True)
    # Test 1: Stratified loader includes tool calls & balances Half A / Half B
    trails = load_stratified_clean_trails(CLEAN_69K_JSON, max_trails=56, max_seq_len=1024)
    n_tc = sum(r["ids"].count(248058) for r in trails)
    n_th = sum(r["ids"].count(248069) for r in trails)
    n_eos = sum(r["ids"].count(248046) for r in trails)
    nA = sum(1 for r in trails if r["isA"])
    nB = len(trails) - nA
    assert n_tc >= 100 and n_th >= 50 and n_eos >= 100, (n_tc, n_th, n_eos)
    assert abs(nA - nB) <= 1
    bks = build_buckets(trails, batch_size=8)
    tot_v = sum(bk["n_valid"] for bk in bks)
    tot_A = sum(int(bk["isA_valid"].sum()) for bk in bks)
    assert tot_A > 10000 and (tot_v - tot_A) > 10000, (tot_A, tot_v - tot_A)
    print(
        f"  [PASS] Test 1: Stratified clean_69k ({len(trails)} trails, {tot_v:,} valid toks, "
        f"A={tot_A:,}/B={tot_v-tot_A:,}) | </think>={n_th} <tool_call>={n_tc} <|im_end|>={n_eos}",
        flush=True,
    )

    # Test 2: Streaming Gram W_up Read Comp exactness + Half-B gating
    rng = np.random.default_rng(7)
    N, D, H = 400, 32, 16
    X0 = rng.normal(size=(N, D)).astype(np.float64)
    W_up = rng.normal(size=(H, D)).astype(np.float64)
    dx = X0 @ rng.normal(scale=0.12, size=(D, D))
    X1 = X0 + dx
    du = (X0 - X1) @ W_up.T
    isA = np.arange(N) % 2 == 0
    XA, XB = X1[isA], X1[~isA]
    YA, YB = du[isA], du[~isA]
    dW, st = solve_wup_from_grams(XA.T @ XA, XB.T @ XB, XA.T @ YA, XB.T @ YB, float(np.sum(YB ** 2)))
    assert st["accepted"] and dW is not None and st["rel_gain"] > 0.90, st
    # Pure noise must be rejected!
    Y_noise = rng.normal(size=(N, H))
    dW_n, st_n = solve_wup_from_grams(
        XA.T @ XA, XB.T @ XB, XA.T @ Y_noise[isA], XB.T @ Y_noise[~isA], float(np.sum(Y_noise[~isA] ** 2))
    )
    assert not st_n["accepted"] and dW_n is None, st_n
    print(f"  [PASS] Test 2: Streaming W_up Read Comp signal gain={st['rel_gain']:.3f}, noise rejected!", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


# =============================================================================
# 2. On-Policy `L00 -> L39` Pure Neuron-Tree Fold (Zero PCG, Zero Teacher Match)
# =============================================================================

def build_onpolicy_pure_tree_3b(
    mask_path: Path = DEFAULT_MASK,
    ckpt_dir: Path = DEFAULT_CKPT,
    *,
    tile: int = 8,
    max_trails: int = 56,
    max_seq_len: int = 1024,
    batch_size: int = 8,
    z_drop_frac: float = 0.50,
    sh_min_layer: int = 4,
    use_wup_read_comp: bool = True,
    use_shared_illum: bool = True,
    tag: str = "PURE_TREE_ONPOL_69K_T8_3B",
) -> Dict[str, Any]:
    """On-policy `L00 -> L39` pure Neuron-Tree Fold on `clean_69k_zero_trunc_v1.json` (~2.5 min!)."""
    import mlx.core as mx
    from nt_a2_ckpt import save_a2_checkpoint
    from nt_fast_engine import fast_resident, _router_topk
    from nt_instant_fold_m5 import solve_256_experts_fast_mlx, solve_shared_parent_cpu
    from nt_pack import pack_aligned
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from nt_tool_audit import _install_sple128_on_net
    from rung_delete import delete as delete_writes
    from tree_run import worker

    t0 = time.monotonic()
    trails = load_stratified_clean_trails(CLEAN_69K_JSON, max_trails=max_trails, max_seq_len=max_seq_len)
    buckets = build_buckets(trails, batch_size=batch_size)
    tot_valid = sum(bk["n_valid"] for bk in buckets)
    tot_A = sum(int(bk["isA_valid"].sum()) for bk in buckets)
    tot_B = tot_valid - tot_A
    n_tc = sum(r["ids"].count(248058) for r in trails)
    n_th = sum(r["ids"].count(248069) for r in trails)

    drop_all = np.load(mask_path)["drop"].astype(bool)
    assert drop_all.shape == (N_LAYERS, N_EXPERTS, N_CHANNELS)
    kept_ch = int((~drop_all).sum())
    print(
        f"\n=== ON-POLICY PURE NEURON-TREE `<3B` FOLD ({tag}) ===\n"
        f"  Mask={mask_path.name} kept={kept_ch:,} ({kept_ch / drop_all.size * 100:.3f}%) tile={tile}\n"
        f"  Trails={len(trails)} ({tot_valid:,} valid toks: A={tot_A:,} B={tot_B:,}, </think>={n_th}, <tool_call>={n_tc})\n"
        f"  z_drop_frac={z_drop_frac} shared_illum={use_shared_illum} wup_read_comp={use_wup_read_comp} (ZERO PCG!)",
        flush=True,
    )

    sple_z = np.load(DEFAULT_SPLE)
    sple_dict = dict(W_emb=sple_z["W_emb"].astype(np.float32), b_emb=sple_z["b_emb"].astype(np.float32))

    layers_payload: Dict[int, Dict[str, Any]] = {}
    imp_counts, sh_acc_count, wup_acc_count = [], 0, 0
    wup_gains: List[float] = []
    sym_map_mx = mx.array(_SYM_MAP.astype(np.uint32))

    with worker():
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(128 << 20)
        _install_sple128_on_net(net)

        # Initialize parallel reference stream `h_0` (ONLY for W_up Read Comp!) & folded student stream `h_S`
        h_S_list = []
        h_0_list = [] if use_wup_read_comp else None
        ids_mx_list = []
        vidx_mx_list = []
        pos_cache: Dict[Tuple[int, int], Any] = {}

        def _get_pos(B_b: int, T_b: int):
            key = (B_b, T_b)
            if key not in pos_cache:
                pos_cache[key] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
            return pos_cache[key]

        for bk in buckets:
            z = mx.array(bk["ids_np"])
            h_emb = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(h_emb)
            ids_mx_list.append(z)
            vidx_mx_list.append(mx.array(bk["valid_flat"].astype(np.uint32)))
            h_S_list.append(h_emb)
            if h_0_list is not None:
                h_0_list.append(h_emb)

        for L in range(N_LAYERS):
            tl = time.monotonic()
            b = net.layers[L]
            sw = b.mlp.switch_mlp
            sh = b.mlp.shared_expert
            drop_l = drop_all[L]
            mK = ~drop_l

            # 1. Forward ALL buckets through layer L's attention on STUDENT state `h_S` (and `h_0` if W_up!)
            xS_valid_parts, ix_valid_parts, prob_valid_parts, sc_valid_parts = [], [], [], []
            hxS_list, xS_full_list, miS_list = [], [], []
            GA_wup = np.zeros((D_MODEL, D_MODEL), dtype=np.float64)
            GB_wup = np.zeros((D_MODEL, D_MODEL), dtype=np.float64)
            rhsA_wup = np.zeros((D_MODEL, N_CHANNELS), dtype=np.float64)
            rhsB_wup = np.zeros((D_MODEL, N_CHANNELS), dtype=np.float64)
            yB_wup_sq = 0.0

            att = b.linear_attn if b.is_linear else b.self_attn
            for bi, bk in enumerate(buckets):
                z = ids_mx_list[bi]
                vidx = vidx_mx_list[bi]
                hcS = h_S_list[bi]
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hcS = hcS + b.ple(hcS, z, None, None if b.is_linear else "causal")
                a_inS, haS, iaS = b.attn_hyper_connection(hcS)
                a_outS = (
                    att(a_inS, mask=None, cache=None)
                    if b.is_linear
                    else att(a_inS, mask="causal", cache=None, position_ids=_get_pos(bk["B"], bk["T"]))
                )
                xS, hxS, miS = b.mlp_hyper_connection(haS, write=(a_outS, iaS))
                idxS, probS = _router_topk(b.mlp.gate(xS), b.mlp.norm_topk_prob)
                rmsS = mx.sqrt(mx.mean(hxS.astype(mx.float32) ** 2, axis=-1, keepdims=True))
                inv_rmsS = 1.0 / mx.maximum(rmsS, 1e-4)

                xS_v = xS.reshape(-1, D_MODEL)[vidx]
                ix_v = idxS.reshape(-1, 8)[vidx]
                pr_v = probS.reshape(-1, 8)[vidx].astype(mx.float32)
                sc_v = inv_rmsS.reshape(-1)[vidx].astype(mx.float32)

                # Accumulate streaming W_up Read Comp Grams on ALL 30k valid tokens!
                if h_0_list is not None:
                    hc0 = h_0_list[bi]
                    if "ple" in b:
                        hc0 = hc0 + b.ple(hc0, z, None, None if b.is_linear else "causal")
                    a_in0, ha0, ia0 = b.attn_hyper_connection(hc0)
                    a_out0 = (
                        att(a_in0, mask=None, cache=None)
                        if b.is_linear
                        else att(a_in0, mask="causal", cache=None, position_ids=_get_pos(bk["B"], bk["T"]))
                    )
                    x0, hx0, mi0 = b.mlp_hyper_connection(ha0, write=(a_out0, ia0))
                    if L >= sh_min_layer:
                        x0_v = x0.reshape(-1, D_MODEL)[vidx]
                        u0_v = sh.up_proj(x0_v).astype(mx.float32)
                        uS_v = sh.up_proj(xS_v).astype(mx.float32)
                        du_v = (u0_v - uS_v) * sc_v[:, None]
                        xSw_v = xS_v.astype(mx.float32) * sc_v[:, None]
                        isA_b = bk["isA_valid"]
                        idxA = np.flatnonzero(isA_b)
                        idxB = np.flatnonzero(~isA_b)
                        ops = [xS, hxS, miS, xS_v, ix_v, pr_v, sc_v]
                        if len(idxA) > 0:
                            mA = mx.array(idxA.astype(np.uint32))
                            xA, dA = xSw_v[mA], du_v[mA]
                            gA_b = xA.T @ xA
                            rA_b = xA.T @ dA
                            ops.extend([gA_b, rA_b])
                        else:
                            gA_b = rA_b = None
                        if len(idxB) > 0:
                            mB = mx.array(idxB.astype(np.uint32))
                            xB, dB = xSw_v[mB], du_v[mB]
                            gB_b = xB.T @ xB
                            rB_b = xB.T @ dB
                            yB_b = mx.sum(dB * dB)
                            ops.extend([gB_b, rB_b, yB_b])
                        else:
                            gB_b = rB_b = yB_b = None
                        # Advance reference h_0 immediately so we never store x0!
                        y0 = b.mlp(x0)
                        h_0_next = hx0 + (y0[..., None, :] * mi0[..., None]).reshape(hx0.shape)
                        ops.append(h_0_next)
                        mx.eval(*ops)
                        h_0_list[bi] = h_0_next
                        if gA_b is not None:
                            GA_wup += np.asarray(gA_b, dtype=np.float64)
                            rhsA_wup += np.asarray(rA_b, dtype=np.float64)
                        if gB_b is not None:
                            GB_wup += np.asarray(gB_b, dtype=np.float64)
                            rhsB_wup += np.asarray(rB_b, dtype=np.float64)
                            yB_wup_sq += float(yB_b.item())
                    else:
                        y0 = b.mlp(x0)
                        h_0_next = hx0 + (y0[..., None, :] * mi0[..., None]).reshape(hx0.shape)
                        mx.eval(xS, hxS, miS, xS_v, ix_v, pr_v, sc_v, h_0_next)
                        h_0_list[bi] = h_0_next
                else:
                    mx.eval(xS, hxS, miS, xS_v, ix_v, pr_v, sc_v)

                hxS_list.append(hxS)
                xS_full_list.append(xS)
                miS_list.append(miS)
                xS_valid_parts.append(xS_v)
                ix_valid_parts.append(np.asarray(ix_v, dtype=np.int16))
                prob_valid_parts.append(np.asarray(pr_v, dtype=np.float32))
                sc_valid_parts.append(np.asarray(sc_v, dtype=np.float32))
                h_S_list[bi] = None

            xS_all_mx = mx.concatenate(xS_valid_parts, axis=0)  # (tot_valid, D)
            ix_all = np.concatenate(ix_valid_parts, axis=0)     # (tot_valid, 8)
            prob_all = np.concatenate(prob_valid_parts, axis=0) # (tot_valid, 8)
            sc_all = np.concatenate(sc_valid_parts, axis=0)     # (tot_valid,)
            isA_all = np.concatenate([bk["isA_valid"] for bk in buckets], axis=0)
            del xS_valid_parts, ix_valid_parts, prob_valid_parts, sc_valid_parts

            # 2. Solve Linear `W_up` Read Comp BEFORE folding down_proj (since it fixes shared_expert's input!)
            dW_up_np = None
            if use_wup_read_comp and L >= sh_min_layer:
                W_up_dq = mx.dequantize(
                    sh.up_proj.weight, sh.up_proj.scales, sh.up_proj.biases,
                    bits=sh.up_proj.bits, group_size=sh.up_proj.group_size, mode=sh.up_proj.mode,
                ).astype(mx.float32)
                wup_norm = float(mx.sqrt(mx.sum(W_up_dq * W_up_dq)).item())
                del W_up_dq
                dW_up_np, wup_st = solve_wup_from_grams(
                    GA_wup, GB_wup, rhsA_wup, rhsB_wup, yB_wup_sq,
                    ridge_grid=(0.5, 1.5),
                    max_norm_ratio=0.25,
                    wup_orig_norm=wup_norm,
                )
                if wup_st["accepted"]:
                    wup_acc_count += 1
                    wup_gains.append(wup_st["rel_gain"])

            # 3. Compute ON-POLICY per-expert split-half Grams on student's `xS_all_mx` (for K/M/Z + Twins/Rivals!)
            W_g = mx.dequantize(
                sw.gate_proj.weight, sw.gate_proj.scales, sw.gate_proj.biases,
                bits=sw.gate_proj.bits, group_size=sw.gate_proj.group_size, mode=sw.gate_proj.mode,
            ).astype(mx.bfloat16)
            W_u = mx.dequantize(
                sw.up_proj.weight, sw.up_proj.scales, sw.up_proj.biases,
                bits=sw.up_proj.bits, group_size=sw.up_proj.group_size, mode=sw.up_proj.mode,
            ).astype(mx.bfloat16)
            W_d = mx.dequantize(
                sw.down_proj.weight, sw.down_proj.scales, sw.down_proj.biases,
                bits=sw.down_proj.bits, group_size=sw.down_proj.group_size, mode=sw.down_proj.mode,
            ).astype(mx.bfloat16)
            W_d_norm2 = mx.sum(W_d.astype(mx.float32) ** 2, axis=1)
            mx.eval(W_g, W_u, W_d, W_d_norm2)
            W_d_norm2_np = np.asarray(W_d_norm2, dtype=np.float32)

            pw_w = prob_all * sc_all[:, None]
            flat_e = ix_all.ravel()
            flat_t = np.repeat(np.arange(tot_valid, dtype=np.int32), 8)
            flat_w = pw_w.ravel().astype(np.float32)
            order = np.argsort(flat_e, kind="stable")
            fe_s, ft_s, fw_s = flat_e[order], flat_t[order], flat_w[order]
            bounds = np.searchsorted(fe_s, np.arange(N_EXPERTS + 1))

            live_e = np.flatnonzero(mK.any(axis=1))
            GA_live = np.zeros((len(live_e), N_CHANNELS, N_CHANNELS), dtype=np.float32)
            GB_live = np.zeros((len(live_e), N_CHANNELS, N_CHANNELS), dtype=np.float32)
            en_l = np.zeros((N_EXPERTS, N_CHANNELS), dtype=np.float32)

            # Batch GPU syncs every 32 experts (8 syncs instead of 256!) for 2x speedup + low peak RAM
            live_pos = {int(ex): j for j, ex in enumerate(live_e)}
            for ex_lo in range(0, N_EXPERTS, 32):
                ex_hi = min(N_EXPERTS, ex_lo + 32)
                pending_live, pending_dead = [], []
                for ex in range(ex_lo, ex_hi):
                    st_e, ed_e = int(bounds[ex]), int(bounds[ex + 1])
                    if ed_e <= st_e:
                        continue
                    ts = ft_s[st_e:ed_e]
                    ws = fw_s[st_e:ed_e]
                    xe = xS_all_mx[mx.array(ts.astype(np.uint32))]
                    ge = xe @ W_g[ex].T
                    ue = xe @ W_u[ex].T
                    ae = (ge.astype(mx.float32) * mx.sigmoid(ge.astype(mx.float32))) * ue.astype(mx.float32)
                    ae_w = ae * mx.array(ws)[:, None]
                    if ex in live_pos:
                        j = live_pos[ex]
                        mA = mx.array(isA_all[ts].astype(np.float32))[:, None]
                        aA = ae_w * mA
                        aB = ae_w * (1.0 - mA)
                        pending_live.append((ex, j, aA.T @ aA, aB.T @ aB))
                    else:
                        pending_dead.append((ex, mx.sum(ae_w * ae_w, axis=0)))
                to_eval = []
                for _, _, gA_e, gB_e in pending_live:
                    to_eval.extend([gA_e, gB_e])
                for _, d_e in pending_dead:
                    to_eval.append(d_e)
                if to_eval:
                    mx.eval(*to_eval)
                for ex, j, gA_e, gB_e in pending_live:
                    gA_np = np.asarray(gA_e, dtype=np.float32)
                    gB_np = np.asarray(gB_e, dtype=np.float32)
                    GA_live[j] = gA_np
                    GB_live[j] = gB_np
                    en_l[ex] = (np.diag(gA_np) + np.diag(gB_np)) * W_d_norm2_np[ex]
                for ex, d_e in pending_dead:
                    en_l[ex] = np.asarray(d_e, dtype=np.float32) * W_d_norm2_np[ex]
                del pending_live, pending_dead, to_eval

            del W_g, W_u
            mx.clear_cache()

            # 3-Way Partition K / M / Z for layer L (dark/trivia Z -> strictly 0, NEVER folded!)
            mK_3, mM_3, _mZ_3 = partition_k_m_z(drop_l[None], en_l[None], z_drop_frac=z_drop_frac)
            mM = mM_3[0]

            # 4. Same-Rung Signed Twins (+) & Rivals (-) Fold on Student's Real `x_S` (Half-B Certified!)
            GA_q, GA_sc = pack_sym_int16(GA_live)
            GB_q, GB_sc = pack_sym_int16(GB_live)
            del GA_live, GB_live

            Dw_live_T = mx.swapaxes(W_d[mx.array(live_e.astype(np.uint32))], -1, -2)  # [Na, C, D]
            writes_cat, fold_st = solve_256_experts_fast_mlx(
                GA_q, GA_sc, GB_q, GB_sc, Dw_live_T, mK[live_e], mM[live_e], sym_map_mx, ridge_c=0.5,
            )
            imp_counts.append(fold_st["n_imp"])
            del W_d, Dw_live_T

            sw_new = pack_aligned(sw, drop_l, writes_cat, bias=None, bits=6, tile=tile)

            # 5. Illuminated-Only Same-Block `shared_expert.down_proj` on Student's Real `x_S`!
            #    Uses post-W_up `act0` so Reading + Writing stack cleanly with ZERO double-counting!
            dW_orig_np = None
            dW_up_mx = mx.array(dW_up_np).astype(mx.bfloat16) if dW_up_np is not None else None
            if use_shared_illum and L >= sh_min_layer:
                # Target ONLY illuminated (K | M) channels on student's x_S (dark trivia Z = 0!)
                keep_km = mK | mM
                w_km, _, _ = delete_writes(sw, ~keep_km)
                sw_km = pack_aligned(sw, ~keep_km, w_km, bias=None, bits=6, tile=tile)
                del w_km

                # Stream exact split-half shared Grams across ALL valid tokens in compact 2048-tok chunks!
                GA_sh = np.zeros((N_CHANNELS, N_CHANNELS), dtype=np.float64)
                GB_sh = np.zeros((N_CHANNELS, N_CHANNELS), dtype=np.float64)
                rhsA_sh = np.zeros((N_CHANNELS, D_MODEL), dtype=np.float64)
                rhsB_sh = np.zeros((N_CHANNELS, D_MODEL), dtype=np.float64)
                yB_sh_sq = 0.0

                for c_st in range(0, tot_valid, 2048):
                    c_ed = min(tot_valid, c_st + 2048)
                    xs_c = xS_all_mx[c_st:c_ed]
                    ix_c = mx.array(ix_all[c_st:c_ed].astype(np.uint32))
                    pr_c = mx.array(prob_all[c_st:c_ed])
                    sc_c = mx.array(sc_all[c_st:c_ed])[:, None]

                    y_km_c = mx.sum(sw_km(xs_c, ix_c).astype(mx.float32) * pr_c[:, :, None], axis=1)
                    y_fd_c = mx.sum(sw_new(xs_c, ix_c).astype(mx.float32) * pr_c[:, :, None], axis=1)
                    rem_c = (y_km_c - y_fd_c) * sc_c

                    g0_c = sh.gate_proj(xs_c)
                    u0_c = sh.up_proj(xs_c)
                    if dW_up_mx is not None:
                        u0_c = u0_c + xs_c @ dW_up_mx
                    act0_c = (g0_c.astype(mx.float32) * mx.sigmoid(g0_c.astype(mx.float32))) * u0_c.astype(mx.float32)
                    sc0_c = b.mlp._shared_expert_scale(xs_c).astype(mx.float32)
                    ash_c = act0_c * sc0_c * sc_c

                    isA_c = isA_all[c_st:c_ed]
                    iA = np.flatnonzero(isA_c)
                    iB = np.flatnonzero(~isA_c)
                    ops = []
                    if len(iA) > 0:
                        mA = mx.array(iA.astype(np.uint32))
                        aA, rA = ash_c[mA], rem_c[mA]
                        gA_s, rA_s = aA.T @ aA, aA.T @ rA
                        ops.extend([gA_s, rA_s])
                    else:
                        gA_s = rA_s = None
                    if len(iB) > 0:
                        mB = mx.array(iB.astype(np.uint32))
                        aB, rB = ash_c[mB], rem_c[mB]
                        gB_s, rB_s, yB_s = aB.T @ aB, aB.T @ rB, mx.sum(rB * rB)
                        ops.extend([gB_s, rB_s, yB_s])
                    else:
                        gB_s = rB_s = yB_s = None
                    mx.eval(*ops)
                    if gA_s is not None:
                        GA_sh += np.asarray(gA_s, dtype=np.float64)
                        rhsA_sh += np.asarray(rA_s, dtype=np.float64)
                    if gB_s is not None:
                        GB_sh += np.asarray(gB_s, dtype=np.float64)
                        rhsB_sh += np.asarray(rB_s, dtype=np.float64)
                        yB_sh_sq += float(yB_s.item())

                del sw_km
                dW_orig_np, _g_sh, _c_sh = solve_shared_parent_cpu(GA_sh, GB_sh, rhsA_sh, rhsB_sh, yB_sh_sq)
                if dW_orig_np is not None:
                    sh_acc_count += 1

            # 6. Install folded MLP block & advance STUDENT stream `h_S` on-policy to Layer L+1!
            dW_orig_mx = mx.array(dW_orig_np).astype(mx.bfloat16) if dW_orig_np is not None else None
            blk_new = PhiloA2MLPBlock(
                b.mlp, sw_new, None, None, None, None, None, dW_orig_mx,
                dead_expert_mask=None, dW_up_orig=dW_up_mx,
            )
            for bi in range(len(buckets)):
                yS = blk_new(xS_full_list[bi])
                hxS = hxS_list[bi]
                miS = miS_list[bi]
                h_next = hxS + (yS[..., None, :] * miS[..., None]).reshape(hxS.shape)
                mx.eval(h_next)
                h_S_list[bi] = h_next

            layers_payload[L] = dict(
                drop_l=drop_l,
                writes_new=writes_cat.astype(np.float16),
                es_p=np.zeros((0,), dtype=np.int32),
                cs_p=np.zeros((0,), dtype=np.int32),
                W0_A=np.zeros((D_MODEL, 0), dtype=np.float16),
                W0_B=np.zeros((0, D_MODEL), dtype=np.float16),
                W_d_prom=np.zeros((0, D_MODEL), dtype=np.float16),
                dW_orig=dW_orig_np,
                dW_up_orig=dW_up_np,
            )
            del xS_all_mx, hxS_list, xS_full_list, miS_list, blk_new, sw_new, b, sw, sh, att
            net.layers[L] = None
            gc.collect()
            mx.clear_cache()
            if (L + 1) % 4 == 0 or L == N_LAYERS - 1:
                wup_str = f"{wup_acc_count} (mean_g={np.mean(wup_gains):.2f})" if wup_gains else "0"
                print(
                    f"  [OnPol L{L:02d}/39] {time.monotonic()-tl:.1f}s (tot {time.monotonic()-t0:.1f}s) | "
                    f"twin_imp={fold_st['n_imp']:3d}/{len(live_e):3d} sh_acc={sh_acc_count} wup_acc={wup_str}",
                    flush=True,
                )

        del e, h_S_list, h_0_list
        gc.collect()
        mx.clear_cache()

    wall_s = round(time.monotonic() - t0, 1)
    moe_B = round(kept_ch * 3 * D_MODEL / 1e9, 4)
    sple_B = round((D_MODEL * 128 + 128) / 1e9, 5)
    total_32k_B = round(1.964 + sple_B + moe_B, 4)

    meta = dict(
        tag=tag,
        method="onpolicy_pure_neuron_tree_fold_zero_pcg",
        mask=str(mask_path),
        trails=str(CLEAN_69K_JSON),
        n_trails=len(trails),
        n_valid_tokens=tot_valid,
        n_tool_calls_in_trails=n_tc,
        n_think_close_in_trails=n_th,
        tile=int(tile),
        bits_routed=6,
        kept_channels=kept_ch,
        keep_pct=round(kept_ch / drop_all.size * 100.0, 3),
        moe_B=moe_B,
        total_32k_B=total_32k_B,
        z_drop_frac=z_drop_frac,
        use_shared_illum=use_shared_illum,
        use_wup_read_comp=use_wup_read_comp,
        mean_twin_imp_experts=round(float(np.mean(imp_counts)), 1),
        shared_down_accepted=sh_acc_count,
        shared_wup_read_comp_accepted=wup_acc_count,
        mean_wup_halfB_rel_gain=round(float(np.mean(wup_gains)), 4) if wup_gains else 0.0,
        build_s=wall_s,
    )
    save_a2_checkpoint(ckpt_dir, meta, layers_payload, structural_ple=sple_dict)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"build_{tag}.json").write_text(json.dumps(meta, indent=2))
    print(f"\n[ON-POLICY PURE TREE 3B BUILT] {total_32k_B:.3f}B in {wall_s}s -> {ckpt_dir}", flush=True)
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--fold", action="store_true")
    p.add_argument("--eval-all", action="store_true")
    p.add_argument("--mask", default=str(DEFAULT_MASK))
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p.add_argument("--tag", default="PURE_TREE_ONPOL_69K_T8_3B")
    p.add_argument("--tile", type=int, default=8)
    p.add_argument("--max-trails", type=int, default=56)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--z-drop-frac", type=float, default=0.50)
    p.add_argument("--no-wup", action="store_true")
    p.add_argument("--no-shared", action="store_true")
    p.add_argument("--g1-cap", type=int, default=2048)
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.fold:
        build_onpolicy_pure_tree_3b(
            Path(args.mask),
            Path(args.ckpt),
            tile=args.tile,
            max_trails=args.max_trails,
            max_seq_len=args.max_seq_len,
            z_drop_frac=args.z_drop_frac,
            use_wup_read_comp=not args.no_wup,
            use_shared_illum=not args.no_shared,
            tag=args.tag,
        )
    if args.eval_all:
        # 1. probe_fast + 15 blind micro-probes
        subprocess.run(
            [str(PY_BIN), "-Bu", str(THIS_DIR / "nt_pure_tree_3b.py"),
             "--probe-only", "--tag", args.tag, "--ckpt", str(args.ckpt)],
            check=True, cwd=str(THIS_DIR),
        )
        # 2. Help-Menu D1-D5 at BOTH T=0.0 and T=0.6!
        subprocess.run(
            [str(PY_BIN), "-Bu", str(THIS_DIR / "nt_help_menu_harness.py"),
             "--ckpt", str(args.ckpt), "--ple-off", "--temperature", "0.0"],
            check=True, cwd=str(THIS_DIR),
        )
        subprocess.run(
            [str(PY_BIN), "-Bu", str(THIS_DIR / "nt_help_menu_harness.py"),
             "--ckpt", str(args.ckpt), "--ple-off", "--temperature", "0.6", "--seed", "42"],
            check=True, cwd=str(THIS_DIR),
        )
        # 3. Genuine Multi-Step Topia G1 (seed 73)
        subprocess.run(
            [str(PY_BIN), "-Bu", str(THIS_DIR / "nt_pure_tree_3b.py"),
             "--eval-g1-one", str(args.ckpt), args.tag, str(args.g1_cap)],
            check=True, cwd=str(THIS_DIR),
        )


if __name__ == "__main__":
    main()
