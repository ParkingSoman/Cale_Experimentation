#!/usr/bin/env python3
"""Zero-Instantiation Analytical Reasoning Core X-Ray (`nt_find_core_xray.py`).

FINDS the reasoning core inside frozen Qwen4-35B-A3B without instantiating tasks,
curated pillars, or hand-designed primitives, using two task-agnostic physical lenses:

  Lens A — Pure Weight Wiring (0 tokens, 0 prompts):
    - Output Loop Coupling: how strongly each channel's write `d_{l,e,c}` feeds
      downstream internal computation (DeltaNet/FullAttn working memory + Router
      control doors) vs. direct vocabulary readout (`lm_head`).
    - Input Internal Ratio: how strongly each channel's read gate `g_{l,e,c}` reads
      internal state orthogonal to raw surface token embeddings (`embed_tokens`).

  Lens B — Cross-Context Reuse Breadth `B(l, e, c) = exp(H)` (0 curated tasks):
    - Streams N=64 unrelated sequences from existing broad on-disk pools
      (`coherent`, `native_think`, `selfplay`, `ultragen`; T=128 -> 8,192 tokens).
    - Computes exact dimensionless per-sequence consumer-weighted energy `E_s(l,e,c)`
      (ZERO `16x` `rev_value` depth bias!) and effective reuse breadth:
          p_s = E_s / sum_k E_k,   B = exp(-sum_s p_s log p_s) in [1, N],   b = B / N.
    - Memorized trivia / narrow domain heuristics out themselves automatically as
      spiky (`B ~ 1`); the universal core algorithm stays active across unrelated
      contexts (`B >> 1`).

  Analytical Core Size `k*(l)` (No Arbitrary <3B Cut!):
    - Measures Participation Ratio `k_PR(l)`, Spectral Entropy `k_H(l)`, Log-Spectrum
      Curvature Knee `k_knee(l)`, and natural Breadth bands (`b >= 0.5, 0.3, 0.2, 0.1`)
      across all 40 layers `L00..L39`, plus Lens A vs. Lens B agreement.

  Pure-Keep Causal Verification (Zero Folding, Zero Patching):
    - Evaluates pure deletion (`sPLE128`, `0` folding, `0` SGD) at the analytically
      discovered core size(s), comparing Universal Core & Pure-Weight Core against
      size-matched Spiky/Lookup (`low-B`) and Random controls on `probe_fast`,
      blind `S1-S5` interaction probes, and live `D1-D5` harness.

Usage:
  python3 nt_find_core_xray.py --self-test
  python3 nt_find_core_xray.py --measure
  python3 nt_find_core_xray.py --verify
  python3 nt_find_core_xray.py --run
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

D_MODEL = 2048
N_LAYERS = 40
N_EXPERTS = 256
N_CHANNELS = 512
TOTAL_CHANNELS = N_LAYERS * N_EXPERTS * N_CHANNELS  # 5,242,880

FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
IMP_DIR = FAST_OUT / "importance"
TRAILS_DIR = FAST_OUT / "trails"
OUT_DIR = FAST_OUT / "find_core_xray"
PULLBACK_PATH = IMP_DIR / "pullback_grams_f32.npz"
PY_BIN = THIS_DIR / "out/fast/env/bin/python"


# =============================================================================
# 1. Pure-CPU Analytical Math Primitives (Zero Hyperparameters)
# =============================================================================

def compute_reuse_breadth(E_seq: np.ndarray, eps: float = 1e-24) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact total energy, effective breadth B = exp(H) in [0, N], and active count.

    Args:
      E_seq: (..., N_seq) non-negative per-sequence causal energy.
    Returns:
      E_tot: (...), B_eff: (...), n_active: (...)
    """
    E = np.maximum(np.asarray(E_seq, dtype=np.float64), 0.0)
    E_tot = E.sum(axis=-1)
    n_active = (E > eps).sum(axis=-1).astype(np.int32)
    safe_tot = np.maximum(E_tot[..., None], eps)
    p = E / safe_tot
    # -sum p log p with 0 log 0 = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(p > eps, np.log(p), 0.0)
    H = -np.sum(p * log_p, axis=-1)
    B_eff = np.where(E_tot > eps, np.exp(np.clip(H, 0.0, 20.0)), 0.0)
    return E_tot, B_eff, n_active


def analytical_size_estimators(scores_1d: np.ndarray, eps: float = 1e-24) -> Dict[str, Any]:
    """Parameter-free natural size estimators for a non-negative 1D score vector."""
    s = np.maximum(np.asarray(scores_1d, dtype=np.float64).ravel(), 0.0)
    n = int(s.size)
    tot = float(s.sum())
    if tot <= eps:
        return dict(n_total=n, n_nonzero=0, k_PR=0, k_H=0, k_knee=0, k_e50=0, k_e80=0, k_e90=0)

    nz = int((s > eps).sum())
    # 1. Participation Ratio (Effective Rank): (sum s)^2 / sum(s^2)
    s2 = float(np.sum(s * s))
    k_pr = int(round((tot * tot) / max(s2, eps)))

    # 2. Spectral Entropy Effective Count: exp(-sum p log p)
    p = s[s > eps] / tot
    H = float(-np.sum(p * np.log(p)))
    k_h = int(round(math.exp(min(H, 20.0))))

    # 3. Exact Log-Spectrum Maximum-Curvature Knee (Kneedle distance to chord on sorted log1p curve)
    s_desc = np.sort(s)[::-1]
    nz_vals = s_desc[: max(nz, 2)]
    # Subsample up to 4096 points evenly on index so knee runs in <1ms even on 5.24M vectors
    if len(nz_vals) > 4096:
        grid = np.unique(np.round(np.geomspace(1, len(nz_vals), 4096)).astype(np.int64) - 1)
    else:
        grid = np.arange(len(nz_vals), dtype=np.int64)
    x = grid.astype(np.float64) / max(float(len(nz_vals) - 1), 1.0)
    y_raw = np.log(np.maximum(nz_vals[grid], nz_vals[grid[-1]] * 0.5 + eps))
    y_span = max(float(y_raw[0] - y_raw[-1]), 1e-12)
    y = (y_raw - y_raw[-1]) / y_span
    # Distance below the diagonal connecting (0, 1) -> (1, 0): d = (1 - x) - y
    # Wait: for a convex decaying curve (heavy core + long tail), the curve bends BELOW the chord
    # (1 - x) - y is maximized at the exact sharp drop from core to tail!
    dist = (1.0 - x) - y
    k_knee = int(grid[int(np.argmax(dist))]) + 1

    # 4. Cumulative energy milestones
    cs = np.cumsum(s_desc) / tot
    k_e50 = int(np.searchsorted(cs, 0.50)) + 1
    k_e80 = int(np.searchsorted(cs, 0.80)) + 1
    k_e90 = int(np.searchsorted(cs, 0.90)) + 1

    return dict(
        n_total=n,
        n_nonzero=nz,
        k_PR=k_pr,
        k_H=k_h,
        k_knee=k_knee,
        k_e50=k_e50,
        k_e80=k_e80,
        k_e90=k_e90,
    )


def select_global_tiles(score_3d: np.ndarray, total_channels: int, tile: int = 8) -> np.ndarray:
    """Exact global top-tile selection with ZERO layer quotas. Returns drop_3d (40, 256, 512) bool."""
    L, E, W = score_3d.shape
    total_channels = int((total_channels // tile) * tile)
    total_channels = max(tile, min(total_channels, L * E * W))
    n_slots = W // tile
    n_tiles_keep = total_channels // tile
    ord_c = np.argsort(-score_3d, axis=2)
    s_ord = np.take_along_axis(score_3d, ord_c, axis=2)
    t_scores = s_ord.reshape(L, E, n_slots, tile).sum(axis=3)
    flat = t_scores.ravel()
    top = np.argpartition(flat, flat.size - n_tiles_keep)[-n_tiles_keep:]
    t_keep = np.zeros(flat.size, dtype=bool)
    t_keep[top] = True
    n_t_e = t_keep.reshape(L, E, n_slots).sum(axis=2)
    drop = np.ones((L, E, W), dtype=bool)
    for l in range(L):
        for ex in np.flatnonzero(n_t_e[l] > 0):
            drop[l, ex, ord_c[l, ex, : int(n_t_e[l, ex]) * tile]] = False
    assert int((~drop).sum()) == total_channels, (int((~drop).sum()), total_channels)
    return drop


def params_for_channels(n_channels: int) -> Dict[str, float]:
    """Exact routed MoE params and standalone total params (with 40L backbone + sPLE128)."""
    moe_B = n_channels * 3.0 * D_MODEL / 1e9
    bb_B = 1.96426  # 40L untouched backbone + 32K raw core BPE + sPLE128
    return dict(
        channels=int(n_channels),
        keep_pct=round(n_channels / TOTAL_CHANNELS * 100.0, 3),
        moe_B=round(moe_B, 4),
        standalone_B=round(bb_B + moe_B, 4),
    )


def spearman_sample(a: np.ndarray, b: np.ndarray, n_sample: int = 200_000, seed: int = 7) -> float:
    """Fast exact rank correlation on a deterministic subsample of 5.24M channels."""
    fa = np.asarray(a, dtype=np.float64).ravel()
    fb = np.asarray(b, dtype=np.float64).ravel()
    if fa.size > n_sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(fa.size, size=n_sample, replace=False)
        fa, fb = fa[idx], fb[idx]
    ra = np.argsort(np.argsort(fa)).astype(np.float64)
    rb = np.argsort(np.argsort(fb)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = math.sqrt(float(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / max(den, 1e-24))


def load_uncurated_pool(n_per_pool: int = 16, seq_len: int = 128) -> Tuple[np.ndarray, List[str]]:
    """Load N=64 broad unrelated on-disk sequences (zero hand-crafted tasks or primitives!)."""
    pools = [
        ("coherent", TRAILS_DIR / "coherent_n256_T128.npy"),
        ("native_think", TRAILS_DIR / "native_think_n64_T256.npy"),
        ("selfplay", TRAILS_DIR / "selfplay_n64_T192.npy"),
        ("ultragen", TRAILS_DIR / "ultragen72_T512.npy"),
    ]
    seqs, labels = [], []
    for name, path in pools:
        arr = np.load(path)
        step = max(1, len(arr) // n_per_pool)
        picked = arr[::step][:n_per_pool, :seq_len].astype(np.int32)
        seqs.append(picked)
        labels.extend([name] * len(picked))
    ids = np.concatenate(seqs, axis=0)  # (64, 128)
    return ids, labels


# =============================================================================
# 2. Pure-CPU Self-Test
# =============================================================================

def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_find_core_xray.py ===", flush=True)
    N_seq = 64
    # Test 1: Universal vs Spiky Reuse Breadth
    E_univ = np.ones((1, N_seq), dtype=np.float64) * 2.0
    E_half = np.concatenate([np.ones((1, 32)) * 4.0, np.zeros((1, 32))], axis=1)
    E_spike = np.zeros((1, N_seq), dtype=np.float64)
    E_spike[0, 17] = 128.0  # EXACT same total energy as E_univ and E_half!
    E_all = np.concatenate([E_univ, E_half, E_spike], axis=0)
    Etot, Beff, nact = compute_reuse_breadth(E_all)
    assert np.allclose(Etot, 128.0), Etot
    assert abs(Beff[0] - 64.0) < 1e-6 and abs(Beff[1] - 32.0) < 1e-6 and abs(Beff[2] - 1.0) < 1e-6, Beff
    assert list(nact) == [64, 32, 1], nact
    print(f"  [PASS] Test 1: Reuse Breadth exact (univ={Beff[0]:.1f}, half={Beff[1]:.1f}, spiky={Beff[2]:.1f})", flush=True)

    # Test 2: Analytical Size Estimators on Synthetic Core + Tail Spectrum
    rng = np.random.default_rng(42)
    core = rng.uniform(8.0, 12.0, size=200)
    tail = rng.exponential(scale=0.05, size=9800)
    spec = np.concatenate([core, tail])
    est = analytical_size_estimators(spec)
    assert 150 <= est["k_PR"] <= 350, est
    assert 150 <= est["k_knee"] <= 350, est
    assert 180 <= est["k_e80"] <= 220, est
    print(f"  [PASS] Test 2: Analytical core size on true 200-ch core -> k_PR={est['k_PR']}, k_knee={est['k_knee']}, k_H={est['k_H']}", flush=True)

    # Test 3: Exact tile selection parity between Universal, Spiky, and Random
    fake_u = rng.uniform(0.0, 1.0, size=(4, 8, 64))
    fake_s = rng.uniform(0.0, 1.0, size=(4, 8, 64))
    d_u = select_global_tiles(fake_u, 256, tile=8)
    d_s = select_global_tiles(fake_s, 256, tile=8)
    assert int((~d_u).sum()) == 256 and int((~d_s).sum()) == 256
    print("  [PASS] Test 3: Exact tile-selection parameter parity verified", flush=True)

    # Test 4: On-disk uncurated pools load cleanly
    ids, labels = load_uncurated_pool(n_per_pool=16, seq_len=128)
    assert ids.shape == (64, 128) and len(labels) == 64 and PULLBACK_PATH.exists()
    print(f"  [PASS] Test 4: Uncurated pool loaded ({ids.shape}) + pullback Grams ready", flush=True)
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


# =============================================================================
# 3. Single-Pass M5 Metal Measurement: Lens A (0-Tok Weights) + Lens B (Breadth)
# =============================================================================

def run_measure(n_per_pool: int = 16, seq_len: int = 128, batch_size: int = 16) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk, fast_ram_guard, fast_resident
    from tree_roots import matrix
    from tree_run import worker

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    ids_np, pool_labels = load_uncurated_pool(n_per_pool=n_per_pool, seq_len=seq_len)
    N_seq, T = ids_np.shape
    N_tok = N_seq * T
    pos_ok = ((np.arange(N_tok) % T) > 0).astype(np.float32)
    seq_of_tok = np.repeat(np.arange(N_seq, dtype=np.int32), T)

    with np.load(PULLBACK_PATH) as pb:
        G_place_all = pb["G_place_pull"].astype(np.float32)
        G_router_all = pb["G_router_pull"].astype(np.float32)
        G_sh_all = pb["G_sh_pull"].astype(np.float32)
        G_exit_all = pb["G_exit_pull"].astype(np.float32)
        exit_scale = float(pb["exit_scale"])

    print(
        f"\n=== ZERO-INSTANTIATION ANALYTICAL CORE X-RAY ===\n"
        f"  Lens A: 0-token pure weight internal-loop wiring (read vs embed + write vs exit)\n"
        f"  Lens B: Cross-context Reuse Breadth B=exp(H) on {N_seq} unrelated seqs x {T} = {N_tok:,} toks\n"
        f"  Zero curated tasks, zero hand-designed primitives, zero rev_value depth bias!",
        flush=True,
    )

    # Compact float32 outputs across all 40 x 256 x 512 = 5.24M channels (~20MB each, ~120MB total)
    W_out_loop = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    W_out_ratio = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    W_in_embed = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    E_tot_all = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    B_eff_all = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    N_act_all = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.uint8)
    # Also track per-pool breadth (active in how many of the 4 completely distinct pools: 0..4)
    Pool_act_all = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.uint8)
    pool_id_of_seq = np.repeat(np.arange(4, dtype=np.int32), n_per_pool)

    with worker():
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(256 << 20)

        # 0. Compute exact Frobenius-normalized Embedding Gram G_embed (2048x2048) for Lens A Read Side (~1.5s)
        emb_mod = net.embed_tokens
        V = emb_mod.weight.shape[0]
        G_emb_acc = mx.zeros((D_MODEL, D_MODEL), dtype=mx.float32)
        n2_emb = 0.0
        for st in range(0, V, 16384):
            wb = matrix(emb_mod, st, min(V, st + 16384))
            G_emb_acc = G_emb_acc + (wb.T @ wb)
            n2_emb += float(mx.sum(wb * wb).item())
            mx.eval(G_emb_acc)
        G_embed_mx = 0.5 * (G_emb_acc + G_emb_acc.T) * (float(D_MODEL) / max(n2_emb, 1e-24))
        mx.eval(G_embed_mx)
        del G_emb_acc
        print(f"  [Init] G_embed built in {time.monotonic() - t0:.1f}s (tr={float(mx.trace(G_embed_mx).item()):.1f})", flush=True)

        # Initialize 4-stream state on all N_seq sequences in batches of `batch_size`
        h_chunks = []
        ids_chunks = []
        pos_mx = mx.broadcast_to(mx.arange(T)[None, None, :], (3, batch_size, T))
        for st in range(0, N_seq, batch_size):
            ed = min(N_seq, st + batch_size)
            z = mx.array(ids_np[st:ed])
            h_b = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(h_b)
            ids_chunks.append(z)
            h_chunks.append(h_b)

        for l in range(N_LAYERS):
            tl = time.monotonic()
            fast_ram_guard(15.0)
            b = net.layers[l]
            sw = b.mlp.switch_mlp
            att = b.linear_attn if b.is_linear else b.self_attn

            # 1. Forward all N_seq through layer l (capturing exact x, router idx/prob, rms_h + advancing h)
            x_parts, ix_parts, pr_parts, rms_parts = [], [], [], []
            for bi in range(len(h_chunks)):
                z = ids_chunks[bi]
                hc = h_chunks[bi]
                B_cur = int(hc.shape[0])
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
                a_in, ha, ia = b.attn_hyper_connection(hc)
                a_out = (
                    att(a_in, mask=None, cache=None)
                    if b.is_linear
                    else att(a_in, mask="causal", cache=None, position_ids=pos_mx[:, :B_cur])
                )
                x_c, hx_c, mi_c = b.mlp_hyper_connection(ha, write=(a_out, ia))
                idx_c, prob_c = _router_topk(b.mlp.gate(x_c), b.mlp.norm_topk_prob)
                rms_c = mx.sqrt(mx.mean(hx_c.astype(mx.float32) ** 2, axis=-1))
                y_c = b.mlp(x_c)
                h_next = hx_c + (y_c[..., None, :] * mi_c[..., None]).reshape(hx_c.shape)
                mx.eval(h_next, x_c, idx_c, prob_c, rms_c)
                h_chunks[bi] = h_next
                x_parts.append(x_c.reshape(-1, D_MODEL))
                ix_parts.append(np.asarray(idx_c, dtype=np.int32).reshape(-1, 8))
                pr_parts.append(np.asarray(prob_c, dtype=np.float32).reshape(-1, 8))
                rms_parts.append(np.asarray(rms_c, dtype=np.float32).reshape(-1))

            x_gpu = mx.concatenate(x_parts, axis=0)  # (N_tok, D) bf16
            ix_np = np.concatenate(ix_parts, axis=0)  # (N_tok, 8)
            pr_np = np.concatenate(pr_parts, axis=0)  # (N_tok, 8)
            rms_np = np.concatenate(rms_parts, axis=0)  # (N_tok,)
            del x_parts, ix_parts, pr_parts, rms_parts

            # Exact within-layer relative per-token sink cure (median=1.0 -> zero layer distortion!)
            med_rms = float(np.median(rms_np[pos_ok > 0]))
            tok_rel = np.where(pos_ok > 0, np.clip(med_rms / np.maximum(rms_np, 1e-4), 0.0, 4.0), 0.0).astype(np.float32)
            w_np = pr_np * tok_rel[:, None]

            # Group token hits by expert
            flat_ix = ix_np.ravel()
            order = np.argsort(flat_ix, kind="stable")
            splits = np.cumsum(np.bincount(flat_ix, minlength=N_EXPERTS))[:-1]
            rows = np.split(order, splits)
            w_flat = w_np.ravel()

            # Dimensionless consumer pullback Grams for layer l (ZERO rev_value depth bias!)
            G_loop_mx = mx.array(G_place_all[l] + G_router_all[l])
            G_ex_mx = mx.array(G_exit_all[l] * exit_scale)
            G_tot_mx = mx.array(G_place_all[l] + G_router_all[l] + G_sh_all[l] + exit_scale * G_exit_all[l])
            mx.eval(G_loop_mx, G_ex_mx, G_tot_mx)

            # Sweep 256 experts in batches of 16 on Metal GPU
            for st in range(0, N_EXPERTS, 16):
                sub = list(range(st, st + 16))
                g_m, u_m, d_m = _dequant_experts(sw, sub)  # (16, 512, D) float32

                # Lens A (0-token pure weight wiring): write loop vs exit + read embed alignment
                q_loop = mx.maximum(mx.sum((d_m @ G_loop_mx) * d_m, axis=-1), 0.0)
                q_exit = mx.maximum(mx.sum((d_m @ G_ex_mx) * d_m, axis=-1), 0.0)
                q_tot = mx.maximum(mx.sum((d_m @ G_tot_mx) * d_m, axis=-1), 0.0)
                q_ratio = q_loop / mx.maximum(q_loop + q_exit, 1e-18)
                g_norm2 = mx.maximum(mx.sum(g_m * g_m, axis=-1), 1e-18)
                q_emb_in = mx.maximum(mx.sum((g_m @ G_embed_mx) * g_m, axis=-1), 0.0) / g_norm2

                eval_list = [q_loop, q_ratio, q_emb_in, q_tot]
                batch_meta = []
                for j, ex in enumerate(sub):
                    r_idx = rows[ex]
                    if len(r_idx) == 0:
                        continue
                    we = w_flat[r_idx]
                    ok = we > 0.0
                    if not ok.any():
                        continue
                    tok_i = (r_idx[ok] // 8).astype(np.int32)
                    seq_i = seq_of_tok[tok_i]
                    we_mx = mx.array(we[ok], dtype=mx.float32)[:, None]
                    xe = x_gpu[mx.array(tok_i)].astype(mx.float32)
                    t_pre = xe @ g_m[j].T
                    z = (t_pre * mx.sigmoid(t_pre) * (xe @ u_m[j].T)) * we_mx
                    z2 = z * z  # (n_hits, 512)
                    # Vectorized per-sequence energy scatter on GPU: (N_seq, 512)
                    e_seq = mx.zeros((N_seq, N_CHANNELS), dtype=mx.float32).at[mx.array(seq_i)].add(z2)
                    # Scale by exact dimensionless consumer pullback q_tot[j] / N_tok
                    e_seq = e_seq * (q_tot[j][None, :] / float(pos_ok.sum()))
                    bi = len(eval_list)
                    eval_list.append(e_seq)
                    batch_meta.append((j, ex, bi))

                mx.eval(*eval_list)
                ql_np = np.asarray(eval_list[0], dtype=np.float32)
                qr_np = np.asarray(eval_list[1], dtype=np.float32)
                qe_np = np.asarray(eval_list[2], dtype=np.float32)
                W_out_loop[l, st : st + 16] = ql_np
                W_out_ratio[l, st : st + 16] = qr_np
                W_in_embed[l, st : st + 16] = qe_np

                for j, ex, bi in batch_meta:
                    es_np = np.asarray(eval_list[bi], dtype=np.float32).T  # (512, N_seq)
                    et, bf, na = compute_reuse_breadth(es_np)
                    E_tot_all[l, ex] = et.astype(np.float32)
                    B_eff_all[l, ex] = bf.astype(np.float32)
                    N_act_all[l, ex] = np.clip(na, 0, 255).astype(np.uint8)
                    # Count how many of the 4 completely distinct pools fired this channel
                    pool_e = es_np.reshape(N_CHANNELS, 4, n_per_pool).sum(axis=2)
                    Pool_act_all[l, ex] = (pool_e > 1e-24).sum(axis=1).astype(np.uint8)

                del eval_list, g_m, u_m, d_m

            net.layers[l] = None
            del x_gpu, G_loop_mx, G_ex_mx, G_tot_mx
            if (l + 1) % 8 == 0 or l == 0:
                b_l = B_eff_all[l]
                med_b = float(np.median(b_l[b_l > 0])) if (b_l > 0).any() else 0.0
                pct_b16 = float((b_l >= 16.0).mean() * 100.0)
                print(
                    f"  [X-Ray L{l:02d}/39] {time.monotonic() - tl:.1f}s (tot {time.monotonic() - t0:.1f}s) | "
                    f"active={(b_l > 0).mean()*100:.1f}% med_B={med_b:.1f}/{N_seq} B>=16:{pct_b16:.2f}%",
                    flush=True,
                )
            mx.clear_cache()

        del e, h_chunks, ids_chunks, G_embed_mx
        gc.collect()
        mx.clear_cache()

    # Build clean scores (ZERO arbitrary depth quotas!)
    b_norm = (B_eff_all / float(N_seq)).astype(np.float32)
    # Lens A: Pure 0-Token Weight Internal-Loop Score (reads orthogonal to surface tokens, writes into internal loop)
    emb_med = np.maximum(np.median(W_in_embed, axis=(1, 2), keepdims=True), 1e-12)
    in_internal = np.clip(1.0 / np.maximum(W_in_embed / emb_med, 0.25), 0.0, 4.0)
    # Normalize W_out_loop by within-layer median? NO — keep exact dimensionless pullback geometry,
    # and handle L39 (where G_loop=0) via natural exit coupling in a clean combined weight score!
    S_weight_loop = (W_out_loop * in_internal).astype(np.float32)
    # Lens B: Universal Core Score = Dimensionless Consumer Energy * Normalized Reuse Breadth
    S_universal = (E_tot_all * b_norm).astype(np.float32)
    # Matched Spiky/Lookup Control Score = Dimensionless Consumer Energy * (1 - b_norm)^2
    S_spiky = (E_tot_all * ((1.0 - b_norm) ** 2)).astype(np.float32)

    # Save full compact arrays for instant re-analysis & pure-keep verification!
    npz_path = OUT_DIR / "core_xray_arrays.npz"
    np.savez_compressed(
        npz_path,
        W_out_loop=W_out_loop,
        W_out_ratio=W_out_ratio,
        W_in_embed=W_in_embed,
        E_tot=E_tot_all,
        B_eff=B_eff_all,
        N_act=N_act_all,
        Pool_act=Pool_act_all,
        S_weight_loop=S_weight_loop,
        S_universal=S_universal,
        S_spiky=S_spiky,
    )

    # =========================================================================
    # Analytical Summary: Natural Core Size, Breadth Bands, Layer Shape, Agreement
    # =========================================================================
    breadth_bands = {}
    for label, mask in [
        ("silent_B==0", B_eff_all <= 1e-9),
        ("spiky_0<B<2", (B_eff_all > 1e-9) & (B_eff_all < 2.0)),
        ("narrow_2<=B<8", (B_eff_all >= 2.0) & (B_eff_all < 8.0)),
        ("moderate_8<=B<16", (B_eff_all >= 8.0) & (B_eff_all < 16.0)),
        ("broad_16<=B<32", (B_eff_all >= 16.0) & (B_eff_all < 32.0)),
        ("universal_B>=32", B_eff_all >= 32.0),
        ("all_4_pools", Pool_act_all == 4),
    ]:
        cnt = int(mask.sum())
        e_share = float(E_tot_all[mask].sum() / max(float(E_tot_all.sum()), 1e-24))
        breadth_bands[label] = dict(
            **params_for_channels(cnt),
            energy_share_pct=round(e_share * 100.0, 2),
        )

    # Cumulative breadth thresholds (B >= T)
    cum_breadth = {}
    for thr in (48, 32, 24, 16, 12, 8, 4):
        m = B_eff_all >= float(thr)
        cnt = int(m.sum())
        e_share = float(E_tot_all[m].sum() / max(float(E_tot_all.sum()), 1e-24))
        cum_breadth[f"B>={thr}"] = dict(
            **params_for_channels(cnt),
            energy_share_pct=round(e_share * 100.0, 2),
        )

    # Global & Layer-by-Layer Parameter-Free Analytical Core Sizes!
    global_est = dict(
        S_universal=analytical_size_estimators(S_universal),
        E_tot=analytical_size_estimators(E_tot_all),
        B_eff=analytical_size_estimators(B_eff_all),
        S_weight_loop_L0_38=analytical_size_estimators(S_weight_loop[:39]),
    )
    for k, v in global_est.items():
        v["k_PR_params"] = params_for_channels(v["k_PR"])
        v["k_knee_params"] = params_for_channels(v["k_knee"])
        v["k_e80_params"] = params_for_channels(v["k_e80"])

    layer_profile = []
    sum_k_pr_layers = 0
    sum_k_knee_layers = 0
    for l in range(N_LAYERS):
        est_l = analytical_size_estimators(S_universal[l])
        sum_k_pr_layers += est_l["k_PR"]
        sum_k_knee_layers += est_l["k_knee"]
        b16 = int((B_eff_all[l] >= 16.0).sum())
        b32 = int((B_eff_all[l] >= 32.0).sum())
        layer_profile.append(dict(
            layer=l,
            k_PR=est_l["k_PR"],
            k_PR_pct=round(est_l["k_PR"] / (N_EXPERTS * N_CHANNELS) * 100.0, 2),
            k_knee=est_l["k_knee"],
            k_knee_pct=round(est_l["k_knee"] / (N_EXPERTS * N_CHANNELS) * 100.0, 2),
            B_ge16=b16,
            B_ge16_pct=round(b16 / (N_EXPERTS * N_CHANNELS) * 100.0, 2),
            B_ge32=b32,
            E_sum=round(float(E_tot_all[l].sum()), 4),
            U_sum=round(float(S_universal[l].sum()), 4),
        ))

    # Lens A (0-token weights) vs Lens B (Reuse Breadth) Agreement!
    # Exclude L39 where G_loop=0 by construction
    corr_w_u = spearman_sample(S_weight_loop[:39], S_universal[:39])
    corr_w_b = spearman_sample(S_weight_loop[:39], B_eff_all[:39])
    corr_w_e = spearman_sample(S_weight_loop[:39], E_tot_all[:39])
    corr_emb_b = spearman_sample(W_in_embed[:39], B_eff_all[:39])
    # Top-2% overlap between 0-token weight core and Universal core (random baseline = 2.0%)
    k2 = int(0.02 * S_universal[:39].size)
    top_w = np.argpartition(S_weight_loop[:39].ravel(), -k2)[-k2:]
    top_u = np.argpartition(S_universal[:39].ravel(), -k2)[-k2:]
    overlap_2pct = len(np.intersect1d(top_w, top_u)) / float(k2) * 100.0

    # Compare 8-layer band shares of analytical core vs old Law3 depth-biased mask!
    k_pr_arr = np.array([r["k_PR_pct"] for r in layer_profile])
    b16_arr = np.array([r["B_ge16_pct"] for r in layer_profile])
    bands_kpr = [round(float(k_pr_arr[i : i + 8].mean()), 2) for i in range(0, 40, 8)]
    bands_b16 = [round(float(b16_arr[i : i + 8].mean()), 2) for i in range(0, 40, 8)]

    report = dict(
        wall_s=round(time.monotonic() - t0, 1),
        n_seq=N_seq,
        seq_len=T,
        n_tok=N_tok,
        breadth_bands=breadth_bands,
        cum_breadth=cum_breadth,
        global_analytical_sizes=global_est,
        sum_layer_k_PR=params_for_channels(sum_k_pr_layers),
        sum_layer_k_knee=params_for_channels(sum_k_knee_layers),
        bands_8L_k_PR_pct=bands_kpr,
        bands_8L_Bge16_pct=bands_b16,
        lensA_vs_lensB=dict(
            spearman_weight_vs_universal=round(corr_w_u, 4),
            spearman_weight_vs_breadth=round(corr_w_b, 4),
            spearman_weight_vs_energy=round(corr_w_e, 4),
            spearman_embed_read_vs_breadth=round(corr_emb_b, 4),
            top2pct_overlap_pct=round(overlap_2pct, 2),
            random_overlap_baseline_pct=2.0,
        ),
        layer_profile=layer_profile,
    )
    (OUT_DIR / "analytical_core_report.json").write_text(json.dumps(report, indent=2))

    # Print crystal-clear plain-English tables!
    print("\n================ ANALYTICAL CORE DISCOVERY REPORT ================", flush=True)
    print(f"Wall time: {report['wall_s']}s | {N_seq} unrelated seqs x {T} toks = {N_tok:,} toks", flush=True)
    print("\n1. REUSE BREADTH BANDS (Spiky Memorization vs Universal Core):", flush=True)
    for k, v in breadth_bands.items():
        print(
            f"   {k:18s}: {v['channels']:9,d} ch ({v['keep_pct']:6.3f}%) | "
            f"MoE={v['moe_B']:6.3f}B | EnergyShare={v['energy_share_pct']:5.2f}%",
            flush=True,
        )
    print("\n2. CUMULATIVE BREADTH THRESHOLDS (Keep all channels with B >= T):", flush=True)
    for k, v in cum_breadth.items():
        print(
            f"   {k:8s}: {v['channels']:9,d} ch ({v['keep_pct']:6.3f}%) | "
            f"MoE={v['moe_B']:6.3f}B (Total={v['standalone_B']:.3f}B) | Energy={v['energy_share_pct']:5.2f}%",
            flush=True,
        )
    print("\n3. PARAMETER-FREE ANALYTICAL CORE SIZE (Zero Arbitrary Cut!):", flush=True)
    su = global_est["S_universal"]
    print(f"   Global Universal k_PR  : {su['k_PR']:9,d} ch ({su['k_PR_params']['keep_pct']:5.3f}%) | MoE={su['k_PR_params']['moe_B']:.3f}B (Total={su['k_PR_params']['standalone_B']:.3f}B)", flush=True)
    print(f"   Global Universal k_knee: {su['k_knee']:9,d} ch ({su['k_knee_params']['keep_pct']:5.3f}%) | MoE={su['k_knee_params']['moe_B']:.3f}B (Total={su['k_knee_params']['standalone_B']:.3f}B)", flush=True)
    print(f"   Sum-of-Layers k_PR(l)  : {report['sum_layer_k_PR']['channels']:9,d} ch ({report['sum_layer_k_PR']['keep_pct']:5.3f}%) | MoE={report['sum_layer_k_PR']['moe_B']:.3f}B (Total={report['sum_layer_k_PR']['standalone_B']:.3f}B)", flush=True)
    print(f"   Sum-of-Layers k_knee(l): {report['sum_layer_k_knee']['channels']:9,d} ch ({report['sum_layer_k_knee']['keep_pct']:5.3f}%) | MoE={report['sum_layer_k_knee']['moe_B']:.3f}B (Total={report['sum_layer_k_knee']['standalone_B']:.3f}B)", flush=True)
    print(f"   8-Layer Band Shape k_PR (L0-7..L32-39): {bands_kpr}%", flush=True)
    print(f"   8-Layer Band Shape B>=16 (L0-7..L32-39): {bands_b16}%", flush=True)
    print("\n4. LENS A (0-TOKEN PURE WEIGHTS) vs LENS B (REUSE BREADTH) AGREEMENT:", flush=True)
    print(f"   {report['lensA_vs_lensB']}", flush=True)
    print("==================================================================\n", flush=True)
    return report


# =============================================================================
# 4. Pure-Keep Causal Verification (Zero Folding, Zero Patching!)
# =============================================================================

def eval_one_mask(tag: str, mask_path: Path, tile: int = 8, run_harness: bool = False) -> Dict[str, Any]:
    """Subprocess-isolated pure-delete evaluation (`sPLE128`, 0 folding, 0 SGD)."""
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, fast_resident, probe_fast
    from nt_pack import pack_aligned
    from nt_sub3b_a2_v3 import PhiloA2MLPBlock
    from nt_tool_audit import _eval_probes_on_engine, _install_sple128_on_net, build_micro_probes
    from rung_delete import delete as delete_writes
    from tree_run import worker

    t0 = time.monotonic()
    drop_all = np.load(mask_path)["drop"].astype(bool)
    keep_ch = int((~drop_all).sum())
    kl = (~drop_all).mean(axis=(1, 2)) * 100.0
    bands_pct = [round(float(kl[i : i + 8].mean()), 2) for i in range(0, 40, 8)]
    l36_39 = round(float(kl[36:].mean()), 2)
    probes = build_micro_probes()

    harness_summary = None
    with worker():
        ref = ensure_ref_probs()
        e = fast_resident()
        net = e.model.model
        mx.set_cache_limit(64 << 20)
        _install_sple128_on_net(net)
        e._ple_off = True

        for li in range(N_LAYERS):
            blk = net.layers[li]
            orig_mlp = blk.mlp
            dl = drop_all[li]
            writes_init, _, _ = delete_writes(orig_mlp.switch_mlp, dl)
            sw_del = pack_aligned(orig_mlp.switch_mlp, dl, writes_init, bias=None, bits=6, tile=tile)
            blk["mlp"] = PhiloA2MLPBlock(orig_mlp, sw_del, None, None, None, None, None, None, dead_expert_mask=None)
            del orig_mlp
        gc.collect()
        mx.clear_cache()

        pr = probe_fast(e, ref)
        res = _eval_probes_on_engine(e, probes, do_rollouts=True, prefill_step_size=1024)

        if run_harness:
            import tempfile
            from nt_help_menu_harness import build_demo_tasks, run_help_session
            tasks = build_demo_tasks()
            rows = []
            for task in tasks:
                with tempfile.TemporaryDirectory(prefix=f"ws_{task['id']}_") as td:
                    ws = Path(td)
                    for rel, body in task["files"].items():
                        fp = ws / rel
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_text(body, encoding="utf-8")
                    sess = run_help_session(
                        e, task["prompt"], ws,
                        help_only=False, max_turns=8, temperature=0.0, verbose=False,
                    )
                    passed, detail = task["verify"](ws, sess["final_reply"])
                    rows.append(dict(id=task["id"], passed=bool(passed), verify_detail=detail, **sess))
            (OUT_DIR / f"harness_{tag}.json").write_text(json.dumps(rows, indent=2))
            n_pass = sum(1 for r in rows if r["passed"])
            calls = sum(r.get("n_exec_calls", 0) + r.get("n_help_calls", 0) for r in rows)
            harness_summary = dict(
                passed=f"{n_pass}/{len(rows)}",
                total_calls=int(calls),
                tasks={
                    r["id"]: dict(
                        passed=r["passed"],
                        calls=r.get("n_exec_calls", 0) + r.get("n_help_calls", 0),
                        ok_calls=r.get("n_ok_calls", 0),
                        detail=r.get("verify_detail", "")[:140],
                    )
                    for r in rows
                },
            )
            print(f"    [Harness {tag}] passed={harness_summary['passed']} total_calls={calls}", flush=True)

        del e
        gc.collect()
        mx.clear_cache()

    wall_s = round(time.monotonic() - t0, 1)
    sm = res["summary"]
    out = dict(
        tag=tag,
        mask=str(mask_path),
        **params_for_channels(keep_ch),
        bands_8L_pct=bands_pct,
        L36_39_pct=l36_39,
        probe_fast=pr,
        tool_probes=sm,
        harness=harness_summary,
        wall_s=wall_s,
    )
    (OUT_DIR / f"eval_{tag}.json").write_text(json.dumps(out, indent=2))
    print(
        f"  [{tag:28s}] {out['keep_pct']:5.2f}% ({out['moe_B']:.3f}B MoE) L36-39={l36_39:4.2f}% | "
        f"KL={pr['kl']:.4f} hits={pr['hits']:3d}/{pr['total']} | "
        f"ToolGood={sm['overall_p_good']:.3f} (bad={sm['overall_p_bad']:.3f}) "
        f"S1={sm['S1_Schema']['mean_p_good']:.2f} S2={sm['S2_CopyOutput']['mean_p_good']:.2f} "
        f"S3={sm['S3_ErrorPivot']['mean_p_good']:.2f} S4={sm['S4_Syntax']['mean_p_good']:.2f} "
        f"S5={sm['S5_State']['mean_p_good']:.2f} Roll={sm.get('rollout_pass')} ({wall_s}s)",
        flush=True,
    )
    return out


def select_per_layer_tiles(score_3d: np.ndarray, layer_channels: List[int], tile: int = 8) -> np.ndarray:
    """Keep exact `layer_channels[l]` channels (rounded to tile) in each layer l using score_3d[l]."""
    L, E, W = score_3d.shape
    n_slots = W // tile
    drop = np.ones((L, E, W), dtype=bool)
    for l in range(L):
        k_ch = max(tile, min((int(layer_channels[l]) // tile) * tile, E * W))
        n_t = k_ch // tile
        ord_c = np.argsort(-score_3d[l], axis=1)
        s_ord = np.take_along_axis(score_3d[l], ord_c, axis=1)
        t_scores = s_ord.reshape(E, n_slots, tile).sum(axis=2)
        flat = t_scores.ravel()
        top = np.argpartition(flat, flat.size - n_t)[-n_t:]
        t_keep = np.zeros(flat.size, dtype=bool)
        t_keep[top] = True
        n_t_e = t_keep.reshape(E, n_slots).sum(axis=1)
        for ex in np.flatnonzero(n_t_e > 0):
            drop[l, ex, ord_c[ex, : int(n_t_e[ex]) * tile]] = False
    return drop


def run_verify(tile: int = 8) -> Dict[str, Any]:
    """Build masks directly at the analytically discovered per-layer knees & run pure-keep controls!"""
    npz_path = OUT_DIR / "core_xray_arrays.npz"
    rep_path = OUT_DIR / "analytical_core_report.json"
    assert npz_path.exists() and rep_path.exists(), "Run --measure first!"

    rep = json.loads(rep_path.read_text())
    with np.load(npz_path) as d:
        S_universal = d["S_universal"].astype(np.float64)
        S_spiky = d["S_spiky"].astype(np.float64)
        B_eff = d["B_eff"].astype(np.float64)
        E_tot = d["E_tot"].astype(np.float64)
        S_weight = d["S_weight_loop"].astype(np.float64)

    if S_weight[39].max() <= 1e-12:
        S_weight[39] = float(np.median(S_weight[38]))

    # Exact scale-invariant per-layer analytical knees `k_knee(l)` from the X-Ray!
    k_knee_layers = [int(r["k_knee"]) for r in rep["layer_profile"]]
    k_half_layers = [max(tile, int(round(0.50 * k))) for k in k_knee_layers]
    k_qtr_layers = [max(tile, int(round(0.25 * k))) for k in k_knee_layers]
    k_2x_layers = [min(N_EXPERTS * N_CHANNELS, int(round(2.0 * k))) for k in k_knee_layers]

    tot_knee = sum((k // tile) * tile for k in k_knee_layers)
    print(
        f"\n=== PURE-KEEP CAUSAL VERIFICATION (ZERO FOLDING, ZERO PATCHING) ===\n"
        f"  Natural Per-Layer Knee sum_l k_knee(l): {tot_knee:,} ch ({params_for_channels(tot_knee)})\n"
        f"  Testing exact knee + matched controls (PureBreadth, 0-Tok Weight, Spiky, Random)\n"
        f"  plus natural cliff ladder (0.25x, 0.5x, 1.0x, 2.0x knee) — ALL pure delete!",
        flush=True,
    )

    rng = np.random.default_rng(123)
    rand_score = rng.uniform(0.0, 1.0, size=S_universal.shape)

    masks_to_eval: List[Tuple[str, np.ndarray, bool]] = [
        # Core comparison at exact analytical sum_l k_knee(l) (~3.29%, 1.06B MoE) — ZERO arbitrary cut!
        ("UnivCore_1xKnee", select_per_layer_tiles(S_universal, k_knee_layers, tile=tile), True),
        ("PureEnergy_1xKnee", select_per_layer_tiles(E_tot, k_knee_layers, tile=tile), False),
        ("PureBreadth_1xKnee", select_per_layer_tiles(B_eff, k_knee_layers, tile=tile), False),
        ("Weight0Tok_1xKnee", select_per_layer_tiles(S_weight, k_knee_layers, tile=tile), False),
        ("CtrlSpiky_1xKnee", select_per_layer_tiles(S_spiky, k_knee_layers, tile=tile), True),
        ("CtrlRand_1xKnee", select_per_layer_tiles(rand_score, k_knee_layers, tile=tile), False),
        # Natural cliff ladder around the analytical knee (0.25x = 0.82%, 0.5x = 1.64%, 2.0x = 6.57%)
        ("UnivCore_0p25xKnee", select_per_layer_tiles(S_universal, k_qtr_layers, tile=tile), False),
        ("UnivCore_0p50xKnee", select_per_layer_tiles(S_universal, k_half_layers, tile=tile), False),
        ("UnivCore_2p00xKnee", select_per_layer_tiles(S_universal, k_2x_layers, tile=tile), True),
    ]

    results = {}
    for tag, drop_3d, do_harness in masks_to_eval:
        mp = OUT_DIR / f"mask_{tag}.npz"
        np.savez_compressed(mp, drop=drop_3d)
        cmd = [str(PY_BIN), "-Bu", str(Path(__file__).resolve()), "--eval-one", tag, str(mp), str(tile)]
        if do_harness:
            cmd.append("--harness")
        subprocess.run(cmd, check=True, cwd=str(THIS_DIR))
        results[tag] = json.loads((OUT_DIR / f"eval_{tag}.json").read_text())

    (OUT_DIR / "verify_summary.json").write_text(json.dumps(results, indent=2))
    print("\n[VERIFY COMPLETE] Saved ->", OUT_DIR / "verify_summary.json", flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--eval-one", nargs=3, metavar=("TAG", "MASK_NPZ", "TILE"))
    p.add_argument("--harness", action="store_true")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.eval_one:
        tag, mp, tile = args.eval_one
        eval_one_mask(tag, Path(mp), tile=int(tile), run_harness=args.harness)
        return
    if args.measure or args.run:
        run_measure()
    if args.verify or args.run:
        run_verify()


if __name__ == "__main__":
    main()
