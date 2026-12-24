#!/usr/bin/env python3
"""Surgical `L12-19` Executive-Heart Lab (`nt_heart_lab.py`).

Reloads our proven `<3B` checkpoint (`ckpt_av1b_clean_R1_sink_k24_r50`, keeping `L00-11` and
`L20-39` 100% `<3B` student!) and rebuilds ONLY the causally proven 8-layer master band `L12-19`
under exact `PLE=ON`, zero SGD, zero band-aid traces (`diverse_8pillar_v1.json`, deduped) to
answer 2 exact first-principles questions in ~3 min/arm:

  1. What exact SwiGLU channel width in `L12-19` (`7,680` / `11,520` / `16,384` ch/layer) drops
     `rel_chol` from `0.82` -> `< 0.65` and fixes ALL THREE Write-Side microscope probes
     (`P1C_LongNum_8Digit`, `P2_URL_Copy_Fetch`, `P3_STDERR_Pivot`)?
  2. Within that exact budget, does thick-expert pullback selection (`max_tiles_per_expert=4` or `8`)
     beat uniform-wide (`max_tiles_per_expert=2` -> 256 live experts at 64ch) under `R1_sink_k24`
     vs `R1_sink_all`?

Optionally runs full `V1-V12` playgrounds (`--playgrounds`) on any arm that passes 3/3 probes!

Usage:
  python3 nt_heart_lab.py --self-test
  out/fast/env/bin/python -Bu nt_heart_lab.py --ckpt ... --ch-per-layer 8192 --max-tiles 4 --mode sink_topk --tag heart_8k_t4_k24
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TREE_WAIT", "1")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nt_clean_sub3b import select_ragged_tiles_for_layer
from nt_routing_bakeoff import _load_balanced_buckets, solve_split_half_dense_cholesky
from nt_routing_xray import D_MODEL, DEFAULT_CORPUS, FAST_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS

HEART_OUT = FAST_OUT / "avengers_fp/heart_lab"


def compute_fast_pullback_energy_layer(
    sw_orig: Any,
    x_list: Sequence[Any],
    lg_list: Sequence[Any],
    sc_list: Sequence[Any],
    G_pull_L: Optional[np.ndarray],
) -> np.ndarray:
    """Exact on-policy pullback-weighted L2 neuron energy for one layer (`~1.5s/layer` on M5 Metal).

    `score[e, c] = sqrt(sum_t (w_t * p_{t,e} * a_{t,e,c})^2 * (d_{e,c}^T G_pull[L] d_{e,c}))`.
    100% general, zero task-specific heuristics!
    """
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk

    G_mx = mx.array(G_pull_L.astype(np.float32)) if G_pull_L is not None else None
    act_sq = np.zeros((N_EXPERTS, N_CHANNELS), dtype=np.float64)

    # Pre-extract top-8 routed indices & scaled probabilities on CPU once
    chunks = []
    for xc, lg_flat, sc_flat in zip(x_list, lg_list, sc_list):
        x_flat = xc.reshape(-1, D_MODEL)
        idx_o, prob_o = _router_topk(lg_flat, True)
        pw = prob_o.astype(mx.float32) * sc_flat.astype(mx.float32)
        mx.eval(idx_o, pw)
        chunks.append((x_flat, np.asarray(idx_o, dtype=np.int32), np.asarray(pw, dtype=np.float32)))

    for lo_e in range(0, N_EXPERTS, 32):
        hi_e = min(N_EXPERTS, lo_e + 32)
        sub_e = list(range(lo_e, hi_e))
        g_m, u_m, d_m = _dequant_experts(sw_orig, sub_e)  # each (32, 512, 2048)
        d_f = d_m.astype(mx.float32)
        if G_mx is not None:
            dG = mx.matmul(d_f, G_mx)
            dn_sq = mx.maximum(mx.sum(dG * d_f, axis=-1), 0.0)
        else:
            dn_sq = mx.sum(d_f * d_f, axis=-1)
        mx.eval(g_m, u_m, dn_sq)
        dn_sq_np = np.asarray(dn_sq, dtype=np.float64)

        loc_sq = np.zeros((hi_e - lo_e, N_CHANNELS), dtype=np.float64)
        for x_flat, ix_np, pw_np in chunks:
            m_blk = (ix_np >= lo_e) & (ix_np < hi_e)
            if not m_blk.any():
                continue
            t_ids, k_ids = np.nonzero(m_blk)
            e_ids = ix_np[t_ids, k_ids] - lo_e
            w_ids = pw_np[t_ids, k_ids]
            order = np.argsort(e_ids)
            e_s, t_s, w_s = e_ids[order], t_ids[order], w_ids[order]
            uniq_e, st_e, ln_e = np.unique(e_s, return_index=True, return_counts=True)
            for ue, stu, lnu in zip(uniq_e, st_e, ln_e):
                xs = x_flat[mx.array(t_s[stu : stu + lnu], dtype=mx.int32)]
                ws = mx.array(w_s[stu : stu + lnu], dtype=mx.float32)[:, None]
                g = (xs.astype(mx.bfloat16) @ g_m[int(ue)].T.astype(mx.bfloat16)).astype(mx.float32)
                u = (xs.astype(mx.bfloat16) @ u_m[int(ue)].T.astype(mx.bfloat16)).astype(mx.float32)
                a = (g * mx.sigmoid(g) * u) * ws
                s2 = mx.sum(a * a, axis=0)
                mx.eval(s2)
                loc_sq[int(ue)] += np.asarray(s2, dtype=np.float64)
        act_sq[lo_e:hi_e] = np.sqrt(np.maximum(loc_sq * dn_sq_np, 0.0))
        del g_m, u_m, d_m, d_f, dn_sq

    return act_sq.astype(np.float32)


def _symmetric_sqrt_psd(G: np.ndarray) -> np.ndarray:
    """Return symmetric matrix square root `G^{1/2}` for PSD `(D, D)` pullback Gram."""
    Gs = 0.5 * (G.astype(np.float64) + G.astype(np.float64).T)
    ev, V = np.linalg.eigh(Gs)
    ev = np.maximum(ev, 0.0)
    return (V * np.sqrt(ev)[None, :] @ V.T).astype(np.float32)


def compute_shared_residualized_marginal_scores_np(
    H_ec: np.ndarray,           # (N, E, C) routed weighted activations (sparse across E)
    Y_star: np.ndarray,         # (N, D) target weighted teacher output
    S_sh: Optional[np.ndarray], # (N, F_sh) shared_expert activations (or None)
    G_pull: Optional[np.ndarray] = None,  # (D, D) PSD consumer pullback metric
    *,
    sh_ridge_frac: float = 0.05,
    ch_ridge_frac: float = 0.05,
) -> np.ndarray:
    """Pure-NumPy exact reference for Shared-Residualized Marginal Pullback channel selection.

    1. Projects out what the free dense `shared_expert` (`S_sh`) already explains:
         `R_s = Y_star - S_sh (S_sh^T S_sh + lam_s I)^{-1} S_sh^T Y_star`.
    2. Scores every candidate routed channel `(e, c)` by its exact 1-step marginal reduction
       in `G_pull`-weighted squared error after optimal refit:
         `Delta_{e,c} = || (h_{e,c}^T R_s) G_pull^{1/2} ||_2^2 / (||h_{e,c}||_2^2 + tau)`.
    """
    Y64 = Y_star.astype(np.float64)
    if S_sh is not None and S_sh.shape[1] > 0:
        S64 = S_sh.astype(np.float64)
        Gs = S64.T @ S64
        tr = max(float(np.trace(Gs)) / S64.shape[1], 1e-12)
        lam = float(sh_ridge_frac) * tr + 1e-6
        Gs[np.diag_indices(S64.shape[1])] += lam
        Ws = np.linalg.solve(Gs, S64.T @ Y64)
        R = Y64 - S64 @ Ws
    else:
        R = Y64
    RG = (R @ _symmetric_sqrt_psd(G_pull).astype(np.float64)) if G_pull is not None else R

    N, E, C = H_ec.shape
    H_flat = H_ec.reshape(N, E * C).astype(np.float64)
    n2 = np.sum(H_flat * H_flat, axis=0)  # (E*C,)
    pos = n2[n2 > 1e-12]
    tau = float(ch_ridge_frac) * (float(np.median(pos)) if pos.size > 0 else 1.0) + 1e-8
    C_mat = H_flat.T @ RG  # (E*C, D)
    num = np.sum(C_mat * C_mat, axis=1)
    delta = np.maximum(num / (n2 + tau), 0.0)
    return np.sqrt(delta).reshape(E, C).astype(np.float32)


def compute_shared_residualized_marginal_layer(
    sw_orig: Any,
    x_list: Sequence[Any],
    lg_list: Sequence[Any],
    sc_list: Sequence[Any],
    ystar_list: Sequence[Any],
    act0_list: Optional[Sequence[Any]],
    G_pull_L: Optional[np.ndarray],
    *,
    sh_ridge_frac: float = 0.05,
    ch_ridge_frac: float = 0.05,
) -> np.ndarray:
    """Fast M5 Metal exact Shared-Residualized Marginal Pullback selector (`~2s/layer`).

    Never wastes scarce routed `<3B` MoE capacity duplicating what `shared_expert` already covers,
    and weights every candidate channel by exact downstream consumer sensitivity `G_pull_L`!
    """
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk

    # 1. Fit cheap (512 x 512) shared_expert ridge projection & residualize Y* -> R_s
    W_sh_mx = None
    if act0_list is not None and len(act0_list) == len(ystar_list):
        F_sh = int(act0_list[0].shape[-1])
        Gs = np.zeros((F_sh, F_sh), dtype=np.float64)
        Bs = np.zeros((F_sh, D_MODEL), dtype=np.float64)
        for s_b, y_b in zip(act0_list, ystar_list):
            sf = s_b.astype(mx.float32)
            yf = y_b.astype(mx.float32)
            gb = sf.T @ sf
            bb = sf.T @ yf
            mx.eval(gb, bb)
            Gs += np.asarray(gb, dtype=np.float64)
            Bs += np.asarray(bb, dtype=np.float64)
        tr = max(float(np.trace(Gs)) / max(F_sh, 1), 1e-12)
        Gs[np.diag_indices(F_sh)] += float(sh_ridge_frac) * tr + 1e-6
        W_sh_np = np.linalg.solve(Gs, Bs).astype(np.float32)
        W_sh_mx = mx.array(W_sh_np, dtype=mx.float32)

    L_G_mx = mx.array(_symmetric_sqrt_psd(G_pull_L), dtype=mx.float32) if G_pull_L is not None else None

    # 2. Precompute per-bucket residualized `RG_b = (Y* - S W_sh) @ G_pull^{1/2}` & top-8 routes
    chunks = []
    for bi, (xc, lg_flat, sc_flat, y_b) in enumerate(zip(x_list, lg_list, sc_list, ystar_list)):
        x_flat = xc.reshape(-1, D_MODEL)
        idx_o, prob_o = _router_topk(lg_flat, True)
        pw = prob_o.astype(mx.float32) * sc_flat.astype(mx.float32)
        r_b = y_b.astype(mx.float32)
        if W_sh_mx is not None and act0_list is not None:
            r_b = r_b - (act0_list[bi].astype(mx.float32) @ W_sh_mx)
        rg_b = (r_b @ L_G_mx) if L_G_mx is not None else r_b
        rg_b = rg_b.astype(mx.bfloat16)
        mx.eval(idx_o, pw, rg_b)
        chunks.append((x_flat, rg_b, np.asarray(idx_o, dtype=np.int32), np.asarray(pw, dtype=np.float32)))

    # 3. Accumulate exact `(h_{e,c}^T RG)` and `||h_{e,c}||^2` per expert in 32-expert blocks
    num_ec = np.zeros((N_EXPERTS, N_CHANNELS), dtype=np.float64)
    n2_ec = np.zeros((N_EXPERTS, N_CHANNELS), dtype=np.float64)

    for lo_e in range(0, N_EXPERTS, 32):
        hi_e = min(N_EXPERTS, lo_e + 32)
        sub_e = list(range(lo_e, hi_e))
        g_m, u_m, _ = _dequant_experts(sw_orig, sub_e)
        mx.eval(g_m, u_m)

        blk_n = hi_e - lo_e
        C_acc = [mx.zeros((N_CHANNELS, D_MODEL), dtype=mx.float32) for _ in range(blk_n)]
        n2_acc = np.zeros((blk_n, N_CHANNELS), dtype=np.float64)
        touched = np.zeros(blk_n, dtype=bool)

        for x_flat, rg_b, ix_np, pw_np in chunks:
            m_blk = (ix_np >= lo_e) & (ix_np < hi_e)
            if not m_blk.any():
                continue
            t_ids, k_ids = np.nonzero(m_blk)
            e_ids = ix_np[t_ids, k_ids] - lo_e
            w_ids = pw_np[t_ids, k_ids]
            order = np.argsort(e_ids)
            e_s, t_s, w_s = e_ids[order], t_ids[order], w_ids[order]
            uniq_e, st_e, ln_e = np.unique(e_s, return_index=True, return_counts=True)
            for ue, stu, lnu in zip(uniq_e, st_e, ln_e):
                u_i = int(ue)
                t_mx = mx.array(t_s[stu : stu + lnu], dtype=mx.int32)
                xs = x_flat[t_mx]
                rgs = rg_b[t_mx].astype(mx.float32)
                ws = mx.array(w_s[stu : stu + lnu], dtype=mx.float32)[:, None]
                g = (xs.astype(mx.bfloat16) @ g_m[u_i].T.astype(mx.bfloat16)).astype(mx.float32)
                u = (xs.astype(mx.bfloat16) @ u_m[u_i].T.astype(mx.bfloat16)).astype(mx.float32)
                a = (g * mx.sigmoid(g) * u) * ws  # (lnu, 512)
                C_acc[u_i] = C_acc[u_i] + (a.T @ rgs)
                s2 = mx.sum(a * a, axis=0)
                mx.eval(C_acc[u_i], s2)
                n2_acc[u_i] += np.asarray(s2, dtype=np.float64)
                touched[u_i] = True

        for u_i in range(blk_n):
            if touched[u_i]:
                c2 = mx.sum(C_acc[u_i] * C_acc[u_i], axis=-1)
                mx.eval(c2)
                num_ec[lo_e + u_i] = np.asarray(c2, dtype=np.float64)
        n2_ec[lo_e:hi_e] = n2_acc
        del g_m, u_m, C_acc
        mx.clear_cache()

    pos = n2_ec[n2_ec > 1e-12]
    tau = float(ch_ridge_frac) * (float(np.median(pos)) if pos.size > 0 else 1.0) + 1e-8
    delta = np.maximum(num_ec / (n2_ec + tau), 0.0)
    return np.sqrt(delta).astype(np.float32)


def run_heart_experiment(
    base_ckpt: Path,
    *,
    tag: str,
    ch_per_layer: int = 8192,
    max_tiles_per_expert: int = 4,
    routed_mode: str = "sink_topk",
    top_k_live: int = 24,
    start_layer: int = 12,
    end_layer: int = 20,
    max_traces: int = 86,
    max_seq_len: int = 768,
    beta_drift: float = 0.35,
    cap_drift: float = 0.50,
    run_playgrounds: bool = False,
    save_heart_dir: Optional[Path] = None,
    mult_grid: Sequence[float] = (2.0, 6.0, 18.0),
) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import _dequant_experts, _router_topk, fast_ram_guard, fast_resident
    from nt_pack import pack_aligned
    from nt_playground_microscope import (
        build_microscope_probes,
        check_probe_outcome,
        install_routing_ckpt_selective,
    )
    from nt_routing_ops import SinkFilteredMLPBlock
    from nt_warp_eval import generate_batched_warp
    from tree_run import worker

    assert ch_per_layer % 32 == 0
    n_tiles = ch_per_layer // 32
    t0 = time.monotonic()
    buckets = _load_balanced_buckets(
        DEFAULT_CORPUS, max_seq_len=max_seq_len, batch_size=8, max_traces=max_traces, dedup_prefixes=True
    )

    pb_path = FAST_OUT / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if pb_path.exists() else None
    exit_scale = float(pb_npz["exit_scale"]) if pb_npz is not None else 1.0

    print(
        f"\n=== SURGICAL HEART LAB [{tag}] L{start_layer:02d}-L{end_layer-1:02d}: "
        f"{ch_per_layer} ch/L ({n_tiles} tiles, max_t={max_tiles_per_expert}, mode={routed_mode}, k={top_k_live}) ===",
        flush=True,
    )

    layer_stats: List[Dict[str, Any]] = []
    with worker():
        mx.set_cache_limit(128 << 20)
        e = fast_resident()
        e._ple_off = False
        net = e.model.model

        # Keep Parent MLPs ONLY for L[start_layer..end_layer-1]; install base <3B student everywhere else!
        # Wait: we need Teacher forward through L00..end_layer-1 to get exact h_T at start_layer..end_layer-1!
        # So keep parent backups for L00..end_layer-1 (20 layers total -> ~8 GiB, safely <17.76 GiB!).
        parent_bk, student_bk, base_meta = install_routing_ckpt_selective(
            e, base_ckpt, parent_layers=[], keep_parent_backup_for=list(range(0, end_layer))
        )

        # Advance h_T (with parent MLPs) and h_S (with student MLPs) through L00..start_layer-1
        h_T, h_S, ids_mx = [], [], []
        for bk in buckets:
            z = mx.array(bk["ids_np"])
            he = mx.tile(net.embed_tokens(z), (1, 1, 4))
            mx.eval(he)
            ids_mx.append(z)
            h_T.append(he)
            h_S.append(he)

        pos_cache: Dict[Tuple[int, int], Any] = {}
        def _get_pos(B_b: int, T_b: int):
            if (B_b, T_b) not in pos_cache:
                pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
            return pos_cache[(B_b, T_b)]

        print(f"  Advancing Teacher + Student through L00..L{start_layer-1:02d}...", flush=True)
        for l in range(start_layer):
            b = net.layers[l]
            att = b.linear_attn if b.is_linear else b.self_attn
            p_mlp = parent_bk[l]
            s_mlp = student_bk[l]
            for bi, bk in enumerate(buckets):
                z = ids_mx[bi]
                B_b, T_b = bk["B"], bk["T"]
                # Teacher
                ht = h_T[bi]
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
                a_in_t, ha_t, ia_t = b.attn_hyper_connection(ht)
                a_out_t = att(a_in_t, mask=None, cache=None) if b.is_linear else att(
                    a_in_t, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                )
                xt, hxt, mit = b.mlp_hyper_connection(ha_t, write=(a_out_t, ia_t))
                ht_next = hxt + (p_mlp(xt)[..., None, :] * mit[..., None]).reshape(hxt.shape)
                # Student
                hs = h_S[bi]
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hs = hs + b.ple(hs, z, None, None if b.is_linear else "causal")
                a_in_s, ha_s, ia_s = b.attn_hyper_connection(hs)
                a_out_s = att(a_in_s, mask=None, cache=None) if b.is_linear else att(
                    a_in_s, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                )
                xs, hxs, mis = b.mlp_hyper_connection(ha_s, write=(a_out_s, ia_s))
                hs_next = hxs + (s_mlp(xs)[..., None, :] * mis[..., None]).reshape(hxs.shape)
                mx.eval(ht_next, hs_next)
                h_T[bi] = ht_next
                h_S[bi] = hs_next
            # Free L00..start_layer-1 parent backups immediately!
            del parent_bk[l]
            if (l + 1) % 4 == 0:
                mx.clear_cache()

        gc.collect()
        mx.clear_cache()

        # Now rebuild ONLY L[start_layer..end_layer-1] with exact pullback energy + split-half Cholesky!
        for l in range(start_layer, end_layer):
            tl = time.monotonic()
            fast_ram_guard(15.5)
            b = net.layers[l]
            att = b.linear_attn if b.is_linear else b.self_attn
            p_mlp = parent_bk[l]
            sw = p_mlp.switch_mlp
            sh = p_mlp.shared_expert
            w_sh0 = 512

            x_S_list, hxc_S_list, mic_S_list, ystar_w_list, sc_w_list, lg_S_list, act0_w_list = [], [], [], [], [], [], []
            for bi, bk in enumerate(buckets):
                z = ids_mx[bi]
                B_b, T_b = bk["B"], bk["T"]
                # Teacher
                ht = h_T[bi]
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
                a_in_t, ha_t, ia_t = b.attn_hyper_connection(ht)
                a_out_t = att(a_in_t, mask=None, cache=None) if b.is_linear else att(
                    a_in_t, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                )
                xt, hxt, mit = b.mlp_hyper_connection(ha_t, write=(a_out_t, ia_t))
                ht_next = hxt + (p_mlp(xt)[..., None, :] * mit[..., None]).reshape(hxt.shape)
                h_T[bi] = ht_next

                # Student pre-MLP
                hs = h_S[bi]
                if "ple" in b:
                    b.ple.ple_embedding.schedule_host_inputs(z, None)
                    hs = hs + b.ple(hs, z, None, None if b.is_linear else "causal")
                a_in_s, ha_s, ia_s = b.attn_hyper_connection(hs)
                a_out_s = att(a_in_s, mask=None, cache=None) if b.is_linear else att(
                    a_in_s, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                )
                xc, hxc, mic = b.mlp_hyper_connection(ha_s, write=(a_out_s, ia_s))
                h_S[bi] = None

                lg_s = p_mlp.gate(xc).astype(mx.float32)
                idx_o, prob_o = _router_topk(lg_s, p_mlp.norm_topk_prob)
                y_moe_T = mx.sum(sw(xc, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
                sc0_raw = mx.sigmoid(p_mlp.shared_expert_gate(xc).astype(mx.float32))
                g0 = sh.gate_proj(xc)
                act0 = g0 * mx.sigmoid(g0) * sh.up_proj(xc)
                y_sh_S = sh.down_proj(act0).astype(mx.float32) * sc0_raw

                dH = ht_next.reshape(B_b, T_b, 4, D_MODEL).astype(mx.float32) - hxc.reshape(B_b, T_b, 4, D_MODEL).astype(mx.float32)
                mj = mic.astype(mx.float32)
                mj_sq = mx.maximum(mx.sum(mj * mj, axis=-1, keepdims=True), 1e-8)
                E0 = dH - (y_sh_S + y_moe_T)[..., None, :] * mj[..., None]
                dc = mx.sum(E0 * mj[..., None], axis=-2) / mj_sq
                yn = mx.maximum(mx.sqrt(mx.sum(y_moe_T * y_moe_T, axis=-1, keepdims=True)), 0.1)
                dn = mx.maximum(mx.sqrt(mx.sum(dc * dc, axis=-1, keepdims=True)), 1e-8)
                dc = dc * mx.minimum(float(cap_drift) * yn / dn, 1.0)
                y_star = y_moe_T + float(beta_drift) * dc

                rms = mx.sqrt(mx.mean(hxc.astype(mx.float32) ** 2, axis=-1, keepdims=True))
                inv_rms = (1.0 / mx.maximum(rms, 1e-4)).reshape(-1, 1)
                ys_w = (y_star.reshape(-1, D_MODEL) * inv_rms).astype(mx.bfloat16)
                a0_w = (act0.astype(mx.float32).reshape(-1, w_sh0) * sc0_raw.reshape(-1, 1) * inv_rms).astype(mx.bfloat16)
                mx.eval(ht_next, xc, hxc, mic, ys_w, inv_rms, a0_w, lg_s)

                x_S_list.append(xc)
                hxc_S_list.append(hxc)
                mic_S_list.append(mic)
                ystar_w_list.append(ys_w)
                sc_w_list.append(inv_rms.astype(mx.float16))
                lg_S_list.append(lg_s.reshape(-1, N_EXPERTS))
                act0_w_list.append(a0_w)

            # Pullback-weighted online neuron selection for this exact width!
            G_pull_L = None
            if pb_npz is not None and "G_place_pull" in pb_npz:
                exit_scale = float(pb_npz["exit_scale"]) if "exit_scale" in pb_npz else 1.0
                G_pull_L = (
                    np.array(pb_npz["G_place_pull"][l], dtype=np.float32)
                    + np.array(pb_npz["G_router_pull"][l], dtype=np.float32)
                    + np.array(pb_npz["G_sh_pull"][l], dtype=np.float32)
                    + exit_scale * np.array(pb_npz["G_exit_pull"][l], dtype=np.float32)
                )
                G_pull_L *= float(D_MODEL) / max(float(np.trace(G_pull_L)), 1e-12)
            score_ec = compute_fast_pullback_energy_layer(sw, x_S_list, lg_S_list, sc_w_list, G_pull_L)
            drop_r = select_ragged_tiles_for_layer(score_ec, n_tiles, tile=32, max_tiles_per_expert=max_tiles_per_expert)
            keep_l = ~drop_r
            live_r_mask = keep_l.any(axis=1)
            live_r_ids = np.flatnonzero(live_r_mask).astype(np.int32)
            E_live = len(live_r_ids)

            # Extract kept (G, U, D) in exact (ex asc, ch asc) order
            g_l, u_l, d_l, es_l = [], [], [], []
            for st in range(0, E_live, 32):
                sub_e = live_r_ids[st : min(E_live, st + 32)].tolist()
                g_m, u_m, d_m = _dequant_experts(sw, sub_e)
                mx.eval(g_m, u_m, d_m)
                g_np, u_np, d_np = np.asarray(g_m, dtype=np.float32), np.asarray(u_m, dtype=np.float32), np.asarray(d_m, dtype=np.float32)
                for j_loc, ex in enumerate(sub_e):
                    ch_ids = np.flatnonzero(keep_l[ex])
                    g_l.append(g_np[j_loc, ch_ids])
                    u_l.append(u_np[j_loc, ch_ids])
                    d_l.append(d_np[j_loc, ch_ids])
                    es_l.append(np.full(len(ch_ids), st + j_loc, dtype=np.int32))
                del g_m, u_m, d_m
            G_r_mx = mx.array(np.concatenate(g_l, axis=0).T.astype(np.float32)).astype(mx.bfloat16)
            U_r_mx = mx.array(np.concatenate(u_l, axis=0).T.astype(np.float32)).astype(mx.bfloat16)
            D_r_init = np.concatenate(d_l, axis=0).astype(np.float32)
            D_r_init_mx = mx.array(D_r_init).astype(mx.bfloat16)
            r_exp_slot_mx = mx.array(np.concatenate(es_l, axis=0), dtype=mx.int32)
            live_r_ids_mx = mx.array(live_r_ids, dtype=mx.int32)
            M_L = D_r_init.shape[0]
            P = M_L + w_sh0

            G_A_acc = np.zeros((P, P), dtype=np.float64)
            B_A_acc = np.zeros((P, D_MODEL), dtype=np.float64)
            G_B_acc = np.zeros((P, P), dtype=np.float64)
            B_B_acc = np.zeros((P, D_MODEL), dtype=np.float64)
            yB_sq = 0.0
            yB_tot_sq = 0.0

            for bi, bk in enumerate(buckets):
                xc_f = x_S_list[bi].reshape(-1, D_MODEL)
                sc_f = sc_w_list[bi].astype(mx.float32)
                ys_w = ystar_w_list[bi].astype(mx.float32)
                lg_mx = lg_S_list[bi].astype(mx.float32)
                p_full = mx.softmax(lg_mx, axis=-1, precise=True)
                t_inds = mx.argpartition(p_full, kth=-8, axis=-1)[..., -8:]
                t_p = mx.take_along_axis(p_full, t_inds, axis=-1)
                t_sum = mx.maximum(t_p.sum(axis=-1, keepdims=True), 1e-20)
                scale = (1.0 / t_sum) if bool(p_mlp.norm_topk_prob) else 1.0
                p_live = p_full[:, live_r_ids_mx]
                if routed_mode == "sink_all_live":
                    rw_live = p_live * scale
                else:
                    kl = min(int(top_k_live), E_live)
                    if kl >= E_live:
                        rw_live = p_live * scale
                    else:
                        kth_val = mx.partition(p_live, kth=-kl, axis=-1)[:, -kl : -kl + 1]
                        rw_live = mx.where(p_live >= kth_val, p_live * scale, 0.0)
                rw_ch_mx = rw_live[:, r_exp_slot_mx]
                gr = (xc_f.astype(mx.bfloat16) @ G_r_mx).astype(mx.float32)
                ur = (xc_f.astype(mx.bfloat16) @ U_r_mx).astype(mx.float32)
                h_r = (gr * mx.sigmoid(gr) * ur) * rw_ch_mx * sc_f
                r_w = ys_w - (h_r.astype(mx.bfloat16) @ D_r_init_mx).astype(mx.float32)
                phi = mx.concatenate([h_r, act0_w_list[bi].astype(mx.float32)], axis=-1)
                sw_mx = mx.array(bk["sqrt_w_flat"], dtype=mx.float32)
                phi = phi * sw_mx
                r_w = r_w * sw_mx
                ys_eff = ys_w * sw_mx

                for is_a, v_idx in ((True, bk["valid_A"]), (False, bk["valid_B"])):
                    if len(v_idx) == 0:
                        continue
                    vi_mx = mx.array(v_idx, dtype=mx.int32)
                    ph_v = phi[vi_mx]
                    rw_v = r_w[vi_mx]
                    g_b = ph_v.T @ ph_v
                    b_b = ph_v.T @ rw_v
                    if not is_a:
                        rb2 = mx.sum(rw_v * rw_v)
                        yt2 = mx.sum(ys_eff[vi_mx] * ys_eff[vi_mx])
                        mx.eval(g_b, b_b, rb2, yt2)
                        G_B_acc += np.asarray(g_b, dtype=np.float64)
                        B_B_acc += np.asarray(b_b, dtype=np.float64)
                        yB_sq += float(rb2.item())
                        yB_tot_sq += float(yt2.item())
                    else:
                        mx.eval(g_b, b_b)
                        G_A_acc += np.asarray(g_b, dtype=np.float64)
                        B_A_acc += np.asarray(b_b, dtype=np.float64)

            dW_sol, val_info = solve_split_half_dense_cholesky(
                G_A_acc, B_A_acc, G_B_acc, B_B_acc, yB_sq, [(0, M_L, 0.30), (M_L, P, 0.60)],
                mult_grid=mult_grid,
            )
            W_r_new = (D_r_init + dW_sol[:M_L]).astype(np.float32)
            dW_sh_mx = mx.array(dW_sol[M_L:].astype(np.float32)).astype(mx.bfloat16)
            mx.eval(dW_sh_mx)

            rel_moe_B = float(np.sqrt(max(yB_sq * (1.0 - val_info["val_gain"]), 0.0) / max(yB_tot_sq, 1e-24)))
            rel_raw_B = float(np.sqrt(yB_sq / max(yB_tot_sq, 1e-24)))

            sw_r_new = pack_aligned(sw, drop_r, W_r_new, bias=None, bits=6, tile=32)
            new_mlp = SinkFilteredMLPBlock(
                p_mlp, sw_r_new, mx.array(live_r_mask), mode=routed_mode, top_k_live=top_k_live, dW_sh=dW_sh_mx
            )
            b["mlp"] = new_mlp

            if save_heart_dir is not None:
                save_heart_dir.mkdir(parents=True, exist_ok=True)
                np.savez(
                    save_heart_dir / f"L{l:02d}.npz",
                    drop_r=drop_r.astype(np.uint8),
                    live_r_mask=live_r_mask.astype(np.uint8),
                    W_r_new=W_r_new.astype(np.float16),
                    dW_sh=np.asarray(dW_sh_mx.astype(mx.float16)),
                )

            if l < end_layer - 1:
                for bi in range(len(buckets)):
                    yc_new = new_mlp(x_S_list[bi])
                    hs_next = hxc_S_list[bi] + (yc_new[..., None, :] * mic_S_list[bi][..., None]).reshape(hxc_S_list[bi].shape)
                    mx.eval(hs_next)
                    h_S[bi] = hs_next

            layer_stats.append(
                dict(layer=l, ch=int(M_L), live_e=int(E_live), rel_raw=round(rel_raw_B, 4), rel_chol=round(rel_moe_B, 4), mult=val_info["best_mult"])
            )
            print(
                f"  [L{l:02d}] {time.monotonic()-tl:4.1f}s | ch={M_L:5d} live_e={E_live:3d} "
                f"rel_raw={rel_raw_B:.3f} -> rel_chol={rel_moe_B:.3f} (mult={val_info['best_mult']})",
                flush=True,
            )
            del parent_bk[l], student_bk[l]
            del x_S_list, hxc_S_list, mic_S_list, ystar_w_list, sc_w_list, lg_S_list, act0_w_list, G_r_mx, U_r_mx, D_r_init_mx
            mx.clear_cache()

        del h_T, h_S, ids_mx, parent_bk, student_bk
        gc.collect()
        mx.clear_cache()

        # Run all 3 failing controlled microscope probes (P1C, P2, P3) + P1A + P4!
        probes = build_microscope_probes()
        probe_res = {}
        n_pass_3 = 0
        print("\n=== HEART LAB CONTROLLED PROBE CHECK ===", flush=True)
        for pr in probes:
            pid = pr["id"]
            pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"]) if pr["tools"] is not None else e.tok.encode_chat(pr["msgs"])
            mx.clear_cache()
            r = generate_batched_warp(e, [pids], pr["max_tok"], batch_size=1, prefill_step_size=256, verbose=False)[0]
            txt = e.tok.decode(r["gen_ids"], skip_special_tokens=False)
            ok, det = check_probe_outcome(pr, txt)
            probe_res[pid] = dict(ok=ok, detail=det, txt=txt)
            if pid in ("P1C_LongNum_8Digit", "P2_URL_Copy_Fetch", "P3_STDERR_Pivot") and ok:
                n_pass_3 += 1
            print(f"  [{pid:24s}] {'PASS!' if ok else 'fail '} ({det}) | {txt.replace(chr(10), ' ')[:150]}", flush=True)

        pg_summary = None
        if run_playgrounds:
            from nt_caveman_eval import eval_engine_on_caveman_suite

            pg = eval_engine_on_caveman_suite(
                e,
                tag=f"pg_{tag}",
                model_label=tag,
                suite_version="v2",
                ple_off=False,
                max_turns=12,
                temperature=0.0,
                verbose=True,
            )
            pg_summary = pg.get("summary")

        del e
        gc.collect()
        mx.clear_cache()

    HEART_OUT.mkdir(parents=True, exist_ok=True)
    out = dict(
        tag=tag,
        ch_per_layer=ch_per_layer,
        max_tiles_per_expert=max_tiles_per_expert,
        routed_mode=routed_mode,
        top_k_live=top_k_live,
        mean_rel_chol=round(float(np.mean([r["rel_chol"] for r in layer_stats])), 4),
        n_pass_3=n_pass_3,
        wall_s=round(time.monotonic() - t0, 1),
        layer_stats=layer_stats,
        probes=probe_res,
        playgrounds=pg_summary,
    )
    out_p = HEART_OUT / f"heart_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE [{tag}] in {out['wall_s']}s | mean_rel_chol={out['mean_rel_chol']} | 3-probe={n_pass_3}/3 -> {out_p}", flush=True)
    return out


def run_self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_heart_lab.py ===", flush=True)
    rng = np.random.default_rng(9)
    sc = rng.random((N_EXPERTS, N_CHANNELS)).astype(np.float32)
    drop = select_ragged_tiles_for_layer(sc, 256, tile=32, max_tiles_per_expert=4)
    assert int((~drop).sum()) == 256 * 32
    print("  [PASS] select_ragged_tiles_for_layer exact channel budget verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt", type=str, default=str(FAST_OUT / "avengers_fp/ckpt_av1b_clean_R1_sink_k24_r50"))
    ap.add_argument("--tag", type=str, required=False, default="heart_test")
    ap.add_argument("--ch-per-layer", type=int, default=8192)
    ap.add_argument("--max-tiles", type=int, default=4)
    ap.add_argument("--mode", type=str, default="sink_topk", choices=["sink_topk", "sink_all_live"])
    ap.add_argument("--top-k", type=int, default=24)
    ap.add_argument("--start-layer", type=int, default=12)
    ap.add_argument("--end-layer", type=int, default=20)
    ap.add_argument("--playgrounds", action="store_true")
    ap.add_argument("--save-heart", type=str, default=None)
    ap.add_argument("--mult-grid", type=str, default="2.0,6.0,18.0")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    mgrid = tuple(float(x) for x in args.mult_grid.split(",") if x.strip())
    run_heart_experiment(
        Path(args.ckpt),
        tag=args.tag,
        ch_per_layer=args.ch_per_layer,
        max_tiles_per_expert=args.max_tiles,
        routed_mode=args.mode,
        top_k_live=args.top_k,
        start_layer=args.start_layer,
        end_layer=args.end_layer,
        run_playgrounds=args.playgrounds,
        save_heart_dir=Path(args.save_heart) if args.save_heart else None,
        mult_grid=mgrid,
    )


if __name__ == "__main__":
    main()
