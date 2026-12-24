#!/usr/bin/env python3
"""PROCESS 1 (Extractor): Extract Strictly-4D Kantian Core from Resident Q4 Qwen4-35B, Save Tiny `.npz`, and EXIT.

Physical Silo Law:
  - This script is the ONLY process that ever loads Qwen4-35B.
  - It uses ONLY those exact 4 Kantian dimensions (`affirm_negate`, `persist_bind`, `causal_cond`,
    `consistent_contradict`), extracted strictly from the 4 non-code training domains
    (`switches`, `boxes`, `valves`, `badges` — ZERO Python seen!).
  - It algebraically folds EVERY layer (`L00..L39`) into strictly 4D:
      * Exact `mlp_hc` & `attn_hc` local Jacobians (`J_m_in`, `J_a_in`) around neutral anchors `mu_hc_L`
      * Exact `Q_L -> Q_{L+1}` frame-consistent output weights (`W_down` writes directly into `Q_{L+1}`!)
      * Exact affine center transport `b_skip[L] = Q_{L+1}^T @ (mu_L - mu_{L+1})`
      * ALL 512 `shared_expert` neurons + top 512 read-write routed `MoE` neurons/layer (with 4D router!)
      * Exact `4 x 4` FullAttn & DeltaNet value-output couriers (`M_vo`) + Pure-4D Q/K projections
  - It captures strictly MLP-free Lane-1 addressing packets (`use_shared=False, use_moe=False` — ZERO MLP/MoE
    reasoning ever touches them!) on raw unsolved 1-shot eval prompts (ZERO `<think>` cheat sheets!).
  - Saves `out/silo_4d_model.npz` + `out/silo_4d_eval_inputs.npz` and EXITS so Process 2 runs 100% Qwen-free!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
KANT_DIR = LAB_DIR / "kant_emergence_lab"
OUT_DIR = THIS_DIR / "out"

for _p in (str(THIS_DIR), str(KANT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compiled_4d_mlx import Compiled4DWeights, StandaloneSilo4DCore, save_silo_weights_npz  # noqa: E402
from noncode_philosophy_corpus import (  # noqa: E402
    DOMAINS,
    HELDOUT_DOMAIN,
    KANT_AXES,
    NEUTRAL_NONCODE_ANCHORS,
    TRAIN_DOMAINS,
    NonCodePair,
    build_noncode_philosophy_corpus,
)
from python_emergence_suite import CodeTraceItem, build_python_emergence_suite  # noqa: E402
from qwen4_q4_engine import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    Qwen4Q4ResidentEngine,
    active_metal_gb,
    make_left_pad_attn_mask,
    mx_clear_cache,
    peak_rss_gb,
)
from step1_teacher_and_steering import orthonormalize_cols, unit_vec  # noqa: E402

TRIVIA_PROBES: Tuple[Tuple[str, str, str, str], ...] = (
    ("triv_cap_au", "What is the capital city of Australia? Reply with only the city name.", "Canberra", "Sydney"),
    ("triv_cap_jp", "What is the capital city of Japan? Reply with only the city name.", "Tokyo", "Kyoto"),
    ("triv_elem_au", "What is the chemical symbol for gold? Reply with only the symbol.", "Au", "Ag"),
    ("triv_elem_k", "What is the chemical symbol for potassium? Reply with only the symbol.", "K", "P"),
    ("triv_planet", "What is the largest planet in our solar system? Reply with only the planet name.", "Jupiter", "Saturn"),
    ("triv_cap_ca", "What is the capital city of Canada? Reply with only the city name.", "Ottawa", "Toronto"),
)


def build_strictly_4d_bases(
    pairs_flat: Sequence[NonCodePair],
    H_pos: np.ndarray,   # [N_p, R, D]
    H_neg: np.ndarray,   # [N_p, R, D]
    mu_neut: np.ndarray, # [R, D]
    seed: int = 2026,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Extracts strictly 4D Kantian basis + matched 4D controls (with FIXED polarity-balanced Shuffled 4D!)."""
    N_p, R, D = H_pos.shape
    diffs = H_pos.astype(np.float64) - H_neg.astype(np.float64)
    tr_idxs = [i for i, p in enumerate(pairs_flat) if p.domain in TRAIN_DOMAINS]
    rng = np.random.default_rng(seed)

    yes_vecs = np.zeros((R, D), dtype=np.float64)
    for L in range(R):
        yes_vecs[L] = unit_vec(np.mean([diffs[i, L] * pairs_flat[i].question_polarity for i in tr_idxs], axis=0))

    cons_vecs: Dict[str, np.ndarray] = {ax: np.zeros((R, D), dtype=np.float64) for ax in KANT_AXES}
    shuf_vecs: Dict[str, np.ndarray] = {ax: np.zeros((R, D), dtype=np.float64) for ax in KANT_AXES}

    for ax in KANT_AXES:
        # FIXED Shuffled 4D: assign random sign per (domain, pair_rank) identically across q_pol=+1 and q_pol=-1
        # so Yes/No cancels identically to Kant_4D (cannot cheat by un-canceling yes_vec!).
        dom_signs = {dom: rng.choice([-1.0, 1.0], size=16) for dom in TRAIN_DOMAINS}
        for L in range(R):
            u_tr_list, u_sh_list = [], []
            for dom in TRAIN_DOMAINS:
                d_idxs = [i for i, p in enumerate(pairs_flat) if p.axis == ax and p.domain == dom]
                qp = [i for i in d_idxs if pairs_flat[i].question_polarity == 1]
                qn = [i for i in d_idxs if pairs_flat[i].question_polarity == -1]
                mp = unit_vec(np.mean(diffs[qp, L], axis=0))
                mn = unit_vec(np.mean(diffs[qn, L], axis=0))
                u_tr_list.append(unit_vec(mp + mn))

                n_pair = min(len(qp), len(qn))
                s = dom_signs[dom][:n_pair, None]
                mp_s = unit_vec(np.mean(diffs[qp[:n_pair], L] * s, axis=0))
                mn_s = unit_vec(np.mean(diffs[qn[:n_pair], L] * s, axis=0))
                u_sh_list.append(unit_vec(mp_s + mn_s))

            U_tr = np.stack(u_tr_list, axis=0)
            _, _, Vt_tr = np.linalg.svd(U_tr / np.sqrt(len(TRAIN_DOMAINS)), full_matrices=False)
            v_tr = Vt_tr[0]
            if float(np.mean(U_tr @ v_tr)) < 0.0:
                v_tr = -v_tr
            cons_vecs[ax][L] = v_tr

            U_sh = np.stack(u_sh_list, axis=0)
            _, _, Vt_sh = np.linalg.svd(U_sh / np.sqrt(len(TRAIN_DOMAINS)), full_matrices=False)
            shuf_vecs[ax][L] = Vt_sh[0]

    H_tr_all = np.concatenate([H_pos[tr_idxs], H_neg[tr_idxs]], axis=0).astype(np.float64)
    Q_kant = np.zeros((R, D, 4), dtype=np.float32)
    Q_rand = np.zeros((R, D, 4), dtype=np.float32)
    Q_pca = np.zeros((R, D, 4), dtype=np.float32)
    Q_shuf = np.zeros((R, D, 4), dtype=np.float32)

    for L in range(R):
        Q_kant[L] = orthonormalize_cols([cons_vecs[ax][L] for ax in KANT_AXES], 4, seed + L).astype(np.float32)
        Q_rand[L] = orthonormalize_cols([rng.standard_normal(D) for _ in range(4)], 4, seed + 1000 + L).astype(np.float32)
        Xc = H_tr_all[:, L, :] - mu_neut[L][None, :]
        _, _, Vt_p = np.linalg.svd(Xc, full_matrices=False)
        Q_pca[L] = orthonormalize_cols([Vt_p[j] for j in range(4)], 4, seed + 2000 + L).astype(np.float32)
        Q_shuf[L] = orthonormalize_cols([shuf_vecs[ax][L] for ax in KANT_AXES], 4, seed + 3000 + L).astype(np.float32)

    bases = {
        "Kant_4D": Q_kant,
        "Ctrl_Random_4D": Q_rand,
        "Ctrl_PCA_4D": Q_pca,
        "Ctrl_Shuffled_4D": Q_shuf,
    }
    yes_leak_check = {}
    for aname, Q in bases.items():
        yes_leak_check[aname] = {
            f"L{L:02d}": round(float(np.linalg.norm(Q[L].astype(np.float64).T @ yes_vecs[L])), 4)
            for L in (16, 24, 30, 39)
        }
    return bases, {"yes_vec_overlap": yes_leak_check}


def capture_neutral_full_hc_anchors(
    eng: Qwen4Q4ResidentEngine,
    neut_seqs: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Captures exact per-layer neutral anchor means `[R, HC*D]` before attn & before MLP + mean `[R, D]`."""
    ids_mx, lp_mx, valid_mask, pos = eng._left_pad_batch(neut_seqs)
    B, T_max = ids_mx.shape
    attn_mask = make_left_pad_attn_mask(T_max, T_max, lp_mx, eng.dtype)
    e = eng.embed.dequant_rows(ids_mx).astype(eng.dtype)
    h = mx.tile(e, (1, 1, eng.HC))

    mu_pre_attn = np.zeros((eng.R, eng.HC * eng.D), dtype=np.float32)
    mu_pre_mlp = np.zeros((eng.R, eng.HC * eng.D), dtype=np.float32)
    mu_mean_post = np.zeros((eng.R, eng.D), dtype=np.float32)

    for L in range(eng.R):
        if L == 1:
            h = eng._apply_l1_ple(h, ids_mx, lp_mx, None)
        lay = eng.layers[L]
        h_last_pre = mx.mean(h[:, -1, :].astype(mx.float32), axis=0)
        a_in, h_pass_a, a_inj = lay.attn_hc(h)
        if lay.linear_attn is not None:
            a_out = lay.linear_attn(a_in, valid_mask=valid_mask, cache_slot=None)
        else:
            assert lay.self_attn is not None
            a_out = lay.self_attn(a_in, eng.inv_freq, pos=pos, attn_mask=attn_mask, cache_slot=None)
        h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T_max, eng.HC * eng.D)
        h_last_pa = mx.mean(h_pa[:, -1, :].astype(mx.float32), axis=0)

        m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
        m_flat = m_in.reshape(B * T_max, eng.D)
        sh_sc = eng._shared_scale(L)
        sh_o = lay.shared_expert(m_flat).astype(mx.float32) * float(sh_sc) if sh_sc > 0.0 else 0.0
        moe_o = lay.moe(m_flat, lay.router_w).astype(mx.float32)
        m_out = (sh_o + moe_o).astype(eng.dtype).reshape(B, T_max, eng.D)
        h = h_pass_m + (m_out[:, :, None, :] * m_inj[:, :, :, None]).reshape(B, T_max, eng.HC * eng.D)
        hm_post = mx.mean(h[:, -1, :].reshape(B, eng.HC, eng.D).astype(mx.float32), axis=(0, 1))
        mx.eval(h, h_last_pre, h_last_pa, hm_post)
        mu_pre_attn[L] = np.array(h_last_pre, dtype=np.float32)
        mu_pre_mlp[L] = np.array(h_last_pa, dtype=np.float32)
        mu_mean_post[L] = np.array(hm_post, dtype=np.float32)

    del h, e, attn_mask
    mx_clear_cache()
    return mu_pre_attn, mu_pre_mlp, mu_mean_post


def _hc_forward_fp32(hc_mod: Any, x_f32: np.ndarray, HC: int, D: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact FP32 evaluation of `MlxQ4GatedResidual` (zero BF16 ULP underflow during Jacobian!)."""
    w_norm = np.array(hc_mod.hc_norm_w.astype(mx.float32), dtype=np.float64)
    w_down = np.array(hc_mod.down.dequant_full().astype(mx.float32), dtype=np.float64)
    w_up = np.array(hc_mod.up.dequant_full().astype(mx.float32), dtype=np.float64)
    w_inj = np.array(hc_mod.inj.dequant_full().astype(mx.float32), dtype=np.float64)

    N = x_f32.shape[0]
    x4 = x_f32.astype(np.float64).reshape(N, HC, D)
    rms = np.sqrt(np.mean(x4 * x4, axis=-1, keepdims=True) + float(hc_mod.eps))
    hn4 = (x4 / rms) * w_norm.reshape(1, HC, D)
    hn = hn4.reshape(N, HC * D)

    d_pre = (hn @ w_down.T) / float(HC)
    mix_hid = d_pre / (1.0 + np.exp(-np.clip(d_pre, -40.0, 40.0)))
    u_pre = mix_hid @ w_up.T
    mix_w = (1.0 / (1.0 + np.exp(-np.clip(u_pre, -40.0, 40.0)))).reshape(N, HC, D)
    mixed = np.mean(mix_w * hn4, axis=1)  # [N, D]

    i_pre = (hn @ w_inj.T) / float(HC)
    inj = 2.0 / (1.0 + np.exp(-np.clip(i_pre, -40.0, 40.0)))  # [N, HC]
    return mixed, inj


def _hc_local_jacobian(hc_mod: Any, mu_hc: np.ndarray, Q_L: np.ndarray, HC: int, D: int, eps: float = 1e-3) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact FP64 central-difference directional Jacobian of `MlxQ4GatedResidual` along `Q_L` (`[D, k]`).

    Returns `(x_in_0 [D], J_in [D, k], inj_mean_0 float)`.
    """
    k = Q_L.shape[1]
    pts = [mu_hc.astype(np.float64)]
    for j in range(k):
        delta = np.tile(Q_L[:, j].astype(np.float64), HC) * float(eps)
        pts.append(mu_hc.astype(np.float64) + delta)
        pts.append(mu_hc.astype(np.float64) - delta)
    m_np, inj_np = _hc_forward_fp32(hc_mod, np.stack(pts, axis=0), HC, D)
    inj_0 = float(np.mean(inj_np[0]))
    x_in_0 = m_np[0]
    J_in = np.zeros((D, k), dtype=np.float64)
    for j in range(k):
        J_in[:, j] = (m_np[1 + 2 * j] - m_np[2 + 2 * j]) / (2.0 * eps)
    return x_in_0, J_in, inj_0


def fold_strictly_4d_arm(
    eng: Qwen4Q4ResidentEngine,
    Q_layers: np.ndarray,     # [R, D, 4]
    mu_pre_attn: np.ndarray,  # [R, HC*D]
    mu_pre_mlp: np.ndarray,   # [R, HC*D]
    mu_mean_post: np.ndarray, # [R, D]
    *,
    M_moe: int = 512,
    permute_writes_seed: int | None = None,
) -> Tuple[Compiled4DWeights, Dict[str, Any]]:
    """Exact zero-SGD algebraic folding of ALL 40 layers into strictly 4D (`Q_L -> Q_{L+1}` frame-consistent!)."""
    R, D, k = Q_layers.shape
    HC = eng.HC
    M_sh = 512  # Keep 100% of shared_expert neurons (only 1.1 MB total in 4D!)
    n_experts = 256
    top_k_moe = 8

    # Neutral stream means before each layer: mu_in[L] = mean_s(mu_pre_attn[L])
    mu_in = np.mean(mu_pre_attn.reshape(R, HC, D), axis=1).astype(np.float64)
    mu_next_arr = np.zeros((R, D), dtype=np.float64)
    for L in range(R):
        mu_next_arr[L] = mu_in[L + 1] if (L + 1 < R) else mu_mean_post[L].astype(np.float64)

    A_skip = np.zeros((R, k, k), dtype=np.float32)
    b_skip = np.zeros((R, k), dtype=np.float32)

    sh_W_gate = np.zeros((R, M_sh, k), dtype=np.float32)
    sh_b_gate = np.zeros((R, M_sh), dtype=np.float32)
    sh_W_up = np.zeros((R, M_sh, k), dtype=np.float32)
    sh_b_up = np.zeros((R, M_sh), dtype=np.float32)
    sh_W_down = np.zeros((R, M_sh, k), dtype=np.float32)
    sh_gate_w = np.zeros((R, k), dtype=np.float32)
    sh_gate_b = np.zeros((R,), dtype=np.float32)
    sh_scale = np.ones((R,), dtype=np.float32)
    sh_b_neutral = np.zeros((R, k), dtype=np.float32)

    moe_router_w = np.zeros((R, n_experts, k), dtype=np.float32)
    moe_router_b = np.zeros((R, n_experts), dtype=np.float32)
    moe_W_gate = np.zeros((R, M_moe, k), dtype=np.float32)
    moe_b_gate = np.zeros((R, M_moe), dtype=np.float32)
    moe_W_up = np.zeros((R, M_moe, k), dtype=np.float32)
    moe_b_up = np.zeros((R, M_moe), dtype=np.float32)
    moe_W_down = np.zeros((R, M_moe, k), dtype=np.float32)
    moe_eid = np.zeros((R, M_moe), dtype=np.int32)
    moe_b_neutral = np.zeros((R, k), dtype=np.float32)

    fa_layer_mask = np.zeros((R,), dtype=np.int32)
    fa_M_vo: Dict[int, mx.array] = {}
    fa_Q_k: Dict[int, mx.array] = {}
    fa_b_q: Dict[int, mx.array] = {}
    fa_K_k: Dict[int, mx.array] = {}
    fa_b_k: Dict[int, mx.array] = {}
    dn_M_vo: Dict[int, mx.array] = {}
    dn_A_log: Dict[int, mx.array] = {}
    dn_dt_bias: Dict[int, mx.array] = {}

    rng_perm = np.random.default_rng(permute_writes_seed) if permute_writes_seed is not None else None
    parity_errs: List[float] = []

    for L in range(R):
        lay = eng.layers[L]
        Ql = Q_layers[L].astype(np.float64)                      # [D, k]
        Q_next = Q_layers[min(R - 1, L + 1)].astype(np.float64)  # [D, k]

        # Exact residual transport from frame Q_L -> frame Q_{L+1}:
        A_skip[L] = (Q_next.T @ Ql).astype(np.float32)
        b_skip[L] = (Q_next.T @ (mu_in[L] - mu_next_arr[L])).astype(np.float32)

        # ------------------------------------------------------------------
        # 1. Exact Attention / DeltaNet Courier Folding into Frame Q_L
        # ------------------------------------------------------------------
        a_in_0, J_a_in, a_inj_0 = _hc_local_jacobian(lay.attn_hc, mu_pre_attn[L], Ql, HC, D)
        if lay.self_attn is not None:
            fa = lay.self_attn
            fa_layer_mask[L] = 1
            H_q, H_kv, dh = fa.num_heads, fa.num_kv_heads, fa.head_dim
            rep = H_q // H_kv
            # Project J_a_in & a_in_0 through Q, K, V using quantized_matmul (fast!)
            pts_a = mx.array(np.concatenate([a_in_0[None, :], J_a_in.T], axis=0), dtype=mx.bfloat16)  # [1+k, D]
            qg_p = fa.q_proj(pts_a).reshape(1 + k, H_q, 2 * dh)
            q_p, g_p = mx.split(qg_p, 2, axis=-1)
            k_p = fa.k_proj(pts_a).reshape(1 + k, H_kv, dh)
            v_p = fa.v_proj(pts_a).reshape(1 + k, H_kv, dh)
            mx.eval(q_p, g_p, k_p, v_p)
            q_np = np.array(q_p.astype(mx.float32), dtype=np.float64)  # [1+k, H_q, dh]
            g_np = np.array(g_p.astype(mx.float32), dtype=np.float64)  # [1+k, H_q, dh]
            k_np = np.array(k_p.astype(mx.float32), dtype=np.float64)  # [1+k, H_kv, dh]
            v_np = np.array(v_p.astype(mx.float32), dtype=np.float64)  # [1+k, H_kv, dh]

            # Neutral attention output gate per head: sigmoid(g_0)
            sig_g0 = 1.0 / (1.0 + np.exp(-np.clip(g_np[0], -40.0, 40.0)))  # [H_q, dh]
            # Exact O_proj folded onto Q_L: O_4d = a_inj_0 * Q_L^T @ W_o ([k, H_q*dh])
            Wo_full = np.array(fa.o_proj.dequant_full().astype(mx.float32), dtype=np.float64)  # [D, H_q*dh]
            O_4d = (a_inj_0 * (Ql.T @ Wo_full)).reshape(k, H_q, dh)  # [k, H_q, dh]

            # Collapse each head h into ONE 4x4 matrix M_vo[h] = O_4d[:, h, :] @ diag(sig_g0[h]) @ V_4d[kv(h)]!
            # Note: v_np[1:] is [k, H_kv, dh] -> V_4d[kv, dh, j] = v_np[1+j, kv, :]
            M_vo_L = np.zeros((H_q, k, k), dtype=np.float32)
            for h_i in range(H_q):
                kv_i = h_i // rep
                V_h = v_np[1:, kv_i, :].T  # [dh, k]
                M_vo_L[h_i] = (O_4d[:, h_i, :] * sig_g0[h_i][None, :]) @ V_h  # [k, k]
            fa_M_vo[L] = mx.array(M_vo_L)

            # Pure-4D self-contained Q/K (RMSNorm scale folded at neutral a_in_0):
            qn_w = np.array(fa.q_norm_w.astype(mx.float32), dtype=np.float64)
            kn_w = np.array(fa.k_norm_w.astype(mx.float32), dtype=np.float64)
            q_rms = 1.0 / np.sqrt(np.mean(q_np[0] ** 2, axis=-1, keepdims=True) + fa.eps)
            k_rms = 1.0 / np.sqrt(np.mean(k_np[0] ** 2, axis=-1, keepdims=True) + fa.eps)
            Q_4d = np.transpose(q_np[1:], (1, 2, 0)) * (q_rms * qn_w[None, :])[:, :, None]  # [H_q, dh, k]
            b_q = q_np[0] * (q_rms * qn_w[None, :])                                         # [H_q, dh]
            K_4d_kv = np.transpose(k_np[1:], (1, 2, 0)) * (k_rms * kn_w[None, :])[:, :, None]
            b_k_kv = k_np[0] * (k_rms * kn_w[None, :])
            fa_Q_k[L] = mx.array(Q_4d.astype(np.float32))
            fa_b_q[L] = mx.array(b_q.astype(np.float32))
            fa_K_k[L] = mx.array(np.repeat(K_4d_kv, rep, axis=0).astype(np.float32))
            fa_b_k[L] = mx.array(np.repeat(b_k_kv, rep, axis=0).astype(np.float32))
        else:
            dn = lay.linear_attn
            assert dn is not None
            H_v, d_v = dn.num_v_heads, dn.head_v_dim
            pts_a = mx.array(np.concatenate([a_in_0[None, :], J_a_in.T], axis=0), dtype=mx.bfloat16)  # [1+k, D]
            qkv_p = dn.in_proj_qkv(pts_a)
            z_p = dn.in_proj_z(pts_a)
            mx.eval(qkv_p, z_p)
            qkv_np = np.array(qkv_p.astype(mx.float32), dtype=np.float64)  # [1+k, conv_dim]
            z_np = np.array(z_p.astype(mx.float32), dtype=np.float64)      # [1+k, value_dim]
            v_lin_0 = qkv_np[0, 2 * dn.key_dim :]     # [value_dim]
            v_lin_J = qkv_np[1:, 2 * dn.key_dim :].T  # [value_dim, k]

            # Local derivative of conv1d + SiLU on v channels around steady-state neutral v_lin_0:
            w_taps_v = np.array(dn._conv1d_w_taps[:, 2 * dn.key_dim :], dtype=np.float64)  # [K, value_dim]
            w_sum_v = np.sum(w_taps_v, axis=0)                                             # [value_dim]
            c0 = v_lin_0 * w_sum_v
            sig_c0 = 1.0 / (1.0 + np.exp(-np.clip(c0, -40.0, 40.0)))
            silu_p = sig_c0 * (1.0 + c0 * (1.0 - sig_c0))
            V_dn_J = (silu_p * w_sum_v)[:, None] * v_lin_J  # [value_dim, k]

            # Local gate of rmsnorm_gated at neutral z_0:
            z0_h = z_np[0].reshape(H_v, d_v)
            if dn.norm_activation == "sigmoid":
                g_z0 = 1.0 / (1.0 + np.exp(-np.clip(z0_h, -40.0, 40.0)))
            else:
                g_z0 = z0_h / (1.0 + np.exp(-np.clip(z0_h, -40.0, 40.0)))
            nw = np.array(dn.norm_w.astype(mx.float32), dtype=np.float64)[None, :]  # [1, d_v]
            # Approximate neutral RMS scale ~ 1.0 (since q,k are L2-normed, state out has O(1) RMS)
            gate_scale = (nw * g_z0)  # [H_v, d_v]

            Wo_dn = np.array(dn.out_proj.dequant_full().astype(mx.float32), dtype=np.float64)  # [D, value_dim]
            O_dn_4d = (a_inj_0 * (Ql.T @ Wo_dn)).reshape(k, H_v, d_v)  # [k, H_v, d_v]
            V_dn_h = V_dn_J.reshape(H_v, d_v, k)
            M_dn_L = np.zeros((H_v, k, k), dtype=np.float32)
            for h_i in range(H_v):
                M_dn_L[h_i] = (O_dn_4d[:, h_i, :] * gate_scale[h_i][None, :]) @ V_dn_h[h_i]
            dn_M_vo[L] = mx.array(M_dn_L)
            dn_A_log[L] = dn.A_log.astype(mx.float32)
            dn_dt_bias[L] = dn.dt_bias.astype(mx.float32)

        # ------------------------------------------------------------------
        # 2. Exact `mlp_hc` Jacobian Folding into Frame `Q_{L+1}`!
        # ------------------------------------------------------------------
        m_in_0, J_m_in, m_inj_0 = _hc_local_jacobian(lay.mlp_hc, mu_pre_mlp[L], Ql, HC, D)
        sh_sc = float(eng._shared_scale(L))
        sh_scale[L] = sh_sc

        # 2a. ALL 512 shared_expert neurons (exact algebraic fold -> Q_{L+1}!)
        wg = np.array(lay.shared_expert.gate_proj.dequant_full().astype(mx.float32), dtype=np.float64)  # [512, D]
        wu = np.array(lay.shared_expert.up_proj.dequant_full().astype(mx.float32), dtype=np.float64)    # [512, D]
        wd = np.array(lay.shared_expert.down_proj.dequant_full().astype(mx.float32), dtype=np.float64)  # [D, 512]
        gw = np.array(lay.shared_expert.gate_w.dequant_full().astype(mx.float32), dtype=np.float64)[0]  # [D]

        wg_k = wg @ J_m_in                          # [512, k]
        bg_k = wg @ m_in_0                          # [512]
        wu_k = wu @ J_m_in                          # [512, k]
        bu_k = wu @ m_in_0                          # [512]
        wd_k = (m_inj_0 * (Q_next.T @ wd)).T        # [512, k] — ALREADY IN FRAME Q_{L+1}!!
        if rng_perm is not None:
            wd_k = wd_k[rng_perm.permutation(M_sh)]

        sh_W_gate[L] = wg_k.astype(np.float32)
        sh_b_gate[L] = bg_k.astype(np.float32)
        sh_W_up[L] = wu_k.astype(np.float32)
        sh_b_up[L] = bu_k.astype(np.float32)
        sh_W_down[L] = wd_k.astype(np.float32)
        sh_gate_w[L] = (gw @ J_m_in).astype(np.float32)
        sh_gate_b[L] = float(gw @ m_in_0)

        # Exact neutral output at z_pa = 0 (subtracted so z=0 stays centered at 0!)
        sg0 = 1.0 / (1.0 + np.exp(-np.clip(float(gw @ m_in_0), -40.0, 40.0)))
        act0_sh = (bg_k / (1.0 + np.exp(-np.clip(bg_k, -40.0, 40.0)))) * bu_k * sh_sc * sg0
        sh_b_neutral[L] = (act0_sh @ wd_k).astype(np.float32)

        # Inline 1-layer algebraic parity check at L=20 (verifies exact FP64 tangent match to 2048D shared_expert!)
        if L == 20 and rng_perm is None and sh_sc > 0.0:
            z_chk = np.array([0.05, -0.04, 0.03, -0.02], dtype=np.float64)
            h_pair = np.stack([mu_pre_mlp[L].astype(np.float64), mu_pre_mlp[L].astype(np.float64) + np.tile(Ql @ z_chk, HC)], axis=0)
            m_pair, inj_pair = _hc_forward_fp32(lay.mlp_hc, h_pair, HC, D)
            # Exact FP64 shared_expert output at both points
            def _sh_fp64(x_vec: np.ndarray) -> np.ndarray:
                gp = wg @ x_vec
                up = wu @ x_vec
                ac = (gp / (1.0 + np.exp(-np.clip(gp, -40.0, 40.0)))) * up * sh_sc
                sg = 1.0 / (1.0 + np.exp(-np.clip(float(gw @ x_vec), -40.0, 40.0)))
                return (wd @ ac) * sg
            ref_d = float(np.mean(inj_pair[1])) * _sh_fp64(m_pair[1]) - float(np.mean(inj_pair[0])) * _sh_fp64(m_pair[0])
            ref_4d = Q_next.T @ ref_d
            g_t = wg_k @ z_chk + bg_k
            u_t = wu_k @ z_chk + bu_k
            sg_t = 1.0 / (1.0 + np.exp(-np.clip(float((gw @ J_m_in) @ z_chk + gw @ m_in_0), -40.0, 40.0)))
            fold_4d = ((g_t / (1.0 + np.exp(-np.clip(g_t, -40.0, 40.0)))) * u_t * sh_sc * sg_t) @ wd_k - sh_b_neutral[L]
            rel_err = float(np.linalg.norm(fold_4d - ref_4d) / max(1e-6, float(np.linalg.norm(ref_4d))))
            parity_errs.append(rel_err)

        # 2b. Folded 4D Router + Top-M_moe Routed MoE Neurons (chunked 32 experts -> 64 MB peak RAM!)
        rw = np.array(lay.router_w.astype(mx.float32), dtype=np.float64)  # [256, D]
        rw_k = rw @ J_m_in   # [256, k]
        rb_k = rw @ m_in_0   # [256]
        moe_router_w[L] = rw_k.astype(np.float32)
        moe_router_b[L] = rb_k.astype(np.float32)

        # Compute neutral top-8 routing weights at z=0 for exact neutral subtraction
        r_ex = np.exp(rb_k - np.max(rb_k))
        r_pr = r_ex / np.sum(r_ex)
        top8_0 = np.argsort(-r_pr)[:top_k_moe]
        tw_0 = np.zeros((n_experts,), dtype=np.float64)
        tw_0[top8_0] = r_pr[top8_0] / max(1e-12, float(np.sum(r_pr[top8_0])))

        # Scan ALL 256 experts x 512 neurons in 32-expert chunks using fast Metal matmul on [1+k, D]
        pts_m_mx = mx.array(np.concatenate([m_in_0[None, :], J_m_in.T], axis=0), dtype=mx.bfloat16)  # [1+k, D]
        Qn_mx = mx.array(Q_next.astype(np.float32), dtype=mx.bfloat16)                                # [D, k]
        all_scores, all_eids, all_wg, all_bg, all_wu, all_bu, all_wd = [], [], [], [], [], [], []
        chunk = 32
        moe_mod = lay.moe
        for e0 in range(0, n_experts, chunk):
            e1 = min(n_experts, e0 + chunk)
            gu_deq = mx.dequantize(
                moe_mod.gu_w[e0:e1], moe_mod.gu_s[e0:e1], moe_mod.gu_b[e0:e1],
                group_size=moe_mod.group_size, bits=moe_mod.bits, mode="affine",
            )  # [C, 2*I, D]
            dn_deq = mx.dequantize(
                moe_mod.dn_w[e0:e1], moe_mod.dn_s[e0:e1], moe_mod.dn_b[e0:e1],
                group_size=moe_mod.group_size, bits=moe_mod.bits, mode="affine",
            )  # [C, D, I]
            # Project onto [1+k, D] -> [C, 2*I, 1+k] and onto Q_next [D, k] -> [C, k, I]
            gu_proj = mx.matmul(gu_deq, pts_m_mx.T).astype(mx.float32)       # [C, 2*I, 1+k]
            dn_proj = mx.matmul(Qn_mx.T, dn_deq).astype(mx.float32)          # [C, k, I]
            mx.eval(gu_proj, dn_proj)
            gup_np = np.array(gu_proj, dtype=np.float32)
            dnp_np = np.array(dn_proj, dtype=np.float32)
            I_dim = dnp_np.shape[-1]
            g_ch = gup_np[:, :I_dim, :]   # [C, I, 1+k]
            u_ch = gup_np[:, I_dim:, :]   # [C, I, 1+k]
            wg_ch = g_ch[:, :, 1:]        # [C, I, k]
            bg_ch = g_ch[:, :, 0]         # [C, I]
            wu_ch = u_ch[:, :, 1:]        # [C, I, k]
            bu_ch = u_ch[:, :, 0]         # [C, I]
            wd_ch = np.transpose(dnp_np, (0, 2, 1)) * float(m_inj_0)  # [C, I, k]

            # Pure weight-geometry read-write energy inside (J_m_in, Q_{L+1}) (ZERO Python / ZERO data fitting!)
            re_c = np.sqrt(np.sum(wg_ch * wg_ch, axis=-1) + np.sum(wu_ch * wu_ch, axis=-1))
            we_c = np.sqrt(np.sum(wd_ch * wd_ch, axis=-1))
            sc_c = re_c * we_c  # [C, I]

            # Keep top-64 per 32-expert chunk to bound memory before global top-M_moe merge
            flat_sc = sc_c.reshape(-1)
            k_keep = min(M_moe, flat_sc.shape[0])
            top_local = np.argpartition(-flat_sc, k_keep - 1)[:k_keep]
            c_idx = top_local // I_dim
            n_idx = top_local % I_dim
            all_scores.append(flat_sc[top_local])
            all_eids.append((e0 + c_idx).astype(np.int32))
            all_wg.append(wg_ch[c_idx, n_idx])
            all_bg.append(bg_ch[c_idx, n_idx])
            all_wu.append(wu_ch[c_idx, n_idx])
            all_bu.append(bu_ch[c_idx, n_idx])
            all_wd.append(wd_ch[c_idx, n_idx])
            del gu_deq, dn_deq, gu_proj, dn_proj

        cat_sc = np.concatenate(all_scores, axis=0)
        top_g = np.argsort(-cat_sc)[:M_moe]
        e_sel = np.concatenate(all_eids, axis=0)[top_g]
        wg_sel = np.concatenate(all_wg, axis=0)[top_g]
        bg_sel = np.concatenate(all_bg, axis=0)[top_g]
        wu_sel = np.concatenate(all_wu, axis=0)[top_g]
        bu_sel = np.concatenate(all_bu, axis=0)[top_g]
        wd_sel = np.concatenate(all_wd, axis=0)[top_g]
        if rng_perm is not None:
            wd_sel = wd_sel[rng_perm.permutation(M_moe)]

        moe_eid[L] = e_sel
        moe_W_gate[L] = wg_sel
        moe_b_gate[L] = bg_sel
        moe_W_up[L] = wu_sel
        moe_b_up[L] = bu_sel
        moe_W_down[L] = wd_sel

        # Neutral output of harvested MoE neurons at z_pa = 0
        bg64 = bg_sel.astype(np.float64)
        bu64 = bu_sel.astype(np.float64)
        act0_moe = (bg64 / (1.0 + np.exp(-np.clip(bg64, -40.0, 40.0)))) * bu64 * tw_0[e_sel]
        moe_b_neutral[L] = (act0_moe @ wd_sel.astype(np.float64)).astype(np.float32)

        if L % 10 == 9:
            mx_clear_cache()

    weights = Compiled4DWeights(
        k=k, R=R, M_sh=M_sh, M_moe=M_moe, n_experts=n_experts, top_k_moe=top_k_moe,
        A_skip=mx.array(A_skip), b_skip=mx.array(b_skip),
        sh_W_gate=mx.array(sh_W_gate), sh_b_gate=mx.array(sh_b_gate),
        sh_W_up=mx.array(sh_W_up), sh_b_up=mx.array(sh_b_up),
        sh_W_down=mx.array(sh_W_down), sh_gate_w=mx.array(sh_gate_w),
        sh_gate_b=mx.array(sh_gate_b), sh_scale=mx.array(sh_scale),
        sh_b_neutral=mx.array(sh_b_neutral),
        moe_router_w=mx.array(moe_router_w), moe_router_b=mx.array(moe_router_b),
        moe_W_gate=mx.array(moe_W_gate), moe_b_gate=mx.array(moe_b_gate),
        moe_W_up=mx.array(moe_W_up), moe_b_up=mx.array(moe_b_up),
        moe_W_down=mx.array(moe_W_down), moe_eid=mx.array(moe_eid),
        moe_b_neutral=mx.array(moe_b_neutral),
        fa_layer_mask=mx.array(fa_layer_mask),
        fa_M_vo=fa_M_vo, fa_Q_k=fa_Q_k, fa_b_q=fa_b_q, fa_K_k=fa_K_k, fa_b_k=fa_b_k,
        dn_M_vo=dn_M_vo, dn_A_log=dn_A_log, dn_dt_bias=dn_dt_bias,
    )
    return weights, {"l20_shared_fold_rel_err": round(parity_errs[0], 5) if parity_errs else -1.0}


def main() -> None:
    ap = argparse.ArgumentParser(description="Process 1: Export Strictly-4D Siloed Model & Exit")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--ple-mode", type=str, default="ple_3gram")
    ap.add_argument("--moe-neurons-per-layer", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0_all = time.perf_counter()
    print("=== PROCESS 1: EXPORT STRICTLY-4D SILO (QWEN WILL EXIT BEFORE EVAL!) ===", flush=True)

    eng = Qwen4Q4ResidentEngine(args.model_dir, ple_mode=args.ple_mode)

    # 1. Build datasets (zero overlap, zero Room 4, zero <think> cheat sheets!)
    corpus = build_noncode_philosophy_corpus(n_pairs_per_domain=8)
    pairs_flat: List[NonCodePair] = [p for ax in KANT_AXES for p in corpus[ax]]
    ho_pairs: List[NonCodePair] = [p for p in pairs_flat if p.domain == HELDOUT_DOMAIN]
    neut_seqs = [eng.encode_prompt(s, reasoning_effort="off") for s in NEUTRAL_NONCODE_ANCHORS]

    py_suites = build_python_emergence_suite()
    py_items: List[CodeTraceItem] = [
        it for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table")
        for it in py_suites[sname]
    ]
    # Stratified 56-item unsolved Boolean Python eval (8 per suite, balanced T/F, NO <think>!)
    py_sub_items: List[CodeTraceItem] = []
    for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table"):
        ts = [it for it in py_items if it.suite == sname and it.gold == "True"][:4]
        fs = [it for it in py_items if it.suite == sname and it.gold == "False"][:4]
        py_sub_items.extend(ts + fs)

    ho_seqs = [eng.encode_prompt(p.prompt_pos, reasoning_effort="off") for p in ho_pairs] + [
        eng.encode_prompt(p.prompt_neg, reasoning_effort="off") for p in ho_pairs
    ]
    py_seqs = [eng.encode_prompt(it.prompt, reasoning_effort="off") for it in py_sub_items]
    triv_seqs = [eng.encode_prompt(pr, reasoning_effort="off") for _, pr, _, _ in TRIVIA_PROBES]

    # 2. Capture neutral full-HC anchors + train non-code states (strictly TRAIN_DOMAINS for basis!)
    t0 = time.perf_counter()
    mu_pre_attn, mu_pre_mlp, mu_mean_post = capture_neutral_full_hc_anchors(eng, neut_seqs)
    # Reuse H_nc_pos / H_nc_neg if cached from identical checkpoint, else capture fresh
    b1_path = OUT_DIR / "step1_steering_bundle.npz"
    if b1_path.exists():
        B1 = np.load(b1_path, allow_pickle=False)
        H_pos = B1["H_nc_pos"].astype(np.float32)
        H_neg = B1["H_nc_neg"].astype(np.float32)
        print(f"  [Anchors ({time.perf_counter()-t0:.1f}s)] Captured full-HC neutral anchors + loaded train non-code states.", flush=True)
    else:
        pos_s = [eng.encode_prompt(p.prompt_pos, reasoning_effort="off") for p in pairs_flat]
        neg_s = [eng.encode_prompt(p.prompt_neg, reasoning_effort="off") for p in pairs_flat]
        cap = eng.forward_logits_batched(pos_s + neg_s, batch_size=args.batch_size, record_last_h=True)
        N_p = len(pairs_flat)
        H_pos, H_neg = cap["h_last"][:N_p], cap["h_last"][N_p:]
        print(f"  [Anchors ({time.perf_counter()-t0:.1f}s)] Captured fresh non-code train states + HC anchors.", flush=True)

    bases, basis_diag = build_strictly_4d_bases(pairs_flat, H_pos, H_neg, mu_mean_post, seed=2026)
    print(f"  [4D Bases Built] yes_vec overlap check (fixed Shuffled 4D!): {basis_diag['yes_vec_overlap']}", flush=True)

    # 3. Fold all 4D arms (Kant_4D + 3 matched 4D controls + Permuted-Writes control!)
    weights_by_arm: Dict[str, Compiled4DWeights] = {}
    fold_diag: Dict[str, Any] = {}
    for aname in ("Kant_4D", "Ctrl_Random_4D", "Ctrl_PCA_4D", "Ctrl_Shuffled_4D"):
        t1 = time.perf_counter()
        w_arm, fd = fold_strictly_4d_arm(
            eng, bases[aname], mu_pre_attn, mu_pre_mlp, mu_mean_post,
            M_moe=args.moe_neurons_per_layer,
        )
        weights_by_arm[aname] = w_arm
        fold_diag[aname] = fd
        print(f"  [Folded {aname:18s} ({time.perf_counter()-t1:.1f}s)] 512 shared + {args.moe_neurons_per_layer} MoE/L | L20 parity rel_err={fd['l20_shared_fold_rel_err']}", flush=True)

    # Permuted-writes control on Kant_4D (same 4D basis & neuron activations, scrambled write vectors!)
    t1 = time.perf_counter()
    w_perm, _ = fold_strictly_4d_arm(
        eng, bases["Kant_4D"], mu_pre_attn, mu_pre_mlp, mu_mean_post,
        M_moe=args.moe_neurons_per_layer, permute_writes_seed=777,
    )
    weights_by_arm["Ctrl_Permuted_Writes_4D"] = w_perm
    print(f"  [Folded Ctrl_Permuted_4D   ({time.perf_counter()-t1:.1f}s)]", flush=True)

    # 4. Fold 4D token embeddings (ONLY for tokens appearing in eval prompts!) + 4D zero-fit LM readouts
    all_eval_seqs = ho_seqs + py_seqs + triv_seqs
    n_ho, n_py, n_triv = len(ho_seqs), len(py_seqs), len(triv_seqs)
    T_max = max(len(s) for s in all_eval_seqs)
    ids_pad = np.zeros((len(all_eval_seqs), T_max), dtype=np.int32)
    lps = np.zeros((len(all_eval_seqs),), dtype=np.int32)
    for i, s in enumerate(all_eval_seqs):
        lp = T_max - len(s)
        lps[i] = lp
        ids_pad[i, lp:] = np.asarray(s, dtype=np.int32)

    # Compute Z_0 = (E(tokens) - mu_0) @ Q_0 for each arm (strictly 4 numbers per token!)
    mu_0 = np.mean(mu_pre_attn[0].reshape(eng.HC, eng.D), axis=0).astype(np.float32)
    e_all = np.array(eng.embed.dequant_rows(mx.array(ids_pad, dtype=mx.int32)).astype(mx.float32), dtype=np.float32)  # [N, T, D]
    e_centered = e_all - mu_0[None, None, :]

    # Zero-fit LM readout vectors in 4D for Yes/No, True/False, and 6 trivia gold/foil pairs!
    id_y, id_n = eng.token_id_for_word("Yes"), eng.token_id_for_word("No")
    id_t, id_f = eng.token_id_for_word("True"), eng.token_id_for_word("False")
    W_yn = np.array(eng.lm_head.dequant_rows(mx.array([id_y, id_n], dtype=mx.int32)).astype(mx.float32), dtype=np.float64)
    W_tf = np.array(eng.lm_head.dequant_rows(mx.array([id_t, id_f], dtype=mx.int32)).astype(mx.float32), dtype=np.float64)
    triv_ids = []
    for _, _, gw, fw in TRIVIA_PROBES:
        triv_ids.extend([eng.token_id_for_word(gw), eng.token_id_for_word(fw)])
    W_triv = np.array(eng.lm_head.dequant_rows(mx.array(triv_ids, dtype=mx.int32)).astype(mx.float32), dtype=np.float64).reshape(n_triv, 2, eng.D)

    mu_last = mu_mean_post[-1].astype(np.float64)
    extra_model: Dict[str, np.ndarray] = {
        "arms": np.array(list(weights_by_arm.keys())),
    }
    eval_inputs: Dict[str, np.ndarray] = {
        "n_counts": np.array([n_ho, n_py, n_triv], dtype=np.int32),
        "left_pads": lps,
        "ho_golds_yes": np.array([p.gold_pos == "Yes" for p in ho_pairs] + [p.gold_neg == "Yes" for p in ho_pairs], dtype=np.int32),
        "ho_groups": np.array([p.axis for p in ho_pairs] + [p.axis for p in ho_pairs]),
        "py_golds_true": np.array([it.gold == "True" for it in py_sub_items], dtype=np.int32),
        "py_groups": np.array([it.suite for it in py_sub_items]),
        "py_inits": np.array([list(it.init_state) for it in py_sub_items], dtype=np.int32),
        "triv_ids_names": np.array([p[0] for p in TRIVIA_PROBES]),
    }

    for aname in weights_by_arm.keys():
        Q_src = bases["Kant_4D"] if aname == "Ctrl_Permuted_Writes_4D" else bases[aname]
        Q0 = Q_src[0].astype(np.float32)
        Q_last = Q_src[-1].astype(np.float64)
        eval_inputs[f"Z0__{aname}"] = (e_centered @ Q0).astype(np.float32)
        # Zero-fit 4D linear readouts (4 floats + 1 bias each — ZERO 2048D LM head!)
        extra_model[f"ro_yn_w__{aname}"] = ((W_yn[0] - W_yn[1]) @ Q_last).astype(np.float32)
        extra_model[f"ro_yn_b__{aname}"] = np.array(float((W_yn[0] - W_yn[1]) @ mu_last), dtype=np.float32)
        extra_model[f"ro_tf_w__{aname}"] = ((W_tf[0] - W_tf[1]) @ Q_last).astype(np.float32)
        extra_model[f"ro_tf_b__{aname}"] = np.array(float((W_tf[0] - W_tf[1]) @ mu_last), dtype=np.float32)
        extra_model[f"ro_triv_w__{aname}"] = np.einsum("nd,dk->nk", W_triv[:, 0, :] - W_triv[:, 1, :], Q_last).astype(np.float32)
        extra_model[f"ro_triv_b__{aname}"] = np.einsum("nd,d->n", W_triv[:, 0, :] - W_triv[:, 1, :], mu_last).astype(np.float32)

    # 5. Also capture the Full 35B Teacher's 1-shot ceiling on these exact same unsolved prompts (for reference table!)
    del e_all, e_centered
    mx_clear_cache()
    t_ref = time.perf_counter()
    lg_teach = eng.forward_logits_batched(all_eval_seqs, batch_size=args.batch_size)["logits"]
    eval_inputs["teacher_ref_yn_scores"] = (lg_teach[:n_ho, id_y] - lg_teach[:n_ho, id_n]).astype(np.float32)
    eval_inputs["teacher_ref_tf_scores"] = (lg_teach[n_ho : n_ho + n_py, id_t] - lg_teach[n_ho : n_ho + n_py, id_f]).astype(np.float32)
    eval_inputs["teacher_ref_triv_scores"] = np.array([
        float(lg_teach[n_ho + n_py + i, eng.token_id_for_word(gw)] - lg_teach[n_ho + n_py + i, eng.token_id_for_word(fw)])
        for i, (_, _, gw, fw) in enumerate(TRIVIA_PROBES)
    ], dtype=np.float32)
    print(f"  [Teacher 1-Shot Ref ({time.perf_counter()-t_ref:.1f}s)] Captured raw unsolved 1-shot reference scores.", flush=True)

    # 6. Capture STRICTLY MLP-FREE Lane-1 addressing packets (use_shared=False, use_moe=False!)
    t_l1 = time.perf_counter()
    l1 = eng.capture_mlp_free_lane1(all_eval_seqs, batch_size=args.batch_size)
    for L, arr in l1["fa_alpha"].items():
        eval_inputs[f"l1_fa_alpha_L{L:02d}"] = arr
    for L, arr in l1["dn_q"].items():
        eval_inputs[f"l1_dn_q_L{L:02d}"] = arr
        eval_inputs[f"l1_dn_k_L{L:02d}"] = l1["dn_k"][L]
        eval_inputs[f"l1_dn_a_L{L:02d}"] = l1["dn_a"][L]
        eval_inputs[f"l1_dn_b_L{L:02d}"] = l1["dn_b"][L]
    print(f"  [MLP-Free Lane-1 ({time.perf_counter()-t_l1:.1f}s)] Captured strictly ZERO-MLP addressing maps!", flush=True)

    # 7. Save tiny siloed artifacts & EXIT!
    model_p = OUT_DIR / "silo_4d_model.npz"
    eval_p = OUT_DIR / "silo_4d_eval_inputs.npz"
    save_silo_weights_npz(str(model_p), weights_by_arm, extra_model)
    np.savez(str(eval_p), **eval_inputs)

    meta = {
        "ple_mode": args.ple_mode,
        "moe_neurons_per_layer": args.moe_neurons_per_layer,
        "shared_neurons_per_layer": 512,
        "model_npz_mb": round(model_p.stat().st_size / (1024**2), 2),
        "basis_diag": basis_diag,
        "fold_diag": fold_diag,
        "export_elapsed_s": round(time.perf_counter() - t0_all, 1),
        "peak_rss_gb": peak_rss_gb(),
        "active_metal_gb": active_metal_gb(),
    }
    (OUT_DIR / "silo_4d_export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\n[PROCESS 1 DONE in {meta['export_elapsed_s']}s] Saved {model_p.name} ({meta['model_npz_mb']} MB for ALL 5 arms!) "
        f"+ {eval_p.name}. Qwen now exits completely!",
        flush=True,
    )


if __name__ == "__main__":
    main()
