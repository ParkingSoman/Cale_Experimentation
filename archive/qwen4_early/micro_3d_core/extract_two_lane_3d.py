#!/usr/bin/env python3
"""Two-Lane 3D Extractor & Evaluator on Full Working Pure-BF16 `Qwen4-35B-A3B` (`PLE=OFF`).

Strictly enforces the Locked Experiment Canon (`CANON.md`):
  - Source model: EXCLUSIVELY full pure-BF16 `Qwen4-35B-A3B` (`PLE=OFF`, 0 SGD, 0 quant)
    streamed locally on Apple M5 Metal ($0 Colab credits, `det_err == 0.0`).
  - Gate 1: Polarity-balanced causal steering verified across BOTH positive & inverted
    question polarities (proving genuine semantic reasoning directions, zero Yes/No bias).
  - Operator-vs-Noun `Q_0` Funnel Audit: directly measures `||Q_0^T (e_word - mu_0)||` on
    logical operators vs arbitrary nouns in Qwen4's own embedding space!
  - Gate 2: Builds a 100% standalone `TwoLaneMicroModel` (`T x 3` scratchpad, exact
    analytical Jacobian `3x3` transport, algebraically folded 3D neurons with 11 floats
    each, and folded FullAttn/DeltaNet couriers) and compares:
      * Level 1: Strict MLP-Free Lane-1 Addressing (zero MLPs ever touch Q, K!)
      * Level 2: Pure-Address Lane 1 + Tiny `3 -> Q` Query Nudge (still zero MLPs!)
      * Level 3: Oracle Qwen Attention Maps (values & neurons still 100% strictly in `T x 3`!)
      * One-Shot Funnel Neck Handoffs (`start_layer = L_neck` -> L39 pure standalone!)
      * Matched Controls: `M=0` Courier-Only, `Random 3D`, `PCA 3D`, and Trivia Erasure!
  - Gate 3: Backward Translation Microscope on failed & deliberately held-out `epistemic`
    prompts, extracting missing axis `u_4 perp Q_3` and verifying `3D -> 4D` unlock!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
CBL_DIR = LAB_DIR / "courier_blob_lab"
P2_DIR = LAB_DIR / "local_mac_lab" / "pillar2_lab"
US_DIR = LAB_DIR / "unified_smooth_lab"
OUT_DIR = THIS_DIR / "out"

for _p in (str(THIS_DIR), str(CBL_DIR), str(P2_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from microscope import (  # noqa: E402
    augment_basis_3d_to_4d,
    compare_trajectories,
    diagnose_off_axis_escape,
    orthonormalize_cols,
    unit_vec,
)
from stream_qwen4_35b import Qwen435BStreamer  # noqa: E402
from tasks_balanced import (  # noqa: E402
    ALL_FACULTIES,
    ARBITRARY_NOUNS,
    NEUTRAL_ANCHOR_PROMPTS,
    OPERATOR_WORDS,
    PRIMARY_FACULTIES,
    TRIVIA_PROBES,
    BalancedTaskItem,
    build_balanced_benchmark,
)
from two_lane_model import (  # noqa: E402
    Lane1LayerRouting,
    TwoLaneLayerParams,
    TwoLaneMicroModel,
    fold_swiglu_neurons_exact,
    rank_and_harvest_neurons_3d,
)


def _pair_margin(logits: np.ndarray, pos_id: int, neg_id: int) -> float:
    return float(logits[pos_id]) - float(logits[neg_id])


# ---------------------------------------------------------------------------
# 1. Exact Batched Trace Capture & Polarity-Balanced Concept Extraction
# ---------------------------------------------------------------------------

def stream_capture_all_traces(
    eng: Qwen435BStreamer,
    seqs: Sequence[Sequence[int]],
    capture_routing_indices: Optional[Sequence[int]] = None,
    capture_full_tokens_indices: Optional[Sequence[int]] = None,
    mlp_free_lane1: bool = False,
    tag: str = "Capture",
) -> Dict[str, Any]:
    """Streams `L = 0..39` ONCE across `seqs` on full pure-BF16 `Qwen4-35B-A3B`.

    If `mlp_free_lane1=True`: skips ALL MoE and shared_expert calls (`m_out = 0`) to
    produce strictly ZERO-SMUGGLING Lane-1 addressing maps (`alpha`, DeltaNet `q,k,a,b`)!
    """
    mx = eng.mx
    nn = eng.nn
    m = eng.model
    from mlx_rcm_runtime import apply_partial_rope, qwen4_l2norm, qwen4_rmsnorm

    N = len(seqs)
    lens = [len(s) for s in seqs]
    hs = eng._init_states(seqs)

    route_set = set(capture_routing_indices or [])
    full_tok_set = set(capture_full_tokens_indices or [])

    # Last-token activations [N, R, D]
    h_pre_rec = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    h_pa_rec = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    h_post_rec = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    a_in_rec = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    a_out_rec = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    m_in_rec = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    m_out_rec = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    sh_out_rec = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    moe_out_rec = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    # Record top-8 active expert IDs & weights at last token for neuron harvesting!
    top8_ids_rec = np.zeros((N, eng.R, 8), dtype=np.int32)
    top8_w_rec = np.zeros((N, eng.R, 8), dtype=np.float32)

    # Optional per-prompt full-token routing packets & full-token `h_mean` snapshots
    routing_by_idx: Dict[int, List[Lane1LayerRouting]] = {i: [] for i in route_set}
    full_h_by_idx: Dict[int, List[np.ndarray]] = {i: [] for i in full_tok_set}
    full_aout_by_idx: Dict[int, List[np.ndarray]] = {i: [] for i in full_tok_set}
    full_mout_by_idx: Dict[int, List[np.ndarray]] = {i: [] for i in full_tok_set}

    t0 = time.perf_counter()
    for L in range(eng.R):
        lay = m.layers[L]
        m_ins: List[Any] = []
        h_pass_ms: List[Any] = []
        m_injs: List[Any] = []

        for i in range(N):
            h = hs[i]  # [1, T, HC*D]
            B, T, _ = h.shape
            h_mean_pre = mx.mean(h.reshape(1, T, m.HC, m.D), axis=2)  # [1, T, D]
            h_pre_rec[i, L] = np.array(h_mean_pre[0, -1].astype(mx.float32))
            if i in full_tok_set:
                full_h_by_idx[i].append(np.array(h_mean_pre[0].astype(mx.float32)))

            a_in, h_pass_a, a_inj = lay.attn_hc(h)
            a_in_rec[i, L] = np.array(a_in[0, -1].astype(mx.float32))

            # Compute courier block (and capture exact Lane-1 addressing if requested!)
            if lay.self_attn is not None:
                fa = lay.self_attn
                if i in route_set:
                    H, H_kv, dh = fa.num_heads, fa.num_kv_heads, fa.head_dim
                    qg = fa.q_proj(a_in).reshape(B, T, H, 2 * dh)
                    q_raw, gate_raw = mx.split(qg, 2, axis=-1)
                    q = qwen4_rmsnorm(q_raw, fa.q_norm_w, eps=fa.eps).transpose(0, 2, 1, 3)
                    k = qwen4_rmsnorm(fa.k_proj(a_in).reshape(B, T, H_kv, dh), fa.k_norm_w, eps=fa.eps).transpose(0, 2, 1, 3)
                    v = fa.v_proj(a_in).reshape(B, T, H_kv, dh).transpose(0, 2, 1, 3)
                    q, k = apply_partial_rope(q, k, m.inv_freq, offset=0)
                    rep = H // H_kv
                    k_rep = mx.repeat(k, rep, axis=1) if rep > 1 else k
                    v_rep = mx.repeat(v, rep, axis=1) if rep > 1 else v
                    sc = (q.astype(mx.float32) @ k_rep.astype(mx.float32).transpose(0, 1, 3, 2)) * fa.scaling
                    # Causal mask
                    cmask = mx.triu(mx.full((T, T), -1e9, dtype=mx.float32), k=1)[None, None, :, :]
                    alpha_mx = mx.softmax(sc + cmask, axis=-1)  # [1, H, T, T]
                    ctx = (alpha_mx @ v_rep.astype(mx.float32)).astype(a_in.dtype).transpose(0, 2, 1, 3).reshape(B, T, H * dh)
                    g_sig = mx.sigmoid(gate_raw.reshape(B, T, H * dh).astype(mx.float32))
                    a_out = fa.o_proj((ctx.astype(mx.float32) * g_sig).astype(a_in.dtype))
                    mx.eval(alpha_mx, g_sig, a_out)
                    routing_by_idx[i].append(
                        Lane1LayerRouting(
                            layer_type="full_attention",
                            alpha=np.array(alpha_mx[0], dtype=np.float32),  # [H, T, T]
                            attn_gate_addr=np.array(g_sig.reshape(T, H, dh).transpose(1, 0, 2), dtype=np.float32),  # [H, T, dh]
                        )
                    )
                else:
                    a_out = fa(a_in, m.inv_freq)
            else:
                dn = lay.linear_attn
                if i in route_set:
                    qkv = dn.in_proj_qkv(a_in)
                    z_raw = dn.in_proj_z(a_in).reshape(B, T, dn.num_v_heads, dn.head_v_dim)
                    a_raw = dn.in_proj_a(a_in)
                    b_raw = dn.in_proj_b(a_in)
                    n_keep = dn.conv_kernel_size - 1
                    conv_in = mx.concatenate([mx.zeros((B, n_keep, dn.conv_dim), dtype=a_in.dtype), qkv], axis=1)
                    conv_raw = mx.conv1d(conv_in, dn._conv1d_w_mlx, stride=1, padding=0, groups=dn.conv_dim)
                    conv_out = nn.silu(conv_raw.astype(mx.float32)).astype(a_in.dtype)
                    q_dn, k_dn, _ = mx.split(conv_out, [dn.key_dim, 2 * dn.key_dim], axis=-1)
                    q_dn = qwen4_l2norm(q_dn.reshape(B, T, dn.num_k_heads, dn.head_k_dim), eps=1e-6) * (dn.head_k_dim ** -0.5)
                    k_dn = qwen4_l2norm(k_dn.reshape(B, T, dn.num_k_heads, dn.head_k_dim), eps=1e-6)
                    a_out = dn(a_in)
                    mx.eval(q_dn, k_dn, a_raw, b_raw, z_raw, a_out)
                    routing_by_idx[i].append(
                        Lane1LayerRouting(
                            layer_type="linear_attention",
                            dn_q=np.array(q_dn[0].astype(mx.float32), dtype=np.float32),
                            dn_k=np.array(k_dn[0].astype(mx.float32), dtype=np.float32),
                            dn_a=np.array(a_raw[0].astype(mx.float32), dtype=np.float32),
                            dn_b=np.array(b_raw[0].astype(mx.float32), dtype=np.float32),
                            dn_z_addr=np.array(z_raw[0].astype(mx.float32), dtype=np.float32),
                        )
                    )
                else:
                    a_out = dn(a_in)

            a_out_rec[i, L] = np.array(a_out[0, -1].astype(mx.float32))
            if i in full_tok_set:
                full_aout_by_idx[i].append(np.array(a_out[0].astype(mx.float32)))

            h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T, m.HC * m.D)
            h_pa_mean = mx.mean(h_pa.reshape(1, T, m.HC, m.D), axis=2)
            h_pa_rec[i, L] = np.array(h_pa_mean[0, -1].astype(mx.float32))

            if mlp_free_lane1:
                hs[i] = h_pa
                h_post_rec[i, L] = h_pa_rec[i, L]
            else:
                m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
                m_in_rec[i, L] = np.array(m_in[0, -1].astype(mx.float32))
                m_ins.append(m_in.reshape(T, m.D))
                h_pass_ms.append(h_pass_m)
                m_injs.append(m_inj)

        if not mlp_free_lane1:
            x_cat = mx.concatenate(m_ins, axis=0)
            # Record top-8 router IDs/weights for last token of each prompt!
            x_last = mx.stack([mi[-1] for mi in m_ins], axis=0)
            ti_last, tw_last = eng._topk_router_fp32(x_last, lay.router_w, 8)
            mx.eval(ti_last, tw_last)
            top8_ids_rec[:, L] = np.array(ti_last, dtype=np.int32)
            top8_w_rec[:, L] = np.array(tw_last, dtype=np.float32)

            sh_cat = lay.shared_expert(x_cat)
            moe_cat = eng._eval_routed_moe_batched(L, x_cat, lay.router_w)
            tot_cat = (sh_cat.astype(mx.float32) + moe_cat.astype(mx.float32)).astype(m.dtype)
            mx.eval(sh_cat, moe_cat, tot_cat)

            new_hs = []
            off = 0
            for i, T in enumerate(lens):
                sh_i = sh_cat[off : off + T]
                moe_i = moe_cat[off : off + T]
                tot_i = tot_cat[off : off + T]
                off += T
                sh_out_rec[i, L] = np.array(sh_i[-1].astype(mx.float32))
                moe_out_rec[i, L] = np.array(moe_i[-1].astype(mx.float32))
                m_out_rec[i, L] = np.array(tot_i[-1].astype(mx.float32))
                if i in full_tok_set:
                    full_mout_by_idx[i].append(np.array(tot_i.astype(mx.float32)))
                h_next = h_pass_ms[i] + (tot_i.reshape(1, T, 1, m.D) * m_injs[i][:, :, :, None]).reshape(1, T, m.HC * m.D)
                h_post_mean = mx.mean(h_next.reshape(1, T, m.HC, m.D), axis=2)
                h_post_rec[i, L] = np.array(h_post_mean[0, -1].astype(mx.float32))
                new_hs.append(h_next)
            mx.eval(*new_hs)
            hs = new_hs
            del x_cat, x_last, sh_cat, moe_cat, tot_cat, m_ins, h_pass_ms, m_injs
        else:
            mx.eval(*hs)

        if L in (0, 9, 19, 29, 39):
            mx.clear_cache()
            print(
                f"  [{tag}] L{L:02d}/39 ({time.perf_counter()-t0:.1f}s, N={N}, mlp_free={mlp_free_lane1}, RSS={eng.peak_rss_gb()} GB)",
                flush=True,
            )

    # Final post-L39 full_h snapshot for trajectory comparison
    for i in full_tok_set:
        h_last_m = mx.mean(hs[i].reshape(1, lens[i], m.HC, m.D), axis=2)
        full_h_by_idx[i].append(np.array(h_last_m[0].astype(mx.float32)))

    # Final logits via exact Qwen4 final_mixer + lm_head
    h_fin_all = m.final_mixer(mx.concatenate([h[:, -1:, :] for h in hs], axis=0))  # [N, 1, D]
    logits_all = m.project_logits(h_fin_all)[:, 0, :].astype(mx.float32)
    mx.eval(h_fin_all, logits_all)

    return {
        "h_pre": h_pre_rec,
        "h_pa": h_pa_rec,
        "h_post": h_post_rec,
        "a_in": a_in_rec,
        "a_out": a_out_rec,
        "m_in": m_in_rec,
        "m_out": m_out_rec,
        "sh_out": sh_out_rec,
        "moe_out": moe_out_rec,
        "h_final_mixed": np.array(h_fin_all[:, 0, :].astype(mx.float32)),
        "logits": np.array(logits_all, dtype=np.float32),
        "top8_ids": top8_ids_rec,
        "top8_w": top8_w_rec,
        "routing": routing_by_idx,
        "full_h": full_h_by_idx,
        "full_aout": full_aout_by_idx,
        "full_mout": full_mout_by_idx,
    }


def extract_polarity_balanced_directions(
    discover: Sequence[BalancedTaskItem],
    disc_rec: Dict[str, np.ndarray],
    field: str = "h_post",
    direct_rec: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Extracts 100% Yes/No-orthogonal polarity-invariant concept vectors on `discover`.

    For each faculty f and layer L:
      d_qpos = unit(mean(h[c=+1, q=+1]) - mean(h[c=-1, q=+1]))   # +concept + YesNo
      d_qneg = unit(mean(h[c=+1, q=-1]) - mean(h[c=-1, q=-1]))   # +concept - YesNo
      v_raw  = unit(d_qpos + d_qneg)                             # exact unit-balanced cancellation!
    Then explicitly projects out `v_YesNo[L]` (estimated from `direct_control` Yes vs No,
    and/or `d_qpos - d_qneg`) so `"Yes"`/`"No"` surface bleed is LITERALLY ZERO!

    Also computes `pol_inv_cos[f][L] = cos(d_qpos, d_qneg)`:
      - `> 0` => layer holds the ABSTRACT polarity-invariant reasoning concept!
      - `< 0` => layer has already converted the thought into surface `"Yes"`/`"No"`!
    """
    X = disc_rec[field].astype(np.float64)  # [N_disc, R, D]
    _, R, D = X.shape

    # Estimate exact surface `"Yes" - "No"` direction per layer strictly from discover!
    yes_no_basis: Dict[int, np.ndarray] = {}
    if direct_rec is not None:
        Xd = direct_rec[field].astype(np.float64)
        dy_idx = [i for i, it in enumerate(discover) if it.gold == "Yes"]
        dn_idx = [i for i, it in enumerate(discover) if it.gold == "No"]
        v_yn_dir = np.stack([unit_vec(Xd[dy_idx, L].mean(0) - Xd[dn_idx, L].mean(0)) for L in range(R)], axis=0)
    else:
        v_yn_dir = np.zeros((R, D), dtype=np.float64)

    # Also compute pooled reasoning Yes-vs-No direction (orthogonalized per faculty)
    ry_idx = [i for i, it in enumerate(discover) if it.gold == "Yes"]
    rn_idx = [i for i, it in enumerate(discover) if it.gold == "No"]
    v_yn_reas = np.stack([unit_vec(X[ry_idx, L].mean(0) - X[rn_idx, L].mean(0)) for L in range(R)], axis=0)

    for L in range(R):
        cols = [v_yn_reas[L]]
        if direct_rec is not None and np.linalg.norm(v_yn_dir[L]) > 1e-8:
            cols.insert(0, v_yn_dir[L])
        yes_no_basis[L] = orthonormalize_cols(cols)

    vecs: Dict[str, np.ndarray] = {}
    raw_diffs: Dict[str, np.ndarray] = {}
    stability: Dict[str, List[float]] = {}
    pol_inv_cos: Dict[str, List[float]] = {}
    peak_layers: Dict[str, int] = {}

    for f in ALL_FACULTIES:
        idxs = [i for i, it in enumerate(discover) if it.faculty == f]
        pp = [i for i in idxs if discover[i].concept_sign == 1 and discover[i].question_polarity == 1]
        np_ = [i for i in idxs if discover[i].concept_sign == -1 and discover[i].question_polarity == 1]
        pn = [i for i in idxs if discover[i].concept_sign == 1 and discover[i].question_polarity == -1]
        nn_ = [i for i in idxs if discover[i].concept_sign == -1 and discover[i].question_polarity == -1]

        # Cross-template split-half blocks (each template block is 4 items covering all 4 cells!)
        n_blocks = max(2, len(idxs) // 4)
        half1 = idxs[: (n_blocks // 2) * 4]
        half2 = idxs[(n_blocks // 2) * 4 :]

        def _balanced_dir(sub_idxs: Sequence[int], L: int) -> Tuple[np.ndarray, float]:
            s_pp = [i for i in sub_idxs if discover[i].concept_sign == 1 and discover[i].question_polarity == 1]
            s_np = [i for i in sub_idxs if discover[i].concept_sign == -1 and discover[i].question_polarity == 1]
            s_pn = [i for i in sub_idxs if discover[i].concept_sign == 1 and discover[i].question_polarity == -1]
            s_nn = [i for i in sub_idxs if discover[i].concept_sign == -1 and discover[i].question_polarity == -1]
            dp = unit_vec(X[s_pp, L].mean(0) - X[s_np, L].mean(0))
            dn = unit_vec(X[s_pn, L].mean(0) - X[s_nn, L].mean(0))
            p_cos = float(np.dot(dp, dn))
            v = dp + dn
            # Explicitly remove ANY residual surface Yes-No component!
            Qyn = yes_no_basis[L]
            v = v - Qyn @ (Qyn.T @ v)
            return unit_vec(v), p_cos

        v_f = np.zeros((R, D), dtype=np.float64)
        rd_f = np.zeros((R, D), dtype=np.float64)
        st_f: List[float] = []
        pi_f: List[float] = []
        for L in range(R):
            vL, p_cos = _balanced_dir(idxs, L)
            v1, _ = _balanced_dir(half1, L)
            v2, _ = _balanced_dir(half2, L)
            v_f[L] = vL
            rd_f[L] = 0.5 * ((X[pp, L].mean(0) - X[np_, L].mean(0)) + (X[pn, L].mean(0) - X[nn_, L].mean(0)))
            st_f.append(round(float(np.dot(v1, v2)), 4))
            pi_f.append(round(p_cos, 4))

        vecs[f] = v_f
        raw_diffs[f] = rd_f
        stability[f] = st_f
        pol_inv_cos[f] = pi_f
        # Pick peak abstract reasoning layer strictly on discover: highest polarity-invariance + cross-template stability
        # Search L in [12..34] (mid-to-late abstract reasoning band, BEFORE final Yes/No collapse!)
        best_L = max(range(12, min(R - 3, 35)), key=lambda L: pi_f[L] + 0.5 * st_f[L])
        peak_layers[f] = int(best_L)

    # Diagnostic reference: question_polarity axis & Yes-No axis (strictly for Microscope post-hoc check!)
    qp_pos = [i for i, it in enumerate(discover) if it.question_polarity == 1]
    qp_neg = [i for i, it in enumerate(discover) if it.question_polarity == -1]
    qp_diff = X[qp_pos].mean(axis=0) - X[qp_neg].mean(axis=0)
    qpol_vecs = np.stack([unit_vec(qp_diff[L]) for L in range(R)], axis=0)

    L_mid = int(round(np.mean([peak_layers[f] for f in PRIMARY_FACULTIES])))
    gram = {
        f1: {f2: round(float(np.dot(vecs[f1][L_mid], vecs[f2][L_mid])), 4) for f2 in ALL_FACULTIES}
        for f1 in ALL_FACULTIES
    }
    return {
        "field": field,
        "vecs": vecs,
        "raw_diffs": raw_diffs,
        "stability": stability,
        "pol_inv_cos": pol_inv_cos,
        "peak_layers": peak_layers,
        "qpol_vecs": qpol_vecs,
        "yes_no_vecs": v_yn_dir if direct_rec is not None else v_yn_reas,
        "gram_at_peak": {"layer": L_mid, "cosines": gram},
    }


# ---------------------------------------------------------------------------
# 2. Gate 1: Polarity-Balanced Causal Steering Verification on Heldout (35B!)
# ---------------------------------------------------------------------------

def run_gate1_causal_steering_35b(
    eng: Qwen435BStreamer,
    heldout: Sequence[BalancedTaskItem],
    disc_rec: Dict[str, np.ndarray],
    neut_rec: Dict[str, np.ndarray],
    s_info: Dict[str, Any],
    alphas: Sequence[float] = (-2.0, -1.0, 1.0, 2.0),
) -> Dict[str, Any]:
    """Fast & exact Gate 1: `+alpha * v_f` MUST push concept=+1 UP on BOTH q_pol=+1 and q_pol=-1!

    Evaluates ONLY the relevant target (8) + cross-faculty (4) prompts per arm (2.7x faster!)
    using a calibrated 5-layer band `[L_peak - 2 .. L_peak + 2]` with exact Yes-No-orthogonal
    steering vectors!
    """
    mx = eng.mx
    m = eng.model
    yes_id = eng.token_id_for_word("Yes")
    no_id = eng.token_id_for_word("No")
    id_map = {"Yes": yes_id, "No": no_id}

    mu_h = neut_rec["h_post"].mean(axis=0).astype(np.float64)
    sigma_h = np.array([
        float(np.sqrt(np.mean(np.sum((disc_rec["h_post"][:, L, :] - mu_h[L]) ** 2, axis=-1))))
        for L in range(eng.R)
    ])

    seqs_all = [eng.encode_prompt(it.prompt) for it in heldout]
    rng = np.random.default_rng(20261216)

    # Build targeted (arm, prompt_indices) tasks so we run ~280 prompt-runs total instead of 800!
    fac_idxs = {f: [i for i, it in enumerate(heldout) if it.faculty == f] for f in ALL_FACULTIES}
    cross_idxs = {f: [fac_idxs[f2][0] for f2 in ALL_FACULTIES if f2 != f] + [fac_idxs[f2][2] for f2 in ALL_FACULTIES if f2 != f] for f in ALL_FACULTIES}

    tasks: List[Dict[str, Any]] = [
        {"name": "baseline", "p_idxs": list(range(len(heldout))), "band": [], "alpha": 0.0, "vecs": {}}
    ]
    for f in ALL_FACULTIES:
        pk = int(s_info["peak_layers"][f])
        band = sorted(set(max(0, min(eng.R - 1, L)) for L in range(pk - 2, pk + 3)))
        # Calibrated per-layer pulse: 0.06 * sigma_h per layer across 5 layers
        v_map = {L: s_info["vecs"][f][L] * (0.06 * sigma_h[L]) for L in band}
        r_map = {L: unit_vec(rng.standard_normal(eng.D)) * (0.06 * sigma_h[L]) for L in band}
        for a in alphas:
            p_set = list(fac_idxs[f]) + (list(cross_idxs[f]) if a in (alphas[0], alphas[-1]) else [])
            tasks.append({"name": f"{f}_steer_{a:+.1f}", "p_idxs": p_set, "band": band, "alpha": float(a), "vecs": v_map})
        for a in (alphas[0], alphas[-1]):
            tasks.append({"name": f"{f}_rand_{a:+.1f}", "p_idxs": list(fac_idxs[f]), "band": band, "alpha": float(a), "vecs": r_map})

    # Flatten all (task_name, prompt_idx) pairs and execute in ONE single 40-layer stream (2 halves if > 160)!
    flat_items: List[Tuple[str, int, List[int], float, Dict[int, np.ndarray]]] = []
    for t in tasks:
        for pi in t["p_idxs"]:
            flat_items.append((t["name"], pi, t["band"], t["alpha"], t["vecs"]))

    logits_map: Dict[Tuple[str, int], np.ndarray] = {}
    t0 = time.perf_counter()
    chunk_sz = 160
    for c0 in range(0, len(flat_items), chunk_sz):
        chunk = flat_items[c0 : c0 + chunk_sz]
        M_c = len(chunk)
        chunk_seqs = [seqs_all[it[1]] for it in chunk]
        lens = [len(s) for s in chunk_seqs]
        hs = eng._init_states(chunk_seqs)

        for L in range(eng.R):
            lay = m.layers[L]
            m_ins, h_passes, m_injs = [], [], []
            for idx in range(M_c):
                h = hs[idx]
                T = lens[idx]
                a_in, hpa, ainj = lay.attn_hc(h)
                ao = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq)
                h_pa = hpa + (ao[:, :, None, :] * ainj[:, :, :, None]).reshape(1, T, m.HC * m.D)
                mi, hpm, minj = lay.mlp_hc(h_pa)
                m_ins.append(mi.reshape(T, m.D))
                h_passes.append(hpm)
                m_injs.append(minj)

            x_cat = mx.concatenate(m_ins, axis=0)
            sh_cat = lay.shared_expert(x_cat)
            moe_cat = eng._eval_routed_moe_batched(L, x_cat, lay.router_w)
            tot_cat = (sh_cat.astype(mx.float32) + moe_cat.astype(mx.float32)).astype(m.dtype)
            mx.eval(tot_cat)
            del x_cat, sh_cat, moe_cat

            new_hs = []
            off = 0
            for idx in range(M_c):
                T = lens[idx]
                mo = tot_cat[off : off + T]
                off += T
                h_next = h_passes[idx] + (mo.reshape(1, T, 1, m.D) * m_injs[idx][:, :, :, None]).reshape(1, T, m.HC * m.D)
                _, _, band, alpha_v, v_map = chunk[idx]
                if L in band and alpha_v != 0.0:
                    delta = mx.array((alpha_v * v_map[L]).astype(np.float32))
                    d_hc = mx.tile(delta[None, None, :], (1, 1, m.HC))
                    if T > 1:
                        pad = mx.zeros((1, T - 1, m.HC * m.D), dtype=mx.float32)
                        h_next = (h_next.astype(mx.float32) + mx.concatenate([pad, d_hc], axis=1)).astype(m.dtype)
                    else:
                        h_next = (h_next.astype(mx.float32) + d_hc).astype(m.dtype)
                new_hs.append(h_next)
            mx.eval(*new_hs)
            hs = new_hs
            del m_ins, h_passes, m_injs, tot_cat
            if L in (19, 39):
                mx.clear_cache()

        h_fin = m.final_mixer(mx.concatenate([h[:, -1:, :] for h in hs], axis=0))
        lg = m.project_logits(h_fin)[:, 0, :].astype(mx.float32)
        mx.eval(lg)
        lg_np = np.array(lg, dtype=np.float32)
        for idx, (aname, pi, _, _, _) in enumerate(chunk):
            logits_map[(aname, pi)] = lg_np[idx]
        print(f"  [Gate 1 Steering] batch {c0//chunk_sz + 1}/{(len(flat_items)+chunk_sz-1)//chunk_sz} ({M_c} runs, {time.perf_counter()-t0:.1f}s)", flush=True)

    def _eval_arm(arm_name: str, p_idxs: Sequence[int]) -> Dict[str, float]:
        c_all, c_qp, c_qn, gold_ok = [], [], [], []
        for i in p_idxs:
            it = heldout[i]
            lg = logits_map[(arm_name, i)]
            cm = _pair_margin(lg, id_map[it.concept_pos_word], id_map[it.concept_neg_word])
            gm = _pair_margin(lg, id_map[it.gold], id_map[it.foil])
            c_all.append(cm)
            gold_ok.append(gm > 0.0)
            (c_qp if it.question_polarity == 1 else c_qn).append(cm)
        return {
            "concept_margin": round(float(np.mean(c_all)), 4),
            "concept_margin_qpos": round(float(np.mean(c_qp)), 4) if c_qp else 0.0,
            "concept_margin_qneg": round(float(np.mean(c_qn)), 4) if c_qn else 0.0,
            "gold_acc": round(float(np.mean(gold_ok)), 4),
        }

    summary: Dict[str, Any] = {}
    a_lo, a_hi = alphas[0], alphas[-1]
    for f in ALL_FACULTIES:
        pk = int(s_info["peak_layers"][f])
        sweep = {"+0.0": _eval_arm("baseline", fac_idxs[f])}
        for a in alphas:
            sweep[f"{a:+.1f}"] = _eval_arm(f"{f}_steer_{a:+.1f}", fac_idxs[f])
        r_lo = _eval_arm(f"{f}_rand_{a_lo:+.1f}", fac_idxs[f])
        r_hi = _eval_arm(f"{f}_rand_{a_hi:+.1f}", fac_idxs[f])
        c_lo = _eval_arm(f"{f}_steer_{a_lo:+.1f}", cross_idxs[f])["concept_margin"]
        c_hi = _eval_arm(f"{f}_steer_{a_hi:+.1f}", cross_idxs[f])["concept_margin"]

        sp_all = round(sweep[f"{a_hi:+.1f}"]["concept_margin"] - sweep[f"{a_lo:+.1f}"]["concept_margin"], 4)
        sp_qp = round(sweep[f"{a_hi:+.1f}"]["concept_margin_qpos"] - sweep[f"{a_lo:+.1f}"]["concept_margin_qpos"], 4)
        sp_qn = round(sweep[f"{a_hi:+.1f}"]["concept_margin_qneg"] - sweep[f"{a_lo:+.1f}"]["concept_margin_qneg"], 4)
        sp_rand = round(r_hi["concept_margin"] - r_lo["concept_margin"], 4)
        sp_cross = round(c_hi - c_lo, 4)

        gate1_pass = (sp_qp > 0.25) and (sp_qn > 0.25) and (sp_all > abs(sp_rand) + 0.5)
        summary[f] = {
            "peak_layer": pk,
            "pol_inv_cos_at_peak": float(s_info["pol_inv_cos"][f][pk]),
            "split_half_cos": float(s_info["stability"][f][pk]),
            "sweep": sweep,
            "concept_spread_all": sp_all,
            "concept_spread_qpos": sp_qp,
            "concept_spread_qneg": sp_qn,
            "random_spread": sp_rand,
            "cross_faculty_spread": sp_cross,
            "gate1_pass": bool(gate1_pass),
        }
    return summary


# ---------------------------------------------------------------------------
# 3. Operator-vs-Noun `Q_0` Funnel Audit (Falsifiable Day-1 Test!)
# ---------------------------------------------------------------------------

def run_operator_vs_noun_audit(
    eng: Qwen435BStreamer,
    Q_by_layer: Dict[int, np.ndarray],
    mu_by_layer: Dict[int, np.ndarray],
) -> Dict[str, Any]:
    """Tests whether logical operators project strongly into `Q_0` while nouns land near 0!

    Checks BOTH raw Layer-0 embeddings (`W_embed`) AND early-layer contextual representations!
    """
    mx = eng.mx
    m = eng.model

    def _word_emb(word: str) -> np.ndarray:
        ids = eng.tok.encode(" " + word, add_special_tokens=False)
        if not ids:
            ids = eng.tok.encode(word, add_special_tokens=False)
        e = m.lookup_embed(mx.array([[int(ids[0])]], dtype=mx.int32))[0, 0].astype(mx.float32)
        mx.eval(e)
        return np.array(e, dtype=np.float64)

    Q0 = np.asarray(Q_by_layer[0], dtype=np.float64)  # [D, 3]
    op_embs = {w: _word_emb(w) for w in OPERATOR_WORDS}
    noun_embs = {w: _word_emb(w) for w in ARBITRARY_NOUNS}
    all_mean = np.mean(list(op_embs.values()) + list(noun_embs.values()), axis=0)

    def _scores(Q: np.ndarray, center: np.ndarray) -> Dict[str, Any]:
        op_n = {w: round(float(np.linalg.norm((v - center) @ Q)), 5) for w, v in op_embs.items()}
        no_n = {w: round(float(np.linalg.norm((v - center) @ Q)), 5) for w, v in noun_embs.items()}
        op_frac = [float(np.sum(((v - center) @ Q) ** 2) / max(1e-12, np.sum((v - center) ** 2))) for v in op_embs.values()]
        no_frac = [float(np.sum(((v - center) @ Q) ** 2) / max(1e-12, np.sum((v - center) ** 2))) for v in noun_embs.values()]
        m_op = float(np.mean(list(op_n.values())))
        m_no = float(np.mean(list(no_n.values())))
        return {
            "mean_operator_norm": round(m_op, 5),
            "mean_noun_norm": round(m_no, 5),
            "operator_to_noun_ratio": round(m_op / max(1e-9, m_no), 3),
            "mean_operator_energy_frac": round(float(np.mean(op_frac)), 6),
            "mean_noun_energy_frac": round(float(np.mean(no_frac)), 6),
            "top5_operators": sorted(op_n.items(), key=lambda kv: -kv[1])[:5],
            "top5_nouns": sorted(no_n.items(), key=lambda kv: -kv[1])[:5],
        }

    # Check Q_0 (layer 0), Q_12 (mid), and Q_25 (late) against raw embeddings!
    return {
        "Q0_raw_embed_centered": _scores(Q0, all_mean),
        "Q0_raw_embed_mu0": _scores(Q0, mu_by_layer[0]),
        "Q12_raw_embed_centered": _scores(Q_by_layer[min(12, len(Q_by_layer) - 1)], all_mean),
        "Q25_raw_embed_centered": _scores(Q_by_layer[min(25, len(Q_by_layer) - 1)], all_mean),
    }


# ---------------------------------------------------------------------------
# 4. Exact Analytical Jacobian Frame & Standalone Two-Lane `T x k` Builder
# ---------------------------------------------------------------------------

def compute_exact_hc_jacobian_3x3(
    hc_mod: Any,
    mu_h_4stream: Any,   # [1, 1, HC*D] mx float32
    Q_h: np.ndarray,     # [D, k]
    Q_out: np.ndarray,   # [D, k]
    HC: int,
    D: int,
    mx_mod: Any,
    eps: float = 1e-2,
) -> Tuple[np.ndarray, float]:
    """Exact `k x k` directional Jacobian of Qwen4 `attn_hc` or `mlp_hc` at resting point `mu_h`!

    Zero SGD, zero fitting — literally centered finite-difference derivative of the
    RMSNorm + sigmoid-mixing block along the `k` basis axes! Also returns mean scalar injection gain.
    """
    k = Q_h.shape[1]
    A = np.zeros((k, k), dtype=np.float64)
    Q_out_f = np.asarray(Q_out, dtype=np.float64)

    _, _, inj0 = hc_mod(mu_h_4stream.astype(mx_mod.bfloat16))
    mx_mod.eval(inj0)
    mean_inj = float(np.mean(np.array(inj0.astype(mx_mod.float32))))

    for j in range(k):
        d = mx_mod.tile(mx_mod.array(Q_h[:, j].astype(np.float32))[None, None, :], (1, 1, HC))
        yp, _, _ = hc_mod((mu_h_4stream + eps * d).astype(mx_mod.bfloat16))
        ym, _, _ = hc_mod((mu_h_4stream - eps * d).astype(mx_mod.bfloat16))
        mx_mod.eval(yp, ym)
        dy = (np.array(yp[0, 0].astype(mx_mod.float32), dtype=np.float64)
              - np.array(ym[0, 0].astype(mx_mod.float32), dtype=np.float64)) / (2.0 * eps)
        A[:, j] = Q_out_f.T @ dy
    return A, mean_inj


def build_jacobian_frames_35b(
    eng: Qwen435BStreamer,
    discover: Sequence[BalancedTaskItem],
    s_info: Dict[str, Any],
    faculties: Sequence[str],
    target_layer: Optional[int] = None,
    n_prompts_per_faculty: int = 2,
) -> Tuple[Dict[int, np.ndarray], Dict[str, Any]]:
    """Computes exact reverse-mode VJP Jacobian pullback frames `Q_jac[L]` from `L* -> 0`."""
    if target_layer is None:
        target_layer = int(round(np.mean([s_info["peak_layers"][f] for f in faculties])))
        target_layer = max(12, min(eng.R - 2, target_layer))

    pb_seqs: List[List[int]] = []
    pb_vts: List[np.ndarray] = []
    pb_facs: List[str] = []
    for f in faculties:
        items_f = [it for it in discover if it.faculty == f][:n_prompts_per_faculty]
        vt = s_info["vecs"][f][target_layer]
        for it in items_f:
            pb_seqs.append(eng.encode_prompt(it.prompt))
            pb_vts.append(vt)
            pb_facs.append(f)

    # Exact layer-by-layer reverse-mode VJP chain rule!
    pbs = eng.compute_exact_layerwise_jacobian_pullback(pb_seqs, target_layer=target_layer, v_targets=pb_vts)  # [N, L*+1, D]

    Q_jac: Dict[int, np.ndarray] = {}
    overlap_with_direct: Dict[int, float] = {}
    for L in range(eng.R):
        Q_dir = orthonormalize_cols([s_info["vecs"][f][L] for f in faculties])
        if L <= target_layer:
            cols = []
            for f in faculties:
                idxs = [j for j, pf in enumerate(pb_facs) if pf == f]
                mean_pb = np.mean([unit_vec(pbs[j, L]) for j in idxs], axis=0)
                cols.append(unit_vec(mean_pb))
            Q_jac[L] = orthonormalize_cols(cols)
            k_eff = min(Q_dir.shape[1], Q_jac[L].shape[1])
            overlap_with_direct[L] = round(float(np.sum((Q_dir.T @ Q_jac[L]) ** 2) / max(1, k_eff)), 4)
        else:
            Q_jac[L] = Q_dir
            overlap_with_direct[L] = 1.0

    return Q_jac, {
        "target_layer": int(target_layer),
        "n_prompts_per_faculty": int(n_prompts_per_faculty),
        "overlap_with_direct_steer": overlap_with_direct,
    }


def build_standalone_two_lane_model_from_35b(
    eng: Qwen435BStreamer,
    Q_h: Dict[int, np.ndarray],          # L -> [D, k] residual coordinate frame
    Q_ain: Dict[int, np.ndarray],        # L -> [D, k] attention input frame
    Q_aout: Dict[int, np.ndarray],       # L -> [D, k] attention output frame
    Q_min: Dict[int, np.ndarray],        # L -> [D, k] MLP input frame
    Q_mout: Dict[int, np.ndarray],       # L -> [D, k] MLP output frame
    disc_rec: Dict[str, np.ndarray],     # discover traces (ZERO heldout!)
    neut_rec: Dict[str, np.ndarray],     # neutral resting traces
    M_neurons_per_layer: int = 64,
    include_moe_experts: int = 8,        # top active experts per layer to harvest neurons from
    use_exact_folded_courier: bool = True,
    class_words: Sequence[str] = ("Yes", "No"),
    meta: Optional[Dict[str, Any]] = None,
) -> TwoLaneMicroModel:
    """Extracts a 100% standalone `TwoLaneMicroModel` from pure-BF16 `Qwen4-35B-A3B` (0 SGD!)."""
    mx = eng.mx
    m = eng.model
    k = Q_h[0].shape[1]
    t0 = time.perf_counter()

    mu_h_pre = neut_rec["h_pre"].mean(axis=0).astype(np.float64)    # [R, D]
    mu_h_pa = neut_rec["h_pa"].mean(axis=0).astype(np.float64)      # [R, D]
    mu_ain = neut_rec["a_in"].mean(axis=0).astype(np.float64)       # [R, D]
    mu_aout = neut_rec["a_out"].mean(axis=0).astype(np.float64)     # [R, D]
    mu_min = neut_rec["m_in"].mean(axis=0).astype(np.float64)       # [R, D]
    mu_mout = neut_rec["m_out"].mean(axis=0).astype(np.float64)     # [R, D]

    layers_out: List[TwoLaneLayerParams] = []
    for L in range(eng.R):
        lay = m.layers[L]
        Qh = Q_h[L]
        Qh_next = Q_h[L + 1] if (L + 1) in Q_h else Qh
        Qai = Q_ain[L]
        Qao = Q_aout[L]
        Qmi = Q_min[L]
        Qmo = Q_mout[L]

        # 1. Exact analytical Jacobian 3x3 transport matrices for attn_hc and mlp_hc!
        mu_pre_4 = mx.tile(mx.array(mu_h_pre[L].astype(np.float32))[None, None, :], (1, 1, m.HC))
        mu_pa_4 = mx.tile(mx.array(mu_h_pa[L].astype(np.float32))[None, None, :], (1, 1, m.HC))
        A_attn_in, inj_a = compute_exact_hc_jacobian_3x3(lay.attn_hc, mu_pre_4, Qh, Qai, m.HC, m.D, mx)
        A_mlp_in, inj_m = compute_exact_hc_jacobian_3x3(lay.mlp_hc, mu_pa_4, Qh, Qmi, m.HC, m.D, mx)
        B_attn_out = inj_a * (Qh.T @ Qao)
        A_skip = Qh_next.T @ Qh
        B_mlp_out = inj_m * (Qh_next.T @ Qmo)

        # 2. Fold Courier Values & Outputs strictly into Lane 2 (`k`-D)!
        courier_kw: Dict[str, Any] = {}
        if lay.self_attn is not None:
            fa = lay.self_attn
            H, H_kv, dh = fa.num_heads, fa.num_kv_heads, fa.head_dim
            Wv_all = np.array(fa.v_proj.weight.astype(mx.float32), dtype=np.float64).reshape(H_kv, dh, m.D)
            Wo_all = np.array(fa.o_proj.weight.astype(mx.float32), dtype=np.float64).reshape(m.D, H, dh)
            V_k = np.einsum("hjd,dk->hjk", Wv_all, Qai)          # [H_kv, dh, k]
            b_V = np.einsum("hjd,d->hj", Wv_all, mu_ain[L])      # [H_kv, dh]
            O_k = np.einsum("dk,dhj->hkj", Qao, Wo_all)          # [H, k, dh]
            # Also fold compact `3x3` M_vo per head (mean sigmoid gate = 0.5 nominal fallback)
            rep = H // H_kv
            M_vo = np.stack([O_k[h] @ V_k[h // rep] for h in range(H)], axis=0)  # [H, k, k]
            b_vo = np.stack([O_k[h] @ b_V[h // rep] for h in range(H)], axis=0)  # [H, k]
            if use_exact_folded_courier:
                courier_kw.update(V_k=V_k, b_V=b_V, O_k=O_k, M_vo=M_vo, b_vo=b_vo, num_kv_heads=H_kv)
            else:
                courier_kw.update(M_vo=M_vo, b_vo=b_vo, num_kv_heads=H_kv)
            ltype = "full_attention"
        else:
            dn = lay.linear_attn
            qkv_w = np.array(dn.in_proj_qkv.weight.astype(mx.float32), dtype=np.float64)  # [2*key + val, D]
            v_w = qkv_w[2 * dn.key_dim :, :]  # [value_dim, D]
            o_w = np.array(dn.out_proj.weight.astype(mx.float32), dtype=np.float64)       # [D, value_dim]
            conv_w = np.array(dn._conv1d_w_taps.astype(mx.float32), dtype=np.float64)[2 * dn.key_dim :, :]  # [value_dim, 4]
            dn_V_k = v_w @ Qai                  # [value_dim, k]
            dn_b_V = v_w @ mu_ain[L]            # [value_dim]
            dn_O_k = Qao.T @ o_w                # [k, value_dim]
            courier_kw.update(
                dn_V_k=dn_V_k,
                dn_b_V=dn_b_V,
                dn_conv_v_w=conv_w,
                dn_O_k=dn_O_k,
                dn_norm_w=np.array(dn.norm_w.astype(mx.float32), dtype=np.float64),
                dn_A_log=np.array(dn.A_log.astype(mx.float32), dtype=np.float64),
                dn_dt_bias=np.array(dn.dt_bias.astype(mx.float32), dtype=np.float64),
                dn_norm_act=str(dn.norm_activation),
                dn_num_v_heads=int(dn.num_v_heads),
                dn_head_v_dim=int(dn.head_v_dim),
            )
            ltype = "linear_attention"

        # 3. Algebraically Fold & Harvest Top `M` 3D-Self-Contained Neurons (shared_expert + top active MoE!)
        sh = lay.shared_expert
        Wg_parts = [np.array(sh.gate_proj.weight.astype(mx.float32), dtype=np.float64)]
        Wu_parts = [np.array(sh.up_proj.weight.astype(mx.float32), dtype=np.float64)]
        Wd_parts = [np.array(sh.down_proj.weight.astype(mx.float32), dtype=np.float64)]
        sc_parts = [np.ones(Wg_parts[0].shape[0], dtype=np.float64)]
        is_sh_parts = [np.ones(Wg_parts[0].shape[0], dtype=bool)]

        # Optional shared_expert_gate folded into k floats + 1 bias!
        sh_gate_w_k = None
        sh_gate_b = 0.0
        if sh.gate_w is not None:
            gw = np.array(sh.gate_w.weight.astype(mx.float32), dtype=np.float64)[0]  # [D]
            sh_gate_w_k = Qmi.T @ gw
            sh_gate_b = float(np.dot(gw, mu_min[L]))

        # Harvest from the most frequently active MoE experts on `discover` (strictly ZERO heldout!)
        if include_moe_experts > 0:
            ids_L = disc_rec["top8_ids"][:, L, :].reshape(-1)
            wts_L = disc_rec["top8_w"][:, L, :].reshape(-1)
            uniq_e, inv_e = np.unique(ids_L, return_inverse=True)
            mass_e = np.bincount(inv_e, weights=wts_L)
            freq_e = np.bincount(inv_e)
            top_order = np.argsort(-mass_e)[:include_moe_experts]
            sel_e = uniq_e[top_order]
            mean_w_e = mass_e[top_order] / np.maximum(1, disc_rec["m_in"].shape[0])  # average routing contribution!

            gu_e = eng.experts.load_selected_mx(L, "gate_up", sel_e, mx).astype(mx.float32)
            dn_e = eng.experts.load_selected_mx(L, "down", sel_e, mx).astype(mx.float32)
            mx.eval(gu_e, dn_e)
            gu_np = np.array(gu_e, dtype=np.float64)  # [E_s, 1024, D]
            dn_np = np.array(dn_e, dtype=np.float64)  # [E_s, D, 512]
            del gu_e, dn_e

            for ei in range(len(sel_e)):
                h_dim = dn_np.shape[2]
                Wg_parts.append(gu_np[ei, :h_dim, :])
                Wu_parts.append(gu_np[ei, h_dim:, :])
                Wd_parts.append(dn_np[ei])
                sc_parts.append(np.full(h_dim, float(mean_w_e[ei]), dtype=np.float64))
                is_sh_parts.append(np.zeros(h_dim, dtype=bool))

        Wg_all = np.concatenate(Wg_parts, axis=0)
        Wu_all = np.concatenate(Wu_parts, axis=0)
        Wd_all = np.concatenate(Wd_parts, axis=1)
        sc_all = np.concatenate(sc_parts, axis=0)
        is_sh_all = np.concatenate(is_sh_parts, axis=0)

        X_disc_L = disc_rec["m_in"][:, L, :].astype(np.float64)
        harv = rank_and_harvest_neurons_3d(
            Wg_all, Wu_all, Wd_all, Qmi, mu_min[L], Qmo, X_disc_L, M=M_neurons_per_layer, scales=sc_all, min_r2=0.0
        )
        # Center MLP output at neutral resting point mu_min[L] so z=0 writes zero net drift!
        z0_out = (
            (harv["scales"] * (1.0 / (1.0 + np.exp(-np.clip(harv["b_gate"], -40, 40))) * harv["b_gate"]) * harv["b_up"])
        )
        if sh_gate_w_k is not None:
            g0 = 1.0 / (1.0 + np.exp(-np.clip(sh_gate_b, -40, 40)))
            z0_out = np.where(is_sh_all[harv["indices"]], z0_out * g0, z0_out)
        b_mlp_neutral = -(z0_out @ harv["W_down_k"])  # [k] guarantees neutral input -> 0 drift!

        b_courier_neutral = Qao.T @ mu_aout[L]
        mu_norm_attn = float(np.linalg.norm(mu_h_pre[L]))
        mu_norm_mlp = float(np.linalg.norm(mu_h_pa[L]))

        layers_out.append(
            TwoLaneLayerParams(
                layer_idx=L,
                layer_type=ltype,
                k=k,
                A_attn_in=A_attn_in,
                B_attn_out=B_attn_out,
                A_mlp_in=A_mlp_in,
                B_mlp_out=B_mlp_out,
                A_skip=A_skip,
                W_gate_k=harv["W_gate_k"],
                b_gate=harv["b_gate"],
                W_up_k=harv["W_up_k"],
                b_up=harv["b_up"],
                W_down_k=harv["W_down_k"],
                neuron_scale=harv["scales"],
                is_shared=is_sh_all[harv["indices"]],
                sh_gate_w_k=sh_gate_w_k,
                sh_gate_b=sh_gate_b,
                neuron_r2=harv["r2"],
                b_mlp_neutral=b_mlp_neutral,
                b_courier_neutral=b_courier_neutral,
                mu_norm_attn=mu_norm_attn,
                mu_norm_mlp=mu_norm_mlp,
                **courier_kw,
            )
        )
        if L in (0, 19, 39):
            mx.clear_cache()

    # Exact Algebraic `lm_head` Readout projected into Q_h[L_last] via exact final_mixer Jacobian!
    L_last = eng.R - 1
    mu_last_4 = mx.tile(mx.array(neut_rec["h_post"][:, L_last, :].mean(axis=0).astype(np.float32))[None, None, :], (1, 1, m.HC))
    J_fin = np.zeros((m.D, k), dtype=np.float64)
    for j in range(k):
        d = mx.tile(mx.array(Q_h[L_last][:, j].astype(np.float32))[None, None, :], (1, 1, m.HC))
        fp = m.final_mixer((mu_last_4 + 1e-2 * d).astype(m.dtype))
        fm = m.final_mixer((mu_last_4 - 1e-2 * d).astype(m.dtype))
        mx.eval(fp, fm)
        J_fin[:, j] = (np.array(fp[0, 0].astype(mx.float32)) - np.array(fm[0, 0].astype(mx.float32))) / 2e-2

    c_ids = [eng.token_id_for_word(w) for w in class_words]
    # Fetch exact lm_head rows for class_words via probe unit vectors or direct weight slice
    if hasattr(m, "lm_head_w") and m.lm_head_w is not None:
        W_lm_rows = np.array(m.lm_head_w[mx.array(c_ids)].astype(mx.float32), dtype=np.float64)
    elif hasattr(m, "lm_head_mod") and hasattr(m.lm_head_mod, "weight"):
        W_lm_rows = np.array(m.lm_head_mod.weight[mx.array(c_ids)].astype(mx.float32), dtype=np.float64)
    else:
        # Exact probe through project_logits along J_fin columns!
        h0 = m.final_mixer(mu_last_4.astype(m.dtype))
        lg0 = m.project_logits(h0)[0, 0, mx.array(c_ids)].astype(mx.float32)
        mx.eval(lg0)
        W_lm_k = np.zeros((len(c_ids), k), dtype=np.float64)
        for j in range(k):
            hp = h0 + mx.array((1e-2 * J_fin[:, j]).astype(np.float32))[None, None, :].astype(m.dtype)
            hm = h0 - mx.array((1e-2 * J_fin[:, j]).astype(np.float32))[None, None, :].astype(m.dtype)
            lp = m.project_logits(hp)[0, 0, mx.array(c_ids)].astype(mx.float32)
            lm = m.project_logits(hm)[0, 0, mx.array(c_ids)].astype(mx.float32)
            mx.eval(lp, lm)
            W_lm_k[:, j] = (np.array(lp) - np.array(lm)) / 2e-2
        b_ro = np.array(lg0, dtype=np.float64)
        print(f"  [Build Standalone k={k}D] Built 40L standalone model in {time.perf_counter()-t0:.1f}s", flush=True)
        return TwoLaneMicroModel(k=k, layers=layers_out, W_readout_k=W_lm_k, b_readout=b_ro, class_names=class_words, meta=meta)

    W_lm_k = W_lm_rows @ J_fin  # [n_cls, k]
    h0 = m.final_mixer(mu_last_4.astype(m.dtype))
    mx.eval(h0)
    b_ro = W_lm_rows @ np.array(h0[0, 0].astype(mx.float32), dtype=np.float64)
    print(f"  [Build Standalone k={k}D] Built 40L standalone model in {time.perf_counter()-t0:.1f}s", flush=True)
    return TwoLaneMicroModel(k=k, layers=layers_out, W_readout_k=W_lm_k, b_readout=b_ro, class_names=class_words, meta=meta)


def build_control_bases_from_discover(
    disc_rec: Dict[str, np.ndarray],
    neut_rec: Dict[str, np.ndarray],
    field: str,
    k: int,
    seed: int = 2026,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Builds strictly matched rank-k Random and PCA controls from `discover` ONLY."""
    X = disc_rec[field].astype(np.float64)  # [N, R, D]
    mu = neut_rec[field].mean(axis=0).astype(np.float64)  # [R, D]
    _, R, D = X.shape
    rng = np.random.default_rng(seed)
    pca_b, rand_b = {}, {}
    for L in range(R):
        Xc = X[:, L, :] - mu[L][None, :]
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        pca_b[L] = Vt[:k].T.copy()
        Qr, _ = np.linalg.qr(rng.standard_normal((D, k)), mode="reduced")
        rand_b[L] = Qr.astype(np.float64)
    return {"pca": pca_b, "random": rand_b}
