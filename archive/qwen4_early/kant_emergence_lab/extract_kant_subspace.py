#!/usr/bin/env python3
"""Phase 2: Cross-Domain Non-Code Kantian Subspace Extraction & Causal Activation Swapping.

Strictly ZERO Python code exposure (never imports `python_emergence_suite.py`!).
All directions and bases are extracted exclusively from the 4 training non-code domains
(`switches`, `boxes`, `valves`, `badges`), with the 5th domain (`board_games`) held out for
Leave-One-Domain-Out (LODO) verification AND causal activation-swap testing (True Gate 1!).

Methodology (0 SGD, Pure Geometry):
  1. Single 40-layer stream capture on pure-BF16 `Qwen4-35B-A3B` (`PLE=OFF`, `det_err == 0.0`)
     recording BOTH `last_tok` AND `anchor_tok` (queried entity/computation position).
  2. Sign-aligned, equal-weight domain-balanced consensus PCA across domains:
       u_d = unit(mean_i (h(pos_{d,i}) - h(neg_{d,i})))
       v_cons = eig_1((1/D) sum_d u_d u_d^T)
     plus multi-rank paired-difference SVD (ranks k = 4, 8, 12, 16) for the 4 Kantian axes.
  3. 5-Fold Leave-One-Domain-Out (LODO) replication + polarity-invariance check + Yes/No check.
  4. True Gate 1 — Causal Activation Swapping on the UNSEEN 5th non-code domain (`board_games`):
       Swap ONLY the `k`-D coordinates `Q_kant` between matched counterfactual pairs
       (`prompt_pos <-> prompt_neg`) while leaving the other `2048 - k` dimensions untouched!
       Compare against matched Random `k`-D, PCA `k`-D, and Shuffled-Pair `k`-D swaps.
"""
from __future__ import annotations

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

from noncode_philosophy_corpus import (  # noqa: E402
    DOMAINS,
    HELDOUT_DOMAIN,
    KANT_AXES,
    NEUTRAL_NONCODE_ANCHORS,
    TRAIN_DOMAINS,
    NonCodePair,
    build_noncode_philosophy_corpus,
)
from stream_qwen4_35b import Qwen435BStreamer  # noqa: E402


def unit_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return np.zeros_like(v) if n < eps else (v / n)


def orthonormalize_cols(cols: Sequence[np.ndarray], target_k: Optional[int] = None, seed: int = 999) -> np.ndarray:
    M = np.stack([np.asarray(c, dtype=np.float64) for c in cols], axis=1)
    D = M.shape[0]
    Q, R = np.linalg.qr(M, mode="reduced")
    keep = np.abs(np.diag(R)) > 1e-9
    Q = Q[:, keep].astype(np.float64)
    want = int(target_k) if target_k is not None else len(cols)
    if Q.shape[1] < want:
        rng = np.random.default_rng(seed + want)
        extra = []
        while Q.shape[1] + len(extra) < want:
            v = rng.standard_normal(D)
            if Q.shape[1] > 0:
                v -= Q @ (Q.T @ v)
            for e in extra:
                v -= float(np.dot(e, v)) * e
            n = float(np.linalg.norm(v))
            if n > 1e-9:
                extra.append(v / n)
        if extra:
            Q = np.concatenate([Q, np.stack(extra, axis=1)], axis=1) if Q.shape[1] > 0 else np.stack(extra, axis=1)
    return Q[:, :want].astype(np.float64)


def find_anchor_token_index(tok: Any, seq: Sequence[int], substr: str) -> int:
    """Locates the last token index of the last occurrence of `substr` inside `seq`."""
    sub_ids = tok.encode(" " + substr, add_special_tokens=False)
    if not sub_ids:
        sub_ids = tok.encode(substr, add_special_tokens=False)
    if not sub_ids:
        return len(seq) - 1
    m = len(sub_ids)
    for pos in range(len(seq) - m, -1, -1):
        if list(seq[pos : pos + m]) == list(sub_ids):
            return pos + m - 1
    # Fallback: match last token of substr
    last_id = sub_ids[-1]
    for pos in range(len(seq) - 1, -1, -1):
        if seq[pos] == last_id:
            return pos
    return len(seq) - 1


def capture_noncode_traces(
    eng: Qwen435BStreamer,
    seqs: Sequence[Sequence[int]],
    anchor_idxs: Sequence[int],
    tag: str = "Phase2_NonCode",
) -> Dict[str, np.ndarray]:
    """Single 40-layer pure-BF16 stream recording `last_tok` and `anchor_tok` states."""
    mx = eng.mx
    m = eng.model
    N = len(seqs)
    lens = [len(s) for s in seqs]
    hs = eng._init_states(seqs)

    h_last = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    h_anch = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    a_last = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    sh_last = np.zeros((N, eng.R, eng.D), dtype=np.float32)

    t0 = time.perf_counter()
    for L in range(eng.R):
        lay = m.layers[L]
        m_ins, h_pass_ms, m_injs = [], [], []
        for i in range(N):
            h = hs[i]
            T = lens[i]
            a_in, hpa, ainj = lay.attn_hc(h)
            ao = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq)
            a_last[i, L] = np.array(ao[0, -1].astype(mx.float32))
            h_pa = hpa + (ao[:, :, None, :] * ainj[:, :, :, None]).reshape(1, T, m.HC * m.D)
            mi, hpm, minj = lay.mlp_hc(h_pa)
            m_ins.append(mi.reshape(T, m.D))
            h_pass_ms.append(hpm)
            m_injs.append(minj)

        x_cat = mx.concatenate(m_ins, axis=0)
        sh_cat = lay.shared_expert(x_cat)
        moe_cat = eng._eval_routed_moe_batched(L, x_cat, lay.router_w)
        tot_cat = (sh_cat.astype(mx.float32) + moe_cat.astype(mx.float32)).astype(m.dtype)
        mx.eval(sh_cat, tot_cat)

        new_hs = []
        off = 0
        for i, T in enumerate(lens):
            sh_i = sh_cat[off : off + T]
            tot_i = tot_cat[off : off + T]
            off += T
            sh_last[i, L] = np.array(sh_i[-1].astype(mx.float32))
            h_next = h_pass_ms[i] + (tot_i.reshape(1, T, 1, m.D) * m_injs[i][:, :, :, None]).reshape(1, T, m.HC * m.D)
            h_mean = mx.mean(h_next.reshape(1, T, m.HC, m.D), axis=2)[0].astype(mx.float32)
            mx.eval(h_mean)
            hm_np = np.array(h_mean, dtype=np.float32)
            h_last[i, L] = hm_np[-1]
            h_anch[i, L] = hm_np[min(T - 1, max(0, int(anchor_idxs[i])))]
            new_hs.append(h_next)
        mx.eval(*new_hs)
        hs = new_hs
        del x_cat, sh_cat, moe_cat, tot_cat, m_ins, h_pass_ms, m_injs
        if L in (0, 9, 19, 29, 39):
            mx.clear_cache()
            print(f"  [{tag}] L{L:02d}/39 ({time.perf_counter()-t0:.1f}s, N={N}, RSS={eng.peak_rss_gb()} GB)", flush=True)

    h_fin = m.final_mixer(mx.concatenate([h[:, -1:, :] for h in hs], axis=0))
    logits = m.project_logits(h_fin)[:, 0, :].astype(mx.float32)
    mx.eval(logits)
    return {
        "h_last": h_last,
        "h_anch": h_anch,
        "a_last": a_last,
        "sh_last": sh_last,
        "logits": np.array(logits, dtype=np.float32),
    }


def extract_consensus_subspaces(
    pairs_flat: Sequence[NonCodePair],
    H_pos: np.ndarray,   # [N_pairs, R, D]
    H_neg: np.ndarray,   # [N_pairs, R, D]
    neut_H: np.ndarray,  # [N_neut, R, D]
    seed: int = 2026,
) -> Dict[str, Any]:
    """Sign-aligned, domain-balanced consensus PCA + 5-fold LODO + matched controls (0 SGD)."""
    N_p, R, D = H_pos.shape
    diffs_all = (H_pos.astype(np.float64) - H_neg.astype(np.float64))  # [N_pairs, R, D]

    # Estimate surface Yes-No direction purely from TRAIN_DOMAINS (polarity-flipped pairs!)
    yes_vecs = np.zeros((R, D), dtype=np.float64)
    train_idxs = [i for i, p in enumerate(pairs_flat) if p.domain in TRAIN_DOMAINS]
    for L in range(R):
        # For q_pol=+1: pos->Yes, neg->No (diff is Yes - No). For q_pol=-1: pos->No, neg->Yes (diff is No - Yes).
        yn_diffs = [diffs_all[i, L] * pairs_flat[i].question_polarity for i in train_idxs]
        yes_vecs[L] = unit_vec(np.mean(yn_diffs, axis=0))

    axis_info: Dict[str, Any] = {}
    cons_vecs: Dict[str, np.ndarray] = {}          # ax -> [R, D] rank-1 consensus (TRAIN_DOMAINS only!)
    axis_top4: Dict[str, np.ndarray] = {}          # ax -> [R, D, 4] top-4 domain-balanced SVD (TRAIN_DOMAINS only!)
    shuf_vecs: Dict[str, np.ndarray] = {}          # ax -> [R, D] shuffled-pair control!
    rng = np.random.default_rng(seed)

    for ax in KANT_AXES:
        cons_vecs[ax] = np.zeros((R, D), dtype=np.float64)
        axis_top4[ax] = np.zeros((R, D, 4), dtype=np.float64)
        shuf_vecs[ax] = np.zeros((R, D), dtype=np.float64)

        lodo_all_layers: List[float] = []
        lodo_heldout_dom_layers: List[float] = []
        pol_inv_layers: List[float] = []
        yesno_leak_layers: List[float] = []
        shuf_lodo_layers: List[float] = []

        # Deterministic random sign flips for shuffled-pair control (strictly inside TRAIN_DOMAINS)
        shuf_signs = rng.choice([-1.0, 1.0], size=N_p)

        for L in range(R):
            # Domain unit means u_d (polarity-balanced within each domain!)
            u_by_dom: Dict[str, np.ndarray] = {}
            pol_cos_doms: List[float] = []
            u_shuf_dom: Dict[str, np.ndarray] = {}
            dom_diff_blocks: List[np.ndarray] = []

            for dom in DOMAINS:
                d_idxs = [i for i, p in enumerate(pairs_flat) if p.axis == ax and p.domain == dom]
                qp_idxs = [i for i in d_idxs if pairs_flat[i].question_polarity == 1]
                qn_idxs = [i for i in d_idxs if pairs_flat[i].question_polarity == -1]
                mp = unit_vec(np.mean(diffs_all[qp_idxs, L], axis=0))
                mn = unit_vec(np.mean(diffs_all[qn_idxs, L], axis=0))
                pol_cos_doms.append(float(np.dot(mp, mn)))
                # Equal-polarity unit average cancels Yes/No within each domain!
                u_by_dom[dom] = unit_vec(mp + mn)
                u_shuf_dom[dom] = unit_vec(np.mean(diffs_all[d_idxs, L] * shuf_signs[d_idxs, None], axis=0))
                if dom in TRAIN_DOMAINS:
                    # Normalize each domain's pair block to equal Frobenius weight for multi-rank SVD!
                    blk = diffs_all[d_idxs, L]
                    blk_n = blk / max(1e-9, float(np.linalg.norm(blk)))
                    dom_diff_blocks.append(blk_n)

            # 1. Train-only consensus direction (4 TRAIN_DOMAINS only -> ZERO board_games leak!)
            U_tr = np.stack([u_by_dom[d] for d in TRAIN_DOMAINS], axis=0)
            _, _, Vt_tr = np.linalg.svd(U_tr / np.sqrt(len(TRAIN_DOMAINS)), full_matrices=False)
            v_tr = Vt_tr[0]
            if float(np.mean(U_tr @ v_tr)) < 0.0:
                v_tr = -v_tr
            cons_vecs[ax][L] = v_tr

            # Multi-rank (top-4) domain-balanced paired SVD strictly on TRAIN_DOMAINS!
            B_tr = np.concatenate(dom_diff_blocks, axis=0)  # [32, D]
            _, _, Vt_b = np.linalg.svd(B_tr, full_matrices=False)
            # First col = v_tr, remaining 3 cols orthogonalized from Vt_b
            cols4 = [v_tr] + [Vt_b[j] for j in range(min(6, Vt_b.shape[0]))]
            axis_top4[ax][L] = orthonormalize_cols(cols4, target_k=4, seed=seed + L)

            # Shuffled-pair control (TRAIN_DOMAINS)
            U_sh = np.stack([u_shuf_dom[d] for d in TRAIN_DOMAINS], axis=0)
            _, _, Vt_sh = np.linalg.svd(U_sh / np.sqrt(len(TRAIN_DOMAINS)), full_matrices=False)
            shuf_vecs[ax][L] = Vt_sh[0]

            # 2. Full 5-Fold Leave-One-Domain-Out (LODO) signed agreement!
            fold_cos: List[float] = []
            for d_out in DOMAINS:
                U_in = np.stack([u_by_dom[d] for d in DOMAINS if d != d_out], axis=0)
                _, _, Vt_in = np.linalg.svd(U_in / np.sqrt(len(DOMAINS) - 1), full_matrices=False)
                v_in = Vt_in[0]
                if float(np.mean(U_in @ v_in)) < 0.0:
                    v_in = -v_in
                fold_cos.append(float(np.dot(v_in, u_by_dom[d_out])))

            lodo_all_layers.append(round(float(np.mean(fold_cos)), 4))
            lodo_heldout_dom_layers.append(round(float(np.dot(v_tr, u_by_dom[HELDOUT_DOMAIN])), 4))
            pol_inv_layers.append(round(float(np.mean([pol_cos_doms[di] for di, d in enumerate(DOMAINS) if d in TRAIN_DOMAINS])), 4))
            yesno_leak_layers.append(round(abs(float(np.dot(v_tr, yes_vecs[L]))), 4))
            shuf_lodo_layers.append(round(float(np.dot(shuf_vecs[ax][L], u_by_dom[HELDOUT_DOMAIN])), 4))

        # Select peak layer STRICTLY from TRAIN_DOMAINS stats (train-4 internal agreement + polarity invariance)!
        train_internal_scores: List[float] = []
        for L in range(R):
            # Mean pairwise cosine among TRAIN_DOMAINS only (zero peeking at HELDOUT_DOMAIN!)
            u_tr_list = []
            for dom in TRAIN_DOMAINS:
                d_idxs = [i for i, p in enumerate(pairs_flat) if p.axis == ax and p.domain == dom]
                qp = [i for i in d_idxs if pairs_flat[i].question_polarity == 1]
                qn = [i for i in d_idxs if pairs_flat[i].question_polarity == -1]
                u_tr_list.append(unit_vec(unit_vec(diffs_all[qp, L].mean(0)) + unit_vec(diffs_all[qn, L].mean(0))))
            pw = [float(np.dot(u_tr_list[a], u_tr_list[b])) for a in range(len(u_tr_list)) for b in range(a + 1, len(u_tr_list))]
            train_internal_scores.append(float(np.mean(pw)) + 0.5 * pol_inv_layers[L])
        # Search mid-to-late reasoning band L in [8..35]
        peak_L = int(max(range(8, min(R - 3, 36)), key=lambda L: train_internal_scores[L]))
        axis_info[ax] = {
            "peak_layer_train_selected": peak_L,
            "lodo_5fold_at_peak": lodo_all_layers[peak_L],
            "heldout_domain_cos_at_peak": lodo_heldout_dom_layers[peak_L],
            "pol_inv_cos_at_peak": pol_inv_layers[peak_L],
            "yesno_leak_abs_cos_at_peak": yesno_leak_layers[peak_L],
            "shuffled_ctrl_cos_at_peak": shuf_lodo_layers[peak_L],
            "lodo_5fold_40L": lodo_all_layers,
            "heldout_domain_cos_40L": lodo_heldout_dom_layers,
            "pol_inv_40L": pol_inv_layers,
        }

    # Build multi-rank Kantian bases Q_kant[k][L] strictly from TRAIN_DOMAINS!
    # Also build matched Random[k][L], PCA[k][L], and Shuffled[k][L] controls!
    Q_kant: Dict[int, Dict[int, np.ndarray]] = {4: {}, 8: {}, 16: {}}
    Q_rand: Dict[int, Dict[int, np.ndarray]] = {4: {}, 8: {}, 16: {}}
    Q_pca: Dict[int, Dict[int, np.ndarray]] = {4: {}, 8: {}, 16: {}}
    Q_shuf: Dict[int, Dict[int, np.ndarray]] = {4: {}, 8: {}, 16: {}}

    mu_neut = neut_H.mean(axis=0).astype(np.float64)
    H_train_all = np.concatenate([H_pos[train_idxs], H_neg[train_idxs]], axis=0).astype(np.float64)

    for L in range(R):
        # k=4: 1 consensus vector per Kantian axis
        Q_kant[4][L] = orthonormalize_cols([cons_vecs[ax][L] for ax in KANT_AXES], target_k=4, seed=100 + L)
        # k=8: top 2 domain-balanced paired-SVD directions per Kantian axis
        cols8 = [axis_top4[ax][L][:, c] for c in range(2) for ax in KANT_AXES]
        Q_kant[8][L] = orthonormalize_cols(cols8, target_k=8, seed=200 + L)
        # k=16: top 4 domain-balanced paired-SVD directions per Kantian axis
        cols16 = [axis_top4[ax][L][:, c] for c in range(4) for ax in KANT_AXES]
        Q_kant[16][L] = orthonormalize_cols(cols16, target_k=16, seed=300 + L)

        # Unsupervised PCA control from TRAIN_DOMAINS centered at neutral
        Xc = H_train_all[:, L, :] - mu_neut[L][None, :]
        _, _, Vt_p = np.linalg.svd(Xc, full_matrices=False)

        # Shuffled-pair control
        sh4 = orthonormalize_cols([shuf_vecs[ax][L] for ax in KANT_AXES], target_k=4, seed=400 + L)
        for k in (4, 8, 16):
            Q_pca[k][L] = Vt_p[:k].T.copy()
            Qr, _ = np.linalg.qr(rng.standard_normal((D, k)), mode="reduced")
            Q_rand[k][L] = Qr.astype(np.float64)
            Q_shuf[k][L] = sh4 if k == 4 else orthonormalize_cols(
                [sh4[:, c] for c in range(4)] + [rng.standard_normal(D) for _ in range(k - 4)],
                target_k=k,
                seed=500 + k + L,
            )

    return {
        "axis_info": axis_info,
        "cons_vecs": cons_vecs,
        "Q_kant": Q_kant,
        "Q_rand": Q_rand,
        "Q_pca": Q_pca,
        "Q_shuf": Q_shuf,
        "mu_neut": mu_neut,
    }


def run_causal_activation_swap(
    eng: Qwen435BStreamer,
    held_pairs: Sequence[NonCodePair],
    held_pos_H: np.ndarray,   # [N_hp, R, D] native 35B h_post at last token
    held_neg_H: np.ndarray,   # [N_hp, R, D]
    basis_arms: Dict[str, Dict[int, np.ndarray]],  # arm_name -> {L: Q [D, k]}
    swap_layers: Sequence[int],
) -> Dict[str, Any]:
    """TRUE Gate 1: Causal Activation Swapping on UNSEEN 5th non-code domain (`board_games`).

    For each held-out pair `(pos, neg)` and each arm `Q`:
      At `L in swap_layers`, replaces ONLY the `k`-D projection `Q Q^T h` at the final token
      of `pos` with `neg`'s `k`-D coordinate (and vice versa for `neg <- pos`), leaving the
      other `2048 - k` dimensions 100% untouched! Recomputes all remaining layers honestly.

    Measures:
      - Exact causal flip rate (fraction of originally-correct items whose answer cleanly flips
        to the donor's opposite answer!)
      - Mean signed logit shift toward the donor's gold answer (across BOTH q_pol=+1 and q_pol=-1!)
    """
    mx = eng.mx
    m = eng.model
    yes_id = eng.token_id_for_word("Yes")
    no_id = eng.token_id_for_word("No")
    id_map = {"Yes": yes_id, "No": no_id}

    # Build flat batch of (arm_name, pair_idx, dir_tag "pos_to_neg" | "neg_to_pos", seq, delta_by_layer)
    pos_seqs = [eng.encode_prompt(p.prompt_pos) for p in held_pairs]
    neg_seqs = [eng.encode_prompt(p.prompt_neg) for p in held_pairs]
    swap_set = set(int(L) for L in swap_layers)

    jobs: List[Tuple[str, int, str, List[int], Dict[int, np.ndarray]]] = []
    # Baseline (no swap)
    for pi in range(len(held_pairs)):
        jobs.append(("baseline", pi, "pos", pos_seqs[pi], {}))
        jobs.append(("baseline", pi, "neg", neg_seqs[pi], {}))

    for arm_name, Q_map in basis_arms.items():
        for pi in range(len(held_pairs)):
            # Swap donor->target along Q[L] ONLY: delta = Q @ Q^T @ (h_donor - h_target)
            d_p2n: Dict[int, np.ndarray] = {}
            d_n2p: Dict[int, np.ndarray] = {}
            for L in swap_layers:
                Q = Q_map[L]
                diff = (held_neg_H[pi, L].astype(np.float64) - held_pos_H[pi, L].astype(np.float64))
                proj_diff = (Q @ (Q.T @ diff)).astype(np.float32)
                d_p2n[L] = proj_diff     # target=pos, donor=neg -> adds proj(neg - pos)
                d_n2p[L] = -proj_diff    # target=neg, donor=pos -> adds proj(pos - neg)
            jobs.append((arm_name, pi, "pos", pos_seqs[pi], d_p2n))
            jobs.append((arm_name, pi, "neg", neg_seqs[pi], d_n2p))

    # Stream in chunks of 160 to stay fast and memory-light
    logits_out: Dict[Tuple[str, int, str], np.ndarray] = {}
    t0 = time.perf_counter()
    chunk_sz = 160
    for c0 in range(0, len(jobs), chunk_sz):
        chunk = jobs[c0 : c0 + chunk_sz]
        M_c = len(chunk)
        lens = [len(j[3]) for j in chunk]
        hs = eng._init_states([j[3] for j in chunk])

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
                d_map = chunk[idx][4]
                if L in swap_set and L in d_map:
                    delta = mx.array(d_map[L])
                    d_hc = mx.tile(delta[None, None, :], (1, 1, m.HC))
                    pad = mx.zeros((1, T - 1, m.HC * m.D), dtype=mx.float32)
                    h_next = (h_next.astype(mx.float32) + mx.concatenate([pad, d_hc], axis=1)).astype(m.dtype)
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
        for idx, (aname, pi, dtag, _, _) in enumerate(chunk):
            logits_out[(aname, pi, dtag)] = lg_np[idx]
        print(
            f"  [Gate 1 Causal Swap] chunk {c0//chunk_sz + 1}/{(len(jobs)+chunk_sz-1)//chunk_sz} ({M_c} runs, {time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # Summarize causal flip rate & donor-margin shift per arm & per axis!
    summary: Dict[str, Any] = {}
    for arm_name in basis_arms.keys():
        flips_all, shifts_all, flips_qp, flips_qn = [], [], [], []
        by_ax: Dict[str, Any] = {}
        for ax in KANT_AXES:
            ax_flips, ax_shifts = [], []
            for pi, p in enumerate(held_pairs):
                if p.axis != ax:
                    continue
                for dtag, orig_g, donor_g in (("pos", p.gold_pos, p.gold_neg), ("neg", p.gold_neg, p.gold_pos)):
                    lg_base = logits_out[("baseline", pi, dtag)]
                    lg_swap = logits_out[(arm_name, pi, dtag)]
                    gid_o, gid_d = id_map[orig_g], id_map[donor_g]
                    m_base = float(lg_base[gid_o]) - float(lg_base[gid_d])
                    m_swap = float(lg_swap[gid_o]) - float(lg_swap[gid_d])
                    # Positive shift = moved toward donor answer!
                    shift = m_base - m_swap
                    flipped = (m_base > 0.0) and (m_swap < 0.0)
                    ax_shifts.append(shift)
                    shifts_all.append(shift)
                    if m_base > 0.0:
                        ax_flips.append(float(flipped))
                        flips_all.append(float(flipped))
                        (flips_qp if p.question_polarity == 1 else flips_qn).append(float(flipped))
            by_ax[ax] = {
                "flip_rate": round(float(np.mean(ax_flips)), 4) if ax_flips else 0.0,
                "mean_donor_shift": round(float(np.mean(ax_shifts)), 3) if ax_shifts else 0.0,
            }
        summary[arm_name] = {
            "overall_flip_rate": round(float(np.mean(flips_all)), 4) if flips_all else 0.0,
            "flip_rate_qpos": round(float(np.mean(flips_qp)), 4) if flips_qp else 0.0,
            "flip_rate_qneg": round(float(np.mean(flips_qn)), 4) if flips_qn else 0.0,
            "mean_donor_shift": round(float(np.mean(shifts_all)), 3) if shifts_all else 0.0,
            "by_axis": by_ax,
        }
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    eng = Qwen435BStreamer()

    corpus = build_noncode_philosophy_corpus(n_pairs_per_domain=8)
    pairs_flat: List[NonCodePair] = []
    for ax in KANT_AXES:
        pairs_flat.extend(corpus[ax])
    N_p = len(pairs_flat)  # 4 axes * 5 domains * 8 pairs = 160 pairs = 320 prompts!

    pos_seqs = [eng.encode_prompt(p.prompt_pos) for p in pairs_flat]
    neg_seqs = [eng.encode_prompt(p.prompt_neg) for p in pairs_flat]
    neut_seqs = [eng.encode_prompt(s) for s in NEUTRAL_NONCODE_ANCHORS]

    pos_anch = [find_anchor_token_index(eng.tok, pos_seqs[i], pairs_flat[i].anchor_pos_substr) for i in range(N_p)]
    neg_anch = [find_anchor_token_index(eng.tok, neg_seqs[i], pairs_flat[i].anchor_neg_substr) for i in range(N_p)]
    neut_anch = [len(s) - 1 for s in neut_seqs]

    all_seqs = pos_seqs + neg_seqs + neut_seqs
    all_anch = pos_anch + neg_anch + neut_anch
    print(f"[Phase 2] Capturing {len(all_seqs)} strictly non-code prompts (160 matched pairs x 5 domains + 8 neutral)...", flush=True)

    cap = capture_noncode_traces(eng, all_seqs, all_anch, tag="Phase2_NonCode5Dom")
    H_pos_last = cap["h_last"][:N_p]
    H_neg_last = cap["h_last"][N_p : 2 * N_p]
    neut_last = cap["h_last"][2 * N_p :]

    H_pos_anch = cap["h_anch"][:N_p]
    H_neg_anch = cap["h_anch"][N_p : 2 * N_p]
    neut_anch_H = cap["h_anch"][2 * N_p :]

    # Verify baseline accuracy on all 5 domains
    yes_id, no_id = eng.token_id_for_word("Yes"), eng.token_id_for_word("No")
    id_map = {"Yes": yes_id, "No": no_id}
    base_acc_by_dom = {}
    for dom in DOMAINS:
        ok = []
        for i, p in enumerate(pairs_flat):
            if p.domain == dom:
                lg_p = cap["logits"][i]
                lg_n = cap["logits"][N_p + i]
                ok.append(float(lg_p[id_map[p.gold_pos]]) > float(lg_p[id_map[p.gold_neg]]))
                ok.append(float(lg_n[id_map[p.gold_neg]]) > float(lg_n[id_map[p.gold_pos]]))
        base_acc_by_dom[dom] = round(float(np.mean(ok)), 4)
    print(f"  [Non-Code 35B Baseline Acc by Domain] {base_acc_by_dom}", flush=True)

    # Extract consensus subspaces at BOTH last_tok AND anchor_tok!
    ext_last = extract_consensus_subspaces(pairs_flat, H_pos_last, H_neg_last, neut_last, seed=2026)
    ext_anch = extract_consensus_subspaces(pairs_flat, H_pos_anch, H_neg_anch, neut_anch_H, seed=2027)

    print("\n=== CROSS-DOMAIN CONSENSUS & 5-FOLD LODO VERIFICATION (LAST TOKEN) ===", flush=True)
    for ax in KANT_AXES:
        st = ext_last["axis_info"][ax]
        print(
            f"  {ax:22s} | peak_L={st['peak_layer_train_selected']:02d} | "
            f"LODO_5fold={st['lodo_5fold_at_peak']:+.3f} | "
            f"UnseenDom({HELDOUT_DOMAIN})={st['heldout_domain_cos_at_peak']:+.3f} | "
            f"PolInv={st['pol_inv_cos_at_peak']:+.3f} | YesNoLeak={st['yesno_leak_abs_cos_at_peak']:.3f} | "
            f"ShufCtrl={st['shuffled_ctrl_cos_at_peak']:+.3f}",
            flush=True,
        )
    print("=== CROSS-DOMAIN CONSENSUS (ANCHOR / ENTITY TOKEN) ===", flush=True)
    for ax in KANT_AXES:
        st = ext_anch["axis_info"][ax]
        print(
            f"  {ax:22s} | peak_L={st['peak_layer_train_selected']:02d} | "
            f"LODO_5fold={st['lodo_5fold_at_peak']:+.3f} | "
            f"UnseenDom({HELDOUT_DOMAIN})={st['heldout_domain_cos_at_peak']:+.3f} | "
            f"PolInv={st['pol_inv_cos_at_peak']:+.3f}",
            flush=True,
        )

    # Pick causal swap band strictly from TRAIN_DOMAINS peak layers (zero peeking at heldout domain!)
    pks = [ext_last["axis_info"][ax]["peak_layer_train_selected"] for ax in KANT_AXES]
    center_L = int(round(float(np.median(pks))))
    swap_layers = sorted(set(max(4, min(eng.R - 2, L)) for L in range(center_L - 2, center_L + 3)))
    print(f"\n=== TRUE GATE 1: CAUSAL ACTIVATION SWAPPING ON UNSEEN DOMAIN '{HELDOUT_DOMAIN}' (layers={swap_layers}) ===", flush=True)

    held_idxs = [i for i, p in enumerate(pairs_flat) if p.domain == HELDOUT_DOMAIN]
    held_pairs = [pairs_flat[i] for i in held_idxs]
    held_pos_H = H_pos_last[held_idxs]
    held_neg_H = H_neg_last[held_idxs]

    basis_arms = {
        "Kant_4D": ext_last["Q_kant"][4],
        "Kant_8D": ext_last["Q_kant"][8],
        "Kant_16D": ext_last["Q_kant"][16],
        "Ctrl_Random_4D": ext_last["Q_rand"][4],
        "Ctrl_Random_8D": ext_last["Q_rand"][8],
        "Ctrl_Random_16D": ext_last["Q_rand"][16],
        "Ctrl_PCA_4D": ext_last["Q_pca"][4],
        "Ctrl_PCA_16D": ext_last["Q_pca"][16],
        "Ctrl_Shuffled_4D": ext_last["Q_shuf"][4],
    }
    swap_res = run_causal_activation_swap(eng, held_pairs, held_pos_H, held_neg_H, basis_arms, swap_layers)
    for aname, st in swap_res.items():
        print(
            f"  {aname:18s} | FlipRate={st['overall_flip_rate']:.3f} "
            f"(qpos={st['flip_rate_qpos']:.2f}, qneg={st['flip_rate_qneg']:.2f}) | "
            f"DonorShift={st['mean_donor_shift']:+.2f} | "
            f"Aff={st['by_axis']['affirm_negate']['flip_rate']:.2f} "
            f"Bind={st['by_axis']['persist_bind']['flip_rate']:.2f} "
            f"Cond={st['by_axis']['causal_cond']['flip_rate']:.2f} "
            f"Con={st['by_axis']['consistent_contradict']['flip_rate']:.2f}",
            flush=True,
        )

    # Save frozen Kantian subspaces (TRAIN_DOMAINS ONLY!) for Phase 3 zero-shot Python emergence!
    save_dict: Dict[str, Any] = {
        "mu_neut": ext_last["mu_neut"].astype(np.float32),
        "swap_layers": np.array(swap_layers, dtype=np.int32),
        "H_train_in_domain": np.concatenate([H_pos_last[[i for i, p in enumerate(pairs_flat) if p.domain in TRAIN_DOMAINS]],
                                             H_neg_last[[i for i, p in enumerate(pairs_flat) if p.domain in TRAIN_DOMAINS]]], axis=0).astype(np.float32),
        "H_heldout_noncode": np.concatenate([held_pos_H, held_neg_H], axis=0).astype(np.float32),
    }
    for k in (4, 8, 16):
        save_dict[f"Q_kant_{k}"] = np.stack([ext_last["Q_kant"][k][L] for L in range(eng.R)], axis=0).astype(np.float32)
        save_dict[f"Q_rand_{k}"] = np.stack([ext_last["Q_rand"][k][L] for L in range(eng.R)], axis=0).astype(np.float32)
        save_dict[f"Q_pca_{k}"] = np.stack([ext_last["Q_pca"][k][L] for L in range(eng.R)], axis=0).astype(np.float32)
        save_dict[f"Q_shuf_{k}"] = np.stack([ext_last["Q_shuf"][k][L] for L in range(eng.R)], axis=0).astype(np.float32)
    for ax in KANT_AXES:
        save_dict[f"cons_{ax}"] = ext_last["cons_vecs"][ax].astype(np.float32)

    basis_p = OUT_DIR / "frozen_kant_subspaces_noncode.npz"
    np.savez_compressed(basis_p, **save_dict)

    report = {
        "phase": "Phase 2: Cross-Domain Non-Code Kantian Subspace Extraction & Causal Activation Swap",
        "train_domains": list(TRAIN_DOMAINS),
        "heldout_domain": HELDOUT_DOMAIN,
        "base_acc_by_domain": base_acc_by_dom,
        "last_tok_consensus": ext_last["axis_info"],
        "anchor_tok_consensus": ext_anch["axis_info"],
        "causal_swap_layers": swap_layers,
        "causal_swap_heldout_domain": swap_res,
        "frozen_basis_file": str(basis_p.name),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    rep_p = OUT_DIR / "report_phase2_kant_subspace.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved frozen bases -> {basis_p.name} and report -> {rep_p.name} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
