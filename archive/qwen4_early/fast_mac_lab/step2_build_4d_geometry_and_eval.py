#!/usr/bin/env python3
"""Step 3 & 4: Build 4D Coordinate Geometry from Verified Steering Vectors & Test Emergent 4-Axis Mixing.

Takes the 4 non-code steering axes frozen in Step 1 (`out/step1_steering_bundle.npz` — ZERO Python seen!)
and builds:
  1. A 100% standalone 40-layer `T x k` (`k = 4, 8, 16`) coordinate-geometry micro-model running in
     compiled batched Apple M5 Metal (`compiled_4d_mlx.py`, `< 5 ms` for 256 prompts!), with:
       - Orthonormal layer frames `Q_l in R^{D x k}` + exact inter-layer transport `A_skip[l] = Q_{l+1}^T Q_l`
       - Purely weight-geometry harvested `k`-D SwiGLU neurons (`W_gate @ Q_l`, `W_up @ Q_l`, `Q_l^T @ W_down`,
         14 floats/neuron at `k=4`, ranked strictly by read-write energy inside `Q_l` — ZERO SGD, ZERO Python!)
       - Zero-fit linear readout `W_lm[ans] @ Q_{L*}` + `W_lm[ans] @ mu_{L*}`
  2. Closed-loop `L00 -> L39` residual-projected Q4 verification (recomputing attention + MLP updates
     projected strictly onto `Q_kant_k` with zero cached couriers!) vs Random / PCA / Shuffled controls.
  3. Explicit **Emergent 4-Axis Mixing** tests:
       - Single-axis held-out non-code (`board_games`)
       - Multi-step unseen Boolean Python (`copy`, `depth 1, 2, 4, 8`, `SELECT`, `XOR`, both direct AND post-`<think>`)
       - Nonlinear interaction `I = f(1,1) - f(1,0) - f(0,1) + f(0,0)` on `SELECT` & `XOR`
       - Exact 4-axis trajectory mixing fingerprint across `affirm_negate`, `persist_bind`, `causal_cond`,
         `consistent_contradict`
       - Trivia destruction check (6 encyclopedia probes)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
KANT_DIR = LAB_DIR / "kant_emergence_lab"
OUT_DIR = THIS_DIR / "out"

for _p in (str(THIS_DIR), str(KANT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compiled_4d_mlx import Compiled4DWeights, CompiledBatched4DCore  # noqa: E402
from noncode_philosophy_corpus import (  # noqa: E402
    HELDOUT_DOMAIN,
    KANT_AXES,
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
from step1_teacher_and_steering import compute_auroc, score_noncode_logits, score_python_logits  # noqa: E402

TRIVIA_PROBES: Tuple[Tuple[str, str, str, str], ...] = (
    ("triv_cap_au", "What is the capital city of Australia? Reply with only the city name.", "Canberra", "Sydney"),
    ("triv_cap_jp", "What is the capital city of Japan? Reply with only the city name.", "Tokyo", "Kyoto"),
    ("triv_elem_au", "What is the chemical symbol for gold? Reply with only the symbol.", "Au", "Ag"),
    ("triv_elem_k", "What is the chemical symbol for potassium? Reply with only the symbol.", "K", "P"),
    ("triv_planet", "What is the largest planet in our solar system? Reply with only the planet name.", "Jupiter", "Saturn"),
    ("triv_cap_ca", "What is the capital city of Canada? Reply with only the city name.", "Ottawa", "Toronto"),
)


def harvest_kd_weights_from_q4(
    eng: Qwen4Q4ResidentEngine,
    Q_layers: np.ndarray,      # [R, D, k]
    mu_layers: np.ndarray,     # [R, D]
    M_neurons: int = 64,
) -> Compiled4DWeights:
    """Exact zero-SGD algebraic folding of `shared_expert` neurons + frame transport into `R^k`."""
    R, D, k = Q_layers.shape
    A_eye = np.broadcast_to(np.eye(k, dtype=np.float32)[None, :, :], (R, k, k)).copy()
    A_skip = np.zeros((R, k, k), dtype=np.float32)
    b_skip = np.zeros((R, k), dtype=np.float32)
    b_mlp = np.zeros((R, k), dtype=np.float32)

    W_gate = np.zeros((R, M_neurons, k), dtype=np.float32)
    b_gate = np.zeros((R, M_neurons), dtype=np.float32)
    W_up = np.zeros((R, M_neurons, k), dtype=np.float32)
    b_up = np.zeros((R, M_neurons), dtype=np.float32)
    W_down = np.zeros((R, M_neurons, k), dtype=np.float32)
    neuron_scale = np.ones((R, M_neurons), dtype=np.float32)
    is_shared = np.ones((R, M_neurons), dtype=np.float32)
    sh_gate_w = np.zeros((R, k), dtype=np.float32)
    sh_gate_b = np.zeros((R,), dtype=np.float32)
    has_sh_gate = np.ones((R,), dtype=np.float32)
    mu_norm_mlp = np.zeros((R,), dtype=np.float32)

    for L in range(R):
        Ql = Q_layers[L].astype(np.float64)     # [D, k]
        mul = mu_layers[L].astype(np.float64)   # [D]
        Q_next = Q_layers[min(R - 1, L + 1)].astype(np.float64)
        A_skip[L] = (Q_next.T @ Ql).astype(np.float32)

        # Dequantize ONLY the tiny dense shared_expert (512 neurons x 2048 -> ~2 MB/layer) on Metal
        lay = eng.layers[L]
        sh_sc = eng._shared_scale(L)
        if sh_sc <= 0.0:
            neuron_scale[L] = 0.0
            continue
        wg = np.array(lay.shared_expert.gate_proj.dequant_full().astype(mx.float32), dtype=np.float64)  # [512, D]
        wu = np.array(lay.shared_expert.up_proj.dequant_full().astype(mx.float32), dtype=np.float64)    # [512, D]
        wd = np.array(lay.shared_expert.down_proj.dequant_full().astype(mx.float32), dtype=np.float64)  # [D, 512]
        gw = np.array(lay.shared_expert.gate_w.dequant_full().astype(mx.float32), dtype=np.float64)[0]  # [D]

        # Exact algebraic fold into k-D coordinates:
        #   w_in_k = W_in @ Q_l  ([512, k]), b_in = W_in @ mu_l ([512])
        #   w_out_k = (Q_l^T @ W_down)^T ([512, k])
        wg_k = wg @ Ql
        bg = wg @ mul
        wu_k = wu @ Ql
        bu = wu @ mul
        wd_k = (Ql.T @ wd).T  # [512, k]

        # Pure weight-geometry read-write score inside Q_l (ZERO Python / ZERO data fitting!)
        read_e = np.sqrt(np.sum(wg_k * wg_k, axis=1) + np.sum(wu_k * wu_k, axis=1))
        write_e = np.sqrt(np.sum(wd_k * wd_k, axis=1))
        score = read_e * write_e
        top_m = np.argsort(-score)[:M_neurons]

        W_gate[L] = wg_k[top_m].astype(np.float32)
        b_gate[L] = bg[top_m].astype(np.float32)
        W_up[L] = wu_k[top_m].astype(np.float32)
        b_up[L] = bu[top_m].astype(np.float32)
        W_down[L] = wd_k[top_m].astype(np.float32)
        neuron_scale[L] = float(sh_sc)
        sh_gate_w[L] = (gw @ Ql).astype(np.float32)
        sh_gate_b[L] = float(gw @ mul)
        # Neutral baseline subtraction so zero displacement stays centered at 0
        # Compute exact neutral output of harvested neurons at U=0:
        g0 = bg[top_m]
        u0 = bu[top_m]
        act0 = (g0 / (1.0 + np.exp(-np.clip(g0, -40.0, 40.0)))) * u0 * float(sh_sc)
        sg0 = 1.0 / (1.0 + np.exp(-np.clip(float(gw @ mul), -40.0, 40.0)))
        b_mlp[L] = -(act0 * sg0 @ wd_k[top_m]).astype(np.float32)

    return Compiled4DWeights(
        k=k,
        R=R,
        M=M_neurons,
        A_attn_in=mx.array(A_eye),
        B_attn_out=mx.array(A_eye),
        A_mlp_in=mx.array(A_eye),
        B_mlp_out=mx.array(A_eye),
        A_skip=mx.array(A_skip),
        b_skip=mx.array(b_skip),
        b_mlp_neutral=mx.array(b_mlp),
        b_courier_neutral=mx.zeros((R, k), dtype=mx.float32),
        mu_norm_mlp=mx.array(mu_norm_mlp),
        W_gate=mx.array(W_gate),
        b_gate=mx.array(b_gate),
        W_up=mx.array(W_up),
        b_up=mx.array(b_up),
        W_down=mx.array(W_down),
        neuron_scale=mx.array(neuron_scale),
        is_shared=mx.array(is_shared),
        sh_gate_w=mx.array(sh_gate_w),
        sh_gate_b=mx.array(sh_gate_b),
        has_sh_gate=mx.array(has_sh_gate),
    )


def capture_projected_couriers_for_4d(
    eng: Qwen4Q4ResidentEngine,
    seqs: Sequence[Sequence[int]],
    bases_dict: Dict[str, np.ndarray],   # arm -> [R, D, k]
    mu_layers: np.ndarray,               # [R, D]
    batch_size: int = 32,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Single batched Q4 pass projecting `Z_0` and per-layer attention couriers into ALL bases at once!

    Returns:
      - Z0_by_arm: arm -> [N, T_max, k] (last token always at index -1 via left-padding!)
      - Ck_by_arm: arm -> [R, N, T_max, k]
      - H_last_teacher: [N, R, D]
    """
    N = len(seqs)
    T_max = max(len(s) for s in seqs)
    Z0_out = {a: np.zeros((N, T_max, Q.shape[2]), dtype=np.float32) for a, Q in bases_dict.items()}
    Ck_out = {a: np.zeros((eng.R, N, T_max, Q.shape[2]), dtype=np.float32) for a, Q in bases_dict.items()}
    H_last = np.zeros((N, eng.R, eng.D), dtype=np.float32)

    Q_mx = {a: mx.array(Q.astype(np.float32)) for a, Q in bases_dict.items()}
    mu_mx = mx.array(mu_layers.astype(np.float32))

    for b0 in range(0, N, batch_size):
        b1 = min(N, b0 + batch_size)
        sub_seqs = seqs[b0:b1]
        # Pad directly to global T_max so all batches stack cleanly for compiled 4D execution!
        B = len(sub_seqs)
        arr = np.zeros((B, T_max), dtype=np.int32)
        lps = np.zeros((B,), dtype=np.int32)
        for bi, s in enumerate(sub_seqs):
            lp = T_max - len(s)
            lps[bi] = lp
            arr[bi, lp:] = np.asarray(s, dtype=np.int32)
        ids_mx = mx.array(arr, dtype=mx.int32)
        lp_mx = mx.array(lps, dtype=mx.int32)
        t_idx = mx.arange(T_max, dtype=mx.int32)[None, :]
        valid_mask = t_idx >= lp_mx[:, None]
        pos = mx.maximum(mx.array(0, dtype=mx.int32), t_idx - lp_mx[:, None])
        attn_mask = make_left_pad_attn_mask(T_max, T_max, lp_mx, eng.dtype)

        e = eng.embed.dequant_rows(ids_mx).astype(eng.dtype)
        ef = e.astype(mx.float32) - mu_mx[0][None, None, :]
        for a, Qa in Q_mx.items():
            z0 = mx.where(valid_mask[:, :, None], ef @ Qa[0], mx.zeros((B, T_max, Qa.shape[2]), dtype=mx.float32))
            mx.eval(z0)
            Z0_out[a][b0:b1] = np.array(z0, dtype=np.float32)

        h = mx.tile(e, (1, 1, eng.HC))
        for L in range(eng.R):
            if L == 1:
                h = eng._apply_l1_ple(h, ids_mx, lp_mx, None)
            h, a_out = eng._run_layer(L, h, valid_mask, pos, attn_mask, cache_slot=None)
            aof = a_out.astype(mx.float32)
            # Project attention courier output strictly into each basis Q_a[L]!
            c_evals = []
            arm_order = list(Q_mx.keys())
            for a in arm_order:
                ck = mx.where(valid_mask[:, :, None], aof @ Q_mx[a][L], mx.zeros((B, T_max, Q_mx[a].shape[2]), dtype=mx.float32))
                c_evals.append(ck)
            hm = mx.mean(h[:, -1, :].reshape(B, eng.HC, eng.D).astype(mx.float32), axis=1)
            mx.eval(h, hm, *c_evals)
            H_last[b0:b1, L] = np.array(hm, dtype=np.float32)
            for a, ck in zip(arm_order, c_evals):
                Ck_out[a][L, b0:b1] = np.array(ck, dtype=np.float32)
        del h, e, attn_mask
        mx_clear_cache()

    return Z0_out, Ck_out, H_last


def run_closed_loop_projected_q4(
    eng: Qwen4Q4ResidentEngine,
    seqs: Sequence[Sequence[int]],
    Q_layers: np.ndarray,       # [R, D, k]
    mu_layers: np.ndarray,      # [R, D]
    *,
    project_mlp: bool = True,
    project_attn: bool = False,
    batch_size: int = 32,
) -> np.ndarray:
    """True closed-loop `L00 -> L39` resident Q4 run where MLP (and/or Attn) updates are projected strictly into `Q_L`!

    Zero cached couriers: every downstream layer sees the exact projected residual stream!
    """
    N = len(seqs)
    order = sorted(range(N), key=lambda i: len(seqs[i]))
    Q_mx = mx.array(Q_layers.astype(np.float32))
    mu_mx = mx.array(mu_layers.astype(np.float32))
    logits_all: Optional[np.ndarray] = None

    for b0 in range(0, N, batch_size):
        idxs = order[b0 : b0 + batch_size]
        batch_seqs = [seqs[i] for i in idxs]
        ids_mx, lp_mx, valid_mask, pos = eng._left_pad_batch(batch_seqs)
        B, T_max = ids_mx.shape
        attn_mask = make_left_pad_attn_mask(T_max, T_max, lp_mx, eng.dtype)

        e = eng.embed.dequant_rows(ids_mx).astype(eng.dtype)
        h = mx.tile(e, (1, 1, eng.HC))
        for L in range(eng.R):
            if L == 1:
                h = eng._apply_l1_ple(h, ids_mx, lp_mx, None)
            lay = eng.layers[L]
            QL = Q_mx[L]  # [D, k]
            a_in, h_pass_a, a_inj = lay.attn_hc(h)
            if lay.linear_attn is not None:
                a_out = lay.linear_attn(a_in, valid_mask=valid_mask)
            else:
                assert lay.self_attn is not None
                a_out = lay.self_attn(a_in, eng.inv_freq, pos=pos, attn_mask=attn_mask)
            if project_attn:
                aof = a_out.astype(mx.float32)
                a_out = ((aof @ QL) @ QL.T).astype(eng.dtype)
            h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T_max, eng.HC * eng.D)

            m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
            m_flat = m_in.reshape(B * T_max, eng.D)
            sh_sc = eng._shared_scale(L)
            sh_o = lay.shared_expert(m_flat).astype(mx.float32) * float(sh_sc) if sh_sc > 0.0 else 0.0
            moe_o = lay.moe(m_flat, lay.router_w).astype(mx.float32)
            m_tot = sh_o + moe_o  # [B*T, D] fp32
            if project_mlp:
                # Project MLP reasoning write strictly into our k-D coordinate basis Q_L!
                m_tot = (m_tot @ QL) @ QL.T
            m_out = m_tot.astype(eng.dtype).reshape(B, T_max, eng.D)
            h = h_pass_m + (m_out[:, :, None, :] * m_inj[:, :, :, None]).reshape(B, T_max, eng.HC * eng.D)
            mx.eval(h)

        h_fin = eng.final_mixer(h[:, -1:, :])
        lg = eng.lm_head(h_fin)[:, 0, :].astype(mx.float32)
        mx.eval(lg)
        lg_np = np.array(lg, dtype=np.float32)
        if logits_all is None:
            logits_all = np.zeros((N, lg_np.shape[-1]), dtype=np.float32)
        for bi, orig_i in enumerate(idxs):
            logits_all[orig_i] = lg_np[bi]
        del h, e, lg, attn_mask
        mx_clear_cache()

    assert logits_all is not None
    return logits_all


def score_4d_coords(
    z_final: np.ndarray,                 # [N, k]
    W_lm_pair: np.ndarray,               # [2, D] rows for (pos_tok, neg_tok)
    Q_last: np.ndarray,                  # [D, k]
    mu_last: np.ndarray,                 # [D]
    golds: Sequence[bool],               # True = pos_tok, False = neg_tok
    groups: Sequence[str],
    init_states: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
) -> Dict[str, Any]:
    """Zero-fit exact `W_lm @ Q` readout from `k`-D final coordinates (NO learned classifier!)."""
    w_diff_k = (W_lm_pair[0].astype(np.float64) - W_lm_pair[1].astype(np.float64)) @ Q_last.astype(np.float64)  # [k]
    b_diff = float((W_lm_pair[0].astype(np.float64) - W_lm_pair[1].astype(np.float64)) @ mu_last.astype(np.float64))
    scores = z_final.astype(np.float64) @ w_diff_k + b_diff

    out: Dict[str, Any] = {}
    for grp in sorted(set(groups)):
        idxs = [i for i, g in enumerate(groups) if g == grp]
        pos_s = [float(scores[i]) for i in idxs if golds[i]]
        neg_s = [float(scores[i]) for i in idxs if not golds[i]]
        ok = [(scores[i] > 0.0) if golds[i] else (scores[i] < 0.0) for i in idxs]
        row: Dict[str, Any] = {
            "n": len(idxs),
            "acc": round(float(np.mean(ok)), 4),
            "auroc": compute_auroc(pos_s, neg_s),
            "mean_margin": round(float(np.mean([(scores[i] if golds[i] else -scores[i]) for i in idxs])), 3),
        }
        if init_states is not None and grp in ("select_table", "xor_table"):
            st_m: Dict[Tuple[int, int], List[float]] = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
            for i in idxs:
                st = init_states[i]
                if st is not None:
                    st_m[st].append(float(scores[i]))
            if all(len(st_m[k]) > 0 for k in st_m):
                f11, f10, f01, f00 = (float(np.mean(st_m[k])) for k in ((1, 1), (1, 0), (0, 1), (0, 0)))
                row["interaction_I"] = round(f11 - f10 - f01 + f00, 3)
        out[grp] = row
    return out


def compute_4axis_mixing_fingerprint(
    Z_all: np.ndarray,                 # [N, 4] final 4D coordinates in Q_kant_4
    groups: Sequence[str],
) -> Dict[str, Any]:
    """Measures how strongly each of the 4 non-code axes activates & mixes across task groups!"""
    out: Dict[str, Any] = {}
    for grp in sorted(set(groups)):
        idxs = [i for i, g in enumerate(groups) if g == grp]
        sub = Z_all[idxs].astype(np.float64)  # [m, 4]
        std = np.std(sub, axis=0)
        energy = std * std
        tot_e = float(np.sum(energy)) + 1e-12
        shares = energy / tot_e
        # Participation ratio (effective number of axes simultaneously active: 1.0 = single axis, 4.0 = equal mix of all 4!)
        eff_axes = float(1.0 / (np.sum(shares * shares) + 1e-12))
        out[grp] = {
            "effective_axes_mixed": round(eff_axes, 2),
            "axis_energy_share": {KANT_AXES[j]: round(float(shares[j]), 3) for j in range(4)},
        }
    return out


def build_top_svd_4d_noncode(
    H_nc_pos: np.ndarray,   # [160, R, D]
    H_nc_neg: np.ndarray,   # [160, R, D]
    pairs_all: Sequence[NonCodePair],
) -> np.ndarray:
    """Strictly 4D non-code basis via top-4 SVD of paired contrasts on TRAIN_DOMAINS ONLY (zero Python!)."""
    from noncode_philosophy_corpus import TRAIN_DOMAINS
    tr_idxs = [i for i, p in enumerate(pairs_all) if p.domain in TRAIN_DOMAINS]
    diffs = H_nc_pos[tr_idxs].astype(np.float64) - H_nc_neg[tr_idxs].astype(np.float64)  # [128, R, D]
    _, R, D = diffs.shape
    Q = np.zeros((R, D, 4), dtype=np.float32)
    for L in range(R):
        _, _, Vt = np.linalg.svd(diffs[:, L, :], full_matrices=False)
        Q[L] = Vt[:4].T.astype(np.float32)
    return Q


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 3 & 4: Build 4D Coordinate Geometry & Test Emergent Mixing")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--neurons-per-layer", type=int, default=64)
    args = ap.parse_args()

    t_start = time.perf_counter()
    rep1_p = OUT_DIR / "report_step1_teacher_and_steering.json"
    npz1_p = OUT_DIR / "step1_steering_bundle.npz"
    if not rep1_p.exists() or not npz1_p.exists():
        raise FileNotFoundError("Run step1_teacher_and_steering.py first!")

    rep1 = json.loads(rep1_p.read_text(encoding="utf-8"))
    B1 = np.load(npz1_p, allow_pickle=False)
    best_ple = str(rep1["best_ple_mode"])
    mu_neut = B1["mu_neut"].astype(np.float32)

    eng = Qwen4Q4ResidentEngine(args.model_dir, ple_mode=best_ple)

    # Prepare evaluation suites: held-out non-code (`board_games`), sealed Python (direct + post-`<think>`!), and 6 trivia probes
    corpus = build_noncode_philosophy_corpus(n_pairs_per_domain=8)
    pairs_all: List[NonCodePair] = [p for ax in KANT_AXES for p in corpus[ax]]
    ho_pairs: List[NonCodePair] = [p for p in pairs_all if p.domain == HELDOUT_DOMAIN]
    ho_seqs = [eng.encode_prompt(p.prompt_pos, reasoning_effort="off") for p in ho_pairs] + [
        eng.encode_prompt(p.prompt_neg, reasoning_effort="off") for p in ho_pairs
    ]
    ho_golds_yes = [p.gold_pos == "Yes" for p in ho_pairs] + [p.gold_neg == "Yes" for p in ho_pairs]
    ho_groups = [p.axis for p in ho_pairs] + [p.axis for p in ho_pairs]

    py_suites = build_python_emergence_suite()
    py_items: List[CodeTraceItem] = [
        it for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table")
        for it in py_suites[sname]
    ]
    # Stratified 56-item direct Python subset (8 per suite, balanced T/F) for crisp fast sweeps
    py_sub_idxs: List[int] = []
    for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table"):
        ts = [j for j, it in enumerate(py_items) if it.suite == sname and it.gold == "True"][:4]
        fs = [j for j, it in enumerate(py_items) if it.suite == sname and it.gold == "False"][:4]
        py_sub_idxs.extend(ts + fs)
    py_sub_items = [py_items[j] for j in py_sub_idxs]
    py_seqs = [eng.encode_prompt(it.prompt, reasoning_effort="off") for it in py_sub_items]
    py_golds_true = [it.gold == "True" for it in py_sub_items]
    py_groups = [it.suite for it in py_sub_items]
    py_inits = [it.init_state for it in py_sub_items]

    # Load post-`<think>` Python sequences from Step 1 (where healthy teacher hits 100% across depth 1..8 & XOR!)
    pt_path = OUT_DIR / "post_think_seqs.json"
    pt_seqs: List[List[int]] = []
    pt_items: List[CodeTraceItem] = []
    if pt_path.exists():
        pt_obj = json.loads(pt_path.read_text(encoding="utf-8"))
        pt_seqs = pt_obj["seqs"]
        pt_items = [py_items[int(j)] for j in pt_obj["valid_idxs"]]
    pt_golds_true = [it.gold == "True" for it in pt_items]
    pt_groups = [it.suite for it in pt_items]
    pt_inits = [it.init_state for it in pt_items]

    triv_seqs = [eng.encode_prompt(p, reasoning_effort="off") for _, p, _, _ in TRIVIA_PROBES]

    # Exact LM head rows for Yes/No and True/False (zero fitting!)
    id_y, id_n = eng.token_id_for_word("Yes"), eng.token_id_for_word("No")
    id_t, id_f = eng.token_id_for_word("True"), eng.token_id_for_word("False")
    W_yn = np.array(eng.lm_head.dequant_rows(mx.array([id_y, id_n], dtype=mx.int32)).astype(mx.float32), dtype=np.float32)
    W_tf = np.array(eng.lm_head.dequant_rows(mx.array([id_t, id_f], dtype=mx.int32)).astype(mx.float32), dtype=np.float32)

    Q_kant_4_svd = build_top_svd_4d_noncode(B1["H_nc_pos"], B1["H_nc_neg"], pairs_all)
    bases_all = {
        "Kant_4D": B1["Q_kant_4"],
        "Kant_4D_TopSVD": Q_kant_4_svd,
        "Kant_8D": B1["Q_kant_8"],
        "Kant_16D": B1["Q_kant_16"],
        "Ctrl_Random_4D": B1["Q_rand_4"],
        "Ctrl_PCA_4D": B1["Q_pca_4"],
        "Ctrl_Shuffled_4D": B1["Q_shuf_4"],
    }

    # =========================================================================
    # STEP 3: Build Standalone Compiled 4D/8D/16D Models & Capture Couriers ONCE!
    # =========================================================================
    print(f"\n=== STEP 3: BUILDING COMPILED 4D/8D COORDINATE GEOMETRY (ple={best_ple}, M={args.neurons_per_layer}/L) ===", flush=True)
    t0 = time.perf_counter()
    cores: Dict[str, CompiledBatched4DCore] = {}
    for aname, Q_arr in bases_all.items():
        w_k = harvest_kd_weights_from_q4(eng, Q_arr, mu_neut, M_neurons=args.neurons_per_layer)
        cores[aname] = CompiledBatched4DCore(w_k)
    dt_harvest = round(time.perf_counter() - t0, 2)
    ms_4d = cores["Kant_4D"].benchmark_ms(B=256, T=64, n_iters=20)
    print(f"  [Harvested {len(cores)} standalone k-D models in {dt_harvest}s] Compiled 4D speed (256x64x40L): {ms_4d:.2f} ms!", flush=True)

    # Single batched capture projecting couriers for ALL bases at once!
    t0 = time.perf_counter()
    Z0_ho, Ck_ho, _ = capture_projected_couriers_for_4d(eng, ho_seqs, bases_all, mu_neut, batch_size=args.batch_size)
    Z0_py, Ck_py, _ = capture_projected_couriers_for_4d(eng, py_seqs, bases_all, mu_neut, batch_size=args.batch_size)
    Z0_pt, Ck_pt = None, None
    if pt_seqs:
        Z0_pt, Ck_pt, _ = capture_projected_couriers_for_4d(eng, pt_seqs, bases_all, mu_neut, batch_size=args.batch_size)
    dt_cap = round(time.perf_counter() - t0, 2)
    print(f"  [Captured projected couriers ({len(ho_seqs)} noncode + {len(py_seqs)} PyDirect + {len(pt_seqs)} PyPostThink) in {dt_cap}s]", flush=True)

    # =========================================================================
    # STEP 4A: Blazing-Fast (< 50 ms!) Standalone 4D/8D Evaluation & Axis Mixing!
    # =========================================================================
    print("\n=== STEP 4A: STANDALONE COMPILED k-D COORDINATE GEOMETRY (ZERO 35B AT RUNTIME!) ===", flush=True)
    standalone_res: Dict[str, Any] = {}
    t_eval4d = time.perf_counter()
    for aname, Q_arr in bases_all.items():
        core = cores[aname]
        run_modes = (
            (("Full_Neurons+Courier", True, True), ("M0_CourierOnly", False, True))
            if aname in ("Kant_4D", "Kant_4D_TopSVD", "Kant_8D")
            else (("Full_Neurons+Courier", True, True),)
        )
        for mode_tag, use_n, use_c in run_modes:
            key = f"{aname}__{mode_tag}"
            Z_ho_out, _ = core.forward_batched(mx.array(Z0_ho[aname]), mx.array(Ck_ho[aname]) if use_c else None, use_neurons=use_n)
            Z_py_out, _ = core.forward_batched(mx.array(Z0_py[aname]), mx.array(Ck_py[aname]) if use_c else None, use_neurons=use_n)
            evals = [Z_ho_out, Z_py_out]
            Z_pt_out = None
            if Z0_pt is not None and Ck_pt is not None:
                Z_pt_out, _ = core.forward_batched(mx.array(Z0_pt[aname]), mx.array(Ck_pt[aname]) if use_c else None, use_neurons=use_n)
                evals.append(Z_pt_out)
            mx.eval(*evals)
            z_ho_f = np.array(Z_ho_out[:, -1, :], dtype=np.float32)
            z_py_f = np.array(Z_py_out[:, -1, :], dtype=np.float32)

            sc_ho = score_4d_coords(z_ho_f, W_yn, Q_arr[-1], mu_neut[-1], ho_golds_yes, ho_groups)
            sc_py = score_4d_coords(z_py_f, W_tf, Q_arr[-1], mu_neut[-1], py_golds_true, py_groups, py_inits)
            ho_auc = round(float(np.mean([v["auroc"] for v in sc_ho.values()])), 4)
            py_auc = round(float(np.mean([v["auroc"] for v in sc_py.values()])), 4)
            row: Dict[str, Any] = {
                "noncode_mean_auroc": ho_auc,
                "noncode_by_axis": sc_ho,
                "python_direct_mean_auroc": py_auc,
                "python_direct_by_suite": sc_py,
            }
            pt_str = ""
            if Z_pt_out is not None:
                z_pt_f = np.array(Z_pt_out[:, -1, :], dtype=np.float32)
                sc_pt = score_4d_coords(z_pt_f, W_tf, Q_arr[-1], mu_neut[-1], pt_golds_true, pt_groups, pt_inits)
                pt_auc = round(float(np.mean([v["auroc"] for v in sc_pt.values()])), 4)
                pt_acc = round(float(np.mean([v["acc"] for v in sc_pt.values()])), 4)
                row["python_post_think_mean_auroc"] = pt_auc
                row["python_post_think_mean_acc"] = pt_acc
                row["python_post_think_by_suite"] = sc_pt
                pt_str = f" | PyPostThink_AUC={pt_auc:.3f}(Acc={pt_acc:.3f})"
            if aname == "Kant_4D" and use_n and use_c:
                row["mixing_fingerprint_noncode"] = compute_4axis_mixing_fingerprint(z_ho_f, ho_groups)
                row["mixing_fingerprint_python_direct"] = compute_4axis_mixing_fingerprint(z_py_f, py_groups)
                if Z_pt_out is not None:
                    row["mixing_fingerprint_python_post_think"] = compute_4axis_mixing_fingerprint(
                        np.array(Z_pt_out[:, -1, :], dtype=np.float32), pt_groups
                    )
            standalone_res[key] = row
            print(
                f"  {key:36s} | NC_AUC={ho_auc:.3f} | PyDir_AUC={py_auc:.3f}{pt_str}",
                flush=True,
            )
    dt_eval4d_ms = round((time.perf_counter() - t_eval4d) * 1000.0, 2)
    print(f"  -> Evaluated ALL standalone k-D models + ablations in {dt_eval4d_ms} ms!", flush=True)

    # =========================================================================
    # STEP 4B: Closed-Loop `L00 -> L39` MLP-Projected Verification (Zero Oracle!) + Trivia Check
    # =========================================================================
    print("\n=== STEP 4B: CLOSED-LOOP L00->L39 MLP-PROJECTED VERIFICATION (ZERO ORACLE COURIERS!) ===", flush=True)
    closed_loop_res: Dict[str, Any] = {}
    # Evaluate on: 64 held-out board_games + post-`<think>` Python (100% teacher ceiling!) + 6 trivia probes!
    all_eval_seqs = ho_seqs + pt_seqs + triv_seqs
    n_ho, n_pt = len(ho_seqs), len(pt_seqs)
    nh = len(ho_pairs)

    t0 = time.perf_counter()
    lg_teach = eng.forward_logits_batched(all_eval_seqs, batch_size=args.batch_size)["logits"]
    dt_t = round(time.perf_counter() - t0, 2)
    t_nc = score_noncode_logits(eng, lg_teach[:nh], lg_teach[nh : 2 * nh], ho_pairs)
    t_pt = score_python_logits(eng, lg_teach[n_ho : n_ho + n_pt], pt_items) if pt_items else {}
    t_triv = [
        float(lg_teach[n_ho + n_pt + i, eng.token_id_for_word(gw)]) > float(lg_teach[n_ho + n_pt + i, eng.token_id_for_word(fw)])
        for i, (_, _, gw, fw) in enumerate(TRIVIA_PROBES)
    ]
    t_pt_acc = round(float(np.mean([v["acc"] for v in t_pt.values()])), 4) if t_pt else 0.0
    closed_loop_res["Teacher_Full2048D"] = {
        "elapsed_s": dt_t,
        "board_games_acc": t_nc["by_domain"][HELDOUT_DOMAIN],
        "python_post_think_acc": t_pt_acc,
        "python_post_think_by_suite": t_pt,
        "trivia_pair_acc": round(float(np.mean(t_triv)), 4),
    }
    print(
        f"  {'Teacher_Full2048D':26s} ({dt_t:4.1f}s) | BG={t_nc['by_domain'][HELDOUT_DOMAIN]:.3f} "
        f"| PyPostThink={t_pt_acc:.3f} | Triv={np.mean(t_triv):.2f}",
        flush=True,
    )

    for aname in ("Kant_4D", "Kant_4D_TopSVD", "Kant_8D", "Kant_16D", "Ctrl_Random_4D", "Ctrl_PCA_4D", "Ctrl_Shuffled_4D"):
        t0 = time.perf_counter()
        lg_p = run_closed_loop_projected_q4(eng, all_eval_seqs, bases_all[aname], mu_neut, project_mlp=True, project_attn=False, batch_size=args.batch_size)
        dt_p = round(time.perf_counter() - t0, 2)
        p_nc = score_noncode_logits(eng, lg_p[:nh], lg_p[nh : 2 * nh], ho_pairs)
        p_pt = score_python_logits(eng, lg_p[n_ho : n_ho + n_pt], pt_items) if pt_items else {}
        p_triv = [
            float(lg_p[n_ho + n_pt + i, eng.token_id_for_word(gw)]) > float(lg_p[n_ho + n_pt + i, eng.token_id_for_word(fw)])
            for i, (_, _, gw, fw) in enumerate(TRIVIA_PROBES)
        ]
        p_pt_acc = round(float(np.mean([v["acc"] for v in p_pt.values()])), 4) if p_pt else 0.0
        p_pt_auc = round(float(np.mean([v["auroc"] for v in p_pt.values()])), 4) if p_pt else 0.0
        closed_loop_res[f"ClosedMLP_{aname}"] = {
            "elapsed_s": dt_p,
            "board_games_acc": p_nc["by_domain"][HELDOUT_DOMAIN],
            "board_games_by_axis": p_nc["heldout_by_axis"],
            "python_post_think_acc": p_pt_acc,
            "python_post_think_auroc": p_pt_auc,
            "python_post_think_by_suite": p_pt,
            "trivia_pair_acc": round(float(np.mean(p_triv)), 4),
        }
        print(
            f"  {'ClosedMLP_' + aname:26s} ({dt_p:4.1f}s) | BG={p_nc['by_domain'][HELDOUT_DOMAIN]:.3f} "
            f"| PyPostThink={p_pt_acc:.3f}(AUC={p_pt_auc:.3f}) | Triv={np.mean(p_triv):.2f}",
            flush=True,
        )

    # Print 4-Axis Mixing Fingerprint
    mix_key = "mixing_fingerprint_python_post_think" if "mixing_fingerprint_python_post_think" in standalone_res["Kant_4D__Full_Neurons+Courier"] else "mixing_fingerprint_python_direct"
    mix_py = standalone_res["Kant_4D__Full_Neurons+Courier"][mix_key]
    print(f"\n=== 4-AXIS MIXING FINGERPRINT ({mix_key}) ===", flush=True)
    for grp, info in mix_py.items():
        print(f"  {grp:15s} | EffAxesMixed={info['effective_axes_mixed']:.2f}/4.0 | {info['axis_energy_share']}", flush=True)

    report = {
        "step": "Step 3 & 4: 4D/8D Coordinate Geometry & Emergent Multi-Axis Mixing",
        "ple_mode": best_ple,
        "neurons_per_layer": args.neurons_per_layer,
        "compiled_4d_256x64x40L_ms": ms_4d,
        "standalone_all_arms_eval_ms": dt_eval4d_ms,
        "standalone_results": standalone_res,
        "closed_loop_mlp_projected": closed_loop_res,
        "peak_rss_gb": peak_rss_gb(),
        "active_metal_gb": active_metal_gb(),
        "total_elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    out_p = OUT_DIR / "report_step2_4d_geometry_and_mixing.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_p.name} in {report['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
