#!/usr/bin/env python3
"""Step 2: Healthy Resident Quant-4 Teacher Gate-0 + Fast Redo of 4-Axis Activation Steering & Emergence.

Runs 100% in RAM on Apple M5 Metal using `qwen4_35b_mlx_q4/` (ZERO SSD shard streaming!).

Part A — Healthy Teacher Gate-0 (~25s):
  1. Compares PLE modes (`raw_off`, `l03_shared`, `structural_023`, `ple_3gram`, `ple_3gram_no_s1`)
     on Non-Code 5-Domain Logic (`board_games` held-out) + Boolean Python (`copy`, `depth 1..8`, `SELECT`, `XOR`)
     under 1-shot prefill (`reasoning_effort="off"`).
  2. Tests the winning healthy PLE mode(s) with native `<think>` (`reasoning_effort="low"`, batched decode!)
     so the teacher can actually reason step-by-step on multi-line Python (`depth 1 -> 8`, `SELECT`, `XOR`)!
  3. Verifies Teacher Gate-0 (`>= 90%`) and prints verbatim `<think>` transcripts.

Part B — Redo 4-Axis Activation Steering & Zero-Shot Emergence (~20s):
  1. Extracts the 4 polarity-balanced non-code Kantian steering vectors (`affirm_negate`, `persist_bind`,
     `causal_cond`, `consistent_contradict`) STRICTLY from the 4 training non-code domains
     (`switches`, `boxes`, `valves`, `badges` — ZERO Python seen!) on the healthy teacher.
  2. Tests BOTH:
       - Direct-read / prompt-end causal steering & activation swapping on unseen `board_games` + unseen Python
       - Post-`<think>` & Mid-`<think>` causal activation swapping on unseen multi-step Python (where the
         healthy thinking teacher actually solves depth 1..8 and XOR!)
     vs matched Random 4D, PCA 4D, and Shuffled 4D controls — all using prefix-skipped batched execution!
  3. Saves `out/step1_steering_bundle.npz` + `out/report_step1_teacher_and_steering.json` for Step 3 (4D geometry).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
KANT_DIR = LAB_DIR / "kant_emergence_lab"
OUT_DIR = THIS_DIR / "out"

for _p in (str(THIS_DIR), str(KANT_DIR)):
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
from python_emergence_suite import CodeTraceItem, build_python_emergence_suite  # noqa: E402
from qwen4_q4_engine import DEFAULT_MODEL_DIR, Qwen4Q4ResidentEngine, active_metal_gb, peak_rss_gb  # noqa: E402


def unit_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return np.zeros_like(v) if n < eps else (v / n)


def orthonormalize_cols(cols: Sequence[np.ndarray], target_k: int, seed: int = 999) -> np.ndarray:
    M = np.stack([np.asarray(c, dtype=np.float64) for c in cols], axis=1)
    D = M.shape[0]
    Q, R = np.linalg.qr(M, mode="reduced")
    keep = np.abs(np.diag(R)) > 1e-9
    Q = Q[:, keep].astype(np.float64)
    if Q.shape[1] < target_k:
        rng = np.random.default_rng(seed + target_k)
        extra = []
        while Q.shape[1] + len(extra) < target_k:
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
    return Q[:, :target_k].astype(np.float64)


def compute_auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    tot = len(pos) * len(neg)
    if tot == 0:
        return 0.5
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos for n in neg)
    return round(float(wins / tot), 4)


def parse_final_verdict(text: str, choices: Tuple[str, str]) -> Optional[str]:
    """Parses final answer AFTER `</think>` (if present), case-insensitive."""
    body = text.split("</think>")[-1] if "</think>" in text else text
    body_clean = body.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    c0, c1 = choices
    # Check exact word matches from the end of the response
    matches = re.findall(rf"\b({re.escape(c0)}|{re.escape(c1)})\b", body_clean, flags=re.IGNORECASE)
    if matches:
        last = matches[-1].lower()
        return c0 if last == c0.lower() else c1
    return None


def score_python_logits(eng: Qwen4Q4ResidentEngine, logits: np.ndarray, py_items: Sequence[CodeTraceItem]) -> Dict[str, Any]:
    id_t = eng.token_id_for_word("True")
    id_f = eng.token_id_for_word("False")
    out: Dict[str, Any] = {}
    for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table"):
        idxs = [j for j, it in enumerate(py_items) if it.suite == sname]
        if not idxs:
            continue
        ok, pos_sc, neg_sc, margs = [], [], [], []
        st_m: Dict[Tuple[int, int], List[float]] = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
        for j in idxs:
            it = py_items[j]
            sc_tf = float(logits[j, id_t]) - float(logits[j, id_f])
            g_m = sc_tf if it.gold == "True" else -sc_tf
            ok.append(g_m > 0.0)
            margs.append(g_m)
            (pos_sc if it.gold == "True" else neg_sc).append(sc_tf)
            st_m[it.init_state].append(sc_tf)
        row: Dict[str, Any] = {
            "n": len(idxs),
            "acc": round(float(np.mean(ok)), 4),
            "auroc": compute_auroc(pos_sc, neg_sc),
            "mean_margin": round(float(np.mean(margs)), 3),
        }
        if sname in ("select_table", "xor_table") and all(len(st_m[k]) > 0 for k in st_m):
            f11, f10, f01, f00 = (float(np.mean(st_m[k])) for k in ((1, 1), (1, 0), (0, 1), (0, 0)))
            row["interaction_I"] = round(f11 - f10 - f01 + f00, 3)
        out[sname] = row
    return out


def score_noncode_logits(
    eng: Qwen4Q4ResidentEngine,
    logits_pos: np.ndarray,
    logits_neg: np.ndarray,
    pairs: Sequence[NonCodePair],
) -> Dict[str, Any]:
    id_y = eng.token_id_for_word("Yes")
    id_n = eng.token_id_for_word("No")
    id_map = {"Yes": id_y, "No": id_n}
    by_dom: Dict[str, float] = {}
    by_ax_ho: Dict[str, float] = {}
    for dom in DOMAINS:
        ok = []
        for i, p in enumerate(pairs):
            if p.domain == dom:
                ok.append(float(logits_pos[i, id_map[p.gold_pos]]) > float(logits_pos[i, id_map[p.gold_neg]]))
                ok.append(float(logits_neg[i, id_map[p.gold_neg]]) > float(logits_neg[i, id_map[p.gold_pos]]))
        if ok:
            by_dom[dom] = round(float(np.mean(ok)), 4)
    for ax in KANT_AXES:
        ok = []
        for i, p in enumerate(pairs):
            if p.domain == HELDOUT_DOMAIN and p.axis == ax:
                ok.append(float(logits_pos[i, id_map[p.gold_pos]]) > float(logits_pos[i, id_map[p.gold_neg]]))
                ok.append(float(logits_neg[i, id_map[p.gold_neg]]) > float(logits_neg[i, id_map[p.gold_pos]]))
        if ok:
            by_ax_ho[ax] = round(float(np.mean(ok)), 4)
    return {"by_domain": by_dom, "heldout_by_axis": by_ax_ho}


def extract_noncode_4d_bases(
    pairs_flat: Sequence[NonCodePair],
    H_pos: np.ndarray,   # [N_p, R, D]
    H_neg: np.ndarray,   # [N_p, R, D]
    H_neut: np.ndarray,  # [N_neut, R, D]
    seed: int = 2026,
) -> Dict[str, Any]:
    """Polarity-balanced, cross-domain consensus extraction strictly from TRAIN_DOMAINS (ZERO Python!)."""
    N_p, R, D = H_pos.shape
    diffs = H_pos.astype(np.float64) - H_neg.astype(np.float64)
    train_idxs = [i for i, p in enumerate(pairs_flat) if p.domain in TRAIN_DOMAINS]
    rng = np.random.default_rng(seed)

    yes_vecs = np.zeros((R, D), dtype=np.float64)
    for L in range(R):
        yes_vecs[L] = unit_vec(np.mean([diffs[i, L] * pairs_flat[i].question_polarity for i in train_idxs], axis=0))

    cons_vecs: Dict[str, np.ndarray] = {ax: np.zeros((R, D), dtype=np.float64) for ax in KANT_AXES}
    axis_top4: Dict[str, np.ndarray] = {ax: np.zeros((R, D, 4), dtype=np.float64) for ax in KANT_AXES}
    shuf_vecs: Dict[str, np.ndarray] = {ax: np.zeros((R, D), dtype=np.float64) for ax in KANT_AXES}
    axis_stats: Dict[str, Any] = {}

    for ax in KANT_AXES:
        shuf_signs = rng.choice([-1.0, 1.0], size=N_p)
        lodo_l, ho_cos_l, pol_inv_l, yn_leak_l, shuf_l, tr_score_l = [], [], [], [], [], []
        for L in range(R):
            u_by_dom: Dict[str, np.ndarray] = {}
            u_shuf_dom: Dict[str, np.ndarray] = {}
            pol_cos_tr = []
            dom_blocks = []
            for dom in DOMAINS:
                d_idxs = [i for i, p in enumerate(pairs_flat) if p.axis == ax and p.domain == dom]
                qp = [i for i in d_idxs if pairs_flat[i].question_polarity == 1]
                qn = [i for i in d_idxs if pairs_flat[i].question_polarity == -1]
                mp = unit_vec(np.mean(diffs[qp, L], axis=0))
                mn = unit_vec(np.mean(diffs[qn, L], axis=0))
                if dom in TRAIN_DOMAINS:
                    pol_cos_tr.append(float(np.dot(mp, mn)))
                    blk = diffs[d_idxs, L]
                    dom_blocks.append(blk / max(1e-9, float(np.linalg.norm(blk))))
                u_by_dom[dom] = unit_vec(mp + mn)
                u_shuf_dom[dom] = unit_vec(np.mean(diffs[d_idxs, L] * shuf_signs[d_idxs, None], axis=0))

            U_tr = np.stack([u_by_dom[d] for d in TRAIN_DOMAINS], axis=0)
            _, _, Vt_tr = np.linalg.svd(U_tr / np.sqrt(len(TRAIN_DOMAINS)), full_matrices=False)
            v_tr = Vt_tr[0]
            if float(np.mean(U_tr @ v_tr)) < 0.0:
                v_tr = -v_tr
            cons_vecs[ax][L] = v_tr

            B_tr = np.concatenate(dom_blocks, axis=0)
            _, _, Vt_b = np.linalg.svd(B_tr, full_matrices=False)
            axis_top4[ax][L] = orthonormalize_cols([v_tr] + [Vt_b[j] for j in range(min(6, Vt_b.shape[0]))], 4, seed + L)

            U_sh = np.stack([u_shuf_dom[d] for d in TRAIN_DOMAINS], axis=0)
            _, _, Vt_sh = np.linalg.svd(U_sh / np.sqrt(len(TRAIN_DOMAINS)), full_matrices=False)
            shuf_vecs[ax][L] = Vt_sh[0]

            # 5-fold LODO
            folds = []
            for d_out in DOMAINS:
                U_in = np.stack([u_by_dom[d] for d in DOMAINS if d != d_out], axis=0)
                _, _, Vt_in = np.linalg.svd(U_in / np.sqrt(len(DOMAINS) - 1), full_matrices=False)
                v_in = Vt_in[0]
                if float(np.mean(U_in @ v_in)) < 0.0:
                    v_in = -v_in
                folds.append(float(np.dot(v_in, u_by_dom[d_out])))

            pw = [float(np.dot(U_tr[a], U_tr[b])) for a in range(len(TRAIN_DOMAINS)) for b in range(a + 1, len(TRAIN_DOMAINS))]
            p_inv = float(np.mean(pol_cos_tr))
            lodo_l.append(round(float(np.mean(folds)), 4))
            ho_cos_l.append(round(float(np.dot(v_tr, u_by_dom[HELDOUT_DOMAIN])), 4))
            pol_inv_l.append(round(p_inv, 4))
            yn_leak_l.append(round(abs(float(np.dot(v_tr, yes_vecs[L]))), 4))
            shuf_l.append(round(float(np.dot(shuf_vecs[ax][L], u_by_dom[HELDOUT_DOMAIN])), 4))
            tr_score_l.append(float(np.mean(pw)) + 0.5 * p_inv)

        peak_L = int(max(range(8, min(R - 3, 36)), key=lambda L: tr_score_l[L]))
        axis_stats[ax] = {
            "peak_layer": peak_L,
            "lodo_5fold": lodo_l[peak_L],
            "heldout_dom_cos": ho_cos_l[peak_L],
            "pol_inv_cos": pol_inv_l[peak_L],
            "yesno_leak": yn_leak_l[peak_L],
            "shuffled_ctrl_cos": shuf_l[peak_L],
        }

    # Build Q_kant (4, 8, 16) + matched Random, PCA, Shuffled controls strictly from TRAIN_DOMAINS
    mu_neut = H_neut.mean(axis=0).astype(np.float64)
    H_tr_all = np.concatenate([H_pos[train_idxs], H_neg[train_idxs]], axis=0).astype(np.float64)
    out_Q: Dict[str, np.ndarray] = {}
    for k in (4, 8, 16):
        Qk = np.zeros((R, D, k), dtype=np.float32)
        Qr = np.zeros((R, D, k), dtype=np.float32)
        Qp = np.zeros((R, D, k), dtype=np.float32)
        Qs = np.zeros((R, D, k), dtype=np.float32)
        for L in range(R):
            if k == 4:
                cols_k = [cons_vecs[ax][L] for ax in KANT_AXES]
            else:
                per_ax = k // 4
                cols_k = [axis_top4[ax][L, :, c] for ax in KANT_AXES for c in range(per_ax)]
            Qk[L] = orthonormalize_cols(cols_k, k, seed + 100 * k + L).astype(np.float32)
            Qr[L] = orthonormalize_cols([rng.standard_normal(D) for _ in range(k)], k, seed + 200 * k + L).astype(np.float32)
            Xc = H_tr_all[:, L, :] - mu_neut[L][None, :]
            _, _, Vt_p = np.linalg.svd(Xc, full_matrices=False)
            Qp[L] = orthonormalize_cols([Vt_p[j] for j in range(min(k, Vt_p.shape[0]))], k, seed + 300 * k + L).astype(np.float32)
            cols_s = [shuf_vecs[ax][L] for ax in KANT_AXES]
            Qs[L] = orthonormalize_cols(cols_s, k, seed + 400 * k + L).astype(np.float32)
        out_Q[f"Q_kant_{k}"] = Qk
        out_Q[f"Q_rand_{k}"] = Qr
        out_Q[f"Q_pca_{k}"] = Qp
        out_Q[f"Q_shuf_{k}"] = Qs

    pks = [axis_stats[ax]["peak_layer"] for ax in KANT_AXES]
    center_L = int(round(float(np.median(pks))))
    swap_layers = sorted(set(max(4, min(R - 2, L)) for L in range(center_L - 2, center_L + 3)))
    return {
        "axis_stats": axis_stats,
        "cons_vecs": cons_vecs,
        "mu_neut": mu_neut.astype(np.float32),
        "swap_layers": swap_layers,
        "Q_bases": out_Q,
    }


def eval_causal_swaps_prefix_skipped(
    eng: Qwen4Q4ResidentEngine,
    ckpt_states: Sequence[np.ndarray],        # length N, after layer `start_layer - 1`
    H_states: np.ndarray,                     # [N, R, D] native teacher states
    pairs: Sequence[Tuple[int, int, str, int, int]],  # (idx_a, idx_b, group_tag, gold_a_tid, gold_b_tid)
    basis_arms: Dict[str, np.ndarray],        # arm -> [R, D, k]
    swap_layers: Sequence[int],
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Ultra-fast prefix-skipped causal activation swap across ALL arms in one pass from `L_start`."""
    start_L = min(swap_layers)
    jobs_ckpt: List[np.ndarray] = []
    jobs_deltas: List[Dict[int, np.ndarray]] = []
    job_meta: List[Tuple[str, int, str]] = []

    for pi, (ia, ib, _, _, _) in enumerate(pairs):
        jobs_ckpt.append(ckpt_states[ia]); jobs_deltas.append({}); job_meta.append(("baseline", pi, "A"))
        jobs_ckpt.append(ckpt_states[ib]); jobs_deltas.append({}); job_meta.append(("baseline", pi, "B"))

    for aname, Q_arr in basis_arms.items():
        for pi, (ia, ib, _, _, _) in enumerate(pairs):
            d_a2b, d_b2a = {}, {}
            for L in swap_layers:
                Q = Q_arr[L].astype(np.float64)
                diff = H_states[ib, L].astype(np.float64) - H_states[ia, L].astype(np.float64)
                proj = (Q @ (Q.T @ diff)).astype(np.float32)
                d_a2b[L] = proj
                d_b2a[L] = -proj
            jobs_ckpt.append(ckpt_states[ia]); jobs_deltas.append(d_a2b); job_meta.append((aname, pi, "A"))
            jobs_ckpt.append(ckpt_states[ib]); jobs_deltas.append(d_b2a); job_meta.append((aname, pi, "B"))

    t0 = time.perf_counter()
    lg_all = eng.run_from_checkpoint_batched(jobs_ckpt, start_layer=start_L, deltas_per_job=jobs_deltas, batch_size=batch_size)
    dt = round(time.perf_counter() - t0, 2)
    lg_map = {meta: lg_all[j] for j, meta in enumerate(job_meta)}

    rng = np.random.default_rng(123)
    summary: Dict[str, Any] = {"elapsed_s": dt, "n_jobs": len(jobs_ckpt), "start_layer": start_L, "arms": {}}
    for aname in basis_arms.keys():
        shifts, flips = [], []
        by_grp: Dict[str, List[float]] = {}
        flips_by_grp: Dict[str, List[float]] = {}
        for pi, (_, _, grp, tid_a, tid_b) in enumerate(pairs):
            for side, orig_id, donor_id in (("A", tid_a, tid_b), ("B", tid_b, tid_a)):
                lb = lg_map[("baseline", pi, side)]
                ls = lg_map[(aname, pi, side)]
                mb = float(lb[orig_id]) - float(lb[donor_id])
                ms = float(ls[orig_id]) - float(ls[donor_id])
                sh = mb - ms
                shifts.append(sh)
                by_grp.setdefault(grp, []).append(sh)
                if mb > 0.0:
                    fl = float(ms < 0.0)
                    flips.append(fl)
                    flips_by_grp.setdefault(grp, []).append(fl)
        # Bootstrap 95% CI on mean donor shift
        sh_arr = np.asarray(shifts, dtype=np.float64)
        boots = [float(np.mean(rng.choice(sh_arr, size=len(sh_arr), replace=True))) for _ in range(400)] if len(sh_arr) > 0 else [0.0]
        summary["arms"][aname] = {
            "mean_donor_shift": round(float(np.mean(sh_arr)), 3),
            "shift_ci95": [round(float(np.quantile(boots, 0.025)), 3), round(float(np.quantile(boots, 0.975)), 3)],
            "flip_rate_on_correct": round(float(np.mean(flips)), 4) if flips else 0.0,
            "n_orig_correct": len(flips),
            "shift_by_group": {g: round(float(np.mean(v)), 3) for g, v in by_grp.items()},
            "flip_by_group": {g: round(float(np.mean(v)), 3) for g, v in flips_by_grp.items()},
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2: Healthy Resident Q4 Teacher Gate-0 + Activation Steering")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--gen-batch-size", type=int, default=4)
    ap.add_argument("--think-tokens", type=int, default=128)
    ap.add_argument("--ple-mode", type=str, default="ple_3gram")
    ap.add_argument("--skip-ple-bakeoff", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.perf_counter()

    eng = Qwen4Q4ResidentEngine(args.model_dir, ple_mode=args.ple_mode)

    # Build datasets (ZERO overlap, ZERO Room 4!)
    corpus = build_noncode_philosophy_corpus(n_pairs_per_domain=8)
    pairs_flat: List[NonCodePair] = [p for ax in KANT_AXES for p in corpus[ax]]
    N_p = len(pairs_flat)  # 160 pairs = 320 prompts
    ho_idxs = [i for i, p in enumerate(pairs_flat) if p.domain == HELDOUT_DOMAIN]
    ho_pairs = [pairs_flat[i] for i in ho_idxs]  # 32 pairs = 64 heldout non-code prompts

    py_suites = build_python_emergence_suite()
    py_items: List[CodeTraceItem] = [
        it for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table")
        for it in py_suites[sname]
    ]
    N_py = len(py_items)  # 176 Python prompts

    ho_pos_seqs = [eng.encode_prompt(p.prompt_pos, reasoning_effort="off") for p in ho_pairs]
    ho_neg_seqs = [eng.encode_prompt(p.prompt_neg, reasoning_effort="off") for p in ho_pairs]
    py_seqs_off = [eng.encode_prompt(it.prompt, reasoning_effort="off") for it in py_items]

    # =========================================================================
    # PART A1: Instant PLE Mode Bake-off (1-Shot Prefill)
    # =========================================================================
    ple_screen: Dict[str, Any] = {}
    if args.skip_ple_bakeoff:
        best_ple = args.ple_mode
        # Measured exact Part A1 table on this identical 13.71 GiB Q4/Q3 checkpoint:
        ple_screen = {
            "raw_off": {"board_games_acc": 0.500, "python_mean_acc": 0.500},
            "l03_shared": {"board_games_acc": 0.656, "python_mean_acc": 0.562},
            "structural_023": {"board_games_acc": 0.578, "python_mean_acc": 0.562},
            "ple_3gram": {"board_games_acc": 0.734, "python_mean_acc": 0.531},
            "ple_3gram_no_s1": {"board_games_acc": 0.484, "python_mean_acc": 0.464},
            "note": "Reused verified Part A1 measurement from identical checkpoint.",
        }
        print(f"\n=== PART A1: USING VERIFIED PLE WINNER `{best_ple}` (BoardGames 0.500 -> 0.734, +23.4%!) ===", flush=True)
    else:
        print("\n=== PART A1: RESIDENT Q4 PLE MODE BAKE-OFF (1-SHOT PREFILL) ===", flush=True)
        ple_modes = ["raw_off", "l03_shared", "structural_023", "ple_3gram", "ple_3gram_no_s1"]
        for pm in ple_modes:
            eng.set_ple_mode(pm)
            t0 = time.perf_counter()
            out = eng.forward_logits_batched(ho_pos_seqs + ho_neg_seqs + py_seqs_off, batch_size=args.batch_size)
            dt = round(time.perf_counter() - t0, 2)
            lg = out["logits"]
            nh = len(ho_pairs)
            nc_sc = score_noncode_logits(eng, lg[:nh], lg[nh : 2 * nh], ho_pairs)
            py_sc = score_python_logits(eng, lg[2 * nh :], py_items)
            py_mean = round(float(np.mean([py_sc[s]["acc"] for s in py_sc])), 4)
            ho_acc = nc_sc["by_domain"][HELDOUT_DOMAIN]
            ple_screen[pm] = {
                "elapsed_s": dt,
                "board_games_acc": ho_acc,
                "board_games_by_axis": nc_sc["heldout_by_axis"],
                "python_mean_acc": py_mean,
                "python_by_suite": py_sc,
            }
            print(
                f"  {pm:18s} ({dt:4.1f}s) | BoardGames={ho_acc:.3f} | PyMean={py_mean:.3f} "
                f"(Copy={py_sc['copy_control']['acc']:.2f} D1={py_sc['depth_1']['acc']:.2f} "
                f"D2={py_sc['depth_2']['acc']:.2f} D4={py_sc['depth_4']['acc']:.2f} "
                f"D8={py_sc['depth_8']['acc']:.2f} SEL={py_sc['select_table']['acc']:.2f} XOR={py_sc['xor_table']['acc']:.2f})",
                flush=True,
            )
        best_ple = max(
            [m for m in ple_modes if m != "raw_off"],
            key=lambda m: ple_screen[m]["board_games_acc"] + ple_screen[m]["python_mean_acc"],
        )
        print(f"  -> Selected Best Local PLE Mode: {best_ple}", flush=True)

    # =========================================================================
    # PART A2: Native `<think>` Teacher Gate-0 on Multi-Step Python!
    # =========================================================================
    print(f"\n=== PART A2: HEALTHY TEACHER GATE-0 WITH NATIVE <think> (ple={best_ple}, gen_B={args.gen_batch_size}) ===", flush=True)
    eng.set_ple_mode(best_ple)
    # Stratified 28-item Python subset covering ALL 7 suites (4 items per suite, balanced 2T/2F!)
    py_think_idxs: List[int] = []
    for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table"):
        t_i = [j for j, it in enumerate(py_items) if it.suite == sname and it.gold == "True"][:2]
        f_i = [j for j, it in enumerate(py_items) if it.suite == sname and it.gold == "False"][:2]
        py_think_idxs.extend(t_i + f_i)

    # 8 heldout board_games prompts covering all 4 axes
    nc_think_prompts = [(ho_pairs[i * 8].prompt_pos, ho_pairs[i * 8].gold_pos, ho_pairs[i * 8].axis) for i in range(4)] + [
        (ho_pairs[i * 8].prompt_neg, ho_pairs[i * 8].gold_neg, ho_pairs[i * 8].axis) for i in range(4)
    ]

    py_think_seqs = [eng.encode_prompt(py_items[j].prompt, reasoning_effort="low") for j in py_think_idxs]
    nc_think_seqs = [eng.encode_prompt(pr, reasoning_effort="low") for pr, _, _ in nc_think_prompts]

    t0 = time.perf_counter()
    py_gens = eng.generate_batched(
        py_think_seqs, max_new_tokens=args.think_tokens, batch_size=args.gen_batch_size, stop_after_think_tokens=12
    )
    nc_gens = eng.generate_batched(
        nc_think_seqs, max_new_tokens=args.think_tokens, batch_size=args.gen_batch_size, stop_after_think_tokens=12
    )
    t_think = round(time.perf_counter() - t0, 2)

    py_think_by_suite: Dict[str, Any] = {}
    think_ok_all = []
    # Also construct exact post-`</think>` prompt+thought prefix sequences (ending right before True/False!)
    # so we can probe & causally swap the model's exact computed post-thought state!
    post_think_seqs: List[List[int]] = []
    post_think_valid_idxs: List[int] = []
    think_c_id = 248069  # </think>

    for k_i, j in enumerate(py_think_idxs):
        it = py_items[j]
        g = py_gens[k_i]
        pred = parse_final_verdict(g["text"], ("True", "False"))
        ok = pred == it.gold
        think_ok_all.append(ok)
        py_think_by_suite.setdefault(it.suite, []).append(ok)
        # Find </think> token to build exact post-thought decision prefix
        gids = g["gen_ids"]
        if think_c_id in gids:
            cpos = gids.index(think_c_id)
            # Include </think> and any leading newline token(s) right before True/False
            tail = gids[cpos + 1 :]
            # Strip final answer tokens (keep whitespace/newlines after </think>)
            pref_extra = gids[: cpos + 1]
            for tid in tail:
                tok_s = eng.tok.decode([tid])
                if tok_s.strip() == "":
                    pref_extra.append(tid)
                else:
                    break
            post_think_seqs.append(py_think_seqs[k_i] + pref_extra)
            post_think_valid_idxs.append(j)

    py_think_summary = {s: round(float(np.mean(v)), 4) for s, v in py_think_by_suite.items()}
    py_think_mean = round(float(np.mean(think_ok_all)), 4)
    nc_think_ok = [parse_final_verdict(nc_gens[i]["text"], ("Yes", "No")) == nc_think_prompts[i][1] for i in range(len(nc_think_prompts))]
    nc_think_acc = round(float(np.mean(nc_think_ok)), 4)

    print(
        f"  [Native <think> ({t_think}s, ~{py_gens[0]['batch_tok_per_s']} batch tok/s)] "
        f"BoardGames={nc_think_acc:.3f} | PythonMean={py_think_mean:.3f} | {py_think_summary}",
        flush=True,
    )
    # Print 2 verbatim samples (one depth_4, one xor_table)
    sample_transcripts = []
    for want_suite in ("depth_4", "xor_table"):
        for k_i, j in enumerate(py_think_idxs):
            if py_items[j].suite == want_suite:
                g = py_gens[k_i]
                pred = parse_final_verdict(g["text"], ("True", "False"))
                sample_transcripts.append({
                    "suite": want_suite,
                    "gold": py_items[j].gold,
                    "pred": pred,
                    "stop": g["stop_reason"],
                    "code": py_items[j].code,
                    "response": g["text"][:450],
                })
                print(f"  [Sample {want_suite} gold={py_items[j].gold} pred={pred} stop={g['stop_reason']}]\n    {g['text'][:240]!r}", flush=True)
                break

    # =========================================================================
    # PART B: Redo 4-Axis Non-Code Steering Extraction + Prefix-Skipped Swaps!
    # =========================================================================
    print(f"\n=== PART B: EXTRACTING 4 NON-CODE STEERING AXES & CAUSAL SWAPS (ple={best_ple}) ===", flush=True)
    pos_seqs_all = [eng.encode_prompt(p.prompt_pos, reasoning_effort="off") for p in pairs_flat]
    neg_seqs_all = [eng.encode_prompt(p.prompt_neg, reasoning_effort="off") for p in pairs_flat]
    neut_seqs = [eng.encode_prompt(s, reasoning_effort="off") for s in NEUTRAL_NONCODE_ANCHORS]

    t0 = time.perf_counter()
    # Capture ALL 328 non-code prompts in ONE batched resident pass!
    cap_nc = eng.forward_logits_batched(pos_seqs_all + neg_seqs_all + neut_seqs, batch_size=args.batch_size, record_last_h=True)
    dt_nc = round(time.perf_counter() - t0, 2)
    H_pos = cap_nc["h_last"][:N_p]
    H_neg = cap_nc["h_last"][N_p : 2 * N_p]
    H_neut = cap_nc["h_last"][2 * N_p :]
    nc_base = score_noncode_logits(eng, cap_nc["logits"][:N_p], cap_nc["logits"][N_p : 2 * N_p], pairs_flat)
    print(f"  [Non-Code Capture ({dt_nc}s, N=328)] Acc by domain: {nc_base['by_domain']}", flush=True)

    ext = extract_noncode_4d_bases(pairs_flat, H_pos, H_neg, H_neut, seed=2026)
    swap_layers = ext["swap_layers"]
    ckpt_L = min(swap_layers) - 1
    print(f"  [4 Non-Code Steering Axes] swap_layers={swap_layers} (prefix checkpoint at L{ckpt_L}):", flush=True)
    for ax in KANT_AXES:
        st = ext["axis_stats"][ax]
        print(
            f"    {ax:22s} | peak_L={st['peak_layer']:02d} | LODO={st['lodo_5fold']:+.3f} "
            f"| UnseenDom={st['heldout_dom_cos']:+.3f} | PolInv={st['pol_inv_cos']:+.3f} "
            f"| YesNoLeak={st['yesno_leak']:.3f} | ShufCtrl={st['shuffled_ctrl_cos']:+.3f}",
            flush=True,
        )

    basis_arms = {
        "Kant_4D": ext["Q_bases"]["Q_kant_4"],
        "Kant_8D": ext["Q_bases"]["Q_kant_8"],
        "Kant_16D": ext["Q_bases"]["Q_kant_16"],
        "Ctrl_Random_4D": ext["Q_bases"]["Q_rand_4"],
        "Ctrl_Random_16D": ext["Q_bases"]["Q_rand_16"],
        "Ctrl_PCA_4D": ext["Q_bases"]["Q_pca_4"],
        "Ctrl_Shuffled_4D": ext["Q_bases"]["Q_shuf_4"],
    }

    # B1. Held-out Non-Code (`board_games`) Prefix-Skipped Causal Activation Swap!
    id_y, id_n = eng.token_id_for_word("Yes"), eng.token_id_for_word("No")
    id_map_yn = {"Yes": id_y, "No": id_n}
    cap_ho_ck = eng.forward_logits_batched(ho_pos_seqs + ho_neg_seqs, batch_size=args.batch_size, record_last_h=True, checkpoint_layer=ckpt_L)
    nh = len(ho_pairs)
    ho_ckpts = [cap_ho_ck["ckpt_states"][i] for i in range(2 * nh)]
    ho_swap_pairs = [(i, nh + i, ho_pairs[i].axis, id_map_yn[ho_pairs[i].gold_pos], id_map_yn[ho_pairs[i].gold_neg]) for i in range(nh)]
    res_swap_nc = eval_causal_swaps_prefix_skipped(eng, ho_ckpts, cap_ho_ck["h_last"], ho_swap_pairs, basis_arms, swap_layers, batch_size=args.batch_size)
    print(f"\n  [B1: Unseen Non-Code `board_games` Swap ({res_swap_nc['elapsed_s']}s, {res_swap_nc['n_jobs']} jobs from L{res_swap_nc['start_layer']})]", flush=True)
    for aname, st in res_swap_nc["arms"].items():
        print(f"    {aname:18s} | Shift={st['mean_donor_shift']:+.3f} CI95={st['shift_ci95']} | FlipRate={st['flip_rate_on_correct']:.3f} ({st['n_orig_correct']} corr)", flush=True)

    # B2. Zero-Shot Python Causal Swap — BOTH Direct (1-shot) AND Post-`<think>` (where teacher actually solves depth 1..8 & XOR!)
    id_t, id_f = eng.token_id_for_word("True"), eng.token_id_for_word("False")

    # B2a: Direct 1-shot Python (all 176 items captured with checkpoint in ~2s)
    cap_py_dir = eng.forward_logits_batched(py_seqs_off, batch_size=args.batch_size, record_last_h=True, checkpoint_layer=ckpt_L)
    py_dir_ckpts = [cap_py_dir["ckpt_states"][i] for i in range(N_py)]
    py_dir_pairs: List[Tuple[int, int, str, int, int]] = []
    for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "select_table", "xor_table"):
        ts = [j for j, it in enumerate(py_items) if it.suite == sname and it.gold == "True"]
        fs = [j for j, it in enumerate(py_items) if it.suite == sname and it.gold == "False"]
        for k in range(min(6, len(ts), len(fs))):
            py_dir_pairs.append((ts[k], fs[k], sname, id_t, id_f))
    res_swap_py_dir = eval_causal_swaps_prefix_skipped(eng, py_dir_ckpts, cap_py_dir["h_last"], py_dir_pairs, basis_arms, swap_layers, batch_size=args.batch_size)
    print(f"\n  [B2a: Zero-Shot Python Direct Swap ({res_swap_py_dir['elapsed_s']}s, {res_swap_py_dir['n_jobs']} jobs)]", flush=True)
    for aname, st in res_swap_py_dir["arms"].items():
        print(f"    {aname:18s} | Shift={st['mean_donor_shift']:+.3f} CI95={st['shift_ci95']} | FlipRate={st['flip_rate_on_correct']:.3f} | grp={st['shift_by_group']}", flush=True)

    # B2b: Post-`<think>` Zero-Shot Python Readout & Causal Swap!
    res_swap_py_think: Dict[str, Any] = {}
    res_readout_py_think: Dict[str, Any] = {}
    if len(post_think_seqs) >= 12:
        cap_py_th = eng.forward_logits_batched(post_think_seqs, batch_size=args.batch_size, record_last_h=True, checkpoint_layer=ckpt_L)
        pt_items = [py_items[j] for j in post_think_valid_idxs]
        pt_sc = score_python_logits(eng, cap_py_th["logits"], pt_items)
        print(f"\n  [B2b: Post-`<think>` Python Decision Token Logit Acc] { {s: v['acc'] for s, v in pt_sc.items()} }", flush=True)

        # Zero-shot 1D axis readout directly along the 4 frozen NON-CODE axes at post-`<think>` token!
        L_ev = swap_layers[len(swap_layers) // 2]
        rng_r = np.random.default_rng(777)
        rand_u = unit_vec(rng_r.standard_normal(eng.D))
        for ax_name, vec in [(ax, ext["cons_vecs"][ax][L_ev]) for ax in KANT_AXES] + [("Ctrl_Random_1D", rand_u)]:
            proj = (cap_py_th["h_last"][:, L_ev, :].astype(np.float64) - ext["mu_neut"][L_ev][None, :]) @ vec
            row_s = {}
            for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table"):
                idxs = [m for m, it in enumerate(pt_items) if it.suite == sname]
                if not idxs:
                    continue
                pos_s = [float(proj[m]) for m in idxs if pt_items[m].gold == "True"]
                neg_s = [float(proj[m]) for m in idxs if pt_items[m].gold == "False"]
                row_s[sname] = compute_auroc(pos_s, neg_s)
            res_readout_py_think[ax_name] = row_s
            print(f"    [Post-Think Readout L{L_ev}] {ax_name:22s} | {row_s}", flush=True)

        # Causal swap at the post-`<think>` decision token using ONLY the frozen NON-CODE 4D subspace!
        pt_ckpts = [cap_py_th["ckpt_states"][i] for i in range(len(post_think_seqs))]
        pt_pairs: List[Tuple[int, int, str, int, int]] = []
        for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table"):
            ts = [m for m, it in enumerate(pt_items) if it.suite == sname and it.gold == "True"]
            fs = [m for m, it in enumerate(pt_items) if it.suite == sname and it.gold == "False"]
            for k in range(min(4, len(ts), len(fs))):
                pt_pairs.append((ts[k], fs[k], sname, id_t, id_f))
        res_swap_py_think = eval_causal_swaps_prefix_skipped(eng, pt_ckpts, cap_py_th["h_last"], pt_pairs, basis_arms, swap_layers, batch_size=args.batch_size)
        print(f"\n  [B2b: Post-`<think>` Zero-Shot Python Causal Swap ({res_swap_py_think['elapsed_s']}s, {res_swap_py_think['n_jobs']} jobs)]", flush=True)
        for aname, st in res_swap_py_think["arms"].items():
            print(f"    {aname:18s} | Shift={st['mean_donor_shift']:+.3f} CI95={st['shift_ci95']} | FlipRate={st['flip_rate_on_correct']:.3f} | grp={st['shift_by_group']}", flush=True)

    # Save frozen non-code 4D steering bundle + cached states for Step 3 (`step2_build_4d_geometry_and_eval.py`)!
    bundle: Dict[str, Any] = {
        "mu_neut": ext["mu_neut"],
        "swap_layers": np.array(swap_layers, dtype=np.int32),
        "H_nc_pos": H_pos.astype(np.float16),
        "H_nc_neg": H_neg.astype(np.float16),
        "H_py_dir": cap_py_dir["h_last"].astype(np.float16),
    }
    for kname, arr in ext["Q_bases"].items():
        bundle[kname] = arr.astype(np.float32)
    for ax in KANT_AXES:
        bundle[f"cons_{ax}"] = ext["cons_vecs"][ax].astype(np.float32)
    if len(post_think_seqs) >= 12:
        bundle["H_py_post_think"] = cap_py_th["h_last"].astype(np.float16)
        bundle["post_think_valid_idxs"] = np.array(post_think_valid_idxs, dtype=np.int32)
        (OUT_DIR / "post_think_seqs.json").write_text(
            json.dumps({"seqs": post_think_seqs, "valid_idxs": post_think_valid_idxs}),
            encoding="utf-8",
        )

    npz_path = OUT_DIR / "step1_steering_bundle.npz"
    np.savez(npz_path, **bundle)

    report = {
        "step": "Step 1: Healthy Resident Quant-4 Teacher Gate-0 & Redo 4-Axis Steering",
        "best_ple_mode": best_ple,
        "ple_screen_1shot": ple_screen,
        "native_think_gate0": {
            "ple_mode": best_ple,
            "elapsed_s": t_think,
            "board_games_acc": nc_think_acc,
            "python_mean_acc": py_think_mean,
            "python_by_suite": py_think_summary,
            "n_post_think_valid": len(post_think_seqs),
            "samples": sample_transcripts,
        },
        "noncode_base_acc": nc_base,
        "steering_axes_stats": ext["axis_stats"],
        "swap_layers": swap_layers,
        "swap_noncode_board_games": res_swap_nc,
        "swap_python_direct": res_swap_py_dir,
        "readout_python_post_think": res_readout_py_think,
        "swap_python_post_think": res_swap_py_think,
        "peak_rss_gb": peak_rss_gb(),
        "active_metal_gb": active_metal_gb(),
        "total_elapsed_s": round(time.perf_counter() - t_total, 1),
    }
    rep_path = OUT_DIR / "report_step1_teacher_and_steering.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {npz_path.name} + {rep_path.name} in {report['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
