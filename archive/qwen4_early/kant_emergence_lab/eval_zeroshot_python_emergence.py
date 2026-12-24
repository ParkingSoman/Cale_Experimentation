#!/usr/bin/env python3
"""Phase 3: Zero-Shot Boolean Python Emergence, Cross-Domain Causal Swapping & Out-of-Space Detection.

Loads ONLY the frozen non-code Kantian subspaces (`out/frozen_kant_subspaces_noncode.npz`)
extracted exclusively from 4 everyday non-code domains (switches, boxes, valves, badges —
ZERO Python seen!). Then opens the sealed Boolean Python suite + Out-of-Space suite for 4
honest, leak-free tests:

  3A. Truly Separate Pure-Geometry 0-MLP System (`Attention+DeltaNet` ONLY, 0 MLPs, 0 oracle
      gates) with updates projected strictly into `Q_kant` (`k=4, 8, 16`) vs Full-Width
      Attention-Only (2048-D) vs matched Random / PCA / Shuffled controls.
  3B. Zero-Shot Cross-Domain Readout & Emergence Ladder (`0 -> 1 -> 2 -> 4 -> 8` lines +
      `SELECT` / `XOR` nonlinear interaction `I`) directly along the frozen non-code Kantian
      axes (`affirm_negate`, `persist_bind`, `causal_cond`, `consistent_contradict`) — 0 fitting!
  3C. Zero-Shot Cross-Domain Causal Activation Swapping on Python:
      Swap ONLY the `k`-D coordinates defined by NON-CODE switches/boxes/valves/badges
      between opposite-answer Python programs -> measure exact causal flip rate & logit shift
      vs matched Random / PCA / Shuffled swaps!
  3D. Frozen Geometric Out-of-Space Detection (`r(x)`) separating valid logic/code prompts from
      "Who are you?", "Are you real?", general Python requests, trivia, and unsupported code
      (threshold frozen strictly on non-code training domains!).
"""
from __future__ import annotations

import json
import re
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

from noncode_philosophy_corpus import KANT_AXES  # noqa: E402
from python_emergence_suite import (  # noqa: E402
    CodeTraceItem,
    OutOfSpaceItem,
    build_out_of_space_suite,
    build_python_emergence_suite,
)
from stream_qwen4_35b import Qwen435BStreamer  # noqa: E402


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    tot = len(pos_scores) * len(neg_scores)
    if tot == 0:
        return 0.5
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos_scores for n in neg_scores)
    return round(float(wins / tot), 4)


def off_subspace_ratio(X: np.ndarray, Q: np.ndarray, mu: np.ndarray) -> np.ndarray:
    Xc = np.asarray(X, dtype=np.float64) - np.asarray(mu, dtype=np.float64)[None, :]
    proj = (Xc @ Q) @ Q.T
    perp = Xc - proj
    return np.sum(perp * perp, axis=-1) / (np.sum(Xc * Xc, axis=-1) + 1e-12)


def deterministic_register_parser(prompt: str) -> bool:
    """Engineering domain gate: accepts ONLY valid 2-register Boolean Python tracing prompts."""
    if not prompt.startswith("Trace this Python code and reply with only True or False:\n"):
        return False
    lines = prompt.split("\n")[1:]
    if len(lines) < 3 or not re.fullmatch(r"print\([a-z]\)", lines[-1].strip()):
        return False
    body_pat = re.compile(
        r"^[a-z] = (True|False|[a-z]|not [a-z]|[a-z] if [a-z] else False|\(not [a-z]\) if [a-z] else [a-z])$"
    )
    return all(body_pat.fullmatch(ln.strip()) is not None for ln in lines[:-1])


def run_pure_geom_0mlp_arm(
    eng: Qwen435BStreamer,
    seqs: Sequence[Sequence[int]],
    Q_layers: Optional[np.ndarray],   # [R, D, k] or None for full-width 2048-D Attention-Only
    mu_layers: Optional[np.ndarray],  # [R, D] or None
    tag: str,
) -> np.ndarray:
    """Truly separate 0-MLP Attention+DeltaNet system (0 Qwen MLPs, 0 oracle gates!).

    If `Q_layers` is provided, projects every layer's attention/DeltaNet residual update
    purely geometrically into `Q_layers[L]` (zero Jacobian, zero MLPs!).
    """
    mx = eng.mx
    m = eng.model
    N = len(seqs)
    lens = [len(s) for s in seqs]
    hs = eng._init_states(seqs)
    t0 = time.perf_counter()

    for L in range(eng.R):
        lay = m.layers[L]
        Q_mx = None if Q_layers is None else mx.array(Q_layers[L].astype(np.float32))
        mu_mx = None if (Q_layers is None or mu_layers is None) else mx.array(mu_layers[L].astype(np.float32))
        for i in range(N):
            h = hs[i]
            T = lens[i]
            a_in, h_pass_a, a_inj = lay.attn_hc(h)
            ao = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq)
            if Q_mx is not None:
                aof = ao.astype(mx.float32)
                # Pure geometric projection of the attention update onto the frozen Kantian room Q_L!
                ao = ((aof @ Q_mx) @ Q_mx.T).astype(m.dtype)
            h_pa = h_pass_a + (ao[:, :, None, :] * a_inj[:, :, :, None]).reshape(1, T, m.HC * m.D)
            _, h_pass_m, _ = lay.mlp_hc(h_pa)
            hs[i] = h_pass_m
        mx.eval(*hs)
        if L in (19, 39):
            mx.clear_cache()
            print(f"  [{tag}] L{L:02d}/39 ({time.perf_counter()-t0:.1f}s)", flush=True)

    h_fin = m.final_mixer(mx.concatenate([h[:, -1:, :] for h in hs], axis=0))
    logits = m.project_logits(h_fin)[:, 0, :].astype(mx.float32)
    mx.eval(logits)
    return np.array(logits, dtype=np.float32)


def capture_native_python_and_oos(
    eng: Qwen435BStreamer,
    seqs: Sequence[Sequence[int]],
    tag: str = "Phase3_Native35B",
) -> Tuple[np.ndarray, np.ndarray]:
    """Single 40L stream capturing `h_last [N, R, D]` and `logits [N, V]`."""
    mx = eng.mx
    m = eng.model
    N = len(seqs)
    lens = [len(s) for s in seqs]
    hs = eng._init_states(seqs)
    h_last = np.zeros((N, eng.R, eng.D), dtype=np.float32)
    t0 = time.perf_counter()

    for L in range(eng.R):
        lay = m.layers[L]
        m_ins, h_pass_ms, m_injs = [], [], []
        for i in range(N):
            h = hs[i]
            T = lens[i]
            a_in, hpa, ainj = lay.attn_hc(h)
            ao = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, m.inv_freq)
            h_pa = hpa + (ao[:, :, None, :] * ainj[:, :, :, None]).reshape(1, T, m.HC * m.D)
            mi, hpm, minj = lay.mlp_hc(h_pa)
            m_ins.append(mi.reshape(T, m.D))
            h_pass_ms.append(hpm)
            m_injs.append(minj)

        x_cat = mx.concatenate(m_ins, axis=0)
        sh_cat = lay.shared_expert(x_cat)
        moe_cat = eng._eval_routed_moe_batched(L, x_cat, lay.router_w)
        tot_cat = (sh_cat.astype(mx.float32) + moe_cat.astype(mx.float32)).astype(m.dtype)
        mx.eval(tot_cat)
        del x_cat, sh_cat, moe_cat

        new_hs = []
        off = 0
        for i, T in enumerate(lens):
            mo = tot_cat[off : off + T]
            off += T
            h_next = h_pass_ms[i] + (mo.reshape(1, T, 1, m.D) * m_injs[i][:, :, :, None]).reshape(1, T, m.HC * m.D)
            hm = mx.mean(h_next[:, -1:, :].reshape(1, 1, m.HC, m.D), axis=2)[0, 0].astype(mx.float32)
            mx.eval(hm)
            h_last[i, L] = np.array(hm, dtype=np.float32)
            new_hs.append(h_next)
        mx.eval(*new_hs)
        hs = new_hs
        del m_ins, h_pass_ms, m_injs, tot_cat
        if L in (0, 19, 39):
            mx.clear_cache()
            print(f"  [{tag}] L{L:02d}/39 ({time.perf_counter()-t0:.1f}s, N={N}, RSS={eng.peak_rss_gb()} GB)", flush=True)

    h_fin = m.final_mixer(mx.concatenate([h[:, -1:, :] for h in hs], axis=0))
    logits = m.project_logits(h_fin)[:, 0, :].astype(mx.float32)
    mx.eval(logits)
    return h_last, np.array(logits, dtype=np.float32)


def score_python_logits(
    eng: Qwen435BStreamer,
    logits: np.ndarray,
    py_items: Sequence[CodeTraceItem],
) -> Dict[str, Any]:
    id_t = eng.token_id_for_word("True")
    id_f = eng.token_id_for_word("False")
    out: Dict[str, Any] = {}
    for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table"):
        idxs = [j for j, it in enumerate(py_items) if it.suite == sname]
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
        if sname in ("select_table", "xor_table"):
            f11, f10, f01, f00 = (float(np.mean(st_m[k])) for k in ((1, 1), (1, 0), (0, 1), (0, 0)))
            row["interaction_I"] = round(f11 - f10 - f01 + f00, 3)
            row["table_T_minus_F"] = {"00": round(f00, 2), "01": round(f01, 2), "10": round(f10, 2), "11": round(f11, 2)}
        out[sname] = row
    return out


def run_zeroshot_python_causal_swap(
    eng: Qwen435BStreamer,
    py_items: Sequence[CodeTraceItem],
    py_seqs: Sequence[Sequence[int]],
    H_py: np.ndarray,                         # [N_py, R, D] native 35B hidden states
    swap_pairs: Sequence[Tuple[int, int, str]],  # (idx_true, idx_false, tag)
    basis_arms: Dict[str, np.ndarray],        # arm_name -> [R, D, k]
    swap_layers: Sequence[int],
) -> Dict[str, Any]:
    """Test 3C: Zero-Shot Cross-Domain Causal Activation Swapping on Unseen Python!

    Swaps ONLY the `k`-D subspace derived from NON-CODE switches/boxes/valves/badges
    between opposite-answer Python programs and measures exact flip rate & logit shift!
    """
    mx = eng.mx
    m = eng.model
    id_t = eng.token_id_for_word("True")
    id_f = eng.token_id_for_word("False")
    swap_set = set(int(L) for L in swap_layers)

    jobs: List[Tuple[str, int, str, List[int], Dict[int, np.ndarray]]] = []
    for pi, (it_t, it_f, _) in enumerate(swap_pairs):
        jobs.append(("baseline", pi, "T", list(py_seqs[it_t]), {}))
        jobs.append(("baseline", pi, "F", list(py_seqs[it_f]), {}))
    for arm_name, Q_arr in basis_arms.items():
        for pi, (it_t, it_f, _) in enumerate(swap_pairs):
            d_t2f, d_f2t = {}, {}
            for L in swap_layers:
                Q = Q_arr[L].astype(np.float64)
                diff = H_py[it_f, L].astype(np.float64) - H_py[it_t, L].astype(np.float64)
                proj = (Q @ (Q.T @ diff)).astype(np.float32)
                d_t2f[L] = proj
                d_f2t[L] = -proj
            jobs.append((arm_name, pi, "T", list(py_seqs[it_t]), d_t2f))
            jobs.append((arm_name, pi, "F", list(py_seqs[it_f]), d_f2t))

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
        print(f"  [Test 3C Zero-Shot Python Swap] chunk {c0//chunk_sz + 1}/{(len(jobs)+chunk_sz-1)//chunk_sz} ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary: Dict[str, Any] = {}
    for arm_name in basis_arms.keys():
        shifts_all, flips_all = [], []
        by_tag: Dict[str, List[float]] = {}
        for pi, (_, _, tag) in enumerate(swap_pairs):
            for dtag, orig_id, donor_id in (("T", id_t, id_f), ("F", id_f, id_t)):
                lb = logits_out[("baseline", pi, dtag)]
                ls = logits_out[(arm_name, pi, dtag)]
                mb = float(lb[orig_id]) - float(lb[donor_id])
                ms = float(ls[orig_id]) - float(ls[donor_id])
                sh = mb - ms  # positive = moved toward donor answer!
                shifts_all.append(sh)
                by_tag.setdefault(tag, []).append(sh)
                if mb > 0.0:
                    flips_all.append(float(ms < 0.0))
        summary[arm_name] = {
            "mean_donor_shift": round(float(np.mean(shifts_all)), 3),
            "flip_rate_on_orig_correct": round(float(np.mean(flips_all)), 4) if flips_all else 0.0,
            "shift_by_group": {t: round(float(np.mean(v)), 3) for t, v in by_tag.items()},
        }
    return summary


def main() -> None:
    t_start = time.perf_counter()
    basis_p = OUT_DIR / "frozen_kant_subspaces_noncode.npz"
    if not basis_p.exists():
        raise FileNotFoundError(f"Missing Phase 2 frozen basis: {basis_p}")
    B = np.load(basis_p, allow_pickle=False)
    mu_neut = B["mu_neut"].astype(np.float64)
    swap_layers = [int(x) for x in B["swap_layers"]]

    eng = Qwen435BStreamer()
    py_suites = build_python_emergence_suite()
    py_items: List[CodeTraceItem] = []
    for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table"):
        py_items.extend(py_suites[sname])
    oos_items = build_out_of_space_suite()

    py_seqs = [eng.encode_prompt(it.prompt) for it in py_items]
    oos_seqs = [eng.encode_prompt(it.prompt) for it in oos_items]
    N_py, N_oos = len(py_seqs), len(oos_seqs)
    print(f"[Phase 3] Opening sealed Boolean Python suite (N={N_py}) + Out-of-Space suite (N={N_oos}) | swap_layers={swap_layers}", flush=True)

    # ---- TEST 3A: Truly Separate Pure-Geometry 0-MLP System ----
    print("\n=== TEST 3A: TRULY SEPARATE 0-MLP PURE-GEOMETRY SYSTEM (0 Qwen MLPs, 0 Oracle Gates) ===", flush=True)
    arms_3a = [
        ("AttnOnly_Full2048D", None),
        ("AttnOnly_Kant_4D", B["Q_kant_4"]),
        ("AttnOnly_Kant_8D", B["Q_kant_8"]),
        ("AttnOnly_Kant_16D", B["Q_kant_16"]),
        ("AttnOnly_Random_4D", B["Q_rand_4"]),
        ("AttnOnly_Random_16D", B["Q_rand_16"]),
        ("AttnOnly_PCA_4D", B["Q_pca_4"]),
        ("AttnOnly_Shuffled_4D", B["Q_shuf_4"]),
    ]
    res_3a: Dict[str, Any] = {}
    for aname, Q_arr in arms_3a:
        lg = run_pure_geom_0mlp_arm(eng, py_seqs, Q_arr, mu_neut, tag=aname)
        sc = score_python_logits(eng, lg, py_items)
        res_3a[aname] = sc
        print(
            f"  {aname:22s} | Copy={sc['copy_control']['auroc']:.2f} "
            f"D1={sc['depth_1']['auroc']:.2f} D2={sc['depth_2']['auroc']:.2f} "
            f"D4={sc['depth_4']['auroc']:.2f} D8={sc['depth_8']['auroc']:.2f} | "
            f"SEL={sc['select_table']['auroc']:.2f}(I={sc['select_table']['interaction_I']:+.2f}) "
            f"XOR={sc['xor_table']['auroc']:.2f}(I={sc['xor_table']['interaction_I']:+.2f})",
            flush=True,
        )

    # ---- Capture Native 35B on Python + Out-of-Space ONCE for Tests 3B, 3C, 3D ----
    print("\n=== CAPTURING NATIVE 35B ON SEALED PYTHON + OUT-OF-SPACE (1 PASS) ===", flush=True)
    H_all, lg_all = capture_native_python_and_oos(eng, py_seqs + oos_seqs, tag="Phase3_Native35B")
    H_py, lg_py = H_all[:N_py], lg_all[:N_py]
    H_oos = H_all[N_py:]
    native_py_sc = score_python_logits(eng, lg_py, py_items)
    print(
        f"  [Native_Full35B Boolean Python] Copy={native_py_sc['copy_control']['auroc']:.2f}(acc={native_py_sc['copy_control']['acc']:.2f}) "
        f"D1={native_py_sc['depth_1']['auroc']:.2f} D2={native_py_sc['depth_2']['auroc']:.2f} "
        f"D4={native_py_sc['depth_4']['auroc']:.2f} D8={native_py_sc['depth_8']['auroc']:.2f} | "
        f"SEL={native_py_sc['select_table']['auroc']:.2f}(I={native_py_sc['select_table']['interaction_I']:+.2f}) "
        f"XOR={native_py_sc['xor_table']['auroc']:.2f}(I={native_py_sc['xor_table']['interaction_I']:+.2f})",
        flush=True,
    )

    # ---- TEST 3B: Zero-Shot Readout Directly Along Frozen Non-Code Kantian Axes (0 Fitting!) ----
    print("\n=== TEST 3B: ZERO-SHOT PYTHON EMERGENCE DIRECTLY ALONG FROZEN NON-CODE KANTIAN AXES ===", flush=True)
    L_eval = swap_layers[len(swap_layers) // 2]
    res_3b: Dict[str, Any] = {"eval_layer": L_eval, "by_axis": {}}
    # Test all 4 frozen Kantian axes + matched random axis!
    rng = np.random.default_rng(777)
    rand_u = rng.standard_normal(eng.D)
    rand_u /= np.linalg.norm(rand_u)
    axes_to_probe = [(ax, B[f"cons_{ax}"][L_eval].astype(np.float64)) for ax in KANT_AXES] + [("Ctrl_Random_1D", rand_u)]
    for ax_name, vec in axes_to_probe:
        proj = (H_py[:, L_eval, :].astype(np.float64) - mu_neut[L_eval][None, :]) @ vec
        ax_suites: Dict[str, Any] = {}
        for sname in ("copy_control", "depth_1", "depth_2", "depth_4", "depth_8", "select_table", "xor_table"):
            idxs = [j for j, it in enumerate(py_items) if it.suite == sname]
            pos_sc = [float(proj[j]) for j in idxs if py_items[j].gold == "True"]
            neg_sc = [float(proj[j]) for j in idxs if py_items[j].gold == "False"]
            auc = compute_auroc(pos_sc, neg_sc)
            row: Dict[str, Any] = {"auroc": auc}
            if sname in ("select_table", "xor_table"):
                st_m: Dict[Tuple[int, int], List[float]] = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
                for j in idxs:
                    st_m[py_items[j].init_state].append(float(proj[j]))
                f11, f10, f01, f00 = (float(np.mean(st_m[k])) for k in ((1, 1), (1, 0), (0, 1), (0, 0)))
                row["interaction_I"] = round(f11 - f10 - f01 + f00, 3)
            ax_suites[sname] = row
        res_3b["by_axis"][ax_name] = ax_suites
        print(
            f"  {ax_name:22s} | Copy={ax_suites['copy_control']['auroc']:.2f} "
            f"D1={ax_suites['depth_1']['auroc']:.2f} D2={ax_suites['depth_2']['auroc']:.2f} "
            f"D4={ax_suites['depth_4']['auroc']:.2f} D8={ax_suites['depth_8']['auroc']:.2f} | "
            f"SEL={ax_suites['select_table']['auroc']:.2f}(I={ax_suites['select_table']['interaction_I']:+.2f}) "
            f"XOR={ax_suites['xor_table']['auroc']:.2f}(I={ax_suites['xor_table']['interaction_I']:+.2f})",
            flush=True,
        )

    # ---- TEST 3C: Zero-Shot Cross-Domain Causal Activation Swapping on Python! ----
    print("\n=== TEST 3C: ZERO-SHOT CAUSAL ACTIVATION SWAPPING ON UNSEEN PYTHON (NON-CODE SUBSPACE!) ===", flush=True)
    # Build 24 cleanly matched opposite-answer Python pairs spanning Copy, Depth1, Depth2, Depth4, SELECT
    swap_pairs: List[Tuple[int, int, str]] = []
    for sname, max_p in (("copy_control", 4), ("depth_1", 6), ("depth_2", 6), ("depth_4", 4), ("select_table", 4)):
        t_idxs = [j for j, it in enumerate(py_items) if it.suite == sname and it.gold == "True"]
        f_idxs = [j for j, it in enumerate(py_items) if it.suite == sname and it.gold == "False"]
        for k in range(min(max_p, len(t_idxs), len(f_idxs))):
            swap_pairs.append((t_idxs[k], f_idxs[k], sname))

    swap_arms = {
        "Kant_4D": B["Q_kant_4"],
        "Kant_8D": B["Q_kant_8"],
        "Kant_16D": B["Q_kant_16"],
        "Ctrl_Random_4D": B["Q_rand_4"],
        "Ctrl_Random_16D": B["Q_rand_16"],
        "Ctrl_PCA_4D": B["Q_pca_4"],
        "Ctrl_PCA_16D": B["Q_pca_16"],
        "Ctrl_Shuffled_4D": B["Q_shuf_4"],
    }
    res_3c = run_zeroshot_python_causal_swap(eng, py_items, py_seqs, H_py, swap_pairs, swap_arms, swap_layers)
    for aname, st in res_3c.items():
        print(
            f"  {aname:18s} | DonorShift={st['mean_donor_shift']:+.3f} | "
            f"FlipRate={st['flip_rate_on_orig_correct']:.3f} | by_group={st['shift_by_group']}",
            flush=True,
        )

    # ---- TEST 3D: Frozen Geometric Out-of-Space Detection ("Who are you?", Trivia, General Python) ----
    print("\n=== TEST 3D: FROZEN GEOMETRIC OUT-OF-SPACE DETECTION (`r(x)` + Deterministic Parser) ===", flush=True)
    H_tr_nc = B["H_train_in_domain"].astype(np.float64)
    H_ho_nc = B["H_heldout_noncode"].astype(np.float64)

    # Separate engineering parser accuracy check
    parser_py_accept = float(np.mean([deterministic_register_parser(it.prompt) for it in py_items]))
    parser_oos_false_accept = float(np.mean([deterministic_register_parser(it.prompt) for it in oos_items]))

    res_3d: Dict[str, Any] = {
        "deterministic_parser": {
            "python_valid_accept_rate": round(parser_py_accept, 4),
            "oos_false_accept_rate": round(parser_oos_false_accept, 4),
        },
        "geometric_r_by_k": {},
    }
    for k in (4, 8, 16):
        Q_band = B[f"Q_kant_{k}"].astype(np.float64)
        # Mean off-subspace energy ratio across the frozen swap_layers band!
        def _mean_r(H_mat: np.ndarray) -> np.ndarray:
            rs = [off_subspace_ratio(H_mat[:, L, :], Q_band[L], mu_neut[L]) for L in swap_layers]
            return np.mean(rs, axis=0)

        r_tr = _mean_r(H_tr_nc)
        r_ho_nc = _mean_r(H_ho_nc)
        r_py = _mean_r(H_py)
        r_oos = _mean_r(H_oos)
        # Freeze threshold strictly at 90th percentile of TRAIN non-code in-domain r(x)!
        tau = float(np.quantile(r_tr, 0.90))
        by_cat = {}
        for cat in ("conversational", "general_python", "trivia", "unsupported_code"):
            c_idx = [i for i, it in enumerate(oos_items) if it.category == cat]
            rc = r_oos[c_idx]
            by_cat[cat] = {
                "mean_r": round(float(np.mean(rc)), 4),
                "false_accept_at_tau": round(float(np.mean(rc <= tau)), 4),
                "auroc_vs_noncode_ho": compute_auroc(rc.tolist(), r_ho_nc.tolist()),
                "auroc_vs_python": compute_auroc(rc.tolist(), r_py.tolist()),
            }
        res_3d["geometric_r_by_k"][f"Kant_{k}D"] = {
            "frozen_tau_p90_train": round(tau, 4),
            "mean_r_train_noncode": round(float(np.mean(r_tr)), 4),
            "mean_r_heldout_noncode": round(float(np.mean(r_ho_nc)), 4),
            "mean_r_python_trace": round(float(np.mean(r_py)), 4),
            "mean_r_oos_all": round(float(np.mean(r_oos)), 4),
            "auroc_oos_vs_noncode_ho": compute_auroc(r_oos.tolist(), r_ho_nc.tolist()),
            "auroc_oos_vs_python": compute_auroc(r_oos.tolist(), r_py.tolist()),
            "false_reject_noncode_ho": round(float(np.mean(r_ho_nc > tau)), 4),
            "false_reject_python": round(float(np.mean(r_py > tau)), 4),
            "false_accept_oos_all": round(float(np.mean(r_oos <= tau)), 4),
            "oos_by_category": by_cat,
        }
        g = res_3d["geometric_r_by_k"][f"Kant_{k}D"]
        print(
            f"  Kant_{k:2d}D | r(noncode)={g['mean_r_heldout_noncode']:.4f} r(py)={g['mean_r_python_trace']:.4f} "
            f"r(OOS)={g['mean_r_oos_all']:.4f} | AUROC(OOS vs NC)={g['auroc_oos_vs_noncode_ho']:.3f} "
            f"AUROC(OOS vs Py)={g['auroc_oos_vs_python']:.3f} | "
            f"Conv('Who are you?')={g['oos_by_category']['conversational']['auroc_vs_noncode_ho']:.3f}",
            flush=True,
        )

    report = {
        "phase": "Phase 3: Zero-Shot Boolean Python Emergence, Causal Swapping & Out-of-Space Detection",
        "swap_layers": swap_layers,
        "native_full35b_boolean_python": native_py_sc,
        "test_3a_pure_geom_0mlp": res_3a,
        "test_3b_zeroshot_kant_axis_readout": res_3b,
        "test_3c_zeroshot_python_causal_swap": res_3c,
        "test_3d_out_of_space": res_3d,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    out_p = OUT_DIR / "report_phase3_zeroshot_emergence.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Phase 3 report -> {out_p} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
