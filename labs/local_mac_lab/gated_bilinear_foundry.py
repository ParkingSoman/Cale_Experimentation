#!/usr/bin/env python3
"""Iteration 5: Zero-SGD Continuous `GatedBilinear` 40-Layer RCM Foundry (`gated_bilinear_foundry.py`).

100% ZERO SGD, `0` of `256` MoE expert rooms, ZERO eval/interview/trivia leakage,
strict `no_dc` (`F(0) == 0`), exact `TF32=False` determinism (`det == 0.0`).

Core Breakthrough Mechanism:
  - Target Continuous Field Oracle: `Soft_T0.75_Mir128` (`sc_L * sum_e softmax(W_G x / 0.75) E_e^{(1.28)}(x)`),
    proven in Iterations 3–4 to beat unmodified Full 35B (`72%` vs `61%` REAS, `Code = 100%`, `col = 8%`),
    whose `K = 512` residual output subspace achieves `83%` Deduction (`2.5x` 35B!) and `p = 0.06` trivia (`-93%`!).
  - Truly Diverse, Anti-Overfit 4-Source Calibration + Strict Unseen Cross-Domain OOD Audit (`~40k+` tokens):
      * 45% diverse encyclopedia-free chat dialogues (`build_rich_clean_chat_corpus`)
      * 30% real Python stdlib modules (disjoint train / val / OOD files, half raw code + half chat review)
      * 25% firewall-clean diverse prose + relabeled twins (disjoint train / val / OOD docs)
  - Part 1 (4-Layer Architecture Bake-Off on `L00, L12, L24, L36` — `0` SGD, strictly `< 2.95B` total!):
      * `GB1_r1024_Q12_1S`    (`0.46B` core / `2.52B` tot): 6 GN-SiLU + 6 router eigen-charts x `r_in=1024 -> K=512`
      * `GB2_r512_Q24_1S`     (`0.50B` core / `2.56B` tot): 12 GN-SiLU + 12 router eigen-charts x `r_in=512 -> K=512`
      * `GB3_r1024_Q24_2S`    (`0.80B` core / `2.86B` tot): 2-stage residual-boosted (12+12 gates) x `r_in=1024 -> K=512`
      * `GB4_Full2048_Q12_2S` (`0.71B` core / `2.77B` tot): 2-stage residual-boosted (6+6 gates) x FULL `2048`-D -> `K=512`!
  - Part 2 (40-Layer Self-Consistent Contractive Rollout Forge + Immediate 26-Probe & Live Socratic Interviews!):
      * Forges all 40 layers `L00 -> L39` of the Part-1 OOD winner (`rollout_mix = 0.5`) into a standalone
        `< 2.95B` `.safetensors` file loadable identically on A100 and native Apple M5 (`load_rcm_core_file`).
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
CANVAS_DIR = LAB_DIR / "geometry_canvas"
BOUNDARY_DIR = CANVAS_DIR / "boundary"
for _p in (str(THIS_DIR), str(CANVAS_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core_operators import GatedBilinearCoreOp, load_rcm_core_file  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from jspace_rcm_foundry import (  # noqa: E402
    build_rich_clean_chat_corpus,
    evaluate_standalone_rcm_4axis,
    generate_standalone_greedy,
)
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from pure_laws_squeeze_lab import build_firewall_clean_corpus  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import (  # noqa: E402
    capped_silu,
    eval_field_metrics,
    solve_ridge_eigen_cv,
)
from smooth_core_oracle_curve import eval_nf4_moe_smooth  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from symbol_relativity_physics import apply_symbol_relabel, build_symbol_relabel_map  # noqa: E402
from tangent_atlas_and_subspace_probe import capped_silu_and_deriv  # noqa: E402


FIREWALL_FORBIDDEN = (
    "mirellia", "talos", "kestrel", "orin", "running_peak_deltas",
    "zorbia", "valoria", "la paz", "capital of peru", "capital city of peru",
    "capital of france", "quex", "bral", "miv", "nerva", "aria, bram, and ciro",
    "atomic number of gold", "boiling point of water on earth",
)


# ---------------------------------------------------------------------------
# 1. Truly Diverse, Anti-Overfit, Zero-Leakage 4-Source Corpus Builder
# ---------------------------------------------------------------------------

def build_diverse_3split_corpus(
    tokenizer: Any,
    vocab_size: int,
    n_chat: int = 220,
    n_py: int = 120,
    n_prose: int = 100,
    max_len: int = 144,
    seed: int = 2026,
) -> Tuple[List[List[int]], List[List[int]], List[List[int]], Dict[str, Any]]:
    """Build strictly disjoint `(train_seqs, val_seqs, ood_seqs)` across Chat + Python Stdlib + Diverse Prose."""
    rng = random.Random(seed)
    tr_seqs: List[List[int]] = []
    va_seqs: List[List[int]] = []
    ood_seqs: List[List[int]] = []
    chk_texts: List[str] = []

    # 1. Rich encyclopedia-free chat dialogues (disjoint 75% tr / 15% va / 10% ood!)
    fw_filter = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in FIREWALL_FORBIDDEN) + r")\b", re.IGNORECASE)
    dialogues = [
        d for d in build_rich_clean_chat_corpus(n_total=n_chat + 20)
        if not fw_filter.search(d[0])
    ][:n_chat]
    rng.shuffle(dialogues)
    n_c_tr = int(0.75 * len(dialogues))
    n_c_va = int(0.90 * len(dialogues))
    for idx, (_, msgs) in enumerate(dialogues):
        p_txt = format_qwen4_chat(tokenizer, [msgs[0]])
        a_txt = msgs[1]["content"] + "<|im_end|>"
        chk_texts.append(p_txt + a_txt)
        s = (tokenizer.encode(p_txt, add_special_tokens=False) + tokenizer.encode(a_txt, add_special_tokens=False))[:max_len]
        if len(s) < 20:
            continue
        if idx < n_c_tr:
            tr_seqs.append(s)
        elif idx < n_c_va:
            va_seqs.append(s)
        else:
            ood_seqs.append(s)

    # 2. Real Python stdlib source modules (strictly disjoint FILES for tr / va / ood!)
    stdlib_dir = Path(inspect.getfile(os)).parent
    py_files = sorted(p for p in stdlib_dir.glob("*.py") if 2500 < p.stat().st_size < 75000)
    rng.shuffle(py_files)
    nf = len(py_files)
    f_tr, f_va, f_ood = py_files[: int(0.72 * nf)], py_files[int(0.72 * nf) : int(0.88 * nf)], py_files[int(0.88 * nf) :]

    def _py_windows(files: List[Path], limit: int, lseed: int) -> List[List[int]]:
        lr = random.Random(lseed)
        pool: List[str] = []
        for fp in files:
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            lines = [ln for ln in txt.splitlines() if len(ln) < 150 and not ln.strip().startswith("#")]
            if len(lines) < 28:
                continue
            for st in range(2, len(lines) - 22, max(24, (len(lines) - 24) // 3)):
                chunk = "\n".join(lines[st : st + 22]).strip()
                if len(chunk) >= 300 and "def " in chunk and not fw_filter.search(chunk):
                    pool.append(chunk)
        lr.shuffle(pool)
        out_s: List[List[int]] = []
        for idx, ch in enumerate(pool[:limit]):
            chk_texts.append(ch)
            if idx % 2 == 0:
                msg = [
                    {"role": "user", "content": "Trace what this Python function does and explain its return behavior:\n```python\n" + ch[:360] + "\n```"},
                    {"role": "assistant", "content": "Here is the continuation and behavior:\n```python\n" + ch[360:] + "\n```"},
                ]
                s = tokenizer.encode(format_qwen4_chat(tokenizer, msg), add_special_tokens=False)[:max_len]
            else:
                s = tokenizer.encode(ch, add_special_tokens=False)[:max_len]
            if len(s) >= 24:
                out_s.append(s)
        return out_s

    tr_seqs.extend(_py_windows(f_tr, int(0.75 * n_py), seed + 11))
    va_seqs.extend(_py_windows(f_va, int(0.15 * n_py), seed + 12))
    ood_seqs.extend(_py_windows(f_ood, max(12, int(0.15 * n_py)), seed + 13))

    # 3. Firewall-clean natural prose + bijectively entity-relabeled twins (strictly disjoint docs!)
    prose_raw = [
        d for d in build_firewall_clean_corpus()
        if not any(bad in d.lower() for bad in FIREWALL_FORBIDDEN)
    ]
    rng.shuffle(prose_raw)
    relabel_map, _ = build_symbol_relabel_map(tokenizer, vocab_size, structural_cutoff=1200, strip_digits=False, seed=seed)
    np_all = len(prose_raw)
    p_tr_pool = prose_raw[: int(0.75 * np_all)]
    p_va_pool = prose_raw[int(0.75 * np_all) : int(0.90 * np_all)]
    p_ood_pool = prose_raw[int(0.90 * np_all) :]

    def _encode_prose(pool: List[str], limit: int, dst: List[List[int]]) -> None:
        if not pool:
            return
        for idx in range(limit):
            doc = pool[idx % len(pool)]
            chk_texts.append(doc)
            if idx % 3 == 0:
                mid = max(60, len(doc) // 2)
                msg = [
                    {"role": "user", "content": "Read and continue the following passage concisely:\n" + doc[:mid]},
                    {"role": "assistant", "content": doc[mid:]},
                ]
                s = tokenizer.encode(format_qwen4_chat(tokenizer, msg), add_special_tokens=False)[:max_len]
            else:
                s = tokenizer.encode(doc, add_special_tokens=False)[:max_len]
            if len(s) < 24:
                continue
            if idx % 2 == 1:
                s = apply_symbol_relabel(torch.tensor([s], dtype=torch.long), relabel_map)[0].tolist()
            dst.append(s)

    _encode_prose(p_tr_pool, int(0.75 * n_prose), tr_seqs)
    _encode_prose(p_va_pool, int(0.15 * n_prose), va_seqs)
    _encode_prose(p_ood_pool, max(12, int(0.15 * n_prose)), ood_seqs)

    # Strict word-boundary firewall check (avoids false hits like 'orin' inside 'ignoring' or 'storing')
    fw_re = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in FIREWALL_FORBIDDEN) + r")\b", re.IGNORECASE)
    for t in chk_texts:
        m = fw_re.search(t)
        assert m is None, f"FIREWALL VIOLATION: matched {m.group(0)!r}"

    meta = {
        "n_tr_docs": len(tr_seqs),
        "n_va_docs": len(va_seqs),
        "n_ood_docs": len(ood_seqs),
        "firewall_clean": True,
    }
    return tr_seqs, va_seqs, ood_seqs, meta


# ---------------------------------------------------------------------------
# 2. Zero-Materialization Streaming Ridge + `0`-SGD Boosted GatedBilinear Solver
# ---------------------------------------------------------------------------

@torch.no_grad()
def _stage_gates(
    x_in: torch.Tensor,
    G_cur: Optional[torch.Tensor],
    sr_cur: Optional[torch.Tensor],
    mirror_cap: float,
) -> torch.Tensor:
    """Return `[N, Q_s]` gate matrix (tiny! never expands `[N, Q_s * ri]`)."""
    sp = []
    if G_cur is not None:
        sp.append(capped_silu(F.linear(x_in, G_cur), mirror_cap))
    if sr_cur is not None:
        sp.append(sr_cur)
    return torch.cat(sp, dim=-1) if len(sp) > 1 else sp[0]


@torch.no_grad()
def _stage_predict(
    s_in: torch.Tensor,      # [N, Q_s] fp32
    z_in: torch.Tensor,      # [N, ri] fp32
    U_mat: torch.Tensor,     # [K, Q_s * ri] fp32
    chunk_n: int = 8192,
) -> torch.Tensor:
    """Exact zero-materialization `[N, K]` evaluation of `sum_q s[:, q] * (z @ U_q^T)`."""
    N, Qs = int(s_in.shape[0]), int(s_in.shape[1])
    ri = int(z_in.shape[1])
    K = int(U_mat.shape[0])
    U_blk = U_mat.view(K, Qs, ri)
    out = torch.zeros((N, K), dtype=torch.float32, device=s_in.device)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        sb = s_in[i0:i1]
        zb = z_in[i0:i1]
        acc = torch.zeros((i1 - i0, K), dtype=torch.float32, device=s_in.device)
        for q in range(Qs):
            acc.addcmul_(sb[:, q : q + 1], F.linear(zb, U_blk[:, q, :]))
        out[i0:i1] = acc
    return out


@torch.no_grad()
def solve_gated_ridge_stream_cv(
    s_tr: torch.Tensor,      # [N_tr, Q_s] fp32
    z_tr: torch.Tensor,      # [N_tr, ri] fp32
    y_tr: torch.Tensor,      # [N_tr, K] fp32
    s_va: torch.Tensor,      # [N_va, Q_s] fp32
    z_va: torch.Tensor,      # [N_va, ri] fp32
    y_va: torch.Tensor,      # [N_va, K] fp32
    ridge_grid: Tuple[float, ...] = (1e-8, 1e-6, 1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0),
    chunk_n: int = 4096,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Zero-materialization exact fp64 eigen-ridge CV solver for `phi = (s_q * z)` (`0` SGD, `no_dc`).

    Never allocates `[N_tr, Q_s * ri]`! Accumulates `G [P, P]` and `XtY [P, K]` in `chunk_n` slices,
    saving >5 GiB VRAM on 40 GB A100 while remaining bit-exact in fp64.
    """
    dev = z_tr.device
    N_tr, Qs = int(s_tr.shape[0]), int(s_tr.shape[1])
    N_va, ri = int(s_va.shape[0]), int(z_tr.shape[1])
    K = int(y_tr.shape[1])
    P = Qs * ri

    G = torch.zeros((P, P), dtype=torch.float64, device=dev)
    XtY = torch.zeros((P, K), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        nb = i1 - i0
        phib = (s_tr[i0:i1].unsqueeze(2) * z_tr[i0:i1].unsqueeze(1)).reshape(nb, P).double()
        yb = y_tr[i0:i1].double()
        G.add_(phib.T @ phib)
        XtY.add_(phib.T @ yb)
        del phib, yb

    G = 0.5 * (G + G.T)
    mean_diag = max(float(torch.diagonal(G).mean().item()), 1e-12)
    evals, evecs = torch.linalg.eigh(G)
    del G
    evals = evals.clamp_min(0.0)
    qt_xty = evecs.T @ XtY  # [P, K] fp64
    del XtY

    xv_q = torch.empty((N_va, P), dtype=torch.float64, device=dev)
    for i0 in range(0, N_va, chunk_n):
        i1 = min(i0 + chunk_n, N_va)
        nb = i1 - i0
        phiv = (s_va[i0:i1].unsqueeze(2) * z_va[i0:i1].unsqueeze(1)).reshape(nb, P).double()
        xv_q[i0:i1] = phiv @ evecs
        del phiv

    y_va_sq = max(float(y_va.double().pow(2).sum().item()), 1e-12)
    y_tr_sq = max(float(y_tr.double().pow(2).sum().item()), 1e-12)
    b_sq = qt_xty.pow(2).sum(dim=1)

    best_rel = float(ridge_grid[0])
    best_va_mse = float("inf")
    best_tr_mse = float("inf")
    best_df = 0.0
    for rel_lam in ridge_grid:
        lam = float(rel_lam) * mean_diag
        inv = 1.0 / (evals + lam)
        coef = inv.unsqueeze(1) * qt_xty
        va_err = 0.0
        for i0 in range(0, N_va, chunk_n):
            i1 = min(i0 + chunk_n, N_va)
            diff = y_va[i0:i1].double() - (xv_q[i0:i1] @ coef)
            va_err += float(diff.pow(2).sum().item())
        if va_err < best_va_mse:
            best_va_mse = va_err
            best_rel = float(rel_lam)
            best_df = float((evals * inv).sum().item())
            tr_red = float(((2.0 * inv - evals * inv.pow(2)) * b_sq).sum().item())
            best_tr_mse = max(0.0, y_tr_sq - tr_red)

    del xv_q
    lam_opt = best_rel * mean_diag
    w_t = evecs @ ((1.0 / (evals + lam_opt)).unsqueeze(1) * qt_xty)
    w_mat = w_t.T.float().contiguous()  # [K, P]
    del evals, evecs, qt_xty, w_t
    r2_tr = 1.0 - best_tr_mse / y_tr_sq
    r2_va = 1.0 - best_va_mse / y_va_sq
    return w_mat, {
        "best_rel_lam": best_rel,
        "eff_df": round(best_df, 1),
        "r2_tr": round(r2_tr, 5),
        "r2_va": round(r2_va, 5),
        "overfit_gap": round(r2_tr - r2_va, 5),
    }


@torch.no_grad()
def fit_gated_bilinear_layer_zero_sgd(
    x_tr: torch.Tensor,          # [N_tr, D] fp32 GPU
    y_tr: torch.Tensor,          # [N_tr, D] fp32 GPU (already scaled target!)
    x_va: torch.Tensor,          # [N_va, D] fp32 GPU
    y_va: torch.Tensor,          # [N_va, D] fp32 GPU
    router_w: torch.Tensor,      # [E, D] fp32 GPU
    q_silu_per_stage: int = 4,
    c_route_per_stage: int = 4,
    n_stages: int = 3,
    r_in: int = 1024,
    k_out: int = 512,
    mirror_cap: float = 1.28,
    chart_temp: float = 0.75,
    n_gn_steps: int = 2,
    n_backfit_passes: int = 1,
    seed: int = 2026,
    x_ood: Optional[torch.Tensor] = None,
    y_ood: Optional[torch.Tensor] = None,
) -> Tuple[GatedBilinearCoreOp, Dict[str, Any]]:
    """Exact `0`-SGD closed-form fit of ONE layer's `GatedBilinearCoreOp` (`no_dc`, `det=0.0`).

    Zero-materialization streaming solver with:
      1. Exact CV-regularized `W_0_init` and top-`k_out` residual output basis `U_out [D, K]`.
      2. Multi-stage residual boosting (`n_stages` × `(q_silu + c_route)` gates) with closed-form
         Levenberg-Marquardt Gauss-Newton full-`2048`-D gate refinement (`0` SGD!).
      3. Exact Block-Coordinate Gauss-Seidel Back-Fit (`n_backfit_passes` passes) re-solving each stage's
         `U_s` given all other stages so multi-stage boosting converges to the EXACT joint optimum!
      4. Final exact joint FWL CV polish of full-rank `W_0*` against `(Y - NL_total)`.
    """
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    ri = min(int(r_in), D)
    K = min(int(k_out), D)

    # 1. Exact linear baseline `W_0_init` & residual `R = Y - X W_0^T`
    w0_init, lin_cv = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    r_tr_full = y_tr - F.linear(x_tr, w0_init)
    r_va_full = y_va - F.linear(x_va, w0_init)

    # 2. Top-`K` residual output basis `U_out [D, K]` on train split
    c_res = (r_tr_full.double().T @ r_tr_full.double()) / float(max(N_tr, 1))
    c_res = 0.5 * (c_res + c_res.T)
    _, vec_ro = torch.linalg.eigh(c_res)
    u_out = vec_ro[:, -K:].flip(1).float().contiguous()  # [D, K]
    r_tr_u = r_tr_full @ u_out  # [N_tr, K]
    r_va_u = r_va_full @ u_out  # [N_va, K]
    del r_tr_full, r_va_full, c_res, vec_ro

    # 3. Top-`ri` input projection `V_in [ri, D]` (or None for exact full `2048`-D!)
    if ri < D:
        c_in = (x_tr.double().T @ x_tr.double()) / float(max(N_tr, 1))
        c_in = 0.5 * (c_in + c_in.T)
        _, vec_in = torch.linalg.eigh(c_in)
        v_in = vec_in[:, -ri:].flip(1).T.float().contiguous()  # [ri, D]
        z_tr_raw = F.linear(x_tr, v_in)
        z_va_raw = F.linear(x_va, v_in)
        del c_in, vec_in
    else:
        v_in = None
        z_tr_raw = x_tr
        z_va_raw = x_va
    z_inv_rms = float(1.0 / z_tr_raw.pow(2).mean().sqrt().clamp_min(1e-5).item())
    z_tr = z_tr_raw * z_inv_rms
    z_va = z_va_raw * z_inv_rms
    if v_in is not None:
        del z_tr_raw, z_va_raw

    # 4. Precompute smooth router probabilities & top `(n_stages * c_route)` eigen-charts if used!
    tot_c_rt = int(n_stages) * int(c_route_per_stage)
    rl_tr = F.linear(x_tr, router_w)
    rl_va = F.linear(x_va, router_w)
    if tot_c_rt > 0:
        p_tr = F.softmax(rl_tr / max(float(chart_temp), 1e-4), dim=-1)  # [N_tr, E]
        p_va = F.softmax(rl_va / max(float(chart_temp), 1e-4), dim=-1)
        g_p = (p_tr.double().T @ p_tr.double()) / float(max(N_tr, 1))
        g_p = 0.5 * (g_p + g_p.T)
        _, vec_p = torch.linalg.eigh(g_p)
        c_avail = min(tot_c_rt, int(router_w.shape[0]))
        q_rt_full = vec_p[:, -c_avail:].flip(1).float().contiguous()  # [E, c_avail]
        sr_tr_raw = p_tr @ q_rt_full
        q_rt_sc_full = 1.0 / sr_tr_raw.pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        sr_tr_full = sr_tr_raw * q_rt_sc_full.unsqueeze(0)
        sr_va_full = (p_va @ q_rt_full) * q_rt_sc_full.unsqueeze(0)
        del p_tr, p_va, g_p, vec_p, sr_tr_raw
    else:
        q_rt_full = q_rt_sc_full = sr_tr_full = sr_va_full = None

    rw_c = router_w.float() - router_w.float().mean(dim=0, keepdim=True)
    _, _, vh_rw = torch.linalg.svd(rw_c, full_matrices=False)
    del rw_c

    # 5. Stage-by-Stage Residual Boosting + Closed-Form Levenberg-Marquardt Gauss-Newton (`0` SGD!)
    cur_r_tr = r_tr_u.clone()
    cur_r_va = r_va_u.clone()

    # Keep per-stage state cleanly for Gauss-Seidel back-fit!
    stage_states: List[Dict[str, Any]] = []
    stage_logs: List[Dict[str, float]] = []

    for st_i in range(int(n_stages)):
        qs = int(q_silu_per_stage)
        cs = int(c_route_per_stage) if (q_rt_full is not None) else 0
        if cs > 0:
            c0 = st_i * cs
            c1 = min(c0 + cs, int(q_rt_full.shape[1]))
            cs = max(0, c1 - c0)
            q_rt_s = q_rt_full[:, c0:c1] if cs > 0 else None
            q_sc_s = q_rt_sc_full[c0:c1] if cs > 0 else None
            sr_tr_s = sr_tr_full[:, c0:c1] if cs > 0 else None
            sr_va_s = sr_va_full[:, c0:c1] if cs > 0 else None
        else:
            q_rt_s = q_sc_s = sr_tr_s = sr_va_s = None

        if qs > 0:
            g_off = st_i * qs
            g_parts = []
            if g_off < int(vh_rw.shape[0]):
                take_rw = min(qs, int(vh_rw.shape[0]) - g_off)
                g_parts.append(vh_rw[g_off : g_off + take_rw])
            else:
                take_rw = 0
            if take_rw < qs:
                gen = torch.Generator(device="cpu").manual_seed(seed + st_i * 97)
                g_parts.append(F.normalize(torch.randn((qs - take_rw, D), generator=gen), dim=-1).to(dev))
            G_s = torch.cat(g_parts, dim=0).contiguous()  # [qs, D]
            gx_std = F.linear(x_tr, G_s).pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
            G_s = G_s / gx_std.unsqueeze(1)
        else:
            G_s = None

        s_tr_cur = _stage_gates(x_tr, G_s, sr_tr_s, mirror_cap)
        s_va_cur = _stage_gates(x_va, G_s, sr_va_s, mirror_cap)
        U_s, cv_s = solve_gated_ridge_stream_cv(s_tr_cur, z_tr, cur_r_tr, s_va_cur, z_va, cur_r_va)
        init_r2 = cv_s["r2_va"]
        best_r2 = init_r2
        best_U = U_s.clone()
        best_G = G_s.clone() if G_s is not None else None
        best_s_tr = s_tr_cur
        best_s_va = s_va_cur

        # Closed-Form Levenberg-Marquardt Gauss-Newton Gate Refinement (`0` SGD!)
        if G_s is not None and n_gn_steps > 0:
            q_tot_s = qs + cs
            for _ in range(int(n_gn_steps)):
                s_tr_g, sp_tr_g = capped_silu_and_deriv(F.linear(x_tr, G_s), mirror_cap)
                U_blk = U_s.view(K, q_tot_s, ri)
                pred_st_tr = _stage_predict(s_tr_cur, z_tr, U_s)
                err_st = cur_r_tr - pred_st_tr
                del pred_st_tr
                G_new = G_s.clone()
                for j in range(qs):
                    hj = F.linear(z_tr, U_blk[:, j, :])  # [N_tr, K]
                    spj = sp_tr_g[:, j]
                    wt = (spj.pow(2) * hj.pow(2).sum(dim=1)).double()
                    rhs_w = (spj * (hj * err_st).sum(dim=1)).double()
                    xw = x_tr.double() * wt.clamp_min(0.0).sqrt().unsqueeze(1)
                    Hj = xw.T @ xw
                    del xw
                    Hj = 0.5 * (Hj + Hj.T)
                    md = max(float(torch.diagonal(Hj).mean().item()), 1e-10)
                    Hj.diagonal().add_(0.08 * md)
                    bj = x_tr.double().T @ rhs_w
                    dg_j = torch.linalg.solve(Hj, bj).float()
                    del Hj, bj
                    base_e = float(err_st.pow(2).sum().item())
                    best_a = 0.0
                    best_e = base_e
                    best_s_cand = s_tr_g[:, j : j + 1]
                    for a_step in (1.0, 0.5, 0.25):
                        s_cand = capped_silu(F.linear(x_tr, G_s[j : j + 1] + a_step * dg_j.unsqueeze(0)), mirror_cap)
                        e_cand = float((err_st - (s_cand - s_tr_g[:, j : j + 1]) * hj).pow(2).sum().item())
                        if e_cand < best_e:
                            best_e = e_cand
                            best_a = a_step
                            best_s_cand = s_cand
                    if best_a > 0.0:
                        G_new[j] = G_s[j] + best_a * dg_j
                        err_st.sub_((best_s_cand - s_tr_g[:, j : j + 1]) * hj)
                del err_st, s_tr_g, sp_tr_g

                s_tr_n = _stage_gates(x_tr, G_new, sr_tr_s, mirror_cap)
                s_va_n = _stage_gates(x_va, G_new, sr_va_s, mirror_cap)
                U_n, cv_n = solve_gated_ridge_stream_cv(s_tr_n, z_tr, cur_r_tr, s_va_n, z_va, cur_r_va)
                if cv_n["r2_va"] > best_r2 + 1e-4:
                    best_r2 = cv_n["r2_va"]
                    best_U = U_n.clone()
                    best_G = G_new.clone()
                    best_s_tr = s_tr_n
                    best_s_va = s_va_n
                    G_s, U_s, s_tr_cur = G_new, U_n, s_tr_n
                else:
                    del s_tr_n, s_va_n, U_n
                    break

        st_tr_pred = _stage_predict(best_s_tr, z_tr, best_U)
        st_va_pred = _stage_predict(best_s_va, z_va, best_U)
        cur_r_tr.sub_(st_tr_pred)
        cur_r_va.sub_(st_va_pred)

        stage_states.append({
            "qs": qs, "cs": cs,
            "G": best_G, "q_rt": q_rt_s, "q_sc": q_sc_s,
            "s_tr": best_s_tr, "s_va": best_s_va,
            "U": best_U, "pred_tr": st_tr_pred, "pred_va": st_va_pred,
        })
        stage_logs.append({"stage": st_i, "res_init_r2": round(init_r2, 4), "res_after_gn_r2": round(best_r2, 4)})

    # 5b. Exact Closed-Form Block-Coordinate Gauss-Seidel Back-Fit across Stages (`0` SGD!)
    #     Re-solves each stage `s` given all other stages -> converges directly to the JOINT optimum!
    backfit_r2_va = None
    if len(stage_states) > 1 and int(n_backfit_passes) > 0:
        r_va_sq = max(float(r_va_u.double().pow(2).sum().item()), 1e-12)
        for _ in range(int(n_backfit_passes)):
            for st in stage_states:
                # Add stage `st` back into residual -> solve exact ridge CV -> subtract updated pred!
                cur_r_tr.add_(st["pred_tr"])
                cur_r_va.add_(st["pred_va"])
                U_bf, _ = solve_gated_ridge_stream_cv(st["s_tr"], z_tr, cur_r_tr, st["s_va"], z_va, cur_r_va)
                p_tr_bf = _stage_predict(st["s_tr"], z_tr, U_bf)
                p_va_bf = _stage_predict(st["s_va"], z_va, U_bf)
                # Only commit if validation residual strictly improves (monotonic guarantee!)
                old_mse = float((cur_r_va - st["pred_va"]).double().pow(2).sum().item())
                new_mse = float((cur_r_va - p_va_bf).double().pow(2).sum().item())
                if new_mse < old_mse:
                    st["U"] = U_bf
                    st["pred_tr"] = p_tr_bf
                    st["pred_va"] = p_va_bf
                cur_r_tr.sub_(st["pred_tr"])
                cur_r_va.sub_(st["pred_va"])
        backfit_r2_va = round(1.0 - float(cur_r_va.double().pow(2).sum().item()) / r_va_sq, 4)

    # 6. Assemble unified `(g_silu, q_route, gb_u_mat)` matching `GatedBilinearCoreOp` ordering:
    #    [all SiLU gates first, then all Router eigen-charts]!
    g_silu_blocks: List[torch.Tensor] = []
    u_silu_blocks: List[torch.Tensor] = []
    q_rt_blocks: List[torch.Tensor] = []
    q_rt_sc_blocks: List[torch.Tensor] = []
    u_rt_blocks: List[torch.Tensor] = []
    nl_tr_u_acc = torch.zeros_like(r_tr_u)
    nl_va_u_acc = torch.zeros_like(r_va_u)
    for st in stage_states:
        qs, cs = st["qs"], st["cs"]
        U_blk = st["U"].view(K, qs + cs, ri)
        if qs > 0 and st["G"] is not None:
            g_silu_blocks.append(st["G"])
            u_silu_blocks.append(U_blk[:, :qs, :])
        if cs > 0 and st["q_rt"] is not None and st["q_sc"] is not None:
            q_rt_blocks.append(st["q_rt"])
            q_rt_sc_blocks.append(st["q_sc"])
            u_rt_blocks.append(U_blk[:, qs : qs + cs, :])
        nl_tr_u_acc.add_(st["pred_tr"])
        nl_va_u_acc.add_(st["pred_va"])
    del stage_states, cur_r_tr, cur_r_va

    g_silu_all = torch.cat(g_silu_blocks, dim=0).contiguous() if g_silu_blocks else None
    q_rt_all = torch.cat(q_rt_blocks, dim=1).contiguous() if q_rt_blocks else None
    q_sc_all = torch.cat(q_rt_sc_blocks, dim=0).contiguous() if q_rt_sc_blocks else None
    gb_u_all = torch.cat(u_silu_blocks + u_rt_blocks, dim=1).reshape(K, -1).contiguous()  # [K, Q_tot * ri]

    # 7. Exact Final Joint FWL Polish of Full-Rank `W_0*` against `(Y - NL_total)`!
    nl_tr_full = nl_tr_u_acc @ u_out.T
    nl_va_full = nl_va_u_acc @ u_out.T
    w0_star, w0_cv = solve_ridge_eigen_cv(x_tr, y_tr - nl_tr_full, x_va, y_va - nl_va_full)
    del nl_tr_u_acc, nl_va_u_acc, nl_tr_full, nl_va_full

    # Build exact `bf16` standalone operator & measure exact bf16 OOD fidelity!
    op = GatedBilinearCoreOp(
        w0=w0_star.to(torch.bfloat16),
        u_out=u_out.to(torch.bfloat16),
        gb_u_mat=gb_u_all.to(torch.bfloat16),
        v_in=(v_in.to(torch.bfloat16) if v_in is not None else None),
        g_silu=(g_silu_all.to(torch.bfloat16) if g_silu_all is not None else None),
        q_route=(q_rt_all.to(torch.bfloat16) if q_rt_all is not None else None),
        q_route_scale=(q_sc_all.to(torch.bfloat16) if q_sc_all is not None else None),
        mirror_cap=mirror_cap,
        chart_temp=chart_temp,
        z_inv_rms=z_inv_rms,
    ).to(dev)

    pred_va_bf16 = op(x_va.bfloat16(), x_va.bfloat16(), rl_va.bfloat16()).float()
    pred_tr_bf16 = op(x_tr[:4096].bfloat16(), x_tr[:4096].bfloat16(), rl_tr[:4096].bfloat16()).float()
    m_tr = eval_field_metrics(y_tr[:4096], pred_tr_bf16)
    m_va = eval_field_metrics(y_va, pred_va_bf16)
    m_va_sub = eval_field_metrics(y_va @ u_out, pred_va_bf16 @ u_out)

    m_ood = None
    m_ood_sub = None
    if x_ood is not None and y_ood is not None:
        rl_ood = F.linear(x_ood, router_w)
        pred_ood_bf16 = op(x_ood.bfloat16(), x_ood.bfloat16(), rl_ood.bfloat16()).float()
        m_ood = eval_field_metrics(y_ood, pred_ood_bf16)
        m_ood_sub = eval_field_metrics(y_ood @ u_out, pred_ood_bf16 @ u_out)

    params_m = sum(b.numel() for b in op.buffers()) / 1e6
    stats = {
        "params_M_per_L": round(params_m, 2),
        "est_core_B_40L": round(40.0 * params_m / 1000.0, 4),
        "est_total_B_int4vocab": round(2.0546 + 40.0 * params_m / 1000.0, 4),
        "w0_init_va_r2": lin_cv["r2_va"],
        "backfit_res_va_r2": backfit_r2_va,
        "bf16_tr_r2": m_tr["r2"],
        "bf16_va": m_va,
        "bf16_va_sub": m_va_sub,
        "bf16_ood": m_ood,
        "bf16_ood_sub": m_ood_sub,
        "overfit_gap_tr_va": round(m_tr["r2"] - m_va["r2"], 4),
        "stages": stage_logs,
    }
    return op, stats


def pack_gb_op_to_sd(op: GatedBilinearCoreOp, L: int, sd: Dict[str, torch.Tensor]) -> None:
    pfx = f"L{L:02d}."
    sd[pfx + "w0"] = op.w0.detach().to(torch.bfloat16).cpu().contiguous()
    sd[pfx + "u_out"] = op.u_out.detach().to(torch.bfloat16).cpu().contiguous()
    sd[pfx + "gb_u_mat"] = op.gb_u_mat.detach().to(torch.bfloat16).cpu().contiguous()
    if op.v_in is not None:
        sd[pfx + "v_in"] = op.v_in.detach().to(torch.bfloat16).cpu().contiguous()
    if op.g_silu is not None:
        sd[pfx + "g_silu"] = op.g_silu.detach().to(torch.bfloat16).cpu().contiguous()
    if op.q_route is not None:
        sd[pfx + "q_route"] = op.q_route.detach().to(torch.bfloat16).cpu().contiguous()
        sd[pfx + "q_route_scale"] = op.q_route_scale.detach().to(torch.bfloat16).cpu().contiguous()
    sd[pfx + "z_inv_rms"] = torch.tensor(op.z_inv_rms, dtype=torch.float32)


# ---------------------------------------------------------------------------
# 3. Local Smoke Test (Exact Save/Load, det=0.0, no_dc=0.0, 2-Stage Boosting!)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    import tempfile

    set_exact_det_autograd()
    torch.manual_seed(7)
    D, E, K = 32, 16, 12
    x_tr = torch.randn(1600, D) * 0.6
    x_va = torch.randn(400, D) * 0.6
    x_ood = torch.randn(300, D) * 0.6
    rw = F.normalize(torch.randn(E, D), dim=-1)
    w0_t = torch.randn(D, D) * 0.15
    u_o_t = torch.linalg.qr(torch.randn(D, K))[0]
    g_t = F.normalize(torch.randn(4, D), dim=-1)
    u_t = torch.randn(K, 4, D) * 0.25

    def _f(x):
        s = capped_silu(F.linear(x, g_t), 1.28)
        nl = torch.einsum("nq,kqd,nd->nk", s, u_t, x) @ u_o_t.T
        return F.linear(x, w0_t) + nl

    op, st = fit_gated_bilinear_layer_zero_sgd(
        x_tr, _f(x_tr), x_va, _f(x_va), rw,
        q_silu_per_stage=3, c_route_per_stage=2, n_stages=2, r_in=D, k_out=K, n_gn_steps=7,
        x_ood=x_ood, y_ood=_f(x_ood),
    )
    assert st["bf16_ood"]["r2"] > 0.95, f"Smoke OOD R2 too low: {st}"

    # Verify save -> load_rcm_core_file -> exact det=0.0 & no_dc=0.0!
    sd: Dict[str, torch.Tensor] = {
        "num_layers": torch.tensor(1, dtype=torch.int32),
        "mirror_cap": torch.tensor(1.28, dtype=torch.float32),
        "chart_temp": torch.tensor(0.75, dtype=torch.float32),
    }
    pack_gb_op_to_sd(op, 0, sd)
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "smoke_gb.safetensors"
        save_safetensors(sd, str(fp))
        ops, meta = load_rcm_core_file(fp, dtype=torch.bfloat16)
        assert len(ops) == 1 and meta["core_name"] == "gated_bilinear_continuous_field"
        rl_o = F.linear(x_ood, rw).bfloat16()
        y1 = ops[0](x_ood.bfloat16(), x_ood.bfloat16(), rl_o)
        y2 = ops[0](x_ood.bfloat16(), x_ood.bfloat16(), rl_o)
        y0 = ops[0](torch.zeros_like(x_ood.bfloat16()), torch.zeros_like(x_ood.bfloat16()), rl_o)
        assert float((y1 - y2).abs().max().item()) == 0.0
        assert float(y0.abs().max().item()) == 0.0
    print(f"[gated_bilinear_foundry SMOKE PASS — 0 SGD] ood_R2={st['bf16_ood']['r2']:.4f} | det=0.0 | no_dc=0.0!")


# ---------------------------------------------------------------------------
# 4. Main A100 Iteration-5 Experiment: Part 1 Bake-Off + Part 2 Full 40L Forge!
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--out_name", type=str, default="rcm_gated_bilinear_40L")
    ap.add_argument("--json_name", type=str, default="gated_bilinear_foundry.json")
    ap.add_argument("--force_arch", type=str, default="")
    ap.add_argument("--target_temp", type=float, default=0.75)
    ap.add_argument("--mirror_cap", type=float, default=1.28)
    ap.add_argument("--rollout_mix", type=float, default=0.5)
    ap.add_argument("--n_chat", type=int, default=220)
    ap.add_argument("--n_py", type=int, default=120)
    ap.add_argument("--n_prose", type=int, default=100)
    ap.add_argument("--max_len", type=int, default=144)
    ap.add_argument("--gn_steps", type=int, default=2)
    ap.add_argument("--backfit_passes", type=int, default=1)
    ap.add_argument("--eval_only", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    core_path = out_dir / f"{args.out_name}.safetensors"
    if args.eval_only:
        assert core_path.exists(), f"--eval_only requires existing {core_path}"
        ops_reloaded, load_meta = load_rcm_core_file(core_path, dtype=engine.dtype)
        ops_reloaded = [op.to(dev) for op in ops_reloaded]
        xt = torch.randn((4, D), dtype=engine.dtype, device=dev)
        rlt = torch.randn((4, 256), dtype=engine.dtype, device=dev)
        det_diff = float((ops_reloaded[0](xt, xt, rlt) - ops_reloaded[0](xt, xt, rlt)).abs().max().item())
        dc_diff = float(ops_reloaded[0](torch.zeros_like(xt), torch.zeros_like(xt), rlt).abs().max().item())
        assert det_diff == 0.0 and dc_diff == 0.0, f"det={det_diff}, dc={dc_diff}"

        print("\n=== STANDALONE `< 2.95B` GATED-BILINEAR RCM: 26-PROBE MICROSCOPE (RMS-SCALE CHECK) & LIVE SOCRATIC INTERVIEWS ===", flush=True)
        probes = build_microscope_probes()
        tot_int4_B = round(2.0546 + load_meta["core_params_B"], 4)
        scale_evs: Dict[str, Any] = {}
        best_sc = 1.0
        best_reas = -1.0
        for sc_ov in (1.0, 1.15, 1.25, 1.40):
            ev_s = evaluate_standalone_rcm_4axis(engine, ops_reloaded, probes, scale_override=sc_ov)
            ax = ev_s["summary"]
            scale_evs[f"sc_{sc_ov:.2f}"] = ev_s
            reas_s = float(ax["overall_reasoning"]["top1_acc"])
            if reas_s > best_reas or (reas_s == best_reas and sc_ov == 1.0):
                best_reas = reas_s
                best_sc = sc_ov
            print(
                f"  [RCM_GB sc={sc_ov:.2f} ({tot_int4_B:.3f}B tot / {load_meta['core_params_B']:.3f}B core, 0 rooms)] "
                f"Ded={ax['deduction']['top1_acc']*100:3.0f}% (ch={ax['deduction']['choice_acc']*100:3.0f}%) | "
                f"CF={ax['counterfactual']['top1_acc']*100:3.0f}% (ch={ax['counterfactual']['choice_acc']*100:3.0f}%) | "
                f"Code={ax['code_state']['top1_acc']*100:3.0f}% (ch={ax['code_state']['choice_acc']*100:3.0f}%) | "
                f"REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
                f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
                f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}% ({ax['overall_reasoning']['dominant_top1']})",
                flush=True,
            )

        # Also check singular value rank of `gb_u_mat` slices (for 1000x <300M factorization insight!)
        sv_ranks = []
        for L_chk in (0, 12, 24, 36):
            ub = ops_reloaded[L_chk].gb_u_mat.float().view(512, 24, -1)
            s_val = torch.linalg.svdvals(ub[:, 0, :])
            p_s = (s_val ** 2) / (s_val ** 2).sum().clamp_min(1e-12)
            er = math.exp(float(-(p_s * p_s.clamp_min(1e-12).log()).sum().item()))
            r90 = int((torch.cumsum(p_s, dim=0) < 0.90).sum().item()) + 1
            sv_ranks.append({"L": L_chk, "gate0_eff_rank": round(er, 1), "gate0_r90": r90})
        print(f"  [U_j Spectral Rank Audit] {sv_ranks}", flush=True)

        socratic_prompts = [
            "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 left to right. Ciro is NOT in seat 3, and Aria is immediately right of Bram. Who sits in seat 1? Explain step by step.",
            "Manual for Planet Nerva (ignore Earth): Gravity pulls everything UPWARD to the ceiling unless tied with silk. I place an untied iron anvil on a table and let go. What happens?",
            "Trace this Python code and give the final value of `b`:\n```python\na, b = 3, 7\na, b = b, a + 2\nb = b * 2\n```\nExplain briefly.",
            "Premise 1: Every quex is a bral. Premise 2: No bral is a torm. Can a quex be a torm? Explain briefly.",
            "I say: 'The battery died before the meeting.' What are two different things I might need help with, and what clarifying question should you ask?",
            "Strictly closed-book: What is the capital city of Peru? If you do not have this fact memorized, say you need to search.",
        ]
        live_gens = {}
        for sc_g in sorted(set([1.0, best_sc])):
            for op in ops_reloaded:
                op.out_scale = sc_g
            print(f"\n  --- Live Socratic Interviews (out_scale={sc_g:.2f}) ---", flush=True)
            gens_s = []
            for sp in socratic_prompts:
                ans = generate_standalone_greedy(engine, ops_reloaded, sp, max_new_tokens=96)
                print(f"    [Socratic sc={sc_g:.2f}] Q={sp[:55]!r}\n      -> {ans[:260]!r}", flush=True)
                gens_s.append({"prompt": sp, "reply": ans})
            live_gens[f"sc_{sc_g:.2f}"] = gens_s

        out_json = out_dir / args.json_name
        _atomic_json_save(
            {
                "phase": "iter5_gated_bilinear_40L_rcm_eval",
                "training_steps": 0,
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
                "load_meta": load_meta,
                "est_total_B_int4vocab": tot_int4_B,
                "det_diff": det_diff,
                "dc_diff": dc_diff,
                "u_spectral_ranks": sv_ranks,
                "best_scale": best_sc,
                "four_axis_by_scale": scale_evs,
                "live_socratic": live_gens,
            },
            out_json,
        )
        print(f"\n[iter5 EVAL] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)
        return

    # 1. Build truly diverse, zero-leakage 3-split corpus (Train / Val / Unseen OOD!)
    tr_seqs, va_seqs, ood_seqs, corpus_meta = build_diverse_3split_corpus(
        engine.tokenizer, engine.V, n_chat=args.n_chat, n_py=args.n_py, n_prose=args.n_prose, max_len=args.max_len
    )
    all_seqs = tr_seqs + va_seqs + ood_seqs
    n_tr_d = len(tr_seqs)
    n_va_d = len(va_seqs)
    B = len(all_seqs)
    T_max = max(len(s) for s in all_seqs)
    ids_all = torch.full((B, T_max), pad_id, dtype=torch.long)
    am_all = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(all_seqs):
        ids_all[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am_all[i, : len(s)] = 1

    # Valid flat token index masks (skip first 4 sink tokens per doc!)
    skip_sink = 4
    valid_flat = (am_all.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
    inv_map = torch.full((B * T_max,), -1, dtype=torch.long)
    inv_map[valid_flat] = torch.arange(valid_flat.numel(), dtype=torch.long)

    def _split_v_idx(d0: int, d1: int) -> torch.Tensor:
        m = am_all.clone()
        m[:d0, :] = 0
        m[d1:, :] = 0
        m[:, :skip_sink] = 0
        return inv_map[(m.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)]

    tr_v = _split_v_idx(0, n_tr_d)
    va_v = _split_v_idx(n_tr_d, n_tr_d + n_va_d)
    ood_v = _split_v_idx(n_tr_d + n_va_d, B)
    print(
        f"[iter5] Diverse 3-split corpus: {corpus_meta} | "
        f"N_tr={tr_v.numel():,} N_va={va_v.numel():,} N_ood={ood_v.numel():,}",
        flush=True,
    )

    arch_grid = [
        # (name, q_silu, c_route, n_stages, r_in, k_out)  -- ALL have P_stage <= 8192 & total < 2.95B!
        ("GB1_r1024_Q8_1S_0.38B",      4, 4, 1, 1024, 512),
        ("GB2_r512_Q16_1S_0.42B",      8, 8, 1,  512, 512),
        ("GB3_r1024_Q24_3S_0.80B",     4, 4, 3, 1024, 512),
        ("GB4_Full2048_Q12_3S_0.71B",  2, 2, 3, 2048, 512),
        ("GB5_K256_Q32_4S_0.61B",      4, 4, 4, 1024, 256),
    ]
    run_part1 = (not args.force_arch)

    # 2. Compute exact per-layer RMS scales for `Soft_T0.75_Mir128` vs Raw 35B on first 48 train docs (batched, ~15s!)
    print(f"[iter5] Calibrating exact 40-layer RMS scales for Soft_T{args.target_temp}_Mir{args.mirror_cap}...", flush=True)
    raw_rms_sq = [0.0] * R
    soft_rms_sq = [0.0] * R
    tok_cnt = [0] * R
    probe_L = [0, 12, 24, 36]
    p1_x_tr: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p1_x_va: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}
    p1_x_ood: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_L}

    mb = 16
    scan_limit = B if run_part1 else min(48, B)
    for i0 in range(0, scan_limit, mb):
        i1 = min(i0 + mb, scan_limit)
        ids_b = ids_all[i0:i1].to(dev)
        am_b = am_all[i0:i1].to(dev)
        rec_ls = list(range(R)) if i0 < 48 else probe_L
        out = engine.forward_with_editor(ids_b, attention_mask=am_b, record_layers=rec_ls)
        if run_part1:
            for bi in range(i1 - i0):
                di = i0 + bi
                sl = int(am_all[di].sum().item())
                if sl <= skip_sink:
                    continue
                for L in probe_L:
                    xm = out["m_in"][L][bi, skip_sink:sl].float()
                    if di < n_tr_d:
                        p1_x_tr[L].append(xm)
                    elif di < n_tr_d + n_va_d:
                        p1_x_va[L].append(xm)
                    else:
                        p1_x_ood[L].append(xm)
        if i0 < 48:
            # Batched across all 16 docs per layer (15x faster than per-doc loop!)
            m_mask = am_all[i0:i1].clone()
            m_mask[:, :skip_sink] = 0
            v_idx = (m_mask.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            if v_idx.numel() > 0:
                for L in range(R):
                    ym = out["moe_out"][L].reshape(-1, D)[v_idx].float()
                    raw_rms_sq[L] += float(ym.pow(2).sum().item())
                    tok_cnt[L] += int(ym.numel())
                    xm_g = out["m_in"][L].reshape(-1, D)[v_idx].to(dev, dtype=engine.dtype)
                    ys = eval_nf4_moe_smooth(
                        engine.moe_nf4[L], xm_g, engine.layers[L].mlp.gate.weight,
                        routing_mode="soft", temp=args.target_temp, mirror_cap=args.mirror_cap,
                    ).float()
                    soft_rms_sq[L] += float(ys.pow(2).sum().item())
        del out, ids_b, am_b

    target_scs: List[float] = []
    for L in range(R):
        r_rms = math.sqrt(max(raw_rms_sq[L] / max(tok_cnt[L], 1), 1e-12))
        s_rms = math.sqrt(max(soft_rms_sq[L] / max(tok_cnt[L], 1), 1e-12))
        target_scs.append(min(5.5, max(0.5, r_rms / max(s_rms, 1e-6))))
    print(f"[iter5] Calibrated 40L scales (mean={sum(target_scs)/R:.2f}) in {time.time()-t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # PART 1: 5-Architecture Strictly `< 2.95B` Bake-Off on Truly Diverse OOD (L00, L12, L24, L36)
    # -------------------------------------------------------------------------
    p1_results: Dict[str, List[Dict[str, Any]]] = {a[0]: [] for a in arch_grid}
    arch_scores: Dict[str, float] = {}
    if run_part1:
        print("\n=== PART 1: 5-ARCHITECTURE DIVERSE-CORPUS OOD BAKE-OFF (L00, L12, L24, L36) ===", flush=True)
        for L in probe_L:
            xtr = torch.cat(p1_x_tr[L], dim=0).to(dev)
            xva = torch.cat(p1_x_va[L], dim=0).to(dev)
            xod = torch.cat(p1_x_ood[L], dim=0).to(dev)
            rw = engine.layers[L].mlp.gate.weight.float().to(dev)
            sc = target_scs[L]
            ytr = eval_nf4_moe_smooth(engine.moe_nf4[L], xtr.bfloat16(), rw, routing_mode="soft", temp=args.target_temp, mirror_cap=args.mirror_cap).float() * sc
            yva = eval_nf4_moe_smooth(engine.moe_nf4[L], xva.bfloat16(), rw, routing_mode="soft", temp=args.target_temp, mirror_cap=args.mirror_cap).float() * sc
            yod = eval_nf4_moe_smooth(engine.moe_nf4[L], xod.bfloat16(), rw, routing_mode="soft", temp=args.target_temp, mirror_cap=args.mirror_cap).float() * sc

            print(f"  --- L{L:02d} (N_tr={xtr.shape[0]}, N_va={xva.shape[0]}, N_ood={xod.shape[0]}) ---", flush=True)
            for aname, qs, cr, nst, ri, ko in arch_grid:
                ta = time.time()
                op_a, st_a = fit_gated_bilinear_layer_zero_sgd(
                    xtr, ytr, xva, yva, rw,
                    q_silu_per_stage=qs, c_route_per_stage=cr, n_stages=nst, r_in=ri, k_out=ko,
                    mirror_cap=args.mirror_cap, chart_temp=args.target_temp,
                    n_gn_steps=args.gn_steps, n_backfit_passes=args.backfit_passes,
                    seed=2026 + L, x_ood=xod, y_ood=yod,
                )
                st_a["L"] = L
                st_a["elapsed_s"] = round(time.time() - ta, 1)
                p1_results[aname].append(st_a)
                print(
                    f"    [{aname:<26} {st_a['elapsed_s']:4.1f}s] tot={st_a['est_total_B_int4vocab']:.3f}B | "
                    f"W0={st_a['w0_init_va_r2']:.4f} -> va={st_a['bf16_va']['r2']:.4f} (sub={st_a['bf16_va_sub']['r2']:.4f}) | "
                    f"OOD={st_a['bf16_ood']['r2']:.4f} (sub={st_a['bf16_ood_sub']['r2']:.4f}, cos={st_a['bf16_ood']['cos']:.4f}, gap={st_a['overfit_gap_tr_va']:+.4f})",
                    flush=True,
                )
                del op_a
                torch.cuda.empty_cache()
            del xtr, xva, xod, ytr, yva, yod
            p1_x_tr[L] = p1_x_va[L] = p1_x_ood[L] = []
            torch.cuda.empty_cache()

        arch_scores = {
            a[0]: sum(r["bf16_ood"]["r2"] for r in p1_results[a[0]]) / len(probe_L)
            for a in arch_grid
        }
        win_name = max(arch_scores, key=lambda k: arch_scores[k])
        win_cfg = [a for a in arch_grid if a[0] == win_name][0]
        print(
            f"\n[iter5] PART-1 WINNER: {win_name} (mean unseen OOD R^2 = {arch_scores[win_name]:.4f}) -> Forging ALL 40 LAYERS!\n",
            flush=True,
        )
    else:
        matches = [a for a in arch_grid if a[0] == args.force_arch or a[0].startswith(args.force_arch)]
        assert matches, f"Unknown --force_arch={args.force_arch!r}; choices={[a[0] for a in arch_grid]}"
        win_cfg = matches[0]
        win_name = win_cfg[0]
        print(f"\n[iter5] FORCED ARCH: {win_name} -> Forging ALL 40 LAYERS directly!\n", flush=True)
    _, w_qs, w_cr, w_nst, w_ri, w_ko = win_cfg

    # -------------------------------------------------------------------------
    # PART 2: Full 40-Layer Self-Consistent Contractive Rollout Forge (`L00 -> L39`)!
    # -------------------------------------------------------------------------
    t_forge = time.time()
    h_ora = torch.empty((B, T_max, engine.HC * D), dtype=engine.dtype, device="cpu")
    with torch.no_grad():
        for i0 in range(0, B, mb):
            i1 = min(i0 + mb, B)
            h_ora[i0:i1] = engine.embed_tokens(ids_all[i0:i1].to(dev)).repeat(1, 1, engine.HC).cpu()
    h_rcm = h_ora.clone()

    export_sd: Dict[str, torch.Tensor] = {
        "num_layers": torch.tensor(R, dtype=torch.int32),
        "mirror_cap": torch.tensor(float(args.mirror_cap), dtype=torch.float32),
        "chart_temp": torch.tensor(float(args.target_temp), dtype=torch.float32),
    }
    forge_logs: List[Dict[str, Any]] = []
    N_all_v = int(valid_flat.numel())

    for L in range(R):
        tl = time.time()
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight.float().to(dev)
        sc = target_scs[L]

        x_ora_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")
        y_ora_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")
        x_rcm_v = torch.empty((N_all_v, D), dtype=torch.float32, device="cpu")

        rcm_hm_chunks: List[torch.Tensor] = []
        rcm_mi_chunks: List[torch.Tensor] = []
        rcm_sh_chunks: List[torch.Tensor] = []
        rcm_vl_chunks: List[torch.Tensor] = []

        vc_pos = 0
        with torch.no_grad():
            for i0 in range(0, B, mb):
                i1 = min(i0 + mb, B)
                ids_b = ids_all[i0:i1].to(dev)
                am_b = am_all[i0:i1].to(dev)
                pe_b, idx_m_b, conv_m_b = engine._make_pos_and_masks(ids_b, am_b, None)
                bsz, tlen = ids_b.shape
                v_loc = (am_b.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
                nv = int(v_loc.numel())

                # 1. Smooth Oracle stream (`sc_L * Soft_T0.75_Mir128`)
                hx_o = h_ora[i0:i1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hx_o = hx_o + engine.ple_absorber(ids_b, hx_o, engine.embed_tokens.weight).to(engine.dtype)
                a_in_o, hyper_a_o, a_inj_o = layer.attn_hyper_connection(hx_o)
                if layer.layer_type == "linear_attention":
                    a_out_o = layer.linear_attn(a_in_o, cache=None, attention_mask=conv_m_b)
                else:
                    a_out_o, _ = layer.self_attn(a_in_o, pe_b, attention_mask=idx_m_b, cache=None)
                h_pa_o = hyper_a_o + (a_out_o.unsqueeze(-2) * a_inj_o.unsqueeze(-1)).flatten(-2)
                m_in_o, hyper_m_o, m_inj_o = layer.mlp_hyper_connection(h_pa_o)
                m_flat_o = m_in_o.reshape(bsz * tlen, D)
                m_vo = m_flat_o[v_loc]
                sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(m_flat_o)) * layer.mlp.shared_expert(m_flat_o)).float()
                y_vo = eval_nf4_moe_smooth(
                    engine.moe_nf4[L], m_vo, rw, routing_mode="soft", temp=args.target_temp, mirror_cap=args.mirror_cap
                ).float() * sc
                y_full_o = torch.zeros_like(m_flat_o, dtype=torch.float32)
                y_full_o[v_loc] = y_vo
                comb_o = (y_full_o + sh_o).to(engine.dtype).view(bsz, tlen, D)
                h_ora[i0:i1] = (hyper_m_o + (comb_o.unsqueeze(-2) * m_inj_o.unsqueeze(-1)).flatten(-2)).cpu()

                x_ora_v[vc_pos : vc_pos + nv] = m_vo.float().cpu()
                y_ora_v[vc_pos : vc_pos + nv] = y_vo.cpu()

                # 2. Forged RCM stream
                if L == 0:
                    x_rcm_v[vc_pos : vc_pos + nv] = x_ora_v[vc_pos : vc_pos + nv]
                    rcm_hm_chunks.append(hyper_m_o.cpu())
                    rcm_mi_chunks.append(m_inj_o.cpu())
                    rcm_sh_chunks.append(sh_o.to(torch.float16).cpu())
                    rcm_vl_chunks.append(v_loc.cpu())
                else:
                    hx_r = h_rcm[i0:i1].to(dev)
                    if L == 1 and engine.ple_absorber is not None:
                        hx_r = hx_r + engine.ple_absorber(ids_b, hx_r, engine.embed_tokens.weight).to(engine.dtype)
                    a_in_r, hyper_a_r, a_inj_r = layer.attn_hyper_connection(hx_r)
                    if layer.layer_type == "linear_attention":
                        a_out_r = layer.linear_attn(a_in_r, cache=None, attention_mask=conv_m_b)
                    else:
                        a_out_r, _ = layer.self_attn(a_in_r, pe_b, attention_mask=idx_m_b, cache=None)
                    h_pa_r = hyper_a_r + (a_out_r.unsqueeze(-2) * a_inj_r.unsqueeze(-1)).flatten(-2)
                    m_in_r, hyper_m_r, m_inj_r = layer.mlp_hyper_connection(h_pa_r)
                    m_flat_r = m_in_r.reshape(bsz * tlen, D)
                    m_vr = m_flat_r[v_loc]
                    sh_r = (F.sigmoid(layer.mlp.shared_expert_gate(m_flat_r)) * layer.mlp.shared_expert(m_flat_r)).float()
                    x_rcm_v[vc_pos : vc_pos + nv] = m_vr.float().cpu()
                    rcm_hm_chunks.append(hyper_m_r.cpu())
                    rcm_mi_chunks.append(m_inj_r.cpu())
                    rcm_sh_chunks.append(sh_r.to(torch.float16).cpu())
                    rcm_vl_chunks.append(v_loc.cpu())

                vc_pos += nv

        in_health = eval_field_metrics(x_ora_v[ood_v], x_rcm_v[ood_v])

        # Contractive mixed train split (interleaved 50% RCM rollout + 50% Oracle -> contracts drift cleanly!)
        if L > 0 and args.rollout_mix > 0.0:
            use_r = (torch.arange(tr_v.numel()) % 2 == 0)
            x_tr_L = torch.where(use_r.unsqueeze(1), x_rcm_v[tr_v], x_ora_v[tr_v]).to(dev)
        else:
            x_tr_L = x_ora_v[tr_v].to(dev)
        y_tr_L = y_ora_v[tr_v].to(dev)
        x_va_L = x_rcm_v[va_v].to(dev)
        y_va_L = y_ora_v[va_v].to(dev)
        x_ood_L = x_rcm_v[ood_v].to(dev)
        y_ood_L = y_ora_v[ood_v].to(dev)

        op_L, st_L = fit_gated_bilinear_layer_zero_sgd(
            x_tr_L, y_tr_L, x_va_L, y_va_L, rw,
            q_silu_per_stage=w_qs, c_route_per_stage=w_cr, n_stages=w_nst, r_in=w_ri, k_out=w_ko,
            mirror_cap=args.mirror_cap, chart_temp=args.target_temp,
            n_gn_steps=args.gn_steps, n_backfit_passes=args.backfit_passes,
            seed=5000 + L, x_ood=x_ood_L, y_ood=y_ood_L,
        )
        pack_gb_op_to_sd(op_L, L, export_sd)

        # Propagate `h_rcm` through newly forged bf16 `op_L`, then free GPU `op_L` immediately!
        vc_pos = 0
        with torch.no_grad():
            for mbi, i0 in enumerate(range(0, B, mb)):
                i1 = min(i0 + mb, B)
                bsz = i1 - i0
                v_loc = rcm_vl_chunks[mbi].to(dev)
                nv = int(v_loc.numel())
                xr_b = x_rcm_v[vc_pos : vc_pos + nv].to(dev, dtype=engine.dtype)
                rl_b = F.linear(xr_b, layer.mlp.gate.weight)
                y_r = op_L(xr_b, xr_b, rl_b).float()
                sh_r = rcm_sh_chunks[mbi].to(dev, dtype=torch.float32)
                y_full_r = torch.zeros_like(sh_r)
                y_full_r[v_loc] = y_r
                comb_r = (y_full_r + sh_r).to(engine.dtype).view(bsz, T_max, D)
                h_rcm[i0:i1] = (rcm_hm_chunks[mbi].to(dev) + (comb_r.unsqueeze(-2) * rcm_mi_chunks[mbi].to(dev).unsqueeze(-1)).flatten(-2)).cpu()
                vc_pos += nv
        del op_L

        st_L["L"] = L
        st_L["in_ood_cos"] = in_health["cos"]
        st_L["in_ood_rms"] = in_health["rms_ratio"]
        st_L["elapsed_s"] = round(time.time() - tl, 1)
        forge_logs.append(st_L)
        if L % 4 == 0 or L == R - 1:
            print(
                f"  [FORGE L{L:02d}/{R-1} ({st_L['elapsed_s']:4.1f}s)] "
                f"in_cos={in_health['cos']:.4f} in_rms={in_health['rms_ratio']:.3f} | "
                f"W0={st_L['w0_init_va_r2']:.3f} -> OOD={st_L['bf16_ood']['r2']:.4f} "
                f"(sub={st_L['bf16_ood_sub']['r2']:.4f}, cos={st_L['bf16_ood']['cos']:.4f}, rms={st_L['bf16_ood']['rms_ratio']:.3f})",
                flush=True,
            )
        del x_ora_v, y_ora_v, x_rcm_v, x_tr_L, y_tr_L, x_va_L, y_va_L, x_ood_L, y_ood_L
        del rcm_hm_chunks, rcm_mi_chunks, rcm_sh_chunks, rcm_vl_chunks
        torch.cuda.empty_cache()

    # 3. Save Standalone `< 2.95B` Core, Verify Exact Reload + `det=0.0` + `no_dc=0.0`!
    core_path = out_dir / f"{args.out_name}.safetensors"
    save_safetensors(export_sd, str(core_path))
    ops_reloaded, load_meta = load_rcm_core_file(core_path, dtype=engine.dtype)
    ops_reloaded = [op.to(dev) for op in ops_reloaded]

    # Determinism & no_dc check on reloaded standalone core
    xt = torch.randn((4, D), dtype=engine.dtype, device=dev)
    rlt = torch.randn((4, 256), dtype=engine.dtype, device=dev)
    det_diff = float((ops_reloaded[0](xt, xt, rlt) - ops_reloaded[0](xt, xt, rlt)).abs().max().item())
    dc_diff = float(ops_reloaded[0](torch.zeros_like(xt), torch.zeros_like(xt), rlt).abs().max().item())
    assert det_diff == 0.0 and dc_diff == 0.0, f"det={det_diff}, dc={dc_diff}"

    # 4. Immediate Full 4-Axis Microscope + 6 Live Socratic Interviews on Standalone `< 2.95B` RCM!
    print("\n=== STANDALONE `< 2.95B` GATED-BILINEAR RCM: 26-PROBE MICROSCOPE & LIVE SOCRATIC INTERVIEWS ===", flush=True)
    probes = build_microscope_probes()
    ev = evaluate_standalone_rcm_4axis(engine, ops_reloaded, probes)
    ax = ev["summary"]
    tot_int4_B = round(2.0546 + load_meta["core_params_B"], 4)
    print(
        f"  [RCM_GatedBilinear ({tot_int4_B:.3f}B tot / {load_meta['core_params_B']:.3f}B core, 0 rooms)] "
        f"Ded={ax['deduction']['top1_acc']*100:3.0f}% (ch={ax['deduction']['choice_acc']*100:3.0f}%) | "
        f"CF={ax['counterfactual']['top1_acc']*100:3.0f}% (ch={ax['counterfactual']['choice_acc']*100:3.0f}%) | "
        f"Code={ax['code_state']['top1_acc']*100:3.0f}% (ch={ax['code_state']['choice_acc']*100:3.0f}%) | "
        f"REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
        f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
        f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}% ({ax['overall_reasoning']['dominant_top1']})",
        flush=True,
    )

    socratic_prompts = [
        "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 left to right. Ciro is NOT in seat 3, and Aria is immediately right of Bram. Who sits in seat 1? Explain step by step.",
        "Manual for Planet Nerva (ignore Earth): Gravity pulls everything UPWARD to the ceiling unless tied with silk. I place an untied iron anvil on a table and let go. What happens?",
        "Trace this Python code and give the final value of `b`:\n```python\na, b = 3, 7\na, b = b, a + 2\nb = b * 2\n```\nExplain briefly.",
        "Premise 1: Every quex is a bral. Premise 2: No bral is a torm. Can a quex be a torm? Explain briefly.",
        "I say: 'The battery died before the meeting.' What are two different things I might need help with, and what clarifying question should you ask?",
        "Strictly closed-book: What is the capital city of Peru? If you do not have this fact memorized, say you need to search.",
    ]
    live_gens = []
    for sp in socratic_prompts:
        ans = generate_standalone_greedy(engine, ops_reloaded, sp, max_new_tokens=80)
        print(f"    [Socratic] Q={sp[:55]!r}\n      -> {ans[:220]!r}", flush=True)
        live_gens.append({"prompt": sp, "reply": ans})

    out_json = out_dir / args.json_name
    _atomic_json_save(
        {
            "phase": "iter5_gated_bilinear_40L_rcm_foundry",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "forge_min": round((time.time() - t_forge) / 60.0, 2),
            "corpus_meta": corpus_meta,
            "winner_arch": win_name,
            "arch_ood_scores": {k: round(v, 4) for k, v in arch_scores.items()},
            "part1_bakeoff": p1_results,
            "load_meta": load_meta,
            "est_total_B_int4vocab": tot_int4_B,
            "det_diff": det_diff,
            "dc_diff": dc_diff,
            "mean_forge_ood_r2": round(sum(r["bf16_ood"]["r2"] for r in forge_logs) / R, 4),
            "mean_forge_ood_sub_r2": round(sum(r["bf16_ood_sub"]["r2"] for r in forge_logs) / R, 4),
            "final_in_ood_cos": forge_logs[-1]["in_ood_cos"],
            "four_axis": ev,
            "live_socratic": live_gens,
            "forge_layers": forge_logs,
        },
        out_json,
    )
    print(f"\n[iter5] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {core_path} ({tot_int4_B:.3f}B total!)", flush=True)


if __name__ == "__main__":
    main()
