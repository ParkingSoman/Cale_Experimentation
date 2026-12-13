#!/usr/bin/env python3
"""Phase-0 Smoking-Gun Verification: Zero-SGD Continuous-Field Re-Integration (`field_reintegration_probe.py`).

Tests the Continuous Conditional Field Principle directly on 6 representative layers
(`L00, L11, L19, L27, L35, L39`) locally on Apple M5 — ZERO SGD, ZERO eval/interview leakage,
exact `TF32=False` determinism, strict `no_dc` (F(0) == 0).

Compares head-to-head inside the exact same `< 2.95B` parameter budget against the already-verified
purified `W3C_L4_NaturalMirror128` (+ antithetic `HK` smoothing) continuous field oracle:
  1. `Baseline_OnlyLinear`:          exact ridge-optimal `W_0 x` (`0` nonlinear switches)
  2. `Baseline_Static256_RawD`:      `< 3B` `256`-room static slice (`110` active/tok, World-3 control)
  3. `Baseline_Static256_ResolvedD`: `< 3B` `256`-room Top-8 slice WITH `D*` re-solved (isolates un-sharding!)
  4. `ReInt_Unwalled_Balanced`:      `W_0 + M=2,850` full-2048-D bounded switches (`s=1`, `0` rooms!)
  5. `ReInt_Unwalled_Aligned`:       `W_0 + M=2,850` target-aligned leverage switches (`s=1`, `0` rooms!)
  6. `ReInt_Unwalled_3545_NoW0`:     `M=3,545` pure bounded switches (same `< 2.95B` budget, no `W_0`)
  7. `ReInt_SoftChart_T2.0`:         `W_0 + M=2,850` bounded switches modulated by smooth `0.02B` router chart (`T=2.0`, full soft!)
  8. `ReInt_SoftChart_T1.0`:         smooth `0.02B` router chart (`T=1.0`, full soft!)
  9. `ReInt_SoftChart_Top32_T2.0`:   smooth `0.02B` router chart (`Top-32, T=2.0` — matching Stage 6 `79%` REAS!)
 10. `M`-scaling sweep (`M in {512, 1024, 2048, 2850, 3545}`) + held-out checks on BOTH disjoint clean
     trajectories AND independent `snapshots_4k_bf16.safetensors` relabeled tokens AND `HK`-smoothed targets!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from core_operators import ExactSwiGLUCoreOp, fit_ple_stream_absorber  # noqa: E402
from mac_core_runtime import KIT_DEFAULT_DIR, format_qwen4_chat, load_standalone_backbone  # noqa: E402
from pack_teacher_quarry_nf4 import load_quarry_layer_experts, set_exact_det  # noqa: E402
from quarry_pure_law_microscope import build_pure_law_masks  # noqa: E402
from world_3_crystal_autopsy import _capped_silu, run_surgical_moe_layer  # noqa: E402

QUARRY_DEFAULT_DIR = THIS_DIR / "teacher_quarry_nf4"
RUNS_DEFAULT_DIR = THIS_DIR / "runs"


# ---------------------------------------------------------------------------
# 1. Clean, Entity-Blind Relational Corpus Generator (ZERO Eval/Trivia Leakage!)
# ---------------------------------------------------------------------------

def build_clean_relational_corpus(n_docs_train: int = 128, n_docs_val: int = 32) -> Tuple[List[str], List[str]]:
    """Generate diverse, purely procedural entity-blind relational documents with disjoint train/val vocab.

    Covers 5 clean reasoning modes using freshly invented nonce terms (never overlapping with
    `rcm_interview.py`, `diagnostic_prompts_v1.py`, `quarry_pure_law_microscope.py`, or Half-B):
      1. Symbolic syllogisms, contrapositives, and transitive orderings
      2. Counterfactual rule-governed physical/game worlds
      3. Stateful Python code execution, invariants, and edge-case traces
      4. Multi-step arithmetic, ratios, and algebraic transformations
      5. Structured sense-making, conditional branching, and tool routing
    """
    tr_nouns = [
        "brik", "zol", "velk", "keld", "vorn", "mep", "drul", "fex",
        "narv", "plim", "sorb", "yelt", "grom", "wisp", "calk", "trov",
        "harn", "jib", "quor", "svel", "blen", "drax", "frim", "kosp",
    ]
    va_nouns = [
        "peld", "rask", "vint", "morb", "clen", "zarp", "tusk", "flob",
        "werm", "skid", "gral", "yond", "bosp", "kren", "nelt", "drov",
    ]
    tr_agents = ["Sera", "Nilo", "Pavo", "Rina", "Tove", "Daro", "Mela", "Beno", "Kiro", "Luma"]
    va_agents = ["Zira", "Oren", "Faye", "Cato", "Yael", "Bram", "Nora", "Ewan"]
    tr_worlds = ["Alveria", "Korsan", "Pelora", "Vindal", "Torsia", "Brelen"]
    va_worlds = ["Solvir", "Drenka", "Mavorn", "Cestia"]
    tr_mats = ["amberglass", "saltwood", "coldbrass", "claystone", "silkiron", "mossfelt"]
    va_mats = ["redquartz", "peatbark", "tinweave", "ashslate"]
    tr_tools = ["lookup_table", "scale_metric", "check_inventory", "diff_records", "parse_schedule", "compute_tax"]
    va_tools = ["fetch_ledger", "convert_rate", "verify_slot", "merge_index"]

    def _make_doc(idx: int, nouns: List[str], agents: List[str], worlds: List[str], mats: List[str], tools: List[str], salt: int) -> str:
        kind = idx % 5
        a = nouns[(idx * 3 + salt) % len(nouns)]
        b = nouns[(idx * 5 + 1 + salt) % len(nouns)]
        c = nouns[(idx * 7 + 2 + salt) % len(nouns)]
        d = nouns[(idx * 11 + 3 + salt) % len(nouns)]
        p1 = agents[(idx + salt) % len(agents)]
        p2 = agents[(idx * 2 + 1 + salt) % len(agents)]
        p3 = agents[(idx * 3 + 2 + salt) % len(agents)]
        p4 = agents[(idx * 4 + 3 + salt) % len(agents)]
        if kind == 0:
            # Symbolic logic + transitive ordering with negation and contrapositive
            return (
                f"Logical Ruleset {idx + salt}:\n"
                f"1. Every {a} is a {b}. 2. No {b} can ever be a {c}. 3. Whenever an item is a {d}, it is also a {a}.\n"
                f"Observation: Specimen X is classified as a {d}, while Specimen Y is a {c}.\n"
                f"Step-by-step deduction: Since X is a {d}, rule 3 implies X is a {a}. By rule 1, X is therefore a {b}. "
                f"By rule 2, no {b} is a {c}, so X cannot be a {c}. Conversely, because Y is a {c}, contraposition of rule 2 "
                f"shows Y is not a {b}, and therefore Y is neither a {a} nor a {d}.\n"
                f"Ordering check: {p1} stands strictly before {p2}; {p3} stands immediately after {p2}; {p4} is not last and "
                f"stands before {p1}. Thus the unique order from first to fourth is: 1={p4}, 2={p1}, 3={p2}, 4={p3}."
            )
        elif kind == 1:
            # Counterfactual physical world rules + state determination
            w = worlds[(idx + salt) % len(worlds)]
            m1 = mats[(idx + salt) % len(mats)]
            m2 = mats[(idx * 2 + 1 + salt) % len(mats)]
            freeze_t = 12 + ((idx * 7 + salt) % 25)
            boil_t = freeze_t + 28 + ((idx * 5 + salt) % 30)
            probe_t = freeze_t - 5 if (idx % 3 == 0) else (boil_t + 6 if (idx % 3 == 1) else (freeze_t + boil_t) // 2)
            phase = "solid" if probe_t < freeze_t else ("vapor" if probe_t > boil_t else "liquid")
            return (
                f"World Specification ({w}):\n"
                f"In {w}, clear brine freezes at {freeze_t} degrees and boils at {boil_t} degrees. "
                f"Furthermore, {m1} conducts heat ten times faster than {m2}, whereas {m2} is a near-perfect thermal insulator. "
                f"Heavy objects fall upward when submerged in oil, while hollow {a} shells sink slowly.\n"
                f"Case analysis: {p1} cools a sealed vial of clear brine to {probe_t} degrees inside a container with a {m1} lid "
                f"and a {m2} handle. Because {probe_t} is {'below' if phase == 'solid' else ('above' if phase == 'vapor' else 'between')} "
                f"the threshold ({freeze_t} to {boil_t}), the brine is strictly {phase}. To avoid burning a hand, {p1} should grip "
                f"the {m2} handle because {m2} insulates heat whereas {m1} conducts heat rapidly."
            )
        elif kind == 2:
            # Stateful Python trace + boundary condition reasoning
            v0 = 2 + ((idx * 3 + salt) % 7)
            v1 = 4 + ((idx * 5 + salt) % 9)
            v2 = 1 + ((idx * 7 + salt) % 6)
            v3 = 5 + ((idx * 2 + salt) % 8)
            step = 1 + ((idx + salt) % 4)
            lim = 6 + ((idx * 3 + salt) % 7)
            arr = [v0, v1, v2, v3]
            acc = 0
            out = []
            for k_i, val in enumerate(arr):
                cur = (val + step) if (k_i % 2 == 0) else (val - 1)
                if cur >= lim:
                    acc += cur
                    out.append(cur)
                else:
                    out.append(0)
            return (
                f"def filter_shift(seq, step={step}, lim={lim}):\n"
                f"    if not seq:\n"
                f"        return [], 0\n"
                f"    acc = 0\n"
                f"    out = []\n"
                f"    for i, val in enumerate(seq):\n"
                f"        cur = (val + step) if (i % 2 == 0) else (val - 1)\n"
                f"        if cur >= lim:\n"
                f"            acc += cur\n"
                f"            out.append(cur)\n"
                f"        else:\n"
                f"            out.append(0)\n"
                f"    return out, acc\n"
                f"# Trace for seq = {arr}:\n"
                f"# i=0 (even): {v0}+{step}={v0+step}; i=1 (odd): {v1}-1={v1-1}; "
                f"i=2 (even): {v2}+{step}={v2+step}; i=3 (odd): {v3}-1={v3-1}.\n"
                f"# Comparing each cur against lim={lim} gives out={out} and acc={acc}. Empty input safely returns ([], 0)."
            )
        elif kind == 3:
            # Multi-step algebra, invariants, and ratios
            k = 2 + ((idx * 3 + salt) % 6)
            x_sol = 3 + ((idx * 5 + salt) % 11)
            off = 4 + ((idx * 7 + salt) % 15)
            rhs = k * x_sol + off
            rate = 2 + ((idx + salt) % 5)
            hrs = 3 + ((idx * 2 + salt) % 6)
            rem = 5 + ((idx * 4 + salt) % 9)
            tot_u = rate * hrs + rem
            return (
                f"Algebraic Derivation {idx + salt}:\n"
                f"Problem A: Solve {k}*x + {off} = {rhs} for x.\n"
                f"Subtract {off} from both sides to isolate the linear term: {k}*x = {rhs} - {off} = {rhs - off}. "
                f"Divide both sides by {k}: x = {rhs - off} / {k} = {x_sol}. Verification: {k}*{x_sol} + {off} = {rhs}.\n"
                f"Problem B: A workshop starts with {rem} {a} tokens and mints {rate} more every hour for {hrs} hours. "
                f"After {hrs} hours, the total count is {rem} + {rate}*{hrs} = {tot_u}. If {p2} swaps half of the minted batch "
                f"for {b} markers at a 1-to-2 ratio, the reserve remains conserved and traceable without ambiguity."
            )
        else:
            # Structured tool selection + ambiguity & conditional workflow
            t1 = tools[(idx + salt) % len(tools)]
            t2 = tools[(idx * 2 + 1 + salt) % len(tools)]
            q_num = 10 + ((idx * 9 + salt) % 80)
            flag = "strict" if (idx % 2 == 0) else "relaxed"
            return (
                f"Assistant Protocol & Tool Planning ({idx + salt}):\n"
                f"Available tools: {t1}(key, mode), {t2}(amount, unit). "
                f"Rule: Never guess unknown numbers from memory; if a required record is missing, emit a tool call first.\n"
                f"Request from {p3}: Compare record '{a}_{q_num}' under {flag} validation, then convert {q_num} units of {b}.\n"
                f"Plan: First call {t1}(key='{a}_{q_num}', mode='{flag}') because the record's current status is not in context. "
                f"Second, call {t2}(amount={q_num}, unit='{b}'). Once both tool responses arrive, check whether the returned "
                f"constraint contradicts rule {flag}; if it does, report the exact discrepancy before giving the final summary."
            )

    train_docs = [_make_doc(i, tr_nouns, tr_agents, tr_worlds, tr_mats, tr_tools, salt=17) for i in range(n_docs_train)]
    val_docs = [_make_doc(i, va_nouns, va_agents, va_worlds, va_mats, va_tools, salt=103) for i in range(n_docs_val)]
    return train_docs, val_docs


# ---------------------------------------------------------------------------
# 2. Exact Closed-Form Field Re-Integration Math (fp64, 0 SGD, strict no_dc!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_chart_weights(
    router_logits: torch.Tensor,  # [N, P] fp32
    mode: str,                    # "unwalled" | "soft_chart" | "router_gated"
    chart_temp: float = 2.0,
    top_k: int = 0,
) -> Optional[torch.Tensor]:
    """Return `[N, P]` chart multiplier matrix (mean ~1.0 for soft_chart), or None for unwalled."""
    if mode == "unwalled":
        return None
    rl = router_logits.float()
    P = int(rl.shape[-1])
    if mode == "router_gated":
        k_eff = max(1, min(int(top_k) if top_k > 0 else 8, P))
        top_v, top_i = torch.topk(rl, k=k_eff, dim=-1)
        top_w = F.softmax(top_v, dim=-1)
        out = torch.zeros_like(rl)
        out.scatter_(1, top_i, top_w)
        return out
    elif mode == "soft_chart":
        rls = rl / max(float(chart_temp), 1e-4)
        if 0 < int(top_k) < P:
            top_v, top_i = torch.topk(rls, k=int(top_k), dim=-1)
            top_w = F.softmax(top_v, dim=-1)
            p_chart = torch.zeros_like(rls)
            p_chart.scatter_(1, top_i, top_w)
        else:
            p_chart = F.softmax(rls, dim=-1)
        return float(P) * p_chart
    else:
        raise ValueError(f"Unknown mode: {mode}")


@torch.no_grad()
def build_switch_features(
    x: torch.Tensor,               # [N, D] fp32
    w_gate: torch.Tensor,          # [M, D] fp32
    w_up: torch.Tensor,            # [M, D] fp32
    mirror_cap: float = 1.28,
    chart_mat: Optional[torch.Tensor] = None,   # [N, P] fp32
    parent_idx: Optional[torch.Tensor] = None,  # [M] int64
    chunk_n: int = 4096,
) -> torch.Tensor:
    """Compute exact bounded SwiGLU basis features `Psi [N, M]` in fp32 (chunked for low peak RAM)."""
    N = int(x.shape[0])
    M = int(w_gate.shape[0])
    out = torch.empty((N, M), dtype=torch.float32, device="cpu")
    dev = w_gate.device
    pidx = parent_idx.long().to(dev) if (chart_mat is not None and parent_idx is not None) else None
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb = x[i0:i1].to(dev, dtype=torch.float32)
        g = _capped_silu(F.linear(xb, w_gate), mirror_cap if mirror_cap > 0 else None)
        u = F.linear(xb, w_up)
        psi = g * u
        if chart_mat is not None and pidx is not None:
            cm = chart_mat[i0:i1].to(dev, dtype=torch.float32)
            psi = psi * cm[:, pidx]
        out[i0:i1] = psi.cpu()
    return out


@torch.no_grad()
def solve_linear_ridge_cv(
    x_tr: torch.Tensor,            # [N_tr, D_in] fp32 (CPU)
    y_tr: torch.Tensor,            # [N_tr, D_out] fp32 (CPU)
    x_va: torch.Tensor,            # [N_va, D_in] fp32 (CPU)
    y_va: torch.Tensor,            # [N_va, D_out] fp32 (CPU)
    ridge_grid: Sequence[float] = (1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 5e-1, 2.0, 10.0),
    chunk_n: int = 4096,
    compute_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact fp64 eigendecomposition ridge solve with zero-overfit validation CV (`no_dc` strictly!).

    Solves `W [D_out, D_in]` minimizing `||Y_tr - X_tr W^T||_F^2 + lam ||W||_F^2` across the entire
    `ridge_grid` in ONE eigendecomposition (`O(M^3)` once, then instant matrix ops per lambda!).
    """
    N_tr, M = int(x_tr.shape[0]), int(x_tr.shape[1])
    D_out = int(y_tr.shape[1])
    dev = compute_device if compute_device is not None else torch.device("cpu")

    # Accumulate Gramian G = X^T X and X^T Y in fp64 (use MPS/CPU fp32 matmul + fp64 accumulation when on MPS)
    G = torch.zeros((M, M), dtype=torch.float64, device="cpu")
    XtY = torch.zeros((M, D_out), dtype=torch.float64, device="cpu")
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        if dev.type == "mps":
            xb = x_tr[i0:i1].to(dev, dtype=torch.float32)
            yb = y_tr[i0:i1].to(dev, dtype=torch.float32)
            G.add_((xb.T @ xb).cpu().double())
            XtY.add_((xb.T @ yb).cpu().double())
        else:
            xb = x_tr[i0:i1].double()
            yb = y_tr[i0:i1].double()
            G.add_(xb.T @ xb)
            XtY.add_(xb.T @ yb)

    G = 0.5 * (G + G.T)
    mean_diag = max(float(torch.diagonal(G).mean().item()), 1e-12)
    evals, evecs = torch.linalg.eigh(G)  # CPU fp64 exact!
    evals = evals.clamp_min(0.0)
    qt_xty = evecs.T @ XtY  # [M, D_out] fp64

    # Pre-project validation features into eigenbasis once for ultra-fast CV across all lambdas!
    # X_va @ W_lam^T = (X_va @ evecs) @ diag(1 / (evals + lam)) @ qt_xty
    N_va = int(x_va.shape[0])
    xv_q = torch.empty((N_va, M), dtype=torch.float32, device="cpu")
    ev_f32 = evecs.float().to(dev)
    for i0 in range(0, N_va, chunk_n):
        i1 = min(i0 + chunk_n, N_va)
        xv_q[i0:i1] = (x_va[i0:i1].to(dev, dtype=torch.float32) @ ev_f32).cpu()
    del ev_f32

    y_va_sq = max(float(y_va.double().pow(2).sum().item()), 1e-12)
    y_tr_sq = max(float(y_tr.double().pow(2).sum().item()), 1e-12)

    best_lam = float(ridge_grid[0])
    best_va_mse = float("inf")
    best_eff_df = 0.0
    qt_f32 = qt_xty.float().to(dev)

    for rel_lam in ridge_grid:
        lam = float(rel_lam) * mean_diag
        inv = (1.0 / (evals + lam)).float().to(dev)  # [M]
        coef = inv.unsqueeze(1) * qt_f32              # [M, D_out]
        va_err_sq = 0.0
        for i0 in range(0, N_va, chunk_n):
            i1 = min(i0 + chunk_n, N_va)
            pred = xv_q[i0:i1].to(dev) @ coef
            diff = y_va[i0:i1].to(dev, dtype=torch.float32) - pred
            va_err_sq += float(diff.pow(2).sum().item())
        if va_err_sq < best_va_mse:
            best_va_mse = va_err_sq
            best_lam = float(rel_lam)
            best_eff_df = float((evals / (evals + lam)).sum().item())

    del xv_q, qt_f32
    lam_opt = best_lam * mean_diag
    w_t = evecs @ ((1.0 / (evals + lam_opt)).unsqueeze(1) * qt_xty)  # [M, D_out] fp64
    w_mat = w_t.T.float().contiguous()  # [D_out, M]

    # Compute exact train R^2 for overfit gap auditing
    tr_err_sq = 0.0
    w_dev = w_mat.to(dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        pred = F.linear(x_tr[i0:i1].to(dev, dtype=torch.float32), w_dev)
        diff = y_tr[i0:i1].to(dev, dtype=torch.float32) - pred
        tr_err_sq += float(diff.pow(2).sum().item())
    del w_dev

    r2_tr = 1.0 - tr_err_sq / y_tr_sq
    r2_va = 1.0 - best_va_mse / y_va_sq
    return w_mat, {
        "best_rel_lam": best_lam,
        "eff_df": round(best_eff_df, 1),
        "r2_tr": round(r2_tr, 4),
        "r2_va": round(r2_va, 4),
        "overfit_gap": round(r2_tr - r2_va, 4),
    }


@torch.no_grad()
def solve_joint_fwl_ridge_cv(
    x_tr: torch.Tensor,            # [N_tr, D] fp32 (CPU)
    psi_tr: torch.Tensor,          # [N_tr, M] fp32 (CPU)
    y_tr: torch.Tensor,            # [N_tr, D] fp32 (CPU)
    x_va: torch.Tensor,            # [N_va, D] fp32 (CPU)
    psi_va: torch.Tensor,          # [N_va, M] fp32 (CPU)
    y_va: torch.Tensor,            # [N_va, D] fp32 (CPU)
    w0_base: torch.Tensor,         # [D, D] fp32 (already CV-solved on x_tr -> y_tr)
    w0_rel_lam: float,             # optimal rel_lam for X^T X from linear CV
    ridge_grid: Sequence[float] = (1e-5, 1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 5e-1, 2.0, 10.0),
    chunk_n: int = 4096,
    compute_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Exact Frisch-Waugh-Lovell (Schur-complement) joint global solve for `(W_0*, D*)` (0 SGD, strict no_dc!).

    Eliminates `W_0` analytically by projecting `X` out of BOTH `Y` and `Psi` using the regularized
    linear projector `P_X = X (X^T X + lam_W I)^{-1} X^T`:
      1. `R_y = Y - X W_{0,base}^T`
      2. `B_psi = (X^T X + lam_W I)^{-1} (X^T Psi)`  ->  `Psi_perp = Psi - X B_psi`
      3. Exact fp64 eigen-CV for `D*` on `(Psi_perp_tr -> R_y_tr)` evaluated on `(Psi_perp_va -> R_y_va)`
      4. Exact joint recovery: `W_0* = W_{0,base} - D* @ B_psi^T`  (exact equality: `X W_0*^T + Psi D*^T == X W_{0,base}^T + Psi_perp D*^T`!)
    """
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    M = int(psi_tr.shape[1])
    dev = compute_device if compute_device is not None else torch.device("cpu")

    # Compute X^T X and X^T Psi in fp64
    XtX = torch.zeros((D, D), dtype=torch.float64, device="cpu")
    XtPsi = torch.zeros((D, M), dtype=torch.float64, device="cpu")
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        if dev.type == "mps":
            xb = x_tr[i0:i1].to(dev, dtype=torch.float32)
            pb = psi_tr[i0:i1].to(dev, dtype=torch.float32)
            XtX.add_((xb.T @ xb).cpu().double())
            XtPsi.add_((xb.T @ pb).cpu().double())
        else:
            xb = x_tr[i0:i1].double()
            pb = psi_tr[i0:i1].double()
            XtX.add_(xb.T @ xb)
            XtPsi.add_(xb.T @ pb)

    XtX = 0.5 * (XtX + XtX.T)
    md_x = max(float(torch.diagonal(XtX).mean().item()), 1e-12)
    # Use light conditioning for exact FWL orthogonalization (linear-only CV over-regularizes because
    # nonlinear residual looks like noise to a linear-only model!).
    lam_x = min(max(float(w0_rel_lam), 1e-6), 1e-3) * md_x
    XtX_reg = XtX + lam_x * torch.eye(D, dtype=torch.float64)
    B_psi = torch.linalg.solve(XtX_reg, XtPsi)  # [D, M] fp64
    XtY = torch.zeros((D, D), dtype=torch.float64, device="cpu")
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        if dev.type == "mps":
            xb = x_tr[i0:i1].to(dev, dtype=torch.float32)
            yb = y_tr[i0:i1].to(dev, dtype=torch.float32)
            XtY.add_((xb.T @ yb).cpu().double())
        else:
            XtY.add_(x_tr[i0:i1].double().T @ y_tr[i0:i1].double())
    w0_proj = torch.linalg.solve(XtX_reg, XtY).T  # [D, D] fp64
    B_psi_f32 = B_psi.float().to(dev)

    # Residualize Psi -> Psi_perp on train & val (chunked!)
    psi_perp_tr = torch.empty_like(psi_tr)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        xb = x_tr[i0:i1].to(dev, dtype=torch.float32)
        pb = psi_tr[i0:i1].to(dev, dtype=torch.float32)
        psi_perp_tr[i0:i1] = (pb - xb @ B_psi_f32).cpu()

    N_va = int(x_va.shape[0])
    psi_perp_va = torch.empty_like(psi_va)
    for i0 in range(0, N_va, chunk_n):
        i1 = min(i0 + chunk_n, N_va)
        xb = x_va[i0:i1].to(dev, dtype=torch.float32)
        pb = psi_va[i0:i1].to(dev, dtype=torch.float32)
        psi_perp_va[i0:i1] = (pb - xb @ B_psi_f32).cpu()
    del B_psi_f32

    w0_proj_f32 = w0_proj.float()
    r_tr = y_tr - F.linear(x_tr, w0_proj_f32)
    r_va = y_va - F.linear(x_va, w0_proj_f32)
    d_star, cv_st = solve_linear_ridge_cv(
        psi_perp_tr, r_tr, psi_perp_va, r_va, ridge_grid=ridge_grid, chunk_n=chunk_n, compute_device=dev
    )
    del psi_perp_tr, psi_perp_va

    # Exact FWL back-substitution + final CV-regularized W_0* polish on (Y - Psi D*^T)
    # (prevents any tail overfitting on low-rank residual streams while preserving exactness!)
    y_minus_psi_tr = y_tr - F.linear(psi_tr, d_star)
    y_minus_psi_va = y_va - F.linear(psi_va, d_star)
    w0_star, w0_pol_st = solve_linear_ridge_cv(
        x_tr, y_minus_psi_tr, x_va, y_minus_psi_va,
        ridge_grid=(1e-6, 1e-4, 1e-3, 5e-3, 2e-2, 1e-1, 5e-1, 2.0),
        chunk_n=chunk_n, compute_device=dev,
    )
    cv_st["w0_polish_rel_lam"] = w0_pol_st["best_rel_lam"]
    return w0_star, d_star, cv_st


@torch.no_grad()
def eval_field_metrics(
    y_true: torch.Tensor,   # [N, D] fp32
    y_pred: torch.Tensor,   # [N, D] fp32
) -> Dict[str, float]:
    yt = y_true.float()
    yp = y_pred.float()
    err_sq = float((yt - yp).pow(2).sum().item())
    tot_sq = max(float(yt.pow(2).sum().item()), 1e-12)
    r2 = 1.0 - err_sq / tot_sq
    cos = float(F.cosine_similarity(yt, yp, dim=-1).mean().item())
    rms_t = float(yt.pow(2).mean().sqrt().clamp_min(1e-8).item())
    rms_p = float(yp.pow(2).mean().sqrt().clamp_min(1e-8).item())
    return {
        "r2": round(r2, 4),
        "cos": round(cos, 4),
        "rms_ratio": round(rms_p / rms_t, 4),
    }


# ---------------------------------------------------------------------------
# 3. Basis Selection: Balanced Causal vs. Target-Aligned Functional Leverage (0 SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_balanced_switches(
    l4_mask_L: torch.Tensor,     # [256, 512] binary
    score_L: torch.Tensor,       # [256, 512] causal priority (e.g. AttnFlip / CondSpec)
    m_total: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select `m_total` L4 switches evenly across all 256 cones (`0` starved cones)."""
    P, C = int(l4_mask_L.shape[0]), int(l4_mask_L.shape[1])
    base = m_total // P
    rem = m_total - base * P
    e_list: List[int] = []
    c_list: List[int] = []
    for e in range(P):
        k_e = base + (1 if e < rem else 0)
        if k_e <= 0:
            continue
        valid = (l4_mask_L[e] > 0.5).nonzero(as_tuple=False).reshape(-1)
        if valid.numel() == 0:
            continue
        sc = score_L[e, valid].float()
        k_take = min(k_e, int(valid.numel()))
        top_local = torch.topk(sc, k=k_take, largest=True).indices
        chosen = valid[top_local].tolist()
        for ci in chosen:
            e_list.append(e)
            c_list.append(int(ci))
    return torch.tensor(e_list, dtype=torch.long), torch.tensor(c_list, dtype=torch.long)


@torch.no_grad()
def select_target_aligned_switches(
    x_tr: torch.Tensor,          # [N_sub, D] fp32 (CPU — strictly train split only!)
    r_tr: torch.Tensor,          # [N_sub, D] fp32 (nonlinear residual Y* - X W0^T on train split!)
    gate_w: torch.Tensor,        # [256, 512, D] fp32
    up_w: torch.Tensor,          # [256, 512, D] fp32
    l4_mask_L: torch.Tensor,     # [256, 512] binary
    m_total: int,
    mirror_cap: float = 1.28,
    chart_mat_sub: Optional[torch.Tensor] = None,  # [N_sub, 256] optional chart modulation
    n_modes: int = 128,
    per_cone_floor: int = 4,
    dev: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Target-Aligned Functional Leverage selection (0 SGD, strictly train split only!).

    Projects every candidate L4 bounded switch onto the top-`n_modes` left singular vectors
    `U_r [N_sub, n_modes]` of the nonlinear target residual `R_tr = Y* - X W0^T`.
    Scores each candidate switch `i` by its **scale-invariant functional energy alignment**
    `||U_r^T psi_i||_2^2 / (||psi_i||_2^2 + eps)` (zero loudness bias!), guaranteeing a
    `per_cone_floor` per cone plus global top residual-aligned switches up to `m_total`.
    """
    d = dev if dev is not None else gate_w.device
    N_sub, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    P, C = int(gate_w.shape[0]), int(gate_w.shape[1])

    # Top-`n_modes` right singular vectors of R_tr via fast D x D eigendecomposition -> exact U_r!
    r_f = r_tr.float()
    Gr = (r_f.double().T @ r_f.double())
    Gr = 0.5 * (Gr + Gr.T)
    ev, vec = torch.linalg.eigh(Gr)
    k_m = min(int(n_modes), D, N_sub)
    v_top = vec[:, -k_m:].flip(1).float().to(d)   # [D, k_m]
    s_top = ev[-k_m:].flip(0).clamp_min(1e-12).sqrt().float().to(d)  # [k_m]
    # Exact orthonormal left singular vectors U_r = R @ V @ S^{-1} [N_sub, k_m], weighted by singular value share!
    u_r = (r_f.to(d) @ v_top) / s_top.unsqueeze(0)  # [N_sub, k_m]
    w_mode = (s_top / s_top.sum().clamp_min(1e-8)).sqrt()  # [k_m] gentle mode weight
    u_rw = u_r * w_mode.unsqueeze(0)                # [N_sub, k_m]

    x_d = x_tr.to(d, dtype=torch.float32)
    scores = torch.full((P, C), -1.0, dtype=torch.float32, device="cpu")
    for e in range(P):
        cols = (l4_mask_L[e] > 0.5).nonzero(as_tuple=False).reshape(-1)
        if cols.numel() == 0:
            continue
        ge = gate_w[e, cols].to(d, dtype=torch.float32)
        ue = up_w[e, cols].to(d, dtype=torch.float32)
        psi = _capped_silu(F.linear(x_d, ge), mirror_cap if mirror_cap > 0 else None) * F.linear(x_d, ue)
        if chart_mat_sub is not None:
            psi = psi * chart_mat_sub[:, e : e + 1].to(d, dtype=torch.float32)
        # Scale-invariant functional leverage against target residual modes!
        proj = u_rw.T @ psi                          # [k_m, n_cols]
        num = proj.pow(2).sum(dim=0)
        den = psi.pow(2).sum(dim=0).clamp_min(1e-8)
        sc = (num / den).cpu()
        scores[e, cols] = sc

    # Guarantee per_cone_floor across all 256 cones, then fill remaining slots globally by alignment!
    chosen_mask = torch.zeros((P, C), dtype=torch.bool)
    floor_k = min(int(per_cone_floor), m_total // P)
    for e in range(P):
        valid = (l4_mask_L[e] > 0.5).nonzero(as_tuple=False).reshape(-1)
        if valid.numel() == 0 or floor_k <= 0:
            continue
        k_take = min(floor_k, int(valid.numel()))
        top_loc = torch.topk(scores[e, valid], k=k_take, largest=True).indices
        chosen_mask[e, valid[top_loc]] = True

    already = int(chosen_mask.sum().item())
    need = max(0, int(m_total) - already)
    if need > 0:
        rem_scores = scores.clone()
        rem_scores[chosen_mask] = -1.0
        rem_scores[l4_mask_L <= 0.5] = -1.0
        flat_top = torch.topk(rem_scores.reshape(-1), k=min(need, int((rem_scores >= 0).sum().item())), largest=True).indices
        chosen_mask.reshape(-1)[flat_top] = True

    nz = chosen_mask.nonzero(as_tuple=False)
    return nz[:, 0].long(), nz[:, 1].long()


# ---------------------------------------------------------------------------
# 4. Exact Algebraic Smoke Test (0 SGD, R^2 > 0.999 on synthetic field, det=0.0!)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det()
    torch.manual_seed(7)
    D, P, M_true, M_sub = 32, 8, 96, 64
    N_tr, N_va = 1200, 300

    # Synthetic continuous bounded-SwiGLU field + linear spine (exact Ground Truth!)
    w0_true = torch.randn(D, D) * 0.12
    wg_true = torch.randn(M_true, D) * 0.35
    wu_true = torch.randn(M_true, D) * 0.35
    # Low-rank output structure matching the Continuous Field Principle (r_eff << D)
    u_out = torch.linalg.qr(torch.randn(D, 12))[0]
    wd_true = (u_out @ (torch.randn(12, M_true) * 0.25))
    router_w = F.normalize(torch.randn(P, D), dim=-1)
    pidx_true = torch.arange(M_true) % P

    x_tr = torch.randn(N_tr, D) * 0.6
    x_va = torch.randn(N_va, D) * 0.6
    rl_tr = F.linear(x_tr, router_w)
    rl_va = F.linear(x_va, router_w)

    # 1. Exact recovery test for Unwalled Re-Integration (M == M_true -> R^2 > 0.9999!)
    psi_tr_all = build_switch_features(x_tr, wg_true, wu_true, mirror_cap=1.28)
    psi_va_all = build_switch_features(x_va, wg_true, wu_true, mirror_cap=1.28)
    y_tr = F.linear(x_tr, w0_true) + F.linear(psi_tr_all, wd_true)
    y_va = F.linear(x_va, w0_true) + F.linear(psi_va_all, wd_true)

    w0_base, lin_st = solve_linear_ridge_cv(x_tr, y_tr, x_va, y_va, ridge_grid=(1e-6, 1e-4, 1e-3, 1e-2, 1e-1))
    w0_hat, d_hat, nl_st = solve_joint_fwl_ridge_cv(
        x_tr, psi_tr_all, y_tr, x_va, psi_va_all, y_va, w0_base, lin_st["best_rel_lam"],
        ridge_grid=(1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
    )
    y_va_pred = F.linear(x_va, w0_hat) + F.linear(psi_va_all, d_hat)
    m_full = eval_field_metrics(y_va, y_va_pred)
    assert m_full["r2"] > 0.999, f"Expected near-exact recovery, got {m_full}"

    # 2. Verify ExactSwiGLUCoreOp forward bit-identical match & strict no_dc (F(0) == 0)!
    op_u = ExactSwiGLUCoreOp(wg_true, wu_true, d_hat, mode="unwalled", w0=w0_hat, mirror_cap=1.28)
    op_y1 = op_u(x_va, x_va, rl_va)
    op_y2 = op_u(x_va, x_va, rl_va)
    det_diff = float((op_y1 - op_y2).abs().max().item())
    eq_diff = float((op_y1 - y_va_pred).abs().max().item())
    dc_norm = float(op_u(torch.zeros_like(x_va), torch.zeros_like(x_va), rl_va).abs().max().item())
    assert det_diff == 0.0 and eq_diff < 1e-5 and dc_norm == 0.0

    # 3. Verify Soft-Chart exact recovery & ExactSwiGLUCoreOp equivalence!
    cm_tr = compute_chart_weights(rl_tr, "soft_chart", chart_temp=2.0, top_k=0)
    cm_va = compute_chart_weights(rl_va, "soft_chart", chart_temp=2.0, top_k=0)
    psi_sc_tr = build_switch_features(x_tr, wg_true, wu_true, mirror_cap=1.28, chart_mat=cm_tr, parent_idx=pidx_true)
    psi_sc_va = build_switch_features(x_va, wg_true, wu_true, mirror_cap=1.28, chart_mat=cm_va, parent_idx=pidx_true)
    y_sc_tr = F.linear(x_tr, w0_true) + F.linear(psi_sc_tr, wd_true)
    y_sc_va = F.linear(x_va, w0_true) + F.linear(psi_sc_va, wd_true)
    w0_sc_b, lin_sc_st = solve_linear_ridge_cv(x_tr, y_sc_tr, x_va, y_sc_va, ridge_grid=(1e-6, 1e-4, 1e-3, 1e-2, 1e-1))
    w0_sc, d_sc, _ = solve_joint_fwl_ridge_cv(
        x_tr, psi_sc_tr, y_sc_tr, x_va, psi_sc_va, y_sc_va, w0_sc_b, lin_sc_st["best_rel_lam"],
        ridge_grid=(1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
    )
    op_sc = ExactSwiGLUCoreOp(
        wg_true, wu_true, d_sc, mode="soft_chart", parent_idx=pidx_true, w0=w0_sc, top_k=0, mirror_cap=1.28, chart_temp=2.0
    )
    sc_pred = op_sc(x_va, x_va, rl_va)
    m_sc = eval_field_metrics(y_sc_va, sc_pred)
    assert m_sc["r2"] > 0.999, f"Expected near-exact soft_chart recovery, got {m_sc}"

    # 4. Verify corpus generator has zero train/val doc overlap
    tr_docs, va_docs = build_clean_relational_corpus(16, 8)
    assert len(set(tr_docs) & set(va_docs)) == 0

    print(
        f"[field_reintegration_probe SMOKE PASS — 0 SGD] "
        f"unwalled_r2={m_full['r2']} | soft_chart_r2={m_sc['r2']} | "
        f"lin_only_r2={lin_st['r2_va']} | op_diff={eq_diff:.2e} | det={det_diff} | dc={dc_norm}"
    )


# ---------------------------------------------------------------------------
# 5. Phase-0 6-Layer Smoking-Gun Probe on Real Qwen4-35B Purified Oracle
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--quarry_dir", type=str, default=str(QUARRY_DEFAULT_DIR))
    ap.add_argument("--pure_atlas", type=str, default=str(RUNS_DEFAULT_DIR / "pure_laws_atlas_40L.safetensors"))
    ap.add_argument("--out_file", type=str, default=str(RUNS_DEFAULT_DIR / "field_reintegration_probe.json"))
    ap.add_argument("--n_docs_train", type=int, default=120)
    ap.add_argument("--n_docs_val", type=int, default=30)
    ap.add_argument("--max_seq_len", type=int, default=160)
    ap.add_argument("--probe_layers", type=str, default="0,11,19,27,35,39")
    ap.add_argument("--mirror_cap", type=float, default=1.28)
    ap.add_argument("--hk_sigma", type=float, default=0.35)
    ap.add_argument("--hk_pairs", type=int, default=4)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--require_mps", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    if args.require_mps and not torch.backends.mps.is_available():
        raise RuntimeError("MPS GPU unavailable (likely blocked inside sandbox). Re-run with Metal GPU access.")

    set_exact_det()
    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    quarry_dir = Path(args.quarry_dir)
    probe_layers = sorted(set(int(s.strip()) for s in args.probe_layers.split(",") if s.strip()))
    max_probe_L = max(probe_layers)

    # 1. Load purified L4 mask & causal priority score (ZERO probe tokens!)
    pure_sd = load_safetensors(args.pure_atlas, device="cpu")
    law_masks = build_pure_law_masks(pure_sd, None)
    m_l4 = law_masks["L4_AttnHead_Driven"]
    sc_cond = (pure_sd["relab_cond_sq"].float() * pure_sd["attn_gate_frac"].float().clamp_min(1e-4)).contiguous()
    del pure_sd, law_masks

    # 2. Load standalone backbone + Layer-1 stream_3gram PLE absorber + independent snap_4k control
    model, tokenizer, _ = load_standalone_backbone(kit_dir, prefer_mps=not args.cpu, int4_vocab=False)
    snap_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    ple_mod, _ = fit_ple_stream_absorber(snap_sd, model.embed_tokens.weight.cpu(), dtype=model.dtype)
    model.ple_absorber = ple_mod.to(model.device)
    rel_snap_idx = (snap_sd["is_relab"] == 1).nonzero(as_tuple=False).reshape(-1)

    dev, dt = model.device, model.dtype
    print(f"[phase0] Device={dev} dtype={dt} probe_layers={probe_layers} mirror_cap={args.mirror_cap}", flush=True)

    # 3. Tokenize clean entity-blind train + disjoint val relational corpora
    tr_docs, va_docs = build_clean_relational_corpus(args.n_docs_train, args.n_docs_val)
    all_docs = tr_docs + va_docs
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs: List[List[int]] = []
    for doc in all_docs:
        s = tokenizer.encode(format_qwen4_chat(tokenizer, [{"role": "user", "content": doc}]), add_special_tokens=False)
        seqs.append(s[: args.max_seq_len])
    B = len(seqs)
    B_tr = len(tr_docs)
    T_max = max(len(s) for s in seqs)
    ids = torch.full((B, T_max), pad_id, dtype=torch.long)
    am = torch.zeros((B, T_max), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        am[i, : len(s)] = 1

    # Flat valid token masks for disjoint Train vs Val (skip first 8 template tokens per doc!)
    tr_tok_mask = am.clone()
    tr_tok_mask[B_tr:, :] = 0
    tr_tok_mask[:, :8] = 0
    va_tok_mask = am.clone()
    va_tok_mask[:B_tr, :] = 0
    va_tok_mask[:, :8] = 0

    valid_all = (am.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
    tr_flat_idx = (tr_tok_mask.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
    va_flat_idx = (va_tok_mask.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
    # Map global flat indices into positions within `valid_all`
    inv_map = torch.full((B * T_max,), -1, dtype=torch.long)
    inv_map[valid_all] = torch.arange(valid_all.numel(), dtype=torch.long)
    tr_v_idx = inv_map[tr_flat_idx]
    va_v_idx = inv_map[va_flat_idx]
    N_tr, N_va = int(tr_v_idx.numel()), int(va_v_idx.numel())
    print(f"[phase0] Clean relational corpus: B={B} (tr={B_tr}, va={B - B_tr}), T_max={T_max}, N_tr={N_tr}, N_va={N_va}", flush=True)

    # 4. Stream cleanly L=0..max_probe_L in microbatches through exact purified W3C_L4_NaturalMirror128 oracle!
    mb = 16
    h_cpu = torch.empty((B, T_max, model.HC * model.D), dtype=dt, device="cpu")
    for i0 in range(0, B, mb):
        i1 = min(i0 + mb, B)
        h_cpu[i0:i1] = model.lookup_embed(ids[i0:i1].to(dev)).repeat(1, 1, model.HC).cpu()

    layer_results: List[Dict[str, Any]] = []

    for L in range(max_probe_L + 1):
        tl = time.time()
        layer = model.layers[L]
        gate_w, up_w, down_w = load_quarry_layer_experts(quarry_dir, L, expert_slice=None, device=dev, out_dtype=torch.float32)
        router_w = layer.mlp.gate.weight.float().to(dev)
        ml = m_l4[L]

        is_probe = L in probe_layers
        if is_probe:
            x_all_v = torch.empty((valid_all.numel(), model.D), dtype=torch.float32, device="cpu")
            y_all_v = torch.empty((valid_all.numel(), model.D), dtype=torch.float32, device="cpu")
            rl_all_v = torch.empty((valid_all.numel(), 256), dtype=torch.float32, device="cpu")

        # Propagate all B documents in microbatches through layer L (exact W3C_L4_NaturalMirror128!)
        v_cursor = 0
        for i0 in range(0, B, mb):
            i1 = min(i0 + mb, B)
            ids_b = ids[i0:i1].to(dev)
            am_b = am[i0:i1].to(dev)
            pe_b, idx_m_b, conv_m_b = model._make_pos_and_masks(ids_b, am_b, None)
            hx = h_cpu[i0:i1].to(dev)

            if L == 1 and model.ple_absorber is not None:
                hx = hx + model.ple_absorber(ids_b, hx, model.embed_tokens.weight).to(dt)

            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m_b)
            else:
                a_out, _ = layer.self_attn(a_in, pe_b, attention_mask=idx_m_b, cache=None)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)

            bsz, tlen = ids_b.shape
            m_flat = m_in.reshape(bsz * tlen, model.D)
            v_loc = (am_b.reshape(-1) == 1).nonzero(as_tuple=False).reshape(-1)
            m_v = m_flat[v_loc].float()

            sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)).float()
            y_v = run_surgical_moe_layer(
                m_v, router_w, gate_w, up_w, down_w, ml, mirror_cap=args.mirror_cap, top_k=8
            )

            if is_probe:
                nv = int(v_loc.numel())
                x_all_v[v_cursor : v_cursor + nv] = m_v.cpu()
                y_all_v[v_cursor : v_cursor + nv] = y_v.cpu()
                rl_all_v[v_cursor : v_cursor + nv] = F.linear(m_v, router_w).cpu()
                v_cursor += nv

            y_full = torch.zeros_like(m_flat, dtype=torch.float32)
            y_full[v_loc] = y_v
            comb_out = (y_full + sh_o).to(dt).view(bsz, tlen, model.D)
            h_next = hyper_m + (comb_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            h_cpu[i0:i1] = h_next.cpu()

        if not is_probe:
            del gate_w, up_w, down_w, router_w
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()
            if L % 5 == 0:
                print(f"  [L{L:02d}] propagated ({time.time() - tl:.1f}s)", flush=True)
            continue

        # =====================================================================
        # RUN DECISIVE PHASE-0 RE-INTEGRATION SUITE AT PROBE LAYER `L`!
        # =====================================================================
        x_tr = x_all_v[tr_v_idx]
        y_tr = y_all_v[tr_v_idx]
        rl_tr = rl_all_v[tr_v_idx]
        x_va = x_all_v[va_v_idx]
        y_va = y_all_v[va_v_idx]
        rl_va = rl_all_v[va_v_idx]
        del x_all_v, y_all_v, rl_all_v

        # Independent held-out distribution #2: relabeled tokens from snapshots_4k_bf16.safetensors!
        x_snap = snap_sd["x_in"][L, rel_snap_idx].float()
        rl_snap = F.linear(x_snap.to(dev), router_w).cpu()
        y_snap = run_surgical_moe_layer(
            x_snap.to(dev), router_w, gate_w, up_w, down_w, ml, mirror_cap=args.mirror_cap, top_k=8
        ).cpu()

        # Antithetic Heat-Kernel (`HK_Sigma`) smoothed validation oracle on first 512 val tokens!
        n_hk = min(512, N_va)
        x_va_hk = x_va[:n_hk].to(dev)
        # Anisotropic ellipsoid stencil from train covariance (0 val leakage!)
        cov_tr = (x_tr.double().T @ x_tr.double()) / float(N_tr)
        cov_tr = 0.5 * (cov_tr + cov_tr.T)
        ev_c, vc_c = torch.linalg.eigh(cov_tr)
        ev_c = ev_c.clamp_min(0.0)
        g_gen = torch.Generator(device="cpu").manual_seed(1234 + L)
        z_st = torch.randn((args.hk_pairs, model.D), generator=g_gen, dtype=torch.float64)
        eps_st = (z_st * ev_c.sqrt().unsqueeze(0)) @ vc_c.T  # [hk_pairs, D]
        eps_st = F.normalize(eps_st.float(), dim=-1).to(dev)
        x_hk_n = x_va_hk.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        y_hk_sum = torch.zeros((n_hk, model.D), dtype=torch.float32, device=dev)
        for p_i in range(args.hk_pairs):
            d_eps = float(args.hk_sigma) * x_hk_n * eps_st[p_i : p_i + 1]
            y_hk_sum += run_surgical_moe_layer(
                x_va_hk + d_eps, router_w, gate_w, up_w, down_w, ml, mirror_cap=args.mirror_cap, top_k=8
            )
            y_hk_sum += run_surgical_moe_layer(
                x_va_hk - d_eps, router_w, gate_w, up_w, down_w, ml, mirror_cap=args.mirror_cap, top_k=8
            )
        y_va_hk = (y_hk_sum / float(2 * args.hk_pairs)).cpu()
        hk_vs_raw = eval_field_metrics(y_va[:n_hk], y_va_hk)
        del x_va_hk, y_hk_sum

        res_L: Dict[str, Any] = {
            "L": L,
            "n_l4_neurons": int(ml.sum().item()),
            "n_tr": N_tr,
            "n_va": N_va,
            "hk_smooth_vs_raw_val": hk_vs_raw,
            "methods": {},
        }

        # -----------------------------------------------------------------
        # Baseline 0: OnlyLinear W_0 (0 nonlinear switches!)
        # -----------------------------------------------------------------
        w0_mat, lin_st = solve_linear_ridge_cv(x_tr, y_tr, x_va, y_va, compute_device=dev)
        y_va_lin = F.linear(x_va, w0_mat)
        y_snap_lin = F.linear(x_snap, w0_mat)
        res_L["methods"]["Baseline_OnlyLinear"] = {
            "cv": lin_st,
            "val": eval_field_metrics(y_va, y_va_lin),
            "val_vs_hk": eval_field_metrics(y_va_hk, y_va_lin[:n_hk]),
            "snap4k": eval_field_metrics(y_snap, y_snap_lin),
        }

        r_tr = y_tr - F.linear(x_tr, w0_mat)
        r_va = y_va - y_va_lin

        # Helper to evaluate any basis selection + mode
        def _eval_reint(
            tag: str,
            e_idx: torch.Tensor,
            c_idx: torch.Tensor,
            mode: str,
            chart_temp: float = 2.0,
            top_k: int = 0,
            use_w0: bool = True,
            eval_raw_old_d: bool = False,
        ) -> Dict[str, Any]:
            wg_s = gate_w[e_idx.to(dev), c_idx.to(dev)].contiguous()
            wu_s = up_w[e_idx.to(dev), c_idx.to(dev)].contiguous()
            cm_tr = compute_chart_weights(rl_tr, mode, chart_temp=chart_temp, top_k=top_k)
            cm_va = compute_chart_weights(rl_va, mode, chart_temp=chart_temp, top_k=top_k)
            cm_sn = compute_chart_weights(rl_snap, mode, chart_temp=chart_temp, top_k=top_k)
            psi_tr = build_switch_features(x_tr, wg_s, wu_s, mirror_cap=args.mirror_cap, chart_mat=cm_tr, parent_idx=e_idx)
            psi_va = build_switch_features(x_va, wg_s, wu_s, mirror_cap=args.mirror_cap, chart_mat=cm_va, parent_idx=e_idx)
            psi_sn = build_switch_features(x_snap, wg_s, wu_s, mirror_cap=args.mirror_cap, chart_mat=cm_sn, parent_idx=e_idx)

            if eval_raw_old_d:
                wd_old = down_w[e_idx.to(dev), :, c_idx.to(dev)].T.cpu().contiguous()  # [D, M]
                p_va = F.linear(psi_va, wd_old)
                p_sn = F.linear(psi_sn, wd_old)
                out = {
                    "M": int(e_idx.numel()),
                    "val": eval_field_metrics(y_va, p_va),
                    "val_vs_hk": eval_field_metrics(y_va_hk, p_va[:n_hk]),
                    "snap4k": eval_field_metrics(y_snap, p_sn),
                }
                res_L["methods"][tag] = out
                return out

            if use_w0:
                w0_s, d_mat, cv_st = solve_joint_fwl_ridge_cv(
                    x_tr, psi_tr, y_tr, x_va, psi_va, y_va, w0_mat, lin_st["best_rel_lam"], compute_device=dev
                )
                p_va = F.linear(x_va, w0_s) + F.linear(psi_va, d_mat)
                p_sn = F.linear(x_snap, w0_s) + F.linear(psi_sn, d_mat)
            else:
                d_mat, cv_st = solve_linear_ridge_cv(psi_tr, y_tr, psi_va, y_va, compute_device=dev)
                p_va = F.linear(psi_va, d_mat)
                p_sn = F.linear(psi_sn, d_mat)
            out = {
                "M": int(e_idx.numel()),
                "cv_residual": cv_st,
                "val": eval_field_metrics(y_va, p_va),
                "val_vs_hk": eval_field_metrics(y_va_hk, p_va[:n_hk]),
                "snap4k": eval_field_metrics(y_snap, p_sn),
            }
            res_L["methods"][tag] = out
            return out

        # -----------------------------------------------------------------
        # Baseline 1 & 2: `< 3B` Static 256-Room Slice (`M=3,545` raw D & re-solved D!)
        # -----------------------------------------------------------------
        e_bal_3545, c_bal_3545 = select_balanced_switches(ml, sc_cond[L], m_total=3545)
        _eval_reint("Baseline_Static256_RawD_3545", e_bal_3545, c_bal_3545, "router_gated", top_k=8, use_w0=False, eval_raw_old_d=True)
        _eval_reint("Baseline_Static256_ResolvedD_2850", e_bal_3545[:2850], c_bal_3545[:2850], "router_gated", top_k=8, use_w0=True)

        # -----------------------------------------------------------------
        # Core Tests: Unwalled (`s=1`) vs Soft-Chart (`0.02B` smooth router chart!)
        # -----------------------------------------------------------------
        e_bal_2850, c_bal_2850 = select_balanced_switches(ml, sc_cond[L], m_total=2850)
        _eval_reint("ReInt_Unwalled_Balanced_2850", e_bal_2850, c_bal_2850, "unwalled", use_w0=True)
        _eval_reint("ReInt_Unwalled_Balanced_3545_NoW0", e_bal_3545, c_bal_3545, "unwalled", use_w0=False)

        # Target-Aligned Functional Leverage Selection (strictly on train split!)
        sub_n = min(4096, N_tr)
        step_sub = max(1, N_tr // sub_n)
        x_sub = x_tr[::step_sub][:sub_n]
        r_sub = r_tr[::step_sub][:sub_n]
        rl_sub = rl_tr[::step_sub][:sub_n]

        e_aln_u, c_aln_u = select_target_aligned_switches(
            x_sub, r_sub, gate_w, up_w, ml, m_total=2850, mirror_cap=args.mirror_cap, chart_mat_sub=None, dev=dev
        )
        _eval_reint("ReInt_Unwalled_Aligned_2850", e_aln_u, c_aln_u, "unwalled", use_w0=True)

        # Soft-Chart family (0 of 256 rooms stored; frozen 0.02B smooth router chart!)
        _eval_reint("ReInt_SoftChart_Bal_T2.0_2850", e_bal_2850, c_bal_2850, "soft_chart", chart_temp=2.0, top_k=0, use_w0=True)
        _eval_reint("ReInt_SoftChart_Bal_T1.0_2850", e_bal_2850, c_bal_2850, "soft_chart", chart_temp=1.0, top_k=0, use_w0=True)
        _eval_reint("ReInt_SoftChart_Bal_Top32_T2.0_2850", e_bal_2850, c_bal_2850, "soft_chart", chart_temp=2.0, top_k=32, use_w0=True)

        cm_sub_t1 = compute_chart_weights(rl_sub, "soft_chart", chart_temp=1.0, top_k=0)
        e_aln_sc, c_aln_sc = select_target_aligned_switches(
            x_sub, r_sub, gate_w, up_w, ml, m_total=2850, mirror_cap=args.mirror_cap, chart_mat_sub=cm_sub_t1, dev=dev
        )
        _eval_reint("ReInt_SoftChart_Aln_T1.0_2850", e_aln_sc, c_aln_sc, "soft_chart", chart_temp=1.0, top_k=0, use_w0=True)

        # M-scaling curve on the two flagship modes (`L19` & `L35` for speed!)
        if L in (19, 35):
            for m_k in (512, 1024, 2048):
                ek, ck = select_balanced_switches(ml, sc_cond[L], m_total=m_k)
                _eval_reint(f"Scale_Unwalled_M{m_k}", ek, ck, "unwalled", use_w0=True)
                _eval_reint(f"Scale_SoftChartT1_M{m_k}", ek, ck, "soft_chart", chart_temp=1.0, top_k=0, use_w0=True)

        layer_results.append(res_L)

        # Print compact live summary row
        m = res_L["methods"]
        print(
            f"[L{L:02d} ({time.time() - tl:.1f}s)] "
            f"Lin={m['Baseline_OnlyLinear']['val']['r2']:.3f} | "
            f"Stat256_Raw={m['Baseline_Static256_RawD_3545']['val']['r2']:.3f} | "
            f"Stat256_Res={m['Baseline_Static256_ResolvedD_2850']['val']['r2']:.3f} | "
            f"Unw_Bal={m['ReInt_Unwalled_Balanced_2850']['val']['r2']:.3f} (hk={m['ReInt_Unwalled_Balanced_2850']['val_vs_hk']['r2']:.3f}, sn={m['ReInt_Unwalled_Balanced_2850']['snap4k']['r2']:.3f}) | "
            f"Unw_Aln={m['ReInt_Unwalled_Aligned_2850']['val']['r2']:.3f} | "
            f"SC_T2={m['ReInt_SoftChart_Bal_T2.0_2850']['val']['r2']:.3f} | "
            f"SC_T1={m['ReInt_SoftChart_Bal_T1.0_2850']['val']['r2']:.3f} | "
            f"SC_Aln_T1={m['ReInt_SoftChart_Aln_T1.0_2850']['val']['r2']:.3f} | "
            f"SC_Top32={m['ReInt_SoftChart_Bal_Top32_T2.0_2850']['val']['r2']:.3f}",
            flush=True,
        )

        del gate_w, up_w, down_w, router_w, x_tr, y_tr, rl_tr, x_va, y_va, rl_va, x_snap, y_snap, rl_snap
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()

    # Aggregate mean metrics across all probed layers
    agg: Dict[str, Dict[str, float]] = {}
    core_keys = [
        "Baseline_OnlyLinear",
        "Baseline_Static256_RawD_3545",
        "Baseline_Static256_ResolvedD_2850",
        "ReInt_Unwalled_Balanced_2850",
        "ReInt_Unwalled_Balanced_3545_NoW0",
        "ReInt_Unwalled_Aligned_2850",
        "ReInt_SoftChart_Bal_T2.0_2850",
        "ReInt_SoftChart_Bal_T1.0_2850",
        "ReInt_SoftChart_Bal_Top32_T2.0_2850",
        "ReInt_SoftChart_Aln_T1.0_2850",
    ]
    for k in core_keys:
        vals = [r["methods"][k] for r in layer_results if k in r["methods"]]
        if not vals:
            continue
        agg[k] = {
            "mean_val_r2": round(sum(v["val"]["r2"] for v in vals) / len(vals), 4),
            "mean_val_cos": round(sum(v["val"]["cos"] for v in vals) / len(vals), 4),
            "mean_hk_r2": round(sum(v["val_vs_hk"]["r2"] for v in vals) / len(vals), 4),
            "mean_snap4k_r2": round(sum(v["snap4k"]["r2"] for v in vals) / len(vals), 4),
        }

    report = {
        "status": "ok",
        "training_steps": 0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": str(dev),
        "mirror_cap": args.mirror_cap,
        "hk_sigma": args.hk_sigma,
        "n_tr": N_tr,
        "n_va": N_va,
        "probe_layers": probe_layers,
        "aggregate": agg,
        "layers": layer_results,
    }
    out_p = Path(args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print("\n=== PHASE-0 AGGREGATE SUMMARY ===")
    for k, v in agg.items():
        print(f"  {k:<38} val_R2={v['mean_val_r2']:+.4f}  cos={v['mean_val_cos']:.4f}  hk_R2={v['mean_hk_r2']:+.4f}  snap4k_R2={v['mean_snap4k_r2']:+.4f}")
    print(f"[phase0] Saved -> {out_p} in {report['elapsed_min']} min.", flush=True)


if __name__ == "__main__":
    main()
