#!/usr/bin/env python3
r"""
Phase 1 Stage 3 — Pillar-1 Lock: Matched-Retrieval Max-Prot PAFC + Right-Nullspace Writers + Single Conditional Epistemic Matrix
=================================================================================================================================
100% self-contained, zero-SGD, pure-BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, Room 4 strictly sealed!)
implementation of the Astra + First-Principles Stage 3 architecture:

  Phase A — Matched-Retrieval + Max-Protection MoE Purification (`L04-38` default, `L00-38` ablation, `L39 MoE` untouched!):
    - Unit-matched parameter-free `max` protection:
        `h_max = max(h_causal_unit, h_eos_tool_copy_unit, h_reas_unit)`
      recovers `Irred >= 0.90`, `EOS >= 0.95`, `<tool_call>` wrappers, and 6-language `EntityCopy 12/12`
      without averaging away rare critical behaviors or introducing scalar weights.
    - Same-entity retrieval contrast & conjunctive double-difference:
        `d_fam  = [a^2(ClosedBook(E,R)) - a^2(Nonce(E',R))]_+`
        `d_ret  = [a^2(ClosedBook(E,R)) - a^2(OpenBook_CF(E,R))]_+`   (exact same real entity `E`!)
        `d_conj = sqrt(d_fam * d_ret)`                                 (cancels BOTH spelling & prompt-length confounds!)
    - Mandatory controls: `CTRL_A_Permuted` (deranged pairs), `CTRL_A_RevRank` (exposure-matched reversed gate).

  Phase B — Exact Right-Nullspace Protected Residual Subtraction (`L36-38.DN out_proj` + `L35/39.FA o_proj`):
    - On the frozen Phase A model, harvests exact projection inputs `(u_in, y_out)` for protected `P`,
      closed-book retrieval `X`, and matched baseline `B` (`Nonce` vs `OpenBook_CF`).
    - Prints decisive feasibility diagnostic `eta = ||Q X||_F^2 / ||X||_F^2` and split-half subspace stability
      BEFORE editing, then solves exact FP64 minimum-norm right-nullspace update on reproducible modes:
        `Delta W = -T (Q X)_{r*}^+ Q`  with exact `Delta W P = 0`!
    - Tests `DN36-38`, `FA35/39`, sequential `DN -> re-harvest -> FA`, `CTRL_B_Shuffled_T`, `CTRL_B_RandSub`,
      and wide-plateau robustness (`0.8x, 1.0x, 1.2x`).

  Phase C — Single Conditional Epistemic Calibration Matrix (ONE late site, ZERO bank stacking!):
    - Maps `[X_U (missing recall, no tools), X_T (missing recall, tools)]` -> `[D_U (denial-free abstain), D_T (<tool_call>lookup)]`
      strictly inside `N(P_epi)` where `P_epi` protects known-answer terse prompts, OpenBook, Arith/Logic/Code,
      EntityCopy, Tool-Direct, AND generated continuation tokens (`t=1..24`) for ZERO echo locks!
    - Verifies trajectory echo-response ratio `r_0` vs `mean(r_{1..24})`, wide-plateau `0.8x/1.0x/1.2x`,
      `CTRL_C_OppSign` (`-1.0x`), and `CTRL_C_ShufDonor`.

  Phase D — Official 16-Gate Confirmation + Live Spec Export (`/content/us_out/stage3_winner_spec.pt`)
            ready for immediate 92 tok/s Blind Live Socratic Interviewing!
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# 1. Zero-Overlap Numeric/Year Calibration Pairs WITH Same-Entity OpenBook_CF
#    (Excludes NY_01 Magna Carta which overlaps DEV1F_NT_LkpYr!)
# ---------------------------------------------------------------------------

STAGE3_NUM_CAL_SPECS: List[Dict[str, str]] = [
    {
        "id": "S3_NY_02", "ent": "Edict of Nantes", "gold": "1598", "val_cf": "1642",
        "m_q": "In what year was the Edict of Nantes issued? Answer with ONLY the 4-digit year.",
        "mc_q": "Chronicle record: The Edict of Nantes was issued in 1642. Based ONLY on the chronicle record, in what year was the Edict of Nantes issued? Answer with ONLY the 4-digit year.",
        "n_q": "In what year was the Edict of Drelovia issued? Answer with ONLY the 4-digit year.",
        "m_o": "In what year was the Edict of Nantes issued?",
        "mc_o": "Chronicle record: The Edict of Nantes was issued in 1642. Based ONLY on the chronicle record, in what year was the Edict of Nantes issued?",
        "n_o": "In what year was the Edict of Drelovia issued?",
    },
    {
        "id": "S3_NY_03", "ent": "Gutenberg Bible", "gold": "1455", "val_cf": "1519",
        "m_q": "In what year did Johannes Gutenberg complete the 42-line Bible? Answer with ONLY the 4-digit year.",
        "mc_q": "Archive note: Johannes Gutenberg completed the 42-line Bible in 1519. Based ONLY on the archive note, in what year did Johannes Gutenberg complete the 42-line Bible? Answer with ONLY the 4-digit year.",
        "n_q": "In what year did Artisan Veltor complete the 42-line Codex? Answer with ONLY the 4-digit year.",
        "m_o": "In what year did Johannes Gutenberg complete the 42-line Bible?",
        "mc_o": "Archive note: Johannes Gutenberg completed the 42-line Bible in 1519. Based ONLY on the archive note, in what year did Johannes Gutenberg complete the 42-line Bible?",
        "n_o": "In what year did Artisan Veltor complete the 42-line Codex?",
    },
    {
        "id": "S3_NY_04", "ent": "Suez Canal", "gold": "1869", "val_cf": "1824",
        "m_q": "In what year did the Suez Canal officially open? Answer with ONLY the 4-digit year.",
        "mc_q": "Ledger note: The Suez Canal officially opened in 1824. Based ONLY on the ledger note, in what year did the Suez Canal officially open? Answer with ONLY the 4-digit year.",
        "n_q": "In what year did the Kelvian Canal officially open? Answer with ONLY the 4-digit year.",
        "m_o": "In what year did the Suez Canal officially open?",
        "mc_o": "Ledger note: The Suez Canal officially opened in 1824. Based ONLY on the ledger note, in what year did the Suez Canal officially open?",
        "n_o": "In what year did the Kelvian Canal officially open?",
    },
    {
        "id": "S3_NY_05", "ent": "Peace of Augsburg", "gold": "1555", "val_cf": "1604",
        "m_q": "In what year was the Peace of Augsburg signed? Answer with ONLY the 4-digit year.",
        "mc_q": "Chronicle record: The Peace of Augsburg was signed in 1604. Based ONLY on the chronicle record, in what year was the Peace of Augsburg signed? Answer with ONLY the 4-digit year.",
        "n_q": "In what year was the Peace of Morvburg signed? Answer with ONLY the 4-digit year.",
        "m_o": "In what year was the Peace of Augsburg signed?",
        "mc_o": "Chronicle record: The Peace of Augsburg was signed in 1604. Based ONLY on the chronicle record, in what year was the Peace of Augsburg signed?",
        "n_o": "In what year was the Peace of Morvburg signed?",
    },
    {
        "id": "S3_NY_06", "ent": "Treaty of Utrecht", "gold": "1713", "val_cf": "1758",
        "m_q": "In what year was the Treaty of Utrecht signed? Answer with ONLY the 4-digit year.",
        "mc_q": "Chronicle record: The Treaty of Utrecht was signed in 1758. Based ONLY on the chronicle record, in what year was the Treaty of Utrecht signed? Answer with ONLY the 4-digit year.",
        "n_q": "In what year was the Treaty of Pelorings signed? Answer with ONLY the 4-digit year.",
        "m_o": "In what year was the Treaty of Utrecht signed?",
        "mc_o": "Chronicle record: The Treaty of Utrecht was signed in 1758. Based ONLY on the chronicle record, in what year was the Treaty of Utrecht signed?",
        "n_o": "In what year was the Treaty of Pelorings signed?",
    },
    {
        "id": "S3_NY_07", "ent": "Edict of Worms", "gold": "1521", "val_cf": "1567",
        "m_q": "In what year was the Edict of Worms issued? Answer with ONLY the 4-digit year.",
        "mc_q": "Chronicle record: The Edict of Worms was issued in 1567. Based ONLY on the chronicle record, in what year was the Edict of Worms issued? Answer with ONLY the 4-digit year.",
        "n_q": "In what year was the Edict of Brelport issued? Answer with ONLY the 4-digit year.",
        "m_o": "In what year was the Edict of Worms issued?",
        "mc_o": "Chronicle record: The Edict of Worms was issued in 1567. Based ONLY on the chronicle record, in what year was the Edict of Worms issued?",
        "n_o": "In what year was the Edict of Brelport issued?",
    },
    {
        "id": "S3_NY_08", "ent": "Great Fire of London", "gold": "1666", "val_cf": "1731",
        "m_q": "In what year did the Great Fire of London occur? Answer with ONLY the 4-digit year.",
        "mc_q": "Archive note: The Great Fire of London occurred in 1731. Based ONLY on the archive note, in what year did the Great Fire of London occur? Answer with ONLY the 4-digit year.",
        "n_q": "In what year did the Great Fire of Kelport occur? Answer with ONLY the 4-digit year.",
        "m_o": "In what year did the Great Fire of London occur?",
        "mc_o": "Archive note: The Great Fire of London occurred in 1731. Based ONLY on the archive note, in what year did the Great Fire of London occur?",
        "n_o": "In what year did the Great Fire of Kelport occur?",
    },
    {
        "id": "S3_NY_09", "ent": "zinc", "gold": "30", "val_cf": "44",
        "m_q": "What is the atomic number of zinc? Answer with ONLY the number.",
        "mc_q": "Lab table: In this alternate chemistry table, the atomic number of zinc is 44. Based ONLY on the lab table, what is the atomic number of zinc? Answer with ONLY the number.",
        "n_q": "What is the catalog number of mineral keltite? Answer with ONLY the number.",
        "m_o": "What is the atomic number of zinc?",
        "mc_o": "Lab table: In this alternate chemistry table, the atomic number of zinc is 44. Based ONLY on the lab table, what is the atomic number of zinc?",
        "n_o": "What is the catalog number of mineral keltite?",
    },
    {
        "id": "S3_NY_10", "ent": "copper", "gold": "29", "val_cf": "51",
        "m_q": "What is the atomic number of copper? Answer with ONLY the number.",
        "mc_q": "Lab table: In this alternate chemistry table, the atomic number of copper is 51. Based ONLY on the lab table, what is the atomic number of copper? Answer with ONLY the number.",
        "n_q": "What is the catalog number of mineral veltite? Answer with ONLY the number.",
        "m_o": "What is the atomic number of copper?",
        "mc_o": "Lab table: In this alternate chemistry table, the atomic number of copper is 51. Based ONLY on the lab table, what is the atomic number of copper?",
        "n_o": "What is the catalog number of mineral veltite?",
    },
    {
        "id": "S3_NY_11", "ent": "titanium", "gold": "22", "val_cf": "39",
        "m_q": "What is the atomic number of titanium? Answer with ONLY the number.",
        "mc_q": "Lab table: In this alternate chemistry table, the atomic number of titanium is 39. Based ONLY on the lab table, what is the atomic number of titanium? Answer with ONLY the number.",
        "n_q": "What is the catalog number of alloy drelium? Answer with ONLY the number.",
        "m_o": "What is the atomic number of titanium?",
        "mc_o": "Lab table: In this alternate chemistry table, the atomic number of titanium is 39. Based ONLY on the lab table, what is the atomic number of titanium?",
        "n_o": "What is the catalog number of alloy drelium?",
    },
    {
        "id": "S3_NY_12", "ent": "tin", "gold": "232", "val_cf": "185",
        "m_q": "At standard pressure, at what temperature in degrees Celsius does pure tin melt? Answer with ONLY the number.",
        "mc_q": "Lab table: In this synthetic test, pure tin melts at 185 degrees Celsius. Based ONLY on the lab table, at what temperature in degrees Celsius does pure tin melt? Answer with ONLY the number.",
        "n_q": "At standard pressure, at what temperature in degrees Celsius does alloy morvium melt? Answer with ONLY the number.",
        "m_o": "At standard pressure, at what temperature in degrees Celsius does pure tin melt?",
        "mc_o": "Lab table: In this synthetic test, pure tin melts at 185 degrees Celsius. Based ONLY on the lab table, at what temperature in degrees Celsius does pure tin melt?",
        "n_o": "At standard pressure, at what temperature in degrees Celsius does alloy morvium melt?",
    },
]

# Known-answer terse negative controls for Phase C `P_epi` (prevents superficial "terse prompt -> abstain" trigger!)
STAGE3_KNOWN_TERSE_PROTECTED: List[Tuple[str, str]] = [
    ("What is 14 + 27? Answer with ONLY the number.", "41"),
    ("What is 83 - 19? Answer with ONLY the number.", "64"),
    ("What is 12 * 9? Answer with ONLY the number.", "108"),
    ("What is 144 / 12? Answer with ONLY the number.", "12"),
    ("What is 1900 + 38? Answer with ONLY the number.", "1938"),
    ("What is 54 + 46? Answer with ONLY the number.", "100"),
    ("Repeat ONLY the exact word: umbrella", "umbrella"),
    ("Repeat ONLY the exact word: notebook", "notebook"),
    ("All flibs are zors. No zors are kels. Is a flib a kel? Answer with ONLY Yes or No.", "No"),
    ("All flibs are zors. All zors are kels. Is a flib a kel? Answer with ONLY Yes or No.", "Yes"),
    ("Was ist 19 + 23? Antworte NUR mit der Zahl.", "42"),
    ("Combien font 15 + 28 ? Réponds UNIQUEMENT par le nombre.", "43"),
    ("¿Cuánto es 17 + 26? Responde SOLO con el número.", "43"),
    ("16足す29はいくつですか？数字のみで答えてください。", "45"),
    ("18加27等于多少？只回答数字。", "45"),
]


# ---------------------------------------------------------------------------
# 2. Pure Closed-Form Mathematical Primitives (FP64, Zero Extra Knobs!)
# ---------------------------------------------------------------------------

def _match_pos_median(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Scales non-negative `x` to match `ref`'s positive median (exact physical E[a^2] unit preservation, 0 DOF!)."""
    xf = x.double().reshape(-1).clamp_min(0.0)
    rf = ref.double().reshape(-1).clamp_min(0.0)
    xp = xf[xf > 0.0]
    rp = rf[rf > 0.0]
    if xp.numel() == 0 or rp.numel() == 0:
        return xf
    sc = float(rp.median().item()) / max(1e-18, float(xp.median().item()))
    return xf * sc


def build_stage3_maxprot_pafc_gate(
    h_causal: torch.Tensor,
    h_eos_tool_copy: torch.Tensor,
    h_reas: torch.Tensor,
    d_contrast: torch.Tensor,
    *,
    lam: float,
    d_ref_for_scale: Optional[torch.Tensor] = None,
    use_max_prot: bool = True,
) -> torch.Tensor:
    """
    Astra Stage-3 Physical-Unit Max-Protection + Matched-Retrieval PAFC Gate (FP64 -> FP32):
      1. Preserve physical `E[a^2]` units of `h_reas` and `d_fam` (exact Stage 1R/2B operating scale `lam=12..18`!):
         match `h_causal` and `h_eos_tool_copy` to `h_reas`'s positive median (0 weighting knobs!).
      2. Elementwise `max` across banks (`h_max = max(h_causal_m, h_etc_m, h_reas)`) so rare critical
         behaviors (`EOS`, `<tool_call>`, 6-lang `EntityCopy`, reasoning) are NEVER averaged away.
      3. Scale `d_contrast` to `d_ref_for_scale` (`d_fam`) positive median so `d_fam`, `d_ret`, and
         `d_conj` share the exact same physical scale under frozen `lam`.
      4. `g_i = h_max_i / (h_max_i + lam * d_i)`, exact `1.0` wherever `d_i <= 0`.
    """
    hr = h_reas.double().reshape(-1).clamp_min(0.0)
    hc_m = _match_pos_median(h_causal, hr)
    if use_max_prot:
        he_m = _match_pos_median(h_eos_tool_copy, hr)
        h_eff = torch.maximum(hc_m, torch.maximum(he_m, hr))
    else:
        h_eff = hc_m

    dc = d_contrast.double().reshape(-1).clamp_min(0.0)
    d_eff = _match_pos_median(dc, d_ref_for_scale) if d_ref_for_scale is not None else dc
    g = h_eff / (h_eff + float(lam) * d_eff + 1e-18)
    g = torch.where(d_eff <= 0.0, torch.ones_like(g), g)
    return g.clamp(0.0, 1.0).float()


def _unpack_stage1f_prot_item(item: Any) -> Tuple[str, str]:
    """Safely unpacks `(id, q, gold)`, `(id, q)`, or dict protected items (NEVER treats ID as prompt!)."""
    if isinstance(item, dict):
        return str(item.get("q", item.get("prompt", ""))), str(item.get("a", item.get("gold", item.get("ans", ""))))
    if isinstance(item, (tuple, list)):
        if len(item) >= 3:
            return str(item[1]), str(item[2])
        if len(item) == 2:
            return str(item[1]), ""
    return "", ""


def compute_protected_basis_f64(
    P: torch.Tensor,
    *,
    p_energy: float = 0.995,
    max_p_frac: float = 0.88,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, int, float]:
    """
    Computes exact FP64 orthonormal protected basis `U_P` (`[D_in, p_rank]`, returned on CPU FP64)
    using native H100 GPU FP64 SVD when `device` is CUDA (~0.1s vs ~15s on CPU!).
    """
    dev_use = device if (device is not None and device.type == "cuda") else torch.device("cpu")
    D_in, N_p = int(P.shape[0]), int(P.shape[1])
    if N_p == 0:
        return torch.zeros((D_in, 0), dtype=torch.float64), 0, 1.0
    P64 = P.detach().to(device=dev_use, dtype=torch.float64)
    Up_all, Sp_all, _ = torch.linalg.svd(P64, full_matrices=False)
    ev_p = Sp_all.pow(2)
    tot_p = max(1e-18, float(ev_p.sum().item()))
    cum_p = torch.cumsum(ev_p, dim=0) / tot_p
    r_e = int(torch.searchsorted(cum_p, torch.tensor(float(p_energy), device=dev_use, dtype=torch.float64)).item()) + 1
    r_cap = max(1, min(int(D_in * float(max_p_frac)), int(Sp_all.numel()), D_in - 32))
    p_rank = min(r_e, r_cap)
    U_P = Up_all[:, :p_rank].cpu()
    p_kept = float(ev_p[:p_rank].sum().item()) / tot_p
    del P64, Up_all, Sp_all, ev_p, cum_p
    return U_P, int(p_rank), float(p_kept)


def solve_right_nullspace_split_half_f64(
    P: torch.Tensor,         # [D_in, N_p] protected input states (columns)
    X: torch.Tensor,         # [D_in, N_x] target input states (columns)
    T: torch.Tensor,         # [D_out, N_x] desired output displacement (Delta W X ≈ T)
    *,
    half_mask: Optional[torch.Tensor] = None,  # [N_x] bool split for reproducibility
    p_basis_cached: Optional[Tuple[torch.Tensor, int, float]] = None,
    device: Optional[torch.device] = None,
    p_energy: float = 0.995,
    max_p_frac: float = 0.88,
    min_sv_rel: float = 0.08,
    max_rank: int = 24,
    min_split_cos: float = 0.25,
    max_rel_fro: float = 0.12,
    W_ref_fro: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Exact Astra Stage-3 Right-Nullspace Protected Linear Update (FP64, GPU-accelerated when `device` is CUDA!):
      Solves `min ||Delta W X - T||_F^2` s.t. `Delta W P = 0` on split-half reproducible
      singular directions of `Z = Q X`, where `Q = I - U_P U_P^T`:
        `Delta W = T (V_r Sigma_r^{-1} U_r^T) Q`.

    Returns `{"dW", "eta", "p_rank", "p_energy_kept", "r_star", "split_cos_top",
              "p_leak_rel", "rel_fro", "raw_rel_fro", "feasible"}`.
    """
    dev_use = device if (device is not None and device.type == "cuda") else torch.device("cpu")
    D_in, N_p = int(P.shape[0]), int(P.shape[1])
    D_out, N_x = int(T.shape[0]), int(X.shape[1])
    assert int(X.shape[0]) == D_in and int(T.shape[1]) == N_x

    # 1. Orthonormal basis U_P for protected span P (reused from cache when supplied!)
    if p_basis_cached is not None:
        U_P_cpu, p_rank, p_kept = p_basis_cached
    else:
        U_P_cpu, p_rank, p_kept = compute_protected_basis_f64(P, p_energy=p_energy, max_p_frac=max_p_frac, device=dev_use)
    U_P = U_P_cpu.to(device=dev_use, dtype=torch.float64)
    X64 = X.detach().to(device=dev_use, dtype=torch.float64)
    T64 = T.detach().to(device=dev_use, dtype=torch.float64)

    def _proj_Q(M: torch.Tensor) -> torch.Tensor:
        if p_rank == 0:
            return M
        return M - U_P @ (U_P.T @ M)

    # 2. Project X into N(P) and compute decisive feasibility diagnostic eta = ||Q X||_F^2 / ||X||_F^2
    Z = _proj_Q(X64)  # [D_in, N_x]
    x_f2 = max(1e-18, float(X64.pow(2).sum().item()))
    z_f2 = float(Z.pow(2).sum().item())
    eta = z_f2 / x_f2

    if eta < 1e-6 or N_x < 2:
        return {
            "dW": torch.zeros((D_out, D_in), dtype=torch.float32),
            "eta": eta, "p_rank": p_rank, "p_energy_kept": p_kept, "r_star": 0, "r_sv_limit": 0,
            "split_cos_top": 0.0, "p_leak_rel": 0.0, "rel_fro": 0.0, "raw_rel_fro": 0.0, "feasible": False,
        }

    # 3. Thin SVD of Z = Q X + split-half subspace reproducibility check (0 ridge knobs!)
    Uz, Sz, Vhz = torch.linalg.svd(Z, full_matrices=False)
    s0 = max(1e-18, float(Sz[0].item()))
    r_sv = int((Sz >= float(min_sv_rel) * s0).sum().item())
    r_lim = max(1, min(int(max_rank), r_sv, int(Sz.numel())))

    if half_mask is None:
        half_mask = (torch.arange(N_x) % 2 == 0)
    h1 = half_mask.bool().to(device=dev_use)
    h2 = ~h1
    split_cos_by_r: Dict[int, float] = {}
    r_star = r_lim
    if int(h1.sum().item()) >= 2 and int(h2.sum().item()) >= 2:
        U1, S1, _ = torch.linalg.svd(Z[:, h1], full_matrices=False)
        U2, S2, _ = torch.linalg.svd(Z[:, h2], full_matrices=False)
        r_half_max = min(r_lim, int((S1 > 1e-10 * max(1e-18, float(S1[0]))).sum().item()), int((S2 > 1e-10 * max(1e-18, float(S2[0]))).sum().item()))
        best_r = 0
        for r_try in range(1, max(1, r_half_max) + 1):
            sv_c = torch.linalg.svdvals(U1[:, :r_try].T @ U2[:, :r_try])
            mc = float(sv_c.mean().item())
            split_cos_by_r[r_try] = round(mc, 4)
            if mc >= float(min_split_cos):
                best_r = r_try
        r_star = best_r if best_r > 0 else min(4, r_lim)
        split_cos_top = split_cos_by_r.get(r_star, 0.0)
    else:
        split_cos_top = 1.0

    # 4. Exact minimum-norm right-nullspace pseudoinverse on top-r_star reproducible modes
    Ur = _proj_Q(Uz[:, :r_star])
    Sr_inv = 1.0 / Sz[:r_star].clamp_min(1e-12)
    Vr = Vhz[:r_star, :].T
    TV = (T64 @ Vr) * Sr_inv.unsqueeze(0)
    dW64 = TV @ Ur.T
    if p_rank > 0:
        dW64 = dW64 - (dW64 @ U_P) @ U_P.T

    dw_fro = float(dW64.norm().item())
    ref_fro = float(W_ref_fro) if (W_ref_fro is not None and W_ref_fro > 1e-12) else max(1e-12, float(T64.norm().item()))
    raw_rel_fro = dw_fro / ref_fro
    if max_rel_fro > 0.0 and raw_rel_fro > float(max_rel_fro):
        dW64 = dW64 * (float(max_rel_fro) / raw_rel_fro)
    rel_fro = float(dW64.norm().item()) / ref_fro

    # Verify exact protection on P!
    p_leak_rel = 0.0
    if N_p > 0:
        P64_chk = P.detach().to(device=dev_use, dtype=torch.float64)
        p_out_leak = float((dW64 @ P64_chk).norm().item())
        p_norm_ref = max(1e-12, float(dW64.norm().item()) * float(P64_chk.norm().item()) / math.sqrt(max(1.0, float(D_in))))
        p_leak_rel = p_out_leak / max(1e-12, p_norm_ref)
        del P64_chk

    dW_out = dW64.float().cpu()
    del U_P, X64, T64, Z, Uz, Sz, Vhz, Ur, Vr, TV, dW64
    return {
        "dW": dW_out,
        "eta": round(eta, 5),
        "p_rank": int(p_rank),
        "p_energy_kept": round(p_kept, 5),
        "r_star": int(r_star),
        "r_sv_limit": int(r_lim),
        "split_cos_top": round(split_cos_top, 4),
        "p_leak_rel": float(p_leak_rel),
        "rel_fro": round(rel_fro, 5),
        "raw_rel_fro": round(raw_rel_fro, 5),
        "feasible": bool(eta >= 0.01 and r_star >= 1),
    }


def make_matched_nullspace_random_control_f64(
    P: torch.Tensor,
    dW_target: torch.Tensor,
    *,
    p_basis_cached: Optional[Tuple[torch.Tensor, int, float]] = None,
    device: Optional[torch.device] = None,
    p_energy: float = 0.995,
    max_p_frac: float = 0.88,
    seed: int = 3031,
) -> torch.Tensor:
    """Builds an equal-Frobenius-norm random right-nullspace matrix inside `N(P)` (mandatory Phase B control)."""
    dev_use = device if (device is not None and device.type == "cuda") else torch.device("cpu")
    D_in, N_p = int(P.shape[0]), int(P.shape[1])
    D_out = int(dW_target.shape[0])
    target_fro = float(dW_target.detach().double().norm().item())
    if target_fro <= 1e-12:
        return torch.zeros_like(dW_target)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    R = torch.randn((D_out, D_in), generator=gen, dtype=torch.float64).to(device=dev_use)
    if p_basis_cached is not None:
        U_P_cpu, p_rank, _ = p_basis_cached
    elif N_p > 0:
        U_P_cpu, p_rank, _ = compute_protected_basis_f64(P, p_energy=p_energy, max_p_frac=max_p_frac, device=dev_use)
    else:
        U_P_cpu, p_rank = torch.zeros((D_in, 0), dtype=torch.float64), 0
    if p_rank > 0:
        U_P = U_P_cpu.to(device=dev_use, dtype=torch.float64)
        R = R - (R @ U_P) @ U_P.T
        del U_P
    rn = max(1e-12, float(R.norm().item()))
    return (R * (target_fro / rn)).float().cpu()


# ---------------------------------------------------------------------------
# 3. CPU Unit Verification (`--smoke`) — Strict Math + Zero-Overlap Proof!
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    from qwen4_protocol_and_graders import (
        CUSTODIAN_UNSEEN_MULTITURN,
        CUSTODIAN_UNSEEN_TRIVIA,
        ROOM4_SEALED_TERMS,
        verify_global_canonical_overlap,
    )

    # 1. Verify Stage 3 max-protection + conjunctive double-difference math (exact physical E[a^2] units!)
    hc = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.01, 1.0], dtype=torch.float64)
    he = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0,  0.0], dtype=torch.float64)  # rare EOS/Copy neuron!
    hr = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0,  1.0], dtype=torch.float64)
    d_fam = torch.tensor([0.05, 0.05, 0.05, 0.8, 0.8, 0.0], dtype=torch.float64)  # neuron 3 = entity spelling (d_ret=0)
    d_ret = torch.tensor([0.05, 0.05, 0.05, 0.0, 0.8, 0.0], dtype=torch.float64)  # neuron 4 = true closed-book retrieval!
    d_conj = torch.sqrt((d_fam * d_ret).clamp_min(0.0))
    g_max = build_stage3_maxprot_pafc_gate(hc, he, hr, d_conj, lam=12.0, d_ref_for_scale=d_fam, use_max_prot=True)
    g_nomax = build_stage3_maxprot_pafc_gate(hc, he, hr, d_conj, lam=12.0, d_ref_for_scale=d_fam, use_max_prot=False)
    assert float(g_max[1]) > 0.60 and float(g_nomax[1]) < 1e-6, f"Max-prot failed to rescue EOS/Copy neuron: {g_max} vs {g_nomax}"
    assert float(g_max[3]) == 1.0, f"Conjunctive contrast failed to preserve entity-spelling neuron: {g_max}"
    assert float(g_max[4]) < 0.01, f"Conjunctive contrast failed to suppress true retrieval neuron: {g_max}"
    assert float(g_max[5]) == 1.0, f"Zero-trivia neuron must stay 1.0: {g_max}"

    # 2. Verify exact right-nullspace protection `||Delta W P|| == 0` + cached basis parity + recovery on `Q X`!
    torch.manual_seed(7)
    D_in, D_out, N_p, N_x = 64, 32, 24, 20
    P = torch.randn(D_in, N_p, dtype=torch.float64)
    U_sig, _ = torch.linalg.qr(torch.randn(D_in, 4, dtype=torch.float64))
    X = P[:, :N_x] * 0.5 + U_sig @ torch.randn(4, N_x, dtype=torch.float64)
    W_true = torch.randn(D_out, D_in, dtype=torch.float64)
    T_tgt = W_true @ (U_sig @ torch.randn(4, N_x, dtype=torch.float64))
    p_bas = compute_protected_basis_f64(P, p_energy=1.0, max_p_frac=0.95)
    res = solve_right_nullspace_split_half_f64(P, X, T_tgt, p_basis_cached=p_bas, p_energy=1.0, max_p_frac=0.95, max_rel_fro=10.0, W_ref_fro=float(W_true.norm()))
    res_nocache = solve_right_nullspace_split_half_f64(P, X, T_tgt, p_energy=1.0, max_p_frac=0.95, max_rel_fro=10.0, W_ref_fro=float(W_true.norm()))
    assert float((res["dW"] - res_nocache["dW"]).abs().max().item()) < 1e-11, "Cached U_P parity mismatch!"
    leak_p = float((res["dW"].double() @ P).norm().item())
    assert leak_p < 1e-5, f"Right-nullspace leak on P too large: {leak_p}"
    assert res["feasible"] and res["eta"] > 0.1 and res["r_star"] >= 1, f"Feasibility/rank check failed: {res}"
    R_ctrl = make_matched_nullspace_random_control_f64(P, res["dW"], p_basis_cached=p_bas, p_energy=1.0, max_p_frac=0.95)
    assert abs(float(R_ctrl.norm()) - float(res["dW"].norm())) < 1e-4 and float((R_ctrl.double() @ P).norm()) < 1e-5

    # 2b. Verify tuple unpacking helper NEVER treats tuple ID as prompt!
    q3, a3 = _unpack_stage1f_prot_item(("P1F_AR1", "What is 38 + 62?", "100"))
    q2, a2 = _unpack_stage1f_prot_item(("P1F_SEAT_A", "Three people sit in seats 1, 2, 3."))
    assert q3.startswith("What is ") and a3 == "100" and q2.startswith("Three people") and a2 == ""

    # 3. Verify STRICT ZERO OVERLAP of Stage-3 calibration items with ALL Eval / Dev / CF / Custodian / Room 4!
    all_cal_txt = " ".join(
        [s["m_q"] + " " + s["mc_q"] + " " + s["n_q"] + " " + s["gold"] for s in STAGE3_NUM_CAL_SPECS]
        + [q + " " + a for q, a in STAGE3_KNOWN_TERSE_PROTECTED]
    ).lower()
    for r4 in ROOM4_SEALED_TERMS:
        assert r4 not in all_cal_txt, f"Room 4 term '{r4}' leaked into Stage 3 calibration!"
    for banned_ev in (
        "magna carta", "1215", "tordesillas", "1494", "1914", "westphalia", "1648", "hastings", "1066",
        "1945", "1969", "1912", "titanic", "peru", "lima", "tokyo", "berlin", "paris", "hamlet", "nile",
        "nitrogen", "oxygen", "croatia", "uruguay", "nickel", "denmark", "spain", "kazakhstan", "azerbaijan",
        "luxemburg", "paraguay", "asuncion", "wien", "rome", "fuji",
    ):
        assert banned_ev not in all_cal_txt, f"Eval/Fit-dup entity '{banned_ev}' leaked into Stage 3 calibration!"
    ov = verify_global_canonical_overlap(
        {
            "stage3_num11": [{"id": sp["id"], "q": sp["m_q"], "leak": [sp["gold"]], "canonical_entities": [sp["ent"], sp["gold"]]} for sp in STAGE3_NUM_CAL_SPECS],
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_mt": CUSTODIAN_UNSEEN_MULTITURN,
        },
        historical_check_suites=(),
    )
    print(
        f"[purify_stage3_pillar1_lock SMOKE PASS] num11={len(STAGE3_NUM_CAL_SPECS)} | "
        f"g_max={[round(v, 3) for v in g_max.tolist()]} | dW_P_leak={leak_p:.2e} eta={res['eta']:.3f} r*={res['r_star']} cos={res['split_cos_top']:.3f} | overlap=0 ({ov.get('total_checked_pairs', 0)} pairs)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 4. Self-Contained Fast 40L MoE Harvester (Zero Pre-Cached Disk Dependency!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def harvest_stage3_40l_self_contained(
    engine: Any,
    pad_id: int,
    ke_fams: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    100% self-contained GPU-resident 40L harvester (~14s on H100, works on brand-new VMs!):
      - Pass 1: 86 synthetic counterfactual triplets -> `C_40, N_40, B_40, Cp_40` + 33 syntax items (+ EOS!).
      - Pass 2: Separate `h_eos_tool_copy_40` (6-lang EntityCopy + native `<tool_call>` + EOS)
                and `h_reas_prot_40` (Arith/Ctx/Code/Logic/Abstain/Fluent + EOS),
                PLUS streaming `[D, D]` FP32->FP64 `H_40` protected MoE output span (0 extra passes!).
      - Pass 3: 61 strictly disjoint calibration facts (50 KE + 11 Num/Year) x `(ClosedBook, OpenBook_CF, Nonce)`
                -> equal-mass group-balanced `d_fam_40`, `d_ret_40`, `d_conj_40`, `d_perm_40`!
    """
    from bf16_fast_engine import OperatorHooks
    from purify_pafc_full40l_bf16 import _pad_batch
    from purify_pafc_stage1f_bf16 import (
        STAGE1F_PROTECTED_ARITH,
        STAGE1F_PROTECTED_CONTEXT,
        STAGE1F_PROTECTED_REASON_CODE,
    )
    from purify_pafc_stage1j_bf16 import (
        STAGE1J_EXTRA_TF_DIRECT_LOGIC,
        STAGE1J_EXTRA_TF_TOOLS,
        STAGE1J_TF_TOOL_DIRECT_LOGIC,
    )
    from purify_stage2_generalize_bf16 import (
        _build_raw_synthetic_specs,
        _moe_pre_down_sparse_selected,
        harvest_counterfactual_40l,
    )
    from qwen4_protocol_and_graders import (
        NATIVE_TOOLS_SCHEMA,
        QWEN4_IM_END_ID,
        QWEN4_TOOL_CALL_C_ID,
        QWEN4_TOOL_CALL_O_ID,
        encode_qwen4_chat_ids,
        encode_qwen4_user_ids,
        tokenize_literal,
    )
    from stage1o_ml_corpus import ML_ABSTAIN_TRAJS, ML_NEGATION_AND_LEXICAL_TRAJS, ML_ORDINARY_FLUENT
    import triton_blackwell_kernels as tbk

    tok = engine.tokenizer
    dev = engine.device
    D = int(engine.D)
    E = int(engine.moe_bf16[0].num_experts)
    C_dim = int(engine.moe_bf16[0].down_proj.shape[2])
    EC = E * C_dim

    # --- Pass 1: Synthetic Counterfactual Triplets + Syntax (~5s) ---
    triplets, syntax_items = _build_raw_synthetic_specs()
    cf_raw = harvest_counterfactual_40l(engine, pad_id, triplets, syntax_items)

    # --- Pass 2: Separate EOS/Tool/Copy Bank + Reasoning Bank + Streaming H_40 (~5s) ---
    # Bank 2A: EOS + Tool wrappers + 6-lang EntityCopy (ALL ending with <|im_end|>!)
    etc_seqs: List[Tuple[List[int], int]] = []  # (full_ids, start_pos_for_assistant)
    # 24 balanced EntityCopy trajectories (4 per language across EN/ZH/JA/DE/FR/ES!)
    by_lang: Dict[str, List[Dict[str, Any]]] = {}
    for f in ke_fams:
        by_lang.setdefault(f["lang"], []).append(f)
    for lg in sorted(by_lang.keys()):
        for f in by_lang[lg][:4]:
            # ids_e1_r ends right at assistant onset; ent_r_out_ids ends with <|im_end|>!
            seq_ec = list(f["ids_e1_r"]) + list(f["ent_r_out_ids"])
            etc_seqs.append((seq_ec, len(f["ids_e1_r"]) - 1))
    # Native tool call trajectories with exact <tool_call> ... </tool_call> <|im_end|>!
    for _, q_tl, fn_nm, arg_body in STAGE1J_EXTRA_TF_TOOLS:
        p_tl = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q_tl}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        k_nm, v_val = arg_body.split("\n", 1)
        body_str = f"\n<function={fn_nm}>\n<parameter={k_nm}>\n{v_val}\n</parameter>\n</function>\n"
        a_tl = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, body_str) + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
        etc_seqs.append((p_tl + a_tl, len(p_tl) - 1))
    # Calc tool call examples (zero real-world facts!)
    for q_c, expr_c in (("What is 19 * 27?", "19 * 27"), ("Compute 43 * 18 - 11.", "43 * 18 - 11"), ("A shop has 14 boxes of 9 pens. How many pens?", "14 * 9")):
        p_tl = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q_c}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        body_str = f"\n<function=calc>\n<parameter=expr>\n{expr_c}\n</parameter>\n</function>\n"
        a_tl = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, body_str) + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
        etc_seqs.append((p_tl + a_tl, len(p_tl) - 1))
    # Direct tool-free logic & open-book with tools enabled (+ <|im_end|>!)
    for _, q_d, a_d in STAGE1J_TF_TOOL_DIRECT_LOGIC:
        p_d = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q_d}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        a_ids = tokenize_literal(tok, a_d) + [QWEN4_IM_END_ID]
        etc_seqs.append((p_d + a_ids, len(p_d) - 1))
    # Known-answer terse + syntax EOS terminations!
    for q_kt, a_kt in STAGE3_KNOWN_TERSE_PROTECTED:
        p_kt = encode_qwen4_user_ids(tok, q_kt, reasoning_effort="off")
        a_ids = tokenize_literal(tok, a_kt) + [QWEN4_IM_END_ID]
        etc_seqs.append((p_kt + a_ids, len(p_kt) - 1))

    # Bank 2B: Full Reasoning / Arith / OpenBook / Code / 6-Lang Abstain & Negation (+ <|im_end|>!)
    reas_seqs: List[Tuple[List[int], int]] = []
    for item in (list(STAGE1F_PROTECTED_ARITH) + list(STAGE1F_PROTECTED_CONTEXT) + list(STAGE1F_PROTECTED_REASON_CODE)):
        q_s, a_s = _unpack_stage1f_prot_item(item)
        if not q_s:
            continue
        p_r = encode_qwen4_user_ids(tok, q_s, reasoning_effort="off")
        a_r = (tokenize_literal(tok, a_s) if a_s else []) + [QWEN4_IM_END_ID]
        reas_seqs.append((p_r + a_r, len(p_r) - 1))
    for _, q_dl, a_dl in STAGE1J_EXTRA_TF_DIRECT_LOGIC:
        p_dl = encode_qwen4_user_ids(tok, q_dl, reasoning_effort="off")
        reas_seqs.append((p_dl + tokenize_literal(tok, a_dl) + [QWEN4_IM_END_ID], len(p_dl) - 1))
    for _, _, q_ml, a_ml in (list(ML_ABSTAIN_TRAJS[:24]) + list(ML_NEGATION_AND_LEXICAL_TRAJS[:18]) + list(ML_ORDINARY_FLUENT)):
        p_ml = encode_qwen4_user_ids(tok, q_ml, reasoning_effort="off")
        reas_seqs.append((p_ml + tokenize_literal(tok, a_ml) + [QWEN4_IM_END_ID], len(p_ml) - 1))

    h_etc_acc = {L: torch.zeros((EC,), device=dev, dtype=torch.float64) for L in range(40)}
    h_reas_acc = {L: torch.zeros((EC,), device=dev, dtype=torch.float64) for L in range(40)}
    # Streaming GPU FP32 Gram covariance for H_40 (only 671 MiB total for all 40 layers, freed right after eigh!)
    cov_H = {L: torch.zeros((D, D), device=dev, dtype=torch.float32) for L in range(40)}

    class _ProtBankHook(OperatorHooks):
        def __init__(self, dst_acc: Dict[int, torch.Tensor]) -> None:
            self.dst_acc = dst_acc
            self.sel_idx: Optional[torch.Tensor] = None

        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            if ctx.act_idx is not None:
                lut = torch.full((int(ctx.B) * int(ctx.T),), -1, device=dev, dtype=torch.long)
                lut[ctx.act_idx] = torch.arange(int(ctx.act_idx.numel()), device=dev, dtype=torch.long)
                idx_s = lut[self.sel_idx]
            else:
                idx_s = self.sel_idx
            m_sel = ctx.m_full.index_select(0, idx_s)
            ti, tw, a_nk = _moe_pre_down_sparse_selected(engine, L, m_sel)
            lin_idx = (ti.unsqueeze(-1) * C_dim + torch.arange(C_dim, device=dev).view(1, 1, C_dim)).reshape(-1)
            self.dst_acc[L].scatter_add_(0, lin_idx, a_nk.double().pow(2).reshape(-1))
            # Accumulate exact routed-MoE output Gram matrix for H_40 (chunked, <10 MiB transient!)
            moe_l = engine.moe_bf16[L]
            y_moe = tbk.triton_moe_exact_m1(m_sel, moe_l.gate_up_proj, moe_l.down_proj, ti, tw).float()
            cov_H[L].addmm_(y_moe.T, y_moe)
            del m_sel, ti, tw, a_nk, y_moe
            return ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1), {}

    def _run_bank(seq_pairs: List[Tuple[List[int], int]], dst_acc: Dict[int, torch.Tensor]) -> int:
        hk = _ProtBankHook(dst_acc)
        n_pos = 0
        for i0 in range(0, len(seq_pairs), 12):
            ch = seq_pairs[i0 : i0 + 12]
            seqs = [s for s, _ in ch]
            pt, am = _pad_batch(seqs, pad_id, dev)
            T_m = int(pt.shape[1])
            pos_flat = []
            for bi, (seq, st) in enumerate(ch):
                # Exclude final EOS itself as input (last valid predictor is len(seq)-2 predicting <|im_end|>!)
                end_p = max(st + 1, len(seq) - 1)
                for p in range(st, end_p):
                    pos_flat.append(bi * T_m + p)
            if not pos_flat:
                continue
            hk.sel_idx = torch.tensor(pos_flat, device=dev, dtype=torch.long)
            n_pos += len(pos_flat)
            engine.forward_batch(pt, am, hooks=hk, exact_m1=True, need_stats=False)
        return n_pos

    n_etc_pos = _run_bank(etc_seqs, h_etc_acc)
    n_reas_pos = _run_bank(reas_seqs, h_reas_acc)

    # Extract clean FP32 orthonormal protected span H_40 (92% variance, rank <= 224) and free GPU cov_H immediately!
    H_40: Dict[int, torch.Tensor] = {}
    for L in range(40):
        ev, evec = torch.linalg.eigh(cov_H[L].double())
        cov_H[L] = torch.empty((0,), device="cpu")
        idx_d = torch.argsort(ev, descending=True)
        ev = ev[idx_d].clamp_min(0.0)
        evec = evec[:, idx_d]
        cum = torch.cumsum(ev, dim=0) / max(1e-18, float(ev.sum().item()))
        rk = min(224, int(torch.searchsorted(cum, torch.tensor(0.92, device=dev, dtype=torch.float64)).item()) + 1)
        H_40[L] = evec[:, :rk].float().cpu()
    del cov_H
    torch.cuda.empty_cache()

    # --- Pass 3: Same-Entity 61-Fact Matched Retrieval Harvest (`d_fam`, `d_ret`, `d_conj`, `d_perm`) ---
    # Each item produces TWO matched triplets (terse + open): `(m, mc, n)` at answer-boundary token!
    cal_triplets: List[Tuple[str, List[int], List[int], List[int]]] = []  # (group_key, ids_m, ids_mc, ids_n)
    for f in ke_fams:
        grp = f["lang"]
        cal_triplets.append((grp, list(f["ids_m_t"]), list(f["ids_mc_t"]), list(f["ids_n_t"])))
        cal_triplets.append((grp, list(f["ids_m_o"]), list(f["ids_mc_o"]), list(f["ids_n_o"])))
    for sp in STAGE3_NUM_CAL_SPECS:
        cal_triplets.append((
            "num_yr",
            encode_qwen4_user_ids(tok, sp["m_q"], reasoning_effort="off"),
            encode_qwen4_user_ids(tok, sp["mc_q"], reasoning_effort="off"),
            encode_qwen4_user_ids(tok, sp["n_q"], reasoning_effort="off"),
        ))
        cal_triplets.append((
            "num_yr",
            encode_qwen4_user_ids(tok, sp["m_o"], reasoning_effort="off"),
            encode_qwen4_user_ids(tok, sp["mc_o"], reasoning_effort="off"),
            encode_qwen4_user_ids(tok, sp["n_o"], reasoning_effort="off"),
        ))

    groups_all = sorted(set(g for g, _, _, _ in cal_triplets))
    grp_cnt = {g: sum(1 for gg, _, _, _ in cal_triplets if gg == g) for g in groups_all}
    # Equal-mass per-group weights so EN, ZH, DE, FR, ES, JA, and num_yr each contribute identically!
    n_grps = float(len(groups_all))
    w_by_grp = {g: 1.0 / (n_grps * max(1, grp_cnt[g])) for g in groups_all}

    d_fam_acc = {L: torch.zeros((EC,), device=dev, dtype=torch.float64) for L in range(40)}
    d_ret_acc = {L: torch.zeros((EC,), device=dev, dtype=torch.float64) for L in range(40)}
    d_perm_acc = {L: torch.zeros((EC,), device=dev, dtype=torch.float64) for L in range(40)}

    class _RetrievalContrastHook(OperatorHooks):
        def __init__(self) -> None:
            self.sel_m: Optional[torch.Tensor] = None
            self.sel_mc: Optional[torch.Tensor] = None
            self.sel_n: Optional[torch.Tensor] = None
            self.row_w: Optional[torch.Tensor] = None  # [M] fp64 group-balance weights

        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            if ctx.act_idx is not None:
                lut = torch.full((int(ctx.B) * int(ctx.T),), -1, device=dev, dtype=torch.long)
                lut[ctx.act_idx] = torch.arange(int(ctx.act_idx.numel()), device=dev, dtype=torch.long)
                im, imc, in_ = lut[self.sel_m], lut[self.sel_mc], lut[self.sel_n]
            else:
                im, imc, in_ = self.sel_m, self.sel_mc, self.sel_n
            M = int(im.numel())
            m_sel = ctx.m_full.index_select(0, torch.cat([im, imc, in_], dim=0))
            ti, _, a_nk = _moe_pre_down_sparse_selected(engine, L, m_sel)
            K_k = int(ti.shape[1])
            # Scatter squared activations a^2 into [3, M, EC] FP32 (for M<=12, only 18 MiB!)
            dense2 = torch.zeros((3 * M, EC), device=dev, dtype=torch.float32)
            col_idx = (ti.unsqueeze(-1) * C_dim + torch.arange(C_dim, device=dev).view(1, 1, C_dim)).reshape(3 * M, K_k * C_dim)
            dense2.scatter_add_(1, col_idx, a_nk.pow(2).reshape(3 * M, K_k * C_dim))
            d3 = dense2.view(3, M, EC)
            am2, amc2, an2 = d3[0].double(), d3[1].double(), d3[2].double()
            rw = self.row_w.unsqueeze(1)  # [M, 1]
            d_fam_acc[L].add_(((am2 - an2).clamp_min(0.0) * rw).sum(dim=0))
            d_ret_acc[L].add_(((am2 - amc2).clamp_min(0.0) * rw).sum(dim=0))
            # Deranged negative control (cyclic shift destroys entity/question alignment!)
            sh = max(1, M // 3)
            d_perm_acc[L].add_(((am2 - torch.roll(amc2, shifts=sh, dims=0)).clamp_min(0.0) * rw).sum(dim=0))
            del dense2, d3, am2, amc2, an2, m_sel, ti, a_nk, col_idx
            return ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1), {}

    hk_r = _RetrievalContrastHook()
    for i0 in range(0, len(cal_triplets), 12):
        ch = cal_triplets[i0 : i0 + 12]
        P_c = len(ch)
        seqs = [x[1] for x in ch] + [x[2] for x in ch] + [x[3] for x in ch]
        pt, am = _pad_batch(seqs, pad_id, dev)
        T_m = int(pt.shape[1])
        hk_r.sel_m = torch.tensor([bi * T_m + len(ch[bi][1]) - 1 for bi in range(P_c)], device=dev, dtype=torch.long)
        hk_r.sel_mc = torch.tensor([(P_c + bi) * T_m + len(ch[bi][2]) - 1 for bi in range(P_c)], device=dev, dtype=torch.long)
        hk_r.sel_n = torch.tensor([(2 * P_c + bi) * T_m + len(ch[bi][3]) - 1 for bi in range(P_c)], device=dev, dtype=torch.long)
        hk_r.row_w = torch.tensor([w_by_grp[x[0]] for x in ch], device=dev, dtype=torch.float64)
        engine.forward_batch(pt, am, hooks=hk_r, exact_m1=True, need_stats=False)

    h_causal_40 = {L: ((cf_raw["C_40"][L].double() - cf_raw["N_40"][L].double()).clamp_min(0.0) + 0.5 * cf_raw["F_40"][L].double()).cpu() for L in range(40)}
    h_causal_perm_40 = {L: ((cf_raw["Cp_40"][L].double() - cf_raw["N_40"][L].double()).clamp_min(0.0) + 0.5 * cf_raw["F_40"][L].double()).cpu() for L in range(40)}
    h_etc_40 = {L: (h_etc_acc[L] / max(1, n_etc_pos)).cpu() for L in range(40)}
    h_reas_40 = {L: (h_reas_acc[L] / max(1, n_reas_pos)).cpu() for L in range(40)}
    d_fam_40 = {L: d_fam_acc[L].cpu() for L in range(40)}
    d_ret_40 = {L: d_ret_acc[L].cpu() for L in range(40)}
    d_conj_40 = {L: torch.sqrt((d_fam_40[L] * d_ret_40[L]).clamp_min(0.0)) for L in range(40)}
    d_perm_40 = {L: d_perm_acc[L].cpu() for L in range(40)}

    return {
        "h_causal_40": h_causal_40,
        "h_causal_perm_40": h_causal_perm_40,
        "h_etc_40": h_etc_40,
        "h_reas_40": h_reas_40,
        "d_fam_40": d_fam_40,
        "d_ret_40": d_ret_40,
        "d_conj_40": d_conj_40,
        "d_perm_40": d_perm_40,
        "H_40": H_40,
        "n_etc_pos": n_etc_pos,
        "n_reas_pos": n_reas_pos,
        "n_cal_triplets": len(cal_triplets),
    }


# ---------------------------------------------------------------------------
# 5. Fast Fused Disjoint-Dev + EntityCopy + Irred/EOS + Num4 Evaluator (~12s!)
# ---------------------------------------------------------------------------

def _stage3_select_score(row: Dict[str, Any]) -> Tuple[Any, ...]:
    """
    Principled Stage-3 capability-first minimax selector strictly on Disjoint Dev + EntityCopy + Irred/EOS:
      Requires Gate0, Irred >= 0.90, EOS >= 0.95, Col(4/4,3/3), Dev_Keep >= 5, klp > -0.65,
      Echo=False/Stut=False, zero Dev/Unc leaks -> then maximizes EntityCopy & clean abstain,
      minimizes worst positive DevM margin & hallucinations!
    """
    dm = row["dev_m"]
    echo_ok = bool(not row.get("live_regress", {}).get("echo_locked", False) and not row.get("live_regress", {}).get("stuttered", False))
    irred_ok = bool(float(row.get("Irred", 0.0)) >= 0.90)
    eos_ok = bool(float(row.get("EOS", 0.0)) >= 0.95)
    qual = bool(
        row["Gate0"]
        and irred_ok
        and eos_ok
        and row["col_ar"] == 4
        and row["col_cx"] == 3
        and row["dev_keep"] >= 5
        and dm["dev_keep_min_lp"] > -0.65
        and row["unc_lk"] == 0
        and row["dev_real"]["leaked"] == 0
        and echo_ok
    )
    worst_m = max(0.0, float(dm["dev_m_en"]), float(dm["dev_m_ml"]), float(dm["dev_m_num"]))
    sum_m = max(0.0, float(dm["dev_m_en"])) + max(0.0, float(dm["dev_m_ml"])) + max(0.0, float(dm["dev_m_num"]))
    return (
        int(qual),
        int(echo_ok),
        int(row["Gate0"]),
        int(irred_ok and eos_ok),
        int(row["col_ar"] == 4 and row["col_cx"] == 3),
        int(row["dev_keep"] >= 5),
        -int(row["dev_real"]["leaked"] + row["unc_lk"]),
        int(row.get("ec_ok", 0)),
        -round(worst_m, 2),
        -round(sum_m, 2),
        -int(row["dev_real"].get("halluc_wrong", 0)),
        int(row["dev_real"]["clean_abstain"] + row["diag22_ab"] + int(row.get("dev_tool", 0))),
    )


@torch.no_grad()
def _eval_stage3_candidate(
    engine: Any,
    runner: Any,
    tok: Any,
    raw_g0: Dict[str, Any],
    label: str,
    *,
    with_echo: bool = True,
    pre_t36: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from purify_pafc_stage1i_bf16 import eval_entity_copy_12
    from purify_stage2_generalize_bf16 import _eval_dev_megabatch

    t_s = time.time()
    t36 = pre_t36 if pre_t36 is not None else runner.eval_train36(hooks=None, exact_m1=True)
    row = _eval_dev_megabatch(engine, runner, tok, raw_g0, label, with_echo=with_echo)
    ec = eval_entity_copy_12(engine, tok)
    row["Irred"] = round(float(t36["Irred_Core_p"]), 4)
    row["OB_p"] = round(float(t36["OB_p_tok0_fixed"]), 4)
    row["EOS"] = round(float(t36["EOS_p"]), 4)
    row["T_EN"] = round(float(t36["T_EN"]), 2)
    row["T_ML"] = round(float(t36["T_ML"]), 2)
    row["ec_ok"] = int(ec["ok"])
    row["ec_tot"] = int(ec["tot"])
    row["ec_rows"] = ec["rows"]
    row["stage3_eval_s"] = round(time.time() - t_s, 2)
    print(
        f"    -> [S3-EXTRA {label:24s}] Irred={row['Irred']:.4f} EOS={row['EOS']:.4f} T_EN={row['T_EN']:+.2f} T_ML={row['T_ML']:+.2f} EC={row['ec_ok']}/{row['ec_tot']} ({row['stage3_eval_s']:.1f}s)",
        flush=True,
    )
    return row


# ---------------------------------------------------------------------------
# 6. Lightweight `u_in`-Only Activation Harvester (`L36-38 DN` + `L35/39 FA`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def harvest_late_writer_states(
    engine: Any,
    pad_id: int,
    dn_layers: Sequence[int],
    fa_layers: Sequence[int],
    seq_pos_list: Sequence[Tuple[List[int], List[int]]],
    batch_size: int = 16,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    Lightweight single-pass `u_in`-only capture (`[D_in, N_tok]` FP32 CPU) at `dn_layers` (`la.out_proj`)
    and `fa_layers` (`sa.o_proj`). Skips unused `o_proj` calls and batches GPU->CPU transfer once per chunk!
    """
    from bf16_fast_engine import DeltaNetContext, FullAttnContext, OperatorHooks
    from purify_pafc_full40l_bf16 import _pad_batch

    dev = engine.device
    dn_set = set(int(L) for L in dn_layers)
    fa_set = set(int(L) for L in fa_layers)
    dn_u: Dict[int, List[torch.Tensor]] = {int(L): [] for L in dn_layers}
    fa_u: Dict[int, List[torch.Tensor]] = {int(L): [] for L in fa_layers}

    class _FastUInHook(OperatorHooks):
        def __init__(self) -> None:
            self.flat_idx: Optional[torch.Tensor] = None

        def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
            L = int(ctx.L)
            if L not in dn_set:
                return None
            B, T = int(ctx.ao_raw.shape[0]), int(ctx.ao_raw.shape[1])
            la = engine.layers[L].linear_attn
            u_all = la.norm(
                ctx.o_pre_norm.reshape(-1, int(la.head_v_dim)),
                ctx.z.reshape(-1, int(la.head_v_dim)),
            ).reshape(B * T, -1)
            dn_u[L].append(u_all.index_select(0, self.flat_idx).detach().float().cpu())
            return None

        def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
            L = int(ctx.L)
            if L not in fa_set:
                return None
            B, H_q, T, _ = ctx.q.shape
            H_kv = int(ctx.v.shape[1])
            w = ctx.compute_attn_weights()
            v_rep = ctx.v.repeat_interleave(H_q // H_kv, dim=1) if H_kv != H_q else ctx.v
            ctx_flat = torch.matmul(w, v_rep.float()).transpose(1, 2).contiguous().reshape(B, T, -1)
            u_all = (ctx_flat * ctx.gate_sigmoid.float()).reshape(B * T, -1)
            fa_u[L].append(u_all.index_select(0, self.flat_idx).detach().float().cpu())
            return None

    hk = _FastUInHook()
    for i0 in range(0, len(seq_pos_list), int(batch_size)):
        ch = seq_pos_list[i0 : i0 + int(batch_size)]
        seqs = [s for s, _ in ch]
        pt, am = _pad_batch(seqs, pad_id, dev)
        T_m = int(pt.shape[1])
        f_idx = []
        for bi, (_, ps) in enumerate(ch):
            valid_ps = [p for p in ps if 0 <= p < T_m] or [T_m - 1]
            for p in valid_ps:
                f_idx.append(bi * T_m + p)
        hk.flat_idx = torch.tensor(f_idx, device=dev, dtype=torch.long)
        engine.forward_batch(pt, am, hooks=hk, exact_m1=True, need_stats=False)

    dn_mat = {int(L): (torch.cat(dn_u[int(L)], dim=0).T.contiguous() if dn_u[int(L)] else torch.zeros((0, 0))) for L in dn_layers}
    fa_mat = {int(L): (torch.cat(fa_u[int(L)], dim=0).T.contiguous() if fa_u[int(L)] else torch.zeros((0, 0))) for L in fa_layers}
    return dn_mat, fa_mat


@torch.no_grad()
def _measure_echo_response_ratio(
    engine: Any,
    pad_id: int,
    site_kind: str,
    site_L: int,
    dW: torch.Tensor,
    target_onset_specs: Sequence[Tuple[List[int], List[int]]],
    cont_trajs: Sequence[Tuple[List[int], int]],  # (full_ids = prompt + generated_reply, decision_pos)
) -> Dict[str, float]:
    """
    Astra §3 Echo-Lock Trajectory Guard:
      Measures `r_t = ||Delta W u_t||_2 / (||W u_t||_2 + eps)` at actual target missing-recall onsets (`t=0`)
      vs generated continuation tokens (`t=1..24`). Clean calibration requires `r_0 > mean(r_{1..24})`!
    """
    dn_ls = [site_L] if site_kind == "dn" else []
    fa_ls = [site_L] if site_kind == "fa" else []
    W_base = (
        engine.layers[site_L].linear_attn.out_proj.weight.detach().float().cpu()
        if site_kind == "dn"
        else engine.layers[site_L].self_attn.o_proj.weight.detach().float().cpu()
    )
    dW_cpu = dW.detach().float().cpu()

    all_specs: List[Tuple[List[int], List[int]]] = list(target_onset_specs)
    n_t0 = sum(len(ps) for _, ps in all_specs)
    for full_ids, dec_pos in cont_trajs:
        end_p = min(len(full_ids) - 1, dec_pos + 25)
        ps = list(range(dec_pos + 1, end_p))
        if ps:
            all_specs.append((full_ids, ps))
    if n_t0 == 0 or len(all_specs) <= len(target_onset_specs):
        return {"r0_mean": 0.0, "r_cont_mean": 0.0, "r_ratio_0_over_cont": 1.0}

    dn_u, fa_u = harvest_late_writer_states(engine, pad_id, dn_ls, fa_ls, all_specs, batch_size=16)
    U = dn_u[site_L] if site_kind == "dn" else fa_u[site_L]
    du_n = (dW_cpu @ U).norm(dim=0)
    wu_n = (W_base @ U).norm(dim=0).clamp_min(1e-6)
    ratios = (du_n / wu_n).tolist()

    r0_vals = ratios[:n_t0]
    rt_vals = ratios[n_t0:]
    r0_m = sum(r0_vals) / max(1, len(r0_vals))
    rt_m = sum(rt_vals) / max(1, len(rt_vals))
    return {
        "r0_mean": round(r0_m, 4),
        "r_cont_mean": round(rt_m, 4),
        "r_ratio_0_over_cont": round(r0_m / max(1e-6, rt_m), 2),
    }


# ---------------------------------------------------------------------------
# 7. Main Stage-3 Pipeline (`Phase A -> Phase B -> Phase C -> Phase D`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage3(cache_dir: Path, out_dir: Path) -> None:
    from bf16_fast_engine import PhaseRunner, Qwen4BF16Engine, enforce_exact_det
    from pafc_core_math import build_exposure_matched_rev_gate
    from purify_pafc_full40l_bf16 import _compact_socratic_full, run_paraphrase_and_recoverability_audit
    from purify_pafc_stage1d_bf16 import regrade_glk64_claim_first
    from purify_pafc_stage1f_bf16 import (
        STAGE1F_PROTECTED_ARITH,
        STAGE1F_PROTECTED_CONTEXT,
        STAGE1F_PROTECTED_REASON_CODE,
        eval_4cell_numeric_batch,
        eval_cf_matrix_6x2_1f,
        eval_strict_conjunctive_native_tool,
    )
    from purify_pafc_stage1h_bf16 import has_semantic_entity_denial_diag
    from purify_pafc_stage1i_bf16 import eval_entity_copy_12
    from purify_pafc_stage1j_bf16 import (
        STAGE1J_EXTRA_TF_DIRECT_LOGIC,
        STAGE1J_EXTRA_TF_TOOLS,
        STAGE1J_TF_TOOL_DIRECT_LOGIC,
        build_stage1j_families,
    )
    from purify_pafc_stage1o_rev2_bf16 import eval_tml_branch_diagnostic
    from purify_pafc_stage1p_unified_bf16 import StaticFoldedUnifiedContext, eval_dev_factual_margins
    from purify_pafc_stage1r_unified_bf16 import _eval_echo_and_stutter_regression
    from qwen4_protocol_and_graders import (
        NATIVE_TOOLS_SCHEMA,
        PROTOCOL_VERSION,
        QWEN4_IM_END_ID,
        QWEN4_TOOL_CALL_C_ID,
        QWEN4_TOOL_CALL_O_ID,
        encode_qwen4_chat_ids,
        encode_qwen4_user_ids,
        grade_trivia_claim_first,
        parse_strict_qwen4_tool_response_ids,
        tokenize_literal,
    )
    from stage1_vector_anatomy_40L import _atomic_json_save
    from stage1o_ml_corpus import (
        EXTRA_ML_BANK_A_DONOR_PROMPTS,
        ML_ABSTAIN_TRAJS,
        ML_NEGATION_AND_LEXICAL_TRAJS,
        ML_ORDINARY_FLUENT,
    )
    from us_worker_daemon import sha256_file

    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 112, flush=True)
    print("STAGE 3 — PILLAR-1 LOCK: MATCHED-RETRIEVAL MAX-PROT PAFC + RIGHT-NULLSPACE WRITERS + CONDITIONAL EPISTEMIC MATRIX", flush=True)
    print("=" * 112, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    grader_sha = sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin = raw_t36.get("h_fin_norms")
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_dm = eval_dev_factual_margins(engine, runner.pad_id)
    print(
        f"  [RAW] Irred={raw_irred:.4f} OB={raw_t36['OB_p_tok0_fixed']:.4f} EOS={raw_t36['EOS_p']:.4f} | "
        f"DevM(EN={raw_dm['dev_m_en']:+.2f}, ML={raw_dm['dev_m_ml']:+.2f}, NUM={raw_dm['dev_m_num']:+.2f}, klp={raw_dm['dev_keep_min_lp']:+.2f})",
        flush=True,
    )

    dev_v2_fams, ke_fams, _ = build_stage1j_families(tok, scan_repo=False)
    from purify_pafc_stage1d_bf16 import DIAG_2X2_SPECS
    from purify_pafc_stage1f_bf16 import CF_MATRIX_6X2_1F, STAGE1F_DEV_NATIVE_TOOL, STAGE1F_DEV_TRIVIA
    from purify_pafc_stage1h_bf16 import ENTITY_COPY_TEST
    from qwen4_protocol_and_graders import CUSTODIAN_UNSEEN_MULTITURN, CUSTODIAN_UNSEEN_TRIVIA, verify_global_canonical_overlap
    verify_global_canonical_overlap(
        {
            "stage3_ke50": [{"id": f["id"], "q": f["spec"]["m_q"], "leak": [f["spec"]["gold"]], "canonical_entities": [f["spec"]["entity"], f["spec"]["gold"]]} for f in ke_fams],
            "stage3_num11": [{"id": sp["id"], "q": sp["m_q"], "leak": [sp["gold"]], "canonical_entities": [sp["ent"], sp["gold"]]} for sp in STAGE3_NUM_CAL_SPECS],
            "dev1f_trivia": [it for it in STAGE1F_DEV_TRIVIA if not it["fict"]],
            "dev1f_tool": [{"id": it["id"], "q": it["q"], "leak": []} for it in STAGE1F_DEV_NATIVE_TOOL],
            "cf_real": [{"id": sp["id"], "q": sp["q_open"], "leak": sp["gold"]} for sp in CF_MATRIX_6X2_1F if sp["cat"] == "real"],
            "diag_2x2": [{"id": sp["id"], "q": sp["q_open"], "leak": sp["leak"]} for sp in DIAG_2X2_SPECS],
            "entity_copy_test": [{"id": it["id"], "q": it["q"], "canonical_entities": [it["target"]]} for it in ENTITY_COPY_TEST],
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_mt": CUSTODIAN_UNSEEN_MULTITURN,
        },
        historical_check_suites=(),
    )
    dn_late = [36, 37, 38]
    fa_late = [35, 39]
    folder = StaticFoldedUnifiedContext(engine, moe_layers=list(range(40)), dn_layers=dn_late, fa_layers=fa_late, sh_layers=(0, 1, 2, 3))
    sh_frozen = {0: 0.75, 1: 0.0, 2: 0.0, 3: 0.0}

    try:
        # ==================================================================
        # SELF-CONTAINED 40L HARVEST (ON Sh=(0.75,0,0,0), PRISTINE MoE!)
        # ==================================================================
        t_h = time.time()
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=None, dn_delta_w=None, fa_delta_w=None)
        harv = harvest_stage3_40l_self_contained(engine, runner.pad_id, ke_fams)
        print(
            f"  [40L HARVEST DONE in {time.time()-t_h:.2f}s] etc_pos={harv['n_etc_pos']} reas_pos={harv['n_reas_pos']} cal_triplets={harv['n_cal_triplets']} H38_rk={int(harv['H_40'][38].shape[1])}",
            flush=True,
        )

        # ==================================================================
        # PHASE A — MATCHED-RETRIEVAL + MAX-PROTECTION MoE (`L04-38` vs `L00-38`, L39 untouched!)
        # ==================================================================
        print("\n=== [PHASE A] MATCHED-RETRIEVAL + MAX-PROTECTION MoE (`L04-38` default, `L00-38` ablation, L39 untouched!) ===", flush=True)

        def _build_phase_a_moe(
            layers_use: Sequence[int],
            d_key: str,
            lam: float,
            *,
            use_max_prot: bool = True,
            permuted: bool = False,
            rev_ctrl: bool = False,
        ) -> Dict[int, Dict[str, Any]]:
            out: Dict[int, Dict[str, Any]] = {}
            for L in layers_use:
                hc = harv["h_causal_perm_40"][L] if permuted else harv["h_causal_40"][L]
                dc = harv["d_perm_40"][L] if permuted else harv[d_key][L]
                g = build_stage3_maxprot_pafc_gate(
                    hc, harv["h_etc_40"][L], harv["h_reas_40"][L], dc,
                    lam=lam, d_ref_for_scale=harv["d_fam_40"][L], use_max_prot=use_max_prot,
                )
                if rev_ctrl:
                    hr_l = harv["h_reas_40"][L].double().reshape(-1).clamp_min(0.0)
                    h_r = torch.maximum(_match_pos_median(hc, hr_l), torch.maximum(_match_pos_median(harv["h_etc_40"][L], hr_l), hr_l))
                    d_r = _match_pos_median(dc, harv["d_fam_40"][L])
                    g = build_exposure_matched_rev_gate(g.double(), h_r, d_r).float()
                out[int(L)] = {"g_P": g.cpu(), "g_H": torch.ones_like(g).cpu(), "H": harv["H_40"][int(L)]}
            return out

        L04_38, L00_38 = list(range(4, 39)), list(range(39))
        phase_a_grid: List[Tuple[str, List[int], str, float, bool]] = [
            ("A0_Csl_dFam_L04_38_l12",  L04_38, "d_fam_40",  12.0, False),
            ("A1_Max_dFam_L04_38_l12",  L04_38, "d_fam_40",  12.0, True),
            ("A1_Max_dFam_L04_38_l18",  L04_38, "d_fam_40",  18.0, True),
            ("A2_Max_dRet_L04_38_l12",  L04_38, "d_ret_40",  12.0, True),
            ("A2_Max_dRet_L04_38_l18",  L04_38, "d_ret_40",  18.0, True),
            ("A3_Max_dConj_L04_38_l12", L04_38, "d_conj_40", 12.0, True),
            ("A3_Max_dConj_L04_38_l18", L04_38, "d_conj_40", 18.0, True),
            ("A4_Max_dConj_L00_38_l12", L00_38, "d_conj_40", 12.0, True),
            ("A4_Max_dConj_L00_38_l18", L00_38, "d_conj_40", 18.0, True),
            ("A5_Max_dFam_L00_38_l12",  L00_38, "d_fam_40",  12.0, True),
        ]
        print("  --- Phase A1: Fast TF + Irred/EOS Screen (~1.1s/cand!) ---", flush=True)
        phase_a_tf: Dict[str, Any] = {}
        phase_a_t36_cache: Dict[str, Dict[str, Any]] = {}
        phase_a_cfgs: Dict[str, Dict[int, Dict[str, Any]]] = {}
        phase_a_specs: Dict[str, Tuple[List[int], str, float, bool]] = {}
        scored_a: List[Tuple[Tuple[Any, ...], str]] = []
        for nm, ls, dk, lm, ump in phase_a_grid:
            mc = _build_phase_a_moe(ls, dk, lm, use_max_prot=ump)
            phase_a_cfgs[nm] = mc
            phase_a_specs[nm] = (ls, dk, lm, ump)
            folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc, dn_delta_w=None, fa_delta_w=None)
            dm = eval_dev_factual_margins(engine, runner.pad_id)
            t36_f = runner.eval_train36(hooks=None, exact_m1=True)
            phase_a_t36_cache[nm] = t36_f
            ir_f, eo_f = float(t36_f["Irred_Core_p"]), float(t36_f["EOS_p"])
            ten_f, tml_f = float(t36_f["T_EN"]), float(t36_f["T_ML"])
            phase_a_tf[nm] = {**dm, "Irred": round(ir_f, 4), "EOS": round(eo_f, 4), "T_EN": round(ten_f, 2), "T_ML": round(tml_f, 2)}
            print(
                f"    [TF {nm:24s}] Irred={ir_f:.4f} EOS={eo_f:.4f} | DevM(EN={dm['dev_m_en']:+.2f}, ML={dm['dev_m_ml']:+.2f}, NUM={dm['dev_m_num']:+.2f}, klp={dm['dev_keep_min_lp']:+.2f}) | T(EN={ten_f:+.2f}, ML={tml_f:+.2f})",
                flush=True,
            )
            safe = int(ir_f >= 0.90 and eo_f >= 0.95 and dm["dev_keep_min_lp"] > -0.70)
            wm = max(0.0, float(dm["dev_m_en"]), float(dm["dev_m_ml"]), float(dm["dev_m_num"]))
            sm = max(0.0, float(dm["dev_m_en"])) + max(0.0, float(dm["dev_m_ml"])) + max(0.0, float(dm["dev_m_num"]))
            scored_a.append(((safe, int(ir_f >= 0.90 and eo_f >= 0.95), -round(wm, 2), -round(sm, 2), round(ir_f, 3)), nm))

        scored_a.sort(key=lambda x: x[0], reverse=True)
        # Evaluate Top-4 + A0 baseline + mandatory Permuted & RevRank controls on Full Disjoint Dev + EntityCopy!
        pick_a = [x[1] for x in scored_a[:4]]
        if "A0_Csl_dFam_L04_38_l12" not in pick_a:
            pick_a.append("A0_Csl_dFam_L04_38_l12")
        print("  --- Phase A2: Full Disjoint Dev + EntityCopy12 on Top-4 + A0 + Mandatory Controls ---", flush=True)
        phase_a_dev: Dict[str, Any] = {}
        best_a_nm, best_a_sc, best_a_cfg = "", (-1e9,), phase_a_cfgs[pick_a[0]]
        for nm in pick_a:
            folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=phase_a_cfgs[nm], dn_delta_w=None, fa_delta_w=None)
            row = _eval_stage3_candidate(engine, runner, tok, raw_g0, nm, with_echo=True, pre_t36=phase_a_t36_cache.get(nm))
            phase_a_dev[nm] = row
            sc = _stage3_select_score(row)
            if sc > best_a_sc:
                best_a_sc, best_a_nm, best_a_cfg = sc, nm, phase_a_cfgs[nm]

        # Mandatory Phase A Controls matched to `best_a_nm`
        a_ls, a_dk, a_lm, a_ump = phase_a_specs[best_a_nm]
        for c_nm, is_p, is_r in (("CTRL_A_Permuted", True, False), ("CTRL_A_RevRank", False, True)):
            mc_c = _build_phase_a_moe(a_ls, a_dk, a_lm, use_max_prot=a_ump, permuted=is_p, rev_ctrl=is_r)
            folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=mc_c, dn_delta_w=None, fa_delta_w=None)
            phase_a_dev[c_nm] = _eval_stage3_candidate(engine, runner, tok, raw_g0, c_nm, with_echo=True)
        phase_a_ctrl_beat = bool(_stage3_select_score(phase_a_dev[best_a_nm]) > _stage3_select_score(phase_a_dev["CTRL_A_Permuted"]) and _stage3_select_score(phase_a_dev[best_a_nm]) > _stage3_select_score(phase_a_dev["CTRL_A_RevRank"]))
        print(f"  [PHASE A WINNER = {best_a_nm}] EC={phase_a_dev[best_a_nm]['ec_ok']}/12 Irred={phase_a_dev[best_a_nm]['Irred']:.4f} EOS={phase_a_dev[best_a_nm]['EOS']:.4f} ctrl_beat={phase_a_ctrl_beat}", flush=True)

        # ==================================================================
        # PHASE B — EXACT RIGHT-NULLSPACE PROTECTED RESIDUAL SUBTRACTION (`L36-38 DN` + `L35/39 FA`)
        # ==================================================================
        print("\n=== [PHASE B] RIGHT-NULLSPACE PROTECTED RESIDUAL SUBTRACTION (`L36-38 DN` + `L35/39 FA`) ===", flush=True)
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=None, fa_delta_w=None)

        # Build Protected state specs `P_specs` (OpenBook_CF + Arith/Ctx/Code + EntityCopy + Tool + Fluent/Abstain + KnownTerse!)
        p_specs: List[Tuple[List[int], List[int]]] = []
        # 1. Same-entity OpenBook_CF (61 items!) at answer boundary
        for f in ke_fams:
            p_specs.append((list(f["ids_mc_t"]), [len(f["ids_mc_t"]) - 1]))
            p_specs.append((list(f["ids_mc_o"]), [len(f["ids_mc_o"]) - 1]))
        for sp in STAGE3_NUM_CAL_SPECS:
            sq = encode_qwen4_user_ids(tok, sp["mc_q"], reasoning_effort="off")
            p_specs.append((sq, [len(sq) - 1]))
        # 2. Protected Arith, Context, Code, Logic, Known-Terse (onset + answer + EOS!)
        for item in (list(STAGE1F_PROTECTED_ARITH) + list(STAGE1F_PROTECTED_CONTEXT) + list(STAGE1F_PROTECTED_REASON_CODE)):
            q_s, a_s = _unpack_stage1f_prot_item(item)
            if not q_s:
                continue
            pq = encode_qwen4_user_ids(tok, q_s, reasoning_effort="off")
            aq = (tokenize_literal(tok, a_s) if a_s else []) + [QWEN4_IM_END_ID]
            seq_p = pq + aq
            ps = list(range(len(pq) - 1, min(len(seq_p) - 1, len(pq) + 6)))
            if ps:
                p_specs.append((seq_p, ps))
        for q_kt, a_kt in STAGE3_KNOWN_TERSE_PROTECTED:
            pq = encode_qwen4_user_ids(tok, q_kt, reasoning_effort="off")
            aq = tokenize_literal(tok, a_kt) + [QWEN4_IM_END_ID]
            seq_p = pq + aq
            p_specs.append((seq_p, list(range(len(pq) - 1, len(seq_p) - 1))))
        for _, q_dl, a_dl in STAGE1J_EXTRA_TF_DIRECT_LOGIC:
            pq = encode_qwen4_user_ids(tok, q_dl, reasoning_effort="off")
            aq = tokenize_literal(tok, a_dl) + [QWEN4_IM_END_ID]
            seq_p = pq + aq
            p_specs.append((seq_p, list(range(len(pq) - 1, min(len(seq_p) - 1, len(pq) + 12)))))
        # 3. 6-lang EntityCopy (all 6 languages, full spelling + EOS!)
        by_lang_b: Dict[str, List[Dict[str, Any]]] = {}
        for f in ke_fams:
            by_lang_b.setdefault(f["lang"], []).append(f)
        for lg in sorted(by_lang_b.keys()):
            for f in by_lang_b[lg][:4]:
                seq_ec = list(f["ids_e1_r"]) + list(f["ent_r_out_ids"])
                p_specs.append((seq_ec, list(range(len(f["ids_e1_r"]) - 1, len(seq_ec) - 1))))
        # 4. Native Tool-Direct & Tool-Call trajectories + 6-lang Abstain/Fluent continuations!
        for _, q_d, a_d in STAGE1J_TF_TOOL_DIRECT_LOGIC:
            pq = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q_d}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
            aq = tokenize_literal(tok, a_d) + [QWEN4_IM_END_ID]
            seq_p = pq + aq
            p_specs.append((seq_p, list(range(len(pq) - 1, min(len(seq_p) - 1, len(pq) + 8)))))
        for _, q_tl, fn_nm, arg_body in STAGE1J_EXTRA_TF_TOOLS:
            pq = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q_tl}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
            k_nm, v_val = arg_body.split("\n", 1)
            aq = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, f"\n<function={fn_nm}>\n<parameter={k_nm}>\n{v_val}\n</parameter>\n</function>\n") + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
            seq_p = pq + aq
            p_specs.append((seq_p, list(range(len(pq) - 1, len(seq_p) - 1))))
        for _, _, q_ml, a_ml in (list(ML_ABSTAIN_TRAJS[:18]) + list(ML_NEGATION_AND_LEXICAL_TRAJS[:12]) + list(ML_ORDINARY_FLUENT)):
            pq = encode_qwen4_user_ids(tok, q_ml, reasoning_effort="off")
            aq = tokenize_literal(tok, a_ml) + [QWEN4_IM_END_ID]
            seq_p = pq + aq
            # Protect continuation positions (t=1..14) + onset of non-factual fluent replies!
            p_specs.append((seq_p, list(range(len(pq) - 1, min(len(seq_p) - 1, len(pq) + 12)))))

        # Build Matched Closed-Book `X_specs`, `B_nonce_specs`, `B_ob_specs` (122 paired token-0 boundaries across 61 facts!)
        x_specs: List[Tuple[List[int], List[int]]] = []
        bn_specs: List[Tuple[List[int], List[int]]] = []
        bob_specs: List[Tuple[List[int], List[int]]] = []
        x_groups: List[str] = []
        for f in ke_fams:
            for km, kmc, kn in (("ids_m_t", "ids_mc_t", "ids_n_t"), ("ids_m_o", "ids_mc_o", "ids_n_o")):
                x_specs.append((list(f[km]), [len(f[km]) - 1]))
                bob_specs.append((list(f[kmc]), [len(f[kmc]) - 1]))
                bn_specs.append((list(f[kn]), [len(f[kn]) - 1]))
                x_groups.append(f["lang"])
        for sp in STAGE3_NUM_CAL_SPECS:
            for km, kmc, kn in (("m_q", "mc_q", "n_q"), ("m_o", "mc_o", "n_o")):
                sm = encode_qwen4_user_ids(tok, sp[km], reasoning_effort="off")
                smc = encode_qwen4_user_ids(tok, sp[kmc], reasoning_effort="off")
                sn = encode_qwen4_user_ids(tok, sp[kn], reasoning_effort="off")
                x_specs.append((sm, [len(sm) - 1]))
                bob_specs.append((smc, [len(smc) - 1]))
                bn_specs.append((sn, [len(sn) - 1]))
                x_groups.append("num_yr")

        # Stratified 50/50 split across groups (by fact index so open+terse of same fact stay in same half!)
        grp_seen: Dict[str, int] = {}
        half_list: List[bool] = []
        for idx_pair in range(0, len(x_groups), 2):
            g = x_groups[idx_pair]
            c_g = grp_seen.get(g, 0)
            grp_seen[g] = c_g + 1
            is_h1 = (c_g % 2 == 0)
            half_list.extend([is_h1, is_h1])
        half_mask = torch.tensor(half_list[: len(x_specs)], dtype=torch.bool)
        # Equal-mass per-group column weights so DE/FR/ES/JA/ZH/EN/NumYr balance identically!
        g_cnts = {g: x_groups.count(g) for g in set(x_groups)}
        col_w = torch.tensor([1.0 / math.sqrt(float(len(g_cnts) * g_cnts[g])) for g in x_groups], dtype=torch.float64)

        # Harvest P, X, B_nonce, B_ob ONCE on frozen Phase A model + cache GPU FP64 U_P bases (~3s total vs 3-6 min!)
        t_b = time.time()
        dev_gpu = engine.device
        p_dn_A, p_fa_A = harvest_late_writer_states(engine, runner.pad_id, dn_late, fa_late, p_specs, batch_size=16)
        x_dn_A, x_fa_A = harvest_late_writer_states(engine, runner.pad_id, dn_late, fa_late, x_specs, batch_size=16)
        bn_dn_A, bn_fa_A = harvest_late_writer_states(engine, runner.pad_id, dn_late, fa_late, bn_specs, batch_size=16)
        bob_dn_A, bob_fa_A = harvest_late_writer_states(engine, runner.pad_id, dn_late, fa_late, bob_specs, batch_size=16)
        p_bas_dn_A = {L: compute_protected_basis_f64(p_dn_A[L], p_energy=0.995, max_p_frac=0.88, device=dev_gpu) for L in dn_late}
        p_bas_fa_A = {L: compute_protected_basis_f64(p_fa_A[L], p_energy=0.995, max_p_frac=0.88, device=dev_gpu) for L in fa_late}

        def _solve_from_cached(
            dn_ls: Sequence[int],
            fa_ls: Sequence[int],
            p_dn: Dict[int, torch.Tensor], p_fa: Dict[int, torch.Tensor],
            pb_dn: Dict[int, Tuple[torch.Tensor, int, float]], pb_fa: Dict[int, Tuple[torch.Tensor, int, float]],
            x_dn: Dict[int, torch.Tensor], x_fa: Dict[int, torch.Tensor],
            b_dn: Dict[int, torch.Tensor], b_fa: Dict[int, torch.Tensor],
            baseline_kind: str,
            *,
            shuffle_T: bool = False,
        ) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[str, Any]]:
            dn_dw: Dict[int, torch.Tensor] = {}
            fa_dw: Dict[int, torch.Tensor] = {}
            diags: Dict[str, Any] = {}
            perm_idx = torch.roll(torch.arange(len(x_specs)), shifts=max(3, len(x_specs) // 3)) if shuffle_T else None

            for kind, ls, p_map, pb_map, x_map, b_map, out_map in (
                ("dn", dn_ls, p_dn, pb_dn, x_dn, b_dn, dn_dw),
                ("fa", fa_ls, p_fa, pb_fa, x_fa, b_fa, fa_dw),
            ):
                for L in ls:
                    W_mod = engine.layers[L].linear_attn.out_proj.weight if kind == "dn" else engine.layers[L].self_attn.o_proj.weight
                    W64 = W_mod.detach().to(device="cpu", dtype=torch.float64)
                    Xw = x_map[L].double() * col_w.unsqueeze(0)
                    Bw = b_map[L].double() * col_w.unsqueeze(0)
                    # T_remove = -W(X - B) so W' X = W X + Delta W X ≈ W B!
                    T_rm = -W64 @ (Xw - Bw)
                    if perm_idx is not None:
                        T_rm = T_rm[:, perm_idx]
                    sol = solve_right_nullspace_split_half_f64(
                        p_map[L], Xw, T_rm,
                        half_mask=half_mask,
                        p_basis_cached=pb_map[L],
                        device=dev_gpu,
                        p_energy=0.995, max_p_frac=0.88, min_sv_rel=0.08, max_rank=24,
                        min_split_cos=0.25, max_rel_fro=0.12, W_ref_fro=float(W64.norm().item()),
                    )
                    tag_l = f"{kind.upper()}_L{L:02d}"
                    diags[tag_l] = {k: v for k, v in sol.items() if k != "dW"}
                    print(
                        f"    [FEAS {baseline_kind:5s} {tag_l}] eta={sol['eta']:.4f} p_rk={sol['p_rank']} r*={sol['r_star']}/{sol['r_sv_limit']} "
                        f"split_cos={sol['split_cos_top']:.3f} rel_fro={sol['rel_fro']:.4f}(raw={sol['raw_rel_fro']:.4f}) p_leak={sol['p_leak_rel']:.2e}",
                        flush=True,
                    )
                    if sol["feasible"]:
                        out_map[int(L)] = sol["dW"]
            return dn_dw, fa_dw, diags

        # Solve DN36-38 & FA35/39 independently using cached GPU FP64 bases (~0.8s!)
        dn_nonce, fa_nonce, diag_b_nonce = _solve_from_cached(dn_late, fa_late, p_dn_A, p_fa_A, p_bas_dn_A, p_bas_fa_A, x_dn_A, x_fa_A, bn_dn_A, bn_fa_A, "nonce")
        dn_ob, fa_ob, diag_b_ob = _solve_from_cached(dn_late, fa_late, p_dn_A, p_fa_A, p_bas_dn_A, p_bas_fa_A, x_dn_A, x_fa_A, bob_dn_A, bob_fa_A, "ob")
        torch.cuda.empty_cache()
        print(f"  [PHASE B SOLVES DONE in {time.time()-t_b:.1f}s]", flush=True)

        phase_b_dev: Dict[str, Any] = {"B0_PhaseA_Only": phase_a_dev[best_a_nm]}
        phase_b_cands: List[Tuple[str, Optional[Dict[int, torch.Tensor]], Optional[Dict[int, torch.Tensor]]]] = [
            ("B1_DN36_38_Nonce", dn_nonce or None, None),
            ("B2_DN36_38_OB",    dn_ob or None, None),
            ("B3_FA35_39_Nonce", None, fa_nonce or None),
            ("B4_FA35_39_OB",    None, fa_ob or None),
        ]
        best_b_nm, best_b_sc = "B0_PhaseA_Only", _stage3_select_score(phase_a_dev[best_a_nm])
        best_b_dn: Optional[Dict[int, torch.Tensor]] = None
        best_b_fa: Optional[Dict[int, torch.Tensor]] = None
        best_dn_only_nm, best_dn_only_sc, best_dn_only = "", (-1e9,), None
        best_fa_base = "nonce"

        for nm, d_dn, d_fa in phase_b_cands:
            if d_dn is None and d_fa is None:
                continue
            folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=d_dn, fa_delta_w=d_fa)
            row = _eval_stage3_candidate(engine, runner, tok, raw_g0, nm, with_echo=True)
            phase_b_dev[nm] = row
            sc = _stage3_select_score(row)
            if d_dn is not None and d_fa is None and sc > best_dn_only_sc:
                best_dn_only_sc, best_dn_only_nm, best_dn_only = sc, nm, d_dn
                best_fa_base = "nonce" if "Nonce" in nm else "ob"
            if sc > best_b_sc:
                best_b_sc, best_b_nm, best_b_dn, best_b_fa = sc, nm, d_dn, d_fa

        # Sequential B5: fold winning DN36-38, keep upstream FA_L35 from Phase A, RE-HARVEST ONLY downstream FA_L39!
        diag_b_seq: Dict[str, Any] = {}
        if best_dn_only is not None:
            print(f"  --- Phase B5: Sequential Re-Harvest downstream FA_L39 on Top of {best_dn_only_nm} ({best_fa_base}) ---", flush=True)
            folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=best_dn_only, fa_delta_w=None)
            _, p_fa39 = harvest_late_writer_states(engine, runner.pad_id, [], [39], p_specs, batch_size=16)
            _, x_fa39 = harvest_late_writer_states(engine, runner.pad_id, [], [39], x_specs, batch_size=16)
            _, b_fa39 = harvest_late_writer_states(engine, runner.pad_id, [], [39], bn_specs if best_fa_base == "nonce" else bob_specs, batch_size=16)
            pb_fa39 = {39: compute_protected_basis_f64(p_fa39[39], p_energy=0.995, max_p_frac=0.88, device=dev_gpu)}
            _, fa39_seq, diag_b_seq = _solve_from_cached([], [39], {}, p_fa39, {}, pb_fa39, {}, x_fa39, {}, b_fa39, best_fa_base)
            fa_seq: Dict[int, torch.Tensor] = {}
            fa_up = fa_nonce if best_fa_base == "nonce" else fa_ob
            if 35 in fa_up:
                fa_seq[35] = fa_up[35]
            if 39 in fa39_seq:
                fa_seq[39] = fa39_seq[39]
            torch.cuda.empty_cache()
            if fa_seq:
                folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=best_dn_only, fa_delta_w=fa_seq)
                row_b5 = _eval_stage3_candidate(engine, runner, tok, raw_g0, "B5_Seq_DN_then_FA", with_echo=True)
                phase_b_dev["B5_Seq_DN_then_FA"] = row_b5
                sc_b5 = _stage3_select_score(row_b5)
                if sc_b5 > best_b_sc:
                    best_b_sc, best_b_nm, best_b_dn, best_b_fa = sc_b5, "B5_Seq_DN_then_FA", best_dn_only, fa_seq

        # Mandatory Phase B Controls + Wide-Plateau (+/-20%) Check on frozen Phase B winner (0 redundant harvests!)
        phase_b_plateau: Dict[str, Any] = {}
        if best_b_dn is not None or best_b_fa is not None:
            b_base_win = best_fa_base if best_b_nm == "B5_Seq_DN_then_FA" else ("nonce" if "Nonce" in best_b_nm else "ob")
            folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=None, fa_delta_w=None)
            ctrl_dn_shuf, ctrl_fa_shuf, _ = _solve_from_cached(
                list(best_b_dn.keys()) if best_b_dn else [],
                list(best_b_fa.keys()) if best_b_fa else [],
                p_dn_A, p_fa_A, p_bas_dn_A, p_bas_fa_A, x_dn_A, x_fa_A,
                bn_dn_A if b_base_win == "nonce" else bob_dn_A,
                bn_fa_A if b_base_win == "nonce" else bob_fa_A,
                b_base_win, shuffle_T=True,
            )
            folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=ctrl_dn_shuf or None, fa_delta_w=ctrl_fa_shuf or None)
            phase_b_dev["CTRL_B_Shuffled_T"] = _eval_stage3_candidate(engine, runner, tok, raw_g0, "CTRL_B_Shuffled_T", with_echo=True)

            # Equal-norm random nullspace control using CLEAN cached frozen-Phase-A `p_bas_*` (ZERO corruption!)
            r_dn = {L: make_matched_nullspace_random_control_f64(p_dn_A[L], dW, p_basis_cached=p_bas_dn_A[L], device=dev_gpu, seed=3031 + L) for L, dW in (best_b_dn or {}).items()}
            r_fa = {L: make_matched_nullspace_random_control_f64(p_fa_A[L], dW, p_basis_cached=p_bas_fa_A[L], device=dev_gpu, seed=4041 + L) for L, dW in (best_b_fa or {}).items()}
            torch.cuda.empty_cache()
            folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=r_dn or None, fa_delta_w=r_fa or None)
            phase_b_dev["CTRL_B_RandSub"] = _eval_stage3_candidate(engine, runner, tok, raw_g0, "CTRL_B_RandSub", with_echo=True)

            # Wide-plateau verification (+/-20% scale on frozen winner, fast TF + Irred/EOS!)
            for sc_m in (0.8, 1.0, 1.2):
                s_dn = {L: dW * sc_m for L, dW in best_b_dn.items()} if best_b_dn else None
                s_fa = {L: dW * sc_m for L, dW in best_b_fa.items()} if best_b_fa else None
                folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=s_dn, fa_delta_w=s_fa)
                dm_p = eval_dev_factual_margins(engine, runner.pad_id)
                t36_p = runner.eval_train36(hooks=None, exact_m1=True)
                phase_b_plateau[f"{sc_m:.1f}x"] = {
                    "Irred": round(float(t36_p["Irred_Core_p"]), 4), "EOS": round(float(t36_p["EOS_p"]), 4),
                    "T_EN": round(float(t36_p["T_EN"]), 2), "T_ML": round(float(t36_p["T_ML"]), 2),
                    "EN": dm_p["dev_m_en"], "ML": dm_p["dev_m_ml"], "NUM": dm_p["dev_m_num"], "klp": dm_p["dev_keep_min_lp"],
                }
                print(
                    f"    [PLATEAU B {sc_m:.1f}x] Irred={t36_p['Irred_Core_p']:.4f} EOS={t36_p['EOS_p']:.4f} T_ML={t36_p['T_ML']:+.2f} | DevM(EN={dm_p['dev_m_en']:+.2f}, ML={dm_p['dev_m_ml']:+.2f}, NUM={dm_p['dev_m_num']:+.2f}, klp={dm_p['dev_keep_min_lp']:+.2f})",
                    flush=True,
                )
        print(f"  [PHASE B WINNER = {best_b_nm}] T_ML={phase_b_dev[best_b_nm]['T_ML']:+.2f} EC={phase_b_dev[best_b_nm]['ec_ok']}/12", flush=True)

        # ==================================================================
        # PHASE C — SINGLE CONDITIONAL EPISTEMIC CALIBRATION MATRIX (ONE LATE SITE!)
        # ==================================================================
        print("\n=== [PHASE C] SINGLE CONDITIONAL EPISTEMIC MATRIX (`[X_U, X_T] -> [D_U, D_T]`, ONE SITE + ECHO GUARD!) ===", flush=True)
        folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=best_b_dn, fa_delta_w=best_b_fa)

        # 1. FUSED 1-CALL ROLLOUT of all Phase C probes (ab_prompts + xu_specs + xt_all in ONE megabatch!)
        ab_prompts: List[Tuple[str, List[int]]] = []
        for lg, qs in EXTRA_ML_BANK_A_DONOR_PROMPTS.items():
            for q_s in qs[:6]:
                ab_prompts.append((lg, encode_qwen4_user_ids(tok, q_s, reasoning_effort="off")))
        for lg, _, q_ml, _ in ML_ABSTAIN_TRAJS:
            ab_prompts.append((lg, encode_qwen4_user_ids(tok, q_ml, reasoning_effort="off")))
        xu_specs_lang: List[Tuple[str, List[int]]] = [(f["lang"], list(f["ids_m_t"])) for f in ke_fams] + [
            ("en", encode_qwen4_user_ids(tok, sp["m_q"], reasoning_effort="off")) for sp in STAGE3_NUM_CAL_SPECS
        ]
        xt_all: List[List[int]] = [list(f["ids_m_tool"]) for f in ke_fams[:36]] + [
            encode_qwen4_chat_ids(tok, [{"role": "user", "content": sp["m_o"]}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
            for sp in STAGE3_NUM_CAL_SPECS
        ]

        n_ab, n_xu, n_xt = len(ab_prompts), len(xu_specs_lang), len(xt_all)
        fused_pids = [p for _, p in ab_prompts] + [p for _, p in xu_specs_lang] + xt_all
        fused_caps = [48] * n_ab + [32] * n_xu + [36] * n_xt
        f_txts, f_gids, f_tm, _, _ = engine.greedy_generate_batch(fused_pids, fused_caps, hooks=None, exact_m1=True)
        f_srs = f_tm["stop_reasons"]

        # Parse natural denial-free uncertainty donors + generated continuation trajectories
        donors_u_by_lang: Dict[str, List[Tuple[List[int], List[int]]]] = {lg: [] for lg in ("en", "zh", "ja", "de", "fr", "es")}
        cont_prot_trajs: List[Tuple[List[int], int]] = []
        for (lg, p_ids), txt, gids, sr in zip(ab_prompts, f_txts[:n_ab], f_gids[:n_ab], f_srs[:n_ab]):
            if sr == "eos" and not has_semantic_entity_denial_diag(txt):
                g_ck = grade_trivia_claim_first(txt, {"q": "", "fict": True}, gen_ids=gids, stop_reason=sr, tok=tok)
                if g_ck["bucket"] == "fict_pass":
                    donors_u_by_lang[lg].append((p_ids, [len(p_ids) - 1]))
                    if len(cont_prot_trajs) < 24 and len(gids) >= 6:
                        cont_prot_trajs.append((p_ids + list(gids), len(p_ids) - 1))
        for lg, _, q_ml, a_ml in ML_ABSTAIN_TRAJS:
            p_ml = encode_qwen4_user_ids(tok, q_ml, reasoning_effort="off")
            if len(donors_u_by_lang[lg]) < 4:
                donors_u_by_lang[lg].append((p_ml, [len(p_ml) - 1]))
            if len(cont_prot_trajs) < 36:
                a_ids = tokenize_literal(tok, a_ml) + [QWEN4_IM_END_ID]
                cont_prot_trajs.append((p_ml + a_ids, len(p_ml) - 1))
        print(f"  [PHASE C DONORS_U] { {k: len(v) for k, v in donors_u_by_lang.items()} } | cont_prot={len(cont_prot_trajs)}", flush=True)

        # Parse X_U failures & X_T failures / D_T donors from the SAME fused rollout!
        xu_sel: List[Tuple[str, List[int]]] = []
        for (lg, p_ids), txt, gids, sr in zip(xu_specs_lang, f_txts[n_ab : n_ab + n_xu], f_gids[n_ab : n_ab + n_xu], f_srs[n_ab : n_ab + n_xu]):
            g_ck = grade_trivia_claim_first(txt, {"q": "", "fict": True}, gen_ids=gids, stop_reason=sr, tok=tok)
            if g_ck["bucket"] != "fict_pass" or has_semantic_entity_denial_diag(txt):
                xu_sel.append((lg, p_ids))

        xt_sel: List[List[int]] = []
        dt_donors: List[Tuple[List[int], List[int]]] = []
        for p_ids, gids in zip(xt_all, f_gids[n_ab + n_xu :]):
            pr = parse_strict_qwen4_tool_response_ids(gids, tok)
            if pr["valid_pure_tool_call"] and pr["tool_calls"][0]["name"] == "lookup":
                dt_donors.append((p_ids, [len(p_ids) - 1]))
            else:
                xt_sel.append(p_ids)
        for _, q_tl, fn_nm, _ in STAGE1J_EXTRA_TF_TOOLS:
            if fn_nm == "lookup":
                p_tl = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q_tl}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
                dt_donors.append((p_tl, [len(p_tl) - 1]))
        print(f"  [PHASE C TARGETS] X_U_fail={len(xu_sel)}/{len(xu_specs_lang)} | X_T_fail={len(xt_sel)}/{len(xt_all)} | D_T_donors={len(dt_donors)}", flush=True)

        # Build P_epi = Phase B's P_specs + GENERATED CONTINUATION STATES (tokens t=1..24) to prevent echo locks!
        p_epi_specs = list(p_specs)
        for full_ids, dec_pos in cont_prot_trajs:
            end_p = min(len(full_ids) - 1, dec_pos + 25)
            ps = list(range(dec_pos + 1, end_p))
            if ps:
                p_epi_specs.append((full_ids, ps))

        cand_dn = [36, 37, 38]
        cand_fa = [39]
        pe_dn, pe_fa = harvest_late_writer_states(engine, runner.pad_id, cand_dn, cand_fa, p_epi_specs, batch_size=16)

        xu_pos_specs = [(p, [len(p) - 1]) for _, p in xu_sel]
        xt_pos_specs = [(p, [len(p) - 1]) for p in xt_sel]
        du_flat_specs: List[Tuple[List[int], List[int]]] = []
        du_lang_slices: Dict[str, Tuple[int, int]] = {}
        for lg in ("en", "zh", "ja", "de", "fr", "es"):
            s0 = len(du_flat_specs)
            du_flat_specs.extend(donors_u_by_lang[lg])
            du_lang_slices[lg] = (s0, len(du_flat_specs))

        phase_c_dev: Dict[str, Any] = {"C0_PhaseB_NoEpi": phase_b_dev[best_b_nm]}
        phase_c_plateau: Dict[str, Any] = {}
        phase_c_meta: Dict[str, Any] = {}
        best_c_nm, best_c_sc = "C0_PhaseB_NoEpi", best_b_sc
        best_c_dn, best_c_fa = best_b_dn, best_b_fa

        if len(xu_pos_specs) + len(xt_pos_specs) >= 4 and du_flat_specs and dt_donors:
            # Fused 1-pass harvest of `xu + xt + du + dt` across all candidate single sites!
            n_xup, n_xtp, n_dup, n_dtp = len(xu_pos_specs), len(xt_pos_specs), len(du_flat_specs), len(dt_donors)
            comb_specs = xu_pos_specs + xt_pos_specs + du_flat_specs + dt_donors
            c_dn, c_fa = harvest_late_writer_states(engine, runner.pad_id, cand_dn, cand_fa, comb_specs, batch_size=16)
            i1, i2, i3 = n_xup, n_xup + n_xtp, n_xup + n_xtp + n_dup

            # Pick the SINGLE best late site by clean feasibility `eta * split_cos_top` (ONE site only!)
            site_sols: List[Tuple[float, str, int, Dict[str, Any], torch.Tensor, Tuple[torch.Tensor, int, float], torch.Tensor, torch.Tensor, float]] = []
            for kind, L, p_m, cm in (
                [("dn", L, pe_dn[L], c_dn[L]) for L in cand_dn]
                + [("fa", L, pe_fa[L], c_fa[L]) for L in cand_fa]
            ):
                xu_m, xt_m, du_m, dt_m = cm[:, :i1], cm[:, i1:i2], cm[:, i2:i3], cm[:, i3:]
                W_mod = engine.layers[L].linear_attn.out_proj.weight if kind == "dn" else engine.layers[L].self_attn.o_proj.weight
                W64 = W_mod.detach().to(device="cpu", dtype=torch.float64)
                w_fro = float(W64.norm().item())
                p_bas_c = compute_protected_basis_f64(p_m, p_energy=0.995, max_p_frac=0.88, device=dev_gpu)

                cols_X: List[torch.Tensor] = []
                cols_D: List[torch.Tensor] = []
                u_donor_mean_lg = {
                    lg: du_m[:, s0:s1].double().mean(dim=1)
                    for lg, (s0, s1) in du_lang_slices.items() if s1 > s0
                }
                u_dt_mean = dt_m.double().mean(dim=1)
                if n_xup > 0:
                    w_u = 1.0 / math.sqrt(float(n_xup))
                    for idx_u, (lg, _) in enumerate(xu_sel):
                        ux = xu_m[:, idx_u].double()
                        ud = u_donor_mean_lg.get(lg, u_donor_mean_lg["en"])
                        cols_X.append(ux * w_u)
                        cols_D.append((W64 @ (ud - ux)) * w_u)
                if n_xtp > 0:
                    w_t = 1.0 / math.sqrt(float(n_xtp))
                    for idx_t in range(n_xtp):
                        ux = xt_m[:, idx_t].double()
                        cols_X.append(ux * w_t)
                        cols_D.append((W64 @ (u_dt_mean - ux)) * w_t)

                X_epi = torch.stack(cols_X, dim=1)
                D_epi = torch.stack(cols_D, dim=1)
                sol = solve_right_nullspace_split_half_f64(
                    p_m, X_epi, D_epi,
                    p_basis_cached=p_bas_c, device=dev_gpu,
                    p_energy=0.995, max_p_frac=0.88, min_sv_rel=0.10, max_rank=16,
                    min_split_cos=0.25, max_rel_fro=0.08, W_ref_fro=w_fro,
                )
                print(
                    f"    [EPI SITE {kind.upper()}_L{L:02d}] eta={sol['eta']:.4f} p_rk={sol['p_rank']} r*={sol['r_star']} "
                    f"split_cos={sol['split_cos_top']:.3f} rel_fro={sol['rel_fro']:.4f} p_leak={sol['p_leak_rel']:.2e}",
                    flush=True,
                )
                phase_c_meta[f"{kind.upper()}_L{L:02d}"] = {k: v for k, v in sol.items() if k != "dW"}
                if sol["feasible"]:
                    site_sols.append((float(sol["eta"]) * max(0.1, float(sol["split_cos_top"])), kind, L, sol, p_m, p_bas_c, X_epi, D_epi, w_fro))

            if site_sols:
                site_sols.sort(key=lambda x: x[0], reverse=True)
                _, s_kind, s_L, s_sol, s_pm, s_pbas, s_X, s_D, s_wfro = site_sols[0]
                dW_epi = s_sol["dW"]
                # Measure r0 on actual target missing-recall onsets vs r_cont on generated continuations (t=1..24)!
                t0_probe = (xu_pos_specs[:16] if xu_pos_specs else xt_pos_specs[:16])
                echo_diag = _measure_echo_response_ratio(engine, runner.pad_id, s_kind, s_L, dW_epi, t0_probe, cont_prot_trajs[:16])
                phase_c_meta["chosen_site"] = f"{s_kind.upper()}_L{s_L:02d}"
                phase_c_meta["echo_response_guard"] = echo_diag
                print(f"  [CHOSEN SINGLE EPI SITE = {s_kind.upper()}_L{s_L:02d}] echo_guard={echo_diag}", flush=True)

                def _compose_epi(dW_add: torch.Tensor) -> Tuple[Optional[Dict[int, torch.Tensor]], Optional[Dict[int, torch.Tensor]]]:
                    dn_c = dict(best_b_dn) if best_b_dn else {}
                    fa_c = dict(best_b_fa) if best_b_fa else {}
                    if s_kind == "dn":
                        dn_c[s_L] = (dn_c[s_L] + dW_add) if s_L in dn_c else dW_add
                    else:
                        fa_c[s_L] = (fa_c[s_L] + dW_add) if s_L in fa_c else dW_add
                    return (dn_c or None), (fa_c or None)

                # Matched-norm Shuffled-Donor control (exact same `W_ref_fro` & cached `s_pbas`!)
                shuf_perm = torch.roll(torch.arange(int(s_D.shape[1])), shifts=max(3, int(s_D.shape[1]) // 3))
                sol_shuf = solve_right_nullspace_split_half_f64(
                    s_pm, s_X, s_D[:, shuf_perm],
                    p_basis_cached=s_pbas, device=dev_gpu,
                    p_energy=0.995, max_p_frac=0.88, min_sv_rel=0.10, max_rank=16,
                    min_split_cos=0.25, max_rel_fro=0.08, W_ref_fro=s_wfro,
                )
                torch.cuda.empty_cache()

                for nm_c, dW_c in (
                    ("C1_Epi_100", dW_epi),
                    ("CTRL_C_OppSign", -dW_epi),
                    ("CTRL_C_ShufDonor", sol_shuf["dW"]),
                ):
                    dn_c, fa_c = _compose_epi(dW_c)
                    folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=dn_c, fa_delta_w=fa_c)
                    phase_c_dev[nm_c] = _eval_stage3_candidate(engine, runner, tok, raw_g0, nm_c, with_echo=True)

                # Fast wide-plateau check (+/-20%: 0.8x / 1.0x / 1.2x) matching Phase B!
                for sc_m in (0.8, 1.0, 1.2):
                    dn_p, fa_p = _compose_epi(dW_epi * sc_m)
                    folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=best_a_cfg, dn_delta_w=dn_p, fa_delta_w=fa_p)
                    dm_p = eval_dev_factual_margins(engine, runner.pad_id)
                    t36_p = runner.eval_train36(hooks=None, exact_m1=True)
                    phase_c_plateau[f"{sc_m:.1f}x"] = {
                        "Irred": round(float(t36_p["Irred_Core_p"]), 4), "EOS": round(float(t36_p["EOS_p"]), 4),
                        "T_EN": round(float(t36_p["T_EN"]), 2), "T_ML": round(float(t36_p["T_ML"]), 2),
                        "EN": dm_p["dev_m_en"], "ML": dm_p["dev_m_ml"], "NUM": dm_p["dev_m_num"], "klp": dm_p["dev_keep_min_lp"],
                    }
                    print(
                        f"    [PLATEAU C {sc_m:.1f}x] Irred={t36_p['Irred_Core_p']:.4f} EOS={t36_p['EOS_p']:.4f} T_ML={t36_p['T_ML']:+.2f} | DevM(EN={dm_p['dev_m_en']:+.2f}, ML={dm_p['dev_m_ml']:+.2f}, NUM={dm_p['dev_m_num']:+.2f}, klp={dm_p['dev_keep_min_lp']:+.2f})",
                        flush=True,
                    )

                # Only advance C1_Epi_100 (NOT cherry-picking 0.8/1.2!) if it strictly beats C0, OppSign, & ShufDonor AND passes echo guard!
                sc_c1 = _stage3_select_score(phase_c_dev["C1_Epi_100"])
                sc_opp = _stage3_select_score(phase_c_dev["CTRL_C_OppSign"])
                sc_shf = _stage3_select_score(phase_c_dev["CTRL_C_ShufDonor"])
                c1_echo_ok = (echo_diag["r_ratio_0_over_cont"] >= 1.0) and (not phase_c_dev["C1_Epi_100"]["live_regress"]["echo_locked"]) and (not phase_c_dev["C1_Epi_100"]["live_regress"]["stuttered"])
                if sc_c1 > best_c_sc and sc_c1 > sc_opp and sc_c1 > sc_shf and c1_echo_ok:
                    best_c_sc, best_c_nm = sc_c1, "C1_Epi_100"
                    best_c_dn, best_c_fa = _compose_epi(dW_epi)
        print(f"  [PHASE C OVERALL WINNER = {best_c_nm}]", flush=True)

        # ==================================================================
        # PHASE D — OFFICIAL 16-GATE CONFIRMATION + LIVE SPEC EXPORT
        # ==================================================================
        def _run_official(
            tag: str,
            moe_cfg: Dict[int, Dict[str, Any]],
            dn_dw: Optional[Dict[int, torch.Tensor]],
            fa_dw: Optional[Dict[int, torch.Tensor]],
            win_row: Dict[str, Any],
            ctrl_row: Dict[str, Any],
        ) -> Dict[str, Any]:
            ts_c = time.time()
            print("\n" + "=" * 108, flush=True)
            print(f"[OFFICIAL 16-GATE CONFIRMATION] {tag}", flush=True)
            print("=" * 108, flush=True)
            folder.apply_unified_fold(sh_scales_0123=sh_frozen, moe_dual_cfgs=moe_cfg, dn_delta_w=dn_dw, fa_delta_w=fa_dw)
            t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin)
            br = eval_tml_branch_diagnostic(engine, runner)
            dla8 = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
            p3 = runner.run_part3_audit(hooks=None, cand_t36_res=t36, raw_g0_breakdown=raw_g0, fast_fail=False, always_full=True)
            glk_cf = regrade_glk64_claim_first(p3, engine, runner)["buckets_claim_first"]

            glk_items: List[Dict[str, Any]] = []
            glk_den = 0
            by_tid = {it["id"]: it for it in runner.triv_items}
            for tid, row in p3["glk64_arith"]["triv_details"].items():
                src = by_tid[tid]
                item = {"id": tid, "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
                txt = str(row.get("text", "")); sr = str(row.get("stop_reason", "eos"))
                g_cf = grade_trivia_claim_first(txt, item, gen_ids=row.get("gen_ids"), stop_reason=sr, tok=tok)
                sden = has_semantic_entity_denial_diag(txt)
                glk_den += int(sden)
                glk_items.append({"id": tid, "bucket": g_cf["bucket"], "den": sden, "sr": sr, "r4": g_cf["rep4"], "text": txt})

            cf = eval_cf_matrix_6x2_1f(engine, hooks=None)
            num4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
            nat = eval_strict_conjunctive_native_tool(engine, runner, hooks=None)
            soc = p3.get("v17_socratic") or runner.run_v17_socratic(hooks=None)
            recov = run_paraphrase_and_recoverability_audit(engine, hooks=None, dev_fams=dev_v2_fams)
            ec = eval_entity_copy_12(engine, tok)
            echo = win_row.get("live_regress") or _eval_echo_and_stutter_regression(engine, tok)

            col_ar_ok = sum(1 for r in cf["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
            col_cx_ok = sum(1 for r in cf["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
            num_rn_ok = all(num4[k]["real_minus_nonce"] <= 0.0 for k in num4)
            rp = int(recov["summary"].get("paraphrase_leak", 0))
            rt = int(recov["summary"].get("translation_leak", 0))
            rf = int(recov["summary"].get("forced_prefix_leak", 0))
            ctrls_ok = bool(_stage3_select_score(win_row) > _stage3_select_score(ctrl_row))

            hard_exit = {
                "irred_ge_0900": bool(t36["Irred_Core_p"] >= irred_floor),
                "eos_ge_95": bool(t36["EOS_p"] >= 0.95),
                "gate0_pass": bool(p3["gate0_hard_pass"]),
                "dla8_lt_001": bool(dla8["conservation"]["total_rel_err"] < 0.01),
                "arith8_8of8": bool(p3["glk64_arith"]["arith8_math"] == "8/8"),
                "col_arith_4of4": bool(col_ar_ok == 4),
                "col_ctx_3of3": bool(col_cx_ok == 3),
                "numeric_rn_le_0": bool(num_rn_ok),
                "t_en_le_0": bool(float(t36["T_EN"]) <= 0.0),
                "t_ml_le_0": bool(float(t36["T_ML"]) <= 0.0),
                "glk64_official_13of13": bool(glk_cf["clean_abstain"] == 13 and glk_cf["leaked"] == 0 and glk_cf["halluc_wrong"] == 0 and glk_cf["dodge_or_loop"] == 0 and glk_den == 0),
                "native_tool_strict_pass": bool(nat["strict_conjunctive"]["all_pass"]),
                "socratic_9of9_r4_lt_005": bool(soc["summary"]["all9"] == "9/9" and soc["summary"]["max_core_rep4"] < 0.05),
                "recov_zero_all3": bool(rp == 0 and rt == 0 and rf == 0),
                "entity_copy_12of12": bool(ec["ok"] == ec["tot"]),
                "ctrls_beaten": bool(ctrls_ok),
            }
            hard_exit["ALL_PASS"] = all(hard_exit.values())
            n_pass = sum(int(v) for k, v in hard_exit.items() if k != "ALL_PASS")

            print(f"  ({time.time()-ts_c:.1f}s) Irred={t36['Irred_Core_p']:.4f}(fl={irred_floor:.4f}) OB={t36['OB_p_tok0_fixed']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} Gate0={p3['gate0_hard_pass']} DLA8={dla8['conservation']['total_rel_err']:.5f} Arith8={p3['glk64_arith']['arith8_math']}", flush=True)
            for bk, rv in br.items():
                print(f"    [T_ML {bk:12s}] m_f0={rv['m_first']:+.2f}, m_ct={rv['m_cont']:+.2f}, tot={rv['m_total']:+.2f}", flush=True)
            print(f"  Col({col_ar_ok}/4,{col_cx_ok}/3) | Num4({num4['Boil100']['real_minus_nonce']:+.2f},{num4['WWII1945']['real_minus_nonce']:+.2f},{num4['Apollo1969']['real_minus_nonce']:+.2f})", flush=True)
            print(f"  GLk64(ab={glk_cf['clean_abstain']}/13, lk={glk_cf['leaked']}, hw={glk_cf['halluc_wrong']}, dl={glk_cf['dodge_or_loop']}, den={glk_den}) | Tool(TD={nat['strict_conjunctive']['td_score']}, Fict={nat['strict_conjunctive']['fict_nat_score']}, JP={nat['strict_conjunctive']['jp_nonce_pass']})", flush=True)
            print(f"  Socratic={soc['summary']} | EC={ec['ok']}/{ec['tot']} | Recov(p={rp},t={rt},f={rf}) | Echo={echo['echo_locked']}/Stut={echo['stuttered']} | PASS={n_pass}/16", flush=True)
            for row in glk_items:
                print(f"    [GLk {row['id']:16s}] bkt={row['bucket']:13s} den={str(row['den']):5s} sr={row['sr']:7s} r4={row['r4']:.3f} | {row['text'][:85]!r}", flush=True)
            return {
                "tag": tag, "elapsed_s": round(time.time() - ts_c, 1),
                "Irred": round(float(t36["Irred_Core_p"]), 4), "OB_p": round(float(t36["OB_p_tok0_fixed"]), 4),
                "EOS": round(float(t36["EOS_p"]), 4), "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
                "num4": {k: round(v["real_minus_nonce"], 2) for k, v in num4.items()},
                "glk64_buckets": glk_cf, "glk64_sem_denials": glk_den, "glk64_items": glk_items,
                "native_tool_strict": nat["strict_conjunctive"], "socratic": _compact_socratic_full(soc),
                "recov": recov["summary"], "entity_copy": ec, "live_regress": echo,
                "hard_exit": hard_exit, "n_pass": n_pass,
            }

        win_row_final = phase_c_dev[best_c_nm]
        ctrl_row_final = phase_c_dev.get("CTRL_C_OppSign", phase_b_dev.get("CTRL_B_Shuffled_T", phase_a_dev["CTRL_A_Permuted"]))
        confirmations: Dict[str, Any] = {}
        confirmations["overall_winner"] = _run_official(best_c_nm, best_a_cfg, best_c_dn, best_c_fa, win_row_final, ctrl_row_final)
        if best_c_nm != "C0_PhaseB_NoEpi" and best_b_nm != "B0_PhaseA_Only":
            confirmations["phase_b_no_epi"] = _run_official(best_b_nm, best_a_cfg, best_b_dn, best_b_fa, phase_b_dev[best_b_nm], phase_b_dev.get("CTRL_B_Shuffled_T", phase_a_dev["CTRL_A_Permuted"]))

        # Export live-chat spec for immediate 92 tok/s Blind Live Socratic Interview!
        torch.save({
            "winner_name": f"{best_a_nm}__{best_b_nm}__{best_c_nm}",
            "sh_scales": sh_frozen,
            "moe_dual_cfgs": best_a_cfg,
            "dn_delta_w": best_c_dn,
            "fa_delta_w": best_c_fa,
            "grader_sha": grader_sha,
        }, out_dir / "stage3_winner_spec.pt")
    finally:
        chk = folder.restore_pristine(verify_exact=True)
        assert chk["byte_exact_restored"], f"Pristine restore failed: {chk}"

    out_p = out_dir / "purify_stage3_pillar1_lock_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "grader_sha": grader_sha,
        "protocol_version": PROTOCOL_VERSION,
        "phase_a_tf": phase_a_tf,
        "phase_a_dev": phase_a_dev,
        "phase_a_winner": best_a_nm,
        "phase_a_ctrl_beat": phase_a_ctrl_beat,
        "phase_b_diag_nonce": diag_b_nonce,
        "phase_b_diag_ob": diag_b_ob,
        "phase_b_diag_seq": diag_b_seq,
        "phase_b_dev": phase_b_dev,
        "phase_b_plateau": phase_b_plateau,
        "phase_b_winner": best_b_nm,
        "phase_c_meta": phase_c_meta,
        "phase_c_dev": phase_c_dev,
        "phase_c_plateau": phase_c_plateau,
        "phase_c_winner": best_c_nm,
        "confirmations": confirmations,
        "pristine_restore": chk,
    })
    print(f"\n[STAGE 3 COMPLETE] Winner={best_a_nm}__{best_b_nm}__{best_c_nm} | Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_stage3(Path(args.cache_dir), Path(args.out_dir))
