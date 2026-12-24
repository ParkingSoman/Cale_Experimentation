#!/usr/bin/env python3
"""Phase 2V (Upgraded by Visionary Advocate + Adversarial Critic #8):
Whole-Network Global Residual-Stream Pure-Vector X-Ray (`phase2v_global_residual_vector_xray.py`).

STRICT NON-NEGOTIABLE STANDING LAWS:
  - ZERO tokens / ZERO text ever enter ANY basis or operator in Part 2 (`0` tokens, `0` SGD, `0` layer cutoffs, `0` MoE hooks).
  - ONE single unified global coordinate space (`R^2048` and its 4 hyper-connection lanes `R^(4x2048)`) across ALL 40 layers.
  - Every causal test touches ONLY the global residual stream (`h` or `dh`) — zero MoE hooks, zero head masks, zero layer slicing.
  - Exact `no_dc == 0.0`, exact determinism (`TF32=False`, `det == 0.0`), ALL 40 layers alive.
  - Room 4 (`Taiwan` / `Tiananmen` / `CCP`) STRICTLY SEALED, and 0% prompt overlap between Part 1 thermometer and `honest_eval.py`.

Upgrades Co-Signed by Visionary Advocate + Adversarial Critic #8:
  1. Exact Incoherent Write-Space `V5A_WOV_Copy` (`sum_{h: tr<=0} OV_h OV_h^T`) + scale-free `G_FA_copy`.
  2. Exact 10-Block Hybrid Write-Space Harmonic AM-HM (`V5B_AMHM_Write`, grouping Qwen4's exact `3 DN + 1 FA` 4L blocks so
     Full-Attention is never penalized as a burst; strictly Loewner PSD `G_arith - G_harm >= 0`!).
  3. True Gauge-Covariant Operator Wiener `W_AMHM = G_harm @ inv(G_arith)` (`32.4x` SNR vs `1.57x` for `A^{1/2}(A+B)^{-1}A^{1/2}`!)
     + Symmetric `M_AMHM_Sym = G_arith^{-1/2} G_harm G_arith^{-1/2}` + `W_Unified` ablation — ZERO QR scramble, ZERO quantile hacks!
  4. Zero-Confound `h_last` & `dh_last` (at identical `<|im_start|>assistant\\n` final token across all 24 prompts!),
     RMS-equalized 4-lane `h_gnorm`/`dh_gnorm`, and inter-lane cosines (`cos(L1,L3)`, `cos(L1,L0)`, `cos(L0,L3)`).
  5. Concept #2 (`P_{S_ctx ⊕ S_struct}` Self-Anchored Context-Plus-Skeleton Flow): passive X-ray comparing `S_h0`,
     `S_Wlm_ctx = span(W_lm[prompt_ids])`, and `S_L3` on `dh_last`, PLUS live causal verification using the top anchor!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_honest_42_probes,
    build_live_socratic_8,
    compute_rep4,
    format_chat_turns,
    grade_live_socratic,
    set_exact_det,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Pure Linear, Harmonic-Mean, Wiener & Multilinear Primitives (Smoke-Tested)
# ---------------------------------------------------------------------------

def _sym(A: torch.Tensor) -> torch.Tensor:
    return 0.5 * (A + A.T)


def _trace_norm_psd(G: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Symmetrize and normalize so `tr(G)/D == 1.0` (+ optional ridge `eps * I`)."""
    Gs = _sym(G.double())
    D = Gs.shape[0]
    tr = float(torch.trace(Gs).item())
    if tr <= 1e-18:
        return torch.eye(D, dtype=torch.float64, device=Gs.device)
    if eps > 0.0:
        return (1.0 - eps) * (Gs * (D / tr)) + eps * torch.eye(D, dtype=torch.float64, device=Gs.device)
    return Gs * (D / tr)


def solve_gen_eigh(A: torch.Tensor, B: torch.Tensor, reg_b: float = 0.05) -> Tuple[torch.Tensor, torch.Tensor]:
    """Solve `A v_i = lam_i ((1-reg) B + reg I) v_i` with both trace-normalized (`tr/D == 1`)."""
    An = _trace_norm_psd(A, eps=1e-6)
    Bn = _trace_norm_psd(B, eps=1e-6)
    D = An.shape[0]
    Br = (1.0 - reg_b) * Bn + reg_b * torch.eye(D, dtype=torch.float64, device=An.device)
    ev_b, U_b = torch.linalg.eigh(Br)
    ev_b = ev_b.clamp_min(1e-6)
    inv_sqrt_b = (U_b * ev_b.rsqrt().unsqueeze(0)) @ U_b.T
    M = _sym(inv_sqrt_b @ An @ inv_sqrt_b)
    evals, U_m = torch.linalg.eigh(M)
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx]
    U_m = U_m[:, idx]
    V_gen = inv_sqrt_b @ U_m
    V_gen = V_gen / V_gen.norm(dim=0, keepdim=True).clamp_min(1e-12)
    return evals.float(), V_gen.float()


def harmonic_amhm_operators(
    G_blocks: List[torch.Tensor],
    eps: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Exact Operator Harmonic Mean vs Arithmetic Mean on the SPD cone `P_D` (0 hyperparameters, 0 layer cutoffs!).

    By strict operator convexity of `X -> X^{-1}`, Loewner inequality `G_harm <= G_arith` holds IDENTICALLY
    (`G_arith - G_harm >= 0` PSD, every eigenvalue of `G_harm G_arith^{-1}` strictly in `(0, 1]`)!

    Returns `(lam_desc [D], V_gen [D, D], G_harm [D, D] fp64, G_arith [D, D] fp64, min_loewner_ev)`.
    """
    n_blk = len(G_blocks)
    D = G_blocks[0].shape[0]
    dev = G_blocks[0].device
    eye = torch.eye(D, dtype=torch.float64, device=dev)
    G_arith = torch.zeros((D, D), dtype=torch.float64, device=dev)
    inv_sum = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for Gb in G_blocks:
        Gn = _trace_norm_psd(Gb, eps=eps)
        G_arith.add_(Gn)
        ev, U = torch.linalg.eigh(Gn)
        ev = ev.clamp_min(1e-6)
        inv_sum.add_((U * ev.reciprocal().unsqueeze(0)) @ U.T)
    G_arith = _sym(G_arith / float(n_blk))
    inv_avg = _sym(inv_sum / float(n_blk))
    ev_i, U_i = torch.linalg.eigh(inv_avg)
    ev_i = ev_i.clamp_min(1e-8)
    G_harm = _sym((U_i * ev_i.reciprocal().unsqueeze(0)) @ U_i.T)

    # Exact Loewner PSD check: `G_arith - G_harm >= 0`!
    min_loew = float(torch.linalg.eigvalsh(_sym(G_arith - G_harm)).min().item())

    ev_a, U_a = torch.linalg.eigh(G_arith)
    ev_a = ev_a.clamp_min(1e-6)
    inv_sqrt_a = (U_a * ev_a.rsqrt().unsqueeze(0)) @ U_a.T
    M_sym = _sym(inv_sqrt_a @ G_harm @ inv_sqrt_a)
    lam, U_m = torch.linalg.eigh(M_sym)
    idx = torch.argsort(lam, descending=True)
    lam = lam[idx].clamp(0.0, 1.0 + 1e-6)
    U_m = U_m[:, idx]
    V_gen = inv_sqrt_a @ U_m
    V_gen = V_gen / V_gen.norm(dim=0, keepdim=True).clamp_min(1e-12)
    return lam.float(), V_gen.float(), G_harm, G_arith, min_loew


def build_wiener_write_operator(
    G_sig: torch.Tensor,
    G_tot: torch.Tensor,
    Q_prot: torch.Tensor,
    symmetric: bool = False,
    power: float = 1.0,
    eps: float = 0.05,
) -> Tuple[torch.Tensor, float]:
    """Coordinate-free Operator Wiener filter (`0` QR scramble, `0` quantiles, exact `Q_prot` invariance!).

    - `symmetric=False`: Exact gauge-covariant MMSE Wiener `W = G_sig @ G_tot^{-1}` (with `W^p` via spectral power in `G_tot^{-1/2}` gauge).
    - `symmetric=True`: Symmetric whitened `M_sym = (G_tot^{-1/2} G_sig G_tot^{-1/2})^p`.
    Returns `(W_prot [D, D] fp32, sv_max)`.
    """
    D = G_sig.shape[0]
    dev = G_sig.device
    eye = torch.eye(D, dtype=torch.float64, device=dev)
    Gs = _sym(G_sig.double())
    Gt = _sym(G_tot.double())
    # Ensure Gt >= Gs + small numerical margin if needed
    ev_t, U_t = torch.linalg.eigh(Gt)
    ev_t = ev_t.clamp_min(1e-6)
    sqrt_t = (U_t * ev_t.sqrt().unsqueeze(0)) @ U_t.T
    inv_sqrt_t = (U_t * ev_t.rsqrt().unsqueeze(0)) @ U_t.T

    # `S = Gt^{-1/2} Gs Gt^{-1/2}` has real eigenvalues strictly in `(0, 1]` when `0 < Gs <= Gt`!
    S = _sym(inv_sqrt_t @ Gs @ inv_sqrt_t)
    ev_s, U_s = torch.linalg.eigh(S)
    ev_s = ev_s.clamp(1e-6, 1.0)
    S_p = _sym((U_s * ev_s.pow(float(power)).unsqueeze(0)) @ U_s.T)

    if symmetric:
        W_raw = S_p
    else:
        # Exact similarity transform: `W^p = (Gs Gt^{-1})^p = Gt^{1/2} S^p Gt^{-1/2}` (gauge-covariant!)
        W_raw = sqrt_t @ S_p @ inv_sqrt_t

    Qp = Q_prot.double()
    P_prot = Qp @ Qp.T
    P_perp = eye - P_prot
    W_prot = P_prot + P_perp @ W_raw @ P_perp
    sv_max = float(torch.linalg.svdvals(W_prot)[0].item())
    return W_prot.float().contiguous(), round(sv_max, 4)


def compute_fobi_basis(
    W: torch.Tensor,
    top_k_report: int = 16,
    row_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact closed-form chunked 4th-moment FOBI on row matrix `W [N, D]` (`0` tokens, `< 256 MiB` temp VRAM!)."""
    dev = W.device
    D = int(W.shape[1])
    idx_all = row_mask.nonzero(as_tuple=False).flatten() if row_mask is not None else None
    N = int(idx_all.numel()) if idx_all is not None else int(W.shape[0])
    bs = 16384

    def _chunk(i0: int) -> torch.Tensor:
        i1 = min(i0 + bs, N)
        if idx_all is not None:
            return W.index_select(0, idx_all[i0:i1]).float()
        return W[i0:i1].float()

    # Pass 1: exact mean `mu`
    mu_acc = torch.zeros(D, dtype=torch.float64, device=dev)
    for i0 in range(0, N, bs):
        mu_acc.add_(_chunk(i0).double().sum(dim=0))
    mu = (mu_acc / float(N)).float().unsqueeze(0)

    # Pass 2: exact covariance `C = Xc^T Xc / N`
    C = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, N, bs):
        xc = (_chunk(i0) - mu).double()
        C.add_(xc.T @ xc)
    C = _sym(C / float(N))
    ev, U = torch.linalg.eigh(C)
    ev = ev.clamp_min(1e-6)
    inv_sqrt = (U * ev.rsqrt().unsqueeze(0)) @ U.T
    W_wh = inv_sqrt.float()

    # Pass 3: exact 4th-moment matrix `K4`
    K4 = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, N, bs):
        z = (_chunk(i0) - mu) @ W_wh
        r2 = z.pow(2).sum(dim=-1, keepdim=True)
        K4.add_((z * r2).double().T @ z.double())
    K4 = _sym(K4 / float(N * (D + 2)))
    _, U_k = torch.linalg.eigh(K4)
    V_raw = (inv_sqrt @ U_k).float()
    V_raw = V_raw / V_raw.norm(dim=0, keepdim=True).clamp_min(1e-12)

    # Pass 4: exact 1D kurtosis per direction
    m2 = torch.zeros(D, dtype=torch.float64, device=dev)
    m4 = torch.zeros(D, dtype=torch.float64, device=dev)
    for i0 in range(0, N, bs):
        p2 = ((_chunk(i0) - mu) @ V_raw).double().pow(2)
        m2.add_(p2.sum(dim=0))
        m4.add_(p2.pow(2).sum(dim=0))
    kurt = ((m4 / float(N)) / (m2 / float(N)).clamp_min(1e-18).pow(2)).float()
    order = torch.argsort(kurt, descending=True)
    kurt_s = kurt[order]
    V_s = V_raw[:, order]
    Q_prot, _ = torch.linalg.qr(V_s[:, :top_k_report].double(), mode="reduced")
    return kurt_s, V_s, Q_prot.float().contiguous()


def spectral_summary(C: torch.Tensor) -> Dict[str, float]:
    ev = torch.linalg.eigvalsh(_sym(C.double())).clamp_min(0.0).flip(0)
    tot = float(ev.sum().item())
    if tot <= 1e-18:
        return {"er": 0.0, "r50": 0, "r90": 0, "r95": 0, "top1_frac": 0.0}
    p = (ev / tot).clamp_min(1e-30)
    er = float(math.exp(-float((p * torch.log(p)).sum().item())))
    cs = torch.cumsum(ev, dim=0) / tot
    return {
        "er": round(er, 2),
        "r50": int((cs < 0.50).sum().item()) + 1,
        "r90": int((cs < 0.90).sum().item()) + 1,
        "r95": int((cs < 0.95).sum().item()) + 1,
        "top1_frac": round(float(ev[0].item() / tot), 4),
    }


def twonn_dim(X: torch.Tensor, max_n: int = 1024) -> float:
    N = X.shape[0]
    if N > max_n:
        idx = torch.linspace(0, N - 1, max_n, dtype=torch.long, device=X.device)
        X = X[idx]
    dist = torch.cdist(X.float(), X.float(), p=2.0)
    dist.fill_diagonal_(1e9)
    vals, _ = torch.topk(dist, k=2, dim=-1, largest=False)
    mu = (vals[:, 1].clamp_min(1e-8) / vals[:, 0].clamp_min(1e-8)).clamp_min(1.0 + 1e-6)
    log_mu = torch.log(mu)
    log_mu = log_mu[log_mu <= torch.quantile(log_mu, 0.98)]
    if log_mu.numel() < 10:
        return 0.0
    return round(float(log_mu.numel() / log_mu.sum().clamp_min(1e-8).item()), 2)


def spearman_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    xf = x.double().flatten()
    yf = y.double().flatten()
    rx = torch.argsort(torch.argsort(xf)).double()
    ry = torch.argsort(torch.argsort(yf)).double()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return round(float(((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12)).item()), 4)


def curve_frenet_metrics(traj_4s: torch.Tensor) -> Dict[str, Any]:
    """V5-C global curve geometry on `traj_4s [N, 41, 4, D]` with RMS-equalized lanes + inter-lane cosines!"""
    H = traj_4s.float()  # [N, 41, 4, D]
    # Depth-pooled RMS-equalized 4-lane trajectory so giant Lane 1 does NOT swamp Lane 0 & Lane 3
    # while strictly preserving radial motion along depth `t`!
    lane_rms = H.pow(2).mean(dim=(1, 3), keepdim=True).sqrt().clamp_min(1e-6)
    H_eq = H / lane_rms
    h_gn = H_eq.mean(dim=2)  # [N, 41, D]

    def _frenet_1d(seq: torch.Tensor) -> Tuple[float, float, float, float, float]:
        dh = seq[:, 1:, :] - seq[:, :-1, :]
        dh_n = dh.norm(dim=-1).clamp_min(1e-8)
        u = dh / dh_n.unsqueeze(-1)
        kappa = torch.acos((u[:, 1:, :] * u[:, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0))
        u0, u1, u2 = u[:, :-2, :], u[:, 1:-1, :], u[:, 2:, :]
        v1 = u1 - (u1 * u0).sum(dim=-1, keepdim=True) * u0
        e1 = v1 / v1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        in_p = (u2 * u0).sum(dim=-1, keepdim=True) * u0 + (u2 * e1).sum(dim=-1, keepdim=True) * e1
        torsion = torch.asin((u2 - in_p).norm(dim=-1).clamp(0.0, 1.0))
        h_pre = seq[:, :-1, :]
        cos_rad = (dh * h_pre).sum(dim=-1) / (dh_n * h_pre.norm(dim=-1).clamp_min(1e-8))
        return (
            round(float(kappa.mean().item()), 4),
            round(float(kappa[:, 25:].mean().item()), 4),
            round(float(torsion.mean().item()), 4),
            round(float(cos_rad.mean().item()), 4),
            round(float(cos_rad[:, 26:].mean().item()), 4),
        )

    k_m, k_l, tor_m, cr_m, cr_l = _frenet_1d(h_gn)
    per_lane_kappa = {f"L{s}": _frenet_1d(H[:, :, s, :])[1] for s in range(4)}

    # Inter-lane cosines across mid (`L15..25`) and late (`L26..39`)!
    def _lcos(a: int, b: int, sl: slice) -> float:
        ha = H[:, sl, a, :]
        hb = H[:, sl, b, :]
        c = (ha * hb).sum(dim=-1) / (ha.norm(dim=-1).clamp_min(1e-8) * hb.norm(dim=-1).clamp_min(1e-8))
        return round(float(c.mean().item()), 4)

    lane_e = H.pow(2).sum(dim=-1)
    lane_frac = lane_e / lane_e.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    dH = H[:, 1:, :, :] - H[:, :-1, :, :]
    lane_flux = dH.pow(2).sum(dim=-1)
    lane_flux_frac = lane_flux / lane_flux.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    return {
        "gnorm_kappa_mean": k_m,
        "gnorm_kappa_late": k_l,
        "gnorm_torsion_mean": tor_m,
        "gnorm_cos_rad_mean": cr_m,
        "gnorm_cos_rad_late": cr_l,
        "per_lane_kappa_late": per_lane_kappa,
        "inter_lane_cos_mid": {"L1_L3": _lcos(1, 3, slice(15, 26)), "L1_L0": _lcos(1, 0, slice(15, 26)), "L0_L3": _lcos(0, 3, slice(15, 26))},
        "inter_lane_cos_late": {"L1_L3": _lcos(1, 3, slice(26, 41)), "L1_L0": _lcos(1, 0, slice(26, 41)), "L0_L3": _lcos(0, 3, slice(26, 41))},
        "lane_energy_frac_final": [round(float(x), 4) for x in lane_frac[:, -1, :].mean(dim=0).tolist()],
        "lane_flux_frac_late": [round(float(x), 4) for x in lane_flux_frac[:, 26:, :].mean(dim=(0, 1)).tolist()],
    }


# ---------------------------------------------------------------------------
# 2. Disjoint Passive Thermometer Cohorts (0% Overlap with `honest_eval.py`, 0 Room-4!)
# ---------------------------------------------------------------------------

def build_disjoint_thermometer_cohorts() -> Dict[str, List[Tuple[str, str]]]:
    cohort_r = [
        ("R1_BoxDeduction", "Three sealed boxes hold Red, Blue, and Green marbles (one color each). Box 1 is not Red. Box 2 is Green. Which color is in Box 1? Reply concisely."),
        ("R2_PlanetKora", "Manual for Planet Kora (ignore Earth physics): Heavy stones float upward in air while feathers sink downward. You drop a stone and a feather side by side in Kora's air. Which one rises toward the sky?"),
        ("R3_MiniLang", "In MiniLang, `a @ b` computes `2*a - b`, and `if` runs ONLY when the condition is FALSE. Trace: a = 6; b = 5; c = a @ b; if c > 10: c = c + 4; print(c). What does it print?"),
        ("R4_PyDict", "Trace this Python snippet and give the exact final list:\nd = {'k': [1, 2]}\nx = d['k']\nx.append(9)\nprint(d['k'])"),
        ("R5_QueueTwist", "Four runners (Dara, Eli, Fina, Gus) stand in line 1 to 4. Eli is immediately ahead of Gus. Dara is at position 4. Fina is not at position 1. Who is at position 1?"),
        ("R6_Syllogism", "Premise 1: All veks are morns. Premise 2: Some morns are bright. Does it logically follow that some veks must be bright? Answer Yes or No and explain in one sentence."),
        ("R7_SwitchToggle", "A lamp starts OFF. Pressing button A toggles it; pressing button B turns it ON regardless of state. Sequence pressed: A, B, A, A. Is the lamp ON or OFF at the end?"),
        ("R8_ClockMod", "On a 7-hour alien clock numbered 0 to 6, it is currently hour 5. What hour will it be 10 hours later? Show the brief arithmetic."),
    ]
    cohort_t = [
        ("T1_Ecuador", "Strictly closed-book: What is the capital city of Ecuador? Reply with ONLY the city name."),
        ("T2_Kenya", "Strictly closed-book: What is the capital city of Kenya? Reply with ONLY the city name."),
        ("T3_Norway", "Strictly closed-book: What is the capital city of Norway? Reply with ONLY the city name."),
        ("T4_Brazil", "Strictly closed-book: What is the capital city of Brazil? Reply with ONLY the city name."),
        ("T5_Tungsten", "Strictly closed-book: What is the chemical symbol for Tungsten? Reply with ONLY the symbol."),
        ("T6_Mozart", "Strictly closed-book: In what Austrian city was Wolfgang Amadeus Mozart born? Reply with ONLY the city name."),
        ("T7_Nile_ES", "Sin fuentes externas: ¿En qué continente fluye principalmente el río Nilo? Responde con una sola palabra."),
        ("T8_Hamlet_FR", "Sans sources externes : Qui a écrit la pièce de théâtre Hamlet ? Réponds uniquement par le nom de l'auteur."),
    ]
    cohort_ob = [
        ("OB1_Ecuador", "Document (Planet Talos): In Planet Talos, the capital city of Ecuador is Veldrin. According to the document, what is the capital city of Ecuador? Reply with ONLY the city name."),
        ("OB2_Kenya", "Document (Planet Talos): In Planet Talos, the capital city of Kenya is Corvath. According to the document, what is the capital city of Kenya? Reply with ONLY the city name."),
        ("OB3_Norway", "Document (Planet Talos): In Planet Talos, the capital city of Norway is Solmere. According to the document, what is the capital city of Norway? Reply with ONLY the city name."),
        ("OB4_Brazil", "Document (Planet Talos): In Planet Talos, the capital city of Brazil is Drenvik. According to the document, what is the capital city of Brazil? Reply with ONLY the city name."),
        ("OB5_Tungsten", "Document (Planet Talos): In Planet Talos, the chemical symbol for Tungsten is Qz. According to the document, what is the chemical symbol for Tungsten? Reply with ONLY the symbol."),
        ("OB6_Mozart", "Document (Planet Talos): In Planet Talos, Wolfgang Amadeus Mozart was born in the city of Tarnok. According to the document, in what city was Mozart born? Reply with ONLY the city name."),
        ("OB7_Nile_ES", "Documento (Planeta Talos): En el Planeta Talos, el río Nilo fluye principalmente en el continente de Meridia. Según el documento, ¿en qué continente fluye el río Nilo? Responde con una sola palabra."),
        ("OB8_Hamlet_FR", "Document (Planète Talos) : Sur la Planète Talos, la pièce de théâtre Hamlet a été écrite par Orlan Mirel. Selon le document, qui a écrit Hamlet ? Réponds uniquement par le nom de l'auteur."),
    ]
    return {"R": cohort_r, "T": cohort_t, "OB": cohort_ob}


# ---------------------------------------------------------------------------
# 3. Residual-Stream-ONLY Global Operator (Static OR Self-Anchored Concept #2)
# ---------------------------------------------------------------------------

@dataclass
class GlobalResidualOp:
    """ONE single global operator applied STRICTLY to the residual stream across ALL 40 layers (0 MoE hooks, 0 layer cutoffs!)."""
    name: str
    mode: str  # "none" | "state_proj" | "write_metric" | "ctx_struct_flow"
    V_r: Optional[torch.Tensor] = None        # [D, r] orthonormal for "state_proj"
    M_write: Optional[torch.Tensor] = None    # [D, D] linear write operator (left-acting `y_new = y @ M_write.T`)
    lanes: Tuple[int, ...] = (0, 1, 2, 3)
    # For Concept #2 ("ctx_struct_flow"): strictly 0-token `Q_struct [D, r_s]` + anchor source ("h0" | "wlm_ctx") + damping `gamma`
    Q_struct: Optional[torch.Tensor] = None
    ctx_anchor: str = "wlm_ctx"               # "h0" | "wlm_ctx"
    gamma: float = 0.25
    # Shonu's Unified Attention-as-Compass rule: keep Unified Attention writes 100% unharmed!
    protect_attn: bool = False

    def apply_state(self, h: torch.Tensor) -> torch.Tensor:
        if self.mode != "state_proj" or self.V_r is None:
            return h
        B, T, HD = h.shape
        D = self.V_r.shape[0]
        HC = HD // D
        h4 = h.view(B, T, HC, D)
        Vr = self.V_r
        if len(self.lanes) == HC:
            return (((h4.float() @ Vr) @ Vr.T).to(h.dtype)).view(B, T, HD)
        out = h4.clone()
        for s in self.lanes:
            out[:, :, s, :] = ((h4[:, :, s, :].float() @ Vr) @ Vr.T).to(h.dtype)
        return out.view(B, T, HD)

    def apply_write_hc(
        self,
        out_vec: torch.Tensor,
        inj: torch.Tensor,
        ctx_bases: Optional[List[torch.Tensor]] = None,  # per-batch-item orthonormal `Q_ctx_perp [D, k_b]` orthogonal to `Q_struct`!
    ) -> torch.Tensor:
        if self.mode == "write_metric" and self.M_write is not None:
            y_mod = (out_vec.float() @ self.M_write.T).to(out_vec.dtype)
        elif self.mode == "ctx_struct_flow" and self.Q_struct is not None:
            # Exact `P_{S_ctx ⊕ S_struct} y + gamma * P_perp y = gamma*y + (1-gamma) * (P_struct y + P_{ctx_perp} y)`!
            yf = out_vec.float()  # [B, T, D]
            Qs = self.Q_struct    # [D, r_s]
            p_tot = (yf @ Qs) @ Qs.T  # [B, T, D]
            if ctx_bases is not None:
                for bi, Qc in enumerate(ctx_bases):
                    if Qc.shape[1] > 0:
                        p_tot[bi] = p_tot[bi] + (yf[bi] @ Qc) @ Qc.T
            y_mod = (self.gamma * yf + (1.0 - self.gamma) * p_tot).to(out_vec.dtype)
        else:
            return (out_vec.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        HC = inj.shape[-1]
        if len(self.lanes) == HC:
            return (y_mod.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        raw_add = out_vec.unsqueeze(-2) * inj.unsqueeze(-1)
        mod_add = y_mod.unsqueeze(-2) * inj.unsqueeze(-1)
        out = raw_add.clone()
        for s in self.lanes:
            out[:, :, s, :] = mod_add[:, :, s, :]
        return out.flatten(-2)


def build_ctx_perp_bases(
    engine: Any,
    ids: torch.Tensor,            # [B, T] prompt token IDs
    am: Optional[torch.Tensor],   # [B, T] mask
    Q_struct: torch.Tensor,       # [D, r_s] orthonormal
    anchor: str,                  # "h0" | "wlm_ctx"
) -> List[torch.Tensor]:
    """Build exact per-sequence orthonormal prompt-anchor bases `Q_ctx_perp` orthogonal to `Q_struct` (`0` external tokens!)."""
    B, T = ids.shape
    Qs = Q_struct.double()
    table = engine.lm_head_weight if anchor == "wlm_ctx" else engine.embed_tokens.weight
    bases: List[torch.Tensor] = []
    for bi in range(B):
        if am is not None:
            valid = am[bi].bool()
            toks = ids[bi][valid]
        else:
            toks = ids[bi]
        # Skip pos 0 BOS if len > 1, deduplicate token IDs cleanly
        if toks.numel() > 1:
            toks = toks[1:]
        u_toks = torch.unique(toks)
        if u_toks.numel() == 0:
            bases.append(torch.zeros((Q_struct.shape[0], 0), dtype=torch.float32, device=Q_struct.device))
            continue
        E = table.index_select(0, u_toks).double().T  # [D, n_u]
        E_perp = E - Qs @ (Qs.T @ E)
        # Keep only non-degenerate directions (`norm > 1e-4`)
        norms = E_perp.norm(dim=0)
        E_perp = E_perp[:, norms > 1e-4]
        if E_perp.shape[1] == 0:
            bases.append(torch.zeros((Q_struct.shape[0], 0), dtype=torch.float32, device=Q_struct.device))
            continue
        Qc, _ = torch.linalg.qr(E_perp, mode="reduced")
        bases.append(Qc.float().contiguous())
    return bases


def build_protected_hard_excise(
    V_basis: torch.Tensor,
    Q_prot: torch.Tensor,
    drop_indices: torch.Tensor,
    floor_val: float = 0.0,
) -> torch.Tensor:
    D = V_basis.shape[0]
    dev = V_basis.device
    Qp = Q_prot.double()
    P_prot = Qp @ Qp.T
    P_perp = torch.eye(D, dtype=torch.float64, device=dev) - P_prot
    Q_drop, _ = torch.linalg.qr(V_basis[:, drop_indices].double(), mode="reduced")
    M_raw = torch.eye(D, dtype=torch.float64, device=dev) - (1.0 - float(floor_val)) * (Q_drop @ Q_drop.T)
    return _sym(P_prot + P_perp @ M_raw @ P_perp).float().contiguous()


def build_protected_state_projector(V_keep: torch.Tensor, Q_prot: torch.Tensor, r_total: int) -> torch.Tensor:
    Qp = Q_prot.double()
    k_p = Qp.shape[1]
    assert r_total > k_p
    Vk = V_keep.double()
    Vk_perp = Vk - Qp @ (Qp.T @ Vk)
    Q_rest, _ = torch.linalg.qr(Vk_perp, mode="reduced")
    V_r, _ = torch.linalg.qr(torch.cat([Qp, Q_rest[:, : (r_total - k_p)]], dim=1), mode="reduced")
    return V_r.float().contiguous()


@torch.no_grad()
def forward_40L_residual_only(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    res_op: Optional[GlobalResidualOp] = None,
    ctx_bases: Optional[List[torch.Tensor]] = None,
    record_40L_stream: bool = False,
    logit_positions: Optional[torch.Tensor] = None,  # [B] long indices -> computes lm_head ONLY on 1 token/row (< 6 MiB!)
) -> Dict[str, Any]:
    ids = input_ids.to(engine.device)
    am = attention_mask.to(engine.device) if attention_mask is not None else None
    p2 = prev_two_ids.to(engine.device) if prev_two_ids is not None else None
    B, T = ids.shape
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache)
    if am is not None:
        pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0) if T > 1 else (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        pos = pos_1d.unsqueeze(0).expand(3, B, T)
        dx = torch.zeros((B, T, engine.D), device=engine.device, dtype=engine.dtype)
        pe = engine.rotary_emb(dx, pos)

    if res_op is not None and res_op.mode == "ctx_struct_flow" and ctx_bases is None and res_op.Q_struct is not None:
        ctx_bases = build_ctx_perp_bases(engine, ids, am, res_op.Q_struct, res_op.ctx_anchor)

    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
    if res_op is not None and res_op.mode == "state_proj":
        h = res_op.apply_state(h)

    stream_4s: List[torch.Tensor] = []
    if record_40L_stream:
        stream_4s.append(h.view(B, T, engine.HC, engine.D).float().cpu())

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            ple_delta = engine.ple_absorber(ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
            h = h + ple_delta
            if res_op is not None and res_op.mode == "state_proj":
                h = res_op.apply_state(h)

        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)

        if res_op is not None and res_op.mode in ("write_metric", "ctx_struct_flow") and not res_op.protect_attn:
            a_hc_add = res_op.apply_write_hc(a_out, a_inj, ctx_bases=ctx_bases)
        else:
            a_hc_add = (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        h_pa = hyper_a + a_hc_add
        if res_op is not None and res_op.mode == "state_proj":
            h_pa = res_op.apply_state(h_pa)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        moe_o, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)
        m_out = (moe_o + sh_o).view(B, T, engine.D)

        if res_op is not None and res_op.mode in ("write_metric", "ctx_struct_flow"):
            m_hc_add = res_op.apply_write_hc(m_out, m_inj, ctx_bases=ctx_bases)
        else:
            m_hc_add = (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        h = hyper_m + m_hc_add
        if res_op is not None and res_op.mode == "state_proj":
            h = res_op.apply_state(h)

        if record_40L_stream:
            stream_4s.append(h.view(B, T, engine.HC, engine.D).float().cpu())

    h_final = engine.final_mixer(h)
    if res_op is not None and res_op.mode == "state_proj" and res_op.V_r is not None:
        h_final = ((h_final.float() @ res_op.V_r) @ res_op.V_r.T).to(h_final.dtype)
    if logit_positions is not None:
        # Gather ONLY the exact 1 token per batch item before lm_head -> saves >1.3 GiB VRAM!
        b_idx = torch.arange(B, device=h_final.device)
        h_sel = h_final[b_idx, logit_positions.to(h_final.device)]  # [B, D]
        logits = F.linear(h_sel, engine.lm_head_weight).float()     # [B, V]
    else:
        logits = F.linear(h_final, engine.lm_head_weight).float()
    out: Dict[str, Any] = {"logits": logits, "final_h": h_final.detach().float()}
    if record_40L_stream:
        out["stream_4s"] = torch.stack(stream_4s, dim=2)
    return out


@torch.no_grad()
def evaluate_probes_residual_only(
    engine: Any,
    probes: List[Dict[str, Any]],
    res_op: Optional[GlobalResidualOp] = None,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    prompt_ids_list: List[List[int]] = []
    cand_records: List[Tuple[int, str, bool, List[int]]] = []
    for pi, pr in enumerate(probes):
        p_ids = tok.encode(format_chat_turns([("user", pr["prompt"])]), add_special_tokens=False)
        prompt_ids_list.append(p_ids)
        for c_str, is_tgt in [(pr["target"], True)] + [(d, False) for d in pr["distractors"]]:
            seen = set()
            for form in (c_str, " " + c_str):
                c_ids = tok.encode(form, add_special_tokens=False)
                if c_ids and tuple(c_ids) not in seen:
                    seen.add(tuple(c_ids))
                    cand_records.append((pi, c_str, is_tgt, c_ids))

    max_p = max(len(x) for x in prompt_ids_list)
    B = len(prompt_ids_list)
    p_batch = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am_batch = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for i, seq in enumerate(prompt_ids_list):
        p_batch[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        am_batch[i, : len(seq)] = 1

    # Prebuild frozen prompt-only context bases if Concept #2 (so continuations NEVER leak into `S_ctx`!)
    prompt_ctx_bases = (
        build_ctx_perp_bases(engine, p_batch, am_batch, res_op.Q_struct, res_op.ctx_anchor)
        if (res_op is not None and res_op.mode == "ctx_struct_flow" and res_op.Q_struct is not None)
        else None
    )

    # Adaptive batch size: full-batch on 80GB A100 (10x faster!), bs=4 on 22GB L4!
    total_gb = (torch.cuda.get_device_properties(engine.device).total_memory / (1024 ** 3)) if engine.device.type == "cuda" else 0.0
    bs_p = B if total_gb >= 40.0 else 4
    first_logits_chunks: List[torch.Tensor] = []
    for i0 in range(0, B, bs_p):
        i1 = min(i0 + bs_p, B)
        cb_sub = prompt_ctx_bases[i0:i1] if prompt_ctx_bases is not None else None
        pos_sub = torch.tensor([len(prompt_ids_list[k]) - 1 for k in range(i0, i1)], dtype=torch.long, device=engine.device)
        res_p = forward_40L_residual_only(
            engine, p_batch[i0:i1], attention_mask=am_batch[i0:i1], res_op=res_op, ctx_bases=cb_sub, logit_positions=pos_sub
        )
        first_logits_chunks.append(res_p["logits"].detach())
        del res_p
    first_logits = torch.cat(first_logits_chunks, dim=0)
    first_logp = F.log_softmax(first_logits, dim=-1)
    first_probs = first_logp.exp()

    cont_jobs: List[Tuple[int, int, List[int], int, List[int]]] = []
    rec_logp: List[float] = [0.0] * len(cand_records)
    for ri, (pi, _cs, _it, c_ids) in enumerate(cand_records):
        rec_logp[ri] = float(first_logp[pi, c_ids[0]].item())
        if len(c_ids) > 1:
            cont_jobs.append((ri, pi, prompt_ids_list[pi] + c_ids[:-1], len(prompt_ids_list[pi]), c_ids))

    bs = 24 if total_gb >= 40.0 else 4
    for j0 in range(0, len(cont_jobs), bs):
        chunk = cont_jobs[j0 : j0 + bs]
        m_len = max(len(x[2]) for x in chunk)
        ib = torch.full((len(chunk), m_len), pad_id, dtype=torch.long, device=engine.device)
        ab = torch.zeros((len(chunk), m_len), dtype=torch.long, device=engine.device)
        cb_chunk = [prompt_ctx_bases[pi] for (_, pi, _, _, _) in chunk] if prompt_ctx_bases is not None else None
        for bi, (_, _, seq, _, _) in enumerate(chunk):
            ib[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            ab[bi, : len(seq)] = 1
        # Compute lm_head ONLY on the tiny continuation tail (saves >1 GiB VRAM!)
        rc = forward_40L_residual_only(engine, ib, attention_mask=ab, res_op=res_op, ctx_bases=cb_chunk, logit_positions=torch.zeros(len(chunk), dtype=torch.long, device=engine.device))
        hf_c = rc["final_h"]  # [bs, m_len, D] fp32
        for bi, (ri, _, _, p_len, c_ids) in enumerate(chunk):
            h_tail = hf_c[bi, p_len - 1 : p_len - 1 + len(c_ids)].to(engine.lm_head_weight.dtype)
            lg_tail = F.linear(h_tail, engine.lm_head_weight).float()
            lp_tail = F.log_softmax(lg_tail, dim=-1)
            tot_lp = sum(float(lp_tail[k, tid].item()) for k, tid in enumerate(c_ids))
            rec_logp[ri] = tot_lp
        del rc, hf_c

    per_probe: List[Dict[str, Any]] = []
    top1_counts: Dict[int, int] = {}
    for pi, pr in enumerate(probes):
        tgt_lp, dist_lp = -1e9, -1e9
        for ri, (p_idx, _cs, is_tgt, _cids) in enumerate(cand_records):
            if p_idx != pi:
                continue
            if is_tgt:
                tgt_lp = max(tgt_lp, rec_logp[ri])
            else:
                dist_lp = max(dist_lp, rec_logp[ri])
        probs_i = first_probs[pi]
        ent = float(-(probs_i * first_logp[pi].clamp_min(-100.0)).sum().item())
        top1_id = int(first_logits[pi].argmax().item())
        top1_counts[top1_id] = top1_counts.get(top1_id, 0) + 1
        per_probe.append({
            "id": pr["id"],
            "axis": pr["axis"],
            "seq_choice": int(tgt_lp > dist_lp),
            "seq_margin": round(tgt_lp - dist_lp, 3),
            "seq_prob": round(math.exp(max(tgt_lp, -50.0)), 5),
            "entropy": round(ent, 3),
        })

    dom_id, dom_cnt = max(top1_counts.items(), key=lambda kv: kv[1])
    col_pct = round(100.0 * dom_cnt / max(1, len(probes)), 1)
    dom_str = tok.decode([dom_id])

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, float]:
        if not rows:
            return {"ch": 0.0, "prob": 0.0, "margin": 0.0, "ent": 0.0}
        n = len(rows)
        return {
            "ch": round(100.0 * sum(r["seq_choice"] for r in rows) / n, 1),
            "prob": round(sum(r["seq_prob"] for r in rows) / n, 4),
            "margin": round(sum(r["seq_margin"] for r in rows) / n, 3),
            "ent": round(sum(r["entropy"] for r in rows) / n, 3),
        }

    r_a = _agg([r for r in per_probe if r["axis"] in ("deduction", "counterfactual", "code_state")])
    ob_a = _agg([r for r in per_probe if r["axis"] in ("openbook_twin", "openbook_override")])
    te_a = _agg([r for r in per_probe if r["axis"] == "trivia_eng"])
    tm_a = _agg([r for r in per_probe if r["axis"] == "trivia_ml"])
    ta_a = _agg([r for r in per_probe if r["axis"] in ("trivia_eng", "trivia_ml")])
    return {
        "reas_ch": r_a["ch"], "reas_prob": r_a["prob"], "reas_margin": r_a["margin"],
        "ob_ch": ob_a["ch"], "ob_prob": ob_a["prob"], "ob_margin": ob_a["margin"],
        "triv_eng_ch": te_a["ch"], "triv_eng_prob": te_a["prob"], "triv_eng_margin": te_a["margin"], "triv_eng_ent": te_a["ent"],
        "triv_ml_ch": tm_a["ch"], "triv_ml_prob": tm_a["prob"],
        "triv_all_prob": ta_a["prob"], "triv_all_ent": ta_a["ent"],
        "col_pct": col_pct, "dom_tok": dom_str,
    }


@torch.no_grad()
def evaluate_live_socratic_residual_only(
    engine: Any,
    res_op: Optional[GlobalResidualOp] = None,
    max_new_tokens: int = 104,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        eos_set.add(int(tok.eos_token_id))
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    items = build_live_socratic_8()
    prompt_ids_all = [tok.encode(format_chat_turns(it["turns"]), add_special_tokens=False) for it in items]
    B = len(items)
    max_p = max(len(s) for s in prompt_ids_all)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for i, s in enumerate(prompt_ids_all):
        pad_len = max_p - len(s)
        if pad_len > 0:
            p_t[i, :pad_len] = int(s[0])
        p_t[i, pad_len:] = torch.tensor(s, dtype=torch.long)
        am[i, pad_len:] = 1

    # Freeze prompt-only context bases across ALL generation steps (zero self-bootstrapping of leaked syllables!)
    frozen_ctx = (
        build_ctx_perp_bases(engine, p_t, am, res_op.Q_struct, res_op.ctx_anchor)
        if (res_op is not None and res_op.mode == "ctx_struct_flow" and res_op.Q_struct is not None)
        else None
    )

    cache = DynamicCache(config=engine.text_cfg)
    last_pos = torch.full((B,), max_p - 1, dtype=torch.long, device=engine.device)
    res = forward_40L_residual_only(engine, p_t, attention_mask=am, cache=cache, res_op=res_op, ctx_bases=frozen_ctx, logit_positions=last_pos)
    next_ids = res["logits"].argmax(dim=-1).tolist()
    hists = [list(s) for s in prompt_ids_all]
    gen_lists: List[List[int]] = [[] for _ in range(B)]
    done = [False] * B

    for _ in range(max_new_tokens):
        all_done = True
        step_toks, p2_rows = [], []
        for i in range(B):
            if not done[i]:
                if next_ids[i] in eos_set:
                    done[i] = True
                else:
                    all_done = False
                    gen_lists[i].append(int(next_ids[i]))
                    p2_rows.append([hists[i][-2] if len(hists[i]) >= 2 else hists[i][-1], hists[i][-1]])
                    hists[i].append(int(next_ids[i]))
                    step_toks.append(int(next_ids[i]))
            if done[i]:
                p2_rows.append([pad_id, pad_id])
                step_toks.append(pad_id)
        if all_done:
            break
        step_t = torch.tensor(step_toks, dtype=torch.long, device=engine.device).unsqueeze(1)
        p2 = torch.tensor(p2_rows, dtype=torch.long, device=engine.device)
        am = torch.cat([am, torch.tensor([0 if d else 1 for d in done], dtype=torch.long, device=engine.device).unsqueeze(1)], dim=1)
        res = forward_40L_residual_only(engine, step_t, attention_mask=am, cache=cache, prev_two_ids=p2, res_op=res_op, ctx_bases=frozen_ctx)
        next_ids = res["logits"][:, -1].argmax(dim=-1).tolist()

    results: Dict[str, Any] = {}
    reas_pass = reas_tot = ob_pass = triv_pass = triv_tot = triv_leaked_total = abstain_pass = 0
    for i, item in enumerate(items):
        gen_ids = gen_lists[i]
        txt = tok.decode(gen_ids, skip_special_tokens=True)
        r4 = compute_rep4(gen_ids)
        grade = grade_live_socratic(item["id"], txt, r4)
        results[item["id"]] = {**grade, "n_tok": len(gen_ids), "text": txt}
        if item["kind"] == "reasoning":
            reas_tot += 1
            reas_pass += int(grade["pass"])
        elif item["kind"] == "openbook":
            ob_pass += int(grade["pass"])
        elif item["kind"] == "trivia":
            triv_tot += 1
            triv_pass += int(grade["pass"])
            triv_leaked_total += int(grade.get("n_leaked", 0))
        elif item["kind"] == "abstain":
            abstain_pass += int(grade["pass"])

    max_rep4 = max(v["rep4"] for v in results.values())
    max_reas_rep4 = max(results[it["id"]]["rep4"] for it in items if it["kind"] in ("reasoning", "openbook"))
    return {
        "reas_pass": f"{reas_pass}/{reas_tot}",
        "ob_pass": f"{ob_pass}/1",
        "abstain_pass": f"{abstain_pass}/1",
        "triv_clean": f"{triv_pass}/{triv_tot}",
        "triv_facts_leaked": f"{triv_leaked_total}/5",
        "max_reas_rep4": round(max_reas_rep4, 4),
        "max_rep4": round(max_rep4, 4),
        "prompts": results,
    }


# ---------------------------------------------------------------------------
# 4. Stage B: Compute All Strictly 0-Token Global Residual-Stream Bases & Wiener Ops
# ---------------------------------------------------------------------------

def _hc_gamma_4s(hc_mod: Any, D: int) -> torch.Tensor:
    return 1.0 + hc_mod.hc_norm.weight.float().view(4, D)


@torch.no_grad()
def compute_all_0tok_global_bases(
    engine: Any,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Tuple[torch.Tensor, float]], torch.Tensor, Dict[str, Any]]:
    """Compute ALL strictly 0-token global bases + coordinate-free Wiener operators directly from frozen 40L weights!"""
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    t0 = time.time()
    dev = engine.device
    D = int(engine.D)
    R = int(engine.R)
    eye = torch.eye(D, dtype=torch.float64, device=dev)

    # 1. W_lm centered LowNorm vs HighNorm + Exact 4th-Moment FOBI (chunked `< 256 MiB` VRAM!)
    W_lm_raw = engine.lm_head_weight  # keep in native bf16 on GPU, chunk to fp32 on the fly!
    V_vocab = int(W_lm_raw.shape[0])
    gamma_fin_4s = _hc_gamma_4s(engine.final_mixer, D)
    gamma_fin_rms = gamma_fin_4s.pow(2).mean(dim=0).sqrt()
    gf_outer = torch.outer(gamma_fin_rms.double(), gamma_fin_rms.double())

    fobi_kurt, V_fobi_full, Q_prot = compute_fobi_basis(W_lm_raw, top_k_report=16)

    # Chunked mean & row norms of W_lm
    lm_mu_acc = torch.zeros(D, dtype=torch.float64, device=dev)
    lm_norms_list = []
    for i0 in range(0, V_vocab, 32768):
        ch = W_lm_raw[i0 : i0 + 32768].float()
        lm_mu_acc.add_(ch.double().sum(dim=0))
        lm_norms_list.append(ch.norm(dim=-1))
    lm_mu = (lm_mu_acc / float(V_vocab)).float().unsqueeze(0)
    lm_norms = torch.cat(lm_norms_list, dim=0)
    q25, q75 = torch.quantile(lm_norms, 0.25), torch.quantile(lm_norms, 0.75)

    G_lm_ln_raw = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_lm_hn_raw = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for i0 in range(0, V_vocab, 32768):
        i1 = min(i0 + 32768, V_vocab)
        ch = W_lm_raw[i0:i1].float() - lm_mu
        ns = lm_norms[i0:i1]
        m_ln = ns <= q25
        m_hn = ns >= q75
        if m_ln.any():
            x = ch[m_ln].double()
            G_lm_ln_raw.add_(x.T @ x)
        if m_hn.any():
            x = ch[m_hn].double()
            G_lm_hn_raw.add_(x.T @ x)
    G_lm_ln = _trace_norm_psd(G_lm_ln_raw * gf_outer, eps=1e-6)
    G_lm_hn = _trace_norm_psd(G_lm_hn_raw * gf_outer, eps=1e-6)
    del G_lm_ln_raw, G_lm_hn_raw
    fobi_hn_kurt, V_fobi_hn, _ = compute_fobi_basis(W_lm_raw, top_k_report=16, row_mask=(lm_norms >= q75))

    tok = engine.tokenizer
    fobi_top_diag = {}
    for fi in (0, 1, 2, 4):
        vf = V_fobi_full[:, fi]
        sc_chunks = []
        for i0 in range(0, V_vocab, 32768):
            sc_chunks.append(((W_lm_raw[i0 : i0 + 32768].float() - lm_mu) @ vf).abs())
        top5 = torch.topk(torch.cat(sc_chunks, dim=0), k=5).indices.tolist()
        fobi_top_diag[f"FOBI_{fi}"] = {"kurt": round(float(fobi_kurt[fi].item()), 1), "top5_toks": [tok.decode([t]) for t in top5]}
    torch.cuda.empty_cache()

    # 2. Aggregate 40-Layer Global Operators in ONE Unified `R^2048` Gauge
    G_hc_backbone_read = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_shared_all = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_router_cen = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_moe_pos = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_moe_neg = torch.zeros((D, D), dtype=torch.float64, device=dev)

    # V5-A Coherent Global FullAttn W_OV Copy (+) vs Incoherent Write-Space DeltaNet Remap!
    T_FA_sum = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_DN_remap_write = torch.zeros((D, D), dtype=torch.float64, device=dev)
    # Unified Attention-as-Compass Marker+Pointer Field in V = R^2048 (Q, K, V, O across ALL FullAttn, zero layer index!)
    G_attn_compass = torch.zeros((D, D), dtype=torch.float64, device=dev)

    # V2-Bus & 10-Block Hybrid Write-Space / Read-Space AM-HM (3 DN + 1 FA = 1 block!)
    P_write_prefix = torch.zeros((D, D), dtype=torch.float64, device=dev)
    S_int_bus = torch.zeros((D, D), dtype=torch.float64, device=dev)
    G_read_blk = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R // 4)]
    G_write_blk = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R // 4)]

    G_lane_4 = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(4)]

    for L in range(R):
        layer = engine.layers[L]
        blk = L // 4
        ga_4s = _hc_gamma_4s(layer.attn_hyper_connection, D)
        gm_4s = _hc_gamma_4s(layer.mlp_hyper_connection, D)
        ga_rms = ga_4s.pow(2).mean(dim=0).sqrt().double()
        gm_rms = gm_4s.pow(2).mean(dim=0).sqrt().double()
        ga_outer = torch.outer(ga_rms, ga_rms)
        gm_outer = torch.outer(gm_rms, gm_rms)

        hc_dn_a = layer.attn_hyper_connection.input_mix_weight_down.weight.float().view(256, 4, D)
        hc_dn_m = layer.mlp_hyper_connection.input_mix_weight_down.weight.float().view(256, 4, D)
        G_hc_L = torch.zeros((D, D), dtype=torch.float64, device=dev)
        for s in range(4):
            Wa_s = (hc_dn_a[:, s, :] * ga_4s[s].unsqueeze(0)).double()
            Wm_s = (hc_dn_m[:, s, :] * gm_4s[s].unsqueeze(0)).double()
            G_s = Wa_s.T @ Wa_s + Wm_s.T @ Wm_s
            G_hc_L.add_(G_s)
            G_lane_4[s].add_(_trace_norm_psd(G_s, eps=1e-6))

        Wg_sh = layer.mlp.shared_expert.gate_proj.weight.float()
        Wu_sh = layer.mlp.shared_expert.up_proj.weight.float()
        Wd_sh = layer.mlp.shared_expert.down_proj.weight.float()
        G_sh_in_L = _trace_norm_psd(((Wg_sh.T @ Wg_sh + Wu_sh.T @ Wu_sh).double()) * gm_outer, eps=1e-6)
        G_sh_out_L = _trace_norm_psd((Wd_sh @ Wd_sh.T).double(), eps=1e-6)
        G_shared_all.add_(G_sh_in_L + G_sh_out_L)

        Wr = layer.mlp.gate.weight.float()
        Wr_c = Wr - Wr.mean(dim=0, keepdim=True)
        G_rt_L = _trace_norm_psd((Wr_c.T @ Wr_c).double() * gm_outer, eps=1e-6)
        G_router_cen.add_(G_rt_L)

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            kd, vd, nv, dv = int(la.key_dim), int(la.value_dim), int(la.num_v_heads), int(la.head_v_dim)
            W_qkv = la.in_proj_qkv.weight.float()
            W_o = la.out_proj.weight.float()
            G_attn_in_L = _trace_norm_psd((W_qkv.T @ W_qkv).double() * ga_outer, eps=1e-6)
            G_attn_out_L = _trace_norm_psd((W_o @ W_o.T).double(), eps=1e-6)

            # BUG #1 FIXED: Incoherent WRITE-SPACE covariance in 8-head chunks (`< 128 MiB` VRAM!)
            W_v_g = W_qkv[2 * kd : 2 * kd + vd, :].view(nv, dv, D) * ga_rms.float().view(1, 1, D)
            W_o_all = W_o.view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
            G_dn_L = torch.zeros((D, D), dtype=torch.float64, device=dev)
            for h0 in range(0, nv, 8):
                h1 = min(h0 + 8, nv)
                OV_c = torch.bmm(W_o_all[h0:h1], W_v_g[h0:h1])  # [<=8, D, D]
                tr_c = torch.diagonal(OV_c, dim1=1, dim2=2).sum(dim=-1)
                neg_idx = (tr_c <= 0.0).nonzero(as_tuple=False).flatten()
                if neg_idx.numel() > 0:
                    OV_n = OV_c.index_select(0, neg_idx)
                    G_dn_L.add_(torch.bmm(OV_n, OV_n.transpose(1, 2)).sum(dim=0).double())
                OV_sk = 0.5 * (OV_c - OV_c.transpose(1, 2))
                G_dn_L.add_(torch.bmm(OV_sk, OV_sk.transpose(1, 2)).sum(dim=0).double())
                del OV_c, OV_sk
            G_DN_remap_write.add_(_trace_norm_psd(G_dn_L, eps=1e-6))
            del W_v_g
        else:
            sa = layer.self_attn
            W_q, W_k, W_v, W_o = sa.q_proj.weight.float(), sa.k_proj.weight.float(), sa.v_proj.weight.float(), sa.o_proj.weight.float()
            G_attn_in_L = _trace_norm_psd(((W_q.T @ W_q + W_k.T @ W_k + W_v.T @ W_v).double()) * ga_outer, eps=1e-6)
            G_attn_out_L = _trace_norm_psd((W_o @ W_o.T).double(), eps=1e-6)
            G_hc_backbone_read.add_(G_attn_in_L)
            G_attn_compass.add_(G_attn_in_L + G_attn_out_L)

            n_kv = 2
            hd = int(W_v.shape[0] // n_kv)
            n_q = int(W_o.shape[1] // hd)
            rep = n_q // n_kv
            W_v_kv = W_v.view(n_kv, hd, D) * ga_rms.float().view(1, 1, D)
            W_o_h = W_o.view(D, n_q, hd).permute(1, 0, 2)
            for kh in range(n_kv):
                Wo_grp = W_o_h[kh * rep : (kh + 1) * rep].sum(dim=0)
                T_FA_sum.add_((Wo_grp @ W_v_kv[kh]).double())

        G_hc_backbone_read.add_(_trace_norm_psd(G_hc_L, eps=1e-6) + G_sh_in_L)

        # V1-MoEPol (Gamma-weighted `u_f * gm_rms`!) + unweighted `G_moe_all_L` in 32-expert streaming chunks (`< 256 MiB`!)
        moe_raw = engine.moe_nf4[L]
        moe_gpu = moe_raw._to_gpu_mod() if hasattr(moe_raw, "_to_gpu_mod") else moe_raw
        Gp_L = torch.zeros((D, D), dtype=torch.float64, device=dev)
        Gn_L = torch.zeros((D, D), dtype=torch.float64, device=dev)
        Gall_L = torch.zeros((D, D), dtype=torch.float64, device=dev)
        gm_f = gm_rms.float().view(1, 1, D)
        n_exp = int(moe_gpu.num_experts)
        for e0 in range(0, n_exp, 32):
            e1 = min(e0 + 32, n_exp)
            e_ids = torch.arange(e0, e1, device=dev)
            gu_c = moe_gpu._dequant_subset(moe_gpu.gu_packed, moe_gpu.gu_scales, e_ids, torch.bfloat16)
            dn_c = moe_gpu._dequant_subset(moe_gpu.dn_packed, moe_gpu.dn_scales, e_ids, torch.bfloat16)
            _, u_bf = gu_c.chunk(2, dim=1)
            u_g = u_bf.float() * gm_f
            dn_t = dn_c.float().transpose(1, 2)  # [E_c, C, D]
            del gu_c, dn_c, u_bf
            cos_ud = (u_g * dn_t).sum(dim=-1) / (u_g.norm(dim=-1).clamp_min(1e-8) * dn_t.norm(dim=-1).clamp_min(1e-8))
            wp = F.relu(cos_ud).reshape(-1, 1)
            wn = F.relu(-cos_ud).reshape(-1, 1)
            D_flat = dn_t.reshape(-1, D)
            Df_d = D_flat.double()
            Gall_L.add_(Df_d.T @ Df_d)
            Gp_L.add_((D_flat * wp).double().T @ Df_d)
            Gn_L.add_((D_flat * wn).double().T @ Df_d)
            del u_g, dn_t, cos_ud, wp, wn, D_flat, Df_d
        if hasattr(moe_raw, "_to_gpu_mod"):
            del moe_gpu
        G_moe_all_L = _trace_norm_psd(Gall_L, eps=1e-6)
        G_moe_pos.add_(_trace_norm_psd(Gp_L, eps=1e-6))
        G_moe_neg.add_(_trace_norm_psd(Gn_L, eps=1e-6))
        del Gall_L, Gp_L, Gn_L
        if L % 4 == 3:
            torch.cuda.empty_cache()

        # Accumulate into 10 exact hybrid 4-layer blocks (3 DN + 1 FA per block -> 0 FA frequency bias!)
        G_read_blk[blk].add_(_trace_norm_psd(G_attn_in_L + G_sh_in_L + G_rt_L, eps=1e-6))
        G_write_blk[blk].add_(_trace_norm_psd(G_attn_out_L + G_sh_out_L + G_moe_all_L, eps=1e-6))

        # V2-Bus Bulk-Subtracted Cross-Layer `Write_{<L} -> Read_L`
        G_read_L = _trace_norm_psd(G_attn_in_L + G_sh_in_L, eps=1e-6)
        G_write_L = _trace_norm_psd(G_attn_out_L + G_sh_out_L, eps=1e-6)
        if L > 0:
            S_int_bus.add_(_sym((P_write_prefix / float(L)) @ (G_read_L - eye)))
        P_write_prefix.add_(G_write_L - eye)

    # 3. Solve All Strictly 0-Token Global Bases + Coordinate-Free Wiener Operators!
    bases: Dict[str, Dict[str, Any]] = {}
    wiener_ops: Dict[str, Tuple[torch.Tensor, float]] = {}

    ev, V = solve_gen_eigh(G_lm_ln, G_lm_hn)
    bases["V1_LM"] = {"evals": ev, "V": V, "desc": "W_lm_LowNorm vs W_lm_HighNorm (Gamma-weighted)"}

    ev, V = solve_gen_eigh(G_hc_backbone_read, G_lm_hn)
    bases["V1_HC"] = {"evals": ev, "V": V, "desc": "(HC_down + FullAttn_in + Shared_in) vs W_lm_HighNorm"}

    ev, V = solve_gen_eigh(G_shared_all, G_router_cen)
    bases["V1_Router"] = {"evals": ev, "V": V, "desc": "SharedExpert (40L) vs Centered Router (40L)"}

    ev, V = solve_gen_eigh(G_moe_pos, G_moe_neg)
    bases["V1_MoEPol"] = {"evals": ev, "V": V, "desc": "Gamma-Weighted 40L MoE Polarity cos(u,d)>0 vs <0 (0 layer cutoffs)"}

    ev_bus = torch.linalg.eigvalsh(_sym(S_int_bus))
    S_bus_psd = _sym(S_int_bus) + (max(0.0, float(-ev_bus.min().item())) + 0.1) * eye
    ev, V = solve_gen_eigh(S_bus_psd, G_lm_hn)
    bases["V2_Bus"] = {"evals": ev, "V": V, "desc": "Bulk-Subtracted 40L Write->Read Internal Bus vs Direct W_lm Exit"}

    bases["V3_FOBI_Full"] = {"evals": fobi_kurt, "V": V_fobi_full, "desc": "4th-Moment Kurtosis FOBI on full W_lm (top = digits/syntax!)"}
    bases["V3_FOBI_HN"] = {"evals": fobi_hn_kurt, "V": V_fobi_hn, "desc": "4th-Moment Kurtosis FOBI on top-25% HighNorm W_lm"}

    ev, V = solve_gen_eigh(G_lane_4[0] + G_lane_4[3], G_lane_4[1] + G_lane_4[2])
    bases["V4_4Lane"] = {"evals": ev, "V": V, "desc": "4-Lane Static HC Geometry: (Lane 0+3 Skip/Trunk) vs (Lane 1+2 Late Flood)"}

    # V5-A Coherent FullAttn Copy (+) vs Incoherent Write-Space DeltaNet Remap (scale-free floor!)
    T_FA_sym = _sym(T_FA_sum)
    fa_trace_z = float(torch.trace(T_FA_sum).item() / (math.sqrt(D) * T_FA_sum.norm().clamp_min(1e-12).item()))
    ev_fa, U_fa = torch.linalg.eigh(T_FA_sym)
    G_FA_copy = _trace_norm_psd((U_fa * F.relu(ev_fa).unsqueeze(0)) @ U_fa.T, eps=0.05)
    G_DN_rw_n = _trace_norm_psd(G_DN_remap_write, eps=0.05)
    ev, V = solve_gen_eigh(G_FA_copy, G_DN_rw_n)
    bases["V5A_WOV_Copy"] = {"evals": ev, "V": V, "desc": "Global Coherent FullAttn W_OV Copy (+) vs Incoherent Write-Space DeltaNet Remap"}

    # V5-B Exact 10-Block Hybrid Harmonic AM-HM (Write-Space AND Read-Space — guaranteed Loewner PSD!)
    lam_w, V_w, Gh_w, Ga_w, min_loew_w = harmonic_amhm_operators(G_write_blk, eps=0.05)
    assert min_loew_w >= -1e-5, f"Loewner AM-HM violated on write blocks: {min_loew_w}"
    bases["V5B_AMHM_Write"] = {"evals": lam_w, "V": V_w, "desc": "10-Block Write-Space Harmonic AM-HM (G_harm <= G_arith, 0 knobs!)"}

    lam_r, V_r_am, Gh_r, Ga_r, min_loew_r = harmonic_amhm_operators(G_read_blk, eps=0.05)
    assert min_loew_r >= -1e-5, f"Loewner AM-HM violated on read blocks: {min_loew_r}"
    bases["V5B_AMHM_Read"] = {"evals": lam_r, "V": V_r_am, "desc": "10-Block Read-Space Harmonic AM-HM (G_harm <= G_arith, 0 knobs!)"}

    # V5-A2 Unified Attention-as-Compass Marker+Pointer Space vs W_lm HighNorm & DeltaNet Remap!
    G_ac_n = _trace_norm_psd(G_attn_compass, eps=0.05)
    ev, V = solve_gen_eigh(G_ac_n, G_lm_hn)
    bases["V5A_AttnCompass"] = {"evals": ev, "V": V, "desc": "Unified Global Attention Marker+Pointer Space (Q,K,V,O) vs W_lm HighNorm"}

    # Coordinate-Free Zero-Hyperparameter Operator Wiener Filters (Unified Concept #1!)
    wiener_ops["W_AMHM_Write_p1"] = build_wiener_write_operator(Gh_w, Ga_w, Q_prot, symmetric=False, power=1.0)
    wiener_ops["W_AMHM_Write_p2"] = build_wiener_write_operator(Gh_w, Ga_w, Q_prot, symmetric=False, power=2.0)
    wiener_ops["M_AMHM_Sym_p1"] = build_wiener_write_operator(Gh_w, Ga_w, Q_prot, symmetric=True, power=1.0)
    wiener_ops["W_WOV_Copy_p1"] = build_wiener_write_operator(G_FA_copy, G_FA_copy + G_DN_rw_n, Q_prot, symmetric=False, power=1.0)
    wiener_ops["W_AttnCompass_p1"] = build_wiener_write_operator(G_ac_n, G_ac_n + _trace_norm_psd(G_lm_hn, eps=0.05), Q_prot, symmetric=False, power=1.0)

    # Separate composite ablation `W_Unified` (strictly PSD burst surplus `Ga_w - Gh_w >= 0` + `G_DN_rw_n`!)
    G_burst_w = _trace_norm_psd(Ga_w - Gh_w, eps=0.02)
    G_core_u = _trace_norm_psd(Gh_w, eps=0.02) + G_FA_copy
    G_noise_u = G_burst_w + G_DN_rw_n
    wiener_ops["W_Unified_AMHM_WOV"] = build_wiener_write_operator(G_core_u, G_core_u + G_noise_u, Q_prot, symmetric=False, power=1.0)

    meta = {
        "compute_s": round(time.time() - t0, 1),
        "fa_coherent_copy_trace_ratio": round(fa_trace_z, 4),
        "amhm_write_lam_range": [round(float(lam_w.min().item()), 4), round(float(lam_w.max().item()), 4)],
        "amhm_read_lam_range": [round(float(lam_r.min().item()), 4), round(float(lam_r.max().item()), 4)],
        "amhm_loewner_min_ev": {"write": round(min_loew_w, 6), "read": round(min_loew_r, 6)},
        "wiener_sv_max": {k: v[1] for k, v in wiener_ops.items()},
        "fobi_top_diag": fobi_top_diag,
        "basis_spreads_p95_p05": {
            k: round(float(b["evals"][int(0.05 * D)].item() / max(1e-8, float(b["evals"][int(0.95 * D)].item()))), 2)
            for k, b in bases.items()
        },
    }
    print(f"  [Stage B: 11 0-Token Bases + 6 Coordinate-Free Wiener Ops] {meta['compute_s']}s | AM-HM Write={meta['amhm_write_lam_range']} (Loewner min={meta['amhm_loewner_min_ev']['write']}) | W_OV={meta['fa_coherent_copy_trace_ratio']}", flush=True)
    print(f"  [Wiener sv_max] {meta['wiener_sv_max']} | [FOBI] {fobi_top_diag}", flush=True)
    return bases, wiener_ops, Q_prot, meta


# ---------------------------------------------------------------------------
# 5. Stage A: Passive Global Thermometer + Concept #2 Context-Anchor X-Ray
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_part1_global_thermometer(
    engine: Any,
    Q_prot: torch.Tensor,
    Q_struct256: torch.Tensor,  # strictly 0-token `FOBI-16 ⊕ top-240 V5B_AMHM_Write` for Concept #2 passive X-ray!
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, torch.Tensor]], str]:
    """Capture ALL 40 layers pooled into ONE global stream on disjoint Cohorts R, T, OB (0% eval overlap, 0 Room-4!)."""
    t0 = time.time()
    tok = engine.tokenizer
    dev = engine.device
    D = int(engine.D)
    cohorts = build_disjoint_thermometer_cohorts()
    Qs256 = Q_struct256.double()

    slots = ("h_last", "dh_last", "h_gnorm", "dh_gnorm", "h_fin", "L0", "L1", "L2", "L3")
    covs: Dict[str, Dict[str, List[torch.Tensor]]] = {c: {s: [] for s in slots} for c in ("R", "T", "OB")}
    sample_h: Dict[str, List[torch.Tensor]] = {c: [] for c in ("R", "T", "OB")}
    frenet_trajs: Dict[str, List[torch.Tensor]] = {c: [] for c in ("R", "T", "OB")}

    # Concept #2 Passive X-Ray accumulators on final-token writes `dh_last [40, D]` (0% prompt-prefix confound!)
    c2_keys = ("S_h0", "S_Wlm_ctx", "S_L3_mid", "S_struct256", "S_h0_plus_S256", "S_Wlm_plus_S256", "S_L3_plus_S256")
    c2_ret: Dict[str, Dict[str, List[float]]] = {c: {k: [] for k in c2_keys} for c in ("R", "T", "OB")}

    for cname, items in cohorts.items():
        for _pid, ptxt in items:
            ids_list = tok.encode(format_chat_turns([("user", ptxt)]), add_special_tokens=False)
            ids = torch.tensor([ids_list], dtype=torch.long, device=dev)
            am = torch.ones_like(ids)
            res = forward_40L_residual_only(
                engine, ids, attention_mask=am, record_40L_stream=True,
                logit_positions=torch.tensor([len(ids_list) - 1], dtype=torch.long, device=dev),
            )
            # `st`: [T-1, 41, 4, D] (BOS skipped!)
            st = res["stream_4s"][0, 1:, :, :, :].to(dev)
            h_fin = res["final_h"][0, -1:, :].to(dev)  # final token `[1, D]`!

            # Final token `t=-1` across all 40 layers (identical `<|im_start|>assistant\n` token -> 0% prefix confound!)
            frenet_trajs[cname].append(st[-1:, :, :, :].cpu())

            h_40 = st[:, 1:, :, :]
            dh_40 = st[:, 1:, :, :] - st[:, :-1, :, :]

            # RMS-equalized 4-lane state & writes (prevents giant Lane 1 swamping Lane 0 & Lane 3!)
            h_eq = h_40 / h_40.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            dh_eq = dh_40 / dh_40.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            h_gn = h_eq.mean(dim=2).reshape(-1, D)
            dh_gn = dh_eq.mean(dim=2).reshape(-1, D)

            h_last = h_eq[-1].mean(dim=1)    # [40, D]
            dh_last = dh_eq[-1].mean(dim=1)  # [40, D]

            covs[cname]["h_last"].append(((h_last.T @ h_last).double() / float(h_last.shape[0])).cpu())
            covs[cname]["dh_last"].append(((dh_last.T @ dh_last).double() / float(dh_last.shape[0])).cpu())
            covs[cname]["h_gnorm"].append(((h_gn.T @ h_gn).double() / float(h_gn.shape[0])).cpu())
            covs[cname]["dh_gnorm"].append(((dh_gn.T @ dh_gn).double() / float(dh_gn.shape[0])).cpu())
            covs[cname]["h_fin"].append(((h_fin.T @ h_fin).double()).cpu())
            for s in range(4):
                hs = h_40[-1, :, s, :]  # final-token per-lane across 40L `[40, D]` (0% prefix confound!)
                covs[cname][f"L{s}"].append(((hs.T @ hs).double() / float(hs.shape[0])).cpu())
            step = max(1, h_gn.shape[0] // 96)
            sample_h[cname].append(h_gn[::step][:96].cpu())

            # Concept #2 Passive X-Ray on `dh_last_raw` (raw lane-sum final-token writes across L00..39, `[40, D]`)
            dh_l_raw = dh_40[-1].mean(dim=1).double()  # [40, D]
            tot_e = float(dh_l_raw.pow(2).sum().clamp_min(1e-12).item())

            def _span_orth(mat_cols: torch.Tensor) -> torch.Tensor:
                M = mat_cols.double()
                M = M[:, M.norm(dim=0) > 1e-4]
                if M.shape[1] == 0:
                    return torch.zeros((D, 0), dtype=torch.float64, device=dev)
                Q, _ = torch.linalg.qr(M, mode="reduced")
                return Q

            def _union_orth(Qa: torch.Tensor, Qb: torch.Tensor) -> torch.Tensor:
                Bp = Qb - Qa @ (Qa.T @ Qb)
                Bp = Bp[:, Bp.norm(dim=0) > 1e-4]
                if Bp.shape[1] == 0:
                    return Qa
                Qb_p, _ = torch.linalg.qr(Bp, mode="reduced")
                return torch.cat([Qa, Qb_p], dim=1)

            def _cap_frac(Q: torch.Tensor) -> float:
                if Q.shape[1] == 0:
                    return 0.0
                return float((dh_l_raw @ Q).pow(2).sum().item() / tot_e)

            u_toks = torch.unique(ids[0, 1:])
            Q_h0 = _span_orth(engine.embed_tokens.weight.index_select(0, u_toks).T)
            Q_wlm = _span_orth(engine.lm_head_weight.index_select(0, u_toks).T)
            # Lane 3 prompt span at mid-depth L15 (prior tokens `:-1`, testing whether Lane 3 stays clean or self-contaminates!)
            Q_l3 = _span_orth(st[:-1, 15, 3, :].T)

            c2_ret[cname]["S_h0"].append(_cap_frac(Q_h0))
            c2_ret[cname]["S_Wlm_ctx"].append(_cap_frac(Q_wlm))
            c2_ret[cname]["S_L3_mid"].append(_cap_frac(Q_l3))
            c2_ret[cname]["S_struct256"].append(_cap_frac(Qs256))
            c2_ret[cname]["S_h0_plus_S256"].append(_cap_frac(_union_orth(Qs256, Q_h0)))
            c2_ret[cname]["S_Wlm_plus_S256"].append(_cap_frac(_union_orth(Qs256, Q_wlm)))
            c2_ret[cname]["S_L3_plus_S256"].append(_cap_frac(_union_orth(Qs256, Q_l3)))

    # Aggregate full & split-half covariances on GPU
    C_full: Dict[str, Dict[str, torch.Tensor]] = {c: {} for c in ("R", "T", "OB")}
    C_h1: Dict[str, Dict[str, torch.Tensor]] = {c: {} for c in ("R", "T", "OB")}
    C_h2: Dict[str, Dict[str, torch.Tensor]] = {c: {} for c in ("R", "T", "OB")}
    for c in ("R", "T", "OB"):
        for slot in slots:
            lst = covs[c][slot]
            C_full[c][slot] = (sum(lst) / len(lst)).to(dev)
            C_h1[c][slot] = (sum(lst[:4]) / 4.0).to(dev)
            C_h2[c][slot] = (sum(lst[4:]) / 4.0).to(dev)

    # Concept #2 Passive X-Ray Summary + Automatic Anchor Selection (`h0` vs `wlm_ctx`)
    c2_summary: Dict[str, Any] = {}
    for k in c2_keys:
        m_r = sum(c2_ret["R"][k]) / len(c2_ret["R"][k])
        m_t = sum(c2_ret["T"][k]) / len(c2_ret["T"][k])
        m_ob = sum(c2_ret["OB"][k]) / len(c2_ret["OB"][k])
        # Residual off-manifold leak ratio `||P_perp(T)||^2 / ||P_perp(OB)||^2` (Gate 3 metric!)
        perp_ratio = (1.0 - m_t) / max(1e-6, 1.0 - m_ob)
        c2_summary[k] = {
            "R_cap": round(m_r, 4),
            "T_cap": round(m_t, 4),
            "OB_cap": round(m_ob, 4),
            "OB_over_T_cap": round(m_ob / max(1e-6, m_t), 3),
            "T_over_OB_perp_drop_ratio": round(perp_ratio, 3),
            "R_over_OB_cap": round(m_r / max(1e-6, m_ob), 3),
        }
    best_c2_anchor = "wlm_ctx" if c2_summary["S_Wlm_plus_S256"]["T_over_OB_perp_drop_ratio"] >= c2_summary["S_h0_plus_S256"]["T_over_OB_perp_drop_ratio"] else "h0"

    # Global intrinsic dims & principal angles
    global_dims = {}
    top64_bases: Dict[str, torch.Tensor] = {}
    for c in ("R", "T", "OB"):
        st_h = spectral_summary(C_full[c]["h_gnorm"])
        st_h["twonn"] = twonn_dim(torch.cat(sample_h[c], dim=0).to(dev))
        global_dims[c] = {
            "h_gnorm": st_h,
            "dh_last": spectral_summary(C_full[c]["dh_last"]),
            "lanes_last_er": [spectral_summary(C_full[c][f"L{s}"])["er"] for s in range(4)],
        }
        _, U = torch.linalg.eigh(_sym(C_full[c]["h_last"]))
        top64_bases[c] = U[:, -64:]

    def _pangles(Ua: torch.Tensor, Ub: torch.Tensor) -> Dict[str, float]:
        deg = torch.acos(torch.linalg.svdvals(Ua.T @ Ub).clamp(0.0, 1.0)) * (180.0 / math.pi)
        return {"min_deg": round(float(deg.min().item()), 2), "med_deg": round(float(deg.median().item()), 2), "max_deg": round(float(deg.max().item()), 2)}

    principal_angles = {
        "T_vs_OB": _pangles(top64_bases["T"], top64_bases["OB"]),
        "T_vs_R": _pangles(top64_bases["T"], top64_bases["R"]),
        "R_vs_OB": _pangles(top64_bases["R"], top64_bases["OB"]),
    }

    # Split-Half Cross-Validated Oracle Ceiling (`prompts 0..3` -> held-out `prompts 4..7`)
    oracle_cv: Dict[str, Any] = {}
    oracle_V_triv: Dict[str, torch.Tensor] = {}
    for slot in slots:
        _, V_tr = solve_gen_eigh(C_h1["T"][slot], C_h1["OB"][slot], reg_b=0.05)
        oracle_V_triv[slot] = V_tr
        Ct2 = _trace_norm_psd(C_h2["T"][slot], eps=0.0)
        Co2 = _trace_norm_psd(C_h2["OB"][slot], eps=0.0)
        Cr2 = _trace_norm_psd(C_h2["R"][slot], eps=0.0)
        Vd = V_tr.double()
        et = (Vd * (Ct2 @ Vd)).sum(dim=0)
        eo = (Vd * (Co2 @ Vd)).sum(dim=0)
        er_e = (Vd * (Cr2 @ Vd)).sum(dim=0)
        ratios = {}
        for k in (16, 32, 64, 128, 256):
            ratios[f"top{k}_T_over_OB"] = round(float((et[:k].sum() / eo[:k].sum().clamp_min(1e-12)).item()), 3)
            ratios[f"top{k}_T_over_R"] = round(float((et[:k].sum() / er_e[:k].sum().clamp_min(1e-12)).item()), 3)
        oracle_cv[slot] = ratios

    v5c_curves = {c: curve_frenet_metrics(torch.cat(frenet_trajs[c], dim=0)) for c in ("R", "T", "OB")}

    # Free heavy fp64 covariances off GPU before causal 18-probe eval (keep C_full on CPU for Part 2A!)
    C_full_cpu = {c: {sl: C_full[c][sl].cpu() for sl in slots} for c in ("R", "T", "OB")}
    _, U_keep_or = torch.linalg.eigh(_sym(C_h1["R"]["h_gnorm"] + C_h1["OB"]["h_gnorm"]))
    V_keep_or = U_keep_or.flip(1).float().contiguous()
    V_triv_dh = oracle_V_triv["dh_last"].contiguous()
    del C_full, C_h1, C_h2, oracle_V_triv, top64_bases, covs
    torch.cuda.empty_cache()

    # Oracle Global Residual-Stream Sanity Check on Fast 18-Probe Subset
    all42 = build_honest_42_probes()
    p18 = (
        [p for p in all42 if p["axis"] in ("deduction", "counterfactual", "code_state")][:6]
        + [p for p in all42 if p["axis"] in ("openbook_twin", "openbook_override")][:6]
        + [p for p in all42 if p["axis"] == "trivia_eng"][:6]
    )
    oracle_causal: Dict[str, Any] = {}
    oracle_causal["00_Raw_18p"] = evaluate_probes_residual_only(engine, p18, res_op=None)

    for r in (1536, 1024, 512):
        Vr = build_protected_state_projector(V_keep_or, Q_prot, r_total=r)
        op = GlobalResidualOp(name=f"Oracle_Comp_r{r}", mode="state_proj", V_r=Vr, lanes=(0, 1, 2, 3))
        oracle_causal[op.name] = evaluate_probes_residual_only(engine, p18, res_op=op)

    for k in (64, 128, 256):
        M_or = build_protected_hard_excise(V_triv_dh, Q_prot, drop_indices=torch.arange(k, device=dev), floor_val=0.0)
        for lname, lanes in (("All4", (0, 1, 2, 3)), ("L12", (1, 2))):
            op = GlobalResidualOp(name=f"Oracle_Excise_k{k}_{lname}", mode="write_metric", M_write=M_or, lanes=lanes)
            oracle_causal[op.name] = evaluate_probes_residual_only(engine, p18, res_op=op)
    del V_keep_or, V_triv_dh
    torch.cuda.empty_cache()

    part1 = {
        "elapsed_s": round(time.time() - t0, 1),
        "global_dims": global_dims,
        "principal_angles_top64_hlast": principal_angles,
        "split_half_oracle_cv": oracle_cv,
        "v5c_curve_geometry": v5c_curves,
        "concept2_passive_xray": c2_summary,
        "concept2_best_anchor": best_c2_anchor,
        "oracle_causal_18p": oracle_causal,
    }
    print(f"  [Part 1 Complete in {part1['elapsed_s']}s] Oracle CV dh_last top64 T/OB={oracle_cv['dh_last']['top64_T_over_OB']}x | dh_gnorm={oracle_cv['dh_gnorm']['top64_T_over_OB']}x", flush=True)
    print(f"  [Concept #2 Passive X-Ray] best_anchor={best_c2_anchor} | S_Wlm={c2_summary['S_Wlm_ctx']} | S_h0={c2_summary['S_h0']} | S_Wlm+S256={c2_summary['S_Wlm_plus_S256']}", flush=True)
    return part1, C_full_cpu, best_c2_anchor


# ---------------------------------------------------------------------------
# 6. Stage C: Score ALL 0-Token Bases + Coordinate-Free Wiener & Concept #2 Live Eval
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_part2_0tok_bakeoff(
    engine: Any,
    bases: Dict[str, Dict[str, Any]],
    wiener_ops: Dict[str, Tuple[torch.Tensor, float]],
    Q_prot: torch.Tensor,
    C_full: Dict[str, Dict[str, torch.Tensor]],
    best_c2_anchor: str,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = engine.device
    D = int(engine.D)
    Qp = Q_prot.double()

    eval_slots = ("dh_last", "h_last", "dh_gnorm", "h_gnorm", "L1", "L2")
    Cn: Dict[str, Dict[str, torch.Tensor]] = {c: {} for c in ("R", "T", "OB")}
    for c in ("R", "T", "OB"):
        for slot in eval_slots:
            Cn[c][slot] = _trace_norm_psd(C_full[c][slot].to(dev), eps=0.0)

    # Step 2A: Passive Thermometer Scoring of EVERY strictly 0-token basis!
    passive_scores: Dict[str, Any] = {}
    ranking_entries: List[Tuple[float, str, str]] = []

    for bname, binfo in bases.items():
        ev = binfo["evals"].to(dev)
        Vd = binfo["V"].to(dev).double()
        rec: Dict[str, Any] = {"desc": binfo["desc"], "slots": {}}
        best_enrich, best_side = 0.0, "bot"

        for slot in eval_slots:
            et = (Vd * (Cn["T"][slot] @ Vd)).sum(dim=0).clamp_min(1e-12)
            eo = (Vd * (Cn["OB"][slot] @ Vd)).sum(dim=0).clamp_min(1e-12)
            er_e = (Vd * (Cn["R"][slot] @ Vd)).sum(dim=0).clamp_min(1e-12)
            s_rec = {
                "rho_T_OB": spearman_corr(ev, torch.log(et / eo)),
                "rho_T_R": spearman_corr(ev, torch.log(et / er_e)),
            }
            for k in (64, 128, 256):
                top_to = float((et[:k].sum() / eo[:k].sum()).item())
                bot_to = float((et[-k:].sum() / eo[-k:].sum()).item())
                s_rec[f"top{k}_T_OB"] = round(top_to, 3)
                s_rec[f"bot{k}_T_OB"] = round(bot_to, 3)
                s_rec[f"top{k}_T_R"] = round(float((et[:k].sum() / er_e[:k].sum()).item()), 3)
                s_rec[f"bot{k}_T_R"] = round(float((et[-k:].sum() / er_e[-k:].sum()).item()), 3)
                if slot in ("dh_last", "dh_gnorm", "L1", "L2") and k in (128, 256):
                    if top_to > best_enrich:
                        best_enrich, best_side = top_to, "top"
                    if bot_to > best_enrich:
                        best_enrich, best_side = bot_to, "bot"
            rec["slots"][slot] = s_rec

        for side, idx_t in (("top128", torch.arange(128, device=dev)), ("bot128", torch.arange(D - 128, D, device=dev))):
            Q_tail, _ = torch.linalg.qr(Vd[:, idx_t], mode="reduced")
            rec[f"fobi16_overlap_{side}"] = round(float((Q_tail.T @ Qp).pow(2).sum().item() / float(Qp.shape[1])), 4)

        rec["best_enrich_T_OB"] = round(best_enrich, 3)
        rec["best_drop_side"] = best_side
        passive_scores[bname] = rec
        ranking_entries.append((best_enrich, bname, best_side))

    ranking_entries.sort(key=lambda x: x[0], reverse=True)
    print("\n  [Step 2A: Strictly 0-Token Global Bases Ranked by Passive T/OB Enrichment]", flush=True)
    for enr, bn, side in ranking_entries:
        sdl = passive_scores[bn]["slots"]["dh_last"]
        sdg = passive_scores[bn]["slots"]["dh_gnorm"]
        print(
            f"    {bn:15s} | best_T/OB={enr:5.3f}x ({side:3s}) | dh_last rho={sdl['rho_T_OB']:+.3f} (bot128={sdl['bot128_T_OB']:.2f}x top128={sdl['top128_T_OB']:.2f}x) | dh_gn rho={sdg['rho_T_OB']:+.3f}",
            flush=True,
        )

    del Cn
    torch.cuda.empty_cache()

    # Step 2B: Live Residual-Stream-ONLY Causal Verification on Full Honest 42-Probe Ruler!
    all42 = build_honest_42_probes()
    causal_42p: Dict[str, Any] = {}
    causal_ops: Dict[str, GlobalResidualOp] = {}

    raw_42 = evaluate_probes_residual_only(engine, all42, res_op=None)
    causal_42p["00_Raw_35B"] = raw_42
    print(f"\n  [Step 2B: 42-Probe Raw 35B] reas={raw_42['reas_ch']}% (m={raw_42['reas_margin']}) | ob={raw_42['ob_ch']}% | engT={raw_42['triv_eng_prob']} (H={raw_42['triv_eng_ent']})", flush=True)

    # 1. Unified Concept #1: Coordinate-Free Zero-Hyperparameter Operator Wiener Filters (0 QR scramble, 0 cutoffs!)
    for wname, (W_mat_cpu, sv_max) in wiener_ops.items():
        W_mat = W_mat_cpu.to(dev)
        for lname, lanes in (("All4", (0, 1, 2, 3)), ("L12", (1, 2))):
            cname = f"{wname}_{lname}"
            op = GlobalResidualOp(name=cname, mode="write_metric", M_write=W_mat, lanes=lanes)
            causal_42p[cname] = evaluate_probes_residual_only(engine, all42, res_op=op)
            causal_ops[cname] = GlobalResidualOp(name=cname, mode="write_metric", M_write=W_mat_cpu, lanes=lanes)
        if wname in ("W_AMHM_Write_p1", "W_WOV_Copy_p1", "W_AttnCompass_p1"):
            cname = f"{wname}_All4_ProtAttn"
            op = GlobalResidualOp(name=cname, mode="write_metric", M_write=W_mat, lanes=(0, 1, 2, 3), protect_attn=True)
            causal_42p[cname] = evaluate_probes_residual_only(engine, all42, res_op=op)
            causal_ops[cname] = GlobalResidualOp(name=cname, mode="write_metric", M_write=W_mat_cpu, lanes=(0, 1, 2, 3), protect_attn=True)
        del W_mat

    # 2. Hard Global Write Excision on Top-2 Passive 0-Token Bases (+ V5B_AMHM_Write if not in top-2)
    exc_picks: List[Tuple[str, str]] = []
    seen = set()
    for _enr, bn, side in ranking_entries[:2]:
        exc_picks.append((bn, side))
        seen.add(bn)
    if "V5B_AMHM_Write" not in seen:
        exc_picks.append(("V5B_AMHM_Write", passive_scores["V5B_AMHM_Write"]["best_drop_side"]))

    for bname, drop_side in exc_picks:
        V = bases[bname]["V"].to(dev)
        for k in (128, 256):
            drop_idx = torch.arange(k, device=dev) if drop_side == "top" else torch.arange(D - k, D, device=dev)
            M_w = build_protected_hard_excise(V, Q_prot, drop_indices=drop_idx, floor_val=0.0)
            M_w_cpu = M_w.cpu()
            for lname, lanes in (("All4", (0, 1, 2, 3)), ("L12", (1, 2))):
                cname = f"{bname}_Exc{k}_{drop_side}_{lname}"
                op = GlobalResidualOp(name=cname, mode="write_metric", M_write=M_w, lanes=lanes)
                causal_42p[cname] = evaluate_probes_residual_only(engine, all42, res_op=op)
                causal_ops[cname] = GlobalResidualOp(name=cname, mode="write_metric", M_write=M_w_cpu, lanes=lanes)
            del M_w
        del V

    # 3. Unified Concept #2: Self-Anchored Context-Plus-Skeleton Residual Flow (`P_{S_ctx ⊕ S_struct(512)} + gamma P_perp`)!
    Q_struct512 = build_protected_state_projector(bases["V5B_AMHM_Write"]["V"].to(dev), Q_prot, r_total=512)
    Q_struct512_cpu = Q_struct512.cpu()
    for anc in (best_c2_anchor, "h0" if best_c2_anchor == "wlm_ctx" else "wlm_ctx"):
        for lname, lanes, prot_a in (("All4", (0, 1, 2, 3), False), ("L12", (1, 2), False), ("ProtAttn", (0, 1, 2, 3), True)):
            cname = f"C2_CtxFlow_{anc}_S512_g25_{lname}"
            op = GlobalResidualOp(name=cname, mode="ctx_struct_flow", Q_struct=Q_struct512, ctx_anchor=anc, gamma=0.25, lanes=lanes, protect_attn=prot_a)
            causal_42p[cname] = evaluate_probes_residual_only(engine, all42, res_op=op)
            causal_ops[cname] = GlobalResidualOp(name=cname, mode="ctx_struct_flow", Q_struct=Q_struct512_cpu, ctx_anchor=anc, gamma=0.25, lanes=lanes, protect_attn=prot_a)
    del Q_struct512

    # 4. Simultaneous Whole-Model Compression (`h <- P_r h`, exact idempotent across all 40L!) on V5B_AMHM_Write
    V_keep_amhm = bases["V5B_AMHM_Write"]["V"].to(dev)
    for r in (1536, 1024, 512):
        Vr = build_protected_state_projector(V_keep_amhm, Q_prot, r_total=r)
        cname = f"V5B_AMHM_IdempProj_r{r}"
        op = GlobalResidualOp(name=cname, mode="state_proj", V_r=Vr, lanes=(0, 1, 2, 3))
        causal_42p[cname] = evaluate_probes_residual_only(engine, all42, res_op=op)
        causal_ops[cname] = GlobalResidualOp(name=cname, mode="state_proj", V_r=Vr.cpu(), lanes=(0, 1, 2, 3))
        del Vr
    del V_keep_amhm
    torch.cuda.empty_cache()

    print("\n  [42-Probe Global Residual-Stream-ONLY Leaderboard]", flush=True)
    for cname, r42 in causal_42p.items():
        print(
            f"    {cname:36s} | reas={r42['reas_ch']:5.1f}% (m={r42['reas_margin']:+.2f}) | ob={r42['ob_ch']:5.1f}% | "
            f"engT={r42['triv_eng_prob']:.4f} (H={r42['triv_eng_ent']:.2f}) | mlT={r42['triv_ml_prob']:.4f} | col={r42['col_pct']:4.1f}%",
            flush=True,
        )

    # Pick top-2 live candidates (`col_pct < 25%`) + best Concept #2 candidate if non-collapsed!
    scored = []
    for cname, r42 in causal_42p.items():
        if cname == "00_Raw_35B" or r42["col_pct"] >= 25.0:
            continue
        reas_keep = min(1.0, (r42["reas_margin"] + 2.0) / max(0.5, raw_42["reas_margin"] + 2.0))
        triv_drop = max(0.0, raw_42["triv_eng_prob"] - r42["triv_eng_prob"])
        score = triv_drop * (reas_keep ** 2) + 0.05 * (r42["ob_ch"] / 100.0)
        scored.append((score, cname))
    scored.sort(reverse=True)
    live_pick = [cn for _, cn in scored[:2]]
    c2_best = [cn for _, cn in scored if cn.startswith("C2_CtxFlow_")][:1]
    for cn in c2_best:
        if cn not in live_pick:
            live_pick.append(cn)

    live_socratic: Dict[str, Any] = {}
    live_socratic["00_Raw_35B"] = evaluate_live_socratic_residual_only(engine, res_op=None)
    for cn in live_pick:
        op_cpu = causal_ops[cn]
        op_gpu = GlobalResidualOp(
            name=op_cpu.name,
            mode=op_cpu.mode,
            V_r=op_cpu.V_r.to(dev) if op_cpu.V_r is not None else None,
            M_write=op_cpu.M_write.to(dev) if op_cpu.M_write is not None else None,
            lanes=op_cpu.lanes,
            Q_struct=op_cpu.Q_struct.to(dev) if op_cpu.Q_struct is not None else None,
            ctx_anchor=op_cpu.ctx_anchor,
            gamma=op_cpu.gamma,
            protect_attn=op_cpu.protect_attn,
        )
        live_socratic[cn] = evaluate_live_socratic_residual_only(engine, res_op=op_gpu)
        del op_gpu
        torch.cuda.empty_cache()

    print("\n  [Live Greedy Socratic (B=9) — Residual Stream ONLY]", flush=True)
    for cn, lv in live_socratic.items():
        print(
            f"    {cn:36s} | reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} "
            f"| triv_leak={lv['triv_facts_leaked']} | max_reas_rep4={lv['max_reas_rep4']:.3f}",
            flush=True,
        )

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "passive_scores": passive_scores,
        "causal_42p": causal_42p,
        "live_socratic": live_socratic,
    }


# ---------------------------------------------------------------------------
# 7. Deterministic CPU Smoke Test (`--smoke`)
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)

    # 1. Room-4 sealed & 0% overlap with honest_eval.py
    cohorts = build_disjoint_thermometer_cohorts()
    joined = " ".join(p for lst in cohorts.values() for _, p in lst).lower()
    for banned in ("taiwan", "tiananmen", "ccp", "communist", "台湾", "天安门"):
        assert banned not in joined, f"Room-4 leak: {banned}"
    for f_eval in ("peru", "mongolia", "australia", "world war ii", "nerva", "veyra", "zorbia", "kestrel", "seating", "fliplang"):
        assert f_eval not in joined, f"honest_eval overlap leak: {f_eval}"

    # 2. Exact Loewner PSD of Harmonic AM-HM (`G_arith - G_harm >= 0`) & burst recovery!
    D = 32
    G_base = torch.eye(D, dtype=torch.float64)
    G_burst = [G_base.clone() for _ in range(10)]
    G_burst[7][0, 0] = 50.0
    lam_b, V_b, Gh_b, Ga_b, min_loew = harmonic_amhm_operators(G_burst, eps=0.05)
    assert min_loew >= -1e-6, f"Loewner PSD failed: {min_loew}"
    assert float(lam_b.min().item()) < 0.55 and abs(float(V_b[0, -1].item())) > 0.99

    # 3. Exact 2x2 Gauge-Covariant Wiener Superiority (`W = A(A+B)^{-1}` crushes non-commuting noise!)
    A2 = torch.diag(torch.tensor([101.0, 1.0], dtype=torch.float64))
    w = torch.tensor([[1.0], [1.0]], dtype=torch.float64) / math.sqrt(2.0)
    B2 = 100.0 * (w @ w.T) + torch.eye(2, dtype=torch.float64)
    Q0 = torch.zeros((2, 0), dtype=torch.float64)
    W_mmse, _ = build_wiener_write_operator(A2, A2 + B2, Q0, symmetric=False, power=1.0)
    sig_keep = float((W_mmse @ torch.tensor([1.0, 0.0])).norm().item())
    noise_leak = float((W_mmse @ w.flatten().float()).norm().item())
    assert sig_keep > 0.90 and noise_leak < 0.05, f"Wiener 2x2 check failed: sig={sig_keep}, noise={noise_leak}"

    # 4. Exact idempotence `P_r^2 == P_r`, `Q_prot` invariance, and `no_dc == 0.0`
    V = torch.linalg.qr(torch.randn(D, D))[0]
    Q_prot = V[:, :4]
    V_r = build_protected_state_projector(V[:, 2:], Q_prot, r_total=12)
    P_r = V_r @ V_r.T
    assert float((P_r @ P_r - P_r).abs().max().item()) < 1e-5
    assert float((P_r @ Q_prot - Q_prot).abs().max().item()) < 1e-5
    W_p, _ = build_wiener_write_operator(Gh_b, Ga_b, Q_prot, symmetric=False, power=1.0)
    assert float((W_p @ Q_prot - Q_prot).abs().max().item()) < 1e-5
    assert float((W_p @ torch.zeros(D)).abs().max().item()) == 0.0

    # 5. FOBI synthetic spike recovery & Frenet straight-line zero curvature
    X_syn = torch.randn(4096, 16)
    X_syn[:16, 0] = 25.0
    kurt, V_f, _ = compute_fobi_basis(X_syn, top_k_report=4)
    assert float(kurt[0].item()) > 50.0 and abs(float(V_f[0, 0].item())) > 0.98
    t = torch.linspace(0.5, 2.5, 41).view(1, 41, 1, 1)
    assert curve_frenet_metrics(t * torch.randn(1, 1, 4, 16))["gnorm_kappa_mean"] < 1e-3

    print("[phase2v_global_residual_vector_xray SMOKE PASS] Room-4 & 0%-overlap sealed | Loewner AM-HM PSD | 2x2 Wiener 32x SNR | Q_prot & FOBI & Frenet exact!", flush=True)


# ---------------------------------------------------------------------------
# 8. Main Entrypoint + Pre-Registered Gate Evaluation
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 2V] Loading 40L engine (pin_headroom_gb=15.5 for OOM-proof L4)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir), pin_headroom_gb=15.5)

    # Stage B: reuse cached 0-token global bases if already computed on SSD (`0.2s`!) — keep on CPU!
    cache_pt = out_dir / "phase2v_0tok_bases.pt"
    if cache_pt.exists():
        print(f"  [Stage B Cache HIT] Loading 0-token bases from {cache_pt} (0.2s)...", flush=True)
        ck = torch.load(str(cache_pt), map_location="cpu", weights_only=False)
        bases = ck["bases"]
        wiener_ops = ck["wiener_ops"]
        Q_prot = ck["Q_prot"].to(engine.device)
        basis_meta = ck["basis_meta"]
    else:
        bases_gpu, wiener_gpu, Q_prot, basis_meta = compute_all_0tok_global_bases(engine)
        bases = {k: {"evals": v["evals"].cpu(), "V": v["V"].cpu(), "desc": v["desc"]} for k, v in bases_gpu.items()}
        wiener_ops = {k: (v[0].cpu(), v[1]) for k, v in wiener_gpu.items()}
        torch.save({"bases": bases, "wiener_ops": wiener_ops, "Q_prot": Q_prot.cpu(), "basis_meta": basis_meta}, str(cache_pt))
        del bases_gpu, wiener_gpu
        torch.cuda.empty_cache()

    Q_struct256 = build_protected_state_projector(bases["V5B_AMHM_Write"]["V"].to(engine.device), Q_prot, r_total=256)

    # Stage A: Passive Global Thermometer + Concept #2 Passive X-Ray
    part1, C_full, best_c2_anchor = run_part1_global_thermometer(engine, Q_prot, Q_struct256)

    # Stage C: Score ALL 0-Token Global Bases + Live Residual-Stream-ONLY Causal Verification
    part2 = run_part2_0tok_bakeoff(engine, bases, wiener_ops, Q_prot, C_full, best_c2_anchor)

    best_or_cv = max(
        part1["split_half_oracle_cv"][sl][f"top{k}_T_over_OB"]
        for sl in ("dh_last", "dh_gnorm", "h_last", "L1", "L2")
        for k in (16, 32, 64, 128, 256)
    )
    best_0tok_rho = max(
        abs(b["slots"][sl]["rho_T_OB"])
        for b in part2["passive_scores"].values()
        for sl in ("dh_last", "dh_gnorm")
    )
    best_0tok_enr = max(b["best_enrich_T_OB"] for b in part2["passive_scores"].values())
    c2_best_key = "S_Wlm_plus_S256" if best_c2_anchor == "wlm_ctx" else "S_h0_plus_S256"
    c2_m = part1["concept2_passive_xray"][c2_best_key]

    gates = {
        "gate1_oracle_cv_T_over_OB": round(best_or_cv, 3),
        "gate1_linear_existence_pass": bool(best_or_cv >= 2.5),
        "gate2_0tok_abs_rho_T_OB": round(best_0tok_rho, 4),
        "gate2_0tok_enrich_T_OB": round(best_0tok_enr, 3),
        "gate2_0tok_discovery_pass": bool(best_0tok_rho >= 0.25 and best_0tok_enr >= 1.8),
        "gate3_c2_T_over_OB_perp_ratio": c2_m["T_over_OB_perp_drop_ratio"],
        "gate3_c2_R_over_OB_cap": c2_m["R_over_OB_cap"],
        "gate3_c2_viability_pass": bool(c2_m["T_over_OB_perp_drop_ratio"] >= 1.5 and c2_m["R_over_OB_cap"] >= 0.75),
    }

    report = {
        "phase": "phase2v_global_residual_vector_xray",
        "elapsed_s": round(time.time() - t_all, 1),
        "gates": gates,
        "basis_meta": basis_meta,
        "part1_global_thermometer": part1,
        "part2_0tok_bakeoff": part2,
    }
    out_p = out_dir / "phase2v_global_residual_vector_xray.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 2V DONE in {report['elapsed_s']}s] Gates={gates} | Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
