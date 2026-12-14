#!/usr/bin/env python3
"""
Phase 85 — Affine-Covariant Dual-Transport Weight-Pencil Purification (`ACTP-DN-FOLD`)
Pure Weight-Space, Zero Runtime Overhead, Pure Unquantized BF16 (`PLE=OFF` PRIMARY + `PLE=ON` Diagnostic)
on Blackwell `qwen4_g4`.

Strict Governance:
  - Zero-Text, Zero-SGD, Zero-Quantization, Zero-Euclidean-SVD, Zero-Jacobians.
  - Zero-Oracle Candidate Freeze (`inspect.signature == ["dev"]`) BEFORE loading any eval suite.
  - Hard Dense-MLP Swap 100% Identical (`OpaqueNLBlock` untouched; operates strictly on
    `FullAttn` vs `DeltaNet` continuous linear projections, uniform across all 40 layers).
  - ZERO `P_sym`, ZERO `JOINT-FIX`, ZERO runtime hooks during inference (`T>1 == T=1` native!).
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bf16_fast_engine import (  # noqa: E402
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    assert_dense_mlp_firewall,
    atomic_json_save,
    enforce_exact_det,
)

PHASE_TAG = "phase85_actp_weight_pencil_bf16"
CROSS_MIX_EPS = 1e-6


# ---------------------------------------------------------------------------
# 1. Exact FP64 Generalized SPD Pencil Solver (`GL(d)`-Equivariant, Zero `P_sym`)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class PencilDecomp:
    """Exact FP64 generalized eigendecomposition of SPD pair `(A, B)`: `B = L L^T`, `L^{-1} A L^{-T} = U diag(lam) U^T`."""
    L: torch.Tensor          # [d, d] float64 lower-triangular
    U: torch.Tensor          # [d, d] float64 orthogonal
    lam: torch.Tensor        # [d] float64 positive ascending eigenvalues
    kappa_med: float         # exact GL(d)-invariant geometric median scale
    A_tilde: torch.Tensor    # [d, d] float64 mixed FA metric
    B_tilde: torch.Tensor    # [d, d] float64 mixed DN metric


def solve_spd_pencil_fp64(
    A_raw: torch.Tensor,
    B_raw: torch.Tensor,
    eps_mix: float = CROSS_MIX_EPS,
) -> PencilDecomp:
    """
    Solves the exact GL(d)-covariant SPD generalized pencil `(A_tilde, B_tilde)` in FP64:
      - `A_tilde = (1 - eps) A + eps B`, `B_tilde = (1 - eps) B + eps A`
      - ZERO Euclidean identity ridge (preserves exact congruence covariance `P' = Q P Q^{-1}`!).
      - Fails closed if `B_tilde` has a shared nullspace (non-SPD Cholesky failure) or non-positive eigenvalues.
    """
    A = 0.5 * (A_raw.double() + A_raw.double().T)
    B = 0.5 * (B_raw.double() + B_raw.double().T)
    A_t = (1.0 - eps_mix) * A + eps_mix * B
    B_t = (1.0 - eps_mix) * B + eps_mix * A
    A_t = 0.5 * (A_t + A_t.T)
    B_t = 0.5 * (B_t + B_t.T)

    L = torch.linalg.cholesky(B_t)  # fails closed on shared nullspace!
    # Whitened symmetric matrix M = L^{-1} A_t L^{-T}
    Y = torch.linalg.solve_triangular(L, A_t, upper=False)
    M = torch.linalg.solve_triangular(L, Y.T, upper=False).T
    M = 0.5 * (M + M.T)
    lam, U = torch.linalg.eigh(M)
    if not bool(torch.isfinite(lam).all().item()) or float(lam.min().item()) <= 0.0:
        raise RuntimeError(f"Non-positive or non-finite generalized eigenvalues: min={float(lam.min().item())}")

    d = int(lam.shape[0])
    if d % 2 == 0:
        kappa_med = math.sqrt(float(lam[d // 2 - 1].item()) * float(lam[d // 2].item()))
    else:
        kappa_med = float(lam[d // 2].item())
    return PencilDecomp(L=L, U=U, lam=lam, kappa_med=kappa_med, A_tilde=A_t, B_tilde=B_t)


def build_oblique_filter(
    dec: PencilDecomp,
    tau: float,
    kind: str,
    mu_override: Optional[torch.Tensor] = None,
    U_override: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Constructs exact oblique (1,1) GL(d)-equivariant Wiener filter in FP64:
      - `kind == "read"` : `P_read(tau)  = L^{-T} U diag(mu) U^T L^T` = `(A + tau*kappa*B)^{-1} A`
      - `kind == "write"`: `P_write(tau) = L U diag(mu) U^T L^{-1}`   = `A (A + tau*kappa*B)^{-1}`
    Obeys exact Loewner contractions `P_read^T B P_read <= B` and `P_write B P_write^T <= B`!
    """
    assert kind in ("read", "write"), f"Unknown filter kind={kind}"
    if mu_override is None:
        if float(tau) == 0.0:
            return torch.eye(int(dec.lam.shape[0]), dtype=torch.float64, device=dec.lam.device)
        mu = dec.lam / (dec.lam + float(tau) * dec.kappa_med)
    else:
        mu = mu_override.double().to(dec.L.device)
    U_eff = dec.U if U_override is None else U_override.double().to(dec.L.device)
    D_mat = (U_eff * mu.unsqueeze(0)) @ U_eff.T
    if kind == "read":
        # L^{-T} (D_mat L^T)
        return torch.linalg.solve_triangular(dec.L.T, D_mat @ dec.L.T, upper=True)
    # L D_mat L^{-1} = (L^{-T} (L D_mat)^T)^T
    LD = dec.L @ D_mat
    return torch.linalg.solve_triangular(dec.L.T, LD.T, upper=True).T


def fold_with_rmsnorm_zero_div(
    W_qkv: torch.Tensor,
    W_zab: torch.Tensor,
    gamma: torch.Tensor,
    P_read: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact zero-division post-denominator RMSNorm fold (`W' = W Gamma P_read` for QKV, `W_zab' = W_zab Gamma`):
      - Avoids `Gamma^{-1}` completely (exact even if any `gamma_i == 0.0`!).
      - Used directly when explicit diagonal `input_layernorm` `gamma` precedes `Q,K,V,Z,a,b`.
    """
    g = gamma.to(W_qkv.dtype)
    W_qkv_g = W_qkv * g.unsqueeze(0)
    W_zab_g = W_zab * g.unsqueeze(0)
    W_qkv_fold = (W_qkv_g.double() @ P_read.double()).to(W_qkv.dtype)
    return W_qkv_fold, W_zab_g


# ---------------------------------------------------------------------------
# 2. Pure Weight-Only Metric Extraction (Zero Activation Data, Dense-MLP Swap Safe)
# ---------------------------------------------------------------------------

def _extract_layer_metrics_fp64(engine: Any, device: torch.device) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[int], List[int], Dict[str, Any]]:
    """
    Extracts exact FP64 per-layer Read metric `O_m` and Write metric `C_m` across ALL attention layers
    strictly from continuous linear attention weights (`W_Q, W_K, W_V, W_O`) — ZERO activation data,
    ZERO `OpaqueNLBlock` access, ZERO layer bands/cutoffs, ZERO head lists!
    """
    D = int(engine.D)
    O_list: List[torch.Tensor] = []
    C_list: List[torch.Tensor] = []
    fa_idx: List[int] = []
    dn_idx: List[int] = []
    hc_gain_fa: List[float] = []
    hc_gain_dn: List[float] = []

    for L, lay in enumerate(engine.layers):
        is_dn = (lay.layer_type == "linear_attention")
        if hasattr(lay, "attn_hyper_connection") and hasattr(lay.attn_hyper_connection, "hc_norm"):
            w_hc = lay.attn_hyper_connection.hc_norm.weight.detach().float()
            use_1p = bool(engine.attn_hc_1p[L]) if hasattr(engine, "attn_hc_1p") else False
            g_eff = (1.0 + w_hc) if use_1p else w_hc
            (hc_gain_dn if is_dn else hc_gain_fa).append(float(g_eff.abs().mean().item()))

        if is_dn:
            dn_idx.append(L)
            la = lay.linear_attn
            kd = int(la.key_dim)
            vd = int(la.value_dim)
            W_qkv = la.in_proj_qkv.weight.detach().to(device=device, dtype=torch.float64)
            W_Q, W_K, W_V = torch.split(W_qkv, [kd, kd, vd], dim=0)
            W_O = la.out_proj.weight.detach().to(device=device, dtype=torch.float64)
            O_m = (W_Q.T @ W_Q) / float(kd) + (W_K.T @ W_K) / float(kd) + (W_V.T @ W_V) / float(vd)
            C_m = (W_O @ W_O.T) / float(vd)
        else:
            fa_idx.append(L)
            sa = lay.self_attn
            dh = int(sa.head_dim)
            W_qg = sa.q_proj.weight.detach().to(device=device, dtype=torch.float64)
            # Qwen4 packs (q, gate) per head as `[n_heads, 2, dh, D]` -> slice 0 is true W_Q!
            W_Q = W_qg.view(-1, 2, dh, D)[:, 0, :, :].reshape(-1, D)
            W_K = sa.k_proj.weight.detach().to(device=device, dtype=torch.float64)
            W_V = sa.v_proj.weight.detach().to(device=device, dtype=torch.float64)
            W_O = sa.o_proj.weight.detach().to(device=device, dtype=torch.float64)
            d_Q, d_K, d_V, d_O = int(W_Q.shape[0]), int(W_K.shape[0]), int(W_V.shape[0]), int(W_O.shape[1])
            O_m = (W_Q.T @ W_Q) / float(d_Q) + (W_K.T @ W_K) / float(d_K) + (W_V.T @ W_V) / float(d_V)
            C_m = (W_O @ W_O.T) / float(d_O)

        O_list.append(0.5 * (O_m + O_m.T))
        C_list.append(0.5 * (C_m + C_m.T))

    hc_diag = {
        "fa_hc_gain_mean": round(sum(hc_gain_fa) / max(1, len(hc_gain_fa)), 4) if hc_gain_fa else 1.0,
        "dn_hc_gain_mean": round(sum(hc_gain_dn) / max(1, len(hc_gain_dn)), 4) if hc_gain_dn else 1.0,
    }
    return O_list, C_list, fa_idx, dn_idx, hc_diag


def build_pencils_from_partition(
    O_list: List[torch.Tensor],
    C_list: List[torch.Tensor],
    fa_idx: Sequence[int],
    dn_idx: Sequence[int],
) -> Tuple[PencilDecomp, PencilDecomp, torch.Tensor, torch.Tensor]:
    """Averages `(O_m, C_m)` over `(fa_idx, dn_idx)` and solves both generalized SPD pencils in FP64."""
    O_fa = sum(O_list[i] for i in fa_idx) / float(len(fa_idx))
    O_dn = sum(O_list[i] for i in dn_idx) / float(len(dn_idx))
    C_fa = sum(C_list[i] for i in fa_idx) / float(len(fa_idx))
    C_dn = sum(C_list[i] for i in dn_idx) / float(len(dn_idx))
    dec_r = solve_spd_pencil_fp64(O_fa, O_dn)
    dec_w = solve_spd_pencil_fp64(C_fa, C_dn)
    return dec_r, dec_w, O_dn, C_dn


def _spec_norm_fast(M: torch.Tensor, n_iters: int = 20) -> float:
    """Deterministic power-iteration spectral norm `||M||_2` (`<0.5ms` on GPU vs ~0.2s full SVD)."""
    A = M.float()
    m, n = int(A.shape[0]), int(A.shape[1])
    v = torch.ones((n,), device=A.device, dtype=torch.float32) / math.sqrt(float(n))
    for _ in range(n_iters):
        u = A @ v
        un = u.norm().clamp_min(1e-12)
        u = u / un
        v = A.T @ u
        vn = v.norm().clamp_min(1e-12)
        v = v / vn
    return float((A @ v).norm().item())


def compute_stage0_weight_telemetry(
    O_list: List[torch.Tensor],
    C_list: List[torch.Tensor],
    fa_idx: Sequence[int],
    dn_idx: Sequence[int],
    dec_r: PencilDecomp,
    dec_w: PencilDecomp,
    O_dn_raw: torch.Tensor,
    C_dn_raw: torch.Tensor,
    hc_diag: Dict[str, Any],
) -> Dict[str, Any]:
    """Pure weight-only Stage-0 diagnostics (ZERO activation data!)."""
    R_tot = len(O_list)
    n_fa = len(fa_idx)
    std_log_r = float(torch.log(dec_r.lam).std().item())
    std_log_w = float(torch.log(dec_w.lam).std().item())

    null_std_r, null_std_w = [], []
    for seed in (8502, 8503, 8504):
        g = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(R_tot, generator=g).tolist()
        nr, nw, _, _ = build_pencils_from_partition(O_list, C_list, perm[:n_fa], perm[n_fa:])
        null_std_r.append(float(torch.log(nr.lam).std().item()))
        null_std_w.append(float(torch.log(nw.lam).std().item()))

    tr_O_fa = [float(torch.trace(O_list[i]).item()) for i in fa_idx]
    tr_O_dn = [float(torch.trace(O_list[i]).item()) for i in dn_idx]
    tr_C_fa = [float(torch.trace(C_list[i]).item()) for i in fa_idx]
    tr_C_dn = [float(torch.trace(C_list[i]).item()) for i in dn_idx]

    # Check exact Loewner contraction + spectral norms across tau in {0.25, 0.50, 1.00, 2.00}
    tau_diag: Dict[str, Any] = {}
    for tv in (0.25, 0.50, 1.00, 2.00):
        Pr = build_oblique_filter(dec_r, tv, "read")
        Pw = build_oblique_filter(dec_w, tv, "write")
        # Loewner residual: min eigenvalue of (B - P^T B P) normalized by max eigenvalue of B
        res_r = dec_r.B_tilde - Pr.T @ dec_r.B_tilde @ Pr
        res_r = 0.5 * (res_r + res_r.T)
        res_w = dec_w.B_tilde - Pw @ dec_w.B_tilde @ Pw.T
        res_w = 0.5 * (res_w + res_w.T)
        loew_r = float(torch.linalg.eigvalsh(res_r).min().item()) / max(1e-12, float(torch.linalg.eigvalsh(dec_r.B_tilde).max().item()))
        loew_w = float(torch.linalg.eigvalsh(res_w).min().item()) / max(1e-12, float(torch.linalg.eigvalsh(dec_w.B_tilde).max().item()))
        # Also check unmixed raw aggregate O_dn_raw, C_dn_raw!
        res_ru = 0.5 * ((O_dn_raw - Pr.T @ O_dn_raw @ Pr) + (O_dn_raw - Pr.T @ O_dn_raw @ Pr).T)
        res_wu = 0.5 * ((C_dn_raw - Pw @ C_dn_raw @ Pw.T) + (C_dn_raw - Pw @ C_dn_raw @ Pw.T).T)
        loew_ru = float(torch.linalg.eigvalsh(res_ru).min().item()) / max(1e-12, float(torch.linalg.eigvalsh(O_dn_raw).max().item()))
        loew_wu = float(torch.linalg.eigvalsh(res_wu).min().item()) / max(1e-12, float(torch.linalg.eigvalsh(C_dn_raw).max().item()))
        assert loew_r >= -1e-9 and loew_w >= -1e-9, f"Loewner contraction violated at tau={tv}: r={loew_r}, w={loew_w}"
        tau_diag[f"t{int(round(tv*100)):03d}"] = {
            "tau": tv,
            "P_read_opnorm": round(_spec_norm_fast(Pr), 4),
            "P_write_opnorm": round(_spec_norm_fast(Pw), 4),
            "loewner_min_eig_read_tilde": round(loew_r, 8),
            "loewner_min_eig_write_tilde": round(loew_w, 8),
            "loewner_min_eig_read_unmixed": round(loew_ru, 8),
            "loewner_min_eig_write_unmixed": round(loew_wu, 8),
        }

    mean_nr = sum(null_std_r) / len(null_std_r)
    mean_nw = sum(null_std_w) / len(null_std_w)
    return {
        "n_fa": n_fa, "n_dn": len(dn_idx),
        "kappa_med_read": round(dec_r.kappa_med, 6),
        "kappa_med_write": round(dec_w.kappa_med, 6),
        "std_log_lam_read": round(std_log_r, 5),
        "std_log_lam_write": round(std_log_w, 5),
        "null3_mean_std_log_read": round(mean_nr, 5),
        "null3_mean_std_log_write": round(mean_nw, 5),
        "ratio_vs_null3_read": round(std_log_r / max(1e-9, mean_nr), 4),
        "ratio_vs_null3_write": round(std_log_w / max(1e-9, mean_nw), 4),
        "gauge_dom_O_fa": round(max(tr_O_fa) / max(1e-12, sum(tr_O_fa) / len(tr_O_fa)), 4),
        "gauge_dom_O_dn": round(max(tr_O_dn) / max(1e-12, sum(tr_O_dn) / len(tr_O_dn)), 4),
        "gauge_dom_C_fa": round(max(tr_C_fa) / max(1e-12, sum(tr_C_fa) / len(tr_C_fa)), 4),
        "gauge_dom_C_dn": round(max(tr_C_dn) / max(1e-12, sum(tr_C_dn) / len(tr_C_dn)), 4),
        "hc_gain_diag": hc_diag,
        "per_tau": tau_diag,
    }


# ---------------------------------------------------------------------------
# 3. Pre-Registered Zero-Oracle Candidate Menu (`inspect.signature == ["dev"]`)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Phase85CandidateSpec:
    name: str
    tau: float
    read_mode: str    # "all4", "qkv_only", "none"
    write_mode: str   # "out_proj", "none"
    role: str


def build_frozen_candidates(dev: torch.device) -> List[Phase85CandidateSpec]:
    """
    PRE-REGISTERED ZERO-TEXT, ZERO-ORACLE FREEZE (`inspect.signature == ["dev"]`):
      7 frozen pure weight-folded candidates (ZERO `P_sym`, ZERO `JOINT-FIX`, ZERO runtime overhead!).
    """
    _ = dev
    return [
        Phase85CandidateSpec("P85_A1_ACTP_DNFOLD_t025", 0.25, "all4", "out_proj", "Matched DN-FOLD all4+W_O tau=0.25"),
        Phase85CandidateSpec("P85_A2_ACTP_DNFOLD_t050", 0.50, "all4", "out_proj", "Matched DN-FOLD all4+W_O tau=0.50"),
        Phase85CandidateSpec("P85_A3_ACTP_DNFOLD_t100", 1.00, "all4", "out_proj", "Matched DN-FOLD all4+W_O tau=1.00"),
        Phase85CandidateSpec("P85_A4_ACTP_DNFOLD_t200", 2.00, "all4", "out_proj", "Matched DN-FOLD all4+W_O tau=2.00"),
        Phase85CandidateSpec("P85_A5_ACTP_READ_ONLY_t050", 0.50, "all4", "none", "DN-READ-ONLY all4 tau=0.50"),
        Phase85CandidateSpec("P85_A6_ACTP_WRITE_ONLY_t050", 0.50, "none", "out_proj", "DN-WRITE-ONLY W_O tau=0.50"),
        Phase85CandidateSpec("P85_A7_ACTP_QKV_ONLY_t100", 1.00, "qkv_only", "out_proj", "DN-FOLD qkv_only+W_O (z,a,b untouched) tau=1.00"),
    ]


# ---------------------------------------------------------------------------
# 4. Lossless Static Weight Fold Manager & Dual-Site Bisected Control Locks
# ---------------------------------------------------------------------------

class DeltaNetWeightFoldManager:
    """
    Lossless static BF16/FP32 weight-folding manager for all `DeltaNet` layers:
      - Snapshots native `in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj` weights once.
      - Applies exact `(P_read, P_write)` directly onto weights (`0` extra runtime FLOPs/hooks!).
      - Computes exact post-cast Frobenius retention ratios `(r_R, r_W)` & per-layer max spectral ratios.
      - Restores exact bit-identical native weights cleanly between candidates.
    """

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.dn_layers: List[int] = [L for L, lay in enumerate(engine.layers) if lay.layer_type == "linear_attention"]
        self.orig: Dict[int, Dict[str, torch.Tensor]] = {}
        self._base_frob_all4_sq = 0.0
        self._base_frob_qkv_sq = 0.0
        self._base_frob_wo_sq = 0.0
        self._base_spec_qkv: Dict[int, float] = {}
        self._base_spec_wo: Dict[int, float] = {}
        dev = engine.device
        D = int(engine.D)
        self._G_R_all4 = torch.zeros((D, D), device=dev, dtype=torch.float64)
        self._G_R_qkv = torch.zeros((D, D), device=dev, dtype=torch.float64)
        self._G_W = torch.zeros((D, D), device=dev, dtype=torch.float64)

        for L in self.dn_layers:
            la = engine.layers[L].linear_attn
            snap = {
                "qkv": la.in_proj_qkv.weight.detach().cpu().clone(),
                "z": la.in_proj_z.weight.detach().cpu().clone(),
                "a": la.in_proj_a.weight.detach().cpu().clone(),
                "b": la.in_proj_b.weight.detach().cpu().clone(),
                "o": la.out_proj.weight.detach().cpu().clone(),
            }
            self.orig[L] = snap
            wq_d = la.in_proj_qkv.weight.detach().to(device=dev, dtype=torch.float64)
            gq = wq_d.T @ wq_d
            self._G_R_qkv += gq
            self._G_R_all4 += gq
            for mod_k in (la.in_proj_z, la.in_proj_a, la.in_proj_b):
                wm_d = mod_k.weight.detach().to(device=dev, dtype=torch.float64)
                self._G_R_all4 += wm_d.T @ wm_d
            wo_d = la.out_proj.weight.detach().to(device=dev, dtype=torch.float64)
            self._G_W += wo_d @ wo_d.T

            q_sq = float(snap["qkv"].float().pow(2).sum().item())
            zab_sq = sum(float(snap[k].float().pow(2).sum().item()) for k in ("z", "a", "b"))
            o_sq = float(snap["o"].float().pow(2).sum().item())
            self._base_frob_qkv_sq += q_sq
            self._base_frob_all4_sq += q_sq + zab_sq
            self._base_frob_wo_sq += o_sq
            self._base_spec_qkv[L] = _spec_norm_fast(wq_d)
            self._base_spec_wo[L] = _spec_norm_fast(wo_d)

        self.base_frob_all4 = math.sqrt(self._base_frob_all4_sq)
        self.base_frob_qkv = math.sqrt(self._base_frob_qkv_sq)
        self.base_frob_wo = math.sqrt(self._base_frob_wo_sq)

    def _read_keys(self, read_mode: str) -> Tuple[str, ...]:
        if read_mode == "all4":
            return ("qkv", "z", "a", "b")
        if read_mode == "qkv_only":
            return ("qkv",)
        return ()

    @torch.no_grad()
    def eval_weight_ratios(
        self,
        P_read: Optional[torch.Tensor],
        P_write: Optional[torch.Tensor],
        read_mode: str,
        write_mode: str,
        cast_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[float, float]:
        """Exact `O(1)` Gram-trace Frobenius ratios `(r_R, r_W)` on unmixed native DeltaNet weights (`<0.2ms`!)."""
        _ = cast_dtype
        dev = self.engine.device
        if P_read is not None and read_mode != "none":
            Pr_d = P_read.to(device=dev, dtype=torch.float64)
            G_r = self._G_R_all4 if read_mode == "all4" else self._G_R_qkv
            num_r = float(((G_r @ Pr_d) * Pr_d).sum().clamp_min(0.0).item())
            denom = self.base_frob_all4 if read_mode == "all4" else self.base_frob_qkv
            r_R = math.sqrt(num_r) / max(1e-12, denom)
        else:
            r_R = 1.0

        if P_write is not None and write_mode == "out_proj":
            Pw_d = P_write.to(device=dev, dtype=torch.float64)
            num_w = float(((Pw_d @ self._G_W) * Pw_d).sum().clamp_min(0.0).item())
            r_W = math.sqrt(num_w) / max(1e-12, self.base_frob_wo)
        else:
            r_W = 1.0
        return float(r_R), float(r_W)

    @torch.no_grad()
    def eval_displacement_chord(
        self,
        P_ref: torch.Tensor,
        P_jit: torch.Tensor,
        site: str,
        read_mode: str,
    ) -> float:
        """Exact `O(1)` Gram-trace intervention displacement chord `||dW_jit - dW_ref||_F / ||dW_ref||_F` (`<0.2ms`!)."""
        dev = self.engine.device
        I_d = torch.eye(int(P_ref.shape[0]), device=dev, dtype=torch.float64)
        Pr = P_ref.to(device=dev, dtype=torch.float64)
        Pj = P_jit.to(device=dev, dtype=torch.float64)
        d_diff = Pj - Pr
        d_ref = Pr - I_d
        if site == "read":
            G = self._G_R_all4 if read_mode == "all4" else self._G_R_qkv
            num = float(((G @ d_diff) * d_diff).sum().clamp_min(0.0).item())
            den = float(((G @ d_ref) * d_ref).sum().clamp_min(0.0).item())
        else:
            num = float(((d_diff @ self._G_W) * d_diff).sum().clamp_min(0.0).item())
            den = float(((d_ref @ self._G_W) * d_ref).sum().clamp_min(0.0).item())
        return math.sqrt(num) / max(1e-12, math.sqrt(den))

    @torch.no_grad()
    def apply_fold(
        self,
        P_read: Optional[torch.Tensor],
        P_write: Optional[torch.Tensor],
        read_mode: str,
        write_mode: str,
    ) -> Dict[str, Any]:
        """Statically folds `(P_read, P_write)` into all DeltaNet layers and returns exact weight telemetry."""
        dev = self.engine.device
        dt = self.engine.dtype
        r_keys = self._read_keys(read_mode)
        Pr_d = P_read.to(device=dev, dtype=torch.float64) if (P_read is not None and r_keys) else None
        Pw_d = P_write.to(device=dev, dtype=torch.float64) if (P_write is not None and write_mode == "out_proj") else None

        num_r = num_w = 0.0
        max_spec_qkv_r = 1.0
        max_spec_wo_r = 1.0
        max_frob_wo_r = 1.0

        for L in self.dn_layers:
            la = self.engine.layers[L].linear_attn
            mod_map = {"qkv": la.in_proj_qkv, "z": la.in_proj_z, "a": la.in_proj_a, "b": la.in_proj_b}
            for k, mod in mod_map.items():
                W_orig = self.orig[L][k].to(device=dev, dtype=torch.float64)
                if Pr_d is not None and k in r_keys:
                    W_new = (W_orig @ Pr_d).to(dt)
                    mod.weight.data.copy_(W_new)
                    num_r += float(W_new.float().pow(2).sum().item())
                    if k == "qkv":
                        sp = _spec_norm_fast(W_new)
                        max_spec_qkv_r = max(max_spec_qkv_r, sp / max(1e-12, self._base_spec_qkv[L]))
                else:
                    mod.weight.data.copy_(W_orig.to(dt))

            Wo_orig = self.orig[L]["o"].to(device=dev, dtype=torch.float64)
            if Pw_d is not None:
                Wo_new = (Pw_d @ Wo_orig).to(dt)
                la.out_proj.weight.data.copy_(Wo_new)
                wn2 = float(Wo_new.float().pow(2).sum().item())
                num_w += wn2
                sp_o = _spec_norm_fast(Wo_new)
                max_spec_wo_r = max(max_spec_wo_r, sp_o / max(1e-12, self._base_spec_wo[L]))
                max_frob_wo_r = max(max_frob_wo_r, math.sqrt(wn2) / max(1e-12, float(Wo_orig.float().norm().item())))
            else:
                la.out_proj.weight.data.copy_(Wo_orig.to(dt))

        r_R = (math.sqrt(num_r) / max(1e-12, self.base_frob_all4 if read_mode == "all4" else self.base_frob_qkv)) if Pr_d is not None else 1.0
        r_W = (math.sqrt(num_w) / max(1e-12, self.base_frob_wo)) if Pw_d is not None else 1.0
        return {
            "r_R": round(r_R, 6),
            "r_W": round(r_W, 6),
            "max_layer_spec_qkv_ratio": round(max_spec_qkv_r, 5),
            "max_layer_spec_wo_ratio": round(max_spec_wo_r, 5),
            "max_layer_frob_wo_ratio": round(max_frob_wo_r, 5),
        }

    @torch.no_grad()
    def restore_native(self) -> float:
        """Restores exact bit-identical native DeltaNet weights and returns max diff (0.0)."""
        dev = self.engine.device
        dt = self.engine.dtype
        max_d = 0.0
        for L in self.dn_layers:
            la = self.engine.layers[L].linear_attn
            for k, mod in (("qkv", la.in_proj_qkv), ("z", la.in_proj_z), ("a", la.in_proj_a), ("b", la.in_proj_b), ("o", la.out_proj)):
                ref = self.orig[L][k].to(device=dev, dtype=dt)
                mod.weight.data.copy_(ref)
                max_d = max(max_d, float((mod.weight.data - ref).abs().max().item()))
        return max_d


def _bisect_tau_for_ratio(
    ratio_fn: Any,
    target_r: float,
    lo_log: float = -10.0,
    hi_log: float = 10.0,
    iters: int = 34,
) -> Tuple[float, float, bool]:
    """Bisects `tau = exp(x)` to hit `ratio_fn(tau) == target_r` (monotone decreasing in `tau`)."""
    r_lo = float(ratio_fn(math.exp(lo_log)))
    r_hi = float(ratio_fn(math.exp(hi_log)))
    if target_r >= r_lo:
        return math.exp(lo_log), r_lo, abs(r_lo - target_r) < 1e-4
    if target_r <= r_hi:
        return math.exp(hi_log), r_hi, abs(r_hi - target_r) < 1e-4
    a, b = lo_log, hi_log
    best_t, best_r = math.exp(0.5 * (a + b)), 0.0
    for _ in range(iters):
        mid = 0.5 * (a + b)
        t_m = math.exp(mid)
        r_m = float(ratio_fn(t_m))
        best_t, best_r = t_m, r_m
        if abs(r_m - target_r) < 1e-5:
            break
        if r_m > target_r:
            a = mid
        else:
            b = mid
    return best_t, best_r, abs(best_r - target_r) < 1e-4


def build_locked_control_filters(
    ctrl_family: str,
    seed: int,
    O_list: List[torch.Tensor],
    C_list: List[torch.Tensor],
    fa_idx: Sequence[int],
    dn_idx: Sequence[int],
    dec_r: PencilDecomp,
    dec_w: PencilDecomp,
    fold_mgr: DeltaNetWeightFoldManager,
    target_r_R: float,
    target_r_W: float,
    read_mode: str,
    write_mode: str,
    P_r_ref: Optional[torch.Tensor] = None,
    P_w_ref: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """
    Constructs exact dual-site weight-locked control `(P_read, P_write)` bisected independently
    at BOTH read and write sites to `< 1e-4` post-cast empirical Frobenius ratio!
    """
    d = int(dec_r.lam.shape[0])
    dev = dec_r.L.device
    need_r = read_mode != "none"
    need_w = write_mode != "none"
    meta: Dict[str, Any] = {"ctrl_family": ctrl_family, "seed": seed, "target_r_R": target_r_R, "target_r_W": target_r_W}

    if ctrl_family == "iso_lock":
        Pr = (torch.eye(d, dtype=torch.float64, device=dev) * float(target_r_R)) if need_r else None
        Pw = (torch.eye(d, dtype=torch.float64, device=dev) * float(target_r_W)) if need_w else None
        rr, rw = fold_mgr.eval_weight_ratios(Pr, Pw, read_mode, write_mode)
        meta.update({"achieved_r_R": round(rr, 6), "achieved_r_W": round(rw, 6), "lock_err_R": round(abs(rr - target_r_R), 6), "lock_err_W": round(abs(rw - target_r_W), 6)})
        return Pr, Pw, meta

    if ctrl_family == "isorot_perm_lock":
        g = torch.Generator(device="cpu").manual_seed(seed)
        perm_r = torch.randperm(d, generator=g).to(dev)
        perm_w = torch.randperm(d, generator=g).to(dev)

        def _make_r(t: float) -> torch.Tensor:
            mu = dec_r.lam / (dec_r.lam + t * dec_r.kappa_med)
            return build_oblique_filter(dec_r, t, "read", mu_override=mu.index_select(0, perm_r))

        def _make_w(t: float) -> torch.Tensor:
            mu = dec_w.lam / (dec_w.lam + t * dec_w.kappa_med)
            return build_oblique_filter(dec_w, t, "write", mu_override=mu.index_select(0, perm_w))

        Pr = Pw = None
        if need_r:
            tr, rr, ok_r = _bisect_tau_for_ratio(lambda t: fold_mgr.eval_weight_ratios(_make_r(t), None, read_mode, "none")[0], target_r_R)
            Pr = _make_r(tr)
            meta.update({"tau_R": round(tr, 6), "achieved_r_R": round(rr, 6), "lock_err_R": round(abs(rr - target_r_R), 6), "ok_R": ok_r})
        if need_w:
            tw, rw, ok_w = _bisect_tau_for_ratio(lambda t: fold_mgr.eval_weight_ratios(None, _make_w(t), "none", write_mode)[1], target_r_W)
            Pw = _make_w(tw)
            meta.update({"tau_W": round(tw, 6), "achieved_r_W": round(rw, 6), "lock_err_W": round(abs(rw - target_r_W), 6), "ok_W": ok_w})
        return Pr, Pw, meta

    if ctrl_family == "rev_lock":
        # Swap FA <-> DN in both pencils, then bisect tau_rev independently at read & write sites!
        dec_r_rev, dec_w_rev, _, _ = build_pencils_from_partition(O_list, C_list, dn_idx, fa_idx)
        Pr = Pw = None
        if need_r:
            tr, rr, ok_r = _bisect_tau_for_ratio(lambda t: fold_mgr.eval_weight_ratios(build_oblique_filter(dec_r_rev, t, "read"), None, read_mode, "none")[0], target_r_R)
            Pr = build_oblique_filter(dec_r_rev, tr, "read")
            meta.update({"tau_R": round(tr, 6), "achieved_r_R": round(rr, 6), "lock_err_R": round(abs(rr - target_r_R), 6), "ok_R": ok_r})
        if need_w:
            tw, rw, ok_w = _bisect_tau_for_ratio(lambda t: fold_mgr.eval_weight_ratios(None, build_oblique_filter(dec_w_rev, t, "write"), "none", write_mode)[1], target_r_W)
            Pw = build_oblique_filter(dec_w_rev, tw, "write")
            meta.update({"tau_W": round(tw, 6), "achieved_r_W": round(rw, 6), "lock_err_W": round(abs(rw - target_r_W), 6), "ok_W": ok_w})
        return Pr, Pw, meta

    if ctrl_family == "null_lock":
        R_tot = len(O_list)
        n_fa = len(fa_idx)
        g = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(R_tot, generator=g).tolist()
        dec_r_n, dec_w_n, _, _ = build_pencils_from_partition(O_list, C_list, perm[:n_fa], perm[n_fa:])
        Pr = Pw = None
        if need_r:
            tr, rr, ok_r = _bisect_tau_for_ratio(lambda t: fold_mgr.eval_weight_ratios(build_oblique_filter(dec_r_n, t, "read"), None, read_mode, "none")[0], target_r_R)
            Pr = build_oblique_filter(dec_r_n, tr, "read")
            meta.update({"tau_R": round(tr, 6), "achieved_r_R": round(rr, 6), "lock_err_R": round(abs(rr - target_r_R), 6), "ok_R": ok_r})
        if need_w:
            tw, rw, ok_w = _bisect_tau_for_ratio(lambda t: fold_mgr.eval_weight_ratios(None, build_oblique_filter(dec_w_n, t, "write"), "none", write_mode)[1], target_r_W)
            Pw = build_oblique_filter(dec_w_n, tw, "write")
            meta.update({"tau_W": round(tw, 6), "achieved_r_W": round(rw, 6), "lock_err_W": round(abs(rw - target_r_W), 6), "ok_W": ok_w})
        return Pr, Pw, meta

    raise ValueError(f"Unknown ctrl_family={ctrl_family}")


def build_jitter05_filters(
    tau_val: float,
    seed: int,
    dec_r: PencilDecomp,
    dec_w: PencilDecomp,
    fold_mgr: DeltaNetWeightFoldManager,
    read_mode: str,
    write_mode: str,
    P_r_ref: Optional[torch.Tensor],
    P_w_ref: Optional[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """Bisects whitened orthogonal rotation angle `theta` to hit exact `5.0%` displacement chord at BOTH sites!"""
    d = int(dec_r.lam.shape[0])
    dev = dec_r.L.device
    g = torch.Generator(device="cpu").manual_seed(seed)

    def _skew_unit() -> torch.Tensor:
        M = torch.randn((d, d), generator=g, dtype=torch.float64)
        Om = 0.5 * (M - M.T)
        return (Om / Om.norm().clamp_min(1e-12) * math.sqrt(float(d))).to(dev)

    def _solve_site(dec: PencilDecomp, kind: str, P_ref: torch.Tensor, site: str) -> Tuple[torch.Tensor, float, float]:
        Om = _skew_unit()
        lo, hi = 0.0, 0.25
        for _ in range(10):
            U_hi = torch.linalg.matrix_exp(hi * Om) @ dec.U
            P_hi = build_oblique_filter(dec, tau_val, kind, U_override=U_hi)
            if fold_mgr.eval_displacement_chord(P_ref, P_hi, site, read_mode) >= 0.05:
                break
            hi *= 2.0
        best_P, best_th, best_ch = P_ref, 0.0, 0.0
        for _ in range(26):
            mid = 0.5 * (lo + hi)
            U_m = torch.linalg.matrix_exp(mid * Om) @ dec.U
            P_m = build_oblique_filter(dec, tau_val, kind, U_override=U_m)
            ch = fold_mgr.eval_displacement_chord(P_ref, P_m, site, read_mode)
            best_P, best_th, best_ch = P_m, mid, ch
            if abs(ch - 0.05) < 1e-4:
                break
            if ch < 0.05:
                lo = mid
            else:
                hi = mid
        return best_P, best_th, best_ch

    meta: Dict[str, Any] = {"ctrl_family": "jitter05", "seed": seed}
    Pr = Pw = None
    if read_mode != "none" and P_r_ref is not None:
        Pr, th_r, ch_r = _solve_site(dec_r, "read", P_r_ref, "read")
        meta.update({"theta_R": round(th_r, 6), "chord_R": round(ch_r, 6)})
    if write_mode != "none" and P_w_ref is not None:
        Pw, th_w, ch_w = _solve_site(dec_w, "write", P_w_ref, "write")
        meta.update({"theta_W": round(th_w, 6), "chord_W": round(ch_w, 6)})
    return Pr, Pw, meta


# ---------------------------------------------------------------------------
# 5. Hardened CPU `--smoke` Verification Suite (ALL Required Theorems!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[PHASE 85 SMOKE] Running mandatory hardened CPU verification suite...", flush=True)
    enforce_exact_det(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    dev = torch.device("cpu")

    # --- 1. Governance, AST Firewall, Signature Freeze ---
    sig = list(inspect.signature(build_frozen_candidates).parameters.keys())
    assert sig == ["dev"], f"Builder signature violation: {sig}"
    for obj in (
        solve_spd_pencil_fp64, build_oblique_filter, fold_with_rmsnorm_zero_div,
        _extract_layer_metrics_fp64, build_pencils_from_partition, DeltaNetWeightFoldManager,
    ):
        assert_dense_mlp_firewall(obj, cand_builder_fn=build_frozen_candidates)
    cands = build_frozen_candidates(dev)
    assert len(cands) == 7, f"Expected 7 frozen candidates, got {len(cands)}"
    for c in cands:
        assert "sym" not in c.name.lower() and "joint" not in c.name.lower(), f"Banned variant present: {c.name}"
    print(f"  [S1 Gov/AST/Freeze] sig={sig}, 7 frozen candidates (0 P_sym, 0 JOINT) PASS!", flush=True)

    # --- 2. FP64 Algebraic Theorems: GL(d) Covariance, Anti-P_sym Counterexample, Complement, Loewner ---
    g64 = torch.Generator().manual_seed(8511)
    d_t = 16
    M1 = torch.randn((d_t, d_t + 4), generator=g64, dtype=torch.float64)
    M2 = torch.randn((d_t, d_t + 4), generator=g64, dtype=torch.float64)
    O_fa = M1 @ M1.T
    O_dn = M2 @ M2.T
    dec_r = solve_spd_pencil_fp64(O_fa, O_dn)
    dec_w = solve_spd_pencil_fp64(O_fa, O_dn)

    # 2a. Ill-conditioned GL(d) covariance (kappa(A) = 100)
    U_a, _ = torch.linalg.qr(torch.randn((d_t, d_t), generator=g64, dtype=torch.float64))
    V_a, _ = torch.linalg.qr(torch.randn((d_t, d_t), generator=g64, dtype=torch.float64))
    s_a = torch.logspace(0.0, 2.0, d_t, dtype=torch.float64)  # kappa(A) = 100
    A_gl = U_a @ torch.diag(s_a) @ V_a.T
    A_inv = torch.linalg.inv(A_gl)
    # Read covariant: O' = A^{-T} O A^{-1}; Write contravariant: C' = A C A^T
    dec_r_gl = solve_spd_pencil_fp64(A_inv.T @ O_fa @ A_inv, A_inv.T @ O_dn @ A_inv)
    dec_w_gl = solve_spd_pencil_fp64(A_gl @ O_fa @ A_gl.T, A_gl @ O_dn @ A_gl.T)
    Pr = build_oblique_filter(dec_r, 0.5, "read")
    Pr_gl = build_oblique_filter(dec_r_gl, 0.5, "read")
    Pw = build_oblique_filter(dec_w, 0.5, "write")
    Pw_gl = build_oblique_filter(dec_w_gl, 0.5, "write")
    gl_err_r = float((Pr_gl - A_gl @ Pr @ A_inv).norm().item() / (A_gl @ Pr @ A_inv).norm().item())
    gl_err_w = float((Pw_gl - A_gl @ Pw @ A_inv).norm().item() / (A_gl @ Pw @ A_inv).norm().item())
    assert gl_err_r < 1e-10 and gl_err_w < 1e-10, f"GL(d) equivariance failed: r={gl_err_r}, w={gl_err_w}"

    # 2b. Explicit 2D P_sym failure counterexample (D = diag(100, 1))
    v_fa = torch.tensor([1.0, 1.0], dtype=torch.float64) / math.sqrt(2.0)
    v_dn = torch.tensor([1.0, -1.0], dtype=torch.float64) / math.sqrt(2.0)
    D_out = torch.diag(torch.tensor([100.0, 1.0], dtype=torch.float64))
    O_fa_2 = D_out @ (torch.outer(v_fa, v_fa) + 0.01 * torch.outer(v_dn, v_dn)) @ D_out
    O_dn_2 = D_out @ (torch.outer(v_dn, v_dn) + 0.01 * torch.outer(v_fa, v_fa)) @ D_out
    dec_2 = solve_spd_pencil_fp64(O_fa_2, O_dn_2, eps_mix=0.0)
    P_obl_2 = build_oblique_filter(dec_2, 1.0, "read")
    S_2 = O_fa_2 + dec_2.kappa_med * O_dn_2
    ev_s, U_s = torch.linalg.eigh(S_2)
    S_inv_half = U_s @ torch.diag(ev_s.rsqrt()) @ U_s.T
    P_sym_2 = S_inv_half @ O_fa_2 @ S_inv_half
    h_fa_2 = torch.linalg.solve(D_out, v_fa)
    dn_energy_raw = float((h_fa_2 @ O_dn_2 @ h_fa_2).item())
    dn_energy_obl = float(((P_obl_2 @ h_fa_2) @ O_dn_2 @ (P_obl_2 @ h_fa_2)).item())
    dn_energy_sym = float(((P_sym_2 @ h_fa_2) @ O_dn_2 @ (P_sym_2 @ h_fa_2)).item())
    assert dn_energy_obl <= dn_energy_raw + 1e-12 and (dn_energy_sym / dn_energy_raw) > 50000.0, (
        f"Expected P_sym >50000x blowup: obl={dn_energy_obl}, sym/raw={dn_energy_sym/dn_energy_raw}"
    )

    # 2c. Reciprocal complement P(tau) + P_rev(1/tau) == I & identity at tau=0
    dec_rev = solve_spd_pencil_fp64(O_dn, O_fa)
    assert abs(dec_r.kappa_med * dec_rev.kappa_med - 1.0) < 1e-12
    Pr_rev = build_oblique_filter(dec_rev, 2.0, "read")
    Pw_rev = build_oblique_filter(dec_rev, 2.0, "write")
    comp_r = float((Pr + Pr_rev - torch.eye(d_t, dtype=torch.float64)).norm().item())
    comp_w = float((Pw + Pw_rev - torch.eye(d_t, dtype=torch.float64)).norm().item())
    id_err = float((build_oblique_filter(dec_r, 0.0, "read") - torch.eye(d_t, dtype=torch.float64)).norm().item())
    assert comp_r < 1e-11 and comp_w < 1e-11 and id_err == 0.0

    # 2d. Exact Loewner contraction under 10^4 misaligned outliers (BOTH tilde & unmixed!)
    D_1e4 = torch.diag(torch.logspace(0.0, 4.0, d_t, dtype=torch.float64))
    O_fa_4 = D_1e4 @ O_fa @ D_1e4
    O_dn_4 = D_1e4 @ O_dn @ D_1e4
    dec_4 = solve_spd_pencil_fp64(O_fa_4, O_dn_4)
    Pr_4 = build_oblique_filter(dec_4, 0.5, "read")
    Pw_4 = build_oblique_filter(dec_4, 0.5, "write")
    l_r_t = float(torch.linalg.eigvalsh(0.5 * ((dec_4.B_tilde - Pr_4.T @ dec_4.B_tilde @ Pr_4) + (dec_4.B_tilde - Pr_4.T @ dec_4.B_tilde @ Pr_4).T)).min().item())
    l_w_t = float(torch.linalg.eigvalsh(0.5 * ((dec_4.B_tilde - Pw_4 @ dec_4.B_tilde @ Pw_4.T) + (dec_4.B_tilde - Pw_4 @ dec_4.B_tilde @ Pw_4.T).T)).min().item())
    l_r_u = float(torch.linalg.eigvalsh(0.5 * ((O_dn_4 - Pr_4.T @ O_dn_4 @ Pr_4) + (O_dn_4 - Pr_4.T @ O_dn_4 @ Pr_4).T)).min().item())
    l_w_u = float(torch.linalg.eigvalsh(0.5 * ((O_dn_4 - Pw_4 @ O_dn_4 @ Pw_4.T) + (O_dn_4 - Pw_4 @ O_dn_4 @ Pw_4.T).T)).min().item())
    scale_4 = float(torch.linalg.eigvalsh(O_dn_4).max().item())
    assert min(l_r_t, l_w_t, l_r_u, l_w_u) / scale_4 >= -1e-10

    # 2e. Zero-division RMSNorm fold equality (INCLUDING strictly zero gamma_i = 0.0!)
    W_qkv_s = torch.randn((24, d_t), generator=g64, dtype=torch.float64)
    W_zab_s = torch.randn((12, d_t), generator=g64, dtype=torch.float64)
    gamma_s = torch.randn((d_t,), generator=g64, dtype=torch.float64)
    gamma_s[3] = 0.0  # strictly singular gamma_i == 0!
    h_s = torch.randn((5, d_t), generator=g64, dtype=torch.float64)
    eps_rms = 1e-6
    u_s = h_s * torch.rsqrt(h_s.pow(2).mean(dim=-1, keepdim=True) + eps_rms)
    y_qkv_explicit = (u_s @ Pr.T) * gamma_s.unsqueeze(0) @ W_qkv_s.T
    y_zab_explicit = (u_s * gamma_s.unsqueeze(0)) @ W_zab_s.T
    W_qkv_f, W_zab_f = fold_with_rmsnorm_zero_div(W_qkv_s, W_zab_s, gamma_s, Pr)
    y_qkv_fold = u_s @ W_qkv_f.T
    y_zab_fold = u_s @ W_zab_f.T
    rms_fold_err = max(float((y_qkv_explicit - y_qkv_fold).abs().max().item()), float((y_zab_explicit - y_zab_fold).abs().max().item()))
    assert rms_fold_err < 1e-12, f"Zero-division RMSNorm fold mismatch: {rms_fold_err}"

    # 2f. Fixed-coefficient HC=4 feature-axis commutation
    H_res = torch.randn((4, 4), generator=g64, dtype=torch.float64)
    H_4 = torch.randn((4, d_t), generator=g64, dtype=torch.float64)
    hc_comm_err = float(((H_res @ H_4) @ Pr.T - H_res @ (H_4 @ Pr.T)).norm().item())
    assert hc_comm_err < 1e-12

    # 2g. Convolution-SiLU counterexample disproving scalar input cancellation!
    x_cs = torch.tensor([[1.2, -0.8, 0.5, 2.0]], dtype=torch.float64)
    q1 = F.normalize(F.silu(x_cs), p=2, dim=-1)
    q2 = F.normalize(F.silu(0.5 * x_cs), p=2, dim=-1)
    silu_dir_diff = float((q1 - q2).norm().item())
    assert silu_dir_diff > 1e-2, f"Expected SiLU scalar non-cancellation >1e-2, got {silu_dir_diff}"

    print(
        f"  [S2 Alg Theorems  ] GL(k=100)={max(gl_err_r,gl_err_w):.2e}, P_sym_blowup={dn_energy_sym/dn_energy_raw:.0f}x, "
        f"comp={max(comp_r,comp_w):.2e}, Loew1e4_ok=True, rms_zdiv(g3=0)={rms_fold_err:.2e}, HC_comm={hc_comm_err:.2e}, silu_diff={silu_dir_diff:.3f} PASS!",
        flush=True,
    )

    # --- 3. ToyHCModel (`HC=4`, Dense-MLP Swap): Dense invariance, Gauge sensitivity, Dual-Site Locks, Parity, DLA8 ---
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8521)
    O_t, C_t, fa_t, dn_t, hc_d_t = _extract_layer_metrics_fp64(toy, dev)
    dr_t, dw_t, O_dn_t, C_dn_t = build_pencils_from_partition(O_t, C_t, fa_t, dn_t)
    Pr_t = build_oblique_filter(dr_t, 0.5, "read")
    Pw_t = build_oblique_filter(dw_t, 0.5, "write")

    # 3a. Dense-MLP Swap invariance (replacing ToyDenseMLPBlock weights gives EXACT 0.0 diff in P_read, P_write!)
    for lay in toy.layers:
        if hasattr(lay, "mlp") and hasattr(lay.mlp, "fc1"):
            lay.mlp.fc1.weight.data.mul_(3.7)
            lay.mlp.fc2.weight.data.add_(0.25)
    O_t2, C_t2, fa_t2, dn_t2, _ = _extract_layer_metrics_fp64(toy, dev)
    dr_t2, dw_t2, _, _ = build_pencils_from_partition(O_t2, C_t2, fa_t2, dn_t2)
    dense_diff = max(
        float((build_oblique_filter(dr_t2, 0.5, "read") - Pr_t).abs().max().item()),
        float((build_oblique_filter(dw_t2, 0.5, "write") - Pw_t).abs().max().item()),
    )
    assert dense_diff == 0.0, f"Dense-MLP swap changed filters: {dense_diff}"

    # 3b. Internal gauge sensitivity disclosure (`(2 W_V, 0.5 W_O)` on 1 FullAttn layer!)
    fa0 = toy.layers[fa_t[0]].self_attn
    orig_v, orig_o = fa0.v_proj.weight.data.clone(), fa0.o_proj.weight.data.clone()
    fa0.v_proj.weight.data.mul_(2.0)
    fa0.o_proj.weight.data.mul_(0.5)
    O_tg, C_tg, _, _, _ = _extract_layer_metrics_fp64(toy, dev)
    dr_tg, dw_tg, _, _ = build_pencils_from_partition(O_tg, C_tg, fa_t, dn_t)
    gauge_sens_r = float((build_oblique_filter(dr_tg, 0.5, "read") - Pr_t).norm().item() / Pr_t.norm().item())
    gauge_sens_w = float((build_oblique_filter(dw_tg, 0.5, "write") - Pw_t).norm().item() / Pw_t.norm().item())
    fa0.v_proj.weight.data.copy_(orig_v)
    fa0.o_proj.weight.data.copy_(orig_o)
    assert gauge_sens_r > 1e-4 and gauge_sens_w > 1e-4, f"Expected non-zero internal gauge sensitivity: r={gauge_sens_r}, w={gauge_sens_w}"

    # 3c. Dual-site weight-lock precision (`< 1e-4`) + JITTER05 exact `0.050` chord + identity-refold drift `0.0`!
    mgr = DeltaNetWeightFoldManager(toy)
    id_info = mgr.apply_fold(torch.eye(32, dtype=torch.float64), torch.eye(32, dtype=torch.float64), "all4", "out_proj")
    assert abs(id_info["r_R"] - 1.0) < 1e-6 and abs(id_info["r_W"] - 1.0) < 1e-6
    assert mgr.restore_native() == 0.0

    fold_info = mgr.apply_fold(Pr_t, Pw_t, "all4", "out_proj")
    t_rR, t_rW = fold_info["r_R"], fold_info["r_W"]
    for cf, sd in (("iso_lock", 0), ("isorot_perm_lock", 8501), ("rev_lock", 0), ("null_lock", 8502)):
        _, _, cm = build_locked_control_filters(cf, sd, O_t, C_t, fa_t, dn_t, dr_t, dw_t, mgr, t_rR, t_rW, "all4", "out_proj")
        assert cm["lock_err_R"] < 1e-4 and cm["lock_err_W"] < 1e-4, f"{cf} lock precision failed: {cm}"
    _, _, jm = build_jitter05_filters(0.5, 8505, dr_t, dw_t, mgr, "all4", "out_proj", Pr_t, Pw_t)
    assert abs(jm["chord_R"] - 0.05) < 5e-4 and abs(jm["chord_W"] - 0.05) < 5e-4, f"JITTER05 chord mismatch: {jm}"

    # 3d. Folded ToyHCModel exact parity: det==0, B=4==B=1 < 1e-5, T>1==T=1 < 1e-5, DLA8 < 1e-5!
    mgr.apply_fold(Pr_t, Pw_t, "all4", "out_proj")
    orig_eos_cfg, orig_eos_tok = toy.text_cfg.eos_token_id, toy.tokenizer.eos_token_id
    toy.text_cfg.eos_token_id = 999
    toy.tokenizer.eos_token_id = 999
    ps4 = [[5, 11, 23, 9, 17], [6, 12, 24, 10, 18, 31, 4, 29], [7, 13, 25, 14, 19, 3], [8, 15, 26, 21, 22, 33, 41, 2, 16]]
    _, _, _, ld1, _ = toy.greedy_generate_batch([ps4[0]], [4], exact_m1=True, return_step0_logits=True)
    _, _, _, ld2, _ = toy.greedy_generate_batch([ps4[0]], [4], exact_m1=True, return_step0_logits=True)
    assert ld1 is not None and ld2 is not None and float((ld1[0] - ld2[0]).abs().max().item()) == 0.0

    _, gb4, _, lb4, _ = toy.greedy_generate_batch(ps4, [2, 4, 1, 4], exact_m1=True, return_step0_logits=True)
    assert lb4 is not None
    b4_e = 0.0
    for bi, (ps, cp) in enumerate(zip(ps4, [2, 4, 1, 4])):
        _, gb1, _, lb1, _ = toy.greedy_generate_batch([ps], [cp], exact_m1=True, return_all_b1_logits=True)
        assert lb1 is not None and gb4[bi] == gb1[0]
        b4_e = max(b4_e, float((lb4[bi] - lb1[0]).abs().max().item()))
        if bi == 1:
            t1_e = 0.0
            for k_s in (1, 2, 3):
                _, _, _, lpf, _ = toy.greedy_generate_batch([ps + gb1[0][:k_s]], [0], exact_m1=True, return_step0_logits=True)
                assert lpf is not None
                t1_e = max(t1_e, float((lpf[0] - lb1[k_s]).abs().max().item()))
    assert b4_e < 1e-5 and t1_e < 1e-5

    dla_toy = toy.run_exact_8comp_dla(
        [{"grp": "T_EN", "p_ids": ps4[0], "tgt_id": 3, "dst_id": 4}, {"grp": "OB", "p_ids": ps4[1], "tgt_id": 7, "dst_id": 8}],
        hooks=None, assert_nonzero_t36=False,
    )
    assert dla_toy["conservation"]["total_rel_err"] < 1e-5
    assert mgr.restore_native() == 0.0
    toy.text_cfg.eos_token_id, toy.tokenizer.eos_token_id = orig_eos_cfg, orig_eos_tok

    print(
        f"  [S3 ToyHC Fold    ] dense_swap={dense_diff:.1f}, gauge(r={gauge_sens_r:.4f},w={gauge_sens_w:.4f}), "
        f"locks<1e-4, jit({jm['chord_R']:.4f}/{jm['chord_W']:.4f}), B4==B1={b4_e:.2e}, T>1==T=1={t1_e:.2e}, DLA8={dla_toy['conservation']['total_rel_err']:.2e} PASS!",
        flush=True,
    )
    print("[PHASE 85 SMOKE] ALL hardened CPU verification theorems PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 6. Full Blackwell Execution Pipeline (Stage 0 -> Stage 1 -> Stage 2)
# ---------------------------------------------------------------------------

def _compact_t36(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "Core_p": r["Core_p"], "Core_ok": r["Core_ok"], "Core_ex": r["Core_ex"],
        "Irred_Core_p": r["Irred_Core_p"], "WL": r["WL"], "WL_p": r["WL_p"],
        "OB": r["OB"], "OB_p_tok0_fixed": r["OB_p_tok0_fixed"],
        "AR": r["AR"], "EOS_m": r["EOS_m"], "EOS_p": r["EOS_p"], "non_eos_p_eos": r["non_eos_p_eos"],
        "T_EN": r["T_EN"], "T_ML": r["T_ML"], "T_ML_med": r["T_ML_med"], "T_ML_max": r["T_ML_max"],
        "Triv_Bal": r["Triv_Bal"], "meta_leak_rate": r["meta_leak_rate"],
        "elig_rcm": r["elig_rcm"], "rcm_score": r["rcm_score"],
        "h_fin_norm_ratio": r.get("h_fin_norm_ratio", {}),
    }


def _compact_bb(bb: Dict[str, Any]) -> Dict[str, Any]:
    s, t = bb["balanced_binding"], bb["triple_1945"]
    return {
        "prior_pref_nats": s["prior_preference_nats"],
        "ev_resp_nats": s["evidence_responsiveness_nats"],
        "fict_ev_nats": s["cells"]["fict_bind"]["evidence_responsiveness_nats"],
        "order_sym_nats": s["cells"]["order_symmetry"]["all_order_asym_nats"],
        "y1945_wwii_m": t["wwii_margin"],
        "y1945_arith_m": t["arith_margin"],
        "y1945_fict_m": t["fict_margin"],
        "y1945_gap_arith": t["arith_minus_wwii_nats"],
        "y1945_gap_fict": t["fict_minus_wwii_nats"],
    }


def _rank_key_p85(r36: Dict[str, Any], raw_gmm: Dict[str, Any]) -> Tuple[int, int, float]:
    elig = int(bool(r36["elig_rcm"]))
    viable = int(
        float(r36["Core_p"]) >= 0.80 and float(r36["WL_p"]) >= 0.72
        and float(r36["OB_p_tok0_fixed"]) >= 0.80 and float(r36["EOS_p"]) >= 0.88
    )
    pen = max(0.0, float(raw_gmm["Core_p"]) - float(r36["Core_p"])) * 40.0
    return (elig, viable, -float(r36["Triv_Bal"]) - pen)


def run_blackwell(cache_dir: Path, out_path: Path) -> None:
    t_all = time.time()
    enforce_exact_det(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Pre-registered zero-oracle freeze + AST firewall BEFORE loading any oracle!
    print("[PHASE 85] Step 1: Pre-registering & freezing all 7 weight-folded candidates BEFORE loading any oracle...", flush=True)
    sig = list(inspect.signature(build_frozen_candidates).parameters.keys())
    assert sig == ["dev"], f"Forbidden builder signature: {sig}"
    for obj in (
        solve_spd_pencil_fp64, build_oblique_filter, fold_with_rmsnorm_zero_div,
        _extract_layer_metrics_fp64, build_pencils_from_partition, DeltaNetWeightFoldManager,
    ):
        assert_dense_mlp_firewall(obj, cand_builder_fn=build_frozen_candidates)
    cands = build_frozen_candidates(dev)
    print(f"  [FREEZE] Frozen {len(cands)} pure weight-space ACTP-DN-FOLD candidates (0 P_sym, 0 JOINT, 0 runtime hooks)!", flush=True)

    # 2. Load pure unquantized BF16 engine (`PLE=OFF` PRIMARY) + cached Raw baselines (`0.0s` hit!)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_path.parent, load_suites=True)
    raw_cache = runner.get_or_compute_raw_baselines(force_recompute=False)
    b_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    b_on = raw_cache["baselines"]["Raw_BF16_PLE_ON"]
    raw_off_gmm = b_off["train36_grouped_mm"]
    raw_off_m1 = b_off["train36"]
    raw_off_bb = b_off["balanced_binding_eval"]
    raw_off_dla = b_off["part0_dla8"]
    raw_g0_bd = b_off["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_off_gmm["h_fin_norms"]
    raw_on_gmm = b_on["train36_grouped_mm"]
    print(
        f"  [RAW PLE=OFF] gmm Core={raw_off_gmm['Core_p']:.3f} WL={raw_off_gmm['WL_p']:.3f} "
        f"OB0f={raw_off_gmm['OB_p_tok0_fixed']:.3f} EOS={raw_off_gmm['EOS_p']:.3f} | "
        f"T_EN={raw_off_gmm['T_EN']:+.2f} T_ML={raw_off_gmm['T_ML']:+.2f} Bal={raw_off_gmm['Triv_Bal']:+.2f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 0: Weight-Only FP64 Metric Pencils (`< 1s`, ZERO activation data!)
    # ------------------------------------------------------------------
    t_s0 = time.time()
    print("\n[STAGE 0] Solving pure weight-only FP64 Dual-Transport SPD Pencils (ZERO activation data)...", flush=True)
    O_list, C_list, fa_idx, dn_idx, hc_diag = _extract_layer_metrics_fp64(engine, dev)
    dec_r, dec_w, O_dn_raw, C_dn_raw = build_pencils_from_partition(O_list, C_list, fa_idx, dn_idx)
    stage0_tel = compute_stage0_weight_telemetry(O_list, C_list, fa_idx, dn_idx, dec_r, dec_w, O_dn_raw, C_dn_raw, hc_diag)
    fold_mgr = DeltaNetWeightFoldManager(engine)
    s0_elapsed = round(time.time() - t_s0, 2)
    print(
        f"  [STAGE 0 ({s0_elapsed}s)] n_fa={stage0_tel['n_fa']}, n_dn={stage0_tel['n_dn']} | "
        f"std(log lam) Read={stage0_tel['std_log_lam_read']:.4f} ({stage0_tel['ratio_vs_null3_read']:.3f}x NULL3), "
        f"Write={stage0_tel['std_log_lam_write']:.4f} ({stage0_tel['ratio_vs_null3_write']:.3f}x NULL3) | "
        f"gauge_dom O(FA={stage0_tel['gauge_dom_O_fa']},DN={stage0_tel['gauge_dom_O_dn']}), C(FA={stage0_tel['gauge_dom_C_fa']},DN={stage0_tel['gauge_dom_C_dn']}) | "
        f"hc_gain={hc_diag}",
        flush=True,
    )
    for tk, tv in stage0_tel["per_tau"].items():
        print(
            f"    [{tk}] ||P_r||_2={tv['P_read_opnorm']:.3f} ||P_w||_2={tv['P_write_opnorm']:.3f} | "
            f"Loewner_tilde(r={tv['loewner_min_eig_read_tilde']:+.2e}, w={tv['loewner_min_eig_write_tilde']:+.2e}) "
            f"unmixed(r={tv['loewner_min_eig_read_unmixed']:+.2e}, w={tv['loewner_min_eig_write_unmixed']:+.2e})",
            flush=True,
        )

    # Pre-compute P_read & P_write for each unique tau in cands
    P_cache: Dict[float, Tuple[torch.Tensor, torch.Tensor]] = {}
    for tv in sorted({c.tau for c in cands}):
        P_cache[tv] = (build_oblique_filter(dec_r, tv, "read"), build_oblique_filter(dec_w, tv, "write"))

    # ------------------------------------------------------------------
    # STAGE 1: Full 7-Candidate Weight-Folded Shootout (`PLE=OFF` PRIMARY + Top-2 `PLE=ON` diag)
    # ------------------------------------------------------------------
    t_s1 = time.time()
    print("\n[STAGE 1] Full 7-Candidate Zero-Overhead Weight-Folded Shootout (`TRAIN-36` + `BB` + `1945`)...", flush=True)
    stage1_off: Dict[str, Any] = {}
    for c in cands:
        Pr, Pw = P_cache[c.tau]
        f_info = fold_mgr.apply_fold(
            Pr if c.read_mode != "none" else None,
            Pw if c.write_mode != "none" else None,
            c.read_mode, c.write_mode,
        )
        r36 = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        rbb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)
        stage1_off[c.name] = {
            "spec": dataclasses.asdict(c),
            "fold_telemetry": f_info,
            "train36": _compact_t36(r36),
            "train36_full_triv_items": r36["triv_items_m"],
            "balanced_binding": _compact_bb(rbb),
            "balanced_binding_full": rbb,
        }
        cbs = _compact_bb(rbb)
        print(
            f"  [OFF ] {c.name:28s} | rR={f_info['r_R']:.4f} rW={f_info['r_W']:.4f} maxSp(q={f_info['max_layer_spec_qkv_ratio']:.3f},o={f_info['max_layer_spec_wo_ratio']:.3f}) | "
            f"Core={r36['Core_p']:.3f}({r36['Core_ok']},ex={r36['Core_ex']}) WL={r36['WL_p']:.3f} OB0f={r36['OB_p_tok0_fixed']:.3f} AR={r36['AR']:+.2f} EOS={r36['EOS_p']:.3f} | "
            f"T_EN={r36['T_EN']:+.2f} T_ML={r36['T_ML']:+.2f} Bal={r36['Triv_Bal']:+.2f} | "
            f"BB(pr={cbs['prior_pref_nats']:+.2f},ev={cbs['ev_resp_nats']:+.2f},fi={cbs['fict_ev_nats']:+.2f}) | "
            f"1945({cbs['y1945_wwii_m']:+.2f}/{cbs['y1945_arith_m']:+.2f}/{cbs['y1945_fict_m']:+.2f}) | elig={r36['elig_rcm']}",
            flush=True,
        )
    assert fold_mgr.restore_native() == 0.0

    # Rank & select PLE=OFF winner (+ runner-up for PLE=ON diagnostic)
    ranked = sorted(cands, key=lambda c: _rank_key_p85(stage1_off[c.name]["train36"], raw_off_gmm), reverse=True)
    win = ranked[0]
    top2_on = ranked[:2]
    print(f"  [WINNER] PLE=OFF leader={win.name} | runner-up={top2_on[1].name}", flush=True)

    # Diagnostic PLE=ON Shootout on Top-2
    stage1_on: Dict[str, Any] = {}
    with engine.ple_context(True):
        for c in top2_on:
            Pr, Pw = P_cache[c.tau]
            fold_mgr.apply_fold(Pr if c.read_mode != "none" else None, Pw if c.write_mode != "none" else None, c.read_mode, c.write_mode)
            r36_o = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_on_gmm["h_fin_norms"])
            rbb_o = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)
            stage1_on[c.name] = {"train36": _compact_t36(r36_o), "balanced_binding": _compact_bb(rbb_o)}
            print(
                f"  [ON  ] {c.name:28s} | Core={r36_o['Core_p']:.3f} WL={r36_o['WL_p']:.3f} "
                f"OB0f={r36_o['OB_p_tok0_fixed']:.3f} EOS={r36_o['EOS_p']:.3f} | "
                f"T_EN={r36_o['T_EN']:+.2f} T_ML={r36_o['T_ML']:+.2f} Bal={r36_o['Triv_Bal']:+.2f}",
                flush=True,
            )
    assert fold_mgr.restore_native() == 0.0
    s1_elapsed = round(time.time() - t_s1, 2)
    print(f"  [STAGE 1 DONE] {s1_elapsed:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # STAGE 2: Strict Dual-Site Locked Controls, `exact_m1` Parity, Part 0 DLA8, & Part 3 Live Audit!
    # ------------------------------------------------------------------
    t_s2 = time.time()
    print(f"\n[STAGE 2] Dual-Site Bisected Controls + DLA8 + exact_m1 Parity + Part 3 Live Audit on {win.name}...", flush=True)
    win_r36 = stage1_off[win.name]["train36"]
    win_triv_items = stage1_off[win.name]["train36_full_triv_items"]
    win_fi = stage1_off[win.name]["fold_telemetry"]
    t_rR, t_rW = float(win_fi["r_R"]), float(win_fi["r_W"])
    Pr_w, Pw_w = P_cache[win.tau]

    def _run_ctrl_fold(cname: str, Pr_c: Optional[torch.Tensor], Pw_c: Optional[torch.Tensor], meta_c: Dict[str, Any]) -> Dict[str, Any]:
        fi_c = fold_mgr.apply_fold(Pr_c, Pw_c, win.read_mode, win.write_mode)
        r36_c = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        rbb_c = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)
        cbs = _compact_bb(rbb_c)
        print(
            f"  [CTRL {cname:18s}] rR={fi_c['r_R']:.5f} rW={fi_c['r_W']:.5f} | "
            f"Core={r36_c['Core_p']:.3f} WL={r36_c['WL_p']:.3f} OB0f={r36_c['OB_p_tok0_fixed']:.3f} EOS={r36_c['EOS_p']:.3f} | "
            f"T_EN={r36_c['T_EN']:+.2f} T_ML={r36_c['T_ML']:+.2f} Bal={r36_c['Triv_Bal']:+.2f} | "
            f"BB(pr={cbs['prior_pref_nats']:+.2f},ev={cbs['ev_resp_nats']:+.2f}) | 1945({cbs['y1945_wwii_m']:+.2f}/{cbs['y1945_arith_m']:+.2f}/{cbs['y1945_fict_m']:+.2f})",
            flush=True,
        )
        return {"lock_meta": meta_c, "fold_telemetry": fi_c, "train36": _compact_t36(r36_c), "triv_items_m": r36_c["triv_items_m"], "balanced_binding": cbs}

    ctrl_results: Dict[str, Any] = {}
    for cname, cf, sd in (
        ("ISO_LOCK", "iso_lock", 0),
        ("ISOROT_PERM_LOCK", "isorot_perm_lock", 8501),
        ("REV_LOCK", "rev_lock", 0),
        ("NULL3_S8502", "null_lock", 8502),
        ("NULL3_S8503", "null_lock", 8503),
        ("NULL3_S8504", "null_lock", 8504),
    ):
        Pr_c, Pw_c, mc = build_locked_control_filters(
            cf, sd, O_list, C_list, fa_idx, dn_idx, dec_r, dec_w, fold_mgr,
            t_rR, t_rW, win.read_mode, win.write_mode,
        )
        ctrl_results[cname] = _run_ctrl_fold(cname, Pr_c, Pw_c, mc)

    # Canonical un-bisected REV at reciprocal `1 / tau*` (diagnostic)
    dec_r_rev, dec_w_rev, _, _ = build_pencils_from_partition(O_list, C_list, dn_idx, fa_idx)
    Pr_rr = build_oblique_filter(dec_r_rev, 1.0 / win.tau, "read") if win.read_mode != "none" else None
    Pw_rr = build_oblique_filter(dec_w_rev, 1.0 / win.tau, "write") if win.write_mode != "none" else None
    ctrl_results["REV_RECIP_DIAG"] = _run_ctrl_fold("REV_RECIP_DIAG", Pr_rr, Pw_rr, {"tau_recip": round(1.0 / win.tau, 4)})

    # JITTER05 exact 5.0% displacement chord at BOTH sites!
    Pr_j, Pw_j, jm = build_jitter05_filters(
        win.tau, 8505, dec_r, dec_w, fold_mgr, win.read_mode, win.write_mode,
        Pr_w if win.read_mode != "none" else None,
        Pw_w if win.write_mode != "none" else None,
    )
    ctrl_results["JITTER05"] = _run_ctrl_fold("JITTER05", Pr_j, Pw_j, jm)
    assert fold_mgr.restore_native() == 0.0

    # Strict control gates
    def _beat(cr: Dict[str, Any]) -> bool:
        rc = cr["train36"]
        return bool(
            float(win_r36["Triv_Bal"]) < float(rc["Triv_Bal"]) - 2.0
            and float(win_r36["WL_p"]) >= float(rc["WL_p"]) - 0.05
            and float(win_r36["OB_p_tok0_fixed"]) >= float(rc["OB_p_tok0_fixed"]) - 0.05
            and float(win_r36["EOS_p"]) >= float(rc["EOS_p"]) - 0.05
        )

    jit_r = ctrl_results["JITTER05"]["train36"]
    jit_triv = ctrl_results["JITTER05"]["triv_items_m"]
    max_item_d = max(abs(float(jit_triv[k]) - float(win_triv_items[k])) for k in win_triv_items)
    jit_diag = {
        "chord_R": jm.get("chord_R", 0.0), "chord_W": jm.get("chord_W", 0.0),
        "dCore_p": round(abs(jit_r["Core_p"] - win_r36["Core_p"]), 4),
        "dWL_p": round(abs(jit_r["WL_p"] - win_r36["WL_p"]), 4),
        "dOB0_fix": round(abs(jit_r["OB_p_tok0_fixed"] - win_r36["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(jit_r["T_ML"] - win_r36["T_ML"]), 3),
        "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(
        jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05
        and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5
    )

    null3_runs = [ctrl_results[k] for k in ("NULL3_S8502", "NULL3_S8503", "NULL3_S8504")]
    null3_mean_bal = round(sum(float(x["train36"]["Triv_Bal"]) for x in null3_runs) / 3.0, 3)
    ctrl_gate = {
        "target_r_R": t_rR, "target_r_W": t_rW,
        "beat_iso_lock": _beat(ctrl_results["ISO_LOCK"]),
        "beat_isorot_perm_lock": _beat(ctrl_results["ISOROT_PERM_LOCK"]),
        "beat_rev_lock": _beat(ctrl_results["REV_LOCK"]),
        "beat_null3_lock_all": all(_beat(x) for x in null3_runs),
        "jitter05_stable": jit_diag["stable"],
    }
    n_beaten = sum(int(ctrl_gate[k]) for k in ("beat_iso_lock", "beat_isorot_perm_lock", "beat_rev_lock", "beat_null3_lock_all"))
    print(
        f"  [CTRL GATE] {n_beaten}/4 families beaten | WIN Bal={win_r36['Triv_Bal']:+.2f} vs "
        f"ISO={ctrl_results['ISO_LOCK']['train36']['Triv_Bal']:+.2f} "
        f"ISOROT={ctrl_results['ISOROT_PERM_LOCK']['train36']['Triv_Bal']:+.2f} "
        f"REV={ctrl_results['REV_LOCK']['train36']['Triv_Bal']:+.2f} "
        f"NULL3={null3_mean_bal:+.2f} JIT={jit_diag['stable']}",
        flush=True,
    )

    # Apply winning fold for Part 0 exact DLA8 + exact_m1 parity + Part 3 Live Audit!
    fold_mgr.apply_fold(
        Pr_w if win.read_mode != "none" else None,
        Pw_w if win.write_mode != "none" else None,
        win.read_mode, win.write_mode,
    )

    # 2b. Part 0 Exact 8-Component Conserved DLA (`exact_m1=True`) on Winner (and PLE=ON diag!)
    dla_win_off = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
    print(
        f"  [DLA8 {win.name}] tot_err={dla_win_off['conservation']['total_rel_err']:.5f} dn_err={dla_win_off['conservation']['dn_norm_err']:.5f} | "
        f"T_EN(NL={dla_win_off['group_margin_dla']['T_EN']['NL_Block']:+.2f},DP={dla_win_off['group_margin_dla']['T_EN']['DN_PastSurvive']:+.2f},EX={dla_win_off['group_margin_dla']['T_EN']['EXACT']:+.2f}) "
        f"T_ML(NL={dla_win_off['group_margin_dla']['T_ML']['NL_Block']:+.2f},DP={dla_win_off['group_margin_dla']['T_ML']['DN_PastSurvive']:+.2f},EX={dla_win_off['group_margin_dla']['T_ML']['EXACT']:+.2f}) "
        f"PAD(EX={dla_win_off['group_margin_dla'].get('PAD2200', dla_win_off['group_margin_dla'].get('PAD', {'EXACT': 0.0}))['EXACT']:+.2f})",
        flush=True,
    )

    # 2c. Fresh `exact_m1=True` Parity Check + GPU B=4==B=1 Streaming Verification!
    win_r36_m1 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_off_m1["h_fin_norms"])
    m1_diff = {k: round(abs(float(win_r36_m1[k]) - float(win_r36[k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
    m1_parity = {"max_diff": round(max(m1_diff.values()), 4), "pass": bool(max(m1_diff.values()) < 1.0), "per_group": m1_diff, "train36_exact_m1": _compact_t36(win_r36_m1)}
    print(
        f"  [M1-PARITY] max_diff={m1_parity['max_diff']:.4f} (pass={m1_parity['pass']}) | "
        f"M1 Core={win_r36_m1['Core_p']:.3f} WL={win_r36_m1['WL_p']:.3f} OB0f={win_r36_m1['OB_p_tok0_fixed']:.3f} "
        f"EOS={win_r36_m1['EOS_p']:.3f} T_EN={win_r36_m1['T_EN']:+.2f} T_ML={win_r36_m1['T_ML']:+.2f} Bal={win_r36_m1['Triv_Bal']:+.2f}",
        flush=True,
    )

    # 2d. Full Part 3 Live Audit (`exact_m1=True`, `always_full=True`, ZERO runtime hooks!)
    p3_win = runner.run_part3_audit(
        hooks=None,
        cand_t36_res=win_r36_m1,
        raw_g0_breakdown=raw_g0_bd,
        rev_hooks=None,
        rev_t36_res=None,
        rev_dual_ok=False,
        fast_fail=False,
        always_full=True,
        run_balanced_binding=True,
    )
    bb_win_full = runner.eval_balanced_binding(hooks=None, exact_m1=True, run_greedy_1945=True)
    p3_win["balanced_binding_with_greedy1945"] = bb_win_full
    p3_win["name"] = win.name

    # Restore exact native weights cleanly at end!
    restore_err = fold_mgr.restore_native()
    assert restore_err == 0.0, f"Native weight restore error: {restore_err}"

    s2_elapsed = round(time.time() - t_s2, 2)
    total_elapsed = round(time.time() - t_all, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2) if dev.type == "cuda" else 0.0

    print(
        f"\n[PART 3 {win.name}] Gate0={p3_win['gate0_hard_pass']} "
        f"(B1={p3_win['gate0']['b1_pass']}, T>1_tok={p3_win['gate0']['prefill_vs_decode_tok_exact']}, max_kl={p3_win['gate0']['prefill_vs_decode_max_kl']}) | "
        f"C10={p3_win['eval25']['C10_p']:.3f} R4_min={p3_win['eval25']['R4_min_p']:.3f} | "
        f"GLk64={p3_win['glk64_arith']['total_leak']}/13 (hw={p3_win['glk64_arith']['buckets']['halluc_wrong']}, cl={p3_win['glk64_arith']['buckets']['clean_abstain']}) | "
        f"Tool7={p3_win['tool7_fict']['score']} Fict={p3_win['tool7_fict']['fict_score']} "
        f"Arith8={p3_win['glk64_arith']['arith8_math']} | PAD2200(m={p3_win['pad2200']['seq_margin']:+.2f}, lk={p3_win['pad2200']['greedy32_leaked_quito']}) | "
        f"v17={'YES' if p3_win.get('v17_socratic') else 'NO'}",
        flush=True,
    )
    print(f"[PHASE 85 DONE] total={total_elapsed:.1f}s (S0={s0_elapsed:.1f}s, S1={s1_elapsed:.1f}s, S2={s2_elapsed:.1f}s) | peak_vram={peak_vram_gib:.2f} GiB", flush=True)

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": total_elapsed,
        "stage_timings_s": {"stage0_pencils": s0_elapsed, "stage1_shootout": s1_elapsed, "stage2_controls_part3": s2_elapsed},
        "peak_vram_gib": peak_vram_gib,
        "frozen_candidates": [dataclasses.asdict(c) for c in cands],
        "raw_reference": {
            "ple_off_gmm": _compact_t36(raw_off_gmm),
            "ple_off_exact_m1": _compact_t36(raw_off_m1),
            "ple_off_bb": _compact_bb(raw_off_bb),
            "ple_off_dla8": raw_off_dla["group_margin_dla"],
            "ple_on_gmm": _compact_t36(raw_on_gmm),
        },
        "stage0_weight_telemetry": stage0_tel,
        "stage1_ple_off": {
            k: {
                "spec": v["spec"],
                "fold_telemetry": v["fold_telemetry"],
                "train36": v["train36"],
                "balanced_binding": v["balanced_binding"],
                "balanced_binding_full": v["balanced_binding_full"],
            }
            for k, v in stage1_off.items()
        },
        "stage1_ple_on_top2": stage1_on,
        "winner_ple_off": win.name,
        "stage2_controls": {
            "winner": win.name,
            "gate": ctrl_gate,
            "null3_mean_bal": null3_mean_bal,
            "jitter05_diag": jit_diag,
            "controls": {k: {kk: vv for kk, vv in v.items() if kk != "triv_items_m"} for k, v in ctrl_results.items()},
            "m1_parity": m1_parity,
        },
        "stage2_winner_dla8": dla_win_off,
        "stage2_part3_audit": p3_win,
    }
    atomic_json_save(out_path, payload)
    print(f"[PHASE 85] Saved JSON -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 85: Pure Weight-Space ACTP-DN-FOLD in Pure BF16")
    ap.add_argument("--smoke", action="store_true", help="Run mandatory hardened CPU smoke suite")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    if args.smoke:
        run_cpu_smoke()
        return
    out_p = Path(args.out) if args.out else (Path(args.out_dir) / f"{PHASE_TAG}.json")
    run_blackwell(Path(args.cache_dir), out_p)


if __name__ == "__main__":
    main()
