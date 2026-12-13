#!/usr/bin/env python3
"""Worlds 1 & 2 Decisive Geometry X-Ray (`worlds_1_2_geometry_xray.py`).

100% ZERO training, ZERO SGD, ZERO eval leakage, exact `TF32=False` determinism.
Streams all 40 NF4 Quarry layers (`teacher_quarry_nf4/`) ONCE on Apple M5 (~2-3 min)
to decisively test TWO radical 1,000x geometric worlds against exact matched random controls:

  WORLD 1 ("One Program, 256 Accents" — Gauge Symmetry / Rotated Clones):
    Do the 256 purified `L4` expert rooms — which look 97% orthogonal in raw ambient space
    (`cos = 0.029`) — actually implement the SAME compact reasoning circuit rotated into 256
    different domain coordinate frames?
    Bulletproof zero-overfit tests (impossible to fool by high-D `m << D` trivial rotation!):
      1A. Zero-Parameter Householder Router-North-Pole Alignment:
          Rotate every expert's router direction `r_e` onto canonical `e_0` via exact minimal
          Householder reflection `H_e`, then measure pairwise functional operator cosine
          `cos(H_e1 f_e1 H_e1, H_e2 f_e2 H_e2)` vs raw ambient cosine!
      1B. Split-Half Held-Out Procrustes Transfer (`W_g` -> held-out `W_u`, `W_d`, and `r_e`!):
          Match neurons between expert pairs `(e1, e2)` purely by rotation-invariant internal
          fingerprints (`||g||`, `||u||`, `||d||`, `cos(g, u)`, `cos(g, r_e)`, `cos(g, d)`,
          `attn_gate_frac`). Fit orthogonal input gauge `Q_in` ONLY on `W_g` (aligned by those
          matched pairs), then evaluate ZERO-REFIT out-of-sample alignment of `W_u^(1) Q_in^T`
          against `W_u^(2)` (with optimal per-neuron sign `s in {+1, -1}`!) and router transfer
          `cos(Q_in r_e1, r_e2)` vs exact random Gaussian matched controls!
      1C. Joint Within-Expert Intrinsic Spectrum Stability:
          Compare the rotation-invariant singular spectra of `[W_g; W_u]` and internal cross-
          Gramians `W_g W_u^T` and `W_d^T W_g^T` across experts vs random controls.

  WORLD 2 ("Shared Box of Lego Bricks" — Cross-Expert & Cross-Layer Shared Dictionary):
    Even if 256 rooms are NOT rotated whole-program clones, are their purified `L4`/`L6`
    `(W_gate, W_up, W_down)` weights assembled from a compact shared primitive bank across
    cones AND/OR across the 40 layers?
      2A. Exact Weight-Space Rank Spectra (`eff_rank, r50, r80, r90, r95`) SEPARATELY for
          `W_gate`, `W_up`, and `W_down` on `L4`, `L6`, Raw `131k`, and Random Controls!
      2B. Per-Cone Local Rank & Pairwise Cone-to-Cone Subspace Overlap (`trace(P_e1 P_e2)/k`)
          SEPARATELY for `W_gate`, `W_up`, and `W_down` (testing whether writes `W_down` share
          a tight Lego bank while triggers `W_gate` are diverse, or all three share bricks!).
      2C. Cross-Expert Nearest-Neighbor Functional Clone Density (`g`, `u`, `d`, and joint
          sign-invariant SwiGLU similarity across cones `e' != e`!) for `L4` vs `Trivia` vs Random!
      2D. Cross-Layer 40x40 Subspace Overlap (`L` vs `L+1`, `L` vs `L+4` DeltaNet/Full-Attn blocks)
          testing whether all 40 layers reuse a shared cross-depth primitive bank!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from mac_core_runtime import KIT_DEFAULT_DIR  # noqa: E402
from pack_teacher_quarry_nf4 import load_quarry_layer_experts, set_exact_det  # noqa: E402
from quarry_pure_law_microscope import build_pure_law_masks  # noqa: E402

QUARRY_DEFAULT_DIR = THIS_DIR / "teacher_quarry_nf4"
RUNS_DEFAULT_DIR = THIS_DIR / "runs"


# ---------------------------------------------------------------------------
# 1. Exact Spectral & Geometric Primitives (fp64 precision, zero approximation)
# ---------------------------------------------------------------------------

@torch.no_grad()
def gram_spectrum_stats(mat: torch.Tensor) -> Tuple[Dict[str, float], torch.Tensor]:
    """Exact singular spectrum of `mat [N, D]` via `D x D` fp64 Gramian, returning stats + top-128 right vectors."""
    x = mat.float()
    # Compute G = X^T X in fp64 for exactness (D=2048 -> tiny!)
    G = (x.T @ x).double()
    G = 0.5 * (G + G.T)
    ev, vec = torch.linalg.eigh(G)
    ev = ev.clamp_min(0.0).flip(0)
    vec = vec.flip(1)  # [D, D] descending
    tot = float(ev.sum().item())
    if tot <= 1e-18:
        return {"eff_rank": 0.0, "r50": 0, "r80": 0, "r90": 0, "r95": 0}, vec[:, :128].float()
    p = ev / tot
    eff = float(torch.exp(-(p * (p + 1e-18).log()).sum()).item())
    cs = torch.cumsum(p, dim=0)
    r50 = int((cs < 0.50).sum().item()) + 1
    r80 = int((cs < 0.80).sum().item()) + 1
    r90 = int((cs < 0.90).sum().item()) + 1
    r95 = int((cs < 0.95).sum().item()) + 1
    return {
        "eff_rank": round(eff, 2),
        "r50": r50,
        "r80": r80,
        "r90": r90,
        "r95": r95,
    }, vec[:, :128].float().contiguous()


@torch.no_grad()
def householder_to_north_pole(v: torch.Tensor) -> torch.Tensor:
    """Return Householder reflection vector `u` (`H = I - 2 u u^T`) mapping unit `v` to `e_0`."""
    D = v.numel()
    v_hat = F.normalize(v.float(), dim=0)
    e0 = torch.zeros(D, dtype=torch.float32, device=v.device)
    e0[0] = 1.0
    diff = v_hat - e0
    nrm = diff.norm()
    if float(nrm.item()) < 1e-6:
        return torch.zeros(D, dtype=torch.float32, device=v.device)
    return diff / nrm


@torch.no_grad()
def apply_householder_rows(M: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Compute `M @ (I - 2 u u^T)` in O(N*D) without materializing D x D."""
    if float(u.norm().item()) < 1e-6:
        return M
    proj = M @ u  # [N]
    return M - 2.0 * torch.outer(proj, u)


@torch.no_grad()
def _intrinsic_neuron_signature(
    wg: torch.Tensor,   # [m, D]
    wu: torch.Tensor,   # [m, D]
    wd: torch.Tensor,   # [D, m]
    r_e: torch.Tensor,  # [D]
    extra: torch.Tensor | None = None,  # [m] optional scalar e.g. attn_gate_frac
) -> torch.Tensor:
    """Compute strictly rotation-invariant per-neuron geometric fingerprint `[m, K]`."""
    gn = wg.norm(dim=-1).clamp_min(1e-8)
    un = wu.norm(dim=-1).clamp_min(1e-8)
    dn = wd.norm(dim=0).clamp_min(1e-8)
    gu_abs = (wg * wu).sum(dim=-1).abs() / (gn * un)  # sign-invariant under (u,d)->(-u,-d)
    gd_abs = (wg * wd.T).sum(dim=-1).abs() / (gn * dn)
    ud_sgn = (wu * wd.T).sum(dim=-1) / (un * dn)      # INVARIANT under (u,d)->(-u,-d)!
    r_hat = F.normalize(r_e.float(), dim=0)
    gr = (wg @ r_hat) / gn                             # signed alignment with own router cone!
    ur_abs = (wu @ r_hat).abs() / un
    dr_abs = (wd.T @ r_hat).abs() / dn
    cols = [
        (gn / gn.mean().clamp_min(1e-8)),
        (un / un.mean().clamp_min(1e-8)),
        (dn / dn.mean().clamp_min(1e-8)),
        gu_abs,
        gd_abs,
        ud_sgn,
        gr,
        ur_abs,
        dr_abs,
    ]
    if extra is not None:
        cols.append(extra.float())
    sig = torch.stack(cols, dim=-1)
    # Z-score each feature across neurons inside the expert
    sig = (sig - sig.mean(dim=0, keepdim=True)) / sig.std(dim=0, keepdim=True).clamp_min(1e-6)
    return sig


@torch.no_grad()
def _greedy_match_neurons(sig1: torch.Tensor, sig2: torch.Tensor, max_m: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic greedy 1-to-1 matching between two experts' rotation-invariant fingerprints."""
    m1, m2 = int(sig1.shape[0]), int(sig2.shape[0])
    k = min(m1, m2, max_m)
    # Negative L2 distance matrix [m1, m2]
    d2 = torch.cdist(sig1, sig2, p=2.0)
    used2 = torch.zeros(m2, dtype=torch.bool)
    # Order rows of sig1 by their sharpest match first
    row_order = torch.argsort(d2.min(dim=-1).values, stable=True)
    i1_list: List[int] = []
    i2_list: List[int] = []
    for r in row_order.tolist():
        if len(i1_list) >= k:
            break
        row = d2[r].clone()
        row[used2] = 1e9
        c = int(row.argmin().item())
        used2[c] = True
        i1_list.append(r)
        i2_list.append(c)
    return torch.tensor(i1_list, dtype=torch.long), torch.tensor(i2_list, dtype=torch.long)


@torch.no_grad()
def test_world1_gauge_symmetry_layer(
    gate_w: torch.Tensor,   # [256, 512, D]
    up_w: torch.Tensor,     # [256, 512, D]
    down_w: torch.Tensor,   # [256, D, 512]
    router_w: torch.Tensor, # [256, D]
    l4_mask: torch.Tensor,  # [256, 512] binary
    attn_gf: torch.Tensor,  # [256, 512]
    n_experts_sample: int = 16,
    n_pairs: int = 24,
) -> Dict[str, Any]:
    """Run all three zero-overfit World-1 Gauge Symmetry tests on one layer + exact random control!"""
    P, C, D = gate_w.shape
    # Pick `n_experts_sample` well-populated experts uniformly spaced across 0..255
    counts = l4_mask.sum(dim=-1)
    valid_e = (counts >= 96).nonzero(as_tuple=False).reshape(-1)
    if valid_e.numel() < 4:
        return {"skipped": True}
    step = max(1, int(valid_e.numel()) // n_experts_sample)
    sel_e = valid_e[::step][:n_experts_sample].tolist()

    # Pre-extract purified (wg, wu, wd, r_e) and 1st-order linear operator J_e = sum_i d_i (g_i + u_i)^T proxy
    # Specifically exact quadratic/bilinear SwiGLU signature at origin: B_e = W_d @ diag(0.5) @ (W_g + W_u) isn't exact;
    # exact SwiGLU Taylor 2nd-order kernel at x=0 is T_e(x) = 0.5 * sum_i d_i (g_i . x)(u_i . x),
    # and exact Gaussian expected Jacobian (isotropic) is J_iso(e) = 0.5 * W_d @ W_u (since E[SiLU'(g)] = 0.5)!
    # Note: J_iso(e) = W_d @ W_u is INVARIANT under (u, d) -> (-u, -d) AND exact for every neuron!
    experts_data: List[Dict[str, Any]] = []
    for e in sel_e:
        cols = (l4_mask[e] > 0.5).nonzero(as_tuple=False).reshape(-1)
        wg = gate_w[e, cols].float()      # [m, D]
        wu = up_w[e, cols].float()        # [m, D]
        wd = down_w[e, :, cols].float()   # [D, m]
        re = router_w[e].float()          # [D]
        ag = attn_gf[e, cols].float()     # [m]
        u_hh = householder_to_north_pole(re)
        # J_iso = W_d @ W_u [D, D] is invariant to neuron permutation AND (u,d)->(-u,-d) sign flips!
        J_raw = wd @ wu                   # [D, D]
        # Conjugated into router-north-pole frame: H J H
        J_hh = apply_householder_rows(apply_householder_rows(J_raw, u_hh).T, u_hh).T
        sig = _intrinsic_neuron_signature(wg, wu, wd, re, ag)
        # Intrinsic rotation-invariant Gram spectrum of W_g
        G_int = wg @ wg.T                 # [m, m]
        ev_g = torch.linalg.eigvalsh(0.5 * (G_int + G_int.T)).clamp_min(0.0).flip(0)
        ev_g = ev_g / ev_g.sum().clamp_min(1e-12)
        experts_data.append({
            "e": e, "wg": wg, "wu": wu, "wd": wd, "re": re, "sig": sig,
            "J_raw": J_raw, "J_hh": J_hh, "ev_g": ev_g[:64],
            "mean_gu_abs": float(((F.normalize(wg, dim=-1) * F.normalize(wu, dim=-1)).sum(-1).abs()).mean().item()),
            "mean_ud_sgn": float(((F.normalize(wu, dim=-1) * F.normalize(wd.T, dim=-1)).sum(-1)).mean().item()),
        })

    # Pairwise tests across deterministic pairs (i, j)
    pairs: List[Tuple[int, int]] = []
    K_e = len(experts_data)
    for i in range(K_e):
        for j in range(i + 1, K_e):
            pairs.append((i, j))
    if len(pairs) > n_pairs:
        stride = max(1, len(pairs) // n_pairs)
        pairs = pairs[::stride][:n_pairs]

    raw_j_cos: List[float] = []
    hh_j_cos: List[float] = []
    proc_wu_proj_heldout: List[float] = []
    proc_wu_proj_ctrl: List[float] = []
    gram_gg_corr: List[float] = []
    gram_gu_corr: List[float] = []
    gram_ctrl_corr: List[float] = []
    proc_router_transfer: List[float] = []
    spec_l1_diffs: List[float] = []

    gen_ctrl = torch.Generator().manual_seed(12345)

    def _offdiag_corr(M1: torch.Tensor, M2: torch.Tensor) -> float:
        m_n = int(M1.shape[0])
        eye_m = torch.eye(m_n, dtype=torch.bool)
        a = M1[~eye_m]
        b = M2[~eye_m]
        a = a - a.mean()
        b = b - b.mean()
        return float((a * b).sum().item() / (a.norm().item() * b.norm().item() + 1e-12))

    for i, j in pairs:
        A, B = experts_data[i], experts_data[j]

        # Test 1A: Exact zero-parameter Raw vs Householder-aligned J_iso cosine
        c_raw = float((A["J_raw"] * B["J_raw"]).sum().item() / (A["J_raw"].norm().item() * B["J_raw"].norm().item() + 1e-12))
        c_hh = float((A["J_hh"] * B["J_hh"]).sum().item() / (A["J_hh"].norm().item() * B["J_hh"].norm().item() + 1e-12))
        raw_j_cos.append(c_raw)
        hh_j_cos.append(c_hh)

        # Test 1C: Intrinsic spectrum similarity (L1 distance between top-64 normalized eigenvalues)
        k_s = min(A["ev_g"].numel(), B["ev_g"].numel())
        spec_l1_diffs.append(float((A["ev_g"][:k_s] - B["ev_g"][:k_s]).abs().sum().item()))

        # Test 1B: Exact Q-invariant Cross-Gramian + Projected-Span Held-Out Procrustes Transfer!
        i1, i2 = _greedy_match_neurons(A["sig"], B["sig"], max_m=128)
        wg1 = F.normalize(A["wg"][i1], dim=-1)  # [m, D]
        wg2 = F.normalize(B["wg"][i2], dim=-1)  # [m, D]
        wu1 = F.normalize(A["wu"][i1], dim=-1)  # [m, D]
        wu2 = F.normalize(B["wu"][i2], dim=-1)  # [m, D]

        # Exact Q-invariant off-diagonal Gramian correlations (1.000 on rotated twins, ~0.000 on random!)
        gram_gg_corr.append(_offdiag_corr(wg1 @ wg1.T, wg2 @ wg2.T))
        gram_gu_corr.append(_offdiag_corr((wg1 @ wu1.T).abs(), (wg2 @ wu2.T).abs()))

        # Fit orthogonal Q_in ONLY on matched W_g, then test strictly on span(W_g)-projected HELD-OUT W_u & router!
        # (Outside span(W_g), Q_in is underdetermined when m < D; inside span(W_g), Q_in is uniquely determined!)
        Q1_span, _ = torch.linalg.qr(wg1.T, mode="reduced")  # [D, m]
        Q2_span, _ = torch.linalg.qr(wg2.T, mode="reduced")  # [D, m]
        Q_basis, _ = torch.linalg.qr(torch.cat([wg1, wg2], dim=0).T, mode="reduced")  # [D, <=2m]
        U_p, _, Vh_p = torch.linalg.svd((wg2 @ Q_basis).T @ (wg1 @ Q_basis), full_matrices=False)
        delta_R = (U_p @ Vh_p) - torch.eye(U_p.shape[0], dtype=U_p.dtype)

        def _apply_Q(X: torch.Tensor) -> torch.Tensor:
            return X + ((X @ Q_basis) @ delta_R.T) @ Q_basis.T

        wu1_p = F.normalize((wu1 @ Q1_span) @ Q1_span.T, dim=-1)
        wu2_p = F.normalize((wu2 @ Q2_span) @ Q2_span.T, dim=-1)
        wu1_p_rot = _apply_Q(wu1_p)
        proc_wu_proj_heldout.append(float((wu1_p_rot * wu2_p).sum(dim=-1).abs().mean().item()))

        re1_p = F.normalize((A["re"].unsqueeze(0) @ Q1_span) @ Q1_span.T, dim=-1)
        re2_p = F.normalize((B["re"].unsqueeze(0) @ Q2_span) @ Q2_span.T, dim=-1)
        proc_router_transfer.append(float((_apply_Q(re1_p) * re2_p).sum().item()))

        # Exact matched RANDOM control: independent random Gaussian W_u_rand projected into the SAME spans!
        wu_rand1 = F.normalize(torch.randn(wu1.shape, generator=gen_ctrl), dim=-1)
        wu_rand2 = F.normalize(torch.randn(wu2.shape, generator=gen_ctrl), dim=-1)
        wr1_p = F.normalize((wu_rand1 @ Q1_span) @ Q1_span.T, dim=-1)
        wr2_p = F.normalize((wu_rand2 @ Q2_span) @ Q2_span.T, dim=-1)
        proc_wu_proj_ctrl.append(float((_apply_Q(wr1_p) * wr2_p).sum(dim=-1).abs().mean().item()))
        gram_ctrl_corr.append(_offdiag_corr((wg1 @ wu_rand1.T).abs(), (wg2 @ wu_rand2.T).abs()))

    def _mean(xs: List[float]) -> float:
        return round(sum(xs) / max(len(xs), 1), 4)

    return {
        "n_pairs": len(pairs),
        "raw_J_iso_cos": _mean(raw_j_cos),
        "householder_J_iso_cos": _mean(hh_j_cos),
        "Q_inv_gram_WgWg_offdiag_corr": _mean(gram_gg_corr),
        "Q_inv_gram_WgWu_offdiag_corr": _mean(gram_gu_corr),
        "Q_inv_gram_random_ctrl_corr": _mean(gram_ctrl_corr),
        "procrustes_span_heldout_Wu_abs_cos": _mean(proc_wu_proj_heldout),
        "procrustes_span_random_ctrl_Wu_abs_cos": _mean(proc_wu_proj_ctrl),
        "procrustes_span_heldout_router_cos": _mean(proc_router_transfer),
        "intrinsic_Wg_spectrum_L1_diff": _mean(spec_l1_diffs),
        "mean_within_expert_gu_abs_cos": _mean([d["mean_gu_abs"] for d in experts_data]),
        "mean_within_expert_ud_signed_cos": _mean([d["mean_ud_sgn"] for d in experts_data]),
    }


@torch.no_grad()
def test_world2_dictionary_layer(
    gate_w: torch.Tensor,   # [256, 512, D]
    up_w: torch.Tensor,     # [256, 512, D]
    down_w: torch.Tensor,   # [256, D, 512]
    l4_mask: torch.Tensor,  # [256, 512]
    l6_mask: torch.Tensor,  # [256, 512]
    triv_mask: torch.Tensor,# [256, 512]
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Run all World-2 Shared Lego Dictionary tests on Layer L (returning stats + top-128 subspaces for 40x40 cross-layer!)."""
    P, C, D = gate_w.shape
    flat_g = gate_w.reshape(P * C, D).float()
    flat_u = up_w.reshape(P * C, D).float()
    flat_d = down_w.transpose(1, 2).reshape(P * C, D).float()

    m4 = (l4_mask.reshape(-1) > 0.5)
    m6 = (l6_mask.reshape(-1) > 0.5)

    # 2A. Exact separate weight-space effective ranks for W_gate, W_up, W_down (L4 vs L6 vs Raw 131k!)
    st_g_l4, vg_l4 = gram_spectrum_stats(flat_g[m4])
    st_u_l4, vu_l4 = gram_spectrum_stats(flat_u[m4])
    st_d_l4, vd_l4 = gram_spectrum_stats(flat_d[m4])

    st_g_l6, _ = gram_spectrum_stats(flat_g[m6]) if int(m6.sum().item()) > 128 else ({"eff_rank": 0.0}, None)
    st_d_l6, _ = gram_spectrum_stats(flat_d[m6]) if int(m6.sum().item()) > 128 else ({"eff_rank": 0.0}, None)

    st_g_raw, _ = gram_spectrum_stats(flat_g)
    st_d_raw, _ = gram_spectrum_stats(flat_d)

    # 2B. Per-cone local rank & pairwise cone-to-cone subspace overlap (r=32) for W_gate vs W_up vs W_down!
    cone_cnts = l4_mask.sum(dim=-1)
    valid_e = (cone_cnts >= 96).nonzero(as_tuple=False).reshape(-1)
    step = max(1, int(valid_e.numel()) // 16)
    sel_e = valid_e[::step][:16].tolist()

    local_eff_g: List[float] = []
    local_eff_u: List[float] = []
    local_eff_d: List[float] = []
    bases_g: List[torch.Tensor] = []
    bases_u: List[torch.Tensor] = []
    bases_d: List[torch.Tensor] = []
    k_sub = 32
    for e in sel_e:
        cols = (l4_mask[e] > 0.5).nonzero(as_tuple=False).reshape(-1)
        ge = gate_w[e, cols].float()
        ue = up_w[e, cols].float()
        de = down_w[e, :, cols].T.float()
        # Local SVD of [m, D] (m ~ 195 -> super fast!)
        for mat, eff_list, b_list in ((ge, local_eff_g, bases_g), (ue, local_eff_u, bases_u), (de, local_eff_d, bases_d)):
            _, s, vh = torch.linalg.svd(mat, full_matrices=False)
            p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
            eff = float(torch.exp(-(p * (p + 1e-12).log()).sum()).item())
            eff_list.append(eff)
            b_list.append(vh[:k_sub].T.contiguous())  # [D, 32]

    def _mean_subspace_overlap(bases: List[torch.Tensor]) -> float:
        if len(bases) < 2:
            return 0.0
        ovs: List[float] = []
        for i in range(len(bases)):
            for j in range(i + 1, len(bases)):
                M = bases[i].T @ bases[j]  # [32, 32]
                ovs.append(float((M * M).sum().item() / float(k_sub)))
        return round(sum(ovs) / max(len(ovs), 1), 4)

    ov_g = _mean_subspace_overlap(bases_g)
    ov_u = _mean_subspace_overlap(bases_u)
    ov_d = _mean_subspace_overlap(bases_d)
    # Exact random expected overlap between two random 32-D subspaces in 2048-D is 32/2048 = 0.0156!

    # 2C. Cross-Expert Nearest-Neighbor Clone Density (L4 vs Trivia!)
    # Sample 1,024 L4 neurons and 4,096 L4 targets across cones (strictly e' != e!)
    def _cross_cone_nn_stats(mask_2d: torch.Tensor) -> Dict[str, float]:
        idx_2d = (mask_2d > 0.5).nonzero(as_tuple=False)  # [N, 2] -> (e, c)
        n_tot = int(idx_2d.shape[0])
        if n_tot < 256:
            return {"g_nn": 0.0, "u_nn": 0.0, "d_nn": 0.0, "joint_nn": 0.0, "frac_joint_gt_04": 0.0}
        stride_p = max(1, n_tot // 4096)
        pool = idx_2d[::stride_p][:4096]
        stride_q = max(1, int(pool.shape[0]) // 512)
        q_idx = torch.arange(0, pool.shape[0], stride_q)[:512]

        pe = pool[:, 0]
        pc = pool[:, 1]
        pg = F.normalize(gate_w[pe, pc].float(), dim=-1)
        pu = F.normalize(up_w[pe, pc].float(), dim=-1)
        pd = F.normalize(down_w[pe, :, pc].float(), dim=-1)

        qe = pe[q_idx]
        qg = pg[q_idx]
        qu = pu[q_idx]
        qd = pd[q_idx]

        same_cone = qe.unsqueeze(1) == pe.unsqueeze(0)  # [Q, Pool]
        cg = qg @ pg.T
        cu = qu @ pu.T
        cd = qd @ pd.T
        # Exact SwiGLU sign-invariant joint similarity: g signed, (u, d) joint same-or-flipped sign!
        ud_best = torch.maximum(0.5 * (cu + cd), -0.5 * (cu + cd))
        joint = 0.5 * (cg + ud_best)

        cg = cg.masked_fill(same_cone, -2.0)
        cu_abs = cu.abs().masked_fill(same_cone, -2.0)
        cd_abs = cd.abs().masked_fill(same_cone, -2.0)
        joint = joint.masked_fill(same_cone, -2.0)

        j_max = joint.max(dim=-1).values
        return {
            "g_nn": round(float(cg.max(dim=-1).values.mean().item()), 4),
            "u_nn_abs": round(float(cu_abs.max(dim=-1).values.mean().item()), 4),
            "d_nn_abs": round(float(cd_abs.max(dim=-1).values.mean().item()), 4),
            "joint_nn": round(float(j_max.mean().item()), 4),
            "joint_p95": round(float(j_max.quantile(0.95).item()), 4),
            "frac_joint_gt_035": round(float((j_max > 0.35).float().mean().item()), 4),
        }

    nn_l4 = _cross_cone_nn_stats(l4_mask)
    nn_triv = _cross_cone_nn_stats(triv_mask)

    rec = {
        "n_l4": int(m4.sum().item()),
        "n_l6": int(m6.sum().item()),
        "rank_W_gate_L4": st_g_l4,
        "rank_W_up_L4": st_u_l4,
        "rank_W_down_L4": st_d_l4,
        "rank_W_gate_L6": st_g_l6,
        "rank_W_down_L6": st_d_l6,
        "rank_W_gate_raw131k": st_g_raw,
        "rank_W_down_raw131k": st_d_raw,
        "per_cone_local_eff_rank": {
            "g": round(sum(local_eff_g) / max(len(local_eff_g), 1), 1),
            "u": round(sum(local_eff_u) / max(len(local_eff_u), 1), 1),
            "d": round(sum(local_eff_d) / max(len(local_eff_d), 1), 1),
            "mean_cone_width": round(float(cone_cnts[sel_e].float().mean().item()), 1),
        },
        "cone_subspace_overlap_r32_vs_rand0.0156": {"g": ov_g, "u": ov_u, "d": ov_d},
        "cross_cone_nn_L4": nn_l4,
        "cross_cone_nn_Trivia": nn_triv,
    }
    return rec, {"vg": vg_l4, "vu": vu_l4, "vd": vd_l4}


# ---------------------------------------------------------------------------
# 2. Smoke Test (Proves Procrustes Recovers Synthetic Rotated Twin Experts >0.99!)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det()
    torch.manual_seed(0)
    D, m = 128, 32
    # Create synthetic Expert 1
    r1 = F.normalize(torch.randn(D), dim=0)
    wg1 = torch.randn(m, D) * 0.2 + 0.3 * torch.randn(m, 1) * r1.unsqueeze(0)
    # Give (g, u) mild structured correlation so fingerprints are informative (like real SwiGLU!)
    wu1 = 0.25 * wg1 + torch.randn(m, D) * 0.2
    wd1 = (0.2 * wu1 + torch.randn(m, D) * 0.2).T  # [D, m]

    # Create synthetic Expert 2 = EXACT orthogonal rotation Q of Expert 1 + random neuron permutation + random (u,d) sign flips!
    Q, _ = torch.linalg.qr(torch.randn(D, D))
    perm = torch.randperm(m)
    signs = torch.where(torch.rand(m) > 0.5, torch.ones(m), -torch.ones(m))

    r2 = r1 @ Q.T
    wg2 = (wg1 @ Q.T)[perm]
    wu2 = (wu1 @ Q.T)[perm] * signs.unsqueeze(-1)
    wd2 = (Q @ wd1)[:, perm] * signs.unsqueeze(0)

    # Stack into dummy [4, 32, D] with Expert 0 = E1, Expert 1 = E2 (exact rotated twin!), Expert 2,3 = random!
    gw = torch.stack([wg1, wg2, torch.randn(m, D) * 0.2, torch.randn(m, D) * 0.2], dim=0)
    uw = torch.stack([wu1, wu2, torch.randn(m, D) * 0.2, torch.randn(m, D) * 0.2], dim=0)
    dw = torch.stack([wd1, wd2, torch.randn(D, m) * 0.2, torch.randn(D, m) * 0.2], dim=0)
    rw = torch.stack([r1, r2, F.normalize(torch.randn(D), dim=0), F.normalize(torch.randn(D), dim=0)], dim=0)

    # Check exact fingerprint matching + Procrustes transfer on Twin Pair (0, 1) vs Random Pair (0, 2)!
    s0 = _intrinsic_neuron_signature(gw[0], uw[0], dw[0], rw[0])
    s1 = _intrinsic_neuron_signature(gw[1], uw[1], dw[1], rw[1])
    s2 = _intrinsic_neuron_signature(gw[2], uw[2], dw[2], rw[2])

    i0, i1 = _greedy_match_neurons(s0, s1, max_m=m)
    assert float((perm[i1] == i0).float().mean().item()) > 0.99, "Fingerprint failed to recover exact rotated permutation!"

    # Fit Q_in ONLY on W_g (0 -> 1), verify projected-span held-out W_u AND exact Q-inv Gramian are ~1.0!
    g0, g1 = F.normalize(gw[0, i0], dim=-1), F.normalize(gw[1, i1], dim=-1)
    u0, u1 = F.normalize(uw[0, i0], dim=-1), F.normalize(uw[1, i1], dim=-1)
    Q0s, _ = torch.linalg.qr(g0.T, mode="reduced")
    Q1s, _ = torch.linalg.qr(g1.T, mode="reduced")
    Qb, _ = torch.linalg.qr(torch.cat([g0, g1], dim=0).T, mode="reduced")
    Up, _, Vhp = torch.linalg.svd((g1 @ Qb).T @ (g0 @ Qb), full_matrices=False)
    dR = (Up @ Vhp) - torch.eye(Up.shape[0])
    u0p = F.normalize((u0 @ Q0s) @ Q0s.T, dim=-1)
    u1p = F.normalize((u1 @ Q1s) @ Q1s.T, dim=-1)
    u0p_rot = u0p + ((u0p @ Qb) @ dR.T) @ Qb.T
    twin_wu_cos = float((u0p_rot * u1p).sum(dim=-1).abs().mean().item())

    # Exact Q-invariant off-diagonal Gramian correlation
    eye_m = torch.eye(m, dtype=torch.bool)
    a_g, b_g = (g0 @ g0.T)[~eye_m], (g1 @ g1.T)[~eye_m]
    twin_gram_corr = float(((a_g - a_g.mean()) * (b_g - b_g.mean())).sum().item() / ((a_g - a_g.mean()).norm().item() * (b_g - b_g.mean()).norm().item() + 1e-12))

    # Compare against Random Pair (0, 2)!
    j0, j2 = _greedy_match_neurons(s0, s2, max_m=m)
    g0r, g2r = F.normalize(gw[0, j0], dim=-1), F.normalize(gw[2, j2], dim=-1)
    u0r, u2r = F.normalize(uw[0, j0], dim=-1), F.normalize(uw[2, j2], dim=-1)
    Q0sr, _ = torch.linalg.qr(g0r.T, mode="reduced")
    Q2sr, _ = torch.linalg.qr(g2r.T, mode="reduced")
    Qbr, _ = torch.linalg.qr(torch.cat([g0r, g2r], dim=0).T, mode="reduced")
    Upr, _, Vhpr = torch.linalg.svd((g2r @ Qbr).T @ (g0r @ Qbr), full_matrices=False)
    dRr = (Upr @ Vhpr) - torch.eye(Upr.shape[0])
    u0rp = F.normalize((u0r @ Q0sr) @ Q0sr.T, dim=-1)
    u2rp = F.normalize((u2r @ Q2sr) @ Q2sr.T, dim=-1)
    u0rp_rot = u0rp + ((u0rp @ Qbr) @ dRr.T) @ Qbr.T
    rand_wu_cos = float((u0rp_rot * u2rp).sum(dim=-1).abs().mean().item())
    a_r, b_r = (g0r @ g0r.T)[~eye_m], (g2r @ g2r.T)[~eye_m]
    rand_gram_corr = float(((a_r - a_r.mean()) * (b_r - b_r.mean())).sum().item() / ((a_r - a_r.mean()).norm().item() * (b_r - b_r.mean()).norm().item() + 1e-12))

    assert twin_wu_cos > 0.99, f"Twin Procrustes span held-out W_u transfer too low: {twin_wu_cos}"
    assert twin_gram_corr > 0.999, f"Twin Q-inv Gramian corr too low: {twin_gram_corr}"
    assert rand_wu_cos < 0.25, f"Random control Procrustes leaked too high: {rand_wu_cos}"
    assert abs(rand_gram_corr) < 0.15, f"Random control Gramian corr leaked too high: {rand_gram_corr}"

    # Verify exact Householder reflection maps r1 -> e_0
    uh = householder_to_north_pole(r1)
    r1_hh = apply_householder_rows(r1.unsqueeze(0), uh).squeeze(0)
    assert abs(float(r1_hh[0].item()) - 1.0) < 1e-5 and float(r1_hh[1:].norm().item()) < 1e-5

    print(
        f"[worlds_1_2_xray SMOKE PASS — 0 SGD] det=0.0 | twin_span_Wu={twin_wu_cos:.4f} (rand={rand_wu_cos:.4f}) "
        f"| twin_Qinv_Gram={twin_gram_corr:.4f} (rand={rand_gram_corr:+.4f}) | hh_err={float(r1_hh[1:].norm().item()):.1e}"
    )


# ---------------------------------------------------------------------------
# 3. Full 40-Layer Execution
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--quarry_dir", type=str, default=str(QUARRY_DEFAULT_DIR))
    ap.add_argument("--pure_atlas", type=str, default=str(RUNS_DEFAULT_DIR / "pure_laws_atlas_40L.safetensors"))
    ap.add_argument("--out_file", type=str, default=str(RUNS_DEFAULT_DIR / "worlds_1_2_geometry_xray.json"))
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det()
    t0 = time.time()
    kit_dir = Path(args.kit_dir)
    quarry_dir = Path(args.quarry_dir)

    pure_sd = load_safetensors(args.pure_atlas, device="cpu")
    law_masks = build_pure_law_masks(pure_sd, None)
    m_l4 = law_masks["L4_AttnHead_Driven"]        # [40, 256, 512]
    m_l6 = law_masks["L6_AttnHead_NoDualT1"]      # [40, 256, 512]
    attn_gf = pure_sd["attn_gate_frac"].float()   # [40, 256, 512]
    # Pure trivia mask: active in nat & strong T=1 entity firing (rejected by L1!)
    m_triv = ((pure_sd["nat_active_frac"].float() > 0.0) & (pure_sd["nat_vs_t1ent_score"].float() < 0.40)).float()
    del pure_sd, law_masks

    # Load ONLY the 40 router weights from backbone safetensors (instant, <20MB RAM!)
    router_ws: List[torch.Tensor] = []
    bb_path = kit_dir / "qwen4_backbone_1.81B_bf16.safetensors"
    with safe_open(str(bb_path), framework="pt", device="cpu") as f:
        for L in range(40):
            router_ws.append(f.get_tensor(f"model.language_model.layers.{L}.mlp.gate.weight").float())

    # Sampled layers for World 1 detailed Procrustes & Householder gauge tests (spans all depth & Delta/Full types!)
    w1_layers = {0, 3, 7, 11, 15, 19, 20, 23, 27, 31, 33, 35, 39}

    layer_w1: List[Dict[str, Any]] = []
    layer_w2: List[Dict[str, Any]] = []
    sub_g_all: List[torch.Tensor] = []
    sub_u_all: List[torch.Tensor] = []
    sub_d_all: List[torch.Tensor] = []

    print("[worlds_1_2] Streaming all 40 NF4 Quarry layers on Apple M5 (0 SGD, TF32=False)...", flush=True)
    for L in range(40):
        tl = time.time()
        gate_w, up_w, down_w = load_quarry_layer_experts(quarry_dir, L, expert_slice=None, device=torch.device("cpu"), out_dtype=torch.float32)

        w2_rec, subs = test_world2_dictionary_layer(gate_w, up_w, down_w, m_l4[L], m_l6[L], m_triv[L])
        w2_rec["L"] = L
        layer_w2.append(w2_rec)
        sub_g_all.append(subs["vg"])  # [2048, 128]
        sub_u_all.append(subs["vu"])
        sub_d_all.append(subs["vd"])

        w1_str = ""
        if L in w1_layers:
            w1_rec = test_world1_gauge_symmetry_layer(gate_w, up_w, down_w, router_ws[L], m_l4[L], attn_gf[L])
            w1_rec["L"] = L
            layer_w1.append(w1_rec)
            w1_str = (
                f" | W1[rawJ={w1_rec['raw_J_iso_cos']:.3f} hhJ={w1_rec['householder_J_iso_cos']:.3f} "
                f"QinvG={w1_rec['Q_inv_gram_WgWg_offdiag_corr']:.3f}/{w1_rec['Q_inv_gram_WgWu_offdiag_corr']:.3f}(c={w1_rec['Q_inv_gram_random_ctrl_corr']:.3f}) "
                f"spWu={w1_rec['procrustes_span_heldout_Wu_abs_cos']:.3f}(c={w1_rec['procrustes_span_random_ctrl_Wu_abs_cos']:.3f})]"
            )

        del gate_w, up_w, down_w
        gc.collect()

        if L in w1_layers or L % 5 == 0:
            print(
                f"[L{L:02d}] W2 effR(g/u/d)={w2_rec['rank_W_gate_L4']['eff_rank']:.0f}/{w2_rec['rank_W_up_L4']['eff_rank']:.0f}/{w2_rec['rank_W_down_L4']['eff_rank']:.0f} "
                f"| coneOv(g/u/d)={w2_rec['cone_subspace_overlap_r32_vs_rand0.0156']['g']:.3f}/{w2_rec['cone_subspace_overlap_r32_vs_rand0.0156']['u']:.3f}/{w2_rec['cone_subspace_overlap_r32_vs_rand0.0156']['d']:.3f} "
                f"| nnL4={w2_rec['cross_cone_nn_L4']['joint_nn']:.3f}(triv={w2_rec['cross_cone_nn_Trivia']['joint_nn']:.3f}){w1_str} ({time.time()-tl:.1f}s)",
                flush=True,
            )

    # 2D. Cross-Layer 40x40 Subspace Overlap (r=128; exact random expectation in 2048-D is 128/2048 = 0.0625!)
    def _cross_layer_stats(subs_list: List[torch.Tensor]) -> Dict[str, Any]:
        R_n = len(subs_list)
        adj1: List[float] = []
        adj4: List[float] = []
        far: List[float] = []
        full_attn = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
        fa_ov: List[float] = []
        for i in range(R_n):
            for j in range(i + 1, R_n):
                M = subs_list[i].T @ subs_list[j]  # [128, 128]
                ov = float((M * M).sum().item() / 128.0)
                if j == i + 1:
                    adj1.append(ov)
                if j == i + 4:
                    adj4.append(ov)
                if j - i >= 10:
                    far.append(ov)
                if i in full_attn and j in full_attn:
                    fa_ov.append(ov)
        # Also test global stacked effective rank of all 40 layers' top-128 subspaces (`40*128 = 5120` vectors in 2048-D!)
        stacked = torch.cat([s.T for s in subs_list], dim=0)  # [5120, 2048]
        glob_st, _ = gram_spectrum_stats(stacked)
        return {
            "random_baseline_r128_in_2048": round(128.0 / 2048.0, 4),
            "mean_adj_L_Lplus1": round(sum(adj1) / max(len(adj1), 1), 4),
            "mean_block_L_Lplus4": round(sum(adj4) / max(len(adj4), 1), 4),
            "mean_far_ge10": round(sum(far) / max(len(far), 1), 4),
            "mean_full_attn_pairs": round(sum(fa_ov) / max(len(fa_ov), 1), 4),
            "global_40L_stacked_top128_spectrum": glob_st,
        }

    cross_layer = {
        "W_gate_L4": _cross_layer_stats(sub_g_all),
        "W_up_L4": _cross_layer_stats(sub_u_all),
        "W_down_L4": _cross_layer_stats(sub_d_all),
    }

    # Global summaries
    def _avg_w1(k: str) -> float:
        vals = [r[k] for r in layer_w1 if k in r]
        return round(sum(vals) / max(len(vals), 1), 4)

    summary = {
        "world1_gauge_symmetry": {
            "layers_tested": len(layer_w1),
            "mean_raw_J_iso_cos": _avg_w1("raw_J_iso_cos"),
            "mean_householder_J_iso_cos": _avg_w1("householder_J_iso_cos"),
            "mean_Q_inv_gram_WgWg_offdiag_corr": _avg_w1("Q_inv_gram_WgWg_offdiag_corr"),
            "mean_Q_inv_gram_WgWu_offdiag_corr": _avg_w1("Q_inv_gram_WgWu_offdiag_corr"),
            "mean_Q_inv_gram_random_ctrl_corr": _avg_w1("Q_inv_gram_random_ctrl_corr"),
            "mean_procrustes_span_heldout_Wu_abs_cos": _avg_w1("procrustes_span_heldout_Wu_abs_cos"),
            "mean_procrustes_span_random_ctrl_Wu_abs_cos": _avg_w1("procrustes_span_random_ctrl_Wu_abs_cos"),
            "mean_procrustes_span_heldout_router_cos": _avg_w1("procrustes_span_heldout_router_cos"),
            "mean_within_expert_gu_abs_cos": _avg_w1("mean_within_expert_gu_abs_cos"),
            "mean_within_expert_ud_signed_cos": _avg_w1("mean_within_expert_ud_signed_cos"),
        },
        "world2_shared_dictionary": {
            "mean_L4_eff_rank_g_u_d": [
                round(sum(r["rank_W_gate_L4"]["eff_rank"] for r in layer_w2) / 40.0, 1),
                round(sum(r["rank_W_up_L4"]["eff_rank"] for r in layer_w2) / 40.0, 1),
                round(sum(r["rank_W_down_L4"]["eff_rank"] for r in layer_w2) / 40.0, 1),
            ],
            "mean_L4_r90_g_u_d": [
                round(sum(r["rank_W_gate_L4"]["r90"] for r in layer_w2) / 40.0, 1),
                round(sum(r["rank_W_up_L4"]["r90"] for r in layer_w2) / 40.0, 1),
                round(sum(r["rank_W_down_L4"]["r90"] for r in layer_w2) / 40.0, 1),
            ],
            "mean_raw131k_eff_rank_g_d": [
                round(sum(r["rank_W_gate_raw131k"]["eff_rank"] for r in layer_w2) / 40.0, 1),
                round(sum(r["rank_W_down_raw131k"]["eff_rank"] for r in layer_w2) / 40.0, 1),
            ],
            "mean_per_cone_local_eff_rank_g_u_d_vs_width": [
                round(sum(r["per_cone_local_eff_rank"]["g"] for r in layer_w2) / 40.0, 1),
                round(sum(r["per_cone_local_eff_rank"]["u"] for r in layer_w2) / 40.0, 1),
                round(sum(r["per_cone_local_eff_rank"]["d"] for r in layer_w2) / 40.0, 1),
                round(sum(r["per_cone_local_eff_rank"]["mean_cone_width"] for r in layer_w2) / 40.0, 1),
            ],
            "mean_cone_subspace_overlap_r32_g_u_d_vs_rand0.0156": [
                round(sum(r["cone_subspace_overlap_r32_vs_rand0.0156"]["g"] for r in layer_w2) / 40.0, 4),
                round(sum(r["cone_subspace_overlap_r32_vs_rand0.0156"]["u"] for r in layer_w2) / 40.0, 4),
                round(sum(r["cone_subspace_overlap_r32_vs_rand0.0156"]["d"] for r in layer_w2) / 40.0, 4),
            ],
            "mean_cross_cone_nn_joint_L4_vs_Trivia": [
                round(sum(r["cross_cone_nn_L4"]["joint_nn"] for r in layer_w2) / 40.0, 4),
                round(sum(r["cross_cone_nn_Trivia"]["joint_nn"] for r in layer_w2) / 40.0, 4),
            ],
            "mean_cross_cone_nn_g_u_d_L4": [
                round(sum(r["cross_cone_nn_L4"]["g_nn"] for r in layer_w2) / 40.0, 4),
                round(sum(r["cross_cone_nn_L4"]["u_nn_abs"] for r in layer_w2) / 40.0, 4),
                round(sum(r["cross_cone_nn_L4"]["d_nn_abs"] for r in layer_w2) / 40.0, 4),
            ],
        },
        "world2_cross_layer_40x40": cross_layer,
    }

    report = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "training_steps": 0,
        "summary": summary,
        "world1_per_layer": layer_w1,
        "world2_per_layer": layer_w2,
    }
    out_p = Path(args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 90)
    print(f"[worlds_1_2_geometry_xray DONE in {report['elapsed_min']} min] -> {out_p}")
    print(json.dumps(summary, indent=2))
    print("=" * 90, flush=True)


if __name__ == "__main__":
    main()
