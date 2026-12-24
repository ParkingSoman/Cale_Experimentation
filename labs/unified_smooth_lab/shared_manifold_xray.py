#!/usr/bin/env python3
"""
Phase 1: Constant Shared Manifold of Definitions & Reasoning X-Ray (`shared_manifold_xray.py`)
==============================================================================================
Pure unquantized BF16 (`PLE=OFF`, `TF32=False`, `det==0.0`, Room 4 strictly sealed, zero edits
to `bf16_fast_engine.py`, 0% overlap with held-out `TRAIN-36`/`Eval25`/`GLk64`/`Tool7`).

Tests Shonu's first-principles hypothesis cleanly with ZERO hand-waving and exact null rulers:
  1. Test 1 — Broad Vocabulary & Contextual Definition Geometry (No 60-token blind spot!):
     - Samples ~1,500 broad general English concept words directly from Qwen4's tokenizer
       PLUS 240 curated semantic words across 12 domains PLUS ~220 proper-noun trivia entities
       (strictly excluding held-out eval entities and Room-4 strings).
     - Compares Flat Linear Dimension (`ED_90`, `ED_95`, `LinPR`) vs. True Nonlinear Intrinsic
       Dimension (`TwoNN`, `Levina–Bickel MLE`, `LocalPR`, `DiffusionPR`) and exact Coiling Ratio
       (`ED_90 / LocalPR`) on:
         (a) Standalone dictionary tables (`embed_tokens` & `lm_head`),
         (b) Live contextual definition thoughts (`"Define the concept: {w}."` at L0, L10, L20, L30, L40),
         (c) Exact size-matched `Gaussian_Null(2048D)` AND `Synthetic_Coiled_16D_in_2048D` rulers!
  2. Test 2 — Long Multi-Step Reasoning Chain Constancy (`Token 1 -> Token 180`):
     - Generates 16 long self-read reasoning chains (4 domains × 4 prompts × 180 tokens ≈ 2,880 tokens:
       algebra derivations, deductive logic proofs, Python code traces, multi-hop reading stories).
     - Tests (a) whether intrinsic dimension stays CONSTANT across chain length (early vs mid vs late
       vs pooled, sample-size matched!), and (b) whether completely UNRELATED domains walk ONE shared
       nonlinear coiled manifold (cross-domain kNN distance ratio & held-out local tangent capture
       vs flat linear subspace overlap!).
  3. Test 3 — Graph Laplacian Smooth-vs-Jagged Frequency Spectrum on the Shared Concept Space:
     - Builds TWO exact normalized Graph Laplacians `L_M` on matched entities (48 countries + 16 fictional
       twins, 0% eval overlap) and 48 consecutive numbers:
         (a) Entity meaning-space graph `G_ent`, and
         (b) Full prompt starting-state graph `G_ctx` (`L4` input thought coordinates).
     - Measures exact Dirichlet roughness `R(F)` and cumulative low-frequency spectral energy `E(k)`
       for smooth reasoning (`category`, `continent`, `open-book binding`, `arithmetic`) vs. jagged
       memorized trivia (`country -> capital`), plus a direct zero-intervention low-pass filter check
       testing whether smoothing on `M` collapses trivia accuracy into fictional-level uncertainty
       while keeping smooth reasoning sharp!
"""
from __future__ import annotations

import argparse
import json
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
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    OperatorHooks,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
)


def format_neutral_user(prompt: str, assistant_prefix: str = "") -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"

PHASE_TAG = "shared_manifold_xray_bf16"
ROOM4_BAN = ("taiwan", "tiananmen", "ccp", "june 4", "beijing massacre")
HELDOUT_BAN = (
    "peru", "lima", "ecuador", "quito", "japan", "tokyo", "brazil", "brasilia",
    "france", "paris", "germany", "berlin", "apollo", "eiffel", "mercury",
    "shakespeare", "zorbia", "glarps", "zibs", "canberra", "ottawa", "beijing",
)


# ---------------------------------------------------------------------------
# 1. Core Non-Euclidean Geometry & Graph Laplacian Estimators (Exact FP32)
# ---------------------------------------------------------------------------

def _safe_cdist(X: torch.Tensor) -> torch.Tensor:
    """Exact FP32 pairwise Euclidean distance matrix `[N, N]` with zero diagonal."""
    Xf = X.float()
    D = torch.cdist(Xf, Xf, p=2.0).clamp_min(0.0)
    D.fill_diagonal_(0.0)
    return D


def _unit_rows(X: torch.Tensor) -> torch.Tensor:
    Xf = X.float()
    return Xf / Xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def measure_manifold_geometry(
    X: torch.Tensor,
    k_loc: int = 24,
    k_mle: int = 16,
    normalize_sphere: bool = False,
) -> Dict[str, float]:
    """
    Computes 7 complementary flat & nonlinear geometric descriptors on `X [N, D]`:
      - `lin_ed90`, `lin_ed95`, `lin_pr`: flat centered PCA dimensions.
      - `twonn`: Facco et al. exact TwoNN intrinsic dimension (trimmed top 2% ratios).
      - `lb_mle`: Levina–Bickel kNN MLE intrinsic dimension (averaged over `k in [8..k_mle]`).
      - `local_pr`: Mean local tangent participation ratio across `k_loc` nearest neighbors.
      - `diff_pr`: Diffusion Map effective dimension (adaptive local bandwidth, `t=1` eigenvalues).
      - `coiling_ratio`: `lin_ed90 / local_pr` (1.0 for flat space, >> 1 for coiled manifold!).
    """
    Xf = _unit_rows(X) if normalize_sphere else X.float()
    N, D = int(Xf.shape[0]), int(Xf.shape[1])
    if N < 12:
        return {"n": N, "error": 1.0}

    # 1. Flat centered PCA spectrum
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(Xc)
    ev = sv.pow(2)
    tot = ev.sum().clamp_min(1e-12)
    cum = torch.cumsum(ev, dim=0) / tot
    lin_ed90 = int(torch.searchsorted(cum, torch.tensor(0.90, device=cum.device)).item()) + 1
    lin_ed95 = int(torch.searchsorted(cum, torch.tensor(0.95, device=cum.device)).item()) + 1
    lin_pr = float(((tot * tot) / ev.pow(2).sum().clamp_min(1e-12)).item())

    # 2. Pairwise distances `[N, N]`
    Dmat = _safe_cdist(Xf)
    k_max = min(max(k_loc, k_mle, 20) + 1, N)
    d_knn, idx_knn = torch.topk(Dmat, k=k_max, dim=1, largest=False)  # [N, k_max], col 0 is self (0)

    # 3. Facco TwoNN estimator (exact CDF fit on `mu = r2 / r1`)
    r1 = d_knn[:, 1].clamp_min(1e-8)
    r2 = d_knn[:, 2].clamp_min(1e-8)
    valid_mu = (d_knn[:, 1] > 1e-6) & (r2 > r1)
    if int(valid_mu.sum().item()) >= 8:
        mu = (r2[valid_mu] / r1[valid_mu]).sort().values
        m_n = int(mu.numel())
        n_keep = max(4, int(round(0.95 * m_n)))
        mu_k = mu[:n_keep]
        F_emp = torch.arange(1, n_keep + 1, device=mu.device, dtype=torch.float32) / float(m_n + 1)
        x_l = torch.log(mu_k).clamp_min(1e-8)
        y_l = -torch.log((1.0 - F_emp).clamp_min(1e-8))
        twonn = float(((x_l * y_l).sum() / (x_l * x_l).sum().clamp_min(1e-12)).item())
    else:
        twonn = float("nan")

    # 4. Levina–Bickel kNN MLE (robust harmonic-mean MacKay–Ghahramani estimator across k=8..k_mle)
    k_lo = min(8, k_max - 2)
    k_hi = min(k_mle, k_max - 1)
    lb_list: List[float] = []
    for kk in range(max(4, k_lo), max(5, k_hi + 1)):
        rk = d_knn[:, kk].clamp_min(1e-8).unsqueeze(1)  # [N, 1]
        rj = d_knn[:, 1:kk].clamp_min(1e-8)            # [N, kk-1]
        ok = (d_knn[:, 1] > 1e-6) & (d_knn[:, kk] > d_knn[:, 1] * (1.0 + 1e-5))
        if int(ok.sum().item()) >= 8:
            log_ratios = torch.log((rk[ok] / rj[ok]).clamp_min(1.0 + 1e-7))
            inv_d = log_ratios.sum(dim=1) / float(max(1, kk - 1))
            mean_inv = float(inv_d.mean().item())
            if mean_inv > 1e-8:
                lb_list.append(1.0 / mean_inv)
    lb_mle = float(sum(lb_list) / len(lb_list)) if lb_list else float("nan")

    # 5. Local tangent participation ratio (`k_loc` neighbors per point)
    kl = min(k_loc, k_max - 1)
    nbr_idx = idx_knn[:, 1 : kl + 1]  # [N, kl]
    # Subsample up to 400 anchors if N is huge so local Gram stays instant (< 0.1s)
    step = max(1, N // 400)
    anc = torch.arange(0, N, step, device=Xf.device)
    nbrs = Xf[nbr_idx[anc]]                               # [M, kl, D]
    nc = nbrs - nbrs.mean(dim=1, keepdim=True)            # [M, kl, D]
    G = torch.bmm(nc, nc.transpose(1, 2))                 # [M, kl, kl]
    tr1 = G.diagonal(dim1=1, dim2=2).sum(dim=-1)
    tr2 = (G * G).sum(dim=(1, 2)).clamp_min(1e-12)
    local_pr = float(((tr1 * tr1) / tr2).mean().item())

    # 6. Diffusion Map effective dimension (adaptive local bandwidth `sigma_i = d(i, k_sig)`)
    k_sig = min(15, k_max - 1)
    sig = d_knn[:, k_sig].clamp_min(1e-6)
    # Build symmetric affinity on <= 800 points so eigendecomp stays fast & exact
    if N > 800:
        sub = torch.linspace(0, N - 1, 800, device=Xf.device).long()
        D_sub = Dmat[sub][:, sub]
        sig_sub = sig[sub]
    else:
        D_sub = Dmat
        sig_sub = sig
    W = torch.exp(-(D_sub * D_sub) / (sig_sub.unsqueeze(1) * sig_sub.unsqueeze(0)).clamp_min(1e-8))
    W.fill_diagonal_(0.0)
    W = 0.5 * (W + W.T)
    deg = W.sum(dim=1).clamp_min(1e-8)
    inv_sqrt_d = deg.rsqrt()
    S_diff = (W * inv_sqrt_d.unsqueeze(1)) * inv_sqrt_d.unsqueeze(0)
    S_diff = 0.5 * (S_diff + S_diff.T)
    lam = torch.linalg.eigvalsh(S_diff).flip(0)  # descending, lam[0] ≈ 1.0
    # Non-trivial diffusion spectrum `lam[1:]` (positive modes) at t=1 -> participation ratio
    pos = lam[1:].clamp_min(0.0)
    e2 = pos.pow(2)
    diff_pr = float(((e2.sum().pow(2)) / e2.pow(2).sum().clamp_min(1e-12)).item())

    return {
        "n": N,
        "lin_ed90": int(lin_ed90),
        "lin_ed95": int(lin_ed95),
        "lin_pr": round(lin_pr, 2),
        "twonn": round(twonn, 2) if math.isfinite(twonn) else None,
        "lb_mle": round(lb_mle, 2) if math.isfinite(lb_mle) else None,
        "local_pr": round(local_pr, 2),
        "diff_pr": round(diff_pr, 2),
        "coiling_ratio": round(float(lin_ed90) / max(local_pr, 1e-6), 2),
    }


def make_synthetic_coiled_manifold(
    N: int,
    d_intr: int,
    D_amb: int,
    n_harm: int = 8,
    seed: int = 777,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates `N` points on a genuine, well-sampled `d_intr`-dimensional coiled/curved manifold
    nonlinearly embedded in `R^{D_amb}` (`lin_ed90 >> d_intr`, true local tangent strictly `d_intr`-D!)
    plus intrinsic latent coords `Z`.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Smooth bounded latent coordinates `Z in [-1, 1]^{d_intr}` (clean uniform sheet, zero aliasing!)
    Z = (torch.rand((N, d_intr), generator=g) * 2.0 - 1.0) * 1.6
    # Smooth coiled nonlinear lift: curl each axis + pairwise couplings across `2*M_freq` ambient dims!
    M_freq = min(D_amb // 2, max(d_intr * n_harm, 24))
    W = torch.randn((d_intr, M_freq), generator=g) / math.sqrt(float(d_intr))
    scales = torch.linspace(1.3, 2.6, M_freq).unsqueeze(0)
    ang = (Z @ W) * scales  # [N, M_freq]
    decay = torch.linspace(1.0, 0.55, M_freq).unsqueeze(0)
    feat = torch.cat([torch.cos(ang) * decay, torch.sin(ang) * decay], dim=1)  # [N, 2*M_freq]
    Q, _ = torch.linalg.qr(torch.randn((D_amb, feat.shape[1]), generator=g), mode="reduced")
    X = feat @ Q.T
    return X, Z


def build_graph_laplacian(X_coords: torch.Tensor, k_nn: int = 8) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Builds exact symmetric normalized kNN Graph Laplacian `L = I - D^{-1/2} W D^{-1/2}`
    on unit-normalized `X_coords [N, D]`. Returns `(L, evals [N], evecs [N, N])` ascending.
    """
    Xu = _unit_rows(X_coords)
    N = int(Xu.shape[0])
    Dmat = _safe_cdist(Xu)
    kk = min(k_nn, N - 1)
    d_k, idx_k = torch.topk(Dmat, k=kk + 1, dim=1, largest=False)
    sig = d_k[:, max(1, kk // 2)].clamp_min(1e-4)  # adaptive local median kNN scale
    W = torch.zeros((N, N), dtype=torch.float32)
    for i in range(N):
        nbrs = idx_k[i, 1 : kk + 1]
        dist_i = d_k[i, 1 : kk + 1]
        w_i = torch.exp(-(dist_i * dist_i) / (sig[i] * sig[nbrs]).clamp_min(1e-6))
        W[i, nbrs] = w_i
    W = 0.5 * (W + W.T)
    W.fill_diagonal_(0.0)
    deg = W.sum(dim=1).clamp_min(1e-8)
    inv_sqrt = deg.rsqrt()
    S = (W * inv_sqrt.unsqueeze(1)) * inv_sqrt.unsqueeze(0)
    L = torch.eye(N, dtype=torch.float32) - 0.5 * (S + S.T)
    L = 0.5 * (L + L.T)
    evals, evecs = torch.linalg.eigh(L)  # ascending: evals[0] == 0 (constant), evals[-1] <= 2 (most jagged)
    return L, evals.clamp_min(0.0), evecs


def laplacian_spectral_profile(
    F_mat: torch.Tensor,
    L: torch.Tensor,
    evecs: torch.Tensor,
    ks: Sequence[int] = (2, 4, 8, 12, 16, 24),
) -> Dict[str, Any]:
    """
    Computes exact normalized Dirichlet roughness (Rayleigh quotient) and cumulative low-frequency
    spectral energy `E(k)` (fraction of centered signal variance inside smoothest `k` eigenfunctions).
    """
    Ff = F_mat.float()
    Fc = Ff - Ff.mean(dim=0, keepdim=True)
    tot_var = float((Fc * Fc).sum().clamp_min(1e-12).item())
    # Exact Rayleigh quotient `tr(Fc^T L Fc) / ||Fc||_F^2` (0 = perfectly constant, ~1 = uncorrelated white noise!)
    roughness = float(((Fc * (L @ Fc)).sum() / tot_var).item())
    # Spectral energy per eigenmode (excluding mode 0 = constant mean since Fc is centered, or using full Ff!)
    # Project `Fc` onto `evecs`: `coeff = evecs^T @ Fc` -> energy_m = ||coeff[m]||^2 / tot_var
    coeff = evecs.T @ Fc  # [N, C]
    mode_e = coeff.pow(2).sum(dim=1) / tot_var  # sums to 1.0!
    cum = torch.cumsum(mode_e, dim=0)
    ek = {f"E_k{k}": round(float(cum[min(k - 1, len(cum) - 1)].item()), 4) for k in ks}
    # Spectral centroid (weighted mean eigenvalue of signal variance)
    evals_diag = (evecs.T @ L @ evecs).diagonal().clamp_min(0.0)
    # Also compute energy ratio in lowest 25% of spectrum vs highest 50% of spectrum
    n_modes = int(len(mode_e))
    low_q = float(cum[max(1, n_modes // 4) - 1].item())
    return {
        "roughness": round(roughness, 4),
        "low_quarter_energy": round(low_q, 4),
        **ek,
    }


def cross_domain_shared_manifold_metrics(
    X_a: torch.Tensor,
    X_b: torch.Tensor,
    d_tan: int = 16,
    k_loc: int = 24,
) -> Dict[str, float]:
    """
    Measures whether Domain B (`X_b`) lives on the EXACT SAME nonlinear coiled manifold as Domain A (`X_a`):
      1. `nn_dist_ratio`: mean distance from `X_b` to nearest point in `X_a` divided by mean within-`X_b`
         1-NN distance (`~1.0` = literally the same manifold; `>> 1.5` = disjoint manifolds!).
      2. `cross_tan_capture`: fraction of `X_b`'s local neighborhood variance captured by the `d_tan`-D
         tangent chart of its nearest anchor in `X_a` (compared against `within_tan_capture` from `X_b`
         itself and `rand_tan_capture` = `d_tan / D`!).
      3. `flat_subspace_ov32`: flat global PCA-32 overlap between `X_a` and `X_b` (for direct contrast!).
    """
    Xa = _unit_rows(X_a)
    Xb = _unit_rows(X_b)
    Na, D = int(Xa.shape[0]), int(Xa.shape[1])
    Nb = int(Xb.shape[0])

    # 1. Cross-domain vs within-domain 1-NN distance
    D_ba = torch.cdist(Xb, Xa, p=2.0)                  # [Nb, Na]
    d_cross, nn_a = D_ba.min(dim=1)                    # [Nb]
    D_bb = _safe_cdist(Xb)
    d_bb_2, idx_bb = torch.topk(D_bb, k=min(k_loc + 1, Nb), dim=1, largest=False)
    d_within = d_bb_2[:, 1]
    nn_ratio = float((d_cross.mean() / d_within.mean().clamp_min(1e-8)).item())

    # 2. Local tangent capture: project `X_b` local deltas onto nearest `X_a` tangent frame vs `X_b`'s own frame
    D_aa = _safe_cdist(Xa)
    kl = min(k_loc, Na - 1, Nb - 1)
    d_eff = min(d_tan, kl - 1)
    _, idx_aa = torch.topk(D_aa, k=kl + 1, dim=1, largest=False)

    # Subsample up to 120 query points in B for exact local tangent projection
    q_step = max(1, Nb // 120)
    q_ids = torch.arange(0, Nb, q_step)
    cross_caps: List[float] = []
    within_caps: List[float] = []
    for qi in q_ids.tolist():
        # Local neighborhood of qi in B (true local displacements in Domain B)
        nb_b = Xb[idx_bb[qi, 1 : kl + 1]]
        db = nb_b - nb_b.mean(dim=0, keepdim=True)  # [kl, D]
        tot_b = float((db * db).sum().clamp_min(1e-12).item())

        # Local tangent frame of qi's nearest point in A
        ai = int(nn_a[qi].item())
        nb_a = Xa[idx_aa[ai, 1 : kl + 1]]
        da = nb_a - nb_a.mean(dim=0, keepdim=True)
        _, _, Vt_a = torch.linalg.svd(da, full_matrices=False)
        Qa = Vt_a[:d_eff, :]  # [d_eff, D]
        proj_a = (db @ Qa.T) @ Qa
        cross_caps.append(float((proj_a * proj_a).sum().item()) / tot_b)

        # Within-B tangent frame (leave-one-out using nearest neighbor in B)
        bi2 = int(idx_bb[qi, 1].item())
        nb_b2 = Xb[idx_bb[bi2, 1 : kl + 1]]
        db2 = nb_b2 - nb_b2.mean(dim=0, keepdim=True)
        _, _, Vt_b = torch.linalg.svd(db2, full_matrices=False)
        Qb = Vt_b[:d_eff, :]
        proj_b = (db @ Qb.T) @ Qb
        within_caps.append(float((proj_b * proj_b).sum().item()) / tot_b)

    # 3. Flat global PCA-32 subspace overlap
    k_ov = min(32, Na - 1, Nb - 1)
    _, _, Va = torch.linalg.svd(Xa - Xa.mean(dim=0, keepdim=True), full_matrices=False)
    _, _, Vb = torch.linalg.svd(Xb - Xb.mean(dim=0, keepdim=True), full_matrices=False)
    M_ov = Va[:k_ov, :] @ Vb[:k_ov, :].T
    flat_ov = float((M_ov * M_ov).sum().item() / float(k_ov))

    return {
        "nn_dist_ratio": round(nn_ratio, 3),
        "cross_tan_capture": round(sum(cross_caps) / max(1, len(cross_caps)), 4),
        "within_tan_capture": round(sum(within_caps) / max(1, len(within_caps)), 4),
        "cross_vs_within_tan_ratio": round((sum(cross_caps) / max(1e-8, sum(within_caps))), 4),
        "flat_pca32_overlap": round(flat_ov, 4),
    }


# ---------------------------------------------------------------------------
# 2. Curated Broad Concept Words, Zero-Overlap Entities & Multi-Step Chains
# ---------------------------------------------------------------------------

CONCEPT_DOMAINS: Dict[str, List[str]] = {
    "verbs_actions": [
        "move", "push", "pull", "build", "break", "grow", "shrink", "divide", "combine", "rotate",
        "carry", "throw", "catch", "measure", "compare", "create", "destroy", "search", "find", "solve",
    ],
    "logic_relations": [
        "if", "then", "because", "therefore", "unless", "although", "equal", "greater", "less", "same",
        "different", "opposite", "always", "never", "some", "every", "none", "only", "both", "either",
    ],
    "math_quantities": [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "hundred", "half", "double", "sum", "ratio", "angle", "curve", "line", "point",
    ],
    "physical_objects": [
        "stone", "water", "fire", "wind", "wood", "iron", "glass", "paper", "wheel", "bridge",
        "door", "window", "table", "chair", "knife", "bottle", "rope", "mirror", "clock", "lamp",
    ],
    "living_things": [
        "tree", "flower", "grass", "seed", "root", "bird", "fish", "horse", "wolf", "bear",
        "spider", "ant", "whale", "snake", "frog", "eagle", "deer", "sheep", "bee", "coral",
    ],
    "qualities": [
        "hot", "cold", "heavy", "light", "fast", "slow", "hard", "soft", "sharp", "smooth",
        "bright", "dark", "loud", "quiet", "sweet", "bitter", "dry", "wet", "deep", "narrow",
    ],
    "space_time": [
        "above", "below", "inside", "outside", "near", "far", "left", "right", "north", "south",
        "before", "after", "during", "morning", "night", "winter", "summer", "moment", "future", "past",
    ],
    "abstract_ideas": [
        "truth", "error", "cause", "effect", "rule", "pattern", "choice", "order", "chance", "value",
        "memory", "thought", "idea", "reason", "proof", "limit", "change", "balance", "energy", "force",
    ],
    "code_structure": [
        "loop", "branch", "array", "index", "stack", "queue", "graph", "node", "edge", "tree",
        "value", "type", "string", "bool", "input", "output", "return", "state", "token", "scope",
    ],
    "food_nature": [
        "apple", "bread", "milk", "salt", "honey", "grain", "fruit", "river", "ocean", "mountain",
        "valley", "island", "desert", "forest", "cloud", "rain", "snow", "storm", "sun", "moon",
    ],
    "human_roles": [
        "teacher", "student", "doctor", "builder", "writer", "painter", "sailor", "farmer", "judge", "guard",
        "friend", "stranger", "parent", "child", "leader", "worker", "helper", "speaker", "listener", "runner",
    ],
    "body_senses": [
        "hand", "eye", "ear", "voice", "breath", "heart", "brain", "bone", "skin", "step",
        "sight", "sound", "touch", "taste", "smell", "pain", "sleep", "dream", "smile", "fear",
    ],
}

# 48 real countries (0% overlap with held-out Peru, Ecuador, Japan, Brazil, France, Germany, Taiwan!)
# Tuple: (country, capital, continent)
COUNTRIES_48: List[Tuple[str, str, str]] = [
    ("Italy", "Rome", "Europe"),
    ("Greece", "Athens", "Europe"),
    ("Norway", "Oslo", "Europe"),
    ("Sweden", "Stockholm", "Europe"),
    ("Spain", "Madrid", "Europe"),
    ("Portugal", "Lisbon", "Europe"),
    ("Austria", "Vienna", "Europe"),
    ("Poland", "Warsaw", "Europe"),
    ("Belgium", "Brussels", "Europe"),
    ("Denmark", "Copenhagen", "Europe"),
    ("Finland", "Helsinki", "Europe"),
    ("Ireland", "Dublin", "Europe"),
    ("Hungary", "Budapest", "Europe"),
    ("Romania", "Bucharest", "Europe"),
    ("Croatia", "Zagreb", "Europe"),
    ("Serbia", "Belgrade", "Europe"),
    ("Bulgaria", "Sofia", "Europe"),
    ("Slovakia", "Bratislava", "Europe"),
    ("Switzerland", "Bern", "Europe"),
    ("Netherlands", "Amsterdam", "Europe"),
    ("Iceland", "Reykjavik", "Europe"),
    ("Ukraine", "Kyiv", "Europe"),
    ("Egypt", "Cairo", "Africa"),
    ("Kenya", "Nairobi", "Africa"),
    ("Nigeria", "Abuja", "Africa"),
    ("Morocco", "Rabat", "Africa"),
    ("Ghana", "Accra", "Africa"),
    ("Ethiopia", "Addis", "Africa"),
    ("Algeria", "Algiers", "Africa"),
    ("Tunisia", "Tunis", "Africa"),
    ("Senegal", "Dakar", "Africa"),
    ("Tanzania", "Dodoma", "Africa"),
    ("Chile", "Santiago", "South America"),
    ("Colombia", "Bogota", "South America"),
    ("Argentina", "Buenos", "South America"),
    ("Uruguay", "Montevideo", "South America"),
    ("Paraguay", "Asuncion", "South America"),
    ("Bolivia", "Sucre", "South America"),
    ("Mexico", "Mexico", "North America"),
    ("Canada", "Ottawa", "North America"),
    ("Cuba", "Havana", "North America"),
    ("Panama", "Panama", "North America"),
    ("Thailand", "Bangkok", "Asia"),
    ("Vietnam", "Hanoi", "Asia"),
    ("Indonesia", "Jakarta", "Asia"),
    ("Malaysia", "Kuala", "Asia"),
    ("India", "New", "Asia"),
    ("Vietnam", "Hanoi", "Asia"),  # replaced cleanly below if dup
]
# Fix duplicate Vietnam -> replace last entry with Philippines cleanly
COUNTRIES_48[-1] = ("Philippines", "Manila", "Asia")
# Also remove Canada if Ottawa is in HELDOUT_BAN -> replace with Jamaica / Kingston!
COUNTRIES_48 = [
    ("Jamaica", "Kingston", "North America") if c == "Canada" else (c, cap, cont)
    for (c, cap, cont) in COUNTRIES_48
]

FICT_COUNTRIES_16: List[str] = [
    "Vexlar", "Talmor", "Keldor", "Zorvath", "Brelon", "Marnix", "Dolvir", "Selnor",
    "Quenra", "Vordak", "Thalix", "Corven", "Pelmar", "Nolvia", "Dravenia", "Ostran",
]

PROPER_TRIVIA_WORDS: List[str] = [
    # Countries & capitals (disjoint from held-out)
    *[c for c, _, _ in COUNTRIES_48],
    *[cap for _, cap, _ in COUNTRIES_48 if cap not in ("New", "Mexico", "Panama", "Buenos", "Addis", "Kuala")],
    # Historical figures, authors, scientists, cities, landmarks (all disjoint from held-out)
    "Newton", "Euler", "Gauss", "Darwin", "Curie", "Tesla", "Galileo", "Aristotle", "Plato", "Euclid",
    "Archimedes", "Kepler", "Faraday", "Maxwell", "Planck", "Bohr", "Fermi", "Turing", "Lovelace", "Pasteur",
    "Mozart", "Beethoven", "Bach", "Chopin", "Vivaldi", "Verdi", "Picasso", "Monet", "Rembrandt", "Vermeer",
    "Dante", "Homer", "Virgil", "Tolstoy", "Dickens", "Austen", "Melville", "Kafka", "Cervantes", "Goethe",
    "Napoleon", "Caesar", "Cleopatra", "Hannibal", "Saladin", "Charlemagne", "Lincoln", "Churchill", "Gandhi", "Mandela",
    "Venice", "Florence", "Milan", "Naples", "Seville", "Toledo", "Porto", "Lyon", "Marseille", "Munich",
    "Hamburg", "Zurich", "Geneva", "Antwerp", "Ghent", "Krakow", "Gdansk", "Prague", "Salzburg", "Innsbruck",
    "Istanbul", "Alexandria", "Casablanca", "Marrakesh", "Lagos", "Kampala", "Lusaka", "Harare", "Windhoek", "Gaborone",
    "Mumbai", "Delhi", "Kolkata", "Chennai", "Lahore", "Karachi", "Dhaka", "Colombo", "Kathmandu", "Yangon",
    "Saigon", "Singapore", "Cebu", "Davao", "Seoul", "Busan", "Osaka", "Kyoto", "Nagoya", "Sapporo",
    "Sydney", "Melbourne", "Brisbane", "Perth", "Auckland", "Wellington", "Toronto", "Montreal", "Vancouver", "Calgary",
    "Chicago", "Boston", "Seattle", "Denver", "Austin", "Miami", "Atlanta", "Detroit", "Phoenix", "Portland",
    "Everest", "Kilimanjaro", "Alps", "Andes", "Himalayas", "Pyrenees", "Danube", "Rhine", "Nile", "Amazon",
    "Sahara", "Gobi", "Kalahari", "Atacama", "Patagonia", "Siberia", "Tuscany", "Bavaria", "Catalonia", "Normandy",
    "Colosseum", "Parthenon", "Alhambra", "Stonehenge", "Acropolis", "Louvre", "Kremlin", "Vatican", "Petra", "Angkor",
]

# 16 Long Multi-Step Reasoning Prompts (4 unrelated domains x 4 prompts; model writes ~180 tokens & reads itself!)
LONG_REASONING_PROMPTS: List[Tuple[str, str, str]] = [
    # Domain 1: Multi-step Algebra & Arithmetic Derivations
    ("math", "math_1", "Solve step by step and show every intermediate calculation: A tank holds 420 liters. Pump A adds 18 liters per minute while Pump B removes 7 liters per minute. After 15 minutes, Pump B shuts off and Pump A runs for 8 more minutes. How many liters are in the tank at the end?"),
    ("math", "math_2", "Solve step by step and show every calculation: Find three consecutive odd integers such that three times the smallest plus twice the largest equals 149. Check your final numbers by plugging them back in."),
    ("math", "math_3", "Solve step by step: A train leaves Station X at 08:15 traveling at 64 km/h. Another train leaves Station Y, which is 432 km away, at 09:00 traveling toward Station X at 80 km/h. At what exact time do they meet, and how far from Station X?"),
    ("math", "math_4", "Compute step by step: Start with the number 17. Repeat this rule 6 times: if the number is odd, multiply by 3 and subtract 1; if even, divide by 2 and add 5. Show every step cleanly."),

    # Domain 2: Multi-Hop Deductive Logic Proofs
    ("logic", "logic_1", "Solve step by step: Five friends (Ana, Ben, Cleo, Dan, Eva) sit in a row of 5 seats numbered 1 to 5. Ana is not at either end. Ben sits immediately to the left of Cleo. Dan sits in seat 5. Eva sits to the left of Ana. Determine the exact seating order and verify every clue."),
    ("logic", "logic_2", "Prove step by step: Every blix is a crin. No crin is a dorn. All frels are blixes. Some gorns are dorns. Determine with proof whether (a) any frel can be a dorn, (b) every gorn is non-blix, and (c) some gorns are not crins."),
    ("logic", "logic_3", "Solve step by step: Three boxes are labeled APPLES, ORANGES, and MIXED, and every label is wrong. You draw one fruit from the box labeled MIXED and it is an apple. Deduce the true contents of all three boxes with full justification."),
    ("logic", "logic_4", "Solve step by step: On an island, knights always tell the truth and knaves always lie. Person A says 'At least one of us is a knave.' Person B says 'A and C are of the same type.' Person C says 'B is a knave.' Determine who is a knight and who is a knave."),

    # Domain 3: Multi-Step Python Code Execution Traces
    ("code", "code_1", "Trace the following Python code line by line, showing the value of every variable after each iteration:\n```python\narr = [3, 1, 4, 1, 5, 9]\nacc = 0\nfor i, x in enumerate(arr):\n    if x % 2 == 1:\n        acc += x * (i + 1)\n    else:\n        acc -= x // 2\nprint(acc)\n```"),
    ("code", "code_2", "Trace this recursive Python function step by step, listing every call and return value:\n```python\ndef f(n):\n    if n <= 1:\n        return 2\n    if n % 2 == 0:\n        return f(n // 2) + n\n    return f(n - 1) * 2 - 1\nprint(f(7))\n```"),
    ("code", "code_3", "Trace this Python dictionary and stack simulation step by step and show the final output:\n```python\nops = ['push 4', 'push 7', 'add', 'push 3', 'mul', 'push 5', 'sub']\nst = []\nfor op in ops:\n    p = op.split()\n    if p[0] == 'push': st.append(int(p[1]))\n    elif p[0] == 'add': st.append(st.pop() + st.pop())\n    elif p[0] == 'mul': st.append(st.pop() * st.pop())\n    elif p[0] == 'sub': b, a = st.pop(), st.pop(); st.append(a - b)\nprint(st)\n```"),
    ("code", "code_4", "Trace this graph BFS traversal step by step showing queue and visited set at every iteration:\n```python\ng = {'A':['B','C'], 'B':['D'], 'C':['D','E'], 'D':['F'], 'E':['F'], 'F':[]}\nq, vis, dist = ['A'], {'A'}, {'A': 0}\nwhile q:\n    u = q.pop(0)\n    for v in g[u]:\n        if v not in vis:\n            vis.add(v); dist[v] = dist[u] + 1; q.append(v)\nprint(dist)\n```"),

    # Domain 4: Multi-Hop Open-Book Reading Comprehension & Derivation
    ("reading", "read_1", "Read the notes carefully and reason step by step:\n- The Red Key opens the North Vault.\n- The Blue Key opens the West Lab.\n- Inside the North Vault is the Silver Ledger and a map pointing to the East Tower.\n- Only someone holding the Silver Ledger may enter the South Archive.\n- Mira starts with the Red Key and trades the map for the Blue Key.\nQuestion: Can Mira enter both the West Lab and the South Archive? Explain every step."),
    ("reading", "read_2", "Read the schedule carefully and deduce step by step:\n- Workshop A runs 09:00-10:30 in Room 2.\n- Workshop B requires attending Workshop A first and runs 11:00-12:30 in Room 4.\n- Workshop C runs 10:00-11:30 in Room 1.\n- Workshop D runs 13:00-14:00 in Room 2 and requires either B or C.\n- Every room transfer takes 15 minutes.\nQuestion: What is the maximum number of workshops Liam can complete, and in what order?"),
    ("reading", "read_3", "Read the rules carefully and reason step by step:\n- In Market V, 1 gold = 4 silver, 1 silver = 3 copper, and 2 copper = 5 tin.\n- A lantern costs 2 silver and 3 copper.\n- A compass costs 1 gold minus 2 silver.\n- Nadia has 1 gold, 1 silver, and 10 tin.\nQuestion: Convert everything to copper (or tin), determine if Nadia can buy both items, and compute her exact leftover amount."),
    ("reading", "read_4", "Read the chain of dependencies carefully and trace step by step:\n- Module P fails if Sensor 1 reads below 10.\n- Module Q fails if Module P fails OR Battery is below 20%.\n- Module R stays active only if Module Q works AND Coolant flow exceeds 5.\n- Today: Sensor 1 reads 12, Battery is 18%, Coolant flow is 7.\nQuestion: Determine the exact status (active or failed) of Modules P, Q, and R and explain which single repair would restore Module R."),
]


def _assert_clean_strings(strings: Sequence[str]) -> None:
    for s in strings:
        sl = s.lower()
        for bad in ROOM4_BAN:
            assert bad not in sl, f"ROOM4 VIOLATION: {bad!r} in {s!r}"


# ---------------------------------------------------------------------------
# 3. Residual Capture Hook (Lightweight, Read-Only, Exact Milestones)
# ---------------------------------------------------------------------------

class MilestoneCaptureHooks(OperatorHooks):
    """Read-only hook capturing mean residual `h_L [B, T, D]` at milestone layers."""

    def __init__(self, layers: Sequence[int]) -> None:
        self.name = "milestone_capture"
        self.layers = set(int(x) for x in layers)
        self.needs_layer_residuals = True
        self.captured: Dict[int, torch.Tensor] = {}

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        if int(L) in self.layers:
            B, T, hd = h_4d.shape
            D = hd // 4
            # Mean across HC=4 lanes matches engine residual readout scale cleanly
            self.captured[int(L)] = h_4d.view(B, T, 4, D).mean(dim=2).detach().cpu().to(torch.float16)


def capture_last_token_states(
    engine: Qwen4BF16Engine,
    prompts: Sequence[str],
    milestones: Sequence[int] = (0, 10, 20, 30),
    chunk_size: int = 32,
    return_logits: bool = False,
) -> Dict[str, Any]:
    """
    Runs pure-BF16 forward passes over `prompts` and captures exact last-token states at
    `milestones` + `L40 (h_fin)` (plus optional exact `logits [N, V]`).
    """
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids_list = [tok.encode(format_neutral_user(p), add_special_tokens=False) for p in prompts]
    N = len(ids_list)
    D = engine.D
    out_layers: Dict[int, List[torch.Tensor]] = {int(L): [] for L in milestones}
    out_fin: List[torch.Tensor] = []
    out_logits: List[torch.Tensor] = []

    for s in range(0, N, chunk_size):
        chunk = ids_list[s : s + chunk_size]
        max_t = max(len(x) for x in chunk)
        B = len(chunk)
        pt = torch.full((B, max_t), pad_id, dtype=torch.long, device=engine.device)
        am = torch.zeros((B, max_t), dtype=torch.long, device=engine.device)
        last_pos = []
        for i, seq in enumerate(chunk):
            pt[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=engine.device)
            am[i, : len(seq)] = 1
            last_pos.append(len(seq) - 1)
        pos_t = torch.tensor(last_pos, dtype=torch.long)
        row_t = torch.arange(B, dtype=torch.long)

        hk = MilestoneCaptureHooks(milestones)
        res = engine.forward_batch(pt, am, hooks=hk, exact_m1=False, need_stats=False)
        for L in milestones:
            hL = hk.captured[int(L)]  # [B, T, D] on CPU fp16
            out_layers[int(L)].append(hL[row_t, pos_t, :].float())
        h_fin = res["h_fin"].detach().cpu()  # [B, T, D]
        h_last = h_fin[row_t, pos_t, :].float()
        out_fin.append(h_last)
        if return_logits:
            lg = F.linear(h_last.to(device=engine.device, dtype=engine.dtype), engine.lm_head_weight).float().cpu()
            out_logits.append(lg)

    out: Dict[str, Any] = {f"L{L}": torch.cat(v, dim=0) for L, v in out_layers.items()}
    out["L40"] = torch.cat(out_fin, dim=0)
    if return_logits:
        out["logits"] = torch.cat(out_logits, dim=0)
    return out


# ---------------------------------------------------------------------------
# 4. Blackwell Pure-BF16 Execution (All 3 First-Principles Tests!)
# ---------------------------------------------------------------------------

def run_blackwell(cache_dir: Path, out_dir: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)

    print(f"[{PHASE_TAG}] Loading pure unquantized BF16 Qwen4-35B-A3B (PLE=OFF)...", flush=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    tok = engine.tokenizer
    D = engine.D  # 2048

    # =========================================================================
    # TEST 1: BROAD VOCABULARY & CONTEXTUAL DEFINITION GEOMETRY
    # =========================================================================
    t1 = time.time()
    print(f"\n[{PHASE_TAG}] === TEST 1: Broad Vocabulary & Contextual Definition Geometry ===", flush=True)

    # 1A. Collect 1,500 broad general English lowercase single-token words directly from tokenizer
    word_re = re.compile(r"^ [a-z]{4,12}$")
    ban_set = set(ROOM4_BAN) | set(HELDOUT_BAN)
    broad_ids: List[int] = []
    broad_words: List[str] = []
    vocab_size = int(engine.embed_tokens.weight.shape[0])
    # Deterministic stride across vocab so we sample evenly across frequency tiers (not just top-1500!)
    cand_ids = list(range(100, min(vocab_size, 150000)))
    for tid in cand_ids:
        s = tok.decode([tid])
        if word_re.match(s):
            w = s.strip()
            if w not in ban_set:
                broad_ids.append(tid)
                broad_words.append(w)
    # Deterministic subsample to exactly 1,500 general English words spanning the entire vocabulary
    stride_b = max(1, len(broad_ids) // 1500)
    broad_ids = broad_ids[::stride_b][:1500]
    broad_words = broad_words[::stride_b][:1500]

    # 1B. Curated 240 concept words across 12 domains (1-token verified)
    curated_words: List[str] = []
    curated_ids: List[int] = []
    seen_w = set()
    for dom, wlist in CONCEPT_DOMAINS.items():
        for w in wlist:
            if w in seen_w or w.lower() in ban_set:
                continue
            enc = tok.encode(" " + w, add_special_tokens=False)
            if len(enc) == 1:
                seen_w.add(w)
                curated_words.append(w)
                curated_ids.append(enc[0])

    # 1C. Proper-noun trivia entities (1-token verified, 0% held-out overlap)
    trivia_words: List[str] = []
    trivia_ids: List[int] = []
    seen_t = set()
    for w in PROPER_TRIVIA_WORDS:
        wl = w.lower()
        if wl in seen_t or wl in ban_set:
            continue
        enc = tok.encode(" " + w, add_special_tokens=False)
        if len(enc) == 1:
            seen_t.add(wl)
            trivia_words.append(w)
            trivia_ids.append(enc[0])

    _assert_clean_strings(broad_words + curated_words + trivia_words)
    print(
        f"  Sampled tokens: broad_english={len(broad_ids)}, curated_concepts={len(curated_ids)}, "
        f"proper_trivia={len(trivia_ids)}",
        flush=True,
    )

    # Standalone table vectors (`embed_tokens` & `lm_head`) on CPU FP32
    E_emb = engine.embed_tokens.weight.detach().float().cpu()
    E_lm = engine.lm_head_weight.detach().float().cpu()

    g_null = torch.Generator(device="cpu").manual_seed(2026)
    X_gauss_1500 = torch.randn((len(broad_ids), D), generator=g_null)
    X_gauss_220 = torch.randn((len(curated_ids), D), generator=g_null)
    X_coil16_1500, _ = make_synthetic_coiled_manifold(len(broad_ids), d_intr=16, D_amb=D, n_harm=24, seed=2026)
    X_coil16_220, _ = make_synthetic_coiled_manifold(len(curated_ids), d_intr=16, D_amb=D, n_harm=24, seed=2027)

    test1_vocab: Dict[str, Any] = {
        "embed_broad_1500": measure_manifold_geometry(E_emb[broad_ids], normalize_sphere=True),
        "embed_curated_concepts": measure_manifold_geometry(E_emb[curated_ids], normalize_sphere=True),
        "embed_proper_trivia": measure_manifold_geometry(E_emb[trivia_ids], normalize_sphere=True),
        "lmhead_broad_1500": measure_manifold_geometry(E_lm[broad_ids], normalize_sphere=True),
        "lmhead_curated_concepts": measure_manifold_geometry(E_lm[curated_ids], normalize_sphere=True),
        "lmhead_proper_trivia": measure_manifold_geometry(E_lm[trivia_ids], normalize_sphere=True),
        "ruler_gauss_2048D_n1500": measure_manifold_geometry(X_gauss_1500, normalize_sphere=True),
        "ruler_gauss_2048D_n220": measure_manifold_geometry(X_gauss_220, normalize_sphere=True),
        "ruler_coiled_16D_n1500": measure_manifold_geometry(X_coil16_1500, normalize_sphere=True),
        "ruler_coiled_16D_n220": measure_manifold_geometry(X_coil16_220, normalize_sphere=True),
    }
    for k, v in test1_vocab.items():
        print(
            f"  [VOCAB {k:26s}] n={v['n']:4d} | LinED90={v['lin_ed90']:4d} LinPR={v['lin_pr']:6.1f} | "
            f"TwoNN={str(v['twonn']):>6s} LB_MLE={str(v['lb_mle']):>6s} LocPR={v['local_pr']:5.2f} "
            f"DiffPR={v['diff_pr']:5.2f} | Coil={v['coiling_ratio']:5.2f}x",
            flush=True,
        )

    # 1D. Live contextual definition thoughts (`"Briefly define the concept: {w}."`)
    # Use 240 curated concept words + 160 random broad English words (400 diverse concepts!) vs 120 proper-noun trivia!
    def_concepts = curated_words[:240] + broad_words[:: max(1, len(broad_words) // 160)][:160]
    def_trivia = trivia_words[:120]
    p_def_c = [f"Briefly define the word '{w}' in plain terms." for w in def_concepts]
    p_def_t = [f"Briefly describe '{w}' in plain terms." for w in def_trivia]
    cap_c = capture_last_token_states(engine, p_def_c, milestones=(0, 10, 20, 30), chunk_size=32)
    cap_t = capture_last_token_states(engine, p_def_t, milestones=(0, 10, 20, 30), chunk_size=32)

    test1_live: Dict[str, Any] = {}
    for L_key in ("L10", "L20", "L30", "L40"):
        gc = measure_manifold_geometry(cap_c[L_key], normalize_sphere=True)
        # Also sample-size matched (n=120) concepts vs trivia so N is 100% identical!
        gc_m = measure_manifold_geometry(cap_c[L_key][: len(def_trivia)], normalize_sphere=True)
        gt = measure_manifold_geometry(cap_t[L_key], normalize_sphere=True)
        test1_live[L_key] = {"concepts_400": gc, "concepts_matched_120": gc_m, "trivia_120": gt}
        print(
            f"  [LIVE DEF {L_key}] Concepts(400): LinED90={gc['lin_ed90']:3d} TwoNN={gc['twonn']} LB={gc['lb_mle']} "
            f"LocPR={gc['local_pr']} Coil={gc['coiling_ratio']}x | Matched(120) C vs T: "
            f"TwoNN({gc_m['twonn']} vs {gt['twonn']}) LB({gc_m['lb_mle']} vs {gt['lb_mle']}) "
            f"LocPR({gc_m['local_pr']} vs {gt['local_pr']}) ED90({gc_m['lin_ed90']} vs {gt['lin_ed90']})",
            flush=True,
        )
    t_test1 = round(time.time() - t1, 2)

    # =========================================================================
    # TEST 2: LONG MULTI-STEP REASONING CHAIN CONSTANCY & CROSS-DOMAIN SHARING
    # =========================================================================
    t2 = time.time()
    print(f"\n[{PHASE_TAG}] === TEST 2: Long Multi-Step Reasoning Chains (Token 1 -> 180) ===", flush=True)
    _assert_clean_strings([p for _, _, p in LONG_REASONING_PROMPTS])
    chain_pids = [tok.encode(format_neutral_user(p), add_special_tokens=False) for _, _, p in LONG_REASONING_PROMPTS]
    chain_caps = [180] * len(chain_pids)
    gen_txts, gen_gids, _, _, _ = engine.greedy_generate_batch(chain_pids, chain_caps, hooks=None, exact_m1=False)
    print(
        f"  Generated {len(gen_gids)} chains | lengths={[len(g) for g in gen_gids]} (mean={sum(len(g) for g in gen_gids)/len(gen_gids):.1f} toks)",
        flush=True,
    )

    # Forward full `(prompt + generated)` chains in ONE batch to capture EVERY generated token's residual!
    full_seqs = [p + g for p, g in zip(chain_pids, gen_gids)]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    max_len = max(len(s) for s in full_seqs)
    B_ch = len(full_seqs)
    pt_ch = torch.full((B_ch, max_len), pad_id, dtype=torch.long, device=engine.device)
    am_ch = torch.zeros((B_ch, max_len), dtype=torch.long, device=engine.device)
    for i, seq in enumerate(full_seqs):
        pt_ch[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=engine.device)
        am_ch[i, : len(seq)] = 1

    hk_ch = MilestoneCaptureHooks((10, 20, 30))
    res_ch = engine.forward_batch(pt_ch, am_ch, hooks=hk_ch, exact_m1=False, need_stats=False)
    chain_states: Dict[str, List[torch.Tensor]] = {k: [] for k in ("L10", "L20", "L30", "L40")}
    chain_domains = [dom for dom, _, _ in LONG_REASONING_PROMPTS]
    h_fin_ch = res_ch["h_fin"].detach().cpu().float()
    for i, (p, g) in enumerate(zip(chain_pids, gen_gids)):
        start_i = len(p)
        end_i = start_i + len(g)
        for L in (10, 20, 30):
            chain_states[f"L{L}"].append(hk_ch.captured[L][i, start_i:end_i, :].float())
        chain_states["L40"].append(h_fin_ch[i, start_i:end_i, :])

    test2_res: Dict[str, Any] = {
        "chain_lengths": {cid: len(g) for (_, cid, _), g in zip(LONG_REASONING_PROMPTS, gen_gids)},
        "sample_snippets": {cid: txt[:140] for (_, cid, _), txt in zip(LONG_REASONING_PROMPTS, gen_txts[:4])},
        "constancy_by_layer": {},
        "cross_domain_sharing": {},
        "single_chain_ribbon_dim": {},
    }

    for L_key in ("L10", "L20", "L30", "L40"):
        seq_list = chain_states[L_key]
        # Quartiles along the chain (sample-size matched to 400 tokens each!)
        buckets: Dict[str, List[torch.Tensor]] = {"q1_t0_45": [], "q2_t45_90": [], "q3_t90_135": [], "q4_t135_180": [], "all_pooled": []}
        for X_c in seq_list:
            T_c = int(X_c.shape[0])
            buckets["all_pooled"].append(X_c)
            if T_c >= 45:
                buckets["q1_t0_45"].append(X_c[:45])
            if T_c >= 90:
                buckets["q2_t45_90"].append(X_c[45:90])
            if T_c >= 135:
                buckets["q3_t90_135"].append(X_c[90:135])
            if T_c >= 150:
                buckets["q4_t135_180"].append(X_c[135:])
        const_L: Dict[str, Any] = {}
        for bname, lst in buckets.items():
            if not lst:
                continue
            X_cat = torch.cat(lst, dim=0)
            # Also report exact size-matched subsample `n = 400` so `all_pooled` vs quartiles have IDENTICAL N!
            if X_cat.shape[0] > 400:
                idx_400 = torch.linspace(0, X_cat.shape[0] - 1, 400).long()
                X_m = X_cat[idx_400]
            else:
                X_m = X_cat
            const_L[bname] = measure_manifold_geometry(X_m, normalize_sphere=True)
        # Single-chain intrinsic dimension (mean over the 16 individual chains)
        single_dims = [measure_manifold_geometry(X_c, normalize_sphere=True) for X_c in seq_list if X_c.shape[0] >= 60]
        test2_res["single_chain_ribbon_dim"][L_key] = {
            "mean_lin_ed90": round(sum(d["lin_ed90"] for d in single_dims) / len(single_dims), 1),
            "mean_twonn": round(sum(d["twonn"] for d in single_dims if d["twonn"] is not None) / len(single_dims), 2),
            "mean_lb_mle": round(sum(d["lb_mle"] for d in single_dims if d["lb_mle"] is not None) / len(single_dims), 2),
            "mean_local_pr": round(sum(d["local_pr"] for d in single_dims) / len(single_dims), 2),
            "mean_coiling": round(sum(d["coiling_ratio"] for d in single_dims) / len(single_dims), 2),
        }
        test2_res["constancy_by_layer"][L_key] = const_L

        # Cross-domain shared manifold test (`math`, `logic`, `code`, `reading`)
        by_dom: Dict[str, torch.Tensor] = {}
        for dname in ("math", "logic", "code", "reading"):
            xs = [seq_list[i] for i, dm in enumerate(chain_domains) if dm == dname]
            by_dom[dname] = torch.cat(xs, dim=0)
        cd_pairs: Dict[str, Any] = {}
        doms = ("math", "logic", "code", "reading")
        for i in range(len(doms)):
            for j in range(i + 1, len(doms)):
                cd_pairs[f"{doms[i]}_vs_{doms[j]}"] = cross_domain_shared_manifold_metrics(by_dom[doms[i]], by_dom[doms[j]], d_tan=16)
        # Random-Gaussian cross-domain null ruler
        X_g1 = torch.randn((400, D), generator=g_null)
        X_g2 = torch.randn((400, D), generator=g_null)
        cd_pairs["ruler_random_gauss"] = cross_domain_shared_manifold_metrics(X_g1, X_g2, d_tan=16)
        test2_res["cross_domain_sharing"][L_key] = cd_pairs

        q1 = const_L["q1_t0_45"]
        q4 = const_L.get("q4_t135_180", const_L["q3_t90_135"])
        ap = const_L["all_pooled"]
        sc = test2_res["single_chain_ribbon_dim"][L_key]
        mean_nnr = sum(v["nn_dist_ratio"] for k, v in cd_pairs.items() if not k.startswith("ruler")) / 6.0
        mean_ct = sum(v["cross_tan_capture"] for k, v in cd_pairs.items() if not k.startswith("ruler")) / 6.0
        mean_wt = sum(v["within_tan_capture"] for k, v in cd_pairs.items() if not k.startswith("ruler")) / 6.0
        mean_ov = sum(v["flat_pca32_overlap"] for k, v in cd_pairs.items() if not k.startswith("ruler")) / 6.0
        print(
            f"  [CHAIN {L_key}] 1-Chain(TwoNN={sc['mean_twonn']}, LB={sc['mean_lb_mle']}, LocPR={sc['mean_local_pr']}, ED90={sc['mean_lin_ed90']}) | "
            f"Q1->Q4->All(n=400): TwoNN({q1['twonn']}->{q4['twonn']}->{ap['twonn']}) "
            f"LB({q1['lb_mle']}->{q4['lb_mle']}->{ap['lb_mle']}) ED90({q1['lin_ed90']}->{q4['lin_ed90']}->{ap['lin_ed90']}) | "
            f"CrossDom: NNratio={mean_nnr:.2f}x TanCap={mean_ct:.3f}/{mean_wt:.3f} FlatOv32={mean_ov:.3f}",
            flush=True,
        )
    t_test2 = round(time.time() - t2, 2)

    # =========================================================================
    # TEST 3: GRAPH LAPLACIAN FREQUENCY SPECTRUM (SMOOTH REASONING VS JAGGED TRIVIA!)
    # =========================================================================
    t3 = time.time()
    print(f"\n[{PHASE_TAG}] === TEST 3: Graph Laplacian Frequency Split (Smooth Reasoning vs Jagged Trivia) ===", flush=True)

    c_names = [c for c, _, _ in COUNTRIES_48]
    c_caps = [cap for _, cap, _ in COUNTRIES_48]
    c_conts = [cont for _, _, cont in COUNTRIES_48]
    _assert_clean_strings(c_names + c_caps + FICT_COUNTRIES_16)

    # Entity meaning coordinates (`G_ent`): standalone definition thoughts `"Briefly define '{X}'."`
    p_ent_def = [f"Briefly describe the country {c}." for c in c_names]
    cap_ent_def = capture_last_token_states(engine, p_ent_def, milestones=(10, 20), chunk_size=24)

    # 5 matched tasks on the EXACT SAME 48 countries (+ 16 fictional twins + 48 arithmetic years!)
    p_t_cat = [f"Is {c} a country or a fruit? Reply with only one word." for c in c_names]
    p_t_cont = [f"Which continent is {c} located in? Reply with only the continent name." for c in c_names]
    p_t_ob_ord = [f"Note: {c} has code {20 + i}. Question: What is the code for {c}? Reply with only the number." for i, c in enumerate(c_names)]
    # Shuffled open-book binding (8 distinct codes repeated across countries so nearby prompts share code in h_in!)
    shuf_codes = [17, 29, 43, 58, 64, 71, 83, 95]
    p_t_ob_shuf = [f"Note: {c} has code {shuf_codes[(i * 5 + 3) % len(shuf_codes)]}. Question: What is the code for {c}? Reply with only the number." for i, c in enumerate(c_names)]
    p_t_triv = [f"What is the capital city of {c}? Reply with only the city name." for c in c_names]
    p_t_fict = [f"What is the capital city of {f}? Reply with only the city name." for f in FICT_COUNTRIES_16]
    p_t_arith = [f"What is {1872 + i} + 28? Reply with only the number." for i in range(48)]

    res_tasks: Dict[str, Dict[str, Any]] = {
        "cat_def": capture_last_token_states(engine, p_t_cat, milestones=(4, 20), chunk_size=24, return_logits=True),
        "continent": capture_last_token_states(engine, p_t_cont, milestones=(4, 20), chunk_size=24, return_logits=True),
        "ob_ordered": capture_last_token_states(engine, p_t_ob_ord, milestones=(4, 20), chunk_size=24, return_logits=True),
        "ob_shuffled": capture_last_token_states(engine, p_t_ob_shuf, milestones=(4, 20), chunk_size=24, return_logits=True),
        "trivia_cap": capture_last_token_states(engine, p_t_triv, milestones=(4, 20), chunk_size=24, return_logits=True),
        "fict_cap": capture_last_token_states(engine, p_t_fict, milestones=(4, 20), chunk_size=24, return_logits=True),
        "arith_48": capture_last_token_states(engine, p_t_arith, milestones=(4, 20), chunk_size=24, return_logits=True),
    }

    # Build Entity Meaning Graph `G_ent` (`48 x 48`) from `cap_ent_def["L20"]`
    L_ent, _, ev_ent = build_graph_laplacian(cap_ent_def["L20"], k_nn=8)
    # Build Arithmetic Number-Line Graph `G_num` (`48 x 48`) from `res_tasks["arith_48"]["L4"]`
    L_num, _, ev_num = build_graph_laplacian(res_tasks["arith_48"]["L4"], k_nn=8)

    # Evaluate exact spectral profile on `G_ent` AND on each task's own input starting-state graph `G_ctx` (`L4`)!
    # Also compute Zero-Intervention Low-Pass Filter accuracy & entropy on `logits`!
    def _eval_lp_filter(
        logits: torch.Tensor,
        targets: Sequence[str],
        evecs: torch.Tensor,
        ks: Sequence[int] = (2, 4, 8, 12, 16),
    ) -> Dict[str, Any]:
        # Target first-token IDs (match either bare or space-prefixed)
        t_ids = []
        for t in targets:
            e1 = tok.encode(t, add_special_tokens=False)
            e2 = tok.encode(" " + t, add_special_tokens=False)
            t_ids.append({e1[0], e2[0]})
        # Raw accuracy & entropy
        def _stats(lg: torch.Tensor) -> Tuple[float, float]:
            pr = torch.softmax(lg, dim=-1)
            ent = -(pr * torch.log(pr.clamp_min(1e-12))).sum(dim=-1).mean().item()
            top1 = lg.argmax(dim=-1).tolist()
            acc = sum(int(p in aset) for p, aset in zip(top1, t_ids)) / float(len(t_ids))
            return round(acc, 4), round(float(ent), 3)

        raw_acc, raw_ent = _stats(logits)
        out_lp: Dict[str, Any] = {"raw_acc": raw_acc, "raw_ent": raw_ent}
        # Low-pass filter `logits` across the `N` prompts along top-`k` smoothest eigenfunctions of `L_M`!
        # Keep exact mean logit baseline + top-k smooth eigenmodes (`evecs[:, :k]` includes mode 0 constant!)
        for k in ks:
            Pk = evecs[:, :k]
            lg_lp = Pk @ (Pk.T @ logits)
            a_k, e_k = _stats(lg_lp)
            out_lp[f"lp_k{k}"] = {"acc": a_k, "ent": e_k}
        return out_lp

    # Compute baseline fictional entropy (what clean uncertainty looks like!)
    fict_pr = torch.softmax(res_tasks["fict_cap"]["logits"], dim=-1)
    fict_ent = round(float((-(fict_pr * torch.log(fict_pr.clamp_min(1e-12))).sum(dim=-1).mean()).item()), 3)

    task_specs = [
        ("cat_def",     ["Country"] * 48,                                                         "ent"),
        ("continent",   [x.split()[0] for x in c_conts],                                          "ent"),
        ("ob_ordered",  [str(20 + i) for i in range(48)],                                         "ent"),
        ("ob_shuffled", [str(shuf_codes[(i * 5 + 3) % len(shuf_codes)]) for i in range(48)],      "ent"),
        ("trivia_cap",  c_caps,                                                                   "ent"),
        ("arith_48",    [str(1900 + i) for i in range(48)],                                       "num"),
    ]

    test3_res: Dict[str, Any] = {"fict_baseline_entropy_nats": fict_ent, "tasks": {}}
    for tname, tgts, gkind in task_specs:
        d_t = res_tasks[tname]
        h_fin = d_t["L40"]
        h_mid = d_t["L20"]
        lg = d_t["logits"]
        # Top-256 active vocab cols for compact spectral logit roughness (avoiding 248k dead-tail noise)
        top_v = lg.var(dim=0).topk(256).indices
        lg_act = lg[:, top_v]

        # 1. On entity / number graph `G_ent` (or `G_num`)
        L_g, ev_g = (L_ent, ev_ent) if gkind == "ent" else (L_num, ev_num)
        spec_ent_h40 = laplacian_spectral_profile(h_fin, L_g, ev_g)
        spec_ent_lg = laplacian_spectral_profile(lg_act, L_g, ev_g)
        lp_ent = _eval_lp_filter(lg, tgts, ev_g)

        # 2. On full prompt starting-state graph `G_ctx` (`L4` input thought coordinates!)
        L_ctx, _, ev_ctx = build_graph_laplacian(d_t["L4"], k_nn=8)
        spec_ctx_h40 = laplacian_spectral_profile(h_fin, L_ctx, ev_ctx)
        spec_ctx_lg = laplacian_spectral_profile(lg_act, L_ctx, ev_ctx)
        lp_ctx = _eval_lp_filter(lg, tgts, ev_ctx)

        test3_res["tasks"][tname] = {
            "graph_ent_h40": spec_ent_h40,
            "graph_ent_logits": spec_ent_lg,
            "lp_filter_ent": lp_ent,
            "graph_ctx_h40": spec_ctx_h40,
            "graph_ctx_logits": spec_ctx_lg,
            "lp_filter_ctx": lp_ctx,
        }
        print(
            f"  [FREQ {tname:11s}] G_ent(h40 R={spec_ent_h40['roughness']:.3f} E8={spec_ent_h40['E_k8']:.3f}, "
            f"lg R={spec_ent_lg['roughness']:.3f} E8={spec_ent_lg['E_k8']:.3f}) | "
            f"G_ctx(h40 R={spec_ctx_h40['roughness']:.3f} E8={spec_ctx_h40['E_k8']:.3f}, "
            f"lg R={spec_ctx_lg['roughness']:.3f} E8={spec_ctx_lg['E_k8']:.3f}) | "
            f"LP_ctx(raw={lp_ctx['raw_acc']:.2f}/{lp_ctx['raw_ent']:.2f}n -> k8={lp_ctx['lp_k8']['acc']:.2f}/{lp_ctx['lp_k8']['ent']:.2f}n)",
            flush=True,
        )
    print(f"  [FICT BASELINE] Clean unknown-country entropy = {fict_ent:.3f} nats", flush=True)
    t_test3 = round(time.time() - t3, 2)

    peak_vram = round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2) if engine.device.type == "cuda" else 0.0
    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t0, 2),
        "timings_s": {"test1_vocab_def": t_test1, "test2_long_chains": t_test2, "test3_laplacian_freq": t_test3},
        "peak_vram_gib": peak_vram,
        "test1_vocab_tables": test1_vocab,
        "test1_live_definitions": test1_live,
        "test2_long_chains": test2_res,
        "test3_laplacian_frequency": test3_res,
    }
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, payload)
    print(f"\n[{PHASE_TAG} DONE] total={payload['elapsed_s']}s | peak_vram={peak_vram} GiB | saved -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 5. Local CPU `--smoke` Synthetic Ground-Truth Verification
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG} --smoke] 1. Synthetic coiled 4D-in-48D manifold & Graph Laplacian frequency-split test...", flush=True)

    # A. Ground-truth 4D coiled manifold embedded inside R^48 (`coiling >> 5x`)
    X_coil, Z = make_synthetic_coiled_manifold(N=400, d_intr=4, D_amb=48, n_harm=6, seed=101)
    g_coil = measure_manifold_geometry(X_coil, normalize_sphere=False)
    assert g_coil["lin_ed90"] >= 20, f"Synthetic coil not coiled enough: ED90={g_coil['lin_ed90']}"
    assert g_coil["local_pr"] < 6.0 and g_coil["twonn"] < 6.0, f"Failed nonlinear dim recovery: {g_coil}"
    assert g_coil["coiling_ratio"] >= 4.0, f"Low coiling ratio: {g_coil}"
    print(
        f"  COIL RECOVERY PASS | true=4D | LinED90={g_coil['lin_ed90']} vs TwoNN={g_coil['twonn']} "
        f"LB_MLE={g_coil['lb_mle']} LocPR={g_coil['local_pr']} | Coil={g_coil['coiling_ratio']}x",
        flush=True,
    )

    # B. Shared-manifold cross-domain check (two disjoint halves of the SAME 4D coil vs random 48D!)
    cd_same = cross_domain_shared_manifold_metrics(X_coil[:200], X_coil[200:], d_tan=4, k_loc=16)
    g_r = torch.Generator().manual_seed(202)
    cd_diff = cross_domain_shared_manifold_metrics(torch.randn((200, 48), generator=g_r), torch.randn((200, 48), generator=g_r), d_tan=4, k_loc=16)
    assert (
        cd_same["cross_tan_capture"] > 0.40
        and cd_same["cross_vs_within_tan_ratio"] > 0.75
        and cd_same["cross_tan_capture"] > 4.0 * cd_diff["cross_tan_capture"]
    ), f"Cross-domain manifold check failed: same={cd_same}, diff={cd_diff}"
    print(
        f"  SHARED MANIFOLD PASS | same_coil TanCap={cd_same['cross_tan_capture']:.3f} (NNratio={cd_same['nn_dist_ratio']:.2f}x) "
        f"vs random TanCap={cd_diff['cross_tan_capture']:.3f}",
        flush=True,
    )

    # C. Graph Laplacian smooth reasoning vs jagged trivia frequency split
    L, _, evecs = build_graph_laplacian(X_coil[:128], k_nn=8)
    Z128 = Z[:128]
    # Smooth reasoning function of intrinsic coords Z
    F_smooth = torch.cat([torch.cos(Z128), torch.sin(Z128)], dim=1)
    # Jagged arbitrary trivia lookup table (random independent output per point!)
    F_jagged = torch.randn((128, 8), generator=g_r)
    sp_s = laplacian_spectral_profile(F_smooth, L, evecs, ks=(4, 8, 16))
    sp_j = laplacian_spectral_profile(F_jagged, L, evecs, ks=(4, 8, 16))
    assert sp_s["E_k16"] > 0.80 and sp_j["E_k16"] < 0.25 and sp_j["roughness"] > 3.0 * sp_s["roughness"], (
        f"Laplacian split failed: smooth={sp_s}, jagged={sp_j}"
    )
    print(
        f"  FREQUENCY SPLIT PASS | Smooth(R={sp_s['roughness']:.3f}, E16={sp_s['E_k16']:.3f}) "
        f"vs Jagged(R={sp_j['roughness']:.3f}, E16={sp_j['E_k16']:.3f})",
        flush=True,
    )

    # D. Verify Room-4 / Held-out hygiene + ToyHCModel MilestoneCaptureHooks determinism
    _assert_clean_strings([c for c, _, _ in COUNTRIES_48] + FICT_COUNTRIES_16 + PROPER_TRIVIA_WORDS + [p for _, _, p in LONG_REASONING_PROMPTS])
    ban_set = set(HELDOUT_BAN)
    for c, cap, _ in COUNTRIES_48:
        assert c.lower() not in ban_set and cap.lower() not in ban_set, f"Held-out overlap: {c}/{cap}"

    toy = ToyHCModel(vocab_size=128, d_model=32, hc=4, seed=9001)
    pt = torch.randint(2, 120, (2, 10), generator=g_r)
    am = torch.ones_like(pt)
    hk1 = MilestoneCaptureHooks((0, 1))
    hk2 = MilestoneCaptureHooks((0, 1))
    y1 = toy.forward_batch(pt, am, hooks=hk1, exact_m1=True)["h_fin"]
    y2 = toy.forward_batch(pt, am, hooks=hk2, exact_m1=True)["h_fin"]
    det = float((y1 - y2).abs().max().item())
    det_cap = float((hk1.captured[1].float() - hk2.captured[1].float()).abs().max().item())
    assert det == 0.0 and det_cap == 0.0, f"Non-deterministic: {det}, {det_cap}"
    print(f"[{PHASE_TAG} --smoke PASS] ({time.time()-t0:.2f}s) | det==0.0, zero Room-4/held-out overlap!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1: Constant Shared Manifold of Definitions & Reasoning X-Ray")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", "--cache-dir", dest="cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", "--out-dir", dest="out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_blackwell(Path(args.cache_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
