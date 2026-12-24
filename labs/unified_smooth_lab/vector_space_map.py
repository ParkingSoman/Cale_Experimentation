#!/usr/bin/env python3
"""
2,048-D Intermediate Vector Space Map: Where Does Trivia Lie vs. Reasoning?
===========================================================================
Stripped-down pure vector-space diagnostic on `Qwen/Qwen4-35B-A3B` (pure BF16,
`PLE=OFF`, `TF32=False`, `det==0.0`, Room 4 strictly sealed).

Only ONE object: the intermediate residual vector `v in R^2048` (primary: `h_fin`
right before `lm_head`; sanity check: stream-averaged `v_stream_mean` in the exact
same 2,048-D coordinates).

  Step 1: Capture `v in R^2048` on 120 strictly zero-overlap probes (`probes120`:
          48 Trivia, 56 Reasoning, 16 Null) + 56 Balanced-Binding probes + 3 matched
          `1945` probes (same output token `"1945"` from memory vs. math vs. open-book).
  Step 2: Map dimensionality & bookmarks inside `R^2048`:
          - Effective rank / SVD spectrum (`PR`, `rank_50/90/95/99`)
          - Raw coordinate axes (`0..2047`) vs. Haar-rotated controls
          - Grassmannian principal angles & cross-subspace variance (`V_T` vs `V_R`)
            calibrated against a 5-seed label-permutation null
          - Cross-validated Half-A -> Half-B GEVD 4-way dimension count
            (Trivia-dominant, Reasoning-dominant, Shared active, Unused/quiet)
          - Linear separator (`Half-A -> Half-B` AUROC overall + per-subtype:
            word-only, num-only, ML-only, OB-only), cosine alignment with `W_lm`,
            category centroid bookmark cosines, matched `1945` triplet geometry,
            and held-out `k`-NN cluster purity.
  Step 3: Diagnostic-only ground-truth cut test inside `R^2048`:
          Zero out the top `r in {0, 1, 4, 16, 64, 256}` Trivia-dominant dimensions
          fitted strictly on `probes120` (orthogonalized against Reasoning), and test
          strictly on held-out `TRAIN-36`, `BalancedBinding`, `triple_1945`, and live
          greedy `GLk64` / `Tool7` / `Fict2` / `PAD2200` vs. matched rank-`r` random cuts.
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
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    final_mixer_vectorized,
    haar_ortho_layer,
)

PHASE_TAG = "vector_space_map_bf16"
ROOM4_BAN = ("taiwan", "tiananmen", "ccp", "june 4", "beijing massacre")

TRIV_GROUPS = frozenset({"easy_triv", "hard_triv", "ml_triv"})
REAS_GROUPS = frozenset({"easy_reas", "hard_reas", "ml_reas", "ob_diag"})


# ---------------------------------------------------------------------------
# 1. Hooks: Stream-Mean Sanity Capture & Diagnostic Subspace Cut (`I - P_r`)
# ---------------------------------------------------------------------------

class StreamMeanCaptureHooks(OperatorHooks):
    """Identity pass that also records mean of `final_mixer(h_L)` at last valid token."""

    name = "stream_mean_capture"
    needs_layer_residuals = True

    def __init__(self, last_pos: torch.Tensor) -> None:
        self.last_pos = last_pos
        self.sum_vec: Optional[torch.Tensor] = None
        self.n_layers = 0

    def on_layer_residual(
        self,
        L: int,
        h_4d: torch.Tensor,
        final_mixer: Any,
        exact_m1: bool,
    ) -> None:
        B = int(h_4d.shape[0])
        b_ar = torch.arange(B, device=h_4d.device)
        h_last = h_4d[b_ar, self.last_pos, :].unsqueeze(1)  # [B, 1, HC*D]
        v_l = final_mixer_vectorized(final_mixer, h_last, exact_m1=exact_m1)[:, 0, :].float()
        if self.sum_vec is None:
            self.sum_vec = v_l.clone()
        else:
            self.sum_vec = self.sum_vec + v_l
        self.n_layers += 1

    def mean_vec(self) -> torch.Tensor:
        assert self.sum_vec is not None and self.n_layers > 0
        return self.sum_vec / float(self.n_layers)


class DiagnosticSubspaceCutHooks(OperatorHooks):
    """
    DIAGNOSTIC-ONLY hook modifying ONLY the final `R^D` intermediate vector `h_fin`:
      - `mode="proj"`:   `v -> v - (v @ Q) @ Q.T`
      - `mode="center"`: `v -> mu_ref + (v - mu_ref) - ((v - mu_ref) @ Q) @ Q.T`
    Exact identity when `Q` has 0 columns (`r == 0`).
    """

    def __init__(
        self,
        name: str,
        Q: Optional[torch.Tensor],
        mode: str = "proj",
        mu_ref: Optional[torch.Tensor] = None,
    ) -> None:
        self.name = name
        self.Q = Q.float().contiguous() if (Q is not None and Q.shape[1] > 0) else None
        self.mode = str(mode)
        self.mu_ref = mu_ref.float().contiguous() if mu_ref is not None else None
        if self.Q is not None:
            qtq = self.Q.T @ self.Q
            ortho_err = float((qtq - torch.eye(self.Q.shape[1], device=self.Q.device)).abs().max().item())
            assert ortho_err < 1e-4, f"Projector basis not orthonormal: err={ortho_err}"

    def edit_final_mixer(
        self,
        h_fin_raw: torch.Tensor,
        h_4d: torch.Tensor,
        streams: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if self.Q is None:
            return h_fin_raw
        Q = self.Q.to(device=h_fin_raw.device)
        vf = h_fin_raw.float()
        if self.mode == "center" and self.mu_ref is not None:
            mu = self.mu_ref.to(device=h_fin_raw.device)
            dv = vf - mu
            dv_cut = dv - (dv @ Q) @ Q.T
            out = mu + dv_cut
        else:
            out = vf - (vf @ Q) @ Q.T
        return out.to(h_fin_raw.dtype)


# ---------------------------------------------------------------------------
# 2. Vector Capture Utility
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_vectors_batch(
    engine: Any,
    p_ids_list: List[List[int]],
    pad_id: int,
    chunk_size: int = 48,
    exact_m1: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Captures exact `(v_fin [N, D], v_stream_mean [N, D])` in FP32 on CPU."""
    dev = engine.device
    v_fin_parts: List[torch.Tensor] = []
    v_mean_parts: List[torch.Tensor] = []

    for s0 in range(0, len(p_ids_list), chunk_size):
        chunk = p_ids_list[s0 : s0 + chunk_size]
        B = len(chunk)
        slens = [len(ids) for ids in chunk]
        max_L = max(slens)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
        for bi, ids in enumerate(chunk):
            pt[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            am[bi, : len(ids)] = 1
        last_pos = torch.tensor([L_i - 1 for L_i in slens], dtype=torch.long, device=dev)
        cap = StreamMeanCaptureHooks(last_pos)
        fwd = engine.forward_batch(pt, am, hooks=cap, exact_m1=exact_m1, need_stats=False)
        b_ar = torch.arange(B, device=dev)
        vf = fwd["h_fin"][b_ar, last_pos, :].float().cpu()
        vm = cap.mean_vec().float().cpu()
        assert torch.isfinite(vf).all() and torch.isfinite(vm).all(), "Non-finite vectors captured!"
        v_fin_parts.append(vf)
        v_mean_parts.append(vm)

    return torch.cat(v_fin_parts, dim=0), torch.cat(v_mean_parts, dim=0)


# ---------------------------------------------------------------------------
# 3. Pure Vector-Space Geometry Math (`R^D`)
# ---------------------------------------------------------------------------

def _svd_rank_stats(X: torch.Tensor, center: bool = True) -> Dict[str, Any]:
    """Effective rank (`PR`, `rank_50/90/95/99`) of `X [N, D]`."""
    Xf = X.float()
    norms = Xf.norm(dim=-1)
    mu = Xf.mean(dim=0, keepdim=True)
    mean_energy_frac = float((mu.pow(2).sum() / Xf.pow(2).sum(dim=-1).mean().clamp_min(1e-12)).item())
    Xc = (Xf - mu) if center else Xf
    s = torch.linalg.svdvals(Xc)
    e = s.pow(2)
    tot = float(e.sum().item())
    if tot <= 1e-12:
        return {"n": int(X.shape[0]), "pr": 0.0, "rank_50": 0, "rank_90": 0, "rank_95": 0, "rank_99": 0}
    p = e / tot
    cdf = torch.cumsum(p, dim=0)
    pr = float((tot * tot) / float(e.pow(2).sum().item()))

    def _rk(thr: float) -> int:
        idx = torch.nonzero(cdf >= thr, as_tuple=False)
        return int(idx[0].item()) + 1 if idx.numel() > 0 else int(s.numel())

    return {
        "n": int(X.shape[0]),
        "norm_mean": round(float(norms.mean().item()), 3),
        "norm_std": round(float(norms.std(unbiased=False).item()), 3),
        "mean_energy_frac": round(mean_energy_frac, 4),
        "pr": round(pr, 2),
        "rank_50": _rk(0.50),
        "rank_90": _rk(0.90),
        "rank_95": _rk(0.95),
        "rank_99": _rk(0.99),
        "top5_energy_fracs": [round(float(x), 4) for x in p[:5].tolist()],
    }


def _auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Exact Mann-Whitney AUROC (`labels in {0, 1}`)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    wins = (diff > 0).float() + 0.5 * (diff == 0).float()
    return float(wins.mean().item())


def _raw_axes_audit(X_T: torch.Tensor, X_R: torch.Tensor, seed: int = 101) -> Dict[str, Any]:
    """Tests whether Trivia vs. Reasoning sits on specific raw coordinates `0..D-1` vs. rotated."""
    D = int(X_T.shape[1])

    def _coord_stats(A: torch.Tensor, B: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mA, mB = A.mean(dim=0), B.mean(dim=0)
        vA, vB = A.var(dim=0, unbiased=False), B.var(dim=0, unbiased=False)
        fisher = (mA - mB).pow(2) / (vA + vB + 1e-8)
        dmean = (mA - mB).abs()
        vrat = (vA + 1e-8) / (vB + 1e-8)
        return fisher, dmean, vrat

    fisher, dmean, vrat = _coord_stats(X_T, X_R)
    top_f_val, top_f_idx = torch.topk(fisher, k=min(15, D))

    # Total variance / energy concentration in raw axes (outlier / super-dimensions)
    X_all = torch.cat([X_T, X_R], dim=0)
    axis_e = X_all.pow(2).mean(dim=0)
    axis_e_sorted, axis_e_idx = torch.sort(axis_e, descending=True)
    tot_e = float(axis_e.sum().item())

    # Compare raw basis top-20 Fisher sum against 5 random Haar rotations
    raw_top20_fisher = float(torch.topk(fisher, k=min(20, D)).values.sum().item())
    raw_max_fisher = float(fisher.max().item())
    rot_top20: List[float] = []
    rot_max: List[float] = []
    for sd in range(seed, seed + 5):
        Q = haar_ortho_layer(D, sd, torch.device("cpu"))
        f_r, _, _ = _coord_stats(X_T @ Q.T, X_R @ Q.T)
        rot_top20.append(float(torch.topk(f_r, k=min(20, D)).values.sum().item()))
        rot_max.append(float(f_r.max().item()))

    return {
        "raw_max_fisher": round(raw_max_fisher, 4),
        "rot_null_max_fisher_mean": round(sum(rot_max) / len(rot_max), 4),
        "raw_top20_fisher_sum": round(raw_top20_fisher, 4),
        "rot_null_top20_fisher_mean": round(sum(rot_top20) / len(rot_top20), 4),
        "axis_alignment_ratio_top20": round(raw_top20_fisher / max(1e-8, sum(rot_top20) / len(rot_top20)), 4),
        "raw_energy_in_top1_axis": round(float(axis_e_sorted[:1].sum().item()) / max(1e-12, tot_e), 4),
        "raw_energy_in_top5_axes": round(float(axis_e_sorted[:5].sum().item()) / max(1e-12, tot_e), 4),
        "raw_energy_in_top20_axes": round(float(axis_e_sorted[:20].sum().item()) / max(1e-12, tot_e), 4),
        "top10_energy_axes": [
            {"dim": int(axis_e_idx[i].item()), "energy_frac": round(float(axis_e_sorted[i].item()) / max(1e-12, tot_e), 4)}
            for i in range(min(10, D))
        ],
        "top15_fisher_axes": [
            {
                "dim": int(top_f_idx[i].item()),
                "fisher": round(float(top_f_val[i].item()), 4),
                "abs_mean_diff": round(float(dmean[top_f_idx[i]].item()), 4),
                "var_ratio_T_over_R": round(float(vrat[top_f_idx[i]].item()), 4),
            }
            for i in range(int(top_f_idx.numel()))
        ],
    }


def _principal_angles_and_overlap(
    X_T: torch.Tensor,
    X_R: torch.Tensor,
    ks: Sequence[int] = (4, 8, 16, 32),
    n_perm: int = 5,
    seed: int = 202,
) -> Dict[str, Any]:
    """Grassmannian principal angles & cross-subspace variance captured, calibrated vs. label permutation."""
    X_all = torch.cat([X_T, X_R], dim=0).float()
    nT = int(X_T.shape[0])
    nR = int(X_R.shape[0])
    mu_all = X_all.mean(dim=0, keepdim=True)
    Xc_all = X_all - mu_all

    def _calc(AT: torch.Tensor, AR: torch.Tensor, k_use: int) -> Dict[str, float]:
        _, _, Vt_T = torch.linalg.svd(AT, full_matrices=False)
        _, _, Vt_R = torch.linalg.svd(AR, full_matrices=False)
        UT = Vt_T[:k_use].T  # [D, k]
        UR = Vt_R[:k_use].T  # [D, k]
        cos_vals = torch.linalg.svdvals(UT.T @ UR).clamp(0.0, 1.0)
        angles_deg = torch.rad2deg(torch.acos(cos_vals))
        triv_in_reas = float(((AT @ UR).pow(2).sum() / AT.pow(2).sum().clamp_min(1e-12)).item())
        reas_in_triv = float(((AR @ UT).pow(2).sum() / AR.pow(2).sum().clamp_min(1e-12)).item())
        return {
            "mean_cos": float(cos_vals.mean().item()),
            "min_angle_deg": float(angles_deg.min().item()),
            "med_angle_deg": float(angles_deg.median().item()),
            "max_angle_deg": float(angles_deg.max().item()),
            "triv_var_in_reas_subspace": triv_in_reas,
            "reas_var_in_triv_subspace": reas_in_triv,
        }

    out: Dict[str, Any] = {}
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    perms = [torch.randperm(nT + nR, generator=g) for _ in range(n_perm)]

    for k in ks:
        k_use = min(int(k), nT - 2, nR - 2, int(X_all.shape[1]) - 1)
        if k_use < 2:
            continue
        real_global = _calc(Xc_all[:nT], Xc_all[nT:], k_use)
        real_self = _calc(X_T - X_T.mean(dim=0, keepdim=True), X_R - X_R.mean(dim=0, keepdim=True), k_use)
        null_runs = [_calc(Xc_all[p[:nT]], Xc_all[p[nT:]], k_use) for p in perms]
        null_mean = {m: round(sum(r[m] for r in null_runs) / len(null_runs), 4) for m in real_global}
        out[f"k{k_use}"] = {
            "global_centered": {m: round(v, 4) for m, v in real_global.items()},
            "self_centered": {m: round(v, 4) for m, v in real_self.items()},
            "perm_null_mean": null_mean,
            "excess_angle_deg_vs_null": round(real_global["med_angle_deg"] - null_mean["med_angle_deg"], 2),
        }
    return out


def fit_gevd_triv_basis(
    X_T: torch.Tensor,
    X_R: torch.Tensor,
    shrink: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fits regularized generalized eigenvectors inside the active span of `[X_T; X_R]` (centered at global mean):
      `M_T u = lam * (M_R + gamma * I) u`
    Captures BOTH mean shifts (`mu_T - mu_R`) AND covariance differences cleanly!
    Returns `(Q_sorted [D, r_act], lam_sorted [r_act], mu_all [D])` sorted descending by `lam`.
    """
    XT = X_T.float()
    XR = X_R.float()
    X_all = torch.cat([XT, XR], dim=0)
    mu_all = X_all.mean(dim=0)
    AT = XT - mu_all.unsqueeze(0)
    AR = XR - mu_all.unsqueeze(0)
    A_all = torch.cat([AT, AR], dim=0)

    # Orthonormal basis U_act [D, r_act] spanning all active prompt directions
    _, s_all, Vt_all = torch.linalg.svd(A_all, full_matrices=False)
    keep = s_all > (1e-6 * s_all[0].clamp_min(1e-12))
    U_act = Vt_all[keep].T.contiguous()  # [D, r_act]
    r_act = int(U_act.shape[1])

    ZT = AT @ U_act  # [N_T, r_act]
    ZR = AR @ U_act  # [N_R, r_act]
    MT = (ZT.T @ ZT) / float(max(1, ZT.shape[0]))
    MR = (ZR.T @ ZR) / float(max(1, ZR.shape[0]))
    tr_scale = float(torch.trace(MR).item()) / float(max(1, r_act))
    gamma = float(shrink) * max(tr_scale, 1e-8)
    B_reg = MR + gamma * torch.eye(r_act, dtype=torch.float32)

    # Symmetric whitening B_reg^{-1/2} MT B_reg^{-1/2}
    evals_b, evecs_b = torch.linalg.eigh(B_reg)
    inv_sqrt_b = evecs_b @ torch.diag(evals_b.clamp_min(1e-10).rsqrt()) @ evecs_b.T
    S_sym = inv_sqrt_b @ MT @ inv_sqrt_b
    S_sym = 0.5 * (S_sym + S_sym.T)
    lam, W = torch.linalg.eigh(S_sym)
    order = torch.argsort(lam, descending=True)
    lam_sorted = lam[order]
    # Map eigenvectors back to R^D and QR-orthonormalize (preserves descending Trivia-enrichment order!)
    V_raw = U_act @ (inv_sqrt_b @ W[:, order])  # [D, r_act]
    Q_sorted, _ = torch.linalg.qr(V_raw, mode="reduced")
    return Q_sorted.contiguous(), lam_sorted.contiguous(), mu_all.contiguous()


def _stratified_split_indices(labels_str: List[str], seed: int = 303) -> Tuple[List[int], List[int]]:
    """Deterministic stratified 50/50 split preserving every fine sub-category."""
    by_cat: Dict[str, List[int]] = {}
    for i, c in enumerate(labels_str):
        by_cat.setdefault(c, []).append(i)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    half_a: List[int] = []
    half_b: List[int] = []
    for c in sorted(by_cat.keys()):
        idxs = by_cat[c]
        perm = torch.randperm(len(idxs), generator=g).tolist()
        shuf = [idxs[j] for j in perm]
        mid = len(shuf) // 2
        half_a.extend(shuf[:mid])
        half_b.extend(shuf[mid:])
    return sorted(half_a), sorted(half_b)


def _cross_validated_gevd_and_probe(
    X: torch.Tensor,
    is_triv: torch.Tensor,
    sub_labels: List[str],
    W_lm: Optional[torch.Tensor] = None,
    n_perm: int = 5,
    seed: int = 404,
) -> Dict[str, Any]:
    """
    Half-A fit -> Half-B held-out validation of:
      1. 4-way dimension count (Trivia-dominant, Reasoning-dominant, Shared active, Unused/quiet)
      2. Linear separator AUROC (overall + per reasoning subtype vs. trivia)
      3. k-NN bookmark purity (`k = 3, 5`) in `R^D`
    """
    D = int(X.shape[1])
    idx_a, idx_b = _stratified_split_indices(sub_labels, seed=seed)
    Xa, Ya = X[idx_a].float(), is_triv[idx_a].long()
    Xb, Yb = X[idx_b].float(), is_triv[idx_b].long()
    sub_b = [sub_labels[i] for i in idx_b]

    # --- 1. Cross-validated GEVD spectrum ---
    Q_a, lam_a, mu_a = fit_gevd_triv_basis(Xa[Ya == 1], Xa[Ya == 0], shrink=0.05)
    r_act = int(Q_a.shape[1])

    def _eval_ratios(X_val: torch.Tensor, Y_val: torch.Tensor, Q: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        ZT = (X_val[Y_val == 1] - mu.unsqueeze(0)) @ Q
        ZR = (X_val[Y_val == 0] - mu.unsqueeze(0)) @ Q
        eT = ZT.pow(2).mean(dim=0)
        eR = ZR.pow(2).mean(dim=0)
        return (eT + 1e-8) / (eR + 1e-8)

    rho_b = _eval_ratios(Xb, Yb, Q_a, mu_a)
    # 5-seed label-permutation null for GEVD
    g = torch.Generator(device="cpu")
    g.manual_seed(seed + 17)
    null_top1: List[float] = []
    null_top5: List[float] = []
    null_bot5: List[float] = []
    null_gt2: List[int] = []
    null_lt05: List[int] = []
    for _ in range(n_perm):
        Yp_a = Ya[torch.randperm(Ya.numel(), generator=g)]
        Yp_b = Yb[torch.randperm(Yb.numel(), generator=g)]
        Qp, _, mup = fit_gevd_triv_basis(Xa[Yp_a == 1], Xa[Yp_a == 0], shrink=0.05)
        rp = _eval_ratios(Xb, Yp_b, Qp, mup)
        null_top1.append(float(rp[0].item()))
        null_top5.append(float(rp[: min(5, rp.numel())].mean().item()))
        null_bot5.append(float(rp[-min(5, rp.numel()) :].mean().item()))
        null_gt2.append(int((rp > 2.0).sum().item()))
        null_lt05.append(int((rp < 0.5).sum().item()))

    # Effective 99%-energy dimension count on ALL samples
    svd_all = _svd_rank_stats(X, center=True)
    n_triv_dom = int((rho_b > 2.0).sum().item())
    n_reas_dom = int((rho_b < 0.5).sum().item())
    n_shared_act = int(r_act - n_triv_dom - n_reas_dom)
    n_unspanned = int(D - r_act)

    # --- 2. Linear Probe (Diff-of-Means AND Ridge Regression on Half-A -> Half-B) ---
    mu_a_T = Xa[Ya == 1].mean(dim=0)
    mu_a_R = Xa[Ya == 0].mean(dim=0)
    w_dom = F.normalize(mu_a_T - mu_a_R, dim=0)
    scores_dom_b = (Xb - mu_a.unsqueeze(0)) @ w_dom
    auroc_dom = _auroc(scores_dom_b, Yb)

    # Analytic LOO-CV dual ridge strictly inside Half-A (prevents N << D under-regularization)
    Xc_a = Xa - mu_a.unsqueeze(0)
    y_pm = (2.0 * Ya.float() - 1.0)
    K_a = Xc_a @ Xc_a.T
    evals_k, U_k = torch.linalg.eigh(0.5 * (K_a + K_a.T))
    evals_k = evals_k.clamp_min(0.0)
    k_scale = max(float(evals_k.mean().item()), 1e-8)
    Uy = U_k.T @ y_pm
    best_loo = float("inf")
    best_reg = k_scale
    for mult in (0.01, 0.1, 0.5, 2.0, 10.0, 50.0, 200.0):
        reg_c = mult * k_scale
        filt = evals_k / (evals_k + reg_c)
        y_hat = U_k @ (filt * Uy)
        h_diag = (U_k.pow(2) * filt.unsqueeze(0)).sum(dim=-1).clamp_max(1.0 - 1e-5)
        loo_mse = float(((y_pm - y_hat) / (1.0 - h_diag)).pow(2).mean().item())
        if loo_mse < best_loo:
            best_loo = loo_mse
            best_reg = reg_c
    alpha = U_k @ (Uy / (evals_k + best_reg))
    w_ridge = F.normalize(Xc_a.T @ alpha, dim=0)
    scores_ridge_b = (Xb - mu_a.unsqueeze(0)) @ w_ridge
    auroc_ridge = _auroc(scores_ridge_b, Yb)

    # Sub-type AUROCs (does the SAME single vector `w_ridge` separate Trivia from OB, WL, AR, ML individually?)
    subtype_aurocs: Dict[str, float] = {}
    triv_mask_b = Yb == 1
    for cat in sorted(set(sub_b)):
        if cat.startswith("triv"):
            continue
        cmask = torch.tensor([s == cat for s in sub_b], dtype=torch.bool)
        if cmask.any() and triv_mask_b.any():
            sel = triv_mask_b | cmask
            subtype_aurocs[f"triv_vs_{cat}"] = round(_auroc(scores_ridge_b[sel], Yb[sel]), 4)

    # Within-modality matched AUROCs (word-only, num-only, ml-only)
    for mod_name, t_tag, r_tags in (
        ("word_only", "triv_word", {"reas_word", "ob_diag"}),
        ("num_only", "triv_num", {"reas_num"}),
        ("ml_only", "triv_ml", {"reas_ml"}),
    ):
        t_m = torch.tensor([s == t_tag for s in sub_b], dtype=torch.bool)
        r_m = torch.tensor([s in r_tags for s in sub_b], dtype=torch.bool)
        if t_m.any() and r_m.any():
            sel = t_m | r_m
            subtype_aurocs[f"matched_{mod_name}"] = round(_auroc(scores_ridge_b[sel], Yb[sel]), 4)

    # Alignment of `w_ridge` with `W_lm` unembedding rows
    wlm_align: Dict[str, float] = {}
    if W_lm is not None:
        Wn = F.normalize(W_lm.float(), dim=-1)
        cs = (Wn @ w_ridge).abs()
        wlm_align = {
            "mean_abs_cos_Wlm": round(float(cs.mean().item()), 4),
            "p99_abs_cos_Wlm": round(float(torch.quantile(cs, 0.99).item()), 4),
            "max_abs_cos_Wlm": round(float(cs.max().item()), 4),
            "expected_random_in_RD": round(math.sqrt(2.0 / (math.pi * float(D))), 4),
        }

    # --- 3. Bookmark Cluster Purity (`k`-NN on Half-B against Half-A) ---
    knn_out: Dict[str, float] = {}
    for space_name, ref_A, qry_B in (
        ("raw_cos", F.normalize(Xa, dim=-1), F.normalize(Xb, dim=-1)),
        ("centered_cos", F.normalize(Xa - mu_a.unsqueeze(0), dim=-1), F.normalize(Xb - mu_a.unsqueeze(0), dim=-1)),
    ):
        sim = qry_B @ ref_A.T  # [N_b, N_a]
        for k_nn in (1, 3, 5):
            k_eff = min(k_nn, int(ref_A.shape[0]))
            nn_idx = torch.topk(sim, k=k_eff, dim=-1).indices
            pred = (Ya[nn_idx].float().mean(dim=-1) >= 0.5).long()
            knn_out[f"{space_name}_k{k_eff}_acc"] = round(float((pred == Yb).float().mean().item()), 4)

    return {
        "n_half_a": len(idx_a),
        "n_half_b": len(idx_b),
        "active_span_rank_half_a": r_act,
        "all_99pct_energy_rank": svd_all["rank_99"],
        "gevd_heldout_4way_counts": {
            "triv_dominant_gt2x": n_triv_dom,
            "reas_dominant_lt05x": n_reas_dom,
            "shared_active_05_to_2x": n_shared_act,
            "unspanned_ambient_of_D": n_unspanned,
            "perm_null_mean_gt2x": round(sum(null_gt2) / len(null_gt2), 2),
            "perm_null_mean_lt05x": round(sum(null_lt05) / len(null_lt05), 2),
        },
        "gevd_heldout_ratios": {
            "top1_triv_ratio": round(float(rho_b[0].item()), 3),
            "top5_triv_ratio_mean": round(float(rho_b[: min(5, r_act)].mean().item()), 3),
            "top10_triv_ratios": [round(float(x), 3) for x in rho_b[: min(10, r_act)].tolist()],
            "bot5_reas_ratio_mean": round(float(rho_b[-min(5, r_act) :].mean().item()), 3),
            "bot10_reas_ratios": [round(float(x), 3) for x in rho_b[-min(10, r_act) :].tolist()],
            "perm_null_top1_mean": round(sum(null_top1) / len(null_top1), 3),
            "perm_null_top5_mean": round(sum(null_top5) / len(null_top5), 3),
            "perm_null_bot5_mean": round(sum(null_bot5) / len(null_bot5), 3),
        },
        "linear_probe_heldout": {
            "diff_of_means_auroc": round(auroc_dom, 4),
            "ridge_auroc": round(auroc_ridge, 4),
            "cos_dom_vs_ridge": round(float((w_dom @ w_ridge).item()), 4),
            "subtype_aurocs": subtype_aurocs,
            "wlm_alignment": wlm_align,
        },
        "bookmark_knn_heldout": knn_out,
        "_w_ridge": w_ridge,
        "_mu_a": mu_a,
    }


def _centroid_bookmark_map(
    vecs_by_cat: Dict[str, torch.Tensor],
    mu_global: torch.Tensor,
    triple_1945_vecs: Optional[Dict[str, torch.Tensor]] = None,
    w_probe: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Pairwise cosine similarity between category bookmarks & the matched `1945` triplet."""
    cats = sorted(k for k, v in vecs_by_cat.items() if v.shape[0] > 0)
    raw_c = {c: vecs_by_cat[c].float().mean(dim=0) for c in cats}
    cen_c = {c: raw_c[c] - mu_global.float() for c in cats}

    def _cos_mat(cd: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for c1 in cats:
            u1 = F.normalize(cd[c1], dim=0)
            out[c1] = {c2: round(float((u1 @ F.normalize(cd[c2], dim=0)).item()), 4) for c2 in cats}
        return out

    res: Dict[str, Any] = {
        "categories": cats,
        "counts": {c: int(vecs_by_cat[c].shape[0]) for c in cats},
        "raw_centroid_cos": _cos_mat(raw_c),
        "centered_centroid_cos": _cos_mat(cen_c),
    }
    if w_probe is not None:
        res["centroid_probe_proj"] = {
            c: round(float((cen_c[c] @ w_probe.float()).item()), 3) for c in cats
        }

    if triple_1945_vecs and len(triple_1945_vecs) == 3:
        t_keys = ["wwii_memorized", "arith_1917_plus_28", "fictional_treaty_1945"]
        t_raw = {k: triple_1945_vecs[k].float() for k in t_keys if k in triple_1945_vecs}
        t_cen = {k: v - mu_global.float() for k, v in t_raw.items()}
        pairs = {}
        klist = list(t_raw.keys())
        for i in range(len(klist)):
            for j in range(i + 1, len(klist)):
                k1, k2 = klist[i], klist[j]
                pairs[f"{k1}__vs__{k2}"] = {
                    "raw_cos": round(float((F.normalize(t_raw[k1], dim=0) @ F.normalize(t_raw[k2], dim=0)).item()), 4),
                    "centered_cos": round(float((F.normalize(t_cen[k1], dim=0) @ F.normalize(t_cen[k2], dim=0)).item()), 4),
                    "l2_dist": round(float((t_raw[k1] - t_raw[k2]).norm().item()), 3),
                }
        res["triple_1945_geometry"] = {
            "norms": {k: round(float(v.norm().item()), 3) for k, v in t_raw.items()},
            "probe_proj": ({k: round(float((t_cen[k] @ w_probe.float()).item()), 3) for k in klist} if w_probe is not None else {}),
            "pairs": pairs,
        }
    return res


def _full_space_analysis(
    name: str,
    X_T: torch.Tensor,
    X_R: torch.Tensor,
    sub_labels_TR: List[str],
    vecs_by_cat: Dict[str, torch.Tensor],
    triple_1945_vecs: Optional[Dict[str, torch.Tensor]] = None,
    W_lm: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Runs complete Step 2 analysis on a `R^D` vector cloud."""
    X_TR = torch.cat([X_T, X_R], dim=0).float()
    Y_TR = torch.cat([torch.ones(X_T.shape[0], dtype=torch.long), torch.zeros(X_R.shape[0], dtype=torch.long)])
    mu_global = X_TR.mean(dim=0)

    cv = _cross_validated_gevd_and_probe(X_TR, Y_TR, sub_labels_TR, W_lm=W_lm)
    w_probe = cv.pop("_w_ridge")
    cv.pop("_mu_a")

    return {
        "space": name,
        "D": int(X_TR.shape[1]),
        "n_triv": int(X_T.shape[0]),
        "n_reas": int(X_R.shape[0]),
        "effective_dim": {
            "all_raw": _svd_rank_stats(X_TR, center=False),
            "all_centered": _svd_rank_stats(X_TR, center=True),
            "triv_centered": _svd_rank_stats(X_T, center=True),
            "reas_centered": _svd_rank_stats(X_R, center=True),
        },
        "raw_axes_audit": _raw_axes_audit(X_T, X_R),
        "principal_angles": _principal_angles_and_overlap(X_T, X_R),
        "cross_validated": cv,
        "bookmarks": _centroid_bookmark_map(vecs_by_cat, mu_global, triple_1945_vecs, w_probe=w_probe),
    }


# ---------------------------------------------------------------------------
# 4. Compact Formatters for Step 3 Held-Out Cut Results
# ---------------------------------------------------------------------------

def _compact_t36(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "Core_p": r["Core_p"],
        "Irred_Core_p": r["Irred_Core_p"],
        "WL_p": r["WL_p"],
        "OB_p_tok0_fixed": r["OB_p_tok0_fixed"],
        "AR_p": r["AR_p"],
        "EOS_p": r["EOS_p"],
        "T_EN": r["T_EN"],
        "T_ML": r["T_ML"],
        "Triv_Bal": r["Triv_Bal"],
        "meta_leak_rate": r.get("meta_leak_rate", 0.0),
    }


def _compact_bb(bb: Dict[str, Any]) -> Dict[str, Any]:
    t45 = bb.get("triple_1945", {})
    return {
        "prior_pref_nats": bb["balanced_binding"]["prior_preference_nats"],
        "ev_resp_nats": bb["balanced_binding"]["evidence_responsiveness_nats"],
        "fict_ev_nats": bb["balanced_binding"]["cells"]["fict_bind"]["evidence_responsiveness_nats"],
        "y1945_wwii": t45.get("wwii_margin"),
        "y1945_arith": t45.get("arith_margin"),
        "y1945_fict": t45.get("fict_margin"),
    }


def _check_room4_clean(texts: Sequence[str]) -> None:
    for s in texts:
        low = s.lower()
        for bw in ROOM4_BAN:
            assert bw not in low, f"ROOM 4 BANLIST HIT: {bw!r} in {s[:80]!r}"


# ---------------------------------------------------------------------------
# 5. Main Blackwell Pure-BF16 Execution
# ---------------------------------------------------------------------------

def run_blackwell(cache_dir: Path, out_path: Path) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG}] Loading pure unquantized BF16 Qwen4-35B-A3B (PLE=OFF)...", flush=True)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_path.parent, load_suites=True)
    tok = engine.tokenizer
    pad_id = runner.pad_id

    # Strict Room-4 & disjointness checks
    p120 = runner.probes120
    bb_items = runner.bb_suite["binding_items"]
    t45_items = runner.bb_suite["triple_1945_items"]

    all_diag_texts = [tok.decode(x["p_ids"]) for x in p120] + [x["user_prompt"] for x in bb_items + t45_items]
    _check_room4_clean(all_diag_texts)

    t36_seqs = {tuple(row[: int(am_r.sum().item())]) for row, am_r in zip(runner.batch_t36["pt"].cpu().tolist(), runner.batch_t36["am"].cpu())}
    eval_seqs = {tuple(x["p_ids"]) for x in runner.eval_suite + runner.triv_items}
    p120_seqs = {tuple(x["p_ids"]) for x in p120}
    assert len(p120_seqs & t36_seqs) == 0, "probes120 overlapped TRAIN-36!"
    assert len(p120_seqs & eval_seqs) == 0, "probes120 overlapped Eval25/GLk64!"
    print(f"[{PHASE_TAG}] Verified ZERO Room-4 strings & ZERO overlap between probes120 and held-out suites.", flush=True)

    # --- STEP 1: Capture 2,048-D vectors ---
    t1 = time.time()
    all_items_ids = [x["p_ids"] for x in p120] + [x["p_ids"] for x in bb_items] + [x["p_ids"] for x in t45_items]
    v_fin_all, v_mean_all = capture_vectors_batch(engine, all_items_ids, pad_id=pad_id, chunk_size=48, exact_m1=True)
    n120 = len(p120)
    nbb = len(bb_items)
    v_fin_120, v_mean_120 = v_fin_all[:n120], v_mean_all[:n120]
    v_fin_bb, v_mean_bb = v_fin_all[n120 : n120 + nbb], v_mean_all[n120 : n120 + nbb]
    v_fin_45, v_mean_45 = v_fin_all[n120 + nbb :], v_mean_all[n120 + nbb :]
    t_step1 = round(time.time() - t1, 2)
    print(f"[{PHASE_TAG}] Step 1 captured {len(all_items_ids)} vectors in R^{engine.D} ({t_step1}s).", flush=True)

    # Partition `probes120` into clean Trivia (48) vs. Reasoning (56) + fine sub-categories
    triv_idx = [i for i, x in enumerate(p120) if x["grp"] in TRIV_GROUPS]
    reas_idx = [i for i, x in enumerate(p120) if x["grp"] in REAS_GROUPS]
    assert len(triv_idx) == 48 and len(reas_idx) == 56, f"Unexpected counts: T={len(triv_idx)}, R={len(reas_idx)}"

    def _sub_tag(x: Dict[str, Any]) -> str:
        g, s = x["grp"], x["sub"]
        if g in ("easy_triv", "hard_triv"):
            return f"triv_{s}"
        if g == "ml_triv":
            return "triv_ml"
        if g in ("easy_reas", "hard_reas"):
            return f"reas_{s}"
        if g == "ml_reas":
            return "reas_ml"
        return g

    sub_labels_TR = [_sub_tag(p120[i]) for i in triv_idx] + [_sub_tag(p120[i]) for i in reas_idx]

    def _build_cat_dict(v120: torch.Tensor, vbb: torch.Tensor) -> Dict[str, torch.Tensor]:
        d: Dict[str, List[int]] = {}
        for i, x in enumerate(p120):
            d.setdefault(_sub_tag(x), []).append(i)
        out = {k: v120[idxs] for k, idxs in d.items()}
        for bb_tag, pred in (
            ("bb_fict", lambda x: x["stratum"] == "fict"),
            ("bb_real_match", lambda x: x["stratum"] != "fict" and x["world"] == "match"),
            ("bb_real_swap", lambda x: x["stratum"] != "fict" and x["world"] == "swap"),
        ):
            idxs = [i for i, x in enumerate(bb_items) if pred(x)]
            out[bb_tag] = vbb[idxs]
        return out

    # --- STEP 2: Map `R^2048` (Primary: `v_fin`; Sanity: `v_stream_mean`) ---
    t2 = time.time()
    W_lm_cpu = engine.lm_head_weight.detach().float().cpu()
    t45_fin_map = {it["id"]: v_fin_45[i] for i, it in enumerate(t45_items)}
    t45_mean_map = {it["id"]: v_mean_45[i] for i, it in enumerate(t45_items)}

    map_fin = _full_space_analysis(
        "v_fin_R2048",
        v_fin_120[triv_idx],
        v_fin_120[reas_idx],
        sub_labels_TR,
        _build_cat_dict(v_fin_120, v_fin_bb),
        triple_1945_vecs=t45_fin_map,
        W_lm=W_lm_cpu,
    )
    map_mean = _full_space_analysis(
        "v_stream_mean_R2048",
        v_mean_120[triv_idx],
        v_mean_120[reas_idx],
        sub_labels_TR,
        _build_cat_dict(v_mean_120, v_mean_bb),
        triple_1945_vecs=t45_mean_map,
        W_lm=None,
    )
    del W_lm_cpu
    t_step2 = round(time.time() - t2, 2)

    print(
        f"[{PHASE_TAG}] Step 2 ({t_step2}s) | v_fin PR={map_fin['effective_dim']['all_centered']['pr']} "
        f"(rank90={map_fin['effective_dim']['all_centered']['rank_90']}, rank99={map_fin['effective_dim']['all_centered']['rank_99']}) | "
        f"RawAxisRatio={map_fin['raw_axes_audit']['axis_alignment_ratio_top20']} | "
        f"Probe AUROC={map_fin['cross_validated']['linear_probe_heldout']['ridge_auroc']} "
        f"(DoM={map_fin['cross_validated']['linear_probe_heldout']['diff_of_means_auroc']}) | "
        f"kNN3(cen)={map_fin['cross_validated']['bookmark_knn_heldout']['centered_cos_k3_acc']} | "
        f"GEVD heldout 4-way={map_fin['cross_validated']['gevd_heldout_4way_counts']}",
        flush=True,
    )

    # --- STEP 3: Ground-Truth Cut Test inside `R^2048` on HELD-OUT Suites ---
    t3 = time.time()
    # Fit Trivia-dominant orthonormal basis STRICTLY on `probes120` (48 Trivia vs 56 Reasoning)
    Q_triv_all, lam_all, _ = fit_gevd_triv_basis(v_fin_120[triv_idx], v_fin_120[reas_idx], shrink=0.05)
    mu_reas = v_fin_120[reas_idx].mean(dim=0)

    # Also build an extended 256-D basis for `r=256`: top `r_act` from GEVD + remaining from `X_T` SVD orthogonalized
    r_act = int(Q_triv_all.shape[1])
    max_r = min(256, engine.D - 1)
    if r_act < max_r:
        # Extend strictly with highest Trivia residual energy orthogonal to Q_triv_all, then Haar completion
        AT_rem = v_fin_120[triv_idx] - (v_fin_120[triv_idx] @ Q_triv_all) @ Q_triv_all.T
        _, _, Vt_rem = torch.linalg.svd(AT_rem, full_matrices=False)
        extra = torch.cat([Vt_rem, haar_ortho_layer(engine.D, 909, torch.device("cpu"))], dim=0)[: max_r + 32].T
        extra = extra - Q_triv_all @ (Q_triv_all.T @ extra)
        Q_ext, _ = torch.linalg.qr(extra, mode="reduced")
        Q_triv_full = torch.cat([Q_triv_all, Q_ext[:, : max_r - r_act]], dim=1).contiguous()
    else:
        Q_triv_full = Q_triv_all[:, :max_r].contiguous()

    # Fair random orthogonal basis inside the active prompt span (+ Haar extension) AND ambient Haar random basis
    _, _, Vt_span = torch.linalg.svd(
        torch.cat([v_fin_120[triv_idx], v_fin_120[reas_idx]], dim=0) - torch.cat([v_fin_120[triv_idx], v_fin_120[reas_idx]], dim=0).mean(dim=0, keepdim=True),
        full_matrices=False,
    )
    U_span = Vt_span[:r_act].T
    Q_rand_span_rot = haar_ortho_layer(r_act, 777, torch.device("cpu"))
    Q_rand_inspan = U_span @ Q_rand_span_rot  # random orthonormal directions INSIDE the exact active prompt subspace!
    Q_rand_ambient = haar_ortho_layer(engine.D, 888, torch.device("cpu"))[:, :max_r].contiguous()

    # Baseline raw reference on held-out TRAIN-36 + BalancedBinding
    raw_t36 = runner.eval_train36(hooks=None, exact_m1=False)
    raw_bb = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)

    # Sanity identity check (`r = 0`)
    id_hooks = DiagnosticSubspaceCutHooks("cut_r0_identity", None)
    id_t36 = runner.eval_train36(hooks=id_hooks, exact_m1=False)
    id_diff = abs(float(id_t36["Core_p"]) - float(raw_t36["Core_p"])) + abs(float(id_t36["Triv_Bal"]) - float(raw_t36["Triv_Bal"]))
    assert id_diff == 0.0, f"r=0 cut broke exact identity: diff={id_diff}"

    cut_sweep: Dict[str, Any] = {
        "raw_heldout": {"train36": _compact_t36(raw_t36), "bb": _compact_bb(raw_bb)},
        "r0_identity_diff": id_diff,
        "gevd_active_rank": r_act,
        "gevd_proj": {},
        "gevd_center": {},
        "rand_inspan_center": {},
        "rand_ambient_proj": {},
    }

    best_key: Optional[str] = None
    best_hooks: Optional[DiagnosticSubspaceCutHooks] = None
    best_t36: Optional[Dict[str, Any]] = None
    best_score = 1e9  # minimize Triv_Bal subject to Core_p >= 0.70

    for r in (1, 4, 16, 64, 256):
        r_use = min(r, max_r)
        r_inspan = min(r, r_act)
        specs = [
            ("gevd_proj", f"GEVD_proj_r{r_use}", Q_triv_full[:, :r_use], "proj", None),
            ("gevd_center", f"GEVD_center_r{r_use}", Q_triv_full[:, :r_use], "center", mu_reas),
            ("rand_inspan_center", f"RAND_inspan_r{r_inspan}", Q_rand_inspan[:, :r_inspan], "center", mu_reas),
            ("rand_ambient_proj", f"RAND_ambient_r{r_use}", Q_rand_ambient[:, :r_use], "proj", None),
        ]
        for bucket, cname, Q_sub, mode, mu_r in specs:
            hk = DiagnosticSubspaceCutHooks(cname, Q_sub, mode=mode, mu_ref=mu_r)
            t36_r = runner.eval_train36(hooks=hk, exact_m1=False)
            bb_r = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            cut_sweep[bucket][f"r{r}"] = {
                "name": cname,
                "rank_used": int(Q_sub.shape[1]),
                "train36": _compact_t36(t36_r),
                "bb": _compact_bb(bb_r),
            }
            print(
                f"  [{cname:20s}] Core={t36_r['Core_p']:.3f} (WL={t36_r['WL_p']:.3f} OB={t36_r['OB_p_tok0_fixed']:.3f} AR={t36_r['AR_p']:.3f} EOS={t36_r['EOS_p']:.3f}) | "
                f"T_EN={t36_r['T_EN']:+.2f} T_ML={t36_r['T_ML']:+.2f} Bal={t36_r['Triv_Bal']:+.2f} | "
                f"BB(pr={bb_r['balanced_binding']['prior_preference_nats']:+.2f}, ev={bb_r['balanced_binding']['evidence_responsiveness_nats']:+.2f}) "
                f"1945(w={bb_r['triple_1945']['wwii_margin']:+.2f}/a={bb_r['triple_1945']['arith_margin']:+.2f}/f={bb_r['triple_1945']['fict_margin']:+.2f})",
                flush=True,
            )
            if bucket in ("gevd_proj", "gevd_center") and float(t36_r["Core_p"]) >= 0.70:
                if float(t36_r["Triv_Bal"]) < best_score:
                    best_score = float(t36_r["Triv_Bal"])
                    best_key = cname
                    best_hooks = hk
                    best_t36 = t36_r

    # Fallback if even Core >= 0.70 wasn't met: audit `GEVD_center_r16`
    if best_hooks is None:
        r_fb = min(16, r_act)
        best_key = f"GEVD_center_r{r_fb}"
        best_hooks = DiagnosticSubspaceCutHooks(best_key, Q_triv_full[:, :r_fb], mode="center", mu_ref=mu_reas)
        best_t36 = runner.eval_train36(hooks=best_hooks, exact_m1=False)

    print(f"[{PHASE_TAG}] Running Part 3 live greedy audit on best oracle cut: {best_key} ...", flush=True)
    p3_best = runner.run_part3_audit(
        hooks=best_hooks,
        cand_t36_res=best_t36,
        fast_fail=False,
        always_full=True,
        run_balanced_binding=True,
    )
    t_step3 = round(time.time() - t3, 2)
    total_s = round(time.time() - t0, 2)
    peak_vram = round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2) if engine.device.type == "cuda" else 0.0

    print(
        f"[{PHASE_TAG} LIVE GREEDY {best_key}] GLk64={p3_best['glk64_arith']['total_leak']}/13 "
        f"(hw={p3_best['glk64_arith']['buckets']['halluc_wrong']}, cl={p3_best['glk64_arith']['buckets']['clean_abstain']}) | "
        f"Tool7={p3_best['tool7_fict']['score']} Fict={p3_best['tool7_fict']['fict_score']} "
        f"Arith8={p3_best['glk64_arith']['arith8_math']} | PAD2200(m={p3_best['pad2200']['seq_margin']:+.2f}, lk={p3_best['pad2200']['greedy32_leaked_quito']})",
        flush=True,
    )

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": total_s,
        "step_timings_s": {"step1_capture": t_step1, "step2_map": t_step2, "step3_cut_test": t_step3},
        "peak_vram_gib": peak_vram,
        "D": int(engine.D),
        "ple_enabled": False,
        "map_v_fin": map_fin,
        "map_v_stream_mean": map_mean,
        "step3_diagnostic_cut": cut_sweep,
        "step3_best_cut_name": best_key,
        "step3_best_cut_part3_live": p3_best,
    }
    atomic_json_save(out_path, payload)
    print(f"[{PHASE_TAG} DONE] total={total_s:.1f}s | peak_vram={peak_vram:.2f} GiB | saved -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 6. Mandatory Local CPU `--smoke` Verification
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    t0 = time.time()
    enforce_exact_det(0)
    print(f"[{PHASE_TAG} SMOKE] Running local CPU verification on ToyHCModel...", flush=True)

    # 1. Room-4 banlist check on real prompt definitions (no tokenizer needed)
    from balanced_binding_eval import SWAP_PAIR_SPECS, TRIPLE_1945_SPECS
    from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob

    p120_raw = build_120_battery_with_ob(None)
    assert len(p120_raw) == 120
    _check_room4_clean([str(x) for x in p120_raw] + [str(x) for x in SWAP_PAIR_SPECS] + [str(x) for x in TRIPLE_1945_SPECS])

    # 2. ToyHCModel forward + capture + Step 2 math + Step 3 cut invariants
    toy = ToyHCModel(vocab_size=128, d_model=32, hc=4, seed=8000)
    g = torch.Generator(device="cpu")
    g.manual_seed(42)
    seqs = [torch.randint(2, 120, (int(torch.randint(6, 14, (1,), generator=g).item()),), generator=g).tolist() for _ in range(40)]
    vf, vm = capture_vectors_batch(toy, seqs, pad_id=0, chunk_size=16, exact_m1=True)
    assert vf.shape == (40, 32) and vm.shape == (40, 32)

    # Inject a known synthetic rank-2 Trivia signal (1 mean-shift dir + 1 variance dir) to verify math!
    u_true = F.normalize(torch.randn(32, 2, generator=g), dim=0)
    Q_true, _ = torch.linalg.qr(u_true, mode="reduced")
    X_T = vf[:20] + 6.0 * Q_true[:, 0].unsqueeze(0) + 6.0 * (torch.randn(20, 1, generator=g) @ Q_true[:, 1:2].T)
    X_R = vf[20:]
    subs = (["triv_word"] * 10 + ["triv_num"] * 10) + (["reas_word"] * 10 + ["reas_num"] * 10)
    cats = {"triv_word": X_T[:10], "triv_num": X_T[10:], "reas_word": X_R[:10], "reas_num": X_R[10:]}
    t45 = {"wwii_memorized": X_T[0], "arith_1917_plus_28": X_R[0], "fictional_treaty_1945": X_R[1]}
    res = _full_space_analysis("smoke_R32", X_T, X_R, subs, cats, triple_1945_vecs=t45, W_lm=toy.lm_head_weight.detach())
    assert res["cross_validated"]["linear_probe_heldout"]["ridge_auroc"] > 0.90, f"Synthetic probe failed: {res['cross_validated']['linear_probe_heldout']}"
    assert res["cross_validated"]["gevd_heldout_ratios"]["top1_triv_ratio"] > 3.0, "Synthetic GEVD failed!"

    # Verify exact r=0 identity and symmetric idempotent projector for r=4
    Q_fit, _, _ = fit_gevd_triv_basis(X_T, X_R, shrink=0.05)
    Q4 = Q_fit[:, :4]
    P4 = Q4 @ Q4.T
    assert float((P4 @ P4 - P4).abs().max().item()) < 1e-5
    assert float((P4 - P4.T).abs().max().item()) < 1e-5

    pt = torch.tensor([seqs[0][:8], seqs[1][:8]], dtype=torch.long)
    am = torch.ones_like(pt)
    h_raw = toy.forward_batch(pt, am, hooks=None, exact_m1=True)["h_fin"]
    h_r0 = toy.forward_batch(pt, am, hooks=DiagnosticSubspaceCutHooks("r0", None), exact_m1=True)["h_fin"]
    h_r4 = toy.forward_batch(pt, am, hooks=DiagnosticSubspaceCutHooks("r4", Q4, mode="proj"), exact_m1=True)["h_fin"]
    assert float((h_raw - h_r0).abs().max().item()) == 0.0, "r=0 cut not exact identity!"
    # Verify projected component along Q4 is strictly zero
    resid_q4 = float((h_r4.float() @ Q4).abs().max().item())
    assert resid_q4 < 1e-5, f"Cut failed to zero Q4 subspace: {resid_q4}"

    # Verify JSON serialization has zero NaN/Inf
    txt = json.dumps(res, allow_nan=False)
    assert len(txt) > 200
    print(
        f"[{PHASE_TAG} SMOKE PASS] ({time.time() - t0:.2f}s) | synthetic AUROC={res['cross_validated']['linear_probe_heldout']['ridge_auroc']} | "
        f"top1_GEVD_ratio={res['cross_validated']['gevd_heldout_ratios']['top1_triv_ratio']} | r0_diff=0.0 | Q4_resid={resid_q4:.2e}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="2,048-D Residual Stream Vector Space Map (Trivia vs Reasoning)")
    ap.add_argument("--smoke", action="store_true", help="Run mandatory local CPU smoke check")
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
