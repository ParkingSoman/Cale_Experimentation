#!/usr/bin/env python3
"""Phase 1: Pure-Geometry Smooth-Field Frontier X-Ray & 5-Operator Bake-Off (`smooth_core_frontier_xray.py`).

100% ZERO SGD, ZERO reasoning/trivia labels during extraction, ZERO eval/interview leakage,
strict `no_dc` (`F(0) == 0`), exact `TF32=False` determinism (`det = 0.0`).

Implements the **Maximal 100%-Smooth Core Principle**:
  - Decouples **Pillar 1 (De-Spiking / Smooth-Field Definition)** from **Pillar 2 (<3B Continuous-Field Matching)**.
  - Treats each MoE layer `F_L: R^{2048} -> R^{2048}` purely as a deterministic mathematical vector field.
  - Sweeps two label-free physical smoothness ladders:
      * Ladder A: Exact zero-anchored Ornstein-Uhlenbeck Heat Kernel `H_t[F](x)`
                  (`H_t[F](x) = e^{+t} * (E_z[F(e^{-t} x + sqrt(1-e^{-2t}) z)] - E_z[F(sqrt(1-e^{-2t}) z)])`),
                  which preserves 100% of degree-1 linear structure, satisfies `H_t[F](0) == 0`,
                  and damps degree-k spiky modes by exact `e^{-(k-1)t}`.
      * Ladder B: Direct Router & Gate Melting `F_L^{(T, c)}(x)` (Top-8 -> Softmax `T in {1, 2, 4, inf}`
                  crossed with smooth `Mirror(c)` gate cap + combined `SoftRouter + H_t`).
  - Measures intrinsic operator geometry via exact autograd JVPs:
      * Dirichlet roughness energy `E[||J_F||_F^2] / E[||F||_2^2]`
      * Nonlinear Active Input Subspace `C_act = E[J_R^T J_R]` (`eff_rank`, `r90`, `r99`)
      * Nonlinear Output Subspace `C_out = E[R R^T]` (`eff_rank`, `r90`, `r99`)
      * Exact Hermite degree-1 / degree-2 / degree-3+ energy breakdown
      * Cross-layer subspace alignment (`V_act[L]` vs `V_act[L']`, `U_out[L]` vs `U_out[L']`)
  - Runs a head-to-head bake-off of 5 genuinely distinct `< 23.0M` params/layer (`< 2.98B` total)
    `0`-SGD continuous-field representations on BOTH fresh synthetic ellipsoid draws (zero text
    overfitting possible!) AND disjoint held-out real diverse tokens:
      * `Op0_OnlyLinear`                       (`4.19M`/L -> `0.17B` core)
      * `Op1_FrozenSwiGLU`                     (`21.89M`/L -> last session's frozen-atom baseline)
      * `Op2_ActiveSubspace_SynthesizedSwiGLU` (`11.5M–18.9M`/L -> 8,192 newly synthesized smooth switches)
      * `Op3_ActiveSubspace_ExactPoly2`        (`9.73M`/L -> `0.39B` core, exact complete degree-2 tensor!)
      * `Op4_ActiveSubspace_KernelRBF`         (`10.48M`/L -> `0.42B` core, 6,144 multi-scale RBF anchors)
      * `Op5_SmoothRouterAtlas`                (`9.69M`/L -> `0.39B` core, 64-mode continuous router tensor)
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_LAB_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_LAB_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jspace_lens_builder import load_clean_calibration_texts  # noqa: E402
from jspace_qwen4_engine import Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Pure Mathematical Helpers (Exact fp64 Ridge CV, Metrics, Spectrum)
# ---------------------------------------------------------------------------

def capped_silu(z: torch.Tensor, mirror_cap: Optional[float] = None) -> torch.Tensor:
    s = F.silu(z)
    if mirror_cap is None or mirror_cap <= 0.0:
        return s
    c = float(mirror_cap)
    return torch.where(s > 0.0, c * torch.tanh(s / c), s)


@torch.no_grad()
def eval_field_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> Dict[str, float]:
    yt = y_true.float()
    yp = y_pred.float()
    err_sq = float((yt - yp).pow(2).sum().item())
    tot_sq = max(float(yt.pow(2).sum().item()), 1e-12)
    r2 = 1.0 - err_sq / tot_sq
    cos = float(F.cosine_similarity(yt, yp, dim=-1).mean().item())
    rms_t = float(yt.pow(2).mean().sqrt().clamp_min(1e-8).item())
    rms_p = float(yp.pow(2).mean().sqrt().clamp_min(1e-8).item())
    return {
        "r2": round(r2, 5),
        "cos": round(cos, 5),
        "rms_ratio": round(rms_p / rms_t, 4),
    }


@torch.no_grad()
def spectrum_summary_from_evals(evals_desc: torch.Tensor) -> Dict[str, float]:
    ev = evals_desc.double().clamp_min(0.0)
    tot = float(ev.sum().item())
    if tot <= 1e-18:
        return {"eff_rank": 0.0, "r50": 0, "r90": 0, "r95": 0, "r99": 0}
    p = (ev / tot).clamp_min(1e-18)
    ent = float(-(p * p.log()).sum().item())
    cs = torch.cumsum(p, dim=0)
    r50 = int((cs < 0.50).sum().item()) + 1
    r90 = int((cs < 0.90).sum().item()) + 1
    r95 = int((cs < 0.95).sum().item()) + 1
    r99 = int((cs < 0.99).sum().item()) + 1
    return {
        "eff_rank": round(math.exp(ent), 2),
        "r50": min(r50, int(ev.numel())),
        "r90": min(r90, int(ev.numel())),
        "r95": min(r95, int(ev.numel())),
        "r99": min(r99, int(ev.numel())),
    }


@torch.no_grad()
def solve_ridge_eigen_cv(
    x_tr: torch.Tensor,          # [N_tr, P] fp32 (GPU or CPU)
    y_tr: torch.Tensor,          # [N_tr, D_out] fp32
    x_va: torch.Tensor,          # [N_va, P] fp32
    y_va: torch.Tensor,          # [N_va, D_out] fp32
    ridge_grid: Sequence[float] = (1e-8, 1e-6, 1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0),
    chunk_n: int = 8192,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact fp64 eigendecomposition ridge solve with CV across all lambdas in ONE `eigh` (`0` SGD, `no_dc`).

    Returns `W [D_out, P]` fp32 minimizing `||Y_tr - X_tr W^T||_F^2 + lam ||W||_F^2`.
    """
    dev = x_tr.device
    N_tr, P = int(x_tr.shape[0]), int(x_tr.shape[1])
    N_va = int(x_va.shape[0])
    D_out = int(y_tr.shape[1])

    G = torch.zeros((P, P), dtype=torch.float64, device=dev)
    XtY = torch.zeros((P, D_out), dtype=torch.float64, device=dev)
    for i0 in range(0, N_tr, chunk_n):
        i1 = min(i0 + chunk_n, N_tr)
        xb = x_tr[i0:i1].double()
        yb = y_tr[i0:i1].double()
        G.add_(xb.T @ xb)
        XtY.add_(xb.T @ yb)

    G = 0.5 * (G + G.T)
    mean_diag = max(float(torch.diagonal(G).mean().item()), 1e-12)
    evals, evecs = torch.linalg.eigh(G)  # exact fp64 on GPU or CPU!
    evals = evals.clamp_min(0.0)
    qt_xty = evecs.T @ XtY  # [P, D_out] fp64

    # Pre-project validation features into eigenbasis once
    xv_q = torch.empty((N_va, P), dtype=torch.float64, device=dev)
    for i0 in range(0, N_va, chunk_n):
        i1 = min(i0 + chunk_n, N_va)
        xv_q[i0:i1] = x_va[i0:i1].double() @ evecs

    y_va_sq = max(sum(float(y_va[i0 : min(i0 + chunk_n, N_va)].double().pow(2).sum().item()) for i0 in range(0, N_va, chunk_n)), 1e-12)
    y_tr_sq = max(sum(float(y_tr[i0 : min(i0 + chunk_n, N_tr)].double().pow(2).sum().item()) for i0 in range(0, N_tr, chunk_n)), 1e-12)
    # Exact train MSE shortcut via eigenbasis: ||Y - X W||^2 = ||Y||^2 - sum_i (2*s/(s+l) - s^2/(s+l)^2) ||(Q^T X^T Y)_i||^2 / s_i
    # Even simpler and exact: evaluate directly or use exact spectral norm formula!
    # Note: for s_i > 0, (X W)^T (X W) = sum_i s_i / (s_i+l)^2 ||b_i||^2 and 2 Y^T X W = 2 sum_i 1/(s_i+l) ||b_i||^2
    b_sq = qt_xty.pow(2).sum(dim=1)  # [P] fp64

    best_rel = float(ridge_grid[0])
    best_va_mse = float("inf")
    best_tr_mse = float("inf")
    best_df = 0.0

    for rel_lam in ridge_grid:
        lam = float(rel_lam) * mean_diag
        inv = 1.0 / (evals + lam)
        coef = inv.unsqueeze(1) * qt_xty  # [P, D_out] fp64
        va_err = 0.0
        for i0 in range(0, N_va, chunk_n):
            i1 = min(i0 + chunk_n, N_va)
            diff = y_va[i0:i1].double() - (xv_q[i0:i1] @ coef)
            va_err += float(diff.pow(2).sum().item())
        if va_err < best_va_mse:
            best_va_mse = va_err
            best_rel = float(rel_lam)
            best_df = float((evals * inv).sum().item())
            # Exact algebraic train MSE (zero extra matmul!)
            tr_reduction = float(((2.0 * inv - evals * inv.pow(2)) * b_sq).sum().item())
            best_tr_mse = max(0.0, y_tr_sq - tr_reduction)

    lam_opt = best_rel * mean_diag
    w_t = evecs @ ((1.0 / (evals + lam_opt)).unsqueeze(1) * qt_xty)  # [P, D_out] fp64
    w_mat = w_t.T.float().contiguous()  # [D_out, P]
    r2_tr = 1.0 - best_tr_mse / y_tr_sq
    r2_va = 1.0 - best_va_mse / y_va_sq
    del G, XtY, evals, evecs, qt_xty, xv_q
    return w_mat, {
        "best_rel_lam": best_rel,
        "eff_df": round(best_df, 1),
        "r2_tr": round(r2_tr, 5),
        "r2_va": round(r2_va, 5),
        "overfit_gap": round(r2_tr - r2_va, 5),
    }


# ---------------------------------------------------------------------------
# 2. Exact Single-Layer MoE Field Evaluators (Top-8, SoftRouter, MeanField, H_t)
# ---------------------------------------------------------------------------

class LayerMoEField:
    """Exact GPU-resident fp32 mathematical vector field `F_L: R^D -> R^D` for one Qwen4 MoE layer."""

    def __init__(
        self,
        router_w: torch.Tensor,  # [E, D] fp32
        gate_w: torch.Tensor,    # [E, C, D] fp32
        up_w: torch.Tensor,      # [E, C, D] fp32
        down_w: torch.Tensor,    # [E, D, C] fp32
        top_k: int = 8,
    ) -> None:
        self.router_w = router_w.float().contiguous()
        self.gate_w = gate_w.float().contiguous()
        self.up_w = up_w.float().contiguous()
        self.down_w = down_w.float().contiguous()
        self.E, self.C, self.D = int(gate_w.shape[0]), int(gate_w.shape[1]), int(gate_w.shape[2])
        self.top_k = int(top_k)
        self.device = gate_w.device

    @torch.no_grad()
    def eval_top8(
        self,
        x: torch.Tensor,
        mirror_cap: Optional[float] = None,
        chunk_n: int = 4096,
    ) -> torch.Tensor:
        """Exact Top-8 hard-routed MoE field evaluation (zero-padding-free for heavy hub experts!)."""
        N = int(x.shape[0])
        out = torch.empty((N, self.D), dtype=torch.float32, device=self.device)
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb = x[i0:i1].to(self.device, dtype=torch.float32)
            nb = int(xb.shape[0])
            rl = F.linear(xb, self.router_w)
            tv, ti = torch.topk(rl, k=self.top_k, dim=-1)
            tw = F.softmax(tv, dim=-1)

            flat_e = ti.reshape(-1)
            flat_w = tw.reshape(-1)
            flat_tok = torch.arange(nb, device=self.device).unsqueeze(1).expand(-1, self.top_k).reshape(-1)
            uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
            order = torch.argsort(inv, stable=True)
            inv_s = inv[order]
            tok_s = flat_tok[order]
            w_s = flat_w[order]
            slot_s = order

            cnts = torch.bincount(inv_s, minlength=uniq_e.numel())
            starts = torch.zeros_like(cnts)
            if cnts.numel() > 1:
                starts[1:] = torch.cumsum(cnts[:-1], dim=0)
            e_order = torch.argsort(cnts, descending=True, stable=True)

            n_tot = int(tok_s.numel())
            y_slots = torch.zeros((n_tot, self.D), dtype=torch.float32, device=self.device)

            # Adaptive bucketing: run heavy experts (cnt > 256) directly with ZERO padding waste;
            # batch light experts in small buckets (16) so peak temp VRAM stays < 150 MiB!
            cnts_cpu = cnts[e_order].tolist()
            starts_cpu = starts[e_order].tolist()
            e_real_cpu = uniq_e[e_order].tolist()
            idx_pos = 0
            n_u = len(cnts_cpu)
            while idx_pos < n_u and cnts_cpu[idx_pos] > 256:
                c_i = cnts_cpu[idx_pos]
                s_i = starts_cpu[idx_pos]
                e_i = e_real_cpu[idx_pos]
                tk_i = tok_s[s_i : s_i + c_i]
                sl_i = slot_s[s_i : s_i + c_i]
                wt_i = w_s[s_i : s_i + c_i].unsqueeze(-1)
                xe = xb.index_select(0, tk_i)
                h = capped_silu(F.linear(xe, self.gate_w[e_i]), mirror_cap) * F.linear(xe, self.up_w[e_i])
                ye = F.linear(h, self.down_w[e_i]) * wt_i
                y_slots.index_copy_(0, sl_i, ye)
                idx_pos += 1

            bucket = 16
            for b0 in range(idx_pos, n_u, bucket):
                b_ids = e_order[b0 : min(b0 + bucket, n_u)]
                b_cnts = cnts[b_ids]
                max_c = int(b_cnts[0].item())
                if max_c == 0:
                    break
                e_real = uniq_e[b_ids]
                b_starts = starts[b_ids]
                ar = torch.arange(max_c, device=self.device).unsqueeze(0)
                valid = ar < b_cnts.unsqueeze(1)
                pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_tot - 1)
                tok_mat = tok_s[pos_mat]
                slot_mat = slot_s[pos_mat]
                x_pad = xb[tok_mat] * valid.unsqueeze(-1).float()

                gb = self.gate_w.index_select(0, e_real)
                ub = self.up_w.index_select(0, e_real)
                db = self.down_w.index_select(0, e_real)
                g_act = capped_silu(torch.bmm(x_pad, gb.transpose(1, 2)), mirror_cap)
                u_act = torch.bmm(x_pad, ub.transpose(1, 2))
                y_pad = torch.bmm(g_act * u_act, db.transpose(1, 2)) * w_s[pos_mat].unsqueeze(-1)
                y_slots.index_copy_(0, slot_mat[valid], y_pad[valid])

            out[i0:i1] = y_slots.view(nb, self.top_k, self.D).sum(dim=1)
        return out

    @torch.no_grad()
    def eval_soft_router(
        self,
        x: torch.Tensor,
        temp: Optional[float] = 2.0,     # None or <=0 => router-free uniform mean field (T = inf)!
        mirror_cap: Optional[float] = 1.28,
        chunk_n: int = 2048,
        expert_chunk: int = 32,
    ) -> torch.Tensor:
        """Exact continuous soft-routed MoE field `sum_e p_e^(T)(x) E_e^{(c)}(x)` across ALL E experts."""
        N = int(x.shape[0])
        out = torch.zeros((N, self.D), dtype=torch.float32, device=self.device)
        uniform = (temp is None) or (float(temp) <= 0.0) or math.isinf(float(temp))
        inv_e = 1.0 / float(self.E)

        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            xb = x[i0:i1].to(self.device, dtype=torch.float32)  # [nb, D]
            nb = int(xb.shape[0])
            if not uniform:
                p_mat = F.softmax(F.linear(xb, self.router_w) / float(temp), dim=-1)  # [nb, E]
            acc = torch.zeros((nb, self.D), dtype=torch.float32, device=self.device)
            for e0 in range(0, self.E, expert_chunk):
                e1 = min(e0 + expert_chunk, self.E)
                be = e1 - e0
                # [be, nb, D] via einsum or batched matmul
                gb = self.gate_w[e0:e1]  # [be, C, D]
                ub = self.up_w[e0:e1]
                db = self.down_w[e0:e1]  # [be, D, C]
                # Flatten [be*C, D] -> 1 big GEMM (ultra-fast on A100!)
                g_all = F.linear(xb, gb.reshape(be * self.C, self.D)).view(nb, be, self.C)
                u_all = F.linear(xb, ub.reshape(be * self.C, self.D)).view(nb, be, self.C)
                act = capped_silu(g_all, mirror_cap) * u_all  # [nb, be, C]
                if uniform:
                    act = act * inv_e
                else:
                    act = act * p_mat[:, e0:e1].unsqueeze(-1)
                # [be, nb, C] @ [be, C, D] -> [be, nb, D] -> sum over be
                y_chunk = torch.bmm(act.permute(1, 0, 2), db.transpose(1, 2)).sum(dim=0)
                acc.add_(y_chunk)
            out[i0:i1] = acc
        return out

    def forward_differentiable(
        self,
        xb: torch.Tensor,                # [nb, D] requires_grad=True
        routing_mode: str = "top8",      # "top8" | "soft" | "uniform"
        temp: float = 2.0,
        mirror_cap: Optional[float] = None,
        expert_chunk: int = 32,
    ) -> torch.Tensor:
        """Differentiable single-layer MoE evaluation w.r.t. `xb` (for exact Jacobian Active Subspace)."""
        nb = int(xb.shape[0])
        if routing_mode == "top8":
            rl = F.linear(xb, self.router_w)
            tv, ti = torch.topk(rl, k=self.top_k, dim=-1)
            tw = F.softmax(tv, dim=-1)  # differentiable w.r.t. xb inside active cell!
            uniq_e = torch.unique(ti)
            acc = torch.zeros((nb, self.D), dtype=torch.float32, device=self.device)
            for e_t in uniq_e:
                e = int(e_t.item())
                mask_k = (ti == e)  # [nb, K]
                tok_w = (tw * mask_k.float()).sum(dim=-1)  # [nb]
                nz = (tok_w > 0).nonzero(as_tuple=False).reshape(-1)
                if nz.numel() == 0:
                    continue
                xe = xb.index_select(0, nz)
                h = capped_silu(F.linear(xe, self.gate_w[e]), mirror_cap) * F.linear(xe, self.up_w[e])
                ye = F.linear(h, self.down_w[e]) * tok_w.index_select(0, nz).unsqueeze(-1)
                acc = acc.index_add(0, nz, ye)
            return acc
        else:
            uniform = routing_mode == "uniform"
            p_mat = None if uniform else F.softmax(F.linear(xb, self.router_w) / float(temp), dim=-1)
            inv_e = 1.0 / float(self.E)
            acc = torch.zeros((nb, self.D), dtype=torch.float32, device=self.device)
            for e0 in range(0, self.E, expert_chunk):
                e1 = min(e0 + expert_chunk, self.E)
                be = e1 - e0
                gb = self.gate_w[e0:e1]
                ub = self.up_w[e0:e1]
                db = self.down_w[e0:e1]
                g_all = F.linear(xb, gb.reshape(be * self.C, self.D)).view(nb, be, self.C)
                u_all = F.linear(xb, ub.reshape(be * self.C, self.D)).view(nb, be, self.C)
                act = capped_silu(g_all, mirror_cap) * u_all
                if uniform:
                    act = act * inv_e
                else:
                    act = act * p_mat[:, e0:e1].unsqueeze(-1)
                y_chunk = torch.bmm(act.permute(1, 0, 2), db.transpose(1, 2)).sum(dim=0)
                acc = acc + y_chunk
            return acc


@torch.no_grad()
def build_ellipsoid_stencil(
    eig_vecs: torch.Tensor,     # [D, D] cols are eigenvectors of Sigma_raw
    eig_sqrt: torch.Tensor,     # [D] sqrt eigenvalues of Sigma_raw
    n_pairs: int = 16,
    seed: int = 2026,
) -> torch.Tensor:
    """Deterministic QR-orthogonalized Gaussian stencil `[n_pairs, D]` matching exact `Cov(z) = Sigma_raw`."""
    D = int(eig_sqrt.numel())
    dev = eig_vecs.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z_raw = torch.randn((n_pairs, D), generator=gen, dtype=torch.float64)
    if n_pairs <= D:
        q, _ = torch.linalg.qr(z_raw.T, mode="reduced")  # [D, n_pairs]
        z_orth = q.T * math.sqrt(float(D))               # exact E[z_i^2] = 1, pairwise orthogonal!
    else:
        z_orth = z_raw
    eps = (z_orth.to(dev) * eig_sqrt.double().unsqueeze(0)) @ eig_vecs.double().T
    return eps.float().contiguous()


@torch.no_grad()
def eval_zero_anchored_ou_heat_kernel(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,            # [N, D]
    stencil: torch.Tensor,      # [M, D] antithetic ellipsoid draws
    t: float,
) -> torch.Tensor:
    """Exact Zero-Anchored Ornstein-Uhlenbeck Heat Kernel `H_t[F](x)`:

        H_t[F](x) = e^{+t} * ( E_z[F(e^{-t} x + sqrt(1 - e^{-2t}) z)] - E_z[F(sqrt(1 - e^{-2t}) z)] )

    Properties:
      - Exact `no_dc`: `H_t[F](0) == 0` identically for ALL `t >= 0`.
      - Exact Degree-1 preservation: `H_t[W x] == W x` (100% preserved for ALL `t >= 0`!).
      - Exact exponential damping of degree-k modes by `e^{-(k-1)t}`.
    """
    if t <= 1e-8:
        return fn(x)
    alpha = math.exp(-float(t))
    beta = math.sqrt(max(0.0, 1.0 - alpha * alpha))
    inv_alpha = math.exp(float(t))
    M = int(stencil.shape[0])
    dev = x.device

    # Zero-anchor constant offset: E_z[F(beta * z)] over exact antithetic stencil (± beta * z)
    z_pts = torch.cat([beta * stencil, -beta * stencil], dim=0).to(dev)  # [2M, D]
    c0 = fn(z_pts).double().mean(dim=0, keepdim=True)  # [1, D]

    ax = (alpha * x).float()
    acc = torch.zeros(x.shape, dtype=torch.float64, device=dev)
    for m in range(M):
        dz = (beta * stencil[m : m + 1]).to(dev)
        acc.add_(fn(ax + dz).double())
        acc.add_(fn(ax - dz).double())
    mean_y = acc / float(2 * M)
    return ((mean_y - c0) * inv_alpha).float()


# ---------------------------------------------------------------------------
# 3. Exact Intrinsic Anatomy: Active Subspace `E[J_R^T J_R]` & Dirichlet Energy
# ---------------------------------------------------------------------------

def compute_active_subspace_and_roughness(
    field_diff_fn: Callable[[torch.Tensor], torch.Tensor],
    x_pts: torch.Tensor,          # [N_j, D] fp32
    y_pts: torch.Tensor,          # [N_j, D] fp32 (exact target F_tau(x_pts))
    w0_lin: torch.Tensor,         # [D, D] fp32 (degree-1 linear fit)
    ou_t: float = 0.0,
    ou_stencil: Optional[torch.Tensor] = None,  # [M_j, D]
    n_out_probes: int = 32,
    n_rand_probes: int = 16,
    seed: int = 77,
) -> Dict[str, Any]:
    """Compute exact Active Input Subspace `C_act = E[J_R^T J_R]`, Output Subspace `C_out`, and Dirichlet energy.

    Uses exact chain-rule identity `J_{H_t[F]}(x) = E_z[J_F(e^{-t} x + sqrt(1-e^{-2t}) z)]` (exact, zero
    variance blowup at small `t`, works seamlessly for BOTH `ou_t == 0` and `ou_t > 0`!).
    """
    dev = x_pts.device
    N_j, D = int(x_pts.shape[0]), int(x_pts.shape[1])

    with torch.no_grad():
        r_pts = y_pts - F.linear(x_pts, w0_lin)
        c_out = (r_pts.double().T @ r_pts.double()) / float(max(N_j, 1))
        c_out = 0.5 * (c_out + c_out.T)
        ev_out, vec_out = torch.linalg.eigh(c_out)
        ev_out = ev_out.clamp_min(0.0).flip(0)
        vec_out = vec_out.flip(1)  # [D, D] descending cols
        out_spec = spectrum_summary_from_evals(ev_out)

        # Build probe directions: top-`n_out_probes` of R(x) + `n_rand_probes` orthogonal Rademacher probes
        k_top = min(n_out_probes, D)
        u_top = vec_out[:, :k_top].float()  # [D, k_top]
        gen = torch.Generator(device="cpu").manual_seed(seed)
        g_rand = torch.randn((D, n_rand_probes), generator=gen, dtype=torch.float32).to(dev)
        # Project random probes orthogonal to u_top so variance estimator covers the entire D-space unbiasedly!
        g_rand = g_rand - u_top @ (u_top.T @ g_rand)
        q_rand, _ = torch.linalg.qr(g_rand, mode="reduced")  # [D, n_rand_probes]
        # Scale random probes to match exact expected trace over the (D - k_top) complement subspace
        rem_dim = max(D - k_top, 1)
        rand_w = math.sqrt(float(rem_dim) / float(max(n_rand_probes, 1)))
        probes = torch.cat([u_top, q_rand * rand_w], dim=1)  # [D, k_top + n_rand_probes]
        n_pr = int(probes.shape[1])

    # Accumulate `C_act = E[J_R^T J_R]` and `E[||J_F||_F^2]` via exact autograd VJP!
    c_act = torch.zeros((D, D), dtype=torch.float64, device=dev)
    jf_sq_sum = 0.0
    jr_sq_sum = 0.0
    w0_t = w0_lin.detach()

    alpha = math.exp(-float(ou_t)) if ou_t > 1e-8 else 1.0
    beta = math.sqrt(max(0.0, 1.0 - alpha * alpha)) if ou_t > 1e-8 else 0.0
    use_ou = (ou_t > 1e-8) and (ou_stencil is not None)
    st_pairs = min(6, int(ou_stencil.shape[0])) if use_ou else 0

    mb = 32
    for i0 in range(0, N_j, mb):
        i1 = min(i0 + mb, N_j)
        xb = x_pts[i0:i1].detach()
        nb = int(xb.shape[0])

        # For each output probe direction p_k, compute exact VJP `g_k = J_{H_t[F]}(x)^T p_k`!
        # When `use_ou`: exact chain rule `J_{H_t[F]}(x)^T p = (1/2M) sum_m [J_F(ax+bz)^T p + J_F(ax-bz)^T p]`!
        if not use_ou:
            x_req = xb.clone().requires_grad_(True)
            with torch.enable_grad():
                yb = field_diff_fn(x_req)  # [nb, D]
                # Batch over all n_pr probe directions cleanly using retain_graph!
                for k in range(n_pr):
                    pk = probes[:, k]  # [D]
                    scalar = (yb * pk.unsqueeze(0)).sum()
                    (gf,) = torch.autograd.grad(scalar, x_req, retain_graph=(k < n_pr - 1), create_graph=False)
                    # Exact residual VJP: J_R^T p_k = J_F^T p_k - W_0^T p_k
                    gr = gf - (w0_t.T @ pk).unsqueeze(0)
                    jf_sq_sum += float(gf.double().pow(2).sum().item())
                    jr_sq_sum += float(gr.double().pow(2).sum().item())
                    c_act.add_(gr.double().T @ gr.double())
        else:
            # Average exact VJP across `2 * st_pairs` antithetic perturbed points per minibatch!
            # Store `gf_avg [n_pr, nb, D]` to average BEFORE squaring (unbiased Jacobian of E_z[F]!)
            gf_avg = torch.zeros((n_pr, nb, D), dtype=torch.float32, device=dev)
            ax = alpha * xb
            for m in range(st_pairs):
                for sgn in (1.0, -1.0):
                    dz = (sgn * beta) * ou_stencil[m : m + 1].to(dev)
                    x_req = (ax + dz).detach().requires_grad_(True)
                    with torch.enable_grad():
                        yb = field_diff_fn(x_req)
                        for k in range(n_pr):
                            pk = probes[:, k]
                            scalar = (yb * pk.unsqueeze(0)).sum()
                            (gf,) = torch.autograd.grad(scalar, x_req, retain_graph=(k < n_pr - 1), create_graph=False)
                            gf_avg[k].add_(gf.detach())
            gf_avg.div_(float(2 * st_pairs))
            with torch.no_grad():
                for k in range(n_pr):
                    pk = probes[:, k]
                    gf = gf_avg[k]
                    gr = gf - (w0_t.T @ pk).unsqueeze(0)
                    jf_sq_sum += float(gf.double().pow(2).sum().item())
                    jr_sq_sum += float(gr.double().pow(2).sum().item())
                    c_act.add_(gr.double().T @ gr.double())

    with torch.no_grad():
        c_act.div_(float(max(N_j, 1)))
        c_act = 0.5 * (c_act + c_act.T)
        ev_act, vec_act = torch.linalg.eigh(c_act)
        ev_act = ev_act.clamp_min(0.0).flip(0)
        vec_act = vec_act.flip(1)
        act_spec = spectrum_summary_from_evals(ev_act)

        f_sq = max(float(y_pts.double().pow(2).sum().item()) / float(max(N_j, 1)), 1e-12)
        r_sq = max(float(r_pts.double().pow(2).sum().item()) / float(max(N_j, 1)), 1e-12)
        dirichlet_f = (jf_sq_sum / float(max(N_j, 1))) / f_sq
        dirichlet_r = (jr_sq_sum / float(max(N_j, 1))) / r_sq

    return {
        "v_act": vec_act.float(),           # [D, D] descending cols
        "ev_act": ev_act.float(),           # [D]
        "u_out": vec_out.float(),           # [D, D] descending cols
        "ev_out": ev_out.float(),           # [D]
        "act_spec": act_spec,
        "out_spec": out_spec,
        "dirichlet_f": round(dirichlet_f, 4),
        "dirichlet_r": round(dirichlet_r, 4),
    }


# ---------------------------------------------------------------------------
# 4. Five Distinct `< 23.0M`/Layer `0`-SGD Continuous-Field Operators (Pillar 2)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _project_and_whiten(
    x: torch.Tensor,           # [N, D]
    v_in: torch.Tensor,        # [D, r_in]
    inv_std: torch.Tensor,     # [r_in]
) -> torch.Tensor:
    return (x @ v_in) * inv_std.unsqueeze(0)


@torch.no_grad()
def fit_and_eval_all_operators(
    x_tr: torch.Tensor,             # [N_tr, D] fp32 on GPU
    y_tr: torch.Tensor,             # [N_tr, D] fp32 on GPU
    x_va: torch.Tensor,             # [N_va, D] fp32 on GPU (fresh ellipsoid OOD!)
    y_va: torch.Tensor,             # [N_va, D] fp32 on GPU
    x_real: Optional[torch.Tensor], # [N_real, D] fp32 on GPU (disjoint real text OOD!)
    y_real: Optional[torch.Tensor],
    w0_lin: torch.Tensor,           # [D, D] fp32 (already CV-solved)
    lin_cv: Dict[str, float],
    v_act: torch.Tensor,            # [D, D] Active Subspace eigenvectors (descending)
    ev_act: torch.Tensor,           # [D] Active Subspace eigenvalues (descending)
    u_out: torch.Tensor,            # [D, D] Output Subspace eigenvectors (descending)
    router_w: torch.Tensor,         # [E, D] fp32
    frozen_wg: torch.Tensor,        # [M_froz, D] fp32
    frozen_wu: torch.Tensor,        # [M_froz, D] fp32
    soft_temp: float = 2.0,
    mirror_cap: float = 1.28,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Fit & evaluate all 5 `< 23.0M`/L `0`-SGD continuous-field operators strictly OOD (`no_dc`!)."""
    dev = x_tr.device
    N_tr, D = int(x_tr.shape[0]), int(x_tr.shape[1])
    results: Dict[str, Any] = {}

    # Nonlinear residuals `R = Y - X W_0^T`
    y_va_lin = F.linear(x_va, w0_lin)
    r_va = y_va - y_va_lin
    if x_real is not None and y_real is not None:
        y_re_lin = F.linear(x_real, w0_lin)
    else:
        y_re_lin = None

    # Precompute exact fp64 FWL projector `(X_tr^T X_tr + eps I)^{-1}` ONCE for exact joint `(W_0*, D*)`!
    xtx = x_tr.double().T @ x_tr.double()
    xtx = 0.5 * (xtx + xtx.T)
    xtx_md = max(float(torch.diagonal(xtx).mean().item()), 1e-12)
    xtx_reg = xtx + (1e-6 * xtx_md) * torch.eye(D, dtype=torch.float64, device=dev)
    xtx_chol = torch.linalg.cholesky(xtx_reg)
    xty = x_tr.double().T @ y_tr.double()
    w0_proj = torch.cholesky_solve(xty, xtx_chol).T.float().contiguous()  # [D, D] exact un-shrunk OLS projector!
    r_tr_proj = y_tr - F.linear(x_tr, w0_proj)
    r_va_proj = y_va - F.linear(x_va, w0_proj)

    def _solve_fwl_joint(
        phi_tr: torch.Tensor,          # [N_tr, P]
        phi_va: torch.Tensor,          # [N_va, P]
        phi_re: Optional[torch.Tensor],
        u_o: Optional[torch.Tensor] = None,  # [D, ro] if operating in compressed output subspace
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
        """Exact Frisch-Waugh-Lovell joint `(W_0*, D*)` solve (`0` SGD, `no_dc`!)."""
        # Project X out of Phi cleanly: B_phi = (X^T X + eps I)^{-1} (X^T Phi)
        xtp = x_tr.double().T @ phi_tr.double()  # [D, P]
        b_phi = torch.cholesky_solve(xtp, xtx_chol).float()  # [D, P]
        phi_p_tr = phi_tr - x_tr @ b_phi
        phi_p_va = phi_va - x_va @ b_phi
        if u_o is not None:
            r_t = r_tr_proj @ u_o
            r_v = r_va_proj @ u_o
        else:
            r_t, r_v = r_tr_proj, r_va_proj
        d_mat, cv_st = solve_ridge_eigen_cv(phi_p_tr, r_t, phi_p_va, r_v)
        # Joint back-substitution + CV polish on full-rank `W_0*` against `(Y - Phi D^T)`!
        if u_o is not None:
            nl_tr = F.linear(phi_tr, d_mat) @ u_o.T
            nl_va = F.linear(phi_va, d_mat) @ u_o.T
        else:
            nl_tr = F.linear(phi_tr, d_mat)
            nl_va = F.linear(phi_va, d_mat)
        w0_star, w0_cv = solve_ridge_eigen_cv(x_tr, y_tr - nl_tr, x_va, y_va - nl_va)
        pred_va = F.linear(x_va, w0_star) + nl_va
        pred_re = None
        if phi_re is not None and x_real is not None:
            nl_re = (F.linear(phi_re, d_mat) @ u_o.T) if u_o is not None else F.linear(phi_re, d_mat)
            pred_re = F.linear(x_real, w0_star) + nl_re
        # Report true joint train/val R^2 and overfit gap on the FULL target Y!
        full_tr_r2 = eval_field_metrics(y_tr, F.linear(x_tr, w0_star) + nl_tr)["r2"]
        full_va_r2 = eval_field_metrics(y_va, pred_va)["r2"]
        cv_out = {
            "best_rel_lam": cv_st["best_rel_lam"],
            "w0_rel_lam": w0_cv["best_rel_lam"],
            "eff_df": cv_st["eff_df"],
            "r2_tr": round(full_tr_r2, 5),
            "r2_va": round(full_va_r2, 5),
            "overfit_gap": round(full_tr_r2 - full_va_r2, 5),
            "res_r2_va": cv_st["r2_va"],
        }
        del b_phi, phi_p_tr, phi_p_va, d_mat, nl_tr, nl_va, w0_star
        return pred_va, pred_re, cv_out

    def _pack_res(
        name: str,
        params_m: float,
        pred_va: torch.Tensor,
        pred_re: Optional[torch.Tensor],
        cv_st: Dict[str, float],
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        row: Dict[str, Any] = {
            "params_M_per_L": round(params_m, 2),
            "est_core_B_40L": round(40.0 * params_m / 1000.0, 3),
            "ellip_va": eval_field_metrics(y_va, pred_va),
            "cv": cv_st,
        }
        if pred_re is not None and y_real is not None:
            row["real_ood"] = eval_field_metrics(y_real, pred_re)
        if extra:
            row.update(extra)
        results[name] = row

    # ------------------------------------------------------------------
    # Op0: OnlyLinear W_0 (`4.19M`/L -> `0.17B` core)
    # ------------------------------------------------------------------
    _pack_res("Op0_OnlyLinear", (D * D) / 1e6, y_va_lin, y_re_lin, lin_cv)

    # Diagnostic ceiling: how much variance of `Y` survives projecting residual `R` onto `U_out[:, :r]`?
    out_ceil: Dict[str, float] = {}
    for ro in (64, 128, 256, 512):
        if ro > D:
            continue
        ur = u_out[:, :ro]
        y_va_proj = F.linear(x_va, w0_proj) + (r_va_proj @ ur) @ ur.T
        out_ceil[f"r{ro}_va_r2"] = eval_field_metrics(y_va, y_va_proj)["r2"]
    results["_output_subspace_ceiling"] = out_ceil

    # ------------------------------------------------------------------
    # Op1: FrozenSwiGLU (`21.89M`/L -> last session's exact frozen-atom baseline!)
    # ------------------------------------------------------------------
    m_froz = int(frozen_wg.shape[0])
    psi_tr_1 = capped_silu(F.linear(x_tr, frozen_wg), mirror_cap) * F.linear(x_tr, frozen_wu)
    psi_va_1 = capped_silu(F.linear(x_va, frozen_wg), mirror_cap) * F.linear(x_va, frozen_wu)
    psi_re_1 = (
        capped_silu(F.linear(x_real, frozen_wg), mirror_cap) * F.linear(x_real, frozen_wu)
        if x_real is not None else None
    )
    p_va_1, p_re_1, cv1 = _solve_fwl_joint(psi_tr_1, psi_va_1, psi_re_1, u_o=None)
    _pack_res("Op1_FrozenSwiGLU", (D * D + 3 * D * m_froz) / 1e6, p_va_1, p_re_1, cv1)
    del psi_tr_1, psi_va_1, psi_re_1

    # Helper to prepare Active-Subspace-Metric coordinates `z` + output subspace `u_o`
    # Weighting whitened active directions by `ev_act^0.25` prevents weak/dead tail axes from
    # swamping nonlinear triggers (Op2) or RBF distances (Op4), while preserving exact linear invariance!
    def _prep_subspace(r_in: int, r_out: int, use_metric_weight: bool = True):
        ri = min(r_in, D)
        ro = min(r_out, D)
        v_in = v_act[:, :ri].contiguous()
        u_o = u_out[:, :ro].contiguous()
        z_tr_raw = x_tr @ v_in
        inv_std = 1.0 / z_tr_raw.pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
        if use_metric_weight:
            ev_sub = ev_act[:ri].float().clamp_min(0.0)
            ev_max = float(ev_sub.max().clamp_min(1e-12).item())
            # Exact Jacobian relevance metric: dead axes (ev=0) collapse cleanly to 0, active axes stay ~O(1)
            mw = (ev_sub / ev_max).pow(0.25)
            # Normalize metric weights so total coordinate variance sum(mw^2) equals effective active dim `r_eff`
            r_eff = max(1.0, float((mw.pow(2).sum() / mw.pow(2).max().clamp_min(1e-8)).item()))
            mw = mw * math.sqrt(r_eff / max(float(mw.pow(2).sum().item()), 1e-8))
            coord_scale = inv_std * mw
        else:
            r_eff = float(ri)
            coord_scale = inv_std
        z_tr = z_tr_raw * coord_scale.unsqueeze(0)
        z_va = _project_and_whiten(x_va, v_in, coord_scale)
        z_re = _project_and_whiten(x_real, v_in, coord_scale) if x_real is not None else None
        return ri, ro, v_in, u_o, coord_scale, z_tr, z_va, z_re, r_eff

    # ------------------------------------------------------------------
    # Op2: ActiveSubspace_SynthesizedSwiGLU (`11.5M`/L at r=256, `18.9M`/L at r=512!)
    # Newly synthesized smooth quasi-orthogonal spherical triggers inside Active Subspace!
    # ------------------------------------------------------------------
    for ri_cfg, ro_cfg, m_syn in ((256, 256, 8192), (512, 512, 6144)):
        if ri_cfg > D or ro_cfg > D:
            ri_use, ro_use, m_use = min(ri_cfg, D), min(ro_cfg, D), min(m_syn, max(512, D * 20))
        else:
            ri_use, ro_use, m_use = ri_cfg, ro_cfg, m_syn
        ri, ro, v_in, u_o, coord_scale, z_tr, z_va, z_re, r_eff = _prep_subspace(ri_use, ro_use, use_metric_weight=True)
        gen = torch.Generator(device="cpu").manual_seed(seed + ri * 13)
        # Draw triggers aligned with the active metric so E[(w·z)^2] ~ 1.0 (sweet spot of SiLU curvature!)
        z_rms = z_tr.pow(2).mean(dim=0).sqrt().clamp_min(1e-6)  # [ri]
        wg_raw = torch.randn((m_use, ri), generator=gen).to(dev) * z_rms.unsqueeze(0)
        wu_raw = torch.randn((m_use, ri), generator=gen).to(dev) * z_rms.unsqueeze(0)
        # Normalize each row by its empirical activation std on z_tr so g·z has unit variance!
        wg_std = (wg_raw * z_rms.unsqueeze(0)).pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        wu_std = (wu_raw * z_rms.unsqueeze(0)).pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        wg_syn = wg_raw / wg_std
        wu_syn = wu_raw / wu_std
        n_sym = m_use // 4
        wu_syn[:n_sym] = wg_syn[:n_sym]

        psi_tr = capped_silu(F.linear(z_tr, wg_syn), mirror_cap) * F.linear(z_tr, wu_syn)
        psi_va = capped_silu(F.linear(z_va, wg_syn), mirror_cap) * F.linear(z_va, wu_syn)
        psi_re = (capped_silu(F.linear(z_re, wg_syn), mirror_cap) * F.linear(z_re, wu_syn)) if z_re is not None else None
        p_va_2, p_re_2, cv2 = _solve_fwl_joint(psi_tr, psi_va, psi_re, u_o=u_o)
        p_cnt = (D * D + D * (ri + ro) + m_use * (2 * ri + ro)) / 1e6
        _pack_res(f"Op2_ActSub_SynSwiGLU_r{ri}x{ro}_M{m_use}", p_cnt, p_va_2, p_re_2, cv2)
        del psi_tr, psi_va, psi_re, wg_syn, wu_syn
        if ri_cfg > D:
            break

    # ------------------------------------------------------------------
    # Op3: ActiveSubspace_ExactPoly2 (`9.73M`/L -> `0.39B` core!)
    # Exact complete quadratic tensor over ALL `ri*(ri+1)/2` symmetric monomials in `V_act^T x`!
    # ------------------------------------------------------------------
    ri_p2 = min(128, D)
    ro_p2 = min(512, D)
    ri, ro, v_in, u_o, coord_scale, z_tr, z_va, z_re, r_eff = _prep_subspace(ri_p2, ro_p2, use_metric_weight=True)
    tri_i, tri_j = torch.triu_indices(ri, ri, offset=0, device=dev)
    n_mon = int(tri_i.numel())
    mon_scale = torch.where(tri_i == tri_j, torch.ones(n_mon, device=dev), torch.full((n_mon,), math.sqrt(2.0), device=dev))
    phi_tr_3 = (z_tr[:, tri_i] * z_tr[:, tri_j]) * mon_scale.unsqueeze(0)
    phi_va_3 = (z_va[:, tri_i] * z_va[:, tri_j]) * mon_scale.unsqueeze(0)
    phi_re_3 = ((z_re[:, tri_i] * z_re[:, tri_j]) * mon_scale.unsqueeze(0)) if z_re is not None else None
    p_va_3, p_re_3, cv3 = _solve_fwl_joint(phi_tr_3, phi_va_3, phi_re_3, u_o=u_o)
    p_cnt3 = (D * D + D * (ri + ro) + n_mon * ro) / 1e6
    _pack_res(f"Op3_ActSub_ExactPoly2_r{ri}x{ro}", p_cnt3, p_va_3, p_re_3, cv3, extra={"n_monomials": n_mon})
    del phi_tr_3, phi_va_3, phi_re_3

    # ------------------------------------------------------------------
    # Op4: ActiveSubspace_KernelRBF (`10.48M`/L -> `0.42B` core!)
    # Smooth Multi-Scale Analytical Nyström RBF Kernel Field (strict no_dc: K(z,a) - K(0,a)!)
    # ------------------------------------------------------------------
    ri_k = min(256, D)
    ro_k = min(512, D)
    m_anc = min(6144, N_tr // 2)
    ri, ro, v_in, u_o, coord_scale, z_tr, z_va, z_re, r_eff = _prep_subspace(ri_k, ro_k, use_metric_weight=True)
    step_a = max(1, N_tr // m_anc)
    anc = z_tr[::step_a][:m_anc].contiguous()
    m_anc = int(anc.shape[0])
    # Calibrate RBF bandwidths to TRUE metric radius `2 * E[||z||^2] = 2 * r_eff`!
    base_d2 = max(2.0 * float(z_tr.pow(2).sum(dim=1).mean().item()), 1e-4)
    scales = torch.empty((m_anc,), dtype=torch.float32, device=dev)
    s_grid = (0.5 * base_d2, 2.0 * base_d2, 8.0 * base_d2)
    for idx_s, sv in enumerate(s_grid):
        scales[idx_s::3] = sv
    inv_2s2 = 1.0 / scales.unsqueeze(0)
    anc_sq = anc.pow(2).sum(dim=1, keepdim=True).T
    k_zero = torch.exp(-anc_sq * inv_2s2)

    def _rbf_feats(z: torch.Tensor, ch: int = 4096) -> torch.Tensor:
        nf = int(z.shape[0])
        out_k = torch.empty((nf, m_anc), dtype=torch.float32, device=dev)
        for j0 in range(0, nf, ch):
            j1 = min(j0 + ch, nf)
            zb = z[j0:j1]
            d2 = (zb.pow(2).sum(dim=1, keepdim=True) + anc_sq - 2.0 * (zb @ anc.T)).clamp_min(0.0)
            out_k[j0:j1] = torch.exp(-d2 * inv_2s2) - k_zero
        return out_k

    k_tr = _rbf_feats(z_tr)
    k_va = _rbf_feats(z_va)
    k_re = _rbf_feats(z_re) if z_re is not None else None
    p_va_4, p_re_4, cv4 = _solve_fwl_joint(k_tr, k_va, k_re, u_o=u_o)
    p_cnt4 = (D * D + D * (ri + ro) + m_anc * (ri + ro)) / 1e6
    _pack_res(f"Op4_ActSub_KernelRBF_r{ri}x{ro}_M{m_anc}", p_cnt4, p_va_4, p_re_4, cv4)
    del k_tr, k_va, k_re, anc

    # ------------------------------------------------------------------
    # Op5: SmoothRouterAtlas (`9.69M`/L -> `0.39B` core!)
    # State-dependent continuous hyper-linear field: `W_0 x + U_out (sum_{c=1}^C alpha_c(x) A_c) V_act^T x`
    # ------------------------------------------------------------------
    ri_ra = min(128, D)
    ro_ra = min(512, D)
    c_modes = min(64, int(router_w.shape[0]))
    ri, ro, v_in, u_o, coord_scale, z_tr, z_va, z_re, r_eff = _prep_subspace(ri_ra, ro_ra, use_metric_weight=True)

    p_tr_raw = F.softmax(F.linear(x_tr, router_w) / max(float(soft_temp), 0.25), dim=-1)
    p_va_raw = F.softmax(F.linear(x_va, router_w) / max(float(soft_temp), 0.25), dim=-1)
    g_p = (p_tr_raw.double().T @ p_tr_raw.double()) / float(max(N_tr, 1))
    g_p = 0.5 * (g_p + g_p.T)
    ev_p, vec_p = torch.linalg.eigh(g_p)
    q_c = vec_p[:, -c_modes:].flip(1).float().contiguous()
    a_tr = p_tr_raw @ q_c
    a_va = p_va_raw @ q_c
    a_inv_std = 1.0 / a_tr.pow(2).mean(dim=0).sqrt().clamp_min(1e-5)
    a_tr = a_tr * a_inv_std.unsqueeze(0)
    a_va = a_va * a_inv_std.unsqueeze(0)

    phi_tr_5 = (a_tr.unsqueeze(2) * z_tr.unsqueeze(1)).reshape(N_tr, c_modes * ri)
    phi_va_5 = (a_va.unsqueeze(2) * z_va.unsqueeze(1)).reshape(int(x_va.shape[0]), c_modes * ri)
    phi_re_5 = None
    if x_real is not None and z_re is not None:
        p_re_raw = F.softmax(F.linear(x_real, router_w) / max(float(soft_temp), 0.25), dim=-1)
        a_re = (p_re_raw @ q_c) * a_inv_std.unsqueeze(0)
        phi_re_5 = (a_re.unsqueeze(2) * z_re.unsqueeze(1)).reshape(int(x_real.shape[0]), c_modes * ri)
        del p_re_raw, a_re
    p_va_5, p_re_5, cv5 = _solve_fwl_joint(phi_tr_5, phi_va_5, phi_re_5, u_o=u_o)
    p_cnt5 = (D * D + D * (ri + ro) + int(router_w.shape[0]) * c_modes + (c_modes * ri) * ro) / 1e6
    _pack_res(f"Op5_SmoothRouterAtlas_C{c_modes}_r{ri}x{ro}", p_cnt5, p_va_5, p_re_5, cv5)
    del phi_tr_5, phi_va_5, phi_re_5, p_tr_raw, p_va_raw

    return results


# ---------------------------------------------------------------------------
# 5. Exact Synthetic Ground-Truth Smoke Test (Local, < 15s, Zero Bugs!)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(123)
    dev = torch.device("cpu")
    D, E, C = 32, 16, 16
    N_tr, N_va = 3000, 600

    # 1. Verify exact analytical Ornstein-Uhlenbeck Heat Kernel H_t damping on Degree 1, 2, 3!
    eig_v = torch.linalg.qr(torch.randn(D, D))[0]
    eig_s = torch.linspace(1.5, 0.5, D)
    sigma_raw = (eig_v * eig_s.pow(2).unsqueeze(0)) @ eig_v.T
    st = build_ellipsoid_stencil(eig_v, eig_s, n_pairs=32, seed=42)
    x_test = (torch.randn(256, D) * eig_s.unsqueeze(0)) @ eig_v.T

    w1 = torch.randn(D, D) * 0.2
    a2 = torch.randn(D, 4) * 0.3
    b2 = torch.randn(D, 4) * 0.3
    c2 = torch.randn(D, 4) * 0.3
    t_chk = 0.6

    # Degree 1: H_t[W x] MUST equal W x to machine precision (~1e-5)!
    y1_true = x_test @ w1.T
    y1_ht = eval_zero_anchored_ou_heat_kernel(lambda z: z @ w1.T, x_test, st, t=t_chk)
    err_deg1 = float((y1_ht - y1_true).abs().max().item())
    assert err_deg1 < 1e-4, f"Degree-1 preservation failed: {err_deg1}"

    # Degree 2 (homogeneous quadratic): H_t[q(x)] MUST equal e^{-t} q(x) & H_t[q](0) == 0!
    def _q2(z: torch.Tensor) -> torch.Tensor:
        return ((z @ a2) * (z @ b2)) @ c2.T
    y2_true = _q2(x_test) * math.exp(-t_chk)
    y2_ht = eval_zero_anchored_ou_heat_kernel(_q2, x_test, st, t=t_chk)
    m_deg2 = eval_field_metrics(y2_true, y2_ht)
    assert m_deg2["r2"] > 0.9999, f"Degree-2 OU damping failed: {m_deg2}"

    # 2. Verify Op3_ExactPoly2 hits R^2 > 0.9999 on a synthetic smooth degree-2 vector field!
    v_true = torch.linalg.qr(torch.randn(D, 10))[0]
    u_true = torch.linalg.qr(torch.randn(D, 12))[0]
    a_p = torch.randn(10, 12) * 0.3
    b_p = torch.randn(10, 12) * 0.3
    w0_t = torch.randn(D, D) * 0.15
    router_w = F.normalize(torch.randn(E, D), dim=-1)

    def _smooth_poly2_field(z: torch.Tensor) -> torch.Tensor:
        zz = z @ v_true
        return F.linear(z, w0_t) + (((zz @ a_p) * (zz @ b_p)) @ u_true.T)

    x_tr = (torch.randn(N_tr, D) * eig_s.unsqueeze(0)) @ eig_v.T
    x_va = (torch.randn(N_va, D) * eig_s.unsqueeze(0)) @ eig_v.T
    y_tr = _smooth_poly2_field(x_tr)
    y_va = _smooth_poly2_field(x_va)
    w0_fit, lin_cv = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)
    anat = compute_active_subspace_and_roughness(_smooth_poly2_field, x_tr[:128], y_tr[:128], w0_fit, n_out_probes=12, n_rand_probes=8)
    assert anat["act_spec"]["r99"] <= 10, f"Active subspace failed to detect r=10: {anat['act_spec']}"

    froz_g = F.normalize(torch.randn(64, D), dim=-1)
    froz_u = F.normalize(torch.randn(64, D), dim=-1)
    ops_res = fit_and_eval_all_operators(
        x_tr, y_tr, x_va, y_va, x_va, y_va, w0_fit, lin_cv,
        anat["v_act"], anat["ev_act"], anat["u_out"], router_w, froz_g, froz_u, soft_temp=1.0,
    )
    p2_key = [k for k in ops_res if k.startswith("Op3_")][0]
    rbf_key = [k for k in ops_res if k.startswith("Op4_")][0]
    syn_key = [k for k in ops_res if k.startswith("Op2_")][0]
    assert ops_res[p2_key]["ellip_va"]["r2"] > 0.9999, f"Op3 Poly2 recovery failed: {ops_res[p2_key]}"
    assert ops_res[syn_key]["ellip_va"]["r2"] > 0.98, f"Op2 SynSwiGLU recovery failed: {ops_res[syn_key]}"
    assert ops_res[rbf_key]["ellip_va"]["r2"] > 0.90, f"Op4 KernelRBF recovery failed: {ops_res[rbf_key]}"

    # 3. Verify Op5_SmoothRouterAtlas hits R^2 > 0.999 on a synthetic smooth router-tensor field!
    a_mats = torch.randn(E, 8, 8) * 0.25
    v_ra = torch.linalg.qr(torch.randn(D, 8))[0]
    u_ra = torch.linalg.qr(torch.randn(D, 8))[0]

    def _router_atlas_field(z: torch.Tensor) -> torch.Tensor:
        p = F.softmax(F.linear(z, router_w) / 1.0, dim=-1)  # [N, E]
        zv = z @ v_ra  # [N, 8]
        # sum_e p_e (zv @ A_e^T)
        h = torch.einsum("ne,nk,eok->no", p, zv, a_mats)
        return F.linear(z, w0_t) + h @ u_ra.T

    y_tr_r = _router_atlas_field(x_tr)
    y_va_r = _router_atlas_field(x_va)
    w0_r, lin_r = solve_ridge_eigen_cv(x_tr, y_tr_r, x_va, y_va_r)
    anat_r = compute_active_subspace_and_roughness(_router_atlas_field, x_tr[:128], y_tr_r[:128], w0_r, n_out_probes=10, n_rand_probes=8)
    ops_r = fit_and_eval_all_operators(
        x_tr, y_tr_r, x_va, y_va_r, x_va, y_va_r, w0_r, lin_r,
        anat_r["v_act"], anat_r["ev_act"], anat_r["u_out"], router_w, froz_g, froz_u, soft_temp=1.0,
    )
    ra_key = [k for k in ops_r if k.startswith("Op5_")][0]
    assert ops_r[ra_key]["ellip_va"]["r2"] > 0.999, f"Op5 SmoothRouterAtlas recovery failed: {ops_r[ra_key]}"

    # 4. Verify LayerMoEField differentiable vs no_grad exact parity (`det == 0.0`)
    gw = torch.randn(E, C, D) * 0.1
    uw = torch.randn(E, C, D) * 0.1
    dw = torch.randn(E, D, C) * 0.1
    lf = LayerMoEField(router_w, gw, uw, dw, top_k=4)
    y_t8_a = lf.eval_top8(x_test[:16], mirror_cap=1.28)
    y_t8_b = lf.forward_differentiable(x_test[:16], routing_mode="top8", mirror_cap=1.28)
    y_sr_a = lf.eval_soft_router(x_test[:16], temp=2.0, mirror_cap=1.28)
    y_sr_b = lf.forward_differentiable(x_test[:16], routing_mode="soft", temp=2.0, mirror_cap=1.28)
    assert float((y_t8_a - y_t8_b).abs().max().item()) < 1e-5
    assert float((y_sr_a - y_sr_b).abs().max().item()) < 1e-5

    print(
        f"[smooth_core_frontier_xray SMOKE PASS — 0 SGD] "
        f"deg1_err={err_deg1:.1e} | deg2_R2={m_deg2['r2']:.5f} | "
        f"Poly2_R2={ops_res[p2_key]['ellip_va']['r2']:.5f} | "
        f"SynSwiGLU_R2={ops_res[syn_key]['ellip_va']['r2']:.5f} | "
        f"RBF_R2={ops_res[rbf_key]['ellip_va']['r2']:.5f} | "
        f"RouterAtlas_R2={ops_r[ra_key]['ellip_va']['r2']:.5f} | act_r99={anat['act_spec']['r99']}"
    )


# ---------------------------------------------------------------------------
# 6. Diverse Zero-Leakage Real Text Collector (Strictly Disjoint Docs!)
# ---------------------------------------------------------------------------

def _collect_diverse_texts(n_docs: int = 120, seed: int = 2026) -> List[str]:
    """Collect diverse real texts (TinyStories/generic prose + Python stdlib) strictly disjoint from all probes."""
    docs: List[str] = []
    # Half from clean calibration texts
    stories, _ = load_clean_calibration_texts(n_docs=max(n_docs, 100))
    docs.extend(stories[: n_docs // 2])

    # Half from Python stdlib source modules (authentic algorithmic/code diversity!)
    stdlib_dir = Path(inspect.getfile(os)).parent
    py_files = sorted(p for p in stdlib_dir.glob("*.py") if 3000 < p.stat().st_size < 70000)
    rng = random.Random(seed)
    rng.shuffle(py_files)
    py_chunks: List[str] = []
    for fp in py_files:
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        lines = [ln for ln in txt.splitlines() if len(ln) < 150]
        if len(lines) < 35:
            continue
        chunk = "\n".join(lines[10:42]).strip()
        if len(chunk) >= 300:
            py_chunks.append(chunk)
        if len(py_chunks) >= n_docs - len(docs):
            break
    docs.extend(py_chunks)
    rng.shuffle(docs)
    return docs[:n_docs]


# ---------------------------------------------------------------------------
# 7. Main A100 Phase 1 Frontier X-Ray
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--probe_layers", type=str, default="0,8,16,20,28,35,39")
    ap.add_argument("--n_docs", type=int, default=120)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--n_ellip_tr", type=int, default=20480)
    ap.add_argument("--n_ellip_va", type=int, default=4096)
    ap.add_argument("--ou_pairs", type=int, default=12)
    ap.add_argument("--n_jac_pts", type=int, default=192)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_layers = sorted(set(int(s.strip()) for s in args.probe_layers.split(",") if s.strip()))

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    D = engine.D
    dev = engine.device

    # 1. Collect diverse real token states at all probed layers (split strictly disjoint: 2/3 covariance, 1/3 real OOD!)
    docs = _collect_diverse_texts(n_docs=args.n_docs, seed=2026)
    seqs: List[List[int]] = []
    for txt in docs:
        ids = engine.tokenizer.encode(txt, add_special_tokens=False)[: args.seq_len]
        if len(ids) >= 48:
            seqs.append(ids)
    n_cov_docs = (2 * len(seqs)) // 3
    print(
        f"[phase1] Collecting real states across {len(seqs)} diverse docs "
        f"(cov={n_cov_docs}, real_ood={len(seqs) - n_cov_docs}) at layers {probe_layers}...",
        flush=True,
    )

    cov_x_lists: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_layers}
    ood_x_lists: Dict[int, List[torch.Tensor]] = {L: [] for L in probe_layers}
    skip_sink = 8
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    mb_col = 8
    for s0 in range(0, len(seqs), mb_col):
        batch_seqs = seqs[s0 : min(s0 + mb_col, len(seqs))]
        b_cur = len(batch_seqs)
        t_cur = max(len(s) for s in batch_seqs)
        t_ids = torch.full((b_cur, t_cur), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((b_cur, t_cur), dtype=torch.long, device=dev)
        for bi, s in enumerate(batch_seqs):
            t_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am[bi, : len(s)] = 1
        out = engine.forward_with_editor(t_ids, attention_mask=am, record_layers=probe_layers)
        for bi, s in enumerate(batch_seqs):
            si = s0 + bi
            target_dict = cov_x_lists if si < n_cov_docs else ood_x_lists
            s_len = len(s)
            if s_len > skip_sink:
                for L in probe_layers:
                    target_dict[L].append(out["m_in"][L][bi, skip_sink:s_len].float().cpu())
        del out, t_ids, am
    print(f"[phase1] Collected real manifold states in {time.time() - t0:.1f}s!", flush=True)

    # Free all ~21 GiB of backbone + unused layers from GPU (keep only the 7 probed layers' NF4 MoE & router on CPU!)
    # Drops peak VRAM during heavy fp64 operator solves from ~28 GiB -> < 6 GiB on 40GB A100!
    saved_router_w: Dict[int, torch.Tensor] = {}
    saved_moe_cpu: Dict[int, Any] = {}
    for L in probe_layers:
        saved_router_w[L] = engine.layers[L].mlp.gate.weight.detach().float().cpu().contiguous()
        saved_moe_cpu[L] = engine.moe_nf4[L].cpu()
    del engine
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        print(f"[phase1] Freed backbone; GPU VRAM now {torch.cuda.memory_allocated(dev)/(1024**3):.2f} GiB", flush=True)

    # Smoothness Ladder Specification (Pure Label-Free Geometry!)
    # Each entry: (name, base_mode, temp, mirror_cap, ou_t)
    ladder: List[Tuple[str, str, float, Optional[float], float]] = [
        # Ladder A: Raw 35B Top-8 -> Ornstein-Uhlenbeck Heat Kernel H_t (pure spectral de-spiking!)
        ("A0_Raw_Top8_t0.00",         "top8",    1.0, None, 0.00),
        ("A1_Raw_Top8_Ht0.20",        "top8",    1.0, None, 0.20),
        ("A2_Raw_Top8_Ht0.50",        "top8",    1.0, None, 0.50),
        ("A3_Raw_Top8_Ht1.00",        "top8",    1.0, None, 1.00),
        ("A4_Raw_Top8_Ht1.60",        "top8",    1.0, None, 1.60),
        # Ladder B: Direct Router & Gate Melting (no Monte Carlo!)
        ("B0_Mirror128_Top8",         "top8",    1.0, 1.28, 0.00),
        ("B1_SoftRouter_T1.0_Mir128", "soft",    1.0, 1.28, 0.00),
        ("B2_SoftRouter_T2.0_Mir128", "soft",    2.0, 1.28, 0.00),
        ("B3_SoftRouter_T4.0_Mir128", "soft",    4.0, 1.28, 0.00),
        ("B4_MeanField_Tinf_Mir128",  "uniform", 0.0, 1.28, 0.00),
        # Ladder C: Combined Smooth Router + Gate Bound + Heat Kernel!
        ("C1_SoftT2_Mir128_Ht0.50",   "soft",    2.0, 1.28, 0.50),
        ("C2_MeanTinf_Mir128_Ht0.50", "uniform", 0.0, 1.28, 0.50),
    ]

    layer_reports: List[Dict[str, Any]] = []
    # Store top-64 Active Input & Output Subspaces per layer for cross-layer sharing check!
    cross_v_act: Dict[int, torch.Tensor] = {}
    cross_u_out: Dict[int, torch.Tensor] = {}
    cross_w0: Dict[int, torch.Tensor] = {}

    for L in probe_layers:
        tl = time.time()
        x_cov = torch.cat(cov_x_lists[L], dim=0).to(dev)   # [N_cov, D]
        x_real_ood = torch.cat(ood_x_lists[L], dim=0).to(dev)
        if x_real_ood.shape[0] > 3500:
            x_real_ood = x_real_ood[:3500].contiguous()

        # Intrinsic input ellipsoid geometry (both zero-centered Sigma_raw for OU & empirical (mu, Cov) for draws!)
        n_cov = int(x_cov.shape[0])
        mu_x = x_cov.double().mean(dim=0, keepdim=True)  # [1, D]
        xc = x_cov.double() - mu_x
        cov_c = (xc.T @ xc) / float(max(n_cov - 1, 1))
        cov_c = 0.5 * (cov_c + cov_c.T)
        ev_c, vc_c = torch.linalg.eigh(cov_c)
        ev_c = ev_c.clamp_min(1e-10)
        sq_c = ev_c.sqrt()

        sigma_raw = (x_cov.double().T @ x_cov.double()) / float(max(n_cov, 1))
        sigma_raw = 0.5 * (sigma_raw + sigma_raw.T)
        ev_r, vc_r = torch.linalg.eigh(sigma_raw)
        ev_r = ev_r.clamp_min(1e-10)
        sq_r = ev_r.sqrt()
        in_spec = spectrum_summary_from_evals(ev_r.flip(0))

        # Generate COMPLETELY FRESH synthetic draws on the empirical ellipsoid (ZERO text memorization!)
        gen = torch.Generator(device="cpu").manual_seed(9000 + L)
        z_tr_g = torch.randn((args.n_ellip_tr, D), generator=gen, dtype=torch.float64).to(dev)
        z_va_g = torch.randn((args.n_ellip_va, D), generator=gen, dtype=torch.float64).to(dev)
        x_tr = (mu_x + (z_tr_g * sq_c.unsqueeze(0)) @ vc_c.T).float().contiguous()
        x_va = (mu_x + (z_va_g * sq_c.unsqueeze(0)) @ vc_c.T).float().contiguous()
        del z_tr_g, z_va_g, x_cov

        ou_stencil = build_ellipsoid_stencil(vc_r, sq_r, n_pairs=args.ou_pairs, seed=3000 + L)
        ou_stencil_chk = build_ellipsoid_stencil(vc_r, sq_r, n_pairs=args.ou_pairs * 2, seed=4000 + L)

        # Dequantize full layer L MoE into GPU fp32 (only ~3.2 GB VRAM!)
        moe_l = saved_moe_cpu[L].to(dev)
        gw, uw = moe_l.dequant_all_gate_up_fp32()
        dw = moe_l.dequant_all_down_fp32()
        moe_l.cpu()
        del moe_l, saved_moe_cpu[L]
        rw = saved_router_w[L].to(dev)
        del saved_router_w[L]
        field = LayerMoEField(rw, gw, uw, dw, top_k=8)

        # Build deterministic balanced frozen-atom control (2,880 raw neuron rows across 256 experts)
        froz_g_list, froz_u_list = [], []
        base_k = 2880 // field.E
        rem_k = 2880 - base_k * field.E
        for e in range(field.E):
            tk = base_k + (1 if e < rem_k else 0)
            froz_g_list.append(gw[e, :tk])
            froz_u_list.append(uw[e, :tk])
        froz_wg = torch.cat(froz_g_list, dim=0).contiguous()
        froz_wu = torch.cat(froz_u_list, dim=0).contiguous()

        print(f"\n[L{L:02d}] Input ellipsoid spec={in_spec} | N_tr={x_tr.shape[0]} N_va={x_va.shape[0]} N_real={x_real_ood.shape[0]}", flush=True)

        targets_out: Dict[str, Any] = {}
        y_raw_va_ref: Optional[torch.Tensor] = None

        for t_name, r_mode, temp_v, m_cap, ou_t in ladder:
            tt = time.time()

            def _eval_base(xin: torch.Tensor, _rm=r_mode, _tp=temp_v, _mc=m_cap) -> torch.Tensor:
                if _rm == "top8":
                    return field.eval_top8(xin, mirror_cap=_mc)
                elif _rm == "soft":
                    return field.eval_soft_router(xin, temp=_tp, mirror_cap=_mc)
                else:
                    return field.eval_soft_router(xin, temp=None, mirror_cap=_mc)

            def _eval_target(xin: torch.Tensor, _ou=ou_t) -> torch.Tensor:
                if _ou <= 1e-8:
                    return _eval_base(xin)
                return eval_zero_anchored_ou_heat_kernel(_eval_base, xin, ou_stencil, t=_ou)

            y_tr = _eval_target(x_tr)
            y_va = _eval_target(x_va)
            y_re = _eval_target(x_real_ood)

            if t_name == "A0_Raw_Top8_t0.00":
                y_raw_va_ref = y_va.clone()

            # Check Monte Carlo convergence when ou_t > 0 (first 256 val pts vs 2x stencil!)
            mc_conv_r2 = 1.0
            if ou_t > 1e-8:
                y_chk = eval_zero_anchored_ou_heat_kernel(_eval_base, x_va[:256], ou_stencil_chk, t=ou_t)
                mc_conv_r2 = eval_field_metrics(y_chk, y_va[:256])["r2"]

            # Similarity to raw unmodified 35B MoE (measures "how large/close to full 35B" this smooth field is!)
            vs_raw = eval_field_metrics(y_raw_va_ref, y_va) if y_raw_va_ref is not None else {"r2": 1.0, "cos": 1.0, "rms_ratio": 1.0}

            # 1. Exact Degree-1 Linear Baseline `W_0`
            w0_fit, lin_cv = solve_ridge_eigen_cv(x_tr, y_tr, x_va, y_va)

            # 2. Exact Active Input Subspace `E[J_R^T J_R]`, Output Subspace, & Dirichlet Roughness
            def _diff_fn(xin: torch.Tensor, _rm=r_mode, _tp=temp_v, _mc=m_cap) -> torch.Tensor:
                return field.forward_differentiable(xin, routing_mode=_rm, temp=_tp, mirror_cap=_mc)

            anat = compute_active_subspace_and_roughness(
                _diff_fn,
                x_tr[: args.n_jac_pts],
                y_tr[: args.n_jac_pts],
                w0_fit,
                ou_t=ou_t,
                ou_stencil=ou_stencil,
                n_out_probes=32,
                n_rand_probes=16,
                seed=77 + L,
            )

            # Save representative smooth core's subspaces (`B2_SoftRouter_T2.0_Mir128`) for cross-layer sharing check
            if t_name == "B2_SoftRouter_T2.0_Mir128":
                cross_v_act[L] = anat["v_act"][:, :64].cpu()
                cross_u_out[L] = anat["u_out"][:, :64].cpu()
                cross_w0[L] = w0_fit.cpu()

            # 3. 5-Operator `< 23.0M`/L Continuous-Field Bake-Off!
            soft_t_atlas = temp_v if (r_mode == "soft" and temp_v > 0) else 2.0
            ops_res = fit_and_eval_all_operators(
                x_tr, y_tr, x_va, y_va, x_real_ood, y_re,
                w0_fit, lin_cv, anat["v_act"], anat["ev_act"], anat["u_out"], rw, froz_wg, froz_wu,
                soft_temp=soft_t_atlas, mirror_cap=(m_cap if m_cap is not None else 1.28),
                seed=2026 + L,
            )

            # Pick best `< 23M`/L operator on fresh ellipsoid OOD R^2
            op_keys = [k for k in ops_res if not k.startswith("_")]
            best_op = max(op_keys, key=lambda k: ops_res[k]["ellip_va"]["r2"])
            b_r2 = ops_res[best_op]["ellip_va"]["r2"]
            b_re = ops_res[best_op].get("real_ood", {}).get("r2", float("nan"))
            b_cos = ops_res[best_op]["ellip_va"]["cos"]
            b_gap = ops_res[best_op]["cv"]["overfit_gap"]
            op1_r2 = ops_res["Op1_FrozenSwiGLU"]["ellip_va"]["r2"]
            op0_r2 = ops_res["Op0_OnlyLinear"]["ellip_va"]["r2"]

            targets_out[t_name] = {
                "config": {"mode": r_mode, "temp": temp_v, "mirror_cap": m_cap, "ou_t": ou_t},
                "mc_conv_r2": mc_conv_r2,
                "vs_raw_35b": vs_raw,
                "dirichlet_f": anat["dirichlet_f"],
                "dirichlet_r": anat["dirichlet_r"],
                "act_spec": anat["act_spec"],
                "out_spec": anat["out_spec"],
                "best_op": best_op,
                "best_ellip_r2": b_r2,
                "best_real_ood_r2": b_re,
                "best_ellip_cos": b_cos,
                "best_overfit_gap": b_gap,
                "hits_99_gate": bool(b_r2 >= 0.99 and b_re >= 0.99 and b_gap <= 0.015),
                "operators": ops_res,
            }

            hit_mark = " <<< 99%+ HIT!" if targets_out[t_name]["hits_99_gate"] else ""
            print(
                f"  [{t_name:<26} {time.time()-tt:4.1f}s] "
                f"vsRaw_cos={vs_raw['cos']:.3f} | Dir={anat['dirichlet_f']:6.2f} | "
                f"act_er={anat['act_spec']['eff_rank']:5.1f} out_er={anat['out_spec']['eff_rank']:5.1f} | "
                f"Lin={op0_r2:.4f} Froz={op1_r2:.4f} BEST={b_r2:.4f} (real={b_re:.4f}, gap={b_gap:+.4f}) [{best_op}]{hit_mark}",
                flush=True,
            )
            del y_tr, y_va, y_re, w0_fit, anat
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        layer_reports.append({
            "L": L,
            "elapsed_s": round(time.time() - tl, 1),
            "in_spec": in_spec,
            "targets": targets_out,
        })

        del field, gw, uw, dw, rw, froz_wg, froz_wu, x_tr, x_va, x_real_ood, ou_stencil, ou_stencil_chk
        gc.collect()
        torch.cuda.empty_cache()

    # Cross-layer sharing analysis (`1000x` check: do smooth operators share subspaces across depth?!)
    cross_layer: Dict[str, Any] = {"pairs": []}
    ls_sorted = sorted(cross_v_act.keys())
    for i in range(len(ls_sorted) - 1):
        la, lb = ls_sorted[i], ls_sorted[i + 1]
        # Mean squared principal cosine between top-64 subspaces: (1/64) ||V_a^T V_b||_F^2 (random = 64/2048 = 0.031)
        ov_v = float((cross_v_act[la].T @ cross_v_act[lb]).pow(2).sum().item() / 64.0)
        ov_u = float((cross_u_out[la].T @ cross_u_out[lb]).pow(2).sum().item() / 64.0)
        w0_cos = float(F.cosine_similarity(cross_w0[la].reshape(1, -1), cross_w0[lb].reshape(1, -1)).item())
        cross_layer["pairs"].append({
            "pair": f"L{la:02d}-L{lb:02d}",
            "v_act_top64_overlap": round(ov_v, 4),
            "u_out_top64_overlap": round(ov_u, 4),
            "w0_matrix_cos": round(w0_cos, 4),
        })

    # Aggregate summary across all probed layers per smoothness target
    agg: Dict[str, Any] = {}
    for t_name, _, _, _, _ in ladder:
        rows = [lr["targets"][t_name] for lr in layer_reports]
        op_names = [k for k in rows[0]["operators"] if not k.startswith("_")]
        op_means = {
            ok: {
                "mean_ellip_r2": round(sum(r["operators"][ok]["ellip_va"]["r2"] for r in rows) / len(rows), 5),
                "min_ellip_r2": round(min(r["operators"][ok]["ellip_va"]["r2"] for r in rows), 5),
                "mean_real_r2": round(sum(r["operators"][ok]["real_ood"]["r2"] for r in rows) / len(rows), 5),
                "min_real_r2": round(min(r["operators"][ok]["real_ood"]["r2"] for r in rows), 5),
                "mean_gap": round(sum(r["operators"][ok]["cv"]["overfit_gap"] for r in rows) / len(rows), 5),
                "params_M_per_L": rows[0]["operators"][ok]["params_M_per_L"],
            }
            for ok in op_names
        }
        best_global = max(op_names, key=lambda ok: op_means[ok]["mean_ellip_r2"])
        agg[t_name] = {
            "mean_vs_raw_cos": round(sum(r["vs_raw_35b"]["cos"] for r in rows) / len(rows), 4),
            "mean_dirichlet_f": round(sum(r["dirichlet_f"] for r in rows) / len(rows), 3),
            "mean_act_er": round(sum(r["act_spec"]["eff_rank"] for r in rows) / len(rows), 1),
            "mean_out_er": round(sum(r["out_spec"]["eff_rank"] for r in rows) / len(rows), 1),
            "best_op": best_global,
            "best_mean_ellip_r2": op_means[best_global]["mean_ellip_r2"],
            "best_min_ellip_r2": op_means[best_global]["min_ellip_r2"],
            "best_mean_real_r2": op_means[best_global]["mean_real_r2"],
            "best_min_real_r2": op_means[best_global]["min_real_r2"],
            "n_layers_hit_99": sum(1 for r in rows if r["hits_99_gate"]),
            "op_means": op_means,
        }

    out_json = out_dir / "smooth_core_frontier_xray.json"
    _atomic_json_save(
        {
            "phase": "phase1_maximal_100pct_smooth_core_frontier_xray",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "probe_layers": probe_layers,
            "n_ellip_tr": args.n_ellip_tr,
            "n_ellip_va": args.n_ellip_va,
            "ou_pairs": args.ou_pairs,
            "aggregate": agg,
            "cross_layer_sharing": cross_layer,
            "layers": layer_reports,
        },
        out_json,
    )

    print("\n=== PHASE 1 AGGREGATE FRONTIER SUMMARY (7 LAYERS) ===", flush=True)
    for t_name, st_a in agg.items():
        print(
            f"  {t_name:<26} vsRaw={st_a['mean_vs_raw_cos']:.3f} | Dir={st_a['mean_dirichlet_f']:6.2f} | "
            f"act_er={st_a['mean_act_er']:5.1f} out_er={st_a['mean_out_er']:5.1f} | "
            f"ellip={st_a['best_mean_ellip_r2']:.4f} (min={st_a['best_min_ellip_r2']:.4f}) | "
            f"real={st_a['best_mean_real_r2']:.4f} (min={st_a['best_min_real_r2']:.4f}) | "
            f"99%={st_a['n_layers_hit_99']}/{len(probe_layers)} | {st_a['best_op']}",
            flush=True,
        )
    print(f"[phase1] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
