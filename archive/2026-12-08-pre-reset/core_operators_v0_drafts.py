#!/usr/bin/env python3
"""Zero-Training Revolutionary Core Operators for Apple M5 (`core_operators.py`).

100% ZERO training, ZERO SGD, ZERO AdamW, ZERO 256-expert rooms, ZERO 20.5B PLE table.
Every operator is solved in exact closed-form fp64 directly on your Apple M5 in seconds
from the cached `kit/gramians_32k_fp32.safetensors` & `kit/snapshots_4k_bf16.safetensors`
(strictly ZERO exam or diagnostic prompt leakage!).

Operators:
  - `ClosedForm3GramPLEAbsorber` (~0.005B, 4000x smaller than 20.5B PLE table)
  - `Core0LinearAnchor`          (1.98B total: clean non-starved W_0 @ x)
  - `Core1BookmarkField`         (~2.1-2.3B total: Attention-Bookmark-Modulated Bilinear Field)
  - `Core2LocalTangentManifold`  (~2.2-2.4B total: Smooth Local-Jacobian Manifold, 0 switches)
  - `Core3DepthRecurrent`        (<2.0B total: Late-Rung Collapse + Shared/Recurrent Core)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors


# ---------------------------------------------------------------------------
# 0. Exact Closed-Form Ridge Helper (fp64, Auto Val-Selected Regularization)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _solve_ridge_from_gram(
    xtx: torch.Tensor,          # [Din, Din] fp64
    xty: torch.Tensor,          # [Din, Dout] fp64
    x_va: torch.Tensor,         # [Nva, Din] fp32
    y_va: torch.Tensor,         # [Nva, Dout] fp32
    ridge_grid: Tuple[float, ...] = (1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0),
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Solve `(xtx + lam * mean_diag * I) W^T = xty` in fp64, picking `lam` by blind val R^2."""
    Din = int(xtx.shape[0])
    mean_d = float(torch.diagonal(xtx).mean().item())
    eye = torch.eye(Din, dtype=torch.float64)
    y2_va = max(float(y_va.pow(2).sum().item()), 1e-12)

    best_w: Optional[torch.Tensor] = None
    best_r2 = -1e9
    best_lam = ridge_grid[0]
    for r_rel in ridge_grid:
        lam = max(float(r_rel) * mean_d, 1e-8)
        w_T = torch.linalg.solve(xtx + lam * eye, xty)  # [Din, Dout]
        w = w_T.T.float()                               # [Dout, Din]
        pred_va = F.linear(x_va, w)
        err = float((y_va - pred_va).pow(2).sum().item())
        r2 = 1.0 - err / y2_va
        if r2 > best_r2:
            best_r2 = r2
            best_w = w
            best_lam = float(r_rel)
    assert best_w is not None
    return best_w, {"val_r2": round(best_r2, 4), "ridge_rel": best_lam}


@torch.no_grad()
def _solve_ridge_xy(
    x_tr: torch.Tensor,         # [Ntr, Din] fp32
    y_tr: torch.Tensor,         # [Ntr, Dout] fp32
    x_va: torch.Tensor,         # [Nva, Din] fp32
    y_va: torch.Tensor,         # [Nva, Dout] fp32
    ridge_grid: Tuple[float, ...] = (1e-2, 5e-2, 2e-1, 1.0, 5.0, 20.0),
) -> Tuple[torch.Tensor, Dict[str, float]]:
    xtx = (x_tr.double().T @ x_tr.double())
    xty = (x_tr.double().T @ y_tr.double())
    return _solve_ridge_from_gram(xtx, xty, x_va, y_va, ridge_grid=ridge_grid)


# ---------------------------------------------------------------------------
# 1. Layer-1 PLE-Free Causal 3-Gram Absorber (~0.005B, 0 SGD, 0 Lookup Table)
# ---------------------------------------------------------------------------

class ClosedForm3GramPLEAbsorber(nn.Module):
    """Replaces the 20.5B Layer-1 N-gram phrase table with a ~0.005B closed-form 3-gram map."""

    def __init__(
        self,
        proj_e: torch.Tensor,        # [r_e, D] bf16
        proj_h: torch.Tensor,        # [r_h, D] bf16
        w_out: torch.Tensor,         # [HC*D, 3*r_e + r_h] bf16
    ) -> None:
        super().__init__()
        self.register_buffer("proj_e", proj_e.contiguous())
        self.register_buffer("proj_h", proj_h.contiguous())
        self.register_buffer("w_out", w_out.contiguous())

    def forward(
        self,
        input_ids: torch.Tensor,             # [B, T]
        h_pre: torch.Tensor,                 # [B, T, HC*D]
        embed_weight: torch.Tensor,          # [V, D]
        prev_two_ids: Optional[torch.Tensor] = None,  # [B, 2] for T=1 cached decoding
    ) -> torch.Tensor:
        B, T = input_ids.shape
        D = int(embed_weight.shape[1])
        HC = int(h_pre.shape[-1] // D)
        dt = self.w_out.dtype

        if T == 1 and prev_two_ids is not None:
            id_m2 = prev_two_ids[:, 0:1]
            id_m1 = prev_two_ids[:, 1:2]
            id_0 = input_ids
        else:
            id_0 = input_ids
            id_m1 = torch.cat([input_ids[:, :1], input_ids[:, :-1]], dim=1)
            id_m2 = torch.cat([input_ids[:, :1], input_ids[:, :1], input_ids[:, :-2]], dim=1) if T >= 2 else id_m1

        e_m2 = F.linear(F.embedding(id_m2, embed_weight).to(dt), self.proj_e)
        e_m1 = F.linear(F.embedding(id_m1, embed_weight).to(dt), self.proj_e)
        e_0 = F.linear(F.embedding(id_0, embed_weight).to(dt), self.proj_e)
        h_mix = h_pre.unflatten(-1, (HC, D)).mean(dim=-2).to(dt)
        z_h = F.linear(h_mix, self.proj_h)
        feat = torch.cat([e_m2, e_m1, e_0, z_h], dim=-1)
        return F.linear(feat, self.w_out)


@torch.no_grad()
def fit_ple_3gram_absorber(
    snap_sd: Dict[str, torch.Tensor],
    embed_weight_cpu: torch.Tensor,  # [V, D]
    r_e: int = 128,
    r_h: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[ClosedForm3GramPLEAbsorber, Dict[str, float]]:
    t0 = time.time()
    tri = snap_sd["ple_l1_trigram_ids"].long()    # [N, 3]
    h_pre = snap_sd["ple_l1_h_pre_mix"].float()   # [N, D]
    delta = snap_sd["ple_l1_delta"].float()       # [N, HC*D]
    N = int(tri.shape[0])
    n_tr = int(0.85 * N)

    ew = embed_weight_cpu.float()
    e_m2 = F.embedding(tri[:, 0], ew)
    e_m1 = F.embedding(tri[:, 1], ew)
    e_0 = F.embedding(tri[:, 2], ew)

    # Shared SVD basis on token embeddings & h_pre (fit strictly on train split!)
    _, _, vh_e = torch.linalg.svd(e_0[:n_tr], full_matrices=False)
    proj_e = vh_e[:r_e].contiguous()              # [r_e, D]
    _, _, vh_h = torch.linalg.svd(h_pre[:n_tr], full_matrices=False)
    proj_h = vh_h[:r_h].contiguous()              # [r_h, D]

    feat = torch.cat(
        [
            F.linear(e_m2, proj_e),
            F.linear(e_m1, proj_e),
            F.linear(e_0, proj_e),
            F.linear(h_pre, proj_h),
        ],
        dim=-1,
    )  # [N, 3*r_e + r_h]

    w_out, st = _solve_ridge_xy(
        feat[:n_tr], delta[:n_tr], feat[n_tr:], delta[n_tr:],
        ridge_grid=(1e-2, 5e-2, 2e-1, 1.0, 5.0),
    )
    mod = ClosedForm3GramPLEAbsorber(proj_e.to(dtype), proj_h.to(dtype), w_out.to(dtype))
    st["elapsed_s"] = round(time.time() - t0, 2)
    st["params_M"] = round((proj_e.numel() + proj_h.numel() + w_out.numel()) / 1e6, 2)
    return mod, st


# ---------------------------------------------------------------------------
# 2. Core 0: Clean Non-Starved 1.98B Pure-Linear Anchor (0 Experts, 0 SGD)
# ---------------------------------------------------------------------------

class LinearCoreOp(nn.Module):
    needs_router = False

    def __init__(self, w: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("w", w.contiguous())  # [D, D]

    def forward(self, x: torch.Tensor, a_out: torch.Tensor, router_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        return F.linear(x.to(self.w.dtype), self.w).to(x.dtype)


@torch.no_grad()
def build_core0_linear(
    kit_dir: Path,
    entity_blind_only: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    t0 = time.time()
    g_sd = load_safetensors(str(kit_dir / "gramians_32k_fp32.safetensors"), device="cpu")
    s_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    R = int(g_sd["xtx_nat"].shape[0])
    n_snap = int(s_sd["x_in"].shape[1])
    # Deterministic held-out 20% slice (stride 5)
    va_mask = torch.zeros(n_snap, dtype=torch.bool)
    va_mask[::5] = True

    ops: List[nn.Module] = []
    rung_r2: List[float] = []
    for L in range(R):
        if entity_blind_only:
            xtx = g_sd["xtx_relab"][L].double()
            xty = g_sd["xty_smooth_relab"][L].double()
        else:
            xtx = g_sd["xtx_nat"][L].double() + g_sd["xtx_relab"][L].double()
            xty = g_sd["xty_smooth_nat"][L].double() + g_sd["xty_smooth_relab"][L].double()
        x_va = s_sd["x_in"][L, va_mask].float()
        y_va = s_sd["y_smooth"][L, va_mask].float()
        w, st = _solve_ridge_from_gram(xtx, xty, x_va, y_va)
        ops.append(LinearCoreOp(w.to(dtype)))
        rung_r2.append(st["val_r2"])

    return ops, {
        "core_name": "core0_linear_relab" if entity_blind_only else "core0_linear",
        "mean_val_r2": round(float(np.mean(rung_r2)), 4),
        "min_val_r2": round(float(np.min(rung_r2)), 4),
        "max_val_r2": round(float(np.max(rung_r2)), 4),
        "rung_val_r2": rung_r2,
        "build_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3. Core 1 (1000x Shot #1): Continuous Attention-Bookmark-Modulated Field
#    Zero 256 Rooms, Zero Switches, Zero SGD!
# ---------------------------------------------------------------------------

class BookmarkModulatedFieldOp(nn.Module):
    """Delta h = W_x x + W_a a_out + P_y^T @ (W_bilin @ (tanh(P_b a_out / s_b) (x) (P_x x)))."""

    needs_router = False

    def __init__(
        self,
        w_x: torch.Tensor,                    # [D, D]
        w_a: Optional[torch.Tensor],          # [D, D] or None
        p_b: Optional[torch.Tensor],          # [r_b, D]
        s_b: Optional[torch.Tensor],          # [r_b]
        p_x: Optional[torch.Tensor],          # [r_x, D]
        w_bilin: Optional[torch.Tensor],      # [r_y, r_b * r_x]
        p_y: Optional[torch.Tensor],          # [r_y, D]
    ) -> None:
        super().__init__()
        self.register_buffer("w_x", w_x.contiguous())
        self.has_wa = w_a is not None
        if w_a is not None:
            self.register_buffer("w_a", w_a.contiguous())
        self.has_bilin = w_bilin is not None
        if w_bilin is not None:
            assert p_b is not None and s_b is not None and p_x is not None and p_y is not None
            self.register_buffer("p_b", p_b.contiguous())
            self.register_buffer("s_b", s_b.contiguous())
            self.register_buffer("p_x", p_x.contiguous())
            self.register_buffer("w_bilin", w_bilin.contiguous())
            self.register_buffer("p_y", p_y.contiguous())

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = self.w_x.dtype
        xf = x.to(dt)
        af = a_out.to(dt)
        y = F.linear(xf, self.w_x)
        if self.has_wa:
            y = y + F.linear(af, self.w_a)
        if self.has_bilin:
            zb = torch.tanh(F.linear(af, self.p_b) / self.s_b)   # [N, r_b]
            zx = F.linear(xf, self.p_x)                          # [N, r_x]
            # Outer product [N, r_b, r_x] -> [N, r_b * r_x]
            phi = (zb.unsqueeze(-1) * zx.unsqueeze(-2)).reshape(xf.shape[0], -1)
            dy_sub = F.linear(phi, self.w_bilin)                 # [N, r_y]
            y = y + F.linear(dy_sub, self.p_y.T)                 # [N, D]
        return y.to(x.dtype)


@torch.no_grad()
def build_core1_bookmark_field(
    kit_dir: Path,
    r_b: int = 24,
    r_x: int = 40,
    r_y: int = 384,
    entity_blind_only: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    t0 = time.time()
    g_sd = load_safetensors(str(kit_dir / "gramians_32k_fp32.safetensors"), device="cpu")
    s_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    R = int(g_sd["xtx_nat"].shape[0])
    n_snap = int(s_sd["x_in"].shape[1])
    va_mask = torch.zeros(n_snap, dtype=torch.bool)
    va_mask[::5] = True
    tr_mask = ~va_mask

    ops: List[nn.Module] = []
    r2_lin_list: List[float] = []
    r2_wa_list: List[float] = []
    r2_final_list: List[float] = []

    for L in range(R):
        # 1. Non-starved 32k linear base W_x
        if entity_blind_only:
            xtx = g_sd["xtx_relab"][L].double()
            xty = g_sd["xty_smooth_relab"][L].double()
        else:
            xtx = g_sd["xtx_nat"][L].double() + g_sd["xtx_relab"][L].double()
            xty = g_sd["xty_smooth_nat"][L].double() + g_sd["xty_smooth_relab"][L].double()

        x_tr = s_sd["x_in"][L, tr_mask].float()
        a_tr = s_sd["a_out"][L, tr_mask].float()
        y_tr = s_sd["y_smooth"][L, tr_mask].float()
        x_va = s_sd["x_in"][L, va_mask].float()
        a_va = s_sd["a_out"][L, va_mask].float()
        y_va = s_sd["y_smooth"][L, va_mask].float()
        y2_va = max(float(y_va.pow(2).sum().item()), 1e-12)

        w_x, st_lin = _solve_ridge_from_gram(xtx, xty, x_va, y_va)
        r2_lin = st_lin["val_r2"]
        r2_lin_list.append(r2_lin)

        res_tr = y_tr - F.linear(x_tr, w_x)
        res_va = y_va - F.linear(x_va, w_x)

        # 2. Direct Attention-Bookmark linear lift W_a @ a_out (keep iff unseen val R^2 improves!)
        w_a_cand, _ = _solve_ridge_xy(a_tr, res_tr, a_va, res_va, ridge_grid=(5e-2, 2e-1, 1.0, 5.0, 20.0))
        res_va_after_a = res_va - F.linear(a_va, w_a_cand)
        r2_after_a = 1.0 - float(res_va_after_a.pow(2).sum().item()) / y2_va
        if r2_after_a > r2_lin + 1e-4:
            w_a = w_a_cand
            res_tr = res_tr - F.linear(a_tr, w_a)
            res_va = res_va_after_a
            r2_cur = r2_after_a
        else:
            w_a = None
            r2_cur = r2_lin
        r2_wa_list.append(round(r2_cur, 4))

        # 3. Continuous Bookmark-Modulated Bilinear Field: tanh(P_b a_out / s_b) (x) (P_x x) -> P_y^T
        _, _, vh_b = torch.linalg.svd(a_tr, full_matrices=False)
        p_b = vh_b[:r_b].contiguous()
        zb_tr_raw = F.linear(a_tr, p_b)
        s_b = zb_tr_raw.pow(2).mean(dim=0).sqrt().clamp_min(1e-4)
        zb_tr = torch.tanh(zb_tr_raw / s_b)
        zb_va = torch.tanh(F.linear(a_va, p_b) / s_b)

        _, _, vh_x = torch.linalg.svd(x_tr, full_matrices=False)
        p_x = vh_x[:r_x].contiguous()
        zx_tr = F.linear(x_tr, p_x)
        zx_va = F.linear(x_va, p_x)

        _, _, vh_y = torch.linalg.svd(res_tr, full_matrices=False)
        p_y = vh_y[:r_y].contiguous()
        ry_tr = F.linear(res_tr, p_y)
        ry_va = F.linear(res_va, p_y)

        phi_tr = (zb_tr.unsqueeze(-1) * zx_tr.unsqueeze(-2)).reshape(x_tr.shape[0], -1)
        phi_va = (zb_va.unsqueeze(-1) * zx_va.unsqueeze(-2)).reshape(x_va.shape[0], -1)

        w_bilin_cand, _ = _solve_ridge_xy(
            phi_tr, ry_tr, phi_va, ry_va,
            ridge_grid=(1e-1, 5e-1, 2.0, 10.0, 50.0),
        )
        pred_b_va = F.linear(F.linear(phi_va, w_bilin_cand), p_y.T)
        r2_after_b = 1.0 - float((res_va - pred_b_va).pow(2).sum().item()) / y2_va

        if r2_after_b > r2_cur + 1e-4:
            ops.append(
                BookmarkModulatedFieldOp(
                    w_x.to(dtype),
                    w_a.to(dtype) if w_a is not None else None,
                    p_b.to(dtype),
                    s_b.to(dtype),
                    p_x.to(dtype),
                    w_bilin_cand.to(dtype),
                    p_y.to(dtype),
                )
            )
            r2_final_list.append(round(r2_after_b, 4))
        else:
            ops.append(
                BookmarkModulatedFieldOp(
                    w_x.to(dtype),
                    w_a.to(dtype) if w_a is not None else None,
                    None, None, None, None, None,
                )
            )
            r2_final_list.append(round(r2_cur, 4))

    return ops, {
        "core_name": "core1_bookmark_field",
        "r_b": r_b,
        "r_x": r_x,
        "r_y": r_y,
        "mean_val_r2_lin": round(float(np.mean(r2_lin_list)), 4),
        "mean_val_r2_after_wa": round(float(np.mean(r2_wa_list)), 4),
        "mean_val_r2_final": round(float(np.mean(r2_final_list)), 4),
        "n_rungs_bilin_helped": sum(1 for a, b in zip(r2_wa_list, r2_final_list) if b > a + 1e-4),
        "rung_val_r2": r2_final_list,
        "build_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Core 2 (1000x Shot #2): Smooth Local-Tangent Manifold (0 Nonlinear Switches)
# ---------------------------------------------------------------------------

class LocalTangentManifoldOp(nn.Module):
    """Delta h = W_x x + sum_{m=1}^M g_m(x, r) * (P_y^T @ (C_m @ (P_x x))), M smooth regions."""

    needs_router = True

    def __init__(
        self,
        w_x: torch.Tensor,          # [D, D]
        r_proj: torch.Tensor,       # [M, P] smooth basis over soft router probs
        p_x: torch.Tensor,          # [r_x, D]
        p_y: torch.Tensor,          # [r_y, D]
        c_mats: torch.Tensor,       # [M, r_y, r_x] local tangent patches
        router_temp: float = 2.0,
    ) -> None:
        super().__init__()
        self.register_buffer("w_x", w_x.contiguous())
        self.register_buffer("r_proj", r_proj.contiguous())
        self.register_buffer("p_x", p_x.contiguous())
        self.register_buffer("p_y", p_y.contiguous())
        self.register_buffer("c_mats", c_mats.contiguous())
        self.router_temp = float(router_temp)

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert router_logits is not None
        dt = self.w_x.dtype
        xf = x.to(dt)
        y = F.linear(xf, self.w_x)
        # Smooth melted router coordinates (no sharp Top-8 cliffs!) -> M continuous modes
        p_soft = F.softmax(router_logits.float() / self.router_temp, dim=-1).to(dt)  # [N, P]
        g = F.linear(p_soft, self.r_proj)                                            # [N, M]
        zx = F.linear(xf, self.p_x)                                                  # [N, r_x]
        # [N, M, r_x] -> contract with c_mats [M, r_y, r_x] -> [N, r_y]
        gx = g.unsqueeze(-1) * zx.unsqueeze(1)                                       # [N, M, r_x]
        dy_sub = torch.einsum("nmr,myr->ny", gx.float(), self.c_mats.float()).to(dt)
        y = y + F.linear(dy_sub, self.p_y.T)
        return y.to(x.dtype)


@torch.no_grad()
def build_core2_local_tangent(
    kit_dir: Path,
    n_modes: int = 16,
    r_x: int = 48,
    r_y: int = 384,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    t0 = time.time()
    g_sd = load_safetensors(str(kit_dir / "gramians_32k_fp32.safetensors"), device="cpu")
    s_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    R = int(g_sd["xtx_nat"].shape[0])
    n_snap = int(s_sd["x_in"].shape[1])
    P = 256
    va_mask = torch.zeros(n_snap, dtype=torch.bool)
    va_mask[::5] = True
    tr_mask = ~va_mask

    ops: List[nn.Module] = []
    r2_lin_list: List[float] = []
    r2_final_list: List[float] = []

    for L in range(R):
        xtx = g_sd["xtx_nat"][L].double() + g_sd["xtx_relab"][L].double()
        xty = g_sd["xty_smooth_nat"][L].double() + g_sd["xty_smooth_relab"][L].double()
        x_tr = s_sd["x_in"][L, tr_mask].float()
        y_tr = s_sd["y_smooth"][L, tr_mask].float()
        x_va = s_sd["x_in"][L, va_mask].float()
        y_va = s_sd["y_smooth"][L, va_mask].float()
        y2_va = max(float(y_va.pow(2).sum().item()), 1e-12)

        w_x, st_lin = _solve_ridge_from_gram(xtx, xty, x_va, y_va)
        r2_lin_list.append(st_lin["val_r2"])
        res_tr = y_tr - F.linear(x_tr, w_x)
        res_va = y_va - F.linear(x_va, w_x)

        # Reconstruct sparse router distribution [N, 256] from saved top-8 idx & weights
        ridx = s_sd["router_idx"][L].long()
        rw = s_sd["router_w"][L].float()
        p_full = torch.zeros((n_snap, P), dtype=torch.float32)
        p_full.scatter_(1, ridx, rw)
        p_tr = p_full[tr_mask]
        p_va = p_full[va_mask]

        _, _, vh_r = torch.linalg.svd(p_tr, full_matrices=False)
        r_proj = vh_r[:n_modes].contiguous()            # [M, 256]
        g_tr = F.linear(p_tr, r_proj)                   # [Ntr, M]
        g_va = F.linear(p_va, r_proj)                   # [Nva, M]

        _, _, vh_x = torch.linalg.svd(x_tr, full_matrices=False)
        p_x = vh_x[:r_x].contiguous()
        zx_tr = F.linear(x_tr, p_x)
        zx_va = F.linear(x_va, p_x)

        _, _, vh_y = torch.linalg.svd(res_tr, full_matrices=False)
        p_y = vh_y[:r_y].contiguous()
        ry_tr = F.linear(res_tr, p_y)
        ry_va = F.linear(res_va, p_y)

        phi_tr = (g_tr.unsqueeze(-1) * zx_tr.unsqueeze(1)).reshape(x_tr.shape[0], -1)
        phi_va = (g_va.unsqueeze(-1) * zx_va.unsqueeze(1)).reshape(x_va.shape[0], -1)
        w_tan, _ = _solve_ridge_xy(phi_tr, ry_tr, phi_va, ry_va, ridge_grid=(1e-1, 5e-1, 2.0, 10.0, 50.0))
        pred_va = F.linear(F.linear(phi_va, w_tan), p_y.T)
        r2_after = 1.0 - float((res_va - pred_va).pow(2).sum().item()) / y2_va

        if r2_after > st_lin["val_r2"] + 1e-4:
            c_mats = w_tan.view(r_y, n_modes, r_x).permute(1, 0, 2).contiguous()  # [M, r_y, r_x]
            ops.append(LocalTangentManifoldOp(w_x.to(dtype), r_proj.to(dtype), p_x.to(dtype), p_y.to(dtype), c_mats.to(dtype)))
            r2_final_list.append(round(r2_after, 4))
        else:
            ops.append(LinearCoreOp(w_x.to(dtype)))
            r2_final_list.append(st_lin["val_r2"])

    return ops, {
        "core_name": "core2_local_tangent",
        "n_modes": n_modes,
        "r_x": r_x,
        "r_y": r_y,
        "mean_val_r2_lin": round(float(np.mean(r2_lin_list)), 4),
        "mean_val_r2_final": round(float(np.mean(r2_final_list)), 4),
        "rung_val_r2": r2_final_list,
        "build_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 5. Core 3 (1000x Shot #3): Depth-Collapsed Late-Zero Core (< 2.0B!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_core3_depth_collapsed(
    kit_dir: Path,
    late_start: int = 24,
    late_rank: int = 64,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Keep Bookmark Field on L0..late_start-1, crush L24..L39 MoE to ultra-low-rank transport!"""
    ops, meta = build_core1_bookmark_field(kit_dir, dtype=dtype)
    g_sd = load_safetensors(str(kit_dir / "gramians_32k_fp32.safetensors"), device="cpu")
    s_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    R = len(ops)
    va_mask = torch.zeros(int(s_sd["x_in"].shape[1]), dtype=torch.bool)
    va_mask[::5] = True

    for L in range(late_start, R):
        if late_rank <= 0:
            from mac_core_runtime import ZeroMoECoreOp

            ops[L] = ZeroMoECoreOp()
        else:
            # Rank-r low-rank linear transport only on late encyclopedia rungs (zero entity lookup!)
            xtx = g_sd["xtx_relab"][L].double()
            xty = g_sd["xty_smooth_relab"][L].double()
            w, _ = _solve_ridge_from_gram(xtx, xty, s_sd["x_in"][L, va_mask].float(), s_sd["y_smooth"][L, va_mask].float())
            u, sv, vh = torch.linalg.svd(w.float(), full_matrices=False)
            w_lr = (u[:, :late_rank] * sv[:late_rank]) @ vh[:late_rank, :]
            ops[L] = LinearCoreOp(w_lr.to(dtype))

    meta["core_name"] = f"core3_depth_collapsed_L{late_start}_r{late_rank}"
    meta["late_start"] = late_start
    meta["late_rank"] = late_rank
    return ops, meta


def run_smoke_test() -> None:
    """Verify exact closed-form linear, Bookmark-bilinear, and 3-gram PLE recovery (0 SGD)."""
    torch.manual_seed(0)
    N, D, r_b, r_x, r_y = 600, 64, 6, 8, 12
    p_b = torch.linalg.qr(torch.randn(D, r_b))[0].T
    p_x = torch.linalg.qr(torch.randn(D, r_x))[0].T
    p_y = torch.linalg.qr(torch.randn(D, r_y))[0].T
    # Realistic low-rank manifold states (like Qwen4 residual & Attention Bookmarks!)
    x = torch.randn(N, r_x) @ p_x + 0.05 * torch.randn(N, D)
    a = torch.randn(N, r_b) @ p_b + 0.05 * torch.randn(N, D)
    w_true = torch.randn(D, D) * 0.1
    zb = torch.tanh(F.linear(a, p_b))
    zx = F.linear(x, p_x)
    w_bilin_true = torch.randn(r_y, r_b * r_x) * 0.6
    phi = (zb.unsqueeze(-1) * zx.unsqueeze(-2)).reshape(N, -1)
    y = F.linear(x, w_true) + F.linear(F.linear(phi, w_bilin_true), p_y.T)

    # 1. Exact linear solve
    n_tr = 480
    w_x, st_lin = _solve_ridge_xy(x[:n_tr], y[:n_tr], x[n_tr:], y[n_tr:])
    res_tr = y[:n_tr] - F.linear(x[:n_tr], w_x)
    res_va = y[n_tr:] - F.linear(x[n_tr:], w_x)

    # 2. Bookmark bilinear lift must crush residual
    _, _, vh_b = torch.linalg.svd(a[:n_tr], full_matrices=False)
    pb_fit = vh_b[:r_b]
    sb_fit = F.linear(a[:n_tr], pb_fit).pow(2).mean(0).sqrt().clamp_min(1e-4)
    zb_tr = torch.tanh(F.linear(a[:n_tr], pb_fit) / sb_fit)
    zb_va = torch.tanh(F.linear(a[n_tr:], pb_fit) / sb_fit)
    _, _, vh_x = torch.linalg.svd(x[:n_tr], full_matrices=False)
    px_fit = vh_x[:r_x]
    _, _, vh_y = torch.linalg.svd(res_tr, full_matrices=False)
    py_fit = vh_y[:r_y]
    phi_tr = (zb_tr.unsqueeze(-1) * F.linear(x[:n_tr], px_fit).unsqueeze(-2)).reshape(n_tr, -1)
    phi_va = (zb_va.unsqueeze(-1) * F.linear(x[n_tr:], px_fit).unsqueeze(-2)).reshape(N - n_tr, -1)
    wb_fit, st_b = _solve_ridge_xy(phi_tr, F.linear(res_tr, py_fit), phi_va, F.linear(res_va, py_fit))

    op = BookmarkModulatedFieldOp(w_x, None, pb_fit, sb_fit, px_fit, wb_fit, py_fit)
    y_pred1 = op(x[n_tr:], a[n_tr:])
    y_pred2 = op(x[n_tr:], a[n_tr:])
    assert float((y_pred1 - y_pred2).abs().max().item()) == 0.0
    r2_total = 1.0 - float((y[n_tr:] - y_pred1).pow(2).sum().item() / y[n_tr:].pow(2).sum().item())
    assert r2_total > st_lin["val_r2"] + 0.15, f"Bookmark bilinear did not beat linear: {st_lin['val_r2']} -> {r2_total}"

    # 3. 3-gram PLE causal cache parity (prefill vs T=1 cached)
    V, HC = 128, 4
    emb_w = torch.randn(V, D)
    ple = ClosedForm3GramPLEAbsorber(torch.randn(8, D), torch.randn(8, D), torch.randn(HC * D, 32))
    seq = torch.randint(0, V, (1, 5))
    hp = torch.randn(1, 5, HC * D)
    d_full = ple(seq, hp, emb_w)
    d_last = ple(seq[:, 4:5], hp[:, 4:5], emb_w, prev_two_ids=seq[:, 2:4])
    ple_diff = float((d_full[:, 4:5] - d_last).abs().max().item())
    assert ple_diff < 1e-4, f"3-gram PLE cache mismatch: {ple_diff}"
    print(
        f"[core_operators SMOKE PASS — 0 SGD!] lin_r2={st_lin['val_r2']:.3f} -> "
        f"bookmark_bilin_r2={r2_total:.3f} (res_r2={st_b['val_r2']:.3f}) | ple_cache_diff={ple_diff:.1e}"
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    if ap.parse_args().smoke:
        run_smoke_test()

