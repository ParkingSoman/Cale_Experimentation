#!/usr/bin/env python3
"""Zero-Training Core Operators for Apple M5 (`core_operators.py`).

100% ZERO training, ZERO SGD, ZERO 256-expert rooms, ZERO 20.5B phrase lookup table.
Every operator is calculated directly in exact closed-form fp64 on this Apple M5
from the local `kit/` statistics (strictly zero exam or diagnostic prompt leakage).

Active Operators:
  - `ClosedForm3GramPLEAbsorber` (~0.005B, replaces 20.5B Layer-1 phrase table)
  - `LinearCoreOp` (`Core 0` baseline, 2.98B total: clean closed-form W_0 @ x)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors


# ---------------------------------------------------------------------------
# 0. Exact Closed-Form Ridge Helper (fp64)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _solve_ridge_from_gram(
    xtx: torch.Tensor,          # [Din, Din] fp64
    xty: torch.Tensor,          # [Din, Dout] fp64
    x_va: torch.Tensor,         # [Nva, Din] fp32
    y_va: torch.Tensor,         # [Nva, Dout] fp32
    ridge_grid: Tuple[float, ...] = (1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0),
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Solve `(xtx + lam * mean_diag * I) W^T = xty` in fp64, choosing `lam` on blind snapshots."""
    Din = int(xtx.shape[0])
    mean_d = float(torch.diagonal(xtx).mean().item())
    eye = torch.eye(Din, dtype=torch.float64)
    y2_va = max(float(y_va.pow(2).sum().item()), 1e-12)

    best_w: Optional[torch.Tensor] = None
    best_err = float("inf")
    best_lam = ridge_grid[0]
    for r_rel in ridge_grid:
        lam = max(float(r_rel) * mean_d, 1e-8)
        w_T = torch.linalg.solve(xtx + lam * eye, xty)  # [Din, Dout]
        w = w_T.T.float()                               # [Dout, Din]
        pred_va = F.linear(x_va, w)
        err = float((y_va - pred_va).pow(2).sum().item()) / y2_va
        if err < best_err:
            best_err = err
            best_w = w
            best_lam = float(r_rel)
    assert best_w is not None
    return best_w, {"ridge_rel": best_lam}


@torch.no_grad()
def _solve_ridge_xy(
    x_tr: torch.Tensor,         # [Ntr, Din] fp32
    y_tr: torch.Tensor,         # [Ntr, Dout] fp32
    x_va: torch.Tensor,         # [Nva, Din] fp32
    y_va: torch.Tensor,         # [Nva, Dout] fp32
    ridge_grid: Tuple[float, ...] = (1e-2, 5e-2, 2e-1, 1.0, 5.0, 20.0),
) -> Tuple[torch.Tensor, Dict[str, float]]:
    xtx = x_tr.double().T @ x_tr.double()
    xty = x_tr.double().T @ y_tr.double()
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
        input_ids: torch.Tensor,                     # [B, T]
        h_pre: torch.Tensor,                         # [B, T, HC*D]
        embed_weight: torch.Tensor,                  # [V, D]
        prev_two_ids: Optional[torch.Tensor] = None, # [B, 2] for T=1 cached decoding
    ) -> torch.Tensor:
        _, T = input_ids.shape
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

    _, _, vh_e = torch.linalg.svd(e_0[:n_tr], full_matrices=False)
    proj_e = vh_e[:r_e].contiguous()
    _, _, vh_h = torch.linalg.svd(h_pre[:n_tr], full_matrices=False)
    proj_h = vh_h[:r_h].contiguous()

    feat = torch.cat(
        [
            F.linear(e_m2, proj_e),
            F.linear(e_m1, proj_e),
            F.linear(e_0, proj_e),
            F.linear(h_pre, proj_h),
        ],
        dim=-1,
    )

    w_out, st = _solve_ridge_xy(
        feat[:n_tr], delta[:n_tr], feat[n_tr:], delta[n_tr:],
        ridge_grid=(1e-2, 5e-2, 2e-1, 1.0, 5.0),
    )
    mod = ClosedForm3GramPLEAbsorber(proj_e.to(dtype), proj_h.to(dtype), w_out.to(dtype))
    st["elapsed_s"] = round(time.time() - t0, 2)
    st["params_M"] = round((proj_e.numel() + proj_h.numel() + w_out.numel()) / 1e6, 2)
    return mod, st


# ---------------------------------------------------------------------------
# 2. Core 0: Clean Closed-Form Linear Anchor (2.98B Total, 0 Experts, 0 SGD)
# ---------------------------------------------------------------------------

class LinearCoreOp(nn.Module):
    needs_router = False

    def __init__(self, w: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("w", w.contiguous())  # [D, D]

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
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
    va_mask = torch.zeros(n_snap, dtype=torch.bool)
    va_mask[::5] = True

    ops: List[nn.Module] = []
    for L in range(R):
        if entity_blind_only:
            xtx = g_sd["xtx_relab"][L].double()
            xty = g_sd["xty_smooth_relab"][L].double()
        else:
            xtx = g_sd["xtx_nat"][L].double() + g_sd["xtx_relab"][L].double()
            xty = g_sd["xty_smooth_nat"][L].double() + g_sd["xty_smooth_relab"][L].double()
        x_va = s_sd["x_in"][L, va_mask].float()
        y_va = s_sd["y_smooth"][L, va_mask].float()
        w, _ = _solve_ridge_from_gram(xtx, xty, x_va, y_va)
        ops.append(LinearCoreOp(w.to(dtype)))

    return ops, {
        "core_name": "core0_linear_relab" if entity_blind_only else "core0_linear",
        "build_s": round(time.time() - t0, 2),
    }


def run_smoke_test() -> None:
    """Verify exact closed-form linear recovery, 0.0 determinism, and 3-gram cache parity."""
    torch.manual_seed(0)
    N, D = 500, 64
    x = torch.randn(N, D)
    w_true = torch.randn(D, D) * 0.25
    y = F.linear(x, w_true)

    n_tr = 400
    w_fit, _ = _solve_ridge_xy(x[:n_tr], y[:n_tr], x[n_tr:], y[n_tr:])
    op = LinearCoreOp(w_fit)
    y1 = op(x[n_tr:], torch.zeros_like(x[n_tr:]))
    y2 = op(x[n_tr:], torch.zeros_like(x[n_tr:]))
    assert float((y1 - y2).abs().max().item()) == 0.0
    rel_err = float((y[n_tr:] - y1).norm().item() / y[n_tr:].norm().item())
    assert rel_err < 0.05, f"Linear recovery error too high: {rel_err}"

    V, HC = 128, 4
    emb_w = torch.randn(V, D)
    ple = ClosedForm3GramPLEAbsorber(torch.randn(8, D), torch.randn(8, D), torch.randn(HC * D, 32))
    seq = torch.randint(0, V, (1, 5))
    hp = torch.randn(1, 5, HC * D)
    d_full = ple(seq, hp, emb_w)
    d_last = ple(seq[:, 4:5], hp[:, 4:5], emb_w, prev_two_ids=seq[:, 2:4])
    ple_diff = float((d_full[:, 4:5] - d_last).abs().max().item())
    assert ple_diff < 1e-4, f"3-gram PLE cache mismatch: {ple_diff}"
    print(f"[core_operators SMOKE PASS — 0 SGD] lin_rel_err={rel_err:.4f} | det=0.0 | ple_cache_diff={ple_diff:.1e}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    if ap.parse_args().smoke:
        run_smoke_test()
