#!/usr/bin/env python3
"""
Deterministic Subspace-Factored Core Operators & Standalone Pure-BF16 Runtime (`routed_subspace_core.py`)
=========================================================================================================
Implements critic-hardened, zero-SGD, zero-quantization pure-BF16 core operators and a truly self-contained
single-file standalone loader (`< 3.0B` real BF16 params, `0B` PLE, `0` dense MoE backups, `det == 0.0`,
`no_dc == 0.0`, `B=N == B=1` exact parity under `exact_m1=True`):

  1. `ExactLowRankLinear`: explicit 2-factor `B(A x)` supporting bit-exact `linear_m1_exact` dispatch!
  2. `RoutedSubspaceMoEOp`: manifold-preserving shared-subspace (`p_in`, `p_out`) CSR-packed variable-width
     routed SwiGLU MoE + optional low-rank linear skip (`w0_B @ w0_A`). Uses unique-slot FP32 `index_copy_`
     reduction -> ZERO CUDA atomicAdd, `det == 0.0`, `prefill == decode`, `f(0) == 0.0`!
  3. `UnwalledSubspaceSwiGLUOp`: zero-router, zero-expert continuous subspace SwiGLU + low-rank skip (`0` walls!).
  4. `apply_linear_exact`: unified `exact_m1` dispatcher working on `nn.Linear` and `ExactLowRankLinear` alike.
  5. `save_standalone_rcm_checkpoint` / `load_standalone_rcm_checkpoint`: exports and reloads ONE completely
     self-contained `.safetensors` + `.manifest.json` file with honest exact real parameter accounting and
     strict `fp32` preservation for DeltaNet `A_log` / `dt_bias`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bf16_fast_engine import (  # noqa: E402
    OperatorHooks,
    enforce_exact_det,
    linear_m1_exact,
)


# ---------------------------------------------------------------------------
# 1. Exact Low-Rank Linear (`exact_m1`-Safe!) & Unified Dispatcher
# ---------------------------------------------------------------------------

class ExactLowRankLinear(nn.Module):
    """Exact zero-SGD compressed linear projection `y = B (A x)` with `exact_m1` bit-exact dispatch."""

    def __init__(self, B: torch.Tensor, A: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.out_features = int(B.shape[0])
        self.in_features = int(A.shape[1])
        self.rank = int(A.shape[0])
        assert int(B.shape[1]) == self.rank
        self.A = nn.Parameter(A.contiguous(), requires_grad=False)
        self.B = nn.Parameter(B.contiguous(), requires_grad=False)
        if bias is not None:
            self.bias = nn.Parameter(bias.contiguous(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor, exact_m1: bool = False) -> torch.Tensor:
        if exact_m1:
            h = linear_m1_exact(x, self.A)
            return linear_m1_exact(h, self.B, self.bias)
        h = F.linear(x, self.A)
        return F.linear(h, self.B, self.bias)

    def param_count(self) -> int:
        n = int(self.A.numel() + self.B.numel())
        if self.bias is not None:
            n += int(self.bias.numel())
        return n


def apply_linear_exact(x: torch.Tensor, mod: nn.Module, exact_m1: bool = True) -> torch.Tensor:
    """Bit-exact linear dispatch supporting both `nn.Linear` and `ExactLowRankLinear`."""
    if isinstance(mod, ExactLowRankLinear):
        return mod.forward(x, exact_m1=exact_m1)
    if exact_m1:
        return linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))
    return mod(x)


# ---------------------------------------------------------------------------
# 2. Manifold-Preserving `RoutedSubspaceMoEOp` (Zero-AtomicAdd, CSR Variable-c)
# ---------------------------------------------------------------------------

class RoutedSubspaceMoEOp(nn.Module):
    """
    Shared-Subspace Routed SwiGLU Core Operator:
      - `p_in`:  `[r_in, D]`  orthonormal encoder (`||p_in||_2 = 1.0`)
      - `p_out`: `[D, r_out]` orthonormal decoder (`||p_out||_2 = 1.0`)
      - CSR-packed variable-width experts (`expert_offsets: [E+1]`):
          `w_g: [M_tot, r_in]`, `w_u: [M_tot, r_in]`, `w_d: [r_out, M_tot]`
      - Optional low-rank linear skip: `w0_A: [r0, D]`, `w0_B: [D, r0]` (`no_dc == 0.0`).
    Strictly deterministic (`det == 0.0`), zero CUDA atomicAdd, exact `prefill == decode` under `exact_m1=True`.
    """

    op_kind = "routed_subspace_moe"
    needs_router = True

    def __init__(
        self,
        p_in: Optional[torch.Tensor], # [r_in, D] or None (identity: r_in == D!)
        p_out: Optional[torch.Tensor],# [D, r_out] or None (identity: r_out == D!)
        w_g: torch.Tensor,            # [M_tot, r_in]
        w_u: torch.Tensor,            # [M_tot, r_in]
        w_d: torch.Tensor,            # [r_out, M_tot]
        expert_offsets: torch.Tensor, # [E + 1] int64
        top_k: int = 8,
        w0_A: Optional[torch.Tensor] = None,  # [r0, D]
        w0_B: Optional[torch.Tensor] = None,  # [D, r0]
    ) -> None:
        super().__init__()
        self.r_in = int(w_g.shape[1])
        self.D = int(p_in.shape[1]) if p_in is not None else self.r_in
        self.r_out = int(w_d.shape[0])
        if p_out is not None:
            assert int(p_out.shape[0]) == self.D and int(p_out.shape[1]) == self.r_out
        else:
            assert self.r_out == self.D
        if p_in is not None:
            assert int(p_in.shape[0]) == self.r_in
        self.M_tot = int(w_g.shape[0])
        self.num_experts = int(expert_offsets.numel()) - 1
        self.top_k = int(top_k)
        assert w_g.shape == (self.M_tot, self.r_in)
        assert w_u.shape == (self.M_tot, self.r_in)
        assert w_d.shape == (self.r_out, self.M_tot)

        self.register_buffer("p_in", p_in.contiguous() if p_in is not None else None)
        self.register_buffer("p_out", p_out.contiguous() if p_out is not None else None)
        self.register_buffer("w_g", w_g.contiguous())
        self.register_buffer("w_u", w_u.contiguous())
        self.register_buffer("w_d", w_d.contiguous())
        self.register_buffer("expert_offsets", expert_offsets.to(torch.int64).contiguous())
        self._offs_cpu: List[int] = [int(v) for v in expert_offsets.detach().cpu().tolist()]

        if w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0:
            self.has_w0 = True
            self.register_buffer("w0_A", w0_A.contiguous())
            self.register_buffer("w0_B", w0_B.contiguous())
        else:
            self.has_w0 = False
            self.register_buffer("w0_A", None)
            self.register_buffer("w0_B", None)

    def _lin(self, x: torch.Tensor, w: torch.Tensor, exact_m1: bool) -> torch.Tensor:
        return linear_m1_exact(x, w) if exact_m1 else F.linear(x, w)

    @torch.no_grad()
    def forward(
        self,
        x_flat: torch.Tensor,         # [N, D]
        router_w: torch.Tensor,       # [E, D]
        exact_m1: bool = True,
    ) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)

        # 1. FP32 top-K routing (exact parity with BF16MoEGPU)
        if exact_m1:
            rl = linear_m1_exact(x_flat.float(), router_w.float())
        else:
            rl = F.linear(x_flat.float(), router_w.float())
        K = min(self.top_k, self.num_experts)
        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)  # [N, K] fp32

        # 2. Project input once into shared orthonormal latent subspace (or skip if identity!)
        xb = x_flat.to(self.w_g.dtype)
        x_lat = self._lin(xb, self.p_in, exact_m1) if self.p_in is not None else xb  # [N, r_in]

        # 3. Deterministic expert-grouped evaluation -> unique-slot FP32 index_copy_ (ZERO atomicAdd!)
        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s = flat_e.index_select(0, order)
        tok_s = flat_tok.index_select(0, order)
        w_s = flat_w.index_select(0, order)

        counts_cpu = torch.bincount(e_s, minlength=self.num_experts).cpu().tolist()
        y_slots = torch.zeros((N * K, self.r_out), device=x_flat.device, dtype=torch.float32)

        pos = 0
        for e_id, cnt in enumerate(counts_cpu):
            if cnt == 0:
                continue
            s0 = self._offs_cpu[e_id]
            s1 = self._offs_cpu[e_id + 1]
            if s1 > s0:
                sl_ord = order[pos : pos + cnt]
                xe = x_lat.index_select(0, tok_s[pos : pos + cnt])
                ge = self._lin(xe, self.w_g[s0:s1], exact_m1)
                ue = self._lin(xe, self.w_u[s0:s1], exact_m1)
                act = (F.silu(ge) * ue).to(self.w_d.dtype)
                ye = self._lin(act, self.w_d[:, s0:s1], exact_m1).float()
                ye = ye * w_s[pos : pos + cnt].unsqueeze(-1)
                y_slots.index_copy_(0, sl_ord, ye)
            pos += cnt

        y_lat = y_slots.view(N, K, self.r_out).sum(dim=1)
        if self.p_out is not None:
            y = self._lin(y_lat.to(self.p_out.dtype), self.p_out, exact_m1)
        else:
            y = y_lat.to(out_dtype)

        if self.has_w0:
            h0 = self._lin(xb, self.w0_A, exact_m1)
            y = (y.float() + self._lin(h0, self.w0_B, exact_m1).float()).to(out_dtype)
        return y.to(out_dtype)

    def param_count(self) -> int:
        n = int(self.w_g.numel() + self.w_u.numel() + self.w_d.numel())
        if self.p_in is not None:
            n += int(self.p_in.numel())
        if self.p_out is not None:
            n += int(self.p_out.numel())
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n

    def export_tensors(self, prefix: str) -> Dict[str, torch.Tensor]:
        out = {
            f"{prefix}.w_g": self.w_g.detach().cpu(),
            f"{prefix}.w_u": self.w_u.detach().cpu(),
            f"{prefix}.w_d": self.w_d.detach().cpu(),
            f"{prefix}.expert_offsets": self.expert_offsets.detach().cpu(),
        }
        if self.p_in is not None:
            out[f"{prefix}.p_in"] = self.p_in.detach().cpu()
        if self.p_out is not None:
            out[f"{prefix}.p_out"] = self.p_out.detach().cpu()
        if self.has_w0:
            out[f"{prefix}.w0_A"] = self.w0_A.detach().cpu()
            out[f"{prefix}.w0_B"] = self.w0_B.detach().cpu()
        return out


# ---------------------------------------------------------------------------
# 3. Zero-Router `UnwalledSubspaceSwiGLUOp` (`0` Experts, `0` Router!)
# ---------------------------------------------------------------------------

class UnwalledSubspaceSwiGLUOp(nn.Module):
    """Zero-expert, zero-router continuous subspace SwiGLU + low-rank skip (`no_dc == 0.0`, `det == 0.0`)."""

    op_kind = "unwalled_subspace_swiglu"
    needs_router = False

    def __init__(
        self,
        p_in: Optional[torch.Tensor] = None,  # [r_in, D]
        p_out: Optional[torch.Tensor] = None, # [D, r_out]
        w_g: Optional[torch.Tensor] = None,   # [M, r_in]
        w_u: Optional[torch.Tensor] = None,   # [M, r_in]
        w_d: Optional[torch.Tensor] = None,   # [r_out, M]
        w0_A: Optional[torch.Tensor] = None,  # [r0, D]
        w0_B: Optional[torch.Tensor] = None,  # [D, r0]
    ) -> None:
        super().__init__()
        self.has_nl = (w_g is not None and int(w_g.shape[0]) > 0)
        if self.has_nl:
            assert p_in is not None and p_out is not None and w_u is not None and w_d is not None
            self.register_buffer("p_in", p_in.contiguous())
            self.register_buffer("p_out", p_out.contiguous())
            self.register_buffer("w_g", w_g.contiguous())
            self.register_buffer("w_u", w_u.contiguous())
            self.register_buffer("w_d", w_d.contiguous())
        else:
            self.register_buffer("p_in", None)
            self.register_buffer("p_out", None)
            self.register_buffer("w_g", None)
            self.register_buffer("w_u", None)
            self.register_buffer("w_d", None)

        self.has_w0 = (w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0)
        if self.has_w0:
            self.register_buffer("w0_A", w0_A.contiguous())
            self.register_buffer("w0_B", w0_B.contiguous())
        else:
            self.register_buffer("w0_A", None)
            self.register_buffer("w0_B", None)

    def _lin(self, x: torch.Tensor, w: torch.Tensor, exact_m1: bool) -> torch.Tensor:
        return linear_m1_exact(x, w) if exact_m1 else F.linear(x, w)

    @torch.no_grad()
    def forward(
        self,
        x_flat: torch.Tensor,
        router_w: Optional[torch.Tensor] = None,
        exact_m1: bool = True,
    ) -> torch.Tensor:
        if x_flat.shape[0] == 0:
            return torch.empty_like(x_flat)
        out_dtype = x_flat.dtype
        acc = torch.zeros_like(x_flat, dtype=torch.float32)
        if self.has_nl:
            xb = x_flat.to(self.p_in.dtype)
            xl = self._lin(xb, self.p_in, exact_m1)
            act = (F.silu(self._lin(xl, self.w_g, exact_m1)) * self._lin(xl, self.w_u, exact_m1)).to(self.w_d.dtype)
            yl = self._lin(act, self.w_d, exact_m1)
            acc = acc + self._lin(yl, self.p_out, exact_m1).float()
        if self.has_w0:
            xb0 = x_flat.to(self.w0_A.dtype)
            h0 = self._lin(xb0, self.w0_A, exact_m1)
            acc = acc + self._lin(h0, self.w0_B, exact_m1).float()
        return acc.to(out_dtype)

    def param_count(self) -> int:
        n = 0
        if self.has_nl:
            n += int(self.p_in.numel() + self.p_out.numel() + self.w_g.numel() + self.w_u.numel() + self.w_d.numel())
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n

    def export_tensors(self, prefix: str) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        if self.has_nl:
            out[f"{prefix}.p_in"] = self.p_in.detach().cpu()
            out[f"{prefix}.p_out"] = self.p_out.detach().cpu()
            out[f"{prefix}.w_g"] = self.w_g.detach().cpu()
            out[f"{prefix}.w_u"] = self.w_u.detach().cpu()
            out[f"{prefix}.w_d"] = self.w_d.detach().cpu()
        if self.has_w0:
            out[f"{prefix}.w0_A"] = self.w0_A.detach().cpu()
            out[f"{prefix}.w0_B"] = self.w0_B.detach().cpu()
        return out


# ---------------------------------------------------------------------------
# 3B. Per-Expert Private Low-Rank SVD MoE (`0` Neuron Deletion, `0` Global Bottleneck!)
# ---------------------------------------------------------------------------

class PerExpertSVDMoEOp(nn.Module):
    """
    Pure Weight-Space Per-Expert Private Low-Rank SVD MoE:
      - Keeps ALL `256` experts, ALL `512` SwiGLU neurons, AND each expert's OWN private 2048-D
        singular directions (`0` global `r_in` amputation, `0` calibration overfitting, `||BA||_2 == ||W||_2`!):
          * `gu_A`: `[E, r_gu, D]`, `gu_B`: `[E, 2C, r_gu]` (`gate_up_proj[e] ≈ gu_B[e] @ gu_A[e]`)
          * `dn_A`: `[E, r_dn, C]`, `dn_B`: `[E, D, r_dn]`  (`down_proj_eff[e] ≈ dn_B[e] @ dn_A[e]`)
      - Uses deterministic unique-slot FP32 `index_copy_` -> ZERO atomicAdd, `det == 0.0`, `B=N == B=1`, `no_dc == 0.0`!
      - Blazing fast via `F.grouped_mm` when `exact_m1=False` and exact `linear_m1_exact` when `exact_m1=True`!
    """

    op_kind = "per_expert_svd_moe"
    needs_router = True

    def __init__(
        self,
        gu_A: torch.Tensor,  # [E, r_gu, D]
        gu_B: torch.Tensor,  # [E, 2C, r_gu]
        dn_A: torch.Tensor,  # [E, r_dn, C]
        dn_B: torch.Tensor,  # [E, D, r_dn]
        top_k: int = 8,
    ) -> None:
        super().__init__()
        self.num_experts = int(gu_A.shape[0])
        self.r_gu = int(gu_A.shape[1])
        self.D = int(gu_A.shape[2])
        self.C = int(dn_A.shape[2])
        self.r_dn = int(dn_A.shape[1])
        self.top_k = int(top_k)
        assert gu_B.shape == (self.num_experts, 2 * self.C, self.r_gu)
        assert dn_B.shape == (self.num_experts, self.D, self.r_dn)
        self.register_buffer("gu_A", gu_A.contiguous())
        self.register_buffer("gu_B", gu_B.contiguous())
        self.register_buffer("dn_A", dn_A.contiguous())
        self.register_buffer("dn_B", dn_B.contiguous())

    @torch.no_grad()
    def forward(
        self,
        x_flat: torch.Tensor,   # [N, D]
        router_w: torch.Tensor, # [E, D]
        exact_m1: bool = True,
    ) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)

        if exact_m1:
            rl = linear_m1_exact(x_flat.float(), router_w.float())
        else:
            rl = F.linear(x_flat.float(), router_w.float())
        K = min(self.top_k, self.num_experts)
        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)  # [N, K] fp32

        xb = x_flat.to(self.gu_A.dtype)
        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s = flat_e.index_select(0, order)
        tok_s = flat_tok.index_select(0, order)
        w_s = flat_w.index_select(0, order)

        if (not exact_m1) and xb.is_cuda and hasattr(F, "grouped_mm") and (self.r_gu % 8 == 0) and (self.r_dn % 8 == 0):
            counts = torch.bincount(flat_e, minlength=self.num_experts)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            x_s = xb.index_select(0, tok_s).contiguous()
            h_gu = F.grouped_mm(x_s, self.gu_A.transpose(1, 2), offs=offs)
            gu_out = F.grouped_mm(h_gu, self.gu_B.transpose(1, 2), offs=offs)
            gp, up = gu_out.chunk(2, dim=-1)
            act = (F.silu(gp) * up).contiguous()
            h_dn = F.grouped_mm(act, self.dn_A.transpose(1, 2), offs=offs)
            y_s = F.grouped_mm(h_dn, self.dn_B.transpose(1, 2), offs=offs)
            y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
            y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
            return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)

        # Bit-exact `exact_m1` / CPU / MPS path (zero atomicAdd, exact `B=N == B=1`!)
        counts_cpu = torch.bincount(e_s, minlength=self.num_experts).cpu().tolist()
        y_slots = torch.zeros((N * K, D), device=x_flat.device, dtype=torch.float32)
        _lin = (lambda a, w: linear_m1_exact(a, w)) if exact_m1 else F.linear
        pos = 0
        for e_id, cnt in enumerate(counts_cpu):
            if cnt == 0:
                continue
            sl_ord = order[pos : pos + cnt]
            xe = xb.index_select(0, tok_s[pos : pos + cnt])
            gu_e = _lin(_lin(xe, self.gu_A[e_id]), self.gu_B[e_id])
            gp, up = gu_e.chunk(2, dim=-1)
            act = (F.silu(gp) * up).to(self.dn_A.dtype)
            ye = _lin(_lin(act, self.dn_A[e_id]), self.dn_B[e_id]).float() * w_s[pos : pos + cnt].unsqueeze(-1)
            y_slots.index_copy_(0, sl_ord, ye)
            pos += cnt
        return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)

    def param_count(self) -> int:
        return int(self.gu_A.numel() + self.gu_B.numel() + self.dn_A.numel() + self.dn_B.numel())

    def export_tensors(self, prefix: str) -> Dict[str, torch.Tensor]:
        return {
            f"{prefix}.gu_A": self.gu_A.detach().cpu(),
            f"{prefix}.gu_B": self.gu_B.detach().cpu(),
            f"{prefix}.dn_A": self.dn_A.detach().cpu(),
            f"{prefix}.dn_B": self.dn_B.detach().cpu(),
        }


# ---------------------------------------------------------------------------
# 3C. Unified Keystone Hybrid Operator (OOD-Guarded `W_0` + Optional `E_keep` Experts!)
# ---------------------------------------------------------------------------

class KeystoneHybridMoEOp(nn.Module):
    """
    Unified Standalone Pure-BF16 Keystone Core Operator:
      - Soft/Trivia-Bank layers (`router_sub=None`): pure OOD-guarded low-rank linear residual transport
        `y = W0_B (W0_A x)` (`~1.05M/layer`, `0` router, `0` experts, `no_dc == 0.0`)!
      - Irreplaceable Keystone layers (`E_keep > 0`): compact `E_keep` full-2048 SwiGLU experts + compact
        `[E_keep, D]` router + optional OOD-guarded linear residual transport `W0_B (W0_A x)`!
    Guaranteed `det == 0.0`, `B=N == B=1`, `no_dc == 0.0`, blazing `F.grouped_mm` fast-path!
    """

    op_kind = "keystone_hybrid_moe"
    needs_router = False

    def __init__(
        self,
        router_sub: Optional[torch.Tensor] = None,   # [E_keep, D]
        gate_up_sub: Optional[torch.Tensor] = None,  # [E_keep, 2*C_keep, D]
        down_sub: Optional[torch.Tensor] = None,     # [E_keep, D, C_keep]
        w0_A: Optional[torch.Tensor] = None,         # [r0, D]
        w0_B: Optional[torch.Tensor] = None,         # [D, r0]
        top_k: int = 8,
    ) -> None:
        super().__init__()
        self.has_experts = (router_sub is not None and gate_up_sub is not None and down_sub is not None and int(router_sub.shape[0]) > 0)
        if self.has_experts:
            self.E_keep = int(router_sub.shape[0])
            self.D = int(router_sub.shape[1])
            self.C_keep = int(down_sub.shape[2])
            self.top_k = min(int(top_k), max(1, self.E_keep))
            self.register_buffer("router_sub", router_sub.contiguous())
            self.register_buffer("gate_up_sub", gate_up_sub.contiguous())
            self.register_buffer("down_sub", down_sub.contiguous())
        else:
            self.E_keep = 0
            self.D = int(w0_A.shape[1]) if w0_A is not None else 0
            self.C_keep = 0
            self.top_k = 0
            self.register_buffer("router_sub", None)
            self.register_buffer("gate_up_sub", None)
            self.register_buffer("down_sub", None)

        self.has_w0 = (w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0)
        if self.has_w0:
            self.register_buffer("w0_A", w0_A.contiguous())
            self.register_buffer("w0_B", w0_B.contiguous())
        else:
            self.register_buffer("w0_A", None)
            self.register_buffer("w0_B", None)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = True) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)

        acc = torch.zeros((N, D), device=x_flat.device, dtype=torch.float32)
        if self.has_experts:
            rl = linear_m1_exact(x_flat.float(), self.router_sub.float()) if exact_m1 else F.linear(x_flat.float(), self.router_sub.float())
            K = self.top_k
            tv, ti = torch.topk(rl, k=K, dim=-1)
            tw = F.softmax(tv, dim=-1)
            xb = x_flat.to(self.gate_up_sub.dtype)
            flat_e = ti.reshape(-1)
            flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
            flat_w = tw.reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            e_s = flat_e.index_select(0, order)
            tok_s = flat_tok.index_select(0, order)
            w_s = flat_w.index_select(0, order)
            if (not exact_m1) and xb.is_cuda and hasattr(F, "grouped_mm") and (self.C_keep % 8 == 0):
                counts = torch.bincount(flat_e, minlength=self.E_keep)
                offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
                x_s = xb.index_select(0, tok_s).contiguous()
                gu = F.grouped_mm(x_s, self.gate_up_sub.transpose(1, 2), offs=offs)
                gp, up = gu.chunk(2, dim=-1)
                act = (F.silu(gp) * up).contiguous()
                y_s = F.grouped_mm(act, self.down_sub.transpose(1, 2), offs=offs)
                y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
                y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
                acc = acc + y_slots.view(N, K, D).sum(dim=1)
            else:
                counts_cpu = torch.bincount(e_s, minlength=self.E_keep).cpu().tolist()
                y_slots = torch.zeros((N * K, D), device=x_flat.device, dtype=torch.float32)
                _lin = (lambda a, w: linear_m1_exact(a, w)) if exact_m1 else F.linear
                pos = 0
                for e_id, cnt in enumerate(counts_cpu):
                    if cnt == 0:
                        continue
                    sl_ord = order[pos : pos + cnt]
                    xe = xb.index_select(0, tok_s[pos : pos + cnt])
                    gu_e = _lin(xe, self.gate_up_sub[e_id])
                    gp, up = gu_e.chunk(2, dim=-1)
                    act = (F.silu(gp) * up).to(self.down_sub.dtype)
                    ye = _lin(act, self.down_sub[e_id]).float() * w_s[pos : pos + cnt].unsqueeze(-1)
                    y_slots.index_copy_(0, sl_ord, ye)
                    pos += cnt
                acc = acc + y_slots.view(N, K, D).sum(dim=1)

        if self.has_w0:
            xb0 = x_flat.to(self.w0_A.dtype)
            if exact_m1:
                acc = acc + linear_m1_exact(linear_m1_exact(xb0, self.w0_A), self.w0_B).float()
            else:
                acc = acc + F.linear(F.linear(xb0, self.w0_A), self.w0_B).float()
        return acc.to(out_dtype)

    def param_count(self) -> int:
        n = 0
        if self.has_experts:
            n += int(self.router_sub.numel() + self.gate_up_sub.numel() + self.down_sub.numel())
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n

    def export_tensors(self, prefix: str) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        if self.has_experts:
            out[f"{prefix}.router_sub"] = self.router_sub.detach().cpu()
            out[f"{prefix}.gate_up_sub"] = self.gate_up_sub.detach().cpu()
            out[f"{prefix}.down_sub"] = self.down_sub.detach().cpu()
        if self.has_w0:
            out[f"{prefix}.w0_A"] = self.w0_A.detach().cpu()
            out[f"{prefix}.w0_B"] = self.w0_B.detach().cpu()
        return out


# ---------------------------------------------------------------------------
# 4. Plugin Hook Wrapper for Seamless `Qwen4BF16Engine` Evaluation!
# ---------------------------------------------------------------------------

class CompressedCorePluginHooks(OperatorHooks):
    """
    Plugs compressed per-layer Core Ops (`RoutedSubspaceMoEOp` / `UnwalledSubspaceSwiGLUOp`) AND
    optional backbone `ExactLowRankLinear` / `sh_scales` / `dn_out_mats` directly into `Qwen4BF16Engine`
    for exact live verification (`TRAIN-36`, `BalancedBinding`, `Part 3`, `v17_strict`, `Sealed`, `OOD`)!
    """

    def __init__(
        self,
        name: str,
        engine: Any,
        core_ops: Dict[int, nn.Module],
        sh_scales: Optional[Dict[int, float]] = None,
        sh_mats: Optional[Dict[int, torch.Tensor]] = None,
        dn_head_masks: Optional[Dict[int, torch.Tensor]] = None,
        dn_out_mats: Optional[Dict[int, torch.Tensor]] = None,
        ple_enabled: bool = False,
    ) -> None:
        self.name = name
        self.engine = engine
        self.core_ops = dict(core_ops)
        self.sh_scales = dict(sh_scales or {})
        self.sh_mats = {int(k): v.to(device=engine.device, dtype=torch.float32) for k, v in (sh_mats or {}).items()}
        self.dn_head_masks = {int(k): v.to(device=engine.device, dtype=torch.float32) for k, v in (dn_head_masks or {}).items()}
        self.dn_out_mats = {int(k): v.to(device=engine.device, dtype=torch.float32) for k, v in (dn_out_mats or {}).items()}
        self.ple_enabled = ple_enabled

    def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        from bf16_fast_engine import shared_expert_exact
        from peak_restore_deconfound_bf16 import eval_split_nl
        from oracle_35b_unified_ctx_wiener_bf16 import _apply_sym_mat

        L = int(ctx.L)
        op = self.core_ops.get(L)
        ss = float(self.sh_scales.get(L, 1.0))
        sm = self.sh_mats.get(L)
        if op is None and ss == 1.0 and sm is None:
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}

        want_sh = (ss != 0.0)
        if op is not None:
            if hasattr(self.engine, "moe_bf16"):
                layer = self.engine.layers[L]
                y_sh = shared_expert_exact(layer.mlp, ctx.m_full, exact_m1=ctx.exact_m1) if want_sh else None
                rw = layer.mlp.gate.weight if getattr(op, "needs_router", False) else None
                y_moe = op(ctx.m_full, rw, exact_m1=ctx.exact_m1)
            else:
                y_sh, _ = eval_split_nl(self.engine, L, ctx.m_full, exact_m1=ctx.exact_m1, want_sh=want_sh, want_moe=False)
                rw = getattr(self.engine.layers[L], "toy_router_w", None) if getattr(op, "needs_router", False) else None
                y_moe = op(ctx.m_full, rw, exact_m1=ctx.exact_m1)
        else:
            y_sh, y_moe = eval_split_nl(self.engine, L, ctx.m_full, exact_m1=ctx.exact_m1, want_sh=want_sh, want_moe=True)

        assert y_moe is not None
        if y_sh is not None and want_sh:
            if sm is not None:
                y_sh = _apply_sym_mat(y_sh, sm, exact_m1=ctx.exact_m1)
            if ss != 1.0:
                y_sh = (y_sh.float() * ss).to(ctx.m_full.dtype)
            return (y_sh + y_moe).to(ctx.m_full.dtype), {}
        return y_moe.to(ctx.m_full.dtype), {}

    def edit_deltanet(self, ctx: Any) -> Optional[torch.Tensor]:
        from oracle_35b_unified_ctx_wiener_bf16 import _apply_sym_mat

        L = int(ctx.L)
        hm = self.dn_head_masks.get(L)
        dm = self.dn_out_mats.get(L)
        if hm is None and dm is None:
            return None
        if hm is not None:
            m_dev = hm.to(device=ctx.o_pre_norm.device, dtype=torch.float32).view(1, 1, -1, 1)
            cao = (ctx.o_pre_norm.float() * m_dev).to(ctx.o_pre_norm.dtype)
            ao = ctx.apply_norm_and_out(cao, frozen_inv_rms=True)
        else:
            ao = ctx.ao_raw
        if dm is not None:
            ao = _apply_sym_mat(ao, dm, exact_m1=ctx.exact_m1)
        return ao


# ---------------------------------------------------------------------------
# 5. Standalone Single-File Export & Exact Reload Verification
# ---------------------------------------------------------------------------

def save_standalone_core_file(
    out_safetensors: Path,
    core_ops: Dict[int, nn.Module],
    backbone_tensors: Dict[str, torch.Tensor],
    manifest_extra: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Writes ONE truly self-contained standalone pure-BF16 `.safetensors` + `.manifest.json`:
      - Contains compressed backbone (with folded Oracle cures, `fp32` `A_log`/`dt_bias`, dropped dead routers!),
      - All 40 compressed Core MLP ops,
      - Untouched BF16 `embed_tokens` + `lm_head`,
      - ZERO PLE, ZERO dense MoE backups, ZERO quantization!
    """
    tensors: Dict[str, torch.Tensor] = {}
    bb_vocab_params = 0
    bb_nonvocab_params = 0
    core_params = 0
    core_kinds: Dict[str, str] = {}
    core_layer_params: Dict[str, int] = {}

    for k, v in backbone_tensors.items():
        vc = v.detach().cpu().clone().contiguous()
        tensors[k] = vc
        n = int(vc.numel())
        if "embed_tokens" in k or "lm_head" in k:
            bb_vocab_params += n
        else:
            bb_nonvocab_params += n

    for L in sorted(core_ops.keys()):
        op = core_ops[L]
        prefix = f"core_ops.L{L:02d}"
        core_kinds[f"L{L:02d}"] = str(getattr(op, "op_kind", type(op).__name__))
        exp = op.export_tensors(prefix)
        lp = 0
        for ek, ev in exp.items():
            tensors[ek] = ev.detach().cpu().clone().contiguous()
            if ev.is_floating_point():
                lp += int(ev.numel())
        core_layer_params[f"L{L:02d}"] = lp
        core_params += lp

    total_float_params = bb_vocab_params + bb_nonvocab_params + core_params
    nonvocab_params = bb_nonvocab_params + core_params

    out_safetensors.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(tensors, str(out_safetensors))
    size_mb = round(out_safetensors.stat().st_size / (1024 * 1024), 2)

    manifest = {
        "format": "cale_standalone_rcm_bf16_v1",
        "file": str(out_safetensors),
        "size_MB": size_mb,
        "vocab_params": bb_vocab_params,
        "backbone_nonvocab_params": bb_nonvocab_params,
        "core_mlp_params": core_params,
        "total_nonvocab_params": nonvocab_params,
        "total_real_bf16_params": total_float_params,
        "total_B": round(total_float_params / 1e9, 4),
        "nonvocab_B": round(nonvocab_params / 1e9, 4),
        "core_kinds": core_kinds,
        "core_layer_params": core_layer_params,
        **manifest_extra,
    }
    man_path = out_safetensors.with_suffix(".manifest.json")
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_core_ops_from_standalone(
    safetensors_path: Path,
    device: torch.device,
) -> Tuple[Dict[int, nn.Module], Dict[str, Any]]:
    """Reloads all compressed Core Ops cleanly from a standalone `.safetensors` + `.manifest.json`."""
    man = json.loads(safetensors_path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    sd = load_safetensors(str(safetensors_path))
    ops: Dict[int, nn.Module] = {}
    for lkey, kind in man["core_kinds"].items():
        L = int(lkey[1:])
        p = f"core_ops.{lkey}"
        w0_A = sd.get(f"{p}.w0_A")
        w0_B = sd.get(f"{p}.w0_B")
        if kind == "routed_subspace_moe":
            op = RoutedSubspaceMoEOp(
                p_in=sd.get(f"{p}.p_in"),
                p_out=sd.get(f"{p}.p_out"),
                w_g=sd[f"{p}.w_g"],
                w_u=sd[f"{p}.w_u"],
                w_d=sd[f"{p}.w_d"],
                expert_offsets=sd[f"{p}.expert_offsets"],
                top_k=int(man.get("top_k", 8)),
                w0_A=w0_A,
                w0_B=w0_B,
            ).to(device)
        elif kind == "unwalled_subspace_swiglu":
            op = UnwalledSubspaceSwiGLUOp(
                p_in=sd.get(f"{p}.p_in"),
                p_out=sd.get(f"{p}.p_out"),
                w_g=sd.get(f"{p}.w_g"),
                w_u=sd.get(f"{p}.w_u"),
                w_d=sd.get(f"{p}.w_d"),
                w0_A=w0_A,
                w0_B=w0_B,
            ).to(device)
        elif kind == "per_expert_svd_moe":
            op = PerExpertSVDMoEOp(
                gu_A=sd[f"{p}.gu_A"],
                gu_B=sd[f"{p}.gu_B"],
                dn_A=sd[f"{p}.dn_A"],
                dn_B=sd[f"{p}.dn_B"],
                top_k=int(man.get("top_k", 8)),
            ).to(device)
        elif kind == "keystone_hybrid_moe":
            op = KeystoneHybridMoEOp(
                router_sub=sd.get(f"{p}.router_sub"),
                gate_up_sub=sd.get(f"{p}.gate_up_sub"),
                down_sub=sd.get(f"{p}.down_sub"),
                w0_A=w0_A,
                w0_B=w0_B,
                top_k=int(man.get("top_k", 8)),
            ).to(device)
        else:
            raise ValueError(f"Unknown core op kind: {kind}")
        ops[L] = op.eval()
    return ops, man


# ---------------------------------------------------------------------------
# 6. Self-Contained Smoke Test
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    import tempfile

    enforce_exact_det(0)
    D, r_in, r_out, E, K = 32, 12, 10, 16, 4
    Q_in, _ = torch.linalg.qr(torch.randn(D, r_in))
    Q_out, _ = torch.linalg.qr(torch.randn(D, r_out))
    p_in = Q_in.T.contiguous()
    p_out = Q_out.contiguous()

    # Non-uniform variable neurons per expert (including 0-neuron dead expert!)
    cs = [0, 3, 5, 2, 0, 4, 6, 1, 3, 2, 4, 0, 5, 2, 3, 4]
    offs = torch.tensor([0] + [sum(cs[: i + 1]) for i in range(E)], dtype=torch.int64)
    M_tot = int(offs[-1].item())
    w_g = torch.randn(M_tot, r_in) * 0.2
    w_u = torch.randn(M_tot, r_in) * 0.2
    w_d = torch.randn(r_out, M_tot) * 0.2
    w0_A = torch.randn(4, D) * 0.1
    w0_B = torch.randn(D, 4) * 0.1
    rw = torch.randn(E, D)

    op = RoutedSubspaceMoEOp(p_in, p_out, w_g, w_u, w_d, offs, top_k=K, w0_A=w0_A, w0_B=w0_B)
    x = torch.randn(7, D)
    y1 = op(x, rw, exact_m1=True)
    y2 = op(x, rw, exact_m1=True)
    yb1 = op(x[:1], rw, exact_m1=True)
    y0 = op(torch.zeros_like(x[:1]), rw, exact_m1=True)
    assert float((y1 - y2).abs().max().item()) == 0.0, "det fail"
    assert float((y1[:1] - yb1).abs().max().item()) == 0.0, "B=N == B=1 fail"
    assert float(y0.abs().max().item()) == 0.0, "no_dc fail"

    # Unwalled op test
    op_uw = UnwalledSubspaceSwiGLUOp(p_in, p_out, w_g[:8], w_u[:8], w_d[:, :8], w0_A, w0_B)
    u1 = op_uw(x, None, exact_m1=True)
    u2 = op_uw(x[:1], None, exact_m1=True)
    assert float((u1[:1] - u2).abs().max().item()) == 0.0
    assert float(op_uw(torch.zeros_like(x[:1]), None, exact_m1=True).abs().max().item()) == 0.0

    # ExactLowRankLinear test
    lr = ExactLowRankLinear(w0_B, w0_A)
    l1 = apply_linear_exact(x, lr, exact_m1=True)
    l2 = apply_linear_exact(x[:1], lr, exact_m1=True)
    assert float((l1[:1] - l2).abs().max().item()) == 0.0

    # PerExpertSVDMoEOp test
    op_svd = PerExpertSVDMoEOp(
        torch.randn(E, 4, D) * 0.1, torch.randn(E, 16, 4) * 0.1,
        torch.randn(E, 4, 8) * 0.1, torch.randn(E, D, 4) * 0.1, top_k=K,
    )
    sv1 = op_svd(x, rw, exact_m1=True)
    sv2 = op_svd(x[:1], rw, exact_m1=True)
    assert float((sv1[:1] - sv2).abs().max().item()) == 0.0
    assert float(op_svd(torch.zeros_like(x[:1]), rw, exact_m1=True).abs().max().item()) == 0.0

    # Save & exact reload parity test
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "test_core.safetensors"
        man = save_standalone_core_file(sp, {0: op, 1: op_uw, 2: op_svd}, {"embed_tokens.weight": torch.randn(64, D)}, {"top_k": K})
        ops_re, man_re = load_core_ops_from_standalone(sp, device=torch.device("cpu"))
        assert float((ops_re[0](x, rw, exact_m1=True) - y1).abs().max().item()) == 0.0
        assert float((ops_re[1](x, None, exact_m1=True) - u1).abs().max().item()) == 0.0
        assert float((ops_re[2](x, rw, exact_m1=True) - sv1).abs().max().item()) == 0.0
        assert man_re["core_mlp_params"] == op.param_count() + op_uw.param_count() + op_svd.param_count()

    print(
        f"[routed_subspace_core SMOKE PASS] det=0.0 b1=0.0 no_dc=0.0 reload=0.0 "
        f"op_params={op.param_count()} uw_params={op_uw.param_count()}",
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    if ap.parse_args().smoke:
        run_smoke()
