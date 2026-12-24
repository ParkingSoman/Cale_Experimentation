#!/usr/bin/env python3
r"""
Pillar-2 Pure-BF16 Algebraic Compression Operators & Fitters (`pafc_compress_ops.py`)
=====================================================================================
Zero-SGD, zero-quantization, strictly deterministic (`det == 0.0`, `no_dc == 0.0`, `B=N == B=1`),
OOD-bounded ($O(\|x\|)$ growth, zero `NaN` at `x=0`) operators for Phase 2A / 2B / 2C:

  1. `ExactLowRankEmbedding` & `ExactLowRankLMHead`:
     Native two-factor BF16 vocab layers (`V @ U^T`) with ZERO dense `[V, D]` materialization
     and optional tiny sparse exact-row override table for protected control/ASCII tokens.
  2. `CKern8Op` (`C-Kern8`, Strict Opaque-Block):
     G cosine-routed local PSD anchored kernels on the unit sphere multiplied by `||x_lat||_2`.
     Strict `f(0) == 0.0` (explicit norm mask), exact degree-1 homogeneity ($3x$ input -> $3x$ output),
     closed-form FP64 ridge fit.
  3. `CChartSwiOp` (`C-ChartSwi`, Strict Opaque-Block Parametric):
     G cosine-routed local bounded-growth RMS-normed/SiLU-gated ridge charts + linear skip `W_0`.
     Strict `f(0) == 0.0`, exact $O(\|x\|)$ OOD bound (zero $O(\|x\|^2)$ blowup!).
  4. `CRPMOp` (`C-RPM`, Layer-Aware Native SwiGLU):
     Untruncated `E`-way router + exact `m_keep + m_drop == 1.0` mass conservation +
     `m_drop * W_0` ridge transport on dropped mass + kept CSR/Shared-Atom SwiGLU experts.
  5. Closed-form FP64 Fitters:
     - `fit_sigma_weighted_svd_f64` (covariance-weighted 2-factor SVD)
     - `fit_interleaved_qgate_lowrank_f64` (preserves per-head interleaved `[Q_h, gate_h]` in FullAttn!)
     - `fit_ckern8_f64`, `fit_cchartswi_f64`, `fit_crpm_w0_f64`
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bf16_fast_engine import enforce_exact_det, linear_m1_exact  # noqa: E402
from routed_subspace_core import ExactLowRankLinear  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Native Two-Factor Pure-BF16 Embedding & LM Head (ZERO Dense Materialization)
# ---------------------------------------------------------------------------

class ExactLowRankEmbedding(nn.Module):
    """
    Two-factor pure-BF16 token embedding (`E_w ≈ V @ U.T`) with ZERO dense `[vocab, D]` allocation!
      - `V`: `[vocab_size, r]` (token-side factor)
      - `U`: `[D, r]` (model-side factor)
      - Optional `exact_ids: [M_ex]` + `exact_rows: [M_ex, D]` for bit-exact control/ASCII tokens.
    """

    def __init__(
        self,
        V: torch.Tensor,
        U: torch.Tensor,
        exact_ids: Optional[torch.Tensor] = None,
        exact_rows: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = int(V.shape[0])
        self.rank = int(V.shape[1])
        self.embedding_dim = int(U.shape[0])
        assert int(U.shape[1]) == self.rank
        self.V = nn.Parameter(V.contiguous(), requires_grad=False)
        self.U = nn.Parameter(U.contiguous(), requires_grad=False)
        if exact_ids is not None and exact_rows is not None and int(exact_ids.numel()) > 0:
            assert int(exact_rows.shape[0]) == int(exact_ids.numel())
            assert int(exact_rows.shape[1]) == self.embedding_dim
            self.has_exact = True
            self.register_buffer("exact_ids", exact_ids.to(torch.int64).contiguous())
            self.register_buffer("exact_rows", exact_rows.contiguous())
            lut = torch.full((self.vocab_size,), -1, dtype=torch.int32, device=V.device)
            lut[exact_ids.to(device=V.device, dtype=torch.int64)] = torch.arange(
                int(exact_ids.numel()), dtype=torch.int32, device=V.device
            )
            self.register_buffer("_exact_lut", lut, persistent=False)
        else:
            self.has_exact = False
            self.register_buffer("exact_ids", None)
            self.register_buffer("exact_rows", None)
            self.register_buffer("_exact_lut", None, persistent=False)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, exact_m1: bool = True) -> torch.Tensor:
        z = F.embedding(input_ids, self.V)  # [..., r]
        out = linear_m1_exact(z, self.U) if exact_m1 else F.linear(z, self.U)
        if self.has_exact:
            slots = self._exact_lut[input_ids.clamp(0, self.vocab_size - 1)]
            mask = slots >= 0
            if bool(mask.any().item()):
                out = out.clone()
                out[mask] = self.exact_rows[slots[mask].long()].to(out.dtype)
        return out

    def param_count(self) -> int:
        n = int(self.V.numel() + self.U.numel())
        if self.has_exact and self.exact_rows is not None:
            n += int(self.exact_rows.numel())
        return n

    def export_tensors(self, prefix: str = "embed_tokens_lr") -> Dict[str, torch.Tensor]:
        out = {
            f"{prefix}.V": self.V.detach().cpu(),
            f"{prefix}.U": self.U.detach().cpu(),
        }
        if self.has_exact:
            out[f"{prefix}.exact_ids"] = self.exact_ids.detach().cpu()
            out[f"{prefix}.exact_rows"] = self.exact_rows.detach().cpu()
        return out


class ExactLowRankLMHead(nn.Module):
    """
    Two-factor pure-BF16 LM head (`W_lm ≈ V @ U.T`) with ZERO dense `[vocab, D]` materialization!
      - `U`: `[D, r]` (projects `h: [..., D]` -> `z = h @ U: [..., r]`)
      - `V`: `[vocab_size, r]` (projects `z: [..., r]` -> `logits = z @ V.T: [..., vocab]`)
      - Optional `exact_ids: [M_ex]` + `exact_rows: [M_ex, D]` overwriting exact logits for protected tokens.
    """

    def __init__(
        self,
        V: torch.Tensor,
        U: torch.Tensor,
        exact_ids: Optional[torch.Tensor] = None,
        exact_rows: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = int(V.shape[0])
        self.rank = int(V.shape[1])
        self.hidden_size = int(U.shape[0])
        assert int(U.shape[1]) == self.rank
        self.V = nn.Parameter(V.contiguous(), requires_grad=False)
        self.U = nn.Parameter(U.contiguous(), requires_grad=False)
        # Store U_T = U.T ([r, D]) contiguously so `linear_m1_exact(h, U_T)` is zero-copy!
        self.register_buffer("U_T", U.T.contiguous(), persistent=False)
        if exact_ids is not None and exact_rows is not None and int(exact_ids.numel()) > 0:
            assert int(exact_rows.shape[0]) == int(exact_ids.numel())
            assert int(exact_rows.shape[1]) == self.hidden_size
            self.has_exact = True
            self.register_buffer("exact_ids", exact_ids.to(torch.int64).contiguous())
            self.register_buffer("exact_rows", exact_rows.contiguous())
        else:
            self.has_exact = False
            self.register_buffer("exact_ids", None)
            self.register_buffer("exact_rows", None)

    def _apply(self, fn: Any) -> "ExactLowRankLMHead":
        super()._apply(fn)
        self.U_T = self.U.detach().T.contiguous()
        return self

    @torch.no_grad()
    def forward(self, h: torch.Tensor, exact_m1: bool = True) -> torch.Tensor:
        hb = h.to(self.U.dtype)
        z = linear_m1_exact(hb, self.U_T) if exact_m1 else F.linear(hb, self.U_T)
        logits = (linear_m1_exact(z, self.V) if exact_m1 else F.linear(z, self.V)).float()
        if self.has_exact:
            ex_logits = (
                linear_m1_exact(hb, self.exact_rows) if exact_m1 else F.linear(hb, self.exact_rows)
            ).float()
            logits.index_copy_(-1, self.exact_ids, ex_logits)
        return logits

    def param_count(self) -> int:
        n = int(self.V.numel() + self.U.numel())
        if self.has_exact and self.exact_rows is not None:
            n += int(self.exact_rows.numel())
        return n

    def export_tensors(self, prefix: str = "lm_head_lr") -> Dict[str, torch.Tensor]:
        out = {
            f"{prefix}.V": self.V.detach().cpu(),
            f"{prefix}.U": self.U.detach().cpu(),
        }
        if self.has_exact:
            out[f"{prefix}.exact_ids"] = self.exact_ids.detach().cpu()
            out[f"{prefix}.exact_rows"] = self.exact_rows.detach().cpu()
        return out


# ---------------------------------------------------------------------------
# 2. Shootout Op #1: `CKern8Op` (`C-Kern8`, Strict Opaque-Block PSD Anchored Kernels)
# ---------------------------------------------------------------------------

class CKern8Op(nn.Module):
    """
    Strict Opaque-Block `C-Kern8` Operator (replaces total NL = shared + MoE):
      - Projects `x` -> `x_lat = p_in @ x` (`[N, r_in]`).
      - Computes exact norm `s = ||x_lat||_2` and unit direction `u = x_lat / s` with explicit
        zero-norm guard (`s <= 1e-12 -> output = 0.0`, ZERO `NaN`!).
      - Cosine-routes `u` over `G` unit chart centroids `centroids: [G, r_in]` with temperature `tau`.
      - On each chart `g`, evaluates `K` spherical Gaussian/PSD kernels
        `phi_g(u) = exp(-gamma_g * ||u - A_g||_2^2)` (`[N, K]`), maps through `W_g: [r_out, K]`,
        and scales by `s = ||x_lat||_2`:
          `y = p_out @ (s * sum_g w_g(u) (W_g @ phi_g(u))) + w0_B @ (w0_A @ x)`
      - Guarantees:
          * `f(0) == 0.0` (ZERO `NaN` at `x=0`!)
          * Exact degree-1 homogeneity: `||f(alpha x)|| == alpha ||f(x)||` for all `alpha > 0`!
          * `det == 0.0`, `B=N == B=1` bit-exact!
    """

    op_kind = "c_kern8"
    needs_router = False
    replaces_total_nl = True

    def __init__(
        self,
        p_in: torch.Tensor,          # [r_in, D]
        p_out: torch.Tensor,         # [D, r_out]
        centroids: torch.Tensor,     # [G, r_in] unit-norm
        anchors: torch.Tensor,       # [G, K, r_in] unit-norm
        gammas: torch.Tensor,        # [G] fp32 > 0
        w_kern: torch.Tensor,        # [G, r_out, K]
        tau: float = 4.0,
        w0_A: Optional[torch.Tensor] = None,  # [r0, D]
        w0_B: Optional[torch.Tensor] = None,  # [D, r0]
    ) -> None:
        super().__init__()
        self.r_in, self.D = int(p_in.shape[0]), int(p_in.shape[1])
        self.r_out = int(p_out.shape[1])
        self.G = int(centroids.shape[0])
        self.K = int(anchors.shape[1])
        self.tau = float(tau)
        assert p_out.shape == (self.D, self.r_out)
        assert centroids.shape == (self.G, self.r_in)
        assert anchors.shape == (self.G, self.K, self.r_in)
        assert w_kern.shape == (self.G, self.r_out, self.K)

        self.register_buffer("p_in", p_in.contiguous())
        self.register_buffer("p_out", p_out.contiguous())
        self.register_buffer("centroids", centroids.contiguous())
        self.register_buffer("anchors", anchors.contiguous())
        self.register_buffer("gammas", gammas.to(torch.float32).contiguous())
        self.register_buffer("w_kern", w_kern.contiguous())
        if w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0:
            self.has_w0 = True
            self.register_buffer("w0_A", w0_A.contiguous())
            self.register_buffer("w0_B", w0_B.contiguous())
        else:
            self.has_w0 = False
            self.register_buffer("w0_A", None)
            self.register_buffer("w0_B", None)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = True) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)

        _lin = (lambda a, w: linear_m1_exact(a, w)) if exact_m1 else F.linear
        xb = x_flat.to(self.p_in.dtype)
        x_lat = _lin(xb, self.p_in).float()  # [N, r_in]
        s = torch.linalg.vector_norm(x_lat, dim=-1, keepdim=True)  # [N, 1]
        nonzero = s > 1e-12
        s_safe = torch.where(nonzero, s, torch.ones_like(s))
        u = torch.where(nonzero, x_lat / s_safe, torch.zeros_like(x_lat))  # [N, r_in]

        # Cosine routing over G charts (FP32 exact_m1)
        c_f = self.centroids.float()
        sim = linear_m1_exact(u, c_f) if exact_m1 else F.linear(u, c_f)  # [N, G]
        w_chart = F.softmax(sim * self.tau, dim=-1)  # [N, G]

        # Spherical PSD kernel per chart: ||u - a||^2 = 2 - 2 (u . a) since ||u||=||a||=1 (clamped >= 0)
        y_lat = torch.zeros((N, self.r_out), device=x_flat.device, dtype=torch.float32)
        for g in range(self.G):
            a_g = self.anchors[g].float()  # [K, r_in]
            dot = linear_m1_exact(u, a_g) if exact_m1 else F.linear(u, a_g)  # [N, K]
            dist2 = (2.0 - 2.0 * dot).clamp_min(0.0)
            phi = torch.exp(-self.gammas[g] * dist2).to(self.w_kern.dtype)  # [N, K]
            yg = _lin(phi, self.w_kern[g]).float()  # [N, r_out]
            y_lat = y_lat + w_chart[:, g : g + 1] * yg

        y_lat = torch.where(nonzero, y_lat * s, torch.zeros_like(y_lat))
        acc = _lin(y_lat.to(self.p_out.dtype), self.p_out).float()

        if self.has_w0:
            h0 = _lin(xb.to(self.w0_A.dtype), self.w0_A)
            acc = acc + _lin(h0, self.w0_B).float()

        acc = torch.where(nonzero, acc, torch.zeros_like(acc))
        return acc.to(out_dtype)

    def param_count(self) -> int:
        n = int(
            self.p_in.numel()
            + self.p_out.numel()
            + self.centroids.numel()
            + self.anchors.numel()
            + self.gammas.numel()
            + self.w_kern.numel()
        )
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n

    def export_tensors(self, prefix: str) -> Dict[str, torch.Tensor]:
        out = {
            f"{prefix}.p_in": self.p_in.detach().cpu(),
            f"{prefix}.p_out": self.p_out.detach().cpu(),
            f"{prefix}.centroids": self.centroids.detach().cpu(),
            f"{prefix}.anchors": self.anchors.detach().cpu(),
            f"{prefix}.gammas": self.gammas.detach().cpu(),
            f"{prefix}.w_kern": self.w_kern.detach().cpu(),
            f"{prefix}.meta_tau": torch.tensor([self.tau], dtype=torch.float32),
        }
        if self.has_w0:
            out[f"{prefix}.w0_A"] = self.w0_A.detach().cpu()
            out[f"{prefix}.w0_B"] = self.w0_B.detach().cpu()
        return out


# ---------------------------------------------------------------------------
# 3. Shootout Op #2: `CChartSwiOp` (`C-ChartSwi`, Bounded $O(\|x\|)$ Local SwiGLU Charts)
# ---------------------------------------------------------------------------

class CChartSwiOp(nn.Module):
    r"""
    Strict Opaque-Block `C-ChartSwi` Parametric Operator (replaces total NL = shared + MoE):
      - Projects `x` -> `x_lat = p_in @ x`, computes `s = ||x_lat||_2`, `u = x_lat / s` (0 when `s == 0`).
      - Cosine-routes `u` across `G` charts with weights `w_g(u) = softmax(tau * u @ C^T)`.
      - On each chart `g`, evaluates a strictly degree-1 homogeneous SwiGLU + linear chart:
          `z_g = SiLU(G_g @ u) * (U_g @ u)`   (strictly bounded on unit sphere `||u||=1`!)
          `y_g = A_g @ x_lat + s * (D_g @ z_g)`
      - Sums charts, decodes via `p_out`, and adds optional low-rank linear skip `w0_B @ (w0_A @ x)`.
      - Guarantees:
          * `f(0) == 0.0` (ZERO `NaN` at `x=0`!)
          * Exact $O(\|x\|)$ OOD bound (`f(alpha x) == alpha f(x)` for all `alpha > 0`, ZERO quadratic blowup!)
          * Closed-form FP64 ridge solve for `A_g` and `D_g`!
    """

    op_kind = "c_chart_swi"
    needs_router = False
    replaces_total_nl = True

    def __init__(
        self,
        p_in: torch.Tensor,       # [r_in, D]
        p_out: torch.Tensor,      # [D, r_out]
        centroids: torch.Tensor,  # [G, r_in] unit-norm
        w_lin: torch.Tensor,      # [G, r_out, r_in]
        w_gate: torch.Tensor,     # [G, H_c, r_in]
        w_up: torch.Tensor,       # [G, H_c, r_in]
        w_down: torch.Tensor,     # [G, r_out, H_c]
        tau: float = 4.0,
        w0_A: Optional[torch.Tensor] = None,
        w0_B: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.r_in, self.D = int(p_in.shape[0]), int(p_in.shape[1])
        self.r_out = int(p_out.shape[1])
        self.G = int(centroids.shape[0])
        self.H_c = int(w_gate.shape[1])
        self.tau = float(tau)
        assert p_out.shape == (self.D, self.r_out)
        assert w_lin.shape == (self.G, self.r_out, self.r_in)
        assert w_gate.shape == (self.G, self.H_c, self.r_in)
        assert w_up.shape == (self.G, self.H_c, self.r_in)
        assert w_down.shape == (self.G, self.r_out, self.H_c)

        self.register_buffer("p_in", p_in.contiguous())
        self.register_buffer("p_out", p_out.contiguous())
        self.register_buffer("centroids", centroids.contiguous())
        self.register_buffer("w_lin", w_lin.contiguous())
        self.register_buffer("w_gate", w_gate.contiguous())
        self.register_buffer("w_up", w_up.contiguous())
        self.register_buffer("w_down", w_down.contiguous())
        if w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0:
            self.has_w0 = True
            self.register_buffer("w0_A", w0_A.contiguous())
            self.register_buffer("w0_B", w0_B.contiguous())
        else:
            self.has_w0 = False
            self.register_buffer("w0_A", None)
            self.register_buffer("w0_B", None)

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = True) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)

        _lin = (lambda a, w: linear_m1_exact(a, w)) if exact_m1 else F.linear
        xb = x_flat.to(self.p_in.dtype)
        x_lat_b = _lin(xb, self.p_in)
        x_lat = x_lat_b.float()
        s = torch.linalg.vector_norm(x_lat, dim=-1, keepdim=True)  # [N, 1]
        nonzero = s > 1e-12
        s_safe = torch.where(nonzero, s, torch.ones_like(s))
        u = torch.where(nonzero, x_lat / s_safe, torch.zeros_like(x_lat))
        u_b = u.to(self.w_gate.dtype)

        sim = linear_m1_exact(u, self.centroids.float()) if exact_m1 else F.linear(u, self.centroids.float())
        w_chart = F.softmax(sim * self.tau, dim=-1)  # [N, G]

        y_lat = torch.zeros((N, self.r_out), device=x_flat.device, dtype=torch.float32)
        for g in range(self.G):
            yl_g = _lin(x_lat_b, self.w_lin[g]).float()
            if self.H_c > 0:
                gp = _lin(u_b, self.w_gate[g])
                up = _lin(u_b, self.w_up[g])
                act = (F.silu(gp) * up).to(self.w_down.dtype)
                ynl_g = _lin(act, self.w_down[g]).float() * s
                yl_g = yl_g + ynl_g
            y_lat = y_lat + w_chart[:, g : g + 1] * yl_g

        y_lat = torch.where(nonzero, y_lat, torch.zeros_like(y_lat))
        acc = _lin(y_lat.to(self.p_out.dtype), self.p_out).float()
        if self.has_w0:
            h0 = _lin(xb.to(self.w0_A.dtype), self.w0_A)
            acc = acc + _lin(h0, self.w0_B).float()
        acc = torch.where(nonzero, acc, torch.zeros_like(acc))
        return acc.to(out_dtype)

    def param_count(self) -> int:
        n = int(
            self.p_in.numel()
            + self.p_out.numel()
            + self.centroids.numel()
            + self.w_lin.numel()
            + self.w_gate.numel()
            + self.w_up.numel()
            + self.w_down.numel()
        )
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n

    def export_tensors(self, prefix: str) -> Dict[str, torch.Tensor]:
        out = {
            f"{prefix}.p_in": self.p_in.detach().cpu(),
            f"{prefix}.p_out": self.p_out.detach().cpu(),
            f"{prefix}.centroids": self.centroids.detach().cpu(),
            f"{prefix}.w_lin": self.w_lin.detach().cpu(),
            f"{prefix}.w_gate": self.w_gate.detach().cpu(),
            f"{prefix}.w_up": self.w_up.detach().cpu(),
            f"{prefix}.w_down": self.w_down.detach().cpu(),
            f"{prefix}.meta_tau": torch.tensor([self.tau], dtype=torch.float32),
        }
        if self.has_w0:
            out[f"{prefix}.w0_A"] = self.w0_A.detach().cpu()
            out[f"{prefix}.w0_B"] = self.w0_B.detach().cpu()
        return out


# ---------------------------------------------------------------------------
# 4. Shootout Op #3: `CRPMOp` (`C-RPM`, Untruncated Router + Exact Mass Conservation)
# ---------------------------------------------------------------------------

class CRPMOp(nn.Module):
    """
    Layer-Aware `C-RPM` Operator (replaces MoE while keeping purified `shared_expert` separate):
      - Evaluates the UNTRUNCATED `E`-way router (`E=256`, `top_k=8`) in FP32 (`exact_m1` parity).
      - Partition of experts into `kept` (nonzero CSR slice `s1 > s0`) and `dropped` (`s1 == s0`):
          * `m_keep(x) = sum_{k: e_k kept} w_k`
          * `m_drop(x) = sum_{k: e_k dropped} w_k`
          * EXACT mass conservation per token: `m_keep(x) + m_drop(x) == 1.0`!
      - Kept routed mass passes through CSR-packed subspace/full-2048 SwiGLU experts (zero atomicAdd).
      - Dropped routed mass `m_drop(x)` passes through closed-form OOD-guarded ridge transport
        `m_drop(x) * (w0_B @ (w0_A @ x))` (and when ALL experts are dropped on a purified soft band,
        `m_drop == 1.0` identically collapses the layer to pure `w0_B @ (w0_A @ x)` with 0 router!).
      - Guarantees `f(0) == 0.0`, `det == 0.0`, `B=N == B=1`, exact `m_keep + m_drop == 1.0`.
    """

    op_kind = "c_rpm"
    replaces_total_nl = False

    def __init__(
        self,
        num_experts: int,
        top_k: int = 8,
        p_in: Optional[torch.Tensor] = None,          # [r_in, D] or None
        p_out: Optional[torch.Tensor] = None,         # [D, r_out] or None
        w_g: Optional[torch.Tensor] = None,           # [M_tot, r_in]
        w_u: Optional[torch.Tensor] = None,           # [M_tot, r_in]
        w_d: Optional[torch.Tensor] = None,           # [r_out, M_tot]
        expert_offsets: Optional[torch.Tensor] = None,# [E + 1] int64
        w0_A: Optional[torch.Tensor] = None,          # [r0, D]
        w0_B: Optional[torch.Tensor] = None,          # [D, r0]
        router_w: Optional[torch.Tensor] = None,      # Optional embedded [E, D] router for standalone export
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.has_experts = (
            w_g is not None and w_u is not None and w_d is not None and expert_offsets is not None and int(w_g.shape[0]) > 0
        )
        self.needs_router = bool(self.has_experts and router_w is None)

        if self.has_experts:
            assert w_g is not None and w_u is not None and w_d is not None and expert_offsets is not None
            self.r_in = int(w_g.shape[1])
            self.D = int(p_in.shape[1]) if p_in is not None else self.r_in
            self.r_out = int(w_d.shape[0])
            self.register_buffer("p_in", p_in.contiguous() if p_in is not None else None)
            self.register_buffer("p_out", p_out.contiguous() if p_out is not None else None)
            self.register_buffer("w_g", w_g.contiguous())
            self.register_buffer("w_u", w_u.contiguous())
            self.register_buffer("w_d", w_d.contiguous())
            self.register_buffer("expert_offsets", expert_offsets.to(torch.int64).contiguous())
            offs = [int(v) for v in expert_offsets.detach().cpu().tolist()]
            self._offs_cpu = offs
            kept_mask = torch.tensor(
                [1.0 if offs[e + 1] > offs[e] else 0.0 for e in range(self.num_experts)],
                dtype=torch.float32,
                device=w_g.device,
            )
            self.register_buffer("kept_mask", kept_mask)
            self.register_buffer("router_w", router_w.contiguous() if router_w is not None else None)
        else:
            self.r_in = 0
            self.D = int(w0_A.shape[1]) if w0_A is not None else 0
            self.r_out = 0
            self._offs_cpu = []
            self.register_buffer("p_in", None)
            self.register_buffer("p_out", None)
            self.register_buffer("w_g", None)
            self.register_buffer("w_u", None)
            self.register_buffer("w_d", None)
            self.register_buffer("expert_offsets", None)
            self.register_buffer("kept_mask", None)
            self.register_buffer("router_w", None)

        self.has_w0 = (w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0)
        if self.has_w0:
            assert w0_A is not None and w0_B is not None
            self.register_buffer("w0_A", w0_A.contiguous())
            self.register_buffer("w0_B", w0_B.contiguous())
        else:
            self.register_buffer("w0_A", None)
            self.register_buffer("w0_B", None)

        self.last_mass_check: Dict[str, float] = {}

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = True) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)

        _lin = (lambda a, w: linear_m1_exact(a, w)) if exact_m1 else F.linear

        # Pure W_0 linear collapse when 0 experts kept (m_drop == 1.0 identically)
        if not self.has_experts:
            self.last_mass_check = {"m_keep_mean": 0.0, "m_drop_mean": 1.0, "max_conservation_err": 0.0}
            if not self.has_w0:
                return torch.zeros((N, D), device=x_flat.device, dtype=out_dtype)
            xb0 = x_flat.to(self.w0_A.dtype)
            return _lin(_lin(xb0, self.w0_A), self.w0_B).to(out_dtype)

        rw = self.router_w if self.router_w is not None else router_w
        assert rw is not None, "CRPMOp requires router_w when has_experts=True"
        rl = linear_m1_exact(x_flat.float(), rw.float()) if exact_m1 else F.linear(x_flat.float(), rw.float())
        K = min(self.top_k, self.num_experts)
        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)  # [N, K] fp32

        # Exact mass conservation split: m_keep + m_drop == 1.0
        km = self.kept_mask[ti]  # [N, K] in {0.0, 1.0}
        m_keep = (tw * km).sum(dim=-1, keepdim=True)        # [N, 1]
        m_drop = (tw * (1.0 - km)).sum(dim=-1, keepdim=True)# [N, 1]
        cons_err = float(((m_keep + m_drop) - 1.0).abs().max().item())
        self.last_mass_check = {
            "m_keep_mean": float(m_keep.mean().item()),
            "m_drop_mean": float(m_drop.mean().item()),
            "max_conservation_err": cons_err,
        }

        xb = x_flat.to(self.w_g.dtype)
        x_lat = _lin(xb, self.p_in) if self.p_in is not None else xb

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
                ge = _lin(xe, self.w_g[s0:s1])
                ue = _lin(xe, self.w_u[s0:s1])
                act = (F.silu(ge) * ue).to(self.w_d.dtype)
                ye = _lin(act, self.w_d[:, s0:s1]).float() * w_s[pos : pos + cnt].unsqueeze(-1)
                y_slots.index_copy_(0, sl_ord, ye)
            pos += cnt

        y_lat = y_slots.view(N, K, self.r_out).sum(dim=1)
        if self.p_out is not None:
            acc = _lin(y_lat.to(self.p_out.dtype), self.p_out).float()
        else:
            acc = y_lat

        if self.has_w0:
            xb0 = x_flat.to(self.w0_A.dtype)
            y0 = _lin(_lin(xb0, self.w0_A), self.w0_B).float()
            acc = acc + m_drop * y0
        return acc.to(out_dtype)

    def param_count(self) -> int:
        n = 0
        if self.has_experts:
            n += int(self.w_g.numel() + self.w_u.numel() + self.w_d.numel())
            if self.p_in is not None:
                n += int(self.p_in.numel())
            if self.p_out is not None:
                n += int(self.p_out.numel())
            if self.router_w is not None:
                n += int(self.router_w.numel())
        if self.has_w0:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n

    def export_tensors(self, prefix: str) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            f"{prefix}.meta_etopk": torch.tensor([self.num_experts, self.top_k], dtype=torch.int64),
        }
        if self.has_experts:
            out[f"{prefix}.w_g"] = self.w_g.detach().cpu()
            out[f"{prefix}.w_u"] = self.w_u.detach().cpu()
            out[f"{prefix}.w_d"] = self.w_d.detach().cpu()
            out[f"{prefix}.expert_offsets"] = self.expert_offsets.detach().cpu()
            if self.p_in is not None:
                out[f"{prefix}.p_in"] = self.p_in.detach().cpu()
            if self.p_out is not None:
                out[f"{prefix}.p_out"] = self.p_out.detach().cpu()
            if self.router_w is not None:
                out[f"{prefix}.router_w"] = self.router_w.detach().cpu()
        if self.has_w0:
            out[f"{prefix}.w0_A"] = self.w0_A.detach().cpu()
            out[f"{prefix}.w0_B"] = self.w0_B.detach().cpu()
        return out


# ---------------------------------------------------------------------------
# 5. Closed-Form FP64 Fitters (Zero SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_sigma_weighted_svd_f64(
    W: torch.Tensor,
    cov_x: Optional[torch.Tensor],
    rank: int,
    ridge_frac: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Exact closed-form covariance-weighted low-rank factorization `W ≈ B @ A` minimizing
    `||(W - B A) Sigma_x^{1/2}||_F^2` in FP64 (zero SGD!).
    If `cov_x is None`, reduces to unweighted exact SVD of `W`.
    Returns `(B: [out, r], A: [r, in], rel_err)`.
    """
    W64 = W.detach().to(dtype=torch.float64, device="cpu")
    m, n = int(W64.shape[0]), int(W64.shape[1])
    r = max(1, min(int(rank), m, n))

    if cov_x is None:
        U, S, Vh = torch.linalg.svd(W64, full_matrices=False)
        sq = torch.sqrt(S[:r].clamp_min(0.0))
        B = U[:, :r] * sq.unsqueeze(0)
        A = sq.unsqueeze(1) * Vh[:r, :]
        denom = float(W64.norm().item()) + 1e-12
        rel = float((W64 - B @ A).norm().item() / denom)
        return B.to(out_dtype).contiguous(), A.to(out_dtype).contiguous(), rel

    C = cov_x.detach().to(dtype=torch.float64, device="cpu")
    C = 0.5 * (C + C.T)
    tr = float(torch.trace(C).item()) / max(1, n)
    lam = max(1e-12, tr * float(ridge_frac))
    evals, evecs = torch.linalg.eigh(C + lam * torch.eye(n, dtype=torch.float64))
    evals = evals.clamp_min(1e-12)
    s_half = torch.sqrt(evals)
    s_inv = 1.0 / s_half
    # M = W @ Sigma^{1/2} = (W @ Q) @ diag(s_half)
    WQ = W64 @ evecs
    M = WQ * s_half.unsqueeze(0)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    sq = torch.sqrt(S[:r].clamp_min(0.0))
    B = U[:, :r] * sq.unsqueeze(0)
    # A = diag(sq) @ Vh[:r] @ diag(s_inv) @ Q^T
    A = ((sq.unsqueeze(1) * Vh[:r, :]) * s_inv.unsqueeze(0)) @ evecs.T
    denom = float(M.norm().item()) + 1e-12
    rel = float((M - (B @ A @ evecs) * s_half.unsqueeze(0)).norm().item() / denom)
    return B.to(out_dtype).contiguous(), A.to(out_dtype).contiguous(), rel


@torch.no_grad()
def fit_interleaved_qgate_lowrank_f64(
    W_qgate: torch.Tensor,
    cov_x: Optional[torch.Tensor],
    num_heads: int,
    head_dim: int,
    rank_q: int,
    rank_gate: int,
    ridge_frac: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[ExactLowRankLinear, Dict[str, float]]:
    r"""
    Preserves Qwen4 FullAttn per-head interleaved `[Q_h, gate_h]` structure (`[num_heads * 2 * head_dim, D]`)!
    Separates `Q` rows and `gate` rows, solves exact $\Sigma_x$-weighted SVD independently for each,
    and re-interleaves `B` into a single drop-in `ExactLowRankLinear` of total rank `rank_q + rank_gate`
    so runtime requires ZERO extra slicing or branching!
    """
    W64 = W_qgate.detach().to(dtype=torch.float64, device="cpu")
    H, dh = int(num_heads), int(head_dim)
    D = int(W64.shape[1])
    assert int(W64.shape[0]) == H * 2 * dh, f"Expected {H*2*dh} rows, got {W64.shape[0]}"
    W_view = W64.view(H, 2, dh, D)
    W_q = W_view[:, 0, :, :].reshape(H * dh, D)
    W_g = W_view[:, 1, :, :].reshape(H * dh, D)

    Bq, Aq, rel_q = fit_sigma_weighted_svd_f64(W_q, cov_x, rank_q, ridge_frac=ridge_frac, out_dtype=out_dtype)
    Bg, Ag, rel_g = fit_sigma_weighted_svd_f64(W_g, cov_x, rank_gate, ridge_frac=ridge_frac, out_dtype=out_dtype)

    rq, rg = int(Aq.shape[0]), int(Ag.shape[0])
    A_comb = torch.cat([Aq, Ag], dim=0).contiguous()  # [rq + rg, D]
    B_comb = torch.zeros((H, 2, dh, rq + rg), dtype=out_dtype)
    B_comb[:, 0, :, :rq] = Bq.view(H, dh, rq)
    B_comb[:, 1, :, rq:] = Bg.view(H, dh, rg)
    B_comb = B_comb.reshape(H * 2 * dh, rq + rg).contiguous()
    return ExactLowRankLinear(B_comb, A_comb), {"rel_q": rel_q, "rel_gate": rel_g, "total_rank": rq + rg}


@torch.no_grad()
def _deterministic_kmeans_sphere_f64(U: torch.Tensor, k: int, iters: int = 12) -> torch.Tensor:
    """100% deterministic farthest-point-seeded spherical k-means in FP64 (zero RNG!)."""
    N, r = int(U.shape[0]), int(U.shape[1])
    k = max(1, min(int(k), N))
    # Seed 0 = sample with largest norm projection along first coordinate (deterministic!)
    norms = torch.linalg.vector_norm(U, dim=-1, keepdim=True).clamp_min(1e-12)
    Un = U / norms
    idxs = [0]
    min_d = torch.full((N,), 1e9, dtype=torch.float64)
    for _ in range(1, k):
        c_last = Un[idxs[-1]]
        d = (2.0 - 2.0 * (Un @ c_last)).clamp_min(0.0)
        min_d = torch.minimum(min_d, d)
        idxs.append(int(torch.argmax(min_d).item()))
    C = Un[idxs].clone()
    for _ in range(iters):
        assign = torch.argmax(Un @ C.T, dim=-1)
        for j in range(k):
            m = assign == j
            if bool(m.any().item()):
                v = Un[m].sum(dim=0)
                nv = float(v.norm().item())
                if nv > 1e-12:
                    C[j] = v / nv
    return C


@torch.no_grad()
def fit_ckern8_f64(
    X: torch.Tensor,  # [N, D]
    Y: torch.Tensor,  # [N, D]
    r_in: int,
    r_out: int,
    G: int = 8,
    K: int = 32,
    r0: int = 64,
    tau: float = 4.0,
    gamma: float = 1.5,
    ridge: float = 1e-2,
    out_dtype: torch.dtype = torch.bfloat16,
) -> CKern8Op:
    """Closed-form FP64 ridge fitter for `CKern8Op` (`>= K` samples per chart enforced)."""
    X64 = X.detach().to(dtype=torch.float64, device="cpu")
    Y64 = Y.detach().to(dtype=torch.float64, device="cpu")
    N, D = int(X64.shape[0]), int(X64.shape[1])

    # Fit low-rank linear skip W_0 first so kernels only model the pure nonlinear residual!
    w0_A: Optional[torch.Tensor] = None
    w0_B: Optional[torch.Tensor] = None
    Y_res = Y64
    if r0 > 0:
        Gxx = (X64.T @ X64) / max(1, N)
        tr = float(torch.trace(Gxx).item()) / max(1, D)
        W0 = torch.linalg.solve(Gxx + max(1e-6, 1e-3 * tr) * torch.eye(D, dtype=torch.float64), (X64.T @ Y64) / max(1, N)).T
        B0, A0, _ = fit_sigma_weighted_svd_f64(W0, Gxx, r0, out_dtype=out_dtype)
        w0_A, w0_B = A0, B0
        Y_res = Y64 - (X64 @ A0.double().T) @ B0.double().T

    # Principal orthonormal input & output bases
    _, _, Vhx = torch.linalg.svd(X64, full_matrices=False)
    p_in64 = Vhx[: min(r_in, D)].contiguous()  # [r_in, D]
    _, _, Vhy = torch.linalg.svd(Y_res, full_matrices=False)
    p_out64 = Vhy[: min(r_out, D)].T.contiguous()  # [D, r_out]

    X_lat = X64 @ p_in64.T  # [N, r_in]
    Y_lat = Y_res @ p_out64  # [N, r_out]
    s = torch.linalg.vector_norm(X_lat, dim=-1, keepdim=True)
    valid = (s.squeeze(-1) > 1e-9)
    X_lat, Y_lat, s = X_lat[valid], Y_lat[valid], s[valid]
    U = X_lat / s
    Y_unit = Y_lat / s  # target for `sum_g w_g (W_g @ phi_g(u))`

    C = _deterministic_kmeans_sphere_f64(U, G, iters=12)  # [G, r_in]
    assign = torch.argmax(U @ C.T, dim=-1)
    w_chart = F.softmax((U @ C.T) * tau, dim=-1)  # [N_v, G]

    anchors = torch.zeros((G, K, int(p_in64.shape[0])), dtype=torch.float64)
    gammas = torch.full((G,), float(gamma), dtype=torch.float32)
    w_kern = torch.zeros((G, int(p_out64.shape[1]), K), dtype=torch.float64)

    for g in range(G):
        mg = assign == g
        Ug = U[mg] if int(mg.sum().item()) >= K else U
        Ag = _deterministic_kmeans_sphere_f64(Ug, K, iters=8)
        anchors[g] = Ag
        wg = w_chart[:, g : g + 1]  # weighted local ridge across all tokens with chart weight w_g
        dist2 = (2.0 - 2.0 * (U @ Ag.T)).clamp_min(0.0)
        Phi = torch.exp(-float(gamma) * dist2) * wg  # [N_v, K]
        H = (Phi.T @ Phi) + float(ridge) * torch.eye(K, dtype=torch.float64)
        rhs = Phi.T @ (Y_unit * wg)
        w_kern[g] = torch.linalg.solve(H, rhs).T

    return CKern8Op(
        p_in=p_in64.to(out_dtype),
        p_out=p_out64.to(out_dtype),
        centroids=C.to(out_dtype),
        anchors=anchors.to(out_dtype),
        gammas=gammas,
        w_kern=w_kern.to(out_dtype),
        tau=tau,
        w0_A=w0_A,
        w0_B=w0_B,
    )


@torch.no_grad()
def fit_cchartswi_f64(
    X: torch.Tensor,  # [N, D]
    Y: torch.Tensor,  # [N, D]
    r_in: int,
    r_out: int,
    G: int = 8,
    H_c: int = 64,
    r0: int = 64,
    tau: float = 4.0,
    ridge: float = 1e-2,
    out_dtype: torch.dtype = torch.bfloat16,
) -> CChartSwiOp:
    r"""Closed-form FP64 ridge fitter for `CChartSwiOp` (`0` SGD, strict $O(\|x\|)$ bound!)."""
    X64 = X.detach().to(dtype=torch.float64, device="cpu")
    Y64 = Y.detach().to(dtype=torch.float64, device="cpu")
    N, D = int(X64.shape[0]), int(X64.shape[1])

    w0_A: Optional[torch.Tensor] = None
    w0_B: Optional[torch.Tensor] = None
    Y_res = Y64
    if r0 > 0:
        Gxx = (X64.T @ X64) / max(1, N)
        tr = float(torch.trace(Gxx).item()) / max(1, D)
        W0 = torch.linalg.solve(Gxx + max(1e-6, 1e-3 * tr) * torch.eye(D, dtype=torch.float64), (X64.T @ Y64) / max(1, N)).T
        B0, A0, _ = fit_sigma_weighted_svd_f64(W0, Gxx, r0, out_dtype=out_dtype)
        w0_A, w0_B = A0, B0
        Y_res = Y64 - (X64 @ A0.double().T) @ B0.double().T

    _, _, Vhx = torch.linalg.svd(X64, full_matrices=False)
    p_in64 = Vhx[: min(r_in, D)].contiguous()
    _, _, Vhy = torch.linalg.svd(Y_res, full_matrices=False)
    p_out64 = Vhy[: min(r_out, D)].T.contiguous()
    ri, ro = int(p_in64.shape[0]), int(p_out64.shape[1])

    X_lat = X64 @ p_in64.T
    Y_lat = Y_res @ p_out64
    s = torch.linalg.vector_norm(X_lat, dim=-1, keepdim=True)
    valid = s.squeeze(-1) > 1e-9
    X_lat, Y_lat, s = X_lat[valid], Y_lat[valid], s[valid]
    U = X_lat / s

    C = _deterministic_kmeans_sphere_f64(U, G, iters=12)
    assign = torch.argmax(U @ C.T, dim=-1)
    w_chart = F.softmax((U @ C.T) * tau, dim=-1)

    w_lin = torch.zeros((G, ro, ri), dtype=torch.float64)
    w_gate = torch.zeros((G, H_c, ri), dtype=torch.float64)
    w_up = torch.zeros((G, H_c, ri), dtype=torch.float64)
    w_down = torch.zeros((G, ro, H_c), dtype=torch.float64)

    for g in range(G):
        mg = assign == g
        Ug = U[mg] if int(mg.sum().item()) >= max(8, H_c) else U
        # Deterministic chart-local PCA directions for gate/up (split even/odd & shifted)
        _, _, Vg = torch.linalg.svd(Ug, full_matrices=False)
        k_avail = int(Vg.shape[0])
        for h in range(H_c):
            w_gate[g, h] = Vg[h % k_avail] * math.sqrt(float(ri))
            w_up[g, h] = Vg[(h + 1) % k_avail] * math.sqrt(float(ri))
        wg = w_chart[:, g : g + 1]
        z_g = F.silu(U @ w_gate[g].T) * (U @ w_up[g].T)  # [N_v, H_c]
        feat = torch.cat([X_lat, s * z_g], dim=-1) * wg  # [N_v, ri + H_c]
        F_dim = ri + H_c
        H_mat = (feat.T @ feat) + float(ridge) * torch.eye(F_dim, dtype=torch.float64)
        rhs = feat.T @ (Y_lat * wg)
        sol = torch.linalg.solve(H_mat, rhs).T  # [ro, ri + H_c]
        w_lin[g] = sol[:, :ri]
        w_down[g] = sol[:, ri:]

    return CChartSwiOp(
        p_in=p_in64.to(out_dtype),
        p_out=p_out64.to(out_dtype),
        centroids=C.to(out_dtype),
        w_lin=w_lin.to(out_dtype),
        w_gate=w_gate.to(out_dtype),
        w_up=w_up.to(out_dtype),
        w_down=w_down.to(out_dtype),
        tau=tau,
        w0_A=w0_A,
        w0_B=w0_B,
    )


# ---------------------------------------------------------------------------
# 6. Mandatory CPU `--smoke` Verification Suite (Plan Verification Item #5)
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    enforce_exact_det(0)
    torch.manual_seed(0)
    D, N = 32, 160
    X = torch.randn(N, D)
    # Synthetic nonlinear degree-1-ish target with f(0) == 0
    W_true = torch.randn(D, D) * 0.25
    Y = X @ W_true.T + 0.15 * (F.silu(X) * (X / (X.norm(dim=-1, keepdim=True) + 1e-6)))

    # 1. ExactLowRankEmbedding + ExactLowRankLMHead (zero dense materialization + exact protected rows)
    V_sz, r = 64, 12
    W_emb = torch.randn(V_sz, D)
    B_e, A_e, _ = fit_sigma_weighted_svd_f64(W_emb, None, r, out_dtype=torch.float32)
    ex_ids = torch.tensor([0, 7, 15], dtype=torch.int64)
    emb = ExactLowRankEmbedding(B_e, A_e.T.contiguous(), exact_ids=ex_ids, exact_rows=W_emb[ex_ids])
    lmh = ExactLowRankLMHead(B_e, A_e.T.contiguous(), exact_ids=ex_ids, exact_rows=W_emb[ex_ids])
    assert not hasattr(emb, "weight") and not hasattr(lmh, "weight"), "Must NOT materialize dense .weight!"
    ids = torch.tensor([[0, 3, 7, 15, 22]])
    e_out = emb(ids, exact_m1=True)
    assert float((e_out[0, 0] - W_emb[0]).abs().max().item()) == 0.0, "Protected embed row not exact!"
    assert float((e_out[0, 2] - W_emb[7]).abs().max().item()) == 0.0, "Protected embed row not exact!"
    h_t = torch.randn(2, 5, D)
    lg_out = lmh(h_t, exact_m1=True)
    lg_ref_ex = F.linear(h_t, W_emb[ex_ids])
    assert float((lg_out[..., ex_ids] - lg_ref_ex).abs().max().item()) < 1e-5, "Protected LM head rows mismatch!"
    assert float((lmh(h_t[:1], exact_m1=True) - lg_out[:1]).abs().max().item()) == 0.0, "LMHead B=2==B=1 fail!"

    # 2. Interleaved [Q_h, gate_h] FullAttn SVD preservation
    H, dh = 4, 4
    W_qg = torch.randn(H * 2 * dh, D)
    cov_x = (X.T @ X) / N
    lr_qg, qg_info = fit_interleaved_qgate_lowrank_f64(W_qg, cov_x, H, dh, rank_q=8, rank_gate=8, out_dtype=torch.float32)
    assert not hasattr(lr_qg, "weight")
    y_qg1 = lr_qg(X[:4], exact_m1=True)
    y_qg2 = lr_qg(X[:1], exact_m1=True)
    assert float((y_qg1[:1] - y_qg2).abs().max().item()) == 0.0

    # 3. C-Kern8, C-ChartSwi, C-RPM: f(0)==0, zero NaN, bounded 3x OOD growth, det==0, B=N==B=1, mass==1.0
    op_k8 = fit_ckern8_f64(X, Y, r_in=16, r_out=16, G=4, K=8, r0=8, out_dtype=torch.float32)
    op_cs = fit_cchartswi_f64(X, Y, r_in=16, r_out=16, G=4, H_c=8, r0=8, out_dtype=torch.float32)

    E, K_tok = 8, 2
    cs_counts = [4, 0, 3, 0, 5, 0, 0, 2]  # 4 kept, 4 dropped experts!
    offs = torch.tensor([0] + [sum(cs_counts[: i + 1]) for i in range(E)], dtype=torch.int64)
    M_tot = int(offs[-1].item())
    rw = torch.randn(E, D)
    op_rpm = CRPMOp(
        num_experts=E,
        top_k=K_tok,
        w_g=torch.randn(M_tot, D) * 0.1,
        w_u=torch.randn(M_tot, D) * 0.1,
        w_d=torch.randn(D, M_tot) * 0.1,
        expert_offsets=offs,
        w0_A=torch.randn(6, D) * 0.1,
        w0_B=torch.randn(D, 6) * 0.1,
        router_w=rw,
    )

    x_test = X[:8]
    x_zero = torch.zeros(3, D)
    for name, op in [("C-Kern8", op_k8), ("C-ChartSwi", op_cs), ("C-RPM", op_rpm)]:
        y0 = op(x_zero, None, exact_m1=True)
        assert not bool(torch.isnan(y0).any().item()), f"{name}: NaN at x=0!"
        assert float(y0.abs().max().item()) == 0.0, f"{name}: f(0) != 0.0 ({y0.abs().max().item()})!"

        y1 = op(x_test, None, exact_m1=True)
        y2 = op(x_test, None, exact_m1=True)
        yb1 = op(x_test[:1], None, exact_m1=True)
        assert float((y1 - y2).abs().max().item()) == 0.0, f"{name}: det != 0.0!"
        assert float((y1[:1] - yb1).abs().max().item()) == 0.0, f"{name}: B=N != B=1!"

        # Bounded OOD growth check at 3x input norm!
        y3x = op(3.0 * x_test, None, exact_m1=True)
        ratio = float(y3x.norm().item() / (y1.norm().item() + 1e-12))
        if name in ("C-Kern8", "C-ChartSwi"):
            assert abs(ratio - 3.0) < 1e-4, f"{name}: violated exact O(||x||) homogeneity (3x ratio={ratio:.6f})!"
        else:
            assert ratio < 12.0 and not bool(torch.isnan(y3x).any().item()), f"{name}: OOD blowup (3x ratio={ratio:.4f})!"

    assert op_rpm.last_mass_check["max_conservation_err"] < 1e-6, f"C-RPM mass conservation failed: {op_rpm.last_mass_check}"
    assert 0.0 < op_rpm.last_mass_check["m_drop_mean"] < 1.0, f"Expected mixed kept/dropped mass: {op_rpm.last_mass_check}"

    print(
        f"[pafc_compress_ops SMOKE PASS] ExactLR Embed/LMHead + Interleaved QGate (rq={qg_info['rel_q']:.3f}, rg={qg_info['rel_gate']:.3f}) "
        f"+ C-Kern8/C-ChartSwi (exact 3.0000x OOD, f(0)=0, 0 NaN) + C-RPM (mass_err={op_rpm.last_mass_check['max_conservation_err']:.1e})!",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    if ap.parse_args().smoke:
        run_smoke()
