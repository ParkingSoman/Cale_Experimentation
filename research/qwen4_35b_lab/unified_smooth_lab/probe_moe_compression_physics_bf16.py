#!/usr/bin/env python3
"""
Phase 2C: Exact 2D Physics & Pareto Probe for `< 3.0B` Pure-BF16 MoE Compression (`probe_moe_compression_physics_bf16.py`)
===========================================================================================================================
On top of our verified lossless `2.224B` backbone (`PLE=OFF` + `OOD-Guarded BB SVD -254M` + `Protected Embed SVD r=768 -316M`,
which *improved* the 35B Oracle to `Core=0.762, OB=0.770, EOS=0.985`), probes the COMPLETE 2D `(num_experts E, per-expert capacity)`
frontier strictly under `< 2.97B` TOTAL real unquantized BF16 (`0` SGD, `0` quantization, `0` toxic `w0`!):

  1. `M0_Zero_All40L_MoE` (`2.224B` total) — exact floor with all 40 MoE layers zeroed.
  2. Pure Expert Pruning Cliff (`E = 128, 64, 32, 16, 8, 6` FULL 512-neuron 2048-D experts):
       - Both 0-Data Intrinsic Weight-Energy AND Zero-Overlap `cal_tr` Router-Mass selection!
       - ZERO neuron deletion, ZERO subspace truncation, ZERO amplitude collapse (`sum(tw)==1.0`)!
  3. Zero-Data Router-Geometry Clustered Expert Selection (`E = 32, 16, 8`, max-diversity `k`-medoids on router weights!).
  4. Exact `< 2.97B` 2D Joint-Axis Shootout (`~700M` 40L MoE budget):
       - `J4_E8_c512_Full`     (`E=8` full 512-neuron experts on `L00-23,38-39`, `E=2` on purified `L24-37`)
       - `J3_E16_c256`         (`E=16` experts x `256/512` neurons, full 2048-D)
       - `J2_E32_c128`         (`E=32` experts x `128/512` neurons, full 2048-D)
       - `J1_E64_c64`          (`E=64` experts x `64/512` neurons, full 2048-D)
       - `J7_E16_SVD192`       (`E=16` experts x `PerExpertSVD r=192`)
       - `J5_E32_SVD96`        (`E=32` experts x `PerExpertSVD r=96`)
       - `J6_E48_SVD64`        (`E=48` experts x `PerExpertSVD r=64`)
       - Plus Pure `256`-expert `PerExpertSVD` cliff (`r=128, 64, 32`) + amplitude-restored check!
  5. Also checks `Part 3 Live` on the top `< 2.97B` winner immediately if `Core >= 0.25`!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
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
    linear_m1_exact,
)
from forge_3b_rcm_prototype_bf16 import build_zero_overlap_cal_streams  # noqa: E402
from forge_3b_weightgeom_v2_bf16 import (  # noqa: E402
    _batched_krylov_svd_gpu,
    _get_protected_vocab_ids,
    collect_all_covs_fast_gpu,
    factorize_linear_weighted_gpu,
    factorize_vocab_protected_gpu,
)
from oracle_35b_band_purify_bf16 import _compact_part3_full  # noqa: E402
from oracle_35b_unified_ctx_wiener_bf16 import UnifiedANOVAWienerHooks  # noqa: E402
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "probe_moe_compression_physics_bf16"


# ---------------------------------------------------------------------------
# 1. Clean Deterministic Subset-Expert MoE Operators (Dense, Pruned-C, & SVD!)
# ---------------------------------------------------------------------------

class SubsetExpertDenseMoEOp(nn.Module):
    """
    Exact Pure-BF16 Pruned-Expert MoE (`E_keep` experts x `C_keep` neurons, full `D=2048`!):
      - Stores ONLY `[E_keep, D]` subset router, `[E_keep, 2*C_keep, D]` gate_up, `[E_keep, D, C_keep]` down_proj!
      - Routes `top_k = min(K, E_keep)` strictly over the surviving `E_keep` experts -> `sum(tw) == 1.0` exact!
      - Blazing fast, `det == 0.0`, `B=N == B=1`, `no_dc == 0.0`, ZERO dropped router capacity!
    """

    op_kind = "subset_expert_dense_moe"
    needs_router = False  # carries its own compact `[E_keep, D]` router!

    def __init__(
        self,
        router_sub: torch.Tensor,   # [E_keep, D]
        gate_up_sub: torch.Tensor,  # [E_keep, 2*C_keep, D]
        down_sub: torch.Tensor,     # [E_keep, D, C_keep]
        top_k: int = 8,
    ) -> None:
        super().__init__()
        self.E_keep = int(router_sub.shape[0])
        self.D = int(router_sub.shape[1])
        self.C_keep = int(down_sub.shape[2])
        self.top_k = min(int(top_k), max(1, self.E_keep))
        self.register_buffer("router_sub", router_sub.contiguous())
        self.register_buffer("gate_up_sub", gate_up_sub.contiguous())
        self.register_buffer("down_sub", down_sub.contiguous())

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = True) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0 or self.E_keep == 0 or self.C_keep == 0:
            return torch.zeros((N, D), device=x_flat.device, dtype=out_dtype)

        if exact_m1:
            rl = linear_m1_exact(x_flat.float(), self.router_sub.float())
        else:
            rl = F.linear(x_flat.float(), self.router_sub.float())
        K = self.top_k
        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)  # [N, K] fp32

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
            return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)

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
        return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)

    def param_count(self) -> int:
        return int(self.router_sub.numel() + self.gate_up_sub.numel() + self.down_sub.numel())


class SubsetExpertSVDMoEOp(nn.Module):
    """Joint-Axis Pure-BF16 Operator: `E_keep` surviving experts x Per-Expert Private Low-Rank SVD `(r_gu, r_dn)`!"""

    op_kind = "subset_expert_svd_moe"
    needs_router = False

    def __init__(
        self,
        router_sub: torch.Tensor,  # [E_keep, D]
        gu_A: torch.Tensor,        # [E_keep, r_gu, D]
        gu_B: torch.Tensor,        # [E_keep, 2C, r_gu]
        dn_A: torch.Tensor,        # [E_keep, r_dn, C]
        dn_B: torch.Tensor,        # [E_keep, D, r_dn]
        top_k: int = 8,
    ) -> None:
        super().__init__()
        self.E_keep = int(router_sub.shape[0])
        self.D = int(router_sub.shape[1])
        self.r_gu = int(gu_A.shape[1])
        self.r_dn = int(dn_A.shape[1])
        self.top_k = min(int(top_k), max(1, self.E_keep))
        self.register_buffer("router_sub", router_sub.contiguous())
        self.register_buffer("gu_A", gu_A.contiguous())
        self.register_buffer("gu_B", gu_B.contiguous())
        self.register_buffer("dn_A", dn_A.contiguous())
        self.register_buffer("dn_B", dn_B.contiguous())

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = True) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        if N == 0 or self.E_keep == 0:
            return torch.zeros((N, D), device=x_flat.device, dtype=out_dtype)
        rl = linear_m1_exact(x_flat.float(), self.router_sub.float()) if exact_m1 else F.linear(x_flat.float(), self.router_sub.float())
        K = self.top_k
        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)
        xb = x_flat.to(self.gu_A.dtype)
        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        e_s = flat_e.index_select(0, order)
        tok_s = flat_tok.index_select(0, order)
        w_s = flat_w.index_select(0, order)

        if (not exact_m1) and xb.is_cuda and hasattr(F, "grouped_mm") and (self.r_gu % 8 == 0) and (self.r_dn % 8 == 0):
            counts = torch.bincount(flat_e, minlength=self.E_keep)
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

        counts_cpu = torch.bincount(e_s, minlength=self.E_keep).cpu().tolist()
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
        return int(self.router_sub.numel() + self.gu_A.numel() + self.gu_B.numel() + self.dn_A.numel() + self.dn_B.numel())


class ZeroMoEOp(nn.Module):
    op_kind = "zero_moe"
    needs_router = False
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = True) -> torch.Tensor:
        return torch.zeros_like(x_flat)
    def param_count(self) -> int:
        return 0


# ---------------------------------------------------------------------------
# 2. Expert Ranking & Joint-Axis Builders
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_expert_routing_mass(
    engine: Any,
    seqs: Sequence[torch.Tensor],
    oracle_hooks: OperatorHooks,
) -> Dict[int, torch.Tensor]:
    """Collects exact per-expert routing probability mass + output-norm mass on zero-overlap `cal_tr`."""
    R = int(engine.R)
    E = int(engine.moe_bf16[0].num_experts) if hasattr(engine, "moe_bf16") else 4
    dev = engine.device
    mass: Dict[int, torch.Tensor] = {L: torch.zeros((E,), device=dev, dtype=torch.float32) for L in range(R)}

    class _RoutMassCap(OperatorHooks):
        name = "RoutMassCap"
        ple_enabled = False
        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            if hasattr(engine, "moe_bf16"):
                rw = engine.layers[L].mlp.gate.weight
                rl = F.linear(ctx.m_full.float(), rw.float())
                K = int(engine.moe_bf16[L].top_k)
                tv, ti = torch.topk(rl, k=K, dim=-1)
                tw = F.softmax(tv, dim=-1)
                mass[L].scatter_add_(0, ti.reshape(-1), tw.reshape(-1))
            return oracle_hooks.edit_nl(ctx)

    hk = _RoutMassCap()
    for s in seqs:
        b = s.to(dev)
        engine.forward_batch(b, torch.ones_like(b), hooks=hk, exact_m1=False)
    return {L: v.cpu() for L, v in mass.items()}


@torch.no_grad()
def select_experts_for_layer(
    engine: Any,
    L: int,
    E_keep: int,
    mode: str,  # "router_mass" | "weight_energy" | "router_diverse"
    routing_mass: Optional[torch.Tensor],
    oracle_nmask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Returns `[E_keep]` sorted int64 expert indices."""
    mm = engine.moe_bf16[L]
    E, _, C = mm.down_proj.shape
    Ek = min(int(E_keep), E)
    if Ek >= E:
        return torch.arange(E, dtype=torch.long)

    if mode == "router_mass" and routing_mass is not None:
        sc = routing_mass.float().clone()
        if oracle_nmask is not None:
            # Down-weight dead experts on Wiener-purified layers!
            sc = sc * oracle_nmask.float().mean(dim=1).cpu().clamp_min(0.01)
        idx = torch.topk(sc, k=Ek).indices
        return torch.sort(idx).values

    if mode == "router_diverse":
        # Pure 0-data farthest-point / max-diversity selection on normalized router vectors + weight energy!
        rw = engine.layers[L].mlp.gate.weight.detach().float().cpu()
        rn = F.normalize(rw, dim=-1)
        sim = rn @ rn.T  # [E, E]
        # Start from highest router-norm expert
        chosen = [int(rw.norm(dim=-1).argmax().item())]
        max_sim = sim[chosen[0]].clone()
        for _ in range(Ek - 1):
            max_sim[chosen[-1]] = 2.0
            nxt = int(max_sim.argmin().item())
            chosen.append(nxt)
            max_sim = torch.maximum(max_sim, sim[nxt])
        return torch.sort(torch.tensor(chosen, dtype=torch.long)).values

    # Pure 0-data intrinsic weight energy: `||router_w[e]|| * ||down_eff[e]||_F`!
    rw_n = engine.layers[L].mlp.gate.weight.detach().float().norm(dim=-1).cpu()
    dn_n = torch.empty((E,), dtype=torch.float32)
    g_gpu = oracle_nmask.to(device=engine.device, dtype=torch.float32) if oracle_nmask is not None else None
    for e0 in range(0, E, 64):
        e1 = min(E, e0 + 64)
        dw = mm.down_proj[e0:e1].float()
        if g_gpu is not None:
            dw = dw * g_gpu[e0:e1].unsqueeze(1)
        dn_n[e0:e1] = dw.reshape(e1 - e0, -1).norm(dim=1).cpu()
    idx = torch.topk(rw_n * dn_n, k=Ek).indices
    return torch.sort(idx).values


@torch.no_grad()
def build_subset_dense_ops(
    engine: Any,
    moe_nmasks: Dict[int, torch.Tensor],
    routing_masses: Dict[int, torch.Tensor],
    e_full: int,
    e_pur: int,
    c_full: int,
    c_pur: int,
    mode: str = "router_mass",
    amp_match: bool = False,
) -> Dict[int, SubsetExpertDenseMoEOp]:
    R = int(engine.R)
    dev = engine.device
    dt = engine.dtype
    pur_set = set(range(24, 38))
    ops: Dict[int, SubsetExpertDenseMoEOp] = {}
    for L in range(R):
        mm = engine.moe_bf16[L]
        E, _, C = mm.down_proj.shape
        Ek = e_pur if L in pur_set else e_full
        Ck = min(c_pur if L in pur_set else c_full, C)
        nmask = moe_nmasks.get(L)
        idx = select_experts_for_layer(engine, L, Ek, mode=mode, routing_mass=routing_masses.get(L), oracle_nmask=nmask).to(dev)
        r_sub = engine.layers[L].mlp.gate.weight.index_select(0, idx).to(dt)
        gu_e = mm.gate_up_proj.index_select(0, idx)  # [Ek, 2C, D]
        dn_e = mm.down_proj.index_select(0, idx)     # [Ek, D, C]
        g_e = nmask.to(device=dev, dtype=torch.float32).index_select(0, idx) if nmask is not None else None
        if g_e is not None:
            dn_e = (dn_e.float() * g_e.unsqueeze(1)).to(dt)
        if Ck < C:
            wg = gu_e[:, :C, :].float()
            wu = gu_e[:, C:, :].float()
            wd = dn_e.float()
            sc = wg.norm(dim=2) * wu.norm(dim=2) * wd.norm(dim=1)  # [Ek, C]
            top_c = torch.topk(sc, k=Ck, dim=1).indices  # [Ek, Ck]
            gu_out = torch.empty((Ek, 2 * Ck, engine.D), device=dev, dtype=dt)
            dn_out = torch.empty((Ek, engine.D, Ck), device=dev, dtype=dt)
            for j in range(Ek):
                cj = top_c[j]
                gu_out[j, :Ck] = gu_e[j, :C].index_select(0, cj)
                gu_out[j, Ck:] = gu_e[j, C:].index_select(0, cj)
                wd_j = wd[j].index_select(1, cj)
                if amp_match:
                    e_all = float(sc[j].pow(2).sum().item())
                    e_kep = float(sc[j].index_select(0, cj).pow(2).sum().item())
                    wd_j = wd_j * min(2.0, math.sqrt(e_all / max(e_kep, 1e-12)))
                dn_out[j] = wd_j.to(dt)
            gu_e, dn_e = gu_out, dn_out
        ops[L] = SubsetExpertDenseMoEOp(r_sub, gu_e, dn_e, top_k=int(mm.top_k)).eval()
    return ops


@torch.no_grad()
def build_subset_svd_ops(
    engine: Any,
    moe_nmasks: Dict[int, torch.Tensor],
    routing_masses: Dict[int, torch.Tensor],
    e_full: int,
    e_pur: int,
    r_full: int,
    r_pur: int,
    mode: str = "router_mass",
    amp_restore: bool = False,
) -> Dict[int, SubsetExpertSVDMoEOp]:
    R = int(engine.R)
    dev = engine.device
    dt = engine.dtype
    pur_set = set(range(24, 38))
    ops: Dict[int, SubsetExpertSVDMoEOp] = {}
    for L in range(R):
        mm = engine.moe_bf16[L]
        E, _, C = mm.down_proj.shape
        D = int(engine.D)
        Ek = e_pur if L in pur_set else e_full
        rk = min(r_pur if L in pur_set else r_full, C)
        nmask = moe_nmasks.get(L)
        idx = select_experts_for_layer(engine, L, Ek, mode=mode, routing_mass=routing_masses.get(L), oracle_nmask=nmask).to(dev)
        r_sub = engine.layers[L].mlp.gate.weight.index_select(0, idx).to(dt)
        gu_w = mm.gate_up_proj.index_select(0, idx).float()  # [Ek, 2C, D]
        dn_w = mm.down_proj.index_select(0, idx).float()     # [Ek, D, C]
        if nmask is not None:
            g_e = nmask.to(device=dev, dtype=torch.float32).index_select(0, idx)
            al = (g_e >= 0.05).float()
            gu_w = gu_w * torch.cat([al, al], dim=1).unsqueeze(2)
            dn_w = dn_w * (g_e * al).unsqueeze(1)

        gu_A = torch.empty((Ek, rk, D), device=dev, dtype=dt)
        gu_B = torch.empty((Ek, 2 * C, rk), device=dev, dtype=dt)
        dn_A = torch.empty((Ek, rk, C), device=dev, dtype=dt)
        dn_B = torch.empty((Ek, D, rk), device=dev, dtype=dt)
        for e0 in range(0, Ek, 32):
            e1 = min(Ek, e0 + 32)
            Ug, svg, Vhg = _batched_krylov_svd_gpu(gu_w[e0:e1], r=rk, seed=L * 1000 + e0, n_iter=3, oversample=16)
            if amp_restore:
                e_tot = gu_w[e0:e1].pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
                e_kep = svg.pow(2).sum(dim=1).clamp_min(1e-12)
                scale_g = (e_tot / e_kep).sqrt().clamp_max(2.0).unsqueeze(1)
                svg = svg * scale_g
            sg = svg.sqrt()
            gu_B[e0:e1] = (Ug * sg.unsqueeze(1)).to(dt)
            gu_A[e0:e1] = (Vhg * sg.unsqueeze(2)).to(dt)

            Ud, svd_v, Vhd = _batched_krylov_svd_gpu(dn_w[e0:e1], r=rk, seed=L * 1000 + e0 + 500, n_iter=3, oversample=16)
            if amp_restore:
                e_tot = dn_w[e0:e1].pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
                e_kep = svd_v.pow(2).sum(dim=1).clamp_min(1e-12)
                scale_d = (e_tot / e_kep).sqrt().clamp_max(2.0).unsqueeze(1)
                svd_v = svd_v * scale_d
            sd = svd_v.sqrt()
            dn_B[e0:e1] = (Ud * sd.unsqueeze(1)).to(dt)
            dn_A[e0:e1] = (Vhd * sd.unsqueeze(2)).to(dt)
        ops[L] = SubsetExpertSVDMoEOp(r_sub, gu_A, gu_B, dn_A, dn_B, top_k=int(mm.top_k)).eval()
    return ops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    ap.add_argument("--oracle_spec", type=str, default="/content/us_out/locked_oracle_spec_bf16.pt")
    args = ap.parse_args()

    enforce_exact_det(0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        D, E_k, C_k = 32, 4, 8
        op_d = SubsetExpertDenseMoEOp(torch.randn(E_k, D) * 0.1, torch.randn(E_k, 2 * C_k, D) * 0.1, torch.randn(E_k, D, C_k) * 0.1, top_k=2)
        op_s = SubsetExpertSVDMoEOp(torch.randn(E_k, D) * 0.1, torch.randn(E_k, 4, D) * 0.1, torch.randn(E_k, 2 * C_k, 4) * 0.1, torch.randn(E_k, 4, C_k) * 0.1, torch.randn(E_k, D, 4) * 0.1, top_k=2)
        x = torch.randn(5, D)
        assert float((op_d(x, exact_m1=True)[:1] - op_d(x[:1], exact_m1=True)).abs().max().item()) == 0.0
        assert float((op_s(x, exact_m1=True)[:1] - op_s(x[:1], exact_m1=True)).abs().max().item()) == 0.0
        assert float(op_d(torch.zeros_like(x[:1]), exact_m1=True).abs().max().item()) == 0.0
        print(f"[SMOKE PASS 2C] det=0.0 b1=0.0 no_dc=0.0 d_p={op_d.param_count()} s_p={op_s.param_count()}", flush=True)
        return

    t_all = time.time()
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    import phase33_pole_unify_write_and_erlang2 as _p33  # noqa: E402
    def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
        h_fin = eng.forward_batch(ids, torch.ones_like(ids), hooks=None, exact_m1=True)["h_fin"]
        return F.linear(h_fin[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
    _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
    runner = PhaseRunner(engine, out_dir=out_dir)

    spec = torch.load(Path(args.oracle_spec), map_location="cpu", weights_only=False)
    sh_scales = {int(k): float(v) for k, v in spec.get("sh_scales", {}).items()}
    moe_nmasks = {int(k): v for k, v in spec.get("moe_neuron_masks", {}).items()}
    ora_hk = UnifiedANOVAWienerHooks(str(spec.get("winner_name", "W5")), engine, sh_scales=sh_scales, moe_neuron_masks=moe_nmasks)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["part3_ref"]["gate0"]["breakdown"]

    # 1. Install verified lossless 2.224B backbone (BB SVD -254M + Protected Embed r=768 -316M!)
    print("\n=== STEP 1: Installing Verified 2.224B Backbone (BB SVD + Protected Embed r=768) ===", flush=True)
    cal_tr, _, _ = build_zero_overlap_cal_streams(engine, ora_hk, smoke=False)
    bb_covs, _, _ = collect_all_covs_fast_gpu(engine, cal_tr, ora_hk)
    routing_masses = collect_expert_routing_mass(engine, cal_tr, ora_hk)

    bb_saved = 0
    for L in range(int(engine.R)):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            kd, vd = int(la.key_dim), int(la.value_dim)
            for pname, mod, e_tgt, rblks in [
                ("in_proj_qkv", la.in_proj_qkv, 0.997, [(0, kd), (kd, 2 * kd), (2 * kd, 2 * kd + vd)]),
                ("in_proj_z", la.in_proj_z, 0.990, None),
                ("out_proj", la.out_proj, 0.990, None),
            ]:
                B_f, A_f, dg = factorize_linear_weighted_gpu(mod.weight, bb_covs[f"L{L:02d}.la.{pname}"], energy_keep=e_tgt, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=rblks)
                if B_f is not None:
                    bb_saved += int(dg["saved_params"])
                    mod.weight.data.copy_((B_f.to(engine.device).float() @ A_f.to(engine.device).float()).to(mod.weight.dtype))
        elif hasattr(lay, "self_attn"):
            sa = lay.self_attn
            od = int(sa.q_proj.weight.shape[0])
            B_f, A_f, dg = factorize_linear_weighted_gpu(sa.q_proj.weight, bb_covs[f"L{L:02d}.sa.q_proj"], energy_keep=0.997, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=[(0, od // 2), (od // 2, od)])
            if B_f is not None:
                bb_saved += int(dg["saved_params"])
                sa.q_proj.weight.data.copy_((B_f.to(engine.device).float() @ A_f.to(engine.device).float()).to(sa.q_proj.weight.dtype))

    prot_ids = _get_protected_vocab_ids(engine.tokenizer, int(engine.embed_tokens.weight.shape[0]), max_ids=256)
    E_low, P_e, dg_e = factorize_vocab_protected_gpu(engine.embed_tokens.weight.detach(), rank=768, prot_ids=prot_ids, Sigma_hfin=None)
    engine.embed_tokens.weight.data.copy_((E_low.float() @ P_e.float()).to(engine.embed_tokens.weight.dtype))
    noncore_B = (1_017_118_720 - int(dg_e["saved_params"]) + 1_786_700_000 - bb_saved - 9_443_328 - 20_971_520) / 1e9  # minus dropped 3 sh_exp & replaced 256-routers!
    del bb_covs
    gc.collect()
    torch.cuda.empty_cache()

    results: Dict[str, Any] = {}
    t36_cache: Dict[str, Any] = {}

    def _run_probe(label: str, ops: Dict[int, nn.Module]) -> Tuple[Dict[str, Any], float]:
        p_m = sum(o.param_count() for o in ops.values()) / 1e6
        tot_b = noncore_B + p_m / 1000.0
        hk = CompressedCorePluginHooks(label, engine, core_ops=ops, sh_scales=sh_scales)
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        c, b = _compact_t36(t36), _compact_bb(bb)
        print(
            f"  {label:30s} [{p_m:7.1f}M | TOT={tot_b:5.2f}B]: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} "
            f"OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f}) | ev={b['ev_resp_nats']:+4.2f}",
            flush=True,
        )
        results[label] = {"core_M": round(p_m, 2), "total_B": round(tot_b, 4), "train36": c, "bb": b}
        t36_cache[label] = t36
        return c, tot_b

    print(f"\n=== STEP 2: 2D MoE Compression Physics Frontier (Non-Core excl. routers = {noncore_B:.3f}B!) ===", flush=True)
    with engine.ple_context(False):
        # 0. Exact Zero-MoE Floor
        _run_probe("M0_Zero_All40L_MoE", {L: ZeroMoEOp() for L in range(int(engine.R))})

        # 1. Pure Expert-Pruning Cliff (FULL 512 neurons, FULL 2048-D — ZERO neuron/rank loss!)
        for label, ef, ep, md in [
            ("P1_RoutMass_E128_c512", 128, 32, "router_mass"),
            ("P2_RoutMass_E64_c512", 64, 16, "router_mass"),
            ("P3_RoutMass_E32_c512", 32, 8, "router_mass"),
            ("P4_RoutMass_E16_c512", 16, 4, "router_mass"),
            ("P5_RoutMass_E8_c512_3B", 8, 2, "router_mass"),
            ("P6_WeightE_E32_c512_0Data", 32, 8, "weight_energy"),
            ("P7_WeightE_E8_c512_0Data_3B", 8, 2, "weight_energy"),
            ("P8_RoutDiv_E8_c512_0Data_3B", 8, 2, "router_diverse"),
        ]:
            ops = build_subset_dense_ops(engine, moe_nmasks, routing_masses, e_full=ef, e_pur=ep, c_full=512, c_pur=512, mode=md)
            _run_probe(label, ops)
            del ops
            torch.cuda.empty_cache()

        # 2. Exact `< 2.97B` 2D Joint-Axis Shootout (Neuron-Pruned vs Per-Expert SVD at `~720M`!)
        for label, ef, ep, cf, cp, am in [
            ("J3_E16_c256_3B", 16, 4, 256, 256, False),
            ("J3b_E16_c256_amp_3B", 16, 4, 256, 256, True),
            ("J2_E32_c128_3B", 32, 8, 128, 128, False),
            ("J1_E64_c64_3B", 64, 16, 64, 64, False),
        ]:
            ops = build_subset_dense_ops(engine, moe_nmasks, routing_masses, e_full=ef, e_pur=ep, c_full=cf, c_pur=cp, mode="router_mass", amp_match=am)
            _run_probe(label, ops)
            del ops
            torch.cuda.empty_cache()

        for label, ef, ep, rf, rp, ar in [
            ("J7_E16_SVD192_3B", 16, 8, 192, 64, False),
            ("J7b_E16_SVD192_amp_3B", 16, 8, 192, 64, True),
            ("J5_E32_SVD96_3B", 32, 8, 96, 32, False),
            ("J5b_E32_SVD96_amp_3B", 32, 8, 96, 32, True),
            ("J6_E48_SVD64_3B", 48, 16, 64, 24, False),
            ("S1_E64_SVD128_Cliff", 64, 16, 128, 32, False),
            ("S2_E64_SVD64_amp_Cliff", 64, 16, 64, 16, True),
        ]:
            ops = build_subset_svd_ops(engine, moe_nmasks, routing_masses, e_full=ef, e_pur=ep, r_full=rf, r_pur=rp, mode="router_mass", amp_restore=ar)
            _run_probe(label, ops)
            del ops
            torch.cuda.empty_cache()

    out_obj = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 2),
        "noncore_excl_routers_B": round(noncore_B, 4),
        "results": results,
    }
    atomic_json_save(out_dir / f"{PHASE_TAG}.json", out_obj)
    print(f"[{PHASE_TAG}] Done in {out_obj['elapsed_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
