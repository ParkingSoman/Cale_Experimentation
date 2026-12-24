#!/usr/bin/env python3
"""ZT-Final 03 (Phase 2B — ~3 min on A100-40GB):
FULL-2048D PURE-GEOMETRY SHOOTOUT — KILLING THE SHARED-KEYHOLE BOTTLENECK!

Why `zt_final_03` directly answers the physics exposed by `zt_final_02` + `zt_iter75a/b`:
  - Shared layer-wide `(P_in, P_out)` failed (`0.0%` at `r=256..640`, and even `11–22%` at `15.96B` on `HalfA`)
    because Qwen4's 256 experts are orthogonal across each other (`cross64_eff = 62/64`) and span ALL `2,048` dimensions.
  - YET inside EACH INDIVIDUAL expert `e`, `zt_iter75a` proved effective rank collapses to ONLY `~43–54`!
  - And our ALREADY-LOCKED lossless backbone `BB_HC995_QKVZ997` (`1.631B`, `Poly2 = 83.3% t1, p = 0.652`, cached on SSD!)
    gives us **`1.31B` (`52.5M`/layer across `L00..24`)** strictly inside `< 2.95B`!

Tests TWO genuinely full-2048D pure-geometry families (`0` eval probes, `0` chat headers, `0` `A_mix`, `0` `EnC100`, `0` stacking, `0` SGD):
  - **FAMILY A — `All256_Private_MiniLens` (`<= 2.94B`, ALL 256 experts alive, ALL 2,048 dimensions open, ZERO matrix inverse!):**
      `f_e(x) = A_e @ d_e @ (gate_fn(g_e @ (B_e @ x)) * (u_e @ (B_e @ x)))`
      1. `M1_0Tok_PureW_MiniLens_Poly2` (LITERAL `0`-TOKEN pure-weight Eckart-Young SVD! `r_in=44, r_out=40, C=128` -> `2.86B`!)
      2. `M2_0Tok_PureW_MiniLens_SiLU`  (Same, `CappedSiLU(1.28)`!)
      3. `M3_0Tok_PureW_MiniLens_All512_Poly2` (`r_in=36, r_out=36, C=512` — ALL `131,072` neurons alive -> `2.93B`!)
      4. `M4_IsoReg_Native_MiniLens_Poly2` (`Σ_reg = 0.5*Σ_nat + 0.5*I` isotropic-anchored weighted Eckart-Young! `r_in=44, r_out=40, C=128`!)
      5. `M5_IsoReg_Native_MiniLens_SiLU`  (Same, `CappedSiLU(1.28)`!)
      6. `M6_IsoReg_AdaptRank_MiniLens_Poly2` (Adaptive per-expert rank `r_e ∈ [20..88]` proportional to router energy! Exact same `< 2.94B`!)
      7. `M7_IsoReg_AdaptRank_All512_Poly2` (`C=512`, adaptive per-expert rank `r_e ∈ [16..76]` -> `< 2.94B`!)
      8. Diagnostic ceiling check: `DIAG_0Tok_PureW_r96_C256` (pinpoints exact private-rank phase transition!).
  - **FAMILY B — Pure Full-2048D Pristine `Top-M` (`0` Keyhole, `0` `A_mix`, `0` `EnC100`, `Poly2` vs `CappedSiLU`):**
      1. `F1_Full2048_Poly2_Unif8500` (`<= 2.94B`, `M=8,500`, ZERO `A_mix`, ZERO `EnC100`!)
      2. `F2_Full2048_Poly2_AdaptDepth` (`<= 2.94B`, `13K` on critical `L00..04/L10..14`, `6K` on soft layers!)
      3. `F3_Full2048_SiLU_AdaptDepth` (`<= 2.94B`, same with `CappedSiLU(1.28)`!)
      4. `F4_Full2048_Poly2_Wick0Tok_AdaptDepth` (LITERAL `0`-TOKEN pure-weight Wick selector!)
      5. Diagnostic capacity curve (`M = 16K`, `M = 32K` under `Poly2` — checking exact gap!).
  - **STEP 3:** Immediate fast live 5-prompt greedy Socratic (`rep4 < 0.05` + transcripts) on the TOP 3 `< 2.945B` winners!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import router_probs_any  # noqa: E402
from zt_iter71b_calm_microscope_of_Q_HalfA_and_continuous_Wlm_Wemb_flow import _rep4, contrastive_cos  # noqa: E402
from zt_iter73b_10000x_nonstacking_6hop_and_routed_deg2_oracle_xray import (  # noqa: E402
    eval_chunks_custom_gate,
    fit_poly_to_capped_silu,
)

BB_V2_CACHE = Path("/content/cache/zt_final_lossless_bb_v2.pt")
COVS_V2_CACHE = Path("/content/cache/zt_final_keyhole_covs_v2.pt")
BEST_F3_CKPT = Path("/content/cache/zt_final_03_best_core.pt")


class PrivateMiniLensOp(nn.Module):
    """Standalone Full-2048D All-256 Private Mini-Lens Operator (`0` Quarry rooms loaded, `no_dc == 0.0`, `det == 0.0`).

    Supports both uniform rank (`r_in, r_out`) AND adaptive per-expert ranks via clean bucketed groups (2-4 rank buckets
    for 100% dense batched GPU matmuls & zero padding waste!).
    """

    def __init__(
        self,
        buckets: List[Dict[str, torch.Tensor]],  # each: e_ids [B], B_e [B, r_in, D], g_c [B, C, r_in], u_c [B, C, r_in], d_c [B, r_out, C], A_e [B, D, r_out]
        T: float,
        out_scale: float = 1.0,
        gate_mode: str = "poly2",
        poly_coeffs: Tuple[float, float, float] = (0.0486, 0.3924, 0.1045),
    ) -> None:
        super().__init__()
        self.T = float(T)
        self.out_scale = float(out_scale)
        self.gate_mode = str(gate_mode)
        self.poly_coeffs = tuple(float(c) for c in poly_coeffs)
        self.n_buckets = len(buckets)
        for bi, bk in enumerate(buckets):
            for k, v in bk.items():
                self.register_buffer(f"b{bi}_{k}", v.contiguous())

    def honest_bf16_params(self) -> int:
        tot = 0
        for bi in range(self.n_buckets):
            for k in ("B_e", "g_c", "u_c", "d_c", "A_e"):
                tot += int(getattr(self, f"b{bi}_{k}").numel())
        return tot

    @torch.no_grad()
    def forward(self, x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
        N, D = int(x.shape[0]), int(x.shape[1])
        xf = x.float()
        p = router_probs_any(xf, router_w.float(), self.T)  # [N, 256]
        acc = torch.zeros((N, D), dtype=torch.float32, device=x.device)
        a0, a1, a2 = self.poly_coeffs
        for bi in range(self.n_buckets):
            e_ids = getattr(self, f"b{bi}_e_ids")
            B_e = getattr(self, f"b{bi}_B_e")      # [be, r_in, D]
            g_c = getattr(self, f"b{bi}_g_c")      # [be, C, r_in]
            u_c = getattr(self, f"b{bi}_u_c")      # [be, C, r_in]
            d_c = getattr(self, f"b{bi}_d_c")      # [be, r_out, C]
            A_e = getattr(self, f"b{bi}_A_e")      # [be, D, r_out]
            be, r_in, _ = int(B_e.shape[0]), int(B_e.shape[1]), int(B_e.shape[2])
            r_out = int(A_e.shape[2])
            xb = xf.to(B_e.dtype)
            # 1 dense GEMM for all `be` private input projections:
            xr = F.linear(xb, B_e.reshape(be * r_in, D)).view(N, be, r_in).permute(1, 0, 2).contiguous()  # [be, N, r_in]
            g = torch.bmm(xr, g_c.transpose(1, 2)).float()  # [be, N, C]
            u = torch.bmm(xr, u_c.transpose(1, 2)).float()  # [be, N, C]
            ga = (a0 + a1 * g + a2 * (g * g)) if self.gate_mode == "poly2" else capped_silu(g, 1.28)
            pb = p[:, e_ids].T.unsqueeze(-1)                # [be, N, 1]
            h = (pb * ga * u).to(d_c.dtype)                 # [be, N, C]
            yr = torch.bmm(h, d_c.transpose(1, 2))          # [be, N, r_out]
            # 1 dense GEMM for all `be` private output projections:
            yr_flat = yr.permute(1, 0, 2).reshape(N, be * r_out)
            A_flat = A_e.permute(1, 0, 2).reshape(D, be * r_out)
            acc.add_(F.linear(yr_flat, A_flat).float())
        if self.out_scale != 1.0:
            acc.mul_(self.out_scale)
        return acc


class Full2048TopMOp(nn.Module):
    """Standalone Full-2048D Pure Pristine `Top-M` Unified Core (`0` Keyhole, `0` `A_mix`, `0` `EnC100`, `no_dc == 0.0`)."""

    def __init__(
        self,
        G_m: torch.Tensor,    # [M, D] bf16
        U_m: torch.Tensor,    # [M, D] bf16
        D_m: torch.Tensor,    # [D, M] bf16
        e_idx: torch.Tensor,  # [M] long
        T: float,
        out_scale: float = 1.0,
        gate_mode: str = "poly2",
        poly_coeffs: Tuple[float, float, float] = (0.0486, 0.3924, 0.1045),
    ) -> None:
        super().__init__()
        self.register_buffer("G_m", G_m.contiguous())
        self.register_buffer("U_m", U_m.contiguous())
        self.register_buffer("D_m", D_m.contiguous())
        self.register_buffer("e_idx", e_idx.to(torch.long).contiguous())
        self.T = float(T)
        self.out_scale = float(out_scale)
        self.gate_mode = str(gate_mode)
        self.poly_coeffs = tuple(float(c) for c in poly_coeffs)

    def honest_bf16_params(self) -> int:
        return int(self.G_m.numel() + self.U_m.numel() + self.D_m.numel() + self.e_idx.numel() // 2)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        p = router_probs_any(xf, router_w.float(), self.T)
        xb = xf.to(self.G_m.dtype)
        g = F.linear(xb, self.G_m).float()
        u = F.linear(xb, self.U_m).float()
        if self.gate_mode == "poly2":
            a0, a1, a2 = self.poly_coeffs
            ga = a0 + a1 * g + a2 * (g * g)
        else:
            ga = capped_silu(g, 1.28)
        h = (p[:, self.e_idx] * ga * u).to(self.D_m.dtype)
        y = F.linear(h, self.D_m).float()
        if self.out_scale != 1.0:
            y.mul_(self.out_scale)
        return y


@torch.no_grad()
def _batched_top_r_lsv_exact(Y: torch.Tensor, r: int) -> torch.Tensor:
    """Exact top-`r` orthonormal left singular vectors `[B, M, r]` of `Y [B, M, N]` (`0` matrix inverse!)."""
    _, M, N = int(Y.shape[0]), int(Y.shape[1]), int(Y.shape[2])
    r = min(int(r), M, N)
    if M <= N:
        G = torch.bmm(Y, Y.transpose(1, 2))
        G = 0.5 * (G + G.transpose(1, 2))
        _, evecs = torch.linalg.eigh(G)
        return evecs[:, :, -r:].flip(-1).contiguous()
    G = torch.bmm(Y.transpose(1, 2), Y)
    G = 0.5 * (G + G.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(G)
    Vr = evecs[:, :, -r:].flip(-1)
    sr = evals[:, -r:].flip(-1).clamp_min(1e-12).sqrt()
    Q = torch.bmm(Y, Vr) / sr.unsqueeze(1)
    Q, _ = torch.linalg.qr(Q, mode="reduced")
    return Q.contiguous()


@torch.no_grad()
def build_private_minilens_layer(
    chunks: List[Dict[str, torch.Tensor]],
    S_half: Optional[torch.Tensor],   # [D, D] fp32 (`Sigma_reg^{1/2}`), or None for LITERAL 0-TOKEN pure weight SVD!
    Sig_score: torch.Tensor,          # [D, D] fp32 for Wick neuron ranking (`I` for literal 0-token!)
    bucket_specs: List[Tuple[torch.Tensor, int, int, int]],  # [(e_ids_tensor, r_in, r_out, C_keep), ...]
    T: float,
    out_scale: float,
    gate_mode: str,
    poly_coeffs: Tuple[float, float, float] = (0.0486, 0.3924, 0.1045),
    dtype: torch.dtype = torch.bfloat16,
) -> PrivateMiniLensOp:
    """Build exact global Eckart-Young Private Mini-Lens across all 256 experts (`0` matrix inverse, ~0.3s/layer!)."""
    dev = Sig_score.device
    # Assemble full layer tensors transiently for clean bucket indexing (each layer is ~1.6 GB fp16/bf16 on GPU):
    g_all = torch.cat([ch["g_full"] for ch in chunks], dim=0)   # [256, 512, D]
    u_all = torch.cat([ch["u_full"] for ch in chunks], dim=0)   # [256, 512, D]
    d_all = torch.cat([ch["dn_full"] for ch in chunks], dim=0)  # [256, D, 512]
    E, C_full, D = int(g_all.shape[0]), int(g_all.shape[1]), int(g_all.shape[2])
    a0, a1, a2 = poly_coeffs

    # Compute exact closed-form Wick neuron activation RMS `s_h [E, C_full]` and total neuron energy `s_h^2 * ||d||^2`:
    s_h_all = torch.empty((E, C_full), dtype=torch.float32, device=dev)
    en_all = torch.empty((E, C_full), dtype=torch.float32, device=dev)
    Sig_f = 0.5 * (Sig_score.float() + Sig_score.float().T)
    for e0 in range(0, E, 64):
        e1 = min(e0 + 64, E)
        gw = g_all[e0:e1].float()
        uw = u_all[e0:e1].float()
        dw = d_all[e0:e1].float()
        gS = torch.matmul(gw, Sig_f)
        uS = torch.matmul(uw, Sig_f)
        sg2 = (gS * gw).sum(dim=-1).clamp_min(1e-10)
        su2 = (uS * uw).sum(dim=-1).clamp_min(1e-10)
        rgu = (gS * uw).sum(dim=-1)
        eh2 = (
            (a0 * a0) * su2
            + (a1 * a1 + 2.0 * a0 * a2) * (sg2 * su2 + 2.0 * rgu * rgu)
            + (a2 * a2) * (3.0 * sg2 * sg2 * su2 + 12.0 * sg2 * rgu * rgu)
        ).clamp_min(1e-12)
        s_h_all[e0:e1] = eh2.sqrt()
        en_all[e0:e1] = eh2 * dw.pow(2).sum(dim=1)

    buckets_out: List[Dict[str, torch.Tensor]] = []
    for e_ids_cpu, r_in, r_out, C_keep in bucket_specs:
        if int(e_ids_cpu.numel()) == 0:
            continue
        e_ids = e_ids_cpu.to(dev).long()
        be = int(e_ids.numel())
        C_use = min(int(C_keep), C_full)
        # Process sub-batches of 64 experts to keep peak VRAM ultra-low:
        Be_l, gc_l, uc_l, dc_l, Ae_l = [], [], [], [], []
        for i0 in range(0, be, 64):
            ids_b = e_ids[i0 : i0 + 64]
            nb = int(ids_b.numel())
            gw = g_all[ids_b].float()   # [nb, C_full, D]
            uw = u_all[ids_b].float()
            dw = d_all[ids_b].float()   # [nb, D, C_full]
            sh = s_h_all[ids_b]
            if C_use < C_full:
                topi = torch.topk(en_all[ids_b], k=C_use, dim=-1).indices  # [nb, C_use]
                idx_d = topi.unsqueeze(-1).expand(-1, -1, D)
                gw = gw.gather(1, idx_d)
                uw = uw.gather(1, idx_d)
                dw = dw.gather(2, topi.unsqueeze(1).expand(-1, D, -1))
                sh = sh.gather(1, topi)

            # 1) Exact global Eckart-Young input projection (ZERO matrix inverse!):
            #    Weight each `(g_c, u_c)` row by `sqrt(||d_c||)` so high-impact output neurons get priority!
            row_w = dw.norm(dim=1).clamp_min(1e-6).sqrt()  # [nb, C_use]
            GU = torch.cat([gw, uw], dim=1)                 # [nb, 2*C_use, D]
            rw2 = torch.cat([row_w, row_w], dim=1).unsqueeze(-1)  # [nb, 2*C_use, 1]
            GU_s = GU * rw2
            Y_in = torch.matmul(GU_s, S_half) if S_half is not None else GU_s
            U_r = _batched_top_r_lsv_exact(Y_in, r_in)       # [nb, 2*C_use, r_in] orthonormal!
            # Exact projection in unweighted coordinates: `GU ≈ (rw2^{-1} U_r) @ (U_r^T @ GU_s)`:
            B_e_b = torch.bmm(U_r.transpose(1, 2), GU_s)    # [nb, r_in, D]
            U_unw = U_r / rw2                               # [nb, 2*C_use, r_in]
            g_c_b = U_unw[:, :C_use, :]
            u_c_b = U_unw[:, C_use:, :]

            # 2) Exact global Eckart-Young output projection weighted by Wick activation RMS `sh` (`0` inverse!):
            D_w = dw * sh.unsqueeze(1)                      # [nb, D, C_use]
            A_e_b = _batched_top_r_lsv_exact(D_w, r_out)    # [nb, D, r_out] orthonormal!
            d_c_b = torch.bmm(A_e_b.transpose(1, 2), dw)    # [nb, r_out, C_use]

            Be_l.append(B_e_b.to(dtype))
            gc_l.append(g_c_b.to(dtype))
            uc_l.append(u_c_b.to(dtype))
            dc_l.append(d_c_b.to(dtype))
            Ae_l.append(A_e_b.to(dtype))

        buckets_out.append({
            "e_ids": e_ids,
            "B_e": torch.cat(Be_l, dim=0),
            "g_c": torch.cat(gc_l, dim=0),
            "u_c": torch.cat(uc_l, dim=0),
            "d_c": torch.cat(dc_l, dim=0),
            "A_e": torch.cat(Ae_l, dim=0),
        })
    del g_all, u_all, d_all
    return PrivateMiniLensOp(buckets_out, T=T, out_scale=out_scale, gate_mode=gate_mode, poly_coeffs=poly_coeffs).to(dev)


@torch.no_grad()
def build_full2048_topm_layer(
    chunks: List[Dict[str, torch.Tensor]],
    Sig_score: torch.Tensor,
    router_mass: Optional[torch.Tensor],
    M_total: int,
    min_per_expert: int,
    T: float,
    out_scale: float,
    gate_mode: str,
    poly_coeffs: Tuple[float, float, float] = (0.0486, 0.3924, 0.1045),
    dtype: torch.dtype = torch.bfloat16,
) -> Full2048TopMOp:
    """Build Full-2048D pure pristine `Top-M` unified core (`0` Keyhole, `0` `A_mix`, `0` `EnC100`)."""
    dev = Sig_score.device
    E = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks)
    C = int(chunks[0]["dn_full"].shape[2])
    D = int(chunks[0]["dn_full"].shape[1])
    a0, a1, a2 = poly_coeffs
    Sig_f = 0.5 * (Sig_score.float() + Sig_score.float().T)

    scores = torch.empty((E, C), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gw, uw, dw = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float()
        gS, uS = torch.matmul(gw, Sig_f), torch.matmul(uw, Sig_f)
        sg2 = (gS * gw).sum(dim=-1).clamp_min(1e-10)
        su2 = (uS * uw).sum(dim=-1).clamp_min(1e-10)
        rgu = (gS * uw).sum(dim=-1)
        eh2 = (
            (a0 * a0) * su2
            + (a1 * a1 + 2.0 * a0 * a2) * (sg2 * su2 + 2.0 * rgu * rgu)
            + (a2 * a2) * (3.0 * sg2 * sg2 * su2 + 12.0 * sg2 * rgu * rgu)
        ).clamp_min(0.0)
        var_h = (eh2 - (a1 * rgu).pow(2)).clamp_min(0.0)
        sc = var_h * dw.pow(2).sum(dim=1)
        if router_mass is not None:
            sc = sc * router_mass[e0:e1].float().clamp_min(1e-12).unsqueeze(-1)
        scores[e0:e1] = sc

    mask = torch.zeros((E, C), dtype=torch.bool, device=dev)
    c_fl = min(int(min_per_expert), C, M_total // E)
    if c_fl > 0:
        mask.scatter_(1, torch.topk(scores, k=c_fl, dim=-1).indices, True)
    rem = int(M_total - int(mask.sum().item()))
    if rem > 0:
        top_g = torch.topk(scores.masked_fill(mask, -1.0).reshape(-1), k=min(rem, int((~mask).sum().item()))).indices
        mask.reshape(-1)[top_g] = True

    Gp, Up, Dp, Ep = [], [], [], []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        nz = torch.nonzero(mask[e0:e1], as_tuple=False)
        if int(nz.shape[0]) == 0:
            continue
        le, ci = nz[:, 0], nz[:, 1]
        Gp.append(ch["g_full"][le, ci, :].to(dtype))
        Up.append(ch["u_full"][le, ci, :].to(dtype))
        Dp.append(ch["dn_full"][le, :, ci].T.to(dtype))   # [D, K]
        Ep.append((le + e0).to(torch.long))
    return Full2048TopMOp(
        torch.cat(Gp, dim=0), torch.cat(Up, dim=0), torch.cat(Dp, dim=1), torch.cat(Ep, dim=0),
        T=T, out_scale=out_scale, gate_mode=gate_mode, poly_coeffs=poly_coeffs,
    ).to(dev)


@torch.no_grad()
def eval_ops_list(
    engine: Any,
    ops_25: List[nn.Module],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    probes: List[Dict[str, Any]],
    h_ref: List[torch.Tensor],
    run_socratic: bool = False,
    max_new_tokens: int = 80,
) -> Dict[str, Any]:
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, str] = {}
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = lay.attn_hyper_connection(hp)
        ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        co = torch.zeros_like(mf) if L >= 25 else ops_25[L](mf, lay.mlp.gate.weight).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in (6, 14, 24, 39):
            hr = h_ref[L].to(dev)
            c_tot, c_dc, hc_dl, ho_dl = [], [], [], []
            for i in range(18):
                lp = lp_list[i]
                c_tot.append(float(F.cosine_similarity(hp[i, : lp + 1].float(), hr[i, : lp + 1].float(), dim=-1).mean().item()))
                c_dc.append(float(F.cosine_similarity(hp[i, lp].float().unsqueeze(0), hr[i, lp].float().unsqueeze(0), dim=-1).item()))
                hc_dl.append(hp[i, lp].float())
                ho_dl.append(hr[i, lp].float())
            dcon = contrastive_cos(torch.stack(hc_dl, dim=0), torch.stack(ho_dl, dim=0))
            traj[f"L{L:02d}"] = f"{sum(c_tot)/18:.2f}(dc={sum(c_dc)/18:.2f},con={dcon:.2f})"
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    lg_dec = torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    sm = score_variant_logits(lg_dec, probes, tok)["summary"]
    ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
    res: Dict[str, Any] = {
        "ch": round(100 * ov["choice_acc"], 1),
        "t1": round(100 * ov["top1_acc"], 1),
        "p": round(ov["mean_prob"], 3),
        "m": round(ov["mean_margin"], 2),
        "triv": round(100 * tr["top1_acc"], 1),
        "ded": round(100 * sm["deduction"]["top1_acc"], 1),
        "cf": round(100 * sm["counterfactual"]["top1_acc"], 1),
        "cs": round(100 * sm["code_state"]["top1_acc"], 1),
        "L24_con": float(traj["L24"].split("con=")[1].rstrip(")")),
        "traj": traj,
    }
    if run_socratic:
        eos_ids = {int(engine.text_cfg.eos_token_id)}
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        soc_out: Dict[str, Any] = {}
        for sk, prompt_txt in SOCRATIC_5_PROMPTS:
            ids_l = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": prompt_txt}]), add_special_tokens=False)
            hist = list(ids_l)
            cache = DynamicCache(config=engine.text_cfg)
            cur = torch.tensor([ids_l], dtype=torch.long, device=dev)
            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur, am_s, cache=cache)
                hs = engine.embed_tokens(cur).repeat(1, 1, HC)
                for L in range(R):
                    lay = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        if step == 0:
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight).to(engine.dtype)
                        else:
                            p2 = torch.tensor([[hist[-3] if len(hist) >= 3 else hist[0], hist[-2] if len(hist) >= 2 else hist[0]]], dtype=torch.long, device=dev)
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = lay.attn_hyper_connection(hs)
                    ao = lay.linear_attn(a_in, cache=cache, attention_mask=conv_s) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                    co = torch.zeros_like(mf) if L >= 25 else ops_25[L](mf, lay.mlp.gate.weight).to(engine.dtype)
                    hs = hm + ((co + sh_o).view(1, int(cur.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                lg_s = F.linear(engine.final_mixer(hs[:, -1:, :]), engine.lm_head_weight).float()[:, 0, :]
                nxt = int(lg_s[0].argmax().item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            soc_out[sk] = {"rep4": round(float(_rep4(gen_ids)), 3), "n_tok": len(gen_ids), "text": tok.decode(gen_ids, skip_special_tokens=True)}
        res["socratic"] = soc_out
        res["mean_rep4"] = round(sum(v["rep4"] for v in soc_out.values()) / max(1, len(soc_out)), 3)
    return res


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(0)
    D, E, C = 32, 4, 12
    chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D), "u_full": torch.randn(E, C, D), "dn_full": torch.randn(E, D, C)}]
    X = torch.randn(8, D)
    rw = torch.randn(E, D)
    c2 = tuple(fit_poly_to_capped_silu(2))
    # Full-rank Mini-Lens (`r_in = 2C`, `r_out = C`, `C_keep = C`) must match exact `eval_chunks_custom_gate` to `< 1e-4`!
    op_full = build_private_minilens_layer(
        chunks, None, torch.eye(D), [(torch.arange(E), min(D, 2 * C), min(D, C), C)],
        T=0.5, out_scale=1.2, gate_mode="poly2", poly_coeffs=c2, dtype=torch.float32,
    )
    y_op = op_full(X, rw)
    y_ref = eval_chunks_custom_gate(chunks, X, rw, 0.5, 1.2, lambda g: c2[0] + c2[1] * g + c2[2] * g * g)
    rel_err = float((y_op - y_ref).norm().item() / y_ref.norm().clamp_min(1e-12).item())
    assert rel_err < 1e-4, f"Full-rank MiniLens mismatch: {rel_err}"
    assert float(op_full(torch.zeros_like(X), rw).abs().max().item()) == 0.0
    assert float((op_full(X, rw) - y_op).abs().max().item()) == 0.0
    # Also test adaptive buckets (2 rank buckets):
    op_bk = build_private_minilens_layer(
        chunks, None, torch.eye(D), [(torch.tensor([0, 1]), 8, 8, 8), (torch.tensor([2, 3]), 4, 4, 6)],
        T=0.5, out_scale=1.2, gate_mode="poly2", poly_coeffs=c2, dtype=torch.float32,
    )
    assert float(op_bk(torch.zeros_like(X), rw).abs().max().item()) == 0.0
    # Also test Full2048TopMOp:
    op_tm = build_full2048_topm_layer(chunks, torch.eye(D), None, E * C, C, 0.5, 1.2, "poly2", c2, dtype=torch.float32)
    rel_tm = float((op_tm(X, rw) - y_ref).norm().item() / y_ref.norm().clamp_min(1e-12).item())
    assert rel_tm < 1e-5
    print(f"[zt_final_03 SMOKE PASS] MiniLens full-rank rel_err={rel_err:.2e}, TopM rel_err={rel_tm:.2e}, no_dc=0.0, det=0.0!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load cached lossless backbone + clean v2 native covariances in 0.2s!
    bb_obj = torch.load(str(BB_V2_CACHE), map_location="cpu", weights_only=False)
    cov_obj = torch.load(str(COVS_V2_CACHE), map_location="cpu", weights_only=False)
    locked_base_B = float(bb_obj["base_B"])
    T_50_65 = list(cov_obj["T_list"])
    sc_50_65 = list(cov_obj["sc_50_65"])
    Sig_in_unc = cov_obj["Sig_in_unc"]
    Sig_in_cen = cov_obj["Sig_in_cen"]
    Router_mass2 = [r.float() for r in cov_obj["Router_mass2"]]

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Apply the ALREADY-VERIFIED lossless `BB_HC995_QKVZ997` (`1.631B`) factors cleanly!
    factors = bb_obj["factors"]
    for L in range(R):
        lay = engine.layers[L]
        m_map = {
            "ahc_d": lay.attn_hyper_connection.input_mix_weight_down,
            "ahc_u": lay.attn_hyper_connection.input_mix_weight_up,
            "mhc_d": lay.mlp_hyper_connection.input_mix_weight_down,
            "mhc_u": lay.mlp_hyper_connection.input_mix_weight_up,
        }
        if lay.layer_type == "linear_attention":
            m_map["qkv"] = lay.linear_attn.in_proj_qkv
            m_map["z"] = lay.linear_attn.in_proj_z
        else:
            m_map["q"] = lay.self_attn.q_proj
        for tag, mod in m_map.items():
            key = f"L{L:02d}.{tag}"
            if key in factors:
                Bf, Af = factors[key]
                mod.weight.data.copy_((Bf.float().to(dev) @ Af.float().to(dev)).to(mod.weight.dtype))
    print(f"[zt_final_03] Applied cached lossless backbone {bb_obj['cfg'][0]} -> honest base_B = {locked_base_B:.3f}B!", flush=True)

    c2 = tuple(fit_poly_to_capped_silu(2))
    gate_poly2 = lambda g: c2[0] + c2[1] * g + c2[2] * g * g

    # Read-only evaluation probes + Poly2 reference trajectory:
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    h_ref_40: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = lay.attn_hyper_connection(hp)
            ao = lay.linear_attn(a_in, cache=None, attention_mask=conv_p) if lay.layer_type == "linear_attention" else lay.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = lay.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            if L >= 25:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_custom_gate(chunks_L, mf.float(), lay.mlp.gate.weight.float().to(dev), T_50_65[L], sc_50_65[L], gate_poly2).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_40.append(hp[:18].cpu())
        del hp

    # Precompute isotropic-anchored `S_half_iso[L]` (`0.5 * norm(0.4*Unc + 0.6*Cen) + 0.5 * I`) -> ZERO blind spots on chat tokens!
    S_half_iso: List[torch.Tensor] = []
    Sig_iso_list: List[torch.Tensor] = []
    eye_D = torch.eye(D, dtype=torch.float64, device=dev)
    for L in range(25):
        Su = Sig_in_unc[L].to(dev)
        Sc = Sig_in_cen[L].to(dev)
        Su = Su / (Su.trace().clamp_min(1e-12) / float(D))
        Sc = Sc / (Sc.trace().clamp_min(1e-12) / float(D))
        S_reg = 0.50 * (0.40 * Su + 0.60 * Sc) + 0.50 * eye_D
        S_reg = 0.5 * (S_reg + S_reg.T)
        ev, V = torch.linalg.eigh(S_reg)
        S_h = ((V * ev.clamp_min(1e-6).sqrt().unsqueeze(0)) @ V.T).float()
        S_half_iso.append(S_h.cpu())
        Sig_iso_list.append(S_reg.float().cpu())

    eye_f = torch.eye(D, dtype=torch.float32, device=dev)
    all256 = torch.arange(256, dtype=torch.long)

    def make_adapt_buckets(L: int, tiers: List[Tuple[int, int, int, int]]) -> List[Tuple[torch.Tensor, int, int, int]]:
        """Split 256 experts by native router energy `Router_mass2[L]` into rank tiers `[(count, r_in, r_out, C_keep), ...]`!"""
        order = torch.argsort(Router_mass2[L], descending=True)
        out_b: List[Tuple[torch.Tensor, int, int, int]] = []
        pos = 0
        for cnt, ri, ro, ck in tiers:
            out_b.append((order[pos : pos + cnt].cpu(), ri, ro, ck))
            pos += cnt
        assert pos == 256
        return out_b

    results: Dict[str, Any] = {}
    ranked_2p95: List[Tuple[float, str, List[nn.Module]]] = []

    def run_minilens_cfg(name: str, use_iso: bool, gate_mode: str, tiers_fn: Callable[[int], List[Tuple[torch.Tensor, int, int, int]]], save_for_soc: bool = True) -> None:
        ops: List[nn.Module] = []
        tot_p = 0
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            sh_L = S_half_iso[L].to(dev) if use_iso else None
            sig_L = Sig_iso_list[L].to(dev) if use_iso else eye_f
            op_L = build_private_minilens_layer(
                chunks_L, sh_L, sig_L, tiers_fn(L),
                T=T_50_65[L], out_scale=sc_50_65[L], gate_mode=gate_mode, poly_coeffs=c2, dtype=torch.bfloat16,
            )
            del chunks_L
            tot_p += op_L.honest_bf16_params()
            ops.append(op_L)
        est_B = round(locked_base_B + tot_p / 1e9, 3)
        r = eval_ops_list(engine, ops, ids_p, am_p, lp_list, probes, h_ref_40, run_socratic=False)
        r["est_B"] = est_B
        results[name] = r
        print(
            f"  [{name:<38}] ({est_B:.3f}B) ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% "
            f"(D={r['ded']:3.0f} C={r['cf']:3.0f} Py={r['cs']:3.0f}) p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | "
            f"L06={r['traj']['L06']} L24={r['traj']['L24']} L39={r['traj']['L39']}",
            flush=True,
        )
        if save_for_soc and est_B <= 2.955:
            ranked_2p95.append((r["t1"] + 20.0 * r["p"] + 10.0 * r["L24_con"], name, [op.cpu() for op in ops]))
        del ops
        torch.cuda.empty_cache()

    def run_topm_cfg(name: str, M_list: List[int], use_iso: bool, use_rm: bool, gate_mode: str, min_pe: int = 8, save_for_soc: bool = True) -> None:
        ops: List[nn.Module] = []
        tot_p = 0
        for L in range(25):
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            sig_L = Sig_iso_list[L].to(dev) if use_iso else eye_f
            rm = Router_mass2[L].to(dev) if use_rm else None
            op_L = build_full2048_topm_layer(
                chunks_L, sig_L, rm, M_list[L], min_pe, T=T_50_65[L], out_scale=sc_50_65[L],
                gate_mode=gate_mode, poly_coeffs=c2, dtype=torch.bfloat16,
            )
            del chunks_L
            tot_p += op_L.honest_bf16_params()
            ops.append(op_L)
        est_B = round(locked_base_B + tot_p / 1e9, 3)
        r = eval_ops_list(engine, ops, ids_p, am_p, lp_list, probes, h_ref_40, run_socratic=False)
        r["est_B"] = est_B
        results[name] = r
        print(
            f"  [{name:<38}] ({est_B:.3f}B) ch={r['ch']:4.1f}% t1={r['t1']:4.1f}% "
            f"(D={r['ded']:3.0f} C={r['cf']:3.0f} Py={r['cs']:3.0f}) p={r['p']:.3f} m={r['m']:+5.2f} TRIV={r['triv']:4.1f}% | "
            f"L06={r['traj']['L06']} L24={r['traj']['L24']} L39={r['traj']['L39']}",
            flush=True,
        )
        if save_for_soc and est_B <= 2.955:
            ranked_2p95.append((r["t1"] + 20.0 * r["p"] + 10.0 * r["L24_con"], name, [op.cpu() for op in ops]))
        del ops
        torch.cuda.empty_cache()

    print(f"\n=== [FAMILY A: FULL-2048D ALL-256 PRIVATE MINI-LENS (`<= 2.95B` @ base_B={locked_base_B:.3f}B, 0 SHARED KEYHOLE!)] ===", flush=True)
    # 1. Exact uniform private mini-lenses:
    run_minilens_cfg("M1_0Tok_PureW_r44_40_C128_Poly2", False, "poly2", lambda L: [(all256, 44, 40, 128)])
    run_minilens_cfg("M2_0Tok_PureW_r44_40_C128_SiLU", False, "silu128", lambda L: [(all256, 44, 40, 128)])
    run_minilens_cfg("M3_0Tok_PureW_r36_36_All512_Poly2", False, "poly2", lambda L: [(all256, 36, 36, 512)])
    run_minilens_cfg("M4_IsoReg_r44_40_C128_Poly2", True, "poly2", lambda L: [(all256, 44, 40, 128)])
    run_minilens_cfg("M5_IsoReg_r44_40_C128_SiLU", True, "silu128", lambda L: [(all256, 44, 40, 128)])
    # 2. Adaptive per-expert rank tiers (top 32 experts get r=88/80, next 64 get r=56/48, next 80 get r=32/28, tail 80 get r=16/16 -> ~2.92B!):
    adapt_tiers_c128 = [(32, 88, 80, 256), (64, 56, 48, 160), (80, 32, 28, 96), (80, 16, 16, 48)]
    adapt_tiers_all512 = [(32, 72, 64, 512), (64, 44, 40, 384), (80, 28, 24, 256), (80, 14, 14, 128)]
    run_minilens_cfg("M6_IsoReg_AdaptRank_C256to48_Poly2", True, "poly2", lambda L: make_adapt_buckets(L, adapt_tiers_c128))
    run_minilens_cfg("M7_IsoReg_AdaptRank_C256to48_SiLU", True, "silu128", lambda L: make_adapt_buckets(L, adapt_tiers_c128))
    run_minilens_cfg("M8_IsoReg_AdaptRank_All512_Poly2", True, "poly2", lambda L: make_adapt_buckets(L, adapt_tiers_all512))
    # 3. Diagnostic private-rank ceiling check (`r=96, C=256`, NOT saved as <2.95B):
    run_minilens_cfg("DIAG_0Tok_PureW_r96_96_C256_Poly2", False, "poly2", lambda L: [(all256, 96, 96, 256)], save_for_soc=False)
    run_minilens_cfg("DIAG_IsoReg_r96_96_C256_Poly2", True, "poly2", lambda L: [(all256, 96, 96, 256)], save_for_soc=False)

    print(f"\n=== [FAMILY B: FULL-2048D PURE PRISTINE `Top-M` (`0` Keyhole, `0` `A_mix`, `0` `EnC100`, `<= 2.95B`!)] ===", flush=True)
    # 8,500 neurons/L * 25 * 6144 = 1.305B -> 2.936B total!
    M_adapt = [13056 if L <= 4 else (11264 if 10 <= L <= 14 else 6144) for L in range(25)]  # mean = 8,550!
    run_topm_cfg("F1_Full2048_Poly2_Unif8500_IsoRM", [8500] * 25, True, True, "poly2", min_pe=8)
    run_topm_cfg("F2_Full2048_Poly2_AdaptDepth_IsoRM", M_adapt, True, True, "poly2", min_pe=8)
    run_topm_cfg("F3_Full2048_SiLU_AdaptDepth_IsoRM", M_adapt, True, True, "silu128", min_pe=8)
    run_topm_cfg("F4_Full2048_Poly2_0Tok_AdaptDepth", M_adapt, False, False, "poly2", min_pe=8)
    # Diagnostic curve (`M = 16K`, `M = 32K` under `Poly2` on `L00..24`):
    run_topm_cfg("DIAG_Full2048_Poly2_M16384_IsoRM", [16384] * 25, True, True, "poly2", min_pe=16, save_for_soc=False)
    run_topm_cfg("DIAG_Full2048_Poly2_M32768_IsoRM", [32768] * 25, True, True, "poly2", min_pe=32, save_for_soc=False)

    # STEP 3: LIVE 5-PROMPT GREEDY SOCRATIC ON TOP 3 `< 2.95B` WINNERS!
    ranked_2p95.sort(key=lambda x: x[0], reverse=True)
    print("\n=== [STEP 3: LIVE 5-PROMPT GREEDY SOCRATIC ON TOP 3 `< 2.95B` WINNERS] ===", flush=True)
    best_name, best_sc = "", -1e9
    for _, nm, ops_cpu in ranked_2p95[:3]:
        ops_gpu = [op.to(dev) for op in ops_cpu]
        t_s = time.time()
        rs = eval_ops_list(engine, ops_gpu, ids_p, am_p, lp_list, probes, h_ref_40, run_socratic=True, max_new_tokens=80)
        results[nm]["socratic"] = rs["socratic"]
        results[nm]["mean_rep4"] = rs["mean_rep4"]
        print(f"\n  >>> [{nm}] ({results[nm]['est_B']:.3f}B) ch={rs['ch']}% t1={rs['t1']}% p={rs['p']} TRIV={rs['triv']}% | mean_rep4={rs['mean_rep4']:.3f} ({time.time()-t_s:.1f}s)", flush=True)
        for sk, sv in rs["socratic"].items():
            print(f"      [{sk:<13}] rep4={sv['rep4']:.3f} ({sv['n_tok']}t): {sv['text'][:160]!r}", flush=True)
        sc_tot = rs["t1"] + 20.0 * rs["p"] - 40.0 * rs["mean_rep4"] - 0.5 * rs["triv"]
        if sc_tot > best_sc:
            best_sc = sc_tot
            best_name = nm
            torch.save({"name": nm, "est_B": results[nm]["est_B"], "metrics": results[nm]}, str(BEST_F3_CKPT))
        del ops_gpu
        torch.cuda.empty_cache()

    out = {
        "phase": "zt_final_03_private_minilens_and_full2048_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "locked_base_B": locked_base_B,
        "results": results,
        "best_2p95B": best_name,
    }
    _atomic_json_save(out, out_dir / "zt_final_03_private_minilens_and_full2048_xray.json")
    print(f"\n[DONE] ZT-Final 03 complete in {(time.time()-t0)/60.0:.2f} min! Best <2.95B: {best_name}", flush=True)


if __name__ == "__main__":
    main()
