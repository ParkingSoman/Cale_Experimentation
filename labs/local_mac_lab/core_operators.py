#!/usr/bin/env python3
"""Zero-Training Core Operators for Apple M5 (`core_operators.py`).

100% ZERO training, ZERO SGD, ZERO 256-expert rooms, ZERO 20.5B phrase lookup table.
Every operator is calculated directly in exact closed-form fp64 on this Apple M5
from the local `kit/` (or Phase-2 `kit_v2/`) geometry — strictly zero exam leakage,
strictly homogeneous (`no_dc`: zero static bias injection on removed folds).

Active Operators:
  - `ClosedForm3GramPLEAbsorber` (~0.005B, baseline Layer-1 3-gram absorber)
  - `StreamSeparatedPLEAbsorber` (~0.015B, zero-pad-filtered 4-stream closed-form PLE absorber)
  - `LinearCoreOp` (`core0_linear`, `core05_nat`, `core05_spectral` variance-preserving spine)
  - `CompactBilinearControlCoreOp` (`core1_bilinear`, over-determined Bookmark+Router bilinear residual)
  - `ContinuousTuckerHyperOp` (`core2_tucker`, Phase-2 weight-space continuous fast-weight Tucker Core)
  - `ManifoldReentryTransport` (closed-form stream transport T_{b->a} for adaptive latent recurrence)
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors


# ---------------------------------------------------------------------------
# 0. Exact Closed-Form Ridge Helpers (fp64, Strictly Homogeneous `no_dc`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _solve_ridge_from_gram(
    xtx: torch.Tensor,          # [Din, Din] fp64
    xty: torch.Tensor,          # [Din, Dout] fp64
    x_va: torch.Tensor,         # [Nva, Din] fp32
    y_va: torch.Tensor,         # [Nva, Dout] fp32
    ridge_grid: Tuple[float, ...] = (1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0),
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Solve `(xtx + lam * mean_diag * I) W^T = xty` in fp64, choosing `lam` on held-out snapshots."""
    Din = int(xtx.shape[0])
    mean_d = max(float(torch.diagonal(xtx).mean().item()), 1e-12)
    eye = torch.eye(Din, dtype=torch.float64)
    y2_va = max(float(y_va.pow(2).sum().item()), 1e-12)

    best_w: Optional[torch.Tensor] = None
    best_err = float("inf")
    best_lam = ridge_grid[0]
    best_nratio = 1.0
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
            best_nratio = float(pred_va.norm().item() / max(y_va.norm().item(), 1e-12))
    assert best_w is not None
    return best_w, {
        "ridge_rel": best_lam,
        "val_r2": round(1.0 - best_err, 5),
        "norm_ratio": round(best_nratio, 5),
    }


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


def _disjoint_story_masks(snap_sd: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(tr_nat_mask, va_nat_mask)` using strictly unseen natural TinyStories (zero template overlap!).

    In `snapshots_4k`, sequences `0..15` are 16 distinct TinyStories (`domain_id==0, is_relab==0`).
    We hold out stories `12..15` (`128` strictly unseen tokens) for unbiased hyperparameter selection
    and use all remaining natural tokens (`0..11` + code + chat + multilingual, `1920` tokens) for fitting.
    """
    n_snap = int(snap_sd["x_in"].shape[1])
    seq_id = torch.arange(n_snap) // 32
    va_nat = (seq_id >= 12) & (seq_id < 16)
    tr_nat = (snap_sd["is_relab"] == 0) & (~va_nat)
    return tr_nat, va_nat


# ---------------------------------------------------------------------------
# 1. Layer-1 PLE-Free Causal 3-Gram Absorbers (~0.005B - 0.015B, 0 SGD, 0 Table)
# ---------------------------------------------------------------------------

class ClosedForm3GramPLEAbsorber(nn.Module):
    """Baseline ~0.005B Layer-1 closed-form 3-gram absorber."""

    def __init__(
        self,
        proj_e: torch.Tensor,        # [r_e, D]
        proj_h: torch.Tensor,        # [r_h, D]
        w_out: torch.Tensor,         # [HC*D, 3*r_e + r_h]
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


class StreamSeparatedPLEAbsorber(nn.Module):
    """Upgraded ~0.015B Layer-1 PLE absorber (0 SGD, 0 lookup table, strictly homogeneous `no_dc`).

    Fixes three bugs in baseline 3-gram PLE:
      1. Filters out the ~30% zero-masked padding tokens before SVD and ridge solve.
      2. Explicitly includes trigram interaction features (normalized gated similarity between
         adjacent token embeddings & h_pre, mirroring the real PLE key-query gate!).
      3. Solves 4 independent stream-calibrated output ridges (one per hyper-connection stream)
         so Stream 0's giant rank-1 mode (sv[0]=19.89) never distorts Streams 1..3!
    """

    def __init__(
        self,
        proj_e: torch.Tensor,         # [r_e, D]
        proj_h: torch.Tensor,         # [r_h, D]
        proj_bilin_e: torch.Tensor,   # [r_b, D]
        proj_bilin_h: torch.Tensor,   # [r_b, D]
        w_streams: torch.Tensor,      # [HC, D, F_dim]
    ) -> None:
        super().__init__()
        self.register_buffer("proj_e", proj_e.contiguous())
        self.register_buffer("proj_h", proj_h.contiguous())
        self.register_buffer("proj_bilin_e", proj_bilin_e.contiguous())
        self.register_buffer("proj_bilin_h", proj_bilin_h.contiguous())
        self.register_buffer("w_streams", w_streams.contiguous())

    def _featurize(
        self,
        e_m2_raw: torch.Tensor,       # [..., D]
        e_m1_raw: torch.Tensor,       # [..., D]
        e_0_raw: torch.Tensor,        # [..., D]
        h_mix: torch.Tensor,          # [..., D]
    ) -> torch.Tensor:
        dt = self.proj_e.dtype
        e_m2 = e_m2_raw.to(dt)
        e_m1 = e_m1_raw.to(dt)
        e_0 = e_0_raw.to(dt)
        hm = h_mix.to(dt)

        z_m2 = F.linear(e_m2, self.proj_e)
        z_m1 = F.linear(e_m1, self.proj_e)
        z_0 = F.linear(e_0, self.proj_e)
        z_h = F.linear(hm, self.proj_h)

        # Smooth bilinear key-query interaction features (homogenous, zero DC bias!)
        bh = F.linear(hm, self.proj_bilin_h)
        b0 = F.linear(e_0, self.proj_bilin_e)
        b1 = F.linear(e_m1, self.proj_bilin_e)
        b2 = F.linear(e_m2, self.proj_bilin_e)
        # Scale by rms(bh) so magnitudes stay well-conditioned across sequence positions
        bh_n = bh * torch.rsqrt(bh.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6))
        g0 = torch.tanh(bh_n) * b0
        g1 = torch.tanh(bh_n) * b1
        g2 = torch.tanh(bh_n) * b2
        return torch.cat([z_m2, z_m1, z_0, z_h, g0, g1, g2], dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,                     # [B, T]
        h_pre: torch.Tensor,                         # [B, T, HC*D]
        embed_weight: torch.Tensor,                  # [V, D]
        prev_two_ids: Optional[torch.Tensor] = None, # [B, 2]
        embed_lookup_fn: Optional[Any] = None,       # supports INT4 embedding table!
    ) -> torch.Tensor:
        _, T = input_ids.shape
        HC = int(self.w_streams.shape[0])
        D = int(self.w_streams.shape[1])

        if T == 1 and prev_two_ids is not None:
            id_m2 = prev_two_ids[:, 0:1]
            id_m1 = prev_two_ids[:, 1:2]
            id_0 = input_ids
        else:
            id_0 = input_ids
            id_m1 = torch.cat([input_ids[:, :1], input_ids[:, :-1]], dim=1)
            id_m2 = torch.cat([input_ids[:, :1], input_ids[:, :1], input_ids[:, :-2]], dim=1) if T >= 2 else id_m1

        if embed_lookup_fn is not None:
            e_m2_raw = embed_lookup_fn(id_m2)
            e_m1_raw = embed_lookup_fn(id_m1)
            e_0_raw = embed_lookup_fn(id_0)
        else:
            e_m2_raw = F.embedding(id_m2, embed_weight)
            e_m1_raw = F.embedding(id_m1, embed_weight)
            e_0_raw = F.embedding(id_0, embed_weight)

        h_mix = h_pre.unflatten(-1, (HC, D)).mean(dim=-2)
        feat = self._featurize(e_m2_raw, e_m1_raw, e_0_raw, h_mix)  # [B, T, F]
        # Apply 4 independent per-stream ridges -> [B, T, HC, D] -> [B, T, HC*D]
        out_hc = torch.einsum("btf,hdf->bthd", feat, self.w_streams)
        return out_hc.flatten(-2)


@torch.no_grad()
def load_ple_stream_absorber_file(
    path: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> StreamSeparatedPLEAbsorber:
    """Instant zero-refit loader for the cached `0.013B` `ple_stream_3gram_bf16.safetensors` absorber."""
    sd = load_safetensors(str(path), device="cpu")
    return StreamSeparatedPLEAbsorber(
        proj_e=sd["proj_e"].to(dtype),
        proj_h=sd["proj_h"].to(dtype),
        proj_bilin_e=sd["proj_bilin_e"].to(dtype),
        proj_bilin_h=sd["proj_bilin_h"].to(dtype),
        w_streams=sd["w_streams"].to(dtype),
    )


@torch.no_grad()
def fit_ple_stream_absorber(
    snap_sd: Dict[str, torch.Tensor],
    embed_weight_cpu: torch.Tensor,  # [V, D]
    r_e: int = 256,
    r_h: int = 256,
    r_b: int = 128,
    dtype: torch.dtype = torch.float32,
) -> Tuple[StreamSeparatedPLEAbsorber, Dict[str, Any]]:
    t0 = time.time()
    tri_all = snap_sd["ple_l1_trigram_ids"].long()    # [8192, 3]
    h_all = snap_sd["ple_l1_h_pre_mix"].float()       # [8192, D]
    d_all = snap_sd["ple_l1_delta"].float()           # [8192, HC*D]

    # Critical bugfix: filter out zero-masked padding rows (~30% of raw table!)
    valid_mask = d_all.norm(dim=-1) > 1e-6
    tri = tri_all[valid_mask]
    h_pre = h_all[valid_mask]
    delta = d_all[valid_mask]
    N = int(tri.shape[0])
    D = int(h_pre.shape[1])
    HC = int(delta.shape[1] // D)

    # Disjoint tail validation (last 15% of valid natural rows)
    n_tr = int(0.85 * N)
    ew = embed_weight_cpu.float()
    e_m2 = F.embedding(tri[:, 0], ew)
    e_m1 = F.embedding(tri[:, 1], ew)
    e_0 = F.embedding(tri[:, 2], ew)

    _, _, vh_e = torch.linalg.svd(e_0[:n_tr], full_matrices=False)
    proj_e = vh_e[:r_e].contiguous()
    proj_bilin_e = vh_e[:r_b].contiguous()
    _, _, vh_h = torch.linalg.svd(h_pre[:n_tr], full_matrices=False)
    proj_h = vh_h[:r_h].contiguous()
    proj_bilin_h = vh_h[:r_b].contiguous()

    # Build temporary module in fp32 to featurize consistently
    dummy_w = torch.zeros((HC, D, 3 * r_e + r_h + 3 * r_b), dtype=torch.float32)
    tmp = StreamSeparatedPLEAbsorber(proj_e, proj_h, proj_bilin_e, proj_bilin_h, dummy_w)
    feat = tmp._featurize(e_m2, e_m1, e_0, h_pre)  # [N, F]

    w_streams_list: List[torch.Tensor] = []
    stream_r2s: List[float] = []
    stream_coss: List[float] = []
    delta_hc = delta.view(N, HC, D)
    for s_idx in range(HC):
        y_s = delta_hc[:, s_idx, :]
        w_s, st_s = _solve_ridge_xy(
            feat[:n_tr], y_s[:n_tr], feat[n_tr:], y_s[n_tr:],
            ridge_grid=(1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0),
        )
        pred_s = F.linear(feat[n_tr:], w_s)
        cos_s = float(F.cosine_similarity(y_s[n_tr:], pred_s, dim=-1).mean().item())
        w_streams_list.append(w_s)
        stream_r2s.append(round(st_s["val_r2"], 4))
        stream_coss.append(round(cos_s, 4))

    w_streams = torch.stack(w_streams_list, dim=0)  # [HC, D, F]
    mod = StreamSeparatedPLEAbsorber(
        proj_e.to(dtype),
        proj_h.to(dtype),
        proj_bilin_e.to(dtype),
        proj_bilin_h.to(dtype),
        w_streams.to(dtype),
    )
    tot_p = proj_e.numel() + proj_h.numel() + proj_bilin_e.numel() + proj_bilin_h.numel() + w_streams.numel()
    return mod, {
        "valid_rows": N,
        "filtered_pad_rows": int(len(tri_all) - N),
        "stream_val_r2": stream_r2s,
        "stream_val_cos": stream_coss,
        "elapsed_s": round(time.time() - t0, 2),
        "params_M": round(tot_p / 1e6, 2),
    }


# ---------------------------------------------------------------------------
# 2. Core 0 & Core 0.5: Clean Natural + Variance-Preserving Spectral Spine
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


@torch.no_grad()
def build_core05_spectral_spine(
    kit_dir: Path,
    variance_preserve: bool = True,
    relab_reg: float = 0.15,
    max_norm_gain: float = 1.25,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Core 0.5: Natural-weighted spine stabilized by `relab_reg` isotropic floor (no OOD blowup!).

    - Keeps 85% clean natural geometry while adding `relab_reg=0.15` relabeled covariance to
      prevent ill-conditioned digit/code directions from exploding into `100000...` loops.
    - Selects ridge strictly on disjoint unseen TinyStories (`va_nat`).
    """
    t0 = time.time()
    g_sd = load_safetensors(str(kit_dir / "gramians_32k_fp32.safetensors"), device="cpu")
    s_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    R = int(g_sd["xtx_nat"].shape[0])
    _, va_nat = _disjoint_story_masks(s_sd)

    ops: List[nn.Module] = []
    r2s: List[float] = []
    gains: List[float] = []
    for L in range(R):
        xtx = g_sd["xtx_nat"][L].double() + float(relab_reg) * g_sd["xtx_relab"][L].double()
        xty = g_sd["xty_smooth_nat"][L].double() + float(relab_reg) * g_sd["xty_smooth_relab"][L].double()
        x_va = s_sd["x_in"][L, va_nat].float()
        y_va = s_sd["y_smooth"][L, va_nat].float()
        w, st = _solve_ridge_from_gram(
            xtx, xty, x_va, y_va,
            ridge_grid=(2e-2, 5e-2, 2e-1, 1.0, 5.0),
        )
        gain = 1.0
        if variance_preserve:
            pred = F.linear(x_va, w)
            nr = float(pred.norm().item() / max(y_va.norm().item(), 1e-12))
            if 0.30 < nr < 1.0:
                gain = min(1.0 / math.sqrt(nr), float(max_norm_gain))
                w = w * gain
        ops.append(LinearCoreOp(w.to(dtype)))
        r2s.append(st["val_r2"])
        gains.append(round(gain, 3))

    return ops, {
        "core_name": "core05_spectral" if variance_preserve else "core05_nat",
        "relab_reg": relab_reg,
        "mean_unseen_story_r2": round(sum(r2s) / len(r2s), 4),
        "mean_norm_gain": round(sum(gains) / len(gains), 4),
        "build_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3. Core 1: Over-Determined Compact Bilinear Bookmark+Router Control Core
# ---------------------------------------------------------------------------

class CompactBilinearControlCoreOp(nn.Module):
    """Core 0.5 clean linear spine + compact over-determined Bilinear Control Residual.

    `y(x, a_out, r) = W_0 x + W_bilin @ vec( (C_r r + C_a a_out) (x) (V_x x) )`
    Uses ONLY top `r_x` state modes and `r_c` control modes so DOF << N_train (zero overfitting!),
    injecting genuine multiplicative/branching capability (`A AND B -> C`) with 0 SGD and 0 experts.
    """
    needs_router = True

    def __init__(
        self,
        w0: torch.Tensor,          # [D, D]
        v_x: torch.Tensor,         # [r_x, D]
        c_r: torch.Tensor,         # [r_c, 256]
        c_a: torch.Tensor,         # [r_c, D]
        w_bilin: torch.Tensor,     # [D, r_c * r_x]
        res_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("w0", w0.contiguous())
        self.register_buffer("v_x", v_x.contiguous())
        self.register_buffer("c_r", c_r.contiguous())
        self.register_buffer("c_a", c_a.contiguous())
        self.register_buffer("w_bilin", w_bilin.contiguous())
        self.res_scale = float(res_scale)

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = self.w0.dtype
        xf = x.to(dt)
        af = a_out.to(dt)
        base = F.linear(xf, self.w0)
        if self.res_scale == 0.0:
            return base.to(x.dtype)

        # Normalize state & control projections to unit-RMS so bilinear products never blow up OOD!
        zx = F.linear(xf, self.v_x)
        zx = zx * torch.rsqrt(zx.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6))

        zc = F.linear(af, self.c_a)
        if router_logits is not None:
            top_v, top_i = torch.topk(router_logits.float(), k=8, dim=-1)
            top_w = F.softmax(top_v, dim=-1).to(dt)
            # Gather columns of c_r^T [256, r_c]
            cr_t = self.c_r.T  # [256, r_c]
            zr = (cr_t[top_i] * top_w.unsqueeze(-1)).sum(dim=-2)
            zc = zc + zr
        zc = torch.tanh(zc * torch.rsqrt(zc.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6)))

        # Outer product [N, r_c, r_x] -> [N, r_c * r_x]
        feat = (zc.unsqueeze(-1) * zx.unsqueeze(-2)).flatten(-2)
        delta = F.linear(feat, self.w_bilin)
        return (base + self.res_scale * delta).to(x.dtype)


@torch.no_grad()
def build_core1_bilinear(
    kit_dir: Path,
    r_x: int = 20,
    r_c: int = 20,
    variance_preserve: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Build Core 1: Core 0.5 spine + strictly over-determined compact bilinear control residual."""
    t0 = time.time()
    spine_ops, spine_meta = build_core05_spectral_spine(
        kit_dir, variance_preserve=variance_preserve, dtype=torch.float32
    )
    s_sd = load_safetensors(str(kit_dir / "snapshots_4k_bf16.safetensors"), device="cpu")
    R = len(spine_ops)
    tr_nat, va_nat = _disjoint_story_masks(s_sd)

    ops: List[nn.Module] = []
    gains_r2: List[float] = []
    active_layers = 0
    for L in range(R):
        w0 = spine_ops[L].w.float()
        x_tr = s_sd["x_in"][L, tr_nat].float()
        a_tr = s_sd["a_out"][L, tr_nat].float()
        y_tr = s_sd["y_smooth"][L, tr_nat].float()
        x_va = s_sd["x_in"][L, va_nat].float()
        a_va = s_sd["a_out"][L, va_nat].float()
        y_va = s_sd["y_smooth"][L, va_nat].float()

        res_tr = y_tr - F.linear(x_tr, w0)
        res_va = y_va - F.linear(x_va, w0)
        base_err = float(res_va.pow(2).sum().item())
        y2_va = max(float(y_va.pow(2).sum().item()), 1e-12)

        # Build sparse top-8 router weights [N, 256]
        rw_tr = torch.zeros(x_tr.shape[0], 256, dtype=torch.float32)
        rw_tr.scatter_(1, s_sd["router_idx"][L, tr_nat].long(), s_sd["router_w"][L, tr_nat].float())
        rw_va = torch.zeros(x_va.shape[0], 256, dtype=torch.float32)
        rw_va.scatter_(1, s_sd["router_idx"][L, va_nat].long(), s_sd["router_w"][L, va_nat].float())

        # Joint PCA of x_tr -> v_x [r_x, D] and unified control [rw_tr, a_tr_scaled] -> [c_r, c_a]
        _, _, vh_x = torch.linalg.svd(x_tr, full_matrices=False)
        v_x = vh_x[:r_x].contiguous()

        a_scale = float(rw_tr.norm().item() / max(a_tr.norm().item(), 1e-8))
        ctrl_tr = torch.cat([rw_tr, a_tr * a_scale], dim=-1)
        _, _, vh_c = torch.linalg.svd(ctrl_tr, full_matrices=False)
        c_tot = vh_c[:r_c].contiguous()
        c_r = c_tot[:, :256].contiguous()
        c_a = (c_tot[:, 256:] * a_scale).contiguous()

        def _make_feat(xx: torch.Tensor, aa: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
            zx = F.linear(xx, v_x)
            zx = zx * torch.rsqrt(zx.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6))
            zc = F.linear(aa, c_a) + F.linear(rr, c_r)
            zc = torch.tanh(zc * torch.rsqrt(zc.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6)))
            return (zc.unsqueeze(-1) * zx.unsqueeze(-2)).flatten(-2)

        f_tr = _make_feat(x_tr, a_tr, rw_tr)
        f_va = _make_feat(x_va, a_va, rw_va)

        w_bilin, _ = _solve_ridge_xy(
            f_tr, res_tr, f_va, res_va,
            ridge_grid=(0.5, 2.0, 10.0, 50.0, 200.0, 1000.0),
        )
        new_err = float((res_va - F.linear(f_va, w_bilin)).pow(2).sum().item())
        delta_r2 = (base_err - new_err) / y2_va
        # Strict scientific discipline: only activate bilinear residual where it strictly improves unseen stories!
        scale = 1.0 if delta_r2 > 0.0005 else 0.0
        if scale > 0.0:
            active_layers += 1
        gains_r2.append(round(delta_r2, 5))
        ops.append(
            CompactBilinearControlCoreOp(
                w0.to(dtype), v_x.to(dtype), c_r.to(dtype), c_a.to(dtype), w_bilin.to(dtype), res_scale=scale
            )
        )

    return ops, {
        "core_name": "core1_bilinear",
        "spine": spine_meta,
        "r_x": r_x,
        "r_c": r_c,
        "active_bilinear_layers": active_layers,
        "mean_delta_r2_unseen": round(sum(gains_r2) / len(gains_r2), 5),
        "max_delta_r2_unseen": round(max(gains_r2), 5),
        "build_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Core 2 (Phase-2 Ready): Continuous Weight-Space Tucker Hyper-Operator
# ---------------------------------------------------------------------------

class ContinuousTuckerHyperOp(nn.Module):
    """1000x Continuous Fast-Weight Hyper-Operator (`0` of 256 experts, `0` SGD).

    Replaces 256 walled-off expert rooms with ONE continuous Router-Cone-Conditioned Tucker manifold:
      `alpha = C^T r(x) + A_proj a_out   in R^{r_c}`
      `M(alpha) = sum_{m=1}^{r_c} alpha_m * G_m   in R^{r_o x r_i}`
      `y(x, c) = W_0 x + U ( M(alpha) (V^T x) + B_r^T r(x) )`
    where `r(x) = Top8_softmax(G_L x)` is state-dependent (`r(0)=0`, zero static DC bias!).
    """
    needs_router = True

    def __init__(
        self,
        w0: torch.Tensor,                  # [D, D]
        u_out: torch.Tensor,               # [D, r_o]
        v_in: torch.Tensor,                # [r_i, D]
        c_proj: torch.Tensor,              # [256, r_c]
        core_g: torch.Tensor,              # [r_c, r_o, r_i]
        b_router: Optional[torch.Tensor] = None,  # [256, r_o] state-dependent cone offset
        a_proj: Optional[torch.Tensor] = None,    # optional [r_c, D] bookmark modulation
    ) -> None:
        super().__init__()
        self.register_buffer("w0", w0.contiguous())
        self.register_buffer("u_out", u_out.contiguous())
        self.register_buffer("v_in", v_in.contiguous())
        self.register_buffer("c_proj", c_proj.contiguous())
        self.register_buffer("core_g", core_g.contiguous())
        if b_router is not None:
            self.register_buffer("b_router", b_router.contiguous())
        else:
            self.b_router = None
        if a_proj is not None:
            self.register_buffer("a_proj", a_proj.contiguous())
        else:
            self.a_proj = None

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = self.w0.dtype
        xf = x.to(dt)
        base = F.linear(xf, self.w0)
        if router_logits is None:
            return base.to(x.dtype)

        top_v, top_i = torch.topk(router_logits.float(), k=8, dim=-1)
        top_w = F.softmax(top_v, dim=-1).to(dt)
        alpha = (self.c_proj[top_i] * top_w.unsqueeze(-1)).sum(dim=-2)  # [N, r_c]
        if self.a_proj is not None:
            alpha = alpha + F.linear(a_out.to(dt), self.a_proj)
        z = F.linear(xf, self.v_in)                                      # [N, r_i]
        m_z = torch.einsum("nc,coi,ni->no", alpha, self.core_g, z)       # [N, r_o]
        if self.b_router is not None:
            m_z = m_z + (self.b_router[top_i] * top_w.unsqueeze(-1)).sum(dim=-2)
        return (base + F.linear(m_z, self.u_out)).to(x.dtype)


@torch.no_grad()
def build_core2_tucker_hyper(
    kit_v2_dir: Path,
    dtype: torch.dtype = torch.bfloat16,
    core_file: Optional[Path] = None,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Load exact weight-space HOSVD Tucker Hyper-Operator Core (any 40L Foundry file or default kit_v2)."""
    t0 = time.time()
    p = Path(core_file) if core_file is not None else (kit_v2_dir / "tucker_hyper_core_bf16.safetensors")
    if not p.exists():
        raise FileNotFoundError(
            f"RCM Tucker Hyper-Operator file not found at {p}. "
            "Forge one locally with `local_core_foundry.py` first."
        )
    sd = load_safetensors(str(p), device="cpu")
    R = int(sd["num_layers"].item())
    ops: List[nn.Module] = []
    tot_params = 0
    n_tucker = 0
    for L in range(R):
        pfx = f"L{L:02d}."
        w0 = sd[pfx + "w0"].to(dtype)
        if (pfx + "core_g") not in sd:
            op: nn.Module = LinearCoreOp(w0)
        else:
            u_out = sd[pfx + "u_out"].to(dtype)
            v_in = sd[pfx + "v_in"].to(dtype)
            c_proj = sd[pfx + "c_proj"].to(dtype)
            core_g = sd[pfx + "core_g"].to(dtype)
            b_router = sd[pfx + "b_router"].to(dtype) if (pfx + "b_router") in sd else None
            a_proj = sd[pfx + "a_proj"].to(dtype) if (pfx + "a_proj") in sd else None
            op = ContinuousTuckerHyperOp(w0, u_out, v_in, c_proj, core_g, b_router=b_router, a_proj=a_proj)
            n_tucker += 1
        tot_params += sum(b.numel() for b in op.buffers())
        ops.append(op)
    return ops, {
        "core_name": "core2_tucker",
        "tucker_furnace_layers": n_tucker,
        "linear_outer_layers": R - n_tucker,
        "core_params_B": round(tot_params / 1e9, 4),
        "build_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 4B. Core 3 (Exact Infinite-Order SwiGLU Reasoning Core — 0 Taylor Approx, 0 SGD!)
# ---------------------------------------------------------------------------

class ExactSwiGLUCoreOp(nn.Module):
    """Exact Infinite-Order SwiGLU Reasoning Core (`0` of 256 experts, `0` Taylor approx, `0` SGD).

    Replaces 1st/2nd-order Taylor/Stein linearizations with REAL, EXACT SwiGLU circuits
    extracted directly from the purified reasoning geometry across all 40 layers:
      - `unwalled`:     `y = W_down @ (cap_SiLU(W_gate @ x) * (W_up @ x))` (+ optional clean `w0`)
      - `router_gated`: `y = sum_k r_{e(k)}(x) * cap_SiLU(g_k . x) * (u_k . x) * d_k`
                        (uses a fast exact sorted-cone sparse path for T=1 decode: bit-identical & ~20x faster!)
      - `clone_merged`: `y = sum_k (r(x) @ W_route[:, k]) * cap_SiLU(g_k . x) * (u_k . x) * d_k`
                        (merges cross-expert duplicated reasoning circuits into unified continuous SwiGLU!)
      - `soft_chart`:   `y = W_down @ ((P * softmax(r(x) / chart_temp)[parent_idx]) * cap_SiLU(W_gate @ x) * (W_up @ x)) + w0 @ x`
                        (un-sharded continuous field softly modulated by the frozen 0.02B router chart; 0 rooms stored!)
    """

    def __init__(
        self,
        w_gate: torch.Tensor,                      # [M, D]
        w_up: torch.Tensor,                        # [M, D]
        w_down: torch.Tensor,                      # [D, M]
        mode: str = "router_gated",                # "unwalled" | "router_gated" | "clone_merged" | "soft_chart"
        parent_idx: Optional[torch.Tensor] = None, # [M] uint8/int64 cone/chart index
        cone_offsets: Optional[torch.Tensor] = None,  # [257] int32 CSR offsets when sorted by parent_idx
        w_route: Optional[torch.Tensor] = None,    # [256, M] continuous multi-cone router coupling (for clone_merged)
        w0: Optional[torch.Tensor] = None,         # optional [D, D] zero-trivia linear spine
        top_k: int = 8,
        out_scale: float = 1.0,
        renorm_live_cones: bool = False,
        mirror_cap: float = 0.0,
        chart_temp: float = 2.0,
    ) -> None:
        super().__init__()
        self.mode = str(mode)
        self.top_k = int(top_k)
        self.out_scale = float(out_scale)
        self.renorm_live_cones = bool(renorm_live_cones)
        self.mirror_cap = float(mirror_cap)
        self.chart_temp = float(chart_temp)
        self.needs_router = self.mode in ("router_gated", "clone_merged", "soft_chart")

        # If router_gated and parent_idx provided without pre-sorted cone_offsets, sort cleanly by parent_idx!
        if self.mode == "router_gated" and parent_idx is not None and cone_offsets is None:
            p_long = parent_idx.long()
            order = torch.argsort(p_long, stable=True)
            w_gate = w_gate[order]
            w_up = w_up[order]
            w_down = w_down[:, order]
            p_sorted = p_long[order]
            counts = torch.bincount(p_sorted, minlength=256)
            cone_offsets = torch.zeros(257, dtype=torch.int32)
            cone_offsets[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
            parent_idx = p_sorted.to(torch.uint8)

        self.register_buffer("w_gate", w_gate.contiguous())
        self.register_buffer("w_up", w_up.contiguous())
        self.register_buffer("w_down", w_down.contiguous())
        if parent_idx is not None:
            self.register_buffer("parent_idx", parent_idx.to(torch.uint8).contiguous())
        else:
            self.parent_idx = None
        if cone_offsets is not None:
            self.register_buffer("cone_offsets", cone_offsets.to(torch.int32).contiguous())
            live_m = (cone_offsets[1:] - cone_offsets[:-1]) > 0
            self.register_buffer("live_cone_mask", live_m.contiguous())
            self.n_live_cones = int(live_m.sum().item())
        else:
            self.cone_offsets = None
            self.live_cone_mask = None
            self.n_live_cones = 256
        if w_route is not None:
            self.register_buffer("w_route", w_route.contiguous())
        else:
            self.w_route = None
        if w0 is not None:
            self.register_buffer("w0", w0.contiguous())
        else:
            self.w0 = None

    def _gate_act(self, g: torch.Tensor) -> torch.Tensor:
        s = F.silu(g)
        if self.mirror_cap > 0.0:
            c = self.mirror_cap
            return torch.where(s > 0.0, c * torch.tanh(s / c), s)
        return s

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = self.w_gate.dtype
        xf = x.to(dt)
        N = int(xf.shape[0])
        M = int(self.w_gate.shape[0])

        if M == 0:
            y = torch.zeros_like(xf)
        elif self.mode == "unwalled":
            act = self._gate_act(F.linear(xf, self.w_gate)) * F.linear(xf, self.w_up)
            y = F.linear(act, self.w_down)
        elif self.mode == "router_gated":
            assert router_logits is not None and self.parent_idx is not None
            rl = router_logits.float()
            k_eff = self.top_k
            if self.renorm_live_cones and self.live_cone_mask is not None and self.n_live_cones > 0:
                rl = rl.masked_fill(~self.live_cone_mask.unsqueeze(0), float("-inf"))
                k_eff = min(self.top_k, self.n_live_cones)
            top_v, top_i = torch.topk(rl, k=k_eff, dim=-1)
            top_w = F.softmax(top_v, dim=-1).to(dt)

            # Fast exact sparse CSR path for small decode batches (N <= 4): only evaluates the ~8 active cones!
            if N <= 4 and self.cone_offsets is not None:
                offs = self.cone_offsets.tolist()
                y = torch.zeros_like(xf)
                for n in range(N):
                    ti_n = top_i[n].tolist()
                    tw_n = top_w[n]
                    xn = xf[n : n + 1]
                    for j, e in enumerate(ti_n):
                        s0, s1 = offs[e], offs[e + 1]
                        if s0 >= s1:
                            continue
                        g_e = F.linear(xn, self.w_gate[s0:s1])
                        u_e = F.linear(xn, self.w_up[s0:s1])
                        a_e = self._gate_act(g_e) * u_e
                        y[n : n + 1].add_(F.linear(a_e, self.w_down[:, s0:s1]) * tw_n[j])
            else:
                r_vec = torch.zeros((N, router_logits.shape[-1]), dtype=dt, device=xf.device)
                r_vec.scatter_(1, top_i, top_w)
                s_n = r_vec[:, self.parent_idx.long()]                   # [N, M]
                act = (self._gate_act(F.linear(xf, self.w_gate)) * F.linear(xf, self.w_up)) * s_n
                y = F.linear(act, self.w_down)
        elif self.mode == "clone_merged":
            assert router_logits is not None and self.w_route is not None
            top_v, top_i = torch.topk(router_logits.float(), k=self.top_k, dim=-1)
            top_w = F.softmax(top_v, dim=-1).to(dt)
            # Gather only the Top-k rows of w_route [256, M] -> [N, K, M] -> weighted sum [N, M]!
            s_n = (self.w_route[top_i] * top_w.unsqueeze(-1)).sum(dim=-2)  # [N, M]
            act = (self._gate_act(F.linear(xf, self.w_gate)) * F.linear(xf, self.w_up)) * s_n
            y = F.linear(act, self.w_down)
        elif self.mode == "soft_chart":
            assert router_logits is not None and self.parent_idx is not None
            rl = router_logits.float() / max(self.chart_temp, 1e-4)
            P = int(rl.shape[-1])
            if 0 < self.top_k < P:
                top_v, top_i = torch.topk(rl, k=self.top_k, dim=-1)
                top_w = F.softmax(top_v, dim=-1)
                p_chart = torch.zeros_like(rl).scatter_(1, top_i, top_w)
            else:
                p_chart = F.softmax(rl, dim=-1)
            # Scale by P so mean chart weight is 1.0 across M switches (bf16-safe O(1) dynamic range!)
            s_n = (float(P) * p_chart[:, self.parent_idx.long()]).to(dt)
            act = (self._gate_act(F.linear(xf, self.w_gate)) * F.linear(xf, self.w_up)) * s_n
            y = F.linear(act, self.w_down)
        else:
            raise ValueError(f"Unknown ExactSwiGLUCoreOp mode: {self.mode}")

        if self.out_scale != 1.0:
            y = y * self.out_scale
        if self.w0 is not None:
            y = y + F.linear(xf, self.w0)
        return y.to(x.dtype)


@torch.no_grad()
def build_exact_swiglu_core(
    core_file: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Load a standalone `< 3B` Exact-SwiGLU RCM forged by `exact_swiglu_foundry.py`."""
    t0 = time.time()
    p = Path(core_file)
    if not p.exists():
        raise FileNotFoundError(f"Exact-SwiGLU RCM file not found: {p}")
    sd = load_safetensors(str(p), device="cpu")
    R = int(sd["num_layers"].item())
    mode_code = int(sd["swiglu_mode_code"].item()) if "swiglu_mode_code" in sd else 1
    mode_map = {0: "unwalled", 1: "router_gated", 2: "clone_merged", 3: "soft_chart"}
    mode = mode_map[mode_code]
    top_k = int(sd["top_k"].item()) if "top_k" in sd else 8
    renorm_live = bool(int(sd["renorm_live_cones"].item())) if "renorm_live_cones" in sd else False
    mirror_cap = float(sd["mirror_cap"].item()) if "mirror_cap" in sd else 0.0
    chart_temp = float(sd["chart_temp"].item()) if "chart_temp" in sd else 2.0

    ops: List[nn.Module] = []
    tot_params = 0
    tot_neurons = 0
    for L in range(R):
        pfx = f"L{L:02d}."
        wg = sd[pfx + "w_gate"].to(dtype)
        wu = sd[pfx + "w_up"].to(dtype)
        wd = sd[pfx + "w_down"].to(dtype)
        pidx = sd[pfx + "parent_idx"] if (pfx + "parent_idx") in sd else None
        coffs = sd[pfx + "cone_offsets"] if (pfx + "cone_offsets") in sd else None
        wr = sd[pfx + "w_route"].to(dtype) if (pfx + "w_route") in sd else None
        w0 = sd[pfx + "w0"].to(dtype) if (pfx + "w0") in sd else None
        osc = float(sd[pfx + "out_scale"].item()) if (pfx + "out_scale") in sd else 1.0
        op = ExactSwiGLUCoreOp(
            wg, wu, wd, mode=mode, parent_idx=pidx, cone_offsets=coffs, w_route=wr, w0=w0,
            top_k=top_k, out_scale=osc, renorm_live_cones=renorm_live, mirror_cap=mirror_cap,
            chart_temp=chart_temp,
        )
        tot_neurons += int(wg.shape[0])
        tot_params += sum(b.numel() for b in op.buffers())
        ops.append(op)

    return ops, {
        "core_name": f"exact_swiglu_{mode}",
        "mode": mode,
        "top_k": top_k,
        "total_swiglu_neurons": tot_neurons,
        "mean_neurons_per_layer": round(tot_neurons / max(R, 1), 1),
        "core_params_B": round(tot_params / 1e9, 4),
        "build_s": round(time.time() - t0, 2),
    }


class SubspaceExactSwiGLUCoreOp(nn.Module):
    """Subspace-Factorized Exact Infinite-Order SwiGLU Core (`0` experts, `0` Taylor approx, `0` SGD).

    Projects `x` onto the `r_in`-D entity-blind Reasoning Manifold `P_in [r_in, D]`, executes up to
    `30,000-50,000` REAL exact `SiLU(g~ . z) * (u~ . z) * d~` switches per layer in `r`-D space
    (`8x-14x` smaller per neuron than 2048-D, `~15x` faster at decode time!), and lifts back via
    `P_out [D, r_out]`. Optional `w0_orth` adds a clean zero-trivia linear map strictly on `(x - P_in^T z)`.
    """
    needs_router = True

    def __init__(
        self,
        p_in: torch.Tensor,                        # [r_in, D]
        p_out: torch.Tensor,                       # [D, r_out]
        w_gate_r: torch.Tensor,                    # [M, r_in] sorted by parent_idx
        w_up_r: torch.Tensor,                      # [M, r_in]
        w_down_r: torch.Tensor,                    # [r_out, M]
        parent_idx: torch.Tensor,                  # [M] uint8
        cone_offsets: Optional[torch.Tensor] = None,  # [257] int32 CSR offsets
        w0_orth: Optional[torch.Tensor] = None,    # optional [D, D] zero-trivia orthogonal linear residual
        top_k: int = 8,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.out_scale = float(out_scale)

        if cone_offsets is None:
            p_long = parent_idx.long()
            order = torch.argsort(p_long, stable=True)
            w_gate_r = w_gate_r[order]
            w_up_r = w_up_r[order]
            w_down_r = w_down_r[:, order]
            p_sorted = p_long[order]
            cnts = torch.bincount(p_sorted, minlength=256)
            cone_offsets = torch.zeros(257, dtype=torch.int32)
            cone_offsets[1:] = torch.cumsum(cnts, dim=0).to(torch.int32)
            parent_idx = p_sorted.to(torch.uint8)

        self.register_buffer("p_in", p_in.contiguous())
        self.register_buffer("p_out", p_out.contiguous())
        self.register_buffer("w_gate_r", w_gate_r.contiguous())
        self.register_buffer("w_up_r", w_up_r.contiguous())
        self.register_buffer("w_down_r", w_down_r.contiguous())
        self.register_buffer("parent_idx", parent_idx.to(torch.uint8).contiguous())
        self.register_buffer("cone_offsets", cone_offsets.to(torch.int32).contiguous())
        if w0_orth is not None:
            self.register_buffer("w0_orth", w0_orth.contiguous())
        else:
            self.w0_orth = None

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert router_logits is not None
        dt = self.p_in.dtype
        xf = x.to(dt)
        N = int(xf.shape[0])
        r_out = int(self.p_out.shape[1])

        z = F.linear(xf, self.p_in)                                       # [N, r_in]
        top_v, top_i = torch.topk(router_logits.float(), k=self.top_k, dim=-1)
        top_w = F.softmax(top_v, dim=-1).to(dt)

        offs = self.cone_offsets.tolist()
        y_r = torch.zeros((N, r_out), dtype=dt, device=xf.device)

        if N <= 8:
            # Blazing-fast exact CSR sparse decode (evaluates ONLY the 8 active cones in r-D!)
            for n in range(N):
                ti_n = top_i[n].tolist()
                tw_n = top_w[n]
                zn = z[n : n + 1]
                for j, e in enumerate(ti_n):
                    s0, s1 = offs[e], offs[e + 1]
                    if s0 >= s1:
                        continue
                    a_e = F.silu(F.linear(zn, self.w_gate_r[s0:s1])) * F.linear(zn, self.w_up_r[s0:s1])
                    y_r[n : n + 1].add_(F.linear(a_e, self.w_down_r[:, s0:s1]) * tw_n[j])
        else:
            # Fast expert-sorted batched prefill in r-D!
            flat_e = top_i.reshape(-1)
            flat_w = top_w.reshape(-1)
            flat_tok = torch.arange(N, device=xf.device).unsqueeze(1).expand(-1, self.top_k).reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            e_s = flat_e[order]
            tok_s = flat_tok[order]
            w_s = flat_w[order]
            cnts = torch.bincount(e_s, minlength=256).tolist()
            pos = 0
            for e in range(256):
                cnt = cnts[e]
                if cnt == 0:
                    continue
                s0, s1 = offs[e], offs[e + 1]
                idx = tok_s[pos : pos + cnt]
                we = w_s[pos : pos + cnt]
                pos += cnt
                if s0 >= s1:
                    continue
                ze = z[idx]
                a_e = F.silu(F.linear(ze, self.w_gate_r[s0:s1])) * F.linear(ze, self.w_up_r[s0:s1])
                y_r.index_add_(0, idx, F.linear(a_e, self.w_down_r[:, s0:s1]) * we.unsqueeze(-1))

        y = F.linear(y_r, self.p_out)
        if self.out_scale != 1.0:
            y = y * self.out_scale
        if self.w0_orth is not None:
            x_orth = xf - F.linear(z, self.p_in.T)
            y = y + F.linear(x_orth, self.w0_orth)
        return y.to(x.dtype)


@torch.no_grad()
def build_subspace_swiglu_core(
    core_file: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Load a standalone `< 3B` Subspace-Factorized Exact-SwiGLU RCM."""
    t0 = time.time()
    p = Path(core_file)
    sd = load_safetensors(str(p), device="cpu")
    R = int(sd["num_layers"].item())
    top_k = int(sd["top_k"].item()) if "top_k" in sd else 8

    ops: List[nn.Module] = []
    tot_params = 0
    tot_neurons = 0
    for L in range(R):
        pfx = f"L{L:02d}."
        p_in = sd[pfx + "p_in"].to(dtype)
        p_out = sd[pfx + "p_out"].to(dtype)
        wg = sd[pfx + "w_gate_r"].to(dtype)
        wu = sd[pfx + "w_up_r"].to(dtype)
        wd = sd[pfx + "w_down_r"].to(dtype)
        pidx = sd[pfx + "parent_idx"]
        coffs = sd[pfx + "cone_offsets"] if (pfx + "cone_offsets") in sd else None
        w0 = sd[pfx + "w0_orth"].to(dtype) if (pfx + "w0_orth") in sd else None
        osc = float(sd[pfx + "out_scale"].item()) if (pfx + "out_scale") in sd else 1.0
        op = SubspaceExactSwiGLUCoreOp(
            p_in, p_out, wg, wu, wd, pidx, cone_offsets=coffs, w0_orth=w0, top_k=top_k, out_scale=osc
        )
        tot_neurons += int(wg.shape[0])
        tot_params += sum(b.numel() for b in op.buffers())
        ops.append(op)

    return ops, {
        "core_name": "subspace_exact_swiglu",
        "r_in": int(ops[0].p_in.shape[0]),
        "r_out": int(ops[0].p_out.shape[1]),
        "total_swiglu_neurons": tot_neurons,
        "mean_neurons_per_layer": round(tot_neurons / max(R, 1), 1),
        "core_params_B": round(tot_params / 1e9, 4),
        "build_s": round(time.time() - t0, 2),
    }


class GatedBilinearCoreOp(nn.Module):
    """Exact Continuous Gated-Bilinear Core Operator (`0` of `256` MoE experts, strict `no_dc`, `det=0.0`).

    Computes:
        F(x) = W_0 x + U_out @ ( sum_{j=1}^{Q} s_j(x) * (U_j @ z(x)) )
    where:
      - `z(x) = F.linear(x, v_in)` if `v_in is not None` else `x` (full 2,048-D!)
      - `s(x)` concatenates `q_silu` Gauss-Newton synthesized full-`2048`-D smooth gates
        `cap(SiLU(G_silu @ x))` and optional `c_route` continuous eigen-charts
        `(softmax(router_logits / chart_temp) @ q_route) * q_route_scale` from the frozen `0.02B` router.
      - Strict `no_dc`: `x == 0 => W_0(0) == 0` and `z(0) == 0 => F(0) == 0` identically!
    """

    def __init__(
        self,
        w0: torch.Tensor,                        # [D, D]
        u_out: torch.Tensor,                     # [D, K]
        gb_u_mat: torch.Tensor,                  # [K, Q * r_in]
        v_in: Optional[torch.Tensor] = None,     # [r_in, D] (or None if r_in == D)
        g_silu: Optional[torch.Tensor] = None,   # [q_silu, D]
        q_route: Optional[torch.Tensor] = None,  # [E, c_route]
        q_route_scale: Optional[torch.Tensor] = None,  # [c_route]
        mirror_cap: float = 1.28,
        chart_temp: float = 0.75,
        z_inv_rms: float = 1.0,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("w0", w0.contiguous())
        self.register_buffer("u_out", u_out.contiguous())
        self.register_buffer("gb_u_mat", gb_u_mat.contiguous())
        if v_in is not None:
            self.register_buffer("v_in", v_in.contiguous())
        else:
            self.v_in = None
        if g_silu is not None and g_silu.numel() > 0:
            self.register_buffer("g_silu", g_silu.contiguous())
        else:
            self.g_silu = None
        if q_route is not None and q_route.numel() > 0:
            self.register_buffer("q_route", q_route.contiguous())
            self.register_buffer(
                "q_route_scale",
                q_route_scale.contiguous() if q_route_scale is not None else torch.ones(q_route.shape[1], dtype=w0.dtype),
            )
            self.needs_router = True
        else:
            self.q_route = None
            self.q_route_scale = None
            self.needs_router = False
        self.mirror_cap = float(mirror_cap)
        self.chart_temp = float(chart_temp)
        self.z_inv_rms = float(z_inv_rms)
        self.out_scale = float(out_scale)

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = self.w0.dtype
        xf = x.to(dt)
        N = int(xf.shape[0])

        z = F.linear(xf, self.v_in) if self.v_in is not None else xf
        if self.z_inv_rms != 1.0:
            z = z * self.z_inv_rms
        r_in = int(z.shape[1])

        s_parts: List[torch.Tensor] = []
        if self.g_silu is not None:
            g_pre = F.linear(xf, self.g_silu).float()
            sg = F.silu(g_pre)
            if self.mirror_cap > 0.0:
                c = self.mirror_cap
                sg = torch.where(sg > 0.0, c * torch.tanh(sg / c), sg)
            s_parts.append(sg.to(dt))
        if self.q_route is not None:
            assert router_logits is not None, "GatedBilinearCoreOp with q_route requires router_logits"
            p = F.softmax(router_logits.float() / max(self.chart_temp, 1e-4), dim=-1).to(dt)
            sr = (p @ self.q_route) * self.q_route_scale.unsqueeze(0)
            s_parts.append(sr)

        s_all = torch.cat(s_parts, dim=-1) if len(s_parts) > 1 else s_parts[0]  # [N, Q]
        Q = int(s_all.shape[1])
        phi = (s_all.unsqueeze(2) * z.unsqueeze(1)).reshape(N, Q * r_in)
        y_k = F.linear(phi, self.gb_u_mat)
        y = F.linear(xf, self.w0) + F.linear(y_k, self.u_out)
        if self.out_scale != 1.0:
            y = y * self.out_scale
        return y.to(x.dtype)


@torch.no_grad()
def build_gated_bilinear_core(
    core_file: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Load a standalone `< 3B` Continuous Gated-Bilinear RCM (`0` of `256` MoE experts)."""
    t0 = time.time()
    p = Path(core_file)
    sd = load_safetensors(str(p), device="cpu")
    R = int(sd["num_layers"].item())
    m_cap = float(sd["mirror_cap"].item()) if "mirror_cap" in sd else 1.28
    c_temp = float(sd["chart_temp"].item()) if "chart_temp" in sd else 0.75

    ops: List[nn.Module] = []
    tot_params = 0
    for L in range(R):
        pfx = f"L{L:02d}."
        w0 = sd[pfx + "w0"].to(dtype)
        u_out = sd[pfx + "u_out"].to(dtype)
        gb_u = sd[pfx + "gb_u_mat"].to(dtype)
        v_in = sd[pfx + "v_in"].to(dtype) if (pfx + "v_in") in sd else None
        g_silu = sd[pfx + "g_silu"].to(dtype) if (pfx + "g_silu") in sd else None
        q_rt = sd[pfx + "q_route"].to(dtype) if (pfx + "q_route") in sd else None
        q_sc = sd[pfx + "q_route_scale"].to(dtype) if (pfx + "q_route_scale") in sd else None
        z_inv = float(sd[pfx + "z_inv_rms"].item()) if (pfx + "z_inv_rms") in sd else 1.0
        op = GatedBilinearCoreOp(
            w0=w0, u_out=u_out, gb_u_mat=gb_u, v_in=v_in, g_silu=g_silu,
            q_route=q_rt, q_route_scale=q_sc, mirror_cap=m_cap, chart_temp=c_temp, z_inv_rms=z_inv,
        )
        tot_params += sum(b.numel() for b in op.buffers())
        ops.append(op)

    return ops, {
        "core_name": "gated_bilinear_continuous_field",
        "num_layers": R,
        "mirror_cap": m_cap,
        "chart_temp": c_temp,
        "core_params_B": round(tot_params / 1e9, 4),
        "build_s": round(time.time() - t0, 2),
    }


class SoftRouterSwiGLUCoreOp(nn.Module):
    """Exact Zero-Overfit Continuous `C^inf` Soft-Router SwiGLU + Smooth Tail Core (`0` SGD, `no_dc`, `det=0.0`).

    Computes:
        F(x) = out_scale * ( W_0 x + alpha_sw * U_out @ W_down @ ( p_{e(m)}^{(T)}(x) * cap_silu(W_gate x) * (W_up z_u(x)) ) )
    where:
      - `p^{(T)}(x) = softmax(router_logits / chart_temp)` is the smooth `C^inf` router field (ZERO hard Top-8 spikes!),
      - `W_gate [M, D]` ALWAYS acts on FULL `2,048`-D `x` (never truncates gate directions!),
      - `W_up` acts on full `2,048`-D `x` (when `v_up is None`) or `v_up @ x` (`r_u`),
      - `W_down` writes directly to `2,048`-D (when `u_out is None`) or `K`-D smooth subspace `U_out` (`0%` trivia!),
      - Strict `no_dc`: `x == 0 => W_0(0) == 0` and `W_up(0) == 0 => F(0) == 0` identically!
    """

    def __init__(
        self,
        w0: torch.Tensor,                        # [D, D]
        w_gate: torch.Tensor,                    # [M, D]
        w_up: torch.Tensor,                      # [M, r_u]
        w_down: torch.Tensor,                    # [K_or_D, M]
        parent_e: torch.Tensor,                  # [M] int16/long in 0..255
        v_up: Optional[torch.Tensor] = None,     # [r_u, D] or None
        u_out: Optional[torch.Tensor] = None,    # [D, K] or None
        mirror_cap: float = 1.28,
        chart_temp: float = 0.75,
        sw_scale: float = 1.0,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("w0", w0.contiguous())
        self.register_buffer("w_gate", w_gate.contiguous())
        self.register_buffer("w_up", w_up.contiguous())
        self.register_buffer("w_down", w_down.contiguous())
        self.register_buffer("parent_e", parent_e.to(torch.long).contiguous())
        if v_up is not None:
            self.register_buffer("v_up", v_up.contiguous())
        else:
            self.v_up = None
        if u_out is not None:
            self.register_buffer("u_out", u_out.contiguous())
        else:
            self.u_out = None
        self.mirror_cap = float(mirror_cap)
        self.chart_temp = float(chart_temp)
        self.sw_scale = float(sw_scale)
        self.out_scale = float(out_scale)
        self.needs_router = True

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert router_logits is not None, "SoftRouterSwiGLUCoreOp requires router_logits"
        dt = self.w0.dtype
        xf = x.to(dt)
        p = F.softmax(router_logits.float() / max(self.chart_temp, 1e-4), dim=-1)  # [N, E]
        pm = p.index_select(1, self.parent_e)  # [N, M] fp32

        g_pre = F.linear(xf, self.w_gate).float()
        sg = F.silu(g_pre)
        if self.mirror_cap > 0.0:
            c = self.mirror_cap
            sg = torch.where(sg > 0.0, c * torch.tanh(sg / c), sg)

        zu = F.linear(xf, self.v_up) if self.v_up is not None else xf
        u_pre = F.linear(zu, self.w_up).float()
        h = (pm * sg * u_pre).to(dt)

        y_sw = F.linear(h, self.w_down)
        if self.u_out is not None:
            y_sw = F.linear(y_sw, self.u_out)
        if self.sw_scale != 1.0:
            y_sw = y_sw * self.sw_scale

        y = F.linear(xf, self.w0) + y_sw
        if self.out_scale != 1.0:
            y = y * self.out_scale
        return y.to(x.dtype)


@torch.no_grad()
def build_softrouter_swiglu_core(
    core_file: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    t0 = time.time()
    p = Path(core_file)
    sd = load_safetensors(str(p), device="cpu")
    R = int(sd["num_layers"].item())
    m_cap = float(sd["mirror_cap"].item()) if "mirror_cap" in sd else 1.28
    c_temp = float(sd["chart_temp"].item()) if "chart_temp" in sd else 0.75

    ops: List[nn.Module] = []
    tot_params = 0
    tot_neurons = 0
    for L in range(R):
        pfx = f"L{L:02d}."
        w0 = sd[pfx + "w0"].to(dtype)
        wg = sd[pfx + "sr_w_gate"].to(dtype)
        wu = sd[pfx + "sr_w_up"].to(dtype)
        wd = sd[pfx + "sr_w_down"].to(dtype)
        pe = sd[pfx + "sr_parent_e"].to(torch.long)
        v_up = sd[pfx + "sr_v_up"].to(dtype) if (pfx + "sr_v_up") in sd else None
        u_out = sd[pfx + "sr_u_out"].to(dtype) if (pfx + "sr_u_out") in sd else None
        sw_sc = float(sd[pfx + "sr_sw_scale"].item()) if (pfx + "sr_sw_scale") in sd else 1.0
        o_sc = float(sd[pfx + "sr_out_scale"].item()) if (pfx + "sr_out_scale") in sd else 1.0
        op = SoftRouterSwiGLUCoreOp(
            w0=w0, w_gate=wg, w_up=wu, w_down=wd, parent_e=pe,
            v_up=v_up, u_out=u_out, mirror_cap=m_cap, chart_temp=c_temp,
            sw_scale=sw_sc, out_scale=o_sc,
        )
        # Count float weight buffers (exclude tiny 2.5k int16 parent indices from param B or include — negligible 0.1M!)
        tot_params += sum(b.numel() for name, b in op.named_buffers() if name != "parent_e")
        tot_neurons += int(wg.shape[0])
        ops.append(op)

    return ops, {
        "core_name": "softrouter_swiglu_continuous_field",
        "num_layers": R,
        "mirror_cap": m_cap,
        "chart_temp": c_temp,
        "mean_neurons_per_layer": round(tot_neurons / max(R, 1), 1),
        "core_params_B": round(tot_params / 1e9, 4),
        "build_s": round(time.time() - t0, 2),
    }


class HybridPolyRBFKernelCoreOp(nn.Module):
    """Unified Continuous Field Operator: `W_0 + ExactPoly2(r) + Multi-Scale MoE Router x Spherical-RBF` (`0` SGD, `no_dc`, `det=0.0`).

    Computes:
        F(x) = out_scale * ( W_0 x + U_out @ W_feat @ [ poly2(V_p2 x * z_sc),  rad(x) * (p^{(T)}(x) @ P_C^T) * exp(-(1 - x_hat @ C^T) / sig^2) ] )
    where:
      - `ExactPoly2` block (`v_p2 is not None`): exact upper-triangular degree-2 monomials `z_i * z_j` (`0` for `x == 0`),
      - `Router x SphRBF` block (`c_mat is not None`): full-`2,048`-D multi-scale spherical RBF modulated by ALL `256`
        continuous `C^inf` Softmax router coordinates `p^{(T)}(x)`, with radial envelope `rad(x) = ||x|| * tanh(||x|| / x_rms)`
        matching `capped_silu(g^T x) * (u^T x)` (`~ ||x||^2` near 0, `~ ||x||` at large `||x||`, strictly `0` at `x == 0`!),
      - Supports pure ultra-compact `0.35B` `ExactPoly2` (`c_mat=None`, `needs_router=False`) OR full `0.78B` Hybrid (`needs_router=True`).
    """

    def __init__(
        self,
        w0: torch.Tensor,                        # [D, D]
        u_out: torch.Tensor,                     # [D, K]
        w_feat: torch.Tensor,                    # [K, P_tot]
        col_inv: Optional[torch.Tensor] = None,  # [P_tot] fp32 feature RMS normalizer (applied in fp32 before bf16!)
        v_p2: Optional[torch.Tensor] = None,     # [r_p2, D]
        z_p2_sc: Optional[torch.Tensor] = None,  # [r_p2]
        c_mat: Optional[torch.Tensor] = None,    # [M, D] unit-norm centers
        p_c: Optional[torch.Tensor] = None,      # [M, E] router signatures
        inv_sig2: Optional[torch.Tensor] = None, # [M] per-center 1/sigma^2 bandwidth
        x_rms: float = 1.0,
        chart_temp: float = 0.75,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("w0", w0.contiguous())
        self.register_buffer("u_out", u_out.contiguous())
        self.register_buffer("w_feat", w_feat.contiguous())
        if col_inv is not None:
            self.register_buffer("col_inv", col_inv.float().contiguous())
        else:
            self.col_inv = None
        if v_p2 is not None and v_p2.numel() > 0:
            self.register_buffer("v_p2", v_p2.contiguous())
            self.register_buffer(
                "z_p2_sc",
                z_p2_sc.contiguous() if z_p2_sc is not None else torch.ones(v_p2.shape[0], dtype=w0.dtype),
            )
            ti, tj = torch.triu_indices(int(v_p2.shape[0]), int(v_p2.shape[0]))
            self.register_buffer("tri_i", ti.contiguous())
            self.register_buffer("tri_j", tj.contiguous())
        else:
            self.v_p2 = None
            self.z_p2_sc = None
            self.tri_i = None
            self.tri_j = None

        if c_mat is not None and c_mat.numel() > 0:
            self.register_buffer("c_mat", c_mat.contiguous())
            self.register_buffer("p_c", p_c.contiguous())
            self.register_buffer("inv_sig2", inv_sig2.contiguous())
            self.needs_router = True
        else:
            self.c_mat = None
            self.p_c = None
            self.inv_sig2 = None
            self.needs_router = False

        self.x_rms = float(max(x_rms, 1e-5))
        self.chart_temp = float(chart_temp)
        self.out_scale = float(out_scale)

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = self.w0.dtype
        xf = x.to(dt)
        feats: List[torch.Tensor] = []

        if self.v_p2 is not None:
            z = F.linear(xf, self.v_p2).float() * self.z_p2_sc.float().unsqueeze(0)
            feats.append(z[:, self.tri_i] * z[:, self.tri_j])

        if self.c_mat is not None:
            assert router_logits is not None, "HybridPolyRBFKernelCoreOp with c_mat requires router_logits"
            x_fl = x.float()
            xn = x_fl.norm(dim=-1, keepdim=True)
            xh = (x_fl / xn.clamp_min(1e-6)).to(dt)
            rad = xn * torch.tanh(xn / self.x_rms)
            dot = F.linear(xh, self.c_mat).float()
            dist = (1.0 - dot).clamp_min(0.0)
            p = F.softmax(router_logits.float() / max(self.chart_temp, 1e-4), dim=-1).to(dt)
            pdot = F.linear(p, self.p_c).float()
            rbf = rad * pdot * torch.exp(-dist * self.inv_sig2.float().unsqueeze(0))
            feats.append(rbf)

        phi = torch.cat(feats, dim=-1) if len(feats) > 1 else feats[0]
        if self.col_inv is not None:
            phi = phi * self.col_inv.unsqueeze(0)
        y_k = F.linear(phi.to(dt), self.w_feat)
        y = F.linear(xf, self.w0) + F.linear(y_k, self.u_out)
        if self.out_scale != 1.0:
            y = y * self.out_scale
        return y.to(x.dtype)


@torch.no_grad()
def build_hybrid_poly_rbf_core(
    core_file: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    t0 = time.time()
    p = Path(core_file)
    sd = load_safetensors(str(p), device="cpu")
    R = int(sd["num_layers"].item())
    c_temp = float(sd["chart_temp"].item()) if "chart_temp" in sd else 0.75

    ops: List[nn.Module] = []
    tot_params = 0
    for L in range(R):
        pfx = f"L{L:02d}."
        w0 = sd[pfx + "w0"].to(dtype)
        u_out = sd[pfx + "kr_u_out"].to(dtype)
        w_feat = sd[pfx + "kr_w_feat"].to(dtype)
        col_inv = sd[pfx + "kr_col_inv"].float() if (pfx + "kr_col_inv") in sd else None
        v_p2 = sd[pfx + "kr_v_p2"].to(dtype) if (pfx + "kr_v_p2") in sd else None
        z_sc = sd[pfx + "kr_z_p2_sc"].to(dtype) if (pfx + "kr_z_p2_sc") in sd else None
        c_mat = sd[pfx + "kr_c_mat"].to(dtype) if (pfx + "kr_c_mat") in sd else None
        p_c = sd[pfx + "kr_p_c"].to(dtype) if (pfx + "kr_p_c") in sd else None
        inv_s2 = sd[pfx + "kr_inv_sig2"].to(dtype) if (pfx + "kr_inv_sig2") in sd else None
        x_rms = float(sd[pfx + "kr_x_rms"].item()) if (pfx + "kr_x_rms") in sd else 1.0
        o_sc = float(sd[pfx + "kr_out_scale"].item()) if (pfx + "kr_out_scale") in sd else 1.0
        op = HybridPolyRBFKernelCoreOp(
            w0=w0, u_out=u_out, w_feat=w_feat, col_inv=col_inv, v_p2=v_p2, z_p2_sc=z_sc,
            c_mat=c_mat, p_c=p_c, inv_sig2=inv_s2, x_rms=x_rms, chart_temp=c_temp, out_scale=o_sc,
        )
        tot_params += sum(b.numel() for nm, b in op.named_buffers() if nm not in ("tri_i", "tri_j"))
        ops.append(op)

    return ops, {
        "core_name": "hybrid_poly_rbf_continuous_field",
        "num_layers": R,
        "chart_temp": c_temp,
        "core_params_B": round(tot_params / 1e9, 4),
        "build_s": round(time.time() - t0, 2),
    }


class UnifiedBilinearCoreOp(nn.Module):
    """Zero-Room, Zero-SiLU, Full-2048-D Smooth-Router Bilinear Continuous Field (`0` SGD!).

        F(x) = out_scale * ( W_0 x + D ( (R p_r(x)) * (G x) * (U x) ) )

    where `p_r(x) = [1.0, ((softmax(router_logits / chart_temp) - p_bar) @ C_r) * inv_pc_rms]`.
    Exact `no_dc` (`F(0) == 0.0`), exact `det == 0.0`, `0.0000` bf16 drift, `0` of `256` expert rooms!
    """

    needs_router = True

    def __init__(
        self,
        w0: torch.Tensor,          # [D, D]
        g_mat: torch.Tensor,       # [M, D]
        u_mat: torch.Tensor,       # [M, D]
        d_mat: torch.Tensor,       # [D, M]
        r_mat: torch.Tensor,       # [M, R_p]
        p_bar: torch.Tensor,       # [E]
        c_route: torch.Tensor,     # [E, R_p - 1]
        inv_pc_rms: float = 1.0,
        chart_temp: float = 0.75,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("w0", w0.contiguous())
        self.register_buffer("g_mat", g_mat.contiguous())
        self.register_buffer("u_mat", u_mat.contiguous())
        self.register_buffer("d_mat", d_mat.contiguous())
        self.register_buffer("r_mat", r_mat.contiguous())
        self.register_buffer("p_bar", p_bar.float().contiguous())
        self.register_buffer("c_route", c_route.float().contiguous())
        self.inv_pc_rms = float(inv_pc_rms)
        self.chart_temp = float(chart_temp)
        self.out_scale = float(out_scale)

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert router_logits is not None, "UnifiedBilinearCoreOp requires smooth router_logits"
        dt = self.w0.dtype
        xb = x.to(dt)
        if self.chart_temp < 0.0:
            probs = F.softmax(router_logits.float(), dim=-1)
            tv, ti = torch.topk(probs, k=8, dim=-1)
            tw = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            p = torch.zeros_like(probs)
            p.scatter_(1, ti, tw)
        else:
            p = F.softmax(router_logits.float() / max(self.chart_temp, 1e-4), dim=-1)
        alpha = ((p - self.p_bar.unsqueeze(0)) @ self.c_route) * self.inv_pc_rms
        pr = torch.cat([torch.ones((int(x.shape[0]), 1), dtype=torch.float32, device=x.device), alpha], dim=-1)
        h = F.linear(pr.to(dt), self.r_mat).float() * F.linear(xb, self.g_mat).float() * F.linear(xb, self.u_mat).float()
        y = F.linear(xb, self.w0).float() + F.linear(h.to(dt), self.d_mat).float()
        if self.out_scale != 1.0:
            y = y * self.out_scale
        return y.to(x.dtype)


@torch.no_grad()
def build_unified_bilinear_core(
    core_file: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    t0 = time.time()
    sd = load_safetensors(str(core_file), device="cpu")
    R = int(sd["num_layers"].item()) if "num_layers" in sd else 40
    c_temp = float(sd["chart_temp"].item()) if "chart_temp" in sd else 0.75

    ops: List[nn.Module] = []
    tot_params = 0
    for L in range(R):
        pfx = f"L{L:02d}."
        op = UnifiedBilinearCoreOp(
            w0=sd[pfx + "ub_w0"].to(dtype),
            g_mat=sd[pfx + "ub_g_mat"].to(dtype),
            u_mat=sd[pfx + "ub_u_mat"].to(dtype),
            d_mat=sd[pfx + "ub_d_mat"].to(dtype),
            r_mat=sd[pfx + "ub_r_mat"].to(dtype),
            p_bar=sd[pfx + "ub_p_bar"].float(),
            c_route=sd[pfx + "ub_c_route"].float(),
            inv_pc_rms=float(sd[pfx + "ub_inv_pc_rms"].item()),
            chart_temp=c_temp,
            out_scale=float(sd[pfx + "ub_out_scale"].item()) if (pfx + "ub_out_scale") in sd else 1.0,
        )
        tot_params += sum(b.numel() for b in op.buffers())
        ops.append(op)

    return ops, {
        "core_name": "unified_bilinear_continuous_field",
        "num_layers": R,
        "chart_temp": c_temp,
        "core_params_B": round(tot_params / 1e9, 4),
        "build_s": round(time.time() - t0, 2),
    }


class UniSwiGLUCoreOp(nn.Module):
    """Zero-Room, Full-2048-D Smooth-Router `capped_SiLU` Unified SwiGLU Continuous Field (`0` SGD!).

        F(x) = out_scale * ( W_0 x + D ( (R p_r(x)) * capped_SiLU(G x, mirror_cap) * (U x) ) )

    where `p_r(x) = [1.0, ((softmax(router_logits / chart_temp) - p_bar) @ C_r) * inv_pc_rms]`.
    Exact `no_dc` (`F(0) == 0.0`), exact `det == 0.0`, `0.0000` bf16 drift, `0` of `256` expert rooms!
    """

    needs_router = True

    def __init__(
        self,
        w0: torch.Tensor,          # [D, D]
        g_mat: torch.Tensor,       # [M, D]
        u_mat: torch.Tensor,       # [M, D]
        d_mat: torch.Tensor,       # [D, M]
        r_mat: torch.Tensor,       # [M, R_p]
        p_bar: torch.Tensor,       # [E]
        c_route: torch.Tensor,     # [E, R_p - 1]
        inv_pc_rms: float = 1.0,
        chart_temp: float = 0.75,
        mirror_cap: float = 1.28,
        out_scale: float = 1.0,
        p_in: Optional[torch.Tensor] = None,
        p_out: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.register_buffer("w0", w0.contiguous())
        self.register_buffer("g_mat", g_mat.contiguous())
        self.register_buffer("u_mat", u_mat.contiguous())
        self.register_buffer("d_mat", d_mat.contiguous())
        self.register_buffer("r_mat", r_mat.contiguous())
        self.register_buffer("p_bar", p_bar.float().contiguous())
        self.register_buffer("c_route", c_route.float().contiguous())
        self.full_router_probs = (int(c_route.numel()) == 0)
        self.has_bottleneck = (p_in is not None and p_out is not None)
        if self.has_bottleneck:
            assert p_in is not None and p_out is not None
            self.register_buffer("p_in", p_in.contiguous())
            self.register_buffer("p_out", p_out.contiguous())
        self.inv_pc_rms = float(inv_pc_rms)
        self.chart_temp = float(chart_temp)
        self.mirror_cap = float(mirror_cap)
        self.out_scale = float(out_scale)

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert router_logits is not None, "UniSwiGLUCoreOp requires smooth router_logits"
        dt = self.w0.dtype
        xb = x.to(dt)
        if self.chart_temp < 0.0:
            probs = F.softmax(router_logits.float(), dim=-1)
            tv, ti = torch.topk(probs, k=8, dim=-1)
            tw = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            p = torch.zeros_like(probs)
            p.scatter_(1, ti, tw)
        else:
            p = F.softmax(router_logits.float() / max(self.chart_temp, 1e-4), dim=-1)
        if self.full_router_probs:
            pr = p * self.inv_pc_rms
        else:
            alpha = ((p - self.p_bar.float().unsqueeze(0)) @ self.c_route.float()) * self.inv_pc_rms
            pr = torch.cat([torch.ones((int(x.shape[0]), 1), dtype=torch.float32, device=x.device), alpha], dim=-1)
        zb = F.linear(xb, self.p_in) if self.has_bottleneck else xb
        gz = F.linear(zb, self.g_mat).float()
        gs = F.silu(gz)
        if self.mirror_cap > 0.0:
            c = self.mirror_cap
            gs = torch.where(gs > 0.0, c * torch.tanh(gs / c), gs)
        h = F.linear(pr.to(dt), self.r_mat).float() * gs * F.linear(zb, self.u_mat).float()
        nl = F.linear(h.to(dt), self.d_mat)
        if self.has_bottleneck:
            nl = F.linear(nl, self.p_out)
        y = F.linear(xb, self.w0).float() + nl.float()
        if self.out_scale != 1.0:
            y = y * self.out_scale
        return y.to(x.dtype)


class LowRankLinear(nn.Module):
    """Exact zero-SGD compressed linear projection `y = B (A x)` with honest `r * (Dout + Din)` real parameters."""

    def __init__(self, B: torch.Tensor, A: torch.Tensor) -> None:
        super().__init__()
        self.out_features = int(B.shape[0])
        self.in_features = int(A.shape[1])
        self.rank = int(A.shape[0])
        self.A = nn.Parameter(A.contiguous(), requires_grad=False)
        self.B = nn.Parameter(B.contiguous(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.A), self.B)


class ZeroCoreOp(nn.Module):
    """Zero-parameter MoE core op (`0` params, `no_dc == 0.0`) when residual folds cleanly into `shared_expert`."""

    needs_router = False

    def forward(self, x: torch.Tensor, a_out: torch.Tensor, router_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        return torch.zeros_like(x)


class LowRankLinearCoreOp(nn.Module):
    """Ultra-compact zero-router low-rank residual operator `y = B (A x)` (`no_dc == 0.0`, `0` experts!)."""

    needs_router = False

    def __init__(self, B: torch.Tensor, A: torch.Tensor, out_scale: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("A", A.contiguous())
        self.register_buffer("B", B.contiguous())
        self.out_scale = float(out_scale)

    def forward(self, x: torch.Tensor, a_out: torch.Tensor, router_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        xb = x.to(self.A.dtype)
        y = F.linear(F.linear(xb, self.A), self.B)
        if self.out_scale != 1.0:
            y = y * self.out_scale
        return y.to(x.dtype)


class DenseSwiGLUCoreOp(nn.Module):
    """Pure unified dense unrouted SwiGLU operator (`0` experts, `0` router, `no_dc == 0.0`) with optional low-rank W0 & IO bottleneck."""

    needs_router = False

    def __init__(
        self,
        g_mat: torch.Tensor,                  # [M, r_in]
        u_mat: torch.Tensor,                  # [M, r_in]
        d_mat: torch.Tensor,                  # [r_out, M]
        w0: Optional[torch.Tensor] = None,    # [D, D] optional full linear skip
        w0_B: Optional[torch.Tensor] = None,  # [D, r0] optional low-rank linear skip
        w0_A: Optional[torch.Tensor] = None,  # [r0, D]
        p_in: Optional[torch.Tensor] = None,  # [r_in, D]
        p_out: Optional[torch.Tensor] = None, # [D, r_out]
        mirror_cap: float = 0.0,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("g_mat", g_mat.contiguous())
        self.register_buffer("u_mat", u_mat.contiguous())
        self.register_buffer("d_mat", d_mat.contiguous())
        self.has_w0 = w0 is not None
        self.has_w0_lr = (w0_B is not None and w0_A is not None)
        if self.has_w0:
            assert w0 is not None
            self.register_buffer("w0", w0.contiguous())
        if self.has_w0_lr:
            assert w0_B is not None and w0_A is not None
            self.register_buffer("w0_B", w0_B.contiguous())
            self.register_buffer("w0_A", w0_A.contiguous())
        self.has_bneck = (p_in is not None and p_out is not None)
        if self.has_bneck:
            assert p_in is not None and p_out is not None
            self.register_buffer("p_in", p_in.contiguous())
            self.register_buffer("p_out", p_out.contiguous())
        self.mirror_cap = float(mirror_cap)
        self.out_scale = float(out_scale)

    def forward(self, x: torch.Tensor, a_out: torch.Tensor, router_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        dt = self.g_mat.dtype
        xb = x.to(dt)
        z = F.linear(xb, self.p_in) if self.has_bneck else xb
        gs = F.silu(F.linear(z, self.g_mat).float())
        if self.mirror_cap > 0.0:
            c = self.mirror_cap
            gs = torch.where(gs > 0.0, c * torch.tanh(gs / c), gs)
        h = gs * F.linear(z, self.u_mat).float()
        nl = F.linear(h.to(dt), self.d_mat)
        if self.has_bneck:
            nl = F.linear(nl, self.p_out)
        y = nl.float()
        if self.has_w0:
            y = y + F.linear(xb, self.w0).float()
        elif self.has_w0_lr:
            y = y + F.linear(F.linear(xb, self.w0_A), self.w0_B).float()
        if self.out_scale != 1.0:
            y = y * self.out_scale
        return y.to(x.dtype)


class PureStaticSwiGLUCoreOp(nn.Module):
    """100% Zero-Fitting Pure-Geometry SwiGLU Operator (`0` walks, `0` rollouts, `0` ridge fitting, `no_dc == 0.0`).

    Executes directly extracted static surviving (and optionally subspace-projected / static-clone-merged)
    SwiGLU circuits natively on Apple M5 with:
      - Optional exact static IO subspace (`p_in [r_in, D]`, `p_out [D, r_out]`) — 4x-8x smaller per neuron!
      - Optional exact `E2+` per-neuron `presilu_z_pos` shaving (`s_g`, `gate_blend`, `gate_c`)!
      - Three routing modes (`unwalled`, `sparse_cone`, `clone_merged`) supporting BOTH smooth sharp
        all-256 softmax (`top_k=256, router_temp=0.45`, zero hard cutoff!) and fast CSR `top_k=8` decode!
    """

    def __init__(
        self,
        w_gate: torch.Tensor,                           # [M, r_in]
        w_up: torch.Tensor,                             # [M, r_in]
        w_down: torch.Tensor,                           # [r_out, M]
        p_in: Optional[torch.Tensor] = None,            # [r_in, D]
        p_out: Optional[torch.Tensor] = None,           # [D, r_out]
        parent_idx: Optional[torch.Tensor] = None,      # [M] uint8 (for sparse_cone)
        cone_offsets: Optional[torch.Tensor] = None,    # [257] int32 CSR offsets
        w_route: Optional[torch.Tensor] = None,         # [256, M] continuous routing weights (for clone_merged)
        s_g: Optional[torch.Tensor] = None,             # [M] fp32 intrinsic gate std (optional presilu_z_pos)
        gate_blend: Optional[torch.Tensor] = None,      # [M] fp32 continuous blend in [0, 1]
        gate_c: float = 0.50,
        top_k: int = 8,                                 # 256 => smooth all-256 softmax (zero cutoff!)
        router_temp: float = 1.0,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.gate_c = float(gate_c)
        self.top_k = int(top_k)
        self.router_temp = float(router_temp)
        self.out_scale = float(out_scale)
        self.has_bneck = (p_in is not None and p_out is not None)
        self.has_z_shave = (s_g is not None)

        if w_route is not None:
            self.route_mode = "clone_merged"
            self.needs_router = True
        elif parent_idx is not None:
            self.route_mode = "sparse_cone"
            self.needs_router = True
            if cone_offsets is None:
                p_long = parent_idx.long()
                order = torch.argsort(p_long, stable=True)
                w_gate = w_gate[order]
                w_up = w_up[order]
                w_down = w_down[:, order]
                if s_g is not None:
                    s_g = s_g[order]
                if gate_blend is not None:
                    gate_blend = gate_blend[order]
                p_sorted = p_long[order]
                cnts = torch.bincount(p_sorted, minlength=256)
                cone_offsets = torch.zeros(257, dtype=torch.int32)
                cone_offsets[1:] = torch.cumsum(cnts, dim=0).to(torch.int32)
                parent_idx = p_sorted.to(torch.uint8)
        else:
            self.route_mode = "unwalled"
            self.needs_router = False

        self.register_buffer("w_gate", w_gate.contiguous())
        self.register_buffer("w_up", w_up.contiguous())
        self.register_buffer("w_down", w_down.contiguous())
        if self.has_bneck:
            assert p_in is not None and p_out is not None
            self.register_buffer("p_in", p_in.contiguous())
            self.register_buffer("p_out", p_out.contiguous())
        if parent_idx is not None:
            self.register_buffer("parent_idx", parent_idx.to(torch.uint8).contiguous())
        if cone_offsets is not None:
            self.register_buffer("cone_offsets", cone_offsets.to(torch.int32).contiguous())
        if w_route is not None:
            self.register_buffer("w_route", w_route.contiguous())
        if s_g is not None:
            self.register_buffer("s_g", s_g.float().contiguous())
        if gate_blend is not None:
            self.register_buffer("gate_blend", gate_blend.float().contiguous())

    def _gate_act_slice(self, g_pre: torch.Tensor, s0: int = 0, s1: Optional[int] = None) -> torch.Tensor:
        gf = g_pre.float()
        if not self.has_z_shave:
            return F.silu(gf)
        sg = self.s_g[s0:s1] if s1 is not None else self.s_g
        sg = sg.clamp_min(1e-4)
        z = gf / sg
        c = self.gate_c
        z_cap = torch.where(z > 0.0, c * torch.tanh(z / c), z)
        if hasattr(self, "gate_blend"):
            gb = self.gate_blend[s0:s1] if s1 is not None else self.gate_blend
            z_sm = z + gb * (z_cap - z)
        else:
            z_sm = z_cap
        return F.silu(sg * z_sm)

    def _route_probs(self, router_logits: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        rl = router_logits.float() / max(self.router_temp, 1e-4)
        E = int(rl.shape[-1])
        if self.top_k >= E:
            return F.softmax(rl, dim=-1), None, None
        tv, ti = torch.topk(rl, k=self.top_k, dim=-1)
        tw = F.softmax(tv, dim=-1)
        return torch.zeros_like(rl).scatter_(1, ti, tw), ti, tw

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dt = self.w_gate.dtype
        xb = x.to(dt)
        N = int(xb.shape[0])
        M = int(self.w_gate.shape[0])
        if M == 0:
            return torch.zeros_like(x)

        z = F.linear(xb, self.p_in) if self.has_bneck else xb
        r_out = int(self.w_down.shape[0])

        if self.route_mode == "unwalled":
            act = self._gate_act_slice(F.linear(z, self.w_gate)) * F.linear(z, self.w_up).float()
            y_r = F.linear(act.to(dt), self.w_down)
        elif self.route_mode == "clone_merged":
            assert router_logits is not None
            p_full, ti, tw = self._route_probs(router_logits)
            if ti is not None and tw is not None:
                s_n = (self.w_route[ti].float() * tw.unsqueeze(-1)).sum(dim=-2)
            else:
                s_n = p_full @ self.w_route.float()
            act = self._gate_act_slice(F.linear(z, self.w_gate)) * F.linear(z, self.w_up).float() * s_n
            y_r = F.linear(act.to(dt), self.w_down)
        else:
            # sparse_cone: blazing-fast CSR decode for Top-K when N <= 8, dense/batched for smooth all-256 or prefill!
            assert router_logits is not None
            p_full, ti, tw = self._route_probs(router_logits)
            if ti is not None and tw is not None and N <= 8 and hasattr(self, "cone_offsets"):
                offs = self.cone_offsets.tolist()
                y_r = torch.zeros((N, r_out), dtype=torch.float32, device=xb.device)
                for n in range(N):
                    ti_n = ti[n].tolist()
                    tw_n = tw[n]
                    zn = z[n : n + 1]
                    for j, e in enumerate(ti_n):
                        s0, s1 = offs[e], offs[e + 1]
                        if s0 >= s1:
                            continue
                        a_e = self._gate_act_slice(F.linear(zn, self.w_gate[s0:s1]), s0, s1) * F.linear(zn, self.w_up[s0:s1]).float()
                        y_r[n : n + 1].add_(F.linear(a_e.to(dt), self.w_down[:, s0:s1]).float() * tw_n[j])
                y_r = y_r.to(dt)
            else:
                s_n = p_full[:, self.parent_idx.long()]
                act = self._gate_act_slice(F.linear(z, self.w_gate)) * F.linear(z, self.w_up).float() * s_n
                y_r = F.linear(act.to(dt), self.w_down)

        y = F.linear(y_r, self.p_out).float() if self.has_bneck else y_r.float()
        if self.out_scale != 1.0:
            y = y * self.out_scale
        return y.to(x.dtype)


@torch.no_grad()
def build_pure0tok_rcm_core(
    core_file: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Loader for heterogeneous pure-0-token RCM checkpoints (`zero` / `lr_lin` / `dense_swiglu` / `uniswiglu` / `pure_static_swiglu`)."""
    t0 = time.time()
    sd = load_safetensors(str(core_file), device="cpu")
    R = int(sd["num_layers"].item()) if "num_layers" in sd else 40

    ops: List[nn.Module] = []
    sh_deltas: List[Optional[torch.Tensor]] = []
    o_deltas: List[Optional[torch.Tensor]] = []
    bb_factors: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = []
    layer_kinds: List[str] = []
    has_sh = False
    has_o = False
    has_bb = False
    tot_params = 0

    for L in range(R):
        pfx = f"L{L:02d}."
        kind_code = int(sd[pfx + "op_kind"].item()) if (pfx + "op_kind") in sd else 0
        # 0 = zero, 1 = lr_lin, 2 = dense_swiglu, 3 = uniswiglu, 4 = pure_static_swiglu
        if kind_code == 0:
            op: nn.Module = ZeroCoreOp()
            layer_kinds.append("zero")
        elif kind_code == 1:
            op = LowRankLinearCoreOp(
                B=sd[pfx + "lr_B"].to(dtype),
                A=sd[pfx + "lr_A"].to(dtype),
                out_scale=float(sd[pfx + "out_scale"].item()) if (pfx + "out_scale") in sd else 1.0,
            )
            layer_kinds.append("lr_lin")
        elif kind_code == 2:
            op = DenseSwiGLUCoreOp(
                g_mat=sd[pfx + "ds_g_mat"].to(dtype),
                u_mat=sd[pfx + "ds_u_mat"].to(dtype),
                d_mat=sd[pfx + "ds_d_mat"].to(dtype),
                w0=sd[pfx + "ds_w0"].to(dtype) if (pfx + "ds_w0") in sd else None,
                w0_B=sd[pfx + "ds_w0_B"].to(dtype) if (pfx + "ds_w0_B") in sd else None,
                w0_A=sd[pfx + "ds_w0_A"].to(dtype) if (pfx + "ds_w0_A") in sd else None,
                p_in=sd[pfx + "ds_p_in"].to(dtype) if (pfx + "ds_p_in") in sd else None,
                p_out=sd[pfx + "ds_p_out"].to(dtype) if (pfx + "ds_p_out") in sd else None,
                mirror_cap=float(sd[pfx + "mirror_cap"].item()) if (pfx + "mirror_cap") in sd else 0.0,
                out_scale=float(sd[pfx + "out_scale"].item()) if (pfx + "out_scale") in sd else 1.0,
            )
            layer_kinds.append("dense_swiglu")
        elif kind_code == 3:
            op = UniSwiGLUCoreOp(
                w0=sd[pfx + "us_w0"].to(dtype),
                g_mat=sd[pfx + "us_g_mat"].to(dtype),
                u_mat=sd[pfx + "us_u_mat"].to(dtype),
                d_mat=sd[pfx + "us_d_mat"].to(dtype),
                r_mat=sd[pfx + "us_r_mat"].to(dtype),
                p_bar=sd[pfx + "us_p_bar"].float(),
                c_route=sd[pfx + "us_c_route"].float(),
                inv_pc_rms=float(sd[pfx + "us_inv_pc_rms"].item()),
                chart_temp=float(sd[pfx + "us_chart_temp"].item()),
                mirror_cap=float(sd[pfx + "us_mirror_cap"].item()),
                out_scale=float(sd[pfx + "us_out_scale"].item()) if (pfx + "us_out_scale") in sd else 1.0,
                p_in=sd[pfx + "us_p_in"].to(dtype) if (pfx + "us_p_in") in sd else None,
                p_out=sd[pfx + "us_p_out"].to(dtype) if (pfx + "us_p_out") in sd else None,
            )
            layer_kinds.append("uniswiglu")
        elif kind_code == 4:
            op = PureStaticSwiGLUCoreOp(
                w_gate=sd[pfx + "ps_w_gate"].to(dtype),
                w_up=sd[pfx + "ps_w_up"].to(dtype),
                w_down=sd[pfx + "ps_w_down"].to(dtype),
                p_in=sd[pfx + "ps_p_in"].to(dtype) if (pfx + "ps_p_in") in sd else None,
                p_out=sd[pfx + "ps_p_out"].to(dtype) if (pfx + "ps_p_out") in sd else None,
                parent_idx=sd[pfx + "ps_parent_idx"] if (pfx + "ps_parent_idx") in sd else None,
                cone_offsets=sd[pfx + "ps_cone_offsets"] if (pfx + "ps_cone_offsets") in sd else None,
                w_route=sd[pfx + "ps_w_route"].to(dtype) if (pfx + "ps_w_route") in sd else None,
                s_g=sd[pfx + "ps_s_g"].float() if (pfx + "ps_s_g") in sd else None,
                gate_blend=sd[pfx + "ps_gate_blend"].float() if (pfx + "ps_gate_blend") in sd else None,
                gate_c=float(sd[pfx + "ps_gate_c"].item()) if (pfx + "ps_gate_c") in sd else 0.50,
                top_k=int(sd[pfx + "ps_top_k"].item()) if (pfx + "ps_top_k") in sd else 8,
                router_temp=float(sd[pfx + "ps_router_temp"].item()) if (pfx + "ps_router_temp") in sd else 1.0,
                out_scale=float(sd[pfx + "out_scale"].item()) if (pfx + "out_scale") in sd else 1.0,
            )
            layer_kinds.append("pure_static_swiglu")
        else:
            raise ValueError(f"Unknown op_kind={kind_code} at L{L:02d}")
        tot_params += sum(b.numel() for b in op.buffers()) + sum(p.numel() for p in op.parameters())
        ops.append(op)

        if (pfx + "dW_sh_down") in sd:
            sh_deltas.append(sd[pfx + "dW_sh_down"].to(dtype).contiguous())
            has_sh = True
        else:
            sh_deltas.append(None)
        if (pfx + "dW_o_proj") in sd:
            o_deltas.append(sd[pfx + "dW_o_proj"].to(dtype).contiguous())
            has_o = True
        else:
            o_deltas.append(None)
        layer_bb: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for nm in ("in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj", "ahc_down", "ahc_up", "mhc_down", "mhc_up"):
            kb, ka = f"{pfx}bb_{nm}_B", f"{pfx}bb_{nm}_A"
            if kb in sd and ka in sd:
                layer_bb[nm] = (sd[kb].to(dtype).contiguous(), sd[ka].to(dtype).contiguous())
                has_bb = True
        bb_factors.append(layer_bb)

    meta: Dict[str, Any] = {
        "core_name": "pure0tok_heterogeneous_rcm",
        "num_layers": R,
        "core_params_B": round(tot_params / 1e9, 4),
        "layer_kinds": {k: layer_kinds.count(k) for k in sorted(set(layer_kinds))},
        "has_sh_down_coadapt": has_sh,
        "has_o_proj_coadapt": has_o,
        "has_bb_lowrank": has_bb,
        "build_s": round(time.time() - t0, 2),
    }
    if has_sh:
        meta["sh_down_deltas"] = sh_deltas
    if has_o:
        meta["o_proj_deltas"] = o_deltas
    if has_bb:
        meta["bb_lowrank_factors"] = bb_factors
    if "vocab_keep_ids" in sd:
        meta["vocab_keep_ids"] = sd["vocab_keep_ids"].long().contiguous()
    return ops, meta


@torch.no_grad()
def build_uniswiglu_core(
    core_file: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    t0 = time.time()
    sd = load_safetensors(str(core_file), device="cpu")
    R = int(sd["num_layers"].item()) if "num_layers" in sd else 40
    c_temp_def = float(sd["chart_temp"].item()) if "chart_temp" in sd else 0.75
    m_cap_def = float(sd["mirror_cap"].item()) if "mirror_cap" in sd else 1.28

    ops: List[nn.Module] = []
    sh_deltas: List[Optional[torch.Tensor]] = []
    o_deltas: List[Optional[torch.Tensor]] = []
    bb_factors: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = []
    m_a_folds: List[Optional[torch.Tensor]] = []
    m_m_folds: List[Optional[torch.Tensor]] = []
    has_sh = False
    has_o = False
    has_bb = False
    has_tr = False
    tot_params = 0
    for L in range(R):
        pfx = f"L{L:02d}."
        p_in = sd[pfx + "us_p_in"].to(dtype) if (pfx + "us_p_in") in sd else None
        p_out = sd[pfx + "us_p_out"].to(dtype) if (pfx + "us_p_out") in sd else None
        c_temp_l = float(sd[pfx + "us_chart_temp"].item()) if (pfx + "us_chart_temp") in sd else c_temp_def
        m_cap_l = float(sd[pfx + "us_mirror_cap"].item()) if (pfx + "us_mirror_cap") in sd else m_cap_def
        op = UniSwiGLUCoreOp(
            w0=sd[pfx + "us_w0"].to(dtype),
            g_mat=sd[pfx + "us_g_mat"].to(dtype),
            u_mat=sd[pfx + "us_u_mat"].to(dtype),
            d_mat=sd[pfx + "us_d_mat"].to(dtype),
            r_mat=sd[pfx + "us_r_mat"].to(dtype),
            p_bar=sd[pfx + "us_p_bar"].float(),
            c_route=sd[pfx + "us_c_route"].float(),
            inv_pc_rms=float(sd[pfx + "us_inv_pc_rms"].item()),
            chart_temp=c_temp_l,
            mirror_cap=m_cap_l,
            out_scale=float(sd[pfx + "us_out_scale"].item()) if (pfx + "us_out_scale") in sd else 1.0,
            p_in=p_in,
            p_out=p_out,
        )
        tot_params += sum(b.numel() for b in op.buffers())
        ops.append(op)
        if (pfx + "us_dW_sh_down") in sd:
            sh_deltas.append(sd[pfx + "us_dW_sh_down"].to(dtype).contiguous())
            has_sh = True
        else:
            sh_deltas.append(None)
        if (pfx + "us_dW_o_proj") in sd:
            o_deltas.append(sd[pfx + "us_dW_o_proj"].to(dtype).contiguous())
            has_o = True
        else:
            o_deltas.append(None)
        layer_bb: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for nm in ("in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "o_proj", "ahc_down", "ahc_up", "mhc_down", "mhc_up"):
            kb, ka = f"{pfx}bb_{nm}_B", f"{pfx}bb_{nm}_A"
            if kb in sd and ka in sd:
                layer_bb[nm] = (sd[kb].to(dtype).contiguous(), sd[ka].to(dtype).contiguous())
                has_bb = True
        bb_factors.append(layer_bb)
        if (pfx + "M_a_fold") in sd:
            m_a_folds.append(sd[pfx + "M_a_fold"].to(dtype).contiguous())
            has_tr = True
        else:
            m_a_folds.append(None)
        if (pfx + "M_m_fold") in sd:
            m_m_folds.append(sd[pfx + "M_m_fold"].to(dtype).contiguous())
            has_tr = True
        else:
            m_m_folds.append(None)

    meta: Dict[str, Any] = {
        "core_name": "uniswiglu_continuous_field",
        "num_layers": R,
        "chart_temp": c_temp_def,
        "mirror_cap": m_cap_def,
        "core_params_B": round(tot_params / 1e9, 4),
        "has_sh_down_coadapt": has_sh,
        "has_o_proj_coadapt": has_o,
        "has_bb_lowrank": has_bb,
        "has_preblock_transport": has_tr,
        "build_s": round(time.time() - t0, 2),
    }
    if has_sh:
        meta["sh_down_deltas"] = sh_deltas
    if has_o:
        meta["o_proj_deltas"] = o_deltas
    if has_bb:
        meta["bb_lowrank_factors"] = bb_factors
    if has_tr:
        meta["M_a_folds"] = m_a_folds
        meta["M_m_folds"] = m_m_folds
    return ops, meta


@torch.no_grad()
def load_rcm_core_file(
    core_file: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[List[nn.Module], Dict[str, Any]]:
    """Auto-detect and load UniSwiGLU, UnifiedBilinear, HybridPolyRBF, SoftRouter-SwiGLU, Gated-Bilinear, Exact-SwiGLU, or legacy Tucker RCM."""
    from safetensors import safe_open

    p = Path(core_file)
    with safe_open(str(p), framework="pt", device="cpu") as f:
        keys = set(f.keys())
    if "pure0tok_rcm_v1" in keys or "L00.op_kind" in keys:
        return build_pure0tok_rcm_core(p, dtype=dtype)
    if "L00.us_g_mat" in keys:
        return build_uniswiglu_core(p, dtype=dtype)
    if "L00.ub_g_mat" in keys:
        return build_unified_bilinear_core(p, dtype=dtype)
    if "L00.kr_w_feat" in keys:
        return build_hybrid_poly_rbf_core(p, dtype=dtype)
    if "L00.sr_parent_e" in keys:
        return build_softrouter_swiglu_core(p, dtype=dtype)
    if "L00.gb_u_mat" in keys:
        return build_gated_bilinear_core(p, dtype=dtype)
    if "L00.w_gate_r" in keys or "L00.p_in" in keys:
        return build_subspace_swiglu_core(p, dtype=dtype)
    if "L00.w_gate" in keys or "swiglu_mode_code" in keys:
        return build_exact_swiglu_core(p, dtype=dtype)
    return build_core2_tucker_hyper(p.parent, dtype=dtype, core_file=p)


# ---------------------------------------------------------------------------
# 5. Closed-Form Manifold Re-Entry Transport T_{b -> a} (Adaptive Latent Loops)
# ---------------------------------------------------------------------------

class ManifoldReentryTransport(nn.Module):
    """Maps 4-stream hyper-connection state `h` at rung `L_end` cleanly back onto rung `L_start`.

    Because `||h||` grows ~7x between L07 and L23, naive latent looping blows up the residual
    stream. This zero-SGD closed-form transport operator preserves exact direction & norm scale
    along the natural manifold, allowing `1..K` extra reasoning passes without instability.
    """

    def __init__(
        self,
        t_mat: torch.Tensor,    # [D, D] mapping x_{L_end} -> x_{L_start}
        l_start: int,
        l_end: int,             # inclusive last rung of the loop block
        target_rms: float,
    ) -> None:
        super().__init__()
        self.register_buffer("t_mat", t_mat.contiguous())
        self.l_start = int(l_start)
        self.l_end = int(l_end)
        self.target_rms = float(target_rms)

    def forward(self, h: torch.Tensor, hc_count: int = 4) -> torch.Tensor:
        # h: [B, T, HC*D]
        B, T, HD = h.shape
        D = HD // hc_count
        dt = self.t_mat.dtype
        hs = h.view(B, T, hc_count, D).to(dt)
        # Apply learned transport per stream, then soft-clamp RMS to target manifold scale
        h_tr = F.linear(hs, self.t_mat)
        cur_rms = h_tr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        # Blend gently toward target_rms so norm never explodes across multiple loops
        scale = (self.target_rms / cur_rms).clamp(0.5, 1.5)
        return (h_tr * scale).view(B, T, HD).to(h.dtype)


@torch.no_grad()
def fit_manifold_transport(
    snap_sd: Dict[str, torch.Tensor],
    l_start: int = 7,
    l_end: int = 23,
    dtype: torch.dtype = torch.float32,
) -> Tuple[ManifoldReentryTransport, Dict[str, Any]]:
    t0 = time.time()
    tr_nat, va_nat = _disjoint_story_masks(snap_sd)
    x_src_tr = snap_sd["x_in"][l_end, tr_nat].float()
    x_dst_tr = snap_sd["x_in"][l_start, tr_nat].float()
    x_src_va = snap_sd["x_in"][l_end, va_nat].float()
    x_dst_va = snap_sd["x_in"][l_start, va_nat].float()

    t_mat, st = _solve_ridge_xy(
        x_src_tr, x_dst_tr, x_src_va, x_dst_va,
        ridge_grid=(1e-2, 5e-2, 2e-1, 1.0, 5.0, 20.0),
    )
    target_rms = float(x_dst_tr.pow(2).mean(dim=-1).sqrt().mean().item())
    # Exact RMS calibration on validation split
    pred_va = F.linear(x_src_va, t_mat)
    pred_rms = float(pred_va.pow(2).mean(dim=-1).sqrt().mean().item())
    if pred_rms > 1e-6:
        t_mat = t_mat * (target_rms / pred_rms)

    mod = ManifoldReentryTransport(t_mat.to(dtype), l_start=l_start, l_end=l_end, target_rms=target_rms)
    return mod, {
        "l_start": l_start,
        "l_end": l_end,
        "val_r2": st["val_r2"],
        "target_rms": round(target_rms, 4),
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 6. Smoke Test (Exact Closed-Form Recovery, 0.0 Determinism, Cache Parity)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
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

    # Verify StreamSeparatedPLEAbsorber prefill vs T=1 cached parity
    V, HC = 128, 4
    emb_w = torch.randn(V, D)
    ple = StreamSeparatedPLEAbsorber(
        torch.randn(8, D), torch.randn(8, D), torch.randn(4, D), torch.randn(4, D), torch.randn(HC, D, 44)
    )
    seq = torch.randint(0, V, (1, 5))
    hp = torch.randn(1, 5, HC * D)
    d_full = ple(seq, hp, emb_w)
    d_last = ple(seq[:, 4:5], hp[:, 4:5], emb_w, prev_two_ids=seq[:, 2:4])
    ple_diff = float((d_full[:, 4:5] - d_last).abs().max().item())
    assert ple_diff < 1e-4, f"Stream PLE cache mismatch: {ple_diff}"

    # Verify ContinuousTuckerHyperOp exact equivalence to explicit per-expert linear blend!
    r_i, r_o, r_c = 16, 16, 8
    w0 = torch.randn(D, D) * 0.1
    u_out = torch.randn(D, r_o) * 0.1
    v_in = torch.randn(r_i, D) * 0.1
    c_proj = torch.randn(256, r_c) * 0.1
    core_g = torch.randn(r_c, r_o, r_i) * 0.1
    top = ContinuousTuckerHyperOp(w0, u_out, v_in, c_proj, core_g)
    rlog = torch.randn(12, 256)
    xs = torch.randn(12, D)
    ao = torch.randn(12, D)
    t_out1 = top(xs, ao, rlog)
    t_out2 = top(xs, ao, rlog)
    assert float((t_out1 - t_out2).abs().max().item()) == 0.0

    # Explicit ground truth via dense top-8 router weights
    tv, ti = torch.topk(rlog, k=8, dim=-1)
    tw = F.softmax(tv, dim=-1)
    rw_dense = torch.zeros(12, 256).scatter_(1, ti, tw)
    alpha_ref = rw_dense @ c_proj
    m_ref = torch.einsum("nc,coi->noi", alpha_ref, core_g)
    y_ref = F.linear(xs, w0) + torch.einsum("do,noi,ni->nd", u_out, m_ref, F.linear(xs, v_in))
    tucker_diff = float((t_out1 - y_ref).abs().max().item())
    assert tucker_diff < 1e-4, f"Tucker HyperOp mismatch: {tucker_diff}"

    # Verify ExactSwiGLUCoreOp (unwalled, router_gated sparse-vs-dense exact parity, clone_merged, 0.0 drift!)
    M_sw = 48
    wg = torch.randn(M_sw, D) * 0.15
    wu = torch.randn(M_sw, D) * 0.15
    wd = torch.randn(D, M_sw) * 0.15
    pidx = torch.randint(0, 256, (M_sw,), dtype=torch.long)

    # 1. router_gated: verify N=1 fast CSR sparse path matches N=12 dense path to <1e-5!
    op_rg = ExactSwiGLUCoreOp(wg, wu, wd, mode="router_gated", parent_idx=pidx, top_k=8)
    y_rg_batch = op_rg(xs, ao, rlog)
    y_rg_batch2 = op_rg(xs, ao, rlog)
    assert float((y_rg_batch - y_rg_batch2).abs().max().item()) == 0.0
    y_rg_tok0 = op_rg(xs[:1], ao[:1], rlog[:1])
    csr_diff = float((y_rg_batch[:1] - y_rg_tok0).abs().max().item())
    assert csr_diff < 1e-5, f"ExactSwiGLU CSR sparse vs dense mismatch: {csr_diff}"

    # Verify router_gated matches explicit ground-truth sparse Top-8 SwiGLU sum!
    s_ref = rw_dense[:, pidx]  # [12, M_sw]
    y_sw_ref = F.linear((F.silu(F.linear(xs, wg)) * F.linear(xs, wu)) * s_ref, wd)
    rg_ref_diff = float((y_rg_batch - y_sw_ref).abs().max().item())
    assert rg_ref_diff < 1e-5, f"ExactSwiGLU router_gated ground-truth mismatch: {rg_ref_diff}"

    # 2. clone_merged: verify exact match against dense rw_dense @ w_route
    w_rt = torch.randn(256, M_sw) * 0.2
    op_cm = ExactSwiGLUCoreOp(wg, wu, wd, mode="clone_merged", w_route=w_rt, top_k=8)
    y_cm = op_cm(xs, ao, rlog)
    y_cm_ref = F.linear((F.silu(F.linear(xs, wg)) * F.linear(xs, wu)) * (rw_dense @ w_rt), wd)
    cm_diff = float((y_cm - y_cm_ref).abs().max().item())
    assert cm_diff < 1e-5, f"ExactSwiGLU clone_merged mismatch: {cm_diff}"

    # 3. unwalled: exact determinism
    op_uw = ExactSwiGLUCoreOp(wg, wu, wd, mode="unwalled")
    assert float((op_uw(xs, ao) - op_uw(xs, ao)).abs().max().item()) == 0.0

    # 4. SubspaceExactSwiGLUCoreOp: verify N=1 CSR decode == N=12 prefill == explicit IO-projected SwiGLU!
    r_sub = 16
    p_in = torch.linalg.qr(torch.randn(D, r_sub))[0].T      # [r_sub, D]
    p_out = torch.linalg.qr(torch.randn(D, r_sub))[0]       # [D, r_sub]
    op_sub = SubspaceExactSwiGLUCoreOp(
        p_in, p_out, wg @ p_in.T, wu @ p_in.T, p_out.T @ wd, pidx, top_k=8
    )
    ys_b = op_sub(xs, ao, rlog)
    ys_b2 = op_sub(xs, ao, rlog)
    assert float((ys_b - ys_b2).abs().max().item()) == 0.0
    ys_0 = op_sub(xs[:1], ao[:1], rlog[:1])
    sub_csr_diff = float((ys_b[:1] - ys_0).abs().max().item())
    assert sub_csr_diff < 1e-5, f"Subspace CSR vs batch mismatch: {sub_csr_diff}"
    xs_proj = (xs @ p_in.T) @ p_in
    ys_ref = ((F.linear((F.silu(F.linear(xs_proj, wg)) * F.linear(xs_proj, wu)) * s_ref, wd)) @ p_out) @ p_out.T
    sub_id_diff = float((ys_b - ys_ref).abs().max().item())
    assert sub_id_diff < 1e-5, f"Subspace identity mismatch: {sub_id_diff}"

    # 5. PureStaticSwiGLUCoreOp: verify subspace + presilu_z_pos + CSR vs batch + smooth all-256 + no_dc == 0.0!
    sg_syn = torch.rand(M_sw) * 0.5 + 0.1
    gb_syn = torch.rand(M_sw)
    op_ps = PureStaticSwiGLUCoreOp(
        wg @ p_in.T, wu @ p_in.T, p_out.T @ wd,
        p_in=p_in, p_out=p_out, parent_idx=pidx, s_g=sg_syn, gate_blend=gb_syn, gate_c=0.50, top_k=8,
    )
    yps_b = op_ps(xs, ao, rlog)
    yps_b2 = op_ps(xs, ao, rlog)
    assert float((yps_b - yps_b2).abs().max().item()) == 0.0
    assert float(op_ps(torch.zeros_like(xs[:1]), ao[:1], rlog[:1]).abs().max().item()) == 0.0
    yps_0 = op_ps(xs[:1], ao[:1], rlog[:1])
    ps_csr_diff = float((yps_b[:1] - yps_0).abs().max().item())
    assert ps_csr_diff < 1e-5, f"PureStaticSwiGLU CSR vs batch mismatch: {ps_csr_diff}"
    op_ps_sm = PureStaticSwiGLUCoreOp(
        wg @ p_in.T, wu @ p_in.T, p_out.T @ wd,
        p_in=p_in, p_out=p_out, parent_idx=pidx, s_g=sg_syn, gate_blend=gb_syn, gate_c=0.50, top_k=256, router_temp=0.45,
    )
    assert float((op_ps_sm(xs, ao, rlog) - op_ps_sm(xs, ao, rlog)).abs().max().item()) == 0.0

    print(
        f"[core_operators SMOKE PASS — 0 SGD] lin_rel_err={rel_err:.4f} | det=0.0 "
        f"| stream_ple_diff={ple_diff:.1e} | tucker_diff={tucker_diff:.1e} "
        f"| swiglu_csr_diff={csr_diff:.1e} | sub_csr_diff={sub_csr_diff:.1e} | sub_id_diff={sub_id_diff:.1e} "
        f"| pure_static_csr_diff={ps_csr_diff:.1e}"
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    if ap.parse_args().smoke:
        run_smoke_test()
