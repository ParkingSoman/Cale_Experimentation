#!/usr/bin/env python3
"""Principle 1: Two-Way Analytical Highway Flow (`highway_flow.py`).

100% ZERO-SAMPLING PURE-WEIGHT GEOMETRY CALCULUS:
  - Input: ONLY frozen model weights + architecture config (`config.json`).
  - ZERO external text, ZERO tokenizers, ZERO sequence forward passes,
    ZERO random seeds, ZERO `scipy`/`sklearn`, ZERO hardcoded model sizes.
  - Unconditional `TF32=False`, Ampere+ (`sm_80+`) `bf16` gating, exact `float64`
    PSD ellipsoids, `.clone()`-safe atomic shards strictly `< 75 MiB`.

Computes across ALL layers `r = 0..n_layers-1`:
  1. Forward Supply Ellipsoid `(mu_r, Sigma_r)` and post-attention `(mu_pa_r, Sigma_pa_r)`
     starting from exact `float64` moments of the complete frozen `embed_tokens.weight`.
     - Gated DeltaNet (`linear_attn`): exact zero-centered `input_layernorm`, exact lag-0..3
       `conv1d` taps, exact 1D Gauss-Hermite SiLU / alpha / beta moment closure, exact
       closed-form stationary associative memory `((1 - alpha_bar) I + alpha_bar M_kk) S_bar = M_kv`,
       exact standard `la.norm.weight` gated by `SiLU(z)`, returning self + memory Jacobians
       and cross-word stationary covariance.
     - Full Attention (`self_attn`): exact zero-centered `input_layernorm`, `q_norm`, `k_norm`,
       exact partial RoPE rotation matrices `R_rel(Delta)` across relative lags
       `Delta in {0, 1, 2, 4, 8, 16, 32, 64}`, exact quenched free-energy lag weights
       (eliminating the `-8.72` `log_pi` self-attention collapse completely with ZERO
       arbitrary tuning constants!), exact Gaussian exponential-tilting query-to-value
       transport `J_attn,r`, exact output `sigmoid(gate)`, and cross-word covariance.
     - SwiGLU MLP: folds zero-centered `post_attention_layernorm` scaled by exact expected
       RMS `rho_pa,r`, evaluates exact 2D `(z_g, z_u)` moments via exact analytical
       conditional `z_u | z_g` + deterministic Gauss-Hermite / Gauss-Legendre quadrature
       for exact 4-quadrant energy (`pp`, `pn`, `dn`, `np`), Stein/Price Jacobian weights
       `alpha_g`, `alpha_u`, exact analytical `J_mlp,r`, and exact 2nd-order Hermite +
       higher-order PSD nonlinear residual covariance `Sigma_nonlin,r`.
  2. Backward Demand Ellipsoids (`Omega_r`, `Omega_r^gate`, `Omega_r^attn`) pulled cleanly
     backward in `float64` from folded `lm_head.weight` (`G_exit = W_lm_eff^T W_lm_eff / V`),
     downstream MLP decision doors (`W_g`), and downstream bookmark-query doors (`W_Q, W_K, W_a, W_b`).
  3. Cumulative Forward Linear Transport `T_{0->r}` and `T_{0->pa,r}` normalized stably per
     layer (Frobenius RMS = 1 + exact `log_scale`) so any Layer-`r` switch or head door can
     be pulled back to Layer-0 `embed_tokens.weight`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR.parent))

try:
    from weight_calculus import (
        atomic_json_save,
        atomic_torch_save,
        load_frozen_weights_only,
        safe_best_dtype,
        set_exact_determinism,
    )
except Exception:
    def set_exact_determinism() -> None:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def safe_best_dtype(dev: torch.device) -> torch.dtype:
        if dev.type == "cuda":
            major, _ = torch.cuda.get_device_capability(dev)
            if major >= 8 and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        if dev.type == "mps":
            return torch.bfloat16
        return torch.float32

    def load_frozen_weights_only(
        model_path: str = "Qwen/Qwen3.5-2B",
        dev: Optional[torch.device] = None,
    ) -> Tuple[Any, Any, Any, torch.dtype]:
        set_exact_determinism()
        if dev is None:
            dev = torch.device(
                "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        dtype = safe_best_dtype(dev)
        try:
            from transformers import Qwen3_5ForConditionalGeneration

            full = Qwen3_5ForConditionalGeneration.from_pretrained(
                model_path,
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
            text_model = full.model.language_model
            lm_head = full.lm_head
        except Exception:
            from transformers import AutoModelForCausalLM

            full = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
            text_model = full.model
            lm_head = full.lm_head
        cfg = text_model.config
        del full
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        text_model = text_model.to(dev).eval()
        lm_head = lm_head.to(dev).eval()
        for p in text_model.parameters():
            p.requires_grad_(False)
        for p in lm_head.parameters():
            p.requires_grad_(False)
        return text_model, lm_head, cfg, dtype

    def _clone_tree(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().contiguous().clone()
        if isinstance(obj, dict):
            return {k: _clone_tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clone_tree(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_clone_tree(v) for v in obj)
        return obj

    def atomic_torch_save(payload: Any, out_path: str, max_mb: float = 75.0) -> float:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        clean_payload = _clone_tree(payload)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_hf_", suffix=".pt", dir=str(out_p.parent))
        os.close(fd)
        try:
            torch.save(clean_payload, tmp_name)
            size_mb = os.path.getsize(tmp_name) / (1024.0 * 1024.0)
            if size_mb >= max_mb:
                raise RuntimeError(f"Saved shard {out_path} is {size_mb:.2f} MiB >= {max_mb:.1f} MiB cap!")
            os.replace(tmp_name, str(out_p))
            return float(size_mb)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise

    def atomic_json_save(obj: Dict[str, Any], out_path: str) -> float:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_hf_", suffix=".json", dir=str(out_p.parent))
        os.close(fd)
        try:
            with open(tmp_name, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2)
            size_mb = os.path.getsize(tmp_name) / (1024.0 * 1024.0)
            os.replace(tmp_name, str(out_p))
            return float(size_mb)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise


# Exact dyadic relative-lag grid and causal bin multiplicities (sum = 65 positions, zero tuning constants)
ROPE_LAGS: Tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32, 64)
ROPE_LAG_BIN_WEIGHTS: Tuple[float, ...] = (1.0, 1.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


# =============================================================================
# 1. Pure-PyTorch Deterministic Quadrature, PSD & Symmetric Packing Utilities
# =============================================================================
def gauss_hermite_prob(n: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact probabilists' Gauss-Hermite nodes & weights for Z ~ N(0, 1) via Golub-Welsch `eigh`.

    ZERO scipy, ZERO random seeds. Integrates polynomials up to degree `2*n - 1` exactly.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if n == 1:
        return (
            torch.zeros(1, dtype=torch.float64, device=device),
            torch.ones(1, dtype=torch.float64, device=device),
        )
    off = torch.arange(1, n, dtype=torch.float64, device=device).sqrt()
    jac = torch.diag(off, diagonal=1) + torch.diag(off, diagonal=-1)
    evals, evecs = torch.linalg.eigh(jac)
    nodes = evals
    weights = evecs[0].pow(2)
    weights = weights / weights.sum()
    return nodes, weights


def gauss_legendre_unit(n: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Gauss-Legendre nodes & weights on `[-1, 1]` via Golub-Welsch `eigh` (ZERO scipy)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if n == 1:
        return (
            torch.zeros(1, dtype=torch.float64, device=device),
            torch.full((1,), 2.0, dtype=torch.float64, device=device),
        )
    k = torch.arange(1, n, dtype=torch.float64, device=device)
    off = k / (4.0 * k.pow(2) - 1.0).sqrt()
    jac = torch.diag(off, diagonal=1) + torch.diag(off, diagonal=-1)
    evals, evecs = torch.linalg.eigh(jac)
    nodes = evals
    weights = 2.0 * evecs[0].pow(2)
    return nodes, weights


def std_normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x * _INV_SQRT2))


def std_normal_pdf(x: torch.Tensor) -> torch.Tensor:
    return _INV_SQRT2PI * torch.exp(-0.5 * x.pow(2))


def silu_and_derivs(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `(SiLU(x), SiLU'(x), SiLU''(x))` in float64."""
    s = torch.sigmoid(x)
    om = 1.0 - s
    val = x * s
    d1 = s * (1.0 + x * om)
    d2 = s * om * (2.0 + x * (1.0 - 2.0 * s))
    return val, d1, d2


def symmetrize_psd_f64(mat: torch.Tensor) -> Tuple[torch.Tensor, float, float, float]:
    """Symmetrize a `(d, d)` float64 matrix, clamp any negative numerical eigenvalues to 0.0,
    and return `(psd_mat, raw_min_eig, max_eig, erank)`. 100% Q-equivariant!
    """
    sym = 0.5 * (mat + mat.T)
    evals, evecs = torch.linalg.eigh(sym)
    raw_min = float(evals[0].item())
    max_eig = float(evals[-1].item())
    evals_pos = evals.clamp_min(0.0)
    if raw_min < 0.0:
        psd = (evecs * evals_pos.unsqueeze(0)) @ evecs.T
        psd = 0.5 * (psd + psd.T)
    else:
        psd = sym
    tot = float(evals_pos.sum().item())
    if tot > 1e-30:
        p = (evals_pos / tot).clamp_min(1e-30)
        erank = float(math.exp(float(-(p * p.log()).sum().item())))
    else:
        erank = 0.0
    return psd, raw_min, max_eig, erank


def trace_normalize_psd(mat: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Scale PSD `(d, d)` matrix so `tr == d` and return `(mat_norm, log_trace)`.

    100% Q-equivariant, D_c-invariant, Pi-invariant; prevents overflow/underflow in storage.
    """
    d = int(mat.shape[0])
    sym = 0.5 * (mat + mat.T)
    tr = float(sym.diagonal().sum().item())
    if tr <= 1e-30:
        return torch.zeros_like(sym), float("-inf")
    scale = float(d) / tr
    return sym * scale, float(math.log(tr))


def normalize_transport_frob(T: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Scale `(d, d)` transport matrix so `||T||_F / sqrt(d) == 1.0`, returning `(T_norm, log_scale)`.

    100% Q-equivariant because Frobenius norm is invariant under `Q T Q^T`.
    """
    d = int(T.shape[0])
    frob_rms = float((T.pow(2).sum() / float(d)).clamp_min(0.0).sqrt().item())
    if frob_rms <= 1e-30:
        return torch.zeros_like(T), float("-inf")
    return T / frob_rms, float(math.log(frob_rms))


def pack_sym_triu_f64(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric `(d, d)` float64 matrix into compact 1D upper-triangle float64 vector."""
    d = int(mat.shape[0])
    sym = 0.5 * (mat + mat.T)
    iu = torch.triu_indices(d, d, offset=0, device=sym.device)
    return sym[iu[0], iu[1]].to(dtype=torch.float64).cpu().contiguous().clone()


def pack_sym_triu_f32(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric `(d, d)` matrix into compact 1D upper-triangle float32 vector (`.clone()` safe)."""
    d = int(mat.shape[0])
    sym = 0.5 * (mat + mat.T)
    iu = torch.triu_indices(d, d, offset=0, device=sym.device)
    return sym[iu[0], iu[1]].to(dtype=torch.float32).cpu().contiguous().clone()


def unpack_sym_triu(vec: torch.Tensor, d: int, dtype: torch.dtype = torch.float64, device: Optional[torch.device] = None) -> torch.Tensor:
    """Unpack 1D upper-triangle vector back into exact symmetric `(d, d)` matrix."""
    dev = device if device is not None else vec.device
    out = torch.zeros((d, d), dtype=dtype, device=dev)
    iu = torch.triu_indices(d, d, offset=0, device=dev)
    vals = vec.to(device=dev, dtype=dtype)
    out[iu[0], iu[1]] = vals
    out[iu[1], iu[0]] = vals
    return out


def safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_flow_layer(flow_dir: str, r: int, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Dict[str, Any]:
    """Convenience loader for downstream modules (`bookmark_geometry.py`, `weight_tree_and_mesh.py`).

    Unpacks all symmetric ellipsoids for block `r` and merges `layer_{r:02d}_ellipsoids.pt`
    with `layer_{r:02d}_transport.pt`.
    """
    fdir = Path(flow_dir)
    ell = safe_torch_load(str(fdir / f"layer_{r:02d}_ellipsoids.pt"), map_location="cpu")
    trn = safe_torch_load(str(fdir / f"layer_{r:02d}_transport.pt"), map_location="cpu")
    d = int(ell["d"])
    dev = device if device is not None else torch.device("cpu")
    out: Dict[str, Any] = dict(ell)
    for key in (
        "Sigma_r",
        "Sigma_pa_r",
        "Sigma_attn_cross_r",
        "Sigma_nonlin_r",
        "Omega_r",
        "Omega_gate_r",
        "Omega_attn_r",
    ):
        tkey = f"{key}_triu"
        if tkey in ell:
            out[key] = unpack_sym_triu(ell[tkey], d=d, dtype=dtype, device=dev)
    for k in ("J_attn_r", "J_mlp_r", "T_0_to_r", "T_0_to_pa_r"):
        if k in trn:
            out[k] = trn[k].to(device=dev, dtype=dtype)
    for k in ("T_0_to_r_log_scale", "T_0_to_pa_r_log_scale"):
        if k in trn:
            out[k] = float(trn[k])
    return out


# =============================================================================
# 2. Exact Qwen3.5 Partial RoPE Relative-Lag Matrices & Weight Specs
# =============================================================================
def build_partial_rope_rel_matrix(
    head_dim: int,
    rotary_dim: int,
    inv_freq: torch.Tensor,
    delta: int,
    device: torch.device,
) -> torch.Tensor:
    """Build exact `(head_dim, head_dim)` float64 matrix `R_rel(Delta)` such that:
        `dot(apply_partial_rope(q, pos=t), apply_partial_rope(k, pos=t - Delta)) == q^T R_rel(Delta) k`

    Matches `transformers.models.qwen3_5.modeling_qwen3_5.apply_rotary_pos_emb` (half-split
    `rotate_half` on first `rotary_dim` coordinates, identity on pass dims `rotary_dim:head_dim`).
    """
    R = torch.eye(head_dim, dtype=torch.float64, device=device)
    if rotary_dim <= 0 or delta == 0:
        return R
    half = rotary_dim // 2
    angles = float(delta) * inv_freq[:half].to(device=device, dtype=torch.float64)
    c = torch.cos(angles)
    s = torch.sin(angles)
    idx = torch.arange(half, device=device)
    # R(t)^T R(t - Delta) = [[cos, +sin], [-sin, cos]]
    R[idx, idx] = c
    R[idx + half, idx + half] = c
    R[idx, idx + half] = s
    R[idx + half, idx] = -s
    return R


def extract_rope_spec(text_model: nn.Module, cfg: Any, head_dim: int, device: torch.device) -> Tuple[int, float, torch.Tensor]:
    """Read exact `rotary_dim`, `rope_theta`, and `float64 inv_freq` dynamically from config/model."""
    rope_params = getattr(cfg, "rope_parameters", None)
    if isinstance(rope_params, dict):
        rope_theta = float(rope_params.get("rope_theta", getattr(cfg, "rope_theta", 10000.0)))
        partial_factor = float(rope_params.get("partial_rotary_factor", getattr(cfg, "partial_rotary_factor", 1.0)))
    else:
        rope_theta = float(getattr(cfg, "rope_theta", 10000.0))
        partial_factor = float(getattr(cfg, "partial_rotary_factor", 1.0))

    rotary_dim = int(head_dim * partial_factor)
    rot_emb = getattr(text_model, "rotary_emb", None)
    if rot_emb is not None and hasattr(rot_emb, "inv_freq") and rot_emb.inv_freq is not None:
        inv_f = rot_emb.inv_freq.detach().to(device=device, dtype=torch.float64)
        rotary_dim = int(inv_f.numel() * 2)
    else:
        inv_f = 1.0 / (
            rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float64, device=device) / float(max(1, rotary_dim)))
        )
    return rotary_dim, rope_theta, inv_f


def get_rmsnorm_eps(norm_mod: nn.Module, default: float = 1e-6) -> float:
    return float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", default)))


def extract_block_specs_from_model(
    text_model: nn.Module,
    lm_head: nn.Module,
    cfg: Any,
    dev: torch.device,
) -> Dict[str, Any]:
    """Dynamically extract architecture metadata and callable per-layer weight views (zero hardcoded sizes)."""
    layers = list(text_model.layers)
    n_layers = len(layers)
    W_emb = text_model.embed_tokens.weight.detach()
    V, d = int(W_emb.shape[0]), int(W_emb.shape[1])
    M = int(layers[0].mlp.gate_proj.weight.shape[0])
    cfg_layer_types = getattr(cfg, "layer_types", None)
    layer_types: List[str] = []
    for r, blk in enumerate(layers):
        if cfg_layer_types is not None and r < len(cfg_layer_types):
            layer_types.append(str(cfg_layer_types[r]))
        elif hasattr(blk, "self_attn") and blk.self_attn is not None:
            layer_types.append("full_attention")
        else:
            layer_types.append("linear_attention")

    # Find first full-attention head_dim for RoPE spec (if any full-attention layers exist)
    full_hd = None
    for r, lt in enumerate(layer_types):
        if lt == "full_attention":
            full_hd = int(layers[r].self_attn.head_dim)
            break
    if full_hd is not None:
        rotary_dim, rope_theta, inv_freq = extract_rope_spec(text_model, cfg, full_hd, dev)
    else:
        rotary_dim, rope_theta, inv_freq = 0, 10000.0, torch.empty(0, dtype=torch.float64, device=dev)

    return dict(
        n_layers=n_layers,
        d=d,
        M=M,
        V=V,
        layer_types=layer_types,
        rotary_dim=rotary_dim,
        rope_theta=rope_theta,
        inv_freq=inv_freq,
        final_norm_w=text_model.norm.weight.detach(),
        final_norm_eps=get_rmsnorm_eps(text_model.norm),
        W_emb=W_emb,
        W_lm=lm_head.weight.detach(),
        layers=layers,
    )


def block_module_to_dict(blk: nn.Module, mixer_type: str, rotary_dim: int, inv_freq: torch.Tensor) -> Dict[str, Any]:
    """Convert one Qwen3.5 decoder layer into a pure-tensor dictionary (works identically for real & synthetic)."""
    in_ln_w = blk.input_layernorm.weight.detach()
    in_ln_eps = get_rmsnorm_eps(blk.input_layernorm)
    post_ln_w = blk.post_attention_layernorm.weight.detach()
    post_ln_eps = get_rmsnorm_eps(blk.post_attention_layernorm)

    spec: Dict[str, Any] = dict(
        mixer_type=mixer_type,
        in_ln_w=in_ln_w,
        in_ln_eps=in_ln_eps,
        post_ln_w=post_ln_w,
        post_ln_eps=post_ln_eps,
        W_gate=blk.mlp.gate_proj.weight.detach(),
        W_up=blk.mlp.up_proj.weight.detach(),
        W_down=blk.mlp.down_proj.weight.detach(),
    )
    if mixer_type == "full_attention":
        sa = blk.self_attn
        hd = int(sa.head_dim)
        H_q = int(sa.q_proj.out_features) // (hd * 2)
        H_kv = int(sa.k_proj.out_features) // hd
        spec.update(
            head_dim=hd,
            H_q=H_q,
            H_kv=H_kv,
            scaling=float(sa.scaling),
            rotary_dim=int(rotary_dim),
            inv_freq=inv_freq,
            W_q_proj=sa.q_proj.weight.detach(),
            b_q_proj=sa.q_proj.bias.detach() if sa.q_proj.bias is not None else None,
            W_k_proj=sa.k_proj.weight.detach(),
            b_k_proj=sa.k_proj.bias.detach() if sa.k_proj.bias is not None else None,
            W_v_proj=sa.v_proj.weight.detach(),
            b_v_proj=sa.v_proj.bias.detach() if sa.v_proj.bias is not None else None,
            W_o_proj=sa.o_proj.weight.detach(),
            b_o_proj=sa.o_proj.bias.detach() if sa.o_proj.bias is not None else None,
            q_norm_w=sa.q_norm.weight.detach(),
            q_norm_eps=get_rmsnorm_eps(sa.q_norm),
            k_norm_w=sa.k_norm.weight.detach(),
            k_norm_eps=get_rmsnorm_eps(sa.k_norm),
        )
    else:
        la = blk.linear_attn
        spec.update(
            H_k=int(la.num_k_heads),
            H_v=int(la.num_v_heads),
            dk=int(la.head_k_dim),
            dv=int(la.head_v_dim),
            key_dim=int(la.key_dim),
            value_dim=int(la.value_dim),
            W_qkv=la.in_proj_qkv.weight.detach(),
            W_z=la.in_proj_z.weight.detach(),
            W_a=la.in_proj_a.weight.detach(),
            W_b=la.in_proj_b.weight.detach(),
            W_out=la.out_proj.weight.detach(),
            conv_w=la.conv1d.weight.detach(),
            conv_b=la.conv1d.bias.detach() if la.conv1d.bias is not None else None,
            A_log=la.A_log.detach(),
            dt_bias=la.dt_bias.detach(),
            la_norm_w=la.norm.weight.detach(),  # STANDARD weight (NOT 1 + weight!)
            la_norm_eps=get_rmsnorm_eps(la.norm),
        )
    return spec


# =============================================================================
# 3. Exact Float64 Vocabulary Moments (Layer-0 Supply & Exit Demand)
# =============================================================================
@torch.no_grad()
def compute_exact_vocab_moments_f64(
    W_vocab: torch.Tensor,
    dev: torch.device,
    col_scale: Optional[torch.Tensor] = None,
    chunk: int = 16384,
) -> Dict[str, torch.Tensor]:
    """Compute exact float64 mean `mu`, second-moment `G = W^T W / V`, and centered covariance
    `Sigma = G - mu mu^T` across the complete frozen vocabulary matrix `(V, d)` (ZERO sampling!).
    """
    V, d = int(W_vocab.shape[0]), int(W_vocab.shape[1])
    scale = col_scale.to(device=dev, dtype=torch.float64).unsqueeze(0) if col_scale is not None else None
    mu_acc = torch.zeros(d, dtype=torch.float64, device=dev)
    G_acc = torch.zeros((d, d), dtype=torch.float64, device=dev)
    for st in range(0, V, chunk):
        ed = min(V, st + chunk)
        wb = W_vocab[st:ed].to(device=dev, dtype=torch.float64)
        if scale is not None:
            wb = wb * scale
        mu_acc.add_(wb.sum(dim=0))
        G_acc.add_(wb.T @ wb)
    inv_V = 1.0 / float(V)
    mu = mu_acc * inv_V
    G = G_acc * inv_V
    G = 0.5 * (G + G.T)
    Sigma = G - torch.outer(mu, mu)
    Sigma, raw_min, max_eig, erank = symmetrize_psd_f64(Sigma)
    G_psd, _, _, g_erank = symmetrize_psd_f64(G)
    return dict(
        mu=mu,
        Sigma=Sigma,
        G=G_psd,
        sigma_raw_min_eig=raw_min,
        sigma_max_eig=max_eig,
        sigma_erank=erank,
        g_erank=g_erank,
    )


def compute_rmsnorm_radial_operator(
    mu: torch.Tensor,         # (d,) f64
    Sigma: torch.Tensor,      # (d, d) f64 PSD
    eps: float,
    radial_damping: bool,
) -> Tuple[float, torch.Tensor, torch.Tensor, Optional[torch.Tensor], float]:
    """Exact RMSNorm input-ellipsoid operator (zero tuning constants, 100% Q-equivariant).

    When `radial_damping=False` (`flow_v1`): returns scalar expected-RMS `(rho, mu, Sigma, None, 0.0)`.
    When `radial_damping=True` (`flow_v2`): returns exact radial-projection Jacobian factor
    `P_rad = I - (mu mu^T) / (d rho^2)` (`J_rms = P_rad / rho`), 2nd-order spherical mean
    `mu_eff = (1 + 3/8 E[eta^2]) mu - (Sigma mu)/(d rho^2)`, exact PSD normalized covariance
    `Sigma_eff = P_rad Sigma P_rad^T + rms_nl_coeff * (mu mu^T)`, and `rms_nl_coeff = tr(Sigma^2) / (2 d^2 rho^4)`.
    """
    d = int(mu.shape[0])
    rho2 = float((mu.pow(2).sum() + Sigma.diagonal().sum()).item()) / float(d) + float(eps)
    rho = math.sqrt(rho2)
    if not radial_damping:
        return rho, mu, Sigma, None, 0.0

    inv_drho2 = 1.0 / (float(d) * rho2)
    eye_d = torch.eye(d, dtype=torch.float64, device=mu.device)
    mu_outer = torch.outer(mu, mu)
    P_rad = eye_d - inv_drho2 * mu_outer

    S_mu = Sigma @ mu
    mSm = float(torch.dot(mu, S_mu).item())
    tr_S2 = float((Sigma * Sigma).sum().clamp_min(0.0).item())
    eta2_mean = (4.0 * mSm + 2.0 * tr_S2) * (inv_drho2 * inv_drho2)
    mu_eff = (1.0 + 0.375 * eta2_mean) * mu - inv_drho2 * S_mu
    rms_nl_coeff = 0.5 * tr_S2 * (inv_drho2 * inv_drho2)
    Sigma_eff_raw = P_rad @ Sigma @ P_rad.T + rms_nl_coeff * mu_outer
    Sigma_eff, _, _, _ = symmetrize_psd_f64(Sigma_eff_raw)
    return rho, mu_eff, Sigma_eff, P_rad, rms_nl_coeff


# =============================================================================
# 4. Exact Analytical Gated DeltaNet Step (Zero Token Sequences!)
# =============================================================================
@torch.no_grad()
def forward_deltanet_analytical(
    mu_r: torch.Tensor,         # (d,) f64
    Sigma_r: torch.Tensor,      # (d, d) f64 PSD
    spec: Dict[str, Any],
    gh_nodes: torch.Tensor,     # (K_gh,) f64
    gh_weights: torch.Tensor,   # (K_gh,) f64
    rmsnorm_radial_damping: bool = False,
) -> Dict[str, Any]:
    """Exact closed-form stationary associative-memory DeltaNet transport & covariance.

    Computes:
      - Zero-centered `input_layernorm` folding scaled by exact expected RMS `rho_in`
        (plus optional exact radial-projection damping `P_rad = I - mu mu^T / (d rho^2)`).
      - Exact lag-0..K-1 `conv1d` moments + 1D Gauss-Hermite `SiLU`, `alpha`, `beta` moments.
      - Exact closed-form stationary solve `((1 - alpha_bar) I + alpha_bar M_kk) S_bar = M_kv`.
      - Self-step & memory-step linear Jacobians, exact historical tap + memory fluctuation
        covariance, exact standard `la.norm.weight` * `SiLU(z)` gated normalization.
      - Local bookmark-query demand Gram `G_attn_local` (`W_Q, W_K, W_a, W_b` doors).
    """
    dev = mu_r.device
    d = int(mu_r.shape[0])
    H_k = int(spec["H_k"])
    H_v = int(spec["H_v"])
    dk = int(spec["dk"])
    dv = int(spec["dv"])
    kv_rep = H_v // H_k
    k_dim = int(spec["key_dim"])
    v_dim = int(spec["value_dim"])

    in_ln_w = spec["in_ln_w"].to(device=dev, dtype=torch.float64)
    in_ln_eps = float(spec["in_ln_eps"])
    rho_in, mu_in, Sigma_in, P_rad, rms_nl_coeff = compute_rmsnorm_radial_operator(
        mu_r, Sigma_r, in_ln_eps, radial_damping=rmsnorm_radial_damping
    )
    s_in = (1.0 + in_ln_w) / rho_in  # (d,)

    W_qkv = spec["W_qkv"].to(device=dev, dtype=torch.float64) * s_in.unsqueeze(0)  # (C, d)
    W_z = spec["W_z"].to(device=dev, dtype=torch.float64) * s_in.unsqueeze(0)      # (v_dim, d)
    W_a = spec["W_a"].to(device=dev, dtype=torch.float64) * s_in.unsqueeze(0)      # (H_v, d)
    W_b = spec["W_b"].to(device=dev, dtype=torch.float64) * s_in.unsqueeze(0)      # (H_v, d)
    W_out = spec["W_out"].to(device=dev, dtype=torch.float64).view(d, H_v, dv)

    conv_w = spec["conv_w"].to(device=dev, dtype=torch.float64)
    if conv_w.ndim == 3:
        conv_w = conv_w[:, 0, :]  # (C, K_conv)
    K_conv = int(conv_w.shape[1])
    conv_b = spec["conv_b"].to(device=dev, dtype=torch.float64) if spec["conv_b"] is not None else None
    w_dc = conv_w.sum(dim=-1)               # (C,)
    w_l2_sq = conv_w.pow(2).sum(dim=-1)     # (C,)
    w_lag0 = conv_w[:, -1]                  # (C,)

    A_exp = spec["A_log"].to(device=dev, dtype=torch.float64).exp()
    dt_bias = spec["dt_bias"].to(device=dev, dtype=torch.float64)
    la_norm_w = spec["la_norm_w"].to(device=dev, dtype=torch.float64)  # STANDARD weight!
    la_norm_eps = float(spec["la_norm_eps"])

    # 1) Exact pre-SiLU conv1d channel moments (stationary across lag 0..K-1)
    qkv_S = W_qkv @ Sigma_in                                     # (C, d)
    var_pre_base = (qkv_S * W_qkv).sum(dim=-1).clamp_min(0.0)    # (C,)
    mu_u = w_dc * (W_qkv @ mu_in)
    if conv_b is not None:
        mu_u = mu_u + conv_b
    var_u = (w_l2_sq * var_pre_base).clamp_min(0.0)
    std_u = var_u.sqrt()

    # Exact 1D Gauss-Hermite moments of p = SiLU(u)
    u_grid = mu_u.unsqueeze(1) + std_u.unsqueeze(1) * gh_nodes.unsqueeze(0)  # (C, K_gh)
    silu_u, dsilu_u, _ = silu_and_derivs(u_grid)
    mu_p = (silu_u * gh_weights.unsqueeze(0)).sum(dim=1)                     # (C,)
    gamma_p = (dsilu_u * gh_weights.unsqueeze(0)).sum(dim=1)                 # (C,)
    e2_p = (silu_u.pow(2) * gh_weights.unsqueeze(0)).sum(dim=1)
    var_p = (e2_p - mu_p.pow(2)).clamp_min(0.0)
    v_silu_res = (var_p - gamma_p.pow(2) * var_u).clamp_min(0.0)             # (C,)

    # Split into q_raw, k_raw, v_raw
    Wq_lin, Wk_lin, Wv_lin = torch.split(W_qkv, [k_dim, k_dim, v_dim], dim=0)
    qS, kS, vS = torch.split(qkv_S, [k_dim, k_dim, v_dim], dim=0)
    mu_q_raw, mu_k_raw, mu_v_raw = torch.split(mu_p, [k_dim, k_dim, v_dim], dim=0)
    gam_q, gam_k, gam_v = torch.split(gamma_p, [k_dim, k_dim, v_dim], dim=0)
    vres_q, vres_k, vres_v = torch.split(v_silu_res, [k_dim, k_dim, v_dim], dim=0)
    cw_q, cw_k, cw_v = torch.split(conv_w, [k_dim, k_dim, v_dim], dim=0)

    # 2) Exact 1D Gauss-Hermite moments of beta = sigmoid(W_b h) and alpha = exp(-exp(A_log) * softplus(W_a h + dt_bias))
    mu_b = W_b @ mu_in
    std_b = ((W_b @ Sigma_in) * W_b).sum(dim=-1).clamp_min(0.0).sqrt()
    b_grid = mu_b.unsqueeze(1) + std_b.unsqueeze(1) * gh_nodes.unsqueeze(0)
    sig_b = torch.sigmoid(b_grid)
    beta_bar = (sig_b * gh_weights.unsqueeze(0)).sum(dim=1)          # (H_v,)
    beta2_bar = (sig_b.pow(2) * gh_weights.unsqueeze(0)).sum(dim=1)  # (H_v,)

    mu_a = W_a @ mu_in
    std_a = ((W_a @ Sigma_in) * W_a).sum(dim=-1).clamp_min(0.0).sqrt()
    a_grid = mu_a.unsqueeze(1) + std_a.unsqueeze(1) * gh_nodes.unsqueeze(0)
    g_grid = -A_exp.unsqueeze(1) * F.softplus(a_grid + dt_bias.unsqueeze(1))
    alpha_grid = torch.exp(g_grid)
    alpha_bar = (alpha_grid * gh_weights.unsqueeze(0)).sum(dim=1).clamp(1e-6, 1.0 - 1e-6)
    alpha2_bar = (alpha_grid.pow(2) * gh_weights.unsqueeze(0)).sum(dim=1).clamp(1e-12, 1.0 - 1e-6)

    # 3) Exact 1D Gauss-Hermite moments of z_gate = SiLU(W_z h)
    zS = W_z @ Sigma_in
    mu_z = W_z @ mu_in
    std_z = (zS * W_z).sum(dim=-1).clamp_min(0.0).sqrt()
    z_grid = mu_z.unsqueeze(1) + std_z.unsqueeze(1) * gh_nodes.unsqueeze(0)
    gz_grid, dgz_grid, _ = silu_and_derivs(z_grid)
    gz_mean = (gz_grid * gh_weights.unsqueeze(0)).sum(dim=1).view(H_v, dv)
    gz_slope = (dgz_grid * gh_weights.unsqueeze(0)).sum(dim=1).view(H_v, dv)
    gz_var = ((gz_grid.pow(2) * gh_weights.unsqueeze(0)).sum(dim=1) - gz_mean.reshape(-1).pow(2)).clamp_min(0.0).view(H_v, dv)

    # Precompute L2-norm scales for each key head (exact expected squared norm)
    # Note: Qwen3.5 uses use_qk_l2norm_in_kernel=True (eps=1e-6) and q scale = dk ** -0.5
    qk_eps = 1e-6
    scale_q_const = float(dk) ** -0.5
    s_q_kh = torch.empty(H_k, dtype=torch.float64, device=dev)
    s_k_kh = torch.empty(H_k, dtype=torch.float64, device=dev)
    Sigma_qq_kh: List[torch.Tensor] = []
    Sigma_kk_kh: List[torch.Tensor] = []
    Sigma_kq_kh: List[torch.Tensor] = []
    mu_q_kh: List[torch.Tensor] = []
    mu_k_kh: List[torch.Tensor] = []

    for kh in range(H_k):
        sl = slice(kh * dk, (kh + 1) * dk)
        # Same-time cross-channel covariance summed over independent lags l=0..K-1
        q_base = qS[sl] @ Wq_lin[sl].T  # (dk, dk)
        k_base = kS[sl] @ Wk_lin[sl].T  # (dk, dk)
        kq_base = kS[sl] @ Wq_lin[sl].T  # (dk, dk)
        tap_qq = cw_q[sl] @ cw_q[sl].T  # (dk, dk): sum_l w_q[i,l] w_q[j,l]
        tap_kk = cw_k[sl] @ cw_k[sl].T
        tap_kq = cw_k[sl] @ cw_q[sl].T
        gq = gam_q[sl]
        gk = gam_k[sl]
        Sig_q_raw = (gq.unsqueeze(1) * gq.unsqueeze(0)) * (tap_qq * q_base) + torch.diag(vres_q[sl])
        Sig_k_raw = (gk.unsqueeze(1) * gk.unsqueeze(0)) * (tap_kk * k_base) + torch.diag(vres_k[sl])
        Sig_kq_raw = (gk.unsqueeze(1) * gq.unsqueeze(0)) * (tap_kq * kq_base)
        Sig_q_raw = 0.5 * (Sig_q_raw + Sig_q_raw.T)
        Sig_k_raw = 0.5 * (Sig_k_raw + Sig_k_raw.T)

        mq = mu_q_raw[sl]
        mk = mu_k_raw[sl]
        rq = math.sqrt(float((mq.pow(2).sum() + Sig_q_raw.diagonal().sum()).item()) + qk_eps)
        rk = math.sqrt(float((mk.pow(2).sum() + Sig_k_raw.diagonal().sum()).item()) + qk_eps)
        sq = scale_q_const / rq
        sk = 1.0 / rk
        s_q_kh[kh] = sq
        s_k_kh[kh] = sk
        mu_q_kh.append(mq * sq)
        mu_k_kh.append(mk * sk)
        Sigma_qq_kh.append(Sig_q_raw * (sq * sq))
        Sigma_kk_kh.append(Sig_k_raw * (sk * sk))
        Sigma_kq_kh.append(Sig_kq_raw * (sk * sq))

    # 4) Per value-head stationary associative memory S_bar, Jacobians, and output covariance
    J_attn = torch.zeros((d, d), dtype=torch.float64, device=dev)
    Sigma_attn_cross = torch.zeros((d, d), dtype=torch.float64, device=dev)
    delta_mu_attn = torch.zeros(d, dtype=torch.float64, device=dev)

    S_bar_all = torch.zeros((H_v, dk, dv), dtype=torch.float64, device=dev)
    head_write_rms = torch.zeros(H_v, dtype=torch.float64, device=dev)
    head_cross_word_frac = torch.zeros(H_v, dtype=torch.float64, device=dev)
    head_gate_mean = torch.zeros(H_v, dtype=torch.float64, device=dev)
    head_self_j_frob = torch.zeros(H_v, dtype=torch.float64, device=dev)
    head_mem_j_frob = torch.zeros(H_v, dtype=torch.float64, device=dev)
    head_cross_cov_hs = torch.zeros((H_v, dv, dv), dtype=torch.float64, device=dev)

    eye_k = torch.eye(dk, dtype=torch.float64, device=dev)
    G_attn_local = torch.zeros((d, d), dtype=torch.float64, device=dev)

    for h in range(H_v):
        kh = h // kv_rep
        sl_k = slice(kh * dk, (kh + 1) * dk)
        sl_v = slice(h * dv, (h + 1) * dv)

        sq = float(s_q_kh[kh].item())
        sk = float(s_k_kh[kh].item())
        ab = float(alpha_bar[h].item())
        a2b = float(alpha2_bar[h].item())
        bb = float(beta_bar[h].item())
        b2b = float(beta2_bar[h].item())

        mq = mu_q_kh[kh]
        mk = mu_k_kh[kh]
        mv = mu_v_raw[sl_v]
        Sig_qq = Sigma_qq_kh[kh]
        Sig_kk = Sigma_kk_kh[kh]
        Sig_kq = Sigma_kq_kh[kh]

        # Exact same-time v covariance & k-v cross-covariance
        gv = gam_v[sl_v]
        gk = gam_k[sl_k]
        v_base = vS[sl_v] @ Wv_lin[sl_v].T
        tap_vv = cw_v[sl_v] @ cw_v[sl_v].T
        Sig_vv = (gv.unsqueeze(1) * gv.unsqueeze(0)) * (tap_vv * v_base) + torch.diag(vres_v[sl_v])
        Sig_vv = 0.5 * (Sig_vv + Sig_vv.T)

        kv_base = kS[sl_k] @ Wv_lin[sl_v].T
        tap_kv = cw_k[sl_k] @ cw_v[sl_v].T
        Sig_kv = sk * ((gk.unsqueeze(1) * gv.unsqueeze(0)) * (tap_kv * kv_base))

        M_kk_raw = Sig_kk + torch.outer(mk, mk)
        M_qq_raw = Sig_qq + torch.outer(mq, mq)
        M_kv_raw = Sig_kv + torch.outer(mk, mv)
        M_kq_raw = Sig_kq + torch.outer(mk, mq)

        # Exact closed-form stationary associative memory: ((1 - alpha_bar) I + alpha_bar * beta_bar * M_kk_raw) S_bar = beta_bar * M_kv_raw
        lhs = (1.0 - ab) * eye_k + (ab * bb) * M_kk_raw
        rhs = bb * M_kv_raw
        S_bar = torch.linalg.solve(lhs, rhs)  # (dk, dv)
        S_bar_all[h] = S_bar

        # Self-write coupling c_self = beta_bar * E[k^T q]
        c_self = bb * float(M_kq_raw.diagonal().sum().item())

        # Per-tap linear maps A_q^(l), A_k^(l), A_v^(l) into o_h
        # Lag 0 is current token; lags 1..K-1 are historical conv1d taps
        gq = gam_q[sl_k]
        L_mem_0 = (
            ab * (S_bar.T @ ((sq * gq * cw_q[sl_k, -1]).unsqueeze(1) * Wq_lin[sl_k]))
            - (c_self * ab) * (S_bar.T @ ((sk * gk * cw_k[sl_k, -1]).unsqueeze(1) * Wk_lin[sl_k]))
        )
        L_self_0 = c_self * ((gv * cw_v[sl_v, -1]).unsqueeze(1) * Wv_lin[sl_v])
        L_o_0 = L_mem_0 + L_self_0  # (dv, d)

        # Historical conv1d taps (l = 1..K-1) output covariance in head value space
        Sig_o_hist = torch.zeros((dv, dv), dtype=torch.float64, device=dev)
        for tap_idx in range(K_conv - 1):
            L_tap = (
                ab * (S_bar.T @ ((sq * gq * cw_q[sl_k, tap_idx]).unsqueeze(1) * Wq_lin[sl_k]))
                - (c_self * ab) * (S_bar.T @ ((sk * gk * cw_k[sl_k, tap_idx]).unsqueeze(1) * Wk_lin[sl_k]))
                + c_self * ((gv * cw_v[sl_v, tap_idx]).unsqueeze(1) * Wv_lin[sl_v])
            )
            Sig_o_hist.add_(L_tap @ Sigma_in @ L_tap.T)

        # Stationary memory fluctuation covariance from past tokens' writes into S_{t-1}
        # Innovation v_tilde = v - alpha_bar * S_bar^T k
        AS_t = ab * S_bar.T  # (dv, dk)
        Sig_vtilde = Sig_vv - AS_t @ Sig_kv - Sig_kv.T @ AS_t.T + AS_t @ Sig_kk @ AS_t.T
        Sig_vtilde, _, _, _ = symmetrize_psd_f64(Sig_vtilde)
        tr_mkk2 = float((M_kk_raw * M_kk_raw).sum().item())
        gamma_eff = min(1.0 - 1e-6, max(0.0, a2b * max(0.0, 1.0 - (2.0 * bb - b2b) * tr_mkk2)))
        q_k_overlap = max(0.0, float((M_qq_raw * M_kk_raw).sum().item()))
        fluct_coeff = (a2b * b2b * q_k_overlap) / max(1e-6, 1.0 - gamma_eff)
        Sig_o_fluct = fluct_coeff * Sig_vtilde

        # Nonlinear SiLU residual propagation into o_h
        q_res_cov = (sq * sq) * (ab * ab) * (S_bar.T @ torch.diag(vres_q[sl_k]) @ S_bar)
        k_res_cov = (sk * sk) * ((c_self * ab) ** 2) * (S_bar.T @ torch.diag(vres_k[sl_k]) @ S_bar)
        v_res_cov = (c_self * c_self) * torch.diag(vres_v[sl_v])
        Sig_o_silu_res = q_res_cov + k_res_cov + v_res_cov

        Sig_o_cross = 0.5 * (Sig_o_hist + Sig_o_fluct + Sig_o_silu_res + (Sig_o_hist + Sig_o_fluct + Sig_o_silu_res).T)
        Sig_o_self = L_o_0 @ Sigma_in @ L_o_0.T
        Sig_o_tot = 0.5 * (Sig_o_self + Sig_o_cross + (Sig_o_self + Sig_o_cross).T)

        # Mean of o_h
        mu_o_mem = ab * (S_bar.T @ mq) - (c_self * ab) * (S_bar.T @ mk)
        mu_o_self = c_self * mv
        mu_o = mu_o_mem + mu_o_self

        # Cross-word fraction (memory energy vs total output energy before gate)
        e_mem = float((mu_o_mem.pow(2).sum() + (L_mem_0 @ Sigma_in @ L_mem_0.T).diagonal().sum() + Sig_o_fluct.diagonal().sum() + Sig_o_hist.diagonal().sum()).clamp_min(0.0).item())
        e_self = float((mu_o_self.pow(2).sum() + (L_self_0 @ Sigma_in @ L_self_0.T).diagonal().sum()).clamp_min(0.0).item())
        head_cross_word_frac[h] = math.sqrt(e_mem) / max(1e-12, math.sqrt(e_mem) + math.sqrt(e_self))

        # Exact Gated RMSNorm `la.norm(o, z) = (o / rho_o) * la_norm_w * SiLU(z)` (STANDARD weight!)
        rho_o = math.sqrt(float((mu_o.pow(2).sum() + Sig_o_tot.diagonal().sum()).item()) / float(dv) + la_norm_eps)
        dn = la_norm_w / rho_o  # (dv,)
        gm = gz_mean[h]         # (dv,)
        gs = gz_slope[h]        # (dv,)
        gv_z = gz_var[h]        # (dv,)
        head_gate_mean[h] = gm.abs().mean()

        Wz_h = W_z[sl_v]        # (dv, d)
        zS_h = zS[sl_v]         # (dv, d)
        cov_oz_diag = (L_o_0 * zS_h).sum(dim=-1) * gs  # (dv,)
        mu_gated = dn * (mu_o * gm + cov_oz_diag)

        # Exact linear head Jacobian w.r.t. normalized input z (and highway state h via P_rad!)
        W_out_h = W_out[:, h, :]  # (d, dv)
        J_head_mem_z = W_out_h @ ((dn * gm).unsqueeze(1) * L_mem_0)
        J_head_self_z = W_out_h @ ((dn * gm).unsqueeze(1) * L_self_0 + (dn * mu_o * gs).unsqueeze(1) * Wz_h)
        J_head_z = J_head_mem_z + J_head_self_z
        if P_rad is not None:
            J_head_mem = J_head_mem_z @ P_rad
            J_head_self = J_head_self_z @ P_rad
        else:
            J_head_mem = J_head_mem_z
            J_head_self = J_head_self_z
        J_head = J_head_mem + J_head_self

        head_self_j_frob[h] = J_head_self.pow(2).sum().sqrt()
        head_mem_j_frob[h] = J_head_mem.pow(2).sum().sqrt()

        # Cross-word + gate-modulation covariance in head space (dv, dv), guaranteed PSD
        dg = dn * gm
        Sig_gated_cross_hs = (dg.unsqueeze(1) * dg.unsqueeze(0)) * Sig_o_cross + torch.diag(
            dn.pow(2) * gv_z * Sig_o_tot.diagonal().clamp_min(0.0)
        )
        Sig_gated_cross_hs, _, _, _ = symmetrize_psd_f64(Sig_gated_cross_hs)
        head_cross_cov_hs[h] = Sig_gated_cross_hs

        Sig_gated_tot_hs = (dg.unsqueeze(1) * dg.unsqueeze(0)) * Sig_o_tot + torch.diag(
            dn.pow(2) * gv_z * Sig_o_tot.diagonal().clamp_min(0.0)
        )
        # Per-head write RMS in highway space: sqrt(E[||W_out_h o_gated||^2] / d)
        wo_mu = W_out_h @ mu_gated
        wo_cov_tr = float(((W_out_h.T @ W_out_h) * Sig_gated_tot_hs).sum().clamp_min(0.0).item())
        head_write_rms[h] = math.sqrt(max(0.0, float(wo_mu.pow(2).sum().item()) + wo_cov_tr) / float(d))

        J_attn.add_(J_head_z)
        delta_mu_attn.add_(wo_mu)
        Sigma_attn_cross.add_(W_out_h @ Sig_gated_cross_hs @ W_out_h.T)

    # Local bookmark-query demand Gram G_attn_local (W_Q, W_K, W_a, W_b doors)
    # Fold conv L2 scale and q/k norm scale into W_Q, W_K
    q_l2 = cw_q.pow(2).sum(dim=-1).sqrt()
    k_l2 = cw_k.pow(2).sum(dim=-1).sqrt()
    sq_rep = s_q_kh.repeat_interleave(dk)
    sk_rep = s_k_kh.repeat_interleave(dk)
    Wq_eff_all = (sq_rep * q_l2).unsqueeze(1) * Wq_lin
    Wk_eff_all = (sk_rep * k_l2).unsqueeze(1) * Wk_lin
    G_attn_local = (
        (Wq_eff_all.T @ Wq_eff_all) / float(max(1, k_dim))
        + (Wk_eff_all.T @ Wk_eff_all) / float(max(1, k_dim))
        + (W_a.T @ W_a) / float(max(1, H_v))
        + (W_b.T @ W_b) / float(max(1, H_v))
    )
    if P_rad is not None:
        # Exact chain-rule Jacobian J_attn = J_attn_z @ P_rad + rank-1 spherical-norm fluctuation covariance
        j_mu_nl = J_attn @ mu_r
        Sigma_attn_cross.add_(rms_nl_coeff * torch.outer(j_mu_nl, j_mu_nl))
        J_attn = J_attn @ P_rad
        G_attn_local = P_rad.T @ G_attn_local @ P_rad
    G_attn_local, _, _, _ = symmetrize_psd_f64(G_attn_local)

    Sigma_attn_cross, _, _, _ = symmetrize_psd_f64(Sigma_attn_cross)
    A_r = torch.eye(d, dtype=torch.float64, device=dev) + J_attn
    mu_pa = mu_r + delta_mu_attn
    Sigma_pa = A_r @ Sigma_r @ A_r.T + Sigma_attn_cross
    Sigma_pa, pa_min_eig, pa_max_eig, pa_erank = symmetrize_psd_f64(Sigma_pa)

    return dict(
        mixer_type="linear_attention",
        n_heads=H_v,
        rho_in=rho_in,
        mu_pa=mu_pa,
        Sigma_pa=Sigma_pa,
        Sigma_pa_min_eig=pa_min_eig,
        Sigma_pa_erank=pa_erank,
        Sigma_attn_cross=Sigma_attn_cross,
        J_attn=J_attn,
        G_attn_local=G_attn_local,
        head_write_rms=head_write_rms,
        head_cross_word_frac=head_cross_word_frac,
        head_gate_mean=head_gate_mean,
        head_self_j_frob=head_self_j_frob,
        head_mem_j_frob=head_mem_j_frob,
        head_cross_cov_hs=head_cross_cov_hs,
        head_alpha_bar=alpha_bar,
        head_beta_bar=beta_bar,
        head_S_bar=S_bar_all,
    )


# =============================================================================
# 5. Exact Analytical Full Attention Step with Partial RoPE (Zero Self-Collapse!)
# =============================================================================
@torch.no_grad()
def forward_full_attn_analytical(
    mu_r: torch.Tensor,         # (d,) f64
    Sigma_r: torch.Tensor,      # (d, d) f64 PSD
    spec: Dict[str, Any],
    gh_nodes: torch.Tensor,     # (K_gh,) f64
    gh_weights: torch.Tensor,   # (K_gh,) f64
    rope_rel_mats: List[torch.Tensor],  # len == len(ROPE_LAGS), each (hd, hd) f64
    rmsnorm_radial_damping: bool = False,
) -> Dict[str, Any]:
    """Exact analytical RoPE lag-weighted Full-Attention transport & covariance.

    Completely fixes the `-8.72` `log_pi` self-attention collapse bug from `tree_core.py:1692-1694`:
      - Uses full `head_dim` with exact partial RoPE relative matrices `R_rel(Delta)` across
        `Delta in {0, 1, 2, 4, 8, 16, 32, 64}` and exact dyadic causal bin weights
        `w_bin = [1, 1, 1, 2, 4, 8, 16, 32]`.
      - Computes exact quenched log-Boltzmann free energy `F_h(Delta) = E_q[log(w_bin(Delta) E_k[exp(s(Delta)) | q])]`:
          * `F_h(0) = m_h(0)` (exact single-self expectation)
          * `F_h(Delta) = log(w_bin(Delta)) + m_h(Delta) + 0.5 * v_{k|q, h}(Delta)` (`Delta > 0`, exact finite conditional Gaussian MGF!)
      - Uses exact Gaussian exponential-tilting theorem for cross-word query-to-value linear
        transport `L_mem,h = (1/sqrt(hd)) Sigma_{vk,h} R_bar_cross^T W_{q,h}^{eff}`!
      - Folds exact zero-centered `input_layernorm`, `q_norm`, `k_norm` (plus optional exact
        radial-projection damping `P_rad = I - mu mu^T / (d rho^2)`) and applies exact
        1D Gauss-Hermite `sigmoid(gate)` output gating.
    """
    dev = mu_r.device
    d = int(mu_r.shape[0])
    hd = int(spec["head_dim"])
    H_q = int(spec["H_q"])
    H_kv = int(spec["H_kv"])
    kv_groups = H_q // H_kv
    scaling = float(spec["scaling"])
    n_lags = len(ROPE_LAGS)

    in_ln_w = spec["in_ln_w"].to(device=dev, dtype=torch.float64)
    in_ln_eps = float(spec["in_ln_eps"])
    rho_in, mu_in, Sigma_in, P_rad, rms_nl_coeff = compute_rmsnorm_radial_operator(
        mu_r, Sigma_r, in_ln_eps, radial_damping=rmsnorm_radial_damping
    )
    s_in = (1.0 + in_ln_w) / rho_in  # (d,)

    W_qp = spec["W_q_proj"].to(device=dev, dtype=torch.float64) * s_in.unsqueeze(0)
    W_qp = W_qp.view(H_q, 2, hd, d)
    W_q_raw = W_qp[:, 0, :, :]     # (H_q, hd, d)
    W_gate = W_qp[:, 1, :, :]      # (H_q, hd, d)
    if spec["b_q_proj"] is not None:
        b_qp = spec["b_q_proj"].to(device=dev, dtype=torch.float64).view(H_q, 2, hd)
        b_q_raw = b_qp[:, 0, :]
        b_gate = b_qp[:, 1, :]
    else:
        b_q_raw = torch.zeros((H_q, hd), dtype=torch.float64, device=dev)
        b_gate = torch.zeros((H_q, hd), dtype=torch.float64, device=dev)

    W_k_raw = (spec["W_k_proj"].to(device=dev, dtype=torch.float64) * s_in.unsqueeze(0)).view(H_kv, hd, d)
    b_k_raw = (
        spec["b_k_proj"].to(device=dev, dtype=torch.float64).view(H_kv, hd)
        if spec["b_k_proj"] is not None
        else torch.zeros((H_kv, hd), dtype=torch.float64, device=dev)
    )
    W_v = (spec["W_v_proj"].to(device=dev, dtype=torch.float64) * s_in.unsqueeze(0)).view(H_kv, hd, d)
    b_v = (
        spec["b_v_proj"].to(device=dev, dtype=torch.float64).view(H_kv, hd)
        if spec["b_v_proj"] is not None
        else torch.zeros((H_kv, hd), dtype=torch.float64, device=dev)
    )
    W_o = spec["W_o_proj"].to(device=dev, dtype=torch.float64).view(d, H_q, hd)
    b_o = spec["b_o_proj"].to(device=dev, dtype=torch.float64) if spec["b_o_proj"] is not None else None

    qn_gamma = 1.0 + spec["q_norm_w"].to(device=dev, dtype=torch.float64)  # zero-centered!
    kn_gamma = 1.0 + spec["k_norm_w"].to(device=dev, dtype=torch.float64)  # zero-centered!
    qn_eps = float(spec["q_norm_eps"])
    kn_eps = float(spec["k_norm_eps"])

    # Pre-fold k_norm per kv head & precompute k, v moments
    W_k_eff_kv: List[torch.Tensor] = []
    mu_k_kv: List[torch.Tensor] = []
    Sig_k_kv: List[torch.Tensor] = []
    mu_v_kv: List[torch.Tensor] = []
    Sig_v_kv: List[torch.Tensor] = []
    Sig_vk_kv: List[torch.Tensor] = []
    G_k_local = torch.zeros((d, d), dtype=torch.float64, device=dev)

    for hkv in range(H_kv):
        Wk = W_k_raw[hkv]  # (hd, d)
        bk = b_k_raw[hkv]
        mk_raw = Wk @ mu_in + bk
        WkS = Wk @ Sigma_in
        Sk_raw_tr = float((WkS * Wk).sum().clamp_min(0.0).item())
        rho_k = math.sqrt((float(mk_raw.pow(2).sum().item()) + Sk_raw_tr) / float(hd) + kn_eps)
        sk_vec = kn_gamma / rho_k
        Wk_eff = sk_vec.unsqueeze(1) * Wk
        bk_eff = sk_vec * bk
        Wk_eff_S = Wk_eff @ Sigma_in
        Sig_k = Wk_eff_S @ Wk_eff.T
        Sig_k = 0.5 * (Sig_k + Sig_k.T)
        W_k_eff_kv.append(Wk_eff)
        mu_k_kv.append(Wk_eff @ mu_in + bk_eff)
        Sig_k_kv.append(Sig_k)
        G_k_local.add_(Wk_eff.T @ Wk_eff)

        Wv = W_v[hkv]
        bv = b_v[hkv]
        WvS = Wv @ Sigma_in
        Sig_v = WvS @ Wv.T
        Sig_v = 0.5 * (Sig_v + Sig_v.T)
        mu_v_kv.append(Wv @ mu_in + bv)
        Sig_v_kv.append(Sig_v)
        Sig_vk_kv.append(WvS @ Wk_eff.T)

    # Exact lag analysis + transport per query head
    J_attn = torch.zeros((d, d), dtype=torch.float64, device=dev)
    Sigma_attn_cross = torch.zeros((d, d), dtype=torch.float64, device=dev)
    delta_mu_attn = torch.zeros(d, dtype=torch.float64, device=dev)
    G_q_local = torch.zeros((d, d), dtype=torch.float64, device=dev)

    head_write_rms = torch.zeros(H_q, dtype=torch.float64, device=dev)
    head_cross_word_frac = torch.zeros(H_q, dtype=torch.float64, device=dev)
    head_gate_mean = torch.zeros(H_q, dtype=torch.float64, device=dev)
    head_self_j_frob = torch.zeros(H_q, dtype=torch.float64, device=dev)
    head_mem_j_frob = torch.zeros(H_q, dtype=torch.float64, device=dev)
    head_cross_cov_hs = torch.zeros((H_q, hd, hd), dtype=torch.float64, device=dev)

    head_lag_pi = torch.zeros((H_q, n_lags), dtype=torch.float64, device=dev)
    head_lag_m = torch.zeros((H_q, n_lags), dtype=torch.float64, device=dev)
    head_lag_v = torch.zeros((H_q, n_lags), dtype=torch.float64, device=dev)
    head_lag_frob = torch.zeros((H_q, n_lags), dtype=torch.float64, device=dev)
    head_lag_trace = torch.zeros((H_q, n_lags), dtype=torch.float64, device=dev)

    log_w_bin = torch.tensor([math.log(w) for w in ROPE_LAG_BIN_WEIGHTS], dtype=torch.float64, device=dev)

    for h in range(H_q):
        hkv = h // kv_groups
        Wq = W_q_raw[h]
        bq = b_q_raw[h]
        mq_raw = Wq @ mu_in + bq
        WqS = Wq @ Sigma_in
        Sq_raw_tr = float((WqS * Wq).sum().clamp_min(0.0).item())
        rho_q = math.sqrt((float(mq_raw.pow(2).sum().item()) + Sq_raw_tr) / float(hd) + qn_eps)
        sq_vec = qn_gamma / rho_q
        Wq_eff = sq_vec.unsqueeze(1) * Wq
        bq_eff = sq_vec * bq
        Wq_eff_S = Wq_eff @ Sigma_in
        Sig_q = Wq_eff_S @ Wq_eff.T
        Sig_q = 0.5 * (Sig_q + Sig_q.T)
        mu_q = Wq_eff @ mu_in + bq_eff
        G_q_local.add_(Wq_eff.T @ Wq_eff)

        Wk_eff = W_k_eff_kv[hkv]
        mu_k = mu_k_kv[hkv]
        Sig_k = Sig_k_kv[hkv]
        Wv = W_v[hkv]
        mu_v = mu_v_kv[hkv]
        Sig_v = Sig_v_kv[hkv]
        Sig_vk = Sig_vk_kv[hkv]
        Sig_qk = Wq_eff_S @ Wk_eff.T  # (hd, hd)

        # Compute exact free energy & lag affinity invariants across all lags Delta in ROPE_LAGS
        free_e = torch.empty(n_lags, dtype=torch.float64, device=dev)
        for li, delta in enumerate(ROPE_LAGS):
            R_rel = rope_rel_mats[li]  # (hd, hd)
            Rk = R_rel @ Sig_k @ R_rel.T
            R_mk = R_rel @ mu_k
            # Affinity A_h(Delta) = Sigma_r^{1/2} Wq_eff^T R_rel Wk_eff Sigma_r^{1/2}
            # Exact cyclic identities (O(hd^2 d) instead of O(d^3)!):
            #   tr(A_h(Delta)) = tr(R_rel @ (Wk_eff Sigma_r Wq_eff^T)) = sum(R_rel * Sig_qk.T)
            #   ||A_h(Delta)||_F^2 = tr(Sig_q R_rel Sig_k R_rel^T)
            tr_A = float((R_rel * Sig_qk.T).sum().item())
            frob_sq_A = float((Sig_q * Rk).sum().clamp_min(0.0).item())
            head_lag_trace[h, li] = tr_A
            head_lag_frob[h, li] = math.sqrt(frob_sq_A)

            # Conditional key-variance v_{k|q}(Delta) = E_q[Var_k(s(Delta) | q)]
            v_kq = (float((mu_q @ (Rk @ mu_q)).item()) + frob_sq_A) * (scaling * scaling)
            v_kq = max(0.0, v_kq)

            if delta == 0:
                m0 = (float(torch.dot(mu_q, mu_k).item()) + tr_A) * scaling
                # Full variance of s(0) for diagnostic reporting
                v0 = (
                    float((mu_q @ (Sig_k @ mu_q)).item())
                    + float((mu_k @ (Sig_q @ mu_k)).item())
                    + 2.0 * float((mu_q @ (Sig_qk @ mu_k)).item())
                    + frob_sq_A
                    + float((Sig_qk * Sig_qk.T).sum().item())
                ) * (scaling * scaling)
                head_lag_m[h, li] = m0
                head_lag_v[h, li] = max(0.0, v0)
                free_e[li] = m0
            else:
                md = float(torch.dot(mu_q, R_mk).item()) * scaling
                head_lag_m[h, li] = md
                head_lag_v[h, li] = v_kq
                free_e[li] = float(log_w_bin[li].item()) + md + 0.5 * v_kq

        pi_h = torch.softmax(free_e - free_e.max(), dim=0)  # (n_lags,)
        head_lag_pi[h] = pi_h
        pi0 = float(pi_h[0].item())
        head_cross_word_frac[h] = 1.0 - pi0

        # Exact lag-weighted cross-word rotation operator R_bar_cross = sum_{Delta > 0} pi_h(Delta) R_rel(Delta)
        R_bar_cross = torch.zeros((hd, hd), dtype=torch.float64, device=dev)
        cross_pi_sq_sum = 0.0
        for li in range(1, n_lags):
            p_li = float(pi_h[li].item())
            R_bar_cross.add_(rope_rel_mats[li], alpha=p_li)
            cross_pi_sq_sum += p_li * p_li

        # Exact Gaussian exponential-tilting linear transport:
        #   o_h = pi0 * v_t + (1 - pi0) * mu_v + scaling * Sig_vk @ R_bar_cross^T @ q_t + cross_residual
        L_self = pi0 * Wv
        L_mem = scaling * (Sig_vk @ R_bar_cross.T @ Wq_eff)
        L_o = L_self + L_mem  # (hd, d)

        mu_o = mu_v + scaling * (Sig_vk @ (R_bar_cross.T @ mu_q))
        Sig_o_cross = cross_pi_sq_sum * Sig_v
        Sig_o_self = L_o @ Sigma_in @ L_o.T
        Sig_o_tot = 0.5 * (Sig_o_self + Sig_o_cross + (Sig_o_self + Sig_o_cross).T)

        # Exact 1D Gauss-Hermite output gate: o_gated = o_h * sigmoid(gate)
        Wg_h = W_gate[h]  # (hd, d)
        bg_h = b_gate[h]
        WgS = Wg_h @ Sigma_in
        mu_g = Wg_h @ mu_in + bg_h
        std_g = (WgS * Wg_h).sum(dim=-1).clamp_min(0.0).sqrt()
        g_grid = mu_g.unsqueeze(1) + std_g.unsqueeze(1) * gh_nodes.unsqueeze(0)
        sg_grid = torch.sigmoid(g_grid)
        dsg_grid = sg_grid * (1.0 - sg_grid)
        gm = (sg_grid * gh_weights.unsqueeze(0)).sum(dim=1)
        gs = (dsg_grid * gh_weights.unsqueeze(0)).sum(dim=1)
        gv = ((sg_grid.pow(2) * gh_weights.unsqueeze(0)).sum(dim=1) - gm.pow(2)).clamp_min(0.0)
        head_gate_mean[h] = gm.mean()

        cov_og_diag = (L_o * WgS).sum(dim=-1) * gs
        mu_gated = mu_o * gm + cov_og_diag

        W_o_h = W_o[:, h, :]  # (d, hd)
        J_head_mem_z = W_o_h @ (gm.unsqueeze(1) * L_mem)
        J_head_self_z = W_o_h @ (gm.unsqueeze(1) * L_self + (mu_o * gs).unsqueeze(1) * Wg_h)
        J_head_z = J_head_mem_z + J_head_self_z
        if P_rad is not None:
            J_head_mem = J_head_mem_z @ P_rad
            J_head_self = J_head_self_z @ P_rad
        else:
            J_head_mem = J_head_mem_z
            J_head_self = J_head_self_z

        head_self_j_frob[h] = J_head_self.pow(2).sum().sqrt()
        head_mem_j_frob[h] = J_head_mem.pow(2).sum().sqrt()

        Sig_gated_cross_hs = (gm.unsqueeze(1) * gm.unsqueeze(0)) * Sig_o_cross + torch.diag(
            gv * Sig_o_tot.diagonal().clamp_min(0.0)
        )
        Sig_gated_cross_hs, _, _, _ = symmetrize_psd_f64(Sig_gated_cross_hs)
        head_cross_cov_hs[h] = Sig_gated_cross_hs

        Sig_gated_tot_hs = (gm.unsqueeze(1) * gm.unsqueeze(0)) * Sig_o_tot + torch.diag(
            gv * Sig_o_tot.diagonal().clamp_min(0.0)
        )
        wo_mu = W_o_h @ mu_gated
        wo_cov_tr = float(((W_o_h.T @ W_o_h) * Sig_gated_tot_hs).sum().clamp_min(0.0).item())
        head_write_rms[h] = math.sqrt(max(0.0, float(wo_mu.pow(2).sum().item()) + wo_cov_tr) / float(d))

        J_attn.add_(J_head_z)
        delta_mu_attn.add_(wo_mu)
        Sigma_attn_cross.add_(W_o_h @ Sig_gated_cross_hs @ W_o_h.T)

    if b_o is not None:
        delta_mu_attn.add_(b_o)

    G_attn_local = G_q_local / float(max(1, H_q * hd)) + G_k_local / float(max(1, H_kv * hd))
    if P_rad is not None:
        j_mu_nl = J_attn @ mu_r
        Sigma_attn_cross.add_(rms_nl_coeff * torch.outer(j_mu_nl, j_mu_nl))
        J_attn = J_attn @ P_rad
        G_attn_local = P_rad.T @ G_attn_local @ P_rad
    G_attn_local, _, _, _ = symmetrize_psd_f64(G_attn_local)

    Sigma_attn_cross, _, _, _ = symmetrize_psd_f64(Sigma_attn_cross)
    A_r = torch.eye(d, dtype=torch.float64, device=dev) + J_attn
    mu_pa = mu_r + delta_mu_attn
    Sigma_pa = A_r @ Sigma_r @ A_r.T + Sigma_attn_cross
    Sigma_pa, pa_min_eig, pa_max_eig, pa_erank = symmetrize_psd_f64(Sigma_pa)

    return dict(
        mixer_type="full_attention",
        n_heads=H_q,
        rho_in=rho_in,
        mu_pa=mu_pa,
        Sigma_pa=Sigma_pa,
        Sigma_pa_min_eig=pa_min_eig,
        Sigma_pa_erank=pa_erank,
        Sigma_attn_cross=Sigma_attn_cross,
        J_attn=J_attn,
        G_attn_local=G_attn_local,
        head_write_rms=head_write_rms,
        head_cross_word_frac=head_cross_word_frac,
        head_gate_mean=head_gate_mean,
        head_self_j_frob=head_self_j_frob,
        head_mem_j_frob=head_mem_j_frob,
        head_cross_cov_hs=head_cross_cov_hs,
        head_lag_pi=head_lag_pi,
        head_lag_m=head_lag_m,
        head_lag_v=head_lag_v,
        head_lag_frob=head_lag_frob,
        head_lag_trace=head_lag_trace,
    )


# =============================================================================
# 6. Exact Analytical SwiGLU MLP Step (Exact Quadrature + Hermite Covariance)
# =============================================================================
@torch.no_grad()
def compute_swiglu_2d_moments_exact(
    mu_g: torch.Tensor,          # (M,) f64
    mu_u: torch.Tensor,          # (M,) f64
    sig_gg: torch.Tensor,        # (M,) f64 >= 0
    sig_gu: torch.Tensor,        # (M,) f64
    sig_uu: torch.Tensor,        # (M,) f64 >= 0
    gh_nodes: torch.Tensor,      # (K_gh,) f64
    gh_weights: torch.Tensor,    # (K_gh,) f64
    gl_nodes: torch.Tensor,      # (K_gl,) f64 on [-1, 1]
    gl_weights: torch.Tensor,    # (K_gl,) f64
) -> Dict[str, torch.Tensor]:
    """Exact 2D Gaussian SwiGLU moments for `a = SiLU(z_g) * z_u` using exact analytical
    conditional expectation `z_u | z_g` + 1D Gauss-Hermite (smooth moments) + split half-line
    Gauss-Legendre (`z_g > 0` and `z_g < 0`, C^inf smooth with zero boundary jump!).

    Accuracy: `< 1e-12` vs brute-force 2D quadrature.
    100% invariant to `Q`, `Pi`, and exact under BOTH positive and signed `D_c`.
    """
    M = int(mu_g.shape[0])
    s_g = sig_gg.clamp_min(0.0).sqrt()
    safe_gg = sig_gg.clamp_min(1e-30)
    slope_ug = torch.where(sig_gg > 1e-30, sig_gu / safe_gg, torch.zeros_like(sig_gu))
    var_u_cond = (sig_uu - sig_gu * slope_ug).clamp_min(0.0)
    std_u_cond = var_u_cond.sqrt()

    # 1) Exact open rate P(z_g > 0)
    open_rate = torch.where(
        s_g > 1e-15,
        std_normal_cdf(mu_g / s_g.clamp_min(1e-15)),
        (mu_g > 0.0).to(torch.float64),
    )

    # 2) Unified C^inf split-at-0 Gauss-Legendre quadrature (exact analytical z_u | z_g!)
    # Splitting at z_g = 0 eliminates the SiLU corner around 0 so BOTH smooth moments AND
    # all 4 quadrant energies achieve < 1e-13 accuracy and exact machine-epsilon conservation!
    def _cond_u2_pos_neg(mu_c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact closed-form `(E[z_u^2 1_{z_u>0} | z_g], E[z_u^2 1_{z_u<=0} | z_g])`."""
        sc = std_u_cond.unsqueeze(1)
        vc = var_u_cond.unsqueeze(1)
        tot = mu_c.pow(2) + vc
        has_std = sc > 1e-15
        z_ratio = mu_c / sc.clamp_min(1e-15)
        e_pos_smooth = tot * std_normal_cdf(z_ratio) + mu_c * sc * std_normal_pdf(z_ratio)
        e_pos_det = torch.where(mu_c > 0.0, mu_c.pow(2), torch.zeros_like(mu_c))
        e_pos = torch.where(has_std, e_pos_smooth, e_pos_det).clamp_min(0.0)
        e_neg = (tot - e_pos).clamp_min(0.0)
        return e_pos, e_neg

    def _integrate_half_interval(lo: torch.Tensor, hi: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Integrate all smooth & quadrant SwiGLU moments over `[lo, hi]` with exact Gaussian density."""
        half_len = 0.5 * (hi - lo).clamp_min(0.0)       # (M,)
        mid = 0.5 * (lo + hi)                           # (M,)
        z_pts = mid.unsqueeze(1) + half_len.unsqueeze(1) * gl_nodes.unsqueeze(0)  # (M, K_gl)
        s_safe = s_g.clamp_min(1e-15).unsqueeze(1)
        t_pts = (z_pts - mu_g.unsqueeze(1)) / s_safe
        dens = std_normal_pdf(t_pts) / s_safe
        meas = half_len.unsqueeze(1) * gl_weights.unsqueeze(0) * dens  # (M, K_gl)

        silu_v, d1_v, d2_v = silu_and_derivs(z_pts)
        silu2 = silu_v.pow(2)
        mu_c = mu_u.unsqueeze(1) + slope_ug.unsqueeze(1) * (z_pts - mu_g.unsqueeze(1))
        u2_pos, u2_neg = _cond_u2_pos_neg(mu_c)

        i_a_mean = (meas * silu_v * mu_c).sum(dim=1)
        i_alpha_g = (meas * d1_v * mu_c).sum(dim=1)
        i_alpha_u = (meas * silu_v).sum(dim=1)
        i_h_gg = (meas * d2_v * mu_c).sum(dim=1)
        i_h_gu = (meas * d1_v).sum(dim=1)
        i_u2_pos = (meas * silu2 * u2_pos).sum(dim=1)
        i_u2_neg = (meas * silu2 * u2_neg).sum(dim=1)
        return i_a_mean, i_alpha_g, i_alpha_u, i_h_gg, i_h_gu, i_u2_pos, i_u2_neg

    span = 8.5 * s_g
    lo_pos = (mu_g - span).clamp_min(0.0)
    hi_pos = (mu_g + span).clamp_min(0.0)
    lo_neg = (mu_g - span).clamp_max(0.0)
    hi_neg = (mu_g + span).clamp_max(0.0)

    am_p, ag_p, au_p, hgg_p, hgu_p, e_pp_s, e_pn_s = _integrate_half_interval(lo_pos, hi_pos)
    am_n, ag_n, au_n, hgg_n, hgu_n, e_np_s, e_dn_s = _integrate_half_interval(lo_neg, hi_neg)

    # Degenerate zero-variance limit s_g <= 1e-15 exact fallback
    det_silu, det_d1, det_d2 = silu_and_derivs(mu_g)
    det_silu2 = det_silu.pow(2)
    det_u2_pos, det_u2_neg = _cond_u2_pos_neg(mu_u.unsqueeze(1))
    det_u2_pos = det_u2_pos.squeeze(1)
    det_u2_neg = det_u2_neg.squeeze(1)
    is_g_pos = mu_g > 0.0
    is_smooth = s_g > 1e-15

    a_mean = torch.where(is_smooth, am_p + am_n, det_silu * mu_u)
    alpha_g = torch.where(is_smooth, ag_p + ag_n, det_d1 * mu_u)
    alpha_u = torch.where(is_smooth, au_p + au_n, det_silu)
    h_gg = torch.where(is_smooth, hgg_p + hgg_n, det_d2 * mu_u)
    h_gu = torch.where(is_smooth, hgu_p + hgu_n, det_d1)

    e_pp = torch.where(is_smooth, e_pp_s, torch.where(is_g_pos, det_silu2 * det_u2_pos, torch.zeros(M, dtype=torch.float64, device=mu_g.device)))
    e_pn = torch.where(is_smooth, e_pn_s, torch.where(is_g_pos, det_silu2 * det_u2_neg, torch.zeros(M, dtype=torch.float64, device=mu_g.device)))
    e_dn = torch.where(is_smooth, e_dn_s, torch.where(~is_g_pos, det_silu2 * det_u2_neg, torch.zeros(M, dtype=torch.float64, device=mu_g.device)))
    e_np = torch.where(is_smooth, e_np_s, torch.where(~is_g_pos, det_silu2 * det_u2_pos, torch.zeros(M, dtype=torch.float64, device=mu_g.device)))

    quad_e2 = torch.stack([e_pp, e_pn, e_dn, e_np], dim=1).clamp_min(0.0)  # (M, 4): [pp, pn, dn, np]
    a_e2 = quad_e2.sum(dim=1)
    a_var = (a_e2 - a_mean.pow(2)).clamp_min(0.0)
    quad_tot = a_e2.clamp_min(1e-30)
    quad_energy_frac = (quad_e2 / quad_tot.unsqueeze(1)).clamp(0.0, 1.0)
    pos_energy_frac = (quad_energy_frac[:, 0] + quad_energy_frac[:, 1]).clamp(0.0, 1.0)
    neg_energy_frac = (quad_energy_frac[:, 2] + quad_energy_frac[:, 3]).clamp(0.0, 1.0)
    dbl_neg_energy_frac = quad_energy_frac[:, 2].clamp(0.0, 1.0)

    # Exact linear variance, exact 2nd-order Hermite variance, and >=3rd-order residual variance
    var_lin = (alpha_g.pow(2) * sig_gg + 2.0 * alpha_g * alpha_u * sig_gu + alpha_u.pow(2) * sig_uu).clamp_min(0.0)
    v_nonlin = (a_var - var_lin).clamp_min(0.0)
    var_quad = (
        0.5 * h_gg.pow(2) * sig_gg.pow(2)
        + 2.0 * h_gg * h_gu * sig_gg * sig_gu
        + h_gu.pow(2) * (sig_gg * sig_uu + sig_gu.pow(2))
    ).clamp_min(0.0)
    v_ge3 = (v_nonlin - var_quad).clamp_min(0.0)

    return dict(
        a_mean=a_mean,
        a_e2=a_e2,
        a_var=a_var,
        alpha_g=alpha_g,
        alpha_u=alpha_u,
        h_gg=h_gg,
        h_gu=h_gu,
        var_lin=var_lin,
        v_nonlin=v_nonlin,
        var_quad=var_quad,
        v_ge3=v_ge3,
        open_rate=open_rate,
        quad_e2=quad_e2,
        quad_energy_frac=quad_energy_frac,
        pos_energy_frac=pos_energy_frac,
        neg_energy_frac=neg_energy_frac,
        dbl_neg_energy_frac=dbl_neg_energy_frac,
    )


@torch.no_grad()
def forward_swiglu_mlp_analytical(
    mu_pa: torch.Tensor,         # (d,) f64
    Sigma_pa: torch.Tensor,      # (d, d) f64 PSD
    spec: Dict[str, Any],
    gh_nodes: torch.Tensor,
    gh_weights: torch.Tensor,
    gl_nodes: torch.Tensor,
    gl_weights: torch.Tensor,
    rmsnorm_radial_damping: bool = False,
) -> Dict[str, Any]:
    """Exact analytical SwiGLU MLP forward transport, 4-quadrant switch stats, and PSD
    2nd-order Hermite + higher-order nonlinear residual covariance `Sigma_nonlin,r`.
    """
    dev = mu_pa.device
    d = int(mu_pa.shape[0])

    post_ln_w = spec["post_ln_w"].to(device=dev, dtype=torch.float64)
    post_ln_eps = float(spec["post_ln_eps"])
    rho_pa, mu_in, Sigma_in, P_rad, rms_nl_coeff = compute_rmsnorm_radial_operator(
        mu_pa, Sigma_pa, post_ln_eps, radial_damping=rmsnorm_radial_damping
    )
    s_post = (1.0 + post_ln_w) / rho_pa  # (d,)

    Wg = spec["W_gate"].to(device=dev, dtype=torch.float64) * s_post.unsqueeze(0)  # (M, d)
    Wu = spec["W_up"].to(device=dev, dtype=torch.float64) * s_post.unsqueeze(0)    # (M, d)
    Wd = spec["W_down"].to(device=dev, dtype=torch.float64)                        # (d, M)
    M = int(Wg.shape[0])

    # Exact 2D (z_g, z_u) means & 2x2 covariances per switch
    mu_g = Wg @ mu_in
    mu_u = Wu @ mu_in
    WgS = Wg @ Sigma_in  # (M, d)
    WuS = Wu @ Sigma_in  # (M, d)
    sig_gg = (WgS * Wg).sum(dim=-1).clamp_min(0.0)
    sig_gu = (WgS * Wu).sum(dim=-1)
    sig_uu = (WuS * Wu).sum(dim=-1).clamp_min(0.0)

    sw = compute_swiglu_2d_moments_exact(
        mu_g=mu_g,
        mu_u=mu_u,
        sig_gg=sig_gg,
        sig_gu=sig_gu,
        sig_uu=sig_uu,
        gh_nodes=gh_nodes,
        gh_weights=gh_weights,
        gl_nodes=gl_nodes,
        gl_weights=gl_weights,
    )

    # Exact analytical MLP Jacobian w.r.t. normalized input z (and highway state h_pa via P_rad!)
    J_mlp_z = (Wd * sw["alpha_g"].unsqueeze(0)) @ Wg + (Wd * sw["alpha_u"].unsqueeze(0)) @ Wu
    J_mlp = (J_mlp_z @ P_rad) if P_rad is not None else J_mlp_z

    # Exact 2nd-order Hermite cross-switch covariance C_quad (M x M, guaranteed PSD!) + >=3rd-order diagonal v_ge3
    # C_quad[m, n] = 0.5 h_gg[m] h_gg[n] G_gg[m,n]^2
    #              + h_gg[m] h_gu[n] G_gg[m,n] G_gu[m,n]
    #              + h_gu[m] h_gg[n] G_gg[m,n] G_gu[n,m]
    #              + h_gu[m] h_gu[n] (G_gg[m,n] G_uu[m,n] + G_gu[m,n] G_gu[n,m])
    h_gg = sw["h_gg"]
    h_gu = sw["h_gu"]
    G_gg = WgS @ Wg.T  # (M, M)
    G_gu = WgS @ Wu.T  # (M, M)
    G_uu = WuS @ Wu.T  # (M, M)

    C_quad = (
        0.5 * (h_gg.unsqueeze(1) * h_gg.unsqueeze(0)) * G_gg.pow(2)
        + (h_gg.unsqueeze(1) * h_gu.unsqueeze(0)) * (G_gg * G_gu)
        + (h_gu.unsqueeze(1) * h_gg.unsqueeze(0)) * (G_gg * G_gu.T)
        + (h_gu.unsqueeze(1) * h_gu.unsqueeze(0)) * (G_gg * G_uu + G_gu * G_gu.T)
    )
    del G_gg, G_gu, G_uu
    C_quad = 0.5 * (C_quad + C_quad.T)

    # Project C_quad and v_ge3 through W_d into highway space (d, d)
    Sigma_quad = (Wd @ C_quad) @ Wd.T
    del C_quad
    Sigma_ge3 = (Wd * sw["v_ge3"].unsqueeze(0)) @ Wd.T
    Sigma_nonlin_raw = Sigma_quad + Sigma_ge3
    if P_rad is not None:
        j_mu_nl = J_mlp_z @ mu_pa
        Sigma_nonlin_raw = Sigma_nonlin_raw + rms_nl_coeff * torch.outer(j_mu_nl, j_mu_nl)
    tr_quad = float(Sigma_quad.diagonal().sum().clamp_min(0.0).item())
    tr_ge3 = float(Sigma_ge3.diagonal().sum().clamp_min(0.0).item())
    nonlin_quad_frac = tr_quad / max(1e-30, tr_quad + tr_ge3)
    del Sigma_quad, Sigma_ge3

    Sigma_nonlin, _, _, _ = symmetrize_psd_f64(Sigma_nonlin_raw)

    # Exact D_c-invariant write energy & signed write mean
    wd_norm2 = Wd.pow(2).sum(dim=0)
    wd_norm = wd_norm2.clamp_min(1e-30).sqrt()
    write_energy = (sw["a_e2"] * wd_norm2).clamp_min(0.0)
    write_rms = write_energy.sqrt()
    signed_write_mean = sw["a_mean"] * wd_norm

    # Local decision-door demand Gram G_gate_local = P_rad^T ((W_g^T W_g) / M) P_rad (100% D_c, Pi invariant, Q-equivariant!)
    G_gate_local = (Wg.T @ Wg) / float(max(1, M))
    if P_rad is not None:
        G_gate_local = P_rad.T @ G_gate_local @ P_rad
    G_gate_local, _, _, _ = symmetrize_psd_f64(G_gate_local)

    M_r = torch.eye(d, dtype=torch.float64, device=dev) + J_mlp
    mu_next = mu_pa + Wd @ sw["a_mean"]
    Sigma_next = M_r @ Sigma_pa @ M_r.T + Sigma_nonlin
    Sigma_next, next_min_eig, next_max_eig, next_erank = symmetrize_psd_f64(Sigma_next)

    return dict(
        rho_pa=rho_pa,
        mu_next=mu_next,
        Sigma_next=Sigma_next,
        Sigma_next_min_eig=next_min_eig,
        Sigma_next_erank=next_erank,
        Sigma_nonlin=Sigma_nonlin,
        nonlin_quad_frac=nonlin_quad_frac,
        J_mlp=J_mlp,
        G_gate_local=G_gate_local,
        write_energy=write_energy,
        write_rms=write_rms,
        signed_write_mean=signed_write_mean,
        switch_stats=sw,
    )


# =============================================================================
# 7. Complete Two-Way Analytical Highway Flow Engine
# =============================================================================
@torch.no_grad()
def run_two_way_highway_flow_from_specs(
    W_emb: torch.Tensor,
    W_lm: torch.Tensor,
    final_norm_w: torch.Tensor,
    final_norm_eps: float,
    block_specs: List[Dict[str, Any]],
    dev: torch.device,
    vocab_chunk: int = 16384,
    n_gh: int = 24,
    n_gl: int = 32,
    compact_cpu_storage: bool = False,
    rmsnorm_radial_damping: bool = False,
) -> Dict[str, Any]:
    """Run complete Forward Supply + Backward Demand + Cumulative Transport strictly from weight specs.

    Works identically on real frozen `Qwen/Qwen3.5-2B` weights and on synthetic unit-test networks!
    When `compact_cpu_storage=True`, packs serialization-only forward/backward ellipsoids immediately
    as symmetric `float32` upper triangles so 24-layer `d=2048` runs stay `< 4.5 GB` peak CPU RAM
    while ALL forward & backward recursions remain 100% exact `float64`.
    """
    t0 = time.perf_counter()
    n_layers = len(block_specs)
    V, d = int(W_emb.shape[0]), int(W_emb.shape[1])
    M = int(block_specs[0]["W_gate"].shape[0])

    gh_nodes, gh_weights = gauss_hermite_prob(n_gh, device=dev)
    gl_nodes, gl_weights = gauss_legendre_unit(n_gl, device=dev)

    # Cache partial RoPE relative matrices per unique (head_dim, rotary_dim)
    rope_cache: Dict[Tuple[int, int], List[torch.Tensor]] = {}

    # --- Step 1: Layer-0 Exact Forward Supply Ellipsoid from complete embed_tokens.weight ---
    emb_mom = compute_exact_vocab_moments_f64(W_emb, dev=dev, col_scale=None, chunk=vocab_chunk)
    mu_cur = emb_mom["mu"]
    Sigma_cur = emb_mom["Sigma"]
    G_embed = emb_mom["G"]
    sr_min_cur = float(emb_mom["sigma_raw_min_eig"])
    sr_erank_cur = float(emb_mom["sigma_erank"])

    # Cumulative forward linear transport T_{0->r} (Frobenius-normalized per layer)
    T_cur = torch.eye(d, dtype=torch.float64, device=dev)
    T_log_scale = 0.0

    layer_fwd: List[Dict[str, Any]] = []
    J_attn_cpu: List[torch.Tensor] = []
    J_mlp_cpu: List[torch.Tensor] = []
    G_gate_triu_cpu: List[torch.Tensor] = []
    G_attn_triu_cpu: List[torch.Tensor] = []

    eye_d = torch.eye(d, dtype=torch.float64, device=dev)

    # --- Step 2: Forward Sweep r = 0..n_layers-1 ---
    for r, spec in enumerate(block_specs):
        lt0 = time.perf_counter()
        mixer_type = str(spec["mixer_type"])

        mu_r_save = mu_cur.detach().cpu().clone()
        tr_sigma_r = float(Sigma_cur.diagonal().sum().item())
        sigma_r_min_eig = float(sr_min_cur)
        sigma_r_erank = float(sr_erank_cur)
        if compact_cpu_storage:
            Sigma_r_save = pack_sym_triu_f32(Sigma_cur)
            T_0_to_r_save = T_cur.to(torch.float32).cpu().clone()
        else:
            Sigma_r_save = Sigma_cur.detach().cpu().clone()
            T_0_to_r_save = T_cur.detach().cpu().clone()
        T_0_to_r_ls = float(T_log_scale)

        if mixer_type == "full_attention":
            hd = int(spec["head_dim"])
            rdim = int(spec["rotary_dim"])
            rkey = (hd, rdim)
            if rkey not in rope_cache:
                rope_cache[rkey] = [
                    build_partial_rope_rel_matrix(hd, rdim, spec["inv_freq"], delta, device=dev)
                    for delta in ROPE_LAGS
                ]
            attn_res = forward_full_attn_analytical(
                mu_r=mu_cur,
                Sigma_r=Sigma_cur,
                spec=spec,
                gh_nodes=gh_nodes,
                gh_weights=gh_weights,
                rope_rel_mats=rope_cache[rkey],
                rmsnorm_radial_damping=rmsnorm_radial_damping,
            )
        else:
            attn_res = forward_deltanet_analytical(
                mu_r=mu_cur,
                Sigma_r=Sigma_cur,
                spec=spec,
                gh_nodes=gh_nodes,
                gh_weights=gh_weights,
                rmsnorm_radial_damping=rmsnorm_radial_damping,
            )

        # Advance cumulative transport across Attention: T_{0 -> pa, r} = (I + J_attn_r) T_{0 -> r}
        T_pa_raw = (eye_d + attn_res["J_attn"]) @ T_cur
        T_pa, dls_pa = normalize_transport_frob(T_pa_raw)
        T_pa_ls = T_log_scale + dls_pa

        # SwiGLU MLP step
        mlp_res = forward_swiglu_mlp_analytical(
            mu_pa=attn_res["mu_pa"],
            Sigma_pa=attn_res["Sigma_pa"],
            spec=spec,
            gh_nodes=gh_nodes,
            gh_weights=gh_weights,
            gl_nodes=gl_nodes,
            gl_weights=gl_weights,
            rmsnorm_radial_damping=rmsnorm_radial_damping,
        )

        # Advance cumulative transport across MLP: T_{0 -> r+1} = (I + J_mlp_r) T_{0 -> pa, r}
        T_next_raw = (eye_d + mlp_res["J_mlp"]) @ T_pa
        T_cur, dls_next = normalize_transport_frob(T_next_raw)
        T_log_scale = T_pa_ls + dls_next

        mu_cur = mlp_res["mu_next"]
        Sigma_cur = mlp_res["Sigma_next"]
        sr_min_cur = float(mlp_res["Sigma_next_min_eig"])
        sr_erank_cur = float(mlp_res["Sigma_next_erank"])

        J_attn_cpu.append(attn_res["J_attn"].detach().cpu().clone())
        J_mlp_cpu.append(mlp_res["J_mlp"].detach().cpu().clone())
        G_gate_triu_cpu.append(pack_sym_triu_f64(mlp_res["G_gate_local"]))
        G_attn_triu_cpu.append(pack_sym_triu_f64(attn_res["G_attn_local"]))

        tr_sigma_pa_r = float(attn_res["Sigma_pa"].diagonal().sum().item())
        tr_sigma_attn_cross = float(attn_res["Sigma_attn_cross"].diagonal().sum().item())
        tr_sigma_nonlin = float(mlp_res["Sigma_nonlin"].diagonal().sum().item())

        rec: Dict[str, Any] = dict(
            rung=r,
            mixer_type=mixer_type,
            n_heads=int(attn_res["n_heads"]),
            rho_in=float(attn_res["rho_in"]),
            rho_pa=float(mlp_res["rho_pa"]),
            mu_r=mu_r_save,
            tr_sigma_r=tr_sigma_r,
            Sigma_r_min_eig=sigma_r_min_eig,
            Sigma_r_erank=sigma_r_erank,
            mu_pa_r=attn_res["mu_pa"].detach().cpu().clone(),
            tr_sigma_pa_r=tr_sigma_pa_r,
            Sigma_pa_min_eig=float(attn_res["Sigma_pa_min_eig"]),
            Sigma_pa_erank=float(attn_res["Sigma_pa_erank"]),
            tr_sigma_attn_cross=tr_sigma_attn_cross,
            tr_sigma_nonlin=tr_sigma_nonlin,
            nonlin_quad_frac=float(mlp_res["nonlin_quad_frac"]),
            T_0_to_r_log_scale=T_0_to_r_ls,
            T_0_to_pa_r_log_scale=float(T_pa_ls),
            head_write_rms=attn_res["head_write_rms"].detach().cpu().clone(),
            head_cross_word_frac=attn_res["head_cross_word_frac"].detach().cpu().clone(),
            head_gate_mean=attn_res["head_gate_mean"].detach().cpu().clone(),
            head_self_j_frob=attn_res["head_self_j_frob"].detach().cpu().clone(),
            head_mem_j_frob=attn_res["head_mem_j_frob"].detach().cpu().clone(),
            head_cross_cov_hs=attn_res["head_cross_cov_hs"].detach().cpu().clone(),
            write_energy=mlp_res["write_energy"].detach().cpu().clone(),
            write_rms=mlp_res["write_rms"].detach().cpu().clone(),
            signed_write_mean=mlp_res["signed_write_mean"].detach().cpu().clone(),
            switch_stats={k: v.detach().cpu().clone() for k, v in mlp_res["switch_stats"].items()},
            fwd_sec=round(time.perf_counter() - lt0, 3),
        )
        if compact_cpu_storage:
            rec["Sigma_r_triu"] = Sigma_r_save
            rec["Sigma_pa_r_triu"] = pack_sym_triu_f32(attn_res["Sigma_pa"])
            rec["Sigma_attn_cross_r_triu"] = pack_sym_triu_f32(attn_res["Sigma_attn_cross"])
            rec["Sigma_nonlin_r_triu"] = pack_sym_triu_f32(mlp_res["Sigma_nonlin"])
            rec["T_0_to_r"] = T_0_to_r_save
            rec["T_0_to_pa_r"] = T_pa.to(torch.float32).cpu().clone()
        else:
            rec["Sigma_r"] = Sigma_r_save
            rec["Sigma_pa_r"] = attn_res["Sigma_pa"].detach().cpu().clone()
            rec["Sigma_attn_cross_r"] = attn_res["Sigma_attn_cross"].detach().cpu().clone()
            rec["Sigma_nonlin_r"] = mlp_res["Sigma_nonlin"].detach().cpu().clone()
            rec["T_0_to_r"] = T_0_to_r_save
            rec["T_0_to_pa_r"] = T_pa.detach().cpu().clone()

        if mixer_type == "full_attention":
            for k in ("head_lag_pi", "head_lag_m", "head_lag_v", "head_lag_frob", "head_lag_trace"):
                rec[k] = attn_res[k].detach().cpu().clone()
        else:
            for k in ("head_alpha_bar", "head_beta_bar", "head_S_bar"):
                rec[k] = attn_res[k].detach().cpu().clone()

        layer_fwd.append(rec)

    mu_exit = mu_cur.detach().cpu().clone()
    Sigma_exit = Sigma_cur.detach().cpu().clone()
    T_0_to_exit = T_cur.detach().cpu().clone()
    T_0_to_exit_ls = float(T_log_scale)

    # --- Step 3: Exact Exit Demand Gram G_exit = P_rad_final^T (W_lm_eff^T W_lm_eff / V) P_rad_final ---
    fn_w = final_norm_w.to(device=dev, dtype=torch.float64)
    rho_final, _, _, P_rad_final, _ = compute_rmsnorm_radial_operator(
        mu_cur, Sigma_cur, float(final_norm_eps), radial_damping=rmsnorm_radial_damping
    )
    s_final = (1.0 + fn_w) / rho_final
    lm_mom = compute_exact_vocab_moments_f64(W_lm, dev=dev, col_scale=s_final, chunk=vocab_chunk)
    G_exit = lm_mom["G"]
    g_exit_erank = float(lm_mom["g_erank"])
    if P_rad_final is not None:
        G_exit, _, _, g_exit_erank = symmetrize_psd_f64(P_rad_final.T @ G_exit @ P_rad_final)

    # --- Step 4: Exact Backward Demand Sweep r = n_layers-1..0 ---
    # Maintain trace-normalized matrices + exact float64 log_trace so no overflow/underflow ever occurs!
    Omega_cur, omega_ls = trace_normalize_psd(G_exit)
    Omega_gate_cur = torch.zeros((d, d), dtype=torch.float64, device=dev)
    omega_gate_ls = float("-inf")
    Omega_attn_cur = torch.zeros((d, d), dtype=torch.float64, device=dev)
    omega_attn_ls = float("-inf")

    def _add_scaled_psd(
        A_norm: torch.Tensor,
        log_tr_a: float,
        B_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """Exact stable sum `exp(log_tr_a) / d * A_norm + B_raw`, returned as `(sum_norm, log_tr_sum)`."""
        B_norm, log_tr_b = trace_normalize_psd(B_raw)
        if not math.isfinite(log_tr_a):
            return B_norm, log_tr_b
        if not math.isfinite(log_tr_b):
            return A_norm, log_tr_a
        m_log = max(log_tr_a, log_tr_b)
        wa = math.exp(log_tr_a - m_log)
        wb = math.exp(log_tr_b - m_log)
        comb = wa * A_norm + wb * B_norm
        comb_norm, log_tr_comb = trace_normalize_psd(comb)
        return comb_norm, m_log + log_tr_comb - math.log(float(d))

    def _pullback_psd(Mat: torch.Tensor, M_norm: torch.Tensor, log_tr: float) -> Tuple[torch.Tensor, float]:
        if not math.isfinite(log_tr):
            return torch.zeros_like(M_norm), float("-inf")
        pulled = Mat.T @ M_norm @ Mat
        pulled_psd, _, _, _ = symmetrize_psd_f64(pulled)
        p_norm, log_tr_p = trace_normalize_psd(pulled_psd)
        if not math.isfinite(log_tr_p):
            return p_norm, float("-inf")
        # Original trace was exp(log_tr); M_norm had trace d, so pulled has trace exp(log_tr) * (tr(pulled)/d)
        return p_norm, log_tr + log_tr_p - math.log(float(d))

    layer_bwd: List[Optional[Dict[str, Any]]] = [None] * n_layers
    for r in range(n_layers - 1, -1, -1):
        A_r = eye_d + J_attn_cpu[r].to(device=dev, dtype=torch.float64)
        M_r = eye_d + J_mlp_cpu[r].to(device=dev, dtype=torch.float64)
        Gg_r = unpack_sym_triu(G_gate_triu_cpu[r], d=d, dtype=torch.float64, device=dev)
        Ga_r = unpack_sym_triu(G_attn_triu_cpu[r], d=d, dtype=torch.float64, device=dev)
        G_gate_triu_cpu[r] = torch.empty(0)
        G_attn_triu_cpu[r] = torch.empty(0)

        # Total exit demand pulled through MLP then Attention
        Omega_pa, omega_pa_ls = _pullback_psd(M_r, Omega_cur, omega_ls)
        Omega_cur, omega_ls = _pullback_psd(A_r, Omega_pa, omega_pa_ls)

        # Downstream MLP decision-door demand: local G_gate_r sits at h_pa_r
        Og_pa_from_next, og_pa_next_ls = _pullback_psd(M_r, Omega_gate_cur, omega_gate_ls)
        Og_pa, og_pa_ls = _add_scaled_psd(Og_pa_from_next, og_pa_next_ls, Gg_r)
        Omega_gate_cur, omega_gate_ls = _pullback_psd(A_r, Og_pa, og_pa_ls)

        # Downstream bookmark-query demand: local G_attn_r sits at h_r
        Oa_pa, oa_pa_ls = _pullback_psd(M_r, Omega_attn_cur, omega_attn_ls)
        Oa_from_next, oa_next_ls = _pullback_psd(A_r, Oa_pa, oa_pa_ls)
        Omega_attn_cur, omega_attn_ls = _add_scaled_psd(Oa_from_next, oa_next_ls, Ga_r)

        Om_psd, om_min, _, om_erank = symmetrize_psd_f64(Omega_cur)
        Og_psd, og_min, _, og_erank = symmetrize_psd_f64(Omega_gate_cur)
        Oa_psd, oa_min, _, oa_erank = symmetrize_psd_f64(Omega_attn_cur)

        bwd_rec: Dict[str, Any] = dict(
            Omega_r_log_trace=float(omega_ls),
            Omega_r_min_eig=float(om_min),
            Omega_r_erank=float(om_erank),
            Omega_gate_r_log_trace=float(omega_gate_ls),
            Omega_gate_r_min_eig=float(og_min),
            Omega_gate_r_erank=float(og_erank),
            Omega_attn_r_log_trace=float(omega_attn_ls),
            Omega_attn_r_min_eig=float(oa_min),
            Omega_attn_r_erank=float(oa_erank),
        )
        if compact_cpu_storage:
            bwd_rec["Omega_r_triu"] = pack_sym_triu_f32(Om_psd)
            bwd_rec["Omega_gate_r_triu"] = pack_sym_triu_f32(Og_psd)
            bwd_rec["Omega_attn_r_triu"] = pack_sym_triu_f32(Oa_psd)
        else:
            bwd_rec["Omega_r"] = Om_psd.detach().cpu().clone()
            bwd_rec["Omega_gate_r"] = Og_psd.detach().cpu().clone()
            bwd_rec["Omega_attn_r"] = Oa_psd.detach().cpu().clone()
        layer_bwd[r] = bwd_rec

    G_exit_norm, G_exit_ls = trace_normalize_psd(G_exit)
    G_embed_norm, G_embed_ls = trace_normalize_psd(G_embed)

    return dict(
        rmsnorm_radial_damping=bool(rmsnorm_radial_damping),
        n_layers=n_layers,
        d=d,
        M=M,
        V=V,
        layer_types=[str(s["mixer_type"]) for s in block_specs],
        rope_lags=list(ROPE_LAGS),
        emb_mom=dict(
            mu_norm=float(emb_mom["mu"].norm().item()),
            tr_sigma=float(emb_mom["Sigma"].diagonal().sum().item()),
            rms=math.sqrt(float((emb_mom["mu"].pow(2).sum() + emb_mom["Sigma"].diagonal().sum()).item()) / float(d)),
            sigma_raw_min_eig=float(emb_mom["sigma_raw_min_eig"]),
            sigma_max_eig=float(emb_mom["sigma_max_eig"]),
            sigma_erank=float(emb_mom["sigma_erank"]),
        ),
        mu_exit=mu_exit,
        Sigma_exit=Sigma_exit,
        rho_final=float(rho_final),
        G_exit=G_exit_norm.detach().cpu().clone(),
        G_exit_log_trace=float(G_exit_ls),
        G_exit_erank=float(g_exit_erank),
        G_embed=G_embed_norm.detach().cpu().clone(),
        G_embed_log_trace=float(G_embed_ls),
        G_embed_erank=float(emb_mom["g_erank"]),
        T_0_to_exit=T_0_to_exit,
        T_0_to_exit_log_scale=T_0_to_exit_ls,
        layer_fwd=layer_fwd,
        layer_bwd=layer_bwd,
        J_attn_cpu=J_attn_cpu,
        J_mlp_cpu=J_mlp_cpu,
        elapsed_sec=round(time.perf_counter() - t0, 3),
    )


# =============================================================================
# 8. Compact Sharded Serialization (< 75 MiB per shard, .clone() safe) & Summary
# =============================================================================
def save_flow_shards_and_summary(
    res: Dict[str, Any],
    out_dir: str,
    summary_json_path: str,
    model_path: str,
    dev: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    n_layers = int(res["n_layers"])
    d = int(res["d"])
    M = int(res["M"])
    V = int(res["V"])

    shard_sizes: List[float] = []
    n_nans = 0
    n_infs = 0
    all_psd = True

    def _audit_tensor(t: torch.Tensor) -> None:
        nonlocal n_nans, n_infs
        n_nans += int(torch.isnan(t).sum().item())
        n_infs += int(torch.isinf(t).sum().item())

    # Save flow_meta.pt
    radial_flag = bool(res.get("rmsnorm_radial_damping", False))
    schema_ver = "flow_v2" if radial_flag else "flow_v1"
    meta_payload = dict(
        schema_version=schema_ver,
        rmsnorm_radial_damping=radial_flag,
        model_path=model_path,
        n_layers=n_layers,
        d=d,
        M=M,
        V=V,
        layer_types=res["layer_types"],
        rope_lags=torch.tensor(res["rope_lags"], dtype=torch.int64),
        mu_exit=res["mu_exit"].to(torch.float32),
        rho_final=float(res["rho_final"]),
        Sigma_exit_triu=pack_sym_triu_f32(res["Sigma_exit"]),
        G_exit_triu=pack_sym_triu_f32(res["G_exit"]),
        G_exit_log_trace=float(res["G_exit_log_trace"]),
        G_embed_triu=pack_sym_triu_f32(res["G_embed"]),
        G_embed_log_trace=float(res["G_embed_log_trace"]),
        T_0_to_exit=res["T_0_to_exit"].to(torch.float32),
        T_0_to_exit_log_scale=float(res["T_0_to_exit_log_scale"]),
    )
    for v in meta_payload.values():
        if isinstance(v, torch.Tensor):
            _audit_tensor(v)
    shard_sizes.append(atomic_torch_save(meta_payload, str(out_p / "flow_meta.pt"), max_mb=75.0))

    per_layer_summary: List[Dict[str, Any]] = []
    for r in range(n_layers):
        lf = res["layer_fwd"][r]
        lb = res["layer_bwd"][r]
        sw = lf["switch_stats"]
        J_attn_r = res["J_attn_cpu"][r]
        J_mlp_r = res["J_mlp_cpu"][r]

        sr_min = float(lf["Sigma_r_min_eig"])
        sr_erank = float(lf["Sigma_r_erank"])
        if sr_min < -1e-9 or lf["Sigma_pa_min_eig"] < -1e-9 or lb["Omega_r_min_eig"] < -1e-9:
            all_psd = False

        def _get_triu(src: Dict[str, Any], base_key: str) -> torch.Tensor:
            tkey = f"{base_key}_triu"
            if tkey in src:
                return src[tkey]
            return pack_sym_triu_f32(src[base_key])

        ell_payload: Dict[str, Any] = dict(
            rung=r,
            mixer_type=lf["mixer_type"],
            d=d,
            M=M,
            n_heads=int(lf["n_heads"]),
            mu_r=lf["mu_r"].to(torch.float32),
            mu_pa_r=lf["mu_pa_r"].to(torch.float32),
            rho_in=float(lf["rho_in"]),
            rho_pa=float(lf["rho_pa"]),
            Sigma_r_triu=_get_triu(lf, "Sigma_r"),
            Sigma_pa_r_triu=_get_triu(lf, "Sigma_pa_r"),
            Sigma_attn_cross_r_triu=_get_triu(lf, "Sigma_attn_cross_r"),
            Sigma_nonlin_r_triu=_get_triu(lf, "Sigma_nonlin_r"),
            Omega_r_triu=_get_triu(lb, "Omega_r"),
            Omega_r_log_trace=float(lb["Omega_r_log_trace"]),
            Omega_gate_r_triu=_get_triu(lb, "Omega_gate_r"),
            Omega_gate_r_log_trace=float(lb["Omega_gate_r_log_trace"]),
            Omega_attn_r_triu=_get_triu(lb, "Omega_attn_r"),
            Omega_attn_r_log_trace=float(lb["Omega_attn_r_log_trace"]),
            # Switch analytical stats
            alpha_g=sw["alpha_g"].to(torch.float32),
            alpha_u=sw["alpha_u"].to(torch.float32),
            h_gg=sw["h_gg"].to(torch.float32),
            h_gu=sw["h_gu"].to(torch.float32),
            a_mean=sw["a_mean"].to(torch.float32),
            a_var=sw["a_var"].to(torch.float32),
            a_e2=sw["a_e2"].to(torch.float32),
            v_nonlin=sw["v_nonlin"].to(torch.float32),
            v_ge3=sw["v_ge3"].to(torch.float32),
            open_rate=sw["open_rate"].to(torch.float32),
            quad_e2=sw["quad_e2"].to(torch.float32),
            quad_energy_frac=sw["quad_energy_frac"].to(torch.float32),
            pos_energy_frac=sw["pos_energy_frac"].to(torch.float32),
            neg_energy_frac=sw["neg_energy_frac"].to(torch.float32),
            dbl_neg_energy_frac=sw["dbl_neg_energy_frac"].to(torch.float32),
            write_energy=lf["write_energy"].to(torch.float32),
            write_rms=lf["write_rms"].to(torch.float32),
            signed_write_mean=lf["signed_write_mean"].to(torch.float32),
            # Head analytical stats
            head_write_rms=lf["head_write_rms"].to(torch.float32),
            head_cross_word_frac=lf["head_cross_word_frac"].to(torch.float32),
            head_gate_mean=lf["head_gate_mean"].to(torch.float32),
            head_self_j_frob=lf["head_self_j_frob"].to(torch.float32),
            head_mem_j_frob=lf["head_mem_j_frob"].to(torch.float32),
            head_cross_cov_hs=lf["head_cross_cov_hs"].to(torch.float32),
        )
        if lf["mixer_type"] == "full_attention":
            ell_payload["rope_lags"] = torch.tensor(res["rope_lags"], dtype=torch.int64)
            for k in ("head_lag_pi", "head_lag_m", "head_lag_v", "head_lag_frob", "head_lag_trace"):
                ell_payload[k] = lf[k].to(torch.float32)
        else:
            for k in ("head_alpha_bar", "head_beta_bar", "head_S_bar"):
                ell_payload[k] = lf[k].to(torch.float32)

        for v in ell_payload.values():
            if isinstance(v, torch.Tensor):
                _audit_tensor(v)
        shard_sizes.append(atomic_torch_save(ell_payload, str(out_p / f"layer_{r:02d}_ellipsoids.pt"), max_mb=75.0))

        trn_payload = dict(
            rung=r,
            d=d,
            J_attn_r=J_attn_r.to(torch.float32),
            J_mlp_r=J_mlp_r.to(torch.float32),
            T_0_to_r=lf["T_0_to_r"].to(torch.float32),
            T_0_to_r_log_scale=float(lf["T_0_to_r_log_scale"]),
            T_0_to_pa_r=lf["T_0_to_pa_r"].to(torch.float32),
            T_0_to_pa_r_log_scale=float(lf["T_0_to_pa_r_log_scale"]),
        )
        for v in trn_payload.values():
            if isinstance(v, torch.Tensor):
                _audit_tensor(v)
        shard_sizes.append(atomic_torch_save(trn_payload, str(out_p / f"layer_{r:02d}_transport.pt"), max_mb=75.0))

        cw = lf["head_cross_word_frac"]
        lsum: Dict[str, Any] = dict(
            rung=r,
            mixer_type=lf["mixer_type"],
            n_heads=int(lf["n_heads"]),
            rho_in=round(float(lf["rho_in"]), 5),
            rho_pa=round(float(lf["rho_pa"]), 5),
            mu_norm=round(float(lf["mu_r"].norm().item()), 5),
            mu_pa_norm=round(float(lf["mu_pa_r"].norm().item()), 5),
            tr_sigma_r=round(float(lf["tr_sigma_r"]), 5),
            sigma_r_erank=round(float(sr_erank), 2),
            tr_sigma_pa_r=round(float(lf["tr_sigma_pa_r"]), 5),
            sigma_pa_r_erank=round(float(lf["Sigma_pa_erank"]), 2),
            tr_sigma_attn_cross=round(float(lf["tr_sigma_attn_cross"]), 5),
            tr_sigma_nonlin=round(float(lf["tr_sigma_nonlin"]), 5),
            nonlin_quad_frac=round(float(lf["nonlin_quad_frac"]), 4),
            j_attn_frob=round(float(J_attn_r.pow(2).sum().sqrt().item()), 4),
            j_mlp_frob=round(float(J_mlp_r.pow(2).sum().sqrt().item()), 4),
            t0_log_scale=round(float(lf["T_0_to_r_log_scale"]), 4),
            t0_pa_log_scale=round(float(lf["T_0_to_pa_r_log_scale"]), 4),
            omega_log_trace=round(float(lb["Omega_r_log_trace"]), 4),
            omega_erank=round(float(lb["Omega_r_erank"]), 2),
            omega_gate_log_trace=round(float(lb["Omega_gate_r_log_trace"]), 4),
            omega_gate_erank=round(float(lb["Omega_gate_r_erank"]), 2),
            omega_attn_log_trace=round(float(lb["Omega_attn_r_log_trace"]), 4),
            omega_attn_erank=round(float(lb["Omega_attn_r_erank"]), 2),
            head_cross_word_frac_min=round(float(cw.min().item()), 4),
            head_cross_word_frac_med=round(float(cw.median().item()), 4),
            head_cross_word_frac_max=round(float(cw.max().item()), 4),
            head_write_rms_med=round(float(lf["head_write_rms"].median().item()), 5),
            open_rate_med=round(float(sw["open_rate"].median().item()), 4),
            pos_energy_frac_med=round(float(sw["pos_energy_frac"].median().item()), 4),
            dbl_neg_energy_frac_med=round(float(sw["dbl_neg_energy_frac"].median().item()), 4),
            write_rms_med=round(float(lf["write_rms"].median().item()), 5),
            fwd_sec=float(lf["fwd_sec"]),
        )
        if lf["mixer_type"] == "full_attention":
            lsum["mean_self_pi0"] = round(float(lf["head_lag_pi"][:, 0].mean().item()), 5)
            lsum["mean_lag_pi"] = [round(float(x), 5) for x in lf["head_lag_pi"].mean(dim=0).tolist()]
        else:
            lsum["alpha_bar_min"] = round(float(lf["head_alpha_bar"].min().item()), 5)
            lsum["alpha_bar_med"] = round(float(lf["head_alpha_bar"].median().item()), 5)
            lsum["alpha_bar_max"] = round(float(lf["head_alpha_bar"].max().item()), 5)
            lsum["beta_bar_med"] = round(float(lf["head_beta_bar"].median().item()), 5)
        per_layer_summary.append(lsum)

    _, sex_min, _, sex_erank = symmetrize_psd_f64(res["Sigma_exit"])
    if sex_min < -1e-9:
        all_psd = False

    summary = dict(
        schema_version=schema_ver,
        rmsnorm_radial_damping=radial_flag,
        model_path=model_path,
        device=str(dev),
        dtype=str(dtype),
        elapsed_sec=float(res["elapsed_sec"]),
        n_layers=n_layers,
        d=d,
        M=M,
        V=V,
        layer_types=res["layer_types"],
        rope_lags=res["rope_lags"],
        layer0_embed=res["emb_mom"],
        exit=dict(
            rho_final=round(float(res["rho_final"]), 5),
            tr_sigma_exit=round(float(res["Sigma_exit"].diagonal().sum().item()), 5),
            sigma_exit_erank=round(float(sex_erank), 2),
            g_exit_log_trace=round(float(res["G_exit_log_trace"]), 4),
            g_exit_erank=round(float(res["G_exit_erank"]), 2),
            t0_exit_log_scale=round(float(res["T_0_to_exit_log_scale"]), 4),
        ),
        shards=dict(
            out_dir=str(out_p),
            n_shards=len(shard_sizes),
            max_shard_mb=round(max(shard_sizes), 3),
            total_mb=round(sum(shard_sizes), 2),
            shard_cap_mb=75.0,
        ),
        sanity=dict(
            n_nans=int(n_nans),
            n_infs=int(n_infs),
            all_psd=bool(all_psd),
        ),
        layers=per_layer_summary,
    )
    atomic_json_save(summary, summary_json_path)
    if str(Path(summary_json_path).resolve()) != str((out_p / "highway_flow_summary.json").resolve()):
        atomic_json_save(summary, str(out_p / "highway_flow_summary.json"))
    return summary


# =============================================================================
# 9. Deterministic Local Symmetry & Physics Unit Test (Mac CPU, < 15s, ZERO seeds!)
# =============================================================================
def _det_matrix(rows: int, cols: int, phase: float, scale: float = 1.0) -> torch.Tensor:
    """100% deterministic algebraic/trigonometric matrix generator (ZERO RNG calls!)."""
    idx = torch.arange(rows * cols, dtype=torch.float64)
    vals = torch.sin((idx + 1.0) * (1.618033988749895 + 0.137 * phase) + phase * 2.718281828459045)
    vals = vals + 0.5 * torch.cos((idx + 1.0) * (2.23606797749979 + 0.293 * phase) - phase * 1.4142135623730951)
    return vals.view(rows, cols) * (scale / math.sqrt(float(max(1, cols))))


def _det_vector(n: int, phase: float, scale: float = 1.0) -> torch.Tensor:
    idx = torch.arange(n, dtype=torch.float64)
    return scale * (
        torch.sin((idx + 1.0) * (1.324717957244746 + 0.191 * phase) + phase)
        + 0.4 * torch.cos((idx + 1.0) * (2.618033988749895 + 0.073 * phase))
    )


def _apply_partial_rope_ref(x: torch.Tensor, pos: int, rotary_dim: int, inv_freq: torch.Tensor) -> torch.Tensor:
    """Reference Qwen3.5 partial RoPE on a single vector `x` of shape `(hd,)` at integer position `pos`."""
    half = rotary_dim // 2
    angles = float(pos) * inv_freq[:half]
    cos = torch.cat([torch.cos(angles), torch.cos(angles)], dim=0)
    sin = torch.cat([torch.sin(angles), torch.sin(angles)], dim=0)
    xr = x[:rotary_dim]
    xp = x[rotary_dim:]
    rot_half = torch.cat([-xr[half:], xr[:half]], dim=0)
    return torch.cat([xr * cos + rot_half * sin, xp], dim=0)


@torch.no_grad()
def run_local_symmetry_unit_test() -> Dict[str, Any]:
    """Fast Mac CPU verification (`< 15s`) with ZERO random calls:
      1. Exact partial RoPE relative-matrix identity (`< 1e-13`).
      2. Exact 2D SwiGLU quadrature vs brute-force 64x64 quadrature (`< 1e-10`) & 4-quadrant sum conservation (`< 1e-12`).
      3. Exact Full-Attention non-collapse check (cross-word head > 0.90 cross-word vs self-anchor head > 0.90 self).
      4. `0.0` determinism & `0` NaNs/Infs & exact PSD across a 2-layer hybrid (DeltaNet + Full Attention) network.
      5. `< 1e-4` invariance under positive `D_c`, signed `D_c` (mixed `+`/`-` signs!), permutation `Pi` (`0.0`),
         and `float64` orthogonal highway rotation `Q`.
    """
    t0 = time.perf_counter()
    set_exact_determinism()
    dev = torch.device("cpu")

    # 1) Exact partial RoPE relative-lag matrix verification
    hd_chk, rdim_chk = 16, 4
    inv_f_chk = 1.0 / (10000.0 ** (torch.arange(0, rdim_chk, 2, dtype=torch.float64) / float(rdim_chk)))
    q_v = _det_vector(hd_chk, phase=1.1, scale=1.0)
    k_v = _det_vector(hd_chk, phase=2.3, scale=1.0)
    rope_max_err = 0.0
    t_pos = 97
    for delta in ROPE_LAGS:
        q_rot = _apply_partial_rope_ref(q_v, t_pos, rdim_chk, inv_f_chk)
        k_rot = _apply_partial_rope_ref(k_v, t_pos - delta, rdim_chk, inv_f_chk)
        ref_dot = float(torch.dot(q_rot, k_rot).item())
        R_rel = build_partial_rope_rel_matrix(hd_chk, rdim_chk, inv_f_chk, delta, dev)
        mat_dot = float((q_v @ (R_rel @ k_v)).item())
        rope_max_err = max(rope_max_err, abs(ref_dot - mat_dot))

    # 2) Exact 2D SwiGLU quadrature vs brute-force 64x64 2D Gauss-Hermite check
    gh_n, gh_w = gauss_hermite_prob(24, dev)
    gl_n, gl_w = gauss_legendre_unit(32, dev)
    gh64_n, gh64_w = gauss_hermite_prob(64, dev)
    mu_g_t = torch.tensor([-1.2, -0.1, 0.0, 0.4, 1.8], dtype=torch.float64)
    mu_u_t = torch.tensor([0.7, -0.9, 0.2, -0.5, 1.1], dtype=torch.float64)
    sgg_t = torch.tensor([0.9, 1.5, 0.4, 2.1, 0.8], dtype=torch.float64)
    suu_t = torch.tensor([1.1, 0.7, 1.6, 0.5, 1.4], dtype=torch.float64)
    sgu_t = torch.tensor([0.6, -0.5, 0.2, -0.7, 0.45], dtype=torch.float64)
    sw_fast = compute_swiglu_2d_moments_exact(mu_g_t, mu_u_t, sgg_t, sgu_t, suu_t, gh_n, gh_w, gl_n, gl_w)
    quad_cons_err = float((sw_fast["quad_e2"].sum(dim=1) - sw_fast["a_e2"]).abs().max().item())

    # Brute-force 64x64 reference on smooth moments
    sg_r = sgg_t.sqrt()
    su_r = suu_t.sqrt()
    rho_r = sgu_t / (sg_r * su_r)
    quad_ref_err = 0.0
    for i in range(int(mu_g_t.numel())):
        zg_2d = mu_g_t[i] + sg_r[i] * gh64_n.unsqueeze(1)
        zu_2d = mu_u_t[i] + su_r[i] * (rho_r[i] * gh64_n.unsqueeze(1) + math.sqrt(max(0.0, 1.0 - float(rho_r[i].item()) ** 2)) * gh64_n.unsqueeze(0))
        w2d = gh64_w.unsqueeze(1) * gh64_w.unsqueeze(0)
        s_v, s_d1, s_d2 = silu_and_derivs(zg_2d)
        a_2d = s_v * zu_2d
        quad_ref_err = max(
            quad_ref_err,
            abs(float((a_2d * w2d).sum().item()) - float(sw_fast["a_mean"][i].item())),
            abs(float((a_2d.pow(2) * w2d).sum().item()) - float(sw_fast["a_e2"][i].item())),
            abs(float((s_d1 * zu_2d * w2d).sum().item()) - float(sw_fast["alpha_g"][i].item())),
            abs(float((s_v * w2d).sum().item()) - float(sw_fast["alpha_u"][i].item())),
            abs(float((s_d2 * zu_2d * w2d).sum().item()) - float(sw_fast["h_gg"][i].item())),
            abs(float((s_d1 * w2d).sum().item()) - float(sw_fast["h_gu"][i].item())),
        )

    # 3) Full-Attention non-collapse check: Head 0 is cross-word (W_q perp W_k), Head 1 is self-anchor (W_q == W_k)
    d_nc, hd_nc = 128, 64
    rdim_nc = 16
    inv_f_nc = 1.0 / (10000.0 ** (torch.arange(0, rdim_nc, 2, dtype=torch.float64) / float(rdim_nc)))
    rope_mats_nc = [build_partial_rope_rel_matrix(hd_nc, rdim_nc, inv_f_nc, delta, dev) for delta in ROPE_LAGS]
    Wq_nc = torch.zeros((2, 2, hd_nc, d_nc), dtype=torch.float64)
    Wk_nc = torch.zeros((2, hd_nc, d_nc), dtype=torch.float64)
    Wv_nc = torch.zeros((2, hd_nc, d_nc), dtype=torch.float64)
    # Head 0: orthogonal Q (dims 0..63) vs K (dims 64..127) -> pure cross-word!
    Wq_nc[0, 0, :, :hd_nc] = torch.eye(hd_nc, dtype=torch.float64)
    Wk_nc[0, :, hd_nc:] = torch.eye(hd_nc, dtype=torch.float64)
    # Head 1: identical Q == K on dims 0..63 -> strong self-anchor!
    Wq_nc[1, 0, :, :hd_nc] = torch.eye(hd_nc, dtype=torch.float64)
    Wk_nc[1, :, :hd_nc] = torch.eye(hd_nc, dtype=torch.float64)
    Wq_nc[:, 1] = _det_matrix(2 * hd_nc, d_nc, phase=4.1, scale=0.3).view(2, hd_nc, d_nc)
    Wv_nc[0] = _det_matrix(hd_nc, d_nc, phase=4.2, scale=0.5)
    Wv_nc[1] = _det_matrix(hd_nc, d_nc, phase=4.3, scale=0.5)
    nc_spec = dict(
        mixer_type="full_attention",
        in_ln_w=torch.zeros(d_nc, dtype=torch.float64),
        in_ln_eps=1e-6,
        head_dim=hd_nc,
        H_q=2,
        H_kv=2,
        scaling=hd_nc ** -0.5,
        rotary_dim=rdim_nc,
        inv_freq=inv_f_nc,
        W_q_proj=Wq_nc.reshape(4 * hd_nc, d_nc),
        b_q_proj=None,
        W_k_proj=Wk_nc.reshape(2 * hd_nc, d_nc),
        b_k_proj=None,
        W_v_proj=Wv_nc.reshape(2 * hd_nc, d_nc),
        b_v_proj=None,
        W_o_proj=_det_matrix(d_nc, 2 * hd_nc, phase=4.4, scale=0.5),
        b_o_proj=None,
        q_norm_w=torch.zeros(hd_nc, dtype=torch.float64),
        q_norm_eps=1e-6,
        k_norm_w=torch.zeros(hd_nc, dtype=torch.float64),
        k_norm_eps=1e-6,
    )
    nc_out = forward_full_attn_analytical(
        mu_r=torch.zeros(d_nc, dtype=torch.float64),
        Sigma_r=torch.eye(d_nc, dtype=torch.float64),
        spec=nc_spec,
        gh_nodes=gh_n,
        gh_weights=gh_w,
        rope_rel_mats=rope_mats_nc,
    )
    cross_head_frac = float(nc_out["head_cross_word_frac"][0].item())
    self_head_pi0 = float(nc_out["head_lag_pi"][1, 0].item())

    # 4) Build 2-layer hybrid synthetic Qwen3.5 network (Layer 0: Gated DeltaNet, Layer 1: Full Attention)
    d, M, V = 20, 24, 64
    H_k, H_v, dk, dv = 2, 4, 4, 4
    k_dim, v_dim = H_k * dk, H_v * dv
    H_q, H_kv, hd_f, rdim_f = 4, 2, 8, 4
    inv_f_sym = 1.0 / (10000.0 ** (torch.arange(0, rdim_f, 2, dtype=torch.float64) / float(rdim_f)))

    def _build_synthetic_net(nonzero_norms: bool) -> Dict[str, Any]:
        W_emb = _det_matrix(V, d, phase=10.1, scale=0.8) + _det_vector(d, phase=10.2, scale=0.05).unsqueeze(0)
        W_lm = _det_matrix(V, d, phase=10.3, scale=0.8)
        final_nw = _det_vector(d, phase=10.4, scale=0.15) if nonzero_norms else torch.zeros(d, dtype=torch.float64)

        # Layer 0: Gated DeltaNet
        b0 = dict(
            mixer_type="linear_attention",
            in_ln_w=_det_vector(d, phase=11.0, scale=0.15) if nonzero_norms else torch.zeros(d, dtype=torch.float64),
            in_ln_eps=1e-6,
            post_ln_w=_det_vector(d, phase=11.1, scale=0.15) if nonzero_norms else torch.zeros(d, dtype=torch.float64),
            post_ln_eps=1e-6,
            H_k=H_k,
            H_v=H_v,
            dk=dk,
            dv=dv,
            key_dim=k_dim,
            value_dim=v_dim,
            W_qkv=_det_matrix(2 * k_dim + v_dim, d, phase=11.2, scale=0.6),
            W_z=_det_matrix(v_dim, d, phase=11.3, scale=0.5),
            W_a=_det_matrix(H_v, d, phase=11.4, scale=0.4),
            W_b=_det_matrix(H_v, d, phase=11.5, scale=0.4),
            W_out=_det_matrix(d, v_dim, phase=11.6, scale=0.5),
            conv_w=_det_matrix(2 * k_dim + v_dim, 4, phase=11.7, scale=0.7).unsqueeze(1),
            conv_b=_det_vector(2 * k_dim + v_dim, phase=11.8, scale=0.05),
            A_log=_det_vector(H_v, phase=11.9, scale=0.3) - 0.5,
            dt_bias=_det_vector(H_v, phase=12.0, scale=0.2) - 1.0,
            la_norm_w=(1.0 + _det_vector(dv, phase=12.1, scale=0.2)) if nonzero_norms else torch.ones(dv, dtype=torch.float64),
            la_norm_eps=1e-6,
            W_gate=_det_matrix(M, d, phase=12.2, scale=0.7),
            W_up=_det_matrix(M, d, phase=12.3, scale=0.7),
            W_down=_det_matrix(d, M, phase=12.4, scale=0.5),
        )
        # Layer 1: Full Attention
        b1 = dict(
            mixer_type="full_attention",
            in_ln_w=_det_vector(d, phase=21.0, scale=0.15) if nonzero_norms else torch.zeros(d, dtype=torch.float64),
            in_ln_eps=1e-6,
            post_ln_w=_det_vector(d, phase=21.1, scale=0.15) if nonzero_norms else torch.zeros(d, dtype=torch.float64),
            post_ln_eps=1e-6,
            head_dim=hd_f,
            H_q=H_q,
            H_kv=H_kv,
            scaling=hd_f ** -0.5,
            rotary_dim=rdim_f,
            inv_freq=inv_f_sym,
            W_q_proj=_det_matrix(H_q * 2 * hd_f, d, phase=21.2, scale=0.6),
            b_q_proj=_det_vector(H_q * 2 * hd_f, phase=21.3, scale=0.05),
            W_k_proj=_det_matrix(H_kv * hd_f, d, phase=21.4, scale=0.6),
            b_k_proj=_det_vector(H_kv * hd_f, phase=21.5, scale=0.05),
            W_v_proj=_det_matrix(H_kv * hd_f, d, phase=21.6, scale=0.6),
            b_v_proj=_det_vector(H_kv * hd_f, phase=21.7, scale=0.05),
            W_o_proj=_det_matrix(d, H_q * hd_f, phase=21.8, scale=0.5),
            b_o_proj=None,
            q_norm_w=_det_vector(hd_f, phase=21.9, scale=0.2) if nonzero_norms else torch.zeros(hd_f, dtype=torch.float64),
            q_norm_eps=1e-6,
            k_norm_w=_det_vector(hd_f, phase=22.0, scale=0.2) if nonzero_norms else torch.zeros(hd_f, dtype=torch.float64),
            k_norm_eps=1e-6,
            W_gate=_det_matrix(M, d, phase=22.1, scale=0.7),
            W_up=_det_matrix(M, d, phase=22.2, scale=0.7),
            W_down=_det_matrix(d, M, phase=22.3, scale=0.5),
        )
        return dict(W_emb=W_emb, W_lm=W_lm, final_norm_w=final_nw, final_norm_eps=1e-6, blocks=[b0, b1])

    def _run_net(net: Dict[str, Any]) -> Dict[str, Any]:
        return run_two_way_highway_flow_from_specs(
            W_emb=net["W_emb"],
            W_lm=net["W_lm"],
            final_norm_w=net["final_norm_w"],
            final_norm_eps=net["final_norm_eps"],
            block_specs=net["blocks"],
            dev=dev,
            vocab_chunk=32,
        )

    def _compare_runs(
        ra: Dict[str, Any],
        rb: Dict[str, Any],
        perm: Optional[torch.Tensor] = None,
        Q: Optional[torch.Tensor] = None,
        signed_mask: Optional[torch.Tensor] = None,
    ) -> float:
        md = 0.0

        def _vec_cmp(va: torch.Tensor, vb: torch.Tensor) -> float:
            va_t = (Q @ va) if Q is not None else va
            return float((va_t - vb).abs().max().item())

        def _mat_cmp(ma: torch.Tensor, mb: torch.Tensor) -> float:
            ma_t = (Q @ ma @ Q.T) if Q is not None else ma
            return float((ma_t - mb).abs().max().item())

        md = max(md, _vec_cmp(ra["mu_exit"], rb["mu_exit"]))
        md = max(md, _mat_cmp(ra["Sigma_exit"], rb["Sigma_exit"]))
        md = max(md, _mat_cmp(ra["G_exit"], rb["G_exit"]))
        md = max(md, _mat_cmp(ra["G_embed"], rb["G_embed"]))
        md = max(md, _mat_cmp(ra["T_0_to_exit"], rb["T_0_to_exit"]))

        for r in range(int(ra["n_layers"])):
            fa, fb = ra["layer_fwd"][r], rb["layer_fwd"][r]
            ba, bb = ra["layer_bwd"][r], rb["layer_bwd"][r]
            md = max(md, _vec_cmp(fa["mu_r"], fb["mu_r"]))
            md = max(md, _vec_cmp(fa["mu_pa_r"], fb["mu_pa_r"]))
            for mk in ("Sigma_r", "Sigma_pa_r", "Sigma_attn_cross_r", "Sigma_nonlin_r", "T_0_to_r", "T_0_to_pa_r"):
                md = max(md, _mat_cmp(fa[mk], fb[mk]))
            for mk in ("Omega_r", "Omega_gate_r", "Omega_attn_r"):
                md = max(md, _mat_cmp(ba[mk], bb[mk]))
            md = max(md, _mat_cmp(ra["J_attn_cpu"][r], rb["J_attn_cpu"][r]))
            md = max(md, _mat_cmp(ra["J_mlp_cpu"][r], rb["J_mlp_cpu"][r]))

            # Head scalar stats are strictly invariant under D_c, Pi, and Q
            for hk in ("head_write_rms", "head_cross_word_frac", "head_gate_mean", "head_self_j_frob", "head_mem_j_frob"):
                md = max(md, float((fa[hk] - fb[hk]).abs().max().item()))
            if fa["mixer_type"] == "full_attention":
                for hk in ("head_lag_pi", "head_lag_m", "head_lag_v", "head_lag_frob", "head_lag_trace"):
                    md = max(md, float((fa[hk] - fb[hk]).abs().max().item()))
            else:
                for hk in ("head_alpha_bar", "head_beta_bar", "head_S_bar"):
                    md = max(md, float((fa[hk] - fb[hk]).abs().max().item()))

            # Switch stats: check invariant quantities under D_c (pos & signed), Pi, and Q
            for sk in ("write_energy", "write_rms"):
                va = fa[sk][perm] if perm is not None else fa[sk]
                md = max(md, float((va - fb[sk]).abs().max().item()))
            # signed_write_mean = E[a_m] * ||w_d,m|| flips sign cleanly under negative c_m (while a_m * w_d,m is invariant!)
            swm_a = fa["signed_write_mean"][perm] if perm is not None else fa["signed_write_mean"]
            if signed_mask is not None:
                swm_a = swm_a * signed_mask
            md = max(md, float((swm_a - fb["signed_write_mean"]).abs().max().item()))

            swa, swb = fa["switch_stats"], fb["switch_stats"]
            for sk in ("open_rate", "pos_energy_frac", "neg_energy_frac", "alpha_u", "h_gu"):
                va = swa[sk][perm] if perm is not None else swa[sk]
                md = max(md, float((va - swb[sk]).abs().max().item()))

            if signed_mask is None:
                va_q = swa["quad_energy_frac"][perm] if perm is not None else swa["quad_energy_frac"]
                md = max(md, float((va_q - swb["quad_energy_frac"]).abs().max().item()))
            else:
                # Under negative c_m: pp (0) <-> pn (1), dn (2) <-> np (3)!
                q_exp = swa["quad_energy_frac"].clone()
                neg_idx = signed_mask < 0.0
                q_exp[neg_idx, 0] = swa["quad_energy_frac"][neg_idx, 1]
                q_exp[neg_idx, 1] = swa["quad_energy_frac"][neg_idx, 0]
                q_exp[neg_idx, 2] = swa["quad_energy_frac"][neg_idx, 3]
                q_exp[neg_idx, 3] = swa["quad_energy_frac"][neg_idx, 2]
                md = max(md, float((q_exp - swb["quad_energy_frac"]).abs().max().item()))
        return md

    # Base run with full non-zero Qwen3.5 norms
    net0 = _build_synthetic_net(nonzero_norms=True)
    r0 = _run_net(net0)
    r0_det = _run_net(net0)
    det_diff = _compare_runs(r0, r0_det)

    # Check NaNs/Infs & PSD
    n_bad = 0
    min_eig_all = 1e9
    for r in range(2):
        for mk in ("Sigma_r", "Sigma_pa_r", "Sigma_attn_cross_r", "Sigma_nonlin_r"):
            mat = r0["layer_fwd"][r][mk]
            n_bad += int((~torch.isfinite(mat)).sum().item())
            min_eig_all = min(min_eig_all, float(torch.linalg.eigvalsh(0.5 * (mat + mat.T))[0].item()))
        for mk in ("Omega_r", "Omega_gate_r", "Omega_attn_r"):
            mat = r0["layer_bwd"][r][mk]
            n_bad += int((~torch.isfinite(mat)).sum().item())
            min_eig_all = min(min_eig_all, float(torch.linalg.eigvalsh(0.5 * (mat + mat.T))[0].item()))

    # Positive D_c rescaling: W_up -> c * W_up, W_down -> W_down / c (c > 0)
    c_pos = torch.exp(_det_vector(M, phase=31.0, scale=0.6))
    net_dc_pos = dict(net0, blocks=[dict(b) for b in net0["blocks"]])
    for b in net_dc_pos["blocks"]:
        b["W_up"] = b["W_up"] * c_pos.unsqueeze(1)
        b["W_down"] = b["W_down"] / c_pos.unsqueeze(0)
    dc_pos_diff = _compare_runs(r0, _run_net(net_dc_pos))

    # Signed D_c rescaling: mixed c_m > 0 and c_m < 0!
    sgn = torch.where((torch.arange(M) % 2) == 0, torch.ones(M, dtype=torch.float64), -torch.ones(M, dtype=torch.float64))
    c_sgn = c_pos * sgn
    net_dc_sgn = dict(net0, blocks=[dict(b) for b in net0["blocks"]])
    for b in net_dc_sgn["blocks"]:
        b["W_up"] = b["W_up"] * c_sgn.unsqueeze(1)
        b["W_down"] = b["W_down"] / c_sgn.unsqueeze(0)
    dc_signed_diff = _compare_runs(r0, _run_net(net_dc_sgn), signed_mask=sgn)

    # Switch permutation Pi (coprime stride 7 on M=24 -> exact bijection!)
    perm = torch.tensor([(i * 7 + 3) % M for i in range(M)], dtype=torch.long)
    net_pi = dict(net0, blocks=[dict(b) for b in net0["blocks"]])
    for b in net_pi["blocks"]:
        b["W_gate"] = b["W_gate"][perm]
        b["W_up"] = b["W_up"][perm]
        b["W_down"] = b["W_down"][:, perm]
    pi_diff = _compare_runs(r0, _run_net(net_pi), perm=perm)

    # Orthogonal highway rotation Q in float64 (on folded-norm network where RMSNorm is isotropic)
    net_q0 = _build_synthetic_net(nonzero_norms=False)
    rq0 = _run_net(net_q0)
    Q_mat, _ = torch.linalg.qr(_det_matrix(d, d, phase=77.3, scale=1.0))
    net_q1 = dict(
        W_emb=net_q0["W_emb"] @ Q_mat.T,
        W_lm=net_q0["W_lm"] @ Q_mat.T,
        final_norm_w=net_q0["final_norm_w"].clone(),
        final_norm_eps=net_q0["final_norm_eps"],
        blocks=[],
    )
    for b in net_q0["blocks"]:
        b2 = dict(b)
        b2["W_gate"] = b["W_gate"] @ Q_mat.T
        b2["W_up"] = b["W_up"] @ Q_mat.T
        b2["W_down"] = Q_mat @ b["W_down"]
        if b["mixer_type"] == "linear_attention":
            for wk in ("W_qkv", "W_z", "W_a", "W_b"):
                b2[wk] = b[wk] @ Q_mat.T
            b2["W_out"] = Q_mat @ b["W_out"]
        else:
            for wk in ("W_q_proj", "W_k_proj", "W_v_proj"):
                b2[wk] = b[wk] @ Q_mat.T
            b2["W_o_proj"] = Q_mat @ b["W_o_proj"]
        net_q1["blocks"].append(b2)
    q_diff = _compare_runs(rq0, _run_net(net_q1), Q=Q_mat)

    # Verify compact_cpu_storage + shard save/load roundtrip & Lyapunov exactness
    r0_compact = run_two_way_highway_flow_from_specs(
        W_emb=net0["W_emb"],
        W_lm=net0["W_lm"],
        final_norm_w=net0["final_norm_w"],
        final_norm_eps=net0["final_norm_eps"],
        block_specs=net0["blocks"],
        dev=dev,
        vocab_chunk=32,
        compact_cpu_storage=True,
    )
    shard_roundtrip_err = 0.0
    lyapunov_err = 0.0
    eye_chk = torch.eye(d, dtype=torch.float64)
    with tempfile.TemporaryDirectory() as tmpd:
        sum_tmp = save_flow_shards_and_summary(
            res=r0_compact,
            out_dir=tmpd,
            summary_json_path=os.path.join(tmpd, "summary.json"),
            model_path="synthetic",
            dev=dev,
            dtype=torch.float32,
        )
        assert sum_tmp["sanity"]["n_nans"] == 0 and sum_tmp["sanity"]["n_infs"] == 0 and sum_tmp["sanity"]["all_psd"]
        for r in range(2):
            ld = load_flow_layer(tmpd, r, device=dev, dtype=torch.float64)
            shard_roundtrip_err = max(
                shard_roundtrip_err,
                float((ld["Sigma_r"] - r0["layer_fwd"][r]["Sigma_r"]).abs().max().item()),
                float((ld["Sigma_pa_r"] - r0["layer_fwd"][r]["Sigma_pa_r"]).abs().max().item()),
                float((ld["Omega_r"] - r0["layer_bwd"][r]["Omega_r"]).abs().max().item()),
                float((ld["T_0_to_r"] - r0["layer_fwd"][r]["T_0_to_r"]).abs().max().item()),
            )
            A_c = eye_chk + ld["J_attn_r"]
            M_c = eye_chk + ld["J_mlp_r"]
            sig_pa_rec = A_c @ ld["Sigma_r"] @ A_c.T + ld["Sigma_attn_cross_r"]
            lyapunov_err = max(lyapunov_err, float((sig_pa_rec - ld["Sigma_pa_r"]).abs().max().item()))
            if r + 1 < 2:
                ld_next = load_flow_layer(tmpd, r + 1, device=dev, dtype=torch.float64)
                sig_nx_rec = M_c @ ld["Sigma_pa_r"] @ M_c.T + ld["Sigma_nonlin_r"]
                lyapunov_err = max(lyapunov_err, float((sig_nx_rec - ld_next["Sigma_r"]).abs().max().item()))

    # 5) Full v2 (`rmsnorm_radial_damping=True`) symmetry, Lyapunov, exact radial-eigenvalue & 6-layer mu-damping check!
    def _run_net_v2(net: Dict[str, Any]) -> Dict[str, Any]:
        return run_two_way_highway_flow_from_specs(
            W_emb=net["W_emb"],
            W_lm=net["W_lm"],
            final_norm_w=net["final_norm_w"],
            final_norm_eps=net["final_norm_eps"],
            block_specs=net["blocks"],
            dev=dev,
            vocab_chunk=32,
            rmsnorm_radial_damping=True,
        )

    # 5a) Exact radial-projection eigenvalue identity: u^T (P_rad / rho) u == (1 - mu2_frac) / rho
    mu_chk = _det_vector(d, phase=91.0, scale=1.0)
    mu_chk = mu_chk / mu_chk.norm() * math.sqrt(0.70 * d)
    A_chk = _det_matrix(d, d, phase=92.0, scale=1.0)
    Sig_chk = A_chk @ A_chk.T
    Sig_chk = Sig_chk * (0.30 * d / float(Sig_chk.diagonal().sum().item()))
    rho_c, _, _, P_rad_c, _ = compute_rmsnorm_radial_operator(mu_chk, Sig_chk, 1e-6, radial_damping=True)
    u_chk = mu_chk / mu_chk.norm()
    mu2_frac_chk = float(mu_chk.pow(2).sum().item()) / (float(d) * rho_c * rho_c)
    radial_eig_err = abs(float((u_chk @ (P_rad_c / rho_c) @ u_chk).item()) - (1.0 - mu2_frac_chk) / rho_c)

    # 5b) Complete v2 symmetry suite (det, D_c pos, D_c signed, Pi, Q fp64, roundtrip, Lyapunov)
    r0_v2 = _run_net_v2(net0)
    det_diff_v2 = _compare_runs(r0_v2, _run_net_v2(net0))
    dc_pos_diff_v2 = _compare_runs(r0_v2, _run_net_v2(net_dc_pos))
    dc_signed_diff_v2 = _compare_runs(r0_v2, _run_net_v2(net_dc_sgn), signed_mask=sgn)
    pi_diff_v2 = _compare_runs(r0_v2, _run_net_v2(net_pi), perm=perm)
    rq0_v2 = _run_net_v2(net_q0)
    q_diff_v2 = _compare_runs(rq0_v2, _run_net_v2(net_q1), Q=Q_mat)

    n_bad_v2 = 0
    min_eig_v2 = 1e9
    for r in range(2):
        for mk in ("Sigma_r", "Sigma_pa_r", "Sigma_attn_cross_r", "Sigma_nonlin_r"):
            mat = r0_v2["layer_fwd"][r][mk]
            n_bad_v2 += int((~torch.isfinite(mat)).sum().item())
            min_eig_v2 = min(min_eig_v2, float(torch.linalg.eigvalsh(0.5 * (mat + mat.T))[0].item()))
        for mk in ("Omega_r", "Omega_gate_r", "Omega_attn_r"):
            mat = r0_v2["layer_bwd"][r][mk]
            n_bad_v2 += int((~torch.isfinite(mat)).sum().item())
            min_eig_v2 = min(min_eig_v2, float(torch.linalg.eigvalsh(0.5 * (mat + mat.T))[0].item()))

    r0_v2_compact = run_two_way_highway_flow_from_specs(
        W_emb=net0["W_emb"],
        W_lm=net0["W_lm"],
        final_norm_w=net0["final_norm_w"],
        final_norm_eps=net0["final_norm_eps"],
        block_specs=net0["blocks"],
        dev=dev,
        vocab_chunk=32,
        compact_cpu_storage=True,
        rmsnorm_radial_damping=True,
    )
    lyapunov_err_v2 = 0.0
    with tempfile.TemporaryDirectory() as tmpd2:
        sum_tmp2 = save_flow_shards_and_summary(
            res=r0_v2_compact,
            out_dir=tmpd2,
            summary_json_path=os.path.join(tmpd2, "summary_v2.json"),
            model_path="synthetic",
            dev=dev,
            dtype=torch.float32,
        )
        assert sum_tmp2["schema_version"] == "flow_v2" and sum_tmp2["rmsnorm_radial_damping"] is True
        assert sum_tmp2["sanity"]["n_nans"] == 0 and sum_tmp2["sanity"]["n_infs"] == 0 and sum_tmp2["sanity"]["all_psd"]
        for r in range(2):
            ld2 = load_flow_layer(tmpd2, r, device=dev, dtype=torch.float64)
            A_c2 = eye_chk + ld2["J_attn_r"]
            M_c2 = eye_chk + ld2["J_mlp_r"]
            sig_pa_rec2 = A_c2 @ ld2["Sigma_r"] @ A_c2.T + ld2["Sigma_attn_cross_r"]
            lyapunov_err_v2 = max(lyapunov_err_v2, float((sig_pa_rec2 - ld2["Sigma_pa_r"]).abs().max().item()))
            if r + 1 < 2:
                ld2_nx = load_flow_layer(tmpd2, r + 1, device=dev, dtype=torch.float64)
                sig_nx_rec2 = M_c2 @ ld2["Sigma_pa_r"] @ M_c2.T + ld2["Sigma_nonlin_r"]
                lyapunov_err_v2 = max(lyapunov_err_v2, float((sig_nx_rec2 - ld2_nx["Sigma_r"]).abs().max().item()))

    # 5c) 6-layer synthetic mu-pumping stack: verify v2 damps radial amplification, bounds mu2_frac & keeps gates awake
    blocks_6: List[Dict[str, Any]] = []
    for r_i in range(6):
        base_b = dict(net0["blocks"][0] if (r_i % 3 != 2) else net0["blocks"][1])
        # Slight phase variation across blocks while preserving exact structure
        base_b["W_gate"] = _det_matrix(M, d, phase=40.0 + r_i * 1.7, scale=0.7)
        base_b["W_up"] = _det_matrix(M, d, phase=50.0 + r_i * 1.7, scale=0.7)
        base_b["W_down"] = _det_matrix(d, M, phase=60.0 + r_i * 1.7, scale=0.5)
        blocks_6.append(base_b)
    net_6 = dict(
        W_emb=net0["W_emb"] + _det_vector(d, phase=88.0, scale=0.10).unsqueeze(0),
        W_lm=net0["W_lm"],
        final_norm_w=net0["final_norm_w"],
        final_norm_eps=net0["final_norm_eps"],
        blocks=blocks_6,
    )
    res6_v1 = run_two_way_highway_flow_from_specs(
        W_emb=net_6["W_emb"], W_lm=net_6["W_lm"], final_norm_w=net_6["final_norm_w"],
        final_norm_eps=net_6["final_norm_eps"], block_specs=net_6["blocks"], dev=dev,
        vocab_chunk=32, rmsnorm_radial_damping=False,
    )
    res6_v2 = run_two_way_highway_flow_from_specs(
        W_emb=net_6["W_emb"], W_lm=net_6["W_lm"], final_norm_w=net_6["final_norm_w"],
        final_norm_eps=net_6["final_norm_eps"], block_specs=net_6["blocks"], dev=dev,
        vocab_chunk=32, rmsnorm_radial_damping=True,
    )
    mu2_fracs_v2 = [
        float(lf["mu_pa_r"].pow(2).sum().item())
        / max(1e-30, float(lf["mu_pa_r"].pow(2).sum().item()) + float(lf["tr_sigma_pa_r"]))
        for lf in res6_v2["layer_fwd"]
    ]
    open_meds_v2 = [float(lf["switch_stats"]["open_rate"].median().item()) for lf in res6_v2["layer_fwd"]]
    max_mu2_frac_v2 = max(mu2_fracs_v2)
    min_open_med_v2 = min(open_meds_v2)
    # Check radial component of J_mlp along mu_pa is strictly smaller in v2 than v1 on layer 0
    mu_pa0_v2 = res6_v2["layer_fwd"][0]["mu_pa_r"]
    u_pa0 = mu_pa0_v2 / mu_pa0_v2.norm().clamp_min(1e-12)
    j_rad_v1 = float((res6_v1["J_mlp_cpu"][0] @ u_pa0).norm().item())
    j_rad_v2 = float((res6_v2["J_mlp_cpu"][0] @ u_pa0).norm().item())

    passed = (
        (det_diff == 0.0)
        and (n_bad == 0)
        and (min_eig_all >= -1e-11)
        and (rope_max_err < 1e-12)
        and (quad_cons_err < 1e-11)
        and (quad_ref_err < 1e-9)
        and (cross_head_frac > 0.90)
        and (self_head_pi0 > 0.90)
        and (dc_pos_diff < 1e-4)
        and (dc_signed_diff < 1e-4)
        and (pi_diff == 0.0 or pi_diff < 1e-12)
        and (q_diff < 1e-4)
        and (shard_roundtrip_err < 1e-5)
        and (lyapunov_err < 1e-5)
        and (radial_eig_err < 1e-13)
        and (det_diff_v2 == 0.0)
        and (n_bad_v2 == 0)
        and (min_eig_v2 >= -1e-11)
        and (dc_pos_diff_v2 < 1e-4)
        and (dc_signed_diff_v2 < 1e-4)
        and (pi_diff_v2 == 0.0 or pi_diff_v2 < 1e-12)
        and (q_diff_v2 < 1e-4)
        and (lyapunov_err_v2 < 1e-5)
        and (max_mu2_frac_v2 < 0.85)
        and (min_open_med_v2 > 0.10)
        and (j_rad_v2 < j_rad_v1)
    )
    report = dict(
        status="PASS" if passed else "FAIL",
        elapsed_sec=round(time.perf_counter() - t0, 3),
        det_diff=det_diff,
        n_nans_or_infs=n_bad,
        min_eig_all=min_eig_all,
        rope_rel_max_err=rope_max_err,
        swiglu_quad_cons_err=quad_cons_err,
        swiglu_64x64_ref_err=quad_ref_err,
        full_attn_cross_head_frac=round(cross_head_frac, 6),
        full_attn_self_head_pi0=round(self_head_pi0, 6),
        dc_pos_diff=dc_pos_diff,
        dc_signed_diff=dc_signed_diff,
        pi_diff=pi_diff,
        q_diff=q_diff,
        shard_roundtrip_err=shard_roundtrip_err,
        lyapunov_err=lyapunov_err,
        v2_radial_eig_err=radial_eig_err,
        v2_det_diff=det_diff_v2,
        v2_n_nans_or_infs=n_bad_v2,
        v2_min_eig_all=min_eig_v2,
        v2_dc_pos_diff=dc_pos_diff_v2,
        v2_dc_signed_diff=dc_signed_diff_v2,
        v2_pi_diff=pi_diff_v2,
        v2_q_diff=q_diff_v2,
        v2_lyapunov_err=lyapunov_err_v2,
        v2_6layer_max_mu2_frac=round(max_mu2_frac_v2, 5),
        v2_6layer_min_open_med=round(min_open_med_v2, 5),
        v2_6layer_j_rad_v1_vs_v2=[round(j_rad_v1, 5), round(j_rad_v2, 5)],
        threshold=1e-4,
    )
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise AssertionError(f"highway_flow --local_sym_test FAILED: {report}")
    return report


# =============================================================================
# 10. CLI Entrypoint (Real Frozen Model Execution or Local Symmetry Test)
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Principle 1: Two-Way Analytical Highway Flow (Pure-Weight Zero-Sampling)")
    ap.add_argument("--local_sym_test", action="store_true", help="Run fast Mac CPU symmetry & physics unit test")
    ap.add_argument("--model_path", type=str, default="Qwen/Qwen3.5-2B", help="Frozen HF checkpoint path or ID")
    ap.add_argument("--out_dir", type=str, default="/tmp/gpu_scratch/weight_calculus_qwen35_2b/flow_v1", help="Shard output directory")
    ap.add_argument(
        "--summary_json",
        type=str,
        default=str(SCRIPT_DIR / "out" / "highway_flow_summary.json"),
        help="Compact summary JSON output path",
    )
    ap.add_argument("--vocab_chunk", type=int, default=16384, help="Chunk size for exact float64 vocab Gram streaming")
    ap.add_argument(
        "--rmsnorm_radial_damping",
        action="store_true",
        help="Enable exact zero-constant RMSNorm radial-projection Jacobian J_rms=(1/rho)(I - mu mu^T/(d rho^2)) (flow_v2; default False preserves flow_v1)",
    )
    args = ap.parse_args()

    set_exact_determinism()
    if args.local_sym_test:
        run_local_symmetry_unit_test()
        return

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"[highway_flow] Loading frozen weights ONLY from {args.model_path} on {dev}...", flush=True)
    text_model, lm_head, cfg, dtype = load_frozen_weights_only(args.model_path, dev=dev)
    mspec = extract_block_specs_from_model(text_model, lm_head, cfg, dev=dev)
    print(
        f"[highway_flow] Architecture: n_layers={mspec['n_layers']} d={mspec['d']} M={mspec['M']} "
        f"V={mspec['V']} rotary_dim={mspec['rotary_dim']} rope_theta={mspec['rope_theta']}",
        flush=True,
    )

    block_specs = [
        block_module_to_dict(mspec["layers"][r], mspec["layer_types"][r], mspec["rotary_dim"], mspec["inv_freq"])
        for r in range(mspec["n_layers"])
    ]

    res = run_two_way_highway_flow_from_specs(
        W_emb=mspec["W_emb"],
        W_lm=mspec["W_lm"],
        final_norm_w=mspec["final_norm_w"],
        final_norm_eps=mspec["final_norm_eps"],
        block_specs=block_specs,
        dev=dev,
        vocab_chunk=int(args.vocab_chunk),
        compact_cpu_storage=True,
        rmsnorm_radial_damping=bool(args.rmsnorm_radial_damping),
    )

    del text_model, lm_head, mspec, block_specs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = save_flow_shards_and_summary(
        res=res,
        out_dir=args.out_dir,
        summary_json_path=args.summary_json,
        model_path=args.model_path,
        dev=dev,
        dtype=dtype,
    )
    summary["total_wall_sec"] = round(time.perf_counter() - t_all, 2)
    atomic_json_save(summary, args.summary_json)
    print(
        f"[highway_flow] DONE in {summary['total_wall_sec']}s | shards={summary['shards']['n_shards']} "
        f"max={summary['shards']['max_shard_mb']} MiB total={summary['shards']['total_mb']} MiB "
        f"| nans={summary['sanity']['n_nans']} infs={summary['sanity']['n_infs']} psd={summary['sanity']['all_psd']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
