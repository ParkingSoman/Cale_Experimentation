#!/usr/bin/env python3
"""GPU-Resident 40-Layer Second-Order OBS, Analytical Spectrum & Fast Checkpoint Engine (`fast_obs.py`).

Designed for Apple M5 Metal (`MLX 0.32+` + AMX FP64 Cholesky) with 100% pure-CPU NumPy/SciPy
parity fallbacks (`HYPERLAB_CPU_ONLY=1`) so every mathematical kernel is unit-tested to `< 1e-4`
against naive FP64 OBS references before touching Metal GPU.

Core Composable Primitives:
  1. `load_sharded_packed_moe_fast(model, ckpt_dir, ...)`:
     Loads sharded `L00..L39.safetensors` (`obs_6b_v8_*`) OR single-file `packed_moe.safetensors`
     directly into `PackedBucketed1Shot` + `HyperSinkMLPBlock` in `< 2s` with tight 24 GiB RAM
     discipline (releases parent 12.4 GiB MoE before materializing shards).
  2. `compute_obs_hessian_and_inv_fast(X, weights=None, damp=0.01, ...)`:
     GPU-resident weighted Gram `H = X^T diag(w) X` (accepts `mx.array`, `np.ndarray`, or Vault
     `int8-g64` tuple `(x_q, x_s)`!) + exact `1-Chol-Rev` upper Cholesky `U` (`U^T U = H_damped^{-1}`)
     and `H_inv` (`2.5x` faster & better conditioned than double-Cholesky!).
  3. `obs_prune_matrix_fast(W, H_inv, threshold_lambda=None, target_density=None, block_size=128, ...)`:
     Zero-Python-inner-loop vectorized SparseGPT / exact sequential OBS using a custom register-
     resident `mx.fast.metal_kernel` + BLAS-3 outer block GEMMs (plus batched 3D variant for all
     256 experts in parallel!). Returns BOTH pruned+compensated weights AND the exact cumulative
     curvature loss curve `loss(nnz)` / `N(tau)` spectrum!
  4. `coupled_moe_obs_layer_fast(...)`:
     Single-pass coupled second-order OBS across all 256 experts' `(gate_proj, up_proj, down_proj)`:
       - Exact `H_x` for `[gate; up]` and exact per-expert `H_{act, e}` for `down_proj`
       - Exact second-order channel-level scores `||d_{e,c}||^2 / [H_{act, e}^{-1}]_{c,c}` + full
         `N(tau)` channel Pareto frontier
       - Coupled post-prune activation recomputation + closed-form `down_proj` absorption + OBS
  5. `reanchor_down_norm_preserving_fast(...)`:
     Exact closed-form on-policy ridge refit + variance/norm-preserving scaling (`norm_ratio -> 1.000`)
     in `< 1.0s/layer`!
"""
from __future__ import annotations

import gc
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular

from . import D_MODEL, N_CHANNELS, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx
from .hyper_moe import HyperSinkMLPBlock, MTPCompatMLP, PackedBucketed1Shot, pack_bucketed_1shot, unwrap_hyper_mlp
from .hyper_vault import unpack_int8_g64_np


# =============================================================================
# 0. Structured Result Dataclasses
# =============================================================================

@dataclass
class OBSHessianResult:
    """Exact weighted OBS Hessian `H = X^T diag(w) X`, damped inverse `H_inv`, and upper Cholesky `U` (`U^T U = H_inv`)."""

    H: np.ndarray                         # (K, K) float32/float64 undamped weighted Gram
    U: np.ndarray                         # (K, K) float32/float64 upper-triangular: U^T U == H_inv
    diag_inv: np.ndarray                  # (K,) float64 exact diagonal of H_inv
    damp_vec: np.ndarray                  # (K,) float64 diagonal damping added to H
    sum_w: float                          # total token weight sum(w_t)
    n_tokens: int
    H_inv: Optional[np.ndarray] = None    # (K, K) float32/float64 damped inverse (optional)
    dt_ms: float = 0.0


@dataclass
class OBSSpectrumCurve:
    """Exact analytical `N(tau)` and cumulative curvature `loss(nnz)` Pareto frontier."""

    nnz_grid: np.ndarray                  # (P,) int64 surviving parameter/channel counts
    density_grid: np.ndarray              # (P,) float32 surviving fraction in [0, 1]
    tau_grid: np.ndarray                  # (P,) float64 threshold lambda at each nnz
    loss_grid: np.ndarray                 # (P,) float64 cumulative curvature loss for dropping (total - nnz)
    total_params: int
    total_energy: float                   # sum of all saliencies (loss at nnz=0)


@dataclass
class OBSPruneResult:
    """Result of vectorized OBS pruning + column compensation + exact spectrum curve."""

    W_pruned: Any                         # (M, K) or (E, M, K) pruned + compensated weight (same backend type or np/mx)
    mask: Any                             # bool mask of kept weights
    exact_pruned_loss: float              # exact ||Err||_F^2 == tr(dW H_damped dW^T)
    nnz_kept: int
    total_params: int
    density_kept: float
    loss_curve: Optional[OBSSpectrumCurve] = None
    dt_ms: float = 0.0


@dataclass
class CoupledMoEOBSResult:
    """Full single-layer coupled MoE OBS output + channel & weight `N(tau)` spectra."""

    drop_mask: np.ndarray                 # (E, C) bool (True = dropped channel)
    live_mask: np.ndarray                 # (E,) bool (True = expert has >=1 kept channel)
    W_gate: np.ndarray                    # (total_keep, D) float32
    W_up: np.ndarray                      # (total_keep, D) float32
    W_down: np.ndarray                    # (total_keep, D) float32 (stored as (total_keep, D) matching pack_bucketed_1shot)
    score_channel_obs: np.ndarray         # (E, C) float32 exact 2nd-order OBS channel score
    score_channel_energy: np.ndarray      # (E, C) float32 1st-order L2 energy score
    channel_spectrum: OBSSpectrumCurve    # exact channel-level N(tau) frontier
    gu_spectrum: Optional[OBSSpectrumCurve]
    dn_spectrum: Optional[OBSSpectrumCurve]
    rel_raw: float                        # pre-coupled relative error on calibration tokens
    rel_post: float                       # post-coupled + norm-preserving relative error
    norm_ratio: float                     # ||Y_hat||_w / ||Y_star||_w
    nnz_gu: int
    nnz_dn: int
    total_keep_ch: int
    dt_ms: float
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReanchorResult:
    """Result of closed-form ridge refit + variance/norm-preserving scaling (`norm_ratio -> 1.000`)."""

    W_down_new: np.ndarray                # (total_keep, D) float32
    dW_sh: Optional[np.ndarray]           # (F_sh, D) float32 or None
    scale_applied: Any                    # float (global) or (E_live,) float32 (per-expert)
    norm_ratio_before: float
    norm_ratio_after: float
    rel_err_before: float
    rel_err_after: float
    cos_before: float
    cos_after: float
    best_mult: float
    dt_ms: float


# =============================================================================
# 1. Sharded & Packed Pre-Quantized MoE Fast Loader (< 2s, 24 GiB RAM Safe!)
# =============================================================================

def _resolve_model_layers(model: Any) -> Any:
    """Accept `Fast` engine `e`, `LanguageModel` `e.model`, or inner model `e.model.model`."""
    if hasattr(model, "model") and hasattr(model.model, "model") and hasattr(model.model.model, "layers"):
        return model.model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise TypeError(f"Cannot resolve `.layers` from model object of type {type(model)}")


def reconstruct_live_mask_from_buckets_np(
    remaps: Sequence[np.ndarray],
    actives: Sequence[np.ndarray],
    n_experts: int = N_EXPERTS,
) -> np.ndarray:
    """Pure-CPU exact reconstruction of `(n_experts,) bool` live_mask from bucket `(remap, active)` arrays."""
    live = np.zeros(int(n_experts), dtype=bool)
    for rm, act in zip(remaps, actives):
        rm_i = np.asarray(rm, dtype=np.int64)
        act_b = np.asarray(act, dtype=bool)
        e_live = int(act_b.shape[0]) - 1
        if e_live <= 0:
            continue
        row_has_ch = act_b[:e_live].any(axis=1)
        in_bucket = rm_i < e_live
        if np.any(in_bucket):
            live[in_bucket] |= row_has_ch[rm_i[in_bucket]]
    return live


def inspect_sharded_ckpt_meta(ckpt_dir: Union[str, Path]) -> Dict[str, Any]:
    """Read and normalize `meta.json` for BOTH sharded `L00..L39.safetensors` and `hyperlab_packed_v1` ckpts."""
    ckpt_p = Path(ckpt_dir)
    meta_p = ckpt_p / "meta.json"
    if not meta_p.exists():
        raise FileNotFoundError(f"Checkpoint meta.json not found: {meta_p}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))

    is_sharded = bool(meta.get("sharded_layers", False)) or (ckpt_p / "L00.safetensors").exists()
    raw_layers = meta.get("layers", [])
    layers_by_idx: Dict[int, Dict[str, Any]] = {}
    if isinstance(raw_layers, list):
        for entry in raw_layers:
            li = int(entry["layer"])
            layers_by_idx[li] = entry
    elif isinstance(raw_layers, dict):
        for pref, entry in raw_layers.items():
            li = int(pref[1:]) if str(pref).startswith("L") else int(pref)
            layers_by_idx[li] = entry

    return dict(
        ckpt_dir=str(ckpt_p),
        format=("sharded_packed_safetensors" if is_sharded else str(meta.get("format", "unknown"))),
        is_sharded=is_sharded,
        n_layers=len(layers_by_idx),
        layers_by_idx=layers_by_idx,
        meta=meta,
    )


def _release_mlp_switch_tensors(mlp_obj: Any) -> None:
    """Free `switch_mlp` quantized tensors on a parent or previously loaded MLP to prevent 24 GiB OOM."""
    from .hyper_builder import release_parent_switch_mlp

    if hasattr(mlp_obj, "_hl_root"):
        release_parent_switch_mlp(mlp_obj)
        return
    sw = getattr(mlp_obj, "switch_mlp", None)
    if sw is None:
        return
    if hasattr(sw, "buckets"):
        sw.buckets = []
        return
    for proj in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(sw, proj, None)
        if mod is not None:
            for field_name in ("weight", "scales", "biases"):
                if hasattr(mod, field_name):
                    try:
                        setattr(mod, field_name, None)
                    except Exception:
                        pass


def load_sharded_packed_moe_fast(
    model: Any,
    ckpt_dir: Union[str, Path],
    *,
    parent_mlps: Optional[Sequence[Any]] = None,
    routed_mode: Optional[str] = None,
    top_k_live: Optional[int] = None,
    fuse_sh: bool = True,
    free_parent_switch: bool = True,
    layers_range: Optional[Sequence[int]] = None,
    clear_cache_every: int = 8,
    eval_tensors: bool = False,
    mtp_compat: bool = True,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Load sharded `L00..L39.safetensors` (or `packed_moe.safetensors`) into `PackedBucketed1Shot` + `HyperSinkMLPBlock` in `< 2s`!

    Memory-safe on 24 GiB Apple M5:
      - Releases each layer's old/parent 256-expert `switch_mlp` tensors BEFORE loading the new shard.
      - Uses MLX's zero-copy mmap `mx.load()` per shard (`~25-40 ms/layer`, `< 1.6s` for 40L!).
      - Reconstructs exact `live_mask` directly from `b{b}.remap` & `b{b}.active` when `L{l:02d}.live_r_mask`
        is omitted (as in `obs_6b_v8_reanchored` and `obs_6b_v8_coupled_clean`).
    """
    assert HAS_MLX, "load_sharded_packed_moe_fast requires MLX Metal"
    t0 = time.monotonic()
    info = inspect_sharded_ckpt_meta(ckpt_dir)
    ckpt_p = Path(ckpt_dir)
    meta = info["meta"]
    layers_by_idx = info["layers_by_idx"]
    model_layers = _resolve_model_layers(model)

    target_layers = sorted(layers_by_idx.keys()) if layers_range is None else [int(l) for l in layers_range if int(l) in layers_by_idx]

    spec_d = meta.get("spec") or {}
    default_top_k = int(top_k_live if top_k_live is not None else spec_d.get("top_k_live", meta.get("top_k_live", 8)))

    # If single-file `packed_moe.safetensors`, load mmap dict once
    shared_tensors = None
    if not info["is_sharded"]:
        packed_p = ckpt_p / "packed_moe.safetensors"
        if not packed_p.exists():
            raise FileNotFoundError(f"Expected {packed_p} or sharded L00.safetensors in {ckpt_p}")
        shared_tensors = mx.load(str(packed_p))

    n_loaded = 0
    for idx_pos, l in enumerate(target_layers):
        lmeta = layers_by_idx[l]
        pref = f"L{l:02d}"
        cur_blk = model_layers[l]
        orig_mlp = parent_mlps[l] if parent_mlps is not None else cur_blk.mlp

        # Free old switch_mlp weights BEFORE bringing the new shard online (critical on 24 GiB M5!)
        if free_parent_switch:
            if cur_blk.mlp is not orig_mlp:
                _release_mlp_switch_tensors(cur_blk.mlp)
            _release_mlp_switch_tensors(orig_mlp)

        if info["is_sharded"]:
            shard_p = ckpt_p / f"{pref}.safetensors"
            if not shard_p.exists():
                raise FileNotFoundError(f"Missing shard: {shard_p}")
            tensors = mx.load(str(shard_p))
        else:
            tensors = shared_tensors

        n_b = int(lmeta["n_buckets"])
        buckets: List[Dict[str, Any]] = []
        remaps_np: List[np.ndarray] = []
        actives_np: List[np.ndarray] = []
        for bi in range(n_b):
            bp = f"{pref}.b{bi}."
            remap = tensors[bp + "remap"].astype(mx.uint32)
            active = tensors[bp + "active"].astype(mx.bool_)
            e_live = int(active.shape[0]) - 1
            buckets.append(
                {
                    "e_live": e_live,
                    "w_pad": int(active.shape[1]),
                    "remap": remap,
                    "active": active,
                    "gu.weight": tensors[bp + "gu.weight"],
                    "gu.scales": tensors[bp + "gu.scales"],
                    "gu.biases": tensors[bp + "gu.biases"],
                    "dn.weight": tensors[bp + "dn.weight"],
                    "dn.scales": tensors[bp + "dn.scales"],
                    "dn.biases": tensors[bp + "dn.biases"],
                }
            )
            remaps_np.append(np.asarray(remap, dtype=np.int32))
            actives_np.append(np.asarray(active, dtype=bool))

        bias = tensors.get(f"{pref}.bias")
        # Construct PackedBucketed1Shot without forcing redundant weight evals when mmap-backed!
        sw_new = PackedBucketed1Shot(
            buckets,
            lmeta["gu_fmt"],
            lmeta["dn_fmt"],
            bias=bias,
            stats=lmeta.get("stats"),
            defer_eval=(not eval_tensors),
        )

        lm_key = f"{pref}.live_r_mask"
        if lm_key in tensors:
            live_mask_mx = tensors[lm_key].astype(mx.bool_)
            n_live = int(mx.sum(live_mask_mx).item())
        else:
            live_np = reconstruct_live_mask_from_buckets_np(remaps_np, actives_np, n_experts=N_EXPERTS)
            n_live = int(live_np.sum())
            live_mask_mx = mx.array(live_np, dtype=mx.bool_)

        mode_l = routed_mode
        if mode_l is None:
            mode_l = str(spec_d.get("routed_mode", meta.get("routed_mode", "nofallback" if n_live == N_EXPERTS else "sink_topk")))

        dW_sh = tensors.get(f"{pref}.dW_sh")
        W_p = tensors.get(f"{pref}.W_p")
        U_x = tensors.get(f"{pref}.U_x")
        V_x = tensors.get(f"{pref}.V_x")

        blk_h = HyperSinkMLPBlock(
            orig_mlp,
            sw_new,
            live_mask_mx,
            mode=mode_l,
            top_k_live=default_top_k,
            dW_sh=dW_sh,
            W_p=W_p,
            U_x=U_x,
            V_x=V_x,
            fuse_sh=fuse_sh,
        )
        cur_blk["mlp"] = MTPCompatMLP(blk_h) if mtp_compat else blk_h
        if info["is_sharded"]:
            del tensors
        n_loaded += 1
        if clear_cache_every > 0 and ((idx_pos + 1) % clear_cache_every == 0):
            mx.clear_cache()

    if shared_tensors is not None:
        del shared_tensors
    gc.collect()
    mx.clear_cache()

    reload_s = round(time.monotonic() - t0, 3)
    out = dict(meta)
    out["reload_s"] = reload_s
    out["n_layers_loaded"] = n_loaded
    out["active_mem_mib"] = int(mx.get_active_memory() >> 20)
    out["peak_mem_mib"] = int(mx.get_peak_memory() >> 20)
    if verbose:
        print(
            f"[fast_obs] Loaded {ckpt_p.name} ({n_loaded}L, sharded={info['is_sharded']}) "
            f"in {reload_s:.3f}s | active={out['active_mem_mib']} MiB peak={out['peak_mem_mib']} MiB",
            flush=True,
        )
    return out


def save_sharded_layer_packed_moe(
    ckpt_dir: Union[str, Path],
    layer_idx: int,
    sw_packed: PackedBucketed1Shot,
    *,
    live_mask: Optional[Any] = None,
) -> Dict[str, Any]:
    """Stream-save ONE packed layer to `L{layer_idx:02d}.safetensors` compatible with `load_sharded_packed_moe_fast`."""
    assert HAS_MLX, "save_sharded_layer_packed_moe requires MLX Metal"
    ckpt_p = Path(ckpt_dir)
    ckpt_p.mkdir(parents=True, exist_ok=True)
    pref = f"L{int(layer_idx):02d}"
    tensors: Dict[str, Any] = {}
    for bi, b in enumerate(sw_packed.buckets):
        bp = f"{pref}.b{bi}."
        for k in ("remap", "active", "gu.weight", "gu.scales", "gu.biases", "dn.weight", "dn.scales", "dn.biases"):
            tensors[bp + k] = b[k]
    if sw_packed.bias is not None:
        tensors[f"{pref}.bias"] = sw_packed.bias
    if live_mask is not None:
        tensors[f"{pref}.live_r_mask"] = live_mask.astype(mx.bool_)
    mx.save_safetensors(str(ckpt_p / f"{pref}.safetensors"), tensors)
    return dict(
        n_buckets=len(sw_packed.buckets),
        gu_fmt=dict(sw_packed.gu_fmt),
        dn_fmt=dict(sw_packed.dn_fmt),
        stats=dict(sw_packed.stats or {}),
    )


# =============================================================================
# 2. Exact Weighted OBS Hessian + 1-Chol-Rev Inverse & Upper Cholesky Factor U
# =============================================================================

def _compute_damp_vec_np(
    diag_H: np.ndarray,
    damp: float,
    damp_mode: str = "rel_diag",
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute diagonal damping vector matching SparseGPT (`rel_diag`), per-column (`rel_col`), or absolute (`abs`)."""
    d = np.maximum(np.asarray(diag_H, dtype=np.float64), 0.0)
    if damp_mode == "rel_diag":
        pos = d[d > 1e-12]
        mean_d = float(np.mean(pos)) if pos.size > 0 else 1.0
        return np.full_like(d, float(damp) * mean_d + float(eps))
    if damp_mode == "rel_col":
        pos = d[d > 1e-12]
        tau = max(float(eps), 0.20 * (float(np.median(pos)) if pos.size > 0 else 1.0))
        return float(damp) * np.maximum(d, tau) + float(eps)
    if damp_mode == "abs":
        return np.full_like(d, float(damp) + float(eps))
    raise ValueError(f"Unknown damp_mode: {damp_mode}")


def _safe_cho_solve_fp64(
    H: np.ndarray,
    rhs: np.ndarray,
    damp_vec: np.ndarray,
    *,
    max_retries: int = 6,
) -> np.ndarray:
    """Guaranteed-SPD Cholesky solve `(H + diag(damp_vec))^{-1} rhs` with automatic damping retry."""
    K = int(H.shape[0])
    H64 = 0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T)
    dv = np.asarray(damp_vec, dtype=np.float64).copy()
    mean_d = max(float(np.mean(np.maximum(np.diag(H64), 0.0))), 1e-6)
    for attempt in range(max_retries):
        G = H64.copy()
        G[np.diag_indices(K)] += dv
        try:
            return cho_solve(cho_factor(G, overwrite_a=True, check_finite=False), rhs, check_finite=False)
        except np.linalg.LinAlgError:
            dv = np.maximum(dv * 4.0, (1e-3 * mean_d) * (4.0 ** attempt))
    ev, V = np.linalg.eigh(H64 + np.diag(dv))
    ev = np.maximum(ev, 1e-6 * mean_d)
    return V @ ((V.T @ rhs) / ev[:, None])


def _safe_cho_inv_fp32(
    H: np.ndarray,
    damp_vec: np.ndarray,
    *,
    max_retries: int = 6,
) -> np.ndarray:
    """Guaranteed-SPD FP32 Cholesky inverse `(H + diag(damp_vec))^{-1}` (~25x faster than `eigh` on M5 AMX!).

    Returns `(K, K)` float32 inverse ready for direct Metal GPU `G_inv @ B` multiplication!
    """
    K = int(H.shape[0])
    H32 = 0.5 * (np.asarray(H, dtype=np.float32) + np.asarray(H, dtype=np.float32).T)
    dv = np.asarray(damp_vec, dtype=np.float32).copy()
    mean_d = max(float(np.mean(np.maximum(np.diag(H32), 0.0))), 1e-6)
    eye_k = np.eye(K, dtype=np.float32)
    for attempt in range(max_retries):
        G = H32.copy()
        G[np.diag_indices(K)] += dv
        try:
            L = cholesky(G, lower=True, overwrite_a=True, check_finite=False)
            Linv = solve_triangular(L, eye_k, lower=True, check_finite=False)
            return Linv.T @ Linv
        except np.linalg.LinAlgError:
            dv = np.maximum(dv * np.float32(4.0), np.float32((1e-3 * mean_d) * (4.0 ** attempt)))
    G64 = H32.astype(np.float64)
    G64[np.diag_indices(K)] += dv.astype(np.float64)
    ev, V = np.linalg.eigh(G64)
    ev = np.maximum(ev, 1e-6 * mean_d)
    return ((V * (1.0 / ev)[None, :]) @ V.T).astype(np.float32)


def _cholesky_rev_upper_u_fp64(
    H: np.ndarray,
    damp_vec: np.ndarray,
    *,
    max_retries: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact upper-triangular `U` satisfying `U^T U = (H + diag(damp))^{-1}` via 1-Chol-Rev!

    Mathematical identity (2.5x faster & strictly better conditioned than double-Cholesky):
      Let `J` be the reversal matrix (`H_rev = H[::-1, ::-1]`).
      1. `L_rev = cholesky(H_rev, lower=True)`   => `H = R R^T` where `R = L_rev[::-1, ::-1]` is upper triangular!
      2. `U = solve_triangular(R, I, lower=False)` => `U` is upper triangular with positive diagonal and
         `U^T U = R^{-T} R^{-1} = (R R^T)^{-1} = H^{-1}`!
    """
    K = int(H.shape[0])
    H64 = 0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T)
    dv = np.asarray(damp_vec, dtype=np.float64).copy()
    eye_k = np.eye(K, dtype=np.float64)

    for attempt in range(max_retries):
        H_d = H64.copy()
        H_d[np.diag_indices(K)] += dv
        try:
            H_rev = np.ascontiguousarray(H_d[::-1, ::-1])
            L_rev = cholesky(H_rev, lower=True, overwrite_a=True, check_finite=False)
            R = np.ascontiguousarray(L_rev[::-1, ::-1])
            U = solve_triangular(R, eye_k, lower=False, check_finite=False)
            return U, dv
        except np.linalg.LinAlgError:
            dv = np.maximum(dv * 4.0, 1e-6 * (4.0 ** attempt))
    # Final fallback: eigenvalue floor
    H_d = H64.copy()
    H_d[np.diag_indices(K)] += dv
    ev, V = np.linalg.eigh(H_d)
    ev = np.maximum(ev, 1e-8)
    H_inv = (V * (1.0 / ev)[None, :]) @ V.T
    H_inv = 0.5 * (H_inv + H_inv.T)
    U = cholesky(H_inv, lower=False, check_finite=False)
    return U, dv


def _cholesky_rev_upper_u_fp32(
    H: np.ndarray,
    damp_vec: np.ndarray,
    eye_k: np.ndarray,
) -> np.ndarray:
    """Fast FP32 1-Chol-Rev for batched `(512 x 512)` per-expert Hessians (falls back to FP64 on failure)."""
    K = int(H.shape[0])
    H32 = 0.5 * (np.asarray(H, dtype=np.float32) + np.asarray(H, dtype=np.float32).T)
    H32[np.diag_indices(K)] += damp_vec.astype(np.float32)
    try:
        H_rev = np.ascontiguousarray(H32[::-1, ::-1])
        L_rev = cholesky(H_rev, lower=True, overwrite_a=True, check_finite=False)
        R = np.ascontiguousarray(L_rev[::-1, ::-1])
        return solve_triangular(R, eye_k, lower=False, check_finite=False)
    except np.linalg.LinAlgError:
        U64, _ = _cholesky_rev_upper_u_fp64(H, damp_vec)
        return U64.astype(np.float32)


def compute_batched_U_from_H_cpu(
    H_batch: np.ndarray,                # (E, K, K) float32/float64
    *,
    damp: float = 0.01,
    damp_mode: str = "rel_diag",
    eps: float = 1e-8,
    dtype: Any = np.float32,
    max_workers: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact upper Cholesky `U` (`U^T U = H_damped^{-1}`) for all `E` experts in parallel on M5 AMX (~120 ms for 256x512x512!).

    Returns `(U_batch [E, K, K], diag_inv [E, K])`.
    """
    E, K, _ = H_batch.shape
    eye_k = np.eye(K, dtype=np.float32)
    use_fp32 = (np.dtype(dtype) == np.float32)

    def _one(e: int) -> np.ndarray:
        he = H_batch[e]
        dv = _compute_damp_vec_np(np.diag(he), damp, damp_mode=damp_mode, eps=eps)
        if use_fp32:
            return _cholesky_rev_upper_u_fp32(he, dv, eye_k)
        u64, _ = _cholesky_rev_upper_u_fp64(he, dv)
        return u64

    if max_workers > 1 and E >= 8:
        with ThreadPoolExecutor(max_workers=min(max_workers, E)) as pool:
            u_list = list(pool.map(_one, range(E)))
    else:
        u_list = [_one(e) for e in range(E)]
    U_batch = np.stack(u_list, axis=0)
    # Exact diag(H_inv)[e, j] = sum_i U[e, i, j]^2
    diag_inv = np.sum(U_batch.astype(np.float64) ** 2, axis=1)
    return U_batch, diag_inv


def _unpack_int8_g64_mlx(x_q: Any, x_s: Any, out_dtype: Any = None) -> Any:
    """Unpack Vault `int8-g64` directly on Metal GPU (4x less host->GPU bandwidth, ~3ms for 24K x 2048!)."""
    assert HAS_MLX
    dt = out_dtype if out_dtype is not None else mx.float32
    q_mx = x_q if isinstance(x_q, mx.array) else mx.array(x_q)
    s_mx = x_s if isinstance(x_s, mx.array) else mx.array(x_s)
    orig_shape = q_mx.shape
    g = q_mx.reshape(-1, 64).astype(dt) * s_mx.reshape(-1, 1).astype(dt)
    return g.reshape(orig_shape)


def compute_obs_hessian_and_inv_fast(
    X: Any,
    weights: Optional[Any] = None,
    *,
    damp: float = 0.01,
    damp_mode: str = "rel_diag",
    eps: float = 1e-8,
    normalize_by_n: bool = False,
    chunk_rows: int = 8192,
    accum_dtype: str = "float32",
    return_H_inv: bool = True,
    return_U: bool = True,
    use_gpu: bool = True,
) -> OBSHessianResult:
    """Compute exact weighted OBS Hessian `H = X^T diag(w) X`, damped `H_inv`, and upper Cholesky `U` (`U^T U = H_inv`).

    Supports:
      - `X`: `(N, K)` `np.ndarray`, `mx.array`, OR Vault `int8-g64` pair `(x_q, x_s)`!
      - `weights`: optional `(N,)` nonnegative per-token weights `w_t` (for leverage scores,
        conflict regimes, `inv_rms^2`, or routing weights `p_{t,e}^2`).
      - Exact GPU-resident chunked accumulation on Apple M5 Metal + FP64 AMX `1-Chol-Rev`!
    """
    t0 = time.perf_counter()
    is_int8_pair = isinstance(X, tuple) and len(X) == 2

    if is_int8_pair:
        N, K = int(X[0].shape[0]), int(X[0].shape[1])
    else:
        N, K = int(X.shape[0]), int(X.shape[1])

    if weights is not None:
        w_np = np.asarray(weights, dtype=np.float64).reshape(N)
        if np.any(w_np < 0):
            raise ValueError("OBS Hessian token weights must be nonnegative")
        sqrt_w_f64 = np.sqrt(w_np)
        sum_w = float(np.sum(w_np))
    else:
        sqrt_w_f64 = None
        sum_w = float(N)

    do_gpu = bool(use_gpu) and HAS_MLX

    if do_gpu:
        in_dt = mx.bfloat16 if accum_dtype == "bfloat16" else mx.float32
        H_mx = mx.zeros((K, K), dtype=mx.float32)
        sw_mx_full = mx.array(sqrt_w_f64.astype(np.float32), dtype=in_dt) if sqrt_w_f64 is not None else None
        for r0 in range(0, N, int(chunk_rows)):
            r1 = min(N, r0 + int(chunk_rows))
            if is_int8_pair:
                xc = _unpack_int8_g64_mlx(X[0][r0:r1], X[1][r0:r1], out_dtype=in_dt)
            else:
                xc = (X[r0:r1] if isinstance(X, mx.array) else mx.array(X[r0:r1])).astype(in_dt)
            if sw_mx_full is not None:
                xc = xc * sw_mx_full[r0:r1, None]
            H_mx = H_mx + (xc.T @ xc).astype(mx.float32)
            mx.eval(H_mx)
        if normalize_by_n and sum_w > 0:
            H_mx = H_mx * (1.0 / sum_w)
            mx.eval(H_mx)
        H_np = np.asarray(H_mx, dtype=np.float64)
        H_np = 0.5 * (H_np + H_np.T)
        del H_mx, sw_mx_full
    else:
        H_np = np.zeros((K, K), dtype=np.float64)
        for r0 in range(0, N, int(chunk_rows)):
            r1 = min(N, r0 + int(chunk_rows))
            if is_int8_pair:
                xc = unpack_int8_g64_np(X[0][r0:r1], X[1][r0:r1]).astype(np.float64)
            else:
                xc = np.asarray(X[r0:r1], dtype=np.float64)
            if sqrt_w_f64 is not None:
                xc = xc * sqrt_w_f64[r0:r1, None]
            H_np += xc.T @ xc
        if normalize_by_n and sum_w > 0:
            H_np /= sum_w
        H_np = 0.5 * (H_np + H_np.T)

    dv_init = _compute_damp_vec_np(np.diag(H_np), damp, damp_mode=damp_mode, eps=eps)
    U64, dv_used = _cholesky_rev_upper_u_fp64(H_np, dv_init)
    diag_inv = np.sum(U64 * U64, axis=0)

    H_inv_out: Optional[np.ndarray] = None
    if return_H_inv:
        if do_gpu:
            U_mx = mx.array(U64.astype(np.float32))
            Hi_mx = U_mx.T @ U_mx
            mx.eval(Hi_mx)
            H_inv_out = np.asarray(Hi_mx, dtype=np.float32)
            H_inv_out = 0.5 * (H_inv_out + H_inv_out.T)
            del U_mx, Hi_mx
        else:
            H_inv_out = U64.T @ U64
            H_inv_out = 0.5 * (H_inv_out + H_inv_out.T)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    out_dtype = np.float32 if do_gpu else np.float64
    return OBSHessianResult(
        H=H_np.astype(out_dtype),
        U=(U64.astype(out_dtype) if return_U else np.zeros((0, 0), dtype=out_dtype)),
        diag_inv=diag_inv,
        damp_vec=dv_used,
        sum_w=sum_w,
        n_tokens=N,
        H_inv=H_inv_out,
        dt_ms=round(dt_ms, 2),
    )


# =============================================================================
# 3. Analytical Spectrum Curve Builder (Exact Sort or Ultra-Fast Log Histogram)
# =============================================================================

def compute_obs_spectrum_curve(
    scores: Any,
    *,
    n_points: int = 64,
    exact_sort_limit: int = 2_500_000,
    n_hist_bins: int = 4096,
) -> OBSSpectrumCurve:
    """Compute exact `N(tau)` and cumulative curvature `loss(nnz)` frontier from OBS saliencies `S`.

    - For `S.size <= exact_sort_limit`: uses exact sorted cumulative sums (zero approximation!).
    - For huge MLX GPU tensors (`> 2.5M` weights): computes the 4096-bin log2 count+sum histogram
      DIRECTLY ON METAL GPU (`~15 ms` vs `~450 ms` CPU copy+sort, zero 268 MB host transfer!).
    - For huge NumPy arrays (`> 2.5M` weights): uses 4096-bin log2 histogram on CPU.
    """
    if HAS_MLX and isinstance(scores, mx.array) and int(scores.size) > int(exact_sort_limit):
        s_flat = mx.maximum(mx.nan_to_num(scores.astype(mx.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        total = int(s_flat.size)
        p = max(4, int(n_points))
        nnz_targets = np.unique(np.clip(np.round(np.linspace(0.0, 1.0, p) * total).astype(np.int64), 0, total))

        pos_mask = s_flat > 1e-30
        n_pos_mx = mx.sum(pos_mask.astype(mx.uint32))
        tot_e_mx = mx.sum(s_flat)
        mx.eval(n_pos_mx, tot_e_mx)
        n_pos = int(n_pos_mx.item())
        tot_energy = float(tot_e_mx.item())
        n_zero = total - n_pos
        if n_pos == 0:
            zf = np.zeros(len(nnz_targets), dtype=np.float64)
            return OBSSpectrumCurve(nnz_targets, (nnz_targets / float(total)).astype(np.float32), zf, zf, total, 0.0)

        s_safe = mx.where(pos_mask, s_flat, 1.0)
        log_s = mx.log2(s_safe)
        lo_mx = mx.min(mx.where(pos_mask, log_s, 1e9))
        hi_mx = mx.max(mx.where(pos_mask, log_s, -1e9))
        mx.eval(lo_mx, hi_mx)
        lo_l, hi_l = float(lo_mx.item()), float(hi_mx.item())

        nb = int(n_hist_bins)
        if hi_l <= lo_l + 1e-9:
            edges_l = np.array([lo_l, lo_l + 1.0], dtype=np.float64)
            cnts = np.array([n_pos], dtype=np.int64)
            sums = np.array([tot_energy], dtype=np.float64)
        else:
            scale = float(nb) / (hi_l - lo_l)
            bidx = mx.clip(((log_s - lo_l) * scale).astype(mx.int32), 0, nb - 1)
            # Route zeros to dummy bin `nb` so we don't allocate a compacted array!
            bidx_safe = mx.where(pos_mask, bidx, nb)
            cnt_mx = mx.zeros((nb + 1,), dtype=mx.uint32).at[bidx_safe].add(mx.array(1, dtype=mx.uint32))
            sum_mx = mx.zeros((nb + 1,), dtype=mx.float32).at[bidx_safe].add(mx.where(pos_mask, s_flat, 0.0))
            mx.eval(cnt_mx, sum_mx)
            cnts = np.asarray(cnt_mx[:nb], dtype=np.int64)
            sums = np.asarray(sum_mx[:nb], dtype=np.float64)
            edges_l = np.linspace(lo_l, hi_l, nb + 1)

        cum_cnt = np.concatenate([[0, n_zero], n_zero + np.cumsum(cnts)])
        cum_sum = np.concatenate([[0.0, 0.0], np.cumsum(sums)])
        bin_tau = np.concatenate([[0.0, 0.0], np.exp2(edges_l[1:])])
        n_drop = total - nnz_targets
        idx = np.clip(np.searchsorted(cum_cnt, n_drop, side="right") - 1, 0, len(cum_cnt) - 2)
        c0, c1 = cum_cnt[idx], cum_cnt[idx + 1]
        frac = np.where(c1 > c0, (n_drop - c0) / np.maximum(c1 - c0, 1), 0.0)
        loss_g = cum_sum[idx] + frac * (cum_sum[idx + 1] - cum_sum[idx])
        tau_g = bin_tau[idx] + frac * (bin_tau[idx + 1] - bin_tau[idx])
        loss_g = np.where(n_drop == 0, 0.0, np.where(n_drop == total, tot_energy, loss_g))
        return OBSSpectrumCurve(
            nnz_grid=nnz_targets,
            density_grid=(nnz_targets / float(total)).astype(np.float32),
            tau_grid=tau_g,
            loss_grid=loss_g,
            total_params=total,
            total_energy=tot_energy,
        )

    s_np = np.asarray(scores, dtype=np.float64).ravel()
    s_np = np.maximum(np.nan_to_num(s_np, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    total = int(s_np.size)
    tot_energy = float(np.sum(s_np))
    if total == 0:
        z = np.zeros(1, dtype=np.int64)
        zf = np.zeros(1, dtype=np.float64)
        return OBSSpectrumCurve(z, zf.astype(np.float32), zf, zf, 0, 0.0)

    # Dense + log-spaced density grid from 0.0 -> 1.0
    p = max(4, int(n_points))
    dens_lin = np.linspace(0.0, 1.0, p)
    nnz_targets = np.unique(np.clip(np.round(dens_lin * total).astype(np.int64), 0, total))

    if total <= int(exact_sort_limit):
        s_sorted = np.sort(s_np)  # ascending: smallest (pruned first) -> largest (kept last)
        csum = np.empty(total + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(s_sorted, out=csum[1:])
        n_drop = total - nnz_targets
        loss_g = csum[n_drop]
        tau_g = np.where(n_drop > 0, s_sorted[np.maximum(n_drop - 1, 0)], 0.0)
        return OBSSpectrumCurve(
            nnz_grid=nnz_targets,
            density_grid=(nnz_targets / float(total)).astype(np.float32),
            tau_grid=tau_g,
            loss_grid=loss_g,
            total_params=total,
            total_energy=tot_energy,
        )

    # Ultra-fast exact-sum log2 histogram for huge matrices (e.g. 134M weights)
    pos_mask = s_np > 1e-30
    n_zero = total - int(np.count_nonzero(pos_mask))
    if n_zero == total:
        return OBSSpectrumCurve(
            nnz_grid=nnz_targets,
            density_grid=(nnz_targets / float(total)).astype(np.float32),
            tau_grid=np.zeros(len(nnz_targets), dtype=np.float64),
            loss_grid=np.zeros(len(nnz_targets), dtype=np.float64),
            total_params=total,
            total_energy=0.0,
        )

    s_pos = s_np[pos_mask]
    log_s = np.log2(s_pos)
    lo_l = float(np.min(log_s))
    hi_l = float(np.max(log_s))
    if hi_l <= lo_l + 1e-9:
        edges_l = np.array([lo_l, lo_l + 1.0], dtype=np.float64)
        cnts = np.array([len(s_pos)], dtype=np.int64)
        sums = np.array([float(np.sum(s_pos))], dtype=np.float64)
    else:
        nb = int(n_hist_bins)
        scale = nb / (hi_l - lo_l)
        bidx = np.clip(((log_s - lo_l) * scale).astype(np.int32), 0, nb - 1)
        cnts = np.bincount(bidx, minlength=nb).astype(np.int64)
        sums = np.bincount(bidx, weights=s_pos, minlength=nb).astype(np.float64)
        edges_l = np.linspace(lo_l, hi_l, nb + 1)

    # Prepend exact zero bucket
    cum_cnt = np.concatenate([[0, n_zero], n_zero + np.cumsum(cnts)])
    cum_sum = np.concatenate([[0.0, 0.0], np.cumsum(sums)])
    bin_tau = np.concatenate([[0.0, 0.0], np.exp2(edges_l[1:])])

    n_drop = total - nnz_targets
    # Linear interpolation inside the straddling histogram bin
    idx = np.clip(np.searchsorted(cum_cnt, n_drop, side="right") - 1, 0, len(cum_cnt) - 2)
    c0 = cum_cnt[idx]
    c1 = cum_cnt[idx + 1]
    frac = np.where(c1 > c0, (n_drop - c0) / np.maximum(c1 - c0, 1), 0.0)
    loss_g = cum_sum[idx] + frac * (cum_sum[idx + 1] - cum_sum[idx])
    tau_g = bin_tau[idx] + frac * (bin_tau[idx + 1] - bin_tau[idx])
    loss_g = np.where(n_drop == 0, 0.0, np.where(n_drop == total, tot_energy, loss_g))
    return OBSSpectrumCurve(
        nnz_grid=nnz_targets,
        density_grid=(nnz_targets / float(total)).astype(np.float32),
        tau_grid=tau_g,
        loss_grid=loss_g,
        total_params=total,
        total_energy=tot_energy,
    )


# =============================================================================
# 4. Zero-Python-Loop Vectorized OBS Pruner (Custom Metal Kernel + Pure-CPU Ref!)
# =============================================================================

_METAL_OBS_BLOCK_KERNEL = None
_METAL_OBS_BATCHED_KERNEL = None


def _get_metal_obs_block_kernel() -> Any:
    """JIT-compile the register-resident intra-block OBS triangular compensation Metal kernel (B <= 64)."""
    global _METAL_OBS_BLOCK_KERNEL
    if _METAL_OBS_BLOCK_KERNEL is not None:
        return _METAL_OBS_BLOCK_KERNEL
    assert HAS_MLX
    source = r"""
        uint r = thread_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint tgs = threads_per_threadgroup.x;
        uint M = shape_info[0];
        uint B = shape_info[1];
        uint use_mask = shape_info[2];
        float tau = tau_buf[0];

        threadgroup float U_sh[4096];
        uint u_tot = B * B;
        for (uint idx = tid; idx < u_tot; idx += tgs) {
            U_sh[idx] = U_in[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r >= M) {
            return;
        }

        float w[64];
        uint base = r * B;
        for (uint j = 0; j < B; ++j) {
            w[j] = W_in[base + j];
        }

        float row_loss = 0.0f;
        uint row_nnz = 0;
        for (uint j = 0; j < B; ++j) {
            float wj = w[j];
            float d = U_sh[j * B + j];
            float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            float e_sc = wj * inv_d;
            bool keep;
            if (use_mask != 0) {
                keep = (mask_in[base + j] != 0);
            } else {
                keep = ((e_sc * e_sc) >= tau);
            }
            if (keep) {
                W_out[base + j] = wj;
                Err_out[base + j] = 0.0f;
                Mask_out[base + j] = 1;
                row_nnz += 1;
            } else {
                W_out[base + j] = 0.0f;
                Err_out[base + j] = e_sc;
                Mask_out[base + j] = 0;
                row_loss += e_sc * e_sc;
                uint u_row = j * B;
                for (uint k = j + 1; k < B; ++k) {
                    w[k] -= e_sc * U_sh[u_row + k];
                }
            }
        }
        Loss_out[r] = row_loss;
        Nnz_out[r] = row_nnz;
    """
    _METAL_OBS_BLOCK_KERNEL = mx.fast.metal_kernel(
        name="fast_obs_block_tri64",
        input_names=["W_in", "U_in", "mask_in", "tau_buf", "shape_info"],
        output_names=["W_out", "Err_out", "Mask_out", "Loss_out", "Nnz_out"],
        source=source,
    )
    return _METAL_OBS_BLOCK_KERNEL


def _get_metal_obs_batched_kernel() -> Any:
    """JIT-compile 3D batched `(E, M, B)` intra-block OBS kernel (prunes ALL 256 experts in 1 dispatch!)."""
    global _METAL_OBS_BATCHED_KERNEL
    if _METAL_OBS_BATCHED_KERNEL is not None:
        return _METAL_OBS_BATCHED_KERNEL
    assert HAS_MLX
    source = r"""
        uint r = thread_position_in_grid.x;
        uint e = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint tgs = threads_per_threadgroup.x;
        uint E = shape_info[0];
        uint M = shape_info[1];
        uint B = shape_info[2];
        uint use_mask = shape_info[3];
        if (e >= E) {
            return;
        }
        float tau = tau_buf[e];

        threadgroup float U_sh[4096];
        uint u_tot = B * B;
        uint u_base = e * u_tot;
        for (uint idx = tid; idx < u_tot; idx += tgs) {
            U_sh[idx] = U_in[u_base + idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r >= M) {
            return;
        }

        float w[64];
        uint base = (e * M + r) * B;
        for (uint j = 0; j < B; ++j) {
            w[j] = W_in[base + j];
        }

        float row_loss = 0.0f;
        uint row_nnz = 0;
        for (uint j = 0; j < B; ++j) {
            float wj = w[j];
            float d = U_sh[j * B + j];
            float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            float e_sc = wj * inv_d;
            bool keep;
            if (use_mask != 0) {
                keep = (mask_in[base + j] != 0);
            } else {
                keep = ((e_sc * e_sc) >= tau);
            }
            if (keep) {
                W_out[base + j] = wj;
                Err_out[base + j] = 0.0f;
                Mask_out[base + j] = 1;
                row_nnz += 1;
            } else {
                W_out[base + j] = 0.0f;
                Err_out[base + j] = e_sc;
                Mask_out[base + j] = 0;
                row_loss += e_sc * e_sc;
                uint u_row = j * B;
                for (uint k = j + 1; k < B; ++k) {
                    w[k] -= e_sc * U_sh[u_row + k];
                }
            }
        }
        Loss_out[e * M + r] = row_loss;
        Nnz_out[e * M + r] = row_nnz;
    """
    _METAL_OBS_BATCHED_KERNEL = mx.fast.metal_kernel(
        name="fast_obs_batched_tri64",
        input_names=["W_in", "U_in", "mask_in", "tau_buf", "shape_info"],
        output_names=["W_out", "Err_out", "Mask_out", "Loss_out", "Nnz_out"],
        source=source,
    )
    return _METAL_OBS_BATCHED_KERNEL


def _extract_upper_U_and_diag_inv(
    H_inv_or_U: Any,
    *,
    is_upper_chol: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Accept `OBSHessianResult`, upper Cholesky `U`, OR symmetric `H_inv`, returning `(U, diag_inv)`."""
    if isinstance(H_inv_or_U, OBSHessianResult):
        return np.asarray(H_inv_or_U.U, dtype=np.float64), np.asarray(H_inv_or_U.diag_inv, dtype=np.float64)
    arr = np.asarray(H_inv_or_U, dtype=np.float64)
    if is_upper_chol:
        U = arr
        diag_inv = np.sum(U * U, axis=0)
        return U, diag_inv
    # Check if already upper-triangular (lower triangle below diag is identically 0)
    if arr.ndim == 2 and np.allclose(np.tril(arr, k=-1), 0.0, atol=1e-12):
        # Could be diagonal H_inv! Check if diagonal: if diagonal, sqrt(diag) is U!
        if np.allclose(np.triu(arr, k=1), 0.0, atol=1e-12):
            d = np.maximum(np.diag(arr), 1e-18)
            return np.diag(np.sqrt(d)), d
        # Strictly non-diagonal upper triangular => caller passed U directly
        return arr, np.sum(arr * arr, axis=0)
    # Symmetric H_inv -> compute upper Cholesky U such that U^T U = H_inv
    H_sym = 0.5 * (arr + arr.T)
    K = H_sym.shape[0]
    try:
        U = cholesky(H_sym, lower=False, check_finite=False)
    except np.linalg.LinAlgError:
        ev, V = np.linalg.eigh(H_sym)
        ev = np.maximum(ev, 1e-12)
        H_psd = (V * ev[None, :]) @ V.T
        U = cholesky(0.5 * (H_psd + H_psd.T), lower=False, check_finite=False)
    return U, np.sum(U * U, axis=0)


def _select_block_mask_np(
    W_blk: np.ndarray,          # (M, B) float64
    u_diag: np.ndarray,         # (B,) float64
    *,
    target_density: Optional[float] = None,
    nm_pattern: Optional[Tuple[int, int]] = None,
    per_row: bool = False,
) -> np.ndarray:
    """Compute SparseGPT binary keep mask `(M, B)` bool from block OBS saliency `(W / diag(U))^2`."""
    M, B = W_blk.shape
    inv_d = np.where(u_diag > 1e-12, 1.0 / np.maximum(u_diag, 1e-12), 0.0)
    scores = (W_blk * inv_d[None, :]) ** 2

    if nm_pattern is not None:
        n_keep, m_grp = int(nm_pattern[0]), int(nm_pattern[1])
        assert B % m_grp == 0, f"Block width {B} must be divisible by M={m_grp}"
        sc_g = scores.reshape(M, B // m_grp, m_grp)
        mask_g = np.zeros_like(sc_g, dtype=bool)
        if n_keep >= m_grp:
            mask_g[:] = True
        elif n_keep > 0:
            part = np.argpartition(sc_g, m_grp - n_keep, axis=-1)[..., -n_keep:]
            np.put_along_axis(mask_g, part, True, axis=-1)
        return mask_g.reshape(M, B)

    assert target_density is not None
    dens = float(np.clip(target_density, 0.0, 1.0))
    if dens >= 1.0:
        return np.ones((M, B), dtype=bool)
    if dens <= 0.0:
        return np.zeros((M, B), dtype=bool)

    if per_row:
        k_keep = int(np.clip(round(dens * B), 0, B))
        mask = np.zeros((M, B), dtype=bool)
        if k_keep == B:
            mask[:] = True
        elif k_keep > 0:
            part = np.argpartition(scores, B - k_keep, axis=1)[:, -k_keep:]
            np.put_along_axis(mask, part, True, axis=1)
        return mask

    # Global within block
    tot = M * B
    k_keep = int(np.clip(round(dens * tot), 0, tot))
    flat = scores.ravel()
    mask_flat = np.zeros(tot, dtype=bool)
    if k_keep == tot:
        mask_flat[:] = True
    elif k_keep > 0:
        part = np.argpartition(flat, tot - k_keep)[-k_keep:]
        mask_flat[part] = True
    return mask_flat.reshape(M, B)


def _obs_prune_matrix_cpu_impl(
    W_np: np.ndarray,                 # (M, K) float64
    U_np: np.ndarray,                 # (K, K) float64 upper-triangular
    *,
    threshold_lambda: Optional[float] = None,
    target_density: Optional[float] = None,
    fixed_mask: Optional[np.ndarray] = None,
    nm_pattern: Optional[Tuple[int, int]] = None,
    block_size: int = 128,
    per_row: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact pure-CPU FP64 blockwise OBS pruner + closed-form column compensation."""
    M, K = W_np.shape
    W = W_np.astype(np.float64, copy=True)
    Q = np.zeros_like(W)
    mask_out = np.zeros((M, K), dtype=bool)
    total_loss = 0.0
    B_blk = max(1, int(block_size))

    for i1 in range(0, K, B_blk):
        i2 = min(K, i1 + B_blk)
        cnt = i2 - i1
        W1 = W[:, i1:i2].copy()
        U1 = U_np[i1:i2, i1:i2]
        Q1 = np.zeros_like(W1)
        Err1 = np.zeros_like(W1)

        use_dynamic_tau = (fixed_mask is None) and (threshold_lambda is not None) and (target_density is None) and (nm_pattern is None)
        if not use_dynamic_tau:
            if fixed_mask is not None:
                m_blk = fixed_mask[:, i1:i2]
            else:
                m_blk = _select_block_mask_np(
                    W1, np.diag(U1), target_density=target_density, nm_pattern=nm_pattern, per_row=per_row
                )
        else:
            m_blk = np.zeros((M, cnt), dtype=bool)

        for j in range(cnt):
            w_j = W1[:, j]
            d = float(U1[j, j])
            inv_d = (1.0 / d) if d > 1e-12 else 0.0
            e_sc = w_j * inv_d
            if use_dynamic_tau:
                keep_j = (e_sc * e_sc) >= float(threshold_lambda)
                m_blk[:, j] = keep_j
            else:
                keep_j = m_blk[:, j]
            q_j = np.where(keep_j, w_j, 0.0)
            err_j = np.where(keep_j, 0.0, e_sc)
            Q1[:, j] = q_j
            Err1[:, j] = err_j
            total_loss += float(np.dot(err_j, err_j))
            if j + 1 < cnt:
                W1[:, j + 1 :] -= err_j[:, None] * U1[j, j + 1 :][None, :]

        Q[:, i1:i2] = Q1
        mask_out[:, i1:i2] = m_blk
        if i2 < K:
            W[:, i2:] -= Err1 @ U_np[i1:i2, i2:]

    return Q, mask_out, total_loss


_METAL_GLOBAL_LOGHIST_KERNEL = None


def _get_metal_global_loghist_kernel() -> Any:
    """Threadgroup-SRAM 1024-bin log2 histogram kernel (zero global atomic contention, ~1.5ms for 16.8M floats!)."""
    global _METAL_GLOBAL_LOGHIST_KERNEL
    if _METAL_GLOBAL_LOGHIST_KERNEL is not None:
        return _METAL_GLOBAL_LOGHIST_KERNEL
    assert HAS_MLX
    source = r"""
        uint tid = thread_position_in_threadgroup.x;
        uint tgs = threads_per_threadgroup.x;
        uint gid = threadgroup_position_in_grid.x;
        uint n_groups = threadgroups_per_grid.x;
        uint N = shape_info[0];
        uint NB = 1024u;
        float lo = lo_hi[0];
        float hi = lo_hi[1];
        float inv_span = (hi > lo + 1e-6f) ? (float(NB) / (hi - lo)) : 0.0f;

        threadgroup atomic_uint sh[1024];
        for (uint b = tid; b < NB; b += tgs) {
            atomic_store_explicit(&sh[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint stride = n_groups * tgs;
        for (uint idx = gid * tgs + tid; idx < N; idx += stride) {
            float v = s_in[idx];
            uint bin = 0u;
            if (v > 1e-30f && inv_span > 0.0f) {
                float lg = metal::log2(v);
                int bi = int((lg - lo) * inv_span);
                bin = uint(clamp(bi, 0, int(NB - 1)));
            }
            atomic_fetch_add_explicit(&sh[bin], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < NB; b += tgs) {
            uint c = atomic_load_explicit(&sh[b], memory_order_relaxed);
            if (c > 0u) {
                atomic_fetch_add_explicit((device atomic_uint*)(hist_out + b), c, memory_order_relaxed);
            }
        }
    """
    _METAL_GLOBAL_LOGHIST_KERNEL = mx.fast.metal_kernel(
        name="fast_obs_global_loghist1024",
        input_names=["s_in", "lo_hi", "shape_info"],
        output_names=["hist_out"],
        source=source,
    )
    return _METAL_GLOBAL_LOGHIST_KERNEL


def _obs_prune_matrix_mlx_impl(
    W_mx: Any,                        # (M, K) mx.array float32
    U_mx: Any,                        # (K, K) mx.array float32 upper-triangular
    *,
    threshold_lambda: Optional[float] = None,
    target_density: Optional[float] = None,
    fixed_mask_mx: Optional[Any] = None,
    nm_pattern: Optional[Tuple[int, int]] = None,
    block_size: int = 128,
    per_row: bool = False,
) -> Tuple[Any, Any, float, int]:
    """Zero-Python-inner-loop Apple M5 Metal OBS pruner using `fast_obs_block_tri64` + BLAS-3 GEMMs!"""
    assert HAS_MLX
    kernel = _get_metal_obs_block_kernel()
    M, K = int(W_mx.shape[0]), int(W_mx.shape[1])
    W_rem = W_mx.astype(mx.float32)  # shrinks each block: K -> K-B -> K-2B -> ... (ZERO prefix copies!)
    B_blk = max(1, int(block_size))
    B_sub = 64

    use_dynamic_tau = (fixed_mask_mx is None) and (threshold_lambda is not None) and (target_density is None) and (nm_pattern is None)
    tau_arr = mx.array([float(threshold_lambda or 0.0)], dtype=mx.float32)
    tgs = 128
    grid_x = ((M + tgs - 1) // tgs) * tgs

    q_parts: List[Any] = []
    m_parts: List[Any] = []
    loss_acc = mx.array(0.0, dtype=mx.float32)
    nnz_acc = mx.array(0, dtype=mx.uint32)

    for i1 in range(0, K, B_blk):
        i2 = min(K, i1 + B_blk)
        cnt_blk = i2 - i1
        W_blk = W_rem[:, :cnt_blk]
        U_blk = U_mx[i1:i2, i1:i2]

        # Build block mask once if using SparseGPT block-mask or N:M mode
        if use_dynamic_tau:
            m_blk_u8 = None
        elif fixed_mask_mx is not None:
            m_blk_u8 = fixed_mask_mx[:, i1:i2].astype(mx.uint8)
        else:
            # Select mask from block OBS saliencies on GPU (or tiny fast topk!)
            u_diag = mx.diag(U_blk)
            inv_d = mx.where(u_diag > 1e-12, 1.0 / mx.maximum(u_diag, 1e-12), 0.0)
            sc = (W_blk * inv_d[None, :]) ** 2
            cnt = cnt_blk
            if nm_pattern is not None:
                n_keep, m_grp = int(nm_pattern[0]), int(nm_pattern[1])
                assert cnt % m_grp == 0
                sc_g = sc.reshape(M, cnt // m_grp, m_grp)
                if n_keep >= m_grp:
                    m_blk_u8 = mx.ones((M, cnt), dtype=mx.uint8)
                elif n_keep <= 0:
                    m_blk_u8 = mx.zeros((M, cnt), dtype=mx.uint8)
                else:
                    part_v = mx.partition(sc_g, kth=m_grp - n_keep, axis=-1)[..., m_grp - n_keep : m_grp - n_keep + 1]
                    m_blk_u8 = (sc_g >= part_v).astype(mx.uint8).reshape(M, cnt)
            else:
                dens = float(np.clip(target_density, 0.0, 1.0))
                if dens >= 1.0:
                    m_blk_u8 = mx.ones((M, cnt), dtype=mx.uint8)
                elif dens <= 0.0:
                    m_blk_u8 = mx.zeros((M, cnt), dtype=mx.uint8)
                elif per_row:
                    k_keep = int(np.clip(round(dens * cnt), 0, cnt))
                    if k_keep == cnt:
                        m_blk_u8 = mx.ones((M, cnt), dtype=mx.uint8)
                    elif k_keep == 0:
                        m_blk_u8 = mx.zeros((M, cnt), dtype=mx.uint8)
                    else:
                        kth = cnt - k_keep
                        thr = mx.partition(sc, kth=kth, axis=1)[:, kth : kth + 1]
                        m_blk_u8 = (sc >= thr).astype(mx.uint8)
                else:
                    tot = M * cnt
                    k_keep = int(np.clip(round(dens * tot), 0, tot))
                    if k_keep == tot:
                        m_blk_u8 = mx.ones((M, cnt), dtype=mx.uint8)
                    elif k_keep == 0:
                        m_blk_u8 = mx.zeros((M, cnt), dtype=mx.uint8)
                    else:
                        kth = tot - k_keep
                        # Fast threadgroup-SRAM 1024-bin GPU log2 quantile for huge blocks (>2M elems, ~1.5ms!)
                        if tot > 2_000_000:
                            s_flat = mx.contiguous(sc.reshape(-1))
                            pos_m = s_flat > 1e-30
                            log_s = mx.log2(mx.where(pos_m, s_flat, 1.0))
                            lo_mx = mx.min(mx.where(pos_m, log_s, 1e9))
                            hi_mx = mx.max(mx.where(pos_m, log_s, -1e9))
                            lo_hi = mx.stack([lo_mx, hi_mx]).astype(mx.float32)
                            hker = _get_metal_global_loghist_kernel()
                            sh_i = mx.array([tot], dtype=mx.uint32)
                            (cnt_mx,) = hker(
                                inputs=[s_flat, lo_hi, sh_i],
                                grid=(256 * 256, 1, 1),
                                threadgroup=(256, 1, 1),
                                output_shapes=[(1024,)],
                                output_dtypes=[mx.uint32],
                                init_value=0,
                            )
                            mx.eval(cnt_mx, lo_hi)
                            cnts_np = np.asarray(cnt_mx, dtype=np.int64)
                            lh_np = np.asarray(lo_hi, dtype=np.float64)
                            lo_v, hi_v = float(lh_np[0]), float(lh_np[1])
                            cs = np.cumsum(cnts_np)
                            bi = int(np.clip(np.searchsorted(cs, kth, side="right"), 0, 1023))
                            prev_c = int(cs[bi - 1]) if bi > 0 else 0
                            frac = float(np.clip((kth - prev_c) / max(int(cnts_np[bi]), 1), 0.0, 1.0))
                            thr_val = float(2.0 ** (lo_v + (bi + frac) * ((hi_v - lo_v) / 1024.0))) if hi_v > lo_v + 1e-6 else 0.0
                            m_blk_u8 = (sc >= np.float32(thr_val)).astype(mx.uint8)
                        else:
                            flat = sc.reshape(-1)
                            thr = mx.partition(flat, kth=kth)[kth]
                            m_blk_u8 = (sc >= thr).astype(mx.uint8)

        # Execute the block via exact <=64-col register-resident Metal subblocks!
        err_sub_list: List[Any] = []
        W_rem_blk = W_blk
        for s0 in range(0, cnt_blk, B_sub):
            s1 = min(cnt_blk, s0 + B_sub)
            bs = s1 - s0
            W_s = mx.contiguous(W_rem_blk[:, :bs])
            U_s = mx.contiguous(U_blk[s0:s1, s0:s1])
            if use_dynamic_tau:
                m_in = mx.zeros((1,), dtype=mx.uint8)
                use_m = 0
            else:
                m_in = mx.contiguous(m_blk_u8[:, s0:s1])
                use_m = 1
            shape_info = mx.array([M, bs, use_m], dtype=mx.uint32)
            Q_s, Err_s, M_s, L_s, N_s = kernel(
                inputs=[W_s, U_s, m_in, tau_arr, shape_info],
                grid=(grid_x, 1, 1),
                threadgroup=(tgs, 1, 1),
                output_shapes=[(M, bs), (M, bs), (M, bs), (M,), (M,)],
                output_dtypes=[mx.float32, mx.float32, mx.uint8, mx.float32, mx.uint32],
            )
            q_parts.append(Q_s)
            m_parts.append(M_s.astype(mx.bool_))
            err_sub_list.append(Err_s)
            loss_acc = loss_acc + mx.sum(L_s)
            nnz_acc = nnz_acc + mx.sum(N_s)
            if s1 < cnt_blk:
                W_rem_blk = W_rem_blk[:, bs:] - (Err_s @ U_blk[s0:s1, s1:cnt_blk])

        Err_blk = err_sub_list[0] if len(err_sub_list) == 1 else mx.concatenate(err_sub_list, axis=1)
        if i2 < K:
            # Single BLAS-3 GEMM updates ONLY the shrinking tail (zero dead prefix copy!)
            if M * (K - i2) > 4_000_000:
                W_rem = W_rem[:, cnt_blk:] - (Err_blk.astype(mx.bfloat16) @ U_mx[i1:i2, i2:].astype(mx.bfloat16)).astype(mx.float32)
            else:
                W_rem = W_rem[:, cnt_blk:] - (Err_blk @ U_mx[i1:i2, i2:])
            mx.eval(loss_acc, nnz_acc, W_rem)
        else:
            mx.eval(loss_acc, nnz_acc)

    Q_full = mx.concatenate(q_parts, axis=1)
    M_full = mx.concatenate(m_parts, axis=1)
    mx.eval(Q_full, M_full, loss_acc, nnz_acc)
    return Q_full, M_full, float(loss_acc.item()), int(nnz_acc.item())


def obs_prune_matrix_fast(
    W: Any,
    H_inv: Any,
    *,
    threshold_lambda: Optional[float] = None,
    target_density: Optional[float] = None,
    block_size: int = 128,
    is_upper_chol: bool = False,
    mask_mode: str = "auto",               # "auto" | "dynamic" | "block" | "static_global"
    fixed_mask: Optional[Any] = None,
    nm_pattern: Optional[Tuple[int, int]] = None,
    per_row: bool = False,
    return_loss_curve: bool = True,
    curve_points: int = 64,
    use_gpu: bool = True,
    return_numpy: bool = True,
) -> OBSPruneResult:
    """Vectorized SparseGPT / exact sequential OBS pruning + closed-form column compensation + `loss(nnz)` curve!

    Parameters
    ----------
    W : (M, K) array
        Weight matrix where output is `Y = X W^T` (`K` = input dim matching `H_inv`).
    H_inv : (K, K) array | OBSHessianResult
        Inverse Hessian `H^{-1}`, upper Cholesky `U` (`U^T U = H^{-1}`), or `OBSHessianResult`.
    threshold_lambda : float, optional
        Lagrangian OBS threshold `tau`: prunes entries with `(w_upd / U_jj)^2 < tau`.
    target_density : float, optional
        Target surviving density in `(0, 1]` (e.g. `0.50` = 50% sparsity).
    block_size : int
        Outer lazy-GEMM block size (default `128`; executed internally via exact `<=64` Metal subblocks!).
    mask_mode : str
        - `"auto"`: `"dynamic"` when `threshold_lambda` is given, `"block"` when `target_density` is given.
        - `"static_global"`: builds ONE global mask across all `(M, K)` by exact OBS saliency `W^2 / diag(H^{-1})`,
          then runs exact sequential OBS compensation on that mask!
    """
    t0 = time.perf_counter()
    U_np, diag_inv = _extract_upper_U_and_diag_inv(H_inv, is_upper_chol=is_upper_chol)
    do_gpu = bool(use_gpu) and HAS_MLX

    W_is_mx = HAS_MLX and isinstance(W, mx.array)
    M, K = int(W.shape[0]), int(W.shape[1])
    assert U_np.shape == (K, K), f"Shape mismatch: W={W.shape}, U={U_np.shape}"

    # Compute exact initial OBS saliency matrix `S = W^2 / diag(H^{-1})` for spectrum curve & static_global mode
    mode = mask_mode
    if mode == "auto":
        if fixed_mask is not None:
            mode = "fixed"
        elif threshold_lambda is not None and target_density is None and nm_pattern is None:
            mode = "dynamic"
        else:
            mode = "block"

    loss_curve: Optional[OBSSpectrumCurve] = None
    eff_fixed_mask_np = np.asarray(fixed_mask, dtype=bool) if fixed_mask is not None else None

    if return_loss_curve or mode == "static_global":
        inv_diag = np.where(diag_inv > 1e-18, 1.0 / np.maximum(diag_inv, 1e-18), 0.0)
        if do_gpu:
            W_m = W.astype(mx.float32) if W_is_mx else mx.array(np.asarray(W, dtype=np.float32))
            sc_mx = (W_m * W_m) * mx.array(inv_diag.astype(np.float32))[None, :]
            if return_loss_curve:
                loss_curve = compute_obs_spectrum_curve(sc_mx, n_points=curve_points)
            if mode == "static_global" and eff_fixed_mask_np is None:
                mx.eval(sc_mx)
                sc_np = np.asarray(sc_mx, dtype=np.float32)
            else:
                sc_np = None
            del sc_mx
        else:
            W64 = np.asarray(W, dtype=np.float64)
            sc_np = (W64 * W64) * inv_diag[None, :]
            if return_loss_curve:
                loss_curve = compute_obs_spectrum_curve(sc_np, n_points=curve_points)

        if mode == "static_global" and eff_fixed_mask_np is None and sc_np is not None:
            if threshold_lambda is not None:
                eff_fixed_mask_np = sc_np >= float(threshold_lambda)
            elif target_density is not None:
                dens = float(np.clip(target_density, 0.0, 1.0))
                tot = M * K
                k_keep = int(np.clip(round(dens * tot), 0, tot))
                m_flat = np.zeros(tot, dtype=bool)
                if k_keep == tot:
                    m_flat[:] = True
                elif k_keep > 0:
                    flat = sc_np.ravel()
                    part = np.argpartition(flat, tot - k_keep)[-k_keep:]
                    m_flat[part] = True
                eff_fixed_mask_np = m_flat.reshape(M, K)
        del sc_np

    # No-op pass if neither threshold nor density < 1 nor mask nor N:M is requested (spectrum-only mode!)
    if (
        eff_fixed_mask_np is None
        and nm_pattern is None
        and threshold_lambda is None
        and (target_density is None or float(target_density) >= 1.0)
    ):
        W_out = np.asarray(W, dtype=np.float32) if return_numpy else W
        m_out = np.ones((M, K), dtype=bool) if return_numpy else mx.ones((M, K), dtype=mx.bool_)
        return OBSPruneResult(
            W_pruned=W_out,
            mask=m_out,
            exact_pruned_loss=0.0,
            nnz_kept=M * K,
            total_params=M * K,
            density_kept=1.0,
            loss_curve=loss_curve,
            dt_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    if do_gpu:
        W_mx = W.astype(mx.float32) if W_is_mx else mx.array(np.asarray(W, dtype=np.float32))
        U_mx = mx.array(U_np.astype(np.float32))
        fm_mx = mx.array(eff_fixed_mask_np, dtype=mx.bool_) if eff_fixed_mask_np is not None else None
        Q_mx, M_mx, ex_loss, nnz_kept = _obs_prune_matrix_mlx_impl(
            W_mx,
            U_mx,
            threshold_lambda=(threshold_lambda if mode == "dynamic" else None),
            target_density=(target_density if mode == "block" else None),
            fixed_mask_mx=fm_mx,
            nm_pattern=nm_pattern,
            block_size=block_size,
            per_row=per_row,
        )
        W_out = np.asarray(Q_mx, dtype=np.float32) if return_numpy else Q_mx
        m_out = np.asarray(M_mx, dtype=bool) if return_numpy else M_mx
    else:
        W64 = np.asarray(W, dtype=np.float64)
        Q64, M_np, ex_loss = _obs_prune_matrix_cpu_impl(
            W64,
            U_np,
            threshold_lambda=(threshold_lambda if mode == "dynamic" else None),
            target_density=(target_density if mode == "block" else None),
            fixed_mask=eff_fixed_mask_np,
            nm_pattern=nm_pattern,
            block_size=block_size,
            per_row=per_row,
        )
        nnz_kept = int(np.count_nonzero(M_np))
        W_out = Q64
        m_out = M_np

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return OBSPruneResult(
        W_pruned=W_out,
        mask=m_out,
        exact_pruned_loss=float(ex_loss),
        nnz_kept=int(nnz_kept),
        total_params=M * K,
        density_kept=float(nnz_kept) / max(M * K, 1),
        loss_curve=loss_curve,
        dt_ms=round(dt_ms, 2),
    )


def obs_prune_batched_fast(
    W_batch: Any,                           # (E, M, K)
    U_batch: Any,                           # (E, K, K) upper-triangular Cholesky factors
    *,
    threshold_lambda: Optional[Union[float, np.ndarray]] = None,
    target_density: Optional[float] = None,
    block_size: int = 64,
    use_gpu: bool = True,
    return_numpy: bool = True,
) -> Tuple[Any, Any, float, int]:
    """Batched 3D OBS across ALL `E` experts in parallel (e.g. 256 x 2048 x 512 `down_proj` in ~40 ms on M5 Metal!).

    Returns `(W_pruned [E, M, K], mask [E, M, K], exact_loss, nnz_kept)`.
    """
    E, M, K = int(W_batch.shape[0]), int(W_batch.shape[1]), int(W_batch.shape[2])
    do_gpu = bool(use_gpu) and HAS_MLX

    if not do_gpu:
        W_np = np.asarray(W_batch, dtype=np.float64)
        U_np = np.asarray(U_batch, dtype=np.float64)
        Q_list, M_list = [], []
        tot_loss = 0.0
        for e in range(E):
            tau_e = (
                float(threshold_lambda[e])
                if (threshold_lambda is not None and np.ndim(threshold_lambda) > 0)
                else (float(threshold_lambda) if threshold_lambda is not None else None)
            )
            q_e, m_e, l_e = _obs_prune_matrix_cpu_impl(
                W_np[e], U_np[e], threshold_lambda=tau_e, target_density=target_density, block_size=block_size
            )
            Q_list.append(q_e)
            M_list.append(m_e)
            tot_loss += l_e
        Q_all = np.stack(Q_list, axis=0)
        M_all = np.stack(M_list, axis=0)
        return Q_all, M_all, tot_loss, int(np.count_nonzero(M_all))

    kernel = _get_metal_obs_batched_kernel()
    W_rem = W_batch.astype(mx.float32) if isinstance(W_batch, mx.array) else mx.array(np.asarray(W_batch, dtype=np.float32))
    U_mx = U_batch.astype(mx.float32) if isinstance(U_batch, mx.array) else mx.array(np.asarray(U_batch, dtype=np.float32))

    use_dynamic_tau = (threshold_lambda is not None) and (target_density is None)
    if threshold_lambda is None:
        tau_vec = mx.zeros((E,), dtype=mx.float32)
    elif np.ndim(threshold_lambda) == 0:
        tau_vec = mx.full((E,), float(threshold_lambda), dtype=mx.float32)
    else:
        tau_vec = mx.array(np.asarray(threshold_lambda, dtype=np.float32).reshape(E))

    B_sub = min(64, max(1, int(block_size)))
    tgs = 128
    grid_x = ((M + tgs - 1) // tgs) * tgs

    q_parts, m_parts = [], []
    loss_acc = mx.array(0.0, dtype=mx.float32)
    nnz_acc = mx.array(0, dtype=mx.uint32)

    for i1 in range(0, K, B_sub):
        i2 = min(K, i1 + B_sub)
        bs = i2 - i1
        W_s = mx.contiguous(W_rem[:, :, :bs])
        U_s = mx.contiguous(U_mx[:, i1:i2, i1:i2])

        if use_dynamic_tau:
            m_in = mx.zeros((1,), dtype=mx.uint8)
            use_m = 0
        else:
            dens = float(np.clip(target_density if target_density is not None else 1.0, 0.0, 1.0))
            if dens >= 1.0:
                m_in = mx.ones((E, M, bs), dtype=mx.uint8)
            elif dens <= 0.0:
                m_in = mx.zeros((E, M, bs), dtype=mx.uint8)
            else:
                idx_d = mx.arange(bs, dtype=mx.int32)
                u_diag = U_s[:, idx_d, idx_d]  # (E, bs)
                inv_d = mx.where(u_diag > 1e-12, 1.0 / mx.maximum(u_diag, 1e-12), 0.0)
                sc = (W_s * inv_d[:, None, :]) ** 2  # (E, M, bs)
                tot_e = M * bs
                k_keep = int(np.clip(round(dens * tot_e), 0, tot_e))
                if k_keep == tot_e:
                    m_in = mx.ones((E, M, bs), dtype=mx.uint8)
                elif k_keep == 0:
                    m_in = mx.zeros((E, M, bs), dtype=mx.uint8)
                else:
                    kth = tot_e - k_keep
                    flat_e = sc.reshape(E, tot_e)
                    thr = mx.partition(flat_e, kth=kth, axis=1)[:, kth : kth + 1]
                    m_in = (flat_e >= thr).astype(mx.uint8).reshape(E, M, bs)
            use_m = 1

        shape_info = mx.array([E, M, bs, use_m], dtype=mx.uint32)
        Q_s, Err_s, M_s, L_s, N_s = kernel(
            inputs=[W_s, U_s, m_in, tau_vec, shape_info],
            grid=(grid_x, E, 1),
            threadgroup=(tgs, 1, 1),
            output_shapes=[(E, M, bs), (E, M, bs), (E, M, bs), (E, M), (E, M)],
            output_dtypes=[mx.float32, mx.float32, mx.uint8, mx.float32, mx.uint32],
        )
        q_parts.append(Q_s)
        m_parts.append(M_s.astype(mx.bool_))
        loss_acc = loss_acc + mx.sum(L_s)
        nnz_acc = nnz_acc + mx.sum(N_s)
        if i2 < K:
            W_rem = W_rem[:, :, bs:] - mx.matmul(Err_s, U_mx[:, i1:i2, i2:])
            mx.eval(loss_acc, nnz_acc, W_rem)
        else:
            mx.eval(loss_acc, nnz_acc)

    Q_all = mx.concatenate(q_parts, axis=2)
    M_all = mx.concatenate(m_parts, axis=2)
    mx.eval(Q_all, M_all, loss_acc, nnz_acc)
    if return_numpy:
        return np.asarray(Q_all, dtype=np.float32), np.asarray(M_all, dtype=bool), float(loss_acc.item()), int(nnz_acc.item())
    return Q_all, M_all, float(loss_acc.item()), int(nnz_acc.item())


# =============================================================================
# 5. Norm-Preserving Closed-Form On-Policy Down-Proj Re-Anchorer (< 1.0s/L!)
# =============================================================================

def reanchor_down_norm_preserving_fast(
    tok_list: Sequence[np.ndarray],          # per live expert e: (n_e,) int32 token indices in 0..N-1
    act_list: Sequence[np.ndarray],          # per live expert e: (n_e, c_e) float32 weighted routed activations
    Y_target: np.ndarray,                    # (N, D) float32 weighted target layer MoE output
    W_down_init: np.ndarray,                 # (total_keep, D) float32 initial down_proj weights
    offsets: np.ndarray,                     # (E_live + 1,) int32 channel offsets in 0..total_keep
    *,
    tok_weights: Optional[np.ndarray] = None,  # optional extra per-token weights w_t >= 0 (applied as sqrt(w_t))
    S_act: Optional[np.ndarray] = None,      # optional (N, F_sh) shared_expert activations for joint refit
    ridge_alpha: float = 0.30,
    sh_ridge_alpha: float = 0.60,
    mult_grid: Sequence[float] = (0.5, 2.5, 10.0, 50.0),
    val_split_frac: float = 0.25,
    scale_mode: str = "global_norm",         # "global_norm" | "per_expert_norm" | "ols_cosine" | "blend" | "none"
    norm_blend: float = 1.0,                 # for "blend": 0.0=ols_cosine, 1.0=exact norm_ratio=1.000
    min_scale: float = 0.50,
    max_scale: float = 1.60,
    down_mask: Optional[np.ndarray] = None,  # optional (total_keep, D) bool to preserve unstructured sparsity
    use_gpu: bool = True,
) -> ReanchorResult:
    """Exact closed-form on-policy ridge refit + variance/norm-preserving scaling (`norm_ratio -> 1.000`) in `< 1.0s/L`!

    Solves the per-expert decoupled (or Shared->Routed->Shared Schur) ridge system for `dW = W_new - W_init`
    against the exact residual `R = Y_target - Y_init`, selects the optimal ridge multiplier on a held-out
    disjoint split, optionally re-applies `down_mask`, and applies variance/norm-preserving scaling so
    `||Y_hat||_w / ||Y_target||_w == 1.000` (eliminating 40-layer amplitude decay!).
    """
    t0 = time.perf_counter()
    N, D = int(Y_target.shape[0]), int(Y_target.shape[1])
    E_live = len(tok_list)
    M_L = int(offsets[-1])
    assert W_down_init.shape == (M_L, D), (W_down_init.shape, (M_L, D))

    # Optional extra token weights w_t -> multiply rows by sqrt(w_t)
    if tok_weights is not None:
        sw = np.sqrt(np.maximum(np.asarray(tok_weights, dtype=np.float32).reshape(N), 0.0))
        Yt = Y_target.astype(np.float32) * sw[:, None]
        act_w = [a.astype(np.float32) * sw[t][:, None] if len(t) > 0 else a.astype(np.float32) for t, a in zip(tok_list, act_list)]
        S_w = (S_act.astype(np.float32) * sw[:, None]) if (S_act is not None and S_act.shape[1] > 0) else None
    else:
        Yt = Y_target.astype(np.float32)
        act_w = [a.astype(np.float32) for a in act_list]
        S_w = S_act.astype(np.float32) if (S_act is not None and S_act.shape[1] > 0) else None

    do_gpu = bool(use_gpu) and HAS_MLX

    # Disjoint train/val split (contiguous halves preserve sequence non-leakage!)
    n_val = max(1, int(round(N * float(val_split_frac)))) if len(mult_grid) > 1 and N >= 16 else 0
    n_tr = N - n_val

    # GPU Fast Path: Bucket active experts into <=4 tight width buckets & use `mx.gather_mm` + 3D GEMMs
    # (collapses ~4,100 Python-loop MLX ops -> ~60 batched Metal GEMMs!)
    gpu_buckets: List[Dict[str, Any]] = []
    if do_gpu:
        raw_bk: Dict[int, List[int]] = {}
        for e in range(E_live):
            if len(tok_list[e]) == 0:
                continue
            ce = int(offsets[e + 1] - offsets[e])
            if ce <= 0:
                continue
            wb_key = 64 if ce <= 64 else (192 if ce <= 192 else (352 if ce <= 352 else 512))
            raw_bk.setdefault(wb_key, []).append(e)

        for wb_key in sorted(raw_bk.keys()):
            e_ids = raw_bk[wb_key]
            eb = len(e_ids)
            ces = [int(offsets[e + 1] - offsets[e]) for e in e_ids]
            wb = max(ces)

            W0_np = np.zeros((eb, wb, D), dtype=np.float32)
            act_parts, t_parts, c_parts = [], [], []
            actA_parts, tA_parts, cA_parts = [], [], []
            actB_parts, tB_parts, cB_parts = [], [], []
            st_all, ed_all = np.zeros(eb, dtype=np.int32), np.zeros(eb, dtype=np.int32)
            st_A, ed_A = np.zeros(eb, dtype=np.int32), np.zeros(eb, dtype=np.int32)
            st_B, ed_B = np.zeros(eb, dtype=np.int32), np.zeros(eb, dtype=np.int32)
            pos_all = pos_A = pos_B = 0

            for bi, e in enumerate(e_ids):
                s, ed = int(offsets[e]), int(offsets[e + 1])
                ce = ed - s
                W0_np[bi, :ce] = W_down_init[s:ed]
                ti = np.asarray(tok_list[e], dtype=np.int32)
                ae = act_w[e]
                n_e = len(ti)
                if ce < wb:
                    ap = np.zeros((n_e, wb), dtype=np.float32)
                    ap[:, :ce] = ae
                else:
                    ap = ae
                act_parts.append(ap)
                t_parts.append(ti)
                c_parts.append(np.full(n_e, bi, dtype=np.uint32))
                st_all[bi] = pos_all
                pos_all += n_e
                ed_all[bi] = pos_all

                mA = ti < n_tr
                nA = int(np.count_nonzero(mA))
                st_A[bi] = pos_A
                if nA > 0:
                    actA_parts.append(ap[mA])
                    tA_parts.append(ti[mA])
                    cA_parts.append(np.full(nA, bi, dtype=np.uint32))
                    pos_A += nA
                ed_A[bi] = pos_A

                mB = ~mA
                nB = n_e - nA
                st_B[bi] = pos_B
                if nB > 0:
                    actB_parts.append(ap[mB])
                    tB_parts.append(ti[mB] - n_tr)
                    cB_parts.append(np.full(nB, bi, dtype=np.uint32))
                    pos_B += nB
                ed_B[bi] = pos_B

            act_all_f32 = mx.array(np.concatenate(act_parts, axis=0), dtype=mx.float32)
            act_all_bf = act_all_f32.astype(mx.bfloat16)[:, None, :]
            t_all_mx = mx.array(np.concatenate(t_parts, axis=0), dtype=mx.uint32)
            c_all_mx = mx.array(np.concatenate(c_parts, axis=0), dtype=mx.uint32)
            W0_b_bf = mx.array(W0_np, dtype=mx.bfloat16)

            if pos_A > 0:
                actA_f32 = mx.array(np.concatenate(actA_parts, axis=0), dtype=mx.float32)
                actA_bf = actA_f32.astype(mx.bfloat16)[:, None, :]
                tA_mx = mx.array(np.concatenate(tA_parts, axis=0), dtype=mx.uint32)
                cA_mx = mx.array(np.concatenate(cA_parts, axis=0), dtype=mx.uint32)
            else:
                actA_f32 = actA_bf = tA_mx = cA_mx = None

            if pos_B > 0:
                actB_f32 = mx.array(np.concatenate(actB_parts, axis=0), dtype=mx.float32)
                actB_bf = actB_f32.astype(mx.bfloat16)[:, None, :]
                tB_mx = mx.array(np.concatenate(tB_parts, axis=0), dtype=mx.uint32)
                tB_orig_mx = mx.array(np.concatenate(tB_parts, axis=0) + n_tr, dtype=mx.uint32)
                cB_mx = mx.array(np.concatenate(cB_parts, axis=0), dtype=mx.uint32)
            else:
                actB_f32 = actB_bf = tB_mx = tB_orig_mx = cB_mx = None

            gpu_buckets.append(dict(
                e_ids=e_ids, ces=ces, eb=eb, wb=wb,
                W0_b_bf=W0_b_bf,
                act_all_f32=act_all_f32, act_all_bf=act_all_bf, t_all_mx=t_all_mx, c_all_mx=c_all_mx,
                st_all=st_all, ed_all=ed_all,
                actA_f32=actA_f32, actA_bf=actA_bf, tA_mx=tA_mx, cA_mx=cA_mx, st_A=st_A, ed_A=ed_A,
                actB_f32=actB_f32, actB_bf=actB_bf, tB_mx=tB_mx, tB_orig_mx=tB_orig_mx, cB_mx=cB_mx, st_B=st_B, ed_B=ed_B,
            ))

        # Compute initial prediction Y_init via <=4 sorted `mx.gather_mm` calls (~3ms!)
        Y_init_mx = mx.zeros((N, D), dtype=mx.float32)
        for bk in gpu_buckets:
            yb = mx.gather_mm(bk["act_all_bf"], bk["W0_b_bf"], rhs_indices=bk["c_all_mx"], sorted_indices=True).squeeze(-2).astype(mx.float32)
            Y_init_mx = Y_init_mx.at[bk["t_all_mx"]].add(yb)
        mx.eval(Y_init_mx)
        Y_init = np.asarray(Y_init_mx, dtype=np.float32)
    else:
        Y_init = np.zeros((N, D), dtype=np.float64)
        for e in range(E_live):
            ti = tok_list[e]
            if len(ti) == 0:
                continue
            s, ed = int(offsets[e]), int(offsets[e + 1])
            np.add.at(Y_init, ti, act_w[e].astype(np.float64) @ W_down_init[s:ed].astype(np.float64))
        Y_init = Y_init.astype(np.float32)

    yt_norm = float(np.linalg.norm(Yt.astype(np.float64)))
    y0_norm = float(np.linalg.norm(Y_init.astype(np.float64)))
    R_all = Yt.astype(np.float64) - Y_init.astype(np.float64)
    rel_err_before = float(np.linalg.norm(R_all) / max(yt_norm, 1e-12))
    norm_ratio_before = float(y0_norm / max(yt_norm, 1e-12))
    cos_before = float(np.sum(Yt.astype(np.float64) * Y_init.astype(np.float64)) / max(yt_norm * y0_norm, 1e-12))

    # Accumulate per-expert Gram (G_A, G_B) and bucket-stacked 3D RHS (BA_b, BB_b)!
    Ge_A: List[np.ndarray] = [np.zeros((int(offsets[e + 1] - offsets[e]), int(offsets[e + 1] - offsets[e])), dtype=np.float32 if do_gpu else np.float64) for e in range(E_live)]
    Ge_B: List[np.ndarray] = [np.zeros((int(offsets[e + 1] - offsets[e]), int(offsets[e + 1] - offsets[e])), dtype=np.float32 if do_gpu else np.float64) for e in range(E_live)]
    Be_A: List[np.ndarray] = []
    Be_B: List[np.ndarray] = []
    diag_A = np.zeros(M_L, dtype=np.float64)
    diag_all = np.zeros(M_L, dtype=np.float64)

    if do_gpu:
        R_f32_mx = mx.array(R_all.astype(np.float32))
        for bk in gpu_buckets:
            eb, wb = bk["eb"], bk["wb"]
            ga_l, gb_l, ba_l, bb_l = [], [], [], []
            z_g = mx.zeros((wb, wb), dtype=mx.float32)
            z_b = mx.zeros((wb, D), dtype=mx.float32)
            R_A_all = R_f32_mx[bk["tA_mx"]] if bk["tA_mx"] is not None else None
            R_B_all = R_f32_mx[bk["tB_orig_mx"]] if bk["tB_orig_mx"] is not None else None
            for bi in range(eb):
                p0, p1 = int(bk["st_A"][bi]), int(bk["ed_A"][bi])
                if p1 > p0 and bk["actA_f32"] is not None and R_A_all is not None:
                    aA = bk["actA_f32"][p0:p1]
                    ga_l.append(aA.T @ aA)
                    ba_l.append(aA.T @ R_A_all[p0:p1])
                else:
                    ga_l.append(z_g); ba_l.append(z_b)
                q0, q1 = int(bk["st_B"][bi]), int(bk["ed_B"][bi])
                if q1 > q0 and bk["actB_f32"] is not None and R_B_all is not None:
                    aB = bk["actB_f32"][q0:q1]
                    gb_l.append(aB.T @ aB)
                    bb_l.append(aB.T @ R_B_all[q0:q1])
                else:
                    gb_l.append(z_g); bb_l.append(z_b)
            GA_st = mx.stack(ga_l, axis=0)
            GB_st = mx.stack(gb_l, axis=0)
            bk["BA_b"] = mx.stack(ba_l, axis=0)
            bk["BB_b"] = mx.stack(bb_l, axis=0)
            mx.eval(GA_st, GB_st, bk["BA_b"], bk["BB_b"])
            GA_np = np.asarray(GA_st, dtype=np.float32)
            GB_np = np.asarray(GB_st, dtype=np.float32)
            for bi, e in enumerate(bk["e_ids"]):
                s, ed = int(offsets[e]), int(offsets[e + 1])
                ce = ed - s
                ga = 0.5 * (GA_np[bi, :ce, :ce] + GA_np[bi, :ce, :ce].T)
                gb = 0.5 * (GB_np[bi, :ce, :ce] + GB_np[bi, :ce, :ce].T)
                Ge_A[e] = ga
                Ge_B[e] = gb
                diag_A[s:ed] = np.maximum(np.diag(ga).astype(np.float64), 0.0)
                diag_all[s:ed] = np.maximum((np.diag(ga) + np.diag(gb)).astype(np.float64), 0.0)
            del GA_st, GB_st, ga_l, gb_l, ba_l, bb_l
    else:
        for e in range(E_live):
            s, ed = int(offsets[e]), int(offsets[e + 1])
            ce = ed - s
            ti = tok_list[e]
            if len(ti) == 0:
                Be_A.append(np.zeros((ce, D), dtype=np.float64))
                Be_B.append(np.zeros((ce, D), dtype=np.float64))
                continue
            mA = ti < n_tr
            mB = ~mA
            ae = act_w[e].astype(np.float64)
            if np.any(mA):
                aA = ae[mA]
                ga = aA.T @ aA; ga = 0.5 * (ga + ga.T)
                ba = aA.T @ R_all[ti[mA]]
            else:
                ga = np.zeros((ce, ce), dtype=np.float64)
                ba = np.zeros((ce, D), dtype=np.float64)
            if np.any(mB):
                aB = ae[mB]
                gb = aB.T @ aB; gb = 0.5 * (gb + gb.T)
                bb = aB.T @ R_all[ti[mB]]
            else:
                gb = np.zeros((ce, ce), dtype=np.float64)
                bb = np.zeros((ce, D), dtype=np.float64)
            Ge_A[e] = ga; Ge_B[e] = gb
            Be_A.append(ba); Be_B.append(bb)
            diag_A[s:ed] = np.maximum(np.diag(ga), 0.0)
            diag_all[s:ed] = np.maximum(np.diag(ga + gb), 0.0)

    # Optional shared_expert Gram/RHS
    F_sh = int(S_w.shape[1]) if S_w is not None else 0
    Gs_A = Gs_B = Bs_A = Bs_B = None
    if F_sh > 0 and S_w is not None:
        sA = S_w[:n_tr].astype(np.float64)
        Gs_A = sA.T @ sA; Gs_A = 0.5 * (Gs_A + Gs_A.T)
        Bs_A = sA.T @ R_all[:n_tr]
        if n_val > 0:
            sB = S_w[n_tr:].astype(np.float64)
            Gs_B = sB.T @ sB; Gs_B = 0.5 * (Gs_B + Gs_B.T)
            Bs_B = sB.T @ R_all[n_tr:]
        else:
            Gs_B = np.zeros((F_sh, F_sh), dtype=np.float64)
            Bs_B = np.zeros((F_sh, D), dtype=np.float64)

    def _build_reg(diag_v: np.ndarray, mult: float) -> np.ndarray:
        pos = diag_v[diag_v > 1e-12]
        tau = max(1e-6, 0.20 * (float(np.median(pos)) if pos.size > 0 else 1.0))
        return (float(ridge_alpha) * float(mult)) * np.maximum(diag_v, tau) + 1e-6

    def _build_cho_inv_buckets_gpu(
        G_list: Sequence[np.ndarray],
        diag_v: np.ndarray,
        mult: float,
    ) -> List[Any]:
        """Fast 4-thread M5 AMX FP32 Cholesky inverse packed into <=4 3D tensors `(eb, wb, wb)`!"""
        reg = _build_reg(diag_v, mult)
        active_e = [e for bk in gpu_buckets for e in bk["e_ids"]]

        def _inv_one(e: int) -> np.ndarray:
            s, ed = int(offsets[e]), int(offsets[e + 1])
            return _safe_cho_inv_fp32(G_list[e], reg[s:ed])

        if len(active_e) >= 16:
            with ThreadPoolExecutor(max_workers=min(4, len(active_e))) as pool:
                invs_flat = list(pool.map(_inv_one, active_e))
        else:
            invs_flat = [_inv_one(e) for e in active_e]

        inv_map = dict(zip(active_e, invs_flat))
        inv_b_list: List[Any] = []
        for bk in gpu_buckets:
            eb, wb = bk["eb"], bk["wb"]
            arr = np.zeros((eb, wb, wb), dtype=np.float32)
            for bi, e in enumerate(bk["e_ids"]):
                ce = bk["ces"][bi]
                arr[bi, :ce, :ce] = inv_map[e]
            inv_b_list.append(mx.array(arr, dtype=mx.float32))
        return inv_b_list

    def _eval_buckets_gather_mm(
        dW_b_list: Sequence[Any],
        n_rows: int,
        split: str,   # "all" | "A" | "B"
    ) -> Any:
        Yp = mx.zeros((n_rows, D), dtype=mx.float32)
        a_key = "act_all_bf" if split == "all" else ("actA_bf" if split == "A" else "actB_bf")
        c_key = "c_all_mx" if split == "all" else ("cA_mx" if split == "A" else "cB_mx")
        t_key = "t_all_mx" if split == "all" else ("tA_mx" if split == "A" else "tB_mx")
        for bk, dW_b in zip(gpu_buckets, dW_b_list):
            if bk[a_key] is None:
                continue
            yb = mx.gather_mm(bk[a_key], dW_b.astype(mx.bfloat16), rhs_indices=bk[c_key], sorted_indices=True).squeeze(-2).astype(mx.float32)
            Yp = Yp.at[bk[t_key]].add(yb)
        mx.eval(Yp)
        return Yp

    def _solve_experts_parallel_cpu(
        G_list: Sequence[np.ndarray],
        B_list: Sequence[np.ndarray],
        diag_v: np.ndarray,
        mult: float,
    ) -> np.ndarray:
        reg = _build_reg(diag_v, mult)

        def _one_e(e: int) -> np.ndarray:
            s, ed = int(offsets[e]), int(offsets[e + 1])
            ce = ed - s
            if ce == 0 or not np.any(B_list[e]):
                return np.zeros((ce, D), dtype=np.float64)
            return _safe_cho_solve_fp64(G_list[e], B_list[e], reg[s:ed])

        if E_live >= 16:
            with ThreadPoolExecutor(max_workers=min(4, E_live)) as pool:
                parts = list(pool.map(_one_e, range(E_live)))
        else:
            parts = [_one_e(e) for e in range(E_live)]
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, D), dtype=np.float64)

    def _eval_delta_split_cpu(dW_mat: np.ndarray, n_rows: int, is_val: bool = False) -> np.ndarray:
        Yp = np.zeros((n_rows, D), dtype=np.float64)
        for e in range(E_live):
            ti = tok_list[e]
            if len(ti) == 0:
                continue
            m = (ti >= n_tr) if is_val else (ti < n_tr)
            if not np.any(m):
                continue
            s, ed = int(offsets[e]), int(offsets[e + 1])
            rows_t = (ti[m] - n_tr) if is_val else ti[m]
            np.add.at(Yp, rows_t, act_w[e][m].astype(np.float64) @ dW_mat[s:ed])
        return Yp

    # Select best ridge multiplier on held-out split B with exact coupled step-size `eta` (ZERO 8x over-correction!)
    best_mult = float(mult_grid[0])
    val_improved = (n_val == 0)
    if n_val > 0 and len(mult_grid) > 1:
        if do_gpu:
            R_A_mx = R_f32_mx[:n_tr]
            R_B_mx = R_f32_mx[n_tr:]
            best_eB = float(mx.sum(R_B_mx * R_B_mx).item())
            for mult in mult_grid:
                invA_b = _build_cho_inv_buckets_gpu(Ge_A, diag_A, float(mult))
                dW_try_b = [iv @ bk["BA_b"] for iv, bk in zip(invA_b, gpu_buckets)]
                Y_A_d = _eval_buckets_gather_mm(dW_try_b, n_tr, "A")
                num_a = float(mx.sum(R_A_mx * Y_A_d).item())
                den_a = float(mx.sum(Y_A_d * Y_A_d).item())
                eta_try = float(np.clip(num_a / max(den_a, 1e-12), 0.0, 1.0))
                if eta_try <= 1e-6:
                    continue
                Y_B_d = _eval_buckets_gather_mm(dW_try_b, n_val, "B")
                diff_b = R_B_mx - (eta_try * Y_B_d)
                eB = float(mx.sum(diff_b * diff_b).item())
                if eB < best_eB:
                    best_eB = eB
                    best_mult = float(mult)
                    val_improved = True
            del R_A_mx, R_B_mx
        else:
            best_eB = float(np.sum(R_all[n_tr:] ** 2))
            for mult in mult_grid:
                dW_try = _solve_experts_parallel_cpu(Ge_A, Be_A, diag_A, float(mult))
                Y_A_d = _eval_delta_split_cpu(dW_try, n_tr, is_val=False)
                num_a = float(np.sum(R_all[:n_tr] * Y_A_d))
                den_a = float(np.sum(Y_A_d * Y_A_d))
                eta_try = float(np.clip(num_a / max(den_a, 1e-12), 0.0, 1.0))
                if eta_try <= 1e-6:
                    continue
                Y_B_d = _eval_delta_split_cpu(dW_try, n_val, is_val=True)
                diff_b = R_all[n_tr:] - (eta_try * Y_B_d)
                eB = float(np.sum(diff_b * diff_b))
                if eB < best_eB:
                    best_eB = eB
                    best_mult = float(mult)
                    val_improved = True

    def _compute_B_buckets_gpu(R_mx: Any) -> List[Any]:
        out_b: List[Any] = []
        for bk in gpu_buckets:
            eb = bk["eb"]
            R_loc = R_mx[bk["t_all_mx"]]
            b_l = [bk["act_all_f32"][int(bk["st_all"][bi]) : int(bk["ed_all"][bi])].T @ R_loc[int(bk["st_all"][bi]) : int(bk["ed_all"][bi])] for bi in range(eb)]
            out_b.append(mx.stack(b_l, axis=0))
        return out_b

    # Final refit on all N tokens (Shared -> Coupled Damped Block-Jacobi Routed -> Shared polish!)
    dW_sh_out: Optional[np.ndarray] = None
    R_for_routed = R_all
    fac_sh = None
    B_all_b: List[Any] = []
    if F_sh > 0 and S_w is not None and Gs_A is not None:
        Gs_all = Gs_A + Gs_B
        Bs_all = Bs_A + Bs_B
        ds = np.maximum(np.diag(Gs_all), 0.0)
        tau_s = max(1e-6, 0.20 * (float(np.median(ds[ds > 1e-12])) if np.any(ds > 1e-12) else 1.0))
        Gs_reg = Gs_all.copy()
        Gs_reg[np.diag_indices(F_sh)] += (float(sh_ridge_alpha) * best_mult) * np.maximum(ds, tau_s) + 1e-6
        fac_sh = cho_factor(Gs_reg, overwrite_a=True, check_finite=False)
        dW_sh0 = cho_solve(fac_sh, Bs_all, check_finite=False)
        R_for_routed = R_all - S_w.astype(np.float64) @ dW_sh0
        if do_gpu:
            B_all_b = _compute_B_buckets_gpu(mx.array(R_for_routed.astype(np.float32)))
        else:
            Be_all = [
                (act_w[e].astype(np.float64).T @ R_for_routed[tok_list[e]])
                if len(tok_list[e]) > 0 else np.zeros((int(offsets[e + 1] - offsets[e]), D), dtype=np.float64)
                for e in range(E_live)
            ]
    else:
        if do_gpu:
            B_all_b = [bk["BA_b"] + bk["BB_b"] for bk in gpu_buckets]
        else:
            Be_all = [a + b for a, b in zip(Be_A, Be_B)]

    def _eval_pred(W_mat: np.ndarray, dW_s: Optional[np.ndarray]) -> np.ndarray:
        if do_gpu:
            W_b_list: List[Any] = []
            for bk in gpu_buckets:
                arr = np.zeros((bk["eb"], bk["wb"], D), dtype=np.float32)
                for bi, e in enumerate(bk["e_ids"]):
                    s, ed = int(offsets[e]), int(offsets[e + 1])
                    arr[bi, : bk["ces"][bi]] = W_mat[s:ed]
                W_b_list.append(mx.array(arr, dtype=mx.bfloat16))
            Yp = _eval_buckets_gather_mm(W_b_list, N, "all")
            if dW_s is not None and S_w is not None:
                Yp = Yp + (mx.array(S_w).astype(mx.bfloat16) @ mx.array(dW_s.astype(np.float32)).astype(mx.bfloat16)).astype(mx.float32)
                mx.eval(Yp)
            return np.asarray(Yp, dtype=np.float64)
        Yp = np.zeros((N, D), dtype=np.float64)
        for e in range(E_live):
            ti = tok_list[e]
            if len(ti) == 0:
                continue
            s, ed = int(offsets[e]), int(offsets[e + 1])
            np.add.at(Yp, ti, act_w[e].astype(np.float64) @ W_mat[s:ed])
        if dW_s is not None and S_w is not None:
            Yp += S_w.astype(np.float64) @ dW_s
        return Yp

    if val_improved:
        Ge_all = [a + b for a, b in zip(Ge_A, Ge_B)]
        if do_gpu:
            # 1x FP32 Cholesky inverse (~22-51ms!) + 2-pass exact damped Block-Jacobi via <=4 batched 3D GEMMs!
            invF_b = _build_cho_inv_buckets_gpu(Ge_all, diag_all, best_mult)
            dW_r_b: Optional[List[Any]] = None
            R_cur_mx = mx.array(R_for_routed.astype(np.float32))
            B_cur_b = B_all_b
            for jac_it in range(2):
                step_b = [iv @ B_b for iv, B_b in zip(invF_b, B_cur_b)]
                Y_step_mx = _eval_buckets_gather_mm(step_b, N, "all")
                num_s = float(mx.sum(R_cur_mx * Y_step_mx).item())
                den_s = float(mx.sum(Y_step_mx * Y_step_mx).item())
                eta_s = float(np.clip(num_s / max(den_s, 1e-12), 0.0, 1.0))
                if eta_s <= 1e-6:
                    break
                eta_m = mx.array(eta_s, dtype=mx.float32)
                if dW_r_b is None:
                    dW_r_b = [eta_m * st for st in step_b]
                else:
                    dW_r_b = [acc + eta_m * st for acc, st in zip(dW_r_b, step_b)]
                R_cur_mx = R_cur_mx - eta_m * Y_step_mx
                if jac_it == 0:
                    B_cur_b = _compute_B_buckets_gpu(R_cur_mx)
            dW_r = np.zeros((M_L, D), dtype=np.float64)
            if dW_r_b is not None:
                mx.eval(*dW_r_b)
                for bk, dw_mx in zip(gpu_buckets, dW_r_b):
                    dw_np = np.asarray(dw_mx, dtype=np.float64)
                    for bi, e in enumerate(bk["e_ids"]):
                        s, ed = int(offsets[e]), int(offsets[e + 1])
                        dW_r[s:ed] = dw_np[bi, : bk["ces"][bi]]
            del invF_b, dW_r_b
        else:
            dW_r = np.zeros((M_L, D), dtype=np.float64)
            R_cur = R_for_routed.copy()
            B_cur = Be_all
            for jac_it in range(2):
                step_w = _solve_experts_parallel_cpu(Ge_all, B_cur, diag_all, best_mult)
                Y_step = _eval_pred(step_w, None)
                num_s = float(np.sum(R_cur * Y_step))
                den_s = float(np.sum(Y_step * Y_step))
                eta_s = float(np.clip(num_s / max(den_s, 1e-12), 0.0, 1.0))
                if eta_s <= 1e-6:
                    break
                dW_r += eta_s * step_w
                R_cur -= eta_s * Y_step
                if jac_it == 0:
                    B_cur = [
                        (act_w[e].astype(np.float64).T @ R_cur[tok_list[e]])
                        if len(tok_list[e]) > 0 else np.zeros((int(offsets[e + 1] - offsets[e]), D), dtype=np.float64)
                        for e in range(E_live)
                    ]
    else:
        dW_r = np.zeros((M_L, D), dtype=np.float64)

    W_new = W_down_init.astype(np.float64) + dW_r

    if down_mask is not None:
        W_new = np.where(np.asarray(down_mask, dtype=bool), W_new, 0.0)

    if fac_sh is not None and S_w is not None:
        Y_r_only = _eval_pred(W_new, None)
        dW_sh_f = cho_solve(fac_sh, S_w.astype(np.float64).T @ (Yt.astype(np.float64) - Y_r_only), check_finite=False)
        dW_sh_out = dW_sh_f.astype(np.float32)
    else:
        dW_sh_f = None

    Y_hat = _eval_pred(W_new, dW_sh_f)

    # Exact Variance / Norm-Preserving Scaling (`norm_ratio -> 1.000`!)
    yh_norm = float(np.linalg.norm(Y_hat))
    dot_hy = float(np.sum(Yt.astype(np.float64) * Y_hat))
    scale_applied: Any = 1.0

    if scale_mode != "none" and yh_norm > 1e-12 and yt_norm > 1e-12:
        if scale_mode == "global_norm":
            gamma = float(np.clip(yt_norm / yh_norm, float(min_scale), float(max_scale)))
            W_new *= gamma
            if dW_sh_out is not None:
                dW_sh_out = (dW_sh_out.astype(np.float64) * gamma).astype(np.float32)
            Y_hat *= gamma
            scale_applied = gamma
        elif scale_mode == "ols_cosine":
            gamma = float(np.clip(dot_hy / max(yh_norm * yh_norm, 1e-12), float(min_scale), float(max_scale)))
            W_new *= gamma
            if dW_sh_out is not None:
                dW_sh_out = (dW_sh_out.astype(np.float64) * gamma).astype(np.float32)
            Y_hat *= gamma
            scale_applied = gamma
        elif scale_mode == "blend":
            g_ols = dot_hy / max(yh_norm * yh_norm, 1e-12)
            g_var = yt_norm / yh_norm
            gamma = float(np.clip(g_ols + float(norm_blend) * (g_var - g_ols), float(min_scale), float(max_scale)))
            W_new *= gamma
            if dW_sh_out is not None:
                dW_sh_out = (dW_sh_out.astype(np.float64) * gamma).astype(np.float32)
            Y_hat *= gamma
            scale_applied = gamma
        elif scale_mode == "per_expert_norm":
            # Match each expert's output norm to its initial/projected energy, then finish with exact global norm=1.0!
            scales_e = np.ones(E_live, dtype=np.float64)
            for e in range(E_live):
                ti = tok_list[e]
                if len(ti) == 0:
                    continue
                s, ed = int(offsets[e]), int(offsets[e + 1])
                y_old_e = act_w[e].astype(np.float64) @ W_down_init[s:ed].astype(np.float64)
                y_new_e = act_w[e].astype(np.float64) @ W_new[s:ed]
                no, nn_ = float(np.linalg.norm(y_old_e)), float(np.linalg.norm(y_new_e))
                if nn_ > 1e-12 and no > 1e-12:
                    ge = float(np.clip(no / nn_, float(min_scale), float(max_scale)))
                    W_new[s:ed] *= ge
                    scales_e[e] = ge
            Y_hat = _eval_pred(W_new, dW_sh_f)
            yh_norm2 = float(np.linalg.norm(Y_hat))
            if yh_norm2 > 1e-12:
                g_fin = float(np.clip(yt_norm / yh_norm2, float(min_scale), float(max_scale)))
                W_new *= g_fin
                if dW_sh_out is not None:
                    dW_sh_out = (dW_sh_out.astype(np.float64) * g_fin).astype(np.float32)
                Y_hat *= g_fin
                scales_e *= g_fin
            scale_applied = scales_e.astype(np.float32)
        else:
            raise ValueError(f"Unknown scale_mode: {scale_mode}")

    yh_fin_norm = float(np.linalg.norm(Y_hat))
    rel_err_after = float(np.linalg.norm(Yt.astype(np.float64) - Y_hat) / max(yt_norm, 1e-12))
    norm_ratio_after = float(yh_fin_norm / max(yt_norm, 1e-12))
    cos_after = float(np.sum(Yt.astype(np.float64) * Y_hat) / max(yt_norm * yh_fin_norm, 1e-12))

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return ReanchorResult(
        W_down_new=W_new.astype(np.float32),
        dW_sh=dW_sh_out,
        scale_applied=scale_applied,
        norm_ratio_before=round(norm_ratio_before, 5),
        norm_ratio_after=round(norm_ratio_after, 5),
        rel_err_before=round(rel_err_before, 5),
        rel_err_after=round(rel_err_after, 5),
        cos_before=round(cos_before, 5),
        cos_after=round(cos_after, 5),
        best_mult=float(best_mult),
        dt_ms=round(dt_ms, 2),
    )


# =============================================================================
# 6. Coupled MoE OBS Layer Engine (All 256 Experts + Exact N(tau) Frontier!)
# =============================================================================

def _select_channels_from_scores_np(
    scores_ec: np.ndarray,                 # (E, C) float32/float64
    *,
    keep_channels_total: Optional[int] = None,
    channel_tau: Optional[float] = None,
    min_ch_per_expert: int = 0,
) -> np.ndarray:
    """Return `drop_mask (E, C) bool` (`True` = dropped) honoring optional `min_ch_per_expert` zero-dead floor."""
    E, C = scores_ec.shape
    sc = np.asarray(scores_ec, dtype=np.float64)
    if keep_channels_total is None and channel_tau is None:
        return np.zeros((E, C), dtype=bool)

    ord_c = np.argsort(-sc, axis=1)
    sorted_s = np.take_along_axis(sc, ord_c, axis=1)
    keep = np.zeros((E, C), dtype=bool)
    f = min(max(int(min_ch_per_expert), 0), C)
    if f > 0:
        keep[:, :f] = True

    if channel_tau is not None:
        keep |= (sorted_s >= float(channel_tau))
    else:
        budget = int(np.clip(int(keep_channels_total), E * f, E * C))
        rem = budget - int(keep.sum())
        if rem > 0:
            rem_s = np.where(keep, -1.0, sorted_s).ravel()
            top_r = np.argpartition(rem_s, rem_s.size - rem)[-rem:]
            keep.ravel()[top_r] = True

    drop_l = np.ones((E, C), dtype=bool)
    counts = keep.sum(axis=1)
    for ex in np.flatnonzero(counts > 0):
        drop_l[ex, ord_c[ex, : int(counts[ex])]] = False
    return drop_l


def _get_fused_parent_gu_mlx(sw_orig: Any) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Build concatenated `[gate_proj; up_proj]` quantized tensors on demand (no 13 GiB 40L pinning!)."""
    g_mod, u_mod = sw_orig.gate_proj, sw_orig.up_proj
    fmt = dict(bits=int(g_mod.bits), group_size=int(g_mod.group_size), mode=str(g_mod.mode))
    w = mx.concatenate([g_mod.weight, u_mod.weight], axis=1)
    s = mx.concatenate([g_mod.scales, u_mod.scales], axis=1)
    b = mx.concatenate([g_mod.biases, u_mod.biases], axis=1)
    mx.eval(w, s, b)
    return (w, s, b, fmt)


def _batched_cho_inv_and_rev_u_mlx(
    H_b_mx: Any,                # (eb, wb, wb) float32 mx.array
    ces_b: Sequence[int],
    *,
    coupled_down_refit: bool,
    down_refit_alpha: float,
    need_u: bool,
    damp_act: float,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """Batched exact `G_inv` (`rel_col`) and `1-Chol-Rev` `U` (`rel_diag`) on MLX CPU stream (~8 ms/256 experts!)."""
    eb, wb, _ = int(H_b_mx.shape[0]), int(H_b_mx.shape[1]), int(H_b_mx.shape[2])
    H_sym = 0.5 * (H_b_mx + mx.swapaxes(H_b_mx, -1, -2))
    idx_w = mx.arange(wb, dtype=mx.int32)
    ce_arr = mx.array(np.asarray(ces_b, dtype=np.int32))
    valid_1d = idx_w[None, :] < ce_arr[:, None]
    valid_2d = valid_1d[:, :, None] & valid_1d[:, None, :]
    eye_b = mx.eye(wb, dtype=mx.float32)[None, :, :]
    H_clean = mx.where(valid_2d, H_sym, 0.0)
    diag_h = mx.maximum(H_clean[:, idx_w, idx_w], 0.0)

    def _safe_batched_cho_tri_inv(A_mx: Any, *, reverse: bool) -> Any:
        A_in = A_mx[:, ::-1, ::-1] if reverse else A_mx
        try:
            L = mx.linalg.cholesky(A_in, upper=False, stream=mx.cpu)
            if reverse:
                R = L[:, ::-1, ::-1]
                out = mx.linalg.tri_inv(R, upper=True, stream=mx.cpu)
            else:
                out = mx.linalg.tri_inv(L, upper=False, stream=mx.cpu)
            has_bad = mx.any(mx.isnan(out) | mx.isinf(out))
            mx.eval(out, has_bad)
            if not bool(has_bad.item()):
                return out
        except Exception:
            pass
        A_np = np.asarray(A_mx, dtype=np.float64)
        out_np = np.zeros((eb, wb, wb), dtype=np.float32)
        for bi in range(eb):
            ce = int(ces_b[bi])
            he = A_np[bi, :ce, :ce]
            if reverse:
                u64, _ = _cholesky_rev_upper_u_fp64(he, np.zeros(ce, dtype=np.float64))
                out_np[bi, :ce, :ce] = u64.astype(np.float32)
                if ce < wb:
                    out_np[bi, ce:, ce:] = np.eye(wb - ce, dtype=np.float32)
            else:
                L64 = cholesky(he, lower=True, check_finite=False)
                out_np[bi, :ce, :ce] = solve_triangular(L64, np.eye(ce, dtype=np.float64), lower=True, check_finite=False).astype(np.float32)
                if ce < wb:
                    out_np[bi, ce:, ce:] = np.eye(wb - ce, dtype=np.float32)
        return mx.array(out_np, dtype=mx.float32)

    G_inv_mx = None
    if coupled_down_refit:
        diag_np = np.asarray(diag_h, dtype=np.float64)
        dv_r_np = np.ones((eb, wb), dtype=np.float32)
        for bi in range(eb):
            ce = int(ces_b[bi])
            dv_r_np[bi, :ce] = _compute_damp_vec_np(diag_np[bi, :ce], down_refit_alpha, damp_mode="rel_col", eps=1e-6).astype(np.float32)
        dv_r_mx = mx.array(dv_r_np, dtype=mx.float32)
        G_r = H_clean + eye_b * dv_r_mx[:, :, None]
        Li = _safe_batched_cho_tri_inv(G_r, reverse=False)
        G_inv_mx = mx.where(valid_2d, mx.matmul(mx.swapaxes(Li, -1, -2), Li), 0.0)

    U_mx = None
    inv_diag_u_mx = None
    if need_u:
        pos_m = valid_1d & (diag_h > 1e-12)
        pos_cnt = mx.maximum(mx.sum(pos_m.astype(mx.float32), axis=1, keepdims=True), 1.0)
        mean_d = mx.where(
            mx.sum(pos_m.astype(mx.float32), axis=1, keepdims=True) > 0,
            mx.sum(mx.where(pos_m, diag_h, 0.0), axis=1, keepdims=True) / pos_cnt,
            1.0,
        )
        dv_o = mx.where(valid_1d, float(damp_act) * mean_d + 1e-8, 1.0)
        G_o = H_clean + eye_b * dv_o[:, :, None]
        U_mx = _safe_batched_cho_tri_inv(G_o, reverse=True)
        di_u = mx.sum(U_mx * U_mx, axis=1)
        inv_diag_u_mx = mx.where(valid_1d & (di_u > 1e-18), 1.0 / mx.maximum(di_u, 1e-18), 0.0)

    return G_inv_mx, U_mx, inv_diag_u_mx


_METAL_EXPERT_LOGHIST_KERNEL = None


def _get_metal_expert_loghist_kernel() -> Any:
    """1-pass per-expert 512-bin log2 histogram on Metal GPU (eliminates 268 MB CPU copy + np.partition!)."""
    global _METAL_EXPERT_LOGHIST_KERNEL
    if _METAL_EXPERT_LOGHIST_KERNEL is not None:
        return _METAL_EXPERT_LOGHIST_KERNEL
    assert HAS_MLX
    source = r"""
        uint tid = thread_position_in_threadgroup.x;
        uint tgs = threads_per_threadgroup.x;
        uint e = threadgroup_position_in_grid.y;
        uint E = shape_info[0];
        uint wb = shape_info[1];
        uint D = shape_info[2];
        uint NB = 512u;
        if (e >= E) return;
        uint ce = ces[e];
        uint n_elem = ce * D;
        float lo = lo_buf[e];
        float hi = hi_buf[e];
        float inv_span = (hi > lo + 1e-6f) ? (float(NB) / (hi - lo)) : 0.0f;

        threadgroup atomic_uint sh_hist[512];
        for (uint b = tid; b < NB; b += tgs) {
            atomic_store_explicit(&sh_hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float* w_base = W_ref + e * wb * D;
        const device float* id_base = inv_diag + e * wb;
        for (uint idx = tid; idx < n_elem; idx += tgs) {
            uint ch = idx / D;
            float wv = w_base[idx];
            float sc = (wv * wv) * id_base[ch];
            uint bin = 0u;
            if (sc > 1e-30f && inv_span > 0.0f) {
                float lg = metal::log2(sc);
                int bi = int((lg - lo) * inv_span);
                bin = uint(clamp(bi, 0, int(NB - 1)));
            }
            atomic_fetch_add_explicit(&sh_hist[bin], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < NB; b += tgs) {
            hist_out[e * NB + b] = atomic_load_explicit(&sh_hist[b], memory_order_relaxed);
        }
    """
    _METAL_EXPERT_LOGHIST_KERNEL = mx.fast.metal_kernel(
        name="fast_obs_expert_loghist512",
        input_names=["W_ref", "inv_diag", "ces", "lo_buf", "hi_buf", "shape_info"],
        output_names=["hist_out"],
        source=source,
    )
    return _METAL_EXPERT_LOGHIST_KERNEL


def _gpu_per_expert_tau_mlx(
    W_ref_b_mx: Any,        # (eb, wb, D) float32
    inv_diag_b_mx: Any,     # (eb, wb) float32 (0 for padded slots)
    ces_b: Sequence[int],
    density_dn: float,
) -> np.ndarray:
    """Compute per-expert OBS threshold `tau_vec_b (eb,)` 100% on Metal GPU in ~2 ms (0 CPU weight download!)."""
    eb, wb, D = int(W_ref_b_mx.shape[0]), int(W_ref_b_mx.shape[1]), int(W_ref_b_mx.shape[2])
    sc_b = (W_ref_b_mx * W_ref_b_mx) * inv_diag_b_mx[:, :, None]
    pos_m = sc_b > 1e-30
    log_s = mx.log2(mx.where(pos_m, sc_b, 1.0))
    lo_mx = mx.min(mx.where(pos_m, log_s, 1e9), axis=(1, 2))
    hi_mx = mx.max(mx.where(pos_m, log_s, -1e9), axis=(1, 2))
    lo_mx = mx.where(lo_mx > 1e8, -100.0, lo_mx)
    hi_mx = mx.where(hi_mx < -1e8, -99.0, hi_mx)

    ker = _get_metal_expert_loghist_kernel()
    ces_u32 = mx.array(np.asarray(ces_b, dtype=np.uint32), dtype=mx.uint32)
    sh_info = mx.array([eb, wb, D], dtype=mx.uint32)
    (hist_mx,) = ker(
        inputs=[mx.contiguous(W_ref_b_mx.astype(mx.float32)), mx.contiguous(inv_diag_b_mx.astype(mx.float32)), ces_u32, lo_mx, hi_mx, sh_info],
        grid=(256, eb, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(eb, 512)],
        output_dtypes=[mx.uint32],
    )
    mx.eval(hist_mx, lo_mx, hi_mx)
    hist_np = np.asarray(hist_mx, dtype=np.int64)
    lo_np = np.asarray(lo_mx, dtype=np.float64)
    hi_np = np.asarray(hi_mx, dtype=np.float64)

    tau_vec = np.zeros(eb, dtype=np.float32)
    dens = float(np.clip(density_dn, 0.0, 1.0))
    for bi in range(eb):
        tot_e = int(ces_b[bi]) * D
        k_e = int(np.clip(round(dens * tot_e), 0, tot_e))
        if k_e <= 0:
            tau_vec[bi] = float(2.0 ** (hi_np[bi] + 1.0))
            continue
        if k_e >= tot_e or hi_np[bi] <= lo_np[bi] + 1e-6:
            tau_vec[bi] = 0.0
            continue
        n_drop = tot_e - k_e
        cs = np.cumsum(hist_np[bi])
        b_idx = int(np.searchsorted(cs, n_drop, side="right"))
        b_idx = min(max(b_idx, 0), 511)
        prev_c = int(cs[b_idx - 1]) if b_idx > 0 else 0
        cnt_b = max(int(hist_np[bi, b_idx]), 1)
        frac = np.clip((n_drop - prev_c) / float(cnt_b), 0.0, 1.0)
        lg_tau = lo_np[bi] + (b_idx + frac) * ((hi_np[bi] - lo_np[bi]) / 512.0)
        tau_vec[bi] = np.float32(max(2.0 ** lg_tau, 1e-18))
    return tau_vec


def coupled_moe_obs_layer_fast(
    X: Any,                                # (N, D) np.ndarray | mx.array | (x_q, x_s) tuple
    topk_idx: np.ndarray,                  # (N, K) uint8/int32 expert routing indices
    topk_w: np.ndarray,                    # (N, K) float16/float32 routing weights
    *,
    sw_orig: Optional[Any] = None,         # MLX SwitchGLU (fast GPU 3-bit path!)
    W_gate_all: Optional[np.ndarray] = None,   # (E, C, D) pure-CPU/dense path
    W_up_all: Optional[np.ndarray] = None,     # (E, C, D)
    W_down_all: Optional[np.ndarray] = None,   # (E, D, C) OR (E, C, D) — auto-detected!
    tok_weights: Optional[np.ndarray] = None,  # (N,) optional per-token weights w_t (e.g. inv_rms^2 * leverage)
    G_pull: Optional[np.ndarray] = None,       # optional (D, D) pullback Gram for channel scoring
    drop_mask: Optional[np.ndarray] = None,    # optional precomputed (E, C) bool
    precomputed_channel_scores: Optional[np.ndarray] = None,  # optional (E, C) cached Vault scores -> skips Stage 2b/3!
    precomputed_hx: Optional[OBSHessianResult] = None,        # optional cached (H_x, U_x) -> skips Step 1!
    precomputed_a_orig_sorted: Optional[Tuple[np.ndarray, np.ndarray]] = None,  # optional (aq, as) int8-g64 sorted by expert!
    keep_channels_total: Optional[int] = None,
    channel_tau: Optional[float] = None,
    min_ch_per_expert: int = 4,
    channel_selector: str = "obs",             # "obs" (exact 2nd-order) | "energy" (1st-order)
    density_gu: Optional[float] = None,
    threshold_lambda_gu: Optional[float] = None,
    density_dn: Optional[float] = None,
    threshold_lambda_dn: Optional[float] = None,
    damp_x: float = 0.01,
    damp_act: float = 0.01,
    block_size: int = 128,
    coupled_down_refit: bool = True,
    down_refit_alpha: float = 0.05,
    target_channel_mask: Optional[np.ndarray] = None,  # optional (E, C) bool: purify teacher target (strip spiky trivia neurons!)
    Q_trivia: Optional[np.ndarray] = None,             # optional (D, r) orthonormal float32: project out trivia subspace from y_orig_r!
    scale_comp: bool = True,
    scale_mode: str = "global_norm",
    confidence_power: float = 0.5,
    compute_weight_spectra: bool = True,
    use_gpu: bool = True,
    return_gpu_weights: bool = False,
) -> CoupledMoEOBSResult:
    """Vectorized Coupled Second-Order MoE OBS across ALL `E` experts + exact `N(tau)` Pareto frontier!

    Pipeline (all exact, 0 SGD, 0 KL, `< 0.85s/layer` on Apple M5 Metal):
      1. Compute exact weighted input Hessian `H_x = X^T diag(w) X` + `U_x` (`1-Chol-Rev`).
      2. Compute exact routed SwiGLU activations `act_e` (1-shot sorted `mx.gather_qmm` on GPU,
         zero Python loop over tokens!) and per-expert Gram `H_{act, e}` (`(E, C, C)`).
      3. Factor ALL `E` per-expert `U_{act, e}` (`1-Chol-Rev` in parallel on 8-thread AMX) ->
         compute exact second-order channel scores `score_channel_obs[e, c] = ||d_{e,c}||^2 / [H_{act,e}^{-1}]_{c,c}`
         AND exact channel-level `N(tau)` Pareto frontier!
      4. Select surviving channels `drop_mask (E, C)` (honoring `min_ch_per_expert` zero-dead floor).
      5. Prune surviving `[gate; up]` rows in ONE vectorized pass `obs_prune_matrix_fast(W_gu, U_x)`!
      6. **Coupled stage:** Recompute post-pruning activations `act_new_e` from pruned `(W_gate, W_up)`,
         refit `W_down` closed-form against exact teacher expert output (absorbing dropped channels +
         gate/up pruning error!), then run exact OBS pruning on `W_down` with `U_{act_new, e}`!
      7. Optional variance/norm-preserving scaling (`norm_ratio -> 1.000`).
    """
    t0 = time.perf_counter()
    do_gpu = bool(use_gpu) and HAS_MLX and (sw_orig is not None or W_gate_all is not None)
    is_int8_x = isinstance(X, tuple) and len(X) == 2

    if sw_orig is not None:
        E = int(sw_orig.gate_proj.weight.shape[0])
        C = int(sw_orig.gate_proj.weight.shape[1])
        D = int(X[0].shape[1] if is_int8_x else X.shape[1])
    else:
        assert W_gate_all is not None and W_up_all is not None and W_down_all is not None
        E, C, D = int(W_gate_all.shape[0]), int(W_gate_all.shape[1]), int(W_gate_all.shape[2])

    N = int(topk_idx.shape[0])
    K_top = int(topk_idx.shape[1])

    # Normalize W_down_all layout to (E, C, D) if supplied densely
    W_down_ecd: Optional[np.ndarray] = None
    if W_down_all is not None:
        if W_down_all.shape == (E, D, C):
            W_down_ecd = np.swapaxes(W_down_all, 1, 2).astype(np.float32, copy=False)
        elif W_down_all.shape == (E, C, D):
            W_down_ecd = W_down_all.astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unexpected W_down_all shape {W_down_all.shape} for (E={E}, C={C}, D={D})")

    # Token weights w_t >= 0 -> sqrt_w_t
    if tok_weights is not None:
        tw_np = np.maximum(np.asarray(tok_weights, dtype=np.float64).reshape(N), 0.0)
        sqrt_tw = np.sqrt(tw_np).astype(np.float32)
    else:
        tw_np = np.ones(N, dtype=np.float64)
        sqrt_tw = np.ones(N, dtype=np.float32)

    # 1. Unpack X ONCE on GPU & compute exact H_x + U_x (or reuse precomputed_hx!)
    if do_gpu:
        if precomputed_hx is not None:
            hx_res = precomputed_hx
            X_work = (
                _unpack_int8_g64_mlx(X[0], X[1], out_dtype=mx.bfloat16)
                if is_int8_x
                else (X.astype(mx.bfloat16) if isinstance(X, mx.array) else mx.array(np.asarray(X, dtype=np.float32), dtype=mx.bfloat16))
            )
            mx.eval(X_work)
        else:
            X_f32 = (
                _unpack_int8_g64_mlx(X[0], X[1], out_dtype=mx.float32)
                if is_int8_x
                else (X.astype(mx.float32) if isinstance(X, mx.array) else mx.array(np.asarray(X, dtype=np.float32)))
            )
            X_work = X_f32.astype(mx.bfloat16)
            mx.eval(X_f32, X_work)
            hx_res = compute_obs_hessian_and_inv_fast(
                X_f32, weights=tw_np, damp=damp_x, return_H_inv=False, return_U=True, use_gpu=True
            )
            del X_f32
    else:
        hx_res = (
            precomputed_hx
            if precomputed_hx is not None
            else compute_obs_hessian_and_inv_fast(
                X, weights=tw_np, damp=damp_x, return_H_inv=False, return_U=True, use_gpu=False
            )
        )
        X_work = unpack_int8_g64_np(X[0], X[1]).astype(np.float64) if is_int8_x else np.asarray(X, dtype=np.float64)

    # Sort all active routes by expert ID once so every expert's tokens are contiguous!
    idx_i32 = np.asarray(topk_idx, dtype=np.int32)
    w_f32 = np.asarray(topk_w, dtype=np.float32)
    active_r = w_f32 > 0.0
    t_all, k_all = np.nonzero(active_r)
    t_all = t_all.astype(np.int32)
    e_all = idx_i32[t_all, k_all]
    w_eff_all = (w_f32[t_all, k_all] * sqrt_tw[t_all]).astype(np.float32)  # weighted by p_{t,e} * sqrt(w_t)

    order = np.argsort(e_all, kind="stable")
    t_s = t_all[order]
    e_s = e_all[order]
    w_s = w_eff_all[order]
    cnts = np.bincount(e_s, minlength=E)
    ends = np.cumsum(cnts)
    starts = ends - cnts

    # 2-3. Compute exact per-expert H_{act, e} (E, C, C) & 2nd-order channel scores
    #      (FAST-SKIPPED cleanly if `drop_mask` or `precomputed_channel_scores` is supplied!)
    skip_full_ch_stage = (drop_mask is not None) or (precomputed_channel_scores is not None)
    if skip_full_ch_stage:
        base_sc = (
            np.asarray(precomputed_channel_scores, dtype=np.float32)
            if precomputed_channel_scores is not None
            else (~np.asarray(drop_mask, dtype=bool)).astype(np.float32)
        )
        score_obs = base_sc
        score_energy = base_sc
        channel_spectrum = compute_obs_spectrum_curve(base_sc.astype(np.float64) ** 2, n_points=64)
    else:
        H_act_all = np.zeros((E, C, C), dtype=np.float32)
        dn_sq = np.zeros((E, C), dtype=np.float64)

        if do_gpu and sw_orig is not None:
            from .hyper_select import _compute_down_pullback_norms_mlx

            dn_sq = _compute_down_pullback_norms_mlx(sw_orig, G_pull)
            g_mod, u_mod = sw_orig.gate_proj, sw_orig.up_proj
            g_fmt = dict(bits=int(g_mod.bits), group_size=int(g_mod.group_size), mode=str(g_mod.mode))
            u_fmt = dict(bits=int(u_mod.bits), group_size=int(u_mod.group_size), mode=str(u_mod.mode))
            x_3d = X_work[:, None, :]

            # Process 32 experts per chunk via 1-shot sorted gather_qmm -> ZERO Python loop over tokens!
            for lo_e in range(0, E, 32):
                hi_e = min(E, lo_e + 32)
                r0, r1 = int(starts[lo_e]), int(ends[hi_e - 1])
                if r1 <= r0:
                    continue
                t_ch = mx.array(t_s[r0:r1], dtype=mx.uint32)
                e_ch = mx.array(e_s[r0:r1], dtype=mx.uint32)
                w_ch = mx.array(w_s[r0:r1], dtype=mx.float32)[:, None]

                g_c = mx.gather_qmm(
                    x_3d, g_mod.weight, g_mod.scales, g_mod.biases,
                    lhs_indices=t_ch, rhs_indices=e_ch, transpose=True, sorted_indices=True, **g_fmt,
                ).squeeze(-2).astype(mx.float32)
                u_c = mx.gather_qmm(
                    x_3d, u_mod.weight, u_mod.scales, u_mod.biases,
                    lhs_indices=t_ch, rhs_indices=e_ch, transpose=True, sorted_indices=True, **u_fmt,
                ).squeeze(-2).astype(mx.float32)
                a_c = (g_c * mx.sigmoid(g_c) * u_c) * w_ch

                h_parts = []
                h_eids = []
                for ex in range(lo_e, hi_e):
                    p0, p1 = int(starts[ex]) - r0, int(ends[ex]) - r0
                    if p1 <= p0:
                        continue
                    ae = a_c[p0:p1]
                    h_parts.append(ae.T @ ae)
                    h_eids.append(ex)
                if h_parts:
                    mx.eval(*h_parts)
                    for ex, hp in zip(h_eids, h_parts):
                        H_act_all[ex] = np.asarray(hp, dtype=np.float32)
                del g_c, u_c, a_c, h_parts
        else:
            assert W_gate_all is not None and W_up_all is not None and W_down_ecd is not None
            if G_pull is not None:
                G64 = np.asarray(G_pull, dtype=np.float64)
                dn_sq = np.maximum(np.einsum("ecd,df,ecf->ec", W_down_ecd.astype(np.float64), G64, W_down_ecd.astype(np.float64)), 0.0)
            else:
                dn_sq = np.sum(W_down_ecd.astype(np.float64) ** 2, axis=-1)

            if do_gpu:
                Wg_mx = mx.array(W_gate_all.astype(np.float32), dtype=mx.bfloat16)
                Wu_mx = mx.array(W_up_all.astype(np.float32), dtype=mx.bfloat16)
                h_parts, h_eids = [], []
                for ex in range(E):
                    r0, r1 = int(starts[ex]), int(ends[ex])
                    if r1 <= r0:
                        continue
                    xs = X_work[mx.array(t_s[r0:r1], dtype=mx.int32)]
                    ws = mx.array(w_s[r0:r1], dtype=mx.float32)[:, None]
                    gv = (xs @ Wg_mx[ex].T).astype(mx.float32)
                    uv = (xs @ Wu_mx[ex].T).astype(mx.float32)
                    ae = (gv * mx.sigmoid(gv) * uv) * ws
                    h_parts.append(ae.T @ ae)
                    h_eids.append(ex)
                if h_parts:
                    mx.eval(*h_parts)
                    for ex, hp in zip(h_eids, h_parts):
                        H_act_all[ex] = np.asarray(hp, dtype=np.float32)
            else:
                for ex in range(E):
                    r0, r1 = int(starts[ex]), int(ends[ex])
                    if r1 <= r0:
                        continue
                    xs = X_work[t_s[r0:r1]]
                    ws = w_s[r0:r1].astype(np.float64)[:, None]
                    gv = xs @ W_gate_all[ex].astype(np.float64).T
                    uv = xs @ W_up_all[ex].astype(np.float64).T
                    sig = 1.0 / (1.0 + np.exp(-np.clip(gv, -40.0, 40.0)))
                    ae = (gv * sig * uv) * ws
                    H_act_all[ex] = (ae.T @ ae).astype(np.float32)

        # 3. Exact 2nd-order OBS channel scores across ALL E experts in parallel (~120 ms for 256x512x512!)
        _, diag_inv_act = compute_batched_U_from_H_cpu(H_act_all, damp=damp_act, dtype=np.float32)
        diag_H_act = np.maximum(np.diagonal(H_act_all, axis1=1, axis2=2).astype(np.float64), 0.0)
        score_energy = np.sqrt(np.maximum(diag_H_act * dn_sq, 0.0)).astype(np.float32)
        obs_ch_loss_sq = np.where(diag_inv_act > 1e-18, dn_sq / np.maximum(diag_inv_act, 1e-18), 0.0)
        obs_ch_loss_sq = np.where(diag_H_act > 1e-18, obs_ch_loss_sq, 0.0)
        score_obs = np.sqrt(np.maximum(obs_ch_loss_sq, 0.0)).astype(np.float32)
        channel_spectrum = compute_obs_spectrum_curve(obs_ch_loss_sq, n_points=64)

    # 4. Channel selection (honoring min_ch_per_expert zero-dead floor!)
    if drop_mask is not None:
        drop_l = np.asarray(drop_mask, dtype=bool)
    else:
        sel_sc = score_obs if channel_selector == "obs" else score_energy
        drop_l = _select_channels_from_scores_np(
            sel_sc,
            keep_channels_total=keep_channels_total,
            channel_tau=channel_tau,
            min_ch_per_expert=min_ch_per_expert,
        )

    keep_l = ~drop_l
    live_mask = keep_l.any(axis=1)
    live_ids = np.flatnonzero(live_mask).astype(np.int32)
    E_live = int(len(live_ids))
    counts = keep_l[live_ids].sum(axis=1).astype(np.int32)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
    total_keep = int(offsets[-1])
    ch_ids_by_slot = [np.flatnonzero(keep_l[ex]).astype(np.int32) for ex in live_ids]

    # Gather initial (W_gate_keep, W_up_keep, W_down_keep) for ONLY surviving channels!
    # GPU FAST PATH: slice quantized gate/up rows FIRST before dequantizing (~13x less dequant, ZERO CPU round-trip!)
    W_g_keep_mx = W_u_keep_mx = W_d_keep_mx = None
    W_d_orig_all_bf = None
    if do_gpu and sw_orig is not None:
        from .hardware_profile import get_hardware_profile
        g_mod, u_mod, d_mod = sw_orig.gate_proj, sw_orig.up_proj, sw_orig.down_proj
        if total_keep > 0:
            flat_keep_np = np.concatenate([int(ex) * C + ch_ids_by_slot[sl] for sl, ex in enumerate(live_ids)]).astype(np.int32)
            fk_mx = mx.array(flat_keep_np, dtype=mx.int32)
            W_g_keep_mx = mx.dequantize(
                g_mod.weight.reshape(E * C, -1)[fk_mx],
                g_mod.scales.reshape(E * C, -1)[fk_mx],
                g_mod.biases.reshape(E * C, -1)[fk_mx],
                group_size=g_mod.group_size, bits=g_mod.bits, mode=g_mod.mode, dtype=mx.float32,
            )
            W_u_keep_mx = mx.dequantize(
                u_mod.weight.reshape(E * C, -1)[fk_mx],
                u_mod.scales.reshape(E * C, -1)[fk_mx],
                u_mod.biases.reshape(E * C, -1)[fk_mx],
                group_size=u_mod.group_size, bits=u_mod.bits, mode=u_mod.mode, dtype=mx.float32,
            )
            # On 48 GB Studio, dequantize all 256 experts' down_proj ONCE in bf16 (512 MB) and reuse for algebraic B_e!
            if get_hardware_profile().keep_parent_resident and E_live == E:
                W_d_orig_all_bf = mx.swapaxes(
                    mx.dequantize(
                        d_mod.weight, d_mod.scales, d_mod.biases,
                        group_size=d_mod.group_size, bits=d_mod.bits, mode=d_mod.mode, dtype=mx.bfloat16,
                    ), -1, -2,
                )  # (E, C, D) bf16
                W_d_keep_mx = W_d_orig_all_bf.reshape(E * C, D)[fk_mx].astype(mx.float32)
                mx.eval(W_g_keep_mx, W_u_keep_mx, W_d_keep_mx, W_d_orig_all_bf)
            else:
                d_gpu_parts: List[Any] = []
                for st in range(0, E_live, 64):
                    ed_e = min(E_live, st + 64)
                    sub_e = mx.array(live_ids[st:ed_e], dtype=mx.int32)
                    dm = mx.swapaxes(
                        mx.dequantize(
                            d_mod.weight[sub_e], d_mod.scales[sub_e], d_mod.biases[sub_e],
                            group_size=d_mod.group_size, bits=d_mod.bits, mode=d_mod.mode, dtype=mx.float32,
                        ), -1, -2,
                    )
                    loc_flat = np.concatenate([j * C + ch_ids_by_slot[st + j] for j in range(ed_e - st)]).astype(np.int32)
                    d_sl_mx = dm.reshape((ed_e - st) * C, D)[mx.array(loc_flat, dtype=mx.int32)]
                    mx.eval(d_sl_mx)
                    d_gpu_parts.append(d_sl_mx)
                    del dm
                W_d_keep_mx = mx.concatenate(d_gpu_parts, axis=0)
                mx.eval(W_g_keep_mx, W_u_keep_mx, W_d_keep_mx)
                del d_gpu_parts
            W_d_keep = None if return_gpu_weights else np.asarray(W_d_keep_mx, dtype=np.float32)
        else:
            W_g_keep_mx = mx.zeros((0, D), dtype=mx.float32)
            W_u_keep_mx = mx.zeros((0, D), dtype=mx.float32)
            W_d_keep_mx = mx.zeros((0, D), dtype=mx.float32)
            W_d_keep = np.zeros((0, D), dtype=np.float32)
        W_g_keep = W_u_keep = None
    elif sw_orig is not None:
        g_parts, u_parts, d_parts = [], [], []
        g_mod, u_mod, d_mod = sw_orig.gate_proj, sw_orig.up_proj, sw_orig.down_proj
        for st in range(0, E_live, 32):
            sub_slots = list(range(st, min(E_live, st + 32)))
            sub_e = mx.array(live_ids[st : min(E_live, st + 32)], dtype=mx.int32)
            gm = mx.dequantize(g_mod.weight[sub_e], g_mod.scales[sub_e], g_mod.biases[sub_e], group_size=g_mod.group_size, bits=g_mod.bits, mode=g_mod.mode).astype(mx.float32)
            um = mx.dequantize(u_mod.weight[sub_e], u_mod.scales[sub_e], u_mod.biases[sub_e], group_size=u_mod.group_size, bits=u_mod.bits, mode=u_mod.mode).astype(mx.float32)
            dm = mx.swapaxes(mx.dequantize(d_mod.weight[sub_e], d_mod.scales[sub_e], d_mod.biases[sub_e], group_size=d_mod.group_size, bits=d_mod.bits, mode=d_mod.mode), -1, -2).astype(mx.float32)
            mx.eval(gm, um, dm)
            g_np, u_np, d_np = np.asarray(gm, dtype=np.float32), np.asarray(um, dtype=np.float32), np.asarray(dm, dtype=np.float32)
            for j_loc, sl in enumerate(sub_slots):
                c_ids = ch_ids_by_slot[sl]
                g_parts.append(g_np[j_loc, c_ids])
                u_parts.append(u_np[j_loc, c_ids])
                d_parts.append(d_np[j_loc, c_ids])
            del gm, um, dm
        W_g_keep = np.concatenate(g_parts, axis=0) if g_parts else np.zeros((0, D), dtype=np.float32)
        W_u_keep = np.concatenate(u_parts, axis=0) if u_parts else np.zeros((0, D), dtype=np.float32)
        W_d_keep = np.concatenate(d_parts, axis=0) if d_parts else np.zeros((0, D), dtype=np.float32)
    else:
        W_g_keep = np.concatenate([W_gate_all[ex, ch_ids_by_slot[sl]] for sl, ex in enumerate(live_ids)], axis=0).astype(np.float32) if E_live else np.zeros((0, D), dtype=np.float32)
        W_u_keep = np.concatenate([W_up_all[ex, ch_ids_by_slot[sl]] for sl, ex in enumerate(live_ids)], axis=0).astype(np.float32) if E_live else np.zeros((0, D), dtype=np.float32)
        W_d_keep = np.concatenate([W_down_ecd[ex, ch_ids_by_slot[sl]] for sl, ex in enumerate(live_ids)], axis=0).astype(np.float32) if E_live else np.zeros((0, D), dtype=np.float32)

    # 5. Vectorized OBS on [W_gate_keep; W_up_keep] using shared U_x (stays 100% GPU-resident!)
    gu_spectrum: Optional[OBSSpectrumCurve] = None
    nnz_gu = 2 * total_keep * D
    W_g_new_mx = W_u_new_mx = None
    W_g_new_bf = W_u_new_bf = None
    if total_keep > 0 and (density_gu is not None or threshold_lambda_gu is not None):
        W_gu_in = mx.concatenate([W_g_keep_mx, W_u_keep_mx], axis=0) if (W_g_keep_mx is not None) else np.concatenate([W_g_keep, W_u_keep], axis=0)
        eff_gu_blk = max(int(block_size), 256) if (do_gpu and W_g_keep_mx is not None) else int(block_size)
        res_gu = obs_prune_matrix_fast(
            W_gu_in,
            hx_res,
            threshold_lambda=threshold_lambda_gu,
            target_density=density_gu,
            block_size=eff_gu_blk,
            return_loss_curve=bool(compute_weight_spectra),
            use_gpu=do_gpu,
            return_numpy=(W_g_keep_mx is None),
        )
        gu_spectrum = res_gu.loss_curve
        nnz_gu = res_gu.nnz_kept
        if W_g_keep_mx is not None:
            W_gu_mx = res_gu.W_pruned
            W_g_new_mx = W_gu_mx[:total_keep]
            W_u_new_mx = W_gu_mx[total_keep:]
            W_g_new_bf = W_g_new_mx.astype(mx.bfloat16)
            W_u_new_bf = W_u_new_mx.astype(mx.bfloat16)
            mx.eval(W_g_new_bf, W_u_new_bf)
            W_g_new = None if return_gpu_weights else np.asarray(W_g_new_mx, dtype=np.float32)
            W_u_new = None if return_gpu_weights else np.asarray(W_u_new_mx, dtype=np.float32)
            del W_gu_in, W_gu_mx, W_g_keep_mx, W_u_keep_mx
        else:
            W_gu_p = np.asarray(res_gu.W_pruned, dtype=np.float32)
            W_g_new = W_gu_p[:total_keep].copy()
            W_u_new = W_gu_p[total_keep:].copy()
            del W_gu_in, W_gu_p
    else:
        if W_g_keep_mx is not None:
            W_g_new_mx = W_g_keep_mx
            W_u_new_mx = W_u_keep_mx
            W_g_new_bf = W_g_keep_mx.astype(mx.bfloat16)
            W_u_new_bf = W_u_keep_mx.astype(mx.bfloat16)
            mx.eval(W_g_new_bf, W_u_new_bf)
            W_g_new = None if return_gpu_weights else np.asarray(W_g_keep_mx, dtype=np.float32)
            W_u_new = None if return_gpu_weights else np.asarray(W_u_keep_mx, dtype=np.float32)
            if total_keep > 0 and compute_weight_spectra:
                inv_d_x = mx.array(np.where(hx_res.diag_inv > 1e-18, 1.0 / np.maximum(hx_res.diag_inv, 1e-18), 0.0).astype(np.float32))
                s_gu_mx = mx.concatenate([W_g_keep_mx * W_g_keep_mx, W_u_keep_mx * W_u_keep_mx], axis=0) * inv_d_x[None, :]
                gu_spectrum = compute_obs_spectrum_curve(s_gu_mx, n_points=64)
                del s_gu_mx
            del W_g_keep_mx, W_u_keep_mx
        else:
            W_g_new = W_g_keep.copy()
            W_u_new = W_u_keep.copy()
            if total_keep > 0 and compute_weight_spectra:
                inv_d_x = np.where(hx_res.diag_inv > 1e-18, 1.0 / np.maximum(hx_res.diag_inv, 1e-18), 0.0)
                s_gu = np.concatenate([W_g_new * W_g_new, W_u_new * W_u_new], axis=0) * inv_d_x[None, :].astype(np.float32)
                gu_spectrum = compute_obs_spectrum_curve(s_gu, n_points=64)

    # 6. Coupled Stage: compute exact teacher target & post-prune activations act_new_e!
    Y_star = np.zeros((0, 0), dtype=np.float64)
    Y_pre = np.zeros((0, 0), dtype=np.float64)
    Y_post = np.zeros((0, 0), dtype=np.float64)
    W_d_new = None if (do_gpu and sw_orig is not None and return_gpu_weights) else (W_d_keep.copy() if W_d_keep is not None else np.zeros((total_keep, D), dtype=np.float32))
    W_d_new_mx = None
    dn_scores_parts: List[np.ndarray] = []
    nnz_dn = total_keep * D
    do_dn_prune = (density_dn is not None and float(density_dn) < 1.0) or (threshold_lambda_dn is not None)

    e2slot = np.full(E, -1, dtype=np.int32)
    e2slot[live_ids] = np.arange(E_live, dtype=np.int32)

    # Per-expert retained-knowledge telemetry `(E,)` (exact zero-overhead identity!)
    y_parent_norm_sq = np.zeros(E, dtype=np.float64)
    y_orig_norm_sq = np.zeros(E, dtype=np.float64)
    y_post_norm_sq = np.zeros(E, dtype=np.float64)
    dot_orig_post = np.zeros(E, dtype=np.float64)
    n_tok_e = (ends - starts).astype(np.int32)
    n_ch_e = keep_l.sum(axis=1).astype(np.int32)

    use_algebraic_gpu_turbo = (
        do_gpu
        and (sw_orig is not None)
        and (Q_trivia is None)
        and (not compute_weight_spectra)
        and (scale_mode in ("global_norm", "ols_cosine"))
    )
    gpu_norms_ready = False
    ys_norm = 0.0
    yp_norm = 0.0
    rel_raw = 0.0
    dot_ys_yp = 0.0
    rel_post_gpu = None
    gamma_applied = 1.0
    per_expert_gamma = np.ones(E, dtype=np.float32)

    if use_algebraic_gpu_turbo:
        # STUDIO TURBO ZERO-COPY ALGEBRAIC GPU PATH:
        #   - 1-shot fused parent [gate; up] gather_qmm (2x faster than separate g + u!)
        #   - Exact algebraic RHS: B_e = (A_stu^T @ A_orig) @ W_dn_orig (eliminates 227ms/L d_mod gather_qmm!)
        #   - 1-shot batched MLX CPU-stream Cholesky + 1-Chol-Rev (~8 ms for 256 experts!)
        #   - 100% GPU-resident W_g, W_u, W_d + GPU log-histogram tau (0 GB GPU<->CPU copies!)
        #   - Stratified <=4096-token GPU norm/rel check (0 bytes downloaded to CPU!)
        d_mod = sw_orig.down_proj
        if precomputed_a_orig_sorted is None:
            gu_w_p, gu_s_p, gu_b_p, gu_fmt_p = _get_fused_parent_gu_mlx(sw_orig)
        else:
            gu_w_p = gu_s_p = gu_b_p = gu_fmt_p = None
        x_3d = X_work[:, None, :]
        W_d_keep_f32_mx = W_d_keep_mx if W_d_keep_mx is not None else mx.array(W_d_keep, dtype=mx.float32)
        W_d_new_mx = mx.array(W_d_keep_f32_mx)
        nnz_dn_acc = 0
        tcm_mx = mx.array(np.asarray(target_channel_mask, dtype=np.float32), dtype=mx.float32) if target_channel_mask is not None else None

        # Stratified <=4096 token subset for exact global norm ratio & rel_raw / rel_post on GPU
        eval_stride = max(1, N // 4096)
        n_ev = (N + eval_stride - 1) // eval_stride
        Y_star_ev = mx.zeros((n_ev, D), dtype=mx.float32)
        Y_pre_ev = mx.zeros((n_ev, D), dtype=mx.float32)
        Y_post_ev = mx.zeros((n_ev, D), dtype=mx.float32)

        # Account for dead routed experts on the stratified eval subset only
        dead_routed_e = [ex for ex in range(E) if int(e2slot[ex]) < 0 and int(ends[ex]) > int(starts[ex])]
        if dead_routed_e:
            t_d = np.concatenate([t_s[int(starts[ex]) : int(ends[ex])] for ex in dead_routed_e]).astype(np.int32)
            e_d = np.concatenate([e_s[int(starts[ex]) : int(ends[ex])] for ex in dead_routed_e]).astype(np.int32)
            w_d = np.concatenate([w_s[int(starts[ex]) : int(ends[ex])] for ex in dead_routed_e]).astype(np.float32)
            ev_m = (t_d % eval_stride) == 0
            if np.any(ev_m):
                t_dm = mx.array(t_d[ev_m], dtype=mx.uint32)
                t_de = mx.array((t_d[ev_m] // eval_stride), dtype=mx.int32)
                e_dm = mx.array(e_d[ev_m], dtype=mx.uint32)
                w_dm = mx.array(w_d[ev_m], dtype=mx.float32)[:, None]
                gu_d = mx.gather_qmm(x_3d, gu_w_p, gu_s_p, gu_b_p, lhs_indices=t_dm, rhs_indices=e_dm, transpose=True, sorted_indices=True, **gu_fmt_p).squeeze(-2).astype(mx.float32)
                g_d, u_d = mx.split(gu_d, 2, axis=-1)
                a_df = (g_d * mx.sigmoid(g_d) * u_d) * w_dm
                if tcm_mx is not None:
                    a_df = a_df * tcm_mx[e_dm]
                d_fmt = dict(bits=int(d_mod.bits), group_size=int(d_mod.group_size), mode=str(d_mod.mode))
                y_d = mx.gather_qmm(a_df.astype(mx.bfloat16)[:, None, :], d_mod.weight, d_mod.scales, d_mod.biases, lhs_indices=mx.arange(int(t_dm.size), dtype=mx.uint32), rhs_indices=e_dm, transpose=True, sorted_indices=True, **d_fmt).squeeze(-2).astype(mx.float32)
                Y_star_ev = Y_star_ev.at[t_de].add(y_d)

        for sl, ex in enumerate(live_ids):
            if int(ends[ex]) <= int(starts[ex]):
                nnz_dn_acc += int(offsets[sl + 1] - offsets[sl]) * D

        bk_groups: Dict[int, List[Tuple[int, int]]] = {}
        for sl, ex in enumerate(live_ids):
            if int(ends[ex]) <= int(starts[ex]):
                continue
            ce = int(offsets[sl + 1] - offsets[sl])
            wb_key = 64 if ce <= 64 else (192 if ce <= 192 else (352 if ce <= 352 else C))
            bk_groups.setdefault(wb_key, []).append((int(ex), int(sl)))

        for wb_key in sorted(bk_groups.keys()):
            pairs_all = bk_groups[wb_key]
            max_eb = 64 if wb_key > 192 else 128
            for sb in range(0, len(pairs_all), max_eb):
                sub_pairs = pairs_all[sb : sb + max_eb]
                eb = len(sub_pairs)
                ces_b = [int(offsets[sl + 1] - offsets[sl]) for _, sl in sub_pairs]
                wb = max(ces_b)
                uniform_ce = all(c == wb for c in ces_b)

                t_parts, e_parts, w_parts, c_parts = [], [], [], []
                loc_st = np.zeros(eb, dtype=np.int32)
                loc_ed = np.zeros(eb, dtype=np.int32)
                pos_r = 0
                src_ch_parts, dst_g_parts, dst_u_parts, dst_d_parts = [], [], [], []
                e_ids_chunk = np.zeros(eb, dtype=np.int32)
                for bi, (ex, sl) in enumerate(sub_pairs):
                    e_ids_chunk[bi] = ex
                    r0, r1 = int(starts[ex]), int(ends[ex])
                    n_e = r1 - r0
                    t_parts.append(t_s[r0:r1])
                    e_parts.append(e_s[r0:r1])
                    w_parts.append(w_s[r0:r1])
                    c_parts.append(np.full(n_e, bi, dtype=np.uint32))
                    loc_st[bi] = pos_r
                    pos_r += n_e
                    loc_ed[bi] = pos_r
                    s_o, ed_o = int(offsets[sl]), int(offsets[sl + 1])
                    ce = ed_o - s_o
                    src_ch_parts.append(np.arange(s_o, ed_o, dtype=np.int32))
                    dst_g_parts.append(np.arange(bi * 2 * wb, bi * 2 * wb + ce, dtype=np.int32))
                    dst_u_parts.append(np.arange(bi * 2 * wb + wb, bi * 2 * wb + wb + ce, dtype=np.int32))
                    dst_d_parts.append(np.arange(bi * wb, bi * wb + ce, dtype=np.int32))

                t_np_ch = np.concatenate(t_parts)
                t_ch = mx.array(t_np_ch, dtype=mx.uint32)
                e_ch = mx.array(np.concatenate(e_parts), dtype=mx.uint32)
                w_ch = mx.array(np.concatenate(w_parts), dtype=mx.float32)[:, None]
                c_ch = mx.array(np.concatenate(c_parts), dtype=mx.uint32)
                src_mx = mx.array(np.concatenate(src_ch_parts), dtype=mx.int32)
                dst_g_mx = mx.array(np.concatenate(dst_g_parts), dtype=mx.int32)
                dst_u_mx = mx.array(np.concatenate(dst_u_parts), dtype=mx.int32)
                dst_d_mx = mx.array(np.concatenate(dst_d_parts), dtype=mx.int32)

                # Build W_gu_b_T (eb, D, 2*wb) bf16 & W_d0_b_f32 (eb, wb, D) f32 100% ON GPU!
                W_gu_flat = mx.zeros((eb * 2 * wb, D), dtype=mx.bfloat16)
                W_gu_flat = W_gu_flat.at[dst_g_mx].add(W_g_new_bf[src_mx])
                W_gu_flat = W_gu_flat.at[dst_u_mx].add(W_u_new_bf[src_mx])
                W_gu_b_T = mx.swapaxes(W_gu_flat.reshape(eb, 2 * wb, D), 1, 2)

                W_d0_flat = mx.zeros((eb * wb, D), dtype=mx.float32)
                W_d0_flat = W_d0_flat.at[dst_d_mx].add(W_d_keep_f32_mx[src_mx])
                W_d0_b_f32 = W_d0_flat.reshape(eb, wb, D)

                # 6A-Teacher: reuse cached sorted `a_orig` int8-g64 (~12ms!) OR 1-shot fused [gate; up] gather_qmm!
                if precomputed_a_orig_sorted is not None:
                    aq_all, as_all = precomputed_a_orig_sorted
                    r_slices_q = [aq_all[int(starts[ex]) : int(ends[ex])] for ex, _ in sub_pairs]
                    r_slices_s = [as_all[int(starts[ex]) : int(ends[ex])] for ex, _ in sub_pairs]
                    a_orig_f32 = _unpack_int8_g64_mlx(np.concatenate(r_slices_q, axis=0), np.concatenate(r_slices_s, axis=0), out_dtype=mx.float32)
                    if tcm_mx is not None:
                        a_orig_f32 = a_orig_f32 * tcm_mx[e_ch]
                    a_orig_bf = a_orig_f32.astype(mx.bfloat16)
                else:
                    gu_orig = mx.gather_qmm(x_3d, gu_w_p, gu_s_p, gu_b_p, lhs_indices=t_ch, rhs_indices=e_ch, transpose=True, sorted_indices=True, **gu_fmt_p).squeeze(-2).astype(mx.float32)
                    g_orig, u_orig = mx.split(gu_orig, 2, axis=-1)
                    a_orig_f32 = (g_orig * mx.sigmoid(g_orig) * u_orig) * w_ch
                    if tcm_mx is not None:
                        a_orig_f32 = a_orig_f32 * tcm_mx[e_ch]
                    a_orig_bf = a_orig_f32.astype(mx.bfloat16)

                # 6A-Student: 1 single sorted gather_mm with lhs_indices=t_ch (ZERO 1.07 GB X_work[t_ch] copy!)
                gu_n = mx.gather_mm(x_3d, W_gu_b_T, lhs_indices=t_ch, rhs_indices=c_ch, sorted_indices=True).squeeze(-2).astype(mx.float32)
                gv_n, uv_n = mx.split(gu_n, 2, axis=-1)
                an_f32 = (gv_n * mx.sigmoid(gv_n) * uv_n) * w_ch
                an_bf = an_f32.astype(mx.bfloat16)

                # Exact algebraic Grams H_b (eb, wb, wb) and cross-Grams C_b (eb, wb, C)!
                H_list = [(an_bf[int(loc_st[bi]) : int(loc_ed[bi])].T @ an_bf[int(loc_st[bi]) : int(loc_ed[bi])]).astype(mx.float32) for bi in range(eb)]
                C_list = [(an_bf[int(loc_st[bi]) : int(loc_ed[bi])].T @ a_orig_bf[int(loc_st[bi]) : int(loc_ed[bi])]).astype(mx.float32) for bi in range(eb)]
                H_b_mx = mx.stack(H_list, axis=0)
                C_b_mx = mx.stack(C_list, axis=0)

                e_ids_mx = mx.array(e_ids_chunk, dtype=mx.int32)
                if W_d_orig_all_bf is not None:
                    W_d_orig_b = W_d_orig_all_bf[e_ids_mx]  # (eb, C, D) bf16, 0 dequant!
                else:
                    W_d_orig_b = mx.swapaxes(
                        mx.dequantize(
                            d_mod.weight[e_ids_mx], d_mod.scales[e_ids_mx], d_mod.biases[e_ids_mx],
                            group_size=d_mod.group_size, bits=d_mod.bits, mode=d_mod.mode, dtype=mx.bfloat16,
                        ), -1, -2,
                    )
                # Exact associativity: B_b = (A_stu^T @ A_orig) @ W_dn_orig!
                B_b_mx = mx.matmul(C_b_mx.astype(mx.bfloat16), W_d_orig_b).astype(mx.float32)

                # 6B: 1-shot batched MLX CPU-stream Cholesky + 1-Chol-Rev (~8 ms for 256 experts!)
                G_inv_mx, U_b_mx, inv_diag_u_mx = _batched_cho_inv_and_rev_u_mlx(
                    H_b_mx,
                    ces_b,
                    coupled_down_refit=coupled_down_refit,
                    down_refit_alpha=down_refit_alpha,
                    need_u=do_dn_prune,
                    damp_act=damp_act,
                )
                if coupled_down_refit and G_inv_mx is not None:
                    W_ref_b_mx = W_d0_b_f32 + mx.matmul(G_inv_mx, B_b_mx - mx.matmul(H_b_mx, W_d0_b_f32))
                else:
                    W_ref_b_mx = W_d0_b_f32

                # 6C: 100% GPU-resident Batched Metal OBS (0 CPU weight download!)
                if do_dn_prune:
                    if threshold_lambda_dn is not None:
                        tau_vec_b = np.full(eb, float(threshold_lambda_dn), dtype=np.float32)
                        use_tau_b = True
                    elif (not uniform_ce) and (density_dn is not None):
                        tau_vec_b = _gpu_per_expert_tau_mlx(W_ref_b_mx, inv_diag_u_mx, ces_b, float(density_dn))
                        use_tau_b = True
                    else:
                        tau_vec_b = None
                        use_tau_b = False

                    Q_b_mx, M_b_mx, _, _ = obs_prune_batched_fast(
                        mx.swapaxes(W_ref_b_mx, 1, 2),
                        U_b_mx,
                        threshold_lambda=(tau_vec_b if use_tau_b else None),
                        target_density=(None if use_tau_b else density_dn),
                        block_size=min(64, wb),
                        use_gpu=True,
                        return_numpy=False,
                    )
                    W_fin_b_mx = mx.swapaxes(Q_b_mx, 1, 2)  # (eb, wb, D)
                    # Count nnz strictly on valid channels [0:ce] on GPU!
                    valid_ch_m = (mx.arange(wb, dtype=mx.int32)[None, :] < mx.array(np.asarray(ces_b, dtype=np.int32))[:, None])[:, None, :]
                    nnz_chunk_mx = mx.sum((M_b_mx & valid_ch_m).astype(mx.uint32))
                else:
                    W_fin_b_mx = W_ref_b_mx
                    nnz_chunk_mx = None

                # Scatter W_fin_b_mx straight into W_d_new_mx on GPU!
                W_d_new_mx = W_d_new_mx.at[src_mx].add(W_fin_b_mx.reshape(eb * wb, D)[dst_d_mx] - W_d_new_mx[src_mx])

                # 6D: Stratified <=4096-token GPU norm/rel check (8x fewer routes, 0 CPU copy!)
                ev_pos = np.flatnonzero((t_np_ch % eval_stride) == 0).astype(np.int32)
                if len(ev_pos) > 0:
                    ev_pos_mx = mx.array(ev_pos, dtype=mx.int32)
                    t_ev_dst = mx.array((t_np_ch[ev_pos] // eval_stride), dtype=mx.int32)
                    c_ev = c_ch[ev_pos_mx]
                    a_orig_ev = a_orig_bf[ev_pos_mx]
                    an_ev = an_bf[ev_pos_mx]
                    y_orig_ev = mx.gather_mm(a_orig_ev[:, None, :], W_d_orig_b, rhs_indices=c_ev, sorted_indices=True).squeeze(-2).astype(mx.float32)
                    y_pre_ev = mx.gather_mm(an_ev[:, None, :], W_d0_b_f32.astype(mx.bfloat16), rhs_indices=c_ev, sorted_indices=True).squeeze(-2).astype(mx.float32)
                    y_post_ev = mx.gather_mm(an_ev[:, None, :], W_fin_b_mx.astype(mx.bfloat16), rhs_indices=c_ev, sorted_indices=True).squeeze(-2).astype(mx.float32)
                    Y_star_ev = Y_star_ev.at[t_ev_dst].add(y_orig_ev)
                    Y_pre_ev = Y_pre_ev.at[t_ev_dst].add(y_pre_ev)
                    Y_post_ev = Y_post_ev.at[t_ev_dst].add(y_post_ev)

                # Exact per-expert algebraic telemetry on GPU (tiny (eb,) vector!)
                yp_sq_e_mx = mx.sum(mx.matmul(H_b_mx, W_fin_b_mx) * W_fin_b_mx, axis=(1, 2))
                dot_e_mx = mx.sum(B_b_mx * W_fin_b_mx, axis=(1, 2))
                eval_list_c = [W_d_new_mx, Y_star_ev, Y_pre_ev, Y_post_ev, yp_sq_e_mx, dot_e_mx]
                if nnz_chunk_mx is not None:
                    eval_list_c.append(nnz_chunk_mx)
                mx.eval(*eval_list_c)
                if nnz_chunk_mx is not None:
                    nnz_dn_acc += int(nnz_chunk_mx.item())
                else:
                    nnz_dn_acc += sum(ces_b) * D
                yp_e_np = np.asarray(yp_sq_e_mx, dtype=np.float64)
                dt_e_np = np.asarray(dot_e_mx, dtype=np.float64)
                for bi, (ex, _) in enumerate(sub_pairs):
                    y_post_norm_sq[ex] = float(yp_e_np[bi])
                    dot_orig_post[ex] = float(dt_e_np[bi])
                del a_orig_f32, a_orig_bf, gu_n, gv_n, uv_n, an_f32, an_bf, H_list, C_list, H_b_mx, C_b_mx, B_b_mx, W_gu_b_T, W_d0_b_f32, W_ref_b_mx, W_fin_b_mx

        # Compute exact global norms & rel errors 100% on GPU (4 scalar floats!)
        ys_sq_mx = mx.sum(Y_star_ev * Y_star_ev)
        yp_sq_mx = mx.sum(Y_post_ev * Y_post_ev)
        err_pre_sq_mx = mx.sum((Y_star_ev - Y_pre_ev) ** 2)
        dot_sp_mx = mx.sum(Y_star_ev * Y_post_ev)
        mx.eval(ys_sq_mx, yp_sq_mx, err_pre_sq_mx, dot_sp_mx)
        ys_norm = math.sqrt(max(float(ys_sq_mx.item()), 0.0))
        yp_norm = math.sqrt(max(float(yp_sq_mx.item()), 0.0))
        rel_raw = math.sqrt(max(float(err_pre_sq_mx.item()), 0.0)) / max(ys_norm, 1e-12)
        dot_ys_yp = float(dot_sp_mx.item())
        if scale_comp and yp_norm > 1e-12 and ys_norm > 1e-12:
            if scale_mode == "ols_cosine":
                gamma_applied = float(np.clip(dot_ys_yp / (yp_norm * yp_norm), 0.5, 1.6))
            else:
                gamma_applied = float(np.clip(ys_norm / yp_norm, 0.5, 1.6))
            W_d_new_mx = W_d_new_mx * np.float32(gamma_applied)
            per_expert_gamma[:] = gamma_applied
        err_post_sq_mx = mx.sum((Y_star_ev - Y_post_ev * np.float32(gamma_applied)) ** 2)
        mx.eval(W_d_new_mx, err_post_sq_mx)
        rel_post_gpu = math.sqrt(max(float(err_post_sq_mx.item()), 0.0)) / max(ys_norm, 1e-12)
        yp_norm_fin_gpu = yp_norm * gamma_applied
        nnz_dn = nnz_dn_acc
        gpu_norms_ready = True
        if not return_gpu_weights:
            W_d_new = np.asarray(W_d_new_mx, dtype=np.float32)
            if W_g_new is None and W_g_new_mx is not None:
                W_g_new = np.asarray(W_g_new_mx, dtype=np.float32)
            if W_u_new is None and W_u_new_mx is not None:
                W_u_new = np.asarray(W_u_new_mx, dtype=np.float32)
        del Y_star_ev, Y_pre_ev, Y_post_ev, W_d_keep_f32_mx, W_g_new_bf, W_u_new_bf
        if W_d_orig_all_bf is not None:
            del W_d_orig_all_bf
    elif do_gpu and sw_orig is not None:
        if W_g_new is None and W_g_new_mx is not None:
            W_g_new = np.asarray(W_g_new_mx, dtype=np.float32)
        if W_u_new is None and W_u_new_mx is not None:
            W_u_new = np.asarray(W_u_new_mx, dtype=np.float32)
        if W_d_keep is None and W_d_keep_mx is not None:
            W_d_keep = np.asarray(W_d_keep_mx, dtype=np.float32)
            W_d_new = W_d_keep.copy()
        Y_star = np.zeros((N, D), dtype=np.float64)
        Y_pre = np.zeros((N, D), dtype=np.float64)
        Y_post = np.zeros((N, D), dtype=np.float64)
        g_mod, u_mod, d_mod = sw_orig.gate_proj, sw_orig.up_proj, sw_orig.down_proj
        g_fmt = dict(bits=int(g_mod.bits), group_size=int(g_mod.group_size), mode=str(g_mod.mode))
        u_fmt = dict(bits=int(u_mod.bits), group_size=int(u_mod.group_size), mode=str(u_mod.mode))
        d_fmt = dict(bits=int(d_mod.bits), group_size=int(d_mod.group_size), mode=str(d_mod.mode))
        x_3d = X_work[:, None, :]
        W_d_keep_f32_mx = W_d_keep_mx if W_d_keep_mx is not None else mx.array(W_d_keep, dtype=mx.float32)
        W_d_keep_bf = W_d_keep_f32_mx.astype(mx.bfloat16)
        mx.eval(W_d_keep_f32_mx, W_d_keep_bf)
        if W_d_keep_mx is not None:
            del W_d_keep_mx

        Y_star_mx = mx.zeros((N, D), dtype=mx.float32)
        Y_pre_mx = mx.zeros((N, D), dtype=mx.float32)
        Y_post_mx = mx.zeros((N, D), dtype=mx.float32)
        nnz_dn_acc = 0

        tcm_mx = mx.array(np.asarray(target_channel_mask, dtype=np.float32), dtype=mx.float32) if target_channel_mask is not None else None
        Q_tr_mx = mx.array(np.asarray(Q_trivia, dtype=np.float32), dtype=mx.float32) if Q_trivia is not None else None

        # Account for any dead experts (`e2slot < 0`) in Y_star, and any 0-token live experts in nnz_dn_acc
        dead_routed_e = [ex for ex in range(E) if int(e2slot[ex]) < 0 and int(ends[ex]) > int(starts[ex])]
        if dead_routed_e:
            t_d = np.concatenate([t_s[int(starts[ex]) : int(ends[ex])] for ex in dead_routed_e]).astype(np.uint32)
            e_d = np.concatenate([e_s[int(starts[ex]) : int(ends[ex])] for ex in dead_routed_e]).astype(np.uint32)
            w_d = np.concatenate([w_s[int(starts[ex]) : int(ends[ex])] for ex in dead_routed_e]).astype(np.float32)
            t_d_mx = mx.array(t_d, dtype=mx.uint32)
            e_d_mx = mx.array(e_d, dtype=mx.uint32)
            w_d_mx = mx.array(w_d, dtype=mx.float32)[:, None]
            g_o = mx.gather_qmm(x_3d, g_mod.weight, g_mod.scales, g_mod.biases, lhs_indices=t_d_mx, rhs_indices=e_d_mx, transpose=True, sorted_indices=True, **g_fmt).squeeze(-2).astype(mx.float32)
            u_o = mx.gather_qmm(x_3d, u_mod.weight, u_mod.scales, u_mod.biases, lhs_indices=t_d_mx, rhs_indices=e_d_mx, transpose=True, sorted_indices=True, **u_fmt).squeeze(-2).astype(mx.float32)
            a_o_f = (g_o * mx.sigmoid(g_o) * u_o) * w_d_mx
            if tcm_mx is not None:
                a_o_f = a_o_f * tcm_mx[e_d_mx]
            a_o = a_o_f.astype(mx.bfloat16)
            y_o = mx.gather_qmm(a_o[:, None, :], d_mod.weight, d_mod.scales, d_mod.biases, lhs_indices=mx.arange(len(t_d), dtype=mx.uint32), rhs_indices=e_d_mx, transpose=True, sorted_indices=True, **d_fmt).squeeze(-2).astype(mx.float32)
            if Q_tr_mx is not None:
                y_o = y_o - (y_o @ Q_tr_mx) @ Q_tr_mx.T
            Y_star_mx = Y_star_mx.at[t_d_mx].add(y_o)
            mx.eval(Y_star_mx)
            del g_o, u_o, a_o_f, a_o, y_o

        for sl, ex in enumerate(live_ids):
            if int(ends[ex]) <= int(starts[ex]):
                nnz_dn_acc += int(offsets[sl + 1] - offsets[sl]) * D

        # Partition active live experts into <=4 tight width buckets (sorted by original `ex`) ->
        # stream Pass 6A+6B+6C+6D via `mx.gather_mm` + 3D GEMMs (collapses >2,100 Python-loop ops -> ~20!)
        bk_groups: Dict[int, List[Tuple[int, int]]] = {}
        for sl, ex in enumerate(live_ids):
            if int(ends[ex]) <= int(starts[ex]):
                continue
            ce = int(offsets[sl + 1] - offsets[sl])
            wb_key = 64 if ce <= 64 else (192 if ce <= 192 else (352 if ce <= 352 else C))
            bk_groups.setdefault(wb_key, []).append((int(ex), int(sl)))

        for wb_key in sorted(bk_groups.keys()):
            pairs_all = bk_groups[wb_key]
            max_eb = 64 if wb_key > 192 else 128
            for sb in range(0, len(pairs_all), max_eb):
                sub_pairs = pairs_all[sb : sb + max_eb]
                eb = len(sub_pairs)
                ces_b = [int(offsets[sl + 1] - offsets[sl]) for _, sl in sub_pairs]
                wb = max(ces_b)
                uniform_ce = all(c == wb for c in ces_b)

                # Gather sorted route indices for this bucket chunk (`e_orig` and `c_loc` both sorted!)
                t_parts, e_parts, w_parts, c_parts = [], [], [], []
                loc_st = np.zeros(eb, dtype=np.int32)
                loc_ed = np.zeros(eb, dtype=np.int32)
                pos_r = 0
                W_gu_T_np = np.zeros((eb, D, 2 * wb), dtype=np.float32)
                W_d0_np = np.zeros((eb, wb, D), dtype=np.float32)
                for bi, (ex, sl) in enumerate(sub_pairs):
                    r0, r1 = int(starts[ex]), int(ends[ex])
                    n_e = r1 - r0
                    t_parts.append(t_s[r0:r1])
                    e_parts.append(e_s[r0:r1])
                    w_parts.append(w_s[r0:r1])
                    c_parts.append(np.full(n_e, bi, dtype=np.uint32))
                    loc_st[bi] = pos_r
                    pos_r += n_e
                    loc_ed[bi] = pos_r
                    s_o, ed_o = int(offsets[sl]), int(offsets[sl + 1])
                    ce = ed_o - s_o
                    W_gu_T_np[bi, :, :ce] = W_g_new[s_o:ed_o].T
                    W_gu_T_np[bi, :, wb : wb + ce] = W_u_new[s_o:ed_o].T
                    W_d0_np[bi, :ce] = W_d_keep[s_o:ed_o]

                t_ch = mx.array(np.concatenate(t_parts), dtype=mx.uint32)
                e_ch = mx.array(np.concatenate(e_parts), dtype=mx.uint32)
                w_ch = mx.array(np.concatenate(w_parts), dtype=mx.float32)[:, None]
                c_ch = mx.array(np.concatenate(c_parts), dtype=mx.uint32)
                W_gu_b_T = mx.array(W_gu_T_np, dtype=mx.bfloat16)
                W_d0_b_f32 = mx.array(W_d0_np, dtype=mx.float32)
                W_d0_b_bf = W_d0_b_f32.astype(mx.bfloat16)

                # 6A-Teacher: 1-shot sorted gather_qmm (+ optional purified target_channel_mask & Q_trivia!)
                g_orig = mx.gather_qmm(x_3d, g_mod.weight, g_mod.scales, g_mod.biases, lhs_indices=t_ch, rhs_indices=e_ch, transpose=True, sorted_indices=True, **g_fmt).squeeze(-2).astype(mx.float32)
                u_orig = mx.gather_qmm(x_3d, u_mod.weight, u_mod.scales, u_mod.biases, lhs_indices=t_ch, rhs_indices=e_ch, transpose=True, sorted_indices=True, **u_fmt).squeeze(-2).astype(mx.float32)
                a_orig_f32 = (g_orig * mx.sigmoid(g_orig) * u_orig) * w_ch
                if tcm_mx is not None:
                    a_orig_f32 = a_orig_f32 * tcm_mx[e_ch]
                a_orig = a_orig_f32.astype(mx.bfloat16)
                y_orig_r = mx.gather_qmm(a_orig[:, None, :], d_mod.weight, d_mod.scales, d_mod.biases, lhs_indices=mx.arange(pos_r, dtype=mx.uint32), rhs_indices=e_ch, transpose=True, sorted_indices=True, **d_fmt).squeeze(-2).astype(mx.float32)
                y_par_tok_sq = mx.sum(y_orig_r * y_orig_r, axis=-1)
                if Q_tr_mx is not None:
                    y_orig_r = y_orig_r - (y_orig_r @ Q_tr_mx) @ Q_tr_mx.T
                    y_orig_tok_sq = mx.sum(y_orig_r * y_orig_r, axis=-1)
                else:
                    y_orig_tok_sq = y_par_tok_sq
                Y_star_mx = Y_star_mx.at[t_ch].add(y_orig_r)

                # 6A-Student: 1 single sorted `mx.gather_mm` for BOTH gate & up + 1 single `gather_mm` for Y_pre!
                gu_n = mx.gather_mm(X_work[t_ch][:, None, :], W_gu_b_T, rhs_indices=c_ch, sorted_indices=True).squeeze(-2).astype(mx.float32)
                gv_n, uv_n = mx.split(gu_n, 2, axis=-1)
                an_f32 = (gv_n * mx.sigmoid(gv_n) * uv_n) * w_ch
                an_bf = an_f32.astype(mx.bfloat16)
                y_pre_b = mx.gather_mm(an_bf[:, None, :], W_d0_b_bf, rhs_indices=c_ch, sorted_indices=True).squeeze(-2).astype(mx.float32)
                Y_pre_mx = Y_pre_mx.at[t_ch].add(y_pre_b)

                # Accumulate stacked 3D (H_b, B_b) for this bucket chunk!
                H_list = [an_f32[int(loc_st[bi]) : int(loc_ed[bi])].T @ an_f32[int(loc_st[bi]) : int(loc_ed[bi])] for bi in range(eb)]
                B_list = [an_f32[int(loc_st[bi]) : int(loc_ed[bi])].T @ y_orig_r[int(loc_st[bi]) : int(loc_ed[bi])] for bi in range(eb)]
                H_b_mx = mx.stack(H_list, axis=0)
                B_b_mx = mx.stack(B_list, axis=0)
                mx.eval(Y_star_mx, Y_pre_mx, H_b_mx, B_b_mx, an_bf)
                H_b_np = np.asarray(H_b_mx, dtype=np.float32)
                del g_orig, u_orig, a_orig_f32, a_orig, y_orig_r, gu_n, gv_n, uv_n, an_f32, y_pre_b, H_list, B_list, W_gu_b_T

                # 6B: 4-thread M5 AMX `(ce, ce)` Cholesky inverses + 1-Chol-Rev -> 1 batched 3D GPU GEMM for W_ref_b!
                def _prep_b_one(bi: int) -> Tuple[Optional[np.ndarray], np.ndarray]:
                    ce = ces_b[bi]
                    he = 0.5 * (H_b_np[bi, :ce, :ce] + H_b_np[bi, :ce, :ce].T)
                    g_inv = None
                    if coupled_down_refit:
                        dv_r = _compute_damp_vec_np(np.diag(he), down_refit_alpha, damp_mode="rel_col", eps=1e-6)
                        g_inv = _safe_cho_inv_fp32(he, dv_r)
                    if not do_dn_prune and not compute_weight_spectra:
                        return g_inv, np.empty((0, 0), dtype=np.float32)
                    dv_o = _compute_damp_vec_np(np.diag(he), damp_act, damp_mode="rel_diag", eps=1e-8)
                    u_e = _cholesky_rev_upper_u_fp32(he, dv_o, np.eye(ce, dtype=np.float32))
                    return g_inv, u_e

                if eb >= 8:
                    with ThreadPoolExecutor(max_workers=min(4, eb)) as pool:
                        mats_b = list(pool.map(_prep_b_one, range(eb)))
                else:
                    mats_b = [_prep_b_one(bi) for bi in range(eb)]

                if coupled_down_refit:
                    G_inv_pad = np.zeros((eb, wb, wb), dtype=np.float32)
                    for bi in range(eb):
                        ce = ces_b[bi]
                        G_inv_pad[bi, :ce, :ce] = mats_b[bi][0]
                    W_ref_b_mx = W_d0_b_f32 + mx.array(G_inv_pad, dtype=mx.float32) @ (B_b_mx - H_b_mx @ W_d0_b_f32)
                else:
                    W_ref_b_mx = W_d0_b_f32
                del H_b_mx, W_d0_b_f32, W_d0_b_bf

                # 6C: Batched Metal OBS directly on GPU-resident `W_ref_b_mx`!
                if do_dn_prune or compute_weight_spectra:
                    U_b_pad = np.broadcast_to(np.eye(wb, dtype=np.float32)[None, :, :], (eb, wb, wb)).copy()
                    diag_inv_pad = np.ones((eb, wb), dtype=np.float32)
                    for bi in range(eb):
                        ce = ces_b[bi]
                        u_e = mats_b[bi][1]
                        U_b_pad[bi, :ce, :ce] = u_e
                        di_e = np.sum(u_e.astype(np.float64) ** 2, axis=0)
                        diag_inv_pad[bi, :ce] = np.where(di_e > 1e-18, 1.0 / np.maximum(di_e, 1e-18), 0.0).astype(np.float32)
                        if ce < wb:
                            diag_inv_pad[bi, ce:] = 0.0
                    tau_vec_b = np.zeros(eb, dtype=np.float32)
                    need_sc = compute_weight_spectra or (do_dn_prune and (not uniform_ce) and (threshold_lambda_dn is None) and (density_dn is not None))
                    if need_sc:
                        mx.eval(W_ref_b_mx)
                        W_ref_np = np.asarray(W_ref_b_mx, dtype=np.float32)
                        for bi in range(eb):
                            ce = ces_b[bi]
                            sc_e = ((W_ref_np[bi, :ce, :].T ** 2) * diag_inv_pad[bi, None, :ce]).ravel()
                            if compute_weight_spectra:
                                dn_scores_parts.append(sc_e)
                            if threshold_lambda_dn is not None:
                                tau_vec_b[bi] = float(threshold_lambda_dn)
                            elif (not uniform_ce) and (density_dn is not None):
                                tot_e = int(sc_e.size)
                                k_e = int(np.clip(round(float(density_dn) * tot_e), 0, tot_e))
                                if k_e <= 0:
                                    tau_vec_b[bi] = float(np.max(sc_e)) + 1.0
                                elif k_e >= tot_e:
                                    tau_vec_b[bi] = 0.0
                                else:
                                    kth = tot_e - k_e
                                    tau_vec_b[bi] = max(float(np.partition(sc_e, kth)[kth]), 1e-18)
                    elif threshold_lambda_dn is not None:
                        tau_vec_b[:] = float(threshold_lambda_dn)

                    if do_dn_prune:
                        use_tau_b = (threshold_lambda_dn is not None) or (not uniform_ce)
                        Q_b_mx, M_b_mx, _, _ = obs_prune_batched_fast(
                            mx.swapaxes(W_ref_b_mx, 1, 2),
                            U_b_pad,
                            threshold_lambda=(tau_vec_b if use_tau_b else None),
                            target_density=(None if use_tau_b else density_dn),
                            block_size=min(64, wb),
                            use_gpu=do_gpu,
                            return_numpy=False,
                        )
                        W_fin_b_mx = mx.swapaxes(Q_b_mx, 1, 2)  # (eb, wb, D)
                        mx.eval(W_fin_b_mx, M_b_mx)
                        W_fin_np = np.asarray(W_fin_b_mx, dtype=np.float32)
                        M_b_np = np.asarray(M_b_mx, dtype=bool)
                        for bi, (_, sl) in enumerate(sub_pairs):
                            s_o, ed_o = int(offsets[sl]), int(offsets[sl + 1])
                            ce = ed_o - s_o
                            W_d_new[s_o:ed_o] = W_fin_np[bi, :ce]
                            nnz_dn_acc += int(np.count_nonzero(M_b_np[bi, :, :ce]))
                        del Q_b_mx, M_b_mx, M_b_np, W_fin_np
                    else:
                        W_fin_b_mx = W_ref_b_mx
                        mx.eval(W_fin_b_mx)
                        W_fin_np = np.asarray(W_fin_b_mx, dtype=np.float32)
                        for bi, (_, sl) in enumerate(sub_pairs):
                            s_o, ed_o = int(offsets[sl]), int(offsets[sl + 1])
                            ce = ed_o - s_o
                            W_d_new[s_o:ed_o] = W_fin_np[bi, :ce]
                            nnz_dn_acc += ce * D
                        del W_fin_np
                else:
                    W_fin_b_mx = W_ref_b_mx
                    mx.eval(W_fin_b_mx)
                    W_fin_np = np.asarray(W_fin_b_mx, dtype=np.float32)
                    for bi, (_, sl) in enumerate(sub_pairs):
                        s_o, ed_o = int(offsets[sl]), int(offsets[sl + 1])
                        ce = ed_o - s_o
                        W_d_new[s_o:ed_o] = W_fin_np[bi, :ce]
                        nnz_dn_acc += ce * D
                    del W_fin_np

                # 6D: 1 single sorted `mx.gather_mm` for Y_post + exact per-expert retained-knowledge telemetry!
                y_post_b = mx.gather_mm(an_bf[:, None, :], W_fin_b_mx.astype(mx.bfloat16), rhs_indices=c_ch, sorted_indices=True).squeeze(-2).astype(mx.float32)
                y_post_tok_sq = mx.sum(y_post_b * y_post_b, axis=-1)
                dot_b_mx = mx.sum(B_b_mx * W_fin_b_mx, axis=(1, 2))
                Y_post_mx = Y_post_mx.at[t_ch].add(y_post_b)
                mx.eval(Y_post_mx, y_par_tok_sq, y_orig_tok_sq, y_post_tok_sq, dot_b_mx)
                yp_sq_np = np.asarray(y_par_tok_sq, dtype=np.float64)
                yo_sq_np = np.asarray(y_orig_tok_sq, dtype=np.float64)
                ypt_sq_np = np.asarray(y_post_tok_sq, dtype=np.float64)
                dot_b_np = np.asarray(dot_b_mx, dtype=np.float64)
                for bi, (ex, _) in enumerate(sub_pairs):
                    p0, p1 = int(loc_st[bi]), int(loc_ed[bi])
                    y_parent_norm_sq[ex] = float(np.sum(yp_sq_np[p0:p1]))
                    y_orig_norm_sq[ex] = float(np.sum(yo_sq_np[p0:p1]))
                    y_post_norm_sq[ex] = float(np.sum(ypt_sq_np[p0:p1]))
                    dot_orig_post[ex] = float(dot_b_np[bi])
                del an_bf, B_b_mx, W_ref_b_mx, W_fin_b_mx, y_post_b, y_par_tok_sq, y_orig_tok_sq, y_post_tok_sq, dot_b_mx, t_ch, e_ch, w_ch, c_ch

        del W_d_keep_f32_mx, W_d_keep_bf, W_g_new_bf, W_u_new_bf
        Y_star = np.asarray(Y_star_mx, dtype=np.float64)
        Y_pre = np.asarray(Y_pre_mx, dtype=np.float64)
        Y_post = np.asarray(Y_post_mx, dtype=np.float64)
        nnz_dn = nnz_dn_acc
    else:
        # Pure-CPU / dense-weight path (bit-exact FP64 reference for unit tests!)
        assert W_gate_all is not None and W_up_all is not None and W_down_ecd is not None
        Y_star = np.zeros((N, D), dtype=np.float64)
        Y_pre = np.zeros((N, D), dtype=np.float64)
        Y_post = np.zeros((N, D), dtype=np.float64)
        nnz_dn_acc = 0
        X64 = np.asarray(X_work, dtype=np.float64)
        tcm_np = np.asarray(target_channel_mask, dtype=np.float64) if target_channel_mask is not None else None
        Q_tr64 = np.asarray(Q_trivia, dtype=np.float64) if Q_trivia is not None else None
        for ex in range(E):
            r0, r1 = int(starts[ex]), int(ends[ex])
            if r1 <= r0:
                sl = int(e2slot[ex])
                if sl >= 0:
                    nnz_dn_acc += int(offsets[sl + 1] - offsets[sl]) * D
                continue
            t_loc = t_s[r0:r1]
            xs = X64[t_loc]
            ws = w_s[r0:r1].astype(np.float64)[:, None]
            g0 = xs @ W_gate_all[ex].astype(np.float64).T
            u0 = xs @ W_up_all[ex].astype(np.float64).T
            a0 = (g0 / (1.0 + np.exp(-np.clip(g0, -40.0, 40.0))) * u0) * ws
            if tcm_np is not None:
                a0 = a0 * tcm_np[ex][None, :]
            y0_e = a0 @ W_down_ecd[ex].astype(np.float64)
            y_parent_norm_sq[ex] = float(np.sum(y0_e * y0_e))
            if Q_tr64 is not None:
                y0_e = y0_e - (y0_e @ Q_tr64) @ Q_tr64.T
            y_orig_norm_sq[ex] = float(np.sum(y0_e * y0_e))
            np.add.at(Y_star, t_loc, y0_e)

            sl = int(e2slot[ex])
            if sl < 0:
                continue
            s_o, ed_o = int(offsets[sl]), int(offsets[sl + 1])
            ce = ed_o - s_o
            gn = xs @ W_g_new[s_o:ed_o].astype(np.float64).T
            un = xs @ W_u_new[s_o:ed_o].astype(np.float64).T
            an = (gn / (1.0 + np.exp(-np.clip(gn, -40.0, 40.0))) * un) * ws
            W_d0_e = W_d_keep[s_o:ed_o].astype(np.float64)
            np.add.at(Y_pre, t_loc, an @ W_d0_e)

            H_np_e = an.T @ an
            H_np_e = 0.5 * (H_np_e + H_np_e.T)
            B_np_e = an.T @ y0_e

            if coupled_down_refit:
                dv_r = _compute_damp_vec_np(np.diag(H_np_e), down_refit_alpha, damp_mode="rel_col", eps=1e-6)
                G_r = H_np_e.copy()
                G_r[np.diag_indices(ce)] += dv_r
                rhs_d = B_np_e - H_np_e @ W_d0_e
                dW_e = cho_solve(cho_factor(G_r, overwrite_a=True, check_finite=False), rhs_d, check_finite=False)
                W_d_ref = (W_d0_e + dW_e).astype(np.float64)
            else:
                W_d_ref = W_d0_e

            dv_o = _compute_damp_vec_np(np.diag(H_np_e), damp_act, damp_mode="rel_diag", eps=1e-8)
            U_e, _ = _cholesky_rev_upper_u_fp64(H_np_e, dv_o)
            diag_inv_e = np.sum(U_e * U_e, axis=0)
            inv_di = np.where(diag_inv_e > 1e-18, 1.0 / np.maximum(diag_inv_e, 1e-18), 0.0)
            dn_scores_parts.append(((W_d_ref.T ** 2) * inv_di[None, :]).astype(np.float32).ravel())

            if do_dn_prune:
                res_de = obs_prune_matrix_fast(
                    W_d_ref.T,
                    U_e,
                    threshold_lambda=threshold_lambda_dn,
                    target_density=density_dn,
                    block_size=min(block_size, ce),
                    is_upper_chol=True,
                    return_loss_curve=False,
                    use_gpu=False,
                    return_numpy=True,
                )
                W_d_fin = np.asarray(res_de.W_pruned, dtype=np.float64).T
                nnz_dn_acc += res_de.nnz_kept
            else:
                W_d_fin = W_d_ref
                nnz_dn_acc += ce * D

            W_d_new[s_o:ed_o] = W_d_fin.astype(np.float32)
            y_post_e = an @ W_d_fin
            y_post_norm_sq[ex] = float(np.sum(y_post_e * y_post_e))
            dot_orig_post[ex] = float(np.sum(B_np_e * W_d_fin))
            np.add.at(Y_post, t_loc, y_post_e)
        nnz_dn = nnz_dn_acc

    # 6E. Exact per-expert retained-knowledge metrics (`K_e = R^2_e` & OBS neuron-saliency fraction!)
    obs_sc2 = score_obs.astype(np.float64) ** 2
    obs_tot_e = np.sum(obs_sc2, axis=1)
    obs_keep_frac_e = np.where(
        obs_tot_e > 1e-30,
        np.sum(obs_sc2 * keep_l, axis=1) / np.maximum(obs_tot_e, 1e-30),
        1.0,
    )
    denom_cos = np.sqrt(np.maximum(y_orig_norm_sq * y_post_norm_sq, 0.0))
    cos_e = np.where(denom_cos > 1e-12, np.clip(dot_orig_post / np.maximum(denom_cos, 1e-12), 0.0, 1.0), 0.0)
    keep_trivia_e = np.where(
        y_parent_norm_sq > 1e-12,
        np.clip(y_orig_norm_sq / np.maximum(y_parent_norm_sq, 1e-12), 0.0, 1.0),
        1.0,
    )
    r2_e = keep_trivia_e * (cos_e ** 2)

    # 7. Exact variance / norm-preserving OR intrinsic knowledge-pinned scaling!
    if gpu_norms_ready:
        rel_post = float(rel_post_gpu)
        norm_ratio = float(yp_norm_fin_gpu / max(ys_norm, 1e-12))
    else:
        ys_norm = float(np.linalg.norm(Y_star))
        rel_raw = float(np.linalg.norm(Y_star - Y_pre) / max(ys_norm, 1e-12))
        yp_norm = float(np.linalg.norm(Y_post))
        gamma_applied = 1.0
        per_expert_gamma = np.ones(E, dtype=np.float32)
        if scale_comp and yp_norm > 1e-12 and ys_norm > 1e-12:
            if scale_mode == "intrinsic_knowledge":
                active_e = (n_tok_e > 0) & (y_parent_norm_sq > 1e-12) & (y_post_norm_sq > 1e-12)
                k_med = float(np.median(r2_e[active_e])) if np.any(active_e) else 0.85
                k_smooth = (n_tok_e.astype(np.float64) * r2_e + 32.0 * k_med) / (n_tok_e.astype(np.float64) + 32.0)
                p_exp = float(confidence_power)
                for sl, ex in enumerate(live_ids):
                    if active_e[ex]:
                        targ_norm = (max(float(k_smooth[ex]), 1e-4) ** p_exp) * math.sqrt(float(y_parent_norm_sq[ex]))
                        ge = float(np.clip(targ_norm / math.sqrt(float(y_post_norm_sq[ex])), 0.35, 1.15))
                    else:
                        ge = float(np.clip(max(k_med, 1e-4) ** p_exp, 0.35, 1.15))
                    s_o, ed_o = int(offsets[sl]), int(offsets[sl + 1])
                    W_d_new[s_o:ed_o] = (W_d_new[s_o:ed_o].astype(np.float64) * ge).astype(np.float32)
                    per_expert_gamma[ex] = ge
                gamma_applied = float(np.mean(per_expert_gamma[live_ids])) if E_live > 0 else 1.0
                Y_post *= gamma_applied
            elif scale_mode == "per_expert_ols":
                active_e = (n_tok_e > 0) & (y_post_norm_sq > 1e-12) & (y_parent_norm_sq > 1e-12)
                ols_raw = np.where(active_e, np.maximum(dot_orig_post, 0.0) / np.maximum(y_post_norm_sq, 1e-12), 1.0)
                ols_raw = ols_raw * np.sqrt(np.clip(keep_trivia_e, 0.0, 1.0))
                w_eb = n_tok_e.astype(np.float64) / (n_tok_e.astype(np.float64) + 8.0)
                prior_e = np.sqrt(np.clip(obs_keep_frac_e, 0.04, 1.0))
                beta_vec = np.clip(w_eb * ols_raw + (1.0 - w_eb) * prior_e, 0.15, 1.00)
                for sl, ex in enumerate(live_ids):
                    ge = float(beta_vec[ex])
                    s_o, ed_o = int(offsets[sl]), int(offsets[sl + 1])
                    W_d_new[s_o:ed_o] = (W_d_new[s_o:ed_o].astype(np.float64) * ge).astype(np.float32)
                    per_expert_gamma[ex] = ge
                gamma_applied = float(np.mean(per_expert_gamma[live_ids])) if E_live > 0 else 1.0
                Y_post *= gamma_applied
            elif scale_mode == "ols_cosine":
                gamma_applied = float(np.clip(np.sum(Y_star * Y_post) / (yp_norm * yp_norm), 0.5, 1.6))
                W_d_new = (W_d_new.astype(np.float64) * gamma_applied).astype(np.float32)
                Y_post *= gamma_applied
                per_expert_gamma[:] = gamma_applied
            else:
                gamma_applied = float(np.clip(ys_norm / yp_norm, 0.5, 1.6))
                W_d_new = (W_d_new.astype(np.float64) * gamma_applied).astype(np.float32)
                Y_post *= gamma_applied
                per_expert_gamma[:] = gamma_applied

        yp_fin = float(np.linalg.norm(Y_post))
        rel_post = float(np.linalg.norm(Y_star - Y_post) / max(ys_norm, 1e-12))
        norm_ratio = float(yp_fin / max(ys_norm, 1e-12))

    dn_spectrum = (
        compute_obs_spectrum_curve(np.concatenate(dn_scores_parts), n_points=64)
        if (compute_weight_spectra and dn_scores_parts) else None
    )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    if do_gpu:
        from .hardware_profile import maybe_clear_cache
        maybe_clear_cache()

    expert_stats = dict(
        y_parent_norm_sq=y_parent_norm_sq.astype(np.float32),
        y_orig_norm_sq=y_orig_norm_sq.astype(np.float32),
        y_post_norm_sq=y_post_norm_sq.astype(np.float32),
        dot_orig_post=dot_orig_post.astype(np.float32),
        cos_e=cos_e.astype(np.float32),
        keep_trivia_e=keep_trivia_e.astype(np.float32),
        r2_e=r2_e.astype(np.float32),
        obs_keep_frac_e=obs_keep_frac_e.astype(np.float32),
        n_tok_e=n_tok_e,
        n_ch_e=n_ch_e,
        gamma_global=float(gamma_applied),
        per_expert_gamma=per_expert_gamma,
    )

    w_g_ret = W_g_new_mx if (return_gpu_weights and W_g_new_mx is not None) else W_g_new.astype(np.float32)
    w_u_ret = W_u_new_mx if (return_gpu_weights and W_u_new_mx is not None) else W_u_new.astype(np.float32)
    w_d_ret = W_d_new_mx if (return_gpu_weights and W_d_new_mx is not None) else W_d_new.astype(np.float32)

    return CoupledMoEOBSResult(
        drop_mask=drop_l,
        live_mask=live_mask,
        W_gate=w_g_ret,
        W_up=w_u_ret,
        W_down=w_d_ret,
        score_channel_obs=score_obs,
        score_channel_energy=score_energy,
        channel_spectrum=channel_spectrum,
        gu_spectrum=gu_spectrum,
        dn_spectrum=dn_spectrum,
        rel_raw=round(rel_raw, 5),
        rel_post=round(rel_post, 5),
        norm_ratio=round(norm_ratio, 5),
        nnz_gu=int(nnz_gu),
        nnz_dn=int(nnz_dn),
        total_keep_ch=int(total_keep),
        dt_ms=round(dt_ms, 2),
        extra=dict(gamma_applied=round(gamma_applied, 5), hx_dt_ms=hx_res.dt_ms, expert_stats=expert_stats),
    )


# =============================================================================
# 7. Fast `< 30s` 40-Layer In-Place Core Re-Anchorer (Vault-Fast & Causal On-Policy!)
# =============================================================================

def build_packed_bucket_expert_map_np(
    remaps: Sequence[np.ndarray],
    actives: Sequence[np.ndarray],
    n_experts: int = N_EXPERTS,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int]]]:
    """Map every live expert in a `PackedBucketed1Shot` to `(bucket_idx, local_slot, n_active_ch)`.

    Pure-CPU helper (unit-tested with zero GPU!).
    Returns `(live_ids [E_live], offsets [E_live+1], loc_map)` where `loc_map[sl] = (bi, ci, k_e)`.
    """
    n_b = len(remaps)
    e_loc: Dict[int, Tuple[int, int, int]] = {}
    for bi in range(n_b):
        rm = np.asarray(remaps[bi], dtype=np.int64)
        act = np.asarray(actives[bi], dtype=bool)
        e_live = int(act.shape[0]) - 1
        for ex in range(int(n_experts)):
            ci = int(rm[ex])
            if 0 <= ci < e_live:
                k_e = int(act[ci].sum())
                if k_e > 0:
                    e_loc[ex] = (bi, ci, k_e)
    live_ids = np.array(sorted(e_loc.keys()), dtype=np.int32)
    counts = np.array([e_loc[int(ex)][2] for ex in live_ids], dtype=np.int32)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
    loc_map = [e_loc[int(ex)] for ex in live_ids]
    return live_ids, offsets, loc_map


def _extract_student_bucket_acts_and_down_mlx(
    sw: PackedBucketed1Shot,
    X_bf: Any,                     # (N, D) mx.array bfloat16
    route_idx: np.ndarray,         # (N, K) int32
    route_w_eff: np.ndarray,       # (N, K) float32 (route_w * tok_scale)
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, int]]]:
    """Compute exact student routed activations & extract `W_down_init` directly from `PackedBucketed1Shot`!

    Zero parent `switch_mlp` weights needed — runs 1-shot sorted `mx.gather_qmm` on `sw.buckets`!
    Returns `(tok_list, act_list, W_down_init [M_L, D], live_ids, offsets, loc_map)`.
    """
    assert HAS_MLX
    remaps_np = [np.asarray(bk["remap"], dtype=np.int32) for bk in sw.buckets]
    actives_np = [np.asarray(bk["active"], dtype=bool) for bk in sw.buckets]
    live_ids, offsets, loc_map = build_packed_bucket_expert_map_np(remaps_np, actives_np, n_experts=N_EXPERTS)
    E_live = len(live_ids)
    M_L = int(offsets[-1])
    e2slot = np.full(N_EXPERTS, -1, dtype=np.int32)
    e2slot[live_ids] = np.arange(E_live, dtype=np.int32)

    # 1. Dequantize current `dn` weights per bucket into flat `W_down_init (M_L, D)` (~8 ms!)
    dn_fmt = sw.dn_fmt
    W_down_init = np.zeros((M_L, D_MODEL), dtype=np.float32)
    for bi, bk in enumerate(sw.buckets):
        e_b = int(bk["e_live"])
        if e_b <= 0:
            continue
        dn_f = mx.swapaxes(
            mx.dequantize(
                bk["dn.weight"][:e_b],
                bk["dn.scales"][:e_b],
                bk["dn.biases"][:e_b],
                group_size=int(dn_fmt["group_size"]),
                bits=int(dn_fmt["bits"]),
                mode=str(dn_fmt.get("mode", "affine")),
                dtype=mx.float32,
            ),
            -1,
            -2,
        )  # (e_b, w_pad, D)
        mx.eval(dn_f)
        dn_np = np.asarray(dn_f, dtype=np.float32)
        del dn_f
        for sl, (b_sl, ci_sl, k_e) in enumerate(loc_map):
            if b_sl == bi:
                s_o, ed_o = int(offsets[sl]), int(offsets[sl + 1])
                W_down_init[s_o:ed_o] = dn_np[ci_sl, :k_e]

    # 2. Compute exact student routed SwiGLU activations per bucket via 1-shot sorted gather_qmm!
    tok_list: List[np.ndarray] = [np.zeros(0, dtype=np.int32) for _ in range(E_live)]
    act_list: List[np.ndarray] = [np.zeros((0, int(offsets[sl + 1] - offsets[sl])), dtype=np.float32) for sl in range(E_live)]

    active_r = route_w_eff > 0.0
    t_all, k_all = np.nonzero(active_r)
    t_all = t_all.astype(np.int32)
    e_all = route_idx[t_all, k_all].astype(np.int32)
    w_all = route_w_eff[t_all, k_all].astype(np.float32)
    b_ids_all = sw.exp_bucket_np[e_all]

    gu_fmt = sw.gu_fmt
    x_3d = X_bf[:, None, :]
    for bi, bk in enumerate(sw.buckets):
        pos = np.flatnonzero(b_ids_all == bi)
        if len(pos) == 0:
            continue
        t_b = t_all[pos]
        e_b_orig = e_all[pos]
        w_b = w_all[pos]
        c_b = remaps_np[bi][e_b_orig]

        ord_b = np.argsort(c_b, kind="stable")
        t_s = t_b[ord_b]
        c_s = c_b[ord_b]
        e_s = e_b_orig[ord_b]
        w_s = w_b[ord_b]

        t_mx = mx.array(t_s, dtype=mx.uint32)
        c_mx = mx.array(c_s, dtype=mx.uint32)
        w_mx = mx.array(w_s, dtype=mx.float32)[:, None]

        gu = mx.gather_qmm(
            x_3d,
            bk["gu.weight"],
            bk["gu.scales"],
            bk["gu.biases"],
            lhs_indices=t_mx,
            rhs_indices=c_mx,
            transpose=True,
            sorted_indices=True,
            bits=int(gu_fmt["bits"]),
            group_size=int(gu_fmt["group_size"]),
            mode=str(gu_fmt.get("mode", "affine")),
        ).squeeze(-2).astype(mx.float32)
        g_v, u_v = mx.split(gu, 2, axis=-1)
        h_v = (g_v * mx.sigmoid(g_v) * u_v) * w_mx
        mx.eval(h_v)
        h_np = np.asarray(h_v, dtype=np.float32)
        del gu, g_v, u_v, h_v

        uniq_c, st_c, ln_c = np.unique(c_s, return_index=True, return_counts=True)
        for uc, sc_i, lc_i in zip(uniq_c, st_c, ln_c):
            ex_orig = int(e_s[sc_i])
            sl = int(e2slot[ex_orig])
            if sl < 0:
                continue
            k_e = int(offsets[sl + 1] - offsets[sl])
            tok_list[sl] = t_s[sc_i : sc_i + lc_i].copy()
            act_list[sl] = h_np[sc_i : sc_i + lc_i, :k_e].copy()

    return tok_list, act_list, W_down_init, live_ids, offsets, loc_map


def _update_student_bucket_down_inplace_mlx(
    sw: PackedBucketed1Shot,
    W_down_new: np.ndarray,        # (M_L, D) float32
    offsets: np.ndarray,           # (E_live + 1,) int32
    loc_map: Sequence[Tuple[int, int, int]],
) -> None:
    """Re-quantize ONLY `dn.{weight, scales, biases}` inside `sw.buckets` in-place (~12 ms/layer!)."""
    assert HAS_MLX
    dn_fmt = sw.dn_fmt
    gs = int(dn_fmt["group_size"])
    for bi, bk in enumerate(sw.buckets):
        e_b = int(bk["e_live"])
        w_pad = int(bk["w_pad"])
        e_alloc = e_b + 1
        dtype_d = bk["dn.scales"].dtype
        buf_np = np.zeros((e_alloc, w_pad, D_MODEL), dtype=np.float32)
        act_np = np.asarray(bk["active"], dtype=bool)
        for sl, (b_sl, ci_sl, k_e) in enumerate(loc_map):
            if b_sl == bi:
                s_o, ed_o = int(offsets[sl]), int(offsets[sl + 1])
                buf_np[ci_sl, :k_e] = W_down_new[s_o:ed_o]

        # Exact active-mean tail fill on partial quantization groups (matches pack_bucketed_1shot!)
        n_groups = w_pad // gs
        m_grp = buf_np.reshape(e_alloc * n_groups, gs, D_MODEL)
        act_grp = act_np.reshape(e_alloc * n_groups, gs)
        grp_cnt = act_grp.sum(axis=1)
        partial_g = np.flatnonzero((grp_cnt > 0) & (grp_cnt < gs))
        for g_i in partial_g:
            a_g = act_grp[g_i]
            mean_g = m_grp[g_i, a_g].mean(axis=0)
            m_grp[g_i, ~a_g] = mean_g
        bk["dn.weight"] = None
        bk["dn.scales"] = None
        bk["dn.biases"] = None
        m_3d = m_grp.reshape(e_alloc, w_pad, D_MODEL)
        bits_d = int(dn_fmt["bits"])
        mode_d = str(dn_fmt.get("mode", "affine"))
        qw_parts, qs_parts, qb_parts = [], [], []
        chunk_e = 32
        for es in range(0, e_alloc, chunk_e):
            ee = min(e_alloc, es + chunk_e)
            sub_np = np.ascontiguousarray(m_3d[es:ee].transpose(0, 2, 1))
            m_sub = mx.array(sub_np).astype(dtype_d)
            qd = mx.quantize(m_sub, group_size=gs, bits=bits_d, mode=mode_d)
            mx.eval(qd[0], qd[1], qd[2])
            qw_parts.append(qd[0])
            qs_parts.append(qd[1])
            qb_parts.append(qd[2])
            del m_sub, qd, sub_np
        qw = mx.concatenate(qw_parts, axis=0) if len(qw_parts) > 1 else qw_parts[0]
        qs = mx.concatenate(qs_parts, axis=0) if len(qs_parts) > 1 else qs_parts[0]
        qb = mx.concatenate(qb_parts, axis=0) if len(qb_parts) > 1 else qb_parts[0]
        mx.eval(qw, qs, qb)
        bk["dn.weight"] = qw
        bk["dn.scales"] = qs
        bk["dn.biases"] = qb
        del qw_parts, qs_parts, qb_parts, qw, qs, qb, buf_np, m_grp, m_3d
        mx.clear_cache()


def build_causal_transition_weights_np(
    id_batches: Sequence[np.ndarray],
    *,
    ctrl_weight_mult: float = 1.0,
    pivot_weight_mult: float = 1.0,
    post_tool_window: int = 16,
    pivot_token_ids: Sequence[int] = (),
) -> Optional[np.ndarray]:
    """Build per-token causal transition weights emphasizing:
      - Control boundaries (`</think>`=248069, `<tool_call>`=248058, `<|im_end|>`=248046) at `ctrl_weight_mult`
      - Post-`<tool_response>` absorption window (`</tool_response>`=248067 + next `post_tool_window` tokens) and
        mid-thought pivot tokens (`pivot_token_ids`, e.g. Wait/Actually/Instead/However/No) at `pivot_weight_mult`.
    Returns `None` when both multipliers are `<= 1.0`.
    """
    if float(ctrl_weight_mult) <= 1.0 and float(pivot_weight_mult) <= 1.0:
        return None
    piv_set = set(int(t) for t in pivot_token_ids)
    cw_parts: List[np.ndarray] = []
    win = max(int(post_tool_window), 0)
    for z_b in id_batches:
        ids_np = np.asarray(z_b, dtype=np.int32)
        B_b, T_b = ids_np.shape
        w = np.ones((B_b, T_b), dtype=np.float32)
        if float(pivot_weight_mult) > 1.0:
            is_piv = np.zeros((B_b, T_b), dtype=bool)
            # Post-</tool_response> window (plus <tool_response> itself) where model must override prior!
            resp_end = (ids_np == 248067) | (ids_np == 248066)
            if win > 0 and np.any(resp_end):
                for b in range(B_b):
                    locs = np.flatnonzero(resp_end[b])
                    for pos in locs:
                        hi = min(T_b, int(pos) + win + 1)
                        is_piv[b, int(pos) : hi] = True
            else:
                is_piv |= resp_end
            if piv_set:
                piv_arr = np.isin(ids_np, list(piv_set))
                # Weight both the token predicting a pivot and the pivot token itself
                is_piv |= piv_arr
                if T_b > 1:
                    is_piv[:, :-1] |= piv_arr[:, 1:]
            w = np.where(is_piv, np.maximum(w, float(pivot_weight_mult)), w)
        if float(ctrl_weight_mult) > 1.0:
            nxt = np.zeros_like(ids_np)
            if T_b > 1:
                nxt[:, :-1] = ids_np[:, 1:]
            is_ctrl = (
                (nxt == 248069) | (ids_np == 248069)  # </think>
                | (nxt == 248058) | (ids_np == 248058)  # <tool_call>
                | (nxt == 248046)  # <|im_end|>
            )
            w = np.where(is_ctrl, np.maximum(w, float(ctrl_weight_mult)), w)
        cw_parts.append(w.reshape(-1).astype(np.float32))
    return np.concatenate(cw_parts, axis=0)


def reanchor_core_onpolicy_fast(
    e: Any,
    vault_dir: Union[str, Path],
    *,
    parent_mlps: Optional[Sequence[Any]] = None,
    mode: str = "vault_fast",              # "vault_fast" (~18s 40L, 0 parent MoE!) | "causal_onpolicy" (~35s 40L!)
    max_tokens: int = 12288,
    layers_range: Optional[Sequence[int]] = None,
    ridge_alpha: float = 0.30,
    mult_grid: Sequence[float] = (0.5, 2.5, 10.0, 50.0),
    scale_mode: str = "global_norm",       # "global_norm" -> exact norm_ratio == 1.000!
    norm_blend: float = 1.0,
    reanchor_shared: bool = False,
    sh_min_layer: int = 4,
    tok_weights_fn: Optional[Any] = None,  # optional callable(layer_idx, z_vault, sel_idx) -> (N,) float32 weights
    corpus_ids: Optional[Sequence[np.ndarray]] = None,  # for causal_onpolicy: list of (B, T) int32 token batches
    causal_max_traces: int = 24,
    causal_max_seq_len: int = 384,
    causal_batch_size: int = 8,
    ctrl_weight_mult: float = 1.0,  # >1.0 emphasizes universal </think>, <tool_call>, <|im_end|> transition positions
    pivot_weight_mult: float = 1.0,  # >1.0 emphasizes post-</tool_response> window & mid-thought pivot tokens
    post_tool_window: int = 16,
    pivot_token_ids: Sequence[int] = (),
    verbose: bool = True,
) -> Dict[str, Any]:
    """Fast `< 30s` 40-Layer In-Place Core Re-Anchorer (`norm_ratio -> 1.000`, Zero OOM on 24 GiB M5!).

    Operates directly on an already-loaded `PackedBucketed1Shot` + `HyperSinkMLPBlock` core in `e`
    (such as `Core-0` or `obs_6b_v8_coupled_clean`):
      - `mode="vault_fast"` (`~18-24s` for 40L, `< 300 MiB` extra RAM):
        Streams layer-by-layer against `TeacherOracleVault(vault_dir)`, evaluates the student's ACTUAL
        packed `(gu, active)` activations, refits `down_proj` closed-form + exact norm-preserving
        scaling (`norm_ratio -> 1.000`), and re-quantizes ONLY `dn.*` in-place!
      - `mode="causal_onpolicy"` (`~30-40s` for 40L, zero OOM):
        Propagates true causal student hidden states `h_S` layer-by-layer through the model, reloads
        parent `sw_orig` on-demand per layer to compute exact on-policy teacher target `y_moe_T(x_S)`
        (immediately releasing parent `sw_orig` after each layer!), re-anchors `dn.*` in-place, and
        advances `h_S` through the freshly re-anchored layer!
    """
    assert HAS_MLX, "reanchor_core_onpolicy_fast requires MLX Metal"
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_moe import fuse_shared_down_proj
    from .hyper_vault import TeacherOracleVault

    t_all = time.monotonic()
    model_layers = _resolve_model_layers(e)
    target_layers = list(range(N_LAYERS)) if layers_range is None else [int(l) for l in layers_range]
    layer_reports: List[Dict[str, Any]] = []

    if mode == "vault_fast":
        vault = TeacherOracleVault(Path(vault_dir))
        vA, vB = vault.valid_A, vault.valid_B
        n_cap = max(2048, int(max_tokens))
        nA = min(len(vA), int(n_cap * 3 // 4))
        nB = min(len(vB), max(512, n_cap - nA))
        idx_A = vA[np.linspace(0, len(vA) - 1, nA, dtype=np.int32)]
        idx_B = vB[np.linspace(0, len(vB) - 1, nB, dtype=np.int32)]
        sel_idx = np.concatenate([idx_A, idx_B])
        sqrt_w_sel = vault.sqrt_w[sel_idx].astype(np.float32)

        for l in target_layers:
            tl = time.monotonic()
            blk = model_layers[l]
            mlp = unwrap_hyper_mlp(getattr(blk, "mlp", None))
            sw = getattr(mlp, "switch_mlp", None)
            if not isinstance(sw, PackedBucketed1Shot):
                continue
            z = vault.load_layer(l)
            X_bf = _unpack_int8_g64_mlx(np.asarray(z["x_q"][sel_idx]), np.asarray(z["x_s"][sel_idx]), out_dtype=mx.bfloat16)
            mx.eval(X_bf)
            ym_np = unpack_int8_g64_np(np.asarray(z["y_moe_q"][sel_idx]), np.asarray(z["y_moe_s"][sel_idx]))
            inv_rms = np.asarray(z["inv_rms"][sel_idx], dtype=np.float32)
            tok_scale = inv_rms * sqrt_w_sel
            if tok_weights_fn is not None:
                extra_w = np.sqrt(np.maximum(np.asarray(tok_weights_fn(l, z, sel_idx), dtype=np.float32), 0.0))
                tok_scale = tok_scale * extra_w

            route_idx = np.asarray(z["top8_idx"][sel_idx], dtype=np.int32)
            route_w = np.asarray(z["top8_w"][sel_idx], dtype=np.float32)
            route_w_eff = route_w * tok_scale[:, None]
            Y_target = ym_np * tok_scale[:, None]

            do_sh_l = bool(reanchor_shared) and (l >= int(sh_min_layer)) and ("act0_q" in z)
            S_act = (
                unpack_int8_g64_np(np.asarray(z["act0_q"][sel_idx]), np.asarray(z["act0_s"][sel_idx])) * tok_scale[:, None]
                if do_sh_l else None
            )

            tok_l, act_l, W_d0, live_ids, offsets, loc_map = _extract_student_bucket_acts_and_down_mlx(
                sw, X_bf, route_idx, route_w_eff
            )
            del X_bf

            r_res = reanchor_down_norm_preserving_fast(
                tok_l,
                act_l,
                Y_target,
                W_d0,
                offsets,
                S_act=S_act,
                ridge_alpha=ridge_alpha,
                mult_grid=mult_grid,
                scale_mode=scale_mode,
                norm_blend=norm_blend,
                use_gpu=True,
            )
            _update_student_bucket_down_inplace_mlx(sw, r_res.W_down_new, offsets, loc_map)
            if do_sh_l and r_res.dW_sh is not None and isinstance(mlp, HyperSinkMLPBlock):
                mlp.sh_down_proj = fuse_shared_down_proj(mlp.sh_down_proj, mx.array(r_res.dW_sh).astype(mx.bfloat16))

            dt_l = (time.monotonic() - tl) * 1000.0
            layer_reports.append(
                dict(
                    layer=l,
                    rel_before=r_res.rel_err_before,
                    rel_after=r_res.rel_err_after,
                    norm_before=r_res.norm_ratio_before,
                    norm_after=r_res.norm_ratio_after,
                    best_mult=r_res.best_mult,
                    dt_ms=round(dt_l, 1),
                )
            )
            if verbose and (l == target_layers[0] or l == target_layers[-1] or (l + 1) % 10 == 0):
                print(
                    f"  [reanchor vault L{l:02d}] {dt_l:5.1f}ms | rel={r_res.rel_err_before:.4f}->{r_res.rel_err_after:.4f} | "
                    f"norm={r_res.norm_ratio_before:.4f}->{r_res.norm_ratio_after:.4f} (m={r_res.best_mult})",
                    flush=True,
                )
            del tok_l, act_l, W_d0, Y_target, z
            if (l + 1) % 4 == 0:
                mx.clear_cache()

    elif mode == "causal_onpolicy":
        assert parent_mlps is not None, "causal_onpolicy mode requires `parent_mlps` for on-demand teacher targets"
        from nt_fast_engine import _router_topk

        # Build compact calibration token batches (<= 8K-12K tokens total -> < 400 MiB GPU state!)
        if corpus_ids is not None:
            id_batches = [mx.array(np.asarray(b, dtype=np.int32), dtype=mx.int32) for b in corpus_ids]
        else:
            from nt_routing_bakeoff import _load_balanced_buckets

            vault = TeacherOracleVault(Path(vault_dir))
            bks = _load_balanced_buckets(
                str(vault.meta["corpus_spec"]),
                max_seq_len=int(causal_max_seq_len),
                batch_size=int(causal_batch_size),
                max_traces=int(causal_max_traces),
                dedup_prefixes=True,
            )
            id_batches = [mx.array(bk["ids_np"], dtype=mx.int32) for bk in bks]

        net = e.model.model
        h_S = [mx.tile(net.embed_tokens(z_b), (1, 1, 4)) for z_b in id_batches]
        mx.eval(*h_S)
        pos_cache: Dict[Tuple[int, int], Any] = {}

        def _get_pos(B_b: int, T_b: int):
            if (B_b, T_b) not in pos_cache:
                pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
            return pos_cache[(B_b, T_b)]

        target_set = set(target_layers)
        max_l = max(target_layers) if target_layers else -1
        causal_tok_w = build_causal_transition_weights_np(
            [np.asarray(z_b, dtype=np.int32) for z_b in id_batches],
            ctrl_weight_mult=float(ctrl_weight_mult),
            pivot_weight_mult=float(pivot_weight_mult),
            post_tool_window=int(post_tool_window),
            pivot_token_ids=pivot_token_ids,
        )
        for l in range(max_l + 1):
            tl = time.monotonic()
            blk = model_layers[l]
            att = blk.linear_attn if blk.is_linear else blk.self_attn
            mlp = blk.mlp

            x_list, hxc_list, mic_list = [], [], []
            for bi, z_b in enumerate(id_batches):
                B_b, T_b = int(z_b.shape[0]), int(z_b.shape[1])
                hs = h_S[bi]
                if "ple" in blk and not getattr(e, "_ple_off", False):
                    blk.ple.ple_embedding.schedule_host_inputs(z_b, None)
                    hs = hs + blk.ple(hs, z_b, None, None if blk.is_linear else "causal")
                a_in, ha, ia = blk.attn_hyper_connection(hs)
                a_out = att(a_in, mask=None, cache=None) if blk.is_linear else att(
                    a_in, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                )
                xc, hxc, mic = blk.mlp_hyper_connection(ha, write=(a_out, ia))
                mx.eval(xc, hxc, mic)
                x_list.append(xc)
                hxc_list.append(hxc)
                mic_list.append(mic)

            mlp_u = unwrap_hyper_mlp(mlp)
            if l in target_set and isinstance(getattr(mlp_u, "switch_mlp", None), PackedBucketed1Shot):
                sw = mlp_u.switch_mlp
                orig_mlp = parent_mlps[l]
                sw_orig = ensure_parent_switch_mlp(orig_mlp)

                x_flat_parts, y_t_parts, idx_parts, w_parts, ir_parts = [], [], [], [], []
                for xc, hxc in zip(x_list, hxc_list):
                    xv = xc.reshape(-1, D_MODEL)
                    hxv = hxc.reshape(-1, 4 * D_MODEL)
                    rms = mx.sqrt(mx.mean(hxv.astype(mx.float32) ** 2, axis=-1))
                    inv_r = 1.0 / mx.maximum(rms, 1e-4)
                    lg = orig_mlp.gate(xv).astype(mx.float32)
                    idx_o, prob_o = _router_topk(lg, orig_mlp.norm_topk_prob)
                    y_t = mx.sum(sw_orig(xv, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
                    mx.eval(xv, y_t, idx_o, prob_o, inv_r)
                    x_flat_parts.append(xv.astype(mx.bfloat16))
                    y_t_parts.append(np.asarray(y_t, dtype=np.float32))
                    idx_parts.append(np.asarray(idx_o, dtype=np.int32))
                    w_parts.append(np.asarray(prob_o, dtype=np.float32))
                    ir_parts.append(np.asarray(inv_r, dtype=np.float32))
                release_parent_switch_mlp(orig_mlp)

                X_bf_all = mx.concatenate(x_flat_parts, axis=0)
                ir_all = np.concatenate(ir_parts, axis=0)
                route_idx = np.concatenate(idx_parts, axis=0)
                route_w_eff = np.concatenate(w_parts, axis=0) * ir_all[:, None]
                Y_target = np.concatenate(y_t_parts, axis=0) * ir_all[:, None]

                tok_l, act_l, W_d0, live_ids, offsets, loc_map = _extract_student_bucket_acts_and_down_mlx(
                    sw, X_bf_all, route_idx, route_w_eff
                )
                del X_bf_all, x_flat_parts

                r_res = reanchor_down_norm_preserving_fast(
                    tok_l, act_l, Y_target, W_d0, offsets,
                    tok_weights=causal_tok_w,
                    ridge_alpha=ridge_alpha, mult_grid=mult_grid, scale_mode=scale_mode, norm_blend=norm_blend, use_gpu=True,
                )
                del tok_l, act_l, W_d0, Y_target
                gc.collect()
                mx.clear_cache()
                _update_student_bucket_down_inplace_mlx(sw, r_res.W_down_new, offsets, loc_map)
                dt_l = (time.monotonic() - tl) * 1000.0
                layer_reports.append(
                    dict(
                        layer=l,
                        rel_before=r_res.rel_err_before,
                        rel_after=r_res.rel_err_after,
                        norm_before=r_res.norm_ratio_before,
                        norm_after=r_res.norm_ratio_after,
                        best_mult=r_res.best_mult,
                        dt_ms=round(dt_l, 1),
                    )
                )
                if verbose and (l == target_layers[0] or l == target_layers[-1] or (l + 1) % 10 == 0):
                    print(
                        f"  [reanchor causal L{l:02d}] {dt_l:5.1f}ms | rel={r_res.rel_err_before:.4f}->{r_res.rel_err_after:.4f} | "
                        f"norm={r_res.norm_ratio_before:.4f}->{r_res.norm_ratio_after:.4f} (m={r_res.best_mult})",
                        flush=True,
                    )
                del r_res

            # Advance h_S on-policy through the newly re-anchored layer!
            if l < max_l:
                for bi in range(len(id_batches)):
                    yc = mlp(x_list[bi])
                    hs_next = hxc_list[bi] + (yc[..., None, :] * mic_list[bi][..., None]).reshape(hxc_list[bi].shape)
                    mx.eval(hs_next)
                    h_S[bi] = hs_next
            del x_list, hxc_list, mic_list
            gc.collect()
            mx.clear_cache()
        del h_S, id_batches
    else:
        raise ValueError(f"Unknown reanchor_core_onpolicy_fast mode: {mode}")

    mx.clear_cache()
    wall_s = round(time.monotonic() - t_all, 2)
    mean_rel_b = round(float(np.mean([r["rel_before"] for r in layer_reports])), 4) if layer_reports else 0.0
    mean_rel_a = round(float(np.mean([r["rel_after"] for r in layer_reports])), 4) if layer_reports else 0.0
    mean_nr_b = round(float(np.mean([r["norm_before"] for r in layer_reports])), 4) if layer_reports else 1.0
    mean_nr_a = round(float(np.mean([r["norm_after"] for r in layer_reports])), 4) if layer_reports else 1.0
    if verbose:
        print(
            f"[fast_obs REANCHOR DONE ({mode})] {len(layer_reports)}L in {wall_s}s | "
            f"mean_rel={mean_rel_b:.4f}->{mean_rel_a:.4f} | mean_norm_ratio={mean_nr_b:.4f}->{mean_nr_a:.4f}",
            flush=True,
        )
    return dict(
        mode=mode,
        wall_s=wall_s,
        n_layers=len(layer_reports),
        mean_rel_before=mean_rel_b,
        mean_rel_after=mean_rel_a,
        mean_norm_ratio_before=mean_nr_b,
        mean_norm_ratio_after=mean_nr_a,
        layers=layer_reports,
    )


__all__ = [
    "OBSHessianResult",
    "OBSSpectrumCurve",
    "OBSPruneResult",
    "CoupledMoEOBSResult",
    "ReanchorResult",
    "inspect_sharded_ckpt_meta",
    "reconstruct_live_mask_from_buckets_np",
    "build_packed_bucket_expert_map_np",
    "load_sharded_packed_moe_fast",
    "compute_batched_U_from_H_cpu",
    "compute_obs_hessian_and_inv_fast",
    "compute_obs_spectrum_curve",
    "obs_prune_matrix_fast",
    "obs_prune_batched_fast",
    "reanchor_down_norm_preserving_fast",
    "coupled_moe_obs_layer_fast",
    "reanchor_core_onpolicy_fast",
]
