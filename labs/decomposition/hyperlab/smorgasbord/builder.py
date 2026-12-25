"""Flexible Accordion Checkpoint Builder & In-Memory Installer (`builder.py`).

Supports arbitrary accordion widths (`0%` bare backbone -> `0.1%` -> `0.5%` Micro-Jev -> `1%`
stretch -> `3%` -> `6%` -> `12.5%` 6B -> `25%` 10B), `floor=0..4`, `flat` or `adaptive_pow`
layer allocation, and all 4 zero-SGD reconstruction modes:
  - `base`  : Reuses cached 32K P0 `(H_x, teacher_acts)` from `studio_cache.py` (~15-28s)
  - `donor` : Donor-only coupled OBS fit on captured capability tokens (zero dilution!)
  - `raw`   : Untouched 35B teacher weight slice packed directly (~2-3s, zero refit!)
  - `zero`  : Exact `0%` routed Bare-Backbone Control (`n_buckets = 0`, `<0.2s`!)
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import D_MODEL, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from .._mlx_compat import HAS_MLX, mx
from . import BB_RAW_40L_B, PARAMS_PER_CHANNEL, SMORG_CKPT_ROOT
from .algebra import allocate_accordion_layers, mask_sha256, select_accordion_mask

ULTRA_SPARSE_BUCKETS = (32, 64, 128, 256, 512)
STANDARD_BUCKETS = (64, 192, 512)


def restore_parent_mlps(model: Any, parent_mlps: Sequence[Any]) -> None:
    """Restore original 35B parent MLPs onto `model.model.layers` in 0ms."""
    layers = model.model.layers
    for li, p_mlp in enumerate(parent_mlps):
        layers[li]["mlp"] = p_mlp


def install_packed_layers_inplace(
    model: Any,
    parent_mlps: Sequence[Any],
    packed: Dict[int, Dict[str, Any]],
    *,
    mtp_compat: bool = True,
) -> None:
    """Install in-memory `PackedBucketed1Shot` layers onto `model` with native `nofallback` routing."""
    assert HAS_MLX
    from ..hyper_moe import HyperSinkMLPBlock, MTPCompatMLP

    layers = model.model.layers
    for li in range(N_LAYERS):
        entry = packed[li]
        orig_mlp = parent_mlps[li]
        live_mx = mx.array(entry["live_r_mask"], dtype=mx.bool_)
        blk_h = HyperSinkMLPBlock(
            orig_mlp,
            entry["sw"],
            live_mx,
            mode="nofallback",
            top_k_live=8,
            dW_sh=entry.get("dW_sh"),
            fuse_sh=True,
        )
        layers[li]["mlp"] = MTPCompatMLP(blk_h) if mtp_compat else blk_h


def _pack_raw_slice_layer(
    sw_orig: Any,
    drop_l: np.ndarray,
    *,
    bits: int = 4,
    group_size: int = 32,
) -> Any:
    """Slice untouched 35B teacher weights for `~drop_l` and pack directly (zero refit!)."""
    assert HAS_MLX
    from nt_fast_engine import _dequant_experts
    from ..hyper_moe import PackedBucketed1Shot, pack_bucketed_1shot

    keep_l = ~np.asarray(drop_l, dtype=bool)
    total_keep = int(keep_l.sum())
    if total_keep == 0:
        fmt = dict(bits=int(bits), group_size=int(group_size), mode="affine")
        return PackedBucketed1Shot(buckets=[], gu_fmt=fmt, dn_fmt=fmt, stats={"n_buckets": 0, "total_keep": 0})

    live_ids = np.flatnonzero(keep_l.any(axis=1)).astype(np.int32)
    g_parts, u_parts, d_parts = [], [], []
    for st in range(0, len(live_ids), 32):
        sub_e = live_ids[st : min(len(live_ids), st + 32)].tolist()
        g_m, u_m, d_m = _dequant_experts(sw_orig, sub_e)
        mx.eval(g_m, u_m, d_m)
        g_np = np.asarray(g_m, dtype=np.float32)
        u_np = np.asarray(u_m, dtype=np.float32)
        d_np = np.asarray(d_m, dtype=np.float32)
        for j, ex in enumerate(sub_e):
            c_ids = np.flatnonzero(keep_l[ex]).astype(np.int32)
            g_parts.append(g_np[j, c_ids])
            u_parts.append(u_np[j, c_ids])
            d_parts.append(d_np[j, c_ids])

    W_g = np.concatenate(g_parts, axis=0)
    W_u = np.concatenate(u_parts, axis=0)
    W_d = np.concatenate(d_parts, axis=0)
    bounds = ULTRA_SPARSE_BUCKETS if group_size == 32 else STANDARD_BUCKETS
    return pack_bucketed_1shot(
        sw_orig,
        drop_l,
        W_d,
        gate_override=W_g,
        up_override=W_u,
        bits=bits,
        gu_bits=bits,
        group_size=group_size,
        boundaries=bounds,
    )


def build_accordion_model(
    e: Any,
    parent: Sequence[Any],
    *,
    name: str,
    scores_40: np.ndarray,
    total_keep_ch: int,
    out_dir: Path,
    layer_mode: str = "flat",
    layer_power: float = 0.75,
    floor: int = 0,
    fit_mode: str = "base",       # "base" | "donor" | "raw" | "zero"
    donor_acts_dir: Optional[Path] = None,
    down_refit_alpha: float = 5.0,
    bits: int = 4,
    group_size: int = 64,
    rng_seed: Optional[int] = None,
    scale_comp: bool = True,
    persist_ckpt: bool = False,
    install_inplace: bool = True,
    base_fit_cache_root: Optional[Path] = None,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """Build an accordion model at any size (`0% -> 25%`) and optionally install & persist it."""
    assert HAS_MLX
    from ..fast_obs import coupled_moe_obs_layer_fast
    from ..hardware_profile import maybe_clear_cache
    from ..hyper_builder import BuildSpec, ensure_parent_switch_mlp, save_hyper_ckpt
    from ..hyper_moe import PackedBucketed1Shot, pack_bucketed_1shot
    from ..studio_cache import (
        ensure_compact_hot_vault,
        ensure_teacher_act_cache_40_mlx,
        load_or_compute_hx_40_mlx,
    )

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    if total_keep_ch == 0:
        fit_mode = "zero"

    ch_per_layer = allocate_accordion_layers(
        scores_40,
        int(total_keep_ch),
        mode=layer_mode,
        power=layer_power,
        floor=floor,
    )
    drop = select_accordion_mask(scores_40, ch_per_layer, floor=floor, rng_seed=rng_seed)
    masks_dir = out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    np.save(masks_dir / f"mask_{name}.npy", drop)

    bounds = ULTRA_SPARSE_BUCKETS if group_size == 32 else STANDARD_BUCKETS
    packed: Dict[int, Dict[str, Any]] = {}
    eye = np.eye(D_MODEL, dtype=np.float32)
    nnz_total = 0

    vault = None
    hx = None
    teacher = None
    sample = None
    if fit_mode == "base":
        vault = ensure_compact_hot_vault(VAULT_ROOT / "vault_69babafcc456")
        fit_root = base_fit_cache_root or (out_dir / "fit_cache")
        opts = dict(
            max_vault_tokens=32768,
            hess_mode="p0",
            a_hess=0.0,
            rec_cache_dir=None,
            cache_root=fit_root,
        )
        hx = load_or_compute_hx_40_mlx(vault, damp_x=0.05, **opts)
        teacher = ensure_teacher_act_cache_40_mlx(parent, vault, **opts)
        sample = np.linspace(0, vault.n_A - 1, 32768, dtype=np.int64)

    for li in range(N_LAYERS):
        sw_orig = ensure_parent_switch_mlp(parent[li])
        drop_l = drop[li]
        live_l = (~drop_l).any(axis=1)
        keep_l_cnt = int((~drop_l).sum())

        if fit_mode == "zero" or keep_l_cnt == 0:
            fmt = dict(bits=int(bits), group_size=int(group_size), mode="affine")
            sw_new = PackedBucketed1Shot(buckets=[], gu_fmt=fmt, dn_fmt=fmt, stats={"n_buckets": 0, "total_keep": 0})
            packed[li] = dict(sw=sw_new, live_r_mask=live_l, dW_sh=None)
            continue

        if fit_mode == "raw":
            sw_new = _pack_raw_slice_layer(sw_orig, drop_l, bits=bits, group_size=group_size)
            nnz_total += keep_l_cnt * PARAMS_PER_CHANNEL
            packed[li] = dict(sw=sw_new, live_r_mask=live_l, dW_sh=None)
            continue

        if fit_mode == "base":
            data = vault.layer_train(li)
            obs = coupled_moe_obs_layer_fast(
                (data["x_q"][sample], data["x_s"][sample]),
                data["top8_idx"][sample],
                data["top8_w"][sample],
                sw_orig=sw_orig,
                tok_weights=data["inv_rms"][sample].astype(np.float64) ** 2,
                G_pull=eye,
                drop_mask=drop_l,
                keep_channels_total=None,
                min_ch_per_expert=floor,
                channel_selector="obs",
                precomputed_hx=hx[li],
                precomputed_a_orig_sorted=(teacher.layer(li) if bool(live_l.all()) else None),
                return_gpu_weights=True,
                density_gu=1.0,
                density_dn=1.0,
                damp_x=0.05,
                damp_act=0.25,
                coupled_down_refit=True,
                down_refit_alpha=float(down_refit_alpha),
                scale_comp=bool(scale_comp),
                scale_mode="global_norm",
                compute_weight_spectra=False,
                use_gpu=True,
            )
        elif fit_mode == "donor":
            assert donor_acts_dir is not None, "fit_mode='donor' requires donor_acts_dir"
            npz = np.load(donor_acts_dir / f"L{li:02d}.npz")
            x_q = npz["x_q"]
            x_s = npz["x_s"]
            t8i = npz["top8_idx"].astype(np.int32)
            t8w = npz["top8_w"].astype(np.float32)
            tok_w = npz["inv_rms"].astype(np.float64) ** 2
            obs = coupled_moe_obs_layer_fast(
                (x_q, x_s),
                t8i,
                t8w,
                sw_orig=sw_orig,
                tok_weights=tok_w,
                G_pull=eye,
                drop_mask=drop_l,
                keep_channels_total=None,
                min_ch_per_expert=floor,
                channel_selector="obs",
                return_gpu_weights=True,
                density_gu=1.0,
                density_dn=1.0,
                damp_x=0.05,
                damp_act=0.25,
                coupled_down_refit=True,
                down_refit_alpha=float(down_refit_alpha),
                scale_comp=bool(scale_comp),
                scale_mode="global_norm",
                compute_weight_spectra=False,
                use_gpu=True,
            )
        else:
            raise ValueError(f"Unknown fit_mode: {fit_mode}")

        sw_new = pack_bucketed_1shot(
            sw_orig,
            obs.drop_mask,
            obs.W_down,
            gate_override=obs.W_gate,
            up_override=obs.W_up,
            bits=bits,
            gu_bits=bits,
            group_size=group_size,
            boundaries=bounds,
        )
        nnz_total += int(obs.nnz_gu + obs.nnz_dn)
        packed[li] = dict(sw=sw_new, live_r_mask=live_l, dW_sh=None)
        del obs
        if li % 10 == 9:
            print(f"  [Build:{name} L{li+1:02d}/40] {time.monotonic() - t0:.1f}s", flush=True)

    maybe_clear_cache(force=True)
    build_s = round(time.monotonic() - t0, 2)
    live_per_l = (~drop).any(axis=2).sum(axis=1)
    budget = dict(
        name=name,
        total_B=round(BB_RAW_40L_B + nnz_total / 1e9, 4),
        routed_B=round(nnz_total / 1e9, 4),
        total_keep_ch=int(ch_per_layer.sum()),
        keep_pct=round(100.0 * int(ch_per_layer.sum()) / (N_LAYERS * N_EXPERTS * N_CHANNELS), 4),
        deleted_pct=round(100.0 * (1.0 - int(ch_per_layer.sum()) / (N_LAYERS * N_EXPERTS * N_CHANNELS)), 4),
        layer_mode=layer_mode,
        floor=int(floor),
        fit_mode=fit_mode,
        bits_routed=int(bits),
        group_size=int(group_size),
        mean_live_experts=round(float(live_per_l.mean()), 2),
        ch_per_layer=ch_per_layer.tolist(),
        mask_sha256=mask_sha256(drop),
        build_s=build_s,
    )

    if persist_ckpt and total_keep_ch > 0:
        ckpt_dir = SMORG_CKPT_ROOT / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        spec = BuildSpec(
            tag=name,
            schedule=f"accordion_{layer_mode}",
            routed_mode="nofallback",
            min_ch_per_expert=int(floor),
            max_vault_tokens=32768 if fit_mode == "base" else 0,
            bits_routed=int(bits),
            save_packed=True,
        )
        save_hyper_ckpt(ckpt_dir, packed, spec, budget, layer_stats=[])
        budget["ckpt_bytes"] = sum(p.stat().st_size for p in ckpt_dir.iterdir() if p.is_file())
        budget["ckpt_dir"] = str(ckpt_dir)

    builds_dir = out_dir / "builds"
    builds_dir.mkdir(parents=True, exist_ok=True)
    (builds_dir / f"{name}.json").write_text(json.dumps(budget, indent=2), encoding="utf-8")

    if install_inplace:
        install_packed_layers_inplace(e.model, parent, packed, mtp_compat=True)
    gc.collect()
    maybe_clear_cache(force=True)
    return packed, budget
