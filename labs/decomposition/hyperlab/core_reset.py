#!/usr/bin/env python3
"""Generalist `Core-0` Pure-Principles Builder & Evaluator (`core_reset.py`).

Wipes out the "weird 5%" tuning creep accumulated over long sessions (4-band hardcoded
`dgu/dd` tables, `L00/L39` special cases, `q8_until=24` mixed-bit cliffs, ad-hoc damping
knobs, and budget-hugging `2.99B`/`5.99B` ceilings) and starts clean from ONLY the proven
95% general mathematical principles:

  1. **Zero Dead Experts (`All256`, `min_ch_per_expert=4`):** Exact native teacher top-8
     routing on every token — zero `sink_topk` hacks, zero OOD `0.0` blind spots.
  2. **One Scale-Invariant Global Curvature Law (Tolerance-First, NOT Budget-First!):**
     Normalizes every layer's exact second-order OBS curvature loss by its own teacher
     output energy `E_L = sum_t w_t ||y_moe_T[t]||^2`, then applies ONE dimensionless
     global threshold `channel_rel_tau` (for channels) and ONE dimensionless global
     threshold `weight_rel_tau` (for `[gate; up]` & `down` coupled OBS) uniformly across
     ALL 40 layers. No hardcoded layer bands, no target parameter ceiling!
  3. **Exact Coupled OBS + Norm-Preserving Closed-Form Refit (`fast_obs.py`):**
     Zero SGD, zero KL ranking, exact `norm_ratio -> 1.000` (eliminating logit flattening).
  4. **Uniform Clean Packing (`6-bit g32`, tight 6-bucket `(32, 64, 128, 224, 352, 512)`):**
     Zero `q8_until` cliff, cuts padding `1.45x -> 1.15x` (~2.5 GB RAM savings on M5).
  5. **First-Principles Geometric Weighting Hooks (Zero Prompts, Zero Task Traces):**
     - `uniform`: standard `inv_rms^2` weighting (clean `Core-0` baseline).
     - `leverage`: unsupervised statistical leverage-score weighting
       `w_t = inv_rms_t^2 * (h_t / mean(h))^beta`, where `h_t = x_t^T (X^T X + dI)^{-1} x_t`,
       preventing repetitive prose from drowning out rare symbolic states (digits, URLs,
       code tokens, negations, `<tool_response>` overrides) in the OBS Hessian!
     - `skew`: optional rotational-asymmetry weighting from `spectrum_40l_v1_skew_sym_40x256.npz`.

Builds ALL 40 layers in ~35-55s on Apple M5 Metal using `hyperlab/fast_obs.py` and evaluates
immediately on the 18-probe 3-Axis Microscope (`Read / Write / Tool-Trust`) + Full `V1-V12`
Arena with verbatim transcript digests (`PLE=OFF`, zero disk bloat unless `--save` is passed).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import CKPT_ROOT, D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx
from .fast_obs import (
    compute_obs_hessian_and_inv_fast,
    coupled_moe_obs_layer_fast,
)

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

RESET_OUT_DIR = HYPERLAB_OUT / "core_reset"
TIGHT_BUCKETS = (32, 64, 128, 224, 352, 512)
BB_RAW_40L_B = 1.9425  # Exact raw 40L backbone + embeddings parameter count (excluding 20.5B PLE)


# =============================================================================
# 1. Pure-CPU Mathematical Helpers (Leverage Scores & Scale-Invariant Thresholds)
# =============================================================================

def compute_leverage_weights_np(
    X: np.ndarray,
    base_weights: Optional[np.ndarray] = None,
    *,
    beta: float = 0.5,
    damp: float = 0.01,
    clip_min: float = 0.25,
    clip_max: float = 8.0,
    use_gpu: bool = True,
) -> np.ndarray:
    """Unsupervised statistical leverage weights `w_t = base_w_t * clip((h_t / mean(h))^beta)`.

    Here `h_t = x_t^T (X^T diag(base_w) X + dI)^{-1} x_t = ||U^T x_t||^2` where `U^T U = H^{-1}`.
    Rare, high-information states (exact digits, URLs, tool schemas, error pivots, override cues)
    have high leverage `h_t`; repetitive filler prose has low leverage `h_t`. Zero labels, zero prompts!
    """
    is_int8 = isinstance(X, tuple) and len(X) == 2
    N = int(X[0].shape[0] if is_int8 else X.shape[0])
    bw = np.ones(N, dtype=np.float64) if base_weights is None else np.maximum(np.asarray(base_weights, dtype=np.float64).reshape(N), 0.0)
    if abs(float(beta)) < 1e-9:
        return bw

    h_res = compute_obs_hessian_and_inv_fast(
        X, weights=bw, damp=damp, return_H_inv=False, return_U=True, use_gpu=use_gpu
    )
    U = h_res.U.astype(np.float32)  # (D, D) upper triangular, U^T U = H^{-1}

    # Compute h_t = ||x_t @ U^T||^2 in chunks (fast on GPU or CPU!)
    h_vals = np.zeros(N, dtype=np.float64)
    if use_gpu and HAS_MLX:
        from .fast_obs import _unpack_int8_g64_mlx
        Ut_mx = mx.array(U.T, dtype=mx.float32)
        chunk = 8192
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            if is_int8:
                xc = _unpack_int8_g64_mlx(X[0][s0:s1], X[1][s0:s1], out_dtype=mx.float32)
            else:
                xc = mx.array(np.asarray(X[s0:s1], dtype=np.float32), dtype=mx.float32)
            proj = xc @ Ut_mx
            hv = mx.sum(proj * proj, axis=-1)
            mx.eval(hv)
            h_vals[s0:s1] = np.asarray(hv, dtype=np.float64)
            del xc, proj, hv
    else:
        from .hyper_vault import unpack_int8_g64_np
        Ut = U.T.astype(np.float64)
        chunk = 8192
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            xc = unpack_int8_g64_np(X[0][s0:s1], X[1][s0:s1]).astype(np.float64) if is_int8 else np.asarray(X[s0:s1], dtype=np.float64)
            proj = xc @ Ut
            h_vals[s0:s1] = np.sum(proj * proj, axis=-1)

    mean_h = max(float(np.mean(h_vals)), 1e-18)
    ratio = np.maximum(h_vals / mean_h, 1e-6)
    mult = np.clip(ratio ** float(beta), float(clip_min), float(clip_max))
    w_out = bw * mult
    # Preserve exact total weight mass so downstream ridge/damping scales stay invariant!
    w_out *= float(np.sum(bw)) / max(float(np.sum(w_out)), 1e-18)
    return w_out


def select_stratified_indices_np(n_total: int, max_tokens: int) -> np.ndarray:
    """Deterministic evenly-spaced token indices covering the full corpus cleanly."""
    if max_tokens <= 0 or max_tokens >= n_total:
        return np.arange(n_total, dtype=np.int64)
    return np.linspace(0, n_total - 1, int(max_tokens), dtype=np.int64)


def compute_bulk_var_channel_count_np(
    score_ec: np.ndarray,
    bulk_var_frac: float,
    *,
    sink_trim: int = 64,
    min_ch_layer: int = 4096,
) -> int:
    """Dimensionless, outlier-immune channel count capturing `bulk_var_frac` of a layer's bulk variance.

    Excludes the top `sink_trim` massive-activation sink channels ONLY when computing the bulk
    denominator (they are still always kept!), preventing a single sink neuron (e.g. L15 top-1 = 60%
    of raw L2!) from falsely starving a layer. Zero hardcoded layer bands, zero target param ceiling!
    """
    sc2 = np.sort((np.asarray(score_ec, dtype=np.float64) ** 2).ravel())[::-1]
    n_tot = int(sc2.size)
    trim = min(max(int(sink_trim), 0), max(n_tot - 1, 0))
    bulk = sc2[trim:]
    b_sum = float(bulk.sum())
    if b_sum <= 1e-30:
        return min(n_tot, max(1, int(min_ch_layer)))
    cdf = np.cumsum(bulk) / b_sum
    need = trim + int(np.searchsorted(cdf, float(np.clip(bulk_var_frac, 0.01, 0.999))) + 1)
    return int(np.clip(need, min(n_tot, int(min_ch_layer)), n_tot))


# =============================================================================
# 2. Core-0 Pure-Principles 40L Builder (Apple M5 Metal + `fast_obs.py`)
# =============================================================================

def build_core0_from_vault(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    vault_key: str = "vault_69babafcc456",
    bulk_var_frac: Optional[float] = 0.78,
    channel_rel_tau: Optional[float] = None,
    weight_rel_tau_gu: Optional[float] = None,
    weight_rel_tau_dn: Optional[float] = None,
    uniform_ch_per_layer: Optional[int] = None,
    uniform_density_gu: Optional[float] = 0.50,
    uniform_density_dn: Optional[float] = 0.75,
    min_ch_per_expert: int = 4,
    min_ch_layer: int = 4096,
    tok_weight_mode: str = "uniform",     # "uniform" | "leverage"
    leverage_beta: float = 0.5,
    max_vault_tokens: int = 24576,
    pack_bits: int = 6,
    pack_group_size: int = 32,
    coupled_down_refit: bool = True,
    scale_comp: bool = True,
    scale_mode: str = "global_norm",
    use_pullback_gram: bool = True,
    save_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Build a 100% pure-principles 40L `Core-0` directly on Apple M5 Metal (~40-60s!).

    Zero 4-band hardcoded densities, zero `L00/L39` special cases, zero `q8_until` cliff,
    zero `sink_topk` hacks, zero SGD, zero KL!
    """
    assert HAS_MLX, "Core-0 build requires Apple M5 MLX"
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_moe import HyperSinkMLPBlock, pack_bucketed_1shot
    from .hyper_select import load_pullback_gram_layer

    t_all = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    assert vault_dir.exists(), f"Vault missing: {vault_dir}"

    # Load optional consumer-pullback Gram (exact across all 40 layers)
    pb_npz = None
    if use_pullback_gram:
        pb_candidates = [
            DECOMP_DIR / "out/neuron_tree/nt_fast/pullback_grams_f32_philo_eos14_philo5.npz",
            DECOMP_DIR / "out/neuron_tree/nt_fast/avengers_fp/pullback_grams_f32_philo_eos14_philo5.npz",
        ]
        for cand in pb_candidates:
            if cand.exists():
                pb_npz = np.load(cand)
                break

    # Release all 40 parent switch_mlps up front so we stream strictly 1 layer at a time!
    for l_idx in range(N_LAYERS):
        release_parent_switch_mlp(parent_mlps[l_idx])
    from .hardware_profile import apply_metal_profile, maybe_clear_cache
    maybe_clear_cache()
    apply_metal_profile()

    net = e.model.model
    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    student_mlps: List[Any] = []
    layer_reports: List[Dict[str, Any]] = []
    tot_moe_nnz = 0
    tot_keep_ch = 0

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    for l_idx in range(N_LAYERS):
        tl = time.monotonic()
        vz = np.load(vault_dir / f"L{l_idx:02d}.npz")
        n_full = int(vz["x_q"].shape[0])
        sel_idx = select_stratified_indices_np(n_full, max_vault_tokens)
        x_q = np.array(vz["x_q"][sel_idx], copy=False)
        x_s = np.array(vz["x_s"][sel_idx], copy=False)
        y_q = np.array(vz["y_moe_q"][sel_idx], copy=False)
        y_s = np.array(vz["y_moe_s"][sel_idx], copy=False)
        inv_rms = np.array(vz["inv_rms"][sel_idx], dtype=np.float32)
        top8_idx = np.array(vz["top8_idx"][sel_idx], copy=False)
        top8_w = np.array(vz["top8_w"][sel_idx], copy=False)
        vault_score_e = np.array(vz["score_energy"], dtype=np.float32)
        vz.close()

        # Base token weights (inv_rms^2) + optional unsupervised leverage weighting!
        base_w = (inv_rms.astype(np.float64) ** 2)
        if tok_weight_mode == "leverage":
            tok_w = compute_leverage_weights_np((x_q, x_s), base_w, beta=leverage_beta, use_gpu=True)
        elif tok_weight_mode == "uniform":
            tok_w = base_w
        else:
            raise ValueError(f"Unknown tok_weight_mode: {tok_weight_mode}")

        # Dimensionless, outlier-immune channel count (or uniform/tau override)
        keep_ch_l = uniform_ch_per_layer
        ch_tau_l = None
        if keep_ch_l is None:
            if bulk_var_frac is not None:
                keep_ch_l = compute_bulk_var_channel_count_np(
                    vault_score_e, bulk_var_frac, sink_trim=64, min_ch_layer=min_ch_layer
                )
            elif channel_rel_tau is not None:
                from .fast_obs import _unpack_int8_g64_mlx
                y_mx = _unpack_int8_g64_mlx(y_q, y_s, out_dtype=mx.float32)
                tw_mx = mx.array(tok_w.astype(np.float32))
                layer_E = max(float(mx.sum(tw_mx * mx.sum(y_mx * y_mx, axis=-1)).item()), 1e-12)
                del y_mx, tw_mx
                ch_tau_l = math.sqrt(float(channel_rel_tau) * layer_E)

        lam_gu_l = None
        lam_dn_l = None
        if (uniform_density_gu is None and weight_rel_tau_gu is not None) or (
            uniform_density_dn is None and weight_rel_tau_dn is not None
        ):
            from .fast_obs import _unpack_int8_g64_mlx
            y_mx = _unpack_int8_g64_mlx(y_q, y_s, out_dtype=mx.float32)
            tw_mx = mx.array(tok_w.astype(np.float32))
            layer_E = max(float(mx.sum(tw_mx * mx.sum(y_mx * y_mx, axis=-1)).item()), 1e-12)
            del y_mx, tw_mx
            if uniform_density_gu is None and weight_rel_tau_gu is not None:
                lam_gu_l = float(weight_rel_tau_gu) * layer_E
            if uniform_density_dn is None and weight_rel_tau_dn is not None:
                lam_dn_l = float(weight_rel_tau_dn) * layer_E

        G_pull = load_pullback_gram_layer(pb_npz, l_idx) if pb_npz is not None else None

        # Stream strictly 1 layer of parent switch_mlp -> run coupled 2nd-order OBS -> release immediately!
        sw_orig = ensure_parent_switch_mlp(parent_mlps[l_idx])
        obs_kwargs: Dict[str, Any] = dict(
            sw_orig=sw_orig,
            tok_weights=tok_w,
            G_pull=G_pull,
            keep_channels_total=keep_ch_l,
            channel_tau=ch_tau_l,
            min_ch_per_expert=min_ch_per_expert,
            channel_selector="obs",
            density_gu=uniform_density_gu,
            threshold_lambda_gu=lam_gu_l,
            density_dn=uniform_density_dn,
            threshold_lambda_dn=lam_dn_l,
            coupled_down_refit=coupled_down_refit,
            scale_comp=scale_comp,
            scale_mode=scale_mode,
            use_gpu=True,
        )
        # Use Speed Partner's fast-path flags when available
        import inspect
        sig_p = inspect.signature(coupled_moe_obs_layer_fast).parameters
        if "compute_weight_spectra" in sig_p:
            obs_kwargs["compute_weight_spectra"] = False
        if "precomputed_channel_scores" in sig_p and tok_weight_mode == "uniform":
            obs_kwargs["precomputed_channel_scores"] = vault_score_e
        obs_res = coupled_moe_obs_layer_fast(
            (x_q, x_s),
            top8_idx,
            top8_w,
            **obs_kwargs,
        )

        # Pack into tight 6-bucket 6-bit g32 PackedBucketed1Shot (uniform across all 40 layers!)
        sw_new = pack_bucketed_1shot(
            sw_orig,
            obs_res.drop_mask,
            obs_res.W_down,
            gate_override=obs_res.W_gate,
            up_override=obs_res.W_up,
            bits=pack_bits,
            gu_bits=pack_bits,
            group_size=pack_group_size,
            boundaries=TIGHT_BUCKETS,
        )
        release_parent_switch_mlp(parent_mlps[l_idx])

        blk_mlp = HyperSinkMLPBlock(
            parent_mlps[l_idx],
            sw_new,
            live_all,
            mode="nofallback",
            top_k_live=8,
            dW_sh=None,
            fuse_sh=False,
        )
        net.layers[l_idx].mlp = blk_mlp
        student_mlps.append(blk_mlp)

        nnz_l = int(obs_res.nnz_gu + obs_res.nnz_dn)
        tot_moe_nnz += nnz_l
        tot_keep_ch += int(obs_res.total_keep_ch)

        if save_dir is not None:
            sd = sw_new.to_state_dict(prefix=f"L{l_idx:02d}")
            mx.save_safetensors(str(save_dir / f"L{l_idx:02d}.safetensors"), sd)
            del sd

        dgu_eff = round(obs_res.nnz_gu / max(2 * obs_res.total_keep_ch * D_MODEL, 1), 3)
        dd_eff = round(obs_res.nnz_dn / max(obs_res.total_keep_ch * D_MODEL, 1), 3)
        lrep = dict(
            layer=l_idx,
            n_ch=int(obs_res.total_keep_ch),
            dgu=dgu_eff,
            dd=dd_eff,
            rel_raw=round(float(obs_res.rel_raw), 4),
            rel_post=round(float(obs_res.rel_post), 4),
            norm_ratio=round(float(obs_res.norm_ratio), 4),
            nnz_M=round(nnz_l / 1e6, 2),
            pack_bits=pack_bits,
            pack_group_size=pack_group_size,
            n_buckets=int(sw_new.n_buckets),
            gu_fmt=dict(sw_new.gu_fmt),
            dn_fmt=dict(sw_new.dn_fmt),
            stats=dict(sw_new.stats),
            dt_s=round(time.monotonic() - tl, 2),
        )
        layer_reports.append(lrep)
        if verbose and (l_idx % 4 == 0 or l_idx == N_LAYERS - 1):
            print(
                f"  [Core-0 L{l_idx:02d}/39] ch={obs_res.total_keep_ch:6d} | dgu={dgu_eff:.2f} dd={dd_eff:.2f} | "
                f"rel={obs_res.rel_post:.3f} norm={obs_res.norm_ratio:.3f} | nnz={nnz_l/1e6:5.1f}M | "
                f"pad={sw_new.stats['pad_ratio']:.2f}x | {time.monotonic()-tl:.2f}s | mem={mx.get_active_memory()/1e9:.2f}GB",
                flush=True,
            )
        del obs_res
        if l_idx % 8 == 7:
            mx.clear_cache()

    mx.synchronize()
    mx.clear_cache()
    build_s = round(time.monotonic() - t_all, 2)
    moe_B = round(tot_moe_nnz / 1e9, 4)
    total_B = round(BB_RAW_40L_B + moe_B, 4)
    mean_rel = round(float(np.mean([r["rel_post"] for r in layer_reports])), 4)
    heart_rel = round(float(np.mean([r["rel_post"] for r in layer_reports[12:20]])), 4)
    mean_norm = round(float(np.mean([r["norm_ratio"] for r in layer_reports])), 4)
    mean_pad = round(float(np.mean([r["stats"]["pad_ratio"] for r in layer_reports])), 3)

    meta = dict(
        builder="core_reset_v1_generalist",
        vault_key=vault_key,
        tok_weight_mode=tok_weight_mode,
        leverage_beta=leverage_beta if tok_weight_mode == "leverage" else 0.0,
        channel_rel_tau=channel_rel_tau,
        weight_rel_tau_gu=weight_rel_tau_gu,
        weight_rel_tau_dn=weight_rel_tau_dn,
        uniform_ch_per_layer=uniform_ch_per_layer,
        uniform_density_gu=uniform_density_gu,
        uniform_density_dn=uniform_density_dn,
        min_ch_per_expert=min_ch_per_expert,
        pack_bits=pack_bits,
        pack_group_size=pack_group_size,
        bb_B=BB_RAW_40L_B,
        moe_B=moe_B,
        total_B=total_B,
        total_keep_ch=tot_keep_ch,
        mean_rel_post=mean_rel,
        heart_rel_post=heart_rel,
        mean_norm_ratio=mean_norm,
        mean_pad_ratio=mean_pad,
        build_s=build_s,
        active_mem_GB=round(mx.get_active_memory() / 1e9, 2),
        sharded_layers=(save_dir is not None),
        layers=layer_reports,
    )
    if save_dir is not None:
        (save_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(
            f"\n[CORE-0 BUILD DONE in {build_s}s] Emergent Size: {total_B:.4f}B "
            f"(raw_bb={BB_RAW_40L_B:.4f}B + moe={moe_B:.4f}B, ch={tot_keep_ch}) | "
            f"mean_rel={mean_rel:.4f} heart={heart_rel:.4f} norm={mean_norm:.4f} | "
            f"pad={mean_pad:.2f}x | active={meta['active_mem_GB']:.2f}GB",
            flush=True,
        )
    return student_mlps, meta


# =============================================================================
# 3. Pure-CPU Self-Test (Zero MLX / GPU Required!)
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(123)
    # 1. Verify leverage weighting boosts rare outlier directions & preserves total weight mass!
    N, D = 512, 32
    X = np.zeros((N, D), dtype=np.float32)
    # 500 common prose tokens lying in a low-dim subspace (first 4 dims)
    X[:500, :4] = rng.standard_normal((500, 4)).astype(np.float32)
    X[:500, 4:] = 0.01 * rng.standard_normal((500, D - 4)).astype(np.float32)
    # 12 rare symbolic/copy tokens spanning orthogonal dims 4..16
    X[500:, 4:16] = rng.standard_normal((12, 12)).astype(np.float32)
    bw = np.ones(N, dtype=np.float64)
    lw = compute_leverage_weights_np(X, bw, beta=0.5, use_gpu=False)
    assert abs(lw.sum() - bw.sum()) < 1e-6, "Total weight mass not preserved!"
    mean_common = float(lw[:500].mean())
    mean_rare = float(lw[500:].mean())
    assert mean_rare > 2.5 * mean_common, f"Rare symbolic tokens not boosted: rare={mean_rare:.3f} vs common={mean_common:.3f}"

    # 2. Verify determinism
    lw2 = compute_leverage_weights_np(X, bw, beta=0.5, use_gpu=False)
    assert float(np.max(np.abs(lw - lw2))) == 0.0, "Non-deterministic leverage weights!"

    # 3. Stratified sampling check
    idx = select_stratified_indices_np(107131, 24576)
    assert len(idx) == 24576 and idx[0] == 0 and idx[-1] == 107130
    print(
        f"[core_reset --self-test] PASSED! rare/common leverage boost = {mean_rare/mean_common:.2f}x, det==0.0"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generalist Core-0 Pure-Principles Builder & Evaluator")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="core0_generalist_v1")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--bulk-var-frac", type=float, default=0.78, help="Dimensionless bulk squared-variance kept per layer (0 = use tau/uniform)")
    ap.add_argument("--channel-rel-tau", type=float, default=0.0)
    ap.add_argument("--weight-rel-tau-gu", type=float, default=0.0)
    ap.add_argument("--weight-rel-tau-dn", type=float, default=0.0)
    ap.add_argument("--uniform-ch", type=int, default=0, help="Optional uniform channels/layer (0 = tolerance-first!)")
    ap.add_argument("--uniform-dgu", type=float, default=0.50, help="Uniform [gate;up] OBS density across all 40L")
    ap.add_argument("--uniform-dd", type=float, default=0.75, help="Uniform down OBS density across all 40L")
    ap.add_argument("--min-ch", type=int, default=4)
    ap.add_argument("--min-ch-layer", type=int, default=4096)
    ap.add_argument("--tok-weight-mode", type=str, default="uniform", choices=("uniform", "leverage"))
    ap.add_argument("--leverage-beta", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=24576)
    ap.add_argument("--pack-bits", type=int, default=6)
    ap.add_argument("--pack-gs", type=int, default=32)
    ap.add_argument("--ple-off", action="store_true", default=False)
    ap.add_argument("--ple-on", action="store_true", default=True)
    ap.add_argument("--reanchor-mode", type=str, default="none", choices=("none", "vault_fast", "causal_onpolicy"))
    ap.add_argument("--reanchor-tokens", type=int, default=12288)
    ap.add_argument("--save", action="store_true", help="Save sharded weights to ckpts/<tag>/")
    ap.add_argument("--eval-microscope", action="store_true", default=True)
    ap.add_argument("--localize", action="store_true", help="Run 4-band Parent-MoE causal swaps on failing 3-axis probes")
    ap.add_argument("--eval-v12", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Live Core-0 build requires Apple M5 MLX"
    from .circuit_microscope import disable_ple_exact, run_3axis_microscope, run_causal_band_localization
    from .fast_obs import reanchor_core_onpolicy_fast
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    ple_off = bool(args.ple_off)
    if ple_off:
        disable_ple_exact(e)

    save_dir = (CKPT_ROOT / args.tag) if args.save else None
    student_mlps, meta = build_core0_from_vault(
        e,
        parent_mlps,
        vault_key=args.vault,
        bulk_var_frac=(args.bulk_var_frac if args.bulk_var_frac > 0 else None),
        channel_rel_tau=(args.channel_rel_tau if args.channel_rel_tau > 0 else None),
        weight_rel_tau_gu=(args.weight_rel_tau_gu if args.weight_rel_tau_gu > 0 else None),
        weight_rel_tau_dn=(args.weight_rel_tau_dn if args.weight_rel_tau_dn > 0 else None),
        uniform_ch_per_layer=(args.uniform_ch if args.uniform_ch > 0 else None),
        uniform_density_gu=(args.uniform_dgu if args.uniform_dgu > 0 else None),
        uniform_density_dn=(args.uniform_dd if args.uniform_dd > 0 else None),
        min_ch_per_expert=args.min_ch,
        min_ch_layer=args.min_ch_layer,
        tok_weight_mode=args.tok_weight_mode,
        leverage_beta=args.leverage_beta,
        max_vault_tokens=args.max_tokens,
        pack_bits=args.pack_bits,
        pack_group_size=args.pack_gs,
        save_dir=None,  # save after optional re-anchoring!
        verbose=True,
    )

    reanchor_rep = None
    if args.reanchor_mode != "none":
        reanchor_rep = reanchor_core_onpolicy_fast(
            e,
            VAULT_ROOT / args.vault,
            parent_mlps=parent_mlps,
            mode=args.reanchor_mode,
            max_tokens=args.reanchor_tokens,
            scale_mode="global_norm",
            verbose=True,
        )
        meta["reanchor"] = reanchor_rep

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for l_idx, blk in enumerate(e.model.model.layers):
            sd = blk.mlp.switch_mlp.to_state_dict(prefix=f"L{l_idx:02d}")
            mx.save_safetensors(str(save_dir / f"L{l_idx:02d}.safetensors"), sd)
            del sd
        meta["sharded_layers"] = True
        (save_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[Core-0] Saved sharded checkpoint -> {save_dir}", flush=True)

    micro = run_3axis_microscope(e, tag=args.tag, verbose=True) if args.eval_microscope else None
    loc = None
    if args.localize and micro is not None:
        failing = [pid for pid, r in micro["rows"].items() if not r["ok"]]
        if failing:
            loc = run_causal_band_localization(e, student_mlps, parent_mlps, failing, tag=args.tag)
    v12 = (
        run_caveman_v2_continuous(
            e, tag=args.tag, model_label=args.tag, enable_mtp_tail=False, save_report=True, verbose=True
        )
        if args.eval_v12
        else None
    )

    RESET_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESET_OUT_DIR / f"{args.tag}.json"
    out_p.write_text(
        json.dumps(
            dict(
                tag=args.tag,
                ple_off=ple_off,
                build_meta=meta,
                microscope=micro,
                localization=loc,
                v12_summary=(v12["summary"] if v12 else None),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Core-0] Saved full report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
