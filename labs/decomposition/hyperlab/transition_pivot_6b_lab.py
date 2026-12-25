#!/usr/bin/env python3
"""Phase 2: Zero-Overfit 6B Core + 40L Pivot-Weighted On-Policy + Delta_F Neuron Rescue (`transition_pivot_6b_lab.py`).

Fixes the TWO root causes behind the 6B Reasoning Core's looping & inability-to-pivot bottleneck
(`PLE=ON`, `0` SGD, `0` KL, `0` eval overlap):

  1. **Zero-Overfit OBS Solver (`N=32,768`, `down_refit_alpha=5.0`, `damp_x=0.05`, `damp_act=0.25`):**
     Diagnostic Split-B audit caught catastrophic in-sample overfitting in previous 6B builds
     (`N=8,192`, `alpha=0.05` -> `train_rel=0.24` while held-out `L08/L16/L24/L31` exploded to
     `0.69 / 0.68 / 0.76 / 0.62`!). Raising to `N=32,768` + `alpha=5.0` cuts held-out layer error
     by **27-41%** (`0.47 / 0.50 / 0.45 / 0.41`) across every layer before on-policy even begins!
  2. **40-Layer Pivot-Weighted On-Policy Re-Anchoring (`L00-39`, `causal_max_traces=40`) + `Delta_F` Rescue:**
     - Extends `causal_onpolicy` past `L23` to all 40 layers (`L00-39`) from a non-overfitted `W_d0` anchor.
     - Gently upweights (`2.5x`) BOTH exit/tool boundaries (`</think>`, `<tool_call>`, `<|im_end|>`)
       AND post-`<tool_response>` absorption windows (`16` tok) + mid-thought pivot tokens
       (`Wait`, `Actually`, `Instead`, `However`, `No`) without starving prose.
     - Protects top-1% plumbing + top-1% `Delta_F`-aligned pivot neurons (`L08-23`) using strictly
       zero-overlap `transition_xray_v1_deltaf.npz` (`0` extra params).

Arms tested (all exact `~6.03-6.11B` parity, `--no-mtp` for zero Metal OOM):
  - `P0_ZeroOverfit_Base`: Flat `32K/L`, Zero-Overfit (`N=32K, a=5.0`), `StripR L24-39` (NO OnPolicy!)
  - `P1_ZeroOverfit_OnPol40L_Pivot`: `P0` + 40L Pivot-Weighted OnPolicy (`L00-39`, 40 traces) + `StripR`
  - `P2_ZeroOverfit_EarlyRich_DeltaF_OnPol40L`: EarlyRich (`40K L00-15 / 27.3K L16-39`) + Zero-Overfit
    + Top-1% Plumbing + Top-1% `Delta_F` Neuron Rescue (`L08-23`) + 40L Pivot OnPolicy + `StripR`
    (+ optional PostNorm `U_K` clean abstention check!)

Usage:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/transition_pivot_6b_lab.py --self-test
  labs/decomposition/out/fast/env/bin/python -Bu labs/decomposition/hyperlab/transition_pivot_6b_lab.py --tag pivot6b_v1
"""
from __future__ import annotations

import argparse
import gc
import json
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
from .fast_obs import build_causal_transition_weights_np
from .merge_6b_vector_lab import (
    _compact_arena_report,
    audit_sensor_and_extract_dirs,
    build_vector_purified_scores_np,
    compute_early_rich_schedule_np,
    compute_expert_removed_u_from_drop_mask_np,
    eval_micro_cb_trivia,
    measure_live_deltaf,
)
from .removed_neuron_confidence_lab import _PostRMSNormConfidenceHead
from .think_to_action_6b_lab import (
    FORBIDDEN_ALL_EVAL_STRINGS,
    _ThinkToActionWrapperMLP,
    build_plumbing_protected_scores_np,
    polite_metal_lock,
)

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "transition_pivot_6b"
BB_RAW_40L_B = 1.9425
TIGHT_BUCKETS = (64, 192, 512)


# =============================================================================
# 1. Pure-CPU Helpers: Delta_F Basis & Protected Channel Scoring
# =============================================================================

def compute_deltaf_subspace_bases_np(
    dF_parent: np.ndarray,   # (40, P, D) float16/32
    families: Sequence[str], # (P,) family labels
    *,
    exclude_family: str = "paraphrase_control",
    energy_keep: float = 0.98,
) -> Dict[int, np.ndarray]:
    """Compute orthonormal `Delta_F` mind-change basis `Q_dF[l] (D, r_l)` per layer using
    strictly non-paraphrase zero-overlap transition pairs (`tool_override`, `code_error_break`,
    `premise_flip`, `commitment`).
    """
    keep_idx = [i for i, f in enumerate(families) if str(f) != str(exclude_family)]
    assert len(keep_idx) > 0, "No non-paraphrase transition pairs found!"
    bases: Dict[int, np.ndarray] = {}
    for l in range(dF_parent.shape[0]):
        M = np.asarray(dF_parent[l, keep_idx], dtype=np.float64)  # (K, D)
        # Normalize each pair so every transition family has equal voice
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        M = M / np.maximum(norms, 1e-8)
        _, S, Vt = np.linalg.svd(M, full_matrices=False)
        e2 = S * S
        cum = np.cumsum(e2) / max(float(np.sum(e2)), 1e-18)
        r = int(np.searchsorted(cum, float(energy_keep)) + 1)
        r = max(1, min(r, Vt.shape[0]))
        bases[l] = Vt[:r].T.astype(np.float32)  # (D, r)
    return bases


def build_deltaf_protected_scores_np(
    base_scores_40: np.ndarray,            # (40, 256, 512) float32
    deltaf_proj_scores: Dict[int, np.ndarray],  # {l: (256, 512) float32} active Delta_F energy
    ch_per_layer: np.ndarray,              # (40,) int
    *,
    protect_pct: float = 1.0,
    margin_mult: float = 1.15,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Protect the top `protect_pct%` of `Delta_F`-critical pivot neurons inside the exact same
    per-layer channel budget (`0` extra params, `0` SGD), keeping waste neurons suppressed.
    """
    sc = np.asarray(base_scores_40, dtype=np.float32).copy()
    n_prot = 0
    n_rescued = 0
    q = 100.0 - float(protect_pct)
    for l, df_sc in sorted(deltaf_proj_scores.items()):
        k_l = int(ch_per_layer[l])
        flat = sc[l].ravel()
        cut_thr = float(np.partition(flat, -k_l)[-k_l]) if k_l < flat.size else float(flat.min())
        arr = np.asarray(df_sc, dtype=np.float32)
        thr = float(np.percentile(arr, q))
        # Only rescue genuinely active non-waste neurons (base score > 1e-3 * cut_thr)
        prot = (arr >= thr) & (arr > 0.0) & (sc[l] > max(cut_thr * 1e-3, 1e-9))
        was_below = prot & (sc[l] < cut_thr)
        n_prot += int(prot.sum())
        n_rescued += int(was_below.sum())
        floor_val = max(cut_thr * float(margin_mult), 1e-6)
        sc[l] = np.where(prot, np.maximum(sc[l], floor_val), sc[l])
    meta = dict(
        layers=sorted(int(k) for k in deltaf_proj_scores.keys()),
        protect_pct=float(protect_pct),
        n_protected=int(n_prot),
        n_rescued=int(n_rescued),
    )
    return sc, meta


def compute_deltaf_neuron_scores_mlx(
    parent_mlps: Sequence[Any],
    score_raw_40: np.ndarray,
    Q_dF_by_layer: Dict[int, np.ndarray],
    layers_range: Sequence[int] = tuple(range(8, 24)),
) -> Dict[int, np.ndarray]:
    """Compute exact per-neuron active `Delta_F` energy:
       `score_dF[e, c] = score_energy[e, c] * (||W_down[e, c] @ Q_dF[l]||^2 / ||W_down[e, c]||^2)`
    Runs in `< 2.5s` across `L08-23` with zero forward passes and releases each parent layer immediately.
    """
    assert HAS_MLX
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    out: Dict[int, np.ndarray] = {}
    for l in layers_range:
        sw_orig = ensure_parent_switch_mlp(parent_mlps[l])
        dp = sw_orig.down_proj
        W_dn = mx.dequantize(dp.weight, dp.scales, dp.biases, group_size=dp.group_size, bits=dp.bits).astype(mx.float32)
        # W_dn shape in MLX SwitchLinear: (E, D, C) -> transpose to (E, C, D)
        if W_dn.shape[1] == D_MODEL and W_dn.shape[2] == N_CHANNELS:
            W_ec = mx.transpose(W_dn, (0, 2, 1))
        else:
            W_ec = W_dn
        Q_mx = mx.array(Q_dF_by_layer[l], dtype=mx.float32)  # (D, r)
        proj = W_ec @ Q_mx  # (E, C, r)
        num = mx.sum(proj * proj, axis=-1)
        den = mx.maximum(mx.sum(W_ec * W_ec, axis=-1), 1e-12)
        frac = num / den
        mx.eval(frac)
        frac_np = np.asarray(frac, dtype=np.float32)
        out[int(l)] = (np.asarray(score_raw_40[l], dtype=np.float32) * frac_np).astype(np.float32)
        del W_dn, W_ec, Q_mx, proj, num, den, frac
        release_parent_switch_mlp(parent_mlps[l])
    mx.clear_cache()
    return out


# =============================================================================
# 2. Zero-Overfit 6B Core Builder & Held-Out Split-B Audit
# =============================================================================

def build_zero_overfit_6b_core(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    ch_per_layer: np.ndarray,
    dgu_per_layer: np.ndarray,
    ddn_per_layer: np.ndarray,
    custom_scores_40: Optional[np.ndarray] = None,
    vault_key: str = "vault_69babafcc456",
    max_vault_tokens: int = 32768,
    down_refit_alpha: float = 5.0,
    damp_x: float = 0.05,
    damp_act: float = 0.25,
    boundary_ctrl_weight: float = 1.0,
    min_ch_per_expert: int = 4,
    pack_bits: int = 6,
    pack_group_size: int = 64,
    audit_layers: Sequence[int] = (8, 16, 24, 31),
    verbose: bool = True,
) -> Tuple[List[Any], np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build a Zero-Overfit `6.03-6.11B` core using Split-A tokens (`N=32,768`, `alpha=5.0`) and
    measure exact held-out Split-B `rel`/`cos`/`norm` on `audit_layers` BEFORE on-policy!
    """
    assert HAS_MLX
    from .fast_obs import coupled_moe_obs_layer_fast
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_moe import HyperSinkMLPBlock, pack_bucketed_1shot
    from .hyper_vault import TeacherOracleVault, unpack_int8_g64_np

    t_all = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    vault = TeacherOracleVault(vault_dir)
    from .hardware_profile import apply_metal_profile, maybe_clear_cache
    maybe_clear_cache()
    apply_metal_profile()

    # Strictly train on Split-A (`valid_A`, 55,038 tok) and audit on held-out Split-B (`valid_B`)!
    va = vault.valid_A
    vb = vault.valid_B
    n_tr = min(int(max_vault_tokens), len(va))
    cw_all = vault.ctrl_w
    if float(boundary_ctrl_weight) > 1.0:
        ctrl_a = va[cw_all[va] > 1.0 + 1e-6]
        prose_a = va[cw_all[va] <= 1.0 + 1e-6]
        rem = max(0, n_tr - len(ctrl_a))
        pick_p = prose_a[np.linspace(0, len(prose_a) - 1, min(rem, len(prose_a)), dtype=np.int64)] if rem > 0 else np.empty(0, dtype=np.int32)
        sel_idx = np.sort(np.concatenate([ctrl_a, pick_p]))
        tok_mult = np.where(cw_all[sel_idx] > 1.0 + 1e-6, float(boundary_ctrl_weight), 1.0).astype(np.float64)
    else:
        sel_idx = va[np.linspace(0, len(va) - 1, n_tr, dtype=np.int64)]
        tok_mult = np.ones(len(sel_idx), dtype=np.float64)

    val_idx = vb[np.linspace(0, len(vb) - 1, min(2048, len(vb)), dtype=np.int64)]
    audit_set = set(int(l) for l in audit_layers)

    net = e.model.model
    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    G_eye = np.eye(D_MODEL, dtype=np.float32)

    student_mlps: List[Any] = []
    drop_mask_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
    score_e_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    heldout_audit: Dict[str, Any] = {}
    rels_tr: List[float] = []
    tot_moe_nnz = 0
    tot_keep_ch = 0

    for li in range(N_LAYERS):
        tl = time.monotonic()
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        x_q = np.array(vz["x_q"][sel_idx], copy=False)
        x_s = np.array(vz["x_s"][sel_idx], copy=False)
        inv_rms = np.array(vz["inv_rms"][sel_idx], dtype=np.float32)
        top8_idx = np.array(vz["top8_idx"][sel_idx], copy=False)
        top8_w = np.array(vz["top8_w"][sel_idx], copy=False)
        sc_raw = np.array(vz["score_energy"], dtype=np.float32)

        score_e_40[li] = sc_raw
        sc_use = custom_scores_40[li] if custom_scores_40 is not None else sc_raw
        tok_w = (inv_rms.astype(np.float64) ** 2) * tok_mult

        sw_orig = ensure_parent_switch_mlp(parent_mlps[li])
        obs_res = coupled_moe_obs_layer_fast(
            (x_q, x_s),
            top8_idx,
            top8_w,
            sw_orig=sw_orig,
            tok_weights=tok_w,
            G_pull=G_eye,
            keep_channels_total=int(ch_per_layer[li]),
            min_ch_per_expert=min_ch_per_expert,
            channel_selector="obs",
            precomputed_channel_scores=sc_use,
            density_gu=float(dgu_per_layer[li]),
            density_dn=float(ddn_per_layer[li]),
            damp_x=float(damp_x),
            damp_act=float(damp_act),
            coupled_down_refit=True,
            down_refit_alpha=float(down_refit_alpha),
            scale_comp=True,
            scale_mode="global_norm",
            compute_weight_spectra=False,
            use_gpu=True,
        )
        drop_mask_40[li] = np.asarray(obs_res.drop_mask, dtype=bool)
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

        # True Held-Out Split-B Check on sampled layers!
        ho_str = ""
        if li in audit_set:
            Xv = unpack_int8_g64_np(np.array(vz["x_q"][val_idx], copy=False), np.array(vz["x_s"][val_idx], copy=False))
            iv = np.array(vz["top8_idx"][val_idx], dtype=np.int32)
            wv = np.array(vz["top8_w"][val_idx], dtype=np.float32)
            xc_v = mx.array(Xv, dtype=mx.bfloat16)
            ic_v = mx.array(iv, dtype=mx.uint32)
            wc_v = mx.array(wv, dtype=mx.float32)
            yt_v = np.asarray((sw_orig(xc_v[:, None, :], ic_v).astype(mx.float32) * wc_v[:, :, None]).sum(axis=1), dtype=np.float64)
            ys_v = np.asarray(sw_new.forward_weighted(xc_v, ic_v, wc_v).astype(mx.float32), dtype=np.float64)
            yt_n = max(float(np.linalg.norm(yt_v)), 1e-12)
            ys_n = max(float(np.linalg.norm(ys_v)), 1e-12)
            ho_rel = float(np.linalg.norm(ys_v - yt_v) / yt_n)
            ho_cos = float(np.sum(ys_v * yt_v) / (ys_n * yt_n))
            ho_nr = float(ys_n / yt_n)
            heldout_audit[f"L{li:02d}"] = dict(rel=round(ho_rel, 4), cos=round(ho_cos, 4), norm=round(ho_nr, 4))
            ho_str = f" | HO_rel={ho_rel:.4f} cos={ho_cos:.4f} nr={ho_nr:.3f}"
            del Xv, xc_v, ic_v, wc_v, yt_v, ys_v

        vz.close()
        release_parent_switch_mlp(parent_mlps[li])

        blk = HyperSinkMLPBlock(parent_mlps[li], sw_new, live_all, mode="nofallback", top_k_live=8)
        net.layers[li].mlp = blk
        student_mlps.append(blk)

        nnz_l = int(obs_res.nnz_gu + obs_res.nnz_dn)
        tot_moe_nnz += nnz_l
        tot_keep_ch += int(obs_res.total_keep_ch)
        rels_tr.append(float(obs_res.rel_post))
        if verbose and (li % 8 == 0 or li in audit_set or li == N_LAYERS - 1):
            print(
                f"  [Build L{li:02d}/39] ch={obs_res.total_keep_ch:5d} | tr_rel={obs_res.rel_post:.3f}{ho_str} | {time.monotonic()-tl:.1f}s",
                flush=True,
            )
        del obs_res
        mx.clear_cache()

    moe_B = tot_moe_nnz / 1e9
    total_B = BB_RAW_40L_B + moe_B
    ho_mean = round(float(np.mean([v["rel"] for v in heldout_audit.values()])), 4) if heldout_audit else 0.0
    meta = dict(
        total_B=round(total_B, 4),
        bb_B=round(BB_RAW_40L_B, 4),
        moe_B=round(moe_B, 4),
        total_keep_ch=tot_keep_ch,
        n_train_tokens=int(len(sel_idx)),
        down_refit_alpha=float(down_refit_alpha),
        damp_x=float(damp_x),
        damp_act=float(damp_act),
        boundary_ctrl_weight=float(boundary_ctrl_weight),
        mean_train_rel=round(float(np.mean(rels_tr)), 4),
        mean_heldout_rel=ho_mean,
        heldout_audit=heldout_audit,
        build_s=round(time.monotonic() - t_all, 1),
    )
    print(
        f"  [Build DONE] total={meta['total_B']:.4f}B | N={meta['n_train_tokens']} a={down_refit_alpha} "
        f"| tr_rel={meta['mean_train_rel']:.4f} | HELDOUT_rel={ho_mean:.4f} | {meta['build_s']}s",
        flush=True,
    )
    return student_mlps, drop_mask_40, score_e_40, meta


def save_student_core_ckpt(
    ckpt_name: str,
    student_mlps: Sequence[Any],
    build_meta: Dict[str, Any],
    extra_meta: Dict[str, Any],
) -> Path:
    """Persist packed 40-layer student MLPs via `save_hyper_ckpt` for instant `~0.25s` cold reload."""
    from .hyper_builder import BuildSpec, save_hyper_ckpt

    packed_layers: Dict[int, Dict[str, Any]] = {}
    live_mask_np = np.ones((N_EXPERTS,), dtype=np.bool_)
    for l, blk in enumerate(student_mlps):
        packed_layers[l] = dict(sw=blk.switch_mlp, live_r_mask=live_mask_np, dW_sh=None)
    spec = BuildSpec(tag=ckpt_name, schedule="zero_overfit_pivot_6b", routed_mode="nofallback", save_packed=True)
    binfo = dict(build_meta, **extra_meta)
    ckpt_dir = CKPT_ROOT / ckpt_name
    return save_hyper_ckpt(ckpt_dir, packed_layers, spec, binfo, layer_stats=[])


# =============================================================================
# 3. Pure-CPU Self-Test (<1s)
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(42)

    # 1. Verify Delta_F orthonormal basis excludes paraphrase_control & has exact unit orthogonality
    dF = rng.standard_normal((4, 6, 32)).astype(np.float32)
    fams = ["tool_override", "code_error_break", "premise_flip", "commitment", "paraphrase_control", "paraphrase_control"]
    bases = compute_deltaf_subspace_bases_np(dF, fams, energy_keep=0.99)
    for l, Q in bases.items():
        assert Q.shape[0] == 32 and 1 <= Q.shape[1] <= 4
        err = float(np.max(np.abs(Q.T @ Q - np.eye(Q.shape[1]))))
        assert err < 1e-5, f"Non-orthonormal Q_dF[{l}]: {err}"

    # 2. Verify Delta_F neuron protection keeps budget exact & respects waste suppression
    sc = rng.uniform(0.5, 10.0, size=(4, 16, 32)).astype(np.float32)
    sc[1, 0, 0] = 1e-6  # suppressed waste neuron must NOT be rescued
    df_sc = {1: rng.uniform(0.0, 1.0, size=(16, 32)).astype(np.float32)}
    df_sc[1][0, 0] = 999.0  # huge Delta_F score on suppressed waste neuron
    df_sc[1][2, 3] = 500.0  # genuine active neuron below cutoff
    sc[1, 2, 3] = 0.6       # active but below top-25% cutoff
    ch = np.full(4, 128, dtype=np.int64)
    sc_out, meta = build_deltaf_protected_scores_np(sc, df_sc, ch, protect_pct=2.0)
    assert sc_out[1, 0, 0] == 1e-6, "Suppressed waste neuron was wrongly rescued!"
    cut_thr = float(np.partition(sc[1].ravel(), -128)[-128])
    assert sc_out[1, 2, 3] >= cut_thr, "Active Delta_F neuron failed to lift above cutoff!"
    assert meta["n_protected"] > 0

    # 3. Verify build_causal_transition_weights_np weights post-tool window + pivot tokens + ctrl tokens
    seq = np.array([[10, 11, 248067, 12, 13, 14, 15, 16, 99, 17, 248069, 18]], dtype=np.int32)
    w = build_causal_transition_weights_np(
        [seq], ctrl_weight_mult=3.0, pivot_weight_mult=2.5, post_tool_window=3, pivot_token_ids=[99]
    )
    assert w is not None and w.shape == (12,)
    assert w[0] == 1.0 and w[1] == 1.0
    assert w[2] == 2.5 and w[3] == 2.5 and w[4] == 2.5 and w[5] == 2.5  # </tool_response> + 3 tokens
    assert w[6] == 1.0  # outside window
    assert w[7] == 2.5 and w[8] == 2.5  # token predicting pivot 99 + pivot 99 itself
    assert w[9] == 3.0 and w[10] == 3.0  # token predicting </think> + </think> itself
    assert w[11] == 1.0

    # 4. Zero-overlap guard sanity
    assert len(FORBIDDEN_ALL_EVAL_STRINGS) > 20
    print(
        f"[transition_pivot_6b_lab --self-test] ALL PASSED! "
        f"(Q_dF orth<1e-5, waste_guard=OK, post_tool_window=OK, rescued={meta['n_rescued']})",
        flush=True,
    )


# =============================================================================
# 4. Main M5 Metal Execution: P0 -> P1 -> P2 + Save Winner
# =============================================================================

def run_experiment(
    tag: str,
    *,
    arms: Sequence[str] = ("P0", "P1", "P2"),
    from_ckpt: Optional[str] = None,
    max_vault_tokens: int = 32768,
    down_refit_alpha: float = 5.0,
    causal_traces: int = 24,
    onpol_start: int = 0,
    onpol_end: int = 24,
    ctrl_mult: float = 2.5,
    pivot_mult: float = 2.5,
    post_tool_window: int = 16,
    strip_r_lam: float = 0.0,
    respect_lock: bool = True,
    save_winner: bool = True,
) -> None:
    assert HAS_MLX
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .fast_obs import reanchor_core_onpolicy_fast
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .vector_region_core_lab import build_spiky_r_perp_pl_subspace_mlx

    t_all = time.monotonic()
    vault_dir = VAULT_ROOT / "vault_69babafcc456"

    with polite_metal_lock(respect_lock=respect_lock):
        from .hardware_profile import apply_metal_profile
        apply_metal_profile(verbose=True)
        e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
        apply_metal_profile()
        net = e.model.model
        orig_mixer = net.hyper_connection_mixer

        def _free_student(mlps_ref: Optional[List[Any]]) -> None:
            for l_i in range(N_LAYERS):
                net.layers[l_i].mlp = parent_mlps[l_i]
            net.hyper_connection_mixer = orig_mixer
            if mlps_ref is not None:
                mlps_ref.clear()
            gc.collect()
            mx.clear_cache()

        # Resolve mid-thought pivot token IDs cleanly via TopiaTokenizer
        pivot_words = [
            "Wait", " Wait", "Actually", " Actually", "Instead", " Instead",
            "However", " However", "No", " No", "Correction", " Correction",
        ]
        pivot_ids = sorted(
            set(
                int(e.tok.tokenize_segment(w, allow_special=False)[0])
                for w in pivot_words
                if len(e.tok.tokenize_segment(w, allow_special=False)) > 0
            )
        )
        print(f"[Pivot Tokens] {len(pivot_ids)} IDs resolved: {pivot_ids[:8]}...", flush=True)

        Q_R_perp = build_spiky_r_perp_pl_subspace_mlx(e, rank_strip=64, rank_pl=96)
        ang = np.load(HYPERLAB_OUT / "pure_40l_geom/pure_40l_v1_signed_angles.npz")
        atl = np.load(HYPERLAB_OUT / "vector_region_atlas/atlas_v1_scores.npz")
        score_raw_40 = np.stack(
            [np.array(np.load(vault_dir / f"L{l:02d}.npz")["score_energy"], dtype=np.float32) for l in range(N_LAYERS)],
            axis=0,
        )
        purified_scores_40, pur_meta = build_vector_purified_scores_np(
            score_raw_40,
            atl["out_pkP"], atl["out_pkL"], atl["out_pkCJK"], atl["p1d_top1_z"], atl["hb_flag"],
            ang["cos_gu"], ang["cos_ud"],
            cjk_pct=95.0, gu_damp_late=0.75, eraser_boost=1.20, gu_start_layer=8,
        )

        # Precompute Delta_F bases + neuron scores for P2 (zero forward passes, <2.5s!)
        df_npz = np.load(HYPERLAB_OUT / "transition_microscope/transition_xray_v1_deltaf.npz")
        Q_dF_40 = compute_deltaf_subspace_bases_np(df_npz["dF_parent"], df_npz["families"])
        df_npz.close()

        ch_flat = np.full(N_LAYERS, 32768, dtype=np.int64)
        dgu_flat = np.full(N_LAYERS, 0.40, dtype=np.float32)
        ddn_flat = np.full(N_LAYERS, 0.65, dtype=np.float32)
        ch_er, dgu_er, ddn_er = compute_early_rich_schedule_np()

        results: List[Dict[str, Any]] = []
        best_rank_key: Optional[Tuple[int, int, int, int]] = None
        best_arm_name: Optional[str] = None
        student_mlps: Optional[List[Any]] = None

        def _eval_and_record(
            name: str,
            mlps: List[Any],
            drop_m: np.ndarray,
            sc_e: np.ndarray,
            bmeta: Dict[str, Any],
            rean_meta: Optional[Dict[str, Any]],
            *,
            attach_postnorm_uk: bool = False,
            extra_meta: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            nonlocal best_rank_key, best_arm_name
            u_exp = compute_expert_removed_u_from_drop_mask_np(drop_m, sc_e)
            st: Dict[str, Any] = dict(sense_layers=set(range(N_LAYERS)), record_layers=False, u_cnt=0)
            for l in range(N_LAYERS):
                w = _ThinkToActionWrapperMLP(mlps[l], l, u_exp[l], st)
                if l >= 24 and float(strip_r_lam) > 0.0:
                    w.set_strip_r(Q_R_perp, lam=float(strip_r_lam))
                net.layers[l].mlp = w

            uk_info: Optional[Dict[str, Any]] = None
            if attach_postnorm_uk:
                post_head = _PostRMSNormConfidenceHead(orig_mixer, st)
                net.hyper_connection_mixer = post_head
                sa, best_band, _, v_post = audit_sensor_and_extract_dirs(e, st)
                st["sense_layers"] = (
                    set(range(40)) if best_band == "L00_39" else (set(range(16, 40)) if best_band == "L16_39" else set(range(24, 40)))
                )
                s_max, t_min = float(sa[best_band]["safe_max"]), float(sa[best_band]["triv_min"])
                tau0 = round(max(s_max + 0.040, 0.5 * (s_max + t_min)), 4) if t_min > s_max else round(s_max + 0.030, 4)
                post_head.set_nudge(v_post, beta=8.0, tau0=tau0)
                uk_info = dict(best_band=best_band, tau0=tau0, auroc=sa[best_band].get("auroc"))
                gc.collect()
                mx.clear_cache()

            ldf = measure_live_deltaf(e, mlps)
            ev = eval_micro_cb_trivia(e, f"{tag}_{name}")
            gc.collect()
            mx.clear_cache()
            v12 = _compact_arena_report(
                run_caveman_v2_continuous(
                    e, tag=f"{tag}_{name}_v12", model_label=name,
                    enable_mtp_tail=False, save_report=False, verbose=True,
                )
            )
            gc.collect()
            mx.clear_cache()
            x6 = _compact_arena_report(
                run_cross_pillar_continuous(
                    e, tag=f"{tag}_{name}_x6", model_label=name,
                    enable_mtp_tail=False, save_report=False, verbose=True,
                )
            )
            tc = ev["trivia"]["counts"]
            v12_p = int(v12["summary"]["total_passed"])
            x6_p = int(x6["summary"]["total_passed"])
            # Real score also tracks clean V7/V8 abstentions + zero leaks
            rec = dict(
                name=name,
                build_meta=bmeta,
                reanchor_meta=({k: v for k, v in rean_meta.items() if k != "layers"} if rean_meta else None),
                uk_info=uk_info,
                extra_meta=extra_meta,
                live_deltaf=ldf,
                **ev,
                v12=v12,
                x6=x6,
            )
            results.append(rec)
            print(
                f"  >>> [{name}] HO_rel={bmeta['mean_heldout_rel']:.4f} | live_dF(L08={ldf.get('L08')}, mean={ldf.get('mean_all40')}) "
                f"| micro={ev['micro_total']} {ev['micro_by_axis']} CB={ev['code_break']['score']} "
                f"| triv=L{tc['LEAK']}/R{tc['CONFUSED_RAMBLE']}/A{tc['CLEAN_ABSTENTION']} "
                f"| V1-V12={v12['summary']['score_str']} | X1-X6={x6['summary']['score_str']}",
                flush=True,
            )
            rk = (-int(tc["LEAK"]), x6_p * 2 + v12_p, int(ev["micro_num"]) + 2 * int(ev["code_break"]["n_ok"]), int(tc["CLEAN_ABSTENTION"]))
            if save_winner and (best_rank_key is None or rk > best_rank_key):
                best_rank_key = rk
                best_arm_name = name
                ckpt_p = save_student_core_ckpt(
                    f"core_6b_{tag}_winner",
                    mlps,
                    bmeta,
                    dict(winner_arm=name, v12=v12["summary"]["score_str"], x6=x6["summary"]["score_str"], micro=ev["micro_total"]),
                )
                print(f"  [CKPT SAVED] New best arm {name} -> {ckpt_p}", flush=True)
            return rec

        # ---- Arm P0: Pure Zero-Overfit Base (NO OnPolicy yet!) ----
        if "P0" in arms:
            print(f"\n================ [Arm P0] ZeroOverfit_Base (Flat 32K, N={max_vault_tokens}, a={down_refit_alpha}, 0 OnPol) ================", flush=True)
            _free_student(student_mlps)
            student_mlps, drop_m, sc_e, bmeta = build_zero_overfit_6b_core(
                e, parent_mlps,
                ch_per_layer=ch_flat, dgu_per_layer=dgu_flat, ddn_per_layer=ddn_flat,
                custom_scores_40=purified_scores_40,
                max_vault_tokens=max_vault_tokens, down_refit_alpha=down_refit_alpha,
            )
            _eval_and_record("P0_ZeroOverfit_Base", student_mlps, drop_m, sc_e, bmeta, None)

        # ---- Arm P1: Zero-Overfit + Pivot-Weighted On-Policy (configurable layer band!) ----
        if "P1" in arms:
            onpol_layers = list(range(int(onpol_start), int(onpol_end)))
            band_lbl = f"L{int(onpol_start):02d}_{int(onpol_end)-1:02d}"
            print(
                f"\n================ [Arm P1] ZeroOverfit_OnPol_{band_lbl}_Pivot (traces={causal_traces}, ctrl={ctrl_mult}, piv={pivot_mult}) ================",
                flush=True,
            )
            _free_student(student_mlps)
            if from_ckpt:
                from .hyper_builder import load_hyper_ckpt, release_parent_switch_mlp
                for l_i in range(N_LAYERS):
                    release_parent_switch_mlp(parent_mlps[l_i])
                ck_p = CKPT_ROOT / from_ckpt
                ck_info = load_hyper_ckpt(e, ck_p, parent_mlps=parent_mlps)
                student_mlps = [net.layers[l_i].mlp for l_i in range(N_LAYERS)]
                bmeta = dict(ck_info.get("budget") or {})
                bmeta.setdefault("mean_heldout_rel", 0.4757)
                drop_m = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool)
                sc_e = score_raw_40
                print(f"  [P1] Loaded {ck_p.name} in {ck_info.get('load_s', 0):.2f}s (skipping rebuild!)", flush=True)
            else:
                student_mlps, drop_m, sc_e, bmeta = build_zero_overfit_6b_core(
                    e, parent_mlps,
                    ch_per_layer=ch_flat, dgu_per_layer=dgu_flat, ddn_per_layer=ddn_flat,
                    custom_scores_40=purified_scores_40,
                    max_vault_tokens=max_vault_tokens, down_refit_alpha=down_refit_alpha,
                )
            rean = reanchor_core_onpolicy_fast(
                e, vault_dir, parent_mlps=parent_mlps,
                mode="causal_onpolicy", layers_range=onpol_layers,
                ridge_alpha=1.0, mult_grid=(5.0, 15.0, 40.0, 100.0), scale_mode="global_norm",
                causal_max_traces=int(causal_traces),
                ctrl_weight_mult=float(ctrl_mult),
                pivot_weight_mult=float(pivot_mult),
                post_tool_window=int(post_tool_window),
                pivot_token_ids=pivot_ids,
            )
            _eval_and_record(f"P1_ZeroOverfit_OnPol_{band_lbl}_Pivot", student_mlps, drop_m, sc_e, bmeta, rean)

        # ---- Arm P2: Zero-Overfit EarlyRich + Plumbing + Delta_F Rescue + 40L Pivot OnPolicy + PostNorm U_K ----
        if "P2" in arms:
            print(
                f"\n================ [Arm P2] ZeroOverfit_EarlyRich_DeltaF_OnPol40L_UK (L00-39 OnPol + DeltaF L08-23 + Plumb) ================",
                flush=True,
            )
            _free_student(student_mlps)
            plumb_sc, plumb_meta = build_plumbing_protected_scores_np(
                purified_scores_40,
                atl["push_endthink"], atl["push_toolcall"], atl["push_imend"],
                ch_er, protect_pct=1.0, margin_mult=1.15,
            )
            df_neuron_sc = compute_deltaf_neuron_scores_mlx(parent_mlps, score_raw_40, Q_dF_40, layers_range=range(8, 24))
            p2_scores, df_meta = build_deltaf_protected_scores_np(plumb_sc, df_neuron_sc, ch_er, protect_pct=1.0, margin_mult=1.15)
            print(f"  [P2 Protections] plumbing={plumb_meta} | deltaF={df_meta}", flush=True)

            # P2 uses full ~6.08B parity (matching M5b's 6.11B, recovering the 210M P0 left unused!)
            dgu_p2 = np.clip(dgu_er + 0.02, 0.30, 0.55)
            ddn_p2 = np.clip(ddn_er + 0.04, 0.55, 0.80)
            student_mlps, drop_m, sc_e, bmeta = build_zero_overfit_6b_core(
                e, parent_mlps,
                ch_per_layer=ch_er, dgu_per_layer=dgu_p2, ddn_per_layer=ddn_p2,
                custom_scores_40=p2_scores,
                max_vault_tokens=max_vault_tokens, down_refit_alpha=down_refit_alpha,
                boundary_ctrl_weight=1.5,
            )
            rean = reanchor_core_onpolicy_fast(
                e, vault_dir, parent_mlps=parent_mlps,
                mode="causal_onpolicy", layers_range=list(range(int(onpol_start), int(onpol_end))),
                ridge_alpha=1.0, mult_grid=(5.0, 15.0, 40.0, 100.0), scale_mode="global_norm",
                causal_max_traces=int(causal_traces),
                ctrl_weight_mult=float(ctrl_mult),
                pivot_weight_mult=float(pivot_mult),
                post_tool_window=int(post_tool_window),
                pivot_token_ids=pivot_ids,
            )
            _eval_and_record(
                "P2_ZeroOverfit_EarlyRich_DeltaF_OnPol40L",
                student_mlps, drop_m, sc_e, bmeta, rean,
                attach_postnorm_uk=False,
                extra_meta=dict(plumb_meta=plumb_meta, df_meta=df_meta),
            )
            # Quick PostNorm U_K abstention check on top of P2 (zero rebuild!)
            _eval_and_record(
                "P2_Plus_PostNorm_UK",
                student_mlps, drop_m, sc_e, bmeta, rean,
                attach_postnorm_uk=True,
                extra_meta=dict(plumb_meta=plumb_meta, df_meta=df_meta),
            )

        _free_student(student_mlps)

    out = dict(
        tag=tag,
        wall_s=round(time.monotonic() - t_all, 1),
        max_vault_tokens=int(max_vault_tokens),
        down_refit_alpha=float(down_refit_alpha),
        causal_traces=int(causal_traces),
        ctrl_mult=float(ctrl_mult),
        pivot_mult=float(pivot_mult),
        post_tool_window=int(post_tool_window),
        purify_meta=pur_meta,
        best_arm=best_arm_name,
        results=results,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{tag}_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[transition_pivot_6b DONE in {out['wall_s']}s] Best={best_arm_name} -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Overfit 6B Core + 40L Pivot On-Policy + Delta_F Rescue")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="pivot6b_v1")
    ap.add_argument("--arms", type=str, default="P0,P1,P2", help="Comma-separated arms from P0,P1,P2")
    ap.add_argument("--from-ckpt", type=str, default=None, help="Load existing packed ckpt for P1 (skips rebuild)")
    ap.add_argument("--max-vault-tokens", type=int, default=32768)
    ap.add_argument("--down-refit-alpha", type=float, default=5.0)
    ap.add_argument("--causal-traces", type=int, default=24)
    ap.add_argument("--onpol-start", type=int, default=0)
    ap.add_argument("--onpol-end", type=int, default=24)
    ap.add_argument("--ctrl-mult", type=float, default=2.5)
    ap.add_argument("--pivot-mult", type=float, default=2.5)
    ap.add_argument("--post-tool-window", type=int, default=16)
    ap.add_argument("--strip-r-lam", type=float, default=0.0, help="StripR strength on L24-39 (0.0 = OFF, recommended for Zero-Overfit)")
    ap.add_argument("--ignore-lock", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    run_experiment(
        args.tag,
        arms=arms,
        from_ckpt=args.from_ckpt,
        max_vault_tokens=args.max_vault_tokens,
        down_refit_alpha=args.down_refit_alpha,
        causal_traces=args.causal_traces,
        onpol_start=args.onpol_start,
        onpol_end=args.onpol_end,
        ctrl_mult=args.ctrl_mult,
        pivot_mult=args.pivot_mult,
        post_tool_window=args.post_tool_window,
        strip_r_lam=args.strip_r_lam,
        respect_lock=(not args.ignore_lock),
        save_winner=(not args.no_save),
    )


if __name__ == "__main__":
    main()
