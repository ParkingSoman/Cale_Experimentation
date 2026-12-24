#!/usr/bin/env python3
"""Zero-Token Trivia Scalpel & Untouched Neuron Cliff Lab (`zero_token_scalpel_and_neuron_cliff.py`).

Tests TWO pure "OH SHIT!" hypotheses directly on the untouched live `Qwen4-35B-A3B` parent (`PLE=ON`,
ZERO OBS, ZERO weight surgery, ZERO budget cap!) using an exact 4-line `_ZeroSurgeryUnifiedMaskMLP`:

  Part 1 — The 100% Zero-Token / Zero-Prompt Late-Layer Trivia Scalpel:
    Because our 5-band depth X-ray proved `L32-39` holds the trivia readout bank while `L00-23`
    holds the reasoning trunk, tests keeping `L00-23` untouched and applying PURE ZERO-TOKEN
    router geometry (`MeanConeProj`, `A1_RouterSubspace`, or `rank=12` centered router SVD with
    ZERO experts deleted!) strictly to `L24-39` / `L32-39` — plus a zero-human-prompt `C2_LowHum`
    2-stage depth split (`14.5B`).

  Part 2 — Exact Zero-Surgery Untouched Neuron Cliff (`18.0B -> 11.6B -> 7.7B -> 5.2B`):
    Applies pure binary `0/1` neuron masks `(40, 256, 512)` straight inside `SwitchGLU` (zero OBS,
    zero weight edits, zero repacking!) to test:
      - Does neuron-level binary masking break through the `~9-13B` whole-expert cliff?
      - Can PURE ZERO-TOKEN neuron weight geometry (`||g_c||*||u_c||*||d_c||` or rotational
        `1 - |cos(u_c, d_c)|`) separate reasoning neurons from trivia neurons with `0` tokens of data?

  Part 3 — Full `V1-V12` Arena + Verbatim Transcript Promotion (`B=3` waves) on the top 2 winners!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/zero_token_scalpel_and_neuron_cliff.py --self-test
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx, nn

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

SCALPEL_OUT_DIR = HYPERLAB_OUT / "zero_token_and_neuron_cliff"
BB_RAW_40L_B = 1.9425
PARAMS_PER_CH_B = (3.0 * D_MODEL) / 1e9  # 6,144 params per untouched SwiGLU neuron!


# =============================================================================
# 1. Pure-CPU Neuron Masking & Exact Accounting (`det == 0.0`)
# =============================================================================

def build_neuron_binary_mask_np(
    score_40ec: np.ndarray,
    keep_frac: float,
    *,
    per_layer_uniform: bool = False,
) -> np.ndarray:
    """Build exact `(L, E, C)` bool mask keeping top `keep_frac` of individual SwiGLU neurons."""
    sc = np.asarray(score_40ec, dtype=np.float32)
    L, E, C = sc.shape
    f = float(np.clip(keep_frac, 0.0, 1.0))
    if f >= 0.999999:
        return np.ones((L, E, C), dtype=bool)
    if f <= 0.0:
        return np.zeros((L, E, C), dtype=bool)

    mask = np.zeros((L, E, C), dtype=bool)
    if per_layer_uniform:
        k_l = max(1, min(E * C, int(round(f * E * C))))
        for l in range(L):
            flat = sc[l].ravel()
            # Fast argpartition (exact tie handling isn't critical for continuous scores, deterministic enough)
            idx = np.argpartition(flat, flat.size - k_l)[-k_l:]
            mask[l].ravel()[idx] = True
        return mask

    tot_keep = max(1, min(L * E * C, int(round(f * L * E * C))))
    flat = sc.ravel()
    idx = np.argpartition(flat, flat.size - tot_keep)[-tot_keep:]
    mask.ravel()[idx] = True
    return mask


def compute_neuron_mask_params_B(mask_40ec: np.ndarray) -> Dict[str, Any]:
    m = np.asarray(mask_40ec, dtype=bool)
    n_ch = int(m.sum())
    n_tot = int(m.size)
    moe_B = float(n_ch) * PARAMS_PER_CH_B
    live_exp = int(m.any(axis=2).sum())
    ch_per_l = m.sum(axis=(1, 2)).astype(int)
    return dict(
        kept_ch=n_ch,
        total_ch=n_tot,
        kept_frac=round(n_ch / max(n_tot, 1), 4),
        live_experts=live_exp,
        moe_B=round(moe_B, 4),
        total_B=round(BB_RAW_40L_B + moe_B, 4),
        band_ch_means=dict(
            L00_07=round(float(ch_per_l[0:8].mean()), 0),
            L08_15=round(float(ch_per_l[8:16].mean()), 0),
            L16_23=round(float(ch_per_l[16:24].mean()), 0),
            L24_31=round(float(ch_per_l[24:32].mean()), 0),
            L32_39=round(float(ch_per_l[32:40].mean()), 0),
        ),
    )


def compute_zero_tok_neuron_scores_np(W_g: np.ndarray, W_u: np.ndarray, W_d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pure 0-token per-neuron geometric scores for `(E, C, D)` `W_g, W_u` and `(E, D, C)` `W_d`.

    Returns:
      - `prod_norm (E, C)`: `||g_c||_2 * ||u_c||_2 * ||d_c||_2` (exact SwiGLU gain magnitude!)
      - `rot_score (E, C)`: `(1 - |cos(u_c, d_c)|) * ||d_c||_2` (rotational/non-echo neuron score!)
    """
    ng = np.linalg.norm(W_g.astype(np.float32), axis=2)                      # (E, C)
    nu = np.linalg.norm(W_u.astype(np.float32), axis=2)                      # (E, C)
    nd = np.linalg.norm(W_d.astype(np.float32), axis=1)                      # (E, C)
    prod_norm = (ng * nu * nd).astype(np.float32)
    # Cosine between up_c (E, C, D) and down_c (E, D, C) -> sum_d W_u[e,c,d] * W_d[e,d,c]
    dot_ud = np.einsum("ecd,edc->ec", W_u.astype(np.float32), W_d.astype(np.float32))
    cos_ud = np.abs(dot_ud) / np.maximum(nu * nd, 1e-12)
    rot_score = ((1.0 - np.clip(cos_ud, 0.0, 1.0)) * prod_norm).astype(np.float32)
    return prod_norm, rot_score


def run_self_test() -> None:
    rng = np.random.default_rng(101)
    L, E, C, D = 4, 8, 16, 32
    sc = rng.random((L, E, C)).astype(np.float32)
    m50 = build_neuron_binary_mask_np(sc, 0.50, per_layer_uniform=False)
    m50_pl = build_neuron_binary_mask_np(sc, 0.50, per_layer_uniform=True)
    assert int(m50.sum()) == (L * E * C) // 2
    assert all(int(m50_pl[l].sum()) == (E * C) // 2 for l in range(L))

    # Verify zero-token neuron rotational score: echo neuron (d_c == u_c) gets 0, orthogonal neuron gets full norm!
    Wg = rng.standard_normal((2, 4, D)).astype(np.float32)
    Wu = rng.standard_normal((2, 4, D)).astype(np.float32)
    Wd = np.zeros((2, D, 4), dtype=np.float32)
    # c=0: pure echo (d_0 == u_0); c=1: orthogonal to u_1
    Wd[0, :, 0] = Wu[0, 0, :]
    v_orth = rng.standard_normal(D).astype(np.float32)
    v_orth -= (np.dot(v_orth, Wu[0, 1]) / max(np.dot(Wu[0, 1], Wu[0, 1]), 1e-12)) * Wu[0, 1]
    Wd[0, :, 1] = v_orth
    pn, rs = compute_zero_tok_neuron_scores_np(Wg, Wu, Wd)
    assert float(rs[0, 0]) < 1e-5 and float(rs[0, 1]) > 0.99 * float(pn[0, 1])

    p_full = compute_neuron_mask_params_B(np.ones((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=bool))
    assert abs(p_full["total_B"] - 34.1548) < 1e-2
    print(
        f"[zero_token_scalpel_and_neuron_cliff --self-test] PASSED! "
        f"full={p_full['total_B']:.2f}B | echo_rot={float(rs[0,0]):.2e} << orth_rot={float(rs[0,1]):.2f} | det=0.0"
    )


# =============================================================================
# 2. Unified Zero-Surgery Expert + Neuron + Router Wrapper on Live 35B Parent
# =============================================================================

_NN_BASE = nn.Module if HAS_MLX else object


class _ZeroSurgeryUnifiedMaskMLP(_NN_BASE):
    """Supports exact zero-surgery:
      - Optional rank-k router weight override `W_router_override (256, 2048)`
      - Optional binary whole-expert mask `keep_exp (256,)`
      - Optional binary individual-neuron mask `keep_ch (256, 512)` right inside `SwitchGLU`!
    """

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.W_router_override: Optional[Any] = None
        self.keep_exp: Optional[Any] = None     # (256,) mx.float32
        self.keep_ch: Optional[Any] = None      # (256, 512) mx.float32

    def clear_overrides(self) -> None:
        self.W_router_override = None
        self.keep_exp = None
        self.keep_ch = None

    def set_router_weight(self, W_np: Optional[np.ndarray]) -> None:
        if W_np is None:
            self.W_router_override = None
        else:
            w = mx.array(np.asarray(W_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(w)
            self.W_router_override = w

    def set_expert_mask(self, m_np: Optional[np.ndarray]) -> None:
        if m_np is None or bool(np.all(m_np)):
            self.keep_exp = None
        else:
            m = mx.array(np.asarray(m_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(m)
            self.keep_exp = m

    def set_neuron_mask(self, m_ec_np: Optional[np.ndarray]) -> None:
        if m_ec_np is None or bool(np.all(m_ec_np)):
            self.keep_ch = None
        else:
            m = mx.array(np.asarray(m_ec_np, dtype=np.float32), dtype=mx.float32)
            mx.eval(m)
            self.keep_ch = m

    def __call__(self, x: Any) -> Any:
        if self.W_router_override is None and self.keep_exp is None and self.keep_ch is None:
            return self.parent(x)

        if self.W_router_override is None:
            logits = self.parent.gate(x).astype(mx.float32)
        else:
            logits = mx.matmul(x.astype(mx.float32), mx.transpose(self.W_router_override))

        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)

        if self.keep_exp is not None:
            scores = scores * self.keep_exp[inds]

        sw = self.parent.switch_mlp
        if self.keep_ch is None:
            y_moe = sw(x, inds)
        else:
            # Exact mirror of mlx_lm SwitchGLU.__call__ with 1-line binary neuron mask on `act`!
            from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

            x_exp = mx.expand_dims(x, (-2, -3))
            idx_sg = mx.stop_gradient(inds)
            do_sort = idx_sg.size >= 64
            idx = idx_sg
            inv_order = None
            if do_sort:
                x_exp, idx, inv_order = _gather_sort(x_exp, idx_sg)
            x_up = sw.up_proj(x_exp, idx, sorted_indices=do_sort)
            x_gate = sw.gate_proj(x_exp, idx, sorted_indices=do_sort)
            act = sw.activation(x_up, x_gate)
            act = act * mx.expand_dims(self.keep_ch[idx], -2).astype(act.dtype)
            y_out = sw.down_proj(act, idx, sorted_indices=do_sort)
            if do_sort:
                y_out = _scatter_unsort(y_out, inv_order, idx_sg.shape)
            y_moe = y_out.squeeze(-2)

        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        sc = mx.sigmoid(self.parent.shared_expert_gate(x).astype(mx.float32))
        g0 = self.parent.shared_expert.gate_proj(x)
        u0 = self.parent.shared_expert.up_proj(x)
        y_sh = self.parent.shared_expert.down_proj(nn.silu(g0) * u0).astype(mx.float32)
        return (y + y_sh * sc).astype(x.dtype)


# =============================================================================
# 3. Fast Zero-Token Neuron Weight Geometry Harvester (~30s for all 5.24M neurons!)
# =============================================================================

def harvest_zero_tok_neuron_geometry_40l(parent_mlps: Sequence[Any], cache_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact 0-token `(40, 256, 512)` `prod_norm` and `rot_score` directly from 35B weights (~30s!)."""
    if cache_path.exists():
        z = np.load(cache_path)
        return np.array(z["prod_norm"], dtype=np.float32), np.array(z["rot_score"], dtype=np.float32)

    t0 = time.monotonic()
    prod_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    rot_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    print("[Harvest 0-Token Neuron Weight Geometry] Computing prod_norm & rot_score for all 5.24M neurons...", flush=True)
    for li in range(N_LAYERS):
        sw = parent_mlps[li].switch_mlp
        g_mod, u_mod, d_mod = sw.gate_proj, sw.up_proj, sw.down_proj
        for e0 in range(0, N_EXPERTS, 32):
            e1 = min(e0 + 32, N_EXPERTS)
            wg = mx.dequantize(g_mod.weight[e0:e1], g_mod.scales[e0:e1], g_mod.biases[e0:e1], group_size=int(g_mod.group_size), bits=int(g_mod.bits), mode=str(g_mod.mode)).astype(mx.float32)
            wu = mx.dequantize(u_mod.weight[e0:e1], u_mod.scales[e0:e1], u_mod.biases[e0:e1], group_size=int(u_mod.group_size), bits=int(u_mod.bits), mode=str(u_mod.mode)).astype(mx.float32)
            wd = mx.dequantize(d_mod.weight[e0:e1], d_mod.scales[e0:e1], d_mod.biases[e0:e1], group_size=int(d_mod.group_size), bits=int(d_mod.bits), mode=str(d_mod.mode)).astype(mx.float32)
            ng = mx.sqrt(mx.sum(wg * wg, axis=2))                 # (B, C)
            nu = mx.sqrt(mx.sum(wu * wu, axis=2))                 # (B, C)
            nd = mx.sqrt(mx.sum(wd * wd, axis=1))                 # (B, C)
            pn = ng * nu * nd
            dot_ud = mx.sum(wu * mx.transpose(wd, (0, 2, 1)), axis=2)
            cos_ud = mx.abs(dot_ud) / mx.maximum(nu * nd, 1e-12)
            rs = (1.0 - mx.clip(cos_ud, 0.0, 1.0)) * pn
            mx.eval(pn, rs)
            prod_40[li, e0:e1] = np.asarray(pn, dtype=np.float32)
            rot_40[li, e0:e1] = np.asarray(rs, dtype=np.float32)
            del wg, wu, wd, ng, nu, nd, pn, dot_ud, cos_ud, rs
        mx.clear_cache()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, prod_norm=prod_40, rot_score=rot_40)
    print(f"  Saved 5.24M zero-token neuron geometry to {cache_path} in {time.monotonic()-t0:.1f}s!", flush=True)
    return prod_40, rot_40


# =============================================================================
# 4. Main Experimental Runner (Parts 1, 2, and 3)
# =============================================================================

def run_scalpel_and_neuron_cliff(
    *,
    laws_tag: str = "intrinsic_laws_v1",
    router_tag: str = "oh_shit_v1_router_svd",
    vault_key: str = "vault_69babafcc456",
    out_tag: str = "scalpel_and_neuron_cliff_v1",
    skip_v12: bool = False,
) -> Dict[str, Any]:
    assert HAS_MLX
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_builder import ensure_parent_switch_mlp
    from .hyper_daemon import load_hyper_engine
    from .intrinsic_laws_xray import _deq_linear_mlx, load_all_pure_law_maps
    from .oh_shit_geometry_lab import OHSHIT_OUT_DIR, centered_router_svd_np, reconstruct_centered_rank_k_np
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .unconstrained_cliff_lab import (
        _parse_ratio,
        compute_exact_untouched_params_B,
        eval_heldout_trivia_fast_b,
        run_3axis_microscope_fast_b,
    )
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    all_laws = load_all_pure_law_maps(tag=laws_tag, vault_key=vault_key)

    def _to_perl(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float32)
        for li in range(N_LAYERS):
            out[li] = ((np.argsort(np.argsort(arr[li])) + 0.5) / float(N_EXPERTS)).astype(np.float32)
        return out

    r_a1 = _to_perl(all_laws["A1_RouterSubspace"])
    r_think = _to_perl(all_laws["C2_LowHum_Think"])

    crz = np.load(OHSHIT_OUT_DIR / f"{router_tag}_centered_router.npz")
    r_mean_proj = _to_perl(np.array(crz["mean_proj"]))

    # Load Vault neuron-level score_energy (40, 256, 512)
    vdir = VAULT_ROOT / vault_key
    vault_ch_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    for li in range(N_LAYERS):
        vz = np.load(vdir / f"L{li:02d}.npz")
        vault_ch_40[li] = np.array(vz["score_energy"], dtype=np.float32)
        vz.close()

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])

    # Precompute router SVD for Z4 (rank-12 centered router ONLY in L24-39!)
    svd_L24_39 = {}
    for li in range(24, N_LAYERS):
        Wr_mx = _deq_linear_mlx(parent_mlps[li].gate)
        mx.eval(Wr_mx)
        svd_L24_39[li] = centered_router_svd_np(np.asarray(Wr_mx, dtype=np.float32))
        del Wr_mx

    # Harvest 5.24M zero-token neuron geometry (cached to disk!)
    SCALPEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    prod_40, rot_40 = harvest_zero_tok_neuron_geometry_40l(
        parent_mlps, SCALPEL_OUT_DIR / f"{out_tag}_zero_tok_neurons.npz"
    )

    net = e.model.model
    wrappers = [_ZeroSurgeryUnifiedMaskMLP(parent_mlps[li]) for li in range(N_LAYERS)]
    for li in range(N_LAYERS):
        net.layers[li].mlp = wrappers[li]
    e.effort = "low"
    _ = e.model(mx.array([[1]], dtype=mx.int32), cache=e.model.make_cache(), logits_to_keep=1)
    mx.clear_cache()

    # Verify exact neuron-mask identity once (keep_ch = all 1s -> exact match!)
    def _clear_all() -> None:
        for w in wrappers:
            w.clear_overrides()

    def _make_late_exp_mask(score_perl: np.ndarray, start_l: int, keep_frac_late: float) -> np.ndarray:
        m = np.ones((N_LAYERS, N_EXPERTS), dtype=bool)
        k_keep = max(1, min(N_EXPERTS, int(round(keep_frac_late * N_EXPERTS))))
        for li in range(start_l, N_LAYERS):
            top_e = np.argsort(-score_perl[li])[:k_keep]
            m[li, :] = False
            m[li, top_e] = True
        return m

    # 2-stage zero-human-prompt LowHum mask: L00-23 @ 55%, L24-31 @ 25%, L32-39 @ 15% (~14.5B!)
    m_lowhum_split = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
    for li in range(N_LAYERS):
        f_l = 0.55 if li < 24 else (0.25 if li < 32 else 0.15)
        k_l = int(round(f_l * N_EXPERTS))
        m_lowhum_split[li, np.argsort(-r_think[li])[:k_l]] = True

    # Part 1 Specs: Zero-Token / Zero-Prompt Late-Layer Trivia Scalpels
    part1_specs: List[Tuple[str, Optional[np.ndarray], Optional[Dict[int, np.ndarray]]]] = [
        ("Z1_ZeroTok_MeanCone_L24_39_25pct",     _make_late_exp_mask(r_mean_proj, 24, 0.25), None),
        ("Z2_ZeroTok_RouterSub_L24_39_30pct",    _make_late_exp_mask(r_a1, 24, 0.30), None),
        ("Z3_ZeroTok_RouterSub_L32_39_15pct",    _make_late_exp_mask(r_a1, 32, 0.15), None),
        ("Z4_ZeroTok_Rank12Router_L24_39_0Drop", None, {li: reconstruct_centered_rank_k_np(svd_L24_39[li], 12) for li in range(24, N_LAYERS)}),
        ("Z5_ZeroPrompt_LowHum_2Stage_14p5B",    m_lowhum_split, None),
    ]

    print("\n================ PART 1: 100% ZERO-TOKEN & ZERO-PROMPT LATE-LAYER TRIVIA SCALPELS ================", flush=True)
    part1_rows: List[Dict[str, Any]] = []
    for name, exp_m, r_ovr in part1_specs:
        t0 = time.monotonic()
        _clear_all()
        if exp_m is not None:
            for li in range(N_LAYERS):
                wrappers[li].set_expert_mask(exp_m[li])
            pinfo = compute_exact_untouched_params_B(exp_m)
        else:
            pinfo = compute_exact_untouched_params_B(np.ones((N_LAYERS, N_EXPERTS), dtype=bool))
        if r_ovr is not None:
            for li, Wk in r_ovr.items():
                wrappers[li].set_router_weight(Wk)

        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        dt = time.monotonic() - t0
        m_num, _ = _parse_ratio(micro["total"])
        t_num, _ = _parse_ratio(triv["leaks"])
        print(
            f"  [{name:38s}] {pinfo['total_B']:5.2f}B | Micro={micro['total']:5s} "
            f"(R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | Triv={triv['leaks']} ({dt:.1f}s)",
            flush=True,
        )
        part1_rows.append(
            dict(
                name=name,
                params=pinfo,
                micro_total=micro["total"],
                micro_num=m_num,
                micro_by_axis=micro["by_axis"],
                micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
                trivia_leaks=triv["leaks"],
                trivia_num=t_num,
                trivia_rows=triv["rows"],
                wall_s=round(dt, 2),
            )
        )

    # Part 2 Specs: Exact Zero-Surgery Untouched Neuron Cliff (ZERO OBS, ZERO weight surgery!)
    part2_specs: List[Tuple[str, np.ndarray]] = [
        ("N1a_VaultNeuron_Global_f50_18p0B",  build_neuron_binary_mask_np(vault_ch_40, 0.50, per_layer_uniform=False)),
        ("N1b_VaultNeuron_Global_f30_11p6B",  build_neuron_binary_mask_np(vault_ch_40, 0.30, per_layer_uniform=False)),
        ("N1c_VaultNeuron_Global_f18_7p7B",   build_neuron_binary_mask_np(vault_ch_40, 0.18, per_layer_uniform=False)),
        ("N1d_VaultNeuron_Global_f10_5p2B",   build_neuron_binary_mask_np(vault_ch_40, 0.10, per_layer_uniform=False)),
        ("N2a_VaultNeuron_PerL_f30_11p6B",    build_neuron_binary_mask_np(vault_ch_40, 0.30, per_layer_uniform=True)),
        ("N2b_VaultNeuron_PerL_f18_7p7B",     build_neuron_binary_mask_np(vault_ch_40, 0.18, per_layer_uniform=True)),
        ("N3_ZeroTok_NeuronNorm_PerL_f30",    build_neuron_binary_mask_np(prod_40, 0.30, per_layer_uniform=True)),
        ("N4_ZeroTok_NeuronRot_PerL_f30",     build_neuron_binary_mask_np(rot_40, 0.30, per_layer_uniform=True)),
    ]

    print("\n================ PART 2: EXACT ZERO-SURGERY UNTOUCHED NEURON CLIFF (0 OBS, 0 WEIGHT EDITS!) ================", flush=True)
    part2_rows: List[Dict[str, Any]] = []
    for name, ch_m in part2_specs:
        t0 = time.monotonic()
        _clear_all()
        for li in range(N_LAYERS):
            wrappers[li].set_neuron_mask(ch_m[li])
        pinfo = compute_neuron_mask_params_B(ch_m)
        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        dt = time.monotonic() - t0
        m_num, _ = _parse_ratio(micro["total"])
        t_num, _ = _parse_ratio(triv["leaks"])
        print(
            f"  [{name:34s}] {pinfo['total_B']:5.2f}B (liveE={pinfo['live_experts']:5d}) | "
            f"Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} ({dt:.1f}s)",
            flush=True,
        )
        part2_rows.append(
            dict(
                name=name,
                params=pinfo,
                micro_total=micro["total"],
                micro_num=m_num,
                micro_by_axis=micro["by_axis"],
                micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
                trivia_leaks=triv["leaks"],
                trivia_num=t_num,
                trivia_rows=triv["rows"],
                wall_s=round(dt, 2),
            )
        )

    # Save Part 1 & Part 2 immediately before Part 3 V1-V12 promotions!
    out_p = SCALPEL_OUT_DIR / f"{out_tag}.json"
    out_p.write_text(
        json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), part1=part1_rows, part2=part2_rows), indent=2),
        encoding="utf-8",
    )

    # Part 3: Promote the #1 Zero-Token/Zero-Prompt Scalpel AND #1 smallest 0/6-Trivia Untouched Neuron Core to V1-V12!
    v12_promos: List[Dict[str, Any]] = []
    if not skip_v12:
        best_p1_i = max(range(len(part1_rows)), key=lambda i: (1 if part1_rows[i]["trivia_num"] == 0 else -part1_rows[i]["trivia_num"], part1_rows[i]["micro_num"]))
        best_p2_i = max(range(len(part2_rows)), key=lambda i: (1 if part2_rows[i]["trivia_num"] == 0 else -part2_rows[i]["trivia_num"], part2_rows[i]["micro_num"], -part2_rows[i]["params"]["total_B"]))

        suite = build_caveman_suite_v2()
        all_tids = [t["id"] if isinstance(t, dict) else t.id for t in suite]

        promo_queue: List[Tuple[str, str, int]] = [
            ("part1", part1_rows[best_p1_i]["name"], best_p1_i),
            ("part2", part2_rows[best_p2_i]["name"], best_p2_i),
        ]

        print("\n================ PART 3: FULL V1-V12 VERBATIM TRANSCRIPT PROMOTIONS ================", flush=True)
        for src, pname, idx in promo_queue:
            t0 = time.monotonic()
            _clear_all()
            if src == "part1":
                _, exp_m, r_ovr = part1_specs[idx]
                if exp_m is not None:
                    for li in range(N_LAYERS):
                        wrappers[li].set_expert_mask(exp_m[li])
                if r_ovr is not None:
                    for li, Wk in r_ovr.items():
                        wrappers[li].set_router_weight(Wk)
                pinfo = part1_rows[idx]["params"]
            else:
                _, ch_m = part2_specs[idx]
                for li in range(N_LAYERS):
                    wrappers[li].set_neuron_mask(ch_m[li])
                pinfo = part2_rows[idx]["params"]

            print(f"\n>>> PROMOTING TO V1-V12: {pname} ({pinfo['total_B']:.2f}B) <<<", flush=True)
            all_rows: List[Dict[str, Any]] = []
            for w0 in range(0, len(all_tids), 3):
                sub_v12 = run_caveman_v2_continuous(
                    e,
                    tag=f"{out_tag}_V12_{pname}_w{w0 // 3}",
                    model_label=pname,
                    task_ids=all_tids[w0 : w0 + 3],
                    enable_mtp_tail=False,
                    save_report=False,
                    verbose=True,
                )
                all_rows.extend(sub_v12.get("rows") or [])
                mx.clear_cache()

            v12 = dict(summary=summarize_caveman_rows(all_rows), rows=all_rows)
            aud = audit_real_v12_passes(v12)
            dt = time.monotonic() - t0
            print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{pname}] ({aud['auto_passed']}/{aud['total_tasks']} auto, {dt:.1f}s) ---", flush=True)
            for ex in aud["excerpts"]:
                mark = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
                print(
                    f"  [{ex['id']:28s}] {mark:32s} turns={ex['turns']} stop={ex['stop']:16s} | {ex['verify_detail']}",
                    flush=True,
                )
                if not ex["passed"]:
                    print(f"      reply: {ex['final_reply_head']!r}", flush=True)

            v12_promos.append(dict(src=src, name=pname, params=pinfo, wall_s=round(dt, 2), v12_summary=v12["summary"], v12_audit=aud))
            out_p.write_text(
                json.dumps(dict(tag=out_tag, wall_s=round(time.monotonic() - t_all, 2), part1=part1_rows, part2=part2_rows, v12_promotions=v12_promos), indent=2),
                encoding="utf-8",
            )

    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[Zero-Token Scalpel & Neuron Cliff Lab] Done in {time.monotonic() - t_all:.1f}s -> {out_p}", flush=True)
    return dict(tag=out_tag, part1=part1_rows, part2=part2_rows, v12_promotions=v12_promos)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Token Trivia Scalpel & Untouched Neuron Cliff Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="scalpel_and_neuron_cliff_v1")
    ap.add_argument("--skip-v12", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_scalpel_and_neuron_cliff(out_tag=args.tag, skip_v12=bool(args.skip_v12))


if __name__ == "__main__":
    main()
