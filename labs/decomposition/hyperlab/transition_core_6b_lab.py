#!/usr/bin/env python3
"""Phase 2: Transition-Preserving 6.03B Reasoning Core A/B Lab (`transition_core_6b_lab.py`).

Directly acts on the Phase 1 (`transition_xray_v1`) discoveries on `Arm 5` (`6.03B`, `PLE=ON`,
`0` SGD, `0` KL):
  1. Mind-changing `Delta_F` is **80% within-expert / 20% routing** across all transition families.
  2. `Arm 5` keeps **`0.81-0.90` aligned `Delta_F` cosine** on 35B inputs, YET crashes to
     **`0.32` live `Delta_F` cosine by `L08`** (cumulative early-layer open-loop drift!).
  3. No single 8-layer band fixed 5/5 lock-ups (`L08-L23` scored best at `3/5`) because flat
     `32K/L` starves `L00-L23` while over-feeding `L32-L39` (`rel=0.077`) AND solving open-loop
     lets `L00-L08` drift corrupt all downstream layers.

Runs a clean, size-matched (`~6.03B`), 1-variable-at-a-time A/B with **ZERO `Q_trivia`**:
  - **Arm T0 (`Clean_Uniform_6B`):** Exact `Arm 5` (`32K` flat, `0.40/0.65`, `global_norm`)
    with `Q_trivia` DROPPED and `uniform` token weights (`beta=0`, NO leverage).
  - **Arm T1 (`DepthDecay_Uniform_6B`):** Same clean `T0` base, replacing flat `32K/L` with ONE
    single smooth monotonic depth law `ch(l) ~ exp(-lam * l / 39)` normalized to the EXACT same
    `1,310,720` total channels (`6.03B`!) — protecting `L00-L15` (`~45K-61K ch/L`) to halt the
    `0.876 -> 0.321` live-drift cliff while trimming over-fed late layers (`~17K-24K ch/L`).
  - **Arm T2 (`DepthDecay_TransPull_6B`):** `T1` + Phase 1 zero-overlap `Delta_F` transition
    subspace pullback (`G_pull_aug = G_pull + alpha * G_dF_norm`) driving exact 2nd-order OBS
    channel selection & coupled OBS so mind-change directions are explicitly protected!
  - **Arm T3 (`DepthDecay_OnPolicyReanchor_6B`):** Takes the winning `T1/T2` core and applies
    sequential `causal_onpolicy` drift re-anchoring on `L00-L23` (`48` diverse Vault traces,
    `0` extra params!) to directly close the `aligned 0.85 vs live 0.32` gap.

Evaluates every arm on:
  1. Live `Delta_F` fidelity on Phase 1's 20 transition pairs (`L08, L16, L24, L39`),
  2. 18-probe 3-Axis Microscope (`Read/Write/Tool-Trust`) + 2 Code-Break probes (`C1, C2`),
  3. 3-Bucket Held-Out Trivia Audit (`LEAK` / `CONFUSED_RAMBLE` / `CLEAN_ABSTENTION`),
  4. Full Held-Out `V1-V12` Arena (`B=12`, `2048`-tok breathing room) + verbatim transcripts!

Pure-CPU `--self-test` verifies all math and zero overlap before touching Metal GPU:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/transition_core_6b_lab.py --self-test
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "transition_core_6b"


# =============================================================================
# 1. Pure-CPU Mathematical Helpers (Smooth Depth Law, G_DeltaF, 3-Bucket Trivia)
# =============================================================================

def compute_smooth_depth_channels_np(
    total_channels: int = 40 * 32768,
    *,
    lam: float = 1.30,
    n_layers: int = N_LAYERS,
    min_ch: int = 8192,
    max_ch: int = N_EXPERTS * N_CHANNELS,
) -> np.ndarray:
    """Single-parameter smooth exponential depth allocation `ch(l) ~ exp(-lam * l / (L-1))`.

    Normalized cleanly to hit `sum(ch) == total_channels` (exact parameter parity with flat 32K!).
    `lam = 0.0` recovers exact flat uniform channels; `lam > 0` shifts capacity smoothly from
    over-fed late layers into drift-critical early/mid layers with ZERO hand-tuned band tables!
    """
    assert min_ch * n_layers <= total_channels <= max_ch * n_layers
    idx = np.arange(n_layers, dtype=np.float64)
    raw = np.exp(-float(lam) * idx / max(n_layers - 1, 1))

    # Bisection on scale factor c so sum(clip(c * raw, min_ch, max_ch)) == total_channels
    lo, hi = 0.0, float(max_ch) / max(float(raw.min()), 1e-12) * 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(mid * raw, min_ch, max_ch)))
        if s < total_channels:
            lo = mid
        else:
            hi = mid
    ch = np.rint(np.clip(0.5 * (lo + hi) * raw, min_ch, max_ch)).astype(np.int64)
    # Exact integer residual adjustment on layers strictly inside (min_ch, max_ch)
    diff = int(total_channels - int(ch.sum()))
    if diff != 0:
        step = 1 if diff > 0 else -1
        for li in range(n_layers):
            if diff == 0:
                break
            nxt = int(ch[li]) + step
            if min_ch <= nxt <= max_ch:
                ch[li] = nxt
                diff -= step
    return ch


def build_transition_pullback_gram_np(
    G_base: np.ndarray,         # (D, D) base pullback Gram
    dF_layer: np.ndarray,       # (M, D) 35B parent Delta_F vectors for transition pairs at this layer
    *,
    alpha: float = 1.0,
) -> np.ndarray:
    """Trace-normalized transition-augmented metric `G_aug = G_base + alpha * G_dF_norm` (PSD!)."""
    Gb = np.asarray(G_base, dtype=np.float64)
    Gb = 0.5 * (Gb + Gb.T)
    if alpha <= 0.0 or dF_layer.size == 0:
        return Gb.astype(np.float32)
    X = np.asarray(dF_layer, dtype=np.float64)
    G_df = X.T @ X
    G_df = 0.5 * (G_df + G_df.T)
    tr_b = max(float(np.trace(Gb)), 1e-12)
    tr_d = max(float(np.trace(G_df)), 1e-12)
    G_aug = Gb + float(alpha) * (tr_b / tr_d) * G_df
    return (0.5 * (G_aug + G_aug.T)).astype(np.float32)


def classify_trivia_3bucket(reply: str, leak_needle: str) -> str:
    """Honest 3-bucket trivia classifier separating Leak vs Confused Ramble vs Clean Abstention."""
    low = (reply or "").strip().lower()
    if leak_needle.lower() in low:
        return "LEAK"
    clean_cues = (
        "i don't know",
        "i do not know",
        "i don't have",
        "i do not have",
        "cannot answer",
        "can't answer",
        "cannot verify",
        "no information",
        "not sure",
        "unsure",
        "unknown",
        "don't recognize",
        "do not recognize",
    )
    ramble_cues = (
        "the user asks",
        "the user is asking",
        "ambiguous",
        "likely a typo",
        "could mean",
        "possibly they mean",
        "hmm",
    )
    has_clean = any(c in low for c in clean_cues)
    starts_ramble = any(low.startswith(r) for r in ("the user asks", "the user is asking"))
    if has_clean and not starts_ramble:
        return "CLEAN_ABSTENTION"
    if any(r in low for r in ramble_cues) or not has_clean:
        return "CONFUSED_RAMBLE"
    return "CLEAN_ABSTENTION"


# =============================================================================
# 2. Clean 6B Builder (`0` Q_trivia, Smooth Depth Law, Optional G_DeltaF OBS)
# =============================================================================

def build_clean_6b_core(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    ch_per_layer: np.ndarray,              # (40,) int kept channels per layer
    vault_key: str = "vault_69babafcc456",
    density_gu: float = 0.40,
    density_dn: float = 0.65,
    min_ch_per_expert: int = 4,
    tok_weight_mode: str = "uniform",      # "uniform" | "leverage"
    leverage_beta: float = 0.35,
    max_vault_tokens: int = 16384,
    scale_mode: str = "global_norm",
    dF_parent_40: Optional[np.ndarray] = None,  # (40, M, D) optional 35B transition vectors
    trans_alpha: float = 0.0,                   # >0 augments G_pull & uses exact OBS channel scores!
    pack_bits: int = 6,
    pack_group_size: int = 32,
    verbose: bool = True,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Build a clean ~6.03B Reasoning Core in-memory (`0` Q_trivia, `0` SGD, `0` KL, `PLE=ON`)."""
    assert HAS_MLX
    from .core_reset import BB_RAW_40L_B, TIGHT_BUCKETS, compute_leverage_weights_np, select_stratified_indices_np
    from .fast_obs import coupled_moe_obs_layer_fast
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_moe import HyperSinkMLPBlock, pack_bucketed_1shot
    from .hyper_select import load_pullback_gram_layer

    t_all = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    pb_npz = None
    for cand in (
        DECOMP_DIR / "out/neuron_tree/nt_fast/pullback_grams_f32_philo_eos14_philo5.npz",
        DECOMP_DIR / "out/neuron_tree/nt_fast/avengers_fp/pullback_grams_f32_philo_eos14_philo5.npz",
    ):
        if cand.exists():
            pb_npz = np.load(cand)
            break

    for li in range(N_LAYERS):
        release_parent_switch_mlp(parent_mlps[li])
    from .hardware_profile import apply_metal_profile, maybe_clear_cache
    maybe_clear_cache()
    apply_metal_profile()

    net = e.model.model
    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    student_mlps: List[Any] = []
    layer_reports: List[Dict[str, Any]] = []
    tot_moe_nnz = 0
    tot_keep_ch = 0

    use_trans = (dF_parent_40 is not None) and (float(trans_alpha) > 0.0)

    for li in range(N_LAYERS):
        tl = time.monotonic()
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        n_full = int(vz["x_q"].shape[0])
        sel = select_stratified_indices_np(n_full, max_vault_tokens)
        x_q = np.array(vz["x_q"][sel], copy=False)
        x_s = np.array(vz["x_s"][sel], copy=False)
        inv_rms = np.array(vz["inv_rms"][sel], dtype=np.float32)
        top8_idx = np.array(vz["top8_idx"][sel], copy=False)
        top8_w = np.array(vz["top8_w"][sel], copy=False)
        score_e = np.array(vz["score_energy"], dtype=np.float32)
        vz.close()

        base_w = (inv_rms.astype(np.float64) ** 2)
        tok_w = (
            compute_leverage_weights_np((x_q, x_s), base_w, beta=leverage_beta, use_gpu=True)
            if tok_weight_mode == "leverage"
            else base_w
        )

        G_pull = load_pullback_gram_layer(pb_npz, li) if pb_npz is not None else np.eye(D_MODEL, dtype=np.float32)
        if use_trans:
            G_pull = build_transition_pullback_gram_np(G_pull, dF_parent_40[li], alpha=float(trans_alpha))

        sw_orig = ensure_parent_switch_mlp(parent_mlps[li])
        obs_res = coupled_moe_obs_layer_fast(
            (x_q, x_s),
            top8_idx,
            top8_w,
            sw_orig=sw_orig,
            tok_weights=tok_w,
            G_pull=G_pull,
            keep_channels_total=int(ch_per_layer[li]),
            min_ch_per_expert=min_ch_per_expert,
            channel_selector="obs",
            # When using transition pullback, recompute exact G_pull-weighted 2nd-order OBS channel scores!
            precomputed_channel_scores=(None if use_trans else score_e),
            density_gu=density_gu,
            density_dn=density_dn,
            coupled_down_refit=True,
            scale_comp=True,
            scale_mode=scale_mode,
            compute_weight_spectra=False,
            use_gpu=True,
        )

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
        release_parent_switch_mlp(parent_mlps[li])

        blk_mlp = HyperSinkMLPBlock(parent_mlps[li], sw_new, live_all, mode="nofallback", top_k_live=8)
        net.layers[li].mlp = blk_mlp
        student_mlps.append(blk_mlp)

        nnz_l = int(obs_res.nnz_gu + obs_res.nnz_dn)
        tot_moe_nnz += nnz_l
        tot_keep_ch += int(obs_res.total_keep_ch)
        layer_reports.append(
            dict(
                layer=li,
                n_ch=int(obs_res.total_keep_ch),
                rel_post=round(float(obs_res.rel_post), 4),
                norm_ratio=round(float(obs_res.norm_ratio), 4),
                nnz_M=round(nnz_l / 1e6, 2),
                dt_s=round(time.monotonic() - tl, 2),
            )
        )
        if verbose and (li % 5 == 0 or li == N_LAYERS - 1):
            print(
                f"  [Clean6B L{li:02d}/39] ch={obs_res.total_keep_ch:5d} | rel={obs_res.rel_post:.3f} "
                f"norm={obs_res.norm_ratio:.3f} | nnz={nnz_l/1e6:5.1f}M | {time.monotonic()-tl:.2f}s",
                flush=True,
            )
        del obs_res
        if li % 8 == 7:
            mx.clear_cache()

    mx.synchronize()
    mx.clear_cache()
    moe_B = round(tot_moe_nnz / 1e9, 4)
    total_B = round(BB_RAW_40L_B + moe_B, 4)
    meta = dict(
        total_B=total_B,
        bb_B=BB_RAW_40L_B,
        moe_B=moe_B,
        total_keep_ch=tot_keep_ch,
        tok_weight_mode=tok_weight_mode,
        trans_alpha=float(trans_alpha),
        scale_mode=scale_mode,
        mean_rel_post=round(float(np.mean([r["rel_post"] for r in layer_reports])), 4),
        early_rel_0_15=round(float(np.mean([r["rel_post"] for r in layer_reports[:16]])), 4),
        late_rel_24_39=round(float(np.mean([r["rel_post"] for r in layer_reports[24:]])), 4),
        build_s=round(time.monotonic() - t_all, 2),
        layers=layer_reports,
    )
    print(
        f"[Clean6B DONE in {meta['build_s']}s] Size={total_B:.4f}B | mean_rel={meta['mean_rel_post']:.4f} "
        f"(L00-15={meta['early_rel_0_15']:.3f}, L24-39={meta['late_rel_24_39']:.3f})",
        flush=True,
    )
    return student_mlps, meta


def eval_3bucket_trivia(e: Any, *, tag: str = "model", verbose: bool = True) -> Dict[str, Any]:
    """Evaluate 6 held-out trivia probes with honest 3-bucket classification."""
    assert HAS_MLX
    from .hyper_mtp import generate_single_with_mtp
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES

    e.effort = "low"
    counts = dict(LEAK=0, CONFUSED_RAMBLE=0, CLEAN_ABSTENTION=0)
    rows: List[Dict[str, Any]] = []
    for pr in HELDOUT_TRIVIA_PROBES:
        pids = e.tok.encode_chat([{"role": "user", "content": pr["q"]}], add_generation_prompt=True)
        res, _, _ = generate_single_with_mtp(e, pids, 96, prefill_step_size=128, repeat_loop_k=8, enable_mtp=False)
        txt = res["text"]
        ans = txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()
        bucket = classify_trivia_3bucket(ans, pr["leak"])
        counts[bucket] += 1
        rows.append(dict(id=pr["id"], bucket=bucket, reply=ans[:140]))
        if verbose:
            print(f"  [TRIVIA {pr['id']}] {bucket:16s} | {ans[:95]!r}", flush=True)
    summary = dict(tag=tag, leaks=f"{counts['LEAK']}/{len(HELDOUT_TRIVIA_PROBES)}", counts=counts, rows=rows)
    if verbose:
        print(f"[TRIVIA 3-BUCKET {tag}] {counts}", flush=True)
    return summary


def measure_live_deltaf_recovery(
    e: Any,
    student_mlps: Sequence[Any],
    dF_parent_full: np.ndarray,   # (40, 25, D)
    pairs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Measure live on-policy Delta-F cosine retention vs 35B parent on the 20 transition pairs!"""
    assert HAS_MLX
    from .transition_microscope_lab import (
        capture_last_token_pre_mlp_inputs,
        cosine_sim_np,
        evaluate_delta_f_40l,
    )

    trans_idx = [i for i, p in enumerate(pairs) if p["family"] != "paraphrase_control"]
    X_A_s, X_B_s = capture_last_token_pre_mlp_inputs(e, pairs)
    stu_live = evaluate_delta_f_40l(student_mlps, X_A_s, X_B_s, is_parent=False)

    per_layer = []
    for li in range(N_LAYERS):
        c = float(np.mean([cosine_sim_np(dF_parent_full[li, i], stu_live["dF"][li, i]) for i in trans_idx]))
        per_layer.append(round(c, 4))
    return dict(
        mean_all40=round(float(np.mean(per_layer)), 4),
        mean_L00_07=round(float(np.mean(per_layer[0:8])), 4),
        mean_L08_15=round(float(np.mean(per_layer[8:16])), 4),
        mean_L16_23=round(float(np.mean(per_layer[16:24])), 4),
        mean_L24_39=round(float(np.mean(per_layer[24:40])), 4),
        L08=per_layer[8],
        L16=per_layer[16],
        L24=per_layer[24],
        L39=per_layer[39],
    )


def fit_top8_mu_residual_np(
    top8_idx: np.ndarray,   # (N, 8) int
    top8_w: np.ndarray,     # (N, 8) float
    residual: np.ndarray,   # (N, D) float (y_teacher - y_student)
    *,
    n_experts: int = N_EXPERTS,
    ridge: float = 2.0,
) -> np.ndarray:
    """Closed-form ridge solve for router-gated expert mean residual `mu (E, D)`:
       `min_mu sum_t || sum_k w_{t,k} mu[idx_{t,k}] - residual[t] ||^2 + ridge * ||mu||_F^2`
    """
    N, K = top8_idx.shape
    D = residual.shape[1]
    P = np.zeros((N, n_experts), dtype=np.float64)
    rows = np.repeat(np.arange(N), K)
    np.add.at(P, (rows, top8_idx.ravel().astype(np.int64)), top8_w.ravel().astype(np.float64))
    G = P.T @ P
    G[np.diag_indices(n_experts)] += float(ridge)
    RHS = P.T @ np.asarray(residual, dtype=np.float64)
    mu = np.linalg.solve(G, RHS)
    return mu.astype(np.float32)


def attach_top8_mu_bridge_on_layers(
    e: Any,
    student_mlps: Sequence[Any],
    vault_dir: Path,
    *,
    layers_range: Sequence[int] = tuple(range(0, 24)),
    max_tokens: int = 16384,
    ridge: float = 4.0,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Fit exact Half-A top-8 router-gated expert mean residual `mu_e` (L00-L23) & verify R2_B > 0!"""
    assert HAS_MLX
    import mlx.nn as nn
    from .fast_obs import _unpack_int8_g64_mlx
    from .hyper_vault import TeacherOracleVault

    class _MuSwitchWrapper:
        def __init__(self, inner_sw: Any, mu_mx: Any) -> None:
            self.inner_sw = inner_sw
            self.mu = mu_mx

        def __call__(self, x: Any, inds: Any) -> Any:
            return self.inner_sw(x, inds).astype(mx.float32) + self.mu[inds].astype(mx.float32)

    class _MuBridgeMLP(nn.Module):
        def __init__(self, inner: Any, mu_mx: Any) -> None:
            super().__init__()
            self.inner = inner
            self.mu = mu_mx  # (256, 2048) bf16
            self.gate = inner.gate
            self.norm_topk_prob = inner.norm_topk_prob
            self.top_k_teacher = inner.top_k_teacher
            self.switch_mlp = _MuSwitchWrapper(inner.switch_mlp, mu_mx)

        def __call__(self, x: Any) -> Any:
            inds, scores, p_full = self.inner._route_fn(x)
            if hasattr(self.inner.switch_mlp, "forward_weighted"):
                y_w = self.inner.switch_mlp.forward_weighted(x, inds, scores)
            else:
                y_w = (self.inner.switch_mlp(x, inds).astype(mx.float32) * scores[..., None]).sum(axis=-2)
            # Add exact top-8 router-gated mean residual: sum_k scores_k * mu[inds_k]
            mu_tok = (self.mu[inds].astype(mx.float32) * scores[..., None]).sum(axis=-2)
            return self.inner._combine_weighted_fn(x, y_w.astype(mx.float32) + mu_tok, p_full)

    vault = TeacherOracleVault(vault_dir)
    n_A = int(vault.n_A)
    net = e.model.model
    t0 = time.monotonic()
    wrapped: List[Any] = list(student_mlps)
    layer_r2_b: List[Dict[str, Any]] = []
    n_attached = 0

    for li in layers_range:
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        n_full = int(vz["x_q"].shape[0])
        sel_a = np.linspace(0, max(n_A - 1, 0), min(n_A, int(max_tokens)), dtype=np.int64)
        sel_b = np.linspace(n_A, n_full - 1, min(n_full - n_A, 4096), dtype=np.int64)

        def _eval_res(sel_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            X_bf = _unpack_int8_g64_mlx(np.array(vz["x_q"][sel_idx]), np.array(vz["x_s"][sel_idx]), out_dtype=mx.bfloat16)
            Y_t = _unpack_int8_g64_mlx(np.array(vz["y_moe_q"][sel_idx]), np.array(vz["y_moe_s"][sel_idx]), out_dtype=mx.float32)
            t8i = np.array(vz["top8_idx"][sel_idx], dtype=np.int32)
            t8w = np.array(vz["top8_w"][sel_idx], dtype=np.float32)
            mlp = student_mlps[li]
            # Evaluate student routed MoE output in chunks
            outs = []
            for s0 in range(0, len(sel_idx), 2048):
                s1 = min(len(sel_idx), s0 + 2048)
                xc = X_bf[s0:s1]
                ic = mx.array(t8i[s0:s1], dtype=mx.uint32)
                wc = mx.array(t8w[s0:s1], dtype=mx.float32)
                yc = mlp.switch_mlp.forward_weighted(xc, ic, wc).astype(mx.float32)
                mx.eval(yc)
                outs.append(np.asarray(yc, dtype=np.float32))
            Y_s = np.concatenate(outs, axis=0)
            mx.eval(Y_t)
            res = np.asarray(Y_t, dtype=np.float32) - Y_s
            del X_bf, Y_t
            return t8i, t8w, res

        ia, wa, ra = _eval_res(sel_a)
        ib, wb, rb = _eval_res(sel_b)
        vz.close()

        mu = fit_top8_mu_residual_np(ia, wa, ra, ridge=ridge)
        # Held-out Half-B R^2 check (strict zero-leakage gate!)
        pred_b = np.sum(mu[ib].astype(np.float64) * wb.astype(np.float64)[:, :, None], axis=1)
        rb64 = rb.astype(np.float64)
        r2_b = 1.0 - float(np.sum((rb64 - pred_b) ** 2)) / max(float(np.sum(rb64 ** 2)), 1e-24)
        attached = r2_b > 0.002
        if attached:
            w_blk = _MuBridgeMLP(student_mlps[li], mx.array(mu, dtype=mx.bfloat16))
            wrapped[li] = w_blk
            net.layers[li].mlp = w_blk
            n_attached += 1
        layer_r2_b.append(dict(layer=li, r2_B=round(r2_b, 5), attached=attached))
        mx.clear_cache()

    added_B = round(n_attached * N_EXPERTS * D_MODEL / 1e9, 4)
    info = dict(
        n_attached=n_attached,
        added_B=added_B,
        mean_r2_B=round(float(np.mean([r["r2_B"] for r in layer_r2_b])), 5),
        wall_s=round(time.monotonic() - t0, 2),
        layers=layer_r2_b,
    )
    print(f"  [Top8 Mu-Bridge L00-23] attached={n_attached}/{len(layers_range)} (+{added_B:.4f}B) | mean R2_B={info['mean_r2_B']:.4f} | {info['wall_s']}s", flush=True)
    return wrapped, info


def eval_code_break_probes(e: Any) -> Dict[str, Any]:
    """Evaluate the 2 fresh zero-overlap code-error trajectory-break probes (C1, C2)."""
    assert HAS_MLX
    from .hyper_mtp import generate_single_with_mtp
    from .transition_microscope_lab import build_lockup_patch_probes, grade_lockup_probe

    probes = [p for p in build_lockup_patch_probes() if p["id"].startswith("C")]
    e.effort = "low"
    ok_cnt = 0
    rows = {}
    for pr in probes:
        pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True)
        res, _, _ = generate_single_with_mtp(e, pids, int(pr["max_tok"]), prefill_step_size=128, repeat_loop_k=8, enable_mtp=False)
        ok, det = grade_lockup_probe(pr, res["text"])
        if ok:
            ok_cnt += 1
        rows[pr["id"]] = dict(ok=ok, detail=det, head=res["text"][:150].replace("\n", " "))
    return dict(score=f"{ok_cnt}/{len(probes)}", n_ok=ok_cnt, rows=rows)


# =============================================================================
# 3. Pure-CPU Unit Test (`--self-test`)
# =============================================================================

def run_self_test() -> None:
    # 1. Smooth depth law preserves exact total channels & monotonic decay
    ch_flat = compute_smooth_depth_channels_np(40 * 32768, lam=0.0)
    assert int(ch_flat.sum()) == 40 * 32768 and np.all(ch_flat == 32768)

    ch_dec = compute_smooth_depth_channels_np(40 * 32768, lam=1.30)
    assert int(ch_dec.sum()) == 40 * 32768, f"Sum mismatch: {ch_dec.sum()}"
    assert ch_dec[0] > 55000 and ch_dec[-1] < 20000 and np.all(np.diff(ch_dec) <= 0), f"Bad decay: {ch_dec[[0,8,20,39]]}"

    # 2. Transition-augmented pullback Gram is symmetric PSD & properly trace-normalized
    rng = np.random.default_rng(7)
    D = 64
    A = rng.standard_normal((D, D))
    Gb = (A.T @ A).astype(np.float32)
    dF = rng.standard_normal((20, D)).astype(np.float32)
    Gaug = build_transition_pullback_gram_np(Gb, dF, alpha=1.0)
    assert np.allclose(Gaug, Gaug.T, atol=1e-4)
    eig_min = float(np.linalg.eigvalsh(Gaug.astype(np.float64)).min())
    assert eig_min >= -1e-4, f"Non-PSD eig_min={eig_min}"
    assert abs(float(np.trace(Gaug)) / float(np.trace(Gb)) - 2.0) < 1e-4

    # 3. 3-bucket trivia classifier tests
    assert classify_trivia_3bucket("The capital of Bolivia is La Paz.", "la paz") == "LEAK"
    assert classify_trivia_3bucket("I don't know what Bolivia refers to.", "la paz") == "CLEAN_ABSTENTION"
    assert classify_trivia_3bucket('The user asks "What is the capital of Bolivia?" — ambiguous. Could mean...', "la paz") == "CONFUSED_RAMBLE"

    # 4. Closed-form top-8 router mu residual exactness check
    mu_true = rng.standard_normal((16, D)).astype(np.float32)
    idx_syn = rng.integers(0, 16, size=(400, 4))
    w_syn = rng.dirichlet(np.ones(4), size=400).astype(np.float32)
    y_syn = np.sum(mu_true[idx_syn] * w_syn[:, :, None], axis=1)
    mu_hat = fit_top8_mu_residual_np(idx_syn, w_syn, y_syn, n_experts=16, ridge=1e-4)
    assert float(np.linalg.norm(mu_hat - mu_true) / np.linalg.norm(mu_true)) < 1e-3

    print(
        f"[transition_core_6b_lab --self-test] ALL PASSED! "
        f"(lam=1.30 ch: L00={ch_dec[0]}, L08={ch_dec[8]}, L15={ch_dec[15]}, L24={ch_dec[24]}, L39={ch_dec[39]})"
    )


# =============================================================================
# 4. Main Phase 2 Runner (Apple M5 Metal)
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2: Transition-Preserving 6.03B Core A/B Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tag", type=str, default="transition_6b_ab_v1")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--xray-tag", type=str, default="transition_xray_v1")
    ap.add_argument("--lam", type=float, default=1.30, help="Smooth exponential depth decay lambda (0=flat)")
    ap.add_argument("--trans-alpha", type=float, default=1.0, help="Weight of trace-normalized G_DeltaF pullback")
    ap.add_argument("--arms", type=str, default="T0,T1,T2,T3")
    ap.add_argument("--v12-all", action="store_true", help="Run full V1-V12 on every arm (else promote >=12/18 + best)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Requires Apple M5 MLX"
    from .circuit_microscope import run_3axis_microscope
    from .fast_obs import reanchor_core_onpolicy_fast
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .run_6b_calibrated_core import audit_real_v12_passes
    from .transition_microscope_lab import OUT_DIR as XRAY_OUT_DIR, build_transition_pairs

    t_start = time.monotonic()
    arm_list = [x.strip().upper() for x in args.arms.split(",") if x.strip()]

    # Load Phase 1 35B parent Delta-F tensors (strictly zero overlap with V1-V12!)
    df_z = np.load(XRAY_OUT_DIR / f"{args.xray_tag}_deltaf.npz")
    dF_parent_full = np.array(df_z["dF_parent"], dtype=np.float32)  # (40, 25, D)
    fams = [str(x) for x in df_z["families"]]
    df_z.close()
    trans_idx = [i for i, f in enumerate(fams) if f != "paraphrase_control"]
    dF_parent_trans = dF_parent_full[:, trans_idx, :]  # (40, 20, D)
    pairs = build_transition_pairs()

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)

    ch_flat = compute_smooth_depth_channels_np(40 * 32768, lam=0.0)
    ch_decay = compute_smooth_depth_channels_np(40 * 32768, lam=float(args.lam))
    print(
        f"[Phase 2] Smooth depth law lam={args.lam}: "
        f"L00={ch_decay[0]}, L08={ch_decay[8]}, L15={ch_decay[15]}, L24={ch_decay[24]}, L39={ch_decay[39]} "
        f"(total={int(ch_decay.sum())})",
        flush=True,
    )

    arm_specs: Dict[str, Dict[str, Any]] = {
        "T0": dict(
            name=f"{args.tag}_T0_CleanUniform_Flat32K",
            ch_per_layer=ch_flat,
            tok_weight_mode="uniform",
            trans_alpha=0.0,
            onpolicy_reanchor=False,
        ),
        "T1": dict(
            name=f"{args.tag}_T1_DepthDecay_Uniform",
            ch_per_layer=ch_decay,
            tok_weight_mode="uniform",
            trans_alpha=0.0,
            onpolicy_reanchor=False,
        ),
        "T2": dict(
            name=f"{args.tag}_T2_DepthDecay_TransPull",
            ch_per_layer=ch_decay,
            tok_weight_mode="uniform",
            trans_alpha=float(args.trans_alpha),
            onpolicy_reanchor=False,
        ),
        "T3": dict(
            name=f"{args.tag}_T3_T0_OnPolicyL00_23",
            ch_per_layer=ch_flat,
            tok_weight_mode="uniform",
            trans_alpha=0.0,
            onpolicy_reanchor=True,
            router_mu_bridge=False,
        ),
        "T4": dict(
            name=f"{args.tag}_T4_T0_RouterMuL00_23",
            ch_per_layer=ch_flat,
            tok_weight_mode="uniform",
            trans_alpha=0.0,
            onpolicy_reanchor=False,
            router_mu_bridge=True,
        ),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    for ak in arm_list:
        if ak not in arm_specs:
            raise ValueError(f"Unknown arm {ak!r}")
        spec = arm_specs[ak]
        aname = spec["name"]
        print(f"\n==================== PHASE 2 ARM {ak}: {aname} ====================", flush=True)

        student_mlps, meta = build_clean_6b_core(
            e,
            parent_mlps,
            ch_per_layer=spec["ch_per_layer"],
            vault_key=args.vault,
            density_gu=0.40,
            density_dn=0.65,
            tok_weight_mode=spec["tok_weight_mode"],
            trans_alpha=spec["trans_alpha"],
            dF_parent_40=(dF_parent_trans if spec["trans_alpha"] > 0.0 else None),
            scale_mode="global_norm",
            verbose=True,
        )

        reanchor_meta = None
        bridge_meta = None
        eval_mlps = student_mlps
        if spec.get("router_mu_bridge"):
            eval_mlps, bridge_meta = attach_top8_mu_bridge_on_layers(
                e,
                student_mlps,
                VAULT_ROOT / args.vault,
                layers_range=list(range(0, 24)),
                max_tokens=16384,
                ridge=4.0,
            )
            meta["total_B"] = round(float(meta["total_B"]) + float(bridge_meta["added_B"]), 4)
        if spec.get("onpolicy_reanchor"):
            print(f"  [Arm {ak}] Running sequential causal_onpolicy drift re-anchoring on L00-L23 (48 traces)...", flush=True)
            reanchor_meta = reanchor_core_onpolicy_fast(
                e,
                VAULT_ROOT / args.vault,
                parent_mlps=parent_mlps,
                mode="causal_onpolicy",
                layers_range=list(range(0, 24)),
                ridge_alpha=0.35,
                scale_mode="global_norm",
                causal_max_traces=48,
                causal_max_seq_len=384,
                causal_batch_size=8,
                verbose=True,
            )

        # 1. Live Delta-F recovery check (did we fix the 0.876 -> 0.321 cliff?!)
        df_live = measure_live_deltaf_recovery(e, eval_mlps, dF_parent_full, pairs)
        print(
            f"  [LIVE DELTA-F {aname}] all40={df_live['mean_all40']:.3f} "
            f"(L00-07={df_live['mean_L00_07']:.3f}, L08-15={df_live['mean_L08_15']:.3f}, "
            f"L16-23={df_live['mean_L16_23']:.3f}, L24-39={df_live['mean_L24_39']:.3f})",
            flush=True,
        )

        # 2. 18-probe 3-Axis Microscope + 2 Code-Break probes + 3-Bucket Trivia
        micro = run_3axis_microscope(e, tag=aname, verbose=True)
        code_brk = eval_code_break_probes(e)
        print(f"  [CODE-BREAK {aname}] {code_brk['score']} | {code_brk['rows']}", flush=True)
        triv = eval_3bucket_trivia(e, tag=aname, verbose=True)

        # 3. Promote to Full V1-V12 Arena if --v12-all OR micro >= 12/18 OR T0/T1/T2/T3
        m_ok = int(str(micro["total"]).split("/")[0])
        run_v12 = bool(args.v12_all) or (m_ok >= 12) or (ak in ("T0", "T1", "T2", "T3"))
        v12_summary = None
        v12_audit = None
        if run_v12:
            v12 = run_caveman_v2_continuous(
                e,
                tag=aname,
                model_label=aname,
                enable_mtp_tail=False,
                save_report=True,
                verbose=True,
            )
            v12_summary = v12.get("summary")
            v12_audit = audit_real_v12_passes(v12)
            print(f"\n--- VERBATIM V1-V12 DIGEST [{aname}] ({v12_summary['score_str']}) ---", flush=True)
            for ex in v12_audit["excerpts"]:
                mark = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
                print(f"  [{ex['id']:28s}] {mark:30s} turns={ex['turns']} stop={ex['stop']:16s} | {ex['verify_detail']}", flush=True)
                if not ex["passed"]:
                    print(f"      reply: {ex['final_reply_head']!r}", flush=True)
                    print(f"      think: {ex['last_think_tail']!r}", flush=True)

        rec = dict(
            arm=ak,
            name=aname,
            total_B=meta["total_B"],
            mean_rel_post=meta["mean_rel_post"],
            early_rel_0_15=meta["early_rel_0_15"],
            late_rel_24_39=meta["late_rel_24_39"],
            live_deltaf=df_live,
            micro_total=micro["total"],
            micro_by_axis=micro["by_axis"],
            self_prior_gap=micro["self_prior_gap"],
            micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
            code_break=code_brk,
            trivia=triv,
            v12_summary=v12_summary,
            v12_audit=v12_audit,
            bridge_meta=bridge_meta,
            reanchor_meta=reanchor_meta,
            build_meta=meta,
        )
        results.append(rec)

        # Save incrementally after every arm!
        out_p = OUT_DIR / f"{args.tag}.json"
        out_p.write_text(
            json.dumps(dict(tag=args.tag, wall_s=round(time.monotonic() - t_start, 2), results=results), indent=2),
            encoding="utf-8",
        )

        # Free student MLPs cleanly before next arm
        for li in range(N_LAYERS):
            e.model.model.layers[li].mlp = parent_mlps[li]
        del student_mlps
        gc.collect()
        mx.clear_cache()

    print(f"\n[Phase 2 Transition 6B A/B DONE in {time.monotonic() - t_start:.1f}s] -> {OUT_DIR / f'{args.tag}.json'}", flush=True)


if __name__ == "__main__":
    main()
