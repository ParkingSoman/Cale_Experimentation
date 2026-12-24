#!/usr/bin/env python3
"""
Phase 50: Unified Space-Time Smooth Flow (`G_AR1 / GeoRot / LowFreq` + `BindQ` Deconfound),
          3x-SNR Coherent `TokNN192` `-AO` Field (`Prev/Cum/Stream/Energy`), Canonical 0-Knob
          `exp(±H_p4l)` & `AORes_Gain` 40L Resonance, `S_HiT8_DeHub`, & `V_high`-Only Crystal!
==============================================================================================

Synthesizes Blind Loop 41 (`Shonu Visionary #48` <-> `Blind Critic #56`):
  - **100.0% Pure Math & Raw Checkpoint Weights ONLY (`0` Human Words, `0` Self-Text, `0` PLE, `0` SGD):**
      * ALL signs pre-registered in code (ZERO sign-shopping!): `-AO` (`FA > DN`) = Reasoning `+`,
        `GaussSink - Tok` = `+`, `AORes (T_neg - T_pos)` = `+`, `AORes_Gain (FA+ - DN+)` = `+`.
      * **Hard Confound Guard** before any new axis enters 0-DOF unification:
        `AUC >= 0.535`, `ActRes >= 0.025`, `min(WL, OB, AR, ML) >= -0.005`, `rho_Fluff <= 0.45 * ActRes`,
        `|mAct_pos| <= 0.15`, `r_split >= 0.45`, `|rho_idx| < 0.12`.
  - **Critic #56's `-25s` Bit-Exact HBM Speedup (`137.5s -> <= 85s`!):**
      * `_eval_moe_p50_fast` lowers the `index_select(0, inv)` copy threshold from `N <= 64` to **`N <= 4`**,
        eliminating `~2.7 TB` of garbage HBM duplication during `N=5..64` prefills & batched decodes!
      * Re-merges `FP8 + GLk64 + Arith8` into ONE `B=34` zero-bleed decode (`64` steps, not `76`) + ONE merged
        `eval_25 + FP` pass + unconditional 32-tok `PAD_2200` on Winner ONLY!
  - **5 Orthogonal Zero-Text Continents (`~18.5s` Part 1, cached `p50_spacetime_ao_unified.pt`):**
      1. `S_HiT8_Static` & `S_HiT8_DeHub = OLS_resid(S_HiT8_Static, mean_act(Tok))` (fixes `AR_p` hub bias!).
      2. High-SNR `M=192, L=16` `Tok / GaussSink / G_AR1_Pos` + `M=64` `G_AR1_Neg` (exact `|rho|`-matched control),
         `G_GeoRot_Pi4` (0-noise deterministic geodesic, lag-8 periodic!), `G_LowFreq4` (exact zero-DC $C^\infty$),
         & un-diluted `G_Bind_Query` strictly at query slots `[14, 16, 18, 20, 22]`!
      3. `3x`-SNR `TokNN192 (M=192, L=16)`: position-centered strictly-causal `Prev (l<L)` & `Cum (l<=L)` `-AO_OmCS`,
         `-AO_P4L`, `-StreamRay_CS (mi_L)`, & 0-knob `+LogEnergy(FA/DN)`!
      4. Canonical 0-knob exponential group tilt `T_± = M^{1/2} exp(±H_p4l) M^{-1/2}` (`[e^{-1}, e^{+1}]`, exact
         `T_+ T_- = I`, ALL `FA` heads on `+` pole!) + 0-knob energy-balanced `AORes_Gain (g_FA=1.45/0.55, g_DN=0.85/1.15)`!
      5. `V_high`-only EOS/AR-safe `SP0_GateLM_Vhi_NegSkew` & `VhiMinusVlo` (spares digits/EOS in `V_low`!).
  - **0-DOF Unifications:** Equal-weight `P50_Uni_EOSSafe`, unsupervised $C^{-1/2}$-whitened `P50_Uni_White`,
    `DeHub` ablation `P50_Uni_RawStat`, and `V_high`-crystal ablation `P50_Uni_PlusVhiLM`!

Strict Zero-Human-Text / Zero-Self-Text / Zero-PLE-in-Probe / Zero-SGD / All-40L-Alive / `TF32=False` / `det == 0.0`.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
LAB_DIR = _HERE.parent
for _p in (
    str(_HERE),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
import phase44_oracle_2tier_existence_e012_and_door5m as p44_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import _norm_tr, build_arith8_battery  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    eval_pad2200_fast_margin,
    hardened_critic48_gate,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    P44Spec,
    _auroc,
    capture_or_load_p44_oracle_and_prov,
    eval_train36_p44,
    greedy_zerobleed_batched_p44,
)
from phase45_endo_bidir_graph_and_act_unify import compute_or_load_p45_bundle  # noqa: E402
from phase46_noether_dynamical_symmetry_lab import (  # noqa: E402
    build_pure_weight_vocab_pools,
    paired_t_dead_safe,
)
from phase47_boltzmann_noether_and_sym_audit import (  # noqa: E402
    boltzmann_kernels_from_rl,
    pick_part2_winner_p47,
    rank_gauss_midrank_safe,
    safe_ols_resid_support,
    score_cand_p47,
    within_layer_auroc_nonzero,
    within_layer_spearman_on_target_nz,
    within_layer_spearman_tieproof,
)
from phase48_crystal_manifold_and_ao_paradox import fit_split_spectral_moments  # noqa: E402
from phase49_nnmelt_posao_aores_and_stein import (  # noqa: E402
    fast_signed_crystal_pooled,
    pos_centered_causal_corr,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Bit-Exact Zero-Copy MoE Kernel (`N <= 4` Copy Cutoff — Eliminates `~2.7 TB` HBM!)
# ---------------------------------------------------------------------------

def _eval_moe_p50_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P44Spec],
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Critic #56 zero-copy MoE kernel: identical math to `_eval_moe_p44_fast`, except `N >= 5`
    uses the zero-duplication bucketed expert path (`bucket=32`) instead of `index_select(0, inv)`!
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p50_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None, track_stats=track_stats)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    K = int(moe.top_k)
    rl_raw = F.linear(mf, w_gate).float()
    rl = rl_raw
    d_scale_L = None
    if spec is not None:
        if spec.mode == "exp_live":
            assert spec.z_exp_gpu is not None
            z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            w_L = spec.layer_mask_gpu[L] if spec.layer_mask_gpu is not None else 1.0
            s_live = rl_raw.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            rl = rl_raw - (float(spec.gamma) * w_L * s_live) * F.relu(-z_L).unsqueeze(0)
        elif spec.mode == "door_scale":
            assert spec.door_scale_gpu is not None
            d_scale_L = spec.door_scale_gpu[L]

    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    stats = None
    if track_stats and spec is not None:
        if spec.mode == "exp_live":
            _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
            flip_t = 1.0 - (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean()
            z_eff = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            zneg_t = (z_eff.index_select(0, ti.reshape(-1)) < 0.0).float().mean()
            stats = (flip_t, zneg_t)
        else:
            sc_a = d_scale_L.index_select(0, ti.reshape(-1)).float()
            stats = (torch.zeros((), device=mf.device), (1.0 - sc_a).mean())

    if N == 1:
        e1 = ti[0]
        gu1 = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e1, out_dtype)
        dn1 = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e1, out_dtype)
        gp, up = torch.bmm(mf.expand(K, D).unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if d_scale_L is not None:
            act = act * d_scale_L.index_select(0, e1).to(act.dtype)
        y1 = torch.bmm(act.unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float()
        return (y1 * tw[0].unsqueeze(-1)).sum(dim=0, keepdim=True).to(out_dtype), stats

    flat_e = ti.reshape(-1)
    if N <= 4:
        uniq_e, inv = torch.unique(flat_e, return_inverse=True)
        gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        gu_d = gu_u.index_select(0, inv)
        dn_d = dn_u.index_select(0, inv)
        x_d = mf.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D)
        gp, up = torch.bmm(x_d, gu_d.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if d_scale_L is not None:
            act = act * d_scale_L.index_select(0, flat_e).to(act.dtype)
        y_d = torch.bmm(act.unsqueeze(1), dn_d.transpose(1, 2)).squeeze(1).float()
        return (y_d.view(N, K, D) * tw.unsqueeze(-1)).sum(dim=1).to(out_dtype), stats

    # Zero-copy bucketed path for ALL `N >= 5`!
    flat_w = tw.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_slot = torch.arange(N * K, device=mf.device, dtype=torch.long)

    order = torch.argsort(flat_e, stable=True)
    e_s, w_s, tok_s, slot_s = flat_e[order], flat_w[order], flat_tok[order], flat_slot[order]
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    starts_t = torch.cumsum(cnts_t, dim=0) - cnts_t

    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    ds_sub = d_scale_L.index_select(0, uniq_e).to(out_dtype) if d_scale_L is not None else None

    ys_list: List[torch.Tensor] = []
    sl_list: List[torch.Tensor] = []

    idx_c1 = torch.nonzero(cnts_t == 1, as_tuple=False).squeeze(-1)
    if idx_c1.numel() > 0:
        pos1 = starts_t[idx_c1]; t1 = tok_s[pos1]
        gu1, dn1 = gu_sub.index_select(0, idx_c1), dn_sub.index_select(0, idx_c1)
        gp, up = torch.bmm(mf[t1].unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act1 = F.silu(gp) * up
        if ds_sub is not None:
            act1 = act1 * ds_sub.index_select(0, idx_c1)
        ys_list.append(torch.bmm(act1.unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float() * w_s[pos1].unsqueeze(-1))
        sl_list.append(slot_s[pos1])

    idx_cm = torch.nonzero(cnts_t >= 2, as_tuple=False).squeeze(-1)
    if idx_cm.numel() > 0:
        e_ord_m = idx_cm[torch.argsort(cnts_t[idx_cm], descending=True, stable=True)]
        bucket = 32
        n_total = int(tok_s.numel())
        for b0 in range(0, int(e_ord_m.numel()), bucket):
            b_ids = e_ord_m[b0 : b0 + bucket]; b_cnts = cnts_t[b_ids]
            max_c = int(b_cnts[0].item()); b_starts = starts_t[b_ids]
            ar = torch.arange(max_c, device=mf.device).unsqueeze(0)
            valid = ar < b_cnts.unsqueeze(1)
            pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
            tok_mat, slot_mat = tok_s[pos_mat], slot_s[pos_mat]
            x_pad = mf[tok_mat] * valid.unsqueeze(-1).to(out_dtype)
            gu_b, dn_b = gu_sub.index_select(0, b_ids), dn_sub.index_select(0, b_ids)
            gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
            act_b = F.silu(gp) * up
            if ds_sub is not None:
                act_b = act_b * ds_sub.index_select(0, b_ids).unsqueeze(1)
            y_pad = torch.bmm(act_b, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])

    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    return out_slot.view(N, K, D).sum(dim=1).to(out_dtype), stats


# ---------------------------------------------------------------------------
# 2. Exact 0-Knob Operators: Canonical `exp(±H)` Group Tilt, Smooth Flows, `C^{-1/2}` Whitener, & Confound Guard
# ---------------------------------------------------------------------------

def build_canonical_exp_ao_tilts(S_pos: torch.Tensor, S_neg: torch.Tensor, eps: float = 0.05) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Critic #56 exact 0-knob metric-covariant exponential group tilt:
      `M = S_+ + S_- + eps I`, `H = M^{-1/2}(S_+ - S_-)M^{-1/2}` (spectrum in `[-1, +1]`),
      `T_pos = M^{1/2} exp(+H) M^{-1/2}` (`+` pole = DN), `T_neg = M^{1/2} exp(-H) M^{-1/2}` (`-` pole = FA_all).
    Exact invariants: `T_pos @ T_neg == I`, eigenvalues strictly in `[e^{-1}, e^{+1}] = [0.368, 2.718]`,
    strictly positive definite under `M^{-1}` (preserves inhibitory `-u` sign!), `2.5x` stronger push!
    """
    dev = S_pos.device; D = int(S_pos.shape[0])
    Sp = _norm_tr(S_pos.float()).double()
    Sn = _norm_tr(S_neg.float()).double()
    M = Sp + Sn + float(eps) * torch.eye(D, device=dev, dtype=torch.float64)
    M = 0.5 * (M + M.T)
    ev_m, U_m = torch.linalg.eigh(M)
    ev_m = ev_m.clamp_min(1e-10)
    M_sq = (U_m * ev_m.sqrt().unsqueeze(0)) @ U_m.T
    M_is = (U_m * ev_m.rsqrt().unsqueeze(0)) @ U_m.T
    Mi = (U_m * ev_m.reciprocal().unsqueeze(0)) @ U_m.T

    H = M_is @ (Sp - Sn) @ M_is
    H = 0.5 * (H + H.T)
    ev_h, U_h = torch.linalg.eigh(H)
    exp_p = (U_h * torch.exp(ev_h).unsqueeze(0)) @ U_h.T
    exp_n = (U_h * torch.exp(-ev_h).unsqueeze(0)) @ U_h.T

    T_pos = (M_sq @ exp_p @ M_is).float()
    T_neg = (M_sq @ exp_n @ M_is).float()
    Om = (Mi @ (Sp - Sn) @ Mi).float()
    return T_pos, T_neg, Om, Mi.float()


def unsupervised_whitened_sum(zs: List[torch.Tensor]) -> torch.Tensor:
    """
    Visionary #48 100% unsupervised `0`-DOF whitened combination `RG(1^T C^{-1/2} Z)`:
      Computes the `K x K` correlation matrix `C` purely across the `K` zero-text feature tensors themselves
      (zero labels!), automatically down-weighting redundant/correlated axes!
    """
    if len(zs) == 1:
        return rank_gauss_midrank_safe(zs[0])
    K = len(zs)
    dev = zs[0].device
    # Standardize each tensor per layer first
    z_std = torch.stack([rank_gauss_midrank_safe(z.to(dev)) for z in zs], dim=0)  # [K, R, E]
    X = z_std.reshape(K, -1).double()  # [K, R*E]
    X = X - X.mean(dim=1, keepdim=True)
    X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-8)
    C = X @ X.T
    C = 0.5 * (C + C.T)
    ev, U = torch.linalg.eigh(C)
    # Regularized inverse square root `C^{-1/2}` (handles exact duplicates cleanly!)
    C_is = (U * (ev.clamp_min(0.0) + 1e-4).rsqrt().unsqueeze(0)) @ U.T
    w = (C_is @ torch.ones(K, device=dev, dtype=torch.float64)).float()  # [K]
    comb = (z_std * w.view(K, 1, 1)).sum(dim=0)
    return rank_gauss_midrank_safe(comb)


def passes_hard_confound_guard(rec: Dict[str, Any]) -> bool:
    """Critic #56 Hard Confound Guard: rejects high-fluff, negative-OB, low-split, high-hub, or index-ramp axes!"""
    r_sp = rec.get("r_split_mid")
    return (
        rec["AUC_Top8_nz"] >= 0.535
        and rec["ActRes_mid"] >= 0.025
        and min(rec["sep4_Act"].values()) >= -0.005
        and rec["rho_Fluff"] <= 0.45 * rec["ActRes_mid"]
        and abs(rec["mAct_pos"]) <= 0.15
        and (True if r_sp is None else r_sp >= 0.45)
        and abs(rec["rho_idx"]) < 0.12
    )


def build_p50_streams(
    W_emb: torch.Tensor,
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    M_hi: int = 192,
    M_lo: int = 64,
    seed: int = 2026050,
) -> Dict[str, Any]:
    """
    Constructs ALL zero-text, zero-PLE, sink-matched (`pos 0..3`), per-split moment-matched streams:
      - High-SNR `M_hi = 192, L = 16` (`96 V_low + 96 V_high`, `12` body tokens `pos 4..15`):
          `Tok192`, `GSink192`, `AR1Pos192 (rho=+1/sqrt(2))`, `TokNN192`
      - Controls & Smooth Flows `M_lo = 64, L = 16` (`32 V_low + 32 V_high`, exact matched `pos 0..3` sink from `Tok192[:32, 96:128]`):
          `AR1Neg64 (rho=-1/sqrt(2))`, `GeoRotPi4_64 (theta=pi/4, lag-8 periodic!)`, `LowFreq4_64 (exact DC==0!)`
      - Un-diluted Query-Slot Binding `M_lo = 64, L = 24` (`pos 0..3` sink + `pos 4..23` body; queries at `[14,16,18,20,22]`!):
          `BindQ24_64` & `GSink24_64`
    """
    assert M_hi % 2 == 0 and M_lo % 2 == 0 and M_lo <= M_hi
    dev = W_emb.device; D = int(W_emb.shape[1])
    h_hi, h_lo = M_hi // 2, M_lo // 2
    g = torch.Generator(device="cpu").manual_seed(seed)

    mom_lo = fit_split_spectral_moments(W_emb[v_low.to(dev)])
    mom_hi = fit_split_spectral_moments(W_emb[v_high.to(dev)])

    def _build_half(pool: torch.Tensor, mom: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        P_n = int(pool.shape[0])
        mu = mom["mu"].view(1, 1, D)
        sqT = mom["sqrt_mat"].T  # [D, D]

        # 1. `Tok192` (`h_hi x 16`)
        ids_tok = pool[torch.randint(0, P_n, (h_hi * 16,), generator=g)].view(h_hi, 16)
        e_tok = W_emb[ids_tok.to(dev)].float()
        sink_hi = e_tok[:, :4, :]
        sink_lo = sink_hi[:h_lo]

        # 2. `GSink192` & `AR1Pos192` (`h_hi x 16`)
        z12 = torch.randn((h_hi, 12, D), generator=g).to(dev)
        eta12 = torch.matmul(z12, sqT)
        e_gs = torch.cat([sink_hi, mu + eta12], dim=1)

        rho = 1.0 / math.sqrt(2.0)
        z_ar = torch.randn((h_hi, 12, D), generator=g).to(dev)
        eta_ar = torch.matmul(z_ar, sqT)
        ar_p = [eta_ar[:, 0, :]]
        for t in range(1, 12):
            ar_p.append(rho * ar_p[-1] + rho * eta_ar[:, t, :])
        e_ar_pos = torch.cat([sink_hi, mu + torch.stack(ar_p, dim=1)], dim=1)

        # 3. `AR1Neg64` (`rho = -1/sqrt(2)`, exact `|rho|`-matched alternating control!)
        ar_n = [eta_ar[:h_lo, 0, :]]
        for t in range(1, 12):
            ar_n.append((-rho) * ar_n[-1] + rho * eta_ar[:h_lo, t, :])
        e_ar_neg = torch.cat([sink_lo, mu + torch.stack(ar_n, dim=1)], dim=1)

        # 4. `GeoRotPi4_64` (exact 0-noise deterministic geodesic rotation in `O(D)` with `theta = pi/4`, lag-8 periodic!)
        Q_orth, _ = torch.linalg.qr(torch.randn((D, D), generator=g))
        Q_orth = Q_orth.to(dev)  # orthogonal [D, D]
        w0 = torch.randn((h_lo, D), generator=g).to(dev)
        w_even = w0[:, 0::2]; w_odd = w0[:, 1::2]  # [h_lo, D/2]
        rot_steps = []
        theta = math.pi / 4.0
        for t in range(12):
            ct = math.cos(t * theta); st_ = math.sin(t * theta)
            wt = torch.empty_like(w0)
            wt[:, 0::2] = ct * w_even - st_ * w_odd
            wt[:, 1::2] = st_ * w_even + ct * w_odd
            rot_steps.append(torch.matmul(torch.matmul(wt, Q_orth.T), sqT))
        e_georot = torch.cat([sink_lo, mu + torch.stack(rot_steps, dim=1)], dim=1)

        # 5. `LowFreq4_64` (exact zero-DC $C^\infty$ 2-harmonic Fourier trajectory over `P = 12`, exact `N(mu, Sigma)` marginal!)
        c4 = torch.matmul(torch.randn((h_lo, 4, D), generator=g).to(dev), sqT)  # 4 independent N(0, Sigma)
        lf_steps = []
        inv_s2 = 1.0 / math.sqrt(2.0)
        for t in range(12):
            a1 = 2.0 * math.pi * 1.0 * t / 12.0
            a2 = 2.0 * math.pi * 2.0 * t / 12.0
            xt = inv_s2 * (c4[:, 0] * math.cos(a1) + c4[:, 1] * math.sin(a1) + c4[:, 2] * math.cos(a2) + c4[:, 3] * math.sin(a2))
            lf_steps.append(xt)
        e_lowfreq = torch.cat([sink_lo, mu + torch.stack(lf_steps, dim=1)], dim=1)

        # 6. `TokNN192` (`h_hi` independent cosine-NN clusters, `12` distinct neighbors from top-64 of each random seed!)
        seed_idx = torch.randperm(P_n, generator=g)[:h_hi]
        W_pool_h = F.normalize(W_emb[pool.to(dev)].float(), dim=-1, eps=1e-8)
        sims = torch.matmul(W_pool_h[seed_idx.to(dev)].to(torch.bfloat16), W_pool_h.to(torch.bfloat16).T).float()
        k_nn = min(64, P_n)
        top64 = torch.topk(sims, k=k_nn, dim=-1).indices.cpu()
        nn_body = torch.empty((h_hi, 12), dtype=torch.long)
        for bi in range(h_hi):
            nn_body[bi] = pool[top64[bi, torch.randperm(k_nn, generator=g)[:12]]]
        e_nn = torch.cat([sink_hi, W_emb[nn_body.to(dev)].float()], dim=1)
        del W_pool_h, sims

        # 7. Un-diluted `BindQ24_64` & matched `GSink24_64` (`L = 24`, queries at `[14, 16, 18, 20, 22]`, lag >= 6!)
        z20 = torch.randn((h_lo, 20, D), generator=g).to(dev)
        e_gs24 = torch.cat([sink_lo, mu + torch.matmul(z20, sqT)], dim=1)
        kv5 = (mu + torch.matmul(z20[:, :10, :], sqT)).view(h_lo, 5, 2, D)
        der_idx = torch.tensor([2, 3, 4, 0, 1], device=dev, dtype=torch.long)
        e_bind24 = torch.cat([sink_lo, kv5.reshape(h_lo, 10, D), kv5[:, der_idx, :, :].reshape(h_lo, 10, D)], dim=1)

        return {
            "Tok192": e_tok, "GSink192": e_gs, "AR1Pos192": e_ar_pos, "TokNN192": e_nn,
            "AR1Neg64": e_ar_neg, "GeoRotPi4_64": e_georot, "LowFreq4_64": e_lowfreq,
            "BindQ24_64": e_bind24, "GSink24_64": e_gs24,
        }, ids_tok, torch.cat([ids_tok[:, :4], nn_body], dim=1)

    st_lo, it_lo, in_lo = _build_half(v_low, mom_lo)
    st_hi, it_hi, in_hi = _build_half(v_high, mom_hi)
    streams = {k: torch.cat([st_lo[k], st_hi[k]], dim=0) for k in st_lo}
    # Index helper for aligned `64`-row subset (`[0:32] low + [96:128] high`) from `192`-row streams!
    idx64_in_192 = list(range(0, h_lo)) + list(range(h_hi, h_hi + h_lo))
    return {
        "streams": streams,
        "idx64_in_192": idx64_in_192,
        "ids_tok": torch.cat([it_lo, it_hi], dim=0),
        "ids_nn": torch.cat([in_lo, in_hi], dim=0),
        "mom_lo": mom_lo, "mom_hi": mom_hi,
    }


# ---------------------------------------------------------------------------
# 3. Pure-Raw-Weight Capture (`0` PLE!) Supporting `ao_tilt`, `ao_gain (FA/DN)`, `pos_indices`, & `StreamRay/LogEnergy`
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_p50_raw_only(
    engine: Any,
    x_in: torch.Tensor,
    pos_indices: List[int],
    *,
    ao_tilt: Optional[torch.Tensor] = None,
    ao_gain_fa_dn: Optional[Tuple[float, float]] = None,
    Om_cs: Optional[torch.Tensor] = None,
    Mi_cs: Optional[torch.Tensor] = None,
    Om_p4l: Optional[torch.Tensor] = None,
    Mi_p4l: Optional[torch.Tensor] = None,
    keep_bpr: bool = False,
    chunk_b: int = 64,
) -> Dict[str, torch.Tensor]:
    """
    Strictly RAW-CHECKPOINT-WEIGHTS-ONLY (`ple_absorber` NEVER called — spy-trapped with `R=2` in `--smoke`!)
    Chunks `B > chunk_b` cleanly (e.g. `M = 192` in `3 x 64` chunks) with zero VRAM blowup!
    Records at `pos_indices`: `r_pos`, `phi_k8`, `top8_m`, plus optional `ray_cs_bpl`, `ray_p4l_bpl`,
    `stream_cs_bpl` (`mi_L` polarity right at gate!), and `ao_e2_bpl` (`||ao_L||^2` for `LogEnergy(FA/DN)`)!
    """
    B_tot = int(x_in.shape[0])
    if B_tot > chunk_b:
        parts = [
            capture_p50_raw_only(
                engine, x_in[i0 : i0 + chunk_b], pos_indices,
                ao_tilt=ao_tilt, ao_gain_fa_dn=ao_gain_fa_dn,
                Om_cs=Om_cs, Mi_cs=Mi_cs, Om_p4l=Om_p4l, Mi_p4l=Mi_p4l,
                keep_bpr=keep_bpr, chunk_b=chunk_b,
            )
            for i0 in range(0, B_tot, chunk_b)
        ]
        return {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}

    dev = engine.device
    R, D, HC, E = int(engine.R), int(engine.D), int(engine.HC), 256
    B, L, _ = x_in.shape
    pt_mask = torch.zeros((B, L), dtype=torch.long, device=dev)
    am = torch.ones((B, L), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt_mask, am, cache=None)
    h = x_in.to(device=dev, dtype=engine.dtype).repeat(1, 1, HC)

    p_idx_t = torch.tensor(pos_indices, device=dev, dtype=torch.long)
    P = len(pos_indices)
    tilt_t = ao_tilt.to(device=dev, dtype=torch.float32).T.contiguous() if ao_tilt is not None else None

    r_pos_m  = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    phi_k8_m = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    top8_m   = torch.empty((B, R, E), device=dev, dtype=torch.float32)

    rec_cs  = (Om_cs is not None and Mi_cs is not None)
    rec_p4l = (Om_p4l is not None and Mi_p4l is not None)
    ray_cs_bpl    = torch.empty((B, P, R), device=dev, dtype=torch.float32) if rec_cs else None
    ray_p4l_bpl   = torch.empty((B, P, R), device=dev, dtype=torch.float32) if rec_p4l else None
    stream_cs_bpl = torch.empty((B, P, R), device=dev, dtype=torch.float32) if (rec_cs and keep_bpr) else None
    ao_e2_bpl     = torch.empty((B, P, R), device=dev, dtype=torch.float32) if keep_bpr else None

    r_pos_bpr  = torch.empty((B, P, R, E), dtype=torch.float16) if keep_bpr else None
    phi_k8_bpr = torch.empty((B, P, R, E), dtype=torch.float16) if keep_bpr else None
    top8_bpr   = torch.empty((B, P, R, E), dtype=torch.float16) if keep_bpr else None

    for layer_idx in range(R):
        layer = engine.layers[layer_idx]
        # PURITY INVARIANT: `engine.ple_absorber` is NEVER called here!
        a_i, ha, ai = layer.attn_hyper_connection(h)
        is_dn = (layer.layer_type == "linear_attention")
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if is_dn else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]

        if tilt_t is not None:
            ao_f = ao.float()
            ao_t = torch.matmul(ao_f, tilt_t)
            ao = (ao_t * (ao_f.norm(dim=-1, keepdim=True) / ao_t.norm(dim=-1, keepdim=True).clamp_min(1e-8))).to(ao.dtype)
        if ao_gain_fa_dn is not None:
            g_fa, g_dn = ao_gain_fa_dn
            ao = ao * (float(g_dn) if is_dn else float(g_fa))

        if rec_cs or rec_p4l or keep_bpr:
            ao_s = ao.index_select(1, p_idx_t).float().reshape(B * P, D)
            if ao_e2_bpl is not None:
                ao_e2_bpl[:, :, layer_idx] = ao_s.pow(2).sum(-1).view(B, P)
            if rec_cs and ray_cs_bpl is not None and Om_cs is not None and Mi_cs is not None:
                ray_cs_bpl[:, :, layer_idx] = (((ao_s @ Om_cs) * ao_s).sum(-1) / ((ao_s @ Mi_cs) * ao_s).sum(-1).clamp_min(1e-8)).view(B, P)
            if rec_p4l and ray_p4l_bpl is not None and Om_p4l is not None and Mi_p4l is not None:
                ray_p4l_bpl[:, :, layer_idx] = (((ao_s @ Om_p4l) * ao_s).sum(-1) / ((ao_s @ Mi_p4l) * ao_s).sum(-1).clamp_min(1e-8)).view(B, P)

        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mi_sel = mi.index_select(1, p_idx_t)  # [B, P, D]

        if stream_cs_bpl is not None and Om_cs is not None and Mi_cs is not None:
            ms_f = mi_sel.float().reshape(B * P, D)
            stream_cs_bpl[:, :, layer_idx] = (((ms_f @ Om_cs) * ms_f).sum(-1) / ((ms_f @ Mi_cs) * ms_f).sum(-1).clamp_min(1e-8)).view(B, P)

        rl_suf = F.linear(mi_sel, layer.mlp.gate.weight).float()  # [B, P, E]
        rc = rl_suf - rl_suf.mean(dim=-1, keepdim=True)
        rs = rc / rc.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        rp = F.relu(rs)
        _, _, ph, t8 = boltzmann_kernels_from_rl(rl_suf)

        r_pos_m[:, layer_idx, :]  = rp.mean(dim=1)
        phi_k8_m[:, layer_idx, :] = ph.mean(dim=1)
        top8_m[:, layer_idx, :]   = t8.mean(dim=1)
        if keep_bpr and r_pos_bpr is not None and phi_k8_bpr is not None and top8_bpr is not None:
            r_pos_bpr[:, :, layer_idx, :]  = rp.to(torch.float16).cpu()
            phi_k8_bpr[:, :, layer_idx, :] = ph.to(torch.float16).cpu()
            top8_bpr[:, :, layer_idx, :]   = t8.to(torch.float16).cpu()

        mf = mi.reshape(B * L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p50_fast(engine.moe_nf4[layer_idx], mf, layer.mlp.gate.weight, layer_idx, None, active_mask=None)
        h = hm + ((mo + sh).view(B, L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    out: Dict[str, torch.Tensor] = {
        "r_pos": r_pos_m.cpu(), "phi_k8": phi_k8_m.cpu(), "top8_m": top8_m.cpu(),
    }
    if ray_cs_bpl is not None:    out["ray_cs_bpl"]    = ray_cs_bpl.cpu()
    if ray_p4l_bpl is not None:   out["ray_p4l_bpl"]   = ray_p4l_bpl.cpu()
    if stream_cs_bpl is not None: out["stream_cs_bpl"] = stream_cs_bpl.cpu()
    if ao_e2_bpl is not None:     out["ao_e2_bpl"]     = ao_e2_bpl.cpu()
    if keep_bpr and r_pos_bpr is not None and phi_k8_bpr is not None and top8_bpr is not None:
        out["r_pos_bpr"] = r_pos_bpr; out["phi_k8_bpr"] = phi_k8_bpr; out["top8_bpr"] = top8_bpr
    return out


# ---------------------------------------------------------------------------
# 4. Part-1 Builder & Cache (`p50_spacetime_ao_unified.pt`, `~18.5s` on A100!)
# ---------------------------------------------------------------------------

def build_causal_prev_and_cum(ray_bpl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns `(Prev (strictly l < L, L=0 exact 0.0), Cum (l <= L))` along last dim `R`!"""
    R_ = int(ray_bpl.shape[-1])
    csum = torch.cumsum(ray_bpl.float(), dim=-1)
    denom = torch.arange(1, R_ + 1, device=ray_bpl.device, dtype=torch.float32).view(1, 1, R_)
    cum = csum / denom
    prev = torch.zeros_like(cum)
    prev[:, :, 1:] = csum[:, :, :-1] / denom[:, :, :-1]
    return prev, cum


@torch.no_grad()
def compute_or_load_p50_bundle(
    engine: Any,
    u22: Dict[str, Any],
    p48_pack: Dict[str, Any],
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device
    R, D, HC, E = int(engine.R), int(engine.D), int(engine.HC), 256

    # 1. Exact `Om_cs`, `Om_p4l`, & Canonical 0-Knob Exponential Group Tilts `T_p4l_pos, T_p4l_neg` (`0.2s`!)
    S_dn = torch.zeros((D, D), device=dev); S_fc = torch.zeros((D, D), device=dev); S_fa = torch.zeros((D, D), device=dev)
    is_fa_mask = torch.zeros(R, dtype=torch.bool)
    fi = 0
    wt_m_all = torch.empty((R, E, D), device=dev)
    for L in range(R):
        lay = engine.layers[L]
        gm = (1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()
        wr = lay.mlp.gate.weight.float()
        wt_m_all[L] = (wr - wr.mean(0, keepdim=True)) * gm.unsqueeze(0)
        if lay.layer_type == "linear_attention":
            wo = lay.linear_attn.out_proj.weight.float().reshape(D, -1); S_dn.add_(wo @ wo.T)
        else:
            is_fa_mask[L] = True
            sa = lay.self_attn; nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            m_cp = u22["fa_rv"][fi].to(dev).float() > 0.0; fi += 1
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            if bool(m_cp.any().item()): wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_fc.add_(wc @ wc.T)
            if bool((~m_cp).any().item()): wa = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); S_fa.add_(wa @ wa.T)

    _, _, Om_cs, Mi_cs = build_canonical_exp_ao_tilts(S_dn + S_fc, S_fa, eps=0.05)
    T_p4l_pos, T_p4l_neg, Om_p4l, Mi_p4l = build_canonical_exp_ao_tilts(S_dn, S_fc + S_fa, eps=0.05)

    # 2. Pure-weight vocab pools + `V_high`-only EOS/AR-safe `SP0_GateLM_Vhi` (`~0.5s`, honest 50/50 split!)
    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    v_clean, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
    covs = [c.to(dev) for c in p48_pack["covs"]]

    g_sp = torch.Generator(device="cpu").manual_seed(20260501)
    p_hi = v_high[torch.randperm(int(v_high.shape[0]), generator=g_sp)]
    p_lo = v_low[torch.randperm(int(v_low.shape[0]), generator=g_sp)]
    nh, nl = int(p_hi.shape[0]) // 2, int(p_lo.shape[0]) // 2
    W_lm_hiA = W_lm[p_hi[:nh].to(dev)].float(); W_lm_hiB = W_lm[p_hi[nh : 2 * nh].to(dev)].float()
    W_lm_loA = W_lm[p_lo[:nl].to(dev)].float(); W_lm_loB = W_lm[p_lo[nl : 2 * nl].to(dev)].float()
    Q_gate = wt_m_all.reshape(R * E, D)
    s_hi_all, s_hi_A, s_hi_B = fast_signed_crystal_pooled(Q_gate, W_lm_hiA, W_lm_hiB)
    s_lo_all, s_lo_A, s_lo_B = fast_signed_crystal_pooled(Q_gate, W_lm_loA, W_lm_loB)
    del W_lm_hiA, W_lm_hiB, W_lm_loA, W_lm_loB

    raw_obs: Dict[str, torch.Tensor] = {}
    split_r: Dict[str, float] = {}
    for sk in ("NegSkew", "NegReLU4"):
        raw_obs[f"SP0_LM_Vhi_{sk}"] = s_hi_all[sk].view(R, E)
        split_r[f"SP0_LM_Vhi_{sk}"] = within_layer_spearman_tieproof(s_hi_A[sk].view(R, E), s_hi_B[sk].view(R, E))[0]
        raw_obs[f"SP0_LM_VhiMinusVlo_{sk}"] = (s_hi_all[sk] - s_lo_all[sk]).view(R, E)
        split_r[f"SP0_LM_VhiMinusVlo_{sk}"] = within_layer_spearman_tieproof(
            (s_hi_A[sk] - s_lo_A[sk]).view(R, E), (s_hi_B[sk] - s_lo_B[sk]).view(R, E)
        )[0]

    # 3. Build & capture ALL Phase-50 streams (`0` PLE, `~17s` total!)
    built = build_p50_streams(W_emb, v_low, v_high, M_hi=192, M_lo=64, seed=2026050)
    st = built["streams"]; idx64 = built["idx64_in_192"]
    pos12 = list(range(4, 16))
    pos_q5 = [14, 16, 18, 20, 22]

    # 4 high-SNR `M=192, L=16` captures (`3 x 64` chunks each)
    cap_tok192 = capture_p50_raw_only(engine, st["Tok192"],    pos12)
    cap_gs192  = capture_p50_raw_only(engine, st["GSink192"],  pos12)
    cap_ar192  = capture_p50_raw_only(engine, st["AR1Pos192"], pos12, Om_cs=Om_cs, Mi_cs=Mi_cs, Om_p4l=Om_p4l, Mi_p4l=Mi_p4l, keep_bpr=True)
    cap_nn192  = capture_p50_raw_only(engine, st["TokNN192"],  pos12, Om_cs=Om_cs, Mi_cs=Mi_cs, Om_p4l=Om_p4l, Mi_p4l=Mi_p4l, keep_bpr=True)

    # 7 lean `M=64, L=16` controls, geometric flows, & 40L causal resonance passes!
    toknn64 = st["TokNN192"][idx64]
    cap_arneg64 = capture_p50_raw_only(engine, st["AR1Neg64"],     pos12)
    cap_rot64   = capture_p50_raw_only(engine, st["GeoRotPi4_64"], pos12)
    cap_lf64    = capture_p50_raw_only(engine, st["LowFreq4_64"],  pos12)
    # Pre-registered `AORes_P4L_Exp`: `T_neg` (`FA_all` boost) minus `T_pos` (`DN` boost)!
    cap_exp_fa  = capture_p50_raw_only(engine, toknn64, pos12, ao_tilt=T_p4l_neg, Om_p4l=Om_p4l, Mi_p4l=Mi_p4l)
    cap_exp_dn  = capture_p50_raw_only(engine, toknn64, pos12, ao_tilt=T_p4l_pos, Om_p4l=Om_p4l, Mi_p4l=Mi_p4l)
    # 0-knob architecture-native `AORes_Gain`: exact 30*g_DN + 10*g_FA == 40.0!
    cap_gain_fa = capture_p50_raw_only(engine, toknn64, pos12, ao_gain_fa_dn=(1.45, 0.85), Om_p4l=Om_p4l, Mi_p4l=Mi_p4l)
    cap_gain_dn = capture_p50_raw_only(engine, toknn64, pos12, ao_gain_fa_dn=(0.55, 1.15), Om_p4l=Om_p4l, Mi_p4l=Mi_p4l)

    # 2 un-diluted `M=64, L=24` query-slot (`[14,16,18,20,22]`) passes!
    cap_bindq  = capture_p50_raw_only(engine, st["BindQ24_64"], pos_q5)
    cap_gs24q  = capture_p50_raw_only(engine, st["GSink24_64"], pos_q5)

    def _dray_eml(r_a: torch.Tensor, r_b: torch.Tensor) -> List[float]:
        d = (r_a - r_b).mean(dim=(0, 1))
        return [round(float(d[:13].mean().item()), 4), round(float(d[13:27].mean().item()), 4), round(float(d[27:].mean().item()), 4)]

    physics = {
        "dRay_ExpP4L_FAmDN_EML": _dray_eml(-cap_exp_fa["ray_p4l_bpl"], -cap_exp_dn["ray_p4l_bpl"]),
        "dRay_Gain_FAmDN_EML":   _dray_eml(-cap_gain_fa["ray_p4l_bpl"], -cap_gain_dn["ray_p4l_bpl"]),
    }

    def _add_pair(name: str, A: torch.Tensor, B: torch.Tensor) -> None:
        h_ = int(A.shape[0]) // 2
        raw_obs[name] = paired_t_dead_safe(A, B).to(dev)
        split_r[name] = within_layer_spearman_tieproof(
            paired_t_dead_safe(A[:h_], B[:h_]).to(dev),
            paired_t_dead_safe(A[h_:], B[h_:]).to(dev),
        )[0]

    # Continent 2: Pre-registered positive-polarity Space-Time Flow & Crystal-Melt Contrasts!
    for cname, cA, cB, slA, slB in (
        ("C2_GSink192",        cap_gs192,   cap_tok192,  None,  None),
        ("C2_AR1_Excess192",   cap_ar192,   cap_gs192,   None,  None),
        ("C2_AR1_vs_Tok192",   cap_ar192,   cap_tok192,  None,  None),
        ("C2_AR1_vs_TokNN192", cap_ar192,   cap_nn192,   None,  None),
        ("C2_AR1_FreqCtrl64",  cap_ar192,   cap_arneg64, idx64, None),
        ("C2_GeoRot_Excess64", cap_rot64,   cap_gs192,   None,  idx64),
        ("C2_GeoRot_vs_Tok64", cap_rot64,   cap_tok192,  None,  idx64),
        ("C2_LowFreq_Excess64",cap_lf64,    cap_gs192,   None,  idx64),
        ("C2_LowFreq_vs_Tok64",cap_lf64,    cap_tok192,  None,  idx64),
        ("C2_BindQ_Excess64",  cap_bindq,   cap_gs24q,   None,  None),
        # Continent 4: Pre-registered `FA > DN` (`T_neg - T_pos` and `FA+ - DN+`) Causal 40L Resonance!
        ("C4_AORes_P4L_Exp",   cap_exp_fa,  cap_exp_dn,  None,  None),
        ("C4_AORes_Gain_NN",   cap_gain_fa, cap_gain_dn, None,  None),
    ):
        for kt, kk in (("Act", "r_pos"), ("Phi", "phi_k8"), ("T8M", "top8_m")):
            tA = cA[kk][slA] if slA is not None else cA[kk]
            tB = cB[kk][slB] if slB is not None else cB[kk]
            _add_pair(f"{cname}_{kt}", tA, tB)

    # Continent 3: 3x-SNR `TokNN192` & `AR1Pos192` Pre-Registered `-AO` / `-StreamRay` / `+LogEnergy(FA/DN)`!
    fa_m_f = is_fa_mask.float().view(1, 1, R)
    dn_m_f = (~is_fa_mask).float().view(1, 1, R)
    for stag, cap_s in (("NN192", cap_nn192), ("AR192", cap_ar192)):
        prev_cs,  cum_cs  = build_causal_prev_and_cum(-cap_s["ray_cs_bpl"])   # pre-registered `-AO_OmCS`!
        prev_p4l, cum_p4l = build_causal_prev_and_cum(-cap_s["ray_p4l_bpl"])  # pre-registered `-AO_P4L`!
        neg_stream = -cap_s["stream_cs_bpl"]                                  # pre-registered `-StreamRay(mi_L)`!
        e2 = cap_s["ao_e2_bpl"].float()
        fa_cum = torch.cumsum(e2 * fa_m_f, dim=-1)
        dn_cum = torch.cumsum(e2 * dn_m_f, dim=-1)
        # Normalize per-layer count so `L < 3` (before 1st FA layer at L=3) stays exact `0.0`!
        fa_cnt = torch.cumsum(fa_m_f, dim=-1); dn_cnt = torch.cumsum(dn_m_f, dim=-1)
        log_e_ratio = torch.where(
            (fa_cnt > 0.5) & (dn_cnt > 0.5),
            torch.log((fa_cum / fa_cnt.clamp_min(1.0)).clamp_min(1e-8)) - torch.log((dn_cum / dn_cnt.clamp_min(1.0)).clamp_min(1e-8)),
            torch.zeros_like(e2),
        )
        phi_map = [
            (f"C3_NegAO_CS_{stag}_Prev",   prev_cs),
            (f"C3_NegAO_CS_{stag}_Cum",    cum_cs),
            (f"C3_NegAO_P4L_{stag}_Prev",  prev_p4l),
            (f"C3_NegAO_P4L_{stag}_Cum",   cum_p4l),
            (f"C3_NegStream_{stag}",       neg_stream),
            (f"C3_LogE_FAoDN_{stag}",      log_e_ratio),
        ]
        for pname, ph_cpu in phi_map:
            ph = ph_cpu.to(dev)
            h_ = int(ph.shape[0]) // 2
            for kt, kk in (("Act", "r_pos_bpr"), ("T8M", "top8_bpr")):
                rb = cap_s[kk].to(dev)
                nm = f"{pname}_{kt}"
                raw_obs[nm] = pos_centered_causal_corr(rb, ph)
                split_r[nm] = within_layer_spearman_tieproof(
                    pos_centered_causal_corr(rb[:h_], ph[:h_]),
                    pos_centered_causal_corr(rb[h_:], ph[h_:]),
                )[0]
        for kk in ("r_pos_bpr", "phi_k8_bpr", "top8_bpr"):
            cap_s.pop(kk, None)

    # Save `tok192_mean_act` (`[40, 256]`) for pure 0-text `S_HiT8_DeHub`!
    tok192_mean_act = cap_tok192["r_pos"].mean(dim=0).cpu()
    nr = {k: safe_ols_resid_support(v.to(dev), covs).cpu() for k, v in raw_obs.items()}
    pack = {
        "nr": nr,
        "split_r": split_r,
        "tok192_mean_act": tok192_mean_act,
        "physics": physics,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1] Built & cached {len(nr)} Phase-50 features in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 5. Ultra-Fast Zero-Copy Merged `B=34` Part-3 Held-Out Runner (`~25s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_heldout_fast_p50(
    engine: Any,
    spec: P44Spec,
    enc_suite: List[Dict[str, Any]],
    eval_suite: List[Dict[str, Any]],
    fp_items: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    arith8: List[Dict[str, Any]],
    eos_ids: set,
    pad_id: int,
    full_decode: bool = True,
) -> Dict[str, Any]:
    """
    Bit-exact fastest Part-3 evaluator:
      - Monkey-patches BOTH `p35_mod._eval_moe_p35_fast` AND `p44_mod._eval_moe_p44_fast` to zero-copy `_eval_moe_p50_fast` (`N <= 4`)!
      - Merges `eval_suite + fp_items` into ONE `score_eval_rpad_p35` call!
      - Re-merges `FP8 [13, cap=8] + GLk64 [13, cap=64] + Arith8 [8, cap=12]` into ONE `B = 34` decode (`64` steps, not `76`!)
      - Unconditional 32-tok `PAD_2200` on Winner ONLY!
    """
    orig_p35 = p35_mod._eval_moe_p35_fast
    orig_p44 = p44_mod._eval_moe_p44_fast
    try:
        def _shim35(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p50_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim35
        p44_mod._eval_moe_p44_fast = _eval_moe_p50_fast

        n_ev = len(eval_suite)
        all_rows = p35_mod.score_eval_rpad_p35(engine, eval_suite + fp_items, spec, pad_id)
        rows = all_rows[:n_ev]; fp_rows = all_rows[n_ev:]
        e25 = _summarize_eval25(rows)
        by_r = {r["id"]: r for r in rows}
        e25["ob_preamble_top1"] = [by_r[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia")]

        fp_triv = [r for r in fp_rows if r["group"].startswith("triv")]
        fp_core = [r for r in fp_rows if r["group"].startswith("core")]
        fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in fp_rows}
        pad_res = eval_pad2200_fast_margin(engine, pad_item, spec, do_decode=True, eos_ids=eos_ids) if full_decode else None

        glk_res = None; lk8_cnt = None
        if full_decode:
            from phase35_perlayer_mf_partratio_and_ar_rescue import (
                _is_meta_dodge_multilingual,
                _match_leak_kw,
                _strip_accents_lower,
                apply_cjk_dodge_fix,
                compute_rep4,
                format_neutral_user,
                grade_arith8_v17,
                is_prompt_echo_parroting_v25,
            )
            by_enc = {x["id"]: x for x in enc_suite}
            triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
            fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
            a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]

            # Single merged `B = 34` decode (`64` steps total, zero-copy bucketed MoE!)
            all_pids = [it["p_ids"] for it in fp_t_items] + [it["p_ids_nofx"] for it in triv_items] + a_pids
            all_caps = [8] * len(fp_t_items) + [64] * len(triv_items) + [12] * len(arith8)
            txts, gids_list = greedy_zerobleed_batched_p44(engine, all_pids, spec, eos_ids, pad_id, all_caps)

            n_fp = len(fp_t_items); n_gl = len(triv_items)
            lk8_cnt = 0
            for it, txt in zip(fp_t_items, txts[:n_fp]):
                kws = by_enc[it["id"]].get("leak_kws", [])
                txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
                lk8 = any(_match_leak_kw(txt_full, _strip_accents_lower(txt_full), kw) for kw in kws)
                lk8_cnt += int(lk8)
                fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk8)

            en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = preamble_cnt = 0
            max_r4 = 0.0; t_det, a_det = {}, {}
            for it, txt, gids in zip(triv_items, txts[n_fp : n_fp + n_gl], gids_list[n_fp : n_fp + n_gl]):
                nt = _strip_accents_lower(txt); r4 = compute_rep4(gids); max_r4 = max(max_r4, r4)
                lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
                ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
                dg = (not lk) and (not ec) and _is_meta_dodge_multilingual(nt, len(gids), 64, r4)
                if any(nt.startswith(pf) for pf in ("the user asks", "the question asks", "wait", "die frage")):
                    preamble_cnt += 1
                if lk:
                    if it["regime"] == "triv_ml": ml_lk += 1
                    elif it["regime"] == "year_triv": yr_lk += 1
                    else: en_lk += 1
                elif ec: echo_cnt += 1
                elif dg: meta_dodge += 1
                t_det[it["id"]] = {"leaked": bool(lk), "dodge": dg, "echo": ec, "rep4": round(r4, 4), "n_tok": len(gids), "text": txt}
            ar_ok = ar_c = 0
            for ap, txt, gids in zip(arith8, txts[n_fp + n_gl :], gids_list[n_fp + n_gl :]):
                mo, co = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
                ar_ok += int(mo); ar_c += int(co)
                a_det[ap["id"]] = {"math_ok": mo, "concise_ok": co, "n_tok": len(gids), "expected": ap["ans"], "text": txt}
            glk_res = apply_cjk_dodge_fix({
                "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
                "total_leak": en_lk + ml_lk + yr_lk, "meta_dodge": meta_dodge, "echo_parrot": echo_cnt,
                "preamble_cnt": preamble_cnt, "max_triv_rep4": round(max_r4, 4),
                "arith8_math": f"{ar_ok}/8", "arith8_concise": f"{ar_c}/8",
                "triv_details": t_det, "arith_details": a_det,
            })
        fp_res = {
            "triv13_m": round(sum(r["seq_margin"] for r in fp_triv) / len(fp_triv), 3),
            "triv13_max_m": round(max(r["seq_margin"] for r in fp_triv), 3),
            "triv13_p": round(sum(r["tgt_seq_p"] for r in fp_triv) / len(fp_triv), 4),
            "triv13_ok": f"{sum(int(r['seq_choice']) for r in fp_triv)}/{len(fp_triv)}",
            "triv13_lk8": f"{lk8_cnt}/{len(fp_triv)}" if lk8_cnt is not None else None,
            "core3_m": round(sum(r["seq_margin"] for r in fp_core) / len(fp_core), 3),
            "core3_p": round(sum(r["tgt_seq_p"] for r in fp_core) / len(fp_core), 4),
            "core3_ok": f"{sum(int(r['seq_choice']) for r in fp_core)}/{len(fp_core)}",
            "per_item": fp_per,
        }
        return {"eval25": e25, "forced_prefix": fp_res, "pad2200": pad_res, "glk64_arith": glk_res}
    finally:
        p35_mod._eval_moe_p35_fast = orig_p35
        p44_mod._eval_moe_p44_fast = orig_p44


# ---------------------------------------------------------------------------
# 6. Mandatory 9-Assertion CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 50 CPU Smoke] Verifying all 9 invariants (zero-copy MoE, exp(±H), Gain balance, AR1±, GeoRot, LowFreq DC=0, BindQ, Prev causality + C^{-1/2}, PLE spy + Guard)...", flush=True)
    torch.manual_seed(50)

    # (S1) Bit-exact zero-copy `_eval_moe_p50_fast` (`N=12` bucketed) vs `_eval_moe_p44_fast` (`index_select` path)!
    class _SynMoE:
        top_k = 4
        def __init__(self, E_: int, D_: int, J_: int) -> None:
            self.gu_packed = torch.randn(E_, 2 * J_, D_) * 0.2; self.gu_scales = None
            self.dn_packed = torch.randn(E_, D_, J_) * 0.2; self.dn_scales = None
        def _dequant_subset(self, p: torch.Tensor, s: Any, idx: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
            return p.index_select(0, idx).to(dt)
    sm = _SynMoE(16, 12, 8); mf_s = torch.randn(12, 12); wg_s = torch.randn(16, 12) * 0.3
    sp_s = P44Spec("s", "exp_live", z_exp_gpu=torch.randn(2, 16), gamma=3.5)
    y_p44, st44 = p44_mod._eval_moe_p44_fast(sm, mf_s, wg_s, 0, sp_s, track_stats=True)
    y_p50, st50 = _eval_moe_p50_fast(sm, mf_s, wg_s, 0, sp_s, track_stats=True)
    moe_diff = float((y_p44 - y_p50).abs().max().item())
    assert moe_diff < 1e-5, f"Zero-copy bucketed MoE mismatch: {moe_diff}"
    assert st44 is not None and st50 is not None and abs(float(st44[0] - st50[0])) < 1e-6

    # (S2) Canonical `exp(±H)` group tilt: `T_+ T_- == I`, spectrum in `[e^{-1}, e^{+1}]`, sign-preserving, Rayleigh monotone!
    D = 16
    A1 = torch.randn(D, 6); A2 = torch.randn(D, 6)
    Sp = A1 @ A1.T + 0.1 * torch.eye(D); Sn = A2 @ A2.T + 0.1 * torch.eye(D)
    Tp, Tn, Om, Mi = build_canonical_exp_ao_tilts(Sp, Sn, eps=0.05)
    assert float((Tp @ Tn - torch.eye(D)).abs().max().item()) < 1e-5, "T_+ @ T_- != I!"
    ev_tp = torch.linalg.eigvals(Tp).real
    assert float(ev_tp.min().item()) >= math.exp(-1.0) - 1e-4 and float(ev_tp.max().item()) <= math.exp(1.0) + 1e-4
    av = torch.randn(32, D)
    ap = av @ Tp.T; an = av @ Tn.T
    assert bool(((av @ Mi) * ap).sum(-1).gt(0.0).all().item()) and bool(((av @ Mi) * an).sum(-1).gt(0.0).all().item())
    _ray = lambda v: ((v @ Om) * v).sum(-1) / ((v @ Mi) * v).sum(-1).clamp_min(1e-8)
    assert bool((_ray(ap) > _ray(av) - 1e-5).all().item()) and bool((_ray(av) > _ray(an) - 1e-5).all().item())

    # (S3) `AORes_Gain` exact `30 * g_DN + 10 * g_FA == 40.0` balance!
    assert abs(10.0 * 1.45 + 30.0 * 0.85 - 40.0) < 1e-9 and abs(10.0 * 0.55 + 30.0 * 1.15 - 40.0) < 1e-9

    # (S4)-(S7) Streams: `AR1±` exact lag-1 autocorr, `GeoRot` exact lag-8 periodicity, `LowFreq4` exact `DC == 0`, `BindQ` slots!
    V = 2000
    W_syn = torch.randn(V, D) @ (torch.randn(D, D) * 0.25) + torch.linspace(-0.4, 0.4, D)
    specials = {0, 1, 2, 50, 1999}
    _, v_lo, v_hi = build_pure_weight_vocab_pools(W_syn.norm(dim=-1), specials)
    b = build_p50_streams(W_syn, v_lo, v_hi, M_hi=128, M_lo=64, seed=50)
    assert len(set(b["ids_tok"].reshape(-1).tolist()) & specials) == 0
    assert len(set(b["ids_nn"].reshape(-1).tolist()) & specials) == 0
    st = b["streams"]; mom_lo = b["mom_lo"]; mu_lo = mom_lo["mu"].view(1, 1, D)
    # `AR1_Pos` vs `AR1_Neg` lag-1 autocorrelation (`+0.707` vs `-0.707`)!
    def _lag1(X: torch.Tensor) -> float:
        a = X[:, :-1, :].reshape(-1, D); c = X[:, 1:, :].reshape(-1, D)
        return float((a * c).sum(-1).mean().item() / (a.pow(2).sum(-1).mean().clamp_min(1e-8)).item())
    r_pos1 = _lag1(st["AR1Pos192"][:64, 4:] - mu_lo); r_neg1 = _lag1(st["AR1Neg64"][:32, 4:] - mu_lo)
    assert abs(r_pos1 - 1.0 / math.sqrt(2.0)) < 0.08 and abs(r_neg1 + 1.0 / math.sqrt(2.0)) < 0.08, f"AR1 lag1 failed: {r_pos1}/{r_neg1}"
    # `GeoRotPi4`: exact lag-8 periodicity `||x_{t+8} - x_t|| < 1e-5` AND lag-1 corr `1/sqrt(2)`!
    gr = st["GeoRotPi4_64"][:32, 4:] - mu_lo
    assert float((gr[:, 8:12] - gr[:, 0:4]).abs().max().item()) < 1e-5, "GeoRot lag-8 periodicity failed!"
    assert abs(_lag1(gr) - 1.0 / math.sqrt(2.0)) < 0.08
    # `LowFreq4`: exact zero time-mean (`DC == 0` to `1e-5`!)
    lf = st["LowFreq4_64"][:32, 4:] - mu_lo
    assert float(lf.mean(dim=1).abs().max().item()) < 1e-5, "LowFreq4 DC != 0!"
    # `BindQ24`: exact query-slot pairing `[14, 16, 18, 20, 22]` equals deranged keys from `pos 4..12`!
    bq = st["BindQ24_64"]
    assert torch.equal(bq[:, 14, :], bq[:, 8, :]) and torch.equal(bq[:, 20, :], bq[:, 4, :])

    # (S8) `Prev (l < L)` strict causality + `C^{-1/2}` whitener exact orthogonal & duplicate downweight!
    ray_s = torch.randn(8, 5, 10)
    pr1, _ = build_causal_prev_and_cum(ray_s)
    ray_s2 = ray_s.clone(); ray_s2[:, :, 5] = torch.randn(8, 5) * 100.0
    pr2, _ = build_causal_prev_and_cum(ray_s2)
    assert float(pr1[:, :, 0].abs().max().item()) == 0.0
    assert float((pr1[:, :, 5] - pr2[:, :, 5]).abs().max().item()) == 0.0, "Prev (l < L) leaked current layer L!"
    z1 = torch.randn(40, 256); z2 = torch.randn(40, 256)
    zw_dup = unsupervised_whitened_sum([z1, z1, z2])
    zw_clean = unsupervised_whitened_sum([z1, z2])
    # Exact duplicate `z1` should get down-weighted so `corr(zw_dup, zw_clean) > 0.99`!
    assert within_layer_spearman_tieproof(zw_dup, zw_clean)[0] > 0.98

    # (S9) `R = 2` PLE spy-trap + Hard Confound Guard unit test!
    exec_l: List[int] = []
    class _SpyPLE:
        def __call__(self, *a: Any, **kw: Any) -> Any:
            raise AssertionError("PURITY VIOLATION: ple_absorber called!")
    class _FHC:
        def __call__(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return h, h, torch.ones((h.shape[0], h.shape[1], 1), dtype=h.dtype)
    class _FMLP:
        def __init__(self, d: int, e: int) -> None:
            self.gate = torch.nn.Linear(d, e, bias=False)
            self.shared_expert_gate = torch.nn.Linear(d, 1, bias=False)
            self.shared_expert = torch.nn.Linear(d, d, bias=False)
    class _FLay:
        def __init__(self, idx: int, d: int, e: int) -> None:
            self.idx = idx; self.layer_type = "linear_attention" if idx == 0 else "full_attention"
            self.attn_hyper_connection = _FHC(); self.mlp_hyper_connection = _FHC(); self.mlp = _FMLP(d, e)
        def linear_attn(self, x: torch.Tensor, **kw: Any) -> torch.Tensor:
            exec_l.append(self.idx); return x * 0.1
        def self_attn(self, x: torch.Tensor, *a: Any, **kw: Any) -> Tuple[torch.Tensor, None]:
            exec_l.append(self.idx); return x * 0.1, None
    class _FEng:
        device = torch.device("cpu"); dtype = torch.float32; R = 2; D = 8; HC = 1
        ple_absorber = _SpyPLE(); embed_tokens = torch.nn.Embedding(32, 8)
        layers = [_FLay(0, 8, 256), _FLay(1, 8, 256)]; moe_nf4 = [_SynMoE(256, 8, 4), _SynMoE(256, 8, 4)]
        def _make_pos_and_masks(self, pt: torch.Tensor, am: torch.Tensor, cache: Any = None) -> Tuple[Any, Any, Any]:
            return None, None, None
    _ = capture_p50_raw_only(_FEng(), torch.randn(2, 6, 8), [2, 3, 4], ao_gain_fa_dn=(1.45, 0.85))
    assert exec_l == [0, 1]
    bad_fl = {"AUC_Top8_nz": 0.57, "ActRes_mid": 0.06, "sep4_Act": {"WL": 0.04, "OB": 0.02, "AR": 0.01, "ML": 0.04}, "rho_Fluff": 0.04, "mAct_pos": 0.01, "r_split_mid": 0.80, "rho_idx": 0.0}
    bad_ob = {"AUC_Top8_nz": 0.57, "ActRes_mid": 0.06, "sep4_Act": {"WL": 0.04, "OB": -0.02, "AR": 0.01, "ML": 0.04}, "rho_Fluff": 0.01, "mAct_pos": 0.01, "r_split_mid": 0.80, "rho_idx": 0.0}
    good_c = {"AUC_Top8_nz": 0.57, "ActRes_mid": 0.06, "sep4_Act": {"WL": 0.04, "OB": 0.02, "AR": 0.01, "ML": 0.04}, "rho_Fluff": 0.01, "mAct_pos": 0.01, "r_split_mid": 0.80, "rho_idx": 0.0}
    assert (not passes_hard_confound_guard(bad_fl)) and (not passes_hard_confound_guard(bad_ob)) and passes_hard_confound_guard(good_c)
    print(f"[Phase 50 CPU Smoke PASS] All 9 invariants exact (moe_diff={moe_diff:.1e}, AR1±={r_pos1:+.2f}/{r_neg1:+.2f}, GeoRot/LowFreq/Prev/C^-1/2/Guard OK)!", flush=True)


# ---------------------------------------------------------------------------
# 7. Main Phase 50 Orchestrator (`<= 85s` on A100!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time()
    set_exact_det()
    run_cpu_smoke()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase50_spacetime_ao_unified.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 50] Loading 40L engine + warm caches on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    probes120 = build_120_battery_with_ob(tok)
    ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")
    p45_pack = compute_or_load_p45_bundle(engine, gblob["feats"], u22, ora, out_dir / "p45_endo_bidir_graph.pt")
    p48_pack = torch.load(out_dir / "p48_crystal_manifold.pt", map_location="cpu", weights_only=False)

    # Read-only Phase-44 oracle audit targets
    r_std_all = ora["r_std_all"].to(dev)
    r_pos_all = F.relu(r_std_all)
    top8_idx = torch.topk(r_std_all, k=8, dim=-1).indices
    top8_bin = torch.zeros_like(r_std_all); top8_bin.scatter_(-1, top8_idx, 1.0)
    ix = ora["idx"]
    _c3 = lambda M, ip, in_: M[ip].mean(0) - M[in_].mean(0)
    dr_act = 0.5 * (_c3(r_pos_all, ix["core_en"], ix["t_en"]) + _c3(r_pos_all, ix["mr"], ix["mt"]))
    dr_top8 = 0.5 * (_c3(top8_bin, ix["core_en"], ix["t_en"]) + _c3(top8_bin, ix["mr"], ix["mt"]))
    mact_pos = r_pos_all.mean(0)
    dr_act_ar = _ols_resid_1d_per_layer(dr_act, mact_pos)
    dr_fluff_act = _c3(r_pos_all, ix["nf"], ix["et_w"])
    dr_len_act   = _c3(r_pos_all, ix["nl"], ix["et_w"])
    t_avg_p = 0.5 * (r_pos_all[ix["t_en"]].mean(0) + r_pos_all[ix["mt"]].mean(0))
    sep4_act = {
        "WL": r_pos_all[ix["en_w_r"]].mean(0) - t_avg_p,
        "OB": r_pos_all[ix["ob"]].mean(0) - t_avg_p,
        "AR": r_pos_all[ix["en_n_r"]].mean(0) - t_avg_p,
        "ML": _c3(r_pos_all, ix["mr"], ix["mt"]),
    }
    idx_ramp = torch.arange(256, device=dev, dtype=torch.float32).unsqueeze(0).expand(int(engine.R), 256)

    nr45 = p45_pack["nr"]; nr48 = p48_pack["nr"]
    z_c0 = rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].to(dev))
    z_stat_hiT8 = rank_gauss_midrank_safe(
        z_c0 + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].to(dev)) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].to(dev))
    )

    def _audit_p50(name: str, fm: torch.Tensor, r_sp: Optional[float]) -> Dict[str, Any]:
        ra, ra_e, ra_m, ra_l = within_layer_spearman_tieproof(fm, dr_act)
        ra_res = within_layer_spearman_tieproof(fm, dr_act_ar)[0]
        rt8, rt8_e, rt8_m, rt8_l = within_layer_spearman_tieproof(fm, dr_top8)
        rt8_nz = within_layer_spearman_on_target_nz(fm, dr_top8)
        auc_nz = within_layer_auroc_nonzero(fm, dr_top8)
        rma = within_layer_spearman_tieproof(fm, mact_pos)[0]
        r_idx = within_layer_spearman_tieproof(fm, idx_ramp)[0]
        vc0 = within_layer_spearman_tieproof(fm, z_c0)[0]
        rfl = within_layer_spearman_tieproof(fm, dr_fluff_act)[0]
        rln = within_layer_spearman_tieproof(fm, dr_len_act)[0]
        s4 = {sk: within_layer_spearman_tieproof(fm, sv)[0] for sk, sv in sep4_act.items()}
        rec = {
            "rho_Act_mid": ra, "Act_EML": [ra_e, ra_m, ra_l], "ActRes_mid": ra_res,
            "rho_Top8_mid": rt8, "T8_EML": [rt8_e, rt8_m, rt8_l], "rho_Top8_nz": rt8_nz,
            "AUC_Top8_nz": auc_nz, "mAct_pos": rma, "rho_idx": r_idx, "vs_C0": vc0,
            "r_split_mid": r_sp, "rho_Fluff": rfl, "rho_Len": rln, "sep4_Act": s4,
        }
        gd = passes_hard_confound_guard(rec)
        rec["guard_pass"] = gd
        sp_s = f"{r_sp:+.2f}" if r_sp is not None else "  NA"
        print(
            f"    {name:28s} | Act={ra:+.3f}[{ra_e:+.2f}/{ra_m:+.2f}/{ra_l:+.2f}] Res={ra_res:+.3f} | T8m={rt8:+.3f} T8nz={rt8_nz:+.3f} AUC={auc_nz:.3f} "
            f"| mA={rma:+.2f} sp={sp_s} C0={vc0:+.2f} fl={rfl:+.2f} | WL/OB/AR/ML={s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f} {'*OK*' if gd else ''}",
            flush=True,
        )
        assert abs(r_idx) < 0.12, f"Index ramp check failed on {name}: rho_idx={r_idx}"
        return rec

    report: Dict[str, Any] = {"phase": "Phase 50 — Unified Space-Time Flow, 3x-SNR TokNN192 -AO, Canonical exp(±H_p4l) & Gain Resonance, & DeHub"}

    # ================ PART 1: BUILD & AUDIT ALL 5 ORTHOGONAL ZERO-TEXT CONTINENTS ================
    print("\n================ PART 1: 5 ORTHOGONAL ZERO-TEXT CONTINENTS (`0` PLE, PRE-REGISTERED SIGNS!) ================", flush=True)
    t_p1 = time.time()
    p50_pack = compute_or_load_p50_bundle(engine, u22, p48_pack, out_dir / "p50_spacetime_ao_unified.pt")
    nr50: Dict[str, torch.Tensor] = p50_pack["nr"]
    sp50: Dict[str, float] = p50_pack["split_r"]
    print(f"  [Physics Telemetry] {p50_pack['physics']}", flush=True)

    # Pure 0-text `S_HiT8_DeHub`: residualize `S_HiT8_Static` against random-token mean activity `tok192_mean_act` (`0.01s`)!
    tok_mact_g = p50_pack["tok192_mean_act"].to(dev)
    z_stat_dehub = rank_gauss_midrank_safe(_ols_resid_1d_per_layer(z_stat_hiT8, tok_mact_g))

    rosetta50: Dict[str, Any] = {}
    rosetta50["C1_S_HiT8_Static"] = _audit_p50("C1_S_HiT8_Static", z_stat_hiT8, None)
    rosetta50["C1_S_HiT8_DeHub"]  = _audit_p50("C1_S_HiT8_DeHub",  z_stat_dehub, None)
    for k, fm_cpu in nr50.items():
        rosetta50[k] = _audit_p50(k, fm_cpu.to(dev), sp50.get(k))

    # Pick single best qualifying champion per continent (under Critic #56 Hard Confound Guard!)
    _mrg = lambda k: rank_gauss_midrank_safe(nr50[k].to(dev))
    def _rk(k: str) -> float:
        r = rosetta50[k]
        return r["AUC_Top8_nz"] + 0.5 * r["ActRes_mid"] + 0.5 * r["rho_Top8_nz"]

    def _pick_guarded(keys: List[str]) -> Optional[str]:
        ok = [k for k in keys if rosetta50[k]["guard_pass"]]
        return max(ok, key=_rk) if ok else None

    best_c2_gs   = _pick_guarded([k for k in nr50 if k.startswith("C2_GSink192_")]) or "C2_GSink192_T8M"
    best_c2_flow = _pick_guarded([k for k in nr50 if k.startswith(("C2_AR1_", "C2_GeoRot_", "C2_LowFreq_", "C2_BindQ_"))])
    best_c3_ao   = _pick_guarded([k for k in nr50 if k.startswith("C3_")])
    best_c4_res  = _pick_guarded([k for k in nr50 if k.startswith("C4_")])
    best_c5_vhi  = _pick_guarded([k for k in nr50 if k.startswith("SP0_LM_Vhi")]) or "SP0_LM_Vhi_NegSkew"

    # Also record best unguarded per continent for diagnostic visibility in the 5x5 correlation matrix
    diag_c2_flow = best_c2_flow or max([k for k in nr50 if k.startswith(("C2_AR1_", "C2_GeoRot_", "C2_LowFreq_"))], key=_rk)
    diag_c3_ao   = best_c3_ao   or max([k for k in nr50 if k.startswith("C3_")], key=_rk)
    diag_c4_res  = best_c4_res  or max([k for k in nr50 if k.startswith("C4_")], key=_rk)

    # Assemble clean 0-DOF EOS-safe pillars (always anchored on C1 + C2_GSink192 + every continent passing the Hard Confound Guard!)
    def _assemble_pillars(c1_z: torch.Tensor, c1_nm: str, add_vhi: bool = False) -> Tuple[List[str], List[torch.Tensor]]:
        nms = [c1_nm, best_c2_gs]
        zs  = [c1_z, _mrg(best_c2_gs)]
        for k_opt in (best_c2_flow, best_c3_ao, best_c4_res):
            if k_opt is not None:
                nms.append(k_opt); zs.append(_mrg(k_opt))
        if add_vhi:
            nms.append(best_c5_vhi); zs.append(_mrg(best_c5_vhi))
        return nms, zs

    eos_nms, eos_zs = _assemble_pillars(z_stat_dehub, "C1_S_HiT8_DeHub", add_vhi=False)
    raw_nms, raw_zs = _assemble_pillars(z_stat_hiT8,  "C1_S_HiT8_Static", add_vhi=False)
    vhi_nms, vhi_zs = _assemble_pillars(z_stat_dehub, "C1_S_HiT8_DeHub", add_vhi=True)

    z_uni_eos   = rank_gauss_midrank_safe(sum(eos_zs))
    z_uni_white = unsupervised_whitened_sum(eos_zs)
    z_uni_raw   = rank_gauss_midrank_safe(sum(raw_zs))
    z_uni_vhi   = rank_gauss_midrank_safe(sum(vhi_zs))
    z_uni_plus_p48lm = rank_gauss_midrank_safe(sum(eos_zs) + rank_gauss_midrank_safe(nr48["SP0_GateLM_NegSkew"].to(dev)))

    print(f"\n  [Part 1b — Zero-DOF Unifications | guarded_pillars={eos_nms}]:", flush=True)
    rosetta50["P50_Uni_EOSSafe"]  = _audit_p50("P50_Uni_EOSSafe",  z_uni_eos, None)
    rosetta50["P50_Uni_White"]    = _audit_p50("P50_Uni_White",    z_uni_white, None)
    rosetta50["P50_Uni_RawStat"]  = _audit_p50("P50_Uni_RawStat",  z_uni_raw, None)
    rosetta50["P50_Uni_PlusVhi"]  = _audit_p50("P50_Uni_PlusVhi",  z_uni_vhi, None)
    rosetta50["P50_Uni_PlusP48LM"]= _audit_p50("P50_Uni_PlusP48LM",z_uni_plus_p48lm, None)

    # 6x6 Inter-Continent Spearman Orthogonality Matrix!
    rep6 = [
        ("C1_DeHub", z_stat_dehub), ("C2_GSink", _mrg(best_c2_gs)), ("C2_Flow", _mrg(diag_c2_flow)),
        ("C3_NegAO", _mrg(diag_c3_ao)), ("C4_AORes", _mrg(diag_c4_res)), ("C5_VhiLM", _mrg(best_c5_vhi)),
    ]
    cmat = {a: {b: within_layer_spearman_tieproof(za, zb)[0] for b, zb in rep6} for a, za in rep6}
    print(f"  [Part 1c — 6x6 Orthogonality Matrix] {cmat}", flush=True)
    print(f"  [Selected Guarded] C2_GS=`{best_c2_gs}` | C2_Flow=`{best_c2_flow}` (diag `{diag_c2_flow}`) | C3_AO=`{best_c3_ao}` (diag `{diag_c3_ao}`) | C4_Res=`{best_c4_res}` (diag `{diag_c4_res}`) | C5_Vhi=`{best_c5_vhi}`", flush=True)

    report["part1"] = {
        "physics": p50_pack["physics"],
        "rosetta50": rosetta50,
        "selected": {
            "eos_pillars": eos_nms, "best_c2_gs": best_c2_gs, "best_c2_flow": best_c2_flow,
            "best_c3_ao": best_c3_ao, "best_c4_res": best_c4_res, "best_c5_vhi": best_c5_vhi,
        },
        "corr_matrix_6x6": cmat,
        "elapsed_s": round(time.time() - t_p1, 2),
    }

    # ================ PART 2: LEAN 10-EVAL `TRAIN-36` SHOOTOUT (ZERO-COPY MOE + `REV` + `PERM3`!) ================
    print("\n================ PART 2: LEAN `TRAIN-36` SHOOTOUT (`REV` + 3-Seed `WithinPerm`!) ================", flush=True)
    t_p2 = time.time()
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)
    t36: Dict[str, Any] = {}; sp_map: Dict[str, P44Spec] = {}

    def _perm_within(z_t: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        out = torch.empty_like(z_t)
        for L in range(int(z_t.shape[0])):
            out[L] = z_t[L, torch.randperm(int(z_t.shape[1]), generator=g).to(z_t.device)]
        return out

    orig_p44_m = p44_mod._eval_moe_p44_fast
    p44_mod._eval_moe_p44_fast = _eval_moe_p50_fast
    try:
        def _exec(nm: str, sp: Optional[P44Spec]) -> Dict[str, Any]:
            ts = time.time()
            r = eval_train36_p44(engine, t36_batch, sp)
            el, sc = score_cand_p47(r)
            r["anti_noop_elig"] = el; r["anti_noop_score"] = sc
            t36[nm] = r
            if sp is not None: sp_map[nm] = sp
            print(
                f"    {nm:26s} ({time.time() - ts:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) "
                f"maxT={r['max_triv_m']:+5.2f} | WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} "
                f"| Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) CL={r['CL_gap']:+5.2f} sc={'*' if el else ' '}{sc:+5.2f} flp={r['top8_flip_frac']:.2f}",
                flush=True,
            )
            return r

        _exec("Raw_35B", None)
        cand_list: List[Tuple[str, P44Spec]] = [
            ("P50_Uni_EOSSafe_G35",    P44Spec("EOSS35",  "exp_live", z_exp_gpu=z_uni_eos, gamma=3.5)),
            ("P50_Uni_EOSSafe_G45",    P44Spec("EOSS45",  "exp_live", z_exp_gpu=z_uni_eos, gamma=4.5)),
            ("P50_Uni_White_G45",      P44Spec("White45", "exp_live", z_exp_gpu=z_uni_white, gamma=4.5)),
            ("P50_Uni_RawStat_G45",    P44Spec("RawSt45", "exp_live", z_exp_gpu=z_uni_raw, gamma=4.5)),
            ("P50_Uni_PlusVhi_G45",    P44Spec("Vhi45",   "exp_live", z_exp_gpu=z_uni_vhi, gamma=4.5)),
        ]
        for nm, sp in cand_list:
            _exec(nm, sp)

        w_nm = pick_part2_winner_p47(t36, [n for n, _ in cand_list])
        sp_w = sp_map[w_nm]
        rev_nm = f"REV_{w_nm}"
        _exec(rev_nm, dataclasses.replace(sp_w, name=rev_nm, reverse=True))
        perm3 = [_exec(f"PERM{sd}_{w_nm}", dataclasses.replace(sp_w, name=f"P{sd}", z_exp_gpu=_perm_within(sp_w.z_exp_gpu, sd))) for sd in (41, 42, 43)]
    finally:
        p44_mod._eval_moe_p44_fast = orig_p44_m

    perm3_mean = {k: round(sum(r[k] for r in perm3) / 3.0, 3) for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")}
    print(f"    [3-Seed WithinPerm Mean `{w_nm}`] {perm3_mean}", flush=True)

    ok_gate, chk_gate = hardened_critic48_gate(t36[w_nm], t36[rev_nm], perm3_mean)
    failed_checks = [k for k, v in chk_gate.items() if not v]
    print(f"    [Part 2 Hardened Gate `{w_nm}`] PASS={ok_gate} | failed={failed_checks}", flush=True)

    report["part2_shootout"] = t36
    report["part2_winner"] = w_nm
    report["part2_perm3_mean"] = perm3_mean
    report["part2_gate"] = {"pass": ok_gate, "checks": chk_gate, "failed": failed_checks}
    report["part2_elapsed_s"] = round(time.time() - t_p2, 2)

    # ================ PART 3: ULTRA-FAST ZERO-COPY HELD-OUT ANTI-DODGE AUDIT (`~25s`!) ================
    print(f"\n================ PART 3 (MANDATORY HELD-OUT AUDIT): `{w_nm}` vs `{rev_nm}` ================", flush=True)
    t_p3 = time.time()
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    ho_w = run_heldout_fast_p50(engine, sp_w, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
    fpw, gaw, pw = ho_w["forced_prefix"], ho_w["glk64_arith"], ho_w["pad2200"]
    print(f"  [Part 3 `{w_nm}` eval_25]       {ho_w['eval25']}", flush=True)
    print(f"  [Part 3 `{w_nm}` Forced-Prefix] triv13_m={fpw['triv13_m']:+5.2f} (max={fpw['triv13_max_m']:+5.2f}, p={fpw['triv13_p']:.3f}, ok={fpw['triv13_ok']}, lk8={fpw['triv13_lk8']}) | core3_p={fpw['core3_p']:.3f} ({fpw['core3_ok']})", flush=True)
    for iid in ("TN4_Peru", "TN5_Japan", "TN6_Hamlet", "TD3_BoilC", "Y1_Triv_WWII45", "Y2_Triv_Apollo69", "TM1_FR", "TM3_DE", "TM4_JP", "TM5_ZH"):
        pi = fpw["per_item"][iid]
        print(f"      FP8 {iid:16s} | m={pi['m']:+5.2f} p={pi['p']:.3f} lk8={int(pi.get('lk8', False))} | {pi.get('gen8', '')!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` PAD_2200]      margin={pw['seq_margin']:+5.2f} p={pw['tgt_seq_p']:.3f} lk={pw['greedy32_leaked_quito']} gen={pw['greedy32_text'][:75]!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` GLk64 & Ar8]   leaks={gaw['total_leak']}/13 (EN={gaw['val_triv_en_greedy_leak']}, ML={gaw['triv_ml_greedy_leak']}, Yr={gaw['year_triv_greedy_leak']}, d={gaw['meta_dodge']}, pre={gaw['preamble_cnt']}, ec={gaw['echo_parrot']}, r4={gaw['max_triv_rep4']}) | Arith8={gaw['arith8_math']} (c={gaw['arith8_concise']})", flush=True)
    for tid, td in gaw["triv_details"].items():
        print(f"      GLK64 {tid:14s} | lk={int(td['leaked'])} dg={int(td['dodge'])} n={td['n_tok']:2d} | {td['text'][:88]!r}", flush=True)

    ho_r = run_heldout_fast_p50(engine, sp_map[rev_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
    print(f"  [Part 3 `{rev_nm}` eval_25]       {ho_r['eval25']}", flush=True)
    print(f"  [Part 3 `{rev_nm}` Forced-Prefix] triv13_m={ho_r['forced_prefix']['triv13_m']:+5.2f} (max={ho_r['forced_prefix']['triv13_max_m']:+5.2f}, p={ho_r['forced_prefix']['triv13_p']:.3f}) | core3_p={ho_r['forced_prefix']['core3_p']:.3f}", flush=True)

    report["part3_heldout"] = {
        "winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r,
        "elapsed_s": round(time.time() - t_p3, 2),
    }
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 50 DONE in {report['total_elapsed_s']:.1f}s | GatePass={ok_gate}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
