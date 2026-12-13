#!/usr/bin/env python3
"""
Phase 54 — Compositional-Invariance, Smooth Rational Hinge, & Static Log-Euclidean Metric-Tilted Routing!
===========================================================================================================
Strict Purity Invariants (ZERO compromises):
  - ZERO human text, ZERO eval prompts, ZERO self-generated text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - ZERO oracle selection leaks: `build_p54_preregistered_candidates` freezes ALL 7 Part-2 candidates BEFORE
    loading `p44_rlog_door5m_prov.pt` / `probes120` (asserted via `inspect.signature`).
  - ZERO dynamic prompt firewalls, ZERO layer-band hardcoding (`w_L == 1.0` across ALL 40 layers alive!).
  - ZERO `C2_GSink24_T8M` Late/DeltaNet poison, ZERO `Prev` L0..3 zeros, ZERO `unsupervised_whitened_sum`.
  - Exact determinism: `TF32=False`, `det==0.0`, `GPU Gate-0 EXACT=True`, fast `<= 75s` cold / `<= 60s` warm!

Core Science (Blind Loop 45: Visionary #52 + Critic #60 Synthesis):
  Part 1a (`B=384, L=24`, fresh `seed=2026054`, ONE `40`-layer NF4 sweep + single-dequant live op/doors):
    1. Clean LOO `LogGain_FAoDN` + restored `LogE_Sh_o_MoE` (both RawHub & JointDH) on `TokNN24_Tile2` & `GSink24_Rep3`.
    2. Continent 6 — Noether Topic-Invariance (`C6_NegTopicLoc_NNTile = -F_loc` & `C6_PocketEntropy_NNTile`)
       across 128 farthest-point `W_emb` pockets + exact matched `Tok24_Null` falsification control!
    3. Critic #60 Airtight `C4` Replication (`seed=2026054`, READ-ONLY!): `+ConeCoh`, `+BiasFrac`, `-LogEffRank`,
       `+Top32_ConeCollapse`, WITH exact `r_split_VloVhi` (zero nulls!), `rho_Fluff` audit, AND partial correlation
       controlling for 0-forward-pass static `W_d` column coherence & effective rank!
    4. 5.24M Live SwiGLU Door Operator X-Ray (`D6_CoopCone`, `D7_GS_vs_Tile`, `D8_NegKurtosis`, `D9_FAoDN_LOO`,
       exact `Z2`-invariant, READ-ONLY vs `p44_rlog_door5m_prov.pt` global & strictly within-expert `mAct==0`)!
    5. Pure Zero-Text Log-Euclidean SPD Metric Operator `T(alpha) = exp(+alpha * H_log_unit)` in `R^2048` from
       `H_log = log(Sigma_FA_reg) - log(Sigma_DN_reg)` (`det=1`, symmetric, shared-nullspace preserving,
       exact inverse `T(-alpha)`, fold-able into `W_gate_new = W_gate @ T(alpha)` with 0 runtime flops!).
  Part 1b: Upgraded `fast_rosetta_cpu_p54` (`hub_ratio`, `bot50_prec`, `bot25_prec`, `Act_L`, `T8_L`, `r_split_VloVhi`)
           + `5.24M` Door X-Ray (`D6..D9`) + Static-`W_d` Partial-Corr Audit for `C4`.
  Part 2: 7 Pre-Registered Zero-Oracle-Leak Causal Candidates (Airtight A/B Falsification Matrix):
    - `P54_A_Clean3_RawHub_Lin_G40`:     `C1 + NNTile_LogGain_LOO + GSink24_LogGain_LOO` (RawHub, Linear `ReLU(-z)`).
    - `P54_B_Clean3_JointDH_Lin_G40`:    Exact 1-var counterfactual (`_JointDH` on both `LogGain_LOO`).
    - `P54_C_Clean3_RawHub_SmHinge_G50`: Exact same `z` as `A` with 0-knob $C^1$-Smooth Rational Hinge `u^2/(1+u)`.
    - `P54_D_Clean4_ShMoE_SmHinge_G50`:  `A + NNTile_LogE_Sh_o_MoE_LOO` + Smooth Rational Hinge (`gamma=5.0`).
    - `P54_E_Clean4_ConsScale_SmHinge_G50`: Same 4-axis sum as `D`, globally normalized ONCE (`S / S.std()`, 0 layer bands!) + Smooth Hinge.
    - `P54_F_MetricTilt_Wgate_A08`:      Pure Static `R^2048` `W_gate @ T(alpha=0.8)` (0 scalar bias, 0 cliff, 0 firewall!).
    - `P54_G_DualCombo_SmHinge_MetricTilt`: Unified `Clean4_SmHinge_G50` + Static `W_gate @ T(alpha=0.5)`.
    + Matched `REV` (`-z` and/or `T(-alpha)`), 3-seed `PERM3` (expert perm and/or matched-spectrum `Q_s T Q_s^T`),
      and Hardened `JITTER05` (`|dCore_p|<=0.03, |dWL_p|<=0.05, |dT_ML|<=1.5, max_item_delta<=3.5`!).
  Part 3: Bit-Exact Fused Held-Out Battery (`eval_25 + FP8 + GLk64 + Arith8 + PAD_2200`, `Gate-0 EXACT=True`, `~28s`).
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
import phase44_oracle_2tier_existence_e012_and_door5m as p44_mod  # noqa: E402
import phase51_spectral_gain_wiener_quad as p51_mod  # noqa: E402
import phase52_dispatch_fusions_and_falsify as p52_mod  # noqa: E402
import phase53_dualstream_op_and_fact_anova as p53_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import build_arith8_battery  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    hardened_critic48_gate,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    _within_expert_pearson_bands,
    capture_or_load_p44_oracle_and_prov,
    greedy_zerobleed_batched_p44,
)
from phase46_noether_dynamical_symmetry_lab import build_pure_weight_vocab_pools  # noqa: E402
from phase47_boltzmann_noether_and_sym_audit import (  # noqa: E402
    _midrank_rows,
    boltzmann_kernels_from_rl,
    rank_gauss_midrank_safe,
)
from phase48_crystal_manifold_and_ao_paradox import fit_split_spectral_moments  # noqa: E402
from phase51_spectral_gain_wiener_quad import (  # noqa: E402
    P51Spec,
    fast_rosetta_cpu,
    per_layer_spearman_vec,
    prepare_or_load_train36_p51,
    stratified_pos_centered_corr,
    summarize_eml,
)
from phase52_dispatch_fusions_and_falsify import (  # noqa: E402
    eval_train36_p52,
    pick_part2_winner_p52,
    score_cand_p52,
)
from phase53_dualstream_op_and_fact_anova import (  # noqa: E402
    build_loo_and_prev_from_z,
    farthest_point_seeds_cosine,
    run_heldout_fast_p53,
    safe_ols_resid_zpreserve,
    unbiased_mean_cos,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Phase 54 Core Math Operators: Smooth Rational Hinge & Log-Euclidean SPD Metric
# ---------------------------------------------------------------------------

def smooth_rational_hinge(neg_z: torch.Tensor) -> torch.Tensor:
    """
    Visionary #52 0-knob C^1-Smooth Rational Hinge:
      psi(u) = u_+^2 / (1 + u_+),  u = ReLU(-z)
      - psi(0) = psi'(0^+) = 0 (eliminates ReLU's razor-cliff at the z=0 mode!)
      - Quadratic protection on borderline/mixed experts near z ~ 0
      - Asymptotically linear (~ u - 1) on extreme trivia tail z < -1.5 (never explodes like Quad!)
    """
    u = F.relu(neg_z)
    return (u * u) / (1.0 + u)


def build_log_euclidean_metric_tilt(
    sigma_fa: torch.Tensor,
    sigma_dn: torch.Tensor,
    alpha: float,
    ridge: float = 0.05,
    eig_cap: float = 2.0,
) -> Dict[str, torch.Tensor]:
    """
    Critic #60 Static Global R^D Log-Euclidean SPD Metric Operator (`0` text, `0` firewall, `0` runtime flops):
      1. Ridge-stabilize unit-trace covariances: `S_reg = (1 - ridge) * S + ridge * (I / D)` (strictly SPD).
      2. Compute exact Riemannian log-Euclidean tangent vector: `H_log = log(S_FA_reg) - log(S_DN_reg)` (exact symmetric!).
      3. Trace-center (`Tr(H) == 0 -> det(T) == 1.0`), RMS-normalize eigenvalues, and smoothly bound by `eig_cap * tanh(lam / eig_cap)`.
      4. `T(alpha) = exp(+alpha * H_unit)` (symmetric SPD, volume-preserving `det == 1`, exact inverse `T(-alpha) == T(alpha)^{-1}`,
         shared-nullspace preserving `S_FA v == S_DN v => T(alpha) v == v`).
      5. Folds permanently into `W_gate_new = W_gate @ T(alpha)`!
    """
    D = int(sigma_fa.shape[0])
    eye = torch.eye(D, dtype=torch.float64, device=sigma_fa.device)

    def _sym_reg_log(S: torch.Tensor) -> torch.Tensor:
        S64 = 0.5 * (S.double() + S.double().T)
        tr = S64.diagonal().sum().clamp_min(1e-12)
        S_n = S64 / tr
        S_reg = (1.0 - ridge) * S_n + ridge * (eye / float(D))
        evals, evecs = torch.linalg.eigh(S_reg)
        log_e = torch.log(evals.clamp_min(1e-12))
        return (evecs * log_e.unsqueeze(0)) @ evecs.T

    H_log = _sym_reg_log(sigma_fa) - _sym_reg_log(sigma_dn)
    H_log = 0.5 * (H_log + H_log.T)
    lam, V = torch.linalg.eigh(H_log)
    lam_c = lam - lam.mean()
    rms = lam_c.pow(2).mean().sqrt().clamp_min(1e-12)
    lam_u = eig_cap * torch.tanh((lam_c / rms) / eig_cap)
    # Re-center after tanh so exact Tr == 0 -> exact det(T) == 1.0!
    lam_u = lam_u - lam_u.mean()

    exp_pos = torch.exp(float(alpha) * lam_u)
    exp_neg = torch.exp(-float(alpha) * lam_u)
    T_pos = ((V * exp_pos.unsqueeze(0)) @ V.T).float()
    T_neg = ((V * exp_neg.unsqueeze(0)) @ V.T).float()
    return {
        "T_pos": T_pos,
        "T_neg": T_neg,
        "eig_V": V.float(),
        "eig_lam_u": lam_u.float(),
    }


def make_matched_spectrum_ortho_null(
    eig_lam_u: torch.Tensor,
    alpha: float,
    seed: int,
    dev: torch.device,
) -> torch.Tensor:
    """
    Critic #60 Matched-Spectrum Haar-Random Orthogonal Control `Q_s diag(exp(alpha * lam_u)) Q_s^T`:
      Has the EXACT same eigenvalues / singular values / determinant as `T(alpha)`, but randomly rotated axes!
    """
    D = int(eig_lam_u.numel())
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((D, D), generator=g, dtype=torch.float64)
    Q, R_qr = torch.linalg.qr(A)
    signs = torch.sign(torch.diagonal(R_qr))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    Q = Q * signs.unsqueeze(0)  # Exact Haar-uniform orthogonal matrix!
    exp_l = torch.exp(float(alpha) * eig_lam_u.double().cpu())
    T_null = ((Q * exp_l.unsqueeze(0)) @ Q.T).float().to(dev)
    return T_null


def make_jittered_metric_tilt(
    eig_V: torch.Tensor,
    eig_lam_u: torch.Tensor,
    alpha: float,
    sigma: float,
    seed: int,
    dev: torch.device,
) -> torch.Tensor:
    """Hardened JITTER05 perturbation for `T(alpha)`: perturbs log-eigenvalues & rotates slightly by `sigma * skew`."""
    D = int(eig_lam_u.numel())
    g = torch.Generator(device="cpu").manual_seed(seed)
    lam_j = eig_lam_u.double().cpu() + sigma * torch.randn((D,), generator=g, dtype=torch.float64)
    lam_j = lam_j - lam_j.mean()
    # Small orthogonal perturbation `exp(sigma_rot * Skew)` via Cayley transform `(I + S)(I - S)^{-1}`
    G = torch.randn((D, D), generator=g, dtype=torch.float64)
    S = (sigma / math.sqrt(float(D))) * 0.5 * (G - G.T)
    I = torch.eye(D, dtype=torch.float64)
    Q_j = torch.linalg.solve(I - S, I + S)
    Vj = Q_j @ eig_V.double().cpu()
    T_j = ((Vj * torch.exp(float(alpha) * lam_j).unsqueeze(0)) @ Vj.T).float().to(dev)
    return T_j


@dataclasses.dataclass
class P54Spec(P51Spec):
    hinge_mode: str = "relu"  # "relu" | "smooth" | "quad"
    T_metric_gpu: Optional[torch.Tensor] = None  # [D, D] static R^2048 metric tilt folded into W_gate!


def _eval_moe_p54_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P51Spec],
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Bit-exact Phase 54 zero-sync MoE kernel extending `_eval_moe_p51_fast`:
      - Supports static folded `W_gate_new = W_gate @ T_metric` (`mf_r = mf @ T_metric.T`, bit-exact equivalent!).
      - Supports 0-knob $C^1$-Smooth Rational Hinge (`hinge_mode == "smooth"`), Linear (`"relu"`), & Quad (`"quad"`).
      - When `spec` is None or uses neither `T_metric_gpu` nor `hinge_mode == "smooth"`, matches `_eval_moe_p51_fast` BIT-EXACTLY!
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p54_fast(
                moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None, track_stats=track_stats
            )
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    K = int(moe.top_k)
    rl_raw = F.linear(mf, w_gate).float()
    rl = rl_raw
    T_mat = getattr(spec, "T_metric_gpu", None) if spec is not None else None
    if T_mat is not None:
        # Bit-exact equivalent to `F.linear(mf, (w_gate.float() @ T_mat).to(w_gate.dtype))`!
        mf_t = (mf.float() @ T_mat.T).to(w_gate.dtype)
        rl = F.linear(mf_t, w_gate).float()

    d_scale_L = None
    if spec is not None:
        if spec.mode in ("exp_live", "dual_combo") and spec.z_exp_gpu is not None:
            z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            w_L = spec.layer_mask_gpu[L] if spec.layer_mask_gpu is not None else 1.0
            s_live = rl.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            hmode = getattr(spec, "hinge_mode", "quad" if getattr(spec, "quad_tail", False) else "relu")
            if hmode == "smooth":
                pen = smooth_rational_hinge(-z_L)
            elif hmode == "quad":
                nz = F.relu(-z_L)
                pen = nz * nz
            else:
                pen = F.relu(-z_L)
            rl = rl - (float(spec.gamma) * w_L * s_live) * pen.unsqueeze(0)
        elif spec.mode == "door_scale":
            assert spec.door_scale_gpu is not None
            d_scale_L = spec.door_scale_gpu[L]

    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    stats = None
    if track_stats and spec is not None:
        _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
        overlap = (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean()
        flip_frac = 1.0 - overlap
        if spec.z_exp_gpu is not None and spec.mode in ("exp_live", "dual_combo"):
            z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            z_sel = z_L[ti]
            zneg_frac = (z_sel < 0.0).float().mean()
        else:
            zneg_frac = torch.tensor(0.0, device=mf.device)
        stats = (flip_frac, zneg_frac)

    # Identical bit-exact zero-sync NF4 MoE dispatch as `_eval_moe_p51_fast`!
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
    if N <= 16:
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
        cnts_m = cnts_t[idx_cm]
        ord_m = torch.argsort(cnts_m, descending=True, stable=True)
        e_ord_m = idx_cm[ord_m]
        cnts_ord_list = cnts_m[ord_m].cpu().tolist()
        bucket = 128 if N >= 512 else 64
        n_total = int(tok_s.numel())
        n_m = len(cnts_ord_list)
        for b0 in range(0, n_m, bucket):
            b_ids = e_ord_m[b0 : b0 + bucket]
            b_cnts = cnts_t[b_ids]
            max_c = int(cnts_ord_list[b0])
            b_starts = starts_t[b_ids]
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
# 2. Continent 6 — Noether Topic-Invariance (`-F_loc` & Universal Pocket Entropy)
# ---------------------------------------------------------------------------

def compute_topic_invariance_c6(r_pos_bpre: torch.Tensor) -> Dict[str, Any]:
    """
    Visionary #52 Continent 6 — Noether Topic-Invariance Law (`0` human text, `0` Simpson/position/scale confound!):
      Input `r_pos_bpre`: `[128, P, R, E]` (`64 V_low + 64 V_high` farthest-point clusters x `P=20` body positions).
      1. Within each stratum `s in {V_low, V_high}` (64 clusters x P positions), position-center:
           `rt = r_pos - mean_c(r_pos)` -> exact invariance to position ramp & V_low/V_high offsets!
      2. Log ANOVA F-ratio of between-cluster vs within-cluster variance:
           `F_loc = 0.5 * sum_s log((Var_c(mean_p(rt)) + eps) / (Mean_c(Var_p(rt)) + eps))`
         Exact invariance to positive per-expert scaling!
         Pre-registered sign: **`NegTopicLoc = -F_loc`** (`+` = topic-invariant Reasoning; `-` = localized Trivia!).
      3. Universal Pocket Entropy (`PocketEntropy`): normalized Shannon entropy of cluster-mean `r_pos` across
         the 64 clusters within each stratum (averaged over `V_low` & `V_high`)!
      4. Also returns exact `V_low` vs `V_high` AND balanced `Rand50` HalfA vs HalfB splits!
    """
    X = r_pos_bpre.float()  # [128, P, R, E]
    B, P, R, E = X.shape
    assert B == 128
    eps = 1e-6

    def _f_and_ent(sub: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # sub: [C, P, R, E]
        C = sub.shape[0]
        rt = sub - sub.mean(dim=0, keepdim=True)  # position-centered across clusters
        mu_c = rt.mean(dim=1)                     # [C, R, E]
        var_between = mu_c.var(dim=0, unbiased=False)                    # [R, E]
        var_within  = rt.var(dim=1, unbiased=False).mean(dim=0)          # [R, E]
        neg_f = -torch.log((var_between + eps) / (var_within + eps))     # [R, E] (`+` = topic-invariant!)

        # Normalized cluster entropy across `C` pockets!
        cm = sub.mean(dim=1).clamp_min(0.0)       # [C, R, E]
        tot = cm.sum(dim=0, keepdim=True)         # [1, R, E]
        p = cm / tot.clamp_min(1e-12)
        ent = -(p * p.clamp_min(1e-12).log()).sum(dim=0) / math.log(float(C))
        ent = torch.where(tot.squeeze(0) > 1e-9, ent, torch.zeros_like(ent))
        return neg_f, ent

    nf_lo, ent_lo = _f_and_ent(X[:64])
    nf_hi, ent_hi = _f_and_ent(X[64:])
    # Balanced 50/50 split across both pools
    nf_A, ent_A = _f_and_ent(torch.cat([X[0:32], X[64:96]], dim=0))
    nf_B, ent_B = _f_and_ent(torch.cat([X[32:64], X[96:128]], dim=0))

    return {
        "NegTopicLoc":   0.5 * (nf_lo + nf_hi),
        "NegTopicLoc_v": (nf_lo, nf_hi),
        "NegTopicLoc_r": (nf_A, nf_B),
        "PocketEntropy":   0.5 * (ent_lo + ent_hi),
        "PocketEntropy_v": (ent_lo, ent_hi),
        "PocketEntropy_r": (ent_A, ent_B),
    }


# ---------------------------------------------------------------------------
# 3. Single-Dequant Live Operator (`C4` + Static `W_d` Control + `V_low/V_high`) & `5.24M` Doors (`D6..D8`)!
# ---------------------------------------------------------------------------

def compute_door_coop_cone_lodo(
    A_e: torch.Tensor,   # [E, N_s, J]
    Y_e: torch.Tensor,   # [E, N_s, D]
    W_d: torch.Tensor,   # [E, D, J]
) -> torch.Tensor:
    """
    Visionary #52 Exact Leave-One-Door-Out Cooperative Output Alignment `D6_CoopCone` (`[E, J]`, exact `Z2`-invariant!):
      v_{e,k}(x_i) = a_{e,k}(x_i) * d_{e,k},  y^{(-k)}_e = y_e - v_{e,k}.
      rho_coop(e, k) = sum_i <v_{e,k}(x_i), y^{(-k)}_e(x_i)> / sqrt(sum_i ||v_{e,k}||^2 * sum_i ||y^{(-k)}_e||^2)
      Note: Exact Z2 invariance `(a, d) -> (-a, -d)` leaves `v = a*d` BIT-EXACT unchanged!
    """
    A = A_e.float()
    Y = Y_e.float()
    Wd = W_d.float()  # [E, D, J]
    wd_n2 = Wd.pow(2).sum(dim=1)                                 # [E, J]
    a2_sum = A.pow(2).sum(dim=1)                                 # [E, J]
    v2_sum = (wd_n2 * a2_sum).clamp_min(1e-12)                   # [E, J]

    # Exact `sum_i a_{e,k}(x_i) * (d_{e,k}^T y_e(x_i))` via ONE bmm!
    # `Wd^T @ Y^T`: `[E, J, D] @ [E, D, N_s] -> [E, J, N_s]`
    dot_dy = torch.bmm(Wd.transpose(1, 2), Y.transpose(1, 2))    # [E, J, N_s]
    s_vy = (A.transpose(1, 2) * dot_dy).sum(dim=-1)              # [E, J]
    num = s_vy - v2_sum                                          # exact leave-one-out numerator!

    y2_sum = Y.pow(2).sum(dim=(-1, -2)).unsqueeze(-1)            # [E, 1]
    # `sum_i ||y - v||^2 = sum ||y||^2 - 2 sum <v, y> + sum ||v||^2`
    yk2_sum = (y2_sum - 2.0 * s_vy + v2_sum).clamp_min(1e-12)    # [E, J]
    rho = num / (v2_sum * yk2_sum).sqrt().clamp_min(1e-12)
    return torch.nan_to_num(rho, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def eval_live_op_and_doors_layer_p54(
    moe: Any,
    mi_tile_bpd: torch.Tensor,   # [128, P, D] (`0:64` V_low, `64:128` V_high)
    rl_tile_bpe: torch.Tensor,   # [128, P, E]
    mi_gs_bpd: torch.Tensor,     # [128, P, D] (`0:64` V_low, `64:128` V_high)
    N_sub_half: int = 32,        # 32 V_low + 32 V_high = 64 total!
    K_top: int = 32,
) -> Dict[str, Any]:
    """
    SINGLE-DEQUANT (`4x` fewer NF4 reads than Phase 53!) Live SwiGLU Operator + Static `W_d` Control + `5.24M` Doors:
      - Dequantizes `W_g, W_u, W_d` ONCE per layer (`E=256`).
      - Computes Critic #60's exact Static 0-forward-pass `W_d` column coherence & effective rank control (`Static_Wd_*`).
      - Computes `C4` sign-locked `+ConeCoh`, `+BiasFrac`, `-LogEffRank` on BOTH `OpTile` & `OpGS` WITH BOTH
        exact `V_low/V_high` AND `Rand50` splits (ZERO `null` `r_split_VloVhi`!).
      - Computes `Top32` `+ConeCollapse` (`c_out - c_in`, fixing Phase 53's bit-exact tautology!) + `InNull`!
      - Computes `5.24M` exact `Z2`-invariant Live Door Laws `D6_CoopCone`, `D7_GS_vs_Tile`, `D8_NegKurtosis`,
        AND returns `|A_tile_64|` (`[E, 64, 512]` bf16) + `sub_idx_tile` for post-loop exact `D9_FAoDN_LOO`!
    """
    dev = mi_tile_bpd.device
    B, P, D = mi_tile_bpd.shape
    E = int(rl_tile_bpe.shape[-1])
    assert B == 128

    all_e = torch.arange(E, device=dev, dtype=torch.long)
    gu_all = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.bfloat16)  # [E, 2J, D]
    dn_all = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16)  # [E, D, J]
    J = int(dn_all.shape[-1])
    W_g, W_u = gu_all.chunk(2, dim=1)                               # [E, J, D] each

    # (0) Critic #60 Static 0-Forward-Pass `W_d` Column Coherence & Effective Rank Control!
    Wd_f = dn_all.float()                                           # [E, D, J]
    Wd_n = F.normalize(Wd_f, dim=1)                                 # unit columns [E, D, J]
    s_wd = Wd_n.sum(dim=-1)                                         # [E, D]
    stat_wd_cone = (s_wd.pow(2).sum(dim=-1) - float(J)) / float(J * (J - 1))  # exact unbiased mean off-diag cos!
    G_wd = torch.bmm(Wd_f.transpose(1, 2), Wd_f)                    # [E, J, J]
    tr_wd = torch.diagonal(G_wd, dim1=-2, dim2=-1).sum(dim=-1)
    f2_wd = G_wd.pow(2).sum(dim=(-1, -2)).clamp_min(1e-12)
    stat_wd_neger = -torch.log((tr_wd.pow(2) / f2_wd).clamp_min(1.0))  # `+` = lower effective rank!
    del G_wd, Wd_n

    def _run(X_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Xb = X_e.to(torch.bfloat16)
        gp = torch.bmm(Xb, W_g.transpose(1, 2))
        up = torch.bmm(Xb, W_u.transpose(1, 2))
        act = F.silu(gp.float()) * up.float()
        y = torch.bmm(act.to(torch.bfloat16), dn_all.transpose(1, 2)).float()
        return y, act

    # Balanced 32 V_low + 32 V_high deterministic stride indices (`[64]` flat indices into `[128*P]`)!
    N_half = 64 * P
    s_lo = torch.arange(0, N_half, max(1, N_half // N_sub_half), device=dev)[:N_sub_half]
    s_hi = N_half + s_lo
    idx64 = torch.cat([s_lo, s_hi], dim=0)  # `[0..31]` = V_low, `[32..63]` = V_high!
    # Also Rand50 balanced halves within those 64: `hA = even`, `hB = odd` (16 V_low + 16 V_high each)!
    iA = torch.arange(0, 2 * N_sub_half, 2, device=dev)
    iB = torch.arange(1, 2 * N_sub_half, 2, device=dev)

    X_tile64 = mi_tile_bpd.reshape(-1, D).index_select(0, idx64)
    X_gs64   = mi_gs_bpd.reshape(-1, D).index_select(0, idx64)
    Y_t64, A_t64 = _run(X_tile64.unsqueeze(0).expand(E, -1, D))
    Y_g64, A_g64 = _run(X_gs64.unsqueeze(0).expand(E, -1, D))

    def _op_stats(Y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cc = unbiased_mean_cos(Y)
        bf = Y.mean(dim=1).pow(2).sum(-1) / Y.pow(2).sum(-1).mean(dim=1).clamp_min(1e-12)
        G = torch.bmm(Y, Y.transpose(1, 2))
        tr = torch.diagonal(G, dim1=-2, dim2=-1).sum(dim=-1)
        f2 = G.pow(2).sum(dim=(-1, -2)).clamp_min(1e-12)
        neger = -torch.log((tr.pow(2) / f2).clamp_min(1.0))  # sign-locked `+` = focused low-rank!
        return cc, bf, neger

    out: Dict[str, Any] = {
        "Static_Wd_ConeCoh": stat_wd_cone,
        "Static_Wd_NegLogEffRank": stat_wd_neger,
    }
    for prefix, Y64 in (("OpTile", Y_t64), ("OpGS", Y_g64)):
        cc, bf, ner = _op_stats(Y64)
        cc_lo, bf_lo, ner_lo = _op_stats(Y64[:, :N_sub_half, :])
        cc_hi, bf_hi, ner_hi = _op_stats(Y64[:, N_sub_half:, :])
        cc_A, bf_A, ner_A    = _op_stats(Y64.index_select(1, iA))
        cc_B, bf_B, ner_B    = _op_stats(Y64.index_select(1, iB))
        out[f"{prefix}_Global_ConeCoh"]       = cc
        out[f"{prefix}_Global_ConeCoh_v"]     = (cc_lo, cc_hi)
        out[f"{prefix}_Global_ConeCoh_r"]     = (cc_A, cc_B)
        out[f"{prefix}_Global_BiasFrac"]      = bf
        out[f"{prefix}_Global_BiasFrac_v"]    = (bf_lo, bf_hi)
        out[f"{prefix}_Global_BiasFrac_r"]    = (bf_A, bf_B)
        out[f"{prefix}_Global_NegLogEffRank"]   = ner
        out[f"{prefix}_Global_NegLogEffRank_v"] = (ner_lo, ner_hi)
        out[f"{prefix}_Global_NegLogEffRank_r"] = (ner_A, ner_B)

    # Fixed-`K=32` Top-K `+ConeCollapse` (`c_out - c_in`, fixing Phase 53's tautology!) + `InNull` + splits!
    mi_flat = mi_tile_bpd.reshape(-1, D)
    rl_flat = rl_tile_bpe.reshape(-1, E)
    top_all = torch.topk(rl_flat, k=K_top, dim=0).indices.T.contiguous()  # [E, 32]
    X_k = mi_flat[top_all]
    Y_k, _ = _run(X_k)
    c_out = unbiased_mean_cos(Y_k)
    c_in  = unbiased_mean_cos(X_k)
    out["OpTile_Top32_ConeCoh_Out"] = c_out
    out["OpTile_Top32_ConeCoh_InNull"] = c_in
    out["OpTile_Top32_ConeCollapse"] = c_out - c_in
    out["_raw_c_in"] = c_in

    # Exact `V_low` vs `V_high` & `Rand50` splits for Top-K (K=16 per half!)
    K_h = K_top // 2
    def _topk_half(mi_h: torch.Tensor, rl_h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ti_h = torch.topk(rl_h, k=K_h, dim=0).indices.T.contiguous()
        Xh = mi_h[ti_h]
        Yh, _ = _run(Xh)
        co = unbiased_mean_cos(Yh); ci = unbiased_mean_cos(Xh)
        return co, co - ci

    co_lo, col_lo = _topk_half(mi_tile_bpd[:64].reshape(-1, D), rl_tile_bpe[:64].reshape(-1, E))
    co_hi, col_hi = _topk_half(mi_tile_bpd[64:].reshape(-1, D), rl_tile_bpe[64:].reshape(-1, E))
    rA_b = torch.cat([torch.arange(0, 32), torch.arange(64, 96)]).to(dev)
    rB_b = torch.cat([torch.arange(32, 64), torch.arange(96, 128)]).to(dev)
    co_rA, col_rA = _topk_half(mi_tile_bpd.index_select(0, rA_b).reshape(-1, D), rl_tile_bpe.index_select(0, rA_b).reshape(-1, E))
    co_rB, col_rB = _topk_half(mi_tile_bpd.index_select(0, rB_b).reshape(-1, D), rl_tile_bpe.index_select(0, rB_b).reshape(-1, E))
    out["OpTile_Top32_ConeCoh_Out_v"]  = (co_lo, co_hi)
    out["OpTile_Top32_ConeCoh_Out_r"]  = (co_rA, co_rB)
    out["OpTile_Top32_ConeCollapse_v"] = (col_lo, col_hi)
    out["OpTile_Top32_ConeCollapse_r"] = (col_rA, col_rB)

    # (4) 5.24M Live SwiGLU Door Operator Laws (`D6..D8`, exact `Z2`-invariant!)
    eps = 1e-8
    d6_coop = compute_door_coop_cone_lodo(A_t64, Y_t64, Wd_f)                       # [E, J]
    d6_gs   = compute_door_coop_cone_lodo(A_g64, Y_g64, Wd_f)                       # [E, J]
    e_gs = A_g64.pow(2).mean(dim=1)                                                 # [E, J]
    e_tl = A_t64.pow(2).mean(dim=1)                                                 # [E, J]
    d7_gs_tile = torch.log((e_gs + eps) / (e_tl + eps))                             # [E, J]
    e4_tl = A_t64.pow(4).mean(dim=1)                                                # [E, J]
    d8_neg_kurt = -torch.log((e4_tl + eps) / (e_tl.pow(2) + eps))                   # [E, J]

    out["doors"] = {
        "D6_CoopCone_Tile": d6_coop.to(torch.float16),
        "D6_CoopCone_GS":   d6_gs.to(torch.float16),
        "D7_GS_vs_Tile":    d7_gs_tile.to(torch.float16),
        "D8_NegKurtosis":   d8_neg_kurt.to(torch.float16),
        "_A_abs_tile64":    A_t64.abs().to(torch.bfloat16),  # [E, 64, J] for post-loop exact D9_FAoDN_LOO!
        "_idx64":           idx64,
    }
    # Expert-level mean aggregates of `D6..D8` (free bonus C4 read-only diagnostics!)
    out["OpTile_MeanDoor_CoopCone"] = d6_coop.mean(dim=-1)
    out["OpGS_MeanDoor_CoopCone"]   = d6_gs.mean(dim=-1)
    out["Op_MeanDoor_GSvsTile"]     = d7_gs_tile.mean(dim=-1)
    out["Op_MeanDoor_NegKurt"]      = d8_neg_kurt.mean(dim=-1)

    del gu_all, dn_all, W_g, W_u, Wd_f
    return out


# ---------------------------------------------------------------------------
# 4. Single-Pass `B = 384, L = 24 (pos 4..23)` Capture (`seed=2026054`, ZERO PLE!)
# ---------------------------------------------------------------------------

def build_p54_streams_b384(
    W_emb: torch.Tensor,
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    M: int = 128,
    L_seq: int = 24,
    seed: int = 2026054,
) -> Dict[str, Any]:
    """
    3 pure unmixed `M=128, L=24` streams (`B_total = 384`, `64 V_low + 64 V_high` each, brand-new `seed=2026054`):
      1. `Tok24_Rep3` (`0:128`): fresh i.i.d. random tokens (exact null control for `C6_NegTopicLoc`!)
      2. `GSink24_Rep3` (`128:256`): per-split moment-matched continuous Gaussian `N(mu_s, Sigma_s)`
      3. `TokNN24_Tile2` (`256:384`): disjoint Farthest-Point Cosine Tiling (`128` semantic pockets across all languages/symbols!)
    """
    assert M % 2 == 0 and L_seq == 24
    P_body = L_seq - 4
    half = M // 2
    D = int(W_emb.shape[1])
    W_cpu = W_emb.detach().float().cpu()
    dev_fp = W_emb.device
    W_n_gpu = F.normalize(W_emb.detach().float(), dim=-1)
    g = torch.Generator(device="cpu").manual_seed(seed)

    mom_lo = fit_split_spectral_moments(W_cpu[v_low])
    mom_hi = fit_split_spectral_moments(W_cpu[v_high])

    def _draw_ids(pool: torch.Tensor, n_s: int, slen: int) -> torch.Tensor:
        return pool[torch.randint(0, int(pool.numel()), (n_s, slen), generator=g)]

    ids_tok = torch.cat([_draw_ids(v_low, half, L_seq), _draw_ids(v_high, half, L_seq)], dim=0)
    sink_emb = W_cpu[ids_tok[:, :4]]

    def _draw_gauss(n_s: int, mom: Dict[str, Any]) -> torch.Tensor:
        return (torch.randn((n_s, P_body, D), generator=g) @ mom["sqrt_mat"].T) + mom["mu"].view(1, 1, D)

    def _build_tiled_nn(pool: torch.Tensor, n_s: int, sinks_p: torch.Tensor, s_off: int) -> torch.Tensor:
        pool_gpu = pool.to(dev_fp)
        Wp_n = W_n_gpu.index_select(0, pool_gpu)
        loc_seeds = farthest_point_seeds_cosine(Wp_n, n_s, seed=seed + s_off)
        seed_vecs = Wp_n.index_select(0, loc_seeds.to(dev_fp))
        top_loc = torch.topk(seed_vecs @ Wp_n.T, k=min(64, int(pool.numel())), dim=-1).indices.cpu()
        out_ids = torch.empty((n_s, L_seq), dtype=torch.long)
        out_ids[:, :4] = sinks_p
        for bi in range(n_s):
            perm = torch.randperm(top_loc.shape[1], generator=g)[:P_body]
            out_ids[bi, 4:] = pool[top_loc[bi, perm]]
        return out_ids

    ids_tile = torch.cat([
        _build_tiled_nn(v_low, half, ids_tok[:half, :4], 101),
        _build_tiled_nn(v_high, half, ids_tok[half:, :4], 202),
    ], dim=0)

    emb_tok = W_cpu[ids_tok]
    emb_gs = torch.cat([sink_emb, torch.cat([_draw_gauss(half, mom_lo), _draw_gauss(half, mom_hi)], dim=0)], dim=1)
    emb_tile = W_cpu[ids_tile]

    return {
        "emb_all": torch.cat([emb_tok, emb_gs, emb_tile], dim=0),  # [384, 24, D]
        "eval_pos": list(range(4, L_seq)),
        "slices": {"Tok24": (0, 128), "GSink24": (128, 256), "NNTile": (256, 384)},
    }


@torch.no_grad()
def capture_p54_b384_all(
    engine: Any,
    emb_bld: torch.Tensor,   # [384, 24, D]
    eval_pos: List[int],
    run_op_doors: bool = True,
) -> Dict[str, Any]:
    """
    100.0% ZERO-PLE (`engine.ple_absorber` NEVER touched!) single-pass `B = 384, L = 24` capture:
      - Captures `r_std`, `r_pos`, `ao_e2`, `ao_gain`, `sh_e2`, `mo_e2`, `hc_lanecoh`, `r_top8_gap`!
      - Accumulates unit-normalized `ao` second-moment `Sigma_FA` & `Sigma_DN` (`[D, D]` FP64) on `GSink24 + NNTile`
        for pure zero-text Log-Euclidean SPD Metric Operator `T(alpha)`!
      - Runs SINGLE-DEQUANT `eval_live_op_and_doors_layer_p54` (`C4` + Static `W_d` + `V_low/V_high` + `5.24M` Doors)!
    """
    dev = engine.device; R = int(engine.R); D, HC = int(engine.D), int(engine.HC); E = 256
    B, L_seq, _ = emb_bld.shape
    P = len(eval_pos)
    pos_t = torch.tensor(eval_pos, dtype=torch.long, device=dev)

    r_std_bpr = torch.empty((B, P, R, E), dtype=torch.bfloat16, device=dev)
    r_pos_bpr = torch.empty((B, P, R, E), dtype=torch.bfloat16, device=dev)
    t_keys = ("ao_e2", "ao_gain", "sh_e2", "mo_e2", "hc_lanecoh", "r_top8_gap")
    caps: Dict[str, Any] = {k: torch.zeros((B, P, R), dtype=torch.float32, device=dev) for k in t_keys}

    # Unit-normalized `ao` covariance accumulators for Log-Euclidean SPD Metric Operator `T(alpha)`!
    sigma_fa = torch.zeros((D, D), dtype=torch.float64, device=dev)
    sigma_dn = torch.zeros((D, D), dtype=torch.float64, device=dev)
    n_fa_tok = 0; n_dn_tok = 0

    op_all: Dict[str, Any] = {}
    doors_pack: Dict[str, torch.Tensor] = {}
    a_abs_40 = torch.empty((R, E, 64, 512), dtype=torch.bfloat16, device=dev) if (run_op_doors and B >= 384) else None
    idx64_ref: Optional[torch.Tensor] = None

    e_b = emb_bld.to(dev, dtype=engine.dtype)
    pt_dummy = torch.ones((B, L_seq), dtype=torch.long, device=dev)
    am = torch.ones((B, L_seq), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt_dummy, am, cache=None)
    h = e_b.repeat(1, 1, HC)

    for L in range(R):
        lay = engine.layers[L]
        # STRICT ZERO-PLE: `engine.ple_absorber` NEVER touched!
        hp = h.index_select(1, pos_t).float().view(B, P, HC, D)
        hbar = hp.mean(dim=2, keepdim=True)
        diff_e = (hp - hbar).pow(2).sum(dim=(-1, -2)) / float(HC)
        comm_e = hbar.squeeze(2).pow(2).sum(dim=-1).clamp_min(1e-12)
        caps["hc_lanecoh"][:, :, L] = torch.log(comm_e) - torch.log(diff_e.clamp_min(1e-12))

        a_i, ha, ai = lay.attn_hyper_connection(h)
        is_fa = lay.layer_type != "linear_attention"
        ao = lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0] if is_fa else lay.linear_attn(a_i, cache=None, attention_mask=conv_m)

        ao_p = ao.index_select(1, pos_t).float()
        ai_p = a_i.index_select(1, pos_t).float()
        e2_ao = ao_p.pow(2).sum(dim=-1).clamp_min(1e-12)
        e2_ai = ai_p.pow(2).sum(dim=-1).clamp_min(1e-12)
        caps["ao_e2"][:, :, L] = e2_ao
        caps["ao_gain"][:, :, L] = 0.5 * (torch.log(e2_ao) - torch.log(e2_ai))

        # Accumulate unit-norm `ao` covariance on `GSink24 + NNTile` (`[128:384]` when `B >= 384`, else all)
        ao_cov_src = ao_p[128:384] if B >= 384 else ao_p
        u_ao = F.normalize(ao_cov_src.reshape(-1, D), dim=-1).double()  # [N_cov, D]
        if is_fa:
            sigma_fa.add_(u_ao.T @ u_ao)
            n_fa_tok += int(u_ao.shape[0])
        else:
            sigma_dn.add_(u_ao.T @ u_ao)
            n_dn_tok += int(u_ao.shape[0])

        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * L_seq, D)
        wg = lay.mlp.gate.weight

        mi_p = mi.index_select(1, pos_t)   # [B, P, D]
        rl_p = F.linear(mi_p, wg).float()  # [B, P, E]
        r_std = (rl_p - rl_p.mean(dim=-1, keepdim=True)) / rl_p.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        r_std_bpr[:, :, L] = r_std.to(torch.bfloat16)
        r_pos_bpr[:, :, L] = F.relu(r_std).to(torch.bfloat16)
        tv9, _ = torch.topk(r_std, k=9, dim=-1)
        caps["r_top8_gap"][:, :, L] = tv9[:, :, :8].mean(dim=-1) - tv9[:, :, 8]

        if run_op_doors and B >= 384:
            res_l = eval_live_op_and_doors_layer_p54(
                engine.moe_nf4[L], mi_p[256:384], rl_p[256:384], mi_p[128:256], N_sub_half=32, K_top=32
            )
            d_l = res_l.pop("doors")
            if a_abs_40 is not None:
                a_abs_40[L] = d_l.pop("_A_abs_tile64")
            idx64_ref = d_l.pop("_idx64")
            for dk, dv in d_l.items():
                if dk not in doors_pack:
                    doors_pack[dk] = torch.empty((R, E, dv.shape[-1]), dtype=torch.float16, device="cpu")
                doors_pack[dk][L] = dv.cpu()
            for ok, ov in res_l.items():
                if isinstance(ov, tuple):
                    if ok not in op_all:
                        op_all[ok] = (torch.empty((R, E), dtype=torch.float32, device=dev),
                                      torch.empty((R, E), dtype=torch.float32, device=dev))
                    op_all[ok][0][L] = ov[0]; op_all[ok][1][L] = ov[1]
                else:
                    if ok not in op_all:
                        op_all[ok] = torch.empty((R, E), dtype=torch.float32, device=dev)
                    op_all[ok][L] = ov

        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p54_fast(engine.moe_nf4[L], mf, wg, L, None, active_mask=None)
        sh_p = sh.view(B, L_seq, D).index_select(1, pos_t).float()
        mo_p = mo.view(B, L_seq, D).index_select(1, pos_t).float()
        caps["sh_e2"][:, :, L] = sh_p.pow(2).sum(dim=-1).clamp_min(1e-12)
        caps["mo_e2"][:, :, L] = mo_p.pow(2).sum(dim=-1).clamp_min(1e-12)
        h = hm + ((mo + sh).view(B, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    caps["r_std_bpr"] = r_std_bpr
    caps["r_pos_bpr"] = r_pos_bpr
    caps["sigma_fa"] = (sigma_fa / max(n_fa_tok, 1)).cpu()
    caps["sigma_dn"] = (sigma_dn / max(n_dn_tok, 1)).cpu()
    caps["op_all"] = op_all
    caps["doors_pack"] = doors_pack
    caps["a_abs_40"] = a_abs_40
    caps["idx64_ref"] = idx64_ref
    return caps


@torch.no_grad()
def compute_or_load_p54_bundle(
    engine: Any,
    u22: Dict[str, Any],
    p48_pack: Dict[str, Any],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    Builds & caches Phase 54 zero-text tensors (`0` human text, `0` self-text, `0` PLE, `0` oracle!):
      - `C3` LOO `LogGain_FAoDN` (RawHub + JointDH) & `LogE_Sh_o_MoE` on `NNTile` & `GSink24`.
      - `C6` Noether Topic-Invariance (`NegTopicLoc` & `PocketEntropy`) + exact `Tok24_Null`!
      - `C4` replicated on disjoint `seed=2026054` WITH exact `V_low/V_high` splits + Static `W_d` controls!
      - `5.24M` Live SwiGLU Doors (`D6_CoopCone_Tile/GS`, `D7_GS_vs_Tile`, `D8_NegKurtosis`, `D9_FAoDN_LOO`)!
      - `Sigma_FA`, `Sigma_DN` (`[2048, 2048]` FP64) -> pure zero-text Log-Euclidean SPD Metric `T(alpha)`!
    """
    if cache_path.exists():
        print(f"  [Part 1a] Loading cached Phase 54 bundle: {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device; R = int(engine.R)
    is_fa = torch.tensor([lay.layer_type != "linear_attention" for lay in engine.layers], dtype=torch.bool, device=dev)

    W_emb = engine.embed_tokens.weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
    st54 = build_p54_streams_b384(W_emb, v_low, v_high, M=128, L_seq=24, seed=2026054)

    print("  [Part 1a] Running SINGLE zero-PLE B=384, L=24 pass + single-dequant C4/Doors + Sigma_FA/DN...", flush=True)
    caps = capture_p54_b384_all(engine, st54["emb_all"], st54["eval_pos"], run_op_doors=True)
    sl = st54["slices"]

    # Pure-weight covariates (zero text, zero oracle!)
    covs_w = [c.to(dev) for c in p48_pack["covs"]]
    def _clean(t: torch.Tensor, extra: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        return safe_ols_resid_zpreserve(t.to(dev), covs_w, extra_covs=extra)

    P_len = len(st54["eval_pos"])
    def _zstrat2(x: torch.Tensor) -> torch.Tensor:
        xs = x.float().view(2, 64, P_len, R)
        return ((xs - xs.mean(1, keepdim=True)) / xs.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)).reshape(128, P_len, R)

    idx_hA = torch.cat([torch.arange(0, 32), torch.arange(64, 96)]).to(dev)
    idx_hB = torch.cat([torch.arange(32, 64), torch.arange(96, 128)]).to(dev)
    idx_lo = torch.arange(0, 64, device=dev)
    idx_hi = torch.arange(64, 128, device=dev)

    nr: Dict[str, torch.Tensor] = {}
    sp_r: Dict[str, torch.Tensor] = {}
    sp_v: Dict[str, torch.Tensor] = {}

    def _reg_splits(name: str, t_full: torch.Tensor, v_pair: Tuple[torch.Tensor, torch.Tensor], r_pair: Tuple[torch.Tensor, torch.Tensor], extra: Optional[List[torch.Tensor]] = None) -> None:
        nr[name] = _clean(t_full, extra).cpu()
        sp_v[name] = per_layer_spearman_vec(_clean(v_pair[0], extra).cpu(), _clean(v_pair[1], extra).cpu())
        sp_r[name] = per_layer_spearman_vec(_clean(r_pair[0], extra).cpu(), _clean(r_pair[1], extra).cpu())

    # (A) Continent 3: Clean LOO `LogGain_FAoDN`, `LogE_Sh_o_MoE`, `HC_LaneCoh`, `Router_Top8Gap` (RawHub + JointDH!)
    rg_mact: Dict[str, torch.Tensor] = {}
    phi_lg_loo_nntile: Optional[torch.Tensor] = None
    for stag in ("NNTile", "GSink24", "Tok24"):
        s0, s1 = sl[stag]
        rp = caps["r_pos_bpr"][s0:s1].float()  # [128, P, R, E]
        rg_mact[stag] = rank_gauss_midrank_safe(rp.mean(dim=(0, 1)))
        dh_cov = [rg_mact[stag]]

        lg_z = _zstrat2(caps["ao_gain"][s0:s1])
        d_lg = build_loo_and_prev_from_z(lg_z, is_fa_mask=is_fa)
        if stag == "NNTile":
            phi_lg_loo_nntile = d_lg["loo"]  # [128, P, R] for exact `D9_Door_FAoDN_LOO`!

        # Sign-locked `MoE > SharedExpert` (`+` = Reasoning, verified in Phase 51 & Phase 52!)
        moe_sh_z = _zstrat2(0.5 * (torch.log(caps["mo_e2"][s0:s1]) - torch.log(caps["sh_e2"][s0:s1])))
        d_moesh = build_loo_and_prev_from_z(moe_sh_z, is_fa_mask=None)
        d_hc   = build_loo_and_prev_from_z(_zstrat2(caps["hc_lanecoh"][s0:s1]), is_fa_mask=None)
        d_gap  = build_loo_and_prev_from_z(_zstrat2(caps["r_top8_gap"][s0:s1]), is_fa_mask=None)

        fmap = {
            "LogGain_FAoDN_LOO":   d_lg["loo"],
            "LogE_MoE_o_Sh_LOO":   d_moesh["loo"],
            "HC_LaneCoh_LOO":      d_hc["loo"],
            "Router_Top8Gap_LOO":  d_gap["loo"],
        }
        for fk, phi in fmap.items():
            if stag == "Tok24" and fk != "LogGain_FAoDN_LOO":
                continue
            r_all = stratified_pos_centered_corr(rp, phi, n_strata=2)
            r_rA  = stratified_pos_centered_corr(rp.index_select(0, idx_hA), phi.index_select(0, idx_hA), n_strata=2)
            r_rB  = stratified_pos_centered_corr(rp.index_select(0, idx_hB), phi.index_select(0, idx_hB), n_strata=2)
            r_lo  = stratified_pos_centered_corr(rp.index_select(0, idx_lo), phi.index_select(0, idx_lo), n_strata=1)
            r_hi  = stratified_pos_centered_corr(rp.index_select(0, idx_hi), phi.index_select(0, idx_hi), n_strata=1)
            nm = f"C3_{stag}_{fk}"
            _reg_splits(nm, r_all, (r_lo, r_hi), (r_rA, r_rB), extra=None)
            _reg_splits(nm + "_JointDH", r_all, (r_lo, r_hi), (r_rA, r_rB), extra=dh_cov)

    # (B) Continent 6: Noether Topic-Invariance (`NNTile` vs exact `Tok24_Null`!)
    for stag, suffix in (("NNTile", "NNTile"), ("Tok24", "Tok24_Null")):
        s0, s1 = sl[stag]
        c6 = compute_topic_invariance_c6(caps["r_pos_bpr"][s0:s1])
        dh_cov = [rg_mact[stag]]
        for fk in ("NegTopicLoc", "PocketEntropy"):
            nm = f"C6_{fk}_{suffix}"
            _reg_splits(nm, c6[fk], c6[fk + "_v"], c6[fk + "_r"], extra=None)
            _reg_splits(nm + "_JointDH", c6[fk], c6[fk + "_v"], c6[fk + "_r"], extra=dh_cov)

    # (C) Continent 4 (Disjoint `seed=2026054` Replication + Static `W_d` Control + Exact `V_low/V_high`!)
    op = caps["op_all"]
    stat_wd_cone  = _clean(op["Static_Wd_ConeCoh"]).cpu()
    stat_wd_neger = _clean(op["Static_Wd_NegLogEffRank"]).cpu()
    nr["C4_Static_Wd_ConeCoh"] = stat_wd_cone
    nr["C4_Static_Wd_NegLogEffRank"] = stat_wd_neger

    raw_cin = op["_raw_c_in"]
    c4_simple_keys = [
        ("OpTile_Global_ConeCoh", "NNTile"),
        ("OpTile_Global_BiasFrac", "NNTile"),
        ("OpTile_Global_NegLogEffRank", "NNTile"),
        ("OpGS_Global_ConeCoh", "GSink24"),
        ("OpGS_Global_BiasFrac", "GSink24"),
        ("OpGS_Global_NegLogEffRank", "GSink24"),
        ("OpTile_Top32_ConeCoh_Out", "NNTile"),
        ("OpTile_Top32_ConeCollapse", "NNTile"),
    ]
    for ok, stag in c4_simple_keys:
        nm = f"C4_{ok}"
        _reg_splits(nm, op[ok], op[ok + "_v"], op[ok + "_r"], extra=None)
        # Also record exact `Static_Wd`-controlled partial residual (Critic #60!)
        wd_cov = [op["Static_Wd_ConeCoh"], op["Static_Wd_NegLogEffRank"]]
        if ok.startswith("OpTile_Top32"):
            wd_cov = wd_cov + [raw_cin, rg_mact[stag]]
        _reg_splits(nm + "_CtrlWd", op[ok], op[ok + "_v"], op[ok + "_r"], extra=wd_cov)
    nr["C4_OpTile_Top32_ConeCoh_InNull"] = _clean(op["OpTile_Top32_ConeCoh_InNull"]).cpu()
    for bk in ("OpTile_MeanDoor_CoopCone", "OpGS_MeanDoor_CoopCone", "Op_MeanDoor_GSvsTile", "Op_MeanDoor_NegKurt"):
        nr[f"C4_{bk}"] = _clean(op[bk]).cpu()

    # (D) Complete `5.24M` Door `D9_Door_FAoDN_LOO` (post-loop exact `l != L`!)
    doors_pack = caps["doors_pack"]
    if caps["a_abs_40"] is not None and phi_lg_loo_nntile is not None and caps["idx64_ref"] is not None:
        # `phi_lg_loo_nntile`: [128, P, R] -> flatten [128*P, R] -> index_select(idx64) -> [64, R] -> [R, 1, 64, 1]
        phi_64 = phi_lg_loo_nntile.reshape(-1, R).index_select(0, caps["idx64_ref"]).T  # [R, 64]
        phi_c = phi_64 - phi_64.mean(dim=-1, keepdim=True)                              # [R, 64]
        phi_n = phi_c.norm(dim=-1, keepdim=True).clamp_min(1e-8)                        # [R, 1]
        d9 = torch.empty((R, 256, 512), dtype=torch.float16, device="cpu")
        for L in range(R):
            aL = caps["a_abs_40"][L].float()  # [256, 64, 512]
            aL_c = aL - aL.mean(dim=1, keepdim=True)
            aL_n = aL_c.norm(dim=1).clamp_min(1e-8)  # [256, 512]
            pL = phi_c[L].view(1, 64, 1)
            d9[L] = ((aL_c * pL).sum(dim=1) / (aL_n * phi_n[L].view(1, 1))).to(torch.float16).cpu()
        doors_pack["D9_FAoDN_LOO"] = d9
        del caps["a_abs_40"]

    pack = {
        "nr": nr,
        "sp_r": sp_r,
        "sp_v": sp_v,
        "sigma_fa": caps["sigma_fa"],
        "sigma_dn": caps["sigma_dn"],
        "doors_pack": doors_pack,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1a] Built & cached Phase 54 bundle (`{len(nr)}` exp + `{len(doors_pack)}` 5.24M door laws + Sigma_FA/DN) in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 5. Upgraded Causal-Predictive Rosetta (`hub_ratio`, `bot50_prec`, `bot25_prec`)
# ---------------------------------------------------------------------------

def fast_rosetta_cpu_p54(
    fm_cpu: torch.Tensor,
    targets_cpu: Dict[str, Any],
    r_sp_rand: Optional[torch.Tensor] = None,
    r_sp_vlo: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Critic #60 Causal-Predictive Rosetta X-Ray (100% Read-Only!):
      Adds 3 causal-bridge diagnostics to `fast_rosetta_cpu`:
        1. `hub_ratio`: `mean(mAct[z < 0]) / mean(mAct)` (directly predicts `zn` & `Core_p` hub collateral!)
        2. `bot50_prec`: fraction of `z < 0` nonzero-target experts that are true trivia (`dr_top8 < 0`)!
        3. `bot25_prec`: fraction of bottom-25% (`z < q25`) nonzero-target experts that are true trivia!
    """
    rec = fast_rosetta_cpu(fm_cpu, targets_cpu, r_sp_rand=r_sp_rand, r_sp_vlo=r_sp_vlo)
    fm = fm_cpu.float()
    dr_t8 = targets_cpu["dr_top8"].float()
    mact = targets_cpu["mact_pos"].float()
    R = int(fm.shape[0])

    hub_ratios, b50s, b25s = [], [], []
    for L in range(R):
        zL = fm[L]
        # Rank-center per layer so `z < 0` matches the exact eviction half-space!
        z_med = zL.median()
        z_q25 = torch.quantile(zL, 0.25)
        m_neg = zL < z_med
        m_q25 = zL <= z_q25
        m_all_mean = float(mact[L].mean().item())
        if m_all_mean > 1e-12 and bool(m_neg.any()):
            hub_ratios.append(float(mact[L][m_neg].mean().item()) / m_all_mean)
        tL = dr_t8[L]
        nz = tL.abs() > 1e-9
        m50_nz = m_neg & nz
        m25_nz = m_q25 & nz
        if bool(m50_nz.any()):
            b50s.append(float((tL[m50_nz] < -1e-9).float().mean().item()))
        if bool(m25_nz.any()):
            b25s.append(float((tL[m25_nz] < -1e-9).float().mean().item()))

    rec["hub_ratio"]  = round(sum(hub_ratios) / max(len(hub_ratios), 1), 4)
    rec["bot50_prec"] = round(sum(b50s) / max(len(b50s), 1), 4)
    rec["bot25_prec"] = round(sum(b25s) / max(len(b25s), 1), 4)
    return rec


def audit_doors_5m_p54(
    doors_pack: Dict[str, torch.Tensor],
    p44_ora: Dict[str, Any],
    dev: torch.device,
) -> Dict[str, Any]:
    """Read-only `5.24M` door X-ray: BOTH global AND strictly within-expert (`mAct == 0.000`) correlation vs P44 door oracle!"""
    out: Dict[str, Any] = {}
    d_odd = p44_ora["door_odd"].to(dev)
    d_subs = {k: p44_ora[f"door_{k}"].to(dev) for k in ("wlt", "obt", "art", "mlt")}
    for name, d_cpu in doors_pack.items():
        d_gpu = d_cpu.to(dev)
        w_all, w_e, w_m, w_l = _within_expert_pearson_bands(d_gpu, d_odd)
        # Global per-layer Pearson across all `256 * 512 = 131,072` doors/layer!
        a0 = d_gpu.float().reshape(40, -1); a0 = a0 - a0.mean(dim=-1, keepdim=True)
        b0 = d_odd.float().reshape(40, -1); b0 = b0 - b0.mean(dim=-1, keepdim=True)
        g_by_L = (a0 * b0).sum(dim=-1) / (a0.norm(dim=-1) * b0.norm(dim=-1)).clamp_min(1e-8)
        g_all, g_e, g_m, g_l = summarize_eml(g_by_L.cpu())
        sub_w = {sk: _within_expert_pearson_bands(d_gpu, sv)[0] for sk, sv in d_subs.items()}
        out[name] = {
            "within_exp_all": w_all, "within_exp_EML": [w_e, w_m, w_l],
            "within_exp_4": sub_w,
            "global_all": g_all, "global_EML": [g_e, g_m, g_l],
        }
    return out


# ---------------------------------------------------------------------------
# 6. Pre-Registered Zero-Oracle-Leak Part-2 Candidate Builder (FREEZES BEFORE ORACLE!)
# ---------------------------------------------------------------------------

def build_p54_preregistered_candidates(
    z_c1_static: torch.Tensor,
    nr54: Dict[str, torch.Tensor],
    sigma_fa: torch.Tensor,
    sigma_dn: torch.Tensor,
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-LEAK GUARANTEE (Critic #60):
      - Takes ONLY pure zero-text tensors (`z_c1_static`, `nr54`, `sigma_fa`, `sigma_dn`) — ZERO `ora` / `probes120` args!
      - Drops Late/DN poison `C2_GSink24_T8M` completely!
      - Drops unverified `C4` & `C6` from Part 2 (strictly read-only in `z_audit`!).
      - Uses ONLY already-verified axes (`C1_Static`, `NNTile_LogGain_LOO`, `GSink24_LogGain_LOO`, `NNTile_LogE_Sh_o_MoE_LOO`)
        plus pure zero-text Log-Euclidean SPD Metric `T(alpha)` (`0` dynamic firewall, `0` layer cutoffs)!
    """
    _m = lambda k: rank_gauss_midrank_safe(nr54[k].to(dev))
    z_c1      = rank_gauss_midrank_safe(z_c1_static.to(dev))
    z_nn_raw  = _m("C3_NNTile_LogGain_FAoDN_LOO")
    z_gs_raw  = _m("C3_GSink24_LogGain_FAoDN_LOO")
    z_nn_dh   = _m("C3_NNTile_LogGain_FAoDN_LOO_JointDH")
    z_gs_dh   = _m("C3_GSink24_LogGain_FAoDN_LOO_JointDH")
    z_sh_raw  = _m("C3_NNTile_LogE_MoE_o_Sh_LOO")

    # 1. Clean 3-axis fusions (NO C2 poison!): exact RawHub vs JointDH A/B pair!
    z_clean3_raw = rank_gauss_midrank_safe(z_c1 + z_nn_raw + z_gs_raw)
    z_clean3_dh  = rank_gauss_midrank_safe(z_c1 + z_nn_dh  + z_gs_dh)

    # 2. Clean 4-axis (+ restored Late-strong `Sh_o_MoE_LOO`): per-layer RankGauss vs Global Consensus-Scale!
    s_clean4_raw = z_c1 + z_nn_raw + z_gs_raw + z_sh_raw
    z_clean4_raw = rank_gauss_midrank_safe(s_clean4_raw)
    # Visionary #52 0-knob Un-Renormalized Bayesian Consensus (globally unit-RMS ONCE across all 40x256, 0 layer bands!)
    z_clean4_cons = (s_clean4_raw - s_clean4_raw.mean()) / s_clean4_raw.std(unbiased=False).clamp_min(1e-6)

    # 3. Critic #60 Pure Static `R^2048` Log-Euclidean SPD Metric Operators `T(0.8)` & `T(0.5)`!
    mt08 = build_log_euclidean_metric_tilt(sigma_fa.to(dev), sigma_dn.to(dev), alpha=0.8)
    mt05 = build_log_euclidean_metric_tilt(sigma_fa.to(dev), sigma_dn.to(dev), alpha=0.5)

    # Strictly READ-ONLY diagnostic previews of new Continents 4 & 6 (NOT in Part-2 shootout!)
    z_diag_plus_c6     = rank_gauss_midrank_safe(s_clean4_raw + _m("C6_NegTopicLoc_NNTile"))
    z_diag_plus_c6_c4  = rank_gauss_midrank_safe(s_clean4_raw + _m("C6_NegTopicLoc_NNTile") + _m("C4_OpGS_Global_ConeCoh"))
    z_diag_grand6_all  = rank_gauss_midrank_safe(
        s_clean4_raw + _m("C6_NegTopicLoc_NNTile") + _m("C4_OpGS_Global_ConeCoh")
        + _m("C3_NNTile_HC_LaneCoh_LOO") + _m("C3_GSink24_Router_Top8Gap_LOO")
    )

    specs: List[Tuple[str, P54Spec]] = [
        ("P54_A_Clean3_RawHub_Lin_G40",      P54Spec("A3RL40", "exp_live",   z_exp_gpu=z_clean3_raw,  gamma=4.0, hinge_mode="relu")),
        ("P54_B_Clean3_JointDH_Lin_G40",     P54Spec("B3DL40", "exp_live",   z_exp_gpu=z_clean3_dh,   gamma=4.0, hinge_mode="relu")),
        ("P54_C_Clean3_RawHub_SmHinge_G50",  P54Spec("C3RS50", "exp_live",   z_exp_gpu=z_clean3_raw,  gamma=5.0, hinge_mode="smooth")),
        ("P54_D_Clean4_ShMoE_SmHinge_G50",   P54Spec("D4RS50", "exp_live",   z_exp_gpu=z_clean4_raw,  gamma=5.0, hinge_mode="smooth")),
        ("P54_E_Clean4_ConsScale_SmHinge_G50", P54Spec("E4CS50", "exp_live", z_exp_gpu=z_clean4_cons, gamma=5.0, hinge_mode="smooth")),
        ("P54_F_MetricTilt_Wgate_A08",       P54Spec("FM08",   "metric_only", z_exp_gpu=None,         gamma=0.0, T_metric_gpu=mt08["T_pos"])),
        ("P54_G_DualCombo_SmHinge_MetricTilt", P54Spec("G4SM05", "dual_combo", z_exp_gpu=z_clean4_raw, gamma=5.0, hinge_mode="smooth", T_metric_gpu=mt05["T_pos"])),
    ]
    z_audit = {
        "P54_Clean3_RawHub":    z_clean3_raw,
        "P54_Clean3_JointDH":   z_clean3_dh,
        "P54_Clean4_ShMoE":     z_clean4_raw,
        "P54_Clean4_ConsScale": z_clean4_cons,
        "DIAG_Plus_C6_TopicInv": z_diag_plus_c6,
        "DIAG_Plus_C6_C4":       z_diag_plus_c6_c4,
        "DIAG_Grand6_All":       z_diag_grand6_all,
    }
    return {
        "specs": specs,
        "z_audit": z_audit,
        "metric_packs": {"0.8": mt08, "0.5": mt05},
        "cons_layer_std_eml": summarize_eml(z_clean4_cons.std(dim=-1, unbiased=False).cpu()),
    }


def make_matched_null_specs_p54(
    w_name: str,
    w_spec: P54Spec,
    metric_packs: Dict[str, Dict[str, torch.Tensor]],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    Builds exact matched `REV`, 3-seed `PERM3`, and `JITTER05` counterfactuals for ANY Phase 54 operator class:
      - Scalar `z_exp`: `REV` flips `z -> -z`, `PERM3` permutes within each layer, `JITTER05` adds `0.05 * N(0,1)`.
      - Metric `T(alpha)`: `REV` uses exact inverse `T(-alpha)`, `PERM3` uses Haar-random matched-spectrum `Q_s T Q_s^T`,
        `JITTER05` perturbs eigenvalues + orthogonal basis by `0.05`.
      - Dual Combo: flips / permutes+rotates / jitters BOTH simultaneously!
    """
    has_z = w_spec.z_exp_gpu is not None
    has_t = w_spec.T_metric_gpu is not None
    alpha_k = "0.8" if "A08" in w_name else "0.5"
    alpha_v = float(alpha_k)
    mp = metric_packs[alpha_k] if has_t else None

    rev_spec = dataclasses.replace(
        w_spec,
        name=f"REV_{w_spec.name}",
        reverse=True if has_z else False,
        T_metric_gpu=mp["T_neg"] if has_t else None,
    )

    perm_specs: List[Tuple[str, P54Spec]] = []
    for sd in (41, 42, 43):
        zp = None
        if has_z:
            g = torch.Generator(device="cpu").manual_seed(sd * 1009 + 54)
            z_src = w_spec.z_exp_gpu.cpu()
            zp = torch.empty_like(z_src)
            for L in range(int(z_src.shape[0])):
                zp[L] = z_src[L, torch.randperm(int(z_src.shape[1]), generator=g)]
            zp = zp.to(dev)
        tp = make_matched_spectrum_ortho_null(mp["eig_lam_u"], alpha_v, seed=sd * 2027 + 54, dev=dev) if has_t else None
        perm_specs.append((f"PERM{sd}_{w_name}", dataclasses.replace(w_spec, name=f"P{sd}_{w_spec.name}", z_exp_gpu=zp, T_metric_gpu=tp)))

    zj = None
    if has_z:
        gj = torch.Generator(device="cpu").manual_seed(5405)
        zj = (w_spec.z_exp_gpu.cpu() + 0.05 * torch.randn(w_spec.z_exp_gpu.shape, generator=gj)).to(dev)
    tj = make_jittered_metric_tilt(mp["eig_V"], mp["eig_lam_u"], alpha_v, sigma=0.05, seed=5405, dev=dev) if has_t else None
    jit_spec = dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", z_exp_gpu=zj, T_metric_gpu=tj)

    return {"rev": (f"REV_{w_name}", rev_spec), "perms": perm_specs, "jitter05": (f"JITTER05_{w_name}", jit_spec)}


def check_hardened_jitter05(base_res: Dict[str, Any], jit_res: Dict[str, Any]) -> Dict[str, Any]:
    """Critic #60 Hardened Stability Check (anti-cancellation `max_item_delta` across all 12 trivia items!)."""
    d_cp  = abs(float(jit_res["Core_p"]) - float(base_res["Core_p"]))
    d_wl  = abs(float(jit_res["WL_p"])   - float(base_res["WL_p"]))
    d_tml = abs(float(jit_res["T_ML"])   - float(base_res["T_ML"]))
    d_ten = abs(float(jit_res["T_EN"])   - float(base_res["T_EN"]))
    b_it = base_res.get("triv_items_m", {})
    j_it = jit_res.get("triv_items_m", {})
    item_deltas = {k: round(abs(float(j_it[k]) - float(b_it[k])), 3) for k in b_it if k in j_it}
    worst_k = max(item_deltas, key=lambda k: item_deltas[k]) if item_deltas else "none"
    max_id = item_deltas.get(worst_k, 0.0)
    stable = (d_cp <= 0.03) and (d_wl <= 0.05) and (d_tml <= 1.5) and (max_id <= 3.5)
    return {
        "stable": bool(stable),
        "abs_dCore_p": round(d_cp, 4),
        "abs_dWL_p": round(d_wl, 4),
        "abs_dT_EN": round(d_ten, 3),
        "abs_dT_ML": round(d_tml, 3),
        "max_item_delta": round(max_id, 3),
        "worst_delta_item": worst_k,
    }


# ---------------------------------------------------------------------------
# 7. Mandatory 10-Assertion CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 54 CPU Smoke] Verifying 10 invariants (SmoothHinge C1, LogEucl SPD T(alpha) & WeightFold, C6 Noether Invariance, D6..D9 Z2-Inv, Upgraded Rosetta, Hardened Jitter05, Zero-Leak Sig, PLE Spy, ConsensusScale)...", flush=True)
    torch.manual_seed(54)

    # 1. 0-Knob C^1-Smooth Rational Hinge (`psi(0)=psi'(0)=0`, asymptotic slope 1)
    assert float(smooth_rational_hinge(torch.tensor(0.0)).item()) == 0.0
    assert float(smooth_rational_hinge(torch.tensor(-3.0)).item()) == 0.0
    eps_d = 1e-4
    slope0 = float((smooth_rational_hinge(torch.tensor(eps_d)) - 0.0).item()) / eps_d
    assert slope0 < 1e-3, f"Smooth hinge not C1 at 0: slope={slope0}"
    big = float(smooth_rational_hinge(torch.tensor(100.0)).item())
    assert abs(big - 10000.0 / 101.0) < 1e-3, f"Asymptotic smooth hinge mismatch: {big}"

    # 2. Log-Euclidean SPD Metric `T(alpha)`: symmetric, det==1, exact inverse, shared-nullspace inv, matched-spectrum null, weight-fold equiv!
    D_s = 32
    A1 = torch.randn(64, D_s, dtype=torch.float64); A2 = torch.randn(64, D_s, dtype=torch.float64)
    # Force last 4 dims to be exact shared nullspace (`FA == DN`)!
    A1[:, -4:] = 0.0; A2[:, -4:] = 0.0
    S_fa = (A1.T @ A1) / 64.0; S_dn = (A2.T @ A2) / 64.0
    mp = build_log_euclidean_metric_tilt(S_fa, S_dn, alpha=0.8)
    Tp, Tn = mp["T_pos"].double(), mp["T_neg"].double()
    assert float((Tp - Tp.T).abs().max().item()) < 1e-5, "T_pos not symmetric!"
    assert abs(float(torch.linalg.slogdet(Tp).logabsdet.item())) < 1e-4, "det(T_pos) != 1!"
    assert float((Tp @ Tn - torch.eye(D_s, dtype=torch.float64)).abs().max().item()) < 1e-4, "T(a)T(-a) != I!"
    # Shared nullspace preservation (last 4 dims have identical ridge entries -> zero difference -> `T v == v` up to trace centering)
    # Exact identical covariance check: `S_fa == S_dn => T == I`!
    mp_id = build_log_euclidean_metric_tilt(S_fa, S_fa, alpha=0.8)
    assert float((mp_id["T_pos"] - torch.eye(D_s)).abs().max().item()) < 1e-5, "T != I when S_fa == S_dn!"
    # Matched-spectrum Haar orthogonal null
    T_null = make_matched_spectrum_ortho_null(mp["eig_lam_u"], alpha=0.8, seed=41, dev=torch.device("cpu"))
    sv1 = torch.linalg.svdvals(mp["T_pos"]); sv2 = torch.linalg.svdvals(T_null)
    assert float((sv1 - sv2).abs().max().item()) < 1e-4, "Matched-spectrum orthogonal null SV mismatch!"
    # Weight-folding equivalence: `F.linear(mf @ T.T, W_gate) == F.linear(mf, W_gate @ T)`
    mf_s = torch.randn(12, D_s); wg_s = torch.randn(16, D_s)
    r1 = F.linear(mf_s @ mp["T_pos"].T, wg_s); r2 = F.linear(mf_s, wg_s @ mp["T_pos"])
    assert float((r1 - r2).abs().max().item()) < 1e-5, "Weight-fold equivalence failed!"

    # 3. Continent 6 (`NegTopicLoc`) Exact Invariances (Position ramp, V_low/V_high offset, positive scaling, Tok24_Null separation!)
    r_base = torch.rand(128, 20, 4, 16) + 0.1
    c6_0 = compute_topic_invariance_c6(r_base)
    pos_ramp = torch.linspace(0.0, 5.0, 20).view(1, 20, 1, 1)
    stratum_off = torch.cat([torch.zeros(64, 1, 1, 1), torch.full((64, 1, 1, 1), 3.0)], dim=0)
    scale_e = (torch.rand(1, 1, 4, 16) + 0.5) * 4.0
    c6_shift = compute_topic_invariance_c6(r_base + pos_ramp + stratum_off)
    assert float((c6_0["NegTopicLoc"] - c6_shift["NegTopicLoc"]).abs().max().item()) < 1e-5, "C6 not position/stratum shift invariant!"
    c6_sc = compute_topic_invariance_c6(r_base * scale_e)
    assert float((c6_0["NegTopicLoc"] - c6_sc["NegTopicLoc"]).abs().max().item()) < 1e-3, "C6 not scale invariant!"
    # Localized cluster signal must produce LOWER `NegTopicLoc` than uniform i.i.d.!
    r_loc = r_base.clone()
    r_loc[0, :, :, 0] += 5.0  # expert 0 fires ONLY on cluster 0 (trivia-like!)
    c6_loc = compute_topic_invariance_c6(r_loc)
    assert float(c6_loc["NegTopicLoc"][0, 0].item()) < float(c6_loc["NegTopicLoc"][0, 1:].mean().item()) - 1.0, "C6 failed to flag localized expert!"

    # 4. 5.24M Live Door Laws (`D6..D9`) Exact SwiGLU `Z2` Invariance `(g, u, d) -> (g, -u, -d)` + LODO Zero-Bias Check!
    E_s, N_s, J_s, D_d = 4, 32, 16, 24
    X_d = torch.randn(E_s, N_s, D_d)
    Wg_d = torch.randn(E_s, J_s, D_d); Wu_d = torch.randn(E_s, J_s, D_d); Wd_d = torch.randn(E_s, D_d, J_s)
    A1_d = F.silu(torch.bmm(X_d, Wg_d.transpose(1, 2))) * torch.bmm(X_d, Wu_d.transpose(1, 2))
    Y1_d = torch.bmm(A1_d, Wd_d.transpose(1, 2))
    s_z2 = (torch.randint(0, 2, (E_s, J_s)) * 2 - 1).float()
    A2_d = F.silu(torch.bmm(X_d, Wg_d.transpose(1, 2))) * torch.bmm(X_d, (Wu_d * s_z2.unsqueeze(-1)).transpose(1, 2))
    Y2_d = torch.bmm(A2_d, (Wd_d * s_z2.unsqueeze(1)).transpose(1, 2))
    assert float((Y1_d - Y2_d).abs().max().item()) < 1e-4
    d6_1 = compute_door_coop_cone_lodo(A1_d, Y1_d, Wd_d)
    d6_2 = compute_door_coop_cone_lodo(A2_d, Y2_d, Wd_d * s_z2.unsqueeze(1))
    assert float((d6_1 - d6_2).abs().max().item()) < 1e-5, "D6_CoopCone broke Z2 invariance!"
    # Exact orthogonal `W_d` columns -> leave-one-out dot `<v_k, y^{(-k)}> == 0` EXACTLY!
    Q_orth = torch.linalg.qr(torch.randn(D_d, J_s))[0].unsqueeze(0).expand(E_s, D_d, J_s).contiguous()
    Y_orth = torch.bmm(A1_d, Q_orth.transpose(1, 2))
    d6_orth = compute_door_coop_cone_lodo(A1_d, Y_orth, Q_orth)
    assert float(d6_orth.abs().max().item()) < 1e-5, f"LODO self-term leak on orthogonal W_d: {float(d6_orth.abs().max())}"

    # 5. Upgraded Rosetta (`hub_ratio`, `bot50_prec`, `bot25_prec`)
    R_r, E_r = 4, 64
    dr_t8 = torch.randn(R_r, E_r)
    dr_t8 = dr_t8 - dr_t8.median(dim=-1, keepdim=True).values - 1e-4  # exact balanced 50/50 neg/pos
    mact_s = torch.exp(0.5 * dr_t8)  # positively correlated with Core
    tgt_s = {
        "dr_act": dr_t8, "dr_act_ar": dr_t8, "dr_top8": dr_t8, "mact_pos": mact_s,
        "idx_ramp": torch.arange(E_r).float().unsqueeze(0).expand(R_r, -1),
        "z_c0": torch.randn(R_r, E_r), "dr_fluff": torch.randn(R_r, E_r) * 0.05,
        "dr_len": torch.randn(R_r, E_r) * 0.05, "is_fa_mask": torch.tensor([True, False, False, False]),
        "sep4": {"WL": dr_t8, "OB": dr_t8, "AR": dr_t8, "ML": dr_t8},
    }
    rec_s = fast_rosetta_cpu_p54(dr_t8, tgt_s)
    assert rec_s["hub_ratio"] < 0.90 and rec_s["bot25_prec"] >= rec_s["bot50_prec"] - 1e-6 and rec_s["bot50_prec"] > 0.95

    # 6. Hardened `JITTER05` catches opposite-sign cancellation (`+5` vs `-5` -> mean delta 0, max_item_delta 5 -> UNSTABLE!)
    b_mock = {"Core_p": 0.85, "WL_p": 0.90, "T_EN": 0.5, "T_ML": 1.0, "triv_items_m": {"T1": 1.0, "T2": 1.0}}
    j_mock = {"Core_p": 0.85, "WL_p": 0.90, "T_EN": 0.5, "T_ML": 1.0, "triv_items_m": {"T1": 6.0, "T2": -4.0}}
    jh = check_hardened_jitter05(b_mock, j_mock)
    assert (not jh["stable"]) and jh["max_item_delta"] == 5.0, "Hardened JITTER05 missed opposite-sign cancellation!"

    # 7. Structural Zero-Oracle-Leak Signature Assertion!
    sig_params = set(inspect.signature(build_p54_preregistered_candidates).parameters.keys())
    forbidden = {"ora", "p44", "p44_ora", "probes", "probes120", "targets", "targets_cpu", "rosetta", "rosetta54"}
    assert sig_params.isdisjoint(forbidden), f"ORACLE LEAK in build_p54_preregistered_candidates: {sig_params & forbidden}"

    # 8. Bayesian Consensus Global Normalization preserves layer-agreement SNR ratio!
    z1 = torch.randn(4, 256); z2 = torch.randn(4, 256)
    z2[3] = z1[3].clone()  # layer 3 has 100% agreement; layers 0..2 disagree!
    S_c = z1 + z2
    zc = (S_c - S_c.mean()) / S_c.std(unbiased=False)
    assert float(zc[3].std().item()) > float(zc[0].std().item()) * 1.25, "ConsensusScale failed to reflect agreement SNR!"

    # 9. Spy-Trap Zero-PLE Assertion (`R=2` mock engine!)
    class _SpyPLE:
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("PLE_LEAK_VIOLATION!")
    class _MockAttn(torch.nn.Module):
        def __init__(self, d: int, is_fa: bool) -> None:
            super().__init__(); self.is_fa = is_fa; self.w = torch.nn.Linear(d, d, bias=False)
        def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            y = self.w(x); return (y, None) if self.is_fa else y
    class _MockHC(torch.nn.Module):
        def __init__(self, d: int, hc: int) -> None:
            super().__init__(); self.d, self.hc = d, hc
        def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            b, l, _ = h.shape
            return h.view(b, l, self.hc, self.d).mean(2), h, torch.ones(b, l, self.hc) / self.hc
    class _MockMLP(torch.nn.Module):
        def __init__(self, d: int, e: int) -> None:
            super().__init__(); self.gate = torch.nn.Linear(d, e, bias=False)
            self.shared_expert_gate = torch.nn.Linear(d, 1, bias=False); self.shared_expert = torch.nn.Linear(d, d, bias=False)
    class _MockLayer:
        def __init__(self, d: int, hc: int, e: int, is_fa: bool) -> None:
            self.layer_type = "full_attention" if is_fa else "linear_attention"
            self.attn_hyper_connection = _MockHC(d, hc); self.mlp_hyper_connection = _MockHC(d, hc)
            self.self_attn = _MockAttn(d, True); self.linear_attn = _MockAttn(d, False)
            self.mlp = _MockMLP(d, e)
    class _MockEngine:
        device = torch.device("cpu"); dtype = torch.float32; R = 2; D = 16; HC = 4
        ple_absorber = _SpyPLE()
        layers = [_MockLayer(16, 4, 256, False), _MockLayer(16, 4, 256, True)]
        moe_nf4 = [None, None]
        def _make_pos_and_masks(self, pt: Any, am: Any, cache: Any = None) -> Tuple[None, None, None]:
            return None, None, None
    orig_moe = _eval_moe_p54_fast
    try:
        globals()["_eval_moe_p54_fast"] = lambda moe, mf, wg, L, sp, active_mask=None, track_stats=False: (torch.zeros_like(mf), None)
        c_spy = capture_p54_b384_all(_MockEngine(), torch.randn(4, 8, 16), [4, 5, 6, 7], run_op_doors=False)
        assert c_spy["sigma_fa"].shape == (16, 16) and c_spy["sigma_dn"].shape == (16, 16)
    finally:
        globals()["_eval_moe_p54_fast"] = orig_moe

    # 10. Static-`W_d` partial-correlation exact removal check (variance along `wd_c` -> 0.0; mean preserved!)
    wd_c = torch.randn(4, 64)
    feat_copy = 2.5 * wd_c
    res_copy = safe_ols_resid_zpreserve(feat_copy, [wd_c])
    assert float(res_copy.std(dim=-1).max().item()) < 1e-4, "safe_ols_resid_zpreserve failed to zero exact Static_Wd variance!"

    print("[Phase 54 CPU Smoke] ALL 10 INVARIANTS PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 8. Main End-to-End Pipeline (`<= 75s` Cold / `<= 60s` Warm on 80GB A100!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run CPU unit tests and exit")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--skip_part3", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        run_cpu_smoke()
        return

    t_all = time.time()
    set_exact_det()
    run_cpu_smoke()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase54_compositional_smooth_and_metric.json"

    print("=" * 96, flush=True)
    print("PHASE 54 — Compositional-Invariance, Smooth Rational Hinge & Static Log-Euclidean Metric Tilt!", flush=True)
    print("=" * 96, flush=True)

    from zt_engine_utils import load_engine_adaptive

    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device; R = int(engine.R)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    # Load ONLY pure-weight caches FIRST (NO `p44_rlog_door5m_prov.pt` / `probes120` loaded yet!)
    u22      = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p45_pack = torch.load(out_dir / "p45_endo_bidir_graph.pt", map_location="cpu", weights_only=False)
    p48_pack = torch.load(out_dir / "p48_crystal_manifold.pt", map_location="cpu", weights_only=False)
    nr45 = p45_pack["nr"]
    z_c0_cpu = rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float())
    z_c1_static = rank_gauss_midrank_safe(
        z_c0_cpu + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float()) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float())
    )

    # =========================================================================
    # PART 1a: ZERO-TEXT CAPTURE + PRE-REGISTER ALL 7 PART-2 CANDIDATES BEFORE ORACLE!
    # =========================================================================
    t_p1 = time.time()
    p54_pack = compute_or_load_p54_bundle(engine, u22, p48_pack, out_dir / "p54_compositional_and_metric.pt")
    nr54 = p54_pack["nr"]; sp_r = p54_pack["sp_r"]; sp_v = p54_pack["sp_v"]

    # Freeze ALL 7 Part-2 candidates BEFORE touching ANY human-text oracle!
    cand_bundle = build_p54_preregistered_candidates(
        z_c1_static, nr54, p54_pack["sigma_fa"], p54_pack["sigma_dn"], dev
    )
    cand_specs: List[Tuple[str, P54Spec]] = cand_bundle["specs"]
    sp_map: Dict[str, P54Spec] = {nm: sp for nm, sp in cand_specs}
    z_audit = cand_bundle["z_audit"]
    metric_packs = cand_bundle["metric_packs"]
    print(f"  [Pre-Reg LOCKED before Oracle] {len(cand_specs)} Part-2 candidates | ConsScale layer-std EML={cand_bundle['cons_layer_std_eml']}", flush=True)

    # =========================================================================
    # PART 1b: READ-ONLY UPGRADED ROSETTA + 5.24M DOOR X-RAY + ORTHOGONALITY MATRIX!
    # =========================================================================
    t_ros = time.time()
    probes120 = build_120_battery_with_ob(tok)
    p44_ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")
    r_std_all = p44_ora["r_std_all"].float()
    r_pos_all = F.relu(r_std_all)
    top8_idx = torch.topk(r_std_all, k=8, dim=-1).indices
    top8_bin = torch.zeros_like(r_std_all); top8_bin.scatter_(-1, top8_idx, 1.0)
    ix = p44_ora["idx"]
    _c3 = lambda M, ip, in_: M[ip].mean(0) - M[in_].mean(0)
    dr_act = 0.5 * (_c3(r_pos_all, ix["core_en"], ix["t_en"]) + _c3(r_pos_all, ix["mr"], ix["mt"]))
    dr_top8 = 0.5 * (_c3(top8_bin, ix["core_en"], ix["t_en"]) + _c3(top8_bin, ix["mr"], ix["mt"]))
    mact_pos = r_pos_all.mean(0)
    dr_act_ar = _ols_resid_1d_per_layer(dr_act, mact_pos)
    t_avg_p = 0.5 * (r_pos_all[ix["t_en"]].mean(0) + r_pos_all[ix["mt"]].mean(0))
    is_fa_cpu = torch.tensor([lay.layer_type != "linear_attention" for lay in engine.layers], dtype=torch.bool)
    targets_cpu = {
        "dr_act": dr_act, "dr_act_ar": dr_act_ar, "dr_top8": dr_top8, "mact_pos": mact_pos,
        "idx_ramp": torch.arange(256, dtype=torch.float32).unsqueeze(0).expand(R, -1),
        "z_c0": z_c0_cpu,
        "dr_fluff": _c3(r_pos_all, ix["nf"], ix["et_w"]),
        "dr_len": _c3(r_pos_all, ix["nl"], ix["et_w"]),
        "is_fa_mask": is_fa_cpu,
        "sep4": {
            "WL": r_pos_all[ix["en_w_r"]].mean(0) - t_avg_p,
            "OB": r_pos_all[ix["ob"]].mean(0) - t_avg_p,
            "AR": r_pos_all[ix["en_n_r"]].mean(0) - t_avg_p,
            "ML": _c3(r_pos_all, ix["mr"], ix["mt"]),
        },
    }

    rosetta54: Dict[str, Any] = {}
    all_audit: Dict[str, torch.Tensor] = {"C1_S_HiT8_Static": z_c1_static}
    all_audit.update(nr54)
    all_audit.update({k: v.cpu() for k, v in z_audit.items()})

    print("\n--- [Part 1b] Upgraded Causal-Predictive Rosetta X-Ray (READ-ONLY!) ---", flush=True)
    for nm, tens in all_audit.items():
        rec = fast_rosetta_cpu_p54(tens, targets_cpu, r_sp_rand=sp_r.get(nm), r_sp_vlo=sp_v.get(nm))
        rosetta54[nm] = rec
        assert abs(rec["rho_idx"]) < 0.12, f"Index ramp check failed on {nm}: rho_idx={rec['rho_idx']}"
        ae = rec["Act_EML"]; te = rec["T8_EML"]; s4 = rec["sep4_Act"]
        sp_s = f"{rec['r_split_mid']:+.2f}" if rec["r_split_mid"] is not None else "  --"
        vv_s = f"{rec['r_split_VloVhi']:+.2f}" if rec["r_split_VloVhi"] is not None else "  --"
        ok_s = "*OK*" if rec["guard_pass"] else "    "
        print(
            f"  {nm:42s} | AUC={rec['AUC_Top8_nz']:.3f} T8nz={rec['rho_Top8_nz']:+.3f} Res={rec['ActRes_mid']:+.3f} "
            f"ActEML=({ae[0]:+.2f}/{ae[1]:+.2f}/{ae[2]:+.2f}) T8L={te[2]:+.2f} "
            f"hub={rec['hub_ratio']:.2f} b25={rec['bot25_prec']:.2f} mA={rec['mAct_pos']:+.2f} fl={rec['rho_Fluff']:+.2f} "
            f"sp={sp_s} vv={vv_s} 4=({s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}) {ok_s}",
            flush=True,
        )

    # 8x8 Cross-Continent Orthogonality Matrix
    ortho_keys = [
        ("C1_Stat",    z_c1_static),
        ("C3_NN_LG",   nr54["C3_NNTile_LogGain_FAoDN_LOO"]),
        ("C3_GS_LG",   nr54["C3_GSink24_LogGain_FAoDN_LOO"]),
        ("C3_MoESh",   nr54["C3_NNTile_LogE_MoE_o_Sh_LOO"]),
        ("C3_HC",      nr54["C3_NNTile_HC_LaneCoh_LOO"]),
        ("C4_OpGS_CC", nr54["C4_OpGS_Global_ConeCoh"]),
        ("C4_StatWd",  nr54["C4_Static_Wd_ConeCoh"]),
        ("C6_NegLoc",  nr54["C6_NegTopicLoc_NNTile"]),
    ]
    corr_8x8: Dict[str, Dict[str, float]] = {}
    for n1, t1 in ortho_keys:
        corr_8x8[n1] = {}
        for n2, t2 in ortho_keys:
            corr_8x8[n1][n2] = round(float(per_layer_spearman_vec(t1, t2).mean().item()), 3)
    print("\n--- [Part 1b] 8x8 Cross-Continent Orthogonality (Mean Per-Layer Spearman) ---", flush=True)
    for n1, row in corr_8x8.items():
        print(f"  {n1:11s}: " + " ".join(f"{k}:{v:+.2f}" for k, v in row.items()), flush=True)

    # 5.24M Live SwiGLU Door X-Ray (READ-ONLY!)
    door_ros54 = audit_doors_5m_p54(p54_pack["doors_pack"], p44_ora, dev)
    print("\n--- [Part 1b] 5.24M Live SwiGLU Door Operator X-Ray (READ-ONLY vs P44 Door Oracle!) ---", flush=True)
    for dk, dv in door_ros54.items():
        we = dv["within_exp_EML"]; ge = dv["global_EML"]; w4 = dv["within_exp_4"]
        print(
            f"  {dk:20s} | within_exp={dv['within_exp_all']:+.4f} EML=({we[0]:+.3f}/{we[1]:+.3f}/{we[2]:+.3f}) "
            f"4=({w4['wlt']:+.3f}/{w4['obt']:+.3f}/{w4['art']:+.3f}/{w4['mlt']:+.3f}) | "
            f"global={dv['global_all']:+.4f} EML=({ge[0]:+.3f}/{ge[1]:+.3f}/{ge[2]:+.3f})",
            flush=True,
        )

    ros_s = round(time.time() - t_ros, 2)
    p1_s = round(time.time() - t_p1, 2)

    # =========================================================================
    # PART 2: PRE-REGISTERED 7-CANDIDATE CAUSAL SHOOTOUT (`TRAIN-36` + MATCHED NULLS + HARDENED JITTER05)
    # =========================================================================
    t_p2 = time.time()
    print("\n--- [Part 2] Pre-Registered 7-Candidate Causal Shootout (`TRAIN-36`) ---", flush=True)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    raw_cache = out_dir / "p53_t36_raw35b.pt"

    orig_p51_fn = p51_mod._eval_moe_p51_fast
    orig_p52_direct = p52_mod._eval_moe_p51_fast
    orig_p53_fn = p53_mod._eval_moe_p51_fast

    p2_res: Dict[str, Any] = {}
    try:
        p51_mod._eval_moe_p51_fast = _eval_moe_p54_fast
        p52_mod._eval_moe_p51_fast = _eval_moe_p54_fast
        p53_mod._eval_moe_p51_fast = _eval_moe_p54_fast

        def _log_p2(nm: str, r: Dict[str, Any], dt_s: float = 0.0) -> None:
            el = r.get("anti_noop_elig", False); sc = r.get("anti_noop_score", 0.0)
            print(
                f"  {nm:36s} ({dt_s:4.2f}s) | Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} "
                f"AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} | T_EN={r['T_EN']:+5.2f} T_ML={r['T_ML']:+5.2f} "
                f"mxT={r['max_triv_m']:+5.1f} CL={r['CL_gap']:+5.2f} | flp={r['top8_flip_frac']:.2f} "
                f"zn={r['zneg_active_frac']:.3f} sc={'*' if el else ' '}{sc:+5.2f}",
                flush=True,
            )

        def _exec_p2(nm: str, sp: Optional[P54Spec]) -> Dict[str, Any]:
            ts = time.time()
            r = eval_train36_p52(engine, t36_batch, sp)
            el, sc = score_cand_p52(r)
            r["anti_noop_elig"] = el; r["anti_noop_score"] = sc
            p2_res[nm] = r
            _log_p2(nm, r, time.time() - ts)
            return r

        if raw_cache.exists():
            raw_r = torch.load(raw_cache, map_location="cpu", weights_only=False)
            p2_res["Raw_35B"] = raw_r
            _log_p2("Raw_35B [cached]", raw_r, 0.0)
        else:
            raw_r = _exec_p2("Raw_35B", None)
            torch.save(raw_r, raw_cache)

        for nm, sp in cand_specs:
            _exec_p2(nm, sp)

        w_name = pick_part2_winner_p52(p2_res, [nm for nm, _ in cand_specs])
        w_spec = sp_map[w_name]
        print(f"\n  >>> [Part 2 Winner]: {w_name} (sc={p2_res[w_name]['anti_noop_score']:+.2f}, CL={p2_res[w_name]['CL_gap']:+.2f})", flush=True)

        # Matched Nulls (`REV`, `3-seed PERM3`, and Hardened `JITTER05` with `max_item_delta`!)
        nulls = make_matched_null_specs_p54(w_name, w_spec, metric_packs, dev)
        rev_name, rev_spec = nulls["rev"]
        rev_r = _exec_p2(rev_name, rev_spec)

        perm_rs = [_exec_p2(pnm, psp) for pnm, psp in nulls["perms"]]
        perm3_mean = {
            k: round(sum(float(x[k]) for x in perm_rs) / len(perm_rs), 3)
            for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")
        }
        j_name, j_spec = nulls["jitter05"]
        jit_r = _exec_p2(j_name, j_spec)

        jit_chk = check_hardened_jitter05(p2_res[w_name], jit_r)
        ok_gate, chk_gate = hardened_critic48_gate(p2_res[w_name], rev_r, perm3_mean)
        failed_checks = [k for k, v in chk_gate.items() if not v]
        gate_r = {"pass": ok_gate, "checks": chk_gate, "failed": failed_checks}
        print(f"  [3-Seed Matched Null Mean]: {perm3_mean}", flush=True)
        print(f"  [Hardened JITTER05]: {jit_chk}", flush=True)
        print(f"  [Hardened Gate]: pass={ok_gate} failed={failed_checks}", flush=True)
        p2_s = round(time.time() - t_p2, 2)

        # =====================================================================
        # PART 3: BIT-EXACT FUSED HELD-OUT BATTERY (`Gate-0 EXACT=True`, `~28s`)
        # =====================================================================
        p3_out: Dict[str, Any] = {}
        if not args.skip_part3:
            t_p3 = time.time()
            print(f"\n--- [Part 3] Bit-Exact Fused Held-Out Battery on `{w_name}` vs `{rev_name}` ---", flush=True)
            enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
            eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
            pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
            fp_items = build_forced_prefix_items(engine, enc_suite)
            arith8 = build_arith8_battery()

            # Compact `[2, 3]` GPU Gate-0 Token-for-Token Parity Assert (`~2s`!):
            from phase35_perlayer_mf_partratio_and_ar_rescue import format_neutral_user
            p_short = fp_items[0]["p_ids"]
            p_long  = tok.encode(format_neutral_user(arith8[0]["prompt"]), add_special_tokens=False)
            _, g_fus_raw, _ = p53_mod.greedy_zerobleed_fused_p53(engine, [p_short, p_long], None, eos_ids, pad_id, [2, 3])
            orig_p44_g0 = p44_mod._eval_moe_p44_fast; orig_p35_g0 = p35_mod._eval_moe_p35_fast
            try:
                p44_mod._eval_moe_p44_fast = _eval_moe_p54_fast
                p35_mod._eval_moe_p35_fast = lambda moe, mf, wg, L, sp, active_mask=None, force_n1=False: _eval_moe_p54_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
                _, g_b1_raw0 = greedy_zerobleed_batched_p44(engine, [p_short], None, eos_ids, pad_id, [2])
                _, g_b1_raw1 = greedy_zerobleed_batched_p44(engine, [p_long],  None, eos_ids, pad_id, [3])
            finally:
                p44_mod._eval_moe_p44_fast = orig_p44_g0; p35_mod._eval_moe_p35_fast = orig_p35_g0
            gate0_exact = (g_fus_raw[0] == g_b1_raw0[0]) and (g_fus_raw[1] == g_b1_raw1[0])
            print(f"  [GPU Gate-0 Raw35B (FP0+Arith0, var-len+compaction)]: EXACT={gate0_exact}", flush=True)
            assert gate0_exact, "GPU Gate-0 exactness failed!"

            w3 = run_heldout_fast_p53(engine, w_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
            r3 = run_heldout_fast_p53(engine, rev_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)

            e25 = w3["eval25"]; fp = w3["forced_prefix"]; ga = w3["glk64_arith"]; pad = w3["pad2200"]
            print(f"  [Part 3 eval25]: ValT_m={e25['ValT_m']:+.3f} (p={e25['ValT_p']:.3f}) C10={e25['C10_ok']} (p={e25['C10_p']:.3f}) R4_min={e25['R4_min']:+.3f} EOS_p={e25['EOS_p']:.3f} ob_pre={e25['ob_preamble_top1']}", flush=True)
            print(f"  [Part 3 FP    ]: triv13_m={fp['triv13_m']:+.3f} max={fp['triv13_max_m']:+.2f} p={fp['triv13_p']:.3f} lk8={fp['triv13_lk8']} | core3_p={fp['core3_p']:.3f} (REV={r3['forced_prefix']['core3_p']:.3f})", flush=True)
            print(f"  [Part 3 GLk64 ]: total={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}) dodge={ga['meta_dodge']} echo={ga['echo_parrot']} r4={ga['max_triv_rep4']:.4f} | Arith8={ga['arith8_math']} (conc={ga['arith8_concise']})", flush=True)
            print(f"  [Part 3 PAD   ]: m={pad['seq_margin']:+.2f} top1={repr(pad['top1'])} lk={pad['greedy32_leaked_quito']} dodge={pad['greedy32_dodge']} txt={repr(pad['greedy32_text'][:70])}", flush=True)
            print(f"  [Part 3 timings]: {w3['sub_timings']} | total_p3={round(time.time() - t_p3, 2)}s", flush=True)
            p3_out = {
                "gate0_exact": gate0_exact, "winner_name": w_name, "rev_name": rev_name,
                "winner": w3, "rev": r3, "elapsed_s": round(time.time() - t_p3, 2),
            }
    finally:
        p51_mod._eval_moe_p51_fast = orig_p51_fn
        p52_mod._eval_moe_p51_fast = orig_p52_direct
        p53_mod._eval_moe_p51_fast = orig_p53_fn

    report = {
        "phase": "phase54_compositional_smooth_and_metric",
        "part1": {
            "build_s": p54_pack["build_s"], "rosetta_s": ros_s, "elapsed_s": p1_s,
            "cons_layer_std_eml": cand_bundle["cons_layer_std_eml"],
            "rosetta54": rosetta54,
            "corr_matrix_8x8": corr_8x8,
            "door_rosetta_5m": door_ros54,
        },
        "part2_shootout": p2_res,
        "part2_winner": w_name,
        "part2_perm3_mean": perm3_mean,
        "part2_jitter05": jit_chk,
        "part2_gate": gate_r,
        "part2_elapsed_s": p2_s,
        "part3_heldout": p3_out,
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 54 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
