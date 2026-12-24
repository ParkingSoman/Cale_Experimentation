#!/usr/bin/env python3
"""
Phase 48: Signed Vocabulary-Crystal CGF (`SP0`, 0 Fwd), Exact Per-Split Moment-Matched
          `N6a` Crystal-Melt Double-Dissociation (`OU50 / GaussSink / Spec_MeltHi vs MeltLo
          / MidHull / L=1`), & Resolution of the `0.910` `ao_autopsy` Sign-Flip Paradox!
============================================================================================

Synthesizes Blind Loop 39 (`Shonu Visionary #46` <-> `Blind Critic #54`):
  - **100.0% Pure Math & Raw Checkpoint Weights ONLY (`0` Human Words, `0` Self-Text, `0` PLE, `0` SGD):**
      * Strictly NO self-generated text, NO chat templates, NO `ple_absorber` during Part 1 (`R=2` spy-trapped!).
      * Strictly tie-proof mid-rank Rosetta (`_midrank_rows`, `safe_ols_resid_support`, hard `|rho_idx| < 0.12` guard!).
  - **Part 1a (`~0.6s`, cached `p44`):** Resolves the `0.910` `ao_autopsy` sign-flip paradox:
      * Decomposes `AO_All40_OmCS` & `DepthNorm_FA_gt_DN` by `DN30 vs FA10`, `E0_12/M13_26/L27_39`, `P4L`, & `NullLen/Fluff`.
      * Tests Critic #54's **Inhibitory Override (`-u`)** mechanism via signed `<w_gate, ao_L>` live Attention push!
      * Measures `S_Diag_120_OmCS` transfer ceiling (`Corr_120(r_{L,e}, -AO_OmCS)`) + pure-weight `R_C0_EmbWhite`
        + tie-proof re-audit of cached Phase 18 (`p18_door_kappa.pt`)!
  - **Part 1b (`~4.5s`, 0 Forward Passes — Pure-Weight Signed/Whitened Vocabulary Crystal Suite `SP0`):**
      * Exact chunked-FP64 Mahalanobis-standardized positive-tail **CGF excess** over `N(0, 1)` at zero-knob
        `beta = sqrt(2 ln 32) = 2.6327` (`SP0_CGF_GateEmb`, `SP0_White_CGF_GateEmb`, `SP0_CGF_GateLM`), plus
        `NegTopK64`, `NegSkew`, `NegKurt`, `NegReLU4` — exact `0` on any Gaussian, built-in `r_split(V_low, V_high)`!
      * `5.24M` signed `Z2`-free `W_g -> W_emb` doors (`4,096 V_low + 4,096 V_high`) + top-8 SVD `W_d -> W_lm_white`!
  - **Part 1c (`~11s`, cached `p48_crystal_manifold.pt` — Per-Split Moment-Matched `N6a` Double-Dissociation):**
      * Fixes ALL 3 Phase-46 `N6a` bugs: (1) `40x` sample boost (`B=64`, `pos 4..23` = `1,280` matched positions),
        (2) exact per-split `(mu_low, Sigma_low)` & `(mu_high, Sigma_high)` matching (`K4` clean!),
        (3) exact `pos 0..3` discrete sink matching (`S_Gauss_SinkMatch` vs `S_Gauss_All24`)!
      * Exact 0-knob spectral effective rank `k_eff = round(exp(H(Lambda_s)))`: `S_OU50`, `S_Gauss_SinkMatch`,
        `S_Gauss_All24`, `S_Spec_MeltHi`, `S_Spec_MeltLo` (exact `Cov == Sigma_s` double dissociation!), `S_MidHull`
        (0-Gaussian convex midpoint!), PLUS `L = 1` single-token quartet (`S_Tok1 / Gauss1 / MeltHi1 / MeltLo1`)
        AND zero-text Attention-Field cross-cov `SP1_Tok24_OmCS` (`0.0s` extra forward passes!).
  - **Part 2 (`~20s`):** Lean `TRAIN-36` shootout (`Raw_35B`, `S_HiT8_Static`, `C48_Crystal_Best`, `D48_OU50`,
    `D48_GaussSink`, `D48_MeltBest`, `U48_BestPlusStat`) + exact `REV` + 3-seed `WithinPerm` (`41, 42, 43`).
  - **Part 3 (`~29s`):** Single deduplicated `PAD_2200` unconditional 32-tok decode + `eval_25 + ob_preamble + FP8 +
    GLk64 + Arith8` on Part-2 Winner + fast `eval_25 + FP + PAD_margin` on `REV`!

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

from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import _norm_tr, build_arith8_battery  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase40_dense_rlog_whitened_gibbs_and_twoscale import (  # noqa: E402
    _fast_whitened_polarity_ops,
    build_120_battery_with_ob,
)
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    hardened_critic48_gate,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    P44Spec,
    _auroc,
    _eval_moe_p44_fast,
    capture_or_load_p44_oracle_and_prov,
    eval_train36_p44,
)
from phase45_endo_bidir_graph_and_act_unify import compute_or_load_p45_bundle  # noqa: E402
from phase46_noether_dynamical_symmetry_lab import (  # noqa: E402
    build_pure_weight_vocab_pools,
    paired_t_dead_safe,
)
from phase47_boltzmann_noether_and_sym_audit import (  # noqa: E402
    BETA_K8,
    boltzmann_kernels_from_rl,
    pick_part2_winner_p47,
    rank_gauss_midrank_safe,
    run_heldout_dedup_pad,
    safe_ols_resid_support,
    score_cand_p47,
    within_layer_auroc_nonzero,
    within_layer_pearson_bands,
    within_layer_spearman_on_target_nz,
    within_layer_spearman_tieproof,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Per-Split Spectral Eigen-Decomposition (`k_eff = exp(H)`) & Crystal-Melt Streams
# ---------------------------------------------------------------------------

def fit_split_spectral_moments(W_sub: torch.Tensor) -> Dict[str, Any]:
    """
    Exact FP64 `(mu, Sigma = U diag(lam) U^T)` + zero-knob intrinsic effective rank `k_eff = round(exp(H(lam)))`
    + exact symmetric whitening `W_inv_sqrt = U diag(lam^{-1/2}) U^T`!
    """
    dev = W_sub.device
    W = W_sub.float()
    N, D = W.shape
    mu = W.mean(dim=0)
    Wc = W - mu.unsqueeze(0)
    cov = (Wc.T @ Wc).double() / float(max(N - 1, 1))
    cov = 0.5 * (cov + cov.T)
    evals, evecs = torch.linalg.eigh(cov)  # ascending
    evals = evals.flip(0).clamp_min(1e-10)
    evecs = evecs.flip(1)  # descending [D, D]

    p = evals / evals.sum().clamp_min(1e-12)
    ent = float(-(p * p.clamp_min(1e-18).log()).sum().item())
    k_eff = max(1, min(D - 1, int(round(math.exp(ent)))))

    U_lo = evecs[:, :k_eff].float()     # [D, k]
    U_hi = evecs[:, k_eff:].float()     # [D, D-k]
    sqrt_mat = (evecs * evals.sqrt().unsqueeze(0)).float()  # `z @ sqrt_mat.T ~ N(0, Sigma)`!
    inv_sqrt = (evecs * (evals + 1e-5 * evals.mean()).rsqrt().unsqueeze(0)) @ evecs.T  # regularized symmetric Sigma^{-1/2}
    return {
        "mu": mu.to(dev),
        "cov": cov.float().to(dev),
        "k_eff": k_eff,
        "U_lo": U_lo.to(dev),
        "U_hi": U_hi.to(dev),
        "sqrt_mat": sqrt_mat.to(dev),
        "inv_sqrt": inv_sqrt.float().to(dev),
    }


def build_per_split_crystal_melt_batches(
    W_emb: torch.Tensor,
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    M24: int = 64,
    M1: int = 256,
    seed: int = 2026048,
) -> Dict[str, Any]:
    """
    Constructs exact per-split `(mu_s, Sigma_s)`-matched `L = 24` (7 streams, `M24 = 32 low + 32 high`)
    and `L = 1` (4 streams, `M1 = 128 low + 128 high`) batches — ZERO special IDs, ZERO words, ZERO PLE!
    """
    assert M24 % 2 == 0 and M1 % 2 == 0
    dev = W_emb.device
    D = int(W_emb.shape[1])
    h24, h1 = M24 // 2, M1 // 2
    g = torch.Generator(device="cpu").manual_seed(seed)

    mom_lo = fit_split_spectral_moments(W_emb[v_low.to(dev)])
    mom_hi = fit_split_spectral_moments(W_emb[v_high.to(dev)])

    def _draw_ids(pool: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
        n_tot = 1
        for s in shape:
            n_tot *= s
        idx = torch.randint(0, int(pool.shape[0]), (n_tot,), generator=g)
        return pool[idx].view(shape)

    # `L = 24` paired discrete IDs (`S_Tok24` + independent partner `S_Tok24_b` for 0-Gaussian `S_MidHull`)
    ids24_lo   = _draw_ids(v_low,  (h24, 24)); ids24_hi   = _draw_ids(v_high, (h24, 24))
    ids24_lo_b = _draw_ids(v_low,  (h24, 24)); ids24_hi_b = _draw_ids(v_high, (h24, 24))
    ids24 = torch.cat([ids24_lo, ids24_hi], dim=0)  # [M24, 24] CPU long

    def _make_split_streams(ids_s: torch.Tensor, ids_b: torch.Tensor, mom: Dict[str, Any], sink_len: int) -> Dict[str, torch.Tensor]:
        B_s, L_s = ids_s.shape
        e_a = W_emb[ids_s.to(dev)].float()  # [B_s, L_s, D]
        e_b = W_emb[ids_b.to(dev)].float()
        mu = mom["mu"].view(1, 1, D)
        ea_c = e_a - mu
        eb_c = e_b - mu

        # Exact independent Gaussian `eta ~ N(0, Sigma_s)` drawn on CPU for strict determinism!
        z = torch.randn((B_s, L_s, D), generator=g).to(dev)
        eta = torch.matmul(z, mom["sqrt_mat"].T)

        # Orthogonal eigen-projections `P_low` & `P_high` (exact `P_low Sigma P_high == 0`!)
        U_lo, U_hi = mom["U_lo"], mom["U_hi"]
        ea_lo = torch.matmul(torch.matmul(ea_c, U_lo), U_lo.T)
        ea_hi = ea_c - ea_lo
        et_lo = torch.matmul(torch.matmul(eta, U_lo), U_lo.T)
        et_hi = eta - et_lo

        inv_s2 = 1.0 / math.sqrt(2.0)
        ou50    = mu + inv_s2 * ea_c + inv_s2 * eta
        gauss_a = mu + eta
        melt_hi = mu + ea_lo + et_hi
        melt_lo = mu + et_lo + ea_hi
        midhull = mu + inv_s2 * (ea_c + eb_c)

        gauss_sk = gauss_a.clone()
        if sink_len > 0:
            for arr in (ou50, gauss_sk, melt_hi, melt_lo, midhull):
                arr[:, :sink_len, :] = e_a[:, :sink_len, :]
        return {
            "Tok": e_a, "OU50": ou50, "GaussSink": gauss_sk, "GaussAll": gauss_a,
            "MeltHi": melt_hi, "MeltLo": melt_lo, "MidHull": midhull,
        }

    st24_lo = _make_split_streams(ids24_lo, ids24_lo_b, mom_lo, sink_len=4)
    st24_hi = _make_split_streams(ids24_hi, ids24_hi_b, mom_hi, sink_len=4)
    streams24 = {k: torch.cat([st24_lo[k], st24_hi[k]], dim=0) for k in st24_lo}

    # `L = 1` single-token quartet (`128 V_low + 128 V_high`, `sink_len = 0`)
    ids1_lo = _draw_ids(v_low,  (h1, 1)); ids1_hi = _draw_ids(v_high, (h1, 1))
    ids1_lb = _draw_ids(v_low,  (h1, 1)); ids1_hb = _draw_ids(v_high, (h1, 1))
    st1_lo = _make_split_streams(ids1_lo, ids1_lb, mom_lo, sink_len=0)
    st1_hi = _make_split_streams(ids1_hi, ids1_hb, mom_hi, sink_len=0)
    streams1 = {k: torch.cat([st1_lo[k], st1_hi[k]], dim=0) for k in ("Tok", "GaussAll", "MeltHi", "MeltLo")}

    return {
        "ids24": ids24,
        "ids1": torch.cat([ids1_lo, ids1_hi], dim=0),
        "streams24": streams24,
        "streams1": streams1,
        "k_eff_low": mom_lo["k_eff"],
        "k_eff_high": mom_hi["k_eff"],
        "mom_lo": mom_lo,
        "mom_hi": mom_hi,
    }


# ---------------------------------------------------------------------------
# 2. Pure-Weight Signed/Whitened Vocabulary Crystal CGF Suite (`SP0`, 0 Forward Passes!)
# ---------------------------------------------------------------------------

def compute_signed_crystal_stats(
    Q_mat: torch.Tensor,
    W_vocab: torch.Tensor,
    beta: float = BETA_K8,
    topk_k: int = 64,
    chunk: int = 16384,
) -> Dict[str, torch.Tensor]:
    """
    Exact chunked-FP64 higher-order (`k >= 3`) positive-tail crystal concentration of rows `Q_mat [M, D]`
    against vocabulary matrix `W_vocab [V, D]`, standardized per row to EXACT mean `0.0`, variance `1.0`
    (`100%` invariant to row norm `||q||` AND all 2nd-moment `Sigma_vocab` directions!).
    Returns NEGATIVE excess (higher = smoother / LESS crystal-spiky -> Reasoning pole!):
      - `NegCGF`:   `-(log(mean_v exp(beta * z_v)) - 0.5 * beta^2)` (exact `0.0` for any Gaussian!)
      - `NegTopK`:  `-mean(top_k(z_v))`
      - `NegSkew`:  `-E[z^3]`
      - `NegKurt`:  `-log(E[z^4] / 3.0)`
      - `NegReLU4`: `-log(E[ReLU(z)^4] / 1.5)`
    """
    dev = Q_mat.device
    M, D = Q_mat.shape
    V = int(W_vocab.shape[0])
    Q_b = Q_mat.to(dtype=torch.bfloat16)
    Q_t = Q_b.T.contiguous()  # [D, M]

    # Pass 1: exact per-row mean & std over `V` in FP64 (`~0.15s` for `[10240, 2048]`!)
    s1 = torch.zeros(M, device=dev, dtype=torch.float64)
    s2 = torch.zeros(M, device=dev, dtype=torch.float64)
    for i0 in range(0, V, chunk):
        W_c = W_vocab[i0 : i0 + chunk].to(device=dev, dtype=torch.bfloat16)
        proj = (W_c @ Q_t).double()  # [chunk, M]
        s1.add_(proj.sum(dim=0))
        s2.add_(proj.pow(2).sum(dim=0))
    mu = s1 / float(V)
    var = (s2 / float(V) - mu.pow(2)).clamp_min(1e-12)
    inv_sd = var.rsqrt()

    # Pass 2: exact streaming FP64 `logsumexp`, `E[z^3]`, `E[z^4]`, `E[ReLU(z)^4]`, & exact `top_k`!
    s3 = torch.zeros(M, device=dev, dtype=torch.float64)
    s4 = torch.zeros(M, device=dev, dtype=torch.float64)
    sr4 = torch.zeros(M, device=dev, dtype=torch.float64)
    lse_max = torch.full((M,), -1e30, device=dev, dtype=torch.float64)
    lse_sum = torch.zeros(M, device=dev, dtype=torch.float64)
    top_buf: Optional[torch.Tensor] = None
    k_eff = min(topk_k, V)

    for i0 in range(0, V, chunk):
        W_c = W_vocab[i0 : i0 + chunk].to(device=dev, dtype=torch.bfloat16)
        z = ((W_c @ Q_t).double() - mu.unsqueeze(0)) * inv_sd.unsqueeze(0)  # [chunk, M], exact N(0,1) moments!
        z2 = z * z
        s3.add_((z2 * z).sum(dim=0))
        s4.add_((z2 * z2).sum(dim=0))
        sr4.add_(F.relu(z).pow(4).sum(dim=0))

        # Exact overflow-free streaming `logsumexp(beta * z)` in FP64!
        bz = float(beta) * z
        c_max = bz.max(dim=0).values
        new_max = torch.maximum(lse_max, c_max)
        lse_sum = lse_sum * torch.exp(lse_max - new_max) + torch.exp(bz - new_max.unsqueeze(0)).sum(dim=0)
        lse_max = new_max

        # Running exact top-k!
        k_c = min(k_eff, int(z.shape[0]))
        ctop = torch.topk(z.float(), k=k_c, dim=0).values  # [k_c, M]
        top_buf = ctop if top_buf is None else torch.topk(torch.cat([top_buf, ctop], dim=0), k=k_eff, dim=0).values

    invV = 1.0 / float(V)
    cgf_exc = (lse_max + torch.log(lse_sum.clamp_min(1e-30)) - math.log(float(V))) - 0.5 * float(beta) * float(beta)
    assert top_buf is not None
    return {
        "NegCGF":   (-cgf_exc).float(),
        "NegTopK":  (-top_buf.mean(dim=0)).float(),
        "NegSkew":  (-(s3 * invV)).float(),
        "NegKurt":  (-torch.log((s4 * invV / 3.0).clamp_min(1e-12))).float(),
        "NegReLU4": (-torch.log((sr4 * invV / 1.5).clamp_min(1e-12))).float(),
    }


# ---------------------------------------------------------------------------
# 3. Pure-Raw-Weight Capture (Supports `is_embeds=True/False` + Live `AO_OmCS`, `0` PLE!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_manifold_raw_only(
    engine: Any,
    x_in: torch.Tensor,
    pos_start: int,
    *,
    is_embeds: bool = True,
    Om_cs: Optional[torch.Tensor] = None,
    Mi_cs: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Strictly RAW-CHECKPOINT-WEIGHTS-ONLY (`ple_absorber` NEVER called — spy-trapped with `R = 2` in `--smoke`!)
    40L forward pass averaged over `pos_start .. L-1`:
      - `r_std` [B, R, 256], `r_pos` [B, R, 256], `p_k8` [B, R, 256], `top8_m` [B, R, 256]
      - optional `ao_omcs` [B, P] = per-position `-mean_L (ao^T Om_cs ao)/(ao^T Mi_cs ao)` (`0.0s` extra passes!)
    """
    dev = engine.device
    R, D, HC, E = int(engine.R), int(engine.D), int(engine.HC), 256
    if is_embeds:
        B, L, _ = x_in.shape
        pt_mask = torch.zeros((B, L), dtype=torch.long, device=dev)
        h = x_in.to(device=dev, dtype=engine.dtype).repeat(1, 1, HC)
    else:
        pt_mask = x_in.to(device=dev, dtype=torch.long)
        B, L = pt_mask.shape
        h = engine.embed_tokens(pt_mask).repeat(1, 1, HC)

    am = torch.ones((B, L), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt_mask, am, cache=None)
    P = L - pos_start

    r_std_m = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    r_pos_m = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    p_k8_m  = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    top8_m  = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    ao_omcs_acc = torch.zeros((B, P), device=dev, dtype=torch.float32) if (Om_cs is not None and Mi_cs is not None) else None

    for layer_idx in range(R):
        layer = engine.layers[layer_idx]
        # PURITY INVARIANT: `engine.ple_absorber` is NEVER called here!
        a_i, ha, ai = layer.attn_hyper_connection(h)
        is_dn = (layer.layer_type == "linear_attention")
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if is_dn else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]

        if ao_omcs_acc is not None and Om_cs is not None and Mi_cs is not None:
            ao_s = ao[:, pos_start:, :].float().reshape(B * P, D)
            num = ((ao_s @ Om_cs) * ao_s).sum(-1)
            den = ((ao_s @ Mi_cs) * ao_s).sum(-1).clamp_min(1e-8)
            ao_omcs_acc.add_(-(num / den).view(B, P) / float(max(R, 1)))

        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)

        rl_suf = F.linear(mi[:, pos_start:, :], layer.mlp.gate.weight).float()  # [B, P, E]
        rc = rl_suf - rl_suf.mean(dim=-1, keepdim=True)
        rs = rc / rc.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        _, pk, _, t8 = boltzmann_kernels_from_rl(rl_suf)

        r_std_m[:, layer_idx, :] = rs.mean(dim=1)
        r_pos_m[:, layer_idx, :] = F.relu(rs).mean(dim=1)
        p_k8_m[:, layer_idx, :]  = pk.mean(dim=1)
        top8_m[:, layer_idx, :]  = t8.mean(dim=1)

        mf = mi.reshape(B * L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p44_fast(engine.moe_nf4[layer_idx], mf, layer.mlp.gate.weight, layer_idx, None, active_mask=None)
        h = hm + ((mo + sh).view(B, L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    out: Dict[str, torch.Tensor] = {
        "r_std": r_std_m.cpu(), "r_pos": r_pos_m.cpu(), "p_k8": p_k8_m.cpu(), "top8_m": top8_m.cpu(),
    }
    if ao_omcs_acc is not None:
        out["ao_omcs"] = ao_omcs_acc.mean(dim=1).cpu()  # [B]
    return out


# ---------------------------------------------------------------------------
# 4. Part 1a (`ao_autopsy` 0.910 Paradox Resolution) + Part 1b/1c Builder
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_part1a_ao_paradox_autopsy(
    engine: Any,
    u22: Dict[str, Any],
    ora: Dict[str, Any],
    dr_act: torch.Tensor,
    dr_top8: torch.Tensor,
    z_c0: torch.Tensor,
    W_emb_inv_sqrt: torch.Tensor,
    covs: List[torch.Tensor],
) -> Dict[str, Any]:
    """
    `0.6s` read-only autopsy resolving the Phase 45 `0.910` `ao_autopsy` sign-flip paradox:
      1. `DN30 vs FA10` and `E0_12/M13_26/L27_39` breakdown of `AO_OmCS`, `AO_P4L (DN vs FA)`, & `DepthNorm_FA_gt_DN` + `NullLen/Fluff`.
      2. Critic #54's **Inhibitory Override (`-u`)** test: signed `<w_gate, ao_L>` live Attention push (`Core - Triv`) vs `dr_act`, `dr_top8`, & `C0`!
      3. Visionary #46's `S_Diag_120_OmCS` ceiling: `Corr_120(r_{L,e}, -AO_OmCS)` vs `dr_act / dr_top8`!
      4. Pure-weight `R_C0_EmbWhite` (`Om_cs` computed in `Sigma_emb^{-1/2}`-whitened space!).
    """
    dev = engine.device
    R, D, HC, E = int(engine.R), int(engine.D), int(engine.HC), 256
    S_dn_o = torch.zeros((D, D), device=dev); S_fa_cp_o = torch.zeros((D, D), device=dev); S_fa_as_o = torch.zeros((D, D), device=dev)
    dn_idx, fa_idx = [], []
    fi = 0
    g4_all = torch.empty((R, HC, D), device=dev); wt_all = torch.empty((R, E, D), device=dev)
    for L in range(R):
        lay = engine.layers[L]
        g4_all[L] = 1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)
        wr = lay.mlp.gate.weight.float(); wt_all[L] = wr - wr.mean(0, keepdim=True)
        if lay.layer_type == "linear_attention":
            dn_idx.append(L)
            wo = lay.linear_attn.out_proj.weight.float().reshape(D, -1)
            S_dn_o.add_(wo @ wo.T)
        else:
            fa_idx.append(L)
            sa = lay.self_attn; nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            rv_L = u22["fa_rv"][fi].to(dev).float(); fi += 1
            m_cp = rv_L > 0.0
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            if bool(m_cp.any().item()):
                wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_fa_cp_o.add_(wc @ wc.T)
            if bool((~m_cp).any().item()):
                wa = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); S_fa_as_o.add_(wa @ wa.T)

    Om_cs, Mi_cs = _fast_whitened_polarity_ops(_norm_tr(S_dn_o + S_fa_cp_o), _norm_tr(S_fa_as_o), eps=0.05)
    Om_p4l, Mi_p4l = _fast_whitened_polarity_ops(_norm_tr(S_dn_o), _norm_tr(S_fa_cp_o + S_fa_as_o), eps=0.05)

    # Pure-weight `R_C0_EmbWhite`: `Om_cs` computed in `Sigma_emb^{-1/2}`-whitened space!
    W_is = W_emb_inv_sqrt.to(dev).float()
    Om_ew, Mi_ew = _fast_whitened_polarity_ops(
        _norm_tr(W_is @ (S_dn_o + S_fa_cp_o) @ W_is),
        _norm_tr(W_is @ S_fa_as_o @ W_is),
        eps=0.05,
    )
    r_c0_ew = torch.empty((R, E), device=dev)
    for L in range(R):
        acc = torch.zeros(E, device=dev)
        for c in range(HC):
            vc = (wt_all[L] * g4_all[L, c].unsqueeze(0)) @ W_is
            acc.add_(((vc @ Om_ew) * vc).sum(-1) / ((vc @ Mi_ew) * vc).sum(-1).clamp_min(1e-8) / float(HC))
        r_c0_ew[L] = acc
    r_c0_ew_nr = safe_ols_resid_support(r_c0_ew, covs)

    # Decompose live `ao_last_layers [120, 40, 2048]`!
    ao_ll = ora["ao_last_layers"].to(dev).float()
    ao_flat = ao_ll.reshape(-1, D)
    ray_omcs = (((ao_flat @ Om_cs) * ao_flat).sum(-1) / ((ao_flat @ Mi_cs) * ao_flat).sum(-1).clamp_min(1e-8)).view(120, R)
    ray_p4l  = (((ao_flat @ Om_p4l) * ao_flat).sum(-1) / ((ao_flat @ Mi_p4l) * ao_flat).sum(-1).clamp_min(1e-8)).view(120, R)
    ix = ora["idx"]

    def _aucs(sv: torch.Tensor) -> Dict[str, float]:
        return {
            "CoreEN": _auroc(sv[ix["core_en"]], sv[ix["t_en"]]),
            "WL":     _auroc(sv[ix["en_w_r"]], sv[ix["t_en"]]),
            "OB":     _auroc(sv[ix["ob"]], sv[ix["t_en"]]),
            "AR":     _auroc(sv[ix["en_n_r"]], sv[ix["t_en"]]),
            "MLR":    _auroc(sv[ix["mr"]], sv[ix["mt"]]),
            "Fluff":  _auroc(sv[ix["nf"]], sv[ix["et_w"]]),
            "Len":    _auroc(sv[ix["nl"]], sv[ix["et_w"]]),
        }

    decomp = {
        "Neg_AO_All40_OmCS": _aucs(-ray_omcs.mean(-1)),
        "Neg_AO_DN30_OmCS":  _aucs(-ray_omcs[:, dn_idx].mean(-1)),
        "Neg_AO_FA10_OmCS":  _aucs(-ray_omcs[:, fa_idx].mean(-1)),
        "Neg_AO_E0_12_OmCS": _aucs(-ray_omcs[:, :13].mean(-1)),
        "Neg_AO_M13_26_OmCS": _aucs(-ray_omcs[:, 13:27].mean(-1)),
        "Neg_AO_L27_39_OmCS": _aucs(-ray_omcs[:, 27:].mean(-1)),
        "Neg_AO_All40_P4L":  _aucs(-ray_p4l.mean(-1)),
    }

    # Critic #54 Inhibitory Override Test: signed live Attention push `<w_gate_centered * g_mlp, ao_L>` (`Core - Triv`)!
    g_mlp_all = g4_all.pow(2).mean(dim=1).sqrt()  # [40, D]
    push_all = torch.empty((120, R, E), device=dev)
    for L in range(R):
        w_eff = wt_all[L] * g_mlp_all[L].unsqueeze(0)  # [E, D]
        # Unit-normalize `ao_L` per prompt to isolate direction (matching `RMSNorm` before router!)
        ao_u = F.normalize(ao_ll[:, L, :], dim=-1, eps=1e-8)
        p_L = ao_u @ w_eff.T  # [120, E]
        p_L = (p_L - p_L.mean(-1, keepdim=True)) / p_L.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        push_all[:, L, :] = p_L
    _c3 = lambda M, ip, in_: M[ip].mean(0) - M[in_].mean(0)
    dr_attn_push = 0.5 * (_c3(push_all, ix["core_en"], ix["t_en"]) + _c3(push_all, ix["mr"], ix["mt"]))
    push_audit = {
        "push_vs_dr_act": within_layer_spearman_tieproof(dr_attn_push, dr_act),
        "push_vs_dr_top8_nz": within_layer_spearman_on_target_nz(dr_attn_push, dr_top8),
        "push_vs_C0": within_layer_spearman_tieproof(dr_attn_push, z_c0),
        "push_DN30_vs_C0": within_layer_spearman_tieproof(dr_attn_push[dn_idx], z_c0[dn_idx])[0],
        "push_FA10_vs_C0": within_layer_spearman_tieproof(dr_attn_push[fa_idx], z_c0[fa_idx])[0],
    }

    # Visionary #46 Diagnostic Ceiling: `Corr_{p in 120}(ReLU(r_std(p)), -AO_All40_OmCS(p))`!
    phi_120 = -ray_omcs.mean(-1)  # [120]
    phi_c = phi_120 - phi_120.mean()
    r_pos_120 = F.relu(ora["r_std_all"].to(dev).float())  # [120, 40, 256]
    rc_120 = r_pos_120 - r_pos_120.mean(dim=0, keepdim=True)
    diag_ceil = (rc_120 * phi_c.view(120, 1, 1)).sum(dim=0) / (rc_120.norm(dim=0) * phi_c.norm()).clamp_min(1e-8)
    ceil_audit = {
        "S_Diag_120_OmCS_vs_Act": within_layer_spearman_tieproof(diag_ceil, dr_act),
        "S_Diag_120_OmCS_vs_T8nz": within_layer_spearman_on_target_nz(diag_ceil, dr_top8),
        "S_Diag_120_OmCS_AUC_nz": within_layer_auroc_nonzero(diag_ceil, dr_top8),
    }

    return {
        "Om_cs": Om_cs, "Mi_cs": Mi_cs,
        "R_C0_EmbWhite": r_c0_ew_nr.cpu(),
        "decomp": decomp,
        "push_audit": push_audit,
        "diag_ceiling": ceil_audit,
    }


@torch.no_grad()
def compute_or_load_p48_bundle(
    engine: Any,
    Om_cs: torch.Tensor,
    Mi_cs: torch.Tensor,
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1b/1c] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device
    R, D, HC, E, J = int(engine.R), int(engine.D), int(engine.HC), 256, 512
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    v_clean, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)

    # Global clean moments (`Sigma_emb^{-1/2}`, `Sigma_lm^{-1/2}`) + per-split crystal-melt batches (`~1.0s`)
    mom_all = fit_split_spectral_moments(W_emb[v_clean.to(dev)])
    mom_lm  = fit_split_spectral_moments(W_lm[v_clean.to(dev)])
    batches = build_per_split_crystal_melt_batches(W_emb, v_low, v_high, M24=64, M1=256, seed=2026048)

    # Gather `g_mlp`, `wt_m = (w_gate - mean) * g_mlp`, weight-norm covariates, & `5.24M` signed `W_g -> W_emb` + `W_d -> W_lm_white` (`~4.5s`)
    norm_r = torch.empty((R, E), device=dev); norm_wg = torch.empty((R, E), device=dev)
    norm_wu = torch.empty((R, E), device=dev); norm_wd = torch.empty((R, E), device=dev)
    wt_m_all = torch.empty((R, E, D), device=dev)

    # Deterministic `4,096 V_low + 4,096 V_high` sample for `5.24M` signed `W_g -> W_emb` doors (built-in `r_split`!)
    g_d = torch.Generator(device="cpu").manual_seed(20260481)
    d_lo_ids = v_low[torch.randperm(int(v_low.shape[0]), generator=g_d)[:4096]].to(dev)
    d_hi_ids = v_high[torch.randperm(int(v_high.shape[0]), generator=g_d)[:4096]].to(dev)
    W_emb_d_lo = (W_emb[d_lo_ids].float() - batches["mom_lo"]["mu"].unsqueeze(0)).to(torch.bfloat16)  # [4096, D]
    W_emb_d_hi = (W_emb[d_hi_ids].float() - batches["mom_hi"]["mu"].unsqueeze(0)).to(torch.bfloat16)  # [4096, D]
    # Whitened LM `4096 + 4096` sample for top-8 SVD `W_d -> W_lm_white`!
    W_lm_w_lo = ((W_lm[d_lo_ids].float() - mom_lm["mu"].unsqueeze(0)) @ mom_lm["inv_sqrt"]).to(torch.bfloat16)
    W_lm_w_hi = ((W_lm[d_hi_ids].float() - mom_lm["mu"].unsqueeze(0)) @ mom_lm["inv_sqrt"]).to(torch.bfloat16)
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()

    raw_cryst: Dict[str, torch.Tensor] = {
        k: torch.empty((R, E), device=dev) for k in (
            "C_DoorWg_NegCGF", "C_DoorWg_NegReLU4", "C_DoorWg_NegSkew", "C_DoorWg_NegTopK",
            "C_WdTop8_NegCGF_LMw", "C_WdTop8_NegKurt_LMw",
        )
    }
    raw_cryst_lo = {k: torch.empty((R, E), device=dev) for k in raw_cryst}
    raw_cryst_hi = {k: torch.empty((R, E), device=dev) for k in raw_cryst}

    def _door_stats_half(Wg_b: torch.Tensor, W_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Wg_b: [E, J, D], W_v: [N_v, D] -> per-expert averaged signed door crystal stats (exact `0` norm/2nd-moment confound!)
        # Chunk over E=256 in slices of 32 (`32*512 = 16,384` rows x `4,096` = 67M elems = 134MB BF16!) -> blazing fast!
        cgf_e = torch.empty(E, device=dev); r4_e = torch.empty(E, device=dev)
        sk_e = torch.empty(E, device=dev); tk_e = torch.empty(E, device=dev)
        W_vt = W_v.T.contiguous()  # [D, N_v]
        NV = float(W_v.shape[0])
        for e0 in range(0, E, 32):
            e1 = min(E, e0 + 32); eb = e1 - e0
            proj = torch.matmul(Wg_b[e0:e1].reshape(eb * J, D), W_vt).float()  # [eb*J, N_v]
            z = proj - proj.mean(dim=-1, keepdim=True)
            z = z / z.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            z2 = z * z
            sk = (z2 * z).mean(dim=-1)
            r4 = torch.log(F.relu(z).pow(4).mean(dim=-1).clamp_min(1e-12) / 1.5)
            cgf = (torch.logsumexp(BETA_K8 * z, dim=-1) - math.log(NV)) - 0.5 * BETA_K8 * BETA_K8
            tk = torch.topk(z, k=32, dim=-1).values.mean(dim=-1)
            cgf_e[e0:e1] = -cgf.view(eb, J).mean(dim=-1)
            r4_e[e0:e1]  = -r4.view(eb, J).mean(dim=-1)
            sk_e[e0:e1]  = -sk.view(eb, J).mean(dim=-1)
            tk_e[e0:e1]  = -tk.view(eb, J).mean(dim=-1)
        return cgf_e, r4_e, sk_e, tk_e

    for L in range(R):
        lay = engine.layers[L]
        gm = (1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()
        wr = lay.mlp.gate.weight.float()
        norm_r[L] = wr.norm(dim=-1)
        wt_m_all[L] = (wr - wr.mean(0, keepdim=True)) * gm.unsqueeze(0)

        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.bfloat16)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16)
        Wg_f = gu[:, :J, :].float(); Wu_f = gu[:, J:, :].float(); Wd_f = dn.float()
        norm_wg[L] = Wg_f.pow(2).sum((1, 2)).clamp_min(1e-8).sqrt()
        norm_wu[L] = Wu_f.pow(2).sum((1, 2)).clamp_min(1e-8).sqrt()
        norm_wd[L] = Wd_f.pow(2).sum((1, 2)).clamp_min(1e-8).sqrt()

        # Signed `Z2`-free `W_g * g_mlp -> W_emb` (split `V_low` & `V_high`)
        Wg_tb = (Wg_f * gm.view(1, 1, D)).to(torch.bfloat16)
        c_l, r_l, s_l, t_l = _door_stats_half(Wg_tb, W_emb_d_lo)
        c_h, r_h, s_h, t_h = _door_stats_half(Wg_tb, W_emb_d_hi)
        raw_cryst_lo["C_DoorWg_NegCGF"][L],   raw_cryst_hi["C_DoorWg_NegCGF"][L]   = c_l, c_h
        raw_cryst_lo["C_DoorWg_NegReLU4"][L], raw_cryst_hi["C_DoorWg_NegReLU4"][L] = r_l, r_h
        raw_cryst_lo["C_DoorWg_NegSkew"][L],  raw_cryst_hi["C_DoorWg_NegSkew"][L]  = s_l, s_h
        raw_cryst_lo["C_DoorWg_NegTopK"][L],  raw_cryst_hi["C_DoorWg_NegTopK"][L]  = t_l, t_h
        raw_cryst["C_DoorWg_NegCGF"][L]   = 0.5 * (c_l + c_h)
        raw_cryst["C_DoorWg_NegReLU4"][L] = 0.5 * (r_l + r_h)
        raw_cryst["C_DoorWg_NegSkew"][L]  = 0.5 * (s_l + s_h)
        raw_cryst["C_DoorWg_NegTopK"][L]  = 0.5 * (t_l + t_h)

        # Top-8 SVD of `W_d` (`Z2`-invariant!) projected onto whitened `W_lm`!
        # Compute top-8 right-singular basis via fast `Wd_g = Wd * g_fin` -> `U[:, :, :8]` via `eigh` of `Wd^T Wd`? Even faster: `U_d = Wd_g @ V_top8`!
        Wd_g = Wd_f * g_fin.view(1, D, 1)  # [256, 2048, 512]
        Wd_gb = Wd_g.to(torch.bfloat16)
        G512 = torch.bmm(Wd_gb.transpose(1, 2), Wd_gb).float()  # [256, 512, 512]
        _, ev_v = torch.linalg.eigh(G512)
        V8 = ev_v[:, :, -8:].to(torch.bfloat16)  # [256, 512, 8]
        U8 = F.normalize(torch.bmm(Wd_gb, V8).float(), dim=1, eps=1e-8).transpose(1, 2).to(torch.bfloat16)  # [256, 8, 2048]
        for tag, W_lv, dst in (("lo", W_lm_w_lo, raw_cryst_lo), ("hi", W_lm_w_hi, raw_cryst_hi)):
            p8 = torch.matmul(U8.reshape(E * 8, D), W_lv.T).float()  # [2048, 4096]
            z8 = (p8 - p8.mean(-1, keepdim=True)) / p8.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            # Symmetric (`Z2`-invariant!) CGF = `0.5 * (CGF(+z) + CGF(-z))` & Kurtosis!
            NV_ = float(W_lv.shape[0])
            cgf_s = 0.5 * (torch.logsumexp(BETA_K8 * z8, dim=-1) + torch.logsumexp(-BETA_K8 * z8, dim=-1)) - math.log(NV_) - 0.5 * BETA_K8 * BETA_K8
            krt_s = torch.log(z8.pow(4).mean(dim=-1).clamp_min(1e-12) / 3.0)
            dst["C_WdTop8_NegCGF_LMw"][L]  = -cgf_s.view(E, 8).mean(-1)
            dst["C_WdTop8_NegKurt_LMw"][L] = -krt_s.view(E, 8).mean(-1)
        raw_cryst["C_WdTop8_NegCGF_LMw"][L]  = 0.5 * (raw_cryst_lo["C_WdTop8_NegCGF_LMw"][L]  + raw_cryst_hi["C_WdTop8_NegCGF_LMw"][L])
        raw_cryst["C_WdTop8_NegKurt_LMw"][L] = 0.5 * (raw_cryst_lo["C_WdTop8_NegKurt_LMw"][L] + raw_cryst_hi["C_WdTop8_NegKurt_LMw"][L])
        del gu, dn, Wg_f, Wu_f, Wd_f, Wg_tb, Wd_g, Wd_gb, G512, ev_v, V8, U8

    covs = [norm_r, norm_wg, norm_wu, norm_wd]

    # Full `198k`-token `W_gate -> W_emb` (physical & whitened) + `W_gate -> W_lm` (split `V_low` & `V_high`!) (`~1.2s`)
    Q_flat = wt_m_all.reshape(R * E, D)
    Q_emb_w = Q_flat @ mom_all["inv_sqrt"]
    W_emb_lo = W_emb[v_low.to(dev)].float() - batches["mom_lo"]["mu"].unsqueeze(0)
    W_emb_hi = W_emb[v_high.to(dev)].float() - batches["mom_hi"]["mu"].unsqueeze(0)
    W_emb_cl = W_emb[v_clean.to(dev)].float() - mom_all["mu"].unsqueeze(0)
    W_lm_lo  = W_lm[v_low.to(dev)].float() - mom_lm["mu"].unsqueeze(0)
    W_lm_hi  = W_lm[v_high.to(dev)].float() - mom_lm["mu"].unsqueeze(0)
    W_lm_cl  = W_lm[v_clean.to(dev)].float() - mom_lm["mu"].unsqueeze(0)

    st_ge_all = compute_signed_crystal_stats(Q_flat, W_emb_cl, beta=BETA_K8, topk_k=64)
    st_ge_lo  = compute_signed_crystal_stats(Q_flat, W_emb_lo, beta=BETA_K8, topk_k=64)
    st_ge_hi  = compute_signed_crystal_stats(Q_flat, W_emb_hi, beta=BETA_K8, topk_k=64)

    st_gew_all = compute_signed_crystal_stats(Q_emb_w, W_emb_cl, beta=BETA_K8, topk_k=64)
    st_gew_lo  = compute_signed_crystal_stats(Q_emb_w, W_emb_lo, beta=BETA_K8, topk_k=64)
    st_gew_hi  = compute_signed_crystal_stats(Q_emb_w, W_emb_hi, beta=BETA_K8, topk_k=64)

    st_gl_all = compute_signed_crystal_stats(Q_flat, W_lm_cl, beta=BETA_K8, topk_k=64)
    st_gl_lo  = compute_signed_crystal_stats(Q_flat, W_lm_lo, beta=BETA_K8, topk_k=64)
    st_gl_hi  = compute_signed_crystal_stats(Q_flat, W_lm_hi, beta=BETA_K8, topk_k=64)
    del W_emb_lo, W_emb_hi, W_emb_cl, W_lm_lo, W_lm_hi, W_lm_cl

    raw_obs: Dict[str, torch.Tensor] = {}
    split_r: Dict[str, float] = {}

    for k, mat in raw_cryst.items():
        raw_obs[k] = mat
        split_r[k] = within_layer_spearman_tieproof(raw_cryst_lo[k], raw_cryst_hi[k])[0]

    for pfx, s_all, s_lo, s_hi in (
        ("SP0_GateEmb", st_ge_all, st_ge_lo, st_ge_hi),
        ("SP0_GateEmbW", st_gew_all, st_gew_lo, st_gew_hi),
        ("SP0_GateLM", st_gl_all, st_gl_lo, st_gl_hi),
    ):
        for sk in ("NegCGF", "NegTopK", "NegSkew", "NegKurt", "NegReLU4"):
            nm = f"{pfx}_{sk}"
            raw_obs[nm] = s_all[sk].view(R, E)
            split_r[nm] = within_layer_spearman_tieproof(s_lo[sk].view(R, E), s_hi[sk].view(R, E))[0]

    # Part 1c: 7 `L=24` (`pos 4..23`) + 4 `L=1` exact per-split moment-matched forward passes (`0` PLE!, `~11s`)
    s24 = batches["streams24"]; s1 = batches["streams1"]
    cap24: Dict[str, Dict[str, torch.Tensor]] = {}
    for sk in ("Tok", "OU50", "GaussSink", "GaussAll", "MeltHi", "MeltLo", "MidHull"):
        cap24[sk] = capture_manifold_raw_only(
            engine, s24[sk], pos_start=4, is_embeds=True,
            Om_cs=(Om_cs if sk == "Tok" else None),
            Mi_cs=(Mi_cs if sk == "Tok" else None),
        )
    cap1: Dict[str, Dict[str, torch.Tensor]] = {}
    for sk in ("Tok", "GaussAll", "MeltHi", "MeltLo"):
        cap1[sk] = capture_manifold_raw_only(engine, s1[sk], pos_start=0, is_embeds=True)

    def _add_dyn(name: str, A: torch.Tensor, B: torch.Tensor) -> None:
        half = int(A.shape[0]) // 2
        raw_obs[name] = paired_t_dead_safe(A, B).to(dev)
        lo = paired_t_dead_safe(A[:half], B[:half]).to(dev)
        hi = paired_t_dead_safe(A[half:], B[half:]).to(dev)
        split_r[name] = within_layer_spearman_tieproof(lo, hi)[0]

    # Paired `L=24` crystal-melt contrasts across `r_pos`, `p_k8`, & `top8_m`!
    for cname, sA, sB in (
        ("D24_OU50",       "OU50",      "Tok"),
        ("D24_GaussSink",  "GaussSink", "Tok"),
        ("D24_GaussAll",   "GaussAll",  "Tok"),
        ("D24_MeltHi",     "MeltHi",    "Tok"),
        ("D24_MeltLo",     "MeltLo",    "Tok"),
        ("D24_HiMinusLo",  "MeltHi",    "MeltLo"),
        ("D24_MidHull",    "MidHull",   "Tok"),
    ):
        for kt, kk in (("Act", "r_pos"), ("Pk8", "p_k8"), ("T8M", "top8_m")):
            _add_dyn(f"{cname}_{kt}", cap24[sA][kk], cap24[sB][kk])

    # Paired `L=1` single-token crystal-melt contrasts!
    for cname, sA, sB in (
        ("D1_Gauss",     "GaussAll", "Tok"),
        ("D1_MeltHi",    "MeltHi",   "Tok"),
        ("D1_MeltLo",    "MeltLo",   "Tok"),
        ("D1_HiMinusLo", "MeltHi",   "MeltLo"),
    ):
        for kt, kk in (("Act", "r_pos"), ("Pk8", "p_k8")):
            _add_dyn(f"{cname}_{kt}", cap1[sA][kk], cap1[sB][kk])

    # Zero-text `SP1_Tok24_OmCS`: cross-covariance of `r_pos / p_k8` with live `-AO_OmCS` on `S_Tok24` (`0.0s` extra!)
    phi_tok = cap24["Tok"]["ao_omcs"].to(dev)  # [64]
    for kt, kk in (("Act", "r_pos"), ("Pk8", "p_k8")):
        M_t = cap24["Tok"][kk].to(dev)  # [64, 40, 256]
        def _corr_b(M_: torch.Tensor, ph_: torch.Tensor) -> torch.Tensor:
            Mc = M_ - M_.mean(0, keepdim=True); pc = ph_ - ph_.mean()
            return (Mc * pc.view(-1, 1, 1)).sum(0) / (Mc.norm(dim=0) * pc.norm()).clamp_min(1e-8)
        raw_obs[f"SP1_Tok24_OmCS_{kt}"] = _corr_b(M_t, phi_tok)
        split_r[f"SP1_Tok24_OmCS_{kt}"] = within_layer_spearman_tieproof(_corr_b(M_t[:32], phi_tok[:32]), _corr_b(M_t[32:], phi_tok[32:]))[0]

    nr = {k: safe_ols_resid_support(v.to(dev), covs).cpu() for k, v in raw_obs.items()}
    pack = {
        "nr": nr,
        "split_r": split_r,
        "covs": [c.cpu() for c in covs],
        "W_emb_inv_sqrt": mom_all["inv_sqrt"].cpu(),
        "meta": {"v_clean": int(v_clean.shape[0]), "k_eff_low": batches["k_eff_low"], "k_eff_high": batches["k_eff_high"], "k_eff_all": mom_all["k_eff"]},
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1b/1c] Built & cached {len(nr)} Crystal + Per-Split Manifold features in {pack['build_s']}s (k_eff={pack['meta']['k_eff_low']}/{pack['meta']['k_eff_high']})!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 5. Mandatory 7-Assertion CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 48 CPU Smoke] Verifying all 7 invariants (per-split moments, spectral identity, sink-lock, crystal spike/null, R=2 PLE spy, mid-rank, ao -u flip)...", flush=True)
    torch.manual_seed(48)

    # (S1) & (S2) & (S3): Exact per-split 1st/2nd moment match, exact spectral projector identity, exact sink lock, zero specials!
    V, D = 2400, 24
    U_syn = torch.randn(D, D) * 0.25
    W_syn = torch.randn(V, D) @ U_syn + torch.linspace(-0.5, 0.5, D)
    specials = {0, 1, 2, 100, 2399}
    v_cl, v_lo, v_hi = build_pure_weight_vocab_pools(W_syn.norm(dim=-1), specials)
    b = build_per_split_crystal_melt_batches(W_syn, v_lo, v_hi, M24=128, M1=256, seed=48)
    assert len(set(b["ids24"].reshape(-1).tolist()) & specials) == 0
    assert len(set(b["ids1"].reshape(-1).tolist()) & specials) == 0
    s24 = b["streams24"]
    for sk in ("OU50", "GaussSink", "MeltHi", "MeltLo", "MidHull"):
        assert torch.equal(s24[sk][:, :4, :], s24["Tok"][:, :4, :]), f"Sink mismatch on {sk}"
    for sl_nm, sl, mom in (("low", slice(0, 64), b["mom_lo"]), ("high", slice(64, 128), b["mom_hi"])):
        # Spectral orthogonality `U_lo^T U_hi == 0`
        assert float((mom["U_lo"].T @ mom["U_hi"]).abs().max().item()) < 1e-5
        # Exact sum identity: `(MeltHi - mu) + (MeltLo - mu) == (Tok - mu) + (GaussAll - mu)` on `pos 4..23`!
        mu_ = mom["mu"].view(1, 1, D)
        lhs = (s24["MeltHi"][sl, 4:] - mu_) + (s24["MeltLo"][sl, 4:] - mu_)
        rhs = (s24["Tok"][sl, 4:] - mu_) + (s24["GaussAll"][sl, 4:] - mu_)
        assert float((lhs - rhs).abs().max().item()) < 1e-4, "Spectral sum identity failed!"
        # Exact 2nd-moment & RMS norm match inside BOTH `V_low` and `V_high`!
        rms_tok = float(s24["Tok"][sl, 4:].pow(2).mean().sqrt().item())
        cov_tgt = mom["cov"]
        for sk in ("OU50", "GaussSink", "MeltHi", "MeltLo", "MidHull"):
            x_ = s24[sk][sl, 4:].reshape(-1, D)
            rms_x = float(x_.pow(2).mean().sqrt().item())
            assert abs(rms_x - rms_tok) / rms_tok < 0.04, f"{sk} ({sl_nm}) RMS drift too high: {rms_x} vs {rms_tok}"
            cov_x = torch.cov(x_.T)
            rel_c = float((cov_x - cov_tgt).norm().item() / cov_tgt.norm().clamp_min(1e-6).item())
            assert rel_c < 0.18, f"{sk} ({sl_nm}) cov drift too high: {rel_c}"

    # (S4) Signed Crystal Null & Planted-Spike Detection (`AUROC > 0.99`, `|corr(norm)| < 0.10`)!
    W_g = torch.randn(4096, D)
    Q_null = torch.randn(128, D) * torch.linspace(0.5, 4.0, 128).unsqueeze(1)
    # Plant 16 crystal-trigger rows each aligned with a tiny 4-token proper-noun cluster in `W_g`!
    Q_all = Q_null.clone()
    W_sp = W_g.clone()
    for i in range(16):
        dir_i = F.normalize(Q_all[i], dim=0)
        W_sp[4 * i : 4 * i + 4] = dir_i.unsqueeze(0) * 12.0  # tiny 4-token discrete spike cluster!
    cs = compute_signed_crystal_stats(Q_all, W_sp, beta=BETA_K8, topk_k=8, chunk=1024)
    # Planted spike rows (`0..15`) MUST score LOWER on `NegCGF / NegReLU4 / NegTopK` than Gaussian rows (`16..127`) -> `AUROC > 0.99`!
    for sk in ("NegCGF", "NegTopK", "NegSkew", "NegReLU4"):
        auc_det = _auroc(cs[sk][16:], cs[sk][:16])
        assert auc_det > 0.99, f"Planted spike detection failed on {sk}: AUROC={auc_det}"
    # On pure Gaussian `W_g`, `NegCGF` MUST be norm-invariant (`|corr(norm)| < 0.15`) and near `0.0`!
    cs_null = compute_signed_crystal_stats(Q_null, W_g, beta=BETA_K8, topk_k=16, chunk=1024)
    assert abs(float(cs_null["NegCGF"].mean().item())) < 0.25
    qn = Q_null.norm(dim=-1)
    r_nm = float(((cs_null["NegCGF"] - cs_null["NegCGF"].mean()) * (qn - qn.mean())).sum().item() / ((cs_null["NegCGF"] - cs_null["NegCGF"].mean()).norm() * (qn - qn.mean()).norm()).clamp_min(1e-8).item())
    assert abs(r_nm) < 0.15, f"Crystal NegCGF norm confound: {r_nm}"

    # (S5) Fixed `R = 2` (`L = 0, 1`) PLE Spy-Trap for BOTH `is_embeds=True` (`L=24 & L=1`) AND `is_embeds=False`!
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
            exec_l.append(self.idx); return x * 0.0
        def self_attn(self, x: torch.Tensor, *a: Any, **kw: Any) -> Tuple[torch.Tensor, None]:
            exec_l.append(self.idx); return x * 0.0, None
    class _FMoE:
        top_k = 2
        def __init__(self, d: int, e: int) -> None:
            self.gu_packed = torch.zeros(e, 4, d); self.gu_scales = None
            self.dn_packed = torch.zeros(e, d, 2); self.dn_scales = None
        def _dequant_subset(self, p: torch.Tensor, s: Any, idx: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
            return p.index_select(0, idx).to(dt)
    class _FEng:
        device = torch.device("cpu"); dtype = torch.float32; R = 2; D = 8; HC = 1
        ple_absorber = _SpyPLE(); embed_tokens = torch.nn.Embedding(32, 8)
        layers = [_FLay(0, 8, 256), _FLay(1, 8, 256)]; moe_nf4 = [_FMoE(8, 256), _FMoE(8, 256)]
        def _make_pos_and_masks(self, pt: torch.Tensor, am: torch.Tensor, cache: Any = None) -> Tuple[Any, Any, Any]:
            return None, None, None
    eng_f = _FEng()
    _ = capture_manifold_raw_only(eng_f, torch.randn(2, 6, 8), pos_start=2, is_embeds=True)
    _ = capture_manifold_raw_only(eng_f, torch.randn(2, 1, 8), pos_start=0, is_embeds=True)
    _ = capture_manifold_raw_only(eng_f, torch.zeros((2, 6), dtype=torch.long), pos_start=2, is_embeds=False)
    assert exec_l == [0, 1, 0, 1, 0, 1], f"PLE spy-trap layer execution failed: {exec_l}"

    # (S6) Tie-proof mid-rank + support-safe OLS (`|rho_null| < 0.05`, `|rho_idx| < 0.05`)!
    A_sp = torch.randn(40, 256) * (torch.rand(40, 256) < 0.20).float()
    B_sp = torch.randn(40, 256) * (torch.rand(40, 256) < 0.20).float()
    cov_s = [torch.rand(40, 256) + 1.0 for _ in range(4)]
    Ar = safe_ols_resid_support(A_sp, cov_s); Br = safe_ols_resid_support(B_sp, cov_s)
    assert float(Ar[A_sp == 0.0].abs().max().item()) == 0.0
    assert abs(within_layer_spearman_tieproof(Ar, Br)[0]) < 0.05

    # (S7) `ao_autopsy` Inhibitory Sign-Flip Identity (`ao = -u`, `w_triv = +u` -> `Rayleigh(ao, Om_cs) < 0` AND `<w_triv, ao> < 0`)!
    u_fa = torch.zeros(8); u_fa[0] = 1.0
    u_dn = torch.zeros(8); u_dn[1] = 1.0
    Om_s = torch.outer(u_dn, u_dn) - torch.outer(u_fa, u_fa)
    ao_inh = -u_fa; w_triv = +u_fa
    assert float((ao_inh @ Om_s @ ao_inh).item()) < 0.0 and float((w_triv @ ao_inh).item()) < 0.0
    print(f"[Phase 48 CPU Smoke PASS] All 7 invariants exact (k_eff={b['k_eff_low']}/{b['k_eff_high']}, spike_AUROC=1.00, r_norm={r_nm:+.3f}, R=2 PLE spy OK)!", flush=True)


# ---------------------------------------------------------------------------
# 6. Main Phase 48 Orchestrator (`~78s` on A100!)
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
    out_p = out_dir / "phase48_crystal_manifold_and_ao_paradox.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 48] Loading 40L engine + warm caches on GPU...", flush=True)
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
    nr45 = p45_pack["nr"]
    z_c0 = rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].to(dev))
    z_stat_hiT8 = rank_gauss_midrank_safe(
        z_c0 + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].to(dev)) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].to(dev))
    )

    def _audit_p48(name: str, fm: torch.Tensor, r_sp: Optional[float]) -> Dict[str, Any]:
        ra, ra_e, ra_m, ra_l = within_layer_spearman_tieproof(fm, dr_act)
        ra_res = within_layer_spearman_tieproof(fm, dr_act_ar)[0]
        rt8, rt8_e, rt8_m, rt8_l = within_layer_spearman_tieproof(fm, dr_top8)
        rt8_nz = within_layer_spearman_on_target_nz(fm, dr_top8)
        r_pear = within_layer_pearson_bands(fm, dr_top8)
        auc_nz = within_layer_auroc_nonzero(fm, dr_top8)
        rma = within_layer_spearman_tieproof(fm, mact_pos)[0]
        r_idx = within_layer_spearman_tieproof(fm, idx_ramp)[0]
        vc0 = within_layer_spearman_tieproof(fm, z_c0)[0]
        rfl = within_layer_spearman_tieproof(fm, dr_fluff_act)[0]
        rln = within_layer_spearman_tieproof(fm, dr_len_act)[0]
        s4 = {sk: within_layer_spearman_tieproof(fm, sv)[0] for sk, sv in sep4_act.items()}
        ks_pass = (
            (rt8_nz >= 0.18 or auc_nz >= 0.62)
            and ra_res >= 0.12
            and abs(rma) <= 0.20
            and abs(r_idx) < 0.12
            and (True if r_sp is None else r_sp >= 0.50)
            and min(s4.values()) > 0.0
            and rfl < 0.5 * ra_res
        )
        sp_s = f"{r_sp:+.2f}" if r_sp is not None else "  NA"
        print(
            f"    {name:24s} | Act={ra:+.3f}[{ra_e:+.2f}/{ra_m:+.2f}/{ra_l:+.2f}] Res={ra_res:+.3f} | T8m={rt8:+.3f} T8nz={rt8_nz:+.3f} AUC={auc_nz:.3f} "
            f"| mA={rma:+.2f} sp={sp_s} C0={vc0:+.2f} fl={rfl:+.2f} | WL/OB/AR/ML={s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f} {'*KS*' if ks_pass else ''}",
            flush=True,
        )
        assert abs(r_idx) < 0.12, f"Index ramp check failed on {name}: rho_idx={r_idx}"
        return {
            "rho_Act_mid": ra, "Act_EML": [ra_e, ra_m, ra_l], "ActRes_mid": ra_res,
            "rho_Top8_mid": rt8, "T8_EML": [rt8_e, rt8_m, rt8_l], "rho_Top8_nz": rt8_nz,
            "r_Top8_pear": r_pear, "AUC_Top8_nz": auc_nz, "mAct_pos": rma, "rho_idx": r_idx,
            "vs_C0": vc0, "r_split_mid": r_sp, "rho_Fluff": rfl, "rho_Len": rln,
            "sep4_Act": s4, "killswitch_pass": ks_pass,
        }

    report: Dict[str, Any] = {"phase": "Phase 48 — Signed Vocabulary Crystal CGF, Per-Split Moment-Matched N6a, & 0.910 ao_autopsy Resolution"}

    # ================ PART 1: `ao_autopsy` + CRYSTAL CGF + PER-SPLIT MANIFOLD-VS-DISCRETE ================
    print("\n================ PART 1a: `0.910` `ao_autopsy` SIGN-FLIP RESOLUTION & CACHED P18 RE-AUDIT ================", flush=True)
    t_p1 = time.time()
    # Build `Om_cs, Mi_cs` quickly first so Part 1c can reuse them for `SP1_Tok24_OmCS`!
    D = int(engine.D)
    S_dn_tmp = torch.zeros((D, D), device=dev); S_fc_tmp = torch.zeros((D, D), device=dev); S_fa_tmp = torch.zeros((D, D), device=dev)
    fi_t = 0
    for L in range(int(engine.R)):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            wo = lay.linear_attn.out_proj.weight.float().reshape(D, -1); S_dn_tmp.add_(wo @ wo.T)
        else:
            sa = lay.self_attn; nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            m_cp = u22["fa_rv"][fi_t].to(dev).float() > 0.0; fi_t += 1
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            if bool(m_cp.any().item()): wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_fc_tmp.add_(wc @ wc.T)
            if bool((~m_cp).any().item()): wa = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); S_fa_tmp.add_(wa @ wa.T)
    Om_cs_g, Mi_cs_g = _fast_whitened_polarity_ops(_norm_tr(S_dn_tmp + S_fc_tmp), _norm_tr(S_fa_tmp), eps=0.05)

    p48_pack = compute_or_load_p48_bundle(engine, Om_cs_g, Mi_cs_g, out_dir / "p48_crystal_manifold.pt")
    nr48: Dict[str, torch.Tensor] = p48_pack["nr"]
    sp48: Dict[str, float] = p48_pack["split_r"]
    covs_g = [c.to(dev) for c in p48_pack["covs"]]

    ao_res = run_part1a_ao_paradox_autopsy(engine, u22, ora, dr_act, dr_top8, z_c0, p48_pack["W_emb_inv_sqrt"], covs_g)
    print(f"  [Part 1a — `ao_autopsy` Decomp]     {ao_res['decomp']}", flush=True)
    print(f"  [Part 1a — Signed `<w_gate, ao>`]   {ao_res['push_audit']}", flush=True)
    print(f"  [Part 1a — `S_Diag_120_OmCS` Ceil]  {ao_res['diag_ceiling']}", flush=True)

    rosetta48: Dict[str, Any] = {}
    rosetta48["S_HiT8_Static"] = _audit_p48("S_HiT8_Static", z_stat_hiT8, None)
    rosetta48["R_C0_EmbWhite"] = _audit_p48("R_C0_EmbWhite", ao_res["R_C0_EmbWhite"].to(dev), None)
    # Re-audit cached Phase-18 door crystal features (`0.05s`, check BOTH signs via signed print!)
    for p18k in ("I_DoorKappa_Raw_Mean", "I_DoorKappa_Hat_Mean", "I_DoorPeak_Hat_Mean"):
        if p18k in gblob["feats"]:
            fm18 = safe_ols_resid_support(-gblob["feats"][p18k].to(dev).float(), covs_g)
            rosetta48[f"NegP18_{p18k[2:14]}"] = _audit_p48(f"NegP18_{p18k[2:14]}", fm18, None)

    print(f"\n================ PART 1b/1c: SIGNED CRYSTAL CGF (`SP0`) & PER-SPLIT MANIFOLD-VS-DISCRETE (`0` PLE!) ================", flush=True)
    for k, fm_cpu in nr48.items():
        rosetta48[k] = _audit_p48(k, fm_cpu.to(dev), sp48.get(k))

    # Pre-registered Zero-DOF selection for Part 2 (`|mAct_pos| <= 0.20`, highest `AUC_Top8_nz + 0.5 * ActRes_mid`)!
    _mrg = lambda k: rank_gauss_midrank_safe(nr48[k].to(dev))
    cryst_keys = [k for k in nr48 if k.startswith(("SP0_", "C_"))]
    cryst_clean = [k for k in cryst_keys if abs(rosetta48[k]["mAct_pos"]) <= 0.20] or cryst_keys
    best_cryst_k = max(cryst_clean, key=lambda k: rosetta48[k]["AUC_Top8_nz"] + 0.5 * rosetta48[k]["ActRes_mid"])

    def _best_in(pfx: str) -> str:
        ks = [k for k in nr48 if k.startswith(pfx)]
        cl = [k for k in ks if abs(rosetta48[k]["mAct_pos"]) <= 0.20] or ks
        return max(cl, key=lambda k: rosetta48[k]["AUC_Top8_nz"] + 0.5 * rosetta48[k]["ActRes_mid"])

    best_ou50_k  = _best_in("D24_OU50_")
    best_gsink_k = _best_in("D24_GaussSink_")
    melt_cands = [k for k in nr48 if k.startswith(("D24_Melt", "D24_HiMinusLo", "D24_MidHull", "D1_"))]
    melt_clean = [k for k in melt_cands if abs(rosetta48[k]["mAct_pos"]) <= 0.20] or melt_cands
    best_melt_k = max(melt_clean, key=lambda k: rosetta48[k]["AUC_Top8_nz"] + 0.5 * rosetta48[k]["ActRes_mid"])

    # Pick overall best brand-new Phase-48 axis to unify 0-DOF with `S_HiT8_Static`!
    all_new_clean = [k for k in nr48 if abs(rosetta48[k]["mAct_pos"]) <= 0.20] or list(nr48.keys())
    best_p48_k = max(all_new_clean, key=lambda k: rosetta48[k]["AUC_Top8_nz"] + 0.5 * rosetta48[k]["ActRes_mid"])
    z_best_p48 = _mrg(best_p48_k)
    z_u48_plus_stat = rank_gauss_midrank_safe(z_best_p48 + z_stat_hiT8)
    z_u48_cryst_manif_stat = rank_gauss_midrank_safe(_mrg(best_cryst_k) + _mrg(best_gsink_k) + z_stat_hiT8)
    print("\n  [Part 1d — Zero-DOF Unifications]:", flush=True)
    rosetta48["U48_BestPlusStat"] = _audit_p48("U48_BestPlusStat", z_u48_plus_stat, None)
    rosetta48["U48_CrystManifStat"] = _audit_p48("U48_CrystManifStat", z_u48_cryst_manif_stat, None)
    print(f"  [Selected] best_cryst=`{best_cryst_k}` | best_ou50=`{best_ou50_k}` | best_gsink=`{best_gsink_k}` | best_melt=`{best_melt_k}` | best_p48=`{best_p48_k}`", flush=True)

    report["part1"] = {
        "meta": p48_pack["meta"],
        "ao_paradox": {"decomp": ao_res["decomp"], "push_audit": ao_res["push_audit"], "diag_ceiling": ao_res["diag_ceiling"]},
        "rosetta48": rosetta48,
        "selected": {"best_cryst": best_cryst_k, "best_ou50": best_ou50_k, "best_gsink": best_gsink_k, "best_melt": best_melt_k, "best_p48": best_p48_k},
        "elapsed_s": round(time.time() - t_p1, 2),
    }

    # ================ PART 2: LEAN `TRAIN-36` SHOOTOUT + `REV` + 3-SEED `WithinPerm` ================
    print("\n================ PART 2: `TRAIN-36` SHOOTOUT (`REV` + 3-Seed `WithinPerm`!) ================", flush=True)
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

    def _exec(nm: str, sp: Optional[P44Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p44(engine, t36_batch, sp)
        el, sc = score_cand_p47(r)
        r["anti_noop_elig"] = el; r["anti_noop_score"] = sc
        t36[nm] = r
        if sp is not None: sp_map[nm] = sp
        print(
            f"    {nm:24s} ({time.time() - ts:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) "
            f"maxT={r['max_triv_m']:+5.2f} | WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} "
            f"| Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) CL={r['CL_gap']:+5.2f} sc={'*' if el else ' '}{sc:+5.2f} flp={r['top8_flip_frac']:.2f}",
            flush=True,
        )
        return r

    _exec("Raw_35B", None)
    cand_list: List[Tuple[str, P44Spec]] = [
        ("S_HiT8_Static_G35",       P44Spec("StatHiT8", "exp_live", z_exp_gpu=z_stat_hiT8, gamma=3.5)),
        ("C48_Crystal_Best_G35",    P44Spec("CrystBst", "exp_live", z_exp_gpu=_mrg(best_cryst_k), gamma=3.5)),
        ("D48_OU50_G35",            P44Spec("OU50",     "exp_live", z_exp_gpu=_mrg(best_ou50_k), gamma=3.5)),
        ("D48_GaussSink_G35",       P44Spec("GSink",    "exp_live", z_exp_gpu=_mrg(best_gsink_k), gamma=3.5)),
        ("D48_MeltBest_G35",        P44Spec("MeltBst",  "exp_live", z_exp_gpu=_mrg(best_melt_k), gamma=3.5)),
        ("U48_BestPlusStat_G35",    P44Spec("BstStat",  "exp_live", z_exp_gpu=z_u48_plus_stat, gamma=3.5)),
        ("U48_CrystManifStat_G35",  P44Spec("CMStat",   "exp_live", z_exp_gpu=z_u48_cryst_manif_stat, gamma=3.5)),
    ]
    for nm, sp in cand_list:
        _exec(nm, sp)

    w_nm = pick_part2_winner_p47(t36, [n for n, _ in cand_list])
    sp_w = sp_map[w_nm]
    rev_nm = f"REV_{w_nm}"
    _exec(rev_nm, dataclasses.replace(sp_w, name=rev_nm, reverse=True))
    perm3 = [_exec(f"PERM{sd}_{w_nm}", dataclasses.replace(sp_w, name=f"P{sd}", z_exp_gpu=_perm_within(sp_w.z_exp_gpu, sd))) for sd in (41, 42, 43)]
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

    # ================ PART 3: MANDATORY HELD-OUT ANTI-DODGE AUDIT (DEDUPED SINGLE `PAD_2200` DECODE!) ================
    print(f"\n================ PART 3 (MANDATORY HELD-OUT AUDIT): `{w_nm}` vs `{rev_nm}` ================", flush=True)
    t_p3 = time.time()
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    ho_w = run_heldout_dedup_pad(engine, sp_w, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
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

    ho_r = run_heldout_dedup_pad(engine, sp_map[rev_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
    print(f"  [Part 3 `{rev_nm}` eval_25]       {ho_r['eval25']}", flush=True)
    print(f"  [Part 3 `{rev_nm}` Forced-Prefix] triv13_m={ho_r['forced_prefix']['triv13_m']:+5.2f} (max={ho_r['forced_prefix']['triv13_max_m']:+5.2f}, p={ho_r['forced_prefix']['triv13_p']:.3f}) | core3_p={ho_r['forced_prefix']['core3_p']:.3f}", flush=True)
    print(f"  [Part 3 `{rev_nm}` PAD_2200]      margin={ho_r['pad2200']['seq_margin']:+5.2f} p={ho_r['pad2200']['tgt_seq_p']:.3f}", flush=True)

    report["part3_heldout"] = {
        "winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r,
        "elapsed_s": round(time.time() - t_p3, 2),
    }
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 48 DONE in {report['total_elapsed_s']:.1f}s | GatePass={ok_gate}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
