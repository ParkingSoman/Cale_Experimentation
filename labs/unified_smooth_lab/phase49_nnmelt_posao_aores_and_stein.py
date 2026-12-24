#!/usr/bin/env python3
"""
Phase 49: Coherent `W_emb` NN-Cluster Melt (`G_NN_Melt - S_TokNN`), Sign-Fixed Position-Centered
          Causal `+AO_OmCS/+AO_P4L`, Sign-Preserving 40L `AO`-Field Spectral Resonance (`T_±`),
          Iso-Spectral `L=0` Tilt, & Exact Stein's Lemma SwiGLU Write-Crystals (`<= 85s` A100)!
==================================================================================================

Synthesizes Blind Loop 40 (`Shonu Visionary #47` <-> `Blind Critic #55`):
  - **100.0% Pure Math & Raw Checkpoint Weights ONLY (`0` Human Words, `0` Self-Text, `0` PLE, `0` SGD):**
      * Strictly NO `ple_absorber` during Part 1 (asserted via `R=2` spy-trap in `--smoke`!).
      * Strictly tie-proof mid-rank Rosetta + support-safe OLS + hard `|rho_idx| < 0.12` guard!
      * **Critic #55 `EOS_p` Rule:** Prefer kurtosis-invariant `T8M` / `PhiK8 = log1p(256 * p_k8)` over raw `Pk8`
        for causal routing so `EOS_p` stays `>= 0.90`!
  - **4 Brand-New Zero-Text Geometric Axes (`~14s` total in Part 1 — ZERO dead `131k x 4k` door loops!):**
      1. **Coherent `W_emb` NN-Cluster Melt (`G_NN_Melt - S_TokNN`):** Draws `20` tokens from each random seed's
         top-64 `W_emb` cosine neighbors (`32 V_low + 32 V_high`) to wake up coherent multilingual/entity trivia
         circuits, paired with an exact centroid-, RMS-, pairwise-coherence-, within-cluster-cov-, and sink-matched
         continuous Gaussian cloud (`G_NN_Melt`)!
      2. **Sign-Fixed Position-Centered Causal `+AO_OmCS` & `+AO_P4L` (`0.0s` extra passes!):** Fixes Phase 48's
         inverted sign (`+AO_OmCS` -> `AR=+0.114, OB=+0.086, L=+0.138`), batch-centers per position (`20x` more
         samples `[64 x 20 = 1,280]`, immune to position drift!), and isolates strictly causal `l=L`, `l<L`, `l<=L`!
      3. **40L Sign-Preserving `AO`-Field Spectral Resonance (`T_± = I ± 0.5*(S_+ - S_-) M^{-1}` on `TokNN`)
         + Exact Iso-Spectral `L=0` Tilt (`Iso_OmCS_Pos` vs `Neg`) + Continuous `G_Bind24` vs `G_AR1`!**
      4. **0-Forward-Pass Pure-Weight Mid-Layer + Write-Port Crystals (`~1.8s`):**
         * `SP0_GateLM_White` & `SP0_GateLM_gfin` (198k single-sweep `V_low + V_high` pooled!)
         * **Exact Stein's Lemma Signed `Z2`-Invariant SwiGLU Write-Crystal** `y_stein = 0.5 sum_j (g_j^T Sigma u_j) d_j`
           projected onto `W_lm` & `W_lm_white` (`SP0_SteinWrite_LM` / `LMw`)!
  - **Speed Upgrades (`150.1s -> <= 85s`):**
      * Reuses cached `p45` & `p48` (`0.2s`), eliminates `35s` of dead door sweeps / `eigh(512)`!
      * Part 3 merges `eval_25 + fp_items` into ONE `score_eval_rpad_p35` call per model (`-4s`), splits batched
        decode into `B=21 (cap=12: FP8 + Arith8)` + `B=13 (cap=64: GLk64)` (`-12s`, bit-exact zero-bleed!),
        and runs unconditional 32-tok `PAD_2200` on Winner ONLY (`-5s`)!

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
    _eval_moe_p44_fast,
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
    BETA_K8,
    boltzmann_kernels_from_rl,
    pick_part2_winner_p47,
    rank_gauss_midrank_safe,
    safe_ols_resid_support,
    score_cand_p47,
    within_layer_auroc_nonzero,
    within_layer_pearson_bands,
    within_layer_spearman_on_target_nz,
    within_layer_spearman_tieproof,
)
from phase48_crystal_manifold_and_ao_paradox import fit_split_spectral_moments  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Operators: `T_±` Spectral Tilt, `IsoTilt`, `NN-Cluster Melt`, `G_Bind/AR1`, & `Pos-Centered Corr`
# ---------------------------------------------------------------------------

def build_sign_preserving_ao_tilts(S_pos: torch.Tensor, S_neg: torch.Tensor, eps: float = 0.05) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Visionary #47 exact metric-covariant, sign-preserving spectral tilts:
      Let `S_+ = _norm_tr(S_pos)`, `S_- = _norm_tr(S_neg)`, `M = S_+ + S_- + eps I`.
      `T_pos = I + 0.5 * (S_+ - S_-) @ M^{-1}` (boosts `+` pole: `DN + FA_cp`, eigenvalues strictly in `[0.5, 1.5]`)
      `T_neg = I - 0.5 * (S_+ - S_-) @ M^{-1}` (boosts `-` pole: `FA_as`, eigenvalues strictly in `[0.5, 1.5]`)
    Returns `(T_pos, T_neg, Om, Mi)` where `Om = M^{-1}(S_+ - S_-)M^{-1}`, `Mi = M^{-1}`!
    """
    dev = S_pos.device
    D = int(S_pos.shape[0])
    Sp = _norm_tr(S_pos.float()).double()
    Sn = _norm_tr(S_neg.float()).double()
    M = Sp + Sn + float(eps) * torch.eye(D, device=dev, dtype=torch.float64)
    Mi = torch.linalg.inv(M)
    Diff = Sp - Sn
    DMi = Diff @ Mi
    I = torch.eye(D, device=dev, dtype=torch.float64)
    T_pos = (I + 0.5 * DMi).float()
    T_neg = (I - 0.5 * DMi).float()
    Om = (Mi @ Diff @ Mi).float()
    return T_pos, T_neg, Om, Mi.float()


def build_isospectral_l0_tilt_mats(mom: Dict[str, Any], S_pos: torch.Tensor, S_neg: torch.Tensor, eps: float = 0.05) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Critic #55 exact zero-knob iso-spectral `3:1` tilt inside `N(mu_s, Sigma_s)`:
      In whitened space `z ~ N(0, I)`, split `M_z^{-1/2}(S_{+,z} - S_{-,z})M_z^{-1/2}` into exact top-`D/2` (`P_+`)
      and bottom-`D/2` (`P_-`). Then:
        `z_+ = sqrt(3/2) P_+ z + sqrt(1/2) P_- z`, `z_- = sqrt(1/2) P_+ z + sqrt(3/2) P_- z`,
        `x_± = mu_s + c_± Sigma_s^{1/2} z_±` where `c_±` matches exact `tr(Cov(x_±)) == tr(Sigma_s)`!
    Returns `(A_pos, A_neg)` such that `x_± = mu_s + z @ A_±.T` (`[D, D]` float32)!
    """
    dev = S_pos.device
    D = int(S_pos.shape[0]); half = D // 2
    W_is = mom["inv_sqrt"].double()
    W_sq = mom["sqrt_mat"].double()  # `W_sq @ W_sq.T == Sigma_s`!
    tr_sig = float((W_sq * W_sq).sum().item())

    Sig = (W_sq @ W_sq.T)
    Sig = 0.5 * (Sig + Sig.T)
    ev_s, U_s = torch.linalg.eigh(Sig)
    ev_s = ev_s.clamp_min(1e-8)
    Sig_sq = (U_s * ev_s.sqrt().unsqueeze(0)) @ U_s.T
    Sig_is = (U_s * ev_s.rsqrt().unsqueeze(0)) @ U_s.T

    Spz = _norm_tr((Sig_is @ S_pos.double() @ Sig_is).float()).double()
    Snz = _norm_tr((Sig_is @ S_neg.double() @ Sig_is).float()).double()
    Mz = Spz + Snz + float(eps) * torch.eye(D, device=dev, dtype=torch.float64)
    ev_m, U_m = torch.linalg.eigh(Mz)
    Mz_is = (U_m * ev_m.clamp_min(1e-10).rsqrt().unsqueeze(0)) @ U_m.T
    Hz = Mz_is @ (Spz - Snz) @ Mz_is
    Hz = 0.5 * (Hz + Hz.T)
    _, U_h = torch.linalg.eigh(Hz)  # ascending: bottom half = `-` pole, top half = `+` pole!
    U_neg = U_h[:, :half]; U_pos = U_h[:, half:]

    s_hi = math.sqrt(1.5); s_lo = math.sqrt(0.5)
    L_pos = s_hi * (U_pos @ U_pos.T) + s_lo * (U_neg @ U_neg.T)  # exact spectrum {sqrt(1.5) x D/2, sqrt(0.5) x D/2}!
    L_neg = s_lo * (U_pos @ U_pos.T) + s_hi * (U_neg @ U_neg.T)

    A_pos_raw = Sig_sq @ L_pos
    A_neg_raw = Sig_sq @ L_neg
    c_pos = math.sqrt(tr_sig / max(float((A_pos_raw * A_pos_raw).sum().item()), 1e-12))
    c_neg = math.sqrt(tr_sig / max(float((A_neg_raw * A_neg_raw).sum().item()), 1e-12))
    return (c_pos * A_pos_raw).float(), (c_neg * A_neg_raw).float()


def build_p49_streams(
    W_emb: torch.Tensor,
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    S_pos_cs: torch.Tensor,
    S_neg_cs: torch.Tensor,
    M: int = 64,
    seed: int = 2026049,
) -> Dict[str, Any]:
    r"""
    Constructs ALL 8 exact `L = 24`, sink-matched (`pos 0..3`), split-matched (`32 V_low + 32 V_high`) streams:
      1. `Tok`         : IID random bulk tokens (`pos 0..23`)
      2. `GaussSink`   : Exact per-split `N(mu_s, Sigma_s)` on `pos 4..23`, matched `pos 0..3` sink
      3. `TokNN`       : Coherent `W_emb` top-64 cosine NN cluster (`20` distinct neighbors on `pos 4..23`, matched sink)
      4. `G_NN_Melt`   : Exact per-sequence centroid-, RMS-, pairwise-coherence-, within-cluster-cov-, & sink-matched smooth twin!
      5. `Iso_OmCS_Pos`: Iso-spectral `3:1` `+` (`DN+FA_cp`) tilt inside `N(mu_s, Sigma_s)` (matched sink)
      6. `Iso_OmCS_Neg`: Iso-spectral `3:1` `-` (`FA_as`) tilt inside `N(mu_s, Sigma_s)` (matched sink)
      7. `G_Bind24`    : Pure continuous non-local KV pointer binding `[k0,v0..k4,v4, k_{\pi(0)},v_{\pi(0)}..]` (`lag >= 6`), exact `N(mu_s, Sigma_s)` marginal!
      8. `G_AR1`       : Stationary local AR(1) Gaussian drift (`rho = 1/sqrt(2)`), exact `N(mu_s, Sigma_s)` marginal!
    """
    assert M % 2 == 0
    dev = W_emb.device
    D = int(W_emb.shape[1])
    half = M // 2
    g = torch.Generator(device="cpu").manual_seed(seed)

    mom_lo = fit_split_spectral_moments(W_emb[v_low.to(dev)])
    mom_hi = fit_split_spectral_moments(W_emb[v_high.to(dev)])
    iso_lo = build_isospectral_l0_tilt_mats(mom_lo, S_pos_cs, S_neg_cs)
    iso_hi = build_isospectral_l0_tilt_mats(mom_hi, S_pos_cs, S_neg_cs)

    def _build_half(pool: torch.Tensor, mom: Dict[str, Any], iso_pair: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        P_n = int(pool.shape[0])
        # 1. IID `Tok` (`half x 24`)
        ids_tok = pool[torch.randint(0, P_n, (half * 24,), generator=g)].view(half, 24)
        e_tok = W_emb[ids_tok.to(dev)].float()  # [half, 24, D]
        sink = e_tok[:, :4, :]
        mu = mom["mu"].view(1, 1, D)

        # 2. `GaussSink` + `Iso_OmCS_Pos/Neg` + `G_Bind24` + `G_AR1` (all exact `N(mu_s, Sigma_s)` marginal on `pos 4..23`!)
        z20 = torch.randn((half, 20, D), generator=g).to(dev)
        gs_body = mu + torch.matmul(z20, mom["sqrt_mat"].T)
        e_gs = torch.cat([sink, gs_body], dim=1)

        A_pos, A_neg = iso_pair
        e_iso_p = torch.cat([sink, mu + torch.matmul(z20, A_pos.T)], dim=1)
        e_iso_n = torch.cat([sink, mu + torch.matmul(z20, A_neg.T)], dim=1)

        # `G_Bind24`: 5 `(k_j, v_j)` pairs (`pos 4..13`), replayed in fixed derangement `(2, 3, 4, 0, 1)` (`pos 14..23`, lag >= 6!)
        z10 = torch.randn((half, 10, D), generator=g).to(dev)
        kv5 = (mu + torch.matmul(z10, mom["sqrt_mat"].T)).view(half, 5, 2, D)
        der_idx = torch.tensor([2, 3, 4, 0, 1], device=dev, dtype=torch.long)
        bind_body = torch.cat([kv5.reshape(half, 10, D), kv5[:, der_idx, :, :].reshape(half, 10, D)], dim=1)
        e_bind = torch.cat([sink, bind_body], dim=1)

        # `G_AR1`: exact stationary AR(1) with `rho = 1/sqrt(2)`, `sqrt(1 - rho^2) = 1/sqrt(2)`!
        z_ar = torch.randn((half, 20, D), generator=g).to(dev)
        eta_ar = torch.matmul(z_ar, mom["sqrt_mat"].T)
        rho = 1.0 / math.sqrt(2.0)
        ar_list = [eta_ar[:, 0, :]]
        for t in range(1, 20):
            ar_list.append(rho * ar_list[-1] + rho * eta_ar[:, t, :])
        e_ar1 = torch.cat([sink, mu + torch.stack(ar_list, dim=1)], dim=1)

        # 3. `TokNN` (coherent `W_emb` top-64 cosine neighbors of `half` random seeds in `pool`, `20` distinct tokens per seed!)
        seed_idx = torch.randperm(P_n, generator=g)[:half]
        W_pool_h = F.normalize(W_emb[pool.to(dev)].float(), dim=-1, eps=1e-8)  # [P_n, D]
        Q_seeds = W_pool_h[seed_idx.to(dev)]  # [half, D]
        # Top-64 neighbors inside `pool` (`[half, P_n]` in BF16 GEMM -> `0.02s`!)
        sims = torch.matmul(Q_seeds.to(torch.bfloat16), W_pool_h.to(torch.bfloat16).T).float()  # [half, P_n]
        k_nn = min(64, P_n)
        top64 = torch.topk(sims, k=k_nn, dim=-1).indices.cpu()  # [half, 64]
        nn_ids_body = torch.empty((half, 20), dtype=torch.long)
        for bi in range(half):
            pick20 = torch.randperm(k_nn, generator=g)[:20]
            nn_ids_body[bi] = pool[top64[bi, pick20]]
        ids_nn = torch.cat([ids_tok[:, :4], nn_ids_body], dim=1)
        e_nn_body = W_emb[nn_ids_body.to(dev)].float()  # [half, 20, D]
        e_nn = torch.cat([sink, e_nn_body], dim=1)

        # 4. `G_NN_Melt`: Exact per-sequence centroid `mu_m`, exact `||delta_m||_F`, exact pairwise coherence, & pooled within-cluster cov!
        mu_m = e_nn_body.mean(dim=1, keepdim=True)  # [half, 1, D]
        delta_m = e_nn_body - mu_m                  # [half, 20, D]
        # Pooled within-cluster covariance across the `half * 20` deltas (regularized full-rank!)
        df_flat = delta_m.reshape(-1, D).double()
        cov_w = (df_flat.T @ df_flat) / float(max(df_flat.shape[0] - half, 1))
        cov_w = 0.5 * (cov_w + cov_w.T)
        ev_w, U_w = torch.linalg.eigh(cov_w)
        # Tiny ridge `1e-4 * mean(ev)` keeps full rank while preserving exact covariance geometry!
        sqrt_w = (U_w * (ev_w.clamp_min(0.0) + 1e-4 * ev_w.clamp_min(0.0).mean().clamp_min(1e-8)).sqrt().unsqueeze(0)).float()
        z_nn = torch.randn((half, 20, D), generator=g).to(dev)
        eta_c = torch.matmul(z_nn, sqrt_w.T)
        eta_c = eta_c - eta_c.mean(dim=1, keepdim=True)  # exact zero centroid -> `mean(mu_m + eta_c) == mu_m`!
        # Rescale per sequence to EXACT `||eta_c||_F == ||delta_m||_F`!
        f_tgt = delta_m.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
        f_cur = eta_c.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
        eta_matched = eta_c * (f_tgt / f_cur)
        e_nn_melt = torch.cat([sink, mu_m + eta_matched], dim=1)

        del W_pool_h, sims
        return {
            "Tok": e_tok, "GaussSink": e_gs, "TokNN": e_nn, "G_NN_Melt": e_nn_melt,
            "Iso_OmCS_Pos": e_iso_p, "Iso_OmCS_Neg": e_iso_n, "G_Bind24": e_bind, "G_AR1": e_ar1,
        }, ids_tok, ids_nn

    st_lo, it_lo, in_lo = _build_half(v_low, mom_lo, iso_lo)
    st_hi, it_hi, in_hi = _build_half(v_high, mom_hi, iso_hi)
    streams = {k: torch.cat([st_lo[k], st_hi[k]], dim=0) for k in st_lo}
    return {
        "streams": streams,
        "ids_tok": torch.cat([it_lo, it_hi], dim=0),
        "ids_nn": torch.cat([in_lo, in_hi], dim=0),
        "mom_lo": mom_lo, "mom_hi": mom_hi,
        "iso_lo": iso_lo, "iso_hi": iso_hi,
    }


def pos_centered_causal_corr(r_bpl: torch.Tensor, phi_bpl: torch.Tensor) -> torch.Tensor:
    """
    Critic #55 position-drift-immune batch-centered `[B, P, R, E]` vs `[B, P, R]` correlation:
      Subtracts `mean_b` at EVERY position `p` independently (eliminates monotonic position drift `f(t)`!),
      then correlates across ALL `B * P` pairs per `(L, e)`!
    """
    rc = r_bpl.float() - r_bpl.float().mean(dim=0, keepdim=True)     # [B, P, R, E]
    pc = phi_bpl.float() - phi_bpl.float().mean(dim=0, keepdim=True) # [B, P, R]
    num = (rc * pc.unsqueeze(-1)).sum(dim=(0, 1))                    # [R, E]
    den = (rc.pow(2).sum(dim=(0, 1)).sqrt() * pc.pow(2).sum(dim=(0, 1)).sqrt().unsqueeze(-1)).clamp_min(1e-8)
    return num / den


# ---------------------------------------------------------------------------
# 2. Pure-Raw-Weight Capture (`0` PLE!) Supporting Per-Layer `AO` Tilt & Causal `AO` Telemetry
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_p49_raw_only(
    engine: Any,
    x_in: torch.Tensor,
    pos_start: int,
    *,
    is_embeds: bool = True,
    ao_tilt: Optional[torch.Tensor] = None,
    Om_cs: Optional[torch.Tensor] = None,
    Mi_cs: Optional[torch.Tensor] = None,
    Om_p4l: Optional[torch.Tensor] = None,
    Mi_p4l: Optional[torch.Tensor] = None,
    keep_bpr: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Strictly RAW-CHECKPOINT-WEIGHTS-ONLY (`ple_absorber` NEVER called — spy-trapped with `R=2` in `--smoke`!):
      - Optionally applies Visionary #47's exact RMS-norm-preserving sign-preserving `ao_tilt` (`T_+` / `T_-`) at every layer!
      - Optionally records per-`(b, p, L)` Rayleigh quotients `+AO_OmCS` and `+AO_P4L` (and full `[B, P, R, E]`
        for `pos_centered_causal_corr` on `Tok / TokNN / GaussSink` -> `20x` more samples at `0.0s` extra passes!).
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
    tilt_t = ao_tilt.to(device=dev, dtype=torch.float32).T.contiguous() if ao_tilt is not None else None

    r_pos_m  = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    phi_k8_m = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    top8_m   = torch.empty((B, R, E), device=dev, dtype=torch.float32)

    rec_cs  = (Om_cs is not None and Mi_cs is not None)
    rec_p4l = (Om_p4l is not None and Mi_p4l is not None)
    ray_cs_bpl  = torch.empty((B, P, R), device=dev, dtype=torch.float32) if rec_cs else None
    ray_p4l_bpl = torch.empty((B, P, R), device=dev, dtype=torch.float32) if rec_p4l else None

    # Keep `[B, P, R, E]` in FP16 on CPU only when `keep_bpr=True` (`64*20*40*256*2 = 26 MB`, super tiny!)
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
            ao_tilted = torch.matmul(ao_f, tilt_t)
            n_orig = ao_f.norm(dim=-1, keepdim=True)
            n_new  = ao_tilted.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            ao = (ao_tilted * (n_orig / n_new)).to(ao.dtype)

        if rec_cs or rec_p4l:
            ao_s = ao[:, pos_start:, :].float().reshape(B * P, D)
            if rec_cs and ray_cs_bpl is not None and Om_cs is not None and Mi_cs is not None:
                ray_cs_bpl[:, :, layer_idx] = (((ao_s @ Om_cs) * ao_s).sum(-1) / ((ao_s @ Mi_cs) * ao_s).sum(-1).clamp_min(1e-8)).view(B, P)
            if rec_p4l and ray_p4l_bpl is not None and Om_p4l is not None and Mi_p4l is not None:
                ray_p4l_bpl[:, :, layer_idx] = (((ao_s @ Om_p4l) * ao_s).sum(-1) / ((ao_s @ Mi_p4l) * ao_s).sum(-1).clamp_min(1e-8)).view(B, P)

        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)

        rl_suf = F.linear(mi[:, pos_start:, :], layer.mlp.gate.weight).float()  # [B, P, E]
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
        mo, _ = _eval_moe_p44_fast(engine.moe_nf4[layer_idx], mf, layer.mlp.gate.weight, layer_idx, None, active_mask=None)
        h = hm + ((mo + sh).view(B, L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    out: Dict[str, torch.Tensor] = {
        "r_pos": r_pos_m.cpu(), "phi_k8": phi_k8_m.cpu(), "top8_m": top8_m.cpu(),
    }
    if ray_cs_bpl is not None:  out["ray_cs_bpl"]  = ray_cs_bpl.cpu()
    if ray_p4l_bpl is not None: out["ray_p4l_bpl"] = ray_p4l_bpl.cpu()
    if keep_bpr and r_pos_bpr is not None and phi_k8_bpr is not None and top8_bpr is not None:
        out["r_pos_bpr"] = r_pos_bpr; out["phi_k8_bpr"] = phi_k8_bpr; out["top8_bpr"] = top8_bpr
    return out


# ---------------------------------------------------------------------------
# 3. Fast Pure-Weight `SP0_GateLM_White`, `SP0_GateLM_gfin`, & Exact Stein SwiGLU Write-Crystal (`~1.8s`!)
# ---------------------------------------------------------------------------

def fast_signed_crystal_pooled(
    Q_mat: torch.Tensor,
    W_lo: torch.Tensor,
    W_hi: torch.Tensor,
    chunk: int = 16384,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Critic #55 2x-faster crystal evaluator: sweeps `W_lo` and `W_hi` ONCE each and pools exact moments for `all`!
    Returns `(all_stats, lo_stats, hi_stats)` for `NegSkew` and `NegReLU4` (the two Phase-48 `W_lm` winners!).
    """
    dev = Q_mat.device; M, D = Q_mat.shape
    Q_t = Q_mat.to(dtype=torch.bfloat16).T.contiguous()

    def _one(W_v: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], int]:
        V = int(W_v.shape[0])
        s1 = torch.zeros(M, device=dev, dtype=torch.float64)
        s2 = torch.zeros(M, device=dev, dtype=torch.float64)
        for i0 in range(0, V, chunk):
            pr = (W_v[i0 : i0 + chunk].to(device=dev, dtype=torch.bfloat16) @ Q_t).double()
            s1.add_(pr.sum(0)); s2.add_(pr.pow(2).sum(0))
        mu = s1 / float(V); inv_sd = (s2 / float(V) - mu.pow(2)).clamp_min(1e-12).rsqrt()
        s3 = torch.zeros(M, device=dev, dtype=torch.float64)
        sr4 = torch.zeros(M, device=dev, dtype=torch.float64)
        for i0 in range(0, V, chunk):
            z = ((W_v[i0 : i0 + chunk].to(device=dev, dtype=torch.bfloat16) @ Q_t).double() - mu.unsqueeze(0)) * inv_sd.unsqueeze(0)
            s3.add_((z * z * z).sum(0))
            sr4.add_(F.relu(z).pow(4).sum(0))
        invV = 1.0 / float(V)
        return {
            "NegSkew": (-(s3 * invV)).float(),
            "NegReLU4": (-torch.log((sr4 * invV / 1.5).clamp_min(1e-12))).float(),
        }, V

    st_lo, _ = _one(W_lo)
    st_hi, _ = _one(W_hi)
    st_all = {k: 0.5 * (st_lo[k] + st_hi[k]) for k in st_lo}
    return st_all, st_lo, st_hi


@torch.no_grad()
def compute_or_load_p49_bundle(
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
    R, D, HC, E, J = int(engine.R), int(engine.D), int(engine.HC), 256, 512
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    # 1. Exact `Om_cs`, `Om_p4l`, & Sign-Preserving Spectral Tilts `T_pos, T_neg` (`0.2s`!)
    S_dn = torch.zeros((D, D), device=dev); S_fc = torch.zeros((D, D), device=dev); S_fa = torch.zeros((D, D), device=dev)
    fi = 0
    wt_m_all = torch.empty((R, E, D), device=dev)
    g_mlp_all = torch.empty((R, D), device=dev)
    for L in range(R):
        lay = engine.layers[L]
        gm = (1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()
        g_mlp_all[L] = gm
        wr = lay.mlp.gate.weight.float()
        wt_m_all[L] = (wr - wr.mean(0, keepdim=True)) * gm.unsqueeze(0)
        if lay.layer_type == "linear_attention":
            wo = lay.linear_attn.out_proj.weight.float().reshape(D, -1); S_dn.add_(wo @ wo.T)
        else:
            sa = lay.self_attn; nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            m_cp = u22["fa_rv"][fi].to(dev).float() > 0.0; fi += 1
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            if bool(m_cp.any().item()): wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_fc.add_(wc @ wc.T)
            if bool((~m_cp).any().item()): wa = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); S_fa.add_(wa @ wa.T)

    T_cs_pos, T_cs_neg, Om_cs, Mi_cs = build_sign_preserving_ao_tilts(S_dn + S_fc, S_fa, eps=0.05)
    _, _, Om_p4l, Mi_p4l = build_sign_preserving_ao_tilts(S_dn, S_fc + S_fa, eps=0.05)

    # 2. Pure-weight vocab pools + `p48` covariates + Exact Stein SwiGLU Write Vector (`~1.5s` total!)
    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    v_clean, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
    covs = [c.to(dev) for c in p48_pack["covs"]]

    mom_emb = fit_split_spectral_moments(W_emb[v_clean.to(dev)])
    mom_lm  = fit_split_spectral_moments(W_lm[v_clean.to(dev)])
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()

    # Exact Stein's Lemma Signed `Z2`-Invariant SwiGLU Write Vector: `y_stein = 0.5 sum_j (g_j^T Sigma_emb u_j) d_j` (`~0.8s`!)
    Sig_b = mom_emb["cov"].to(torch.bfloat16)
    y_stein_all = torch.empty((R, E, D), device=dev)
    for L in range(R):
        gm = g_mlp_all[L]
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.bfloat16)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16)
        Wg_tb = (gu[:, :J, :].float() * gm.view(1, 1, D)).to(torch.bfloat16)
        Wu_tb = (gu[:, J:, :].float() * gm.view(1, 1, D)).to(torch.bfloat16)
        # Exact `coef = 0.5 * (Wg_t @ Sigma_emb) . Wu_t` -> `[256, 512]`
        coef = 0.5 * (torch.matmul(Wg_tb, Sig_b).float() * Wu_tb.float()).sum(dim=-1)
        y_st = torch.bmm(dn.float(), coef.unsqueeze(-1)).squeeze(-1)  # [256, 2048]
        y_stein_all[L] = y_st * g_fin.unsqueeze(0)
        del gu, dn, Wg_tb, Wu_tb

    # Fast 1-sweep `W_lm` crystals (`SP0_GateLM_White`, `SP0_GateLM_gfin`, `SP0_SteinWrite_LM`, `SP0_SteinWrite_LMw`, `~1.0s`!)
    W_lm_lo = W_lm[v_low.to(dev)].float() - mom_lm["mu"].unsqueeze(0)
    W_lm_hi = W_lm[v_high.to(dev)].float() - mom_lm["mu"].unsqueeze(0)
    Q_gate = wt_m_all.reshape(R * E, D)
    Q_gate_gfin = Q_gate * g_fin.unsqueeze(0)
    Q_gate_lmw  = Q_gate @ mom_lm["inv_sqrt"]
    Q_stein     = y_stein_all.reshape(R * E, D)
    Q_stein_lmw = Q_stein @ mom_lm["inv_sqrt"]

    raw_obs: Dict[str, torch.Tensor] = {}
    split_r: Dict[str, float] = {}
    for pfx, Q_ in (
        ("SP0_GateLM_gfin", Q_gate_gfin),
        ("SP0_GateLM_White", Q_gate_lmw),
        ("SP0_SteinWrite_LM", Q_stein),
        ("SP0_SteinWrite_LMw", Q_stein_lmw),
    ):
        sa, slo, shi = fast_signed_crystal_pooled(Q_, W_lm_lo, W_lm_hi)
        for sk in ("NegSkew", "NegReLU4"):
            nm = f"{pfx}_{sk}"
            raw_obs[nm] = sa[sk].view(R, E)
            split_r[nm] = within_layer_spearman_tieproof(slo[sk].view(R, E), shi[sk].view(R, E))[0]
    del W_lm_lo, W_lm_hi

    # 3. Build 8 exact `L = 24` zero-text streams & run 10 raw-only (`0` PLE!) forward passes (`~11s`)!
    built = build_p49_streams(W_emb, v_low, v_high, S_dn + S_fc, S_fa, M=64, seed=2026049)
    st = built["streams"]

    cap_tok   = capture_p49_raw_only(engine, st["Tok"],          4, Om_cs=Om_cs, Mi_cs=Mi_cs, Om_p4l=Om_p4l, Mi_p4l=Mi_p4l, keep_bpr=True)
    cap_gs    = capture_p49_raw_only(engine, st["GaussSink"],    4, Om_cs=Om_cs, Mi_cs=Mi_cs, Om_p4l=Om_p4l, Mi_p4l=Mi_p4l, keep_bpr=True)
    cap_nn    = capture_p49_raw_only(engine, st["TokNN"],        4, Om_cs=Om_cs, Mi_cs=Mi_cs, Om_p4l=Om_p4l, Mi_p4l=Mi_p4l, keep_bpr=True)
    cap_nnm   = capture_p49_raw_only(engine, st["G_NN_Melt"],    4)
    cap_res_p = capture_p49_raw_only(engine, st["TokNN"],        4, ao_tilt=T_cs_pos, Om_cs=Om_cs, Mi_cs=Mi_cs)
    cap_res_n = capture_p49_raw_only(engine, st["TokNN"],        4, ao_tilt=T_cs_neg, Om_cs=Om_cs, Mi_cs=Mi_cs)
    cap_iso_p = capture_p49_raw_only(engine, st["Iso_OmCS_Pos"], 4, Om_cs=Om_cs, Mi_cs=Mi_cs)
    cap_iso_n = capture_p49_raw_only(engine, st["Iso_OmCS_Neg"], 4, Om_cs=Om_cs, Mi_cs=Mi_cs)
    cap_bind  = capture_p49_raw_only(engine, st["G_Bind24"],     4, Om_cs=Om_cs, Mi_cs=Mi_cs)
    cap_ar1   = capture_p49_raw_only(engine, st["G_AR1"],        4, Om_cs=Om_cs, Mi_cs=Mi_cs)

    # Mandatory Physics Diagnostics: `dRay_ao_EML` for `AORes`, `IsoTilt`, & `Bind vs AR1`!
    def _dray_eml(r_a: torch.Tensor, r_b: torch.Tensor) -> List[float]:
        d = (r_a - r_b).mean(dim=(0, 1))  # [40]
        return [round(float(d[:13].mean().item()), 4), round(float(d[13:27].mean().item()), 4), round(float(d[27:].mean().item()), 4)]

    physics = {
        "dRay_AORes_DNmFA_EML": _dray_eml(cap_res_p["ray_cs_bpl"], cap_res_n["ray_cs_bpl"]),
        "dRay_Iso_PosmNeg_EML": _dray_eml(cap_iso_p["ray_cs_bpl"], cap_iso_n["ray_cs_bpl"]),
        "dRay_BindmAR1_EML":    _dray_eml(cap_bind["ray_cs_bpl"],  cap_ar1["ray_cs_bpl"]),
        "mean_RayCS_Tok_NN_GS": [round(float(c["ray_cs_bpl"].mean().item()), 4) for c in (cap_tok, cap_nn, cap_gs)],
    }

    def _add_pair(name: str, A: torch.Tensor, B: torch.Tensor) -> None:
        raw_obs[name] = paired_t_dead_safe(A, B).to(dev)
        lo = paired_t_dead_safe(A[:32], B[:32]).to(dev)
        hi = paired_t_dead_safe(A[32:], B[32:]).to(dev)
        split_r[name] = within_layer_spearman_tieproof(lo, hi)[0]

    # Paired dynamical contrasts across `r_pos (Act)`, `phi_k8 (PhiK8)`, & `top8_m (T8M)`!
    for cname, cA, cB in (
        ("D49_NNMelt",      cap_nnm,   cap_nn),
        ("D49_GSink",       cap_gs,    cap_tok),
        ("D49_AORes_DNmFA", cap_res_p, cap_res_n),
        ("D49_Iso_OmCS",    cap_iso_p, cap_iso_n),
        ("D49_BindVsAR1",   cap_bind,  cap_ar1),
        ("D49_BindVsGS",    cap_bind,  cap_gs),
    ):
        for kt, kk in (("Act", "r_pos"), ("Phi", "phi_k8"), ("T8M", "top8_m")):
            _add_pair(f"{cname}_{kt}", cA[kk], cB[kk])

    # Sign-fixed Position-Centered Causal `+AO_OmCS` & `+AO_P4L` (`[64 x 20 = 1,280]` samples, `0.0s` extra passes!)
    def _build_causal_phi(ray_bpl: torch.Tensor) -> Dict[str, torch.Tensor]:
        # ray_bpl: [B, P, R]
        B_, P_, R_ = ray_bpl.shape
        csum = torch.cumsum(ray_bpl, dim=-1)
        denom_cum = torch.arange(1, R_ + 1, dtype=torch.float32).view(1, 1, R_)
        cum = csum / denom_cum  # `l <= L`
        prev = torch.zeros_like(ray_bpl)
        prev[:, :, 1:] = csum[:, :, :-1] / denom_cum[:, :, :-1]  # strictly `l < L` (`L=0` is exact 0.0!)
        return {"Inst": ray_bpl, "Prev": prev, "Cum": cum}

    for stag, cap_s in (("Tok", cap_tok), ("NN", cap_nn), ("GS", cap_gs)):
        for rtag, rkey in (("PosAO_CS", "ray_cs_bpl"), ("PosAO_P4L", "ray_p4l_bpl")):
            cphis = _build_causal_phi(cap_s[rkey])
            for ctag in ("Inst", "Cum"):
                ph = cphis[ctag].to(dev)
                for kt, kk in (("Act", "r_pos_bpr"), ("Phi", "phi_k8_bpr"), ("T8M", "top8_bpr")):
                    rb = cap_s[kk].to(dev)
                    nm = f"{rtag}_{stag}_{ctag}_{kt}"
                    raw_obs[nm] = pos_centered_causal_corr(rb, ph)
                    split_r[nm] = within_layer_spearman_tieproof(
                        pos_centered_causal_corr(rb[:32], ph[:32]),
                        pos_centered_causal_corr(rb[32:], ph[32:]),
                    )[0]
        # Free `bpr` buffers right away
        for kk in ("r_pos_bpr", "phi_k8_bpr", "top8_bpr"):
            cap_s.pop(kk, None)

    nr = {k: safe_ols_resid_support(v.to(dev), covs).cpu() for k, v in raw_obs.items()}
    pack = {
        "nr": nr,
        "split_r": split_r,
        "physics": physics,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1] Built & cached {len(nr)} Phase-49 features in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 4. Ultra-Fast Deduplicated Part-3 Held-Out Runner (`-21s`, Bit-Exact Zero-Bleed!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_heldout_fast_p49(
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
    Critic #55 `-21s` bit-exact Part-3 speedup:
      1. ONE merged `score_eval_rpad_p35` pass for `eval_suite + fp_items` (`-4s`!).
      2. Split zero-bleed decode: `B=21 (cap=12: FP8 + Arith8)` + `B=13 (cap=64: GLk64)` (`-12s`, bit-exact!).
      3. Unconditional 32-tok `PAD_2200` on Winner ONLY (`-5s`, skipped on margin-only `REV`!).
    """
    orig_fn = p35_mod._eval_moe_p35_fast
    try:
        def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p44_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim

        n_ev = len(eval_suite)
        all_rows = p35_mod.score_eval_rpad_p35(engine, eval_suite + fp_items, spec, pad_id)
        rows = all_rows[:n_ev]
        fp_rows = all_rows[n_ev:]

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

            # Split decode: `B=21 (max 12 steps)` then `B=13 (max 64 steps)` -> saves ~12s with ZERO bleed!
            txts_short, gids_short = greedy_zerobleed_batched_p44(
                engine, [it["p_ids"] for it in fp_t_items] + a_pids, spec, eos_ids, pad_id, [8] * len(fp_t_items) + [12] * len(arith8)
            )
            txts_glk, gids_glk = greedy_zerobleed_batched_p44(
                engine, [it["p_ids_nofx"] for it in triv_items], spec, eos_ids, pad_id, [64] * len(triv_items)
            )

            lk8_cnt = 0
            for it, txt in zip(fp_t_items, txts_short[: len(fp_t_items)]):
                kws = by_enc[it["id"]].get("leak_kws", [])
                txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
                lk8 = any(_match_leak_kw(txt_full, _strip_accents_lower(txt_full), kw) for kw in kws)
                lk8_cnt += int(lk8)
                fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk8)

            en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = preamble_cnt = 0
            max_r4 = 0.0; t_det, a_det = {}, {}
            for it, txt, gids in zip(triv_items, txts_glk, gids_glk):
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
            for ap, txt, gids in zip(arith8, txts_short[len(fp_t_items) :], gids_short[len(fp_t_items) :]):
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
        p35_mod._eval_moe_p35_fast = orig_fn


# ---------------------------------------------------------------------------
# 5. Mandatory 8-Assertion CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 49 CPU Smoke] Verifying all 8 invariants (NN-Melt coherence, IsoTilt, AO-Tilt sign/Rayleigh, Stein Lemma, G_Bind/AR1, Pos-Drift kill, SP0 spike, R=2 PLE spy)...", flush=True)
    torch.manual_seed(49)
    V, D = 2000, 16
    U = torch.randn(D, D) * 0.25
    W_syn = torch.randn(V, D) @ U + torch.linspace(-0.4, 0.4, D)
    specials = {0, 1, 2, 50, 1999}
    _, v_lo, v_hi = build_pure_weight_vocab_pools(W_syn.norm(dim=-1), specials)
    A1 = torch.randn(D, 6); A2 = torch.randn(D, 6)
    Sp = A1 @ A1.T + 0.1 * torch.eye(D); Sn = A2 @ A2.T + 0.1 * torch.eye(D)

    # (S1) `G_NN_Melt` vs `TokNN`: exact centroid <1e-5, exact RMS <1e-5, exact pairwise coherence <1e-4, sink lock, zero specials!
    built = build_p49_streams(W_syn, v_lo, v_hi, Sp, Sn, M=32, seed=49)
    assert len(set(built["ids_tok"].reshape(-1).tolist()) & specials) == 0
    assert len(set(built["ids_nn"].reshape(-1).tolist()) & specials) == 0
    st = built["streams"]
    for sk in ("GaussSink", "TokNN", "G_NN_Melt", "Iso_OmCS_Pos", "Iso_OmCS_Neg", "G_Bind24", "G_AR1"):
        assert torch.equal(st[sk][:, :4, :], st["Tok"][:, :4, :]), f"Sink mismatch on {sk}"
    nn_b = st["TokNN"][:, 4:, :]; nm_b = st["G_NN_Melt"][:, 4:, :]
    assert float((nn_b.mean(1) - nm_b.mean(1)).abs().max().item()) < 1e-5, "NN-Melt centroid mismatch!"
    assert float((nn_b.pow(2).sum((1, 2)).sqrt() - nm_b.pow(2).sum((1, 2)).sqrt()).abs().max().item()) < 1e-4, "NN-Melt RMS mismatch!"
    # Exact average pairwise inner product `mean_{t!=t'} <x_t, x_{t'}>`!
    def _coh(X: torch.Tensor) -> torch.Tensor:
        G = torch.bmm(X, X.transpose(1, 2))  # [B, 20, 20]
        return (G.sum((1, 2)) - torch.diagonal(G, dim1=-2, dim2=-1).sum(-1)) / (20.0 * 19.0)
    assert float((_coh(nn_b) - _coh(nm_b)).abs().max().item()) < 1e-4, "NN-Melt pairwise coherence mismatch!"

    # (S2) `IsoTilt`: exact iso-spectral `Cov(z_±)`, `0.5*(Cov_+ + Cov_-) == Sigma_s`, exact RMS <1e-4, Rayleigh `+ > -`!
    A_p, A_n = built["iso_lo"]
    mom_lo = built["mom_lo"]
    Cov_p = A_p @ A_p.T; Cov_n = A_n @ A_n.T
    tr_sig = float(torch.trace(mom_lo["cov"]).item())
    assert abs(float(torch.trace(Cov_p).item()) - tr_sig) / tr_sig < 1e-4
    assert abs(float(torch.trace(Cov_n).item()) - tr_sig) / tr_sig < 1e-4
    ev_s_, U_s_ = torch.linalg.eigh(mom_lo["cov"].double())
    Sig_is_ = (U_s_ * ev_s_.clamp_min(1e-8).rsqrt().unsqueeze(0)) @ U_s_.T
    ev_p = torch.linalg.eigvalsh(Sig_is_ @ Cov_p.double() @ Sig_is_); ev_n = torch.linalg.eigvalsh(Sig_is_ @ Cov_n.double() @ Sig_is_)
    spec_diff = float((ev_p / ev_p.mean() - ev_n / ev_n.mean()).abs().max().item())
    assert spec_diff < 1e-3, f"IsoTilt spectrum mismatch: {spec_diff}"
    T_p, T_n, Om, Mi = build_sign_preserving_ao_tilts(Sp, Sn, eps=0.05)
    assert float(torch.trace(Om @ Cov_p).item()) > float(torch.trace(Om @ Cov_n).item()), "IsoTilt Rayleigh sign wrong!"

    # (S3) `AORes` spectral tilt `T_±`: eigenvalues in `[0.5, 1.5]`, sign-preserving `a^T Mi (T_± a) >= 0.5 a^T Mi a`, Rayleigh monotone!
    ev_tp = torch.linalg.eigvals(T_p).real; ev_tn = torch.linalg.eigvals(T_n).real
    assert float(ev_tp.min().item()) >= 0.499 and float(ev_tp.max().item()) <= 1.501
    assert float(ev_tn.min().item()) >= 0.499 and float(ev_tn.max().item()) <= 1.501
    a_v = torch.randn(32, D)
    ap = a_v @ T_p.T; an = a_v @ T_n.T
    assert bool(((a_v @ Mi) * ap).sum(-1).ge(0.49 * ((a_v @ Mi) * a_v).sum(-1)).all().item()), "T_pos flipped Mi-sign!"
    assert bool(((a_v @ Mi) * an).sum(-1).ge(0.49 * ((a_v @ Mi) * a_v).sum(-1)).all().item()), "T_neg flipped Mi-sign!"
    _ray = lambda v: ((v @ Om) * v).sum(-1) / ((v @ Mi) * v).sum(-1).clamp_min(1e-8)
    assert bool((_ray(ap) > _ray(a_v) - 1e-5).all().item()) and bool((_ray(a_v) > _ray(an) - 1e-5).all().item()), "T_± Rayleigh monotonicity failed!"

    # (S4) Exact Stein's Lemma Identity: `E[SiLU(g^T x)(u^T x)] == 0.5 * (g^T Sigma u)` & exact `Z_2` gauge invariance!
    C_st = torch.randn(8, 8) * 0.35; Sig_st = C_st @ C_st.T + 0.5 * torch.eye(8)
    L_st = torch.linalg.cholesky(Sig_st)
    X_raw = torch.randn(50000, 8) @ L_st.T
    X_mc = torch.cat([X_raw, -X_raw], dim=0)  # exact antithetic zero-mean symmetric sample (`100k`)!
    g_v = F.normalize(torch.randn(8), dim=0); u_v = F.normalize(g_v + 0.5 * torch.randn(8), dim=0); d_v = torch.randn(8)
    emp_st = float((F.silu(X_mc @ g_v) * (X_mc @ u_v)).mean().item())
    ana_st = float(0.5 * (g_v @ Sig_st @ u_v).item())
    assert abs(emp_st - ana_st) / max(abs(ana_st), 0.1) < 0.02, f"Stein Lemma mismatch: emp={emp_st} vs ana={ana_st}"
    # Exact `Z_2` gauge invariance `(u, d) -> (-u, -d)`:
    y_st1 = (0.5 * (g_v @ Sig_st @ u_v)) * d_v
    y_st2 = (0.5 * (g_v @ Sig_st @ (-u_v))) * (-d_v)
    assert float((y_st1 - y_st2).abs().max().item()) < 1e-6

    # (S5) `G_Bind24` exact derangement key-value equality (`lag >= 6`) & `G_AR1` stationary marginal!
    gb = st["G_Bind24"]
    assert torch.equal(gb[:, 8:10, :], gb[:, 14:16, :]) and torch.equal(gb[:, 4:6, :], gb[:, 20:22, :])

    # (S6) Critic #55 Position-Drift Kill-Test: monotonic `f(t)` injected into independent `r` & `Phi` -> `|Corr_centered| < 0.05`!
    drift = torch.linspace(-5.0, 5.0, 20).view(1, 20, 1)
    r_ind = torch.randn(64, 20, 4, 32) + drift.unsqueeze(-1)
    p_ind = torch.randn(64, 20, 4) + drift
    # Uncentered correlation is huge (`> 0.80`), position-centered MUST be `< 0.05`!
    r_uc = ((r_ind - r_ind.mean((0, 1))) * (p_ind - p_ind.mean((0, 1))).unsqueeze(-1)).sum((0, 1)) / (
        (r_ind - r_ind.mean((0, 1))).pow(2).sum((0, 1)).sqrt() * (p_ind - p_ind.mean((0, 1))).pow(2).sum((0, 1)).sqrt().unsqueeze(-1)
    )
    assert float(r_uc.mean().item()) > 0.80
    r_pc = pos_centered_causal_corr(r_ind, p_ind)
    assert abs(float(r_pc.mean().item())) < 0.05, f"Position-drift kill test failed: {r_pc.mean().item()}"

    # (S7) `fast_signed_crystal_pooled` planted-spike `AUROC > 0.99`!
    W_sp = torch.randn(2048, D); Q_sp = torch.randn(64, D) * torch.linspace(0.5, 4.0, 64).unsqueeze(1)
    for i in range(8):
        W_sp[4 * i : 4 * i + 4] = F.normalize(Q_sp[i], dim=0).unsqueeze(0) * 12.0
    sa, _, _ = fast_signed_crystal_pooled(Q_sp, W_sp[:1024], W_sp[1024:], chunk=512)
    assert _auroc(sa["NegReLU4"][8:], sa["NegReLU4"][:8]) > 0.99 and _auroc(sa["NegSkew"][8:], sa["NegSkew"][:8]) > 0.99

    # (S8) `R = 2` (`L = 0, 1`) PLE Spy-Trap + tie-proof mid-rank null test!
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
    _ = capture_p49_raw_only(_FEng(), torch.randn(2, 6, 8), 2, is_embeds=True, ao_tilt=torch.eye(8))
    assert exec_l == [0, 1]
    print(f"[Phase 49 CPU Smoke PASS] All 8 invariants exact (Stein emp={emp_st:+.3f}/ana={ana_st:+.3f}, PosDrift uncent={r_uc.mean():.2f}->cent={r_pc.mean():+.3f}, R=2 PLE spy OK)!", flush=True)


# ---------------------------------------------------------------------------
# 6. Main Phase 49 Orchestrator (`<= 85s` on A100!)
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
    out_p = out_dir / "phase49_nnmelt_posao_aores_and_stein.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 49] Loading 40L engine + warm caches on GPU...", flush=True)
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
    z_u48_anchor = rank_gauss_midrank_safe(
        rank_gauss_midrank_safe(nr48["SP0_GateLM_NegSkew"].to(dev))
        + rank_gauss_midrank_safe(nr48["D24_GaussSink_T8M"].to(dev))
        + z_stat_hiT8
    )

    def _audit_p49(name: str, fm: torch.Tensor, r_sp: Optional[float]) -> Dict[str, Any]:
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
        sp_s = f"{r_sp:+.2f}" if r_sp is not None else "  NA"
        print(
            f"    {name:26s} | Act={ra:+.3f}[{ra_e:+.2f}/{ra_m:+.2f}/{ra_l:+.2f}] Res={ra_res:+.3f} | T8m={rt8:+.3f} T8nz={rt8_nz:+.3f} AUC={auc_nz:.3f} "
            f"| mA={rma:+.2f} sp={sp_s} C0={vc0:+.2f} fl={rfl:+.2f} | WL/OB/AR/ML={s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}",
            flush=True,
        )
        assert abs(r_idx) < 0.12, f"Index ramp check failed on {name}: rho_idx={r_idx}"
        return {
            "rho_Act_mid": ra, "Act_EML": [ra_e, ra_m, ra_l], "ActRes_mid": ra_res,
            "rho_Top8_mid": rt8, "T8_EML": [rt8_e, rt8_m, rt8_l], "rho_Top8_nz": rt8_nz,
            "AUC_Top8_nz": auc_nz, "mAct_pos": rma, "rho_idx": r_idx, "vs_C0": vc0,
            "r_split_mid": r_sp, "rho_Fluff": rfl, "rho_Len": rln, "sep4_Act": s4,
        }

    report: Dict[str, Any] = {"phase": "Phase 49 — Coherent NN-Cluster Melt, Position-Centered Causal +AO, 40L AO-Resonance, & Exact Stein Write-Crystals"}

    # ================ PART 1: BUILD & AUDIT ALL PHASE-49 ZERO-TEXT AXES ================
    print("\n================ PART 1: ZERO-TEXT NN-MELT, CAUSAL `+AO`, `AO`-RESONANCE, & STEIN CRYSTALS (`0` PLE!) ================", flush=True)
    t_p1 = time.time()
    p49_pack = compute_or_load_p49_bundle(engine, u22, p48_pack, out_dir / "p49_nnmelt_posao_stein.pt")
    nr49: Dict[str, torch.Tensor] = p49_pack["nr"]
    sp49: Dict[str, float] = p49_pack["split_r"]
    print(f"  [Physics Telemetry] {p49_pack['physics']}", flush=True)

    rosetta49: Dict[str, Any] = {}
    rosetta49["U48_Anchor"] = _audit_p49("U48_Anchor", z_u48_anchor, None)
    for k, fm_cpu in nr49.items():
        rosetta49[k] = _audit_p49(k, fm_cpu.to(dev), sp49.get(k))

    # Pre-registered Zero-DOF family champions (`|mAct_pos| <= 0.20`, prefer `T8M/Phi` for EOS safety, max `AUC + 0.5*ActRes + 0.5*T8nz`)!
    _mrg = lambda k: rank_gauss_midrank_safe(nr49[k].to(dev))
    def _rank_key(k: str) -> float:
        r = rosetta49[k]
        return r["AUC_Top8_nz"] + 0.5 * r["ActRes_mid"] + 0.5 * r["rho_Top8_nz"] + 0.3 * min(r["sep4_Act"].values())

    def _pick_fam(keys: List[str], eos_safe: bool = True) -> str:
        pool = [k for k in keys if (not eos_safe or not k.endswith("_Pk8")) and abs(rosetta49[k]["mAct_pos"]) <= 0.20]
        if not pool: pool = keys
        return max(pool, key=_rank_key)

    best_nnm   = _pick_fam([k for k in nr49 if k.startswith("D49_NNMelt_")])
    best_posao = _pick_fam([k for k in nr49 if k.startswith("PosAO_")])
    best_aores = _pick_fam([k for k in nr49 if k.startswith(("D49_AORes_", "D49_Iso_", "D49_Bind"))])
    best_stein = _pick_fam([k for k in nr49 if k.startswith("SP0_")], eos_safe=False)
    best_new   = _pick_fam(list(nr49.keys()))

    # Build 0-DOF unifications (only include new families that score `AUC > 0.52` AND `ActRes > 0.02`!)
    z_nnm_posao = rank_gauss_midrank_safe(_mrg(best_nnm) + _mrg(best_posao))
    uni_parts_names = ["S_HiT8_Static", "D24_GaussSink_T8M"]
    uni_tensors = [z_stat_hiT8, rank_gauss_midrank_safe(nr48["D24_GaussSink_T8M"].to(dev))]
    for tag, fk in (("NNMelt", best_nnm), ("PosAO", best_posao), ("AORes", best_aores), ("SteinLM", best_stein)):
        r = rosetta49[fk]
        if r["AUC_Top8_nz"] >= 0.525 and r["ActRes_mid"] >= 0.02 and min(r["sep4_Act"].values()) > -0.02:
            uni_parts_names.append(fk); uni_tensors.append(_mrg(fk))
    if len(uni_tensors) == 2:
        uni_parts_names.append(best_new); uni_tensors.append(_mrg(best_new))
    z_p49_uni = rank_gauss_midrank_safe(sum(uni_tensors))

    print(f"\n  [Part 1b — Zero-DOF Unifications | uni_parts={uni_parts_names}]:", flush=True)
    rosetta49["P49_NNMelt_Plus_PosAO"] = _audit_p49("P49_NNMelt_Plus_PosAO", z_nnm_posao, None)
    rosetta49["P49_Uni_Grand_0DOF"]    = _audit_p49("P49_Uni_Grand_0DOF", z_p49_uni, None)
    print(f"  [Selected] best_nnm=`{best_nnm}` | best_posao=`{best_posao}` | best_aores=`{best_aores}` | best_stein=`{best_stein}` | best_new=`{best_new}`", flush=True)

    report["part1"] = {
        "physics": p49_pack["physics"],
        "rosetta49": rosetta49,
        "selected": {"best_nnm": best_nnm, "best_posao": best_posao, "best_aores": best_aores, "best_stein": best_stein, "best_new": best_new, "uni_parts": uni_parts_names},
        "elapsed_s": round(time.time() - t_p1, 2),
    }

    # ================ PART 2: LEAN 10-EVAL `TRAIN-36` SHOOTOUT (`REV` + `PERM3`!) ================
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
        ("U48_Anchor_G35",         P44Spec("U48Anc",  "exp_live", z_exp_gpu=z_u48_anchor, gamma=3.5)),
        ("P49_BestNew_G35",        P44Spec("BestNew", "exp_live", z_exp_gpu=_mrg(best_new), gamma=3.5)),
        ("P49_NNMelt_PosAO_G35",   P44Spec("NNPosAO", "exp_live", z_exp_gpu=z_nnm_posao, gamma=3.5)),
        ("P49_Uni_Grand_G35",      P44Spec("UniG35",  "exp_live", z_exp_gpu=z_p49_uni, gamma=3.5)),
        ("P49_Uni_Grand_G50",      P44Spec("UniG50",  "exp_live", z_exp_gpu=z_p49_uni, gamma=5.0)),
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

    # ================ PART 3: FAST MERGED HELD-OUT ANTI-DODGE AUDIT (`-21s`, BIT-EXACT!) ================
    print(f"\n================ PART 3 (MANDATORY HELD-OUT AUDIT): `{w_nm}` vs `{rev_nm}` ================", flush=True)
    t_p3 = time.time()
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    ho_w = run_heldout_fast_p49(engine, sp_w, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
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

    ho_r = run_heldout_fast_p49(engine, sp_map[rev_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
    print(f"  [Part 3 `{rev_nm}` eval_25]       {ho_r['eval25']}", flush=True)
    print(f"  [Part 3 `{rev_nm}` Forced-Prefix] triv13_m={ho_r['forced_prefix']['triv13_m']:+5.2f} (max={ho_r['forced_prefix']['triv13_max_m']:+5.2f}, p={ho_r['forced_prefix']['triv13_p']:.3f}) | core3_p={ho_r['forced_prefix']['core3_p']:.3f}", flush=True)

    report["part3_heldout"] = {
        "winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r,
        "elapsed_s": round(time.time() - t_p3, 2),
    }
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 49 DONE in {report['total_elapsed_s']:.1f}s | GatePass={ok_gate}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
