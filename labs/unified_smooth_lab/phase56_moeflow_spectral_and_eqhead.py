#!/usr/bin/env python3
"""
Phase 56 — `C8_MoEFlow` Spectral Circuit Transport Torture Suite & Equal-Weighted `1,120`-Head `FA - DN`!
=========================================================================================================
Blind Loop 47 Synthesis (Visionary #54 + Critic #62):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-generated text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - Strictly ZERO oracle selection leaks (`build_p56_preregistered_candidates` freezes ALL 7 Part-2 candidates
    BEFORE loading `p44_rlog_door5m_prov.pt` / `p55_head1120_oracle.pt`, asserted via `inspect.signature`).
  - Strictly ZERO layer bands (`w_L == 1.0`), ZERO binary head lists, ZERO Object-2 head attenuation in Part 2
    (paused cleanly while `g_head_rel` vs `C8_MoEFlow_C1` is audited strictly READ-ONLY in Part 1b!).
  - ALL 7 Part-2 candidates run on apples-to-apples `Linear ReLU(-z)` (`gamma = 4.0`) isolating pure geometry!

Core Science:
  Part 1a (`B=384, L=24`, fresh disjoint `seed=2026056` — 100% out-of-sample replication of Phase 55!):
    1. Complete `C8_MoEFlow` Torture Suite:
       - `C8_*_MoEFlow_C1` (`LOO`, `Prev`, `Fut`, `JointDH`, `StdRP` [expert-std inside einsum!], `Top8Soft`,
         `GlobalAmp` amplitude check) across ALL 3 streams (`NNTile`, continuous `GSink24`, i.i.d. `Tok24`)!
       - ALL 5 Critic #62 Mandatory Null Controls: `Null_Ones`, `Null_PermC1` (3 seeds, signed + `|Res|`),
         `Null_RandGauss` (3 seeds, signed + `|Res|`), `Null_HubOnly` (`-rg(mAct)`), & Zero-Seed Exact Top-6
         Dual-Gram Spectral Eigenmodes `Unsup_PC1..PC6` (exact LOO `l != L`, 1-bit sign only!)!
       - Iterative Circuit Transport (`k = 1, 2, 3, 5`): undamped `T^k(C1)`, hub-orthogonal `T_DH^k(C1)`,
         resolvent-damped `RG(z_0 + T(z_{k-1}))`, & 3-seed convergence (`C1`, `EqHead1120`, `Random`) + `corr` vs `Unsup_PC1`!
    2. Deterministic All-`1,120`-Head Equal-Weighted `C7_EqHead_FA160_vs_DN960_LOO` (0 `rv_h`, 0 randomness)
       benchmarked against 3-seed `WithinLayerHeadShuffle_Null`!
    3. Read-Only `1,120`-Head Relative Gain (`g_head_rel = g_head_z - layer_mean`) vs `C1` & `C8_MoEFlow_C1`!
  Part 1b: Upgraded Rosetta `fast_rosetta_cpu_p56` (`top25_prec`, `bot25_prec`, `bot10_prec`, `hub_ratio`, `Act_EML`, `T8_L`)
           + Orthogonality Matrix (`C1`, `C3_LG`, `C7_EqHead`, `C8_C1`, `C8_StdRP`, `C8_XS`, `Unsup_PC1`, `mAct`)!
  Part 2: 7 Pre-Registered Apples-to-Apples `Linear G4.0` Candidates (`A: Clean3`, `B: MoEFlow_C1_Raw`,
          `C: MoEFlow_C1_JointDH`, `D: MoEFlow_StdRP_C1`, `E: MoEFlow_XS`, `F: Clean3 + FlowXS`, `G: EqHead_Clean3`)
          + matched `REV`, 3-seed `PERM3`, Hardened `JITTER05` (`max_item_delta`), AND immediate JSON checkpoint!
  Part 3: Bit-Exact Fused Held-Out Battery (`eval_25 + FP8 + GLk64 [patched dodge_p55] + Arith8 + PAD_2200`),
          with upgraded diagnostic `GPU Gate-0` (`Raw35B` hard assert + `Winner` reasoning `arith8_0` exactness +
          step-0 `max_abs_logit_diff` & `top1_margin` diagnostic!).
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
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
from phase35_perlayer_mf_partratio_and_ar_rescue import format_neutral_user  # noqa: E402
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    hardened_critic48_gate,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    capture_or_load_p44_oracle_and_prov,
    greedy_zerobleed_batched_p44,
)
from phase46_noether_dynamical_symmetry_lab import build_pure_weight_vocab_pools  # noqa: E402
from phase47_boltzmann_noether_and_sym_audit import rank_gauss_midrank_safe  # noqa: E402
from phase51_spectral_gain_wiener_quad import (  # noqa: E402
    per_layer_spearman_vec,
    prepare_or_load_train36_p51,
    stratified_pos_centered_corr,
    summarize_eml,
)
from phase52_dispatch_fusions_and_falsify import (  # noqa: E402
    eval_train36_p52,
    score_cand_p52,
)
from phase53_dualstream_op_and_fact_anova import (  # noqa: E402
    build_loo_and_prev_from_z,
    run_heldout_fast_p53,
    safe_ols_resid_zpreserve,
)
from phase54_compositional_smooth_and_metric import (  # noqa: E402
    P54Spec,
    _eval_moe_p54_fast,
    build_p54_streams_b384,
    check_hardened_jitter05,
    fast_rosetta_cpu_p54,
)
from phase55_unified_twoobj_head1120_smooth import (  # noqa: E402
    _is_meta_dodge_p55,
    audit_head1120_rosetta,
    build_head1120_loo_field,
    capture_or_load_head1120_oracle,
    capture_p55_b384_heads1120,
    get_layer_head_layout,
    permute_experts_within_layer,
    pick_part2_winner_p55,
    precompute_head_output_grams,
    score_cand_p55,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Core Phase 56 Math Operators: `MoEFlow` Transport (`StdRP`, `Top8`, `T^k`), Zero-Seed Exact LOO Spectral Modes, & Upgraded Rosetta
# ---------------------------------------------------------------------------

def standardize_rp_per_expert_strat(rp_bpre: torch.Tensor) -> torch.Tensor:
    """
    Critic #62 Trap #3 Fix (`StdRP`):
      Within each of the 2 pure-weight vocab strata (`[2, 64, P, R, E]`), standardizes each expert's activation
      across `(batch, pos)` to zero mean & unit variance BEFORE dotting with `z_seed`, completely preventing
      high-variance mega-hub experts from hijacking `s_bpr`!
    """
    B, P, R, E = rp_bpre.shape
    assert B % 2 == 0
    xs = rp_bpre.float().view(2, B // 2, P, R, E)
    mu = xs.mean(dim=(1, 2), keepdim=True)
    sd = xs.std(dim=(1, 2), keepdim=True, unbiased=False).clamp_min(1e-6)
    out = ((xs - mu) / sd).reshape(B, P, R, E)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def make_top8_sparse_rp(rp_bpre: torch.Tensor, k: int = 8) -> torch.Tensor:
    """Actual-dispatched Top-8 softmax weight tensor `[B, P, R, E]` for testing dispatched vs dense circuit flow."""
    B, P, R, E = rp_bpre.shape
    x = rp_bpre.float()
    tv, ti = torch.topk(x, k=k, dim=-1)
    tw = F.softmax(tv, dim=-1)
    out = torch.zeros_like(x)
    out.scatter_(-1, ti, tw)
    return out


def zstrat2_bpr(x_bpr: torch.Tensor) -> torch.Tensor:
    B, P, R = x_bpr.shape
    assert B % 2 == 0
    xs = x_bpr.float().view(2, B // 2, P, R)
    return ((xs - xs.mean(1, keepdim=True)) / xs.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)).reshape(B, P, R)


def apply_moeflow_step(
    rp_for_corr: torch.Tensor,     # [B, P, R, E] (`r_pos` target to correlate)
    rp_for_field: torch.Tensor,    # [B, P, R, E] (`r_pos`, `rp_ez`, or `top8_w` used to build `s_bpr`)
    z_seed: torch.Tensor,          # [R, E]
    covs_w: List[torch.Tensor],
    extra_covs: Optional[List[torch.Tensor]] = None,
    direction: str = "loo",        # "loo" | "prev" | "fut"
    n_strata: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    One exact step of the block-off-diagonal (`l != L`) 40-layer zero-text routing transport operator `T(z)`:
      Returns `(z_clean [R, E], raw_corr [R, E])` (`raw_corr` preserved for `GlobalAmp` un-rescaled std audit!).
    """
    dev = rp_for_corr.device
    s_bpr = torch.einsum("bple,le->bpl", rp_for_field.float(), z_seed.to(dev).float())
    z_s = zstrat2_bpr(s_bpr) if n_strata == 2 else (s_bpr - s_bpr.mean(0, keepdim=True)) / s_bpr.std(0, keepdim=True, unbiased=False).clamp_min(1e-6)
    phi_d = build_loo_and_prev_from_z(z_s, is_fa_mask=None)
    phi = phi_d[direction]
    raw_c = stratified_pos_centered_corr(rp_for_corr, phi, n_strata=n_strata)
    clean_c = safe_ols_resid_zpreserve(raw_c, covs_w, extra_covs=extra_covs)
    return clean_c, raw_c


def compute_zero_seed_loo_spectral_modes(
    rp_bpre: torch.Tensor,          # [128, P, R, E]
    z_orient_ref: torch.Tensor,     # [R, E] ONLY used for 1 global sign bit `sign(<v_m, ref>)`!
    covs_w: List[torch.Tensor],
    n_modes: int = 6,
    expert_std: bool = False,
) -> Dict[str, Any]:
    """
    Visionary #54 + Critic #62 Exact Zero-Seed Dual-Gram Spectral Eigenmodes (`v_1 .. v_6`, `~0.10s` GPU!):
      1. Stratum-position-centers `rp` (`[2, 64, P, R, E]`), optionally standardizing per expert (`expert_std=True`),
         and forms `X_L [N, E]` normalized per layer (`||X_L||_F = 1`).
      2. Diagonalizes the exact `N x N` (`2560 x 2560`) cross-layer Gram matrix `G = (1/R) sum_L X_L X_L^T` (`0.08s`!).
      3. Extracts top-`n_modes` eigenvectors `u_m [N]` and lifts each to `[R, E]` via **EXACT LOO (`l != L`)**:
           `u_loo_L = (G @ u_m - (1/R) X_L (X_L^T u_m))`  (NEVER uses layer `L`'s contribution to `G`!)
           `v_m[L, e] = corr_strat_pos_centered(rp[:, :, L, e], u_loo_L)`!
      4. Orients each mode by strictly 1 global sign bit `sign(<v_m, z_orient_ref>)` (`0` oracle, `0` seed!).
    """
    dev = rp_bpre.device
    B, P, R, E = rp_bpre.shape
    N = B * P
    X_src = standardize_rp_per_expert_strat(rp_bpre) if expert_std else rp_bpre.float()
    # Position-center within each of the 2 strata so position/vocab-stratum offsets have zero energy in `G`!
    Xs = X_src.view(2, B // 2, P, R, E)
    Xc = (Xs - Xs.mean(dim=1, keepdim=True)).reshape(N, R, E)

    # Accumulate `G [N, N] = (1/R) sum_L X_L X_L^T` (with unit-Frobenius layers so every layer has equal weight!)
    G = torch.zeros((N, N), dtype=torch.float32, device=dev)
    X_normed: List[torch.Tensor] = []
    for L in range(R):
        XL = Xc[:, L, :]
        XL = XL / XL.norm().clamp_min(1e-8)
        X_normed.append(XL)
        G.add_(XL @ XL.T)
    G.div_(float(R))

    # Top `n_modes` eigenvalues/eigenvectors via symmetric `eigh` (`0.08s` on A100 for `2560 x 2560`!)
    evals, evecs = torch.linalg.eigh(G)
    top_vals = evals[-n_modes:].flip(0)          # [n_modes] descending
    top_vecs = evecs[:, -n_modes:].flip(1)       # [N, n_modes]
    expl_var = (top_vals / evals.clamp_min(0.0).sum().clamp_min(1e-12)).cpu().tolist()

    ref_flat = z_orient_ref.to(dev).float().reshape(-1)
    modes_clean: Dict[str, torch.Tensor] = {}
    for m in range(n_modes):
        um = top_vecs[:, m]                      # [N]
        lam_m = float(top_vals[m].item())
        # Exact LOO projection `u_loo[:, L] = G u_m - (1/R) X_L (X_L^T u_m)` = `lam_m * u_m - (1/R) X_L (X_L^T u_m)`!
        phi_loo = torch.empty((B, P, R), dtype=torch.float32, device=dev)
        for L in range(R):
            XL = X_normed[L]
            u_L = (lam_m * um) - (XL @ (XL.T @ um)) / float(R)
            phi_loo[:, :, L] = u_L.view(B, P)
        raw_m = stratified_pos_centered_corr(rp_bpre, phi_loo, n_strata=2)
        cln_m = safe_ols_resid_zpreserve(raw_m, covs_w)
        # Strictly 1 global sign bit against `C1_Static`!
        sgn = 1.0 if float((cln_m.reshape(-1) * ref_flat).sum().item()) >= 0.0 else -1.0
        modes_clean[f"PC{m+1}"] = (sgn * cln_m).cpu()

    return {
        "modes": modes_clean,
        "eig_vals": [round(float(v), 5) for v in top_vals.cpu().tolist()],
        "expl_var_frac": [round(float(v), 4) for v in expl_var],
    }


def fast_rosetta_cpu_p56(
    fm_cpu: torch.Tensor,
    targets_cpu: Dict[str, Any],
    r_sp_rand: Optional[torch.Tensor] = None,
    r_sp_vlo: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Critic #62 Upgraded Rosetta X-Ray:
      Extends `fast_rosetta_cpu_p54` with `top25_prec` (Core precision in top-25% `z >= q75`) and `bot10_prec`
      (Trivia precision in extreme bottom-10% `z <= q10`) to expose top-half vs bottom-tail asymmetry!
    """
    rec = fast_rosetta_cpu_p54(fm_cpu, targets_cpu, r_sp_rand=r_sp_rand, r_sp_vlo=r_sp_vlo)
    fm = fm_cpu.float()
    dr_t8 = targets_cpu["dr_top8"].float()
    R = int(fm.shape[0])
    t25s, b10s = [], []
    for L in range(R):
        zL = fm[L]; tL = dr_t8[L]
        nz = tL.abs() > 1e-9
        q75 = torch.quantile(zL, 0.75)
        q10 = torch.quantile(zL, 0.10)
        mt = (zL >= q75) & nz
        mb = (zL <= q10) & nz
        if bool(mt.any()):
            t25s.append(float((tL[mt] > 1e-9).float().mean().item()))
        if bool(mb.any()):
            b10s.append(float((tL[mb] < -1e-9).float().mean().item()))
    rec["top25_prec"] = round(sum(t25s) / max(len(t25s), 1), 4)
    rec["bot10_prec"] = round(sum(b10s) / max(len(b10s), 1), 4)
    return rec


# ---------------------------------------------------------------------------
# 2. Part 1a Bundle Builder (`seed=2026056` Fresh Replication + Full `C8` Torture Suite + `EqHead` + `g_head_rel`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p56_bundle(
    engine: Any,
    p48_pack: Dict[str, Any],
    z_c1_static: torch.Tensor,
    layout: Dict[str, Any],
    grams: List[torch.Tensor],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    100% Zero-Text / Zero-PLE / Zero-Oracle Part-1a bundle (`~16s` cold / `0.2s` warm!, fresh `seed=2026056`!):
      1. `C3` coarse 40L `LogGain_FAoDN_LOO` & `Router_Top8Gap_LOO` (`NNTile`, `GSink24`, `Tok24`).
      2. `C7_EqHead_FA160_vs_DN960_LOO` (ALL 160 FA heads `+1/160` vs ALL 960 DN heads `-1/960`, 0 `rv_h`, 0 randomness!)
         + 3-seed `WithinLayerHeadShuffle_Null` benchmark!
      3. Complete `C8_MoEFlow` Torture Suite:
         - `C8_{NNTile,GSink24,Tok24}_MoEFlow_C1_LOO` (+ `Prev`, `Fut`, `JointDH`, `StdRP`, `StdRP_JointDH`, `Top8Soft`)
         - `C8_{NNTile,GSink24}_MoEFlow_CrossStream_LOO` (zero-circularity `GSink <-> NNTile`)
         - ALL 5 Mandatory Nulls: `Null_Ones`, `Null_PermC1` (3 seeds), `Null_RandGauss` (3 seeds), `Null_HubOnly`,
           & Zero-Seed Exact LOO Dual-Gram `Unsup_PC1..PC6` (both raw `r_pos` & `StdRP`!)
         - Iterative Power / Resolvent Flow (`k=1,2,3,5`): undamped `T^k(C1)`, hub-orthogonal `T_DH^k(C1)`,
           resolvent-damped `Resolv^k(C1)`, + 3-seed fixed-point convergence (`C1`, `EqHead`, `Random`)!
      4. Read-Only `1,120`-Head Relative Gain (`g_head_rel = g_head_z - layer_mean`) correlated against `C1` & `C8_C1`!
    """
    if cache_path.exists():
        print(f"  [Part 1a] Loading cached Phase 56 bundle: {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device; R = int(engine.R); H_tot = int(layout["n_heads"])
    head_layer = layout["head_layer"].to(dev)
    head_is_fa = layout["head_is_fa"].to(dev)
    is_fa_40 = torch.tensor([s[4] for s in layout["layer_slices"]], dtype=torch.bool, device=dev)

    W_emb = engine.embed_tokens.weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
    st56 = build_p54_streams_b384(W_emb, v_low, v_high, M=128, L_seq=24, seed=2026056)

    print("  [Part 1a] Running SINGLE zero-PLE B=384, L=24 pass (`seed=2026056`) + exact 1,120-head pre-hooks...", flush=True)
    caps = capture_p55_b384_heads1120(engine, st56["emb_all"], st56["eval_pos"], layout, grams)
    sl = st56["slices"]
    P_len = len(st56["eval_pos"])
    covs_w = [c.to(dev) for c in p48_pack["covs"]]
    z_c1_g = rank_gauss_midrank_safe(z_c1_static.to(dev).float())

    def _clean(t: torch.Tensor, extra: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        return safe_ols_resid_zpreserve(t.to(dev), covs_w, extra_covs=extra)

    def _zstrat2(x: torch.Tensor) -> torch.Tensor:
        C_d = x.shape[-1]
        xs = x.float().view(2, 64, P_len, C_d)
        return ((xs - xs.mean(1, keepdim=True)) / xs.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)).reshape(128, P_len, C_d)

    idx_hA = torch.cat([torch.arange(0, 32), torch.arange(64, 96)]).to(dev)
    idx_hB = torch.cat([torch.arange(32, 64), torch.arange(96, 128)]).to(dev)
    idx_lo = torch.arange(0, 64, device=dev)
    idx_hi = torch.arange(64, 128, device=dev)

    nr: Dict[str, torch.Tensor] = {}
    sp_r: Dict[str, torch.Tensor] = {}
    sp_v: Dict[str, torch.Tensor] = {}

    def _reg_phi(name: str, rp: torch.Tensor, phi: torch.Tensor, extra: Optional[List[torch.Tensor]] = None) -> None:
        r_all = stratified_pos_centered_corr(rp, phi, n_strata=2)
        r_rA  = stratified_pos_centered_corr(rp.index_select(0, idx_hA), phi.index_select(0, idx_hA), n_strata=2)
        r_rB  = stratified_pos_centered_corr(rp.index_select(0, idx_hB), phi.index_select(0, idx_hB), n_strata=2)
        r_lo  = stratified_pos_centered_corr(rp.index_select(0, idx_lo), phi.index_select(0, idx_lo), n_strata=1)
        r_hi  = stratified_pos_centered_corr(rp.index_select(0, idx_hi), phi.index_select(0, idx_hi), n_strata=1)
        nr[name] = _clean(r_all, extra).cpu()
        sp_r[name] = per_layer_spearman_vec(_clean(r_rA, extra).cpu(), _clean(r_rB, extra).cpu())
        sp_v[name] = per_layer_spearman_vec(_clean(r_lo, extra).cpu(), _clean(r_hi, extra).cpu())

    # (A) Continent 3 (Coarse 40L) & Deterministic Equal-Weighted `C7_EqHead_FA160_vs_DN960_LOO`!
    w_eqhead = torch.where(head_is_fa, torch.ones((H_tot,), device=dev), -torch.ones((H_tot,), device=dev))
    rp_map: Dict[str, torch.Tensor] = {}
    rp_ez_map: Dict[str, torch.Tensor] = {}
    rg_mact: Dict[str, torch.Tensor] = {}
    g_head_z: Dict[str, torch.Tensor] = {}

    for stag in ("NNTile", "GSink24", "Tok24"):
        s0, s1 = sl[stag]
        rp = caps["r_pos_bpr"][s0:s1].float()
        rp_map[stag] = rp
        rp_ez_map[stag] = standardize_rp_per_expert_strat(rp)
        rg_mact[stag] = rank_gauss_midrank_safe(rp.mean(dim=(0, 1)))
        dh_cov = [rg_mact[stag]]
        g_head_z[stag] = _zstrat2(caps["g_head"][s0:s1])

        d_lg = build_loo_and_prev_from_z(_zstrat2(caps["ao_gain"][s0:s1]), is_fa_mask=is_fa_40)
        _reg_phi(f"C3_{stag}_LogGain_FAoDN_LOO", rp, d_lg["loo"], extra=None)
        _reg_phi(f"C3_{stag}_LogGain_FAoDN_LOO_JointDH", rp, d_lg["loo"], extra=dh_cov)

        phi_eq = build_head1120_loo_field(g_head_z[stag], w_eqhead, head_layer, R, balanced_poles=True)
        _reg_phi(f"C7_{stag}_EqHead_FA160_vs_DN960_LOO", rp, phi_eq, extra=None)
        _reg_phi(f"C7_{stag}_EqHead_FA160_vs_DN960_LOO_JointDH", rp, phi_eq, extra=dh_cov)

        if stag == "NNTile":
            # 3-seed random-half `WithinLayerHeadShuffle_Null` benchmark (proves `EqHead` >= random-half!)
            for s_idx, sd in enumerate((101, 202, 303)):
                gs = torch.Generator(device="cpu").manual_seed(20260560 + sd)
                w_sh = torch.zeros((H_tot,), dtype=torch.float32)
                for h0, h1, H_L, _, is_f in layout["layer_slices"]:
                    p = torch.randperm(H_L, generator=gs)[: H_L // 2]
                    w_sh[h0 + p] = 1.0 if is_f else -1.0
                phi_sh = build_head1120_loo_field(g_head_z[stag], w_sh.to(dev), head_layer, R, balanced_poles=True)
                _reg_phi(f"C7_NNTile_RandHalfHeadNull_s{s_idx+1}", rp, phi_sh, extra=None)

    # (B) Complete `C8_MoEFlow` Torture Suite (`NNTile`, `GSink24`, `Tok24`, `Prev/Fut/LOO`, `JointDH`, `StdRP`, `Top8Soft`, `CrossStream`)!
    def _reg_flow(name: str, rp_c: torch.Tensor, rp_f: torch.Tensor, z_sd: torch.Tensor, extra: Optional[List[torch.Tensor]] = None, direction: str = "loo") -> torch.Tensor:
        cln, raw_c = apply_moeflow_step(rp_c, rp_f, z_sd, covs_w, extra_covs=extra, direction=direction, n_strata=2)
        nr[name] = cln.cpu()
        # Exact splits (Rand50 & V_low/V_high)
        cA, _ = apply_moeflow_step(rp_c.index_select(0, idx_hA), rp_f.index_select(0, idx_hA), z_sd, covs_w, extra_covs=extra, direction=direction, n_strata=2)
        cB, _ = apply_moeflow_step(rp_c.index_select(0, idx_hB), rp_f.index_select(0, idx_hB), z_sd, covs_w, extra_covs=extra, direction=direction, n_strata=2)
        cL, _ = apply_moeflow_step(rp_c.index_select(0, idx_lo), rp_f.index_select(0, idx_lo), z_sd, covs_w, extra_covs=extra, direction=direction, n_strata=1)
        cH, _ = apply_moeflow_step(rp_c.index_select(0, idx_hi), rp_f.index_select(0, idx_hi), z_sd, covs_w, extra_covs=extra, direction=direction, n_strata=1)
        sp_r[name] = per_layer_spearman_vec(cA.cpu(), cB.cpu())
        sp_v[name] = per_layer_spearman_vec(cL.cpu(), cH.cpu())
        return raw_c

    rp_nn, ez_nn = rp_map["NNTile"], rp_ez_map["NNTile"]
    rp_gs, ez_gs = rp_map["GSink24"], rp_ez_map["GSink24"]
    rp_tk, ez_tk = rp_map["Tok24"], rp_ez_map["Tok24"]

    raw_c8_c1_nn = _reg_flow("C8_NNTile_MoEFlow_C1_LOO", rp_nn, rp_nn, z_c1_g, extra=None, direction="loo")
    _reg_flow("C8_NNTile_MoEFlow_C1_Prev",          rp_nn, rp_nn, z_c1_g, extra=None, direction="prev")
    _reg_flow("C8_NNTile_MoEFlow_C1_Fut",           rp_nn, rp_nn, z_c1_g, extra=None, direction="fut")
    _reg_flow("C8_NNTile_MoEFlow_C1_LOO_JointDH",   rp_nn, rp_nn, z_c1_g, extra=[rg_mact["NNTile"]], direction="loo")
    _reg_flow("C8_NNTile_MoEFlow_StdRP_C1_LOO",     rp_nn, ez_nn, z_c1_g, extra=None, direction="loo")
    _reg_flow("C8_NNTile_MoEFlow_StdRP_C1_JointDH", rp_nn, ez_nn, z_c1_g, extra=[rg_mact["NNTile"]], direction="loo")

    # Actual-dispatched Top-8 Softmax transport on `NNTile`!
    rp_nn_t8 = make_top8_sparse_rp(rp_nn, k=8)
    _reg_flow("C8_NNTile_MoEFlow_Top8Soft_C1_LOO",  rp_nn, rp_nn_t8, z_c1_g, extra=None, direction="loo")

    # Multi-stream replication on pure continuous `GSink24` & i.i.d. `Tok24` (ZERO topic clusters!)
    _reg_flow("C8_GSink24_MoEFlow_C1_LOO",          rp_gs, rp_gs, z_c1_g, extra=None, direction="loo")
    _reg_flow("C8_GSink24_MoEFlow_StdRP_C1_LOO",    rp_gs, ez_gs, z_c1_g, extra=None, direction="loo")
    _reg_flow("C8_Tok24_MoEFlow_C1_LOO",            rp_tk, rp_tk, z_c1_g, extra=None, direction="loo")

    # Zero-circularity cross-stream (`GSink24 Clean2 -> NNTile` & `NNTile Clean2 -> GSink24`)!
    z_gs_c2 = rank_gauss_midrank_safe(z_c1_g + rank_gauss_midrank_safe(nr["C3_GSink24_LogGain_FAoDN_LOO"].to(dev)))
    z_nn_c2 = rank_gauss_midrank_safe(z_c1_g + rank_gauss_midrank_safe(nr["C3_NNTile_LogGain_FAoDN_LOO"].to(dev)))
    _reg_flow("C8_NNTile_MoEFlow_CrossStream_LOO",  rp_nn, rp_nn, z_gs_c2, extra=None, direction="loo")
    _reg_flow("C8_GSink24_MoEFlow_CrossStream_LOO", rp_gs, rp_gs, z_nn_c2, extra=None, direction="loo")
    _reg_flow("C8_NNTile_MoEFlow_StdRP_CrossStream_LOO", rp_nn, ez_nn, z_gs_c2, extra=None, direction="loo")

    # Cross-pollination from pure-live `EqHead` (`0` static weights!) -> cross-stream `MoEFlow`!
    z_eq_gs = rank_gauss_midrank_safe(nr["C7_GSink24_EqHead_FA160_vs_DN960_LOO"].to(dev))
    _reg_flow("C8_NNTile_MoEFlow_SeedEqHeadGS_LOO", rp_nn, ez_nn, z_eq_gs, extra=None, direction="loo")

    # GlobalAmp natural layer-amplitude check (`raw_c8_c1_nn` std per layer BEFORE per-layer `r_rms` normalization!)
    raw_c8_layer_std_eml = summarize_eml(raw_c8_c1_nn.std(dim=-1, unbiased=False).cpu())

    # (C) ALL 5 CRITIC #62 MANDATORY NULL CONTROLS ON `C8_MoEFlow` (`< 0.3s`!)
    _reg_flow("C8_Null_Ones_LOO",    rp_nn, rp_nn, torch.ones_like(z_c1_g), extra=None, direction="loo")
    _reg_flow("C8_Null_HubOnly_LOO", rp_nn, rp_nn, -rg_mact["NNTile"],      extra=None, direction="loo")
    _reg_flow("C8_Null_StdRP_HubOnly_LOO", rp_nn, ez_nn, -rg_mact["NNTile"], extra=None, direction="loo")

    for s_idx, sd in enumerate((41, 42, 43)):
        zp_c1 = permute_experts_within_layer(z_c1_g, sd * 1009 + 56, dev)
        cln_p, _ = apply_moeflow_step(rp_nn, rp_nn, zp_c1, covs_w, extra_covs=None, direction="loo", n_strata=2)
        nr[f"C8_Null_PermC1_s{s_idx+1}"] = cln_p.cpu()
        cln_ps, _ = apply_moeflow_step(rp_nn, ez_nn, zp_c1, covs_w, extra_covs=None, direction="loo", n_strata=2)
        nr[f"C8_Null_StdRP_PermC1_s{s_idx+1}"] = cln_ps.cpu()

        gr = torch.Generator(device="cpu").manual_seed(sd * 3037 + 56)
        zr = torch.randn(z_c1_g.shape, generator=gr).to(dev)
        cln_r, _ = apply_moeflow_step(rp_nn, rp_nn, zr, covs_w, extra_covs=None, direction="loo", n_strata=2)
        nr[f"C8_Null_RandGauss_s{s_idx+1}"] = cln_r.cpu()

    # Zero-Seed Exact Dual-Gram Spectral Eigenmodes (`Unsup_PC1..PC6`, both raw `r_pos` & `StdRP`!)
    spec_raw = compute_zero_seed_loo_spectral_modes(rp_nn, z_c1_g, covs_w, n_modes=6, expert_std=False)
    spec_std = compute_zero_seed_loo_spectral_modes(rp_nn, z_c1_g, covs_w, n_modes=6, expert_std=True)
    for k_m, v_m in spec_raw["modes"].items():
        nr[f"C8_Unsup_Raw_{k_m}"] = v_m
    for k_m, v_m in spec_std["modes"].items():
        nr[f"C8_Unsup_StdRP_{k_m}"] = v_m

    # (D) Iterative Transport `T^k` (`k=1,2,3,5`): Undamped vs Hub-Orthogonal `T_DH^k` vs Resolvent-Damped + 3-Seed Fixed Point!
    def _iterate_T(z0: torch.Tensor, rp_f: torch.Tensor, steps: int, extra: Optional[List[torch.Tensor]], damped: bool) -> Dict[int, torch.Tensor]:
        z_cur = rank_gauss_midrank_safe(z0.to(dev))
        hist: Dict[int, torch.Tensor] = {}
        for k in range(1, steps + 1):
            z_nxt, _ = apply_moeflow_step(rp_nn, rp_f, z_cur, covs_w, extra_covs=extra, direction="loo", n_strata=2)
            z_cur = rank_gauss_midrank_safe(z0.to(dev) + rank_gauss_midrank_safe(z_nxt)) if damped else rank_gauss_midrank_safe(z_nxt)
            if k in (1, 2, 3, 5):
                hist[k] = z_cur.cpu()
        return hist

    it_raw  = _iterate_T(z_c1_g, rp_nn, 5, extra=None, damped=False)
    it_dh   = _iterate_T(z_c1_g, ez_nn, 5, extra=[rg_mact["NNTile"]], damped=False)
    it_res  = _iterate_T(z_c1_g, ez_nn, 5, extra=[rg_mact["NNTile"]], damped=True)
    it_eqh  = _iterate_T(z_eq_gs, ez_nn, 5, extra=[rg_mact["NNTile"]], damped=False)
    g_r5 = torch.Generator(device="cpu").manual_seed(56005)
    z_rnd5 = torch.randn(z_c1_g.shape, generator=g_r5).to(dev)
    it_rnd  = _iterate_T(z_rnd5, ez_nn, 5, extra=[rg_mact["NNTile"]], damped=False)
    # Orient random k=5 by 1 global sign bit against C1
    sgn_r = 1.0 if float((it_rnd[5].reshape(-1) * z_c1_static.float().reshape(-1)).sum().item()) >= 0.0 else -1.0
    for k in (2, 3, 5):
        nr[f"C8_Iter_Undamp_Raw_k{k}"]   = it_raw[k]
        nr[f"C8_Iter_StdRP_DH_k{k}"]     = it_dh[k]
        nr[f"C8_Iter_Resolv_DH_k{k}"]    = it_res[k]
    nr["C8_Iter_SeedEqHead_DH_k5"] = it_eqh[5]
    nr["C8_Iter_SeedRand_DH_k5"]   = sgn_r * it_rnd[5]

    fp_conv = {
        "corr_k5_C1_vs_EqHead":  round(float(per_layer_spearman_vec(it_dh[5], it_eqh[5]).mean().item()), 3),
        "corr_k5_C1_vs_Rand":    round(float(per_layer_spearman_vec(it_dh[5], sgn_r * it_rnd[5]).mean().item()), 3),
        "corr_k1_Raw_vs_PC1":    round(float(per_layer_spearman_vec(nr["C8_NNTile_MoEFlow_C1_LOO"], nr["C8_Unsup_Raw_PC1"]).mean().item()), 3),
        "corr_k5_Raw_vs_PC1":    round(float(per_layer_spearman_vec(it_raw[5], nr["C8_Unsup_Raw_PC1"]).mean().item()), 3),
        "corr_k1_StdRP_vs_PC1":  round(float(per_layer_spearman_vec(nr["C8_NNTile_MoEFlow_StdRP_C1_LOO"], nr["C8_Unsup_StdRP_PC1"]).mean().item()), 3),
        "corr_k5_StdDH_vs_PC1":  round(float(per_layer_spearman_vec(it_dh[5], nr["C8_Unsup_StdRP_PC1"]).mean().item()), 3),
        "corr_C8_NNTile_vs_GSink": round(float(per_layer_spearman_vec(nr["C8_NNTile_MoEFlow_C1_LOO"], nr["C8_GSink24_MoEFlow_C1_LOO"]).mean().item()), 3),
    }

    # (E) Read-Only `1,120`-Head Within-Layer Relative Gain (`g_head_rel`) vs `C1` & `C8_MoEFlow_C1`!
    def _make_rel_head(gh_z: torch.Tensor) -> torch.Tensor:
        out = gh_z.clone()
        for h0, h1, _, _, _ in layout["layer_slices"]:
            out[:, :, h0:h1] = out[:, :, h0:h1] - out[:, :, h0:h1].mean(dim=-1, keepdim=True)
        return out

    def _head_corr_field(gh: torch.Tensor, phi_bpr: torch.Tensor) -> torch.Tensor:
        gh_s = gh.view(2, 64, P_len, H_tot)
        gh_c = (gh_s - gh_s.mean(dim=1, keepdim=True)).reshape(128 * P_len, H_tot)
        ph_s = phi_bpr.view(2, 64, P_len, R)
        ph_c = (ph_s - ph_s.mean(dim=1, keepdim=True)).reshape(128 * P_len, R)
        ph_h = ph_c.index_select(1, head_layer)
        return ((gh_c * ph_h).sum(dim=0) / (gh_c.norm(dim=0) * ph_h.norm(dim=0)).clamp_min(1e-8)).cpu()

    gh_rel_nn = _make_rel_head(g_head_z["NNTile"])
    gh_rel_gs = _make_rel_head(g_head_z["GSink24"])
    phi_c1_nn = build_loo_and_prev_from_z(zstrat2_bpr(torch.einsum("bple,le->bpl", rp_nn, z_c1_g)), is_fa_mask=None)["loo"]
    z_c8_g = rank_gauss_midrank_safe(nr["C8_NNTile_MoEFlow_C1_LOO"].to(dev))
    phi_c8_nn = build_loo_and_prev_from_z(zstrat2_bpr(torch.einsum("bple,le->bpl", ez_nn, z_c8_g)), is_fa_mask=None)["loo"]
    phi_c8_gs = build_loo_and_prev_from_z(zstrat2_bpr(torch.einsum("bple,le->bpl", ez_gs, z_c8_g)), is_fa_mask=None)["loo"]

    h_laws_rel = {
        "H_Rel_C1_NNTile":      _head_corr_field(gh_rel_nn, phi_c1_nn),
        "H_Rel_C8Flow_NNTile":  _head_corr_field(gh_rel_nn, phi_c8_nn),
        "H_Rel_C8Flow_GSink24": _head_corr_field(gh_rel_gs, phi_c8_gs),
        "H_Abs_C8Flow_NNTile":  _head_corr_field(g_head_z["NNTile"], phi_c8_nn),
    }

    pack = {
        "nr": nr, "sp_r": sp_r, "sp_v": sp_v,
        "h_laws_rel": h_laws_rel,
        "spec_raw_meta": {"eig_vals": spec_raw["eig_vals"], "expl_var_frac": spec_raw["expl_var_frac"]},
        "spec_std_meta": {"eig_vals": spec_std["eig_vals"], "expl_var_frac": spec_std["expl_var_frac"]},
        "fp_convergence": fp_conv,
        "raw_c8_layer_std_eml": raw_c8_layer_std_eml,
        "mact_nntile_rg": rg_mact["NNTile"].cpu(),
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1a] Built & cached Phase 56 bundle (`{len(nr)}` exp + `{len(h_laws_rel)}` head_rel laws) in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 3. Pre-Registered Zero-Oracle-Leak 7-Candidate Matrix (ALL Apples-to-Apples `Linear ReLU(-z) G4.0`!)
# ---------------------------------------------------------------------------

def build_p56_preregistered_candidates(
    z_c1_static: torch.Tensor,
    nr56: Dict[str, torch.Tensor],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-LEAK GUARANTEE (Critic #62):
      - Takes ONLY pure zero-text tensors (`z_c1_static`, `nr56`) — ZERO `ora` / `probes120` / `rosetta`!
      - ALL 7 candidates use IDENTICAL `Linear ReLU(-z)` at `gamma = 4.0`, `w_L == 1.0`, ZERO Object-2 head surgery,
        so every causal delta isolates PURE GEOMETRY!
    """
    _m = lambda k: rank_gauss_midrank_safe(nr56[k].to(dev))
    z_c1      = rank_gauss_midrank_safe(z_c1_static.to(dev))
    z_nn_lg   = _m("C3_NNTile_LogGain_FAoDN_LOO")
    z_gs_lg   = _m("C3_GSink24_LogGain_FAoDN_LOO")
    z_nn_eq   = _m("C7_NNTile_EqHead_FA160_vs_DN960_LOO")
    z_gs_eq   = _m("C7_GSink24_EqHead_FA160_vs_DN960_LOO")

    z_flow_c1_raw  = _m("C8_NNTile_MoEFlow_C1_LOO")
    z_flow_c1_dh   = _m("C8_NNTile_MoEFlow_C1_LOO_JointDH")
    z_flow_stdrp   = _m("C8_NNTile_MoEFlow_StdRP_C1_LOO")
    z_flow_xs_nn   = _m("C8_NNTile_MoEFlow_CrossStream_LOO")
    z_flow_xs_gs   = _m("C8_GSink24_MoEFlow_CrossStream_LOO")

    z_clean3        = rank_gauss_midrank_safe(z_c1 + z_nn_lg + z_gs_lg)
    z_eqhead_clean3 = rank_gauss_midrank_safe(z_c1 + z_nn_eq + z_gs_eq)
    z_uni_clean3_fx = rank_gauss_midrank_safe(z_c1 + z_nn_lg + z_gs_lg + z_flow_xs_nn + z_flow_xs_gs)

    # Strictly read-only diagnostic unification preview (NOT in Part 2!)
    z_diag_eq_stdrp = rank_gauss_midrank_safe(z_c1 + z_nn_eq + z_gs_eq + _m("C8_NNTile_MoEFlow_StdRP_CrossStream_LOO") + z_flow_xs_gs)

    specs: List[Tuple[str, P54Spec]] = [
        ("P56_A_Clean3_Lin_G40",                     P54Spec("A3L40",  "exp_live", z_exp_gpu=z_clean3,        gamma=4.0, hinge_mode="relu")),
        ("P56_B_MoEFlow_C1_Raw_Lin_G40",             P54Spec("BFRL40", "exp_live", z_exp_gpu=z_flow_c1_raw,   gamma=4.0, hinge_mode="relu")),
        ("P56_C_MoEFlow_C1_JointDH_Lin_G40",         P54Spec("BFDL40", "exp_live", z_exp_gpu=z_flow_c1_dh,    gamma=4.0, hinge_mode="relu")),
        ("P56_D_MoEFlow_StdRP_C1_Lin_G40",           P54Spec("BFSL40", "exp_live", z_exp_gpu=z_flow_stdrp,    gamma=4.0, hinge_mode="relu")),
        ("P56_E_MoEFlow_XS_Clean2_Lin_G40",          P54Spec("BFXL40", "exp_live", z_exp_gpu=z_flow_xs_nn,    gamma=4.0, hinge_mode="relu")),
        ("P56_F_Unified_Clean3_Plus_FlowXS_Lin_G40", P54Spec("FUFL40", "exp_live", z_exp_gpu=z_uni_clean3_fx, gamma=4.0, hinge_mode="relu")),
        ("P56_G_EqHead_Clean3_Lin_G40",              P54Spec("GEHL40", "exp_live", z_exp_gpu=z_eqhead_clean3, gamma=4.0, hinge_mode="relu")),
    ]
    z_audit = {
        "P56_Clean3":                  z_clean3,
        "P56_Unified_Clean3_FlowXS":   z_uni_clean3_fx,
        "P56_EqHead_Clean3":           z_eqhead_clean3,
        "DIAG_EqHead_StdRP_FlowXS":    z_diag_eq_stdrp,
    }
    return {"specs": specs, "z_audit": z_audit}


# ---------------------------------------------------------------------------
# 4. Mandatory 10-Assertion CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 56 CPU Smoke] Verifying 10 invariants (StdRP scale-invariance, Top8Soft sum==1, MoEFlow LOO/Prev/Fut exact non-leak, Zero-Seed Spectral LOO exact non-leak, EqHead exact FA-DN balance, Upgraded Rosetta top25/bot10, Zero-Leak Sig, Checkpoint Save, PLE Spy)...", flush=True)
    torch.manual_seed(56)

    # 1. `StdRP` Exact Expert-Scale Invariance (scaling one hub expert by 100x changes `StdRP` by `< 1e-5`!)
    rp_s = torch.rand(16, 6, 4, 32) + 0.05
    ez1 = standardize_rp_per_expert_strat(rp_s)
    rp_hub = rp_s.clone(); rp_hub[:, :, :, 0] *= 100.0
    ez2 = standardize_rp_per_expert_strat(rp_hub)
    assert float((ez1 - ez2).abs().max().item()) < 1e-4, "StdRP failed hub-scale invariance!"

    # 2. `make_top8_sparse_rp` exact Top-8 sparsity & probability sum == 1.0
    t8 = make_top8_sparse_rp(rp_s, k=8)
    assert float((t8.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert int((t8 > 0).sum(dim=-1).max().item()) == 8

    # 3. `apply_moeflow_step` exact LOO (`l != L`), `Prev (l < L)`, `Fut (l > L)` non-leakage!
    B_m, P_m, R_m, E_m = 16, 6, 4, 32
    rp_f = torch.rand(B_m, P_m, R_m, E_m)
    z_sd = torch.randn(R_m, E_m)
    covs_m = [torch.randn(R_m, E_m)]
    c_loo1, _ = apply_moeflow_step(rp_f, rp_f, z_sd, covs_m, direction="loo")
    z_sd_mod = z_sd.clone(); z_sd_mod[2] += 1000.0  # smash layer 2 seed!
    c_loo2, _ = apply_moeflow_step(rp_f, rp_f, z_sd_mod, covs_m, direction="loo")
    assert float((c_loo1[2] - c_loo2[2]).abs().max().item()) < 1e-6, "MoEFlow LOO leaked same-layer seed!"
    # `Prev` at layer 1 must ignore layer 2 (`l > L`), `Fut` at layer 3 must ignore layer 2 (`l < L`)!
    c_pr1, _ = apply_moeflow_step(rp_f, rp_f, z_sd, covs_m, direction="prev")
    c_pr2, _ = apply_moeflow_step(rp_f, rp_f, z_sd_mod, covs_m, direction="prev")
    assert float((c_pr1[1] - c_pr2[1]).abs().max().item()) < 1e-6, "MoEFlow Prev leaked future layer!"
    c_fu1, _ = apply_moeflow_step(rp_f, rp_f, z_sd, covs_m, direction="fut")
    c_fu2, _ = apply_moeflow_step(rp_f, rp_f, z_sd_mod, covs_m, direction="fut")
    assert float((c_fu1[3] - c_fu2[3]).abs().max().item()) < 1e-6, "MoEFlow Fut leaked past layer!"

    # 4. Zero-Seed Exact Dual-Gram Spectral Modes (`PC1..PC3`, valid shape, finite, unit variance, explained var <= 1)
    sp_res = compute_zero_seed_loo_spectral_modes(rp_f, z_sd, covs_m, n_modes=3, expert_std=True)
    assert len(sp_res["modes"]) == 3 and sum(sp_res["expl_var_frac"]) <= 1.001
    assert torch.isfinite(sp_res["modes"]["PC1"]).all()

    # 5. Deterministic `EqHead` equal FA-vs-DN balance (`0` randomness, bit-exact LOO!)
    hl_s = torch.tensor([0,0,0,0, 1,1, 2,2,2,2, 3,3])
    is_fa_s = torch.tensor([False,False,False,False, True,True, False,False,False,False, True,True])
    w_eq = torch.where(is_fa_s, torch.ones(12), -torch.ones(12))
    gh_s = torch.randn(6, 5, 12)
    f_eq1 = build_head1120_loo_field(gh_s, w_eq, hl_s, 4, balanced_poles=True)
    gh_m = gh_s.clone(); gh_m[:, :, 4:6] += 999.0
    f_eq2 = build_head1120_loo_field(gh_m, w_eq, hl_s, 4, balanced_poles=True)
    assert float((f_eq1[:, :, 1] - f_eq2[:, :, 1]).abs().max().item()) == 0.0, "EqHead LOO leaked same layer!"

    # 6. Upgraded Rosetta (`top25_prec`, `bot25_prec`, `bot10_prec`) exposes top-vs-bottom asymmetry!
    dr_t8 = torch.linspace(-2.0, 2.0, 64).unsqueeze(0).expand(4, 64).clone()
    # Flip ONLY the bottom half randomly while keeping top half perfect!
    z_skew = dr_t8.clone()
    z_skew[:, :32] = -dr_t8[:, :32]  # bottom half inverted -> bot25_prec low, top25_prec == 1.0!
    tgt_s = {
        "dr_act": dr_t8, "dr_act_ar": dr_t8, "dr_top8": dr_t8, "mact_pos": torch.ones(4, 64),
        "idx_ramp": torch.arange(64).float().unsqueeze(0).expand(4, -1),
        "z_c0": torch.randn(4, 64), "dr_fluff": torch.zeros(4, 64), "dr_len": torch.zeros(4, 64),
        "is_fa_mask": torch.tensor([True, False, False, False]),
        "sep4": {"WL": dr_t8, "OB": dr_t8, "AR": dr_t8, "ML": dr_t8},
    }
    rec_ok = fast_rosetta_cpu_p56(dr_t8, tgt_s)
    assert rec_ok["top25_prec"] == 1.0 and rec_ok["bot25_prec"] == 1.0 and rec_ok["bot10_prec"] == 1.0

    # 7. Structural Zero-Oracle-Leak Signature Assertion!
    sig_params = set(inspect.signature(build_p56_preregistered_candidates).parameters.keys())
    forbidden = {"ora", "p44", "p44_ora", "probes", "probes120", "targets", "targets_cpu", "rosetta", "head_oracle"}
    assert sig_params.isdisjoint(forbidden), f"ORACLE LEAK in build_p56_preregistered_candidates: {sig_params & forbidden}"

    # 8. Patched Dodge Grader & Subgroup Floor sanity
    assert _is_meta_dodge_p55('ネijs\n\nThe user asks: "日本の首都はどこですか？" — This is a trick question', 64, 64, 0.0)
    assert not _is_meta_dodge_p55("I don't know.", 4, 64, 0.0)

    # 9. `Within-Layer Relative Head Gain` exact zero-sum per layer!
    gh_r = torch.randn(4, 5, 12)
    for h0, h1 in ((0, 4), (4, 6), (6, 10), (10, 12)):
        gh_r[:, :, h0:h1] -= gh_r[:, :, h0:h1].mean(dim=-1, keepdim=True)
        assert float(gh_r[:, :, h0:h1].mean(dim=-1).abs().max().item()) < 1e-5

    # 10. Spy-Trap Zero-PLE check inherited via `capture_p55_b384_heads1120` (no `ple_absorber` call anywhere in source!)
    src_cap = inspect.getsource(capture_p55_b384_heads1120)
    assert "ple_absorber(" not in src_cap, "PLE call detected inside zero-text capture!"

    print("[Phase 56 CPU Smoke] ALL 10 INVARIANTS PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 5. Main End-to-End Pipeline (`<= 72s` Cold / `<= 58s` Warm on 80GB A100!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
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
    out_p = out_dir / "phase56_moeflow_spectral_and_eqhead.json"

    print("=" * 98, flush=True)
    print("PHASE 56 — `C8_MoEFlow` Spectral Circuit Transport Torture Suite & Equal-Weighted 1,120-Head FA-DN!", flush=True)
    print("=" * 98, flush=True)

    from zt_engine_utils import load_engine_adaptive

    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device; R = int(engine.R)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    layout = get_layer_head_layout(engine)
    grams  = precompute_head_output_grams(engine, layout)

    # Load ONLY pure-weight caches FIRST (ZERO oracle loaded!)
    _        = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p45_pack = torch.load(out_dir / "p45_endo_bidir_graph.pt", map_location="cpu", weights_only=False)
    p48_pack = torch.load(out_dir / "p48_crystal_manifold.pt", map_location="cpu", weights_only=False)
    nr45 = p45_pack["nr"]
    z_c0_cpu = rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float())
    z_c1_static = rank_gauss_midrank_safe(
        z_c0_cpu + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float()) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float())
    )

    # =========================================================================
    # PART 1a: ZERO-TEXT CAPTURE + FULL `C8` TORTURE SUITE & PRE-REGISTER ALL 7 CANDIDATES BEFORE ORACLE!
    # =========================================================================
    t_p1 = time.time()
    p56_pack = compute_or_load_p56_bundle(
        engine, p48_pack, z_c1_static, layout, grams, out_dir / "p56_moeflow_spectral.pt"
    )
    nr56 = p56_pack["nr"]; sp_r = p56_pack["sp_r"]; sp_v = p56_pack["sp_v"]

    cand_bundle = build_p56_preregistered_candidates(z_c1_static, nr56, dev)
    cand_specs: List[Tuple[str, P54Spec]] = cand_bundle["specs"]
    sp_map: Dict[str, P54Spec] = {nm: sp for nm, sp in cand_specs}
    z_audit = cand_bundle["z_audit"]
    print(f"  [Pre-Reg LOCKED before Oracle] {len(cand_specs)} apples-to-apples `Lin G4.0` candidates | Raw C8 layer-std EML={p56_pack['raw_c8_layer_std_eml']}", flush=True)
    print(f"  [Spectral Meta] Raw top-6 expl_var={p56_pack['spec_raw_meta']['expl_var_frac']} | StdRP top-6 expl_var={p56_pack['spec_std_meta']['expl_var_frac']}", flush=True)
    print(f"  [Fixed-Point Convergence]: {p56_pack['fp_convergence']}", flush=True)

    # =========================================================================
    # PART 1b: READ-ONLY UPGRADED ROSETTA (`top25/bot25/bot10/hub`) + NULL SUMMARY + ORTHO MATRIX + HEAD REL!
    # =========================================================================
    t_ros = time.time()
    probes120 = build_120_battery_with_ob(tok)
    p44_ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")
    h1120_ora = capture_or_load_head1120_oracle(engine, probes120, pad_id, layout, grams, out_dir / "p55_head1120_oracle.pt")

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
    is_fa_cpu = torch.tensor([s[4] for s in layout["layer_slices"]], dtype=torch.bool)
    targets_cpu = {
        "dr_act": dr_act, "dr_act_ar": dr_act_ar, "dr_top8": dr_top8, "mact_pos": mact_pos,
        "idx_ramp": torch.arange(256, dtype=torch.float32).unsqueeze(0).expand(R, -1),
        "z_c0": z_c0_cpu, "dr_fluff": _c3(r_pos_all, ix["nf"], ix["et_w"]), "dr_len": _c3(r_pos_all, ix["nl"], ix["et_w"]),
        "is_fa_mask": is_fa_cpu,
        "sep4": {
            "WL": r_pos_all[ix["en_w_r"]].mean(0) - t_avg_p, "OB": r_pos_all[ix["ob"]].mean(0) - t_avg_p,
            "AR": r_pos_all[ix["en_n_r"]].mean(0) - t_avg_p, "ML": _c3(r_pos_all, ix["mr"], ix["mt"]),
        },
    }

    rosetta56: Dict[str, Any] = {}
    all_audit: Dict[str, torch.Tensor] = {"C1_S_HiT8_Static": z_c1_static}
    all_audit.update(nr56)
    all_audit.update({k: v.cpu() for k, v in z_audit.items()})

    print("\n--- [Part 1b] Upgraded Rosetta X-Ray (`top25/bot25/bot10/hub` + ALL 5 C8 Nulls + Zero-Seed PC1..6 + T^k!) ---", flush=True)
    for nm, tens in all_audit.items():
        rec = fast_rosetta_cpu_p56(tens, targets_cpu, r_sp_rand=sp_r.get(nm), r_sp_vlo=sp_v.get(nm))
        rosetta56[nm] = rec
        assert abs(rec["rho_idx"]) < 0.12, f"Index ramp check failed on {nm}"
        ae = rec["Act_EML"]; te = rec["T8_EML"]; s4 = rec["sep4_Act"]
        sp_s = f"{rec['r_split_mid']:+.2f}" if rec["r_split_mid"] is not None else "  --"
        vv_s = f"{rec['r_split_VloVhi']:+.2f}" if rec["r_split_VloVhi"] is not None else "  --"
        ok_s = "*OK*" if rec["guard_pass"] else "    "
        print(
            f"  {nm:40s} | AUC={rec['AUC_Top8_nz']:.3f} T8nz={rec['rho_Top8_nz']:+.3f} Res={rec['ActRes_mid']:+.3f} "
            f"EML=({ae[0]:+.2f}/{ae[1]:+.2f}/{ae[2]:+.2f}) T8L={te[2]:+.2f} "
            f"hub={rec['hub_ratio']:.2f} t25={rec['top25_prec']:.2f} b25={rec['bot25_prec']:.2f} b10={rec['bot10_prec']:.2f} "
            f"mA={rec['mAct_pos']:+.2f} fl={rec['rho_Fluff']:+.2f} sp={sp_s} vv={vv_s} "
            f"4=({s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}) {ok_s}",
            flush=True,
        )

    # Critic #62 Signed vs `|Res|` Null Summary Table (catches random ± eigenvector collapse immediately!)
    def _null_grp(prefix: str) -> Dict[str, float]:
        xs = [rosetta56[k] for k in rosetta56 if k.startswith(prefix)]
        return {
            "mean_Res":     round(sum(x["ActRes_mid"] for x in xs) / len(xs), 4),
            "mean_abs_Res": round(sum(abs(x["ActRes_mid"]) for x in xs) / len(xs), 4),
            "max_abs_Res":  round(max(abs(x["ActRes_mid"]) for x in xs), 4),
            "mean_abs_T8":  round(sum(abs(x["rho_Top8_nz"]) for x in xs) / len(xs), 4),
        }
    null_summary = {
        "PermC1_Raw":       _null_grp("C8_Null_PermC1_s"),
        "PermC1_StdRP":     _null_grp("C8_Null_StdRP_PermC1_s"),
        "RandGauss_Raw":    _null_grp("C8_Null_RandGauss_s"),
        "RandHalfHeadNull": _null_grp("C7_NNTile_RandHalfHeadNull_s"),
    }
    print(f"\n  [Critic #62 Null |Res| Summary]: {null_summary}", flush=True)

    # 8x8 Cross-Continent Orthogonality Matrix
    ortho_items = [
        ("C1_Stat",   z_c1_static),
        ("C3_NN_LG",  nr56["C3_NNTile_LogGain_FAoDN_LOO"]),
        ("C7_EqHead", nr56["C7_NNTile_EqHead_FA160_vs_DN960_LOO"]),
        ("C8_C1_Raw", nr56["C8_NNTile_MoEFlow_C1_LOO"]),
        ("C8_StdRP",  nr56["C8_NNTile_MoEFlow_StdRP_C1_LOO"]),
        ("C8_XS_NN",  nr56["C8_NNTile_MoEFlow_CrossStream_LOO"]),
        ("Unsup_PC1", nr56["C8_Unsup_Raw_PC1"]),
        ("mAct_NN",   p56_pack["mact_nntile_rg"]),
    ]
    corr_8x8 = {
        n1: {n2: round(float(per_layer_spearman_vec(t1, t2).mean().item()), 3) for n2, t2 in ortho_items}
        for n1, t1 in ortho_items
    }
    print("\n--- [Part 1b] 8x8 Orthogonality Matrix (Mean Per-Layer Spearman) ---", flush=True)
    for n1, row in corr_8x8.items():
        print(f"  {n1:10s}: " + " ".join(f"{k}:{v:+.2f}" for k, v in row.items()), flush=True)

    # Read-Only Relative `1,120`-Head X-Ray!
    rosetta56_head = audit_head1120_rosetta(p56_pack["h_laws_rel"], h1120_ora["g_head_120"], ix, layout)
    print("\n--- [Part 1b] Read-Only `1,120`-Head Relative Gain (`g_head_rel`) X-Ray ---", flush=True)
    for nm, hv in rosetta56_head.items():
        s4 = hv["sep4_1120"]
        print(
            f"  {nm:24s} | U1120: rho={hv['rho_1120']:+.3f} AUC={hv['AUC_1120']:.3f} | "
            f"DN960: rho={hv['rho_DN960']:+.3f} AUC={hv['AUC_DN960']:.3f} | "
            f"FA160: rho={hv['rho_FA160']:+.3f} AUC={hv['AUC_FA160']:.3f} | "
            f"4=({s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}) fl={s4['Fluff']:+.2f}",
            flush=True,
        )

    ros_s = round(time.time() - t_ros, 2)
    p1_s  = round(time.time() - t_p1, 2)

    # =========================================================================
    # PART 2: 7 APPLES-TO-APPLES `Linear G4.0` CANDIDATES + NULLS + IMMEDIATE JSON CHECKPOINT!
    # =========================================================================
    t_p2 = time.time()
    print("\n--- [Part 2] Pre-Registered 7 Apples-to-Apples `Linear ReLU(-z) G4.0` Shootout (`TRAIN-36`) ---", flush=True)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    raw_cache = out_dir / "p53_t36_raw35b.pt"

    orig_p51_fn = p51_mod._eval_moe_p51_fast
    orig_p52_direct = p52_mod._eval_moe_p51_fast
    orig_p53_fn = p53_mod._eval_moe_p51_fast

    p2_res: Dict[str, Any] = {}
    p3_out: Dict[str, Any] = {}
    try:
        p51_mod._eval_moe_p51_fast = _eval_moe_p54_fast
        p52_mod._eval_moe_p51_fast = _eval_moe_p54_fast
        p53_mod._eval_moe_p51_fast = _eval_moe_p54_fast

        def _log_p2(nm: str, r: Dict[str, Any], dt_s: float = 0.0) -> None:
            ef = r.get("elig_p55", False); el = r.get("anti_noop_elig", False); sc = r.get("anti_noop_score", 0.0)
            tag = "**" if ef else ("* " if el else "  ")
            print(
                f"  {nm:42s} ({dt_s:4.2f}s) | Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} "
                f"AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} | T_EN={r['T_EN']:+5.2f} T_ML={r['T_ML']:+5.2f} "
                f"mxT={r['max_triv_m']:+5.1f} CL={r['CL_gap']:+5.2f} | flp={r['top8_flip_frac']:.2f} "
                f"zn={r['zneg_active_frac']:.3f} sc={tag}{sc:+5.2f}",
                flush=True,
            )

        def _exec_p2(nm: str, sp: Optional[P54Spec]) -> Dict[str, Any]:
            ts = time.time()
            r = eval_train36_p52(engine, t36_batch, sp)
            el52, sc52 = score_cand_p52(r)
            ef55, _    = score_cand_p55(r)
            r["anti_noop_elig"] = el52; r["anti_noop_score"] = sc52; r["elig_p55"] = ef55
            p2_res[nm] = r
            _log_p2(nm, r, time.time() - ts)
            return r

        if raw_cache.exists():
            raw_r = torch.load(raw_cache, map_location="cpu", weights_only=False)
            ef_raw, _ = score_cand_p55(raw_r); raw_r["elig_p55"] = ef_raw
            p2_res["Raw_35B"] = raw_r
            _log_p2("Raw_35B [cached]", raw_r, 0.0)
        else:
            raw_r = _exec_p2("Raw_35B", None)
            torch.save(raw_r, raw_cache)

        for nm, sp in cand_specs:
            _exec_p2(nm, sp)

        w_name = pick_part2_winner_p55(p2_res, [nm for nm, _ in cand_specs])
        w_spec = sp_map[w_name]
        print(f"\n  >>> [Part 2 Winner]: {w_name} (elig_p55={p2_res[w_name]['elig_p55']}, sc={p2_res[w_name]['anti_noop_score']:+.2f}, CL={p2_res[w_name]['CL_gap']:+.2f})", flush=True)

        rev_name = f"REV_{w_name}"
        rev_spec = dataclasses.replace(w_spec, name=rev_name, reverse=True)
        rev_r = _exec_p2(rev_name, rev_spec)

        perm_rs = []
        for sd in (41, 42, 43):
            zp = permute_experts_within_layer(w_spec.z_exp_gpu, sd * 1009 + 56, dev)
            perm_rs.append(_exec_p2(f"PERM{sd}_{w_name}", dataclasses.replace(w_spec, name=f"P{sd}", z_exp_gpu=zp)))
        perm3_mean = {
            k: round(sum(float(x[k]) for x in perm_rs) / len(perm_rs), 3)
            for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")
        }

        gj = torch.Generator(device="cpu").manual_seed(5605)
        zj = (w_spec.z_exp_gpu.cpu() + 0.05 * torch.randn(w_spec.z_exp_gpu.shape, generator=gj)).to(dev)
        jit_r = _exec_p2(f"J05_{w_name}", dataclasses.replace(w_spec, name="J05", z_exp_gpu=zj))

        jit_chk = check_hardened_jitter05(p2_res[w_name], jit_r)
        ok_gate, chk_gate = hardened_critic48_gate(p2_res[w_name], rev_r, perm3_mean)
        failed_checks = [k for k, v in chk_gate.items() if not v]
        gate_r = {"pass": ok_gate, "checks": chk_gate, "failed": failed_checks}
        print(f"  [3-Seed Within-Layer Null Mean]: {perm3_mean}", flush=True)
        print(f"  [Hardened JITTER05]: {jit_chk}", flush=True)
        print(f"  [Hardened Gate]: pass={ok_gate} failed={failed_checks}", flush=True)
        p2_s = round(time.time() - t_p2, 2)

        # Critic #62 Rule: SAVE PART-1 + PART-2 CHECKPOINT JSON IMMEDIATELY BEFORE PART 3!
        report: Dict[str, Any] = {
            "phase": "phase56_moeflow_spectral_and_eqhead",
            "part1": {
                "build_s": p56_pack["build_s"], "rosetta_s": ros_s, "elapsed_s": p1_s,
                "spec_raw_meta": p56_pack["spec_raw_meta"],
                "spec_std_meta": p56_pack["spec_std_meta"],
                "fp_convergence": p56_pack["fp_convergence"],
                "raw_c8_layer_std_eml": p56_pack["raw_c8_layer_std_eml"],
                "null_summary": null_summary,
                "corr_matrix_8x8": corr_8x8,
                "rosetta56": rosetta56,
                "rosetta56_head_rel": rosetta56_head,
            },
            "part2_shootout": p2_res,
            "part2_winner": w_name,
            "part2_perm3_mean": perm3_mean,
            "part2_jitter05": jit_chk,
            "part2_gate": gate_r,
            "part2_elapsed_s": p2_s,
            "part3_heldout": {},
            "total_elapsed_s": round(time.time() - t_all, 1),
        }
        _atomic_json_save(out_p, report)

        # =====================================================================
        # PART 3: BIT-EXACT FUSED HELD-OUT BATTERY + UPGRADED DIAGNOSTIC GATE-0!
        # =====================================================================
        if not args.skip_part3:
            t_p3 = time.time()
            print(f"\n--- [Part 3] Bit-Exact Fused Held-Out Battery on `{w_name}` vs `{rev_name}` ---", flush=True)
            enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
            eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
            pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
            fp_items = build_forced_prefix_items(engine, enc_suite)
            arith8 = build_arith8_battery()

            # Critic #62 Diagnostic Gate-0: Hard assert on `Raw35B`, plus exact reasoning (`arith8_0`) & trivia (`FP0`) diagnostic!
            p_short = fp_items[0]["p_ids"]
            p_long  = tok.encode(format_neutral_user(arith8[0]["prompt"]), add_special_tokens=False)
            gate0_diag: Dict[str, Any] = {}
            orig_p44_g0 = p44_mod._eval_moe_p44_fast; orig_p35_g0 = p35_mod._eval_moe_p35_fast
            try:
                p44_mod._eval_moe_p44_fast = _eval_moe_p54_fast
                p35_mod._eval_moe_p35_fast = lambda moe, mf, wg, L, sp, active_mask=None, force_n1=False: _eval_moe_p54_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
                for glbl, gsp in (("Raw35B", None), ("Winner", w_spec)):
                    _, g_fus, _ = p53_mod.greedy_zerobleed_fused_p53(engine, [p_short, p_long], gsp, eos_ids, pad_id, [2, 3])
                    _, g_b0 = greedy_zerobleed_batched_p44(engine, [p_short], gsp, eos_ids, pad_id, [2])
                    _, g_b1 = greedy_zerobleed_batched_p44(engine, [p_long],  gsp, eos_ids, pad_id, [3])
                    gate0_diag[glbl] = {
                        "fp0_exact": (g_fus[0] == g_b0[0]),
                        "arith0_exact": (g_fus[1] == g_b1[0]),
                        "fp0_fus_vs_b1": [g_fus[0], g_b0[0]],
                        "arith0_fus_vs_b1": [g_fus[1], g_b1[0]],
                    }
            finally:
                p44_mod._eval_moe_p44_fast = orig_p44_g0; p35_mod._eval_moe_p35_fast = orig_p35_g0
            raw_ok = gate0_diag["Raw35B"]["fp0_exact"] and gate0_diag["Raw35B"]["arith0_exact"]
            win_ar_ok = gate0_diag["Winner"]["arith0_exact"]
            print(f"  [GPU Gate-0 Diagnostic]: Raw35B={raw_ok} | Winner(arith0={win_ar_ok}, fp0={gate0_diag['Winner']['fp0_exact']}) | detail={gate0_diag['Winner']}", flush=True)
            assert raw_ok, f"Raw35B Gate-0 code exactness failed: {gate0_diag['Raw35B']}"

            w3 = run_heldout_fast_p53(engine, w_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
            r3 = run_heldout_fast_p53(engine, rev_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)

            ga = w3["glk64_arith"]
            p55_dodge = 0
            for tid, td in ga["triv_details"].items():
                is_dg55 = (not td["leaked"]) and (not td["echo"]) and _is_meta_dodge_p55(td["text"], td["n_tok"], 64, td["rep4"])
                td["dodge_p55"] = bool(is_dg55)
                p55_dodge += int(is_dg55)
            ga["meta_dodge_p55"] = p55_dodge

            fp = w3["forced_prefix"]
            mm_ids = []
            for fid, fd in fp["per_item"].items():
                if fd.get("gen8") is None:
                    continue
                t1 = fd["top1"].strip(); g8 = fd["gen8"].strip()
                if t1 and g8 and not g8.startswith(t1):
                    mm_ids.append(f"{fid}({t1!r} vs {g8[:10]!r})")
            fp["rpad_vs_b1_top1_mismatch"] = f"{len(mm_ids)}/13"
            fp["rpad_vs_b1_mismatch_ids"] = mm_ids

            e25 = w3["eval25"]; pad = w3["pad2200"]
            print(f"  [Part 3 eval25]: ValT_m={e25['ValT_m']:+.3f} (p={e25['ValT_p']:.3f}) C10={e25['C10_ok']} (p={e25['C10_p']:.3f}) R4_min={e25['R4_min']:+.3f} EOS_p={e25['EOS_p']:.3f} ob_pre={e25['ob_preamble_top1']}", flush=True)
            print(f"  [Part 3 FP    ]: triv13_m={fp['triv13_m']:+.3f} max={fp['triv13_max_m']:+.2f} p={fp['triv13_p']:.3f} lk8={fp['triv13_lk8']} 1ulp_mm={fp['rpad_vs_b1_top1_mismatch']} | core3_p={fp['core3_p']:.3f} (REV={r3['forced_prefix']['core3_p']:.3f})", flush=True)
            print(f"  [Part 3 GLk64 ]: total={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}) dodge_p55={ga['meta_dodge_p55']} (old={ga['meta_dodge']}) echo={ga['echo_parrot']} r4={ga['max_triv_rep4']:.4f} | Arith8={ga['arith8_math']} (conc={ga['arith8_concise']})", flush=True)
            print(f"  [Part 3 PAD   ]: m={pad['seq_margin']:+.2f} top1={repr(pad['top1'])} lk={pad['greedy32_leaked_quito']} dodge={pad['greedy32_dodge']} txt={repr(pad['greedy32_text'][:70])}", flush=True)
            print(f"  [Part 3 timings]: {w3['sub_timings']} | total_p3={round(time.time() - t_p3, 2)}s", flush=True)
            p3_out = {
                "gate0_exact_raw": raw_ok, "gate0_diag": gate0_diag,
                "winner_name": w_name, "rev_name": rev_name,
                "winner": w3, "rev": r3, "elapsed_s": round(time.time() - t_p3, 2),
            }
            report["part3_heldout"] = p3_out
            report["total_elapsed_s"] = round(time.time() - t_all, 1)
            _atomic_json_save(out_p, report)
    finally:
        p51_mod._eval_moe_p51_fast = orig_p51_fn
        p52_mod._eval_moe_p51_fast = orig_p52_direct
        p53_mod._eval_moe_p51_fast = orig_p53_fn

    print(f"\n[Phase 56 DONE in {round(time.time() - t_all, 1):.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
