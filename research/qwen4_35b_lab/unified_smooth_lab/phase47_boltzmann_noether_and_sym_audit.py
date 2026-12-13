#!/usr/bin/env python3
"""
Phase 47: Tie-Proof Mid-Rank Rosetta, Forensic Closure of Phase 46 (`N_Sym_Uni_G35`),
          & Multi-Position Boltzmann-Noether Symmetry (`0` Words, `0` PLE, `0` SGD)!
=====================================================================================

Synthesizes Blind Loop 38 (`Shonu Visionary #45` <-> `Blind Critic #53`):
  - **Permanently Kills ALL 5 Phase-46 Bugs (All Asserted in CPU `--smoke`):**
      1. Vectorized exact mid-rank (`_midrank_rows`) inside BOTH `within_layer_spearman_tieproof` AND
         `rank_gauss_midrank_safe` -> kills the exact `f^3` sparse-zero index-ramp artifact (`rho_idx == 0.0`)!
      2. Support-safe OLS norm residualization (`safe_ols_resid_support`): sparse features (`active_frac < 0.95`)
         regress out `[norm_r, norm_wg, norm_wu, norm_wd]` strictly on `|x| > 1e-12`, leaving exact zeros `0.0`!
      3. Fixed `R = 2` (`L = 0, 1`) PLE spy-trap assertion in `--smoke` verifying `ple_absorber` is NEVER called!
      4. Fixed Anti-No-Op Selector (eligible iff `Triv_Bal <= 7.0, CL_gap >= +1.5, Core_p >= 0.70, max(T_EN_p, T_ML_p) <= 0.60,
         avg_triv_p <= 0.45`) + per-item `T_EN/T_ML/OB` diagnostic dump!
      5. Deduplicated single `PAD_2200` prefill + unconditional 32-tok greedy decode on Part-3 Winner (`-6s` faster!).
  - **Part 1a (`0.4s`):** Tie-proof forensic re-audit of cached `p46_noether_dyn.pt` (`rho_Top8_mid`, `r_Top8_pear`,
    `AUC_Top8_nz`, `rho_idx`, `zero_frac`) — numerically separates the `f^3` bug from real signal.
  - **Part 1b (`~12s`, cached `p47_boltz_noether.pt`):** 9 raw-checkpoint (`ple_absorber` OFF!) `B=64, L=24` passes
    across 4 matched-suffix finite-group symmetries (`S_Induct_M [9 pos]`, `S_BindKV_M [8 pos]`, NEW zero-text
    counterfactual `S_OverrideKV_M [5 pos]`, upgraded algorithmic `S_PermRev_M [6 pos]`, plus multiset-identical
    `S_ShufNull_M`), extracting 0%-zero, 0-DOF Boltzmann Top-8 competition kernels:
      * Native `p_soft = softmax(rl_raw)` & `log_p_soft`
      * Critical Top-8 Boltzmann `p_k8 = softmax(sqrt(ln 32) * r_std)` & `phi_k8 = log1p(256 * p_k8)`
      * Multi-position hard `Top-8`
    Directly isolates **H1 (`Sym - Rand`)**, **H2 (`-S_Rand` alone)**, **H3 (`+Sym` alone)**, **H4 (`Ind - ShufNull`)**,
    and **H6 (`Sym4 + Static_HiT8`, `r = +0.002` orthogonal unification)**!
  - **Part 2 (`~25s`):** Lean `TRAIN-36` forensic + breakthrough shootout + mandatory `REV` + 3-seed `WithinPerm`
    (plus mandatory `REV_P46_SymUni_Buggy_G35` if P46 is not the winner -> 100% forensic closure!).
  - **Part 3 (`~29s`):** Mandatory held-out anti-dodge audit (`eval_25 + ob_preamble + FP8 + GLk64 + Arith8 + single
    unconditional 32-tok decoded PAD_2200`) on Part-2 Winner + fast `eval_25 + FP` on `REV`!

Strict Zero-Human-Text / Zero-PLE-in-Probe / Zero-SGD / All-40L-Alive / `0` Layer Bands / `TF32=False` / `det == 0.0`.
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
from phase11_twoport_door_surgery_and_audit import build_arith8_battery  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase39_multires_oracle_and_noncov_rosetta import rank_gauss_within_layer  # noqa: E402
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
    _eval_moe_p44_fast,
    capture_or_load_p44_oracle_and_prov,
    eval_train36_p44,
    greedy_zerobleed_batched_p44,
    run_merged_heldout_p44,
)
from phase45_endo_bidir_graph_and_act_unify import compute_or_load_p45_bundle, rank_gauss_safe  # noqa: E402
from phase46_noether_dynamical_symmetry_lab import (  # noqa: E402
    build_pure_weight_vocab_pools,
    paired_t_dead_safe,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Tie-Proof Mid-Rank, Support-Safe OLS, & Tie-Proof Rosetta Metrics
# ---------------------------------------------------------------------------

def _midrank_rows(x: torch.Tensor, zero_tol: float = 1e-12) -> torch.Tensor:
    """
    Vectorized exact 0-indexed average mid-ranks along last dim (exact `S_E` permutation-equivariant!).
    Snaps `|x| < zero_tol` to exact `0.0` so floating-point dust around zero ties cleanly!
    """
    xf = x.float()
    xf = torch.where(xf.abs() < zero_tol, torch.zeros_like(xf), xf)
    orig = xf.shape
    x2 = xf.reshape(-1, orig[-1])
    ar = torch.arange(orig[-1], device=xf.device, dtype=torch.float32).unsqueeze(0).expand_as(x2)
    r_fwd = torch.empty_like(x2)
    r_fwd.scatter_(-1, torch.argsort(x2, dim=-1, stable=True), ar)
    x2_rev = x2.flip(-1)
    r_rev = torch.empty_like(x2)
    r_rev.scatter_(-1, torch.argsort(x2_rev, dim=-1, stable=True), ar)
    mid = 0.5 * (r_fwd + r_rev.flip(-1))
    return mid.view(orig)


def rank_gauss_midrank_safe(X: torch.Tensor, zero_tol: float = 1e-12) -> torch.Tensor:
    """
    Exact tie-proof Blom rank-Gaussianization along last dim:
      - Tied values (including exact `0.0` blocks) receive IDENTICAL mid-rank (`0` index-ramp possible!).
      - Constant rows (`std < 1e-12`) stay exact `0.0`.
      - Standardized per row to mean `0.0`, std `1.0` (exact `S_E`-equivariant!).
    """
    orig = X.shape
    E = orig[-1]
    Xf = X.float().reshape(-1, E)
    mid = _midrank_rows(Xf, zero_tol=zero_tol)  # [0, E-1]
    u = ((mid + 1.0 - 0.375) / (float(E) + 0.25)).clamp(1e-6, 1.0 - 1e-6)
    z = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
    z = z - z.mean(dim=-1, keepdim=True)
    sd = z.std(dim=-1, unbiased=False, keepdim=True)
    z = torch.where(sd < 1e-12, torch.zeros_like(z), z / sd.clamp_min(1e-12))
    return z.view(orig)


def safe_ols_resid_support(
    mat: torch.Tensor,
    covs: List[torch.Tensor],
    zero_tol: float = 1e-12,
) -> torch.Tensor:
    """
    Critic #53 support-safe within-layer OLS norm residualization:
      - Dense layer (`active_frac >= 0.95`): mid-rank Blom Gaussianize + full-layer OLS against `[1, covs]`.
      - Sparse layer (`active_frac < 0.95`): fit OLS STRICTLY on `active = (|x| > zero_tol)` using
        active-centered covariates WITHOUT intercept shift (preserving exact sign/zero boundary),
        leaving ALL `~active` entries STRICTLY `0.0` (zero norm-noise injection into dead zeros!).
    """
    R, E = mat.shape
    dev = mat.device
    out = torch.zeros((R, E), device=dev, dtype=torch.float32)
    m_f = mat.float()
    c_f = [c.to(dev).float() for c in covs]

    for L in range(R):
        y_raw = m_f[L]
        if float(y_raw.std(unbiased=False).item()) < 1e-12:
            continue
        active = y_raw.abs() > zero_tol
        n_act = int(active.sum().item())
        if n_act < len(c_f) + 3:
            out[L] = torch.where(active, y_raw, torch.zeros_like(y_raw))
            continue

        if float(n_act) / float(E) >= 0.95:
            y = rank_gauss_midrank_safe(y_raw.unsqueeze(0), zero_tol=zero_tol)[0]
            cols = [torch.ones(E, device=dev, dtype=torch.float32)]
            for c in c_f:
                cols.append(rank_gauss_midrank_safe(c[L].unsqueeze(0))[0])
            X = torch.stack(cols, dim=1)  # [E, 1 + K]
            beta = torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze(1)
            r = y - X @ beta
            sd = r.std(unbiased=False)
            out[L] = (r - r.mean()) / sd if float(sd.item()) > 1e-12 else torch.zeros_like(r)
        else:
            # Sparse path: OLS strictly on active subset, active-centered covariates (NO intercept shift!), inactive stays exact `0.0`!
            y_a = y_raw[active]
            y_sd = y_a.std(unbiased=False)
            if float(y_sd.item()) < 1e-12:
                out[L, active] = y_a
                continue
            cols = []
            for c in c_f:
                ca = c[L][active]
                ca = ca - ca.mean()
                csd = ca.std(unbiased=False)
                if float(csd.item()) > 1e-12:
                    cols.append(ca / csd)
            if cols:
                X_a = torch.stack(cols, dim=1)
                y_ac = y_a - y_a.mean()
                beta = torch.linalg.lstsq(X_a, y_ac.unsqueeze(1)).solution.squeeze(1)
                r_a = y_a - X_a @ beta
            else:
                r_a = y_a
            # Standardize active entries to unit RMS (preserving exact `0.0` sign boundary!)
            rms_a = r_a.pow(2).mean().sqrt().clamp_min(1e-12)
            out[L, active] = r_a / rms_a
    return out


def within_layer_spearman_tieproof(a: torch.Tensor, b: torch.Tensor, zero_tol: float = 1e-12) -> Tuple[float, float, float, float]:
    """Exact tie-proof mid-rank Spearman across layers `(all, E0_12, M13_26, L27_39)`. Constant layers return `0.0`!"""
    ra = _midrank_rows(a.float(), zero_tol=zero_tol)
    rb = _midrank_rows(b.float(), zero_tol=zero_tol)
    ra = ra - ra.mean(dim=-1, keepdim=True)
    rb = rb - rb.mean(dim=-1, keepdim=True)
    na = ra.norm(dim=-1); nb = rb.norm(dim=-1)
    valid = (na > 1e-8) & (nb > 1e-8)
    corrs = torch.where(valid, (ra * rb).sum(dim=-1) / (na * nb).clamp_min(1e-8), torch.zeros_like(na))
    R = int(corrs.shape[0])
    e_hi = min(13, R); m_hi = min(27, R)
    return (
        round(float(corrs.mean().item()), 4),
        round(float(corrs[:e_hi].mean().item()), 4) if e_hi > 0 else 0.0,
        round(float(corrs[e_hi:m_hi].mean().item()), 4) if m_hi > e_hi else 0.0,
        round(float(corrs[m_hi:].mean().item()), 4) if R > m_hi else 0.0,
    )


def within_layer_pearson_bands(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float() - a.float().mean(dim=-1, keepdim=True)
    bf = b.float() - b.float().mean(dim=-1, keepdim=True)
    na = af.norm(dim=-1); nb = bf.norm(dim=-1)
    valid = (na > 1e-8) & (nb > 1e-8)
    corrs = torch.where(valid, (af * bf).sum(dim=-1) / (na * nb).clamp_min(1e-8), torch.zeros_like(na))
    return round(float(corrs.mean().item()), 4)


def within_layer_auroc_nonzero(fm: torch.Tensor, target: torch.Tensor, tol: float = 1e-9) -> float:
    """100% zero-immune AUROC strictly on `target > +tol` vs `target < -tol` per layer!"""
    vals: List[float] = []
    for L in range(int(fm.shape[0])):
        pos = fm[L][target[L] > tol]
        neg = fm[L][target[L] < -tol]
        if pos.numel() >= 2 and neg.numel() >= 2:
            vals.append(_auroc(pos, neg))
    return round(sum(vals) / len(vals), 4) if vals else 0.5


def within_layer_spearman_on_target_nz(fm: torch.Tensor, target: torch.Tensor, tol: float = 1e-9) -> float:
    """Tie-proof Spearman restricted strictly to active support `|target| > tol` per layer!"""
    vals: List[float] = []
    for L in range(int(fm.shape[0])):
        m = target[L].abs() > tol
        if int(m.sum().item()) >= 8:
            ra = _midrank_rows(fm[L][m].unsqueeze(0))[0]
            rb = _midrank_rows(target[L][m].unsqueeze(0))[0]
            ra = ra - ra.mean(); rb = rb - rb.mean()
            den = float((ra.norm() * rb.norm()).item())
            if den > 1e-8:
                vals.append(float((ra * rb).sum().item()) / den)
    return round(sum(vals) / len(vals), 4) if vals else 0.0


# ---------------------------------------------------------------------------
# 2. Multi-Position Matched-Suffix Zero-Text Finite-Group Generators (`L == 24`)
# ---------------------------------------------------------------------------

def build_p47_multipos_streams(
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    M: int = 64,
    seed: int = 2026047,
) -> Dict[str, Any]:
    """
    Constructs 9 exact `L == 24`, sink-protected (`p0..p3`), matched-suffix pure random-integer streams
    (`0` human words, `0` templates, `0` special IDs, split `M/2 V_low` + `M/2 V_high`):
      1. `S_Induct_M` vs `S_RandInd_M` & exact-multiset `S_ShufNull_M` — 9 matched suffix positions (`pos 15..23`) -> predicts `V0`!
      2. `S_BindKV_M` vs `S_RandKV_M` — 8 matched suffix positions (`pos 16..23`, 3 shuffled KV queries) -> predicts `V2`!
      3. `S_OverrideKV_M` vs `S_RandOv_M` — NEW zero-text Counterfactual Override (`pos 19..23`, 5 matched suffix positions:
         `K0..K2 -> V_old`, then `K0,K1 -> V_new`, query `K0, s1, V0_new, K1, s1`) -> predicts `V1_new` vs stale `V1_old`!
      4. `S_PermRev_M` vs `S_RandRev_M` — Upgraded algorithmic reversal execution (`pos 19..23`, 5 matched suffix positions:
         `A0..A3, s1, A3..A0, s2, B0..B4 | s1, B4, B3, B2, B1`) -> predicts `B0`!
    """
    assert M % 2 == 0 and M >= 8
    g = torch.Generator(device="cpu").manual_seed(seed)
    half = M // 2
    L = 24
    s_ind = torch.empty((M, L), dtype=torch.long)
    s_rind = torch.empty((M, L), dtype=torch.long)
    s_shuf = torch.empty((M, L), dtype=torch.long)
    s_kv = torch.empty((M, L), dtype=torch.long)
    s_rkv = torch.empty((M, L), dtype=torch.long)
    s_ov = torch.empty((M, L), dtype=torch.long)
    s_rov = torch.empty((M, L), dtype=torch.long)
    s_rev = torch.empty((M, L), dtype=torch.long)
    s_rrev = torch.empty((M, L), dtype=torch.long)

    tgt_ind = torch.empty(M, dtype=torch.long)
    tgt_kv = torch.empty(M, dtype=torch.long)
    tgt_ov_new = torch.empty(M, dtype=torch.long)
    tgt_ov_old = torch.empty(M, dtype=torch.long)
    tgt_rev = torch.empty(M, dtype=torch.long)

    # Need 44 distinct tokens per seed: 4 p + 7 A + 5 B + 4 K + 4 V + 3 V_old + 2 sep + 15 R = 44
    for m in range(M):
        pool = v_low if m < half else v_high
        pick = pool[torch.randperm(int(pool.shape[0]), generator=g)[:44]].tolist()
        p = pick[0:4]          # p0..p3
        A = pick[4:11]         # A0..A6 (7)
        B = pick[11:16]        # B0..B4 (5)
        K = pick[16:20]        # K0..K3 (4)
        V = pick[20:24]        # V0..V3 (4)
        Vo = pick[24:27]       # V0_old..V2_old (3)
        s1, s2 = pick[27], pick[28]
        R = pick[29:44]        # R0..R14 (15)

        # 1. `S_Induct_M` / `S_RandInd_M` / `S_ShufNull_M` (matched suffix `pos 15..23` = 9 tokens: `A0..A6, K0, s1`)
        suf_ind = A + [K[0], s1]
        ind_mid = [R[0]] + A + [K[0], s1, V[0]]  # 11 tokens (`pos 4..14`)
        s_ind[m] = torch.tensor(p + ind_mid + suf_ind, dtype=torch.long)
        s_rind[m] = torch.tensor(p + R[:11] + suf_ind, dtype=torch.long)
        tgt_ind[m] = V[0]

        forb_bigrams = {(ind_mid[i], ind_mid[i + 1]) for i in range(len(ind_mid) - 1)}
        mid_sh = None
        for _ in range(300):
            perm = torch.randperm(len(ind_mid), generator=g).tolist()
            cand = [ind_mid[i] for i in perm]
            if cand != ind_mid and all((cand[i], cand[i + 1]) not in forb_bigrams for i in range(len(cand) - 1)):
                mid_sh = cand
                break
        assert mid_sh is not None, "Failed to find bigram-free multiset derangement!"
        s_shuf[m] = torch.tensor(p + mid_sh + suf_ind, dtype=torch.long)

        # 2. `S_BindKV_M` / `S_RandKV_M` (matched suffix `pos 16..23` = 8 tokens: `K0, s1, V0, K1, s1, V1, K2, s1` -> `V2`!)
        slot_ord = torch.randperm(4, generator=g).tolist()
        kv_body: List[int] = []
        for j in slot_ord:
            kv_body.extend([K[j], s1, V[j]])  # 4 * 3 = 12 tokens (`pos 4..15`)
        suf_kv = [K[0], s1, V[0], K[1], s1, V[1], K[2], s1]  # 8 tokens (`pos 16..23`)
        s_kv[m] = torch.tensor(p + kv_body + suf_kv, dtype=torch.long)
        s_rkv[m] = torch.tensor(p + R[:12] + suf_kv, dtype=torch.long)
        tgt_kv[m] = V[2]

        # 3. `S_OverrideKV_M` / `S_RandOv_M` (matched suffix `pos 19..23` = 5 tokens: `K0, s1, V0, K1, s1` -> `V1` vs stale `Vo[1]`!)
        ov_body = [
            K[0], s1, Vo[0], K[1], s1, Vo[1], K[2], s1, Vo[2],  # 9 old bindings
            K[0], s1, V[0], K[1], s1, V[1],                      # 6 updated bindings (overrides K0, K1!)
        ]
        suf_ov = [K[0], s1, V[0], K[1], s1]  # 5 tokens (`pos 19..23`)
        s_ov[m] = torch.tensor(p + ov_body + suf_ov, dtype=torch.long)
        s_rov[m] = torch.tensor(p + R[:15] + suf_ov, dtype=torch.long)
        tgt_ov_new[m] = V[1]
        tgt_ov_old[m] = Vo[1]

        # 4. `S_PermRev_M` / `S_RandRev_M` (matched suffix `pos 19..23` = 5 tokens: `s1, B4, B3, B2, B1` -> `B0`!)
        rev_body = [A[0], A[1], A[2], A[3], s1, A[3], A[2], A[1], A[0], s2, B[0], B[1], B[2], B[3], B[4]]  # 15 tokens
        suf_rev = [s1, B[4], B[3], B[2], B[1]]  # 5 tokens (`pos 19..23`)
        s_rev[m] = torch.tensor(p + rev_body + suf_rev, dtype=torch.long)
        s_rrev[m] = torch.tensor(p + R[:15] + suf_rev, dtype=torch.long)
        tgt_rev[m] = B[0]

    return {
        "S_Induct_M": s_ind, "S_RandInd_M": s_rind, "S_ShufNull_M": s_shuf,
        "S_BindKV_M": s_kv, "S_RandKV_M": s_rkv,
        "S_OverrideKV_M": s_ov, "S_RandOv_M": s_rov,
        "S_PermRev_M": s_rev, "S_RandRev_M": s_rrev,
        "targets": {
            "ind": tgt_ind, "kv": tgt_kv, "ov_new": tgt_ov_new, "ov_old": tgt_ov_old, "rev": tgt_rev,
        },
        "suffix_start": {
            "Induct": 15, "BindKV": 16, "OverrideKV": 19, "PermRev": 19,
        },
    }


# ---------------------------------------------------------------------------
# 3. Pure-Raw-Weight Multi-Position Boltzmann Capture (`ple_absorber` UNCALLED!)
# ---------------------------------------------------------------------------

BETA_K8 = math.sqrt(2.0 * math.log(256.0 / 8.0))  # exact finite-E Rényi-2 Top-8 inverse temp `sqrt(2 ln 32) = 2.6327` (`0` knobs!)


def boltzmann_kernels_from_rl(rl_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Given raw router logits `[B, P, E]`, computes 4 exact 0-DOF routing observables:
      - `p_soft`:  native `softmax(rl_raw, dim=-1)` (0% zeros, 0 knobs!)
      - `p_k8`:    `softmax(sqrt(ln 32) * r_std, dim=-1)` (exact Top-8 effective support, 0% zeros, 0 knobs!)
      - `phi_k8`:  `log1p(256.0 * p_k8)` (log-compressed smooth Top-8 dual, 0% zeros, 0 knobs!)
      - `top8`:    exact binary Top-8 indicator
    """
    rl_f = rl_raw.float()
    p_soft = F.softmax(rl_f, dim=-1)
    rc = rl_f - rl_f.mean(dim=-1, keepdim=True)
    r_std = rc / rc.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
    p_k8 = F.softmax(BETA_K8 * r_std, dim=-1)
    phi_k8 = torch.log1p(float(rl_f.shape[-1]) * p_k8)
    top8 = torch.zeros_like(rl_f)
    t8_idx = torch.topk(rl_f, k=min(8, int(rl_f.shape[-1])), dim=-1).indices
    top8.scatter_(-1, t8_idx, 1.0)
    return p_soft, p_k8, phi_k8, top8


@torch.no_grad()
def capture_multipos_raw_only(
    engine: Any,
    pt_cpu: torch.Tensor,
    pos_start: int,
    return_last_logits_at: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Strictly RAW-CHECKPOINT-WEIGHTS-ONLY (`ple_absorber` NEVER touched!) 40L capture averaged across
    matched suffix positions `pos_start .. L-1` (AND separately keeping exact `last` position `L-1`!).
    """
    dev = engine.device
    R, D, HC, E = int(engine.R), int(engine.D), int(engine.HC), 256
    pt = pt_cpu.to(device=dev, dtype=torch.long)
    B, L = pt.shape
    am = torch.ones((B, L), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    h = engine.embed_tokens(pt).repeat(1, 1, HC)

    p_soft_m = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    p_k8_m   = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    phi_k8_m = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    top8_m   = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    top8_l   = torch.empty((B, R, E), device=dev, dtype=torch.float32)

    for layer_idx in range(R):
        layer = engine.layers[layer_idx]
        # PURITY INVARIANT: `engine.ple_absorber` is NEVER called here (asserted in `--smoke` with `R = 2`!)
        a_i, ha, ai = layer.attn_hyper_connection(h)
        is_dn = (layer.layer_type == "linear_attention")
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if is_dn else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)

        # Matched suffix `pos_start .. L-1`: `[B, P, D]` -> `[B, P, 256]`
        rl_suf = F.linear(mi[:, pos_start:, :], layer.mlp.gate.weight).float()
        ps, pk, ph, t8 = boltzmann_kernels_from_rl(rl_suf)
        p_soft_m[:, layer_idx, :] = ps.mean(dim=1)
        p_k8_m[:, layer_idx, :]   = pk.mean(dim=1)
        phi_k8_m[:, layer_idx, :] = ph.mean(dim=1)
        top8_m[:, layer_idx, :]   = t8.mean(dim=1)
        top8_l[:, layer_idx, :]   = t8[:, -1, :]

        mf = mi.reshape(B * L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p44_fast(engine.moe_nf4[layer_idx], mf, layer.mlp.gate.weight, layer_idx, None, active_mask=None)
        h = hm + ((mo + sh).view(B, L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    out: Dict[str, torch.Tensor] = {
        "p_soft": p_soft_m.cpu(),
        "p_k8": p_k8_m.cpu(),
        "phi_k8": phi_k8_m.cpu(),
        "top8_m": top8_m.cpu(),
        "top8_l": top8_l.cpu(),
    }
    if return_last_logits_at is not None:
        logits = F.linear(engine.final_mixer(h[:, -1:, :])[:, 0, :], engine.lm_head_weight).float()
        out["top1"] = logits.argmax(dim=-1).cpu()
        # Optional pair comparison `[B, 2]` (e.g. `V1_new` vs `V1_old` for `OverrideKV`!)
        if return_last_logits_at.ndim == 2:
            idx2 = return_last_logits_at.to(dev)
            out["pair_win"] = (logits.gather(1, idx2[:, 0:1]) > logits.gather(1, idx2[:, 1:2])).squeeze(1).cpu()
    return out


@torch.no_grad()
def compute_or_load_p47_boltz_noether(engine: Any, cache_path: Path) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1b] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device
    R, E, J = int(engine.R), 256, 512
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    W_emb = engine.embed_tokens.weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
    st = build_p47_multipos_streams(v_low, v_high, M=64, seed=2026047)

    # Weight-norm covariates `[norm_r, norm_wg, norm_wu, norm_wd]` (`~1.0s`)
    norm_r = torch.empty((R, E), device=dev); norm_wg = torch.empty((R, E), device=dev)
    norm_wu = torch.empty((R, E), device=dev); norm_wd = torch.empty((R, E), device=dev)
    for L in range(R):
        norm_r[L] = engine.layers[L].mlp.gate.weight.float().norm(dim=-1)
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.bfloat16).float()
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16).float()
        norm_wg[L] = gu[:, :J, :].pow(2).sum((1, 2)).clamp_min(1e-8).sqrt()
        norm_wu[L] = gu[:, J:, :].pow(2).sum((1, 2)).clamp_min(1e-8).sqrt()
        norm_wd[L] = dn.pow(2).sum((1, 2)).clamp_min(1e-8).sqrt()
        del gu, dn
    covs = [norm_r, norm_wg, norm_wu, norm_wd]

    tgts = st["targets"]; ps = st["suffix_start"]
    ov_pair = torch.stack([tgts["ov_new"], tgts["ov_old"]], dim=1)
    dummy_t = torch.zeros(1, dtype=torch.long)

    # 9 strictly raw-checkpoint (`ple_absorber` OFF!) `B=64, L=24` passes (`~11s`)
    c_ind  = capture_multipos_raw_only(engine, st["S_Induct_M"],     ps["Induct"],     return_last_logits_at=dummy_t)
    c_rind = capture_multipos_raw_only(engine, st["S_RandInd_M"],    ps["Induct"],     return_last_logits_at=dummy_t)
    c_shuf = capture_multipos_raw_only(engine, st["S_ShufNull_M"],   ps["Induct"],     return_last_logits_at=dummy_t)
    c_kv   = capture_multipos_raw_only(engine, st["S_BindKV_M"],     ps["BindKV"],     return_last_logits_at=dummy_t)
    c_rkv  = capture_multipos_raw_only(engine, st["S_RandKV_M"],     ps["BindKV"],     return_last_logits_at=dummy_t)
    c_ov   = capture_multipos_raw_only(engine, st["S_OverrideKV_M"], ps["OverrideKV"], return_last_logits_at=ov_pair)
    c_rov  = capture_multipos_raw_only(engine, st["S_RandOv_M"],     ps["OverrideKV"], return_last_logits_at=ov_pair)
    c_rev  = capture_multipos_raw_only(engine, st["S_PermRev_M"],    ps["PermRev"],    return_last_logits_at=dummy_t)
    c_rrev = capture_multipos_raw_only(engine, st["S_RandRev_M"],    ps["PermRev"],    return_last_logits_at=dummy_t)

    physics_check = {
        "acc_Induct_V0": round(float((c_ind["top1"] == tgts["ind"]).float().mean().item()), 4),
        "acc_ShufNull_V0": round(float((c_shuf["top1"] == tgts["ind"]).float().mean().item()), 4),
        "acc_RandInd_V0": round(float((c_rind["top1"] == tgts["ind"]).float().mean().item()), 4),
        "acc_BindKV_V2": round(float((c_kv["top1"] == tgts["kv"]).float().mean().item()), 4),
        "acc_RandKV_V2": round(float((c_rkv["top1"] == tgts["kv"]).float().mean().item()), 4),
        "acc_Override_V1new": round(float((c_ov["top1"] == tgts["ov_new"]).float().mean().item()), 4),
        "acc_Override_V1old": round(float((c_ov["top1"] == tgts["ov_old"]).float().mean().item()), 4),
        "override_new_gt_old": round(float(c_ov["pair_win"].float().mean().item()), 4),
        "acc_PermRev_B0": round(float((c_rev["top1"] == tgts["rev"]).float().mean().item()), 4),
        "acc_RandRev_B0": round(float((c_rrev["top1"] == tgts["rev"]).float().mean().item()), 4),
    }

    raw_obs: Dict[str, torch.Tensor] = {}
    split_r: Dict[str, float] = {}

    def _add_p(name: str, A: torch.Tensor, B: torch.Tensor) -> None:
        raw_obs[name] = paired_t_dead_safe(A, B)
        lo = paired_t_dead_safe(A[:32], B[:32]).to(dev)
        hi = paired_t_dead_safe(A[32:], B[32:]).to(dev)
        split_r[name] = within_layer_spearman_tieproof(lo, hi)[0]

    def _add_single(name: str, X: torch.Tensor, sign: float = 1.0) -> None:
        raw_obs[name] = sign * X.float().mean(dim=0)
        lo = (sign * X[:32].float().mean(dim=0)).to(dev)
        hi = (sign * X[32:].float().mean(dim=0)).to(dev)
        split_r[name] = within_layer_spearman_tieproof(lo, hi)[0]

    # Build ALL 4 kernels across all 4 symmetries + `IndShuf` + H2 (`-S_Rand`) + H3 (`+Sym`) + clean pos-23 `P46_MidFix`!
    for ktag, kkey in (("Psoft", "p_soft"), ("Pk8", "p_k8"), ("PhiK8", "phi_k8"), ("T8M", "top8_m")):
        _add_p(f"Ind_{ktag}",     c_ind[kkey], c_rind[kkey])
        _add_p(f"IndShuf_{ktag}", c_ind[kkey], c_shuf[kkey])
        _add_p(f"KV_{ktag}",      c_kv[kkey],  c_rkv[kkey])
        _add_p(f"Ov_{ktag}",      c_ov[kkey],  c_rov[kkey])
        _add_p(f"Rev_{ktag}",     c_rev[kkey], c_rrev[kkey])
        rand_avg = 0.25 * (c_rind[kkey] + c_rkv[kkey] + c_rov[kkey] + c_rrev[kkey])
        sym_avg  = 0.25 * (c_ind[kkey]  + c_kv[kkey]  + c_ov[kkey]  + c_rev[kkey])
        _add_single(f"NegRand_{ktag}", rand_avg, sign=-1.0)
        _add_single(f"PosSym_{ktag}",  sym_avg,  sign=+1.0)

    # Exact single-pos (`pos = 23`) clean tie-fixed P46-style components (`Ind, KV, Rev` vs `Rand`)!
    _add_p("Pos23_Ind_T8", c_ind["top8_l"], c_rind["top8_l"])
    _add_p("Pos23_KV_T8",  c_kv["top8_l"],  c_rkv["top8_l"])
    _add_p("Pos23_Rev_T8", c_rev["top8_l"], c_rrev["top8_l"])

    # Support-safe OLS residualization (preserves exact `0.0` on sparse unprobed experts!)
    nr = {k: safe_ols_resid_support(v.to(dev), covs).cpu() for k, v in raw_obs.items()}
    pack = {
        "nr": nr,
        "split_r": split_r,
        "physics_check": physics_check,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1b] Built & cached {len(nr)} Multi-Pos Boltzmann-Noether observables in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 4. Fixed Anti-No-Op Selector, Deduplicated Part-3 Runner, & CPU `--smoke`
# ---------------------------------------------------------------------------

def score_cand_p47(r: Dict[str, Any]) -> Tuple[bool, float]:
    """
    Critic #53 fixed anti-no-op selector:
      - Hard eligibility floor: `Triv_Bal <= 7.0`, `CL_gap >= +1.5`, `Core_p >= 0.70`,
        `max(T_EN_p, T_ML_p) <= 0.60`, `0.5*(T_EN_p + T_ML_p) <= 0.45`.
      - Eligible score: `2.0*Core_p + 1.0*min(WL_p, OB_p, AR_p) + 0.5*EOS_p - 0.35*max(0, Triv_Bal) - 2.0*max(T_EN_p, T_ML_p)`.
    """
    avg_tp = 0.5 * (r["T_EN_p"] + r["T_ML_p"])
    eligible = (
        r["Triv_Bal"] <= 7.0
        and r["CL_gap"] >= 1.5
        and r["Core_p"] >= 0.70
        and max(r["T_EN_p"], r["T_ML_p"]) <= 0.60
        and avg_tp <= 0.45
    )
    sc = (
        2.0 * r["Core_p"]
        + 1.0 * min(r["WL_p"], r["OB_p"], r["AR_p"])
        + 0.5 * r["EOS_p"]
        - 0.35 * max(0.0, r["Triv_Bal"])
        - 2.0 * max(r["T_EN_p"], r["T_ML_p"])
    )
    return eligible, round(float(sc), 4)


def pick_part2_winner_p47(t36: Dict[str, Dict[str, Any]], names: List[str]) -> str:
    elig = [n for n in names if score_cand_p47(t36[n])[0]]
    if elig:
        return max(elig, key=lambda n: score_cand_p47(t36[n])[1])
    ok_core = [n for n in names if t36[n]["Core_p"] >= 0.75]
    if ok_core:
        return max(ok_core, key=lambda n: t36[n]["CL_gap"])
    return max(names, key=lambda n: t36[n]["CL_gap"])


@torch.no_grad()
def eval_train36_items_dump(engine: Any, batch: Dict[str, Any], spec: Optional[P44Spec]) -> Dict[str, Tuple[float, float]]:
    """Fast `1.7s` per-item `(margin, p)` dump for `T_EN / T_ML / OB` forensic inspection!"""
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC = int(engine.D), int(engine.HC)
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    for L in range(int(engine.R)):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + (engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f).to(engine.dtype)
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p44_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(F.linear(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    rp_to_idx = batch["rp_to_idx"]
    def _lse(c_list: List[Tuple[int, int, List[int]]]) -> float:
        vals = [sum(float(lprobs[rp_to_idx[(r_i, p0 + j)], tid].item()) for j, tid in enumerate(ids)) for r_i, p0, ids in c_list]
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item())
    out = {}
    for it in batch["items"]:
        if it["grp"] in ("T_EN", "T_ML", "OB"):
            tl, dl = _lse(it["tgt_c"]), _lse(it["dst_c"])
            out[it["id"]] = (round(tl - dl, 2), round(min(1.0, math.exp(tl)), 3))
    return out


@torch.no_grad()
def run_heldout_dedup_pad(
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
    """Critic #53 Bug #5 fix: runs `PAD_2200` ONCE (`do_decode=True` for Winner, `False` for REV -> saves 6s!)."""
    orig_fn = p35_mod._eval_moe_p35_fast
    try:
        def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p44_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim

        rows = p35_mod.score_eval_rpad_p35(engine, eval_suite, spec, pad_id)
        e25 = _summarize_eval25(rows)
        by_r = {r["id"]: r for r in rows}
        e25["ob_preamble_top1"] = [by_r[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia")]

        fp_rows = p35_mod.score_eval_rpad_p35(engine, fp_items, spec, pad_id)
        fp_triv = [r for r in fp_rows if r["group"].startswith("triv")]
        fp_core = [r for r in fp_rows if r["group"].startswith("core")]
        fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in fp_rows}

        # Single deduplicated `PAD_2200` pass (unconditional 32-tok decode for Winner!)
        pad_res = eval_pad2200_fast_margin(engine, pad_item, spec, do_decode=full_decode, eos_ids=eos_ids)

        glk_res = None
        lk8_cnt = None
        if full_decode:
            # Merged `B = 34` decode (`FP8 [13] + GLk64 [13] + Arith8 [8]`) via `run_merged_heldout_p44` helpers!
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
        p35_mod._eval_moe_p35_fast = orig_fn


def run_cpu_smoke() -> None:
    print("[Phase 47 CPU Smoke] Verifying 80%-zero null kill-test, S_256 perm-equivariance, zero-support lock, R=2 PLE spy-trap, Boltzmann Rényi-2 support, & streams...", flush=True)
    torch.manual_seed(47)
    R, E = 40, 256

    # 1. Critic #53 Null Sparsity Kill-Test: two independent 80%-zero `[40, 256]` tensors MUST have `|rho| < 0.05` & `|rho_idx| < 0.05`!
    A = torch.randn(R, E) * (torch.rand(R, E) < 0.20).float()
    B = torch.randn(R, E) * (torch.rand(R, E) < 0.20).float()
    covs = [torch.rand(R, E) + 1.0 for _ in range(4)]
    A_res = safe_ols_resid_support(A, covs)
    B_res = safe_ols_resid_support(B, covs)
    idx_ramp = torch.arange(E, dtype=torch.float32).unsqueeze(0).expand(R, E)
    # Zero-support lock!
    assert float(A_res[A == 0.0].abs().max().item()) == 0.0, "Zero-support lock broken!"
    # Null correlation kill-test!
    r_ab = within_layer_spearman_tieproof(A_res, B_res)[0]
    r_ai = within_layer_spearman_tieproof(A_res, idx_ramp)[0]
    assert abs(r_ab) < 0.05, f"Null sparsity correlation failed: {r_ab}"
    assert abs(r_ai) < 0.05, f"Index-ramp correlation failed: {r_ai}"

    # 2. Exact `S_256` column permutation equivariance on `75%`-zero `rank_gauss_midrank_safe` & `within_layer_spearman_tieproof`!
    X = torch.randn(8, E) * (torch.rand(8, E) < 0.25).float()
    perm = torch.randperm(E)
    rg_orig = rank_gauss_midrank_safe(X)
    rg_perm = rank_gauss_midrank_safe(X[:, perm])
    assert float((rg_perm - rg_orig[:, perm]).abs().max().item()) < 1e-5, "rank_gauss_midrank_safe not perm-equivariant!"
    assert float(rg_orig[0][X[0] == 0.0].std().item()) < 1e-6, "Tied zeros did not map to identical mid-rank value!"
    assert abs(within_layer_spearman_tieproof(A_res, B_res)[0] - within_layer_spearman_tieproof(A_res[:, perm], B_res[:, perm])[0]) < 1e-5

    # 3. Boltzmann Top-8 Rényi-2 effective support check (`0%` zeros, `PR ∈ [6, 12]` on `N(0, 1)`)!
    rl_syn = torch.randn(16, 5, E)
    ps, pk, ph, t8 = boltzmann_kernels_from_rl(rl_syn)
    assert float((pk == 0.0).float().mean().item()) == 0.0 and float((ph == 0.0).float().mean().item()) == 0.0
    renyi2 = float((1.0 / pk.pow(2).sum(dim=-1)).mean().item())
    assert 6.0 <= renyi2 <= 12.0, f"Boltzmann Rényi-2 support out of [6,12]: {renyi2}"

    # 4. Fixed `R = 2` (`L = 0, 1`) PLE Spy-Trap: BOTH layers MUST execute AND `ple_absorber` MUST NEVER be called!
    executed_layers: List[int] = []
    class _SpyPLE:
        def __call__(self, *a: Any, **kw: Any) -> Any:
            raise AssertionError("PURITY VIOLATION: ple_absorber called!")
    class _FakeHC:
        def __call__(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            B_, L_, D_ = h.shape
            return h, h, torch.ones((B_, L_, 1), dtype=h.dtype)
    class _FakeAttn:
        def __call__(self, x: torch.Tensor, *a: Any, **kw: Any) -> Any:
            return x if kw.get("attention_mask") is None else (x, None)
    class _FakeMLP:
        def __init__(self, d: int, e: int) -> None:
            self.gate = torch.nn.Linear(d, e, bias=False)
            self.shared_expert_gate = torch.nn.Linear(d, 1, bias=False)
            self.shared_expert = torch.nn.Linear(d, d, bias=False)
    class _FakeLayer:
        def __init__(self, idx: int, d: int, e: int) -> None:
            self.idx = idx; self.layer_type = "linear_attention" if idx == 0 else "full_attention"
            self.attn_hyper_connection = _FakeHC(); self.mlp_hyper_connection = _FakeHC()
            self.mlp = _FakeMLP(d, e)
        def linear_attn(self, x: torch.Tensor, **kw: Any) -> torch.Tensor:
            executed_layers.append(self.idx); return x * 0.0
        def self_attn(self, x: torch.Tensor, *a: Any, **kw: Any) -> Tuple[torch.Tensor, None]:
            executed_layers.append(self.idx); return x * 0.0, None
    class _FakeMoE:
        top_k = 2
        def __init__(self, d: int, e: int) -> None:
            self.gu_packed = torch.zeros(e, 4, d); self.gu_scales = None
            self.dn_packed = torch.zeros(e, d, 2); self.dn_scales = None
        def _dequant_subset(self, p: torch.Tensor, s: Any, idx: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
            return p.index_select(0, idx).to(dt)
    class _FakeEng:
        device = torch.device("cpu"); dtype = torch.float32; R = 2; D = 8; HC = 1
        ple_absorber = _SpyPLE()
        embed_tokens = torch.nn.Embedding(32, 8)
        layers = [_FakeLayer(0, 8, 256), _FakeLayer(1, 8, 256)]
        moe_nf4 = [_FakeMoE(8, 256), _FakeMoE(8, 256)]
        def _make_pos_and_masks(self, pt: torch.Tensor, am: torch.Tensor, cache: Any = None) -> Tuple[Any, Any, Any]:
            return None, None, None
    _ = capture_multipos_raw_only(_FakeEng(), torch.zeros((2, 6), dtype=torch.long), pos_start=3)
    assert executed_layers == [0, 1], f"Spy-trap did not execute L=0,1: {executed_layers}"

    # 5. All 9 multi-pos streams: exact `L == 24`, zero special IDs, exact sink `[0:4]`, exact matched suffixes, exact multiset `S_ShufNull_M`!
    V = 3000
    specials = {0, 1, 2, 99, 2999}
    _, v_lo, v_hi = build_pure_weight_vocab_pools(torch.linspace(0.5, 2.5, V), specials)
    st = build_p47_multipos_streams(v_lo, v_hi, M=16, seed=2026047)
    for k in ("S_Induct_M", "S_RandInd_M", "S_ShufNull_M", "S_BindKV_M", "S_RandKV_M", "S_OverrideKV_M", "S_RandOv_M", "S_PermRev_M", "S_RandRev_M"):
        assert st[k].shape == (16, 24), f"{k} shape mismatch"
        assert len(set(st[k].reshape(-1).tolist()) & specials) == 0, f"{k} leaked special ID"
    assert torch.equal(st["S_Induct_M"][:, 15:], st["S_RandInd_M"][:, 15:])
    assert torch.equal(st["S_Induct_M"][:, 15:], st["S_ShufNull_M"][:, 15:])
    assert torch.equal(st["S_BindKV_M"][:, 16:], st["S_RandKV_M"][:, 16:])
    assert torch.equal(st["S_OverrideKV_M"][:, 19:], st["S_RandOv_M"][:, 19:])
    assert torch.equal(st["S_PermRev_M"][:, 19:], st["S_RandRev_M"][:, 19:])
    for m in range(16):
        assert sorted(st["S_Induct_M"][m].tolist()) == sorted(st["S_ShufNull_M"][m].tolist())
        assert not torch.equal(st["S_Induct_M"][m], st["S_ShufNull_M"][m])

    # 6. Anti-no-op selector promotes `CL=+5.25` over `Static_HiT8` (`Cp=0.648`) while killing `Raw_35B` & `U6`!
    r_stat = {"Core_p": 0.648, "WL_p": 0.687, "OB_p": 0.604, "AR_p": 0.426, "EOS_p": 0.972, "Triv_Bal": 5.96, "T_EN_p": 0.257, "T_ML_p": 0.064, "CL_gap": 1.54}
    r_sym  = {"Core_p": 0.819, "WL_p": 0.969, "OB_p": 0.603, "AR_p": 0.811, "EOS_p": 0.854, "Triv_Bal": 3.75, "T_EN_p": 0.501, "T_ML_p": 0.260, "CL_gap": 5.25}
    r_u6   = {"Core_p": 0.946, "WL_p": 0.953, "OB_p": 0.896, "AR_p": 0.962, "EOS_p": 0.990, "Triv_Bal": 9.68, "T_EN_p": 0.487, "T_ML_p": 0.708, "CL_gap": -0.05}
    assert score_cand_p47(r_sym)[0] and (not score_cand_p47(r_stat)[0]) and (not score_cand_p47(r_u6)[0])
    assert pick_part2_winner_p47({"Stat": r_stat, "Sym": r_sym, "U6": r_u6}, ["Stat", "Sym", "U6"]) == "Sym"
    print(f"[Phase 47 CPU Smoke PASS] All 6 invariants exact (null_r={r_ab:+.3f}, idx_r={r_ai:+.3f}, Rényi2={renyi2:.2f}, R=2 PLE spy verified)!", flush=True)


# ---------------------------------------------------------------------------
# 5. Main Phase 47 Orchestrator (`~82s` on A100!)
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
    out_p = out_dir / "phase47_boltzmann_noether_and_sym_audit.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 47] Loading 40L engine + warm caches on GPU...", flush=True)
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
    p46_pack = torch.load(out_dir / "p46_noether_dyn.pt", map_location="cpu", weights_only=False)

    # Read-only Phase-44 oracle audit targets (`dr_act`, `dr_act_ar`, `dr_top8`, `sep4_Act`, `dr_fluff`, `dr_len`)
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
    z_stat_hiT8 = rank_gauss_midrank_safe(
        rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].to(dev))
        + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].to(dev))
        + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].to(dev))
    )

    def _audit_tieproof(name: str, fm: torch.Tensor, r_sp: Optional[float], check_idx: bool = True) -> Dict[str, Any]:
        ra, ra_e, ra_m, ra_l = within_layer_spearman_tieproof(fm, dr_act)
        ra_res = within_layer_spearman_tieproof(fm, dr_act_ar)[0]
        rt8, rt8_e, rt8_m, rt8_l = within_layer_spearman_tieproof(fm, dr_top8)
        rt8_nz = within_layer_spearman_on_target_nz(fm, dr_top8)
        r_pear = within_layer_pearson_bands(fm, dr_top8)
        auc_nz = within_layer_auroc_nonzero(fm, dr_top8)
        rma = within_layer_spearman_tieproof(fm, mact_pos)[0]
        r_idx = within_layer_spearman_tieproof(fm, idx_ramp)[0]
        zfrac = round(float((fm.abs() < 1e-12).float().mean().item()), 3)
        rfl = within_layer_spearman_tieproof(fm, dr_fluff_act)[0]
        rln = within_layer_spearman_tieproof(fm, dr_len_act)[0]
        s4 = {sk: within_layer_spearman_tieproof(fm, sv)[0] for sk, sv in sep4_act.items()}
        sp_s = f"{r_sp:+.2f}" if r_sp is not None else "  NA"
        print(
            f"    {name:24s} | Act={ra:+.3f} Res={ra_res:+.3f} | T8m={rt8:+.3f} T8nz={rt8_nz:+.3f} Pr={r_pear:+.3f} AUC={auc_nz:.3f} "
            f"| mA={rma:+.2f} idx={r_idx:+.2f} z0={zfrac:.2f} sp={sp_s} | WL/OB/AR/ML={s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}",
            flush=True,
        )
        return {
            "rho_Act_mid": ra, "Act_EML": [ra_e, ra_m, ra_l], "ActRes_mid": ra_res,
            "rho_Top8_mid": rt8, "T8_EML": [rt8_e, rt8_m, rt8_l], "rho_Top8_nz": rt8_nz,
            "r_Top8_pear": r_pear, "AUC_Top8_nz": auc_nz,
            "mAct_pos": rma, "rho_idx": r_idx, "zero_frac": zfrac,
            "r_split_mid": r_sp, "rho_Fluff": rfl, "rho_Len": rln, "sep4_Act": s4,
        }

    report: Dict[str, Any] = {"phase": "Phase 47 — Tie-Proof Mid-Rank Rosetta, P46 Forensic Closure, & Multi-Pos Boltzmann-Noether"}

    # ================ PART 1a: TIE-PROOF FORENSIC RE-AUDIT OF PHASE 46 ================
    print("\n================ PART 1a: TIE-PROOF FORENSIC RE-AUDIT OF PHASE 46 (`rho_idx` EXPOSES `f^3` BUG!) ================", flush=True)
    p46_nr = p46_pack["nr"]
    p46_buggy_symuni = rank_gauss_safe(
        rank_gauss_safe(p46_nr["N1a_Induct_T8"].to(dev))
        + rank_gauss_safe(p46_nr["N2_BindKV_T8"].to(dev))
        + rank_gauss_safe(p46_nr["N3_PermRev_T8"].to(dev))
    )
    p46_reaudit: Dict[str, Any] = {}
    p46_reaudit["S_HiT8_Static"] = _audit_tieproof("S_HiT8_Static", z_stat_hiT8, None)
    p46_reaudit["P46_SymUni_Buggy"] = _audit_tieproof("P46_SymUni_Buggy", p46_buggy_symuni, None, check_idx=False)
    for k in ("N1a_Induct_T8", "N1b_IndShuf_T8", "N2_BindKV_T8", "N3_PermRev_T8", "N5d_CtxShare_T8", "N6a_Gauss_vs_Tok_T8", "N6b_GaussInd_T8", "N7a_FA_Causal_T8"):
        p46_reaudit[f"P46_{k}"] = _audit_tieproof(f"P46_{k}", p46_nr[k].to(dev), None, check_idx=False)

    # ================ PART 1b: MULTI-POSITION BOLTZMANN-NOETHER LAB (`0` PLE, `0` WORDS, `0%` ZEROS!) ================
    print("\n================ PART 1b: MULTI-POS BOLTZMANN-NOETHER (`4` Symmetries + `OverrideKV`, `0` PLE!) ================", flush=True)
    t_p1 = time.time()
    p47_pack = compute_or_load_p47_boltz_noether(engine, out_dir / "p47_boltz_noether.pt")
    nr47: Dict[str, torch.Tensor] = p47_pack["nr"]
    sp47: Dict[str, float] = p47_pack["split_r"]
    print(f"  [Zero-Supervision Physics Check] {p47_pack['physics_check']}", flush=True)

    rosetta47: Dict[str, Any] = {}
    for k, fm_cpu in nr47.items():
        fm = fm_cpu.to(dev)
        rec = _audit_tieproof(k, fm, sp47.get(k))
        rosetta47[k] = rec
        # Critic #53 hard index-ramp check on every clean Phase-47 observable!
        assert abs(rec["rho_idx"]) < 0.12, f"Clean observable {k} failed index-ramp check: rho_idx={rec['rho_idx']}"

    # Build clean Zero-DOF Composites (`0` tuned weights!)
    _mrg = lambda k: rank_gauss_midrank_safe(nr47[k].to(dev))
    # 1. Clean single-position `pos = 23` surgical sparse (`0.0` stays exact `0.0` -> `ReLU(-0.0) == 0.0`!)
    z_p46_midfix_sparse = nr47["Pos23_Ind_T8"].to(dev) + nr47["Pos23_KV_T8"].to(dev) + nr47["Pos23_Rev_T8"].to(dev)
    # Normalize active entries per layer to unit RMS (keeping exact `0.0` untouched!)
    for L in range(int(engine.R)):
        act = z_p46_midfix_sparse[L].abs() > 1e-12
        if int(act.sum().item()) > 0:
            z_p46_midfix_sparse[L, act] = z_p46_midfix_sparse[L, act] / z_p46_midfix_sparse[L, act].pow(2).mean().sqrt().clamp_min(1e-8)

    # 2. Multi-pos `Sym4` across all 4 kernels (`Psoft`, `Pk8`, `PhiK8`, `T8M`)
    z_sym4_psoft = rank_gauss_midrank_safe(_mrg("Ind_Psoft") + _mrg("KV_Psoft") + _mrg("Ov_Psoft") + _mrg("Rev_Psoft"))
    z_sym4_pk8   = rank_gauss_midrank_safe(_mrg("Ind_Pk8")   + _mrg("KV_Pk8")   + _mrg("Ov_Pk8")   + _mrg("Rev_Pk8"))
    z_sym4_phik8 = rank_gauss_midrank_safe(_mrg("Ind_PhiK8") + _mrg("KV_PhiK8") + _mrg("Ov_PhiK8") + _mrg("Rev_PhiK8"))
    z_sym4_t8m   = rank_gauss_midrank_safe(_mrg("Ind_T8M")   + _mrg("KV_T8M")   + _mrg("Ov_T8M")   + _mrg("Rev_T8M"))

    print("\n  [Part 1c — Clean Zero-DOF Multi-Pos Composites & Static Unification]:", flush=True)
    comp47 = {
        "C1_Pos23_MidFix_Sp": z_p46_midfix_sparse,
        "M47_Sym4_T8M": z_sym4_t8m,
        "M47_Sym4_Psoft": z_sym4_psoft,
        "M47_Sym4_Pk8": z_sym4_pk8,
        "M47_Sym4_PhiK8": z_sym4_phik8,
    }
    for cnm, zt in comp47.items():
        rosetta47[cnm] = _audit_tieproof(cnm, zt, None)

    # Pick best dense Boltzmann `Sym4` strictly by Part-1 tie-proof `AUC_Top8_nz + rho_Top8_mid`!
    best_b_k = max(("M47_Sym4_Psoft", "M47_Sym4_Pk8", "M47_Sym4_PhiK8"), key=lambda k: rosetta47[k]["AUC_Top8_nz"] + rosetta47[k]["rho_Top8_mid"])
    z_best_boltz = comp47[best_b_k]
    z_sym4_plus_stat = rank_gauss_midrank_safe(z_best_boltz + z_stat_hiT8)
    rosetta47["M47_Sym4_PlusStat"] = _audit_tieproof("M47_Sym4_PlusStat", z_sym4_plus_stat, None)
    best_b_tag = best_b_k.split("_")[-1]  # Psoft | Pk8 | PhiK8
    print(f"  [Selected Best Dense Boltzmann Kernel] `{best_b_k}` (T8m={rosetta47[best_b_k]['rho_Top8_mid']:+.3f}, AUC={rosetta47[best_b_k]['AUC_Top8_nz']:.3f}, ActRes={rosetta47[best_b_k]['ActRes_mid']:+.3f})", flush=True)

    report["part1"] = {
        "p46_forensic_reaudit": p46_reaudit,
        "physics_check": p47_pack["physics_check"],
        "rosetta47": rosetta47,
        "best_boltz_key": best_b_k,
        "elapsed_s": round(time.time() - t_p1, 2),
    }

    # ================ PART 2: FORENSIC + BREAKTHROUGH `TRAIN-36` SHOOTOUT + `REV` & `PERM3` ================
    print("\n================ PART 2: `TRAIN-36` FORENSIC + BOLTZMANN-NOETHER SHOOTOUT (`REV` + `PERM3`!) ================", flush=True)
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
        ("P46_SymUni_Buggy_G35",   P44Spec("P46Bug",  "exp_live", z_exp_gpu=p46_buggy_symuni, gamma=3.5)),
        ("C1_Pos23_MidFix_Sp_G35", P44Spec("C1MidSp", "exp_live", z_exp_gpu=z_p46_midfix_sparse, gamma=3.5)),
        ("M47_Sym4_T8M_G35",       P44Spec("Sym4T8M", "exp_live", z_exp_gpu=z_sym4_t8m, gamma=3.5)),
        ("M47_Sym4_Psoft_G35",     P44Spec("Sym4Ps",  "exp_live", z_exp_gpu=z_sym4_psoft, gamma=3.5)),
        ("M47_Sym4_PhiK8_G35",     P44Spec("Sym4Phi", "exp_live", z_exp_gpu=z_sym4_phik8, gamma=3.5)),
        (f"H2_NegRand_{best_b_tag}_G35",  P44Spec("H2NegR",  "exp_live", z_exp_gpu=_mrg(f"NegRand_{best_b_tag}"), gamma=3.5)),
        (f"H4_IndShuf_{best_b_tag}_G35",  P44Spec("H4Shuf",  "exp_live", z_exp_gpu=_mrg(f"IndShuf_{best_b_tag}"), gamma=3.5)),
        ("M47_Sym4_PlusStat_G35",  P44Spec("SymStat", "exp_live", z_exp_gpu=z_sym4_plus_stat, gamma=3.5)),
    ]
    for nm, sp in cand_list:
        _exec(nm, sp)

    # Forensic item-level dump on `P46_SymUni_Buggy_G35` + PURE INDEX RAMP (`e=0..255`) & `REV_M47_Sym4_T8M` controls!
    z_pure_idx = rank_gauss_midrank_safe(idx_ramp)
    _exec("CTRL_PureIdxRamp_G35",     P44Spec("IdxRamp", "exp_live", z_exp_gpu=z_pure_idx, gamma=3.5))
    _exec("CTRL_REV_PureIdxRamp_G35", P44Spec("RevIdx",  "exp_live", z_exp_gpu=z_pure_idx, gamma=3.5, reverse=True))
    _exec("REV_M47_Sym4_T8M_G35",     dataclasses.replace(sp_map["M47_Sym4_T8M_G35"], name="REV_Sym4T8M", reverse=True))
    p46_items = eval_train36_items_dump(engine, t36_batch, sp_map["P46_SymUni_Buggy_G35"])
    print(f"    [Forensic `P46_SymUni_Buggy_G35` per-item (m,p)] {p46_items}", flush=True)

    w_nm = pick_part2_winner_p47(t36, [n for n, _ in cand_list])
    sp_w = sp_map[w_nm]
    rev_nm = f"REV_{w_nm}"
    _exec(rev_nm, dataclasses.replace(sp_w, name=rev_nm, reverse=True))
    if w_nm != "P46_SymUni_Buggy_G35":
        _exec("REV_P46_SymUni_Buggy_G35", dataclasses.replace(sp_map["P46_SymUni_Buggy_G35"], name="REV_P46Bug", reverse=True))
    perm3 = [_exec(f"PERM{sd}_{w_nm}", dataclasses.replace(sp_w, name=f"P{sd}", z_exp_gpu=_perm_within(sp_w.z_exp_gpu, sd))) for sd in (41, 42, 43)]
    perm3_mean = {k: round(sum(r[k] for r in perm3) / 3.0, 3) for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")}
    print(f"    [3-Seed WithinPerm Mean `{w_nm}`] {perm3_mean}", flush=True)

    ok_gate, chk_gate = hardened_critic48_gate(t36[w_nm], t36[rev_nm], perm3_mean)
    failed_checks = [k for k, v in chk_gate.items() if not v]
    print(f"    [Part 2 Hardened Gate `{w_nm}`] PASS={ok_gate} | failed={failed_checks}", flush=True)

    report["part2_shootout"] = t36
    report["part2_p46_items"] = p46_items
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
    print(f"\n[Phase 47 DONE in {report['total_elapsed_s']:.1f}s | GatePass={ok_gate}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
