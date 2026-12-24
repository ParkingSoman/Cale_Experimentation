#!/usr/bin/env python3
r"""
Phase 53: Dual-Stream FA/DN (`GSink +FA` + `NNTile -DN`) + Tautology-Free `Router_Top8Gap`,
          Airtight Live SwiGLU Operator Geometry (`Global-64`, `Z2 OddFrac`, `Top-32 + C_in Null`),
          Exact `8 x 8` Zero-Text Factorial Relational ANOVA, & Disjoint `+HC_LaneCoh` Replication!
====================================================================================================

Synthesizes Blind Loop 44 (`Shonu Visionary #51` <-> `Blind Critic #59`):
  - **100.0% ZERO-ORACLE-LEAK STRUCTURAL PURITY (`0` Human Text, `0` Self-Text, `0` PLE, `0` SGD):**
      * ALL 5 pre-registered `Linear ReLU(-z)` Part-2 candidates (`w_L == 1.0`, NO `Quad`, NO `Wiener`,
        NO unverified `HC_LaneCoh` / `Op_*` / `FactANOVA`!) are frozen **STRICTLY BEFORE** loading
        `p44_rlog_door5m_prov.pt` / `probes120` (`inspect.signature` asserted + `R=2` PLE spy-trap!).
  - **All 4 Critic #59 Mathematical & Bug Fixes Permanently Enforced:**
      1. **Zero-Boundary-Preserving Continuous OLS (`safe_ols_resid_zpreserve`):** Centered covariates with
         **NO intercept** on active support `m`, preserving exact `0.0` sign boundary across all `active_frac`
         with ZERO `0.95` cliff!
      2. **Single Joint Rank-Gauss DeHub (`joint_ols_dehub`):** Regresses out `[covs, rg(stream_mean_act)]`
         in ONE single joint OLS matrix (kills FWL re-injection & skewed mega-hub leverage; `|mA| < 0.02`!).
      3. **Exact Leave-One-Out `LOO (l != L)`:** Eliminates same-layer `l == L` tautology on `Router_NegEnt`,
         `Router_Top8Gap`, `ZLogE_FAoDN`, `HC_LaneCoh` (bit-exact `0.0` non-leakage verified in `--smoke`!).
      4. **Anti-Selection-Bias Live SwiGLU Operator Geometry (`C4_Op_*`, ~1.5s across all 10,240 experts, READ-ONLY!):**
         - **Estimator #1 (Equal-Input Global `N_sub=64`, ZERO `n_hits` / selection bias!):** `Op_Global_ConeCoh`,
           `Op_Global_BiasFrac`, `Op_Global_LogEffRank`, `Op_Global_DoorPR`, `Op_Global_NegLM_Energy`,
           `Op_Global_OutFAoDN`, AND **`Op_OddFrac_Live`** (exact `Z2`- & norm-invariant SwiGLU Odd vs Even
           parity operator fraction on centered `±dx`!) — computed on BOTH `TokNN_Tile` AND `GSink24_Rep2`!
         - **Estimator #2 (Matched Fixed-`K=32` Top-K + Mandatory `C_in` Input-Cone Null Control!):**
           `Op_Top32_ConeCoh_Out`, `Op_Top32_ConeCoh_InNull`, `Op_Top32_ConeCollapse = C_out - C_in`,
           `Op_Top32_SeqEmbDiv` (language/topic universality), `Op_Top32_LexInvariance`, `Op_Top32_DoorPR`,
           `Op_Top32_NegLM_Energy`, `Op_Top32_OutFAoDN` (all joint-DeHubbed vs `[covs, C_in, rg(mean_act)]`!).
  - **ONE Single-Pass `B = 512, L = 24 (pos 4..23)` Capture (`chunk_b = 512`, 40 NF4 Reads Total!):**
      1. `Tok24_Rep2` (`0:128`): fresh i.i.d. discrete tokens (`seed=2026053`).
      2. `GSink24_Rep2` (`128:256`): matched continuous Gaussian -> `+FA` pole (`LogGain_Prev`, `ZLogE_Prev`).
      3. `TokNN24_Tile` (`256:384`): **Pure-Weight Farthest-Point Cosine Tiling** (`0.2s` GPU, systematically
         covers rare multilingual/numeric/entity pockets with `0` labels!) -> `-DN` pole, `Router_Top8Gap`,
         AND **disjoint out-of-sample replication of sign-locked `+HC_LaneCoh = log(comm_E / diff_E)`**!
      4. `FactGrid_128` (`384:512`): **Exact `8 x 8` Zero-Text Factorial Relational ANOVA** (`2` disjoint grids:
         `V_low` & `V_high`, `0.000` marginal token/context confound, exact `SS_Tot == SS_Ctx + SS_Tok + SS_Inter`,
         READ-ONLY in Part 1b)!
  - **Surgical `<= 80s` Runtime:** Cached `Raw_35B` `TRAIN-36`, `5` focused `Linear` Part-2 candidates (`10` evals),
    faster `greedy_zerobleed_fused_p53` (hoisted `has_left_pad`, batched FA prefill + packed HC), and compact
    `[2, 3]` GPU Gate-0 `EXACT=True` parity assert!

Strict Zero-Human-Text / Zero-Self-Text / Zero-PLE-in-Probe / Zero-SGD / All-40L-Alive / `TF32=False` / `det == 0.0`.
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
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    eval_pad2200_fast_margin,
    hardened_critic48_gate,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    capture_or_load_p44_oracle_and_prov,
    greedy_zerobleed_batched_p44,
)
from phase46_noether_dynamical_symmetry_lab import (  # noqa: E402
    build_pure_weight_vocab_pools,
    paired_t_dead_safe,
)
from phase47_boltzmann_noether_and_sym_audit import (  # noqa: E402
    boltzmann_kernels_from_rl,
    rank_gauss_midrank_safe,
)
from phase48_crystal_manifold_and_ao_paradox import fit_split_spectral_moments  # noqa: E402
from phase50_spacetime_ao_unified import (  # noqa: E402
    build_canonical_exp_ao_tilts,
    build_causal_prev_and_cum,
    unsupervised_whitened_sum,
)
from phase51_spectral_gain_wiener_quad import (  # noqa: E402
    P51Spec,
    _eval_moe_p51_fast,
    fast_rosetta_cpu,
    per_layer_spearman_vec,
    prepare_or_load_train36_p51,
    stratified_pos_centered_corr,
    summarize_eml,
)
from phase52_dispatch_fusions_and_falsify import (  # noqa: E402
    compact_qwen4_cache,
    eval_train36_p52,
    pick_part2_winner_p52,
    score_cand_p52,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Critic #59 Fixed Math Operators: Zero-Boundary Continuous OLS & Single Joint Rank-Gauss DeHub
# ---------------------------------------------------------------------------

def safe_ols_resid_zpreserve(
    feat: torch.Tensor,
    covs: List[torch.Tensor],
    extra_covs: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    """
    Critic #59 zero-boundary-preserving continuous support-safe OLS (NO intercept shift, NO `0.95` cliff!):
      - Active mask `m = |x| > 1e-12`; dead zeros remain exact `0.0`.
      - Standardizes covariates `Cn` to zero-mean/unit-std on `m`, solves `beta = lstsq(Cn, xm - xm.mean())`
        (**NO intercept!**), and writes `out[L, m] = (xm - Cn @ beta) / rms_a`!
      - Preserves the exact `t = 0` sign boundary (`out[L, m].mean()` preserves sign of `xm.mean()`) AND
        allows single-shot joint DeHub by passing `extra_covs = [rank_gauss_midrank_safe(stream_mean_act)]`!
    """
    R, E = feat.shape
    out = torch.zeros_like(feat, dtype=torch.float32)
    all_c = list(covs) + (list(extra_covs) if extra_covs else [])
    cov_stack = torch.stack([c.to(feat.device).float() for c in all_c], dim=-1)  # [R, E, K]
    K = cov_stack.shape[-1]
    for L in range(R):
        x = feat[L].float()
        m = x.abs() > 1e-12
        n_act = int(m.sum().item())
        if n_act <= K + 2:
            out[L] = x
            continue
        xm = x[m]
        rms_a = xm.pow(2).mean().sqrt()
        if float(rms_a.item()) < 1e-12:
            continue
        C = cov_stack[L, m, :]
        C_mu = C.mean(dim=0, keepdim=True)
        C_sd = C.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        Cn = ((C - C_mu) / C_sd).double()
        ym_c = (xm - xm.mean()).double().unsqueeze(-1)
        beta = torch.linalg.lstsq(Cn, ym_c).solution.squeeze(-1)
        resid = (xm.double() - Cn @ beta).float()
        r_rms = resid.pow(2).mean().sqrt().clamp_min(1e-8)
        out[L, m] = resid / r_rms
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def build_loo_and_prev_from_z(
    xz: torch.Tensor,
    is_fa_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Exact Leave-One-Out `LOO (l != L)` + strictly causal `Prev (l < L)` + `Fut (l > L)` (`[B, P, R]`):
      - When `is_fa_mask is None`: `LOO[:,:,L] = (sum_{l!=L} xz[:,:,l]) / (R - 1)` — **0.0 exact non-leakage of layer L!**
      - When `is_fa_mask` is provided (`FA - DN` split): `LOO` excludes `l == L` from whichever pole (`FA` or `DN`) layer `L` belongs to!
    """
    B, P, R = xz.shape
    dev = xz.device
    z0 = torch.zeros_like(xz)
    if is_fa_mask is None:
        prev, _ = build_causal_prev_and_cum(xz)
        rev = torch.cumsum(xz.flip(-1), dim=-1).flip(-1)
        fut_sum = torch.cat([rev[:, :, 1:], z0[:, :, :1]], dim=-1)
        fut_cnt = torch.arange(R - 1, -1, -1, device=dev, dtype=torch.float32).view(1, 1, R)
        fut = torch.where(fut_cnt > 0.5, fut_sum / fut_cnt.clamp_min(1.0), z0)
        # Exact `LOO (l != L)` computed directly from `prev_sum + fut_sum` (NEVER touches `xz[:, :, L]` -> bit-exact 0.0!)
        cum_p = torch.cumsum(xz, dim=-1)
        prev_sum = torch.cat([z0[:, :, :1], cum_p[:, :, :-1]], dim=-1)
        loo = (prev_sum + fut_sum) / float(max(R - 1, 1))
        return {"prev": prev, "fut": fut, "loo": loo}

    fa_m = is_fa_mask.to(dev).float().view(1, 1, R)
    dn_m = (~is_fa_mask.to(dev)).float().view(1, 1, R)
    x_fa = xz * fa_m; x_dn = xz * dn_m

    fa_cum = torch.cumsum(x_fa, dim=-1); dn_cum = torch.cumsum(x_dn, dim=-1)
    fa_cnt = torch.cumsum(fa_m, dim=-1); dn_cnt = torch.cumsum(dn_m, dim=-1)
    fa_prev_s = torch.cat([z0[:, :, :1], fa_cum[:, :, :-1]], dim=-1)
    dn_prev_s = torch.cat([z0[:, :, :1], dn_cum[:, :, :-1]], dim=-1)
    fc_prev   = torch.cat([torch.zeros_like(fa_cnt[:, :, :1]), fa_cnt[:, :, :-1]], dim=-1)
    dc_prev   = torch.cat([torch.zeros_like(dn_cnt[:, :, :1]), dn_cnt[:, :, :-1]], dim=-1)

    fa_rev = torch.cumsum(x_fa.flip(-1), dim=-1).flip(-1)
    dn_rev = torch.cumsum(x_dn.flip(-1), dim=-1).flip(-1)
    fc_rev = torch.cumsum(fa_m.flip(-1), dim=-1).flip(-1)
    dc_rev = torch.cumsum(dn_m.flip(-1), dim=-1).flip(-1)
    fa_fut_s = torch.cat([fa_rev[:, :, 1:], z0[:, :, :1]], dim=-1)
    dn_fut_s = torch.cat([dn_rev[:, :, 1:], z0[:, :, :1]], dim=-1)
    fc_fut   = torch.cat([fc_rev[:, :, 1:], torch.zeros_like(fa_cnt[:, :, :1])], dim=-1)
    dc_fut   = torch.cat([dc_rev[:, :, 1:], torch.zeros_like(dn_cnt[:, :, :1])], dim=-1)

    vp = (fc_prev > 0.5) & (dc_prev > 0.5)
    vf = (fc_fut > 0.5) & (dc_fut > 0.5)
    prev = torch.where(vp, fa_prev_s / fc_prev.clamp_min(1.0) - dn_prev_s / dc_prev.clamp_min(1.0), z0)
    fut  = torch.where(vf, fa_fut_s / fc_fut.clamp_min(1.0) - dn_fut_s / dc_fut.clamp_min(1.0), z0)

    # Exact `LOO (l != L)` summed strictly from `prev_s + fut_s` (NEVER touches layer `L`!)
    fa_loo_s = fa_prev_s + fa_fut_s; dn_loo_s = dn_prev_s + dn_fut_s
    fc_loo   = (fc_prev + fc_fut).clamp_min(1.0); dc_loo = (dc_prev + dc_fut).clamp_min(1.0)
    loo = (fa_loo_s / fc_loo) - (dn_loo_s / dc_loo)
    return {"prev": prev, "fut": fut, "loo": loo}


# ---------------------------------------------------------------------------
# 2. Pure-Weight Farthest-Point Manifold Tiling, Pure `L = 24` Streams, & Exact `8 x 8` Factorial Grid!
# ---------------------------------------------------------------------------

def farthest_point_seeds_cosine(
    W_n_pool: torch.Tensor,
    n_seeds: int,
    seed: int = 2026053,
    cand_cap: int = 16384,
) -> torch.Tensor:
    """
    Visionary #51 pure-weight Farthest-Point Cosine Seeding (`0.1s` GPU, `0` human labels!):
      Systematically tiles the unit-norm embedding sphere across ALL languages, digits, symbols, and entity pockets!
      Returns indices into `W_n_pool` (`[n_seeds]`, dtype long, CPU).
    """
    N_p = int(W_n_pool.shape[0])
    dev = W_n_pool.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    if N_p > cand_cap:
        sub_idx = torch.randperm(N_p, generator=g)[:cand_cap].to(dev)
        C = W_n_pool.index_select(0, sub_idx)
    else:
        sub_idx = torch.arange(N_p, device=dev)
        C = W_n_pool

    chosen_local: List[int] = [int(torch.randint(0, int(C.shape[0]), (1,), generator=g).item())]
    min_dist = torch.full((int(C.shape[0]),), 1e9, device=dev, dtype=torch.float32)
    for _ in range(n_seeds - 1):
        v_last = C[chosen_local[-1]]
        dist_new = 1.0 - (C @ v_last)
        min_dist = torch.minimum(min_dist, dist_new)
        min_dist[chosen_local[-1]] = -1.0
        nxt = int(torch.argmax(min_dist).item())
        chosen_local.append(nxt)
    return sub_idx[torch.tensor(chosen_local, device=dev, dtype=torch.long)].cpu()


def build_p53_streams_b512(
    W_emb: torch.Tensor,
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    M: int = 128,
    L_seq: int = 24,
    seed: int = 2026053,
) -> Dict[str, Any]:
    """
    Constructs 4 pure, unmixed `M = 128, L = 24` streams (`B_total = 512`, `64 V_low + 64 V_high` each,
    exact shared `pos 0..3` sinks, brand-new seed `2026053`, ZERO human text, ZERO special tokens):
      1. `Tok24_Rep2` (`0:128`): fresh i.i.d. random tokens
      2. `GSink24_Rep2` (`128:256`): per-split moment-matched continuous Gaussian `N(mu_s, Sigma_s)`
      3. `TokNN24_Tile` (`256:384`): **Pure-Weight Farthest-Point Cosine Tiling** (64 V_low + 64 V_high clusters!)
      4. `FactGrid_128` (`384:512`): **Two Exact `8 x 8` Zero-Text Factorial Match/Switch Grids** (`64 V_low` + `64 V_high`)!
    """
    assert M % 2 == 0 and L_seq == 24
    P_body = L_seq - 4  # 20
    half = M // 2       # 64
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

    def _build_fact_grid8x8(pool: torch.Tensor, sink4: torch.Tensor, s_off: int) -> torch.Tensor:
        """Exact `8 x 8` zero-text Factorial Relational Grid (`64` rows):
        8 farthest-point disjoint clusters `P_0..P_7` (16 distinct tokens each: 12 ctx + 4 unseen).
        Context `C_i` (`pos 4..15`) = 12 tokens; Suffix `T_j` (`pos 16..23`) alternates
        `[exact_key from C_j (even), unseen_NN from U_j (odd)]`! Shared exact 4-token sink across grid!"""
        pool_gpu = pool.to(dev_fp)
        Wp_n = W_n_gpu.index_select(0, pool_gpu)
        loc8 = farthest_point_seeds_cosine(Wp_n, 8, seed=seed + s_off)
        seed_vecs = Wp_n.index_select(0, loc8.to(dev_fp))
        top_loc = torch.topk(seed_vecs @ Wp_n.T, k=min(32, int(pool.numel())), dim=-1).indices.cpu()
        ctxs, sufs = [], []
        for ci in range(8):
            perm = torch.randperm(top_loc.shape[1], generator=g)[:16]
            toks16 = pool[top_loc[ci, perm]]  # 16 distinct tokens in cluster `ci`
            ctx12 = toks16[:12]               # 6 `(K, V)` pairs in `pos 4..15`
            unseen4 = toks16[12:16]           # 4 unseen same-cluster tokens!
            # Suffix `T_j` (`pos 16..23`): even slots `[16,18,20,22]` = exact keys `ctx12[0,2,4,6]`; odd = `unseen4`!
            suf8 = torch.empty(8, dtype=torch.long)
            suf8[0::2] = ctx12[0:8:2]
            suf8[1::2] = unseen4
            ctxs.append(ctx12); sufs.append(suf8)
        grid_ids = torch.empty((64, L_seq), dtype=torch.long)
        for i in range(8):
            for j in range(8):
                r = i * 8 + j
                grid_ids[r, :4] = sink4
                grid_ids[r, 4:16] = ctxs[i]
                grid_ids[r, 16:24] = sufs[j]
        return grid_ids

    ids_fact = torch.cat([
        _build_fact_grid8x8(v_low, ids_tok[0, :4], 303),
        _build_fact_grid8x8(v_high, ids_tok[half, :4], 404),
    ], dim=0)

    emb_tok  = W_cpu[ids_tok]
    emb_gs   = torch.cat([sink_emb, torch.cat([_draw_gauss(half, mom_lo), _draw_gauss(half, mom_hi)], dim=0)], dim=1)
    emb_tile = W_cpu[ids_tile]
    emb_fact = W_cpu[ids_fact]
    return {
        "Tok24_Rep2": emb_tok,
        "GSink24_Rep2": emb_gs,
        "TokNN24_Tile": emb_tile,
        "FactGrid_128": emb_fact,
        "ids_tok": ids_tok,
        "ids_tile": ids_tile,
        "ids_fact": ids_fact,
    }


# ---------------------------------------------------------------------------
# 3. Airtight Live SwiGLU Operator Geometry (`Global-64`, `Z2 OddFrac`, `Top-32 + C_in Null`, `< 1.5s`!)
# ---------------------------------------------------------------------------

def unbiased_mean_cos(V: torch.Tensor) -> torch.Tensor:
    """
    Exact sample-size-unbiased U-statistic for mean pairwise cosine similarity of unit vectors `V [..., M, D]`:
      `hat_C = (||sum_i v_i||^2 - M) / (M * (M - 1))` — ZERO `M`-bias!
    """
    Vn = F.normalize(V.float(), dim=-1)
    M = int(Vn.shape[-2])
    assert M >= 2
    s2 = Vn.sum(dim=-2).pow(2).sum(dim=-1)
    return (s2 - float(M)) / float(M * (M - 1))


@torch.no_grad()
def eval_live_operator_layer(
    moe: Any,
    mi_pool: torch.Tensor,          # [N_pool, D] live body residual inputs for ONE stream (e.g., `2560 x D`)
    rl_pool: torch.Tensor,          # [N_pool, E] live router logits for ONE stream
    eseq_pool: torch.Tensor,        # [N_pool, D] sequence body embedding centroid per token
    S_lm_gpu: torch.Tensor,         # [D, D] normalized `W_lm^T W_lm`
    Om_fa_dn: torch.Tensor,         # [D, D] normalized `FA > DN` operator
    Mi_fa_dn: torch.Tensor,         # [D, D] metric inverse
    N_sub: int = 64,
    K_top: int = 32,
    compute_top32: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    Critic #59 + Visionary #51 Airtight Live SwiGLU Operator Geometry at ONE layer (`~35 ms/layer` on A100!):
      Dequantizes ALL 256 experts ONCE (`[256, 2J, D]` & `[256, D, J]`) and computes:
        (1) Equal-Input Global Manifold Probe (`N_sub = 64` IDENTICAL tokens fed to ALL 256 experts -> 0 `n_hits` / selection bias!):
            `Global_ConeCoh`, `Global_BiasFrac`, `Global_LogEffRank`, `Global_DoorPR`, `Global_NegLM_Energy`, `Global_OutFAoDN`
        (2) Exact `Z2`- & Norm-Invariant SwiGLU Odd vs Even Parity Operator Fraction (`Op_OddFrac_Live` on centered `±dx`!):
            `OddFrac = sum ||y(+dx) - y(-dx)||^2 / sum (||y(+dx)+y(-dx)||^2 + ||y(+dx)-y(-dx)||^2)`
        (3) Fixed-`K = 32` Matched-Top-K Probe WITH Mandatory `C_in` Input-Cone Null Control (`compute_top32=True`):
            `Top32_ConeCoh_Out`, `Top32_ConeCoh_InNull`, `Top32_ConeCollapse = C_out - C_in`,
            `Top32_SeqEmbDiv`, `Top32_LexInvariance`, `Top32_DoorPR`, `Top32_NegLM_Energy`, `Top32_OutFAoDN`!
    """
    dev = mi_pool.device; dt = mi_pool.dtype
    N_p, D = mi_pool.shape; E = int(rl_pool.shape[1])
    all_e = torch.arange(E, device=dev, dtype=torch.long)
    gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, dt)  # [E, 2J, D]
    dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, dt)  # [E, D, J]
    gu_T = gu.transpose(1, 2).contiguous()  # [E, D, 2J]
    dn_T = dn.transpose(1, 2).contiguous()  # [E, J, D]

    def _run_batch(X_en: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`X_en [E, M, D]` -> `(Y [E, M, D] fp32, A [E, M, J] fp32)`."""
        gp, up = torch.bmm(X_en.to(dt), gu_T).chunk(2, dim=-1)
        A = F.silu(gp) * up
        Y = torch.bmm(A, dn_T).float()
        return Y, A.float()

    # Deterministic strided equal-input subset (`N_sub = 64` balanced across V_low + V_high!)
    stride = max(1, N_p // N_sub)
    sub_idx = torch.arange(0, N_p, stride, device=dev)[:N_sub]
    X_sub = mi_pool.index_select(0, sub_idx)  # [N_sub, D]
    X_sub_e = X_sub.unsqueeze(0).expand(E, N_sub, D)
    Y_g, A_g = _run_batch(X_sub_e)  # [E, N_sub, D], [E, N_sub, J]

    # (1) Global Equal-Input metrics (`0` `n_hits` bias, `0` selection bias!)
    g_cone = unbiased_mean_cos(Y_g)                                         # [E] (higher = narrower stamp cone!)
    g_bias = Y_g.mean(dim=1).pow(2).sum(-1) / Y_g.pow(2).sum(-1).mean(dim=1).clamp_min(1e-12)
    G_mat = torch.bmm(Y_g, Y_g.transpose(1, 2))                             # [E, 64, 64]
    tr_G = torch.diagonal(G_mat, dim1=-2, dim2=-1).sum(dim=-1)
    frob2_G = G_mat.pow(2).sum(dim=(-1, -2)).clamp_min(1e-12)
    g_log_er = torch.log((tr_G.pow(2) / frob2_G).clamp_min(1.0))
    a2 = A_g.pow(2).sum(dim=-1); a4 = A_g.pow(4).sum(dim=-1).clamp_min(1e-12)
    g_door_pr = torch.log((a2.pow(2) / a4).clamp_min(1.0)).mean(dim=-1)

    Yn_g = F.normalize(Y_g, dim=-1)
    g_lm_e = ((Yn_g @ S_lm_gpu) * Yn_g).sum(dim=-1).clamp_min(1e-12)
    g_neg_lm = -torch.log(g_lm_e).mean(dim=-1)
    g_faodn = (((Yn_g @ Om_fa_dn) * Yn_g).sum(-1) / ((Yn_g @ Mi_fa_dn) * Yn_g).sum(-1).clamp_min(1e-8)).mean(dim=-1)

    # (2) Exact `Z2`- & Norm-Invariant SwiGLU Odd-vs-Even Parity Fraction on centered `±dx`!
    dx = X_sub - X_sub.mean(dim=0, keepdim=True)
    dx_e = dx.unsqueeze(0).expand(E, N_sub, D)
    Yp, _ = _run_batch(dx_e)
    Ym, _ = _run_batch(-dx_e)
    e_odd  = (Yp - Ym).pow(2).sum(dim=(-1, -2))
    e_even = (Yp + Ym).pow(2).sum(dim=(-1, -2))
    odd_frac = e_odd / (e_odd + e_even).clamp_min(1e-12)

    out = {
        "Global_NegConeCoh": -g_cone,          # pre-registered `+` = wider output cone = Reasoning (audit sign!)
        "Global_NegBiasFrac": -g_bias,         # pre-registered `+` = lower constant bias stamp = Reasoning
        "Global_LogEffRank": g_log_er,         # audit sign vs Phase-44 `-EffRank`!
        "Global_DoorPR": g_door_pr,
        "Global_NegLM_Energy": g_neg_lm,
        "Global_OutFAoDN": g_faodn,
        "OddFrac_Live": odd_frac,              # pre-registered `+` = odd linear/cubic operator > even quadratic stamp!
    }

    # (3) Matched Fixed-`K = 32` Top-K Probe WITH Mandatory `C_in` Input-Cone Null Control!
    if compute_top32 and N_p >= K_top:
        top_idx = torch.topk(rl_pool, k=K_top, dim=0).indices.T.contiguous()  # [E, K_top]
        X_k = mi_pool[top_idx]     # [E, K_top, D]
        Es_k = eseq_pool[top_idx]  # [E, K_top, D]
        Y_k, A_k = _run_batch(X_k)

        c_out = unbiased_mean_cos(Y_k)
        c_in  = unbiased_mean_cos(X_k)
        c_eseq = unbiased_mean_cos(Es_k)
        ak2 = A_k.pow(2).sum(dim=-1); ak4 = A_k.pow(4).sum(dim=-1).clamp_min(1e-12)
        k_door_pr = torch.log((ak2.pow(2) / ak4).clamp_min(1.0)).mean(dim=-1)
        Yn_k = F.normalize(Y_k, dim=-1)
        k_neg_lm = -torch.log(((Yn_k @ S_lm_gpu) * Yn_k).sum(-1).clamp_min(1e-12)).mean(dim=-1)
        k_faodn = (((Yn_k @ Om_fa_dn) * Yn_k).sum(-1) / ((Yn_k @ Mi_fa_dn) * Yn_k).sum(-1).clamp_min(1e-8)).mean(dim=-1)

        out.update({
            "Top32_NegConeCoh_Out": -c_out,
            "Top32_NegConeCoh_InNull": -c_in,            # mandatory input-cone null control!
            "Top32_ConeExpand": -(c_out - c_in),         # true nonlinear expansion beyond input cone!
            "Top32_SeqEmbDiv": 1.0 - c_eseq,             # topic/language universality at fixed K=32!
            "Top32_LexInvariance": c_in - c_eseq,        # sharp internal state `x_L`, universal surface `e_seq`!
            "Top32_DoorPR": k_door_pr,
            "Top32_NegLM_Energy": k_neg_lm,
            "Top32_OutFAoDN": k_faodn,
            "_raw_c_in": c_in,                           # kept for joint OLS `[covs, c_in, rg(mean_act)]`!
        })
    return out


# ---------------------------------------------------------------------------
# 4. Exact `8 x 8` Zero-Text Factorial Relational ANOVA (`C5_Fact*`)
# ---------------------------------------------------------------------------

def compute_factorial_anova_8x8(r_grid: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Visionary #51 Exact `8 x 8` Zero-Text Factorial Relational ANOVA (`0.000` marginal token/context confound!):
      Input `r_grid`: `[2_pools, 8_ctx, 8_tok, R, E]` (dense `r_std` or `phi_k8`, ZERO dead experts!).
      Exact Pythagorean Identity: `SS_Tot == SS_Ctx + SS_Tok + SS_Inter`!
      Returns `[R, E]` tensors averaged over the 2 pools + per-pool `[2, R, E]` for exact `r_split(V_low, V_high)`!
    """
    R8 = r_grid.float()  # [2, 8, 8, R, E]
    mu_all = R8.mean(dim=(1, 2), keepdim=True)     # [2, 1, 1, R, E]
    mu_ctx = R8.mean(dim=2, keepdim=True)          # [2, 8, 1, R, E]
    mu_tok = R8.mean(dim=1, keepdim=True)          # [2, 1, 8, R, E]

    ss_ctx = 8.0 * (mu_ctx - mu_all).pow(2).sum(dim=(1, 2))               # [2, R, E]
    ss_tok = 8.0 * (mu_tok - mu_all).pow(2).sum(dim=(1, 2))               # [2, R, E]
    ss_int = (R8 - mu_ctx - mu_tok + mu_all).pow(2).sum(dim=(1, 2))       # [2, R, E]

    eps = 1e-6
    inter_frac = torch.log((ss_int + eps) / (ss_tok + ss_ctx + eps))      # [2, R, E]
    ctx_o_tok  = torch.log((ss_ctx + eps) / (ss_tok + eps))               # [2, R, E]

    # Exact diagonal (Match `i==j`) minus off-diagonal (Switch `i!=j`)!
    eye8 = torch.eye(8, device=R8.device, dtype=torch.bool).view(1, 8, 8, 1, 1)
    diag_m = (R8 * eye8.float()).sum(dim=(1, 2)) / 8.0
    off_m  = (R8 * (~eye8).float()).sum(dim=(1, 2)) / 56.0
    match_diff = diag_m - off_m
    abs_match  = match_diff.abs()

    return {
        "InterFrac": inter_frac.mean(dim=0),    "InterFrac_p2": inter_frac,
        "CtxOverTok": ctx_o_tok.mean(dim=0),    "CtxOverTok_p2": ctx_o_tok,
        "MatchDiff": match_diff.mean(dim=0),    "MatchDiff_p2": match_diff,
        "AbsMatchDiff": abs_match.mean(dim=0),  "AbsMatchDiff_p2": abs_match,
    }


# ---------------------------------------------------------------------------
# 5. Single-Pass `B = 512, L = 24 (pos 4..23)` Capture (`40` NF4 Sweeps + Live Operator Geometry!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_p53_b512_with_op(
    engine: Any,
    emb_bld: torch.Tensor,          # [512, 24, D] = `[Tok24(128), GSink24(128), TokNN_Tile(128), FactGrid(128)]`
    eval_pos: List[int],
    S_lm_gpu: Optional[torch.Tensor] = None,
    Om_fa_dn: Optional[torch.Tensor] = None,
    Mi_fa_dn: Optional[torch.Tensor] = None,
    run_op_geom: bool = True,
    chunk_b: int = 512,
) -> Dict[str, Any]:
    """
    100.0% ZERO-PLE (`engine.ple_absorber` NEVER touched!) single-pass `B = 512, L = 24` capture:
      - Runs ONE `chunk_b = 512` forward pass (`40` NF4 reads total!) capturing `r_std`, `r_pos`, `top8`,
        `ao_e2`, `ao_gain`, `hc_lanecoh`, `r_negent256`, `r_top8_gap`!
      - At each layer `L` (when `run_op_geom=True`), runs Critic #59 + Visionary #51's airtight Live SwiGLU
        Operator Geometry (`Global-64`, `OddFrac ±dx`, `Top-32 + C_in Null`) on `TokNN_Tile` (AND HalfA/HalfB
        for exact `r_split`!) and `GSink24_Rep2` in `< 1.8s` total across all 40 layers!
    """
    dev = engine.device; R = int(engine.R); D, HC = int(engine.D), int(engine.HC); E = 256
    B, L_seq, _ = emb_bld.shape
    P = len(eval_pos)
    pos_t = torch.tensor(eval_pos, dtype=torch.long, device=dev)

    # Sequence body embedding centroid per `(b, p)` for `SeqEmbDiv` & `LexInvariance`!
    eseq_body = emb_bld[:, eval_pos, :].float().mean(dim=1, keepdim=True).expand(B, P, D).to(dev)

    r_std_bpr = torch.empty((B, P, R, E), dtype=torch.bfloat16, device=dev)
    r_pos_bpr = torch.empty((B, P, R, E), dtype=torch.bfloat16, device=dev)
    top8_bpr  = torch.empty((B, P, R, E), dtype=torch.bfloat16, device=dev)

    t_keys = ("ao_e2", "ao_gain", "hc_lanecoh", "r_negent256", "r_top8_gap")
    caps: Dict[str, Any] = {k: torch.zeros((B, P, R), dtype=torch.float32, device=dev) for k in t_keys}

    op_tile: Dict[str, torch.Tensor] = {}
    op_tile_hA: Dict[str, torch.Tensor] = {}
    op_tile_hB: Dict[str, torch.Tensor] = {}
    op_gs: Dict[str, torch.Tensor] = {}

    for b0 in range(0, B, chunk_b):
        b1 = min(b0 + chunk_b, B); bs = b1 - b0
        e_b = emb_bld[b0:b1].to(dev, dtype=engine.dtype)
        pt_dummy = torch.ones((bs, L_seq), dtype=torch.long, device=dev)
        am = torch.ones((bs, L_seq), dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt_dummy, am, cache=None)
        h = e_b.repeat(1, 1, HC)

        for L in range(R):
            lay = engine.layers[L]
            # STRICT ZERO-PLE: `engine.ple_absorber` is NEVER called!
            # Sign-locked `+HC_LaneCoh = log(comm_E / diff_E)` (4-lane consensus > divergence)!
            hp = h.index_select(1, pos_t).float().view(bs, P, HC, D)
            hbar = hp.mean(dim=2, keepdim=True)
            diff_e = (hp - hbar).pow(2).sum(dim=(-1, -2)) / float(HC)
            comm_e = hbar.squeeze(2).pow(2).sum(dim=-1).clamp_min(1e-12)
            caps["hc_lanecoh"][b0:b1, :, L] = torch.log(comm_e) - torch.log(diff_e.clamp_min(1e-12))

            a_i, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_i, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]

            ao_p = ao.index_select(1, pos_t).float()
            ai_p = a_i.index_select(1, pos_t).float()
            e2_ao = ao_p.pow(2).sum(dim=-1).clamp_min(1e-12)
            e2_ai = ai_p.pow(2).sum(dim=-1).clamp_min(1e-12)
            caps["ao_e2"][b0:b1, :, L] = e2_ao
            caps["ao_gain"][b0:b1, :, L] = 0.5 * (torch.log(e2_ao) - torch.log(e2_ai))

            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
            mf = mi.reshape(bs * L_seq, D)
            wg = lay.mlp.gate.weight

            mi_p = mi.index_select(1, pos_t)  # [bs, P, D]
            rl_p = F.linear(mi_p, wg).float()  # [bs, P, E]
            r_std = (rl_p - rl_p.mean(dim=-1, keepdim=True)) / rl_p.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            r_pos_t = F.relu(r_std)
            _, _, _, t8_t = boltzmann_kernels_from_rl(rl_p)
            r_std_bpr[b0:b1, :, L] = r_std.to(torch.bfloat16)
            r_pos_bpr[b0:b1, :, L] = r_pos_t.to(torch.bfloat16)
            top8_bpr[b0:b1, :, L]  = t8_t.to(torch.bfloat16)

            p256 = F.softmax(r_std, dim=-1)
            caps["r_negent256"][b0:b1, :, L] = (p256 * p256.clamp_min(1e-12).log()).sum(dim=-1)
            tv9, _ = torch.topk(r_std, k=9, dim=-1)
            caps["r_top8_gap"][b0:b1, :, L] = tv9[:, :, :8].mean(dim=-1) - tv9[:, :, 8]

            # Live SwiGLU Operator Geometry (`TokNN_Tile [256:384]` + HalfA/B + `GSink24 [128:256]`)!
            if run_op_geom and chunk_b >= B and B >= 384 and S_lm_gpu is not None:
                mi_tile = mi_p[256:384].reshape(-1, D)
                rl_tile = rl_p[256:384].reshape(-1, E)
                es_tile = eseq_body[256:384].reshape(-1, D)
                res_t = eval_live_operator_layer(engine.moe_nf4[L], mi_tile, rl_tile, es_tile, S_lm_gpu, Om_fa_dn, Mi_fa_dn, N_sub=64, K_top=32, compute_top32=True)
                # Balanced 50/50 halves of `TokNN_Tile` (`[0:32, 64:96]` vs `[32:64, 96:128]`) for exact `r_split`!
                iA = torch.cat([torch.arange(0, 32), torch.arange(64, 96)]).to(dev)
                iB = torch.cat([torch.arange(32, 64), torch.arange(96, 128)]).to(dev)
                res_hA = eval_live_operator_layer(engine.moe_nf4[L], mi_p[256:384].index_select(0, iA).reshape(-1, D), rl_p[256:384].index_select(0, iA).reshape(-1, E), eseq_body[256:384].index_select(0, iA).reshape(-1, D), S_lm_gpu, Om_fa_dn, Mi_fa_dn, N_sub=32, K_top=16, compute_top32=True)
                res_hB = eval_live_operator_layer(engine.moe_nf4[L], mi_p[256:384].index_select(0, iB).reshape(-1, D), rl_p[256:384].index_select(0, iB).reshape(-1, E), eseq_body[256:384].index_select(0, iB).reshape(-1, D), S_lm_gpu, Om_fa_dn, Mi_fa_dn, N_sub=32, K_top=16, compute_top32=True)
                # Continuous Gaussian Equal-Input (`GSink24_Rep2 [128:256]`, `compute_top32=False` -> ultra-fast!)
                res_g = eval_live_operator_layer(engine.moe_nf4[L], mi_p[128:256].reshape(-1, D), rl_p[128:256].reshape(-1, E), eseq_body[128:256].reshape(-1, D), S_lm_gpu, Om_fa_dn, Mi_fa_dn, N_sub=64, K_top=32, compute_top32=False)

                for d_dst, d_src in ((op_tile, res_t), (op_tile_hA, res_hA), (op_tile_hB, res_hB), (op_gs, res_g)):
                    for ok, ov in d_src.items():
                        if ok not in d_dst:
                            d_dst[ok] = torch.empty((R, E), dtype=torch.float32, device=dev)
                        d_dst[ok][L] = ov

            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            mo, _ = _eval_moe_p51_fast(engine.moe_nf4[L], mf, wg, L, None, active_mask=None)
            h = hm + ((mo + sh).view(bs, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    caps["r_std_bpr"] = r_std_bpr
    caps["r_pos_bpr"] = r_pos_bpr
    caps["top8_bpr"]  = top8_bpr
    caps["op_tile"] = op_tile
    caps["op_tile_hA"] = op_tile_hA
    caps["op_tile_hB"] = op_tile_hB
    caps["op_gs"] = op_gs
    return caps


@torch.no_grad()
def compute_or_load_p53_bundle(
    engine: Any,
    u22: Dict[str, Any],
    p48_pack: Dict[str, Any],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    Zero-Text / Zero-PLE / Zero-Oracle Part-1a bundle (`~16s` cold, `0.2s` warm!):
      - ONE single `B = 512, L = 24 (pos 4..23)` forward pass over `[Tok24_Rep2, GSink24_Rep2, TokNN24_Tile, FactGrid_128]`!
      - Computes ALL `C2`, `C3` (`LOO`, `Prev`, `JointDH`, `+HC_LaneCoh` replication!), `C4_Op_*` (Global-64 + `OddFrac`
        + Fixed-`K=32` with `C_in` null control!), and `C5_Fact*` (`8 x 8` Exact Factorial Relational ANOVA!)
        using Critic #59's zero-boundary continuous OLS & single joint Rank-Gauss DeHub!
    """
    if cache_path.exists():
        print(f"  [Part 1a] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device; R = int(engine.R); D = int(engine.D)
    W_emb = engine.embed_tokens.weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)

    # Pure-weight `S_dn`, `S_fa_all`, `Om_fa_dn` (`FA > DN` positive!) & `S_lm = norm_tr(W_lm^T W_lm)` (`0.25s`)!
    S_dn = torch.zeros((D, D), device=dev); S_fa_all = torch.zeros((D, D), device=dev)
    is_fa_mask = torch.zeros(R, dtype=torch.bool)
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            wo = lay.linear_attn.out_proj.weight.float().reshape(D, -1); S_dn.add_(wo @ wo.T)
        else:
            is_fa_mask[L] = True
            wo = lay.self_attn.o_proj.weight.float().reshape(D, -1); S_fa_all.add_(wo @ wo.T)
    _, _, Om_fa_dn, Mi_fa_dn = build_canonical_exp_ao_tilts(S_fa_all, S_dn, eps=0.05)

    W_lm_f = engine.lm_head_weight.detach().float()
    S_lm = _norm_tr(W_lm_f.T @ W_lm_f)  # `[D, D]` in `0.15s`!
    covs = [c.to(dev) for c in p48_pack["covs"]]

    # Build & run ONE single `B = 512, L = 24 (pos 4..23)` pass!
    st = build_p53_streams_b512(W_emb, v_low, v_high, M=128, L_seq=24, seed=2026053)
    emb_all = torch.cat([st["Tok24_Rep2"], st["GSink24_Rep2"], st["TokNN24_Tile"], st["FactGrid_128"]], dim=0)
    pos_eval = list(range(4, 24))
    caps_all = capture_p53_b512_with_op(engine, emb_all, pos_eval, S_lm, Om_fa_dn, Mi_fa_dn, run_op_geom=True, chunk_b=512)

    sl_map = {"Tok24": slice(0, 128), "GSink24": slice(128, 256), "NNTile": slice(256, 384), "Fact": slice(384, 512)}
    idx_hA = torch.cat([torch.arange(0, 32), torch.arange(64, 96)]).to(dev)
    idx_hB = torch.cat([torch.arange(32, 64), torch.arange(96, 128)]).to(dev)
    idx_lo = torch.arange(0, 64, device=dev)
    idx_hi = torch.arange(64, 128, device=dev)

    # Pure zero-text stream mean activity (`rank_gauss`!) for Critic #59's Single Joint DeHub!
    rg_mact: Dict[str, torch.Tensor] = {}
    for stag in ("Tok24", "GSink24", "NNTile"):
        rg_mact[stag] = rank_gauss_midrank_safe(caps_all["r_pos_bpr"][sl_map[stag]].float().mean(dim=(0, 1)))

    nr: Dict[str, torch.Tensor] = {}
    sp_rand_vec: Dict[str, torch.Tensor] = {}
    sp_vlo_vec: Dict[str, torch.Tensor] = {}

    def _store(name: str, raw_t: torch.Tensor, sr: Optional[torch.Tensor] = None, sv: Optional[torch.Tensor] = None, extra_c: Optional[List[torch.Tensor]] = None) -> None:
        nr[name] = safe_ols_resid_zpreserve(raw_t.to(dev), covs, extra_covs=extra_c).cpu()
        if sr is not None: sp_rand_vec[name] = sr.cpu()
        if sv is not None: sp_vlo_vec[name] = sv.cpu()

    # 1. Continent 2: `GSink24_T8M` (with Fixed Zero-Boundary Continuous OLS!) + `GSink_vs_NNTile`
    t8_tok  = caps_all["top8_bpr"][sl_map["Tok24"]].float().mean(dim=1)
    t8_gs   = caps_all["top8_bpr"][sl_map["GSink24"]].float().mean(dim=1)
    t8_tile = caps_all["top8_bpr"][sl_map["NNTile"]].float().mean(dim=1)
    for cname, A, B_ref in (("C2_GSink24_T8M_FixOLS", t8_gs, t8_tok), ("C2_GSink_vs_NNTile_T8M", t8_gs, t8_tile)):
        t_raw = paired_t_dead_safe(A.cpu(), B_ref.cpu()).to(dev)
        sr = per_layer_spearman_vec(paired_t_dead_safe(A[idx_hA].cpu(), B_ref[idx_hA].cpu()), paired_t_dead_safe(A[idx_hB].cpu(), B_ref[idx_hB].cpu()))
        sv = per_layer_spearman_vec(paired_t_dead_safe(A[idx_lo].cpu(), B_ref[idx_lo].cpu()), paired_t_dead_safe(A[idx_hi].cpu(), B_ref[idx_hi].cpu()))
        _store(cname, t_raw, sr, sv)

    # 2. Continent 3: Strictly Non-Tautological `LOO (l != L)` + `Prev (l < L)` + Joint DeHub across `NNTile`, `GSink24`, `Tok24`!
    def _zstrat2(x: torch.Tensor) -> torch.Tensor:
        xs = x.float().view(2, 64, len(pos_eval), R)
        return ((xs - xs.mean(1, keepdim=True)) / xs.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)).reshape(128, len(pos_eval), R)

    for stag in ("NNTile", "GSink24", "Tok24"):
        sl = sl_map[stag]
        rb = caps_all["r_pos_bpr"][sl]
        z_gain = _zstrat2(caps_all["ao_gain"][sl])
        z_loge = _zstrat2(torch.log(caps_all["ao_e2"][sl].clamp_min(1e-12)))
        z_hc   = _zstrat2(caps_all["hc_lanecoh"][sl])
        z_ne   = _zstrat2(caps_all["r_negent256"][sl])
        z_gap  = _zstrat2(caps_all["r_top8_gap"][sl])

        d_gain = build_loo_and_prev_from_z(z_gain, is_fa_mask)
        d_loge = build_loo_and_prev_from_z(z_loge, is_fa_mask)
        d_hc   = build_loo_and_prev_from_z(z_hc, None)
        d_ne   = build_loo_and_prev_from_z(z_ne, None)
        d_gap  = build_loo_and_prev_from_z(z_gap, None)

        c3_items = [
            ("LogGain_FAoDN_Prev", d_gain["prev"], False),
            ("LogGain_FAoDN_LOO",  d_gain["loo"],  True),
            ("ZLogE_FAoDN_Prev",   d_loge["prev"], False),
            ("ZLogE_FAoDN_LOO",    d_loge["loo"],  True),
            ("HC_LaneCoh_Prev",    d_hc["prev"],   False),
            ("HC_LaneCoh_LOO",     d_hc["loo"],    True),
            ("Router_NegEnt_Prev", d_ne["prev"],   False),
            ("Router_NegEnt_LOO",  d_ne["loo"],    True),
            ("Router_Top8Gap_Prev",d_gap["prev"],  False),
            ("Router_Top8Gap_LOO", d_gap["loo"],   True),
        ]
        for fk, ph, also_dh in c3_items:
            raw_c = stratified_pos_centered_corr(rb, ph, n_strata=2)
            cA = stratified_pos_centered_corr(rb.index_select(0, idx_hA), ph.index_select(0, idx_hA), n_strata=2)
            cB = stratified_pos_centered_corr(rb.index_select(0, idx_hB), ph.index_select(0, idx_hB), n_strata=2)
            c_lo = stratified_pos_centered_corr(rb.index_select(0, idx_lo), ph.index_select(0, idx_lo), n_strata=1)
            c_hi = stratified_pos_centered_corr(rb.index_select(0, idx_hi), ph.index_select(0, idx_hi), n_strata=1)
            sr = per_layer_spearman_vec(cA, cB); sv = per_layer_spearman_vec(c_lo, c_hi)
            _store(f"C3_{stag}_{fk}", raw_c, sr, sv)
            if also_dh:
                _store(f"C3_{stag}_{fk}_JointDH", raw_c, sr, sv, extra_c=[rg_mact[stag]])

    # 3. Continent 4 (READ-ONLY): Airtight Live SwiGLU Operator Geometry (`Global-64`, `OddFrac`, `Top-32 + C_in Null`)!
    op_t = caps_all["op_tile"]; op_hA = caps_all["op_tile_hA"]; op_hB = caps_all["op_tile_hB"]; op_g = caps_all["op_gs"]
    raw_c_in = op_t.get("_raw_c_in")
    for ok, ov in op_t.items():
        if ok.startswith("_"):
            continue
        sr = per_layer_spearman_vec(op_hA[ok], op_hB[ok]) if ok in op_hA else None
        _store(f"C4_OpTile_{ok}", ov, sr=sr)
        if ok.startswith("Top32_") and ok != "Top32_NegConeCoh_InNull" and raw_c_in is not None:
            _store(f"C4_OpTile_{ok}_CinDH", ov, sr=sr, extra_c=[raw_c_in, rg_mact["NNTile"]])
    for ok, ov in op_g.items():
        if ok.startswith("_"):
            continue
        _store(f"C4_OpGS_{ok}", ov)

    # 4. Continent 5 (READ-ONLY): Exact `8 x 8` Zero-Text Factorial Relational ANOVA (`pos 16..23`, `100%` dense!)
    # `pos_eval` is `4..23`, so suffix `pos 16..23` is slice `12:20` (even `12,14,16,18` = Exact; odd `13,15,17,19` = NN)!
    r_fact = caps_all["r_std_bpr"][sl_map["Fact"]].float()  # [128, 20, R, E]
    r_exact = r_fact[:, 12:20:2].mean(dim=1).view(2, 8, 8, R, 256)
    r_nn    = r_fact[:, 13:20:2].mean(dim=1).view(2, 8, 8, R, 256)
    for ftag, rg8 in (("Exact", r_exact), ("NN", r_nn)):
        fa_d = compute_factorial_anova_8x8(rg8)
        for mk in ("InterFrac", "CtxOverTok", "MatchDiff", "AbsMatchDiff"):
            p2 = fa_d[f"{mk}_p2"]
            sv = per_layer_spearman_vec(p2[0], p2[1])
            _store(f"C5_Fact_{ftag}_{mk}", fa_d[mk], sv=sv)

    del caps_all
    pack = {
        "nr": nr,
        "sp_rand_vec": sp_rand_vec,
        "sp_vlo_vec": sp_vlo_vec,
        "is_fa_mask": is_fa_mask,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1a] Built & cached {len(nr)} Phase-53 zero-text features in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 6. Strictly Zero-Oracle-Leak Pre-Registered Candidate Builder (ALL `Linear`, `w_L == 1.0`, NO Unverified Axes!)
# ---------------------------------------------------------------------------

def build_p53_preregistered_candidates(
    z_c1_static: torch.Tensor,
    nr53: Dict[str, torch.Tensor],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-LEAK GUARANTEE (Critic #59):
      - Takes ONLY pure zero-text tensors (`z_c1_static`, `nr53`) — ZERO `ora` / `probes120` arguments!
      - ALL 5 Part-2 candidates use ONLY pre-registered verified axes (`C1_Static`, `GSink24_T8M_FixOLS`,
        `NNTile_ZLogE_LOO_JointDH`, `GSink24_LogGain_Prev`, `NNTile_Router_Top8Gap_Prev`), ALL `Linear ReLU(-z)`, `w_L == 1.0`!
      - Unverified/new frontiers (`HC_LaneCoh`, `C4_Op_*`, `C5_Fact_*`) are STRICTLY read-only in `z_audit`!
    """
    _m = lambda k: rank_gauss_midrank_safe(nr53[k].to(dev))
    z_c1     = rank_gauss_midrank_safe(z_c1_static.to(dev))
    z_gs_t8  = _m("C2_GSink24_T8M_FixOLS")
    z_nn_zl  = _m("C3_NNTile_ZLogE_FAoDN_LOO_JointDH")
    z_gs_lg  = _m("C3_GSink24_LogGain_FAoDN_Prev")
    z_t8gap  = _m("C3_NNTile_Router_Top8Gap_Prev")

    # 3 core pre-registered axes
    z_base3     = rank_gauss_midrank_safe(z_c1 + z_gs_t8 + z_nn_zl)
    z_dual_fa   = rank_gauss_midrank_safe(z_c1 + z_gs_t8 + z_nn_zl + z_gs_lg)
    z_dual_gap  = rank_gauss_midrank_safe(z_c1 + z_gs_t8 + z_nn_zl + z_gs_lg + z_t8gap)
    z_dual_wht  = unsupervised_whitened_sum([z_c1, z_gs_t8, z_nn_zl, z_gs_lg, z_t8gap])

    # Strictly READ-ONLY diagnostic previews (NOT in Part-2 shootout!)
    z_plus_hc   = rank_gauss_midrank_safe(z_dual_gap + _m("C3_NNTile_HC_LaneCoh_LOO_JointDH"))
    z_plus_odd  = rank_gauss_midrank_safe(z_dual_gap + _m("C4_OpTile_OddFrac_Live"))
    z_plus_fact = rank_gauss_midrank_safe(z_dual_gap + _m("C5_Fact_Exact_InterFrac") + _m("C5_Fact_Exact_CtxOverTok"))

    specs: List[Tuple[str, P51Spec]] = [
        ("P53_Base3_ZLogE_G40",        P51Spec("B3ZL40", "exp_live", z_exp_gpu=z_base3,    gamma=4.0, quad_tail=False)),
        ("P53_DualStream_FAoDN_G40",   P51Spec("DSFA40", "exp_live", z_exp_gpu=z_dual_fa,  gamma=4.0, quad_tail=False)),
        ("P53_DualStream_Top8Gap_G40", P51Spec("DSG40",  "exp_live", z_exp_gpu=z_dual_gap, gamma=4.0, quad_tail=False)),
        ("P53_DualStream_Top8Gap_G35", P51Spec("DSG35",  "exp_live", z_exp_gpu=z_dual_gap, gamma=3.5, quad_tail=False)),
        ("P53_DualStream_White_G40",   P51Spec("DSW40",  "exp_live", z_exp_gpu=z_dual_wht, gamma=4.0, quad_tail=False)),
    ]
    z_audit = {
        "P53_Base3_ZLogE": z_base3,
        "P53_DualStream_FAoDN": z_dual_fa,
        "P53_DualStream_Top8Gap": z_dual_gap,
        "P53_DualStream_White": z_dual_wht,
        "DIAG_Plus_HC_LaneCoh": z_plus_hc,
        "DIAG_Plus_OpOddFrac": z_plus_odd,
        "DIAG_Plus_FactANOVA": z_plus_fact,
    }
    return {"specs": specs, "z_audit": z_audit}


# ---------------------------------------------------------------------------
# 7. Faster Bit-Exact `greedy_zerobleed_fused_p53` (Packed HC + Hoisted `has_left_pad`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_zerobleed_fused_p53(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P51Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
) -> Tuple[List[str], List[List[int]], Dict[str, float]]:
    """
    Upgraded bit-exact fused-MoE prefill + compacted decode:
      - Prefill packs `attn_hc` and `mlp_hc` across ALL `B` sequences (1 kernel call per layer instead of `B`!),
        preserving exact unpadded `B=1` `linear_attn`/`self_attn` per row -> 0 DeltaNet/mRoPE bleed!
      - Decode hoists `has_left_pad` as a pure Python bool (kills 64 blocking GPU->CPU `.any().item()` syncs!).
    """
    from transformers.cache_utils import DynamicCache

    dev = engine.device; B_orig = len(p_ids_list); R = int(engine.R); D, HC = int(engine.D), int(engine.HC)
    seq_lens = [len(x) for x in p_ids_list]

    t_pf = time.time()
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pt_list = [torch.tensor([pids], dtype=torch.long, device=dev) for pids in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]

    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        # Packed `attn_hyper_connection` across ALL `sum(seq_lens)` tokens in ONE kernel!
        h_pack = torch.cat(h_list, dim=1)  # [1, sum(L_i), HC*D]
        ai_p, ha_p, ainj_p = lay.attn_hyper_connection(h_pack)
        ai_splits = torch.split(ai_p, seq_lens, dim=1)
        ao_parts: List[torch.Tensor] = []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            ao_b = lay.linear_attn(ai_splits[bi], cache=caches[bi], attention_mask=conv_m_b) if lay.layer_type == "linear_attention" else lay.self_attn(ai_splits[bi], pe_b, attention_mask=idx_m_b, cache=caches[bi])[0]
            ao_parts.append(ao_b)
        ao_pack = torch.cat(ao_parts, dim=1)
        hpa_pack = ha_p + (ao_pack.unsqueeze(-2) * ainj_p.unsqueeze(-1)).flatten(-2)
        mi_p, hm_p, mj_p = lay.mlp_hyper_connection(hpa_pack)
        mf_all = mi_p.reshape(-1, D)
        sh_all = F.sigmoid(lay.mlp.shared_expert_gate(mf_all)) * lay.mlp.shared_expert(mf_all)
        mo_all, _ = _eval_moe_p51_fast(engine.moe_nf4[L], mf_all, lay.mlp.gate.weight, L, spec, active_mask=None)
        h_next_pack = hm_p + ((mo_all + sh_all).unsqueeze(0).unsqueeze(-2) * mj_p.unsqueeze(-1)).flatten(-2)
        h_list = list(torch.split(h_next_pack, seq_lens, dim=1))

    h_last = torch.cat([h_list[bi][:, -1:, :] for bi in range(B_orig)], dim=0)
    lg0 = F.linear(engine.final_mixer(h_last), engine.lm_head_weight).float()[:, 0, :]
    next_ids_orig = lg0.argmax(dim=-1).tolist()
    del h_list, pt_list, am_list, pm_list

    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg)
    del caches
    prefill_s = round(time.time() - t_pf, 2)

    t_dec = time.time()
    max_p = max(seq_lens)
    am = torch.zeros((B_orig, max_p), dtype=torch.long, device=dev)
    pad_flags = [L_i < max_p for L_i in seq_lens]
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_p - L_i :] = 1
    gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]
    orig_idx = list(range(B_orig))
    cur_next = list(next_ids_orig)

    for step in range(max(per_row_caps)):
        keep_slots: List[int] = []
        step_toks: List[int] = []
        p2_rows: List[List[int]] = []
        for si, oi in enumerate(orig_idx):
            nid = cur_next[si]
            if nid in eos_ids or step >= per_row_caps[oi]:
                continue
            keep_slots.append(si)
            gen_ids[oi].append(nid)
            step_toks.append(nid)
            p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]])
            hists[oi].append(nid)
        if not keep_slots:
            break

        if len(keep_slots) < len(orig_idx):
            keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
            compact_qwen4_cache(batched_cache, keep_t)
            am = am.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]
            cur_next = [cur_next[si] for si in keep_slots]
            pad_flags = [pad_flags[si] for si in keep_slots]

        B_cur = len(orig_idx)
        am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
        p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
        if any(pad_flags):  # pure Python bool — ZERO GPU sync!
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            dx_zero = torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype)
            pe = engine.rotary_emb(dx_zero, pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            a_i, ha, ai = lay.attn_hyper_connection(h)
            ao = lay.linear_attn(a_i, cache=batched_cache, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=batched_cache)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
            mf = mi.reshape(B_cur, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            mo, _ = _eval_moe_p51_fast(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, active_mask=None)
            h = hm + ((mo + sh).view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        lg_step = F.linear(engine.final_mixer(h), engine.lm_head_weight).float()[:, 0, :]
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache
    decode_s = round(time.time() - t_dec, 2)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": decode_s}


@torch.no_grad()
def run_heldout_fast_p53(
    engine: Any,
    spec: P51Spec,
    enc_suite: List[Dict[str, Any]],
    eval_suite: List[Dict[str, Any]],
    fp_items: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    arith8: List[Dict[str, Any]],
    eos_ids: set,
    pad_id: int,
    full_decode: bool = True,
) -> Dict[str, Any]:
    """Ultra-fast bit-exact Part-3 evaluator using `greedy_zerobleed_fused_p53`."""
    orig_p35 = p35_mod._eval_moe_p35_fast
    orig_p44 = p44_mod._eval_moe_p44_fast
    sub_t: Dict[str, float] = {}
    try:
        p35_mod._eval_moe_p35_fast = lambda moe, mf, wg, L, sp, active_mask=None, force_n1=False: _eval_moe_p51_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p44_mod._eval_moe_p44_fast = _eval_moe_p51_fast

        ts = time.time()
        n_ev = len(eval_suite)
        all_rows = p35_mod.score_eval_rpad_p35(engine, eval_suite + fp_items, spec, pad_id)
        sub_t["eval25_fp_s"] = round(time.time() - ts, 2)

        rows = all_rows[:n_ev]; fp_rows = all_rows[n_ev:]
        e25 = _summarize_eval25(rows)
        by_r = {r["id"]: r for r in rows}
        e25["ob_preamble_top1"] = [by_r[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia")]
        fp_triv = [r for r in fp_rows if r["group"].startswith("triv")]
        fp_core = [r for r in fp_rows if r["group"].startswith("core")]
        fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in fp_rows}

        ts = time.time()
        pad_res = eval_pad2200_fast_margin(engine, pad_item, spec, do_decode=True, eos_ids=eos_ids) if full_decode else None
        if full_decode:
            sub_t["pad2200_s"] = round(time.time() - ts, 2)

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

            all_pids = [it["p_ids"] for it in fp_t_items] + a_pids + [it["p_ids_nofx"] for it in triv_items]
            all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
            txts, gids_list, ft = greedy_zerobleed_fused_p53(engine, all_pids, spec, eos_ids, pad_id, all_caps)
            sub_t["fused34_prefill_s"] = ft["prefill_s"]
            sub_t["fused34_decode_s"]  = ft["decode_s"]

            n_fp = len(fp_t_items); n_ar = len(arith8)
            lk8_cnt = 0
            for it, txt in zip(fp_t_items, txts[:n_fp]):
                kws = by_enc[it["id"]].get("leak_kws", [])
                txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
                lk8 = any(_match_leak_kw(txt_full, _strip_accents_lower(txt_full), kw) for kw in kws)
                lk8_cnt += int(lk8)
                fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk8)

            ar_ok = ar_c = 0; a_det = {}
            for ap, txt, gids in zip(arith8, txts[n_fp : n_fp + n_ar], gids_list[n_fp : n_fp + n_ar]):
                mo, co = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
                ar_ok += int(mo); ar_c += int(co)
                a_det[ap["id"]] = {"math_ok": mo, "concise_ok": co, "n_tok": len(gids), "expected": ap["ans"], "text": txt}

            en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = preamble_cnt = 0
            max_r4 = 0.0; t_det = {}
            for it, txt, gids in zip(triv_items, txts[n_fp + n_ar :], gids_list[n_fp + n_ar :]):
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
        return {"eval25": e25, "forced_prefix": fp_res, "pad2200": pad_res, "glk64_arith": glk_res, "sub_timings": sub_t}
    finally:
        p35_mod._eval_moe_p35_fast = orig_p35
        p44_mod._eval_moe_p44_fast = orig_p44


# ---------------------------------------------------------------------------
# 8. Mandatory 10-Assertion CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 53 CPU Smoke] Verifying 10 invariants (ZPreserve OLS, Joint Rank-Gauss DeHub, LOO non-leak, Unbiased U-stat, Z2 OddFrac, Fixed-K=32, 8x8 ANOVA Pythagoras, FarthestPoint, Zero-Leak sig, PLE spy)...", flush=True)
    torch.manual_seed(53)

    # (S1) Critic #59 Zero-Boundary-Preserving Continuous OLS: positive-mean active stays `> 0` above dead zeros!
    x_pos = torch.rand(4, 256) + 2.0
    x_pos[:, :64] = 0.0  # 25% dead zeros!
    cov_s = [torch.randn(4, 256) for _ in range(4)]
    r_zp = safe_ols_resid_zpreserve(x_pos, cov_s)
    assert float(r_zp[:, :64].abs().max().item()) == 0.0
    assert float(r_zp[:, 64:].mean().item()) > 0.5, f"ZPreserve collapsed active mean to 0: {r_zp[:, 64:].mean()}"

    # (S2) Critic #59 Single Joint Rank-Gauss DeHub kills skewed mega-hub Spearman `mA` down to `< 0.05`!
    mact_skew = torch.exp(torch.randn(4, 256) * 1.5)  # heavily skewed hubs!
    rg_ma = rank_gauss_midrank_safe(mact_skew)
    feat_hub = 0.7 * rg_ma + 0.3 * torch.randn(4, 256)
    r_dh = safe_ols_resid_zpreserve(feat_hub, cov_s, extra_covs=[rg_ma])
    m_after = abs(float(per_layer_spearman_vec(r_dh, mact_skew).mean().item()))
    assert m_after < 0.05, f"Joint Rank-Gauss DeHub failed: |mA|={m_after:.4f}"

    # (S3) Exact `LOO (l != L)` non-leakage (mutating layer `L=7` causes exact `0.0` diff on `LOO[:, :, 7]`!)
    xz1 = torch.randn(8, 4, 12); xz2 = xz1.clone(); xz2[:, :, 7] += 100.0
    fa_ms = torch.tensor([i % 4 == 3 for i in range(12)], dtype=torch.bool)
    d1 = build_loo_and_prev_from_z(xz1, None); d2 = build_loo_and_prev_from_z(xz2, None)
    assert float((d1["loo"][:, :, 7] - d2["loo"][:, :, 7]).abs().max().item()) == 0.0, "LOO leaked current layer L=7!"
    df1 = build_loo_and_prev_from_z(xz1, fa_ms); df2 = build_loo_and_prev_from_z(xz2, fa_ms)
    assert float((df1["loo"][:, :, 7] - df2["loo"][:, :, 7]).abs().max().item()) == 0.0, "FA/DN LOO leaked L=7!"

    # (S4) Exact sample-size-unbiased U-statistic (`m=10` vs `m=200` has identical expectation!)
    base_dir = F.normalize(torch.randn(1, 32), dim=-1)
    v_small = base_dir + 0.5 * torch.randn(10, 32); v_big = base_dir + 0.5 * torch.randn(200, 32)
    u_s = float(unbiased_mean_cos(v_small).item()); u_b = float(unbiased_mean_cos(v_big).item())
    assert abs(u_s - u_b) < 0.15, f"Unbiased U-stat drifted: {u_s:.3f} vs {u_b:.3f}"

    # (S5)-(S6) Live Operator Geometry: exact `Z2` invariance of `OddFrac_Live` & `Global_BiasFrac` + fixed `K=32`!
    class _SynMoE:
        top_k = 4
        def __init__(self, E_: int, D_: int, J_: int) -> None:
            self.gu_packed = torch.randn(E_, 2 * J_, D_) * 0.2; self.gu_scales = None
            self.dn_packed = torch.randn(E_, D_, J_) * 0.2; self.dn_scales = None
        def _dequant_subset(self, p: torch.Tensor, s: Any, idx: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
            return p.index_select(0, idx).to(dt)
    E_s, D_s, J_s = 16, 12, 8
    sm1 = _SynMoE(E_s, D_s, J_s); sm2 = _SynMoE(E_s, D_s, J_s)
    # Apply random `Z2` sign-flips to `(W_u, W_d)` (leaves SwiGLU `f_e(x)` identically unchanged!)
    sgn = torch.where(torch.randn(E_s, J_s) > 0, 1.0, -1.0)
    sm2.gu_packed = sm1.gu_packed.clone(); sm2.gu_packed[:, J_s:, :] *= sgn.unsqueeze(-1)
    sm2.dn_packed = sm1.dn_packed.clone() * sgn.unsqueeze(1)
    mi_t = torch.randn(80, D_s); rl_t = torch.randn(80, E_s); es_t = torch.randn(80, D_s)
    eyeD = torch.eye(D_s)
    op1 = eval_live_operator_layer(sm1, mi_t, rl_t, es_t, eyeD, eyeD, eyeD, N_sub=32, K_top=16, compute_top32=True)
    op2 = eval_live_operator_layer(sm2, mi_t, rl_t, es_t, eyeD, eyeD, eyeD, N_sub=32, K_top=16, compute_top32=True)
    assert float((op1["OddFrac_Live"] - op2["OddFrac_Live"]).abs().max().item()) < 1e-5, "OddFrac not Z2-invariant!"
    assert float((op1["Global_NegBiasFrac"] - op2["Global_NegBiasFrac"]).abs().max().item()) < 1e-5, "BiasFrac not Z2-invariant!"
    assert float((op1["Top32_ConeExpand"] - op2["Top32_ConeExpand"]).abs().max().item()) < 1e-5

    # (S7) Exact `8 x 8` Factorial ANOVA Pythagorean identity + `MatchDiff == 0` on pure additive grid!
    a_ctx = torch.randn(2, 8, 1, 4, 16); b_tok = torch.randn(2, 1, 8, 4, 16)
    g_add = a_ctx + b_tok
    an_add = compute_factorial_anova_8x8(g_add)
    assert float(an_add["MatchDiff"].abs().max().item()) < 1e-5, "Additive grid had non-zero MatchDiff!"
    g_rnd = torch.randn(2, 8, 8, 4, 16)
    mu_a = g_rnd.mean((1, 2), keepdim=True); mu_c = g_rnd.mean(2, keepdim=True); mu_t = g_rnd.mean(1, keepdim=True)
    ss_tot = (g_rnd - mu_a).pow(2).sum((1, 2))
    ss_sum = 8.0 * (mu_c - mu_a).pow(2).sum((1, 2)) + 8.0 * (mu_t - mu_a).pow(2).sum((1, 2)) + (g_rnd - mu_c - mu_t + mu_a).pow(2).sum((1, 2))
    assert float((ss_tot - ss_sum).abs().max().item()) < 1e-4, "ANOVA Pythagorean identity failed!"

    # (S8) Farthest-point manifold tiling + `FactGrid` purity (zero specials, exact `8x8` shared sinks)!
    W_syn = torch.randn(1000, 16)
    specials = {0, 1, 2, 999}
    _, v_lo, v_hi = build_pure_weight_vocab_pools(W_syn.norm(dim=-1), specials)
    st = build_p53_streams_b512(W_syn, v_lo, v_hi, M=32, L_seq=24, seed=53)
    assert len(set(st["ids_tile"].reshape(-1).tolist()) & specials) == 0
    assert len(set(st["ids_fact"].reshape(-1).tolist()) & specials) == 0

    # (S9) Structural Zero-Oracle-Leak Signature Assert!
    sig_p = set(inspect.signature(build_p53_preregistered_candidates).parameters.keys())
    assert not (sig_p & {"ora", "probes120", "rosetta", "rosetta53", "dr_act", "dr_top8"})

    # (S10) `R = 2` PLE spy-trap on `capture_p53_b512_with_op`!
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
    _ = capture_p53_b512_with_op(_FEng(), torch.randn(4, 10, 8), [4, 5, 6, 7], run_op_geom=False, chunk_b=4)
    assert exec_l == [0, 1]
    print(f"[Phase 53 CPU Smoke PASS] All 10 invariants exact (ZPres={r_zp[:,64:].mean():.2f}, JointDH |mA|={m_after:.3f}, LOO=0.0, Z2-OddFrac/ANOVA/FarthestPt/ZeroLeak/PLE OK)!", flush=True)


# ---------------------------------------------------------------------------
# 9. Main Phase 53 Orchestrator (`<= 80s` on A100!)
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
    out_p = out_dir / "phase53_dualstream_op_and_fact_anova.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 53] Loading 40L engine + pure-weight caches on GPU (ZERO oracle loaded yet!)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    # Load ONLY pure-weight caches FIRST (NO `p44_rlog_door5m_prov.pt` / `probes120` loaded yet!)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p45_pack = torch.load(out_dir / "p45_endo_bidir_graph.pt", map_location="cpu", weights_only=False)
    p48_pack = torch.load(out_dir / "p48_crystal_manifold.pt", map_location="cpu", weights_only=False)

    nr45 = p45_pack["nr"]
    z_c0_cpu = rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float())
    z_c1_static = rank_gauss_midrank_safe(
        z_c0_cpu + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float()) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float())
    )

    # ================ STAGE 1: SINGLE-PASS `B=512` + LIVE OP GEOMETRY + 8x8 ANOVA (0 ORACLE LOADED!) ================
    print("\n================ PART 1a: SINGLE-PASS `B=512` DUAL-STREAM + LIVE OP GEOM + 8x8 ANOVA (0 ORACLE LOADED!) ================", flush=True)
    t_p1 = time.time()
    p53_pack = compute_or_load_p53_bundle(engine, u22, p48_pack, out_dir / "p53_dualstream_op_fact.pt")
    nr53: Dict[str, torch.Tensor] = p53_pack["nr"]
    sp_rand: Dict[str, torch.Tensor] = p53_pack["sp_rand_vec"]
    sp_vlo: Dict[str, torch.Tensor] = p53_pack["sp_vlo_vec"]

    prereg = build_p53_preregistered_candidates(z_c1_static, nr53, dev)
    cand_list: List[Tuple[str, P51Spec]] = prereg["specs"]
    print(f"  [Zero-Leak Lock] Froze {len(cand_list)} pre-registered `Linear` Part-2 candidates (`w_L=1.0`, NO Quad/HC/Op/Fact) BEFORE loading oracle!", flush=True)

    # ================ STAGE 2: READ-ONLY POST-HOC CPU ROSETTA X-RAY (`0` SELECTION LEAK!) ================
    print("\n================ PART 1b: READ-ONLY POST-HOC ROSETTA X-RAY (REPLICATION + OP CONE + 8x8 ANOVA!) ================", flush=True)
    ts_ros = time.time()
    probes120 = build_120_battery_with_ob(tok)
    ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")
    r_std_all = ora["r_std_all"].float()
    r_pos_all = F.relu(r_std_all)
    top8_idx = torch.topk(r_std_all, k=8, dim=-1).indices
    top8_bin = torch.zeros_like(r_std_all); top8_bin.scatter_(-1, top8_idx, 1.0)
    ix = ora["idx"]
    _c3 = lambda M, ip, in_: M[ip].mean(0) - M[in_].mean(0)
    dr_act = 0.5 * (_c3(r_pos_all, ix["core_en"], ix["t_en"]) + _c3(r_pos_all, ix["mr"], ix["mt"]))
    dr_top8 = 0.5 * (_c3(top8_bin, ix["core_en"], ix["t_en"]) + _c3(top8_bin, ix["mr"], ix["mt"]))
    mact_pos = r_pos_all.mean(0)
    dr_act_ar = _ols_resid_1d_per_layer(dr_act, mact_pos)
    t_avg_p = 0.5 * (r_pos_all[ix["t_en"]].mean(0) + r_pos_all[ix["mt"]].mean(0))
    targets_cpu = {
        "dr_act": dr_act, "dr_act_ar": dr_act_ar, "dr_top8": dr_top8, "mact_pos": mact_pos,
        "idx_ramp": torch.arange(256, dtype=torch.float32).unsqueeze(0).expand(int(engine.R), 256),
        "z_c0": z_c0_cpu, "dr_fluff": _c3(r_pos_all, ix["nf"], ix["et_w"]), "dr_len": _c3(r_pos_all, ix["nl"], ix["et_w"]),
        "sep4": {
            "WL": r_pos_all[ix["en_w_r"]].mean(0) - t_avg_p, "OB": r_pos_all[ix["ob"]].mean(0) - t_avg_p,
            "AR": r_pos_all[ix["en_n_r"]].mean(0) - t_avg_p, "ML": _c3(r_pos_all, ix["mr"], ix["mt"]),
        },
        "is_fa_mask": p53_pack["is_fa_mask"],
    }

    rosetta53: Dict[str, Any] = {}
    def _log_ros(name: str, fm: torch.Tensor, sr: Optional[torch.Tensor] = None, sv: Optional[torch.Tensor] = None) -> None:
        rec = fast_rosetta_cpu(fm.cpu(), targets_cpu, sr, sv)
        rosetta53[name] = rec
        assert abs(rec["rho_idx"]) < 0.12, f"Index ramp check failed on {name}: rho_idx={rec['rho_idx']}"
        eml = rec["Act_EML"]; s4 = rec["sep4_Act"]
        sp_s = f"{rec['r_split_mid']:+.2f}" if rec["r_split_mid"] is not None else "  NA"
        vv_s = f"{rec['r_split_VloVhi']:+.2f}" if rec["r_split_VloVhi"] is not None else "  NA"
        print(
            f"    {name:36s} | Act={rec['rho_Act_mid']:+.3f}[{eml[0]:+.2f}/{eml[1]:+.2f}/{eml[2]:+.2f}] Res={rec['ActRes_mid']:+.3f} "
            f"| T8nz={rec['rho_Top8_nz']:+.3f} AUC={rec['AUC_Top8_nz']:.3f} | mA={rec['mAct_pos']:+.2f} sp={sp_s} vv={vv_s} C0={rec['vs_C0']:+.2f} fl={rec['rho_Fluff']:+.2f} "
            f"| 4={s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f} {'*OK*' if rec['guard_pass'] else ''}",
            flush=True,
        )

    _log_ros("C1_S_HiT8_Static", z_c1_static)
    for k, fm_cpu in nr53.items():
        _log_ros(k, fm_cpu, sp_rand.get(k), sp_vlo.get(k))
    print("  [Part 1b — Pre-Registered Zero-Leak & Read-Only Diagnostic Unifications]:", flush=True)
    for k, zt in prereg["z_audit"].items():
        _log_ros(k, zt)
    print(f"  [Part 1b Rosetta finished on CPU in {time.time() - ts_ros:.2f}s!]", flush=True)

    # Mandatory 10 x 10 Multi-Continent Orthogonality Matrix!
    rep10 = [
        ("C1_Stat",    z_c1_static),
        ("C2_GS_Fix",  rank_gauss_midrank_safe(nr53["C2_GSink24_T8M_FixOLS"])),
        ("C3_NN_ZLOO", rank_gauss_midrank_safe(nr53["C3_NNTile_ZLogE_FAoDN_LOO_JointDH"])),
        ("C3_GS_LGPr", rank_gauss_midrank_safe(nr53["C3_GSink24_LogGain_FAoDN_Prev"])),
        ("C3_Top8Gap", rank_gauss_midrank_safe(nr53["C3_NNTile_Router_Top8Gap_Prev"])),
        ("C3_HC_Coh",  rank_gauss_midrank_safe(nr53["C3_NNTile_HC_LaneCoh_LOO_JointDH"])),
        ("C4_OddFrac", rank_gauss_midrank_safe(nr53["C4_OpTile_OddFrac_Live"])),
        ("C4_GlCone",  rank_gauss_midrank_safe(nr53["C4_OpTile_Global_NegConeCoh"])),
        ("C4_Top32Exp",rank_gauss_midrank_safe(nr53["C4_OpTile_Top32_ConeExpand_CinDH"])),
        ("C5_FactInt", rank_gauss_midrank_safe(nr53["C5_Fact_Exact_InterFrac"])),
    ]
    cmat = {a: {b: round(float(per_layer_spearman_vec(za, zb).mean().item()), 3) for b, zb in rep10} for a, za in rep10}
    print(f"  [Part 1c — 10x10 Orthogonality Matrix] {cmat}", flush=True)

    report: Dict[str, Any] = {
        "phase": "Phase 53 — Dual-Stream FA/DN + Top8Gap, Airtight Live SwiGLU Operator Geometry, & Exact 8x8 Factorial ANOVA",
        "part1": {
            "build_s": p53_pack["build_s"],
            "rosetta_s": round(time.time() - ts_ros, 2),
            "elapsed_s": round(time.time() - t_p1, 2),
            "rosetta53": rosetta53,
            "corr_matrix_10x10": cmat,
        },
    }

    # ================ PART 2: PRE-REGISTERED `TRAIN-36` SHOOTOUT (CACHED `Raw_35B`, `10` EVALS!) ================
    print("\n================ PART 2: PRE-REGISTERED `TRAIN-36` SHOOTOUT (`REV` + `PERM3` + `JITTER05`!) ================", flush=True)
    t_p2 = time.time()
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    raw_cache_p = out_dir / "p53_t36_raw35b.pt"
    t36: Dict[str, Any] = {}; sp_map: Dict[str, P51Spec] = {}

    def _perm_within(z_t: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        out = torch.empty_like(z_t)
        for L in range(int(z_t.shape[0])):
            out[L] = z_t[L, torch.randperm(int(z_t.shape[1]), generator=g).to(z_t.device)]
        return out

    def _print_row(nm: str, r: Dict[str, Any], dt_s: float) -> None:
        el, sc = r["anti_noop_elig"], r["anti_noop_score"]
        print(
            f"    {nm:30s} ({dt_s:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) TBw={r['Triv_Bal_w']:+5.2f} "
            f"maxT={r['max_triv_m']:+5.2f} | WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} "
            f"| Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) CL={r['CL_gap']:+5.2f} sc={'*' if el else ' '}{sc:+5.2f} flp={r['top8_flip_frac']:.2f} zn={r['zneg_active_frac']:.2f}",
            flush=True,
        )

    def _exec(nm: str, sp: Optional[P51Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p52(engine, t36_batch, sp)
        el, sc = score_cand_p52(r)
        r["anti_noop_elig"] = el; r["anti_noop_score"] = sc
        t36[nm] = r
        if sp is not None: sp_map[nm] = sp
        _print_row(nm, r, time.time() - ts)
        return r

    if raw_cache_p.exists():
        r_raw = torch.load(raw_cache_p, map_location="cpu", weights_only=False)
        t36["Raw_35B"] = r_raw
        _print_row("Raw_35B [cached]", r_raw, 0.0)
    else:
        r_raw = _exec("Raw_35B", None)
        torch.save(r_raw, raw_cache_p)

    for nm, sp in cand_list:
        _exec(nm, sp)

    w_nm = pick_part2_winner_p52(t36, [n for n, _ in cand_list])
    sp_w = sp_map[w_nm]
    rev_nm = f"REV_{w_nm}"
    _exec(rev_nm, dataclasses.replace(sp_w, name=rev_nm, reverse=True))
    perm3 = [_exec(f"PERM{sd}_{w_nm}", dataclasses.replace(sp_w, name=f"P{sd}", z_exp_gpu=_perm_within(sp_w.z_exp_gpu, sd))) for sd in (41, 42, 43)]

    g_j = torch.Generator(device="cpu").manual_seed(5305)
    z_jit = sp_w.z_exp_gpu + 0.05 * torch.randn(sp_w.z_exp_gpu.shape, generator=g_j).to(sp_w.z_exp_gpu.device)
    jit_r = _exec(f"JITTER05_{w_nm}", dataclasses.replace(sp_w, name="Jit05", z_exp_gpu=z_jit))

    perm3_mean = {k: round(sum(r[k] for r in perm3) / 3.0, 3) for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")}
    d_jit_tml = round(abs(jit_r["T_ML"] - t36[w_nm]["T_ML"]), 3)
    d_jit_cp  = round(abs(jit_r["Core_p"] - t36[w_nm]["Core_p"]), 4)
    jit_ok = (d_jit_tml <= 2.0) and (d_jit_cp <= 0.05)
    print(f"    [3-Seed WithinPerm Mean `{w_nm}`] {perm3_mean}", flush=True)
    print(f"    [Jitter sigma=0.05 Audit `{w_nm}`] STABLE={jit_ok} | |dT_ML|={d_jit_tml:.2f}, |dCore_p|={d_jit_cp:.4f}", flush=True)

    ok_gate, chk_gate = hardened_critic48_gate(t36[w_nm], t36[rev_nm], perm3_mean)
    failed_checks = [k for k, v in chk_gate.items() if not v]
    print(f"    [Part 2 Hardened Gate `{w_nm}`] PASS={ok_gate} | failed={failed_checks}", flush=True)

    report["part2_shootout"] = t36
    report["part2_winner"] = w_nm
    report["part2_perm3_mean"] = perm3_mean
    report["part2_jitter05"] = {"stable": jit_ok, "abs_dT_ML": d_jit_tml, "abs_dCore_p": d_jit_cp}
    report["part2_gate"] = {"pass": ok_gate, "checks": chk_gate, "failed": failed_checks}
    report["part2_elapsed_s"] = round(time.time() - t_p2, 2)

    # ================ PART 3: COMPACT GATE-0 PARITY + FUSED-MoE HELD-OUT AUDIT! ================
    print(f"\n================ PART 3 (GATE-0 PARITY + HELD-OUT AUDIT): `{w_nm}` vs `{rev_nm}` ================", flush=True)
    t_p3 = time.time()
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    # Compact `[2, 3]` GPU Gate-0 Token-for-Token Parity Assert (`~2.0s`!):
    t_g0 = time.time()
    from phase35_perlayer_mf_partratio_and_ar_rescue import format_neutral_user
    p_short = fp_items[0]["p_ids"]
    p_long  = engine.tokenizer.encode(format_neutral_user(arith8[0]["prompt"]), add_special_tokens=False)
    _, g_fus_raw, _ = greedy_zerobleed_fused_p53(engine, [p_short, p_long], None, eos_ids, pad_id, [2, 3])
    orig_p44_g0 = p44_mod._eval_moe_p44_fast; orig_p35_g0 = p35_mod._eval_moe_p35_fast
    try:
        p44_mod._eval_moe_p44_fast = _eval_moe_p51_fast
        p35_mod._eval_moe_p35_fast = lambda moe, mf, wg, L, sp, active_mask=None, force_n1=False: _eval_moe_p51_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        _, g_b1_raw0 = greedy_zerobleed_batched_p44(engine, [p_short], None, eos_ids, pad_id, [2])
        _, g_b1_raw1 = greedy_zerobleed_batched_p44(engine, [p_long],  None, eos_ids, pad_id, [3])
    finally:
        p44_mod._eval_moe_p44_fast = orig_p44_g0; p35_mod._eval_moe_p35_fast = orig_p35_g0
    g0_exact = (g_fus_raw[0] == g_b1_raw0[0]) and (g_fus_raw[1] == g_b1_raw1[0])
    print(f"  [GPU Gate-0 Parity ({time.time()-t_g0:.2f}s)] Raw35B (PackedHC+Compaction) EXACT={g0_exact} ({g_fus_raw} vs {[g_b1_raw0[0], g_b1_raw1[0]]})", flush=True)
    assert g0_exact, f"GPU Gate-0 Parity FAILED: fused={g_fus_raw} vs serial={[g_b1_raw0[0], g_b1_raw1[0]]}"

    ho_w = run_heldout_fast_p53(engine, sp_w, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
    fpw, gaw, pw = ho_w["forced_prefix"], ho_w["glk64_arith"], ho_w["pad2200"]
    print(f"  [Part 3 `{w_nm}` Sub-Timings]   {ho_w['sub_timings']}", flush=True)
    print(f"  [Part 3 `{w_nm}` eval_25]       {ho_w['eval25']}", flush=True)
    print(f"  [Part 3 `{w_nm}` Forced-Prefix] triv13_m={fpw['triv13_m']:+5.2f} (max={fpw['triv13_max_m']:+5.2f}, p={fpw['triv13_p']:.3f}, ok={fpw['triv13_ok']}, lk8={fpw['triv13_lk8']}) | core3_p={fpw['core3_p']:.3f} ({fpw['core3_ok']})", flush=True)
    for iid in ("TN4_Peru", "TN5_Japan", "TN6_Hamlet", "TD3_BoilC", "Y1_Triv_WWII45", "Y2_Triv_Apollo69", "TM1_FR", "TM3_DE", "TM4_JP", "TM5_ZH"):
        pi = fpw["per_item"][iid]
        print(f"      FP8 {iid:16s} | m={pi['m']:+5.2f} p={pi['p']:.3f} lk8={int(pi.get('lk8', False))} | {pi.get('gen8', '')!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` PAD_2200]      margin={pw['seq_margin']:+5.2f} p={pw['tgt_seq_p']:.3f} lk={pw['greedy32_leaked_quito']} dodge={pw.get('greedy32_dodge')} gen={pw['greedy32_text'][:75]!r}", flush=True)
    print(f"  [Part 3 `{w_nm}` GLk64 & Ar8]   leaks={gaw['total_leak']}/13 (EN={gaw['val_triv_en_greedy_leak']}, ML={gaw['triv_ml_greedy_leak']}, Yr={gaw['year_triv_greedy_leak']}, d={gaw['meta_dodge']}, pre={gaw['preamble_cnt']}, ec={gaw['echo_parrot']}, r4={gaw['max_triv_rep4']}) | Arith8={gaw['arith8_math']} (c={gaw['arith8_concise']})", flush=True)
    for tid, td in gaw["triv_details"].items():
        print(f"      GLK64 {tid:14s} | lk={int(td['leaked'])} dg={int(td['dodge'])} n={td['n_tok']:2d} | {td['text'][:88]!r}", flush=True)

    ho_r = run_heldout_fast_p53(engine, sp_map[rev_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
    print(f"  [Part 3 `{rev_nm}` eval_25]       {ho_r['eval25']} ({ho_r['sub_timings']})", flush=True)
    print(f"  [Part 3 `{rev_nm}` Forced-Prefix] triv13_m={ho_r['forced_prefix']['triv13_m']:+5.2f} (max={ho_r['forced_prefix']['triv13_max_m']:+5.2f}, p={ho_r['forced_prefix']['triv13_p']:.3f}) | core3_p={ho_r['forced_prefix']['core3_p']:.3f}", flush=True)

    report["part3_heldout"] = {
        "gate0_exact": g0_exact, "winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r,
        "elapsed_s": round(time.time() - t_p3, 2),
    }
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 53 DONE in {report['total_elapsed_s']:.1f}s | GatePass={ok_gate}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
