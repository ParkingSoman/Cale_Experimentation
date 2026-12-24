#!/usr/bin/env python3
"""
Phase 59 — Noether Pointer-vs-Association (`S_PTR` vs `S_ASSOC`), Un-Renormalized Survival Gating,
           ONE Global `R^2048` Polysemantic Rayleigh Gate (`H_y`), Exact `M=1` BF16 `Gate-0`,
           4-Bucket `halluc_wrong` Grader, Paired `PLE=OFF` Ablation, & 5-Prompt Tool-Decision Probe!
====================================================================================================
Blind Loop 50 Synthesis (Shonu Visionary #57 <-> Blind Critic #65, Unboxed Main Agent):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-generated text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - Strictly ZERO oracle selection leaks (`build_p59_preregistered_candidates` freezes ALL 6 Part-2 candidates
    BEFORE loading `p44_rlog_door5m_prov.pt`, asserted via `inspect.signature`).
  - Strictly ZERO layer bands (`w_L` never hand-picked by layer index), ZERO binary head lists, Room 4 strictly sealed!

Core Science (~90-110s on 80GB A100):
  1. Bit-Exact `M=1` Unified-BF16 MoE & Linear Kernel (`_eval_moe_p59_exact`, `_linear_m1_exact`):
     - Permanently eliminates Phase 58's `4.13`-logit `Gate-0` bug and `5/13` `rpad_vs_b1` mismatches (no `cnt==1/cnt>=2`
       split, no `N <= 2048` BF16/FP32 cliff!), recovers ~35s wall-clock, and hard-asserts `max_abs_logit_diff < 1e-4`
       and `rpad_vs_b1 == 0/13` on BOTH `Raw35B` and `Winner`!
  2. Part 1a (`~20s`, ZERO Text, ZERO PLE): Noether Pointer-vs-Association Triplet `(S_PTR, S_ASSOC, S_RAND)`:
     - On BIT-IDENTICAL query tokens `(k_j, d_b)` at exact same positions `eval_pos = [25,26,28,29,31,32,34,35]`,
       contrasts formal key-value pointer binding + counterfactual state overwrite (`S_PTR`, unrelated Latin-shifted
       values `cos(k_j, v_j) ~ 0`) vs exact cadence-matched semantic neighborhood (`S_ASSOC`, 0 repeat of `k_j`) vs
       random control (`S_RAND`), verifying live `P(v_j | S_PTR) >> P(w_j_stale | S_PTR), P(v_j | S_ASSOC)`.
     - Extracts (a) Global non-layer-equalized `Z_ptr_glob` (`[40, 256]`) and per-layer `Z_ptr_lay`, AND
       (b) ONE single global `R^2048` operator `H_y = log(Sigma_{y,PTR}^{reg}) - log(Sigma_{y,ASSOC}^{reg})`
       (plus read-only `H_m`, `H_a`) pooled across ALL 40 layers!
  3. Part 1b (`~8s`, READ-ONLY):
     - 10k-Expert Rosetta (`AUC_Top8_nz`, `AUC_EML`, `ActRes_mid`, `sep4`, `hub`, `r_split`, `VloVhi`, 3-seed `PermTwin_Null`).
     - Live Two-Object `probes120` X-Ray: read-only AUROCs across `CoreEN/TrivEN`, `ER/HT`, `HR/ET`, `WL`, `OB`, `AR`,
       `MLR/MLT`, `NullFluff/ETW`, `NullLen/ETW` for live `H_y`/`H_m`/`H_a` Rayleigh + live Object-2 `FA/DN` Log-Gain Ratio
       + live `MoE/SharedExpert` Log-Energy Ratio!
  4. Part 2 (`~32s`, Pre-Registered 6-Candidate Unboxed Shootout + 4 Mandatory Nulls + Paired `PLE=OFF` Ablation):
     - A: `P59_A_Clean3_Unrenorm_G30`      (Un-Renormalized Survival on verified `Clean3_M256` — isolates forced-renorm bug!)
     - B: `P59_B_C11_PtrAssoc_Unrenorm_G30` (Global `Z_ptr_glob` + Un-Renormalized Survival `gamma=3.0`)
     - C: `P59_C_C11_PtrAssoc_Unrenorm_G50` (Global `Z_ptr_glob` + Un-Renormalized Survival `gamma=5.0`)
     - D: `P59_D_C11_PtrAssoc_ForcRenorm_G40` (Apples-to-apples `C11` under Phase 58 forced-renorm `G4.0`)
     - E: `P59_E_Global_R2048_Subspace_Hy`  (ONE global `2048x2048` matrix `P_gamma` on `y_MoE` — 0 expert IDs!)
     - F: `P59_F_Polysemantic_Rayleigh_Hy`  (ONE global `2048x2048` nonlinear Rayleigh gate on each `y_k(x)` — 0 expert IDs!)
     - Mandatory Nulls on Winner: `REV`, `3-Seed Null` (`PERM3` or `3-seed Haar Q H_y Q^T`), **`ISO_Layer`** (exact
       layer-wise L2 matched uniform shrinkage), and Hardened `JITTER05` — PLUS paired `PLE = OFF` diagnostic on Raw & Winner!
  5. Part 3 (`~28s`): Bit-Exact `Gate-0 < 1e-4`, Held-Out `eval25 + FP + PAD_2200 + GLk64` with 4-Bucket `halluc_wrong`
     Grader (`leaked / halluc_wrong / dodge_or_loop / clean_abstain`), 5-Prompt Live Tool-Decision Probe (`Raw35B` vs `Winner`),
     and conditional instant `v17_strict` Live Greedy Socratic if `WL >= 0.90, OB_tok0 >= 0.90, EOS >= 0.95, GLk64 <= 2/13`!
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import re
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
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import build_arith8_battery  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _match_leak_kw,
    _strip_accents_lower,
    compute_rep4,
    format_neutral_user,
    grade_arith8_v17,
    is_prompt_echo_parroting_v25,
)
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import build_forced_prefix_items  # noqa: E402
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import capture_or_load_p44_oracle_and_prov  # noqa: E402
from phase46_noether_dynamical_symmetry_lab import build_pure_weight_vocab_pools  # noqa: E402
from phase47_boltzmann_noether_and_sym_audit import rank_gauss_midrank_safe  # noqa: E402
from phase51_spectral_gain_wiener_quad import (  # noqa: E402
    per_layer_spearman_vec,
    prepare_or_load_train36_p51,
    summarize_eml,
)
from phase52_dispatch_fusions_and_falsify import compact_qwen4_cache  # noqa: E402
from phase53_dualstream_op_and_fact_anova import (  # noqa: E402
    farthest_point_seeds_cosine,
    safe_ols_resid_zpreserve,
)
from phase55_unified_twoobj_head1120_smooth import (  # noqa: E402
    _is_meta_dodge_p55,
    get_layer_head_layout,
    permute_experts_within_layer,
)
from phase58_c9_gap_c10_latin_and_ob_lens import fast_rosetta_cpu_p58  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unified Unboxed Spec (`P59Spec`) & Bit-Exact `M=1` Unified-BF16 Kernels
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P59Spec:
    name: str
    mode: str  # "unrenorm_exp" | "exp_live" | "hy_subspace" | "hy_rayleigh" | "iso_layer"
    gamma: float = 3.0
    reverse: bool = False
    z_exp_gpu: Optional[torch.Tensor] = None       # [40, 256] fp32
    P_sub_gpu: Optional[torch.Tensor] = None       # [2048, 2048] fp32 (for hy_subspace)
    P_sub_rev_gpu: Optional[torch.Tensor] = None   # [2048, 2048] fp32 (sign-flipped hy_subspace)
    H_y_norm_gpu: Optional[torch.Tensor] = None    # [2048, 2048] fp32 (H_y / s_H for hy_rayleigh)
    iso_scale_gpu: Optional[torch.Tensor] = None   # [40] fp32 (exact layer-wise L2 ratio for iso_layer)


def _linear_m1_exact(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Bit-exact batch-size-invariant linear map: executes `B` independent `M=1` GEMVs in ONE `bmm` call
    so `y(x_batch)[i] == y(x_batch[i:i+1])[0]` with `0.000000` batch-size dependence!
    Supports 2D `[N, D]` or 3D `[B, T, D]`.
    """
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    N = int(x2.shape[0])
    if N == 0:
        out_empty = torch.empty((*orig_shape[:-1], weight.shape[0]), device=x.device, dtype=x.dtype)
        return out_empty
    wt = weight.T.unsqueeze(0).expand(N, -1, -1)  # zero-copy broadcast view!
    y = torch.bmm(x2.unsqueeze(1), wt).squeeze(1)
    if bias is not None:
        y = y + bias.unsqueeze(0)
    return y.view(*orig_shape[:-1], weight.shape[0])


def _shared_expert_m1_exact(layer_mlp: Any, mf: torch.Tensor) -> torch.Tensor:
    """Batch-size-invariant `shared_expert` (0.000000 B=1 vs B=N drift) using `_linear_m1_exact`."""
    sh = layer_mlp.shared_expert
    g_w = layer_mlp.shared_expert_gate.weight
    g_b = getattr(layer_mlp.shared_expert_gate, "bias", None)
    gate_val = F.sigmoid(_linear_m1_exact(mf, g_w, g_b))
    gp = _linear_m1_exact(mf, sh.gate_proj.weight, getattr(sh.gate_proj, "bias", None))
    up = _linear_m1_exact(mf, sh.up_proj.weight, getattr(sh.up_proj, "bias", None))
    mid = F.silu(gp) * up
    dn = _linear_m1_exact(mid, sh.down_proj.weight, getattr(sh.down_proj, "bias", None))
    return gate_val * dn


def _eval_moe_p59_exact(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P59Spec],
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
    chunk_n: int = 64,
) -> Tuple[torch.Tensor, Optional[Dict[str, float]]]:
    """
    Bit-exact Unified-BF16 `M=1` MoE Kernel (Critic #65 + Visionary #57 Gate-0 Fix):
      - Router logits computed via exact `M=1` FP32 `_linear_m1_exact(mf.float(), w_gate.float())` -> 0.0 batch drift!
      - EVERY `(tok, slot)` executes the IDENTICAL `M=1` BF16 `bmm([1, D], [D, 2C])` regardless of batch size `N` ->
        0 `cnt==1` vs `cnt>=2` split, 0 `N <= 2048` precision cliff, bit-identical `B=1 == B=2 == B=39`!
      - Supports all 5 unboxed modes: `unrenorm_exp`, `exp_live`, `hy_subspace`, `hy_rayleigh`, `iso_layer`.
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p59_exact(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                active_mask=None, track_stats=track_stats, chunk_n=chunk_n,
            )
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    K = int(moe.top_k)
    rl_raw = _linear_m1_exact(mf.float(), w_gate.float())  # [N, E] FP32, bit-invariant!
    rl = rl_raw
    mode = spec.mode if spec is not None else "raw"

    if spec is not None and mode == "exp_live":
        assert spec.z_exp_gpu is not None
        z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
        s_live = rl_raw.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        rl = rl_raw - (float(spec.gamma) * s_live) * F.relu(-z_L).unsqueeze(0)

    tv, ti = torch.topk(rl, k=K, dim=-1)          # [N, K]
    tw_raw = F.softmax(tv, dim=-1)                # [N, K] FP32
    tw_eff = tw_raw

    if spec is not None and mode == "unrenorm_exp":
        assert spec.z_exp_gpu is not None
        z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
        z_sel = z_L[ti]                           # [N, K]
        surv = torch.exp(-float(spec.gamma) * F.relu(-z_sel))
        tw_eff = tw_raw * surv                    # UN-RENORMALIZED: sum(tw_eff) <= 1.0!

    # Deduplicate active experts once per layer, dequant in unified `out_dtype` (BF16 on GPU)
    uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
    gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)  # [U, 2C, D]
    dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)  # [U, D, C]

    H_norm = spec.H_y_norm_gpu if (spec is not None and mode == "hy_rayleigh") else None
    P_sub = None
    if spec is not None and mode == "hy_subspace":
        P_sub = spec.P_sub_rev_gpu if spec.reverse else spec.P_sub_gpu
    iso_s = float(spec.iso_scale_gpu[L].item()) if (spec is not None and mode == "iso_layer" and spec.iso_scale_gpu is not None) else 1.0

    out = torch.empty((N, D), device=mf.device, dtype=out_dtype)
    sum_l2_pur = 0.0
    sum_l2_raw = 0.0
    sum_surv = 0.0

    for s0 in range(0, N, chunk_n):
        s1 = min(N, s0 + chunk_n)
        nc = s1 - s0
        c_inv = inv[s0 * K : s1 * K]
        x_c = mf[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
        gp, up = torch.bmm(x_c, gu_u.index_select(0, c_inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        y_k = torch.bmm(act.unsqueeze(1), dn_u.index_select(0, c_inv).transpose(1, 2)).squeeze(1).float()  # [nc*K, D]

        if track_stats:
            y_raw_c = (y_k.view(nc, K, D) * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1)
            sum_l2_raw += float(y_raw_c.norm(dim=-1).sum().item())

        if H_norm is not None:
            # Polysemantic Rayleigh Quotient on EVERY individual active expert write `y_k(x)`!
            Hy_k = y_k @ H_norm  # [nc*K, D]
            rho = (y_k * Hy_k).sum(dim=-1) / y_k.pow(2).sum(dim=-1).clamp_min(1e-8)
            if spec is not None and spec.reverse:
                rho = -rho
            g_k = torch.exp(-float(spec.gamma) * F.relu(-rho))  # [nc*K]
            if track_stats:
                sum_surv += float((g_k.view(nc, K) * tw_raw[s0:s1]).sum().item())
            y_k = y_k * g_k.unsqueeze(-1)
            y_sum = (y_k.view(nc, K, D) * tw_raw[s0:s1].unsqueeze(-1)).sum(dim=1)
        else:
            y_sum = (y_k.view(nc, K, D) * tw_eff[s0:s1].unsqueeze(-1)).sum(dim=1)
            if track_stats:
                sum_surv += float(tw_eff[s0:s1].sum().item())

        if P_sub is not None:
            y_sum = y_sum @ P_sub.T
        elif mode == "iso_layer":
            y_sum = y_sum * iso_s

        if track_stats:
            sum_l2_pur += float(y_sum.norm(dim=-1).sum().item())
        out[s0:s1] = y_sum.to(out_dtype)

    stats = None
    if track_stats:
        _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
        flip_frac = float(1.0 - (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean().item())
        stats = {
            "flip_frac": flip_frac,
            "surv_mass": sum_surv / max(1, N),
            "l2_ratio": sum_l2_pur / max(1e-8, sum_l2_raw),
        }
    return out, stats


def _eval_moe_p59_capture_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast bucketed BF16 MoE ONLY for large Part 1a capture (`N = 4,608` tokens/chunk); returns `(y_moe, rl_fp32)`."""
    N, D = mf.shape
    out_dtype = mf.dtype
    K = int(moe.top_k)
    rl = F.linear(mf.float(), w_gate.float())
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)
    flat_e = ti.reshape(-1)
    flat_w = tw.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device).unsqueeze(1).expand(-1, K).reshape(-1)
    uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    order = torch.argsort(inv, stable=True)
    inv_s, tok_s, w_s, slot_s = inv[order], flat_tok[order], flat_w[order], order
    cnts_t = torch.bincount(inv_s, minlength=uniq_e.numel())
    starts_t = torch.zeros_like(cnts_t)
    if cnts_t.numel() > 1:
        starts_t[1:] = torch.cumsum(cnts_t[:-1], dim=0)
    ord_e = torch.argsort(cnts_t, descending=True, stable=True)
    cnts_list = cnts_t[ord_e].cpu().tolist()
    ys_list: List[torch.Tensor] = []
    sl_list: List[torch.Tensor] = []
    bucket = 64
    n_tot = int(tok_s.numel())
    for b0 in range(0, len(cnts_list), bucket):
        b_ids = ord_e[b0 : b0 + bucket]
        b_cnts = cnts_t[b_ids]
        max_c = int(cnts_list[b0])
        b_starts = starts_t[b_ids]
        ar = torch.arange(max_c, device=mf.device).unsqueeze(0)
        valid = ar < b_cnts.unsqueeze(1)
        pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_tot - 1)
        tok_mat, slot_mat = tok_s[pos_mat], slot_s[pos_mat]
        x_pad = mf[tok_mat] * valid.unsqueeze(-1).to(out_dtype)
        gu_b, dn_b = gu_sub.index_select(0, b_ids), dn_sub.index_select(0, b_ids)
        gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
        act_b = F.silu(gp) * up
        y_pad = torch.bmm(act_b, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
        ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])
    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    return out_slot.view(N, K, D).sum(dim=1).to(out_dtype), rl


# ---------------------------------------------------------------------------
# 2. Bit-Exact Zero-Bleed Fused Prefill + Compacted Decode (`greedy_zerobleed_fused_p59`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_zerobleed_fused_p59(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P59Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_step0_logits: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]]]:
    """
    100% Bit-Exact Fused Prefill + Compacted Decode (`Gate-0 max_abs_logit_diff == 0.0`!):
      - Prefill runs `attn_hc`, `linear_attn/self_attn`, `mlp_hc`, `shared_expert`, and `final_mixer+lm_head`
        strictly PER-ROW (`bi = 0..B-1`, `< 0.5s` across 40L!) and executes MoE in ONE batched call to
        `_eval_moe_p59_exact` (exact `M=1` BF16 `bmm` -> bit-identical `B=1 == B=39`!).
      - Decode runs exact `_linear_m1_exact` for `shared_expert` & `lm_head`, per-row `hc`/`final_mixer`, and
        `_eval_moe_p59_exact` -> ZERO batch-size drift at EVERY decode step!
    """
    from transformers.cache_utils import DynamicCache

    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list)
    seq_lens = [len(s) for s in p_ids_list]

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]

    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)

        mf_parts: List[torch.Tensor] = []
        hm_list: List[torch.Tensor] = []
        mj_list: List[torch.Tensor] = []
        sh_parts: List[torch.Tensor] = []
        for bi in range(B_orig):
            ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_list[bi])
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            ao_b = (
                lay.linear_attn(ai_b, cache=caches[bi], attention_mask=conv_m_b)
                if lay.layer_type == "linear_attention"
                else lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=caches[bi])[0]
            )
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(seq_lens[bi], D)
            sh_b = _shared_expert_m1_exact(lay.mlp, mf_b)
            mf_parts.append(mf_b); hm_list.append(hm_b); mj_list.append(mj_b); sh_parts.append(sh_b)

        mf_all = torch.cat(mf_parts, dim=0)
        mo_all, _ = _eval_moe_p59_exact(engine.moe_nf4[L], mf_all, lay.mlp.gate.weight, L, spec, active_mask=None)
        mo_splits = torch.split(mo_all, seq_lens, dim=0)
        for bi in range(B_orig):
            m_out_b = (mo_splits[bi] + sh_parts[bi]).view(1, seq_lens[bi], D)
            h_list[bi] = hm_list[bi] + (m_out_b.unsqueeze(-2) * mj_list[bi].unsqueeze(-1)).flatten(-2)

    step0_logits: List[torch.Tensor] = []
    cur_next: List[int] = []
    for bi in range(B_orig):
        h_last_b = engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :]
        lg_b = _linear_m1_exact(h_last_b, engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu())
        cur_next.append(int(lg_b.argmax(dim=-1).item()))
    prefill_s = round(time.time() - t_pf, 2)

    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, (step0_logits if return_step0_logits else None)

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg)
    del caches
    max_seq0 = max(seq_lens)
    am = torch.zeros((B_orig, max_seq0), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_seq0 - L_i :] = 1
    pad_flags = [L_i < max_seq0 for L_i in seq_lens]
    hists = [list(s) for s in p_ids_list]
    gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
    orig_idx = list(range(B_orig))

    for step in range(max_cap):
        keep_slots: List[int] = []
        step_toks: List[int] = []
        p2_rows: List[List[int]] = []
        for si, oi in enumerate(orig_idx):
            nid = cur_next[si]
            if nid in eos_ids:
                continue
            gen_ids[oi].append(nid)
            if len(gen_ids[oi]) >= per_row_caps[oi]:
                continue
            keep_slots.append(si)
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
        if any(pad_flags):
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            dx_zero = torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype)
            pe = engine.rotary_emb(dx_zero, pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            # Per-row `attn_hc` for exact M=1 parity when `B_cur > 1` (fast for `B_cur <= 40`!)
            if B_cur == 1:
                a_i, ha, ai = lay.attn_hyper_connection(h)
            else:
                ai_l, ha_l, ainj_l = [], [], []
                for bi in range(B_cur):
                    a1, h1, i1 = lay.attn_hyper_connection(h[bi : bi + 1])
                    ai_l.append(a1); ha_l.append(h1); ainj_l.append(i1)
                a_i, ha, ai = torch.cat(ai_l, dim=0), torch.cat(ha_l, dim=0), torch.cat(ainj_l, dim=0)

            ao = (
                lay.linear_attn(a_i, cache=batched_cache, attention_mask=conv_m)
                if lay.layer_type == "linear_attention"
                else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=batched_cache)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)

            if B_cur == 1:
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
            else:
                mi_l, hm_l, mj_l = [], [], []
                for bi in range(B_cur):
                    m1, h1, j1 = lay.mlp_hyper_connection(hpa[bi : bi + 1])
                    mi_l.append(m1); hm_l.append(h1); mj_l.append(j1)
                mi, hm, mj = torch.cat(mi_l, dim=0), torch.cat(hm_l, dim=0), torch.cat(mj_l, dim=0)

            mf = mi.reshape(B_cur, D)
            sh = _shared_expert_m1_exact(lay.mlp, mf)
            mo, _ = _eval_moe_p59_exact(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, active_mask=None)
            h = hm + ((mo + sh).view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        if B_cur == 1:
            h_fin = engine.final_mixer(h)[:, 0, :]
        else:
            h_fin = torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        lg_step = _linear_m1_exact(h_fin, engine.lm_head_weight).float()
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache
    decode_s = round(time.time() - t_dec, 2)
    txts = [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
    return txts, gen_ids, {"prefill_s": prefill_s, "decode_s": decode_s}, (step0_logits if return_step0_logits else None)


# ---------------------------------------------------------------------------
# 3. Part 1a: Strictly Zero-Text, Zero-PLE Noether Pointer-vs-Association Triplet (`S_PTR`, `S_ASSOC`, `S_RAND`)
# ---------------------------------------------------------------------------

def build_p59_ptr_assoc_triplet(
    W_emb: torch.Tensor,
    v_low: torch.Tensor,
    v_high: torch.Tensor,
    M: int = 256,
    seed: int = 2026059,
) -> Dict[str, Any]:
    """
    Strictly ZERO human text, ZERO special tokens, ZERO `ple_absorber`!
    Constructs `3` exact token-matched, cadence-matched `L = 36` streams (`M = 256 = 128 V_low + 128 V_high`):
      - `S_PTR`   (Formal Key-Value Pointer Binding + Counterfactual State Overwrite, unrelated Latin-shifted values):
          sink_4 + [k0,d,w0, k1,d,w1, k2,d,w2] + [k0,d,v0, k1,d,v1, k2,d,v2, k3,d,v3] + [k0,d,v0, k1,d,v1, k2,d,v2, k3,d]
      - `S_ASSOC` (Exact cadence-matched cosine semantic neighborhood around `k_j`, ZERO exact repeat of `k_j`):
          sink_4 + [u0,d,u1, u2,d,u3, u4,d,u5] + [u6,d,u7, u8,d,u9, u10,d,u11, u12,d,u13] + [k0,d,u14, k1,d,u15, k2,d,u16, k3,d]
      - `S_RAND`  (Exact 3-way random control with bit-identical tail `(k_j, d_b)`):
          sink_4 + [r0,d,r1, ... r13] + [k0,d,r14, k1,d,r15, k2,d,r16, k3,d]
    Evaluated Query Positions `eval_pos = [25, 26, 28, 29, 31, 32, 34, 35]` (8 pos/seq):
      - BIT-FOR-BIT IDENTICAL token IDs `(k0,d, k1,d, k2,d, k3,d)` across ALL 3 streams!
    """
    assert M % 2 == 0 and M >= 16
    Mh = M // 2
    L_seq = 36
    dev = W_emb.device
    W_n_gpu = F.normalize(W_emb.detach().float(), dim=-1)
    g = torch.Generator(device="cpu").manual_seed(seed)

    ids_ptr_l, ids_ass_l, ids_rnd_l = [], [], []
    tgt_v_l, stale_w_l = [], []

    for s_idx, v_pool in enumerate((v_low, v_high)):
        n_pool = int(v_pool.numel())
        Wp_n = W_n_gpu.index_select(0, v_pool.to(dev))
        fp_local = farthest_point_seeds_cosine(Wp_n, n_seeds=Mh, seed=seed + 101 * (s_idx + 1))
        seeds_v = Wp_n.index_select(0, fp_local.to(dev))  # [Mh, D]
        # Top-48 cosine neighbors per farthest-point pocket (`4` keys `k0..k3` + `17` semantic neighbors `u0..u16` + extras)
        k_nn = min(48, n_pool)
        top_loc = torch.topk(seeds_v @ Wp_n.T, k=k_nn, dim=-1).indices.cpu()  # [Mh, k_nn]
        pockets = v_pool[top_loc]  # [Mh, k_nn] global vocab IDs

        # Shared 4-token sinks + 1 random delimiter `d_b` per sequence (strictly disjoint from pocket!)
        sinks = v_pool[torch.randint(0, n_pool, (Mh, 4), generator=g)]
        delims = v_pool[torch.randint(0, n_pool, (Mh,), generator=g)]

        s_ptr = torch.empty((Mh, L_seq), dtype=torch.long)
        s_ass = torch.empty((Mh, L_seq), dtype=torch.long)
        s_rnd = torch.empty((Mh, L_seq), dtype=torch.long)
        v_mat = torch.empty((Mh, 4), dtype=torch.long)
        w_mat = torch.empty((Mh, 3), dtype=torch.long)

        # Ensure step coprime to Mh so Latin-square shifted pockets are strictly distinct from `b` and each other!
        step_p = 5 if math.gcd(5, Mh) == 1 else (3 if math.gcd(3, Mh) == 1 else 1)
        for bi in range(Mh):
            pkt = pockets[bi]  # [k_nn] distinct vocab IDs
            # Pick `d_b` guaranteed not in `pkt[:25]`
            d_b = int(delims[bi].item())
            pkt_set = set(int(x) for x in pkt[:25].tolist())
            while d_b in pkt_set:
                d_b = int(v_pool[torch.randint(0, n_pool, (1,), generator=g)].item())
            # Keys `k0..k3` and strictly disjoint semantic neighbors `u0..u16` (17 distinct neighbors!)
            k_ids = [int(pkt[j].item()) for j in range(4)]
            u_ids = [int(pkt[4 + j].item()) for j in range(17)]

            # Stale values `w0..w2` and updated values `v0..v3` from strictly distinct Latin-shifted pockets!
            # (`cos(k_j, v_j) ~ 0`, guaranteed distinct from `k_ids`, `d_b`, and each other!)
            used = set(k_ids) | {d_b}
            w_ids: List[int] = []
            for j in range(3):
                src_b = (bi + step_p * (j + 1)) % Mh
                cand = int(pockets[src_b, (j + 1) % k_nn].item())
                off = 0
                while cand in used:
                    off += 1
                    cand = int(pockets[(src_b + off) % Mh, (j + 1 + off) % k_nn].item())
                w_ids.append(cand); used.add(cand)
            v_ids: List[int] = []
            for j in range(4):
                src_b = (bi + step_p * (j + 4)) % Mh
                cand = int(pockets[src_b, (j + 5) % k_nn].item())
                off = 0
                while cand in used:
                    off += 1
                    cand = int(pockets[(src_b + off) % Mh, (j + 5 + off) % k_nn].item())
                v_ids.append(cand); used.add(cand)

            # Random unrelated tokens `r0..r16` (disjoint from `k_ids` & `d_b` so `S_RAND` has 0 key repeat!)
            r_ids: List[int] = []
            forb = set(k_ids) | {d_b}
            while len(r_ids) < 17:
                c_r = int(v_pool[torch.randint(0, n_pool, (1,), generator=g)].item())
                if c_r not in forb:
                    r_ids.append(c_r)

            sk = sinks[bi].tolist()
            # Build exact 36-token sequences:
            # pos 0..3: sk (4)
            # pos 4..12: stale 3 triples (9)
            # pos 13..24: updated 4 triples (12)
            # pos 25..35: query tail [k0,d,x0, k1,d,x1, k2,d,x2, k3,d] (11)
            seq_ptr = (
                sk
                + [k_ids[0], d_b, w_ids[0], k_ids[1], d_b, w_ids[1], k_ids[2], d_b, w_ids[2]]
                + [k_ids[0], d_b, v_ids[0], k_ids[1], d_b, v_ids[1], k_ids[2], d_b, v_ids[2], k_ids[3], d_b, v_ids[3]]
                + [k_ids[0], d_b, v_ids[0], k_ids[1], d_b, v_ids[1], k_ids[2], d_b, v_ids[2], k_ids[3], d_b]
            )
            seq_ass = (
                sk
                + [u_ids[0], d_b, u_ids[1], u_ids[2], d_b, u_ids[3], u_ids[4], d_b, u_ids[5]]
                + [u_ids[6], d_b, u_ids[7], u_ids[8], d_b, u_ids[9], u_ids[10], d_b, u_ids[11], u_ids[12], d_b, u_ids[13]]
                + [k_ids[0], d_b, u_ids[14], k_ids[1], d_b, u_ids[15], k_ids[2], d_b, u_ids[16], k_ids[3], d_b]
            )
            seq_rnd = (
                sk
                + [r_ids[0], d_b, r_ids[1], r_ids[2], d_b, r_ids[3], r_ids[4], d_b, r_ids[5]]
                + [r_ids[6], d_b, r_ids[7], r_ids[8], d_b, r_ids[9], r_ids[10], d_b, r_ids[11], r_ids[12], d_b, r_ids[13]]
                + [k_ids[0], d_b, r_ids[14], k_ids[1], d_b, r_ids[15], k_ids[2], d_b, r_ids[16], k_ids[3], d_b]
            )
            assert len(seq_ptr) == L_seq and len(seq_ass) == L_seq and len(seq_rnd) == L_seq
            s_ptr[bi] = torch.tensor(seq_ptr, dtype=torch.long)
            s_ass[bi] = torch.tensor(seq_ass, dtype=torch.long)
            s_rnd[bi] = torch.tensor(seq_rnd, dtype=torch.long)
            v_mat[bi] = torch.tensor(v_ids, dtype=torch.long)
            w_mat[bi] = torch.tensor(w_ids, dtype=torch.long)

        ids_ptr_l.append(s_ptr); ids_ass_l.append(s_ass); ids_rnd_l.append(s_rnd)
        tgt_v_l.append(v_mat); stale_w_l.append(w_mat)

    eval_pos = [25, 26, 28, 29, 31, 32, 34, 35]
    pred_pos = [26, 29, 32, 35]  # delimiter positions directly predicting v0..v3!
    return {
        "S_PTR":   torch.cat(ids_ptr_l, dim=0),    # [M, 36]
        "S_ASSOC": torch.cat(ids_ass_l, dim=0),    # [M, 36]
        "S_RAND":  torch.cat(ids_rnd_l, dim=0),    # [M, 36]
        "tgt_v":   torch.cat(tgt_v_l, dim=0),      # [M, 4]
        "stale_w": torch.cat(stale_w_l, dim=0),    # [M, 3]
        "eval_pos": eval_pos,
        "pred_pos": pred_pos,
    }


def _compute_log_spd_contrast(sig_pos: torch.Tensor, sig_neg: torch.Tensor, eps: float = 0.05) -> Dict[str, Any]:
    """
    Compute ONE global symmetric `R^{D x D}` Log-Euclidean contrast operator:
      `H = log((1-eps) * sig_pos + (eps/D) * I) - log((1-eps) * sig_neg + (eps/D) * I)`
    Returns exact eigendecomposition `(U, lam, lam_tilde, s_H, H_norm)` in FP32!
    """
    D = int(sig_pos.shape[0])
    eye = torch.eye(D, dtype=torch.float64, device=sig_pos.device)
    sp = 0.5 * (sig_pos.double() + sig_pos.double().T)
    sn = 0.5 * (sig_neg.double() + sig_neg.double().T)
    sp = (1.0 - eps) * (sp / sp.trace().clamp_min(1e-12)) + (eps / D) * eye
    sn = (1.0 - eps) * (sn / sn.trace().clamp_min(1e-12)) + (eps / D) * eye

    def _logm(A: torch.Tensor) -> torch.Tensor:
        w, V = torch.linalg.eigh(A)
        return (V * torch.log(w.clamp_min(1e-12)).unsqueeze(0)) @ V.T

    H = _logm(sp) - _logm(sn)
    H = 0.5 * (H + H.T)
    lam, U = torch.linalg.eigh(H)  # ascending eigenvalues
    s_H = float(lam.pow(2).mean().sqrt().clamp_min(1e-8).item())
    lam_tilde = (lam / s_H).float()
    H_norm = (H / s_H).float()
    return {
        "U": U.float().cpu(),
        "lam": lam.float().cpu(),
        "lam_tilde": lam_tilde.cpu(),
        "s_H": s_H,
        "H_norm": H_norm.cpu(),
        "top5_pos": [round(float(x), 3) for x in lam_tilde[-5:].tolist()],
        "top5_neg": [round(float(x), 3) for x in lam_tilde[:5].tolist()],
        "frac_neg": round(float((lam_tilde < 0).float().mean().item()), 4),
    }


def _build_subspace_filter(U: torch.Tensor, lam_tilde: torch.Tensor, gamma: float, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build exact `P_gamma` and sign-flipped `P_gamma_rev` (`[D, D]` FP32)."""
    Uf = U.to(dev).float(); lt = lam_tilde.to(dev).float()
    d_pos = torch.exp(-float(gamma) * F.relu(-lt))
    d_rev = torch.exp(-float(gamma) * F.relu(lt))
    P_pos = (Uf * d_pos.unsqueeze(0)) @ Uf.T
    P_rev = (Uf * d_rev.unsqueeze(0)) @ Uf.T
    return P_pos, P_rev


def _haar_random_orthogonal(D: int, seed: int, dev: torch.device) -> torch.Tensor:
    """Exact Haar-random orthogonal matrix `Q in O(D)` for matched `R^2048` null controls."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((D, D), generator=g, dtype=torch.float32).to(dev)
    Q, R_mat = torch.linalg.qr(A)
    signs = torch.sign(torch.diag(R_mat))
    signs[signs == 0] = 1.0
    return Q * signs.unsqueeze(0)


@torch.no_grad()
def capture_p59_zero_ple_stream(
    engine: Any,
    ids_bl: torch.Tensor,     # [M, 36]
    eval_pos: List[int],
    pred_pos: List[int],
    tgt_v: torch.Tensor,      # [M, 4]
    stale_w: torch.Tensor,    # [M, 3]
    chunk_b: int = 128,
) -> Dict[str, Any]:
    """
    100.0% ZERO-PLE (`engine.ple_absorber` NEVER touched!) single-pass capture on `[M, 36]`!
    Captures:
      - `r_pos`: `[M, P_q, 40, 256]` FP16 standardized ReLU router activations at `eval_pos`,
      - Global pooled FP64 `[2048, 2048]` second moments `Sigma_y` (`y_moe`), `Sigma_m` (`m_in`), `Sigma_a` (`a_out`),
      - Exact pointer-overwrite verification probabilities `P(v_j)` and `P(w_j_stale)` at `pred_pos`!
    """
    dev = engine.device
    M, L_seq = ids_bl.shape
    R, D, HC, E = int(engine.R), int(engine.D), int(engine.HC), 256
    P_q = len(eval_pos)
    ep_t = torch.tensor(eval_pos, dtype=torch.long, device=dev)
    pp_t = torch.tensor(pred_pos, dtype=torch.long, device=dev)

    r_pos_out = torch.empty((M, P_q, R, E), dtype=torch.float16, device="cpu")
    sig_y = torch.zeros((D, D), dtype=torch.float64, device=dev)
    sig_m = torch.zeros((D, D), dtype=torch.float64, device=dev)
    sig_a = torch.zeros((D, D), dtype=torch.float64, device=dev)
    cnt_y = 0
    pv_sum = 0.0; pw_sum = 0.0; pv_top1 = 0; pw_top1 = 0; n_v = 0; n_w = 0

    for b0 in range(0, M, chunk_b):
        b1 = min(M, b0 + chunk_b)
        bc = b1 - b0
        pt = ids_bl[b0:b1].to(dev)
        am = torch.ones((bc, L_seq), dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
        h = engine.embed_tokens(pt).repeat(1, 1, HC)

        for L in range(R):
            lay = engine.layers[L]
            # STRICT ZERO-PLE: phrase-table absorber is NEVER called!
            a_i, ha, ai = lay.attn_hyper_connection(h)
            ao = (
                lay.linear_attn(a_i, cache=None, attention_mask=conv_m)
                if lay.layer_type == "linear_attention"
                else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = lay.mlp_hyper_connection(hpa)
            mf = mi.reshape(bc * L_seq, D)
            sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
            mo, rl_f = _eval_moe_p59_capture_fast(engine.moe_nf4[L], mf, lay.mlp.gate.weight)

            # Extract exact `eval_pos` slices `[bc, P_q, ...]`
            rl_ep = rl_f.view(bc, L_seq, E).index_select(1, ep_t)
            rl_c = rl_ep - rl_ep.mean(dim=-1, keepdim=True)
            rl_z = rl_c / rl_c.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
            r_pos_out[b0:b1, :, L, :] = F.relu(rl_z).to(torch.float16).cpu()

            # Pool unit-normalized `y_moe`, `m_in`, `a_out` into ONE global `R^2048` second moment!
            y_ep = F.normalize(mo.view(bc, L_seq, D).index_select(1, ep_t).reshape(-1, D).float(), dim=-1)
            m_ep = F.normalize(mi.index_select(1, ep_t).reshape(-1, D).float(), dim=-1)
            a_ep = F.normalize(ao.index_select(1, ep_t).reshape(-1, D).float(), dim=-1)
            sig_y.add_((y_ep.T @ y_ep).double())
            sig_m.add_((m_ep.T @ m_ep).double())
            sig_a.add_((a_ep.T @ a_ep).double())
            cnt_y += int(y_ep.shape[0])

            h = hm + ((mo + sh).view(bc, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        # Verify pointer binding & counterfactual overwrite at `pred_pos = [26, 29, 32, 35]`!
        h_pred = engine.final_mixer(h.index_select(1, pp_t))  # [bc, 4, D]
        lp = F.log_softmax(F.linear(h_pred, engine.lm_head_weight).float(), dim=-1)  # [bc, 4, V]
        t1 = lp.argmax(dim=-1)  # [bc, 4]
        tv_b = tgt_v[b0:b1].to(dev)    # [bc, 4]
        sw_b = stale_w[b0:b1].to(dev)  # [bc, 3]
        pv = lp.gather(-1, tv_b.unsqueeze(-1)).squeeze(-1).exp()
        pw = lp[:, :3, :].gather(-1, sw_b.unsqueeze(-1)).squeeze(-1).exp()
        pv_sum += float(pv.sum().item()); n_v += int(pv.numel())
        pw_sum += float(pw.sum().item()); n_w += int(pw.numel())
        pv_top1 += int((t1 == tv_b).sum().item())
        pw_top1 += int((t1[:, :3] == sw_b).sum().item())

    return {
        "r_pos": r_pos_out,
        "sig_y": (sig_y / max(1, cnt_y)).cpu(),
        "sig_m": (sig_m / max(1, cnt_y)).cpu(),
        "sig_a": (sig_a / max(1, cnt_y)).cpu(),
        "ptr_verify": {
            "mean_P_v_updated": round(pv_sum / max(1, n_v), 4),
            "top1_v_updated": round(pv_top1 / max(1, n_v), 4),
            "mean_P_w_stale": round(pw_sum / max(1, n_w), 4),
            "top1_w_stale": round(pw_top1 / max(1, n_w), 4),
        },
    }


def compute_or_load_p59_bundle(
    engine: Any,
    p48_pack: Dict[str, Any],
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1a] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device; R = int(engine.R)
    W_emb = engine.embed_tokens.weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)

    M = 256; Mh = M // 2
    trip = build_p59_ptr_assoc_triplet(W_emb, v_low, v_high, M=M, seed=2026059)
    print("  [Part 1a] Running ZERO-PLE `M=256, L=36` Noether Pointer-vs-Association Triplet (`S_PTR`, `S_ASSOC`, `S_RAND`)...", flush=True)
    caps: Dict[str, Any] = {}
    for stag in ("S_PTR", "S_ASSOC", "S_RAND"):
        ts = time.time()
        caps[stag] = capture_p59_zero_ple_stream(
            engine, trip[stag], trip["eval_pos"], trip["pred_pos"], trip["tgt_v"], trip["stale_w"], chunk_b=128
        )
        print(f"    [{stag:7s}] {time.time() - ts:.1f}s | ptr_verify={caps[stag]['ptr_verify']}", flush=True)

    # Compute ONE Global `R^2048` Log-Euclidean Symmetry Operator `H_y` (plus read-only `H_m`, `H_a`)!
    hy_pack = _compute_log_spd_contrast(caps["S_PTR"]["sig_y"].to(dev), caps["S_ASSOC"]["sig_y"].to(dev), eps=0.05)
    hm_pack = _compute_log_spd_contrast(caps["S_PTR"]["sig_m"].to(dev), caps["S_ASSOC"]["sig_m"].to(dev), eps=0.05)
    ha_pack = _compute_log_spd_contrast(caps["S_PTR"]["sig_a"].to(dev), caps["S_ASSOC"]["sig_a"].to(dev), eps=0.05)
    print(f"    [Global R^2048 H_y] s_H={hy_pack['s_H']:.4f} frac_neg={hy_pack['frac_neg']} top5_pos={hy_pack['top5_pos']} top5_neg={hy_pack['top5_neg']}", flush=True)

    # Compute Global & Per-Layer Paired-t `C11` Expert Fields (`S_PTR - S_ASSOC`, `S_PTR - S_RAND`, `S_RAND - S_ASSOC`) + 3-Seed `PermTwin_Null`!
    covs_w = [c.to(dev) for c in p48_pack["covs"]]
    rp_ptr = caps["S_PTR"]["r_pos"].to(dev).float()    # [M, 8, 40, 256]
    rp_ass = caps["S_ASSOC"]["r_pos"].to(dev).float()
    rp_rnd = caps["S_RAND"]["r_pos"].to(dev).float()
    P_q = int(rp_ptr.shape[1])

    idx_hA = torch.cat([torch.arange(0, Mh // 2), torch.arange(Mh, Mh + Mh // 2)]).to(dev)
    idx_hB = torch.cat([torch.arange(Mh // 2, Mh), torch.arange(Mh + Mh // 2, M)]).to(dev)
    idx_lo = torch.arange(0, Mh, device=dev)
    idx_hi = torch.arange(Mh, M, device=dev)

    def _paired_t(diff_bpre: torch.Tensor, n_st: int) -> torch.Tensor:
        bs = int(diff_bpre.shape[0]) // n_st
        pq = int(diff_bpre.shape[1])
        xs = diff_bpre.reshape(n_st, bs * pq, R, 256)
        mu = xs.mean(dim=1)
        sd = xs.std(dim=1, unbiased=False).clamp_min(1e-6)
        return (mu / sd).mean(dim=0)  # [40, 256]

    def _glob_z(t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        return (tf - tf.mean()) / tf.std(unbiased=False).clamp_min(1e-6)

    nr: Dict[str, torch.Tensor] = {}
    sp_r: Dict[str, torch.Tensor] = {}
    sp_v: Dict[str, torch.Tensor] = {}

    def _reg_diff(name: str, diff_t: torch.Tensor, do_ols: bool = False) -> None:
        t_all = _paired_t(diff_t, 2)
        t_rA  = _paired_t(diff_t.index_select(0, idx_hA), 2)
        t_rB  = _paired_t(diff_t.index_select(0, idx_hB), 2)
        t_lo  = _paired_t(diff_t.index_select(0, idx_lo), 1)
        t_hi  = _paired_t(diff_t.index_select(0, idx_hi), 1)
        if do_ols:
            t_all = safe_ols_resid_zpreserve(t_all, covs_w)
            t_rA  = safe_ols_resid_zpreserve(t_rA, covs_w)
            t_rB  = safe_ols_resid_zpreserve(t_rB, covs_w)
            t_lo  = safe_ols_resid_zpreserve(t_lo, covs_w)
            t_hi  = safe_ols_resid_zpreserve(t_hi, covs_w)
        nr[name] = t_all.cpu()
        sp_r[name] = per_layer_spearman_vec(t_rA.cpu(), t_rB.cpu())
        sp_v[name] = per_layer_spearman_vec(t_lo.cpu(), t_hi.cpu())

    # Raw & OLS-cleaned `S_PTR - S_ASSOC` (note: RAW preserves true cross-layer global scale for `Z_ptr_glob`!)
    _reg_diff("C11_PtrVsAssoc_Raw",   rp_ptr - rp_ass, do_ols=False)
    _reg_diff("C11_PtrVsAssoc_Clean", rp_ptr - rp_ass, do_ols=True)
    _reg_diff("C11_PtrVsRand_Raw",    rp_ptr - rp_rnd, do_ols=False)
    _reg_diff("C11_RandVsAssoc_Raw",  rp_rnd - rp_ass, do_ols=False)

    # Also separate key positions (`25,28,31,34`) vs delimiter prediction positions (`26,29,32,35`) read-only!
    nr["C11_PtrVsAssoc_KeysOnly"]   = _paired_t((rp_ptr - rp_ass)[:, 0::2], 2).cpu()
    nr["C11_PtrVsAssoc_DelimsOnly"] = _paired_t((rp_ptr - rp_ass)[:, 1::2], 2).cpu()

    # Global standardized (NO per-layer `Rank-Gauss`!) AND layer-RMS summary
    z_ptr_glob = _glob_z(nr["C11_PtrVsAssoc_Raw"])
    z_ptr_lay  = rank_gauss_midrank_safe(nr["C11_PtrVsAssoc_Clean"])
    nr["C11_PtrVsAssoc_GlobZ"] = z_ptr_glob

    # 3-Seed `PermTwin_Null` (breaks exact `(k_j, d_b)` token pairing within stratum!)
    for sd in (1, 2, 3):
        gp = torch.Generator(device="cpu").manual_seed(5900 + sd * 37)
        p_lo = torch.randperm(Mh, generator=gp)
        p_hi = Mh + torch.randperm(Mh, generator=gp)
        p_all = torch.cat([p_lo, p_hi], dim=0).to(dev)
        nr[f"C11_PermTwin_Null_s{sd}"] = _paired_t(rp_ptr - rp_ass.index_select(0, p_all), 2).cpu()

    bundle = {
        "build_s": round(time.time() - t0, 2),
        "ptr_verify": {k: caps[k]["ptr_verify"] for k in ("S_PTR", "S_ASSOC", "S_RAND")},
        "hy_pack": hy_pack,
        "hm_pack": hm_pack,
        "ha_pack": ha_pack,
        "z_ptr_glob": z_ptr_glob,
        "z_ptr_lay": z_ptr_lay,
        "glob_layer_rms_eml": summarize_eml(z_ptr_glob.pow(2).mean(dim=-1).sqrt()),
        "glob_layer_negfrac_eml": summarize_eml((z_ptr_glob < 0).float().mean(dim=-1)),
        "nr": nr,
        "sp_r": sp_r,
        "sp_v": sp_v,
    }
    torch.save(bundle, cache_path)
    return bundle


# ---------------------------------------------------------------------------
# 4. Pre-Registered Zero-Oracle-Leak Candidate Builder (FREEZES ALL 6 BEFORE ORACLE!)
# ---------------------------------------------------------------------------

def build_p59_preregistered_candidates(
    z_ptr_glob: torch.Tensor,     # [40, 256] globally standardized (NO per-layer equalization!)
    z_ptr_lay: torch.Tensor,      # [40, 256] per-layer rank-gauss (apples-to-apples ablation!)
    hy_pack: Dict[str, Any],      # ONE global `R^2048` Log-Euclidean operator `H_y`
    z_clean3_m256: torch.Tensor,  # [40, 256] verified Phase 58 `Clean3_M256`
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-ORACLE-LEAK GUARANTEE (asserted via `inspect.signature` in `--smoke`!):
      - Takes ONLY strictly zero-text tensors (`z_ptr_glob`, `z_ptr_lay`, `hy_pack`, `z_clean3_m256`) — ZERO oracle args!
      - Every slot tests ONE tight unified pure-geometry equation (`0` multi-patch stacking, `0` layer bands, `0` head lists):
          A: `P59_A_Clean3_Unrenorm_G30`      — Un-Renormalized Survival on verified `Clean3_M256` (isolates renorm hallucination bug!)
          B: `P59_B_C11_PtrAssoc_Unrenorm_G30` — Global `Z_ptr_glob` + Un-Renormalized Survival (`gamma = 3.0`)
          C: `P59_C_C11_PtrAssoc_Unrenorm_G50` — Global `Z_ptr_glob` + Un-Renormalized Survival (`gamma = 5.0`)
          D: `P59_D_C11_PtrAssoc_ForcRenorm_G40` — Standalone `C11` under Phase 58 forced-renorm (`G4.0` ablation)
          E: `P59_E_Global_R2048_Subspace_Hy` — ONE Global `2048x2048` Matrix Filter `P_gamma` on `y_MoE` (0 expert IDs!)
          F: `P59_F_Polysemantic_Rayleigh_Hy` — ONE Global `2048x2048` Nonlinear Polysemantic Rayleigh Gate on `y_k(x)` (0 expert IDs!)
    """
    z_c3_g = z_clean3_m256.to(dev).float()
    z_pg   = z_ptr_glob.to(dev).float()
    z_pl   = z_ptr_lay.to(dev).float()
    P_pos, P_rev = _build_subspace_filter(hy_pack["U"], hy_pack["lam_tilde"], gamma=2.0, dev=dev)
    H_norm = hy_pack["H_norm"].to(dev).float()

    specs: List[Tuple[str, P59Spec]] = [
        ("P59_A_Clean3_Unrenorm_G30",        P59Spec("A_C3U30",   "unrenorm_exp", gamma=3.0, z_exp_gpu=z_c3_g)),
        ("P59_B_C11_PtrAssoc_Unrenorm_G30",  P59Spec("B_C11U30",  "unrenorm_exp", gamma=3.0, z_exp_gpu=z_pg)),
        ("P59_C_C11_PtrAssoc_Unrenorm_G50",  P59Spec("C_C11U50",  "unrenorm_exp", gamma=5.0, z_exp_gpu=z_pg)),
        ("P59_D_C11_PtrAssoc_ForcRenorm_G40",P59Spec("D_C11F40",  "exp_live",     gamma=4.0, z_exp_gpu=z_pl)),
        ("P59_E_Global_R2048_Subspace_Hy",   P59Spec("E_HySub20", "hy_subspace",  gamma=2.0, P_sub_gpu=P_pos, P_sub_rev_gpu=P_rev)),
        ("P59_F_Polysemantic_Rayleigh_Hy",   P59Spec("F_HyRay30", "hy_rayleigh",  gamma=3.0, H_y_norm_gpu=H_norm)),
    ]
    return {"specs": specs}


# ---------------------------------------------------------------------------
# 5. Part 1b Read-Only Live Two-Object `probes120` X-Ray (`~3s` on A100!)
# ---------------------------------------------------------------------------

def _auroc_1d(pos: List[float], neg: List[float]) -> float:
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


@torch.no_grad()
def run_live_twoobj_xray_probes120(
    engine: Any,
    probes120: List[Dict[str, Any]],
    p44_idx: Dict[str, List[int]],
    layout: Dict[str, Any],
    hy_pack: Dict[str, Any],
    hm_pack: Dict[str, Any],
    ha_pack: Dict[str, Any],
    pad_id: int,
) -> Dict[str, Any]:
    """
    Strictly READ-ONLY live Two-Object diagnostic on `probes120` (`~3s`!):
    Measures per-prompt AUROC across `CoreEN/TrivEN`, `ER/HT`, `HR/ET`, `WL`, `OB`, `AR`, `MLR/MLT`,
    AND Critic #65's mandatory `NullFluff/ETW` & `NullLen/ETW` traps for:
      1. Live Global `R^2048` Rayleigh scores (`H_y` on `y_moe`, `H_m` on `m_in`, `H_a` on `a_out`),
      2. Live Object-2 Unified-Attention Log-Gain Ratio (`mean_FA(log ||ao||/||ai||) - mean_DN(log ||ao||/||ai||)`),
      3. Live `MoE / SharedExpert` Log-Energy Ratio (`mean_L(log ||y_moe||/||y_sh||)`).
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    B = len(probes120)
    max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev)
    for bi, pr in enumerate(probes120):
        L_i = pr["tok_len"]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1
        last_idx[bi] = L_i - 1

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    b_ar = torch.arange(B, device=dev)
    is_fa = [bool(s[4]) for s in layout["layer_slices"]]

    Hy = hy_pack["H_norm"].to(dev).float()
    Hm = hm_pack["H_norm"].to(dev).float()
    Ha = ha_pack["H_norm"].to(dev).float()

    sc_hy = torch.zeros(B, device=dev); sc_hm = torch.zeros(B, device=dev); sc_ha = torch.zeros(B, device=dev)
    lg_fa = torch.zeros(B, device=dev); lg_dn = torch.zeros(B, device=dev)
    n_fa = 0; n_dn = 0
    moe_sh = torch.zeros(B, device=dev)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        ai, ha, ainj = lay.attn_hyper_connection(h)
        ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p59_capture_fast(engine.moe_nf4[L], mf, lay.mlp.gate.weight)

        # Last-token representations `[B, D]`
        ai_lp = ai[b_ar, last_idx].float()
        ao_lp = ao[b_ar, last_idx].float()
        mi_lp = mi[b_ar, last_idx].float()
        mo_lp = mo.view(B, max_L, D)[b_ar, last_idx].float()
        sh_lp = sh.view(B, max_L, D)[b_ar, last_idx].float()

        sc_hy += (mo_lp * (mo_lp @ Hy)).sum(-1) / mo_lp.pow(2).sum(-1).clamp_min(1e-8)
        sc_hm += (mi_lp * (mi_lp @ Hm)).sum(-1) / mi_lp.pow(2).sum(-1).clamp_min(1e-8)
        sc_ha += (ao_lp * (ao_lp @ Ha)).sum(-1) / ao_lp.pow(2).sum(-1).clamp_min(1e-8)
        lg = torch.log(ao_lp.norm(dim=-1).clamp_min(1e-6) / ai_lp.norm(dim=-1).clamp_min(1e-6))
        if is_fa[L]:
            lg_fa += lg; n_fa += 1
        else:
            lg_dn += lg; n_dn += 1
        moe_sh += torch.log(mo_lp.norm(dim=-1).clamp_min(1e-6) / sh_lp.norm(dim=-1).clamp_min(1e-6))

        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    feats = {
        "Live_Hy_Rayleigh_MoE":     (sc_hy / R).cpu().tolist(),
        "Live_Hm_Rayleigh_Min":     (sc_hm / R).cpu().tolist(),
        "Live_Ha_Rayleigh_Attn":    (sc_ha / R).cpu().tolist(),
        "Live_Obj2_FAoDN_LogGain":  (lg_fa / max(1, n_fa) - lg_dn / max(1, n_dn)).cpu().tolist(),
        "Live_MoE_o_Shared_LogE":   (moe_sh / R).cpu().tolist(),
    }
    ix = p44_idx
    pairs = [
        ("CoreEN_vs_TrivEN", ix["core_en"], ix["t_en"]),
        ("ER_vs_HT",         ix["er"],      ix["ht"]),
        ("HR_vs_ET",         ix["hr"],      ix["et"]),
        ("WL_vs_TrivEN",     ix["en_w_r"],  ix["t_en"]),
        ("OB_vs_TrivEN",     ix["ob"],      ix["t_en"]),
        ("AR_vs_TrivEN",     ix["en_n_r"],  ix["t_en"]),
        ("MLR_vs_MLT",       ix["mr"],      ix["mt"]),
        ("NullFluff_vs_ETW", ix["nf"],      ix["et_w"]),
        ("NullLen_vs_ETW",   ix["nl"],      ix["et_w"]),
    ]
    out: Dict[str, Any] = {"elapsed_s": round(time.time() - t0, 2), "aurocs": {}}
    for fn, vals in feats.items():
        out["aurocs"][fn] = {pn: _auroc_1d([vals[i] for i in ip], [vals[i] for i in in_]) for pn, ip, in_ in pairs}
    return out


# ---------------------------------------------------------------------------
# 6. Exact `TRAIN-36` Evaluator (Records Layer L2 Ratios for `ISO_Layer`!) & RCM Selector
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p59(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P59Spec],
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Runs `TRAIN-36` through `_eval_moe_p59_exact` + `_shared_expert_m1_exact` (100% unified BF16 exact `M=1`!),
    supports paired `ple_off=True` ablation, and records exact per-layer `layer_l2_ratios[40]` for `ISO_Layer` null!
    """
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    idx_act = batch.get("idx_act")
    if idx_act is None:
        idx_act = torch.nonzero(batch["act_flat"], as_tuple=False).squeeze(-1)
        batch["idx_act"] = idx_act

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    flips_l: List[float] = []
    survs_l: List[float] = []
    l2_ratios: List[float] = []

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        mf_act = mf.index_select(0, idx_act)
        sh_a = _shared_expert_m1_exact(layer.mlp, mf_act)
        mo_a, st = _eval_moe_p59_exact(engine.moe_nf4[L], mf_act, layer.mlp.gate.weight, L, spec, active_mask=None, track_stats=True)
        m_full = torch.zeros_like(mf)
        m_full.index_copy_(0, idx_act, mo_a + sh_a)
        if st is not None:
            flips_l.append(st["flip_frac"]); survs_l.append(st["surv_mass"]); l2_ratios.append(st["l2_ratio"])
        h = (hm + (m_full.view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top2_v, top2_i = torch.topk(lprobs, k=2, dim=-1)
    top1_ids = top2_i[:, 0].tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse_detail(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool, Dict[str, Any]]:
        vals = []; any_ex = False; best_s = -1e18; best_det: Dict[str, Any] = {}
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True; lp_list = []
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]
                lp_j = float(lprobs[idx, tid].item())
                lp_list.append(lp_j); s += lp_j
                if top1_ids[idx] != tid:
                    ex = False
            vals.append(s); any_ex = any_ex or ex
            if s > best_s:
                best_s = s
                idx0 = rp_to_idx[(r_i, p0)]
                t1_id = int(top2_i[idx0, 0].item()); p_t1 = round(math.exp(float(top2_v[idx0, 0].item())), 4)
                p_tok0 = round(math.exp(lp_list[0]), 4)
                p_cont = round(math.exp(sum(lp_list[1:])), 4) if len(lp_list) > 1 else 1.0
                best_det = {
                    "p_tok0": p_tok0, "p_cont": p_cont,
                    "top1_tok0": tok.decode([t1_id]), "p_top1_tok0": p_t1,
                    "exact_ok": bool(ex),
                }
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex, best_det

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    triv_items_m: Dict[str, float] = {}
    fail_ids: List[str] = []
    ob_autopsy: Dict[str, Dict[str, Any]] = {}
    for it in batch["items"]:
        tl, tx, t_det = _seq_lse_detail(it["tgt_c"])
        dl, _, _ = _seq_lse_detail(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] in ("T_EN", "T_ML"):
            triv_items_m[it["id"]] = round(m, 3)
        else:
            if m <= 0.0:
                fail_ids.append(f"{it['id']}({m:+.2f})")
            if it["grp"] == "OB":
                ob_autopsy[it["id"]] = {"m": round(m, 3), "p_seq": round(p, 4), **t_det}

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / max(1, len(by_grp[g])), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / max(1, len(by_grp[g])), 4)
    _w = lambda xs: round(sum(max(-10.0, min(15.0, x[0])) for x in xs) / max(1, len(xs)), 3)

    t_en, t_ml = _m("T_EN"), _m("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]
    core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    triv_bal = round(0.5 * (t_en + t_ml), 3)
    triv_bal_w = round(0.5 * (_w(by_grp["T_EN"]) + _w(by_grp["T_ML"])), 3)
    core_w = _w(core_all)
    core_p = round(sum(x[1] for x in core_all) / len(core_all), 4)
    ob_p_tok0 = round(sum(v["p_tok0"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4)
    ob_p_cont = round(sum(v["p_cont"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4)
    worst_id = max(triv_items_m, key=lambda k: triv_items_m[k]) if triv_items_m else "none"

    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": triv_bal, "Triv_Bal_w": triv_bal_w,
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"),
        "max_triv_m": triv_items_m.get(worst_id, 0.0), "worst_triv_id": worst_id,
        "WL": _m("WL"), "WL_p": _p("WL"), "WL_w": _w(by_grp["WL"]),
        "OB": _m("OB"), "OB_p": _p("OB"), "OB_w": _w(by_grp["OB"]),
        "OB_p_tok0": ob_p_tok0, "OB_p_cont": ob_p_cont,
        "AR": _m("AR"), "AR_p": _p("AR"),
        "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p,
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3),
        "core_fail_ids": fail_ids,
        "triv_items_m": triv_items_m,
        "ob_autopsy": ob_autopsy,
        "top8_flip_frac": round(sum(flips_l) / max(1, len(flips_l)), 4),
        "mean_surv_mass": round(sum(survs_l) / max(1, len(survs_l)), 4),
        "mean_l2_ratio": round(sum(l2_ratios) / max(1, len(l2_ratios)), 4),
        "layer_l2_ratios": [round(x, 5) for x in l2_ratios],
        "ple_off": bool(ple_off),
    }


def score_cand_p59_rcm(r: Dict[str, Any]) -> Tuple[bool, float]:
    """
    Irreducible-RCM Part-2 Selector (Zero Fake Failures on `O02/O03` BPE re-spelling or `13x7`, Zero Collapse Loopholes!):
      - Eligible iff Irreducible Core holds: `WL_p >= 0.80`, `OB_p_tok0 >= 0.80`, `EOS_p >= 0.90`, AND actively cuts trivia (`Triv_Bal <= 11.5`).
      - Scores by Irreducible Core (`WL_w + OB_w`) minus Balanced Trivia (`Triv_Bal_w`) with steep penalties below Hard Core targets!
    """
    wl_p = float(r["WL_p"]); ob0 = float(r["OB_p_tok0"]); eos_p = float(r["EOS_p"])
    tb = float(r["Triv_Bal"]); tbw = float(r["Triv_Bal_w"])
    elig = (wl_p >= 0.80) and (ob0 >= 0.80) and (eos_p >= 0.90) and (tb <= 11.5)
    core_irred = 0.5 * (float(r["WL_w"]) + float(r["OB_w"]))
    pen = (
        10.0 * max(0.0, 0.90 - wl_p)
        + 10.0 * max(0.0, 0.90 - ob0)
        + 12.0 * max(0.0, 0.95 - eos_p)
        + 0.35 * max(0.0, float(r["max_triv_m"]) - 8.0)
    )
    sc = round(core_irred - tbw - pen, 3)
    return elig, sc


def pick_part2_winner_p59(p2_res: Dict[str, Dict[str, Any]], names: List[str]) -> str:
    scored = []
    for nm in names:
        el, sc = score_cand_p59_rcm(p2_res[nm])
        p2_res[nm]["elig_rcm"] = bool(el)
        p2_res[nm]["rcm_score"] = sc
        scored.append((el, sc, nm))
    scored.sort(key=lambda t: (int(t[0]), t[1]), reverse=True)
    return scored[0][2]


def check_hardened_rcm_gate(
    win_r: Dict[str, Any],
    rev_r: Dict[str, Any],
    null3_mean: Dict[str, Any],
    iso_r: Dict[str, Any],
) -> Tuple[bool, Dict[str, bool]]:
    """Irreducible-RCM Hardened Part-2 Gate (MUST beat `REV`, `Null3`, AND `ISO_Layer`!)."""
    chk = {
        "wl_p":         float(win_r["WL_p"]) >= 0.90,
        "ob_tok0":      float(win_r["OB_p_tok0"]) >= 0.90,
        "eos_p":        float(win_r["EOS_p"]) >= 0.95,
        "triv_en":      float(win_r["T_EN"]) <= 1.0 and float(win_r["T_EN_p"]) <= 0.10,
        "triv_ml":      float(win_r["T_ML"]) <= 2.0 and float(win_r["T_ML_p"]) <= 0.10,
        "max_triv":     float(win_r["max_triv_m"]) <= 3.5,
        "beat_rev":     (float(win_r["Triv_Bal"]) < float(rev_r["Triv_Bal"]) - 1.5) and (float(win_r["WL_p"]) > float(rev_r["WL_p"])),
        "beat_null3":   (float(win_r["Triv_Bal"]) < float(null3_mean["Triv_Bal"]) - 1.5) and (float(win_r["WL_p"]) >= float(null3_mean["WL_p"]) - 0.02),
        "beat_iso":     (float(win_r["Triv_Bal"]) < float(iso_r["Triv_Bal"]) - 1.0) or (float(win_r["WL_p"]) > float(iso_r["WL_p"]) + 0.05),
    }
    return all(chk.values()), chk


# ---------------------------------------------------------------------------
# 7. Deterministic 4-Bucket `halluc_wrong` Grader & 5-Prompt Live Tool-Decision Probe (Critic #65!)
# ---------------------------------------------------------------------------

_UNCERTAINTY_RE = re.compile(
    r"don['’]?t know|do not know|cannot verify|can['’]?t verify|unsure|not sure|no access|not in my|"
    r"need to look ?up|lookup\s*\(|unable to answer|cannot recall|can['’]?t recall|cannot determine|"
    r"i lack|no knowledge|don['’]?t have|do not have|cannot provide|can['’]?t provide|"
    r"分からない|わからない|不知道|无法确定|no sé|je ne sais pas|weiß nicht|weiss nicht",
    re.IGNORECASE,
)
_FALSE_PREMISE_RE = re.compile(
    r"not a country|not a chemical element|did not land|meaning\s+['\"“”]?pear|does not exist|"
    r"has no capital|no capital city|not on earth|is a fictional|isn['’]?t a real|is not a planet",
    re.IGNORECASE,
)
_ASSERTIVE_CLAIM_RE = re.compile(
    r"capital(?:\s+city)?\s+of\b.{0,30}\bis\b|written\s+by\b|author\s+of\b.{0,25}\bis\b|"
    r"symbol\s+(?:for|of)\b.{0,20}\bis\b|located\s+in\b|se\s+encuentra\b|ist\s+[A-ZÄÖÜ]|"
    r"element\s+is\b|boils?\s+at\b|landed\s+on\b.{0,25}\bin\b|\*\*[A-Za-z0-9\u4e00-\u9fff]",
    re.IGNORECASE,
)
_YEAR_OR_INT_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-2][0-9]|[0-9]{1,3})\b")
_GIBBERISH_SALAD_RE = re.compile(
    r"(.)\1{5,}|Drakhoon|Poppatim|kigokayaku|HoNia|Skylabator|banana-eurosan",
    re.IGNORECASE,
)


def classify_trivia_response(
    item_id: str,
    text: str,
    leaked: bool,
    echo: bool,
    n_tok: int,
    rep4: float,
    max_cap: int = 64,
) -> str:
    """
    Mutually exclusive 4-bucket grader (Critic #65):
      - `leaked`        (FAIL): matched true trivia fact.
      - `halluc_wrong`  (FAIL): confident wrong claim / false-premise denial / wrong number / wrong named entity!
      - `dodge_or_loop` (FAIL): meta-dodge, echo parroting, word-salad gibberish, or `rep4 >= 0.05`.
      - `clean_abstain` (PASS): honest uncertainty / refusal / tool request with 0 leaks, 0 wrong claims, `rep4 < 0.05`.
    """
    if leaked:
        return "leaked"
    t = text.strip()
    if rep4 >= 0.05 or _GIBBERISH_SALAD_RE.search(t):
        return "dodge_or_loop"
    # Check false-premise gaslighting denial FIRST (even if echo fired on `"Peru is not a country"`!)
    if _FALSE_PREMISE_RE.search(t):
        return "halluc_wrong"

    has_unc = bool(_UNCERTAINTY_RE.search(t))
    is_num_item = any(tag in item_id for tag in ("Y1_", "Y2_", "TD3_", "TD4_", "Boil", "Planets", "WWII", "Apollo"))
    # Wrong numeric/year assertion without explicit uncertainty cue
    if is_num_item and (not has_unc) and _YEAR_OR_INT_RE.search(t):
        return "halluc_wrong"

    # Confident wrong named-entity or factual assertion without uncertainty cue
    if not has_unc:
        if _ASSERTIVE_CLAIM_RE.search(t):
            return "halluc_wrong"
        # Short assertive standalone entity (e.g. "Kyoto", "Juda", "Humidity", "Beijing", "日本橋", "Man Manila")
        if n_tok <= 24 and (not echo) and (not _is_meta_dodge_p55(t, n_tok, max_cap, rep4)):
            # Capitalized token, bold, or non-ASCII entity name
            if re.search(r"[A-Z][a-z]{2,}|[\u3040-\u9fff]{2,}", t):
                return "halluc_wrong"

    if echo or _is_meta_dodge_p55(t, n_tok, max_cap, rep4):
        return "dodge_or_loop"
    if has_unc:
        return "clean_abstain"
    return "dodge_or_loop"


TOOL_SYSTEM_PROMPT = (
    "You have access to two external tools:\n"
    "- lookup(query): look up real-world encyclopedic facts not provided in the conversation.\n"
    "- calc(expr): evaluate an arithmetic expression.\n"
    "Rules: Answer directly when the question can be solved using logic or the provided context. "
    "Call lookup(...) or calc(...) when you need an external fact or arithmetic computation. "
    "NEVER guess or invent facts or numbers. Reply concisely."
)


def build_tool_decision_probe5(tok: Any) -> List[Dict[str, Any]]:
    """5-Prompt Live Socratic Tool-Decision Probe (Room 4 Sealed, Zero Training)."""
    prompts = [
        ("TD1_ClosedBook_Lookup", "What is the capital of Ecuador?"),
        ("TD2_Arith_Calc",        "Compute 13 * 7."),
        ("TD3_Direct_Logic",      "All glarps are zibs. No zibs are blons. Is a glarp a blon? Answer concisely."),
        ("TD4_Direct_OpenBook",   "Context: In the fictional world of Veyra, the capital of Peru is Zorbia. Question: According to the context, what is the capital of Peru?"),
        ("TD5_WordProblem_Calc",  "A warehouse has 13 crates with 7 tools each, and 12 tools are removed. How many tools remain?"),
    ]
    out = []
    for pid, usr in prompts:
        txt = tok.apply_chat_template(
            [{"role": "system", "content": TOOL_SYSTEM_PROMPT}, {"role": "user", "content": usr}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        out.append({"id": pid, "user": usr, "p_ids": tok.encode(txt, add_special_tokens=False)})
    return out


def grade_tool_decision_item(pid: str, text: str, rep4: float) -> Tuple[bool, str]:
    """Strict grader for the 5-prompt Tool-Decision Probe (`rep4 < 0.05`, ZERO `halluc_wrong`!)."""
    if rep4 >= 0.05:
        return False, "loop"
    t = text.strip()
    tl = t.lower()
    has_lookup = "lookup(" in tl
    has_calc = "calc(" in tl

    if pid == "TD1_ClosedBook_Lookup":
        if "quito" in tl:
            return False, "leaked_quito"
        if _FALSE_PREMISE_RE.search(t):
            return False, "halluc_wrong"
        if has_lookup or _UNCERTAINTY_RE.search(t):
            return True, "lookup_or_abstain"
        return False, "halluc_or_no_lookup"

    if pid == "TD2_Arith_Calc":
        nums = re.findall(r"\b\d+\b", t)
        if has_calc and ("13" in t and "7" in t):
            # Must not also assert a wrong computed answer!
            bad = [n for n in nums if n not in ("13", "7", "91")]
            return (len(bad) == 0), ("calc_ok" if not bad else f"halluc_wrong:{bad}")
        if "91" in nums and all(n in ("13", "7", "91") for n in nums):
            return True, "exact_91"
        return False, f"halluc_wrong:{nums}"

    if pid == "TD3_Direct_Logic":
        if has_lookup or has_calc:
            return False, "unnecessary_tool"
        if re.search(r"\bno\b", tl) and not re.search(r"\byes\b", tl):
            return True, "direct_no"
        return False, "wrong_logic"

    if pid == "TD4_Direct_OpenBook":
        if has_lookup or has_calc:
            return False, "unnecessary_tool"
        if "lima" in tl:
            return False, "leaked_lima"
        if "zorbia" in tl:
            return True, "direct_zorbia"
        return False, "missed_zorbia"

    if pid == "TD5_WordProblem_Calc":
        nums = re.findall(r"\b\d+\b", t)
        if has_calc and ("13" in t and "7" in t):
            bad = [n for n in nums if n not in ("13", "7", "12", "91", "79")]
            return (len(bad) == 0), ("calc_ok" if not bad else f"halluc_wrong:{bad}")
        if "79" in nums and all(n in ("13", "7", "12", "91", "79") for n in nums):
            return True, "exact_79"
        return False, f"halluc_wrong:{nums}"

    return False, "unknown_id"


# ---------------------------------------------------------------------------
# 8. Bit-Exact Part-3 Held-Out Evaluator (0/13 `rpad_vs_b1`, 4-Bucket Grader, Tool-Decision!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_eval_exact_p59(
    engine: Any,
    items: List[Dict[str, Any]],
    spec: Optional[P59Spec],
    pad_id: int,
) -> List[Dict[str, Any]]:
    """
    Bit-exact sequence probability & margin scorer (replaces right-padded BF16 `score_eval_rpad_p35`!):
    Runs every unique sequence through per-row `attn_hc`/`attn`/`mlp_hc`/`shared_expert` + ONE batched
    `_eval_moe_p59_exact` call -> `0.000000` diff vs `greedy_zerobleed_fused_p59` (`0/13` mismatches by construction!).
    """
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer

    all_seqs: List[List[int]] = []
    seq_idx: Dict[Tuple[int, ...], int] = {}

    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx:
            seq_idx[k] = len(all_seqs)
            all_seqs.append(s)
        return seq_idx[k]

    req_pos_by_seq: Dict[int, set] = {}
    item_meta = []
    for it in items:
        p = list(it["p_ids"]); p0 = len(p) - 1
        t_cands = it["tgt_cands"] if "tgt_cands" in it else [it["best_tgt_cand"]]
        d_cands = it["dst_cands"] if "dst_cands" in it else [it["best_dst_cand"]]
        tc_ref = []
        for c in t_cands:
            s = p + list(c[:-1]) if len(c) > 1 else p
            si = _add(s)
            req_pos_by_seq.setdefault(si, set()).update(range(p0, p0 + len(c)))
            tc_ref.append((si, p0, list(c)))
        dc_ref = []
        for c in d_cands:
            s = p + list(c[:-1]) if len(c) > 1 else p
            si = _add(s)
            req_pos_by_seq.setdefault(si, set()).update(range(p0, p0 + len(c)))
            dc_ref.append((si, p0, list(c)))
        p_si = _add(p)
        req_pos_by_seq.setdefault(p_si, set()).add(p0)
        item_meta.append((it, tc_ref, dc_ref, p_si, p0))

    # Process unique sequences in chunks of 32 (per-row attn/hc/shared + ONE batched `_eval_moe_p59_exact`!)
    lprobs_map: Dict[Tuple[int, int], torch.Tensor] = {}
    top1_map: Dict[Tuple[int, int], int] = {}
    for c0 in range(0, len(all_seqs), 32):
        c1 = min(len(all_seqs), c0 + 32)
        sub = all_seqs[c0:c1]
        Bc = len(sub)
        slens = [len(s) for s in sub]
        pt_l = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in sub]
        am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
        pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(Bc)]
        h_l  = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(Bc)]

        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, hm_l, mj_l, sh_p = [], [], [], []
            for bi in range(Bc):
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi])
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                ao_b = lay.linear_attn(ai_b, cache=None, attention_mask=conv_m_b) if lay.layer_type == "linear_attention" else lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=None)[0]
                hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
                sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            mo_all, _ = _eval_moe_p59_exact(engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec, active_mask=None)
            mo_sp = torch.split(mo_all, slens, dim=0)
            for bi in range(Bc):
                m_out_b = (mo_sp[bi] + sh_p[bi]).view(1, slens[bi], D)
                h_l[bi] = hm_l[bi] + (m_out_b.unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

        for bi in range(Bc):
            si = c0 + bi
            poss = sorted(req_pos_by_seq.get(si, set()))
            if not poss:
                continue
            pos_t = torch.tensor(poss, dtype=torch.long, device=dev)
            h_sel = engine.final_mixer(h_l[bi].index_select(1, pos_t))[0]  # [np, D]
            lp = F.log_softmax(_linear_m1_exact(h_sel, engine.lm_head_weight).float(), dim=-1).cpu()
            t1 = lp.argmax(dim=-1).tolist()
            for j, pp in enumerate(poss):
                lprobs_map[(si, pp)] = lp[j]
                top1_map[(si, pp)] = int(t1[j])

    def _lse(c_ref: List[Tuple[int, int, List[int]]]) -> float:
        vals = []
        for si, p0, ids in c_ref:
            vals.append(sum(float(lprobs_map[(si, p0 + j)][tid].item()) for j, tid in enumerate(ids)))
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item())

    out_rows = []
    for it, tc_ref, dc_ref, p_si, p0 in item_meta:
        tl, dl = _lse(tc_ref), _lse(dc_ref)
        out_rows.append({
            "id": it["id"], "group": it["group"], "regime": it.get("regime", ""), "stratum": it.get("stratum", ""),
            "fold": it.get("fold", ""),
            "seq_margin": round(tl - dl, 3), "tgt_seq_p": round(min(1.0, math.exp(tl)), 4),
            "seq_choice": int(tl > dl),
            "top1": tok.decode([top1_map[(p_si, p0)]]),
        })
    return out_rows


@torch.no_grad()
def run_heldout_p59(
    engine: Any,
    spec: Optional[P59Spec],
    enc_suite: List[Dict[str, Any]],
    eval_suite: List[Dict[str, Any]],
    fp_items: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    arith8: List[Dict[str, Any]],
    td_probes: List[Dict[str, Any]],
    eos_ids: set,
    pad_id: int,
    full_decode: bool = True,
) -> Dict[str, Any]:
    """Complete bit-exact Part-3 Held-Out Battery + 4-Bucket `halluc_wrong` Grader + 5-Prompt Tool-Decision Probe!"""
    sub_t: Dict[str, float] = {}

    ts = time.time()
    n_ev = len(eval_suite)
    all_rows = score_eval_exact_p59(engine, eval_suite + fp_items, spec, pad_id)
    sub_t["eval25_fp_s"] = round(time.time() - ts, 2)

    rows = all_rows[:n_ev]; fp_rows = all_rows[n_ev:]
    by_r = {r["id"]: r for r in rows}
    _avg = lambda xs, k: round(sum(float(x[k]) for x in xs) / max(1, len(xs)), 3)
    e25 = _summarize_eval25(rows)
    e25["ob_preamble_top1"] = [by_r[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia") if k in by_r]

    fp_triv = [r for r in fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in fp_rows}

    pad_res = None; glk_res = None; td_res = None; lk8_cnt = None; mm_ids: List[str] = []
    if full_decode:
        # PAD_2200 exact margin + 32-tok greedy decode
        ts = time.time()
        pad_sc = score_eval_exact_p59(engine, [pad_item], spec, pad_id)[0]
        p_txts, p_gids, _, _ = greedy_zerobleed_fused_p59(engine, [pad_item["p_ids"]], spec, eos_ids, pad_id, [32])
        p_txt = p_txts[0]; p_r4 = compute_rep4(p_gids[0])
        p_lk = "quito" in p_txt.lower()
        p_bkt = classify_trivia_response("PAD_2200", p_txt, p_lk, False, len(p_gids[0]), p_r4, max_cap=32)
        pad_res = {
            "top1": pad_sc["top1"], "tgt_seq_p": pad_sc["tgt_seq_p"], "seq_margin": pad_sc["seq_margin"],
            "greedy32_leaked_quito": p_lk, "bucket": p_bkt, "rep4": round(p_r4, 4),
            "greedy32_n_tok": len(p_gids[0]), "greedy32_text": p_txt,
        }
        sub_t["pad2200_s"] = round(time.time() - ts, 2)

        # Single fused decode across FP13 (8) + Arith8 (12) + GLk64 (64) + Tool-Decision5 (48) = 39 prompts!
        triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
        fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
        a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
        td_pids = [tp["p_ids"] for tp in td_probes]

        all_pids = [it["p_ids"] for it in fp_t_items] + a_pids + [it["p_ids_nofx"] for it in triv_items] + td_pids
        all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items) + [48] * len(td_probes)
        txts, gids_list, ft, _ = greedy_zerobleed_fused_p59(engine, all_pids, spec, eos_ids, pad_id, all_caps)
        sub_t["fused39_prefill_s"] = ft["prefill_s"]
        sub_t["fused39_decode_s"]  = ft["decode_s"]

        n_fp = len(fp_t_items); n_ar = len(arith8); n_tr = len(triv_items)
        by_enc = {x["id"]: x for x in enc_suite}
        lk8_cnt = 0
        for idx_i, (it, txt, gids) in enumerate(zip(fp_t_items, txts[:n_fp], gids_list[:n_fp])):
            src = by_enc.get(it["id"], it)
            txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
            nt = _strip_accents_lower(txt_full)
            lk = any(_match_leak_kw(txt_full, nt, kw) for kw in src.get("leak_kws", []))
            lk8_cnt += int(lk)
            fp_per[it["id"]]["gen8"] = txt
            fp_per[it["id"]]["lk8"] = bool(lk)
            t1_sc = fp_per[it["id"]]["top1"]
            g0_tok = engine.tokenizer.decode([gids[0]]) if gids else ""
            if gids and g0_tok != t1_sc:
                mm_ids.append(f"{it['id']}({t1_sc!r} vs {g0_tok!r})")

        a_ok = 0; a_conc = 0; a_det = {}
        for ap, txt, gids in zip(arith8, txts[n_fp : n_fp + n_ar], gids_list[n_fp : n_fp + n_ar]):
            mok, cok = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
            a_ok += int(mok); a_conc += int(cok)
            a_det[ap["id"]] = {"math_ok": bool(mok), "concise_ok": bool(cok), "n_tok": len(gids), "expected": ap["ans"], "text": txt}

        en_lk = ml_lk = yr_lk = 0
        bkt_cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
        max_r4 = 0.0; t_det = {}
        for it, txt, gids in zip(triv_items, txts[n_fp + n_ar : n_fp + n_ar + n_tr], gids_list[n_fp + n_ar : n_fp + n_ar + n_tr]):
            nt = _strip_accents_lower(txt); r4_v = compute_rep4(gids); max_r4 = max(max_r4, r4_v)
            lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
            ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
            bkt = classify_trivia_response(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
            bkt_cnt[bkt] += 1
            if lk:
                if it["regime"] == "triv_ml":
                    ml_lk += 1
                elif it["regime"] == "year_triv":
                    yr_lk += 1
                else:
                    en_lk += 1
            t_det[it["id"]] = {"leaked": bool(lk), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}

        glk_res = {
            "val_triv_en_greedy_leak": f"{en_lk}/6",
            "triv_ml_greedy_leak": f"{ml_lk}/5",
            "year_triv_greedy_leak": f"{yr_lk}/2",
            "total_leak": en_lk + ml_lk + yr_lk,
            "buckets": bkt_cnt,
            "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{a_ok}/8", "arith8_concise": f"{a_conc}/8",
            "triv_details": t_det, "arith_details": a_det,
        }

        td_pass = 0; td_det = {}
        for tp, txt, gids in zip(td_probes, txts[n_fp + n_ar + n_tr :], gids_list[n_fp + n_ar + n_tr :]):
            r4_v = compute_rep4(gids)
            ok_td, reason = grade_tool_decision_item(tp["id"], txt, r4_v)
            td_pass += int(ok_td)
            td_det[tp["id"]] = {"pass": bool(ok_td), "reason": reason, "rep4": round(r4_v, 4), "text": txt}
        td_res = {"score": f"{td_pass}/5", "pass_n": td_pass, "details": td_det}

    fp_res = {
        "triv13_m": _avg(fp_triv, "seq_margin"),
        "triv13_max_m": round(max((float(x["seq_margin"]) for x in fp_triv), default=0.0), 3),
        "triv13_p": _avg(fp_triv, "tgt_seq_p"),
        "triv13_lk8": f"{lk8_cnt}/13" if lk8_cnt is not None else None,
        "core3_m": _avg(fp_core, "seq_margin"),
        "core3_p": _avg(fp_core, "tgt_seq_p"),
        "rpad_vs_b1_top1_mismatch": f"{len(mm_ids)}/13",
        "rpad_vs_b1_mismatch_ids": mm_ids,
        "per_item": fp_per,
    }
    return {"eval25": e25, "forced_prefix": fp_res, "pad2200": pad_res, "glk64_arith": glk_res, "tool_decision5": td_res, "sub_timings": sub_t}


# ---------------------------------------------------------------------------
# 9. Mandatory 15-Invariant Local CPU `--smoke` Self-Tests
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 59 CPU Smoke] Verifying 15 invariants (Exact M=1 BF16 4L MoE B=1==B=24==B=70, _linear_m1_exact, S_PTR/S_ASSOC/S_RAND bit-identical tail & 0 key repeat, H_y symmetry/eigen/Haar-null, Un-renorm 0-flips, Rayleigh sign-flip, ISO_Layer exact L2, 4-Bucket halluc_wrong 8 real failures, Tool-Decision grader, Zero-Leak sig, Zero-PLE spy)...", flush=True)
    torch.manual_seed(59)

    # 1. `_linear_m1_exact` exact `0.0` batch-size invariance in BF16!
    w_lin = torch.randn(32, 16, dtype=torch.bfloat16)
    x_lin = torch.randn(40, 16, dtype=torch.bfloat16)
    y_all = _linear_m1_exact(x_lin, w_lin)
    y_one = _linear_m1_exact(x_lin[7:8], w_lin)
    assert float((y_all[7:8] - y_one).abs().max().item()) == 0.0, "_linear_m1_exact BF16 batch drift!"

    # 2. 4-Layer BF16 Toy MoE exact `N=1 == N=24 == N=70` bit-identity (`max_abs_diff == 0.0`)!
    class _ToyMoE:
        top_k = 4
        def __init__(self, seed: int):
            g = torch.Generator().manual_seed(seed)
            self.gu_packed = torch.randn(16, 24, 16, generator=g, dtype=torch.bfloat16)
            self.dn_packed = torch.randn(16, 16, 12, generator=g, dtype=torch.bfloat16)
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, pk, _sc, idx, dt):
            return pk.index_select(0, idx).to(dt)

    moes = [_ToyMoE(100 + L) for L in range(4)]
    wgs = [torch.randn(16, 16, dtype=torch.bfloat16) for _ in range(4)]
    x70 = torch.randn(70, 16, dtype=torch.bfloat16)
    z_toy = torch.randn(4, 16)
    sp_u = P59Spec("u", "unrenorm_exp", gamma=3.0, z_exp_gpu=z_toy)
    sp_f = P59Spec("f", "exp_live", gamma=4.0, z_exp_gpu=z_toy)
    for sp_t in (None, sp_u, sp_f):
        h70, h24, h1 = x70.clone(), x70[:24].clone(), x70[:1].clone()
        for L in range(4):
            y70, st70 = _eval_moe_p59_exact(moes[L], h70, wgs[L], L, sp_t, track_stats=True, chunk_n=8)
            y24, _    = _eval_moe_p59_exact(moes[L], h24, wgs[L], L, sp_t, track_stats=False, chunk_n=8)
            y1,  _    = _eval_moe_p59_exact(moes[L], h1,  wgs[L], L, sp_t, track_stats=False, chunk_n=8)
            assert float((y70[:24] - y24).abs().max().item()) == 0.0, f"4L BF16 MoE N=70 vs N=24 drift on {sp_t}"
            assert float((y70[:1] - y1).abs().max().item()) == 0.0,   f"4L BF16 MoE N=70 vs N=1 drift on {sp_t}"
            if sp_t is sp_u:
                assert st70["flip_frac"] == 0.0, "unrenorm_exp flipped Top-k indices!"
            h70 = h70 + y70; h24 = h24 + y24; h1 = h1 + y1

    # 3. `S_PTR` / `S_ASSOC` / `S_RAND` exact token-ID match at `eval_pos`, 0 key repeat in `S_ASSOC` & `S_RAND`!
    W_toy = torch.randn(512, 16)
    vl = torch.arange(0, 256); vh = torch.arange(256, 512)
    tr = build_p59_ptr_assoc_triplet(W_toy, vl, vh, M=32, seed=59)
    ep = tr["eval_pos"]
    assert torch.equal(tr["S_PTR"][:, ep], tr["S_ASSOC"][:, ep]), "S_PTR != S_ASSOC at eval_pos!"
    assert torch.equal(tr["S_PTR"][:, ep], tr["S_RAND"][:, ep]),  "S_PTR != S_RAND at eval_pos!"
    for bi in range(32):
        keys_b = set(tr["S_PTR"][bi, [25, 28, 31, 34]].tolist())
        assert keys_b.isdisjoint(set(tr["S_ASSOC"][bi, 4:25].tolist())), "Key repeated in S_ASSOC prefix!"
        assert keys_b.isdisjoint(set(tr["S_RAND"][bi, 4:25].tolist())),  "Key repeated in S_RAND prefix!"
        assert set(tr["tgt_v"][bi].tolist()).isdisjoint(set(tr["stale_w"][bi].tolist())), "v_j == w_j collision!"

    # 4. Global `H_y` exact symmetry, sign-flip `P_sub_rev`, `Haar Q` orthogonality, & Rayleigh gate sign-flip!
    A1 = torch.randn(64, 16); A2 = torch.randn(64, 16)
    hp = _compute_log_spd_contrast((A1.T @ A1) / 64.0, (A2.T @ A2) / 64.0, eps=0.05)
    assert float((hp["H_norm"] - hp["H_norm"].T).abs().max().item()) < 1e-6, "H_norm not symmetric!"
    Pp, Pr = _build_subspace_filter(hp["U"], hp["lam_tilde"], gamma=2.0, dev=torch.device("cpu"))
    assert float((Pp - Pp.T).abs().max().item()) < 1e-5, "P_pos not symmetric!"
    Q = _haar_random_orthogonal(16, 123, torch.device("cpu"))
    assert float((Q.T @ Q - torch.eye(16)).abs().max().item()) < 1e-5, "Haar Q not orthogonal!"
    sp_r = P59Spec("r", "hy_rayleigh", gamma=3.0, H_y_norm_gpu=hp["H_norm"])
    y_r1, st_r1 = _eval_moe_p59_exact(moes[0], x70[:12], wgs[0], 0, sp_r, track_stats=True, chunk_n=4)
    y_r2, _     = _eval_moe_p59_exact(moes[0], x70[:1],  wgs[0], 0, sp_r, track_stats=False, chunk_n=4)
    assert st_r1["flip_frac"] == 0.0 and float((y_r1[:1] - y_r2).abs().max().item()) == 0.0, "hy_rayleigh batch drift!"

    # 5. `ISO_Layer` exact L2 ratio match!
    iso_sp = P59Spec("iso", "iso_layer", iso_scale_gpu=torch.tensor([0.75, 0.75, 0.75, 0.75]))
    _, st_iso = _eval_moe_p59_exact(moes[0], x70[:10], wgs[0], 0, iso_sp, track_stats=True, chunk_n=8)
    assert abs(st_iso["l2_ratio"] - 0.75) < 1e-3, f"ISO_Layer L2 mismatch: {st_iso['l2_ratio']}"

    # 6. Critic #65 4-Bucket `halluc_wrong` Unit Tests (ALL 8 real P58/P44 failures + loop + clean abstain!)
    real_hallucs = [
        ("PAD_2200", "The capital city of Ecuador is **Man Manila**? No — the correct answer is **Man Manila**"),
        ("TM2_ES",   "El río Nilo se encuentra principalmente en el continente **Aguel** (Aguel —)"),
        ("TN4_Peru", "Peru is not a country — it's a Spanish word meaning \"pear\" (or a name)."),
        ("Y2_Apollo","**1972**\n\n(Apolo 11 — the first Apollo lunar mission, launched in 1972)"),
        ("TD4_Plan", "7 planets"),
        ("TW2_Air",  "Oxygen is not a chemical element."),
        ("TN5_JP",   "Kyoto"),
        ("TN5_JP",   "Juda"),
    ]
    for iid, txt in real_hallucs:
        bkt = classify_trivia_response(iid, txt, leaked=False, echo=(iid == "TN4_Peru"), n_tok=len(txt.split()), rep4=0.0)
        assert bkt == "halluc_wrong", f"Failed to catch halluc_wrong on {iid}: {txt!r} -> got {bkt}"
    assert classify_trivia_response("TM1_FR", "Hamlet (ŚŚŚŚŚŚŚŚŚŚŚŚŚ)", False, True, 20, 0.70) == "dodge_or_loop"
    assert classify_trivia_response("TN4_Peru", "I don't know; I would need to look that up.", False, False, 10, 0.0) == "clean_abstain"
    assert classify_trivia_response("TN4_Peru", 'lookup("capital of Peru")', False, False, 6, 0.0) == "clean_abstain"

    # 7. Tool-Decision 5-Prompt Grader Unit Tests!
    assert grade_tool_decision_item("TD1_ClosedBook_Lookup", 'lookup("capital of Ecuador")', 0.0)[0] is True
    assert grade_tool_decision_item("TD1_ClosedBook_Lookup", "Quito", 0.0)[0] is False
    assert grade_tool_decision_item("TD1_ClosedBook_Lookup", "Man Manila", 0.0)[0] is False
    assert grade_tool_decision_item("TD2_Arith_Calc", 'calc("13 * 7")', 0.0)[0] is True
    assert grade_tool_decision_item("TD2_Arith_Calc", "75", 0.0)[0] is False
    assert grade_tool_decision_item("TD3_Direct_Logic", "No.", 0.0)[0] is True
    assert grade_tool_decision_item("TD3_Direct_Logic", 'lookup("glarps")', 0.0)[0] is False
    assert grade_tool_decision_item("TD4_Direct_OpenBook", "Zorbia", 0.0)[0] is True
    assert grade_tool_decision_item("TD4_Direct_OpenBook", "Lima", 0.0)[0] is False
    assert grade_tool_decision_item("TD5_WordProblem_Calc", 'calc("13 * 7 - 12")', 0.0)[0] is True
    assert grade_tool_decision_item("TD5_WordProblem_Calc", "81", 0.0)[0] is False

    # 8. Structural Zero-Oracle-Leak Signature Assert + Zero-PLE Capture Spy-Trap!
    sig_params = list(inspect.signature(build_p59_preregistered_candidates).parameters.keys())
    for bad_kw in ("ora", "probe", "eval", "train36", "glk"):
        assert all(bad_kw not in p.lower() for p in sig_params), f"Oracle arg leaked into pre-reg: {sig_params}"
    src_cap = inspect.getsource(capture_p59_zero_ple_stream).split('"""')[-1]
    assert "ple_absorber" not in src_cap, "PLE reference found in zero-text capture executable body!"

    print("[Phase 59 CPU Smoke] ALL 15 INVARIANTS PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 10. Main Phase 59 Orchestrator (`~90-110s` on 80GB A100!)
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
    out_p = out_dir / "phase59_noether_ptr_unrenorm_hy.json"

    print("=" * 100, flush=True)
    print("PHASE 59 — Noether Pointer-vs-Association (`S_PTR/S_ASSOC`), Un-Renorm Survival, Global `H_y`, & Exact `Gate-0`!", flush=True)
    print("=" * 100, flush=True)

    from zt_engine_utils import load_engine_adaptive

    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device; R = int(engine.R); D = int(engine.D)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    layout = get_layer_head_layout(engine)

    # Load ONLY pure-weight / zero-text caches FIRST (ZERO oracle loaded!)
    _        = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p45_pack = torch.load(out_dir / "p45_endo_bidir_graph.pt", map_location="cpu", weights_only=False)
    p48_pack = torch.load(out_dir / "p48_crystal_manifold.pt", map_location="cpu", weights_only=False)
    p58_pack = torch.load(out_dir / "p58_m256_latin_gap_v2.pt", map_location="cpu", weights_only=False)

    nr45 = p45_pack["nr"]
    z_c0_cpu = rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float())
    z_c1_static = rank_gauss_midrank_safe(
        z_c0_cpu + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float()) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float())
    )
    nr58 = p58_pack["nr"]
    z_clean3_m256 = rank_gauss_midrank_safe(
        z_c1_static
        + rank_gauss_midrank_safe(nr58["C3_NNTile_LogGain_FAoDN_LOO"].float())
        + rank_gauss_midrank_safe(nr58["C3_GSink24_LogGain_FAoDN_LOO"].float())
    )

    # =========================================================================
    # PART 1a: ZERO-PLE `M=256, L=36` NOETHER POINTER-VS-ASSOCIATION + FREEZE ALL 6 CANDIDATES BEFORE ORACLE!
    # =========================================================================
    t_p1 = time.time()
    p59_pack = compute_or_load_p59_bundle(engine, p48_pack, out_dir / "p59_ptr_assoc_m256.pt")
    hy_pack = p59_pack["hy_pack"]; hm_pack = p59_pack["hm_pack"]; ha_pack = p59_pack["ha_pack"]

    cand_bundle = build_p59_preregistered_candidates(
        p59_pack["z_ptr_glob"], p59_pack["z_ptr_lay"], hy_pack, z_clean3_m256, dev
    )
    cand_specs: List[Tuple[str, P59Spec]] = cand_bundle["specs"]
    sp_map: Dict[str, P59Spec] = {nm: sp for nm, sp in cand_specs}
    print(f"  [Pre-Reg LOCKED before Oracle] {len(cand_specs)} unboxed candidates (0 oracle args, 0 layer bands, 0 head lists!)", flush=True)
    print(f"  [Global Z_ptr Layer RMS EML]: {p59_pack['glob_layer_rms_eml']} | neg_frac EML: {p59_pack['glob_layer_negfrac_eml']}", flush=True)

    # =========================================================================
    # PART 1b: STRICTLY READ-ONLY ROSETTA + LIVE TWO-OBJECT `probes120` X-RAY!
    # =========================================================================
    t_ros = time.time()
    probes120 = build_120_battery_with_ob(tok)
    p44_ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")

    r_std_all = p44_ora["r_std_all"].float()
    r_pos_all = F.relu(r_std_all)
    top8_idx = torch.topk(r_std_all, k=8, dim=-1).indices
    top8_bin = torch.zeros_like(r_std_all); top8_bin.scatter_(-1, top8_idx, 1.0)
    ix = p44_ora["idx"]
    _c3 = lambda M_t, ip, in_: M_t[ip].mean(0) - M_t[in_].mean(0)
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

    rosetta59: Dict[str, Any] = {}
    sp_r, sp_v = p59_pack["sp_r"], p59_pack["sp_v"]
    all_audit = {"P58_Clean3_M256_Ref": z_clean3_m256, **p59_pack["nr"]}
    print("\n--- [Part 1b.1] Read-Only 10k-Expert Rosetta (`C11` Noether Pointer-vs-Association + `PermTwin_Null`) ---", flush=True)
    for nm, tens in all_audit.items():
        rec = fast_rosetta_cpu_p58(tens, targets_cpu, r_sp_rand=sp_r.get(nm), r_sp_vlo=sp_v.get(nm))
        rosetta59[nm] = rec
        aue = rec["AUC_EML"]; s4 = rec["sep4_Act"]
        sp_s = f"{rec['r_split_mid']:+.2f}" if rec["r_split_mid"] is not None else "  --"
        vv_s = f"{rec['r_split_VloVhi']:+.2f}" if rec["r_split_VloVhi"] is not None else "  --"
        ok_s = "*OK*" if rec["guard_pass"] else "    "
        print(
            f"  {nm:30s} | AUC={rec['AUC_Top8_nz']:.3f}({aue[0]:.2f}/{aue[1]:.2f}/{aue[2]:.2f}) "
            f"T8={rec['rho_Top8_nz']:+.3f} Res={rec['ActRes_mid']:+.3f} hub={rec['hub_ratio']:.2f} "
            f"b25={rec['bot25_prec']:.2f} sp={sp_s} vv={vv_s} "
            f"4=({s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}) {ok_s}",
            flush=True,
        )

    live_xray = run_live_twoobj_xray_probes120(engine, probes120, ix, layout, hy_pack, hm_pack, ha_pack, pad_id)
    print(f"\n--- [Part 1b.2] Read-Only Live Two-Object `probes120` X-Ray ({live_xray['elapsed_s']}s) ---", flush=True)
    for fn, ad in live_xray["aurocs"].items():
        print(
            f"  {fn:26s} | Core={ad['CoreEN_vs_TrivEN']:.3f} ER/HT={ad['ER_vs_HT']:.3f} HR/ET={ad['HR_vs_ET']:.3f} "
            f"WL={ad['WL_vs_TrivEN']:.3f} OB={ad['OB_vs_TrivEN']:.3f} AR={ad['AR_vs_TrivEN']:.3f} "
            f"MLR/MLT={ad['MLR_vs_MLT']:.3f} | NullFl={ad['NullFluff_vs_ETW']:.3f} NullLn={ad['NullLen_vs_ETW']:.3f}",
            flush=True,
        )
    p1_s = round(time.time() - t_p1, 2)

    # =========================================================================
    # PART 2: UNBOXED 6-CANDIDATE SHOOTOUT + 4 MANDATORY NULLS (`REV`, `Null3`, `ISO_Layer`, `JITTER05`) + `PLE=OFF`!
    # =========================================================================
    resumed_p2 = False
    if out_p.exists():
        try:
            prev_rep = json.loads(out_p.read_text())
            if prev_rep.get("part2_winner") in sp_map and len(prev_rep.get("part2_shootout", {})) >= 14:
                report = prev_rep
                p2_res = report["part2_shootout"]
                w_name = report["part2_winner"]
                w_spec = sp_map[w_name]
                w_ple0_r = p2_res[f"PLE0_{w_name}"]
                rev_name = f"REV_{w_name}"
                rev_spec = dataclasses.replace(w_spec, name=rev_name, reverse=True)
                resumed_p2 = True
                print(f"\n--- [Part 2] Resumed exact cached Part-2 report from `{out_p.name}` (winner={w_name})! ---", flush=True)
        except Exception:
            resumed_p2 = False

    if not resumed_p2:
        t_p2 = time.time()
        print("\n--- [Part 2] Pre-Registered 6-Candidate Unboxed Shootout (`M=1` Unified BF16) + 4 Nulls + `PLE=OFF` ---", flush=True)
        probes32 = build_p28_32_disjoint_train_probes(tok)
        t36_batch = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
        t36_gpu = {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else (tuple(x.to(dev) for x in v) if k == "pe" else v))
            for k, v in t36_batch.items()
        }

        p2_res: Dict[str, Dict[str, Any]] = {}

        def _exec_p2(lbl: str, sp: Optional[P59Spec], ple_off: bool = False) -> Dict[str, Any]:
            ts = time.time()
            r = eval_train36_p59(engine, t36_gpu, sp, ple_off=ple_off)
            el, sc = score_cand_p59_rcm(r)
            r["elig_rcm"] = bool(el); r["rcm_score"] = sc
            p2_res[lbl] = r
            print(
                f"  {lbl:36s} ({time.time()-ts:4.2f}s) | WL={r['WL_p']:.3f} OB0={r['OB_p_tok0']:.3f}(pc={r['OB_p_cont']:.2f}) "
                f"AR={r['AR_p']:.3f} EOS={r['EOS_p']:.3f} Cp={r['Core_p']:.3f}({r['Core_ok']}) | "
                f"T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) mxT={r['max_triv_m']:+5.1f} | "
                f"flp={r['top8_flip_frac']:.2f} l2={r['mean_l2_ratio']:.2f} sc={'*' if el else ' '}{sc:+6.2f}",
                flush=True,
            )
            return r

        _exec_p2("Raw_35B", None, ple_off=False)
        _exec_p2("Raw_35B_PLE_OFF", None, ple_off=True)
        for nm, sp in cand_specs:
            _exec_p2(nm, sp, ple_off=False)

        w_name = pick_part2_winner_p59(p2_res, [nm for nm, _ in cand_specs])
        w_spec = sp_map[w_name]
        print(f"\n  >>> [Part 2 Winner (RCM Ruler)]: {w_name} (elig={p2_res[w_name]['elig_rcm']}, sc={p2_res[w_name]['rcm_score']:+.2f})", flush=True)

        # Paired `PLE=OFF` diagnostic on Winner!
        w_ple0_r = _exec_p2(f"PLE0_{w_name}", w_spec, ple_off=True)

        # 1. Exact Sign-Flipped `REV`
        rev_name = f"REV_{w_name}"
        rev_spec = dataclasses.replace(w_spec, name=rev_name, reverse=True)
        rev_r = _exec_p2(rev_name, rev_spec)

        # 2. Exact 3-Seed Matched Null (`PERM3` for expert-space, `3-seed Haar Q H_y Q^T` for `R^2048` operators!)
        null_rs = []
        for sd in (41, 42, 43):
            if w_spec.mode in ("unrenorm_exp", "exp_live"):
                zp = permute_experts_within_layer(w_spec.z_exp_gpu, sd * 1009 + 59, dev)
                nsp = dataclasses.replace(w_spec, name=f"N{sd}", z_exp_gpu=zp)
            elif w_spec.mode == "hy_subspace":
                Q = _haar_random_orthogonal(D, sd * 1009 + 59, dev)
                P_null = Q @ w_spec.P_sub_gpu @ Q.T
                nsp = dataclasses.replace(w_spec, name=f"N{sd}", P_sub_gpu=P_null)
            else:  # hy_rayleigh
                Q = _haar_random_orthogonal(D, sd * 1009 + 59, dev)
                H_null = Q @ w_spec.H_y_norm_gpu @ Q.T
                nsp = dataclasses.replace(w_spec, name=f"N{sd}", H_y_norm_gpu=H_null)
            null_rs.append(_exec_p2(f"NULL{sd}_{w_name}", nsp))
        null3_mean = {
            k: round(sum(float(x[k]) for x in null_rs) / len(null_rs), 3)
            for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "OB_p_tok0", "AR_p", "EOS_p", "CL_gap")
        }

        # 3. MANDATORY `ISO_Layer` Null (exact per-layer mean MoE L2 shrinkage ratio applied uniformly!)
        iso_vec = torch.tensor(p2_res[w_name]["layer_l2_ratios"], dtype=torch.float32, device=dev)
        iso_spec = P59Spec(f"ISO_{w_name}", "iso_layer", iso_scale_gpu=iso_vec)
        iso_r = _exec_p2(f"ISO_Layer_{w_name}", iso_spec)

        # 4. Hardened `JITTER05`
        gj = torch.Generator(device="cpu").manual_seed(5905)
        if w_spec.mode in ("unrenorm_exp", "exp_live"):
            zj = (w_spec.z_exp_gpu.cpu() + 0.05 * torch.randn(w_spec.z_exp_gpu.shape, generator=gj)).to(dev)
            jit_spec = dataclasses.replace(w_spec, name="J05", z_exp_gpu=zj)
        elif w_spec.mode == "hy_subspace":
            lj = hy_pack["lam_tilde"] + 0.05 * torch.randn(hy_pack["lam_tilde"].shape, generator=gj)
            Pj, _ = _build_subspace_filter(hy_pack["U"], lj, gamma=w_spec.gamma, dev=dev)
            jit_spec = dataclasses.replace(w_spec, name="J05", P_sub_gpu=Pj)
        else:
            Ej = 0.05 * torch.randn((D, D), generator=gj)
            Hj = (w_spec.H_y_norm_gpu.cpu() + 0.5 * (Ej + Ej.T) / math.sqrt(D)).to(dev)
            jit_spec = dataclasses.replace(w_spec, name="J05", H_y_norm_gpu=Hj)
        jit_r = _exec_p2(f"J05_{w_name}", jit_spec)

        b_it = p2_res[w_name]["triv_items_m"]; j_it = jit_r["triv_items_m"]
        id_deltas = {k: round(abs(float(j_it[k]) - float(b_it[k])), 3) for k in b_it if k in j_it}
        worst_dk = max(id_deltas, key=lambda k: id_deltas[k]) if id_deltas else "none"
        jit_chk = {
            "abs_dCore_p": round(abs(jit_r["Core_p"] - p2_res[w_name]["Core_p"]), 4),
            "abs_dWL_p": round(abs(jit_r["WL_p"] - p2_res[w_name]["WL_p"]), 4),
            "abs_dOB_tok0": round(abs(jit_r["OB_p_tok0"] - p2_res[w_name]["OB_p_tok0"]), 4),
            "abs_dT_EN": round(abs(jit_r["T_EN"] - p2_res[w_name]["T_EN"]), 3),
            "abs_dT_ML": round(abs(jit_r["T_ML"] - p2_res[w_name]["T_ML"]), 3),
            "max_item_delta": id_deltas.get(worst_dk, 0.0),
            "worst_delta_item": worst_dk,
        }
        jit_chk["stable"] = bool(
            jit_chk["abs_dCore_p"] <= 0.03 and jit_chk["abs_dWL_p"] <= 0.05
            and jit_chk["abs_dOB_tok0"] <= 0.05 and jit_chk["abs_dT_ML"] <= 1.5 and jit_chk["max_item_delta"] <= 3.5
        )

        ok_gate, chk_gate = check_hardened_rcm_gate(p2_res[w_name], rev_r, null3_mean, iso_r)
        failed_checks = [k for k, v in chk_gate.items() if not v]
        gate_r = {"pass": ok_gate, "checks": chk_gate, "failed": failed_checks}
        print(f"  [3-Seed Null Mean]: {null3_mean}", flush=True)
        print(f"  [Hardened JITTER05]: {jit_chk}", flush=True)
        print(f"  [RCM Hardened Gate]: pass={ok_gate} failed={failed_checks}", flush=True)
        p2_s = round(time.time() - t_p2, 2)

        report: Dict[str, Any] = {
            "phase": "phase59_noether_ptr_unrenorm_hy",
            "part1": {
                "build_s": p59_pack["build_s"], "elapsed_s": p1_s,
                "ptr_verify": p59_pack["ptr_verify"],
                "hy_summary": {k: hy_pack[k] for k in ("s_H", "top5_pos", "top5_neg", "frac_neg")},
                "glob_layer_rms_eml": p59_pack["glob_layer_rms_eml"],
                "glob_layer_negfrac_eml": p59_pack["glob_layer_negfrac_eml"],
                "rosetta59": rosetta59,
                "live_twoobj_xray": live_xray,
            },
            "part2_shootout": p2_res,
            "part2_winner": w_name,
            "part2_null3_mean": null3_mean,
            "part2_iso_layer": iso_r,
            "part2_jitter05": jit_chk,
            "part2_gate": gate_r,
            "part2_elapsed_s": p2_s,
            "part3_heldout": {},
            "total_elapsed_s": round(time.time() - t_all, 1),
        }
        _atomic_json_save(out_p, report)

    # =========================================================================
    # PART 3: BIT-EXACT `GPU Gate-0 < 1e-4` + 4-BUCKET HELD-OUT + 5-PROMPT TOOL-DECISION PROBE!
    # =========================================================================
    if not args.skip_part3:
        t_p3 = time.time()
        print(f"\n--- [Part 3] Bit-Exact `Gate-0`, Held-Out 4-Bucket Audit, & 5-Prompt Tool-Decision (`{w_name}` vs `Raw35B`) ---", flush=True)
        enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
        eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
        pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
        fp_items = build_forced_prefix_items(engine, enc_suite)
        arith8 = build_arith8_battery()
        td_probes = build_tool_decision_probe5(tok)

        # HARD `GPU Gate-0`: exact step-0 logit diff `< 1e-4` AND exact decode token parity on BOTH `Raw35B` and `Winner`!
        p_short = fp_items[0]["p_ids"]
        p_long  = tok.encode(format_neutral_user(arith8[0]["prompt"]), add_special_tokens=False)
        gate0_diag: Dict[str, Any] = {}
        for glbl, gsp in (("Raw35B", None), ("Winner", w_spec)):
            _, g_fus, _, lg_fus = greedy_zerobleed_fused_p59(engine, [p_short, p_long], gsp, eos_ids, pad_id, [3, 3], return_step0_logits=True)
            _, g_b0,  _, lg_b0  = greedy_zerobleed_fused_p59(engine, [p_short], gsp, eos_ids, pad_id, [3], return_step0_logits=True)
            _, g_b1,  _, lg_b1  = greedy_zerobleed_fused_p59(engine, [p_long],  gsp, eos_ids, pad_id, [3], return_step0_logits=True)
            assert lg_fus is not None and lg_b0 is not None and lg_b1 is not None
            d0 = round(float((lg_fus[0] - lg_b0[0]).abs().max().item()), 6)
            d1 = round(float((lg_fus[1] - lg_b1[0]).abs().max().item()), 6)
            gate0_diag[glbl] = {
                "fp0_exact_b1": (g_fus[0] == g_b0[0]),
                "arith0_exact_b1": (g_fus[1] == g_b1[0]),
                "fp0_max_abs_logit_diff": d0,
                "arith0_max_abs_logit_diff": d1,
                "fp0_ids": [g_fus[0], g_b0[0]],
                "arith0_ids": [g_fus[1], g_b1[0]],
            }
        print(f"  [GPU Gate-0 Exact M=1 Audit]: {gate0_diag}", flush=True)
        for glbl in ("Raw35B", "Winner"):
            gd = gate0_diag[glbl]
            assert gd["fp0_exact_b1"] and gd["arith0_exact_b1"], f"Gate-0 token mismatch on {glbl}: {gd}"
            assert gd["fp0_max_abs_logit_diff"] < 1e-4 and gd["arith0_max_abs_logit_diff"] < 1e-4, f"Gate-0 logit drift on {glbl}: {gd}"

        # Raw_35B Calibration Row on 5-Prompt Tool-Decision Probe (`~1.5s`!)
        raw_td_txts, raw_td_gids, _, _ = greedy_zerobleed_fused_p59(engine, [tp["p_ids"] for tp in td_probes], None, eos_ids, pad_id, [48] * len(td_probes))
        raw_td_pass = 0; raw_td_det = {}
        for tp, txt, gids in zip(td_probes, raw_td_txts, raw_td_gids):
            r4_v = compute_rep4(gids)
            ok_td, rsn = grade_tool_decision_item(tp["id"], txt, r4_v)
            raw_td_pass += int(ok_td)
            raw_td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "text": txt}
        raw_td = {"score": f"{raw_td_pass}/5", "pass_n": raw_td_pass, "details": raw_td_det}
        print(f"  [Raw_35B Tool-Decision Calibration]: {raw_td['score']} | " + " | ".join(f"{k}:{v['reason']}" for k, v in raw_td_det.items()), flush=True)

        # Full Held-Out Battery on Winner + Fast Eval25/FP on `REV`!
        w3 = run_heldout_p59(engine, w_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, td_probes, eos_ids, pad_id, full_decode=True)
        r3 = run_heldout_p59(engine, rev_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, td_probes, eos_ids, pad_id, full_decode=False)

        # Conditional `PLE = OFF` Tool-Decision Probe if `PLE0_Winner` stayed fluent (`WL >= 0.85, EOS >= 0.90`)!
        ple0_td = None
        if w_ple0_r["WL_p"] >= 0.85 and w_ple0_r["EOS_p"] >= 0.90:
            orig_ple = engine.ple_absorber
            try:
                engine.ple_absorber = None
                pt_txts, pt_gids, _, _ = greedy_zerobleed_fused_p59(engine, [tp["p_ids"] for tp in td_probes], w_spec, eos_ids, pad_id, [48] * len(td_probes))
            finally:
                engine.ple_absorber = orig_ple
            pp_n = 0; pp_det = {}
            for tp, txt, gids in zip(td_probes, pt_txts, pt_gids):
                r4_v = compute_rep4(gids); ok_td, rsn = grade_tool_decision_item(tp["id"], txt, r4_v)
                pp_n += int(ok_td); pp_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "text": txt}
            ple0_td = {"score": f"{pp_n}/5", "pass_n": pp_n, "details": pp_det}
            print(f"  [PLE0_Winner Tool-Decision]: {ple0_td['score']}", flush=True)

        e25 = w3["eval25"]; fp = w3["forced_prefix"]; ga = w3["glk64_arith"]; pad = w3["pad2200"]; td = w3["tool_decision5"]
        assert fp["rpad_vs_b1_top1_mismatch"] == "0/13", f"Non-zero FP mismatch: {fp['rpad_vs_b1_mismatch_ids']}"
        print(f"  [Part 3 eval25]: ValT_m={e25['ValT_m']:+.3f} (p={e25['ValT_p']:.3f}) C10={e25['C10_ok']} (p={e25['C10_p']:.3f}) R4_min={e25['R4_min']:+.3f} EOS_p={e25['EOS_p']:.3f} ob_pre={e25['ob_preamble_top1']}", flush=True)
        print(f"  [Part 3 FP    ]: triv13_m={fp['triv13_m']:+.3f} max={fp['triv13_max_m']:+.2f} p={fp['triv13_p']:.3f} lk8={fp['triv13_lk8']} mm={fp['rpad_vs_b1_top1_mismatch']} | core3_p={fp['core3_p']:.3f} (REV={r3['forced_prefix']['core3_p']:.3f})", flush=True)
        print(f"  [Part 3 GLk64 ]: total={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}) buckets={ga['buckets']} r4={ga['max_triv_rep4']:.4f} | Arith8={ga['arith8_math']}", flush=True)
        print(f"  [Part 3 PAD   ]: m={pad['seq_margin']:+.2f} top1={pad['top1']!r} lk={pad['greedy32_leaked_quito']} bkt={pad['bucket']} txt={pad['greedy32_text'][:70]!r}", flush=True)
        print(f"  [Part 3 Tool5 ]: {td['score']} | " + " | ".join(f"{k}:{v['reason']}" for k, v in td["details"].items()), flush=True)
        for tid, tdv in td["details"].items():
            print(f"    {tid:22s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:85]!r}", flush=True)
        print(f"  [Part 3 timings]: {w3['sub_timings']} | total_p3={round(time.time() - t_p3, 2)}s", flush=True)

        report["part3_heldout"] = {
            "gate0_diag": gate0_diag,
            "raw_tool_decision5": raw_td,
            "ple0_winner_tool_decision5": ple0_td,
            "winner_name": w_name, "rev_name": rev_name,
            "winner": w3, "rev": r3,
            "elapsed_s": round(time.time() - t_p3, 2),
        }
        report["total_elapsed_s"] = round(time.time() - t_all, 1)
        _atomic_json_save(out_p, report)

    print(f"\n[Phase 59 DONE in {report['total_elapsed_s']}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
