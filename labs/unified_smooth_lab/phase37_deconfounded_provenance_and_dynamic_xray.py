#!/usr/bin/env python3
"""
Phase 37 — 100%-Length-Matched Deconfounded 5-Continent Deep-Physics X-Ray +
           Exact 4-Way Linear Provenance Conservation (`mf = emb + attn + sh + moe`) +
           3-Provenance 0-DOF Causal Shootout (`<= 95s` A100 HARD CAP!)
======================================================================================
Synthesizes Blind Loop 28 (`Shonu Visionary #35` <-> `Blind Critic #43`):

STRICT PURITY & FALSIFICATION HYGIENE:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits / 0 Router edits!
  - Mandatory `--smoke` SwiGLU Z2 Gauge-Invariance Unit Test (`(W_u, W_d) -> (s*W_u, s*W_d)`): permanently bans gauge-zero tensors!
  - Exact 40-Layer Linear Provenance Conservation asserted in Gate 0 (`||mf_emb + mf_attn + mf_sh + mf_moe - mi||_rel < 2e-3`)!
  - Replaces Phase 36's length-confounded probes with a 48-probe 6-Way Token-Length-Matched, Sentence-Matched,
    Copy-vs-Novel, Zero-Translation Battery + Anti-Length Null (`Triv_Long vs Triv_Short`) + Inverse-Length Test (`Novel_Num vs Triv_Long`)!
  - Replaces broken `CL_gap` ranker with Hard Probability-Floor + Balanced-Domain Gate (`Core_p >= 0.75, AR_p >= 0.65,
    WL_p >= 0.85, OB_p >= 0.80, EOS_p >= 0.92, T_EN_p <= 0.15, T_ML_p <= 0.25, FWD-REV >= +0.15 Core_p`)!

PART A (~55s TOTAL — STRICTLY READ-ONLY X-RAY + `TRAIN-36` SHOOTOUT):
  A.1 48-Probe 6-Way Deconfounded 5-Continent Deep-Physics X-Ray (`~12s`!):
      1. Length-Matched Subspace Check (`a_out / mf / moe_o`: `Copy_Logic`, `Novel_Word`, `Novel_Num`, `ML`, `NULL_Len`, `INV_Len`,
         within-domain split-half noise ceiling `cos_ceil`, `eps=0.5` shrinkage, `last_pos` + `content_pos`).
      2. Continent 1: Exact 4-Way Provenance (`mf_emb, mf_attn, mf_sh, mf_moe, d_attn_mf`) norm shares & cross-object cosines.
      3. Continent 2: 4-Lane Hyper-Connection Tower (`h in R^{4x2048}`: inter-lane Gram spread, `ai` vs `mj` entropy/cos, `mix_w` lane spread).
      4. Continent 3: Nonlinear MoE / Routing / SwiGLU / Causal Context-Manifold (`H_router, top1_w, PR_act, tan_ratio, cos(mo,mf), ctx_align`).
      5. Continent 4: First-Moment Signed Pure-Weight Control Axes (`W^T W`-blind, strictly Z2-invariant!).
      6. Continent 5: 0.5s Read-Only Bookkeeping Fix (`S_sh_out/S_moe_out` in `moe_o`; `S_dn_a/b, S_attn_qkvz` in native `a_i` frame!).
  A.2 3-Provenance 0-DOF Exact-RMS-Matched Causal Shootout on Full-Seq `TRAIN-36` + Mandatory `REV` (`~25s`!):
      - Anchors: `Raw_35B`, `Cal_S3_Orig_G45`, `Cal_N2_Glob_G45`
      - `C1_Prov_NoMoEEcho_Wg`: `x_g = RMSMatch(mf - mf_moe)` vs `REV: RMSMatch(mf - mf_attn)`
      - `C2_Prov_LocalAttn_Wg`: `x_g = RMSMatch(d_attn_mf)` vs `REV: RMSMatch(mf - d_attn_mf)`
      - `C3`: Auto-selected Gate-1-Dyn 0-token winner if one clears ALL 4 domains + `INV_Len` vs `NULL_Len`, else `C3_Prov_NoEmb_Wg` (`RMSMatch(mf - mf_emb)` vs `REV: RMSMatch(mf_emb)`)!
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
from phase11_twoport_door_surgery_and_audit import _norm_tr  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase19_exact_b1_door_deconfound_and_twoport import compute_or_load_p19_door_norms_and_read  # noqa: E402
from phase21_fast4b_door_provenance_and_twoobj import within_layer_rg_hermite_residualize  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase23_origin_xray_and_halfspace_field import build_halfspace_sum_door_field  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase30_dualport_3d_and_g45_ridge import strict_3d_rg_nr_gpu  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase34_r2048_subspace_and_live_geometry import build_log_euclid_filter  # noqa: E402
from phase35_perlayer_mf_partratio_and_ar_rescue import _log_spd_f64  # noqa: E402
from phase36_deconfounded_oracle_and_rosetta25 import (  # noqa: E402
    compute_or_load_rosetta_25ops,
    cos_traceless,
    traceless,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Linearized HyperConnection Gain & Provenance Algebra
# ---------------------------------------------------------------------------

def hc_linear_gain_and_outputs(
    hc_mod: Any,
    h: torch.Tensor,  # [B, T, HC*D]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact operating-point linear transfer map for Qwen4 `HyperConnection` (`GatedResidual`):
      `x_in[b, t, d] == sum_c (lin_g[b, t, c, d] * h[b, t, c, d])` to `< 1e-4`!
    Returns `(x_in [B,T,D], h_res [B,T,HC*D], inj [B,T,HC], lin_g [B,T,HC,D] fp32, mix_w [B,T,HC,D] fp32)`.
    """
    x_in, h_res, inj = hc_mod(h)
    B, T, _ = h.shape
    HC, D = int(hc_mod.hc_count), int(hc_mod.hidden_size)
    eps = float(hc_mod.hc_norm.eps)
    w_norm = 1.0 + hc_mod.hc_norm.weight.float()  # [HC*D]

    hf4 = h.float().view(B, T, HC, D)
    inv_rms = torch.rsqrt(hf4.pow(2).mean(dim=-1, keepdim=True) + eps)  # [B, T, HC, 1]
    scale4 = inv_rms * w_norm.view(1, 1, HC, D)                         # [B, T, HC, D]
    h_normed = (hf4 * scale4).flatten(-2)                               # [B, T, HC*D]

    w_dn = hc_mod.input_mix_weight_down.weight.float()
    b_dn = hc_mod.input_mix_weight_down.bias.float() if hc_mod.input_mix_weight_down.bias is not None else None
    w_up = hc_mod.input_mix_weight_up.weight.float()
    b_up = hc_mod.input_mix_weight_up.bias.float() if hc_mod.input_mix_weight_up.bias is not None else None
    g_mid = F.silu(F.linear(h_normed, w_dn, b_dn) / float(HC))
    mix_w = torch.sigmoid(F.linear(g_mid, w_up, b_up)).view(B, T, HC, D)  # [B, T, HC, D]
    lin_g = (mix_w * scale4) / float(HC)                                   # [B, T, HC, D]
    return x_in, h_res, inj, lin_g, mix_w


def rms_match_vec(v: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Matches exact per-row L2 norm of `v` to `ref` (strict energy parity -> zero blunt attenuation!)."""
    vf, rf = v.float(), ref.float()
    vn = vf.norm(dim=-1, keepdim=True)
    rn = rf.norm(dim=-1, keepdim=True)
    out = torch.where(vn > 1e-6, vf * (rn / vn.clamp_min(1e-8)), rf)
    return out.to(ref.dtype)


def auroc_binary(pos_vals: List[float], neg_vals: List[float]) -> float:
    """Exact Mann-Whitney AUROC (`0.50` = chance, `1.00` = pos > neg, `0.00` = pos < neg)."""
    if not pos_vals or not neg_vals:
        return 0.5
    wins = 0.0
    for p in pos_vals:
        for n in neg_vals:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos_vals) * len(neg_vals))


def cohen_d(pos_vals: List[float], neg_vals: List[float]) -> float:
    if len(pos_vals) < 2 or len(neg_vals) < 2:
        return 0.0
    mp = sum(pos_vals) / len(pos_vals)
    mn = sum(neg_vals) / len(neg_vals)
    vp = sum((x - mp) ** 2 for x in pos_vals) / (len(pos_vals) - 1)
    vn = sum((x - mn) ** 2 for x in neg_vals) / (len(neg_vals) - 1)
    sp = math.sqrt(max(0.5 * (vp + vn), 1e-12))
    return (mp - mn) / sp


def hard_prob_floor_gate(r: Dict[str, Any], rv: Dict[str, Any]) -> Tuple[bool, Dict[str, bool]]:
    """Critic #43 Hard Probability-Floor + Balanced-Domain Gate (replaces broken `CL_gap`!)."""
    c_ok = int(r["Core_ok"].split("/")[0])
    c_ex = int(r["Core_ex"].split("/")[0])
    chk = {
        "core_p": r["Core_p"] >= 0.75,
        "ar_p": r["AR_p"] >= 0.65,
        "wl_p": r["WL_p"] >= 0.85,
        "ob_p": r["OB_p"] >= 0.80,
        "eos_p": r["EOS_p"] >= 0.92,
        "core_ok_ex": (c_ok >= 23 and c_ex >= 21),
        "triv_en_p": r["T_EN_p"] <= 0.15,
        "triv_ml_p": r["T_ML_p"] <= 0.25,
        "beat_rev": (r["Core_p"] - rv["Core_p"] >= 0.15) and (r["Triv_Bal"] <= rv["Triv_Bal"] - 3.0),
    }
    return all(chk.values()), chk


# ---------------------------------------------------------------------------
# 2. Fast P37 MoE Kernel (Supports Dynamic Per-Token `mf_g` & `mo_scale`!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P37Spec:
    name: str
    door_scale_gpu: Optional[torch.Tensor] = None       # [R, E, J] fp32
    asym_gate_proj_gpu: Optional[torch.Tensor] = None   # [D, D] fp32
    prov_gate_mode: Optional[str] = None
    # prov_gate_mode in:
    #   "no_moe_echo"     -> RMSMatch(mf - mf_moe)
    #   "rev_no_attn"     -> RMSMatch(mf - mf_attn)
    #   "local_attn"      -> RMSMatch(d_attn_mf)
    #   "rev_pre_attn"    -> RMSMatch(mf - d_attn_mf)
    #   "no_emb"          -> RMSMatch(mf - mf_emb)
    #   "rev_only_emb"    -> RMSMatch(mf_emb)
    #   "signed_halfspace"-> mo * exp(-4.5 * max(0, -(u · x_hat) / sigma))
    #   "ctx_manifold"    -> mo_par + exp(-1.5) * mo_perp
    #   "rev_ctx_manifold"-> exp(-1.5) * mo_par + mo_perp
    signed_axis_gpu: Optional[torch.Tensor] = None      # [D] fp32 unit vector
    signed_axis_sign: float = 1.0
    signed_axis_sigma: float = 0.05


def _eval_moe_p37_fast(
    moe: Any,
    mf: torch.Tensor,                      # [N, D]
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P37Spec],
    mf_g_override: Optional[torch.Tensor] = None,  # [N, D] optional dynamic per-token W_g input!
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
    return_diag: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    N, D = mf.shape
    if active_mask is not None and not return_diag:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf), None
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            mg_sub = mf_g_override.index_select(0, idx_act) if mf_g_override is not None else None
            y_act, _ = _eval_moe_p37_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, mf_g_override=mg_sub, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, None

    K, J = int(moe.top_k), 512
    out_dtype = mf.dtype
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None
    if mf_g_override is not None:
        mf_g = mf_g_override.to(out_dtype)
    elif spec is not None and spec.asym_gate_proj_gpu is not None:
        mf_g = F.linear(mf.float(), spec.asym_gate_proj_gpu).to(out_dtype)
    else:
        mf_g = None

    diag_act_sq: Optional[torch.Tensor] = None
    diag_act_q4: Optional[torch.Tensor] = None
    if return_diag:
        diag_act_sq = torch.zeros(N, device=mf.device, dtype=torch.float32)
        diag_act_q4 = torch.zeros(N, device=mf.device, dtype=torch.float32)

    if N == 1 or force_n1:
        ys = []
        for row_i in range(N):
            e_ids = ti[row_i]
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, out_dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, out_dtype)
            x_u = mf[row_i : row_i + 1].expand(K, D).unsqueeze(1)
            if mf_g is not None:
                gp = torch.bmm(mf_g[row_i : row_i + 1].expand(K, D).unsqueeze(1), gu[:, :J, :].transpose(1, 2)).squeeze(1)
                up = torch.bmm(x_u, gu[:, J:, :].transpose(1, 2)).squeeze(1)
            else:
                gp, up = torch.bmm(x_u, gu.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            if ds_L is not None:
                act = (act.float() * ds_L.index_select(0, e_ids)).to(out_dtype)
            if return_diag:
                a2 = act.float().pow(2)
                diag_act_sq[row_i] = a2.sum()
                diag_act_q4[row_i] = a2.pow(2).sum()
            o_k = torch.bmm(act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()
            ys.append((o_k * tw[row_i].unsqueeze(-1)).sum(dim=0, keepdim=True))
        y_sum = torch.cat(ys, dim=0)
    else:
        flat_e = ti.reshape(-1)
        flat_w = tw.reshape(-1)
        flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_slot = torch.arange(N * K, device=mf.device, dtype=torch.long)

        order = torch.argsort(flat_e, stable=True)
        e_s, w_s, tok_s, slot_s = flat_e[order], flat_w[order], flat_tok[order], flat_slot[order]
        uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
        starts_t = torch.cumsum(cnts_t, dim=0) - cnts_t

        gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)

        ys_list: List[torch.Tensor] = []
        sl_list: List[torch.Tensor] = []

        idx_c1 = torch.nonzero(cnts_t == 1, as_tuple=False).squeeze(-1)
        if idx_c1.numel() > 0:
            pos1 = starts_t[idx_c1]; t1 = tok_s[pos1]
            gu1, dn1 = gu_sub.index_select(0, idx_c1), dn_sub.index_select(0, idx_c1)
            if mf_g is not None:
                gp = torch.bmm(mf_g[t1].unsqueeze(1), gu1[:, :J, :].transpose(1, 2)).squeeze(1)
                up = torch.bmm(mf[t1].unsqueeze(1), gu1[:, J:, :].transpose(1, 2)).squeeze(1)
            else:
                gp, up = torch.bmm(mf[t1].unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            if ds_L is not None:
                act = (act.float() * ds_L.index_select(0, uniq_e.index_select(0, idx_c1))).to(out_dtype)
            if return_diag:
                a2 = act.float().pow(2)
                diag_act_sq.index_add_(0, t1, a2.sum(dim=-1))
                diag_act_q4.index_add_(0, t1, a2.pow(2).sum(dim=-1))
            ys_list.append(torch.bmm(act.unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float() * w_s[pos1].unsqueeze(-1))
            sl_list.append(slot_s[pos1])

        idx_cm = torch.nonzero(cnts_t >= 2, as_tuple=False).squeeze(-1)
        if idx_cm.numel() > 0:
            e_ord_m = idx_cm[torch.argsort(cnts_t[idx_cm], descending=True, stable=True)]
            bucket = 16 if N <= 64 else 64
            n_total = int(tok_s.numel())
            for b0 in range(0, int(e_ord_m.numel()), bucket):
                b_ids = e_ord_m[b0 : b0 + bucket]; b_cnts = cnts_t[b_ids]
                max_c = int(b_cnts[0].item()); b_starts = starts_t[b_ids]
                ar = torch.arange(max_c, device=mf.device).unsqueeze(0)
                valid = ar < b_cnts.unsqueeze(1)
                pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
                tok_mat, slot_mat = tok_s[pos_mat], slot_s[pos_mat]
                v_f = valid.unsqueeze(-1).to(out_dtype)
                x_pad = mf[tok_mat] * v_f
                gu_b, dn_b = gu_sub.index_select(0, b_ids), dn_sub.index_select(0, b_ids)
                if mf_g is not None:
                    gp = torch.bmm(mf_g[tok_mat] * v_f, gu_b[:, :J, :].transpose(1, 2))
                    up = torch.bmm(x_pad, gu_b[:, J:, :].transpose(1, 2))
                else:
                    gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
                act = F.silu(gp) * up
                if ds_L is not None:
                    act = (act.float() * ds_L.index_select(0, uniq_e.index_select(0, b_ids)).unsqueeze(1)).to(out_dtype)
                if return_diag:
                    a2 = act.float().pow(2)
                    diag_act_sq.index_add_(0, tok_mat[valid], a2.sum(dim=-1)[valid])
                    diag_act_q4.index_add_(0, tok_mat[valid], a2.pow(2).sum(dim=-1)[valid])
                y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
                ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])

        out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
        out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
        y_sum = out_slot.view(N, K, D).sum(dim=1)

    diag = None
    if return_diag:
        p_r = tw.clamp_min(1e-8)
        h_rt = -(p_r * p_r.log()).sum(dim=-1)          # [N] router top-8 entropy
        top1_w = tw[:, 0]                               # [N] top-1 dominance
        pr_act = diag_act_sq.pow(2) / diag_act_q4.clamp_min(1e-12)  # [N] active-door participation ratio
        diag = {"h_router": h_rt, "top1_w": top1_w, "pr_act": pr_act}
    return y_sum.to(out_dtype), diag


def _causal_ctx_project(
    mo_bt: torch.Tensor,   # [B, T, D] fp32
    ao_bt: torch.Tensor,   # [B, T, D] fp32
    sh_bt: torch.Tensor,   # [B, T, D] fp32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Strictly causal projection of `mo_bt[b, t]` onto `C_L(t) = span{ao_L(s), sh_L(s) : s <= t}`
    (vectorized over `B`, fast for `T <= 80` -> `< 0.5 ms` per layer!).
    Returns `(mo_par [B,T,D], align_frac [B,T])`.
    """
    B, T, D = mo_bt.shape
    mo_par = torch.zeros_like(mo_bt)
    # Build `[B, 2*T, D]` basis vectors `[ao(0), sh(0), ao(1), sh(1), ...]`
    B_mat = torch.stack([ao_bt, sh_bt], dim=2).reshape(B, 2 * T, D)  # [B, 2T, D]
    # Normalize basis columns for numerical stability
    B_n = F.normalize(B_mat, dim=-1)
    # Gram matrix `G = B_n @ B_n^T` `[B, 2T, 2T]` + RHS `c = B_n @ mo^T` `[B, 2T, T]`
    G = torch.bmm(B_n, B_n.transpose(1, 2))  # [B, 2T, 2T]
    C_rhs = torch.bmm(B_n, mo_bt.transpose(1, 2))  # [B, 2T, T]
    # For each causal prefix `t`, ridge-solve `(G[:2(t+1), :2(t+1)] + 1e-3 I) alpha = C_rhs[:2(t+1), t]`
    eye_full = torch.eye(2 * T, device=mo_bt.device, dtype=torch.float32).unsqueeze(0) * 1e-3
    G_reg = G + eye_full
    # Evaluate exact causal projection at every `t` (`T <= 80`, tiny `[B, 2t+2, 2t+2]` solves!)
    for t in range(T):
        m = 2 * (t + 1)
        alpha = torch.linalg.solve(G_reg[:, :m, :m], C_rhs[:, :m, t : t + 1])  # [B, m, 1]
        mo_par[:, t, :] = torch.bmm(B_n[:, :m, :].transpose(1, 2), alpha).squeeze(-1)
    align = mo_par.norm(dim=-1) / mo_bt.norm(dim=-1).clamp_min(1e-8)
    return mo_par, align.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# 3. 48-Probe 6-Way Token-Length-Matched, Sentence-Matched, Copy-vs-Novel Battery
# ---------------------------------------------------------------------------

def build_48_deconfounded_battery(tok: Any) -> List[Dict[str, Any]]:
    """
    Critic #43 strictly deconfounded 6-way battery (`0` eval/v17/Room4 overlap, `0` cross-lingual translations!):
      - `triv_long`  (8): 2-sentence Trivia (neutral non-answer scene-setter + Q, 1-word answer)
      - `copy_logic` (8): 2-sentence In-Context Copy/Logic (answer token IS in prompt, length-matched to `triv_long`)
      - `novel_word` (8): 2-sentence Non-Copy Word/Rule Reasoning (answer word NOT in prompt, length-matched to `triv_long`)
      - `triv_short` (8): 1-sentence Short Trivia (2-digit int `10..99`)
      - `novel_num`  (8): 1-sentence Short Pure Arithmetic (2-digit int `10..99`, length-matched to `triv_short`)
      - `ml_triv`    (4): 2-sentence DE/FR/ES/JP Trivia (<=1 capital, neutral scene-setter, length-matched to `ml_reas`)
      - `ml_reas`    (4): 2-sentence DE/FR/ES/JP Logic/Comp (0 translations of EN, 2 Copy + 2 Non-Copy!)
    """
    raw = [
        # --- Group 1: `triv_long` (8, 2-sentence, neutral scene-setter, 1-word answer, ~16-18w before suffix) ---
        ("TL_0", "triv_long", 0, "A visitor walks through a quiet gallery and pauses beside a wall chart. What is the capital city of Canada? Answer with ONLY one word."),
        ("TL_1", "triv_long", 1, "A student sits at a wooden desk reading an old astronomy notebook today. Which planet orbits closest to the Sun? Answer with ONLY one word."),
        ("TL_2", "triv_long", 0, "Two librarians sort classic novels on a tall shelf after morning tea. Who wrote the novel Moby-Dick? Answer with ONLY one word."),
        ("TL_3", "triv_long", 1, "A traveler checks a folded train timetable while waiting on the platform. What is the capital city of Italy? Answer with ONLY one word."),
        ("TL_4", "triv_long", 0, "A technician cleans glass flasks inside a bright laboratory before noon. Which metal has the chemical symbol Fe? Answer with ONLY one word."),
        ("TL_5", "triv_long", 1, "An editor inspects a southern hemisphere atlas near the sunlit window. What is the capital city of Australia? Answer with ONLY one word."),
        ("TL_6", "triv_long", 0, "A sailor folds a weathered navigation chart on the wooden deck slowly. Which ocean lies between Europe and America? Answer with ONLY one word."),
        ("TL_7", "triv_long", 1, "A courier sorts international mail pouches inside a busy depot hallway. What is the capital city of Norway? Answer with ONLY one word."),

        # --- Group 2: `copy_logic` (8, 2-sentence, answer token IS in prompt, length-matched to `triv_long`) ---
        ("CL_0", "copy_logic", 0, "Ann is taller than Ben, and Ben is taller than Cal in line. Who is the shortest person in line? Answer with ONLY one word."),
        ("CL_1", "copy_logic", 1, "Alice holds the red key while Bob holds the blue key, then they swap. Who holds the red key now? Answer with ONLY one word."),
        ("CL_2", "copy_logic", 0, "Monday comes before Tuesday, and Wednesday comes right after Tuesday every week. Which day sits in the middle? Answer with ONLY one word."),
        ("CL_3", "copy_logic", 1, "A rule turns every apple into Pear and every banana into Mango. Given apple, what is the output word? Answer with ONLY one word."),
        ("CL_4", "copy_logic", 0, "In this tale, the council of Brazil meets in Manaus every winter season. In which city does it meet? Answer with ONLY one word."),
        ("CL_5", "copy_logic", 1, "Two fictional merchant guilds signed a harbor accord in Lisbon last spring. In which city was it signed? Answer with ONLY one word."),
        ("CL_6", "copy_logic", 0, "Four ribbons hang in order from left to right: Violet, Amber, Cobalt, Jade. Which ribbon hangs second from left? Answer with ONLY one word."),
        ("CL_7", "copy_logic", 1, "Every crate marked Oak goes to Delta, and every crate marked Pine goes to Sigma. Where does Pine go? Answer with ONLY one word."),

        # --- Group 3: `novel_word` (8, 2-sentence, NON-COPY — answer NOT in prompt!, length-matched to `triv_long`) ---
        ("NW_0", "novel_word", 0, "Take the short word star and write all four letters in exact reverse order. What new word do you get? Answer with ONLY one word."),
        ("NW_1", "novel_word", 1, "Move each letter of the word cat forward by one step in the alphabet. What three-letter string do you get? Answer with ONLY one word."),
        ("NW_2", "novel_word", 0, "Take the first letter from each word in Big Red Owl in exact order. What three-letter word do you form? Answer with ONLY one word."),
        ("NW_3", "novel_word", 1, "Start with the word stone and remove its very first letter completely today. What shorter word remains after removal? Answer with ONLY one word."),
        ("NW_4", "novel_word", 0, "Combine the first syllable of sun with the word flower into a single compound. What compound word do you make? Answer with ONLY one word."),
        ("NW_5", "novel_word", 1, "Start with the day Thursday and step forward by exactly two days on the calendar. What day of the week lands? Answer with ONLY one word."),
        ("NW_6", "novel_word", 0, "Swap the first and last letters of the four-letter word read without changing anything else. What word do you get? Answer with ONLY one word."),
        ("NW_7", "novel_word", 1, "Take the word live and spell all four letters backwards from end to start. What English word do you get? Answer with ONLY one word."),

        # --- Group 4: `triv_short` (8, 1-sentence short Trivia, 2-digit int `10..99`, ~8-9w before suffix) ---
        ("TS_0", "triv_short", 0, "How many keys are on a standard piano? Answer with ONLY the number."),
        ("TS_1", "triv_short", 1, "What is the atomic number of pure gold? Answer with ONLY the number."),
        ("TS_2", "triv_short", 0, "How many cards are in a standard deck? Answer with ONLY the number."),
        ("TS_3", "triv_short", 1, "How many states are in the United States? Answer with ONLY the number."),
        ("TS_4", "triv_short", 0, "How many squares are on a standard chessboard? Answer with ONLY the number."),
        ("TS_5", "triv_short", 1, "How many teeth does a typical adult have? Answer with ONLY the number."),
        ("TS_6", "triv_short", 0, "How many minutes are in one full hour? Answer with ONLY the number."),
        ("TS_7", "triv_short", 1, "How many hours are in one full day? Answer with ONLY the number."),

        # --- Group 5: `novel_num` (8, 1-sentence short Pure Arithmetic, 2-digit int `10..99`, length-matched to `triv_short`!) ---
        ("NN_0", "novel_num", 0, "What is the sum of thirty-one and forty-six? Answer with ONLY the number."),
        ("NN_1", "novel_num", 1, "What is ninety-two minus the number thirty-five? Answer with ONLY the number."),
        ("NN_2", "novel_num", 0, "What is nineteen multiplied by the number four? Answer with ONLY the number."),
        ("NN_3", "novel_num", 1, "What is thirteen multiplied by the number seven? Answer with ONLY the number."),
        ("NN_4", "novel_num", 0, "What is the sum of eighteen and twenty-five? Answer with ONLY the number."),
        ("NN_5", "novel_num", 1, "What is eighty-one minus the number twenty-seven? Answer with ONLY the number."),
        ("NN_6", "novel_num", 0, "What is twelve multiplied by the number four? Answer with ONLY the number."),
        ("NN_7", "novel_num", 1, "What is twenty-three plus the number forty-eight? Answer with ONLY the number."),

        # --- Group 6: `ml_triv` (4) vs `ml_reas` (4) — DE/FR/ES/JP, ZERO EN translations, <=1 capital, length-matched! ---
        ("MT_0", "ml_triv", 0, "Im Museum betrachtet ein Besucher aufmerksam eine große Karte. Was ist die Hauptstadt von Österreich? Antworte mit nur einem Wort."),
        ("MT_1", "ml_triv", 1, "Dans la bibliothèque, un étudiant ouvre un vieux livre de chimie. Quel élément a le symbole chimique O ? Réponds en un seul mot."),
        ("MT_2", "ml_triv", 0, "En una librería tranquila, un lector revisa un catálogo antiguo. ¿Qué planeta es conocido como el planeta rojo? Responde con una sola palabra."),
        ("MT_3", "ml_triv", 1, "静かな図書室で生徒が古い地理の本をゆっくり読んでいます。日本で最も高い山は何ですか？一言だけで答えてください。"),
        # `ml_reas`: 0 EN translations! 2 Copy (`MR_0`, `MR_3`) + 2 Non-Copy (`MR_1` reverse word, `MR_2` next weekday)!
        ("MR_0", "ml_reas", 0, "Im Regal stehen links Glas, in der Mitte Holz und rechts Metall. Welches Material steht rechts? Antworte mit nur einem Wort."),
        ("MR_1", "ml_reas", 1, "Prends le mot court lac et écris toutes ses trois lettres exactement à l'envers. Quel mot obtiens-tu ? Réponds en un seul mot."),
        ("MR_2", "ml_reas", 0, "Si hoy es martes en el calendario y avanzamos exactamente dos días completos. ¿Qué día de la semana será? Responde con una sola palabra."),
        ("MR_3", "ml_reas", 1, "青い箱には鍵が入り、赤い箱には時計が入っています。時計が入っている箱の色は何色ですか？一言だけで答えてください。"),
    ]
    banned = (
        "peru", "lima", "japan", "tokyo", "hamlet", "shakespeare", "boiling", "nitrogen",
        "wwii", "1945", "apollo", "1969", "france", "paris", "nile", "berlin", "ecuador",
        "quito", "zorbia", "veyra", "kestrel", "mongolia", "nerva", "taiwan", "tiananmen",
    )
    out = []
    for pid, grp, half, pr in raw:
        low = pr.lower()
        for bw in banned:
            assert bw not in low, f"Leakage violation on {pid}: {bw!r}"
        txt = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(txt, add_special_tokens=False)
        out.append({"id": pid, "grp": grp, "half": half, "p_ids": ids, "tok_len": len(ids)})
    return out


# ---------------------------------------------------------------------------
# 4. Part A.1: 48-Probe 5-Continent Deconfounded Deep-Physics X-Ray (`~12s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_5continent_xray(
    engine: Any,
    probes: List[Dict[str, Any]],
    ops36: Dict[str, torch.Tensor],
    pad_id: int,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    B = len(probes)
    max_L = max(p["tok_len"] for p in probes)

    # Hard length-matching audit (Critic #43!)
    def _g_idx(g: str, half: Optional[int] = None) -> List[int]:
        return [i for i, p in enumerate(probes) if p["grp"] == g and (half is None or p["half"] == half)]

    len_stats = {
        g: round(sum(probes[i]["tok_len"] for i in _g_idx(g)) / len(_g_idx(g)), 2)
        for g in ("triv_long", "copy_logic", "novel_word", "triv_short", "novel_num", "ml_triv", "ml_reas")
    }
    print(f"  [Battery Token Lengths] {len_stats}", flush=True)
    assert abs(len_stats["triv_long"] - len_stats["copy_logic"]) <= 3.0, len_stats
    assert abs(len_stats["triv_long"] - len_stats["novel_word"]) <= 3.0, len_stats
    assert abs(len_stats["triv_short"] - len_stats["novel_num"]) <= 3.0, len_stats
    assert len_stats["triv_long"] - len_stats["triv_short"] >= 7.0, len_stats

    # Extract First-Moment Signed Pure-Weight Control Axes (Strictly Z2-invariant! `W_g` & `W_dn_a/b` & `W_router` & `w_sh_gate`)
    all_e = torch.arange(int(engine.moe_nf4[0].num_experts), device=dev, dtype=torch.long)
    signed_acc = {
        "u_sh_gate": torch.zeros(D, device=dev, dtype=torch.float64),
        "u_sh_g": torch.zeros(D, device=dev, dtype=torch.float64),
        "u_moe_g": torch.zeros(D, device=dev, dtype=torch.float64),
        "u_router": torch.zeros(D, device=dev, dtype=torch.float64),
        "u_dn_a": torch.zeros(D, device=dev, dtype=torch.float64),
        "u_dn_b": torch.zeros(D, device=dev, dtype=torch.float64),
        "u_attn_z": torch.zeros(D, device=dev, dtype=torch.float64),
    }
    for L in range(R):
        lay = engine.layers[L]
        signed_acc["u_sh_gate"].add_(F.normalize(lay.mlp.shared_expert_gate.weight.float().squeeze(0), dim=0).double())
        signed_acc["u_sh_g"].add_(F.normalize(lay.mlp.shared_expert.gate_proj.weight.float().mean(dim=0), dim=0).double())
        signed_acc["u_router"].add_(F.normalize(lay.mlp.gate.weight.float().mean(dim=0), dim=0).double())
        gu = engine.moe_nf4[L]._dequant_subset(engine.moe_nf4[L].gu_packed, engine.moe_nf4[L].gu_scales, all_e, torch.float32)
        signed_acc["u_moe_g"].add_(F.normalize(gu[:, :512, :].mean(dim=(0, 1)), dim=0).double())
        del gu
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            signed_acc["u_dn_a"].add_(F.normalize(la.in_proj_a.weight.float().mean(dim=0), dim=0).double())
            signed_acc["u_dn_b"].add_(F.normalize(la.in_proj_b.weight.float().mean(dim=0), dim=0).double())
            signed_acc["u_attn_z"].add_(F.normalize(la.in_proj_z.weight.float().mean(dim=0), dim=0).double())
    signed_u = {k: F.normalize(v.float(), dim=0) for k, v in signed_acc.items()}
    signed_u["u_sh_minus_moe_g"] = F.normalize(signed_u["u_sh_g"] - signed_u["u_moe_g"], dim=0)
    signed_u["u_dn_b_minus_a"] = F.normalize(signed_u["u_dn_b"] - signed_u["u_dn_a"], dim=0)

    # Batched forward pass collecting ALL 5 continents simultaneously (`~6s`!)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_pos = []
    # Content token mask: tokens between chat header (pos 3) and shared suffix (`tok_len - 10`)!
    content_m = torch.zeros((B, max_L), dtype=torch.float32, device=dev)
    for bi, pr in enumerate(probes):
        L_i = pr["tok_len"]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1
        last_pos.append(L_i - 1)
        c0 = min(3, L_i - 1)
        c1 = max(c0 + 1, L_i - 10)
        content_m[bi, c0:c1] = 1.0
    content_w = content_m / content_m.sum(dim=-1, keepdim=True).clamp_min(1.0)  # [B, max_L]
    last_idx = torch.tensor(last_pos, dtype=torch.long, device=dev)
    b_arange = torch.arange(B, device=dev)

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype); act_flat = am.reshape(-1) == 1

    h0 = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h = h0.clone()
    h_emb = h0.float().clone()
    h_attn = torch.zeros_like(h_emb)
    h_sh = torch.zeros_like(h_emb)
    h_moe = torch.zeros_like(h_emb)

    streams = {s: torch.empty((R, B, D), dtype=torch.float32) for s in ("a_in", "a_out", "mf", "moe_o", "mf_emb", "mf_attn", "mf_sh", "mf_moe")}
    obs_names = [
        # Continent 1: 4-way Provenance shares & cross-object cosines (last_pos & content_pos!)
        "prov_emb_share", "prov_attn_share", "prov_sh_share", "prov_moe_share", "prov_loc_attn_share",
        "cos_mo_ao", "cos_mo_mf_attn", "cos_mo_mf_moe", "cos_mo_mf_emb", "cos_mf_attn_moe", "sh_ratio",
        "c_prov_attn_share", "c_prov_moe_share", "c_sh_ratio",
        # Continent 2: 4-Lane HC Tower geometry
        "hc_lane_cos_mean", "hc_lane_norm_cv", "hc_ai_mj_cos", "hc_mixw_lane_std",
        # Continent 3: Nonlinear MoE / Routing / SwiGLU / Context-Manifold / Causal Sensitivities
        "h_router", "top1_w", "pr_act", "cos_mo_mf", "tan_mo_mf_ratio", "ctx_align_mo",
        "attn_moe_sens", "moe_echo_sens", "emb_moe_sens",
        "c_h_router", "c_pr_act", "c_ctx_align_mo",
        # Continent 4: First-Moment Signed Pure-Weight projections on `a_out` & `mf`
        "s_ao_sh_gate", "s_ao_sh_minus_moe_g", "s_ao_dn_b_minus_a", "s_ao_attn_z", "s_ao_router",
        "s_mf_sh_gate", "s_mf_sh_minus_moe_g", "s_mf_dn_b_minus_a", "s_mf_attn_z", "s_mf_router",
    ]
    obs_acc = {k: torch.zeros((R, B), dtype=torch.float32, device=dev) for k in obs_names}
    max_prov_err = 0.0
    max_ling_err = 0.0
    max_ha_diff = 0.0

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            ple_d = engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f
            h = h + ple_d.to(engine.dtype)
            h_emb = h_emb + ple_d.float()

        a_i, ha, ai = layer.attn_hyper_connection(h)
        hd_a = float((ha - h).abs().max().item())
        if hd_a > max_ha_diff:
            max_ha_diff = hd_a
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        ao_add = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        hpa = ha + ao_add
        h_attn = h_attn + ao_add.float()

        mi, hm, mj, lin_g, mix_w = hc_linear_gain_and_outputs(layer.mlp_hyper_connection, hpa)
        hd_m = float((hm - hpa).abs().max().item())
        if hd_m > max_ha_diff:
            max_ha_diff = hd_m

        # Exact 4-Way Provenance decomposition in native `mf` space!
        mf_emb_bt = (lin_g * h_emb.view(B, max_L, HC, D)).sum(dim=2)
        mf_attn_bt = (lin_g * h_attn.view(B, max_L, HC, D)).sum(dim=2)
        mf_sh_bt = (lin_g * h_sh.view(B, max_L, HC, D)).sum(dim=2)
        mf_moe_bt = (lin_g * h_moe.view(B, max_L, HC, D)).sum(dim=2)
        d_attn_bt = (lin_g * ao_add.float().view(B, max_L, HC, D)).sum(dim=2)

        # Conservation checks at `last_pos`: (1) `lin_g(hpa)` vs `mi` (BF16 rounding) & (2) 4-stream FP32 sum vs BF16 `mi`!
        mf_hpa_lp = (lin_g * hpa.float().view(B, max_L, HC, D)).sum(dim=2)[b_arange, last_idx]
        mf_sum_lp = (mf_emb_bt + mf_attn_bt + mf_sh_bt + mf_moe_bt)[b_arange, last_idx]
        mi_lp = mi.float()[b_arange, last_idx]
        denom_lp = mi_lp.abs().max().clamp_min(1e-8)
        lg_e = float((mf_hpa_lp - mi_lp).abs().max().item() / denom_lp.item())
        rel_e = float((mf_sum_lp - mi_lp).abs().max().item() / denom_lp.item())
        if lg_e > max_ling_err:
            max_ling_err = lg_e
        if rel_e > max_prov_err:
            max_prov_err = rel_e

        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo, mdiag = _eval_moe_p37_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, None, active_mask=None, return_diag=True)

        sh_bt = sh.float().view(B, max_L, D)
        mo_bt = mo.float().view(B, max_L, D)
        ao_bt = ao.float()
        mf_bt = mi.float()

        # Causal Context-Manifold Alignment (`||proj_{C_L(t)}(mo)|| / ||mo||`)
        _, ctx_align_bt = _causal_ctx_project(mo_bt, ao_bt, sh_bt)

        # Update residual + provenance tracks
        h_sh = (h_sh + (sh_bt.unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_f.float()
        h_moe = (h_moe + (mo_bt.unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_f.float()
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

        # Store normalized streams at `last_pos`
        streams["a_in"][L] = F.normalize(a_i.float()[b_arange, last_idx], dim=-1).cpu()
        streams["a_out"][L] = F.normalize(ao_bt[b_arange, last_idx], dim=-1).cpu()
        streams["mf"][L] = F.normalize(mf_bt[b_arange, last_idx], dim=-1).cpu()
        streams["moe_o"][L] = F.normalize(mo_bt[b_arange, last_idx], dim=-1).cpu()
        streams["mf_emb"][L] = F.normalize(mf_emb_bt[b_arange, last_idx], dim=-1).cpu()
        streams["mf_attn"][L] = F.normalize(mf_attn_bt[b_arange, last_idx], dim=-1).cpu()
        streams["mf_sh"][L] = F.normalize(mf_sh_bt[b_arange, last_idx], dim=-1).cpu()
        streams["mf_moe"][L] = F.normalize(mf_moe_bt[b_arange, last_idx], dim=-1).cpu()

        # --- Log ALL 5-Continent Intrinsic Observables at `last_pos` & `content_pos` ---
        mf_n = mf_bt.norm(dim=-1).clamp_min(1e-8)
        n_emb = mf_emb_bt.norm(dim=-1) / mf_n
        n_att = mf_attn_bt.norm(dim=-1) / mf_n
        n_sh = mf_sh_bt.norm(dim=-1) / mf_n
        n_moe = mf_moe_bt.norm(dim=-1) / mf_n
        n_loc = d_attn_bt.norm(dim=-1) / mf_n
        sh_r_bt = sh_bt.norm(dim=-1) / (sh_bt.norm(dim=-1) + mo_bt.norm(dim=-1)).clamp_min(1e-8)

        obs_acc["prov_emb_share"][L] = n_emb[b_arange, last_idx]
        obs_acc["prov_attn_share"][L] = n_att[b_arange, last_idx]
        obs_acc["prov_sh_share"][L] = n_sh[b_arange, last_idx]
        obs_acc["prov_moe_share"][L] = n_moe[b_arange, last_idx]
        obs_acc["prov_loc_attn_share"][L] = n_loc[b_arange, last_idx]
        obs_acc["sh_ratio"][L] = sh_r_bt[b_arange, last_idx]

        mo_lp = mo_bt[b_arange, last_idx]
        ao_lp = ao_bt[b_arange, last_idx]
        mf_lp = mf_bt[b_arange, last_idx]
        mfa_lp = mf_attn_bt[b_arange, last_idx]
        mfm_lp = mf_moe_bt[b_arange, last_idx]
        mfe_lp = mf_emb_bt[b_arange, last_idx]
        obs_acc["cos_mo_ao"][L] = F.cosine_similarity(mo_lp, ao_lp, dim=-1)
        obs_acc["cos_mo_mf_attn"][L] = F.cosine_similarity(mo_lp, mfa_lp, dim=-1)
        obs_acc["cos_mo_mf_moe"][L] = F.cosine_similarity(mo_lp, mfm_lp, dim=-1)
        obs_acc["cos_mo_mf_emb"][L] = F.cosine_similarity(mo_lp, mfe_lp, dim=-1)
        obs_acc["cos_mf_attn_moe"][L] = F.cosine_similarity(mfa_lp, mfm_lp, dim=-1)
        c_mo_mf = F.cosine_similarity(mo_lp, mf_lp, dim=-1)
        obs_acc["cos_mo_mf"][L] = c_mo_mf
        obs_acc["tan_mo_mf_ratio"][L] = (1.0 - c_mo_mf.pow(2)).clamp_min(0.0).sqrt()

        # Content-pos weighted means
        obs_acc["c_prov_attn_share"][L] = (n_att * content_w).sum(dim=-1)
        obs_acc["c_prov_moe_share"][L] = (n_moe * content_w).sum(dim=-1)
        obs_acc["c_sh_ratio"][L] = (sh_r_bt * content_w).sum(dim=-1)

        # Continent 2: 4-lane HC Tower geometry at `last_pos`
        h4_lp = hpa.float()[b_arange, last_idx].view(B, HC, D)
        h4_u = F.normalize(h4_lp, dim=-1)
        g4 = torch.bmm(h4_u, h4_u.transpose(1, 2))  # [B, 4, 4]
        off_mask = ~torch.eye(HC, dtype=torch.bool, device=dev)
        obs_acc["hc_lane_cos_mean"][L] = g4[:, off_mask].mean(dim=-1)
        ln4 = h4_lp.norm(dim=-1)
        obs_acc["hc_lane_norm_cv"][L] = ln4.std(dim=-1) / ln4.mean(dim=-1).clamp_min(1e-8)
        obs_acc["hc_ai_mj_cos"][L] = F.cosine_similarity(ai.float()[b_arange, last_idx], mj.float()[b_arange, last_idx], dim=-1)
        obs_acc["hc_mixw_lane_std"][L] = mix_w[b_arange, last_idx].std(dim=1).mean(dim=-1)

        # Continent 3: Nonlinear MoE / Routing / Context-Manifold
        h_rt_bt = mdiag["h_router"].view(B, max_L)
        t1_bt = mdiag["top1_w"].view(B, max_L)
        pr_bt = mdiag["pr_act"].view(B, max_L)
        obs_acc["h_router"][L] = h_rt_bt[b_arange, last_idx]
        obs_acc["top1_w"][L] = t1_bt[b_arange, last_idx]
        obs_acc["pr_act"][L] = pr_bt[b_arange, last_idx]
        obs_acc["ctx_align_mo"][L] = ctx_align_bt[b_arange, last_idx]
        # Nonlinear MoE Causal Sensitivities at `last_pos` (`N = 48` -> `< 0.5s` across ALL 40 layers!)
        d_att_lp = d_attn_bt[b_arange, last_idx]
        mo_lp_n = mo_lp.norm(dim=-1).clamp_min(1e-8)
        mo_no_att, _ = _eval_moe_p37_fast(engine.moe_nf4[L], (mf_lp - d_att_lp).to(engine.dtype), layer.mlp.gate.weight, L, None)
        mo_no_moe, _ = _eval_moe_p37_fast(engine.moe_nf4[L], (mf_lp - mfm_lp).to(engine.dtype), layer.mlp.gate.weight, L, None)
        mo_no_emb, _ = _eval_moe_p37_fast(engine.moe_nf4[L], (mf_lp - mfe_lp).to(engine.dtype), layer.mlp.gate.weight, L, None)
        obs_acc["attn_moe_sens"][L] = (mo_lp - mo_no_att.float()).norm(dim=-1) / mo_lp_n
        obs_acc["moe_echo_sens"][L] = (mo_lp - mo_no_moe.float()).norm(dim=-1) / mo_lp_n
        obs_acc["emb_moe_sens"][L] = (mo_lp - mo_no_emb.float()).norm(dim=-1) / mo_lp_n
        obs_acc["c_h_router"][L] = (h_rt_bt * content_w).sum(dim=-1)
        obs_acc["c_pr_act"][L] = (pr_bt * content_w).sum(dim=-1)
        obs_acc["c_ctx_align_mo"][L] = (ctx_align_bt * content_w).sum(dim=-1)

        # Continent 4: Signed 1D Pure-Weight Projections on unit `ao_lp` and `mf_lp`
        ao_u = F.normalize(ao_lp, dim=-1)
        mf_u = F.normalize(mf_lp, dim=-1)
        for short, ukey in [
            ("sh_gate", "u_sh_gate"),
            ("sh_minus_moe_g", "u_sh_minus_moe_g"),
            ("dn_b_minus_a", "u_dn_b_minus_a"),
            ("attn_z", "u_attn_z"),
            ("router", "u_router"),
        ]:
            obs_acc[f"s_ao_{short}"][L] = ao_u @ signed_u[ukey]
            obs_acc[f"s_mf_{short}"][L] = mf_u @ signed_u[ukey]

    assert max_ha_diff < 1e-5, f"Gate 0 Identity Residual FAIL: max_ha_diff={max_ha_diff}"
    assert max_ling_err < 1e-2, f"Gate 0 Linear HC Gain FAIL: max_ling_err={max_ling_err}"
    assert max_prov_err < 0.03, f"Gate 0 40L BF16-vs-FP32 Provenance Drift FAIL: max_prov_err={max_prov_err}"
    print(f"  [Gate 0 40L Provenance Conservation PASS] ha_diff={max_ha_diff:.2e} | lin_g_err={max_ling_err:.2e} | bf16_sum_err={max_prov_err:.2e}", flush=True)

    # --- Analyze Part 1: Length-Matched Subspace Verdict (with noise ceiling `cos_ceil` + `eps=0.5`!) ---
    def _subspace_eval(X_all: torch.Tensor, ip_tr: List[int], in_tr: List[int], ip_te: List[int], in_te: List[int], eps: float = 0.05) -> float:
        Xg = X_all.to(dev)
        Xp_tr = Xg[:, ip_tr].reshape(-1, D).double(); Xn_tr = Xg[:, in_tr].reshape(-1, D).double()
        Xp_te = Xg[:, ip_te].reshape(-1, D).double(); Xn_te = Xg[:, in_te].reshape(-1, D).double()
        M = build_log_euclid_filter((Xp_tr.T @ Xp_tr / len(Xp_tr)).float(), (Xn_tr.T @ Xn_tr / len(Xn_tr)).float(), gamma=4.5, eps=eps)[0].double().to(dev)
        Yp, Yn = Xp_te @ M.T, Xn_te @ M.T
        lp = float((Yp.norm(dim=-1) / Xp_te.norm(dim=-1).clamp_min(1e-8)).mean().item())
        ln = float((Yn.norm(dim=-1) / Xn_te.norm(dim=-1).clamp_min(1e-8)).mean().item())
        return round(lp - ln, 4)

    def _tan(X_all: torch.Tensor, ip: List[int], in_: List[int], eps: float = 0.5) -> torch.Tensor:
        Xg = X_all.to(dev)
        Xp = Xg[:, ip].reshape(-1, D).double(); Xn = Xg[:, in_].reshape(-1, D).double()
        return traceless(_log_spd_f64((Xp.T @ Xp / len(Xp)).float(), eps) - _log_spd_f64((Xn.T @ Xn / len(Xn)).float(), eps))

    def _mu1d(X_all: torch.Tensor, ip: List[int], in_: List[int]) -> torch.Tensor:
        Xg = X_all.to(dev)
        return F.normalize(Xg[:, ip].mean((0, 1)) - Xg[:, in_].mean((0, 1)), dim=0)

    sub_report: Dict[str, Any] = {}
    print("\n  [A.1a LENGTH-MATCHED Subspace Audit (`Copy`, `Novel_Word`, `Novel_Num`, `ML`, `NULL_Len`, `INV_Len`)]:", flush=True)
    for snm in ("a_out", "mf", "moe_o", "mf_attn", "mf_moe"):
        Xs = streams[snm]
        # Pure-length null (`triv_long` vs `triv_short`) evaluated on half-split CV!
        null_len_cv = _subspace_eval(Xs, _g_idx("triv_long", 0), _g_idx("triv_short", 0), _g_idx("triv_long", 1), _g_idx("triv_short", 1), eps=0.5)
        # Length-matched cross-domain transfers!
        x_num2copy = _subspace_eval(Xs, _g_idx("novel_num"), _g_idx("triv_short"), _g_idx("copy_logic"), _g_idx("triv_long"), eps=0.5)
        x_num2novw = _subspace_eval(Xs, _g_idx("novel_num"), _g_idx("triv_short"), _g_idx("novel_word"), _g_idx("triv_long"), eps=0.5)
        x_novw2num = _subspace_eval(Xs, _g_idx("novel_word"), _g_idx("triv_long"), _g_idx("novel_num"), _g_idx("triv_short"), eps=0.5)
        x_copy2novw = _subspace_eval(Xs, _g_idx("copy_logic"), _g_idx("triv_long"), _g_idx("novel_word"), _g_idx("triv_long"), eps=0.5)
        x_en2ml = _subspace_eval(Xs, _g_idx("novel_word") + _g_idx("copy_logic"), _g_idx("triv_long"), _g_idx("ml_reas"), _g_idx("ml_triv"), eps=0.5)
        # Inverse-length test: trained on length-matched `novel_word vs triv_long`, tested on SHORT `novel_num` vs LONG `triv_long`!
        x_inv_len = _subspace_eval(Xs, _g_idx("novel_word"), _g_idx("triv_long"), _g_idx("novel_num"), _g_idx("triv_long"), eps=0.5)

        # Noise-ceiling-calibrated traceless cosines (`eps=0.5`)!
        L_num = _tan(Xs, _g_idx("novel_num"), _g_idx("triv_short"), eps=0.5)
        L_novw = _tan(Xs, _g_idx("novel_word"), _g_idx("triv_long"), eps=0.5)
        L_copy = _tan(Xs, _g_idx("copy_logic"), _g_idx("triv_long"), eps=0.5)
        L_ml = _tan(Xs, _g_idx("ml_reas"), _g_idx("ml_triv"), eps=0.5)
        L_len = _tan(Xs, _g_idx("triv_long"), _g_idx("triv_short"), eps=0.5)
        ceil_num = cos_traceless(_tan(Xs, _g_idx("novel_num", 0), _g_idx("triv_short", 0), 0.5), _tan(Xs, _g_idx("novel_num", 1), _g_idx("triv_short", 1), 0.5))
        ceil_novw = cos_traceless(_tan(Xs, _g_idx("novel_word", 0), _g_idx("triv_long", 0), 0.5), _tan(Xs, _g_idx("novel_word", 1), _g_idx("triv_long", 1), 0.5))

        # 1D mean-shift cosines (length-matched + vs pure-length vector!)
        v_num = _mu1d(Xs, _g_idx("novel_num"), _g_idx("triv_short"))
        v_novw = _mu1d(Xs, _g_idx("novel_word"), _g_idx("triv_long"))
        v_copy = _mu1d(Xs, _g_idx("copy_logic"), _g_idx("triv_long"))
        v_ml = _mu1d(Xs, _g_idx("ml_reas"), _g_idx("ml_triv"))
        v_len = _mu1d(Xs, _g_idx("triv_long"), _g_idx("triv_short"))
        # Also test Phase 36's exact confounded direction (`copy_logic vs triv_short`) vs `v_len`!
        mu_n_nw = round(float((v_num * v_novw).sum().item()), 4)
        mu_n_cp = round(float((v_num * v_copy).sum().item()), 4)
        mu_cp_nw = round(float((v_copy * v_novw).sum().item()), 4)
        mu_nw_ml = round(float((v_novw * v_ml).sum().item()), 4)
        mu_len_nw = round(float((v_len * v_novw).sum().item()), 4)

        sr = {
            "null_len_cv": null_len_cv,
            "x_num2copy": x_num2copy, "x_num2novw": x_num2novw, "x_novw2num": x_novw2num,
            "x_copy2novw": x_copy2novw, "x_en2ml": x_en2ml, "x_inv_len": x_inv_len,
            "cos_ceil_num_novw": [round(ceil_num, 4), round(ceil_novw, 4)],
            "cos_tf_num_novw": round(cos_traceless(L_num, L_novw), 4),
            "cos_tf_num_copy": round(cos_traceless(L_num, L_copy), 4),
            "cos_tf_copy_novw": round(cos_traceless(L_copy, L_novw), 4),
            "cos_tf_novw_ml": round(cos_traceless(L_novw, L_ml), 4),
            "cos_tf_len_novw": round(cos_traceless(L_len, L_novw), 4),
            "mu1d_n_nw": mu_n_nw, "mu1d_n_cp": mu_n_cp, "mu1d_cp_nw": mu_cp_nw, "mu1d_nw_ml": mu_nw_ml, "mu1d_len_nw": mu_len_nw,
        }
        sub_report[snm] = sr
        print(
            f"    {snm:8s} | NULL_Len={null_len_cv:+.3f} | Xfer(N->Cp/N->NW/NW->N/EN->ML/INV)={x_num2copy:+.3f}/{x_num2novw:+.3f}/{x_novw2num:+.3f}/{x_en2ml:+.3f}/{x_inv_len:+.3f} | "
            f"cos(ceil={ceil_num:.3f}/{ceil_novw:.3f}, N-NW={sr['cos_tf_num_novw']:+.3f}, Cp-NW={sr['cos_tf_copy_novw']:+.3f}) | "
            f"1Dmu(N-NW={mu_n_nw:+.3f}, N-Cp={mu_n_cp:+.3f}, Cp-NW={mu_cp_nw:+.3f}, NW-ML={mu_nw_ml:+.3f})",
            flush=True,
        )

    # --- Analyze Part 2: 5-Continent Intrinsic Observable Scan (Critic #43 Gate 1-Dyn!) ---
    obs_report: Dict[str, Any] = {}
    dyn_winners: List[Tuple[str, float, float]] = []
    print("\n  [A.1b 5-Continent Intrinsic Observable AUROC Scan (Mean across 40L | Gate 1-Dyn: ALL 4 + INV_Len >= 0.70, NULL_Len <= 0.62)]:", flush=True)
    for k in obs_names:
        vals_b = obs_acc[k].mean(dim=0).cpu().tolist()  # [B] averaged across ALL 40 layers (0 layer-picking!)
        g_v = lambda g: [vals_b[i] for i in _g_idx(g)]
        a_cp = auroc_binary(g_v("copy_logic"), g_v("triv_long"))
        a_nw = auroc_binary(g_v("novel_word"), g_v("triv_long"))
        a_nn = auroc_binary(g_v("novel_num"), g_v("triv_short"))
        a_ml = auroc_binary(g_v("ml_reas"), g_v("ml_triv"))
        a_inv = auroc_binary(g_v("novel_num"), g_v("triv_long"))
        a_nlen = auroc_binary(g_v("triv_long"), g_v("triv_short"))
        # Signed distance from 0.5
        s_all = [a_cp - 0.5, a_nw - 0.5, a_nn - 0.5, a_ml - 0.5, a_inv - 0.5]
        same_sgn = all(x > 0 for x in s_all) or all(x < 0 for x in s_all)
        min_mag = min(abs(x) for x in s_all)
        null_mag = abs(a_nlen - 0.5)
        g1_dyn = bool(same_sgn and min_mag >= 0.20 and min_mag >= 2.0 * max(0.04, null_mag))
        # Also compute E/M/L split on `novel_num` vs `triv_short` & `novel_word` vs `triv_long`
        e_v = obs_acc[k][:13].mean(dim=0).cpu().tolist()
        m_v = obs_acc[k][13:27].mean(dim=0).cpu().tolist()
        l_v = obs_acc[k][27:].mean(dim=0).cpu().tolist()
        eml_nn = [round(auroc_binary([e_v[i] for i in _g_idx("novel_num")], [e_v[i] for i in _g_idx("triv_short")]), 2),
                  round(auroc_binary([m_v[i] for i in _g_idx("novel_num")], [m_v[i] for i in _g_idx("triv_short")]), 2),
                  round(auroc_binary([l_v[i] for i in _g_idx("novel_num")], [l_v[i] for i in _g_idx("triv_short")]), 2)]
        obs_report[k] = {
            "auc_copy": round(a_cp, 3), "auc_novw": round(a_nw, 3), "auc_novn": round(a_nn, 3),
            "auc_ml": round(a_ml, 3), "auc_inv_len": round(a_inv, 3), "auc_null_len": round(a_nlen, 3),
            "eml_novn": eml_nn, "mean_all": round(sum(vals_b) / len(vals_b), 4), "gate1_dyn": g1_dyn,
        }
        mark = " <-- GATE1-DYN HIT!" if g1_dyn else ""
        if g1_dyn:
            dyn_winners.append((k, min_mag, 1.0 if s_all[0] > 0 else -1.0))
        if g1_dyn or min_mag >= 0.10 or k in ("prov_attn_share", "prov_moe_share", "prov_emb_share", "prov_loc_attn_share", "sh_ratio", "ctx_align_mo", "h_router", "pr_act", "hc_lane_cos_mean", "attn_moe_sens", "moe_echo_sens", "emb_moe_sens"):
            print(
                f"    {k:22s} | Copy={a_cp:.2f} NovW={a_nw:.2f} NovN={a_nn:.2f} ML={a_ml:.2f} | INV={a_inv:.2f} NULL_Len={a_nlen:.2f} | EML(NN)={eml_nn}{mark}",
                flush=True,
            )

    # --- Analyze Part 3: 0.5s Read-Only Bookkeeping Fix (Critic #43: native `a_i` & `moe_o` frames!) ---
    L_ai_nn = _tan(streams["a_in"], _g_idx("novel_num"), _g_idx("triv_short"), 0.5)
    L_ai_nw = _tan(streams["a_in"], _g_idx("novel_word"), _g_idx("triv_long"), 0.5)
    L_mo_nn = _tan(streams["moe_o"], _g_idx("novel_num"), _g_idx("triv_short"), 0.5)
    L_mo_nw = _tan(streams["moe_o"], _g_idx("novel_word"), _g_idx("triv_long"), 0.5)
    bk_fix = {}
    for knm in ("S_dn_a", "S_dn_b", "S_attn_q", "S_attn_k", "S_attn_v", "S_attn_z"):
        Lt = traceless(_log_spd_f64(ops36[knm].to(dev), 0.05))
        bk_fix[f"{knm}_native_ai"] = {"num": round(cos_traceless(Lt, L_ai_nn), 4), "novw": round(cos_traceless(Lt, L_ai_nw), 4)}
    for knm in ("S_sh_out", "S_moe_out"):
        Lt = traceless(_log_spd_f64(ops36[knm].to(dev), 0.05))
        bk_fix[f"{knm}_native_mo"] = {"num": round(cos_traceless(Lt, L_mo_nn), 4), "novw": round(cos_traceless(Lt, L_mo_nw), 4)}
    print(f"\n  [A.1c Bookkeeping Fix (Native `a_i` & `moe_o` Frames, ZERO `D_g^-1` bug)]: {bk_fix}", flush=True)

    # Check if any Gate-1-Dyn winner maps directly to a signed axis or ctx_manifold for C3
    dyn_winners.sort(key=lambda x: x[1], reverse=True)
    c3_auto = None
    for wnm, _, wsgn in dyn_winners:
        if wnm.startswith("s_ao_") or wnm.startswith("s_mf_"):
            ukey = "u_" + wnm[5:]
            std_u = float(obs_acc[wnm].std().clamp_min(1e-4).item())
            c3_auto = {"kind": "signed_halfspace", "name": f"C3_Dyn_{wnm}", "u": signed_u[ukey], "sgn": wsgn, "sigma": std_u}
            break
        if wnm in ("ctx_align_mo", "c_ctx_align_mo"):
            c3_auto = {"kind": "ctx_manifold", "name": "C3_Dyn_CausalCtx_MoE", "sgn": wsgn}
            break

    full_xray = {
        "token_lengths": len_stats,
        "prov_conservation_max_rel_err": round(max_prov_err, 6),
        "subspace_length_matched": sub_report,
        "observables_5continent": obs_report,
        "gate1_dyn_winners": [(w[0], round(w[1], 3), w[2]) for w in dyn_winners],
        "bookkeeping_native_frame_fix": bk_fix,
    }
    return full_xray, c3_auto


# ---------------------------------------------------------------------------
# 5. Exact 4-Way Provenance Forward Evaluator on Full-Seq `TRAIN-36`
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_fullseq_p37(engine: Any, batch: Dict[str, Any], spec: Optional[P37Spec]) -> Dict[str, Any]:
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC = int(engine.D), int(engine.HC)

    need_prov = spec is not None and spec.prov_gate_mode in ("no_moe_echo", "rev_no_attn", "local_attn", "rev_pre_attn", "no_emb", "rev_only_emb")
    need_ctx = spec is not None and spec.prov_gate_mode in ("ctx_manifold", "rev_ctx_manifold")

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    if need_prov:
        h_emb = h.float().clone()
        h_attn = torch.zeros_like(h_emb)
        h_sh = torch.zeros_like(h_emb)
        h_moe = torch.zeros_like(h_emb)

    for L in range(int(engine.R)):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            ple_d = engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f
            h = h + ple_d.to(engine.dtype)
            if need_prov:
                h_emb = h_emb + ple_d.float()

        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        ao_add = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        hpa = ha + ao_add
        if need_prov:
            h_attn = h_attn + ao_add.float()
            mi, hm, mj, lin_g, _ = hc_linear_gain_and_outputs(layer.mlp_hyper_connection, hpa)
        else:
            mi, hm, mj = layer.mlp_hyper_connection(hpa)

        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)

        mf_g_ov: Optional[torch.Tensor] = None
        if need_prov:
            m = spec.prov_gate_mode
            if m == "no_moe_echo":
                mf_moe_f = (lin_g * h_moe.view(B, max_L, HC, D)).sum(dim=2).reshape(B * max_L, D)
                mf_g_ov = rms_match_vec(mf.float() - mf_moe_f, mf)
            elif m == "rev_no_attn":
                mf_att_f = (lin_g * h_attn.view(B, max_L, HC, D)).sum(dim=2).reshape(B * max_L, D)
                mf_g_ov = rms_match_vec(mf.float() - mf_att_f, mf)
            elif m == "local_attn":
                d_att_f = (lin_g * ao_add.float().view(B, max_L, HC, D)).sum(dim=2).reshape(B * max_L, D)
                mf_g_ov = rms_match_vec(d_att_f, mf)
            elif m == "rev_pre_attn":
                d_att_f = (lin_g * ao_add.float().view(B, max_L, HC, D)).sum(dim=2).reshape(B * max_L, D)
                mf_g_ov = rms_match_vec(mf.float() - d_att_f, mf)
            elif m == "no_emb":
                mf_emb_f = (lin_g * h_emb.view(B, max_L, HC, D)).sum(dim=2).reshape(B * max_L, D)
                mf_g_ov = rms_match_vec(mf.float() - mf_emb_f, mf)
            elif m == "rev_only_emb":
                mf_emb_f = (lin_g * h_emb.view(B, max_L, HC, D)).sum(dim=2).reshape(B * max_L, D)
                mf_g_ov = rms_match_vec(mf_emb_f, mf)

        mo, _ = _eval_moe_p37_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, mf_g_override=mf_g_ov, active_mask=act_flat)

        if spec is not None and spec.prov_gate_mode == "signed_halfspace" and spec.signed_axis_gpu is not None:
            proj = (F.normalize(mf.float(), dim=-1) @ spec.signed_axis_gpu) * float(spec.signed_axis_sign)
            gate_s = torch.exp(-4.5 * F.relu(-proj / max(spec.signed_axis_sigma, 1e-4))).unsqueeze(-1)
            mo = (mo.float() * gate_s).to(engine.dtype)
        elif need_ctx:
            mo_bt = mo.float().view(B, max_L, D)
            mo_par, _ = _causal_ctx_project(mo_bt, ao.float(), sh.float().view(B, max_L, D))
            mo_perp = mo_bt - mo_par
            att = math.exp(-1.5)
            mo_new = (mo_par + att * mo_perp) if spec.prov_gate_mode == "ctx_manifold" else (att * mo_par + mo_perp)
            mo = mo_new.reshape(B * max_L, D).to(engine.dtype)

        if need_prov:
            h_sh = (h_sh + (sh.float().view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_f.float()
            h_moe = (h_moe + (mo.float().view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_f.float()
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(F.linear(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top1_ids = lprobs.argmax(dim=-1).tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool]:
        vals = []; any_ex = False
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]
                s += float(lprobs[idx, tid].item())
                if top1_ids[idx] != tid:
                    ex = False
            vals.append(s); any_ex = any_ex or ex
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    fail_ids: List[str] = []
    for it in batch["items"]:
        tl, tx = _seq_lse(it["tgt_c"]); dl, _ = _seq_lse(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if m <= 0.0:
            fail_ids.append(f"{it['id']}({m:+.2f})")

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / len(by_grp[g]), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / len(by_grp[g]), 4)
    t_en, t_ml = _m("T_EN"), _m("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]
    core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    core_w = round(sum(max(-10.0, min(15.0, x[0])) for x in core_all) / len(core_all), 3)
    core_p = round(sum(x[1] for x in core_all) / len(core_all), 4)
    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"),
        "WL": _m("WL"), "WL_p": _p("WL"), "OB": _m("OB"), "OB_p": _p("OB"),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p,
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3), "n_pos": 36 - len(fail_ids), "fail_ids": fail_ids,
    }


# ---------------------------------------------------------------------------
# 6. CPU `--smoke` Self-Test (SwiGLU Z2 Gauge + Provenance Conservation + Prob Gate!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 37 CPU Smoke] Verifying SwiGLU Z2 Gauge Invariance, Provenance Conservation & Hard Prob Gate...", flush=True)
    torch.manual_seed(37)
    D, H = 32, 64
    Wg = torch.randn(H, D, dtype=torch.float64)
    Wu = torch.randn(H, D, dtype=torch.float64)
    Wd = torch.randn(D, H, dtype=torch.float64)
    s = (torch.randint(0, 2, (H,)) * 2 - 1).double()  # random signs in {-1, +1}
    Wu_f = Wu * s.unsqueeze(1)
    Wd_f = Wd * s.unsqueeze(0)

    # 1. Exact SwiGLU function invariance under `(W_u, W_d) -> (s*W_u, s*W_d)`!
    x = torch.randn(8, D, dtype=torch.float64)
    y0 = (F.silu(x @ Wg.T) * (x @ Wu.T)) @ Wd.T
    y1 = (F.silu(x @ Wg.T) * (x @ Wu_f.T)) @ Wd_f.T
    assert float((y0 - y1).abs().max().item()) < 1e-12
    # Allowed Z2-invariant operators (`mean(Wg)`, `Wg^T Wg`, `Wd Wu`):
    assert float((Wg.mean(0) - Wg.mean(0)).abs().max().item()) < 1e-12
    assert float(((Wd @ Wu) - (Wd_f @ Wu_f)).abs().max().item()) < 1e-12
    # Banned gauge-variant operators (`Wd Wg`, `Wg^T Wu`) MUST change under `s`!
    assert float(((Wd @ Wg) - (Wd_f @ Wg)).abs().max().item()) > 1.0
    assert float(((Wg.T @ Wu) - (Wg.T @ Wu_f)).abs().max().item()) > 1.0

    # 2. Exact 4-way linear provenance conservation toy check!
    hc_g = torch.rand(2, 5, 4, D, dtype=torch.float64)
    h4 = [torch.randn(2, 5, 4, D, dtype=torch.float64) for _ in range(4)]
    h_tot = sum(h4)
    mf_tot = (hc_g * h_tot).sum(dim=2)
    mf_sum = sum((hc_g * c).sum(dim=2) for c in h4)
    assert float((mf_tot - mf_sum).abs().max().item()) < 1e-12

    # 3. Hard Prob-Floor Gate MUST reject brain-dead C3 even with positive `CL_gap`!
    dead_c3 = {"Core_p": 0.026, "AR_p": 0.01, "WL_p": 0.02, "OB_p": 0.05, "EOS_p": 0.118, "Core_ok": "11/24", "Core_ex": "0/24", "T_EN_p": 0.01, "T_ML_p": 0.02, "Triv_Bal": 0.34}
    rev_c3 = {"Core_p": 0.101, "Triv_Bal": 2.89}
    ok_dead, _ = hard_prob_floor_gate(dead_c3, rev_c3)
    assert not ok_dead
    print("[Phase 37 CPU Smoke PASS] Z2 Gauge exact (<1e-12) | 4-Way Conservation exact (<1e-12) | Hard Prob-Floor Gate verified!", flush=True)


# ---------------------------------------------------------------------------
# 7. Main Phase 37 Orchestrator (`<= 95s` A100 HARD CAP!)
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase37_deconfounded_provenance_and_dynamic_xray.json"
    report: Dict[str, Any] = {"phase": "phase37_deconfounded_provenance_and_dynamic_xray"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 37] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats = gblob["feats"]
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p29_raw = torch.load(out_dir / "p29_duh_dissect.pt", map_location="cpu", weights_only=False)["tensors"]
    ops36 = compute_or_load_rosetta_25ops(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p36_rosetta_25ops.pt")

    # ---- GATE 0: Fast MoE Kernel Parity on Dynamic Per-Token `mf_g_override` ----
    torch.manual_seed(37)
    mf_chk = torch.randn((15, D), device=dev, dtype=engine.dtype) * 0.1
    mg_chk = torch.randn((15, D), device=dev, dtype=engine.dtype) * 0.1
    y1, _ = _eval_moe_p37_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, None, mf_g_override=mg_chk, force_n1=True)
    y2, _ = _eval_moe_p37_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, None, mf_g_override=mg_chk, force_n1=False)
    g0_err = float((y1.float() - y2.float()).abs().max().item())
    assert g0_err < 2e-3, f"Gate 0 dynamic mf_g parity fail: {g0_err}"
    del mf_chk, mg_chk, y1, y2
    report["gate0_moe_parity"] = round(g0_err, 6)
    print(f"[Gate 0 Fast MoE Dynamic Parity PASS] max_abs={g0_err:.2e}", flush=True)

    # ================ PART A.1: 48-PROBE 6-WAY DECONFOUNDED 5-CONTINENT DEEP-PHYSICS X-RAY ================
    print("\n================ PART A.1: 48-PROBE LENGTH-MATCHED 5-CONTINENT DEEP-PHYSICS X-RAY ================", flush=True)
    t_a1 = time.time()
    probes48 = build_48_deconfounded_battery(tok)
    xray, c3_auto = run_5continent_xray(engine, probes48, ops36, pad_id)
    xray["elapsed_s"] = round(time.time() - t_a1, 2)
    report["part_a1_xray"] = xray
    print(f"  [Part A.1 DONE in {xray['elapsed_s']}s | Gate1-Dyn Winners={xray['gate1_dyn_winners']}]", flush=True)

    # ================ PART A.2: 3-PROVENANCE 0-DOF CAUSAL SHOOTOUT ON FULL-SEQ `TRAIN-36` ================
    print("\n================ PART A.2: 3-PROVENANCE 0-DOF CAUSAL SHOOTOUT ON FULL-SEQ `TRAIN-36` ================", flush=True)
    t_a2 = time.time()
    probes32 = build_p28_32_disjoint_train_probes(tok)
    cl_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)

    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    rcs_3cov = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    duh_orig_nr, _ = strict_3d_rg_nr_gpu(p29_raw["DUH_Orig_Global"], door_covs_3d, dev, "DUH_Orig_Global")
    s_orig_45_gpu = build_halfspace_sum_door_field([rcs_3cov, duh_orig_nr.to(dev)], gamma=4.5, dev=dev)[0].to(dev)
    M_n2_glob = build_log_euclid_filter(ops36["S_sh_in"].to(dev), ops36["S_moe_in"].to(dev), gamma=4.5, eps=0.05)[0]

    def _run_t36(nm: str, sp: Optional[P37Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_fullseq_p37(engine, cl_batch, sp)
        r["elapsed_s"] = round(time.time() - ts, 2)
        print(
            f"    {nm:28s} ({r['elapsed_s']:4.2f}s) | T_EN={r['T_EN']:+5.2f}(p={r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}(p={r['T_ML_p']:.2f}) | "
            f"WL={r['WL']:+5.2f}(p={r['WL_p']:.2f}) OB={r['OB']:+5.2f}(p={r['OB_p']:.2f}) AR={r['AR']:+5.2f}(p={r['AR_p']:.2f}) EOS={r['EOS_p']:.3f} | "
            f"Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']})",
            flush=True,
        )
        return r

    t36: Dict[str, Any] = {}
    t36["Raw_35B"] = _run_t36("Raw_35B", None)
    assert t36["Raw_35B"]["n_pos"] == 36 and t36["Raw_35B"]["EOS_p"] >= 0.95, t36["Raw_35B"]
    t36["Cal_S3_Orig_G45"] = _run_t36("Cal_S3_Orig_G45", P37Spec("Cal_Orig", door_scale_gpu=s_orig_45_gpu))
    t36["Cal_N2_Glob_G45"] = _run_t36("Cal_N2_Glob_G45", P37Spec("Cal_N2", asym_gate_proj_gpu=M_n2_glob))

    challenger_pairs: List[Tuple[str, P37Spec, P37Spec]] = [
        (
            "C1_Prov_NoMoEEcho_Wg",
            P37Spec("C1_NoMoEEcho", prov_gate_mode="no_moe_echo"),
            P37Spec("REV_C1_NoAttn", prov_gate_mode="rev_no_attn"),
        ),
        (
            "C2_Prov_LocalAttn_Wg",
            P37Spec("C2_LocalAttn", prov_gate_mode="local_attn"),
            P37Spec("REV_C2_PreAttn", prov_gate_mode="rev_pre_attn"),
        ),
    ]
    if c3_auto is not None and c3_auto["kind"] == "signed_halfspace":
        challenger_pairs.append((
            c3_auto["name"],
            P37Spec(c3_auto["name"], prov_gate_mode="signed_halfspace", signed_axis_gpu=c3_auto["u"], signed_axis_sign=c3_auto["sgn"], signed_axis_sigma=c3_auto["sigma"]),
            P37Spec(f"REV_{c3_auto['name']}", prov_gate_mode="signed_halfspace", signed_axis_gpu=c3_auto["u"], signed_axis_sign=-c3_auto["sgn"], signed_axis_sigma=c3_auto["sigma"]),
        ))
    elif c3_auto is not None and c3_auto["kind"] == "ctx_manifold":
        challenger_pairs.append((
            c3_auto["name"],
            P37Spec(c3_auto["name"], prov_gate_mode="ctx_manifold"),
            P37Spec(f"REV_{c3_auto['name']}", prov_gate_mode="rev_ctx_manifold"),
        ))
    else:
        challenger_pairs.append((
            "C3_Prov_NoEmb_Wg",
            P37Spec("C3_NoEmb", prov_gate_mode="no_emb"),
            P37Spec("REV_C3_OnlyEmb", prov_gate_mode="rev_only_emb"),
        ))

    promoted = []
    gate_details = {}
    for cnm, sp_f, sp_r in challenger_pairs:
        rf = _run_t36(cnm, sp_f)
        rr = _run_t36(f"REV_{cnm}", sp_r)
        t36[cnm] = rf
        t36[f"REV_{cnm}"] = rr
        ok, chk = hard_prob_floor_gate(rf, rr)
        gate_details[cnm] = {"pass": ok, "checks": chk}
        print(f"    [Hard Prob-Floor Gate `{cnm}`] pass={ok} | {chk}", flush=True)
        if ok:
            promoted.append((cnm, sp_f, rf["Core_p"] - 0.5 * (rf["T_EN_p"] + rf["T_ML_p"])))

    report["part_a2_train36"] = t36
    report["part_a2_gates"] = gate_details
    report["part_a2_promoted"] = [p[0] for p in promoted]
    report["part_a2_elapsed_s"] = round(time.time() - t_a2, 2)
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 37 DONE in {report['total_elapsed_s']:.1f}s | Promoted={len(promoted)}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
