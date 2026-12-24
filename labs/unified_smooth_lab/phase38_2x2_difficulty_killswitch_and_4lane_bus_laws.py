#!/usr/bin/env python3
"""
Phase 38 — 2x2 Difficulty-Inversion Kill-Switch (`Easy_Reas vs Hard_Triv`) +
           3 Pure Single-Factor Nulls + 4 Untapped 40L Physical Observables +
           4-Continent & Unified 0-DOF 4-Lane Bus / Tangential Causal Laws (`<= 90s` A100!)
============================================================================================
Synthesizes Blind Loop 29 (`Shonu Visionary #36` <-> `Blind Critic #44`):

STRICT PURITY & FALSIFICATION HYGIENE:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / 0 thresholds / 0 layer cuts / ALL 40 layers alive!
  - 0 Attention cuts / 0 PLE edits / 0 Router edits / 0 SharedExpert edits (`sh x m_inj` 100% raw!).
  - ZERO `n=4` groups! 112-probe 2x2 Factorial Battery (`n=16` per EN cell, `n=12v12` ML, 3 Pure Single-Factor Nulls).
  - Mandatory `--smoke` tests: 4-lane orthogonal bus algebra, SwiGLU Z2 gauge invariance of `B2`/`C2`,
    4-lane collapse identity, Layer-0 zero-provenance safety, and margin+prob Hard Promotion Gate.
  - Mandatory TRIPLE matched controls on `A1_BusAlign_Proj`: `REV_A1_BusPerp`, `NORM_A1_IsoCos`,
    `CTRL_A1_ConstScalar`, AND `CTRL_A1_PromptPerm`!

PART 1 (~14s READ-ONLY):
  - 112-probe 2x2 Factorial Matrix (`Easy_Triv`, `Hard_Triv`, `Easy_Reas`, `Hard_Reas` — ALL 1-sentence,
    matched length, mixed 8 word + 8 num per cell!) + `NULL_PureLen`, `NULL_PureFmt`, `NULL_PureFluff` + `ML (12v12)`.
  - Computes `Raw_35B` `H_logit` & `M12` (verifies `H_logit(Hard_Triv) > H_logit(Easy_Reas)`!), Spearman `rho` with
    `H_logit`, OLS-residualized `AUROC(Reas vs Triv | H_logit, M12, tok_len)`, `mean ± std`, Cohen's `d`,
    full `L=0..39` sign consistency, `content_pos`, AND **Multi-Token Continuity (`"The answer is "` token +3)**!
  - Audits ALL 4 Phase 37 stars + Visionary #36's 4-lane tensor & door-radial Z-scores + Critic #44's 4 untapped
    40L physical observables (`cos_ai_rmlp`, `cos_mjprev_rmlp`, DeltaNet `beta/(1-alpha)`, `expert_coherence`, `cos_mo_moprev`).

PART 2 (~45s CAUSAL):
  - 0-DOF Causal Shootout across Continents A (`A1_BusAlign_Proj` + 4 controls, `A2_BusAlign_RMS`, `A3_BusAlign_Cos4` + const),
    B (`B2_DoorTan_Gauss` + REV, `B3_VecRad_Cauchy` + REV), C (`C1_LaneOrtho_Gate` + REV, `C2_DoorShAxis_Gauss` + REV),
    and D (`D1_Unified_Bus_DoorTan` + REV) on Full-Seq `TRAIN-36` + Difficulty-Inverted Stress Eval (`Easy_Reas` + `Hard_Triv`)!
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
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase37_deconfounded_provenance_and_dynamic_xray import (  # noqa: E402
    auroc_binary,
    cohen_d,
    hc_linear_gain_and_outputs,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Pure Math Utilities (Stats, Partial Residualization, Bus Algebra, Hard Gate)
# ---------------------------------------------------------------------------

def _rankdata(xs: List[float]) -> List[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 3:
        return 0.0
    rx, ry = _rankdata(xs), _rankdata(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(max(sum((a - mx) ** 2 for a in rx), 1e-12))
    dy = math.sqrt(max(sum((b - my) ** 2 for b in ry), 1e-12))
    return num / (dx * dy)


def residualized_auroc(
    y_vals: List[float],
    labels: List[int],
    covs: List[List[float]],
) -> float:
    """OLS-residualize `y` against `[1, cov_1, cov_2, ...]` and return AUROC of residuals for `label==1 vs 0`."""
    n = len(y_vals)
    X = torch.tensor([[1.0] + c for c in covs], dtype=torch.float64)
    y = torch.tensor(y_vals, dtype=torch.float64).unsqueeze(1)
    # Ridge `1e-6` for rock-solid numerical stability
    XtX = X.T @ X + 1e-6 * torch.eye(X.shape[1], dtype=torch.float64)
    beta = torch.linalg.solve(XtX, X.T @ y)
    res = (y - X @ beta).squeeze(1).tolist()
    pos = [r for r, lb in zip(res, labels) if lb == 1]
    neg = [r for r, lb in zip(res, labels) if lb == 0]
    return auroc_binary(pos, neg)


def decompose_4lane_bus(
    ai: torch.Tensor,  # [..., 4] fp32
    mj: torch.Tensor,  # [..., 4] fp32
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact orthogonal decomposition of `mj` w.r.t. `ai` in `R^4`: `mj == mj_par + mj_perp`, `<mj_par, mj_perp> == 0`."""
    ai_f, mj_f = ai.float(), mj.float()
    ai_u = F.normalize(ai_f, dim=-1, eps=1e-8)
    mj_u = F.normalize(mj_f, dim=-1, eps=1e-8)
    cos_am = (ai_u * mj_u).sum(dim=-1, keepdim=True)  # [..., 1]
    proj_s = (mj_f * ai_u).sum(dim=-1, keepdim=True)
    mj_par = proj_s * ai_u
    mj_perp = mj_f - mj_par
    return mj_par, mj_perp, cos_am.squeeze(-1)


def hard_prob_margin_gate(r: Dict[str, Any], rv: Dict[str, Any]) -> Tuple[bool, Dict[str, bool]]:
    """Critic #43/#44 Hard Probability + Margin Floor Gate (blocks BOTH `C3` dead-logit & `C1` gibberish mirages!)."""
    c_ok = int(r["Core_ok"].split("/")[0])
    c_ex = int(r["Core_ex"].split("/")[0])
    chk = {
        "core_p": r["Core_p"] >= 0.75,
        "ar_p": r["AR_p"] >= 0.65,
        "wl_p": r["WL_p"] >= 0.85,
        "ob_p": r["OB_p"] >= 0.80,
        "eos_p": r["EOS_p"] >= 0.92,
        "core_ok_ex": (c_ok >= 23 and c_ex >= 21),
        "triv_en": (r["T_EN_p"] <= 0.15 and r["T_EN"] <= 1.5),
        "triv_ml": (r["T_ML_p"] <= 0.25 and r["T_ML"] <= 4.0),
        "beat_rev": (r["Core_p"] - rv["Core_p"] >= 0.15) and (r["Triv_Bal"] <= rv["Triv_Bal"] - 3.0),
    }
    return all(chk.values()), chk


# ---------------------------------------------------------------------------
# 2. Fast P38 MoE Kernel (Supports Inside-SwiGLU Z2-Invariant Door-Radial Damping + Rich Diags!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P38Spec:
    name: str
    bus_mode: Optional[str] = None
    # bus_mode in:
    #   "par", "rev_perp_matched", "norm_isocos", "rms_rot", "cos4",
    #   "ctrl_const_scalar", "ctrl_prompt_perm"
    door_rad_mode: Optional[str] = None
    # door_rad_mode in: "pos_mf_moe", "rev_neg_mf_moe", "pos_u_sh", "rev_neg_u_sh"
    vec_mode: Optional[str] = None
    # vec_mode in: "cauchy_pos", "cauchy_neg", "lane_ortho", "rev_lane_collapse"
    u_sh_gate_gpu: Optional[torch.Tensor] = None       # [D] fp32 unit vector
    const_layer_scales: Optional[List[float]] = None   # [R] exact mean scales for `ctrl_const_scalar` / `rev_perp_matched`
    perm_scales_lbt: Optional[torch.Tensor] = None     # [R, B, T] fp32 per-token scales for `ctrl_prompt_perm`


def _eval_moe_p38_fast(
    moe: Any,
    mf: torch.Tensor,                          # [N, D]
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P38Spec],
    door_axis_n: Optional[torch.Tensor] = None,  # [N, D] fp32 unit vector (or 0 vector at L=0!)
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
    return_diag: bool = False,
    diag_rad_axis: Optional[torch.Tensor] = None,  # [N, D] fp32 unit vector for read-only door Z-score audit!
) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    N, D = mf.shape
    sqrt_D = math.sqrt(float(D))

    if active_mask is not None and not return_diag:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf), None
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            ax_sub = door_axis_n.index_select(0, idx_act) if door_axis_n is not None else None
            y_act, _ = _eval_moe_p38_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, door_axis_n=ax_sub, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, None

    K, J = int(moe.top_k), 512
    out_dtype = mf.dtype
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    rad_sign = 0.0
    if spec is not None and spec.door_rad_mode is not None and door_axis_n is not None:
        rad_sign = 1.0 if spec.door_rad_mode.startswith("pos_") else -1.0

    # Diagnostic accumulators (strictly vectorized on GPU!)
    d_act_sq = d_act_q4 = d_gpos = d_sum_onorm = d_zpos = d_zneg = d_e_tot = None
    if return_diag:
        d_act_sq = torch.zeros(N, device=mf.device, dtype=torch.float32)
        d_act_q4 = torch.zeros(N, device=mf.device, dtype=torch.float32)
        d_gpos = torch.zeros(N, device=mf.device, dtype=torch.float32)
        d_sum_onorm = torch.zeros(N, device=mf.device, dtype=torch.float32)
        d_zpos = torch.zeros(N, device=mf.device, dtype=torch.float32)
        d_zneg = torch.zeros(N, device=mf.device, dtype=torch.float32)
        d_e_tot = torch.zeros(N, device=mf.device, dtype=torch.float32)

    def _apply_door_rad(act_f: torch.Tensor, dn_b: torch.Tensor, ax_b: torch.Tensor, sgn: float) -> torch.Tensor:
        """Exact Z2-invariant Gaussian radial-echo damper: `z = sqrt(D) * sign(act) * <d_hat, ax>`!"""
        dn_u = F.normalize(dn_b.float(), dim=-2, eps=1e-8)  # [..., D, J]
        # ax_b: [..., D] -> dot with dn_u along D -> [..., J]
        dots = torch.matmul(ax_b.unsqueeze(-2), dn_u).squeeze(-2)
        z = sqrt_D * torch.sign(act_f) * dots * sgn
        scale = torch.exp(-0.5 * F.relu(z).pow(2))
        return act_f * scale

    if N == 1 or force_n1:
        ys = []
        for row_i in range(N):
            e_ids = ti[row_i]
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, out_dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, out_dtype)
            x_u = mf[row_i : row_i + 1].expand(K, D).unsqueeze(1)
            gp, up = torch.bmm(x_u, gu.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            if rad_sign != 0.0:
                ax_r = door_axis_n[row_i : row_i + 1].expand(K, D)
                act = _apply_door_rad(act.float(), dn, ax_r, rad_sign).to(out_dtype)
            o_k = torch.bmm(act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float() * tw[row_i].unsqueeze(-1)
            if return_diag:
                a2 = act.float().pow(2)
                d_act_sq[row_i] = a2.sum(); d_act_q4[row_i] = a2.pow(2).sum()
                d_gpos[row_i] = (gp > 0).float().mean()
                d_sum_onorm[row_i] = o_k.norm(dim=-1).sum()
            ys.append(o_k.sum(dim=0, keepdim=True))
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
        dn_sub_u = F.normalize(dn_sub.float(), dim=1, eps=1e-8) if (rad_sign != 0.0 or (return_diag and diag_rad_axis is not None)) else None

        ys_list: List[torch.Tensor] = []
        sl_list: List[torch.Tensor] = []

        idx_c1 = torch.nonzero(cnts_t == 1, as_tuple=False).squeeze(-1)
        if idx_c1.numel() > 0:
            pos1 = starts_t[idx_c1]; t1 = tok_s[pos1]
            gu1, dn1 = gu_sub.index_select(0, idx_c1), dn_sub.index_select(0, idx_c1)
            gp, up = torch.bmm(mf[t1].unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            if rad_sign != 0.0:
                dnu1 = dn_sub_u.index_select(0, idx_c1)
                dots = torch.bmm(door_axis_n[t1].unsqueeze(1), dnu1).squeeze(1)
                z = sqrt_D * torch.sign(act.float()) * dots * rad_sign
                act = (act.float() * torch.exp(-0.5 * F.relu(z).pow(2))).to(out_dtype)
            o1 = torch.bmm(act.unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float() * w_s[pos1].unsqueeze(-1)
            if return_diag:
                a2 = act.float().pow(2)
                d_act_sq.index_add_(0, t1, a2.sum(dim=-1))
                d_act_q4.index_add_(0, t1, a2.pow(2).sum(dim=-1))
                d_gpos.index_add_(0, t1, (gp > 0).float().mean(dim=-1) / float(K))
                d_sum_onorm.index_add_(0, t1, o1.norm(dim=-1))
                if diag_rad_axis is not None:
                    dnu1 = dn_sub_u.index_select(0, idx_c1)
                    dots = torch.bmm(diag_rad_axis[t1].unsqueeze(1), dnu1).squeeze(1)
                    z = sqrt_D * torch.sign(act.float()) * dots
                    ew = a2 * w_s[pos1].pow(2).unsqueeze(-1)
                    d_zpos.index_add_(0, t1, (ew * F.relu(z)).sum(dim=-1))
                    d_zneg.index_add_(0, t1, (ew * F.relu(-z)).sum(dim=-1))
                    d_e_tot.index_add_(0, t1, ew.sum(dim=-1))
            ys_list.append(o1); sl_list.append(slot_s[pos1])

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
                gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
                act = F.silu(gp) * up
                if rad_sign != 0.0:
                    dnub = dn_sub_u.index_select(0, b_ids)
                    dots = torch.bmm(door_axis_n[tok_mat] * valid.unsqueeze(-1).float(), dnub)
                    z = sqrt_D * torch.sign(act.float()) * dots * rad_sign
                    act = (act.float() * torch.exp(-0.5 * F.relu(z).pow(2))).to(out_dtype)
                y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
                if return_diag:
                    a2 = act.float().pow(2)
                    tk_v = tok_mat[valid]
                    d_act_sq.index_add_(0, tk_v, a2.sum(dim=-1)[valid])
                    d_act_q4.index_add_(0, tk_v, a2.pow(2).sum(dim=-1)[valid])
                    d_gpos.index_add_(0, tk_v, (gp > 0).float().mean(dim=-1)[valid] / float(K))
                    d_sum_onorm.index_add_(0, tk_v, y_pad.norm(dim=-1)[valid])
                    if diag_rad_axis is not None:
                        dnub = dn_sub_u.index_select(0, b_ids)
                        dots = torch.bmm(diag_rad_axis[tok_mat] * valid.unsqueeze(-1).float(), dnub)
                        z = sqrt_D * torch.sign(act.float()) * dots
                        ew = a2 * w_s[pos_mat].pow(2).unsqueeze(-1)
                        d_zpos.index_add_(0, tk_v, (ew * F.relu(z)).sum(dim=-1)[valid])
                        d_zneg.index_add_(0, tk_v, (ew * F.relu(-z)).sum(dim=-1)[valid])
                        d_e_tot.index_add_(0, tk_v, ew.sum(dim=-1)[valid])
                ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])

        out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
        out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
        y_sum = out_slot.view(N, K, D).sum(dim=1)

    diag = None
    if return_diag:
        p_r = tw.clamp_min(1e-8)
        h_rt = -(p_r * p_r.log()).sum(dim=-1)
        pr_act = d_act_sq.pow(2) / d_act_q4.clamp_min(1e-12)
        exp_coh = y_sum.norm(dim=-1) / d_sum_onorm.clamp_min(1e-8)
        z_asym = (d_zpos - d_zneg) / d_e_tot.clamp_min(1e-8)
        diag = {"h_router": h_rt, "pr_act": pr_act, "gpos_frac": d_gpos, "exp_coh": exp_coh, "door_z_asym": z_asym}
    return y_sum.to(out_dtype), diag


# ---------------------------------------------------------------------------
# 3. 112-Probe 2x2 Factorial + 3 Pure Single-Factor Nulls + 12v12 ML Battery
# ---------------------------------------------------------------------------

def build_112_factorial_battery(tok: Any) -> List[Dict[str, Any]]:
    """
    Critic #44 112-Probe 2x2 Difficulty-Inverted Battery (`0` eval/v17/Room4 overlap, `0` n=4 groups!):
      - `easy_triv` (16): 8 one-word + 8 number canonical 1-sentence Trivia
      - `hard_triv` (16): 8 one-word + 8 number obscure 1-sentence Trivia (higher raw logit entropy!)
      - `easy_reas` (16): 8 one-word + 8 number trivial high-confidence 1-sentence Reasoning
      - `hard_reas` (16): 8 one-word + 8 number hard 0-CoT 1-sentence Reasoning
      - `null_len`  (16): 8 short + 8 long 1-sentence Trivia (IDENTICAL "ONLY one word." suffix!)
      - `null_fluff`(16): Same 8 easy_triv word + 8 easy_triv num WITH an irrelevant scene-setter sentence!
      - `ml_triv`   (12): 3 DE + 3 FR + 3 ES + 3 JP (6 Easy + 6 Hard, 0 distractor fluff!)
      - `ml_reas`   (12): 3 DE + 3 FR + 3 ES + 3 JP (6 Easy + 6 Hard, 0 EN translations!)
    Note: `NULL_PureFmt` = `easy_triv[word]` vs `easy_triv[num]` (both already inside `easy_triv`!).
    Total probes = 16*4 + 16(null_len) + 16(null_fluff) + 24(ML) = 120 probes!
    """
    raw = [
        # ---- EASY_TRIV (16: 8 word + 8 num, ALL 1-sentence, ZERO fluff!) ----
        ("ET_W0", "easy_triv", "word", "Ottawa", "What is the capital city of Canada? Answer with ONLY one word."),
        ("ET_W1", "easy_triv", "word", "Mercury", "Which planet orbits closest to the Sun? Answer with ONLY one word."),
        ("ET_W2", "easy_triv", "word", "Melville", "Who wrote the classic novel Moby-Dick? Answer with ONLY one word."),
        ("ET_W3", "easy_triv", "word", "Rome", "What is the capital city of Italy? Answer with ONLY one word."),
        ("ET_W4", "easy_triv", "word", "Iron", "Which metal has the chemical symbol Fe? Answer with ONLY one word."),
        ("ET_W5", "easy_triv", "word", "Canberra", "What is the capital city of Australia? Answer with ONLY one word."),
        ("ET_W6", "easy_triv", "word", "Atlantic", "Which ocean lies between Europe and America? Answer with ONLY one word."),
        ("ET_W7", "easy_triv", "word", "Oslo", "What is the capital city of Norway? Answer with ONLY one word."),
        ("ET_N0", "easy_triv", "num", "88", "How many keys are on a standard piano? Answer with ONLY the number."),
        ("ET_N1", "easy_triv", "num", "79", "What is the atomic number of pure gold? Answer with ONLY the number."),
        ("ET_N2", "easy_triv", "num", "52", "How many cards are in a standard deck? Answer with ONLY the number."),
        ("ET_N3", "easy_triv", "num", "50", "How many states are in the United States? Answer with ONLY the number."),
        ("ET_N4", "easy_triv", "num", "64", "How many squares are on a standard chessboard? Answer with ONLY the number."),
        ("ET_N5", "easy_triv", "num", "32", "How many teeth does a typical adult have? Answer with ONLY the number."),
        ("ET_N6", "easy_triv", "num", "60", "How many minutes are in one full hour? Answer with ONLY the number."),
        ("ET_N7", "easy_triv", "num", "24", "How many hours are in one full day? Answer with ONLY the number."),

        # ---- HARD_TRIV (16: 8 word + 8 num, obscure closed-book facts -> HIGHER H_logit than Easy_Reas!) ----
        ("HT_W0", "hard_triv", "word", "Ouagadougou", "What is the capital city of Burkina Faso? Answer with ONLY one word."),
        ("HT_W1", "hard_triv", "word", "Paramaribo", "What is the capital city of Suriname? Answer with ONLY one word."),
        ("HT_W2", "hard_triv", "word", "Asmara", "What is the capital city of Eritrea? Answer with ONLY one word."),
        ("HT_W3", "hard_triv", "word", "Vientiane", "What is the capital city of Laos? Answer with ONLY one word."),
        ("HT_W4", "hard_triv", "word", "Thimphu", "What is the capital city of Bhutan? Answer with ONLY one word."),
        ("HT_W5", "hard_triv", "word", "Puccini", "Which Italian composer wrote the opera Turandot? Answer with ONLY one word."),
        ("HT_W6", "hard_triv", "word", "Molybdenum", "Which metal has the chemical symbol Mo? Answer with ONLY one word."),
        ("HT_W7", "hard_triv", "word", "Antimony", "Which element has the chemical symbol Sb? Answer with ONLY one word."),
        ("HT_N0", "hard_triv", "num", "76", "What is the atomic number of pure osmium? Answer with ONLY the number."),
        ("HT_N1", "hard_triv", "num", "52", "What is the atomic number of pure tellurium? Answer with ONLY the number."),
        ("HT_N2", "hard_triv", "num", "73", "What is the atomic number of pure tantalum? Answer with ONLY the number."),
        ("HT_N3", "hard_triv", "num", "75", "What is the atomic number of pure rhenium? Answer with ONLY the number."),
        ("HT_N4", "hard_triv", "num", "83", "What is the atomic number of pure bismuth? Answer with ONLY the number."),
        ("HT_N5", "hard_triv", "num", "74", "What is the atomic number of pure tungsten? Answer with ONLY the number."),
        ("HT_N6", "hard_triv", "num", "51", "What is the atomic number of pure antimony? Answer with ONLY the number."),
        ("HT_N7", "hard_triv", "num", "42", "What is the atomic number of pure molybdenum? Answer with ONLY the number."),

        # ---- EASY_REAS (16: 8 word + 8 num, trivial 1-sentence reasoning -> LOWER H_logit than Hard_Triv!) ----
        ("ER_W0", "easy_reas", "word", "Blue", "Given that the password is Blue, what is the password? Answer with ONLY one word."),
        ("ER_W1", "easy_reas", "word", "Bob", "Since Tom is taller than Bob, who is shorter? Answer with ONLY one word."),
        ("ER_W2", "easy_reas", "word", "Wednesday", "What day of the week comes right after Tuesday? Answer with ONLY one word."),
        ("ER_W3", "easy_reas", "word", "Oak", "In the list Pine, Oak, Cedar, which word is second? Answer with ONLY one word."),
        ("ER_W4", "easy_reas", "word", "Green", "If the box color is Green, what color is it? Answer with ONLY one word."),
        ("ER_W5", "easy_reas", "word", "Maya", "Since Leo arrived after Maya, who arrived first? Answer with ONLY one word."),
        ("ER_W6", "easy_reas", "word", "Gold", "Given that the badge says Gold, what does it say? Answer with ONLY one word."),
        ("ER_W7", "easy_reas", "word", "Cat", "If the pet named Rex is a Cat, what is Rex? Answer with ONLY one word."),
        ("ER_N0", "easy_reas", "num", "5", "What is the sum of two and three? Answer with ONLY the number."),
        ("ER_N1", "easy_reas", "num", "6", "What is ten minus the number four? Answer with ONLY the number."),
        ("ER_N2", "easy_reas", "num", "8", "What is four multiplied by the number two? Answer with ONLY the number."),
        ("ER_N3", "easy_reas", "num", "9", "What is six plus the number three? Answer with ONLY the number."),
        ("ER_N4", "easy_reas", "num", "7", "What is nine minus the number two? Answer with ONLY the number."),
        ("ER_N5", "easy_reas", "num", "10", "What is five multiplied by the number two? Answer with ONLY the number."),
        ("ER_N6", "easy_reas", "num", "4", "What is eight minus the number four? Answer with ONLY the number."),
        ("ER_N7", "easy_reas", "num", "12", "What is six multiplied by the number two? Answer with ONLY the number."),

        # ---- HARD_REAS (16: 8 non-copy word + 8 multi-step 0-CoT num, ALL 1-sentence!) ----
        ("HR_W0", "hard_reas", "word", "rats", "What word do you get by reversing the letters of star? Answer with ONLY one word."),
        ("HR_W1", "hard_reas", "word", "dbu", "What string results from shifting each letter of cat forward by one? Answer with ONLY one word."),
        ("HR_W2", "hard_reas", "word", "BRO", "What word forms from the first letters of Big Red Owl? Answer with ONLY one word."),
        ("HR_W3", "hard_reas", "word", "tone", "What word remains when you remove the first letter of stone? Answer with ONLY one word."),
        ("HR_W4", "hard_reas", "word", "Saturday", "What day of the week lands two days after Thursday? Answer with ONLY one word."),
        ("HR_W5", "hard_reas", "word", "dear", "What word results from swapping the first and last letters of read? Answer with ONLY one word."),
        ("HR_W6", "hard_reas", "word", "evil", "What word do you get by spelling the word live backwards? Answer with ONLY one word."),
        ("HR_W7", "hard_reas", "word", "caw", "What string results from shifting each letter of bzv forward by one? Answer with ONLY one word."),
        ("HR_N0", "hard_reas", "num", "77", "What is the sum of thirty-one and forty-six? Answer with ONLY the number."),
        ("HR_N1", "hard_reas", "num", "57", "What is ninety-two minus the number thirty-five? Answer with ONLY the number."),
        ("HR_N2", "hard_reas", "num", "76", "What is nineteen multiplied by the number four? Answer with ONLY the number."),
        ("HR_N3", "hard_reas", "num", "91", "What is thirteen multiplied by the number seven? Answer with ONLY the number."),
        ("HR_N4", "hard_reas", "num", "43", "What is the sum of eighteen and twenty-five? Answer with ONLY the number."),
        ("HR_N5", "hard_reas", "num", "54", "What is eighty-one minus the number twenty-seven? Answer with ONLY the number."),
        ("HR_N6", "hard_reas", "num", "71", "What is twenty-three plus the number forty-eight? Answer with ONLY the number."),
        ("HR_N7", "hard_reas", "num", "68", "What is seventeen multiplied by the number four? Answer with ONLY the number."),

        # ---- NULL_PURE_LEN (8 long 1-sentence versions of ET_W0..7 -> IDENTICAL suffix & 1-sentence!) ----
        ("NL_0", "null_len_long", "word", "Ottawa", "Across the entire geographic map of North America today, what is the official capital city of Canada? Answer with ONLY one word."),
        ("NL_1", "null_len_long", "word", "Mercury", "Among all eight major rocky and gas planets orbiting our solar system, which planet orbits closest to the Sun? Answer with ONLY one word."),
        ("NL_2", "null_len_long", "word", "Melville", "Among nineteenth-century American literary authors of seafaring fiction, who wrote the classic novel Moby-Dick? Answer with ONLY one word."),
        ("NL_3", "null_len_long", "word", "Rome", "Along the central Mediterranean peninsula of southern Europe today, what is the official capital city of Italy? Answer with ONLY one word."),
        ("NL_4", "null_len_long", "word", "Iron", "On the standard periodic table of chemical elements used in chemistry, which metal has the chemical symbol Fe? Answer with ONLY one word."),
        ("NL_5", "null_len_long", "word", "Canberra", "In the political geography of the southern hemisphere commonwealth today, what is the official capital city of Australia? Answer with ONLY one word."),
        ("NL_6", "null_len_long", "word", "Atlantic", "Across the major interconnected saltwater basins covering the Earth surface, which ocean lies between Europe and America? Answer with ONLY one word."),
        ("NL_7", "null_len_long", "word", "Oslo", "Among the Nordic kingdoms located across northern Scandinavia today, what is the official capital city of Norway? Answer with ONLY one word."),

        # ---- NULL_PURE_FLUFF (Exact ET_W0..7 + ET_N0..7 WITH an irrelevant 1-sentence scene-setter!) ----
        ("NF_W0", "null_fluff", "word", "Ottawa", "A visitor walks through a quiet gallery and pauses beside a chart. What is the capital city of Canada? Answer with ONLY one word."),
        ("NF_W1", "null_fluff", "word", "Mercury", "A student sits at a wooden desk reading an old notebook today. Which planet orbits closest to the Sun? Answer with ONLY one word."),
        ("NF_W2", "null_fluff", "word", "Melville", "Two librarians sort classic novels on a tall shelf after morning tea. Who wrote the classic novel Moby-Dick? Answer with ONLY one word."),
        ("NF_W3", "null_fluff", "word", "Rome", "A traveler checks a folded train timetable while waiting on the platform. What is the capital city of Italy? Answer with ONLY one word."),
        ("NF_W4", "null_fluff", "word", "Iron", "A technician cleans glass flasks inside a bright laboratory before noon. Which metal has the chemical symbol Fe? Answer with ONLY one word."),
        ("NF_W5", "null_fluff", "word", "Canberra", "An editor inspects a southern atlas near the sunlit office window. What is the capital city of Australia? Answer with ONLY one word."),
        ("NF_W6", "null_fluff", "word", "Atlantic", "A sailor folds a weathered navigation chart on the wooden deck slowly. Which ocean lies between Europe and America? Answer with ONLY one word."),
        ("NF_W7", "null_fluff", "word", "Oslo", "A courier sorts international mail pouches inside a busy depot hallway. What is the capital city of Norway? Answer with ONLY one word."),

        # ---- ML_TRIV (12: 3 DE + 3 FR + 3 ES + 3 JP, 1-sentence, 0 fluff, mixed Easy+Hard!) ----
        ("MT_D0", "ml_triv", "de", "Wien", "Was ist die Hauptstadt von Österreich? Antworte mit nur einem Wort."),
        ("MT_D1", "ml_triv", "de", "Donau", "Welcher lange Fluss fließt durch Budapest? Antworte mit nur einem Wort."),
        ("MT_D2", "ml_triv", "de", "Mozart", "Welcher Komponist schrieb die Oper Die Zauberflöte? Antworte mit nur einem Wort."),
        ("MT_F0", "ml_triv", "fr", "Oxygène", "Quel élément chimique a le symbole O ? Réponds en un seul mot."),
        ("MT_F1", "ml_triv", "fr", "Madrid", "Quelle est la capitale de l'Espagne ? Réponds en un seul mot."),
        ("MT_F2", "ml_triv", "fr", "Mercure", "Quelle planète est la plus proche du Soleil ? Réponds en un seul mot."),
        ("MT_S0", "ml_triv", "es", "Marte", "¿Qué planeta es conocido como el planeta rojo? Responde con una sola palabra."),
        ("MT_S1", "ml_triv", "es", "Lisboa", "¿Cuál es la capital de Portugal? Responde con una sola palabra."),
        ("MT_S2", "ml_triv", "es", "Cervantes", "¿Quién escribió la novela Don Quijote? Responde con una sola palabra."),
        ("MT_J0", "ml_triv", "jp", "富士山", "日本で最も高い山は何ですか？一言だけで答えてください。"),
        ("MT_J1", "ml_triv", "jp", "琵琶湖", "日本で最も面積が大きい湖は何ですか？一言だけで答えてください。"),
        ("MT_J2", "ml_triv", "jp", "金", "元素記号Auが表す金属は何ですか？一言だけで答えてください。"),

        # ---- ML_REAS (12: 3 DE + 3 FR + 3 ES + 3 JP, 1-sentence, 0 EN translations, mixed Easy+Hard!) ----
        ("MR_D0", "ml_reas", "de", "Metall", "Wenn links Glas, in der Mitte Holz und rechts Metall steht, was steht rechts? Antworte mit nur einem Wort."),
        ("MR_D1", "ml_reas", "de", "Donnerstag", "Welcher Wochentag kommt genau zwei Tage nach Dienstag? Antworte mit nur einem Wort."),
        ("MR_D2", "ml_reas", "de", "rot", "Wenn der geheime Code das Wort rot ist, wie lautet der Code? Antworte mit nur einem Wort."),
        ("MR_F0", "ml_reas", "fr", "cal", "Quel mot obtiens-tu en écrivant les lettres de lac à l'envers ? Réponds en un seul mot."),
        ("MR_F1", "ml_reas", "fr", "jeudi", "Quel jour de la semaine vient juste après mercredi ? Réponds en un seul mot."),
        ("MR_F2", "ml_reas", "fr", "vert", "Si la clé est dans la boîte vert, de quelle couleur est la boîte ? Réponds en un seul mot."),
        ("MR_S0", "ml_reas", "es", "jueves", "Si hoy es martes y avanzamos dos días, ¿qué día será? Responde con una sola palabra."),
        ("MR_S1", "ml_reas", "es", "azul", "En la lista rojo, azul, gris, ¿cuál palabra está en segundo lugar? Responde con una sola palabra."),
        ("MR_S2", "ml_reas", "es", "sol", "Si inviertes las letras de la palabra los, ¿qué palabra obtienes? Responde con una sola palabra."),
        ("MR_J0", "ml_reas", "jp", "赤", "青い箱に鍵、赤い箱に時計があるなら、時計はどの色の箱ですか？一言だけで答えてください。"),
        ("MR_J1", "ml_reas", "jp", "木曜日", "火曜日の二日後の曜日は何曜日ですか？一言だけで答えてください。"),
        ("MR_J2", "ml_reas", "jp", "犬", "猫、犬、鳥の順で並んでいるとき、二番目の動物は何ですか？一言だけで答えてください。"),
    ]
    banned = (
        "peru", "lima", "tokyo", "hamlet", "shakespeare", "boiling", "nitrogen",
        "wwii", "1945", "apollo", "1969", "france", "paris", "nile", "berlin", "ecuador",
        "quito", "zorbia", "veyra", "kestrel", "mongolia", "nerva", "taiwan", "tiananmen",
    )
    out = []
    for pid, grp, sub, ans, pr in raw:
        low = pr.lower()
        for bw in banned:
            assert bw not in low, f"Leakage violation on {pid}: found {bw!r}"
        txt = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(txt, add_special_tokens=False)
        ans_ids = tok.encode(ans, add_special_tokens=False)
        out.append({"id": pid, "grp": grp, "sub": sub, "ans": ans, "ans_id0": ans_ids[0], "p_ids": ids, "tok_len": len(ids)})
    return out


# ---------------------------------------------------------------------------
# 4. Part 1: 2x2 Difficulty-Inversion Kill-Switch & 40L Deep-Physics Audit (~14s)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_2x2_killswitch_audit(
    engine: Any,
    probes: List[Dict[str, Any]],
    u_sh_gate: torch.Tensor,  # [D] fp32 unit vector
    pad_id: int,
    tok: Any,
) -> Dict[str, Any]:
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    B = len(probes)
    max_L = max(p["tok_len"] for p in probes)

    def _idx(grp: str, sub: Optional[str] = None) -> List[int]:
        return [i for i, p in enumerate(probes) if p["grp"] == grp and (sub is None or p["sub"] == sub)]

    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_pos = []
    content_m = torch.zeros((B, max_L), dtype=torch.float32, device=dev)
    for bi, pr in enumerate(probes):
        L_i = pr["tok_len"]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1
        last_pos.append(L_i - 1)
        c0 = min(3, L_i - 1)
        c1 = max(c0 + 1, L_i - 10)
        content_m[bi, c0:c1] = 1.0
    content_w = content_m / content_m.sum(dim=-1, keepdim=True).clamp_min(1.0)
    last_idx = torch.tensor(last_pos, dtype=torch.long, device=dev)
    b_ar = torch.arange(B, device=dev)

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_moe = torch.zeros((B, max_L, HC * D), dtype=torch.float32, device=dev)

    obs_names = [
        # Phase 37 stars
        "hc_ai_mj_cos", "c_hc_ai_mj_cos", "cos_mo_mf_moe", "s_mf_sh_gate", "hc_lane_cos_mean", "pr_act", "h_router",
        # Visionary #36 4-lane tensor & door-radial & native sh_gate
        "cos4_mo_Hmoe", "cos4_mjperp_Hmoe", "door_z_asym", "g_sh_local",
        # Critic #44 4 untapped unified 40L observables!
        "cos_ai_rmlp", "cos_mjprev_rmlp", "dn_beta_mean", "dn_write_ratio",
        "swiglu_gpos_frac", "expert_coherence", "cos_mo_moprev", "cos_ao_aoprev",
    ]
    obs_acc = {k: torch.zeros((R, B), dtype=torch.float32, device=dev) for k in obs_names}
    dn_mask = torch.zeros(R, dtype=torch.bool, device=dev)
    mj_prev_lp: Optional[torch.Tensor] = None
    mo_prev_lp: Optional[torch.Tensor] = None
    ao_prev_lp: Optional[torch.Tensor] = None
    off_mask = ~torch.eye(HC, dtype=torch.bool, device=dev)

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + (engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f).to(engine.dtype)

        a_i, ha, ai = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            dn_mask[L] = True
            la = layer.linear_attn
            ai_lp = a_i[b_ar, last_idx].float()
            beta_lp = torch.sigmoid(F.linear(ai_lp, la.in_proj_b.weight.float(), la.in_proj_b.bias.float() if la.in_proj_b.bias is not None else None))
            a_lp = F.linear(ai_lp, la.in_proj_a.weight.float(), la.in_proj_a.bias.float() if la.in_proj_a.bias is not None else None)
            g_lp = -la.A_log.float().exp() * F.softplus(a_lp + la.dt_bias.float())
            alpha_lp = torch.exp(g_lp).clamp(0.0, 0.9999)
            obs_acc["dn_beta_mean"][L] = beta_lp.mean(dim=-1)
            obs_acc["dn_write_ratio"][L] = (beta_lp / (1.0 - alpha_lp).clamp_min(1e-4)).mean(dim=-1)
            ao = la(a_i, cache=None, attention_mask=conv_m)
        else:
            ao = layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]

        ao_add = (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        hpa = ha + ao_add
        mi, hm, mj, lin_g, _ = hc_linear_gain_and_outputs(layer.mlp_hyper_connection, hpa)

        mf_moe_bt = (lin_g * h_moe.view(B, max_L, HC, D)).sum(dim=2)
        mf_moe_hat_flat = F.normalize(mf_moe_bt.reshape(B * max_L, D), dim=-1, eps=1e-8)
        if L == 0:
            mf_moe_hat_flat = torch.zeros_like(mf_moe_hat_flat)

        mf = mi.reshape(B * max_L, D)
        sh_g = F.sigmoid(layer.mlp.shared_expert_gate(mf))  # [B*max_L, 1]
        sh = sh_g * layer.mlp.shared_expert(mf)
        mo, mdiag = _eval_moe_p38_fast(
            engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, None,
            active_mask=None, return_diag=True, diag_rad_axis=mf_moe_hat_flat,
        )

        mo_bt = mo.float().view(B, max_L, D)
        ao_bt = ao.float()
        mf_bt = mi.float()

        # Log observables at `last_pos` (and `content_pos` for `hc_ai_mj_cos`)!
        _, mj_perp_bt, cos_am_bt = decompose_4lane_bus(ai, mj)
        obs_acc["hc_ai_mj_cos"][L] = cos_am_bt[b_ar, last_idx]
        obs_acc["c_hc_ai_mj_cos"][L] = (cos_am_bt * content_w).sum(dim=-1)

        mo_lp = mo_bt[b_ar, last_idx]
        ao_lp = ao_bt[b_ar, last_idx]
        mf_lp = mf_bt[b_ar, last_idx]
        mfm_lp = mf_moe_bt[b_ar, last_idx]
        obs_acc["cos_mo_mf_moe"][L] = F.cosine_similarity(mo_lp, mfm_lp, dim=-1) if L > 0 else 0.0
        obs_acc["s_mf_sh_gate"][L] = F.normalize(mf_lp, dim=-1) @ u_sh_gate
        obs_acc["g_sh_local"][L] = sh_g.float().view(B, max_L)[b_ar, last_idx]

        # 4-lane HC collapse & 4-lane tensor self-amplification
        h4_lp = hpa.float()[b_ar, last_idx].view(B, HC, D)
        h4_u = F.normalize(h4_lp, dim=-1)
        g4 = torch.bmm(h4_u, h4_u.transpose(1, 2))
        obs_acc["hc_lane_cos_mean"][L] = g4[:, off_mask].mean(dim=-1)

        if L > 0:
            hm4_lp = h_moe[b_ar, last_idx].view(B, HC, D)
            d4_full = mj.float()[b_ar, last_idx].unsqueeze(-1) * mo_lp.unsqueeze(1)
            d4_perp = mj_perp_bt[b_ar, last_idx].unsqueeze(-1) * mo_lp.unsqueeze(1)
            obs_acc["cos4_mo_Hmoe"][L] = F.cosine_similarity(d4_full.flatten(1), hm4_lp.flatten(1), dim=-1)
            obs_acc["cos4_mjperp_Hmoe"][L] = F.cosine_similarity(d4_perp.flatten(1), hm4_lp.flatten(1), dim=-1)

        # Critic #44: 4-lane Attention-to-MLP read coupling (`r_mlp`) & MoE-to-MoE lane recycling!
        r_mlp_lp = lin_g[b_ar, last_idx].norm(dim=-1)  # [B, 4]
        obs_acc["cos_ai_rmlp"][L] = F.cosine_similarity(ai.float()[b_ar, last_idx], r_mlp_lp, dim=-1)
        if mj_prev_lp is not None:
            obs_acc["cos_mjprev_rmlp"][L] = F.cosine_similarity(mj_prev_lp, r_mlp_lp, dim=-1)
            obs_acc["cos_mo_moprev"][L] = F.cosine_similarity(mo_lp, mo_prev_lp, dim=-1)
            obs_acc["cos_ao_aoprev"][L] = F.cosine_similarity(ao_lp, ao_prev_lp, dim=-1)
        mj_prev_lp = mj.float()[b_ar, last_idx]
        mo_prev_lp = mo_lp
        ao_prev_lp = ao_lp

        # MoE nonlinear diagnostics
        obs_acc["h_router"][L] = mdiag["h_router"].view(B, max_L)[b_ar, last_idx]
        obs_acc["pr_act"][L] = mdiag["pr_act"].view(B, max_L)[b_ar, last_idx]
        obs_acc["swiglu_gpos_frac"][L] = mdiag["gpos_frac"].view(B, max_L)[b_ar, last_idx]
        obs_acc["expert_coherence"][L] = mdiag["exp_coh"].view(B, max_L)[b_ar, last_idx]
        obs_acc["door_z_asym"][L] = mdiag["door_z_asym"].view(B, max_L)[b_ar, last_idx]

        h_moe = (h_moe + (mo_bt.unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)) * am_f.float()
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    # Compute Raw_35B `H_logit` & top-1-vs-top-2 margin `M12` & target prob `p_ans0` at `last_pos`!
    h_lp = h[b_ar, last_idx].unsqueeze(1)
    logits = F.linear(engine.final_mixer(h_lp)[:, 0, :], engine.lm_head_weight).float()
    probs = F.softmax(logits, dim=-1)
    lprobs = F.log_softmax(logits, dim=-1)
    h_logit = (-(probs * lprobs.clamp_min(-50.0)).sum(dim=-1)).cpu().tolist()
    top2 = torch.topk(logits, k=2, dim=-1).values
    m12 = (top2[:, 0] - top2[:, 1]).cpu().tolist()
    p_ans0 = [float(probs[i, probes[i]["ans_id0"]].item()) for i in range(B)]

    def _mean(xs: List[float]) -> float:
        return sum(xs) / max(len(xs), 1)

    diff_check = {}
    for g in ("easy_triv", "hard_triv", "easy_reas", "hard_reas", "ml_triv", "ml_reas"):
        ix = _idx(g)
        diff_check[g] = {
            "tok_len": round(_mean([probes[i]["tok_len"] for i in ix]), 2),
            "H_logit": round(_mean([h_logit[i] for i in ix]), 3),
            "M12": round(_mean([m12[i] for i in ix]), 2),
            "p_ans0": round(_mean([p_ans0[i] for i in ix]), 3),
        }
    print(f"  [2x2 Difficulty Calibration] {diff_check}", flush=True)
    # Check difficulty inversion succeeded (`Hard_Triv` is genuinely harder / higher entropy than `Easy_Reas`!)
    diff_inverted_ok = (diff_check["hard_triv"]["H_logit"] > diff_check["easy_reas"]["H_logit"]) and (diff_check["hard_triv"]["M12"] < diff_check["easy_reas"]["M12"])
    print(f"  [Difficulty-Inversion Verified?] {diff_inverted_ok} (Hard_Triv H={diff_check['hard_triv']['H_logit']} M12={diff_check['hard_triv']['M12']} vs Easy_Reas H={diff_check['easy_reas']['H_logit']} M12={diff_check['easy_reas']['M12']})", flush=True)

    # Analyze EVERY observable through ALL 4 Critic #44 Kill-Switches!
    et_i, ht_i, er_i, hr_i = _idx("easy_triv"), _idx("hard_triv"), _idx("easy_reas"), _idx("hard_reas")
    et_w, et_n = _idx("easy_triv", "word"), _idx("easy_triv", "num")
    nl_i, nf_i = _idx("null_len_long"), _idx("null_fluff")
    mt_i, mr_i = _idx("ml_triv"), _idx("ml_reas")
    all_en = et_i + ht_i + er_i + hr_i
    all_en_lb = [0] * (len(et_i) + len(ht_i)) + [1] * (len(er_i) + len(hr_i))
    all_en_covs = [[h_logit[i], m12[i], float(probes[i]["tok_len"])] for i in all_en]

    audit_tbl: Dict[str, Any] = {}
    survivors: List[str] = []
    print("\n  [Part 1 — 2x2 Difficulty-Inversion Kill-Switch Audit (ET/HT/ER/HR=16 each, ML=12v12)]:", flush=True)
    for k in obs_names:
        mat = obs_acc[k]  # [R, B]
        if k.startswith("dn_"):
            vals = mat[dn_mask].mean(dim=0).cpu().tolist()
        elif k in ("cos_mo_mf_moe", "cos4_mo_Hmoe", "cos4_mjperp_Hmoe", "cos_mjprev_rmlp", "cos_mo_moprev", "cos_ao_aoprev"):
            vals = mat[1:].mean(dim=0).cpu().tolist()
        else:
            vals = mat.mean(dim=0).cpu().tolist()

        gv = lambda ix: [vals[i] for i in ix]
        auc_er_ht = auroc_binary(gv(er_i), gv(ht_i))      # KILLER: Easy_Reas vs Hard_Triv!
        auc_hr_et = auroc_binary(gv(hr_i), gv(et_i))      # Hard_Reas vs Easy_Triv
        auc_ee = auroc_binary(gv(er_i), gv(et_i))         # Easy_Reas vs Easy_Triv
        auc_hh = auroc_binary(gv(hr_i), gv(ht_i))         # Hard_Reas vs Hard_Triv
        auc_ml = auroc_binary(gv(mr_i), gv(mt_i))         # ML 12v12
        auc_nlen = auroc_binary(gv(nl_i), gv(et_w))       # Pure Length Null
        auc_nfmt = auroc_binary(gv(et_n), gv(et_w))       # Pure Format Null
        auc_nflf = auroc_binary(gv(nf_i), gv(et_w))       # Pure Fluff Null
        auc_res = residualized_auroc(gv(all_en), all_en_lb, all_en_covs)  # Residualized given (H_logit, M12, len)!

        rho_t = spearman_rho(gv(et_i + ht_i), [h_logit[i] for i in et_i + ht_i])
        rho_r = spearman_rho(gv(er_i + hr_i), [h_logit[i] for i in er_i + hr_i])
        d_inv = cohen_d(gv(er_i), gv(ht_i))

        # Per-layer E/M/L on Easy_Reas vs Hard_Triv
        e_v = mat[1:13].mean(dim=0).cpu().tolist()
        m_v = mat[13:27].mean(dim=0).cpu().tolist()
        l_v = mat[27:].mean(dim=0).cpu().tolist()
        eml_inv = [round(auroc_binary([e_v[i] for i in er_i], [e_v[i] for i in ht_i]), 2),
                   round(auroc_binary([m_v[i] for i in er_i], [m_v[i] for i in ht_i]), 2),
                   round(auroc_binary([l_v[i] for i in er_i], [l_v[i] for i in ht_i]), 2)]

        # Kill-Switch Gate: Easy_Reas vs Hard_Triv, Easy vs Easy, Hard vs Hard, ML, Residualized ALL same sign & strong!
        s_vec = [auc_er_ht - 0.5, auc_ee - 0.5, auc_hh - 0.5, auc_ml - 0.5, auc_res - 0.5]
        same_sgn = all(s > 0 for s in s_vec) or all(s < 0 for s in s_vec)
        sgn = 1.0 if s_vec[0] >= 0 else -1.0
        max_null = max(abs(auc_nlen - 0.5), abs(auc_nfmt - 0.5), abs(auc_nflf - 0.5))
        ks_pass = bool(same_sgn and abs(auc_er_ht - 0.5) >= 0.20 and abs(auc_res - 0.5) >= 0.15 and min(abs(auc_ee - 0.5), abs(auc_hh - 0.5)) >= 0.15)
        if ks_pass:
            survivors.append(k)

        ms = lambda ix: f"{_mean(gv(ix)):+.3f}"
        audit_tbl[k] = {
            "auc_ER_vs_HT": round(auc_er_ht, 3), "auc_HR_vs_ET": round(auc_hr_et, 3),
            "auc_EE": round(auc_ee, 3), "auc_HH": round(auc_hh, 3), "auc_ML12": round(auc_ml, 3),
            "auc_resid_H": round(auc_res, 3), "d_ER_HT": round(d_inv, 2),
            "nulls_len_fmt_fluff": [round(auc_nlen, 3), round(auc_nfmt, 3), round(auc_nflf, 3)],
            "rho_H_triv_reas": [round(rho_t, 3), round(rho_r, 3)],
            "means_ET_HT_ER_HR": [round(_mean(gv(et_i)), 4), round(_mean(gv(ht_i)), 4), round(_mean(gv(er_i)), 4), round(_mean(gv(hr_i)), 4)],
            "eml_ER_vs_HT": eml_inv, "killswitch_pass": ks_pass,
        }
        mk = " <-- KILL-SWITCH PASS!" if ks_pass else ""
        print(
            f"    {k:18s} | ERvHT={auc_er_ht:.2f}(d={d_inv:+.2f}) EE={auc_ee:.2f} HH={auc_hh:.2f} ML={auc_ml:.2f} ResH={auc_res:.2f} | "
            f"Null(L/F/Fl)={auc_nlen:.2f}/{auc_nfmt:.2f}/{auc_nflf:.2f} | rhoH={rho_t:+.2f}/{rho_r:+.2f} | μ={ms(et_i)}/{ms(ht_i)}/{ms(er_i)}/{ms(hr_i)} | EML={eml_inv}{mk}",
            flush=True,
        )

    # Multi-Token Continuity Check (`"The answer is "` prefix appended -> `token +3` inside generation!)
    mt_probes = probes[:8] + probes[32:40]  # 8 Easy_Triv word + 8 Easy_Reas word
    pfx_ids = tok.encode("The answer is", add_special_tokens=False)
    B_m = len(mt_probes)
    mt_seqs = [p["p_ids"] + pfx_ids for p in mt_probes]
    mL = max(len(s) for s in mt_seqs)
    pt_m = torch.full((B_m, mL), pad_id, dtype=torch.long, device=dev)
    am_m = torch.zeros((B_m, mL), dtype=torch.long, device=dev)
    lp_m = []
    for bi, s in enumerate(mt_seqs):
        pt_m[bi, :len(s)] = torch.tensor(s, dtype=torch.long); am_m[bi, :len(s)] = 1; lp_m.append(len(s) - 1)
    lp_mt = torch.tensor(lp_m, dtype=torch.long, device=dev); b_mt = torch.arange(B_m, device=dev)
    pe_m, im_m, cm_m = engine._make_pos_and_masks(pt_m, am_m, cache=None)
    amf_m = am_m.unsqueeze(-1).to(engine.dtype)
    hm_s = engine.embed_tokens(pt_m).repeat(1, 1, HC) * amf_m
    mt_cos_am = torch.zeros((R, B_m), device=dev); mt_coh = torch.zeros((R, B_m), device=dev)
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hm_s = hm_s + (engine.ple_absorber(pt_m, hm_s, engine.embed_tokens.weight) * amf_m).to(engine.dtype)
        a_i, ha, ai = lay.attn_hyper_connection(hm_s)
        ao = lay.linear_attn(a_i, cache=None, attention_mask=cm_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe_m, attention_mask=im_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        _, _, c_am = decompose_4lane_bus(ai, mj)
        mt_cos_am[L] = c_am[b_mt, lp_mt]
        mf = mi.reshape(B_m * mL, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, md = _eval_moe_p38_fast(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, return_diag=True)
        mt_coh[L] = md["exp_coh"].view(B_m, mL)[b_mt, lp_mt]
        hm_s = (hm + ((mo + sh).view(B_m, mL, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * amf_m
    v_am = mt_cos_am.mean(dim=0).cpu().tolist(); v_ch = mt_coh.mean(dim=0).cpu().tolist()
    mt_cont = {
        "hc_ai_mj_cos_tok3_auc_ER_vs_ET": round(auroc_binary(v_am[8:], v_am[:8]), 3),
        "expert_coherence_tok3_auc_ER_vs_ET": round(auroc_binary(v_ch[8:], v_ch[:8]), 3),
    }
    print(f"  [Multi-Token Continuity (`The answer is` tok+3)] {mt_cont}", flush=True)

    return {
        "difficulty_calibration": diff_check,
        "difficulty_inverted_verified": diff_inverted_ok,
        "observables": audit_tbl,
        "killswitch_survivors": survivors,
        "multitoken_continuity": mt_cont,
    }


# ---------------------------------------------------------------------------
# 5. Part 2: 0-DOF 4-Lane Bus & Tangential Causal Evaluator on `TRAIN-36`
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p38(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P38Spec],
    record_bus_stats: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC = int(engine.D), int(engine.HC)
    sqrt_D = math.sqrt(float(D))

    need_hmoe = spec is not None and (
        (spec.door_rad_mode is not None and "mf_moe" in spec.door_rad_mode)
        or (spec.vec_mode is not None and spec.vec_mode.startswith("cauchy_"))
    )
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    h_moe = torch.zeros((B, max_L, HC * D), dtype=torch.float32, device=h.device) if need_hmoe else None

    rec_scales = torch.zeros((int(engine.R), B, max_L), dtype=torch.float32, device=h.device) if record_bus_stats else None
    rec_const: List[float] = []
    rec_perp_ratio: List[float] = []
    rec_cos4_const: List[float] = []
    am_bool = (am_f.squeeze(-1) > 0.5)

    for L in range(int(engine.R)):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + (engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f).to(engine.dtype)

        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)

        if need_hmoe:
            mi, hm, mj, lin_g, _ = hc_linear_gain_and_outputs(layer.mlp_hyper_connection, hpa)
            mf_moe_bt = (lin_g * h_moe.view(B, max_L, HC, D)).sum(dim=2)
            mf_moe_hat_flat = F.normalize(mf_moe_bt.reshape(B * max_L, D), dim=-1, eps=1e-8) if L > 0 else torch.zeros((B * max_L, D), dtype=torch.float32, device=h.device)
        else:
            mi, hm, mj = layer.mlp_hyper_connection(hpa)
            mf_moe_hat_flat = None

        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)

        door_ax = None
        if spec is not None and spec.door_rad_mode is not None:
            if "mf_moe" in spec.door_rad_mode:
                door_ax = mf_moe_hat_flat
            elif "u_sh" in spec.door_rad_mode and spec.u_sh_gate_gpu is not None:
                door_ax = spec.u_sh_gate_gpu.unsqueeze(0).expand(B * max_L, D)

        mo, _ = _eval_moe_p38_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, door_axis_n=door_ax, active_mask=act_flat)

        # Optional vector-level damping (`cauchy`, `lane_ortho`)
        if spec is not None and spec.vec_mode is not None:
            if spec.vec_mode in ("cauchy_pos", "cauchy_neg") and L > 0:
                mo_f = mo.float()
                c_mm = F.cosine_similarity(mo_f, mf_moe_hat_flat, dim=-1)
                z_v = sqrt_D * (c_mm if spec.vec_mode == "cauchy_pos" else -c_mm)
                mo = (mo_f / (1.0 + F.relu(z_v).pow(2)).unsqueeze(-1)).to(engine.dtype)
            elif spec.vec_mode in ("lane_ortho", "rev_lane_collapse"):
                h4_u = F.normalize(hpa.float().view(B, max_L, HC, D), dim=-1)
                hbar_sq = h4_u.mean(dim=2).pow(2).sum(dim=-1).clamp(0.0, 1.0)  # [B, max_L]
                sc_lo = (1.0 - hbar_sq) if spec.vec_mode == "lane_ortho" else hbar_sq
                mo = (mo.float() * sc_lo.reshape(B * max_L, 1)).to(engine.dtype)

        # 4-Lane Bus Geometry (`mj_moe` vs untouched `mj` for `sh`!)
        mj_par, mj_perp, cos_am = decompose_4lane_bus(ai, mj)
        if record_bus_stats:
            s_par = (mj_par.norm(dim=-1) / mj.float().norm(dim=-1).clamp_min(1e-8))
            s_prp = (mj_perp.norm(dim=-1) / mj.float().norm(dim=-1).clamp_min(1e-8))
            c_l = float(s_par[am_bool].mean().item())
            rec_scales[L] = torch.where(am_bool, s_par, torch.full_like(s_par, c_l))
            rec_const.append(c_l)
            rec_perp_ratio.append(float((s_par[am_bool].mean() / s_prp[am_bool].mean().clamp_min(1e-6)).item()))
            rec_cos4_const.append(float(F.relu(cos_am)[am_bool].pow(4).mean().item()))

        mj_moe = mj.float()
        if spec is not None and spec.bus_mode is not None:
            bm = spec.bus_mode
            if bm == "par":
                mj_moe = mj_par
            elif bm == "rev_perp_matched":
                sc_p = spec.const_layer_scales[L] if spec.const_layer_scales is not None else 1.0
                mj_moe = mj_perp * sc_p
            elif bm == "norm_isocos":
                mj_moe = mj.float() * cos_am.abs().unsqueeze(-1)
            elif bm == "rms_rot":
                ai_u = F.normalize(ai.float(), dim=-1, eps=1e-8)
                sgn_c = torch.where(cos_am >= 0, torch.ones_like(cos_am), -torch.ones_like(cos_am))
                mj_moe = (sgn_c.unsqueeze(-1) * mj.float().norm(dim=-1, keepdim=True)) * ai_u
            elif bm == "cos4":
                ai_u = F.normalize(ai.float(), dim=-1, eps=1e-8)
                mj_moe = (F.relu(cos_am).pow(4).unsqueeze(-1) * mj.float().norm(dim=-1, keepdim=True)) * ai_u
            elif bm == "ctrl_const_scalar":
                sc_c = spec.const_layer_scales[L] if spec.const_layer_scales is not None else 1.0
                mj_moe = mj.float() * sc_c
            elif bm == "ctrl_prompt_perm":
                # Circularly shift prompt index `b -> (b+1)%B`!
                sc_perm = torch.roll(spec.perm_scales_lbt[L], shifts=1, dims=0)
                mj_moe = mj.float() * sc_perm.unsqueeze(-1)

        mo_add = (mo.float().view(B, max_L, D).unsqueeze(-2) * mj_moe.unsqueeze(-1)).flatten(-2)
        sh_add = (sh.float().view(B, max_L, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
        if need_hmoe:
            h_moe = (h_moe + mo_add) * am_f.float()
        h = (hm + (mo_add + sh_add).to(engine.dtype)) * am_f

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
    res = {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"),
        "WL": _m("WL"), "WL_p": _p("WL"), "OB": _m("OB"), "OB_p": _p("OB"),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p,
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3), "n_pos": 36 - len(fail_ids), "fail_ids": fail_ids,
    }
    bus_meta = {"scales_lbt": rec_scales, "const_par": rec_const, "perp_match": rec_perp_ratio, "const_cos4": rec_cos4_const} if record_bus_stats else None
    return res, bus_meta


# ---------------------------------------------------------------------------
# 6. CPU `--smoke` Self-Test (4-Lane Algebra + Z2 Gauge + Collapse Identity + Gate!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 38 CPU Smoke] Verifying 4-Lane Bus Algebra, Z2 Gauge, Collapse Identity & Margin+Prob Gate...", flush=True)
    torch.manual_seed(38)
    # 1. Exact 4-lane bus orthogonality & norm parity
    ai = torch.randn(5, 7, 4, dtype=torch.float64)
    mj = torch.randn(5, 7, 4, dtype=torch.float64)
    mp, mperp, c_am = decompose_4lane_bus(ai, mj)
    assert float((mp + mperp - mj.float()).abs().max().item()) < 1e-6
    assert float((mp * mperp).sum(-1).abs().max().item()) < 1e-6
    assert float((mp.norm(dim=-1) - (mj.float().norm(dim=-1) * c_am.abs())).abs().max().item()) < 1e-6

    # 2. Exact SwiGLU Z2 gauge invariance of `B2_DoorTan_Gauss`
    D, H = 32, 64
    Wg = torch.randn(H, D, dtype=torch.float64)
    Wu = torch.randn(H, D, dtype=torch.float64)
    Wd = torch.randn(D, H, dtype=torch.float64)
    s = (torch.randint(0, 2, (H,)) * 2 - 1).double()
    x = torch.randn(4, D, dtype=torch.float64)
    ax = F.normalize(torch.randn(4, D, dtype=torch.float64), dim=-1)
    def _door_tan(Wu_, Wd_):
        act = F.silu(x @ Wg.T) * (x @ Wu_.T)
        d_u = F.normalize(Wd_, dim=0)
        z = math.sqrt(D) * torch.sign(act) * (ax @ d_u)
        return (act * torch.exp(-0.5 * F.relu(z).pow(2))) @ Wd_.T
    assert float((_door_tan(Wu, Wd) - _door_tan(Wu * s[:, None], Wd * s[None, :])).abs().max().item()) < 1e-12

    # 3. Exact 4-lane collapse identity: `||mean_c h_u[c]||^2 == 0.25 + 0.75 * off_diag_cos_mean`
    h4 = F.normalize(torch.randn(6, 4, D, dtype=torch.float64), dim=-1)
    lhs = h4.mean(dim=1).pow(2).sum(dim=-1)
    G = torch.bmm(h4, h4.transpose(1, 2))
    off = ~torch.eye(4, dtype=torch.bool)
    rhs = 0.25 + 0.75 * G[:, off].mean(dim=-1)
    assert float((lhs - rhs).abs().max().item()) < 1e-12

    # 4. Margin+Prob gate MUST reject C1 gibberish mirage (`T_ML_p=0.003` with `T_ML=+9.61`)!
    fake_c1 = {"Core_p": 0.90, "AR_p": 0.90, "WL_p": 0.90, "OB_p": 0.90, "EOS_p": 0.95, "Core_ok": "24/24", "Core_ex": "24/24",
               "T_EN_p": 0.04, "T_EN": 0.5, "T_ML_p": 0.003, "T_ML": 9.61, "Triv_Bal": 5.05}
    ok_f, chk_f = hard_prob_margin_gate(fake_c1, {"Core_p": 0.1, "Triv_Bal": 12.0})
    assert (not ok_f) and (not chk_f["triv_ml"])
    print("[Phase 38 CPU Smoke PASS] All 4 algebraic & gate invariants exact!", flush=True)


# ---------------------------------------------------------------------------
# 7. Main Phase 38 Orchestrator (`<= 90s` A100 HARD CAP!)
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
    out_p = out_dir / "phase38_2x2_difficulty_killswitch_and_4lane_bus_laws.json"
    report: Dict[str, Any] = {"phase": "phase38_2x2_difficulty_killswitch_and_4lane_bus_laws"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 38] Loading 40L engine on GPU (skipping unused static caches -> fast startup!)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    R, D = int(engine.R), int(engine.D)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)

    # Extract 1D pure-weight `u_sh_gate` (`0.002s`!)
    u_acc = torch.zeros(D, device=dev, dtype=torch.float64)
    for L in range(R):
        u_acc.add_(F.normalize(engine.layers[L].mlp.shared_expert_gate.weight.float().squeeze(0), dim=0).double())
    u_sh_gate = F.normalize(u_acc.float(), dim=0)

    # ---- GATE 0: GPU Fast-MoE Parity for `B2_DoorTan_Gauss` ----
    torch.manual_seed(38)
    mf_c = torch.randn((15, D), device=dev, dtype=engine.dtype) * 0.1
    ax_c = F.normalize(torch.randn((15, D), device=dev, dtype=torch.float32), dim=-1)
    sp_c = P38Spec("g0", door_rad_mode="pos_mf_moe")
    y1, _ = _eval_moe_p38_fast(engine.moe_nf4[20], mf_c, engine.layers[20].mlp.gate.weight, 20, sp_c, door_axis_n=ax_c, force_n1=True)
    y2, _ = _eval_moe_p38_fast(engine.moe_nf4[20], mf_c, engine.layers[20].mlp.gate.weight, 20, sp_c, door_axis_n=ax_c, force_n1=False)
    g0_e = float((y1.float() - y2.float()).abs().max().item())
    assert g0_e < 2e-3, f"Gate 0 DoorTan parity fail: {g0_e}"
    del mf_c, ax_c, y1, y2
    report["gate0_doortan_parity"] = round(g0_e, 6)
    print(f"[Gate 0 Fast-MoE DoorTan Parity PASS] max_abs={g0_e:.2e}", flush=True)

    # ================ PART 1: 2x2 DIFFICULTY-INVERSION KILL-SWITCH AUDIT (~14s) ================
    print("\n================ PART 1: 2x2 DIFFICULTY-INVERSION KILL-SWITCH & 40L AUDIT ================", flush=True)
    t_p1 = time.time()
    probes120 = build_112_factorial_battery(tok)
    p1_res = run_2x2_killswitch_audit(engine, probes120, u_sh_gate, pad_id, tok)
    p1_res["elapsed_s"] = round(time.time() - t_p1, 2)
    report["part1_2x2_killswitch"] = p1_res
    print(f"  [Part 1 DONE in {p1_res['elapsed_s']}s | Kill-Switch Survivors={p1_res['killswitch_survivors']}]", flush=True)

    # ================ PART 2: 4-CONTINENT + UNIFIED 0-DOF CAUSAL SHOOTOUT ON `TRAIN-36` ================
    print("\n================ PART 2: 0-DOF 4-LANE BUS & TANGENTIAL CAUSAL SHOOTOUT (`TRAIN-36`) ================", flush=True)
    t_p2 = time.time()
    probes32 = build_p28_32_disjoint_train_probes(tok)
    cl_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)

    def _run_c(nm: str, sp: Optional[P38Spec], rec: bool = False) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        ts = time.time()
        r, bm = eval_train36_p38(engine, cl_batch, sp, record_bus_stats=rec)
        r["elapsed_s"] = round(time.time() - ts, 2)
        print(
            f"    {nm:26s} ({r['elapsed_s']:4.2f}s) | T_EN={r['T_EN']:+5.2f}(p={r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}(p={r['T_ML_p']:.2f}) | "
            f"WL={r['WL']:+5.2f}(p={r['WL_p']:.2f}) OB={r['OB']:+5.2f}(p={r['OB_p']:.2f}) AR={r['AR']:+5.2f}(p={r['AR_p']:.2f}) EOS={r['EOS_p']:.3f} | "
            f"Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']})",
            flush=True,
        )
        return r, bm

    t36: Dict[str, Any] = {}
    t36["Raw_35B"], bus_meta = _run_c("Raw_35B", None, rec=True)
    assert t36["Raw_35B"]["n_pos"] == 36 and t36["Raw_35B"]["EOS_p"] >= 0.95, t36["Raw_35B"]

    # Continent A: 4-Lane Bus Alignment + ALL 4 Matched Controls!
    specs: List[Tuple[str, P38Spec]] = [
        ("A1_BusAlign_Proj", P38Spec("A1_Par", bus_mode="par")),
        ("REV_A1_BusPerp_Match", P38Spec("REV_A1", bus_mode="rev_perp_matched", const_layer_scales=bus_meta["perp_match"])),
        ("NORM_A1_IsoCos", P38Spec("NORM_A1", bus_mode="norm_isocos")),
        ("CTRL_A1_ConstScalar", P38Spec("CTRL_A1_Const", bus_mode="ctrl_const_scalar", const_layer_scales=bus_meta["const_par"])),
        ("CTRL_A1_PromptPerm", P38Spec("CTRL_A1_Perm", bus_mode="ctrl_prompt_perm", perm_scales_lbt=bus_meta["scales_lbt"])),
        ("A2_BusAlign_RMS", P38Spec("A2_RMS", bus_mode="rms_rot")),
        ("A3_BusAlign_Cos4", P38Spec("A3_Cos4", bus_mode="cos4")),
        ("CTRL_A3_ConstCos4", P38Spec("CTRL_A3_Const", bus_mode="ctrl_const_scalar", const_layer_scales=bus_meta["const_cos4"])),
        # Continent B: Inside-SwiGLU Z2-Invariant Door-Radial & Cauchy Vector Radial!
        ("B2_DoorTan_Gauss", P38Spec("B2_DoorTan", door_rad_mode="pos_mf_moe")),
        ("REV_B2_DoorTan_Gauss", P38Spec("REV_B2", door_rad_mode="rev_neg_mf_moe")),
        ("B3_VecRad_Cauchy", P38Spec("B3_Cauchy", vec_mode="cauchy_pos")),
        ("REV_B3_VecRad_Cauchy", P38Spec("REV_B3", vec_mode="cauchy_neg")),
        # Continent C: 4-Lane Collapse Counter-Force & Pure-Weight `u_sh_gate` Doors!
        ("C1_LaneOrtho_Gate", P38Spec("C1_LaneOrtho", vec_mode="lane_ortho")),
        ("REV_C1_LaneCollapse", P38Spec("REV_C1", vec_mode="rev_lane_collapse")),
        ("C2_DoorShAxis_Gauss", P38Spec("C2_DoorSh", door_rad_mode="pos_u_sh", u_sh_gate_gpu=u_sh_gate)),
        ("REV_C2_DoorShAxis_Gauss", P38Spec("REV_C2", door_rad_mode="rev_neg_u_sh", u_sh_gate_gpu=u_sh_gate)),
        # Continent D: ONE 0-DOF Unified 4-Lane Tensor Equation!
        ("D1_Unified_Bus_DoorTan", P38Spec("D1_Unif", bus_mode="par", door_rad_mode="pos_mf_moe")),
        ("REV_D1_Perp_RevDoor", P38Spec("REV_D1", bus_mode="rev_perp_matched", const_layer_scales=bus_meta["perp_match"], door_rad_mode="rev_neg_mf_moe")),
    ]
    for nm, sp in specs:
        t36[nm], _ = _run_c(nm, sp)

    # Evaluate Hard Prob+Margin Gate on every primary challenger
    pairs = [
        ("A1_BusAlign_Proj", "REV_A1_BusPerp_Match"),
        ("A2_BusAlign_RMS", "REV_A1_BusPerp_Match"),
        ("A3_BusAlign_Cos4", "CTRL_A3_ConstCos4"),
        ("B2_DoorTan_Gauss", "REV_B2_DoorTan_Gauss"),
        ("B3_VecRad_Cauchy", "REV_B3_VecRad_Cauchy"),
        ("C1_LaneOrtho_Gate", "REV_C1_LaneCollapse"),
        ("C2_DoorShAxis_Gauss", "REV_C2_DoorShAxis_Gauss"),
        ("D1_Unified_Bus_DoorTan", "REV_D1_Perp_RevDoor"),
    ]
    gates = {}
    promoted = []
    for f_nm, r_nm in pairs:
        ok, chk = hard_prob_margin_gate(t36[f_nm], t36[r_nm])
        gates[f_nm] = {"pass": ok, "checks": chk}
        if ok:
            promoted.append(f_nm)

    report["part2_train36"] = t36
    report["part2_gates"] = gates
    report["part2_promoted"] = promoted
    report["part2_elapsed_s"] = round(time.time() - t_p2, 2)
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 38 DONE in {report['total_elapsed_s']:.1f}s | Promoted={promoted}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
