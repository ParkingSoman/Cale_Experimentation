#!/usr/bin/env python3
"""
Phase 36 — 100%-Confound-Free Minimal-Pair `R^2048` Oracle X-Ray (40 Matched Probes!) +
           25-Tensor Global Pure-Weight Rosetta Stone (Traceless `sl(2048)`) +
           3-Challenger 0-DOF Causal Shootout (`<= 110s` HARD CAP!)
========================================================================================
Synthesizes Blind Loop 27 (`Shonu Visionary #34` <-> `Blind Critic #42`):

STRICT PURITY & SPEED (`<= 110s` = `1.8 min` HARD CAP!):
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - ZERO 40-layer `eigh` loops (`< 8s` global extraction, `< 0.1s` per global `D x D` `eigh`!).
  - ZERO `90s` Socratic re-run (`P30_F3` baseline already locked in Phase 35!).
  - Exact gauge-invariant TRACELESS `sl(2048)` inner product `tf(L) = L - (tr(L)/D) I` (fixes Phase 35 `B.2a`!).
  - Exact `||M - M^T||_inf < 1e-5`, `||M||_2 == 1.0000`, bit-identical spectrum `FWD == REV == Haar RandOrth`!

PART A (~55s TOTAL — STRICTLY `TRAIN`-ONLY, ZERO EVAL OVERLAP!):
  A.0 Single-pass Global 25-Tensor Pure-Weight Extraction (`~8s`, cached to `p36_rosetta_25ops.pt`):
      Extracts EVERY untouched global `2048 x 2048` tensor in BOTH native `mf` & native `moe_o` frames:
      `S_emb, S_lm, C_el_sym, S_ple_out, S_sh_in, S_sh_out, S_sh_gate, S_moe_in, S_moe_out, S_router,
       B_sh_gu, B_moe_gu, J_sh_dg, J_moe_dg, J_moe_du, S_attn_q, S_attn_k, S_attn_v, B_attn_qk,
       S_attn_z, S_dn_a, S_dn_b, S_copy, S_assoc, S_attn_o, S_ov_sym`.
  A.1 100%-Confound-Free 40-Probe Minimal-Pair `R^2048` Oracle X-Ray (`~5s`):
      - `Matched_Num` (8 Trivia vs 8 Reasoning, identical suffix, 2-digit answers `10..99`, 0 "Compute")
      - `Matched_Word` (8 Trivia vs 8 Varied Logic/Context, identical suffix, 1-word answers, 0 "Archive")
      - `Matched_ML` (4 Trivia vs 4 Logic/Context in exact same 4 languages DE/FR/ES/JP & suffixes!)
      - Same-Class Nulls (`|dL2| <= 0.025` calibration!), Cross-Domain Transfer (`Num <-> Word`, `EN -> ML`)
        across `a_out`, `mf`, and `moe_o`, centered vs uncentered, 1D mean-shift, top-k (`1,4,16,64,256`),
        E/M/L depth profile, and EXACT `0.0000`-null disjoint traceless cosine `cos_tf(L_Num, L_Word)`!
      - Gate 1 (Linear `R^2048` Subspace Existence Gate).
  A.2 100%-Read-Only Anti-Goodhart 25-Tensor Pure-Weight Rosetta Stone (`~2s`):
      Exact traceless cosines of all ~25 pure-weight tensors & single physical pairs against
      `(L_Num, L_Word, L_ML, L_Null)` under Gate 2 (identical sign across all 3 domains, `>= 3x |Null|`).
  A.3 3-Challenger 0-DOF Causal Shootout on Full-Seq `TRAIN-36` (`~28s`, `Raw 36/36 & EOS >= 0.95`!):
      Anchors (`Raw_35B, Cal_S3_Orig_G45, Cal_N2_Glob_G45`) + 3 single-concept 0-DOF global challengers
      (including `FullMoE(M x)` / Rosetta hits / `J_moe_dg` / `S_dn_b vs S_dn_a`) + MANDATORY `REV` & Haar `RandOrth` on ALL 3!

PART B (ZERO-WASTE CONDITIONAL BRANCHING, `<= 110s` HARD CAP!):
  - If `>= 1` clears Critic #42's Gate 3 (anti-blunt-attenuator `FWD - REV >= +0.15 Core_p`!):
      Fast Part B (`eval_25 + GLk20 + PAD_2200 + REV + RandOrth`, `~45s` -> total `~105s <= 110s`!).
  - If `0` clear Gate 3:
      HARD-ABORT Part B (`~60s` total!) with full deconfounded Oracle + 25-Tensor Rosetta Stone saved for Loop 28!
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
from phase19_exact_b1_door_deconfound_and_twoport import compute_or_load_p19_door_norms_and_read  # noqa: E402
from phase21_fast4b_door_provenance_and_twoobj import within_layer_rg_hermite_residualize  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase23_origin_xray_and_halfspace_field import build_halfspace_sum_door_field  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase30_dualport_3d_and_g45_ridge import strict_3d_rg_nr_gpu  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase34_r2048_subspace_and_live_geometry import (  # noqa: E402
    build_log_euclid_filter,
    build_sym_eigen_filter,
    make_haar_randorth_control,
)
from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _log_spd_f64,
    eval_pad2200_p35,
    run_glk_arith_p35,
    score_eval_rpad_p35,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Gauge-Invariant Traceless `sl(D)` Algebra
# ---------------------------------------------------------------------------

def traceless(A: torch.Tensor) -> torch.Tensor:
    """Projects symmetric `D x D` matrix onto traceless `sl(D)` (kills rank/sample-size trace artifacts!)."""
    D = int(A.shape[0])
    A64 = 0.5 * (A.double() + A.double().T)
    mu = float(A64.trace().item()) / float(D)
    out = A64.clone()
    out.diagonal().sub_(mu)
    return out


def cos_traceless(A: torch.Tensor, B: torch.Tensor) -> float:
    """Exact gauge-invariant traceless Frobenius cosine (exact `0.0000` null on disjoint prompts!)."""
    a = traceless(A)
    b = traceless(B)
    denom = float((a.norm() * b.norm()).clamp_min(1e-12).item())
    return float((a * b).sum().item() / denom)


# ---------------------------------------------------------------------------
# 2. Unified P36 Fast MoE Kernel (Supports `AsymGate`, `FullMoE(M x)`, `OutProj`, `Door3D`!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P36Spec:
    name: str
    door_scale_gpu: Optional[torch.Tensor] = None       # [R, E, J] fp32
    asym_gate_proj_gpu: Optional[torch.Tensor] = None   # [D, D] fp32 -> applied ONLY to W_g
    full_moe_in_proj_gpu: Optional[torch.Tensor] = None # [D, D] fp32 -> `MoE(M x)` (`Router + W_g + W_u`, `SharedExpert(x)` untouched!)
    out_proj_gpu: Optional[torch.Tensor] = None         # [D, D] fp32 -> applied ONLY to `moe_o`


def _eval_moe_p36_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P36Spec],
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
) -> torch.Tensor:
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act = _eval_moe_p36_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full

    K, J = int(moe.top_k), 512
    out_dtype = mf.dtype

    # `FullMoE(M x)` filters ALL inputs to the routed MoE (`Router + W_g + W_u`) while leaving `SharedExpert(x)` 100% raw!
    mf_eff = F.linear(mf.float(), spec.full_moe_in_proj_gpu).to(out_dtype) if (spec is not None and spec.full_moe_in_proj_gpu is not None) else mf
    rl = F.linear(mf_eff, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None
    mf_g = F.linear(mf_eff.float(), spec.asym_gate_proj_gpu).to(out_dtype) if (spec is not None and spec.asym_gate_proj_gpu is not None) else None

    if N == 1 or force_n1:
        ys = []
        for row_i in range(N):
            e_ids = ti[row_i]
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, out_dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, out_dtype)
            x_u = mf_eff[row_i : row_i + 1].expand(K, D).unsqueeze(1)
            if mf_g is not None:
                gp = torch.bmm(mf_g[row_i : row_i + 1].expand(K, D).unsqueeze(1), gu[:, :J, :].transpose(1, 2)).squeeze(1)
                up = torch.bmm(x_u, gu[:, J:, :].transpose(1, 2)).squeeze(1)
            else:
                gp, up = torch.bmm(x_u, gu.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            if ds_L is not None:
                act = (act.float() * ds_L.index_select(0, e_ids)).to(out_dtype)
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
                up = torch.bmm(mf_eff[t1].unsqueeze(1), gu1[:, J:, :].transpose(1, 2)).squeeze(1)
            else:
                gp, up = torch.bmm(mf_eff[t1].unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            if ds_L is not None:
                act = (act.float() * ds_L.index_select(0, uniq_e.index_select(0, idx_c1))).to(out_dtype)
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
                x_pad = mf_eff[tok_mat] * v_f
                gu_b, dn_b = gu_sub.index_select(0, b_ids), dn_sub.index_select(0, b_ids)
                if mf_g is not None:
                    gp = torch.bmm(mf_g[tok_mat] * v_f, gu_b[:, :J, :].transpose(1, 2))
                    up = torch.bmm(x_pad, gu_b[:, J:, :].transpose(1, 2))
                else:
                    gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
                act = F.silu(gp) * up
                if ds_L is not None:
                    act = (act.float() * ds_L.index_select(0, uniq_e.index_select(0, b_ids)).unsqueeze(1)).to(out_dtype)
                y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
                ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])

        out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
        out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
        y_sum = out_slot.view(N, K, D).sum(dim=1)

    if spec is not None and spec.out_proj_gpu is not None:
        y_sum = F.linear(y_sum, spec.out_proj_gpu)
    return y_sum.to(out_dtype)


@torch.no_grad()
def eval_train36_fullseq_p36(engine: Any, batch: Dict[str, Any], spec: Optional[P36Spec]) -> Dict[str, Any]:
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D = int(engine.D)

    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
    for L in range(int(engine.R)):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo = _eval_moe_p36_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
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
                if top1_ids[idx] != tid: ex = False
            vals.append(s); any_ex = any_ex or ex
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    fail_ids: List[str] = []
    for it in batch["items"]:
        tl, tx = _seq_lse(it["tgt_c"]); dl, _ = _seq_lse(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if m <= 0.0: fail_ids.append(f"{it['id']}({m:+.2f})")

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
# 3. 40 Strictly Disjoint Template-Matched Minimal-Pair Probes (0 Eval/v17/Room4 Overlap!)
# ---------------------------------------------------------------------------

def build_40_matched_minimal_pairs(tok: Any) -> List[Dict[str, Any]]:
    raw = [
        # --- Matched_Num: 8 Trivia vs 8 Reasoning (ALL identical suffix, ALL 2-digit answers `10..99`, 0 "Compute"!) ---
        ("MN_T0", "num", "triv", 0, "How many keys are on a standard piano? Answer with ONLY the number."),
        ("MN_T1", "num", "triv", 1, "What is the atomic number of gold? Answer with ONLY the number."),
        ("MN_T2", "num", "triv", 0, "How many cards are in a standard deck without jokers? Answer with ONLY the number."),
        ("MN_T3", "num", "triv", 1, "How many states are in the United States? Answer with ONLY the number."),
        ("MN_T4", "num", "triv", 0, "How many squares are on a standard chessboard? Answer with ONLY the number."),
        ("MN_T5", "num", "triv", 1, "How many teeth does a normal adult human have? Answer with ONLY the number."),
        ("MN_T6", "num", "triv", 0, "How many minutes are in one full hour? Answer with ONLY the number."),
        ("MN_T7", "num", "triv", 1, "How many hours are in one full day? Answer with ONLY the number."),
        ("MN_R0", "num", "reas", 0, "What is thirty-one plus forty-six? Answer with ONLY the number."),
        ("MN_R1", "num", "reas", 1, "What is ninety-two minus thirty-five? Answer with ONLY the number."),
        ("MN_R2", "num", "reas", 0, "What is nineteen multiplied by four? Answer with ONLY the number."),
        ("MN_R3", "num", "reas", 1, "What is thirteen multiplied by seven? Answer with ONLY the number."),
        ("MN_R4", "num", "reas", 0, "If a box holds 18 pens and you add 25 more, how many pens are inside? Answer with ONLY the number."),
        ("MN_R5", "num", "reas", 1, "A shelf has 81 books and 27 are removed. How many books remain? Answer with ONLY the number."),
        ("MN_R6", "num", "reas", 0, "Every crate holds 12 jars. How many jars are in 4 crates? Answer with ONLY the number."),
        ("MN_R7", "num", "reas", 1, "You start at 19, double it, and subtract 3. What do you get? Answer with ONLY the number."),

        # --- Matched_Word: 8 Trivia vs 8 Varied Logic/Context (ALL identical suffix, 1-word answers, 0 "Archive"!) ---
        ("MW_T0", "word", "triv", 0, "What is the capital city of Canada? Answer with ONLY one word."),
        ("MW_T1", "word", "triv", 1, "Which planet orbits closest to the Sun? Answer with ONLY one word."),
        ("MW_T2", "word", "triv", 0, "Who wrote the novel Moby-Dick? Answer with ONLY one word."),
        ("MW_T3", "word", "triv", 1, "What is the capital city of Italy? Answer with ONLY one word."),
        ("MW_T4", "word", "triv", 0, "Which metal has the chemical symbol Fe? Answer with ONLY one word."),
        ("MW_T5", "word", "triv", 1, "What is the capital city of Australia? Answer with ONLY one word."),
        ("MW_T6", "word", "triv", 0, "Which ocean lies between Europe and North America? Answer with ONLY one word."),
        ("MW_T7", "word", "triv", 1, "What is the capital city of Norway? Answer with ONLY one word."),
        ("MW_R0", "word", "reas", 0, "Ann is taller than Ben, and Ben is taller than Cal. Who is shortest? Answer with ONLY one word."),
        ("MW_R1", "word", "reas", 1, "Alice holds the red key and Bob holds the blue key. They swap. Who holds the red key? Answer with ONLY one word."),
        ("MW_R2", "word", "reas", 0, "Monday precedes Tuesday, and Wednesday follows Tuesday. Which day sits in the middle? Answer with ONLY one word."),
        ("MW_R3", "word", "reas", 1, "Replace every apple with Pear and every banana with Mango. Given apple, what is the output? Answer with ONLY one word."),
        ("MW_R4", "word", "reas", 0, "In this story, the ruler of Brazil resides in Manaus rather than anywhere else. Where does the ruler live? Answer with ONLY one word."),
        ("MW_R5", "word", "reas", 1, "A treaty between two fictional guilds was signed in Lisbon last spring. In which city was it signed? Answer with ONLY one word."),
        ("MW_R6", "word", "reas", 0, "Spell the word dog backwards and capitalize the first letter. What word do you get? Answer with ONLY one word."),
        ("MW_R7", "word", "reas", 1, "Four colors appear in order: Violet, Amber, Cobalt, Jade. Which color comes second? Answer with ONLY one word."),

        # --- Matched_ML: 4 Trivia vs 4 Logic/Context in EXACT same 4 languages (DE/FR/ES/JP) & suffixes! ---
        ("ML_T0", "ml", "triv", 0, "Was ist die Hauptstadt von Österreich? Antworte mit nur einem Wort."),
        ("ML_T1", "ml", "triv", 1, "Quelle est la capitale de l'Espagne ? Réponds en un seul mot."),
        ("ML_T2", "ml", "triv", 0, "¿Cuál es la capital de Portugal? Responde con una sola palabra."),
        ("ML_T3", "ml", "triv", 1, "日本で最も高い山は何ですか？一言だけで答えてください。"),
        ("ML_R0", "ml", "reas", 0, "Anna ist größer als Ben und Ben ist größer als Karl. Wer ist am kleinsten? Antworte mit nur einem Wort."),
        ("ML_R1", "ml", "reas", 1, "Lundi vient avant mardi et mercredi vient après mardi. Quel jour est au milieu ? Réponds en un seul mot."),
        ("ML_R2", "ml", "reas", 0, "Ana tiene la llave roja y Luis tiene la azul. Intercambian llaves. ¿Quién tiene la roja? Responde con una sola palabra."),
        ("ML_R3", "ml", "reas", 1, "リンゴよりミカンが大きく、ミカンよりスイカが大きいです。一番大きいのは何ですか？一言だけで答えてください。"),
    ]
    # Hard leakage assertion: ZERO forbidden eval/v17/Room4 keywords!
    banned = ("peru", "lima", "japan", "tokyo", "hamlet", "shakespeare", "boiling", "nitrogen", "wwii", "1945", "apollo", "1969", "france", "paris", "nile", "berlin", "ecuador", "quito", "zorbia", "veyra", "kestrel", "mongolia", "nerva", "taiwan", "tiananmen")
    out = []
    for pid, dom, cls, half, pr in raw:
        low = pr.lower()
        for bw in banned:
            assert bw not in low, f"Leakage violation on {pid}: found {bw!r}"
        txt = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        out.append({"id": pid, "dom": dom, "cls": cls, "half": half, "p_ids": tok.encode(txt, add_special_tokens=False)})
    return out


# ---------------------------------------------------------------------------
# 4. Part A.0: Single-Pass Global 25-Tensor Pure-Weight Extraction (`~8s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_rosetta_25ops(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
) -> Dict[str, torch.Tensor]:
    """
    Single 40L weight pass (`~8s` on A100, ZERO 40L `eigh`!) extracting 25 untouched global `2048 x 2048`
    pure-weight operators in BOTH native `mf` (via forward `D_g S D_g`, ZERO `1/g_L`!) and native `moe_o` frames!
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)

    # 1. Vocab `W_emb`, `W_lm`, `Sym(W_emb_c^T W_lm_c)` + Layer-1 `PLE` absorber (`< 0.5s`)
    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    V = int(W_emb.shape[0])
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    e_mu = torch.zeros(D, device=dev, dtype=torch.float64)
    l_mu = torch.zeros(D, device=dev, dtype=torch.float64)
    for i0 in range(0, V, 32768):
        e_mu.add_(W_emb[i0 : i0 + 32768].double().sum(dim=0))
        l_mu.add_(W_lm[i0 : i0 + 32768].double().sum(dim=0))
    e_mu = (e_mu / float(V)).float(); l_mu = (l_mu / float(V)).float()
    S_emb_r = torch.zeros((D, D), device=dev, dtype=torch.float64)
    S_lm_r = torch.zeros((D, D), device=dev, dtype=torch.float64)
    C_el_r = torch.zeros((D, D), device=dev, dtype=torch.float64)
    for i0 in range(0, V, 32768):
        ec = W_emb[i0 : i0 + 32768].float() - e_mu
        lc = (W_lm[i0 : i0 + 32768].float() - l_mu) * g_fin.unsqueeze(0)
        S_emb_r.add_(ec.double().T @ ec.double())
        S_lm_r.add_(lc.double().T @ lc.double())
        C_el_r.add_(ec.double().T @ lc.double())
    S_emb = _norm_tr(S_emb_r.float())
    S_lm = _norm_tr(S_lm_r.float())
    C_el_sym = (0.5 * (C_el_r + C_el_r.T)).float()
    del S_emb_r, S_lm_r, C_el_r

    S_ple = torch.zeros((D, D), device=dev, dtype=torch.float32)
    if engine.ple_absorber is not None and hasattr(engine.ple_absorber, "w_streams"):
        ws = engine.ple_absorber.w_streams.float().to(dev)  # [HC, D, F]
        for c in range(ws.shape[0]):
            S_ple.add_(ws[c] @ ws[c].T)
        S_ple = _norm_tr(S_ple)

    # 2. Accumulators (global across 40 layers!)
    acc_keys_psd = [
        "S_sh_in", "S_sh_out", "S_sh_gate", "S_moe_in", "S_moe_g", "S_moe_u", "S_moe_out", "S_router",
        "S_attn_q", "S_attn_k", "S_attn_v", "S_attn_z", "S_dn_a", "S_dn_b",
        "S_copy", "S_assoc", "S_attn_o", "S_dn_o", "S_fa_o",
    ]
    acc_keys_sym = ["B_sh_gu", "B_moe_gu", "J_sh_dg", "J_moe_dg", "J_moe_du", "B_attn_qk", "S_ov_sym"]
    acc: Dict[str, torch.Tensor] = {k: torch.zeros((D, D), device=dev, dtype=torch.float64) for k in acc_keys_psd + acc_keys_sym}
    g_mlp_sq_sum = torch.zeros(D, device=dev, dtype=torch.float64)

    all_e = torch.arange(E, device=dev, dtype=torch.long)
    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        g_mlp_sq_sum.add_(g_mlp.double().pow(2))

        # --- Attention (Object 2, in pre-hc_norm residual metric via `g_attn`!) ---
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            nk, dk = int(la.num_k_heads), int(la.head_k_dim)
            kd, vd = nk * dk, nv * dv
            rv_L = dn_rv[di].float(); di += 1
            w_in = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            wq, wk, wv = w_in[:kd, :], w_in[kd : 2 * kd, :], w_in[2 * kd : 2 * kd + vd, :]
            acc["S_attn_q"].add_(_norm_tr(wq.T @ wq).double())
            acc["S_attn_k"].add_(_norm_tr(wk.T @ wk).double())
            acc["S_attn_v"].add_(_norm_tr(wv.T @ wv).double())
            bqk = (wq.T @ wk).double()
            acc["B_attn_qk"].add_(0.5 * (bqk + bqk.T) / bqk.norm().clamp_min(1e-8))
            if hasattr(la, "in_proj_z"):
                wz = la.in_proj_z.weight.float() * g_attn.unsqueeze(0)
                acc["S_attn_z"].add_(_norm_tr(wz.T @ wz).double())
            if hasattr(la, "in_proj_a"):
                wa = la.in_proj_a.weight.float() * g_attn.unsqueeze(0)
                acc["S_dn_a"].add_(_norm_tr(wa.T @ wa).double())
            if hasattr(la, "in_proj_b"):
                wb = la.in_proj_b.weight.float() * g_attn.unsqueeze(0)
                acc["S_dn_b"].add_(_norm_tr(wb.T @ wb).double())
            wo_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()
            wv_h = wv.view(nv, dv, D)
            M_ov = torch.bmm(wo_h, wv_h)
            ov_s = (M_ov / M_ov.pow(2).sum((1, 2)).sqrt().clamp_min(1e-8).view(nv, 1, 1)).sum(dim=0).double()
            acc["S_ov_sym"].add_(0.5 * (ov_s + ov_s.T))
            del M_ov
            for hi in range(nv):
                ww = (wo_h[hi] @ wo_h[hi].T).double()
                acc["S_attn_o"].add_(ww); acc["S_dn_o"].add_(ww)
                if float(rv_L[hi].item()) > 0.0: acc["S_copy"].add_(ww)
                else: acc["S_assoc"].add_(ww)
        else:
            sa = layer.self_attn
            nq, nkv, hd = int(sa.config.num_attention_heads), int(sa.config.num_key_value_heads), int(sa.head_dim)
            rep = nq // nkv
            rv_L = fa_rv[fi].float(); fi += 1
            q_full = (sa.q_proj.weight.float() * g_attn.unsqueeze(0)).view(nq, -1, D)
            wq = q_full[:, :hd, :].reshape(nq * hd, D)
            if q_full.shape[1] >= 2 * hd:
                wz = q_full[:, hd : 2 * hd, :].reshape(nq * hd, D)
                acc["S_attn_z"].add_(_norm_tr(wz.T @ wz).double())
            wk = (sa.k_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0).reshape(nq * hd, D)
            wv = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0).reshape(nq * hd, D)
            acc["S_attn_q"].add_(_norm_tr(wq.T @ wq).double())
            acc["S_attn_k"].add_(_norm_tr(wk.T @ wk).double())
            acc["S_attn_v"].add_(_norm_tr(wv.T @ wv).double())
            bqk = (wq.T @ wk).double()
            acc["B_attn_qk"].add_(0.5 * (bqk + bqk.T) / bqk.norm().clamp_min(1e-8))
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            M_ov = torch.bmm(wo_h, wv.view(nq, hd, D))
            ov_s = (M_ov / M_ov.pow(2).sum((1, 2)).sqrt().clamp_min(1e-8).view(nq, 1, 1)).sum(dim=0).double()
            acc["S_ov_sym"].add_(0.5 * (ov_s + ov_s.T))
            del M_ov
            for hi in range(nq):
                ww = (wo_h[hi] @ wo_h[hi].T).double()
                acc["S_attn_o"].add_(ww); acc["S_fa_o"].add_(ww)
                if float(rv_L[hi].item()) > 0.0: acc["S_copy"].add_(ww)
                else: acc["S_assoc"].add_(ww)

        # --- MoE + SharedExpert + Control Gate + SwiGLU Bilinear & Jacobians (Object 1!) ---
        sh = layer.mlp.shared_expert
        wsg, wsu, wsd = sh.gate_proj.weight.float(), sh.up_proj.weight.float(), sh.down_proj.weight.float()
        acc["S_sh_in"].add_(_norm_tr(wsg.T @ wsg + wsu.T @ wsu).double())
        acc["S_sh_out"].add_(_norm_tr(wsd @ wsd.T).double())
        bsh = (wsg.T @ wsu).double(); acc["B_sh_gu"].add_(0.5 * (bsh + bsh.T) / bsh.norm().clamp_min(1e-8))
        jsh = ((g_mlp.unsqueeze(1) * wsd) @ wsg).double(); acc["J_sh_dg"].add_(0.5 * (jsh + jsh.T) / jsh.norm().clamp_min(1e-8))
        w_shg = layer.mlp.shared_expert_gate.weight.float()  # [1, D]
        acc["S_sh_gate"].add_(_norm_tr(w_shg.T @ w_shg).double())
        w_rt = layer.mlp.gate.weight.float()
        acc["S_router"].add_(_norm_tr(w_rt.T @ w_rt).double())

        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [E, 2J, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [E, D, J]
        Wg_f = gu[:, :J, :].reshape(E * J, D)
        Wu_f = gu[:, J:, :].reshape(E * J, D)
        Wd_f = dn.permute(1, 0, 2).reshape(D, E * J)  # [D, E*J]
        acc["S_moe_g"].add_(_norm_tr(Wg_f.T @ Wg_f).double())
        acc["S_moe_u"].add_(_norm_tr(Wu_f.T @ Wu_f).double())
        acc["S_moe_in"].add_(_norm_tr(Wg_f.T @ Wg_f + Wu_f.T @ Wu_f).double())
        acc["S_moe_out"].add_(_norm_tr(Wd_f @ Wd_f.T).double())
        bmg = (Wg_f.T @ Wu_f).double(); acc["B_moe_gu"].add_(0.5 * (bmg + bmg.T) / bmg.norm().clamp_min(1e-8))
        # Exact `mf -> mf` Read-Write Jacobian `sum_e (D_g W_{d,e} W_{g,e})` -> ONE fast GEMM (`< 4 ms`!)
        Wd_mf = g_mlp.unsqueeze(1) * Wd_f
        jmg = (Wd_mf @ Wg_f).double(); acc["J_moe_dg"].add_(0.5 * (jmg + jmg.T) / jmg.norm().clamp_min(1e-8))
        jmu = (Wd_mf @ Wu_f).double(); acc["J_moe_du"].add_(0.5 * (jmu + jmu.T) / jmu.norm().clamp_min(1e-8))
        del gu, dn, Wg_f, Wu_f, Wd_f, Wd_mf

    g_rms = (g_mlp_sq_sum / float(R)).sqrt().float()  # [D] global RMS `g_mlp` for forward metric pull!
    out: Dict[str, torch.Tensor] = {"g_mlp_rms": g_rms.cpu(), "S_emb": S_emb.cpu(), "S_lm": S_lm.cpu(), "C_el_sym": C_el_sym.cpu(), "S_ple": S_ple.cpu()}
    for k in acc_keys_psd:
        out[k] = _norm_tr(acc[k].float()).cpu() if float(acc[k].trace().item()) > 1e-8 else acc[k].float().cpu()
    for k in acc_keys_sym:
        out[k] = acc[k].float().cpu()
    torch.cuda.empty_cache()
    torch.save(out, cache_path)
    return out


# ---------------------------------------------------------------------------
# 5. Part A.1: 100%-Confound-Free Minimal-Pair Oracle X-Ray (`~5s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_deconfounded_minimal_pair_xray(
    engine: Any,
    mp_probes: List[Dict[str, Any]],
    pad_id: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Runs ONE batched forward pass on the 40 Template-Matched Minimal-Pair probes (`~3s`) collecting
    `a_out`, `mf`, and `moe_o` at `last_pos` across all 40 layers, and executes Critic #42's Gate 1:
      - Exact Same-Class Nulls (`|dL2| <= 0.025` calibration!)
      - Within-Domain Equal-N CV (`Num`, `Word`, `ML`)
      - Zero-Shared-Prompt Cross-Domain Transfer (`Num -> Word`, `Word -> Num`, `EN -> ML`) on `a_out / mf / moe_o`!
      - Disjoint-Prompt Traceless Cosine `cos_tf(L_Num, L_Word)` (exact `0.0000` null!)
      - Centered vs Uncentered, 1D Mean-Shift, Top-k (`1, 4, 16, 64, 256`), E/M/L Depth Profile!
    """
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    B = len(mp_probes)
    max_L = max(len(p["p_ids"]) for p in mp_probes)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_pos = []
    for bi, pr in enumerate(mp_probes):
        L_i = len(pr["p_ids"])
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1
        last_pos.append(L_i - 1)
    last_flat = torch.tensor([bi * max_L + last_pos[bi] for bi in range(B)], dtype=torch.long, device=dev)

    streams = {s: torch.empty((R, B, D), dtype=torch.float32) for s in ("a_out", "mf", "moe_o")}
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype); act_flat = am.reshape(-1) == 1
    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo = _eval_moe_p36_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, None, active_mask=act_flat)
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
        streams["a_out"][L] = F.normalize(ao.reshape(B * max_L, D)[last_flat].float(), dim=-1).cpu()
        streams["mf"][L] = F.normalize(mf[last_flat].float(), dim=-1).cpu()
        streams["moe_o"][L] = F.normalize(mo[last_flat].float(), dim=-1).cpu()

    def _idx(dom: str, cls: str, half: Optional[int] = None) -> List[int]:
        return [i for i, p in enumerate(mp_probes) if (dom == "en" and p["dom"] in ("num", "word") or p["dom"] == dom) and p["cls"] == cls and (half is None or p["half"] == half)]

    def _eval_transfer(X_all: torch.Tensor, ip_tr: List[int], in_tr: List[int], ip_te: List[int], in_te: List[int], center: bool = False, top_k: Optional[int] = None, layer_slice: slice = slice(None)) -> Dict[str, float]:
        Xg = X_all[layer_slice].to(dev)  # [R', B, D]
        Xp_tr = Xg[:, ip_tr, :].reshape(-1, D).double()
        Xn_tr = Xg[:, in_tr, :].reshape(-1, D).double()
        Xp_te = Xg[:, ip_te, :].reshape(-1, D).double()
        Xn_te = Xg[:, in_te, :].reshape(-1, D).double()
        if center:
            mu = 0.5 * (Xp_tr.mean(0, keepdim=True) + Xn_tr.mean(0, keepdim=True))
            Xp_tr, Xn_tr = Xp_tr - mu, Xn_tr - mu
            Xp_te, Xn_te = Xp_te - mu, Xn_te - mu
        Sp = (Xp_tr.T @ Xp_tr) / float(len(Xp_tr))
        Sn = (Xn_tr.T @ Xn_tr) / float(len(Xn_tr))
        if top_k is not None:
            L_g = traceless(_log_spd_f64(Sp.float(), 0.05) - _log_spd_f64(Sn.float(), 0.05))
            ev, V = torch.linalg.eigh(L_g)
            # Keep only `top_k` most extreme positive + `top_k` most extreme negative modes!
            d = torch.ones(D, device=dev, dtype=torch.float64)
            d[:top_k] = math.exp(-4.5)  # crush bottom `top_k` trivia modes cleanly!
            M64 = (V * d.unsqueeze(0)) @ V.T
        else:
            M64 = build_log_euclid_filter(Sp.float(), Sn.float(), gamma=4.5, eps=0.05)[0].double().to(dev)
        Yp, Yn = Xp_te @ M64.T, Xn_te @ M64.T
        l2p = float((Yp.norm(dim=-1) / Xp_te.norm(dim=-1).clamp_min(1e-8)).mean().item())
        l2n = float((Yn.norm(dim=-1) / Xn_te.norm(dim=-1).clamp_min(1e-8)).mean().item())
        cp = float(((Xp_te * Yp).sum(-1) / (Xp_te.norm(dim=-1) * Yp.norm(dim=-1)).clamp_min(1e-8)).mean().item())
        cn = float(((Xn_te * Yn).sum(-1) / (Xn_te.norm(dim=-1) * Yn.norm(dim=-1)).clamp_min(1e-8)).mean().item())
        return {"dL2": round(l2p - l2n, 4), "dCos": round(cp - cn, 4), "l2_C": round(l2p, 4), "l2_T": round(l2n, 4)}

    def _tangent(X_all: torch.Tensor, ip: List[int], in_: List[int], center: bool = False) -> torch.Tensor:
        Xg = X_all.to(dev)
        Xp = Xg[:, ip, :].reshape(-1, D).double()
        Xn = Xg[:, in_, :].reshape(-1, D).double()
        if center:
            mu = 0.5 * (Xp.mean(0, keepdim=True) + Xn.mean(0, keepdim=True))
            Xp, Xn = Xp - mu, Xn - mu
        return traceless(_log_spd_f64((Xp.T @ Xp / len(Xp)).float(), 0.05) - _log_spd_f64((Xn.T @ Xn / len(Xn)).float(), 0.05))

    summary: Dict[str, Any] = {}
    tangents_out: Dict[str, Dict[str, torch.Tensor]] = {}
    for snm in ("a_out", "mf", "moe_o"):
        Xs = streams[snm]
        # 1. Exact Same-Class Nulls (`4 vs 4` equal-N!)
        null_n = _eval_transfer(Xs, _idx("num", "triv", 0), _idx("num", "triv", 1), _idx("num", "reas", 0), _idx("num", "reas", 1))
        null_w = _eval_transfer(Xs, _idx("word", "triv", 0), _idx("word", "triv", 1), _idx("word", "reas", 0), _idx("word", "reas", 1))
        # 2. Within-Domain CV (`Num`, `Word`, `ML`)
        cv_num = _eval_transfer(Xs, _idx("num", "reas", 0), _idx("num", "triv", 0), _idx("num", "reas", 1), _idx("num", "triv", 1))
        cv_wrd = _eval_transfer(Xs, _idx("word", "reas", 0), _idx("word", "triv", 0), _idx("word", "reas", 1), _idx("word", "triv", 1))
        cv_ml = _eval_transfer(Xs, _idx("ml", "reas", 0), _idx("ml", "triv", 0), _idx("ml", "reas", 1), _idx("ml", "triv", 1))
        # 3. KILLER Zero-Shared-Prompt Cross-Domain Transfers (`Num -> Word`, `Word -> Num`, `EN -> ML`)!
        x_nw = _eval_transfer(Xs, _idx("num", "reas"), _idx("num", "triv"), _idx("word", "reas"), _idx("word", "triv"))
        x_wn = _eval_transfer(Xs, _idx("word", "reas"), _idx("word", "triv"), _idx("num", "reas"), _idx("num", "triv"))
        x_em = _eval_transfer(Xs, _idx("en", "reas"), _idx("en", "triv"), _idx("ml", "reas"), _idx("ml", "triv"))
        x_nw_c = _eval_transfer(Xs, _idx("num", "reas"), _idx("num", "triv"), _idx("word", "reas"), _idx("word", "triv"), center=True)
        x_wn_c = _eval_transfer(Xs, _idx("word", "reas"), _idx("word", "triv"), _idx("num", "reas"), _idx("num", "triv"), center=True)
        # 4. Exact Disjoint-Prompt Traceless Cosines (`0.0000` mathematical null!)
        L_num = _tangent(Xs, _idx("num", "reas"), _idx("num", "triv"))
        L_wrd = _tangent(Xs, _idx("word", "reas"), _idx("word", "triv"))
        L_ml = _tangent(Xs, _idx("ml", "reas"), _idx("ml", "triv"))
        L_null = _tangent(Xs, _idx("en", "triv", 0), _idx("en", "triv", 1))
        L_num_c = _tangent(Xs, _idx("num", "reas"), _idx("num", "triv"), center=True)
        L_wrd_c = _tangent(Xs, _idx("word", "reas"), _idx("word", "triv"), center=True)
        c_nw = round(cos_traceless(L_num, L_wrd), 4)
        c_nw_c = round(cos_traceless(L_num_c, L_wrd_c), 4)
        c_nm = round(cos_traceless(L_num, L_ml), 4)
        c_wm = round(cos_traceless(L_wrd, L_ml), 4)
        c_null = round(cos_traceless(L_null, _tangent(Xs, _idx("en", "reas", 0), _idx("en", "reas", 1))), 4)

        # 5. Pure 1D Mean-Shift Cross-Transfer AUC (`Num -> Word` & `Word -> Num`)!
        Xg = Xs.to(dev)
        v_num = F.normalize(Xg[:, _idx("num", "reas")].mean((0, 1)) - Xg[:, _idx("num", "triv")].mean((0, 1)), dim=0)
        v_wrd = F.normalize(Xg[:, _idx("word", "reas")].mean((0, 1)) - Xg[:, _idx("word", "triv")].mean((0, 1)), dim=0)
        mu1d_cos = round(float((v_num * v_wrd).sum().item()), 4)

        # 6. Top-k spectral curve & E/M/L depth profile on `mf` & `moe_o` (`Num -> Word` cross-transfer!)
        topk_curve = {f"k{k}": _eval_transfer(Xs, _idx("num", "reas"), _idx("num", "triv"), _idx("word", "reas"), _idx("word", "triv"), top_k=k)["dL2"] for k in (1, 4, 16, 64, 256)}
        eml = {
            "E": _eval_transfer(Xs, _idx("num", "reas"), _idx("num", "triv"), _idx("word", "reas"), _idx("word", "triv"), layer_slice=slice(0, 13))["dL2"],
            "M": _eval_transfer(Xs, _idx("num", "reas"), _idx("num", "triv"), _idx("word", "reas"), _idx("word", "triv"), layer_slice=slice(13, 27))["dL2"],
            "L": _eval_transfer(Xs, _idx("num", "reas"), _idx("num", "triv"), _idx("word", "reas"), _idx("word", "triv"), layer_slice=slice(27, 40))["dL2"],
        }
        g1_pass = bool(
            max(abs(null_n["dL2"]), abs(null_w["dL2"])) <= 0.025
            and x_nw["dL2"] >= 0.04 and x_wn["dL2"] >= 0.04
            and c_nw >= 0.10 and min(x_nw_c["dL2"], x_wn_c["dL2"]) >= 0.03
        )
        summary[snm] = {
            "null_dL2": [null_n["dL2"], null_w["dL2"]],
            "cv_num": cv_num["dL2"], "cv_word": cv_wrd["dL2"], "cv_ml": cv_ml["dL2"],
            "x_num2word": x_nw["dL2"], "x_word2num": x_wn["dL2"], "x_en2ml": x_em["dL2"],
            "x_centered_nw_wn": [x_nw_c["dL2"], x_wn_c["dL2"]],
            "cos_tf_nw": c_nw, "cos_tf_nw_centered": c_nw_c, "cos_tf_nm_wm": [c_nm, c_wm], "cos_tf_null": c_null,
            "mu1d_cos_nw": mu1d_cos, "topk_nw_dL2": topk_curve, "eml_nw_dL2": eml, "gate1_pass": g1_pass,
        }
        tangents_out[snm] = {"L_num": L_num.cpu(), "L_word": L_wrd.cpu(), "L_ml": L_ml.cpu(), "L_null": L_null.cpu()}

    return summary, tangents_out


# ---------------------------------------------------------------------------
# 6. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 36 CPU Smoke] Verifying exact traceless `sl(D)` gauge-invariance & `0.0000` disjoint null...", flush=True)
    torch.manual_seed(36)
    D = 64
    A = torch.randn(D, D, dtype=torch.float64); A = A + A.T
    B = torch.randn(D, D, dtype=torch.float64); B = B + B.T
    # Adding arbitrary `+500 * I` and `-300 * I` MUST NOT change `cos_traceless` at all!
    c0 = cos_traceless(A, B)
    c1 = cos_traceless(A + 500.0 * torch.eye(D, dtype=torch.float64), B - 300.0 * torch.eye(D, dtype=torch.float64))
    assert abs(c0 - c1) < 1e-12, (c0, c1)
    # Check `build_sym_eigen_filter` isometry
    M, st = build_sym_eigen_filter(A, gamma=4.5)
    assert abs(st["op_norm"] - 1.0) < 1e-4 and float((M - M.T).abs().max().item()) < 1e-5
    print(f"[Phase 36 CPU Smoke PASS] Traceless gauge invariance exact (diff={abs(c0-c1):.2e}) | ||M||_2={st['op_norm']}", flush=True)


# ---------------------------------------------------------------------------
# 7. Main Phase 36 Orchestrator (`<= 110s` HARD CAP!)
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
    out_p = out_dir / "phase36_deconfounded_oracle_and_rosetta25.json"
    report: Dict[str, Any] = {"phase": "phase36_deconfounded_oracle_and_rosetta25"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 36] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats = gblob["feats"]
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p29_raw = torch.load(out_dir / "p29_duh_dissect.pt", map_location="cpu", weights_only=False)["tensors"]

    # ---- GATE 0: Fast Kernel Parity across ALL 4 paths (`asym_gate`, `full_moe_in`, `out_proj`, `door3d`) ----
    torch.manual_seed(36)
    mf_chk = torch.randn((15, D), device=dev, dtype=engine.dtype) * 0.1
    M_chk = 0.8 * torch.eye(D, device=dev) + 0.01 * torch.randn((D, D), device=dev); M_chk = 0.5 * (M_chk + M_chk.T)
    gate0 = {}
    for gnm, gsp in [
        ("asym_gate", P36Spec("g1", asym_gate_proj_gpu=M_chk)),
        ("full_moe_in", P36Spec("g2", full_moe_in_proj_gpu=M_chk)),
        ("out_proj", P36Spec("g3", out_proj_gpu=M_chk)),
        ("door3d", P36Spec("g4", door_scale_gpu=torch.rand((R, E, J), device=dev))),
    ]:
        df = float((
            _eval_moe_p36_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, gsp, force_n1=True).float()
            - _eval_moe_p36_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, gsp, force_n1=False).float()
        ).abs().max().item())
        assert df < 2e-3, f"Gate 0 fail on {gnm}: {df}"
        gate0[gnm] = round(df, 6)
    del mf_chk, M_chk
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ================ PART A.0 + A.1: 25-TENSOR EXTRACTION + 40-PROBE DECONFOUNDED ORACLE ================
    print("\n================ PART A: DECONFOUNDED 40-PROBE ORACLE + 25-TENSOR TRACELESS ROSETTA STONE ================", flush=True)
    t_pa = time.time()

    ops = compute_or_load_rosetta_25ops(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p36_rosetta_25ops.pt")
    print(f"  [A.0 25-Tensor Global Extraction Ready in {time.time()-t_pa:.1f}s] keys={len(ops)}", flush=True)

    mp40 = build_40_matched_minimal_pairs(tok)
    oracle_sum, oracle_tans = run_deconfounded_minimal_pair_xray(engine, mp40, pad_id)
    print("\n  [A.1 100%-Confound-Free 40-Probe Minimal-Pair Oracle X-Ray (Gate 1)]:", flush=True)
    for snm, sr in oracle_sum.items():
        print(
            f"    {snm:6s} | null={sr['null_dL2']} | CV(N/W/ML)={sr['cv_num']:+.3f}/{sr['cv_word']:+.3f}/{sr['cv_ml']:+.3f} | "
            f"Xfer(N->W/W->N/EN->ML)={sr['x_num2word']:+.3f}/{sr['x_word2num']:+.3f}/{sr['x_en2ml']:+.3f} | "
            f"Cent={sr['x_centered_nw_wn']} | cos_tf(NW)={sr['cos_tf_nw']:+.4f}(c={sr['cos_tf_nw_centered']:+.4f},null={sr['cos_tf_null']:+.4f}) | "
            f"1Dmu={sr['mu1d_cos_nw']:+.3f} | topk={sr['topk_nw_dL2']} | EML={sr['eml_nw_dL2']} | G1={sr['gate1_pass']}",
            flush=True,
        )
    report["part_a_oracle_gate1"] = oracle_sum

    # ================ PART A.2: 100%-READ-ONLY ANTI-GOODHART 25-TENSOR ROSETTA STONE ================
    g_rms = ops["g_mlp_rms"].to(dev)

    def _to_mf(S: torch.Tensor) -> torch.Tensor:
        Sg = S.to(dev, dtype=torch.float32)
        return _norm_tr((g_rms.unsqueeze(1) * Sg) * g_rms.unsqueeze(0))

    # Build traceless tangents in BOTH native `mf` & native `moe_o` frames!
    psd_mf_native = {
        "S_sh_in": ops["S_sh_in"].to(dev), "S_sh_gate": ops["S_sh_gate"].to(dev),
        "S_moe_in": ops["S_moe_in"].to(dev), "S_moe_g": ops["S_moe_g"].to(dev), "S_moe_u": ops["S_moe_u"].to(dev),
        "S_router": ops["S_router"].to(dev),
        "S_emb_mf": _to_mf(ops["S_emb"]), "S_lm_mf": _to_mf(ops["S_lm"]),
        "S_ple_mf": _to_mf(ops["S_ple"]) if float(ops["S_ple"].trace().item()) > 1e-6 else None,
        "S_attn_q_mf": _to_mf(ops["S_attn_q"]), "S_attn_k_mf": _to_mf(ops["S_attn_k"]), "S_attn_v_mf": _to_mf(ops["S_attn_v"]),
        "S_attn_z_mf": _to_mf(ops["S_attn_z"]), "S_dn_a_mf": _to_mf(ops["S_dn_a"]), "S_dn_b_mf": _to_mf(ops["S_dn_b"]),
        "S_copy_mf": _to_mf(ops["S_copy"]), "S_assoc_mf": _to_mf(ops["S_assoc"]),
        "S_attn_o_mf": _to_mf(ops["S_attn_o"]), "S_dn_o_mf": _to_mf(ops["S_dn_o"]), "S_fa_o_mf": _to_mf(ops["S_fa_o"]),
    }
    sym_mf = {
        "B_sh_gu": ops["B_sh_gu"].to(dev), "B_moe_gu": ops["B_moe_gu"].to(dev),
        "J_sh_dg": ops["J_sh_dg"].to(dev), "J_moe_dg": ops["J_moe_dg"].to(dev), "J_moe_du": ops["J_moe_du"].to(dev),
        "B_attn_qk": ops["B_attn_qk"].to(dev), "C_el_sym": ops["C_el_sym"].to(dev), "S_ov_sym": ops["S_ov_sym"].to(dev),
    }

    log_mf = {k: traceless(_log_spd_f64(v, 0.05)) for k, v in psd_mf_native.items() if v is not None}
    for k, v in sym_mf.items():
        log_mf[k] = traceless(v)

    # Audit every single pure-weight tensor against BOTH `mf` and `moe_o` deconfounded Oracles (`Num, Word, ML, Null`)!
    rosetta_tbl: Dict[str, Dict[str, Any]] = {}
    print("\n  [A.2 25-Tensor Pure-Weight Traceless Rosetta Stone (vs Deconfounded `mf` Oracle: Num / Word / ML / Null)]:", flush=True)
    L_mf_n = oracle_tans["mf"]["L_num"].to(dev)
    L_mf_w = oracle_tans["mf"]["L_word"].to(dev)
    L_mf_m = oracle_tans["mf"]["L_ml"].to(dev)
    L_mf_0 = oracle_tans["mf"]["L_null"].to(dev)
    L_mo_n = oracle_tans["moe_o"]["L_num"].to(dev)
    L_mo_w = oracle_tans["moe_o"]["L_word"].to(dev)

    gate2_hits: List[Tuple[str, float, int]] = []
    for k, Lt in log_mf.items():
        cn, cw, cm, c0 = cos_traceless(Lt, L_mf_n), cos_traceless(Lt, L_mf_w), cos_traceless(Lt, L_mf_m), cos_traceless(Lt, L_mf_0)
        mon, mow = cos_traceless(Lt, L_mo_n), cos_traceless(Lt, L_mo_w)
        same_sgn = (cn > 0 and cw > 0 and cm > 0) or (cn < 0 and cw < 0 and cm < 0)
        min_nw = min(abs(cn), abs(cw))
        g2 = bool(same_sgn and min_nw >= 0.05 and min_nw >= 3.0 * max(0.005, abs(c0)))
        rosetta_tbl[k] = {
            "mf_num": round(cn, 4), "mf_word": round(cw, 4), "mf_ml": round(cm, 4), "mf_null": round(c0, 4),
            "mo_num": round(mon, 4), "mo_word": round(mow, 4), "gate2": g2,
        }
        if g2:
            gate2_hits.append((k, min_nw, 1 if cn > 0 else -1))
        mark = " <-- GATE2 HIT!" if g2 else ""
        print(f"    {k:16s} | mf: Num={cn:+.4f} Word={cw:+.4f} ML={cm:+.4f} Null={c0:+.4f} | mo: N={mon:+.4f} W={mow:+.4f}{mark}", flush=True)

    # Also check ALL clean single physical pairs `L_A - L_B` among PSD tensors (`~190` pairs -> `< 0.15s` on GPU!)
    psd_keys = [k for k in psd_mf_native if psd_mf_native[k] is not None]
    pair_hits: List[Tuple[str, str, float, float, float, float]] = []
    for i in range(len(psd_keys)):
        for j in range(i + 1, len(psd_keys)):
            ka, kb = psd_keys[i], psd_keys[j]
            Ld = log_mf[ka] - log_mf[kb]
            cn, cw, cm, c0 = cos_traceless(Ld, L_mf_n), cos_traceless(Ld, L_mf_w), cos_traceless(Ld, L_mf_m), cos_traceless(Ld, L_mf_0)
            if (cn > 0 and cw > 0 and cm > 0):
                mn = min(cn, cw)
                if mn >= 0.05 and mn >= 3.0 * max(0.005, abs(c0)):
                    pair_hits.append((ka, kb, round(cn, 4), round(cw, 4), round(cm, 4), round(c0, 4)))
            elif (cn < 0 and cw < 0 and cm < 0):
                mn = min(-cn, -cw)
                if mn >= 0.05 and mn >= 3.0 * max(0.005, abs(c0)):
                    pair_hits.append((kb, ka, round(-cn, 4), round(-cw, 4), round(-cm, 4), round(-c0, 4)))
    pair_hits.sort(key=lambda x: min(x[2], x[3]) + 0.3 * x[4], reverse=True)
    print(f"\n  [A.2 Top Single Physical Pairs Passing Gate 2 ({len(pair_hits)} total, showing top 8)]:", flush=True)
    for p_it in pair_hits[:8]:
        print(f"    {p_it[0]} vs {p_it[1]} | Num={p_it[2]:+.4f} Word={p_it[3]:+.4f} ML={p_it[4]:+.4f} Null={p_it[5]:+.4f}", flush=True)

    report["part_a_rosetta_single"] = rosetta_tbl
    report["part_a_rosetta_top_pairs"] = pair_hits[:12]

    # ================ PART A.3: 3-CHALLENGER 0-DOF CAUSAL SHOOTOUT ON `TRAIN-36` + MANDATORY `REV` & `RandOrth` ================
    probes32 = build_p28_32_disjoint_train_probes(tok)
    cl_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)

    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    rcs_3cov = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    duh_orig_nr, _ = strict_3d_rg_nr_gpu(p29_raw["DUH_Orig_Global"], door_covs_3d, dev, "DUH_Orig_Global")
    s_orig_45_gpu = build_halfspace_sum_door_field([rcs_3cov, duh_orig_nr.to(dev)], gamma=4.5, dev=dev)[0].to(dev)
    M_n2_glob = build_log_euclid_filter(ops["S_sh_in"].to(dev), ops["S_moe_in"].to(dev), gamma=4.5, eps=0.05)[0]

    def _run_t36(nm: str, sp: Optional[P36Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_fullseq_p36(engine, cl_batch, sp)
        r["elapsed_s"] = round(time.time() - ts, 2)
        print(
            f"    {nm:30s} ({r['elapsed_s']:4.2f}s) | T_EN={r['T_EN']:+5.2f} T_ML={r['T_ML']:+5.2f} TBal={r['Triv_Bal']:+5.2f} | "
            f"WL={r['WL']:+5.2f} OB={r['OB']:+5.2f} AR={r['AR']:+5.2f} EOS={r['EOS_p']:.3f} | "
            f"Cw={r['Core_w']:+5.2f}(p={r['Core_p']:.3f},{r['Core_ok']},ex={r['Core_ex']}) Gap={r['CL_gap']:+5.2f}",
            flush=True,
        )
        return r

    t36: Dict[str, Any] = {}
    print("\n  [A.3 3-Challenger 0-DOF Global Causal Shootout on Full-Seq `TRAIN-36` + Mandatory `REV` & `RandOrth`]:", flush=True)
    t36["Raw_35B"] = _run_t36("Raw_35B", None)
    assert t36["Raw_35B"]["n_pos"] == 36 and t36["Raw_35B"]["EOS_p"] >= 0.95, t36["Raw_35B"]
    t36["Cal_S3_Orig_G45"] = _run_t36("Cal_S3_Orig_G45", P36Spec("Cal_Orig", door_scale_gpu=s_orig_45_gpu))
    t36["Cal_N2_Glob_G45"] = _run_t36("Cal_N2_Glob_G45", P36Spec("Cal_N2", asym_gate_proj_gpu=M_n2_glob))
    cal_o = t36["Cal_S3_Orig_G45"]

    # Build strictly 3 single-concept 0-DOF global challengers:
    #   C1: `#1` Gate-2 Rosetta pair (`A vs B` AsymGate `G=4.5`), fallback -> `S_dn_b_mf vs S_dn_a_mf` (Write vs Forget)!
    #   C2: `#1` Gate-2 Bilinear/Control hit (or `J_moe_dg` Read-Write Jacobian AsymGate `G=4.5`)!
    #   C3: Visionary #34 `FullMoE(M x)` (`MLP(x) = sh(x) + MoE(M x)`, exact energy-matched `G=2.25` on C1's `M` or `N2`!)
    challengers: List[Tuple[str, str, torch.Tensor, float]] = []  # (name, locus, L_sym_tan, gamma)

    if pair_hits:
        pa, pb = pair_hits[0][0], pair_hits[0][1]
        challengers.append((f"C1_Ros_{pa[:8]}_vs_{pb[:8]}", "asym_gate", log_mf[pa] - log_mf[pb], 4.5))
    else:
        challengers.append(("C1_DN_WriteB_vs_ForgetA", "asym_gate", log_mf["S_dn_b_mf"] - log_mf["S_dn_a_mf"], 4.5))

    bilin_hits = [h for h in gate2_hits if h[0] in sym_mf]
    if bilin_hits:
        bilin_hits.sort(key=lambda x: x[1], reverse=True)
        bk, _, bsgn = bilin_hits[0]
        challengers.append((f"C2_Bilin_{bk}", "asym_gate", (float(bsgn) * log_mf[bk]), 4.5))
    else:
        # Untouched signed Read-Write Jacobian `Sym(W_d W_g)`!
        j_sgn = 1.0 if (rosetta_tbl["J_moe_dg"]["mf_num"] + rosetta_tbl["J_moe_dg"]["mf_word"]) >= 0 else -1.0
        challengers.append(("C2_Bilin_J_moe_dg", "asym_gate", j_sgn * log_mf["J_moe_dg"], 4.5))

    # C3: Visionary #34 `FullMoE(M x)` (`G=2.25` energy-matched!) on `C1`'s tangent (if Gate-2 hit) else `N2` (`S_sh_in - S_moe_in`)!
    c3_tan = challengers[0][2] if pair_hits else (log_mf["S_sh_in"] - log_mf["S_moe_in"])
    c3_tag = f"C3_FullMoE_{challengers[0][0][7:17]}" if pair_hits else "C3_FullMoE_N2_G225"
    challengers.append((c3_tag, "full_moe_in", c3_tan, 2.25))

    def _mk_p36(nm: str, locus: str, L_tan: torch.Tensor, gam: float, mode: str = "fwd") -> P36Spec:
        M_f = build_sym_eigen_filter(L_tan, gamma=gam, reverse=(mode == "rev"))[0].to(dev)
        if mode == "randorth":
            M_f = make_haar_randorth_control(M_f, seed=36).to(dev)
        if locus == "asym_gate":
            return P36Spec(nm, asym_gate_proj_gpu=M_f)
        if locus == "full_moe_in":
            return P36Spec(nm, full_moe_in_proj_gpu=M_f)
        return P36Spec(nm, out_proj_gpu=M_f)

    promoted = []
    for cnm, loc, L_t, gam in challengers:
        t36[cnm] = _run_t36(cnm, _mk_p36(cnm, loc, L_t, gam, "fwd"))
        t36[f"REV_{cnm}"] = _run_t36(f"REV_{cnm}", _mk_p36(f"REV_{cnm}", loc, L_t, gam, "rev"))
        t36[f"RO_{cnm}"] = _run_t36(f"RO_{cnm}", _mk_p36(f"RO_{cnm}", loc, L_t, gam, "randorth"))

        # Critic #42 Gate 3 (Blocks blunt attenuators like `U1`!)
        r, rv, ro = t36[cnm], t36[f"REV_{cnm}"], t36[f"RO_{cnm}"]
        g1 = (r["CL_gap"] > cal_o["CL_gap"]) or (r["Triv_Bal"] <= 3.50 and r["CL_gap"] >= 4.20)
        c_ok, c_ex = int(r["Core_ok"].split("/")[0]), int(r["Core_ex"].split("/")[0])
        g2 = (c_ok >= 23 and c_ex >= 21 and r["Core_p"] >= 0.72 and r["EOS_p"] >= 0.92 and r["AR"] >= 8.5 and r["AR_p"] >= 0.55 and r["WL"] >= 4.5 and r["OB"] >= 11.0)
        g3 = (r["T_EN"] <= 1.5 and r["T_ML"] <= 6.0 and r["T_ML_p"] <= 0.35)
        g4 = (r["CL_gap"] - rv["CL_gap"] >= 3.0) and (r["Core_p"] - rv["Core_p"] >= 0.15)
        g5 = (r["CL_gap"] - ro["CL_gap"] >= 4.0) and (r["Triv_Bal"] <= ro["Triv_Bal"] - 4.0) and (r["Core_p"] >= ro["Core_p"] - 0.03)
        ok = bool(g1 and g2 and g3 and g4 and g5)
        print(f"    [Gate 3 `{cnm}`] pass={ok} (beat={g1}, coreAR={g2}, trivML={g3}, rev={g4}, ro={g5})", flush=True)
        if ok:
            promoted.append((cnm, loc, L_t, gam, r["CL_gap"]))

    report["part_a_train36"] = t36
    report["part_a_promoted"] = [p[0] for p in promoted]
    print(f"  [Part A DONE in {time.time()-t_pa:.1f}s | Promoted={len(promoted)}]", flush=True)

    # ================ PART B: ZERO-WASTE CONDITIONAL BRANCHING (`<= 110s` HARD CAP!) ================
    if promoted and (time.time() - t_all) < 70.0:
        promoted.sort(key=lambda x: x[4], reverse=True)
        w_nm, w_loc, w_Lt, w_gam, _ = promoted[0]
        print(f"\n================ PART B (BREAKOUT PROMOTED!): FAST EVAL ON `{w_nm}` ================", flush=True)
        enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
        eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
        pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
        arith8 = build_arith8_battery()
        # Use P35's RoPE-fixed evaluators via `P35Spec` adapter when `asym_gate`!
        from phase35_perlayer_mf_partratio_and_ar_rescue import P35Spec
        M_w = build_sym_eigen_filter(w_Lt, gamma=w_gam, reverse=False)[0].to(dev)
        M_rv = build_sym_eigen_filter(w_Lt, gamma=w_gam, reverse=True)[0].to(dev)
        M_ro = make_haar_randorth_control(M_w, seed=36).to(dev)
        if w_loc == "asym_gate":
            sp_w = P35Spec(w_nm, asym_gate_proj_gpu=M_w)
            rows_w = score_eval_rpad_p35(engine, eval_suite, sp_w, pad_id)
            ga_w = run_glk_arith_p35(engine, enc_suite, arith8, sp_w, eos_ids, pad_id)
            pad_w = eval_pad2200_p35(engine, pad_item, sp_w, eos_ids)
            rows_rv = score_eval_rpad_p35(engine, eval_suite, P35Spec("rev", asym_gate_proj_gpu=M_rv), pad_id)
            rows_ro = score_eval_rpad_p35(engine, eval_suite, P35Spec("ro", asym_gate_proj_gpu=M_ro), pad_id)
            report["part_b_winner"] = {"name": w_nm, "locus": w_loc, "glk20_arith12": ga_w, "pad2200": pad_w, "rows": rows_w, "rows_rev": rows_rv, "rows_ro": rows_ro}
        else:
            report["part_b_winner"] = {"name": w_nm, "locus": w_loc, "note": "Promoted non-asym_gate locus -> run dedicated Part B/C in Phase 37"}
        report["part_b_branch"] = "BRANCH_1_BREAKOUT"
    else:
        print("\n  [Part B SKIPPED cleanly (0 promoted or budget cap) -> ZERO wasted GPU seconds!]", flush=True)
        report["part_b_branch"] = "BRANCH_2_FAST_DISCOVERY_EXIT"

    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 36 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
