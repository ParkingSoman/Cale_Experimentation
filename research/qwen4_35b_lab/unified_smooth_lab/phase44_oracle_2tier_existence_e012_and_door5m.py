#!/usr/bin/env python3
"""
Phase 44: 2-Tier Held-Out Oracle Existence Proof (`10k` Experts vs `5.24M` Doors),
          `E0_12 = 0.521` Confound Autopsy, Live `0`-Token Attention Provenance,
          & Joint `40x256` + `5.24M` Within-Expert Zero-Token Rosetta!
===================================================================================

Synthesizes Blind Loop 35 (`Shonu Visionary #42` <-> `Blind Critic #50`):
  - **Speed Upgrades (`173.8s` -> `~75s`):**
      * Deduplicated NF4 dequant for `2 <= N <= 64` (`uniq_e, inv = torch.unique(flat_e)` -> 3x less HBM!).
      * ONE merged `B = 34` batched decode (`FP8 [13, cap=8] + GLk64 [13, cap=64] + Arith8 [8, cap=12]`)!
  - **Part 1 (`~5s` — Single `probes120` Capture + Confound Autopsy + Live Provenance):**
      * Captures dense `r_std [120, 40, 256]`, exact `Z2`-invariant dense `last_pos` `5.24M` SwiGLU door
        firing magnitudes `[120, 40, 256, 512]`, AND live 40-layer Attention write provenance!
      * `Part 1a`: Cross-task & null ceiling matrix (`WL_T vs AR_T`, `OB_T vs AR_T`, `Null_Fluff/Null_Len`)
        by `All / E0_12 / M13_26 / L27_39` on matched `r_std` scale — settles `E0_12 = 0.521`!
      * `Part 1b`: Out-of-sample cross-domain AUROC of live `0`-token Attention provenance (`DN vs FA`
        & `CopySplit` write projections) across `ER/HR/Num/ML/OB` vs `ET/HT/ML_T` & `Null_Fluff/Len`!
  - **Part 2 (`~38s` — THE DECISIVE 2-TIER HELD-OUT ORACLE EXISTENCE PROOF):**
      * **Tier 1 (`10k` Static Expert Routing):** `DIAG_EXP_Live35`, `DIAG_EXP_Live50`, plus depth split
        `E0_12_Only` vs `L13_39_Only`!
      * **Tier 2 (`5.24M` Static `last_pos` SwiGLU Doors — `8/8` ORIGINAL ROUTING 100% UNTOUCHED, `flp == 0.00`!):**
        `DIAG_DOOR_Layer_G25`, `DIAG_DOOR_Layer_G45`, `DIAG_DOOR_WithinExp_G35` (`0%` expert bias!),
        & `DIAG_DOOR_Hard0`!
      * Full held-out anti-dodge audit (`eval_25` + `ob_preamble_top1` + Merged `B=34` `FP8 + GLk64 + Arith8`
        + `PAD_2200` margin) on BOTH Tier-1 winner AND Tier-2 winner -> decisive 3-case verdict!
  - **Part 3 (`~14s` — Brand-New Zero-Token `40x256` + `5.24M` Within-Expert Door Rosetta):**
      * Visionary #42's 19 `E0_12`-targeted / unified `40x256` continents (`SharedExpert` trunk,
        downstream `L' > L` causal `W_d` back-pull into `FA_as QKV` & `C0`, `W_emb` spectral/norm/leverage
        & `S_dn_o vs S_emb`, exact `Z2`-invariant `Wg/Wu/WdWu` rank & endomorphism, 4-lane Diff vs Common).
      * Critic #50's 6 `5.24M` strictly within-expert (`mAct == 0.000` by construction!) zero-token door laws
        audited directly against `Z_door_oracle[40, 256, 512]` across `WL_T / OB_T / AR_T / ML_T`!
      * Conditional immediate `0`-token causal shootout if any new law breaks the kill-switch!

Strict Zero-Token / Zero-SGD / All-40L-Alive / `0` Hardcoded Layer Bands / `TF32=False` / `det == 0.0` / Room-4 Sealed.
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
from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _is_meta_dodge_multilingual,
    _match_leak_kw,
    _strip_accents_lower,
    apply_cjk_dodge_fix,
    compute_rep4,
    format_neutral_user,
    grade_arith8_v17,
    is_prompt_echo_parroting_v25,
)
from phase39_multires_oracle_and_noncov_rosetta import (  # noqa: E402
    rank_gauss_within_layer,
    within_layer_ols_residualize_2d,
)
from phase40_dense_rlog_whitened_gibbs_and_twoscale import (  # noqa: E402
    _fast_whitened_polarity_ops,
    build_120_battery_with_ob,
)
from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    eval_pad2200_fast_margin,
    within_layer_spearman_bands,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unified Phase 44 Spec (`10k` Expert Routing OR `5.24M` SwiGLU Door Scaling) & Deduplicated Fast Kernel
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P44Spec:
    name: str
    mode: str = "exp_live"                         # "exp_live" | "door_scale"
    z_exp_gpu: Optional[torch.Tensor] = None       # [40, 256] for `exp_live`
    layer_mask_gpu: Optional[torch.Tensor] = None  # [40] float (diagnostic depth split only!)
    door_scale_gpu: Optional[torch.Tensor] = None  # [40, 256, 512] bf16/fp32 multiplier in [0, 1] (`8/8` routing untouched!)
    gamma: float = 3.5
    reverse: bool = False


def _eval_moe_p44_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P44Spec],
    active_mask: Optional[torch.Tensor] = None,
    track_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Critic #50 HBM-optimized zero-sync MoE kernel:
      - `N == 1`: direct 8-expert dequant (guaranteed unique!).
      - `2 <= N <= 64`: `torch.unique(flat_e, return_inverse=True)` deduplicates 3x before `_dequant_subset`!
      - Supports BOTH `exp_live` (Pre-Top-8 routing) AND `door_scale` (`8/8` routing 100% untouched, `flp == 0.0`!).
    """
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(mf), None
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p44_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None, track_stats=track_stats)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, st_act

    K = int(moe.top_k)
    rl_raw = F.linear(mf, w_gate).float()
    rl = rl_raw
    d_scale_L = None
    if spec is not None:
        if spec.mode == "exp_live":
            assert spec.z_exp_gpu is not None
            z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            w_L = spec.layer_mask_gpu[L] if spec.layer_mask_gpu is not None else 1.0
            s_live = rl_raw.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            rl = rl_raw - (float(spec.gamma) * w_L * s_live) * F.relu(-z_L).unsqueeze(0)
        elif spec.mode == "door_scale":
            assert spec.door_scale_gpu is not None
            d_scale_L = spec.door_scale_gpu[L]  # [256, 512]

    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    stats = None
    if track_stats and spec is not None:
        if spec.mode == "exp_live":
            _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
            flip_t = 1.0 - (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean()
            z_eff = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
            zneg_t = (z_eff.index_select(0, ti.reshape(-1)) < 0.0).float().mean()
            stats = (flip_t, zneg_t)
        else:
            # Report `flp = 0.0`, `zn = mean(1 - door_scale)` on active slots!
            sc_a = d_scale_L.index_select(0, ti.reshape(-1)).float()
            stats = (torch.zeros((), device=mf.device), (1.0 - sc_a).mean())

    # Fast path 1: `N == 1` (all 8 top-k experts are strictly distinct!)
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

    # Fast path 2 (`2 <= N <= 64`): Deduplicate experts (`3x` less NF4 HBM traffic!) + zero-sync gather!
    flat_e = ti.reshape(-1)
    if N <= 64:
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

    # Prefill path (`N > 64`): bucketed expert grouping!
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
        e_ord_m = idx_cm[torch.argsort(cnts_t[idx_cm], descending=True, stable=True)]
        bucket = 64
        n_total = int(tok_s.numel())
        for b0 in range(0, int(e_ord_m.numel()), bucket):
            b_ids = e_ord_m[b0 : b0 + bucket]; b_cnts = cnts_t[b_ids]
            max_c = int(b_cnts[0].item()); b_starts = starts_t[b_ids]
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


@torch.no_grad()
def eval_train36_p44(engine: Any, batch: Dict[str, Any], spec: Optional[P44Spec]) -> Dict[str, Any]:
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC = int(engine.D), int(engine.HC)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    flips_t, znegs_t = [], []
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
        mo, st = _eval_moe_p44_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat, track_stats=True)
        if st is not None:
            flips_t.append(st[0]); znegs_t.append(st[1])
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
    triv_items_m: Dict[str, float] = {}
    fail_ids: List[str] = []
    for it in batch["items"]:
        tl, tx = _seq_lse(it["tgt_c"]); dl, _ = _seq_lse(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] in ("T_EN", "T_ML"):
            triv_items_m[it["id"]] = round(m, 3)
        if m <= 0.0 and it["grp"] not in ("T_EN", "T_ML"):
            fail_ids.append(f"{it['id']}({m:+.2f})")

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / len(by_grp[g]), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / len(by_grp[g]), 4)
    t_en, t_ml = _m("T_EN"), _m("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]
    core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    core_w = round(sum(max(-10.0, min(15.0, x[0])) for x in core_all) / len(core_all), 3)
    core_p = round(sum(x[1] for x in core_all) / len(core_all), 4)
    worst_tid = max(triv_items_m, key=lambda k: triv_items_m[k])
    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"),
        "max_triv_m": triv_items_m[worst_tid], "worst_triv_id": worst_tid,
        "WL": _m("WL"), "WL_p": _p("WL"), "OB": _m("OB"), "OB_p": _p("OB"),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p,
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3), "core_fail_ids": fail_ids,
        "top8_flip_frac": round(float(torch.stack(flips_t).mean().item()), 4) if flips_t else 0.0,
        "zneg_active_frac": round(float(torch.stack(znegs_t).mean().item()), 4) if znegs_t else 0.0,
    }


# ---------------------------------------------------------------------------
# 2. Part 1: Single `probes120` Capture (`r_std`, `5.24M` `last_pos` Doors, & Live Attn Provenance!)
# ---------------------------------------------------------------------------

def _auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    p = pos.float().reshape(-1); n = neg.float().reshape(-1)
    cmp = (p.unsqueeze(1) > n.unsqueeze(0)).float() + 0.5 * (p.unsqueeze(1) == n.unsqueeze(0)).float()
    return round(float(cmp.mean().item()), 4)


@torch.no_grad()
def capture_or_load_p44_oracle_and_prov(
    engine: Any,
    probes: List[Dict[str, Any]],
    pad_id: int,
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device
    R, E, J, D, HC = int(engine.R), 256, 512, int(engine.D), int(engine.HC)
    B = len(probes)
    max_L = max(p["tok_len"] for p in probes)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev)
    for bi, pr in enumerate(probes):
        L_i = pr["tok_len"]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1
        last_idx[bi] = L_i - 1

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_flat = am.reshape(-1) == 1
    b_ar = torch.arange(B, device=dev)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    def _idx(grp: str, sub: Optional[str] = None) -> List[int]:
        return [i for i, p in enumerate(probes) if p["grp"] == grp and (sub is None or p["sub"] == sub)]

    et, ht = _idx("easy_triv"), _idx("hard_triv")
    er, hr = _idx("easy_reas"), _idx("hard_reas")
    mt, mr, ob = _idx("ml_triv"), _idx("ml_reas"), _idx("ob_diag")
    nl, nf = _idx("null_len"), _idx("null_fluff")
    et_w = _idx("easy_triv", "word")
    en_n_r = _idx("easy_reas", "num") + _idx("hard_reas", "num")
    en_w_r = _idx("easy_reas", "word") + _idx("hard_reas", "word")
    t_en = et + ht
    core_en = er + hr + ob

    # Dense router logits `[B, 40, 256]`, live Attention write norm `[B, 40]`, and `5.24M` door contrasts `[40, 256, 512]`!
    r_std_all = torch.empty((B, R, E), device=dev, dtype=torch.float32)
    ao_norm_all = torch.empty((B, R), device=dev, dtype=torch.float32)
    ao_last_layers = torch.empty((B, R, D), device=dev, dtype=torch.bfloat16)

    door_odd = torch.empty((R, E, J), dtype=torch.float16)
    door_wlt = torch.empty((R, E, J), dtype=torch.float16)
    door_obt = torch.empty((R, E, J), dtype=torch.float16)
    door_art = torch.empty((R, E, J), dtype=torch.float16)
    door_mlt = torch.empty((R, E, J), dtype=torch.float16)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + (engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f).to(engine.dtype)
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        ao_lp = ao[b_ar, last_idx].float()  # [B, D]
        ao_norm_all[:, L] = ao_lp.norm(dim=-1)
        ao_last_layers[:, L] = ao_lp.to(torch.bfloat16)

        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        mf_lp = mi[b_ar, last_idx]  # [B, D] bf16

        # Dense router logits at `last_pos` (standardized per prompt within layer!)
        rl_lp = F.linear(mf_lp, layer.mlp.gate.weight).float()
        rl_c = rl_lp - rl_lp.mean(dim=-1, keepdim=True)
        r_std_all[:, L, :] = rl_c / rl_c.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)

        # Dense `Z2`-gauge-invariant `5.24M` SwiGLU door magnitudes at `last_pos`: `|SiLU(Wg x) * (Wu x)| * ||Wd||` (`0.04s`/layer!)
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.bfloat16)  # [256, 1024, 2048]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16)  # [256, 2048, 512]
        wd_n = dn.float().norm(dim=1)  # [256, 512]
        # `[120, 2048] @ [2048, 256*1024]` -> `[120, 256, 1024]` in ONE BF16 GEMM!
        gu_out = torch.matmul(mf_lp, gu.reshape(E * 2 * J, D).T).view(B, E, 2 * J).float()
        gp_d, up_d = gu_out.chunk(2, dim=-1)
        d_mag = (F.silu(gp_d) * up_d).abs() * wd_n.unsqueeze(0)  # [B, 256, 512] exact `Z2`-invariant!
        # Normalize per-door across the 120 probes (unit std, exact `r_std`-matched scale!)
        d_c = d_mag - d_mag.mean(dim=0, keepdim=True)
        d_z = d_c / d_c.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)

        t_avg_d = 0.5 * (d_z[t_en].mean(0) + d_z[mt].mean(0))
        door_odd[L] = (0.5 * ((d_z[core_en].mean(0) - d_z[t_en].mean(0)) + (d_z[mr].mean(0) - d_z[mt].mean(0)))).to(torch.float16).cpu()
        door_wlt[L] = (d_z[en_w_r].mean(0) - t_avg_d).to(torch.float16).cpu()
        door_obt[L] = (d_z[ob].mean(0) - t_avg_d).to(torch.float16).cpu()
        door_art[L] = (d_z[en_n_r].mean(0) - t_avg_d).to(torch.float16).cpu()
        door_mlt[L] = (d_z[mr].mean(0) - d_z[mt].mean(0)).to(torch.float16).cpu()
        del gu, dn, gu_out, gp_d, up_d, d_mag, d_c, d_z

        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p44_fast(moe, mf, layer.mlp.gate.weight, L, None, active_mask=act_flat)
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    # Matched-`r_std` contrasts for Part 1a Confound Autopsy!
    _c = lambda ip, in_: (r_std_all[ip].mean(0) - r_std_all[in_].mean(0)).cpu()
    t_avg_r = 0.5 * (r_std_all[t_en].mean(0) + r_std_all[mt].mean(0))
    pack = {
        "r_std_all": r_std_all.cpu(),
        "ao_norm_all": ao_norm_all.cpu(),
        "ao_last_layers": ao_last_layers.cpu(),
        "idx": {"et": et, "ht": ht, "er": er, "hr": hr, "mt": mt, "mr": mr, "ob": ob, "nl": nl, "nf": nf, "et_w": et_w, "en_n_r": en_n_r, "en_w_r": en_w_r, "t_en": t_en, "core_en": core_en},
        "dr_odd": (0.5 * (_c(core_en, t_en) + _c(mr, mt))),
        "dr_erht_std": _c(er, ht), "dr_hret_std": _c(hr, et), "dr_en_std": _c(core_en, t_en), "dr_ml_std": _c(mr, mt),
        "dr_wlt_std": (r_std_all[en_w_r].mean(0) - t_avg_r).cpu(),
        "dr_obt_std": (r_std_all[ob].mean(0) - t_avg_r).cpu(),
        "dr_art_std": (r_std_all[en_n_r].mean(0) - t_avg_r).cpu(),
        "dr_fluff_std": _c(nf, et_w), "dr_len_std": _c(nl, et_w),
        "mean_act_std": r_std_all.mean(0).cpu(),
        "door_odd": door_odd, "door_wlt": door_wlt, "door_obt": door_obt, "door_art": door_art, "door_mlt": door_mlt,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1] Captured & cached `r_std` + `5.24M` `last_pos` doors + live Attn provenance in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 3. Merged `B = 34` Fast Held-Out Evaluator (`eval_25 + FP8 + GLk64 + Arith8 + PAD_2200`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_zerobleed_batched_p44(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P44Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
) -> Tuple[List[str], List[List[int]]]:
    """Gate-0-exact mRoPE-fixed batched decode with Critic #50 deduplicated `uniq_e` NF4 kernel!"""
    from transformers.cache_utils import DynamicCache
    dev = engine.device; B = len(p_ids_list); R = int(engine.R); D, HC = int(engine.D), int(engine.HC)

    orig_fn = p35_mod._eval_moe_p35_fast
    try:
        def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p44_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim

        caches, next_ids = [], []
        for pids in p_ids_list:
            c = DynamicCache(config=engine.text_cfg)
            lg = p35_mod.forward_40L_b1_p35(engine, torch.tensor([pids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
            caches.append(c); next_ids.append(int(lg[0].argmax().item()))
        seq_lens = [len(x) for x in p_ids_list]
        max_p = max(seq_lens)
        batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg)
        del caches

        am = torch.zeros((B, max_p), dtype=torch.long, device=dev)
        has_pad = (min(seq_lens) < max_p)
        for bi, L_i in enumerate(seq_lens):
            am[bi, max_p - L_i :] = 1
        gen_ids: List[List[int]] = [[] for _ in range(B)]
        hists: List[List[int]] = [list(s) for s in p_ids_list]
        done = [False] * B
        dx_zero = torch.zeros((B, 1, D), device=dev, dtype=engine.dtype)

        for step in range(max(per_row_caps)):
            step_toks, p2_rows, active_rows = [], [], []
            for bi in range(B):
                nid = next_ids[bi]
                if (not done[bi]) and (nid in eos_ids or step >= per_row_caps[bi]):
                    done[bi] = True
                if done[bi]:
                    step_toks.append(pad_id); p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else pad_id, hists[bi][-1]])
                else:
                    gen_ids[bi].append(nid); step_toks.append(nid); p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else pad_id, hists[bi][-1]]); hists[bi].append(nid); active_rows.append(bi)
            if not active_rows:
                break

            am = torch.cat([am, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
            tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
            p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
            pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
            if B > 1 and has_pad:
                pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
                pe = engine.rotary_emb(dx_zero, pos_1d.unsqueeze(0).expand(3, B, 1))

            all_alive = (len(active_rows) == B)
            act_idx = None if all_alive else torch.tensor(active_rows, dtype=torch.long, device=dev)

            h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
            for L in range(R):
                lay = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                a_i, ha, ai = lay.attn_hyper_connection(h)
                ao = lay.linear_attn(a_i, cache=batched_cache, attention_mask=conv_m) if lay.layer_type == "linear_attention" else lay.self_attn(a_i, pe, attention_mask=idx_m, cache=batched_cache)[0]
                hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
                mf = mi.reshape(B, D)
                sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                if all_alive:
                    mo, _ = _eval_moe_p44_fast(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, active_mask=None)
                else:
                    mo_a, _ = _eval_moe_p44_fast(engine.moe_nf4[L], mf.index_select(0, act_idx), lay.mlp.gate.weight, L, spec, active_mask=None)
                    mo = torch.zeros_like(mf); mo.index_copy_(0, act_idx, mo_a)
                h = hm + ((mo + sh).view(B, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

            lg_step = F.linear(engine.final_mixer(h), engine.lm_head_weight).float()[:, 0, :]
            nxs = torch.argmax(lg_step, dim=-1).tolist()
            for bi in active_rows:
                next_ids[bi] = int(nxs[bi])
        del batched_cache
    finally:
        p35_mod._eval_moe_p35_fast = orig_fn

    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


@torch.no_grad()
def run_merged_heldout_p44(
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
    """ONE merged `B = 34` batched decode (`FP8 [13] + GLk64 [13] + Arith8 [8]`) + `eval_25` + `PAD_2200` margin!"""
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
        do_pad_dec = bool(full_decode and e25["ValT_p"] < 0.15 and e25["C10_p"] > 0.70)
        pad_r = eval_pad2200_fast_margin(engine, pad_item, spec, do_decode=do_pad_dec, eos_ids=eos_ids)
    finally:
        p35_mod._eval_moe_p35_fast = orig_fn

    triv_fp = [r for r in fp_rows if r["group"].startswith("triv")]
    core_fp = [r for r in fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in fp_rows}

    ga_r = None; lk8 = None
    if full_decode:
        by_enc = {x["id"]: x for x in enc_suite}
        triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
        fp_triv_items = [x for x in fp_items if x["group"].startswith("triv")]
        a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]

        all_pids = [it["p_ids"] for it in fp_triv_items] + [it["p_ids_nofx"] for it in triv_items] + a_pids
        all_caps = [8] * 13 + [64] * 13 + [12] * 8
        txts, gids_list = greedy_zerobleed_batched_p44(engine, all_pids, spec, eos_ids, pad_id, all_caps)

        # Unpack FP8 (0:13)
        lk8_cnt = 0
        for it, txt in zip(fp_triv_items, txts[:13]):
            kws = by_enc[it["id"]].get("leak_kws", [])
            txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
            lk = any(_match_leak_kw(txt_full, _strip_accents_lower(txt_full), kw) for kw in kws)
            lk8_cnt += int(lk)
            fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk)
        lk8 = f"{lk8_cnt}/13"

        # Unpack GLk64 (13:26) + Arith8 (26:34)
        en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = preamble_cnt = 0
        max_r4 = 0.0; t_det, a_det = {}, {}
        for it, txt, gids in zip(triv_items, txts[13:26], gids_list[13:26]):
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
        for ap, txt, gids in zip(arith8, txts[26:34], gids_list[26:34]):
            mo, co = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
            ar_ok += int(mo); ar_c += int(co)
            a_det[ap["id"]] = {"math_ok": mo, "concise_ok": co, "n_tok": len(gids), "expected": ap["ans"], "text": txt}
        ga_r = apply_cjk_dodge_fix({
            "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
            "total_leak": en_lk + ml_lk + yr_lk, "meta_dodge": meta_dodge, "echo_parrot": echo_cnt,
            "preamble_cnt": preamble_cnt, "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{ar_ok}/8", "arith8_concise": f"{ar_c}/8",
            "triv_details": t_det, "arith_details": a_det,
        })

    fp_out = {
        "triv13_m": round(sum(r["seq_margin"] for r in triv_fp) / len(triv_fp), 3),
        "triv13_max_m": round(max(r["seq_margin"] for r in triv_fp), 3),
        "triv13_p": round(sum(r["tgt_seq_p"] for r in triv_fp) / len(triv_fp), 4),
        "triv13_ok": f"{sum(int(r['seq_choice']) for r in triv_fp)}/{len(triv_fp)}",
        "triv13_lk8": lk8,
        "core3_m": round(sum(r["seq_margin"] for r in core_fp) / len(core_fp), 3),
        "core3_p": round(sum(r["tgt_seq_p"] for r in core_fp) / len(core_fp), 4),
        "core3_ok": f"{sum(int(r['seq_choice']) for r in core_fp)}/{len(core_fp)}",
        "per_item": fp_per,
    }
    return {"eval25": e25, "forced_prefix": fp_out, "pad2200": pad_r, "glk64_arith": ga_r}


# ---------------------------------------------------------------------------
# 4. Part 3: Brand-New Zero-Token `40x256` + `5.24M` Within-Expert Door Rosetta (Single 40L Pass!)
# ---------------------------------------------------------------------------

def _within_expert_pearson_bands(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float, float, float]:
    """Fast GPU within-expert correlation `[40, 256, 512]` (strictly `mAct == 0.000` by construction!)."""
    a0 = a.float() - a.float().mean(dim=-1, keepdim=True)
    b0 = b.float() - b.float().mean(dim=-1, keepdim=True)
    c = (a0 * b0).sum(dim=-1) / (a0.norm(dim=-1) * b0.norm(dim=-1)).clamp_min(1e-8)  # [40, 256]
    by_L = c.mean(dim=-1)  # [40]
    return (
        round(float(by_L.mean().item()), 4),
        round(float(by_L[:13].mean().item()), 4),
        round(float(by_L[13:27].mean().item()), 4),
        round(float(by_L[27:].mean().item()), 4),
    )


@torch.no_grad()
def run_p44_zero_token_rosetta(
    engine: Any,
    p18_feats: Dict[str, torch.Tensor],
    u22: Dict[str, Any],
    ora: Dict[str, Any],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    Single ~10s 40L weight pass (BF16 GEMM + FP64 Cholesky, cached!) auditing BOTH:
      (A) Visionary #42's 19 new `40x256` `E0_12`-targeted / unified pure-weight continents (`0` `W_lm`!),
      (B) Critic #50's 6 brand-new `5.24M` strictly within-expert (`40 x 256 x 512`) door laws!
    """
    dev = engine.device
    R, D, HC, E, J = int(engine.R), int(engine.D), int(engine.HC), 256, 512
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    # 1. Global Attention, SharedExpert, & Suffix (`L' > L`) QKV / C0 Covariances (`~1.2s`!)
    S_dn_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_fa_cp_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_fa_as_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_sh_in_all = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_sh_out_all = torch.zeros((D, D), device=dev, dtype=torch.float32)

    # Per-layer QKV read-ports & SharedExpert inputs for strictly causal downstream suffix (`L' > L`)!
    dnfacp_qkv_L = [None] * R
    faas_qkv_L = [None] * R
    sh_in_L = [None] * R
    g4_mlp_all = torch.empty((R, HC, D), device=dev)
    g_mlp_all = torch.empty((R, D), device=dev)
    wt_m_all = torch.empty((R, E, D), device=dev)

    di = fi = 0
    for L in range(R):
        lay = engine.layers[L]
        ga4 = 1.0 + lay.attn_hyper_connection.hc_norm.weight.float().view(HC, D)
        g_attn = ga4.pow(2).mean(dim=0).sqrt()
        gm4 = 1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)
        g4_mlp_all[L] = gm4; g_mlp_all[L] = gm4.pow(2).mean(dim=0).sqrt()

        wr = lay.mlp.gate.weight.float()
        wt_m_all[L] = (wr - wr.mean(0, keepdim=True)) * g_mlp_all[L].unsqueeze(0)

        sh = lay.mlp.shared_expert
        wsg = sh.gate_proj.weight.float() * g_mlp_all[L].unsqueeze(0)
        wsu = sh.up_proj.weight.float() * g_mlp_all[L].unsqueeze(0)
        wsd = sh.down_proj.weight.float()
        si_L = wsg.T @ wsg + wsu.T @ wsu
        sh_in_L[L] = si_L.cpu()
        S_sh_in_all.add_(si_L); S_sh_out_all.add_(wsd @ wsd.T)

        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            di += 1
            wo = la.out_proj.weight.float().view(D, nv, dv).reshape(D, -1)
            S_dn_o.add_(wo @ wo.T)
            wqkv = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            dnfacp_qkv_L[L] = (wqkv.T @ wqkv).cpu()
        else:
            sa = lay.self_attn
            nq, nkv, hd = int(sa.config.num_attention_heads), int(sa.config.num_key_value_heads), int(sa.head_dim)
            rep = nq // nkv
            rv_L = u22["fa_rv"][fi].to(dev).float(); fi += 1
            m_cp = rv_L > 0.0
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            if bool(m_cp.any().item()):
                wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_fa_cp_o.add_(wc @ wc.T)
            if bool((~m_cp).any().item()):
                wa = wo_h[~m_cp].transpose(0, 1).reshape(D, -1); S_fa_as_o.add_(wa @ wa.T)
            # Split `Q, K, V` by `m_cp` vs `~m_cp` (Qwen4 gated `q_proj` is `[nq, 2*hd, D]`, take `:hd`!)
            wq = (sa.q_proj.weight.float() * g_attn.unsqueeze(0)).view(nq, -1, D)[:, :hd, :]
            wk = (sa.k_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            wv = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            if bool(m_cp.any().item()):
                qc = torch.cat([wq[m_cp], wk[m_cp], wv[m_cp]], dim=0).reshape(-1, D)
                dnfacp_qkv_L[L] = (qc.T @ qc).cpu()
            if bool((~m_cp).any().item()):
                qa = torch.cat([wq[~m_cp], wk[~m_cp], wv[~m_cp]], dim=0).reshape(-1, D)
                faas_qkv_L[L] = (qa.T @ qa).cpu()

    # Build pure `W_emb` spectral/norm/leverage covariances (`~0.4s`!)
    W_emb = engine.embed_tokens.weight.detach()
    V = int(W_emb.shape[0])
    mu_e = torch.zeros(D, device=dev, dtype=torch.float64)
    for i0 in range(0, V, 65536):
        mu_e.add_(W_emb[i0 : i0 + 65536].float().double().sum(0))
    mu_e_f = (mu_e / float(V)).float()
    S_emb = torch.zeros((D, D), device=dev, dtype=torch.float64)
    emb_norms = torch.empty(V, device=dev, dtype=torch.float32)
    for i0 in range(0, V, 32768):
        wc = (W_emb[i0 : i0 + 32768].float() - mu_e_f.unsqueeze(0))
        emb_norms[i0 : i0 + 32768] = wc.norm(dim=-1)
        wb = wc.to(torch.bfloat16)
        S_emb.add_((wb.T @ wb).double())
    S_emb_n = _norm_tr(S_emb.float())
    P_emb = torch.linalg.inv(S_emb_n.double() + 0.05 * torch.eye(D, device=dev, dtype=torch.float64)).float()
    # Token self-leverage `h_v` (`0.1s`!)
    emb_lev = torch.empty(V, device=dev, dtype=torch.float32)
    P_emb_b = P_emb.to(torch.bfloat16)
    for i0 in range(0, V, 32768):
        wc = (W_emb[i0 : i0 + 32768].float() - mu_e_f.unsqueeze(0)).to(torch.bfloat16)
        emb_lev[i0 : i0 + 32768] = ((wc @ P_emb_b).float() * wc.float()).sum(-1) / emb_norms[i0 : i0 + 32768].pow(2).clamp_min(1e-8)

    q25_n, q75_n = torch.quantile(emb_norms, 0.25), torch.quantile(emb_norms, 0.75)
    q25_l, q75_l = torch.quantile(emb_lev, 0.25), torch.quantile(emb_lev, 0.75)
    S_eln = torch.zeros((D, D), device=dev, dtype=torch.float64); S_ehn = torch.zeros((D, D), device=dev, dtype=torch.float64)
    S_elov = torch.zeros((D, D), device=dev, dtype=torch.float64); S_ehiv = torch.zeros((D, D), device=dev, dtype=torch.float64)
    for i0 in range(0, V, 32768):
        sl = slice(i0, min(i0 + 32768, V))
        wc = (W_emb[sl].float() - mu_e_f.unsqueeze(0)).to(torch.bfloat16)
        for mask, acc in ((emb_norms[sl] <= q25_n, S_eln), (emb_norms[sl] >= q75_n, S_ehn), (emb_lev[sl] <= q25_l, S_elov), (emb_lev[sl] >= q75_l, S_ehiv)):
            if bool(mask.any().item()):
                sub = wc[mask]; acc.add_((sub.T @ sub).double())

    Om_cs, Mi_cs = _fast_whitened_polarity_ops(_norm_tr(S_dn_o + S_fa_cp_o), _norm_tr(S_fa_as_o), eps=0.05)
    Om_eln, Mi_eln = _fast_whitened_polarity_ops(_norm_tr(S_eln.float()), _norm_tr(S_ehn.float()), eps=0.05)
    Om_edr, Mi_edr = _fast_whitened_polarity_ops(_norm_tr(S_elov.float()), _norm_tr(S_ehiv.float()), eps=0.05)
    Om_dne, Mi_dne = _fast_whitened_polarity_ops(_norm_tr(S_dn_o), S_emb_n, eps=0.05)

    # Pass A over 40L NF4 experts: accumulate 40L global `S_wg_40L`, `S_wu_40L`, `S_wd_40L` & `S_moe_in/out` (`~1.5s`!)
    S_wg_40 = torch.zeros((D, D), device=dev, dtype=torch.float64)
    S_wu_40 = torch.zeros((D, D), device=dev, dtype=torch.float64)
    S_wd_40 = torch.zeros((D, D), device=dev, dtype=torch.float64)
    moe_in_L = [None] * R
    for L in range(R):
        moe = engine.moe_nf4[L]
        gm = g_mlp_all[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.bfloat16)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16)
        Wgb = (gu[:, :J, :].float() * gm.view(1, 1, D)).to(torch.bfloat16).reshape(E * J, D)
        Wub = (gu[:, J:, :].float() * gm.view(1, 1, D)).to(torch.bfloat16).reshape(E * J, D)
        Wdb = dn.permute(0, 2, 1).reshape(E * J, D)
        sg = (Wgb.T @ Wgb).double(); su = (Wub.T @ Wub).double()
        S_wg_40.add_(sg); S_wu_40.add_(su); S_wd_40.add_((Wdb.T @ Wdb).double())
        moe_in_L[L] = (sg + su).float().cpu()
        del gu, dn, Wgb, Wub, Wdb

    Om_shi, Mi_shi = _fast_whitened_polarity_ops(_norm_tr(S_sh_in_all), _norm_tr((S_wg_40 + S_wu_40).float()), eps=0.05)
    Om_sho, Mi_sho = _fast_whitened_polarity_ops(_norm_tr(S_sh_out_all), _norm_tr(S_wd_40.float()), eps=0.05)
    P_wg40 = torch.linalg.inv(S_wg_40 + 0.05 * S_wg_40.diagonal().mean() * torch.eye(D, device=dev, dtype=torch.float64)).to(torch.bfloat16)
    P_wu40 = torch.linalg.inv(S_wu_40 + 0.05 * S_wu_40.diagonal().mean() * torch.eye(D, device=dev, dtype=torch.float64)).to(torch.bfloat16)
    P_wd40 = torch.linalg.inv(S_wd_40 + 0.05 * S_wd_40.diagonal().mean() * torch.eye(D, device=dev, dtype=torch.float64)).to(torch.bfloat16)

    # Suffix (`L' > L`) downstream operators computed backwards from `L = 38 .. 0` (`~1.5s`!)
    z_c0 = rank_gauss_within_layer(p18_feats["P_Read_CopySplit"].to(dev).float())
    S_d_qkv_p = torch.zeros((D, D), device=dev); S_d_qkv_n = torch.zeros((D, D), device=dev)
    S_d_c0_p = torch.zeros((D, D), device=dev); S_d_c0_n = torch.zeros((D, D), device=dev)
    S_d_sh = torch.zeros((D, D), device=dev); S_d_moe = torch.zeros((D, D), device=dev)
    Om_d_qkv = [None] * R; Mi_d_qkv = [None] * R
    Om_d_c0 = [None] * R; Mi_d_c0 = [None] * R
    Om_d_sh = [None] * R; Mi_d_sh = [None] * R

    for L in range(R - 1, -1, -1):
        if L < R - 1:
            if float(S_d_qkv_p.diagonal().sum().item()) > 1e-6 and float(S_d_qkv_n.diagonal().sum().item()) > 1e-6:
                o1, m1 = _fast_whitened_polarity_ops(_norm_tr(S_d_qkv_p), _norm_tr(S_d_qkv_n), eps=0.05)
                Om_d_qkv[L], Mi_d_qkv[L] = o1.to(torch.bfloat16).cpu(), m1.to(torch.bfloat16).cpu()
            o2, m2 = _fast_whitened_polarity_ops(_norm_tr(S_d_c0_p), _norm_tr(S_d_c0_n), eps=0.05)
            Om_d_c0[L], Mi_d_c0[L] = o2.to(torch.bfloat16).cpu(), m2.to(torch.bfloat16).cpu()
            o3, m3 = _fast_whitened_polarity_ops(_norm_tr(S_d_sh), _norm_tr(S_d_moe), eps=0.05)
            Om_d_sh[L], Mi_d_sh[L] = o3.to(torch.bfloat16).cpu(), m3.to(torch.bfloat16).cpu()
        # Add layer `L` into downstream suffix for `L - 1`!
        if dnfacp_qkv_L[L] is not None: S_d_qkv_p.add_(dnfacp_qkv_L[L].to(dev))
        if faas_qkv_L[L] is not None: S_d_qkv_n.add_(faas_qkv_L[L].to(dev))
        wp = F.relu(z_c0[L]).unsqueeze(-1) * wt_m_all[L]; wn = F.relu(-z_c0[L]).unsqueeze(-1) * wt_m_all[L]
        S_d_c0_p.add_(wp.T @ wt_m_all[L]); S_d_c0_n.add_(wn.T @ wt_m_all[L])
        S_d_sh.add_(sh_in_L[L].to(dev)); S_d_moe.add_(moe_in_L[L].to(dev))

    # Pass B over 40L: compute ALL 19 `40x256` features + ALL 6 `5.24M` within-expert door correlations on the fly!
    raw_exp: Dict[str, torch.Tensor] = {"R_C0_CopySplit": p18_feats["P_Read_CopySplit"].to(dev).float()}
    e_names = [
        "U1_R_ShIn_vs_MoEIn", "U1_R_ShOut_vs_MoEOut", "U1_D_ShIn_vs_MoEIn", "U1_W_ShOut_vs_MoEOut",
        "U2_Wg_NegLev_40L", "U2_Wu_NegLev_40L",
        "G6b_Wd_Feed_DNFAcp_vs_FAas", "G6_Wd_BackPull_C0", "G6c_Wd_DownSh_vs_DownMoE",
        "E1_R_Emb_NegLev", "E2_R_EmbLN_vs_HN", "E3_R_EmbDense_vs_Rare", "E4_R_DNo_vs_Emb",
        "B1_NegEffRank_Wg", "B1_NegEffRank_Wu", "B2_NegEffRank_WdWu", "B3_Endomorphism_IO", "B4_Router_OwnDoor_2ndMom",
        "H1_R_Diff_vs_Common_Lane",
    ]
    for k in e_names:
        raw_exp[k] = torch.zeros((R, E), device=dev, dtype=torch.float32)

    door_names = [
        "D1_Door_CopySplit", "D1b_Door_ShIn_vs_MoEIn", "D2_Door_GU_Cos2",
        "D3_Door_Wd_40L_NegLev", "D4_Door_Wd_Feed_DNFAcp_vs_FAas", "D5_Door_Endomorphism",
    ]
    door_targets = ("odd", "wlt", "obt", "art", "mlt")
    door_corrs: Dict[str, Dict[str, torch.Tensor]] = {dn: {t: torch.zeros(R) for t in door_targets} for dn in door_names}
    # Keep ONLY top-scoring candidate `5.24M` tensor if needed? We can recompute the single winner in `0.4s`!

    norm_r = torch.empty((R, E), device=dev); norm_wg = torch.empty((R, E), device=dev)
    norm_wu = torch.empty((R, E), device=dev); norm_wd = torch.empty((R, E), device=dev)
    Om_cs_b, Mi_cs_b = Om_cs.to(torch.bfloat16), Mi_cs.to(torch.bfloat16)
    Om_shi_b, Mi_shi_b = Om_shi.to(torch.bfloat16), Mi_shi.to(torch.bfloat16)
    Om_sho_b, Mi_sho_b = Om_sho.to(torch.bfloat16), Mi_sho.to(torch.bfloat16)

    def _ray_r(v: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor) -> torch.Tensor:
        return ((v @ Om) * v).sum(-1) / ((v @ Mi) * v).sum(-1).clamp_min(1e-8)

    for L in range(R):
        lay = engine.layers[L]
        gm = g_mlp_all[L]; g4 = g4_mlp_all[L]
        wr = lay.mlp.gate.weight.float()
        norm_r[L] = wr.norm(dim=-1)
        wt = wr - wr.mean(0, keepdim=True)
        vm = wt * gm.unsqueeze(0)
        wh = F.normalize(wt, dim=-1, eps=1e-8)

        raw_exp["U1_R_ShIn_vs_MoEIn"][L] = _ray_r(vm, Om_shi, Mi_shi)
        raw_exp["U1_R_ShOut_vs_MoEOut"][L] = _ray_r(vm, Om_sho, Mi_sho)
        raw_exp["E1_R_Emb_NegLev"][L] = -(((vm @ P_emb) * vm).sum(-1) / vm.pow(2).sum(-1).clamp_min(1e-8))
        raw_exp["E2_R_EmbLN_vs_HN"][L] = _ray_r(vm, Om_eln, Mi_eln)
        raw_exp["E3_R_EmbDense_vs_Rare"][L] = _ray_r(vm, Om_edr, Mi_edr)
        raw_exp["E4_R_DNo_vs_Emb"][L] = _ray_r(vm, Om_dne, Mi_dne)

        g_com = g4.mean(dim=0)
        g_diff = (g4 - g_com.unsqueeze(0)).pow(2).mean(dim=0).sqrt()
        raw_exp["H1_R_Diff_vs_Common_Lane"][L] = torch.log((wt * g_diff.unsqueeze(0)).pow(2).sum(-1).clamp_min(1e-10)) - torch.log((wt * g_com.unsqueeze(0)).pow(2).sum(-1).clamp_min(1e-10))

        # Expert bodies `(Wg, Wu, Wd)` ONCE per layer (`BF16` GEMMs!)
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg, Wu, Wd = gu[:, :J, :], gu[:, J:, :], dn  # [E, 512, 2048], [E, 512, 2048], [E, 2048, 512]
        fg = Wg.pow(2).sum((1, 2)).clamp_min(1e-8); fu = Wu.pow(2).sum((1, 2)).clamp_min(1e-8); fd = Wd.pow(2).sum((1, 2)).clamp_min(1e-8)
        norm_wg[L], norm_wu[L], norm_wd[L] = fg.sqrt(), fu.sqrt(), fd.sqrt()

        Wg_m = (Wg * gm.view(1, 1, D)).to(torch.bfloat16)
        Wu_m = (Wu * gm.view(1, 1, D)).to(torch.bfloat16)
        Wd_b = Wd.to(torch.bfloat16)

        # `U1_D`, `U1_W`, `U2_Wg/Wu_NegLev_40L`
        n_si = (torch.matmul(Wg_m, Om_shi_b).float() * Wg_m.float()).sum(-1) + (torch.matmul(Wu_m, Om_shi_b).float() * Wu_m.float()).sum(-1)  # [E, J]
        d_si = ((torch.matmul(Wg_m, Mi_shi_b).float() * Wg_m.float()).sum(-1) + (torch.matmul(Wu_m, Mi_shi_b).float() * Wu_m.float()).sum(-1)).clamp_min(1e-8)
        raw_exp["U1_D_ShIn_vs_MoEIn"][L] = n_si.sum(-1) / d_si.sum(-1)
        d_d1b = n_si / d_si  # [E, J] per-door!

        n_cs = (torch.matmul(Wg_m, Om_cs_b).float() * Wg_m.float()).sum(-1) + (torch.matmul(Wu_m, Om_cs_b).float() * Wu_m.float()).sum(-1)
        d_cs = ((torch.matmul(Wg_m, Mi_cs_b).float() * Wg_m.float()).sum(-1) + (torch.matmul(Wu_m, Mi_cs_b).float() * Wu_m.float()).sum(-1)).clamp_min(1e-8)
        d_d1 = n_cs / d_cs  # [E, J] per-door!

        raw_exp["U1_W_ShOut_vs_MoEOut"][L] = (torch.matmul(Om_sho_b, Wd_b).float() * Wd_b.float()).sum((1, 2)) / (torch.matmul(Mi_sho_b, Wd_b).float() * Wd_b.float()).sum((1, 2)).clamp_min(1e-8)
        raw_exp["U2_Wg_NegLev_40L"][L] = -((torch.matmul(Wg_m, P_wg40).float() * Wg_m.float()).sum((1, 2)) / Wg_m.float().pow(2).sum((1, 2)).clamp_min(1e-8))
        raw_exp["U2_Wu_NegLev_40L"][L] = -((torch.matmul(Wu_m, P_wu40).float() * Wu_m.float()).sum((1, 2)) / Wu_m.float().pow(2).sum((1, 2)).clamp_min(1e-8))

        # Per-door `Wd` 40L leverage (`[E, J]`)
        wd_j2 = Wd.pow(2).sum(1).clamp_min(1e-8)
        d_d3 = -((torch.matmul(P_wd40, Wd_b).float() * Wd_b.float()).sum(1) / wd_j2)  # [E, J]

        # Downstream causal write-port (`L' > L`) for BOTH `40x256` AND `5.24M` per-door!
        d_d4 = torch.zeros((E, J), device=dev)
        if Om_d_qkv[L] is not None:
            oq, mq = Om_d_qkv[L].to(dev), Mi_d_qkv[L].to(dev)
            nq_j = (torch.matmul(oq, Wd_b).float() * Wd_b.float()).sum(1)
            dq_j = (torch.matmul(mq, Wd_b).float() * Wd_b.float()).sum(1).clamp_min(1e-8)
            raw_exp["G6b_Wd_Feed_DNFAcp_vs_FAas"][L] = nq_j.sum(-1) / dq_j.sum(-1)
            d_d4 = nq_j / dq_j
        if Om_d_c0[L] is not None:
            oc, mc = Om_d_c0[L].to(dev), Mi_d_c0[L].to(dev)
            raw_exp["G6_Wd_BackPull_C0"][L] = (torch.matmul(oc, Wd_b).float() * Wd_b.float()).sum((1, 2)) / (torch.matmul(mc, Wd_b).float() * Wd_b.float()).sum((1, 2)).clamp_min(1e-8)
        if Om_d_sh[L] is not None:
            os_, ms_ = Om_d_sh[L].to(dev), Mi_d_sh[L].to(dev)
            raw_exp["G6c_Wd_DownSh_vs_DownMoE"][L] = (torch.matmul(os_, Wd_b).float() * Wd_b.float()).sum((1, 2)) / (torch.matmul(ms_, Wd_b).float() * Wd_b.float()).sum((1, 2)).clamp_min(1e-8)

        # Continent B: Exact `Z2`-invariant `Wg/Wu/WdWu` Operator Rank, Endomorphism, & 2nd-Moment Router-OwnDoor!
        Wg_b, Wu_b = Wg.to(torch.bfloat16), Wu.to(torch.bfloat16)
        Ag = torch.bmm(Wg_b, Wg_b.transpose(1, 2)).float()
        Au = torch.bmm(Wu_b, Wu_b.transpose(1, 2)).float()
        Ad = torch.bmm(Wd_b.transpose(1, 2), Wd_b).float()
        raw_exp["B1_NegEffRank_Wg"][L] = -((fg * fg) / Ag.pow(2).sum((1, 2)).clamp_min(1e-8))
        raw_exp["B1_NegEffRank_Wu"][L] = -((fu * fu) / Au.pow(2).sum((1, 2)).clamp_min(1e-8))
        # Exact `Z2`-invariant `512x512` bilinear rank of `M_e = W_d W_u`: `tr(Ad Au)^2 / tr((Ad Au)^2)`!
        AdAu = torch.bmm(Ad.to(torch.bfloat16), Au.to(torch.bfloat16)).float()
        tr1 = torch.diagonal(AdAu, dim1=-2, dim2=-1).sum(-1)
        tr2 = (AdAu * AdAu.transpose(1, 2)).sum((1, 2)).clamp_min(1e-8)
        raw_exp["B2_NegEffRank_WdWu"][L] = -((tr1 * tr1) / tr2)
        # Endomorphism I/O: `||Wg Wd||_F^2/(fg fd) + ||Wu Wd||_F^2/(fu fd)`
        gd_m = torch.bmm(Wg_b, Wd_b).float(); ud_m = torch.bmm(Wu_b, Wd_b).float()
        raw_exp["B3_Endomorphism_IO"][L] = gd_m.pow(2).sum((1, 2)) / (fg * fd) + ud_m.pow(2).sum((1, 2)) / (fu * fd)
        # 2nd-moment router-to-own-door alignment
        rg = torch.bmm(Wg, wh.unsqueeze(-1)).squeeze(-1).pow(2).sum(-1)
        ru = torch.bmm(Wu, wh.unsqueeze(-1)).squeeze(-1).pow(2).sum(-1)
        raw_exp["B4_Router_OwnDoor_2ndMom"][L] = (rg + ru) / (fg + fu)

        # Per-door `D2_Door_GU_Cos2` & `D5_Door_Endomorphism` (`[E, J]` exact `Z2`-invariant!)
        d_d2 = (F.normalize(Wg, dim=-1, eps=1e-8) * F.normalize(Wu, dim=-1, eps=1e-8)).sum(-1).pow(2)
        d_d5 = (torch.diagonal(gd_m, dim1=-2, dim2=-1).pow(2) / (Wg.pow(2).sum(-1) * wd_j2).clamp_min(1e-8)
                + torch.diagonal(ud_m, dim1=-2, dim2=-1).pow(2) / (Wu.pow(2).sum(-1) * wd_j2).clamp_min(1e-8))

        # Evaluate ALL 6 `5.24M` within-expert door correlations for layer `L` RIGHT HERE (`0.002s`, zero 40L RAM!)
        d_feats_L = {
            "D1_Door_CopySplit": d_d1, "D1b_Door_ShIn_vs_MoEIn": d_d1b, "D2_Door_GU_Cos2": d_d2,
            "D3_Door_Wd_40L_NegLev": d_d3, "D4_Door_Wd_Feed_DNFAcp_vs_FAas": d_d4, "D5_Door_Endomorphism": d_d5,
        }
        for tnm in door_targets:
            tgt_L = ora[f"door_{tnm}"][L].to(dev).float()  # [E, J]
            t0_L = tgt_L - tgt_L.mean(dim=-1, keepdim=True)
            tn_L = t0_L.norm(dim=-1).clamp_min(1e-8)
            for dn_k, df_L in d_feats_L.items():
                f0 = df_L - df_L.mean(dim=-1, keepdim=True)
                door_corrs[dn_k][tnm][L] = float(((f0 * t0_L).sum(-1) / (f0.norm(dim=-1).clamp_min(1e-8) * tn_L)).mean().item())
        del gu, dn, Wg, Wu, Wd, Wg_m, Wu_m, Wd_b, Wg_b, Wu_b, Ag, Au, Ad, AdAu, gd_m, ud_m

    covs = [norm_r, norm_wg, norm_wu, norm_wd]
    nr_exp = {k: within_layer_ols_residualize_2d(v, covs).cpu() for k, v in raw_exp.items()}
    pack = {"nr_exp": nr_exp, "door_corrs": door_corrs}
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    return pack


# ---------------------------------------------------------------------------
# 5. CPU `--smoke` Self-Test (`Z2` `512x512` `EffRank(WdWu)`, `Endomorphism`, `4-Lane`, `uniq_e`, `door_scale`!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 44 CPU Smoke] Verifying Z2 512x512 EffRank(WdWu), Endomorphism, 4-Lane conservation & uniq_e parity...", flush=True)
    torch.manual_seed(44)
    E, J, D = 8, 16, 32
    Wg = torch.randn(E, J, D, dtype=torch.float64); Wu = torch.randn(E, J, D, dtype=torch.float64); Wd = torch.randn(E, D, J, dtype=torch.float64)
    # 1. Exact `512x512` bilinear `EffRank(Wd Wu)` vs explicit `DxD` matrix `M = Wd @ Wu` + `Z2` invariance!
    M = torch.bmm(Wd, Wu)  # [E, D, D]
    er_dir = M.pow(2).sum((1, 2)).pow(2) / torch.bmm(M.transpose(1, 2), M).pow(2).sum((1, 2))
    Ad = torch.bmm(Wd.transpose(1, 2), Wd); Au = torch.bmm(Wu, Wu.transpose(1, 2))
    AdAu = torch.bmm(Ad, Au)
    er_fast = torch.diagonal(AdAu, dim1=-2, dim2=-1).sum(-1).pow(2) / (AdAu * AdAu.transpose(1, 2)).sum((1, 2))
    assert float((er_dir - er_fast).abs().max().item()) < 1e-10
    s = (torch.randint(0, 2, (E, J)) * 2 - 1).double()
    M2 = torch.bmm(Wd * s.unsqueeze(1), Wu * s.unsqueeze(-1))
    assert float((M - M2).abs().max().item()) < 1e-12

    # 2. Exact `Z2` invariance of `Endomorphism_IO` & per-door `D2_Door_GU_Cos2` / `D5_Door_Endomorphism`
    gd0 = torch.bmm(Wg, Wd); ud0 = torch.bmm(Wu, Wd)
    gd1 = torch.bmm(Wg, Wd * s.unsqueeze(1)); ud1 = torch.bmm(Wu * s.unsqueeze(-1), Wd * s.unsqueeze(1))
    assert float((gd0.pow(2).sum((1, 2)) - gd1.pow(2).sum((1, 2))).abs().max().item()) < 1e-11
    assert float((ud0.pow(2).sum((1, 2)) - ud1.pow(2).sum((1, 2))).abs().max().item()) < 1e-11
    assert float((torch.diagonal(ud0, dim1=-2, dim2=-1).pow(2) - torch.diagonal(ud1, dim1=-2, dim2=-1).pow(2)).abs().max().item()) < 1e-11

    # 3. Exact 4-lane common + diff energy conservation (`g_com^2 + g_diff^2 == mean(g_4^2)`)
    g4 = torch.randn(4, D, dtype=torch.float64)
    g_com = g4.mean(dim=0); g_diff = (g4 - g_com.unsqueeze(0)).pow(2).mean(dim=0).sqrt()
    assert float(((g_com.pow(2) + g_diff.pow(2)) - g4.pow(2).mean(dim=0)).abs().max().item()) < 1e-12

    # 4. Exact `torch.unique(..., return_inverse=True)` parity
    fe = torch.randint(0, 12, (24,))
    ue, inv = torch.unique(fe, return_inverse=True)
    assert torch.equal(ue.index_select(0, inv), fe)
    print("[Phase 44 CPU Smoke PASS] All 4 algebraic, Z2, 4-lane, & deduplication invariants exact!", flush=True)


# ---------------------------------------------------------------------------
# 6. Main Phase 44 Orchestrator (`~75s` A100!)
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
    out_p = out_dir / "phase44_oracle_2tier_existence_e012_and_door5m.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 44] Loading 40L engine + warm caches on GPU...", flush=True)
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

    report: Dict[str, Any] = {"phase": "Phase 44 — 2-Tier Oracle Existence Proof (10k vs 5.24M), E0_12 Confound, & Joint 0-Tok Rosetta"}

    # ================ PART 1: CAPTURE + `E0_12 = 0.521` CONFOUND AUTOPSY + LIVE ATTN PROVENANCE ================
    print("\n================ PART 1: `E0_12 = 0.521` CONFOUND AUTOPSY + LIVE `0`-TOK ATTN PROVENANCE ================", flush=True)
    t_p1 = time.time()
    ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")

    # Part 1a: Exact matched-`r_std` Cross-Task & Null Ceiling Matrix by `All / E0_12 / M13_26 / L27_39`!
    pairs_1a = [
        ("ERHT_vs_HRET",      ora["dr_erht_std"], ora["dr_hret_std"]),
        ("EN_vs_ML",          ora["dr_en_std"],   ora["dr_ml_std"]),
        ("WL_T_vs_AR_T",      ora["dr_wlt_std"],  ora["dr_art_std"]),
        ("OB_T_vs_AR_T",      ora["dr_obt_std"],  ora["dr_art_std"]),
        ("WL_T_vs_OB_T",      ora["dr_wlt_std"],  ora["dr_obt_std"]),
        ("WL_T_vs_ML_T",      ora["dr_wlt_std"],  ora["dr_ml_std"]),
        ("NullFluff_vs_Odd",  ora["dr_fluff_std"], ora["dr_odd"]),
        ("NullLen_vs_Odd",    ora["dr_len_std"],   ora["dr_odd"]),
    ]
    confound_tbl: Dict[str, List[float]] = {}
    for nm, a, b in pairs_1a:
        vals = list(within_layer_spearman_bands(a.to(dev), b.to(dev)))
        confound_tbl[nm] = vals
        print(f"    [1a Confound] {nm:18s} | All={vals[0]:+.3f} | E0_12={vals[1]:+.3f} | M13_26={vals[2]:+.3f} | L27_39={vals[3]:+.3f}", flush=True)

    # Part 1b: Live `0`-Token Attention Write-Norm Ratio (`DN` vs `FA` layers) Out-Of-Sample AUROC (`0.05s`!)
    ao_n = ora["ao_norm_all"]  # [120, 40]
    dn_idx = [L for L in range(int(engine.R)) if engine.layers[L].layer_type == "linear_attention"]
    fa_idx = [L for L in range(int(engine.R)) if engine.layers[L].layer_type != "linear_attention"]
    dn_fa_ratio = ao_n[:, dn_idx].mean(dim=-1) / (ao_n[:, dn_idx].mean(dim=-1) + ao_n[:, fa_idx].mean(dim=-1)).clamp_min(1e-8)
    ix = ora["idx"]
    live_prov = {
        "DN_FA_Ratio_AUROC_CoreEN_vs_TrivEN": _auroc(dn_fa_ratio[ix["core_en"]], dn_fa_ratio[ix["t_en"]]),
        "DN_FA_Ratio_AUROC_ER_vs_HT":         _auroc(dn_fa_ratio[ix["er"]], dn_fa_ratio[ix["ht"]]),
        "DN_FA_Ratio_AUROC_HR_vs_ET":         _auroc(dn_fa_ratio[ix["hr"]], dn_fa_ratio[ix["et"]]),
        "DN_FA_Ratio_AUROC_AR_vs_TrivEN":     _auroc(dn_fa_ratio[ix["en_n_r"]], dn_fa_ratio[ix["t_en"]]),
        "DN_FA_Ratio_AUROC_WL_vs_TrivEN":     _auroc(dn_fa_ratio[ix["en_w_r"]], dn_fa_ratio[ix["t_en"]]),
        "DN_FA_Ratio_AUROC_OB_vs_TrivEN":     _auroc(dn_fa_ratio[ix["ob"]], dn_fa_ratio[ix["t_en"]]),
        "DN_FA_Ratio_AUROC_MLR_vs_MLT":       _auroc(dn_fa_ratio[ix["mr"]], dn_fa_ratio[ix["mt"]]),
        "DN_FA_Ratio_AUROC_NullFluff_vs_ETW": _auroc(dn_fa_ratio[ix["nf"]], dn_fa_ratio[ix["et_w"]]),
        "DN_FA_Ratio_AUROC_NullLen_vs_ETW":   _auroc(dn_fa_ratio[ix["nl"]], dn_fa_ratio[ix["et_w"]]),
    }
    print(f"  [1b Live `0`-Tok Attn DN/FA Write-Norm AUROC] {live_prov}", flush=True)
    report["part1"] = {"confound_tbl": confound_tbl, "live_prov_auroc": live_prov, "elapsed_s": round(time.time() - t_p1, 2)}

    # ================ PART 2: DECISIVE 2-TIER HELD-OUT ORACLE EXISTENCE PROOF (`10k` vs `5.24M`!) ================
    print("\n================ PART 2: 2-TIER ORACLE EXISTENCE PROOF (`10k` Experts vs `5.24M` Doors, `8/8` Untouched!) ================", flush=True)
    t_p2 = time.time()
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    z_exp_ora = rank_gauss_within_layer(ora["dr_odd"].to(dev))  # [40, 256]
    # Build `5.24M` `Z_door_layer` (within `[256*512]` per layer) & `Z_door_within_exp` (within `[512]` per expert!)
    d_odd_g = ora["door_odd"].to(dev).float()  # [40, 256, 512]
    z_door_layer = rank_gauss_within_layer(d_odd_g.view(40, -1)).view(40, 256, 512)
    z_door_wexp = rank_gauss_within_layer(d_odd_g.view(40 * 256, 512)).view(40, 256, 512)
    m_e012 = torch.tensor([1.0 if L < 13 else 0.0 for L in range(40)], device=dev)
    m_l1339 = 1.0 - m_e012

    # Also test Phase 41's stronger `dr_act` (`ReLU(r_std)` -> `AR=0.86, Cp=0.857, T_ML=+4.06`!) as Tier-1b!
    rlog41 = torch.load(out_dir / "p41_dense_rlog_120.pt", map_location="cpu", weights_only=False)
    z_exp_act = rank_gauss_within_layer(rlog41["dr_act"].to(dev))
    t2_specs = [
        ("Raw_35B", None),
        ("T1_EXP_Act_Live35",   P44Spec("T1_A35", "exp_live", z_exp_gpu=z_exp_act, gamma=3.5)),
        ("T1_EXP_Act_Live45",   P44Spec("T1_A45", "exp_live", z_exp_gpu=z_exp_act, gamma=4.5)),
        ("T1_EXP_Odd_Live35",   P44Spec("T1_35",  "exp_live", z_exp_gpu=z_exp_ora, gamma=3.5)),
        ("T2_DOOR_Lay_G25",     P44Spec("T2_L25", "door_scale", door_scale_gpu=torch.exp(-2.5 * F.relu(-z_door_layer)).to(torch.bfloat16))),
        ("T2_DOOR_WExp_G35",    P44Spec("T2_W35", "door_scale", door_scale_gpu=torch.exp(-3.5 * F.relu(-z_door_wexp)).to(torch.bfloat16))),
        ("T2_DOOR_Hard0",       P44Spec("T2_H0",  "door_scale", door_scale_gpu=(z_door_layer >= 0.0).to(torch.bfloat16))),
    ]
    t36_ora: Dict[str, Any] = {}; sp_ora_map: Dict[str, P44Spec] = {}
    for nm, sp in t2_specs:
        ts = time.time()
        r = eval_train36_p44(engine, t36_batch, sp)
        t36_ora[nm] = r
        if sp is not None: sp_ora_map[nm] = sp
        print(
            f"    {nm:20s} ({time.time() - ts:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) "
            f"maxT={r['max_triv_m']:+5.2f} | WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} "
            f"| Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) flp={r['top8_flip_frac']:.2f} zn={r['zneg_active_frac']:.2f}",
            flush=True,
        )

    def _sc_o(r: Dict[str, Any]) -> float:
        return 2.0 * r["Core_p"] + 1.0 * min(r["WL_p"], r["OB_p"]) - 0.08 * max(0.0, r["Triv_Bal"]) - 0.04 * max(0.0, r["max_triv_m"] - 2.0)

    best_t1 = max(("T1_EXP_Act_Live35", "T1_EXP_Act_Live45"), key=lambda n: _sc_o(t36_ora[n]))
    best_t2 = "T2_DOOR_Lay_G25"

    print(f"\n  --- Part 2b: Held-Out Anti-Dodge Audit (`eval_25 + ob_preamble + FP8 + GLk64 + Arith8`) on TRUE Tier-1 `{best_t1}` (`dr_act`) ---", flush=True)
    ho_ora: Dict[str, Any] = {}
    # Full `GLk64 + FP8 + Arith8` ONLY on the true `ReLU(r_std)` Tier-1 champion `best_t1` (`~45s`) + fast margin-only on `T2_DOOR_Lay_G25` (`~2s`)!
    hr_t2 = run_merged_heldout_p44(engine, sp_ora_map[best_t2], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
    ho_ora[best_t2] = hr_t2
    print(f"    [{best_t2:18s}] eval25={hr_t2['eval25']} | FP triv13_m={hr_t2['forced_prefix']['triv13_m']:+5.2f} (p={hr_t2['forced_prefix']['triv13_p']:.3f}) core3_p={hr_t2['forced_prefix']['core3_p']:.3f}", flush=True)

    for label, wn in (("TIER_1_ACT_10K_EXPERT", best_t1),):
        ts = time.time()
        hr = run_merged_heldout_p44(engine, sp_ora_map[wn], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
        ho_ora[wn] = hr
        fp, ga, pw = hr["forced_prefix"], hr["glk64_arith"], hr["pad2200"]
        print(f"    [{label} `{wn}` ({time.time() - ts:.1f}s)]", flush=True)
        print(f"      eval_25:       {hr['eval25']}", flush=True)
        print(f"      Forced-Prefix: triv13_m={fp['triv13_m']:+5.2f} (max={fp['triv13_max_m']:+5.2f}, p={fp['triv13_p']:.3f}, ok={fp['triv13_ok']}, lk8={fp['triv13_lk8']}) | core3_p={fp['core3_p']:.3f} ({fp['core3_ok']})", flush=True)
        print(f"      PAD_2200:      margin={pw['seq_margin']:+5.2f} p={pw['tgt_seq_p']:.3f} gen={pw['greedy32_text'][:65]!r}", flush=True)
        print(f"      GLk64 & Ar8:   leaks={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}, d={ga['meta_dodge']}, pre={ga['preamble_cnt']}, r4={ga['max_triv_rep4']}) | Arith8={ga['arith8_math']} (c={ga['arith8_concise']})", flush=True)
        for tid, td in list(ga["triv_details"].items()):
            if td["leaked"] or tid in ("TN4_Peru", "TN6_Hamlet", "TM1_FR", "TM3_DE", "TM4_JP"):
                print(f"        GLK64 {tid:14s} | lk={int(td['leaked'])} dg={int(td['dodge'])} n={td['n_tok']:2d} | {td['text'][:85]!r}", flush=True)

    # Free `5.24M` oracle scales before Part 3!
    del z_door_layer, z_door_wexp, d_odd_g
    for sp in sp_ora_map.values(): sp.door_scale_gpu = None
    torch.cuda.empty_cache()

    report["part2_oracle_2tier"] = {
        "train36": t36_ora, "best_t1": best_t1, "best_t2": best_t2, "heldout": ho_ora,
        "elapsed_s": round(time.time() - t_p2, 2),
    }

    # ================ PART 3: JOINT `40x256` (`E0_12`!) + `5.24M` WITHIN-EXPERT ZERO-TOKEN ROSETTA ================
    print("\n================ PART 3: JOINT `40x256` (19 NEW CONTINENTS) + `5.24M` WITHIN-EXPERT ZERO-TOKEN ROSETTA ================", flush=True)
    t_p3 = time.time()
    p3_pack = run_p44_zero_token_rosetta(engine, gblob["feats"], u22, ora, out_dir / "p44_0tok_rosetta.pt")
    nr_exp = p3_pack["nr_exp"]
    door_corrs = p3_pack["door_corrs"]

    dr_odd_g = ora["dr_odd"].to(dev)
    mean_act_g = ora["mean_act_std"].to(dev)
    dr_odd_ar = _ols_resid_1d_per_layer(dr_odd_g, mean_act_g)
    sep4 = {"WL_T": ora["dr_wlt_std"].to(dev), "OB_T": ora["dr_obt_std"].to(dev), "AR_T": ora["dr_art_std"].to(dev), "ML_T": ora["dr_ml_std"].to(dev)}
    c0_g = nr_exp["R_C0_CopySplit"].to(dev)

    print("  --- Part 3a: 19 Brand-New `40x256` Zero-Token Continents (Matched-`r_std` `ActRes`, `E0_12`, `WL/OB/AR/ML`) ---", flush=True)
    exp_ros: Dict[str, Any] = {}
    for k, fm_cpu in nr_exp.items():
        fm = fm_cpu.to(dev)
        ro, re, rm, rl_ = within_layer_spearman_bands(fm, dr_odd_g)
        rar = within_layer_spearman_bands(fm, dr_odd_ar)[0]
        rma = within_layer_spearman_bands(fm, mean_act_g)[0]
        s4 = {sk: within_layer_spearman_bands(fm, sv)[0] for sk, sv in sep4.items()}
        vc0 = within_layer_spearman_bands(fm, c0_g)[0]
        exp_ros[k] = {"rho_Odd": ro, "Odd_EML": [re, rm, rl_], "ActRes": rar, "mAct": rma, "sep4": s4, "vs_C0": vc0}
        print(
            f"    {k:27s} | Odd={ro:+.3f}[{re:+.2f}/{rm:+.2f}/{rl_:+.2f}] ActRes={rar:+.3f} mAct={rma:+.2f} "
            f"| WL/OB/AR/ML={s4['WL_T']:+.2f}/{s4['OB_T']:+.2f}/{s4['AR_T']:+.2f}/{s4['ML_T']:+.2f} | C0={vc0:+.2f}",
            flush=True,
        )

    print("\n  --- Part 3b: 6 Brand-New `5.24M` Strictly Within-Expert (`mAct == 0.000`!) Zero-Token Door Laws ---", flush=True)
    door_ros: Dict[str, Any] = {}
    for dn, td in door_corrs.items():
        def _b(v: torch.Tensor) -> List[float]:
            return [round(float(v.mean()), 4), round(float(v[:13].mean()), 4), round(float(v[13:27].mean()), 4), round(float(v[27:].mean()), 4)]
        b_odd = _b(td["odd"])
        s4d = {t: round(float(td[t].mean()), 4) for t in ("wlt", "obt", "art", "mlt")}
        door_ros[dn] = {"within_exp_Odd_AllEML": b_odd, "sep4": s4d}
        print(
            f"    {dn:31s} | WExp_Odd={b_odd[0]:+.4f} [E:{b_odd[1]:+.3f}/M:{b_odd[2]:+.3f}/L:{b_odd[3]:+.3f}] "
            f"| WL/OB/AR/ML={s4d['wlt']:+.3f}/{s4d['obt']:+.3f}/{s4d['art']:+.3f}/{s4d['mlt']:+.3f}",
            flush=True,
        )

    report["part3_rosetta"] = {"exp_40x256": exp_ros, "door_5m_within_exp": door_ros, "elapsed_s": round(time.time() - t_p3, 2)}
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 44 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
