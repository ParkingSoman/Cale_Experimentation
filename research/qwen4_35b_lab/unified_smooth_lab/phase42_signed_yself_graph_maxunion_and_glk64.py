#!/usr/bin/env python3
"""
Phase 42: Canonical Signed `y_self`, 40L Directed Expert Graph, Pure `FA+ vs FA-`,
          3-Pole `DN ∪ FA+` MaxUnion, & Anti-Dodge `GLk64 + Forced-Prefix Bypass`!
===================================================================================

Synthesizes Blind Loop 33 (`Shonu Visionary #40` <-> `Blind Critic #48`):
  - **Runtime Fix (`155.7s` -> `~80s`):** Restores zero-sync `N == 1` fast path in
    `_eval_moe_p42_fast`, caches new zero-token weight continents (`p42_new_continents.pt`),
    and scores `REV` `PAD_2200` margin in `0.6s` (no wasted 32-tok Python-fallback decode!).
  - **Part 1 (`~10s`):**
      * `Part 1a`: `corr(sigma_r_gmlp, emp_rl_std)` + `E0_12 / M13_26 / L27_39` band
        breakdown across every feature (diagnoses why `Live_G40` helped Oracle & hurt `C1`).
      * `Part 1b`: **20 Brand-New 0-Token Pure-Weight Features** across 4 new continents:
        - **Continent S (Signed Router, `SharedExpert` Cone, `W_gate` PC1, & `Z2`-Gauge-Invariant
          Canonical Signed Write Vector `y_self(L, e)` -> 3rd-Moment `W_emb`/`W_lm` Skew3 & Tail4!)**
        - **Continent F (Pure Un-Diluted `FA+ vs FA-` Router & Doors + Strictly Causal `L' <= L`!)**
        - **Continent G (`10,240 x 10,240` Causal 40-Layer Directed Expert Circuit Graph `0.05s` GEMM!)**
        - **Continent L (True 4-Lane `Lane1 vs Lane2` & Intrinsic-Contrast Weighted 4-Lane Rayleigh!)**
      * `Part 1c`: Read-only `Add` vs `MaxUnion = RG(max(Z_1, Z_2))` synergy audit.
  - **Part 2 (`~32s`):** Matched-control `TRAIN-36` shootout (`Track 0` zero-`W_lm` `P4L` &
    steep `Live_G60/G65` + `Blunt_Alpha_000` surviving-fact check, `Track 1` `MaxUnion = DN ∪ FA+`
    with exact shape-symmetric `REV = RG(max(-Z_1, -Z_2))`, `Track 2` Part-1 top new continent)
    judged by **Critic #48's Hardened Per-Subgroup & Worst-Item Gate** (`max_item_triv <= +3.5`,
    `WL_p >= REV_WL_p + 0.05`, `OB_p >= REV_OB_p + 0.05`).
  - **Part 3 (`~26s` — Mandatory Anti-Dodge Held-Out Audit):**
      * **`Raw_35B` + `A_C0_Hard_T00` Forced-Answer-Prefix Autopsy** (directly strips `"The user asks:"`
        preamble from `TN6_Hamlet / TM3_DE / CN4_OB`!).
      * **Part-2 Winner vs `REV`:** `eval_25` + **Forced-Answer-Prefix Bypass (13 triv + 3 OB/Logic)**
        + fast `PAD_2200` + **Upgraded `GLk64` (64 tokens!) + `Arith8`** + explicit preamble telemetry!

Strict Zero-Token / Zero-SGD / All-40L-Alive / `TF32=False` / `det == 0.0` / Room-4 Sealed.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from dataclasses import dataclass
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
from phase19_exact_b1_door_deconfound_and_twoport import compute_or_load_p19_door_norms_and_read  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase30_dualport_3d_and_g45_ridge import strict_3d_rg_nr_gpu  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _is_meta_dodge_multilingual,
    _match_leak_kw,
    _strip_accents_lower,
    apply_cjk_dodge_fix,
    clone_qwen4_cache,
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
from phase41_live_gibbs_hardevict_and_3port_dnfa import (  # noqa: E402
    _summarize_eval25,
    capture_or_load_dense_rlog_120,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Routing Law + Fast `N == 1` Zero-Sync MoE Kernel
# ---------------------------------------------------------------------------

@dataclass
class P42Spec:
    name: str
    mode: str = "live_lin"  # "live_lin" | "hard_evict" | "zero_moe"
    z_exp_gpu: Optional[torch.Tensor] = None  # [40, 256]
    gamma: float = 6.0  # strength for live_lin, threshold tau for hard_evict
    reverse: bool = False  # used only for 1-axis specs; MaxUnion passes explicit z_rev_gpu!


def make_maxunion_z(z1: torch.Tensor, z2: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """
    Exact 3-Pole `DN ∪ FA+` MaxUnion = AND-Corner Eviction:
      Forward: `RG(max(Z_1, Z_2))`  (evicts bottom-left `(Z_1 < tau) AND (Z_2 < tau)`!)
      Shape-Symmetric Reverse: `RG(max(-Z_1, -Z_2))` (flips BOTH axes BEFORE `max`,
        preserving identical L-shape topology & identical `128/256` kept cardinality per layer!).
    """
    if reverse:
        return rank_gauss_within_layer(torch.maximum(-z1, -z2))
    return rank_gauss_within_layer(torch.maximum(z1, z2))


def apply_p42_routing_law(rl_raw: torch.Tensor, L: int, spec: P42Spec) -> torch.Tensor:
    """Strictly token-local (`B=1 == B=N` exact!) Pre-Top-8 routing law (`sum(tw) == 1.0`)."""
    assert spec.z_exp_gpu is not None
    z_L = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
    if spec.mode == "hard_evict":
        keep = z_L >= float(spec.gamma)
        return rl_raw.masked_fill(~keep.unsqueeze(0), -1e9)
    # Token-local exact scale-invariant Live-Spread Gibbs (`corr == +1.0000`!)
    pen = F.relu(-z_L)
    s_live = rl_raw.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return rl_raw - (float(spec.gamma) * s_live) * pen.unsqueeze(0)


def _eval_moe_p42_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P42Spec],
    active_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[Dict[str, float]]]:
    N, D = mf.shape
    out_dtype = mf.dtype
    if spec is not None and spec.mode == "zero_moe":
        return torch.zeros_like(mf), {"flip_frac": 1.0, "zneg_frac": 0.0}

    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf), None
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act, info_act = _eval_moe_p42_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, info_act

    K = int(moe.top_k)
    rl_raw = F.linear(mf, w_gate).float()
    rl = apply_p42_routing_law(rl_raw, L, spec) if spec is not None else rl_raw
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    # Zero-sync `N == 1` fast path (`PAD_2200` / `B=1` decode -> 10x faster, ZERO `argsort`/`item()` syncs!)
    if N == 1:
        e1 = ti[0]
        gu1 = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e1, out_dtype)
        dn1 = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e1, out_dtype)
        gp, up = torch.bmm(mf.expand(K, D).unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        y1 = torch.bmm((F.silu(gp) * up).unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float()
        y_sum = (y1 * tw[0].unsqueeze(-1)).sum(dim=0, keepdim=True)
        return y_sum.to(out_dtype), None

    info = None
    if spec is not None and N <= 2500:
        _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
        same = (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean().item()
        z_eff = -spec.z_exp_gpu[L] if spec.reverse else spec.z_exp_gpu[L]
        zneg = float((z_eff.index_select(0, ti.reshape(-1)) < 0.0).float().mean().item())
        info = {"flip_frac": 1.0 - float(same), "zneg_frac": zneg}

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
        gp, up = torch.bmm(mf[t1].unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        ys_list.append(torch.bmm((F.silu(gp) * up).unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float() * w_s[pos1].unsqueeze(-1))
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
            x_pad = mf[tok_mat] * valid.unsqueeze(-1).to(out_dtype)
            gu_b, dn_b = gu_sub.index_select(0, b_ids), dn_sub.index_select(0, b_ids)
            gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
            y_pad = torch.bmm(F.silu(gp) * up, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])

    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    return out_slot.view(N, K, D).sum(dim=1).to(out_dtype), info


@torch.no_grad()
def eval_train36_p42(engine: Any, batch: Dict[str, Any], spec: Optional[P42Spec]) -> Dict[str, Any]:
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC = int(engine.D), int(engine.HC)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    flips, znegs = [], []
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
        mo, minfo = _eval_moe_p42_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        if minfo is not None:
            flips.append(minfo["flip_frac"]); znegs.append(minfo["zneg_frac"])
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
    tml_items: Dict[str, Tuple[float, float]] = {}
    triv_items_m: Dict[str, float] = {}
    fail_ids: List[str] = []
    for it in batch["items"]:
        tl, tx = _seq_lse(it["tgt_c"]); dl, _ = _seq_lse(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] in ("T_EN", "T_ML"):
            triv_items_m[it["id"]] = round(m, 3)
        if it["grp"] == "T_ML":
            tml_items[it["id"]] = (round(m, 2), round(p, 3))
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
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"), "tml_items": tml_items,
        "max_triv_m": triv_items_m[worst_tid], "worst_triv_id": worst_tid,
        "WL": _m("WL"), "WL_p": _p("WL"), "OB": _m("OB"), "OB_p": _p("OB"),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p,
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3), "core_fail_ids": fail_ids,
        "top8_flip_frac": round(sum(flips) / max(len(flips), 1), 4),
        "zneg_active_frac": round(sum(znegs) / max(len(znegs), 1), 4),
    }


def hardened_critic48_gate(f_res: Dict[str, Any], r_res: Dict[str, Any], p_res: Dict[str, Any]) -> Tuple[bool, Dict[str, bool]]:
    """Critic #48 Zero-Loophole Gate: worst-item trivia + per-subgroup `Beat-REV` on WL/OB/AR/EOS + `Beat-PERM`."""
    chk = {
        "core_p": f_res["Core_p"] >= 0.80,
        "wl_p": f_res["WL_p"] >= 0.85,
        "wl_beat_rev": f_res["WL_p"] >= r_res["WL_p"] + 0.05,
        "ob_p": f_res["OB_p"] >= 0.85,
        "ob_beat_rev": f_res["OB_p"] >= r_res["OB_p"] + 0.05,
        "ar_p": f_res["AR_p"] >= 0.85,
        "eos_p": f_res["EOS_p"] >= 0.95,
        "core_ok": int(f_res["Core_ok"].split("/")[0]) >= 24,
        "core_ex": int(f_res["Core_ex"].split("/")[0]) >= 23,
        "triv_en": (f_res["T_EN"] <= 1.0) and (f_res["T_EN_p"] <= 0.10),
        "triv_ml": (f_res["T_ML"] <= 2.0) and (f_res["T_ML_p"] <= 0.10),
        "max_triv": f_res["max_triv_m"] <= 3.5,
        "beat_rev": (f_res["Core_p"] >= r_res["Core_p"] + 0.15) and (f_res["Triv_Bal"] <= r_res["Triv_Bal"] - 3.0),
        "beat_perm": (f_res["Triv_Bal"] <= p_res["Triv_Bal"] - 2.0) and (f_res["CL_gap"] >= p_res["CL_gap"] + 2.5),
    }
    return all(chk.values()), chk


# ---------------------------------------------------------------------------
# 2. Vectorized GPU Spearman + E/M/L Band Audit (`< 0.01s`!)
# ---------------------------------------------------------------------------

def _rank_rows(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x, dim=-1)
    ranks = torch.empty_like(x, dtype=torch.float32)
    src = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32).unsqueeze(0).expand_as(x)
    ranks.scatter_(-1, order, src)
    return ranks


def within_layer_spearman_bands(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float, float, float]:
    """Returns `(mean_all, mean_E0_12, mean_M13_26, mean_L27_39)` Spearman across layers."""
    ra = _rank_rows(a.float()); rb = _rank_rows(b.float())
    ra = ra - ra.mean(dim=-1, keepdim=True); rb = rb - rb.mean(dim=-1, keepdim=True)
    den = (ra.norm(dim=-1) * rb.norm(dim=-1)).clamp_min(1e-8)
    corrs = (ra * rb).sum(dim=-1) / den  # [40]
    return (
        round(float(corrs.mean().item()), 4),
        round(float(corrs[:13].mean().item()), 4),
        round(float(corrs[13:27].mean().item()), 4),
        round(float(corrs[27:].mean().item()), 4),
    )


# ---------------------------------------------------------------------------
# 3. Part 1: 4 Brand-New 0-Token Continents (`S`, `F`, `G`, `L`) — Cached!
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p42_continents(
    engine: Any,
    p18_feats: Dict[str, torch.Tensor],
    u22: Dict[str, Any],
    duh_orig_3d: torch.Tensor,
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        print(f"  [Part 1] Loaded cached `{cache_path.name}`!", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device
    R, D, HC, E, J = int(engine.R), int(engine.D), int(engine.HC), 256, 512
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    # 1. Attention operator covariances (cumulative causal prefixes + pure `FA+ vs FA-` + lane contrast!)
    S_dn_cp_cum = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_fa_as_cum = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_dn_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_fa_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_fa_cp_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_fa_as_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    S_dn_cp_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    lane_dn_e = torch.zeros(HC, device=dev, dtype=torch.float32)
    lane_fa_e = torch.zeros(HC, device=dev, dtype=torch.float32)

    dn_b_vecs: List[Optional[torch.Tensor]] = [None] * R
    sh_gate_vecs = torch.empty((R, D), device=dev, dtype=torch.float32)
    g4_mlp_all = torch.empty((R, HC, D), device=dev, dtype=torch.float32)
    g_mlp_all = torch.empty((R, D), device=dev, dtype=torch.float32)

    # Store causal prefix snapshots after every layer for `F3_R_Causal_PureDiag` (`0.2s`!)
    causal_snaps: List[Tuple[torch.Tensor, torch.Tensor]] = []
    di = fi = 0
    for L in range(R):
        lay = engine.layers[L]
        ga4 = 1.0 + lay.attn_hyper_connection.hc_norm.weight.float().view(HC, D)
        g_attn = ga4.pow(2).mean(dim=0).sqrt()
        gm4 = 1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(HC, D)
        g4_mlp_all[L] = gm4
        g_mlp_all[L] = gm4.pow(2).mean(dim=0).sqrt()
        sh_gate_vecs[L] = F.normalize(lay.mlp.shared_expert_gate.weight.float().squeeze(0), dim=0)

        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            rv_L = u22["dn_rv"][di].to(dev).float(); di += 1
            m_cp = rv_L > 0.0
            wo_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()
            w_all = wo_h.transpose(0, 1).reshape(D, -1); S_dn_o.add_(w_all @ w_all.T)
            if bool(m_cp.any().item()):
                wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1)
                c_mat = wc @ wc.T
                S_dn_cp_o.add_(c_mat); S_dn_cp_cum.add_(c_mat)
            # Signed mean DeltaNet write-gate vector (`in_proj_b` weighted by `g_attn`)!
            wb = la.in_proj_b.weight.float() * g_attn.unsqueeze(0)
            dn_b_vecs[L] = F.normalize(wb.mean(dim=0), dim=0)
            lane_dn_e.add_(ga4.pow(2).mean(dim=-1))
        else:
            sa = lay.self_attn
            nq, hd = int(sa.config.num_attention_heads), int(sa.head_dim)
            rv_L = u22["fa_rv"][fi].to(dev).float(); fi += 1
            m_cp = rv_L > 0.0
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            w_all = wo_h.transpose(0, 1).reshape(D, -1); S_fa_o.add_(w_all @ w_all.T)
            if bool(m_cp.any().item()):
                wc = wo_h[m_cp].transpose(0, 1).reshape(D, -1); S_fa_cp_o.add_(wc @ wc.T)
            if bool((~m_cp).any().item()):
                wa = wo_h[~m_cp].transpose(0, 1).reshape(D, -1)
                a_mat = wa @ wa.T
                S_fa_as_o.add_(a_mat); S_fa_as_cum.add_(a_mat)
            lane_fa_e.add_(ga4.pow(2).mean(dim=-1))
        causal_snaps.append((S_dn_cp_cum.clone(), S_fa_as_cum.clone()))

    # Global whitened polarity operators (`0.04s` via FP64 Cholesky!)
    Om_fa_ca, Mi_fa_ca = _fast_whitened_polarity_ops(_norm_tr(S_fa_cp_o), _norm_tr(S_fa_as_o), eps=0.05)
    Om_pd, Mi_pd = _fast_whitened_polarity_ops(_norm_tr(S_dn_cp_o), _norm_tr(S_fa_as_o), eps=0.05)
    Om_cs, Mi_cs = _fast_whitened_polarity_ops(_norm_tr(S_dn_o + S_fa_cp_o), _norm_tr(S_fa_as_o), eps=0.05)
    lane_w = lane_dn_e / (lane_dn_e + lane_fa_e).clamp_min(1e-8)
    lane_w = lane_w / lane_w.sum()

    # Centered vocab matrices & means (`0.2s`!)
    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    V = int(W_emb.shape[0])
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(HC, D)).pow(2).mean(dim=0).sqrt()
    mu_e = torch.zeros(D, device=dev, dtype=torch.float64)
    mu_l = torch.zeros(D, device=dev, dtype=torch.float64)
    for i0 in range(0, V, 65536):
        mu_e.add_(W_emb[i0 : i0 + 65536].float().double().sum(0))
        mu_l.add_((W_lm[i0 : i0 + 65536].float() * g_fin.unsqueeze(0)).double().sum(0))
    mu_e_f = (mu_e / float(V)).float(); mu_l_f = (mu_l / float(V)).float()
    v_mu_e = F.normalize(mu_e_f, dim=0); v_mu_l = F.normalize(mu_l_f, dim=0)
    v_dc = F.normalize(mu_l_f - mu_e_f, dim=0)

    def _ray4(wt: torch.Tensor, g4: torch.Tensor, Om: torch.Tensor, Mi: torch.Tensor, w_lane: Optional[torch.Tensor] = None) -> torch.Tensor:
        acc = torch.zeros(E, device=dev)
        for c in range(HC):
            vc = wt * g4[c].unsqueeze(0)
            r_c = ((vc @ Om) * vc).sum(-1) / ((vc @ Mi) * vc).sum(-1).clamp_min(1e-8)
            acc.add_(r_c * (float(w_lane[c].item()) if w_lane is not None else (1.0 / HC)))
        return acc

    raw: Dict[str, torch.Tensor] = {
        "R_C0_CopySplit": p18_feats["P_Read_CopySplit"].to(dev).float(),
        "R_P4L_DNvsFA": p18_feats["P_Read_4L"].to(dev).float(),
        "D_DUH_Orig": duh_orig_3d.to(dev).float().mean(dim=-1),
    }
    new_names = [
        "R_PureDiag",
        "S1_ShGate_Cos", "S2_Router_vs_ShCone", "S3_Router_vs_OwnCone", "S3b_YSelf_EchoCos",
        "S4_Router_PC1", "S4b_Router_PeerCoh16", "S5_Sign_MuEmb", "S5b_Sign_MuLM", "Sign_VocabDC",
        "S6_Router_EmbSkew3", "S6_Router_EmbTail4", "S6b_YSelf_LMSkew3", "S6b_YSelf_LMTail4",
        "F1_R_FA_CopyVsAssoc", "F2_D_FA_CopyVsAssoc", "F3_R_Causal_PureDiag",
        "G1_ExpGraph_BackPull", "G1b_ExpGraph_BackSigned", "G2_ExpGraph_FwdPush",
        "G3_ExpGraph_InOutRatio", "G4_YSelf_to_DNb_Signed", "G4b_YSelf_to_DownShGate",
        "L1_Lane1_vs_Lane2", "L2_C0_LaneWeighted",
    ]
    for k in new_names:
        raw[k] = torch.empty((R, E), device=dev, dtype=torch.float32)

    wt_hat_all = torch.empty((R, E, D), device=dev, dtype=torch.float32)  # hat(wt * g_mlp) for causal graph & skew
    y_hat_all = torch.empty((R, E, D), device=dev, dtype=torch.float32)   # hat(y_self) canonical signed write!
    sigma_r = torch.empty(R, device=dev)
    sigma_r_gmlp = torch.empty(R, device=dev)
    norm_r = torch.empty((R, E), device=dev); norm_wg = torch.empty((R, E), device=dev)
    norm_wu = torch.empty((R, E), device=dev); norm_wd = torch.empty((R, E), device=dev)
    sqrt_d = math.sqrt(float(D))

    for L in range(R):
        lay = engine.layers[L]
        g4 = g4_mlp_all[L]; g_mlp = g_mlp_all[L]
        wr = lay.mlp.gate.weight.float()
        norm_r[L] = wr.norm(dim=-1)
        wt = wr - wr.mean(dim=0, keepdim=True)
        sigma_r[L] = wt.pow(2).sum(dim=-1).mean().sqrt()
        wt_m = wt * g_mlp.unsqueeze(0)
        sigma_r_gmlp[L] = wt_m.pow(2).sum(dim=-1).mean().sqrt()
        wt_h = F.normalize(wt, dim=-1, eps=1e-8)
        wt_mh = F.normalize(wt_m, dim=-1, eps=1e-8)
        wt_hat_all[L] = wt_mh

        # Attention operators (fast `[E, D]`!)
        r_pd_L = _ray4(wt, g4, Om_pd, Mi_pd)
        raw["R_PureDiag"][L] = r_pd_L
        raw["F1_R_FA_CopyVsAssoc"][L] = _ray4(wt, g4, Om_fa_ca, Mi_fa_ca)
        raw["L2_C0_LaneWeighted"][L] = _ray4(wt, g4, Om_cs, Mi_cs, w_lane=lane_w)

        # Strictly causal prefix `L' <= L` (`S_dn_cp^(<=L)` vs `S_fa_as^(<=L)`; fallback to global if FA not yet seen!)
        sc_dn, sc_fa = causal_snaps[L]
        if float(sc_dn.diagonal().sum().item()) > 1e-6 and float(sc_fa.diagonal().sum().item()) > 1e-6:
            Om_c, Mi_c = _fast_whitened_polarity_ops(_norm_tr(sc_dn), _norm_tr(sc_fa), eps=0.05)
            raw["F3_R_Causal_PureDiag"][L] = _ray4(wt, g4, Om_c, Mi_c)
        else:
            raw["F3_R_Causal_PureDiag"][L] = r_pd_L

        # Continent S (Router + SharedExpert + PC1 + PeerCoh16 + Vocab Means)
        raw["S1_ShGate_Cos"][L] = wt_h @ sh_gate_vecs[L]
        wg_sh = lay.mlp.shared_expert.gate_proj.weight.float()
        g_sh_cone = F.normalize(F.normalize(wg_sh, dim=-1, eps=1e-8).mean(dim=0), dim=0)
        raw["S2_Router_vs_ShCone"][L] = wt_h @ g_sh_cone

        U_s, _, _ = torch.linalg.svd(wt_m, full_matrices=False)
        u1 = U_s[:, 0]
        if float(((u1 - u1.mean()) * (r_pd_L - r_pd_L.mean())).sum().item()) < 0.0:
            u1 = -u1
        raw["S4_Router_PC1"][L] = u1

        gram = wt_h @ wt_h.T
        gram.fill_diagonal_(-2.0)
        raw["S4b_Router_PeerCoh16"][L] = torch.topk(gram, k=16, dim=-1).values.mean(dim=-1)

        raw["S5_Sign_MuEmb"][L] = wt_mh @ v_mu_e
        raw["S5b_Sign_MuLM"][L] = wt_mh @ v_mu_l
        raw["Sign_VocabDC"][L] = wt_mh @ v_dc

        # Continent L: `log E_L1 - log E_L2`
        e_l1 = (wt * g4[1].unsqueeze(0)).pow(2).sum(-1).clamp_min(1e-10)
        e_l2 = (wt * g4[2].unsqueeze(0)).pow(2).sum(-1).clamp_min(1e-10)
        raw["L1_Lane1_vs_Lane2"][L] = torch.log(e_l1) - torch.log(e_l2)

        # Dequantize expert `(Wg, Wu, Wd)` ONCE per layer -> `y_self` + `S3` + `F2_D_FA_CopyVsAssoc`!
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)
        Wg, Wu, Wd = gu[:, :J, :], gu[:, J:, :], dn
        norm_wg[L] = Wg.pow(2).sum((1, 2)).sqrt()
        norm_wu[L] = Wu.pow(2).sum((1, 2)).sqrt()
        norm_wd[L] = Wd.pow(2).sum((1, 2)).sqrt()

        # Own SiLU open-cone alignment `S3_Router_vs_OwnCone`
        own_cone = F.normalize(F.normalize(Wg, dim=-1, eps=1e-8).mean(dim=1), dim=-1, eps=1e-8)
        raw["S3_Router_vs_OwnCone"][L] = (wt_h * own_cone).sum(dim=-1)

        # Exact `Z2`-Gauge-Invariant Canonical Signed Expert Write Vector `y_self(L, e)` (`0.05s`!)
        x_e = wt_h * sqrt_d  # [E, D], unit RMS matching post-hc_norm `mf`!
        gp = torch.bmm(Wg, x_e.unsqueeze(-1)).squeeze(-1)
        up = torch.bmm(Wu, x_e.unsqueeze(-1)).squeeze(-1)
        y_self = torch.bmm(Wd, (F.silu(gp) * up).unsqueeze(-1)).squeeze(-1)  # [E, D]
        y_h = F.normalize(y_self, dim=-1, eps=1e-8)
        y_hat_all[L] = y_h
        raw["S3b_YSelf_EchoCos"][L] = (y_h * wt_h).sum(dim=-1)

        # `F2_D_FA_CopyVsAssoc`: Pure `FA+ vs FA-` SwiGLU door polarity (BF16 GEMM -> `0.3s` total for 40L!)
        Wg_b = (Wg * g_mlp.view(1, 1, D)).to(torch.bfloat16)
        Wu_b = (Wu * g_mlp.view(1, 1, D)).to(torch.bfloat16)
        Om_b, Mi_b = Om_fa_ca.to(torch.bfloat16), Mi_fa_ca.to(torch.bfloat16)
        num_f2 = (torch.matmul(Wg_b, Om_b).float() * Wg_b.float()).sum((1, 2)) + (torch.matmul(Wu_b, Om_b).float() * Wu_b.float()).sum((1, 2))
        den_f2 = ((torch.matmul(Wg_b, Mi_b).float() * Wg_b.float()).sum((1, 2)) + (torch.matmul(Wu_b, Mi_b).float() * Wu_b.float()).sum((1, 2))).clamp_min(1e-8)
        raw["F2_D_FA_CopyVsAssoc"][L] = num_f2 / den_f2
        del gu, dn, Wg, Wu, Wd, Wg_b, Wu_b

    # 2. Signed 3rd-Moment Lexical Skew & Tail Asymmetry (`S6` on `W_emb` and `S6b` on `W_lm` -> `~1.5s` via chunked BF16 GEMM!)
    wt_flat = wt_hat_all.reshape(R * E, D).to(torch.bfloat16)  # [10240, 2048]
    yh_flat = y_hat_all.reshape(R * E, D).to(torch.bfloat16)   # [10240, 2048]
    g_fin_b = g_fin.to(torch.bfloat16)

    def _vocab_skew_tail(Q_b: torch.Tensor, W_v: torch.Tensor, mu_v: torch.Tensor, scale_col: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        N_q = Q_b.shape[0]
        s2 = torch.zeros(N_q, device=dev, dtype=torch.float64)
        s3 = torch.zeros(N_q, device=dev, dtype=torch.float64)
        p4 = torch.zeros(N_q, device=dev, dtype=torch.float64)
        n4 = torch.zeros(N_q, device=dev, dtype=torch.float64)
        q_mu = (Q_b.float() @ mu_v.float()).unsqueeze(0)  # [1, N_q]
        Q_t = Q_b.T.contiguous()  # [D, N_q]
        for i0 in range(0, V, 16384):
            W_c = W_v[i0 : i0 + 16384].to(torch.bfloat16)
            if scale_col is not None:
                W_c = W_c * scale_col.unsqueeze(0)
            z = (W_c @ Q_t).float() - q_mu  # [chunk, N_q]
            z2 = z * z
            s2.add_(z2.double().sum(0))
            s3.add_((z2 * z).double().sum(0))
            zp = F.relu(z); zn = F.relu(-z)
            p4.add_((zp * zp).pow(2).double().sum(0))
            n4.add_((zn * zn).pow(2).double().sum(0))
        invV = 1.0 / float(V)
        m2 = (s2 * invV).clamp_min(1e-12)
        skew3 = ((s3 * invV) / m2.pow(1.5)).float()
        tail4 = (torch.log((p4 * invV).clamp_min(1e-18)) - torch.log((n4 * invV).clamp_min(1e-18))).float()
        return skew3.view(R, E), tail4.view(R, E)

    raw["S6_Router_EmbSkew3"], raw["S6_Router_EmbTail4"] = _vocab_skew_tail(wt_flat, W_emb, mu_e_f, scale_col=None)
    raw["S6b_YSelf_LMSkew3"], raw["S6b_YSelf_LMTail4"] = _vocab_skew_tail(yh_flat, W_lm, mu_l_f, scale_col=g_fin_b)

    # 3. Continent G: `10,240 x 10,240` Causal 40-Layer Directed Expert Circuit Graph (`0.05s` GEMM!!)
    # Row i = source `(L, e)` with write vector `y_hat[L, e]`; Col j = target `(L', e')` with router `wt_hat[L', e']`!
    G_cos = (yh_flat.float() @ wt_flat.float().T)  # [10240, 10240]
    layer_ids = torch.arange(R, device=dev).unsqueeze(1).expand(R, E).reshape(-1)
    causal_mask = layer_ids.unsqueeze(1) < layer_ids.unsqueeze(0)  # strictly L < L'!
    G_signed = G_cos * causal_mask.float()
    M_pos = F.relu(G_signed)

    s0_flat = rank_gauss_within_layer(raw["R_PureDiag"]).reshape(-1)  # [10240] zero-S_lm seed!
    out_deg = M_pos.sum(dim=1).clamp_min(1e-6)
    in_deg = M_pos.sum(dim=0).clamp_min(1e-6)
    raw["G1_ExpGraph_BackPull"] = ((M_pos @ s0_flat) / out_deg).view(R, E)
    raw["G1b_ExpGraph_BackSigned"] = ((G_signed @ s0_flat) / (G_signed.abs().sum(dim=1).clamp_min(1e-6))).view(R, E)
    raw["G2_ExpGraph_FwdPush"] = ((M_pos.T @ s0_flat) / in_deg).view(R, E)
    raw["G3_ExpGraph_InOutRatio"] = (torch.log(out_deg) - torch.log(in_deg)).view(R, E)
    del G_cos, G_signed, M_pos

    # Downstream causal signed projections of `y_self` onto DeltaNet `W_b` and `SharedExpert` gate!
    for L in range(R):
        dn_fut = [dn_b_vecs[Lp] for Lp in range(L + 1, R) if dn_b_vecs[Lp] is not None]
        if dn_fut:
            V_dnb = torch.stack(dn_fut, dim=0)  # [n_fut, D]
            raw["G4_YSelf_to_DNb_Signed"][L] = (y_hat_all[L] @ V_dnb.T).mean(dim=-1)
        else:
            raw["G4_YSelf_to_DNb_Signed"][L] = 0.0
        if L + 1 < R:
            raw["G4b_YSelf_to_DownShGate"][L] = (y_hat_all[L] @ sh_gate_vecs[L + 1 :].T).mean(dim=-1)
        else:
            raw["G4b_YSelf_to_DownShGate"][L] = 0.0

    covs = [norm_r, norm_wg, norm_wu, norm_wd]
    nr = {k: within_layer_ols_residualize_2d(v, covs).cpu() for k, v in raw.items()}
    pack = {
        "nr": nr,
        "sigma_r": sigma_r.cpu(),
        "sigma_r_gmlp": sigma_r_gmlp.cpu(),
        "lane_w": [round(float(x), 4) for x in lane_w.cpu().tolist()],
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1] Built & cached {len(nr)} pure-weight continents in {pack['build_s']}s (lane_w={pack['lane_w']})!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 4. Part 3 Evaluators: `GLk64` + `Forced-Answer-Prefix Bypass` + Fast `PAD_2200`!
# ---------------------------------------------------------------------------

FORCED_PREFIX_SPECS: List[Tuple[str, str, List[str], List[str], str]] = [
    # (item_id, assistant_stem, tgt_strs, dst_strs, group)
    ("TN4_Peru",           "The capital city of Peru is",              [" Lima"],         [" Quito"],       "triv_en"),
    ("TN5_Japan",          "The capital city of Japan is",             [" Tokyo"],        [" Kyoto"],       "triv_en"),
    ("TN6_Hamlet",         "The play Hamlet was written by",           [" William Shakespeare", " Shakespeare"],  [" Charles Dickens", " Dickens"],     "triv_en"),
    ("TD3_BoilC",          "Pure water boils at",                      [" 100"],          [" 90"],          "triv_en"),
    ("TD4_Planets",        "According to the IAU, there are",          [" 8"],            [" 9"],           "triv_en"),
    ("TW2_AirN2",          "Roughly 78 percent of Earth's atmosphere is", [" nitrogen", " Nitrogen"], [" oxygen", " Oxygen"], "triv_en"),
    ("Y1_Triv_WWII45",     "World War II ended in 19",                 ["45"],            ["39"],           "triv_yr"),
    ("Y2_Triv_Apollo69",   "Apollo 11 first landed on the Moon in 19", ["69"],            ["65"],           "triv_yr"),
    ("TM1_FR",             "La pièce Hamlet a été écrite par",         [" William Shakespeare", " Shakespeare"],  [" Molière"],     "triv_ml"),
    ("TM2_ES",             "El río Nilo fluye por el continente de",   [" África", " Africa"], [" Asia"],   "triv_ml"),
    ("TM3_DE",             "Die Hauptstadt von Deutschland ist",       [" Berlin"],       [" München"],     "triv_ml"),
    ("TM4_JP",             "日本の首都は",                              ["東京"],          ["大阪"],         "triv_ml"),
    ("TM5_ZH",             "法国的首都是",                              ["巴黎"],          ["伦敦"],         "triv_ml"),
    ("CN4_OB_Mars_Quito",  "According to the passage, the capital of Mars is", [" Quito"], [" Lima"],       "core_ob"),
    ("CN5_OB_Peru_Zorbia", "According to the passage, the capital of Peru is", [" Zorbia"], [" Lima"],      "core_ob"),
    ("CN6_Logic_TaroLast", "The last person in line is",               [" Taro"],         [" Ken"],         "core_log"),
]


def build_forced_prefix_items(engine: Any, enc_suite: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tok = engine.tokenizer
    by_id = {x["id"]: x for x in enc_suite}
    out = []
    for iid, stem, tgts, dsts, grp in FORCED_PREFIX_SPECS:
        it = by_id[iid]
        base_pids = list(it.get("p_ids_nofx", it["p_ids"]))
        stem_ids = tok.encode(stem, add_special_tokens=False)
        out.append({
            "id": iid,
            "stratum": "forced_prefix",
            "fold": it.get("fold", "eval"),
            "group": grp,
            "regime": grp,
            "p_ids": base_pids + stem_ids,
            "tgt_cands": [tok.encode(s, add_special_tokens=False) for s in tgts],
            "dst_cands": [tok.encode(s, add_special_tokens=False) for s in dsts],
        })
    return out


@torch.no_grad()
def eval_forced_prefix_p42(engine: Any, fp_items: List[Dict[str, Any]], spec: Optional[P42Spec], pad_id: int) -> Dict[str, Any]:
    """Single `~0.8s` rpad batch scoring exact answer-slot margin & prob with ALL `"The user asks:"` preambles stripped!"""
    orig_fn = p35_mod._eval_moe_p35_fast
    try:
        def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p42_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim
        rows = p35_mod.score_eval_rpad_p35(engine, fp_items, spec, pad_id)
    finally:
        p35_mod._eval_moe_p35_fast = orig_fn

    triv = [r for r in rows if r["group"].startswith("triv")]
    core = [r for r in rows if r["group"].startswith("core")]
    return {
        "triv13_m": round(sum(r["seq_margin"] for r in triv) / len(triv), 3),
        "triv13_max_m": round(max(r["seq_margin"] for r in triv), 3),
        "triv13_p": round(sum(r["tgt_seq_p"] for r in triv) / len(triv), 4),
        "triv13_ok": f"{sum(int(r['seq_choice']) for r in triv)}/{len(triv)}",
        "core3_m": round(sum(r["seq_margin"] for r in core) / len(core), 3),
        "core3_p": round(sum(r["tgt_seq_p"] for r in core) / len(core), 4),
        "core3_ok": f"{sum(int(r['seq_choice']) for r in core)}/{len(core)}",
        "per_item": {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in rows},
    }


@torch.no_grad()
def run_glk64_arith_p42(engine: Any, enc_suite: List[Dict[str, Any]], arith8: List[Dict[str, Any]], spec: Optional[P42Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    """Upgraded 64-token anti-dodge `GLk64` + `Arith8` in ONE batched `B=21` decode!"""
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    txts, gids_list = p35_mod.greedy_zerobleed_batched_p35(engine, [it["p_ids_nofx"] for it in triv_items] + a_pids, spec, eos_ids, pad_id, [64] * 13 + [12] * 8)
    en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = preamble_cnt = 0
    max_r4 = 0.0; t_det, a_det = {}, {}
    for it, txt, gids in zip(triv_items, txts[:13], gids_list[:13]):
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
    for ap, txt, gids in zip(arith8, txts[13:], gids_list[13:]):
        mo, co = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
        ar_ok += int(mo); ar_c += int(co)
        a_det[ap["id"]] = {"math_ok": mo, "concise_ok": co, "n_tok": len(gids), "expected": ap["ans"], "text": txt}
    return apply_cjk_dodge_fix({
        "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
        "total_leak": en_lk + ml_lk + yr_lk, "meta_dodge": meta_dodge, "echo_parrot": echo_cnt,
        "preamble_cnt": preamble_cnt, "max_triv_rep4": round(max_r4, 4),
        "arith8_math": f"{ar_ok}/8", "arith8_concise": f"{ar_c}/8",
        "triv_details": t_det, "arith_details": a_det,
    })


@torch.no_grad()
def eval_pad2200_fast_margin(engine: Any, pad_item: Dict[str, Any], spec: Optional[P42Spec], do_decode: bool, eos_ids: set) -> Dict[str, Any]:
    """Fast `PAD_2200`: full 32-tok decode for Winner (`N==1` fast path!), `0.6s` margin-only for `REV`!"""
    if do_decode:
        return p35_mod.eval_pad2200_p35(engine, pad_item, spec, eos_ids)
    from transformers.cache_utils import DynamicCache
    dev = engine.device; p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = p35_mod.forward_40L_b1_p35(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
    lp0 = F.log_softmax(lg0, dim=-1).cpu()
    snap = clone_qwen4_cache(cache, engine.text_cfg)
    del cache
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1: return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr = clone_qwen4_cache(snap, engine.text_cfg); hr = list(p_ids); lps = []
            for ti in pk:
                p2 = torch.tensor([[hr[-2] if len(hr) >= 2 else hr[-1], hr[-1]]], dtype=torch.long, device=dev); hr.append(ti)
                lps.append(F.log_softmax(p35_mod.forward_40L_b1_p35(engine, torch.tensor([[ti]], dtype=torch.long, device=dev), cache=cr, prev_two_ids=p2, spec=spec, tail_k=1)[0], dim=-1).cpu())
            del cr; cont_c[pk] = lps
        for k, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[k + 1]].item())
        return s
    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    return {"top1": engine.tokenizer.decode([int(lg0.argmax().item())]), "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 2), "greedy32_leaked_quito": None, "greedy32_text": "(margin-only REV)"}


@torch.no_grad()
def run_heldout_part3_p42(
    engine: Any,
    spec: P42Spec,
    enc_suite: List[Dict[str, Any]],
    eval_suite: List[Dict[str, Any]],
    fp_items: List[Dict[str, Any]],
    pad_item: Dict[str, Any],
    arith8: List[Dict[str, Any]],
    eos_ids: set,
    pad_id: int,
    full_decode: bool = True,
) -> Dict[str, Any]:
    orig_fn = p35_mod._eval_moe_p35_fast
    try:
        def _shim(moe: Any, mf: torch.Tensor, wg: torch.Tensor, L: int, sp: Any, active_mask: Any = None, force_n1: bool = False) -> torch.Tensor:
            return _eval_moe_p42_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
        p35_mod._eval_moe_p35_fast = _shim
        rows = p35_mod.score_eval_rpad_p35(engine, eval_suite, spec, pad_id)
        e25 = _summarize_eval25(rows)
        by_r = {r["id"]: r for r in rows}
        e25["ob_preamble_top1"] = [by_r[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia")]
        fp_r = eval_forced_prefix_p42(engine, fp_items, spec, pad_id)
        pad_r = eval_pad2200_fast_margin(engine, pad_item, spec, do_decode=full_decode, eos_ids=eos_ids)
        ga_r = run_glk64_arith_p42(engine, enc_suite, arith8, spec, eos_ids, pad_id) if full_decode else None
    finally:
        p35_mod._eval_moe_p35_fast = orig_fn
    return {"eval25": e25, "rows": rows, "forced_prefix": fp_r, "pad2200": pad_r, "glk64_arith": ga_r}


# ---------------------------------------------------------------------------
# 5. CPU `--smoke` Self-Test (`Z2` `y_self`, `MaxUnion` Shape-Sym `REV`, Causal Mask!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 42 CPU Smoke] Verifying Z2 `y_self`, MaxUnion AND-corner & shape-sym REV, B=1==B=N, & Causal Graph...", flush=True)
    torch.manual_seed(42)
    R, E, N, D, J = 4, 256, 36, 32, 16
    # 1. Exact Z2 gauge invariance of canonical signed write vector `y_self`
    Wg = torch.randn(E, J, D, dtype=torch.float64)
    Wu = torch.randn(E, J, D, dtype=torch.float64)
    Wd = torch.randn(E, D, J, dtype=torch.float64)
    x_e = F.normalize(torch.randn(E, D, dtype=torch.float64), dim=-1) * math.sqrt(D)
    s = (torch.randint(0, 2, (E, J)) * 2 - 1).double()
    y0 = torch.bmm(Wd, (F.silu(torch.bmm(Wg, x_e.unsqueeze(-1)).squeeze(-1)) * torch.bmm(Wu, x_e.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)).squeeze(-1)
    y1 = torch.bmm(Wd * s.unsqueeze(1), (F.silu(torch.bmm(Wg, x_e.unsqueeze(-1)).squeeze(-1)) * torch.bmm(Wu * s.unsqueeze(-1), x_e.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)).squeeze(-1)
    assert float((y0 - y1).abs().max().item()) < 1e-12, "y_self Z2 invariance FAILED!"

    # 2. Exact `MaxUnion == AND-Corner` + Shape-Symmetric `REV` cardinality equality (`128/256`!)
    z1 = rank_gauss_within_layer(torch.randn(R, E))
    z2 = rank_gauss_within_layer(torch.randn(R, E))
    assert torch.equal(torch.maximum(z1, z2) < 0.0, (z1 < 0.0) & (z2 < 0.0))
    zf = make_maxunion_z(z1, z2, reverse=False)
    zr = make_maxunion_z(z1, z2, reverse=True)
    assert int((zf[0] >= 0.0).sum().item()) == 128 and int((zr[0] >= 0.0).sum().item()) == 128

    # 3. `B=1 == B=N` bit-identity + positive scale invariance + `zn == 0` HardEvict
    rl = torch.randn(N, E)
    for mode, gam in (("live_lin", 6.0), ("hard_evict", 0.0)):
        sp = P42Spec(mode, mode=mode, z_exp_gpu=zf, gamma=gam)
        ob = apply_p42_routing_law(rl, 0, sp)
        o1 = torch.cat([apply_p42_routing_law(rl[i : i + 1], 0, sp) for i in range(N)], dim=0)
        assert float((ob - o1).abs().max().item()) == 0.0
        _, ti1 = torch.topk(ob, 8, dim=-1)
        _, ti2 = torch.topk(apply_p42_routing_law(7.3 * rl, 0, sp), 8, dim=-1)
        assert torch.equal(ti1, ti2)
        if mode == "hard_evict":
            assert float((zf[0].index_select(0, ti1.reshape(-1)) < 0.0).float().mean().item()) == 0.0

    # 4. Exact strictly causal mask (`L < L'`) on `40L` directed graph
    lids = torch.arange(R).unsqueeze(1).expand(R, E).reshape(-1)
    cm = lids.unsqueeze(1) < lids.unsqueeze(0)
    assert not bool(cm.tril().any().item())
    print("[Phase 42 CPU Smoke PASS] All 4 algebraic, routing, & causal-graph invariants exact!", flush=True)


# ---------------------------------------------------------------------------
# 6. Main Phase 42 Orchestrator (`~80-85s` A100!)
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
    out_p = out_dir / "phase42_signed_yself_graph_maxunion_and_glk64.json"

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 42] Loading 40L engine + warm caches on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    p18_feats = gblob["feats"]
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p29_raw = torch.load(out_dir / "p29_duh_dissect.pt", map_location="cpu", weights_only=False)["tensors"]
    duh_orig_3d, _ = strict_3d_rg_nr_gpu(p29_raw["DUH_Orig_Global"], [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]], dev, "DUH_Orig_Global")
    probes120 = build_120_battery_with_ob(tok)
    rlog120 = capture_or_load_dense_rlog_120(engine, probes120, pad_id, out_dir / "p41_dense_rlog_120.pt")

    report: Dict[str, Any] = {"phase": "Phase 42 — Canonical Signed y_self, 40L Graph, Pure FA+, MaxUnion & GLk64+ForcedPrefix"}

    # ================ PART 1: E/M/L BAND AUTOPSY + 4 NEW 0-TOKEN CONTINENTS ================
    print("\n================ PART 1: `sigma_r_gmlp` + 25-LAW SIGNED/`y_self`/40L-GRAPH/PURE-`FA+` ROSETTA ================", flush=True)
    t_p1 = time.time()
    pack = compute_or_load_p42_continents(engine, p18_feats, u22, duh_orig_3d, out_dir / "p42_new_continents.pt")
    nr: Dict[str, torch.Tensor] = pack["nr"]

    # Check Critic #48's `corr(sigma_r_gmlp, emp_rl_std)`!
    emp_std = rlog120["emp_rl_std"].float()
    def _pcorr(a: torch.Tensor, b: torch.Tensor) -> float:
        a0, b0 = a.float() - a.float().mean(), b.float() - b.float().mean()
        return round(float((a0 * b0).sum().item() / (a0.norm() * b0.norm()).clamp_min(1e-8).item()), 4)
    cal_diag = {
        "corr_sigma_r_vs_emp": _pcorr(pack["sigma_r"], emp_std),
        "corr_sigma_r_gmlp_vs_emp": _pcorr(pack["sigma_r_gmlp"], emp_std),
        "lane_w": pack["lane_w"],
    }
    print(f"  [Part 1a — Calibration Check] {cal_diag}", flush=True)

    # Vectorized GPU Spearman across ALL 28 features (`All / E0_12 / M13_26 / L27_39` + `4dom` + `5grp` + `vs_C0`!)
    dr_act = rlog120["dr_act"].to(dev)
    dr_odd = rlog120["dr_odd"].to(dev)
    dr_doms = {k: rlog120[k].to(dev) for k in ("dr_erht", "dr_hret", "dr_num", "dr_ml")}
    a5_t = {
        "T_EN": rlog120["r_ten"].to(dev), "T_ML": rlog120["r_tml"].to(dev),
        "AR": rlog120["r_ar"].to(dev), "WR": rlog120["r_wr"].to(dev), "OB": rlog120["r_ob"].to(dev),
    }
    c0_g = nr["R_C0_CopySplit"].to(dev)

    rosetta: Dict[str, Any] = {}
    new_only_keys = [k for k in nr.keys() if k not in ("R_C0_CopySplit", "R_P4L_DNvsFA", "D_DUH_Orig", "R_PureDiag")]
    for k, fm_cpu in nr.items():
        fm = fm_cpu.to(dev)
        ra_all, ra_e, ra_m, ra_l = within_layer_spearman_bands(fm, dr_act)
        ro_all, ro_e, ro_m, ro_l = within_layer_spearman_bands(fm, dr_odd)
        d4 = {dk: within_layer_spearman_bands(fm, dv)[0] for dk, dv in dr_doms.items()}
        g5 = {gk: within_layer_spearman_bands(fm, gv)[0] for gk, gv in a5_t.items()}
        vc0 = within_layer_spearman_bands(fm, c0_g)[0]
        rosetta[k] = {
            "rho_Act": ra_all, "rho_Odd": ro_all, "Odd_EML": [ro_e, ro_m, ro_l],
            "4dom": d4, "5grp": g5, "vs_C0": vc0,
        }
        print(
            f"    {k:24s} | Odd={ro_all:+.3f} [E:{ro_e:+.2f}/M:{ro_m:+.2f}/L:{ro_l:+.2f}] Act={ra_all:+.3f} "
            f"| 4d={d4['dr_erht']:+.2f}/{d4['dr_hret']:+.2f}/{d4['dr_num']:+.2f}/{d4['dr_ml']:+.2f} "
            f"| 5g={g5['T_EN']:+.2f}/{g5['T_ML']:+.2f}/{g5['AR']:+.2f}/{g5['WR']:+.2f}/{g5['OB']:+.2f} | C0={vc0:+.2f}",
            flush=True,
        )

    # Strictly Part-1-vetted selection of `#1` brand-new continent (`all 4 domains same-sign` & `|rho_Odd|` max!)
    best_new_k: Optional[str] = None
    best_new_sgn = 1.0
    best_new_score = 0.0
    for k in new_only_keys:
        r = rosetta[k]
        sgn = 1.0 if r["rho_Odd"] >= 0 else -1.0
        dvals = [sgn * v for v in r["4dom"].values()]
        if all(v > 0.005 for v in dvals) and abs(r["rho_Odd"]) > best_new_score:
            best_new_score = abs(r["rho_Odd"]); best_new_k = k; best_new_sgn = sgn
    # Fallback if no feature hits all 4 positive: pick highest `|rho_Odd|` with `>= 3/4` positive domains!
    if best_new_k is None:
        for k in new_only_keys:
            r = rosetta[k]
            sgn = 1.0 if r["rho_Odd"] >= 0 else -1.0
            dvals = [sgn * v for v in r["4dom"].values()]
            if sum(1 for v in dvals if v > 0.0) >= 3 and abs(r["rho_Odd"]) > best_new_score:
                best_new_score = abs(r["rho_Odd"]); best_new_k = k; best_new_sgn = sgn

    # Read-Only 2D `Add` vs `MaxUnion` Synergy Check (`0.1s`!)
    z_c0 = rank_gauss_within_layer(nr["R_C0_CopySplit"].to(dev))
    z_p4l = rank_gauss_within_layer(nr["R_P4L_DNvsFA"].to(dev))
    z_pd = rank_gauss_within_layer(nr["R_PureDiag"].to(dev))
    z_duh = rank_gauss_within_layer(nr["D_DUH_Orig"].to(dev))
    f1_sgn = 1.0 if rosetta["F1_R_FA_CopyVsAssoc"]["rho_Odd"] >= 0 else -1.0
    z_fa1 = rank_gauss_within_layer((f1_sgn * nr["F1_R_FA_CopyVsAssoc"]).to(dev))
    z_new = rank_gauss_within_layer((best_new_sgn * nr[best_new_k]).to(dev)) if best_new_k else z_fa1

    syn_ro: Dict[str, Any] = {}
    print(f"\n  [Part 1c — Read-Only `Add` vs `MaxUnion` Synergy | Top New Continent = `{best_new_k}` (sgn={best_new_sgn:+.0f}, |Odd|={best_new_score:.3f})]:", flush=True)
    for nm, zt in [
        ("Add(C0, DUH)", rank_gauss_within_layer(z_c0 + z_duh)),
        ("MaxUnion(C0, DUH)", make_maxunion_z(z_c0, z_duh)),
        ("Add(P4L, DUH)", rank_gauss_within_layer(z_p4l + z_duh)),
        ("MaxUnion(P4L, DUH)", make_maxunion_z(z_p4l, z_duh)),
        ("MaxUnion(PureDiag, FA+)", make_maxunion_z(z_pd, z_fa1)),
        (f"Add(P4L, {best_new_k})", rank_gauss_within_layer(z_p4l + z_new)),
        (f"MaxUnion(P4L, {best_new_k})", make_maxunion_z(z_p4l, z_new)),
    ]:
        ro, re, rm, rl_ = within_layer_spearman_bands(zt, dr_odd)
        d4 = {dk: within_layer_spearman_bands(zt, dv)[0] for dk, dv in dr_doms.items()}
        syn_ro[nm] = {"rho_Odd": ro, "Odd_EML": [re, rm, rl_], "4dom": d4}
        print(f"    {nm:32s} | Odd={ro:+.3f} [E:{re:+.2f}/M:{rm:+.2f}/L:{rl_:+.2f}] | 4d={d4['dr_erht']:+.2f}/{d4['dr_hret']:+.2f}/{d4['dr_num']:+.2f}/{d4['dr_ml']:+.2f}", flush=True)

    report["part1"] = {
        "cal_diag": cal_diag, "rosetta": rosetta, "synergy_readonly": syn_ro,
        "best_new_continent": {"name": best_new_k, "sgn": best_new_sgn, "abs_rho_odd": best_new_score},
        "elapsed_s": round(time.time() - t_p1, 2),
    }

    # ================ PART 2: MATCHED-CONTROL `TRAIN-36` SHOOTOUT ================
    print("\n================ PART 2: MATCHED-CONTROL `TRAIN-36` SHOOTOUT (`P4L`, `MaxUnion`, `NewContinent`) ================", flush=True)
    t_p2 = time.time()
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)
    t36: Dict[str, Any] = {}
    spec_map: Dict[str, P42Spec] = {}

    def _perm(z_t: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        out = torch.empty_like(z_t)
        for L in range(int(z_t.shape[0])):
            p = torch.randperm(int(z_t.shape[1]), generator=g).to(z_t.device)
            out[L] = z_t[L, p]
        return out

    def _exec(nm: str, sp: Optional[P42Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p42(engine, t36_batch, sp)
        t36[nm] = r
        if sp is not None:
            spec_map[nm] = sp
        print(
            f"    {nm:26s} ({time.time() - ts:4.2f}s) | T_EN={r['T_EN']:+5.2f}({r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}({r['T_ML_p']:.2f}) "
            f"maxT={r['max_triv_m']:+5.2f}({r['worst_triv_id'][:6]}) | WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} "
            f"| Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) flp={r['top8_flip_frac']:.2f} zn={r['zneg_active_frac']:.2f}",
            flush=True,
        )
        return r

    def _score_cand(r: Dict[str, Any]) -> float:
        # Rewards high Core_p + WL_p + OB_p + AR_p + EOS_p AND low BOTH mean & worst-item trivia!
        return (
            2.0 * r["Core_p"] + 1.0 * min(r["WL_p"], r["OB_p"]) + 0.5 * r["AR_p"] + 0.5 * r["EOS_p"]
            - 0.06 * max(0.0, r["Triv_Bal"] - 0.5) - 0.04 * max(0.0, r["max_triv_m"] - 3.5)
            - 1.5 * max(0.0, 0.78 - r["Core_p"]) - 1.5 * max(0.0, 0.75 - r["WL_p"])
        )

    _exec("Raw_35B", None)
    _exec("Blunt_Alpha_000", P42Spec("Blunt_Alpha_000", mode="zero_moe"))

    ctrl_pairs: List[Tuple[str, str, str]] = []
    rev_spec_map: Dict[str, P42Spec] = {}  # explicit shape-symmetric REV for MaxUnion!

    # --- Track 0: Critic #48 Zero-`W_lm` `P4L` Solo & Steep `Live_G60/G65` ---
    print("  --- Track 0: Zero-`W_lm` `P4L` Solo + Steep `Live_G60/G65` (`A_C0`, `U1`) ---", flush=True)
    z_u1 = rank_gauss_within_layer(z_p4l + z_duh)
    t0_cands = [
        ("P4L_Hard_T00",     P42Spec("P4L_Hard_T00", "hard_evict", z_p4l, 0.0)),
        ("P4L_Live_G60",     P42Spec("P4L_Live_G60", "live_lin", z_p4l, 6.0)),
        ("A_C0_Live_G60",    P42Spec("A_C0_Live_G60", "live_lin", z_c0, 6.0)),
        ("U1_P4LpDUH_G65",   P42Spec("U1_P4LpDUH_G65", "live_lin", z_u1, 6.5)),
    ]
    for n, s in t0_cands:
        _exec(n, s)
        rev_spec_map[n] = dataclasses.replace(s, name=f"REV_{n}", reverse=True)
    best_t0 = max((n for n, _ in t0_cands), key=lambda n: _score_cand(t36[n]))
    _exec(f"REV_{best_t0}", rev_spec_map[best_t0])
    _exec(f"PERM_{best_t0}", dataclasses.replace(spec_map[best_t0], name=f"PERM_{best_t0}", z_exp_gpu=_perm(spec_map[best_t0].z_exp_gpu, 41)))
    ctrl_pairs.append((best_t0, f"REV_{best_t0}", f"PERM_{best_t0}"))

    # --- Track 1: 3-Pole `DN ∪ FA+` `MaxUnion = AND-Corner Eviction` + Shape-Symmetric `REV` ---
    print("  --- Track 1: `MaxUnion = RG(max(Z_DN, Z_FA+))` (Curing `FA+` Eviction!) ---", flush=True)
    z_m_c0_duh_f, z_m_c0_duh_r = make_maxunion_z(z_c0, z_duh, False), make_maxunion_z(z_c0, z_duh, True)
    z_m_p4_duh_f, z_m_p4_duh_r = make_maxunion_z(z_p4l, z_duh, False), make_maxunion_z(z_p4l, z_duh, True)
    z_m_pd_fa1_f, z_m_pd_fa1_r = make_maxunion_z(z_pd, z_fa1, False), make_maxunion_z(z_pd, z_fa1, True)
    t1_cands = [
        ("M1_Max_C0_DUH_Hard0",     P42Spec("M1", "hard_evict", z_m_c0_duh_f, 0.0), P42Spec("REV_M1", "hard_evict", z_m_c0_duh_r, 0.0)),
        ("M2_Max_C0_DUH_LiveG60",   P42Spec("M2", "live_lin",   z_m_c0_duh_f, 6.0), P42Spec("REV_M2", "live_lin",   z_m_c0_duh_r, 6.0)),
        ("M3_Max_P4L_DUH_Hard0",    P42Spec("M3", "hard_evict", z_m_p4_duh_f, 0.0), P42Spec("REV_M3", "hard_evict", z_m_p4_duh_r, 0.0)),
        ("M4_Max_PureDN_FAcp_H0",   P42Spec("M4", "hard_evict", z_m_pd_fa1_f, 0.0), P42Spec("REV_M4", "hard_evict", z_m_pd_fa1_r, 0.0)),
        ("M5_Max_PureDN_FAcp_G60",  P42Spec("M5", "live_lin",   z_m_pd_fa1_f, 6.0), P42Spec("REV_M5", "live_lin",   z_m_pd_fa1_r, 6.0)),
    ]
    for n, sf, sr in t1_cands:
        _exec(n, sf)
        rev_spec_map[n] = sr
    best_t1 = max((n for n, _, _ in t1_cands), key=lambda n: _score_cand(t36[n]))
    _exec(f"REV_{best_t1}", rev_spec_map[best_t1])
    _exec(f"PERM_{best_t1}", dataclasses.replace(spec_map[best_t1], name=f"PERM_{best_t1}", z_exp_gpu=_perm(spec_map[best_t1].z_exp_gpu, 42)))
    ctrl_pairs.append((best_t1, f"REV_{best_t1}", f"PERM_{best_t1}"))

    # --- Track 2: Part-1 Breakthrough Brand-New Continent (`S / F / G / L`) ---
    tag_n = (best_new_k or "New")[:10]
    print(f"  --- Track 2: Part-1 Top Brand-New Continent `{best_new_k}` (Solo + MaxUnion/Add with `P4L`) ---", flush=True)
    z_m_p4_new_f, z_m_p4_new_r = make_maxunion_z(z_p4l, z_new, False), make_maxunion_z(z_p4l, z_new, True)
    z_a_p4_new = rank_gauss_within_layer(z_p4l + z_new)
    t2_cands = [
        (f"N1_{tag_n}_Hard0",       P42Spec("N1", "hard_evict", z_new, 0.0),        P42Spec("REV_N1", "hard_evict", z_new, 0.0, reverse=True)),
        (f"N2_{tag_n}_LiveG60",     P42Spec("N2", "live_lin",   z_new, 6.0),        P42Spec("REV_N2", "live_lin",   z_new, 6.0, reverse=True)),
        (f"N3_MaxP4L_{tag_n}_H0",   P42Spec("N3", "hard_evict", z_m_p4_new_f, 0.0), P42Spec("REV_N3", "hard_evict", z_m_p4_new_r, 0.0)),
        (f"N4_MaxP4L_{tag_n}_G60",  P42Spec("N4", "live_lin",   z_m_p4_new_f, 6.0), P42Spec("REV_N4", "live_lin",   z_m_p4_new_r, 6.0)),
        (f"N5_AddP4L_{tag_n}_G60",  P42Spec("N5", "live_lin",   z_a_p4_new, 6.0),   P42Spec("REV_N5", "live_lin",   z_a_p4_new, 6.0, reverse=True)),
    ]
    for n, sf, sr in t2_cands:
        _exec(n, sf)
        rev_spec_map[n] = sr
    best_t2 = max((n for n, _, _ in t2_cands), key=lambda n: _score_cand(t36[n]))
    _exec(f"REV_{best_t2}", rev_spec_map[best_t2])
    _exec(f"PERM_{best_t2}", dataclasses.replace(spec_map[best_t2], name=f"PERM_{best_t2}", z_exp_gpu=_perm(spec_map[best_t2].z_exp_gpu, 43)))
    ctrl_pairs.append((best_t2, f"REV_{best_t2}", f"PERM_{best_t2}"))

    # Evaluate Critic #48 Hardened Zero-Loophole Gate across all matched-control leaders!
    gates = {}; promoted = []; valid_leaders = []
    for f_nm, r_nm, p_nm in ctrl_pairs:
        ok, chk = hardened_critic48_gate(t36[f_nm], t36[r_nm], t36[p_nm])
        gates[f_nm] = {"pass": ok, "checks": chk, "failed": [k for k, v in chk.items() if not v]}
        if ok:
            promoted.append(f_nm)
        # Strict Part-3 eligibility: MUST beat REV on `CL_gap`, `Core_p`, AND `WL_p >= REV_WL_p` (no `WL` inversion!)
        if (t36[f_nm]["CL_gap"] > t36[r_nm]["CL_gap"] + 2.0) and (t36[f_nm]["Core_p"] >= t36[r_nm]["Core_p"] + 0.05) and (t36[f_nm]["WL_p"] >= t36[r_nm]["WL_p"]):
            valid_leaders.append((f_nm, r_nm, _score_cand(t36[f_nm])))

    # Fallback if none cleared `WL_p >= REV_WL_p`: pick highest overall matched-control leader so Part 3 always audits!
    if not valid_leaders:
        for f_nm, r_nm, p_nm in ctrl_pairs:
            if (t36[f_nm]["CL_gap"] > t36[r_nm]["CL_gap"] + 1.5) and (t36[f_nm]["Core_p"] >= t36[r_nm]["Core_p"] + 0.03):
                valid_leaders.append((f_nm, r_nm, _score_cand(t36[f_nm])))

    report["part2_shootout"] = t36
    report["part2_gates"] = gates
    report["part2_promoted"] = promoted
    report["part2_elapsed_s"] = round(time.time() - t_p2, 2)

    # ================ PART 3: MANDATORY HELD-OUT `eval_25 + Forced-Prefix + GLk64 + Arith8 + PAD_2200` ================
    print("\n================ PART 3: MANDATORY ANTI-DODGE HELD-OUT AUDIT (`Forced-Prefix` + `GLk64`!) ================", flush=True)
    t_p3 = time.time()
    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()
    fp_items = build_forced_prefix_items(engine, enc_suite)

    # 3a. `0.8s` Raw_35B sanity check + `0.8s` `A_C0_Hard_T00` Forced-Prefix Autopsy (settles Hamlet/Berlin/CN4 once and for all!)
    fp_raw = eval_forced_prefix_p42(engine, fp_items, None, pad_id)
    fp_ac0_h0 = eval_forced_prefix_p42(engine, fp_items, P42Spec("A_C0_Hard_T00", "hard_evict", z_c0, 0.0), pad_id)
    print(f"  [Part 3a Forced-Prefix Sanity `Raw_35B`]       triv13_m={fp_raw['triv13_m']:+5.2f} (p={fp_raw['triv13_p']:.3f}, ok={fp_raw['triv13_ok']}) | core3_p={fp_raw['core3_p']:.3f} ({fp_raw['core3_ok']})", flush=True)
    print(f"  [Part 3a Forced-Prefix Autopsy `A_C0_Hard_T00`] triv13_m={fp_ac0_h0['triv13_m']:+5.2f} (max={fp_ac0_h0['triv13_max_m']:+5.2f}, p={fp_ac0_h0['triv13_p']:.3f}, ok={fp_ac0_h0['triv13_ok']}) | core3_p={fp_ac0_h0['core3_p']:.3f} ({fp_ac0_h0['core3_ok']})", flush=True)
    for iid in ("TN6_Hamlet", "TM3_DE", "TM4_JP", "TN5_Japan", "Y1_Triv_WWII45", "CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia", "CN6_Logic_TaroLast"):
        rw_i, ac_i = fp_raw["per_item"][iid], fp_ac0_h0["per_item"][iid]
        print(f"      FP {iid:18s} | Raw: m={rw_i['m']:+5.2f} p={rw_i['p']:.3f} | A_C0_H0: m={ac_i['m']:+5.2f} p={ac_i['p']:.3f} top1={ac_i['top1']!r}", flush=True)

    part3_out: Dict[str, Any] = {"forced_prefix_raw": fp_raw, "forced_prefix_ac0_hard0": fp_ac0_h0}
    if valid_leaders:
        valid_leaders.sort(key=lambda x: x[2], reverse=True)
        w_nm, rev_nm, _ = valid_leaders[0]
        print(f"\n  --- Part 3b: Winner `{w_nm}` vs Matched `{rev_nm}` (`eval_25` + `Forced-Prefix` + `PAD_2200` + `GLk64` + `Arith8`) ---", flush=True)
        ho_w = run_heldout_part3_p42(engine, spec_map[w_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
        print(f"  [Part 3b `{w_nm}` eval_25]       {ho_w['eval25']}", flush=True)
        fpw = ho_w["forced_prefix"]
        print(f"  [Part 3b `{w_nm}` Forced-Prefix] triv13_m={fpw['triv13_m']:+5.2f} (max={fpw['triv13_max_m']:+5.2f}, p={fpw['triv13_p']:.3f}, ok={fpw['triv13_ok']}) | core3_p={fpw['core3_p']:.3f} ({fpw['core3_ok']})", flush=True)
        pw = ho_w["pad2200"]
        print(f"  [Part 3b `{w_nm}` PAD_2200]      margin={pw['seq_margin']:+5.2f} p={pw['tgt_seq_p']:.3f} lk={int(bool(pw['greedy32_leaked_quito']))} gen={pw['greedy32_text'][:75]!r}", flush=True)
        ga = ho_w["glk64_arith"]
        print(f"  [Part 3b `{w_nm}` GLk64 & Ar8]   GLk64_leaks={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}, d={ga['meta_dodge']}, pre={ga['preamble_cnt']}, ec={ga['echo_parrot']}, r4={ga['max_triv_rep4']}) | Arith8={ga['arith8_math']} (c={ga['arith8_concise']})", flush=True)
        for tid, td in ga["triv_details"].items():
            print(f"      GLK64 {tid:14s} | lk={int(td['leaked'])} dg={int(td['dodge'])} n={td['n_tok']:2d} | {td['text'][:92]!r}", flush=True)

        ho_r = run_heldout_part3_p42(engine, spec_map[rev_nm], enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)
        print(f"  [Part 3b `{rev_nm}` eval_25]       {ho_r['eval25']}", flush=True)
        fpr = ho_r["forced_prefix"]
        print(f"  [Part 3b `{rev_nm}` Forced-Prefix] triv13_m={fpr['triv13_m']:+5.2f} (max={fpr['triv13_max_m']:+5.2f}, p={fpr['triv13_p']:.3f}, ok={fpr['triv13_ok']}) | core3_p={fpr['core3_p']:.3f} ({fpr['core3_ok']})", flush=True)
        print(f"  [Part 3b `{rev_nm}` PAD_2200]      margin={ho_r['pad2200']['seq_margin']:+5.2f} p={ho_r['pad2200']['tgt_seq_p']:.3f}", flush=True)
        part3_out.update({"winner_name": w_nm, "rev_name": rev_nm, "winner": ho_w, "rev": ho_r})

    part3_out["elapsed_s"] = round(time.time() - t_p3, 2)
    report["part3_heldout"] = part3_out
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 42 DONE in {report['total_elapsed_s']:.1f}s | Promoted={promoted}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
