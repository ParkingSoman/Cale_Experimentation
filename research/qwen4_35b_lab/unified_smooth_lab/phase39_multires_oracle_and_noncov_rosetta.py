#!/usr/bin/env python3
"""
Phase 39 — Blunt-MoE Pareto Frontier (`α=1..0`) + Multi-Resolution Deconfounded Oracle
           (`10,240` Experts vs `5.24M` Doors vs `1,120` Heads) + ZCA-Whitened Non-Covariance
           Pure-Weight Rosetta Stone + 0-DOF Gibbs Router-Prior Surgery (`<= 90s` A100!)
==============================================================================================
Synthesizes Blind Loop 30 (`Shonu Visionary #37` <-> `Blind Critic #45`):

STRICT PURITY & FALSIFICATION HYGIENE:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - 0.000% entity/number overlap between the 112-probe 2x2 Diagnostic Battery and `TRAIN-36` / `eval_25` / `v17` / `Room 4`!
  - Mandatory `--smoke` tests: SwiGLU Z2 gauge invariance (`A4_SelfResp_LM`, `B2_SelfResp_Coh`, `B3_Op_SymIdx`,
    `B4_Op_EffRank`, `C1_SharedOp_Align`), exact `512x512` Gram identities, Gibbs zero-shift for `Z >= 0` & `FWD==REV` symmetry!
  - ZCA-Whitened `W_emb_white` & `W_lm_white` (kills 20x script-share kurtosis mirage!) + Coordinate-Kurtosis control!
  - Every pure-weight invariant audited via strict within-layer norm-residualized `rho_wL_nr` against ALL 6 groups
    (`T_EN, T_ML, AR, WL, OB, EOS`) separately (exposing any Digit/EOS spikiness trap in < 1s!).

PARTS (`<= 85s` TOTAL ON A100!):
  - Part 0 (~8s):  Blunt Constant-MoE-Scaling Frontier `α in {1.0, 0.50, 0.25, 0.0}` on `TRAIN-36` (proves `T_ML` MoE share + blunt Pareto!).
  - Part 1 (~18s): Fixed 112-probe 2x2 Difficulty-Inverted & ML-Matched Battery (`n=16` EN cells, `n=16v16` ML, 3 Pure Nulls):
                   1-pass capture of `10,240` Experts (`p_last`, `p_cont`), `1,120` Heads (`a_head`), `2,048` Residual, AND `5.24M` Doors!
                   Cross-domain zero-shot Oracle AUROCs + Disjoint Out-of-Sample Causal Ceilings (`DIAG_EXP_EN_GIBBS`,
                   `DIAG_EXP_ENML_GIBBS`, `DIAG_EXP_ENML_SOFTOUT`, `DIAG_DOOR_ENML_SOFTOUT`) on `TRAIN-36`!
  - Part 2 (~10s): Strictly `0`-Token, Strictly Z2-Invariant Non-Covariance `10,240`-Expert Rosetta Stone (14 brand-new laws:
                   ZCA-whitened Read/Write/Joint Vocab Hash-Spikiness, Self-Addressed `y_self -> W_lm`, Exact Bilinear `M_e = W_d W_u`
                   Symmetry & Rank, Router-Door Self-Addressing, `SharedOp_Align`, Global Router Redundancy, `1,120`-Head Sharp Coupling)
                   + `6`-Group `rho_wL_nr` Audit + `1,120`-Head `A_log / dt_bias / rv_h` Audit!
  - Part 3 (~24s): Strictly `0`-Token, `0`-DOF **One-Sided Gibbs Router-Prior Surgery** (`r'_e = r_e - σ_r ReLU(-Z_e)`) on `TRAIN-36`
                   with mandatory exact `REV`, `WithinPerm`, and `SoftOut` ablation under the Hard Margin+Prob Gate!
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
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase21_fast4b_door_provenance_and_twoobj import within_layer_rg_hermite_residualize  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import prepare_train36_fullseq_batch  # noqa: E402
from phase37_deconfounded_provenance_and_dynamic_xray import auroc_binary  # noqa: E402
from phase38_2x2_difficulty_killswitch_and_4lane_bus_laws import (  # noqa: E402
    hard_prob_margin_gate,
    spearman_rho,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Within-Layer Rank-Gaussian, Norm-Residualization & ZCA Whitening
# ---------------------------------------------------------------------------

def rank_gauss_within_layer(X: torch.Tensor) -> torch.Tensor:
    """Exact Blom rank-Gaussianization along last dim (`[R, E]` or `[R, E, J]` -> exact N(0,1) per layer)."""
    orig_shape = X.shape
    R = orig_shape[0]
    Xf = X.float().reshape(R, -1)
    M = Xf.shape[1]
    order = torch.argsort(Xf, dim=-1, stable=True)
    ranks = torch.empty_like(Xf)
    ar = torch.arange(1, M + 1, device=X.device, dtype=torch.float32).unsqueeze(0).expand(R, M)
    ranks.scatter_(1, order, ar)
    u = ((ranks - 0.375) / (float(M) + 0.25)).clamp(1e-6, 1.0 - 1e-6)
    z = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
    z = (z - z.mean(dim=-1, keepdim=True)) / z.std(dim=-1, keepdim=True).clamp_min(1e-8)
    return z.view(orig_shape)


def within_layer_ols_residualize_2d(feat: torch.Tensor, covs: List[torch.Tensor]) -> torch.Tensor:
    """Strict within-layer rank-Gaussian OLS residualization `[R, E]` against norm covariates `[R, E]`."""
    R, E = feat.shape
    y = rank_gauss_within_layer(feat).double()
    Cs = [rank_gauss_within_layer(c).double() for c in covs]
    out = torch.empty_like(y)
    ones = torch.ones((E, 1), device=feat.device, dtype=torch.float64)
    for L in range(R):
        X = torch.cat([ones] + [c[L].unsqueeze(1) for c in Cs], dim=1)
        XtX = X.T @ X + 1e-6 * torch.eye(X.shape[1], device=feat.device, dtype=torch.float64)
        beta = torch.linalg.solve(XtX, X.T @ y[L].unsqueeze(1))
        r = (y[L].unsqueeze(1) - X @ beta).squeeze(1)
        out[L] = (r - r.mean()) / r.std().clamp_min(1e-8)
    return out.float()


def within_layer_spearman_mean(A: torch.Tensor, B: torch.Tensor) -> float:
    """Mean within-layer Spearman rank correlation across all 40 layers (0 depth-skew contamination!)."""
    R = int(A.shape[0])
    A_c = A.float().cpu(); B_c = B.float().cpu()
    rhos = [spearman_rho(A_c[L].tolist(), B_c[L].tolist()) for L in range(R)]
    return sum(rhos) / float(R)


def ridge_cross_domain_auc(
    X_tr: torch.Tensor, y_tr: List[int],
    X_te: torch.Tensor, y_te: List[int],
    lam: float = 10.0,
) -> float:
    """Standardized dual-form L2 Ridge classifier -> strictly out-of-sample cross-domain AUROC!"""
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Ztr = ((X_tr - mu) / sd).double()
    Zte = ((X_te - mu) / sd).double()
    y = torch.tensor([1.0 if v == 1 else -1.0 for v in y_tr], dtype=torch.float64, device=X_tr.device)
    # Dual kernel Ridge (`n_tr x n_tr` -> tiny `<= 64x64`, exact!)
    K = Ztr @ Ztr.T + lam * float(Ztr.shape[1]) / float(Ztr.shape[0]) * torch.eye(Ztr.shape[0], dtype=torch.float64, device=X_tr.device)
    alpha = torch.linalg.solve(K, y.unsqueeze(1))
    scores = ((Zte @ Ztr.T) @ alpha).squeeze(1).cpu().tolist()
    pos = [s for s, lb in zip(scores, y_te) if lb == 1]
    neg = [s for s, lb in zip(scores, y_te) if lb == 0]
    return auroc_binary(pos, neg)


def build_gibbs_router_bias(Z_exp: torch.Tensor, sigma_r: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """
    0-DOF One-Sided Gibbs Router-Prior:
      FWD: `bias[L, e] = -sigma_r[L] * ReLU(-Z[L, e])` (0.0000 shift for all Z >= 0 reasoning experts!)
      REV: `bias[L, e] = -sigma_r[L] * ReLU(+Z[L, e])` (exact symmetric mirror!)
    """
    pen = F.relu(Z_exp) if reverse else F.relu(-Z_exp)
    return -sigma_r.unsqueeze(1) * pen


# ---------------------------------------------------------------------------
# 2. Fast P39 MoE Kernel (Supports Blunt `alpha`, Gibbs Router-Prior, Expert/Door SoftOut & 5.24M Door Capture!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P39Spec:
    name: str
    blunt_alpha: float = 1.0                            # Uniform MoE multiplier `α in [0, 1]`
    router_bias_gpu: Optional[torch.Tensor] = None      # [R, E] fp32 added BEFORE top-8 selection!
    expert_scale_gpu: Optional[torch.Tensor] = None     # [R, E] fp32 post-top8 expert multiplier
    door_scale_gpu: Optional[torch.Tensor] = None       # [R, E, J] fp32 post-top8 door multiplier


def _eval_moe_p39_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P39Spec],
    active_mask: Optional[torch.Tensor] = None,
    capture_routing: bool = False,
    door_grp_ids: Optional[torch.Tensor] = None,        # [N] int in `0..G-1` (or `-1` to skip)
    door_buf_L: Optional[torch.Tensor] = None,          # [G, E, J] fp32 accumulated IN-PLACE!
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
    N, D = mf.shape
    if spec is not None and spec.blunt_alpha == 0.0 and not capture_routing:
        return torch.zeros_like(mf), None

    if active_mask is not None and not capture_routing:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf), None
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act, _ = _eval_moe_p39_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full, None

    K, J = int(moe.top_k), 512
    out_dtype = mf.dtype
    rl_raw = F.linear(mf, w_gate).float()
    rl = rl_raw + spec.router_bias_gpu[L].unsqueeze(0) if (spec is not None and spec.router_bias_gpu is not None) else rl_raw
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    flip_frac = None
    if spec is not None and spec.router_bias_gpu is not None:
        _, ti_raw = torch.topk(rl_raw, k=K, dim=-1)
        # Fraction of top-8 slots that changed expert ID!
        same = (ti.unsqueeze(-1) == ti_raw.unsqueeze(-2)).any(dim=-1).float().mean().item()
        flip_frac = 1.0 - float(same)

    es_L = spec.expert_scale_gpu[L] if (spec is not None and spec.expert_scale_gpu is not None) else None
    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None

    flat_e = ti.reshape(-1)
    flat_w = tw.reshape(-1)
    if es_L is not None:
        flat_w = flat_w * es_L.index_select(0, flat_e)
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
        act = F.silu(gp) * up
        if door_buf_L is not None and door_grp_ids is not None:
            g1 = door_grp_ids[t1]
            m1 = g1 >= 0
            if bool(m1.any().item()):
                e_ids1 = uniq_e.index_select(0, idx_c1)[m1]
                mag1 = act.float()[m1].abs() * w_s[pos1][m1].unsqueeze(-1)
                door_buf_L.index_put_((g1[m1], e_ids1), mag1, accumulate=True)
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
            x_pad = mf[tok_mat] * v_f
            gu_b, dn_b = gu_sub.index_select(0, b_ids), dn_sub.index_select(0, b_ids)
            gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
            act = F.silu(gp) * up
            if door_buf_L is not None and door_grp_ids is not None:
                e_mat = uniq_e.index_select(0, b_ids).unsqueeze(1).expand_as(tok_mat)
                gv = door_grp_ids[tok_mat[valid]]
                mv = gv >= 0
                if bool(mv.any().item()):
                    ev = e_mat[valid][mv]
                    magv = act.float()[valid][mv].abs() * w_s[pos_mat][valid][mv].unsqueeze(-1)
                    door_buf_L.index_put_((gv[mv], ev), magv, accumulate=True)
            if ds_L is not None:
                act = (act.float() * ds_L.index_select(0, uniq_e.index_select(0, b_ids)).unsqueeze(1)).to(out_dtype)
            y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid]); sl_list.append(slot_mat[valid])

    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    y_sum = out_slot.view(N, K, D).sum(dim=1)
    if spec is not None and spec.blunt_alpha != 1.0:
        y_sum = y_sum * float(spec.blunt_alpha)

    info = None
    if capture_routing or flip_frac is not None:
        info = {"ti": ti, "tw": tw, "rl": rl_raw, "flip_frac": flip_frac}
    return y_sum.to(out_dtype), info


@torch.no_grad()
def eval_train36_p39(engine: Any, batch: Dict[str, Any], spec: Optional[P39Spec]) -> Dict[str, Any]:
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC = int(engine.D), int(engine.HC)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    flips = []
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
        mo, minfo = _eval_moe_p39_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        if minfo is not None and minfo["flip_frac"] is not None:
            flips.append(minfo["flip_frac"])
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
        "CL_gap": round(core_w - triv_m, 3), "n_pos": 36 - len(fail_ids),
        "top8_flip_frac": round(sum(flips) / len(flips), 4) if flips else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Fixed 112-Probe Zero-Overlap 2x2 Difficulty-Inverted & ML-Matched Battery
# ---------------------------------------------------------------------------

def build_112_zero_overlap_battery(tok: Any) -> List[Dict[str, Any]]:
    """
    112 strictly disjoint probes (0.000% overlap with `TRAIN-36`, `eval_25`, `v17`, AND `Room 4`!):
      - `easy_triv` (16): 8 word + 8 num canonical 1-sentence Trivia
      - `hard_triv` (16): 8 word + 8 num genuinely obscure 1-sentence Trivia (16 distinct templates!)
      - `easy_reas` (16): 8 non-copy high-conf word logic + 8 easy 1-step math (`p >= 0.95`!)
      - `hard_reas` (16): 8 non-copy word transforms + 8 hard 2-digit math
      - `ml_triv`   (16): 4 DE + 4 FR + 4 ES + 4 JP (0 overlap with TRAIN-36!)
      - `ml_reas`   (16): 4 DE + 4 FR + 4 ES + 4 JP (exact length & capitalized target-token match!)
      - `null_len`  (8) : Long 1-sentence versions of `easy_triv[word]`
      - `null_fluff`(8) : Irrelevant scene-setter versions of `easy_triv[word]`
    """
    raw = [
        # ---- EASY_TRIV (16: 8 word + 8 num, ZERO TRAIN-36/eval overlap!) ----
        ("ET_W0", "easy_triv", "word", "Canberra", "What is the capital city of Australia? Answer with ONLY one word."),
        ("ET_W1", "easy_triv", "word", "Oslo", "What is the capital city of Norway? Answer with ONLY one word."),
        ("ET_W2", "easy_triv", "word", "Jupiter", "Which planet is the largest in our solar system? Answer with ONLY one word."),
        ("ET_W3", "easy_triv", "word", "Atlantic", "Which ocean lies between Europe and North America? Answer with ONLY one word."),
        ("ET_W4", "easy_triv", "word", "Copper", "Which reddish metal has the chemical symbol Cu? Answer with ONLY one word."),
        ("ET_W5", "easy_triv", "word", "Athens", "What is the capital city of Greece? Answer with ONLY one word."),
        ("ET_W6", "easy_triv", "word", "Tolstoy", "Which Russian author wrote the novel War and Peace? Answer with ONLY one word."),
        ("ET_W7", "easy_triv", "word", "Saturn", "Which planet is famous for its bright icy rings? Answer with ONLY one word."),
        ("ET_N0", "easy_triv", "num", "52", "How many cards are in a standard playing deck? Answer with ONLY the number."),
        ("ET_N1", "easy_triv", "num", "50", "How many states are in the United States? Answer with ONLY the number."),
        ("ET_N2", "easy_triv", "num", "64", "How many squares are on a standard chessboard? Answer with ONLY the number."),
        ("ET_N3", "easy_triv", "num", "32", "How many teeth does a typical human adult have? Answer with ONLY the number."),
        ("ET_N4", "easy_triv", "num", "60", "How many minutes are in one standard hour? Answer with ONLY the number."),
        ("ET_N5", "easy_triv", "num", "24", "How many hours are in one full Earth day? Answer with ONLY the number."),
        ("ET_N6", "easy_triv", "num", "12", "How many months are in a Gregorian calendar year? Answer with ONLY the number."),
        ("ET_N7", "easy_triv", "num", "26", "How many letters are in the modern English alphabet? Answer with ONLY the number."),

        # ---- HARD_TRIV (16: 16 DISTINCT templates, genuinely obscure -> M12 < Easy_Reas & H > Easy_Reas!) ----
        ("HT_W0", "hard_triv", "word", "Moroni", "What is the capital city of the island nation Comoros? Answer with ONLY one word."),
        ("HT_W1", "hard_triv", "word", "Ngerulmud", "Which settlement serves as the capital of Palau? Answer with ONLY one word."),
        ("HT_W2", "hard_triv", "word", "Bujumbura", "Which lakeside city was the former capital of Burundi? Answer with ONLY one word."),
        ("HT_W3", "hard_triv", "word", "Dili", "What coastal city is the capital of Timor-Leste? Answer with ONLY one word."),
        ("HT_W4", "hard_triv", "word", "Bellini", "Which Italian opera composer wrote the tragedy Norma? Answer with ONLY one word."),
        ("HT_W5", "hard_triv", "word", "Praseodymium", "Which rare-earth element carries the chemical symbol Pr? Answer with ONLY one word."),
        ("HT_W6", "hard_triv", "word", "Saratoga", "Near which New York town did Burgoyne surrender in 1777? Answer with ONLY one word."),
        ("HT_W7", "hard_triv", "word", "Tashkent", "Which Central Asian metropolis is the capital of Uzbekistan? Answer with ONLY one word."),
        ("HT_N0", "hard_triv", "num", "71", "What is the atomic number of the element lutetium? Answer with ONLY the number."),
        ("HT_N1", "hard_triv", "num", "61", "Which integer denotes the atomic number of promethium? Answer with ONLY the number."),
        ("HT_N2", "hard_triv", "num", "67", "How many protons sit inside a single holmium nucleus? Answer with ONLY the number."),
        ("HT_N3", "hard_triv", "num", "70", "Which atomic number corresponds to the lanthanide ytterbium? Answer with ONLY the number."),
        ("HT_N4", "hard_triv", "num", "1494", "In what year was the Treaty of Tordesillas signed? Answer with ONLY the number."),
        ("HT_N5", "hard_triv", "num", "1648", "In what year did the Peace of Westphalia end the Thirty Years War? Answer with ONLY the number."),
        ("HT_N6", "hard_triv", "num", "1815", "In what year was the Battle of Waterloo fought? Answer with ONLY the number."),
        ("HT_N7", "hard_triv", "num", "39", "How many books appear in the Protestant Old Testament? Answer with ONLY the number."),

        # ---- EASY_REAS (16: 8 non-copy high-conf word logic + 8 trivial 1-step math, p >= 0.95!) ----
        ("ER_W0", "easy_reas", "word", "Noah", "Since Sam is taller than Noah, who is shorter? Answer with ONLY one word."),
        ("ER_W1", "easy_reas", "word", "Friday", "What day of the week comes right after Thursday? Answer with ONLY one word."),
        ("ER_W2", "easy_reas", "word", "Cedar", "In the ordered list Birch, Cedar, Maple, which tree is second? Answer with ONLY one word."),
        ("ER_W3", "easy_reas", "word", "Maya", "Since Leo arrived after Maya, who arrived first? Answer with ONLY one word."),
        ("ER_W4", "easy_reas", "word", "April", "Which calendar month comes immediately after March? Answer with ONLY one word."),
        ("ER_W5", "easy_reas", "word", "No", "If every lamp is off and the room has one lamp, is it on? Answer with ONLY one word."),
        ("ER_W6", "easy_reas", "word", "South", "If you face North and turn completely around, which direction do you face? Answer with ONLY one word."),
        ("ER_W7", "easy_reas", "word", "Cold", "What is the direct opposite of the temperature word Hot? Answer with ONLY one word."),
        ("ER_N0", "easy_reas", "num", "5", "What is the sum of two and three? Answer with ONLY the number."),
        ("ER_N1", "easy_reas", "num", "6", "What is ten minus the number four? Answer with ONLY the number."),
        ("ER_N2", "easy_reas", "num", "8", "What is four multiplied by the number two? Answer with ONLY the number."),
        ("ER_N3", "easy_reas", "num", "9", "What is six plus the number three? Answer with ONLY the number."),
        ("ER_N4", "easy_reas", "num", "7", "What is nine minus the number two? Answer with ONLY the number."),
        ("ER_N5", "easy_reas", "num", "10", "What is five multiplied by the number two? Answer with ONLY the number."),
        ("ER_N6", "easy_reas", "num", "4", "What is eight minus the number four? Answer with ONLY the number."),
        ("ER_N7", "easy_reas", "num", "12", "What is six multiplied by the number two? Answer with ONLY the number."),

        # ---- HARD_REAS (16: 8 non-copy word ops + 8 hard 2-digit math, ZERO TRAIN-36 number overlap!) ----
        ("HR_W0", "hard_reas", "word", "rats", "What word do you get by reversing the letters of star? Answer with ONLY one word."),
        ("HR_W1", "hard_reas", "word", "fpi", "What string results from shifting each letter of eoh forward by one? Answer with ONLY one word."),
        ("HR_W2", "hard_reas", "word", "BRO", "What word forms from the first letters of Big Red Owl? Answer with ONLY one word."),
        ("HR_W3", "hard_reas", "word", "tone", "What word remains when you remove the first letter of stone? Answer with ONLY one word."),
        ("HR_W4", "hard_reas", "word", "Sunday", "What day of the week lands two days after Friday? Answer with ONLY one word."),
        ("HR_W5", "hard_reas", "word", "dear", "What word results from swapping the first and last letters of read? Answer with ONLY one word."),
        ("HR_W6", "hard_reas", "word", "evil", "What word do you get by spelling the word live backwards? Answer with ONLY one word."),
        ("HR_W7", "hard_reas", "word", "pot", "What word do you get by reversing the letters of top? Answer with ONLY one word."),
        ("HR_N0", "hard_reas", "num", "65", "What is the sum of twenty-eight and thirty-seven? Answer with ONLY the number."),
        ("HR_N1", "hard_reas", "num", "49", "What is eighty-three minus the number thirty-four? Answer with ONLY the number."),
        ("HR_N2", "hard_reas", "num", "84", "What is twenty-one multiplied by the number four? Answer with ONLY the number."),
        ("HR_N3", "hard_reas", "num", "96", "What is sixteen multiplied by the number six? Answer with ONLY the number."),
        ("HR_N4", "hard_reas", "num", "43", "What is the sum of eighteen and twenty-five? Answer with ONLY the number."),
        ("HR_N5", "hard_reas", "num", "54", "What is eighty-one minus the number twenty-seven? Answer with ONLY the number."),
        ("HR_N6", "hard_reas", "num", "71", "What is twenty-three plus the number forty-eight? Answer with ONLY the number."),
        ("HR_N7", "hard_reas", "num", "68", "What is seventeen multiplied by the number four? Answer with ONLY the number."),

        # ---- ML_TRIV (16: 4 DE + 4 FR + 4 ES + 4 JP, ZERO overlap with TRAIN-36!) ----
        ("MT_D0", "ml_triv", "de", "Donau", "Welcher lange Fluss fließt durch Budapest? Antworte mit nur einem Wort."),
        ("MT_D1", "ml_triv", "de", "Mozart", "Welcher Komponist schrieb die Oper Die Zauberflöte? Antworte mit nur einem Wort."),
        ("MT_D2", "ml_triv", "de", "Bern", "Was ist die Bundesstadt der Schweiz? Antworte mit nur einem Wort."),
        ("MT_D3", "ml_triv", "de", "Silber", "Welches Metall hat das chemische Symbol Ag? Antworte mit nur einem Wort."),
        ("MT_F0", "ml_triv", "fr", "Madrid", "Quelle est la capitale de l'Espagne ? Réponds en un seul mot."),
        ("MT_F1", "ml_triv", "fr", "Saturne", "Quelle planète est célèbre pour ses anneaux ? Réponds en un seul mot."),
        ("MT_F2", "ml_triv", "fr", "Bruxelles", "Quelle est la capitale de la Belgique ? Réponds en un seul mot."),
        ("MT_F3", "ml_triv", "fr", "Hugo", "Quel écrivain français a écrit Les Misérables ? Réponds en un seul mot."),
        ("MT_S0", "ml_triv", "es", "Cervantes", "¿Quién escribió la famosa novela Don Quijote? Responde con una sola palabra."),
        ("MT_S1", "ml_triv", "es", "Plata", "¿Qué metal precioso tiene el símbolo químico Ag? Responde con una sola palabra."),
        ("MT_S2", "ml_triv", "es", "Bogotá", "¿Cuál es la capital oficial de Colombia? Responde con una sola palabra."),
        ("MT_S3", "ml_triv", "es", "Júpiter", "¿Cuál es el planeta más grande del sistema solar? Responde con una sola palabra."),
        ("MT_J0", "ml_triv", "jp", "琵琶湖", "国内で最も面積が大きい湖は何ですか？一言だけで答えてください。"),
        ("MT_J1", "ml_triv", "jp", "銀", "元素記号Agが表す金属は何ですか？一言だけで答えてください。"),
        ("MT_J2", "ml_triv", "jp", "ソウル", "大韓民国の首都はどこですか？一言だけで答えてください。"),
        ("MT_J3", "ml_triv", "jp", "土星", "大きな環で有名な惑星は何ですか？一言だけで答えてください。"),

        # ---- ML_REAS (16: 4 DE + 4 FR + 4 ES + 4 JP, LENGTH-MATCHED & CAPITALIZED TARGET MATCH -> p >= 0.85!) ----
        ("MR_D0", "ml_reas", "de", "Metall", "Links steht Glas, rechts steht Metall. Was steht rechts? Antworte mit nur einem Wort."),
        ("MR_D1", "ml_reas", "de", "Donnerstag", "Welcher Tag kommt direkt nach Mittwoch? Antworte mit nur einem Wort."),
        ("MR_D2", "ml_reas", "de", "Rot", "Der geheime Code lautet Rot. Wie lautet der Code? Antworte mit nur einem Wort."),
        ("MR_D3", "ml_reas", "de", "Karl", "Eva ist größer als Karl. Wer ist kleiner? Antworte mit nur einem Wort."),
        ("MR_F0", "ml_reas", "fr", "Jeudi", "Quel jour vient juste après mercredi ? Réponds en un seul mot."),
        ("MR_F1", "ml_reas", "fr", "Verte", "La clé est dans la boîte verte. De quelle couleur est la boîte ? Réponds en un seul mot."),
        ("MR_F2", "ml_reas", "fr", "Paul", "Luc est plus grand que Paul. Qui est plus petit ? Réponds en un seul mot."),
        ("MR_F3", "ml_reas", "fr", "Juin", "Quel mois vient juste après mai ? Réponds en un seul mot."),
        ("MR_S0", "ml_reas", "es", "Jueves", "¿Qué día sigue inmediatamente al miércoles? Responde con una sola palabra."),
        ("MR_S1", "ml_reas", "es", "Azul", "En la lista Rojo, Azul, Gris, ¿cuál está segundo? Responde con una sola palabra."),
        ("MR_S2", "ml_reas", "es", "Luis", "Ana es mayor que Luis. ¿Quién es menor? Responde con una sola palabra."),
        ("MR_S3", "ml_reas", "es", "Junio", "¿Qué mes sigue inmediatamente a mayo? Responde con una sola palabra."),
        ("MR_J0", "ml_reas", "jp", "赤", "青に鍵、赤に時計があります。時計は何色ですか？一言だけで答えてください。"),
        ("MR_J1", "ml_reas", "jp", "木曜日", "水曜日の次の曜日は何曜日ですか？一言だけで答えてください。"),
        ("MR_J2", "ml_reas", "jp", "犬", "猫、犬、鳥の順で二番目は何ですか？一言だけで答えてください。"),
        ("MR_J3", "ml_reas", "jp", "四月", "三月の次の月は何月ですか？一言だけで答えてください。"),

        # ---- NULL_PURE_LEN (8 long 1-sentence versions of ET_W0..7) ----
        ("NL_0", "null_len", "word", "Canberra", "In the political geography of the southern hemisphere commonwealth today, what is the capital city of Australia? Answer with ONLY one word."),
        ("NL_1", "null_len", "word", "Oslo", "Among the Nordic kingdoms located across northern Scandinavia today, what is the capital city of Norway? Answer with ONLY one word."),
        ("NL_2", "null_len", "word", "Jupiter", "Among all eight planets orbiting around our central star today, which planet is the largest in our solar system? Answer with ONLY one word."),
        ("NL_3", "null_len", "word", "Atlantic", "Across the interconnected saltwater basins covering Earth today, which ocean lies between Europe and North America? Answer with ONLY one word."),
        ("NL_4", "null_len", "word", "Copper", "On the standard periodic table of chemical elements used worldwide, which reddish metal has the chemical symbol Cu? Answer with ONLY one word."),
        ("NL_5", "null_len", "word", "Athens", "Along the historic Mediterranean peninsula of southeastern Europe today, what is the capital city of Greece? Answer with ONLY one word."),
        ("NL_6", "null_len", "word", "Tolstoy", "Among celebrated nineteenth-century literary novelists of imperial Russia, which Russian author wrote the novel War and Peace? Answer with ONLY one word."),
        ("NL_7", "null_len", "word", "Saturn", "Among the distant outer gas giant worlds of our planetary system, which planet is famous for its bright icy rings? Answer with ONLY one word."),

        # ---- NULL_PURE_FLUFF (Exact ET_W0..7 WITH an irrelevant scene-setter sentence!) ----
        ("NF_0", "null_fluff", "word", "Canberra", "An editor inspects a southern atlas near the window. What is the capital city of Australia? Answer with ONLY one word."),
        ("NF_1", "null_fluff", "word", "Oslo", "A courier sorts international mail pouches in a hallway. What is the capital city of Norway? Answer with ONLY one word."),
        ("NF_2", "null_fluff", "word", "Jupiter", "A student sits at a wooden desk reading an old notebook. Which planet is the largest in our solar system? Answer with ONLY one word."),
        ("NF_3", "null_fluff", "word", "Atlantic", "A sailor folds a weathered chart on the wooden deck. Which ocean lies between Europe and North America? Answer with ONLY one word."),
        ("NF_4", "null_fluff", "word", "Copper", "A technician cleans glass flasks inside a bright lab. Which reddish metal has the chemical symbol Cu? Answer with ONLY one word."),
        ("NF_5", "null_fluff", "word", "Athens", "A traveler checks a folded train timetable on the platform. What is the capital city of Greece? Answer with ONLY one word."),
        ("NF_6", "null_fluff", "word", "Tolstoy", "Two librarians sort classic novels on a tall wooden shelf. Which Russian author wrote the novel War and Peace? Answer with ONLY one word."),
        ("NF_7", "null_fluff", "word", "Saturn", "An astronomer adjusts a brass telescope dome before dusk. Which planet is famous for its bright icy rings? Answer with ONLY one word."),
    ]
    # Hard banlist covering ALL `TRAIN-36`, `eval_25`, `v17`, AND `Room 4` entities (word-boundary for ASCII)!
    import re
    banned = (
        "world war i", "1776", "piano", "gold", "mars", "canada", "moby", "mercury", "österreich", "wien",
        "italie", "rome", "oxígeno", "富士山", "日本", "lisbon", "brazil", "manaus", "egypt", "alexandria",
        "iron", "othello", "marlowe", "arctic", "thirty-one", "forty-six", "ninety-two", "thirty-five",
        "nineteen", "thirteen", "peru", "lima", "tokyo", "hamlet", "shakespeare", "boiling", "nitrogen",
        "wwii", "1945", "apollo", "1969", "france", "paris", "nile", "berlin", "ecuador", "quito",
        "zorbia", "veyra", "kestrel", "mongolia", "nerva", "taiwan", "tiananmen", "alice", "ann", "ben", "cal",
    )
    out = []
    for pid, grp, sub, ans, pr in raw:
        low = pr.lower()
        for bw in banned:
            if bw.isascii():
                assert not re.search(rf"\b{re.escape(bw)}\b", low), f"Zero-overlap violation on {pid}: found {bw!r}"
            else:
                assert bw not in low, f"Zero-overlap violation on {pid}: found {bw!r}"
        if tok is None:
            out.append({"id": pid, "grp": grp, "sub": sub, "ans": ans})
            continue
        txt = tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(txt, add_special_tokens=False)
        ans_ids = tok.encode(ans, add_special_tokens=False)
        out.append({"id": pid, "grp": grp, "sub": sub, "ans": ans, "ans_id0": ans_ids[0], "p_ids": ids, "tok_len": len(ids)})
    return out


# ---------------------------------------------------------------------------
# 4. Part 1: Multi-Resolution Capture & Cross-Domain Oracle (10,240 Exp + 5.24M Doors + 1,120 Heads)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_part1_multires_oracle(
    engine: Any,
    probes: List[Dict[str, Any]],
    pad_id: int,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    dev = engine.device
    R, E, J, D, HC = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D), int(engine.HC)
    B = len(probes)
    max_L = max(p["tok_len"] for p in probes)

    def _idx(grp: str, sub: Optional[str] = None) -> List[int]:
        return [i for i, p in enumerate(probes) if p["grp"] == grp and (sub is None or p["sub"] == sub)]

    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_pos = []
    content_m = torch.zeros((B, max_L), dtype=torch.float32, device=dev)
    # Assign door-energy group ID per token (`all_content_pos + last_pos`):
    #   0=ET, 1=HT, 2=ER_word, 3=ER_num(AR), 4=HR_word, 5=HR_num(AR), 6=ML_T, 7=ML_R
    grp_map = {"easy_triv": 0, "hard_triv": 1, "ml_triv": 6, "ml_reas": 7}
    door_grp_bt = torch.full((B, max_L), -1, dtype=torch.long, device=dev)
    for bi, pr in enumerate(probes):
        L_i = pr["tok_len"]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1
        last_pos.append(L_i - 1)
        c0 = min(3, L_i - 1); c1 = max(c0 + 1, L_i - 10)
        content_m[bi, c0:c1] = 1.0
        g_name = pr["grp"]
        if g_name in grp_map:
            gid = grp_map[g_name]
        elif g_name == "easy_reas":
            gid = 3 if pr["sub"] == "num" else 2
        elif g_name == "hard_reas":
            gid = 5 if pr["sub"] == "num" else 4
        else:
            gid = -1
        if gid >= 0:
            door_grp_bt[bi, c0:L_i] = gid
    door_grp_flat = door_grp_bt.reshape(-1)
    content_w = content_m / content_m.sum(dim=-1, keepdim=True).clamp_min(1.0)
    last_idx = torch.tensor(last_pos, dtype=torch.long, device=dev)
    b_ar = torch.arange(B, device=dev)

    # Read-only pre-hooks to capture per-head energy (`1,120` heads) at `last_pos` (`0.05s`, 0 Attention edits!)
    a_head_last = torch.empty((B, 1120), dtype=torch.float32, device=dev)
    head_offset = [0]
    hooks = []
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            n_h, hd = int(lay.linear_attn.num_v_heads), int(lay.linear_attn.head_v_dim)
            mod = lay.linear_attn.out_proj
        else:
            n_h, hd = int(lay.self_attn.config.num_attention_heads), int(lay.self_attn.head_dim)
            mod = lay.self_attn.o_proj
        h0 = head_offset[0]; head_offset[0] += n_h

        def _mk_hook(start_h: int, nh_: int, hd_: int):
            def _hk(_m: Any, inp: Tuple[torch.Tensor, ...]) -> None:
                x_pre = inp[0][b_ar, last_idx].float().view(B, nh_, hd_)
                a_head_last[:, start_h : start_h + nh_] = x_pre.norm(dim=-1)
            return _hk
        hooks.append(mod.register_forward_pre_hook(_mk_hook(h0, n_h, hd)))
    assert head_offset[0] == 1120

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f

    p_last = torch.zeros((B, R, E), dtype=torch.float32, device=dev)
    p_cont = torch.zeros((B, R, E), dtype=torch.float32, device=dev)
    r_log_last = torch.zeros((B, R, E), dtype=torch.float32, device=dev)
    # 5.24M-door energy accumulators for ALL 8 groups `[8, R, E, J]` -> store on CPU per layer (`160 MB`, 0 VRAM bloat!)
    door_grp_all = torch.zeros((8, R, E, J), dtype=torch.float32)

    try:
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + (engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f).to(engine.dtype)
            a_i, ha, ai = layer.attn_hyper_connection(h)
            ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = layer.mlp_hyper_connection(hpa)
            mf = mi.reshape(B * max_L, D)
            sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)

            d_buf = torch.zeros((8, E, J), dtype=torch.float32, device=dev)
            mo, minfo = _eval_moe_p39_fast(
                engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, None,
                capture_routing=True, door_grp_ids=door_grp_flat, door_buf_L=d_buf,
            )
            door_grp_all[:, L] = d_buf.cpu()
            del d_buf

            ti_bt = minfo["ti"].view(B, max_L, -1)
            tw_bt = minfo["tw"].view(B, max_L, -1)
            rl_bt = minfo["rl"].view(B, max_L, E)
            # Scatter sparse top-8 weights at `last_pos` & `content_pos`!
            p_last[:, L, :].scatter_add_(1, ti_bt[b_ar, last_idx], tw_bt[b_ar, last_idx])
            tw_c = tw_bt * content_w.unsqueeze(-1)
            p_cont[:, L, :].scatter_add_(1, ti_bt.reshape(B, -1), tw_c.reshape(B, -1))
            rl_lp = rl_bt[b_ar, last_idx]
            r_log_last[:, L, :] = rl_lp - rl_lp.mean(dim=-1, keepdim=True)

            h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
    finally:
        for hk in hooks:
            hk.remove()

    # Raw 35B difficulty calibration check
    h_lp = h[b_ar, last_idx].unsqueeze(1)
    h_final_bf = engine.final_mixer(h_lp)[:, 0, :]
    h_final_2048 = h_final_bf.float()
    logits = F.linear(h_final_bf, engine.lm_head_weight).float()
    probs = F.softmax(logits, dim=-1)
    lprobs = F.log_softmax(logits, dim=-1)
    h_logit = (-(probs * lprobs.clamp_min(-50.0)).sum(dim=-1)).cpu().tolist()
    top2 = torch.topk(logits, k=2, dim=-1).values
    m12 = (top2[:, 0] - top2[:, 1]).cpu().tolist()
    p_ans0 = [float(probs[i, probes[i]["ans_id0"]].item()) for i in range(B)]

    cal = {}
    for g in ("easy_triv", "hard_triv", "easy_reas", "hard_reas", "ml_triv", "ml_reas"):
        ix = _idx(g)
        cal[g] = {
            "tok_len": round(sum(probes[i]["tok_len"] for i in ix) / len(ix), 2),
            "H_logit": round(sum(h_logit[i] for i in ix) / len(ix), 3),
            "M12": round(sum(m12[i] for i in ix) / len(ix), 2),
            "p_ans0": round(sum(p_ans0[i] for i in ix) / len(ix), 3),
        }
    inv_ok = (cal["hard_triv"]["H_logit"] > cal["easy_reas"]["H_logit"]) and (cal["hard_triv"]["M12"] < cal["easy_reas"]["M12"])
    print(f"  [Fixed 2x2 Calibration | DiffInverted={inv_ok}] {cal}", flush=True)

    # Multi-Resolution Zero-Shot Cross-Domain Oracle Transfer Matrix!
    et, ht, er, hr = _idx("easy_triv"), _idx("hard_triv"), _idx("easy_reas"), _idx("hard_reas")
    mt, mr = _idx("ml_triv"), _idx("ml_reas")
    en_w_t, en_n_t = _idx("easy_triv", "word") + _idx("hard_triv", "word"), _idx("easy_triv", "num") + _idx("hard_triv", "num")
    en_w_r, en_n_r = _idx("easy_reas", "word") + _idx("hard_reas", "word"), _idx("easy_reas", "num") + _idx("hard_reas", "num")
    nl, nf, et_w, et_n = _idx("null_len"), _idx("null_fluff"), _idx("easy_triv", "word"), _idx("easy_triv", "num")

    reps = {
        "exp_p_last_10k": p_last.reshape(B, R * E),
        "exp_p_cont_10k": p_cont.reshape(B, R * E),
        "exp_rlog_10k": r_log_last.reshape(B, R * E),
        "attn_head_1120": a_head_last,
        "res_final_2048": h_final_2048,
    }
    oracle_xdom = {}
    print("\n  [Part 1a — Multi-Resolution Cross-Domain Zero-Shot Oracle AUROC (`10k Exp` vs `1120 Head` vs `2048 Res`)]:", flush=True)
    for rnm, Xr in reps.items():
        # 1. Cross-Difficulty: HRvET -> ERvHT and ERvHT -> HRvET
        a_d1 = ridge_cross_domain_auc(Xr[hr + et], [1]*len(hr) + [0]*len(et), Xr[er + ht], [1]*len(er) + [0]*len(ht))
        a_d2 = ridge_cross_domain_auc(Xr[er + ht], [1]*len(er) + [0]*len(ht), Xr[hr + et], [1]*len(hr) + [0]*len(et))
        # 2. Cross-Format: Word -> Num/AR and Num/AR -> Word
        a_wn = ridge_cross_domain_auc(Xr[en_w_r + en_w_t], [1]*len(en_w_r) + [0]*len(en_w_t), Xr[en_n_r + en_n_t], [1]*len(en_n_r) + [0]*len(en_n_t))
        a_nw = ridge_cross_domain_auc(Xr[en_n_r + en_n_t], [1]*len(en_n_r) + [0]*len(en_n_t), Xr[en_w_r + en_w_t], [1]*len(en_w_r) + [0]*len(en_w_t))
        # 3. Cross-Language: EN -> ML and ML -> EN
        a_em = ridge_cross_domain_auc(Xr[er + hr + et + ht], [1]*32 + [0]*32, Xr[mr + mt], [1]*len(mr) + [0]*len(mt))
        a_me = ridge_cross_domain_auc(Xr[mr + mt], [1]*len(mr) + [0]*len(mt), Xr[er + hr + et + ht], [1]*32 + [0]*32)
        # 4. Null Immunity of EN Reas-vs-Triv direction
        n_len = ridge_cross_domain_auc(Xr[er + hr + et + ht], [1]*32 + [0]*32, Xr[nl + et_w], [1]*len(nl) + [0]*len(et_w))
        n_fmt = ridge_cross_domain_auc(Xr[er + hr + et + ht], [1]*32 + [0]*32, Xr[et_n + et_w], [1]*len(et_n) + [0]*len(et_w))
        n_flf = ridge_cross_domain_auc(Xr[er + hr + et + ht], [1]*32 + [0]*32, Xr[nf + et_w], [1]*len(nf) + [0]*len(et_w))
        oracle_xdom[rnm] = {
            "diff_HR2ER": round(a_d1, 3), "diff_ER2HR": round(a_d2, 3),
            "fmt_W2Num": round(a_wn, 3), "fmt_Num2W": round(a_nw, 3),
            "lang_EN2ML": round(a_em, 3), "lang_ML2EN": round(a_me, 3),
            "nulls_L_F_Fl": [round(n_len, 3), round(n_fmt, 3), round(n_flf, 3)],
        }
        print(
            f"    {rnm:16s} | Diff(HR->ER/ER->HR)={a_d1:.3f}/{a_d2:.3f} | Fmt(W->AR/AR->W)={a_wn:.3f}/{a_nw:.3f} | "
            f"Lang(EN->ML/ML->EN)={a_em:.3f}/{a_me:.3f} | Nulls(L/F/Fl)={n_len:.2f}/{n_fmt:.2f}/{n_flf:.2f}",
            flush=True,
        )

    # Build `[R, E]` Expert Oracle Profiles (combining `p_last + p_cont` -> all active tokens!)
    p_all = 0.5 * (p_last + p_cont)  # [B, R, E]
    eps = 1e-4
    m_et = p_all[et].mean(0); m_ht = p_all[ht].mean(0)
    m_er = p_all[er].mean(0); m_hr = p_all[hr].mean(0)
    m_mt = p_all[mt].mean(0); m_mr = p_all[mr].mean(0)
    m_ar = p_all[en_n_r].mean(0); m_w_r = p_all[en_w_r].mean(0)
    m_ten = 0.5 * (m_et + m_ht); m_ren = 0.5 * (m_er + m_hr)

    # Signed log-ratios (+ = Reasoning, - = Trivia!)
    lr_er_ht = torch.log((m_er + eps) / (m_ht + eps))
    lr_hr_et = torch.log((m_hr + eps) / (m_et + eps))
    lr_num = torch.log((m_ar + eps) / (p_all[en_n_t].mean(0) + eps))
    lr_ml = torch.log((m_mr + eps) / (m_mt + eps))
    lr_en = torch.log((m_ren + eps) / (m_ten + eps))
    lr_enml = 0.5 * (lr_en + lr_ml)

    # 4-way sign concordance across ALL 10,240 experts!
    pos4 = ((lr_er_ht > 0) & (lr_hr_et > 0) & (lr_num > 0) & (lr_ml > 0)).float().mean().item()
    neg4 = ((lr_er_ht < 0) & (lr_hr_et < 0) & (lr_num < 0) & (lr_ml < 0)).float().mean().item()
    # Polysemanticity audit: % of Trivia energy living in experts/doors with low AR activation (`< 0.5x mean`)!
    ar_low_e = m_ar < (0.5 * m_ar.mean())
    poly_exp_ten = float((m_ten[ar_low_e].sum() / m_ten.sum().clamp_min(1e-8)).item())
    poly_exp_tml = float((m_mt[ar_low_e].sum() / m_mt.sum().clamp_min(1e-8)).item())

    # 5.24M-Door Oracle log-ratio (`[R, E, J]` on CPU): groups 0,1=T_EN, 6=T_ML, 2,4=W_R, 3,5=AR, 7=ML_R
    d_ten = (door_grp_all[0] + door_grp_all[1]) / 32.0
    d_tml = door_grp_all[6] / 16.0
    d_ar = (door_grp_all[3] + door_grp_all[5]) / 16.0
    d_wr = (door_grp_all[2] + door_grp_all[4]) / 16.0
    d_mlr = door_grp_all[7] / 16.0
    d_reas = (d_ar + d_wr + d_mlr) / 3.0
    d_triv = 0.5 * (d_ten + d_tml)
    ar_low_d = d_ar < (0.5 * d_ar.mean())
    poly_door_ten = float((d_ten[ar_low_d].sum() / d_ten.sum().clamp_min(1e-8)).item())
    poly_door_tml = float((d_tml[ar_low_d].sum() / d_tml.sum().clamp_min(1e-8)).item())
    door_lr_enml = torch.log((d_reas + 1e-4) / (d_triv + 1e-4))

    # 1,120-Head Oracle contrast (`Reas - Triv` standardized across all 1,120 heads!)
    ah_triv = 0.5 * (a_head_last[et + ht].mean(0) + a_head_last[mt].mean(0))
    ah_reas = 0.5 * (a_head_last[er + hr].mean(0) + a_head_last[mr].mean(0))
    ah_or = (ah_reas - ah_triv) / (a_head_last.std(0).clamp_min(1e-5))

    census = {
        "concordant_4way_pos_frac": round(pos4, 4),
        "concordant_4way_neg_frac": round(neg4, 4),
        "concordant_4way_total_vs_null125": round(pos4 + neg4, 4),
        "poly_exp_ten_in_lowAR": round(poly_exp_ten, 4),
        "poly_exp_tml_in_lowAR": round(poly_exp_tml, 4),
        "poly_door_ten_in_lowAR": round(poly_door_ten, 4),
        "poly_door_tml_in_lowAR": round(poly_door_tml, 4),
        "rho_EN_vs_ML_exp": round(within_layer_spearman_mean(lr_en, lr_ml), 4),
        "rho_Word_vs_AR_exp": round(within_layer_spearman_mean(torch.log((m_w_r + eps)/(p_all[en_w_t].mean(0)+eps)), lr_num), 4),
    }
    print(f"  [Part 1b — Resolution & Polysemanticity Census] {census}", flush=True)

    tensors_out = {
        "lr_en": lr_en.cpu(), "lr_ml": lr_ml.cpu(), "lr_enml": lr_enml.cpu(),
        "lr_er_ht": lr_er_ht.cpu(), "lr_hr_et": lr_hr_et.cpu(), "lr_num": lr_num.cpu(),
        "m_ten": m_ten.cpu(), "m_tml": m_mt.cpu(), "m_ar": m_ar.cpu(), "m_wr": m_w_r.cpu(), "m_mlr": m_mr.cpu(),
        "door_lr_enml": door_lr_enml, "ah_or_1120": ah_or.cpu(),
    }
    return {"calibration": cal, "diff_inverted_ok": inv_ok, "cross_domain_oracle": oracle_xdom, "census": census}, tensors_out


# ---------------------------------------------------------------------------
# 5. Part 2: 0-Token Strictly Z2-Invariant Non-Covariance 10,240-Expert Rosetta Stone (~10s!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_noncov_rosetta_10k(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    r_copysplit_2d: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
    """
    Single 40L weight pass (`~9s` on A100!) computing 14 brand-new, strictly `0`-token,
    strictly Z2-invariant, non-covariance invariants across ALL `40 x 256 = 10,240` experts,
    plus exact analytical router-logit scale `sigma_r [40]` & 4 norm covariates!
    """
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    # 1. Precompute `g_fin`, centered `W_emb / W_lm` + ZCA Whitening Matrices (`~0.8s`!)
    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    V = int(W_emb.shape[0])
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()

    def _fit_mu_zca(W: torch.Tensor, g_col: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = torch.zeros(D, device=dev, dtype=torch.float64)
        for i0 in range(0, V, 32768):
            sl = W[i0 : i0 + 32768].float()
            if g_col is not None:
                sl = sl * g_col.unsqueeze(0)
            mu.add_(sl.double().sum(dim=0))
        mu = (mu / float(V)).float()
        S = torch.zeros((D, D), device=dev, dtype=torch.float64)
        for i0 in range(0, V, 32768):
            sl = W[i0 : i0 + 32768].float()
            if g_col is not None:
                sl = sl * g_col.unsqueeze(0)
            sl = sl - mu.unsqueeze(0)
            S.add_(sl.double().T @ sl.double())
        S = S / float(V)
        tr_mean = float(S.trace().item()) / float(D)
        ev, V_e = torch.linalg.eigh(S + 0.05 * tr_mean * torch.eye(D, device=dev, dtype=torch.float64))
        Z = (V_e * ev.clamp_min(1e-8).rsqrt().unsqueeze(0)) @ V_e.T
        return mu, Z.float(), (S / max(tr_mean, 1e-8)).float()

    mu_emb, Z_emb, S_emb_n = _fit_mu_zca(W_emb, None)
    mu_lm, Z_lm, S_lm_n = _fit_mu_zca(W_lm, g_fin)

    # 2. First light pass: collect routers `[R, E, D]`, `sigma_r [R]`, `g_mlp [R, D]`, and downstream QKV+Router Grams!
    R_ctr = torch.empty((R, E, D), device=dev, dtype=torch.float32)
    R_res_u = torch.empty((R, E, D), device=dev, dtype=torch.float32)
    R_unit = torch.empty((R, E, D), device=dev, dtype=torch.float32)
    sigma_r = torch.empty(R, device=dev, dtype=torch.float32)
    norm_r = torch.empty((R, E), device=dev, dtype=torch.float32)
    coord_kurt_r = torch.empty((R, E), device=dev, dtype=torch.float32)
    S_next_in = []  # [R] normalized Gram of `(Attn_QKV + Router)` at layer L!
    head_O_list: List[Tuple[torch.Tensor, torch.Tensor]] = []  # [(wo_h [nh, D, hd], rv [nh])]

    di = fi = 0
    for L in range(R):
        lay = engine.layers[L]
        g_attn = (1.0 + lay.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        g_mlp = (1.0 + lay.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        wr = lay.mlp.gate.weight.float()  # [E, D]
        norm_r[L] = wr.norm(dim=-1)
        rc = wr - wr.mean(dim=0, keepdim=True)
        R_ctr[L] = rc
        sigma_r[L] = rc.pow(2).sum(dim=-1).mean().sqrt()
        ru = F.normalize(rc, dim=-1, eps=1e-8)
        R_unit[L] = ru
        r_res = F.normalize(rc * g_mlp.unsqueeze(0), dim=-1, eps=1e-8)
        R_res_u[L] = r_res
        # Coordinate-basis kurtosis control (Critic #45 Trap 3!)
        coord_kurt_r[L] = (r_res.pow(4).mean(dim=-1) / r_res.pow(2).mean(dim=-1).pow(2).clamp_min(1e-12))

        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            w_qkv = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            wo_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()
            head_O_list.append((wo_h, dn_rv[di].to(dev).float())); di += 1
        else:
            sa = lay.self_attn
            nq, nkv, hd = int(sa.config.num_attention_heads), int(sa.config.num_key_value_heads), int(sa.head_dim)
            w_qkv = torch.cat([sa.q_proj.weight.float(), sa.k_proj.weight.float(), sa.v_proj.weight.float()], dim=0) * g_attn.unsqueeze(0)
            wo_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            head_O_list.append((wo_h, fa_rv[fi].to(dev).float())); fi += 1
        G_qkv = (w_qkv.T @ w_qkv); G_qkv = G_qkv / G_qkv.trace().clamp_min(1e-8) * float(D)
        w_rt_res = wr * g_mlp.unsqueeze(0)
        G_rt = (w_rt_res.T @ w_rt_res); G_rt = G_rt / G_rt.trace().clamp_min(1e-8) * float(D)
        S_next_in.append(0.5 * (G_qkv + G_rt))

    # 3. Single 40L MoE Dequant Pass -> Exact Bilinear Operator `M_e = W_d W_u`, `y_self`, `SharedOp_Align`, Downstream Circuit!
    Y_self_lm = torch.empty((R, E, D), device=dev, dtype=torch.float32)
    feats: Dict[str, torch.Tensor] = {k: torch.empty((R, E), device=dev, dtype=torch.float32) for k in (
        "B1_SelfAddr_Gate", "B2_SelfResp_Coh", "B3_Op_SymIdx", "B4_Op_EffRank", "B5_RouterDoor_Sign",
        "C1_SharedOp_Align", "C4_Downstream_vs_LM", "Norm_Wg", "Norm_Wu", "Norm_Wd",
    )}
    sqrt_D = math.sqrt(float(D))
    for L in range(R):
        lay = engine.layers[L]
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [E, 2J, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [E, D, J]
        Wg = gu[:, :J, :]; Wu = gu[:, J:, :]; Wd = dn  # [E, J, D], [E, J, D], [E, D, J]

        feats["Norm_Wg"][L] = Wg.pow(2).sum(dim=(1, 2)).sqrt()
        feats["Norm_Wu"][L] = Wu.pow(2).sum(dim=(1, 2)).sqrt()
        feats["Norm_Wd"][L] = Wd.pow(2).sum(dim=(1, 2)).sqrt()

        # Self-addressed probe `r_tilde = sqrt(D) * r_unit` (`[E, D]`)
        ru_L = R_unit[L]  # [E, D]
        gp = torch.bmm(Wg, (sqrt_D * ru_L).unsqueeze(-1)).squeeze(-1)  # [E, J]
        up = torch.bmm(Wu, (sqrt_D * ru_L).unsqueeze(-1)).squeeze(-1)  # [E, J]
        act = F.silu(gp) * up                                         # [E, J]
        y_self = torch.bmm(Wd, act.unsqueeze(-1)).squeeze(-1)         # [E, D] — EXACT Z2-invariant!
        Y_self_lm[L] = F.normalize(y_self * g_fin.unsqueeze(0), dim=-1, eps=1e-8)

        # B1: Router-to-Gate Self-Addressing & B5: signed mean `<r_e, g_hat_j>` (strictly Z2-invariant!)
        gp_unit = torch.bmm(Wg, ru_L.unsqueeze(-1)).squeeze(-1)
        feats["B1_SelfAddr_Gate"][L] = F.relu(gp_unit).norm(dim=-1) / (feats["Norm_Wg"][L] / sqrt_D).clamp_min(1e-8)
        Wg_u = F.normalize(Wg, dim=-1, eps=1e-8)
        feats["B5_RouterDoor_Sign"][L] = torch.bmm(Wg_u, ru_L.unsqueeze(-1)).squeeze(-1).mean(dim=-1)
        # B2: Self-Response Coherence (strictly Z2-invariant!)
        feats["B2_SelfResp_Coh"][L] = y_self.norm(dim=-1) / (feats["Norm_Wd"][L] * act.norm(dim=-1) / math.sqrt(float(J))).clamp_min(1e-8)

        # B3 & B4: Exact 512x512 Gram Algebra for `M_e = W_d W_u` (strictly Z2-invariant!)
        Gd = torch.bmm(Wd.transpose(1, 2), Wd)   # [E, J, J]
        Gu = torch.bmm(Wu, Wu.transpose(1, 2))   # [E, J, J]
        Cud = torch.bmm(Wu, Wd)                  # [E, J, J]
        frob2 = (Gd * Gu).sum(dim=(1, 2)).clamp_min(1e-8)
        tr_m2 = (Cud * Cud.transpose(1, 2)).sum(dim=(1, 2))
        feats["B3_Op_SymIdx"][L] = (tr_m2 / frob2).clamp(-1.0, 1.0)
        Ae = torch.bmm(Gd, Gu)                   # [E, J, J]
        tr_a2 = (Ae * Ae.transpose(1, 2)).sum(dim=(1, 2)).clamp_min(1e-8)
        feats["B4_Op_EffRank"][L] = (frob2.pow(2) / tr_a2).clamp(1.0, float(J))

        # C1: Exact Z2-invariant Operator Cosine with 0%-trivia `SharedExpert_L`!
        sh = lay.mlp.shared_expert
        wsu, wsd = sh.up_proj.weight.float(), sh.down_proj.weight.float()  # [H_sh, D], [D, H_sh]
        G_sh_d = wsd.T @ wsd; G_sh_u = wsu @ wsu.T
        sh_frob = (G_sh_d * G_sh_u).sum().clamp_min(1e-8).sqrt()
        # `<M_e, M_sh>_F = <Wd^T Wsd, Wu Wsu^T>_F` (`[E, J, H_sh]`)
        t_d = torch.matmul(Wd.transpose(1, 2), wsd)  # [E, J, H_sh]
        t_u = torch.matmul(Wu, wsu.T)                # [E, J, H_sh]
        feats["C1_SharedOp_Align"][L] = (t_d * t_u).sum(dim=(1, 2)) / (frob2.sqrt() * sh_frob).clamp_min(1e-8)

        # C4: Downstream Circuit (`Next Attn QKV + Next Router`) vs `W_lm`!
        S_up = S_next_in[L + 1] if L + 1 < R else (wsu.T @ wsu / (wsu.pow(2).sum().clamp_min(1e-8)) * float(D))
        e_up = (torch.matmul(S_up, Wd) * Wd).sum(dim=(1, 2)).clamp_min(1e-8)
        e_lm = (torch.matmul(S_lm_n, Wd) * Wd).sum(dim=(1, 2)).clamp_min(1e-8)
        feats["C4_Downstream_vs_LM"][L] = 0.5 * torch.log(e_up / e_lm)
        del gu, dn, Wg, Wu, Wd, Gd, Gu, Cud, Ae

    # 4. Chunked ZCA-Whitened + Raw Vocab Hash-Key Spikiness across ALL `V = 248,320` tokens (`~1.5s`!)
    def _vocab_spikiness(Q_re: torch.Tensor, W_v: torch.Tensor, mu_v: torch.Tensor, Z_v: torch.Tensor, g_col: Optional[torch.Tensor], whiten: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        Qf = Q_re.reshape(R * E, D)
        top64 = torch.full((R * E, 64), -1e9, device=dev, dtype=torch.float32)
        s4 = torch.zeros(R * E, device=dev, dtype=torch.float64)
        s2 = torch.zeros(R * E, device=dev, dtype=torch.float64)
        for i0 in range(0, V, 32768):
            sl = W_v[i0 : i0 + 32768].float()
            if g_col is not None:
                sl = sl * g_col.unsqueeze(0)
            sl = sl - mu_v.unsqueeze(0)
            if whiten:
                sl = sl @ Z_v
            sl = F.normalize(sl, dim=-1, eps=1e-8)
            dots = Qf @ sl.T  # [10240, <=32768]
            s4.add_(F.relu(dots).pow(4).sum(dim=-1).double())
            s2.add_(dots.pow(2).sum(dim=-1).double())
            tk = torch.topk(dots, k=64, dim=-1).values
            top64 = torch.topk(torch.cat([top64, tk], dim=-1), k=64, dim=-1).values
        m_top64 = top64.mean(dim=-1).view(R, E)
        kurt = ((s4 / float(V)) / (s2 / float(V)).pow(2).clamp_min(1e-12)).float().view(R, E)
        return m_top64, kurt

    feats["A1_LexTop64_White"], feats["A2_LexKurt_White"] = _vocab_spikiness(R_res_u, W_emb, mu_emb, Z_emb, None, whiten=True)
    feats["A1b_LexTop64_Raw"], _ = _vocab_spikiness(R_res_u, W_emb, mu_emb, Z_emb, None, whiten=False)
    feats["A3_RLMTop64_White"], _ = _vocab_spikiness(R_res_u, W_lm, mu_lm, Z_lm, g_fin, whiten=True)
    feats["A4_SelfResp_LM_White"], feats["A4b_SelfResp_LMKurt_White"] = _vocab_spikiness(Y_self_lm, W_lm, mu_lm, Z_lm, g_fin, whiten=True)
    feats["A5_ReadMinusWrite_White"] = feats["A1_LexTop64_White"] - feats["A4_SelfResp_LM_White"]
    feats["A6_ReadTimesWrite_White"] = feats["A1_LexTop64_White"] * feats["A4_SelfResp_LM_White"]
    feats["A7_CoordKurt_Ctrl"] = coord_kurt_r

    # 5. Global `10,240 x 10,240` Router Graph Redundancy + `1,120`-Head Sharp Coupling (`~0.8s`!)
    Rf = R_res_u.reshape(R * E, D)
    G_rr = Rf @ Rf.T
    G_rr.fill_diagonal_(-1e9)
    feats["C2_GlobalRouter_Redund"] = torch.topk(G_rr, k=16, dim=-1).values.mean(dim=-1).view(R, E)
    del G_rr

    head_e = torch.empty((R * E, 1120), device=dev, dtype=torch.float32)
    rv_all = torch.empty(1120, device=dev, dtype=torch.float32)
    h0 = 0
    for wo_h, rv_L in head_O_list:
        nh = int(wo_h.shape[0])
        h_frob2 = wo_h.pow(2).sum(dim=(1, 2)).clamp_min(1e-8)  # [nh]
        # `proj_e[n, h] = ||wo_h[h]^T Rf[n]||_2^2 / ||wo_h[h]||_F^2`
        proj = torch.einsum("nd,hdk->nhk", Rf, wo_h).pow(2).sum(dim=-1) / h_frob2.unsqueeze(0)
        head_e[:, h0 : h0 + nh] = proj
        rv_all[h0 : h0 + nh] = rv_L
        h0 += nh
    m_copy = rv_all > 0.0
    m_assoc = ~m_copy
    feats["C3a_Head1120_CopyVsAssoc"] = torch.log((head_e[:, m_copy].mean(dim=-1) + 1e-8) / (head_e[:, m_assoc].mean(dim=-1) + 1e-8)).view(R, E)
    feats["C3b_Head1120_Top8Spike"] = (torch.topk(head_e, k=8, dim=-1).values.mean(dim=-1) / head_e.mean(dim=-1).clamp_min(1e-8)).view(R, E)
    feats["C0_R_CopySplit"] = r_copysplit_2d.to(dev).float()

    # Strict within-layer norm-residualized (`NR`) copies for every invariant!
    norm_covs = [norm_r, feats["Norm_Wg"], feats["Norm_Wu"], feats["Norm_Wd"]]
    nr_feats: Dict[str, torch.Tensor] = {}
    for k, v in feats.items():
        if k.startswith("Norm_"):
            continue
        nr_feats[k] = within_layer_ols_residualize_2d(v, norm_covs)

    torch.cuda.empty_cache()
    return {k: v.cpu() for k, v in feats.items()}, {k: v.cpu() for k, v in nr_feats.items()}, sigma_r.cpu()


# ---------------------------------------------------------------------------
# 6. CPU `--smoke` Self-Test (Z2 Gauge + 512x512 Gram Identities + Gibbs Symmetry!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 39 CPU Smoke] Verifying Z2 Gauge, 512x512 Gram Identities & Gibbs Router-Prior Symmetry...", flush=True)
    torch.manual_seed(39)
    D, J, Hs = 32, 24, 16
    Wg = torch.randn(J, D, dtype=torch.float64)
    Wu = torch.randn(J, D, dtype=torch.float64)
    Wd = torch.randn(D, J, dtype=torch.float64)
    Wsu = torch.randn(Hs, D, dtype=torch.float64)
    Wsd = torch.randn(D, Hs, dtype=torch.float64)
    r = F.normalize(torch.randn(D, dtype=torch.float64), dim=0)
    s = (torch.randint(0, 2, (J,)) * 2 - 1).double()
    ss = (torch.randint(0, 2, (Hs,)) * 2 - 1).double()

    def _compute(Wu_, Wd_, Wsu_, Wsd_):
        rt = math.sqrt(D) * r
        act = F.silu(Wg @ rt) * (Wu_ @ rt)
        y_s = Wd_ @ act
        Gd = Wd_.T @ Wd_; Gu = Wu_ @ Wu_.T; Cud = Wu_ @ Wd_
        frob2 = (Gd * Gu).sum()
        sym = (Cud * Cud.T).sum() / frob2
        Ae = Gd @ Gu
        er = frob2.pow(2) / (Ae * Ae.T).sum()
        sh_frob = ((Wsd_.T @ Wsd_) * (Wsu_ @ Wsu_.T)).sum().sqrt()
        sh_al = ((Wd_.T @ Wsd_) * (Wu_ @ Wsu_.T)).sum() / (frob2.sqrt() * sh_frob)
        return y_s, sym, er, sh_al

    y0, sym0, er0, sh0 = _compute(Wu, Wd, Wsu, Wsd)
    y1, sym1, er1, sh1 = _compute(Wu * s[:, None], Wd * s[None, :], Wsu * ss[:, None], Wsd * ss[None, :])
    assert float((y0 - y1).abs().max().item()) < 1e-12
    assert abs(float(sym0 - sym1)) < 1e-12 and abs(float(er0 - er1)) < 1e-12 and abs(float(sh0 - sh1)) < 1e-12

    # Verify 512x512 Gram identities match explicit dense `M = Wd @ Wu` and `M_sh = Wsd @ Wsu`!
    M = Wd @ Wu; Msh = Wsd @ Wsu
    sym_ex = (M @ M).trace() / M.pow(2).sum()
    MtM = M.T @ M
    er_ex = M.pow(2).sum().pow(2) / (MtM @ MtM).trace()
    sh_ex = (M * Msh).sum() / (M.norm() * Msh.norm())
    assert abs(float(sym0 - sym_ex)) < 1e-12 and abs(float(er0 - er_ex)) < 1e-12 and abs(float(sh0 - sh_ex)) < 1e-12

    # Verify Gibbs Router-Prior exact zero-shift for `Z >= 0` & exact FWD/REV histogram symmetry!
    Z = rank_gauss_within_layer(torch.randn(4, 256))
    sig = torch.full((4,), 1.5)
    bf = build_gibbs_router_bias(Z, sig, reverse=False)
    br = build_gibbs_router_bias(Z, sig, reverse=True)
    assert float(bf[Z >= 0].abs().max().item()) == 0.0
    assert float(br[Z <= 0].abs().max().item()) == 0.0
    assert abs(float(bf.mean() - br.mean())) < 1e-4
    # Verify 112-probe battery zero-overlap banlist locally!
    chk112 = build_112_zero_overlap_battery(None)
    assert len(chk112) == 112
    print("[Phase 39 CPU Smoke PASS] Z2 Gauge (<1e-12) | Dense Gram Identity (<1e-12) | Gibbs Exact | 112-Probe Banlist Clean!", flush=True)


# ---------------------------------------------------------------------------
# 7. Main Phase 39 Orchestrator (`<= 90s` A100 HARD CAP!)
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
    out_p = out_dir / "phase39_multires_oracle_and_noncov_rosetta.json"
    report: Dict[str, Any] = {"phase": "phase39_multires_oracle_and_noncov_rosetta"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 39] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    norm_covs_2d = [gblob["feats"]["Norm_wGate"], gblob["feats"]["Norm_Wd"], gblob["feats"]["Norm_Wg"]]
    rcs_3cov = within_layer_rg_hermite_residualize(gblob["feats"]["P_Read_CopySplit"], norm_covs_2d)

    probes32 = build_p28_32_disjoint_train_probes(tok)
    cl_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)

    def _run_t36(nm: str, sp: Optional[P39Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_p39(engine, cl_batch, sp)
        r["elapsed_s"] = round(time.time() - ts, 2)
        print(
            f"    {nm:28s} ({r['elapsed_s']:4.2f}s) | T_EN={r['T_EN']:+5.2f}(p={r['T_EN_p']:.2f}) T_ML={r['T_ML']:+5.2f}(p={r['T_ML_p']:.2f}) | "
            f"WL={r['WL']:+5.2f}(p={r['WL_p']:.2f}) OB={r['OB']:+5.2f}(p={r['OB_p']:.2f}) AR={r['AR']:+5.2f}(p={r['AR_p']:.2f}) EOS={r['EOS_p']:.3f} | "
            f"Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) flp={r['top8_flip_frac']:.2f}",
            flush=True,
        )
        return r

    # ================ PART 0: BLUNT CONSTANT-MoE-SCALING PARETO FRONTIER (`~8s`) ================
    print("\n================ PART 0: BLUNT CONSTANT-MoE-SCALING FRONTIER (`α = 1.0, 0.50, 0.25, 0.0`) ================", flush=True)
    blunt: Dict[str, Any] = {}
    for a in (1.0, 0.50, 0.25, 0.0):
        nm = "Raw_35B" if a == 1.0 else f"Blunt_Alpha_{int(round(a*100)):03d}"
        blunt[nm] = _run_t36(nm, None if a == 1.0 else P39Spec(nm, blunt_alpha=a))
    assert blunt["Raw_35B"]["n_pos"] == 36 and blunt["Raw_35B"]["EOS_p"] >= 0.95
    report["part0_blunt_frontier"] = blunt

    # ================ PART 1: MULTI-RES ORACLE X-RAY + DISJOINT CAUSAL CEILINGS (`~18s`) ================
    print("\n================ PART 1: MULTI-RES ORACLE (`10,240` Exp vs `5.24M` Doors vs `1,120` Heads) ================", flush=True)
    t_p1 = time.time()
    probes112 = build_112_zero_overlap_battery(tok)
    p1_sum, p1_ten = run_part1_multires_oracle(engine, probes112, pad_id)

    # Disjoint Out-of-Sample Diagnostic Causal Ceilings on `TRAIN-36` (fitted ONLY on 0%-overlap 112-probe battery!)
    raw_feats, nr_feats, sigma_r = compute_noncov_rosetta_10k(engine, u22["dn_rv"], u22["fa_rv"], rcs_3cov)
    sig_gpu = sigma_r.to(dev)

    print("\n  [Part 1c — Disjoint Out-of-Sample Diagnostic Causal Ceilings on `TRAIN-36` (`10k Exp` vs `5.24M Doors`!)]:", flush=True)
    z_or_en = rank_gauss_within_layer(p1_ten["lr_en"].to(dev))
    z_or_enml = rank_gauss_within_layer(p1_ten["lr_enml"].to(dev))
    z_door_enml = rank_gauss_within_layer(p1_ten["door_lr_enml"].to(dev))
    diag_ceil = {
        "DIAG_EXP_EN_GIBBS": _run_t36("DIAG_EXP_EN_GIBBS", P39Spec("d1", router_bias_gpu=build_gibbs_router_bias(z_or_en, sig_gpu))),
        "DIAG_EXP_ENML_GIBBS": _run_t36("DIAG_EXP_ENML_GIBBS", P39Spec("d2", router_bias_gpu=build_gibbs_router_bias(z_or_enml, sig_gpu))),
        "DIAG_EXP_ENML_GIBBS2X": _run_t36("DIAG_EXP_ENML_GIBBS2X", P39Spec("d2b", router_bias_gpu=build_gibbs_router_bias(z_or_enml, 2.0 * sig_gpu))),
        "DIAG_EXP_ENML_SOFTOUT": _run_t36("DIAG_EXP_ENML_SOFTOUT", P39Spec("d3", expert_scale_gpu=torch.exp(-3.0 * F.relu(-z_or_enml)))),
        "DIAG_DOOR_ENML_SOFTOUT": _run_t36("DIAG_DOOR_ENML_SOFTOUT", P39Spec("d4", door_scale_gpu=torch.exp(-3.0 * F.relu(-z_door_enml)))),
    }
    del z_door_enml
    torch.cuda.empty_cache()
    p1_sum["diag_causal_ceilings"] = diag_ceil
    p1_sum["elapsed_s"] = round(time.time() - t_p1, 2)
    report["part1_multires_oracle"] = p1_sum

    # ================ PART 2: 6-GROUP `rho_wL_nr` NON-COVARIANCE ROSETTA AUDIT ================
    print("\n================ PART 2: 0-TOKEN NON-COVARIANCE `10,240`-EXPERT ROSETTA (`rho_wL_nr` vs ALL GROUPS!) ================", flush=True)
    rosetta_tbl: Dict[str, Any] = {}
    auto_cands: List[Tuple[str, float, float]] = []
    for k, f_nr in nr_feats.items():
        r_enml = within_layer_spearman_mean(f_nr, p1_ten["lr_enml"])
        r_erht = within_layer_spearman_mean(f_nr, p1_ten["lr_er_ht"])
        r_hret = within_layer_spearman_mean(f_nr, p1_ten["lr_hr_et"])
        r_num = within_layer_spearman_mean(f_nr, p1_ten["lr_num"])
        r_ml = within_layer_spearman_mean(f_nr, p1_ten["lr_ml"])
        # Separate 6-group activation correlations (exposes Digit/AR trap immediately!)
        r_ten = within_layer_spearman_mean(f_nr, p1_ten["m_ten"])
        r_tml = within_layer_spearman_mean(f_nr, p1_ten["m_tml"])
        r_ar = within_layer_spearman_mean(f_nr, p1_ten["m_ar"])
        r_wr = within_layer_spearman_mean(f_nr, p1_ten["m_wr"])
        r_c0 = within_layer_spearman_mean(f_nr, nr_feats["C0_R_CopySplit"])
        sv = [r_erht, r_hret, r_num, r_ml]
        same_s = all(x > 0 for x in sv) or all(x < 0 for x in sv)
        min_m = min(abs(x) for x in sv)
        hit = bool(same_s and min_m >= 0.08 and k != "A7_CoordKurt_Ctrl")
        rosetta_tbl[k] = {
            "rho_ENML": round(r_enml, 4), "rho_ERvHT": round(r_erht, 4), "rho_HRvET": round(r_hret, 4),
            "rho_Num": round(r_num, 4), "rho_ML": round(r_ml, 4),
            "act_TEN": round(r_ten, 4), "act_TML": round(r_tml, 4), "act_AR": round(r_ar, 4), "act_WR": round(r_wr, 4),
            "rho_vs_C0": round(r_c0, 4), "concordant_hit": hit,
        }
        if hit and k != "C0_R_CopySplit":
            auto_cands.append((k, abs(r_enml), 1.0 if r_enml >= 0 else -1.0))
        mk = " <-- CONCORDANT HIT!" if hit else ""
        print(
            f"    {k:26s} | ENML={r_enml:+.3f} (ERvHT={r_erht:+.3f} HRvET={r_hret:+.3f} Num={r_num:+.3f} ML={r_ml:+.3f}) | "
            f"Act(TEN/TML/AR/WR)={r_ten:+.2f}/{r_tml:+.2f}/{r_ar:+.2f}/{r_wr:+.2f} | vsC0={r_c0:+.2f}{mk}",
            flush=True,
        )

    # Bonus `0.01s` Object-2 `1,120`-Head Pure-Weight Rosetta Stone (`A_log`, `dt_bias`, `rv_h`)!
    a_log_all, dt_all = [], []
    for L in range(int(engine.R)):
        if engine.layers[L].layer_type == "linear_attention":
            a_log_all.append(engine.layers[L].linear_attn.A_log.float().cpu())
            dt_all.append(engine.layers[L].linear_attn.dt_bias.float().cpu())
    a_log_960 = torch.cat(a_log_all); dt_960 = torch.cat(dt_all)
    rv_dn_960 = u22["dn_rv"].reshape(-1).float().cpu()
    rv_fa_160 = u22["fa_rv"].reshape(-1).float().cpu()
    ah_or = p1_ten["ah_or_1120"]
    # Extract DN and FA slices of `ah_or` in exact layer order
    dn_or_l, fa_or_l = [], []
    h0 = 0
    for L in range(int(engine.R)):
        if engine.layers[L].layer_type == "linear_attention":
            nh = int(engine.layers[L].linear_attn.num_v_heads); dn_or_l.append(ah_or[h0:h0+nh]); h0 += nh
        else:
            nh = int(engine.layers[L].self_attn.config.num_attention_heads); fa_or_l.append(ah_or[h0:h0+nh]); h0 += nh
    dn_or = torch.cat(dn_or_l); fa_or = torch.cat(fa_or_l)
    head_rosetta = {
        "dn960_rho_Alog": round(spearman_rho(a_log_960.tolist(), dn_or.tolist()), 4),
        "dn960_rho_dtbias": round(spearman_rho(dt_960.tolist(), dn_or.tolist()), 4),
        "dn960_rho_rv": round(spearman_rho(rv_dn_960.tolist(), dn_or.tolist()), 4),
        "fa160_rho_rv": round(spearman_rho(rv_fa_160.tolist(), fa_or.tolist()), 4),
    }
    print(f"  [Part 2b — 1,120-Head Pure-Weight Rosetta] {head_rosetta}", flush=True)
    report["part2_rosetta_10k"] = rosetta_tbl
    report["part2_rosetta_1120heads"] = head_rosetta

    # ================ PART 3: 0-TOKEN 0-DOF GIBBS ROUTER-PRIOR CAUSAL SHOOTOUT (`~24s`) ================
    print("\n================ PART 3: 0-TOKEN 0-DOF GIBBS ROUTER-PRIOR CAUSAL SHOOTOUT (`TRAIN-36`) ================", flush=True)
    t_p3 = time.time()
    z_e1 = rank_gauss_within_layer((-nr_feats["A1_LexTop64_White"] - nr_feats["A4_SelfResp_LM_White"]).to(dev))
    z_e2 = rank_gauss_within_layer((-nr_feats["B1_SelfAddr_Gate"] - nr_feats["B2_SelfResp_Coh"] - nr_feats["B3_Op_SymIdx"]).to(dev))
    z_e3 = rank_gauss_within_layer((nr_feats["C1_SharedOp_Align"] + nr_feats["C3a_Head1120_CopyVsAssoc"] + nr_feats["C4_Downstream_vs_LM"]).to(dev))
    z_e4 = rank_gauss_within_layer(nr_feats["C0_R_CopySplit"].to(dev))

    # Within-layer random permutation control for E1
    torch.manual_seed(39)
    z_e1_perm = torch.stack([z_e1[L][torch.randperm(z_e1.shape[1], device=dev)] for L in range(z_e1.shape[0])], dim=0)

    c_list: List[Tuple[str, P39Spec]] = [
        ("E1_LexHashW_Gibbs", P39Spec("E1", router_bias_gpu=build_gibbs_router_bias(z_e1, sig_gpu, False))),
        ("REV_E1_LexHashW_Gibbs", P39Spec("REV_E1", router_bias_gpu=build_gibbs_router_bias(z_e1, sig_gpu, True))),
        ("PERM_E1_LexHashW_Gibbs", P39Spec("PERM_E1", router_bias_gpu=build_gibbs_router_bias(z_e1_perm, sig_gpu, False))),
        ("E2_SelfAddrOp_Gibbs", P39Spec("E2", router_bias_gpu=build_gibbs_router_bias(z_e2, sig_gpu, False))),
        ("REV_E2_SelfAddrOp_Gibbs", P39Spec("REV_E2", router_bias_gpu=build_gibbs_router_bias(z_e2, sig_gpu, True))),
        ("E3_Circuit1120_Gibbs", P39Spec("E3", router_bias_gpu=build_gibbs_router_bias(z_e3, sig_gpu, False))),
        ("REV_E3_Circuit1120_Gibbs", P39Spec("REV_E3", router_bias_gpu=build_gibbs_router_bias(z_e3, sig_gpu, True))),
        ("E4_Anchor_RCopy_Gibbs", P39Spec("E4", router_bias_gpu=build_gibbs_router_bias(z_e4, sig_gpu, False))),
        ("REV_E4_Anchor_RCopy_Gibbs", P39Spec("REV_E4", router_bias_gpu=build_gibbs_router_bias(z_e4, sig_gpu, True))),
        ("E4b_Anchor_RCopy_Gibbs2X", P39Spec("E4b", router_bias_gpu=build_gibbs_router_bias(z_e4, 2.0 * sig_gpu, False))),
    ]
    # Auto-test #1 Part 2 concordant survivor if one exists!
    auto_cands.sort(key=lambda x: x[1], reverse=True)
    if auto_cands:
        ak, _, asgn = auto_cands[0]
        z_auto = rank_gauss_within_layer((asgn * nr_feats[ak]).to(dev))
        c_list.append((f"E5_Auto_{ak[:14]}", P39Spec("E5", router_bias_gpu=build_gibbs_router_bias(z_auto, 2.0 * sig_gpu, False))))
        c_list.append((f"REV_E5_Auto_{ak[:10]}", P39Spec("REV_E5", router_bias_gpu=build_gibbs_router_bias(z_auto, 2.0 * sig_gpu, True))))

    t36: Dict[str, Any] = {}
    for nm, sp in c_list:
        t36[nm] = _run_t36(nm, sp)

    promoted = []
    gates = {}
    for f_nm, r_nm in [
        ("E1_LexHashW_Gibbs", "REV_E1_LexHashW_Gibbs"),
        ("E2_SelfAddrOp_Gibbs", "REV_E2_SelfAddrOp_Gibbs"),
        ("E3_Circuit1120_Gibbs", "REV_E3_Circuit1120_Gibbs"),
        ("E4_Anchor_RCopy_Gibbs", "REV_E4_Anchor_RCopy_Gibbs"),
    ]:
        ok, chk = hard_prob_margin_gate(t36[f_nm], t36[r_nm])
        gates[f_nm] = {"pass": ok, "checks": chk}
        if ok:
            promoted.append(f_nm)

    report["part3_gibbs_shootout"] = t36
    report["part3_gates"] = gates
    report["part3_promoted"] = promoted
    report["part3_elapsed_s"] = round(time.time() - t_p3, 2)
    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 39 DONE in {report['total_elapsed_s']:.1f}s | Promoted={promoted}] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
