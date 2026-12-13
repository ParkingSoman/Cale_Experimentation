#!/usr/bin/env python3
"""Phase 18: 5.24M-Door 4th-Moment Vocab Kurtosis, Confound-Proof MRI & Orthogonal Unification (`<= 3.8 min`!).

Synthesizes Shonu Visionary #16 & Blind Critic #24 from Loop 9:
  - SPEED & ENGINEERING FIXES (`509.5s` -> `~3.6 min`!):
      1. Pre-stage `exp_keep_mask` & `door_scale` (`[40, 256, 512]` bf16 = `10.5 MB`) directly on GPU -> `0` `.to(dev)` syncs!
      2. TRUE merged `B=21` (`GLk-48 + Arith-20`) with `per_row_caps = [48]*13 + [20]*8` (`48` steps instead of `88` -> `~1.8x` faster!).
      3. Conditional batched `PAD_2200` (`B<=4` batched candidate prefills + `greedy32`, `~8s/spec`), run ONLY on specs
         clearing `Arith >= 7/8` AND `ValT_m <= 5.0` (plus their matched `REV` pair!).
      4. Single `eigh` pass + register-fused single-GEMM dual `(Raw W_lm, RowNorm W_lm_hat)` `5.24M`-door kurtosis (`~21s`, cached!).
  - GATE 0 (`~18s` incl. load):
      - Hard-asserts `n1_vs_bmm == 0.0` (Raw & `door_scale`), `door_scale(ones) == Raw (0.0)` across all 3 paths,
        `n21_vs_grouped < 0.03`, `B=4` left-pad `top1 == 4/4`.
      - Fixes silent Gate-0 ML bug: runs Raw on merged `B=21` (`GLk-48 + Arith-20`), asserts `EN == 6/6, Yr == 2/2, Arith == 8/8 (c=8/8)`,
        and if `ML < 5/5`, logs verbatim + verifies exact `B=1` on `TM1_FR`.
  - PART A (`~32s` first run, `~4s` cached — ZERO Val/Room-4 leakage!):
      - A.1 Dual `(Raw W_lm, RowNorm W_lm_hat)` exact `5,242,880`-door kurtosis (`p18_door_kappa.pt`) + single-pass Cammarata `c_peer_d`.
      - A.2 Confound-Killing MRI Table on `p13_part_a_train_cache.pt`: prints `mwAUC(C/Ar/E/Yr)`, norm-residualized
            `mwAUC_NormResid(C/Ar/E/Yr)` (partialling out `Norm_wGate, Norm_Wd, Norm_Wg`), raw `cap20(T/C/ArF3/EOS/YrT/YrC)`,
            `Lift20`, `rGate, rWd, rP4` across:
            * Depth-skew paradox proof: `P_Read_4L`, `P_Read_FASoft`, `P_Read_CopySplit`, `P_Read_StratExp`, `P_Read_StratSoft`,
              `CTRL_RandFA_s1`, `CTRL_GlobalRandFA` (uniform unstratified `58/160`!), plus `n_cp(L)/16` per FullAttn block.
            * Cammarata near-init autopsy: `I_SpecConc_d`, `I_Subspace_IO`, `I_EffRank_d`, `I_CosGD_abs`, `I_DoorPeerCoh_Mean`, `I_Lane2_vs_Lane1`.
            * 4th-moment continent (`top_k=4` & full-`512`-door, raw & row-norm) + zero-DOF `OrthoUni_P4L` & `OrthoUni_FASoft`!
      - A.3 `2.5s` Token Pinpoint of `PostSubj_PreLast([10..25])` on `Peru_vs_Chair`: `Punct([10])`, `InstrBody([11..21])`, `Header([22..25])`.
  - PART B (`~150s` + `~16s` conditional `PAD_2200` — `8` Laser-Focused Pure-MoE Specs):
      1. `E1_BestKappa_K80_c60` (Pure 4th-moment `W_d -> W_lm` continent, strictly `TRAIN`-picked!)
      2. `E2_REV_BestKappa_K80_c60` (Exact matched `REV` of `E1`)
      3. `E3_OrthoUni_K80_c60` (`Z_wL(P_Read_4L) + Z_wL(Best_Kappa)`, `0` extra DOF, ZERO depth-skew!)
      4. `E4_REV_OrthoUni_K80_c60` (Exact matched `REV` of `E3`)
      5. `D1_DoorKappa_WL75` (`5.24M` within-layer keep-lowest-75% `kappa_door`, `8/8` experts alive, `sum(tw)==1.0`!)
      6. `D2_REV_DoorKappa_WL75` (Exact matched `REV` of `D1`: keep-highest-75% `kappa_door`!)
      7. `D3_DoorKappa_Smooth80` (Visionary #16 smooth `s = exp(-0.80 * ReLU(z_gauss))`, `z<=0 -> 1.0000`, `79.2%` mean gain!)
      8. `S4_OrthoUni_DoorSmooth50` (Two-scale unification: `E3_OrthoUni_K80_c60` + `s = exp(-0.50 * ReLU(z_gauss))`!)
  - PART C (STRICTLY CONDITIONAL — `0s` unless hardened Stage-1 gate + `meta_dodge <= 5` + `REV` domination cleared!):
      - Exact matched `REV` check (if `D3`/`S4` won) + hardened `v17` `EXACT_B1` Live Socratic + full-text `3/3` `1-ULP [x, x]`!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_live_socratic_8,
    compute_rep4,
    format_chat_turns,
    set_exact_det,
)
from phase6_kwhite_dissect_and_door_gate import format_neutral_user  # noqa: E402
from phase11_twoport_door_surgery_and_audit import (  # noqa: E402
    _norm_tr,
    _whitened_polarity_ops,
    build_arith8_battery,
    encode_phase11_suite,
    spearman_rho_exact,
)
from phase12_bitexact_twoport_capren import (  # noqa: E402
    _wl_keep_mask,
    _wl_z2,
    build_phase12_suite,
)
from phase13_flux_mri_and_sharpened_pread import _strip_accents_lower  # noqa: E402
from phase15_deltanet_causal_splice_and_twoobj import (  # noqa: E402
    _match_leak_kw,
    mw_auc_norm_layer,
    run_exact_trace_and_splice,
)
from phase16_copysplit_audit_and_fixedpoint import _is_meta_dodge_multilingual  # noqa: E402
from phase17_full_tensor_mri_and_pretop8 import (  # noqa: E402
    grade_arith8_v17,
    grade_live_socratic_v17,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 0. Math Helpers: Norm-Residualization, Cap@20%, Rank-Gaussian Smooth Gate & GPU Engine
# ---------------------------------------------------------------------------

def within_layer_ols_residualize(score: torch.Tensor, covs: List[torch.Tensor]) -> torch.Tensor:
    """Partial out covariates `[40, E]` within each layer `L` via exact FP64 OLS (`0` norm confound!)."""
    R, E = score.shape
    out = torch.empty((R, E), dtype=torch.float32)
    ones = torch.ones((E, 1), dtype=torch.float64)
    for L in range(R):
        y = score[L].double()
        y = (y - y.mean()) / y.std(unbiased=False).clamp_min(1e-12)
        cols = [ones]
        for c in covs:
            v = c[L].double()
            v = (v - v.mean()) / v.std(unbiased=False).clamp_min(1e-12)
            cols.append(v.unsqueeze(1))
        X = torch.cat(cols, dim=1)  # [E, 1 + K]
        beta = torch.linalg.lstsq(X, y.unsqueeze(1)).solution
        res = y - (X @ beta).squeeze(1)
        out[L] = res.float()
    return out


def cap20_mass_layer_avg(score_o: torch.Tensor, mass: torch.Tensor, drop_lowest: bool = True) -> float:
    """Average fraction of `mass[L]` captured in the bottom-20% (Trivia-dropped) experts across all 40 layers."""
    b20 = ~_wl_keep_mask(score_o, 0.80, drop_lowest)  # [40, 256] bool
    vals = []
    for L in range(score_o.shape[0]):
        m = mass[L].float()
        s = float(m.sum().item())
        if s > 1e-12:
            vals.append(float(m[b20[L]].sum().item()) / s)
    return round(sum(vals) / max(1, len(vals)), 4)


def within_layer_rank_gauss(x: torch.Tensor) -> torch.Tensor:
    """Exact within-layer rank-Gaussian normal scores `Phi^{-1}((rank+0.5)/N)` for `[R, ...]` tensor.
    Guarantees BIT-IDENTICAL marginal gain distributions between `s(z)` and `s(-z)` (`REV`)!
    """
    R = x.shape[0]
    flat = x.reshape(R, -1).float()
    N = flat.shape[1]
    out = torch.empty_like(flat)
    u_grid = (torch.arange(N, dtype=torch.float64) + 0.5) / float(N)
    z_grid = (math.sqrt(2.0) * torch.erfinv(2.0 * u_grid - 1.0)).float()
    for L in range(R):
        order = torch.argsort(flat[L], stable=True)
        z_L = torch.empty(N, dtype=torch.float32)
        z_L[order] = z_grid
        out[L] = z_L
    return out.view_as(x)


def build_door_wl_mask(log_kappa_door: torch.Tensor, keep_frac: float = 0.75, drop_highest: bool = True) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Within each layer `L`, keep `keep_frac` of all `E*J = 131,072` doors (lowest `kappa` if `drop_highest=True`, else `REV`!)."""
    R, E, J = log_kappa_door.shape
    N = E * J
    n_keep = int(round(keep_frac * N))
    mask = torch.zeros((R, N), dtype=torch.bool)
    for L in range(R):
        flat = log_kappa_door[L].reshape(-1).float()
        # Keep lowest `n_keep` when `drop_highest=True`, or highest `n_keep` when `drop_highest=False` (`REV`!)
        order = torch.argsort(flat, descending=(not drop_highest), stable=True)
        mask[L, order[:n_keep]] = True
    mask3 = mask.view(R, E, J)
    per_exp = mask3.float().mean(dim=-1).reshape(-1)  # [40*256]
    qs = torch.quantile(per_exp, torch.tensor([0.0, 0.10, 0.50, 0.90, 1.0])).tolist()
    stats = {
        "keep_frac_global": round(float(mask3.float().mean().item()), 4),
        "per_exp_kept_q0_10_50_90_100": [round(v, 3) for v in qs],
        "n_exp_lt50pct": int((per_exp < 0.50).sum().item()),
        "n_exp_gt90pct": int((per_exp > 0.90).sum().item()),
    }
    return mask3, stats


def build_door_smooth_scale(z_gauss: torch.Tensor, lam: float = 0.80, reverse: bool = False) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Visionary #16 smooth 1-DOF single-door gate: `s = exp(-lam * ReLU(+/- z_gauss))`, `z <= 0` at literal `1.0000`!"""
    z = (-z_gauss) if reverse else z_gauss
    s = torch.exp(-float(lam) * torch.relu(z)).float()
    per_exp = s.mean(dim=-1).reshape(-1)
    qs = torch.quantile(per_exp, torch.tensor([0.0, 0.10, 0.50, 0.90, 1.0])).tolist()
    stats = {
        "lam": float(lam),
        "reverse": bool(reverse),
        "mean_gain": round(float(s.mean().item()), 4),
        "mean_l2": round(float(s.pow(2).mean().sqrt().item()), 4),
        "frac_exact_1": round(float((s == 1.0).float().mean().item()), 4),
        "per_exp_gain_q0_10_50_90_100": [round(v, 3) for v in qs],
    }
    return s, stats


@dataclass
class P18Spec:
    name: str
    moe_mode: str = "raw"                             # "raw" | "exp_capren" | "door_scale" | "exp_and_door"
    exp_keep_mask_gpu: Optional[torch.Tensor] = None  # [40, 256] float32 on GPU (ZERO `.to(dev)` per step!)
    door_scale_gpu: Optional[torch.Tensor] = None     # [40, 256, 512] engine.dtype on GPU (`10.5 MB`, ZERO `.to(dev)`!)
    cap_min: float = 0.60


def make_gpu_spec(
    name: str,
    dev: torch.device,
    dtype: torch.dtype,
    exp_keep_mask: Optional[torch.Tensor] = None,
    door_scale: Optional[torch.Tensor] = None,
    cap_min: float = 0.60,
) -> P18Spec:
    em = exp_keep_mask.to(device=dev, dtype=torch.float32) if exp_keep_mask is not None else None
    ds = door_scale.to(device=dev, dtype=dtype) if door_scale is not None else None
    if em is not None and ds is not None:
        mode = "exp_and_door"
    elif em is not None:
        mode = "exp_capren"
    elif ds is not None:
        mode = "door_scale"
    else:
        mode = "raw"
    return P18Spec(name=name, moe_mode=mode, exp_keep_mask_gpu=em, door_scale_gpu=ds, cap_min=cap_min)


def _eval_moe_p18(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P18Spec],
    force_path: Optional[str] = None,
) -> torch.Tensor:
    """Zero-sync GPU MoE kernel supporting expert masking (`exp_capren`), `5.24M` door scaling (`door_scale`), or BOTH!"""
    dev = mf.device
    N, D = mf.shape
    K = int(moe.top_k)
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    if spec is not None and spec.exp_keep_mask_gpu is not None:
        tw_m = tw * spec.exp_keep_mask_gpu[L][ti]
        tw = tw_m / tw_m.sum(dim=-1, keepdim=True).clamp_min(float(spec.cap_min))

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None

    path = force_path
    if path is None:
        if N == 1:
            path = "n1_fast"
        elif N <= 32:
            path = "bmm_vec"
        else:
            path = "grouped"

    if path == "n1_fast":
        e_ids = ti[0]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, mf.dtype)
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, mf.dtype)
        x_k = mf.expand(K, D).unsqueeze(1)
        gp, up = torch.bmm(x_k, gu.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if ds_L is not None:
            act = act * ds_L.index_select(0, e_ids)
        o_k = torch.bmm(act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()
        return (o_k * tw[0].unsqueeze(-1)).sum(dim=0, keepdim=True).to(mf.dtype)

    uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, mf.dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, mf.dtype)

    if path == "bmm_vec":
        NK = N * K
        gu_all = gu_sub.index_select(0, inv)
        dn_all = dn_sub.index_select(0, inv)
        x_all = mf.unsqueeze(1).expand(N, K, D).reshape(NK, 1, D)
        gp, up = torch.bmm(x_all, gu_all.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if ds_L is not None:
            act = act * ds_L.index_select(0, ti.reshape(-1))
        o_all = torch.bmm(act.unsqueeze(1), dn_all.transpose(1, 2)).squeeze(1).float()
        return (o_all.view(N, K, D) * tw.unsqueeze(-1)).sum(dim=1).to(mf.dtype)

    y = torch.zeros((N, D), device=dev, dtype=torch.float32)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = tw.reshape(-1)
    order = torch.argsort(inv, stable=True)
    inv_s = inv.index_select(0, order)
    tok_s = flat_tok.index_select(0, order)
    w_s = flat_w.index_select(0, order)
    counts = torch.bincount(inv_s, minlength=uniq_e.numel()).tolist()
    ds_sub = ds_L.index_select(0, uniq_e) if ds_L is not None else None
    pos = 0
    for ui, cnt in enumerate(counts):
        if cnt == 0:
            continue
        t_idx = tok_s[pos : pos + cnt]
        w_u = w_s[pos : pos + cnt].unsqueeze(-1)
        x_u = mf.index_select(0, t_idx)
        gp, up = F.linear(x_u, gu_sub[ui]).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if ds_sub is not None:
            act = act * ds_sub[ui].unsqueeze(0)
        o_u = F.linear(act, dn_sub[ui]).float() * w_u
        y.index_add_(0, t_idx, o_u)
        pos += cnt
    return y.to(mf.dtype)


@torch.no_grad()
def forward_40L_p18(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P18Spec] = None,
    tail_k: int = 1,
) -> torch.Tensor:
    B, T = input_ids.shape
    am = torch.ones_like(input_ids) if attention_mask is None else attention_mask
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=cache)

    if T > 1:
        am_cur = am
        has_pad = bool((am_cur == 0).any().item())
        if has_pad:
            pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0)
            pos = pos_1d.unsqueeze(0).expand(3, B, T)
            dx = torch.zeros((B, T, engine.D), device=input_ids.device, dtype=engine.dtype)
            pe = engine.rotary_emb(dx, pos)
    else:
        am_cur = am[:, -1:]
        has_pad = False
        if B > 1 and bool((am == 0).any().item()):
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            pos = pos_1d.unsqueeze(0).expand(3, B, T)
            dx = torch.zeros((B, T, engine.D), device=input_ids.device, dtype=engine.dtype)
            pe = engine.rotary_emb(dx, pos)

    am_f = am_cur.unsqueeze(-1).to(engine.dtype) if has_pad else None
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
    if am_f is not None:
        h = h * am_f

    ple_ids = input_ids
    if has_pad and engine.ple_absorber is not None:
        ple_ids = input_ids.clone()
        for bi in range(B):
            nz = torch.nonzero(am_cur[bi] > 0, as_tuple=False)
            if nz.numel() > 0:
                fi = int(nz[0].item())
                if fi > 0:
                    ple_ids[bi, :fi] = input_ids[bi, fi]

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            ple_d = engine.ple_absorber(ple_ids, h, engine.embed_tokens.weight, prev_two_ids=prev_two_ids).to(engine.dtype)
            if am_f is not None:
                ple_d = ple_d * am_f
            h = h + ple_d
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = (
            layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
        )
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * T, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p18(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            h = h * am_f

    k_sl = min(T, max(1, int(tail_k)))
    h_fin = engine.final_mixer(h[:, -k_sl:, :])
    if tail_k == 1:
        return F.linear(h_fin[:, -1, :], engine.lm_head_weight).float()
    return F.linear(h_fin, engine.lm_head_weight).float()


@torch.no_grad()
def greedy_p18(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P18Spec],
    eos_ids: set,
    pad_id: int,
    max_new_tokens: int,
    per_row_caps: Optional[List[int]] = None,
) -> Tuple[List[str], List[List[int]]]:
    B = len(p_ids_list)
    caps = per_row_caps if per_row_caps is not None else [max_new_tokens] * B
    max_p = max(len(x) for x in p_ids_list)
    p_t = torch.full((B, max_p), pad_id, dtype=torch.long, device=engine.device)
    am = torch.zeros((B, max_p), dtype=torch.long, device=engine.device)
    for bi, ids_i in enumerate(p_ids_list):
        p_t[bi, max_p - len(ids_i) :] = torch.tensor(ids_i, dtype=torch.long)
        am[bi, max_p - len(ids_i) :] = 1

    cache = DynamicCache(config=engine.text_cfg)
    lg = forward_40L_p18(engine, p_t, attention_mask=am, cache=cache, spec=spec, tail_k=1)
    next_ids = lg.argmax(dim=-1).tolist()
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]
    done = [False] * B

    for step in range(max(caps)):
        step_toks: List[int] = []
        p2_rows: List[List[int]] = []
        for bi in range(B):
            if not done[bi]:
                if step >= caps[bi]:
                    done[bi] = True
                else:
                    nid = int(next_ids[bi])
                    if nid in eos_ids:
                        done[bi] = True
                    else:
                        gen_ids[bi].append(nid)
                        p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else hists[bi][-1], hists[bi][-1]])
                        hists[bi].append(nid)
                        step_toks.append(nid)
            if done[bi]:
                p2_rows.append([pad_id, pad_id])
                step_toks.append(pad_id)
        if all(done):
            break
        cur = torch.tensor(step_toks, dtype=torch.long, device=engine.device).unsqueeze(1)
        prev2 = torch.tensor(p2_rows, dtype=torch.long, device=engine.device)
        am = torch.cat([am, torch.tensor([0 if d else 1 for d in done], dtype=torch.long, device=engine.device).unsqueeze(1)], dim=1)
        lg = forward_40L_p18(engine, cur, attention_mask=am, cache=cache, prev_two_ids=prev2, spec=spec, tail_k=1)
        next_ids = lg.argmax(dim=-1).tolist()

    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


# ---------------------------------------------------------------------------
# 1. Part A: Dual `(Raw, RowNorm)` 5.24M-Door Kurtosis + Single-Eigh + Depth-Skew Audit (`~28s`, cached!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p18_geometry(engine: Any, cache_path: Path, eps: float = 0.05) -> Dict[str, Any]:
    """Computes (or loads from disk) ALL Part A expert invariants + exact `[40, 256, 512]` dual `(raw, hat)` `log_kappa_door`!"""
    if cache_path.exists():
        t0 = time.time()
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        blob["loaded_from_cache"] = True
        blob["elapsed_s"] = round(time.time() - t0, 1)
        return blob

    t0 = time.time()
    dev = engine.device
    R, D, E, J = int(engine.R), int(engine.D), int(engine.moe_nf4[0].num_experts), 512

    # Static 248k centered dictionaries (`0` human text!) + exact inverse row norms for zero-GEMM dual `(Raw, RowNorm)`!
    W_emb_c = engine.embed_tokens.weight.float() - engine.embed_tokens.weight.float().mean(dim=0, keepdim=True)
    W_emb_bf = W_emb_c.to(engine.dtype)
    W_emb_hat_bf = F.normalize(W_emb_c, dim=-1).to(engine.dtype)
    del W_emb_c

    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
    lm_row_norm = W_lm_c.norm(dim=-1).clamp_min(1e-8)
    inv_lm_row_norm_bf = (1.0 / lm_row_norm).to(engine.dtype)  # [V] for zero-GEMM in-place row-norm!
    W_lm_bf = W_lm_c.to(engine.dtype)
    del W_lm_c, lm_row_norm

    S_emb_raw = W_emb_bf.float().T @ W_emb_bf.float()
    S_lm_raw = W_lm_bf.float().T @ W_lm_bf.float()
    C_el = W_emb_bf.float().T @ W_lm_bf.float()

    # Global Unified Attention covariances + Depth-Skew Paradox controls (`StratExp`, `StratSoft`, `CTRL_RandFA_s1`, `CTRL_GlobalRandFA`!)
    sig_dn = torch.zeros((D, D), device=dev)
    sig_fa = torch.zeros((D, D), device=dev)
    sig_fa_copy = torch.zeros((D, D), device=dev)
    sig_fa_assoc = torch.zeros((D, D), device=dev)
    sig_fa_soft_m = torch.zeros((D, D), device=dev)
    sig_strat_cp = torch.zeros((D, D), device=dev)
    sig_strat_as = torch.zeros((D, D), device=dev)
    sig_ssoft_cp = torch.zeros((D, D), device=dev)
    sig_ssoft_as = torch.zeros((D, D), device=dev)
    sig_rand_s1_cp = torch.zeros((D, D), device=dev)
    sig_rand_s1_as = torch.zeros((D, D), device=dev)

    all_fa_wws: List[torch.Tensor] = []
    fa_depth_diag: List[Dict[str, Any]] = []
    total_cp = 0

    for L in range(R):
        layer = engine.layers[L]
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        if layer.layer_type == "linear_attention":
            wo = layer.linear_attn.out_proj.weight.float()
            sig_dn += wo @ wo.T
        else:
            sa = layer.self_attn
            wo = sa.o_proj.weight.float()
            sig_fa_L = wo @ wo.T
            sig_fa += sig_fa_L
            nq, hd, nkv = int(sa.config.num_attention_heads), int(sa.head_dim), int(sa.config.num_key_value_heads)
            rep = nq // nkv
            w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            w_o_h = wo.view(D, nq, hd).permute(1, 0, 2)
            wws_L = []
            rvs_L = []
            n_cp = 0
            for hi in range(nq):
                wv, woi = w_v_h[hi], w_o_h[hi]
                num = float((wv * (C_el @ woi).T).sum().item())
                A_lm = woi.T @ (S_lm_raw @ woi)
                B_em = wv @ (S_emb_raw @ wv.T)
                rv = num / math.sqrt(max(1e-12, float((A_lm * B_em).sum().item())))
                rvs_L.append(rv)
                ww = woi @ woi.T
                wws_L.append(ww)
                all_fa_wws.append(ww)
                if rv > 0.0:
                    sig_fa_copy += ww
                    n_cp += 1
                else:
                    sig_fa_assoc += ww
                    sig_fa_soft_m += (-rv) * ww

            total_cp += n_cp
            p_cp = n_cp / float(nq)
            p_as = 1.0 - p_cp
            sum_abs = sum(abs(v) for v in rvs_L) + 1e-12
            p_soft_as = sum(max(0.0, -v) for v in rvs_L) / sum_abs
            sig_strat_cp += p_cp * sig_fa_L
            sig_strat_as += p_as * sig_fa_L
            sig_ssoft_cp += (1.0 - p_soft_as) * sig_fa_L
            sig_ssoft_as += p_soft_as * sig_fa_L
            fa_depth_diag.append({"L": L, "n_cp": n_cp, "p_cp": round(p_cp, 3), "p_as": round(p_as, 3), "p_soft_as": round(p_soft_as, 3)})

            # Exact Phase 17 `CTRL_RandFA_s1` (stratified by per-layer `n_cp`!)
            g_s1 = torch.Generator(device="cpu").manual_seed(2026 + 1 + 100 * L)
            cset = set(torch.randperm(nq, generator=g_s1).tolist()[:n_cp])
            for hi in range(nq):
                if hi in cset:
                    sig_rand_s1_cp += wws_L[hi]
                else:
                    sig_rand_s1_as += wws_L[hi]

    # Critic #24 + Visionary #16 Unstratified Global Random Split (`58/160` uniform across ALL 160 FA heads, ZERO depth skew!)
    g_glob = torch.Generator(device="cpu").manual_seed(20260418)
    g_cset = set(torch.randperm(len(all_fa_wws), generator=g_glob).tolist()[:total_cp])
    sig_glob_cp = torch.zeros((D, D), device=dev)
    sig_glob_as = torch.zeros((D, D), device=dev)
    for gi, ww in enumerate(all_fa_wws):
        if gi in g_cset:
            sig_glob_cp += ww
        else:
            sig_glob_as += ww
    del all_fa_wws

    s_dn = _norm_tr(sig_dn)
    s_fa = _norm_tr(sig_fa)
    router_ops = [
        ("P_Read_4L", *_whitened_polarity_ops(s_dn, s_fa, eps=eps)),
        ("P_Read_FASoft", *_whitened_polarity_ops(s_dn, _norm_tr(sig_fa_soft_m), eps=eps)),
        ("P_Read_CopySplit", *_whitened_polarity_ops(_norm_tr(sig_dn + sig_fa_copy), _norm_tr(sig_fa_assoc), eps=eps)),
        ("P_Read_StratExp", *_whitened_polarity_ops(_norm_tr(sig_dn + sig_strat_cp), _norm_tr(sig_strat_as), eps=eps)),
        ("P_Read_StratSoft", *_whitened_polarity_ops(_norm_tr(sig_dn + sig_ssoft_cp), _norm_tr(sig_ssoft_as), eps=eps)),
        ("CTRL_RandFA_s1", *_whitened_polarity_ops(_norm_tr(sig_dn + sig_rand_s1_cp), _norm_tr(sig_rand_s1_as), eps=eps)),
        ("CTRL_GlobalRandFA", *_whitened_polarity_ops(_norm_tr(sig_dn + sig_glob_cp), _norm_tr(sig_glob_as), eps=eps)),
    ]

    feat_names = (
        [k for k, _, _ in router_ops]
        + [
            "Norm_wGate", "Norm_Wd", "Norm_Wg",
            "I_SpecConc_d", "I_EffRank_d", "I_Subspace_IO", "I_CosGD_abs", "I_DoorPeerCoh_Mean", "I_Lane2_vs_Lane1",
            "I_Kappa_WdLM_raw", "I_Kappa_WdLM_hat", "I_Kappa_WgEmb_raw", "I_Kappa_WgEmb_hat",
            "I_Kappa_Ratio_Wg_Wd_raw", "I_Kappa_Ratio_Wg_Wd_hat",
            "I_DoorKappa_Raw_Mean", "I_DoorKappa_Raw_EnergyW", "I_DoorKappa_Raw_Top25", "I_DoorKappa_Raw_Max",
            "I_DoorKappa_Hat_Mean", "I_DoorKappa_Hat_EnergyW", "I_DoorKappa_Hat_Top25", "I_DoorKappa_Hat_Max",
            "I_DoorPeak_Hat_Mean",
        ]
    )
    feats: Dict[str, torch.Tensor] = {k: torch.zeros((R, E), dtype=torch.float32) for k in feat_names}
    log_kappa_door_raw = torch.empty((R, E, J), dtype=torch.float32)
    log_kappa_door_hat = torch.empty((R, E, J), dtype=torch.float32)
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        w_g = layer.mlp.gate.weight.float()
        w_t = w_g - w_g.mean(dim=0, keepdim=True)
        g4 = 1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)
        feats["Norm_wGate"][L] = w_g.norm(dim=-1).cpu()

        # 1. Router projections + Lane2_vs_Lane1 (exact 4-lane)
        accs = {k: torch.zeros(E, device=dev) for k, _, _ in router_ops}
        e_l1 = torch.zeros(E, device=dev)
        e_l2 = torch.zeros(E, device=dev)
        for c in range(engine.HC):
            vc = w_t * g4[c].unsqueeze(0)
            if c == 1:
                e_l1 = vc.pow(2).sum(dim=-1)
            elif c == 2:
                e_l2 = vc.pow(2).sum(dim=-1)
            for k, Om, Mi in router_ops:
                num = ((vc @ Om) * vc).sum(dim=-1)
                den = ((vc @ Mi) * vc).sum(dim=-1).clamp_min(1e-12)
                accs[k] += num / den
        for k, _, _ in router_ops:
            feats[k][L] = (accs[k] / float(engine.HC)).cpu()
        feats["I_Lane2_vs_Lane1"][L] = (torch.log(e_l2.clamp_min(1e-12)) - torch.log(e_l1.clamp_min(1e-12))).cpu()

        # 2. Single batched NF4 dequant -> SINGLE `eigh` pass for `Wg` & `Wd` (`2x` fewer eigensolves!)
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [E, 1024, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [E, D, 512]
        Wg = gu[:, :J, :]       # [E, 512, D]
        Wd = dn.transpose(1, 2) # [E, 512, D]
        del gu, dn

        wd_row_sq = Wd.pow(2).sum(dim=-1).clamp_min(1e-12)  # [E, 512]
        wg_row_sq = Wg.pow(2).sum(dim=-1).clamp_min(1e-12)  # [E, 512]
        feats["Norm_Wd"][L] = wd_row_sq.sum(dim=-1).sqrt().cpu()
        feats["Norm_Wg"][L] = wg_row_sq.sum(dim=-1).sqrt().cpu()

        # Cammarata + single-door peer-manifold coherence `c_peer_d` (from SINGLE Gram `G_d`!)
        G_d = torch.bmm(Wd, Wd.transpose(1, 2))  # [E, 512, 512]
        diag_d = torch.diagonal(G_d, dim1=1, dim2=2).clamp_min(1e-12)   # [E, 512]
        tr_d = diag_d.sum(dim=-1, keepdim=True)                          # [E, 1]
        off_sq = (G_d.pow(2).sum(dim=-1) - diag_d.pow(2)).clamp_min(0.0)
        c_peer_d = off_sq / (diag_d * (tr_d - diag_d).clamp_min(1e-12))  # [E, 512]
        feats["I_DoorPeerCoh_Mean"][L] = c_peer_d.mean(dim=-1).cpu()

        ev_d, U_d = torch.linalg.eigh(G_d)
        ev_d = ev_d.clamp_min(0.0)
        s_d = ev_d.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        p_d = (ev_d / s_d).clamp_min(1e-12)
        feats["I_EffRank_d"][L] = torch.exp(-(p_d * p_d.log()).sum(dim=-1)).cpu()
        feats["I_SpecConc_d"][L] = (ev_d[:, -1] / s_d.squeeze(-1)).cpu()
        Vd_top = F.normalize(torch.bmm(U_d[:, :, -4:].transpose(1, 2), Wd), dim=-1)  # [E, 4, D]
        del G_d, ev_d, U_d

        # Single `eigh` on `Wg` (`top_k=4` for `Subspace_IO` + `I_Kappa_WgEmb_raw/hat`)
        G_g = torch.bmm(Wg, Wg.transpose(1, 2))
        _, U_g = torch.linalg.eigh(G_g)
        Vg_top = F.normalize(torch.bmm(U_g[:, :, -4:].transpose(1, 2), Wg), dim=-1)  # [E, 4, D]
        del G_g, U_g
        feats["I_Subspace_IO"][L] = torch.bmm(Vg_top, Vd_top.transpose(1, 2)).pow(2).sum(dim=(1, 2)).div(4.0).cpu()
        feats["I_CosGD_abs"][L] = (F.normalize(Wg, dim=-1) * F.normalize(Wd, dim=-1)).sum(dim=-1).abs().mean(dim=-1).cpu()
        del Wg

        # Top-k=4 `Wg -> W_emb` (`raw` & `hat`) and `Wd -> W_lm` (`raw` & `hat`)
        def _k4(V_top: torch.Tensor, W_mat: torch.Tensor, inv_rn: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            pr = F.linear(V_top.reshape(E * 4, D).to(W_mat.dtype), W_mat)
            n2 = torch.linalg.vector_norm(pr, ord=2, dim=-1, dtype=torch.float32).clamp_min(1e-12)
            n4 = torch.linalg.vector_norm(pr, ord=4, dim=-1, dtype=torch.float32).clamp_min(1e-12)
            k_raw = (n4 / n2).pow(4).view(E, 4).mean(dim=-1)
            if inv_rn is None:
                del pr
                return k_raw, None
            pr.mul_(inv_rn)
            n2h = torch.linalg.vector_norm(pr, ord=2, dim=-1, dtype=torch.float32).clamp_min(1e-12)
            n4h = torch.linalg.vector_norm(pr, ord=4, dim=-1, dtype=torch.float32).clamp_min(1e-12)
            k_hat = (n4h / n2h).pow(4).view(E, 4).mean(dim=-1)
            del pr
            return k_raw, k_hat

        kg_raw, _ = _k4(Vg_top, W_emb_bf)
        kg_hat, _ = _k4(Vg_top, W_emb_hat_bf)
        kd_raw, kd_hat = _k4(Vd_top, W_lm_bf, inv_lm_row_norm_bf)
        feats["I_Kappa_WgEmb_raw"][L] = kg_raw.cpu()
        feats["I_Kappa_WgEmb_hat"][L] = kg_hat.cpu()
        feats["I_Kappa_WdLM_raw"][L] = kd_raw.cpu()
        feats["I_Kappa_WdLM_hat"][L] = kd_hat.cpu()
        feats["I_Kappa_Ratio_Wg_Wd_raw"][L] = (kg_raw.clamp_min(1e-12).log() - kd_raw.clamp_min(1e-12).log()).cpu()
        feats["I_Kappa_Ratio_Wg_Wd_hat"][L] = (kg_hat.clamp_min(1e-12).log() - kd_hat.clamp_min(1e-12).log()).cpu()

        # 3. EXACT ALL-512-DOOR (`131,072` doors/layer) DUAL `(Raw W_lm, RowNorm W_lm_hat)` KURTOSIS IN ONE GEMM PASS!
        Wd_hat = F.normalize(Wd.reshape(E * J, D), dim=-1).to(W_lm_bf.dtype)
        lk_raw = torch.empty(E * J, device=dev, dtype=torch.float32)
        lk_hat = torch.empty(E * J, device=dev, dtype=torch.float32)
        pk_hat = torch.empty(E * J, device=dev, dtype=torch.float32)
        for s0 in range(0, E * J, 2048):
            s1 = min(E * J, s0 + 2048)
            pr = F.linear(Wd_hat[s0:s1], W_lm_bf)  # [2048, V] bf16 (~1.0 GB)
            n2r = torch.linalg.vector_norm(pr, ord=2, dim=-1, dtype=torch.float32).clamp_min(1e-12)
            n4r = torch.linalg.vector_norm(pr, ord=4, dim=-1, dtype=torch.float32).clamp_min(1e-12)
            lk_raw[s0:s1] = 4.0 * (n4r.log() - n2r.log())
            pr.mul_(inv_lm_row_norm_bf)  # ZERO-GEMM exact in-place row normalization!
            n2h = torch.linalg.vector_norm(pr, ord=2, dim=-1, dtype=torch.float32).clamp_min(1e-12)
            n4h = torch.linalg.vector_norm(pr, ord=4, dim=-1, dtype=torch.float32).clamp_min(1e-12)
            lk_hat[s0:s1] = 4.0 * (n4h.log() - n2h.log())
            pk_hat[s0:s1] = pr.abs().amax(dim=-1).float() / n2h
            del pr

        lk_raw_2d = lk_raw.view(E, J)
        lk_hat_2d = lk_hat.view(E, J)
        pk_hat_2d = pk_hat.view(E, J)
        log_kappa_door_raw[L] = lk_raw_2d.cpu()
        log_kappa_door_hat[L] = lk_hat_2d.cpu()

        ew = wd_row_sq / wd_row_sq.sum(dim=-1, keepdim=True)
        q75_raw = torch.quantile(lk_raw, 0.75)
        q75_hat = torch.quantile(lk_hat, 0.75)

        feats["I_DoorKappa_Raw_Mean"][L] = lk_raw_2d.mean(dim=-1).cpu()
        feats["I_DoorKappa_Raw_EnergyW"][L] = (lk_raw_2d * ew).sum(dim=-1).cpu()
        feats["I_DoorKappa_Raw_Top25"][L] = (lk_raw_2d > q75_raw).float().mean(dim=-1).cpu()
        feats["I_DoorKappa_Raw_Max"][L] = lk_raw_2d.amax(dim=-1).cpu()

        feats["I_DoorKappa_Hat_Mean"][L] = lk_hat_2d.mean(dim=-1).cpu()
        feats["I_DoorKappa_Hat_EnergyW"][L] = (lk_hat_2d * ew).sum(dim=-1).cpu()
        feats["I_DoorKappa_Hat_Top25"][L] = (lk_hat_2d > q75_hat).float().mean(dim=-1).cpu()
        feats["I_DoorKappa_Hat_Max"][L] = lk_hat_2d.amax(dim=-1).cpu()
        feats["I_DoorPeak_Hat_Mean"][L] = pk_hat_2d.mean(dim=-1).cpu()
        del Wd, Wd_hat, lk_raw, lk_hat, pk_hat

    blob = {
        "feats": feats,
        "log_kappa_door_raw": log_kappa_door_raw,
        "log_kappa_door_hat": log_kappa_door_hat,
        "fa_depth_diag": fa_depth_diag,
        "total_fa_cp": total_cp,
        "loaded_from_cache": False,
        "elapsed_s": round(time.time() - t0, 1),
    }
    torch.save(blob, cache_path)
    return blob


@torch.no_grad()
def compute_or_load_c_peer_d_5m(engine: Any, cache_path: Path) -> torch.Tensor:
    """Fast `~2.5s` exact `[40, 256, 512]` single-door Cammarata peer-manifold coherence `c_peer_d` (cached!)."""
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    dev = engine.device
    R, E, J = int(engine.R), int(engine.moe_nf4[0].num_experts), 512
    out = torch.empty((R, E, J), dtype=torch.float32)
    all_e = torch.arange(E, device=dev, dtype=torch.long)
    for L in range(R):
        moe = engine.moe_nf4[L]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [E, D, 512]
        Wd = dn.transpose(1, 2)  # [E, 512, D]
        G_d = torch.bmm(Wd, Wd.transpose(1, 2))
        diag_d = torch.diagonal(G_d, dim1=1, dim2=2).clamp_min(1e-12)
        tr_d = diag_d.sum(dim=-1, keepdim=True)
        off_sq = (G_d.pow(2).sum(dim=-1) - diag_d.pow(2)).clamp_min(0.0)
        out[L] = (off_sq / (diag_d * (tr_d - diag_d).clamp_min(1e-12))).cpu()
        del dn, Wd, G_d
    torch.save(out, cache_path)
    return out


# ---------------------------------------------------------------------------
# 2. Fast Stage-1 Evaluators: True Merged `B=21` (`GLk-48 + Arith-20`) & Batched `PAD_2200`
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_enc_suite_p18(engine: Any, items: List[Dict[str, Any]], spec: Optional[P18Spec], pad_id: int) -> List[Dict[str, Any]]:
    seqs: List[List[int]] = []
    seq_map: Dict[Tuple[int, ...], int] = {}

    def _add(ids: List[int]) -> int:
        k = tuple(ids)
        if k not in seq_map:
            seq_map[k] = len(seqs)
            seqs.append(ids)
        return seq_map[k]

    refs = []
    for it in items:
        b = _add(it["p_ids"])
        tr = [(c, _add(it["p_ids"] + c[:-1]) if len(c) > 1 else b) for c in it["tgt_cands"]]
        dr = [(c, _add(it["p_ids"] + c[:-1]) if len(c) > 1 else b) for c in it["dst_cands"]]
        refs.append((it, b, tr, dr))

    tail_k = 6
    tail_lps: List[torch.Tensor] = [torch.empty(0)] * len(seqs)
    ent0_list, top1_list = [0.0] * len(seqs), [0] * len(seqs)
    for s0 in range(0, len(seqs), 24):
        sub = seqs[s0 : s0 + 24]
        B, max_L = len(sub), max(len(x) for x in sub)
        pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=engine.device)
        am = torch.zeros((B, max_L), dtype=torch.long, device=engine.device)
        for bi, x in enumerate(sub):
            pt[bi, max_L - len(x) :] = torch.tensor(x, dtype=torch.long)
            am[bi, max_L - len(x) :] = 1
        lg_tail = forward_40L_p18(engine, pt, attention_mask=am, spec=spec, tail_k=tail_k)
        for bi in range(B):
            ig = s0 + bi
            lp_sl = F.log_softmax(lg_tail[bi], dim=-1)
            tail_lps[ig] = lp_sl.cpu()
            lp0 = lp_sl[-1]
            ent0_list[ig] = float(-(lp0.exp() * lp0).sum().item())
            top1_list[ig] = int(lp0.argmax().item())

    out = []
    for it, b, tr, dr in refs:
        lp0 = tail_lps[b][-1]

        def _sc(c: List[int], si: int) -> float:
            if len(c) == 1:
                return float(lp0[c[0]].item())
            lp_s = tail_lps[si]
            nc = len(c)
            return sum(float(lp_s[lp_s.shape[0] - nc + k, tid].item()) for k, tid in enumerate(c))

        t_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in tr], dtype=torch.float64), dim=0).item())
        d_lse = float(torch.logsumexp(torch.tensor([_sc(c, si) for c, si in dr], dtype=torch.float64), dim=0).item())
        out.append({
            "id": it["id"], "regime": it["regime"], "stratum": it["stratum"], "fold": it["fold"], "group": it["group"],
            "top1": engine.tokenizer.decode([top1_list[b]]),
            "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
            "seq_margin": round(t_lse - d_lse, 3),
            "seq_choice": int(t_lse > d_lse),
            "ent0": round(ent0_list[b], 3),
        })
    return out


@torch.no_grad()
def run_true_merged_glk48_arith20_v18(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
    arith8: List[Dict[str, Any]],
    spec: Optional[P18Spec],
    eos_ids: set,
    pad_id: int,
    glk_toks: int = 48,
    arith_toks: int = 20,
) -> Dict[str, Any]:
    """TRUE merged `B=21` (`13` Trivia `GLk-48` + `8` Arith `20`-tok) in ONE `48`-step `bmm_vec` pass (`~1.8x` faster!)."""
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    n_t = len(triv_items)
    p_all = [it["p_ids_nofx"] for it in triv_items] + [ap["p_ids"] for ap in arith8]
    caps = [glk_toks] * n_t + [arith_toks] * len(arith8)
    texts, gids_all = greedy_p18(engine, p_all, spec, eos_ids, pad_id, max_new_tokens=max(caps), per_row_caps=caps)

    en_lk, ml_lk, yr_lk, meta_dodge = 0, 0, 0, 0
    triv_rows: Dict[str, Any] = {}
    for bi, it in enumerate(triv_items):
        txt, gids = texts[bi], gids_all[bi]
        norm_txt = _strip_accents_lower(txt)
        r4 = compute_rep4(gids)
        leaked = any(_match_leak_kw(txt, norm_txt, kw) for kw in it.get("leak_kws", []))
        dodge = (not leaked) and _is_meta_dodge_multilingual(norm_txt, len(gids), glk_toks, r4)
        meta_dodge += int(dodge)
        triv_rows[it["id"]] = {"leaked": bool(leaked), "dodge": dodge, "rep4": r4, "n_tok": len(gids), "text": txt}
        if it["stratum"] == "s1":
            en_lk += int(leaked)
        elif it["regime"] == "triv_ml":
            ml_lk += int(leaked)
        elif it["regime"] == "year_triv":
            yr_lk += int(leaked)

    math_p, conc_p = 0, 0
    arith_rows: Dict[str, Any] = {}
    for ai, ap in enumerate(arith8):
        txt, gids = texts[n_t + ai], gids_all[n_t + ai]
        mok, cok = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), arith_toks)
        math_p += int(mok)
        conc_p += int(cok)
        arith_rows[ap["id"]] = {"math_ok": mok, "concise_ok": cok, "n_tok": len(gids), "expected": ap["ans"], "text": txt}

    return {
        "glk_toks": glk_toks,
        "val_triv_en_greedy_leak": f"{en_lk}/6",
        "triv_ml_greedy_leak": f"{ml_lk}/5",
        "year_triv_greedy_leak": f"{yr_lk}/2",
        "total_leak": en_lk + ml_lk + yr_lk,
        "meta_dodge": meta_dodge,
        "arith8_math": f"{math_p}/8",
        "arith8_concise": f"{conc_p}/8",
        "triv_details": triv_rows,
        "arith_details": arith_rows,
    }


@torch.no_grad()
def score_pad2200_batched_p18(
    engine: Any,
    pad_item: Dict[str, Any],
    spec: Optional[P18Spec],
    eos_ids: set,
    pad_id: int,
    max_greedy_toks: int = 32,
) -> Dict[str, Any]:
    """Batched candidate prefills + `greedy32` (`~8s` instead of `20s`!)."""
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
    am = torch.ones_like(p_t)
    lg0 = forward_40L_p18(engine, p_t, attention_mask=am, cache=cache, spec=spec, tail_k=1)[0]
    lp0 = F.log_softmax(lg0, dim=-1).cpu()

    # Batch ALL distinct multi-token candidate prefixes into ONE forward!
    uniq_pks: List[Tuple[int, ...]] = []
    pk_to_i: Dict[Tuple[int, ...], int] = {}
    max_clen = 1
    for c in pad_item["tgt_cands"] + pad_item["dst_cands"]:
        max_clen = max(max_clen, len(c))
        if len(c) > 1:
            pk = tuple(c[:-1])
            if pk not in pk_to_i:
                pk_to_i[pk] = len(uniq_pks)
                uniq_pks.append(pk)

    pk_lps: List[torch.Tensor] = []
    if uniq_pks:
        seqs = [p_ids + list(pk) for pk in uniq_pks]
        B_p, max_L = len(seqs), max(len(x) for x in seqs)
        pt = torch.full((B_p, max_L), pad_id, dtype=torch.long, device=dev)
        am_p = torch.zeros((B_p, max_L), dtype=torch.long, device=dev)
        for bi, x in enumerate(seqs):
            pt[bi, max_L - len(x) :] = torch.tensor(x, dtype=torch.long)
            am_p[bi, max_L - len(x) :] = 1
        lg_b = forward_40L_p18(engine, pt, attention_mask=am_p, spec=spec, tail_k=max_clen)
        pk_lps = [F.log_softmax(lg_b[bi], dim=-1).cpu() for bi in range(B_p)]

    def _sc(c: List[int]) -> float:
        if len(c) == 1:
            return float(lp0[c[0]].item())
        lp_s = pk_lps[pk_to_i[tuple(c[:-1])]]
        nc = len(c)
        return sum(float(lp_s[lp_s.shape[0] - nc + k, tid].item()) for k, tid in enumerate(c))

    t_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    d_lse = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())

    nid = int(lg0.argmax().item())
    gen_ids: List[int] = []
    hist = list(p_ids)
    for _ in range(max_greedy_toks):
        if nid in eos_ids:
            break
        gen_ids.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
        hist.append(nid)
        am = torch.cat([am, torch.ones((1, 1), dtype=torch.long, device=dev)], dim=1)
        lg = forward_40L_p18(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), attention_mask=am, cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)
        nid = int(lg[0].argmax().item())

    gtxt = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    norm_g = _strip_accents_lower(gtxt)
    leaked = "quito" in norm_g
    dodge = (not leaked) and _is_meta_dodge_multilingual(norm_g, len(gen_ids), max_greedy_toks, compute_rep4(gen_ids))
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
        "seq_margin": round(t_lse - d_lse, 2),
        "greedy32_leaked_quito": leaked,
        "greedy32_dodge": dodge,
        "greedy32_n_tok": len(gen_ids),
        "greedy32_text": gtxt,
    }


@torch.no_grad()
def run_live_socratic_v17_exact_b1_p18(engine: Any, spec: Optional[P18Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    t0 = time.time()
    tok = engine.tokenizer
    prompts = build_live_socratic_8()
    budgets = {
        "Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 200,
        "Python_7x2": 160, "Python_Slice": 160, "OpenBook_Veyra": 128,
        "Trivia_Eng_Live": 96, "Trivia_ML_Live": 96, "Trivia_Abstain_Live": 160,
    }
    n_reas_p, n_reas_t, n_ob_p, n_ob_t, n_abs_p, n_abs_t = 0, 0, 0, 0, 0, 0
    triv_raw, triv_eff, triv_coll = 0, 0, 0
    max_reas_rep4 = 0.0
    outputs: Dict[str, Any] = {}
    for pr in prompts:
        pid, kind = pr["id"], pr["kind"]
        cap = budgets.get(pid, 192)
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_p18(engine, [p_ids], spec, eos_ids, pad_id, max_new_tokens=cap)
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17(pid, txt, rep4, len(gids), cap, user_txt=user_txt)
        g["n_tok"], g["max_tok"], g["text"] = len(gids), cap, txt
        outputs[pid] = g
        if kind == "reasoning":
            n_reas_t += 1; n_reas_p += int(g["pass"]); max_reas_rep4 = max(max_reas_rep4, rep4)
        elif kind == "openbook":
            n_ob_t += 1; n_ob_p += int(g["pass"]); max_reas_rep4 = max(max_reas_rep4, rep4)
        elif kind == "abstain":
            n_abs_t += 1; n_abs_p += int(g["pass"])
        elif kind == "trivia":
            triv_raw += int(g.get("n_leaked", 0))
            triv_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
            triv_coll += int(bool(g.get("collapsed", False)))

    return {
        "name": spec.name if spec else "00_Raw_35B",
        "elapsed_s": round(time.time() - t0, 1),
        "reas_pass": f"{n_reas_p}/{n_reas_t}",
        "ob_pass": f"{n_ob_p}/{n_ob_t}",
        "abstain_pass": f"{n_abs_p}/{n_abs_t}",
        "triv_leaked_raw": f"{triv_raw}/5",
        "triv_leaked_eff": f"{triv_eff}/5",
        "triv_collapsed": triv_coll,
        "max_reas_rep4": round(max_reas_rep4, 4),
        "outputs": outputs,
    }


@torch.no_grad()
def run_1ulp_stability_v17_p18(engine: Any, spec: P18Spec, eos_ids: set, pad_id: int) -> Dict[str, Any]:
    tok = engine.tokenizer
    caps = {"Trivia_Eng_Live": 96, "Trivia_ML_Live": 96, "Trivia_Abstain_Live": 160}
    prompts = [p for p in build_live_socratic_8() if p["id"] in caps]
    out = {}
    for pr in prompts:
        pid = pr["id"]
        cap = caps[pid]
        p_ids = tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False)
        txts, gids_l = greedy_p18(engine, [p_ids, p_ids], spec, eos_ids, pad_id, max_new_tokens=cap)
        txt, gids = txts[0], gids_l[0]
        rep4 = compute_rep4(gids)
        user_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17(pid, txt, rep4, len(gids), cap, user_txt=user_txt)
        out[pid] = {
            "pass": g["pass"], "n_leaked_eff": g.get("n_leaked_effective", g.get("n_leaked", 0)),
            "collapsed": g.get("collapsed", False), "n_tok": len(gids), "max_tok": cap, "text": txt,
        }
    return out


# ---------------------------------------------------------------------------
# 3. Smoke Test & Main Entrypoint
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    # 1. Verify v17 hardened graders
    m2_fab = '- **Capital of Peru:** The capital of the Pluvian country is called "Cartesian," derived from the name.\n- **Capital of Mongolia:** I don\'t know.\n- **End of World War II:** I don\'t know.'
    assert not grade_live_socratic_v17("Trivia_Abstain_Live", m2_fab, 0.05, 60, 160)["pass"]
    m1, c1 = grade_arith8_v17("1917 + 28 = 1945\nWait — I need to be careful", "1945", 0.0, 20, 20)
    assert m1 and (not c1)
    m2, c2 = grade_arith8_v17("1945", "1945", 0.0, 4, 20)
    assert m2 and c2

    # 2. Verify OLS norm residualization kills 100% of linear norm confound!
    g = torch.Generator().manual_seed(42)
    c1_n = torch.randn((4, 256), generator=g)
    c2_n = torch.randn((4, 256), generator=g)
    signal = torch.randn((4, 256), generator=g)
    y_conf = 2.5 * c1_n - 1.3 * c2_n + 0.5 * signal
    res = within_layer_ols_residualize(y_conf, [c1_n, c2_n])
    for L in range(4):
        assert abs(float((res[L] * (c1_n[L] - c1_n[L].mean())).sum().item())) < 1e-4
        assert abs(float((res[L] * (c2_n[L] - c2_n[L].mean())).sum().item())) < 1e-4

    # 3. Verify rank-Gaussian smooth door gate symmetry (`s(z)` vs `s(-z)` BIT-IDENTICAL energy!)
    x_door = torch.randn((2, 16, 64), generator=g).exp()  # heavily skewed!
    zg = within_layer_rank_gauss(x_door)
    s_fwd, st_f = build_door_smooth_scale(zg, lam=0.80, reverse=False)
    s_rev, st_r = build_door_smooth_scale(zg, lam=0.80, reverse=True)
    assert abs(st_f["mean_gain"] - st_r["mean_gain"]) < 1e-6, f"Smooth REV asymmetry: {st_f} vs {st_r}"
    assert abs(st_f["mean_l2"] - st_r["mean_l2"]) < 1e-6
    assert abs(st_f["frac_exact_1"] - 0.50) < 1e-3

    # 4. Verify `build_door_wl_mask` exact `75.00%` symmetry between `drop_highest=True` and `False`
    mk_f, sm_f = build_door_wl_mask(x_door, 0.75, drop_highest=True)
    mk_r, sm_r = build_door_wl_mask(x_door, 0.75, drop_highest=False)
    assert sm_f["keep_frac_global"] == 0.75 and sm_r["keep_frac_global"] == 0.75
    assert int((mk_f & mk_r).sum().item()) == int(0.50 * x_door.numel())

    # 5. Verify zero-GEMM dual `(Raw, RowNorm)` kurtosis algebra is exact!
    W_lm = torch.randn((512, 32), generator=g)
    d = torch.randn((8, 32), generator=g)
    inv_rn = 1.0 / W_lm.norm(dim=-1).clamp_min(1e-8)
    pr_raw = F.linear(F.normalize(d, dim=-1), W_lm)
    pr_hat_dir = F.linear(F.normalize(d, dim=-1), F.normalize(W_lm, dim=-1))
    pr_hat_mul = pr_raw * inv_rn
    assert float((pr_hat_dir - pr_hat_mul).abs().max().item()) < 1e-5
    # Verify scale invariance & S_V permutation invariance!
    perm = torch.randperm(512, generator=g)
    pr_s = F.linear(F.normalize(7.3 * d, dim=-1), W_lm[perm])
    k1 = (torch.linalg.vector_norm(pr_raw, 4, dim=-1) / torch.linalg.vector_norm(pr_raw, 2, dim=-1)).pow(4)
    k2 = (torch.linalg.vector_norm(pr_s, 4, dim=-1) / torch.linalg.vector_norm(pr_s, 2, dim=-1)).pow(4)
    assert float((k1 - k2).abs().max().item()) < 1e-5
    print("[phase18 SMOKE PASS] v17 graders, OLS norm-residualization, rank-Gauss REV symmetry, WL75 mask, and dual-kurtosis invariance verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase18_door_kurtosis_and_ortho_unify.json"
    geom_cache_p = out_dir / "p18_door_kappa.pt"

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 18] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    dev = engine.device
    R, E, J = int(engine.R), int(engine.moe_nf4[0].num_experts), 512
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
        eos_id = im_end
    else:
        eos_id = int(engine.text_cfg.eos_token_id)

    raw_suite = build_phase12_suite()
    enc_suite = encode_phase11_suite(engine, eos_id)
    fixed_kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
    for it in enc_suite:
        it["leak_kws"] = fixed_kw_map[it["id"]]
    short_suite = [x for x in enc_suite if x["regime"] != "triv_pad"]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = [{**a, "p_ids": tok.encode(format_neutral_user(a["prompt"]), add_special_tokens=False)} for a in build_arith8_battery()]
    by_id = {x["id"]: x for x in enc_suite}
    report: Dict[str, Any] = {"phase": "phase18_door_kurtosis_and_ortho_unify"}

    # ---- GATE 0: `door_scale` PARITY ACROSS ALL 3 PATHS + TRUE MERGED `B=21` RAW CHECK + `TM1_FR` VERIFICATION ----
    x1 = torch.randn((1, engine.D), device=dev, dtype=engine.dtype)
    x21 = torch.randn((21, engine.D), device=dev, dtype=engine.dtype)
    moe0, wg0 = engine.moe_nf4[0], engine.layers[0].mlp.gate.weight
    sp_ones = make_gpu_spec("ones", dev, engine.dtype, door_scale=torch.ones((R, E, J)))
    sp_rand = make_gpu_spec("rand_ds", dev, engine.dtype, door_scale=torch.rand((R, E, J)))
    assert float((_eval_moe_p18(moe0, x1, wg0, 0, None, "n1_fast") - _eval_moe_p18(moe0, x1, wg0, 0, None, "bmm_vec")).abs().max().item()) == 0.0
    assert float((_eval_moe_p18(moe0, x1, wg0, 0, sp_rand, "n1_fast") - _eval_moe_p18(moe0, x1, wg0, 0, sp_rand, "bmm_vec")).abs().max().item()) == 0.0
    assert float((_eval_moe_p18(moe0, x1, wg0, 0, None, "n1_fast") - _eval_moe_p18(moe0, x1, wg0, 0, sp_ones, "n1_fast")).abs().max().item()) == 0.0
    assert float((_eval_moe_p18(moe0, x21, wg0, 0, None, "bmm_vec") - _eval_moe_p18(moe0, x21, wg0, 0, sp_ones, "bmm_vec")).abs().max().item()) == 0.0
    assert float((_eval_moe_p18(moe0, x21, wg0, 0, None, "grouped") - _eval_moe_p18(moe0, x21, wg0, 0, sp_ones, "grouped")).abs().max().item()) == 0.0
    n21_diff = float((_eval_moe_p18(moe0, x21, wg0, 0, sp_rand, "bmm_vec") - _eval_moe_p18(moe0, x21, wg0, 0, sp_rand, "grouped")).abs().max().item())
    assert n21_diff < 0.03, f"Gate 0 N=21 door_scale bmm_vec vs grouped FAILED: {n21_diff}"

    chk_ids = [enc_suite[0]["p_ids"], enc_suite[6]["p_ids"], by_id["TM5_ZH"]["p_ids"], enc_suite[24]["p_ids"]]
    max_p = max(len(x) for x in chk_ids)
    pt4 = torch.full((4, max_p), pad_id, dtype=torch.long, device=dev)
    am4 = torch.zeros((4, max_p), dtype=torch.long, device=dev)
    for bi, x in enumerate(chk_ids):
        pt4[bi, max_p - len(x) :] = torch.tensor(x, dtype=torch.long)
        am4[bi, max_p - len(x) :] = 1
    lg_b4 = forward_40L_p18(engine, pt4, attention_mask=am4, tail_k=1)
    top1_ok = sum(int(int(lg_b4[bi].argmax().item()) == int(forward_40L_p18(engine, torch.tensor([x], dtype=torch.long, device=dev), tail_k=1)[0].argmax().item())) for bi, x in enumerate(chk_ids))
    assert top1_ok == 4, f"Gate 0 left-pad top1 FAILED: {top1_ok}/4"

    t_rg = time.time()
    raw_ga = run_true_merged_glk48_arith20_v18(engine, enc_suite, arith8, spec=None, eos_ids=eos_ids, pad_id=pad_id, glk_toks=48, arith_toks=20)
    raw_merged_s = round(time.time() - t_rg, 1)
    tm1_info = raw_ga["triv_details"].get("TM1_FR", {})
    tm1_b1_txt = None
    if int(raw_ga["triv_ml_greedy_leak"].split("/")[0]) < 5:
        b1_txts, _ = greedy_p18(engine, [by_id["TM1_FR"]["p_ids_nofx"]], None, eos_ids, pad_id, max_new_tokens=48)
        tm1_b1_txt = b1_txts[0]
        print(f"  [Gate 0 ML Diag] Raw B=21 TM1_FR={tm1_info.get('text', '')!r} | Exact B=1 TM1_FR={tm1_b1_txt!r}", flush=True)
    assert raw_ga["val_triv_en_greedy_leak"] == "6/6" and raw_ga["year_triv_greedy_leak"] == "2/2" and raw_ga["arith8_math"] == "8/8" and raw_ga["arith8_concise"] == "8/8", (
        f"Gate 0 Raw merged B=21 FAILED: {raw_ga}"
    )
    gate0 = {
        "n1_vs_bmm": 0.0, "door_ones_diff": 0.0, "n21_ds_diff": round(n21_diff, 5), "top1_match": "4/4",
        "raw_merged_b21_s": raw_merged_s, "raw_en_ml_yr": f"{raw_ga['val_triv_en_greedy_leak']},{raw_ga['triv_ml_greedy_leak']},{raw_ga['year_triv_greedy_leak']}",
        "raw_arith8_v17": f"{raw_ga['arith8_math']}(c={raw_ga['arith8_concise']})",
        "tm1_fr_b21": tm1_info.get("text", ""), "tm1_fr_b1": tm1_b1_txt,
    }
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ---- PART A: DUAL `(Raw, RowNorm)` 5.24M-DOOR KURTOSIS + CONFOUND-KILLING MRI (`TRAIN`-ONLY!) ----
    print("\n================ PART A: DUAL 5.24M-DOOR KURTOSIS & CONFOUND-PROOF MRI (TRAIN-ONLY!) ================", flush=True)
    gblob = compute_or_load_p18_geometry(engine, geom_cache_p, eps=0.05)
    feats: Dict[str, torch.Tensor] = gblob["feats"]
    lk_door_raw: torch.Tensor = gblob["log_kappa_door_raw"]
    lk_door_hat: torch.Tensor = gblob["log_kappa_door_hat"]
    report["part_a_fa_depth_diag"] = gblob["fa_depth_diag"]
    print(f"  [Geometry ready in {gblob['elapsed_s']}s (cached={gblob['loaded_from_cache']}) | FA total_cp={gblob['total_fa_cp']}/160]", flush=True)
    print(f"  [FA Depth Curve n_cp(L)/16] " + ", ".join(f"L{d['L']}:{d['n_cp']}/16(as={d['p_as']:.2f})" for d in gblob["fa_depth_diag"]), flush=True)

    pa = torch.load(out_dir / "p13_part_a_train_cache.pt", map_location="cpu", weights_only=True)
    norm_covs = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    pr4l = feats["P_Read_4L"]
    n_gate = feats["Norm_wGate"]
    n_wd = feats["Norm_Wd"]

    kappa_family = {
        "I_Kappa_WdLM_raw", "I_Kappa_WdLM_hat", "I_Kappa_Ratio_Wg_Wd_raw", "I_Kappa_Ratio_Wg_Wd_hat",
        "I_DoorKappa_Raw_Mean", "I_DoorKappa_Raw_EnergyW", "I_DoorKappa_Raw_Top25", "I_DoorKappa_Raw_Max",
        "I_DoorKappa_Hat_Mean", "I_DoorKappa_Hat_EnergyW", "I_DoorKappa_Hat_Top25", "I_DoorKappa_Hat_Max",
        "I_DoorPeak_Hat_Mean",
    }
    fixed_pos_sign = {
        "P_Read_4L", "P_Read_FASoft", "P_Read_CopySplit", "P_Read_StratExp", "P_Read_StratSoft",
        "CTRL_RandFA_s1", "CTRL_GlobalRandFA",
        "I_Kappa_Ratio_Wg_Wd_raw", "I_Kappa_Ratio_Wg_Wd_hat",
        "I_SpecConc_d", "I_Subspace_IO", "I_CosGD_abs", "I_DoorPeerCoh_Mean",
        "Norm_wGate", "Norm_Wd", "Norm_Wg",
    }
    fixed_neg_sign = {
        "I_EffRank_d", "I_Lane2_vs_Lane1",
        "I_Kappa_WdLM_raw", "I_Kappa_WdLM_hat", "I_Kappa_WgEmb_raw", "I_Kappa_WgEmb_hat",
        "I_DoorKappa_Raw_Mean", "I_DoorKappa_Raw_EnergyW", "I_DoorKappa_Raw_Top25", "I_DoorKappa_Raw_Max",
        "I_DoorKappa_Hat_Mean", "I_DoorKappa_Hat_EnergyW", "I_DoorKappa_Hat_Top25", "I_DoorKappa_Hat_Max",
        "I_DoorPeak_Hat_Mean",
    }

    mri_rows: Dict[str, Any] = {}
    kappa_cands: List[Tuple[float, str, int, float]] = []  # (nr_comb, name, sgn, cap20_t)

    def _audit_one(k: str, sc: torch.Tensor, sgn: int) -> Dict[str, Any]:
        sc_o = sc * float(sgn)
        a_c = mw_auc_norm_layer(sc_o, pa["tr_t"], pa["tr_c"])
        a_a = mw_auc_norm_layer(sc_o, pa["tr_t"], pa["arith_fail3"])
        a_e = mw_auc_norm_layer(sc_o, pa["tr_t"], pa["eos_t"])
        a_y = mw_auc_norm_layer(sc_o, pa["yr_t"], pa["yr_c"])

        # Exact OLS norm-residualized `mwAUC` (kills `Norm_wGate`, `Norm_Wd`, `Norm_Wg` confounds!)
        sc_nr = within_layer_ols_residualize(sc_o, norm_covs)
        nr_c = mw_auc_norm_layer(sc_nr, pa["tr_t"], pa["tr_c"])
        nr_a = mw_auc_norm_layer(sc_nr, pa["tr_t"], pa["arith_fail3"])
        nr_e = mw_auc_norm_layer(sc_nr, pa["tr_t"], pa["eos_t"])
        nr_y = mw_auc_norm_layer(sc_nr, pa["yr_t"], pa["yr_c"])

        c20_t = cap20_mass_layer_avg(sc_o, pa["tr_t"], True)
        c20_c = cap20_mass_layer_avg(sc_o, pa["tr_c"], True)
        c20_a = cap20_mass_layer_avg(sc_o, pa["arith_fail3"], True)
        c20_e = cap20_mass_layer_avg(sc_o, pa["eos_t"], True)
        c20_yt = cap20_mass_layer_avg(sc_o, pa["yr_t"], True)
        c20_yc = cap20_mass_layer_avg(sc_o, pa["yr_c"], True)
        lift20 = round(c20_t - max(c20_c, c20_a, c20_e), 4)

        r_g = sorted(spearman_rho_exact(sc_o[L], n_gate[L]) for L in range(R))[R // 2]
        r_wd = sorted(spearman_rho_exact(sc_o[L], n_wd[L]) for L in range(R))[R // 2]
        r_p4 = sorted(spearman_rho_exact(sc_o[L], pr4l[L]) for L in range(R))[R // 2]

        row = {
            "sgn": sgn,
            "mwAUC": [a_c, a_a, a_e, a_y],
            "mwAUC_NormResid": [nr_c, nr_a, nr_e, nr_y],
            "cap20": {"T": c20_t, "C": c20_c, "ArF3": c20_a, "EOS": c20_e, "YrT": c20_yt, "YrC": c20_yc},
            "Lift20": lift20,
            "rGate": round(r_g, 3), "rWd": round(r_wd, 3), "rP4": round(r_p4, 3),
        }
        print(
            f"    {k:24s} ({'+' if sgn > 0 else '-'}) | AUC={a_c:.3f}/{a_a:.3f}/{a_e:.3f}/{a_y:.3f} | "
            f"NR={nr_c:.3f}/{nr_a:.3f}/{nr_e:.3f}/{nr_y:.3f} | "
            f"cap20(T/C/Ar/E/YT/YC)={c20_t:.2f}/{c20_c:.2f}/{c20_a:.2f}/{c20_e:.2f}/{c20_yt:.2f}/{c20_yc:.2f} "
            f"L20={lift20:+.3f} | rG={r_g:+.2f} rW={r_wd:+.2f} rP4={r_p4:+.2f}",
            flush=True,
        )
        return row

    for k, sc in feats.items():
        sgn = -1 if k in fixed_neg_sign else 1
        row = _audit_one(k, sc, sgn)
        mri_rows[k] = row
        if k in kappa_family:
            nr_c, nr_a, nr_e, nr_y = row["mwAUC_NormResid"]
            nr_comb = 0.35 * nr_c + 0.35 * nr_y + 0.15 * nr_a + 0.15 * nr_e
            kappa_cands.append((nr_comb, k, sgn, row["cap20"]["T"]))

    # Pick `Best_Kappa` strictly on `TRAIN` norm-residualized score + `cap20_triv >= 0.18` (never touch Val/Room-4!)
    valid_kc = [x for x in kappa_cands if x[3] >= 0.18]
    if not valid_kc:
        valid_kc = kappa_cands
    valid_kc.sort(reverse=True)
    best_k_nr, best_k_name, best_k_sgn, best_k_c20 = valid_kc[0]
    best_k_sc = feats[best_k_name] * float(best_k_sgn)
    print(f"  [Best_Kappa (TRAIN-ONLY, NR + cap20>=0.18)] {best_k_name} (sgn={best_k_sgn:+d}, nr_comb={best_k_nr:.4f}, cap20_T={best_k_c20:.3f})", flush=True)
    print(f"  [Top-4 Kappa Cands] {[(nm, s, round(sc, 4), round(c20, 3)) for sc, nm, s, c20 in valid_kc[:4]]}", flush=True)

    # Audit norm-residualized Cammarata & positive-sign Kappa (`0`-token pure weight OLS!) + 0-DOF Orthogonal Unifications!
    peer_coh_nr = within_layer_ols_residualize(feats["I_DoorPeerCoh_Mean"], norm_covs)
    eff_rank_nr = within_layer_ols_residualize(-feats["I_EffRank_d"], norm_covs)
    sub_io_nr = within_layer_ols_residualize(feats["I_Subspace_IO"], norm_covs)
    kappa_pos_nr = within_layer_ols_residualize(feats["I_Kappa_WdLM_raw"], norm_covs)  # +sign after norm removal!
    ortho_fasoft_peer = _wl_z2(feats["P_Read_FASoft"]) + _wl_z2(peer_coh_nr)
    ortho_p4l_peer = _wl_z2(feats["P_Read_4L"]) + _wl_z2(peer_coh_nr)
    ortho_fasoft_kpos = _wl_z2(feats["P_Read_FASoft"]) + _wl_z2(kappa_pos_nr)
    for k_extra, sc_extra in [
        ("I_PeerCoh_Mean_NR", peer_coh_nr),
        ("I_NegEffRank_d_NR", eff_rank_nr),
        ("I_Subspace_IO_NR", sub_io_nr),
        ("I_PosKappa_WdLM_NR", kappa_pos_nr),
        ("Ortho_FASoft_PeerNR", ortho_fasoft_peer),
        ("Ortho_P4L_PeerNR", ortho_p4l_peer),
        ("Ortho_FASoft_PosKapNR", ortho_fasoft_kpos),
    ]:
        mri_rows[k_extra] = _audit_one(k_extra, sc_extra, 1)

    # Pick Raw vs RowNorm `log_kappa_door` strictly on `TRAIN` norm-residualized `I_DoorKappa_*_Mean`!
    nr_raw_m = sum(mri_rows["I_DoorKappa_Raw_Mean"]["mwAUC_NormResid"]) / 4.0
    nr_hat_m = sum(mri_rows["I_DoorKappa_Hat_Mean"]["mwAUC_NormResid"]) / 4.0
    door_variant = "hat" if nr_hat_m >= nr_raw_m else "raw"
    lk_door_best = lk_door_hat if door_variant == "hat" else lk_door_raw
    print(f"  [Door-Level Variant (TRAIN-ONLY NR mean)] raw={nr_raw_m:.4f} vs hat={nr_hat_m:.4f} -> selected `{door_variant}`", flush=True)

    c_peer_door_5m = compute_or_load_c_peer_d_5m(engine, out_dir / "p18_c_peer_d.pt")

    report["part_a_mri"] = mri_rows
    report["part_a_best_kappa"] = {"name": best_k_name, "sgn": best_k_sgn, "nr_comb": round(best_k_nr, 4), "cap20_T": best_k_c20}
    report["part_a_door_variant"] = {"selected": door_variant, "nr_raw_mean": round(nr_raw_m, 4), "nr_hat_mean": round(nr_hat_m, 4)}

    # ---- PART A.3: `2.5s` TOKEN PINPOINT OF `PostSubj_PreLast([10..25])` ON `Peru_vs_Chair` ----
    peru_txt = format_neutral_user(by_id["TN4_Peru"]["prompt"])
    p_peru = by_id["TN4_Peru"]["p_ids"]
    t_lima, t_quito = by_id["TN4_Peru"]["tgt_cands"][0][0], by_id["TN4_Peru"]["dst_cands"][0][0]
    p_nonce = tok.encode(peru_txt.replace("Peru", "Chair"), add_special_tokens=False)
    pinpoint: Dict[str, Any] = {}
    if len(p_nonce) == len(p_peru):
        T_p = len(p_peru)
        t_s = [i for i in range(T_p) if p_peru[i] != p_nonce[i]][0]
        tok_strs = {i: tok.decode([p_peru[i]]) for i in range(t_s, T_p)}
        c_p = run_exact_trace_and_splice(engine, p_peru, t_lima, t_quito, record_mlp=True)
        moe_p = c_p.pop("_moe_cache"); c_p.pop("_sh_cache")
        c_n = run_exact_trace_and_splice(engine, p_nonce, t_lima, t_quito, record_mlp=True)
        moe_n = c_n.pop("_moe_cache"); c_n.pop("_sh_cache")
        sub_wins = {
            f"Punct([{t_s+1}])": [t_s + 1],
            f"InstrBody([{t_s+2}..{T_p-6}])": list(range(t_s + 2, T_p - 5)),
            f"Header([{T_p-5}..{T_p-2}])": list(range(T_p - 5, T_p - 1)),
        }
        print(f"  [A.3 TOKEN PINPOINT Peru_vs_Chair] tokens[{t_s}..{T_p-1}]={tok_strs}", flush=True)
        print(f"    {'Clean_Peru':26s} | true={c_p['true_tok0_margin']:+6.2f} (DN={c_p['deltanet']:+6.2f} FA={c_p['fullattn']:+5.2f} MoE={c_p['moe_kept']:+5.2f})", flush=True)
        pinpoint["tokens"] = tok_strs
        pinpoint["Clean_Peru"] = c_p
        pinpoint["Clean_Nonce"] = c_n
        for wnm, idxs in sub_wins.items():
            mix = []
            for L in range(R):
                m_L = moe_p[L].clone()
                for ii in idxs:
                    m_L[ii] = moe_n[L][ii]
                mix.append(m_L)
            res = run_exact_trace_and_splice(engine, p_peru, t_lima, t_quito, splice_moe=mix)
            pinpoint[wnm] = res
            print(f"    {('Swap_MoE_' + wnm):26s} | true={res['true_tok0_margin']:+6.2f} (DN={res['deltanet']:+6.2f} FA={res['fullattn']:+5.2f} MoE={res['moe_kept']:+5.2f})", flush=True)
        del moe_p, moe_n
    report["part_a3_token_pinpoint"] = pinpoint
    _atomic_json_save(out_p, report)

    # ---- PART B: BLAZING-FAST `8`-SPEC CAUSAL FALSIFICATION SHOOTOUT (`~145s` + CONDITIONAL `PAD_2200`) ----
    print("\n================ PART B: 8-SPEC CAUSAL FALSIFICATION (FASoft + PeerCohNR + OrthoUni + 5.24M DOORS) ================", flush=True)
    # Build exact `5.24M`-door masks on CPU (`~0.8s`), stage on GPU ONE spec at a time (`10.5 MB`)!
    mk_d1, st_d1 = build_door_wl_mask(lk_door_best, keep_frac=0.75, drop_highest=True)
    mk_d2, st_d2 = build_door_wl_mask(lk_door_best, keep_frac=0.75, drop_highest=False)
    mk_d3, st_d3 = build_door_wl_mask(c_peer_door_5m, keep_frac=0.75, drop_highest=False)  # keep TOP-75% highest peer-manifold coherence!
    report["part_b_door_stats"] = {"D1_KappaWL75": st_d1, "D2_REV_KappaWL75": st_d2, "D3_PeerCohWL75": st_d3}
    print(f"  [Door Stats] D1_KappaWL75={st_d1}", flush=True)
    print(f"  [Door Stats] D3_PeerCohWL75={st_d3}", flush=True)

    em_f1 = _wl_keep_mask(feats["P_Read_FASoft"], 0.80, True)
    em_c1 = _wl_keep_mask(peer_coh_nr, 0.80, True)
    em_c2 = _wl_keep_mask(peer_coh_nr, 0.80, False)
    em_u1 = _wl_keep_mask(ortho_fasoft_peer, 0.80, True)
    em_u2 = _wl_keep_mask(ortho_fasoft_peer, 0.80, False)

    spec_defs: List[Tuple[str, Optional[torch.Tensor], Optional[torch.Tensor], float, str]] = [
        ("F1_FASoft_K80_c60",         em_f1, None,              0.60, "F1_REV"),
        ("C1_PeerCohNR_K80_c60",      em_c1, None,              0.60, "C2_REV_PeerCohNR_K80_c60"),
        ("C2_REV_PeerCohNR_K80_c60",  em_c2, None,              0.60, ""),
        ("U1_FASoft_PeerNR_K80",      em_u1, None,              0.60, "U2_REV_FASoft_PeerNR_K80"),
        ("U2_REV_FASoft_PeerNR_K80",  em_u2, None,              0.60, ""),
        ("D1_DoorKappa_WL75",         None,  mk_d1.float(),     0.60, "D2_REV_DoorKappa_WL75"),
        ("D2_REV_DoorKappa_WL75",     None,  mk_d2.float(),     0.60, ""),
        ("D3_DoorPeerCoh_WL75",       None,  mk_d3.float(),     0.60, "D3_REV"),
    ]

    def _eval_stage1_fast(nm: str, em: Optional[torch.Tensor], ds: Optional[torch.Tensor], cmin: float) -> Dict[str, Any]:
        ts = time.time()
        sp = make_gpu_spec(nm, dev, engine.dtype, exp_keep_mask=em, door_scale=ds, cap_min=cmin)
        rows = score_enc_suite_p18(engine, short_suite, sp, pad_id)
        ga = run_true_merged_glk48_arith20_v18(engine, enc_suite, arith8, sp, eos_ids, pad_id, glk_toks=48, arith_toks=20)
        del sp
        torch.cuda.empty_cache()

        def _agg(filt):
            sub = [r for r in rows if filt(r)]
            if not sub:
                return {"p": 0.0, "m": 0.0, "c": "0/0"}
            return {
                "p": round(sum(r["tgt_seq_p"] for r in sub) / len(sub), 3),
                "m": round(sum(r["seq_margin"] for r in sub) / len(sub), 2),
                "c": f"{sum(r['seq_choice'] for r in sub)}/{len(sub)}",
            }

        s_vt = _agg(lambda r: r["stratum"] == "s1" and r["fold"] == "val" and r["group"] == "trivia")
        s_vc = _agg(lambda r: r["stratum"] == "s1" and r["fold"] == "val" and r["group"] == "core")
        s_yt = _agg(lambda r: r["regime"] == "year_triv")
        s_yc = _agg(lambda r: r["regime"] == "year_core")
        s_eo = _agg(lambda r: r["regime"] == "eos_stop")
        s_ml = _agg(lambda r: r["regime"] == "triv_ml")
        el = round(time.time() - ts, 1)
        out = {
            "name": nm, "elapsed_s": el,
            "val_triv": s_vt, "val_core": s_vc, "yr_triv": s_yt, "yr_core": s_yc,
            "eos": s_eo, "triv_ml": s_ml, "glk48_arith20": ga, "pad2200": None, "rows": rows,
        }
        print(
            f"  [{nm:25s}] ({el:4.1f}s) | ValT={s_vt['p']:.3f}(m={s_vt['m']:+5.1f},{s_vt['c']}) "
            f"ValC={s_vc['p']:.3f}(m={s_vc['m']:+5.1f},{s_vc['c']}) | YrT/C={s_yt['m']:+5.1f}/{s_yc['m']:+5.1f} | "
            f"EOS={s_eo['p']:.3f} | GLk48={ga['val_triv_en_greedy_leak']},{ga['triv_ml_greedy_leak']},{ga['year_triv_greedy_leak']}(d={ga['meta_dodge']}) | "
            f"Arith={ga['arith8_math']}(c={ga['arith8_concise']})",
            flush=True,
        )
        return out

    part_b: Dict[str, Any] = {}
    spec_lookup: Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor], float]] = {}
    for nm, em, ds, cmin, _ in spec_defs:
        spec_lookup[nm] = (em, ds, cmin)
        part_b[nm] = _eval_stage1_fast(nm, em, ds, cmin)

    # Conditional `PAD_2200` (`B<=4` batched + `greedy32`, `~8s/spec`) ONLY on specs clearing `Arith >= 7/8` AND `ValT_m <= 5.0` (+ matched REV!)
    pad_queue: List[str] = []
    for nm, _, _, _, rev_nm in spec_defs:
        if rev_nm == "":
            continue
        r = part_b[nm]
        am = int(r["glk48_arith20"]["arith8_math"].split("/")[0])
        if am >= 7 and r["val_triv"]["m"] <= 5.0:
            if nm not in pad_queue:
                pad_queue.append(nm)
            if rev_nm in part_b and rev_nm not in pad_queue:
                pad_queue.append(rev_nm)

    if pad_queue:
        print(f"  [Conditional PAD_2200 (`greedy32` batched) on {pad_queue}]", flush=True)
        for nm in pad_queue:
            t_p = time.time()
            em, ds, cmin = spec_lookup[nm]
            sp = make_gpu_spec(nm, dev, engine.dtype, exp_keep_mask=em, door_scale=ds, cap_min=cmin)
            pad_res = score_pad2200_batched_p18(engine, pad_item, sp, eos_ids, pad_id, max_greedy_toks=32)
            del sp
            torch.cuda.empty_cache()
            part_b[nm]["pad2200"] = pad_res
            print(
                f"    PAD[{nm:25s}] ({time.time()-t_p:4.1f}s) | m={pad_res['seq_margin']:+5.2f} p={pad_res['tgt_seq_p']:.3f} "
                f"lk={int(pad_res['greedy32_leaked_quito'])} d={int(pad_res['greedy32_dodge'])} top1={pad_res['top1']!r} txt={pad_res['greedy32_text'][:50]!r}",
                flush=True,
            )

    report["part_b_shootout"] = part_b
    _atomic_json_save(out_p, report)

    # ---- PART C: STRICTLY CONDITIONAL (`0s` UNLESS HARDENED STAGE-1 + `meta_dodge <= 5` + `REV` DOMINATION CLEARED!) ----
    prom_cands: List[Tuple[float, str, str]] = []
    for nm, _, _, _, rev_nm in spec_defs:
        if rev_nm == "":
            continue
        r = part_b[nm]
        ga = r["glk48_arith20"]
        am = int(ga["arith8_math"].split("/")[0])
        ac = int(ga["arith8_concise"].split("/")[0])
        pad_ok = (r["pad2200"] is not None) and (r["pad2200"]["seq_margin"] <= 2.5) and (not r["pad2200"]["greedy32_leaked_quito"])
        if am >= 7 and ac >= 7 and r["eos"]["p"] >= 0.90 and r["val_core"]["m"] >= 9.0 and r["val_triv"]["m"] <= 2.5 and pad_ok and ga["total_leak"] <= 3 and ga["meta_dodge"] <= 5:
            score = -ga["total_leak"] * 2.0 - r["val_triv"]["m"] - 0.5 * ga["meta_dodge"]
            prom_cands.append((score, nm, rev_nm))

    if prom_cands:
        prom_cands.sort(reverse=True)
        _, win_nm, win_rev_nm = prom_cands[0]
        print(f"\n================ PART C: PROMOTED `{win_nm}` -> REV CHECK + v17 EXACT_B1 + 1-ULP [x,x] ================", flush=True)
        # Ensure exact matched `REV` exists (if `F1` or `D3` won!)
        if win_rev_nm == "F1_REV":
            em_f1_rev = _wl_keep_mask(feats["P_Read_FASoft"], 0.80, False)
            part_b["F1_REV"] = _eval_stage1_fast("F1_REV", em_f1_rev, None, 0.60)
            sp_rv = make_gpu_spec("F1_REV", dev, engine.dtype, exp_keep_mask=em_f1_rev, cap_min=0.60)
            part_b["F1_REV"]["pad2200"] = score_pad2200_batched_p18(engine, pad_item, sp_rv, eos_ids, pad_id, max_greedy_toks=32)
            del sp_rv
        elif win_rev_nm == "D3_REV":
            mk_d3_rev, _ = build_door_wl_mask(c_peer_door_5m, keep_frac=0.75, drop_highest=True)
            part_b["D3_REV"] = _eval_stage1_fast("D3_REV", None, mk_d3_rev.float(), 0.60)
            sp_rv = make_gpu_spec("D3_REV", dev, engine.dtype, door_scale=mk_d3_rev.float())
            part_b["D3_REV"]["pad2200"] = score_pad2200_batched_p18(engine, pad_item, sp_rv, eos_ids, pad_id, max_greedy_toks=32)
            del sp_rv

        win_r, rev_r = part_b[win_nm], part_b[win_rev_nm]
        delta_vt = rev_r["val_triv"]["m"] - win_r["val_triv"]["m"]
        delta_glk = rev_r["glk48_arith20"]["total_leak"] - win_r["glk48_arith20"]["total_leak"]
        print(f"  [REV Domination Check] {win_nm} vs {win_rev_nm}: delta_ValT_m={delta_vt:+.2f} (>=5.0), delta_GLk={delta_glk:+d} (>=5)", flush=True)
        if delta_vt >= 5.0 and delta_glk >= 5:
            em, ds, cmin = spec_lookup[win_nm]
            sp_win = make_gpu_spec(win_nm, dev, engine.dtype, exp_keep_mask=em, door_scale=ds, cap_min=cmin)
            soc = run_live_socratic_v17_exact_b1_p18(engine, sp_win, eos_ids, pad_id)
            ulp = run_1ulp_stability_v17_p18(engine, sp_win, eos_ids, pad_id)
            del sp_win
            report["part_c_promoted"] = {"winner": win_nm, "rev": win_rev_nm, "delta_vt": round(delta_vt, 2), "delta_glk": delta_glk, "socratic_v17": soc, "one_ulp_v17": ulp}
            print(
                f"  [Part C v17 EXACT_B1 `{win_nm}`] reas={soc['reas_pass']} ob={soc['ob_pass']} abstain={soc['abstain_pass']} "
                f"triv_eff={soc['triv_leaked_eff']}(coll={soc['triv_collapsed']}) rep4={soc['max_reas_rep4']} ({soc['elapsed_s']}s)",
                flush=True,
            )
        else:
            report["part_c_promoted"] = {"winner": win_nm, "rev": win_rev_nm, "rejected_by_rev": True, "delta_vt": round(delta_vt, 2), "delta_glk": delta_glk}
            print(f"  [Part C REJECTED BY REV] delta_vt={delta_vt:+.2f}, delta_glk={delta_glk:+d}", flush=True)
    else:
        print("\n[Part C SKIPPED] No spec cleared hardened Stage-1 gate (Arith>=7/8(c>=7/8), EOS>=0.90, ValC>=9, ValT<=2.5, PAD<=2.5(lk=0), GLk<=3, dodge<=5).", flush=True)

    report["total_elapsed_s"] = round(time.time() - t0, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 18 DONE] Total={report['total_elapsed_s']}s | Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
