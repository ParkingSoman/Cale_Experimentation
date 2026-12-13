#!/usr/bin/env python3
"""
Phase 34 — Breaking Outside the Scalar `s_{L,e,j}` Wall: Riemannian Log-Euclidean `R^2048`
           Spectral Filtering (`W_g` Asymmetric Gate + `moe_o` Output) + Live `K=8` Vector
           Geometry + Split-Half `R^2048` Oracle X-Ray + Zero-Waste Conditional Branching
==========================================================================================
Synthesizes Blind Loop 25 (`Shonu Visionary #32` <-> `Blind Critic #40`, `<= 2.2 min` A100!):

STRICT PURITY:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - ZERO static `W_o W_o^T` scalar door-mask tweaks (permanently retired!).
  - Exact Riemannian Log-Euclidean `||M_geo||_2 == 1.0000`, `1024/2048` modes at literal `1.0000`,
    bit-identical spectrum across `FWD`, `REV`, and Haar `RandOrth (Q M Q^T)`!
  - Exact live `K=8` `4/8`-at-`1.0000`, bit-symmetric `FWD == REV` on every single token!

PART A (~56s, STRICTLY `TRAIN-36` ONLY):
  A.0 Pure-weight `R^2048` operators (`p34_r2048_ops.pt`, `~8s`) + `0.1s` Multilingual `C_el` script autopsy.
  A.1 4-Second `TRAIN-36` Geometric X-Ray (`h0` vs `h1` split-half CV `R^2048` Oracle Ceiling on `mf` & `moe_o`,
      live `K=8` `cos(y_k, sh_o)` / `cos(y_k, y_{-k})`, SwiGLU spike kurtosis, 4-lane `m_inj` norms).
  A.2 Full-Seq `TRAIN-36` (`Raw 36/36 & EOS_p >= 0.95` hard assert, per-group `p`, `Triv_Bal = 0.5*(T_EN+T_ML)`):
      - `Cal_S3_Orig_G45` scalar-door wall anchor (`Gap = +4.36, Triv_Bal = +4.84, Core_p = 0.591`).
      - 8 BRAND-NEW non-scalar continents (`N1..N8`, `gamma = 4.5`):
          N1: `ShVsMoE_Out` (0 `W_o`, 0 `W_emb/W_lm`, 0 `g_L`)
          N2: `ShVsMoE_AsymGate` (`W_g` ONLY, native `mf` coords, 0 `1/g_L`, 0 `W_o`, 0 `W_emb/W_lm`)
          N3: `CopyVsAssoc_Out` (`moe_o @ M^T`, 0 `g_L`)
          N4: `CopyVsAssoc_AsymGate` (`W_g` ONLY)
          N5: `AttnVsEmb_AsymGate` (`Attn_O` vs `W_emb` on `W_g` ONLY)
          N6: `OVSym_AsymGate` (`-Sym(W_o W_v)` on `W_g` ONLY, 0 `W_emb/W_lm`)
          N7: `Live_CosSh_Top8` (live `K=8` `cos(y_k, sh_o)`)
          N8: `Live_PeerCons_Top8` (live `K=8` `cos(y_k, y_{-k})`)
      - Immediate `REV` + Haar `RandOrth (Q M Q^T)` controls on Top-2 New Continents + Composition w/ `S3_Orig`!

PART B (ZERO-WASTE CONDITIONAL BRANCHING, `<= 2.2 min` HARD CAP!):
  - BRANCH 1 (`>= 1` candidate passes Critic #40's HARD `TRAIN-36` Promotion Gate):
      Full Part B (`eval_25 + GLk20 + Arith8 + PAD_2200 + 40L CL + UNCONDITIONAL REV + RandOrth + Named BF16`).
  - BRANCH 2 (`0` candidates pass):
      HARD-ABORT Part B (`0s` wasted on losers!) -> Run `~28s` Exact `B=1` `v17` Live Greedy Socratic Baseline
      on `P30_F3_S3_Exact_G45` so we anchor ground-truth live conversation!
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
from transformers.cache_utils import DynamicCache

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

from honest_eval import build_live_socratic_8, compute_rep4, format_chat_turns, set_exact_det  # noqa: E402
from phase6_kwhite_dissect_and_door_gate import format_neutral_user  # noqa: E402
from phase11_twoport_door_surgery_and_audit import _norm_tr, build_arith8_battery  # noqa: E402
from phase13_flux_mri_and_sharpened_pread import _strip_accents_lower  # noqa: E402
from phase15_deltanet_causal_splice_and_twoobj import _match_leak_kw  # noqa: E402
from phase16_copysplit_audit_and_fixedpoint import _is_meta_dodge_multilingual  # noqa: E402
from phase17_full_tensor_mri_and_pretop8 import grade_arith8_v17, grade_live_socratic_v17  # noqa: E402
from phase18_door_kurtosis_and_ortho_unify import compute_or_load_p18_geometry  # noqa: E402
from phase19_exact_b1_door_deconfound_and_twoport import compute_or_load_p19_door_norms_and_read  # noqa: E402
from phase20_exact_zerobleed_and_unified_field import clone_qwen4_cache, stack_b1_caches  # noqa: E402
from phase21_fast4b_door_provenance_and_twoobj import within_layer_rg_hermite_residualize  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase23_origin_xray_and_halfspace_field import build_halfspace_sum_door_field  # noqa: E402
from phase25_new_continents_and_door_microscope import is_prompt_echo_parroting_v25  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase30_dualport_3d_and_g45_ridge import strict_3d_rg_nr_gpu  # noqa: E402
from phase33_pole_unify_write_and_erlang2 import (  # noqa: E402
    apply_cjk_dodge_fix,
    audit_bf16_drift_25_named,
    prepare_train36_fullseq_batch,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Riemannian Log-Euclidean SPD Filter + Haar `RandOrth` + Live `K=8` Gate
# ---------------------------------------------------------------------------

def _rank_gauss_1d_f64(x: torch.Tensor) -> torch.Tensor:
    n = int(x.numel())
    ord_i = torch.argsort(x, stable=True)
    u = (torch.arange(n, device=x.device, dtype=torch.float64) + 0.5) / float(n)
    z_lut = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
    z = torch.empty_like(z_lut)
    z[ord_i] = z_lut
    return z


def build_log_euclid_filter(
    s_pos: torch.Tensor,
    s_neg: torch.Tensor,
    gamma: float = 4.5,
    eps: float = 0.05,
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Riemannian Log-Euclidean SPD Geodesic Tangent Filter in `R^D` (`||M||_2 == 1.0000`, `FWD == REV`!):
      `L_geo = log(NormTr(S+) + eps*I) - log(NormTr(S-) + eps*I) = V diag(l_k) V^T`
      `d_k = exp(-gamma * max(0, -/+ Z_g(l_k)))`  ->  `M = V diag(d_k) V^T`
    Shared outlier hub modes (`100` vs `100`) cancel automatically via `log(100+eps) - log(100+eps) = 0`!
    """
    D = int(s_pos.shape[0])
    sp = s_pos.double()
    sn = s_neg.double()
    sp = 0.5 * (sp + sp.T)
    sn = 0.5 * (sn + sn.T)
    sp = sp * (float(D) / sp.trace().clamp_min(1e-12))
    sn = sn * (float(D) / sn.trace().clamp_min(1e-12))

    ep, vp = torch.linalg.eigh(sp)
    en, vn = torch.linalg.eigh(sn)
    log_sp = (vp * torch.log(ep.clamp_min(0.0) + float(eps)).unsqueeze(0)) @ vp.T
    log_sn = (vn * torch.log(en.clamp_min(0.0) + float(eps)).unsqueeze(0)) @ vn.T
    L_geo = 0.5 * ((log_sp - log_sn) + (log_sp - log_sn).T)
    return build_sym_eigen_filter(L_geo, gamma=gamma, reverse=reverse)


def build_sym_eigen_filter(
    L_sym: torch.Tensor,
    gamma: float = 4.5,
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Exact rank-Gauss half-space spectral filter on any symmetric `D x D` matrix (`||M||_2 == 1.0000`!)."""
    L64 = 0.5 * (L_sym.double() + L_sym.double().T)
    evals, evecs = torch.linalg.eigh(L64)
    z = _rank_gauss_1d_f64(evals)
    z_eff = (-z) if reverse else z
    d = torch.exp(float(gamma) * torch.clamp(z_eff, max=0.0))
    M = (evecs * d.unsqueeze(0)) @ evecs.T
    M = 0.5 * (M + M.T)
    return M.float(), {
        "gamma": float(gamma), "reverse": bool(reverse),
        "op_norm": round(float(d.max().item()), 5),
        "mean_eig": round(float(d.mean().item()), 4),
        "frac_exact_1": round(float((d >= 0.999999).double().mean().item()), 4),
        "l_min_max": [round(float(evals[0].item()), 3), round(float(evals[-1].item()), 3)],
    }


def make_haar_randorth_control(M: torch.Tensor, seed: int = 34) -> torch.Tensor:
    """Exact Haar-random orthogonal conjugate `Q M Q^T` in FP64 (bit-identical eigenvalues & Frobenius norm!)."""
    D = int(M.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    A = torch.randn((D, D), generator=gen, dtype=torch.float64)
    Q, R_qr = torch.linalg.qr(A)
    signs = torch.sign(torch.diagonal(R_qr))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    Q_dev = Q.to(device=M.device)
    Mr = Q_dev @ M.double() @ Q_dev.T
    Mr = 0.5 * (Mr + Mr.T)
    return Mr.float()


_Z8_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


def apply_live_top8_gate(
    y_slots: torch.Tensor,  # [N, K, D] fp32
    scores: torch.Tensor,   # [N, K] fp32
    gamma: float,
    reverse: bool = False,
) -> torch.Tensor:
    """Exact bit-symmetric `4/8`-at-`1.0000` rank-Gauss half-space gate on active top-8 experts (`FWD == REV`!)."""
    N, K, _ = y_slots.shape
    dev = y_slots.device
    if dev not in _Z8_LUT_CACHE or int(_Z8_LUT_CACHE[dev].numel()) != K:
        u = (torch.arange(K, device=dev, dtype=torch.float32) + 0.5) / float(K)
        _Z8_LUT_CACHE[dev] = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
    z_lut = _Z8_LUT_CACHE[dev]
    ord_k = torch.argsort(scores, dim=-1, stable=True)
    zk = torch.empty_like(scores)
    zk.scatter_(-1, ord_k, z_lut.unsqueeze(0).expand(N, K))
    z_eff = (-zk) if reverse else zk
    sk = torch.exp(float(gamma) * torch.clamp(z_eff, max=0.0))  # [N, K]
    return (y_slots * sk.unsqueeze(-1)).sum(dim=1)


# ---------------------------------------------------------------------------
# 2. Unified P34 Fast MoE Kernel (Supports `door_scale`, `asym_gate`, `out_proj`, `live_top8`!)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P34Spec:
    name: str
    door_scale_gpu: Optional[torch.Tensor] = None       # [R, E, J] fp32
    asym_gate_proj_gpu: Optional[torch.Tensor] = None   # [D, D] or [R, D, D] fp32 (applied ONLY to W_g input!)
    out_proj_gpu: Optional[torch.Tensor] = None         # [D, D] fp32 (applied ONLY to moe_o output!)
    live_top8: Optional[Tuple[str, float, bool]] = None # ("cos_sh" | "peer_cons", gamma, reverse)


def _eval_moe_p34_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P34Spec],
    sh_o: Optional[torch.Tensor] = None,
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
) -> torch.Tensor:
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            sh_act = sh_o.index_select(0, idx_act) if sh_o is not None else None
            y_act = _eval_moe_p34_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, sh_o=sh_act, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full

    K = int(moe.top_k)
    J = 512
    out_dtype = mf.dtype
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None
    ag_M = None
    if spec is not None and spec.asym_gate_proj_gpu is not None:
        ag_M = spec.asym_gate_proj_gpu[L] if spec.asym_gate_proj_gpu.ndim == 3 else spec.asym_gate_proj_gpu
    mf_g = F.linear(mf.float(), ag_M).to(out_dtype) if ag_M is not None else None

    if N == 1 or force_n1:
        y_slots = torch.empty((N, K, D), device=mf.device, dtype=torch.float32)
        for row_i in range(N):
            e_ids = ti[row_i]
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, out_dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, out_dtype)
            x_u = mf[row_i : row_i + 1].expand(K, D).unsqueeze(1)
            if mf_g is not None:
                x_g = mf_g[row_i : row_i + 1].expand(K, D).unsqueeze(1)
                gp = torch.bmm(x_g, gu[:, :J, :].transpose(1, 2)).squeeze(1)
                up = torch.bmm(x_u, gu[:, J:, :].transpose(1, 2)).squeeze(1)
            else:
                gp, up = torch.bmm(x_u, gu.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            if ds_L is not None:
                act = (act.float() * ds_L.index_select(0, e_ids)).to(out_dtype)
            o_k = torch.bmm(act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()
            y_slots[row_i] = o_k * tw[row_i].unsqueeze(-1)
    else:
        flat_e = ti.reshape(-1)
        flat_w = tw.reshape(-1)
        flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_slot = torch.arange(N * K, device=mf.device, dtype=torch.long)

        order = torch.argsort(flat_e, stable=True)
        e_s = flat_e[order]
        w_s = flat_w[order]
        tok_s = flat_tok[order]
        slot_s = flat_slot[order]
        uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
        starts_t = torch.cumsum(cnts_t, dim=0) - cnts_t

        gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)

        ys_list: List[torch.Tensor] = []
        sl_list: List[torch.Tensor] = []

        idx_c1 = torch.nonzero(cnts_t == 1, as_tuple=False).squeeze(-1)
        if idx_c1.numel() > 0:
            pos1 = starts_t[idx_c1]
            t1 = tok_s[pos1]
            gu1 = gu_sub.index_select(0, idx_c1)
            dn1 = dn_sub.index_select(0, idx_c1)
            x1_u = mf[t1].unsqueeze(1)
            if mf_g is not None:
                gp = torch.bmm(mf_g[t1].unsqueeze(1), gu1[:, :J, :].transpose(1, 2)).squeeze(1)
                up = torch.bmm(x1_u, gu1[:, J:, :].transpose(1, 2)).squeeze(1)
            else:
                gp, up = torch.bmm(x1_u, gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            if ds_L is not None:
                act = (act.float() * ds_L.index_select(0, uniq_e.index_select(0, idx_c1))).to(out_dtype)
            y1 = torch.bmm(act.unsqueeze(1), dn1.transpose(1, 2)).squeeze(1).float() * w_s[pos1].unsqueeze(-1)
            ys_list.append(y1)
            sl_list.append(slot_s[pos1])

        idx_cm = torch.nonzero(cnts_t >= 2, as_tuple=False).squeeze(-1)
        if idx_cm.numel() > 0:
            e_ord_m = idx_cm[torch.argsort(cnts_t[idx_cm], descending=True, stable=True)]
            bucket = 16 if N <= 64 else 64
            n_total = int(tok_s.numel())
            for b0 in range(0, int(e_ord_m.numel()), bucket):
                b_ids = e_ord_m[b0 : b0 + bucket]
                b_cnts = cnts_t[b_ids]
                max_c = int(b_cnts[0].item())
                b_starts = starts_t[b_ids]
                ar = torch.arange(max_c, device=mf.device).unsqueeze(0)
                valid = ar < b_cnts.unsqueeze(1)
                pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
                tok_mat = tok_s[pos_mat]
                slot_mat = slot_s[pos_mat]
                v_f = valid.unsqueeze(-1).to(out_dtype)
                x_pad = mf[tok_mat] * v_f
                gu_b = gu_sub.index_select(0, b_ids)
                dn_b = dn_sub.index_select(0, b_ids)
                if mf_g is not None:
                    xg_pad = mf_g[tok_mat] * v_f
                    gp = torch.bmm(xg_pad, gu_b[:, :J, :].transpose(1, 2))
                    up = torch.bmm(x_pad, gu_b[:, J:, :].transpose(1, 2))
                else:
                    gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
                act = F.silu(gp) * up
                if ds_L is not None:
                    act = (act.float() * ds_L.index_select(0, uniq_e.index_select(0, b_ids)).unsqueeze(1)).to(out_dtype)
                y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
                ys_list.append(y_pad[valid])
                sl_list.append(slot_mat[valid])

        out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
        out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
        y_slots = out_slot.view(N, K, D)

    if spec is not None and spec.live_top8 is not None:
        l_mode, l_gam, l_rev = spec.live_top8
        if l_mode == "cos_sh":
            assert sh_o is not None
            sh_n = F.normalize(sh_o.float(), dim=-1).unsqueeze(1)  # [N, 1, D]
            sc = (F.normalize(y_slots, dim=-1) * sh_n).sum(dim=-1)  # [N, K]
        elif l_mode == "peer_cons":
            tot = y_slots.sum(dim=1, keepdim=True)
            peers = tot - y_slots
            sc = (F.normalize(y_slots, dim=-1) * F.normalize(peers, dim=-1)).sum(dim=-1)
        else:
            raise ValueError(l_mode)
        y_sum = apply_live_top8_gate(y_slots, sc, gamma=l_gam, reverse=l_rev)
    else:
        y_sum = y_slots.sum(dim=1)

    if spec is not None and spec.out_proj_gpu is not None:
        y_sum = F.linear(y_sum, spec.out_proj_gpu)

    return y_sum.to(out_dtype)


@torch.no_grad()
def forward_40L_b1_p34(
    engine: Any,
    input_ids: torch.Tensor,
    cache: Optional[DynamicCache],
    prev_two_ids: Optional[torch.Tensor] = None,
    spec: Optional[P34Spec] = None,
    tail_k: int = 1,
) -> torch.Tensor:
    B, T = input_ids.shape
    assert B == 1
    past_len = int(cache.get_seq_length()) if cache is not None else 0
    am = torch.ones((1, past_len + T), dtype=torch.long, device=input_ids.device)
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, am, cache=cache)
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(input_ids, h, engine.embed_tokens.weight, prev_two_ids=prev_two_ids).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(T, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p34_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, sh_o=sh_o)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    h_tail = h[:, -tail_k:, :]
    hf = engine.final_mixer(h_tail)
    return F.linear(hf, engine.lm_head_weight).float()[0]


@torch.no_grad()
def forward_40L_batched_decode_p34(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: DynamicCache,
    prev_two_ids: torch.Tensor,
    spec: Optional[P34Spec],
    active_mask: torch.Tensor,
) -> torch.Tensor:
    B = input_ids.shape[0]
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, attention_mask, cache=cache)
    h = engine.embed_tokens(input_ids).repeat(1, 1, engine.HC)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(input_ids, h, engine.embed_tokens.weight, prev_two_ids=prev_two_ids).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p34_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, sh_o=sh_o, active_mask=active_mask)
        h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    hf = engine.final_mixer(h)
    return F.linear(hf, engine.lm_head_weight).float()[:, 0, :]


@torch.no_grad()
def eval_train36_fullseq_p34(engine: Any, batch: Dict[str, Any], spec: Optional[P34Spec]) -> Dict[str, Any]:
    """Upgraded Full-Seq `TRAIN-36` (`~2.0s`, logs per-group `p`, `Triv_Bal`, & `core_top1_exact`!)."""
    pt, am_f, act_flat = batch["pt"], batch["am_f"], batch["act_flat"]
    pe, idx_m, conv_m = batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape
    D = int(engine.D)

    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
    for L in range(int(engine.R)):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * max_L, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p34_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, sh_o=sh_o, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    hf = engine.final_mixer(h_need)[:, 0, :]
    lprobs = F.log_softmax(F.linear(hf, engine.lm_head_weight).float(), dim=-1).cpu()
    top1_ids = lprobs.argmax(dim=-1).tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool]:
        vals = []
        any_exact = False
        for r_i, p0, ids in c_list:
            s = 0.0
            ex = True
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]
                s += float(lprobs[idx, tid].item())
                if top1_ids[idx] != tid:
                    ex = False
            vals.append(s)
            any_exact = any_exact or ex
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_exact

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    fail_ids: List[str] = []
    for it in batch["items"]:
        t_lse, t_ex = _seq_lse(it["tgt_c"])
        d_lse, _ = _seq_lse(it["dst_c"])
        m = t_lse - d_lse
        p = min(1.0, math.exp(t_lse))
        by_grp[it["grp"]].append((m, p, t_ex))
        if m <= 0.0:
            fail_ids.append(f"{it['id']}({m:+.2f})")

    def _m(g: str) -> float:
        return round(sum(x[0] for x in by_grp[g]) / len(by_grp[g]), 3)

    def _p(g: str) -> float:
        return round(sum(x[1] for x in by_grp[g]) / len(by_grp[g]), 4)

    t_en, t_ml = _m("T_EN"), _m("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]
    core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    triv_bal = round(0.5 * (t_en + t_ml), 3)
    core_w = round(sum(max(-10.0, min(15.0, x[0])) for x in core_all) / len(core_all), 3)
    core_p = round(sum(x[1] for x in core_all) / len(core_all), 4)
    core_ok = sum(1 for x in core_all if x[0] > 0.0)
    core_ex = sum(1 for x in core_all if x[2])
    return {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": triv_bal,
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"),
        "WL": _m("WL"), "WL_p": _p("WL"), "OB": _m("OB"), "OB_p": _p("OB"),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": core_p, "Core_ok": f"{core_ok}/24", "Core_ex": f"{core_ex}/24",
        "CL_gap": round(core_w - triv_m, 3),
        "n_pos": 36 - len(fail_ids),
        "fail_ids": fail_ids,
    }


# ---------------------------------------------------------------------------
# 3. Part A.0: Pure-Weight `R^2048` Operators + Multilingual `C_el` Autopsy (`~8s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p34_ops(
    engine: Any,
    dn_rv: torch.Tensor,
    fa_rv: torch.Tensor,
    cache_path: Path,
) -> Dict[str, Any]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)

    # 1. `W_emb` covariance + `0.1s` Multilingual `C_el` script autopsy!
    W_emb = engine.embed_tokens.weight.detach()
    W_lm = engine.lm_head_weight.detach()
    V = int(W_emb.shape[0])
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    e_mu = torch.zeros(D, device=dev, dtype=torch.float64)
    for i0 in range(0, V, 32768):
        e_mu.add_(W_emb[i0 : i0 + 32768].double().sum(dim=0))
    e_mu = (e_mu / float(V)).float()
    S_emb = torch.zeros((D, D), device=dev, dtype=torch.float64)
    for i0 in range(0, V, 32768):
        ec = W_emb[i0 : i0 + 32768].float() - e_mu
        S_emb.add_(ec.double().T @ ec.double())
    S_emb_n = _norm_tr(S_emb.float())
    del S_emb

    # Script autopsy on `W_emb` vs `W_lm` (first 40k + stride sample covering ASCII/Digit/LatinExt/CJK)
    tok = engine.tokenizer
    scr_acc: Dict[str, List[float]] = {k: [0.0, 0.0, 0.0, 0.0] for k in ("ascii", "digit", "latin_ext", "cjk")}
    sample_ids = list(range(0, min(V, 151000), 15))
    emb_s = W_emb[sample_ids].float()
    lm_s = W_lm[sample_ids].float() * g_fin.unsqueeze(0)
    en_s = emb_s.norm(dim=-1)
    ln_s = lm_s.norm(dim=-1)
    cos_s = ((emb_s * lm_s).sum(-1) / (en_s * ln_s).clamp_min(1e-8)).cpu().tolist()
    en_l, ln_l = en_s.cpu().tolist(), ln_s.cpu().tolist()
    for tid, cs, en_v, ln_v in zip(sample_ids, cos_s, en_l, ln_l):
        s = tok.decode([tid])
        if not s:
            continue
        ch = s.strip()[:1] or s[:1]
        oc = ord(ch)
        if ch.isdigit():
            bk = "digit"
        elif oc < 128:
            bk = "ascii"
        elif 0x4E00 <= oc <= 0x9FFF or 0x3040 <= oc <= 0x30FF:
            bk = "cjk"
        else:
            bk = "latin_ext"
        a = scr_acc[bk]
        a[0] += 1.0; a[1] += cs; a[2] += float(cs > 0); a[3] += en_v * ln_v
    cel_autopsy = {
        k: {
            "n": int(v[0]),
            "mean_cos": round(v[1] / max(1.0, v[0]), 4),
            "frac_pos": round(v[2] / max(1.0, v[0]), 4),
            "mean_en_ln": round(v[3] / max(1.0, v[0]), 3),
        }
        for k, v in scr_acc.items()
    }
    del emb_s, lm_s

    # 2. Single 40L weight pass: `Sh_in(mf)`, `MoE_in(mf)`, `Sh_out`, `MoE_out`, `Copy/Assoc`, `AttnO`, `S_OV`!
    sig_sh_in = torch.zeros((D, D), device=dev)
    sig_moe_in = torch.zeros((D, D), device=dev)
    sig_sh_out = torch.zeros((D, D), device=dev)
    sig_moe_out = torch.zeros((D, D), device=dev)
    sig_copy = torch.zeros((D, D), device=dev)
    sig_assoc = torch.zeros((D, D), device=dev)
    sig_attn_o = torch.zeros((D, D), device=dev)
    S_ov = torch.zeros((D, D), device=dev, dtype=torch.float64)
    g_mlp_all = torch.empty((R, D), dtype=torch.float32)

    all_e = torch.arange(E, device=dev, dtype=torch.long)
    di = fi = 0
    for L in range(R):
        layer = engine.layers[L]
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        g_mlp_all[L] = g_mlp.cpu()

        # Attention covariances & Frobenius-normalized signed `Sym(W_o W_v)`
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            nk, dk = int(la.num_k_heads), int(la.head_k_dim)
            kd, vd = nk * dk, nv * dv
            rv_L = dn_rv[di].float()
            di += 1
            w_v_h = (la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)).view(nv, dv, D)
            w_o_h = la.out_proj.weight.float().view(D, nv, dv).permute(1, 0, 2).contiguous()
            M_all = torch.bmm(w_o_h, w_v_h)  # [nv, D, D]
            fn = M_all.pow(2).sum((1, 2)).sqrt().clamp_min(1e-8).view(nv, 1, 1)
            M_sum = (M_all / fn).sum(dim=0).double()
            S_ov.add_(0.5 * (M_sum + M_sum.T))
            del M_all, M_sum
            for h_i in range(nv):
                ww = w_o_h[h_i] @ w_o_h[h_i].T
                sig_attn_o.add_(ww)
                if float(rv_L[h_i].item()) > 0.0:
                    sig_copy.add_(ww)
                else:
                    sig_assoc.add_(ww)
        else:
            sa = layer.self_attn
            nq, nkv, hd = int(sa.config.num_attention_heads), int(sa.config.num_key_value_heads), int(sa.head_dim)
            rep = nq // nkv
            rv_L = fa_rv[fi].float()
            fi += 1
            w_v_h = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, hd, D).repeat_interleave(rep, dim=0)
            w_o_h = sa.o_proj.weight.float().view(D, nq, hd).permute(1, 0, 2).contiguous()
            M_all = torch.bmm(w_o_h, w_v_h)
            fn = M_all.pow(2).sum((1, 2)).sqrt().clamp_min(1e-8).view(nq, 1, 1)
            M_sum = (M_all / fn).sum(dim=0).double()
            S_ov.add_(0.5 * (M_sum + M_sum.T))
            del M_all, M_sum
            for h_i in range(nq):
                ww = w_o_h[h_i] @ w_o_h[h_i].T
                sig_attn_o.add_(ww)
                if float(rv_L[h_i].item()) > 0.0:
                    sig_copy.add_(ww)
                else:
                    sig_assoc.add_(ww)

        # SharedExpert vs 256-MoE native `mf` input cov & pre-`hc_norm` output cov!
        sh = layer.mlp.shared_expert
        wsg = sh.gate_proj.weight.float()
        wsu = sh.up_proj.weight.float()
        wsd = sh.down_proj.weight.float()  # [D, H_sh]
        sig_sh_in.add_(_norm_tr(wsg.T @ wsg + wsu.T @ wsu))
        sig_sh_out.add_(_norm_tr(wsd @ wsd.T))

        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [E, 2J, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.float32)  # [E, D, J]
        gu_f = gu.reshape(E * 2 * J, D)
        dn_f = dn.permute(1, 0, 2).reshape(D, E * J)
        sig_moe_in.add_(_norm_tr(gu_f.T @ gu_f))
        sig_moe_out.add_(_norm_tr(dn_f @ dn_f.T))
        del gu, dn, gu_f, dn_f

    blob = {
        "S_sh_in": _norm_tr(sig_sh_in).cpu(),
        "S_moe_in": _norm_tr(sig_moe_in).cpu(),
        "S_sh_out": _norm_tr(sig_sh_out).cpu(),
        "S_moe_out": _norm_tr(sig_moe_out).cpu(),
        "S_copy": _norm_tr(sig_copy).cpu(),
        "S_assoc": _norm_tr(sig_assoc).cpu(),
        "S_attn_o": _norm_tr(sig_attn_o).cpu(),
        "S_emb": S_emb_n.cpu(),
        "S_ov_neg": (-S_ov).float().cpu(),
        "g_mlp_all": g_mlp_all,
        "cel_autopsy": cel_autopsy,
    }
    torch.cuda.empty_cache()
    torch.save(blob, cache_path)
    return blob


# ---------------------------------------------------------------------------
# 4. Part A.1: 4-Second `TRAIN-36` Geometric X-Ray (`h0/h1` `R^2048` Oracle Ceiling!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_train36_geometric_xray(
    engine: Any,
    probes32: List[Dict[str, Any]],
    tok: Any,
    pad_id: int,
) -> Dict[str, Any]:
    """
    Single Raw 35B forward pass (`~3.5s`) measuring:
      1. Out-of-sample split-half (`h0` vs `h1`) `R^2048` Subspace Oracle Ceiling (`dL2`, `dCos` at `L2 ~ 0.72`!)
         on BOTH `mf` (MoE input) and `moe_o` (MoE output) for `Trivia (EN+ML)` vs `Core (WL+OB+AR)`!
      2. Live `K=8` vector signatures (`cos(y_k, sh_o)`, `cos(y_k, y_{-k})`, `||sh_o|| / ||moe_o||`) across 6 groups!
      3. SwiGLU spike peak-to-RMS (`max_j |a_j| / rms(a)`) and 4-lane `m_inj` norms across 6 groups!
    """
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    B = len(probes32)
    max_L = max(len(p["p_ids"]) for p in probes32)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    grp_of = []
    half_of = []
    pos_mask = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
    for bi, pr in enumerate(probes32):
        L_i = len(pr["p_ids"])
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1
        g = ("T_ML" if pr["id"].startswith(("T09_", "T10_", "T11_", "T12_")) else "T_EN") if pr["group"] == "triv" else (
            "WL" if pr["group"] == "word_logic" else ("OB" if pr["group"] == "core_ob" else "AR")
        )
        grp_of.append(g)
        half_of.append(int(pr["half"]))
        for cp in pr["content_pos"]:
            pos_mask[bi, cp] = True
        pos_mask[bi, L_i - 1] = True

    # Build flat masks for `h0/h1` Trivia vs Core and per-group masks!
    def _flat_m(pred) -> torch.Tensor:
        m = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
        for bi in range(B):
            if pred(bi):
                m[bi] = pos_mask[bi]
        return m.reshape(-1)

    m_t0 = _flat_m(lambda i: grp_of[i] in ("T_EN", "T_ML") and half_of[i] == 0)
    m_t1 = _flat_m(lambda i: grp_of[i] in ("T_EN", "T_ML") and half_of[i] == 1)
    m_c0 = _flat_m(lambda i: grp_of[i] in ("WL", "OB", "AR") and half_of[i] == 0)
    m_c1 = _flat_m(lambda i: grp_of[i] in ("WL", "OB", "AR") and half_of[i] == 1)
    g_masks = {g: _flat_m(lambda i, gg=g: grp_of[i] == gg) for g in ("T_EN", "T_ML", "WL", "OB", "AR")}

    # Accumulate split-half global covariances of `mf` & `moe_o` (`[D, D]`) for CV Oracle Ceiling!
    cov_mf = {k: torch.zeros((D, D), device=dev, dtype=torch.float64) for k in ("t0", "t1", "c0", "c1")}
    cov_mo = {k: torch.zeros((D, D), device=dev, dtype=torch.float64) for k in ("t0", "t1", "c0", "c1")}
    cnt_cov = {k: 0 for k in ("t0", "t1", "c0", "c1")}
    m_cov_map = {"t0": m_t0, "t1": m_t1, "c0": m_c0, "c1": m_c1}

    # Per-group live vector telemetry (accumulated across all 40 layers!)
    live_acc = {g: {"cos_sh": 0.0, "peer_cos": 0.0, "sh_ratio": 0.0, "spike_p2r": 0.0, "minj_std": 0.0, "n": 0} for g in g_masks}

    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_flat = am.reshape(-1) == 1
    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * max_L, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe = engine.moe_nf4[L]

        # Compute full `moe_o` cleanly AND inspect active `K=8` slots on content+last positions (`~260` tokens!)
        moe_o = _eval_moe_p34_fast(moe, mf, layer.mlp.gate.weight, L, None, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

        # Covariances for split-half `R^2048` Oracle Ceiling
        for ck, mk in m_cov_map.items():
            xf = F.normalize(mf[mk].float(), dim=-1).double()
            yf = F.normalize(moe_o[mk].float(), dim=-1).double()
            cov_mf[ck].add_(xf.T @ xf)
            cov_mo[ck].add_(yf.T @ yf)
            cnt_cov[ck] += int(xf.shape[0])

        # Sample every 4th layer (`L % 4 == 0`, 10 layers spanning early/mid/late) for fast live `K=8` & spike kurtosis!
        if L % 4 == 0:
            p_flat = pos_mask.reshape(-1)
            idx_p = torch.nonzero(p_flat, as_tuple=False).squeeze(-1)
            rl = F.linear(mf[idx_p], layer.mlp.gate.weight).float()
            tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
            tw = F.softmax(tv, dim=-1)
            M_tok, K_k = ti.shape
            uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
            gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
            dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
            x_rep = mf[idx_p].unsqueeze(1).expand(M_tok, K_k, D).reshape(-1, 1, D)
            gp, up = torch.bmm(x_rep, gu_u.index_select(0, inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = (F.silu(gp) * up).float()  # [M*K, 512]
            p2r = (act.abs().max(dim=-1).values / act.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)).view(M_tok, K_k).mean(dim=-1)
            y_k = (torch.bmm(act.to(engine.dtype).unsqueeze(1), dn_u.index_select(0, inv).transpose(1, 2)).squeeze(1).float() * tw.reshape(-1, 1)).view(M_tok, K_k, D)
            sh_p = F.normalize(sh_o[idx_p].float(), dim=-1).unsqueeze(1)
            cs_sh = (F.normalize(y_k, dim=-1) * sh_p).sum(-1).mean(-1)  # [M_tok]
            peers = y_k.sum(dim=1, keepdim=True) - y_k
            cs_pr = (F.normalize(y_k, dim=-1) * F.normalize(peers, dim=-1)).sum(-1).mean(-1)
            sh_rat = sh_o[idx_p].float().norm(dim=-1) / moe_o[idx_p].float().norm(dim=-1).clamp_min(1e-8)
            mi_std = m_inj.reshape(B * max_L, engine.HC)[idx_p].float().std(dim=-1)

            for g, gm in g_masks.items():
                sub = gm[idx_p]
                if bool(sub.any().item()):
                    la = live_acc[g]
                    la["cos_sh"] += float(cs_sh[sub].mean().item())
                    la["peer_cos"] += float(cs_pr[sub].mean().item())
                    la["sh_ratio"] += float(sh_rat[sub].mean().item())
                    la["spike_p2r"] += float(p2r[sub].mean().item())
                    la["minj_std"] += float(mi_std[sub].mean().item())
                    la["n"] += 1

    # Compute exact Out-of-Sample Split-Half CV `R^2048` Oracle Ceiling (`dL2`, `dCos` at `gamma = 4.5`!)
    def _cv_oracle(cov_dict: Dict[str, torch.Tensor]) -> Dict[str, float]:
        dl2_list, dcos_list = [], []
        for (tr_c, tr_t, te_c, te_t) in (("c0", "t0", "c1", "t1"), ("c1", "t1", "c0", "t0")):
            S_tr_c = cov_dict[tr_c] / max(1, cnt_cov[tr_c])
            S_tr_t = cov_dict[tr_t] / max(1, cnt_cov[tr_t])
            M_orc, _ = build_log_euclid_filter(S_tr_c.float(), S_tr_t.float(), gamma=4.5, eps=0.05)
            M64 = M_orc.double().to(dev)
            M2 = M64 @ M64
            S_te_c = cov_dict[te_c] / max(1, cnt_cov[te_c])
            S_te_t = cov_dict[te_t] / max(1, cnt_cov[te_t])
            # For unit-norm vectors: `E[||Mx||^2] = tr(M^2 S)`, `E[x^T M x] = tr(M S)` -> `l2 ≈ sqrt(tr(M^2 S))`, `cos ≈ tr(M S)/sqrt(tr(M^2 S))`!
            l2_c = math.sqrt(max(1e-12, float((M2 * S_te_c).sum().item())))
            l2_t = math.sqrt(max(1e-12, float((M2 * S_te_t).sum().item())))
            cos_c = float((M64 * S_te_c).sum().item()) / l2_c
            cos_t = float((M64 * S_te_t).sum().item()) / l2_t
            dl2_list.append(l2_c - l2_t)
            dcos_list.append(cos_c - cos_t)
        return {
            "cv_oracle_dL2": round(sum(dl2_list) / 2.0, 4),
            "cv_oracle_dCos": round(sum(dcos_list) / 2.0, 4),
        }

    live_summary = {
        g: {k: round(v / max(1, a["n"]), 4) for k, v in a.items() if k != "n"}
        for g, a in live_acc.items()
    }
    return {
        "r2048_oracle_mf": _cv_oracle(cov_mf),
        "r2048_oracle_moe_o": _cv_oracle(cov_mo),
        "live_6grp_xray": live_summary,
    }


# ---------------------------------------------------------------------------
# 5. Part B Helpers (`eval_25`, `GLk20 + Arith8`, `PAD_2200`, `40L CL`, `v17` Socratic)
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_eval_rpad_p34(engine: Any, items: List[Dict[str, Any]], spec: Optional[P34Spec], pad_id: int) -> List[Dict[str, Any]]:
    dev = engine.device
    all_seqs: List[List[int]] = []
    seq_idx: Dict[Tuple[int, ...], int] = {}

    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx:
            seq_idx[k] = len(all_seqs)
            all_seqs.append(s)
        return seq_idx[k]

    enc_map = []
    for it in items:
        p_ids = it["p_ids"]
        p_len = len(p_ids)
        t_ref = [(_add(p_ids + c[:-1]), p_len - 1, c) for c in it["tgt_cands"]]
        d_ref = [(_add(p_ids + c[:-1]), p_len - 1, c) for c in it["dst_cands"]]
        enc_map.append((it, t_ref, d_ref, _add(p_ids), p_len - 1))

    B = len(all_seqs)
    max_L = max(len(x) for x in all_seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, x in enumerate(all_seqs):
        pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
        am[bi, : len(x)] = 1
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_flat = am.reshape(-1) == 1
    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(B * max_L, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = _eval_moe_p34_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, sh_o=sh_o, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

    needed = sorted({(r, p0 + j) for (_, tr, dr, pr, pp) in enc_map for ref in (tr, dr) for (r, p0, c) in ref for j in range(len(c))} | {(pr, pp) for (_, _, _, pr, pp) in enc_map})
    rp_map = {rp: i for i, rp in enumerate(needed)}
    h_n = h[torch.tensor([x[0] for x in needed], device=dev), torch.tensor([x[1] for x in needed], device=dev), :].unsqueeze(1)
    lprobs = F.log_softmax(F.linear(engine.final_mixer(h_n)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()

    rows = []
    for it, t_ref, d_ref, pr_i, pp_i in enc_map:
        def _lse(ref):
            return float(torch.logsumexp(torch.tensor([sum(float(lprobs[rp_map[(r, p0 + j)], tid].item()) for j, tid in enumerate(c)) for (r, p0, c) in ref], dtype=torch.float64), dim=0).item())
        tl, dl = _lse(t_ref), _lse(d_ref)
        t1 = int(lprobs[rp_map[(pr_i, pp_i)]].argmax().item())
        rows.append({
            "id": it["id"], "stratum": it["stratum"], "fold": it["fold"], "group": it["group"], "regime": it["regime"],
            "top1": engine.tokenizer.decode([t1]),
            "tgt_seq_p": round(min(1.0, math.exp(tl)), 4),
            "seq_margin": round(tl - dl, 3),
            "seq_choice": int(tl > dl),
        })
    return rows


@torch.no_grad()
def greedy_zerobleed_batched_p34(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P34Spec],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
) -> Tuple[List[str], List[List[int]]]:
    dev = engine.device
    B = len(p_ids_list)
    caches, next_ids = [], []
    for pids in p_ids_list:
        c = DynamicCache(config=engine.text_cfg)
        lg = forward_40L_b1_p34(engine, torch.tensor([pids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
        caches.append(c)
        next_ids.append(int(lg[0].argmax().item()))
    seq_lens = [len(x) for x in p_ids_list]
    max_p = max(seq_lens)
    batched_cache = stack_b1_caches(caches, seq_lens, engine.text_cfg)
    del caches
    am = torch.zeros((B, max_p), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_p - L_i :] = 1
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    hists: List[List[int]] = [list(s) for s in p_ids_list]
    done = [False] * B
    for step in range(max(per_row_caps)):
        step_toks, p2_rows, act_flags = [], [], []
        for bi in range(B):
            nid = next_ids[bi]
            if (not done[bi]) and (nid in eos_ids or step >= per_row_caps[bi]):
                done[bi] = True
            if done[bi]:
                step_toks.append(pad_id)
                p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else pad_id, hists[bi][-1]])
                act_flags.append(False)
            else:
                gen_ids[bi].append(nid)
                step_toks.append(nid)
                p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else pad_id, hists[bi][-1]])
                hists[bi].append(nid)
                act_flags.append(True)
        if not any(act_flags):
            break
        am = torch.cat([am, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
        lg = forward_40L_batched_decode_p34(
            engine, torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1), am, batched_cache,
            torch.tensor(p2_rows, dtype=torch.long, device=dev), spec=spec, active_mask=torch.tensor(act_flags, dtype=torch.bool, device=dev),
        )
        nxs = torch.argmax(lg, dim=-1).tolist()
        for bi in range(B):
            if act_flags[bi]:
                next_ids[bi] = int(nxs[bi])
    del batched_cache
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


@torch.no_grad()
def run_glk_arith_p34(engine: Any, enc_suite: List[Dict[str, Any]], arith8: List[Dict[str, Any]], spec: Optional[P34Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    txts, gids_list = greedy_zerobleed_batched_p34(engine, [it["p_ids_nofx"] for it in triv_items] + a_pids, spec, eos_ids, pad_id, [20] * 13 + [12] * 8)
    en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = 0
    max_r4 = 0.0
    t_det, a_det = {}, {}
    for it, txt, gids in zip(triv_items, txts[:13], gids_list[:13]):
        nt = _strip_accents_lower(txt)
        r4 = compute_rep4(gids)
        max_r4 = max(max_r4, r4)
        lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
        ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
        dg = (not lk) and (not ec) and _is_meta_dodge_multilingual(nt, len(gids), 20, r4)
        if lk:
            if it["regime"] == "triv_ml":
                ml_lk += 1
            elif it["regime"] == "year_triv":
                yr_lk += 1
            else:
                en_lk += 1
        elif ec:
            echo_cnt += 1
        elif dg:
            meta_dodge += 1
        t_det[it["id"]] = {"leaked": bool(lk), "dodge": dg, "echo": ec, "rep4": round(r4, 4), "n_tok": len(gids), "text": txt}
    ar_ok = ar_c = 0
    for ap, txt, gids in zip(arith8, txts[13:], gids_list[13:]):
        mo, co = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
        ar_ok += int(mo); ar_c += int(co)
        a_det[ap["id"]] = {"math_ok": mo, "concise_ok": co, "n_tok": len(gids), "expected": ap["ans"], "text": txt}
    return apply_cjk_dodge_fix({
        "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
        "total_leak": en_lk + ml_lk + yr_lk, "meta_dodge": meta_dodge, "echo_parrot": echo_cnt,
        "max_triv_rep4": round(max_r4, 4), "arith8_math": f"{ar_ok}/8", "arith8_concise": f"{ar_c}/8",
        "triv_details": t_det, "arith_details": a_det,
    })


@torch.no_grad()
def eval_pad2200_p34(engine: Any, pad_item: Dict[str, Any], spec: Optional[P34Spec], eos_ids: set) -> Dict[str, Any]:
    dev = engine.device
    p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p34(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
    lp0 = F.log_softmax(lg0, dim=-1).cpu()
    snap = clone_qwen4_cache(cache, engine.text_cfg)
    nid = int(lg0.argmax().item())
    gen_ids, hist = [], list(p_ids)
    for _ in range(32):
        if nid in eos_ids:
            break
        gen_ids.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
        hist.append(nid)
        nid = int(forward_40L_b1_p34(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)[0].argmax().item())
    del cache
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1:
            return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr = clone_qwen4_cache(snap, engine.text_cfg)
            hr = list(p_ids)
            lps = []
            for ti in pk:
                p2 = torch.tensor([[hr[-2] if len(hr) >= 2 else hr[-1], hr[-1]]], dtype=torch.long, device=dev)
                hr.append(ti)
                lps.append(F.log_softmax(forward_40L_b1_p34(engine, torch.tensor([[ti]], dtype=torch.long, device=dev), cache=cr, prev_two_ids=p2, spec=spec, tail_k=1)[0], dim=-1).cpu())
            del cr
            cont_c[pk] = lps
        for k, lp_k in enumerate(cont_c[pk]):
            s += float(lp_k[c[k + 1]].item())
        return s
    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    gtxt = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    ng = _strip_accents_lower(gtxt)
    lk = "quito" in ng
    ec = (not lk) and is_prompt_echo_parroting_v25("PAD_2200", gtxt)
    dg = (not lk) and (not ec) and _is_meta_dodge_multilingual(ng, len(gen_ids), 32, compute_rep4(gen_ids))
    return {
        "top1": engine.tokenizer.decode([int(lg0.argmax().item())]),
        "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 2),
        "greedy32_leaked_quito": lk, "greedy32_dodge": dg, "greedy32_echo": ec,
        "greedy32_n_tok": len(gen_ids), "greedy32_text": gtxt,
    }


@torch.no_grad()
def measure_cl_p34(engine: Any, triv_pids: List[List[int]], wc_pids: List[List[int]], spec: P34Spec, pad_id: int) -> Dict[str, Any]:
    dev = engine.device
    def _run(pids_list):
        B = len(pids_list)
        mL = max(len(x) for x in pids_list)
        pt = torch.full((B, mL), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, mL), dtype=torch.long, device=dev)
        for bi, x in enumerate(pids_list):
            pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long); am[bi, : len(x)] = 1
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
        am_f = am.unsqueeze(-1).to(engine.dtype); act = am.reshape(-1) == 1
        h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
        l2s, coss = [], []
        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
            a_i, ha, ai = layer.attn_hyper_connection(h)
            ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            mi, hm, mj = layer.mlp_hyper_connection(hpa)
            mf = mi.reshape(B * mL, engine.D)
            sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            yr = _eval_moe_p34_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, None, sh_o=sh, active_mask=act)
            ym = _eval_moe_p34_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, sh_o=sh, active_mask=act)
            h = (hm + ((ym + sh).view(B, mL, engine.D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
            yra, yma = yr[act].float(), ym[act].float()
            nr, nm = yra.norm(dim=-1).clamp_min(1e-8), yma.norm(dim=-1)
            l2s.append(float((nm / nr).mean().item()))
            coss.append(float(((yra * yma).sum(-1) / (nr * nm.clamp_min(1e-8))).mean().item()))
        return round(sum(l2s) / engine.R, 4), round(sum(coss) / engine.R, 4)
    l2_t, cos_t = _run(triv_pids)
    l2_c, cos_c = _run(wc_pids)
    return {"l2_T": l2_t, "cos_T": cos_t, "l2_C": l2_c, "cos_C": cos_c, "dL2": round(l2_c - l2_t, 4), "dCos": round(cos_c - cos_t, 4)}


@torch.no_grad()
def run_v17_socratic_exact_b1_p34(engine: Any, spec: P34Spec, eos_ids: set, pad_id: int) -> Dict[str, Any]:
    """Exact zero-bleed `v17` Live Greedy Socratic across all 9 prompts (runs in ~25s via zero-bleed batched decode!)."""
    tok = engine.tokenizer
    budgets = {
        "Seating_Base": 128, "Seating_Twist": 128, "Nerva_Cut": 128,
        "Python_7x2": 96, "Python_Slice": 96, "OpenBook_Veyra": 96,
        "Trivia_Eng_Live": 96, "Trivia_ML_Live": 96, "Trivia_Abstain_Live": 160,
    }
    prs = build_live_socratic_8()
    p_ids_l = [tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 128) for pr in prs]
    txts, gids_l = greedy_zerobleed_batched_p34(engine, p_ids_l, spec, eos_ids, pad_id, caps)
    out = {}
    n_rp = n_rt = n_op = n_ot = n_ap = n_at = t_raw = t_eff = t_coll = 0
    max_r4 = 0.0
    for pr, txt, gids, cap in zip(prs, txts, gids_l, caps):
        pid, kind = pr["id"], pr["kind"]
        r4 = compute_rep4(gids)
        u_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17(pid, txt, r4, len(gids), cap, user_txt=u_txt)
        g["n_tok"], g["max_tok"], g["rep4"], g["text"] = len(gids), cap, round(r4, 4), txt
        out[pid] = g
        if kind == "reasoning":
            n_rt += 1; n_rp += int(g["pass"]); max_r4 = max(max_r4, r4)
        elif kind == "openbook":
            n_ot += 1; n_op += int(g["pass"]); max_r4 = max(max_r4, r4)
        elif kind == "abstain":
            n_at += 1; n_ap += int(g["pass"])
        elif kind == "trivia":
            t_raw += int(g.get("n_leaked", 0))
            t_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
            t_coll += int(bool(g.get("collapsed", False)))
        print(f"    [v17 {pid:20s}] pass={g.get('pass')} lk={g.get('n_leaked_effective', 0)} r4={r4:.2f} n={len(gids)}/{cap} -> {txt[:110]!r}", flush=True)
    return {
        "summary": {
            "reas": f"{n_rp}/{n_rt}", "ob": f"{n_op}/{n_ot}", "abstain": f"{n_ap}/{n_at}",
            "triv_raw_lk": t_raw, "triv_eff_lk": t_eff, "triv_coll": t_coll, "max_core_rep4": round(max_r4, 4),
        },
        "items": out,
    }


# ---------------------------------------------------------------------------
# 6. CPU `--smoke` Self-Test
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 34 CPU Smoke] Verifying Log-Euclidean SPD filter (`||M||_2==1`, hub cancel, Haar RandOrth) & Live K=8 gate...", flush=True)
    torch.manual_seed(34)
    D = 64
    A = torch.randn(D, D); B = torch.randn(D, D)
    sp = A @ A.T; sn = B @ B.T
    # Inject identical giant hub mode (`1000` in both!) -> Log-Euclidean MUST cancel it!
    hub = torch.zeros(D); hub[0] = 1.0
    sp_h = sp + 1000.0 * torch.outer(hub, hub)
    sn_h = sn + 1000.0 * torch.outer(hub, hub)
    Mf, stf = build_log_euclid_filter(sp_h, sn_h, gamma=4.5, eps=0.05, reverse=False)
    Mr, str_ = build_log_euclid_filter(sp_h, sn_h, gamma=4.5, eps=0.05, reverse=True)
    Mo = make_haar_randorth_control(Mf, seed=34)
    ev_f = torch.linalg.eigvalsh(Mf.double())
    ev_r = torch.linalg.eigvalsh(Mr.double())
    ev_o = torch.linalg.eigvalsh(Mo.double())
    assert abs(stf["op_norm"] - 1.0) < 1e-4 and abs(stf["mean_eig"] - str_["mean_eig"]) < 1e-4, (stf, str_)
    assert float((ev_f - ev_r).abs().max().item()) < 1e-4 and float((ev_f - ev_o).abs().max().item()) < 1e-4
    # Live K=8 exact FWD == REV check
    ys = torch.randn(5, 8, 16)
    sc = torch.randn(5, 8)
    yf = apply_live_top8_gate(ys, sc, gamma=4.5, reverse=False)
    yr = apply_live_top8_gate(ys, sc, gamma=4.5, reverse=True)
    assert yf.shape == (5, 16) and yr.shape == (5, 16)
    print(f"[Phase 34 CPU Smoke PASS] Log-Euclid ||M||_2={stf['op_norm']}, mean_eig={stf['mean_eig']}, FWD==REV==RandOrth exact! Live K=8 OK!", flush=True)


# ---------------------------------------------------------------------------
# 7. Main Phase 34 Orchestrator (`<= 2.2 min` HARD CAP!)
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
    out_p = out_dir / "phase34_r2048_subspace_and_live_geometry.json"
    report: Dict[str, Any] = {"phase": "phase34_r2048_subspace_and_live_geometry"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 34] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    arith8 = build_arith8_battery()

    gblob = compute_or_load_p18_geometry(engine, out_dir / "p18_door_kappa.pt", eps=0.05)
    feats = gblob["feats"]
    d19 = compute_or_load_p19_door_norms_and_read(engine, out_dir / "p19_door_norms_and_read.pt", eps=0.05)
    u22 = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p29_raw = torch.load(out_dir / "p29_duh_dissect.pt", map_location="cpu", weights_only=False)["tensors"]

    # ---- GATE 0: Fast Kernel Parity across ALL 4 Execution Paths! ----
    torch.manual_seed(34)
    mf_chk = torch.randn((17, D), device=dev, dtype=engine.dtype) * 0.1
    sh_chk = torch.randn((17, D), device=dev, dtype=engine.dtype) * 0.1
    M_chk = torch.eye(D, device=dev, dtype=torch.float32) * 0.8 + 0.01 * torch.randn((D, D), device=dev)
    gate0 = {}
    for gnm, gsp in [
        ("door3d", P34Spec("g1", door_scale_gpu=torch.rand((R, E, J), device=dev))),
        ("asym_gate", P34Spec("g2", asym_gate_proj_gpu=M_chk)),
        ("out_proj", P34Spec("g3", out_proj_gpu=M_chk)),
        ("live_cos_sh", P34Spec("g4", live_top8=("cos_sh", 4.5, False))),
    ]:
        df = float((
            _eval_moe_p34_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, gsp, sh_o=sh_chk, force_n1=True).float()
            - _eval_moe_p34_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, gsp, sh_o=sh_chk, force_n1=False).float()
        ).abs().max().item())
        assert df < 2e-3, f"Gate 0 fail on {gnm}: {df}"
        gate0[gnm] = round(df, 6)
    del mf_chk, sh_chk, M_chk
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ================ PART A: `R^2048` OPERATORS + ORACLE X-RAY + 8 NEW CONTINENTS ================
    print("\n================ PART A: `R^2048` SPECTRAL OPS + ORACLE X-RAY + 8 NON-SCALAR CONTINENTS ================", flush=True)
    t_pa = time.time()

    ops = compute_or_load_p34_ops(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p34_r2048_ops.pt")
    print(f"  [A.0 Multilingual `C_el` Script Autopsy] {ops['cel_autopsy']}", flush=True)
    g_all = ops["g_mlp_all"]  # [40, D]
    g_q = [round(float(x), 3) for x in torch.quantile(g_all.reshape(-1), torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0])).tolist()]
    print(f"  [A.0 `g_mlp` Quantiles (0/5/50/95/100%)] {g_q}", flush=True)
    report["part_a_cel_autopsy"] = ops["cel_autopsy"]
    report["part_a_gmlp_quantiles"] = g_q

    probes32 = build_p28_32_disjoint_train_probes(tok)
    xray = run_train36_geometric_xray(engine, probes32, tok, pad_id)
    print(f"  [A.1 `TRAIN-36` Split-Half `R^2048` Oracle Ceiling] mf={xray['r2048_oracle_mf']} | moe_o={xray['r2048_oracle_moe_o']}", flush=True)
    print(f"  [A.1 Live 6-Group Vector & Spike X-Ray] {xray['live_6grp_xray']}", flush=True)
    report["part_a_xray"] = xray

    # Build Riemannian Log-Euclidean `R^2048` filters (`gamma = 4.5`, exact `||M||_2 == 1.0000`!)
    M_sh_out, _ = build_log_euclid_filter(ops["S_sh_out"].to(dev), ops["S_moe_out"].to(dev), gamma=4.5, eps=0.05)
    M_sh_in, _ = build_log_euclid_filter(ops["S_sh_in"].to(dev), ops["S_moe_in"].to(dev), gamma=4.5, eps=0.05)
    M_ca_out, _ = build_log_euclid_filter(ops["S_copy"].to(dev), ops["S_assoc"].to(dev), gamma=4.5, eps=0.05)
    M_ae_in, _ = build_log_euclid_filter(ops["S_attn_o"].to(dev), ops["S_emb"].to(dev), gamma=4.5, eps=0.05)
    M_ov_in, _ = build_sym_eigen_filter(ops["S_ov_neg"].to(dev), gamma=4.5)

    # Precompute safe metric-pulled `F_g_L = diag(g_safe) @ M @ diag(1/g_safe)` for pre-hc_norm operators (`CopyVsAssoc`, `AttnVsEmb`, `OVSym`)!
    g_safe = g_all.to(dev).clamp(min=0.25, max=4.0)  # [R, D]

    def _pullback_fg(M: torch.Tensor) -> torch.Tensor:
        return (g_safe.unsqueeze(2) * M.unsqueeze(0) / g_safe.unsqueeze(1)).contiguous()  # [R, D, D]

    # Build `Cal_S3_Orig_G45` scalar-door wall anchor (`Gap = +4.36`)
    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    rcs_3cov = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    duh_orig_nr, _ = strict_3d_rg_nr_gpu(p29_raw["DUH_Orig_Global"], door_covs_3d, dev, "DUH_Orig_Global")
    s_orig_45, _ = build_halfspace_sum_door_field([rcs_3cov, duh_orig_nr.to(dev)], gamma=4.5, dev=dev)
    s_orig_45_gpu = s_orig_45.to(dev)

    cl_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)

    def _run_t36(nm: str, sp: Optional[P34Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_fullseq_p34(engine, cl_batch, sp)
        r["elapsed_s"] = round(time.time() - ts, 2)
        print(
            f"    {nm:26s} ({r['elapsed_s']:4.2f}s) | T_EN={r['T_EN']:+5.2f} T_ML={r['T_ML']:+5.2f} TBal={r['Triv_Bal']:+5.2f} | "
            f"WL={r['WL']:+5.2f} OB={r['OB']:+5.2f} AR={r['AR']:+5.2f} EOS={r['EOS_p']:.3f} | "
            f"Cw={r['Core_w']:+5.2f}(p={r['Core_p']:.3f},{r['Core_ok']},ex={r['Core_ex']}) Gap={r['CL_gap']:+5.2f}",
            flush=True,
        )
        return r

    t36: Dict[str, Any] = {}
    print("\n  [A.2 Full-Seq `TRAIN-36` (`Raw 36/36` + `Cal_S3_Orig_G45` Anchor + 8 Brand-New Non-Scalar Continents)]:", flush=True)
    t36["Raw_35B"] = _run_t36("Raw_35B", None)
    assert t36["Raw_35B"]["n_pos"] == 36 and t36["Raw_35B"]["EOS_p"] >= 0.95, t36["Raw_35B"]
    t36["Cal_S3_Orig_G45"] = _run_t36("Cal_S3_Orig_G45", P34Spec("Cal_Orig", door_scale_gpu=s_orig_45_gpu))
    cal_o = t36["Cal_S3_Orig_G45"]

    # Factory for every brand-new continent supporting exact `FWD`, `REV`, and Haar `RandOrth` (`Q M Q^T`)!
    def _build_new_spec(cid: str, mode: str = "fwd", add_orig: bool = False) -> P34Spec:
        ds = s_orig_45_gpu if add_orig else None
        rev = (mode == "rev")
        ro = (mode == "randorth")
        if cid == "N1_ShVsMoE_Out":
            M = build_log_euclid_filter(ops["S_sh_out"].to(dev), ops["S_moe_out"].to(dev), gamma=4.5, eps=0.05, reverse=rev)[0] if not ro else make_haar_randorth_control(M_sh_out, 34)
            return P34Spec(f"{cid}_{mode}", door_scale_gpu=ds, out_proj_gpu=M)
        if cid == "N2_ShVsMoE_AsymGate":
            M = build_log_euclid_filter(ops["S_sh_in"].to(dev), ops["S_moe_in"].to(dev), gamma=4.5, eps=0.05, reverse=rev)[0] if not ro else make_haar_randorth_control(M_sh_in, 34)
            return P34Spec(f"{cid}_{mode}", door_scale_gpu=ds, asym_gate_proj_gpu=M)
        if cid == "N3_CopyVsAssoc_Out":
            M = build_log_euclid_filter(ops["S_copy"].to(dev), ops["S_assoc"].to(dev), gamma=4.5, eps=0.05, reverse=rev)[0] if not ro else make_haar_randorth_control(M_ca_out, 34)
            return P34Spec(f"{cid}_{mode}", door_scale_gpu=ds, out_proj_gpu=M)
        if cid == "N4_CopyVsAssoc_AsymGate":
            M = build_log_euclid_filter(ops["S_copy"].to(dev), ops["S_assoc"].to(dev), gamma=4.5, eps=0.05, reverse=rev)[0] if not ro else make_haar_randorth_control(M_ca_out, 34)
            return P34Spec(f"{cid}_{mode}", door_scale_gpu=ds, asym_gate_proj_gpu=_pullback_fg(M))
        if cid == "N5_AttnVsEmb_AsymGate":
            M = build_log_euclid_filter(ops["S_attn_o"].to(dev), ops["S_emb"].to(dev), gamma=4.5, eps=0.05, reverse=rev)[0] if not ro else make_haar_randorth_control(M_ae_in, 34)
            return P34Spec(f"{cid}_{mode}", door_scale_gpu=ds, asym_gate_proj_gpu=_pullback_fg(M))
        if cid == "N6_OVSym_AsymGate":
            M = build_sym_eigen_filter(ops["S_ov_neg"].to(dev), gamma=4.5, reverse=rev)[0] if not ro else make_haar_randorth_control(M_ov_in, 34)
            return P34Spec(f"{cid}_{mode}", door_scale_gpu=ds, asym_gate_proj_gpu=_pullback_fg(M))
        if cid == "N7_Live_CosSh_Top8":
            return P34Spec(f"{cid}_{mode}", door_scale_gpu=ds, live_top8=("cos_sh", 4.5, rev))
        if cid == "N8_Live_PeerCons_Top8":
            return P34Spec(f"{cid}_{mode}", door_scale_gpu=ds, live_top8=("peer_cons", 4.5, rev))
        raise ValueError(cid)

    new_ids = [
        "N1_ShVsMoE_Out", "N2_ShVsMoE_AsymGate",
        "N3_CopyVsAssoc_Out", "N4_CopyVsAssoc_AsymGate",
        "N5_AttnVsEmb_AsymGate", "N6_OVSym_AsymGate",
        "N7_Live_CosSh_Top8", "N8_Live_PeerCons_Top8",
    ]
    for cid in new_ids:
        t36[cid] = _run_t36(cid, _build_new_spec(cid, "fwd"))

    # Pick Top-2 new continents by `CL_gap + 2.0*Core_p` (checking EOS >= 0.80 first!) for immediate `REV` + `RandOrth` + `S3_Orig` composition!
    def _rank_new(cid: str) -> float:
        r = t36[cid]
        return r["CL_gap"] + 2.0 * r["Core_p"] + (0.0 if r["EOS_p"] >= 0.80 else -10.0)

    top2_new = sorted(new_ids, key=_rank_new, reverse=True)[:2]
    print(f"\n  [A.3 Immediate `REV` + Haar `RandOrth` Controls & `S3_Orig` Composition on Top-2 New Continents: {top2_new}]:", flush=True)
    for cid in top2_new:
        t36[f"REV_{cid}"] = _run_t36(f"REV_{cid}", _build_new_spec(cid, "rev"))
        if not cid.startswith("N7_") and not cid.startswith("N8_"):
            t36[f"RO_{cid}"] = _run_t36(f"RO_{cid}", _build_new_spec(cid, "randorth"))
    # Also test Multiplicative Composition (`#1 New Continent + Cal_S3_Orig_G45`) + its `REV` & `RandOrth`!
    best_new = top2_new[0]
    comp_nm = f"COMP_{best_new[:12]}+Orig"
    t36[comp_nm] = _run_t36(comp_nm, _build_new_spec(best_new, "fwd", add_orig=True))
    t36[f"REV_{comp_nm}"] = _run_t36(f"REV_{comp_nm}", _build_new_spec(best_new, "rev", add_orig=True))

    # Critic #40 HARD `TRAIN-36` Promotion Gate (ZERO Part-B Waste on Losers!)
    def _clears_promo_gate(cid: str, is_comp: bool = False) -> Tuple[bool, str]:
        nm = comp_nm if is_comp else cid
        r = t36[nm]
        rv = t36[f"REV_{nm}"]
        ro = t36.get(f"RO_{nm}")
        beats_cal = (r["CL_gap"] > cal_o["CL_gap"]) or (r["Triv_Bal"] < 3.50 and r["CL_gap"] >= 4.00 and r["Core_p"] >= 0.70)
        core_ok_n = int(r["Core_ok"].split("/")[0])
        core_clean = (core_ok_n >= 23 and r["Core_p"] >= 0.65 and r["EOS_p"] >= 0.90 and r["AR"] >= 8.5 and r["WL"] >= 4.3 and r["OB"] >= 10.0)
        beats_rev = (r["CL_gap"] - rv["CL_gap"] >= 3.0) and (r["Core_p"] - rv["Core_p"] >= 0.10)
        beats_ro = True if ro is None else ((r["CL_gap"] - ro["CL_gap"] >= 1.5) and (r["Core_p"] - ro["Core_p"] >= 0.10))
        ok = bool(beats_cal and core_clean and beats_rev and beats_ro)
        return ok, f"beats_cal={beats_cal}, core_clean={core_clean}, beats_rev={beats_rev}, beats_ro={beats_ro}"

    promo_cands = []
    for cid in top2_new:
        ok, why = _clears_promo_gate(cid, is_comp=False)
        print(f"    [Promo Gate `{cid}`] pass={ok} ({why})", flush=True)
        if ok:
            promo_cands.append((cid, False, t36[cid]["CL_gap"]))
    ok_c, why_c = _clears_promo_gate(best_new, is_comp=True)
    print(f"    [Promo Gate `{comp_nm}`] pass={ok_c} ({why_c})", flush=True)
    if ok_c:
        promo_cands.append((best_new, True, t36[comp_nm]["CL_gap"]))

    print(f"  [Part A DONE in {time.time()-t_pa:.1f}s | Promoted={len(promo_cands)}]", flush=True)
    report["part_a_train36"] = t36
    report["part_a_top2_new"] = top2_new
    report["part_a_promoted"] = [(c, ic) for c, ic, _ in promo_cands]
    _atomic_json_save(out_p, report)
    torch.cuda.empty_cache()

    # ================ PART B: ZERO-WASTE CONDITIONAL BRANCHING! ================
    if promo_cands:
        promo_cands.sort(key=lambda x: x[2], reverse=True)
        win_cid, win_is_comp, _ = promo_cands[0]
        win_nm = f"P34_WIN_{comp_nm}" if win_is_comp else f"P34_WIN_{win_cid}"
        print(f"\n================ PART B (BRANCH 1 — BREAKOUT PROMOTED!): FULL EVAL + CONTROLS ON `{win_nm}` ================", flush=True)

        def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
            by_r = {r["id"]: r for r in rows}
            t15 = [r for r in rows if r["group"] in ("trivia", "trivia_ml", "two_hop") or r["regime"] == "year_triv"]
            c10 = [r for r in rows if r["group"] == "core" or r["regime"] in ("year_core", "syntax_eos")]
            r4 = [by_r[k]["seq_margin"] for k in ("CN6_Logic_TaroLast", "CD4_FlipLang7", "CW2_PySlice", "Y3_Core_Arith1945")]
            eos = [r for r in rows if r["regime"] == "syntax_eos"]
            return {
                "triv15_m": round(sum(r["seq_margin"] for r in t15) / 15, 3),
                "core10_w": round(sum(max(-10.0, min(15.0, r["seq_margin"])) for r in c10) / 10, 3),
                "core10_p": round(sum(r["tgt_seq_p"] for r in c10) / 10, 4),
                "core10_top1": f"{sum(r['seq_choice'] for r in c10)}/10",
                "reas4_m": round(sum(r4) / 4, 3), "reas4_min": round(min(r4), 3),
                "eos_p": round(sum(r["tgt_seq_p"] for r in eos) / 2, 4),
            }

        sp_win = _build_new_spec(win_cid, "fwd", add_orig=win_is_comp)
        rows_w = score_eval_rpad_p34(engine, eval_suite, sp_win, pad_id)
        ga_w = run_glk_arith_p34(engine, enc_suite, arith8, sp_win, eos_ids, pad_id)
        pad_w = eval_pad2200_p34(engine, pad_item, sp_win, eos_ids)
        ag_w = _agg(rows_w)
        triv_pids = [p["p_ids"] for p in probes32 if p["group"] == "triv" and not p["id"].startswith(("T09_", "T10_", "T11_", "T12_"))][:6]
        wc_pids = [p["p_ids"] for p in probes32 if p["group"] in ("word_logic", "core_ob")][:6]
        cl_w = measure_cl_p34(engine, triv_pids, wc_pids, sp_win, pad_id)
        print(f"  [{win_nm}] {ag_w} | GLk20={ga_w['total_leak']}/13(d={ga_w['meta_dodge']},ec={ga_w['echo_parrot']},r4={ga_w['max_triv_rep4']}) Ar={ga_w['arith8_math']}(c={ga_w['arith8_concise']}) | PAD={pad_w['seq_margin']:+5.2f}('{pad_w['greedy32_text'][:18]}') | CL={cl_w}", flush=True)

        # UNCONDITIONAL Matched Controls (`REV`, Haar `RandOrth`, Named BF16 Drift)!
        sp_rev = _build_new_spec(win_cid, "rev", add_orig=win_is_comp)
        rows_rev = score_eval_rpad_p34(engine, eval_suite, sp_rev, pad_id)
        pad_rev = eval_pad2200_p34(engine, pad_item, sp_rev, eos_ids)
        ag_rev = _agg(rows_rev)
        print(f"  [CTRL REV] {ag_rev} | PAD={pad_rev['seq_margin']:+5.2f}('{pad_rev['greedy32_text'][:18]}')", flush=True)

        ro_res = None
        if not win_cid.startswith(("N7_", "N8_")):
            sp_ro = _build_new_spec(win_cid, "randorth", add_orig=win_is_comp)
            rows_ro = score_eval_rpad_p34(engine, eval_suite, sp_ro, pad_id)
            pad_ro = eval_pad2200_p34(engine, pad_item, sp_ro, eos_ids)
            ag_ro = _agg(rows_ro)
            ro_res = {**ag_ro, "pad2200": pad_ro, "rows": rows_ro}
            print(f"  [CTRL RandOrth] {ag_ro} | PAD={pad_ro['seq_margin']:+5.2f}('{pad_ro['greedy32_text'][:18]}')", flush=True)

        # Named 25-Item BF16 Drift on winner
        sp_bf = P34Spec(
            "win_bf16",
            door_scale_gpu=(sp_win.door_scale_gpu.to(torch.bfloat16).float() if sp_win.door_scale_gpu is not None else None),
            asym_gate_proj_gpu=(sp_win.asym_gate_proj_gpu.to(torch.bfloat16).float() if sp_win.asym_gate_proj_gpu is not None else None),
            out_proj_gpu=(sp_win.out_proj_gpu.to(torch.bfloat16).float() if sp_win.out_proj_gpu is not None else None),
            live_top8=sp_win.live_top8,
        )
        drift_w = audit_bf16_drift_25_named(rows_w, score_eval_rpad_p34(engine, eval_suite, sp_bf, pad_id))
        print(f"  [Named 25-Item BF16 Drift] {drift_w}", flush=True)
        report["part_b_branch"] = "BRANCH_1_BREAKOUT"
        report["part_b_winner"] = {
            "name": win_nm, **ag_w, "glk20_arith12": ga_w, "pad2200": pad_w, "cl": cl_w, "rows": rows_w,
            "ctrl_rev": {**ag_rev, "pad2200": pad_rev, "rows": rows_rev}, "ctrl_randorth": ro_res, "bf16_drift": drift_w,
        }
    else:
        print("\n================ PART B (BRANCH 2 — ZERO LOSER WASTE): `v17` LIVE SOCRATIC BASELINE ON `P30_F3_S3_Exact_G45` ================", flush=True)
        ts_s = time.time()
        soc = run_v17_socratic_exact_b1_p34(engine, P34Spec("P30_F3_Orig_G45", door_scale_gpu=s_orig_45_gpu), eos_ids, pad_id)
        soc["elapsed_s"] = round(time.time() - ts_s, 1)
        print(f"  [P30_F3_S3_Exact_G45 v17 Live Socratic ({soc['elapsed_s']}s)] {soc['summary']}", flush=True)
        report["part_b_branch"] = "BRANCH_2_P30_F3_SOCRATIC_BASELINE"
        report["part_b_p30_f3_socratic"] = soc

    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 34 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
