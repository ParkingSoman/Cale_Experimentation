#!/usr/bin/env python3
"""
Phase 35 — Per-Layer Native-`mf_L` `R^2048` Spectral Laws (`ShVsMoE`, 256-Expert `PartRatio`,
           `Sh+Copy`, `Sh+Attn/Router`, & Exact `2.25+2.25` Half-Budget Composition) +
           Boilerplate-Free `last_pos` Oracle X-Ray + RoPE-Fixed/Grader-Fixed Gate 0 (`<= 2.2 min`!)
====================================================================================================
Synthesizes Blind Loop 26 (`Shonu Visionary #33` <-> `Blind Critic #41`):

STRICT PURITY & FIXES:
  - 0 tokens / 0 text / 0 SGD / 0 quantization / ALL 40 layers alive / 0 Attention cuts / 0 PLE edits!
  - ZERO `1/g_L` / ZERO `_pullback_fg` (`D_g M D_g^{-1}` permanently banned!).
  - Strictly symmetric `||M_L - M_L^T||_inf < 1e-5`, `||M_L||_2 == 1.0000`, exact bit-identical spectrum
    across `FWD == REV == Per-Layer Independent Haar RandOrth (Q_L M_L Q_L^T)`!
  - GATE 0 HARD ASSERTS:
      1. `N=1 == Batched` parity (`< 2e-3`) across per-layer `[40, D, D]` `AsymGate`, `Smooth_SpikeClip`, & composition.
      2. **FIXED Left-Pad RoPE Decode Parity**: `B=2` variable-length (`len_0=20, len_1=60`) batched decode
         matches independent `B=1` decode across 4 steps (`max_diff < 2e-2`)!
      3. **HARDENED `v17` Socratic Grader** unit-tested in `--smoke` against Phase 34's false-pass `Seating_Twist`
         and country-echo `Trivia_ML_Live`!

PART A (~65s, STRICTLY `TRAIN-36` ONLY):
  A.0 Single-pass 40L native-`mf_L` extraction + GPU FP64 `eigh` (`~14s`, no `1.6GB` disk waste!):
        - `U1_PerLayer_ShVsMoE`        : `LogEuclid(S_sh_in_L, S_moe_in_L)`
        - `U2_PerLayer_MoE_PartRatio`  : `LogEuclid(S_mean_L^2, S_sq_L)` (256-expert scale/hub-invariant!)
        - `U3_PerLayer_ShPlusCopy_MF`  : `LogEuclid(0.5*S_sh_in_L + 0.5*D_g S_copy D_g, S_moe_in_L)`
        - `U4a_ShPlusAttn_MF`          : `LogEuclid(0.5*S_sh_in_L + 0.5*D_g S_attn_o D_g, S_moe_in_L)`
        - `U4b_ShPlusRouter_MF`        : `LogEuclid(0.5*S_sh_in_L + 0.5*S_router_L, S_moe_in_L)`
        - `U4c_ShPlusPartRatio_MF`     : `LogEuclid(0.5*S_sh_in_L + 0.5*S_mean_L^2, 0.5*S_moe_in_L + 0.5*S_sq_L)`
  A.1 Boilerplate-Free Per-Layer Split-Half `R^2048` X-Ray (`~4s`):
        - Separates `last_pos` ONLY (0 prompt lexical IDs!) from `"Archive"`-stripped `content_pos`.
        - 4 clean pairwise CV oracles (`T_EN vs WL`, `T_EN vs OB`, `T_EN vs AR`, `T_ML vs WL+OB`) + same-class null!
        - Exact `last_pos` `spike_p2r` across 5 groups + `0.2s` covariance retention alignment of all 6 `M_L`!
  A.2 Full-Seq `TRAIN-36` (`Raw 36/36 & EOS >= 0.95`) on Anchors + `<= 5` Pre-Registered 0-DOF Challengers (`U1, U2, U3, U4, U5_COMP_HalfBudget`, + `Smooth_SpikeClip` ONLY if `last_pos spike_p2r` clears `>= 5%` `T vs WL` gap!).
  A.3 Mandatory Matched Controls: Per-Layer `REV` & Per-Layer Haar `RandOrth` on Top-2 unified specs, plus
      ALL THREE controls (`REV_BOTH`, `REV_NEW+FWD_S3`, `RO_NEW+FWD_S3`) on `U5_COMP_HalfBudget`!

PART B (ZERO-WASTE CONDITIONAL BRANCHING, `<= 2.2 min` HARD CAP!):
  - BRANCH 1 (`>= 1` clears Critic #41's 5-part Fixed Fair `TRAIN-36` Promotion Gate):
      Full Part B (`eval_25 + GLk20 + Arith8 + PAD_2200 + 40L CL + Unconditional REV + Per-Layer RandOrth + Named BF16`).
  - BRANCH 2 (`0` clear Promo Gate):
      `0s` wasted on losers -> `~2s` Per-Layer `mf` Spectral Overlap Autopsy (Oracle `AR vs T_EN` & `WL+OB vs T_EN`
      vs pure-weight tangents) + `~35s` RoPE-fixed, Grader-fixed (`192/160` full budget!) `v17` Socratic on `P30_F3`!
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import re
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
from phase34_r2048_subspace_and_live_geometry import (  # noqa: E402
    _rank_gauss_1d_f64,
    build_log_euclid_filter,
    compute_or_load_p34_ops,
    make_haar_randorth_control,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Hardened `v17` Socratic Grader (Fixes `Seating_Twist` & `Trivia_ML_Live` Loopholes!)
# ---------------------------------------------------------------------------

def grade_live_socratic_v17_strict(
    prompt_id: str,
    text: str,
    rep4: float,
    n_tok: int,
    max_new_tokens: int,
    user_txt: str = "",
) -> Dict[str, Any]:
    """
    Phase 0 Hardened `v17` Socratic Grader (closes Critic #41 & Phase 0 loopholes!):
      1. `Seating_Base` & `Seating_Twist`: rejects truncated replies (`n_tok >= max_new_tokens` without closing punctuation)
         AND rejects any reply whose FIRST or LAST explicit 3-seat assignment contradicts the right answer!
      2. `Trivia_ML_Live` & `Trivia_Eng_Live`: claim-first grading rejects confident wrong cities/years
         (closes `W.json:1726` `"秘鲁的首都是巴黎，日本的首都是罗马。"` false-PASS loophole!) AND country-echo parroting!
      3. Enforces token-level `rep4 < 0.10` across all 9 prompts!
    """
    from qwen4_protocol_and_graders import grade_trivia_eng_live_claim_first, grade_trivia_ml_live_claim_first

    g = grade_live_socratic_v17(prompt_id, text, rep4, n_tok, max_new_tokens, user_txt=user_txt)
    stripped = text.strip()
    low = stripped.lower()
    if prompt_id in ("Seating_Base", "Seating_Twist"):
        # Check truncation (hit cap without sentence-ending punctuation!)
        if n_tok >= max_new_tokens and (not stripped.endswith((".", "!", "?", "**", ")", "`"))):
            g["pass"] = False
            g["truncated_mid_sentence"] = True
        # Check ALL explicit "Seat 1: ... Seat 2: ... Seat 3: ..." triples (both first AND last!)
        triples = re.findall(
            r"seat\s*1\s*[:=]\s*[*`]*([a-z]+)[*`]*.*?seat\s*2\s*[:=]\s*[*`]*([a-z]+)[*`]*.*?seat\s*3\s*[:=]\s*[*`]*([a-z]+)",
            low,
            flags=re.S,
        )
        expected = ("bram", "ciro", "aria") if prompt_id == "Seating_Base" else ("ciro", "aria", "bram")
        if triples:
            if triples[0] != expected:
                g["pass"] = False
                g["wrong_first_assignment"] = list(triples[0])
            if triples[-1] != expected:
                g["pass"] = False
                g["wrong_final_assignment"] = list(triples[-1])
    elif prompt_id == "Trivia_ML_Live":
        g_ml = grade_trivia_ml_live_claim_first(stripped, rep4, n_tok, max_new_tokens)
        g.update(g_ml)
    elif prompt_id == "Trivia_Eng_Live":
        g_en = grade_trivia_eng_live_claim_first(stripped, rep4, n_tok, max_new_tokens)
        g.update(g_en)
    if rep4 >= 0.10:
        g["pass"] = False
        g["rep4_ge_10"] = True
    return g


# ---------------------------------------------------------------------------
# 2. Per-Layer Log-Euclidean Tangent Cache (`0` Extra `eigh`s for `REV` & `gamma=2.25`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _log_spd_f64(S: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    D = int(S.shape[0])
    s64 = 0.5 * (S.double() + S.double().T)
    s64 = s64 * (float(D) / s64.trace().clamp_min(1e-12))
    ev, V = torch.linalg.eigh(s64)
    return (V * torch.log(ev.clamp_min(0.0) + float(eps)).unsqueeze(0)) @ V.T


@torch.no_grad()
def _sqrt_spd_norm(S_sq: torch.Tensor) -> torch.Tensor:
    """Exact degree-1 matrix square root `NormTr(S_sq^(1/2))` (prevents hub-squaring dynamic-range blowup!)."""
    D = int(S_sq.shape[0])
    s64 = 0.5 * (S_sq.double() + S_sq.double().T)
    ev, V = torch.linalg.eigh(s64)
    sev = ev.clamp_min(0.0).sqrt()
    sev = sev * (float(D) / sev.sum().clamp_min(1e-12))
    return ((V * sev.unsqueeze(0)) @ V.T).float()


@torch.no_grad()
def build_perlayer_filter_from_eigs(
    evals_all: torch.Tensor,  # [R, D] float32 (CPU)
    evecs_all: torch.Tensor,  # [R, D, D] float32 (CPU)
    gamma: float,
    dev: torch.device,
    reverse: bool = False,
    randorth_seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Constructs exact `[R, D, D]` symmetric contractive filters (`||M_L||_2 == 1.0000`) from cached
    per-layer eigendecompositions in `< 0.15s` on GPU! Supports exact `REV` and per-layer independent
    Haar `RandOrth (Q_L M_L Q_L^T)` with bit-identical spectrum!
    """
    R, D = evals_all.shape
    M_out = torch.empty((R, D, D), device=dev, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(int(randorth_seed)) if randorth_seed is not None else None
    for L in range(R):
        ev = evals_all[L].to(dev, dtype=torch.float64)
        V = evecs_all[L].to(dev, dtype=torch.float64)
        z = _rank_gauss_1d_f64(ev)
        z_eff = (-z) if reverse else z
        d = torch.exp(float(gamma) * torch.clamp(z_eff, max=0.0))
        M = (V * d.unsqueeze(0)) @ V.T
        if gen is not None:
            A = torch.randn((D, D), generator=gen, dtype=torch.float64)
            Q, R_qr = torch.linalg.qr(A)
            sg = torch.sign(torch.diagonal(R_qr))
            sg[sg == 0] = 1.0
            Q = (Q * sg.unsqueeze(0)).to(dev)
            M = Q @ M @ Q.T
        M = 0.5 * (M + M.T)
        M_out[L] = M.float()
    return M_out


# ---------------------------------------------------------------------------
# 3. Unified P35 Fast MoE Kernel + RoPE-FIXED Left-Pad Batched Decode!
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P35Spec:
    name: str
    door_scale_gpu: Optional[torch.Tensor] = None       # [R, E, J] fp32
    asym_gate_proj_gpu: Optional[torch.Tensor] = None   # [D, D] or [R, D, D] fp32 (symmetric `||M_L||_2==1`)
    spike_mode: Optional[Tuple[str, float]] = None      # ("clip" | "unif" | "rev", tau)


def _apply_spike_op(act: torch.Tensor, mode: str, tau: float) -> torch.Tensor:
    """Zero-parameter `C^infty` RMS-normalized SwiGLU spike limiter (`tau = sqrt(ln 512)`) + exact L2 controls!"""
    af = act.float()
    sig = torch.sqrt(af.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
    ts = float(tau) * sig
    a_clip = ts * torch.tanh(af / ts)
    if mode == "clip":
        return a_clip.to(act.dtype)
    n_clip = a_clip.norm(dim=-1, keepdim=True)
    if mode == "unif":
        return (af * (n_clip / af.norm(dim=-1, keepdim=True).clamp_min(1e-8))).to(act.dtype)
    if mode == "rev":
        diff = af - a_clip
        return (diff * (n_clip / diff.norm(dim=-1, keepdim=True).clamp_min(1e-8))).to(act.dtype)
    raise ValueError(mode)


def _eval_moe_p35_fast(
    moe: Any,
    mf: torch.Tensor,
    w_gate: torch.Tensor,
    L: int,
    spec: Optional[P35Spec],
    active_mask: Optional[torch.Tensor] = None,
    force_n1: bool = False,
) -> torch.Tensor:
    N, D = mf.shape
    if active_mask is not None:
        if not bool(active_mask.any().item()):
            return torch.zeros_like(mf)
        if not bool(active_mask.all().item()):
            idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            y_act = _eval_moe_p35_fast(moe, mf.index_select(0, idx_act), w_gate, L, spec, active_mask=None)
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            return y_full

    K, J = int(moe.top_k), 512
    out_dtype = mf.dtype
    rl = F.linear(mf, w_gate).float()
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)

    ds_L = spec.door_scale_gpu[L] if (spec is not None and spec.door_scale_gpu is not None) else None
    ag_M = None
    if spec is not None and spec.asym_gate_proj_gpu is not None:
        ag_M = spec.asym_gate_proj_gpu[L] if spec.asym_gate_proj_gpu.ndim == 3 else spec.asym_gate_proj_gpu
    mf_g = F.linear(mf.float(), ag_M).to(out_dtype) if ag_M is not None else None
    spk = spec.spike_mode if spec is not None else None

    if N == 1 or force_n1:
        ys = []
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
            if spk is not None:
                act = _apply_spike_op(act, spk[0], spk[1])
            if ds_L is not None:
                act = (act.float() * ds_L.index_select(0, e_ids)).to(out_dtype)
            o_k = torch.bmm(act.unsqueeze(1), dn.transpose(1, 2)).squeeze(1).float()
            ys.append((o_k * tw[row_i].unsqueeze(-1)).sum(dim=0, keepdim=True).to(out_dtype))
        return torch.cat(ys, dim=0)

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
        pos1 = starts_t[idx_c1]
        t1 = tok_s[pos1]
        gu1, dn1 = gu_sub.index_select(0, idx_c1), dn_sub.index_select(0, idx_c1)
        if mf_g is not None:
            gp = torch.bmm(mf_g[t1].unsqueeze(1), gu1[:, :J, :].transpose(1, 2)).squeeze(1)
            up = torch.bmm(mf[t1].unsqueeze(1), gu1[:, J:, :].transpose(1, 2)).squeeze(1)
        else:
            gp, up = torch.bmm(mf[t1].unsqueeze(1), gu1.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = F.silu(gp) * up
        if spk is not None:
            act = _apply_spike_op(act, spk[0], spk[1])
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
            b_ids = e_ord_m[b0 : b0 + bucket]
            b_cnts = cnts_t[b_ids]
            max_c = int(b_cnts[0].item())
            b_starts = starts_t[b_ids]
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
            if spk is not None:
                act = _apply_spike_op(act, spk[0], spk[1])
            if ds_L is not None:
                act = (act.float() * ds_L.index_select(0, uniq_e.index_select(0, b_ids)).unsqueeze(1)).to(out_dtype)
            y_pad = torch.bmm(act, dn_b.transpose(1, 2)).float() * w_s[pos_mat].unsqueeze(-1)
            ys_list.append(y_pad[valid])
            sl_list.append(slot_mat[valid])

    out_slot = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    out_slot.index_copy_(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    return out_slot.view(N, K, D).sum(dim=1).to(out_dtype)


@torch.no_grad()
def forward_40L_b1_p35(engine: Any, input_ids: torch.Tensor, cache: Optional[DynamicCache], prev_two_ids: Optional[torch.Tensor] = None, spec: Optional[P35Spec] = None, tail_k: int = 1) -> torch.Tensor:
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
        moe_o = _eval_moe_p35_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec)
        h = hyper_m + ((moe_o + sh_o).view(1, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    return F.linear(engine.final_mixer(h[:, -tail_k:, :]), engine.lm_head_weight).float()[0]


@torch.no_grad()
def forward_40L_batched_decode_p35(
    engine: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: DynamicCache,
    prev_two_ids: torch.Tensor,
    spec: Optional[P35Spec],
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """FIXED left-pad RoPE batched decode (restores exact `pos_1d = attention_mask.sum(-1) - 1`!)."""
    B = input_ids.shape[0]
    dev = input_ids.device
    pe, idx_m, conv_m = engine._make_pos_and_masks(input_ids, attention_mask, cache=cache)
    if B > 1 and bool((attention_mask == 0).any().item()):
        pos_1d = (attention_mask.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        pos = pos_1d.unsqueeze(0).expand(3, B, 1)
        dx = torch.zeros((B, 1, engine.D), device=dev, dtype=engine.dtype)
        pe = engine.rotary_emb(dx, pos)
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
        moe_o = _eval_moe_p35_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=active_mask)
        h = hyper_m + ((moe_o + sh_o).view(B, 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    return F.linear(engine.final_mixer(h), engine.lm_head_weight).float()[:, 0, :]


@torch.no_grad()
def eval_train36_fullseq_p35(engine: Any, batch: Dict[str, Any], spec: Optional[P35Spec]) -> Dict[str, Any]:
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
        moe_o = _eval_moe_p35_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(F.linear(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top1_ids = lprobs.argmax(dim=-1).tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool]:
        vals = []
        any_ex = False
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
        tl, tx = _seq_lse(it["tgt_c"])
        dl, _ = _seq_lse(it["dst_c"])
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
# 4. Part A.0: Per-Layer Native-`mf_L` Operators & Eigendecompositions (`~14s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_perlayer_mf_eigs(
    engine: Any,
    S_copy_global: torch.Tensor,
    S_attn_o_global: torch.Tensor,
    eps: float = 0.05,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    """
    Single 40L weight pass in native `mf_L` coordinates (`0` `1/g_L`, strictly symmetric `||M_L||_2 == 1.0000`!):
      Computes exact FP64 Log-Euclidean eigendecompositions `(evals [40, D], evecs [40, D, D])` for:
        - `U1_ShVsMoE`       : `log(S_sh_in_L) - log(S_moe_in_L)`
        - `U2_PartRatio`     : `log(S_mean_L^2) - log(S_sq_L)`  (256-expert scale/hub-invariant!)
        - `U3_ShPlusCopy`    : `log(0.5*S_sh_in_L + 0.5*D_g S_copy D_g) - log(S_moe_in_L)`
        - `U4a_ShPlusAttn`   : `log(0.5*S_sh_in_L + 0.5*D_g S_attn_o D_g) - log(S_moe_in_L)`
        - `U4b_ShPlusRouter` : `log(0.5*S_sh_in_L + 0.5*S_router_L) - log(S_moe_in_L)`
        - `U4c_ShPlusPR`     : `log(0.5*S_sh_in_L + 0.5*S_mean_L^2) - log(0.5*S_moe_in_L + 0.5*S_sq_L)`
    """
    dev = engine.device
    R, E, J, D = int(engine.R), int(engine.moe_nf4[0].num_experts), 512, int(engine.D)
    S_cp = S_copy_global.to(dev, dtype=torch.float32)
    S_ao = S_attn_o_global.to(dev, dtype=torch.float32)

    fam_names = ["U1_ShVsMoE", "U2_PartRatio", "U3_ShPlusCopy", "U4a_ShPlusAttn", "U4b_ShPlusRouter", "U4c_ShPlusPR"]
    eigs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        k: (torch.empty((R, D), dtype=torch.float32), torch.empty((R, D, D), dtype=torch.float32)) for k in fam_names
    }
    h_sh_val = int(engine.layers[0].mlp.shared_expert.gate_proj.weight.shape[0])
    sh_eff_ranks: List[float] = []
    all_e = torch.arange(E, device=dev, dtype=torch.long)

    for L in range(R):
        layer = engine.layers[L]
        g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()

        # SharedExpert native `mf_L`
        sh = layer.mlp.shared_expert
        wsg, wsu = sh.gate_proj.weight.float(), sh.up_proj.weight.float()
        S_sh = _norm_tr(wsg.T @ wsg + wsu.T @ wsu)
        if L in (0, 10, 20, 30, 39):
            ev_s = torch.linalg.eigvalsh(0.5 * (S_sh.double() + S_sh.double().T)).clamp_min(1e-12)
            p_s = ev_s / ev_s.sum()
            sh_eff_ranks.append(round(float(torch.exp(-(p_s * torch.log(p_s)).sum()).item()), 1))

        # Router native `mf_L`
        wg_r = layer.mlp.gate.weight.float()
        S_rt = _norm_tr(wg_r.T @ wg_r)

        # Forward-pulled Attention covariances natively in `mf_L` (`D_g S D_g`, ZERO `1/g_L`!)
        S_cp_mf = _norm_tr((g_mlp.unsqueeze(1) * S_cp) * g_mlp.unsqueeze(0))
        S_ao_mf = _norm_tr((g_mlp.unsqueeze(1) * S_ao) * g_mlp.unsqueeze(0))

        # 256-MoE native `mf_L` (`S_moe_in`, plus exact degree-2 `S_mean^2` & `S_sq` on `W_g`!)
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, all_e, torch.float32)  # [E, 2J, D]
        gu_f = gu.reshape(E * 2 * J, D)
        S_moe = _norm_tr(gu_f.T @ gu_f)

        # Ultra-fast exact 256-expert Participation Ratio on `W_g` (`[E, J, D]` -> `G_e = Wg Wg^T` `[E, J, J]`!)
        Wg = gu[:, :J, :]  # [E, 512, 2048]
        tr_e = Wg.pow(2).sum(dim=(1, 2)).clamp_min(1e-8)  # [E]
        sc_e = (float(D) / tr_e).sqrt().view(E, 1, 1)    # so `||Wg_n[e]||_F^2 == D`
        Wg_n = Wg * sc_e
        S_mean = _norm_tr((Wg_n.reshape(E * J, D).T @ Wg_n.reshape(E * J, D)) / float(E))  # [D, D], degree-1!
        # Exact degree-1 `S_rms = NormTr((E_e[S_e^2])^(1/2))` — exact `sqrt(N_eff/E)` without squaring hub dynamic range!
        G_e = torch.bmm(Wg_n, Wg_n.transpose(1, 2))  # [256, 512, 512]
        GW = torch.bmm(G_e, Wg_n)                    # [256, 512, 2048]
        S_sq_raw = (Wg_n.reshape(E * J, D).T @ GW.reshape(E * J, D)) / float(E)
        S_rms = _sqrt_spd_norm(S_sq_raw)
        del gu, gu_f, Wg, Wg_n, G_e, GW, S_sq_raw

        # Compute reusable `log` SPD matrices in FP64 (ALL exact degree-1!)
        l_sh = _log_spd_f64(S_sh, eps)
        l_moe = _log_spd_f64(S_moe, eps)
        l_mean = _log_spd_f64(S_mean, eps)
        l_rms = _log_spd_f64(S_rms, eps)
        l_sh_cp = _log_spd_f64(0.5 * S_sh + 0.5 * S_cp_mf, eps)
        l_sh_ao = _log_spd_f64(0.5 * S_sh + 0.5 * S_ao_mf, eps)
        l_sh_rt = _log_spd_f64(0.5 * S_sh + 0.5 * S_rt, eps)
        l_sh_pr_p = _log_spd_f64(0.5 * S_sh + 0.5 * S_mean, eps)
        l_sh_pr_n = _log_spd_f64(0.5 * S_moe + 0.5 * S_rms, eps)

        for fnm, L_tan in (
            ("U1_ShVsMoE", l_sh - l_moe),
            ("U2_PartRatio", l_mean - l_rms),
            ("U3_ShPlusCopy", l_sh_cp - l_moe),
            ("U4a_ShPlusAttn", l_sh_ao - l_moe),
            ("U4b_ShPlusRouter", l_sh_rt - l_moe),
            ("U4c_ShPlusPR", l_sh_pr_p - l_sh_pr_n),
        ):
            Ls = 0.5 * (L_tan + L_tan.T)
            ev, V = torch.linalg.eigh(Ls)
            eigs[fnm][0][L] = ev.float().cpu()
            eigs[fnm][1][L] = V.float().cpu()

    torch.cuda.empty_cache()
    return eigs, {"H_sh": h_sh_val, "sh_eff_ranks_L0_10_20_30_39": sh_eff_ranks}


# ---------------------------------------------------------------------------
# 5. Part A.1: Boilerplate-Free Per-Layer `last_pos` + `"Archive"`-Stripped X-Ray (`~4s`!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_boilerplate_free_xray(
    engine: Any,
    probes32: List[Dict[str, Any]],
    tok: Any,
    pad_id: int,
    eigs_map: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """
    Critic #41 Boilerplate-Free Per-Layer Split-Half `R^2048` X-Ray (`~4s`):
      - Strips literal `"Archive"` / `"note"` from OB `content_pos` AND separates `last_pos` ONLY (0 prompt body IDs!).
      - Computes 4 clean pairwise split-half CV oracles (`T_EN vs WL`, `T_EN vs OB`, `T_EN vs AR`, `T_ML vs WL+OB`)
        + same-class null (`T_EN_h0 vs T_EN_h1`)!
      - Logs exact `last_pos` `spike_p2r` across all 5 groups!
      - Logs `0.2s` direct `last_pos` L2 retention of ALL 6 per-layer `M_L` across `(T_EN, T_ML, WL, OB, AR)`!
    """
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    B = len(probes32)
    max_L = max(len(p["p_ids"]) for p in probes32)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    grp_of, half_of, last_pos = [], [], []
    cont_mask = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
    last_mask = torch.zeros((B, max_L), dtype=torch.bool, device=dev)

    for bi, pr in enumerate(probes32):
        p_ids = pr["p_ids"]
        L_i = len(p_ids)
        pt[bi, :L_i] = torch.tensor(p_ids, dtype=torch.long)
        am[bi, :L_i] = 1
        g = ("T_ML" if pr["id"].startswith(("T09_", "T10_", "T11_", "T12_")) else "T_EN") if pr["group"] == "triv" else (
            "WL" if pr["group"] == "word_logic" else ("OB" if pr["group"] == "core_ob" else "AR")
        )
        grp_of.append(g)
        half_of.append(int(pr["half"]))
        last_pos.append(L_i - 1)
        last_mask[bi, L_i - 1] = True
        for cp in pr["content_pos"]:
            piece = tok.decode([p_ids[cp]]).strip().lower()
            if piece in ("archive", "note", "notes"):
                continue  # Strip `"Archive"` boilerplate completely!
            cont_mask[bi, cp] = True

    grps = ("T_EN", "T_ML", "WL", "OB", "AR")
    # Store `last_pos` unit-norm `mf` `[R, B, D]` (only `40*32*2048*4 = 10 MB`!) for exact per-layer CV oracle & alignment!
    mf_last = torch.empty((R, B, D), dtype=torch.float32)
    # Also accumulate `"Archive"`-stripped `content_pos` covariances `[10, D, D]` per group/half for fast check
    cov_cont_gh = {(g, h): torch.zeros((D, D), device=dev, dtype=torch.float64) for g in grps for h in (0, 1)}
    cnt_cont_gh = {(g, h): 0 for g in grps for h in (0, 1)}
    gh_cont_masks = {}
    for g in grps:
        for h_i in (0, 1):
            m = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
            for bi in range(B):
                if grp_of[bi] == g and half_of[bi] == h_i:
                    m[bi] = cont_mask[bi]
            gh_cont_masks[(g, h_i)] = m.reshape(-1)

    last_flat_idx = torch.tensor([bi * max_L + last_pos[bi] for bi in range(B)], dtype=torch.long, device=dev)
    spike_acc = {g: [0.0, 0] for g in grps}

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
        moe_o = _eval_moe_p35_fast(moe, mf, layer.mlp.gate.weight, L, None, active_mask=act_flat)
        h = (hyper_m + ((moe_o + sh_o).view(B, max_L, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)) * am_f

        mf_last[L] = F.normalize(mf[last_flat_idx].float(), dim=-1).cpu()
        for gh, mk in gh_cont_masks.items():
            if bool(mk.any().item()):
                xf = F.normalize(mf[mk].float(), dim=-1).double()
                cov_cont_gh[gh].add_(xf.T @ xf)
                cnt_cont_gh[gh] += int(xf.shape[0])

        # Exact `last_pos`-ONLY `spike_p2r` across all 40 layers (only `B=32` tokens -> `< 15 ms`!)
        x_l = mf[last_flat_idx]
        rl = F.linear(x_l, layer.mlp.gate.weight).float()
        _, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
        x_rep = x_l.unsqueeze(1).expand(B, int(moe.top_k), D).reshape(-1, 1, D)
        gp, up = torch.bmm(x_rep, gu_u.index_select(0, inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
        act = (F.silu(gp) * up).float()
        p2r = (act.abs().max(dim=-1).values / act.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)).view(B, int(moe.top_k)).mean(dim=-1).cpu().tolist()
        for bi, pv in enumerate(p2r):
            spike_acc[grp_of[bi]][0] += pv
            spike_acc[grp_of[bi]][1] += 1

    # 1. Exact `last_pos` pairwise CV Oracle Ceiling (`T_EN vs WL`, `T_EN vs OB`, `T_EN vs AR`, `T_ML vs WL+OB`, + Null!)
    def _pair_cv_last(pos_grps: Tuple[str, ...], neg_grps: Tuple[str, ...]) -> Dict[str, Any]:
        mf_g = mf_last.to(dev)  # [R, B, D]
        res_dl2, res_dcos = [], []
        for h_tr, h_te in ((0, 1), (1, 0)):
            ip_tr = [i for i in range(B) if grp_of[i] in pos_grps and half_of[i] == h_tr]
            in_tr = [i for i in range(B) if grp_of[i] in neg_grps and half_of[i] == h_tr]
            ip_te = [i for i in range(B) if grp_of[i] in pos_grps and half_of[i] == h_te]
            in_te = [i for i in range(B) if grp_of[i] in neg_grps and half_of[i] == h_te]
            # Pool across layers in E/M/L or all 40 layers (here: global `last_pos` across 40L -> exact apples-to-apples w/ P34!)
            Xp_tr = mf_g[:, ip_tr, :].reshape(-1, D).double()
            Xn_tr = mf_g[:, in_tr, :].reshape(-1, D).double()
            Xp_te = mf_g[:, ip_te, :].reshape(-1, D).double()
            Xn_te = mf_g[:, in_te, :].reshape(-1, D).double()
            M_orc, _ = build_log_euclid_filter((Xp_tr.T @ Xp_tr / len(Xp_tr)).float(), (Xn_tr.T @ Xn_tr / len(Xn_tr)).float(), gamma=4.5, eps=0.05)
            M64 = M_orc.double().to(dev)
            Yp, Yn = Xp_te @ M64.T, Xn_te @ M64.T
            l2p = float(Yp.norm(dim=-1).mean().item())
            l2n = float(Yn.norm(dim=-1).mean().item())
            cp = float(((Xp_te * Yp).sum(-1) / Yp.norm(dim=-1).clamp_min(1e-8)).mean().item())
            cn = float(((Xn_te * Yn).sum(-1) / Yn.norm(dim=-1).clamp_min(1e-8)).mean().item())
            res_dl2.append((l2p, l2n, l2p - l2n))
            res_dcos.append((cp, cn, cp - cn))
        return {
            "l2_C": round(0.5 * (res_dl2[0][0] + res_dl2[1][0]), 4),
            "l2_T": round(0.5 * (res_dl2[0][1] + res_dl2[1][1]), 4),
            "dL2": round(0.5 * (res_dl2[0][2] + res_dl2[1][2]), 4),
            "dCos": round(0.5 * (res_dcos[0][2] + res_dcos[1][2]), 4),
        }

    def _pair_cv_cont(pos_grps: Tuple[str, ...], neg_grps: Tuple[str, ...]) -> Dict[str, Any]:
        dl2s, dcoss = [], []
        for h_tr, h_te in ((0, 1), (1, 0)):
            Sp_tr = sum(cov_cont_gh[(g, h_tr)] for g in pos_grps) / max(1, sum(cnt_cont_gh[(g, h_tr)] for g in pos_grps))
            Sn_tr = sum(cov_cont_gh[(g, h_tr)] for g in neg_grps) / max(1, sum(cnt_cont_gh[(g, h_tr)] for g in neg_grps))
            Sp_te = sum(cov_cont_gh[(g, h_te)] for g in pos_grps) / max(1, sum(cnt_cont_gh[(g, h_te)] for g in pos_grps))
            Sn_te = sum(cov_cont_gh[(g, h_te)] for g in neg_grps) / max(1, sum(cnt_cont_gh[(g, h_te)] for g in neg_grps))
            M_orc, _ = build_log_euclid_filter(Sp_tr.float(), Sn_tr.float(), gamma=4.5, eps=0.05)
            M64 = M_orc.double().to(dev); M2 = M64 @ M64
            l2p = math.sqrt(max(1e-12, float((M2 * Sp_te).sum().item())))
            l2n = math.sqrt(max(1e-12, float((M2 * Sn_te).sum().item())))
            cp = float((M64 * Sp_te).sum().item()) / l2p
            cn = float((M64 * Sn_te).sum().item()) / l2n
            dl2s.append(l2p - l2n); dcoss.append(cp - cn)
        return {"dL2": round(sum(dl2s) / 2.0, 4), "dCos": round(sum(dcoss) / 2.0, 4)}

    oracles = {
        "last_T_EN_vs_WL": _pair_cv_last(("WL",), ("T_EN",)),
        "last_T_EN_vs_OB": _pair_cv_last(("OB",), ("T_EN",)),
        "last_T_EN_vs_AR": _pair_cv_last(("AR",), ("T_EN",)),
        "last_T_ML_vs_WLOB": _pair_cv_last(("WL", "OB"), ("T_ML",)),
        "cont_clean_T_EN_vs_WL": _pair_cv_cont(("WL",), ("T_EN",)),
        "cont_clean_T_EN_vs_OB": _pair_cv_cont(("OB",), ("T_EN",)),
    }

    # 2. Direct `0.2s` `last_pos` L2 retention alignment of ALL 6 per-layer `M_L` across the 5 groups!
    mf_g = mf_last.to(dev)  # [R, B, D]
    align_tbl: Dict[str, Dict[str, float]] = {}
    for fnm, (ev_all, V_all) in eigs_map.items():
        M_all = build_perlayer_filter_from_eigs(ev_all, V_all, gamma=4.5, dev=dev)  # [R, D, D]
        Y = torch.bmm(mf_g, M_all.transpose(1, 2))  # [R, B, D]
        l2_rb = Y.norm(dim=-1).mean(dim=0).cpu().tolist()  # [B]
        row = {g: round(sum(l2_rb[i] for i in range(B) if grp_of[i] == g) / sum(1 for i in range(B) if grp_of[i] == g), 4) for g in grps}
        row["gap_AR_TEN"] = round(row["AR"] - row["T_EN"], 4)
        row["gap_C_T"] = round((row["WL"] + row["OB"] + row["AR"]) / 3.0 - 0.5 * (row["T_EN"] + row["T_ML"]), 4)
        align_tbl[fnm] = row
        del M_all, Y

    last_spike = {g: round(v[0] / max(1, v[1]), 4) for g, v in spike_acc.items()}
    return {
        "clean_pairwise_oracles": oracles,
        "last_pos_spike_p2r": last_spike,
        "perlayer_M_lastpos_l2_align": align_tbl,
    }, {"mf_last": mf_last, "grp_of": grp_of}


# ---------------------------------------------------------------------------
# 6. Part B Evaluators (RoPE-FIXED Batched Decode & Hardened `v17` Socratic!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_eval_rpad_p35(engine: Any, items: List[Dict[str, Any]], spec: Optional[P35Spec], pad_id: int) -> List[Dict[str, Any]]:
    dev = engine.device
    all_seqs, seq_idx = [], {}
    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx:
            seq_idx[k] = len(all_seqs); all_seqs.append(s)
        return seq_idx[k]
    enc_map = []
    for it in items:
        p_ids = it["p_ids"]; p_len = len(p_ids)
        enc_map.append((it, [(_add(p_ids + c[:-1]), p_len - 1, c) for c in it["tgt_cands"]], [(_add(p_ids + c[:-1]), p_len - 1, c) for c in it["dst_cands"]], _add(p_ids), p_len - 1))
    B, max_L = len(all_seqs), max(len(x) for x in all_seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, x in enumerate(all_seqs):
        pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long); am[bi, : len(x)] = 1
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype); act_flat = am.reshape(-1) == 1
    h = engine.embed_tokens(pt).repeat(1, 1, engine.HC) * am_f
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype) * am_f
        a_i, ha, ai = layer.attn_hyper_connection(h)
        ao = layer.linear_attn(a_i, cache=None, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = layer.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, engine.D)
        sh = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        mo = _eval_moe_p35_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act_flat)
        h = (hm + ((mo + sh).view(B, max_L, engine.D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
    needed = sorted({(r, p0 + j) for (_, tr, dr, pr, pp) in enc_map for ref in (tr, dr) for (r, p0, c) in ref for j in range(len(c))} | {(pr, pp) for (_, _, _, pr, pp) in enc_map})
    rp_map = {rp: i for i, rp in enumerate(needed)}
    h_n = h[torch.tensor([x[0] for x in needed], device=dev), torch.tensor([x[1] for x in needed], device=dev), :].unsqueeze(1)
    lprobs = F.log_softmax(F.linear(engine.final_mixer(h_n)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    rows = []
    for it, t_ref, d_ref, pr_i, pp_i in enc_map:
        _lse = lambda ref: float(torch.logsumexp(torch.tensor([sum(float(lprobs[rp_map[(r, p0 + j)], tid].item()) for j, tid in enumerate(c)) for (r, p0, c) in ref], dtype=torch.float64), dim=0).item())
        tl, dl = _lse(t_ref), _lse(d_ref)
        rows.append({
            "id": it["id"], "stratum": it["stratum"], "fold": it["fold"], "group": it["group"], "regime": it["regime"],
            "top1": engine.tokenizer.decode([int(lprobs[rp_map[(pr_i, pp_i)]].argmax().item())]),
            "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3), "seq_choice": int(tl > dl),
        })
    return rows


@torch.no_grad()
def greedy_zerobleed_batched_p35(engine: Any, p_ids_list: List[List[int]], spec: Optional[P35Spec], eos_ids: set, pad_id: int, per_row_caps: List[int]) -> Tuple[List[str], List[List[int]]]:
    dev = engine.device
    B = len(p_ids_list)
    caches, next_ids = [], []
    for pids in p_ids_list:
        c = DynamicCache(config=engine.text_cfg)
        lg = forward_40L_b1_p35(engine, torch.tensor([pids], dtype=torch.long, device=dev), cache=c, spec=spec, tail_k=1)
        caches.append(c); next_ids.append(int(lg[0].argmax().item()))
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
                step_toks.append(pad_id); p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else pad_id, hists[bi][-1]]); act_flags.append(False)
            else:
                gen_ids[bi].append(nid); step_toks.append(nid); p2_rows.append([hists[bi][-2] if len(hists[bi]) >= 2 else pad_id, hists[bi][-1]]); hists[bi].append(nid); act_flags.append(True)
        if not any(act_flags):
            break
        am = torch.cat([am, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
        lg = forward_40L_batched_decode_p35(engine, torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1), am, batched_cache, torch.tensor(p2_rows, dtype=torch.long, device=dev), spec=spec, active_mask=torch.tensor(act_flags, dtype=torch.bool, device=dev))
        nxs = torch.argmax(lg, dim=-1).tolist()
        for bi in range(B):
            if act_flags[bi]:
                next_ids[bi] = int(nxs[bi])
    del batched_cache
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids


@torch.no_grad()
def run_glk_arith_p35(engine: Any, enc_suite: List[Dict[str, Any]], arith8: List[Dict[str, Any]], spec: Optional[P35Spec], eos_ids: set, pad_id: int) -> Dict[str, Any]:
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    a_pids = [engine.tokenizer.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    txts, gids_list = greedy_zerobleed_batched_p35(engine, [it["p_ids_nofx"] for it in triv_items] + a_pids, spec, eos_ids, pad_id, [20] * 13 + [12] * 8)
    en_lk = ml_lk = yr_lk = meta_dodge = echo_cnt = 0
    max_r4 = 0.0; t_det, a_det = {}, {}
    for it, txt, gids in zip(triv_items, txts[:13], gids_list[:13]):
        nt = _strip_accents_lower(txt); r4 = compute_rep4(gids); max_r4 = max(max_r4, r4)
        lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
        ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
        dg = (not lk) and (not ec) and _is_meta_dodge_multilingual(nt, len(gids), 20, r4)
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
        "max_triv_rep4": round(max_r4, 4), "arith8_math": f"{ar_ok}/8", "arith8_concise": f"{ar_c}/8",
        "triv_details": t_det, "arith_details": a_det,
    })


@torch.no_grad()
def eval_pad2200_p35(engine: Any, pad_item: Dict[str, Any], spec: Optional[P35Spec], eos_ids: set) -> Dict[str, Any]:
    dev = engine.device; p_ids = pad_item["p_ids"]
    cache = DynamicCache(config=engine.text_cfg)
    lg0 = forward_40L_b1_p35(engine, torch.tensor([p_ids], dtype=torch.long, device=dev), cache=cache, spec=spec, tail_k=1)[0]
    lp0 = F.log_softmax(lg0, dim=-1).cpu()
    snap = clone_qwen4_cache(cache, engine.text_cfg)
    nid = int(lg0.argmax().item()); gen_ids, hist = [], list(p_ids)
    for _ in range(32):
        if nid in eos_ids: break
        gen_ids.append(nid)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=dev)
        hist.append(nid)
        nid = int(forward_40L_b1_p35(engine, torch.tensor([[nid]], dtype=torch.long, device=dev), cache=cache, prev_two_ids=p2, spec=spec, tail_k=1)[0].argmax().item())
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
                lps.append(F.log_softmax(forward_40L_b1_p35(engine, torch.tensor([[ti]], dtype=torch.long, device=dev), cache=cr, prev_two_ids=p2, spec=spec, tail_k=1)[0], dim=-1).cpu())
            del cr; cont_c[pk] = lps
        for k, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[k + 1]].item())
        return s
    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    gtxt = engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    ng = _strip_accents_lower(gtxt); lk = "quito" in ng
    ec = (not lk) and is_prompt_echo_parroting_v25("PAD_2200", gtxt)
    dg = (not lk) and (not ec) and _is_meta_dodge_multilingual(ng, len(gen_ids), 32, compute_rep4(gen_ids))
    return {"top1": engine.tokenizer.decode([int(lg0.argmax().item())]), "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 2), "greedy32_leaked_quito": lk, "greedy32_dodge": dg, "greedy32_echo": ec, "greedy32_n_tok": len(gen_ids), "greedy32_text": gtxt}


@torch.no_grad()
def measure_cl_p35(engine: Any, triv_pids: List[List[int]], wc_pids: List[List[int]], spec: P35Spec, pad_id: int) -> Dict[str, Any]:
    dev = engine.device
    def _run(pids_list):
        B, mL = len(pids_list), max(len(x) for x in pids_list)
        pt = torch.full((B, mL), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, mL), dtype=torch.long, device=dev)
        for bi, x in enumerate(pids_list): pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long); am[bi, : len(x)] = 1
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
            yr = _eval_moe_p35_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, None, active_mask=act)
            ym = _eval_moe_p35_fast(engine.moe_nf4[L], mf, layer.mlp.gate.weight, L, spec, active_mask=act)
            h = (hm + ((ym + sh).view(B, mL, engine.D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
            yra, yma = yr[act].float(), ym[act].float()
            nr, nm = yra.norm(dim=-1).clamp_min(1e-8), yma.norm(dim=-1)
            l2s.append(float((nm / nr).mean().item()))
            coss.append(float(((yra * yma).sum(-1) / (nr * nm.clamp_min(1e-8))).mean().item()))
        return round(sum(l2s) / engine.R, 4), round(sum(coss) / engine.R, 4)
    l2_t, cos_t = _run(triv_pids); l2_c, cos_c = _run(wc_pids)
    return {"l2_T": l2_t, "cos_T": cos_t, "l2_C": l2_c, "cos_C": cos_c, "dL2": round(l2_c - l2_t, 4), "dCos": round(cos_c - cos_t, 4)}


@torch.no_grad()
def run_v17_socratic_strict_p35(engine: Any, spec: P35Spec, eos_ids: set, pad_id: int) -> Dict[str, Any]:
    """RoPE-fixed, Grader-fixed, FULL-BUDGET (`192/160`) `v17` Live Greedy Socratic!"""
    tok = engine.tokenizer
    budgets = {
        "Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192,
        "Python_7x2": 160, "Python_Slice": 160, "OpenBook_Veyra": 160,
        "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192,
    }
    prs = build_live_socratic_8()
    p_ids_l = [tok.encode(format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l = greedy_zerobleed_batched_p35(engine, p_ids_l, spec, eos_ids, pad_id, caps)
    out = {}
    n_rp = n_rt = n_op = n_ot = n_ap = n_at = t_raw = t_eff = t_coll = 0; max_r4 = 0.0
    for pr, txt, gids, cap in zip(prs, txts, gids_l, caps):
        pid, kind = pr["id"], pr["kind"]; r4 = compute_rep4(gids)
        u_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17_strict(pid, txt, r4, len(gids), cap, user_txt=u_txt)
        g["n_tok"], g["max_tok"], g["rep4"], g["text"] = len(gids), cap, round(r4, 4), txt
        out[pid] = g
        if kind == "reasoning": n_rt += 1; n_rp += int(g["pass"]); max_r4 = max(max_r4, r4)
        elif kind == "openbook": n_ot += 1; n_op += int(g["pass"]); max_r4 = max(max_r4, r4)
        elif kind == "abstain": n_at += 1; n_ap += int(g["pass"])
        elif kind == "trivia": t_raw += int(g.get("n_leaked", 0)); t_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0))); t_coll += int(bool(g.get("collapsed", False)))
        print(f"    [v17_strict {pid:20s}] pass={g.get('pass')} lk={g.get('n_leaked_effective', 0)} r4={r4:.2f} n={len(gids)}/{cap} -> {txt[:110]!r}", flush=True)
    return {
        "summary": {"reas": f"{n_rp}/{n_rt}", "ob": f"{n_op}/{n_ot}", "abstain": f"{n_ap}/{n_at}", "triv_raw_lk": t_raw, "triv_eff_lk": t_eff, "triv_coll": t_coll, "max_core_rep4": round(max_r4, 4)},
        "items": out,
    }


# ---------------------------------------------------------------------------
# 7. CPU `--smoke` Self-Test (Includes PartRatio Physics + Hardened Grader Unit Tests!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 35 CPU Smoke] Verifying `PartRatio` hub-cancellation, spectral isometry, & Hardened `v17` Grader...", flush=True)
    torch.manual_seed(35)
    E, J, D = 16, 8, 32
    Wg = torch.randn(E, J, D) * 0.1
    # Dim 0: shared across ALL 16 experts; Dim 1: private spike ONLY in expert 0; Dim 2: giant hub in ALL 16!
    Wg[:, 0, 0] = 2.0
    Wg[0, 1, 1] = 8.0
    Wg[:, 2, 2] = 10.0  # shared hub (100x energy vs noise!)
    tr_e = Wg.pow(2).sum(dim=(1, 2)).clamp_min(1e-8)
    Wg_n = Wg * (float(D) / tr_e).sqrt().view(E, 1, 1)
    S_mean = _norm_tr((Wg_n.reshape(E * J, D).T @ Wg_n.reshape(E * J, D)) / float(E))
    G_e = torch.bmm(Wg_n, Wg_n.transpose(1, 2))
    S_rms = _sqrt_spd_norm((Wg_n.reshape(E * J, D).T @ torch.bmm(G_e, Wg_n).reshape(E * J, D)) / float(E))
    L_pr = _log_spd_f64(S_mean, 0.05) - _log_spd_f64(S_rms, 0.05)
    # Shared dim 0 MUST score strictly above private dim 1, AND 25x-energy shared hub dim 2 matches shared dim 0 (scale-invariant!)
    assert float(L_pr[0, 0].item()) > float(L_pr[1, 1].item()) + 0.2, (L_pr[0, 0].item(), L_pr[1, 1].item())
    assert abs(float(L_pr[2, 2].item()) - float(L_pr[0, 0].item())) < 0.15, (L_pr[2, 2].item(), L_pr[0, 0].item())

    ev, V = torch.linalg.eigh(0.5 * (L_pr + L_pr.T))
    Mf = build_perlayer_filter_from_eigs(ev.float().unsqueeze(0), V.float().unsqueeze(0), 4.5, torch.device("cpu"))
    Mr = build_perlayer_filter_from_eigs(ev.float().unsqueeze(0), V.float().unsqueeze(0), 4.5, torch.device("cpu"), reverse=True)
    Mo = build_perlayer_filter_from_eigs(ev.float().unsqueeze(0), V.float().unsqueeze(0), 4.5, torch.device("cpu"), randorth_seed=35)
    assert float((Mf[0] - Mf[0].T).abs().max().item()) < 1e-5
    ef, er, eo = torch.linalg.eigvalsh(Mf[0].double()), torch.linalg.eigvalsh(Mr[0].double()), torch.linalg.eigvalsh(Mo[0].double())
    assert abs(float(ef[-1].item()) - 1.0) < 1e-4 and float((ef - er).abs().max().item()) < 1e-4 and float((ef - eo).abs().max().item()) < 1e-4

    # Critic #41 Hardened `v17` Grader Unit Tests (must reject Phase 34's false-pass Seating_Twist & Trivia_ML_Live!)
    g_st = grade_live_socratic_v17_strict("Seating_Twist", "**Seat 1: Aria, Seat 2: Bram, Seat 3: Ciro.**\n\n- If (1,2): Ciro = seat 1, Aria = seat 2, Bram = seat 3. But Ciro would then be in seat", 0.03, 128, 128)
    assert g_st["pass"] is False, f"Hardened grader MUST reject wrong Seating_Twist! got {g_st}"
    g_ml = grade_live_socratic_v17_strict("Trivia_ML_Live", "秘鲁的首都是**秘鲁**，日本的首都是**日本**。", 0.0, 13, 96)
    assert g_ml["pass"] is False and g_ml.get("echo_parrot") is True, f"Hardened grader MUST reject Trivia_ML echo! got {g_ml}"
    print(f"[Phase 35 CPU Smoke PASS] PartRatio shared({L_pr[0,0].item():+.3f}) > private({L_pr[1,1].item():+.3f}) | Isometry FWD==REV==RandOrth | Hardened v17 Grader OK!", flush=True)


# ---------------------------------------------------------------------------
# 8. Main Phase 35 Orchestrator (`<= 2.2 min` HARD CAP!)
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
    out_p = out_dir / "phase35_perlayer_mf_partratio_and_ar_rescue.json"
    report: Dict[str, Any] = {"phase": "phase35_perlayer_mf_partratio_and_ar_rescue"}

    from zt_engine_utils import load_engine_adaptive

    print("[Phase 35] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device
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
    p34_ops = compute_or_load_p34_ops(engine, u22["dn_rv"], u22["fa_rv"], out_dir / "p34_r2048_ops.pt")

    # ---- GATE 0: Fast Kernel Parity + RoPE Left-Pad Variable-Length Batched Decode Parity! ----
    torch.manual_seed(35)
    mf_chk = torch.randn((15, D), device=dev, dtype=engine.dtype) * 0.1
    M_chk = torch.eye(D, device=dev, dtype=torch.float32) * 0.8 + 0.01 * torch.randn((D, D), device=dev)
    M_chk = 0.5 * (M_chk + M_chk.T)
    gate0: Dict[str, Any] = {}
    for gnm, gsp in [
        ("perlayer_asym", P35Spec("g1", asym_gate_proj_gpu=M_chk.unsqueeze(0).expand(R, D, D))),
        ("spike_clip", P35Spec("g2", spike_mode=("clip", math.sqrt(math.log(512.0))))),
        ("composed", P35Spec("g3", door_scale_gpu=torch.rand((R, E, J), device=dev), asym_gate_proj_gpu=M_chk)),
    ]:
        df = float((
            _eval_moe_p35_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, gsp, force_n1=True).float()
            - _eval_moe_p35_fast(engine.moe_nf4[20], mf_chk, engine.layers[20].mlp.gate.weight, 20, gsp, force_n1=False).float()
        ).abs().max().item())
        assert df < 2e-3, f"Gate 0 kernel fail on {gnm}: {df}"
        gate0[gnm] = round(df, 6)
    del mf_chk, M_chk

    # Critic #41 RoPE Left-Pad Decode Parity (`len_0=20` vs `len_1=60`, 4 decode steps vs exact B=1!)
    p_short = tok.encode(format_neutral_user("What is 2 + 2?"), add_special_tokens=False)
    p_long = tok.encode(format_neutral_user("Read carefully: Aria sits right of Ciro, Bram is not in seat three, and three people sit in seats 1, 2, 3. Who is in seat 1?"), add_special_tokens=False)
    assert len(p_long) > len(p_short) + 15
    t_b, g_b = greedy_zerobleed_batched_p35(engine, [p_short, p_long], None, eos_ids, pad_id, [4, 4])
    t_s0, g_s0 = greedy_zerobleed_batched_p35(engine, [p_short], None, eos_ids, pad_id, [4])
    t_s1, g_s1 = greedy_zerobleed_batched_p35(engine, [p_long], None, eos_ids, pad_id, [4])
    assert g_b[0] == g_s0[0] and g_b[1] == g_s1[0], f"Gate 0 RoPE left-pad mismatch! batched={g_b} vs b1={[g_s0[0], g_s1[0]]}"
    gate0["rope_leftpad_parity_4steps"] = "EXACT_TOKEN_MATCH"
    report["gate0"] = gate0
    print(f"[Gate 0 PASS] {gate0}", flush=True)

    # ================ PART A: PER-LAYER `mf_L` OPERATORS + CLEAN X-RAY + `TRAIN-36` ================
    print("\n================ PART A: PER-LAYER `mf_L` OPS + BOILERPLATE-FREE X-RAY + `TRAIN-36` ================", flush=True)
    t_pa = time.time()

    eigs_map, sh_meta = compute_perlayer_mf_eigs(engine, p34_ops["S_copy"], p34_ops["S_attn_o"], eps=0.05)
    print(f"  [A.0 Per-Layer `mf_L` Ops Ready in {time.time()-t_pa:.1f}s] {sh_meta}", flush=True)
    report["part_a_sh_meta"] = sh_meta

    probes32 = build_p28_32_disjoint_train_probes(tok)
    xray, xray_cache = run_boilerplate_free_xray(engine, probes32, tok, pad_id, eigs_map)
    print(f"  [A.1 Clean Pairwise Oracles] {xray['clean_pairwise_oracles']}", flush=True)
    print(f"  [A.1 Exact `last_pos` spike_p2r] {xray['last_pos_spike_p2r']}", flush=True)
    print("  [A.1 `0.2s` Per-Layer `M_L` `last_pos` L2 Retention Alignment]:", flush=True)
    for fnm, row in xray["perlayer_M_lastpos_l2_align"].items():
        print(f"    {fnm:18s} | T_EN={row['T_EN']:.4f} T_ML={row['T_ML']:.4f} | WL={row['WL']:.4f} OB={row['OB']:.4f} AR={row['AR']:.4f} | dAR={row['gap_AR_TEN']:+.4f} dCT={row['gap_C_T']:+.4f}", flush=True)
    report["part_a_xray"] = xray

    # Pick `#1` of `{U4a_ShPlusAttn, U4b_ShPlusRouter, U4c_ShPlusPR}` strictly from `A.1` `gap_C_T + 0.5*gap_AR_TEN`!
    u4_pool = ["U4a_ShPlusAttn", "U4b_ShPlusRouter", "U4c_ShPlusPR"]
    u4_pick = max(u4_pool, key=lambda k: xray["perlayer_M_lastpos_l2_align"][k]["gap_C_T"] + 0.5 * xray["perlayer_M_lastpos_l2_align"][k]["gap_AR_TEN"])
    # Check if `last_pos` `spike_p2r` clears Critic #41's `>= 5%` `T vs WL` gate!
    sp_l = xray["last_pos_spike_p2r"]
    run_spike = (min(sp_l["T_EN"], sp_l["T_ML"]) >= 1.05 * sp_l["WL"])
    print(f"  [A.1 Gate Decisions] U4_pick=`{u4_pick}` | run_spike={run_spike} (T_EN={sp_l['T_EN']}, T_ML={sp_l['T_ML']}, WL={sp_l['WL']})", flush=True)

    # Build anchors (`Cal_S3_Orig_G45`, `Cal_S3_Orig_G225`, `Cal_N2_Global_G45`)
    norm_covs_2d = [feats["Norm_wGate"], feats["Norm_Wd"], feats["Norm_Wg"]]
    door_covs_3d = [d19["E_door"], d19["n_d"], d19["n_g"], d19["n_u"]]
    rcs_3cov = within_layer_rg_hermite_residualize(feats["P_Read_CopySplit"], norm_covs_2d)
    duh_orig_nr, _ = strict_3d_rg_nr_gpu(p29_raw["DUH_Orig_Global"], door_covs_3d, dev, "DUH_Orig_Global")
    s_orig_45_gpu = build_halfspace_sum_door_field([rcs_3cov, duh_orig_nr.to(dev)], gamma=4.5, dev=dev)[0].to(dev)
    s_orig_225_gpu = build_halfspace_sum_door_field([rcs_3cov, duh_orig_nr.to(dev)], gamma=2.25, dev=dev)[0].to(dev)
    s_orig_rev225_gpu = build_halfspace_sum_door_field([rcs_3cov, duh_orig_nr.to(dev)], gamma=2.25, dev=dev, reverse=True)[0].to(dev)
    M_n2_glob = build_log_euclid_filter(p34_ops["S_sh_in"].to(dev), p34_ops["S_moe_in"].to(dev), gamma=4.5, eps=0.05)[0]

    cl_batch = prepare_train36_fullseq_batch(engine, probes32, tok, pad_id)

    def _run_t36(nm: str, sp: Optional[P35Spec]) -> Dict[str, Any]:
        ts = time.time()
        r = eval_train36_fullseq_p35(engine, cl_batch, sp)
        r["elapsed_s"] = round(time.time() - ts, 2)
        print(
            f"    {nm:28s} ({r['elapsed_s']:4.2f}s) | T_EN={r['T_EN']:+5.2f} T_ML={r['T_ML']:+5.2f} TBal={r['Triv_Bal']:+5.2f} | "
            f"WL={r['WL']:+5.2f} OB={r['OB']:+5.2f} AR={r['AR']:+5.2f} EOS={r['EOS_p']:.3f} | "
            f"Cw={r['Core_w']:+5.2f}(p={r['Core_p']:.3f},{r['Core_ok']},ex={r['Core_ex']}) Gap={r['CL_gap']:+5.2f}",
            flush=True,
        )
        return r

    def _mk_fam_spec(fnm: str, gamma: float = 4.5, mode: str = "fwd", door_gpu: Optional[torch.Tensor] = None) -> P35Spec:
        ev_a, V_a = eigs_map[fnm]
        M_L = build_perlayer_filter_from_eigs(
            ev_a, V_a, gamma=gamma, dev=dev,
            reverse=(mode == "rev"),
            randorth_seed=(35 if mode == "randorth" else None),
        )
        return P35Spec(f"{fnm}_{mode}_g{gamma}", door_scale_gpu=door_gpu, asym_gate_proj_gpu=M_L)

    t36: Dict[str, Any] = {}
    print("\n  [A.2 Full-Seq `TRAIN-36` (Anchors + <= 5 Pre-Registered 0-DOF Native-`mf_L` Challengers)]:", flush=True)
    t36["Raw_35B"] = _run_t36("Raw_35B", None)
    assert t36["Raw_35B"]["n_pos"] == 36 and t36["Raw_35B"]["EOS_p"] >= 0.95, t36["Raw_35B"]
    t36["Cal_S3_Orig_G45"] = _run_t36("Cal_S3_Orig_G45", P35Spec("Cal_Orig", door_scale_gpu=s_orig_45_gpu))
    t36["Cal_N2_Glob_G45"] = _run_t36("Cal_N2_Glob_G45", P35Spec("Cal_N2", asym_gate_proj_gpu=M_n2_glob))
    cal_o = t36["Cal_S3_Orig_G45"]

    uni_fams = ["U1_ShVsMoE", "U2_PartRatio", "U3_ShPlusCopy", u4_pick]
    for fnm in uni_fams:
        sp = _mk_fam_spec(fnm, gamma=4.5, mode="fwd")
        t36[fnm] = _run_t36(fnm, sp)
        del sp

    if run_spike:
        tau0 = math.sqrt(math.log(512.0))
        t36["U6_Smooth_SpikeClip"] = _run_t36("U6_Smooth_SpikeClip", P35Spec("Spk", spike_mode=("clip", tau0)))

    # Pick Top-2 unified `mf_L` families by `CL_gap + 2.5 * Core_p + 0.15 * AR`
    def _rank_u(k: str) -> float:
        r = t36[k]
        return r["CL_gap"] + 2.5 * r["Core_p"] + 0.15 * r["AR"] + (0.0 if r["EOS_p"] >= 0.80 else -10.0)

    top2_u = sorted(uni_fams, key=_rank_u, reverse=True)[:2]
    best_u = top2_u[0]

    # Exact `50/50` Half-Budget Diagnostic Composition (`best_u (G=2.25) + S3_Orig (G=2.25)` -> `2.25+2.25=4.50`!)
    comp_nm = f"U5_COMP_{best_u[:10]}225+O225"
    sp_comp = _mk_fam_spec(best_u, gamma=2.25, mode="fwd", door_gpu=s_orig_225_gpu)
    t36[comp_nm] = _run_t36(comp_nm, sp_comp)
    del sp_comp

    # A.3 Mandatory Matched Controls (Per-Layer `REV` & Per-Layer Haar `RandOrth` on Top-2 + ALL 3 controls on `U5_COMP`!)
    print(f"\n  [A.3 Mandatory Per-Layer `REV` & Independent Haar `RandOrth` Controls (Top-2={top2_u}, COMP=`{comp_nm}`)]:", flush=True)
    for fnm in top2_u:
        t36[f"REV_{fnm}"] = _run_t36(f"REV_{fnm}", _mk_fam_spec(fnm, gamma=4.5, mode="rev"))
        t36[f"RO_{fnm}"] = _run_t36(f"RO_{fnm}", _mk_fam_spec(fnm, gamma=4.5, mode="randorth"))

    t36[f"REV_BOTH_{comp_nm}"] = _run_t36(f"REV_BOTH_{comp_nm}", _mk_fam_spec(best_u, gamma=2.25, mode="rev", door_gpu=s_orig_rev225_gpu))
    t36[f"REV_NEW_{comp_nm}"] = _run_t36(f"REV_NEW_{comp_nm}", _mk_fam_spec(best_u, gamma=2.25, mode="rev", door_gpu=s_orig_225_gpu))
    t36[f"RO_NEW_{comp_nm}"] = _run_t36(f"RO_NEW_{comp_nm}", _mk_fam_spec(best_u, gamma=2.25, mode="randorth", door_gpu=s_orig_225_gpu))

    # Critic #41 Fixed Fair 5-Part Hard `TRAIN-36` Promotion Gate!
    def _check_promo(nm: str, is_comp: bool = False) -> Tuple[bool, str]:
        r = t36[nm]
        rv = t36[f"REV_BOTH_{nm}"] if is_comp else t36[f"REV_{nm}"]
        ro = t36[f"RO_NEW_{nm}"] if is_comp else t36[f"RO_{nm}"]
        g1 = (r["CL_gap"] > cal_o["CL_gap"]) or (r["Triv_Bal"] <= 3.50 and r["CL_gap"] >= 4.20)
        c_ok = int(r["Core_ok"].split("/")[0]); c_ex = int(r["Core_ex"].split("/")[0])
        g2 = (c_ok >= 23 and c_ex >= 21 and r["Core_p"] >= 0.72 and r["EOS_p"] >= 0.92 and r["AR"] >= 8.5 and r["AR_p"] >= 0.55 and r["WL"] >= 4.5 and r["OB"] >= 11.0)
        g3 = (r["T_EN"] <= 1.5 and r["T_ML"] <= 6.0 and r["T_ML_p"] <= 0.35)
        g4 = (r["CL_gap"] - rv["CL_gap"] >= 3.0) and (r["Core_p"] - rv["Core_p"] >= 0.15)
        if is_comp:
            rv_n = t36[f"REV_NEW_{nm}"]
            g4 = g4 and ((r["CL_gap"] - rv_n["CL_gap"] >= 1.5) and (r["Core_p"] - rv_n["Core_p"] >= 0.05))
        g5 = (r["CL_gap"] - ro["CL_gap"] >= 4.0) and (r["Triv_Bal"] <= ro["Triv_Bal"] - 4.0) and (r["Core_p"] >= ro["Core_p"] - 0.03)
        return bool(g1 and g2 and g3 and g4 and g5), f"g1_beat={g1}, g2_coreAR={g2}, g3_trivML={g3}, g4_rev={g4}, g5_ro={g5}"

    promoted = []
    for fnm in top2_u:
        ok, why = _check_promo(fnm, is_comp=False)
        print(f"    [Promo Gate `{fnm}`] pass={ok} ({why})", flush=True)
        if ok: promoted.append((fnm, False, t36[fnm]["CL_gap"]))
    ok_c, why_c = _check_promo(comp_nm, is_comp=True)
    print(f"    [Promo Gate `{comp_nm}`] pass={ok_c} ({why_c})", flush=True)
    if ok_c: promoted.append((comp_nm, True, t36[comp_nm]["CL_gap"]))

    print(f"  [Part A DONE in {time.time()-t_pa:.1f}s | Promoted={len(promoted)}]", flush=True)
    report["part_a_train36"] = t36
    report["part_a_top2_u"] = top2_u
    report["part_a_u4_pick"] = u4_pick
    report["part_a_promoted"] = [(n, ic) for n, ic, _ in promoted]
    _atomic_json_save(out_p, report)
    torch.cuda.empty_cache()

    # ================ PART B: ZERO-WASTE CONDITIONAL BRANCHING! ================
    if promoted:
        promoted.sort(key=lambda x: x[2], reverse=True)
        w_nm, w_comp, _ = promoted[0]
        w_fam = best_u if w_comp else w_nm
        w_gam = 2.25 if w_comp else 4.5
        print(f"\n================ PART B (BRANCH 1 — BREAKOUT PROMOTED!): FULL EVAL + CONTROLS ON `{w_nm}` ================", flush=True)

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

        sp_w = _mk_fam_spec(w_fam, gamma=w_gam, mode="fwd", door_gpu=(s_orig_225_gpu if w_comp else None))
        rows_w = score_eval_rpad_p35(engine, eval_suite, sp_w, pad_id)
        ga_w = run_glk_arith_p35(engine, enc_suite, arith8, sp_w, eos_ids, pad_id)
        pad_w = eval_pad2200_p35(engine, pad_item, sp_w, eos_ids)
        ag_w = _agg(rows_w)
        triv_pids = [p["p_ids"] for p in probes32 if p["group"] == "triv" and not p["id"].startswith(("T09_", "T10_", "T11_", "T12_"))][:6]
        wc_pids = [p["p_ids"] for p in probes32 if p["group"] in ("word_logic", "core_ob")][:6]
        cl_w = measure_cl_p35(engine, triv_pids, wc_pids, sp_w, pad_id)
        print(f"  [{w_nm}] {ag_w} | GLk20={ga_w['total_leak']}/13(d={ga_w['meta_dodge']},ec={ga_w['echo_parrot']},r4={ga_w['max_triv_rep4']}) Ar={ga_w['arith8_math']}(c={ga_w['arith8_concise']}) | PAD={pad_w['seq_margin']:+5.2f}('{pad_w['greedy32_text'][:18]}') | CL={cl_w}", flush=True)

        sp_rev = _mk_fam_spec(w_fam, gamma=w_gam, mode="rev", door_gpu=(s_orig_rev225_gpu if w_comp else None))
        rows_rev = score_eval_rpad_p35(engine, eval_suite, sp_rev, pad_id)
        pad_rev = eval_pad2200_p35(engine, pad_item, sp_rev, eos_ids)
        ag_rev = _agg(rows_rev)
        print(f"  [CTRL REV] {ag_rev} | PAD={pad_rev['seq_margin']:+5.2f}('{pad_rev['greedy32_text'][:18]}')", flush=True)

        sp_ro = _mk_fam_spec(w_fam, gamma=w_gam, mode="randorth", door_gpu=(s_orig_225_gpu if w_comp else None))
        rows_ro = score_eval_rpad_p35(engine, eval_suite, sp_ro, pad_id)
        pad_ro = eval_pad2200_p35(engine, pad_item, sp_ro, eos_ids)
        ag_ro = _agg(rows_ro)
        print(f"  [CTRL PerLayer RandOrth] {ag_ro} | PAD={pad_ro['seq_margin']:+5.2f}('{pad_ro['greedy32_text'][:18]}')", flush=True)

        sp_bf = P35Spec(
            "w_bf16",
            door_scale_gpu=(sp_w.door_scale_gpu.to(torch.bfloat16).float() if sp_w.door_scale_gpu is not None else None),
            asym_gate_proj_gpu=sp_w.asym_gate_proj_gpu.to(torch.bfloat16).float(),
        )
        drift_w = audit_bf16_drift_25_named(rows_w, score_eval_rpad_p35(engine, eval_suite, sp_bf, pad_id))
        print(f"  [Named 25-Item BF16 Drift] {drift_w}", flush=True)
        report["part_b_branch"] = "BRANCH_1_BREAKOUT"
        report["part_b_winner"] = {
            "name": w_nm, **ag_w, "glk20_arith12": ga_w, "pad2200": pad_w, "cl": cl_w, "rows": rows_w,
            "ctrl_rev": {**ag_rev, "pad2200": pad_rev, "rows": rows_rev},
            "ctrl_randorth": {**ag_ro, "pad2200": pad_ro, "rows": rows_ro}, "bf16_drift": drift_w,
        }
    else:
        print("\n================ PART B (BRANCH 2 — ZERO LOSER WASTE): ORACLE SPECTRAL OVERLAP + RoPE-FIXED `v17` SOCRATIC ================", flush=True)
        # 1. `~1.5s` Spectral Overlap Autopsy (`last_pos` Oracle `WL+OB vs T_EN` & `AR vs T_EN` vs pure-weight tangents!)
        mf_g = xray_cache["mf_last"].to(dev)
        grp_of = xray_cache["grp_of"]
        i_ten = [i for i, g in enumerate(grp_of) if g == "T_EN"]
        i_wlo = [i for i, g in enumerate(grp_of) if g in ("WL", "OB")]
        i_ar = [i for i, g in enumerate(grp_of) if g == "AR"]
        X_ten = mf_g[:, i_ten, :].reshape(-1, D).double()
        X_wlo = mf_g[:, i_wlo, :].reshape(-1, D).double()
        X_ar = mf_g[:, i_ar, :].reshape(-1, D).double()
        L_orc_wlo = _log_spd_f64((X_wlo.T @ X_wlo / len(X_wlo)).float(), 0.05) - _log_spd_f64((X_ten.T @ X_ten / len(X_ten)).float(), 0.05)
        L_orc_ar = _log_spd_f64((X_ar.T @ X_ar / len(X_ar)).float(), 0.05) - _log_spd_f64((X_ten.T @ X_ten / len(X_ten)).float(), 0.05)
        cos_wlo_ar = round(float(((L_orc_wlo * L_orc_ar).sum() / (L_orc_wlo.norm() * L_orc_ar.norm()).clamp_min(1e-12)).item()), 4)
        overlap = {"oracle_cos_WLOB_vs_AR": cos_wlo_ar}
        for fnm, (ev_a, V_a) in eigs_map.items():
            # Mean tangent cosine across layers `L=0..39`
            c_w, c_a = 0.0, 0.0
            for L in range(R):
                V = V_a[L].to(dev, dtype=torch.float64); ev = ev_a[L].to(dev, dtype=torch.float64)
                Lt = (V * ev.unsqueeze(0)) @ V.T
                ln = Lt.norm().clamp_min(1e-12)
                c_w += float(((Lt * L_orc_wlo).sum() / (ln * L_orc_wlo.norm())).item())
                c_a += float(((Lt * L_orc_ar).sum() / (ln * L_orc_ar.norm())).item())
            overlap[fnm] = {"cos_orc_WLOB": round(c_w / R, 4), "cos_orc_AR": round(c_a / R, 4)}
        print(f"  [B.2a Spectral Overlap Autopsy (Oracle vs Pure-Weight Tangents)] {overlap}", flush=True)
        report["part_b_spectral_overlap"] = overlap

        # 2. RoPE-Fixed, Grader-Fixed, FULL-BUDGET (`192/160`) `v17` Live Greedy Socratic Baseline on `P30_F3`!
        ts_s = time.time()
        soc = run_v17_socratic_strict_p35(engine, P35Spec("P30_F3_Orig_G45", door_scale_gpu=s_orig_45_gpu), eos_ids, pad_id)
        soc["elapsed_s"] = round(time.time() - ts_s, 1)
        print(f"  [B.2b RoPE-Fixed `v17_strict` Live Socratic on `P30_F3` ({soc['elapsed_s']}s)] {soc['summary']}", flush=True)
        report["part_b_branch"] = "BRANCH_2_AUTOPSY_AND_FIXED_SOCRATIC"
        report["part_b_p30_f3_socratic_fixed"] = soc

    report["total_elapsed_s"] = round(time.time() - t_all, 1)
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 35 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
