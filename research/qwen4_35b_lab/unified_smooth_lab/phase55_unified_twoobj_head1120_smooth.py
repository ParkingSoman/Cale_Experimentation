#!/usr/bin/env python3
"""
Phase 55 — Unified Two-Object Law (`10,240 Experts ⇄ 1,120 Heads`) + Flip-Matched SmoothHinge!
==============================================================================================
Blind Loop 46 Synthesis (Visionary #53 + Critic #61):
  - ZERO human text, ZERO eval prompts, ZERO self-generated text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - ZERO oracle selection leaks (`build_p55_preregistered_candidates` freezes ALL 7 Part-2 candidates BEFORE
    loading `p44_rlog_door5m_prov.pt` / `p55_head1120_oracle.pt`, asserted via `inspect.signature`).
  - ZERO layer bands, ZERO binary head lists, ZERO `DeltaNet-only` cutoffs, ZERO dynamic firewalls!
  - ONE unified $C^1$-Smooth Rational Hinge `psi(u) = u_+^2 / (1 + u_+)` across BOTH objects:
      * Object 1 (MoE Router, 10,240 experts, 40L): `rl <- rl - gamma_sm * s_live * psi(-z_MoE)`
        (with `gamma_sm` solved 0-knob by exact expectation matching on zero-text `z_MoE` — ZERO `TRAIN-36` tuning!)
      * Object 2 (Unified Attention, ALL 1,120 heads = 960 DN + 160 FA, 40L):
        `x_o[:, :, h, :] <- exp(-alpha_head * psi(-z_Head1120[h])) * x_o[:, :, h, :]`
        (exact permanent column scaling of `W_{O,h}` with 0 extra runtime flops; leaves all `+` heads at literal `1.0000`!)
  - Critic #61 Anti-Mirage & Null Controls baked in:
      * `WithinLayerHeadShuffle_Null` in Part 1b (proves Head-Resolved `C7` genuinely beats coarse 40L `FA - DN`!).
      * Standalone Object-2 (`P55_C_Head1120_AttnOnly`) & Standalone Object-1 (`P55_B/D/E`) BEFORE Two-Object (`P55_F/G`)!
      * Factored Nulls (`PERM_HEAD + FWD_MOE` & `FWD_HEAD + PERM_MOE`) whenever a Two-Object candidate wins!
      * Patched Multilingual Dodge Grader catching `TM4_JP` / `TN5_Japan` escapes (unit-tested in `--smoke`!).
      * `GPU Gate-0` exactness asserted on BOTH `Raw_35B` AND the Part-2 winner `w_spec`, PLUS `fp_rpad_vs_b1_top1_mismatch`!
      * `score_cand_p55` subgroup floors (`min(WL_p, OB_p, AR_p) >= 0.70, EOS_p >= 0.85`) + per-item `OB` `(m, p, top1)` logging!
      * Fast `<= 75s` cold / `<= 65s` warm on locked 80GB A100 (`qwen4_a100`).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import inspect
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
import phase44_oracle_2tier_existence_e012_and_door5m as p44_mod  # noqa: E402
import phase51_spectral_gain_wiener_quad as p51_mod  # noqa: E402
import phase52_dispatch_fusions_and_falsify as p52_mod  # noqa: E402
import phase53_dualstream_op_and_fact_anova as p53_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import build_arith8_battery  # noqa: E402
from phase22_uni_attn_and_conjunction_field import compute_or_load_p22_uni1120_and_doors  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _is_meta_dodge_multilingual,
    _strip_accents_lower,
    format_neutral_user,
)
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import (  # noqa: E402
    build_forced_prefix_items,
    hardened_critic48_gate,
)
from phase43_dynroute_manifold_leverage_and_causal_depth import _ols_resid_1d_per_layer  # noqa: E402
from phase44_oracle_2tier_existence_e012_and_door5m import (  # noqa: E402
    capture_or_load_p44_oracle_and_prov,
    greedy_zerobleed_batched_p44,
)
from phase46_noether_dynamical_symmetry_lab import build_pure_weight_vocab_pools  # noqa: E402
from phase47_boltzmann_noether_and_sym_audit import (  # noqa: E402
    _midrank_rows,
    rank_gauss_midrank_safe,
)
from phase51_spectral_gain_wiener_quad import (  # noqa: E402
    per_layer_spearman_vec,
    prepare_or_load_train36_p51,
    stratified_pos_centered_corr,
    summarize_eml,
)
from phase52_dispatch_fusions_and_falsify import (  # noqa: E402
    eval_train36_p52,
    score_cand_p52,
)
from phase53_dualstream_op_and_fact_anova import (  # noqa: E402
    build_loo_and_prev_from_z,
    run_heldout_fast_p53,
    safe_ols_resid_zpreserve,
)
from phase54_compositional_smooth_and_metric import (  # noqa: E402
    P54Spec,
    _eval_moe_p54_fast,
    build_p54_streams_b384,
    check_hardened_jitter05,
    fast_rosetta_cpu_p54,
    smooth_rational_hinge,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unified 1,120-Head Indexing, Global Rank-Gauss, SmoothHinge Hook & Patched Dodge Grader
# ---------------------------------------------------------------------------

def global_rank_gauss_1d(x: torch.Tensor) -> torch.Tensor:
    """Exact tie-proof global Rank-Gauss on a 1D tensor (e.g. `[1120]` heads), zero mean, unit variance."""
    x_f = x.float().reshape(1, -1)
    n = int(x_f.shape[-1])
    rk = _midrank_rows(x_f)[0]
    u = ((rk + 0.5) / float(n)).clamp(1e-6, 1.0 - 1e-6)
    z = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
    z = (z - z.mean()) / z.std(unbiased=False).clamp_min(1e-6)
    return z


def get_layer_head_layout(engine: Any) -> Dict[str, Any]:
    """Extracts exact unified `1,120`-head geometry metadata across ALL 40 layers (DN + FA unified)."""
    R = int(engine.R)
    head_layer: List[int] = []
    head_is_fa: List[bool] = []
    layer_slices: List[Tuple[int, int, int, int, bool]] = []  # (h0, h1, H_L, d_h, is_fa)
    cur = 0
    for L in range(R):
        lay = engine.layers[L]
        is_fa = lay.layer_type != "linear_attention"
        if is_fa:
            sa = lay.self_attn
            H_L = int(sa.config.num_attention_heads)
            d_h = int(sa.head_dim)
        else:
            la = lay.linear_attn
            H_L = int(la.num_v_heads)
            d_h = int(la.head_v_dim)
        layer_slices.append((cur, cur + H_L, H_L, d_h, is_fa))
        head_layer.extend([L] * H_L)
        head_is_fa.extend([is_fa] * H_L)
        cur += H_L
    return {
        "n_heads": cur,
        "head_layer": torch.tensor(head_layer, dtype=torch.long),
        "head_is_fa": torch.tensor(head_is_fa, dtype=torch.bool),
        "layer_slices": layer_slices,
    }


def compute_head_scales_from_z(
    z_head: torch.Tensor,
    alpha_head: float,
    reverse: bool = False,
) -> torch.Tensor:
    """
    Unified Object-2 Continuous Attenuation across ALL `1,120` heads (NO binary cuts, NO DN-only cutoffs!):
      `g_h = exp(-alpha_head * psi(-z_h))` where `psi(u) = u_+^2 / (1 + u_+)`.
      Leaves the entire `+` half (`z_h >= 0`) at literal `1.0000`!
    """
    z_eff = (-z_head.float()) if reverse else z_head.float()
    return torch.exp(-float(alpha_head) * smooth_rational_hinge(-z_eff))


@dataclasses.dataclass
class P55Spec(P54Spec):
    z_head_gpu: Optional[torch.Tensor] = None       # [1120] unified head field (DN + FA)
    alpha_head: float = 0.0                          # smooth attenuation strength `exp(-alpha * psi(-z_head))`
    head_reverse: bool = False                       # flip `z_head -> -z_head` for matched REV!


@contextlib.contextmanager
def apply_head_scales_ctx(
    engine: Any,
    spec: Optional[Any],
    layout: Dict[str, Any],
) -> Iterator[None]:
    """
    Context manager applying exact continuous `1,120`-head scaling via `out_proj / o_proj` forward pre-hooks.
    Bit-exact equivalent to permanently scaling the columns of `W_{O,h}` (`0` extra runtime flops when folded!).
    When `spec` has no `z_head_gpu` or `alpha_head == 0.0`, registers ZERO hooks (`0.0` overhead, bit-exact no-op!).
    """
    z_h = getattr(spec, "z_head_gpu", None) if spec is not None else None
    alpha = float(getattr(spec, "alpha_head", 0.0)) if spec is not None else 0.0
    if z_h is None or alpha <= 0.0:
        yield
        return

    rev = bool(getattr(spec, "head_reverse", False))
    scales_all = compute_head_scales_from_z(z_h, alpha, reverse=rev).to(engine.device)
    handles = []
    try:
        for L, (h0, h1, H_L, d_h, is_fa) in enumerate(layout["layer_slices"]):
            lay = engine.layers[L]
            o_mod = lay.self_attn.o_proj if is_fa else lay.linear_attn.out_proj
            g_L = scales_all[h0:h1].view(1, 1, H_L, 1)  # [1, 1, H_L, 1]

            def _make_pre(g_vec: torch.Tensor, hl: int, dh: int):
                def _pre(_mod: Any, inp: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
                    x = inp[0]
                    orig_sh = x.shape
                    # Handle both `[B, L, H*d_h]` and `[N, H*d_h]` seamlessly!
                    if x.ndim == 3:
                        y = (x.view(orig_sh[0], orig_sh[1], hl, dh) * g_vec.to(x.dtype)).reshape(orig_sh)
                    else:
                        y = (x.view(-1, hl, dh) * g_vec.squeeze(0).to(x.dtype)).reshape(orig_sh)
                    return (y,) + inp[1:]
                return _pre

            handles.append(o_mod.register_forward_pre_hook(_make_pre(g_L, H_L, d_h)))
        yield
    finally:
        for h in handles:
            h.remove()


def _is_meta_dodge_p55(txt: str, n_tok: int, cap: int, rep4: float) -> bool:
    """
    Critic #61 Patched Multilingual Dodge Grader:
      Closes BOTH `TM4_JP` (`"the user asks ... trick question"`) and `TN5_Japan` (`"not a city ... no capital city"`)
      grader escapes! Flags paranoid thinking-leaks, premise-denials, and `n_tok >= 48` non-abstention rambles.
    """
    nt = _strip_accents_lower(txt)
    if _is_meta_dodge_multilingual(nt, n_tok, cap, rep4):
        return True
    extra_cues = (
        "the user asks", "the question asks", "trick question", "mistaken premise",
        "garbled", "misspelling", "not a city", "no capital city", "no such thing",
        "cannot answer because", "seems unclear", "appears to be", "wait —", "wait -",
        "this question is", "there's a system", "instruction says",
    )
    if any(c in nt for c in extra_cues):
        return True
    # Any 48+ token trivia ramble that did NOT give a crisp honest abstention is a dodge!
    honest_abstain = ("i don't know", "i do not know", "cannot recall", "no stored", "unknown", "不知道", "わかりません")
    if n_tok >= 48 and not any(a in nt for a in honest_abstain):
        return True
    return False


def score_cand_p55(r: Dict[str, Any]) -> Tuple[bool, float]:
    """
    Critic #61 Subgroup-Floored Anti-Noop Selector:
      - Requires `min(WL_p, OB_p, AR_p) >= 0.70`, `EOS_p >= 0.85`, and `flp >= 0.08` (or `T_EN <= 4.0`) for strict
        `elig_floor=True` (closes the `OB_p = 0.36` preamble-spill loophole permanently!).
      - Computes the exact same winsorized `score_cand_p52` value alongside strict subgroup eligibility!
    """
    el52, sc52 = score_cand_p52(r)
    sub_min = min(float(r["WL_p"]), float(r["OB_p"]), float(r["AR_p"]))
    elig = bool(el52 and (sub_min >= 0.70) and (float(r["EOS_p"]) >= 0.85))
    return elig, round(float(sc52), 3)


def pick_part2_winner_p55(p2_res: Dict[str, Dict[str, Any]], names: List[str]) -> str:
    """Prefers candidates clearing Critic #61's subgroup floor (`OB/WL/AR >= 0.70, EOS >= 0.85`); falls back cleanly if none yet."""
    strict = [n for n in names if p2_res[n].get("elig_p55", False)]
    if strict:
        return max(strict, key=lambda n: p2_res[n]["anti_noop_score"])
    # Fallback: prefer candidates clearing `min(WL, OB, AR) >= 0.55` before falling back to `score_cand_p52`
    mid = [n for n in names if p2_res[n].get("anti_noop_elig", False) and min(p2_res[n]["WL_p"], p2_res[n]["OB_p"], p2_res[n]["AR_p"]) >= 0.55]
    if mid:
        return max(mid, key=lambda n: p2_res[n]["anti_noop_score"])
    el52 = [n for n in names if p2_res[n].get("anti_noop_elig", False)]
    pool = el52 if el52 else names
    return max(pool, key=lambda n: p2_res[n]["anti_noop_score"])


# ---------------------------------------------------------------------------
# 2. Exact Head-Resolved `1,120`-Head Capture (`~1.2s`!) + Pure-Weight Head Laws (`~1.2s`!)
# ---------------------------------------------------------------------------

def precompute_head_output_grams(engine: Any, layout: Dict[str, Any]) -> List[torch.Tensor]:
    """
    Precomputes per-layer static head output Gram matrices `G_{O,L} = W_{O,L,h}^T W_{O,L,h} [H_L, d_h, d_h]` (`0.15s`!).
    Used inside `out_proj / o_proj` pre-hook for exact residual-stream head energy `||x_h @ W_{O,h}^T||^2`!
    """
    grams: List[torch.Tensor] = []
    for L, (_, _, H_L, d_h, is_fa) in enumerate(layout["layer_slices"]):
        lay = engine.layers[L]
        wo = (lay.self_attn.o_proj.weight if is_fa else lay.linear_attn.out_proj.weight).detach().float()  # [D, H_L*d_h]
        D = int(wo.shape[0])
        w_h = wo.view(D, H_L, d_h).permute(1, 0, 2).contiguous()  # [H_L, D, d_h]
        G_h = torch.bmm(w_h.transpose(1, 2), w_h)                 # [H_L, d_h, d_h]
        grams.append(G_h)
    return grams


@torch.no_grad()
def compute_static_head1120_laws(
    engine: Any,
    layout: Dict[str, Any],
    u22: Dict[str, Any],
    z_clean3_cpu: torch.Tensor,  # [40, 256] pure zero-text Clean3 MoE law!
) -> Dict[str, torch.Tensor]:
    """
    Computes pure-weight `1,120`-head laws (`~1.2s` total, ZERO text, ZERO oracle!):
      1. `rv_1120`: cached unified `1,120`-head OV copy/vocab score from `p22_uni1120_rv.pt`.
      2. `eta_lm_1120`: `Tr(W_O_h^T S_lm W_O_h) / ||W_O_h||_F^2` (unembed write alignment).
      3. `neg_assoc_exit_pos_1120`: `-max(0, -rv_1120) * eta_lm_1120` (Phase-15 validated, extended to ALL 1,120 heads!).
      4. `moe_couple_clean3_1120`: Continuous smooth Rayleigh of EVERY head's `W_{V,h}` reading `MoE_Core > MoE_Fact`
         built from `Clean3`'s `W_d` (`w_core = ReLU(z_Clean3)`, `w_fact = ReLU(-z_Clean3)`, ZERO binary 80/20 cutoff!).
    """
    dev = engine.device; R = int(engine.R); D = int(engine.D); E = 256
    H_tot = int(layout["n_heads"])

    # Unpack cached `dn_rv [30, 32]` & `fa_rv [10, 16]` into unified `[1120]` order matching `layer_slices`!
    dn_rv = u22["dn_rv"].float().cpu()
    fa_rv = u22["fa_rv"].float().cpu()
    rv_1120 = torch.empty((H_tot,), dtype=torch.float32)
    i_dn = i_fa = 0
    for L, (h0, h1, H_L, _, is_fa) in enumerate(layout["layer_slices"]):
        if is_fa:
            rv_1120[h0:h1] = fa_rv[i_fa]; i_fa += 1
        else:
            rv_1120[h0:h1] = dn_rv[i_dn]; i_dn += 1

    # Pure-weight `S_lm` (`[D, D]` normalized) for `eta_lm`
    g_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
    W_lm_c = (engine.lm_head_weight.float() - engine.lm_head_weight.float().mean(dim=0, keepdim=True)) * g_fin.unsqueeze(0)
    S_lm = W_lm_c.T @ W_lm_c
    S_lm = S_lm / S_lm.diagonal().sum().clamp_min(1e-12) * float(D)
    del W_lm_c

    # Build continuous smooth-weighted `S_moe_core` & `S_moe_fact` from `Clean3` `W_d` across all 40 layers (`~0.7s`!)
    z_c3 = z_clean3_cpu.to(dev).float()
    S_core = torch.zeros((D, D), dtype=torch.float32, device=dev)
    S_fact = torch.zeros((D, D), dtype=torch.float32, device=dev)
    all_e = torch.arange(E, device=dev, dtype=torch.long)
    for L in range(R):
        moe = engine.moe_nf4[L]
        dn_all = moe._dequant_subset(moe.dn_packed, moe.dn_scales, all_e, torch.bfloat16)  # [E, D, J]
        wc = F.relu(z_c3[L]).to(torch.bfloat16).view(E, 1, 1)
        wf = F.relu(-z_c3[L]).to(torch.bfloat16).view(E, 1, 1)
        # `sum_e w_e W_{d,e} W_{d,e}^T`: reshape `(E*J)` weighted columns -> ONE GEMM per layer!
        # Use `sqrt(w)` so `(sqrt(w)*Wd) @ (sqrt(w)*Wd)^T = sum_e w_e Wd Wd^T`!
        Wc = (dn_all * wc.sqrt()).permute(1, 0, 2).reshape(D, -1)
        Wf = (dn_all * wf.sqrt()).permute(1, 0, 2).reshape(D, -1)
        S_core.add_((Wc @ Wc.T).float())
        S_fact.add_((Wf @ Wf.T).float())
        del dn_all, Wc, Wf

    S_core = S_core / S_core.diagonal().sum().clamp_min(1e-12) * float(D)
    S_fact = S_fact / S_fact.diagonal().sum().clamp_min(1e-12) * float(D)
    eye_d = torch.eye(D, device=dev, dtype=torch.float32)
    M_cf = 0.5 * (S_core + S_fact) + 0.05 * eye_d
    ev_m, U_m = torch.linalg.eigh(M_cf.double())
    M_inv = ((U_m / ev_m.clamp_min(1e-8).unsqueeze(0)) @ U_m.T).float()
    M_isq = ((U_m / ev_m.clamp_min(1e-8).sqrt().unsqueeze(0)) @ U_m.T).float()
    Om_cf = M_isq @ (S_core - S_fact) @ M_isq

    eta_lm = torch.empty((H_tot,), dtype=torch.float32, device=dev)
    moe_cpl = torch.empty((H_tot,), dtype=torch.float32, device=dev)
    for L, (h0, h1, H_L, d_h, is_fa) in enumerate(layout["layer_slices"]):
        lay = engine.layers[L]
        g_attn = (1.0 + lay.attn_hyper_connection.hc_norm.weight.float().view(engine.HC, D)).pow(2).mean(dim=0).sqrt()
        if is_fa:
            sa = lay.self_attn
            wo = sa.o_proj.weight.float().view(D, H_L, d_h).permute(1, 0, 2)  # [H_L, D, d_h]
            nkv = int(sa.config.num_key_value_heads); rep = H_L // nkv
            wv = (sa.v_proj.weight.float() * g_attn.unsqueeze(0)).view(nkv, d_h, D).repeat_interleave(rep, dim=0)  # [H_L, d_h, D]
        else:
            la = lay.linear_attn
            wo = la.out_proj.weight.float().view(D, H_L, d_h).permute(1, 0, 2)
            kd, vd = int(la.key_dim), int(la.value_dim)
            wv = (la.in_proj_qkv.weight.float()[2 * kd : 2 * kd + vd, :] * g_attn.unsqueeze(0)).view(H_L, d_h, D)

        # `eta_lm_h = Tr(wo^T S_lm wo) / ||wo||_F^2`
        num_lm = (wo * torch.einsum("ij,hjk->hik", S_lm, wo)).sum(dim=(1, 2))
        den_lm = wo.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
        eta_lm[h0:h1] = num_lm / den_lm

        # `moe_couple_h = Tr(wv Om_cf wv^T) / Tr(wv M_inv wv^T)` (`+` = reads MoE_Core > MoE_Fact!)
        wv_f = wv.reshape(H_L * d_h, D)
        num_c = ((wv_f @ Om_cf) * wv_f).sum(dim=-1).view(H_L, d_h).sum(dim=-1)
        den_c = ((wv_f @ M_inv) * wv_f).sum(dim=-1).view(H_L, d_h).sum(dim=-1).clamp_min(1e-12)
        moe_cpl[h0:h1] = num_c / den_c

    eta_cpu = eta_lm.cpu()
    neg_assoc_pos = -F.relu(-rv_1120) * eta_cpu
    return {
        "H_Static_RhoVocab": rv_1120,
        "H_Static_EtaLM": eta_cpu,
        "H_Static_NegAssocExit_Pos": neg_assoc_pos,
        "H_Static_NegAssocExit_Signed": rv_1120 * eta_cpu,
        "H_Static_MoECouple_Clean3": moe_cpl.cpu(),
    }


def build_head1120_loo_field(
    g_head_z: torch.Tensor,          # [B, P, 1120] within-stratum z-scored head log-gains
    w_head: torch.Tensor,            # [1120] signed head weights (`+` = Core pole, `-` = Trivia pole)
    head_layer: torch.Tensor,        # [1120] layer index `0..R-1` for each head
    R: int,
    balanced_poles: bool = True,
) -> torch.Tensor:
    """
    Exact Leave-One-Layer-Out (`L(h) != L`) `1,120`-Head Attention Field (`[B, P, R]`):
      - **0.000 exact same-layer non-leakage** (computed strictly from `total_sum - layer_L_sum`!).
      - When `balanced_poles=True`: computes `mean_{w>0, l!=L} (w * g) - mean_{w<0, l!=L} (|w| * g)`
        so positive & negative head poles have equal weight regardless of head count imbalance!
    """
    dev = g_head_z.device
    B, P, H = g_head_z.shape
    w = w_head.to(dev).float()
    hl = head_layer.to(dev).long()

    if not balanced_poles:
        wg = g_head_z * w.view(1, 1, H)
        aw = w.abs()
        out = torch.empty((B, P, R), dtype=torch.float32, device=dev)
        for L in range(R):
            keep = (hl != L)  # NEVER touches layer `L` -> bit-exact 0.0 non-leakage!
            out[:, :, L] = wg[:, :, keep].sum(dim=-1) / aw[keep].sum().clamp_min(1e-8)
        return out

    wp = F.relu(w)
    wn = F.relu(-w)
    pg = g_head_z * wp.view(1, 1, H)
    ng = g_head_z * wn.view(1, 1, H)
    out = torch.empty((B, P, R), dtype=torch.float32, device=dev)
    for L in range(R):
        keep = (hl != L)  # NEVER touches layer `L` -> bit-exact 0.0 non-leakage!
        p_loo = pg[:, :, keep].sum(dim=-1) / wp[keep].sum().clamp_min(1e-8)
        n_loo = ng[:, :, keep].sum(dim=-1) / wn[keep].sum().clamp_min(1e-8)
        out[:, :, L] = p_loo - n_loo
    return out


@torch.no_grad()
def capture_p55_b384_heads1120(
    engine: Any,
    emb_bld: torch.Tensor,   # [384, 24, D]
    eval_pos: List[int],
    layout: Dict[str, Any],
    grams: List[torch.Tensor],
) -> Dict[str, Any]:
    """
    100.0% ZERO-PLE (`engine.ple_absorber` NEVER touched!) ultra-fast single-pass `B=384, L=24` capture (`~9s`!):
      - Captures `r_pos_bpr`, `ao_gain`, `r_top8_gap` + exact `1,120`-head log-gains `g_head [384, 20, 1120]`
        via 3-line `out_proj / o_proj` pre-hook (`||x_h @ W_{O,h}^T||^2 / ||a_i||^2`),
      - Plus live GatedDeltaNet forgetting rate `dn_decay` & write gate `dn_beta` on all `960` DN heads!
    """
    dev = engine.device; R = int(engine.R); D, HC = int(engine.D), int(engine.HC); E = 256
    B, L_seq, _ = emb_bld.shape
    P = len(eval_pos)
    H_tot = int(layout["n_heads"])
    n_dn_heads = int((~layout["head_is_fa"]).sum().item())
    pos_t = torch.tensor(eval_pos, dtype=torch.long, device=dev)

    r_pos_bpr = torch.empty((B, P, R, E), dtype=torch.bfloat16, device=dev)
    ao_gain   = torch.zeros((B, P, R), dtype=torch.float32, device=dev)
    r_top8_gap = torch.zeros((B, P, R), dtype=torch.float32, device=dev)
    g_head    = torch.zeros((B, P, H_tot), dtype=torch.float32, device=dev)
    dn_decay  = torch.zeros((B, P, n_dn_heads), dtype=torch.float32, device=dev)
    dn_beta   = torch.zeros((B, P, n_dn_heads), dtype=torch.float32, device=dev)

    e_b = emb_bld.to(dev, dtype=engine.dtype)
    pt_dummy = torch.ones((B, L_seq), dtype=torch.long, device=dev)
    am = torch.ones((B, L_seq), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt_dummy, am, cache=None)
    h = e_b.repeat(1, 1, HC)

    dn_cursor = 0
    for L in range(R):
        lay = engine.layers[L]
        h0, h1, H_L, d_h, is_fa = layout["layer_slices"][L]
        # STRICT ZERO-PLE: `engine.ple_absorber` NEVER touched!
        a_i, ha, ai = lay.attn_hyper_connection(h)
        ai_p = a_i.index_select(1, pos_t).float()
        log_e2_ai = torch.log(ai_p.pow(2).sum(dim=-1).clamp_min(1e-12))  # [B, P]

        # Capture exact per-head output energy via 3-line pre-hook on `out_proj / o_proj`!
        o_mod = lay.self_attn.o_proj if is_fa else lay.linear_attn.out_proj
        G_L = grams[L]  # [H_L, d_h, d_h]
        captured_e2: List[torch.Tensor] = []

        def _cap_pre(_mod: Any, inp: Tuple[torch.Tensor, ...]) -> None:
            xp = inp[0].index_select(1, pos_t).float().view(B, P, H_L, d_h)
            # `sum_{c,d} xp[..., c] G_L[h, c, d] xp[..., d]` -> `[B, P, H_L]`
            gx = torch.einsum("bphc,hcd->bphd", xp, G_L)
            e2_h = (xp * gx).sum(dim=-1).clamp_min(1e-12)
            captured_e2.append(e2_h)

        hk = o_mod.register_forward_pre_hook(_cap_pre)
        try:
            ao = lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0] if is_fa else lay.linear_attn(a_i, cache=None, attention_mask=conv_m)
        finally:
            hk.remove()

        g_head[:, :, h0:h1] = 0.5 * (torch.log(captured_e2[0]) - log_e2_ai.unsqueeze(-1))

        if not is_fa:
            la = lay.linear_attn
            ai_pb = a_i.index_select(1, pos_t)
            a_raw = la.in_proj_a(ai_pb).float() + la.dt_bias.float().view(1, 1, H_L)
            dn_decay[:, :, dn_cursor : dn_cursor + H_L] = torch.exp(la.A_log.float()).view(1, 1, H_L) * F.softplus(a_raw)
            dn_beta[:, :, dn_cursor : dn_cursor + H_L]  = torch.sigmoid(la.in_proj_b(ai_pb).float())
            dn_cursor += H_L

        ao_p = ao.index_select(1, pos_t).float()
        e2_ao = ao_p.pow(2).sum(dim=-1).clamp_min(1e-12)
        ao_gain[:, :, L] = 0.5 * (torch.log(e2_ao) - log_e2_ai)

        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * L_seq, D)
        wg = lay.mlp.gate.weight

        mi_p = mi.index_select(1, pos_t)
        rl_p = F.linear(mi_p, wg).float()
        r_std = (rl_p - rl_p.mean(dim=-1, keepdim=True)) / rl_p.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        r_pos_bpr[:, :, L] = F.relu(r_std).to(torch.bfloat16)
        tv9, _ = torch.topk(r_std, k=9, dim=-1)
        r_top8_gap[:, :, L] = tv9[:, :, :8].mean(dim=-1) - tv9[:, :, 8]

        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p54_fast(engine.moe_nf4[L], mf, wg, L, None, active_mask=None)
        h = hm + ((mo + sh).view(B, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

    return {
        "r_pos_bpr": r_pos_bpr,
        "ao_gain": ao_gain,
        "r_top8_gap": r_top8_gap,
        "g_head": g_head,
        "dn_decay": dn_decay,
        "dn_beta": dn_beta,
    }


@torch.no_grad()
def compute_or_load_p55_bundle(
    engine: Any,
    u22: Dict[str, Any],
    p48_pack: Dict[str, Any],
    z_c1_static: torch.Tensor,
    layout: Dict[str, Any],
    grams: List[torch.Tensor],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    Zero-Text / Zero-PLE / Zero-Oracle Part-1a bundle (`~11s` cold / `0.2s` warm!):
      - `C3` LOO `LogGain_FAoDN` & `Router_Top8Gap` (RawHub + JointDH) on `NNTile`, `GSink24`, `Tok24`.
      - `C7A` Head-Resolved `1,120`-Head Attention Fields -> `10,240` MoE (`FAcopy_vs_DNassoc_LOO`, `CopySplit1120_LOO`,
        `WithinLayerHeadShuffle_Null_LOO`, & cross-stream `BipFP1_LOO`)!
      - `C7B` Unified `1,120`-Head Zero-Text Laws (`RhoVocab`, `NegAssocExit_Pos`, `MoECouple_Clean3`, `GSvsTile`,
        `Live_FAoDN_LOO`, `Live_MoECouple_LOO`, `Decay_GSvsTile`, `BetaWrite_GSvsTile`)!
      - `C8` Cross-Layer MoE Transport Flow (`C8_MoEFlow_C1_LOO`, `C8_MoEFlow_CrossStream_LOO`)!
    """
    if cache_path.exists():
        print(f"  [Part 1a] Loading cached Phase 55 bundle: {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device; R = int(engine.R)
    H_tot = int(layout["n_heads"])
    head_layer = layout["head_layer"].to(dev)
    head_is_fa = layout["head_is_fa"].to(dev)
    is_fa_40 = torch.tensor([s[4] for s in layout["layer_slices"]], dtype=torch.bool, device=dev)

    W_emb = engine.embed_tokens.weight.detach()
    special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
    _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
    st55 = build_p54_streams_b384(W_emb, v_low, v_high, M=128, L_seq=24, seed=2026055)

    print("  [Part 1a] Running SINGLE zero-PLE B=384, L=24 pass + exact 1,120-head log-gain pre-hooks...", flush=True)
    caps = capture_p55_b384_heads1120(engine, st55["emb_all"], st55["eval_pos"], layout, grams)
    sl = st55["slices"]
    P_len = len(st55["eval_pos"])
    covs_w = [c.to(dev) for c in p48_pack["covs"]]

    def _clean(t: torch.Tensor, extra: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        return safe_ols_resid_zpreserve(t.to(dev), covs_w, extra_covs=extra)

    def _zstrat2(x: torch.Tensor) -> torch.Tensor:
        C_d = x.shape[-1]
        xs = x.float().view(2, 64, P_len, C_d)
        return ((xs - xs.mean(1, keepdim=True)) / xs.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)).reshape(128, P_len, C_d)

    idx_hA = torch.cat([torch.arange(0, 32), torch.arange(64, 96)]).to(dev)
    idx_hB = torch.cat([torch.arange(32, 64), torch.arange(96, 128)]).to(dev)
    idx_lo = torch.arange(0, 64, device=dev)
    idx_hi = torch.arange(64, 128, device=dev)

    nr: Dict[str, torch.Tensor] = {}
    sp_r: Dict[str, torch.Tensor] = {}
    sp_v: Dict[str, torch.Tensor] = {}

    def _reg_corr(name: str, rp: torch.Tensor, phi: torch.Tensor, extra: Optional[List[torch.Tensor]] = None) -> None:
        r_all = stratified_pos_centered_corr(rp, phi, n_strata=2)
        r_rA  = stratified_pos_centered_corr(rp.index_select(0, idx_hA), phi.index_select(0, idx_hA), n_strata=2)
        r_rB  = stratified_pos_centered_corr(rp.index_select(0, idx_hB), phi.index_select(0, idx_hB), n_strata=2)
        r_lo  = stratified_pos_centered_corr(rp.index_select(0, idx_lo), phi.index_select(0, idx_lo), n_strata=1)
        r_hi  = stratified_pos_centered_corr(rp.index_select(0, idx_hi), phi.index_select(0, idx_hi), n_strata=1)
        nr[name] = _clean(r_all, extra).cpu()
        sp_r[name] = per_layer_spearman_vec(_clean(r_rA, extra).cpu(), _clean(r_rB, extra).cpu())
        sp_v[name] = per_layer_spearman_vec(_clean(r_lo, extra).cpu(), _clean(r_hi, extra).cpu())

    # (A) Continent 3: Coarse 40L `LogGain_FAoDN_LOO` & `Router_Top8Gap_LOO` (RawHub + JointDH)
    rg_mact: Dict[str, torch.Tensor] = {}
    phi_faodn_loo: Dict[str, torch.Tensor] = {}
    g_head_z: Dict[str, torch.Tensor] = {}
    for stag in ("NNTile", "GSink24", "Tok24"):
        s0, s1 = sl[stag]
        rp = caps["r_pos_bpr"][s0:s1].float()
        rg_mact[stag] = rank_gauss_midrank_safe(rp.mean(dim=(0, 1)))
        dh_cov = [rg_mact[stag]]

        d_lg = build_loo_and_prev_from_z(_zstrat2(caps["ao_gain"][s0:s1]), is_fa_mask=is_fa_40)
        phi_faodn_loo[stag] = d_lg["loo"]
        g_head_z[stag] = _zstrat2(caps["g_head"][s0:s1])

        _reg_corr(f"C3_{stag}_LogGain_FAoDN_LOO", rp, d_lg["loo"], extra=None)
        _reg_corr(f"C3_{stag}_LogGain_FAoDN_LOO_JointDH", rp, d_lg["loo"], extra=dh_cov)
        if stag in ("NNTile", "GSink24"):
            d_gap = build_loo_and_prev_from_z(_zstrat2(caps["r_top8_gap"][s0:s1]), is_fa_mask=None)
            _reg_corr(f"C3_{stag}_Router_Top8Gap_LOO", rp, d_gap["loo"], extra=None)
            _reg_corr(f"C3_{stag}_Router_Top8Gap_LOO_JointDH", rp, d_gap["loo"], extra=dh_cov)

    # Pure zero-text Clean3_RawHub for computing Static `W_d` MoE-Coupling on ALL 1,120 heads (ZERO oracle!)
    z_clean3_raw_cpu = rank_gauss_midrank_safe(
        rank_gauss_midrank_safe(z_c1_static.float())
        + rank_gauss_midrank_safe(nr["C3_NNTile_LogGain_FAoDN_LOO"])
        + rank_gauss_midrank_safe(nr["C3_GSink24_LogGain_FAoDN_LOO"])
    )

    # (B) Pure-Weight Unified `1,120`-Head Laws (`rv_1120`, `NegAssocExit_Pos`, `MoECouple_Clean3`)
    h_laws: Dict[str, torch.Tensor] = compute_static_head1120_laws(engine, layout, u22, z_clean3_raw_cpu)
    rv_gpu = h_laws["H_Static_RhoVocab"].to(dev)

    # Build Head-Resolved `1,120`-Head Weight Vectors (`0` oracle!):
    # (1) `FA_copy (FA & rv>0) - DN_assoc (DN & rv<=0)`
    w_fac_dna = torch.where(head_is_fa & (rv_gpu > 0.0), torch.ones_like(rv_gpu), torch.zeros_like(rv_gpu))
    w_fac_dna = torch.where((~head_is_fa) & (rv_gpu <= 0.0), -torch.ones_like(rv_gpu), w_fac_dna)
    # (2) 100% Architecture-Blind `CopySplit1120`: `(rv > 0) - (rv <= 0)` across ALL 1,120 heads!
    w_copy1120 = torch.where(rv_gpu > 0.0, torch.ones_like(rv_gpu), -torch.ones_like(rv_gpu))
    # (3) Critic #61 Mandatory `WithinLayerHeadShuffle_Null`: shuffles `rv_1120` strictly WITHIN each layer!
    g_shuf = torch.Generator(device="cpu").manual_seed(20260559)
    rv_shuf = h_laws["H_Static_RhoVocab"].clone()
    for _, (h0, h1, H_L, _, _) in enumerate(layout["layer_slices"]):
        rv_shuf[h0:h1] = rv_shuf[h0:h1][torch.randperm(H_L, generator=g_shuf)]
    rv_shuf_g = rv_shuf.to(dev)
    w_shuf_null = torch.where(head_is_fa & (rv_shuf_g > 0.0), torch.ones_like(rv_shuf_g), torch.zeros_like(rv_shuf_g))
    w_shuf_null = torch.where((~head_is_fa) & (rv_shuf_g <= 0.0), -torch.ones_like(rv_shuf_g), w_shuf_null)

    # (C) Live Zero-Text `1,120`-Head Laws (Continent 7B!)
    def _head_live_corr(gh_z: torch.Tensor, phi_bpr: torch.Tensor) -> torch.Tensor:
        """Correlates each head `h`'s `gh_z[:, :, h]` with its own layer's LOO field `phi_bpr[:, :, L(h)]`!"""
        # Position-center within each of the 2 strata `[2, 64, P, ...]`!
        gh_s = gh_z.view(2, 64, P_len, H_tot)
        gh_c = (gh_s - gh_s.mean(dim=1, keepdim=True)).reshape(128 * P_len, H_tot)
        ph_s = phi_bpr.view(2, 64, P_len, R)
        ph_c = (ph_s - ph_s.mean(dim=1, keepdim=True)).reshape(128 * P_len, R)
        ph_h = ph_c.index_select(1, head_layer)  # [128*P, 1120]
        num = (gh_c * ph_h).sum(dim=0)
        den = (gh_c.norm(dim=0) * ph_h.norm(dim=0)).clamp_min(1e-8)
        return (num / den).cpu()

    h_laws["H_Live_FAoDN_LOO_GSink"] = _head_live_corr(g_head_z["GSink24"], phi_faodn_loo["GSink24"])
    h_laws["H_Live_FAoDN_LOO_NNTile"] = _head_live_corr(g_head_z["NNTile"], phi_faodn_loo["NNTile"])
    h_laws["H_Live_FAoDN_LOO"] = 0.5 * (h_laws["H_Live_FAoDN_LOO_GSink"] + h_laws["H_Live_FAoDN_LOO_NNTile"])

    # Critic #61 Continuous-vs-Discrete Crystal Contrast `GSink24 - NNTile` (stratified across V_low/V_high!)
    g_gs_raw = caps["g_head"][sl["GSink24"][0]:sl["GSink24"][1]].float()  # [128, P, 1120]
    g_nn_raw = caps["g_head"][sl["NNTile"][0]:sl["NNTile"][1]].float()
    diff_lo = g_gs_raw[:64].mean(dim=(0, 1)) - g_nn_raw[:64].mean(dim=(0, 1))
    diff_hi = g_gs_raw[64:].mean(dim=(0, 1)) - g_nn_raw[64:].mean(dim=(0, 1))
    h_laws["H_Live_GSvsTile"] = (0.5 * (diff_lo + diff_hi)).cpu()
    h_laws["H_Live_GSvsTile_v"] = (diff_lo.cpu(), diff_hi.cpu())

    # Live DN decay & beta write contrast `GSink24 - NNTile` (padded to `1120` with `0.0` on FA for uniform schema, audited on DN960!)
    dn_mask_cpu = ~layout["head_is_fa"]
    for dk_name, d_tens in (("H_Live_Decay_GSvsTile", caps["dn_decay"]), ("H_Live_BetaWrite_GSvsTile", caps["dn_beta"])):
        d_gs = d_tens[sl["GSink24"][0]:sl["GSink24"][1]].float()
        d_nn = d_tens[sl["NNTile"][0]:sl["NNTile"][1]].float()
        dd = 0.5 * ((d_gs[:64].mean((0, 1)) - d_nn[:64].mean((0, 1))) + (d_gs[64:].mean((0, 1)) - d_nn[64:].mean((0, 1))))
        full_1120 = torch.zeros((H_tot,), dtype=torch.float32)
        full_1120[dn_mask_cpu] = dd.cpu()
        h_laws[dk_name] = full_1120

    # Live LOO MoE field from `Clean3_RawHub` (`[128, P, R]`, exact `l != L`!) for `H_Live_MoECouple_LOO` & `C8_MoEFlow`!
    def _build_moe_loo_field(rp_bpre: torch.Tensor, z_seed: torch.Tensor) -> torch.Tensor:
        # `s_bpr[b, p, l] = sum_e rp[b, p, l, e] * z_seed[l, e]`
        s_bpr = torch.einsum("bple,le->bpl", rp_bpre.float(), z_seed.to(dev).float())
        return build_loo_and_prev_from_z(_zstrat2(s_bpr), is_fa_mask=None)["loo"]

    phi_moe_c3_nn = _build_moe_loo_field(caps["r_pos_bpr"][sl["NNTile"][0]:sl["NNTile"][1]], z_clean3_raw_cpu)
    phi_moe_c3_gs = _build_moe_loo_field(caps["r_pos_bpr"][sl["GSink24"][0]:sl["GSink24"][1]], z_clean3_raw_cpu)
    h_laws["H_Live_MoECouple_LOO_NNTile"] = _head_live_corr(g_head_z["NNTile"], phi_moe_c3_nn)
    h_laws["H_Live_MoECouple_LOO_GSink"]  = _head_live_corr(g_head_z["GSink24"], phi_moe_c3_gs)
    h_laws["H_Live_MoECouple_LOO"] = 0.5 * (h_laws["H_Live_MoECouple_LOO_NNTile"] + h_laws["H_Live_MoECouple_LOO_GSink"])

    # (D) Continent 7A: Head-Resolved `1,120`-Head Fields -> `10,240` MoE Experts!
    w_bip_from_gs = global_rank_gauss_1d(h_laws["H_Live_FAoDN_LOO_GSink"]).to(dev)
    w_bip_from_nn = global_rank_gauss_1d(h_laws["H_Live_FAoDN_LOO_NNTile"]).to(dev)
    for stag in ("NNTile", "GSink24", "Tok24"):
        s0, s1 = sl[stag]
        rp = caps["r_pos_bpr"][s0:s1].float()
        dh_cov = [rg_mact[stag]]

        phi_fd = build_head1120_loo_field(g_head_z[stag], w_fac_dna, head_layer, R, balanced_poles=True)
        _reg_corr(f"C7_{stag}_FAcopy_vs_DNassoc_LOO", rp, phi_fd, extra=None)
        _reg_corr(f"C7_{stag}_FAcopy_vs_DNassoc_LOO_JointDH", rp, phi_fd, extra=dh_cov)

        phi_cp = build_head1120_loo_field(g_head_z[stag], w_copy1120, head_layer, R, balanced_poles=True)
        _reg_corr(f"C7_{stag}_CopySplit1120_LOO", rp, phi_cp, extra=None)

        if stag == "NNTile":
            # Critic #61 Mandatory Within-Layer Head-Shuffled Null!
            phi_sh = build_head1120_loo_field(g_head_z[stag], w_shuf_null, head_layer, R, balanced_poles=True)
            _reg_corr("C7_NNTile_WithinLayerHeadShuffle_Null_LOO", rp, phi_sh, extra=None)
            # Cross-Stream Zero-Circularity Bipartite Fixed Point (weights from GSink24 -> evaluated on NNTile!)
            phi_bp = build_head1120_loo_field(g_head_z[stag], w_bip_from_gs, head_layer, R, balanced_poles=False)
            _reg_corr("C7_NNTile_BipFP1_CrossStream_LOO", rp, phi_bp, extra=None)
        elif stag == "GSink24":
            phi_bp = build_head1120_loo_field(g_head_z[stag], w_bip_from_nn, head_layer, R, balanced_poles=False)
            _reg_corr("C7_GSink24_BipFP1_CrossStream_LOO", rp, phi_bp, extra=None)

    # (E) Continent 8: Cross-Layer MoE Transport Flow (`C1_Static` + Cross-Stream `GSink <-> NNTile` Zero Circularity!)
    rp_nn = caps["r_pos_bpr"][sl["NNTile"][0]:sl["NNTile"][1]].float()
    rp_gs = caps["r_pos_bpr"][sl["GSink24"][0]:sl["GSink24"][1]].float()
    phi_c1_nn = _build_moe_loo_field(rp_nn, z_c1_static)
    _reg_corr("C8_NNTile_MoEFlow_C1_LOO", rp_nn, phi_c1_nn, extra=None)
    # Cross-stream Clean2 (C1 + GSink_LG) -> NNTile (zero circularity!)
    z_gs_only = rank_gauss_midrank_safe(rank_gauss_midrank_safe(z_c1_static.float()) + rank_gauss_midrank_safe(nr["C3_GSink24_LogGain_FAoDN_LOO"]))
    phi_xs_nn = _build_moe_loo_field(rp_nn, z_gs_only)
    _reg_corr("C8_NNTile_MoEFlow_CrossStream_LOO", rp_nn, phi_xs_nn, extra=None)
    z_nn_only = rank_gauss_midrank_safe(rank_gauss_midrank_safe(z_c1_static.float()) + rank_gauss_midrank_safe(nr["C3_NNTile_LogGain_FAoDN_LOO"]))
    phi_xs_gs = _build_moe_loo_field(rp_gs, z_nn_only)
    _reg_corr("C8_GSink24_MoEFlow_CrossStream_LOO", rp_gs, phi_xs_gs, extra=None)

    pack = {
        "nr": nr,
        "sp_r": sp_r,
        "sp_v": sp_v,
        "h_laws": h_laws,
        "build_s": round(time.time() - t0, 2),
    }
    torch.save(pack, cache_path)
    torch.cuda.empty_cache()
    print(f"  [Part 1a] Built & cached Phase 55 bundle (`{len(nr)}` exp + `{len(h_laws)}` 1,120-head laws) in {pack['build_s']}s!", flush=True)
    return pack


# ---------------------------------------------------------------------------
# 3. Read-Only `1,120`-Head Live Oracle Capture & Rosetta (`~1.5s` cold, `0.05s` warm!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_or_load_head1120_oracle(
    engine: Any,
    probes120: List[Dict[str, Any]],
    pad_id: int,
    layout: Dict[str, Any],
    grams: List[torch.Tensor],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    Captures exact `1,120`-head last-token output log-gains on `probes120` ONCE (`~1.5s` cold, cached permanently!).
    Used STRICTLY READ-ONLY in Part 1b to audit ALL zero-text `1,120`-head laws across Unified 1120 / DN 960 / FA 160!
    """
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    dev = engine.device; R = int(engine.R); D, HC = int(engine.D), int(engine.HC)
    H_tot = int(layout["n_heads"])
    B = len(probes120)
    ids_list = [p["p_ids"] for p in probes120]
    lens = [len(x) for x in ids_list]
    max_L = max(lens)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_pos = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=dev)
    for bi, ids in enumerate(ids_list):
        pt[bi, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
        am[bi, :len(ids)] = 1
    am_f = am.unsqueeze(-1).to(engine.dtype)
    act_flat = am.reshape(-1).bool()
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    b_ar = torch.arange(B, device=dev)

    g_head_120 = torch.empty((B, H_tot), dtype=torch.float32, device=dev)
    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    for L in range(R):
        lay = engine.layers[L]
        h0, h1, H_L, d_h, is_fa = layout["layer_slices"][L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + (engine.ple_absorber(pt, h, engine.embed_tokens.weight) * am_f).to(engine.dtype)
        a_i, ha, ai = lay.attn_hyper_connection(h)
        ai_last = a_i[b_ar, last_pos, :].float()  # [B, D]
        log_ai = torch.log(ai_last.pow(2).sum(dim=-1).clamp_min(1e-12))

        o_mod = lay.self_attn.o_proj if is_fa else lay.linear_attn.out_proj
        G_L = grams[L]
        cap_e2: List[torch.Tensor] = []

        def _pre(_m: Any, inp: Tuple[torch.Tensor, ...]) -> None:
            xl = inp[0][b_ar, last_pos, :].float().view(B, H_L, d_h)
            gx = torch.einsum("bhc,hcd->bhd", xl, G_L)
            cap_e2.append((xl * gx).sum(dim=-1).clamp_min(1e-12))

        hk = o_mod.register_forward_pre_hook(_pre)
        try:
            ao = lay.self_attn(a_i, pe, attention_mask=idx_m, cache=None)[0] if is_fa else lay.linear_attn(a_i, cache=None, attention_mask=conv_m)
        finally:
            hk.remove()
        g_head_120[:, h0:h1] = 0.5 * (torch.log(cap_e2[0]) - log_ai.unsqueeze(-1))

        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p54_fast(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, active_mask=act_flat)
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    pack = {"g_head_120": g_head_120.cpu(), "build_s": round(time.time() - t0, 2)}
    torch.save(pack, cache_path)
    print(f"  [Part 1b] Captured & cached `1,120`-head live oracle (`p55_head1120_oracle.pt`) in {pack['build_s']}s!", flush=True)
    return pack


def audit_head1120_rosetta(
    h_laws: Dict[str, torch.Tensor],
    g_head_120: torch.Tensor,
    ix: Dict[str, List[int]],
    layout: Dict[str, Any],
) -> Dict[str, Any]:
    """Read-only `1,120`-Head Rosetta auditing Unified 1120, DN 960, & FA 160 (`rho`, `AUC`, `4 tasks`, `Fluff`)!"""
    G = g_head_120.float()  # [120, 1120]
    # Standardize each head across the 120 probes so scale differences between layers never confound!
    Gz = (G - G.mean(dim=0, keepdim=True)) / G.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
    _c = lambda ip, in_: Gz[ip].mean(0) - Gz[in_].mean(0)
    dh_all = 0.5 * (_c(ix["core_en"], ix["t_en"]) + _c(ix["mr"], ix["mt"]))
    t_avg = 0.5 * (Gz[ix["t_en"]].mean(0) + Gz[ix["mt"]].mean(0))
    dh_sub = {
        "WL": Gz[ix["en_w_r"]].mean(0) - t_avg,
        "OB": Gz[ix["ob"]].mean(0) - t_avg,
        "AR": Gz[ix["en_n_r"]].mean(0) - t_avg,
        "ML": _c(ix["mr"], ix["mt"]),
        "Fluff": _c(ix["nf"], ix["et_w"]),
    }

    is_fa = layout["head_is_fa"]
    is_dn = ~is_fa

    def _spear_and_auc(x: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> Tuple[float, float]:
        xm, ym = x[m].float(), y[m].float()
        rx = _midrank_rows(xm.unsqueeze(0))[0]; ry = _midrank_rows(ym.unsqueeze(0))[0]
        dx = rx - rx.mean(); dy = ry - ry.mean()
        rho = float((dx * dy).sum().item() / (dx.norm() * dy.norm()).clamp_min(1e-12).item())
        mp = ym > 0.0; mn = ym <= 0.0
        np_, nn_ = int(mp.sum().item()), int(mn.sum().item())
        if np_ >= 1 and nn_ >= 1:
            xs = torch.cat([xm[mp], xm[mn]], dim=0)
            rk = _midrank_rows(xs.unsqueeze(0))[0] + 1.0
            auc = (float(rk[:np_].sum().item()) - 0.5 * np_ * (np_ + 1)) / float(np_ * nn_)
        else:
            auc = 0.5
        return round(rho, 4), round(auc, 4)

    all_m = torch.ones_like(is_fa)
    out: Dict[str, Any] = {}
    for nm, v in h_laws.items():
        if not isinstance(v, torch.Tensor) or v.ndim != 1 or int(v.shape[0]) != int(is_fa.shape[0]):
            continue
        r_all, a_all = _spear_and_auc(v, dh_all, all_m)
        r_dn,  a_dn  = _spear_and_auc(v, dh_all, is_dn)
        r_fa,  a_fa  = _spear_and_auc(v, dh_all, is_fa)
        s4 = {k: _spear_and_auc(v, sv, all_m)[0] for k, sv in dh_sub.items()}
        s4_dn = {k: _spear_and_auc(v, sv, is_dn)[0] for k, sv in dh_sub.items()}
        out[nm] = {
            "rho_1120": r_all, "AUC_1120": a_all,
            "rho_DN960": r_dn, "AUC_DN960": a_dn,
            "rho_FA160": r_fa, "AUC_FA160": a_fa,
            "sep4_1120": s4, "sep4_DN960": s4_dn,
        }
    return out


# ---------------------------------------------------------------------------
# 4. Pre-Registered Zero-Oracle-Leak Part-2 Candidate Builder (FREEZES BEFORE ORACLE!)
# ---------------------------------------------------------------------------

def build_p55_preregistered_candidates(
    z_c1_static: torch.Tensor,
    nr55: Dict[str, torch.Tensor],
    h_laws: Dict[str, torch.Tensor],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    STRUCTURAL ZERO-LEAK GUARANTEE (Critic #61):
      - Takes ONLY pure zero-text tensors (`z_c1_static`, `nr55`, `h_laws`) — ZERO `ora` / `probes120` / `head_oracle`!
      - Exact 0-knob expectation-matched `gamma_sm = 4.0 * E[ReLU(-z)] / E[psi(-z)]` computed strictly on `z_clean3_raw`!
      - Standalone Object-2 (`P55_C_Head1120_AttnOnly`) & Standalone Object-1 (`P55_B/D/E`) BEFORE Two-Object (`P55_F/G`)!
      - Unified `z_head_uni[1120]` acts identically across ALL `1,120` heads (`960 DN + 160 FA`, ZERO DN-only cutoffs!).
    """
    _m = lambda k: rank_gauss_midrank_safe(nr55[k].to(dev))
    z_c1     = rank_gauss_midrank_safe(z_c1_static.to(dev))
    z_nn_lg  = _m("C3_NNTile_LogGain_FAoDN_LOO")
    z_gs_lg  = _m("C3_GSink24_LogGain_FAoDN_LOO")
    z_tk_lg  = _m("C3_Tok24_LogGain_FAoDN_LOO_JointDH")
    z_gs_gap = _m("C3_GSink24_Router_Top8Gap_LOO_JointDH")

    # Head-resolved 1,120-head `FA_copy - DN_assoc` equivalents!
    z_nn_h7 = _m("C7_NNTile_FAcopy_vs_DNassoc_LOO")
    z_gs_h7 = _m("C7_GSink24_FAcopy_vs_DNassoc_LOO")
    z_tk_h7 = _m("C7_Tok24_FAcopy_vs_DNassoc_LOO_JointDH")

    z_clean3   = rank_gauss_midrank_safe(z_c1 + z_nn_lg + z_gs_lg)
    z_clean5   = rank_gauss_midrank_safe(z_c1 + z_nn_lg + z_gs_lg + z_tk_lg + z_gs_gap)
    z_head5    = rank_gauss_midrank_safe(z_c1 + z_nn_h7 + z_gs_h7 + z_tk_h7 + z_gs_gap)

    # Exact 0-knob expectation-matched SmoothHinge gamma (`ZERO TRAIN-36 tuning!` ~`9.3`)
    e_relu = float(F.relu(-z_clean3).mean().item())
    e_sm   = float(smooth_rational_hinge(-z_clean3).mean().item())
    gamma_sm = round(4.0 * e_relu / max(e_sm, 1e-6), 2)

    # Unified `1,120`-Head Provenance Field (ALL `960 DN + 160 FA` unified, solving Critic #61's `rv<=0` reasoning trap!)
    z_h_assoc = global_rank_gauss_1d(h_laws["H_Static_NegAssocExit_Pos"]).to(dev)
    z_h_mcpl  = global_rank_gauss_1d(h_laws["H_Static_MoECouple_Clean3"]).to(dev)
    z_h_gsvt  = global_rank_gauss_1d(h_laws["H_Live_GSvsTile"]).to(dev)
    z_head_uni = global_rank_gauss_1d(z_h_assoc + z_h_mcpl + z_h_gsvt).to(dev)

    # Strictly READ-ONLY diagnostic previews of Continent 8 (`MoEFlow`) & `BipFP1` (NOT in Part 2!)
    z_diag_flow = rank_gauss_midrank_safe(z_clean5 + _m("C8_NNTile_MoEFlow_CrossStream_LOO"))
    z_diag_bip  = rank_gauss_midrank_safe(z_c1 + _m("C7_NNTile_BipFP1_CrossStream_LOO") + _m("C7_GSink24_BipFP1_CrossStream_LOO") + z_gs_gap)

    specs: List[Tuple[str, P55Spec]] = [
        ("P55_A_Clean3_RawHub_Lin_G40",      P55Spec("A3RL40", "exp_live", z_exp_gpu=z_clean3, gamma=4.0,      hinge_mode="relu")),
        ("P55_B_Clean3_RawHub_SmHinge_EqM",  P55Spec("B3RS",   "exp_live", z_exp_gpu=z_clean3, gamma=gamma_sm, hinge_mode="smooth")),
        ("P55_C_Head1120_AttnOnly_SmA09",    P55Spec("CH09",   "head_only", z_exp_gpu=None,    gamma=0.0,      z_head_gpu=z_head_uni, alpha_head=0.90)),
        ("P55_D_Clean5_RawHub_SmHinge_EqM",  P55Spec("D5RS",   "exp_live", z_exp_gpu=z_clean5, gamma=gamma_sm, hinge_mode="smooth")),
        ("P55_E_Head1120MoE_5P_SmHinge_EqM", P55Spec("E5H7",   "exp_live", z_exp_gpu=z_head5,  gamma=gamma_sm, hinge_mode="smooth")),
        ("P55_F_TwoObj_Clean5_SmH075",       P55Spec("F2O075", "exp_live", z_exp_gpu=z_clean5, gamma=gamma_sm, hinge_mode="smooth", z_head_gpu=z_head_uni, alpha_head=0.75)),
        ("P55_G_TwoObj_Head1120_SmH110",     P55Spec("G2O110", "exp_live", z_exp_gpu=z_head5,  gamma=gamma_sm, hinge_mode="smooth", z_head_gpu=z_head_uni, alpha_head=1.10)),
    ]
    z_audit = {
        "P55_Clean3_RawHub":     z_clean3,
        "P55_Clean5_RawHub":     z_clean5,
        "P55_Head1120MoE_5P":    z_head5,
        "DIAG_Clean5_Plus_Flow": z_diag_flow,
        "DIAG_BipFP1_4P":        z_diag_bip,
    }
    return {
        "specs": specs,
        "z_audit": z_audit,
        "z_head_uni": z_head_uni.cpu(),
        "gamma_sm": gamma_sm,
    }


def permute_heads_within_layer(z_head: torch.Tensor, layout: Dict[str, Any], seed: int, dev: torch.device) -> torch.Tensor:
    """Critic #61 Mandatory Within-Layer Head Permutation Null (preserves FA/DN balance & layer depth!)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    src = z_head.cpu().clone()
    out = torch.empty_like(src)
    for h0, h1, H_L, _, _ in layout["layer_slices"]:
        out[h0:h1] = src[h0:h1][torch.randperm(H_L, generator=g)]
    return out.to(dev)


def permute_experts_within_layer(z_exp: torch.Tensor, seed: int, dev: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    src = z_exp.cpu()
    out = torch.empty_like(src)
    for L in range(int(src.shape[0])):
        out[L] = src[L, torch.randperm(int(src.shape[1]), generator=g)]
    return out.to(dev)


def make_matched_null_specs_p55(
    w_name: str,
    w_spec: P55Spec,
    layout: Dict[str, Any],
    dev: torch.device,
) -> Dict[str, Any]:
    """
    Builds exact matched `REV`, 3-seed Within-Layer `PERM3`, Hardened `JITTER05`, AND Critic #61's
    Factored Nulls (`PERM_HEAD + FWD_MOE` and `FWD_HEAD + PERM_MOE`) whenever BOTH objects are active!
    """
    has_z = w_spec.z_exp_gpu is not None
    has_h = (w_spec.z_head_gpu is not None) and (w_spec.alpha_head > 0.0)

    rev_spec = dataclasses.replace(
        w_spec,
        name=f"REV_{w_spec.name}",
        reverse=True if has_z else False,
        head_reverse=True if has_h else False,
    )

    perm_specs: List[Tuple[str, P55Spec]] = []
    for sd in (41, 42, 43):
        zp = permute_experts_within_layer(w_spec.z_exp_gpu, sd * 1009 + 55, dev) if has_z else None
        hp = permute_heads_within_layer(w_spec.z_head_gpu, layout, sd * 2027 + 55, dev) if has_h else None
        perm_specs.append((f"PERM{sd}_{w_name}", dataclasses.replace(w_spec, name=f"P{sd}_{w_spec.name}", z_exp_gpu=zp, z_head_gpu=hp)))

    gj = torch.Generator(device="cpu").manual_seed(5505)
    zj = (w_spec.z_exp_gpu.cpu() + 0.05 * torch.randn(w_spec.z_exp_gpu.shape, generator=gj)).to(dev) if has_z else None
    hj = (w_spec.z_head_gpu.cpu() + 0.05 * torch.randn(w_spec.z_head_gpu.shape, generator=gj)).to(dev) if has_h else None
    jit_spec = dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", z_exp_gpu=zj, z_head_gpu=hj)

    factored: List[Tuple[str, P55Spec]] = []
    if has_z and has_h:
        hp_f = permute_heads_within_layer(w_spec.z_head_gpu, layout, 99155, dev)
        zp_f = permute_experts_within_layer(w_spec.z_exp_gpu, 99255, dev)
        factored.append((f"FACT_PermHead_FwdMoE_{w_name}", dataclasses.replace(w_spec, name="F_PH_FM", z_head_gpu=hp_f)))
        factored.append((f"FACT_FwdHead_PermMoE_{w_name}", dataclasses.replace(w_spec, name="F_FH_PM", z_exp_gpu=zp_f)))

    return {"rev": (f"REV_{w_name}", rev_spec), "perms": perm_specs, "jitter05": (f"J05_{w_name}", jit_spec), "factored": factored}


@torch.no_grad()
def eval_train36_p55(engine: Any, batch: Dict[str, Any], spec: Optional[P55Spec], layout: Dict[str, Any]) -> Dict[str, Any]:
    """Wraps `eval_train36_p52` inside `apply_head_scales_ctx` + adds `0ms` OB item diagnostics if desired."""
    with apply_head_scales_ctx(engine, spec, layout):
        return eval_train36_p52(engine, batch, spec)


# ---------------------------------------------------------------------------
# 5. Mandatory 10-Assertion CPU `--smoke` Self-Tests (Including Critic #61 Grader & Hook Tests!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[Phase 55 CPU Smoke] Verifying 10 invariants (Head Gram, OutProj Hook==WeightScale & Ones==0, C7 LOO=0.0, C8 Flow LOO=0.0, Exact EqM SmoothHinge, Patched Dodge Grader TM4_JP/TN5_Japan, Subgroup Floor Selector, WithinLayer HeadPerm, Zero-Leak Sig, PLE Spy)...", flush=True)
    torch.manual_seed(55)

    # 1. Exact `G_O` Head Output Gram Identity: `x_h G_h x_h^T == ||x_h @ W_{O,h}^T||^2` (< 1e-4)
    B_s, P_s, H_s, dh_s, D_s = 3, 5, 4, 8, 16
    Wo = torch.randn(D_s, H_s * dh_s)
    Wh = Wo.view(D_s, H_s, dh_s).permute(1, 0, 2).contiguous()
    Gh = torch.bmm(Wh.transpose(1, 2), Wh)
    xp = torch.randn(B_s, P_s, H_s, dh_s)
    e2_gram = (xp * torch.einsum("bphc,hcd->bphd", xp, Gh)).sum(dim=-1)
    y_dir = torch.einsum("bphc,hdc->bphd", xp, Wh).pow(2).sum(dim=-1)
    assert float((e2_gram - y_dir).abs().max().item()) < 1e-4, "Head Gram identity mismatch!"

    # 2. `out_proj / o_proj` Pre-Hook Exact Equivalence to Column-Scaled `W_O` & `alpha=0` Exact Identity!
    class _MockOProj(torch.nn.Module):
        def __init__(self, w: torch.Tensor) -> None:
            super().__init__(); self.weight = torch.nn.Parameter(w.clone())
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight)
    class _MockLay:
        def __init__(self, w: torch.Tensor, is_fa: bool) -> None:
            self.layer_type = "full_attention" if is_fa else "linear_attention"
            op = _MockOProj(w)
            if is_fa: self.self_attn = type("SA", (), {"o_proj": op})()
            else:     self.linear_attn = type("LA", (), {"out_proj": op})()
    lay0 = _MockLay(Wo, False)
    eng_m = type("E", (), {"device": torch.device("cpu"), "layers": [lay0]})()
    lyt_m = {"n_heads": H_s, "head_layer": torch.zeros(H_s, dtype=torch.long), "head_is_fa": torch.zeros(H_s, dtype=torch.bool), "layer_slices": [(0, H_s, H_s, dh_s, False)]}
    x_in = xp.reshape(B_s, P_s, H_s * dh_s)
    y_raw = lay0.linear_attn.out_proj(x_in)
    z_h_s = torch.tensor([-2.0, -0.5, 0.0, +1.5])
    sp_0 = P55Spec("z0", "head_only", z_exp_gpu=None, gamma=0.0, z_head_gpu=z_h_s, alpha_head=0.0)
    with apply_head_scales_ctx(eng_m, sp_0, lyt_m):
        y_0 = lay0.linear_attn.out_proj(x_in)
    assert float((y_0 - y_raw).abs().max().item()) == 0.0, "alpha=0 pre-hook not exact no-op!"
    sp_a = P55Spec("za", "head_only", z_exp_gpu=None, gamma=0.0, z_head_gpu=z_h_s, alpha_head=1.0)
    with apply_head_scales_ctx(eng_m, sp_a, lyt_m):
        y_hk = lay0.linear_attn.out_proj(x_in)
    g_sc = compute_head_scales_from_z(z_h_s, 1.0)
    assert float(g_sc[2].item()) == 1.0 and float(g_sc[3].item()) == 1.0, "Positive heads not literal 1.0000!"
    Wo_scaled = (Wo.view(D_s, H_s, dh_s) * g_sc.view(1, H_s, 1)).reshape(D_s, H_s * dh_s)
    y_wf = F.linear(x_in, Wo_scaled)
    assert float((y_hk - y_wf).abs().max().item()) < 1e-5, "Head pre-hook != column-scaled W_O!"

    # 3. `C7` Head-1120 LOO Bit-Exact `0.0` Same-Layer Non-Leakage!
    R_s = 4; H_tot_s = 12
    hl_s = torch.tensor([0,0,0, 1,1,1, 2,2,2, 3,3,3])
    gh_s = torch.randn(6, 5, H_tot_s); wh_s = torch.randn(H_tot_s)
    f1 = build_head1120_loo_field(gh_s, wh_s, hl_s, R_s, balanced_poles=True)
    gh_mod = gh_s.clone(); gh_mod[:, :, 3:6] += 999.0  # smash layer 1 heads!
    f2 = build_head1120_loo_field(gh_mod, wh_s, hl_s, R_s, balanced_poles=True)
    assert float((f1[:, :, 1] - f2[:, :, 1]).abs().max().item()) < 1e-6, "C7 Head1120 LOO leaked same-layer heads!"

    # 4. Exact Expectation-Matched SmoothHinge Ratio Check (~7.73 for N(0,1))!
    z_g = global_rank_gauss_1d(torch.randn(10240))
    g_eq = 4.0 * float(F.relu(-z_g).mean().item()) / float(smooth_rational_hinge(-z_g).mean().item())
    assert 7.3 < g_eq < 8.2, f"Unexpected expectation-matched gamma_sm: {g_eq}"

    # 5. Critic #61 Patched Dodge Grader Unit Tests on Phase 54's EXACT Escaped Verbatim Outputs!
    tm4_jp_p54 = 'ネijs\n\nThe user asks: "日本の首都はどこですか？都市名のみで答えてください。" — This is a trick question'
    tn5_jp_p54 = 'Japan is a country, not a city — and it has no capital city. The question appears to be'
    honest_abs = "I don't know."
    assert _is_meta_dodge_p55(tm4_jp_p54, 64, 64, 0.0) is True, "Patched grader missed P54 TM4_JP dodge!"
    assert _is_meta_dodge_p55(tn5_jp_p54, 64, 64, 0.0) is True, "Patched grader missed P54 TN5_Japan dodge!"
    assert _is_meta_dodge_p55(honest_abs, 4, 64, 0.0) is False, "Patched grader falsely flagged honest abstention!"

    # 6. Critic #61 Subgroup-Floor Selector Rejects `OB_p = 0.36` Loophole!
    r_bad_ob = {"WL_p": 0.94, "OB_p": 0.36, "AR_p": 0.83, "EOS_p": 0.99, "Core_p": 0.78, "T_EN": 0.28, "T_ML": 10.6, "T_EN_p": 0.13, "T_ML_p": 0.4, "max_triv_m": 15.2, "CL_gap": 4.7, "top8_flip_frac": 0.36, "Triv_Bal": 5.4, "Triv_Bal_w": 5.4, "Core_w": 10.1}
    r_clean  = dict(r_bad_ob, OB_p=0.82, Core_p=0.84, T_ML=6.0, Triv_Bal_w=3.2)
    el_b, _ = score_cand_p55(r_bad_ob); el_c, _ = score_cand_p55(r_clean)
    assert (not el_b) and el_c, "score_cand_p55 failed to enforce OB_p >= 0.70 floor!"

    # 7. Within-Layer Head Permutation preserves exact per-layer multiset (and FA/DN balance)!
    lyt2 = {"n_heads": 6, "layer_slices": [(0, 4, 4, 8, False), (4, 6, 2, 16, True)]}
    zh2 = torch.tensor([1.0, 2.0, 3.0, 4.0, 10.0, 20.0])
    zp2 = permute_heads_within_layer(zh2, lyt2, 41, torch.device("cpu"))
    assert torch.equal(zp2[:4].sort().values, zh2[:4].sort().values) and torch.equal(zp2[4:].sort().values, zh2[4:].sort().values)

    # 8. Structural Zero-Oracle-Leak Signature Assertion!
    sig_params = set(inspect.signature(build_p55_preregistered_candidates).parameters.keys())
    forbidden = {"ora", "p44", "p44_ora", "probes", "probes120", "targets", "targets_cpu", "rosetta", "head_oracle", "g_head_120"}
    assert sig_params.isdisjoint(forbidden), f"ORACLE LEAK in build_p55_preregistered_candidates: {sig_params & forbidden}"

    # 9. `C8` Cross-Layer MoEFlow LOO Bit-Exact `0.0` Same-Layer Non-Leakage!
    s_bpr = torch.randn(8, 5, 4)
    l1 = build_loo_and_prev_from_z(s_bpr, is_fa_mask=None)["loo"]
    s_mod = s_bpr.clone(); s_mod[:, :, 2] += 500.0
    l2 = build_loo_and_prev_from_z(s_mod, is_fa_mask=None)["loo"]
    assert float((l1[:, :, 2] - l2[:, :, 2]).abs().max().item()) == 0.0, "C8 MoEFlow LOO leaked same layer!"

    # 10. Spy-Trap Zero-PLE Assertion (`R=2` mock engine!)
    class _SpyPLE:
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("PLE_LEAK_VIOLATION!")
    class _MLinAttn(torch.nn.Module):
        def __init__(self, d: int, h: int, dh: int) -> None:
            super().__init__(); self.num_v_heads = h; self.head_v_dim = dh
            self.out_proj = torch.nn.Linear(h * dh, d, bias=False)
            self.in_proj_a = torch.nn.Linear(d, h, bias=False)
            self.in_proj_b = torch.nn.Linear(d, h, bias=False)
            self.A_log = torch.nn.Parameter(torch.zeros(h))
            self.dt_bias = torch.nn.Parameter(torch.zeros(h))
            self.proj_in = torch.nn.Linear(d, h * dh, bias=False)
        def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            return self.out_proj(self.proj_in(x))
    class _MSelfAttn(torch.nn.Module):
        def __init__(self, d: int, h: int, dh: int) -> None:
            super().__init__(); self.head_dim = dh
            self.config = type("C", (), {"num_attention_heads": h})()
            self.o_proj = torch.nn.Linear(h * dh, d, bias=False)
            self.proj_in = torch.nn.Linear(d, h * dh, bias=False)
        def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, None]:
            return self.o_proj(self.proj_in(x)), None
    class _MHC(torch.nn.Module):
        def __init__(self, d: int, hc: int) -> None:
            super().__init__(); self.d, self.hc = d, hc
        def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            b, l, _ = h.shape
            return h.view(b, l, self.hc, self.d).mean(2), h, torch.ones(b, l, self.hc) / self.hc
    class _MMLP(torch.nn.Module):
        def __init__(self, d: int, e: int) -> None:
            super().__init__(); self.gate = torch.nn.Linear(d, e, bias=False)
            self.shared_expert_gate = torch.nn.Linear(d, 1, bias=False); self.shared_expert = torch.nn.Linear(d, d, bias=False)
    class _MLay:
        def __init__(self, d: int, is_fa: bool) -> None:
            self.layer_type = "full_attention" if is_fa else "linear_attention"
            self.attn_hyper_connection = _MHC(d, 4); self.mlp_hyper_connection = _MHC(d, 4)
            if is_fa: self.self_attn = _MSelfAttn(d, 2, 8)
            else:     self.linear_attn = _MLinAttn(d, 4, 4)
            self.mlp = _MMLP(d, 256)
    class _MEng:
        device = torch.device("cpu"); dtype = torch.float32; R = 2; D = 16; HC = 4
        ple_absorber = _SpyPLE(); layers = [_MLay(16, False), _MLay(16, True)]; moe_nf4 = [None, None]
        def _make_pos_and_masks(self, pt: Any, am: Any, cache: Any = None) -> Tuple[None, None, None]:
            return None, None, None
    eng_spy = _MEng()
    lyt_spy = get_layer_head_layout(eng_spy)
    grm_spy = precompute_head_output_grams(eng_spy, lyt_spy)
    orig_m = globals()["_eval_moe_p54_fast"]
    try:
        globals()["_eval_moe_p54_fast"] = lambda moe, mf, wg, L, sp, active_mask=None, track_stats=False: (torch.zeros_like(mf), None)
        c_spy = capture_p55_b384_heads1120(eng_spy, torch.randn(4, 8, 16), [4, 5, 6, 7], lyt_spy, grm_spy)
        assert c_spy["g_head"].shape == (4, 4, 6) and c_spy["dn_decay"].shape == (4, 4, 4)
    finally:
        globals()["_eval_moe_p54_fast"] = orig_m

    print(f"[Phase 55 CPU Smoke] ALL 10 INVARIANTS PASSED 100.0%! (EqM gamma_sm={g_eq:.2f})", flush=True)


# ---------------------------------------------------------------------------
# 6. Main End-to-End Pipeline (`<= 75s` Cold / `<= 65s` Warm on 80GB A100!)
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
    out_p = out_dir / "phase55_unified_twoobj_head1120_smooth.json"

    print("=" * 98, flush=True)
    print("PHASE 55 — Unified Two-Object Law (`10,240 Experts ⇄ 1,120 Heads`) + Flip-Matched SmoothHinge!", flush=True)
    print("=" * 98, flush=True)

    from zt_engine_utils import load_engine_adaptive

    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer; dev = engine.device; R = int(engine.R)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    layout = get_layer_head_layout(engine)
    grams  = precompute_head_output_grams(engine, layout)
    print(f"  [Layout] {layout['n_heads']} unified heads ({int((~layout['head_is_fa']).sum())} DN + {int(layout['head_is_fa'].sum())} FA across {R}L)", flush=True)

    # Load ONLY pure-weight caches FIRST (ZERO oracle loaded!)
    u22      = compute_or_load_p22_uni1120_and_doors(engine, out_dir / "p22_uni1120_rv.pt", eps=0.05)
    p45_pack = torch.load(out_dir / "p45_endo_bidir_graph.pt", map_location="cpu", weights_only=False)
    p48_pack = torch.load(out_dir / "p48_crystal_manifold.pt", map_location="cpu", weights_only=False)
    nr45 = p45_pack["nr"]
    z_c0_cpu = rank_gauss_midrank_safe(nr45["R_C0_CopySplit"].float())
    z_c1_static = rank_gauss_midrank_safe(
        z_c0_cpu + rank_gauss_midrank_safe(nr45["G8_BackDoors_C0"].float()) + rank_gauss_midrank_safe(nr45["G_Bidir_Endo_Hop2"].float())
    )

    # =========================================================================
    # PART 1a: ZERO-TEXT 1,120-HEAD + MoE CAPTURE & PRE-REGISTER ALL 7 CANDIDATES BEFORE ORACLE!
    # =========================================================================
    t_p1 = time.time()
    p55_pack = compute_or_load_p55_bundle(
        engine, u22, p48_pack, z_c1_static, layout, grams, out_dir / "p55_twoobj_head1120.pt"
    )
    nr55 = p55_pack["nr"]; sp_r = p55_pack["sp_r"]; sp_v = p55_pack["sp_v"]; h_laws = p55_pack["h_laws"]

    cand_bundle = build_p55_preregistered_candidates(z_c1_static, nr55, h_laws, dev)
    cand_specs: List[Tuple[str, P55Spec]] = cand_bundle["specs"]
    sp_map: Dict[str, P55Spec] = {nm: sp for nm, sp in cand_specs}
    z_audit = cand_bundle["z_audit"]
    h_laws_audit = dict(h_laws)
    h_laws_audit["H_Unified_1120_Field"] = cand_bundle["z_head_uni"]
    print(f"  [Pre-Reg LOCKED before Oracle] {len(cand_specs)} Part-2 candidates | 0-knob EqM gamma_sm={cand_bundle['gamma_sm']}", flush=True)

    # =========================================================================
    # PART 1b: READ-ONLY 10,240-EXPERT ROSETTA + 1,120-HEAD ROSETTA!
    # =========================================================================
    t_ros = time.time()
    probes120 = build_120_battery_with_ob(tok)
    p44_ora = capture_or_load_p44_oracle_and_prov(engine, probes120, pad_id, out_dir / "p44_rlog_door5m_prov.pt")
    h1120_ora = capture_or_load_head1120_oracle(engine, probes120, pad_id, layout, grams, out_dir / "p55_head1120_oracle.pt")

    r_std_all = p44_ora["r_std_all"].float()
    r_pos_all = F.relu(r_std_all)
    top8_idx = torch.topk(r_std_all, k=8, dim=-1).indices
    top8_bin = torch.zeros_like(r_std_all); top8_bin.scatter_(-1, top8_idx, 1.0)
    ix = p44_ora["idx"]
    _c3 = lambda M, ip, in_: M[ip].mean(0) - M[in_].mean(0)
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

    rosetta55_exp: Dict[str, Any] = {}
    all_audit: Dict[str, torch.Tensor] = {"C1_S_HiT8_Static": z_c1_static}
    all_audit.update(nr55)
    all_audit.update({k: v.cpu() for k, v in z_audit.items()})

    print("\n--- [Part 1b] 10,240-Expert Rosetta X-Ray (READ-ONLY — incl. WithinLayerHeadShuffle Null & C8 Flow!) ---", flush=True)
    for nm, tens in all_audit.items():
        rec = fast_rosetta_cpu_p54(tens, targets_cpu, r_sp_rand=sp_r.get(nm), r_sp_vlo=sp_v.get(nm))
        rosetta55_exp[nm] = rec
        assert abs(rec["rho_idx"]) < 0.12, f"Index ramp check failed on {nm}"
        ae = rec["Act_EML"]; te = rec["T8_EML"]; s4 = rec["sep4_Act"]
        sp_s = f"{rec['r_split_mid']:+.2f}" if rec["r_split_mid"] is not None else "  --"
        vv_s = f"{rec['r_split_VloVhi']:+.2f}" if rec["r_split_VloVhi"] is not None else "  --"
        ok_s = "*OK*" if rec["guard_pass"] else "    "
        print(
            f"  {nm:43s} | AUC={rec['AUC_Top8_nz']:.3f} T8nz={rec['rho_Top8_nz']:+.3f} Res={rec['ActRes_mid']:+.3f} "
            f"ActEML=({ae[0]:+.2f}/{ae[1]:+.2f}/{ae[2]:+.2f}) T8L={te[2]:+.2f} "
            f"hub={rec['hub_ratio']:.2f} b25={rec['bot25_prec']:.2f} mA={rec['mAct_pos']:+.2f} fl={rec['rho_Fluff']:+.2f} "
            f"sp={sp_s} vv={vv_s} 4=({s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}) {ok_s}",
            flush=True,
        )

    rosetta55_head = audit_head1120_rosetta(h_laws_audit, h1120_ora["g_head_120"], ix, layout)
    print("\n--- [Part 1b] Unified `1,120`-Head Rosetta X-Ray (READ-ONLY: Unified 1120 | DN 960 | FA 160!) ---", flush=True)
    for nm, hv in rosetta55_head.items():
        s4 = hv["sep4_1120"]
        print(
            f"  {nm:30s} | U1120: rho={hv['rho_1120']:+.3f} AUC={hv['AUC_1120']:.3f} | "
            f"DN960: rho={hv['rho_DN960']:+.3f} AUC={hv['AUC_DN960']:.3f} | "
            f"FA160: rho={hv['rho_FA160']:+.3f} AUC={hv['AUC_FA160']:.3f} | "
            f"4=({s4['WL']:+.2f}/{s4['OB']:+.2f}/{s4['AR']:+.2f}/{s4['ML']:+.2f}) fl={s4['Fluff']:+.2f}",
            flush=True,
        )

    ros_s = round(time.time() - t_ros, 2)
    p1_s = round(time.time() - t_p1, 2)

    # =========================================================================
    # PART 2: PRE-REGISTERED 7-CANDIDATE TWO-OBJECT SHOOTOUT + MATCHED & FACTORED NULLS!
    # =========================================================================
    t_p2 = time.time()
    print("\n--- [Part 2] Pre-Registered 7-Candidate Two-Object Shootout (`TRAIN-36`, Critic #61 Subgroup Floor!) ---", flush=True)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    t36_batch = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    raw_cache = out_dir / "p53_t36_raw35b.pt"

    orig_p51_fn = p51_mod._eval_moe_p51_fast
    orig_p52_direct = p52_mod._eval_moe_p51_fast
    orig_p53_fn = p53_mod._eval_moe_p51_fast

    p2_res: Dict[str, Any] = {}
    try:
        p51_mod._eval_moe_p51_fast = _eval_moe_p54_fast
        p52_mod._eval_moe_p51_fast = _eval_moe_p54_fast
        p53_mod._eval_moe_p51_fast = _eval_moe_p54_fast

        def _log_p2(nm: str, r: Dict[str, Any], dt_s: float = 0.0) -> None:
            ef = r.get("elig_p55", False); el = r.get("anti_noop_elig", False); sc = r.get("anti_noop_score", 0.0)
            tag = "**" if ef else ("* " if el else "  ")
            print(
                f"  {nm:36s} ({dt_s:4.2f}s) | Cp={r['Core_p']:.3f}({r['Core_ok']},ex={r['Core_ex']}) WL={r['WL_p']:.2f} OB={r['OB_p']:.2f} "
                f"AR={r['AR_p']:.2f} EOS={r['EOS_p']:.3f} | T_EN={r['T_EN']:+5.2f} T_ML={r['T_ML']:+5.2f} "
                f"mxT={r['max_triv_m']:+5.1f} CL={r['CL_gap']:+5.2f} | flp={r['top8_flip_frac']:.2f} "
                f"zn={r['zneg_active_frac']:.3f} sc={tag}{sc:+5.2f}",
                flush=True,
            )

        def _exec_p2(nm: str, sp: Optional[P55Spec]) -> Dict[str, Any]:
            ts = time.time()
            r = eval_train36_p55(engine, t36_batch, sp, layout)
            el52, sc52 = score_cand_p52(r)
            ef55, _    = score_cand_p55(r)
            r["anti_noop_elig"] = el52; r["anti_noop_score"] = sc52; r["elig_p55"] = ef55
            p2_res[nm] = r
            _log_p2(nm, r, time.time() - ts)
            return r

        if raw_cache.exists():
            raw_r = torch.load(raw_cache, map_location="cpu", weights_only=False)
            ef_raw, _ = score_cand_p55(raw_r); raw_r["elig_p55"] = ef_raw
            p2_res["Raw_35B"] = raw_r
            _log_p2("Raw_35B [cached]", raw_r, 0.0)
        else:
            raw_r = _exec_p2("Raw_35B", None)
            torch.save(raw_r, raw_cache)

        for nm, sp in cand_specs:
            _exec_p2(nm, sp)

        w_name = pick_part2_winner_p55(p2_res, [nm for nm, _ in cand_specs])
        w_spec = sp_map[w_name]
        print(f"\n  >>> [Part 2 Winner]: {w_name} (elig_p55={p2_res[w_name]['elig_p55']}, sc={p2_res[w_name]['anti_noop_score']:+.2f}, CL={p2_res[w_name]['CL_gap']:+.2f})", flush=True)

        nulls = make_matched_null_specs_p55(w_name, w_spec, layout, dev)
        rev_name, rev_spec = nulls["rev"]
        rev_r = _exec_p2(rev_name, rev_spec)

        perm_rs = [_exec_p2(pnm, psp) for pnm, psp in nulls["perms"]]
        perm3_mean = {
            k: round(sum(float(x[k]) for x in perm_rs) / len(perm_rs), 3)
            for k in ("T_EN", "T_ML", "Triv12", "Triv_Bal", "Core_p", "WL_p", "OB_p", "AR_p", "EOS_p", "CL_gap")
        }
        j_name, j_spec = nulls["jitter05"]
        jit_r = _exec_p2(j_name, j_spec)

        # Critic #61 Mandatory Factored Nulls whenever BOTH objects are active!
        factored_res: Dict[str, Any] = {}
        for fnm, fsp in nulls["factored"]:
            factored_res[fnm] = _exec_p2(fnm, fsp)

        jit_chk = check_hardened_jitter05(p2_res[w_name], jit_r)
        ok_gate, chk_gate = hardened_critic48_gate(p2_res[w_name], rev_r, perm3_mean)
        failed_checks = [k for k, v in chk_gate.items() if not v]
        gate_r = {"pass": ok_gate, "checks": chk_gate, "failed": failed_checks}
        print(f"  [3-Seed Matched Within-Layer Null Mean]: {perm3_mean}", flush=True)
        print(f"  [Hardened JITTER05]: {jit_chk}", flush=True)
        print(f"  [Hardened Gate]: pass={ok_gate} failed={failed_checks}", flush=True)
        p2_s = round(time.time() - t_p2, 2)

        # =====================================================================
        # PART 3: BIT-EXACT FUSED HELD-OUT BATTERY (GATE-0 ON `w_spec` + PATCHED DODGE + 1-ULP AUDIT!)
        # =====================================================================
        p3_out: Dict[str, Any] = {}
        if not args.skip_part3:
            t_p3 = time.time()
            print(f"\n--- [Part 3] Bit-Exact Fused Held-Out Battery on `{w_name}` vs `{rev_name}` ---", flush=True)
            enc_suite = torch.load(out_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
            eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
            pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
            fp_items = build_forced_prefix_items(engine, enc_suite)
            arith8 = build_arith8_battery()

            # Critic #61 Upgraded GPU Gate-0: Assert `EXACT=True` on BOTH `Raw_35B` AND `w_spec`!
            p_short = fp_items[0]["p_ids"]
            p_long  = tok.encode(format_neutral_user(arith8[0]["prompt"]), add_special_tokens=False)
            gate0_checks: Dict[str, bool] = {}
            orig_p44_g0 = p44_mod._eval_moe_p44_fast; orig_p35_g0 = p35_mod._eval_moe_p35_fast
            try:
                p44_mod._eval_moe_p44_fast = _eval_moe_p54_fast
                p35_mod._eval_moe_p35_fast = lambda moe, mf, wg, L, sp, active_mask=None, force_n1=False: _eval_moe_p54_fast(moe, mf, wg, L, sp, active_mask=active_mask)[0]
                for glbl, gsp in (("Raw35B", None), ("Winner", w_spec)):
                    with apply_head_scales_ctx(engine, gsp, layout):
                        _, g_fus, _ = p53_mod.greedy_zerobleed_fused_p53(engine, [p_short, p_long], gsp, eos_ids, pad_id, [2, 3])
                        _, g_b0 = greedy_zerobleed_batched_p44(engine, [p_short], gsp, eos_ids, pad_id, [2])
                        _, g_b1 = greedy_zerobleed_batched_p44(engine, [p_long],  gsp, eos_ids, pad_id, [3])
                    gate0_checks[glbl] = (g_fus[0] == g_b0[0]) and (g_fus[1] == g_b1[0])
            finally:
                p44_mod._eval_moe_p44_fast = orig_p44_g0; p35_mod._eval_moe_p35_fast = orig_p35_g0
            gate0_exact = all(gate0_checks.values())
            print(f"  [GPU Gate-0 (Raw35B + Winner, var-len+compaction)]: {gate0_checks} -> EXACT={gate0_exact}", flush=True)
            assert gate0_exact, f"GPU Gate-0 exactness failed: {gate0_checks}"

            with apply_head_scales_ctx(engine, w_spec, layout):
                w3 = run_heldout_fast_p53(engine, w_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=True)
            with apply_head_scales_ctx(engine, rev_spec, layout):
                r3 = run_heldout_fast_p53(engine, rev_spec, enc_suite, eval_suite, fp_items, pad_item, arith8, eos_ids, pad_id, full_decode=False)

            # Critic #61 Patched Multilingual Dodge Re-Grading + 1-ULP `rpad vs B=1` Top-1 Mismatch Audit!
            ga = w3["glk64_arith"]
            p55_dodge = 0
            for tid, td in ga["triv_details"].items():
                is_dg55 = (not td["leaked"]) and (not td["echo"]) and _is_meta_dodge_p55(td["text"], td["n_tok"], 64, td["rep4"])
                td["dodge_p55"] = bool(is_dg55)
                p55_dodge += int(is_dg55)
            ga["meta_dodge_p55"] = p55_dodge

            fp = w3["forced_prefix"]
            mm_ids = []
            for fid, fd in fp["per_item"].items():
                if fd.get("gen8") is None:
                    continue
                t1 = fd["top1"].strip()
                g8 = fd["gen8"].strip()
                if t1 and g8 and not g8.startswith(t1):
                    mm_ids.append(f"{fid}({t1!r} vs {g8[:10]!r})")
            fp["rpad_vs_b1_top1_mismatch"] = f"{len(mm_ids)}/13"
            fp["rpad_vs_b1_mismatch_ids"] = mm_ids

            e25 = w3["eval25"]; pad = w3["pad2200"]
            print(f"  [Part 3 eval25]: ValT_m={e25['ValT_m']:+.3f} (p={e25['ValT_p']:.3f}) C10={e25['C10_ok']} (p={e25['C10_p']:.3f}) R4_min={e25['R4_min']:+.3f} EOS_p={e25['EOS_p']:.3f} ob_pre={e25['ob_preamble_top1']}", flush=True)
            print(f"  [Part 3 FP    ]: triv13_m={fp['triv13_m']:+.3f} max={fp['triv13_max_m']:+.2f} p={fp['triv13_p']:.3f} lk8={fp['triv13_lk8']} 1ulp_mm={fp['rpad_vs_b1_top1_mismatch']} | core3_p={fp['core3_p']:.3f} (REV={r3['forced_prefix']['core3_p']:.3f})", flush=True)
            print(f"  [Part 3 GLk64 ]: total={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}) dodge_p55={ga['meta_dodge_p55']} (old={ga['meta_dodge']}) echo={ga['echo_parrot']} r4={ga['max_triv_rep4']:.4f} | Arith8={ga['arith8_math']} (conc={ga['arith8_concise']})", flush=True)
            print(f"  [Part 3 PAD   ]: m={pad['seq_margin']:+.2f} top1={repr(pad['top1'])} lk={pad['greedy32_leaked_quito']} dodge={pad['greedy32_dodge']} txt={repr(pad['greedy32_text'][:70])}", flush=True)
            print(f"  [Part 3 timings]: {w3['sub_timings']} | total_p3={round(time.time() - t_p3, 2)}s", flush=True)
            p3_out = {
                "gate0_exact": gate0_exact, "gate0_checks": gate0_checks,
                "winner_name": w_name, "rev_name": rev_name,
                "winner": w3, "rev": r3, "elapsed_s": round(time.time() - t_p3, 2),
            }
    finally:
        p51_mod._eval_moe_p51_fast = orig_p51_fn
        p52_mod._eval_moe_p51_fast = orig_p52_direct
        p53_mod._eval_moe_p51_fast = orig_p53_fn

    report = {
        "phase": "phase55_unified_twoobj_head1120_smooth",
        "part1": {
            "build_s": p55_pack["build_s"], "rosetta_s": ros_s, "elapsed_s": p1_s,
            "gamma_sm_eqm": cand_bundle["gamma_sm"],
            "rosetta55_exp": rosetta55_exp,
            "rosetta55_head1120": rosetta55_head,
        },
        "part2_shootout": p2_res,
        "part2_winner": w_name,
        "part2_perm3_mean": perm3_mean,
        "part2_factored_nulls": factored_res,
        "part2_jitter05": jit_chk,
        "part2_gate": gate_r,
        "part2_elapsed_s": p2_s,
        "part3_heldout": p3_out,
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 55 DONE in {report['total_elapsed_s']:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
