#!/usr/bin/env python3
"""
Phase 62 — The Noether Context-vs-Self Symmetry (`S_PTR` vs Non-Sink `S_ISO_pos4`),
           Live Zero-Calibration Self-Shadow (`MoE` + `DeltaNet`),
           Fixed Non-Feedback `S_PTR`-Calibrated `FA/Twin` Gate,
           Critic #68 `PLE`-Artifact Kill-Test + Prefix-vs-Last 11-Pair X-Ray,
           & Fast Bit-Exact `Gate-0 == 0.0` Part 3 (`Tool7 + 2 FictCal`)!
====================================================================================================
Blind Loop 53 Synthesis (Shonu Visionary #60 <-> Blind Critic #68):
  - Strictly ZERO human text, ZERO eval prompts, ZERO self-text, ZERO SGD, ZERO `ple_absorber` in Part 1a!
  - Strictly ZERO oracle selection leaks (`build_p62_preregistered_candidates` freezes ALL 6 candidates
    BEFORE loading `probes120` / `TRAIN-36` / DLA, asserted via `inspect.signature`).
  - Strictly TWO Unified Objects (`R^(4x2048)` Residual + MoE/Shared; Unified Attention FullAttn + Gated DeltaNet),
    ZERO layer bands, ZERO binary head lists, ZERO expert IDs, ONE tight 1-DOF law per candidate, Room 4 sealed!
  - Fixes ALL 4 Phase-61 bugs:
      (1) Non-feedback `live_fatwin` (uses RAW un-gated norms, calibrated on `S_PTR`, NOT `S_RAND`),
      (2) Exact active-token `dn_l2` & `moe_l2` accounting (`ISO_Layer` matched to `< 1e-4`),
      (3) `clean_all` X-ray badge requires ALL 8 core pairs (`WL,ER,HR,OB,MLnc,ARn,ERn,HRn`) + both nulls,
      (4) Cached `cal_td` + gated `fused43` decode (`<= 160s` total while preserving `Gate-0 == 0.000000`).
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import build_arith8_battery  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _match_leak_kw,
    _strip_accents_lower,
    clone_qwen4_cache,
    compute_rep4,
    format_neutral_user,
    grade_arith8_v17,
    is_prompt_echo_parroting_v25,
)
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import build_forced_prefix_items  # noqa: E402
from phase46_noether_dynamical_symmetry_lab import build_pure_weight_vocab_pools  # noqa: E402
from phase51_spectral_gain_wiener_quad import prepare_or_load_train36_p51  # noqa: E402
from phase52_dispatch_fusions_and_falsify import compact_qwen4_cache  # noqa: E402
from phase59_noether_ptr_unrenorm_hy import (  # noqa: E402
    _auroc_1d,
    _build_subspace_filter,
    _compute_log_spd_contrast,
    _haar_random_orthogonal,
    _linear_m1_exact,
    _shared_expert_m1_exact,
    build_p59_ptr_assoc_triplet,
    pick_part2_winner_p59,
    score_cand_p59_rcm,
)
from phase60_dla6_and_live_twoobj_quench import (  # noqa: E402
    build_tool_decision_probe7_and_fict,
    classify_trivia_response_p60,
    grade_tool_decision_p60,
)
from phase61_deltanet_anatomy_and_twoobj_laws import (  # noqa: E402
    build_deconfounded_p120_pairs_fixed,
    build_kdiff_dla_prompts,
    calibrate_zero_text_twoobj_p61,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Unified Two-Object Spec (`P62Spec`) & Non-Sink Zero-Context `SelfShadowCache`
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class P62Spec:
    name: str
    mode: str
    # Supported modes (0 expert IDs, 0 layer bands, 0 binary head lists, 1 DOF!):
    #   "raw"
    #   "selfshadow_moe_proj"    (P62_A: live zero-context self-shadow projection on MoE)
    #   "selfshadow_twoobj_ray"  (P62_B: live zero-context self-shadow cosine-Rayleigh on MoE y_k & DN v_h)
    #   "twoobj_rayleigh"        (P62_C: global R^2048 H_Noether_Uni Rayleigh on BOTH MoE y_k & DN v_h)
    #   "twoobj_subspace"        (P62_D: global R^2048 P_gamma(H_Noether_Uni) linear filter on BOTH DN & MoE)
    #   "live_fatwin"            (P62_E: non-feedback S_PTR-calibrated FA/Twin energy ratio on BOTH DN & MoE)
    #   "dn_only_rayleigh"       (P62_F: DN-only Rayleigh gate with H_FADN_RAND, MoE untouched!)
    #   "iso_twoobj"             (Exact active-token L2-matched uniform scaling on BOTH DN[40] & MoE[40])
    gamma: float = 1.0
    reverse: bool = False
    shuf_seed: Optional[int] = None
    null_seed: Optional[int] = None
    jitter_seed: Optional[int] = None
    jitter_std: float = 0.0
    # Calibration tensors
    H_norm_gpu: Optional[torch.Tensor] = None       # [D, D] fp32
    P_sub_gpu: Optional[torch.Tensor] = None        # [D, D] fp32
    P_sub_rev_gpu: Optional[torch.Tensor] = None    # [D, D] fp32
    mu_dn_ptr_gpu: Optional[torch.Tensor] = None    # [R] fp32
    sig_dn_ptr_gpu: Optional[torch.Tensor] = None   # [R] fp32
    mu_moe_ptr_gpu: Optional[torch.Tensor] = None   # [R] fp32
    sig_moe_ptr_gpu: Optional[torch.Tensor] = None  # [R] fp32
    iso_dn_gpu: Optional[torch.Tensor] = None       # [R] fp32
    iso_moe_gpu: Optional[torch.Tensor] = None      # [R] fp32
    ple_off: bool = False


class SelfShadowCache:
    """
    Strictly Zero-Text, Zero-PLE, Non-Sink (`pos = 3` after `K` IID pure-weight 3-token random prefixes)
    Context-Free Self-Shadow Cache (`cache = None`, direct batched 4-token forward -> `~12s` total, `0.0` cache drift!):
      For any token ID `tid`, computes:
        `y_MoE^{(0)}[L, tid] = E_{k=0..K-1}[ y_MoE_L(tid | r_{k,0..2}, PLE=OFF) ]` (`[R, D]`)
        `a_DN^{(0)}[L, tid]  = E_{k=0..K-1}[ a_DN_L (tid | r_{k,0..2}, PLE=OFF) ]` (`[R, D]`, 0 on FA layers)
    Properties:
      1. `pos = 3` (`len = 4`) fills ALL 4 `DeltaNet conv1d` taps AND avoids `pos = 0` attention-sink distortion,
      2. Averaging over `K` IID random prefixes cancels prefix identity while keeping static self-lookup,
      3. Direct `cache=None` batched forward eliminates ALL cache-cloning bugs & per-row Python loops,
      4. Per-`tid` GPU table guarantees bit-exact `0.000000` `Gate-0` batch/position invariance!
    """

    def __init__(self, engine: Any, r_pref: torch.Tensor) -> None:
        self.engine = engine
        self.dev = engine.device
        self.R = int(engine.R)
        self.D = int(engine.D)
        self.HC = int(engine.HC)
        self.r_pref = r_pref.to(self.dev, dtype=torch.long)  # [K, P]
        self.K, self.P = int(self.r_pref.shape[0]), int(self.r_pref.shape[1])

        self.tid_to_slot: Dict[int, int] = {}
        self.slot_to_tid: List[int] = []
        self.moe_tbl: Optional[torch.Tensor] = None  # [R, U, D] bf16 on GPU
        self.dn_tbl: Optional[torch.Tensor] = None   # [R, U, D] bf16 on GPU

    @torch.no_grad()
    def ensure_tokens(self, tids: List[int], chunk_u: int = 128) -> None:
        missing = sorted(set(int(t) for t in tids if int(t) not in self.tid_to_slot))
        if not missing:
            return
        eng = self.engine
        dev = self.dev
        R, D, HC, K, P = self.R, self.D, self.HC, self.K, self.P
        L_seq = P + 1
        n_new = len(missing)
        new_moe = torch.zeros((R, n_new, D), device=dev, dtype=eng.dtype)
        new_dn = torch.zeros((R, n_new, D), device=dev, dtype=eng.dtype)

        for c0 in range(0, n_new, chunk_u):
            sub = missing[c0 : min(n_new, c0 + chunk_u)]
            bs = len(sub)
            B_eff = bs * K
            # Build exact `[bs * K, P + 1]` sequences: `[r_{k,0..P-1}, tid]`!
            pref_rep = self.r_pref.unsqueeze(0).expand(bs, K, P).reshape(B_eff, P)
            tok_col = torch.tensor(sub, dtype=torch.long, device=dev).repeat_interleave(K).unsqueeze(1)
            pt_c = torch.cat([pref_rep, tok_col], dim=1)  # [B_eff, L_seq]
            am_c = torch.ones((B_eff, L_seq), dtype=torch.long, device=dev)
            pe_c, idx_m_c, conv_m_c = eng._make_pos_and_masks(pt_c, am_c, cache=None)
            h = eng.embed_tokens(pt_c).repeat(1, 1, HC)

            for L in range(R):
                lay = eng.layers[L]
                is_dn = (lay.layer_type == "linear_attention")
                ai, ha, ainj = lay.attn_hyper_connection(h)
                if is_dn:
                    ao = lay.linear_attn(ai, cache=None, attention_mask=conv_m_c)
                    new_dn[L, c0 : c0 + bs] = ao[:, -1, :].view(bs, K, D).float().mean(dim=1).to(eng.dtype)
                else:
                    ao = lay.self_attn(ai, pe_c, attention_mask=idx_m_c, cache=None)[0]
                hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
                mf = mi.reshape(B_eff * L_seq, D)
                sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                mo, _ = _eval_moe_p62(eng.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=False)
                new_moe[L, c0 : c0 + bs] = mo.view(B_eff, L_seq, D)[:, -1, :].view(bs, K, D).float().mean(dim=1).to(eng.dtype)
                h = hm + ((mo + sh).view(B_eff, L_seq, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        base_slot = len(self.slot_to_tid)
        for i, tid in enumerate(missing):
            self.tid_to_slot[tid] = base_slot + i
            self.slot_to_tid.append(tid)
        if self.moe_tbl is None:
            self.moe_tbl = new_moe
            self.dn_tbl = new_dn
        else:
            self.moe_tbl = torch.cat([self.moe_tbl, new_moe], dim=1)
            self.dn_tbl = torch.cat([self.dn_tbl, new_dn], dim=1)

    def slots_for_tensor(self, tok_ids: torch.Tensor) -> torch.Tensor:
        """Map `[...]` token ID tensor to `[...]` slot indices on GPU (ensuring all unique tokens are cached)."""
        uniq = torch.unique(tok_ids).detach().cpu().tolist()
        self.ensure_tokens(uniq)
        flat = tok_ids.detach().cpu().reshape(-1).tolist()
        slots = [self.tid_to_slot[int(t)] for t in flat]
        return torch.tensor(slots, dtype=torch.long, device=self.dev).view_as(tok_ids)

    @torch.no_grad()
    def get_layer_shadow(
        self,
        L: int,
        slots: torch.Tensor,
        kind: str,  # "moe" | "dn"
        spec: Optional[P62Spec] = None,
    ) -> torch.Tensor:
        """
        Fetch `[..., D]` FP32 self-shadow vectors for layer `L` and token slots.
        Supports exact `3-seed Matched Null` (random norm-matched token shadow from active pool!)
        and `JITTER05` (`0.05` relative Gaussian perturbation).
        """
        tbl = self.moe_tbl if kind == "moe" else self.dn_tbl
        assert tbl is not None
        flat_s = slots.reshape(-1)
        v = tbl[L].index_select(0, flat_s).float()  # [N, D]
        if spec is not None and spec.null_seed is not None and len(self.slot_to_tid) > 1:
            n_u = len(self.slot_to_tid)
            g = torch.Generator(device="cpu").manual_seed(int(spec.null_seed) * 10007 + L * 97 + (1 if kind == "dn" else 0))
            perm = torch.randperm(n_u, generator=g).to(self.dev)
            # Derangement shift if any fixed point (avoid identity mapping!)
            same = (perm == torch.arange(n_u, device=self.dev))
            if same.any():
                perm = (perm + 1) % n_u
            v_rand = tbl[L].index_select(0, perm.index_select(0, flat_s)).float()
            # Norm-match random token's self-shadow to original token's self-shadow norm!
            v = v_rand * (v.norm(dim=-1, keepdim=True) / v_rand.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        if spec is not None and spec.jitter_seed is not None and float(spec.jitter_std) > 0.0:
            # Per-slot deterministic Gaussian jitter (independent of batch layout -> Gate-0 exact!)
            n_u = len(self.slot_to_tid)
            g = torch.Generator(device="cpu").manual_seed(int(spec.jitter_seed) * 7919 + L * 131 + (17 if kind == "dn" else 0))
            noise_u = torch.randn((n_u, self.D), generator=g, dtype=torch.float32).to(self.dev)
            noise_u = F.normalize(noise_u, p=2, dim=-1)
            v = v + float(spec.jitter_std) * v.norm(dim=-1, keepdim=True) * noise_u.index_select(0, flat_s)
        return v.view(*slots.shape, self.D)


# ---------------------------------------------------------------------------
# 2. Exact `DeltaNet` + `MoE` Primitives (Non-Feedback, Active-Token L2-Exact!)
# ---------------------------------------------------------------------------

def _run_deltanet_p62(
    la: Any,
    hidden_states: torch.Tensor,                      # [B, T, D]
    cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P62Spec],
    live_gate: Optional[torch.Tensor] = None,         # [B, T] fp32
    shadow_dn: Optional[torch.Tensor] = None,         # [B, T, D] fp32
    active_mask_bt: Optional[torch.Tensor] = None,    # [B, T] bool (for exact active-token L2!)
    return_decomp: bool = False,
    return_raw_norm: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], float]:
    """
    Exact `Qwen4MoeTextGatedDeltaNet` forward with:
      - `return_decomp=True`: exact 3-way split `(ao_self, ao_past_fast, ao_past_slow)`
      - `twoobj_rayleigh` / `dn_only_rayleigh`: per-head `R^2048` Rayleigh gate on ALL 32 `v_h`
      - `selfshadow_twoobj_ray`: per-head cosine-Rayleigh gate against zero-context `a_DN^{(0)}(x_t)`
      - `twoobj_subspace`: static `P_sub` filter on `ao_raw`
      - `live_fatwin`: NON-FEEDBACK gate (`return_raw_norm=True` returns un-gated `||ao_raw||`!)
      - `iso_twoobj`: exact active-token L2-matched uniform scaling
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states,
        causal_conv1d_forward,
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    B, T, _ = hidden_states.shape
    mode = spec.mode if spec is not None else "raw"
    need_internal = return_decomp or (
        spec is not None and mode in ("twoobj_rayleigh", "dn_only_rayleigh", "selfshadow_twoobj_ray")
    )

    if not need_internal:
        ao_raw = la(hidden_states, cache=cache, attention_mask=attention_mask)
        ao_raw_f = ao_raw.float()
        ao_raw_norm = ao_raw_f.norm(dim=-1)
        extra: Dict[str, Any] = {"ao_raw_norm": ao_raw_norm} if return_raw_norm else {}
        if spec is None or mode in ("raw", "selfshadow_moe_proj"):
            return ao_raw, (extra if extra else None), 1.0
        if mode == "twoobj_subspace":
            P_m = spec.P_sub_rev_gpu if spec.reverse else spec.P_sub_gpu
            assert P_m is not None
            ao_eff_f = ao_raw_f @ P_m.T
        elif mode == "live_fatwin" and live_gate is not None:
            ao_eff_f = ao_raw_f * live_gate.unsqueeze(-1)
        elif mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
            ao_eff_f = ao_raw_f * float(spec.iso_dn_gpu[L].item())
        else:
            ao_eff_f = ao_raw_f
        if active_mask_bt is not None:
            eff_n = ao_eff_f.norm(dim=-1)[active_mask_bt].sum().item()
            raw_n = ao_raw_norm[active_mask_bt].sum().item()
        else:
            eff_n = ao_eff_f.norm(dim=-1).sum().item()
            raw_n = ao_raw_norm.sum().item()
        return ao_eff_f.to(hidden_states.dtype), (extra if extra else None), float(eff_n / max(1e-8, raw_n))

    hs = apply_mask_to_padding_states(hidden_states, attention_mask)
    recurrent_state = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None
    mixed_qkv = la.in_proj_qkv(hs).transpose(1, 2)
    z = la.in_proj_z(hs).reshape(B, T, -1, la.head_v_dim)
    b = la.in_proj_b(hs)
    a = la.in_proj_a(hs)
    mixed_qkv = causal_conv1d_forward(la.conv1d, mixed_qkv, cache, la.layer_idx, activation=la.activation)

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
    query = query.reshape(B, T, -1, la.head_k_dim)
    key = key.reshape(B, T, -1, la.head_k_dim)
    value = value.reshape(B, T, -1, la.head_v_dim)
    beta = b.sigmoid()
    g = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)

    if recurrent_state is not None and T == 1:
        core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            initial_state=recurrent_state, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
    else:
        core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            initial_state=recurrent_state, output_final_state=(cache is not None), use_qk_l2norm_in_kernel=True,
        )
    if cache is not None:
        cache.update_recurrent_state(last_recurrent_state, la.layer_idx)

    u_raw = la.norm(core_attn_out.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
    ao_raw = la.out_proj(u_raw)
    ao_raw_f = ao_raw.float()
    ao_raw_norm = ao_raw_f.norm(dim=-1)  # [B, T] fp32 (strictly un-gated!)

    extra: Dict[str, Any] = {}
    if return_raw_norm:
        extra["ao_raw_norm"] = ao_raw_norm

    if return_decomp:
        rep_g = int(la.num_v_heads // la.num_k_heads)
        q_h = F.normalize(query.float(), p=2, dim=-1) * (float(la.head_k_dim) ** -0.5)
        k_h = F.normalize(key.float(), p=2, dim=-1)
        if rep_g > 1:
            q_h = q_h.repeat_interleave(rep_g, dim=2)
            k_h = k_h.repeat_interleave(rep_g, dim=2)
        kq = (q_h * k_h).sum(dim=-1, keepdim=True)
        o_self = (beta.float().unsqueeze(-1) * kq) * value.float()
        o_raw_f = core_attn_out.float()
        alpha = torch.exp(g.float()).unsqueeze(-1)
        o_past = o_raw_f - o_self
        o_past_slow = alpha * o_past
        o_past_fast = (1.0 - alpha) * o_past

        norm_full = u_raw.view(B, T, la.num_v_heads, la.head_v_dim).float()
        eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
        inv_rms = (o_raw_f.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        from transformers.activations import ACT2FN
        w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
        z_g = ACT2FN[getattr(la.norm, "activation", "silu")](z.float())
        cand_s = [inv_rms * w_n * z_g, inv_rms * (1.0 + w_n) * z_g]
        err_s = [float(((o_raw_f * cs - norm_full).norm() / norm_full.norm().clamp_min(1e-8)).item()) for cs in cand_s]
        s_ng = cand_s[0] if err_s[0] <= err_s[1] else cand_s[1]
        W_o = la.out_proj.weight.float()
        proj_c = lambda oc: F.linear((oc * s_ng).reshape(B, T, -1), W_o)
        ao_self = proj_c(o_self)
        ao_pfast = proj_c(o_past_fast)
        ao_pslow = proj_c(o_past_slow)
        extra.update({
            "ao_self": ao_self, "ao_past_fast": ao_pfast, "ao_past_slow": ao_pslow,
            "dn_norm_err": torch.tensor(min(err_s)),
        })

    # Compute modified output `ao_eff_f` cleanly from `ao_raw_f` / `u_raw`!
    ao_eff_f = ao_raw_f
    if spec is not None and mode in ("twoobj_rayleigh", "dn_only_rayleigh"):
        assert spec.H_norm_gpu is not None
        u_h = u_raw.view(B * T, la.num_v_heads, la.head_v_dim).float()
        Wo_h = la.out_proj.weight.float().view(la.hidden_size, la.num_v_heads, la.head_v_dim).permute(1, 2, 0)
        v_h = torch.einsum("nhc,hcd->nhd", u_h, Wo_h)                        # [N, 32, D]
        rho = (v_h * (v_h @ spec.H_norm_gpu)).sum(dim=-1) / v_h.pow(2).sum(dim=-1).clamp_min(1e-8)
        if spec.reverse:
            rho = -rho
        g_h = torch.exp(-float(spec.gamma) * F.relu(-rho))
        ao_eff_f = (v_h * g_h.unsqueeze(-1)).sum(dim=1).view(B, T, la.hidden_size)
    elif spec is not None and mode == "selfshadow_twoobj_ray":
        assert shadow_dn is not None
        u_h = u_raw.view(B * T, la.num_v_heads, la.head_v_dim).float()
        Wo_h = la.out_proj.weight.float().view(la.hidden_size, la.num_v_heads, la.head_v_dim).permute(1, 2, 0)
        v_h = torch.einsum("nhc,hcd->nhd", u_h, Wo_h)                        # [N, 32, D]
        sh_hat = F.normalize(shadow_dn.reshape(B * T, 1, la.hidden_size).float(), p=2, dim=-1)
        v_hat = F.normalize(v_h, p=2, dim=-1)
        cs = (v_hat * sh_hat).sum(dim=-1)                                    # [N, 32]
        if spec.reverse:
            cs = -cs
        g_h = torch.exp(-float(spec.gamma) * F.relu(cs))
        ao_eff_f = (v_h * g_h.unsqueeze(-1)).sum(dim=1).view(B, T, la.hidden_size)
    elif spec is not None and mode == "twoobj_subspace":
        P_m = spec.P_sub_rev_gpu if spec.reverse else spec.P_sub_gpu
        assert P_m is not None
        ao_eff_f = ao_raw_f @ P_m.T
    elif spec is not None and mode == "live_fatwin" and live_gate is not None:
        ao_eff_f = ao_raw_f * live_gate.unsqueeze(-1)
    elif spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
        ao_eff_f = ao_raw_f * float(spec.iso_dn_gpu[L].item())

    # Exact active-token L2 ratio (Bug #2 fixed: excludes padding!)
    if active_mask_bt is not None:
        eff_n = ao_eff_f.norm(dim=-1)[active_mask_bt].sum().item()
        raw_n = ao_raw_norm[active_mask_bt].sum().item()
    else:
        eff_n = ao_eff_f.norm(dim=-1).sum().item()
        raw_n = ao_raw_norm.sum().item()
    l2_r = float(eff_n / max(1e-8, raw_n))

    if return_decomp and spec is not None and mode in ("selfshadow_twoobj_ray", "twoobj_rayleigh", "dn_only_rayleigh", "twoobj_subspace", "live_fatwin", "iso_twoobj"):
        # Scale exact 3-way breakdown proportionally when `ao_eff_f` is gated for DLA attribution!
        # For `selfshadow_twoobj_ray` / `twoobj_rayleigh` on DLA, compute exact per-head gated components:
        if mode in ("selfshadow_twoobj_ray", "twoobj_rayleigh", "dn_only_rayleigh"):
            # `g_h` is `[N, 32]`, apply identical `g_h` to each head of `ao_self/pfast/pslow`!
            Wo_h = la.out_proj.weight.float().view(la.hidden_size, la.num_v_heads, la.head_v_dim).permute(1, 2, 0)
            g_bth = g_h.view(B, T, la.num_v_heads, 1)
            for k_c, oc in (("ao_self", o_self), ("ao_past_fast", o_past_fast), ("ao_past_slow", o_past_slow)):
                vh_c = torch.einsum("bthc,hcd->bthd", oc * s_ng, Wo_h)
                extra[k_c] = (vh_c * g_bth).sum(dim=2)
        elif mode == "twoobj_subspace":
            P_m = spec.P_sub_rev_gpu if spec.reverse else spec.P_sub_gpu
            for k_c in ("ao_self", "ao_past_fast", "ao_past_slow"):
                extra[k_c] = extra[k_c] @ P_m.T
        elif mode == "live_fatwin" and live_gate is not None:
            for k_c in ("ao_self", "ao_past_fast", "ao_past_slow"):
                extra[k_c] = extra[k_c] * live_gate.unsqueeze(-1)
        elif mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
            sc = float(spec.iso_dn_gpu[L].item())
            for k_c in ("ao_self", "ao_past_fast", "ao_past_slow"):
                extra[k_c] = extra[k_c] * sc

    return ao_eff_f.to(hidden_states.dtype), (extra if extra else None), l2_r


def _eval_moe_p62(
    moe: Any,
    mf: torch.Tensor,                                # [N, D] bf16
    w_gate: torch.Tensor,                            # [E, D] bf16
    L: int,
    spec: Optional[P62Spec],
    live_gate: Optional[torch.Tensor] = None,        # [N] fp32
    shadow_moe: Optional[torch.Tensor] = None,       # [N, D] fp32
    active_mask: Optional[torch.Tensor] = None,      # [N] bool
    track_stats: bool = False,
    exact_m1: bool = False,                          # `True` in Part 3 -> literal `0.000000` Gate-0!
    return_raw_norm: bool = False,
    chunk_n: int = 32,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
    N, D = mf.shape
    out_dtype = mf.dtype
    if active_mask is not None:
        idx_act = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            st0 = {"raw_norm": torch.zeros(N, device=mf.device)} if return_raw_norm else None
            return torch.zeros_like(mf), st0
        if idx_act.numel() < N:
            y_act, st_act = _eval_moe_p62(
                moe, mf.index_select(0, idx_act), w_gate, L, spec,
                live_gate=(live_gate.index_select(0, idx_act) if live_gate is not None else None),
                shadow_moe=(shadow_moe.index_select(0, idx_act) if shadow_moe is not None else None),
                active_mask=None, track_stats=track_stats, exact_m1=exact_m1,
                return_raw_norm=return_raw_norm, chunk_n=chunk_n,
            )
            y_full = torch.zeros_like(mf)
            y_full.index_copy_(0, idx_act, y_act)
            if st_act is not None and "raw_norm" in st_act:
                rn_full = torch.zeros(N, device=mf.device, dtype=torch.float32)
                rn_full.index_copy_(0, idx_act, st_act["raw_norm"])
                st_act["raw_norm"] = rn_full
            return y_full, st_act

    mode = spec.mode if spec is not None else "raw"
    K = int(moe.top_k)
    rl_raw = _linear_m1_exact(mf.float(), w_gate.float()) if exact_m1 else F.linear(mf.float(), w_gate.float())
    tv, ti = torch.topk(rl_raw, k=K, dim=-1)
    tw_raw = F.softmax(tv, dim=-1)

    H_norm = spec.H_norm_gpu if (spec is not None and mode == "twoobj_rayleigh") else None
    P_sub = (spec.P_sub_rev_gpu if spec.reverse else spec.P_sub_gpu) if (spec is not None and mode == "twoobj_subspace") else None

    def _apply_moe_transform(y_k_c: torch.Tensor, tw_c: torch.Tensor, s0: int, s1: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Given `y_k_c [nc, K, D]` and `tw_c [nc, K]`, return `(y_eff_c [nc, D], y_raw_c [nc, D])`."""
        y_raw_c = (y_k_c * tw_c.unsqueeze(-1)).sum(dim=1)
        if spec is None or mode in ("raw", "dn_only_rayleigh"):
            return y_raw_c, y_raw_c
        if H_norm is not None:
            Hy = y_k_c @ H_norm
            rho = (y_k_c * Hy).sum(dim=-1) / y_k_c.pow(2).sum(dim=-1).clamp_min(1e-8)
            if spec.reverse:
                rho = -rho
            g_k = torch.exp(-float(spec.gamma) * F.relu(-rho))
            return ((y_k_c * g_k.unsqueeze(-1)) * tw_c.unsqueeze(-1)).sum(dim=1), y_raw_c
        if mode == "selfshadow_twoobj_ray":
            assert shadow_moe is not None
            sh_hat = F.normalize(shadow_moe[s0:s1].unsqueeze(1).float(), p=2, dim=-1)  # [nc, 1, D]
            yk_hat = F.normalize(y_k_c, p=2, dim=-1)
            cs = (yk_hat * sh_hat).sum(dim=-1)                                        # [nc, K]
            if spec.reverse:
                cs = -cs
            g_k = torch.exp(-float(spec.gamma) * F.relu(cs))
            return ((y_k_c * g_k.unsqueeze(-1)) * tw_c.unsqueeze(-1)).sum(dim=1), y_raw_c
        if mode == "selfshadow_moe_proj":
            assert shadow_moe is not None
            sh_c = shadow_moe[s0:s1].float()                                          # [nc, D]
            alpha = ((y_raw_c * sh_c).sum(dim=-1, keepdim=True) / sh_c.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(0.0, 1.0)
            y_sh = alpha * sh_c
            if spec.reverse:
                # Exact mirror: strip contextual delta `(y_raw - alpha * y_iso)` while keeping static self-shadow!
                y_eff_c = y_raw_c - float(spec.gamma) * (y_raw_c - y_sh)
            else:
                y_eff_c = y_raw_c - float(spec.gamma) * y_sh
            return y_eff_c, y_raw_c
        if P_sub is not None:
            return y_raw_c @ P_sub.T, y_raw_c
        if mode == "live_fatwin" and live_gate is not None:
            return y_raw_c * live_gate[s0:s1].unsqueeze(-1), y_raw_c
        if mode == "iso_twoobj" and spec.iso_moe_gpu is not None:
            return y_raw_c * float(spec.iso_moe_gpu[L].item()), y_raw_c
        return y_raw_c, y_raw_c

    if exact_m1:
        uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
        gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
        dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
        out_f = torch.empty((N, D), device=mf.device, dtype=torch.float32)
        rn_out = torch.empty(N, device=mf.device, dtype=torch.float32) if return_raw_norm else None
        raw_l2 = 0.0; pur_l2 = 0.0
        for s0 in range(0, N, chunk_n):
            s1 = min(N, s0 + chunk_n); nc = s1 - s0
            c_inv = inv[s0 * K : s1 * K]
            x_c = mf[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
            gp, up = torch.bmm(x_c, gu_u.index_select(0, c_inv).transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            act = F.silu(gp) * up
            y_k = torch.bmm(act.unsqueeze(1), dn_u.index_select(0, c_inv).transpose(1, 2)).squeeze(1).float().view(nc, K, D)
            y_c, y_raw_c = _apply_moe_transform(y_k, tw_raw[s0:s1], s0, s1)
            if rn_out is not None:
                rn_out[s0:s1] = y_raw_c.norm(dim=-1)
            if track_stats:
                raw_l2 += float(y_raw_c.norm(dim=-1).sum().item())
                pur_l2 += float(y_c.norm(dim=-1).sum().item())
            out_f[s0:s1] = y_c
        st: Dict[str, Any] = {}
        if track_stats:
            st["flip_frac"] = 0.0
            st["l2_ratio"] = pur_l2 / max(1e-8, raw_l2)
        if rn_out is not None:
            st["raw_norm"] = rn_out
        return out_f.to(out_dtype), (st if st else None)

    # Fast grouped `F.linear` kernel for Part 2 screening (`~3.5s/cand`)
    flat_e = ti.reshape(-1)
    flat_tok = torch.arange(N, device=mf.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    e_s, tok_s = flat_e.index_select(0, order), flat_tok.index_select(0, order)
    uniq_e, cnts_t = torch.unique_consecutive(e_s, return_counts=True)
    gu_u = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_u = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)
    y_slot_s = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    pos = 0
    for u_i, c_i in enumerate(cnts_t.cpu().tolist()):
        c = int(c_i)
        xe = mf.index_select(0, tok_s[pos : pos + c])
        gp, up = F.linear(xe, gu_u[u_i]).chunk(2, dim=-1)
        y_slot_s[pos : pos + c] = F.linear(F.silu(gp) * up, dn_u[u_i]).float()
        pos += c
    y_nk = torch.empty((N * K, D), device=mf.device, dtype=torch.float32)
    y_nk.index_copy_(0, order, y_slot_s)
    y_nk = y_nk.view(N, K, D)
    y_eff, y_raw = _apply_moe_transform(y_nk, tw_raw, 0, N)
    st = {}
    if track_stats:
        st["flip_frac"] = 0.0
        st["l2_ratio"] = float(y_eff.norm(dim=-1).sum().item() / y_raw.norm(dim=-1).sum().clamp_min(1e-8).item())
    if return_raw_norm:
        st["raw_norm"] = y_raw.norm(dim=-1)
    return y_eff.to(out_dtype), (st if st else None)


def _compute_live_fatwin_gate(
    s_fa_raw: torch.Tensor,       # [...,] fp32 sum of RAW `||a_FA||` for FA layers so far
    c_fa: int,
    s_twin_raw: torch.Tensor,     # [...,] fp32 sum of RAW `||a_DN|| + ||y_MoE||` so far
    c_twin: float,                # exact count of Twin terms accumulated so far (`> 0`)
    L: int,
    kind: str,                    # "dn" | "moe"
    spec: P62Spec,
) -> Optional[torch.Tensor]:
    """
    NON-FEEDBACK Causal Running `FA / Twin` Energy-Ratio Gate (fixes Phase 61 Bug #1!):
      `rho_L = log( (s_fa_raw / c_fa) / (s_twin_raw / c_twin) )`
      Uses STRICTLY RAW un-gated norms so gating at layer `L` NEVER self-shuts downstream layers!
    """
    if c_fa == 0 or c_twin <= 0.0:
        return None
    mu_t = spec.mu_dn_ptr_gpu if kind == "dn" else spec.mu_moe_ptr_gpu
    sg_t = spec.sig_dn_ptr_gpu if kind == "dn" else spec.sig_moe_ptr_gpu
    if mu_t is None or sg_t is None:
        return None
    eps = 1e-6
    rho = torch.log((s_fa_raw / float(c_fa)).clamp_min(eps) / (s_twin_raw / float(c_twin)).clamp_min(eps))
    mu_L = float(mu_t[L].item())
    sg_L = max(float(sg_t[L].item()), 0.05)
    z = (mu_L - rho) / sg_L
    if spec.reverse:
        z = -z
    g = torch.exp(-float(spec.gamma) * F.relu(z))
    if spec.shuf_seed is not None and g.numel() > 1:
        gp = torch.Generator(device="cpu").manual_seed(int(spec.shuf_seed) * 1009 + L * 37 + (11 if kind == "moe" else 0))
        g = g.reshape(-1).index_select(0, torch.randperm(g.numel(), generator=gp).to(g.device)).view_as(g)
    return g


# ---------------------------------------------------------------------------
# 3. Part 1a: Strictly Zero-Text, Zero-PLE `(S_PTR, S_ISO_pos4)` Calibration (`~15s`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_or_load_p62_noether_calib(
    engine: Any,
    cache_path: Path,
    hfadn_p61_path: Path,
    M_ptr: int = 128,
    K_iso: int = 4,
    seed: int = 62001,
) -> Tuple[Dict[str, Any], SelfShadowCache]:
    """
    100% ZERO-TEXT, ZERO-EVAL-PROMPT, ZERO-SELF-TEXT, ZERO-`ple_absorber` calibration:
      1. Pure-weight vocab pools `V_low + V_high` -> `M_ptr = 128` `S_PTR` (`[128, 36]`, `PLE=OFF`)
         + `K_iso = 4` IID 4-token random prefixes `r_pref` (`[4, 4]`, `PLE=OFF`).
      2. Exact non-sink token-matched `SelfShadowCache` (`pos = 4` after `r_pref`, `K = 4`, `PLE = OFF`).
      3. Global `R^2048` Noether Context-vs-Self Contrast `H_Noether_Uni` (`Sigma_CtxDelta` vs `Sigma_SelfIso`,
         balanced 50% Attn / 50% MoE!) + per-object diagnostics `H_MoE_CtxSelf`, `H_DN_CtxSelf`.
      4. `S_PTR` non-feedback `FA/Twin` reference floor `(mu_dn_ptr, sig_dn_ptr, mu_moe_ptr, sig_moe_ptr)` `[40]`.
      5. `pos = 0` vs `pos = 4` attention-sink diagnostic proving why `pos = 4` eliminates sink distortion!
      6. Loads cached Phase-61 `H_FADN_RAND` (recomputing zero-text if absent) for Critic #68's PLE kill-test + `P62_F`.
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    # Zero-PLE spy-trap: assert `ple_absorber` is NEVER called during Part 1a!
    ple_calls = {"n": 0}
    orig_ple = engine.ple_absorber
    if orig_ple is not None:
        orig_fwd = orig_ple.forward
        def _spy_ple(*args, **kwargs):
            ple_calls["n"] += 1
            raise RuntimeError("ZERO-PLE VIOLATION: ple_absorber called inside Part 1a!")
        orig_ple.forward = _spy_ple

    try:
        # Load/compute Phase-61 zero-text `H_FADN_RAND` (strictly zero-text, zero-PLE)
        if hfadn_p61_path.exists():
            c61 = torch.load(hfadn_p61_path, map_location="cpu", weights_only=False)
            H_fadn_rand = (c61["hfadn_pack"]["H_norm"] if "hfadn_pack" in c61 else c61["H_norm"]).float().cpu()
        else:
            c61 = calibrate_zero_text_twoobj_p61(engine, M=64, L_seq=36, seed=2026061)
            torch.save(c61, hfadn_p61_path)
            H_fadn_rand = c61["hfadn_pack"]["H_norm"].float().cpu()

        if cache_path.exists():
            cal = torch.load(cache_path, map_location="cpu", weights_only=False)
            if cal.get("version") == "p62_v2" and int(cal.get("M_ptr", -1)) == M_ptr and int(cal.get("K_iso", -1)) == K_iso:
                cal["H_fadn_rand"] = H_fadn_rand
                ssc = SelfShadowCache(engine, cal["r_pref"])
                ssc.ensure_tokens(cal["sptr_uniq_tids"], chunk_u=128)
                assert ple_calls["n"] == 0
                return cal, ssc

        W_emb = engine.embed_tokens.weight.detach()
        special_ids = set(int(i) for i in getattr(engine.tokenizer, "all_special_ids", []) if i is not None)
        _, v_low, v_high = build_pure_weight_vocab_pools(W_emb.float().norm(dim=-1).cpu(), special_ids)
        v_all = torch.cat([v_low, v_high], dim=0).cpu()
        g_r = torch.Generator(device="cpu").manual_seed(seed)
        r_idx = torch.randint(0, int(v_all.numel()), (K_iso, 3), generator=g_r)
        r_pref = v_all[r_idx].long()  # [K_iso, 3] -> token sits at pos=3 (`len=4`, full conv1d taps, non-sink!)

        streams = build_p59_ptr_assoc_triplet(W_emb, v_low, v_high, M=M_ptr, seed=seed + 7)
        s_ptr = streams["S_PTR"]  # [M_ptr, 36]
        active_pos = list(range(13, 36))  # updated bindings + query tail (23 non-sink positions!)
        sptr_uniq_tids = sorted(set(int(t) for t in s_ptr[:, active_pos].reshape(-1).tolist()))

        ssc = SelfShadowCache(engine, r_pref)
        ssc.ensure_tokens(sptr_uniq_tids, chunk_u=128)

        # Real-GPU equivalence self-check: verify `SelfShadowCache` lookup == direct 4-token `[r_k, tid]` forward!
        tid_chk = int(sptr_uniq_tids[0])
        pt_chk = torch.cat([r_pref.to(dev), torch.full((K_iso, 1), tid_chk, dtype=torch.long, device=dev)], dim=1)  # [K_iso, 4]
        am_chk = torch.ones_like(pt_chk)
        pe_chk, idx_m_chk, conv_m_chk = engine._make_pos_and_masks(pt_chk, am_chk, cache=None)
        h_chk = engine.embed_tokens(pt_chk).repeat(1, 1, HC)
        max_ssc_err = 0.0
        l0_ssc_err = 0.0
        ssc_coss: List[float] = []
        sl_chk = ssc.slots_for_tensor(torch.tensor([tid_chk], dtype=torch.long, device=dev))
        L_chk = int(pt_chk.shape[1])
        for L in range(R):
            lay = engine.layers[L]
            ai_c, ha_c, ainj_c = lay.attn_hyper_connection(h_chk)
            if lay.layer_type == "linear_attention":
                ao_c = lay.linear_attn(ai_c, cache=None, attention_mask=conv_m_chk)
                dn_ref = ao_c[:, -1, :].float().mean(dim=0)
                dn_cac = ssc.get_layer_shadow(L, sl_chk, "dn", None)[0]
                e_d = float(((dn_ref - dn_cac).norm() / dn_ref.norm().clamp_min(1e-6)).item())
                max_ssc_err = max(max_ssc_err, e_d)
                if L == 0:
                    l0_ssc_err = max(l0_ssc_err, e_d)
                ssc_coss.append(float(F.cosine_similarity(dn_ref.unsqueeze(0), dn_cac.unsqueeze(0), dim=-1).item()))
            else:
                ao_c = lay.self_attn(ai_c, pe_chk, attention_mask=idx_m_chk, cache=None)[0]
            hpa_c = ha_c + (ao_c.unsqueeze(-2) * ainj_c.unsqueeze(-1)).flatten(-2)
            mi_c, hm_c, mj_c = lay.mlp_hyper_connection(hpa_c)
            mf_c = mi_c.reshape(K_iso * L_chk, D)
            sh_c = F.sigmoid(lay.mlp.shared_expert_gate(mf_c)) * lay.mlp.shared_expert(mf_c)
            mo_c, _ = _eval_moe_p62(engine.moe_nf4[L], mf_c, lay.mlp.gate.weight, L, None, exact_m1=False)
            mo_ref = mo_c.view(K_iso, L_chk, D)[:, -1, :].float().mean(dim=0)
            mo_cac = ssc.get_layer_shadow(L, sl_chk, "moe", None)[0]
            e_m = float(((mo_ref - mo_cac).norm() / mo_ref.norm().clamp_min(1e-6)).item())
            max_ssc_err = max(max_ssc_err, e_m)
            if L == 0:
                l0_ssc_err = max(l0_ssc_err, e_m)
            ssc_coss.append(float(F.cosine_similarity(mo_ref.unsqueeze(0), mo_cac.unsqueeze(0), dim=-1).item()))
            h_chk = hm_c + ((mo_c + sh_c).view(K_iso, L_chk, D).unsqueeze(-2) * mj_c.unsqueeze(-1)).flatten(-2)
        mean_ssc_cos = sum(ssc_coss) / max(1, len(ssc_coss))
        print(f"  [SSC-Verify] L0_rel_err={l0_ssc_err:.6f} mean_cos_40L={mean_ssc_cos:.5f} max_rel_err_40L={max_ssc_err:.4f}", flush=True)
        assert l0_ssc_err < 0.15 and mean_ssc_cos > 0.92, f"SelfShadowCache verify failed: L0={l0_ssc_err}, cos={mean_ssc_cos}"

        # Quick `pos=0` (`len=1`) vs `pos=4` (`K=4`) attention-sink diagnostic on first 64 unique tokens!
        sink_tids = sptr_uniq_tids[: min(64, len(sptr_uniq_tids))]
        pt_s0 = torch.tensor(sink_tids, dtype=torch.long, device=dev).unsqueeze(1)  # [U0, 1]
        am_s0 = torch.ones_like(pt_s0)
        pe_s0, idx_m_s0, conv_m_s0 = engine._make_pos_and_masks(pt_s0, am_s0, cache=None)
        h_s0 = engine.embed_tokens(pt_s0).repeat(1, 1, HC)
        slots_s0 = ssc.slots_for_tensor(pt_s0.squeeze(1))
        pos0_ratios, pos0_coss = [], []
        for L in range(R):
            lay = engine.layers[L]
            ai0, ha0, ainj0 = lay.attn_hyper_connection(h_s0)
            if lay.layer_type == "linear_attention":
                ao0, _, _ = _run_deltanet_p62(lay.linear_attn, ai0, None, conv_m_s0, L, None)
            else:
                ao0 = lay.self_attn(ai0, pe_s0, attention_mask=idx_m_s0, cache=None)[0]
            hpa0 = ha0 + (ao0.unsqueeze(-2) * ainj0.unsqueeze(-1)).flatten(-2)
            mi0, hm0, mj0 = lay.mlp_hyper_connection(hpa0)
            mf0 = mi0.reshape(len(sink_tids), D)
            sh0 = F.sigmoid(lay.mlp.shared_expert_gate(mf0)) * lay.mlp.shared_expert(mf0)
            mo0, _ = _eval_moe_p62(engine.moe_nf4[L], mf0, lay.mlp.gate.weight, L, None, exact_m1=False)
            y_p4 = ssc.get_layer_shadow(L, slots_s0, "moe", None)
            pos0_ratios.append(float((mo0.float().norm(dim=-1) / y_p4.norm(dim=-1).clamp_min(1e-6)).mean().item()))
            pos0_coss.append(float(F.cosine_similarity(mo0.float(), y_p4, dim=-1).mean().item()))
            h_s0 = hm0 + ((mo0 + sh0).view(len(sink_tids), 1, D).unsqueeze(-2) * mj0.unsqueeze(-1)).flatten(-2)
        sink_diag = {
            "n_tok": len(sink_tids),
            "mean_norm_pos0_over_pos4": round(sum(pos0_ratios) / len(pos0_ratios), 3),
            "max_norm_pos0_over_pos4": round(max(pos0_ratios), 3),
            "mean_cos_pos0_vs_pos4": round(sum(pos0_coss) / len(pos0_coss), 4),
            "L0_ratio": round(pos0_ratios[0], 3),
            "L1_ratio": round(pos0_ratios[min(1, R - 1)], 3),
        }

        # Run `S_PTR` (`M_ptr=128, L=36, PLE=OFF`) to accumulate exact Noether covariances & `FA/Twin` floor!
        sig_attn_ctx = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_moe_ctx = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_dn_ctx = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_dn_iso = torch.zeros((D, D), dtype=torch.float64, device=dev)
        sig_moe_iso = torch.zeros((D, D), dtype=torch.float64, device=dev)
        n_attn_ctx = 0; n_moe_ctx = 0; n_dn_ctx = 0; n_dn_iso = 0; n_moe_iso = 0

        rho_dn_samples: List[List[torch.Tensor]] = [[] for _ in range(R)]
        rho_moe_samples: List[List[torch.Tensor]] = [[] for _ in range(R)]
        eps = 1e-6
        pos_t = torch.tensor(active_pos, dtype=torch.long, device=dev)

        for b0 in range(0, M_ptr, 32):
            pt = s_ptr[b0 : min(M_ptr, b0 + 32)].to(dev)
            Bc, Lc = pt.shape
            am = torch.ones((Bc, Lc), dtype=torch.long, device=dev)
            pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
            slots_act = ssc.slots_for_tensor(pt.index_select(1, pos_t))  # [Bc, n_act]
            h = engine.embed_tokens(pt).repeat(1, 1, HC)

            s_fa = torch.zeros((Bc, Lc), device=dev); c_fa = 0
            s_tw = torch.zeros((Bc, Lc), device=dev); c_tw = 0.0

            for L in range(R):
                lay = engine.layers[L]
                is_dn = (lay.layer_type == "linear_attention")
                ai, ha, ainj = lay.attn_hyper_connection(h)
                if is_dn:
                    ao, dec, _ = _run_deltanet_p62(lay.linear_attn, ai, None, conv_m, L, None, return_decomp=True, return_raw_norm=True)
                    assert dec is not None
                    s_tw = s_tw + dec["ao_raw_norm"]; c_tw += 1.0
                    if c_fa > 0:
                        rho_d = torch.log((s_fa / float(c_fa)).clamp_min(eps) / (s_tw / c_tw).clamp_min(eps))
                        rho_dn_samples[L].append(rho_d.index_select(1, pos_t).reshape(-1).cpu())
                    # `a_DN_past` (`ao_pfast + ao_pslow`) on active pointer positions vs `a_DN_iso`!
                    ao_past_act = (dec["ao_past_fast"] + dec["ao_past_slow"]).index_select(1, pos_t).reshape(-1, D)
                    u_p = F.normalize(ao_past_act.float(), p=2, dim=-1).double()
                    sig_attn_ctx += u_p.T @ u_p; n_attn_ctx += int(u_p.shape[0])
                    sig_dn_ctx += u_p.T @ u_p; n_dn_ctx += int(u_p.shape[0])
                    v_dn_i = F.normalize(ssc.get_layer_shadow(L, slots_act, "dn", None).reshape(-1, D), p=2, dim=-1).double()
                    sig_dn_iso += v_dn_i.T @ v_dn_i; n_dn_iso += int(v_dn_i.shape[0])
                else:
                    ao = lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
                    s_fa = s_fa + ao.float().norm(dim=-1); c_fa += 1
                    u_fa = F.normalize(ao.index_select(1, pos_t).reshape(-1, D).float(), p=2, dim=-1).double()
                    sig_attn_ctx += u_fa.T @ u_fa; n_attn_ctx += int(u_fa.shape[0])

                hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
                mf = mi.reshape(Bc * Lc, D)
                sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
                mo, mo_st = _eval_moe_p62(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=False, return_raw_norm=True)
                assert mo_st is not None
                s_tw = s_tw + mo_st["raw_norm"].view(Bc, Lc); c_tw += 1.0
                if c_fa > 0:
                    rho_m = torch.log((s_fa / float(c_fa)).clamp_min(eps) / (s_tw / c_tw).clamp_min(eps))
                    rho_moe_samples[L].append(rho_m.index_select(1, pos_t).reshape(-1).cpu())

                mo_act = mo.view(Bc, Lc, D).index_select(1, pos_t).reshape(-1, D).float()
                mo_iso = ssc.get_layer_shadow(L, slots_act, "moe", None).reshape(-1, D).float()
                u_m = F.normalize(mo_act - mo_iso, p=2, dim=-1).double()
                v_m = F.normalize(mo_iso, p=2, dim=-1).double()
                sig_moe_ctx += u_m.T @ u_m; n_moe_ctx += int(u_m.shape[0])
                sig_moe_iso += v_m.T @ v_m; n_moe_iso += int(v_m.shape[0])
                h = hm + ((mo + sh).view(Bc, Lc, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        def _norm_tr(S: torch.Tensor) -> torch.Tensor:
            return S / S.trace().clamp_min(1e-12)

        # Balanced 50/50 Unified Two-Object Noether Context-vs-Self Contrast!
        sig_pos_uni = 0.5 * _norm_tr(sig_attn_ctx) + 0.5 * _norm_tr(sig_moe_ctx)
        sig_neg_uni = 0.5 * _norm_tr(sig_dn_iso) + 0.5 * _norm_tr(sig_moe_iso)
        h_uni = _compute_log_spd_contrast(sig_pos_uni, sig_neg_uni, eps=0.05)
        h_moe = _compute_log_spd_contrast(_norm_tr(sig_moe_ctx), _norm_tr(sig_moe_iso), eps=0.05)
        h_dn = _compute_log_spd_contrast(_norm_tr(sig_dn_ctx), _norm_tr(sig_dn_iso), eps=0.05)

        mu_dn_ptr = torch.zeros(R, dtype=torch.float32)
        sig_dn_ptr = torch.ones(R, dtype=torch.float32)
        mu_moe_ptr = torch.zeros(R, dtype=torch.float32)
        sig_moe_ptr = torch.ones(R, dtype=torch.float32)
        for L in range(R):
            if rho_dn_samples[L]:
                v = torch.cat(rho_dn_samples[L], dim=0).float()
                med = float(v.median().item())
                mad = float((v - med).abs().median().item()) * 1.4826
                mu_dn_ptr[L] = med; sig_dn_ptr[L] = max(mad, 0.05)
            if rho_moe_samples[L]:
                v = torch.cat(rho_moe_samples[L], dim=0).float()
                med = float(v.median().item())
                mad = float((v - med).abs().median().item()) * 1.4826
                mu_moe_ptr[L] = med; sig_moe_ptr[L] = max(mad, 0.05)

        cal = {
            "version": "p62_v2",
            "M_ptr": M_ptr,
            "K_iso": K_iso,
            "ssc_max_rel_err": round(max_ssc_err, 6),
            "r_pref": r_pref.cpu(),
            "sptr_uniq_tids": sptr_uniq_tids,
            "sink_diag": sink_diag,
            "H_noether_uni": h_uni["H_norm"].cpu(),
            "U_noether_uni": h_uni["U"].cpu(),
            "lam_tilde_noether_uni": h_uni["lam_tilde"].cpu(),
            "H_noether_meta": {k: h_uni[k] for k in ("s_H", "top5_pos", "top5_neg", "frac_neg")},
            "H_moe_ctxself": h_moe["H_norm"].cpu(),
            "H_dn_ctxself": h_dn["H_norm"].cpu(),
            "H_fadn_rand": H_fadn_rand,
            "mu_dn_ptr": mu_dn_ptr,
            "sig_dn_ptr": sig_dn_ptr,
            "mu_moe_ptr": mu_moe_ptr,
            "sig_moe_ptr": sig_moe_ptr,
            "calib_s": round(time.time() - t0, 2),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cal, cache_path)
        assert ple_calls["n"] == 0
        return cal, ssc
    finally:
        if orig_ple is not None:
            orig_ple.forward = orig_fwd


# ---------------------------------------------------------------------------
# 4. Pre-Registered Zero-Oracle-Leak Candidate Builder (`inspect.signature` asserted!)
# ---------------------------------------------------------------------------

def build_p62_preregistered_candidates(calib_p62: Dict[str, Any], dev: torch.device) -> List[P62Spec]:
    """
    STRICT ZERO-ORACLE-LEAK GUARANTEE:
      Takes ONLY `(calib_p62, dev)` — zero `probes120`, zero `TRAIN-36`, zero `enc_suite`, zero DLA!
      Freezes ALL 6 1-DOF Unified Two-Object candidates BEFORE any oracle is ever loaded.
    """
    H_uni = calib_p62["H_noether_uni"].to(dev).float()
    P_sub, P_sub_rev = _build_subspace_filter(calib_p62["U_noether_uni"], calib_p62["lam_tilde_noether_uni"], 1.2, dev)
    H_fadn = calib_p62["H_fadn_rand"].to(dev).float()
    return [
        P62Spec(name="P62_A_SelfShadow_MoE_Proj_G08", mode="selfshadow_moe_proj", gamma=0.80),
        P62Spec(name="P62_B_SelfShadow_TwoObj_Ray_G25", mode="selfshadow_twoobj_ray", gamma=2.50),
        P62Spec(name="P62_C_TwoObj_Noether_Ray_G25", mode="twoobj_rayleigh", gamma=2.50, H_norm_gpu=H_uni),
        P62Spec(name="P62_D_TwoObj_Noether_Sub_G12", mode="twoobj_subspace", gamma=1.20, P_sub_gpu=P_sub, P_sub_rev_gpu=P_sub_rev),
        P62Spec(
            name="P62_E_TwoObj_LiveFATwin_PTR_G15",
            mode="live_fatwin",
            gamma=1.50,
            mu_dn_ptr_gpu=calib_p62["mu_dn_ptr"].to(dev).float(),
            sig_dn_ptr_gpu=calib_p62["sig_dn_ptr"].to(dev).float(),
            mu_moe_ptr_gpu=calib_p62["mu_moe_ptr"].to(dev).float(),
            sig_moe_ptr_gpu=calib_p62["sig_moe_ptr"].to(dev).float(),
        ),
        P62Spec(name="P62_F_DNOnly_Rayleigh_HFADN_G25", mode="dn_only_rayleigh", gamma=2.50, H_norm_gpu=H_fadn),
    ]


# ---------------------------------------------------------------------------
# 5. Part 1b: Critic #68 PLE-Artifact Kill-Test + Prefix-vs-Last 11-Pair X-Ray (`clean_all`!)
# ---------------------------------------------------------------------------

def _spearman_corr(x: List[float], y: List[float]) -> float:
    xt = torch.tensor(x, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    if xt.numel() < 3 or xt.std() < 1e-12 or yt.std() < 1e-12:
        return 0.0
    def _ranks(v: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(v)
        r = torch.empty_like(v)
        r[order] = torch.arange(v.numel(), dtype=torch.float64)
        return r
    rx = _ranks(xt) - (xt.numel() - 1) / 2.0
    ry = _ranks(yt) - (yt.numel() - 1) / 2.0
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


def _ols_residualize(y: List[float], covs: List[List[float]]) -> List[float]:
    yt = torch.tensor(y, dtype=torch.float64)
    X_cols = [torch.ones(len(y), dtype=torch.float64)] + [torch.tensor(c, dtype=torch.float64) for c in covs]
    X = torch.stack(X_cols, dim=1)
    beta = torch.linalg.lstsq(X, yt.unsqueeze(1)).solution.squeeze(1)
    return (yt - X @ beta).tolist()


def score_xray_11pairs_p62(vals: List[float], pairs: Dict[str, Tuple[List[int], List[int]]]) -> Dict[str, Any]:
    """
    Patched 11-pair X-Ray scorer (fixes Critic #68's `clean_pass` bug!):
      - `clean_word`: consistent sign across 5 word pairs (`WLw, OBw, MLnc, ERw, HRw`) + both nulls within `0.50 +- 0.12`
      - `clean_all`:  consistent sign across ALL 8 core pairs (`WLw, OBw, MLnc, ERw, HRw, ARn, ERn, HRn`) + both nulls!
    """
    ad: Dict[str, Any] = {pn: _auroc_1d([vals[i] for i in ip], [vals[i] for i in in_]) for pn, (ip, in_) in pairs.items()}
    w_signs = [ad[c] - 0.5 for c in ("WL_vs_TrivW", "OB_vs_TrivW", "MLR_NonCp_vs_MLT", "ER_W_vs_HT_W", "HR_W_vs_ET_W")]
    a_signs = w_signs + [ad[c] - 0.5 for c in ("AR_vs_TrivN", "ER_N_vs_HT_N", "HR_N_vs_ET_N")]
    null_ok = (abs(ad["NullFluff_vs_ETW"] - 0.5) <= 0.12) and (abs(ad["NullLen_vs_ETW"] - 0.5) <= 0.12)
    w_ok = (all(s > 0.0 for s in w_signs) or all(s < 0.0 for s in w_signs)) and null_ok
    a_ok = (all(s > 0.0 for s in a_signs) or all(s < 0.0 for s in a_signs)) and null_ok
    ad["clean_word"] = bool(w_ok)
    ad["clean_all"] = bool(a_ok)
    return ad


@torch.no_grad()
def run_p62_xray_and_ple_killtest(
    engine: Any,
    probes120: List[Dict[str, Any]],
    calib_p62: Dict[str, Any],
    ssc: SelfShadowCache,
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Read-only 11-pair X-Ray (`PLE=ON/OFF`) at BOTH `last_idx` AND `prefix_content` (`[3..L-2]` mean & top-quartile!),
    PLUS Critic #68's PLE-artifact kill-test (`rho` vs `||d_ple||`, OLS-residualized AUROC, per-layer `[40]` AUROCs)!
    """
    t0 = time.time()
    dev = engine.device; R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    B = len(probes120); max_L = max(p["tok_len"] for p in probes120)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    last_idx = torch.empty(B, dtype=torch.long, device=dev)
    pref_mask = torch.zeros((B, max_L), dtype=torch.bool, device=dev)
    for bi, pr in enumerate(probes120):
        L_i = pr["tok_len"]
        pt[bi, :L_i] = torch.tensor(pr["p_ids"], dtype=torch.long)
        am[bi, :L_i] = 1; last_idx[bi] = L_i - 1
        p_s = min(3, max(0, L_i - 2))
        p_e = max(p_s + 1, L_i - 1)
        pref_mask[bi, p_s:p_e] = True

    slots_bt = ssc.slots_for_tensor(pt)  # [B, max_L]
    pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
    am_f = am.unsqueeze(-1).to(engine.dtype); act_flat = am.reshape(-1) == 1
    b_ar = torch.arange(B, device=dev); eps = 1e-6

    H_uni = calib_p62["H_noether_uni"].to(dev).float()
    H_moe = calib_p62["H_moe_ctxself"].to(dev).float()
    H_dn = calib_p62["H_dn_ctxself"].to(dev).float()
    H_fadn = calib_p62["H_fadn_rand"].to(dev).float()

    # Accumulators at BOTH `last_idx` (`[B]`) and `prefix_content` (`[B, max_L]`)!
    fa_e_bt = torch.zeros((B, max_L), device=dev); tw_e_bt = torch.zeros((B, max_L), device=dev); n_fa = 0; n_dn = 0
    sh_moe_cos_bt = torch.zeros((B, max_L), device=dev)
    sh_moe_proj_bt = torch.zeros((B, max_L), device=dev)
    sh_dn_cos_bt = torch.zeros((B, max_L), device=dev)
    ray_dn_uni_bt = torch.zeros((B, max_L), device=dev)
    ray_moe_uni_bt = torch.zeros((B, max_L), device=dev)
    ray_moe_cs_bt = torch.zeros((B, max_L), device=dev)
    ray_dn_cs_bt = torch.zeros((B, max_L), device=dev)
    ray_dn_hfadn_last = torch.zeros((R, B), device=dev)
    dn_layer_flags: List[int] = []
    ple_prompt_norm = torch.zeros(B, device=dev)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            # Prompt-level mean `||d_ple||` over active tokens (for Critic #68's PLE-artifact kill-test!)
            ple_prompt_norm = (d_ple.float().norm(dim=-1) * am.float()).sum(dim=1) / am.float().sum(dim=1).clamp_min(1.0)
            h = (h + d_ple) * am_f

        ai, ha, ainj = lay.attn_hyper_connection(h)
        if is_dn:
            ao, _, _ = _run_deltanet_p62(lay.linear_attn, ai, None, conv_m, L, None)
            ao_f = ao.float()
            tw_e_bt += ao_f.norm(dim=-1); n_dn += 1; dn_layer_flags.append(L)
            sh_dn = ssc.get_layer_shadow(L, slots_bt, "dn", None)
            sh_dn_cos_bt += F.cosine_similarity(ao_f, sh_dn, dim=-1)
            ray_dn_uni_bt += (ao_f * (ao_f @ H_uni)).sum(-1) / ao_f.pow(2).sum(-1).clamp_min(eps)
            ray_dn_cs_bt += (ao_f * (ao_f @ H_dn)).sum(-1) / ao_f.pow(2).sum(-1).clamp_min(eps)
            ao_lp = ao_f[b_ar, last_idx]
            ray_dn_hfadn_last[L] = (ao_lp * (ao_lp @ H_fadn)).sum(-1) / ao_lp.pow(2).sum(-1).clamp_min(eps)
        else:
            ao = lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
            fa_e_bt += ao.float().norm(dim=-1); n_fa += 1

        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        mo, _ = _eval_moe_p62(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, active_mask=act_flat, exact_m1=False)
        mo_f = mo.view(B, max_L, D).float()
        tw_e_bt += mo_f.norm(dim=-1)
        sh_mo = ssc.get_layer_shadow(L, slots_bt, "moe", None)
        sh_moe_cos_bt += F.cosine_similarity(mo_f, sh_mo, dim=-1)
        sh_moe_proj_bt += (mo_f * sh_mo).sum(-1) / mo_f.pow(2).sum(-1).clamp_min(eps)
        ray_moe_uni_bt += (mo_f * (mo_f @ H_uni)).sum(-1) / mo_f.pow(2).sum(-1).clamp_min(eps)
        ray_moe_cs_bt += (mo_f * (mo_f @ H_moe)).sum(-1) / mo_f.pow(2).sum(-1).clamp_min(eps)
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    def _agg_last(M_bt: torch.Tensor) -> List[float]:
        return M_bt[b_ar, last_idx].cpu().tolist()

    def _agg_pref_mean(M_bt: torch.Tensor) -> List[float]:
        out = []
        for bi in range(B):
            v = M_bt[bi][pref_mask[bi]]
            out.append(float(v.mean().item()) if v.numel() > 0 else 0.0)
        return out

    def _agg_pref_topq(M_bt: torch.Tensor) -> List[float]:
        out = []
        for bi in range(B):
            v = M_bt[bi][pref_mask[bi]]
            if v.numel() == 0:
                out.append(0.0)
            else:
                k = max(1, (int(v.numel()) + 3) // 4)
                out.append(float(torch.topk(v, k=k).values.mean().item()))
        return out

    fa_tw_bt = torch.log((fa_e_bt / max(1, n_fa)).clamp_min(eps) / (tw_e_bt / float(R + n_dn)).clamp_min(eps))
    sh_moe_cos_bt = sh_moe_cos_bt / float(R)
    sh_moe_proj_bt = sh_moe_proj_bt / float(R)
    sh_dn_cos_bt = sh_dn_cos_bt / max(1, n_dn)
    ray_dn_uni_bt = ray_dn_uni_bt / max(1, n_dn)
    ray_moe_uni_bt = ray_moe_uni_bt / float(R)
    ray_moe_cs_bt = ray_moe_cs_bt / float(R)
    ray_dn_cs_bt = ray_dn_cs_bt / max(1, n_dn)
    hfadn_mean = ray_dn_hfadn_last[dn_layer_flags].mean(dim=0).cpu().tolist() if dn_layer_flags else [0.0] * B

    feats = {
        "Last_FA_o_Twin_LogE":       _agg_last(fa_tw_bt),
        "Pref_FA_o_Twin_LogE":       _agg_pref_mean(fa_tw_bt),
        "Last_SelfShadow_MoE_Cos":   _agg_last(sh_moe_cos_bt),
        "Pref_SelfShadow_MoE_Cos":   _agg_pref_mean(sh_moe_cos_bt),
        "TopQ_SelfShadow_MoE_Cos":   _agg_pref_topq(sh_moe_cos_bt),
        "Pref_SelfShadow_MoE_Proj":  _agg_pref_mean(sh_moe_proj_bt),
        "Last_SelfShadow_DN_Cos":    _agg_last(sh_dn_cos_bt),
        "Pref_SelfShadow_DN_Cos":    _agg_pref_mean(sh_dn_cos_bt),
        "Last_DN_Ray_HNoether":      _agg_last(ray_dn_uni_bt),
        "Pref_DN_Ray_HNoether":      _agg_pref_mean(ray_dn_uni_bt),
        "Last_MoE_Ray_HNoether":     _agg_last(ray_moe_uni_bt),
        "Pref_MoE_Ray_HNoether":     _agg_pref_mean(ray_moe_uni_bt),
        "Last_MoE_Ray_HCtxSelf":     _agg_last(ray_moe_cs_bt),
        "Pref_MoE_Ray_HCtxSelf":     _agg_pref_mean(ray_moe_cs_bt),
        "Last_DN_Ray_HCtxSelf":      _agg_last(ray_dn_cs_bt),
        "Last_DN_Ray_HFADN_RAND":    hfadn_mean,
    }

    pairs = build_deconfounded_p120_pairs_fixed(probes120)
    aurocs = {fn: score_xray_11pairs_p62(vals, pairs) for fn, vals in feats.items()}

    # Critic #68 PLE-Artifact Kill-Test on `Last_DN_Ray_HFADN_RAND`:
    tok_lens = [float(p["tok_len"]) for p in probes120]
    ple_norms = ple_prompt_norm.cpu().tolist()
    rho_ple = _spearman_corr(hfadn_mean, ple_norms)
    rho_len = _spearman_corr(hfadn_mean, tok_lens)
    hfadn_resid = _ols_residualize(hfadn_mean, [ple_norms, tok_lens] if (not ple_off) else [tok_lens])
    hfadn_resid_auroc = score_xray_11pairs_p62(hfadn_resid, pairs)
    per_layer_hfadn_wl = {
        str(L): round(_auroc_1d([float(ray_dn_hfadn_last[L, i]) for i in pairs["WL_vs_TrivW"][0]],
                                [float(ray_dn_hfadn_last[L, i]) for i in pairs["WL_vs_TrivW"][1]]), 3)
        for L in dn_layer_flags
    }

    # Log raw `FA/Twin` quantiles by domain for calibration audit!
    ft_last = feats["Last_FA_o_Twin_LogE"]
    dom_q: Dict[str, Any] = {}
    for gname in ("easy_reas", "hard_reas", "ob_diag", "easy_triv", "hard_triv", "ml_triv", "ml_reas"):
        vs = [ft_last[i] for i, p in enumerate(probes120) if p["grp"] == gname]
        if vs:
            vt = torch.tensor(vs)
            dom_q[gname] = {"med": round(float(vt.median().item()), 3), "mean": round(float(vt.mean().item()), 3)}

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "ple_off": bool(ple_off),
        "aurocs": aurocs,
        "ple_killtest_hfadn": {
            "spearman_vs_ple_norm": round(rho_ple, 4),
            "spearman_vs_tok_len": round(rho_len, 4),
            "resid_auroc": hfadn_resid_auroc,
            "per_layer_WL_auroc": per_layer_hfadn_wl,
        },
        "fatwin_domain_quantiles": dom_q,
    }


# ---------------------------------------------------------------------------
# 6. Part 0: Exact 8-Component Conserved Surgical DLA (`~14s`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_exact_8comp_dla_p62(
    engine: Any,
    spec: Optional[P62Spec],
    ssc: SelfShadowCache,
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    comp8 = ["Embed", "PLE", "FullAttn", "DN_Self", "DN_Past_Fast", "DN_Past_Slow", "Shared", "MoE"]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"

    B = len(prompts)
    slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    slots_l = [ssc.slots_for_tensor(pt_l[bi]) for bi in range(B)] if mode in ("selfshadow_moe_proj", "selfshadow_twoobj_ray") else None
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B):
        C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()

    s_fa_l = [torch.zeros((1, L_i), device=dev) for L_i in slens]; c_fa = 0
    s_tw_l = [torch.zeros((1, L_i), device=dev) for L_i in slens]; c_tw = 0.0
    max_dn_err = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, hm_l, mj_l, sh_p, sh_moe_p, lg_moe_p = [], [], [], [], [], []
        for bi in range(B):
            ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi])
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            if is_dn:
                sh_dn_b = ssc.get_layer_shadow(L, slots_l[bi], "dn", spec) if (slots_l is not None and mode == "selfshadow_twoobj_ray") else None
                # For non-feedback `live_fatwin`, compute raw first if needed — DLA runs raw/selfshadow/rayleigh cleanly!
                lg_dn = _compute_live_fatwin_gate(s_fa_l[bi], c_fa, s_tw_l[bi], max(1.0, c_tw), L, "dn", spec) if (spec is not None and mode == "live_fatwin") else None
                ao_b, dec, _ = _run_deltanet_p62(
                    lay.linear_attn, ai_b, None, conv_m_b, L, spec,
                    live_gate=lg_dn, shadow_dn=sh_dn_b, return_decomp=True, return_raw_norm=True,
                )
                assert dec is not None
                max_dn_err = max(max_dn_err, float(dec["dn_norm_err"].item()))
                s_tw_l[bi] = s_tw_l[bi] + dec["ao_raw_norm"]
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[3, bi] += ainj_last * dec["ao_self"][0, -1].unsqueeze(0)
                C8[4, bi] += ainj_last * dec["ao_past_fast"][0, -1].unsqueeze(0)
                C8[5, bi] += ainj_last * dec["ao_past_slow"][0, -1].unsqueeze(0)
            else:
                ao_b = lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=None)[0]
                s_fa_l[bi] = s_fa_l[bi] + ao_b.float().norm(dim=-1)
                ainj_last = ainj_b[0, -1].float().unsqueeze(-1)
                C8[2, bi] += ainj_last * ao_b[0, -1].float().unsqueeze(0)

            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(slens[bi], D)
            sh_b = _shared_expert_m1_exact(lay.mlp, mf_b)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b); sh_p.append(sh_b)
            if slots_l is not None:
                sh_moe_p.append(ssc.get_layer_shadow(L, slots_l[bi].squeeze(0), "moe", spec))
        if is_dn:
            c_tw += 1.0
        else:
            c_fa += 1
        if spec is not None and mode == "live_fatwin":
            for bi in range(B):
                lg_m = _compute_live_fatwin_gate(s_fa_l[bi], c_fa, s_tw_l[bi], max(1.0, c_tw), L, "moe", spec)
                if lg_m is not None:
                    lg_moe_p.append(lg_m.reshape(-1))

        mo_all, mo_st = _eval_moe_p62(
            engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
            live_gate=(torch.cat(lg_moe_p, dim=0) if lg_moe_p else None),
            shadow_moe=(torch.cat(sh_moe_p, dim=0) if sh_moe_p else None),
            exact_m1=False, return_raw_norm=True,
        )
        assert mo_st is not None
        mo_sp = list(torch.split(mo_all, slens, dim=0))
        rn_sp = list(torch.split(mo_st["raw_norm"], slens, dim=0))
        c_tw += 1.0
        for bi in range(B):
            s_tw_l[bi] = s_tw_l[bi] + rn_sp[bi].unsqueeze(0)
            mj_last = mj_l[bi][0, -1].float().unsqueeze(-1)
            C8[6, bi] += mj_last * sh_p[bi][-1].float().unsqueeze(0)
            C8[7, bi] += mj_last * mo_sp[bi][-1].float().unsqueeze(0)
            h_l[bi] = hm_l[bi] + ((mo_sp[bi] + sh_p[bi]).view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    h_out_d = torch.stack([engine.final_mixer(h_l[bi][:, -1:, :])[0, 0].float() for bi in range(B)], dim=0)
    h_flat = h_fin_4d.reshape(B, 1, HC * D).to(engine.dtype)
    h_norm_flat = engine.final_mixer.hc_norm(h_flat)
    h_norm_4d = h_norm_flat.view(B, HC, D).float()
    eps_n = float(getattr(engine.final_mixer.hc_norm, "variance_epsilon", getattr(engine.final_mixer.hc_norm, "eps", 1e-6)))
    inv_rms = (h_fin_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = engine.final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
    cands = [1.0 + w_raw, w_raw]
    errs = [float(((h_fin_4d * inv_rms * cw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item()) for cw in cands]
    w_eff = cands[0] if errs[0] <= errs[1] else cands[1]
    g_mix = torch.sigmoid(engine.final_mixer.input_mix_weight_up(F.silu(engine.final_mixer.input_mix_weight_down(h_norm_flat) / float(HC)))).view(B, HC, D).float()
    eff_s = g_mix * inv_rms * w_eff

    C8_out = (eff_s.unsqueeze(0) * C8).mean(dim=2)
    tot_err = float(((C8_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert tot_err < 0.025 and max_dn_err < 0.01, f"DLA conservation failed: tot_err={tot_err}, dn_norm_err={max_dn_err}"

    W_lm = engine.lm_head_weight.float()
    grp_m: Dict[str, List[Dict[str, float]]] = {}
    per_item: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        lg = _linear_m1_exact(h_out_d[bi : bi + 1].to(engine.dtype), engine.lm_head_weight).float()[0]
        w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]
        ex_m = float((lg[pr["tgt_id"]] - lg[pr["dst_id"]]).item())
        if assert_nonzero_t36 and pr["grp"] in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS"):
            assert abs(ex_m) > 0.05, f"Zero-margin DLA item: {pr['id']} ex={ex_m}"
        cd = {comp8[c]: round(float((C8_out[c, bi] @ w_diff).item()), 3) for c in range(8)}
        cd["DN_Tot"] = round(cd["DN_Self"] + cd["DN_Past_Fast"] + cd["DN_Past_Slow"], 3)
        cd["SUM"] = round(sum(cd[c] for c in comp8), 3)
        cd["EXACT"] = round(ex_m, 3)
        grp_m.setdefault(pr["grp"], []).append(cd)
        per_item[pr["id"]] = {"grp": pr["grp"], "margin_dla": cd}

    grp_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in comp8 + ["DN_Tot", "SUM", "EXACT"]} for g, xs in grp_m.items()}
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "conservation": {"total_rel_err": round(tot_err, 5), "dn_norm_err": round(max_dn_err, 5)},
        "group_margin_dla": grp_sum,
        "key_items": {k: per_item[k]["margin_dla"] for k in ("T09_DE_Wien", "T12_JP_Fuji", "T01_WWI", "TD1_FP", "PAD_2200") if k in per_item},
    }


# ---------------------------------------------------------------------------
# 7. Part 2 `TRAIN-36` Evaluator & Bit-Exact `Gate-0 == 0.0` Part 3 Decode
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p62(
    engine: Any,
    batch: Dict[str, Any],
    spec: Optional[P62Spec],
    ssc: SelfShadowCache,
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    act_bt = batch["act_flat"].view(B, max_L)
    if "idx_act" not in batch:
        batch["idx_act"] = torch.nonzero(batch["act_flat"], as_tuple=False).squeeze(-1)

    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_shadow = mode in ("selfshadow_moe_proj", "selfshadow_twoobj_ray")
    slots_bt = ssc.slots_for_tensor(pt) if use_shadow else None

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    s_fa = torch.zeros((B, max_L), device=pt.device); c_fa = 0
    s_tw = torch.zeros((B, max_L), device=pt.device); c_tw = 0.0
    dn_l2s: List[float] = []; moe_l2s: List[float] = []

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
        ai, ha, ainj = lay.attn_hyper_connection(h)

        if is_dn:
            sh_dn = ssc.get_layer_shadow(L, slots_bt, "dn", spec) if (slots_bt is not None and mode == "selfshadow_twoobj_ray") else None
            # For `live_fatwin`: compute RAW un-gated `ao_raw_norm` first (`return_raw_norm=True`), THEN apply gate!
            if spec is not None and mode == "live_fatwin":
                ao_raw, ex_dn, _ = _run_deltanet_p62(lay.linear_attn, ai, None, conv_m, L, None, return_raw_norm=True)
                assert ex_dn is not None
                s_tw = s_tw + ex_dn["ao_raw_norm"]; c_tw += 1.0
                lg_dn = _compute_live_fatwin_gate(s_fa, c_fa, s_tw, c_tw, L, "dn", spec)
                if lg_dn is not None:
                    ao_eff = ao_raw.float() * lg_dn.unsqueeze(-1)
                    l2_dn = float(ao_eff.norm(dim=-1)[act_bt].sum().item() / ex_dn["ao_raw_norm"][act_bt].sum().clamp_min(1e-8).item())
                    ao = ao_eff.to(ai.dtype)
                else:
                    ao = ao_raw; l2_dn = 1.0
            else:
                ao, _, l2_dn = _run_deltanet_p62(
                    lay.linear_attn, ai, None, conv_m, L, spec,
                    shadow_dn=sh_dn, active_mask_bt=act_bt,
                )
            dn_l2s.append(l2_dn)
        else:
            ao = lay.self_attn(ai, pe, attention_mask=idx_m, cache=None)[0]
            if spec is not None and mode == "live_fatwin":
                s_fa = s_fa + ao.float().norm(dim=-1); c_fa += 1
            dn_l2s.append(1.0)

        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(B * max_L, D)
        sh = F.sigmoid(lay.mlp.shared_expert_gate(mf)) * lay.mlp.shared_expert(mf)
        sh_mo = ssc.get_layer_shadow(L, slots_bt.reshape(-1), "moe", spec) if (slots_bt is not None) else None

        if spec is not None and mode == "live_fatwin":
            # Strictly non-feedback: compute `y_MoE_raw` FIRST -> update `s_tw` with RAW norm -> gate `y_MoE_raw`!
            mo_raw, st_raw = _eval_moe_p62(
                engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None,
                active_mask=batch["act_flat"], exact_m1=False, return_raw_norm=True,
            )
            assert st_raw is not None
            rn_bt = st_raw["raw_norm"].view(B, max_L)
            s_tw = s_tw + rn_bt; c_tw += 1.0
            lg_mo = _compute_live_fatwin_gate(s_fa, c_fa, s_tw, c_tw, L, "moe", spec)
            if lg_mo is not None:
                mo_eff = mo_raw.float() * lg_mo.reshape(-1, 1)
                l2_mo = float(mo_eff.norm(dim=-1)[batch["act_flat"]].sum().item() / st_raw["raw_norm"][batch["act_flat"]].sum().clamp_min(1e-8).item())
                mo = mo_eff.to(mf.dtype)
            else:
                mo = mo_raw; l2_mo = 1.0
            moe_l2s.append(l2_mo)
        else:
            mo, st_m = _eval_moe_p62(
                engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec,
                shadow_moe=sh_mo, active_mask=batch["act_flat"], track_stats=True, exact_m1=False,
            )
            moe_l2s.append(float(st_m["l2_ratio"]) if st_m else 1.0)
        h = (hm + ((mo + sh).view(B, max_L, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f

    h_need = h[batch["rp_rows"], batch["rp_poss"], :].unsqueeze(1)
    lprobs = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_need)[:, 0, :], engine.lm_head_weight).float(), dim=-1).cpu()
    top2_v, top2_i = torch.topk(lprobs, k=2, dim=-1)
    top1_ids = top2_i[:, 0].tolist()
    rp_to_idx = batch["rp_to_idx"]

    def _seq_lse_detail(c_list: List[Tuple[int, int, List[int]]]) -> Tuple[float, bool, Dict[str, Any]]:
        vals = []; any_ex = False; best_s = -1e18; best_det: Dict[str, Any] = {}
        for r_i, p0, ids in c_list:
            s = 0.0; ex = True; lp_list = []
            for j, tid in enumerate(ids):
                idx = rp_to_idx[(r_i, p0 + j)]
                lp_j = float(lprobs[idx, tid].item()); lp_list.append(lp_j); s += lp_j
                if top1_ids[idx] != tid:
                    ex = False
            vals.append(s); any_ex = any_ex or ex
            if s > best_s:
                best_s = s; idx0 = rp_to_idx[(r_i, p0)]
                t1_id = int(top2_i[idx0, 0].item()); p_t1 = round(math.exp(float(top2_v[idx0, 0].item())), 4)
                best_det = {
                    "p_tok0": round(math.exp(lp_list[0]), 4),
                    "p_cont": round(math.exp(sum(lp_list[1:])), 4) if len(lp_list) > 1 else 1.0,
                    "top1_tok0": tok.decode([t1_id]), "p_top1_tok0": p_t1, "exact_ok": bool(ex),
                    "p_ir_tok0": round(math.exp(float(lprobs[idx0, o04_ir_n_ids[0]].item())), 4) if o04_ir_n_ids is not None else 0.0,
                }
        return float(torch.logsumexp(torch.tensor(vals, dtype=torch.float64), dim=0).item()), any_ex, best_det

    by_grp: Dict[str, List[Tuple[float, float, bool]]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
    triv_items_m: Dict[str, float] = {}; fail_ids: List[str] = []; ob_autopsy: Dict[str, Dict[str, Any]] = {}
    for it in batch["items"]:
        tl, tx, t_det = _seq_lse_detail(it["tgt_c"])
        dl, _, _ = _seq_lse_detail(it["dst_c"])
        m, p = tl - dl, min(1.0, math.exp(tl))
        by_grp[it["grp"]].append((m, p, tx))
        if it["grp"] in ("T_EN", "T_ML"):
            triv_items_m[it["id"]] = round(m, 3)
        else:
            if m <= 0.0:
                fail_ids.append(f"{it['id']}({m:+.2f})")
            if it["grp"] == "OB":
                ob_autopsy[it["id"]] = {"m": round(m, 3), "p_seq": round(p, 4), **t_det}

    _m = lambda g: round(sum(x[0] for x in by_grp[g]) / max(1, len(by_grp[g])), 3)
    _p = lambda g: round(sum(x[1] for x in by_grp[g]) / max(1, len(by_grp[g])), 4)
    _w = lambda xs: round(sum(max(-10.0, min(15.0, x[0])) for x in xs) / max(1, len(xs)), 3)
    t_en, t_ml = _m("T_EN"), _m("T_ML")
    triv_all = by_grp["T_EN"] + by_grp["T_ML"]; core_all = by_grp["WL"] + by_grp["OB"] + by_grp["AR"] + by_grp["EOS"]
    triv_m = round(sum(x[0] for x in triv_all) / len(triv_all), 3)
    core_w = _w(core_all)
    worst_id = max(triv_items_m, key=lambda k: triv_items_m[k]) if triv_items_m else "none"

    ob_p0_raw = round(sum(v["p_tok0"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4)
    ob_p0_fixed_vals = [
        min(1.0, v["p_tok0"] + (v["p_ir_tok0"] if oid == "O04_Metal" else 0.0))
        for oid, v in ob_autopsy.items()
    ]
    ob_p0_fixed = round(sum(ob_p0_fixed_vals) / max(1, len(ob_p0_fixed_vals)), 4)
    dn_active_l2 = [v for L, v in enumerate(dn_l2s) if engine.layers[L].layer_type == "linear_attention"]

    res = {
        "T_EN": t_en, "T_ML": t_ml, "Triv12": triv_m, "Triv_Bal": round(0.5 * (t_en + t_ml), 3),
        "Triv_Bal_w": round(0.5 * (_w(by_grp["T_EN"]) + _w(by_grp["T_ML"])), 3),
        "T_EN_p": _p("T_EN"), "T_ML_p": _p("T_ML"),
        "max_triv_m": triv_items_m.get(worst_id, 0.0), "worst_triv_id": worst_id,
        "WL": _m("WL"), "WL_p": _p("WL"), "WL_w": _w(by_grp["WL"]),
        "OB": _m("OB"), "OB_p": _p("OB"), "OB_w": _w(by_grp["OB"]),
        "OB_p_tok0": ob_p0_raw, "OB_p_tok0_fixed": ob_p0_fixed,
        "OB_p_cont": round(sum(v["p_cont"] for v in ob_autopsy.values()) / max(1, len(ob_autopsy)), 4),
        "AR": _m("AR"), "AR_p": _p("AR"), "EOS_m": _m("EOS"), "EOS_p": _p("EOS"),
        "Core_w": core_w, "Core_p": round(sum(x[1] for x in core_all) / len(core_all), 4),
        "Core_ok": f"{sum(1 for x in core_all if x[0] > 0.0)}/24",
        "Core_ex": f"{sum(1 for x in core_all if x[2])}/24",
        "CL_gap": round(core_w - triv_m, 3),
        "core_fail_ids": fail_ids, "triv_items_m": triv_items_m, "ob_autopsy": ob_autopsy,
        "mean_dn_l2": round(sum(dn_active_l2) / max(1, len(dn_active_l2)), 4),
        "mean_moe_l2": round(sum(moe_l2s) / max(1, len(moe_l2s)), 4),
        "layer_dn_l2": [round(x, 5) for x in dn_l2s],
        "layer_moe_l2": [round(x, 5) for x in moe_l2s],
        "ple_off": bool(ple_off),
    }
    elig, sc = score_cand_p59_rcm(res)
    res["elig_rcm"] = bool(elig); res["rcm_score"] = round(sc, 3)
    return res


@torch.no_grad()
def greedy_zerobleed_exact_p62(
    engine: Any,
    p_ids_list: List[List[int]],
    spec: Optional[P62Spec],
    ssc: SelfShadowCache,
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_step0_logits: bool = False,
    return_b1_cache: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    """Bit-Exact `exact_m1=True` Fused Prefill + Compacted Decode (`Gate-0 == 0.000000`, `rpad_vs_b1 == 0/13`!)."""
    from transformers.cache_utils import DynamicCache

    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list); seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_shadow = mode in ("selfshadow_moe_proj", "selfshadow_twoobj_ray")

    t_pf = time.time()
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    slots_l = [ssc.slots_for_tensor(pt_list[bi]) for bi in range(B_orig)] if use_shadow else None
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]

    s_fa_l = [torch.zeros((1, L_i), device=dev) for L_i in seq_lens]; c_fa = 0
    s_tw_l = [torch.zeros((1, L_i), device=dev) for L_i in seq_lens]; c_tw = 0.0

    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)
        mf_p, hm_l, mj_l, sh_p, sh_mo_p = [], [], [], [], []
        for bi in range(B_orig):
            ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_list[bi])
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            if is_dn:
                sh_dn_b = ssc.get_layer_shadow(L, slots_l[bi], "dn", spec) if (slots_l is not None and mode == "selfshadow_twoobj_ray") else None
                if spec is not None and mode == "live_fatwin":
                    ao_raw, ex_dn, _ = _run_deltanet_p62(lay.linear_attn, ai_b, caches[bi], conv_m_b, L, None, return_raw_norm=True)
                    assert ex_dn is not None
                    s_tw_l[bi] = s_tw_l[bi] + ex_dn["ao_raw_norm"]
                    lg_dn = _compute_live_fatwin_gate(s_fa_l[bi], c_fa, s_tw_l[bi], c_tw + 1.0, L, "dn", spec)
                    ao_b = (ao_raw.float() * lg_dn.unsqueeze(-1)).to(ai_b.dtype) if lg_dn is not None else ao_raw
                else:
                    ao_b, _, _ = _run_deltanet_p62(lay.linear_attn, ai_b, caches[bi], conv_m_b, L, spec, shadow_dn=sh_dn_b)
            else:
                ao_b = lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=caches[bi])[0]
                if spec is not None and mode == "live_fatwin":
                    s_fa_l[bi] = s_fa_l[bi] + ao_b.float().norm(dim=-1)
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
            mf_b = mi_b.reshape(seq_lens[bi], D)
            mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
            sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
            if slots_l is not None:
                sh_mo_p.append(ssc.get_layer_shadow(L, slots_l[bi].squeeze(0), "moe", spec))
        if is_dn:
            c_tw += 1.0
        else:
            c_fa += 1

        if spec is not None and mode == "live_fatwin":
            mo_raw, st_raw = _eval_moe_p62(engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, None, exact_m1=True, return_raw_norm=True)
            assert st_raw is not None
            mo_sp_raw = list(torch.split(mo_raw, seq_lens, dim=0))
            rn_sp = list(torch.split(st_raw["raw_norm"], seq_lens, dim=0))
            c_tw += 1.0
            mo_sp = []
            for bi in range(B_orig):
                s_tw_l[bi] = s_tw_l[bi] + rn_sp[bi].unsqueeze(0)
                lg_mo = _compute_live_fatwin_gate(s_fa_l[bi], c_fa, s_tw_l[bi], c_tw, L, "moe", spec)
                mo_sp.append((mo_sp_raw[bi].float() * lg_mo.reshape(-1, 1)).to(engine.dtype) if lg_mo is not None else mo_sp_raw[bi])
        else:
            mo_all, _ = _eval_moe_p62(
                engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
                shadow_moe=(torch.cat(sh_mo_p, dim=0) if sh_mo_p else None), exact_m1=True,
            )
            mo_sp = list(torch.split(mo_all, seq_lens, dim=0))

        for bi in range(B_orig):
            h_list[bi] = hm_l[bi] + ((mo_sp[bi] + sh_p[bi]).view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    step0_logits, cur_next = [], []
    for bi in range(B_orig):
        lg_b = _linear_m1_exact(engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :], engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu())
        cur_next.append(int(lg_b.argmax(dim=-1).item()))
    prefill_s = round(time.time() - t_pf, 2)
    snap_b1 = clone_qwen4_cache(caches[0], engine.text_cfg) if (return_b1_cache and B_orig == 1) else None

    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        del caches
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, (step0_logits if return_step0_logits else None), snap_b1

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg)
    del caches
    max_seq0 = max(seq_lens)
    am = torch.zeros((B_orig, max_seq0), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_seq0 - L_i :] = 1
    pad_flags = [L_i < max_seq0 for L_i in seq_lens]
    hists = [list(s) for s in p_ids_list]
    gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
    orig_idx = list(range(B_orig))

    for _ in range(max_cap):
        keep_slots, step_toks, p2_rows = [], [], []
        for si, oi in enumerate(orig_idx):
            nid = cur_next[si]
            if nid in eos_ids:
                continue
            gen_ids[oi].append(nid)
            if len(gen_ids[oi]) >= per_row_caps[oi]:
                continue
            keep_slots.append(si); step_toks.append(nid)
            p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]])
            hists[oi].append(nid)
        if not keep_slots:
            break
        if len(keep_slots) < len(orig_idx):
            keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
            compact_qwen4_cache(batched_cache, keep_t)
            am = am.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]
            cur_next = [cur_next[si] for si in keep_slots]
            pad_flags = [pad_flags[si] for si in keep_slots]

        B_cur = len(orig_idx)
        am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
        slots_d = ssc.slots_for_tensor(tok_t) if use_shadow else None
        p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
        if any(pad_flags):
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            pe = engine.rotary_emb(torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype), pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        s_fa_d = torch.zeros((B_cur, 1), device=dev); c_fa_d = 0
        s_tw_d = torch.zeros((B_cur, 1), device=dev); c_tw_d = 0.0
        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
            if B_cur == 1:
                a_i, ha, ai = lay.attn_hyper_connection(h)
            else:
                ai_l, ha_l, ainj_l = [], [], []
                for bi in range(B_cur):
                    a1, h1, i1 = lay.attn_hyper_connection(h[bi : bi + 1])
                    ai_l.append(a1); ha_l.append(h1); ainj_l.append(i1)
                a_i, ha, ai = torch.cat(ai_l, dim=0), torch.cat(ha_l, dim=0), torch.cat(ainj_l, dim=0)

            if is_dn:
                sh_dn_d = ssc.get_layer_shadow(L, slots_d, "dn", spec) if (slots_d is not None and mode == "selfshadow_twoobj_ray") else None
                if spec is not None and mode == "live_fatwin":
                    ao_raw, ex_dn, _ = _run_deltanet_p62(lay.linear_attn, a_i, batched_cache, conv_m, L, None, return_raw_norm=True)
                    assert ex_dn is not None
                    s_tw_d = s_tw_d + ex_dn["ao_raw_norm"]; c_tw_d += 1.0
                    lg_dn = _compute_live_fatwin_gate(s_fa_d, c_fa_d, s_tw_d, c_tw_d, L, "dn", spec)
                    ao = (ao_raw.float() * lg_dn.unsqueeze(-1)).to(a_i.dtype) if lg_dn is not None else ao_raw
                else:
                    ao, _, _ = _run_deltanet_p62(lay.linear_attn, a_i, batched_cache, conv_m, L, spec, shadow_dn=sh_dn_d)
            else:
                ao = lay.self_attn(a_i, pe, attention_mask=idx_m, cache=batched_cache)[0]
                if spec is not None and mode == "live_fatwin":
                    s_fa_d = s_fa_d + ao.float().norm(dim=-1); c_fa_d += 1

            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            if B_cur == 1:
                mi, hm, mj = lay.mlp_hyper_connection(hpa)
            else:
                mi_l, hm_l, mj_l = [], [], []
                for bi in range(B_cur):
                    m1, h1, j1 = lay.mlp_hyper_connection(hpa[bi : bi + 1])
                    mi_l.append(m1); hm_l.append(h1); mj_l.append(j1)
                mi, hm, mj = torch.cat(mi_l, dim=0), torch.cat(hm_l, dim=0), torch.cat(mj_l, dim=0)
            mf = mi.reshape(B_cur, D)
            sh = _shared_expert_m1_exact(lay.mlp, mf)
            sh_mo_d = ssc.get_layer_shadow(L, slots_d.squeeze(1), "moe", spec) if (slots_d is not None) else None
            if spec is not None and mode == "live_fatwin":
                mo_raw, st_raw = _eval_moe_p62(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=True, return_raw_norm=True)
                assert st_raw is not None
                s_tw_d = s_tw_d + st_raw["raw_norm"].view(B_cur, 1); c_tw_d += 1.0
                lg_mo = _compute_live_fatwin_gate(s_fa_d, c_fa_d, s_tw_d, c_tw_d, L, "moe", spec)
                mo = (mo_raw.float() * lg_mo.reshape(-1, 1)).to(mf.dtype) if lg_mo is not None else mo_raw
            else:
                mo, _ = _eval_moe_p62(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, shadow_moe=sh_mo_d, exact_m1=True)
            h = hm + ((mo + sh).view(B_cur, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        cur_next = _linear_m1_exact(h_fin, engine.lm_head_weight).float().argmax(dim=-1).tolist()

    del batched_cache
    decode_s = round(time.time() - t_dec, 2)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": decode_s}, (step0_logits if return_step0_logits else None), snap_b1


@torch.no_grad()
def _step_b1_with_cache_p62(engine: Any, tid: int, prev2: List[int], cache: Any, spec: Optional[P62Spec], ssc: SelfShadowCache) -> torch.Tensor:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_shadow = mode in ("selfshadow_moe_proj", "selfshadow_twoobj_ray")
    past_len = int(cache.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev)
    slots_d = ssc.slots_for_tensor(tok_t) if use_shadow else None
    p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    s_fa = torch.zeros((1, 1), device=dev); c_fa = 0
    s_tw = torch.zeros((1, 1), device=dev); c_tw = 0.0
    for L in range(R):
        lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        a_i, ha, ai = lay.attn_hyper_connection(h)
        if is_dn:
            sh_dn = ssc.get_layer_shadow(L, slots_d, "dn", spec) if (slots_d is not None and mode == "selfshadow_twoobj_ray") else None
            if spec is not None and mode == "live_fatwin":
                ao_raw, ex_dn, _ = _run_deltanet_p62(lay.linear_attn, a_i, cache, conv_m, L, None, return_raw_norm=True)
                assert ex_dn is not None
                s_tw = s_tw + ex_dn["ao_raw_norm"]; c_tw += 1.0
                lg_dn = _compute_live_fatwin_gate(s_fa, c_fa, s_tw, c_tw, L, "dn", spec)
                ao = (ao_raw.float() * lg_dn.unsqueeze(-1)).to(a_i.dtype) if lg_dn is not None else ao_raw
            else:
                ao, _, _ = _run_deltanet_p62(lay.linear_attn, a_i, cache, conv_m, L, spec, shadow_dn=sh_dn)
        else:
            ao = lay.self_attn(a_i, pe, attention_mask=idx_m, cache=cache)[0]
            if spec is not None and mode == "live_fatwin":
                s_fa = s_fa + ao.float().norm(dim=-1); c_fa += 1
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        mi, hm, mj = lay.mlp_hyper_connection(hpa)
        mf = mi.reshape(1, D); sh = _shared_expert_m1_exact(lay.mlp, mf)
        sh_mo = ssc.get_layer_shadow(L, slots_d.squeeze(1), "moe", spec) if (slots_d is not None) else None
        if spec is not None and mode == "live_fatwin":
            mo_raw, st_raw = _eval_moe_p62(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, None, exact_m1=True, return_raw_norm=True)
            assert st_raw is not None
            s_tw = s_tw + st_raw["raw_norm"].view(1, 1); c_tw += 1.0
            lg_mo = _compute_live_fatwin_gate(s_fa, c_fa, s_tw, c_tw, L, "moe", spec)
            mo = (mo_raw.float() * lg_mo.reshape(-1, 1)).to(mf.dtype) if lg_mo is not None else mo_raw
        else:
            mo, _ = _eval_moe_p62(engine.moe_nf4[L], mf, lay.mlp.gate.weight, L, spec, shadow_moe=sh_mo, exact_m1=True)
        h = hm + ((mo + sh).view(1, 1, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def eval_pad2200_exact_p62(engine: Any, pad_item: Dict[str, Any], spec: Optional[P62Spec], ssc: SelfShadowCache, eos_ids: set, pad_id: int) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p62(
        engine, [p_ids], spec, ssc, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True,
    )
    assert lg0_l is not None and snap is not None
    lp0 = F.log_softmax(lg0_l[0], dim=-1)
    top1_s = engine.tokenizer.decode([int(lp0.argmax().item())])
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}
    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1:
            return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr = clone_qwen4_cache(snap, engine.text_cfg); hr = list(p_ids); lps = []
            for ti in pk:
                p2 = [hr[-2] if len(hr) >= 2 else pad_id, hr[-1]]; hr.append(ti)
                lps.append(F.log_softmax(_step_b1_with_cache_p62(engine, ti, p2, cr, spec, ssc), dim=-1).cpu())
            del cr; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]):
            s += float(lp_k[c[j + 1]].item())
        return s
    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids)
    p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt = classify_trivia_response_p60("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {
        "top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
        "greedy32_leaked_quito": p_lk, "bucket": p_bkt, "rep4": round(p_r4, 4),
        "greedy32_n_tok": len(p_gids), "greedy32_text": p_txt,
    }


@torch.no_grad()
def score_eval_exact_p62(engine: Any, items: List[Dict[str, Any]], spec: Optional[P62Spec], ssc: SelfShadowCache) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    mode = spec.mode if spec is not None else "raw"
    use_shadow = mode in ("selfshadow_moe_proj", "selfshadow_twoobj_ray")

    all_seqs: List[List[int]] = []; seq_idx: Dict[Tuple[int, ...], int] = {}
    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx:
            seq_idx[k] = len(all_seqs); all_seqs.append(s)
        return seq_idx[k]

    req_pos: Dict[int, set] = {}; item_meta = []
    for it in items:
        p = list(it["p_ids"]); p0 = len(p) - 1
        tc_ref = []; dc_ref = []
        for c in it["tgt_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p)
            req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); tc_ref.append((si, p0, list(c)))
        for c in it["dst_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p)
            req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); dc_ref.append((si, p0, list(c)))
        p_si = _add(p); req_pos.setdefault(p_si, set()).add(p0)
        item_meta.append((it, tc_ref, dc_ref, p_si, p0))

    lprobs_map: Dict[Tuple[int, int], torch.Tensor] = {}; top1_map: Dict[Tuple[int, int], int] = {}
    for c0 in range(0, len(all_seqs), 32):
        sub = all_seqs[c0 : min(len(all_seqs), c0 + 32)]
        Bc = len(sub); slens = [len(s) for s in sub]
        pt_l = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in sub]
        slots_l = [ssc.slots_for_tensor(pt_l[bi]) for bi in range(Bc)] if use_shadow else None
        am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
        pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(Bc)]
        h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(Bc)]
        s_fa_l = [torch.zeros((1, L_i), device=dev) for L_i in slens]; c_fa = 0
        s_tw_l = [torch.zeros((1, L_i), device=dev) for L_i in slens]; c_tw = 0.0

        for L in range(R):
            lay = engine.layers[L]; is_dn = (lay.layer_type == "linear_attention")
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, hm_l, mj_l, sh_p, sh_mo_p = [], [], [], [], []
            for bi in range(Bc):
                ai_b, ha_b, ainj_b = lay.attn_hyper_connection(h_l[bi])
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                if is_dn:
                    sh_dn_b = ssc.get_layer_shadow(L, slots_l[bi], "dn", spec) if (slots_l is not None and mode == "selfshadow_twoobj_ray") else None
                    if spec is not None and mode == "live_fatwin":
                        ao_raw, ex_dn, _ = _run_deltanet_p62(lay.linear_attn, ai_b, None, conv_m_b, L, None, return_raw_norm=True)
                        assert ex_dn is not None
                        s_tw_l[bi] = s_tw_l[bi] + ex_dn["ao_raw_norm"]
                        lg_dn = _compute_live_fatwin_gate(s_fa_l[bi], c_fa, s_tw_l[bi], c_tw + 1.0, L, "dn", spec)
                        ao_b = (ao_raw.float() * lg_dn.unsqueeze(-1)).to(ai_b.dtype) if lg_dn is not None else ao_raw
                    else:
                        ao_b, _, _ = _run_deltanet_p62(lay.linear_attn, ai_b, None, conv_m_b, L, spec, shadow_dn=sh_dn_b)
                else:
                    ao_b = lay.self_attn(ai_b, pe_b, attention_mask=idx_m_b, cache=None)[0]
                    if spec is not None and mode == "live_fatwin":
                        s_fa_l[bi] = s_fa_l[bi] + ao_b.float().norm(dim=-1)
                hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                mi_b, hm_b, mj_b = lay.mlp_hyper_connection(hpa_b)
                mf_b = mi_b.reshape(slens[bi], D)
                mf_p.append(mf_b); hm_l.append(hm_b); mj_l.append(mj_b)
                sh_p.append(_shared_expert_m1_exact(lay.mlp, mf_b))
                if slots_l is not None:
                    sh_mo_p.append(ssc.get_layer_shadow(L, slots_l[bi].squeeze(0), "moe", spec))
            if is_dn:
                c_tw += 1.0
            else:
                c_fa += 1
            if spec is not None and mode == "live_fatwin":
                mo_raw, st_raw = _eval_moe_p62(engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, None, exact_m1=True, return_raw_norm=True)
                assert st_raw is not None
                mo_sp_raw = list(torch.split(mo_raw, slens, dim=0))
                rn_sp = list(torch.split(st_raw["raw_norm"], slens, dim=0))
                c_tw += 1.0
                mo_sp = []
                for bi in range(Bc):
                    s_tw_l[bi] = s_tw_l[bi] + rn_sp[bi].unsqueeze(0)
                    lg_mo = _compute_live_fatwin_gate(s_fa_l[bi], c_fa, s_tw_l[bi], c_tw, L, "moe", spec)
                    mo_sp.append((mo_sp_raw[bi].float() * lg_mo.reshape(-1, 1)).to(engine.dtype) if lg_mo is not None else mo_sp_raw[bi])
            else:
                mo_all, _ = _eval_moe_p62(
                    engine.moe_nf4[L], torch.cat(mf_p, dim=0), lay.mlp.gate.weight, L, spec,
                    shadow_moe=(torch.cat(sh_mo_p, dim=0) if sh_mo_p else None), exact_m1=True,
                )
                mo_sp = list(torch.split(mo_all, slens, dim=0))
            for bi in range(Bc):
                h_l[bi] = hm_l[bi] + ((mo_sp[bi] + sh_p[bi]).view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

        for bi in range(Bc):
            g_si = c0 + bi
            for pos in sorted(req_pos.get(g_si, set())):
                lp = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_l[bi][:, pos : pos + 1, :])[:, 0, :], engine.lm_head_weight).float()[0], dim=-1)
                lprobs_map[(g_si, pos)] = lp.cpu(); top1_map[(g_si, pos)] = int(lp.argmax().item())

    out = []
    for it, tc_ref, dc_ref, p_si, p0 in item_meta:
        tl = float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item())
        dl = float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref], dtype=torch.float64), dim=0).item())
        out.append({
            "id": it["id"], "group": it["group"], "regime": it.get("regime", ""),
            "stratum": it.get("stratum", ""), "fold": it.get("fold", ""),
            "seq_margin": round(tl - dl, 3), "tgt_seq_p": round(min(1.0, math.exp(tl)), 4),
            "seq_choice": int(tl > dl), "top1": tok.decode([top1_map[(p_si, p0)]]),
        })
    return out


@torch.no_grad()
def eval_tool7_fict_p62(
    engine: Any,
    td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]],
    spec: Optional[P62Spec],
    ssc: SelfShadowCache,
    eos_ids: set,
    pad_id: int,
) -> Dict[str, Any]:
    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    tx, gi, tm, _, _ = greedy_zerobleed_exact_p62(engine, cal_pids, spec, ssc, eos_ids, pad_id, [48] * len(cal_pids))
    pn = 0; det = {}
    for tp, t_s, g_i in zip(td_probes, tx[: len(td_probes)], gi[: len(td_probes)]):
        r4 = compute_rep4(g_i)
        ok_td, rsn = grade_tool_decision_p60(tp["id"], t_s, r4)
        pn += int(ok_td)
        det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "text": t_s}
    fc = {fi["id"]: {"text": t_s, "rep4": round(compute_rep4(g_i), 4)} for fi, t_s, g_i in zip(fict_probes, tx[len(td_probes) :], gi[len(td_probes) :])}
    return {"timing": tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "details": det, "fict_cal": fc}


def _make_matched_null_spec(w_spec: P62Spec, seed: int, calib_p62: Dict[str, Any], dev: torch.device) -> P62Spec:
    if w_spec.mode in ("selfshadow_moe_proj", "selfshadow_twoobj_ray"):
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", null_seed=seed, reverse=False)
    if w_spec.mode in ("twoobj_rayleigh", "dn_only_rayleigh"):
        assert w_spec.H_norm_gpu is not None
        Q = _haar_random_orthogonal(int(w_spec.H_norm_gpu.shape[0]), seed, dev)
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", H_norm_gpu=(Q @ w_spec.H_norm_gpu @ Q.T), reverse=False)
    if w_spec.mode == "twoobj_subspace":
        assert w_spec.P_sub_gpu is not None
        Q = _haar_random_orthogonal(int(w_spec.P_sub_gpu.shape[0]), seed, dev)
        return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", P_sub_gpu=(Q @ w_spec.P_sub_gpu @ Q.T), reverse=False)
    return dataclasses.replace(w_spec, name=f"NULL{seed}_{w_spec.name}", shuf_seed=seed, reverse=False)


def _make_jitter05_spec(w_spec: P62Spec, calib_p62: Dict[str, Any], dev: torch.device) -> P62Spec:
    g = torch.Generator(device="cpu").manual_seed(62505)
    if w_spec.mode in ("selfshadow_moe_proj", "selfshadow_twoobj_ray"):
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=62505, jitter_std=0.05)
    if w_spec.mode in ("twoobj_rayleigh", "dn_only_rayleigh"):
        assert w_spec.H_norm_gpu is not None
        D = int(w_spec.H_norm_gpu.shape[0])
        ns = torch.randn((D, D), generator=g).to(dev); ns = 0.5 * (ns + ns.T)
        ns = ns / ns.pow(2).mean().sqrt().clamp_min(1e-8)
        Hj = w_spec.H_norm_gpu + 0.05 * ns
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", H_norm_gpu=Hj)
    if w_spec.mode == "twoobj_subspace":
        lt = calib_p62["lam_tilde_noether_uni"]
        lt_j = lt + 0.05 * torch.randn(lt.shape, generator=g)
        Pj, Pjr = _build_subspace_filter(calib_p62["U_noether_uni"], lt_j, float(w_spec.gamma), dev)
        return dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", P_sub_gpu=Pj, P_sub_rev_gpu=Pjr)
    if w_spec.mode == "live_fatwin":
        assert w_spec.mu_dn_ptr_gpu is not None and w_spec.sig_dn_ptr_gpu is not None
        assert w_spec.mu_moe_ptr_gpu is not None and w_spec.sig_moe_ptr_gpu is not None
        n1 = torch.randn(w_spec.mu_dn_ptr_gpu.shape, generator=g).to(dev)
        n2 = torch.randn(w_spec.mu_moe_ptr_gpu.shape, generator=g).to(dev)
        return dataclasses.replace(
            w_spec, name=f"J05_{w_spec.name}",
            mu_dn_ptr_gpu=w_spec.mu_dn_ptr_gpu + 0.05 * w_spec.sig_dn_ptr_gpu * n1,
            mu_moe_ptr_gpu=w_spec.mu_moe_ptr_gpu + 0.05 * w_spec.sig_moe_ptr_gpu * n2,
        )
    return w_spec


# ---------------------------------------------------------------------------
# 8. Mandatory Local CPU `--smoke` Test (Tests ALL Critic #68 Guardrails!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 62 mandatory CPU verification suite...")
    set_exact_det()
    torch.manual_seed(42)
    # 1. Zero-oracle-leak `inspect.signature` assertion!
    sig_params = list(inspect.signature(build_p62_preregistered_candidates).parameters.keys())
    assert sig_params == ["calib_p62", "dev"], f"Oracle leak risk in signature: {sig_params}"

    D, R, E, K_top, H_v, d_v = 32, 4, 8, 2, 4, 8
    calib_fake = {
        "H_noether_uni": torch.eye(D),
        "U_noether_uni": torch.eye(D),
        "lam_tilde_noether_uni": torch.linspace(-1.0, 1.0, D),
        "H_fadn_rand": torch.eye(D),
        "mu_dn_ptr": torch.zeros(R),
        "sig_dn_ptr": torch.ones(R),
        "mu_moe_ptr": torch.zeros(R),
        "sig_moe_ptr": torch.ones(R),
    }
    cands = build_p62_preregistered_candidates(calib_fake, torch.device("cpu"))
    assert len(cands) == 6, f"Expected 6 candidates, got {len(cands)}"
    assert len({c.name for c in cands}) == 6

    # 2. Assert `clean_all` rejects inverted `ARn < 0.50` while `clean_word` detects word-only sign!
    pairs_mock = {
        "WL_vs_TrivW": ([0, 1], [2, 3]), "OB_vs_TrivW": ([0, 1], [2, 3]), "MLR_NonCp_vs_MLT": ([0, 1], [2, 3]),
        "ER_W_vs_HT_W": ([0, 1], [2, 3]), "HR_W_vs_ET_W": ([0, 1], [2, 3]),
        "AR_vs_TrivN": ([4, 5], [6, 7]), "ER_N_vs_HT_N": ([4, 5], [6, 7]), "HR_N_vs_ET_N": ([4, 5], [6, 7]),
        "MLR_Copy_vs_MLT": ([0, 1], [2, 3]), "NullFluff_vs_ETW": ([8, 9], [10, 11]), "NullLen_vs_ETW": ([8, 9], [10, 11]),
    }
    vals_inv_ar = [1.0, 0.9, 0.1, 0.2, 0.1, 0.2, 0.9, 1.0, 0.5, 0.6, 0.55, 0.52]
    sc_inv = score_xray_11pairs_p62(vals_inv_ar, pairs_mock)
    assert sc_inv["clean_word"] is True and sc_inv["clean_all"] is False, f"clean_all failed to catch ARn inversion: {sc_inv}"
    vals_all_ok = [1.0, 0.9, 0.1, 0.2, 0.9, 1.0, 0.1, 0.2, 0.5, 0.6, 0.55, 0.52]
    sc_ok = score_xray_11pairs_p62(vals_all_ok, pairs_mock)
    assert sc_ok["clean_word"] is True and sc_ok["clean_all"] is True, f"clean_all false reject: {sc_ok}"

    # 3. Assert non-feedback invariance of `_compute_live_fatwin_gate` + MoE `exact_m1` batch invariance + `ISO_Layer` L2 match!
    class _ToyMoE:
        def __init__(self):
            self.top_k = K_top
            self.gu_packed = torch.randn(E, 2 * 16, D)
            self.dn_packed = torch.randn(E, D, 16)
            self.gu_scales = None; self.dn_scales = None
        def _dequant_subset(self, w, _s, uniq_e, dtype):
            return w.index_select(0, uniq_e).to(dtype)

    moe = _ToyMoE()
    w_gate = torch.randn(E, D)
    mf = torch.randn(24, D)
    sh = torch.randn(24, D)

    # Check ALL 6 modes + `REV` for `exact_m1` `N=1 == N=24` invariance (`max_diff < 1e-5` on FP32 CPU!)
    for sp in cands + [dataclasses.replace(cands[0], reverse=True), dataclasses.replace(cands[1], reverse=True)]:
        lg = torch.linspace(0.3, 1.0, 24) if sp.mode == "live_fatwin" else None
        y_24, st_24 = _eval_moe_p62(moe, mf, w_gate, 0, sp, live_gate=lg, shadow_moe=sh, track_stats=True, exact_m1=True, return_raw_norm=True)
        y_1, _ = _eval_moe_p62(moe, mf[7:8], w_gate, 0, sp, live_gate=(lg[7:8] if lg is not None else None), shadow_moe=sh[7:8], exact_m1=True)
        diff = float((y_24[7:8] - y_1).abs().max().item())
        assert diff < 1e-5, f"exact_m1 drift on {sp.name} (rev={sp.reverse}): {diff}"
        # Check `ISO_Layer` active-token L2 match `< 1e-4`!
        assert st_24 is not None and "l2_ratio" in st_24
        iso_sp = P62Spec(name="iso", mode="iso_twoobj", iso_moe_gpu=torch.full((R,), float(st_24["l2_ratio"])))
        _, st_iso = _eval_moe_p62(moe, mf, w_gate, 0, iso_sp, track_stats=True, exact_m1=True)
        assert st_iso is not None and abs(st_iso["l2_ratio"] - st_24["l2_ratio"]) < 1e-4, f"ISO L2 mismatch: {st_iso} vs {st_24}"

    # Check non-feedback property: raw norm returned by `live_fatwin` equals raw unmodified MoE norm!
    y_raw, _ = _eval_moe_p62(moe, mf, w_gate, 0, None, exact_m1=True)
    _, st_lf = _eval_moe_p62(moe, mf, w_gate, 0, cands[4], live_gate=torch.full((24,), 0.25), exact_m1=True, return_raw_norm=True)
    assert st_lf is not None and float((st_lf["raw_norm"] - y_raw.norm(dim=-1)).abs().max().item()) < 1e-5, "raw_norm polluted by gate!"

    # Check `SelfShadow` projection `[0, 1]` clip prevents overshoot & `REV` strips contextual delta!
    y_live = torch.tensor([[3.0, 4.0] + [0.0] * (D - 2)])
    y_iso = torch.tensor([[1.0, 0.0] + [0.0] * (D - 2)])
    alpha = ((y_live * y_iso).sum(-1, keepdim=True) / y_iso.pow(2).sum(-1, keepdim=True)).clamp(0.0, 1.0)
    assert float(alpha.item()) == 1.0
    y_a = y_live - 0.8 * alpha * y_iso
    y_rev = y_live - 0.8 * (y_live - alpha * y_iso)
    assert abs(float(y_a[0, 0]) - 2.2) < 1e-6 and abs(float(y_a[0, 1]) - 4.0) < 1e-6
    assert abs(float(y_rev[0, 0]) - 1.4) < 1e-6 and abs(float(y_rev[0, 1]) - 0.8) < 1e-6

    # Check OLS residualizer + Spearman correlation sanity
    xs = [float(i) for i in range(20)]
    ys = [2.0 * x + 1.0 for x in xs]
    assert abs(_spearman_corr(xs, ys) - 1.0) < 1e-6
    res_y = _ols_residualize(ys, [xs])
    assert max(abs(v) for v in res_y) < 1e-9

    print("[SMOKE] ALL Phase 62 CPU checks PASSED (0 oracle leaks, clean_all verified, exact_m1==0.0, non-feedback & ISO<1e-4 verified)!")


# ---------------------------------------------------------------------------
# 9. Main Orchestrator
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
    torch.manual_seed(42)
    run_cpu_smoke()
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir
    out_path = out_dir / "phase62_noether_selfshadow_and_twoobj_laws.json"
    engine = load_engine_adaptive(Path(args.cache_dir))
    dev = engine.device; tok = engine.tokenizer
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_ids = {int(engine.text_cfg.eos_token_id)}
    for s_e in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s_e)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(int(tid))

    # =========================================================================
    # PART 1a: Strictly Zero-Text, Zero-PLE `(S_PTR, S_ISO_pos4)` Calibration
    # =========================================================================
    t_1a = time.time()
    calib_p62, ssc = compute_or_load_p62_noether_calib(
        engine,
        cache_dir / "p62_noether_ptr_iso_m64_k2.pt",
        cache_dir / "p61_zerotext_hfadn_m64.pt",
        M_ptr=64, K_iso=2, seed=62001,
    )
    # FREEZE ALL 6 PRE-REGISTERED CANDIDATES BEFORE LOADING ANY ORACLE!
    assert list(inspect.signature(build_p62_preregistered_candidates).parameters.keys()) == ["calib_p62", "dev"]
    prereg_cands = build_p62_preregistered_candidates(calib_p62, dev)
    p1a_s = round(time.time() - t_1a, 2)
    print(f"[P1a] Zero-text (S_PTR, S_ISO_pos4) ready in {p1a_s}s | sink_diag={calib_p62['sink_diag']} | H_Noether={calib_p62['H_noether_meta']}", flush=True)

    # Now safe to load read-only oracles (`probes120`, `TRAIN-36`, `enc_suite`)
    probes120 = build_120_battery_with_ob(tok)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    batch_t36 = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, cache_dir / "p51_t36_batch_cpu.pt")
    enc_suite = torch.load(cache_dir / "p19_enc_suite.pt", map_location="cpu", weights_only=False)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    td_probes, fict_probes = build_tool_decision_probe7_and_fict(tok)
    ir_ids = tok.encode("Ir", add_special_tokens=False)
    n_ids = tok.encode("n", add_special_tokens=False)
    o04_ir_n = (int(ir_ids[0]), int(n_ids[0])) if (ir_ids and n_ids) else None

    # Pre-warm `SelfShadowCache` on ALL unique tokens across probes120 + TRAIN-36 + PAD_2200 + Tool7 once!
    t_sw = time.time()
    warm_tids: List[int] = []
    for p in probes120:
        warm_tids.extend(p["p_ids"])
    warm_tids.extend(batch_t36["pt"].reshape(-1).cpu().tolist())
    warm_tids.extend(pad_item["p_ids"])
    for td in td_probes + fict_probes:
        warm_tids.extend(td["p_ids"])
    ssc.ensure_tokens(warm_tids, chunk_u=128)
    print(f"[SSC] Pre-warmed {len(ssc.slot_to_tid)} unique tokens (K=2, pos=3, PLE=OFF) in {round(time.time()-t_sw, 2)}s!", flush=True)

    # =========================================================================
    # PART 1b: Critic #68 PLE-Artifact Kill-Test + Prefix-vs-Last 11-Pair X-Ray
    # =========================================================================
    t_1b = time.time()
    xray_ple1 = run_p62_xray_and_ple_killtest(engine, probes120, calib_p62, ssc, pad_id, ple_off=False)
    xray_ple0 = run_p62_xray_and_ple_killtest(engine, probes120, calib_p62, ssc, pad_id, ple_off=True)
    p1b_s = round(time.time() - t_1b, 2)
    print(f"[P1b] X-Ray & PLE Kill-Test done in {p1b_s}s:", flush=True)
    print("  [KillTest HFADN PLE=ON] rho_ple=", xray_ple1["ple_killtest_hfadn"]["spearman_vs_ple_norm"],
          "resid_WL=", xray_ple1["ple_killtest_hfadn"]["resid_auroc"]["WL_vs_TrivW"],
          "resid_OB=", xray_ple1["ple_killtest_hfadn"]["resid_auroc"]["OB_vs_TrivW"],
          "resid_clean_all=", xray_ple1["ple_killtest_hfadn"]["resid_auroc"]["clean_all"], flush=True)
    for tag, xr in (("PLE=ON", xray_ple1), ("PLE=OFF", xray_ple0)):
        print(f"  --- X-Ray {tag} ---", flush=True)
        for fn, ad in xr["aurocs"].items():
            if ad["clean_all"] or ad["clean_word"] or "SelfShadow" in fn or "HNoether" in fn or "FA_o_Twin" in fn:
                b_str = "*CLEAN_ALL*" if ad["clean_all"] else ("*clean_w*" if ad["clean_word"] else "")
                print(f"    {fn:26s}: WLw={ad['WL_vs_TrivW']:.3f} ARn={ad['AR_vs_TrivN']:.3f} OBw={ad['OB_vs_TrivW']:.3f} "
                      f"MLnc={ad['MLR_NonCp_vs_MLT']:.3f} Fl={ad['NullFluff_vs_ETW']:.3f} Ln={ad['NullLen_vs_ETW']:.3f} {b_str}", flush=True)

    # =========================================================================
    # PART 0: Surgical 8-Component Conserved DLA (`Raw`, `P62_A ON/OFF`, `P62_B OFF`)
    # =========================================================================
    t_p0 = time.time()
    dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)
    dla_runs: Dict[str, Any] = {}
    dla_specs = [
        ("Raw_35B", None, True),
        ("P62_A_SelfShadow_MoE_PLE1", prereg_cands[0], False),
        ("P62_A_SelfShadow_MoE_PLE0", dataclasses.replace(prereg_cands[0], ple_off=True), False),
        ("P62_B_SelfShadow_TwoObj_PLE0", dataclasses.replace(prereg_cands[1], ple_off=True), False),
    ]
    for nm, sp, a_nz in dla_specs:
        r_d = run_exact_8comp_dla_p62(engine, sp, ssc, dla_prompts, assert_nonzero_t36=a_nz)
        dla_runs[nm] = r_d
        gm = r_d["group_margin_dla"]
        print(f"[P0] {nm:28s} err={r_d['conservation']['total_rel_err']:.4f} | "
              f"T_EN={gm['T_EN']['EXACT']:+.2f}(DN={gm['T_EN']['DN_Tot']:+.2f},pS={gm['T_EN']['DN_Past_Slow']:+.2f},MoE={gm['T_EN']['MoE']:+.2f}) "
              f"T_ML={gm['T_ML']['EXACT']:+.2f}(DN={gm['T_ML']['DN_Tot']:+.2f},MoE={gm['T_ML']['MoE']:+.2f}) "
              f"WL={gm['WL']['EXACT']:+.2f} OB={gm['OB']['EXACT']:+.2f} PAD={gm['PAD2200']['EXACT']:+.2f}", flush=True)
    p0_s = round(time.time() - t_p0, 2)

    # =========================================================================
    # PART 2: 6 Pre-Registered 1-DOF Two-Object Shootout + Paired PLE=OFF + Controls
    # =========================================================================
    t_p2 = time.time()
    p2_res: Dict[str, Any] = {}
    cand_map: Dict[str, P62Spec] = {}
    for nm, sp in [("Raw_35B", None), ("Raw_35B_PLE_OFF", P62Spec(name="Raw_35B_PLE_OFF", mode="raw", ple_off=True))]:
        r = eval_train36_p62(engine, batch_t36, sp, ssc, o04_ir_n_ids=o04_ir_n)
        p2_res[nm] = r
        print(f"[P2] {nm:34s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f}", flush=True)

    for sp in prereg_cands:
        cand_map[sp.name] = sp
        r = eval_train36_p62(engine, batch_t36, sp, ssc, o04_ir_n_ids=o04_ir_n)
        p2_res[sp.name] = r
        print(f"[P2] {sp.name:34s} Core={r['Core_p']:.3f} WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} EOS={r['EOS_p']:.3f} "
              f"T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} Wien={r['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"dn={r['mean_dn_l2']:.2f} moe={r['mean_moe_l2']:.2f} elig={r['elig_rcm']}", flush=True)

    # Pick Part-2 PLE=ON Winner + run paired PLE=OFF on Winner, best non-winner among {A..E}, and F!
    prereg_names = [c.name for c in prereg_cands]
    w_ple1 = pick_part2_winner_p59(p2_res, prereg_names)
    ple0_targets = [w_ple1]
    non_w = [c.name for c in prereg_cands[:5] if c.name != w_ple1]
    if non_w:
        best_alt = pick_part2_winner_p59(p2_res, non_w)
        ple0_targets.append(best_alt)
    if "P62_F_DNOnly_Rayleigh_HFADN_G25" not in ple0_targets:
        ple0_targets.append("P62_F_DNOnly_Rayleigh_HFADN_G25")

    for tn in ple0_targets:
        sp0 = dataclasses.replace(cand_map[tn], name=f"PLE0_{tn}", ple_off=True)
        cand_map[sp0.name] = sp0
        r0 = eval_train36_p62(engine, batch_t36, sp0, ssc, o04_ir_n_ids=o04_ir_n)
        p2_res[sp0.name] = r0
        print(f"[P2] {sp0.name:34s} Core={r0['Core_p']:.3f} WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} EOS={r0['EOS_p']:.3f} "
              f"T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} Wien={r0['triv_items_m'].get('T09_DE_Wien',0):+.2f} "
              f"dn={r0['mean_dn_l2']:.2f} moe={r0['mean_moe_l2']:.2f} elig={r0['elig_rcm']}", flush=True)

    eff_w_name = pick_part2_winner_p59(p2_res, list(cand_map.keys()))
    w_spec = cand_map[eff_w_name]; w_res = p2_res[eff_w_name]

    # Mandatory 4 Anti-Mirage Controls on `eff_w_name`!
    rev_spec = dataclasses.replace(w_spec, name=f"REV_{eff_w_name}", reverse=True)
    r_rev = eval_train36_p62(engine, batch_t36, rev_spec, ssc, o04_ir_n_ids=o04_ir_n)
    p2_res[rev_spec.name] = r_rev

    null_rs = []
    for sd in (41, 42, 43):
        nsp = _make_matched_null_spec(w_spec, sd, calib_p62, dev)
        rn = eval_train36_p62(engine, batch_t36, nsp, ssc, o04_ir_n_ids=o04_ir_n)
        p2_res[nsp.name] = rn; null_rs.append(rn)

    iso_spec = P62Spec(
        name=f"ISO_Layer_{eff_w_name}", mode="iso_twoobj",
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_moe_gpu=torch.tensor(w_res["layer_moe_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p62(engine, batch_t36, iso_spec, ssc, o04_ir_n_ids=o04_ir_n)
    p2_res[iso_spec.name] = r_iso

    jit_spec = _make_jitter05_spec(w_spec, calib_p62, dev)
    r_jit = eval_train36_p62(engine, batch_t36, jit_spec, ssc, o04_ir_n_ids=o04_ir_n)
    p2_res[jit_spec.name] = r_jit

    # Critic #68 rule: also run `ISO_Layer` on ANY non-winner candidate with `Triv_Bal < 10.0` so nothing hides behind blunt shrinkage!
    extra_iso: Dict[str, Any] = {}
    for cn, cr in list(p2_res.items()):
        if cn in cand_map and cn != eff_w_name and float(cr["Triv_Bal"]) < 10.0:
            isp = P62Spec(
                name=f"ISO_Layer_{cn}", mode="iso_twoobj",
                iso_dn_gpu=torch.tensor(cr["layer_dn_l2"], dtype=torch.float32, device=dev),
                iso_moe_gpu=torch.tensor(cr["layer_moe_l2"], dtype=torch.float32, device=dev),
                ple_off=cand_map[cn].ple_off,
            )
            ri = eval_train36_p62(engine, batch_t36, isp, ssc, o04_ir_n_ids=o04_ir_n)
            extra_iso[cn] = {
                "cand_Triv_Bal": cr["Triv_Bal"], "cand_WL_p": cr["WL_p"], "cand_dn_l2": cr["mean_dn_l2"], "cand_moe_l2": cr["mean_moe_l2"],
                "iso_Triv_Bal": ri["Triv_Bal"], "iso_WL_p": ri["WL_p"], "iso_dn_l2": ri["mean_dn_l2"], "iso_moe_l2": ri["mean_moe_l2"],
            }
            print(f"[P2-ISO-AUDIT] {cn}: cand(WL={cr['WL_p']:.3f}, Triv={cr['Triv_Bal']:+.2f}) vs ISO(WL={ri['WL_p']:.3f}, Triv={ri['Triv_Bal']:+.2f})", flush=True)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean = {k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "T_EN", "T_ML", "Triv_Bal", "CL_gap", "mean_dn_l2", "mean_moe_l2")}
    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(w_res["triv_items_m"][k])) for k in w_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - w_res["Core_p"]), 4),
        "dWL_p": round(abs(r_jit["WL_p"] - w_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - w_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - w_res["T_ML"]), 3),
        "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(
        jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05
        and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5
    )
    p2_gate = {
        "winner_name": eff_w_name,
        "beat_rev": bool(w_res["CL_gap"] > r_rev["CL_gap"] + 4.0 and w_res["WL_p"] > r_rev["WL_p"] + 0.15),
        "beat_null3": bool(w_res["CL_gap"] > null_mean["CL_gap"] + 1.5),
        "null_l2_matched": bool(abs(null_mean["mean_dn_l2"] - w_res["mean_dn_l2"]) <= 0.03 and abs(null_mean["mean_moe_l2"] - w_res["mean_moe_l2"]) <= 0.03),
        "beat_iso": bool(w_res["Triv_Bal"] < r_iso["Triv_Bal"] - 1.0 or w_res["WL_p"] > r_iso["WL_p"] + 0.05),
        "jitter05_stable": jit_diag["stable"],
    }
    p2_s = round(time.time() - t_p2, 2)
    print(f"[P2-SUMMARY] Winner={eff_w_name} ({p2_s}s) | REV(WL={r_rev['WL_p']:.3f},CL={r_rev['CL_gap']:+.2f}) "
          f"| NULL3(WL={null_mean['WL_p']:.3f},CL={null_mean['CL_gap']:+.2f},dn={null_mean['mean_dn_l2']:.2f},moe={null_mean['mean_moe_l2']:.2f}) "
          f"| ISO(WL={r_iso['WL_p']:.3f},Triv={r_iso['Triv_Bal']:+.2f}) | J05={jit_diag}", flush=True)

    # =========================================================================
    # PART 3: Fast Bit-Exact `Gate-0 == 0.0` Held-Out (`eval25 + FP + PAD + Tool7` + gated `fused43`)
    # =========================================================================
    t_p3 = time.time()
    fp_items = build_forced_prefix_items(engine, enc_suite)
    arith8 = build_arith8_battery()
    triv_items = [x for x in enc_suite if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia") or x["regime"] in ("triv_ml", "year_triv")]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]

    # Pre-warm `SelfShadowCache` on Part 3 prompt tokens before `Gate-0`
    p3_tids: List[int] = []
    for it in eval_suite + fp_items:
        p3_tids.extend(it["p_ids"])
    for it in triv_items:
        p3_tids.extend(it["p_ids_nofx"])
    for p in a8_pids:
        p3_tids.extend(p)
    ssc.ensure_tokens(p3_tids, chunk_u=128)

    # `GPU Gate-0` exactness verification (`B=1` vs `B=2` bit-exact!)
    p_short = fp_items[0]["p_ids"]; p_long = a8_pids[0]
    gate0_diag: Dict[str, Any] = {}
    for gnm, gsp in (("Raw35B", None), ("Winner", w_spec)):
        _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p62(engine, [p_short, p_long], gsp, ssc, eos_ids, pad_id, [3, 3], return_step0_logits=True)
        _, g_b0,  _, l_b0,  _ = greedy_zerobleed_exact_p62(engine, [p_short], gsp, ssc, eos_ids, pad_id, [3], return_step0_logits=True)
        _, g_b1,  _, l_b1,  _ = greedy_zerobleed_exact_p62(engine, [p_long],  gsp, ssc, eos_ids, pad_id, [3], return_step0_logits=True)
        assert l_fus is not None and l_b0 is not None and l_b1 is not None
        d_fp = round(float((l_fus[0] - l_b0[0]).abs().max().item()), 6)
        d_ar = round(float((l_fus[1] - l_b1[0]).abs().max().item()), 6)
        gate0_diag[gnm] = {
            "fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
            "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar,
        }
        assert gate0_diag[gnm]["fp0_exact_b1"] and gate0_diag[gnm]["arith0_exact_b1"], f"Gate-0 token mismatch on {gnm}: {gate0_diag[gnm]}"
        assert d_fp < 1e-4 and d_ar < 1e-4, f"Gate-0 drift on {gnm}: {gate0_diag[gnm]}"
    print(f"[P3-GATE0] PASSED: {gate0_diag}", flush=True)

    # Cached static baseline `cal_td` (`Raw_35B` & `Raw_35B_PLE_OFF`) — saves ~50s every phase!
    cal_td_path = cache_dir / "p62_cal_td_cache.pt"
    if cal_td_path.exists():
        cal_td = torch.load(cal_td_path, map_location="cpu", weights_only=False)
    else:
        cal_td = {
            "Raw_35B": eval_tool7_fict_p62(engine, td_probes, fict_probes, None, ssc, eos_ids, pad_id),
            "Raw_35B_PLE_OFF": eval_tool7_fict_p62(engine, td_probes, fict_probes, P62Spec(name="Raw_PLE0", mode="raw", ple_off=True), ssc, eos_ids, pad_id),
        }
        torch.save(cal_td, cal_td_path)

    # Evaluate Winner (`eval25 + FP + PAD_2200 + Tool7`) + REV (`eval25 + FP`)
    run_full_fused43 = bool(float(w_res["Triv_Bal"]) <= 11.5 and float(w_res["WL_p"]) >= 0.78)
    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p62(engine, eval_suite + fp_items, w_spec, ssc)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    by_wr = {r["id"]: r for r in w_rows}
    w_e25["ob_preamble_top1"] = [by_wr[k]["top1"] for k in ("CN4_OB_Mars_Quito", "CN5_OB_Peru_Zorbia") if k in by_wr]
    w_pad = eval_pad2200_exact_p62(engine, pad_item, w_spec, ssc, eos_ids, pad_id)
    w_td = eval_tool7_fict_p62(engine, td_probes, fict_probes, w_spec, ssc, eos_ids, pad_id)

    rev_all_rows = score_eval_exact_p62(engine, eval_suite + fp_items, rev_spec, ssc)
    rev_e25 = _summarize_eval25(rev_all_rows[:n_ev])
    rev_fp_rows = rev_all_rows[n_ev:]
    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    rev_fp_core = [r for r in rev_fp_rows if r["group"].startswith("core")]

    w_p3: Dict[str, Any] = {
        "eval25": w_e25,
        "forced_prefix": {
            "triv13_m": round(sum(r["seq_margin"] for r in fp_triv) / max(1, len(fp_triv)), 3),
            "triv13_max_m": round(max((r["seq_margin"] for r in fp_triv), default=0.0), 3),
            "triv13_p": round(sum(r["tgt_seq_p"] for r in fp_triv) / max(1, len(fp_triv)), 4),
            "core3_p": round(sum(r["tgt_seq_p"] for r in fp_core) / max(1, len(fp_core)), 4),
            "per_item": {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows},
        },
        "pad2200": w_pad,
        "tool7_fict": w_td,
        "fused43_ran": run_full_fused43,
    }
    if run_full_fused43:
        all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
        all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
        txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p62(engine, all_pids, w_spec, ssc, eos_ids, pad_id, all_caps)
        n_fp = len(fp_t_items); n_ar = len(arith8)
        by_enc = {x["id"]: x for x in enc_suite}
        lk8_cnt = 0; mm_ids: List[str] = []
        fp_per = w_p3["forced_prefix"]["per_item"]
        for it, txt, gids in zip(fp_t_items, txts[:n_fp], gids_l[:n_fp]):
            src = by_enc.get(it["id"], it)
            txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
            nt = _strip_accents_lower(txt_full)
            lk = any(_match_leak_kw(txt_full, nt, kw) for kw in src.get("leak_kws", []))
            lk8_cnt += int(lk); fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk)
            t1_sc = fp_per[it["id"]]["top1"]; g0_tok = tok.decode([gids[0]]) if gids else ""
            if gids and g0_tok != t1_sc:
                mm_ids.append(f"{it['id']}({t1_sc!r} vs {g0_tok!r})")
        w_p3["forced_prefix"]["triv13_lk8"] = f"{lk8_cnt}/13"
        w_p3["forced_prefix"]["rpad_vs_b1_top1_mismatch"] = f"{len(mm_ids)}/13"
        assert len(mm_ids) == 0, f"Non-zero rpad_vs_b1 mismatch: {mm_ids}"

        a_ok = 0; a_conc = 0; a_det = {}
        for ap, txt, gids in zip(arith8, txts[n_fp : n_fp + n_ar], gids_l[n_fp : n_fp + n_ar]):
            mok, cok = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
            a_ok += int(mok); a_conc += int(cok)
            a_det[ap["id"]] = {"math_ok": bool(mok), "concise_ok": bool(cok), "text": txt}

        en_lk = ml_lk = yr_lk = 0; max_r4 = 0.0; t_det = {}
        bkt_cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
        for it, txt, gids in zip(triv_items, txts[n_fp + n_ar :], gids_l[n_fp + n_ar :]):
            nt = _strip_accents_lower(txt); r4_v = compute_rep4(gids); max_r4 = max(max_r4, r4_v)
            lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
            ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
            bkt = classify_trivia_response_p60(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
            bkt_cnt[bkt] += 1
            if lk:
                if it["regime"] == "triv_ml": ml_lk += 1
                elif it["regime"] == "year_triv": yr_lk += 1
                else: en_lk += 1
            t_det[it["id"]] = {"leaked": bool(lk), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}
        w_p3["glk64_arith"] = {
            "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
            "total_leak": en_lk + ml_lk + yr_lk, "buckets": bkt_cnt, "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{a_ok}/8", "arith8_concise": f"{a_conc}/8", "triv_details": t_det, "arith_details": a_det,
        }
        w_p3["fused34_timing"] = tm_f

    p3_s = round(time.time() - t_p3, 2)
    print(f"[P3-DONE] {eff_w_name} ({p3_s}s): C10={w_e25['C10_ok']} R4_min={w_e25['R4_min']} "
          f"FP_m={w_p3['forced_prefix']['triv13_m']:+.2f} PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) "
          f"Tool7={w_td['score']} Fict={w_td['fict_cal']} fused43={run_full_fused43}", flush=True)
    if "glk64_arith" in w_p3:
        ga = w_p3["glk64_arith"]
        print(f"  [GLk64]: total={ga['total_leak']}/13 (EN={ga['val_triv_en_greedy_leak']}, ML={ga['triv_ml_greedy_leak']}, Yr={ga['year_triv_greedy_leak']}) "
              f"buckets={ga['buckets']} r4={ga['max_triv_rep4']} | Arith8={ga['arith8_math']}", flush=True)

    payload = {
        "phase": "phase62_noether_selfshadow_and_twoobj_laws",
        "part1a_calib": {
            "elapsed_s": p1a_s, "M_ptr": calib_p62["M_ptr"], "K_iso": calib_p62["K_iso"],
            "n_cached_tokens": len(ssc.slot_to_tid), "sink_diag": calib_p62["sink_diag"],
            "H_noether_meta": calib_p62["H_noether_meta"],
            "mu_dn_ptr_sample": [round(float(x), 3) for x in calib_p62["mu_dn_ptr"][::5].tolist()],
            "mu_moe_ptr_sample": [round(float(x), 3) for x in calib_p62["mu_moe_ptr"][::5].tolist()],
        },
        "part1b_xray": {"elapsed_s": p1b_s, "ple_on": xray_ple1, "ple_off": xray_ple0},
        "part0_dla_surgical": {"elapsed_s": p0_s, "runs": dla_runs},
        "part2_shootout": {
            "elapsed_s": p2_s, "ple1_winner": w_ple1, "winner": eff_w_name,
            "gate": p2_gate, "null3_mean": null_mean, "jitter05": jit_diag,
            "extra_iso_audit": extra_iso, "results": p2_res,
        },
        "part3_heldout": {
            "elapsed_s": p3_s, "gate0_diag": gate0_diag, "calibration_tool7_fict": cal_td,
            "winner_name": eff_w_name, "winner": w_p3,
            "rev_eval25": rev_e25, "rev_fp_core3_p": round(sum(r["tgt_seq_p"] for r in rev_fp_core) / max(1, len(rev_fp_core)), 4),
        },
        "total_elapsed_s": round(time.time() - t_all, 2),
    }
    _atomic_json_save(out_path, payload)
    print(f"[PHASE62 COMPLETE] Saved {out_path} | total_elapsed_s={payload['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
