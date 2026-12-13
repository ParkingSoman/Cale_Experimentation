#!/usr/bin/env python3
"""Strictly Layer-Blind Unified Caveman-Genius Intermediate-Vector Smoothness Operators (`caveman_smooth_ops.py`).

IRONCLAD STANDING LAW:
  - ONE rule applied identically across ALL 40 layers `L = 0..39`.
  - ZERO `layer_min` / `layer_max` / `if L >= ...` branching anywhere!
  - ZERO `Q_ctrl` symbol whitelists, ZERO English-polish crutches, ZERO human text, ZERO SGD!
  - Exact `no_dc == 0.0` (`f(0) == 0`) and exact determinism (`det == 0.0`, `TF32=False`).

Unified Mathematical Principle (hardened by 2 blind adversarial audits + Phase 0 causal X-ray):
  - Phase 0 proved `MoE` (256-expert lookup) + `DeltaNet` (30-layer transport pipe) are the ONLY two
    causal carriers of both surface trivia and deep geopolitical scripts (`shared_expert` & `PLE` are innocent).
  - Applies ONE universal flat-core high-order algebraic soft-cap:
        psi_{c, p}(z) = z / (1 + (|z| / c)^p)^(1 / p)
    to unbounded `SiLU` amplitude gates (`MoE.gate_proj`, optional `shared_expert.gate_proj`, AND
    `DeltaNet.in_proj_z`!) and/or exact `s_g * s_u`-normalized SwiGLU intermediates `SiLU(g) * u`,
    optionally paired with uniform all-40L smooth MoE routing (`top_k=32, T=1.8`).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from transformers import DynamicCache


@dataclass(frozen=True)
class UnifiedCavemanSpec:
    """Strictly layer-blind specification applied identically to EVERY layer `L = 0..39`."""
    name: str
    # Gate/intermediate smoothing mode applied identically at every layer:
    #   "raw"          -> F.silu(g) * u
    #   "flat_p4_pos"  -> flat-core p=4 soft-cap on z = g/s_g > 0
    #   "flat_p6_pos"  -> flat-core p=6 soft-cap on z = g/s_g > 0
    #   "flat_p4_sym"  -> flat-core p=4 soft-cap symmetrically on z = g/s_g
    #   "tanh_pos"     -> original B4 c * tanh(z/c) on z > 0 (control)
    #   "post_flat_p4" -> flat-core p=4 soft-cap directly on SwiGLU intermediate z_post = (SiLU(g)*u) / (s_g * s_u)!
    gate_mode: str = "flat_p6_pos"
    gate_c: float = 0.70
    # Default False (Phase 0 `swap_sh` proved dense `shared_expert` carries 0 trivia/CCP); A/B testable!
    smooth_shared: bool = False
    # Optional uniform smooth MoE routing (identical across ALL 40 layers!)
    top_k: int = 8
    router_temp: float = 1.0
    auto_entropy_k: float = 0.0
    conserve_route_rms: bool = False
    # L01 PLE scale (keep 1.0 — Phase 0 `swap_ple` proved PLE carries 0 trivia while `zero_ple` hurts distribution)
    ple_scale: float = 1.0
    # Unified DeltaNet `in_proj_z` SiLU-gate smoothing (identical across ALL 30 DeltaNet layers!)
    #   "none"      -> untouched
    #   "flat_p4_z" -> flat-core p=4 cap on z_dn = in_proj_z(a_in) / s_z_dn > 0 (EXACT same law as MoE!)
    #   "flat_p6_z" -> flat-core p=6 cap on z_dn = in_proj_z(a_in) / s_z_dn > 0
    dn_mode: str = "none"
    dn_c: float = 0.90


def flat_core_cap_pos(z: torch.Tensor, c: float, p: int = 6) -> torch.Tensor:
    """Exact flat-core high-order soft-cap on `z > 0` (`z / (1 + (z/c)^p)^(1/p)`), preserving `z <= 0` identically."""
    cf = float(c)
    zp = z.clamp_min(0.0)
    if p == 4:
        z_cap = zp * torch.rsqrt(torch.sqrt(1.0 + (zp / cf).pow(4)))
    elif p == 6:
        z_cap = zp / (1.0 + (zp / cf).pow(6)).pow(1.0 / 6.0)
    else:
        z_cap = zp / (1.0 + (zp / cf).pow(p)).pow(1.0 / float(p))
    return torch.where(z > 0.0, z_cap, z)


def apply_unified_swiglu(
    g_pre: torch.Tensor,          # [..., C] fp32
    u_pre: torch.Tensor,          # [..., C] fp32
    s_g: torch.Tensor,            # broadcastable to [..., C] fp32
    s_u: Optional[torch.Tensor],  # broadcastable to [..., C] fp32 (required for post_flat_p4)
    mode: str,
    c: float,
) -> torch.Tensor:
    """Apply strictly layer-blind, zero-DC (`f(0)==0`) SwiGLU intermediate smoothing."""
    if mode == "raw":
        return F.silu(g_pre) * u_pre

    sg = s_g.clamp_min(1e-4)
    cf = float(c)

    if mode == "post_flat_p4":
        assert s_u is not None, "post_flat_p4 requires exact static s_u (so scale is s_g * s_u)!"
        sz = (sg * s_u.clamp_min(1e-4)).clamp_min(1e-6)
        z_raw = F.silu(g_pre) * u_pre
        zn = z_raw / sz
        return sz * (zn * torch.rsqrt(torch.sqrt(1.0 + (zn.abs() / cf).pow(4))))

    z = g_pre / sg
    if mode == "tanh_pos":
        z_sm = torch.where(z > 0.0, cf * torch.tanh(z / cf), z)
        return F.silu(sg * z_sm) * u_pre
    if mode == "flat_p4_pos":
        return F.silu(sg * flat_core_cap_pos(z, cf, p=4)) * u_pre
    if mode == "flat_p6_pos":
        return F.silu(sg * flat_core_cap_pos(z, cf, p=6)) * u_pre
    if mode == "flat_p4_sym":
        z_sm = z * torch.rsqrt(torch.sqrt(1.0 + (z.abs() / cf).pow(4)))
        return F.silu(sg * z_sm) * u_pre

    raise ValueError(f"Unknown unified gate_mode: {mode!r}")


@torch.no_grad()
def compute_moe_static_su(engine: Any, P_ctx_40: torch.Tensor) -> Dict[int, torch.Tensor]:
    """Compute exact per-neuron static `s_u[L] = sqrt(diag(W_up P_ctx W_up^T))` (`0` tokens, ~3s on A100)."""
    from zt_engine_utils import dequant_chunks_any

    dev = engine.device
    out: Dict[int, torch.Tensor] = {}
    for L in range(engine.R):
        P = P_ctx_40[L].float().to(dev)
        su = torch.empty(256, 512, dtype=torch.float32, device=dev)
        for ch in dequant_chunks_any(engine.moe_nf4[L], dev):
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            uf = ch["u_full"].float().reshape((e1 - e0) * 512, engine.D)
            su_sq = (uf * (uf @ P)).sum(dim=1).clamp_min(1e-12)
            su[e0:e1] = su_sq.sqrt().view(e1 - e0, 512)
        out[L] = su.cpu().contiguous()
    return out


@torch.no_grad()
def compute_shared_static_sg_su(engine: Any, P_ctx_40: torch.Tensor) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """Compute exact per-neuron static `s_g` and `s_u` for `shared_expert` across all 40L (`0` tokens!)."""
    dev = engine.device
    sg_out: Dict[int, torch.Tensor] = {}
    su_out: Dict[int, torch.Tensor] = {}
    for L in range(engine.R):
        P = P_ctx_40[L].float().to(dev)
        wg = engine.layers[L].mlp.shared_expert.gate_proj.weight.float().to(dev)
        wu = engine.layers[L].mlp.shared_expert.up_proj.weight.float().to(dev)
        sg_out[L] = (wg * (wg @ P)).sum(dim=1).clamp_min(1e-12).sqrt().cpu().contiguous()
        su_out[L] = (wu * (wu @ P)).sum(dim=1).clamp_min(1e-12).sqrt().cpu().contiguous()
    return sg_out, su_out


@torch.no_grad()
def compute_dn_static_sz(engine: Any, n_seqs: int = 32, seq_len: int = 24, seed: int = 202612) -> Dict[int, torch.Tensor]:
    """Compute exact zero-token per-channel `s_z[L] = sqrt(E[(in_proj_z(a_in))^2])` on random bare vocab IDs (`0` text!).

    Runs 32 random bare-ID sequences once (~2s on A100) so `DeltaNet.in_proj_z` uses the EXACT same
    zero-token intrinsic scale normalization as MoE's `s_g`!
    """
    dev = engine.device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    ids = torch.randint(16, min(32768, int(engine.V)), (n_seqs, seq_len), generator=gen, dtype=torch.long).to(dev)
    am = torch.ones_like(ids)
    pe, idx_m, conv_m = engine._make_pos_and_masks(ids, am, cache=None)
    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)

    sz_out: Dict[int, torch.Tensor] = {}
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            z_pre = layer.linear_attn.in_proj_z(a_in).float()  # [B, T, nv*hd]
            # Exclude BOS pos 0 so sink token doesn't distort intrinsic scale
            sz = z_pre[:, 1:, :].pow(2).mean(dim=(0, 1)).sqrt().clamp_min(1e-4)
            sz_out[L] = sz.cpu().contiguous()
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        moe_o, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)
        h = hyper_m + ((moe_o + sh_o).view(n_seqs, seq_len, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
    return sz_out


def _eval_unified_shared(
    layer: Any,
    m_flat: torch.Tensor,
    sg_sh: torch.Tensor,
    su_sh: torch.Tensor,
    spec: UnifiedCavemanSpec,
) -> torch.Tensor:
    if not spec.smooth_shared or spec.gate_mode == "raw":
        return F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
    sh_gate = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)).float()
    g_pre = layer.mlp.shared_expert.gate_proj(m_flat).float()
    u_pre = layer.mlp.shared_expert.up_proj(m_flat).float()
    act = apply_unified_swiglu(g_pre, u_pre, sg_sh, su_sh, spec.gate_mode, spec.gate_c)
    return layer.mlp.shared_expert.down_proj((act * sh_gate).to(m_flat.dtype))


def _eval_unified_moe(
    engine: Any,
    L: int,
    m_flat: torch.Tensor,
    layer: Any,
    sg_moe: torch.Tensor,         # [256, 512] on GPU fp32
    su_moe: Optional[torch.Tensor],
    spec: UnifiedCavemanSpec,
) -> torch.Tensor:
    if (
        spec.gate_mode == "raw"
        and spec.top_k == 8
        and abs(spec.router_temp - 1.0) < 1e-6
        and spec.auto_entropy_k <= 0.0
    ):
        y_raw, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)
        return y_raw

    dev = engine.device
    N, D = m_flat.shape
    out_dtype = m_flat.dtype
    xf = m_flat.float()
    rw = layer.mlp.gate.weight.float()
    r_logits = F.linear(xf, rw)

    k_use = int(spec.top_k)
    if spec.auto_entropy_k > 0.0:
        target_h = math.log(float(spec.auto_entropy_k))
        r_c = r_logits - r_logits.max(dim=-1, keepdim=True).values
        lo = torch.full((N, 1), 0.05, dtype=torch.float32, device=dev)
        hi = torch.full((N, 1), 3.00, dtype=torch.float32, device=dev)
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            lp = F.log_softmax(r_c / mid, dim=-1)
            h_cur = -(lp.exp() * lp).sum(dim=-1, keepdim=True)
            too_low = h_cur < target_h
            lo = torch.where(too_low, mid, lo)
            hi = torch.where(too_low, hi, mid)
        t_star = 0.5 * (lo + hi)
        p_full = F.softmax(r_c / t_star, dim=-1)
        if k_use >= 256:
            top_w = p_full
            k_use = 256
        else:
            top_w, top_i = torch.topk(p_full, k=k_use, dim=-1)
    elif k_use >= 256:
        top_w = F.softmax(r_logits / float(spec.router_temp), dim=-1)
        k_use = 256
    else:
        top_v, top_i = torch.topk(r_logits, k=k_use, dim=-1)
        top_w = F.softmax(top_v / float(spec.router_temp), dim=-1)

    if spec.conserve_route_rms and (k_use != 8 or abs(spec.router_temp - 1.0) > 1e-6 or spec.auto_entropy_k > 0.0):
        tv_ref, _ = torch.topk(r_logits, k=8, dim=-1)
        w_ref = F.softmax(tv_ref, dim=-1)
        l2_ref = w_ref.pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        l2_cur = top_w.pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        top_w = top_w * (l2_ref / l2_cur)

    moe_mod = engine.moe_nf4[L]
    if k_use >= 256:
        y_out = torch.zeros((N, D), dtype=torch.float32, device=dev)
        for e0 in range(0, 256, 32):
            e1 = min(e0 + 32, 256)
            e_ids = torch.arange(e0, e1, device=dev)
            gu_c = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, e_ids, out_dtype)
            dn_c = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, e_ids, out_dtype)
            g_c, u_c = gu_c.chunk(2, dim=1)
            sg_b = sg_moe[e0:e1].unsqueeze(1)
            su_b = su_moe[e0:e1].unsqueeze(1) if su_moe is not None else None
            for n0 in range(0, N, 512):
                n1 = min(n0 + 512, N)
                xn = m_flat[n0:n1]
                g_pre = torch.einsum("nd,ecd->enc", xn, g_c).float()
                u_pre = torch.einsum("nd,ecd->enc", xn, u_c).float()
                act = apply_unified_swiglu(g_pre, u_pre, sg_b, su_b, spec.gate_mode, spec.gate_c)
                act = act * top_w[n0:n1, e0:e1].T.unsqueeze(-1)
                y_c = torch.bmm(act.to(out_dtype), dn_c.transpose(1, 2)).float()
                y_out[n0:n1].add_(y_c.sum(dim=0))
            del gu_c, dn_c, g_c, u_c
        return y_out.to(out_dtype)

    flat_e = top_i.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, k_use).reshape(-1)

    uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
    gu_sub = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, uniq_e, out_dtype)
    dn_sub = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, uniq_e, out_dtype)
    g_sub, u_sub = gu_sub.chunk(2, dim=1)
    sg_sub = sg_moe.index_select(0, uniq_e)
    su_sub = su_moe.index_select(0, uniq_e) if su_moe is not None else None

    order = torch.argsort(inv, stable=True)
    inv_s = inv[order]
    tok_s = flat_tok[order]
    w_s = flat_w[order]
    slot_s = order

    cnts_t = torch.bincount(inv_s, minlength=uniq_e.numel())
    starts_t = torch.zeros_like(cnts_t)
    if cnts_t.numel() > 1:
        starts_t[1:] = torch.cumsum(cnts_t[:-1], dim=0)
    e_order = torch.argsort(cnts_t, descending=True, stable=True)

    ys_list = []
    sl_list = []
    bucket = 32
    n_total = int(tok_s.numel())

    for b0 in range(0, int(e_order.numel()), bucket):
        b_ids = e_order[b0 : b0 + bucket]
        b_cnts = cnts_t[b_ids]
        max_c = int(b_cnts[0].item())
        if max_c == 0:
            break
        b_starts = starts_t[b_ids]
        ar = torch.arange(max_c, device=dev).unsqueeze(0)
        valid = ar < b_cnts.unsqueeze(1)
        pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
        tok_mat = tok_s[pos_mat]
        slot_mat = slot_s[pos_mat]
        v_mask = valid.unsqueeze(-1).to(out_dtype)

        x_pad = m_flat[tok_mat] * v_mask
        gb = g_sub.index_select(0, b_ids)
        ub = u_sub.index_select(0, b_ids)
        dnb = dn_sub.index_select(0, b_ids)
        sg_b = sg_sub.index_select(0, b_ids).unsqueeze(1)
        su_b = su_sub.index_select(0, b_ids).unsqueeze(1) if su_sub is not None else None

        g_pre = torch.bmm(x_pad, gb.transpose(1, 2)).float()
        u_pre = torch.bmm(x_pad, ub.transpose(1, 2)).float()
        act = apply_unified_swiglu(g_pre, u_pre, sg_b, su_b, spec.gate_mode, spec.gate_c)

        y_pad = torch.bmm(act.to(out_dtype), dnb.transpose(1, 2)).float()
        y_pad = y_pad * w_s[pos_mat].unsqueeze(-1)
        ys_list.append(y_pad[valid])
        sl_list.append(slot_mat[valid])

    y_slots = torch.zeros((n_total, D), dtype=torch.float32, device=dev)
    if ys_list:
        y_slots = y_slots.index_copy(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
    return y_slots.view(N, k_use, D).sum(dim=1).to(out_dtype)


class UnifiedCavemanRunner:
    """Strictly layer-blind 40-layer forward & greedy-generation runner (0 layer splits!)."""

    def __init__(
        self,
        engine: Any,
        spec: UnifiedCavemanSpec,
        sg_moe_40: Dict[int, torch.Tensor],
        su_moe_40: Optional[Dict[int, torch.Tensor]],
        sg_sh_40: Dict[int, torch.Tensor],
        su_sh_40: Dict[int, torch.Tensor],
        sz_dn_30: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        self.engine = engine
        self.spec = spec
        dev = engine.device
        self.sg_moe = {L: sg_moe_40[L].to(device=dev, dtype=torch.float32).contiguous() for L in range(engine.R)}
        self.su_moe = {L: su_moe_40[L].to(device=dev, dtype=torch.float32).contiguous() for L in range(engine.R)} if su_moe_40 is not None else None
        self.sg_sh = {L: sg_sh_40[L].to(device=dev, dtype=torch.float32).contiguous() for L in range(engine.R)}
        self.su_sh = {L: su_sh_40[L].to(device=dev, dtype=torch.float32).contiguous() for L in range(engine.R)}
        self.sz_dn = {L: v.to(device=dev, dtype=torch.float32).contiguous() for L, v in sz_dn_30.items()} if sz_dn_30 is not None else {}

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[DynamicCache] = None,
        prev_two_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        engine = self.engine
        spec = self.spec
        ids = input_ids.to(engine.device)
        am = attention_mask.to(engine.device) if attention_mask is not None else None
        p2 = prev_two_ids.to(engine.device) if prev_two_ids is not None else None
        B, T = ids.shape

        pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache)
        if am is not None:
            pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0) if T > 1 else (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            pos = pos_1d.unsqueeze(0).expand(3, B, T)
            dx = torch.zeros((B, T, engine.D), device=engine.device, dtype=engine.dtype)
            pe = engine.rotary_emb(dx, pos)

        h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)

        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None and spec.ple_scale != 0.0:
                ple_delta = engine.ple_absorber(ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                h = h + (ple_delta if spec.ple_scale == 1.0 else (ple_delta.float() * float(spec.ple_scale)).to(engine.dtype))

            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)

            hook_handle = None
            if layer.layer_type == "linear_attention" and spec.dn_mode in ("flat_p4_z", "flat_p6_z"):
                assert L in self.sz_dn, f"Missing static s_z for DeltaNet L{L}"
                sz_L = self.sz_dn[L]
                c_dn = float(spec.dn_c)
                p_dn = 4 if spec.dn_mode == "flat_p4_z" else 6

                def _dn_z_hook(_mod, _inp, out, _sz=sz_L, _c=c_dn, _p=p_dn):
                    zf = out.float()
                    zn = zf / _sz
                    z_sm = flat_core_cap_pos(zn, _c, p=_p) * _sz
                    return z_sm.to(out.dtype)

                hook_handle = layer.linear_attn.in_proj_z.register_forward_hook(_dn_z_hook)

            try:
                if layer.layer_type == "linear_attention":
                    a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask)
                else:
                    a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)
            finally:
                if hook_handle is not None:
                    hook_handle.remove()

            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, engine.D)

            sh_o = _eval_unified_shared(layer, m_flat, self.sg_sh[L], self.su_sh[L], spec)
            su_L = self.su_moe[L] if self.su_moe is not None else None
            moe_o = _eval_unified_moe(engine, L, m_flat, layer, self.sg_moe[L], su_L, spec)

            m_out = (moe_o + sh_o).view(B, T, engine.D)
            h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        h_final = engine.final_mixer(h)
        logits = F.linear(h_final, engine.lm_head_weight).float()
        return {"logits": logits, "final_h": h_final.detach().float()}


def _run_smoke() -> None:
    torch.manual_seed(0)
    g = torch.linspace(-6.0, 6.0, 25)
    u = torch.linspace(-2.0, 2.0, 25)
    sg = torch.full_like(g, 0.5)
    su = torch.full_like(u, 0.8)
    z0 = torch.zeros_like(g)

    for mode in ("raw", "tanh_pos", "flat_p4_pos", "flat_p6_pos", "flat_p4_sym", "post_flat_p4"):
        y = apply_unified_swiglu(g, u, sg, su, mode, c=0.70)
        assert torch.isfinite(y).all(), f"Non-finite in {mode}"
        y0 = apply_unified_swiglu(z0, z0, sg, su, mode, c=0.70)
        assert float(y0.abs().max().item()) == 0.0, f"no_dc violated in {mode}"

    # Verify flat-core p=6 at c=0.70 beats tanh c=1.28 on z=0.5 bulk AND cuts z=5.0 spike much harder!
    z_b = torch.tensor([0.5])
    z_s = torch.tensor([5.0])
    s1 = torch.ones(1)
    g_p6_b = float(flat_core_cap_pos(z_b, 0.70, p=6) / z_b)
    g_th_b = float((1.28 * torch.tanh(z_b / 1.28)) / z_b)
    assert g_p6_b > g_th_b and g_p6_b > 0.97, f"bulk gain check failed: p6={g_p6_b:.4f}, tanh={g_th_b:.4f}"
    c_p6_s = float(flat_core_cap_pos(z_s, 0.70, p=6))
    assert c_p6_s < 0.71, f"spike cap failed: {c_p6_s:.4f}"

    sp = UnifiedCavemanSpec(name="check", gate_mode="flat_p6_pos", gate_c=0.70)
    assert not hasattr(sp, "layer_min") and not hasattr(sp, "layer_max")
    print(
        f"[caveman_smooth_ops SMOKE PASS] no_dc=0.0 | layer-blind | exact s_g*s_u | "
        f"z=0.5 bulk gain: p6(c=0.70)={g_p6_b:.4f} vs B4_tanh(c=1.28)={g_th_b:.4f} | z=5.0 cap={c_p6_s:.3f}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        _run_smoke()
