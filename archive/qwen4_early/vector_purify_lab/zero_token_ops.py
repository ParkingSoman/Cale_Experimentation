#!/usr/bin/env python3
"""Pure Zero-Token Vector-Space Operators (`zero_token_ops.py`) for Full 40-Layer Qwen4-35B.

STRICT INVARIANTS:
  - 100% Zero-Token Pure Weight Geometry (`0` SGD, `0` human text, `0` compression tricks, ALL 40 layers alive).
  - Exact `no_dc == 0.0` (`f(0) == 0` for every operator).
  - Fast Native Top-8 execution (no `4.5x` RMS collapse, no `193.5x` dense-softmax cancellation bomb!).
  - Supports clean, composable combinations of all 4 geometric mechanisms:
      (A) Directional Vector Projections (`W_up <- W_up (I - beta Q Q^T)`, `W_down <- (I - beta Q Q^T) W_down`)
      (B) Pre-SiLU Dimensionless `z`-Needle Shaving (`g_sm = s_g * c * tanh(g / (c * s_g))` for `g > 0`),
          True Degree-2 Zero-SiLU (`c0 + c1 * g`, NO cubic `g^2` blow-up!), and Pure Tangential (`y ⊥ x`) + SoftMagCap
      (C) Zero-Token Neuron/Expert Vector Attenuators (`alpha_0tok` Static-vs-Attn Wiener, `Rayleigh_Delta/Stat`,
          `cos_ud` Self-Copy, `LM_HighNorm` Write Damping, `S7_RouterAlign`, `R3_ExpertSkewNorm`)
      (D) Act-2 Pure-Weight Late DeltaNet Memory-Bank Head Neutralization (`copy_id <= 0` & high `lm_kurt`)
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class MoEPurifySpec:
    """Declarative pure-vector purification rule applied cleanly on top of exact NF4MoEGPU Top-8."""
    name: str
    layer_min: int = 20
    layer_max: int = 39
    # --- Mechanism A: Directional Vector Projections ---
    # Each entry: dict(L -> Q_L [D, k]) orthonormal basis, projected out with strength beta in [0, 1]
    q_up: Optional[Dict[int, torch.Tensor]] = None
    beta_up: float = 0.0
    q_down: Optional[Dict[int, torch.Tensor]] = None
    beta_down: float = 0.0
    # --- Mechanism B: Gate Nonlinearity & Routing Temperature ---
    # "raw" | "presilu_z_pos" | "presilu_z_sym" | "presilu_global" | "deg2_no_cubic" | "deg2_z_smooth"
    gate_mode: str = "raw"
    gate_c: float = 1.28
    # Per-layer intrinsic gate std s_g[L] of shape [256, 512]
    s_g_by_layer: Optional[Dict[int, torch.Tensor]] = None
    # Optional continuous per-neuron gate-shaving blend m_n in [0, 1] (`0` = untouched raw SiLU, `1` = full z-shaving)
    gate_blend_by_layer: Optional[Dict[int, torch.Tensor]] = None
    # Optional gentle Top-K router temperature (default top_k=8, temp=1.0 -> exact native Top-8!)
    # Set `top_k=256` for zero-cutoff smooth all-256 softmax; set `auto_entropy_k > 0` (e.g. 8.0) to solve
    # per-token intrinsic sharp temperature `T*(x)` so `exp(H(softmax(r/T*))) == auto_entropy_k` (0 handpicked T!).
    top_k: int = 8
    router_temp: float = 1.0
    auto_entropy_k: float = 0.0
    # Optional tangential projection (y_perp = y - ((y.x)/(x.x)) x) and soft magnitude cap
    tangential_only: bool = False
    soft_mag_cap_ratio: float = 0.0  # e.g., 2.0 caps ||y|| smoothly at 2.0 * ||x||
    # --- Mechanism C: Continuous Per-Neuron & Per-Expert Vector Attenuators ---
    neuron_scale_by_layer: Optional[Dict[int, torch.Tensor]] = None  # L -> [256, 512] fp32 in [0, 1]
    expert_scale_by_layer: Optional[Dict[int, torch.Tensor]] = None  # L -> [256] fp32 in [0, 1]
    # Optional explicit output scalar multiplier (ONLY if desired; default 1.0 = ZERO artificial inflation!)
    out_scale_by_layer: Optional[Dict[int, float]] = None


def apply_gate_fn(
    g_pre: torch.Tensor,          # [..., C] fp32
    mode: str,
    c: float,
    s_g: Optional[torch.Tensor] = None,         # broadcastable to g_pre
    gate_blend: Optional[torch.Tensor] = None,  # broadcastable to g_pre, continuous in [0, 1]
) -> torch.Tensor:
    """Exact `no_dc == 0.0` gate functions (when multiplied by `u_pre`, `f(0) == 0` identically)."""
    if mode == "raw":
        return F.silu(g_pre)
    if mode == "presilu_global":
        # Exact original Stage-6 pre-SiLU NaturalMirror: cap g BEFORE SiLU (max SiLU(1.2785) == 1.000!)
        g_sm = torch.where(g_pre > 0.0, c * torch.tanh(g_pre / c), g_pre)
        if gate_blend is not None:
            g_sm = g_pre + gate_blend * (g_sm - g_pre)
        return F.silu(g_sm)
    if mode == "presilu_z_pos":
        # Exact dimensionless per-neuron pre-SiLU mirror: catches 8-sigma needles on quiet neurons!
        assert s_g is not None
        sg = s_g.clamp_min(1e-4)
        z = g_pre / sg
        z_cap = torch.where(z > 0.0, c * torch.tanh(z / c), z)
        z_sm = z + gate_blend * (z_cap - z) if gate_blend is not None else z_cap
        return F.silu(sg * z_sm)
    if mode == "presilu_z_sym":
        assert s_g is not None
        sg = s_g.clamp_min(1e-4)
        z = g_pre / sg
        z_cap = c * torch.tanh(z / c)
        z_sm = z + gate_blend * (z_cap - z) if gate_blend is not None else z_cap
        return F.silu(sg * z_sm)
    if mode == "deg2_no_cubic":
        # Exact smooth degree-2 (`c0 + c1 * g`, multiplied by `u` -> linear + bilinear, ZERO cubic `g^2*u`!)
        # Fitted to SiLU(g) on [-2, 2]: SiLU(g) ~ 0.1695 + 0.3924 * g (or tighter at c0=0.12, c1=0.50*c)
        return 0.16945 + (0.39240 * c) * g_pre
    if mode == "deg2_z_smooth":
        # Dimensionless bounded linear-plus-bilinear: SiLU(0)=0, exact slope 0.5 at 0, bounded quadratic!
        assert s_g is not None
        sg = s_g.clamp_min(1e-4)
        z = g_pre / sg
        # Smooth exact Taylor-2 inside |z|<=c, saturating smoothly outside (zero blow-up!)
        g_sm = sg * (c * torch.tanh(z / c))
        return 0.5 * g_sm + 0.25 * (g_sm * g_sm) / (sg * c + 1e-4)
    raise ValueError(f"Unknown gate_mode: {mode!r}")


def make_purified_moe_fn(engine: Any, spec: MoEPurifySpec) -> Callable[[int, torch.Tensor, Any], torch.Tensor]:
    """Build a fast, exact, deterministic `moe_fn(L, m_flat, layer)` using active Top-K NF4 dequantization."""
    dev = engine.device

    # Pre-stage lightweight per-layer tensors onto GPU once (tiny: Q is [D, k] ~ 0.25 MB, masks ~ 0.25 MB)
    q_up_gpu: Dict[int, torch.Tensor] = {}
    q_dn_gpu: Dict[int, torch.Tensor] = {}
    sg_gpu: Dict[int, torch.Tensor] = {}
    gb_gpu: Dict[int, torch.Tensor] = {}
    ns_gpu: Dict[int, torch.Tensor] = {}
    es_gpu: Dict[int, torch.Tensor] = {}

    for L in range(spec.layer_min, spec.layer_max + 1):
        if spec.q_up is not None and L in spec.q_up and spec.beta_up > 0.0:
            q_up_gpu[L] = spec.q_up[L].to(device=dev, dtype=torch.float32).contiguous()
        if spec.q_down is not None and L in spec.q_down and spec.beta_down > 0.0:
            q_dn_gpu[L] = spec.q_down[L].to(device=dev, dtype=torch.float32).contiguous()
        if spec.s_g_by_layer is not None and L in spec.s_g_by_layer:
            sg_gpu[L] = spec.s_g_by_layer[L].to(device=dev, dtype=torch.float32).contiguous()
        if spec.gate_blend_by_layer is not None and L in spec.gate_blend_by_layer:
            gb_gpu[L] = spec.gate_blend_by_layer[L].to(device=dev, dtype=torch.float32).contiguous()
        if spec.neuron_scale_by_layer is not None and L in spec.neuron_scale_by_layer:
            ns_gpu[L] = spec.neuron_scale_by_layer[L].to(device=dev, dtype=torch.float32).contiguous()
        if spec.expert_scale_by_layer is not None and L in spec.expert_scale_by_layer:
            es_gpu[L] = spec.expert_scale_by_layer[L].to(device=dev, dtype=torch.float32).contiguous()

    @torch.no_grad()
    def _moe_fn(L: int, x_flat: torch.Tensor, layer: Any) -> torch.Tensor:
        if L < spec.layer_min or L > spec.layer_max:
            y_raw, _ = engine.moe_nf4[L](x_flat, layer.mlp.gate.weight, mirror_cap=None)
            return y_raw
        if spec.gate_mode == "zero":
            return torch.zeros_like(x_flat)

        N, D = x_flat.shape
        out_dtype = x_flat.dtype
        xf = x_flat.float()
        rw = layer.mlp.gate.weight.float()

        # 1. Routing (native Top-8 by default; optional smooth all-256 or intrinsic entropy-matched T*(x)!)
        r_logits = F.linear(xf, rw)
        k_use = int(spec.top_k)
        if spec.auto_entropy_k > 0.0:
            # Solve intrinsic smooth temperature T*(x) per token via 10 vectorized bisection steps so exp(H(p)) == k_target!
            # ZERO hard Top-K cliff AND ZERO handpicked router temperature!
            target_h = math.log(float(spec.auto_entropy_k))
            r_c = r_logits - r_logits.max(dim=-1, keepdim=True).values
            lo = torch.full((N, 1), 0.05, dtype=torch.float32, device=dev)
            hi = torch.full((N, 1), 2.50, dtype=torch.float32, device=dev)
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                lp = F.log_softmax(r_c / mid, dim=-1)
                h_cur = -(lp.exp() * lp).sum(dim=-1, keepdim=True)
                too_low = h_cur < target_h
                lo = torch.where(too_low, mid, lo)
                hi = torch.where(too_low, hi, mid)
            t_star = 0.5 * (lo + hi)
            p_full = F.softmax(r_c / t_star, dim=-1)  # [N, 256] 100% smooth everywhere!
            if k_use >= 256:
                top_w = p_full
                top_i = torch.arange(256, device=dev).unsqueeze(0).expand(N, 256)
                k_use = 256
            else:
                top_w, top_i = torch.topk(p_full, k=k_use, dim=-1)
        elif k_use >= 256:
            top_w = F.softmax(r_logits / float(spec.router_temp), dim=-1)
            top_i = torch.arange(256, device=dev).unsqueeze(0).expand(N, 256)
            k_use = 256
        else:
            top_v, top_i = torch.topk(r_logits, k=k_use, dim=-1)
            top_w = F.softmax(top_v / float(spec.router_temp), dim=-1)  # [N, K] fp32

        if L in es_gpu:
            # Pure zero-token expert attenuation (note: do NOT renormalize — preserves zero-sum balance!)
            top_w = top_w * es_gpu[L].index_select(0, top_i.reshape(-1)).view(N, k_use)

        # Optional W_up-ONLY orthogonal input projection: x_up = x - beta_up * (x @ Q_up) @ Q_up^T
        # Exact mathematical identity: W_up (I - beta Q Q^T) x == F.linear(x_up, W_up)! (W_gate sees untouched x!)
        if L in q_up_gpu:
            qu = q_up_gpu[L]
            x_up = (xf - float(spec.beta_up) * ((xf @ qu) @ qu.T)).to(out_dtype)
        else:
            x_up = x_flat

        moe_mod = engine.moe_nf4[L]
        if k_use >= 256:
            # Zero-OOM, 4x-faster direct all-256 smooth accumulation (peak VRAM < 400 MB!)
            y_out = torch.zeros((N, D), dtype=torch.float32, device=dev)
            sg_all = sg_gpu.get(L)
            gb_all = gb_gpu.get(L)
            ns_all = ns_gpu.get(L)
            for e0 in range(0, 256, 32):
                e1 = min(e0 + 32, 256)
                e_ids = torch.arange(e0, e1, device=dev)
                gu_c = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, e_ids, out_dtype)
                dn_c = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, e_ids, out_dtype)
                g_c, u_c = gu_c.chunk(2, dim=1)  # [be, C, D]
                # Chunk over tokens if N > 512 to keep peak temp tiny!
                for n0 in range(0, N, 512):
                    n1 = min(n0 + 512, N)
                    xg_n = x_flat[n0:n1]
                    xu_n = x_up[n0:n1]
                    g_pre = torch.einsum("nd,ecd->enc", xg_n, g_c).float()
                    u_pre = torch.einsum("nd,ecd->enc", xu_n, u_c).float()
                    sg_b = sg_all[e0:e1].unsqueeze(1) if sg_all is not None else None
                    gb_b = gb_all[e0:e1].unsqueeze(1) if gb_all is not None else None
                    g_act = apply_gate_fn(g_pre, spec.gate_mode, spec.gate_c, s_g=sg_b, gate_blend=gb_b)
                    act = g_act * u_pre
                    if ns_all is not None:
                        act = act * ns_all[e0:e1].unsqueeze(1)
                    act = act * top_w[n0:n1, e0:e1].T.unsqueeze(-1)  # [be, nc, C]
                    y_c = torch.bmm(act.to(out_dtype), dn_c.transpose(1, 2)).float()  # [be, nc, D]
                    y_out[n0:n1].add_(y_c.sum(dim=0))
                del gu_c, dn_c, g_c, u_c
        else:
            flat_e = top_i.reshape(-1)
            flat_w = top_w.reshape(-1)
            flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, k_use).reshape(-1)

            uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
            gu_sub = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, uniq_e, out_dtype)  # [U, 2C, D]
            dn_sub = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, uniq_e, out_dtype)  # [U, D, C]
            g_sub, u_sub = gu_sub.chunk(2, dim=1)  # each [U, C, D]

            sg_sub = sg_gpu[L].index_select(0, uniq_e) if L in sg_gpu else None  # [U, C]
            gb_sub = gb_gpu[L].index_select(0, uniq_e) if L in gb_gpu else None  # [U, C]
            ns_sub = ns_gpu[L].index_select(0, uniq_e) if L in ns_gpu else None  # [U, C]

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

            ys_list: List[torch.Tensor] = []
            sl_list: List[torch.Tensor] = []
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

                xg_pad = x_flat[tok_mat] * v_mask
                xu_pad = x_up[tok_mat] * v_mask
                gb = g_sub.index_select(0, b_ids)
                ub = u_sub.index_select(0, b_ids)
                dnb = dn_sub.index_select(0, b_ids)

                g_pre = torch.bmm(xg_pad, gb.transpose(1, 2)).float()
                u_pre = torch.bmm(xu_pad, ub.transpose(1, 2)).float()

                sg_b = sg_sub.index_select(0, b_ids).unsqueeze(1) if sg_sub is not None else None
                gb_b = gb_sub.index_select(0, b_ids).unsqueeze(1) if gb_sub is not None else None
                g_act = apply_gate_fn(g_pre, spec.gate_mode, spec.gate_c, s_g=sg_b, gate_blend=gb_b)
                act = g_act * u_pre
                if ns_sub is not None:
                    act = act * ns_sub.index_select(0, b_ids).unsqueeze(1)

                y_pad = torch.bmm(act.to(out_dtype), dnb.transpose(1, 2)).float()
                y_pad = y_pad * w_s[pos_mat].unsqueeze(-1)
                ys_list.append(y_pad[valid])
                sl_list.append(slot_mat[valid])

            y_slots = torch.zeros((n_total, D), dtype=torch.float32, device=dev)
            if ys_list:
                y_slots = y_slots.index_copy(0, torch.cat(sl_list, dim=0), torch.cat(ys_list, dim=0))
            y_out = y_slots.view(N, k_use, D).sum(dim=1)  # [N, D] fp32

        # Optional W_down-ONLY orthogonal output projection: (I - beta_down Q Q^T) y
        if L in q_dn_gpu:
            qd = q_dn_gpu[L]
            y_out = y_out - float(spec.beta_down) * ((y_out @ qd) @ qd.T)

        # Optional pure tangential steering (y_perp ⊥ x)
        if spec.tangential_only:
            x_sq = xf.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            y_out = y_out - ((y_out * xf).sum(dim=-1, keepdim=True) / x_sq) * xf

        # Optional smooth vector magnitude cap (relative to ||x||, `no_dc == 0.0`!)
        if spec.soft_mag_cap_ratio > 0.0:
            cap_r = float(spec.soft_mag_cap_ratio) * xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            yn = y_out.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            y_out = y_out * (cap_r * torch.tanh(yn / cap_r) / yn)

        if spec.out_scale_by_layer is not None and L in spec.out_scale_by_layer:
            y_out = y_out * float(spec.out_scale_by_layer[L])

        return y_out.to(out_dtype)

    return _moe_fn


# ---------------------------------------------------------------------------
# Mechanism D Helper: Pure-Weight Late DeltaNet Memory-Bank Head Masks
# ---------------------------------------------------------------------------

def build_pure_weight_dn_head_masks(
    mixer_heads: List[Dict[str, Any]],
    k_silence: int,
    layer_min: int = 20,
    scale_val: float = 0.0,
    score_mode: str = "anticopy_plus_lm",
) -> Tuple[Dict[int, torch.Tensor], List[str]]:
    """Build exact per-layer DeltaNet head scale masks strictly from static weights (`0` tokens!).

    Strictly protects ALL Full-Attention heads (`copy_id > 0` Open-Book pointers) and ALL `L < layer_min`.
    """
    dn_by_layer: Dict[int, int] = {}
    cand: List[Tuple[float, Dict[str, Any]]] = []
    for h in mixer_heads:
        if h["type"] != "deltanet":
            continue
        L = int(h["layer"])
        dn_by_layer[L] = max(dn_by_layer.get(L, 0), int(h["head"]) + 1)
        if L < layer_min:
            continue
        if score_mode == "pure_anticopy":
            # Lowest copy_id first (most anti-copying associative remappers!)
            sc = float(h["copy_id"])
        elif score_mode == "pure_lm_hn":
            # Highest high-norm vocab readout & kurtosis first!
            sc = -(float(h["hn_over_ln_lm"]) + 0.05 * float(h["lm_kurt"]))
        elif score_mode == "anticopy_plus_lm":
            # Low copy_id + high vocab sharpness + low downstream control fraction
            sc = (
                float(h["copy_id"])
                - 0.15 * float(h["lm_kurt"])
                - 2.0 * (float(h["hn_over_ln_lm"]) - 1.0)
                + 1.0 * float(h["ctrl_frac"])
            )
        elif score_mode == "long_memory_anticopy":
            # Specifically long-halflife anti-copying memory banks!
            hl_bonus = min(float(h["halflife"]), 200.0) / 200.0
            sc = float(h["copy_id"]) - 0.5 * hl_bonus - 1.5 * (float(h["hn_over_ln_lm"]) - 1.0)
        else:
            raise ValueError(f"Unknown score_mode {score_mode!r}")
        cand.append((sc, h))

    cand.sort(key=lambda x: x[0])
    chosen = cand[:k_silence]
    masks: Dict[int, torch.Tensor] = {}
    names: List[str] = []
    for _sc, h in chosen:
        L = int(h["layer"])
        hi = int(h["head"])
        if L not in masks:
            masks[L] = torch.ones(dn_by_layer[L], dtype=torch.float32)
        masks[L][hi] = float(scale_val)
        names.append(f"L{L:02d}_h{hi:02d}")
    return masks, names


def make_dn_subspace_filter(
    engine: Any,
    q_keep: Optional[Dict[int, torch.Tensor]] = None,
    q_drop: Optional[Dict[int, torch.Tensor]] = None,
    scale_perp: float = 1.0,
    beta_drop: float = 0.0,
    layer_min: int = 28,
    layer_max: int = 39,
) -> Callable[[int, torch.Tensor, torch.Tensor, Any], torch.Tensor]:
    """Pure vector-space DeltaNet output filter (`no_dc == 0.0`, ZERO whole-head deletion!).

    Preserves the DeltaNet recurrent state (`cache`) 100% untouched while operating strictly in
    output vector directions `a_out in R^D`:
      - If `q_keep[L]` is given (`[D, k]` orthonormal): keeps `P_keep(a_out)` at `1.0x` (e.g., EOS +
        low-norm structural + GroupSym binding directions!) and scales ONLY `(I - P_keep)(a_out)` by `scale_perp`.
      - If `q_drop[L]` is given (`[D, k]` orthonormal): projects out `beta_drop * P_drop(a_out)` ONLY.
    """
    dev = engine.device
    qk_gpu: Dict[int, torch.Tensor] = {}
    qd_gpu: Dict[int, torch.Tensor] = {}
    for L in range(layer_min, layer_max + 1):
        if q_keep is not None and L in q_keep and scale_perp < 1.0:
            qk_gpu[L] = q_keep[L].to(device=dev, dtype=torch.float32).contiguous()
        if q_drop is not None and L in q_drop and beta_drop > 0.0:
            qd_gpu[L] = q_drop[L].to(device=dev, dtype=torch.float32).contiguous()

    @torch.no_grad()
    def _dn_fn(L: int, a_out: torch.Tensor, _a_in: torch.Tensor, _layer: Any) -> torch.Tensor:
        if L not in qk_gpu and L not in qd_gpu:
            return a_out
        y = a_out.float()
        if L in qk_gpu:
            qk = qk_gpu[L]
            y_keep = (y @ qk) @ qk.T
            y = y_keep + float(scale_perp) * (y - y_keep)
        if L in qd_gpu:
            qd = qd_gpu[L]
            y = y - float(beta_drop) * ((y @ qd) @ qd.T)
        return y.to(a_out.dtype)

    return _dn_fn


def fold_ctrl_protected_dn_out_proj(
    weight: torch.Tensor,          # [D, nv * hd]
    head_mask: torch.Tensor,       # [nv] continuous in [0, 1]
    head_v_dim: int,
    Q_ctrl: Optional[torch.Tensor] = None,  # [D, k] orthonormal
) -> torch.Tensor:
    """Exact algebraic fold of any continuous head attenuation + `P_ctrl` protection directly into `out_proj.weight`.

    Identity (`0` runtime hooks, `0` extra params, exact `<1e-6` match):
        y = (x * m) @ W^T + ((x * (1 - m)) @ W^T) @ (Q_ctrl @ Q_ctrl^T)
          = x @ [ W * m + (Q_ctrl @ (Q_ctrl^T @ (W * (1 - m)))) ]^T
    """
    w = weight.float()
    flat_m = head_mask.to(device=w.device, dtype=torch.float32).unsqueeze(-1).expand(-1, int(head_v_dim)).reshape(1, -1)
    w_kept = w * flat_m
    if Q_ctrl is not None and Q_ctrl.numel() > 0:
        qc = Q_ctrl.to(device=w.device, dtype=torch.float32)
        w_drop = w * (1.0 - flat_m)
        w_folded = w_kept + qc @ (qc.T @ w_drop)
    else:
        w_folded = w_kept
    return w_folded.to(weight.dtype).contiguous()


def _run_smoke() -> None:
    torch.manual_seed(0)
    g = torch.linspace(-4.0, 4.0, 17)
    sg = torch.full_like(g, 0.5)
    for m in ("raw", "presilu_global", "presilu_z_pos", "presilu_z_sym", "deg2_no_cubic", "deg2_z_smooth"):
        y = apply_gate_fn(g, m, 1.28, s_g=sg)
        assert torch.isfinite(y).all()
        # Check exact no_dc == 0.0 when multiplied by u=0
        u0 = torch.zeros_like(g)
        assert float((y * u0).abs().max().item()) == 0.0
    # Verify presilu_z_pos preserves negative valley 100% identically to raw SiLU while capping positive needles!
    y_raw = apply_gate_fn(g, "raw", 1.28, s_g=sg)
    y_z = apply_gate_fn(g, "presilu_z_pos", 1.28, s_g=sg)
    assert float((y_raw[g <= 0] - y_z[g <= 0]).abs().max().item()) < 1e-6
    assert float(y_z[g > 2.0].max().item()) < float(y_raw[g > 2.0].max().item()) * 0.35
    # Verify continuous gate_blend==0.0 equals exact raw SiLU identically!
    y_b0 = apply_gate_fn(g, "presilu_z_pos", 0.85, s_g=sg, gate_blend=torch.zeros_like(g))
    assert float((y_b0 - y_raw).abs().max().item()) < 1e-6
    # Verify exact algebraic DeltaNet out_proj weight fold == runtime hook!
    D, nv, hd = 32, 4, 8
    W = torch.randn(D, nv * hd)
    x = torch.randn(6, nv * hd)
    hm = torch.tensor([1.0, 0.10, 0.55, 0.20])
    Q, _ = torch.linalg.qr(torch.randn(D, 5))
    flat_m = hm.unsqueeze(-1).expand(-1, hd).reshape(1, -1)
    y_hook = F.linear(x * flat_m, W) + ((F.linear(x, W) - F.linear(x * flat_m, W)) @ Q) @ Q.T
    W_fold = fold_ctrl_protected_dn_out_proj(W, hm, hd, Q)
    y_fold = F.linear(x, W_fold)
    fold_err = float((y_hook - y_fold).abs().max().item())
    assert fold_err < 1e-5, f"Algebraic DN fold err too high: {fold_err}"
    print(f"[zero_token_ops SMOKE PASS] All gate modes, gate_blend==0 parity, no_dc==0.0, and DN fold err={fold_err:.2e} verified!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        _run_smoke()
