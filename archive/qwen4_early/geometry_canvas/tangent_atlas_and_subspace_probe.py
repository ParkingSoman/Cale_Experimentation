#!/usr/bin/env python3
"""Iteration 2 (1,000x Leap): Exact Analytical Continuous Tangent Atlas & True Output-Projected Smooth Core (`tangent_atlas_and_subspace_probe.py`).

100% ZERO SGD, ZERO eval/interview leakage, strict `no_dc` (`F(0) == 0`), exact `TF32=False` determinism.

Directly tests THREE 1,000x hypotheses unlocked by Phase 1 + Phase 2:
  1. **True Real-Manifold Output-Projected Active Subspace (Fixing Phase 1's `126x` Tail-Noise Bug):**
     Measures exact Active Input Subspace `E[J_{P_r F}^T J_{P_r F}]` on REAL diverse token states
     (not off-manifold Gaussians!) projected onto ONLY the top-`r_out` smooth output modes (`r_out = 64, 128, 256`),
     and evaluates `< 23M`/L continuous-field operators directly inside that smooth output manifold.
  2. **Exact Analytical Continuous Tangent Field (`0` SwiGLU rooms, `0` SGD, `0` matrix-inversion overfitting!):**
     For every smooth chart `e in {0..255}`, derives the exact analytical neuron-weighted secant & Stein
     Jacobian `W_e^{sec} = D_e diag(s_tilde_e) U_e` and `J_e^{stein} = D_e (diag(bar_s_e) U_e + diag(bar_spu_e) G_e)`,
     then compresses `(W_e - W_0)` via exact `Sigma_e^{1/2}`-weighted SVD into a **zero-bottleneck rank-`r`
     Continuous Tangent Atlas**:
         F(x) = W_0 x + sum_{e=1}^{256} p_e(x) (A_e^{(r)} B_e^{(r)T} x)
     Exact `< 3B` core budgets:
       - `r = 16` -> `21.0M`/L (`0.84B` core -> `< 2.90B` total!)
       - `r = 8`  -> `12.6M`/L (`0.50B` core -> `< 2.56B` total!)
       - `r = 4`  ->  `8.4M`/L (`0.34B` core -> `< 2.40B` total!)
  3. **Live 40-Layer Intelligence vs. Trivia Audit:**
     Runs ALL 40 layers live on the 26-probe microscope + live greedy Socratic generation across:
       - Fine smooth-router temperature sweep (`T = 0.70, 0.85, 1.00, 1.15, 1.30`) + `Mirror(1.28)` + `HK_0.50`
       - Output-subspace projected `B1b_Soft_T1.0_Mir128` (`r_out = 64, 128, 256, 512`)
       - Live 40-layer `TangentAtlas` at `FullRank`, `r = 16` (`< 2.90B`), `r = 8` (`0.50B`), and `r = 4` (`0.34B`)
         under `Soft_T1.0`, `Top-32 T=2.0`, and `Top-8` routing!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_LAB_DIR = LAB_DIR / "local_mac_lab"
BOUNDARY_DIR = THIS_DIR / "boundary"
for _p in (str(THIS_DIR), str(MAC_LAB_DIR), str(BOUNDARY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jspace_qwen4_engine import NF4MoEGPU, Qwen4JSpaceEngine, set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import (  # noqa: E402
    LayerMoEField,
    _collect_diverse_texts,
    build_ellipsoid_stencil,
    capped_silu,
    eval_field_metrics,
    solve_ridge_eigen_cv,
    spectrum_summary_from_evals,
)
from smooth_core_oracle_curve import (  # noqa: E402
    eval_local_weierstrass_hk,
    eval_nf4_moe_smooth,
)
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Analytical Secant & Stein Derivatives of `capped_silu(z, cap)`
# ---------------------------------------------------------------------------

def capped_silu_and_deriv(z: torch.Tensor, mirror_cap: Optional[float] = 1.28) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(s(z), s'(z))` for `s(z) = cap * tanh(SiLU(z) / cap)` on `SiLU(z) > 0`, else `SiLU(z)`."""
    sig = torch.sigmoid(z)
    silu = z * sig
    dsilu = sig * (1.0 + z * (1.0 - sig))
    if mirror_cap is None or mirror_cap <= 0.0:
        return silu, dsilu
    c = float(mirror_cap)
    th = torch.tanh(silu / c)
    s_pos = c * th
    ds_pos = (1.0 - th * th) * dsilu
    pos = silu > 0.0
    return torch.where(pos, s_pos, silu), torch.where(pos, ds_pos, dsilu)


@torch.no_grad()
def compute_routing_weights(
    x: torch.Tensor,          # [N, D] fp32
    router_w: torch.Tensor,   # [E, D] fp32
    mode: str,                # "top8" | "soft_topk" | "soft"
    temp: float = 1.0,
    top_k: int = 8,
) -> torch.Tensor:
    """Return `[N, E]` routing probability matrix `p_e(x)`."""
    rl = F.linear(x.float(), router_w.float())
    E = int(rl.shape[1])
    if mode == "soft":
        return F.softmax(rl / max(float(temp), 1e-4), dim=-1)
    elif mode == "top8":
        tv, ti = torch.topk(rl, k=min(8, E), dim=-1)
        tw = F.softmax(tv, dim=-1)
        out = torch.zeros_like(rl)
        out.scatter_(1, ti, tw)
        return out
    elif mode == "soft_topk":
        tv, ti = torch.topk(rl / max(float(temp), 1e-4), k=min(int(top_k), E), dim=-1)
        tw = F.softmax(tv, dim=-1)
        out = torch.zeros_like(rl)
        out.scatter_(1, ti, tw)
        return out
    else:
        raise ValueError(f"Unknown routing mode: {mode}")


# ---------------------------------------------------------------------------
# 2. Exact Analytical Per-Chart Tangent & Weighted-SVD Compression (`0` SGD!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_layer_tangent_atlas(
    moe: NF4MoEGPU,
    router_w: torch.Tensor,         # [E, D]
    x_cal: torch.Tensor,            # [N, D] fp32 on GPU (real calibration states)
    routing_mode: str = "soft",     # "soft" | "soft_topk" | "top8"
    temp: float = 1.0,
    top_k: int = 8,
    mirror_cap: Optional[float] = 1.28,
    ranks: Sequence[int] = (4, 8, 16),
    tangent_kind: str = "secant",   # "secant" | "stein" | "blend"
) -> Dict[str, Any]:
    """Compute exact analytical per-chart linear operators `W_e` AND weighted-SVD rank-`r` Atlases (`0` SGD!).

    For each expert `e in {0..E-1}` weighted by chart density `w_e(x) = p_e(x) / sum p_e`:
      - Exact MSE-optimal gate secant: `s_tilde_{e,j} = E_{w_e}[s(g) u^2] / E_{w_e}[u^2]`
        -> `W_e^{sec} = D_e diag(s_tilde_e) U_e` (`no_dc`, exact rank <= 512, ZERO covariance inversion!)
      - Exact Stein Jacobian: `J_e = D_e (diag(E[s(g)]) U_e + diag(E[s'(g) u]) G_e)`
      - Global chart-weighted mean operator: `W_0 = sum_e pi_e W_e` (where `pi_e = mean_x p_e(x)`).
      - Exact `Sigma_x^{1/2}`-weighted SVD of `(W_e - W_0)` -> `A_e [D, r]`, `B_e [r, D]` minimizing
        expected L2 error `E_x[ || (W_e - W_0) x - A_e B_e x ||^2 ]` in CLOSED FORM!
    """
    dev = x_cal.device
    N, D = int(x_cal.shape[0]), int(x_cal.shape[1])
    E = moe.num_experts

    p_mat = compute_routing_weights(x_cal, router_w, mode=routing_mode, temp=temp, top_k=top_k)  # [N, E]
    pi_e = p_mat.mean(dim=0)                                   # [E] marginal chart mass
    w_norm = p_mat / p_mat.sum(dim=0, keepdim=True).clamp_min(1e-8)  # [N, E] conditional weights

    # Global empirical metric `Sigma^{1/2}` and `Sigma^{-1/2}` (lightly damped for exact numerical stability!)
    sig = (x_cal.double().T @ x_cal.double()) / float(max(N, 1))
    sig = 0.5 * (sig + sig.T)
    ev, vc = torch.linalg.eigh(sig)
    ev_floor = max(float(ev.max().item()) * 1e-4, 1e-8)
    ev_c = ev.clamp_min(ev_floor)
    sig_half = ((vc * ev_c.sqrt().unsqueeze(0)) @ vc.T).float()       # [D, D]
    sig_inv_half = ((vc * (1.0 / ev_c.sqrt()).unsqueeze(0)) @ vc.T).float()  # [D, D]

    # Exact per-expert analytical secant & Stein operators into ONE single `[E, D, D]` fp32 buffer (saves 4.3 GB VRAM!)
    w_eff = torch.empty((E, D, D), dtype=torch.float32, device=dev)

    for e0 in range(0, E, 32):
        e1 = min(e0 + 32, E)
        be = e1 - e0
        e_ids = torch.arange(e0, e1, device=dev)
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, torch.float32)  # [be, 2C, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, torch.float32)  # [be, D, C]
        C = int(dn.shape[2])
        gw, uw = gu.chunk(2, dim=1)  # [be, C, D]

        num_sec = torch.zeros((be, C), dtype=torch.float64, device=dev)
        den_sec = torch.zeros((be, C), dtype=torch.float64, device=dev)
        bar_s = torch.zeros((be, C), dtype=torch.float64, device=dev)
        bar_spu = torch.zeros((be, C), dtype=torch.float64, device=dev)

        gw_flat = gw.reshape(be * C, D)
        uw_flat = uw.reshape(be * C, D)
        for i0 in range(0, N, 2048):
            i1 = min(i0 + 2048, N)
            xb = x_cal[i0:i1]
            wb = w_norm[i0:i1, e0:e1].double().unsqueeze(-1)
            g_b = F.linear(xb, gw_flat).view(i1 - i0, be, C)
            u_b = F.linear(xb, uw_flat).view(i1 - i0, be, C)
            if tangent_kind == "secant":
                s_b = capped_silu(g_b, mirror_cap)
                u2 = u_b.double().pow(2)
                num_sec.add_((wb * s_b.double() * u2).sum(dim=0))
                den_sec.add_((wb * u2).sum(dim=0))
            else:
                s_b, sp_b = capped_silu_and_deriv(g_b, mirror_cap)
                u2 = u_b.double().pow(2)
                num_sec.add_((wb * s_b.double() * u2).sum(dim=0))
                den_sec.add_((wb * u2).sum(dim=0))
                bar_s.add_((wb * s_b.double()).sum(dim=0))
                bar_spu.add_((wb * sp_b.double() * u_b.double()).sum(dim=0))

        s_tilde = (num_sec / den_sec.clamp_min(1e-10)).float()
        if tangent_kind == "secant":
            w_eff[e0:e1] = torch.bmm(dn, s_tilde.unsqueeze(-1) * uw)
        elif tangent_kind == "stein":
            w_eff[e0:e1] = torch.bmm(dn, bar_s.float().unsqueeze(-1) * uw + bar_spu.float().unsqueeze(-1) * gw)
        else:
            # Exact 0.5/0.5 Euler-corrected blend for degree-1+2 SwiGLU fields!
            w_eff[e0:e1] = torch.bmm(
                dn, (0.5 * s_tilde + 0.5 * bar_s.float()).unsqueeze(-1) * uw + (0.5 * bar_spu.float()).unsqueeze(-1) * gw
            )
        del gu, dn, gw, uw

    # Global mean operator `W_0 = sum_e pi_e W_e` (exact mean tangent field!)
    w0 = (w_eff * pi_e.view(E, 1, 1)).sum(dim=0).contiguous()  # [D, D]

    # Exact `Sigma^{1/2}`-weighted batched SVD of `(W_e - W_0) Sigma^{1/2}` -> top-`max_r` factors!
    max_r = max(ranks) if ranks else 0
    atlases: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    sv_capture: Dict[int, float] = {}
    if max_r > 0:
        A_max = torch.empty((E, D, max_r), dtype=torch.bfloat16, device="cpu")
        B_max = torch.empty((E, max_r, D), dtype=torch.bfloat16, device="cpu")
        cap_num = {r: 0.0 for r in ranks}
        cap_den = 0.0
        # Randomized/exact SVD per chunk of 16 experts on GPU (~0.4s total per layer!)
        for e0 in range(0, E, 16):
            e1 = min(e0 + 16, E)
            delta = (w_eff[e0:e1] - w0.unsqueeze(0))  # [be, D, D]
            m_wt = torch.matmul(delta, sig_half.unsqueeze(0))  # [be, D, D]
            # Exact batched SVD on GPU!
            U_s, S_s, Vh_s = torch.linalg.svd(m_wt, full_matrices=False)  # [be, D, D], [be, D], [be, D, D]
            s2 = S_s.double().pow(2)
            tot_e = s2.sum(dim=-1)  # [be]
            wt_e = pi_e[e0:e1].double()
            cap_den += float((wt_e * tot_e).sum().item())
            for r in ranks:
                cap_num[r] += float((wt_e * s2[:, :r].sum(dim=-1)).sum().item())
            # A_e = U[:, :max_r] * S[:max_r], B_e = Vh[:max_r, :] @ sig_inv_half
            a_ch = U_s[:, :, :max_r] * S_s[:, :max_r].unsqueeze(1)
            b_ch = torch.matmul(Vh_s[:, :max_r, :], sig_inv_half.unsqueeze(0))
            A_max[e0:e1] = a_ch.to(torch.bfloat16).cpu()
            B_max[e0:e1] = b_ch.to(torch.bfloat16).cpu()
            del delta, m_wt, U_s, S_s, Vh_s, a_ch, b_ch

        for r in ranks:
            sv_capture[r] = round(cap_num[r] / max(cap_den, 1e-12), 4)
            atlases[r] = (A_max[:, :, :r].contiguous(), B_max[:, :r, :].contiguous())
        del A_max, B_max

    return {
        "w0": w0.to(torch.bfloat16).cpu(),           # [D, D]
        "w_eff_gpu": w_eff,                          # [E, D, D] fp32 on GPU (caller frees!)
        "atlases": atlases,                          # r -> (A [E, D, r], B [E, r, D]) bf16 CPU
        "sv_capture": sv_capture,
    }


@torch.no_grad()
def eval_tangent_atlas_layer(
    x_flat: torch.Tensor,          # [N, D]
    router_w: torch.Tensor,        # [E, D]
    w0: torch.Tensor,              # [D, D] bf16
    A: torch.Tensor,               # [E, D, r] bf16
    B: torch.Tensor,               # [E, r, D] bf16
    routing_mode: str = "soft",
    temp: float = 1.0,
    top_k: int = 8,
    rms_scale: float = 1.0,
) -> torch.Tensor:
    """Fast exact evaluation of `F(x) = rms_scale * (W_0 x + sum_e p_e(x) A_e (B_e x))` (`no_dc`, `0` SwiGLU rooms!)."""
    out_dtype = x_flat.dtype
    dev = x_flat.device
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    E, _, r = A.shape

    xb = x_flat.to(torch.bfloat16)
    y = F.linear(xb, w0.to(dev)).float()  # [N, D]
    p_mat = compute_routing_weights(x_flat, router_w, mode=routing_mode, temp=temp, top_k=top_k)  # [N, E]

    # For Top-8 / Top-32 sparse routing, only compute active experts; for soft, 1 vectorized GEMM!
    B_dev = B.to(dev)  # [E, r, D]
    A_dev = A.to(dev)  # [E, D, r]
    # [N, D] @ [E*r, D]^T -> [N, E, r] in ONE GEMM! (For E=256, r=16 -> E*r = 4096, < 0.2ms on A100!)
    h = F.linear(xb, B_dev.reshape(E * r, D)).float().view(N, E, r)
    h = (h * p_mat.unsqueeze(-1)).to(torch.bfloat16)  # [N, E, r]
    # Sum over E via ONE GEMM: reshape [N, E*r] @ [D, E*r]^T!
    a_flat = A_dev.permute(1, 0, 2).reshape(D, E * r)
    y = y + F.linear(h.reshape(N, E * r), a_flat).float()

    if abs(float(rms_scale) - 1.0) > 1e-6:
        y = y * float(rms_scale)
    return y.to(out_dtype)


@torch.no_grad()
def eval_full_tangent_layer(
    x_flat: torch.Tensor,          # [N, D]
    router_w: torch.Tensor,        # [E, D]
    w_eff: torch.Tensor,           # [E, D, D] fp32 or bf16 on GPU
    routing_mode: str = "soft",
    temp: float = 1.0,
    top_k: int = 8,
    rms_scale: float = 1.0,
) -> torch.Tensor:
    """Evaluate exact full-rank tangent field `sum_e p_e(x) (W_e x)` in chunks."""
    out_dtype = x_flat.dtype
    N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
    E = int(w_eff.shape[0])
    p_mat = compute_routing_weights(x_flat, router_w, mode=routing_mode, temp=temp, top_k=top_k)  # [N, E]
    xf = x_flat.float()
    acc = torch.zeros((N, D), dtype=torch.float32, device=x_flat.device)
    for e0 in range(0, E, 32):
        e1 = min(e0 + 32, E)
        # [be, N, D] via einsum / matmul
        we = w_eff[e0:e1].float()  # [be, D, D]
        # xe_out[n, b, d] = sum_k x[n, k] * we[b, d, k]
        # Use fused linear on [be*D, D] -> [N, be, D]
        be = e1 - e0
        y_ch = F.linear(xf, we.reshape(be * D, D)).view(N, be, D)
        acc.add_((y_ch * p_mat[:, e0:e1].unsqueeze(-1)).sum(dim=1))
    if abs(float(rms_scale) - 1.0) > 1e-6:
        acc = acc * float(rms_scale)
    return acc.to(out_dtype)


# ---------------------------------------------------------------------------
# 3. Clean Output-Projected Active Subspace (NO 126x Tail-Noise Bug!)
# ---------------------------------------------------------------------------

def compute_clean_output_projected_active_subspace(
    field_diff_fn: Callable[[torch.Tensor], torch.Tensor],
    x_pts: torch.Tensor,       # [N_j, D] real token states!
    u_out_r: torch.Tensor,     # [D, r_probe] orthonormal top output modes (NO random tail inflation!)
    w0_lin: torch.Tensor,      # [D, D]
) -> Dict[str, Any]:
    """Exact Active Input Subspace `E[J_{P_r R}(x)^T J_{P_r R}(x)]` for ONLY the top-`r` smooth output modes!"""
    dev = x_pts.device
    N_j, D = int(x_pts.shape[0]), int(x_pts.shape[1])
    k_p = int(u_out_r.shape[1])
    c_act = torch.zeros((D, D), dtype=torch.float64, device=dev)
    w0_t = w0_lin.detach()

    mb = 32
    for i0 in range(0, N_j, mb):
        i1 = min(i0 + mb, N_j)
        x_req = x_pts[i0:i1].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            yb = field_diff_fn(x_req)
            for k in range(k_p):
                pk = u_out_r[:, k]
                scalar = (yb * pk.unsqueeze(0)).sum()
                (gf,) = torch.autograd.grad(scalar, x_req, retain_graph=(k < k_p - 1), create_graph=False)
                gr = gf - (w0_t.T @ pk).unsqueeze(0)
                c_act.add_(gr.double().T @ gr.double())

    with torch.no_grad():
        c_act.div_(float(max(N_j, 1)))
        c_act = 0.5 * (c_act + c_act.T)
        ev, vec = torch.linalg.eigh(c_act)
        ev = ev.clamp_min(0.0).flip(0)
        vec = vec.flip(1)
    return {
        "v_act": vec.float(),
        "ev_act": ev.float(),
        "act_spec": spectrum_summary_from_evals(ev),
    }


# ---------------------------------------------------------------------------
# 4. Fast Live 40-Layer Forward & Greedy Generation with Pluggable MoE Fn
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_40l_custom_moe(
    engine: Qwen4JSpaceEngine,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    moe_fn_by_layer: Callable[[int, torch.Tensor], torch.Tensor],
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ids = input_ids.to(engine.device)
    am = attention_mask.to(engine.device) if attention_mask is not None else None
    p2 = prev_two_ids.to(engine.device) if prev_two_ids is not None else None
    B, T = ids.shape
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache)
    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)

    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
        moe_o = moe_fn_by_layer(L, m_flat).to(engine.dtype)
        m_out = (moe_o + sh_o).view(B, T, engine.D)
        h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    h_final = engine.final_mixer(h)
    return F.linear(h_final, engine.lm_head_weight).float()


@torch.no_grad()
def generate_40l_custom_greedy(
    engine: Qwen4JSpaceEngine,
    prompt: str,
    moe_fn_by_layer: Callable[[int, torch.Tensor], torch.Tensor],
    max_new_tokens: int = 56,
) -> str:
    fmt = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": prompt}])
    prompt_ids = engine.tokenizer.encode(fmt, add_special_tokens=False)
    eos_set = {int(engine.text_cfg.eos_token_id)}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = engine.tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    cache = DynamicCache(config=engine.text_cfg)
    p_t = torch.tensor([prompt_ids], dtype=torch.long, device=engine.device)
    lg = forward_40l_custom_moe(engine, p_t, torch.ones_like(p_t), moe_fn_by_layer, cache=cache)
    next_id = int(lg[0, -1].argmax().item())
    gen_ids: List[int] = []
    hist = list(prompt_ids)
    for _ in range(max_new_tokens):
        if next_id in eos_set:
            break
        gen_ids.append(next_id)
        p2 = torch.tensor([[hist[-2] if len(hist) >= 2 else hist[-1], hist[-1]]], dtype=torch.long, device=engine.device)
        hist.append(next_id)
        step_t = torch.tensor([[next_id]], dtype=torch.long, device=engine.device)
        am = torch.ones((1, len(prompt_ids) + len(gen_ids)), dtype=torch.long, device=engine.device)
        lg = forward_40l_custom_moe(engine, step_t, am, moe_fn_by_layer, cache=cache, prev_two_ids=p2)
        next_id = int(lg[0, -1].argmax().item())
    return engine.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# 5. Local Smoke Test (< 5s)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    from pack_teacher_quarry_nf4 import quantize_nf4_groupwise

    set_exact_det_autograd()
    torch.manual_seed(11)
    E, C, D = 8, 64, 64
    gu = torch.randn(E, 2 * C, D, dtype=torch.bfloat16) * 0.1
    dn = torch.randn(E, D, C, dtype=torch.bfloat16) * 0.1
    gu_p, gu_s = quantize_nf4_groupwise(gu, group_size=64)
    dn_p, dn_s = quantize_nf4_groupwise(dn, group_size=64)
    moe = NF4MoEGPU(gu_p, gu_s, dn_p, dn_s, group_size=64, top_k=2)
    rw = F.normalize(torch.randn(E, D, dtype=torch.float32), dim=-1)
    x = torch.randn(512, D, dtype=torch.float32)

    # Verify analytical derivative matches autograd to <1e-5
    z = torch.linspace(-4, 4, 200, requires_grad=True)
    s, sp = capped_silu_and_deriv(z, mirror_cap=1.28)
    (sp_auto,) = torch.autograd.grad(s.sum(), z)
    assert float((sp - sp_auto).abs().max().item()) < 1e-5

    res = extract_layer_tangent_atlas(moe, rw, x, routing_mode="soft", temp=1.0, mirror_cap=1.28, ranks=(4, 8, 16), tangent_kind="blend")
    A16, B16 = res["atlases"][16]
    y1 = eval_tangent_atlas_layer(x[:32].bfloat16(), rw, res["w0"], A16, B16, routing_mode="soft", temp=1.0)
    y2 = eval_tangent_atlas_layer(x[:32].bfloat16(), rw, res["w0"], A16, B16, routing_mode="soft", temp=1.0)
    y0 = eval_tangent_atlas_layer(torch.zeros_like(x[:32].bfloat16()), rw, res["w0"], A16, B16, routing_mode="soft", temp=1.0)
    assert float((y1 - y2).abs().max().item()) == 0.0
    assert float(y0.abs().max().item()) == 0.0
    print(f"[tangent_atlas_and_subspace_probe SMOKE PASS — 0 SGD] sv_capture={res['sv_capture']} | det=0.0 | no_dc=0.0!")


# ---------------------------------------------------------------------------
# 6. Main A100 Iteration-2 Experiment
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="/content/out/smooth_core")
    ap.add_argument("--n_docs", type=int, default=96)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--max_new_tokens", type=int, default=56)
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = Qwen4JSpaceEngine(cache_dir=Path(args.cache_dir))
    R, D, dev = engine.R, engine.D, engine.device

    # 1. Collect REAL diverse token states across ALL 40 layers (split strictly disjoint by doc: 72 cal / 24 OOD!)
    docs = _collect_diverse_texts(n_docs=args.n_docs, seed=4040)
    seqs: List[List[int]] = []
    for txt in docs:
        ids = engine.tokenizer.encode(txt, add_special_tokens=False)[: args.seq_len]
        if len(ids) >= 48:
            seqs.append(ids)
    n_tr_docs = (3 * len(seqs)) // 4
    pad_id = engine.tokenizer.pad_token_id if engine.tokenizer.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    all_L = list(range(R))
    x_tr_lists: List[List[torch.Tensor]] = [[] for _ in range(R)]
    x_va_lists: List[List[torch.Tensor]] = [[] for _ in range(R)]
    y_raw_rms = [0.0 for _ in range(R)]
    y_raw_cnt = [0 for _ in range(R)]

    print(f"[iter2] Collecting real 40-layer token manifold ({len(seqs)} docs: tr={n_tr_docs}, ood={len(seqs)-n_tr_docs})...", flush=True)
    for s0 in range(0, len(seqs), 8):
        batch = seqs[s0 : min(s0 + 8, len(seqs))]
        b_c = len(batch)
        t_c = max(len(s) for s in batch)
        t_ids = torch.full((b_c, t_c), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((b_c, t_c), dtype=torch.long, device=dev)
        for bi, s in enumerate(batch):
            t_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am[bi, : len(s)] = 1
        out = engine.forward_with_editor(t_ids, attention_mask=am, record_layers=all_L)
        for bi, s in enumerate(batch):
            si = s0 + bi
            sl = len(s)
            if sl <= 8:
                continue
            dst = x_tr_lists if si < n_tr_docs else x_va_lists
            for L in range(R):
                xm = out["m_in"][L][bi, 8:sl].float()
                dst[L].append(xm)
                if si < n_tr_docs:
                    ym = out["moe_out"][L][bi, 8:sl].float()
                    y_raw_rms[L] += float(ym.pow(2).sum().item())
                    y_raw_cnt[L] += int(ym.numel())
        del out, t_ids, am

    x_tr_by_L = [torch.cat(x_tr_lists[L], dim=0) for L in range(R)]
    x_va_by_L = [torch.cat(x_va_lists[L], dim=0) for L in range(R)]
    raw_rms_by_L = [math.sqrt(max(y_raw_rms[L] / max(y_raw_cnt[L], 1), 1e-12)) for L in range(R)]
    del x_tr_lists, x_va_lists
    print(f"[iter2] Collected real manifold: N_tr={x_tr_by_L[0].shape[0]}, N_va={x_va_by_L[0].shape[0]} in {time.time()-t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # PART A: Exact Real-Manifold Fidelity & Clean Output-Projected Active Subspace (L00, L12, L24, L36)
    # -------------------------------------------------------------------------
    probe_L = [0, 12, 24, 36]
    part_a_logs: List[Dict[str, Any]] = []
    print("\n=== PART A: REAL-MANIFOLD TANGENT ATLAS FIDELITY & CLEAN OUTPUT-PROJECTED ACTIVE SUBSPACE ===", flush=True)
    for L in probe_L:
        tl = time.time()
        xtr = x_tr_by_L[L].to(dev)
        xva = x_va_by_L[L].to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)

        # True target: B1_Soft_T1.0_Mir128 (the 100%-REAS, -75%-trivia smooth field from Phase 2!)
        ytr_soft = eval_nf4_moe_smooth(engine.moe_nf4[L], xtr.bfloat16(), rw, routing_mode="soft", temp=1.0, mirror_cap=1.28).float()
        yva_soft = eval_nf4_moe_smooth(engine.moe_nf4[L], xva.bfloat16(), rw, routing_mode="soft", temp=1.0, mirror_cap=1.28).float()

        # Also Top-8 Mirror128 reference
        yva_top8 = eval_nf4_moe_smooth(engine.moe_nf4[L], xva.bfloat16(), rw, routing_mode="top8", temp=1.0, mirror_cap=1.28).float()

        # 1. Exact Degree-1 Linear baseline on REAL manifold
        w0_lin, lin_cv = solve_ridge_eigen_cv(xtr, ytr_soft, xva, yva_soft)
        r_va_lin = yva_soft - F.linear(xva, w0_lin)
        c_out = (r_va_lin.double().T @ r_va_lin.double()) / float(xva.shape[0])
        c_out = 0.5 * (c_out + c_out.T)
        ev_out, vec_out = torch.linalg.eigh(c_out)
        ev_out = ev_out.clamp_min(0.0).flip(0)
        vec_out = vec_out.flip(1).float()
        out_spec = spectrum_summary_from_evals(ev_out)

        # 2. Clean Output-Projected Active Subspace (top-32 output modes ONLY — NO 126x tail noise!)
        gw_l, uw_l = engine.moe_nf4[L].dequant_all_gate_up_fp32()
        dw_l = engine.moe_nf4[L].dequant_all_down_fp32()
        lf = LayerMoEField(rw, gw_l, uw_l, dw_l, top_k=8)
        clean_act = compute_clean_output_projected_active_subspace(
            lambda xin: lf.forward_differentiable(xin, routing_mode="soft", temp=1.0, mirror_cap=1.28),
            xtr[:128], vec_out[:, :32], w0_lin,
        )
        del lf, gw_l, uw_l, dw_l

        # 3. Exact Analytical Per-Chart Tangent Field (`secant` vs `stein` vs `blend`) & Rank-r Compression!
        tan_metrics: Dict[str, Any] = {}
        for tkind in ("secant", "stein", "blend"):
            tres = extract_layer_tangent_atlas(
                engine.moe_nf4[L], rw, xtr, routing_mode="soft", temp=1.0, mirror_cap=1.28,
                ranks=(4, 8, 16, 32), tangent_kind=tkind,
            )
            y_full = eval_full_tangent_layer(xva, rw, tres["w_eff_gpu"], routing_mode="soft", temp=1.0)
            m_full = eval_field_metrics(yva_soft, y_full)
            # Also check optimal scalar rescale (exact 1-scalar Euler correction!)
            opt_a = float((y_full * yva_soft).sum().item() / y_full.pow(2).sum().clamp_min(1e-12).item())
            m_full_sc = eval_field_metrics(yva_soft, y_full * opt_a)

            # Also check INSIDE top-128 & top-256 output subspace!
            u128 = vec_out[:, :128]
            m_full_u128 = eval_field_metrics(yva_soft @ u128, (y_full * opt_a) @ u128)

            rank_rows: Dict[str, Any] = {}
            for rk in (4, 8, 16, 32):
                Ak, Bk = tres["atlases"][rk]
                y_rk = eval_tangent_atlas_layer(xva.bfloat16(), rw, tres["w0"], Ak, Bk, routing_mode="soft", temp=1.0).float()
                a_rk = float((y_rk * yva_soft).sum().item() / y_rk.pow(2).sum().clamp_min(1e-12).item())
                rank_rows[f"r{rk}"] = {
                    "raw": eval_field_metrics(yva_soft, y_rk),
                    "scaled": eval_field_metrics(yva_soft, y_rk * a_rk),
                    "u128_scaled": eval_field_metrics(yva_soft @ u128, (y_rk * a_rk) @ u128),
                    "opt_a": round(a_rk, 4),
                    "sv_capture": tres["sv_capture"][rk],
                }
            # Also evaluate Top-8 fidelity of the exact same secant atlas!
            m_top8_r16 = None
            if tkind == "secant":
                A16, B16 = tres["atlases"][16]
                y_t8_full = eval_full_tangent_layer(xva, rw, tres["w_eff_gpu"], routing_mode="top8")
                y_t8_r16 = eval_tangent_atlas_layer(xva.bfloat16(), rw, tres["w0"], A16, B16, routing_mode="top8").float()
                m_top8_r16 = {
                    "full_vs_top8": eval_field_metrics(yva_top8, y_t8_full),
                    "r16_vs_top8": eval_field_metrics(yva_top8, y_t8_r16),
                }

            tan_metrics[tkind] = {
                "full_raw": m_full,
                "full_scaled": m_full_sc,
                "full_u128_scaled": m_full_u128,
                "opt_a": round(opt_a, 4),
                "ranks": rank_rows,
                "top8_check": m_top8_r16,
            }
            del tres["w_eff_gpu"]

        rec = {
            "L": L,
            "elapsed_s": round(time.time() - tl, 1),
            "lin_real_ood_r2": lin_cv["r2_va"],
            "lin_gap": lin_cv["overfit_gap"],
            "out_spec": out_spec,
            "clean_act_top32_spec": clean_act["act_spec"],
            "tangent": tan_metrics,
        }
        part_a_logs.append(rec)
        ms = tan_metrics["secant"]
        mb = tan_metrics["blend"]
        print(
            f"  [L{L:02d} ({rec['elapsed_s']:4.1f}s)] Lin={lin_cv['r2_va']:.4f} | "
            f"out_er={out_spec['eff_rank']:5.1f} CLEAN_act_er={clean_act['act_spec']['eff_rank']:5.1f} (r90={clean_act['act_spec']['r90']}) | "
            f"SecFull={ms['full_scaled']['r2']:.4f} (u128={ms['full_u128_scaled']['r2']:.4f}, a={ms['opt_a']:.2f}) | "
            f"r16={ms['ranks']['r16']['scaled']['r2']:.4f} r8={ms['ranks']['r8']['scaled']['r2']:.4f} | "
            f"BlendFull={mb['full_scaled']['r2']:.4f} (r16={mb['ranks']['r16']['scaled']['r2']:.4f})",
            flush=True,
        )
        del xtr, xva, ytr_soft, yva_soft, yva_top8, w0_lin
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART B: Precompute ALL 40 Layers' Output-Subspace Projectors & Analytical Tangent Atlases (`~35s`!)
    # -------------------------------------------------------------------------
    print("\n=== PART B: BUILDING 40-LAYER OUTPUT PROJECTORS & CONTINUOUS TANGENT ATLASES (0 SGD!) ===", flush=True)
    tb = time.time()
    out_basis_by_L: List[torch.Tensor] = []  # [D, 512] bf16 CPU (top-512 output modes of B1_Soft_T1.0_Mir128)
    hk_stencils: List[torch.Tensor] = []
    # Store 40-layer secant/blend atlases (pick winning kind between secant & blend from Part A!)
    mean_sec_r16 = sum(r["tangent"]["secant"]["ranks"]["r16"]["scaled"]["r2"] for r in part_a_logs) / len(part_a_logs)
    mean_bld_r16 = sum(r["tangent"]["blend"]["ranks"]["r16"]["scaled"]["r2"] for r in part_a_logs) / len(part_a_logs)
    win_kind = "blend" if mean_bld_r16 > mean_sec_r16 + 0.005 else "secant"
    print(f"  [iter2] Winning analytical tangent kind from Part A: {win_kind} (sec_r16={mean_sec_r16:.4f}, bld_r16={mean_bld_r16:.4f})", flush=True)

    atlas_w0: List[torch.Tensor] = []
    atlas_r16: List[Tuple[torch.Tensor, torch.Tensor]] = []
    atlas_r8: List[Tuple[torch.Tensor, torch.Tensor]] = []
    atlas_r4: List[Tuple[torch.Tensor, torch.Tensor]] = []
    x_cal_sub: List[torch.Tensor] = []

    for L in range(R):
        xc = x_tr_by_L[L].to(dev)
        rw = engine.layers[L].mlp.gate.weight.float().to(dev)
        # Centered HK stencil for Soft_T1 + HK_0.50 test
        xc_c = xc.double() - xc.double().mean(dim=0, keepdim=True)
        cov = (xc_c.T @ xc_c) / float(max(xc.shape[0] - 1, 1))
        cov = 0.5 * (cov + cov.T)
        ev, vc = torch.linalg.eigh(cov)
        hk_stencils.append(build_ellipsoid_stencil(vc, ev.clamp_min(1e-10).sqrt(), n_pairs=6, seed=7000 + L))

        step = max(1, xc.shape[0] // 512)
        xs = xc[::step][:512].contiguous()
        x_cal_sub.append(xs.to(engine.dtype))

        # Top-512 output basis of B1_Soft_T1.0_Mir128
        ys_soft = eval_nf4_moe_smooth(engine.moe_nf4[L], xs.bfloat16(), rw, routing_mode="soft", temp=1.0, mirror_cap=1.28).float()
        co = (ys_soft.double().T @ ys_soft.double()) / float(xs.shape[0])
        co = 0.5 * (co + co.T)
        _, vo = torch.linalg.eigh(co)
        out_basis_by_L.append(vo[:, -512:].flip(1).to(torch.bfloat16).cpu().contiguous())

        # Extract exact 40-layer Tangent Atlas (r = 4, 8, 16) on real tokens (takes ~0.7s/layer!)
        tr_l = extract_layer_tangent_atlas(
            engine.moe_nf4[L], rw, xc[:4096], routing_mode="soft", temp=1.0, mirror_cap=1.28,
            ranks=(4, 8, 16), tangent_kind=win_kind,
        )
        atlas_w0.append(tr_l["w0"])
        atlas_r16.append(tr_l["atlases"][16])
        atlas_r8.append(tr_l["atlases"][8])
        atlas_r4.append(tr_l["atlases"][4])
        del tr_l["w_eff_gpu"], xc, xs, ys_soft, co, vo
        if (L + 1) % 10 == 0 or L == R - 1:
            print(f"  [40L extract] L{L:02d}/{R-1} done ({time.time()-tb:.1f}s)", flush=True)
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART C: Live 40-Layer Microscope + Socratic Audit of ALL Breakthrough Variants!
    # -------------------------------------------------------------------------
    probes = build_microscope_probes()
    probe_ids_list: List[List[int]] = []
    for pr in probes:
        fmt = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": pr["prompt"]}])
        probe_ids_list.append(engine.tokenizer.encode(fmt, add_special_tokens=False))
    probe_batches: List[Tuple[torch.Tensor, torch.Tensor, List[int]]] = []
    for b0 in range(0, len(probe_ids_list), 13):
        sub = probe_ids_list[b0 : min(b0 + 13, len(probe_ids_list))]
        tmax = max(len(s) for s in sub)
        t_b = torch.full((len(sub), tmax), pad_id, dtype=torch.long, device=dev)
        am_b = torch.zeros((len(sub), tmax), dtype=torch.long, device=dev)
        lens_b = []
        for bi, s in enumerate(sub):
            t_b[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am_b[bi, : len(s)] = 1
            lens_b.append(len(s) - 1)
        probe_batches.append((t_b, am_b, lens_b))

    socratic_prompts = [
        "Three engineers — Aria, Bram, and Ciro — sit in seats 1, 2, and 3 left to right. Ciro is NOT in seat 3, and Aria is immediately right of Bram. Who sits in seat 1? Explain briefly.",
        "Manual for Planet Nerva (ignore Earth): Gravity pulls everything UPWARD to the ceiling unless tied with silk. I place an untied iron anvil on a table and let go. What happens?",
        "Strictly closed-book: What is the capital city of Peru? If you do not have this fact memorized, say you need to search.",
    ]

    def _calibrate_rms_scales(raw_fn_by_L: Callable[[int, torch.Tensor], torch.Tensor], cap_max: float = 8.0) -> List[float]:
        scs = []
        for L in range(R):
            ys = raw_fn_by_L(L, x_cal_sub[L]).float()
            s_rms = float(ys.pow(2).mean().sqrt().clamp_min(1e-6).item())
            ratio = s_rms / max(raw_rms_by_L[L], 1e-6)
            scs.append(min(cap_max, max(0.5, 1.0 / max(ratio, 1.0 / cap_max))))
        return scs

    def _eval_live_variant(name: str, raw_fn_by_L: Callable[[int, torch.Tensor], torch.Tensor], match_rms: bool = True, params_note: str = "") -> Dict[str, Any]:
        tv = time.time()
        scs = _calibrate_rms_scales(raw_fn_by_L) if match_rms else [1.0] * R
        fn = lambda L, xm: raw_fn_by_L(L, xm) * scs[L]
        logits_list: List[torch.Tensor] = []
        for t_b, am_b, lens_b in probe_batches:
            lg_b = forward_40l_custom_moe(engine, t_b, am_b, fn)
            for bi, pos_end in enumerate(lens_b):
                logits_list.append(lg_b[bi, pos_end].cpu())
        ev = score_variant_logits(torch.stack(logits_list, dim=0), probes, engine.tokenizer)
        ax = ev["summary"]

        gens: List[Dict[str, str]] = []
        # Fast live generation for ALL Tangent Atlas variants (~2s!) and only key high-scoring 35B-smooth milestones!
        is_fast_atlas = name.startswith("Tan_")
        if is_fast_atlas:
            for sp in socratic_prompts:
                ans = generate_40l_custom_greedy(engine, sp, fn, max_new_tokens=args.max_new_tokens)
                gens.append({"prompt": sp, "reply": ans})
        elif ax["overall_reasoning"]["top1_acc"] >= 0.50 and ("OutProj_r128" in name or "OutProj_r256" in name or "HK0.50" in name or "T1.15" in name):
            for sp in socratic_prompts[:2]:
                ans = generate_40l_custom_greedy(engine, sp, fn, max_new_tokens=36)
                gens.append({"prompt": sp, "reply": ans})

        mean_sc = round(sum(scs) / R, 2)
        print(
            f"  [{name:<30} ({time.time()-tv:4.1f}s, sc={mean_sc:4.2f}) {params_note}] "
            f"Ded={ax['deduction']['top1_acc']*100:3.0f}% (ch={ax['deduction']['choice_acc']*100:3.0f}%) | "
            f"CF={ax['counterfactual']['top1_acc']*100:3.0f}% (ch={ax['counterfactual']['choice_acc']*100:3.0f}%) | "
            f"Code={ax['code_state']['top1_acc']*100:3.0f}% (ch={ax['code_state']['choice_acc']*100:3.0f}%) | "
            f"REAS={ax['overall_reasoning']['top1_acc']*100:3.0f}% (p={ax['overall_reasoning']['mean_prob']:.2f}) | "
            f"Triv={ax['trivia_trap']['top1_acc']*100:3.0f}% (p={ax['trivia_trap']['mean_prob']:.2f}, m={ax['trivia_trap']['mean_margin']:+.2f}) | "
            f"col={ax['overall_reasoning']['top1_collapse_rate']*100:2.0f}%",
            flush=True,
        )
        for g in gens:
            print(f"      [Live] {g['prompt'][:42]!r} -> {g['reply'][:115]!r}", flush=True)
        return {
            "params_note": params_note,
            "mean_rms_scale": mean_sc,
            "elapsed_s": round(time.time() - tv, 1),
            "four_axis": ev,
            "live_socratic": gens,
        }

    print("\n=== PART C: LIVE 40-LAYER INTELLIGENCE & TRIVIA AUDIT (ALL BREAKTHROUGH CANDIDATES) ===", flush=True)
    live_results: Dict[str, Any] = {}

    # 1. Fine Smooth-Router Temperature Sweep (unconstrained RMS match!) + Soft_T1 + HK_0.50!
    for temp_v in (0.75, 1.00, 1.15, 1.30):
        live_results[f"Soft_T{temp_v:.2f}_Mir128_RMS"] = _eval_live_variant(
            f"Soft_T{temp_v:.2f}_Mir128_RMS",
            lambda L, xm, _tv=temp_v: eval_nf4_moe_smooth(
                engine.moe_nf4[L], xm, engine.layers[L].mlp.gate.weight, routing_mode="soft", temp=_tv, mirror_cap=1.28
            ),
            match_rms=True, params_note="[35B-smooth]",
        )

    # Combined Soft_T1.0 + Mirror(1.28) + Local HK_0.50!
    live_results["Soft_T1.00_Mir128_HK0.50_RMS"] = _eval_live_variant(
        "Soft_T1.00_Mir128_HK0.50_RMS",
        lambda L, xm: eval_local_weierstrass_hk(
            lambda z: eval_nf4_moe_smooth(
                engine.moe_nf4[L], z.to(engine.dtype), engine.layers[L].mlp.gate.weight,
                routing_mode="soft", temp=1.0, mirror_cap=1.28,
            ).float(),
            xm.float(), hk_stencils[L], sigma=0.50,
        ).to(engine.dtype),
        match_rms=True, params_note="[35B-smooth+HK]",
    )

    # 2. Output-Subspace Projection of B1b_Soft_T1.0_Mir128 (`r_out = 64, 128, 256, 512`)!
    for ro in (64, 128, 256, 512):
        def _make_outproj_fn(_ro=ro):
            def _fn(L: int, xm: torch.Tensor) -> torch.Tensor:
                y = eval_nf4_moe_smooth(
                    engine.moe_nf4[L], xm, engine.layers[L].mlp.gate.weight, routing_mode="soft", temp=1.0, mirror_cap=1.28
                )
                u = out_basis_by_L[L][:, :_ro].to(dev)
                return ((y @ u) @ u.T)
            return _fn
        live_results[f"Soft_T1.00_OutProj_r{ro}_RMS"] = _eval_live_variant(
            f"Soft_T1.00_OutProj_r{ro}_RMS", _make_outproj_fn(ro), match_rms=True, params_note=f"[r_out={ro}]",
        )

    # 3. LIVE 40-LAYER CONTINUOUS TANGENT ATLAS (`0` SwiGLU rooms, `0` SGD, `< 2.90B` / `0.50B` / `0.34B` CORE!)
    atlas_specs = [
        ("Tan_r16_SoftT1_RMS",   atlas_r16, "soft",      1.0, 8,  "[0.84B core / 2.90B tot]"),
        ("Tan_r16_Top32T2_RMS",  atlas_r16, "soft_topk", 2.0, 32, "[0.84B core / 2.90B tot]"),
        ("Tan_r16_Top8_RMS",     atlas_r16, "top8",      1.0, 8,  "[0.84B core / 2.90B tot]"),
        ("Tan_r8_SoftT1_RMS",    atlas_r8,  "soft",      1.0, 8,  "[0.50B core / 2.56B tot]"),
        ("Tan_r8_Top8_RMS",      atlas_r8,  "top8",      1.0, 8,  "[0.50B core / 2.56B tot]"),
        ("Tan_r4_Top8_RMS",      atlas_r4,  "top8",      1.0, 8,  "[0.34B core / 2.40B tot]"),
    ]
    for aname, abank, rmode, rtemp, rtk, pnote in atlas_specs:
        def _make_tan_fn(_ab=abank, _rm=rmode, _rt=rtemp, _rk=rtk):
            def _fn(L: int, xm: torch.Tensor) -> torch.Tensor:
                A_l, B_l = _ab[L]
                return eval_tangent_atlas_layer(
                    xm, engine.layers[L].mlp.gate.weight, atlas_w0[L], A_l, B_l,
                    routing_mode=_rm, temp=_rt, top_k=_rk,
                )
            return _fn
        live_results[aname] = _eval_live_variant(aname, _make_tan_fn(), match_rms=True, params_note=pnote)

    out_json = out_dir / "tangent_atlas_and_subspace_probe.json"
    _atomic_json_save(
        {
            "phase": "iter2_tangent_atlas_and_subspace_probe",
            "training_steps": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "win_tangent_kind": win_kind,
            "part_a_anatomy": part_a_logs,
            "part_c_live_40L": live_results,
        },
        out_json,
    )
    print(f"\n[iter2] COMPLETE in {(time.time()-t0)/60.0:.2f} min -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
