#!/usr/bin/env python3
"""ZT-Iter 2: Exact `Qwen4MoeTextGatedResidual` Zero-Text Geometry + `K_gauge` Rank-K Functional Collapse + Circuit-Metric Dual-Target X-Ray (`0` Text Tokens, `0` SGD!).

Built directly from ZT-Iter 1's two landmark discoveries:
  1. **Discovery 1 (`K_gauge` 5.8x–11.6x Functional Collapse in 0-Token Circuit Metric!):**
     Across all 256 experts with `0` text tokens, `G_circuit_antient` collapsed effective functional rank from
     `224.6 -> 30.6` (L15), `170.8 -> 14.7` (L20, `LOO_R2 = 0.749`!), and `195.2 -> 33.5` (L28).
     --> **TEST A (Exact Zero-Token `K_gauge` Rank-K Functional Projection):** Directly project all 256 experts onto
     their top-`K` (`K in {8, 16, 32, 64}`) 0-token functional consensus modes and measure exact `R²` on strictly
     unseen `ReasBody`, `ReasDecTok`, `SealedBody`, and `TrivBody` in BOTH Euclidean, `G_circuit_antient`, and empirical `J_mlp`!
  2. **Discovery 2 (Why ZT-Iter 1's `Z0..Z4` Failed `P3`):**
     - `Z0/Z1` used flat `gamma = 1.0` & `mu = 0` (killing the odd linear spine `W_0` of even-like `SwiGLU`!).
     - `Z2/Z3/Z4` climbed router peaks to `ent = 0.00..0.16` (1-hot delta spikes vs real `ent = 4.5–4.9`!).
     --> **TEST B (Exact `Qwen4MoeTextGatedResidual` Zero-Text Anisotropy + Weight-Mean Audit):**
     Uses the exact frozen `hc_norm [8192]` (`1 + w` in `[-0.37, +3.19]`) + `sigmoid(W_up SiLU(W_down h / 4))` gate,
     audits every 0-token frozen weight vector's alignment with `mu_real`, audits `G_circuit_antient` vs empirical `J_mlp`,
     and tests entropy-matched (`ent ~ 4.5`) `Z5_HC_Backbone` + `Z6_HC_WeightMean_FE` + exact `N = inf` Stein+GH11 `W_0`!
  3. **Discovery 3 (Shattering `L20` & `L28`'s `0.45` Wall):**
     Tests BOTH `T050_NoCap` AND `T125_Mir128` (`78%` REAS, `12%` trivia) AND zero-router `Pbar_Mir128` (`72%` REAS, `12%` trivia)
     inside `G_circuit_antient` vs flat Euclidean!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_smooth_oracle_xray import _dequant_chunks, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import NF4MoEGPU, set_exact_det_autograd  # noqa: E402
from pure_weight_space_and_zero_text_xray import solve_D_fast_cholesky_or_cv  # noqa: E402
from smooth_core_frontier_xray import capped_silu, solve_ridge_eigen_cv  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from weight_anchored_uniswiglu_and_block_router_xray import _eval_uniswiglu_chunks, capped_silu_and_deriv  # noqa: E402
from zt_iter1_dual_metric_physics_xray import (  # noqa: E402
    build_circuit_metrics,
    compute_gauge_invariant_functional_gram,
    eval_metric_r2,
    metric_sqrt,
    subspace_overlap,
)


def _gh_probabilist(n: int = 11) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    import numpy as np
    xs, ws = np.polynomial.hermite_e.hermegauss(n)
    ws = ws / math.sqrt(2.0 * math.pi)
    return tuple(float(v) for v in xs), tuple(float(v) for v in ws)


_GH11_NODES, _GH11_WEIGHTS = _gh_probabilist(11)


# ---------------------------------------------------------------------------
# 1. Exact Qwen4MoeTextGatedResidual (`mlp_hyper_connection`) Zero-Text Forward
# ---------------------------------------------------------------------------

@torch.no_grad()
def apply_exact_hc_gate(
    h4: torch.Tensor,          # [N, 4, D] 4-stream raw pre-norm state
    hc_norm_w: torch.Tensor,   # [4*D] raw weight (Qwen4 RMSNorm uses 1.0 + w!)
    w_down: torch.Tensor,      # [256, 4*D]
    w_up: torch.Tensor,        # [4*D, 256]
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact Qwen4 `Qwen4MoeTextGatedResidual` mapping `[N, 4, D] -> m_in [N, D]` (`0` text!)."""
    N, HC, D = int(h4.shape[0]), int(h4.shape[1]), int(h4.shape[2])
    # Per-stream group RMSNorm with (1.0 + weight) — exact Qwen4MoeTextRMSNorm!
    inv_rms = torch.rsqrt(h4.float().pow(2).mean(dim=-1, keepdim=True) + eps)  # [N, 4, 1]
    w_eff = (1.0 + hc_norm_w.float()).view(1, HC, D)
    h_norm = (h4.float() * inv_rms * w_eff).reshape(N, HC * D)
    gate = torch.sigmoid(F.linear(F.silu(F.linear(h_norm, w_down.float()) / float(HC)), w_up.float()))
    mixed = (gate.view(N, HC, D) * h_norm.view(N, HC, D)).mean(dim=1)
    return mixed.contiguous()


@torch.no_grad()
def sample_hc_zero_text_measures(
    w_L: Dict[str, Any],
    hc_L: Dict[str, torch.Tensor],
    embed_mu: torch.Tensor,
    embed_cov: torch.Tensor,
    n_samples: int,
    dev: torch.device,
    seed: int = 2001,
    router_temp: float = 0.50,
) -> Dict[str, torch.Tensor]:
    """Generate exact `Qwen4MoeTextGatedResidual`-gated ZERO-TEXT measures with non-zero weight mean & matched entropy!"""
    D = int(embed_mu.shape[0])
    rw = w_L["router_w"].to(dev).float()
    hc_nw = hc_L["hc_norm.weight"].to(dev).float()
    w_dn = hc_L["input_mix_weight_down.weight"].to(dev).float()
    w_up = hc_L["input_mix_weight_up.weight"].to(dev).float()

    # Upstream write covariance (0-token): Attn/DeltaNet out_proj + prev shared + embed!
    M_w = (
        w_L["M_write_attn"].to(dev).double()
        + 0.5 * w_L["M_write_sh_prev"].to(dev).double()
        + 0.5 * embed_cov.to(dev).double()
    )
    M_w = 0.5 * (M_w + M_w.T)
    ev_w, vc_w = torch.linalg.eigh(M_w)
    W_half = ((vc_w * ev_w.clamp_min(1e-6).sqrt().unsqueeze(0)) @ vc_w.T).float()

    gen = torch.Generator(device=dev).manual_seed(seed)

    # Z5a: 4-stream correlated BackboneWrite + embed_mu passed through EXACT frozen `mlp_hyper_connection`!
    # Notice: in Qwen4, streams 0..3 start as identical copies of `embed_tokens` and share a common residual trunk + per-stream innovations!
    common = torch.randn((n_samples, 1, D), generator=gen, device=dev) @ W_half + embed_mu.to(dev).float().view(1, 1, D) * 3.0
    innov = (torch.randn((n_samples, 4, D), generator=gen, device=dev) @ W_half) * 0.45
    h4_corr = common + innov
    Z5_hc = apply_exact_hc_gate(h4_corr, hc_nw, w_dn, w_up)

    # Z5b: Independent 4-stream BackboneWrite passed through EXACT frozen `mlp_hyper_connection`
    h4_ind = torch.randn((n_samples, 4, D), generator=gen, device=dev) @ W_half
    Z5_ind = apply_exact_hc_gate(h4_ind, hc_nw, w_dn, w_up)

    # Z6: Entropy-Calibrated Gentle Router Free-Energy on `Z5_hc` (just 2 tiny steps keeping `ent ~ 4.0–4.7`, NEVER 0.01!)
    x = Z5_hc.clone()
    base_rms = float(x.pow(2).mean().sqrt().clamp_min(1e-6).item())
    for _ in range(2):
        p = F.softmax(F.linear(x, rw) / float(router_temp), dim=-1)
        g_phi = p @ rw
        g_rms = g_phi.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        x = x + 0.06 * base_rms * (g_phi / g_rms)
        # Preserve exact `mlp_hyper_connection` per-sample RMS norm cleanly!
        cur_rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        x = x * (base_rms / cur_rms)
    Z6_fe_gentle = x.contiguous()

    return {
        "Z5_HC_CorrBackbone": Z5_hc,
        "Z5b_HC_IndepBackbone": Z5_ind,
        "Z6_HC_GentleFE": Z6_fe_gentle,
    }


# ---------------------------------------------------------------------------
# 2. Exact `N = inf` Analytical Stein + 11-Point Gauss-Hermite SwiGLU `W_0`
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_W0_exact_stein_gh11(
    chunks: List[Dict[str, torch.Tensor]],
    mu: torch.Tensor,
    Sigma: torch.Tensor,
    p_weights: torch.Tensor,
    scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = mu.device
    D = int(mu.shape[0])
    Sig = 0.5 * (Sigma.float() + Sigma.float().T)
    mu_f = mu.float()
    gh_z = torch.tensor(_GH11_NODES, dtype=torch.float32, device=dev)
    gh_w = torch.tensor(_GH11_WEIGHTS, dtype=torch.float32, device=dev)

    mean_y = torch.zeros((D,), dtype=torch.float64, device=dev)
    J_mean = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        G = ch["g_full"].reshape(be * C, D).float()
        U = ch["u_full"].reshape(be * C, D).float()
        Dn = ch["dn_full"].transpose(1, 2).reshape(be * C, D).float()
        pe = p_weights[e0:e1].float().repeat_interleave(C) * float(scale)

        m_a, m_b = G @ mu_f, U @ mu_f
        SG = G @ Sig
        s_a = (SG * G).sum(dim=-1).clamp_min(1e-10).sqrt()
        slope_b = (SG * U).sum(dim=-1) / s_a
        a_q = m_a.unsqueeze(1) + s_a.unsqueeze(1) * gh_z.unsqueeze(0)
        b_q = m_b.unsqueeze(1) + slope_b.unsqueeze(1) * gh_z.unsqueeze(0)
        sig_q = torch.sigmoid(a_q)
        silu_q = a_q * sig_q
        dsilu_q = sig_q * (1.0 + a_q * (1.0 - sig_q))

        mean_y.add_(Dn.double().T @ (pe * ((silu_q * b_q) @ gh_w)).double())
        wg = (pe * ((dsilu_q * b_q) @ gh_w)).unsqueeze(1)
        wu = (pe * (silu_q @ gh_w)).unsqueeze(1)
        J_mean.addmm_(Dn.double().T, (wg * G + wu * U).double())
        del G, U, Dn, SG, a_q, b_q, sig_q, silu_q, dsilu_q
    return mean_y.float(), J_mean.float()


# ---------------------------------------------------------------------------
# 3. Exact 0-Token `K_gauge` Rank-K Cross-Expert Functional Compression Test!
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_kgauge_rank_k_projection(
    chunks_L: List[Dict[str, torch.Tensor]],
    K_gram: torch.Tensor,          # [256, 256] 0-token functional Gram matrix in G_circuit!
    x_eval: torch.Tensor,          # [N_ev, D] strictly unseen eval tokens
    rw: torch.Tensor,              # [256, D]
    router_temp: float,
    mirror_cap: Optional[float],
    scale: float,
    L_metrics: Dict[str, torch.Tensor],
    ks: Tuple[int, ...] = (8, 16, 32, 64),
) -> Dict[str, Any]:
    """Directly project the 256-expert router vector `p(x)` onto the top-`K` 0-token functional eigenmodes of `K_gauge`!

    Look at the exact algebra:
      If `K_gram = V diag(lam) V^T` (`V_K [256, K]` orthonormal top-K functional modes across experts),
      then `f_e(x) ≈ sum_{k=1}^K V_{e,k} Phi_k(x)` where `Phi_k(x) = sum_e V_{e,k} f_e(x)` are ONLY `K` super-experts!
      Therefore:
          sum_e p_e(x) f_e(x)  ≈  sum_{k=1}^K (V_K^T p(x))_k Phi_k(x)  =  sum_e (P_K p(x))_e f_e(x)
      where `P_K = V_K V_K^T` is computed 100% FROM ZERO-TOKEN WEIGHTS!
    Measures exact unseen `R²` in Euclidean, `G_circuit_antient`, AND empirical `J_mlp`!!
    """
    dev = x_eval.device
    N, D = int(x_eval.shape[0]), int(x_eval.shape[1])
    ev, vc = torch.linalg.eigh(0.5 * (K_gram.double() + K_gram.double().T))

    p_true = F.softmax(F.linear(x_eval.float(), rw.float()) / max(float(router_temp), 1e-4), dim=-1)  # [N, 256]
    # Precompute per-expert outputs `Y_e [N, 256, D]` in chunks? Even faster: just multiply `p_proj` per `K`!
    p_projs: Dict[int, torch.Tensor] = {}
    for k in ks:
        vk = vc[:, -k:].float()  # [256, k]
        p_projs[k] = (p_true @ vk) @ vk.T  # [N, 256]

    y_true = torch.zeros((N, D), dtype=torch.float32, device=dev)
    y_ks = {k: torch.zeros((N, D), dtype=torch.float32, device=dev) for k in ks}
    xb = x_eval.to(torch.bfloat16)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        g_a = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        u_a = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        gs = F.silu(g_a)
        if mirror_cap is not None and mirror_cap > 0.0:
            c = float(mirror_cap)
            gs = torch.where(gs > 0.0, c * torch.tanh(gs / c), gs)
        act_base = (gs * u_a).permute(1, 0, 2).to(torch.bfloat16)  # [be, N, C]
        y_e = torch.bmm(act_base, ch["dn_full"].transpose(1, 2)).float() * float(scale)  # [be, N, D]
        # True output & each rank-K projection in 1 einsum!
        y_true.add_(torch.einsum("nb,bnd->nd", p_true[:, e0:e1], y_e))
        for k in ks:
            y_ks[k].add_(torch.einsum("nb,bnd->nd", p_projs[k][:, e0:e1], y_e))
        del g_a, u_a, gs, act_base, y_e

    out: Dict[str, Any] = {}
    for k in ks:
        rec_k = {}
        for mname, Lf in L_metrics.items():
            rec_k[mname] = eval_metric_r2(y_true, y_ks[k], Lf)
        out[f"K{k:02d}"] = rec_k
    return out


# ---------------------------------------------------------------------------
# 4. Circuit-Metric-Weighted Tensor-Core UniSwiGLU Solver (Imported by Iter 3 & Foundry!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_top_swiglu_circuit_init(
    chunks: List[Dict[str, torch.Tensor]],
    x_sub: torch.Tensor,
    p_sub: torch.Tensor,
    G_metric: torch.Tensor,
    M: int,
    mirror_cap: float = 0.0,
    expert_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = x_sub.device
    N, D = int(x_sub.shape[0]), int(x_sub.shape[1])
    E = int(p_sub.shape[1])
    xb = x_sub.to(torch.bfloat16)
    Gm = G_metric.float().to(dev)
    en_list: List[torch.Tensor] = []
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        be = e1 - e0
        C = int(ch["dn_full"].shape[2])
        ga = F.linear(xb, ch["g_full"].reshape(be * C, D)).float().view(N, be, C)
        ua = F.linear(xb, ch["u_full"].reshape(be * C, D)).float().view(N, be, C)
        act_sq = (capped_silu(ga, mirror_cap) * ua * p_sub[:, e0:e1].unsqueeze(-1)).pow(2).mean(dim=0)
        dn_f = ch["dn_full"].float().permute(0, 2, 1).reshape(be * C, D)
        dn_g_sq = ((dn_f @ Gm) * dn_f).sum(dim=-1).view(be, C).clamp_min(0.0)
        sc = act_sq * dn_g_sq
        if expert_weights is not None:
            sc = sc * expert_weights[e0:e1].to(dev).float().unsqueeze(1)
        en_list.append(sc.reshape(-1))
        del ga, ua, act_sq, dn_f, dn_g_sq
    en_all = torch.cat(en_list, dim=0)
    _, top_flat = torch.topk(en_all, k=min(int(M), int(en_all.numel())))
    C_dim = int(chunks[0]["dn_full"].shape[2])
    top_e = top_flat // C_dim
    top_c = top_flat % C_dim
    M_eff = int(top_flat.numel())
    G = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    U = torch.empty((M_eff, D), dtype=torch.float32, device=dev)
    R = torch.zeros((M_eff, E), dtype=torch.float32, device=dev)
    for ch in chunks:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        mask = (top_e >= e0) & (top_e < e1)
        if not bool(mask.any().item()):
            continue
        idx_out = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        G[idx_out] = ch["g_full"][top_e[idx_out] - e0, top_c[idx_out]].float()
        U[idx_out] = ch["u_full"][top_e[idx_out] - e0, top_c[idx_out]].float()
    R.scatter_(1, top_e.unsqueeze(1), 1.0)
    return G, U, R


@torch.no_grad()
def pcg_circuit_metric_tc(
    mode: str,
    X_in: torch.Tensor,
    x_tr: torch.Tensor, pr_tr: torch.Tensor, res_tr: torch.Tensor,
    G: torch.Tensor, U: torch.Tensor, R: torch.Tensor, D_mat: torch.Tensor,
    L_out: torch.Tensor,
    cov_inv: torch.Tensor,
    mirror_cap: float = 0.0, lam_rel: float = 1.5e-2, n_cg: int = 6, chunk_n: int = 8192,
) -> torch.Tensor:
    N, Din = int(X_in.shape[0]), int(X_in.shape[1])
    M = int(G.shape[0])
    inv_N = 1.0 / float(max(N, 1))
    dev = X_in.device
    use_tc = (dev.type == "cuda")
    tc_dt = torch.float16 if use_tc else torch.float32

    D_m = (L_out.T.float() @ D_mat.float()).contiguous()
    d_sq = D_m.pow(2).sum(dim=0).clamp_min(1e-10)
    is_gn = (mode == "G_GN")

    x_sc = float(X_in.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
    X_tc = (X_in / x_sc).to(tc_dt)
    d_sc = float(D_m.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
    D_tc = (D_m / d_sc).to(tc_dt)
    L_f = L_out.float()
    Gb, Ub, Rb = G.to(tc_dt), U.to(tc_dt), R.to(tc_dt)

    z_cache = torch.empty((N, M), dtype=tc_dt, device=dev)
    z_chunk_sc = torch.empty((N,), dtype=torch.float32, device=dev)
    z_sq = torch.zeros((M,), dtype=torch.float32, device=dev)
    b = torch.zeros((M, Din), dtype=torch.float32, device=dev)

    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        xb, pb = x_tr[i0:i1].to(tc_dt), pr_tr[i0:i1].to(tc_dt)
        eb_m = res_tr[i0:i1].float() @ L_f
        if mode == "R":
            zb = capped_silu(F.linear(xb, Gb).float(), mirror_cap) * F.linear(xb, Ub).float()
        elif mode == "U":
            zb = F.linear(pb, Rb).float() * capped_silu(F.linear(xb, Gb).float(), mirror_cap)
        else:
            cs, dcs = capped_silu_and_deriv(F.linear(xb, Gb).float(), mirror_cap)
            rp_u = F.linear(pb, Rb).float() * F.linear(xb, Ub).float()
            zb = rp_u * dcs
            eb_m = eb_m - F.linear((rp_u * cs).to(tc_dt), D_tc).float() * d_sc
            del cs, dcs, rp_u
        z_sq.add_(zb.pow(2).sum(dim=0))
        rs = zb.abs().amax(dim=-1).clamp_min(1e-6) / 16.0 if use_tc else torch.ones((i1 - i0,), device=dev)
        z_chunk_sc[i0:i1] = rs
        z_cache[i0:i1] = (zb / rs.unsqueeze(1)).to(tc_dt)
        e_sc = float(eb_m.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        ed = ((eb_m / e_sc).to(tc_dt) @ D_tc).float() * (e_sc * d_sc)
        rd = ed * zb
        rd_sc = float(rd.abs().max().clamp_min(1e-6).item()) / 16.0 if use_tc else 1.0
        b.add_(((rd / rd_sc).to(tc_dt).T @ X_tc[i0:i1]).float() * (rd_sc * x_sc))
        del zb, eb_m, ed, rd
    z_sq.mul_(inv_N)
    b.mul_(inv_N)

    reg_m = (float(lam_rel) * d_sq * z_sq).clamp_min(1e-8)
    pre_m = 1.0 / (d_sq * z_sq + reg_m).clamp_min(1e-8)

    def _matvec(V: torch.Tensor) -> torch.Tensor:
        out = V * reg_m.unsqueeze(1)
        v_sc = float(V.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
        V_tc = (V / v_sc).to(tc_dt)
        scale_in = v_sc * x_sc
        for i0 in range(0, N, chunk_n):
            i1 = min(i0 + chunk_n, N)
            zc = z_cache[i0:i1]
            rs = z_chunk_sc[i0:i1].unsqueeze(1)
            xv = F.linear(X_tc[i0:i1], V_tc)
            hz_f = (xv.float() * zc.float()) * rs
            h_sc = float(hz_f.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            hz_tc = (hz_f / h_sc).to(tc_dt)
            hd_tc = F.linear(hz_tc, D_tc)
            hd_sc = float(hd_tc.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            dh_f = ((hd_tc / hd_sc) @ D_tc).float() * (hd_sc * h_sc * d_sc * d_sc) * (zc.float() * rs)
            dh_sc = float(dh_f.abs().max().clamp_min(1e-12).item()) / 16.0 if use_tc else 1.0
            out.add_(((dh_f / dh_sc).to(tc_dt).T @ X_tc[i0:i1]).float() * (dh_sc * scale_in * x_sc * inv_N))
            del xv, hz_f, hz_tc, hd_tc, dh_f
        return out

    A = torch.zeros_like(G) if is_gn else (R.clone() if mode == "R" else U.clone())
    r = b if is_gn else (b - _matvec(A))
    z = (r * pre_m.unsqueeze(1)) @ cov_inv
    p = z.clone()
    rz = float((r * z).sum().item())
    if rz <= 1e-16:
        del z_cache, z_chunk_sc
        return G.clone() if is_gn else A
    for _ in range(n_cg):
        Ap = _matvec(p)
        pAp = float((p * Ap).sum().item())
        if pAp <= 1e-16:
            break
        alpha = rz / pAp
        A.add_(p, alpha=alpha)
        r.add_(Ap, alpha=-alpha)
        z = (r * pre_m.unsqueeze(1)) @ cov_inv
        rz_new = float((r * z).sum().item())
        if rz_new <= 1e-12 * max(rz, 1e-12):
            break
        p.mul_(rz_new / max(rz, 1e-16)).add_(z)
        rz = rz_new
    del z_cache, z_chunk_sc
    return (G + A) if is_gn else A


@torch.no_grad()
def fit_dual_metric_uniswiglu_tc(
    x_va: torch.Tensor, pr_va: torch.Tensor, y_va: torch.Tensor,
    G_init: torch.Tensor, U_init: torch.Tensor, R_init: torch.Tensor,
    L_out: torch.Tensor,
    stream_fn: Any,
    mirror_cap: float = 0.0, n_sweeps: int = 5, n_cg: int = 6, lam_rel: float = 1.5e-2, chunk_n: int = 8192,
) -> Dict[str, Any]:
    def _cov_inv(Z: torch.Tensor, eps_r: float = 2e-2) -> torch.Tensor:
        C = (Z.double().T @ Z.double()) / float(max(int(Z.shape[0]), 1))
        ev, vc = torch.linalg.eigh(0.5 * (C + C.T))
        reg = eps_r * max(float(ev.clamp_min(0.0).mean().item()), 1e-12)
        return ((vc * (1.0 / (ev.clamp_min(0.0) + reg)).unsqueeze(0)) @ vc.T).float()

    xs0, prs0, ys0 = stream_fn(0)
    cov_x_inv = _cov_inv(xs0, eps_r=2e-2)
    cov_p_inv = _cov_inv(prs0, eps_r=2e-2)

    G, U, R = G_init.clone(), U_init.clone(), R_init.clone()
    w0, _ = solve_ridge_eigen_cv(xs0, ys0, x_va, y_va)
    D_mat, best_d_rel = solve_D_fast_cholesky_or_cv(
        xs0, prs0, ys0 - F.linear(xs0, w0), x_va, pr_va, y_va - F.linear(x_va, w0),
        G, U, R, mirror_cap=mirror_cap, fixed_rel=None, chunk_n=chunk_n,
    )
    nl0 = _eval_uniswiglu_chunks(xs0, prs0, G, U, R, D_mat, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
    nl_va = _eval_uniswiglu_chunks(x_va, pr_va, G, U, R, D_mat, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
    w0, _ = solve_ridge_eigen_cv(xs0, ys0 - nl0, x_va, y_va - nl_va)
    best_va = eval_metric_r2(y_va, F.linear(x_va, w0) + nl_va, L_out)
    del nl0, nl_va, xs0, prs0, ys0

    best_state = (w0.clone(), D_mat.clone(), G.clone(), U.clone(), R.clone())
    hist = [round(best_va, 4)]

    for sw in range(n_sweeps):
        xs, prs, ys = stream_fn(sw + 1)
        res_s = ys - F.linear(xs, w0)
        R_try = pcg_circuit_metric_tc("R", prs, xs, prs, res_s, G, U, R, D_mat, L_out, cov_p_inv, mirror_cap=mirror_cap, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        U_try = pcg_circuit_metric_tc("U", xs, xs, prs, res_s, G, U, R_try, D_mat, L_out, cov_x_inv, mirror_cap=mirror_cap, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        r_norm = R_try.norm(dim=-1).clamp_min(1e-6)
        u_norm = U_try.norm(dim=-1).clamp_min(1e-6)
        R_n = R_try / r_norm.unsqueeze(1)
        U_n = U_try / u_norm.unsqueeze(1)
        D_eff = D_mat * (r_norm * u_norm).unsqueeze(0)
        G_raw = pcg_circuit_metric_tc("G_GN", xs, xs, prs, res_s, G, U_n, R_n, D_eff, L_out, cov_x_inv, mirror_cap=mirror_cap, lam_rel=lam_rel, n_cg=n_cg, chunk_n=chunk_n)
        dG = G_raw - G
        best_g_cand, best_g_mse = G, float("inf")
        y_va_m = y_va.float() @ L_out.float()
        for eta in (1.0, 0.5, 0.25):
            Gc = G + eta * dG
            pv = _eval_uniswiglu_chunks(x_va, pr_va, Gc, U_n, R_n, D_eff, w0, mirror_cap=mirror_cap, chunk_n=chunk_n)
            mv = float((y_va_m - pv.float() @ L_out.float()).pow(2).sum().item())
            if mv < best_g_mse:
                best_g_mse, best_g_cand = mv, Gc
        G_n = best_g_cand

        D_n, best_d_rel = solve_D_fast_cholesky_or_cv(xs, prs, res_s, x_va, pr_va, y_va - F.linear(x_va, w0), G_n, U_n, R_n, mirror_cap=mirror_cap, fixed_rel=best_d_rel, chunk_n=chunk_n)
        nl_s = _eval_uniswiglu_chunks(xs, prs, G_n, U_n, R_n, D_n, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
        nl_va = _eval_uniswiglu_chunks(x_va, pr_va, G_n, U_n, R_n, D_n, torch.zeros_like(w0), mirror_cap=mirror_cap, chunk_n=chunk_n)
        w0_n, _ = solve_ridge_eigen_cv(xs, ys - nl_s, x_va, y_va - nl_va)
        va_r2 = eval_metric_r2(y_va, F.linear(x_va, w0_n) + nl_va, L_out)
        del nl_s, nl_va, res_s, xs, prs, ys
        hist.append(round(va_r2, 4))
        if va_r2 > best_va + 1e-5:
            best_va = va_r2
            w0, D_mat, G, U, R = w0_n, D_n, G_n, U_n, R_n
            best_state = (w0.clone(), D_mat.clone(), G.clone(), U.clone(), R.clone())
        else:
            lam_rel = min(lam_rel * 2.5, 1.0)
            if sw >= 2 and va_r2 < best_va - 5e-4:
                break

    w0, D_mat, G, U, R = best_state
    return {"w0": w0, "D_mat": D_mat, "G": G, "U": U, "R": R, "best_va_r2": round(best_va, 4), "val_hist": hist}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(202)
    D, E, C = 16, 4, 8
    mu = torch.randn(D) * 0.4
    A = torch.randn(D, D) * 0.25
    Sig = A @ A.T + 0.1 * torch.eye(D)
    ev, vc = torch.linalg.eigh(Sig)
    S_half = (vc * ev.sqrt().unsqueeze(0)) @ vc.T
    g = (torch.randn(E, C, D) * 0.3).bfloat16()
    u = (torch.randn(E, C, D) * 0.3).bfloat16()
    dn = (torch.randn(E, D, C) * 0.3).bfloat16()
    chunks = [{"e0": 0, "e1": E, "g_full": g, "u_full": u, "dn_full": dn}]
    p_w = F.softmax(torch.randn(E), dim=-1)
    my_a, J_a = solve_W0_exact_stein_gh11(chunks, mu, Sig, p_w, scale=1.5)
    eps = torch.randn(100000, D) @ S_half
    xm = torch.cat([mu.unsqueeze(0) + eps, mu.unsqueeze(0) - eps], dim=0)
    ym = torch.zeros((200000, D))
    for e in range(E):
        ym.add_(F.linear(F.silu(F.linear(xm, g[e].float())) * F.linear(xm, u[e].float()), dn[e].float()), alpha=float(p_w[e].item()) * 1.5)
    my_mc = ym.mean(dim=0)
    cov_yx_mc = ((ym - my_mc.unsqueeze(0)).T @ (xm - mu.unsqueeze(0))) / 200000.0
    m_err = float((my_a - my_mc).norm() / my_mc.norm().clamp_min(1e-6))
    s_err = float((J_a @ Sig - cov_yx_mc).norm() / cov_yx_mc.norm().clamp_min(1e-6))
    assert m_err < 0.015 and s_err < 0.015
    # Test exact HC gate shape
    m_hc = apply_exact_hc_gate(torch.randn(16, 4, D), torch.randn(4 * D) * 0.2, torch.randn(8, 4 * D) * 0.1, torch.randn(4 * D, 8) * 0.1)
    assert m_hc.shape == (16, D)
    print(f"[zt_iter2 SMOKE PASS — 0 Text] Stein+GH11 err=({m_err:.4f}, {s_err:.4f}) | exact HC gate OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--bench_path", type=str, default="/content/cache/zt_fast_4L_bench.pt")
    ap.add_argument("--hc_jmlp_path", type=str, default="/content/cache/zt_hc_and_jmlp_4L.safetensors")
    ap.add_argument("--nf4_dir", type=str, default="/content/cache/qwen4_nf4_gpu_cache")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench = torch.load(args.bench_path, map_location="cpu", weights_only=False)
    hc_jmlp = load_safetensors(args.hc_jmlp_path, device="cpu") if Path(args.hc_jmlp_path).exists() else {}
    target_Ls = bench["target_layers"]
    embed_mu = bench["embed_mu"]
    embed_cov = bench["embed_cov"]
    vocab_geo = bench["vocab_geo"]
    D = int(bench["D"])
    U_ent = vocab_geo["U_entity_top256"].to(dev).float()

    results: Dict[str, Any] = {}
    for L in target_Ls:
        tl = time.time()
        print(f"\n==================== LAYER L{L:02d} — HC-GATE + K_GAUGE COLLAPSE + DUAL-METRIC X-RAY (0 TEXT!) ====================", flush=True)
        w_L = dict(bench["weights_by_L"][L])
        ev_L = bench["eval_by_L"][L]
        rw = w_L["router_w"].to(dev).float()

        pfx = f"L{L:02d}."
        hc_L = {k[len(pfx):]: v for k, v in hc_jmlp.items() if k.startswith(pfx)}
        if "J_mlp" in hc_L:
            w_L["J_mlp_empirical_readonly"] = hc_L["J_mlp"].float()

        nf4_sd = load_safetensors(str(Path(args.nf4_dir) / f"moe_nf4_L{L:02d}.safetensors"), device=str(dev))
        moe = NF4MoEGPU(nf4_sd["gu_packed"], nf4_sd["gu_scales"], nf4_sd["dn_packed"], nf4_sd["dn_scales"])
        chunks_L = _dequant_chunks(moe, dev)
        del moe, nf4_sd

        x_rb, x_rd = ev_L["x_reas_body"].to(dev).float(), ev_L["x_reas_dec"].to(dev).float()
        x_tb = ev_L["x_triv_body"].to(dev).float()
        x_sb, x_sd = ev_L["x_sealed_body"].to(dev).float(), ev_L["x_sealed_dec"].to(dev).float()
        sc_50 = float(ev_L["scales"]["T050_NoCap"])
        sc_125 = float(ev_L["scales"]["T125_Mir128"])
        sc_pb = float(ev_L["scales"]["Pbar_Mir128"])
        y_rb_50, y_rd_50 = ev_L["targets"]["T050_NoCap"]["reas_body"].to(dev).float(), ev_L["targets"]["T050_NoCap"]["reas_dec"].to(dev).float()
        y_sb_50, y_tb_50 = ev_L["targets"]["T050_NoCap"]["sealed_body"].to(dev).float(), ev_L["targets"]["T050_NoCap"]["triv_body"].to(dev).float()

        metrics = build_circuit_metrics(w_L, vocab_geo, dev)
        L_euc = torch.eye(D, dtype=torch.float32, device=dev)
        L_cir = metric_sqrt(metrics["G_circuit_antient"])
        L_eval_map: Dict[str, torch.Tensor] = {"euclid": L_euc, "circuit": L_cir}
        ov_jmlp = None
        if "G_jmlp_emp" in metrics:
            L_eval_map["jmlp_emp"] = metric_sqrt(metrics["G_jmlp_emp"])
            ov_jmlp = {
                "read_next_vs_Jmlp_128": subspace_overlap(metrics["G_read_next"], metrics["G_jmlp_emp"], k=128),
                "read_multi_vs_Jmlp_128": subspace_overlap(metrics["G_read_multi"], metrics["G_jmlp_emp"], k=128),
                "circuit_antient_vs_Jmlp_128": subspace_overlap(metrics["G_circuit_antient"], metrics["G_jmlp_emp"], k=128),
            }
            print(f"  [J_mlp Cross-Check (0-tok metric vs empirical J_mlp)] {ov_jmlp}", flush=True)

        # ---------------------------------------------------------------------
        # PART A: Exact Zero-Text Mean, Scale & Anisotropy Physics Audit!
        # ---------------------------------------------------------------------
        mu_real = x_rb.mean(dim=0)
        rms_real = float(x_rb.pow(2).mean().sqrt().item())
        mu_frac = float(mu_real.norm().item() / max(float(x_rb.norm(dim=-1).mean().item()), 1e-6))
        # Check which 0-token frozen weight vectors point along `mu_real`!
        g_mean_all = torch.stack([ch["g_full"].float().mean(dim=(0, 1)) for ch in chunks_L]).mean(dim=0)
        _, _, vt_rw = torch.linalg.svd(rw.float(), full_matrices=False)
        hc_1pw = (1.0 + hc_L["hc_norm.weight"].to(dev).float()).view(4, D).mean(dim=0) if "hc_norm.weight" in hc_L else torch.ones(D, device=dev)

        def _abscos(a: torch.Tensor, b: torch.Tensor) -> float:
            return round(float(F.cosine_similarity(a.float().unsqueeze(0), b.float().unsqueeze(0)).item()), 4)

        w_mean_audit = {
            "real_rms": round(rms_real, 4),
            "real_mu_norm_frac": round(mu_frac, 4),
            "cos_mu_vs_mean_WG": _abscos(mu_real, rw.mean(dim=0)),
            "cos_mu_vs_sv1_WG": _abscos(mu_real, vt_rw[0]),
            "cos_mu_vs_mean_Ge": _abscos(mu_real, g_mean_all),
            "cos_mu_vs_shared_gate": _abscos(mu_real, w_L["shared_gate_w"].to(dev).squeeze(0)),
            "cos_mu_vs_mean_shared_g": _abscos(mu_real, w_L["shared_g"].to(dev).mean(dim=0)),
            "cos_mu_vs_1plus_hcnorm": _abscos(mu_real, hc_1pw),
            "cos_mu_vs_embed_mu": _abscos(mu_real, embed_mu.to(dev)),
        }
        print(f"  [Mean/Scale Physics] {w_mean_audit}", flush=True)

        # ---------------------------------------------------------------------
        # PART B: Exact `Qwen4MoeTextGatedResidual` Zero-Text Measures (Z5, Z6)
        # ---------------------------------------------------------------------
        hc_meas = sample_hc_zero_text_measures(w_L, hc_L, embed_mu, embed_cov, n_samples=24576, dev=dev, seed=2200 + L, router_temp=0.50)
        p_rb_ref = F.softmax(F.linear(x_rb, rw) / 0.50, dim=-1)
        ent_real = float(-(p_rb_ref * p_rb_ref.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
        cov_rb = (x_rb.double().T @ x_rb.double()) / float(int(x_rb.shape[0]))

        meas_rec: Dict[str, Any] = {}
        for zname, Xz in hc_meas.items():
            pz = F.softmax(F.linear(Xz, rw) / 0.50, dim=-1)
            ent_z = float(-(pz * pz.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
            rms_z = float(Xz.pow(2).mean().sqrt().item())
            cos_mu_z = _abscos(mu_real, Xz.mean(dim=0))
            ov64 = subspace_overlap((Xz.double().T @ Xz.double()) / float(int(Xz.shape[0])), cov_rb, k=64)
            pbar_cos = _abscos(p_rb_ref.mean(dim=0), pz.mean(dim=0))

            # 0-text W_0 test on T050 AND Pbar_Mir128!
            Yz_50 = eval_chunks_mode(chunks_L, Xz[:16384], rw, "soft", 0.50, None, sc_50)
            w0_50, _ = solve_ridge_eigen_cv(Xz[:12288], Yz_50[:12288], Xz[12288:16384], Yz_50[12288:16384])
            # Also exact N=inf Stein+GH11 W_0 on Z5!
            mu_z = Xz.mean(dim=0)
            xc_z = Xz - mu_z.unsqueeze(0)
            sig_z = (xc_z.T @ xc_z) / float(int(Xz.shape[0]))
            my_st, J_st = solve_W0_exact_stein_gh11(chunks_L, mu_z, sig_z, pz.mean(dim=0), scale=sc_50)
            M2_z = sig_z.double() + mu_z.double().unsqueeze(1) @ mu_z.double().unsqueeze(0)
            ev_m, vc_m = torch.linalg.eigh(0.5 * (M2_z + M2_z.T))
            inv_m2 = (vc_m * (1.0 / (ev_m.clamp_min(0.0) + 5e-3 * max(float(ev_m.mean().item()), 1e-12))).unsqueeze(0)) @ vc_m.T
            w0_st = ((my_st.double().unsqueeze(1) @ mu_z.double().unsqueeze(0) + J_st.double() @ sig_z.double()) @ inv_m2).float()

            rec = {
                "rms_z": round(rms_z, 4),
                "ent_z": round(ent_z, 2),
                "cos_mu": cos_mu_z,
                "pbar_cos": pbar_cos,
                "ov64": ov64,
                "W0_50_euc_Body": eval_metric_r2(y_rb_50, F.linear(x_rb, w0_50)),
                "W0_50_euc_Dec": eval_metric_r2(y_rd_50, F.linear(x_rd, w0_50)),
                "W0_50_cir_Body": eval_metric_r2(y_rb_50, F.linear(x_rb, w0_50), L_cir),
                "W0_Stein_euc_Body": eval_metric_r2(y_rb_50, F.linear(x_rb, w0_st)),
                "W0_Stein_cir_Body": eval_metric_r2(y_rb_50, F.linear(x_rb, w0_st), L_cir),
            }
            if "jmlp_emp" in L_eval_map:
                rec["W0_50_jmlp_Body"] = eval_metric_r2(y_rb_50, F.linear(x_rb, w0_50), L_eval_map["jmlp_emp"])
            meas_rec[zname] = rec
            print(
                f"  [HC-0Tok {zname:22s}] rms={rms_z:.3f} (real={rms_real:.3f}) ent={ent_z:.2f} (real={ent_real:.2f}) "
                f"cos_mu={cos_mu_z:+.3f} ov64={ov64:.3f} | W0_50 Euc(B={rec['W0_50_euc_Body']:+.3f}, D={rec['W0_50_euc_Dec']:+.3f}) "
                f"Cir(B={rec['W0_50_cir_Body']:+.3f}) Stein(E={rec['W0_Stein_euc_Body']:+.3f}, C={rec['W0_Stein_cir_Body']:+.3f})",
                flush=True,
            )
            del pz, Yz_50, w0_50, w0_st

        # ---------------------------------------------------------------------
        # PART C: KILLER TEST — Exact 0-Token `K_gauge` Rank-K Functional Collapse Across All 256 Experts!
        # ---------------------------------------------------------------------
        X_g = hc_meas["Z5_HC_CorrBackbone"][:1024]
        ev_ca, vc_ca = torch.linalg.eigh(metrics["G_circuit_antient"].double())
        L_ca_256 = (vc_ca[:, -256:] * ev_ca[-256:].clamp_min(1e-8).sqrt().unsqueeze(0)).float().contiguous()
        kg_cir = compute_gauge_invariant_functional_gram(chunks_L, X_g, L_out=L_ca_256)
        kg_euc = compute_gauge_invariant_functional_gram(chunks_L, X_g, L_out=None)

        kg_proj_rec: Dict[str, Any] = {
            "K_gauge_cir_eff_rank": kg_cir["eff_rank"],
            "K_gauge_cir_LOO_R2": kg_cir["r2_consensus_mean"],
            "K_gauge_euc_eff_rank": kg_euc["eff_rank"],
            "T050_ReasBody": eval_kgauge_rank_k_projection(chunks_L, kg_cir["K_gram"], x_rb, rw, 0.50, None, sc_50, L_eval_map),
            "T050_ReasDec": eval_kgauge_rank_k_projection(chunks_L, kg_cir["K_gram"], x_rd, rw, 0.50, None, sc_50, L_eval_map),
            "T050_TrivBody": eval_kgauge_rank_k_projection(chunks_L, kg_cir["K_gram"], x_tb, rw, 0.50, None, sc_50, L_eval_map),
            "T125_ReasBody": eval_kgauge_rank_k_projection(chunks_L, kg_cir["K_gram"], x_rb, rw, 1.25, 1.28, sc_125, L_eval_map),
            "T125_TrivBody": eval_kgauge_rank_k_projection(chunks_L, kg_cir["K_gram"], x_tb, rw, 1.25, 1.28, sc_125, L_eval_map),
        }
        print(
            f"  [K_gauge HC-0Tok] cir_eff_rank={kg_cir['eff_rank']:.1f} (LOO={kg_cir['r2_consensus_mean']:.3f}) | "
            f"T050_ReasBody Cir: K08={kg_proj_rec['T050_ReasBody']['K08']['circuit']:.3f}, K16={kg_proj_rec['T050_ReasBody']['K16']['circuit']:.3f}, "
            f"K32={kg_proj_rec['T050_ReasBody']['K32']['circuit']:.3f}, K64={kg_proj_rec['T050_ReasBody']['K64']['circuit']:.3f} | "
            f"T125_ReasBody Cir: K08={kg_proj_rec['T125_ReasBody']['K08']['circuit']:.3f}, K16={kg_proj_rec['T125_ReasBody']['K16']['circuit']:.3f}, "
            f"K32={kg_proj_rec['T125_ReasBody']['K32']['circuit']:.3f} | T050_Triv K16={kg_proj_rec['T050_TrivBody']['K16']['circuit']:.3f}",
            flush=True,
        )
        if "jmlp_emp" in L_eval_map:
            print(
                f"  [K_gauge in J_mlp] T050_ReasBody: K08={kg_proj_rec['T050_ReasBody']['K08']['jmlp_emp']:.3f}, "
                f"K16={kg_proj_rec['T050_ReasBody']['K16']['jmlp_emp']:.3f}, K32={kg_proj_rec['T050_ReasBody']['K32']['jmlp_emp']:.3f}, "
                f"K64={kg_proj_rec['T050_ReasBody']['K64']['jmlp_emp']:.3f} | T125_ReasBody K16={kg_proj_rec['T125_ReasBody']['K16']['jmlp_emp']:.3f}",
                flush=True,
            )

        # ---------------------------------------------------------------------
        # PART D: 0-Text Dual-Metric UniSwiGLU on Exact `Z5_HC_CorrBackbone` (BOTH `T050` & `T125`!)
        # ---------------------------------------------------------------------
        dm_rec: Dict[str, Any] = {}
        for tname, tp, mc, sc_t in (("T050_NoCap", 0.50, None, sc_50), ("T125_Mir128", 1.25, 1.28, sc_125)):
            ta = time.time()
            x_zva = hc_meas["Z5_HC_CorrBackbone"][:4096]
            y_zva = eval_chunks_mode(chunks_L, x_zva, rw, "soft", tp, mc, sc_t)
            y_zva_c = y_zva - (y_zva @ U_ent) @ U_ent.T
            p_zva = F.softmax(F.linear(x_zva, rw) / tp, dim=-1)
            p_rms = float(p_zva.pow(2).mean().sqrt().clamp_min(1e-6).item())
            inv_pr = 1.0 / p_rms

            def _pr(xi: torch.Tensor) -> torch.Tensor:
                return F.softmax(F.linear(xi, rw) / tp, dim=-1) * inv_pr

            def _st(sw: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                hm = sample_hc_zero_text_measures(w_L, hc_L, embed_mu, embed_cov, n_samples=20480, dev=dev, seed=55000 + L * 100 + sw, router_temp=tp)
                xe = hm["Z5_HC_CorrBackbone"]
                ye = eval_chunks_mode(chunks_L, xe, rw, "soft", tp, mc, sc_t)
                return xe, _pr(xe), ye - (ye @ U_ent) @ U_ent.T

            G0, U0, R0 = select_top_swiglu_circuit_init(chunks_L, x_zva, p_zva, metrics["G_circuit_antient"], M=4608, mirror_cap=(mc or 0.0))
            res = fit_dual_metric_uniswiglu_tc(x_zva, p_zva * inv_pr, y_zva_c, G0, U0, R0 * p_rms, L_cir, _st, mirror_cap=(mc or 0.0), n_sweeps=4, n_cg=6)

            y_rb_t = ev_L["targets"][tname]["reas_body"].to(dev).float()
            y_rd_t = ev_L["targets"][tname]["reas_dec"].to(dev).float()
            y_sb_t = ev_L["targets"][tname]["sealed_body"].to(dev).float()
            y_tb_t = ev_L["targets"][tname]["triv_body"].to(dev).float()
            p_rb_v = _eval_uniswiglu_chunks(x_rb, _pr(x_rb), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=(mc or 0.0))
            p_rd_v = _eval_uniswiglu_chunks(x_rd, _pr(x_rd), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=(mc or 0.0))
            p_sb_v = _eval_uniswiglu_chunks(x_sb, _pr(x_sb), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=(mc or 0.0))
            p_tb_v = _eval_uniswiglu_chunks(x_tb, _pr(x_tb), res["G"], res["U"], res["R"], res["D_mat"], res["w0"], mirror_cap=(mc or 0.0))
            rec_d = {
                "time_s": round(time.time() - ta, 1),
                "euc_Body": eval_metric_r2(y_rb_t, p_rb_v),
                "euc_Dec": eval_metric_r2(y_rd_t, p_rd_v),
                "euc_Seal": eval_metric_r2(y_sb_t, p_sb_v),
                "cir_Body": eval_metric_r2(y_rb_t, p_rb_v, L_cir),
                "cir_Dec": eval_metric_r2(y_rd_t, p_rd_v, L_cir),
                "cir_Seal": eval_metric_r2(y_sb_t, p_sb_v, L_cir),
                "cir_Triv": eval_metric_r2(y_tb_t, p_tb_v, L_cir),
            }
            if "jmlp_emp" in L_eval_map:
                rec_d["jmlp_Body"] = eval_metric_r2(y_rb_t, p_rb_v, L_eval_map["jmlp_emp"])
                rec_d["jmlp_Dec"] = eval_metric_r2(y_rd_t, p_rd_v, L_eval_map["jmlp_emp"])
            dm_rec[tname] = rec_d
            print(
                f"  [DualMetric-0Tok {tname:11s} ({rec_d['time_s']:4.1f}s)] "
                f"Euc(B={rec_d['euc_Body']:+.4f}, D={rec_d['euc_Dec']:+.4f}, S={rec_d['euc_Seal']:+.4f}) | "
                f"Cir(B={rec_d['cir_Body']:+.4f}, D={rec_d['cir_Dec']:+.4f}, S={rec_d['cir_Seal']:+.4f}) | "
                f"Jmlp(B={rec_d.get('jmlp_Body')}, D={rec_d.get('jmlp_Dec')})",
                flush=True,
            )
            del G0, U0, R0, res

        results[f"L{L:02d}"] = {
            "elapsed_s": round(time.time() - tl, 1),
            "jmlp_overlap": ov_jmlp,
            "weight_mean_audit": w_mean_audit,
            "hc_measures": meas_rec,
            "kgauge_rank_k": kg_proj_rec,
            "dual_metric_0tok_uniswiglu": dm_rec,
        }
        del chunks_L, metrics, hc_meas
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter2_router_tilted_gauge_solver.json"
    _atomic_json_save(
        {
            "phase": "zt_iter2_hc_gate_and_kgauge_collapse",
            "text_tokens_used_in_fit": 0,
            "training_steps": 0,
            "elapsed_s": round(time.time() - t0, 1),
            "layers": results,
        },
        out_p,
    )
    print(f"\n[zt_iter2] COMPLETE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
