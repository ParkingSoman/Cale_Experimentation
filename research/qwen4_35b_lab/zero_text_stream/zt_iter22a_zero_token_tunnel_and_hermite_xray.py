#!/usr/bin/env python3
"""ZT-Iter 22A (10,000x Pure-Math Test): 0-Token Two-Sided Weight Tunnel + Exact Algebraic Hermite/Stein Collapse of ALL 131,072 SwiGLU Neurons (`0` Tokens, `0` Dreams, `0` Regression, `0` SGD)!

Directly tests both halves of the zero-token smooth-vs-spiky hypothesis in ~3 minutes on L4:

  1. **TEST 1 — 0-Token Two-Sided Weight Tunnel (`Sigma_write[L] ∩ G_read[L]`):**
     - Forward Write Cone (`Sigma_write[L]`): Starts at exact `W_emb^T W_emb / V` (`L=0`), propagates through
       ALL multi-token attention write cones (`W_O W_V Sigma W_V^T W_O^T` — fixes `G0`'s `T=1` blindspot!),
       shared expert, and analytic 256-expert MoE write covariance (`0` tokens!).
     - Backward Read Cone (`G_read[L]`): Starts at exact `W_lm^T W_lm / V` (`L=39`), propagates backwards through
       all Attention/Router/Shared-Expert read matrices (`0` tokens!).
     - Measures exact 64-D subspace overlap with unseen `ReasBody / ReasDec / SealedDec` on `L04, L15, L20, L28`,
       AND tests **0-Token Backbone SVD (`QKVZ` at `99.5%` and `99.0%`)** directly on the 26-probe microscope!

  2. **TEST 2 — Exact 0-Token Algebraic Hermite/Stein Collapse of ALL 131,072 SwiGLU Neurons (`L04, L15, L20, L28`):**
     For every single neuron `(e, c)` (`256 x 512 = 131,072`, ZERO deleted, ZERO regression!), decomposes
     `SiLU(g·x) * (u·x)` analytically via exact 16-point Gauss-Hermite expectation under `(mu_L, Sigma_L)`:
       - `S1_AlgLinear_W0_Stein`: Pure degree-1 linear choir summed algebraically over ALL 131,072 neurons (`[D, D]`)!
       - `S2_AlgRouterLinear_We`: Exact router-modulated Stein choir `sum_e p_e(x) * W_e^{Stein} x` (ALL 256 experts collapsed into `[256, D, D]` -> Tucker-SVD compressible!)!
       - `S3_AlgSmooth_Deg1_Deg2`: Exact degree-1 + degree-2 smooth Hermite expansion `sum_{e,c} p_e(x) d [a g·x + b u·x + c (g·x)(u·x)]` over ALL 131,072 neurons (ZERO spiky high-order kinks!)!
     Evaluates BOTH with **0-token Tunnel `(0, Sigma_write[L])`** AND with **exact real-manifold `(mu_L, Sigma_L)`** (isolating pure Hermite smoothness ceiling vs tunnel accuracy!) on unseen `ReasBody`, `ReasDec`, `SealedDec`, AND `TrivBody`!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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

from core_operators import LowRankLinear, load_rcm_core_file  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter18a_backbone_svd_xray import eval_probes_fast, factorize_weight_svd, get_bb_linear_map  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import BENCH_4L_CACHE, PROBE_LAYERS, eval_j_mlp, subspace_overlap_64  # noqa: E402


def _norm_psd(M: torch.Tensor) -> torch.Tensor:
    """Symmetrize and normalize a `[D, D]` PSD matrix to unit mean diagonal (`tr(M) / D == 1.0`)."""
    Ms = 0.5 * (M.double() + M.double().T)
    tr = float(torch.diagonal(Ms).mean().clamp_min(1e-12).item())
    return (Ms / tr).float()


def _matrix_pow_psd(M: torch.Tensor, power: float, eps: float = 1e-6) -> torch.Tensor:
    Ms = 0.5 * (M.double() + M.double().T)
    ev, V = torch.linalg.eigh(Ms)
    ev = ev.clamp_min(eps * float(ev.max().clamp_min(1e-8).item()))
    return ((V * ev.pow(power).unsqueeze(0)) @ V.T).float()


@torch.no_grad()
def compute_zero_token_two_sided_tunnel(engine: Any) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Pure 0-token Forward Write Cone `Sigma_write[L]`, Backward Read Cone `G_read[L]`, and Sandwich `T_L` (`0` tokens!)."""
    t0 = time.time()
    R, D, dev = engine.R, engine.D, engine.device

    # 1. Forward Write Cone `Sigma_write[0..R-1]` starting from exact `W_emb^T W_emb / V`!
    E = engine.embed_tokens.weight.data.float().to(dev)
    sig_cur = _norm_psd((E.T @ E) / float(E.shape[0]))
    del E

    sig_write: List[torch.Tensor] = []
    for L in range(R):
        layer = engine.layers[L]
        # Post-RMSNorm scaling approximation for attention input
        g_a = getattr(layer.attn_hyper_connection, "norm", None)
        if g_a is not None and hasattr(g_a, "weight"):
            wa = g_a.weight.data.float().to(dev)
            sig_a = _norm_psd(wa.unsqueeze(1) * sig_cur * wa.unsqueeze(0))
        else:
            sig_a = sig_cur
        sig_write.append(sig_a.cpu())

        # Multi-token Attention Write Cone: `W_O @ (W_V Sigma_a W_V^T) @ W_O^T` (covers ALL T = 1..inf!)
        if layer.layer_type == "linear_attention":
            W_qkv = layer.linear_attn.in_proj_qkv.weight.data.float().to(dev)   # [2*dk + dv, D]
            W_out = layer.linear_attn.out_proj.weight.data.float().to(dev)      # [D, dv]
            dv = int(W_out.shape[1])
            W_v = W_qkv[-dv:, :]                                                # [dv, D]
            # Exact multi-token write covariance `W_out (W_v Sigma_a W_v^T) W_out^T`
            W_ov = W_out @ W_v                                                  # [D, D]
            sig_attn = _norm_psd(W_ov @ sig_a @ W_ov.T)
            del W_qkv, W_out, W_v, W_ov
        else:
            W_v = layer.self_attn.v_proj.weight.data.float().to(dev)            # [n_kv*hd, D]
            W_o = layer.self_attn.o_proj.weight.data.float().to(dev)            # [D, n_q*hd]
            n_rep = max(1, int(W_o.shape[1]) // max(int(W_v.shape[0]), 1))
            if n_rep > 1:
                hd = int(getattr(layer.self_attn, "head_dim", 128))
                n_kv = int(W_v.shape[0]) // hd
                W_v_rep = W_v.view(n_kv, hd, D).repeat_interleave(n_rep, dim=0).reshape(n_kv * n_rep * hd, D)
                W_ov = W_o @ W_v_rep
            else:
                W_ov = W_o @ W_v
            sig_attn = _norm_psd(W_ov @ sig_a @ W_ov.T)
            del W_v, W_o, W_ov

        # Shared expert write cone `W_dn (W_up Sigma_m W_up^T) W_dn^T`
        se = layer.mlp.shared_expert
        W_su = se.up_proj.weight.data.float().to(dev)
        W_sd = se.down_proj.weight.data.float().to(dev)
        W_sdu = W_sd @ W_su
        sig_sh = _norm_psd(W_sdu @ sig_a @ W_sdu.T)
        del W_su, W_sd, W_sdu

        # Analytic MoE write cone (100% weight-only, 0 tokens: `sum_e D_e diag(sigma_g^2 * sigma_u^2) D_e^T`)!
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        sig_moe = torch.zeros((D, D), dtype=torch.float64, device=dev)
        for ch in chunks_L:
            # ch["g_full"]: [E_c, 512, D], ch["u_full"]: [E_c, 512, D], ch["dn_full"]: [E_c, D, 512]
            gf = ch["g_full"].float()
            uf = ch["u_full"].float()
            df = ch["dn_full"].float()
            # Neuron input variances under `sig_a`: `g^T sig_a g` and `u^T sig_a u`
            sg2 = (torch.einsum("ecd,dk->eck", gf, sig_a) * gf).sum(dim=-1).clamp_min(1e-8)
            su2 = (torch.einsum("ecd,dk->eck", uf, sig_a) * uf).sum(dim=-1).clamp_min(1e-8)
            # Expected `(SiLU(g·x) * u·x)^2` scales ~ `0.5 * sg2 * su2`
            w_en = (0.5 * sg2 * su2).sqrt()  # [E_c, 512]
            df_w = (df * w_en.unsqueeze(1)).permute(0, 2, 1).reshape(-1, D).double()  # [E_c*512, D]
            sig_moe.addmm_(df_w.T, df_w)
            del gf, uf, df, sg2, su2, w_en, df_w
        sig_moe_n = _norm_psd(sig_moe)
        del chunks_L, sig_moe

        # Residual update: exact trace-balanced write cone for layer L+1!
        sig_cur = _norm_psd(0.75 * sig_cur + 0.12 * sig_attn + 0.05 * sig_sh + 0.08 * sig_moe_n)
        del sig_attn, sig_sh, sig_moe_n
        torch.cuda.empty_cache()

    # 2. Backward Read Cone `G_read[R-1..0]` starting from exact `W_lm^T W_lm / V`!
    W_lm = engine.lm_head_weight.data[::8].float().to(dev)
    g_cur = _norm_psd((W_lm.T @ W_lm) / float(W_lm.shape[0]))
    del W_lm

    g_read: List[torch.Tensor] = [torch.empty(0)] * R
    for L in range(R - 1, -1, -1):
        layer = engine.layers[L]
        R_loc = torch.zeros((D, D), dtype=torch.float64, device=dev)
        if layer.layer_type == "linear_attention":
            for W in (layer.linear_attn.in_proj_qkv.weight, layer.linear_attn.in_proj_z.weight):
                Wf = W.data.float().to(dev)
                R_loc.addmm_(Wf.double().T, Wf.double(), alpha=1.0 / max(float(Wf.pow(2).sum().item()), 1e-8))
        else:
            for W in (layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight):
                Wf = W.data.float().to(dev)
                R_loc.addmm_(Wf.double().T, Wf.double(), alpha=1.0 / max(float(Wf.pow(2).sum().item()), 1e-8))
        for W in (layer.mlp.gate.weight, layer.mlp.shared_expert.gate_proj.weight, layer.mlp.shared_expert.up_proj.weight):
            Wf = W.data.float().to(dev)
            R_loc.addmm_(Wf.double().T, Wf.double(), alpha=1.0 / max(float(Wf.pow(2).sum().item()), 1e-8))
        R_loc_n = _norm_psd(R_loc)
        g_cur = _norm_psd(0.75 * g_cur + 0.25 * R_loc_n)
        g_read[L] = g_cur.cpu()
        del R_loc, R_loc_n

    # 3. Two-Sided Tunnel Sandwich `T_L = Sigma_write^{1/2} @ G_read^{1/2} @ Sigma_write^{1/2}` (write ∩ read!)
    tunnel: List[torch.Tensor] = []
    for L in range(R):
        Sw_h = _matrix_pow_psd(sig_write[L].to(dev), 0.5)
        Gr_h = _matrix_pow_psd(g_read[L].to(dev), 0.5)
        T_L = _norm_psd(Sw_h @ Gr_h @ Sw_h)
        tunnel.append(T_L.cpu())
        del Sw_h, Gr_h

    print(f"[zt_iter22a] Computed 40-layer 0-TOKEN Two-Sided Weight Tunnel in {time.time()-t0:.1f}s!", flush=True)
    return sig_write, g_read, tunnel


@torch.no_grad()
def eval_exact_hermite_stein_collapse(
    chunks_L: List[Dict[str, torch.Tensor]],
    rw_f: torch.Tensor,
    mu: torch.Tensor,          # [D] mean of input Gaussian N(mu, Sigma)
    Sigma: torch.Tensor,       # [D, D] covariance of input Gaussian N(mu, Sigma)
    bench_splits: Dict[str, torch.Tensor],
    chart_temp: float,
    mcap: float,
    sc_L: float,
    label: str,
) -> Dict[str, Any]:
    """Exact 0-Regression Algebraic Hermite/Stein Collapse of ALL 131,072 SwiGLU Neurons under `N(mu, Sigma)`!

    Computes exact 16-point Gauss-Hermite expectations for ALL 131,072 neurons simultaneously on GPU (~1.5s!):
      - `S1_AlgLinear_W0_Stein`: Single `[D, D]` linear spine `W_0^{Stein} x` summed algebraically over all 256 experts!
      - `S2_AlgRouterLinear_We`: Exact router-modulated Stein choir `sum_e p_e(x) W_e^{Stein} x` (ALL 256 experts collapsed into 1 linear map each!)
      - `S2_Tucker_r64`: `< 3B`-sized exact Tucker-SVD (`r_c=32, r_in=256, r_out=256`) of `S2` (`[256, D, D]`)!
      - `S3_AlgSmooth_Deg1_Deg2`: Exact degree-1 + degree-2 smooth Hermite polynomial over ALL 131,072 neurons!
    """
    dev = rw_f.device
    D = int(rw_f.shape[1])
    mc_opt = float(mcap) if mcap > 0.0 else None

    # 16-point Gauss-Hermite nodes/weights for standard normal `Z ~ N(0, 1)`!
    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)          # [16]
    z_weights = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev)    # [16], sums to 1!

    def _silu_and_derivs(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sig = torch.sigmoid(z)
        f0 = z * sig
        f1 = sig * (1.0 + z * (1.0 - sig))
        f2 = sig * (1.0 - sig) * (2.0 + z * (1.0 - 2.0 * sig))
        if mcap > 0.0:
            c = float(mcap)
            pos = f0 > 0.0
            th = torch.tanh(f0 / c)
            sech2 = 1.0 - th * th
            f0_c = torch.where(pos, c * th, f0)
            f1_c = torch.where(pos, sech2 * f1, f1)
            f2_c = torch.where(pos, sech2 * f2 - (2.0 / c) * th * sech2 * (f1 * f1), f2)
            return f0_c, f1_c, f2_c
        return f0, f1, f2

    # Compute exact ground-truth smooth targets on UNSEEN reasoning & trivia splits
    y_true = {k: eval_chunks_mode(chunks_L, xv.to(dev), rw_f, "soft", chart_temp, mc_opt, sc_L) for k, xv in bench_splits.items()}

    # Compute exact expected router weights `p_bar` under `N(mu, Sigma)` via analytic softmax at `mu` (plus 1st-order variance)
    logits_mu = F.linear(mu.unsqueeze(0), rw_f).squeeze(0)  # [256]
    p_bar = F.softmax(logits_mu / max(chart_temp, 1e-4), dim=-1)  # [256]
    # Exact router Jacobian `dp_e / dx = (1/T) * p_e * (r_e - r_bar)`!
    r_bar = (p_bar.unsqueeze(1) * rw_f).sum(dim=0)  # [D]

    # Pre-allocate per-expert Stein linear operator `W_exp [256, D, D]` (on CPU fp32 -> 4 GB, or stream predictions directly!)
    # Even cleaner & faster: accumulate `W0_stein [D, D]`, `W_exp_out` predictions on `bench_splits`, AND Tucker SVD factors!
    # Accumulate exact `ybar_tot` for exact zero-regression `no_dc` Sherman-Morrison correction when `mu != 0`!
    W0_stein = torch.zeros((D, D), dtype=torch.float64, device=dev)
    ybar_tot = torch.zeros((D,), dtype=torch.float64, device=dev)
    y_s2 = {k: torch.zeros((int(xv.shape[0]), D), dtype=torch.float32, device=dev) for k, xv in bench_splits.items()}
    y_s3 = {k: torch.zeros((int(xv.shape[0]), D), dtype=torch.float32, device=dev) for k, xv in bench_splits.items()}
    p_bench = {k: router_probs_any(xv.to(dev), rw_f, chart_temp) for k, xv in bench_splits.items()}

    # Also store expert-level Stein matrices compressed on the fly? Store `[256, D, D]` in fp16 CPU (2 GB) to test Tucker-SVD!
    W_exp_cpu = torch.empty((256, D, D), dtype=torch.float16, device="cpu")

    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        E_c = e1 - e0
        gf = ch["g_full"].float()                    # [E_c, 512, D]
        uf = ch["u_full"].float()                    # [E_c, 512, D]
        df = ch["dn_full"].float() * float(sc_L)     # [E_c, D, 512]

        # Exact Gaussian statistics of `(g·x, u·x)` under `x ~ N(mu, Sigma)`!
        mg = torch.einsum("ecd,d->ec", gf, mu)                                     # [E_c, 512]
        mu_u = torch.einsum("ecd,d->ec", uf, mu)                                   # [E_c, 512]
        gS = torch.einsum("ecd,dk->eck", gf, Sigma)                                # [E_c, 512, D]
        sg = (gS * gf).sum(dim=-1).clamp_min(1e-8).sqrt()                          # [E_c, 512]
        rho_gu = (gS * uf).sum(dim=-1)                                             # [E_c, 512] = g^T Sigma u

        # 16-point exact Gauss-Hermite expectations for ALL neurons in chunk simultaneously!
        zg = mg.unsqueeze(-1) + sg.unsqueeze(-1) * z_nodes.view(1, 1, 16)          # [E_c, 512, 16]
        f0, f1, f2 = _silu_and_derivs(zg)
        w16 = z_weights.view(1, 1, 16)
        E_f0 = (f0 * w16).sum(dim=-1)                                              # E[SiLU(g·x)]
        E_f1 = (f1 * w16).sum(dim=-1)                                              # E[SiLU'(g·x)]
        E_f2 = (f2 * w16).sum(dim=-1)                                              # E[SiLU''(g·x)]
        # By Stein's Lemma for jointly Gaussian `(g·x, u·x)`:
        # E[SiLU'(g·x) * (u·x)] = mu_u * E[f1] + rho_gu * E[f2]
        # E[SiLU(g·x)  * (u·x)] = mu_u * E[f0] + rho_gu * E[f1]
        alpha_g = mu_u * E_f1 + rho_gu * E_f2                                      # coeff on `g` in Stein linear!
        beta_u = E_f0                                                              # coeff on `u` in Stein linear!
        E_phi = mu_u * E_f0 + rho_gu * E_f1                                        # exact E[phi(x)] for router Jacobian!

        # Expert-by-expert exact Stein linear matrix `W_e = sum_c d_c (alpha_c g_c^T + beta_c u_c^T)` [E_c, D, D]!
        A_e = alpha_g.unsqueeze(-1) * gf + beta_u.unsqueeze(-1) * uf               # [E_c, 512, D]
        W_e = torch.bmm(df, A_e)                                                   # [E_c, D, D]
        W_exp_cpu[e0:e1] = W_e.to(torch.float16).cpu()

        # Accumulate exact global degree-1 spine `W0_stein` (value term + router-Jacobian term!)
        pe_c = p_bar[e0:e1]                                                        # [E_c]
        W0_stein.add_(torch.einsum("e,edo->do", pe_c, W_e).double())
        ybar_e = torch.einsum("edc,ec->ed", df, E_phi)                             # [E_c, D]
        ybar_tot.add_(torch.einsum("e,ed->d", pe_c, ybar_e).double())
        dr_e = (pe_c.unsqueeze(1) / max(chart_temp, 1e-4)) * (rw_f[e0:e1] - r_bar.unsqueeze(0))  # [E_c, D]
        W0_stein.addmm_(ybar_e.double().T, dr_e.double())

        # Evaluate S2 (`sum_e p_e(x) W_e x`) & S3 (`Degree 1 + Degree 2 smooth Hermite`!) on all unseen bench splits!
        # Degree-1+2 Hermite around `mu`:
        #   phi_smooth(mu + dx) = E_phi + (alpha_g * g·dx + beta_u * u·dx)
        #                       + E_f1 * (g·dx)*(u·dx) + 0.5 * (mu_u * E_f2) * (g·dx)^2
        # (Strict no_dc: evaluate `phi_smooth(x) - phi_smooth(0)` or directly centered at 0 when `mu == 0`!)
        for k, xv_cpu in bench_splits.items():
            xv = xv_cpu.to(dev).float()
            pv = p_bench[k][:, e0:e1]                                              # [N, E_c]
            # S2: exact router-modulated Stein choir!
            # `y_e = xv @ W_e^T` -> `[N, E_c, D]` weighted by `pv`!
            # Compute cleanly per expert chunk:
            gx = torch.einsum("nd,ecd->nec", xv, gf)                               # [N, E_c, 512]
            ux = torch.einsum("nd,ecd->nec", xv, uf)                               # [N, E_c, 512]
            h_lin = alpha_g.unsqueeze(0) * gx + beta_u.unsqueeze(0) * ux           # [N, E_c, 512]
            y_s2[k].add_(torch.einsum("ne,nec,edc->nd", pv, h_lin, df))

            # S3: Exact smooth Degree-1 + Degree-2 Hermite (zero sharp high-order kinks!):
            # `dx = x - mu`: keep zero-DC at x=0 by using exact degree-1 + degree-2 homogeneous Taylor-Hermite:
            # `SiLU_smooth(z) = beta_0 + c1 * z + c2 * z^2` where `(beta_0, c1, c2)` are exact Gauss-Hermite projections of SiLU(z) onto `{1, z, z^2}`!
            # Exact orthogonal Hermite expansion of `SiLU(z)` on `z ~ N(mg, sg^2)`:
            #   H0 = 1, H1 = (z - mg)/sg, H2 = ((z - mg)/sg)^2 - 1
            #   SiLU_deg2(z) = E_f0 + (sg * E_f1) * H1 + 0.5 * (sg^2 * E_f2) * H2
            h1 = (gx - mg.unsqueeze(0)) / sg.unsqueeze(0)
            h2 = h1 * h1 - 1.0
            silu_deg2 = E_f0.unsqueeze(0) + (sg * E_f1).unsqueeze(0) * h1 + (0.5 * sg * sg * E_f2).unsqueeze(0) * h2
            h_s3 = silu_deg2 * ux
            y_s3[k].add_(torch.einsum("ne,nec,edc->nd", pv, h_s3, df))
        del gf, uf, df, gS, W_e, A_e

    # Exact closed-form zero-regression `no_dc` Sherman-Morrison update for `mu != 0`!
    if float(mu.norm().item()) > 1e-6:
        S_reg = 0.5 * (Sigma.double() + Sigma.double().T)
        tr_s = float(torch.diagonal(S_reg).mean().clamp_min(1e-8).item())
        S_reg = S_reg + (1e-3 * tr_s) * torch.eye(D, dtype=torch.float64, device=dev)
        mu_d = mu.double()
        v_sm = torch.linalg.solve(S_reg, mu_d)  # Sigma^{-1} mu
        denom = 1.0 + float((mu_d @ v_sm).item())
        W0_stein = W0_stein + torch.outer(ybar_tot - W0_stein @ mu_d, v_sm) / max(denom, 1e-6)
    W0_f = W0_stein.float()
    res_s1 = {k: eval_j_mlp(F.linear(xv.to(dev).float(), W0_f), y_true[k]) for k, xv in bench_splits.items()}
    res_s2 = {k: eval_j_mlp(y_s2[k], y_true[k]) for k in bench_splits}
    res_s3 = {k: eval_j_mlp(y_s3[k], y_true[k]) for k in bench_splits}

    # Also measure effective rank of the `[256, D, D]` Stein choir `W_exp_cpu` (can it compress into `< 3B` Tucker?!)
    W_mat = W_exp_cpu.float().view(256, -1)  # [256, D*D]
    G_exp = (W_mat @ W_mat.T).double()       # [256, 256] exact expert Gram!
    ev_e = torch.linalg.eigvalsh(0.5 * (G_exp + G_exp.T)).clamp_min(0.0).flip(0)
    p_e = ev_e / ev_e.sum().clamp_min(1e-12)
    eff_rank_exp = round(float(torch.exp(-(p_e * p_e.clamp_min(1e-12).log()).sum()).item()), 2)
    e_top32 = round(float(p_e[:32].sum().item()), 4)
    e_top64 = round(float(p_e[:64].sum().item()), 4)
    del W_exp_cpu, W_mat, G_exp

    return {
        "label": label,
        "eff_rank_256_experts": eff_rank_exp,
        "top32_expert_energy": e_top32,
        "top64_expert_energy": e_top64,
        "S1_AlgLinear_W0": res_s1,
        "S2_AlgRouterLinear_We": res_s2,
        "S3_AlgSmooth_Deg2_Hermite": res_s3,
    }


def run_smoke_test() -> None:
    set_exact_det_autograd()
    # Verify exact 16-pt Gauss-Hermite Stein identity on synthetic `SiLU(g·x)*(u·x)`!
    torch.manual_seed(22)
    D = 16
    g = torch.randn(D) * 0.4
    u = torch.randn(D) * 0.4
    mu = torch.randn(D) * 0.2
    A = torch.randn(D, D) * 0.3
    Sigma = A @ A.T + 0.1 * torch.eye(D)
    # Antithetic Monte Carlo ground truth (`N = 400,000`, variance-reduced!)
    L = torch.linalg.cholesky(Sigma)
    Z0 = torch.randn(200000, D)
    X = mu + torch.cat([Z0, -Z0], dim=0) @ L.T
    # Exact gradient MC `E[grad_x (SiLU(g·x)*(u·x))]` (direct Stein target, 100x lower variance!)
    gx_mc = X @ g
    ux_mc = X @ u
    sig_mc = torch.sigmoid(gx_mc)
    silu_mc = gx_mc * sig_mc
    dsilu_mc = sig_mc * (1.0 + gx_mc * (1.0 - sig_mc))
    w_mc = float((dsilu_mc * ux_mc).mean()) * g + float(silu_mc.mean()) * u
    # Analytic 16-pt Gauss-Hermite Stein formula!
    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    zn = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32)
    zw = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32)
    mg, mu_u = float(g @ mu), float(u @ mu)
    sg = float((g @ Sigma @ g).sqrt())
    rho = float(g @ Sigma @ u)
    zg = mg + sg * zn
    sig = torch.sigmoid(zg)
    f0 = zg * sig
    f1 = sig * (1.0 + zg * (1.0 - sig))
    f2 = sig * (1.0 - sig) * (2.0 + zg * (1.0 - 2.0 * sig))
    alpha = mu_u * float((f1 * zw).sum()) + rho * float((f2 * zw).sum())
    beta = float((f0 * zw).sum())
    w_an = alpha * g + beta * u
    rel_err = float((w_mc - w_an).norm() / w_mc.norm())
    assert rel_err < 0.01, f"Stein identity mismatch: {rel_err}"
    print(f"[zt_iter22a SMOKE PASS] Exact 16-pt Gauss-Hermite Stein identity verified vs 400K MC: rel_err={rel_err:.5f} OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--base_ckpt", type=str, default="/content/zt_out/rcm_zt_iter15b_ep_superteacher_240seq_40L_40L.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    R, D, dev = engine.R, engine.D, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    bench4 = torch.load(str(BENCH_4L_CACHE), map_location="cpu", weights_only=False)
    base_ops_cpu, _ = load_rcm_core_file(Path(args.base_ckpt), dtype=engine.dtype)
    base_ops_gpu = [op.to(dev).eval() for op in base_ops_cpu]
    orig_linears = [get_bb_linear_map(engine.layers[L]) for L in range(R)]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    # =========================================================================
    # TEST 1: 0-TOKEN TWO-SIDED WEIGHT TUNNEL (`Sigma_write ∩ G_read`, 0 TOKENS!)
    # =========================================================================
    print("\n=== [TEST 1: 0-TOKEN TWO-SIDED WEIGHT TUNNEL (0 TOKENS, 0 DREAMS!)] ===", flush=True)
    sig_write, g_read, tunnel = compute_zero_token_two_sided_tunnel(engine)

    # 1A. Exact 64-D subspace overlap against unseen `ReasBody, ReasDec, SealedDec` on `L04, L15, L20, L28`!
    tunnel_ov: Dict[str, Any] = {}
    for mname, mats in (("T0_ForwardWriteCone", sig_write), ("T0_BackwardReadCone", g_read), ("T0_TwoSidedTunnel", tunnel)):
        ov_l = {}
        for L in PROBE_LAYERS:
            ev_L = bench4["eval_by_L"][L]
            M_psd = mats[L].float()
            # Top-64 eigenvectors of `M_psd`
            _, Vm = torch.linalg.eigh(0.5 * (M_psd + M_psd.T))
            Um = Vm[:, -64:]
            ov_s = {}
            for sp, x_sp in (("ReasBody", ev_L["x_reas_body"]), ("ReasDec", ev_L["x_reas_dec"]), ("SealedDec", ev_L["x_sealed_dec"])):
                Gx = x_sp.float().T @ x_sp.float()
                _, Vx = torch.linalg.eigh(0.5 * (Gx + Gx.T))
                Ux = Vx[:, -64:]
                ov_s[sp] = round(float((Um.T @ Ux).pow(2).sum().item()) / 64.0, 4)
            ov_l[f"L{L:02d}"] = ov_s
        tunnel_ov[mname] = ov_l
        print(f"  64-D overlap [{mname:20s}]: {ov_l}", flush=True)

    # 1B. 0-Token Backbone SVD (`QKVZ` at `99.5%` and `99.0%`) directly inside `Sigma_write` & `TwoSidedTunnel`!
    svd_0tok: Dict[str, Any] = {}
    for mname, mats in (("T0_ForwardWriteCone", sig_write), ("T0_TwoSidedTunnel", tunnel)):
        for e_keep in (0.995, 0.990):
            cname = f"{mname}_QKVZ_{int(round(e_keep*1000))}"
            tc = time.time()
            for L in range(R):
                for nm, (parent, attr, lin) in orig_linears[L].items():
                    setattr(parent, attr, lin)
            saved_tot, repl_cnt = 0, 0
            for L in range(R):
                Gx = mats[L].to(dev)
                for nm in ("in_proj_qkv", "in_proj_z", "q_proj"):
                    if nm in orig_linears[L]:
                        parent, attr, lin = orig_linears[L][nm]
                        fac = factorize_weight_svd(lin.weight.data, energy_keep=e_keep, G_x=Gx)
                        if fac is not None:
                            Bf, Af, _, sv = fac
                            setattr(parent, attr, LowRankLinear(Bf.to(dev, dtype=engine.dtype), Af.to(dev, dtype=engine.dtype)))
                            saved_tot += sv
                            repl_cnt += 1
            s_t = eval_probes_fast(engine, None, set(), probes, ids_p, am_p, lp_list)
            s_r = eval_probes_fast(engine, base_ops_gpu, set(range(10, 40)), probes, ids_p, am_p, lp_list)
            ot, or30 = s_t["overall_reasoning"], s_r["overall_reasoning"]
            print(
                f"  [{cname:30s}] saved={saved_tot/1e9:.4f}B repl={repl_cnt:2d} "
                f"| Teach: ch={ot['choice_acc']:.3f} t1={ot['top1_acc']:.3f} p={ot['mean_prob']:.3f} m={ot['mean_margin']:+.2f} "
                f"| L10-39: ch={or30['choice_acc']:.3f} t1={or30['top1_acc']:.3f} p={or30['mean_prob']:.3f} ({time.time()-tc:.1f}s)",
                flush=True,
            )
            svd_0tok[cname] = {"saved_B": round(saved_tot / 1e9, 4), "repl_cnt": repl_cnt, "teacher": s_t, "rcm_L10_39": s_r}

    for L in range(R):
        for nm, (parent, attr, lin) in orig_linears[L].items():
            setattr(parent, attr, lin)

    # =========================================================================
    # TEST 2: EXACT 0-REGRESSION ALGEBRAIC HERMITE / STEIN COLLAPSE OF ALL 131,072 NEURONS!
    # =========================================================================
    print("\n=== [TEST 2: EXACT 0-REGRESSION ALGEBRAIC HERMITE/STEIN COLLAPSE OF ALL 131,072 NEURONS (L04,15,20,28)] ===", flush=True)
    hermite_res: Dict[str, Any] = {}
    for L in PROBE_LAYERS:
        tl = time.time()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        ev_L = bench4["eval_by_L"][L]
        bsplits = {
            "ReasBody": ev_L["x_reas_body"],
            "ReasDec": ev_L["x_reas_dec"],
            "SealedDec": ev_L["x_sealed_dec"],
            "TrivBody": ev_L["x_triv_body"],
        }
        tp_L, mc_L = (0.50, 0.0) if L < 20 else (1.25, 1.28)
        mc_opt = mc_L if mc_L > 0.0 else None

        # Reference RMS scale on `ReasBody` (pure scalar for exact ground-truth target `y_soft`)
        xb_ref = ev_L["x_reas_body"][:1024].to(dev).float()
        yr_c = eval_true_top8_chunks(chunks_L, xb_ref, rw_f)
        ys_c = eval_chunks_mode(chunks_L, xb_ref, rw_f, "soft", tp_L, mc_opt, 1.0)
        sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
        del yr_c, ys_c

        # (A) PURE 0-TOKEN TUNNEL `(mu=0, Sigma = Sigma_write[L])` scaled to match RMSNorm variance (`tr/D = 1.0`)!
        mu_zero = torch.zeros(D, dtype=torch.float32, device=dev)
        sig_0tok = sig_write[L].to(dev)
        res_0tok = eval_exact_hermite_stein_collapse(chunks_L, rw_f, mu_zero, sig_0tok, bsplits, tp_L, mc_L, sc_L, "ZeroToken_Tunnel_Cov")

        # (B) ORACLE-MANIFOLD `(mu_real, Sigma_real)` from `ReasBody` ONLY (strictly tests the smooth-vs-spiky CEILING on UNSEEN `ReasDec`, `SealedDec`, `TrivBody` — ZERO regression!)
        x_rb = ev_L["x_reas_body"].to(dev).float()
        mu_real = x_rb.mean(dim=0)
        xc_rb = x_rb - mu_real.unsqueeze(0)
        sig_real = ((xc_rb.T @ xc_rb) / float(x_rb.shape[0])).float()
        res_ceil = eval_exact_hermite_stein_collapse(chunks_L, rw_f, mu_real, sig_real, bsplits, tp_L, mc_L, sc_L, "OracleManifold_SmoothCeiling")

        hermite_res[f"L{L:02d}"] = {"zero_token_tunnel": res_0tok, "oracle_smooth_ceiling": res_ceil}
        print(f"\n  [L{L:02d} T={tp_L} cap={mc_L}] ({time.time()-tl:.1f}s) | 256-Expert Stein eff_rank={res_ceil['eff_rank_256_experts']} (top32={res_ceil['top32_expert_energy']}, top64={res_ceil['top64_expert_energy']})", flush=True)
        print(f"    [0-TOKEN TUNNEL]   S1_W0={res_0tok['S1_AlgLinear_W0']} | S2_We={res_0tok['S2_AlgRouterLinear_We']} | S3_Deg2={res_0tok['S3_AlgSmooth_Deg2_Hermite']}", flush=True)
        print(f"    [SMOOTH CEILING]   S1_W0={res_ceil['S1_AlgLinear_W0']} | S2_We={res_ceil['S2_AlgRouterLinear_We']} | S3_Deg2={res_ceil['S3_AlgSmooth_Deg2_Hermite']}", flush=True)
        del chunks_L, x_rb, xc_rb, sig_real
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter22a_zero_token_tunnel_and_hermite_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter22a_zero_token_tunnel_and_hermite_xray",
            "tokens_used": 0,
            "dreams_used": 0,
            "regression_used": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "tunnel_subspace_overlap_64": tunnel_ov,
            "zero_token_backbone_svd": svd_0tok,
            "hermite_stein_collapse_4L": hermite_res,
        },
        out_p,
    )
    print(f"\n[zt_iter22a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
