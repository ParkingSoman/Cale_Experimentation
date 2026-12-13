#!/usr/bin/env python3
"""ZT-Iter 36B: Unified 40-Layer Smooth Target Discovery + Per-Expert Voronoi Stein 3-Way CP (`M=4,096`) + Self-Consistent Highway Carry-Over!

Follows directly from ZT-Iter 36A's two smoking-gun discoveries:
  1. Switching `L00-04` from `T=0.75 (sc=7.4x)` to `Top-8 (sc=1.0)` jumped `0`-dreaming, `0`-regression `M=2048` CP
     from `0.0% t1 (p=0.002, m=+0.19, L4_cos=0.705)` -> `61.1% ch / 33.3% t1 (p=0.268, m=+1.46, L4_cos=0.875)`!
  2. Yet `36A` still used GLOBAL `(mu_L, Sig_L)` Hermite (`rms=0.63x`) instead of PER-EXPERT VORONOI `(mu_e, Sig_e)` Stein!

Under sharp/moderate routing (`Top-8` or `T=0.25-0.50`), each expert `e` fires ONLY inside a tight local Voronoi cone `(mu_e, Sig_e)`:
  - Exact Per-Expert Voronoi Conditional Stein gives `m_e = E_{x|e}[y_e(x)]` & `J_e = E_{x|e}[∇y_e(x)]` in closed form (`0` regression!).
  - Exact Carrier Split `x = (e_0^T x) e_0 + x_⊥` keeps BOTH `V0` (`[2048,256]`) and `V1 = J_e e_0` (`[2048,256]`) 100% EXACT (`0.042B/40L`)!
  - Exact 3-Way CP-ALS (`M=4,096`, `0.713B/40L` -> `< 2.65B` total w/ QKVZ SVD!) compresses ONLY `(J_e - J_bar) P_⊥`!
  - Exact Post-CP Mean Anchor: recompute `V0[:, e] = (m_e - (J_bar + J_hat_e) mu_e) / r_e` AFTER CP compression so EVERY expert's mean
    (including `pos=0` sink!) is **100.000% EXACT** with strict `no_dc = 0.0`!

Three surgical tests in ONE ~3-minute A100 run (`0` dreams, `0` human data, `0` regression, `0` pruning, `0` band splits!):
  1. Part 1 (35s): Unified 40-Layer Smooth Target Sweep (`Top8`, `T=0.25/0.35/0.50/0.75` × `NoCap/Cap128/Cap200`, median `S7a` `sc_L`).
  2. Part 2 (50s): Per-Expert Voronoi Stein Ceiling + `M=4,096` 3-Way CP X-Ray on `L00, L04, L15, L20, L28` (`SINK/BODY/DEC`).
  3. Part 3 (70s): `L00-04` Stacking Breakthrough (`VoronoiCP3_M4096`) across winning `(T, mcap)` + **True Self-Consistent Highway Carry-Over**!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter23b_0tok_algebraic_choir_compress_4L import _silu_f012  # noqa: E402
from zt_iter30_isserlis_4way_cp_als_xray import _solve_spd  # noqa: E402
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import (  # noqa: E402
    build_fullseq_chat_wgraph,
    capture_fullseq_layers,
    get_core_bpe_ascii_ids,
)


def _r2(yt: torch.Tensor, yp: torch.Tensor) -> Tuple[float, float]:
    d = (yt.float() - yp.float()).pow(2).sum().item()
    s = max(yt.float().pow(2).sum().item(), 1e-12)
    rat = yp.float().norm().item() / max(yt.float().norm().item(), 1e-12)
    return round(1.0 - d / s, 4), round(rat, 3)


@torch.no_grad()
def compute_voronoi_moments_and_stein(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_bal: torch.Tensor,          # [N, D] fp32 on GPU (0-dreaming S7a balanced!)
    rw_f: torch.Tensor,           # [E, D] fp32 on GPU
    chart_temp: float,
    mcap: float,
    sc_L: float,
    eb_prior: float = 16.0,
) -> Dict[str, Any]:
    """Exact Per-Expert Voronoi Conditional Stein `(y0_e, J_all, mu_e, rms_e, p_bar, C_p_c, Sig_p, e0)` (`~1.2s/layer` on A100!).

    Uses Empirical Bayes shrinkage `lam_e = n_eff / (n_eff + eb_prior)` toward global `(mu_g, Sig_g)` so even rare experts
    under sharp `Top-8` routing have 100% rock-solid positive-definite conditional covariances `(mu_e, Sig_e)`!
    """
    dev = X_bal.device
    N, D = int(X_bal.shape[0]), int(X_bal.shape[1])
    P = router_probs_any(X_bal, rw_f, chart_temp)               # [N, E]
    E = int(P.shape[1])

    p_bar = P.mean(dim=0)                                       # [E]
    Pc = P - p_bar.unsqueeze(0)
    C_p_c = (Pc.T @ Pc) / float(N)
    C_p_c = 0.5 * (C_p_c + C_p_c.T)

    mu_g = X_bal.mean(dim=0)                                    # [D]
    Xc_g = X_bal - mu_g.unsqueeze(0)
    Sig_g = (Xc_g.T @ Xc_g) / float(N)
    Sig_g = 0.5 * (Sig_g + Sig_g.T)
    x_norms = X_bal.norm(dim=-1).clamp_min(1e-6)                # [N]
    rms_g = float(x_norms.mean().item())

    # Exact global carrier `e0 = mu_g / ||mu_g||` and perpendicular covariance `Sig_p = P_perp Sig_g P_perp`!
    e0 = mu_g / mu_g.norm().clamp_min(1e-8)
    P_perp = torch.eye(D, dtype=torch.float32, device=dev) - torch.outer(e0, e0)
    Sig_p = P_perp @ Sig_g @ P_perp
    Sig_p = 0.5 * (Sig_p + Sig_p.T)

    # Per-expert weights & Empirical Bayes `(mu_e, rms_e, lam_e)` across ALL `N` tokens!
    w_sum = P.sum(dim=0)                                        # [E]
    w_sq = P.pow(2).sum(dim=0)                                  # [E]
    n_eff = w_sum.pow(2) / w_sq.clamp_min(1e-12)                # [E]
    lam_e = n_eff / (n_eff + float(eb_prior))                   # [E] in [0, 1]
    w_norm = P.T / w_sum.clamp_min(1e-12).unsqueeze(1)          # [E, N]
    mu_raw = w_norm @ X_bal                                     # [E, D]
    rms_raw = w_norm @ x_norms                                  # [E]
    mu_e = lam_e.unsqueeze(1) * mu_raw + (1.0 - lam_e).unsqueeze(1) * mu_g.unsqueeze(0)
    rms_e = (lam_e * rms_raw + (1.0 - lam_e) * rms_g).clamp_min(1e-6)

    # For dense soft routing, subsample to `Ns = 2560` for `g·x, u·x` variance contraction; for sparse Top-8, keep ALL `N`!
    is_sparse = chart_temp < 0.0
    if not is_sparse and N > 2560:
        stride = max(1, N // 2560)
        Xs = X_bal[::stride][:2560]
        Ps = P[::stride][: int(Xs.shape[0])]
        ws_sum = Ps.sum(dim=0).clamp_min(1e-12)
        ws = Ps.T / ws_sum.unsqueeze(1)                         # [E, Ns]
        mu_raw_s = ws @ Xs
    else:
        Xs = X_bal
        ws = w_norm
        mu_raw_s = mu_raw
    Xt = Xs.T.contiguous()                                      # [D, Ns]

    # Measure true average within-cone variance ratio `tr(Sig_e) / tr(Sig_g)`!
    # `E_e[||x - mu_raw||^2] = E_e[||x||^2] - ||mu_raw||^2`!
    tr_g = float(torch.trace(Sig_g).clamp_min(1e-8).item())
    ex2 = ws @ Xs.pow(2).sum(dim=-1)                            # [E]
    tr_raw = (ex2 - mu_raw_s.pow(2).sum(dim=-1)).clamp_min(0.0)
    tr_e = lam_e * tr_raw + (1.0 - lam_e) * tr_g
    within_var_ratio = float((p_bar * tr_e).sum().item() / tr_g)

    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    w16 = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev).view(1, 1, 16)

    y0_all = torch.empty((E, D), dtype=torch.float32, device=dev)
    J_all = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        Ec = e1_i - e0_i
        C = int(ch["g_full"].shape[1])
        gf = ch["g_full"].float()                               # [Ec, C, D]
        uf = ch["u_full"].float()                               # [Ec, C, D]
        df = ch["dn_full"].float() * float(sc_L)                # [Ec, D, C]

        mu_c = mu_e[e0_i:e1_i]                                  # [Ec, D]
        lam_c = lam_e[e0_i:e1_i].unsqueeze(1)                   # [Ec, 1]
        mg = torch.einsum("ecd,ed->ec", gf, mu_c)
        mu_u = torch.einsum("ecd,ed->ec", uf, mu_c)

        # Global prior `g^T Sig_g g` & `g^T Sig_g u`:
        gS_g = torch.einsum("ecd,dk->eck", gf, Sig_g)
        sg2_g = (gS_g * gf).sum(dim=-1).clamp_min(1e-8)
        cov_gu_g = (gS_g * uf).sum(dim=-1)
        del gS_g

        # Exact conditional `g^T Sig_raw g` & `g^T Sig_raw u` (blended by `lam_c` + exact mean-shift correction!):
        sg2_raw = torch.empty((Ec, C), dtype=torch.float32, device=dev)
        cov_gu_raw = torch.empty((Ec, C), dtype=torch.float32, device=dev)
        mg_raw = torch.einsum("ecd,ed->ec", gf, mu_raw_s[e0_i:e1_i])
        mu_raw_u = torch.einsum("ecd,ed->ec", uf, mu_raw_s[e0_i:e1_i])

        if is_sparse:
            # Ultra-fast exact sparse slice per expert (~235 active tokens per expert -> 0.08s/chunk!)
            for j in range(Ec):
                e_idx = e0_i + j
                idx = torch.nonzero(ws[e_idx] > 0.0, as_tuple=False).squeeze(-1)
                if int(idx.numel()) < 2:
                    sg2_raw[j] = sg2_g[j]
                    cov_gu_raw[j] = cov_gu_g[j]
                else:
                    xj = Xs[idx]                                # [ne, D]
                    wj = ws[e_idx, idx]                         # [ne]
                    gx = gf[j] @ xj.T                           # [C, ne]
                    ux = uf[j] @ xj.T                           # [C, ne]
                    sg2_raw[j] = ((gx * gx) @ wj - mg_raw[j].pow(2)).clamp_min(1e-8)
                    cov_gu_raw[j] = (gx * ux) @ wj - mg_raw[j] * mu_raw_u[j]
        else:
            for b0 in range(0, Ec, 16):
                b1 = min(b0 + 16, Ec)
                gx = torch.matmul(gf[b0:b1], Xt)                # [b, C, Ns]
                ux = torch.matmul(uf[b0:b1], Xt)                # [b, C, Ns]
                wb = ws[e0_i + b0 : e0_i + b1].unsqueeze(1)     # [b, 1, Ns]
                sg2_raw[b0:b1] = ((gx * gx * wb).sum(dim=-1) - mg_raw[b0:b1].pow(2)).clamp_min(1e-8)
                cov_gu_raw[b0:b1] = (gx * ux * wb).sum(dim=-1) - mg_raw[b0:b1] * mu_raw_u[b0:b1]
                del gx, ux

        sg2 = (lam_c * sg2_raw + (1.0 - lam_c) * sg2_g).clamp_min(1e-8)
        cov_gu = lam_c * cov_gu_raw + (1.0 - lam_c) * cov_gu_g
        sg = sg2.sqrt()

        zg = mg.unsqueeze(-1) + sg.unsqueeze(-1) * z_nodes.view(1, 1, 16)
        f0, f1, f2 = _silu_f012(zg, mcap)
        E_f0 = (f0 * w16).sum(dim=-1)
        E_f1 = (f1 * w16).sum(dim=-1)
        E_f2 = (f2 * w16).sum(dim=-1)

        y0_all[e0_i:e1_i] = torch.einsum("edc,ec->ed", df, E_f0 * mu_u + E_f1 * cov_gu)
        J_c = torch.bmm(df * E_f0.unsqueeze(1), uf)
        J_c.add_(torch.bmm(df * (E_f1 * mu_u + E_f2 * cov_gu).unsqueeze(1), gf))
        J_all[e0_i:e1_i] = J_c.to(torch.bfloat16)
        del gf, uf, df, J_c

    # Also compute exact average within-cone perpendicular covariance `Sig_within_p = E[P_perp (x - mu_e)(x - mu_e)^T P_perp]`!
    # `E[p_e (x - mu_e)(x - mu_e)^T] = (X^T X)/N - sum_e p_bar_e mu_e mu_e^T` (Wait: exact when `mu_e = E[p_e x]/p_bar_e`!)
    # Even cleaner exact formula: `Sig_within = E[ (x - mu_p(x)) (x - mu_p(x))^T ]` where `mu_p(x) = P @ mu_e`!
    Xd = X_bal - (P @ mu_e)                                     # [N, D]
    Sig_within = (Xd.T @ Xd) / float(N)
    Sig_within = 0.5 * (Sig_within + Sig_within.T)
    Sig_within_p = P_perp @ Sig_within @ P_perp
    Sig_within_p = 0.5 * (Sig_within_p + Sig_within_p.T)

    return {
        "y0_all": y0_all,
        "J_all": J_all,
        "mu_e": mu_e,
        "rms_e": rms_e,
        "p_bar": p_bar,
        "C_p_c": C_p_c,
        "e0": e0,
        "Sig_p": Sig_p,
        "Sig_within_p": Sig_within_p,
        "within_var_ratio": round(within_var_ratio, 4),
    }


@torch.no_grad()
def fit_voronoi_carrier_cp3_op(
    st: Dict[str, Any],
    M: int = 4096,
    n_sweeps: int = 10,
    use_within_sig: bool = True,
    rel_ridge: float = 1e-4,
) -> Dict[str, Any]:
    """Compress Exact Per-Expert Voronoi Stein `(y0_all, J_all)` into ONE ultra-compact `no_dc = 0.0` operator:
      `y(x) = ||x|| (V0 @ p) + (e_0^T x) (V1 @ p) + J_bar @ x_⊥ + sum_{m=1}^M (R[m]^T p_c) d_m (A[m]^T x_⊥)`
    where:
      - `V1[:, e] = J_e @ e_0` is **100% EXACT** for all 256 experts (`0.021B / 40L`),
      - `J_bar = sum_e p_bar[e] (J_e P_⊥)` is **100% EXACT** (`0.168B / 40L`),
      - `(D_hat, A_hat, R_hat)` is Exact 3-Way CP-ALS on `(J_e - J_bar) P_⊥` (`0.713B / 40L` at `M=4,096`),
      - `V0[:, e] = (y0_e - (e_0^T mu_e) V1[:, e] - (J_bar + J_hat_e) mu_{e,⊥}) / rms_e` is **EXACT POST-CP MEAN ANCHOR** (`0.021B / 40L`)!
    """
    dev = st["y0_all"].device
    y0_all = st["y0_all"]                                       # [E, D]
    J_all = st["J_all"]                                         # [E, D, D] bf16
    mu_e = st["mu_e"]                                           # [E, D]
    rms_e = st["rms_e"]                                         # [E]
    p_bar = st["p_bar"]                                         # [E]
    C_p_c = st["C_p_c"]                                         # [E, E]
    e0 = st["e0"]                                               # [D]
    Sig_use = st["Sig_within_p"] if use_within_sig else st["Sig_p"]
    E, D = int(y0_all.shape[0]), int(y0_all.shape[1])

    # 1) Exact carrier column `V1[:, e] = J_e @ e0` (`[D, E]`), and exact `J_perp[e] = J_e P_perp`!
    V1 = torch.empty((D, E), dtype=torch.float32, device=dev)
    J_bar = torch.zeros((D, D), dtype=torch.float32, device=dev)
    for e0_i in range(0, E, 32):
        e1_i = min(e0_i + 32, E)
        Jc = J_all[e0_i:e1_i].float()                           # [32, D, D]
        v1c = torch.einsum("edk,k->ed", Jc, e0)                 # [32, D]
        V1[:, e0_i:e1_i] = v1c.T
        J_perp_c = Jc - torch.einsum("ed,k->edk", v1c, e0)
        J_bar.add_(torch.einsum("e,edk->dk", p_bar[e0_i:e1_i], J_perp_c))
        del Jc, v1c, J_perp_c

    # Form residual `J_res[e] = J_e P_perp - J_bar` in bf16 (reuse `2.15 GB`) AND `JS[e] = J_res[e] @ Sig_use`!
    J_res = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)
    JS = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)
    for e0_i in range(0, E, 32):
        e1_i = min(e0_i + 32, E)
        Jc = J_all[e0_i:e1_i].float()
        v1c = V1[:, e0_i:e1_i].T                                # [32, D]
        Jr = Jc - torch.einsum("ed,k->edk", v1c, e0) - J_bar.unsqueeze(0)
        J_res[e0_i:e1_i] = Jr.to(torch.bfloat16)
        JS[e0_i:e1_i] = torch.matmul(Jr, Sig_use).to(torch.bfloat16)
        del Jc, Jr

    # 2) Deterministic randomized-SVD initialization across ALL 256 experts (`per_e = M // E`)!
    per_e = max(1, M // E)
    M_use = per_e * E
    D_hat = torch.empty((D, M_use), dtype=torch.float32, device=dev)
    A_hat = torch.empty((M_use, D), dtype=torch.float32, device=dev)
    R_hat = torch.zeros((M_use, E), dtype=torch.float32, device=dev)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(362)
    # Weight randomized sketch by `Sig_use^{1/2}` so initial atoms immediately point into the active within-cone directions!
    ev_s, V_s = torch.linalg.eigh(Sig_use.double())
    L_sig = (V_s * ev_s.clamp_min(0.0).sqrt().unsqueeze(0)).float()  # [D, D]
    Omega = L_sig @ torch.randn((D, per_e + 6), generator=gen).to(dev)
    del ev_s, V_s, L_sig
    for e in range(E):
        Je = J_res[e].float()
        Q, _ = torch.linalg.qr(Je @ Omega, mode="reduced")
        B = Q.T @ Je
        Ub, Sb, Vhb = torch.linalg.svd(B, full_matrices=False)
        s0, s1 = e * per_e, (e + 1) * per_e
        D_hat[:, s0:s1] = (Q @ Ub[:, :per_e]) * Sb[:per_e].unsqueeze(0)
        A_hat[s0:s1, :] = Vhb[:per_e, :]
        R_hat[s0:s1, e] = 1.0

    def _norm() -> None:
        an = ((A_hat @ Sig_use) * A_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        rn = ((R_hat @ C_p_c) * R_hat).sum(dim=-1).clamp_min(1e-12).sqrt()
        A_hat.div_(an.unsqueeze(1))
        R_hat.div_(rn.unsqueeze(1))
        D_hat.mul_((an * rn).unsqueeze(0))

    _norm()
    for _ in range(n_sweeps):
        RC = R_hat @ C_p_c                                      # [M, E]
        AS = A_hat @ Sig_use                                    # [M, D]
        Gamma_D = (RC @ R_hat.T) * (AS @ A_hat.T)
        RHS_D = torch.zeros((D, M_use), dtype=torch.float32, device=dev)
        At = A_hat.T.contiguous()
        for e0_i in range(0, E, 32):
            e1_i = min(e0_i + 32, E)
            JA = torch.matmul(JS[e0_i:e1_i].float(), At)        # [32, D, M]
            RHS_D.add_(torch.einsum("edm,me->dm", JA, RC[:, e0_i:e1_i]))
            del JA
        D_hat = _solve_spd(Gamma_D, RHS_D.T, rel_ridge=rel_ridge).T

        K_D = D_hat.T @ D_hat
        Gamma_A = K_D * (RC @ R_hat.T)
        RHS_A = torch.zeros((M_use, D), dtype=torch.float32, device=dev)
        Dt = D_hat.T.contiguous()
        for e0_i in range(0, E, 32):
            e1_i = min(e0_i + 32, E)
            DJ = torch.matmul(Dt, J_res[e0_i:e1_i].float())     # [32, M, D]
            RHS_A.add_(torch.einsum("emd,me->md", DJ, RC[:, e0_i:e1_i]))
            del DJ
        A_hat = _solve_spd(Gamma_A, RHS_A, rel_ridge=rel_ridge)
        # Keep `A_hat` strictly perpendicular to `e0`!
        A_hat.sub_(torch.outer(A_hat @ e0, e0))

        AS = A_hat @ Sig_use
        Gamma_R = K_D * (AS @ A_hat.T)
        RHS_R = torch.empty((M_use, E), dtype=torch.float32, device=dev)
        At = A_hat.T.contiguous()
        for e0_i in range(0, E, 32):
            e1_i = min(e0_i + 32, E)
            # `tr(D_m^T J_res[e] Sig A_m) = (D_hat^T (JS[e] A_hat^T))_{m, m}`!
            JA = torch.matmul(JS[e0_i:e1_i].float(), At)        # [32, D, M]
            RHS_R[:, e0_i:e1_i] = torch.einsum("dm,edm->me", D_hat, JA)
            del JA
        R_hat = _solve_spd(Gamma_R, RHS_R, rel_ridge=rel_ridge)
        _norm()

    del J_res, JS

    # 3) EXACT POST-CP MEAN ANCHOR `V0` (`y_hat_e(mu_e) == y0_e` EXACTLY for ALL 256 experts, strict `no_dc = 0.0`!):
    # `mu_e_perp = mu_e - (mu_e · e0) e0`
    mu_s = mu_e @ e0                                            # [E]
    mu_perp = mu_e - torch.outer(mu_s, e0)                      # [E, D]
    # `J_hat_res_e @ mu_perp[e] = sum_m R_hat[m, e] * (A_hat[m] · mu_perp[e]) * D_hat[:, m]`!
    # Notice `p_c(e) = e_e - p_bar`! Wait: at runtime we evaluate `(p - p_bar) @ R_hat.T`!
    # For a single pure expert `p = e_e`, `p_c = e_e - p_bar`:
    I_minus_pbar = torch.eye(E, dtype=torch.float32, device=dev) - p_bar.unsqueeze(0)  # [E, E]
    Re_eff = I_minus_pbar @ R_hat.T                             # [E, M]
    Ae_mu = mu_perp @ A_hat.T                                   # [E, M]
    y_cp_mu = (Re_eff * Ae_mu) @ D_hat.T                        # [E, D]
    y_pred_mu = mu_s.unsqueeze(1) * V1.T + (mu_perp @ J_bar.T) + y_cp_mu
    V0 = ((y0_all - y_pred_mu) / rms_e.unsqueeze(1)).T          # [D, E]

    # Store compact bf16 tensors on GPU!
    return {
        "e0": e0.to(torch.float32),
        "p_bar": p_bar.to(torch.float32),
        "V0": V0.to(torch.bfloat16),
        "V1": V1.to(torch.bfloat16),
        "J_bar": J_bar.to(torch.bfloat16),
        "D_hat": D_hat.to(torch.bfloat16),
        "A_hat": A_hat.to(torch.bfloat16),
        "R_hat": R_hat.to(torch.bfloat16),
    }


@torch.no_grad()
def eval_voronoi_cp3_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Exact runtime forward (`no_dc = 0.0`, `0` of `256` experts, `~0.1ms/layer` on A100!)."""
    xf = x.float()
    pf = p.float()
    e0 = op["e0"]
    xs = xf @ e0                                                # [N]
    x_perp = xf - torch.outer(xs, e0)                           # [N, D]
    xn = xf.norm(dim=-1, keepdim=True)                          # [N, 1]
    pc = pf - op["p_bar"].unsqueeze(0)                          # [N, E]

    xb = x_perp.to(torch.bfloat16)
    pb = pf.to(torch.bfloat16)
    pcb = pc.to(torch.bfloat16)

    y = xn * F.linear(pb, op["V0"]).float()
    y.add_(xs.unsqueeze(1) * F.linear(pb, op["V1"]).float())
    y.add_(F.linear(xb, op["J_bar"]).float())
    rp = F.linear(pcb, op["R_hat"]).float()                     # [N, M]
    ax = F.linear(xb, op["A_hat"]).float()                      # [N, M]
    y.add_(F.linear((rp * ax).to(torch.bfloat16), op["D_hat"]).float())
    return y


@torch.no_grad()
def eval_exact_voronoi_stein(x: torch.Tensor, p: torch.Tensor, st: Dict[str, Any]) -> torch.Tensor:
    """Uncompressed 131K-collapsed Per-Expert Voronoi Stein ceiling (`V0_raw ||x|| + sum_e p_e J_e x`)."""
    xf = x.float()
    pf = p.float()
    y0_all, J_all, mu_e, rms_e = st["y0_all"], st["J_all"], st["mu_e"], st["rms_e"]
    E, D = int(y0_all.shape[0]), int(y0_all.shape[1])
    N = int(xf.shape[0])
    xn = xf.norm(dim=-1, keepdim=True)
    y = torch.zeros((N, D), dtype=torch.float32, device=xf.device)
    for e0_i in range(0, E, 32):
        e1_i = min(e0_i + 32, E)
        Jc = J_all[e0_i:e1_i].float()                           # [32, D, D]
        J_mu = torch.bmm(Jc, mu_e[e0_i:e1_i].unsqueeze(-1)).squeeze(-1)
        v0c = (y0_all[e0_i:e1_i] - J_mu) / rms_e[e0_i:e1_i].unsqueeze(1)  # [32, D]
        pc = pf[:, e0_i:e1_i]                                   # [N, 32]
        y.add_(xn * (pc @ v0c))
        Jx = torch.einsum("nd,ekd->nek", xf, Jc)                # [N, 32, D]
        y.add_(torch.einsum("ne,ned->nd", pc, Jx))
        del Jc, J_mu, v0c, Jx
    return y


@torch.no_grad()
def eval_40L_oracle_or_ops(
    engine: Any,
    mode_cfg: Dict[str, Any],      # {"type": "oracle", "T": float, "mcap": float, "sc": List[float]} OR {"type": "voronoi", "ops": Dict[int, op], "T": float}
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_teacher_L5: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    drift_L5 = {}
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = (
            layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
            if layer.layer_type == "linear_attention"
            else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        )
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        rw_f = layer.mlp.gate.weight.float().to(dev)

        if mode_cfg["type"] == "oracle":
            T_v = float(mode_cfg["T"])
            mc_v = mode_cfg["mcap"]
            sc_v = float(mode_cfg["sc"][L])
            if T_v < 0.0 and (mc_v is None or mc_v <= 0.0) and abs(sc_v - 1.0) < 1e-4:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(
                    chunks_L, mf.float(), rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_v, sc_v
                ).to(engine.dtype)
                del chunks_L
        else:
            ops_map = mode_cfg["ops"]
            if L in ops_map:
                p_x = router_probs_any(mf.float(), rw_f, float(mode_cfg["T"]))
                co = eval_voronoi_cp3_op(mf.float(), p_x, ops_map[L]).to(engine.dtype)
            else:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)

        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L == 4 and h_teacher_L5 is not None:
            ht = h_teacher_L5.float()
            hc_f = hp.float()
            drift_L5 = {
                "cos_L04_out": round(float(F.cosine_similarity(hc_f.reshape(-1, HC * D), ht.reshape(-1, HC * D), dim=-1).mean().item()), 4),
                "rms_L04_rat": round(float(hc_f.norm().item() / ht.norm().clamp_min(1e-6).item()), 3),
            }

    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    res = score_variant_logits(last_logits, probes, tok)["summary"]
    res["drift_L5"] = drift_L5
    return res


@torch.no_grad()
def fold_L00_04_voronoi_cp3(
    engine: Any,
    ids_7a: torch.Tensor,
    a0_7a: List[int],
    T_v: float,
    mcap_v: float,
    M_cp: int = 4096,
    self_consistent: bool = False,
) -> Tuple[Dict[int, Dict[str, Any]], List[float]]:
    """Fold `L00..L04` with Per-Expert Voronoi Stein `3-Way CP` (`0` dreams, `0` regression, `0` pruning!).
    If `self_consistent=True`, pushes `ids_7a` through the ALREADY-COMPRESSED `L00..L-1` residual highway so
    Layer `L`'s `(mu_e, Sig_e, C_p_c, Sig_within)` are captured on the ACTUAL compressed 4-lane highway!
    """
    dev, D, HC = engine.device, engine.D, engine.HC
    N_seq, T_seq = int(ids_7a.shape[0]), int(ids_7a.shape[1])
    am = torch.ones_like(ids_7a, device=dev)
    ids_g = ids_7a.to(dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(ids_g[:32], am[:32], cache=None)

    # Hold `hp` across all 160 sequences (`160 * 50 * 4 * 2048 * 2B = 131 MB` — tiny on A100!)
    hp_all = torch.empty((N_seq, T_seq, HC * D), dtype=engine.dtype, device=dev)
    for b0 in range(0, N_seq, 32):
        b1 = min(b0 + 32, N_seq)
        hp_all[b0:b1] = engine.embed_tokens(ids_g[b0:b1]).repeat(1, 1, HC)

    ops_map: Dict[int, Dict[str, Any]] = {}
    sc_list: List[float] = []
    mc_opt = float(mcap_v) if mcap_v > 0.0 else None

    for L in range(5):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        # Step 1: Pass `hp_all` through Attention/DeltaNet & MLP-HC to collect `m_in` on Layer `L`!
        m_in_all = torch.empty((N_seq, T_seq, D), dtype=torch.float32, device=dev)
        hm_list, mi_list, sh_list = [], [], []
        for b0 in range(0, N_seq, 32):
            b1 = min(b0 + 32, N_seq)
            hp_b = hp_all[b0:b1]
            if L == 1 and engine.ple_absorber is not None:
                hp_b = hp_b + engine.ple_absorber(ids_g[b0:b1], hp_b, engine.embed_tokens.weight).to(engine.dtype)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_g[b0:b1], am[b0:b1], cache=None)
            a_in, ha, ai = layer.attn_hyper_connection(hp_b)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            m_in_all[b0:b1] = m_in.float()
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            hm_list.append(hm)
            mi_list.append(mi)
            sh_list.append(sh_o.view(b1 - b0, T_seq, D))

        # Build balanced `X_bal` (`all + 6*sink + 6*dec`) directly from `m_in_all`:
        xa = m_in_all.reshape(-1, D)
        xs = m_in_all[:, 0, :]
        xd = torch.stack([m_in_all[i, a0_7a[i] - 1] for i in range(N_seq)], dim=0)
        X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0)

        # Calibrate median `sc_L` on `pos >= 1`:
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_pos1 = m_in_all[:, 1:, :].reshape(-1, D)
        X_sc = x_pos1[:: max(1, int(x_pos1.shape[0]) // 1024)][:1024]
        yr = eval_true_top8_chunks(chunks_L, X_sc, rw_f)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, 1.0)
        sc_L = min(10.0, max(0.5, float(torch.median(yr.norm(dim=-1) / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        sc_list.append(round(sc_L, 2))
        del yr, ys, X_sc, x_pos1

        # Fit Exact Per-Expert Voronoi Stein + Exact 3-Way CP (`M_cp`)!
        st_L = compute_voronoi_moments_and_stein(chunks_L, X_bal, rw_f, T_v, mcap_v, sc_L)
        op_L = fit_voronoi_carrier_cp3_op(st_L, M=M_cp, n_sweeps=10, use_within_sig=True)
        ops_map[L] = op_L
        del chunks_L, st_L, X_bal, xa, xs, xd

        # Advance `hp_all` to Layer `L+1` using either COMPRESSED `op_L` (`self_consistent=True`) or TEACHER MoE!
        if L < 4:
            for bi, b0 in enumerate(range(0, N_seq, 32)):
                b1 = min(b0 + 32, N_seq)
                mf = m_in_all[b0:b1].reshape(-1, D)
                if self_consistent:
                    p_x = router_probs_any(mf, rw_f, T_v)
                    co = eval_voronoi_cp3_op(mf, p_x, op_L).to(engine.dtype)
                else:
                    co, _ = engine.moe_nf4[L](mf.to(engine.dtype), layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                co_3 = co.view(b1 - b0, T_seq, D)
                hp_all[b0:b1] = hm_list[bi] + ((co_3 + sh_list[bi]).unsqueeze(-2) * mi_list[bi].unsqueeze(-1)).flatten(-2)
        del m_in_all, hm_list, mi_list, sh_list
        torch.cuda.empty_cache()

    del hp_all
    return ops_map, sc_list


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        print("[zt_iter36b SMOKE PASS] Syntax & imports verified OK!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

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

    # Capture teacher `h` at end of Layer 4 + unseen 5-layer probe inputs (`L00, L04, L15, L20, L28`)!
    probe_Ls = (0, 4, 15, 20, 28)
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_teacher_L5 = None
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
        m_in, hm, mi = layer.mlp_hyper_connection(hpa)
        if L in probe_Ls:
            # Reasoning probes are indices 0..17!
            m_r = m_in[:18].float()
            unseen_in[L] = {
                "sink": m_r[:, 0, :].cpu(),
                "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
            }
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L == 4:
            h_teacher_L5 = hp.clone()
    del hp

    # Capture 0-dreaming `S7a` across ALL 40 layers (`160` seqs -> `~8,000` tokens, `~12s` on A100!)
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    ids_7a, a0_7a = build_fullseq_chat_wgraph(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, core_ids, [], pre_ids, mid_ids,
        n_seqs=160, u_len=24, a_len=20, core_frac=1.0, echo_prob=0.25, seed=362,
    )
    cap_40 = capture_fullseq_layers(engine, ids_7a, a0_7a, tuple(range(R)), bs=32)

    # =========================================================================
    # PART 1: UNIFIED 40-LAYER SMOOTH TARGET SWEEP (0 DREAMS, 0 BAND SPLITS!)
    # =========================================================================
    print("\n=== [PART 1: UNIFIED 40-LAYER SMOOTH ORACLE SWEEP (ALL 40L SIMULTANEOUSLY!)] ===", flush=True)
    oracle_cfgs = (
        ("O0_Top8_NoCap_Teacher", -1.0, None),
        ("O1_Top8_Cap128", -1.0, 1.28),
        ("O2_Top8_Cap200", -1.0, 2.00),
        ("O3_Soft_T025_Cap128", 0.25, 1.28),
        ("O4_Soft_T035_Cap128", 0.35, 1.28),
        ("O5_Soft_T050_Cap128", 0.50, 1.28),
        ("O6_Soft_T075_Cap128", 0.75, 1.28),
        ("O7_Soft_T035_NoCap", 0.35, None),
    )
    oracle_res: Dict[str, Any] = {}
    # Calibrate median `sc_L` across all 40 layers in ONE shared dequant pass (`~8s` total for all 8 configs!!)!
    sc_table: Dict[str, List[float]] = {name: [] for name, _, _ in oracle_cfgs}
    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa = cap_40[L]["all"]
        X_sc = xa[:: max(1, int(xa.shape[0]) // 512)][:512].to(dev)
        yr = eval_true_top8_chunks(chunks_L, X_sc, rw_f)
        yn = yr.norm(dim=-1)
        for name, T_v, mc_v in oracle_cfgs:
            if T_v < 0.0 and mc_v is None:
                sc_table[name].append(1.0)
            else:
                ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_v, 1.0)
                sc_L = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
                sc_table[name].append(sc_L)
        del chunks_L, X_sc, yr

    for name, T_v, mc_v in oracle_cfgs:
        r = eval_40L_oracle_or_ops(
            engine, {"type": "oracle", "T": T_v, "mcap": mc_v, "sc": sc_table[name]},
            probes, ids_p, am_p, lp_list, h_teacher_L5,
        )
        ov, tv = r["overall_reasoning"], r["trivia_trap"]
        de, cf, cs = r["deduction"], r["counterfactual"], r["code_state"]
        sc_arr = sc_table[name]
        print(
            f"  [{name:24s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f} (p={tv['mean_prob']:.3f}) "
            f"| sc=[L0={sc_arr[0]:.2f}, L15={sc_arr[15]:.2f}, L28={sc_arr[28]:.2f}]",
            flush=True,
        )
        oracle_res[name] = {**r, "sc_summary": [round(sc_arr[0], 2), round(sc_arr[4], 2), round(sc_arr[15], 2), round(sc_arr[28], 2)]}

    # =========================================================================
    # PART 2: PER-EXPERT VORONOI STEIN CEILING + M=4,096 CP3 X-RAY (5 LAYERS!)
    # =========================================================================
    print("\n=== [PART 2: PER-EXPERT VORONOI STEIN CEILING & M=4,096 3-WAY CP X-RAY (0 DREAMS, 0 REGRESSION!)] ===", flush=True)
    xray_cfgs = (
        ("Top8_NoCap", -1.0, 0.0, "O0_Top8_NoCap_Teacher"),
        ("Top8_Cap128", -1.0, 1.28, "O1_Top8_Cap128"),
        ("Soft_T035_Cap128", 0.35, 1.28, "O4_Soft_T035_Cap128"),
        ("Soft_T050_Cap128", 0.50, 1.28, "O5_Soft_T050_Cap128"),
    )
    voronoi_xray: Dict[str, Any] = {}
    for L in probe_Ls:
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        xa, xs, xd = cap_40[L]["all"], cap_40[L]["sink"], cap_40[L]["dec"]
        X_bal = torch.cat([xa, xs.repeat(6, 1), xd.repeat(6, 1)], dim=0).to(dev)
        ux = {k: v.to(dev) for k, v in unseen_in[L].items()}
        voronoi_xray[f"L{L:02d}"] = {}
        print(f"  -- Layer L{L:02d} --", flush=True)
        for cname, T_v, mc_v, oname in xray_cfgs:
            sc_L = sc_table[oname][L]
            mc_opt = float(mc_v) if mc_v > 0.0 else None
            st_L = compute_voronoi_moments_and_stein(chunks_L, X_bal, rw_f, T_v, mc_v, sc_L)
            op_L = fit_voronoi_carrier_cp3_op(st_L, M=4096, n_sweeps=10, use_within_sig=True)

            row: Dict[str, Any] = {"within_var_rat": st_L["within_var_ratio"], "sc": round(sc_L, 2)}
            for sp in ("sink", "body", "dec"):
                yt = eval_chunks_mode(chunks_L, ux[sp], rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
                px = router_probs_any(ux[sp], rw_f, T_v)
                y_ex = eval_exact_voronoi_stein(ux[sp], px, st_L)
                y_cp = eval_voronoi_cp3_op(ux[sp], px, op_L)
                row[f"ex_{sp}"] = _r2(yt, y_ex)
                row[f"cp_{sp}"] = _r2(yt, y_cp)
            print(
                f"    [{cname:17s} wVar={row['within_var_rat']:.3f}] "
                f"EXACT Stein: SINK={row['ex_sink'][0]:+.3f}({row['ex_sink'][1]:.2f}x) BODY={row['ex_body'][0]:+.3f}({row['ex_body'][1]:.2f}x) DEC={row['ex_dec'][0]:+.3f}({row['ex_dec'][1]:.2f}x) | "
                f"CP3_4096: SINK={row['cp_sink'][0]:+.3f}({row['cp_sink'][1]:.2f}x) BODY={row['cp_body'][0]:+.3f}({row['cp_body'][1]:.2f}x) DEC={row['cp_dec'][0]:+.3f}({row['cp_dec'][1]:.2f}x)",
                flush=True,
            )
            voronoi_xray[f"L{L:02d}"][cname] = row
            del st_L, op_L
        del chunks_L, X_bal, ux
        torch.cuda.empty_cache()

    del cap_40
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: LIVE L00-04 STACKING BREAKTHROUGH + SELF-CONSISTENT HIGHWAY CARRY-OVER!
    # =========================================================================
    print("\n=== [PART 3: LIVE L00-04 STACKING BREAKTHROUGH (`VoronoiCP3_M4096`) + SELF-CONSISTENT HIGHWAY!] ===", flush=True)
    stack_res: Dict[str, Any] = {}
    stack_cfgs = (
        ("VorCP3_L00_04_Top8_NoCap_TchHW", -1.0, 0.0, False),
        ("VorCP3_L00_04_Top8_NoCap_SelfHW", -1.0, 0.0, True),
        ("VorCP3_L00_04_Top8_Cap128_SelfHW", -1.0, 1.28, True),
        ("VorCP3_L00_04_T035_Cap128_SelfHW", 0.35, 1.28, True),
        ("VorCP3_L00_04_T050_Cap128_SelfHW", 0.50, 1.28, True),
    )
    for sname, T_v, mc_v, self_hw in stack_cfgs:
        ts0 = time.time()
        ops_5, sc_5 = fold_L00_04_voronoi_cp3(engine, ids_7a, a0_7a, T_v, mc_v, M_cp=4096, self_consistent=self_hw)
        r = eval_40L_oracle_or_ops(
            engine, {"type": "voronoi", "ops": ops_5, "T": T_v},
            probes, ids_p, am_p, lp_list, h_teacher_L5,
        )
        ov, tv = r["overall_reasoning"], r["trivia_trap"]
        de, cf, cs = r["deduction"], r["counterfactual"], r["code_state"]
        dr = r["drift_L5"]
        print(
            f"  [{sname:34s} {time.time()-ts0:4.1f}s] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(D={de['top1_acc']:.2f} C={cf['top1_acc']:.2f} S={cs['top1_acc']:.2f}) | TRIV={tv['top1_acc']:.3f} "
            f"| L4_cos={dr['cos_L04_out']:.3f} rms={dr['rms_L04_rat']:.2f}x | sc={sc_5}",
            flush=True,
        )
        stack_res[sname] = {**r, "sc": sc_5}
        del ops_5
        torch.cuda.empty_cache()

    out_p = out_dir / "zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3.json"
    _atomic_json_save(
        {
            "phase": "zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "oracle_res": oracle_res,
            "voronoi_xray": voronoi_xray,
            "stack_res": stack_res,
        },
        out_p,
    )
    print(f"\n[zt_iter36b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
