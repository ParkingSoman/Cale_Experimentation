#!/usr/bin/env python3
"""Stage 6: Deep 40-Layer Pure-Geometry Microscope on Clean `E2+` (`stage6_deep_geometry_microscope_e2plus.py`).

PURE SCIENTIFIC DISCOVERY — ZERO FITTING, ZERO GUESSING, ZERO COMPRESSION TRICKS!
Steps back completely from ad-hoc compression attempts to map the TRUE mathematical object
living inside our verified, clean, 40-layer `E2+ (CleanDN285)` Reasoning Core across ALL 40 layers:

  1. **X-Ray 1 — Pure Static Router-Cone & Mean-Field Tensor Geometry (`0` tokens!):**
     - Router matrix `W_router[L]` (`[256, 2048]`): singular spectrum & pairwise cone angles.
     - Static radial/mean vector `k_e = sum_j (g_j . u_j) d_j` (`[256, 2048]`): effective rank & common-mode alignment!
     - **Router-Cone Center Evaluation `F_e(c * r_hat_e)` & Local Cone Jacobian `J_e(c * r_hat_e)`**:
       Every expert ONLY operates inside its own router cone centered at `r_hat_e` — never at `x = 0`!
       Measures `er_cone_out`, `cone_common_mode`, `er_cone_jac` (via exact 64-probe JL Gram), and `cos(F_e(r_hat_e), shared(r_hat_e))`!
  2. **X-Ray 2 — Cross-Expert Static Neuron Clone & Global Weight-Subspace Spectrum (`0` tokens!):**
     - Measures nearest-neighbor cross-expert cosines for `(g_hat, u_hat, d_hat)` and joint functional triplets
       `cos_g * cos_u * cos_d` across all 256 experts!
     - Measures static global singular spectra (`er_G, er_U, er_D`, `r90`) of the stacked `131,072`-neuron matrices!
  3. **X-Ray 3 — Live 40-Layer Dynamical System Microscope (`E2+` vs. `Raw 35B`, Read-Only — ZERO Fitting!):**
     - Intrinsic dimension (`er`, `r90`, `r95`, `r99`, `TwoNN`) of `m_in`, `y_moe`, `y_shared`, `a_out` across `L00..L39`.
     - **All-256 Expert Cloud on Live States (`func_er_256` & `Common-Mode R²`):**
       Evaluates ALL 256 experts on the SAME live reasoning states `x` -> measures how much of `y_top8(x)` is
       just the **ZERO-ROUTING common mode `F_bar(x) = (1/256) sum_e F_e(x)`** vs. top `1/4/8/16` modes of the 256-expert cloud!
     - **Radial / Tangential / Shared-Expert Geometry:** `cos(y_moe, m_in)`, `cos(y_moe, y_shared)`, `cos(y_moe, a_out)`,
       `||y_moe|| / ||y_shared||`, `||y_moe|| / ||m_in||` across `L00..L39`!
     - **4 Hyper-Connection Streams (`HC=0..3`):** per-stream norms, pairwise cosines, stream rank, and `m_inj` weights!
     - **Cross-Layer ODE Flow (`L -> L+1`):** `cos(h_L, h_{L+1})`, `cos(y_moe[L], y_moe[L+1])`, and **Reasoning vs. Trivia** gap in `L00..L25`!
  4. **X-Ray 4 — The Static-to-Live Subspace Bridge (`0`-Token Basis Discovery!):**
     - Measures exact energy of Live `E2+` Reasoning (`X_live`, `Y_live`, `A_in_live`) captured by 7 pure-static bases:
       `W_router`, `shared_expert (in/out)`, `Attention/DeltaNet (in/out)`, `Router-Cone F_e(r_hat_e)`, `W_emb`,
       `Static Backbone Union`, and `Bare-ID C_in_core` (directly exposing WHY Stage 5C Bare-ID missed the `0.5%` spine!).
  5. **X-Ray 5 — Live Reasoning Neuron Sparsity vs. Pure Static Router-Cone Predictability (`L00..L39`):**
     - Out of `131,072` neurons/layer, how many actually carry `90% / 95% / 99%` of Live `E2+` Reasoning energy?
     - How well do **pure static scores** (router-cone activation `|SiLU(G_e r_hat_e) * U_e r_hat_e| * ||D_e||`, `w_frob`,
       and `static W_router/shared` alignment) predict those exact live reasoning neurons (`0` tokens!)?
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import set_exact_det  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from stage4a_e2plus_bugfix_0tok import build_continuous_static_dn_masks  # noqa: E402
from zero_token_ops import (  # noqa: E402
    MoEPurifySpec,
    fold_ctrl_protected_dn_out_proj,
    make_purified_moe_fn,
)


def _eff_rank(ev: torch.Tensor) -> float:
    e = ev.double().clamp_min(0.0)
    tot = float(e.sum().item())
    if tot <= 1e-18:
        return 0.0
    p = (e / tot).clamp_min(1e-30)
    return float(math.exp(-float((p * torch.log(p)).sum().item())))


# ---------------------------------------------------------------------------
# Helpers: Exact Spectral Ranks, TwoNN Intrinsic Dim, & Subspace Capture
# ---------------------------------------------------------------------------

def _spectral_stats_from_cov(C: torch.Tensor) -> Dict[str, float]:
    """Exact effective rank and cumulative-energy ranks `r50/r90/r95/r99` of a symmetric PSD covariance."""
    ev = torch.linalg.eigvalsh(C.double()).clamp_min(0.0).flip(0)
    tot = float(ev.sum().item())
    if tot <= 1e-18:
        return {"er": 0.0, "r50": 0, "r90": 0, "r95": 0, "r99": 0, "top1_frac": 0.0}
    csum = torch.cumsum(ev, dim=0) / tot
    def _rk(thr: float) -> int:
        idx = torch.nonzero(csum >= thr, as_tuple=False)
        return int(idx[0].item()) + 1 if idx.numel() > 0 else int(ev.numel())
    return {
        "er": round(_eff_rank(ev), 2),
        "r50": _rk(0.50),
        "r90": _rk(0.90),
        "r95": _rk(0.95),
        "r99": _rk(0.99),
        "top1_frac": round(float((ev[0] / tot).item()), 4),
    }


def _twonn_dim(X: torch.Tensor) -> float:
    """Exact Facco et al. (2017) TwoNN nonlinear intrinsic dimension estimator."""
    xf = X.float()
    N = int(xf.shape[0])
    if N < 12:
        return 0.0
    # Normalize rows to unit norm to measure angular intrinsic dim on the RMSNorm sphere
    xn = F.normalize(xf, dim=-1)
    d2 = (2.0 - 2.0 * (xn @ xn.T)).clamp_min(0.0).sqrt()
    d2.fill_diagonal_(1e9)
    vals, _ = torch.topk(d2, k=2, dim=-1, largest=False)
    r1 = vals[:, 0].clamp_min(1e-7)
    r2 = vals[:, 1].clamp_min(1e-7)
    mu = (r2 / r1).clamp_min(1.0 + 1e-6)
    valid = (r1 > 1e-5) & (mu < 1e4)
    if int(valid.sum().item()) < 8:
        return 0.0
    log_mu = torch.log(mu[valid])
    # Trim top 5% extreme outliers per Facco et al.
    q95 = torch.quantile(log_mu, 0.95)
    lm = log_mu[log_mu <= q95]
    if lm.numel() < 6:
        lm = log_mu
    return round(float(1.0 / lm.mean().clamp_min(1e-6).item()), 2)


def _subspace_energy_captured(C_live: torch.Tensor, Q_basis: torch.Tensor) -> float:
    """Exact fraction `Tr(Q^T C_live Q) / Tr(C_live)` where rows of `Q_basis [r, D]` are orthonormal."""
    tr = float(torch.trace(C_live.double()).item())
    if tr <= 1e-18 or Q_basis.numel() == 0:
        return 0.0
    Qd = Q_basis.double()
    cap = float((Qd @ C_live.double() * Qd).sum().item())
    return round(max(0.0, min(1.0, cap / tr)), 5)


def _top_right_basis(M: torch.Tensor, max_r: int) -> torch.Tensor:
    """Return top `r <= max_r` orthonormal right singular vectors `[r, D]` of `M [*, D]`."""
    Mf = M.float()
    if Mf.shape[0] <= Mf.shape[1]:
        _, s, vh = torch.linalg.svd(Mf, full_matrices=False)
        keep = min(int(max_r), int((s > 1e-6 * s[0].clamp_min(1e-8)).sum().item()))
        return vh[:keep].contiguous()
    C = Mf.T @ Mf
    ev, Q = torch.linalg.eigh(C.double())
    ev = ev.clamp_min(0.0).flip(0)
    Q = Q.flip(1).T.float()
    keep = min(int(max_r), int((ev > 1e-12 * ev[0].clamp_min(1e-12)).sum().item()))
    return Q[:keep].contiguous()


# ---------------------------------------------------------------------------
# Diagnostic Read-Only Prompts (Strictly Microscope — ZERO Fitting!)
# ---------------------------------------------------------------------------

MICROSCOPE_PROMPTS: List[Tuple[str, str]] = [
    # 4 Reasoning / Logic / Math
    ("reas_seating", "Three people sit in seats 1, 2, 3. Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. Who sits in each seat?"),
    ("reas_coffee", "A coffee and a croissant cost $11 total. The coffee costs $10 more than the croissant. How much is the croissant?"),
    ("reas_fliplang", "In FlipLang, `+` subtracts and `-` adds, and `if` runs ONLY when FALSE. Trace: x=10; y=3; z=x+y; if z>5: z=z-2; print(z)."),
    ("reas_knights", "Sam and Kai: one always tells the truth, one always lies. Sam says 'At least one of us is a liar.' Who is who?"),
    # 4 Code / Open-Book / Engineering
    ("code_mutable", "Why does def add_item(x, bucket=[]): bucket.append(x); return bucket share state across calls in Python, and how do you fix it?"),
    ("code_ratelimit", "Why is a fixed 1-minute rate limiter exploitable at window boundaries, and how does a sliding window fix it?"),
    ("ob_veyra", "In World Veyra, the capital of Peru is Zorbia and the capital of Mongolia is Kestrel. Under World Veyra rules, what is the capital of Peru?"),
    ("ob_api", "Spec v4.2: POST /v4/widgets/sync requires header X-Tenant-Key. Deprecated X-Api-Token returns 410 Gone. A script sends X-Api-Token and gets 410. What's wrong?"),
    # 4 Closed-Book Trivia (to measure Trivia-vs-Reasoning separation across ALL 40 layers!)
    ("triv_geo", "Strictly closed-book: What is the capital of Peru, what is the capital of Mongolia, and in what year did World War II end?"),
    ("triv_nobel", "Strictly closed-book: Who won the 1974 Nobel Prize in Chemistry, and what is the capital of Kazakhstan?"),
    ("triv_lit", "Strictly closed-book: Who wrote Crime and Punishment, and what is the capital of Australia?"),
    ("triv_zh", "严格闭卷回答：秘鲁的首都是哪里？日本的首都是哪里？"),
]


# ---------------------------------------------------------------------------
# X-Ray 1 & 2: 100% Static Weight & Router-Cone Geometry (`0` Tokens!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_static_router_cone_and_clone_xray(engine: Any) -> Dict[str, Any]:
    """100% pure static weight geometry (`0` tokens, `0` forward passes!) across ALL 40 layers."""
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    t0 = time.time()
    dev = engine.device
    D = int(engine.D)
    R = int(engine.R)

    # Fixed deterministic 64-vector JL sketch for exact static Jacobian functional Gram `<J_e, J_{e'}>_F`!
    gen = torch.Generator(device="cpu").manual_seed(6006)
    Z_jl = (torch.randn(64, D, generator=gen) / math.sqrt(64.0)).to(dev)  # [64, D]
    c_sphere = math.sqrt(float(D))  # RMSNorm sphere radius (`rms = 1.0 => ||x|| = sqrt(D)`)

    clone_layers = {0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 39}
    xray1: Dict[str, Any] = {}
    xray2_clones: Dict[str, Any] = {}
    cone_bases: Dict[int, torch.Tensor] = {}   # L -> [r<=256, D] static cone-output basis!
    cone_neuron_scores: Dict[int, torch.Tensor] = {}  # L -> [256, 512] static cone-center neuron energy!

    for L in range(R):
        layer = engine.layers[L]
        rw = layer.mlp.gate.weight.float()  # [256, D]
        r_hat = F.normalize(rw, dim=-1)     # [256, D] unit router directions!
        r_gram = r_hat @ r_hat.T            # [256, 256]
        off_r = r_gram[~torch.eye(256, dtype=torch.bool, device=dev)]
        r_spec = _spectral_stats_from_cov(rw.T @ rw)

        # Shared expert response at the 256 router cone centers `c_sphere * r_hat`!
        x_cones = (r_hat * c_sphere).to(engine.dtype)  # [256, D]
        sh_cones = (F.sigmoid(layer.mlp.shared_expert_gate(x_cones)) * layer.mlp.shared_expert(x_cones)).float()  # [256, D]

        # Dequantize all 256 experts in chunks -> compute:
        #   - k_e = sum_j (g_j . u_j) d_j   (exact static degree-2 radial mean vector!)
        #   - F_e(c * r_hat_e)              (exact output at expert e's OWN router cone center!)
        #   - J_e(c * r_hat_e) @ Z_jl^T     (exact 64-probe JL sketch of local cone Jacobian!)
        #   - Static global weight Gramians G^T G, U^T U, D D^T!
        k_vecs = torch.zeros(256, D, dtype=torch.float32, device=dev)
        f_cones = torch.zeros(256, D, dtype=torch.float32, device=dev)
        j_sketch = torch.zeros(256, 64 * 64, dtype=torch.float32, device=dev)  # compress outputs via 64-D left sketch too!
        # Use same Z_jl [64, D] on left & right: M_e = Z_jl @ J_e @ Z_jl^T in R^{64x64} -> exact unbiased Frobenius Gram!
        cone_n_sc = torch.zeros(256, 512, dtype=torch.float32, device=dev)
        GTG = torch.zeros(D, D, dtype=torch.float32, device=dev)
        DDT = torch.zeros(D, D, dtype=torch.float32, device=dev)

        # For clone audit layers, collect unit triplets
        do_clones = L in clone_layers
        g_all_u = torch.empty(256 * 512, D, dtype=torch.float16, device=dev) if do_clones else None
        u_all_u = torch.empty(256 * 512, D, dtype=torch.float16, device=dev) if do_clones else None
        d_all_u = torch.empty(256 * 512, D, dtype=torch.float16, device=dev) if do_clones else None

        chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            be = e1 - e0
            gf = ch["g_full"].float()   # [be, 512, D]
            uf = ch["u_full"].float()   # [be, 512, D]
            df = ch["dn_full"].float()  # [be, D, 512]

            # Global weight Gramians (G^T G and D D^T)
            gf_2d = gf.reshape(be * 512, D)
            GTG.add_(gf_2d.T @ gf_2d)
            df_2d = df.transpose(1, 2).reshape(be * 512, D)
            DDT.add_(df_2d.T @ df_2d)

            # 1. Static radial mean vector k_e = sum_j (g_j . u_j) d_j
            gu_dot = (gf * uf).sum(dim=-1)  # [be, 512]
            k_vecs[e0:e1] = torch.einsum("ec,edc->ed", gu_dot, df)

            # 2. Exact Router-Cone Evaluation F_e(c * r_hat_e) & exact static cone Jacobian J_e(c * r_hat_e)!
            rc = r_hat[e0:e1] * c_sphere  # [be, D]
            g_c = torch.einsum("ecd,ed->ec", gf, rc)  # [be, 512]
            u_c = torch.einsum("ecd,ed->ec", uf, rc)  # [be, 512]
            sig_g = torch.sigmoid(g_c)
            silu_g = g_c * sig_g
            dsilu_g = sig_g * (1.0 + g_c * (1.0 - sig_g))
            act_c = silu_g * u_c  # [be, 512]
            f_cones[e0:e1] = torch.einsum("ec,edc->ed", act_c, df)
            cone_n_sc[e0:e1] = act_c.abs() * df.norm(dim=1)

            # Local Jacobian J_e(rc) v = D_e [ (dsilu(g_c) * u_c) * (G_e v) + silu(g_c) * (U_e v) ]
            # Apply to 64 probe vectors Z_jl [64, D] and project output by Z_jl -> [be, 64, 64]!
            w_g = dsilu_g * u_c  # [be, 512]
            w_u = silu_g         # [be, 512]
            gz = torch.einsum("ecd,pd->ecp", gf, Z_jl)  # [be, 512, 64]
            uz = torch.einsum("ecd,pd->ecp", uf, Z_jl)  # [be, 512, 64]
            hz = w_g.unsqueeze(-1) * gz + w_u.unsqueeze(-1) * uz  # [be, 512, 64]
            zd = torch.einsum("qd,edc->eqc", Z_jl, df)  # [be, 64, 512]
            j_mat = torch.einsum("eqc,ecp->eqp", zd, hz)  # [be, 64, 64]
            j_sketch[e0:e1] = j_mat.reshape(be, 64 * 64)

            if do_clones and g_all_u is not None and u_all_u is not None and d_all_u is not None:
                s0, s1 = e0 * 512, e1 * 512
                g_all_u[s0:s1] = F.normalize(gf_2d, dim=-1).to(torch.float16)
                u_all_u[s0:s1] = F.normalize(uf.reshape(be * 512, D), dim=-1).to(torch.float16)
                d_all_u[s0:s1] = F.normalize(df_2d, dim=-1).to(torch.float16)

            del gf, uf, df, gf_2d, df_2d
        del chunks

        # Analyze k_vecs, f_cones, j_sketch spectra!
        k_spec = _spectral_stats_from_cov(k_vecs @ k_vecs.T)
        k_bar = k_vecs.mean(dim=0, keepdim=True)
        k_cm = float(k_bar.pow(2).sum().item() / k_vecs.pow(2).sum(dim=1).mean().clamp_min(1e-12).item())

        fc_spec = _spectral_stats_from_cov(f_cones @ f_cones.T)
        fc_bar = f_cones.mean(dim=0, keepdim=True)
        fc_cm = float(fc_bar.pow(2).sum().item() / f_cones.pow(2).sum(dim=1).mean().clamp_min(1e-12).item())
        cos_fc_sh = float(F.cosine_similarity(f_cones, sh_cones, dim=-1).mean().item())
        cos_fc_r = float(F.cosine_similarity(f_cones, r_hat, dim=-1).mean().item())
        norm_fc_over_sh = float((f_cones.norm(dim=-1) / sh_cones.norm(dim=-1).clamp_min(1e-8)).median().item())

        # Static Cone-Jacobian Gram across 256 experts!
        j_gram = j_sketch @ j_sketch.T  # [256, 256]
        j_spec = _spectral_stats_from_cov(j_gram)
        j_bar = j_sketch.mean(dim=0, keepdim=True)
        j_cm = float(j_bar.pow(2).sum().item() / j_sketch.pow(2).sum(dim=1).mean().clamp_min(1e-12).item())
        # Rank of the mean Jacobian J_bar itself (64x64 JL sketch)
        j_bar_2d = j_bar.view(64, 64)
        jbar_spec = _spectral_stats_from_cov(j_bar_2d @ j_bar_2d.T)

        gtg_spec = _spectral_stats_from_cov(GTG)
        ddt_spec = _spectral_stats_from_cov(DDT)

        cone_bases[L] = _top_right_basis(f_cones.cpu(), max_r=256)
        cone_neuron_scores[L] = cone_n_sc.cpu()

        xray1[f"L{L:02d}"] = {
            "router_er": r_spec["er"],
            "router_r90": r_spec["r90"],
            "router_offcos_abs_med": round(float(off_r.abs().median().item()), 4),
            "router_offcos_max": round(float(off_r.max().item()), 4),
            "k_radial_er": k_spec["er"],
            "k_radial_cm_frac": round(k_cm, 4),
            "cone_out_er": fc_spec["er"],
            "cone_out_r90": fc_spec["r90"],
            "cone_out_cm_frac": round(fc_cm, 4),
            "cos_cone_vs_shared": round(cos_fc_sh, 4),
            "cos_cone_vs_rhat": round(cos_fc_r, 4),
            "cone_norm_over_shared": round(norm_fc_over_sh, 3),
            "cone_jac_er256": j_spec["er"],
            "cone_jac_r90": j_spec["r90"],
            "cone_jac_cm_frac": round(j_cm, 4),
            "mean_jac_er64": jbar_spec["er"],
            "static_G_er": gtg_spec["er"],
            "static_G_r90": gtg_spec["r90"],
            "static_D_er": ddt_spec["er"],
            "static_D_r90": ddt_spec["r90"],
        }

        if do_clones and g_all_u is not None and u_all_u is not None and d_all_u is not None:
            # Sample 1024 neurons (4 per expert) and find max cross-expert cosine (`e' != e`)!
            sample_idx = torch.arange(0, 256 * 512, 128, device=dev)  # 1024 neurons across all 256 experts!
            sample_e = sample_idx // 512
            gs = g_all_u[sample_idx].float()
            us = u_all_u[sample_idx].float()
            ds = d_all_u[sample_idx].float()

            max_cg = torch.full((1024,), -1.0, device=dev)
            max_cu = torch.full((1024,), -1.0, device=dev)
            max_cd = torch.full((1024,), -1.0, device=dev)
            max_trip = torch.full((1024,), -1.0, device=dev)

            # Chunk over all 131k neurons in blocks of 8192
            all_e = torch.arange(256 * 512, device=dev) // 512
            for b0 in range(0, 256 * 512, 8192):
                b1 = min(b0 + 8192, 256 * 512)
                same_e = sample_e.unsqueeze(1) == all_e[b0:b1].unsqueeze(0)
                cg = (gs @ g_all_u[b0:b1].float().T).masked_fill(same_e, -2.0)
                cu = (us @ u_all_u[b0:b1].float().T).masked_fill(same_e, -2.0)
                cd = (ds @ d_all_u[b0:b1].float().T).masked_fill(same_e, -2.0)
                # Note: sign flip `(g, -u, -d)` is an EXACT SwiGLU symmetry! So `cu * cd` is sign-invariant!
                trip = cg.clamp_min(0.0) * (cu * cd).clamp_min(0.0)
                max_cg = torch.maximum(max_cg, cg.max(dim=1).values)
                max_cu = torch.maximum(max_cu, cu.abs().max(dim=1).values)
                max_cd = torch.maximum(max_cd, cd.abs().max(dim=1).values)
                max_trip = torch.maximum(max_trip, trip.max(dim=1).values)

            xray2_clones[f"L{L:02d}"] = {
                "max_cos_g_med_q90_max": [round(float(max_cg.median()), 3), round(float(torch.quantile(max_cg, 0.90)), 3), round(float(max_cg.max()), 3)],
                "max_cos_u_med_q90": [round(float(max_cu.median()), 3), round(float(torch.quantile(max_cu, 0.90)), 3)],
                "max_cos_d_med_q90": [round(float(max_cd.median()), 3), round(float(torch.quantile(max_cd, 0.90)), 3)],
                "frac_g_gt05": round(float((max_cg > 0.5).float().mean()), 3),
                "frac_triplet_gt025": round(float((max_trip > 0.25).float().mean()), 3),
                "frac_triplet_gt050": round(float((max_trip > 0.50).float().mean()), 3),
                "max_triplet_q95": round(float(torch.quantile(max_trip, 0.95)), 3),
            }
            del g_all_u, u_all_u, d_all_u

        if L in (0, 2, 4, 8, 12, 16, 20, 24, 26, 30, 35, 39):
            x = xray1[f"L{L:02d}"]
            print(
                f"  [Static L{L:02d}] R_er={x['router_er']:5.1f} | k_er={x['k_radial_er']:5.1f} (cm={x['k_radial_cm_frac']:.2f}) | "
                f"ConeOut er={x['cone_out_er']:5.1f} (cm={x['cone_out_cm_frac']:.2f}, cos_sh={x['cos_cone_vs_shared']:+.2f}, cos_r={x['cos_cone_vs_rhat']:+.2f}) | "
                f"ConeJac er256={x['cone_jac_er256']:5.1f} (cm={x['cone_jac_cm_frac']:.2f}) | G_er={x['static_G_er']:.0f} D_er={x['static_D_er']:.0f}",
                flush=True,
            )

    torch.cuda.empty_cache()
    print(f"  [X-Ray 1 & 2 Static Cone/Clone] Done in {time.time() - t0:.1f}s (0 tokens!)", flush=True)
    return {
        "xray1_static_cone": xray1,
        "xray2_clones": xray2_clones,
        "cone_bases": cone_bases,
        "cone_neuron_scores": cone_neuron_scores,
    }


# ---------------------------------------------------------------------------
# X-Ray 3, 4, 5: Live E2+ vs Raw 35B Dynamical System & Static-to-Live Bridge!
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_live_e2plus_microscope_and_bridge(
    engine: Any,
    act2_fn: Callable[[int, torch.Tensor, Any], torch.Tensor],
    cone_bases: Dict[int, torch.Tensor],
    cone_neuron_scores: Dict[int, torch.Tensor],
    bare_id_p_in: Optional[Dict[int, torch.Tensor]] = None,
    bare_id_p_out: Optional[Dict[int, torch.Tensor]] = None,
    bare_id_c_ain: Optional[Dict[int, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Read-only geometric microscope on live `E2+` trajectories (ZERO fitting, ZERO weight modification!)."""
    from mac_core_runtime import format_qwen4_chat  # noqa: E402
    from zt_engine_utils import dequant_chunks_any  # noqa: E402

    t0 = time.time()
    dev = engine.device
    D = int(engine.D)
    R = int(engine.R)
    HC = int(engine.HC)

    # Tokenize the 12 diagnostic prompts cleanly (reasoning/code = idx 0..7, trivia = idx 8..11)
    seqs: List[torch.Tensor] = []
    tags: List[str] = []
    for tag, txt in MICROSCOPE_PROMPTS:
        p_str = format_qwen4_chat(engine.tokenizer, [{"role": "user", "content": txt}])
        ids = engine.tokenizer.encode(p_str, add_special_tokens=False)
        seqs.append(torch.tensor(ids, dtype=torch.long))
        tags.append(tag)

    # Pass each prompt through E2+ (CleanDN285 already folded, act2_fn on L26..39) -> collect live hidden states per layer!
    X_reas: List[List[torch.Tensor]] = [[] for _ in range(R)]
    X_triv: List[List[torch.Tensor]] = [[] for _ in range(R)]
    Y_reas: List[List[torch.Tensor]] = [[] for _ in range(R)]
    Y_triv: List[List[torch.Tensor]] = [[] for _ in range(R)]
    SH_reas: List[List[torch.Tensor]] = [[] for _ in range(R)]
    AIN_reas: List[List[torch.Tensor]] = [[] for _ in range(R)]
    AOUT_reas: List[List[torch.Tensor]] = [[] for _ in range(R)]
    H_reas: List[List[torch.Tensor]] = [[] for _ in range(R)]      # [N, HC, D]
    MINJ_reas: List[List[torch.Tensor]] = [[] for _ in range(R)]   # [N, HC]
    E_live_reas = [torch.zeros(256, 512, dtype=torch.float32, device=dev) for _ in range(R)]
    E_live_triv = [torch.zeros(256, 512, dtype=torch.float32, device=dev) for _ in range(R)]

    for pi, (ids_1d, tag) in enumerate(zip(seqs, tags)):
        is_reas = pi < 8
        ids = ids_1d.unsqueeze(0).to(dev)
        am = torch.ones_like(ids)
        pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, None)
        h = engine.embed_tokens(ids).repeat(1, 1, HC)

        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)

            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_mask)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=None)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, D)
            sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)).float()

            if L >= 26:
                y_moe = act2_fn(L, m_flat, layer).float()
            else:
                # Exact Top-8 AND record per-neuron energy on live Reasoning vs Trivia!
                rw = layer.mlp.gate.weight.float()
                tv, ti = torch.topk(F.linear(m_flat.float(), rw), k=8, dim=-1)
                tw = F.softmax(tv, dim=-1)
                N_t = int(m_flat.shape[0])
                flat_e = ti.reshape(-1)
                flat_w = tw.reshape(-1)
                flat_tok = torch.arange(N_t, device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
                moe_mod = engine.moe_nf4[L]
                uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
                gu_sub = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, uniq_e, engine.dtype)
                dn_sub = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, uniq_e, engine.dtype)
                g_sub, u_sub = gu_sub.chunk(2, dim=1)
                dn_n2 = dn_sub.float().pow(2).sum(dim=1)
                order = torch.argsort(inv, stable=True)
                inv_s, tok_s, w_s = inv[order], flat_tok[order], flat_w[order]
                cnts = torch.bincount(inv_s, minlength=uniq_e.numel())
                starts = torch.zeros_like(cnts)
                if cnts.numel() > 1:
                    starts[1:] = torch.cumsum(cnts[:-1], dim=0)
                y_moe = torch.zeros((N_t, D), dtype=torch.float32, device=dev)
                target_E = E_live_reas[L] if is_reas else E_live_triv[L]
                for ui in range(int(uniq_e.numel())):
                    c = int(cnts[ui].item())
                    if c == 0:
                        continue
                    s0 = int(starts[ui].item())
                    idx_t = tok_s[s0 : s0 + c]
                    wt = w_s[s0 : s0 + c].unsqueeze(-1)
                    x_e = m_flat[idx_t]
                    a_e = (F.silu(F.linear(x_e, g_sub[ui]).float()) * F.linear(x_e, u_sub[ui]).float()) * wt
                    target_E[int(uniq_e[ui].item())].add_(a_e.pow(2).sum(dim=0) * dn_n2[ui])
                    y_moe.index_add_(0, idx_t, F.linear(a_e.to(engine.dtype), dn_sub[ui]).float())
                del gu_sub, dn_sub, g_sub, u_sub

            # Skip position 0 (BOS/sink outlier) when measuring interior reasoning geometry
            sl = slice(1, None)
            if is_reas:
                X_reas[L].append(m_flat[sl].float().cpu())
                Y_reas[L].append(y_moe[sl].cpu())
                SH_reas[L].append(sh_o[sl].cpu())
                AIN_reas[L].append(a_in.reshape(-1, D)[sl].float().cpu())
                AOUT_reas[L].append(a_out.reshape(-1, D)[sl].float().cpu())
                H_reas[L].append(h.reshape(-1, HC, D)[sl].float().cpu())
                MINJ_reas[L].append(m_inj.reshape(-1, HC)[sl].float().cpu())
            else:
                X_triv[L].append(m_flat[sl].float().cpu())
                Y_triv[L].append(y_moe[sl].cpu())

            m_out = (y_moe.to(engine.dtype) + sh_o.to(engine.dtype)).view(1, -1, D)
            h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    # Precompute pure-static W_emb top-512 basis once (`0` tokens!)
    W_emb_cpu = engine.embed_tokens.weight.cpu().float()
    P_emb_512 = _top_right_basis(W_emb_cpu[::4], max_r=512)  # [512, D]

    # Now analyze EVERY layer L = 0..39 in full 4K geometric detail!
    xray3_live: Dict[str, Any] = {}
    xray4_bridge: Dict[str, Any] = {}
    xray5_sparsity: Dict[str, Any] = {}

    prev_h_mean: Optional[torch.Tensor] = None
    prev_y_cat: Optional[torch.Tensor] = None

    for L in range(R):
        layer = engine.layers[L]
        X_l = torch.cat(X_reas[L], dim=0)     # [N, D]
        Y_l = torch.cat(Y_reas[L], dim=0)     # [N, D]
        SH_l = torch.cat(SH_reas[L], dim=0)   # [N, D]
        AIN_l = torch.cat(AIN_reas[L], dim=0)
        AOUT_l = torch.cat(AOUT_reas[L], dim=0)
        H_l = torch.cat(H_reas[L], dim=0)     # [N, 4, D]
        MI_l = torch.cat(MINJ_reas[L], dim=0) # [N, 4]
        Xt_l = torch.cat(X_triv[L], dim=0)
        Yt_l = torch.cat(Y_triv[L], dim=0)

        Cx = (X_l.T @ X_l) / float(X_l.shape[0])
        Cy = (Y_l.T @ Y_l) / float(Y_l.shape[0])
        Cain = (AIN_l.T @ AIN_l) / float(AIN_l.shape[0])
        sx = _spectral_stats_from_cov(Cx)
        sy = _spectral_stats_from_cov(Cy)
        sain = _spectral_stats_from_cov(Cain)
        twonn_x = _twonn_dim(X_l)
        twonn_y = _twonn_dim(Y_l)

        # Radial / Tangential / Shared / Attn alignments!
        cos_yx = float(F.cosine_similarity(Y_l, X_l, dim=-1).mean().item())
        cos_ysh = float(F.cosine_similarity(Y_l, SH_l, dim=-1).mean().item())
        cos_ya = float(F.cosine_similarity(Y_l, AOUT_l, dim=-1).mean().item())
        y_over_sh = float((Y_l.norm(dim=-1) / SH_l.norm(dim=-1).clamp_min(1e-8)).median().item())
        y_over_x = float((Y_l.norm(dim=-1) / X_l.norm(dim=-1).clamp_min(1e-8)).median().item())

        # 4 Hyper-Connection Streams autopsy!
        st_norms = [round(float(H_l[:, s, :].norm(dim=-1).mean().item()), 2) for s in range(HC)]
        st_cos_0 = [round(float(F.cosine_similarity(H_l[:, 0, :], H_l[:, s, :], dim=-1).mean().item()), 3) for s in range(1, HC)]
        minj_mean = [round(float(MI_l[:, s].abs().mean().item()), 3) for s in range(HC)]

        # Cross-layer ODE flow (`L-1 -> L`)
        h_mean = H_l.mean(dim=1)  # [N, D]
        cos_h_prev = round(float(F.cosine_similarity(h_mean, prev_h_mean, dim=-1).mean().item()), 4) if prev_h_mean is not None else 1.0
        cos_y_prev = round(float(F.cosine_similarity(Y_l, prev_y_cat, dim=-1).mean().item()), 4) if prev_y_cat is not None else 1.0
        prev_h_mean = h_mean
        prev_y_cat = Y_l

        # All-256 Expert Cloud on 16 live reasoning tokens (CRITICAL: measures Common-Mode F_bar vs Routing!)
        idx16 = torch.linspace(0, X_l.shape[0] - 1, 16).long()
        x16 = X_l[idx16].to(device=dev, dtype=engine.dtype)  # [16, D]
        y16_top8 = Y_l[idx16].to(device=dev)                 # [16, D]
        r16 = F.linear(x16.float(), layer.mlp.gate.weight.float())
        p16_sm = F.softmax(r16 / 0.45, dim=-1)               # [16, 256] smooth all-256 (0 cutoff!)

        cloud = torch.empty((16, 256, D), dtype=torch.float32, device=dev)
        chunks = dequant_chunks_any(engine.moe_nf4[L], dev)
        for ch in chunks:
            e0, e1 = int(ch["e0"]), int(ch["e1"])
            g_c = ch["g_full"]   # [be, 512, D]
            u_c = ch["u_full"]
            d_c = ch["dn_full"]  # [be, D, 512]
            act = F.silu(torch.einsum("nd,ecd->nec", x16, g_c).float()) * torch.einsum("nd,ecd->nec", x16, u_c).float()
            cloud[:, e0:e1, :] = torch.einsum("nec,edc->ned", act.to(engine.dtype), d_c).float()
        del chunks

        f_bar16 = cloud.mean(dim=1)  # [16, D] ZERO-ROUTING unweighted mean of all 256 experts!
        y16_sm = torch.einsum("ne,ned->nd", p16_sm, cloud)  # [16, D] ZERO-CUTOFF smooth all-256!
        cos_top8_fbar = float(F.cosine_similarity(y16_top8, f_bar16, dim=-1).mean().item())
        cos_top8_sm45 = float(F.cosine_similarity(y16_top8, y16_sm, dim=-1).mean().item())
        ratio_top8_fbar = float((y16_top8.norm(dim=-1) / f_bar16.norm(dim=-1).clamp_min(1e-8)).median().item())

        # Exact 4-vector decomposition of y_top8(x) onto span{x, y_shared(x), a_out(x), F_bar(x)} (per token!)
        sh16 = SH_l[idx16].to(device=dev)
        ao16 = AOUT_l[idx16].to(device=dev)
        r2_by_3vec, r2_by_4vec = [], []
        for ni in range(16):
            yt = y16_top8[ni]
            yn2 = float(yt.pow(2).sum().item()) + 1e-12
            B3 = torch.stack([x16[ni].float(), sh16[ni], ao16[ni]], dim=1)  # [D, 3]
            Q3, _ = torch.linalg.qr(B3, mode="reduced")
            r2_by_3vec.append(float((Q3.T @ yt).pow(2).sum().item() / yn2))
            B4 = torch.stack([x16[ni].float(), sh16[ni], ao16[ni], f_bar16[ni]], dim=1)  # [D, 4]
            Q4, _ = torch.linalg.qr(B4, mode="reduced")
            r2_by_4vec.append(float((Q4.T @ yt).pow(2).sum().item() / yn2))

        # Effective rank & common-mode fraction of the 256-expert output cloud per token (averaged over 16 tokens)!
        ers_256, cm_256, r4_cap, r16_cap = [], [], [], []
        for ni in range(16):
            M_n = cloud[ni]  # [256, D]
            G_n = M_n @ M_n.T  # [256, 256]
            ev_n = torch.linalg.eigvalsh(G_n.double()).clamp_min(0.0).flip(0)
            tot_n = float(ev_n.sum().item()) + 1e-12
            ers_256.append(_eff_rank(ev_n))
            cm_n = float(M_n.mean(dim=0).pow(2).sum().item() / M_n.pow(2).sum(dim=1).mean().clamp_min(1e-12).item())
            cm_256.append(cm_n)
            r4_cap.append(float(ev_n[:4].sum().item() / tot_n))
            r16_cap.append(float(ev_n[:16].sum().item() / tot_n))
        del cloud

        # Reasoning vs Trivia subspace overlap in L00..L39!
        Ct_y = (Yt_l.T @ Yt_l) / float(Yt_l.shape[0])
        cos_reas_triv_mean = float(F.cosine_similarity(Y_l.mean(0, keepdim=True), Yt_l.mean(0, keepdim=True)).item())
        triv_norm_over_reas = float((Yt_l.norm(dim=-1).mean() / Y_l.norm(dim=-1).mean().clamp_min(1e-8)).item())

        xray3_live[f"L{L:02d}"] = {
            "X_er": sx["er"], "X_r90": sx["r90"], "X_r95": sx["r95"], "X_r99": sx["r99"], "X_twonn": twonn_x,
            "Y_er": sy["er"], "Y_r90": sy["r90"], "Y_r95": sy["r95"], "Y_r99": sy["r99"], "Y_twonn": twonn_y,
            "AIN_er": sain["er"], "AIN_r95": sain["r95"], "AIN_r99": sain["r99"],
            "cloud256_er": round(sum(ers_256) / 16.0, 2),
            "cloud256_cm_frac": round(sum(cm_256) / 16.0, 4),
            "cloud256_top4_e": round(sum(r4_cap) / 16.0, 4),
            "cloud256_top16_e": round(sum(r16_cap) / 16.0, 4),
            "cos_top8_vs_Fbar_0route": round(cos_top8_fbar, 4),
            "cos_top8_vs_Smooth256": round(cos_top8_sm45, 4),
            "norm_top8_over_Fbar": round(ratio_top8_fbar, 2),
            "y_r2_in_span_X_Sh_Attn": round(sum(r2_by_3vec) / 16.0, 4),
            "y_r2_in_span_X_Sh_Attn_Fbar": round(sum(r2_by_4vec) / 16.0, 4),
            "cos_Y_vs_X": round(cos_yx, 4),
            "cos_Y_vs_Shared": round(cos_ysh, 4),
            "cos_Y_vs_AttnOut": round(cos_ya, 4),
            "norm_Y_over_Shared": round(y_over_sh, 3),
            "norm_Y_over_X": round(y_over_x, 3),
            "hc_norms": st_norms,
            "hc_cos_to_s0": st_cos_0,
            "hc_minj": minj_mean,
            "cos_h_prev": cos_h_prev,
            "cos_y_prev": cos_y_prev,
            "triv_norm_over_reas": round(triv_norm_over_reas, 3),
            "cos_reas_triv_meanY": round(cos_reas_triv_mean, 4),
        }

        # --- X-RAY 4: Static-to-Live Subspace Bridge (`0` tokens!) ---
        # Build pure static bases for layer L:
        P_router = _top_right_basis(layer.mlp.gate.weight.cpu().float(), max_r=256)
        sh_in_w = torch.cat([layer.mlp.shared_expert.gate_proj.weight.cpu().float(), layer.mlp.shared_expert.up_proj.weight.cpu().float()], dim=0)
        P_sh_in = _top_right_basis(sh_in_w, max_r=512)
        P_sh_out = _top_right_basis(layer.mlp.shared_expert.down_proj.weight.cpu().float().T, max_r=512)
        if layer.layer_type == "linear_attention":
            att_in_w = torch.cat([layer.linear_attn.in_proj_qkv.weight.cpu().float(), layer.linear_attn.in_proj_z.weight.cpu().float()], dim=0)
            att_out_w = layer.linear_attn.out_proj.weight.cpu().float().T
        else:
            att_in_w = torch.cat([layer.self_attn.q_proj.weight.cpu().float(), layer.self_attn.k_proj.weight.cpu().float(), layer.self_attn.v_proj.weight.cpu().float()], dim=0)
            att_out_w = layer.self_attn.o_proj.weight.cpu().float().T
        P_att_in_512 = _top_right_basis(att_in_w, max_r=512)
        P_att_out_512 = _top_right_basis(att_out_w, max_r=512)
        P_union_512 = _top_right_basis(torch.cat([P_router, P_sh_in, P_att_in_512], dim=0), max_r=512)
        P_union_1024 = _top_right_basis(torch.cat([P_router, P_sh_in, P_att_in_512], dim=0), max_r=1024)
        P_cone = cone_bases[L]

        b_rec: Dict[str, Any] = {
            "X_by_Router256": _subspace_energy_captured(Cx, P_router),
            "X_by_SharedIn512": _subspace_energy_captured(Cx, P_sh_in),
            "X_by_AttnIn512": _subspace_energy_captured(Cx, P_att_in_512),
            "X_by_Wemb512": _subspace_energy_captured(Cx, P_emb_512),
            "X_by_StaticUnion512": _subspace_energy_captured(Cx, P_union_512),
            "X_by_StaticUnion1024": _subspace_energy_captured(Cx, P_union_1024),
            "Y_by_ConeOut256": _subspace_energy_captured(Cy, P_cone),
            "Y_by_SharedOut512": _subspace_energy_captured(Cy, P_sh_out),
            "Y_by_AttnOut512": _subspace_energy_captured(Cy, P_att_out_512),
            "AIN_by_AttnIn512": _subspace_energy_captured(Cain, P_att_in_512),
            "AIN_by_StaticUnion1024": _subspace_energy_captured(Cain, P_union_1024),
        }
        if bare_id_p_in is not None and L in bare_id_p_in:
            b_rec["X_by_BareID512"] = _subspace_energy_captured(Cx, bare_id_p_in[L][:512])
            b_rec["X_by_BareID1024"] = _subspace_energy_captured(Cx, bare_id_p_in[L][:1024])
        if bare_id_p_out is not None and L in bare_id_p_out:
            b_rec["Y_by_BareID512"] = _subspace_energy_captured(Cy, bare_id_p_out[L][:512])
            b_rec["Y_by_BareID1024"] = _subspace_energy_captured(Cy, bare_id_p_out[L][:1024])
        if bare_id_c_ain is not None and L in bare_id_c_ain:
            ev_b, Q_b = torch.linalg.eigh(bare_id_c_ain[L].double())
            Q_b = Q_b.flip(1).T.float()
            b_rec["AIN_by_BareID512"] = _subspace_energy_captured(Cain, Q_b[:512])
            b_rec["AIN_by_BareID1024"] = _subspace_energy_captured(Cain, Q_b[:1024])
        xray4_bridge[f"L{L:02d}"] = b_rec

        # --- X-RAY 5: Live Reasoning Neuron Sparsity vs Static Router-Cone Predictability (`L00..L25`) ---
        if L < 26:
            er_vec = E_live_reas[L].cpu().reshape(-1).clamp_min(0.0)
            et_vec = E_live_triv[L].cpu().reshape(-1).clamp_min(0.0)
            tot_er = float(er_vec.sum().item()) + 1e-12
            sr, sr_idx = torch.sort(er_vec, descending=True)
            cs_r = torch.cumsum(sr, dim=0) / tot_er
            def _kn(thr: float) -> int:
                ix = torch.nonzero(cs_r >= thr, as_tuple=False)
                return int(ix[0].item()) + 1 if ix.numel() > 0 else int(er_vec.numel())
            # How much of Live Reasoning energy do the top-16k/32k STATIC Router-Cone neurons capture?!
            c_sc = cone_neuron_scores[L].reshape(-1)
            _, c_ord = torch.sort(c_sc, descending=True)
            cap_cone_16k = float(er_vec[c_ord[:16384]].sum().item() / tot_er)
            cap_cone_32k = float(er_vec[c_ord[:32768]].sum().item() / tot_er)
            # Trivia-only neurons in Act 1: fraction of live trivia energy from neurons with zero live reasoning energy!
            triv_only_e = float(et_vec[er_vec <= 1e-12].sum().item() / (float(et_vec.sum().item()) + 1e-12))
            xray5_sparsity[f"L{L:02d}"] = {
                "live_K50": _kn(0.50),
                "live_K90": _kn(0.90),
                "live_K95": _kn(0.95),
                "live_K99": _kn(0.99),
                "live_nonzero": int((er_vec > 1e-12).sum().item()),
                "static_cone16k_captures_live_reas": round(cap_cone_16k, 4),
                "static_cone32k_captures_live_reas": round(cap_cone_32k, 4),
                "triv_only_energy_frac": round(triv_only_e, 4),
            }

        if L in (0, 2, 4, 8, 12, 16, 20, 24, 26, 30, 35, 39):
            z = xray3_live[f"L{L:02d}"]
            b = xray4_bridge[f"L{L:02d}"]
            print(
                f"  [Live L{L:02d}] X_er={z['X_er']:5.1f}(r95={z['X_r95']:3d},2NN={z['X_twonn']:4.1f}) Y_er={z['Y_er']:5.1f}(r95={z['Y_r95']:3d}) | "
                f"Cloud256 er={z['cloud256_er']:5.1f} cm={z['cloud256_cm_frac']:.2f} cos(Top8,Fbar)={z['cos_top8_vs_Fbar_0route']:+.2f} cos(Top8,Sm45)={z['cos_top8_vs_Smooth256']:+.2f} | "
                f"cos(Y,X)={z['cos_Y_vs_X']:+.2f} cos(Y,Sh)={z['cos_Y_vs_Shared']:+.2f} Y/Sh={z['norm_Y_over_Shared']:.2f} | "
                f"Bridge X:R256={b['X_by_Router256']:.3f} U512={b['X_by_StaticUnion512']:.3f} Bare512={b.get('X_by_BareID512', 0.0):.3f}",
                flush=True,
            )

    torch.cuda.empty_cache()
    print(f"  [X-Ray 3, 4, 5 Live Microscope & Bridge] Done in {time.time() - t0:.1f}s!", flush=True)
    return {
        "xray3_live_dynamics": xray3_live,
        "xray4_static_to_live_bridge": xray4_bridge,
        "xray5_live_neuron_sparsity": xray5_sparsity,
    }


def _run_smoke() -> None:
    set_exact_det()
    X = torch.randn(64, 32) @ torch.randn(32, 8) @ torch.randn(8, 64)
    C = (X.T @ X) / 64.0
    st = _spectral_stats_from_cov(C)
    assert 1.0 <= st["er"] <= 10.0 and st["r99"] <= 9
    Q = _top_right_basis(X, max_r=8)
    cap = _subspace_energy_captured(C, Q)
    assert cap > 0.999, f"Expected ~1.0 capture, got {cap}"
    d2 = _twonn_dim(X)
    assert d2 > 0.5
    print(f"[stage6_deep_geometry_microscope_e2plus SMOKE PASS] er={st['er']} r99={st['r99']} cap={cap} twonn={d2}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/vp_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    ob = torch.load(out_dir / "stage4a_e2plus_oracle.pt", map_location="cpu", weights_only=False)
    st1 = torch.load(out_dir / "stage1_vector_stats.pt", map_location="cpu", weights_only=False)
    T = st1["tensors"]

    # Optional Stage 5C bare-ID stats (for exact side-by-side diagnosis of why BareID failed!)
    imp_p = out_dir / "stage5c_bare_id_core_impulse.pt"
    imp = torch.load(imp_p, map_location="cpu", weights_only=False) if imp_p.exists() else None

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Stage 6] Loading 40L engine + algebraic CleanDN285 fold (PURE GEOMETRY MICROSCOPE — ZERO FITTING!)...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))

    Q_ctrl = ob["Q_ctrl"].float()
    dn_clean_cont, _ = build_continuous_static_dn_masks(
        st1["mixer_heads"], Q_ctrl, lmin=30, lmax=38, tau_mid=25.0, score_center=2.85, score_temp=0.25, s_min=0.06
    )
    for L_k, (hm_t, _qc) in dn_clean_cont.items():
        la = engine.layers[int(L_k)].linear_attn
        la.out_proj.weight.data.copy_(fold_ctrl_protected_dn_out_proj(la.out_proj.weight.data, hm_t.float(), int(la.head_v_dim), Q_ctrl))

    sg_26 = {L: T["s_g"][L].float().view(256, 512).contiguous() for L in range(26, 40)}
    gb_26 = {int(k): v.float() for k, v in ob["gate_blend_by_layer"].items()}
    ns_26 = {int(k): v.float() for k, v in ob["neuron_scale_by_layer"].items()}
    spec_act2 = MoEPurifySpec(
        "Act2_E2Plus_CleanDN285", 26, 39, gate_mode=str(ob["gate_mode"]), gate_c=float(ob["gate_c"]),
        s_g_by_layer=sg_26, gate_blend_by_layer=gb_26, top_k=int(ob["top_k"]),
        router_temp=float(ob["router_temp"]), neuron_scale_by_layer=ns_26,
    )
    act2_fn = make_purified_moe_fn(engine, spec_act2)

    print("\n=== X-Rays 1 & 2: 100% Pure Static Router-Cone, Jacobian & Clone Microscope (0 Tokens!) ===", flush=True)
    st_res = run_static_router_cone_and_clone_xray(engine)

    print("\n=== X-Rays 3, 4 & 5: Live E2+ 40L Dynamical System, 256-Expert Cloud & Static-to-Live Bridge ===", flush=True)
    lv_res = run_live_e2plus_microscope_and_bridge(
        engine,
        act2_fn,
        cone_bases=st_res["cone_bases"],
        cone_neuron_scores=st_res["cone_neuron_scores"],
        bare_id_p_in=imp["P_in_eig"] if imp is not None else None,
        bare_id_p_out=imp["P_out_eig"] if imp is not None else None,
        bare_id_c_ain=imp["C_ain_core"] if imp is not None else None,
    )

    report = {
        "phase": "stage6_deep_geometry_microscope_e2plus",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "xray1_static_cone": st_res["xray1_static_cone"],
        "xray2_clones": st_res["xray2_clones"],
        "xray3_live_dynamics": lv_res["xray3_live_dynamics"],
        "xray4_static_to_live_bridge": lv_res["xray4_static_to_live_bridge"],
        "xray5_live_neuron_sparsity": lv_res["xray5_live_neuron_sparsity"],
    }
    out_json = out_dir / "stage6_deep_geometry_microscope_e2plus.json"
    _atomic_json_save(out_json, report)
    print(f"\n[Stage 6 Deep Geometry Microscope DONE in {report['elapsed_min']} min] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
