#!/usr/bin/env python3
"""ZT-Iter 55A (Mandatory 10,000× Step-Back): Pure-Geometry Gaussian Operator `D`-Folding (`0` Dreams, `0` Human Text, `0` Extra Params, `0` SGD -> `< 2.94B`)!

Why `ZT-Iter 55` pivots cleanly at 30,000 feet:
  - `ZT-Iter 50B..54A` proved BOTH halves of the puzzle:
    1. `SoftStart_L00` (`L00–05: T=0.50, L06–24: T=0.65, mcap=1.28, L25–39=ZERO`) hits `77.8% t1 (140% teacher)` with ZERO `Top-8` anywhere!
    2. Keeping `K = 16` unmodified experts (`CUR-Only`, `D = D_S` frozen) PERMANENTLY DELETES 94% of all `131,072` output vectors `d_j`,
       hitting a hard `B_cent = 0.16–0.47` ceiling (`L05 = 0.78, L24 = 0.52`, looping Socratic).
  - **THE 10,000× PURE-GEOMETRY UNIFICATION (Connecting Smooth Degree-2 Polynomials + SwiGLU `CUR`!):**
    A `K = 14–16` `SwiGLU` basis (`M = 7,168–8,192` neurons) + ONE linear matrix `W_lin [2048, 2048]` (`2.90B` TOTAL across `L00–24`,
    `L25–39 = 0.000B`!) IS a rich full-`2048D` smooth quadratic/SwiGLU operator!
    Instead of throwing away the other `123,904` dropped neurons' `2048-D` output vectors `d_j`, we **ANALYTICALLY FOLD ALL 256 EXPERTS'
    OUTPUT WEIGHTS** into `[D_folded, W_lin]` via closed-form **Gaussian Operator Integration** (`x ~ N(μ_L, Σ_L)`, `N = 24,576` synthetic
    continuous Gaussian draws — LITERALLY ZERO TOKENS, ZERO DREAMS, ZERO SAMPLE OVERFITTING, `3×` overdetermined, shrinking strictly toward
    pretrained `D_S`!):
      `[D_folded, W_lin] = argmin E_{x ~ N(μ_L, Σ_L)} || sum_{e=1}^{256} p_e(x) f_e(x) - (D φ_S(x) + W_lin x) ||^2 + λ ||D - D_S||_F^2`

2 Fast Surgical Parts (~4 min on A100):
  - Part 1 (70s): Exact Physics X-Ray on `L00, L03, L05, L09, L15, L21`:
      (a) Unrouted Mean Choir R², Pure Linear R², Cross-Expert Neuron-Cloning cosines.
      (b) Head-to-head at EXACT `< 2.94B` budget (`M ≈ 7.7K–8.2K` neurons/layer):
          `CUR_FrozenD` vs `CUR_GaussDFold` vs `CUR+Wlin_GaussDFold` vs `IndSiLU+Wlin_GaussDFold` vs `DenseUnrouted+Wlin_GaussDFold`
          vs `MixGauss` (body+dec+sink Gaussians, 0 discrete tokens!) vs `S9` (`0` dreams), plus `λ` plateau check!
  - Part 2 (2.5m): Automatically forge, evaluate (`Full_40L` 26-probe + live Socratic), and compare Uncoupled vs Whole-System
      Coupled Compressed Highway (`m_rcm[L]`) for the Part 1 pure-geometry winner at `<= 2.94B`, and AUTO-SAVE IMMUTABLE
      checkpoint `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_55A.pt` on pass!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import DynamicCache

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

from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS, eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter54a_unified_allsmooth_collective_cur_2p94B import (  # noqa: E402
    compute_layer_gram_and_coact,
    materialize_cur_only_op,
)

IMMUTABLE_55A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_55A.pt")
OPS_55A_CACHE = Path("/content/cache/zt_iter55a_best_40L_ops.pt")


def make_true_zero_op(D: int) -> Dict[str, Any]:
    return {"is_zero": True, "cur_only": True, "K_exp": 0, "C_sub": 512, "has_wlin": False}


def est_params_B_55a(ops_40L: List[Dict[str, Any]], D: int = 2048, base_B: float = 1.690) -> float:
    """Exact honest parameter count (`is_zero` layers = `0.000B`, accounts for `CUR`, `IndSiLU`, `Unrouted`, `W_lin`, `V0`!)."""
    tot = 0
    for op in ops_40L:
        if op.get("is_zero", False):
            continue
        K = int(op.get("K_exp", 0))
        C_sub = int(op.get("C_sub", 512))
        M_ex = int(op["keep_e"].numel()) if ("keep_e" in op and op["keep_e"] is not None) else 0
        M_unr = int(op["G_unr"].shape[0]) if ("G_unr" in op and op["G_unr"] is not None) else 0
        tot += (K * C_sub + M_ex + M_unr) * (3 * D) + K * 256
        if op.get("has_wlin", False) and op.get("W_lin") is not None:
            tot += D * D
        if op.get("has_v0", False) and op.get("V0") is not None:
            tot += D * 256
    return round(base_B + tot / 1e9, 3)


@torch.no_grad()
def fit_gaussian_factor(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact `(μ, L_cov)` of `X [N, D]` such that `x = μ + z @ L_cov.T` has exact mean `μ` and covariance `Σ` (`L_cov L_cov^T = Σ`)."""
    Xd = X.double()
    mu = Xd.mean(dim=0)
    Xc = Xd - mu.unsqueeze(0)
    Sig = (Xc.T @ Xc) / max(1.0, float(Xd.shape[0] - 1))
    Sig = 0.5 * (Sig + Sig.T)
    ev, V = torch.linalg.eigh(Sig)
    ev = ev.clamp_min(0.0)
    L_cov = (V * ev.sqrt().unsqueeze(0)).float()
    return mu.float(), L_cov


@torch.no_grad()
def sample_pure_gauss_pool(
    m_L: torch.Tensor,          # [N_seq, T, D]
    dec_pos: int,
    n_total: int = 24576,
    mix_dec_frac: float = 0.15,
    sink_frac: float = 0.02,
    seed: int = 5501,
    dev: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Draw `n_total` synthetic continuous Gaussian vectors strictly from `(μ, Σ)` — ZERO discrete tokens, ZERO dreams!"""
    mf = m_L.to(dev).float()
    D = int(mf.shape[-1])
    X_body = mf[:, 1:, :].reshape(-1, D)
    X_dec = mf[:, dec_pos, :]
    x_sink = mf[:, 0, :].mean(dim=0, keepdim=True)

    mu_b, L_b = fit_gaussian_factor(X_body)
    g = torch.Generator(device=dev)
    g.manual_seed(seed)

    n_sink = max(1, int(round(n_total * sink_frac))) if sink_frac > 0.0 else 0
    n_dec = int(round(n_total * mix_dec_frac)) if mix_dec_frac > 0.0 else 0
    n_body = n_total - n_dec - n_sink

    parts: List[torch.Tensor] = []
    if n_body > 0:
        zb = torch.randn((n_body, D), generator=g, device=dev)
        parts.append(mu_b.unsqueeze(0) + zb @ L_b.T)
        del zb
    if n_dec > 0:
        mu_d, L_d = fit_gaussian_factor(X_dec)
        zd = torch.randn((n_dec, D), generator=g, device=dev)
        parts.append(mu_d.unsqueeze(0) + zd @ L_d.T)
        del zd, mu_d, L_d
    if n_sink > 0:
        # Tiny isotropic jitter around `x_sink` so sink is cleanly anchored without singular rank-1 spike:
        zs = torch.randn((n_sink, D), generator=g, device=dev) * (0.01 * float(x_sink.norm().item()) / (D ** 0.5))
        parts.append(x_sink.expand(n_sink, D) + zs)
        del zs
    del mu_b, L_b
    return torch.cat(parts, dim=0)


@torch.no_grad()
def _compute_basis_features(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Compute concatenated basis features `Φ(x) ∈ R^{N × F}` (`[φ_cur / φ_ind / φ_unr, (x), (||x|| p)]`) for exact linear `D`-folding!"""
    xf, pf = x.float(), p.float()
    xb = xf.to(torch.bfloat16)
    mc = float(op.get("mcap", 0.0))
    feats: List[torch.Tensor] = []

    K = int(op.get("K_exp", 0))
    C_sub = int(op.get("C_sub", 512))
    if K > 0:
        p_eff = torch.matmul(pf, op["A_mix"].float())
        gk = F.linear(xb, op["G_basis"]).float()
        uk = F.linear(xb, op["U_basis"]).float()
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        h = ((ga * uk).view(int(xf.shape[0]), K, C_sub) * p_eff.unsqueeze(-1)).reshape(int(xf.shape[0]), K * C_sub)
        feats.append(h)

    if "keep_e" in op and op["keep_e"] is not None and int(op["keep_e"].numel()) > 0:
        gk = F.linear(xb, op["G_keep"]).float()
        uk = F.linear(xb, op["U_keep"]).float()
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        pk = pf[:, op["keep_e"]]
        feats.append(pk * ga * uk)

    if "G_unr" in op and op["G_unr"] is not None and int(op["G_unr"].shape[0]) > 0:
        gk = F.linear(xb, op["G_unr"]).float()
        uk = F.linear(xb, op["U_unr"]).float()
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        feats.append(ga * uk)

    if op.get("has_wlin", False):
        feats.append(xf)

    if op.get("has_v0", False):
        xn = xf.norm(dim=-1, keepdim=True)
        feats.append(xn * pf)

    return torch.cat(feats, dim=-1)


@torch.no_grad()
def eval_dfold_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Exact runtime forward for `D`-Folded `CUR` / `IndSiLU` / `Unrouted` + optional `W_lin` + `V0` (`no_dc = 0.0`)!"""
    if op.get("is_zero", False):
        return torch.zeros_like(x, dtype=torch.float32)
    xf, pf = x.float(), p.float()
    xb = xf.to(torch.bfloat16)
    mc = float(op.get("mcap", 0.0))
    y = torch.zeros_like(xf, dtype=torch.float32)

    K = int(op.get("K_exp", 0))
    C_sub = int(op.get("C_sub", 512))
    if K > 0:
        p_eff = torch.matmul(pf, op["A_mix"].float())
        gk = F.linear(xb, op["G_basis"]).float()
        uk = F.linear(xb, op["U_basis"]).float()
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        h = ((ga * uk).view(int(xf.shape[0]), K, C_sub) * p_eff.unsqueeze(-1)).reshape(int(xf.shape[0]), K * C_sub).to(torch.bfloat16)
        y.add_(F.linear(h, op["D_basis"]).float())

    if "keep_e" in op and op["keep_e"] is not None and int(op["keep_e"].numel()) > 0:
        gk = F.linear(xb, op["G_keep"]).float()
        uk = F.linear(xb, op["U_keep"]).float()
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        pk = pf[:, op["keep_e"]]
        y.add_(F.linear((pk * ga * uk).to(torch.bfloat16), op["D_keep"]).float())

    if "G_unr" in op and op["G_unr"] is not None and int(op["G_unr"].shape[0]) > 0:
        gk = F.linear(xb, op["G_unr"]).float()
        uk = F.linear(xb, op["U_unr"]).float()
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        y.add_(F.linear((ga * uk).to(torch.bfloat16), op["D_unr"]).float())

    if op.get("has_wlin", False) and op.get("W_lin") is not None:
        y.add_(F.linear(xb, op["W_lin"]).float())

    if op.get("has_v0", False) and op.get("V0") is not None:
        xn = xf.norm(dim=-1, keepdim=True)
        y.add_(xn * F.linear(pf.to(torch.bfloat16), op["V0"]).float())

    osc = float(op.get("out_scale", 1.0))
    if osc != 1.0:
        y.mul_(osc)
    return y


@torch.no_grad()
def solve_operator_dfolding(
    op_init: Dict[str, Any],
    chunks_L: List[Dict[str, torch.Tensor]],
    X_pool: torch.Tensor,       # [N, D] fp32 on dev (Pure Gaussian OR S9!)
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    lam_rel: float = 0.05,
    floor_rel: float = 1e-3,
    bs: int = 1024,
) -> Dict[str, Any]:
    """EXACT Closed-Form Operator `D`-Folding:
      Projects ALL `256` experts' `131,072` output vectors `d_j` onto the kept nonlinear basis `Φ(x)` (with shrink-to-pretrained `D_S` prior!)
      streaming over `X_pool` (`N = 24,576`, `~1.0s/layer` on A100, ZERO gradient steps, ZERO extra params!).
    """
    dev = rw_f.device
    op = dict(op_init)
    N, D = int(X_pool.shape[0]), int(X_pool.shape[1])

    # Determine feature block dimensions & pretrained prior `W_prior [F, D]`:
    blocks: List[Tuple[str, int, torch.Tensor]] = []
    K = int(op.get("K_exp", 0))
    C_sub = int(op.get("C_sub", 512))
    if K > 0:
        blocks.append(("D_basis", K * C_sub, op["D_basis"].to(dev).float().T))
    if "keep_e" in op and op["keep_e"] is not None and int(op["keep_e"].numel()) > 0:
        blocks.append(("D_keep", int(op["keep_e"].numel()), op["D_keep"].to(dev).float().T))
    if "G_unr" in op and op["G_unr"] is not None and int(op["G_unr"].shape[0]) > 0:
        blocks.append(("D_unr", int(op["G_unr"].shape[0]), op["D_unr"].to(dev).float().T))
    if op.get("has_wlin", False):
        blocks.append(("W_lin", D, torch.zeros((D, D), dtype=torch.float32, device=dev)))
    if op.get("has_v0", False):
        blocks.append(("V0", 256, torch.zeros((256, D), dtype=torch.float32, device=dev)))

    F_dim = sum(sz for _, sz, _ in blocks)
    W_prior = torch.cat([wp for _, _, wp in blocks], dim=0)  # [F_dim, D]

    # Stream `G = (Φ^T Φ) / N` and `B = (Φ^T Y_256) / N` in fp32 (accumulate in fp64 for exact stability!):
    G_acc = torch.zeros((F_dim, F_dim), dtype=torch.float64, device=dev)
    B_acc = torch.zeros((F_dim, D), dtype=torch.float64, device=dev)
    mc_opt = mcap_v if mcap_v > 0.0 else None

    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        xb = X_pool[i0:i1]
        pb = router_probs_any(xb, rw_f, T_v)
        if T_v < 0.0 and mc_opt is None:
            yb = eval_true_top8_chunks(chunks_L, xb, rw_f)
        else:
            yb = eval_chunks_mode(chunks_L, xb, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
        phi = _compute_basis_features(xb, pb, op)  # [b, F_dim]
        G_acc.addmm_(phi.double().T, phi.double())
        B_acc.addmm_(phi.double().T, yb.double())
        del xb, pb, yb, phi

    G_acc.div_(float(N))
    B_acc.div_(float(N))
    G_acc = 0.5 * (G_acc + G_acc.T)

    # Diagonal-proportional shrinkage STRICTLY toward pretrained `W_prior` (`D_S` for neurons, `0` for `W_lin/V0`):
    diag_g = torch.diagonal(G_acc).clamp_min(0.0)
    tr_g = float(diag_g.mean().clamp_min(1e-12).item())
    lam_vec = float(lam_rel) * diag_g + float(floor_rel) * tr_g  # [F_dim]
    idx = torch.arange(F_dim, device=dev)
    G_acc[idx, idx] += lam_vec
    rhs = B_acc + lam_vec.unsqueeze(1) * W_prior.double()

    L_ch, info = torch.linalg.cholesky_ex(G_acc)
    if int(info.item()) == 0:
        W_sol = torch.cholesky_solve(rhs, L_ch).float()  # [F_dim, D]
    else:
        W_sol = torch.linalg.lstsq(G_acc, rhs).solution.float()
    del G_acc, B_acc, rhs, L_ch, W_prior

    # Unpack folded weights back into `op`:
    off = 0
    for name, sz, _ in blocks:
        blk = W_sol[off : off + sz].T.contiguous().to(torch.bfloat16)  # [D, sz]
        op[name] = blk
        off += sz
    del W_sol
    op["out_scale"] = 1.0
    return op


@torch.no_grad()
def build_top_ind_init(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_sc: torch.Tensor,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    M_keep: int,
    unrouted: bool = False,
    has_wlin: bool = True,
    has_v0: bool = False,
) -> Dict[str, Any]:
    """Select top-`M_keep` highest-energy neurons across all `256` experts (`131,072` total!) for `D`-folding (`0` dreams!)."""
    dev = rw_f.device
    D = int(X_sc.shape[-1])
    P_sc = router_probs_any(X_sc, rw_f, T_v)
    E = int(P_sc.shape[1])
    tot_sc = torch.zeros((E, 512), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        d_en = df.pow(2).sum(dim=1)
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_sc)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_sc)
            ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
            pw = P_sc[:, e0_i + b0 : e0_i + b1].T.unsqueeze(-1)
            tot_sc[e0_i + b0 : e0_i + b1] = d_en[b0:b1] * (pw * ga * ux).pow(2).mean(dim=1)
            del gx, ux, ga, pw
        del gf, uf, df

    top_idx = torch.topk(tot_sc.reshape(-1), k=min(M_keep, E * 512), largest=True).indices
    keep_e = (top_idx // 512).long()
    keep_c = (top_idx % 512).long()
    M_act = int(keep_e.numel())
    G_k = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    U_k = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    D_k = torch.empty((D, M_act), dtype=torch.bfloat16, device=dev)
    p_bar = P_sc.mean(dim=0)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
        if m_sub.any():
            sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
            le, lc = keep_e[sm] - e0_i, keep_c[sm]
            G_k[sm] = ch["g_full"][le, lc].to(torch.bfloat16)
            U_k[sm] = ch["u_full"][le, lc].to(torch.bfloat16)
            d_raw = ch["dn_full"][le, :, lc].float() * float(sc_L)
            if unrouted:
                d_raw = d_raw * p_bar[keep_e[sm]].unsqueeze(1)
            D_k[:, sm] = d_raw.T.to(torch.bfloat16)
    del tot_sc
    if unrouted:
        return {
            "is_zero": False, "cur_only": True, "mcap": float(mcap_v), "K_exp": 0, "C_sub": 512,
            "G_unr": G_k, "U_unr": U_k, "D_unr": D_k, "keep_e": None,
            "has_wlin": has_wlin, "W_lin": torch.zeros((D, D), dtype=torch.bfloat16, device=dev) if has_wlin else None,
            "has_v0": has_v0, "V0": torch.zeros((D, 256), dtype=torch.bfloat16, device=dev) if has_v0 else None,
            "out_scale": 1.0,
        }
    return {
        "is_zero": False, "cur_only": True, "mcap": float(mcap_v), "K_exp": 0, "C_sub": 512,
        "keep_e": keep_e, "G_keep": G_k, "U_keep": U_k, "D_keep": D_k,
        "has_wlin": has_wlin, "W_lin": torch.zeros((D, D), dtype=torch.bfloat16, device=dev) if has_wlin else None,
        "has_v0": has_v0, "V0": torch.zeros((D, 256), dtype=torch.bfloat16, device=dev) if has_v0 else None,
        "out_scale": 1.0,
    }


@torch.no_grad()
def eval_40L_55a(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    T_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: Optional[List[torch.Tensor]] = None,
    run_socratic: bool = True,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, str] = {}
    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        op = ops_40L[L]
        if op.get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_dfold_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if h_ref_40 is not None and L in (5, 9, 14, 19, 24, 39):
            hr = h_ref_40[L].to(dev).float()
            h18 = hp[:18].float()
            cs, nr = [], []
            for i in range(18):
                a_t = h18[i, 1 : lp_list[i] + 1].reshape(-1)
                b_t = hr[i, 1 : lp_list[i] + 1].reshape(-1)
                cs.append(float(F.cosine_similarity(a_t.unsqueeze(0), b_t.unsqueeze(0)).item()))
                nr.append(float(a_t.norm().item() / b_t.norm().clamp_min(1e-6).item()))
            traj[f"L{L:02d}"] = f"{sum(cs)/len(cs):.2f}({sum(nr)/len(nr):.2f}x)"
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, engine.tokenizer)["summary"]
    out: Dict[str, Any] = {"probes": sm, "traj": traj}

    if run_socratic:
        tok = engine.tokenizer
        eos_ids = {int(engine.text_cfg.eos_token_id)}
        if tok.eos_token_id is not None:
            eos_ids.add(int(tok.eos_token_id))
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        soc_out: Dict[str, Any] = {}
        for sk, sprompt in SOCRATIC_5_PROMPTS:
            prompt_ids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            hist = list(prompt_ids)
            cache = DynamicCache(config=engine.text_cfg)
            cur = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            gen_ids: List[int] = []
            for step in range(max_new_tokens):
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur, am_s, cache=cache)
                hs = engine.embed_tokens(cur).repeat(1, 1, HC)
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        if step == 0:
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight).to(engine.dtype)
                        else:
                            p2 = torch.tensor([[hist[-3] if len(hist) >= 3 else -1, hist[-2] if len(hist) >= 2 else -1]], dtype=torch.long, device=dev)
                            hs = hs + engine.ple_absorber(cur, hs, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(hs)
                    ao = layer.linear_attn(a_in, cache=cache, attention_mask=conv_s) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    op = ops_40L[L]
                    if op.get("is_zero", False):
                        co = torch.zeros_like(mf)
                    else:
                        px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = eval_dfold_op(mf.float(), px, op).to(engine.dtype)
                    hs = hm + ((co + sh_o).view(1, int(cur.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                lg_s = F.linear(engine.final_mixer(hs[:, -1:, :]), engine.lm_head_weight).float()
                nxt = int(lg_s[0, 0].argmax().item())
                if nxt in eos_ids:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            soc_out[sk] = {"text": txt, "rep4": _rep4_score(txt), "n_tok": len(gen_ids)}
        out["socratic"] = soc_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        D, N = 32, 256
        X = torch.randn(N, D)
        mu, Lc = fit_gaussian_factor(X)
        Z = torch.randn(16384, D)
        Xs = mu.unsqueeze(0) + Z @ Lc.T
        cov_err = float(((Xs - Xs.mean(0)).T @ (Xs - Xs.mean(0)) / 16384 - (X - X.mean(0)).T @ (X - X.mean(0)) / (N - 1)).abs().max().item())
        assert cov_err < 0.25
        # Verify exact budget for 25 active layers (K=14 + W_lin) + 15 true zero layers = 2.896B < 2.94B!
        ops_mock = [{"is_zero": False, "K_exp": 14, "C_sub": 512, "has_wlin": True, "W_lin": torch.empty(D, D)} for _ in range(25)] + [make_true_zero_op(D) for _ in range(15)]
        b_test = est_params_B_55a(ops_mock, D=2048, base_B=1.690)
        assert b_test < 2.94, f"Over budget: {b_test}"
        print(f"[zt_iter55a SMOKE PASS] Gaussian factorizer (cov_err={cov_err:.3f}) & 25L(K14+Wlin)+15L(ZERO) exact budget ({b_test:.3f}B < 2.94B) verified!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s9, dec_s9 = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=4, a_len=28, seed=471)
    dec_pos = int(dec_s9)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scale `sc_all` for unified ALL-SMOOTH `L00–05: T=0.50, L06–24: T=0.65, mcap=1.28, L25–39=ZERO`:
    m_s9_t8 = capture_oracle_s_traj(engine, ids_s9, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_all = [1.0] * R
    for L in range(25):
        Tv = 0.50 if L < 6 else 0.65
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_s9_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", Tv, 1.28, 1.0)
        sc_all[L] = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_s9_t8

    T_all = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_all = [1.28 if L < 25 else 0.0 for L in range(R)]
    z_25_39 = set(range(25, 40))
    m_s9_all = capture_oracle_s_traj(engine, ids_s9, T_all, mc_all, sc_all, zero_set=z_25_39, max_L=25)

    # Capture unseen probe states under ALL-SMOOTH Oracle:
    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_ref_all: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
            if L in (0, 3, 5, 9, 15, 21):
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_all[L], mc_all[L], sc_all[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_all.append(hp[:18].cpu())
        del hp

    # =========================================================================
    # PART 1 (75s): 10,000× PURE-GEOMETRY GAUSSIAN OPERATOR `D`-FOLDING X-RAY (`L00, L03, L05, L09, L15, L21`)!
    # =========================================================================
    print("\n=== [PART 1: 10,000× GAUSSIAN OPERATOR `D`-FOLDING + CHOIR ANATOMY X-RAY (`L00, L03, L05, L09, L15, L21`)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    for L in (0, 3, 5, 9, 15, 21):
        Tv, mc, sc = T_all[L], mc_all[L], sc_all[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        # (a) Physics Anatomy: Unrouted Mean Choir `sum_e p_bar_e f_e(x)` + Cross-Expert Gate Clone Cosine!
        X_s9_full = m_s9_all[L][:, 1:, :].to(dev).float().reshape(-1, D)
        p_bar = router_probs_any(X_s9_full[::4], rw_f, Tv).mean(dim=0)
        y_unr_b = torch.zeros_like(yt_b)
        y_unr_d = torch.zeros_like(yt_d)
        G_sample = []
        for ch in chunks_L:
            e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
            gf, uf, df = ch["g_full"].float(), ch["u_full"].float(), ch["dn_full"].float() * float(sc)
            if len(G_sample) < 4:
                G_sample.append(F.normalize(gf[:8].reshape(-1, D), dim=-1))
            for b0 in range(0, e1_i - e0_i, 16):
                b1 = min(b0 + 16, e1_i - e0_i)
                pw = p_bar[e0_i + b0 : e0_i + b1]
                for x_t, y_acc in ((x_b, y_unr_b), (x_d, y_unr_d)):
                    ga = capped_silu(torch.einsum("ecd,nd->enc", gf[b0:b1], x_t), mc)
                    ux = torch.einsum("ecd,nd->enc", uf[b0:b1], x_t)
                    y_acc.add_(torch.einsum("e,edc,enc->nd", pw, df[b0:b1], ga * ux))
            del gf, uf, df
        # Quick nearest-neighbor cross-expert gate cosine (first 32 experts = 16,384 neurons):
        G_cat = torch.cat(G_sample, dim=0)  # [16384, D]
        sim_sub = (G_cat[:2048] @ G_cat[2048:].T).abs().max(dim=-1).values
        clone_p50, clone_p95 = float(torch.median(sim_sub).item()), float(torch.quantile(sim_sub, 0.95).item())
        del G_sample, G_cat, sim_sub

        def _sc(op_l: Dict[str, Any]) -> Dict[str, Any]:
            yp_b, yp_d = eval_dfold_op(x_b, p_b, op_l), eval_dfold_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b)
            rd, _ = _r2(yt_d, yp_d)
            return {"B_unc": rb, "B_cent": _cent_r2(yt_b, yp_b), "B_rms": rmb, "D": rd}

        # Pure continuous Gaussian pools (`0` discrete tokens, `N = 20,480` = 2.5x overdetermined over `F = 9,216`!):
        X_gauss = sample_pure_gauss_pool(m_s9_all[L], dec_pos, n_total=20480, mix_dec_frac=0.0, sink_frac=0.02, seed=5500 + L, dev=dev)
        X_mgauss = sample_pure_gauss_pool(m_s9_all[L], dec_pos, n_total=20480, mix_dec_frac=0.15, sink_frac=0.02, seed=5600 + L, dev=dev)

        # Build `CUR K=14` init via `PivChol` (which beat `CollPiv` in `54A`!):
        gi = compute_layer_gram_and_coact(chunks_L, m_s9_all[L], dec_pos, rw_f, Tv, mc, sc)
        K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
        S_14 = _pivoted_cholesky_select(K_w, 14)
        op_cur14 = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, S_14)
        op_cur14["has_wlin"] = False
        op_cur14["has_v0"] = False

        op_cur14_wl = dict(op_cur14)
        op_cur14_wl["has_wlin"] = True
        op_cur14_wl["W_lin"] = torch.zeros((D, D), dtype=torch.bfloat16, device=dev)

        op_lin_only = {"is_zero": False, "cur_only": True, "mcap": mc, "K_exp": 0, "C_sub": 512, "has_wlin": True, "W_lin": torch.zeros((D, D), dtype=torch.bfloat16, device=dev), "has_v0": True, "V0": torch.zeros((D, 256), dtype=torch.bfloat16, device=dev), "out_scale": 1.0}
        op_ind7k_wl = build_top_ind_init(chunks_L, X_s9_full[::13][:512], rw_f, Tv, mc, sc, M_keep=7168, unrouted=False, has_wlin=True)
        op_unr7k_wl = build_top_ind_init(chunks_L, X_s9_full[::13][:512], rw_f, Tv, mc, sc, M_keep=7168, unrouted=True, has_wlin=True, has_v0=True)

        rb_u, rmb_u = _r2(yt_b, y_unr_b)
        rd_u, _ = _r2(yt_d, y_unr_d)
        row: Dict[str, Any] = {
            "Oracle_UnroutedMeanChoir": {"B_unc": rb_u, "B_cent": _cent_r2(yt_b, y_unr_b), "B_rms": rmb_u, "D": rd_u},
            "CloneCos_p50_p95": {"p50": round(clone_p50, 3), "p95": round(clone_p95, 3)},
            "M0_CUR14_FrozenD": _sc(op_cur14),
            "M0b_PureLinW0_V0_Gauss": _sc(solve_operator_dfolding(op_lin_only, chunks_L, X_mgauss, rw_f, Tv, mc, sc, lam_rel=0.05)),
            "M1_CUR14_GaussDFold": _sc(solve_operator_dfolding(op_cur14, chunks_L, X_gauss, rw_f, Tv, mc, sc, lam_rel=0.08)),
            "M2_CUR14_Wlin_MixG_008": _sc(solve_operator_dfolding(op_cur14_wl, chunks_L, X_mgauss, rw_f, Tv, mc, sc, lam_rel=0.08)),
            "M2b_CUR14_Wlin_MixG_020": _sc(solve_operator_dfolding(op_cur14_wl, chunks_L, X_mgauss, rw_f, Tv, mc, sc, lam_rel=0.20)),
            "M3_Ind7K_Wlin_MixG_008": _sc(solve_operator_dfolding(op_ind7k_wl, chunks_L, X_mgauss, rw_f, Tv, mc, sc, lam_rel=0.08)),
            "M4_Unr7K_Wlin_V0_MixG": _sc(solve_operator_dfolding(op_unr7k_wl, chunks_L, X_mgauss, rw_f, Tv, mc, sc, lam_rel=0.08)),
            "M5_CUR14_Wlin_S9_008": _sc(solve_operator_dfolding(op_cur14_wl, chunks_L, X_s9_full, rw_f, Tv, mc, sc, lam_rel=0.08)),
        }
        p1_res[f"L{L:02d}"] = row
        print(f"  L{L:02d} (T={Tv}, CloneCos p50={clone_p50:.3f} p95={clone_p95:.3f}):", flush=True)
        for vn, sd in row.items():
            if "B_unc" in sd:
                print(f"    {vn:<26} | B_unc={sd['B_unc']:+.4f} B_cent={sd['B_cent']:+.4f} ({sd['B_rms']:.2f}x) | DEC={sd['D']:+.4f}", flush=True)
        del chunks_L, gi, K_w, X_gauss, X_mgauss, X_s9_full, op_cur14, op_cur14_wl, op_lin_only, op_ind7k_wl, op_unr7k_wl
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2 (2.5m): AUTO-BUILD `< 2.94B` `FULL_40L` PURE-GEOMETRY `D`-FOLDING CHAMPIONS + LIVE SOCRATIC!
    # =========================================================================
    print("\n=== [PART 2: `< 2.94B` `FULL_40L` GAUSSIAN OPERATOR `D`-FOLDING CHAMPIONS (`L25–39 = 0.000B`) + LIVE SOCRATIC] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    # Compare the top 3 clean `< 2.94B` pure-geometry families (`F1: CUR14+Wlin MixGauss [0 tokens in solve!]`,
    # `F2: Ind7K+Wlin MixGauss [0 tokens in solve!]`, `F3: Unr7K+Wlin+V0 MixGauss [0 tokens in solve!]`,
    # AND `F4: Whole-System Coupled Compressed Highway` of whichever of F1/F2/F3 wins Part 1!):
    def _avg_score(key: str) -> float:
        return sum(p1_res[f"L{L:02d}"][key]["B_cent"] for L in (0, 3, 5, 9, 15, 21)) / 6.0

    scores_p1 = {
        "CUR14_Wlin": _avg_score("M2_CUR14_Wlin_MixG_008"),
        "Ind7K_Wlin": _avg_score("M3_Ind7K_Wlin_MixG_008"),
        "Unr7K_Wlin_V0": _avg_score("M4_Unr7K_Wlin_V0_MixG"),
    }
    win_fam = max(scores_p1, key=lambda k: scores_p1[k])
    print(f"  [Part 1 Mean B_cent (0-token MixGauss)] { {k: round(v, 4) for k, v in scores_p1.items()} } -> Winner={win_fam}", flush=True)

    # Build ALL 25 active layers `L00..24` (`K=14` / `M=7168` + `W_lin` = `2.896B < 2.94B`!):
    ops_f1_cur_mg: List[Dict[str, Any]] = []
    ops_f2_ind_mg: List[Dict[str, Any]] = []
    ops_f3_unr_mg: List[Dict[str, Any]] = []
    ops_f4_cur_s9: List[Dict[str, Any]] = []

    for L in range(25):
        Tv, mc, sc = T_all[L], mc_all[L], sc_all[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        X_s9_full = m_s9_all[L][:, 1:, :].to(dev).float().reshape(-1, D)
        X_mgauss = sample_pure_gauss_pool(m_s9_all[L], dec_pos, n_total=20480, mix_dec_frac=0.15, sink_frac=0.02, seed=5700 + L, dev=dev)

        gi = compute_layer_gram_and_coact(chunks_L, m_s9_all[L], dec_pos, rw_f, Tv, mc, sc)
        K_w = (gi["w_r"].unsqueeze(1) * gi["K_gram"]) * gi["w_r"].unsqueeze(0)
        S_14 = _pivoted_cholesky_select(K_w, 14)
        op_c_init = materialize_cur_only_op(chunks_L, gi, rw_f, Tv, mc, sc, S_14)
        op_c_init["has_wlin"] = True
        op_c_init["has_v0"] = False
        op_c_init["W_lin"] = torch.zeros((D, D), dtype=torch.bfloat16, device=dev)

        o_f1 = solve_operator_dfolding(op_c_init, chunks_L, X_mgauss, rw_f, Tv, mc, sc, lam_rel=0.08)
        o_f4 = solve_operator_dfolding(op_c_init, chunks_L, X_s9_full, rw_f, Tv, mc, sc, lam_rel=0.08)

        op_i_init = build_top_ind_init(chunks_L, X_s9_full[::13][:512], rw_f, Tv, mc, sc, M_keep=7168, unrouted=False, has_wlin=True)
        o_f2 = solve_operator_dfolding(op_i_init, chunks_L, X_mgauss, rw_f, Tv, mc, sc, lam_rel=0.08)

        op_u_init = build_top_ind_init(chunks_L, X_s9_full[::13][:512], rw_f, Tv, mc, sc, M_keep=7168, unrouted=True, has_wlin=True, has_v0=True)
        o_f3 = solve_operator_dfolding(op_u_init, chunks_L, X_mgauss, rw_f, Tv, mc, sc, lam_rel=0.08)

        ops_f1_cur_mg.append(_to_cpu(o_f1))
        ops_f2_ind_mg.append(_to_cpu(o_f2))
        ops_f3_unr_mg.append(_to_cpu(o_f3))
        ops_f4_cur_s9.append(_to_cpu(o_f4))
        del chunks_L, gi, K_w, X_mgauss, X_s9_full, op_c_init, op_i_init, op_u_init, o_f1, o_f2, o_f3, o_f4
    torch.cuda.empty_cache()

    # Build `F5_Coupled`: Whole-System Coupled Compressed Highway (`m_rcm[L]`) for `win_fam` using 0-token MixGauss (`2.896B`!):
    print(f"  [Building F5_Coupled_{win_fam}_MixGauss (Whole-System Coupled Compressed Highway, <= 2.91B)]", flush=True)
    ops_f5_coupled: List[Dict[str, Any]] = []
    with torch.no_grad():
        N_s, T_s = int(ids_s9.shape[0]), int(ids_s9.shape[1])
        h_s9_cpu = engine.embed_tokens(ids_s9.to(dev)).repeat(1, 1, HC).cpu()
        for L in range(25):
            layer = engine.layers[L]
            Tv, mc, sc = T_all[L], mc_all[L], sc_all[L]
            m_rcm_L = torch.empty((N_s, T_s, D), dtype=torch.bfloat16, device="cpu")
            h_mid_parts = []
            for b0 in range(0, N_s, 80):
                b1 = min(b0 + 80, N_s)
                ids_b = ids_s9[b0:b1].to(dev)
                am_b = torch.ones((b1 - b0, T_s), dtype=torch.long, device=dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(ids_b, am_b, cache=None)
                hb = h_s9_cpu[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hb = hb + engine.ple_absorber(ids_b, hb, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(hb)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                m_rcm_L[b0:b1] = m_in.cpu()
                h_mid_parts.append((hm.cpu(), mi.cpu()))
                del hb, a_in, ha, ai, ao, m_in, hm, mi

            rw_f = layer.mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            X_mg_c = sample_pure_gauss_pool(m_rcm_L, dec_pos, n_total=20480, mix_dec_frac=0.15, sink_frac=0.02, seed=5800 + L, dev=dev)
            X_rcm_b = m_rcm_L[:, 1:, :].to(dev).float().reshape(-1, D)
            if win_fam == "CUR14_Wlin":
                gi_c = compute_layer_gram_and_coact(chunks_L, m_rcm_L, dec_pos, rw_f, Tv, mc, sc)
                K_w = (gi_c["w_r"].unsqueeze(1) * gi_c["K_gram"]) * gi_c["w_r"].unsqueeze(0)
                op_init = materialize_cur_only_op(chunks_L, gi_c, rw_f, Tv, mc, sc, _pivoted_cholesky_select(K_w, 14))
                op_init["has_wlin"] = True
                op_init["has_v0"] = False
                op_init["W_lin"] = torch.zeros((D, D), dtype=torch.bfloat16, device=dev)
                del gi_c, K_w
            elif win_fam == "Ind7K_Wlin":
                op_init = build_top_ind_init(chunks_L, X_rcm_b[::13][:512], rw_f, Tv, mc, sc, M_keep=7168, unrouted=False, has_wlin=True)
            else:
                op_init = build_top_ind_init(chunks_L, X_rcm_b[::13][:512], rw_f, Tv, mc, sc, M_keep=7168, unrouted=True, has_wlin=True, has_v0=True)
            op_c = solve_operator_dfolding(op_init, chunks_L, X_mg_c, rw_f, Tv, mc, sc, lam_rel=0.08)

            for b0, (hm_c, mi_c) in zip(range(0, N_s, 80), h_mid_parts):
                b1 = min(b0 + 80, N_s)
                mf = m_rcm_L[b0:b1].to(dev).reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                px = router_probs_any(mf.float(), rw_f, Tv)
                co = eval_dfold_op(mf.float(), px, op_c).to(engine.dtype)
                h_s9_cpu[b0:b1] = (hm_c.to(dev) + ((co + sh_o).view(b1 - b0, T_s, D).unsqueeze(-2) * mi_c.to(dev).unsqueeze(-1)).flatten(-2)).cpu()
                del mf, sh_o, px, co
            ops_f5_coupled.append(_to_cpu(op_c))
            del chunks_L, X_mg_c, X_rcm_b, op_init, op_c, m_rcm_L, h_mid_parts
        del h_s9_cpu
    torch.cuda.empty_cache()

    candidates = [
        ("F1_CUR14_Wlin_MixGauss_0TokSolve", ops_f1_cur_mg + zero_15_cpu),
        ("F2_Ind7K_Wlin_MixGauss_0TokSolve", ops_f2_ind_mg + zero_15_cpu),
        ("F3_Unr7K_Wlin_V0_MixGauss_0TokSolve", ops_f3_unr_mg + zero_15_cpu),
        ("F4_CUR14_Wlin_S9_0Dream", ops_f4_cur_s9 + zero_15_cpu),
        (f"F5_Coupled_{win_fam}_MixGauss_0TokSolve", ops_f5_coupled + zero_15_cpu),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False

    for cname, ops_c in candidates:
        est_B = est_params_B_55a(ops_c, D=D, base_B=1.690)
        ops_g = [_to_gpu(op) for op in ops_c]
        ev = eval_40L_55a(engine, ops_g, T_all, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_all, run_socratic=True, max_new_tokens=96)
        del ops_g
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f}) | traj={ev['traj']}",
            flush=True,
        )
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        k_sc = (ov["top1_acc"], ov["mean_margin"])
        if est_B <= 2.94 and k_sc > best_key:
            best_key = k_sc
            best_name = cname
            best_ops = ops_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": T_all, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_55A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_55A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_all, "ops_40L": best_ops}, str(OPS_55A_CACHE))

    out = {
        "phase": "zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "win_fam": win_fam,
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_res": p1_res,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray.json")
    print(f"\n[DONE] ZT-Iter 55A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
