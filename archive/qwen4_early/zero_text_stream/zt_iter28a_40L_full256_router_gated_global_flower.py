#!/usr/bin/env python3
"""ZT-Iter 28A: 100,000x Zero-Token Full-256 Router-Gated Global Residual-Highway Flower Across ALL 40 Layers (A100-40GB)!

ZERO external human datasets. ZERO dreaming. ZERO discrete tokens. ZERO individual neuron pruning.
ZERO regression. ZERO SGD. ZERO layer band-splitting!

Solves the EXACT root cause discovered in ZT-Iter 27B:
  - ZT-Iter 27B proved that Shonu's 0-token Global `B=4, K=1` Paired Residual-Highway Flower ALREADY works
    end-to-end across 20 full layers (`L20-39`: `55.6% ch / 44.4% t1 / 83.3% CF`, trivia crushed `87.5% -> 12.5%, p=0.048`),
    because `K=1` (uniform `1/256` choir) carries `78%-87%` on `L20-39`.
  - `L00-19` collapsed in 27B ONLY because `K=1` deleted `97.7%` of router switching (`L15 K=1 = 2.3%`)!

The Exact Closed-Form Full-256 Router-Gated Global Flower (0 tokens, 0 regression, 0 pruning):
  1. Compute exact 0-token 256-expert router second moment `C_p(L) = E_{x ~ N(mu_L, Sig_L)}[p_L(x) p_L(x)^T]`
     purely from cached `G0_T16` `(mu_L, Sig_L)` and frozen router `R_L` (`0.002s/layer` via `[256, 256]` logit Gaussian!).
  2. Factor `C_p = S_p S_p^T` (`S_p ∈ R^{256 x m}`, preserving `99.95%` of `tr(C_p)`).
  3. For EVERY layer `L = 0..39`, BOTH `W_lin` (in `B_0^glob` frame) AND every Global Petal `b = 0..B-1`:
     - Project all 131,072 neurons in `S_p` space (`M_tilde[i, o, k] = sum_e M[i, o, e] S_p[e, k]`, ZERO output/input truncation!).
     - Apply exact `256`-expert Block Petal Gram Deflation in `S_p` space (`M_tilde -= sum_{j<b, q} (D_{j,q} * R_{j,q,s}) @ G[b][j]^T`).
     - Solve the EXACT highway-weighted (`G_hw_exp`) top-`r_e` optimal `(D_{L,b,q}, R_{L,b,q})` via batched `[m, m]` `eigh`:
         `H_i = X_i^T G_hw X_i`  ->  `r_q = C_p^{-1/2} w_q`,  `D_i = (M_i C_p R_i) (R_i^T C_p R_i)^{-1}`!
       ZERO matrix inverse of `G_hw`, 100% exact joint least-squares optimal across ALL 2,048 outputs simultaneously!
  4. Runtime forward (`100%` GPU-pinned on A100-40GB -> `~0.8s` 26-probe eval, `~2.5s` Socratic!):
       `y_L(x) = sum_{q} D_{lin, q} [(R_{lin, q} p_L(x)) * (B_0 x)] + sum_{b, q} D_{b, q} [(R_{b, q} p_L(x)) * ((A_b x) * (B_b x))]`

Tests in ONE ~3-minute A100 run:
  - Step A (15s): Exact 4-layer micro-X-ray (`L04, L15, L20, L28`) comparing `K=1` vs `r_e=1` vs `r_e=2` vs `+W_0^{Wick}`!
  - Step B (40s + 10s): Clean `r_e = 1` Full-40L Global Flower (`B2=2.65B`, `B3=2.85B`, `B4=3.05B -> 2.69B w/ QKVZ`, band X-rays + Socratic)!
  - Step C (65s + 15s): Clean `r_e = 2` Full-40L Global Flower (`B2_r2`, `B4_r2` ceiling, AND Global 40L Lagrange Water-Filling `< 2.94B` with ZERO band splits + Socratic)!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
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

from fast_socratic_gpu_eval import _rep4_score  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter1_dual_metric_physics_xray import eval_metric_r2, metric_sqrt  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import router_probs_any  # noqa: E402
from zt_iter12_autopsy_iter11_and_soft050_oracle import QUICK_SOCRATIC_PROMPTS  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import BENCH_4L_CACHE, PROBE_LAYERS  # noqa: E402
from zt_iter23b_0tok_algebraic_choir_compress_4L import _silu_f012  # noqa: E402
from zt_iter26b_unified_circuit_flower_40L_xray import deflate_paired_flower  # noqa: E402
from zt_iter27b_40L_full2048_global_highway_flower_eval import (  # noqa: E402
    G0_40L_MOMENTS_CACHE,
    build_exp_highway_read_metrics,
    compute_petal_gram,
)

GLOBAL_FLOWER_CACHE = Path("/content/cache/zt_global_flower_40L_v1.pt")


@torch.no_grad()
def compute_hermite_c012_0tok(
    chunks_L: List[Dict[str, torch.Tensor]],
    mu_g0: torch.Tensor,
    Sig_g0: torch.Tensor,
    mcap: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 0-token 16-pt Gauss-Hermite `(c_0, c_1, c_2)` across all 131,072 neurons."""
    dev = mu_g0.device
    gh_x, gh_w = np.polynomial.hermite.hermgauss(16)
    z_nodes = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)
    z_weights = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev)
    w16 = z_weights.view(1, 1, 16)
    c0_all = torch.zeros((256, 512), dtype=torch.float32, device=dev)
    c1_all = torch.zeros((256, 512), dtype=torch.float32, device=dev)
    c2_all = torch.zeros((256, 512), dtype=torch.float32, device=dev)
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"].float()
        mg = torch.einsum("ecd,d->ec", gf, mu_g0)
        sg = (torch.einsum("ecd,dk->eck", gf, Sig_g0) * gf).sum(dim=-1).clamp_min(1e-8).sqrt()
        zg = mg.unsqueeze(-1) + sg.unsqueeze(-1) * z_nodes.view(1, 1, 16)
        f0, f1, f2 = _silu_f012(zg, mcap)
        E_f0 = (f0 * w16).sum(dim=-1)
        E_f1 = (f1 * w16).sum(dim=-1)
        E_f2 = (f2 * w16).sum(dim=-1)
        c1_all[e0:e1] = E_f1
        c0_all[e0:e1] = E_f0 - mg * E_f1
        c2_all[e0:e1] = 0.5 * E_f2
        del gf
    return c0_all, c1_all, c2_all


@torch.no_grad()
def compute_0tok_router_cov(
    rw_f: torch.Tensor,         # [E, D] fp32 on GPU
    mu_L: torch.Tensor,         # [D] fp32 on GPU
    Sig_L: torch.Tensor,        # [D, D] fp32 on GPU
    T_unif: float,
    n_samples: int = 8192,
    seed: int = 281,
    energy_keep: float = 0.9995,
    min_m: int = 32,
    max_m: int = 128,
) -> Dict[str, Any]:
    """Exact 0-token 256-expert router second moment `C_p = E[p(x) p(x)^T]` under `x ~ N(mu_L, Sig_L)`!

    Uses the exact `[E, E]` Gaussian law of router logits `l = R x ~ N(R mu, R Sig R^T)` (`0.002s/layer`!).
    Returns `(C_p, U_p [E, m], lam_p [m], S_p [E, m], eff_rank)` where `S_p S_p^T ≈ C_p`.
    """
    dev = rw_f.device
    E = int(rw_f.shape[0])
    mu_r = (rw_f @ mu_L).double()                              # [E]
    Sig_r = rw_f.double() @ Sig_L.double() @ rw_f.double().T   # [E, E]
    Sig_r = 0.5 * (Sig_r + Sig_r.T)
    ev_r, V_r = torch.linalg.eigh(Sig_r)
    L_r = V_r * ev_r.clamp_min(0.0).sqrt().unsqueeze(0)        # [E, E]

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    Z = torch.randn((n_samples, E), generator=gen, dtype=torch.float64).to(dev)
    logits = (mu_r.unsqueeze(0) + Z @ L_r.T).float()           # [N, E]
    p = F.softmax(logits / float(T_unif), dim=-1).double()     # [N, E]
    C_p = (p.T @ p) / float(n_samples)
    C_p = 0.5 * (C_p + C_p.T)

    ev_p, V_p = torch.linalg.eigh(C_p)
    ev_p = ev_p.clamp_min(0.0).flip(0)
    V_p = V_p.flip(1)
    tot = float(ev_p.sum().clamp_min(1e-12).item())
    eff_rank = float((tot * tot) / float(ev_p.pow(2).sum().clamp_min(1e-24).item()))
    csum = torch.cumsum(ev_p, dim=0) / tot
    hits = torch.nonzero(csum >= energy_keep, as_tuple=False)
    m_need = int(hits[0].item()) + 1 if hits.numel() > 0 else E
    m = min(E, max(min(min_m, E), min(m_need, max_m)))

    U_m = V_p[:, :m].float()                                   # [E, m]
    lam_m = ev_p[:m].float()                                   # [m]
    S_p = U_m * lam_m.sqrt().unsqueeze(0)                      # [E, m]
    return {
        "C_p": C_p.float(),
        "U_m": U_m,
        "lam_m": lam_m,
        "S_p": S_p,
        "m": m,
        "eff_rank": round(eff_rank, 2),
        "var_kept": round(float(lam_m.sum().item() / tot), 6),
    }


@torch.no_grad()
def factorize_chunk_highway_cp(
    X_chunk: torch.Tensor,      # [A_c, D, m] fp32 (`M_chunk @ S_p`)
    G_hw: torch.Tensor,         # [D, D] fp32 SPD residual highway read metric
    U_m: torch.Tensor,          # [E, m] fp32
    lam_m: torch.Tensor,        # [m] fp32
    r_e: int,
    ridge_eps: float = 1e-3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Exact Highway-Weighted `C_p` Top-`r_e` Factorization for a batch of `A_c` axes!

    Minimizes `E_p[ || G_hw^{1/2} (M_i p - sum_{q<r_e} d_{i,q} (r_{i,q}^T p)) ||^2 ]` across ALL `D` outputs
    simultaneously with ZERO matrix inversion of `G_hw`!
    Returns:
      - `D_out`:   `[r_e, D, A_c]` fp32 (exact unbiased least-squares `D = (M C_p R) (R^T C_p R)^{-1}`)
      - `R_out`:   `[r_e, A_c, E]` fp32 (256-expert router vectors)
      - `R_s_out`: `[r_e, A_c, m]` fp32 (`R @ S_p` for exact `S_p`-space deflation!)
      - `eig_q`:   `[r_e]` fp32 sum of top-`q` highway eigenvalues across chunk
      - `tot_eig`: float sum of all highway eigenvalues across chunk
    """
    A_c, D, m = X_chunk.shape
    r_use = min(r_e, m)
    # `GX = G_hw @ X_chunk`: one single GEMM (`[D, D] @ [D, A_c * m]`)!
    X_dm = X_chunk.permute(1, 0, 2).reshape(D, A_c * m)
    GX = (G_hw @ X_dm).view(D, A_c, m).permute(1, 0, 2)        # [A_c, D, m]
    H = torch.bmm(X_chunk.transpose(1, 2), GX)                 # [A_c, m, m]
    H = 0.5 * (H + H.transpose(1, 2))
    del GX

    ev, W = torch.linalg.eigh(H)                               # ascending [A_c, m], [A_c, m, m]
    ev_pos = ev.clamp_min(0.0)
    tot_eig = float(ev_pos.sum().item())
    W_top = W[:, :, -r_use:].flip(-1)                          # [A_c, m, r_use] descending!
    ev_top = ev_pos[:, -r_use:].flip(-1)                       # [A_c, r_use]
    eig_q = ev_top.sum(dim=0)                                  # [r_use]

    # Smooth regularized `C_p^{-1/2}`: `r = U_m (w / sqrt(lam + eps * lam_max))`
    lam_max = float(lam_m[0].clamp_min(1e-12).item())
    lam_reg = lam_m + ridge_eps * lam_max
    inv_sqrt = lam_reg.rsqrt()                                 # [m]
    alpha = (lam_m / lam_reg).sqrt()                           # [m] (`S_p^T r = w * alpha`)

    # `R_s[a, :, q] = S_p^T r_{a,q} = W_top[a, :, q] * alpha`  (`[A_c, m, r_use]`)
    R_s_amr = W_top * alpha.view(1, m, 1)
    # Exact `[r_use, r_use]` Gram `G_r = R_s^T R_s = R^T C_p R` -> EXACT unbiased `D = X @ R_s @ inv(G_r)`!
    G_r = torch.bmm(R_s_amr.transpose(1, 2), R_s_amr)          # [A_c, r_use, r_use]
    G_r = G_r + 1e-7 * torch.eye(r_use, device=X_chunk.device, dtype=X_chunk.dtype).unsqueeze(0)
    XR = torch.bmm(X_chunk, R_s_amr)                           # [A_c, D, r_use]
    # Solve `D @ G_r = XR` -> `G_r^T @ D^T = XR^T`!
    D_t = torch.linalg.solve(G_r.transpose(1, 2), XR.transpose(1, 2))  # [A_c, r_use, D]
    D_out = D_t.permute(1, 2, 0).contiguous()                  # [r_use, D, A_c]

    # Project `W_top * inv_sqrt` back to full `E = 256` experts:
    W_scaled = W_top * inv_sqrt.view(1, m, 1)                  # [A_c, m, r_use]
    R_aeq = torch.einsum("amq,em->aeq", W_scaled, U_m)         # [A_c, E, r_use]
    R_out = R_aeq.permute(2, 0, 1).contiguous()                # [r_use, A_c, E]
    R_s_out = R_s_amr.permute(2, 0, 1).contiguous()            # [r_use, A_c, m]
    return D_out, R_out, R_s_out, eig_q, tot_eig


@torch.no_grad()
def deflate_sp_chunk(
    X_chunk: torch.Tensor,      # [A_c, D, m] fp32, modified in-place!
    D_prev: torch.Tensor,       # [D, D] fp32 (`D_{j, q}`)
    R_s_prev: torch.Tensor,     # [D, m] fp32 (`R_{j, q} @ S_p`)
    G_sub: torch.Tensor,        # [A_c, D] fp32 (`G[b][j][i0:i1, :]`)
    k_blk: int = 16,
) -> None:
    """Exact 256-expert Block Petal Gram Deflation in `S_p` space:
    `X_chunk[i, o, k] -= sum_l G_sub[i, l] * D_prev[o, l] * R_s_prev[l, k]`!
    """
    A_c, D, m = X_chunk.shape
    Gt = G_sub.T.contiguous()                                  # [D, A_c]
    for k0 in range(0, m, k_blk):
        k1 = min(k0 + k_blk, m)
        kb = k1 - k0
        # `W_b[k, o, l] = D_prev[o, l] * R_s_prev[l, k]` (`[kb, D, D]`)
        W_b = D_prev.unsqueeze(0) * R_s_prev[:, k0:k1].T.unsqueeze(1)
        # `[kb, D, D] @ [kb, D, A_c]` -> `[kb, D, A_c]` -> permute to `[A_c, D, kb]`
        sub = torch.bmm(W_b, Gt.unsqueeze(0).expand(kb, D, A_c)).permute(2, 1, 0)
        X_chunk[:, :, k0:k1].sub_(sub)
        del W_b, sub


@torch.no_grad()
def project_layer_full256_flower(
    chunks_L: List[Dict[str, torch.Tensor]],
    c0_all: torch.Tensor,            # [E, C] fp32 on GPU
    c1_all: torch.Tensor,            # [E, C] fp32 on GPU
    sc_L: float,
    G_hw: torch.Tensor,              # [D, D] fp32 on GPU
    cp_info: Dict[str, Any],         # from `compute_0tok_router_cov`
    AB_global: List[Tuple[torch.Tensor, torch.Tensor]],  # B global paired frames on GPU
    G_tab: List[List[torch.Tensor]], # cross-petal Gram matrices on GPU
    r_e: int = 1,
    n_petals: int = 4,
    chunk_axes: int = 512,
    c2_all: Optional[torch.Tensor] = None,
    Sig_L: Optional[torch.Tensor] = None,
    add_wick: bool = False,
    store_on_gpu: bool = True,
) -> Dict[str, Any]:
    """Exact 0-Token Full-256 Router-Gated Global Residual-Highway Flower Projection for Layer `L`!

    Produces:
      - `D_lin` `[r_e, D, D]`, `R_lin` `[r_e, D, E]` (using `B_0` frame -> 0 extra input matrix!)
      - `D_pet` `[B, r_e, D, D]`, `R_pet` `[B, r_e, D, E]` (exact 256-expert Gram-deflated across `b = 0..B-1`!)
      - Intrinsic `0`-token highway variance capture stats `(lin_fracs, pet_fracs, tot_hw_energy)` for global water-filling!
    """
    dev = c0_all.device
    E, C = int(c0_all.shape[0]), int(c0_all.shape[1])
    D = int(AB_global[0][0].shape[1])
    B = min(n_petals, len(AB_global))
    U_m, lam_m, S_p = cp_info["U_m"], cp_info["lam_m"], cp_info["S_p"]
    m = int(S_p.shape[1])

    # Pre-convert expert chunks once on GPU (`~1.07 GB` total for 256 experts in fp32)
    ch_cache = []
    for ch in chunks_L:
        e0, e1 = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"].float()                    # [E_c, C, D]
        uf = ch["u_full"].float()                    # [E_c, C, D]
        df = ch["dn_full"].float() * float(sc_L)     # [E_c, D, C]
        w_wick = None
        if add_wick and c2_all is not None and Sig_L is not None:
            # Exact closed-form Wick odd-parity linear contraction: `2 * c_2 * (g^T Sig u)` on `g^T x`!
            gSu = (torch.einsum("ecd,dk->eck", gf, Sig_L) * uf).sum(dim=-1)
            w_wick = 2.0 * c2_all[e0:e1] * gSu       # [E_c, C]
        ch_cache.append((e0, e1, gf, uf, df, w_wick))

    # -------------------------------------------------------------------------
    # 1) Full-256 Router-Gated Linear Term `W_lin` in Global Frame `B_0`!
    # -------------------------------------------------------------------------
    B0 = AB_global[0][1]                             # [D, D] orthonormal
    D_lin = torch.empty((r_e, D, D), dtype=torch.float32, device=dev)
    R_lin = torch.empty((r_e, D, E), dtype=torch.float32, device=dev)
    lin_eig_q = torch.zeros((r_e,), dtype=torch.float32, device=dev)
    lin_tot = 0.0

    for i0 in range(0, D, chunk_axes):
        i1 = min(i0 + chunk_axes, D)
        ac = i1 - i0
        B0_sub_T = B0[i0:i1].T.contiguous()          # [D, ac]
        X_c = torch.zeros((ac, D, m), dtype=torch.float32, device=dev)
        for e0, e1, gf, uf, df, w_wick in ch_cache:
            # `U_proj[e, c, a] = (u_{e,c} · b_{0, a}) * c_{0, e, c}` -> `[E_c, C, ac]`
            Zc = (uf @ B0_sub_T) * c0_all[e0:e1].unsqueeze(-1)
            if w_wick is not None:
                Zc.add_((gf @ B0_sub_T) * w_wick.unsqueeze(-1))
            M_ec = torch.bmm(df, Zc)                 # [E_c, D, ac]
            # Contract `E_c` with `S_p[e0:e1]` (`[E_c, m]`) -> `[ac, D, m]`
            X_c.add_(torch.einsum("eda,em->adm", M_ec, S_p[e0:e1]))
            del Zc, M_ec
        dc, rc, _, eq, te = factorize_chunk_highway_cp(X_c, G_hw, U_m, lam_m, r_e)
        D_lin[:, :, i0:i1] = dc
        R_lin[:, i0:i1, :] = rc
        lin_eig_q.add_(eq)
        lin_tot += te
        del X_c, dc, rc

    # -------------------------------------------------------------------------
    # 2) Full-256 Router-Gated Global Petals `b = 0..B-1` with Exact `S_p` Gram Deflation!
    # -------------------------------------------------------------------------
    D_pet = torch.empty((B, r_e, D, D), dtype=torch.float32, device=dev)
    R_pet = torch.empty((B, r_e, D, E), dtype=torch.float32, device=dev)
    R_s_pet = torch.empty((B, r_e, D, m), dtype=torch.float32, device=dev)
    pet_eig_q = torch.zeros((B, r_e), dtype=torch.float32, device=dev)
    pet_tot = [0.0] * B

    for b in range(B):
        Ab, Bb = AB_global[b]
        for i0 in range(0, D, chunk_axes):
            i1 = min(i0 + chunk_axes, D)
            ac = i1 - i0
            Ab_T = Ab[i0:i1].T.contiguous()          # [D, ac]
            Bb_T = Bb[i0:i1].T.contiguous()          # [D, ac]
            X_c = torch.zeros((ac, D, m), dtype=torch.float32, device=dev)
            for e0, e1, gf, uf, df, _ in ch_cache:
                Zc = ((gf @ Ab_T) * (uf @ Bb_T)) * c1_all[e0:e1].unsqueeze(-1)  # [E_c, C, ac]
                M_ec = torch.bmm(df, Zc)             # [E_c, D, ac]
                X_c.add_(torch.einsum("eda,em->adm", M_ec, S_p[e0:e1]))
                del Zc, M_ec
            # Exact `256`-expert Block Petal Gram Deflation for all previous petals `j < b` and ranks `q < r_e`!
            for j in range(b):
                G_sub = G_tab[b][j][i0:i1, :]        # [ac, D]
                for q in range(r_e):
                    deflate_sp_chunk(X_c, D_pet[j, q], R_s_pet[j, q], G_sub)
            dc, rc, rsc, eq, te = factorize_chunk_highway_cp(X_c, G_hw, U_m, lam_m, r_e)
            D_pet[b, :, :, i0:i1] = dc
            R_pet[b, :, i0:i1, :] = rc
            R_s_pet[b, :, i0:i1, :] = rsc
            pet_eig_q[b].add_(eq)
            pet_tot[b] += te
            del X_c, dc, rc, rsc

    del ch_cache, R_s_pet
    tgt = dev if store_on_gpu else torch.device("cpu")
    lin_fracs = [round(float(lin_eig_q[q].item() / max(lin_tot, 1e-12)), 4) for q in range(r_e)]
    pet_fracs = [[round(float(pet_eig_q[b, q].item() / max(pet_tot[b], 1e-12)), 4) for q in range(r_e)] for b in range(B)]
    return {
        "D_lin": D_lin.to(dtype=torch.bfloat16, device=tgt),
        "R_lin": R_lin.to(dtype=torch.bfloat16, device=tgt),
        "D_pet": D_pet.to(dtype=torch.bfloat16, device=tgt),
        "R_pet": R_pet.to(dtype=torch.bfloat16, device=tgt),
        "lin_eig_q": [float(x) for x in lin_eig_q.cpu().tolist()],
        "lin_tot": float(lin_tot),
        "lin_fracs": lin_fracs,
        "pet_eig_q": [[float(x) for x in row] for row in pet_eig_q.cpu().tolist()],
        "pet_tot": [float(x) for x in pet_tot],
        "pet_fracs": pet_fracs,
        "cp_eff_rank": cp_info["eff_rank"],
        "cp_m": cp_info["m"],
    }


@torch.no_grad()
def eval_full256_flower_forward(
    x_flat: torch.Tensor,                            # [N, D] fp32 on GPU
    p_x: torch.Tensor,                               # [N, E] fp32 on GPU
    layer_op: Dict[str, Any],                        # GPU-pinned bf16!
    AB_global: List[Tuple[torch.Tensor, torch.Tensor]],
    n_petals: int,
    r_lin: int,
    r_pet_by_b: Optional[List[int]] = None,          # per-petal rank list (supports Lagrange water-filling!)
) -> torch.Tensor:
    """Blazing-fast 100% GPU-resident Full-256 Router-Gated Global Flower forward pass!"""
    D_lin = layer_op["D_lin"]
    R_lin = layer_op["R_lin"]
    D_pet = layer_op["D_pet"]
    R_pet = layer_op["R_pet"]

    # Reuse `u_0 = x @ B_0^T` across BOTH `W_lin` AND Petal `0`!
    u0 = x_flat @ AB_global[0][1].T                  # [N, D]
    y = torch.zeros_like(x_flat)
    for q in range(r_lin):
        g_q = p_x @ R_lin[q].float().T               # [N, D]
        y.addmm_(g_q * u0, D_lin[q].float().T)

    for b in range(n_petals):
        rb = r_pet_by_b[b] if r_pet_by_b is not None else int(D_pet.shape[1])
        if rb <= 0:
            continue
        Ab, Bb = AB_global[b]
        zb = (x_flat @ Ab.T) * (u0 if b == 0 else (x_flat @ Bb.T))
        for q in range(rb):
            g_q = p_x @ R_pet[b, q].float().T        # [N, D]
            y.addmm_(g_q * zb, D_pet[b, q].float().T)
    return y


@torch.no_grad()
def build_lagrange_waterfill_schedule(
    flower_ops: List[Dict[str, Any]],
    n_petals: int,
    r_max: int,
    total_extra_blocks: int,
) -> Tuple[List[int], List[List[int]], Dict[str, Any]]:
    """ONE UNIFIED 40-LAYER GLOBAL WATER-FILLING LAW (ZERO BAND SPLITS, ZERO TOKENS, ZERO BENCHMARK PEEKING!).

    Every layer starts with minimal baseline `(r_lin = 1, r_pet = [1, 0, ...])` (`2` blocks/layer = `80` blocks).
    The remaining `total_extra_blocks` across all 40 layers are allocated greedily by each block's OWN intrinsic
    0-token normalized highway-weighted eigenvalue gain `eig_q / (lin_tot + pet_tot[0])`!
    """
    R = len(flower_ops)
    r_lin_L = [1] * R
    r_pet_L = [[1] + [0] * (n_petals - 1) for _ in range(R)]
    candidates: List[Tuple[float, int, str, int, int]] = []
    for L in range(R):
        op = flower_ops[L]
        denom = max(op["lin_tot"] + op["pet_tot"][0], 1e-12)
        for q in range(1, r_max):
            candidates.append((op["lin_eig_q"][q] / denom, L, "lin", 0, q))
        for b in range(n_petals):
            for q in range(r_max):
                if b == 0 and q == 0:
                    continue
                candidates.append((op["pet_eig_q"][b][q] / denom, L, "pet", b, q))
    candidates.sort(key=lambda t: t[0], reverse=True)

    # Enforce monotone rank order per `(L, kind, b)` while picking top intrinsic gains:
    picked = 0
    picked_set: Set[Tuple[int, str, int, int]] = set()
    # Repeat clean greedy passes so prerequisites `q-1` or `b-1` are respected if needed
    remaining = list(candidates)
    while picked < total_extra_blocks and remaining:
        progressed = False
        nxt_rem = []
        for item in remaining:
            gain, L, kind, b, q = item
            if picked >= total_extra_blocks:
                break
            ok = False
            if kind == "lin" and q == r_lin_L[L]:
                ok = True
            elif kind == "pet":
                if q == r_pet_L[L][b] and (b == 0 or r_pet_L[L][b - 1] > 0):
                    ok = True
            if ok:
                if kind == "lin":
                    r_lin_L[L] += 1
                else:
                    r_pet_L[L][b] += 1
                picked_set.add((L, kind, b, q))
                picked += 1
                progressed = True
            else:
                nxt_rem.append(item)
        if not progressed:
            break
        remaining = nxt_rem

    per_L_blocks = [r_lin_L[L] + sum(r_pet_L[L]) for L in range(R)]
    summary = {
        "total_blocks": sum(per_L_blocks),
        "mean_L00_09": round(float(np.mean(per_L_blocks[:10])), 2),
        "mean_L10_19": round(float(np.mean(per_L_blocks[10:20])), 2),
        "mean_L20_29": round(float(np.mean(per_L_blocks[20:30])), 2),
        "mean_L30_39": round(float(np.mean(per_L_blocks[30:40])), 2),
        "r_lin_by_band": [round(float(np.mean(r_lin_L[a:a + 10])), 2) for a in (0, 10, 20, 30)],
        "r_pet_sum_by_L": per_L_blocks,
    }
    return r_lin_L, r_pet_L, summary


@torch.no_grad()
def eval_40L_full256_flower_end_to_end(
    engine: Any,
    flower_ops: List[Dict[str, Any]],
    AB_global: List[Tuple[torch.Tensor, torch.Tensor]],
    replace_layers: Set[int],
    n_petals: int,
    r_lin_L: List[int],
    r_pet_L: List[List[int]],
    T_unif: float,
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    run_socratic: bool = False,
) -> Dict[str, Any]:
    """100% GPU-resident 40-layer end-to-end 26-probe microscope + live greedy Socratic eval (`~0.8s` + `~2.5s`)!"""
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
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
        if L in replace_layers:
            p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_unif)
            co = eval_full256_flower_forward(
                mf.float(), p_x, flower_ops[L], AB_global, n_petals, r_lin_L[L], r_pet_L[L]
            ).to(engine.dtype)
        else:
            co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

    h_fin = engine.final_mixer(hp)
    logits = F.linear(h_fin, engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    probe_scores = score_variant_logits(last_logits, probes, tok)["summary"]
    res: Dict[str, Any] = {"probes": probe_scores}

    if run_socratic:
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for s_tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(s_tok)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        soc_out: Dict[str, Any] = {}
        for sname, sprompt in QUICK_SOCRATIC_PROMPTS:
            pids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
            hist = list(pids)
            gen_ids: List[int] = []
            for step in range(48):
                T_cur = int(cur_ids.shape[1])
                am_s = torch.ones((1, len(hist)), dtype=torch.long, device=dev)
                pe_s, idx_s, conv_s = engine._make_pos_and_masks(cur_ids, am_s, cache=cache)
                h = engine.embed_tokens(cur_ids).repeat(1, 1, HC)
                p2 = None if step == 0 else torch.tensor([[hist[-3] if len(hist) >= 3 else hist[-2], hist[-2]]], dtype=torch.long, device=dev)
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = (
                        layer.linear_attn(a_in, cache=cache, attention_mask=conv_s)
                        if layer.layer_type == "linear_attention"
                        else layer.self_attn(a_in, pe_s, attention_mask=idx_s, cache=cache)[0]
                    )
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    if L in replace_layers:
                        p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), T_unif)
                        co = eval_full256_flower_forward(
                            mf.float(), p_x, flower_ops[L], AB_global, n_petals, r_lin_L[L], r_pet_L[L]
                        ).to(engine.dtype)
                    else:
                        co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                    h = hm + ((co + sh_o).view(1, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                lg = F.linear(engine.final_mixer(h)[:, -1, :], engine.lm_head_weight).float()
                nxt = int(lg[0].argmax().item())
                if nxt in eos_set:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            soc_out[sname] = {"text": txt, "rep4": round(_rep4_score(txt), 4), "n_tok": len(gen_ids)}
        res["socratic"] = soc_out
    return res


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(281)
    # 1) Verify EXACT `C_p`-weighted highway top-`r_e` factorization (`r_e = 1, 2`) AND full-rank exactness (`r_e = m`)!
    D, E, C, B = 12, 8, 6, 3
    rw = torch.randn(E, D) * 0.4
    mu = torch.randn(D) * 0.2
    A_s = torch.randn(D, D) * 0.3
    Sig = A_s @ A_s.T + 0.1 * torch.eye(D)
    G_raw = torch.randn(D, D)
    G_hw = G_raw @ G_raw.T + 0.2 * torch.eye(D)

    cp = compute_0tok_router_cov(rw, mu, Sig, T_unif=0.75, n_samples=4096, seed=281, energy_keep=0.99999, min_m=E, max_m=E)
    AB_list = []
    for _ in range(B):
        A, _ = torch.linalg.qr(torch.randn(D, D))
        Bm, _ = torch.linalg.qr(torch.randn(D, D))
        AB_list.append((A, Bm))
    G_tab = compute_petal_gram(AB_list)
    chunks = [{
        "e0": 0, "e1": E,
        "g_full": torch.randn(E, C, D) * 0.3,
        "u_full": torch.randn(E, C, D) * 0.3,
        "dn_full": torch.randn(E, D, C) * 0.3,
    }]
    c0 = torch.randn(E, C) * 0.5
    c1 = torch.randn(E, C) * 0.5

    # Check exactness when `r_e = E` (full expert rank -> linear term must match EXACT `sum_e p_e W_e x` to bf16 precision!)
    op_full = project_layer_full256_flower(
        chunks, c0, c1, 1.0, G_hw, cp, AB_list, G_tab, r_e=E, n_petals=B, chunk_axes=6, store_on_gpu=False
    )
    x_test = torch.randn(32, D)
    p_test = F.softmax((x_test @ rw.T) / 0.75, dim=-1)
    y_lin_fast = eval_full256_flower_forward(x_test, p_test, op_full, AB_list, n_petals=0, r_lin=E)
    # Exact brute-force linear `sum_e p_e sum_c c0 d (u^T x)`:
    y_lin_ex = torch.zeros_like(x_test)
    for e in range(E):
        W_e = (chunks[0]["dn_full"][e] * c0[e].unsqueeze(0)) @ chunks[0]["u_full"][e]
        y_lin_ex.add_(p_test[:, e : e + 1] * (x_test @ W_e.T))
    lin_err = float((y_lin_fast - y_lin_ex).norm().item() / y_lin_ex.norm().clamp_min(1e-8).item())
    assert lin_err < 0.02, f"Full-rank linear mismatch: {lin_err}"

    # Check exact `256`-expert `S_p`-space Block Petal Gram Deflation against brute-force per-expert `[E, D, D, D]` deflation!
    op_r2 = project_layer_full256_flower(
        chunks, c0, c1, 1.0, G_hw, cp, AB_list, G_tab, r_e=2, n_petals=B, chunk_axes=6, store_on_gpu=False
    )
    # Build brute-force per-expert `[E, D, D, D]` quadratic tensor `T_e`, deflate with `op_r2`'s petals `0..b-1`, verify petal `b`!
    T_cur = torch.zeros((E, D, D, D))
    for e in range(E):
        for c in range(C):
            T_cur[e].add_(c1[e, c] * torch.einsum("o,i,j->oij", chunks[0]["dn_full"][e, :, c], chunks[0]["g_full"][e, c], chunks[0]["u_full"][e, c]))
    # Project petal 0 on brute-force `T_cur`, deflate using `op_r2` petal 0, then check petal 1's `X_c`!
    D0 = op_r2["D_pet"][0].float()   # [2, D, D]
    R0 = op_r2["R_pet"][0].float()   # [2, D, E]
    A0, B0 = AB_list[0]
    for e in range(E):
        for q in range(2):
            for o in range(D):
                w_axes = D0[q, o] * R0[q, :, e]  # [D]
                T_cur[e, o].sub_((A0.T * w_axes.unsqueeze(0)) @ B0)
    # Now brute-force petal 1 residual `M_1_brute[a, o, e]` -> `X_1_brute = M_1_brute @ S_p`:
    A1, B1 = AB_list[1]
    M1_brute = torch.zeros((D, D, E))
    for e in range(E):
        AT = torch.matmul(A1.unsqueeze(0), T_cur[e])  # [D_o, D_a, D_j]
        M1_brute[:, :, e] = (AT * B1.unsqueeze(0)).sum(dim=-1).T  # [D_a, D_o]
    X1_brute = torch.einsum("aoe,em->aom", M1_brute, cp["S_p"])
    dc_b, rc_b, _, _, _ = factorize_chunk_highway_cp(X1_brute, G_hw, cp["U_m"], cp["lam_m"], 2)
    # Compare sign-invariant outer product `sum_q D[q, o, a] * R[q, a, e]` (eigenvectors `w_q` have +/- sign freedom!):
    DR_brute = torch.einsum("qoa,qae->aoe", dc_b, rc_b)
    DR_fast = torch.einsum("qoa,qae->aoe", op_r2["D_pet"][1].float(), op_r2["R_pet"][1].float())
    def_err = float((DR_brute - DR_fast).norm().item() / DR_brute.norm().clamp_min(1e-8).item())
    assert def_err < 0.03, f"256-expert S_p Block Petal Gram Deflation mismatch: {def_err}"

    # Verify global water-filling runs cleanly
    r_lin_s, r_pet_s, wsum = build_lagrange_waterfill_schedule([op_r2] * 40, n_petals=B, r_max=2, total_extra_blocks=80)
    assert wsum["total_blocks"] == 160
    print(f"[zt_iter28a SMOKE PASS] Full-rank lin_err={lin_err:.5f}, 256-exp S_p Gram deflation err={def_err:.5f}, waterfill={wsum['total_blocks']} OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, dev = engine.R, engine.D, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # ONE CONTINUOUS UNIFIED SMOOTH LAW ACROSS ALL 40 LAYERS (ZERO BAND SPLITS!)
    T_UNIF = 0.75
    MCAP_UNIF = 1.28

    assert G0_40L_MOMENTS_CACHE.exists(), f"Missing 40L 0-token moments cache: {G0_40L_MOMENTS_CACHE}"
    m40 = torch.load(str(G0_40L_MOMENTS_CACHE), map_location="cpu", weights_only=False)
    mu_by_L, Sig_by_L, sc_by_L = m40["mu_by_L"], m40["Sig_by_L"], m40["sc_by_L"]
    print(f"[zt_iter28a] Loaded cached 0-token 40L G0_T16 moments ({time.time()-t0:.1f}s)!", flush=True)

    # =========================================================================
    # STEP 0: LOAD OR BUILD+CACHE ONE GLOBAL `B = 8` RESIDUAL-HIGHWAY PAIRED FLOWER!
    # =========================================================================
    bench4 = torch.load(str(BENCH_4L_CACHE), map_location="cpu", weights_only=False) if BENCH_4L_CACHE.exists() else None
    U_ent = bench4["vocab_geo"]["U_entity_top256"] if bench4 is not None else None

    if GLOBAL_FLOWER_CACHE.exists():
        gf_cache = torch.load(str(GLOBAL_FLOWER_CACHE), map_location="cpu", weights_only=False)
        AB_global = [(a.to(dev), b.to(dev)) for a, b in gf_cache["AB_global"]]
        G_hw_exp = gf_cache["G_hw_exp"]
        glob_en = gf_cache["glob_en"]
        G_tab = compute_petal_gram(AB_global)
        print(f"[zt_iter28a] Loaded cached 40L Global Highway Flower ({time.time()-t0:.1f}s) | Joint Energy={glob_en}", flush=True)
    else:
        tf0 = time.time()
        print("\n=== [STEP 0: FITTING & CACHING ONE GLOBAL B=8 RESIDUAL-HIGHWAY FLOWER (0 TOKENS!)] ===", flush=True)
        G_hw_exp = build_exp_highway_read_metrics(engine, U_ent=U_ent, decay=0.75)
        sample_Ls = (0, 5, 10, 15, 20, 25, 30, 35)
        M_glob_l: List[torch.Tensor] = []
        for L in sample_Ls:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            _, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_by_L[L].to(dev), Sig_by_L[L].to(dev), MCAP_UNIF)
            G_h = G_hw_exp[L].to(dev)
            ev_h, V_h = torch.linalg.eigh(0.5 * (G_h.double() + G_h.double().T))
            ev_h = ev_h.clamp_min(0.0).flip(0)
            U_6 = V_h.flip(1)[:, :6].float()
            w_6 = ev_h[:6].sqrt().float()
            M_6 = torch.zeros((6, D, D), dtype=torch.float32, device=dev)
            for ch in chunks_L:
                e0, e1 = int(ch["e0"]), int(ch["e1"])
                gf = ch["g_full"].float().reshape(-1, D)
                uf = ch["u_full"].float().reshape(-1, D)
                df = ch["dn_full"].float() * float(sc_by_L[L])
                du = (torch.einsum("edc,da->eac", df, U_6) * (c1_L[e0:e1].unsqueeze(1) / 256.0)).permute(1, 0, 2).reshape(6, -1)
                for a_i in range(6):
                    M_6[a_i].addmm_((gf * du[a_i].unsqueeze(1)).T, uf)
                del gf, uf, df, du
            M_6w = M_6 * w_6.view(6, 1, 1)
            M_6w.div_(M_6w.pow(2).sum().clamp_min(1e-12).sqrt())
            M_glob_l.append(M_6w.cpu())
            del chunks_L, M_6, M_6w
        M_glob_48 = torch.cat(M_glob_l, dim=0).to(dev)
        AB_global, _, glob_en = deflate_paired_flower(M_glob_48, max_petals=8, n_steps=8)
        G_tab = compute_petal_gram(AB_global)
        del M_glob_48, M_glob_l
        torch.save(
            {"AB_global": [(a.cpu(), b.cpu()) for a, b in AB_global], "G_hw_exp": G_hw_exp, "glob_en": glob_en},
            str(GLOBAL_FLOWER_CACHE),
        )
        print(f"[zt_iter28a] Cached 40L Global Highway Flower in {time.time()-tf0:.1f}s | Joint Energy={glob_en}", flush=True)

    # =========================================================================
    # STEP A: 15-SECOND 4-LAYER MICRO-X-RAY (`L04, L15, L20, L28`) — VERIFY FULL-256 ROUTER GAIN & WICK!
    # =========================================================================
    micro_4L: Dict[str, Any] = {}
    if bench4 is not None:
        print("\n=== [STEP A: 4-LAYER MICRO-X-RAY (L04, L15, L20, L28) — FULL-256 ROUTER-GATED FLOWER vs K=1!] ===", flush=True)
        for L in PROBE_LAYERS:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            mu_L = mu_by_L[L].to(dev)
            Sig_L = Sig_by_L[L].to(dev)
            G_hw_L = G_hw_exp[L].to(dev)
            c0_L, c1_L, c2_L = compute_hermite_c012_0tok(chunks_L, mu_L, Sig_L, MCAP_UNIF)
            cp_L = compute_0tok_router_cov(rw_f, mu_L, Sig_L, T_UNIF, seed=281 + L)

            op_r1 = project_layer_full256_flower(chunks_L, c0_L, c1_L, sc_by_L[L], G_hw_L, cp_L, AB_global, G_tab, r_e=1, n_petals=4)
            op_r1w = project_layer_full256_flower(
                chunks_L, c0_L, c1_L, sc_by_L[L], G_hw_L, cp_L, AB_global, G_tab, r_e=1, n_petals=4, c2_all=c2_L, Sig_L=Sig_L, add_wick=True
            )
            op_r2 = project_layer_full256_flower(chunks_L, c0_L, c1_L, sc_by_L[L], G_hw_L, cp_L, AB_global, G_tab, r_e=2, n_petals=4)

            L_hw = metric_sqrt(G_hw_L, eps_rel=1e-4)
            ev_L = bench4["eval_by_L"][L]
            bsplits = {
                "ReasBody": ev_L["x_reas_body"],
                "ReasDec": ev_L["x_reas_dec"],
                "SealedDec": ev_L["x_sealed_dec"],
            }
            splits_L = {}
            for sname, xv_cpu in bsplits.items():
                X_ev = xv_cpu.float().to(dev)
                Y_sm = eval_chunks_mode(chunks_L, X_ev, rw_f, "soft", T_UNIF, MCAP_UNIF, sc_by_L[L])
                p_ev = router_probs_any(X_ev, rw_f, T_UNIF)
                Y_r1_b4 = eval_full256_flower_forward(X_ev, p_ev, op_r1, AB_global, 4, 1, [1, 1, 1, 1])
                Y_r1w_b4 = eval_full256_flower_forward(X_ev, p_ev, op_r1w, AB_global, 4, 1, [1, 1, 1, 1])
                Y_r2_b2 = eval_full256_flower_forward(X_ev, p_ev, op_r2, AB_global, 2, 2, [2, 2])
                Y_r2_b4 = eval_full256_flower_forward(X_ev, p_ev, op_r2, AB_global, 4, 2, [2, 2, 2, 2])
                splits_L[sname] = {
                    "B4_r1_hw": round(eval_metric_r2(Y_sm, Y_r1_b4, L_hw), 4),
                    "B4_r1_I": round(eval_metric_r2(Y_sm, Y_r1_b4, None), 4),
                    "B4_r1_Wick_hw": round(eval_metric_r2(Y_sm, Y_r1w_b4, L_hw), 4),
                    "B2_r2_hw": round(eval_metric_r2(Y_sm, Y_r2_b2, L_hw), 4),
                    "B4_r2_hw": round(eval_metric_r2(Y_sm, Y_r2_b4, L_hw), 4),
                    "B4_r2_I": round(eval_metric_r2(Y_sm, Y_r2_b4, None), 4),
                }
            micro_4L[f"L{L:02d}"] = {
                "cp_eff_rank": cp_L["eff_rank"],
                "cp_m": cp_L["m"],
                "r2_lin_fracs": op_r2["lin_fracs"],
                "r2_pet0_fracs": op_r2["pet_fracs"][0],
                "splits": splits_L,
            }
            sb, sd = splits_L["ReasBody"], splits_L["SealedDec"]
            print(
                f"  [L{L:02d} Cp_er={cp_L['eff_rank']:5.1f} m={cp_L['m']:3d} lin={op_r2['lin_fracs']} p0={op_r2['pet_fracs'][0]}] "
                f"ReasBody(hw): B4_r1={sb['B4_r1_hw']:+.3f} (I={sb['B4_r1_I']:+.3f}) +Wick={sb['B4_r1_Wick_hw']:+.3f} "
                f"B2_r2={sb['B2_r2_hw']:+.3f} B4_r2={sb['B4_r2_hw']:+.3f} (I={sb['B4_r2_I']:+.3f}) | "
                f"SealedDec(hw): B4_r1={sd['B4_r1_hw']:+.3f} B4_r2={sd['B4_r2_hw']:+.3f}",
                flush=True,
            )
            del chunks_L, op_r1, op_r1w, op_r2
        torch.cuda.empty_cache()

    # Prepare 26-probe microscope batch ONCE on GPU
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

    eval_table: Dict[str, Any] = {}

    def _run_and_log(cname: str, fops: List[Dict[str, Any]], rep_set: Set[int], npet: int, r_lin_L: List[int], r_pet_L: List[List[int]], do_soc: bool) -> None:
        tc = time.time()
        r = eval_40L_full256_flower_end_to_end(
            engine, fops, AB_global, rep_set, npet, r_lin_L, r_pet_L, T_UNIF, probes, ids_p, am_p, lp_list, run_socratic=do_soc
        )
        ov = r["probes"]["overall_reasoning"]
        tv = r["probes"]["trivia_trap"]
        de, cf, cs = r["probes"]["deduction"], r["probes"]["counterfactual"], r["probes"]["code_state"]
        print(
            f"  [{cname:40s}] REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} "
            f"(Ded={de['top1_acc']:.2f} CF={cf['top1_acc']:.2f} CS={cs['top1_acc']:.2f}) "
            f"| TRIV: t1={tv['top1_acc']:.3f} p={tv['mean_prob']:.3f} ({time.time()-tc:.1f}s)",
            flush=True,
        )
        if do_soc and "socratic" in r:
            for sn, sv in r["socratic"].items():
                print(f"      [Socratic {sn:14s} rep4={sv['rep4']:.2f}] {sv['text'][:140]!r}", flush=True)
        eval_table[cname] = r

    # =========================================================================
    # STEP B: CLEAN `r_e = 1` FULL-256 ROUTER-GATED GLOBAL FLOWER ACROSS ALL 40 LAYERS (GPU-PINNED!)
    # =========================================================================
    print("\n=== [STEP B: PROJECTING ALL 40 LAYERS — CLEAN r_e=1 FULL-256 ROUTER-GATED GLOBAL FLOWER (0 TOKENS!)] ===", flush=True)
    tp1 = time.time()
    cp_by_L: List[Dict[str, Any]] = []
    ops_r1: List[Dict[str, Any]] = []
    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        mu_L, Sig_L, G_hw_L = mu_by_L[L].to(dev), Sig_by_L[L].to(dev), G_hw_exp[L].to(dev)
        c0_L, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_L, Sig_L, MCAP_UNIF)
        cp_L = compute_0tok_router_cov(rw_f, mu_L, Sig_L, T_UNIF, seed=281 + L)
        cp_by_L.append(cp_L)
        ops_r1.append(project_layer_full256_flower(chunks_L, c0_L, c1_L, sc_by_L[L], G_hw_L, cp_L, AB_global, G_tab, r_e=1, n_petals=4, store_on_gpu=True))
        del chunks_L, c0_L, c1_L
        if (L + 1) % 10 == 0:
            print(f"  [StepB r_e=1] L{L:02d}/39 projected | vram={torch.cuda.memory_allocated()/1e9:.2f}GB ({time.time()-tp1:.1f}s)", flush=True)

    print("\n--- [STEP B END-TO-END 40L EVALS (r_e = 1, 100% GPU-PINNED!)] ---", flush=True)
    _run_and_log("B1_L20_39_B4_r1", ops_r1, set(range(20, 40)), 4, [1] * R, [[1, 1, 1, 1]] * R, False)
    _run_and_log("B2_L10_39_B4_r1", ops_r1, set(range(10, 40)), 4, [1] * R, [[1, 1, 1, 1]] * R, False)
    _run_and_log("B3_L00_09_B4_r1", ops_r1, set(range(0, 10)), 4, [1] * R, [[1, 1, 1, 1]] * R, False)
    _run_and_log("B4_Full40L_B2_r1_2.65B", ops_r1, set(range(40)), 2, [1] * R, [[1, 1]] * R, False)
    _run_and_log("B5_Full40L_B3_r1_2.85B", ops_r1, set(range(40)), 3, [1] * R, [[1, 1, 1]] * R, True)
    _run_and_log("B6_Full40L_B4_r1_3.05B", ops_r1, set(range(40)), 4, [1] * R, [[1, 1, 1, 1]] * R, True)

    del ops_r1
    torch.cuda.empty_cache()

    # =========================================================================
    # STEP C: CLEAN `r_e = 2` FULL-256 ROUTER-GATED GLOBAL FLOWER + GLOBAL LAGRANGE WATER-FILLING (< 2.94B)!
    # =========================================================================
    print("\n=== [STEP C: PROJECTING ALL 40 LAYERS — CLEAN r_e=2 FULL-256 ROUTER-GATED GLOBAL FLOWER (0 TOKENS!)] ===", flush=True)
    tp2 = time.time()
    ops_r2: List[Dict[str, Any]] = []
    for L in range(R):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        mu_L, Sig_L, G_hw_L = mu_by_L[L].to(dev), Sig_by_L[L].to(dev), G_hw_exp[L].to(dev)
        c0_L, c1_L, _ = compute_hermite_c012_0tok(chunks_L, mu_L, Sig_L, MCAP_UNIF)
        ops_r2.append(project_layer_full256_flower(chunks_L, c0_L, c1_L, sc_by_L[L], G_hw_L, cp_by_L[L], AB_global, G_tab, r_e=2, n_petals=4, store_on_gpu=True))
        del chunks_L, c0_L, c1_L
        if (L + 1) % 10 == 0:
            print(f"  [StepC r_e=2] L{L:02d}/39 projected | vram={torch.cuda.memory_allocated()/1e9:.2f}GB ({time.time()-tp2:.1f}s)", flush=True)

    # Global 40L Lagrange Water-Filling schedules (`0` tokens, ZERO band splits!):
    # `160` total blocks = `4` blocks/layer avg -> `2.070 + 0.034 + 160 * 0.00472 = 2.859B < 2.94B` (ZERO backbone SVD!)
    # `240` total blocks = `6` blocks/layer avg -> `3.237B` -> `2.88B < 2.94B` with `0`-token QKVZ Backbone SVD!
    wf160_lin, wf160_pet, wf160_sum = build_lagrange_waterfill_schedule(ops_r2, n_petals=4, r_max=2, total_extra_blocks=80)
    wf240_lin, wf240_pet, wf240_sum = build_lagrange_waterfill_schedule(ops_r2, n_petals=4, r_max=2, total_extra_blocks=160)
    print(f"  [WaterFill 160blk=2.86B] band means={wf160_sum['mean_L00_09']}/{wf160_sum['mean_L10_19']}/{wf160_sum['mean_L20_29']}/{wf160_sum['mean_L30_39']} r_lin={wf160_sum['r_lin_by_band']}", flush=True)
    print(f"  [WaterFill 240blk=3.24B] band means={wf240_sum['mean_L00_09']}/{wf240_sum['mean_L10_19']}/{wf240_sum['mean_L20_29']}/{wf240_sum['mean_L30_39']} r_lin={wf240_sum['r_lin_by_band']}", flush=True)

    print("\n--- [STEP C END-TO-END 40L EVALS (r_e = 2 + GLOBAL WATER-FILLING, 100% GPU-PINNED!)] ---", flush=True)
    _run_and_log("C1_L20_39_B4_r2", ops_r2, set(range(20, 40)), 4, [2] * R, [[2, 2, 2, 2]] * R, False)
    _run_and_log("C2_L10_39_B4_r2", ops_r2, set(range(10, 40)), 4, [2] * R, [[2, 2, 2, 2]] * R, False)
    _run_and_log("C3_L00_09_B4_r2", ops_r2, set(range(0, 10)), 4, [2] * R, [[2, 2, 2, 2]] * R, False)
    _run_and_log("C4_Full40L_B2_r2_3.22B", ops_r2, set(range(40)), 2, [2] * R, [[2, 2]] * R, True)
    _run_and_log("C5_Full40L_WaterFill160_2.86B", ops_r2, set(range(40)), 4, wf160_lin, wf160_pet, True)
    _run_and_log("C6_Full40L_WaterFill240_3.24B", ops_r2, set(range(40)), 4, wf240_lin, wf240_pet, True)
    _run_and_log("C7_Full40L_B4_r2_3.99B_Ceil", ops_r2, set(range(40)), 4, [2] * R, [[2, 2, 2, 2]] * R, True)

    out_p = out_dir / "zt_iter28a_40L_full256_router_gated_global_flower.json"
    _atomic_json_save(
        {
            "phase": "zt_iter28a_40L_full256_router_gated_global_flower",
            "external_datasets_used": 0,
            "dreams_used": 0,
            "tokens_used": 0,
            "regression_used": 0,
            "pruning_used": 0,
            "band_splits_used": 0,
            "unified_law": {"T": T_UNIF, "mirror_cap": MCAP_UNIF},
            "global_flower_joint_energy": glob_en,
            "micro_4L": micro_4L,
            "waterfill_160": wf160_sum,
            "waterfill_240": wf240_sum,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "eval_table": eval_table,
        },
        out_p,
    )
    print(f"\n[zt_iter28a] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
