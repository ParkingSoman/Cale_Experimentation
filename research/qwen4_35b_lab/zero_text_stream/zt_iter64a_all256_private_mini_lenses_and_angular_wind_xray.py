#!/usr/bin/env python3
"""ZT-Iter 64A: **10,000× ALL-256 PRIVATE MINI-LENSES (`0` EXPERTS DELETED, `0` SILU NEURONS DELETED, `<= 2.92B`!) + 256-PATCH LOCAL ANGULAR WIND FIELD + ANGULAR CONSISTENCY X-RAY (`0` Dreams, `0` Human Text, `0` SGD, `no_dc = 0.0`)!**

Why `ZT-Iter 64A` attacks the exact root cause proven by `60B + 62B + 63A`:
  - `60B + 62B + 63A` proved NO subset deleting `240/256` experts (not even `Ruler_K48 = 5.47B`, `DIAG_Top16_Ceiling`, or `SubCUR + W_Jac/W_lin_perp`) can cross the phase transition cleanly.
  - `60A` failed ONLY because it forced ALL `256` experts into ONE SHARED bottleneck.
  - **Shonu's 10,000× Insight:** Keep **ALL `256 / 256` EXPERTS ALIVE** on `L00–24` (`L25–39 = 0.000B`) and compress **PRIVATELY INSIDE EACH EXPERT `e` ALONE**:
    1. **Version A — `All256_MiniLens` (`2.916B < 2.94B`, ALL `131,072` SiLU neurons kept alive!):**
       `f_e(x) = A_e @ d_e @ (capped_silu(g_e @ (B_e @ x)) * (u_e @ (B_e @ x)))`
       Exact global Eckart-Young theorem (ZERO sample matrix inversion, exact `||Q Q^T||_2 = 1` contraction!):
         - `Q_in = top_{r_in}_LSV(S_e [G_e; U_e] X_w^T)` -> `[g_e; u_e] = S_e^{-1} Q_in`, `B_e = Q_in^T S_e [G_e; U_e]`!
         - `P_out = top_{r_out}_LSV((W_g D_e) H_w)` -> `A_e = W_g^{-1} P_out`, `d_e = P_out^T (W_g D_e)`!
       Tests: `A0_0Tok_PureW` (**LITERAL 0-TOKEN WEIGHT SVD!**), `A1_Cone_34_34` (`2.916B`), `A1b_Cone_GsysRow_34_34` (`2.916B`), `A1c_Asym_42_24` (`2.909B`), `A1d_Asym_24_44` (`2.883B`), `A1f_M128_r43` (`2.923B`), plus `r=16, 48` spectrum!
    2. **Version B — `All256_AngularPatch` (`2.843B < 2.94B`, ALL `256` experts as private rank-44 local angular bends!):**
       `y(x) = sum_e p_e(x) * A_e (B_e x)` — both `B1_ExactJac_r44` (`0` `Y_t` regression!) and `B2_ConeLin_r44`, plus `B3_Hybrid` (`256 × r22 + 8 full = 2.896B`).
    3. **Test 2 — Direct Angular Consistency Audit of Missing Vector `δ(x) = y_full(x) - y_subcur(x)`:**
       Measures perpendicular fraction `||δ_⊥||^2 / ||δ||^2`, pure skew-symmetric rotation `Ω x` (`Ω^T = -Ω`), global `W_perp x`, and 256-patch local angular field!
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
from tangent_atlas_and_subspace_probe import capped_silu_and_deriv  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    compute_whole_system_floor39_gsys,
)
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_subcur_op  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter59a_router_cone_weighted_mixed_subcur_2p94B import (  # noqa: E402
    build_cone_mixed_ops_from_bundle,
    precompute_layer_cone_bundle,
)
from zt_iter62b_clean_freqbpe_super_experts_and_union_pivchol_2p94B import build_clean_wgraph_dualrole  # noqa: E402
from zt_iter63a_anchor_protected_routed_jacobian_and_wholeword_2p93B import (  # noqa: E402
    build_anchor_perp_projector,
    get_whole_word_english_bpe_ids,
)

IMMUTABLE_64A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_64A.pt")
OPS_64A_CACHE = Path("/content/cache/zt_iter64a_best_40L_ops.pt")


def _invert_sym_metric(W_g: torch.Tensor) -> torch.Tensor:
    evals, evecs = torch.linalg.eigh(0.5 * (W_g.double() + W_g.double().T))
    evals_inv = 1.0 / evals.clamp_min(1e-5)
    return ((evecs * evals_inv.unsqueeze(0)) @ evecs.T).float()


@torch.no_grad()
def _batched_top_r_lsv(Y: torch.Tensor, r: int) -> torch.Tensor:
    """Exact top-`r` left singular vectors of batched `Y [B, M, N]` via Gram `eigh` on smaller dim (`15×` faster than per-expert `svd`!)."""
    _, M, N = int(Y.shape[0]), int(Y.shape[1]), int(Y.shape[2])
    r = min(int(r), M, N)
    if M <= N:
        G = torch.bmm(Y, Y.transpose(1, 2))
        G = 0.5 * (G + G.transpose(1, 2))
        _, evecs = torch.linalg.eigh(G)
        return evecs[:, :, -r:].flip(-1)
    G = torch.bmm(Y.transpose(1, 2), Y)
    G = 0.5 * (G + G.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(G)
    V_r = evecs[:, :, -r:].flip(-1)
    s_r = evals[:, -r:].flip(-1).clamp_min(1e-12).sqrt()
    Q = torch.bmm(Y, V_r) / s_r.unsqueeze(1)
    # Re-orthonormalize via cheap `[B, M, r]` QR so `Q^T Q == I` to machine precision even if rank-deficient!
    Q, _ = torch.linalg.qr(Q, mode="reduced")
    return Q


@torch.no_grad()
def build_all256_minilens_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_s: Optional[torch.Tensor],   # [N, D] fp32 or None for literal 0-token pure weight SVD!
    P_s: Optional[torch.Tensor],   # [N, E] fp32 or None
    W_g: torch.Tensor,             # [D, D] fp32 symmetric G_sys^{1/4}
    W_g_inv: torch.Tensor,         # [D, D] fp32 inverse of W_g
    mcap_v: float,
    sc_L: float,
    r_in: int = 34,
    r_out: int = 34,
    m_keep: int = 512,             # 512 = ALL 131,072 SiLU neurons kept! <512 = top-m_keep per expert
    gsys_row_weight: bool = False,
    p_pow: float = 0.5,            # sqrt(p_e) = exact L2 router weighting!
) -> Dict[str, Any]:
    """Build ALL-256 Private Mini-Lenses (`0` experts deleted, ZERO sample matrix inversion, 15× batched GPU Gram-eigh!)."""
    dev = W_g.device
    E = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks_L)
    D = int(W_g.shape[0])
    C_full = int(chunks_L[0]["g_full"].shape[1])
    M_c = min(int(m_keep), C_full)

    B_all = torch.empty((E, r_in, D), dtype=torch.bfloat16, device=dev)
    g_all = torch.empty((E, M_c, r_in), dtype=torch.bfloat16, device=dev)
    u_all = torch.empty((E, M_c, r_in), dtype=torch.bfloat16, device=dev)
    d_all = torch.empty((E, r_out, M_c), dtype=torch.bfloat16, device=dev)
    A_all = torch.empty((E, D, r_out), dtype=torch.bfloat16, device=dev)

    Wg_f = W_g.float()
    Wgi_f = W_g_inv.float()
    use_cone = (X_s is not None) and (P_s is not None)
    if use_cone:
        Xs_f = X_s.float()                              # [N, D]
        Ps_w = P_s.float().clamp_min(1e-12).pow(p_pow)  # [N, E]

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf = ch["g_full"].float()                       # [ec, C, D]
        uf = ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)        # [ec, D, C]
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            Ge = gf[b0:b1]                              # [B, C, D]
            Ue = uf[b0:b1]
            De = df[b0:b1]                              # [B, D, C]
            Wg_De = torch.einsum("ij,bjc->bic", Wg_f, De)  # [B, D, C]

            if M_c < C_full:
                if use_cone:
                    gx_0 = torch.einsum("bcd,nd->bcn", Ge, Xs_f)
                    ux_0 = torch.einsum("bcd,nd->bcn", Ue, Xs_f)
                    hv_0 = (capped_silu(gx_0, mcap_v) if mcap_v > 0.0 else F.silu(gx_0)) * ux_0
                    pw_b = Ps_w[:, e0_i + b0 : e0_i + b1].T.unsqueeze(1)  # [B, 1, N]
                    e_score = Wg_De.pow(2).sum(dim=1) * (hv_0 * pw_b).pow(2).sum(dim=2)
                    del gx_0, ux_0, hv_0
                else:
                    e_score = Wg_De.pow(2).sum(dim=1) * (Ge.pow(2).sum(dim=2) * Ue.pow(2).sum(dim=2)).sqrt()
                top_c = torch.topk(e_score, k=M_c, dim=1, largest=True).indices  # [B, M_c]
                Ge = torch.gather(Ge, 1, top_c.unsqueeze(-1).expand(-1, -1, D))
                Ue = torch.gather(Ue, 1, top_c.unsqueeze(-1).expand(-1, -1, D))
                De = torch.gather(De, 2, top_c.unsqueeze(1).expand(-1, D, -1))
                Wg_De = torch.gather(Wg_De, 2, top_c.unsqueeze(1).expand(-1, D, -1))

            Win = torch.cat([Ge, Ue], dim=1)            # [B, 2*M_c, D]
            if gsys_row_weight:
                s_row = Wg_De.norm(dim=1).clamp_min(1e-4)  # [B, M_c]
                s2 = torch.cat([s_row, s_row], dim=1)      # [B, 2*M_c]
                Win_s = Win * s2.unsqueeze(-1)
            else:
                s2 = None
                Win_s = Win

            if use_cone:
                pw_b = Ps_w[:, e0_i + b0 : e0_i + b1].T    # [B, N]
                Y_in = torch.einsum("bmd,nd->bmn", Win_s, Xs_f) * pw_b.unsqueeze(1)  # [B, 2*M_c, N]
                Q_in = _batched_top_r_lsv(Y_in, r_in)      # [B, 2*M_c, r_in]
                B_e = torch.bmm(Q_in.transpose(1, 2), Win_s)  # [B, r_in, D]
                L_in = (Q_in / s2.unsqueeze(-1)) if s2 is not None else Q_in
                g_e, u_e = L_in[:, :M_c, :], L_in[:, M_c:, :]  # [B, M_c, r_in]

                z_e = torch.einsum("brd,nd->brn", B_e, Xs_f)   # [B, r_in, N]
                gx_e = torch.bmm(g_e, z_e)
                ux_e = torch.bmm(u_e, z_e)
                H_w = ((capped_silu(gx_e, mcap_v) if mcap_v > 0.0 else F.silu(gx_e)) * ux_e) * pw_b.unsqueeze(1)
                Y_out = torch.bmm(Wg_De, H_w)              # [B, D, N]
                P_out = _batched_top_r_lsv(Y_out, r_out)   # [B, D, r_out]
                del Y_in, z_e, gx_e, ux_e, H_w, Y_out
            else:
                Q_in = _batched_top_r_lsv(Win_s, r_in)
                B_e = torch.bmm(Q_in.transpose(1, 2), Win_s)
                L_in = (Q_in / s2.unsqueeze(-1)) if s2 is not None else Q_in
                g_e, u_e = L_in[:, :M_c, :], L_in[:, M_c:, :]
                P_out = _batched_top_r_lsv(Wg_De, r_out)

            A_e = torch.einsum("ij,bjk->bik", Wgi_f, P_out)        # [B, D, r_out]
            d_e = torch.bmm(P_out.transpose(1, 2), Wg_De)          # [B, r_out, M_c]

            B_all[e0_i + b0 : e0_i + b1] = B_e.to(torch.bfloat16)
            g_all[e0_i + b0 : e0_i + b1] = g_e.to(torch.bfloat16)
            u_all[e0_i + b0 : e0_i + b1] = u_e.to(torch.bfloat16)
            d_all[e0_i + b0 : e0_i + b1] = d_e.to(torch.bfloat16)
            A_all[e0_i + b0 : e0_i + b1] = A_e.to(torch.bfloat16)
            del Ge, Ue, De, Wg_De, Win, Win_s, Q_in, B_e, L_in, g_e, u_e, P_out, A_e, d_e
        del gf, uf, df

    return {
        "kind": "all256_minilens",
        "is_zero": False,
        "B_e": B_all,            # [E, r_in, D] bf16
        "g_e": g_all,            # [E, M_c, r_in] bf16
        "u_e": u_all,            # [E, M_c, r_in] bf16
        "d_e": d_all,            # [E, r_out, M_c] bf16
        "A_e": A_all,            # [E, D, r_out] bf16
        "mcap": float(mcap_v),
        "out_scale": 1.0,
    }


@torch.no_grad()
def build_all256_angular_patch_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_s: torch.Tensor,          # [N, D] fp32
    P_s: torch.Tensor,          # [N, E] fp32
    W_g: torch.Tensor,
    W_g_inv: torch.Tensor,
    mcap_v: float,
    sc_L: float,
    r_patch: int = 44,
    mode: str = "cone_lin",     # "cone_lin" or "exact_jac"
    P_perp: Optional[torch.Tensor] = None,
    lam_rel: float = 0.05,
    jac_gamma: float = 0.50,
) -> Dict[str, Any]:
    """Build ALL-256 Private Rank-`r` Local Angular Wind Patches: `y(x) = sum_e p_e(x) * A_e (B_e x)`!"""
    dev = W_g.device
    E = sum(int(ch["e1"]) - int(ch["e0"]) for ch in chunks_L)
    D = int(W_g.shape[0])
    Xs_f = X_s.float()
    Ps_f = P_s.float().clamp_min(1e-12)
    Wg_f, Wgi_f = W_g.float(), W_g_inv.float()
    eye_D = torch.eye(D, dtype=torch.float32, device=dev)

    B_all = torch.empty((E, r_patch, D), dtype=torch.bfloat16, device=dev)
    A_all = torch.empty((E, D, r_patch), dtype=torch.bfloat16, device=dev)

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            Ge, Ue, De = gf[b0:b1], uf[b0:b1], df[b0:b1]  # [B, C, D], [B, D, C]
            we = Ps_f[:, e0_i + b0 : e0_i + b1].T         # [B, N]
            we_norm = we / we.sum(dim=1, keepdim=True).clamp_min(1e-12)
            gx = torch.einsum("bcd,nd->bnc", Ge, Xs_f)    # [B, N, C]
            ux = torch.einsum("bcd,nd->bnc", Ue, Xs_f)
            if mode == "exact_jac":
                sv, sd = capped_silu_and_deriv(gx, mcap_v) if mcap_v > 0.0 else (F.silu(gx), torch.sigmoid(gx) * (1.0 + gx * (1.0 - torch.sigmoid(gx))))
                cg = (we_norm.unsqueeze(-1) * (sd * ux)).sum(dim=1)  # [B, C]
                cu = (we_norm.unsqueeze(-1) * sv).sum(dim=1)         # [B, C]
                J_e = torch.bmm(De * cg.unsqueeze(1), Ge) + torch.bmm(De * cu.unsqueeze(1), Ue)  # [B, D, D]
                if P_perp is not None:
                    J_e = torch.einsum("bij,jk->bik", J_e, P_perp)
                Wg_W = torch.einsum("ij,bjk->bik", Wg_f, jac_gamma * J_e)  # [B, D, D]
                P_r = _batched_top_r_lsv(Wg_W, r_patch)                    # [B, D, r]
                A_e = torch.einsum("ij,bjk->bik", Wgi_f, P_r)
                B_e = torch.bmm(P_r.transpose(1, 2), Wg_W)                 # [B, r, D]
                del sv, sd, cg, cu, J_e, Wg_W, P_r
            else:
                hv = (capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)) * ux  # [B, N, C]
                Ye = torch.bmm(hv, De.transpose(1, 2))                               # [B, N, D]
                sw = we_norm.sqrt().unsqueeze(-1)                                    # [B, N, 1]
                Xw = Xs_f.unsqueeze(0) * sw                                          # [B, N, D]
                Yw_g = torch.einsum("bnd,kd->bnk", Ye, Wg_f) * sw                    # [B, N, D]
                Cxx = torch.bmm(Xw.transpose(1, 2), Xw)                              # [B, D, D]
                tr_x = Cxx.diagonal(dim1=1, dim2=2).mean(dim=1).clamp_min(1e-10)     # [B]
                Cxx_reg = Cxx + (lam_rel * tr_x).view(-1, 1, 1) * eye_D.unsqueeze(0)
                W_g_T = torch.linalg.solve(Cxx_reg, torch.bmm(Xw.transpose(1, 2), Yw_g))  # [B, D, D]
                Yw_hat_T = torch.bmm(W_g_T.transpose(1, 2), Xw.transpose(1, 2))      # [B, D, N]
                P_r = _batched_top_r_lsv(Yw_hat_T, r_patch)                          # [B, D, r]
                A_e = torch.einsum("ij,bjk->bik", Wgi_f, P_r)
                B_e = torch.bmm(P_r.transpose(1, 2), W_g_T.transpose(1, 2))
                del hv, Ye, sw, Xw, Yw_g, Cxx, Cxx_reg, W_g_T, Yw_hat_T, P_r
            B_all[e0_i + b0 : e0_i + b1] = B_e.to(torch.bfloat16)
            A_all[e0_i + b0 : e0_i + b1] = A_e.to(torch.bfloat16)
            del Ge, Ue, De, gx, ux, A_e, B_e
        del gf, uf, df

    return {
        "kind": "all256_angular_patch",
        "is_zero": False,
        "B_e": B_all,   # [E, r_patch, D] bf16
        "A_e": A_all,   # [E, D, r_patch] bf16
        "out_scale": 1.0,
    }


@torch.no_grad()
def eval_64a_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    if op.get("is_zero", False):
        return torch.zeros_like(x, dtype=torch.float32)
    kind = op.get("kind", "subcur")
    if kind == "all256_minilens":
        N, D = int(x.shape[0]), int(x.shape[1])
        B_e, g_e, u_e, d_e, A_e = op["B_e"], op["g_e"], op["u_e"], op["d_e"], op["A_e"]
        E, r_in = int(B_e.shape[0]), int(B_e.shape[1])
        r_out = int(A_e.shape[2])
        mcap_v = float(op.get("mcap", 1.28))
        osc = float(op.get("out_scale", 1.0))
        B_flat = B_e.reshape(E * r_in, D)
        A_flat = A_e.permute(1, 0, 2).reshape(D, E * r_out)
        out = torch.empty((N, D), dtype=torch.float32, device=x.device)
        bs = 128
        for i0 in range(0, N, bs):
            i1 = min(i0 + bs, N)
            xb = x[i0:i1].to(torch.bfloat16)
            pb = p[i0:i1].to(torch.bfloat16)
            z = F.linear(xb, B_flat).view(i1 - i0, E, r_in)  # [nc, E, r_in]
            ga = torch.einsum("ner,ecr->nec", z, g_e)         # [nc, E, M_c]
            ua = torch.einsum("ner,ecr->nec", z, u_e)
            ha = (capped_silu(ga.float(), mcap_v) if mcap_v > 0.0 else F.silu(ga.float())) * ua.float()
            ho = torch.einsum("nec,ekc->nek", ha.to(torch.bfloat16), d_e)  # [nc, E, r_out]
            ho = ho * pb.unsqueeze(-1)
            out[i0:i1] = F.linear(ho.reshape(i1 - i0, E * r_out), A_flat).float() * osc
        return out
    if kind == "all256_angular_patch":
        N, D = int(x.shape[0]), int(x.shape[1])
        B_e, A_e = op["B_e"], op["A_e"]
        E, r_p = int(B_e.shape[0]), int(B_e.shape[1])
        osc = float(op.get("out_scale", 1.0))
        xb = x.to(torch.bfloat16)
        pb = p.to(torch.bfloat16)
        z = F.linear(xb, B_e.reshape(E * r_p, D)).view(N, E, r_p) * pb.unsqueeze(-1)
        y = F.linear(z.reshape(N, E * r_p), A_e.permute(1, 0, 2).reshape(D, E * r_p)).float() * osc
        if op.get("hybrid_subcur") is not None:
            y = y + eval_subcur_op(x, p, op["hybrid_subcur"])
        return y
    return eval_subcur_op(x, p, op)


def est_params_B_64a(ops_40L: List[Dict[str, Any]], D: int = 2048, base_B: float = 1.690) -> float:
    tot = 0
    for op in ops_40L:
        if op.get("is_zero", False):
            continue
        kind = op.get("kind", "subcur")
        if kind == "all256_minilens":
            for k in ("B_e", "g_e", "u_e", "d_e", "A_e"):
                tot += int(op[k].numel())
        elif kind == "all256_angular_patch":
            tot += int(op["B_e"].numel()) + int(op["A_e"].numel())
            if op.get("hybrid_subcur") is not None:
                sub = op["hybrid_subcur"]
                tot += int(sub["keep_e"].numel()) * (3 * D)
                if sub.get("A_mix_256") is not None:
                    tot += int(sub["A_mix_256"].numel())
        else:
            tot += int(op["keep_e"].numel()) * (3 * D)
            if op.get("A_mix_256") is not None:
                tot += int(op["A_mix_256"].numel())
    return round(base_B + tot / 1e9, 3)


@torch.no_grad()
def fit_skew_angular_rotation(X_fit: torch.Tensor, Delta_fit: torch.Tensor, lam_rel: float = 0.05) -> torch.Tensor:
    """Fit pure skew-symmetric angular wind field `Ω` (`Ω^T = -Ω`, guarantees `x^T (Ω x) == 0` everywhere on sphere!).
    Solves `min_{Ω^T = -Ω} || X Ω^T - Δ ||_F^2 + λ ||Ω||_F^2` via exact closed-form Sylvester equation:
      `(Cxx + λ I) Ω + Ω (Cxx + λ I) = C_Δx - C_xΔ`!
    """
    X = X_fit.double()
    D_t = Delta_fit.double()
    N = float(X.shape[0])
    Cxx = (X.T @ X) / N
    M = (D_t.T @ X - X.T @ D_t) / N  # skew-symmetric RHS (`M^T = -M`)!
    tr_x = float(torch.diagonal(Cxx).mean().clamp_min(1e-10).item())
    evals, evecs = torch.linalg.eigh(Cxx + (lam_rel * tr_x) * torch.eye(X.shape[1], dtype=torch.float64, device=X.device))
    M_rot = evecs.T @ M @ evecs
    Om_rot = M_rot / (evals.unsqueeze(1) + evals.unsqueeze(0))
    Om = evecs @ Om_rot @ evecs.T
    Om = 0.5 * (Om - Om.T)
    return Om.float()


@torch.no_grad()
def apply_layer_enc_64a(ops_L: List[Dict[str, Any]], gamma: float, max_cap: float = 1.80) -> List[Dict[str, Any]]:
    out = []
    for op in ops_L:
        o2 = dict(op)
        if not o2.get("is_zero", False) and "body_rms_ratio" in o2:
            r = max(0.25, float(o2["body_rms_ratio"]))
            o2["out_scale"] = min(max_cap, max(0.5, (1.0 / r) ** gamma))
        out.append(o2)
    return out


@torch.no_grad()
def eval_40L_64a(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    T_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: List[torch.Tensor],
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
            co = eval_64a_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in (5, 9, 14, 19, 24, 39):
            hr, h18 = h_ref_40[L].to(dev).float(), hp[:18].float()
            cs, tcs, dcs, sks, nr = [], [], [], [], []
            for i in range(18):
                a_t, b_t = h18[i, 1 : lp_list[i] + 1], hr[i, 1 : lp_list[i] + 1]
                cs.append(float(F.cosine_similarity(a_t.reshape(1, -1), b_t.reshape(1, -1)).item()))
                tcs.append(float(F.cosine_similarity((a_t - a_t.mean(dim=0, keepdim=True)).reshape(1, -1), (b_t - b_t.mean(dim=0, keepdim=True)).reshape(1, -1)).item()))
                dcs.append(float(F.cosine_similarity(h18[i, lp_list[i] : lp_list[i] + 1], hr[i, lp_list[i] : lp_list[i] + 1]).item()))
                sks.append(float(F.cosine_similarity(h18[i, 0:1], hr[i, 0:1]).item()))
                nr.append(float(a_t.norm().item() / b_t.norm().clamp_min(1e-6).item()))
            traj[f"L{L:02d}"] = f"{sum(cs)/18:.2f}(tc={sum(tcs)/18:.2f},dc={sum(dcs)/18:.2f},sk={sum(sks)/18:.2f},{sum(nr)/18:.2f}x)"
    lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, engine.tokenizer)["summary"]
    out: Dict[str, Any] = {"probes": sm, "traj": traj}

    if run_socratic and float(sm["overall_reasoning"]["top1_acc"]) >= 0.20:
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
                        co = eval_64a_op(mf.float(), px, op).to(engine.dtype)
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
        D, E, C = 32, 4, 16
        chunks = [{"e0": 0, "e1": E, "g_full": torch.randn(E, C, D) * 0.2, "u_full": torch.randn(E, C, D) * 0.2, "dn_full": torch.randn(E, D, C) * 0.2}]
        Xs = torch.randn(48, D)
        Ps = F.softmax(torch.randn(48, E), dim=-1)
        Wg = torch.eye(D)
        op_m = build_all256_minilens_op(chunks, Xs, Ps, Wg, Wg, 1.28, 1.0, r_in=8, r_out=8, m_keep=C)
        op_0 = build_all256_minilens_op(chunks, None, None, Wg, Wg, 1.28, 1.0, r_in=8, r_out=8, m_keep=C)
        op_a = build_all256_angular_patch_op(chunks, Xs, Ps, Wg, Wg, 1.28, 1.0, r_patch=8, mode="cone_lin")
        op_j = build_all256_angular_patch_op(chunks, Xs, Ps, Wg, Wg, 1.28, 1.0, r_patch=8, mode="exact_jac")
        y_m, y_0, y_a, y_j = eval_64a_op(Xs, Ps, op_m), eval_64a_op(Xs, Ps, op_0), eval_64a_op(Xs, Ps, op_a), eval_64a_op(Xs, Ps, op_j)
        assert y_m.shape == (48, D) and y_0.shape == (48, D) and y_a.shape == (48, D) and y_j.shape == (48, D)
        Om = fit_skew_angular_rotation(Xs, y_m)
        assert float((Om + Om.T).abs().max().item()) < 1e-5
        assert float((Xs * (Xs @ Om.T)).sum(dim=-1).abs().max().item()) < 1e-3
        # Verify exact honest < 2.94B parameter budgets across 25L:
        o_ml34 = [{"kind": "all256_minilens", "is_zero": False, "B_e": torch.empty(256, 34, 2048), "g_e": torch.empty(256, 512, 34), "u_e": torch.empty(256, 512, 34), "d_e": torch.empty(256, 34, 512), "A_e": torch.empty(256, 2048, 34)}] * 25 + [make_true_zero_op(2048)] * 15
        o_ml42 = [{"kind": "all256_minilens", "is_zero": False, "B_e": torch.empty(256, 42, 2048), "g_e": torch.empty(256, 512, 42), "u_e": torch.empty(256, 512, 42), "d_e": torch.empty(256, 24, 512), "A_e": torch.empty(256, 2048, 24)}] * 25 + [make_true_zero_op(2048)] * 15
        o_ap44 = [{"kind": "all256_angular_patch", "is_zero": False, "B_e": torch.empty(256, 44, 2048), "A_e": torch.empty(256, 2048, 44)}] * 25 + [make_true_zero_op(2048)] * 15
        b34, b42, bap = est_params_B_64a(o_ml34), est_params_B_64a(o_ml42), est_params_B_64a(o_ap44)
        assert b34 < 2.94 and b42 < 2.94 and bap < 2.94
        print(f"[zt_iter64a SMOKE PASS] MiniLens34={b34:.3f}B | Asym42_24={b42:.3f}B | AngPatch44={bap:.3f}B | Skew Ω exact x^T Ω x == 0!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    ww_vocab = get_whole_word_english_bpe_ids(tok, max_id=8192)
    ids_s17, dec_s17_i = build_clean_wgraph_dualrole(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, ww_vocab, n_seqs=160, u_len=20, a_len=20, top_k=8, temp=0.70, seed=641)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False) if GSYS_44A_CACHE.exists() else {"G_sys": compute_whole_system_floor39_gsys(engine, ids_s17, n_batches=24, bs=2)}
    G_sys_40: List[torch.Tensor] = _gobj["G_sys"] if isinstance(_gobj, dict) else _gobj
    W_g_25 = [build_gsys_sqrt(G_sys_40[L], beta=0.85, power=0.25, dev=dev).cpu() for L in range(25)]

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    # Intrinsic median scales `sc_50_65`:
    m_t8 = capture_oracle_s_traj(engine, ids_s17, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    T_50_65 = [0.50 if L < 6 else 0.65 for L in range(R)]
    mc_25 = [1.28 if L < 25 else 0.0 for L in range(R)]
    sc_50_65 = [1.0] * R
    for L in range(25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", T_50_65[L], 1.28, 1.0)
        sc_50_65[L] = min(12.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_t8
    z_25_39 = set(range(25, 40))

    m_s17 = capture_oracle_s_traj(engine, ids_s17, T_50_65, mc_25, sc_50_65, zero_set=z_25_39, max_L=25)

    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_ref_5065: List[torch.Tensor] = []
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
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_50_65[L], mc_25[L], sc_50_65[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_ref_5065.append(hp[:18].cpu())
        del hp

    # =========================================================================
    # PART 1: 60-SECOND X-RAY ON `L00, L03, L05, L09, L15, L21`
    #   Test 1: ALL-256 Private Mini-Lenses (Version A) vs ALL-256 Angular Patches (Version B)
    #   Test 2: Angular Consistency Audit on Missing Vector `δ(x) = y_full - y_subcur`!
    # =========================================================================
    print("\n=== [PART 1: ALL-256 PRIVATE MINI-LENSES (0 DELETED EXPERTS!) & ANGULAR CONSISTENCY X-RAY] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    p1_ang: Dict[str, Any] = {}
    xray_layers = (0, 3, 5, 9, 15, 21)

    for L in xray_layers:
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        Wgi_L = _invert_sym_metric(Wg_L)

        mf_L = m_s17[L].to(dev).float()
        Xb_all = mf_L[:, 1:, :].reshape(-1, D)
        Xd_L = mf_L[:, dec_s17_i, :]
        xs_L = mf_L[:, 0, :].mean(dim=0, keepdim=True)
        # Include BOTH body AND decision tokens (`N = 640`) in the cone covariance so DEC is inside every expert's private cone too!
        st = max(1, int(Xb_all.shape[0]) // 512)
        X_cone = torch.cat([Xb_all[::st][:512], Xd_L[:128]], dim=0)  # [640, D]
        P_cone = router_probs_any(X_cone, rw_f, Tv)
        P_perp_L = build_anchor_perp_projector(Xb_all, Xd_L, xs_L, include_body_mean=True)

        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        # Reference `SubCUR` (`2.930B`, deletes 240/256 experts) for side-by-side + `δ(x)` audit:
        b17 = precompute_layer_cone_bundle(chunks_L, m_s17[L], dec_s17_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
        b17_w05 = dict(b17); b17_w05["w_r"] = b17["w_r"].clamp_min(1e-12).pow(0.5)
        op_sub = build_cone_mixed_ops_from_bundle(chunks_L, b17_w05, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]

        ops_test = [
            ("REF_SubCUR12_Del244", op_sub),
            ("A0_0Tok_PureW_r34", build_all256_minilens_op(chunks_L, None, None, Wg_L, Wgi_L, mc, sc, r_in=34, r_out=34, m_keep=512, gsys_row_weight=False)),
            ("A0b_0Tok_GsysR_r34", build_all256_minilens_op(chunks_L, None, None, Wg_L, Wgi_L, mc, sc, r_in=34, r_out=34, m_keep=512, gsys_row_weight=True)),
            ("A1_Cone_r16_Diag", build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=16, r_out=16, m_keep=512, gsys_row_weight=False)),
            ("A1_Cone_r34_2p92B", build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=34, r_out=34, m_keep=512, gsys_row_weight=False)),
            ("A1b_Cone_GsysR_r34", build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=34, r_out=34, m_keep=512, gsys_row_weight=True)),
            ("A1c_Asym_42_24", build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=42, r_out=24, m_keep=512, gsys_row_weight=True)),
            ("A1d_Asym_24_44", build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=24, r_out=44, m_keep=512, gsys_row_weight=True)),
            ("A1e_Cone_r48_Diag", build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=48, r_out=48, m_keep=512, gsys_row_weight=True)),
            ("A1f_M128_r43_2p92B", build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=43, r_out=43, m_keep=128, gsys_row_weight=True)),
            ("B1_ExactJac_r44", build_all256_angular_patch_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_patch=44, mode="exact_jac", P_perp=None, jac_gamma=0.50)),
            ("B2_ConeLin_r44", build_all256_angular_patch_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_patch=44, mode="cone_lin", lam_rel=0.05)),
        ]
        print(f"  L{L:02d} (T={Tv}):", flush=True)
        row_l: Dict[str, Any] = {}
        for tag, op_l in ops_test:
            yp_b, yp_d = eval_64a_op(x_b, p_b, op_l), eval_64a_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b); bc = _cent_r2(yt_b, yp_b); bg, _ = _r2(yt_b @ Wg_L, yp_b @ Wg_L); rd, _ = _r2(yt_d, yp_d)
            row_l[tag] = {"B_unc": rb, "B_cent": bc, "B_gsys": bg, "rms": rmb, "DEC": rd}
            print(f"    {tag:<20} | B_unc={rb:+.4f} B_cent={bc:+.4f} B_gsys={bg:+.4f} ({rmb:.2f}x) | DEC={rd:+.4f}", flush=True)
        p1_res[f"L{L:02d}"] = row_l

        # Test 2: Angular Consistency Audit on `δ(x) = y_full(x) - y_subcur(x)`!
        y_sub_b = eval_64a_op(x_b, p_b, op_sub)
        delta_unseen = yt_b - y_sub_b  # [Nb, D]
        x_hat = F.normalize(x_b, dim=-1)
        rad = (delta_unseen * x_hat).sum(dim=-1, keepdim=True) * x_hat
        perp_frac = float((delta_unseen - rad).pow(2).sum().item() / delta_unseen.pow(2).sum().clamp_min(1e-12).item())

        # Fit pure skew-symmetric `Ω` (`Ω^T = -Ω`) on `X_cone` (zero peeking!) and evaluate on unseen `delta_unseen`:
        yt_c = eval_chunks_mode(chunks_L, X_cone, rw_f, "soft", Tv, mc, sc)
        delta_c = yt_c - eval_64a_op(X_cone, P_cone, op_sub)
        Om_skew = fit_skew_angular_rotation(X_cone, delta_c, lam_rel=0.10)
        r2_skew_delta, _ = _r2(delta_unseen, x_b @ Om_skew.T)
        # Also fit oracle upper-bound skew `Ω` directly on `x_b -> delta_unseen` (READ-ONLY diagnostic ceiling for global angular formula!):
        Om_ora = fit_skew_angular_rotation(x_b, delta_unseen, lam_rel=0.05)
        r2_skew_ora, _ = _r2(delta_unseen, x_b @ Om_ora.T)
        p1_ang[f"L{L:02d}"] = {"perp_frac": round(perp_frac, 4), "r2_skew_cone": r2_skew_delta, "r2_skew_ora_ceil": r2_skew_ora}
        print(f"    [ANGULAR δ(x) AUDIT] perp_frac={100*perp_frac:.1f}% | skew_Ω(cone) R²={r2_skew_delta:+.4f} | skew_Ω(oracle_ceil) R²={r2_skew_ora:+.4f}", flush=True)
        del chunks_L, Wg_L, Wgi_L, b17, b17_w05, ops_test, mf_L, Xb_all, Xd_L, xs_L, X_cone, P_cone, P_perp_L
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: AUTOMATICALLY BUILD & TEST TOP ALL-256 (`<= 2.93B`) CANDIDATES FULL-40L + LIVE SOCRATIC!
    # =========================================================================
    # Rank the `<= 2.93B` All-256 architectures by mean unseen `B_gsys` across `L00, L03, L05, L09, L15, L21`:
    budget_tags = ["A0_0Tok_PureW_r34", "A0b_0Tok_GsysR_r34", "A1_Cone_r34_2p92B", "A1b_Cone_GsysR_r34", "A1c_Asym_42_24", "A1d_Asym_24_44", "A1f_M128_r43_2p92B", "B1_ExactJac_r44", "B2_ConeLin_r44"]
    tag_scores = {}
    for tg in budget_tags:
        tag_scores[tg] = sum(p1_res[f"L{L:02d}"][tg]["B_gsys"] for L in xray_layers) / len(xray_layers)
    ranked = sorted(tag_scores.items(), key=lambda kv: kv[1], reverse=True)
    print("\n=== [PART 1 SUMMARY — MEAN UNSEEN B_gsys ACROSS 6 LAYERS (<= 2.93B ALL-256!)] ===", flush=True)
    for tg, sc_m in ranked:
        print(f"  {tg:<22}: mean B_gsys = {sc_m:+.4f}", flush=True)

    # Always test: (1) Top-1 overall `<= 2.93B` All-256 winner, (2) Best pure `0-Token` All-256 (`A0`/`A0b`), (3) Best `Version B` (`B2_ConeLin_r44`), plus mild EnC!
    top_ml = max(["A1_Cone_r34_2p92B", "A1b_Cone_GsysR_r34", "A1c_Asym_42_24", "A1d_Asym_24_44", "A1f_M128_r43_2p92B"], key=lambda tg: tag_scores[tg])
    top_0t = max(["A0_0Tok_PureW_r34", "A0b_0Tok_GsysR_r34"], key=lambda tg: tag_scores[tg])
    top_vb = max(["B1_ExactJac_r44", "B2_ConeLin_r44"], key=lambda tg: tag_scores[tg])
    print(f"\n=== [PART 2: FULL-40L + LIVE SOCRATIC FOR TOP ALL-256 WINNERS: {top_ml}, {top_0t}, {top_vb}] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}
    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    def _build_by_tag(tag: str, chunks_L: List[Dict[str, torch.Tensor]], X_cone: torch.Tensor, P_cone: torch.Tensor, Wg_L: torch.Tensor, Wgi_L: torch.Tensor, mc: float, sc: float) -> Dict[str, Any]:
        if tag == "A0_0Tok_PureW_r34":
            return build_all256_minilens_op(chunks_L, None, None, Wg_L, Wgi_L, mc, sc, r_in=34, r_out=34, m_keep=512, gsys_row_weight=False)
        if tag == "A0b_0Tok_GsysR_r34":
            return build_all256_minilens_op(chunks_L, None, None, Wg_L, Wgi_L, mc, sc, r_in=34, r_out=34, m_keep=512, gsys_row_weight=True)
        if tag == "A1_Cone_r34_2p92B":
            return build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=34, r_out=34, m_keep=512, gsys_row_weight=False)
        if tag == "A1b_Cone_GsysR_r34":
            return build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=34, r_out=34, m_keep=512, gsys_row_weight=True)
        if tag == "A1c_Asym_42_24":
            return build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=42, r_out=24, m_keep=512, gsys_row_weight=True)
        if tag == "A1d_Asym_24_44":
            return build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=24, r_out=44, m_keep=512, gsys_row_weight=True)
        if tag == "A1f_M128_r43_2p92B":
            return build_all256_minilens_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_in=43, r_out=43, m_keep=128, gsys_row_weight=True)
        if tag == "B1_ExactJac_r44":
            return build_all256_angular_patch_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_patch=44, mode="exact_jac", jac_gamma=0.50)
        return build_all256_angular_patch_op(chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc, r_patch=44, mode="cone_lin", lam_rel=0.05)

    ops_ml_25: List[Dict[str, Any]] = []
    ops_0t_25: List[Dict[str, Any]] = []
    ops_vb_25: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        Wgi_L = _invert_sym_metric(Wg_L)
        mf_L = m_s17[L].to(dev).float()
        Xb_all, Xd_L = mf_L[:, 1:, :].reshape(-1, D), mf_L[:, dec_s17_i, :]
        st = max(1, int(Xb_all.shape[0]) // 512)
        X_cone = torch.cat([Xb_all[::st][:512], Xd_L[:128]], dim=0)
        P_cone = router_probs_any(X_cone, rw_f, Tv)
        yt_chk = eval_chunks_mode(chunks_L, X_cone[:256], rw_f, "soft", Tv, mc, sc)
        yt_n = float(yt_chk.norm().clamp_min(1e-6).item())

        for lst, tg in ((ops_ml_25, top_ml), (ops_0t_25, top_0t), (ops_vb_25, top_vb)):
            op_l = _build_by_tag(tg, chunks_L, X_cone, P_cone, Wg_L, Wgi_L, mc, sc)
            yp_c = eval_64a_op(X_cone[:256], P_cone[:256], op_l)
            op_l["body_rms_ratio"] = round(float(yp_c.norm().item() / yt_n), 4)
            lst.append(_to_cpu(op_l))
        del chunks_L, Wg_L, Wgi_L, mf_L, Xb_all, Xd_L, X_cone, P_cone, yt_chk
    del m_s17
    torch.cuda.empty_cache()

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]
    candidates = [
        (f"M1_{top_ml}_Raw", ops_ml_25 + zero_15_cpu),
        (f"M2_{top_ml}_EnC075", apply_layer_enc_64a(ops_ml_25, 0.75, 1.80) + zero_15_cpu),
        (f"M3_{top_0t}_0Tok_EnC075", apply_layer_enc_64a(ops_0t_25, 0.75, 1.80) + zero_15_cpu),
        (f"M4_{top_vb}_Raw", ops_vb_25 + zero_15_cpu),
        (f"M5_{top_vb}_EnC075", apply_layer_enc_64a(ops_vb_25, 0.75, 1.80) + zero_15_cpu),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False

    for cname, ops_c in candidates:
        est_B = est_params_B_64a(ops_c, D=D, base_B=1.690)
        ev = eval_40L_64a(engine, [_to_gpu(o) for o in ops_c], T_50_65, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_5065, run_socratic=True, max_new_tokens=96)
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev.get("socratic", {}).items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        if est_B <= 2.94 and (ov["top1_acc"], ov["mean_prob"]) > best_key:
            best_key = (ov["top1_acc"], ov["mean_prob"])
            best_name = cname
            best_ops = ops_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": T_50_65, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_64A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_64A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_50_65, "ops_40L": best_ops}, str(OPS_64A_CACHE))

    out = {
        "phase": "zt_iter64a_all256_private_mini_lenses_and_angular_wind_xray",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_res": p1_res,
        "p1_ang": p1_ang,
        "tag_scores": tag_scores,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter64a_all256_private_mini_lenses_and_angular_wind_xray.json")
    print(f"\n[DONE] ZT-Iter 64A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
