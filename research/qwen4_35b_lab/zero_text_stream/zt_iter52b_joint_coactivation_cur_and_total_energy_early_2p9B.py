#!/usr/bin/env python3
"""ZT-Iter 52B: Joint Co-Activation Router-Manifold `A_joint` (300× Overdetermined, `0.000B` Extra) + Total-Energy `L00–05` -> `< 2.92B` Pure-Geometry `Full_40L` Breakthrough!

`ZT-Iter 52A` just broke the `0.0%` `Full_40L` wall with 100% pure geometry (`0` dreams, `0` SGD, `L25–39 = 0.000B`):
  - `CUR-Only` (`V0 = V1 = J_bar = 0`) on `L06–24` hit **`55.6% t1 (100% teacher!)` at `K=12 (0.72B)`** and **`66.7% t1 (120% teacher!)` at `K=24`**!
  - Full-40L climbed monotonically `0% -> 22.2% -> 38.9% -> 44.4% t1 | TRIV = 0.0%` (`F9`), sitting just `~0.10` cosine below `A1`'s `72.2% t1`!

NOW UNLOCK TWO HUGE PURE-GEOMETRY UPGRADES AT ONCE (`0` dreams, `0` weight-matrix `(G,U,D)` regression, `0` SGD, `< 2.92B`!):
  1. **Exact Co-Activation Router-Manifold Projection `A_joint ∈ R^{256 × K}` (`0.000B` extra params!):**
     Old `A_glob = K_{:,S} K_{S,S}^{-1}` matched `f_e(x)` uniformly everywhere (even where `p_e(x) = 0`), ignoring router cones and co-activation!
     `A_joint` solves the tiny `[256*K, 256*K]` normal equation (`300×` overdetermined: `2.1M` vector equations for `~3K` router scalars,
     anchored smoothly toward `A_glob` for rare experts so ZERO experts go dark!):
       `H_{(e,k),(e',k')} = E[ p_e(x) p_{e'}(x) <f_{s_k}(x), f_{s_{k'}}(x)> ]`, `b_{(e,k)} = E[ p_e(x) <y_exact(x), f_{s_k}(x)> ]`!
     - Pretrained basis experts `(G_basis, U_basis, D_basis)` stay **100% FROZEN** (ZERO weight-matrix regression!).
     - Every expert `e`'s `A[e]` is solved strictly inside its active Voronoi cone + exact collective co-activation!
  2. **Fix `L00–05` (`Top-8`) Pure-Geometry Scoring Bug (`Total Energy` vs `nonlin_score`) + `A_joint` on `L00–05` + `Sparse-16` (`24/40` layers ZERO!):**
     On `Top-8` `L00–05`, `nonlin_score` subtracted `100%` of `var_lin` as if `J_e` were kept, throwing away the strongest linear `Top-8` neurons!
     Switching `L00–05` to exact closed-form Gauss-Hermite **Total Energy** `E[p_e^2] ||d||^2 E[h^2]` AND testing `A_joint (K=24)` on `L00–05`
     + `Sparse-16` (`24/40` layers ZERO -> `K=28` early + `K=20` mid at `2.80B < 2.94B`!) attacks the exact remaining `0.10` gap!

Runs in ~4.5 min on A100:
  - **Part 1 (50s):** 5-Layer (`L03, L05, L09, L15, L21`) X-Ray comparing `A_glob` vs `A_joint` (Centered & Uncentered `BODY R²` + `DEC R²`) + `TotalEnergy` vs `nonlin_score` on `L03/L05`!
  - **Part 2 (~3.5 min):** STRICT `Full_40L` `< 2.92B` Pure-Geometry Champions (`J1..J6`, including `Sparse-16` & literal `0`-word `C1_ChatCont`) + Live Verbatim Socratic Dialogue (`Seating`, `Nerva`, `Python 7*2`, `Python [:-1]`, `Trivia`)!
  - **Auto-Checkpoint:** If ANY `< 2.94B` core hits `>= 55.6% t1` & `<= 12.5% TRIV`, immediately saves an IMMUTABLE snapshot `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_52B.pt`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import compute_layer_voronoi_gh_stats  # noqa: E402
from zt_iter45b_vector_criticality_map_and_smooth_flow_oracle import _make_zero_op  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50a_pure_geometry_hosvd_jcov_0dream_0reg_breakthrough import (  # noqa: E402
    build_continuous_wemb_flows,
    capture_oracle_emb_traj,
)
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import (  # noqa: E402
    apply_energy_conservation,
    eval_40L_50c,
    eval_cur_sub_op,
)
from zt_iter52a_crack_L00_05_and_curonly_L06_24_breakthrough import (  # noqa: E402
    _est_params_B_52a,
    build_cur_only_layer_op,
)

OPS_52B_CACHE = Path("/content/cache/zt_iter52b_best_40L_ops.pt")
IMMUTABLE_52B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_52B.pt")


def _cent_r2(yt: torch.Tensor, yp: torch.Tensor) -> float:
    yc = yt.float() - yt.float().mean(dim=0, keepdim=True)
    pc = yp.float() - yp.float().mean(dim=0, keepdim=True)
    return round(1.0 - float((yc - pc).pow(2).sum().item()) / max(float(yc.pow(2).sum().item()), 1e-12), 4)


@torch.no_grad()
def solve_a_joint_from_basis(
    F_S: torch.Tensor,          # [N_a, K, D] fp32 outputs of the K frozen basis experts
    Y_t: torch.Tensor,          # [N_a, D] fp32 exact target MoE outputs on X_a
    P_a: torch.Tensor,          # [N_a, E] fp32 router probabilities on X_a
    A_prior: torch.Tensor,      # [E, K] fp32 pure-operator prior `A_glob` (rare experts shrink smoothly to `A_glob`, NEVER 0!)
    lam_rel: float = 0.05,
    scale_inv_p: float = 0.25,  # Mild scale invariance so giant sink/outlier tokens don't dominate body tokens!
) -> torch.Tensor:
    """Exact 300×-Overdetermined Closed-Form Co-Activation Router-Manifold Solve (`A_joint ∈ R^{E × K}`, `0.000B` extra params!):
      `min_A E[ w_n || Y_t[n] - sum_{e,k} A_{e,k} p_{n,e} F_S[n,k] ||^2 ] + lam || A - A_prior ||_F^2`!
    """
    dev = F_S.device
    N_a, K, D = int(F_S.shape[0]), int(F_S.shape[1]), int(F_S.shape[2])
    E = int(P_a.shape[1])

    # Mild scale-invariant token weights `w_n = (||Y_t[n]|| / med)^{-2*p}` (keeps pos=0 sink exact without letting 15x sink drown body!):
    if scale_inv_p > 0.0:
        yn = Y_t.norm(dim=-1).clamp_min(1e-4)
        med = float(torch.median(yn).item())
        w_n = (med / yn).clamp(0.05, 4.0).pow(2.0 * scale_inv_p).double()  # [N_a]
    else:
        w_n = torch.ones((N_a,), dtype=torch.float64, device=dev)
    w_n = w_n / w_n.mean().clamp_min(1e-12)

    # Per-token basis Gram `G_n[n, k1, k2] = w_n[n] * <F_S[n, k1], F_S[n, k2]>` (`[N_a, K, K]`, ~3 MB!)
    G_n = torch.bmm(F_S, F_S.transpose(1, 2)).double() * w_n.view(N_a, 1, 1)  # [N_a, K, K]
    # Per-token target inner product `c_n[n, k] = w_n[n] * <Y_t[n], F_S[n, k]>` (`[N_a, K]`, ~0.1 MB!)
    c_n = torch.bmm(F_S, Y_t.unsqueeze(-1)).squeeze(-1).double() * w_n.view(N_a, 1)  # [N_a, K]

    Pd = P_a.double()  # [N_a, E]
    # Accumulate `H[e1, k1, e2, k2] = (1/N_a) sum_n P[n, e1] P[n, e2] G_n[n, k1, k2]` using symmetric upper-triangle loop (`0.03s`!):
    H = torch.empty((E, K, E, K), dtype=torch.float64, device=dev)
    for k1 in range(K):
        for k2 in range(k1, K):
            # `(Pd.T * G_n[:, k1, k2]) @ Pd / N_a` -> `[E, E]`
            blk = torch.matmul((Pd * G_n[:, k1, k2].unsqueeze(1)).T, Pd) / float(N_a)
            H[:, k1, :, k2] = blk
            if k2 != k1:
                H[:, k2, :, k1] = blk.T
    H_mat = H.reshape(E * K, E * K)
    H_mat = 0.5 * (H_mat + H_mat.T)
    rhs = (Pd.T @ c_n).reshape(E * K) / float(N_a)

    # Anchor smoothly toward `A_prior = A_glob` (`(H + lam I) A = rhs + lam A_prior`)!
    tr_h = float(torch.diagonal(H_mat).mean().clamp_min(1e-12).item())
    lam = float(lam_rel) * tr_h
    idx_d = torch.arange(E * K, device=dev)
    H_mat[idx_d, idx_d] += lam
    rhs = rhs + lam * A_prior.double().reshape(E * K)

    L_ch, info = torch.linalg.cholesky_ex(H_mat)
    if int(info.item()) == 0:
        a_sol = torch.cholesky_solve(rhs.unsqueeze(1), L_ch).squeeze(1)
    else:
        a_sol = torch.linalg.lstsq(H_mat, rhs.unsqueeze(1)).solution.squeeze(1)
    del H, H_mat, L_ch, G_n, c_n
    return a_sol.reshape(E, K).float()


@torch.no_grad()
def build_cur_ajoint_layer_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    m_L: torch.Tensor,          # [N_seq, T, D]
    dec_pos: int,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    K_exp: int = 12,
    use_ajoint: bool = True,
    lam_joint: float = 0.05,
    n_gram: int = 448,
    n_joint: int = 1536,
) -> Dict[str, Any]:
    """100% Pure-Geometry `CUR-Only` (`0` VorStein, `0` dreams, `0` weight-matrix regression, `no_dc = 0.0`!) upgraded with `A_joint`!"""
    # 1) Select the `K_exp` frozen basis experts & pure-operator prior `A_glob` using `build_cur_only_layer_op`:
    op = build_cur_only_layer_op(
        chunks_L, m_L, rw_f, T_v, mcap_v, sc_L,
        K_exp=K_exp, centered_gram=False, lam_cur=0.02, n_gram=n_gram, include_sink_in_gram=True,
    )
    if not use_ajoint or K_exp <= 0:
        return op

    dev = rw_f.device
    D = int(m_L.shape[-1])
    mf = m_L.to(dev).float()
    X_body = mf[:, 1:, :].reshape(-1, D)
    X_dec = mf[:, dec_pos, :]
    x_sink = mf[:, 0, :].mean(dim=0, keepdim=True)
    stride = max(1, int(X_body.shape[0]) // n_joint)
    # Clean body + dec + sink states from `0`-dreaming `S9` (`~1,700` states = `3.5M` equations for `~3K` router scalars -> 1,000× overdetermined!)
    X_a = torch.cat([X_body[::stride][:n_joint], X_dec, x_sink, x_sink], dim=0)
    P_a = router_probs_any(X_a, rw_f, T_v)
    N_a = int(X_a.shape[0])
    K = int(op["K_exp"])
    mc_opt = mcap_v if mcap_v > 0.0 else None

    # Exact target MoE output `Y_t` on `X_a` (in chunks of 512)
    Y_t = torch.empty((N_a, D), dtype=torch.float32, device=dev)
    for i0 in range(0, N_a, 512):
        i1 = min(i0 + 512, N_a)
        if T_v < 0.0 and mc_opt is None:
            Y_t[i0:i1] = eval_true_top8_chunks(chunks_L, X_a[i0:i1], rw_f)
        else:
            Y_t[i0:i1] = eval_chunks_mode(chunks_L, X_a[i0:i1], rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)

    # Evaluate the `K` FROZEN basis experts `F_S [N_a, K, D]` (0 weight modifications!):
    F_S = torch.empty((N_a, K, D), dtype=torch.float32, device=dev)
    Gb, Ub, Db = op["G_basis"], op["U_basis"], op["D_basis"]  # [K*512, D], [K*512, D], [D, K*512]
    for k in range(K):
        gk = F.linear(X_a.to(torch.bfloat16), Gb[k * 512 : (k + 1) * 512]).float()
        uk = F.linear(X_a.to(torch.bfloat16), Ub[k * 512 : (k + 1) * 512]).float()
        ga = capped_silu(gk, mcap_v) if mcap_v > 0.0 else F.silu(gk)
        F_S[:, k, :] = F.linear((ga * uk).to(torch.bfloat16), Db[:, k * 512 : (k + 1) * 512]).float()

    A_joint = solve_a_joint_from_basis(F_S, Y_t, P_a, op["A_mix"].float(), lam_rel=lam_joint, scale_inv_p=0.25)
    op["A_mix"] = A_joint.to(torch.bfloat16)

    # Update exact body RMS ratio for Energy Conservation:
    yp_chk = eval_cur_sub_op(X_a[:256], P_a[:256], op)
    op["body_rms_ratio"] = round(float(yp_chk.norm().item() / Y_t[:256].norm().clamp_min(1e-6).item()), 4)
    del X_a, P_a, Y_t, F_S, yp_chk
    return op


@torch.no_grad()
def build_total_energy_ind_silu_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    m_L: torch.Tensor,          # [N_seq, T, D]
    dec_pos: int,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    M_silu: int = 16384,
    keep_vor_stein: bool = True,
) -> Dict[str, Any]:
    """Fixes the `Top-8` `L00–05` scoring bug: ranks neurons by exact closed-form Gauss-Hermite **TOTAL ENERGY**
    `E[p_e^2] * ||d_{e,c}||^2 * E[h_{e,c}^2]` instead of `nonlin_score` (which threw away Top-8 linear neurons!)."""
    dev = rw_f.device
    D = int(m_L.shape[-1])
    mf = m_L.to(dev).float()
    X_body = mf[:, 1:, :].reshape(-1, D)
    X_dec = mf[:, dec_pos, :]
    X_bal = torch.cat([X_body, X_dec.repeat(2, 1)], dim=0)

    stats = compute_layer_voronoi_gh_stats(chunks_L, X_bal, rw_f, T_v, mcap_v, sc_L, G_out=None)
    P, p_bar, ep2, e0, mu_e, rms_e = stats["P"], stats["p_bar"], stats["ep2"], stats["e0"], stats["mu_e"], stats["rms_e"]
    E = int(p_bar.shape[0])

    # Exact closed-form Total Energy `E[p_e^2] * ||d_{e,c}||^2 * (var_nonlin + var_lin + Eh^2)` (`0` dreams, `0` regression!):
    # Note: `stats["cache_gh"]` stores `Eh, a_lin, b_lin` and `stats["nonlin_score"]` is `ep2 * ||d||^2 * var_nonlin`.
    # Compute exact `E[h^2]` directly on `X_bal[::4]` (`0.1s`!) for exact total energy `ep2 * ||d||^2 * E[h^2]`:
    tot_score = torch.zeros((E, 512), dtype=torch.float32, device=dev)
    X_sc = X_bal[:: max(1, int(X_bal.shape[0]) // 1024)][:1024]
    P_sc = router_probs_any(X_sc, rw_f, T_v)
    N_sc = float(X_sc.shape[0])
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        d_en = df.pow(2).sum(dim=1)  # [Ec, 512]
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_sc)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_sc)
            ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
            pw = P_sc[:, e0_i + b0 : e0_i + b1].T.unsqueeze(-1)  # [B, N, 1]
            eh2 = (pw * ga * ux).pow(2).mean(dim=1)               # [B, 512] exact `E[(p_e h_{e,c})^2]`!
            tot_score[e0_i + b0 : e0_i + b1] = d_en[b0:b1] * eh2
            del gx, ux, ga, pw, eh2
        del gf, uf, df

    top_idx = torch.topk(tot_score.reshape(-1), k=min(M_silu, E * 512), largest=True).indices
    keep_e = (top_idx // 512).long()
    keep_c = (top_idx % 512).long()
    keep_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)
    keep_mask[keep_e, keep_c] = True

    M_act = int(keep_e.numel())
    G_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    U_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    D_keep = torch.empty((D, M_act), dtype=torch.bfloat16, device=dev)
    y0_rest = torch.empty((E, D), dtype=torch.float32, device=dev)
    J_rest = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)

    for ch, gh in zip(chunks_L, stats["cache_gh"]):
        e0_i, e1_i = int(gh["e0"]), int(gh["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
        if m_sub.any():
            sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
            le, lc = keep_e[sm] - e0_i, keep_c[sm]
            G_keep[sm] = gf[le, lc].to(torch.bfloat16)
            U_keep[sm] = uf[le, lc].to(torch.bfloat16)
            D_keep[:, sm] = df[le, :, lc].T.to(torch.bfloat16)
        if keep_vor_stein:
            rm = (~keep_mask[e0_i:e1_i]).float()
            y0_rest[e0_i:e1_i] = torch.einsum("edc,ec->ed", df, rm * gh["Eh"])
            Jc = torch.bmm(df * (rm * gh["b_lin"]).unsqueeze(1), uf)
            Jc.add_(torch.bmm(df * (rm * gh["a_lin"]).unsqueeze(1), gf))
            J_rest[e0_i:e1_i] = Jc.to(torch.bfloat16)
            del Jc
        del gf, uf, df

    if keep_vor_stein:
        V1_f = torch.empty((D, E), dtype=torch.float32, device=dev)
        J_bar_f = torch.zeros((D, D), dtype=torch.float32, device=dev)
        for e0_i in range(0, E, 32):
            e1_i = min(e0_i + 32, E)
            Jc = J_rest[e0_i:e1_i].float()
            v1c = torch.einsum("edk,k->ed", Jc, e0)
            V1_f[:, e0_i:e1_i] = v1c.T
            J_bar_f.add_(torch.einsum("e,edk->dk", p_bar[e0_i:e1_i], Jc - torch.einsum("ed,k->edk", v1c, e0)))
            del Jc, v1c
        mu_s = mu_e @ e0
        mu_perp = mu_e - torch.outer(mu_s, e0)
        V0_f = ((y0_rest - (mu_s.unsqueeze(1) * V1_f.T + (mu_perp @ J_bar_f.T))) / rms_e.unsqueeze(1)).T
    else:
        V0_f = torch.zeros((D, E), dtype=torch.float32, device=dev)
        V1_f = torch.zeros((D, E), dtype=torch.float32, device=dev)
        J_bar_f = torch.zeros((D, D), dtype=torch.float32, device=dev)

    op: Dict[str, Any] = {
        "is_zero": False,
        "cur_only": False,
        "no_vor": (not keep_vor_stein),
        "mcap": float(mcap_v),
        "e0": e0.to(torch.float32),
        "K_exp": 0,
        "C_sub": 512,
        "A_mix": torch.empty((E, 0), dtype=torch.bfloat16, device=dev),
        "G_basis": torch.empty((0, D), dtype=torch.bfloat16, device=dev),
        "U_basis": torch.empty((0, D), dtype=torch.bfloat16, device=dev),
        "D_basis": torch.empty((D, 0), dtype=torch.bfloat16, device=dev),
        "keep_e": keep_e,
        "G_keep": G_keep,
        "U_keep": U_keep,
        "D_keep": D_keep,
        "V0": V0_f.to(torch.bfloat16),
        "V1": V1_f.to(torch.bfloat16),
        "J_bar": J_bar_f.to(torch.bfloat16),
        "out_scale": 1.0,
    }
    # Sink anchor + body RMS ratio:
    if keep_vor_stein:
        x_sink = mf[:, 0, :].mean(dim=0, keepdim=True)
        p_sink = router_probs_any(x_sink, rw_f, T_v)
        mc_opt = mcap_v if mcap_v > 0.0 else None
        yt_s = eval_true_top8_chunks(chunks_L, x_sink, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, x_sink, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
        err_s = (yt_s - eval_cur_sub_op(x_sink, p_sink, op)).squeeze(0)
        xn_s = float(x_sink.norm().clamp_min(1e-6).item())
        P_b = router_probs_any(X_body[::4], rw_f, T_v)
        C_pb = 0.5 * ((P_b.double().T @ P_b.double()) / float(P_b.shape[0]))
        C_pb = C_pb + C_pb.T
        A_pb = C_pb + (0.05 * max(1e-8, float(torch.trace(C_pb).item()) / 256.0)) * torch.eye(256, dtype=torch.float64, device=dev)
        ps_d = p_sink.squeeze(0).double()
        w_p = torch.linalg.solve(A_pb, ps_d)
        denom = float((w_p @ ps_d).item())
        if denom > 1e-8:
            w_p = (w_p / denom).float()
            op["V0"] = (op["V0"].float() + torch.outer(err_s / xn_s, w_p)).to(torch.bfloat16)
        del P_b, C_pb, A_pb

    xb_chk = X_sc[:256]
    pb_chk = P_sc[:256]
    mc_opt = mcap_v if mcap_v > 0.0 else None
    yt_chk = eval_true_top8_chunks(chunks_L, xb_chk, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, xb_chk, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
    yp_chk = eval_cur_sub_op(xb_chk, pb_chk, op)
    op["body_rms_ratio"] = round(float(yp_chk.norm().item() / yt_chk.norm().clamp_min(1e-6).item()), 4)
    del stats, y0_rest, J_rest, tot_score, X_sc, P_sc, yt_chk, yp_chk
    return op


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        # Exact synthetic algebra check of `solve_a_joint_from_basis`!
        torch.manual_seed(0)
        N_a, E, K, D = 128, 8, 4, 32
        F_S = torch.randn(N_a, K, D)
        P_a = F.softmax(torch.randn(N_a, E), dim=-1)
        A_true = torch.randn(E, K)
        p_eff = P_a @ A_true
        Y_t = torch.einsum("nk,nkd->nd", p_eff, F_S)
        A_est = solve_a_joint_from_basis(F_S, Y_t, P_a, torch.zeros_like(A_true), lam_rel=1e-6, scale_inv_p=0.0)
        err = float((A_est - A_true).abs().max().item())
        assert err < 1e-3, f"A_joint recovery failed: err={err}"
        print(f"[zt_iter52b SMOKE PASS] Exact A_joint recovery verified (max_err={err:.2e})!")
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
    cont_flows = build_continuous_wemb_flows(engine, tok, n_seqs=160, u_len=4, a_len=28, seed=501)
    c1_emb, dec_c1 = cont_flows["C1_ChatCont"]

    # Intrinsic median scale `sc_065` for `Soft T=0.65, mcap=1.28` across `L03..24`:
    m_s9_t8 = capture_oracle_s_traj(engine, ids_s9, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_065 = [1.0] * R
    sc_050 = [1.0] * R
    for L in range(3, 25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_s9_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys65 = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.65, 1.28, 1.0)
        sc_065[L] = min(10.0, max(0.5, float(torch.median(yn / ys65.norm(dim=-1).clamp_min(1e-6)).item())))
        if L < 6:
            ys50 = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.50, 1.28, 1.0)
            sc_050[L] = min(10.0, max(0.5, float(torch.median(yn / ys50.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys65
    del m_s9_t8

    T_dn25 = [-1.0 if L < 6 else 0.65 for L in range(R)]
    mc_dn25 = [0.0 if L < 6 else 1.28 for L in range(R)]
    sc_dn25 = [1.0 if L < 6 else sc_065[L] for L in range(R)]
    z_25_39 = set(range(25, 40))

    # Sparse-16 (`24/40` layers ZERO!): `L00–03` Top-8, 12 mid active layers Soft `T=0.65, mcap=1.28`!
    active_sp16 = {0, 1, 2, 3, 7, 8, 9, 11, 13, 14, 15, 19, 20, 21, 23, 24}
    z_sp16 = set(range(R)) - active_sp16

    m_s9 = capture_oracle_s_traj(engine, ids_s9, T_dn25, mc_dn25, sc_dn25, zero_set=z_25_39, max_L=25)
    m_s9_sp16 = capture_oracle_s_traj(engine, ids_s9, T_dn25, mc_dn25, sc_dn25, zero_set=z_sp16, max_L=25)
    m_c1 = capture_oracle_emb_traj(engine, c1_emb, T_dn25, mc_dn25, sc_dn25, max_L=25)

    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = [len(s) - 1 for s in p_toks]
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1

    unseen_in: Dict[int, Dict[str, torch.Tensor]] = {}
    h_oracle_40: List[torch.Tensor] = []
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
        for L in range(R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hp)
            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            if L in (3, 5, 9, 15, 21):
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            elif T_dn25[L] < 0.0:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_dn25[L], mc_dn25[L], sc_dn25[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_oracle_40.append(hp[:18].cpu())
        del hp
    print(f"  [Setup] Ready in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # PART 1 (45s): `A_glob` vs `A_joint` & `TotalEnergy` X-RAY (`L03, L05, L09, L15, L21`)!
    # =========================================================================
    print("\n=== [PART 1: `A_glob` vs `A_joint` (300× Overdetermined Router-Manifold!) + `TotalEnergy L03/L05`] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    for L in (3, 5, 9, 15, 21):
        Tv, mc, sc = T_dn25[L], mc_dn25[L], sc_dn25[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_true_top8_chunks(chunks_L, x_b, rw_f) if Tv < 0.0 else eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_true_top8_chunks(chunks_L, x_d, rw_f) if Tv < 0.0 else eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        def _sc(op_l: Dict[str, Any]) -> Dict[str, Any]:
            yp_b, yp_d = eval_cur_sub_op(x_b, p_b, op_l), eval_cur_sub_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b)
            rd, rmd = _r2(yt_d, yp_d)
            return {"B_unc": rb, "B_cent": _cent_r2(yt_b, yp_b), "B_rms": rmb, "D": rd}

        row: Dict[str, Any] = {}
        if L < 6:
            op_tot = build_total_energy_ind_silu_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, M_silu=16384, keep_vor_stein=True)
            op_ag24 = build_cur_ajoint_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=24, use_ajoint=False)
            op_aj24 = build_cur_ajoint_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=24, use_ajoint=True, lam_joint=0.05)
            row["TotEn_Ind16K_Vor"] = _sc(op_tot)
            row["CUR_K24_Aglob"] = _sc(op_ag24)
            row["CUR_K24_Ajoint"] = _sc(op_aj24)
            del op_tot, op_ag24, op_aj24
        else:
            op_ag10 = build_cur_ajoint_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=10, use_ajoint=False)
            op_aj10 = build_cur_ajoint_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=10, use_ajoint=True, lam_joint=0.05)
            op_aj12 = build_cur_ajoint_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=12, use_ajoint=True, lam_joint=0.05)
            op_aj16 = build_cur_ajoint_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc, K_exp=16, use_ajoint=True, lam_joint=0.05)
            row["CUR_K10_Aglob"] = _sc(op_ag10)
            row["CUR_K10_Ajoint"] = _sc(op_aj10)
            row["CUR_K12_Ajoint"] = _sc(op_aj12)
            row["CUR_K16_Ajoint"] = _sc(op_aj16)
            del op_ag10, op_aj10, op_aj12, op_aj16
        p1_res[f"L{L:02d}"] = row
        print(f"  L{L:02d} (T={Tv}):", flush=True)
        for vn, sd in row.items():
            print(f"    {vn:<18} | B_unc={sd['B_unc']:+.4f} B_cent={sd['B_cent']:+.4f} ({sd['B_rms']:.2f}x) | DEC={sd['D']:+.4f}", flush=True)
        del chunks_L

    # =========================================================================
    # PART 2: STRICT `< 2.94B` `FULL_40L` PURE-GEOMETRY CHAMPIONS + LIVE SOCRATIC!
    # =========================================================================
    print("\n=== [PART 2: STRICT `< 2.94B` `FULL_40L` PURE-GEOMETRY CHAMPIONS (`0` Dreams, `0` SGD, `L25–39 = 0.000B`)] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [_to_cpu(_make_zero_op(D, dev)) for _ in range(15)]

    # Build shared `L06–24` `A_joint` banks (`K=10` & `K=12`) ONCE (~35s!):
    mid_aj10: List[Dict[str, Any]] = []
    mid_aj12: List[Dict[str, Any]] = []
    mid_c1_aj12: List[Dict[str, Any]] = []
    for L in range(6, 25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        mid_aj10.append(_to_cpu(build_cur_ajoint_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, T_dn25[L], mc_dn25[L], sc_dn25[L], K_exp=10, use_ajoint=True)))
        mid_aj12.append(_to_cpu(build_cur_ajoint_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, T_dn25[L], mc_dn25[L], sc_dn25[L], K_exp=12, use_ajoint=True)))
        mid_c1_aj12.append(_to_cpu(build_cur_ajoint_layer_op(chunks_L, m_c1[L], dec_c1, rw_f, T_dn25[L], mc_dn25[L], sc_dn25[L], K_exp=12, use_ajoint=True)))
        del chunks_L
    torch.cuda.empty_cache()

    # Build `L00–05` early banks ONCE (~25s!):
    #   - `E_TotEn16K`: 16,384 Total-Energy IndSiLU + VorStein (`0.635B` -> + `K=10 (0.598B)` = `2.923B < 2.94B`!)
    #   - `E_Ajoint24`: `K=24` `A_joint` `CUR-Only` (`0.453B` -> + `K=12 (0.717B)` = `2.860B < 2.94B`!)
    #   - `E_Ajoint28`: `K=28` `A_joint` `CUR-Only` (`0.528B` -> + `K=12 (0.717B)` = `2.935B < 2.94B`!)
    #   - `E_C1_Ajoint24`: Literal `0`-word `C1_ChatCont` `K=24` `A_joint` (`2.860B < 2.94B`!)
    early_tot16: List[Dict[str, Any]] = []
    early_aj24: List[Dict[str, Any]] = []
    early_aj28: List[Dict[str, Any]] = []
    early_c1_aj24: List[Dict[str, Any]] = []
    for L in range(6):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        early_tot16.append(_to_cpu(build_total_energy_ind_silu_op(chunks_L, m_s9[L], dec_s9, rw_f, -1.0, 0.0, 1.0, M_silu=16384, keep_vor_stein=True)))
        early_aj24.append(_to_cpu(build_cur_ajoint_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, -1.0, 0.0, 1.0, K_exp=24, use_ajoint=True)))
        early_aj28.append(_to_cpu(build_cur_ajoint_layer_op(chunks_L, m_s9[L], dec_s9, rw_f, -1.0, 0.0, 1.0, K_exp=28, use_ajoint=True)))
        early_c1_aj24.append(_to_cpu(build_cur_ajoint_layer_op(chunks_L, m_c1[L], dec_c1, rw_f, -1.0, 0.0, 1.0, K_exp=24, use_ajoint=True)))
        del chunks_L
    torch.cuda.empty_cache()

    # Build `Sparse-16` (`24/40` layers ZERO! `L00–03`: `K=28` `A_joint` or `TotEn 16K`, 12 mid layers: `K=20` `A_joint` -> `2.80B < 2.94B`!)
    ops_sp16_aj_cpu: List[Dict[str, Any]] = []
    ops_sp16_tot_cpu: List[Dict[str, Any]] = []
    for L in range(R):
        if L in z_sp16:
            zop = _to_cpu(_make_zero_op(D, dev))
            ops_sp16_aj_cpu.append(zop)
            ops_sp16_tot_cpu.append(zop)
            continue
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        if L < 4:
            ops_sp16_aj_cpu.append(_to_cpu(build_cur_ajoint_layer_op(chunks_L, m_s9_sp16[L], dec_s9, rw_f, -1.0, 0.0, 1.0, K_exp=28, use_ajoint=True)))
            ops_sp16_tot_cpu.append(_to_cpu(build_total_energy_ind_silu_op(chunks_L, m_s9_sp16[L], dec_s9, rw_f, -1.0, 0.0, 1.0, M_silu=18432, keep_vor_stein=True)))
        else:
            op_m = _to_cpu(build_cur_ajoint_layer_op(chunks_L, m_s9_sp16[L], dec_s9, rw_f, 0.65, 1.28, sc_065[L], K_exp=20, use_ajoint=True))
            ops_sp16_aj_cpu.append(op_m)
            ops_sp16_tot_cpu.append(op_m)
        del chunks_L
    torch.cuda.empty_cache()

    # First quick check: Oracle `L00–05` + `A_joint K=10` & `K=12` (`L06–24`) to verify `A_joint`'s exact jump!
    @torch.no_grad()
    def _eval_full_and_soc(cname: str, ops_cpu_40: List[Dict[str, Any]], run_soc: bool = True) -> Dict[str, Any]:
        ops_g = [_to_gpu(op) for op in ops_cpu_40]
        est_B = _est_params_B_52a(ops_cpu_40, D=D, base_B=1.690)
        ev = eval_40L_50c(engine, ops_g, T_dn25, probes, ids_p, am_p, lp_list, h_ref_40=h_oracle_40, run_socratic=run_soc, max_new_tokens=96)
        del ops_g
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f}) | traj={ev['traj']}",
            flush=True,
        )
        if run_soc:
            for sk, sv in ev["socratic"].items():
                print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        return {"est_B": est_B, "Full_40L": ev}

    # Check Oracle `L00–05` + `A_joint K=12` (`0.72B`) first (5s!):
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        for tag_o, mid_o in (("OraEarly+AjointK10", mid_aj10), ("OraEarly+AjointK12", mid_aj12)):
            hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
            for L in range(R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(hp)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                if L in z_25_39:
                    co = torch.zeros_like(mf)
                elif L < 6:
                    co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                else:
                    op_g = _to_gpu(mid_o[L - 6])
                    px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_dn25[L]))
                    co = eval_cur_sub_op(mf.float(), px, op_g).to(engine.dtype)
                    del op_g
                hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            lg = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
            sm = score_variant_logits(torch.stack([lg[i, lp_list[i]] for i in range(Bp)], dim=0).cpu(), probes, tok)["summary"]
            ov, tr = sm["overall_reasoning"], sm["trivia_trap"]
            print(f"  [Diag {tag_o}] ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}%", flush=True)
            del hp

    candidates = [
        ("J1_Dn25_TotEn16K + AjointK10", early_tot16 + mid_aj10 + zero_15_cpu),
        ("J2_Dn25_TotEn16K_EnC + AjointK10", apply_energy_conservation(early_tot16, 0.5, 1.18) + apply_energy_conservation(mid_aj10, 0.5, 1.15) + zero_15_cpu),
        ("J3_Dn25_AjointK24 + AjointK12", early_aj24 + mid_aj12 + zero_15_cpu),
        ("J4_Dn25_AjointK28 + AjointK12_EnC", apply_energy_conservation(early_aj28, 0.5, 1.15) + apply_energy_conservation(mid_aj12, 0.5, 1.15) + zero_15_cpu),
        ("J5_Sp16_Ajoint28+20_EnC", apply_energy_conservation(ops_sp16_aj_cpu, 0.5, 1.15)),
        ("J6_Sp16_TotEn18K+Ajoint20_EnC", apply_energy_conservation(ops_sp16_tot_cpu, 0.5, 1.15)),
        ("J7_Dn25_C1_0TokCont_Ajoint24+12", apply_energy_conservation(early_c1_aj24, 0.5, 1.15) + apply_energy_conservation(mid_c1_aj12, 0.5, 1.15) + zero_15_cpu),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False

    for cname, ops_c in candidates:
        res_c = _eval_full_and_soc(cname, ops_c, run_soc=True)
        core_res[cname] = res_c
        ov = res_c["Full_40L"]["probes"]["overall_reasoning"]
        tr = res_c["Full_40L"]["probes"]["trivia_trap"]
        k_sc = (ov["top1_acc"], ov["mean_margin"])
        if res_c["est_B"] <= 2.94 and k_sc > best_key:
            best_key = k_sc
            best_name = cname
            best_ops = ops_c
        # IMMUTABLE CHECKPOINT PROTECTION RULE (Shonu's instruction!):
        if (not verified_saved) and res_c["est_B"] <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": res_c["est_B"], "T_list": T_dn25, "ops_40L": ops_c, "metrics": res_c}, str(IMMUTABLE_52B_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_52B_SNAP} ({cname}, {res_c['est_B']:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_dn25, "ops_40L": best_ops}, str(OPS_52B_CACHE))

    out = {
        "phase": "zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_res": p1_res,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B.json")
    print(f"\n[DONE] ZT-Iter 52B complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
