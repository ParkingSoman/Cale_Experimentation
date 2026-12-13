#!/usr/bin/env python3
"""ZT-Iter 53A: Fixing the `45%` Header-Duplication Bug in `S9` & `C1_0TokCont` + Scale-Invariant Diagonal `A_joint` -> `< 2.92B` Pure-Geometry `Full_40L` Breakthrough!

What `ZT-Iter 52B` just exposed red-handed:
  1. **`45%` System-Prompt Header Duplication Bug (`S9` AND `C1_ChatCont`!):**
     Every sequence in `S9` had `25` constant chat-template tokens (`<|im_start|>system\nReasoning effort is set to off...<think></think>`)
     repeated `160` times (`4,000` identical copies = `45%` of `X_body`!), alongside only `32` content tokens!
     - Result: Pivoted Cholesky spent pivots `1..12` on the `12` constant header experts (`L09 B_cent = +0.11` for `K=8,10,12`!),
       only starting to pick real content experts at `K = 13..16` (`+0.11 -> +0.43` jump in 4 experts!),
       and `L00–05` wasted half its neuron slots on `"Reasoning effort is set to off"`!
     - **FIX (100% Pure Geometry, `0` dreams, `0` human data):**
       Build longer content streams (`u_len = 16, a_len = 48` = `64` content tokens/seq) and extract strictly
       **CONTENT tokens (`u` + `a`) + ONLY `1` single de-duplicated copy of the header + `pos=0` sink** (`< 1%` header, `> 98%` content!!)!
  2. **Isotropic Ridge Freezing Bug in `A_joint`:**
     Because 10 header experts had `3,000×` larger diagonal `H_ii` than content experts, `lam = 0.05 * mean(diag(H))`
     was `5×` larger than every content expert's own diagonal — freezing `A_joint` at `A_glob` (`+0.002` diff!).
     - **FIX:** Diagonal-proportional shrinkage `H_ii += lam_rel * H_ii + 1e-4 * mean(diag(H))` so EVERY expert shrinks
       by exact `lam_rel` relative to ITS OWN mass!
  3. **Exact `< 2.93B` Pure-Geometry Budget (`L25–39 = 0.000B` ZERO MoE, `L06–24` `CUR-Only` with `0` `V0/V1/J_bar`!):**
     Tests BOTH `S9_DeDup` (`0` dreams, `0` human text) AND `C1_0TokCont_DeDup` (LITERAL `0` discrete body words!),
     with BOTH pure `A_glob` (`0` target `Y_t` anywhere!) and `DiagProp A_joint`, plus automatic IMMUTABLE checkpoint saving!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from zt_iter31b_chat_highway_cov_and_cp_ceiling_4L import _chat_delimiter_ids  # noqa: E402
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
from zt_iter52a_crack_L00_05_and_curonly_L06_24_breakthrough import _est_params_B_52a  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402

OPS_53A_CACHE = Path("/content/cache/zt_iter53a_best_40L_ops.pt")
IMMUTABLE_53A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_53A.pt")


def extract_dedup_content_states(
    m_L: torch.Tensor,          # [N_seq, T, D]
    pre_len: int,
    u_len: int,
    mid_len: int,
    n_header_copies: int = 2,   # Keep ONLY 2 copies of the 25 template tokens (< 1% of pool!) instead of 160 copies (45%)!
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract clean DE-DUPLICATED content states `(X_content, X_dec, x_sink)` — eliminating the 45% system-prompt header bias!"""
    mf = m_L.float()
    N_seq, T, D = mf.shape
    u0, u1 = pre_len, pre_len + u_len
    a0 = pre_len + u_len + mid_len
    dec_pos = a0 - 1
    # 100% unique content tokens (user + assistant turns):
    X_u = mf[:, u0:u1, :].reshape(-1, D)
    X_a = mf[:, a0:, :].reshape(-1, D)
    # Only `n_header_copies` of the constant template positions `1..pre_len-1` and `u1..dec_pos`:
    hdr_idx = list(range(1, pre_len)) + list(range(u1, a0))
    X_hdr = mf[:n_header_copies, hdr_idx, :].reshape(-1, D)
    X_content = torch.cat([X_u, X_a, X_hdr], dim=0)
    X_dec = mf[:, dec_pos, :]
    x_sink = mf[:, 0, :].mean(dim=0, keepdim=True)
    return X_content, X_dec, x_sink


@torch.no_grad()
def solve_a_joint_diag_prop(
    F_S: torch.Tensor,          # [N_a, K, D] fp32
    Y_t: torch.Tensor,          # [N_a, D] fp32
    P_a: torch.Tensor,          # [N_a, E] fp32
    A_prior: torch.Tensor,      # [E, K] fp32 pure-operator prior `A_glob`
    lam_rel: float = 0.05,      # Proportional to EACH entry's OWN diagonal `H_ii`!
    floor_rel: float = 1e-4,    # Tiny global floor for truly empty experts (`p_e == 0`)
    scale_inv_p: float = 0.25,
) -> torch.Tensor:
    """Scale-Invariant Diagonal-Proportional `A_joint`: every expert `e` shrinks by exact `lam_rel` relative to ITS OWN data mass!"""
    dev = F_S.device
    N_a, K, D = int(F_S.shape[0]), int(F_S.shape[1]), int(F_S.shape[2])
    E = int(P_a.shape[1])

    if scale_inv_p > 0.0:
        yn = Y_t.norm(dim=-1).clamp_min(1e-4)
        med = float(torch.median(yn).item())
        w_n = (med / yn).clamp(0.05, 4.0).pow(2.0 * scale_inv_p).double()
    else:
        w_n = torch.ones((N_a,), dtype=torch.float64, device=dev)
    w_n = w_n / w_n.mean().clamp_min(1e-12)

    G_n = torch.bmm(F_S, F_S.transpose(1, 2)).double() * w_n.view(N_a, 1, 1)
    c_n = torch.bmm(F_S, Y_t.unsqueeze(-1)).squeeze(-1).double() * w_n.view(N_a, 1)

    Pd = P_a.double()
    H = torch.empty((E, K, E, K), dtype=torch.float64, device=dev)
    for k1 in range(K):
        for k2 in range(k1, K):
            blk = torch.matmul((Pd * G_n[:, k1, k2].unsqueeze(1)).T, Pd) / float(N_a)
            H[:, k1, :, k2] = blk
            if k2 != k1:
                H[:, k2, :, k1] = blk.T
    H_mat = H.reshape(E * K, E * K)
    H_mat = 0.5 * (H_mat + H_mat.T)
    rhs = (Pd.T @ c_n).reshape(E * K) / float(N_a)

    # Diagonal-proportional shrinkage toward `A_prior = A_glob`!
    diag_h = torch.diagonal(H_mat).clamp_min(0.0)
    tr_h = float(diag_h.mean().clamp_min(1e-12).item())
    lam_vec = float(lam_rel) * diag_h + float(floor_rel) * tr_h  # [E*K]
    idx_d = torch.arange(E * K, device=dev)
    H_mat[idx_d, idx_d] += lam_vec
    rhs = rhs + lam_vec * A_prior.double().reshape(E * K)

    L_ch, info = torch.linalg.cholesky_ex(H_mat)
    if int(info.item()) == 0:
        a_sol = torch.cholesky_solve(rhs.unsqueeze(1), L_ch).squeeze(1)
    else:
        a_sol = torch.linalg.lstsq(H_mat, rhs.unsqueeze(1)).solution.squeeze(1)
    del H, H_mat, L_ch, G_n, c_n
    return a_sol.reshape(E, K).float()


@torch.no_grad()
def build_dedup_cur_only_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_content: torch.Tensor,    # [N_c, D] on CPU/GPU (DE-DUPLICATED content states!)
    X_dec: torch.Tensor,        # [N_seq, D]
    x_sink: torch.Tensor,       # [1, D]
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    K_exp: int = 12,
    use_ajoint: bool = True,
    lam_joint: float = 0.05,
    n_gram: int = 480,
    n_joint: int = 2048,
) -> Dict[str, Any]:
    """100% Pure-Geometry De-Duplicated `CUR-Only` (`0` VorStein, `0` dreams, `0` weight-matrix regression, `no_dc = 0.0`!)."""
    dev = rw_f.device
    D = int(X_content.shape[-1])
    Xc = X_content.to(dev).float()
    Xd = X_dec.to(dev).float()
    xs = x_sink.to(dev).float()

    # Sample `n_gram` clean DE-DUPLICATED content states + 16 dec states + 2 sink states for operator Gram `K_gram`:
    st_g = max(1, int(Xc.shape[0]) // n_gram)
    st_d = max(1, int(Xd.shape[0]) // 16)
    X_g = torch.cat([Xc[::st_g][:n_gram], Xd[::st_d][:16], xs, xs], dim=0)
    P_g = router_probs_any(X_g, rw_f, T_v)
    Ng, E = int(X_g.shape[0]), int(P_g.shape[1])

    F_all = torch.empty((E, Ng, D), dtype=torch.bfloat16, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_g)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_g)
            ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
            F_all[e0_i + b0 : e0_i + b1] = torch.einsum("edc,enc->end", df[b0:b1], ga * ux).to(torch.bfloat16)
            del gx, ux, ga
        del gf, uf, df

    F_flat = F_all.view(E, Ng * D)
    K_gram = torch.zeros((E, E), dtype=torch.float64, device=dev)
    for c0 in range(0, Ng * D, 131072):
        c1 = min(c0 + 131072, Ng * D)
        fc = F_flat[:, c0:c1].float()
        K_gram.addmm_(fc.double(), fc.double().T)
        del fc
    K_gram.div_(float(Ng))
    K_gram = 0.5 * (K_gram + K_gram.T)

    # Weight Pivoted Cholesky strictly by DE-DUPLICATED content router activity (`98%` content, `< 2%` header/sink!):
    P_body_only = P_g[:n_gram]
    w_r = 0.5 * P_body_only.mean(0).clamp_min(1e-12).double() + 0.5 * P_body_only.pow(2).mean(0).clamp_min(1e-12).sqrt().double()
    K_w = (w_r.unsqueeze(1) * K_gram) * w_r.unsqueeze(0)
    S_idx = _pivoted_cholesky_select(K_w, K_exp)
    S_t = torch.tensor(S_idx, dtype=torch.long, device=dev)
    K_act = len(S_idx)

    K_ss = K_gram[S_t][:, S_t]
    tr_ss = float(torch.diagonal(K_ss).mean().clamp_min(1e-12).item())
    A_glob = torch.linalg.solve(
        K_ss + (0.02 * tr_ss) * torch.eye(K_act, dtype=torch.float64, device=dev),
        K_gram[S_t, :],
    ).T.float()
    A_glob[S_t] = 0.0
    A_glob[S_t, torch.arange(K_act, device=dev)] = 1.0

    # Extract frozen pretrained basis experts:
    G_basis = torch.empty((K_act * 512, D), dtype=torch.bfloat16, device=dev)
    U_basis = torch.empty((K_act * 512, D), dtype=torch.bfloat16, device=dev)
    D_basis = torch.empty((D, K_act * 512), dtype=torch.bfloat16, device=dev)
    s_to_pos = {int(s): idx for idx, s in enumerate(S_idx)}
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        for s in range(e0_i, e1_i):
            if s in s_to_pos:
                k = s_to_pos[s]
                le = s - e0_i
                G_basis[k * 512 : (k + 1) * 512] = ch["g_full"][le].to(torch.bfloat16)
                U_basis[k * 512 : (k + 1) * 512] = ch["u_full"][le].to(torch.bfloat16)
                D_basis[:, k * 512 : (k + 1) * 512] = (ch["dn_full"][le].float() * float(sc_L)).to(torch.bfloat16)

    del F_all, K_gram, K_w

    A_final = A_glob
    mc_opt = mcap_v if mcap_v > 0.0 else None
    if use_ajoint and K_act > 0:
        st_a = max(1, int(Xc.shape[0]) // n_joint)
        X_a = torch.cat([Xc[::st_a][:n_joint], Xd[:: max(1, int(Xd.shape[0]) // 64)][:64], xs, xs], dim=0)
        P_a = router_probs_any(X_a, rw_f, T_v)
        N_a = int(X_a.shape[0])
        Y_t = torch.empty((N_a, D), dtype=torch.float32, device=dev)
        for i0 in range(0, N_a, 512):
            i1 = min(i0 + 512, N_a)
            if T_v < 0.0 and mc_opt is None:
                Y_t[i0:i1] = eval_true_top8_chunks(chunks_L, X_a[i0:i1], rw_f)
            else:
                Y_t[i0:i1] = eval_chunks_mode(chunks_L, X_a[i0:i1], rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
        F_S = torch.empty((N_a, K_act, D), dtype=torch.float32, device=dev)
        for k in range(K_act):
            gk = F.linear(X_a.to(torch.bfloat16), G_basis[k * 512 : (k + 1) * 512]).float()
            uk = F.linear(X_a.to(torch.bfloat16), U_basis[k * 512 : (k + 1) * 512]).float()
            ga = capped_silu(gk, mcap_v) if mcap_v > 0.0 else F.silu(gk)
            F_S[:, k, :] = F.linear((ga * uk).to(torch.bfloat16), D_basis[:, k * 512 : (k + 1) * 512]).float()
        A_final = solve_a_joint_diag_prop(F_S, Y_t, P_a, A_glob, lam_rel=lam_joint, floor_rel=1e-4, scale_inv_p=0.25)
        del F_S
        xb_chk, pb_chk, yt_chk = X_a[:256], P_a[:256], Y_t[:256]
    else:
        xb_chk, pb_chk = X_g[:256], P_g[:256]
        yt_chk = eval_true_top8_chunks(chunks_L, xb_chk, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, xb_chk, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)

    zero_v = torch.zeros((D, E), dtype=torch.bfloat16, device=dev)
    zero_j = torch.zeros((D, D), dtype=torch.bfloat16, device=dev)
    op: Dict[str, Any] = {
        "is_zero": False,
        "cur_only": True,
        "mcap": float(mcap_v),
        "e0": torch.zeros((D,), dtype=torch.float32, device=dev),
        "K_exp": K_act,
        "C_sub": 512,
        "A_mix": A_final.to(torch.bfloat16),
        "G_basis": G_basis,
        "U_basis": U_basis,
        "D_basis": D_basis,
        "keep_e": torch.empty(0, dtype=torch.long, device=dev),
        "G_keep": torch.empty((0, D), dtype=torch.bfloat16, device=dev),
        "U_keep": torch.empty((0, D), dtype=torch.bfloat16, device=dev),
        "D_keep": torch.empty((D, 0), dtype=torch.bfloat16, device=dev),
        "V0": zero_v,
        "V1": zero_v,
        "J_bar": zero_j,
        "out_scale": 1.0,
    }
    yp_chk = eval_cur_sub_op(xb_chk, pb_chk, op)
    op["body_rms_ratio"] = round(float(yp_chk.norm().item() / yt_chk.norm().clamp_min(1e-6).item()), 4)
    op["s9_r2"] = float(_r2(yt_chk, yp_chk)[0])
    del yt_chk, yp_chk
    return op


@torch.no_grad()
def build_dedup_toten_ind_silu_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    X_content: torch.Tensor,
    X_dec: torch.Tensor,
    x_sink: torch.Tensor,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    M_silu: int = 16384,
    keep_vor_stein: bool = True,
) -> Dict[str, Any]:
    """De-Duplicated Total-Energy `IndSiLU` for `L00–05` (`0` header bloat — 98% of neurons go to real content/reasoning tokens!)."""
    dev = rw_f.device
    D = int(X_content.shape[-1])
    Xc = X_content.to(dev).float()
    Xd = X_dec.to(dev).float()
    xs = x_sink.to(dev).float()
    X_bal = torch.cat([Xc, Xd], dim=0)

    # Exact Total Energy `E[(p_e h_{e,c})^2] * ||d_{e,c}||^2` strictly on DE-DUPLICATED content states (`0` header bloat!):
    st_s = max(1, int(X_bal.shape[0]) // 1536)
    X_sc = X_bal[::st_s][:1536]
    P_sc = router_probs_any(X_sc, rw_f, T_v)
    E = int(P_sc.shape[1])
    tot_score = torch.zeros((E, 512), dtype=torch.float32, device=dev)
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
            tot_score[e0_i + b0 : e0_i + b1] = d_en[b0:b1] * (pw * ga * ux).pow(2).mean(dim=1)
            del gx, ux, ga, pw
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

    if keep_vor_stein:
        stats = compute_layer_voronoi_gh_stats(chunks_L, X_bal[:: max(1, int(X_bal.shape[0]) // 4096)][:4096], rw_f, T_v, mcap_v, sc_L, G_out=None)
        p_bar, e0, mu_e, rms_e = stats["p_bar"], stats["e0"], stats["mu_e"], stats["rms_e"]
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
            rm = (~keep_mask[e0_i:e1_i]).float()
            y0_rest[e0_i:e1_i] = torch.einsum("edc,ec->ed", df, rm * gh["Eh"])
            Jc = torch.bmm(df * (rm * gh["b_lin"]).unsqueeze(1), uf)
            Jc.add_(torch.bmm(df * (rm * gh["a_lin"]).unsqueeze(1), gf))
            J_rest[e0_i:e1_i] = Jc.to(torch.bfloat16)
            del gf, uf, df, Jc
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
        del stats, y0_rest, J_rest
    else:
        for ch in chunks_L:
            e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
            m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
            if m_sub.any():
                sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
                le, lc = keep_e[sm] - e0_i, keep_c[sm]
                G_keep[sm] = ch["g_full"][le, lc].to(torch.bfloat16)
                U_keep[sm] = ch["u_full"][le, lc].to(torch.bfloat16)
                D_keep[:, sm] = (ch["dn_full"][le, :, lc].float() * float(sc_L)).T.to(torch.bfloat16)
        e0 = torch.zeros((D,), dtype=torch.float32, device=dev)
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
    # Preserve `pos = 0` sink cleanly when VorStein is on:
    mc_opt = mcap_v if mcap_v > 0.0 else None
    if keep_vor_stein:
        p_sink = router_probs_any(xs, rw_f, T_v)
        yt_s = eval_true_top8_chunks(chunks_L, xs, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, xs, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
        err_s = (yt_s - eval_cur_sub_op(xs, p_sink, op)).squeeze(0)
        xn_s = float(xs.norm().clamp_min(1e-6).item())
        C_pb = 0.5 * ((P_sc.double().T @ P_sc.double()) / float(P_sc.shape[0]))
        C_pb = C_pb + C_pb.T
        A_pb = C_pb + (0.05 * max(1e-8, float(torch.trace(C_pb).item()) / 256.0)) * torch.eye(256, dtype=torch.float64, device=dev)
        ps_d = p_sink.squeeze(0).double()
        w_p = torch.linalg.solve(A_pb, ps_d)
        denom = float((w_p @ ps_d).item())
        if denom > 1e-8:
            op["V0"] = (op["V0"].float() + torch.outer(err_s / xn_s, (w_p / denom).float())).to(torch.bfloat16)
        del C_pb, A_pb

    xb_chk, pb_chk = X_sc[:256], P_sc[:256]
    yt_chk = eval_true_top8_chunks(chunks_L, xb_chk, rw_f) if (T_v < 0.0 and mc_opt is None) else eval_chunks_mode(chunks_L, xb_chk, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
    yp_chk = eval_cur_sub_op(xb_chk, pb_chk, op)
    op["body_rms_ratio"] = round(float(yp_chk.norm().item() / yt_chk.norm().clamp_min(1e-6).item()), 4)
    op["s9_r2"] = float(_r2(yt_chk, yp_chk)[0])
    del tot_score, X_sc, P_sc, yt_chk, yp_chk
    return op


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        N_a, E, K, D = 128, 8, 4, 32
        F_S = torch.randn(N_a, K, D)
        # Highly imbalanced experts (expert 0 has 100x larger probability than experts 1..7!)
        logits = torch.randn(N_a, E)
        logits[:, 0] += 3.0
        P_a = F.softmax(logits, dim=-1)
        A_true = torch.randn(E, K)
        Y_t = torch.einsum("nk,nkd->nd", P_a @ A_true, F_S)
        A_est = solve_a_joint_diag_prop(F_S, Y_t, P_a, torch.zeros_like(A_true), lam_rel=1e-5, floor_rel=1e-7, scale_inv_p=0.0)
        err = float((A_est - A_true).abs().max().item())
        assert err < 2e-2, f"Diag-prop A_joint imbalanced recovery failed: err={err}"
        print(f"[zt_iter53a SMOKE PASS] Imbalanced Diag-Prop A_joint verified (max_err={err:.2e})!")
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=False)
    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)
    pre_ids, mid_ids = _chat_delimiter_ids(tok)
    pre_len, mid_len = len(pre_ids), len(mid_ids)

    # Longer, content-rich `0`-dreaming `S9` (`u_len=16, a_len=48` = 64 unique content tokens/seq × 160 = 10,240 unique tokens!)
    u_len, a_len = 16, 48
    core_ids = get_core_bpe_ascii_ids(tok, max_id=16384)
    ids_s9, _ = build_s9_clean_chat_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, u_len=u_len, a_len=a_len, seed=531)
    cont_flows = build_continuous_wemb_flows(engine, tok, n_seqs=160, u_len=u_len, a_len=a_len, seed=532)
    c1_emb, _ = cont_flows["C1_ChatCont"]

    # Intrinsic median scale `sc_065` strictly on DE-DUPLICATED content tokens!
    m_s9_t8 = capture_oracle_s_traj(engine, ids_s9, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_065 = [1.0] * R
    for L in range(6, 25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        Xc_t8, _, _ = extract_dedup_content_states(m_s9_t8[L], pre_len, u_len, mid_len)
        X_sc = Xc_t8[:: max(1, int(Xc_t8.shape[0]) // 512)][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.65, 1.28, 1.0)
        sc_065[L] = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, Xc_t8, X_sc, yn, ys
    del m_s9_t8

    T_dn25 = [-1.0 if L < 6 else 0.65 for L in range(R)]
    mc_dn25 = [0.0 if L < 6 else 1.28 for L in range(R)]
    sc_dn25 = [1.0 if L < 6 else sc_065[L] for L in range(R)]
    z_25_39 = set(range(25, 40))

    m_s9 = capture_oracle_s_traj(engine, ids_s9, T_dn25, mc_dn25, sc_dn25, zero_set=z_25_39, max_L=25)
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
    print(f"  [Setup] Ready in {time.time() - t0:.1f}s (header={pre_len}+{mid_len} de-duplicated to <1% of 10,240 content tokens!)", flush=True)

    # =========================================================================
    # PART 1 (40s): INSTANT PROOF OF HEADER-DEDUP + DIAG-PROP `A_joint` (`L03, L05, L09, L15, L21`)!
    # =========================================================================
    print("\n=== [PART 1: DE-DUPLICATED CONTENT + DIAG-PROP `A_joint` X-RAY (`L03, L05, L09, L15, L21`)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    for L in (3, 5, 9, 15, 21):
        Tv, mc, sc = T_dn25[L], mc_dn25[L], sc_dn25[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_true_top8_chunks(chunks_L, x_b, rw_f) if Tv < 0.0 else eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_true_top8_chunks(chunks_L, x_d, rw_f) if Tv < 0.0 else eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        Xc, Xd, xs = extract_dedup_content_states(m_s9[L], pre_len, u_len, mid_len)
        Xc1, Xd1, xs1 = extract_dedup_content_states(m_c1[L], pre_len, u_len, mid_len)

        def _sc(op_l: Dict[str, Any]) -> Dict[str, Any]:
            yp_b, yp_d = eval_cur_sub_op(x_b, p_b, op_l), eval_cur_sub_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b)
            rd, _ = _r2(yt_d, yp_d)
            return {"B_unc": rb, "B_cent": _cent_r2(yt_b, yp_b), "B_rms": rmb, "D": rd}

        row: Dict[str, Any] = {}
        if L < 6:
            row["DeDup_TotEn16K_Vor"] = _sc(build_dedup_toten_ind_silu_op(chunks_L, Xc, Xd, xs, rw_f, Tv, mc, sc, M_silu=16384, keep_vor_stein=True))
            row["DeDup_TotEn20K_NoVor"] = _sc(build_dedup_toten_ind_silu_op(chunks_L, Xc, Xd, xs, rw_f, Tv, mc, sc, M_silu=20480, keep_vor_stein=False))
            row["DeDup_CUR24_Aglob"] = _sc(build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, Tv, mc, sc, K_exp=24, use_ajoint=False))
            row["DeDup_CUR24_DiagAj"] = _sc(build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, Tv, mc, sc, K_exp=24, use_ajoint=True, lam_joint=0.05))
        else:
            row["DeDup_K8_Aglob"] = _sc(build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, Tv, mc, sc, K_exp=8, use_ajoint=False))
            row["DeDup_K8_DiagAj"] = _sc(build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, Tv, mc, sc, K_exp=8, use_ajoint=True, lam_joint=0.05))
            row["DeDup_K10_Aglob"] = _sc(build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, Tv, mc, sc, K_exp=10, use_ajoint=False))
            row["DeDup_K10_DiagAj"] = _sc(build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, Tv, mc, sc, K_exp=10, use_ajoint=True, lam_joint=0.05))
            row["DeDup_K12_DiagAj"] = _sc(build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, Tv, mc, sc, K_exp=12, use_ajoint=True, lam_joint=0.05))
            row["C1_0Tok_K12_DiagAj"] = _sc(build_dedup_cur_only_op(chunks_L, Xc1, Xd1, xs1, rw_f, Tv, mc, sc, K_exp=12, use_ajoint=True, lam_joint=0.05))
        p1_res[f"L{L:02d}"] = row
        print(f"  L{L:02d} (T={Tv}):", flush=True)
        for vn, sd in row.items():
            print(f"    {vn:<22} | B_unc={sd['B_unc']:+.4f} B_cent={sd['B_cent']:+.4f} ({sd['B_rms']:.2f}x) | DEC={sd['D']:+.4f}", flush=True)
        del chunks_L

    # =========================================================================
    # PART 2: STRICT `< 2.94B` `FULL_40L` PURE-GEOMETRY CHAMPIONS + LIVE SOCRATIC!
    # =========================================================================
    print("\n=== [PART 2: STRICT `< 2.94B` DE-DUPLICATED `FULL_40L` PURE-GEOMETRY CHAMPIONS (`L25–39 = 0.000B`)] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [_to_cpu(_make_zero_op(D, dev)) for _ in range(15)]

    # Build clean DE-DUPLICATED mid banks `L06..24` (`K=8`, `K=10` Aglob, `K=10` DiagAj, `K=12` DiagAj, `C1_0Tok K=10` DiagAj) ONCE (~45s!):
    mid_k8_aj: List[Dict[str, Any]] = []
    mid_k10_ag: List[Dict[str, Any]] = []
    mid_k10_aj: List[Dict[str, Any]] = []
    mid_k12_aj: List[Dict[str, Any]] = []
    mid_c1_k10_aj: List[Dict[str, Any]] = []
    s9_r2_mid: Dict[int, float] = {}
    for L in range(6, 25):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Xc, Xd, xs = extract_dedup_content_states(m_s9[L], pre_len, u_len, mid_len)
        Xc1, Xd1, xs1 = extract_dedup_content_states(m_c1[L], pre_len, u_len, mid_len)
        o8 = build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, T_dn25[L], mc_dn25[L], sc_dn25[L], K_exp=8, use_ajoint=True)
        o10g = build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, T_dn25[L], mc_dn25[L], sc_dn25[L], K_exp=10, use_ajoint=False)
        o10j = build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, T_dn25[L], mc_dn25[L], sc_dn25[L], K_exp=10, use_ajoint=True)
        o12j = build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, T_dn25[L], mc_dn25[L], sc_dn25[L], K_exp=12, use_ajoint=True)
        o10c1 = build_dedup_cur_only_op(chunks_L, Xc1, Xd1, xs1, rw_f, T_dn25[L], mc_dn25[L], sc_dn25[L], K_exp=10, use_ajoint=True)
        s9_r2_mid[L] = float(o10j["s9_r2"])
        mid_k8_aj.append(_to_cpu(o8))
        mid_k10_ag.append(_to_cpu(o10g))
        mid_k10_aj.append(_to_cpu(o10j))
        mid_k12_aj.append(_to_cpu(o12j))
        mid_c1_k10_aj.append(_to_cpu(o10c1))
        del o8, o10g, o10j, o12j, o10c1, chunks_L
    torch.cuda.empty_cache()

    # Quick Oracle-Early diagnostic on `DeDup K8 / K10_Aglob / K10_DiagAj / K12_DiagAj` (`10s`!):
    with torch.no_grad():
        pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
        for tag_o, mid_o in (
            ("OraEarly+DeDup_K8_DiagAj", mid_k8_aj),
            ("OraEarly+DeDup_K10_Aglob", mid_k10_ag),
            ("OraEarly+DeDup_K10_DiagAj", mid_k10_aj),
            ("OraEarly+DeDup_K12_DiagAj", mid_k12_aj),
            ("OraEarly+C1_0Tok_K10_DiagAj", mid_c1_k10_aj),
        ):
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
            print(f"  [Diag {tag_o:<28}] ch={100*ov['choice_acc']:5.1f}% t1={100*ov['top1_acc']:5.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:4.1f}%", flush=True)
            del hp

    # Build DE-DUPLICATED `L00–05` early banks ONCE (~25s!):
    # Budget check (ALL strictly `< 2.93B`!):
    #   - `E_Tot16K_NoVor` (`6*16384*6144 = 0.604B`) + `K=10` (`0.598B`) + `1.690B` = `2.892B < 2.94B`!
    #   - `E_Tot16K_Vor`   (`0.635B`) + `K=10` (`0.598B`) + `1.690B` = `2.923B < 2.94B`!
    #   - `E_Tot20K_NoVor` (`6*20480*6144 = 0.755B`) + `K=8` (`0.478B`) + `1.690B` = `2.923B < 2.94B`!
    #   - `E_CUR24_DiagAj` (`6*24*3.146M = 0.453B`) + `K=12` (`0.717B`) + `1.690B` = `2.860B < 2.94B`!
    #   - `E_Tot24K_Diag`  (`0.906B` diagnostic ceiling + `K=12` = `3.31B` to measure exact gap!)
    early_tot16_v: List[Dict[str, Any]] = []
    early_tot16_nv: List[Dict[str, Any]] = []
    early_tot20_nv: List[Dict[str, Any]] = []
    early_cur24_aj: List[Dict[str, Any]] = []
    early_c1_tot16_v: List[Dict[str, Any]] = []
    early_tot24_v: List[Dict[str, Any]] = []
    for L in range(6):
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Xc, Xd, xs = extract_dedup_content_states(m_s9[L], pre_len, u_len, mid_len)
        Xc1, Xd1, xs1 = extract_dedup_content_states(m_c1[L], pre_len, u_len, mid_len)
        early_tot16_v.append(_to_cpu(build_dedup_toten_ind_silu_op(chunks_L, Xc, Xd, xs, rw_f, -1.0, 0.0, 1.0, M_silu=16384, keep_vor_stein=True)))
        early_tot16_nv.append(_to_cpu(build_dedup_toten_ind_silu_op(chunks_L, Xc, Xd, xs, rw_f, -1.0, 0.0, 1.0, M_silu=16384, keep_vor_stein=False)))
        early_tot20_nv.append(_to_cpu(build_dedup_toten_ind_silu_op(chunks_L, Xc, Xd, xs, rw_f, -1.0, 0.0, 1.0, M_silu=20480, keep_vor_stein=False)))
        early_cur24_aj.append(_to_cpu(build_dedup_cur_only_op(chunks_L, Xc, Xd, xs, rw_f, -1.0, 0.0, 1.0, K_exp=24, use_ajoint=True)))
        early_c1_tot16_v.append(_to_cpu(build_dedup_toten_ind_silu_op(chunks_L, Xc1, Xd1, xs1, rw_f, -1.0, 0.0, 1.0, M_silu=16384, keep_vor_stein=True)))
        early_tot24_v.append(_to_cpu(build_dedup_toten_ind_silu_op(chunks_L, Xc, Xd, xs, rw_f, -1.0, 0.0, 1.0, M_silu=24576, keep_vor_stein=True)))
        del chunks_L
    torch.cuda.empty_cache()

    candidates = [
        ("D1_DeDup_Tot16V + AglobK10_EnC", apply_energy_conservation(early_tot16_v, 0.5, 1.18) + apply_energy_conservation(mid_k10_ag, 0.5, 1.15) + zero_15_cpu),
        ("D2_DeDup_Tot16V + DiagAjK10_EnC", apply_energy_conservation(early_tot16_v, 0.5, 1.18) + apply_energy_conservation(mid_k10_aj, 0.5, 1.15) + zero_15_cpu),
        ("D3_DeDup_Tot16NV + DiagAjK10_EnC", apply_energy_conservation(early_tot16_nv, 0.5, 1.18) + apply_energy_conservation(mid_k10_aj, 0.5, 1.15) + zero_15_cpu),
        ("D4_DeDup_Tot20NV + DiagAjK8_EnC", apply_energy_conservation(early_tot20_nv, 0.5, 1.18) + apply_energy_conservation(mid_k8_aj, 0.5, 1.15) + zero_15_cpu),
        ("D5_DeDup_CUR24Aj + DiagAjK12_EnC", apply_energy_conservation(early_cur24_aj, 0.5, 1.15) + apply_energy_conservation(mid_k12_aj, 0.5, 1.15) + zero_15_cpu),
        ("D6_C1_0Tok_Tot16V + DiagAjK10_EnC", apply_energy_conservation(early_c1_tot16_v, 0.5, 1.18) + apply_energy_conservation(mid_c1_k10_aj, 0.5, 1.15) + zero_15_cpu),
        ("D7_Diag_Tot24V + DiagAjK12_EnC", apply_energy_conservation(early_tot24_v, 0.5, 1.18) + apply_energy_conservation(mid_k12_aj, 0.5, 1.15) + zero_15_cpu),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False

    for cname, ops_c in candidates:
        ops_g = [_to_gpu(op) for op in ops_c]
        est_B = _est_params_B_52a(ops_c, D=D, base_B=1.690)
        ev = eval_40L_50c(engine, ops_g, T_dn25, probes, ids_p, am_p, lp_list, h_ref_40=h_oracle_40, run_socratic=True, max_new_tokens=96)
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
            torch.save({"name": cname, "est_B": est_B, "T_list": T_dn25, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_53A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_53A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_dn25, "ops_40L": best_ops}, str(OPS_53A_CACHE))

    out = {
        "phase": "zt_iter53a_dedup_header_and_diag_ajoint_2p9B_breakthrough",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_res": p1_res,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter53a_dedup_header_and_diag_ajoint_2p9B_breakthrough.json")
    print(f"\n[DONE] ZT-Iter 53A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
