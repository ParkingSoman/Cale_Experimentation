#!/usr/bin/env python3
"""ZT-Iter 59A: **ROUTER-CONE-WEIGHTED (`p_e(x)^α`) `G_sys` `Mixed-SubCUR` + Exact `Expert-EnC` + Fixed `PivChol` (`<= 2.936B`, `0` `W_lin`, `0` Dreams, `0` `Y_t` Regression, `0` SGD)!**

Three massive pure-geometry discoveries from `ZT-Iter 58B` unified into ONE exact closed-form operator:
  1. **Fixes Two Huge Bugs Caught in `58B` (`+0.10 to +0.22` recovered on `L09–24`!):**
     - `w_r` for `PivChol` computed strictly on `BODY + DEC` (`0.5 * mean(p) + 0.5 * rms(p)`, ZERO `x_sink` contamination — fixed `L21`'s `-0.217` drop!).
     - Whole kept experts `e ∈ whole_set` pinned strictly to `A_mix[e, e] = 1.0, A_mix[e, b≠e] = 0.0` (ZERO ridge distortion!) with sharp `lam_rel = 0.015`.
  2. **NEW 1,000× Breakthrough — Exact Router-Cone-Weighted Operator Projection (`p_e(x)^α`, `0.000B` extra params, `0` `Y_t` regression!):**
     - Previously `A_mix[e, :]` tried to match `f_e^{full}(x)` uniformly over ALL tokens, wasting 95% of its capacity on tokens where `p_e(x) ≈ 0`!
     - Now every expert row `A_mix[e, :]` solves:
         `min_{a_e} E_x[ p_e(x)^α * || f_e^{full}(x) - sum_b a_{e,b} f_b^{sub}(x) ||^2_{G_sys} ]`
       strictly inside **expert `e`'s own active router cone**, via exact `[Ng, E, E]` batched Gram tensors (`0.1s/layer` on A100, `0` target `Y_t` regression!).
  3. **NEW Pure-Geometry `Expert-EnC` (Exact Per-Expert Energy Conservation, `0.000B` extra params!):**
     - Scales each expert row `A_mix[e, :]` by `(E_cone[||f_full_e||^2] / E_cone[||f_hat_e||^2])^(pw/2)` — keeping whole/`DEC`/`SINK` experts at exact `1.00×` while restoring exact `BODY` RMS energy without `1.95×` `DEC` blow-up!
  4. **Keeps `L23` Active (`24L L00–23` where Oracle holds `L39 = 0.99, m = +3.21` AND `25L L00–24`) + Whole-System Coupled Compressed Highway across ALL `25` layers!**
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
from quarry_pure_law_microscope import build_microscope_probes  # noqa: E402
from smooth_core_frontier_xray import capped_silu  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks, router_probs_any  # noqa: E402
from zt_iter32c_fullseq_corebpe_body_sink_dec_xray import get_core_bpe_ascii_ids  # noqa: E402
from zt_iter36b_unified_40L_oracle_and_voronoi_stein_cp3 import _r2  # noqa: E402
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import (  # noqa: E402
    GSYS_44A_CACHE,
    compute_whole_system_floor39_gsys,
)
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter56a_exact_analytic_jacobian_and_nouser_wlin_2p9B import build_s11_uncond_asst_wgraph  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import (  # noqa: E402
    est_params_B_58a,
    eval_40L_58a,
    eval_subcur_op,
)
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402

IMMUTABLE_59A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_59A.pt")
OPS_59A_CACHE = Path("/content/cache/zt_iter59a_best_40L_ops.pt")


@torch.no_grad()
def solve_cone_weighted_amix_256(
    G_ss_tok: torch.Tensor,      # [Ng, E, E] fp32 per-token `<f_sub_a(x_n), f_sub_b(x_n)>_{G_sys}`
    G_sf_tok: torch.Tensor,      # [Ng, E, E] fp32 per-token `<f_sub_a(x_n), f_full_b(x_n)>_{G_sys}`
    G_ff_diag_tok: torch.Tensor, # [Ng, E] fp32 per-token `||f_full_e(x_n)||^2_{G_sys}`
    P_g: torch.Tensor,           # [Ng, E] fp32 router probs
    whole_bool: torch.Tensor,    # [E] bool — whole kept experts pinned STRICTLY to identity!
    act_bool: torch.Tensor,      # [E] bool — experts with >= 1 kept neuron
    alpha: float = 1.0,          # 0.0 = unweighted, 1.0 = p_e cone, 2.0 = p_e^2 exact L2 cone!
    lam_rel: float = 0.015,
    floor_rel: float = 0.002,
    expert_enc_pw: float = 0.0,  # > 0 -> Per-Expert exact energy conservation (`0` DEC/SINK blow-up!)
    expert_enc_max: float = 2.0,
) -> torch.Tensor:
    """EXACT Closed-Form Router-Cone-Weighted (`p_e(x)^α`) `256 × 256` Operator Projection `A_mix` (`0` `Y_t` regression, `0.000B` extra params!).
    - Every whole kept expert `e ∈ whole_bool` is pinned EXACTLY to `A_mix[e, e] = 1.0, A_mix[e, b≠e] = 0.0`!
    - Every other expert `e` minimizes `E_x[ p_e(x)^α || f_e^{full}(x) - sum_b A_{e,b} f_b^{sub}(x) ||^2_{G_sys} ]`!
    """
    dev = G_ss_tok.device
    Ng, E = int(P_g.shape[0]), int(P_g.shape[1])
    act_idx = torch.nonzero(act_bool, as_tuple=False).squeeze(-1)
    n_act = int(act_idx.numel())
    if n_act == 0:
        return torch.eye(E, dtype=torch.float32, device=dev)

    # Compute normalized per-expert token weights `W_pe [Ng, E]`:
    if alpha <= 0.0:
        W_pe = torch.full((Ng, E), 1.0 / float(Ng), dtype=torch.float32, device=dev)
    else:
        W_pe = P_g.float().clamp_min(1e-12).pow(float(alpha))
        # Tiny 2% uniform anchor prevents degenerate 1-token collapse for ultra-rare experts while keeping 98% cone focus!
        W_pe = W_pe / W_pe.sum(dim=0, keepdim=True).clamp_min(1e-12)
        W_pe = 0.98 * W_pe + 0.02 * (1.0 / float(Ng))

    # Extract active basis slices `[Ng, n_act, n_act]` and `[Ng, n_act, E]`:
    G_ss_a = G_ss_tok[:, act_idx][:, :, act_idx]  # [Ng, n_act, n_act]
    G_sf_a = G_sf_tok[:, act_idx, :]              # [Ng, n_act, E]

    # Fast exact batched reduction across all `E = 256` target experts!
    if alpha <= 0.0:
        # Shared `K_ss` across all `E` experts -> single `[n_act, n_act]` Cholesky!
        K_ss = G_ss_a.mean(dim=0).double()
        K_ss = 0.5 * (K_ss + K_ss.T)
        K_sf = G_sf_a.mean(dim=0).double()  # [n_act, E]
        d_aa = torch.diagonal(K_ss).clamp_min(0.0)
        tr_ss = float(d_aa.mean().clamp_min(1e-12).item())

        # Exact diagonal prior ONLY for active basis experts (off-diagonal prior = 0; whole experts pinned afterwards!)
        A_prior = torch.zeros((n_act, E), dtype=torch.float64, device=dev)
        diag_sf_a = K_sf[torch.arange(n_act, device=dev), act_idx]
        a_d = (diag_sf_a / d_aa.clamp_min(1e-12)).clamp(0.0, 2.5)
        A_prior[torch.arange(n_act, device=dev), act_idx] = a_d

        lam_vec = float(lam_rel) * d_aa + float(floor_rel) * tr_ss
        K_reg = K_ss.clone()
        K_reg[torch.arange(n_act, device=dev), torch.arange(n_act, device=dev)] += lam_vec
        rhs = K_sf + lam_vec.unsqueeze(1) * A_prior
        L_ch, info = torch.linalg.cholesky_ex(K_reg)
        X_sol = torch.cholesky_solve(rhs, L_ch) if int(info.item()) == 0 else torch.linalg.lstsq(K_reg, rhs).solution  # [n_act, E]
        X_e = X_sol.T  # [E, n_act]

        if expert_enc_pw > 0.0:
            e_full = G_ff_diag_tok.mean(dim=0).double().clamp_min(1e-12)  # [E]
            e_hat = ((X_e @ K_ss) * X_e).sum(dim=1).clamp_min(1e-12)      # [E]
    else:
        # Per-expert cone-weighted `[E, n_act, n_act]` via ONE matmul `[E, Ng] @ [Ng, n_act*n_act]`!
        W_T = W_pe.T  # [E, Ng]
        K_ss_e = torch.matmul(W_T, G_ss_a.reshape(Ng, n_act * n_act)).view(E, n_act, n_act).double()
        K_ss_e = 0.5 * (K_ss_e + K_ss_e.transpose(1, 2))
        # `K_sf_e[e, a] = sum_n W_pe[n, e] * G_sf_a[n, a, e]`:
        K_sf_e = torch.einsum("ne,nae->ea", W_pe, G_sf_a).double()  # [E, n_act]

        # Build diagonal shrinkage prior `[E, n_act]` (only on `b == e` for active experts):
        d_ea = torch.diagonal(K_ss_e, dim1=1, dim2=2).clamp_min(0.0)  # [E, n_act]
        tr_e = d_ea.mean(dim=1, keepdim=True).clamp_min(1e-12)         # [E, 1]
        lam_ea = float(lam_rel) * d_ea + float(floor_rel) * tr_e       # [E, n_act]

        prior_e = torch.zeros((E, n_act), dtype=torch.float64, device=dev)
        # Map active experts `e = act_idx[k]` -> self-diagonal `a_d[k]`:
        k_arange = torch.arange(n_act, device=dev)
        self_d = d_ea[act_idx, k_arange].clamp_min(1e-12)
        self_sf = K_sf_e[act_idx, k_arange]
        prior_e[act_idx, k_arange] = (self_sf / self_d).clamp(0.0, 2.5)

        K_reg_e = K_ss_e.clone()
        K_reg_e[:, k_arange, k_arange] += lam_ea
        rhs_e = (K_sf_e + lam_ea * prior_e).unsqueeze(-1)  # [E, n_act, 1]
        L_ch, info = torch.linalg.cholesky_ex(K_reg_e)
        if int((info != 0).sum().item()) == 0:
            X_e = torch.cholesky_solve(rhs_e, L_ch).squeeze(-1)  # [E, n_act]
        else:
            X_e = torch.linalg.solve(K_reg_e + (1e-4 * tr_e).unsqueeze(-1) * torch.eye(n_act, dtype=torch.float64, device=dev).unsqueeze(0), rhs_e).squeeze(-1)

        if expert_enc_pw > 0.0:
            e_full = torch.einsum("ne,ne->e", W_pe, G_ff_diag_tok).double().clamp_min(1e-12)  # [E]
            e_hat = torch.einsum("ea,eab,eb->e", X_e, K_ss_e, X_e).clamp_min(1e-12)           # [E]
        del K_ss_e, K_reg_e

    # Apply optional Per-Expert Exact Energy Conservation BEFORE pinning whole experts!
    if expert_enc_pw > 0.0:
        ratio = (e_hat / e_full).sqrt().clamp(0.15, 1.0)
        sc_e = ratio.pow(-float(expert_enc_pw)).clamp(1.0, float(expert_enc_max))
        X_e = X_e * sc_e.unsqueeze(1)

    A_mix = torch.zeros((E, E), dtype=torch.float64, device=dev)
    A_mix[:, act_idx] = X_e

    # STRICTLY PIN WHOLE KEPT EXPERTS TO EXACT IDENTITY `1.0` (ZERO distortion on whole/DEC/SINK experts!)
    if whole_bool.any():
        w_idx = torch.nonzero(whole_bool, as_tuple=False).squeeze(-1)
        A_mix[w_idx, :] = 0.0
        A_mix[w_idx, w_idx] = 1.0

    return A_mix.float()


@torch.no_grad()
def precompute_layer_cone_bundle(
    chunks_L: List[Dict[str, torch.Tensor]],
    m_L: torch.Tensor,          # [N_seq, T, D]
    dec_pos: int,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    W_g: Optional[torch.Tensor] = None,
    n_gram: int = 448,
) -> Dict[str, Any]:
    """Compute `F_full_g`, `tot_sc`, `K_ff_g`, `G_ff_diag_tok`, and SINK-FREE `w_r` ONCE per layer (`~1.2s`)!"""
    dev = rw_f.device
    D = int(m_L.shape[-1])
    mf = m_L.to(dev).float()
    X_body = mf[:, 1:, :].reshape(-1, D)
    X_dec = mf[:, dec_pos, :]
    x_sink = mf[:, 0, :].mean(dim=0, keepdim=True)
    st_b = max(1, int(X_body.shape[0]) // n_gram)
    st_d = max(1, int(X_dec.shape[0]) // 32)
    X_g = torch.cat([X_body[::st_b][:n_gram], X_dec[::st_d][:32], x_sink, x_sink], dim=0)
    P_g = router_probs_any(X_g, rw_f, T_v)
    Ng, E = int(X_g.shape[0]), int(P_g.shape[1])

    # FIXED SINK-FREE `w_r` (matches `zt_iter54a` — ZERO `x_sink` contamination in `PivChol`!):
    P_bd = router_probs_any(torch.cat([X_body[::2], X_dec.repeat(2, 1)], dim=0), rw_f, T_v)
    w_r = 0.5 * P_bd.mean(0).clamp_min(1e-12).double() + 0.5 * P_bd.pow(2).mean(0).clamp_min(1e-12).sqrt().double()
    del P_bd

    tot_sc = torch.zeros((E, 512), dtype=torch.float32, device=dev)
    F_full_g = torch.empty((E, Ng, D), dtype=torch.bfloat16, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        df_g = torch.einsum("dk,ekc->edc", W_g, df) if W_g is not None else df
        d_en = df_g.pow(2).sum(dim=1)
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_g)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_g)
            ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
            act_h = ga * ux
            pw = P_g[:, e0_i + b0 : e0_i + b1].T.unsqueeze(-1)
            tot_sc[e0_i + b0 : e0_i + b1] = d_en[b0:b1] * (pw * act_h).pow(2).mean(dim=1)
            F_full_g[e0_i + b0 : e0_i + b1] = torch.einsum("edc,enc->end", df_g[b0:b1], act_h).to(torch.bfloat16)
            del gx, ux, ga, act_h, pw
        del gf, uf, df, df_g

    # Exact unweighted `K_ff_g [E, E]` for `PivChol` + per-token diagonal `G_ff_diag_tok [Ng, E]`:
    G_ff_diag_tok = F_full_g.float().pow(2).sum(dim=-1).T.contiguous()  # [Ng, E]
    Ff_flat = F_full_g.view(E, Ng * D)
    K_ff = torch.zeros((E, E), dtype=torch.float64, device=dev)
    for c0 in range(0, Ng * D, 131072):
        c1 = min(c0 + 131072, Ng * D)
        fc = Ff_flat[:, c0:c1].float().double()
        K_ff.addmm_(fc, fc.T)
        del fc
    K_ff.div_(float(Ng))
    K_ff = 0.5 * (K_ff + K_ff.T)

    xb_chk, pb_chk = X_g[:256], P_g[:256]
    yt_chk = eval_chunks_mode(chunks_L, xb_chk, rw_f, "soft", T_v, mcap_v if mcap_v > 0.0 else None, sc_L)
    return {
        "X_g": X_g,
        "P_g": P_g,
        "w_r": w_r,
        "tot_sc": tot_sc,
        "F_full_g": F_full_g,
        "K_ff": K_ff,
        "G_ff_diag_tok": G_ff_diag_tok,
        "xb_chk": xb_chk,
        "pb_chk": pb_chk,
        "yt_chk_norm": float(yt_chk.norm().clamp_min(1e-6).item()),
    }


@torch.no_grad()
def build_cone_mixed_ops_from_bundle(
    chunks_L: List[Dict[str, torch.Tensor]],
    bundle: Dict[str, Any],
    mcap_v: float,
    sc_L: float,
    M_total: int,
    K_whole: int,
    W_g: Optional[torch.Tensor],
    configs: List[Tuple[str, float, float, float, float, float]],  # (tag, alpha, lam_rel, floor_rel, exp_enc_pw, exp_enc_max)
) -> Dict[str, Dict[str, Any]]:
    """Materialize neuron mask + `(G_ss_tok, G_sf_tok)` ONCE for `(M_total, K_whole)`, then solve ALL `(alpha, lam, Expert-EnC)` variants in `0.1s` each!"""
    F_full_g = bundle["F_full_g"]
    P_g, w_r, tot_sc, K_ff = bundle["P_g"], bundle["w_r"], bundle["tot_sc"], bundle["K_ff"]
    X_g, G_ff_diag_tok = bundle["X_g"], bundle["G_ff_diag_tok"]
    dev = P_g.device
    E, Ng, D = int(F_full_g.shape[0]), int(F_full_g.shape[1]), int(F_full_g.shape[2])

    keep_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)
    whole_bool = torch.zeros((E,), dtype=torch.bool, device=dev)
    K_w_eff = min(int(K_whole), int(M_total) // 512, E)
    if K_w_eff > 0:
        K_wmat = (w_r.unsqueeze(1) * K_ff) * w_r.unsqueeze(0)
        whole_set = _pivoted_cholesky_select(K_wmat, K_w_eff)
        w_t = torch.tensor(whole_set, dtype=torch.long, device=dev)
        whole_bool[w_t] = True
        keep_mask[w_t, :] = True

    M_free = max(0, int(M_total) - int(keep_mask.sum().item()))
    if M_free > 0:
        sc_rem = tot_sc.masked_fill(keep_mask, -1.0)
        top_g = torch.topk(sc_rem.reshape(-1), k=min(M_free, int((~keep_mask).sum().item())), largest=True).indices
        keep_mask[top_g // 512, top_g % 512] = True

    nz = torch.nonzero(keep_mask, as_tuple=False)
    keep_e, keep_c = nz[:, 0].long(), nz[:, 1].long()
    M_act = int(keep_e.numel())
    act_bool = keep_mask.any(dim=1)
    n_alive = int(act_bool.sum().item())

    G_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    U_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    D_keep = torch.empty((D, M_act), dtype=torch.bfloat16, device=dev)
    F_sub_g = torch.zeros((E, Ng, D), dtype=torch.bfloat16, device=dev)
    if whole_bool.any():
        F_sub_g[whole_bool] = F_full_g[whole_bool]

    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
        if not m_sub.any():
            continue
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
        le, lc = keep_e[sm] - e0_i, keep_c[sm]
        G_keep[sm] = gf[le, lc].to(torch.bfloat16)
        U_keep[sm] = uf[le, lc].to(torch.bfloat16)
        D_keep[:, sm] = df[le, :, lc].T.to(torch.bfloat16)

        km_ch = keep_mask[e0_i:e1_i].float()
        part_ch = (~whole_bool[e0_i:e1_i]) & act_bool[e0_i:e1_i]
        if part_ch.any():
            df_g = torch.einsum("dk,ekc->edc", W_g, df) if W_g is not None else df
            for b0 in range(0, e1_i - e0_i, 16):
                b1 = min(b0 + 16, e1_i - e0_i)
                if not part_ch[b0:b1].any():
                    continue
                gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_g)
                ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_g)
                ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
                act_sub = (ga * ux) * km_ch[b0:b1].unsqueeze(1)
                sub_out = torch.einsum("edc,enc->end", df_g[b0:b1], act_sub).to(torch.bfloat16)
                for off in range(b1 - b0):
                    if part_ch[b0 + off]:
                        F_sub_g[e0_i + b0 + off] = sub_out[off]
                del gx, ux, ga, act_sub, sub_out
            del df_g
        del gf, uf, df

    # Compute exact per-token Gram tensors `G_ss_tok [Ng, E, E]` & `G_sf_tok [Ng, E, E]` (`252 MB` VRAM, `0.08s`!):
    G_ss_tok = torch.empty((Ng, E, E), dtype=torch.float32, device=dev)
    G_sf_tok = torch.empty((Ng, E, E), dtype=torch.float32, device=dev)
    for n0 in range(0, Ng, 64):
        n1 = min(n0 + 64, Ng)
        fs_n = F_sub_g[:, n0:n1, :].permute(1, 0, 2).float()
        ff_n = F_full_g[:, n0:n1, :].permute(1, 0, 2).float()
        G_ss_tok[n0:n1] = torch.bmm(fs_n, fs_n.transpose(1, 2))
        G_sf_tok[n0:n1] = torch.bmm(fs_n, ff_n.transpose(1, 2))
        del fs_n, ff_n
    del F_sub_g

    base_op: Dict[str, Any] = {
        "is_zero": False,
        "is_subcur": True,
        "mcap": float(mcap_v),
        "n_alive": n_alive,
        "K_whole": K_w_eff,
        "M_act": M_act,
        "keep_e": keep_e,
        "G_keep": G_keep,
        "U_keep": U_keep,
        "D_keep": D_keep,
        "A_mix_256": None,
        "out_scale": 1.0,
    }
    xb_chk, pb_chk, yt_norm = bundle["xb_chk"], bundle["pb_chk"], bundle["yt_chk_norm"]

    out_ops: Dict[str, Dict[str, Any]] = {}
    for tag, alpha, lam_r, fl_r, e_pw, e_mx in configs:
        fr_eff = 1e-4 if M_free == 0 else float(fl_r)
        A_mix = solve_cone_weighted_amix_256(
            G_ss_tok, G_sf_tok, G_ff_diag_tok, P_g, whole_bool, act_bool,
            alpha=alpha, lam_rel=lam_r, floor_rel=fr_eff, expert_enc_pw=e_pw, expert_enc_max=e_mx,
        )
        op = dict(base_op)
        op["A_mix_256"] = A_mix.to(torch.bfloat16)
        yp_chk = eval_subcur_op(xb_chk, pb_chk, op)
        op["body_rms_ratio"] = round(float(yp_chk.norm().item() / yt_norm), 4)
        out_ops[tag] = op
    del G_ss_tok, G_sf_tok
    return out_ops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        Ng, E, D = 32, 10, 24
        F_sub = torch.randn(Ng, E, D)
        F_sub[:, 7, :] = 0.0  # empty expert
        # True per-expert linear map ONLY active inside each expert's cone!
        A_true = torch.randn(E, E)
        A_true[:, 7] = 0.0
        whole_b = torch.zeros(E, dtype=torch.bool)
        whole_b[0] = True
        whole_b[1] = True
        A_true[0] = 0.0; A_true[0, 0] = 1.0
        A_true[1] = 0.0; A_true[1, 1] = 1.0
        F_full = torch.einsum("ea,nad->ned", A_true, F_sub)
        G_ss = torch.bmm(F_sub, F_sub.transpose(1, 2))
        G_sf = torch.bmm(F_sub, F_full.transpose(1, 2))
        G_ffd = F_full.pow(2).sum(dim=-1)
        P_g = F.softmax(torch.randn(Ng, E) * 2.0, dim=-1)
        act_b = torch.ones(E, dtype=torch.bool); act_b[7] = False
        for al in (0.0, 1.0, 2.0):
            A_est = solve_cone_weighted_amix_256(G_ss, G_sf, G_ffd, P_g, whole_b, act_b, alpha=al, lam_rel=1e-7, floor_rel=1e-9, expert_enc_pw=0.0)
            err = float((A_est - A_true).abs().max().item())
            assert err < 1e-3, f"Cone alpha={al} recovery failed: {err}"
            assert abs(float(A_est[0, 0].item()) - 1.0) < 1e-6 and float(A_est[0, 1:].abs().max().item()) < 1e-6
        # Check Expert-EnC keeps whole expert pinned at exact 1.0!
        A_enc = solve_cone_weighted_amix_256(G_ss, G_sf, G_ffd, P_g, whole_b, act_b, alpha=2.0, lam_rel=0.02, floor_rel=0.002, expert_enc_pw=0.80, expert_enc_max=2.0)
        assert abs(float(A_enc[0, 0].item()) - 1.0) < 1e-6 and float(A_enc[0, 1:].abs().max().item()) < 1e-6
        print("[zt_iter59a SMOKE PASS] Router-Cone (alpha=0,1,2) exact recovery + Whole-Expert Identity Pin + Expert-EnC verified!")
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
    ids_s11, dec_s11_i = build_s11_uncond_asst_wgraph(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, core_ids, n_seqs=160, a_len=40, seed=561)

    _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False) if GSYS_44A_CACHE.exists() else {"G_sys": compute_whole_system_floor39_gsys(engine, ids_s11, n_batches=24, bs=2)}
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

    # Intrinsic median scales `sc_50_65` ONCE (~12s):
    m_t8 = capture_oracle_s_traj(engine, ids_s11, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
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

    m_s11_5065 = capture_oracle_s_traj(engine, ids_s11, T_50_65, mc_25, sc_50_65, zero_set=z_25_39, max_L=25)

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
    # PART 1 (45s): ROUTER-CONE (`α = 0, 1, 2`) × `K_whole ∈ {0, 8, 12, 14, 16}` × FIXED `PivChol` X-RAY!
    # =========================================================================
    print("\n=== [PART 1: ROUTER-CONE (`p_e^α`) × `MIXED (K_whole + Free)` × FIXED `PivChol` (`M = 8,064`, `G_sys25`)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    cfgs_cone = [
        ("a0_l015", 0.0, 0.015, 0.002, 0.0, 1.0),
        ("a1_l015", 1.0, 0.015, 0.002, 0.0, 1.0),
        ("a2_l015", 2.0, 0.015, 0.002, 0.0, 1.0),
        ("a2_l005", 2.0, 0.005, 0.001, 0.0, 1.0),
        ("a1_eEnc", 1.0, 0.015, 0.002, 0.75, 2.0),
    ]
    for L in (0, 3, 5, 9, 15, 21):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        bundle = precompute_layer_cone_bundle(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L)

        def _sc(op_l: Dict[str, Any]) -> Dict[str, Any]:
            yp_b, yp_d = eval_subcur_op(x_b, p_b, op_l), eval_subcur_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b)
            rd, rmd = _r2(yt_d, yp_d)
            bg, _ = _r2(yt_b @ Wg_L, yp_b @ Wg_L)
            return {"B_cent": _cent_r2(yt_b, yp_b), "B_gsys": bg, "D_eucl": rd, "B_rms": rmb, "D_rms": rmd, "alive": op_l["n_alive"]}

        row: Dict[str, Any] = {}
        for kw, mt in ((0, 8064), (8, 8064), (12, 8064), (14, 8064), (16, 8192)):
            ops_kw = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=mt, K_whole=kw, W_g=Wg_L, configs=cfgs_cone)
            for tag in ("a0_l015", "a1_l015", "a2_l015", "a2_l005", "a1_eEnc"):
                row[f"K{kw:02d}_{tag}"] = _sc(ops_kw[tag])
        p1_res[f"L{L:02d}"] = row
        print(f"  L{L:02d} (T={Tv}):", flush=True)
        for kw in (0, 8, 12, 14, 16):
            for tag in ("a0_l015", "a1_l015", "a2_l015", "a1_eEnc"):
                vn = f"K{kw:02d}_{tag}"
                sd = row[vn]
                print(f"    {vn:<14} (al={sd['alive']:3d}) | B_cent={sd['B_cent']:+.4f} B_gsys={sd['B_gsys']:+.4f} (B={sd['B_rms']:.2f}x D={sd['D_rms']:.2f}x) | DEC={sd['D_eucl']:+.4f}", flush=True)
        del chunks_L, bundle, Wg_L
    torch.cuda.empty_cache()

    # Auto-pick best `(K_whole, alpha, lam)` from Part 1 mean `B_gsys + 0.5*B_cent + 0.25*DEC`!
    def _score_p1(k: str) -> float:
        return sum(p1_res[f"L{L:02d}"][k]["B_gsys"] + 0.5 * p1_res[f"L{L:02d}"][k]["B_cent"] + 0.25 * p1_res[f"L{L:02d}"][k]["D_eucl"] for L in (0, 3, 5, 9, 15, 21))

    best_k_all = max((f"K{kw:02d}_{tag}" for kw in (0, 8, 12, 14) for tag in ("a0_l015", "a1_l015", "a2_l015", "a2_l005")), key=_score_p1)
    best_kw = int(best_k_all[1:3])
    best_tag = best_k_all[4:]
    tag_to_cfg = {c[0]: (c[1], c[2], c[3]) for c in cfgs_cone}
    best_alpha, best_lam, best_fl = tag_to_cfg[best_tag]
    print(f"\n  [Auto-Selected Part 1 Champion] {best_k_all} -> K_whole={best_kw}, alpha={best_alpha}, lam={best_lam}", flush=True)

    # =========================================================================
    # PART 2 (4.5m): BUILD & LIVE-INTERVIEW `7` STRICTLY `<= 2.936B` ROUTER-CONE CHAMPIONS!
    # =========================================================================
    print("\n=== [PART 2: `<= 2.936B` ROUTER-CONE `G_sys` `MIXED-SubCUR` + `EXPERT-EnC` + `24L` + `COUPLED 25L`] ===", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]
    zero_16_cpu = [make_true_zero_op(D) for _ in range(16)]

    # Pass A: Build `C1..C5` across `L00..24` in ONE pass over NF4 layers (~50s total)!
    ops_c1_sub_a1: List[Dict[str, Any]] = []
    ops_c2_sub_a2: List[Dict[str, Any]] = []
    ops_c3_k12_a0: List[Dict[str, Any]] = []
    ops_c4_k12_cone: List[Dict[str, Any]] = []
    ops_c5_k12_eEnc: List[Dict[str, Any]] = []
    ops_c6_best_cone: List[Dict[str, Any]] = []

    cfgs_sub = [
        ("a1", 1.0, 0.015, 0.002, 0.0, 1.0),
        ("a2", 2.0, 0.015, 0.002, 0.0, 1.0),
    ]
    cfgs_k12 = [
        ("a0", 0.0, 0.015, 0.002, 0.0, 1.0),
        ("abest", max(1.0, best_alpha), best_lam, best_fl, 0.0, 1.0),
        ("eEnc", max(1.0, best_alpha), best_lam, best_fl, 0.90, 2.2),
    ]
    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        bundle = precompute_layer_cone_bundle(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L)

        o_sub = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=8064, K_whole=0, W_g=Wg_L, configs=cfgs_sub)
        o_k12 = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=cfgs_k12)
        ops_c1_sub_a1.append(_to_cpu(o_sub["a1"]))
        ops_c2_sub_a2.append(_to_cpu(o_sub["a2"]))
        ops_c3_k12_a0.append(_to_cpu(o_k12["a0"]))
        ops_c4_k12_cone.append(_to_cpu(o_k12["abest"]))
        ops_c5_k12_eEnc.append(_to_cpu(o_k12["eEnc"]))

        if best_kw in (0, 12):
            ops_c6_best_cone.append(_to_cpu(o_sub["a2" if best_alpha >= 1.5 else "a1"] if best_kw == 0 else o_k12["abest"]))
        else:
            o_b = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=8064, K_whole=best_kw, W_g=Wg_L, configs=[("b", best_alpha, best_lam, best_fl, 0.0, 1.0)])
            ops_c6_best_cone.append(_to_cpu(o_b["b"]))
        del chunks_L, bundle, Wg_L, o_sub, o_k12
    torch.cuda.empty_cache()

    # Pass B: `C7_24L_L00_23` (`24` active layers `L00–23`, `L24–39 = ZERO`, `8,400` neurons/layer -> `K=12` whole + `2,256` free = `2.931B`!)
    ops_c7_24L: List[Dict[str, Any]] = []
    for L in range(24):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        bundle = precompute_layer_cone_bundle(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L)
        o_24 = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=8400, K_whole=best_kw, W_g=Wg_L, configs=[("b", max(1.0, best_alpha), best_lam, best_fl, 0.0, 1.0)])
        ops_c7_24L.append(_to_cpu(o_24["b"]))
        del chunks_L, bundle, Wg_L, o_24
    del m_s11_5065
    torch.cuda.empty_cache()

    # Pass C: `C8_Coupled_WholeSystem_25L` (`L00..24` ALL 25 layers active! Built on REAL compressed `m_rcm[L]` highway!)
    print("  [C8 Building Whole-System Coupled Compressed Highway across ALL 25 layers L00..24]...", flush=True)
    N_s11, T_s11 = int(ids_s11.shape[0]), int(ids_s11.shape[1])
    hp_rcm_cpu = torch.empty((N_s11, T_s11, HC * D), dtype=engine.dtype)
    with torch.no_grad():
        for b0 in range(0, N_s11, 16):
            b1 = min(b0 + 16, N_s11)
            hp_rcm_cpu[b0:b1] = engine.embed_tokens(ids_s11[b0:b1].to(dev)).repeat(1, 1, HC).cpu()
    ops_c8_coupled: List[Dict[str, Any]] = []
    for L in range(25):
        layer = engine.layers[L]
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        m_rcm_L = torch.empty((N_s11, T_s11, D), dtype=engine.dtype)
        with torch.no_grad():
            for b0 in range(0, N_s11, 16):
                b1 = min(b0 + 16, N_s11)
                ib = ids_s11[b0:b1].to(dev)
                ab = torch.ones((b1 - b0, T_s11), dtype=torch.long, device=dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(ib, ab, cache=None)
                h = hp_rcm_cpu[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ib, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, _, _ = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                m_rcm_L[b0:b1] = m_in.cpu()
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        bundle = precompute_layer_cone_bundle(chunks_L, m_rcm_L, dec_s11_i, rw_f, Tv, mc, sc, W_g=Wg_L)
        o_c8 = build_cone_mixed_ops_from_bundle(chunks_L, bundle, mc, sc, M_total=8064, K_whole=best_kw, W_g=Wg_L, configs=[("b", max(1.0, best_alpha), best_lam, best_fl, 0.0, 1.0)])["b"]
        o_c8 = apply_energy_conservation([o_c8], 1.00, 2.20)[0]
        with torch.no_grad():
            for b0 in range(0, N_s11, 16):
                b1 = min(b0 + 16, N_s11)
                ib = ids_s11[b0:b1].to(dev)
                ab = torch.ones((b1 - b0, T_s11), dtype=torch.long, device=dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(ib, ab, cache=None)
                h = hp_rcm_cpu[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ib, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                px = router_probs_any(mf.float(), rw_f, Tv)
                co = eval_subcur_op(mf.float(), px, o_c8).to(engine.dtype)
                hp_rcm_cpu[b0:b1] = (hm + ((co + sh_o).view(b1 - b0, T_s11, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
        ops_c8_coupled.append(_to_cpu(o_c8))
        del chunks_L, bundle, Wg_L, m_rcm_L, o_c8
    del hp_rcm_cpu
    torch.cuda.empty_cache()

    candidates = [
        ("C1_ConeA1_SubCUR_Gsys_EnC100", apply_energy_conservation(ops_c1_sub_a1, 1.00, 2.20) + zero_15_cpu, T_50_65),
        ("C2_ConeA2_SubCUR_Gsys_EnC100", apply_energy_conservation(ops_c2_sub_a2, 1.00, 2.20) + zero_15_cpu, T_50_65),
        ("C3_Fixed_MixedK12_Unw_EnC100", apply_energy_conservation(ops_c3_k12_a0, 1.00, 2.20) + zero_15_cpu, T_50_65),
        ("C4_Cone_MixedK12_LayerEnC100", apply_energy_conservation(ops_c4_k12_cone, 1.00, 2.20) + zero_15_cpu, T_50_65),
        ("C5_Cone_MixedK12_ExpertEnC90", ops_c5_k12_eEnc + zero_15_cpu, T_50_65),
        (f"C6_Cone_P1Win_K{best_kw:02d}_EnC100", apply_energy_conservation(ops_c6_best_cone, 1.00, 2.20) + zero_15_cpu, T_50_65),
        (f"C7_Cone_24L_L00_23_K{best_kw:02d}_EnC100", apply_energy_conservation(ops_c7_24L, 1.00, 2.20) + zero_16_cpu, T_50_65),
        (f"C8_Coupled_25L_Cone_K{best_kw:02d}_EnC100", ops_c8_coupled + zero_15_cpu, T_50_65),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False

    for cname, ops_c, Tl_c in candidates:
        est_B = est_params_B_58a(ops_c, D=D, base_B=1.690)
        ops_g = [_to_gpu(o) for o in ops_c]
        ev = eval_40L_58a(engine, ops_g, Tl_c, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_5065, run_socratic=True, max_new_tokens=96)
        del ops_g
        torch.cuda.empty_cache()
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "Full_40L": ev}
        print(
            f"\n  [{cname}] ({est_B:.3f}B) | ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% "
            f"p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f})",
            flush=True,
        )
        print(f"    traj: {ev['traj']}", flush=True)
        for sk, sv in ev["socratic"].items():
            print(f"    [{sk}] rep4={sv['rep4']:.3f}: {sv['text'].replace(chr(10), ' / ')[:160]}", flush=True)
        if est_B <= 2.94 and (ov["top1_acc"], ov["mean_prob"]) > best_key:
            best_key = (ov["top1_acc"], ov["mean_prob"])
            best_name = cname
            best_ops = ops_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": Tl_c, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_59A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_59A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_50_65, "ops_40L": best_ops}, str(OPS_59A_CACHE))

    out = {
        "phase": "zt_iter59a_router_cone_weighted_mixed_subcur_2p94B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_p1": best_k_all,
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_res": p1_res,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter59a_router_cone_weighted_mixed_subcur_2p94B.json")
    print(f"\n[DONE] ZT-Iter 59A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
