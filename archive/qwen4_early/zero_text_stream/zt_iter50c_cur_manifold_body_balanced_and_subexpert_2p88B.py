#!/usr/bin/env python3
"""ZT-Iter 50C: Body-Balanced `C_p`-Weighted CUR Collective Expert-Manifold Folding + Sub-Expert (`K=24×256n / K=32×192n`) + `Full_40L` Live Socratic (`< 2.90B`, `0` Dreams, `0` Regression)!

Building directly on `ZT-Iter 50B` Part 1's massive pure-geometry breakthrough:
  - `CUR` (`f_e(x) ≈ sum_{k=1}^K A_{e,k} f_{s_k}(x)` + Residual Voronoi Stein, `0` dreams, `0` target regression!)
    DOUBLED unseen `BODY R²` across `L09, L15, L21`:
      `L09: 0.266 -> 0.565 (+0.30!, DEC 0.722)`, `L15: 0.322 -> 0.505 (DEC 0.903)`, `L21: 0.326 -> 0.588 (DEC 0.876)`!
    AND even literal `0`-discrete-word continuous `W_emb` (`C1_ChatCont`) hit `L09 BODY = +0.419, L21 BODY = +0.443 / DEC = +0.802`!
  - Now unlock `3×` more collective expert coverage inside the EXACT same `< 2.90B` budget (`L25–39 = 0.000B` ZERO MoE!):
      1. **Fix the `K=12 -> K=16` cliff via Body-Balanced `C_p^{1/2} K C_p^{1/2}` Pivoted Cholesky:**
         Removes the `4×` `X_dec` bias from pivot selection AND accounts for cross-expert co-activation `C_p = E[p p^T]`!
      2. **Sub-Expert CUR (`K = 24 × 256n` or `K = 32 × 192n` = SAME `6,144n/L` as `K = 12 × 512n`!):**
         Inside each of the `K` chosen basis experts, keeps the top `n_per_exp` highest-energy neurons and folds the
         low-energy tail cleanly into Residual Voronoi Stein — unlocking `K = 24–36` collective basis experts per layer
         across ALL `L06–24` (and `Sparse-16`) strictly inside `< 2.90B`!
      3. **Exact Regime Match:** `L00–05` (`Top-8`) uses `10K–12K` individual real `SiLU` switches + Voronoi Stein
         (which ALREADY hit `77.8% t1 = 140%` of teacher in `47B`!), while `L06–24` (`Soft T=0.65, mcap=1.28`) uses
         `CUR` collective basis experts + Residual Voronoi Stein, and `L25–39 = 0.000B` ZERO MoE!

Fixed the KV-cache attention mask (`len(hist)`) & `prev_two_ids` tensor format in Socratic evaluation (`exact match to 48B`)!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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
from zt_iter44a_whole_system_coupled_40L_analytic_dD_and_drift_heal import compute_layer_voronoi_gh_stats  # noqa: E402
from zt_iter45b_vector_criticality_map_and_smooth_flow_oracle import _make_zero_op  # noqa: E402
from zt_iter47a_crack_L06_24_mid_choir_and_full40L_breakthrough import build_s9_clean_chat_wgraph  # noqa: E402
from zt_iter48a_sparse16_r2equalized_phase_transition_breakthrough import capture_oracle_s_traj  # noqa: E402
from zt_iter50a_pure_geometry_hosvd_jcov_0dream_0reg_breakthrough import (  # noqa: E402
    _spd_pow,
    build_continuous_wemb_flows,
    capture_oracle_emb_traj,
)
from zt_iter50b_cur_expert_manifold_folding_0dream_0reg import _pivoted_cholesky_select  # noqa: E402

OPS_50C_CACHE = Path("/content/cache/zt_iter50c_best_40L_ops.pt")


@torch.no_grad()
def eval_cur_sub_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    """Exact runtime forward supporting BOTH `CUR (K basis experts × C_sub neurons/expert)` AND individual `SiLU` + Residual Voronoi Stein (`no_dc = 0.0`, `0` of `256` Quarry experts!)."""
    if op.get("is_zero", False):
        return torch.zeros_like(x, dtype=torch.float32)
    xf, pf = x.float(), p.float()
    e0 = op["e0"]
    xs = xf @ e0
    x_perp = xf - torch.outer(xs, e0)
    xn = xf.norm(dim=-1, keepdim=True)
    xb_full = xf.to(torch.bfloat16)
    xb = x_perp.to(torch.bfloat16)
    pb = pf.to(torch.bfloat16)

    y = xn * F.linear(pb, op["V0"]).float()
    y.add_(xs.unsqueeze(1) * F.linear(pb, op["V1"]).float())
    y.add_(F.linear(xb, op["J_bar"]).float())

    K = int(op.get("K_exp", 0))
    C_sub = int(op.get("C_sub", 512))
    if K > 0:
        p_eff = torch.matmul(pf, op["A_mix"].float())  # [N, K]
        gk = F.linear(xb_full, op["G_basis"]).float()
        uk = F.linear(xb_full, op["U_basis"]).float()
        mc = float(op["mcap"])
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        h = (ga * uk).view(int(xf.shape[0]), K, C_sub) * p_eff.unsqueeze(-1)
        y.add_(F.linear(h.reshape(int(xf.shape[0]), K * C_sub).to(torch.bfloat16), op["D_basis"]).float())

    if "keep_e" in op and int(op["keep_e"].numel()) > 0:
        gk = F.linear(xb_full, op["G_keep"]).float()
        uk = F.linear(xb_full, op["U_keep"]).float()
        mc = float(op["mcap"])
        ga = capped_silu(gk, mc) if mc > 0.0 else F.silu(gk)
        pk = pf[:, op["keep_e"]]
        y.add_(F.linear((pk * ga * uk).to(torch.bfloat16), op["D_keep"]).float())

    osc = float(op.get("out_scale", 1.0))
    if osc != 1.0:
        y.mul_(osc)
    return y


@torch.no_grad()
def build_cur_sub_layer_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    m_L: torch.Tensor,          # [N_seq, T, D] on CPU/GPU
    dec_pos: int,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    K_exp: int = 16,
    C_sub: int = 512,           # <= 512 neurons kept per basis expert (`256` -> 2x more basis experts for SAME params!)
    M_ind_silu: int = 0,        # For early Top-8 layers (`K_exp=0, M_ind_silu=10240`) or hybrid!
    use_cp_pivot: bool = True,  # Body-balanced `C_p^{1/2} K C_p^{1/2}` Pivoted Cholesky!
    dec_repeat_gram: int = 1,   # `1` = body-balanced (NO 4x dec distortion on pivot selection!)
    lam_cur: float = 0.02,
    n_gram: int = 448,
    sink_anchor: bool = True,
) -> Dict[str, Any]:
    """100% PURE ANALYTICAL GEOMETRY (`0` dreams, `0` target `y` regression, `0` SGD, `no_dc = 0.0`!)."""
    dev = rw_f.device
    D = int(m_L.shape[-1])
    mf = m_L.to(dev).float()
    X_body = mf[:, 1:, :].reshape(-1, D)
    X_dec = mf[:, dec_pos, :]
    # Voronoi Stein keeps mild `2x` dec weight for crisp decision centroid, while CUR Gram uses `dec_repeat_gram` (`1` = body-balanced!):
    X_bal = torch.cat([X_body, X_dec.repeat(2, 1)], dim=0)
    X_gram_pool = X_body if dec_repeat_gram <= 1 else torch.cat([X_body, X_dec.repeat(dec_repeat_gram, 1)], dim=0)
    N_bal = int(X_bal.shape[0])

    stats = compute_layer_voronoi_gh_stats(chunks_L, X_bal, rw_f, T_v, mcap_v, sc_L, G_out=None)
    P, p_bar, ep2, e0, mu_e, rms_e = stats["P"], stats["p_bar"], stats["ep2"], stats["e0"], stats["mu_e"], stats["rms_e"]
    E = int(p_bar.shape[0])

    K_act = 0
    S_idx: List[int] = []
    S_t = torch.empty(0, dtype=torch.long, device=dev)
    A_mix = torch.empty((E, 0), dtype=torch.float32, device=dev)
    G_basis = torch.empty((0, D), dtype=torch.bfloat16, device=dev)
    U_basis = torch.empty((0, D), dtype=torch.bfloat16, device=dev)
    D_basis = torch.empty((D, 0), dtype=torch.bfloat16, device=dev)
    cur_var_cap = 0.0
    C_sub = min(512, max(64, int(C_sub)))

    # If `K_exp > 0`: run exact operator-level CUR + optional sub-expert neuron selection (`C_sub <= 512`)!
    F_all: Optional[torch.Tensor] = None
    F_S_sub: Optional[torch.Tensor] = None
    P_g: Optional[torch.Tensor] = None
    kept_sub_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)

    if K_exp > 0:
        stride_g = max(1, int(X_gram_pool.shape[0]) // n_gram)
        X_g = X_gram_pool[::stride_g][:n_gram]
        P_g = router_probs_any(X_g, rw_f, T_v)
        Ng = int(X_g.shape[0])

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

        # Router-weighted Pivoted Cholesky on body-balanced `P_g`!
        ep2_g = P_g.pow(2).mean(0).clamp_min(1e-12).double()
        if use_cp_pivot:
            # Exact joint-router co-activation energy `K_w = C_p^{1/2} K_gram C_p^{1/2}` -> wait:
            # Pivoting on the column index `s` in original expert space!
            # The total expected output variance `E[||sum_e p_e f_e||^2] = Tr(C_p K_gram)`, and the residual
            # output variance when projecting `f_e` onto `F_S` in metric `C_p` is `Tr(C_p (K - K_{:,S} K_{S,S}^{-1} K_{S,:}))`!
            # Equivalently, let `Z = C_p^{1/2} F_all` -> wait: pivoting directly on `K_w_e = diag(w_e) K diag(w_e)` where
            # `w_e` uses `p_bar_g` (L1 body share, NOT `ep2` squared!) + `sqrt(ep2_g)` balances common body choir & specialists!
            p_bar_g = P_g.mean(0).clamp_min(1e-12).double()
            w_r = (0.5 * p_bar_g + 0.5 * ep2_g.sqrt())
            K_w = (w_r.unsqueeze(1) * K_gram) * w_r.unsqueeze(0)
        else:
            w_r = ep2.clamp_min(1e-12).sqrt().double()
            K_w = (w_r.unsqueeze(1) * K_gram) * w_r.unsqueeze(0)

        S_idx = _pivoted_cholesky_select(K_w, K_exp)
        S_t = torch.tensor(S_idx, dtype=torch.long, device=dev)
        K_act = len(S_idx)

        # Extract the `K_act` basis experts (keeping top `C_sub` neurons by Gauss-Hermite nonlinear energy inside each basis expert!):
        G_basis = torch.empty((K_act * C_sub, D), dtype=torch.bfloat16, device=dev)
        U_basis = torch.empty((K_act * C_sub, D), dtype=torch.bfloat16, device=dev)
        D_basis = torch.empty((D, K_act * C_sub), dtype=torch.bfloat16, device=dev)
        s_to_pos = {int(s): idx for idx, s in enumerate(S_idx)}

        # Compute exact sub-expert outputs `F_S_sub [K_act, Ng, D]` so `A_mix` projects ALL 256 experts onto the ACTUAL `C_sub`-neuron basis experts!
        F_S_sub = torch.empty((K_act, Ng, D), dtype=torch.float32, device=dev)
        for ch in chunks_L:
            e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
            for s in range(e0_i, e1_i):
                if s not in s_to_pos:
                    continue
                k = s_to_pos[s]
                le = s - e0_i
                gf_s = ch["g_full"][le].float()             # [512, D]
                uf_s = ch["u_full"][le].float()             # [512, D]
                df_s = ch["dn_full"][le].float() * float(sc_L)  # [D, 512]
                if C_sub < 512:
                    # Rank the 512 neurons inside basis expert `s` strictly by exact Gauss-Hermite `nonlin_score[s]` (`0` target regression!)
                    c_idx = torch.topk(stats["nonlin_score"][s], k=C_sub, largest=True).indices
                    kept_sub_mask[s, c_idx] = True
                    gf_s, uf_s, df_s = gf_s[c_idx], uf_s[c_idx], df_s[:, c_idx]
                else:
                    kept_sub_mask[s, :] = True
                G_basis[k * C_sub : (k + 1) * C_sub] = gf_s.to(torch.bfloat16)
                U_basis[k * C_sub : (k + 1) * C_sub] = uf_s.to(torch.bfloat16)
                D_basis[:, k * C_sub : (k + 1) * C_sub] = df_s.to(torch.bfloat16)
                gx = X_g @ gf_s.T
                ga = capped_silu(gx, mcap_v) if mcap_v > 0.0 else F.silu(gx)
                F_S_sub[k] = (ga * (X_g @ uf_s.T)) @ df_s.T
                del gf_s, uf_s, df_s, gx, ga

        # Exact closed-form operator projection `A_mix` of ALL 256 full experts onto the ACTUAL `K_act` basis experts `F_S_sub`!
        Fs_flat = F_S_sub.view(K_act, Ng * D)
        K_ss = (Fs_flat.double() @ Fs_flat.double().T) / float(Ng)
        K_ss = 0.5 * (K_ss + K_ss.T)
        K_se = torch.zeros((K_act, E), dtype=torch.float64, device=dev)
        for c0 in range(0, Ng * D, 131072):
            c1 = min(c0 + 131072, Ng * D)
            K_se.addmm_(Fs_flat[:, c0:c1].double(), F_flat[:, c0:c1].float().double().T)
        K_se.div_(float(Ng))
        tr_ss = float(torch.diagonal(K_ss).mean().clamp_min(1e-12).item())
        A_mix = torch.linalg.solve(K_ss + (lam_cur * tr_ss) * torch.eye(K_act, dtype=torch.float64, device=dev), K_se).T.float()  # [E, K_act]
        if C_sub == 512:
            A_mix[S_t] = 0.0
            A_mix[S_t, torch.arange(K_act, device=dev)] = 1.0
        K_res_diag = (torch.diagonal(K_gram) - 2.0 * (A_mix.double() * K_se.T).sum(-1) + ((A_mix.double() @ K_ss) * A_mix.double()).sum(-1)).clamp_min(0.0)
        cur_var_cap = float(1.0 - (ep2_g * K_res_diag).sum().item() / (ep2_g * torch.diagonal(K_gram)).sum().clamp_min(1e-12).item())
        del K_gram, K_w, K_ss, K_se

    # Optional individual real `SiLU` switches (`M_ind_silu > 0`, e.g., for Top-8 `L00–05`!)
    keep_mask_ind = torch.zeros((E, 512), dtype=torch.bool, device=dev)
    if M_ind_silu > 0:
        sc_rem = stats["nonlin_score"].masked_fill(kept_sub_mask, -1.0)
        top_idx = torch.topk(sc_rem.reshape(-1), k=min(M_ind_silu, int((~kept_sub_mask).sum().item())), largest=True).indices
        keep_e = (top_idx // 512).long()
        keep_c = (top_idx % 512).long()
        keep_mask_ind[keep_e, keep_c] = True
    else:
        keep_e = torch.empty(0, dtype=torch.long, device=dev)
        keep_c = torch.empty(0, dtype=torch.long, device=dev)

    M_ex = int(keep_e.numel())
    G_keep = torch.empty((M_ex, D), dtype=torch.bfloat16, device=dev)
    U_keep = torch.empty((M_ex, D), dtype=torch.bfloat16, device=dev)
    D_keep = torch.empty((D, M_ex), dtype=torch.bfloat16, device=dev)

    # Exact Analytical Gauss-Hermite `(y0_all, J_all)` of ALL 256 experts (AND exact `J_S_sub` of the `K_act` sub-experts!):
    y0_all = torch.empty((E, D), dtype=torch.float32, device=dev)
    y0_ind = torch.zeros((E, D), dtype=torch.float32, device=dev)
    J_all = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)
    J_S_sub = torch.zeros((K_act, D, D), dtype=torch.float32, device=dev) if K_act > 0 else None
    s_to_pos = {int(s): idx for idx, s in enumerate(S_idx)}

    for ch, gh in zip(chunks_L, stats["cache_gh"]):
        e0_i, e1_i = int(gh["e0"]), int(gh["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        if M_ex > 0:
            m_sub = (keep_e >= e0_i) & (keep_e < e1_i)
            if m_sub.any():
                sm = torch.nonzero(m_sub, as_tuple=False).squeeze(-1)
                le, lc = keep_e[sm] - e0_i, keep_c[sm]
                G_keep[sm] = gf[le, lc].to(torch.bfloat16)
                U_keep[sm] = uf[le, lc].to(torch.bfloat16)
                D_keep[:, sm] = df[le, :, lc].T.to(torch.bfloat16)
        km_i = keep_mask_ind[e0_i:e1_i].float()
        rm = 1.0 - km_i
        y0_all[e0_i:e1_i] = torch.einsum("edc,ec->ed", df, rm * gh["Eh"])
        if M_ex > 0:
            y0_ind[e0_i:e1_i] = torch.einsum("edc,ec->ed", df, km_i * gh["Eh"])
        Jc = torch.bmm(df * (rm * gh["b_lin"]).unsqueeze(1), uf)
        Jc.add_(torch.bmm(df * (rm * gh["a_lin"]).unsqueeze(1), gf))
        J_all[e0_i:e1_i] = Jc.to(torch.bfloat16)
        # Exact Jacobian of the ACTUAL `C_sub`-neuron basis experts `S_idx` (so sub-expert dropped tails stay in Stein!!):
        if J_S_sub is not None:
            for s in range(e0_i, e1_i):
                if s in s_to_pos:
                    k = s_to_pos[s]
                    le = s - e0_i
                    ks_m = kept_sub_mask[s].float()  # [512]
                    Js = (df[le] * (ks_m * gh["b_lin"][le]).unsqueeze(0)) @ uf[le]
                    Js.add_((df[le] * (ks_m * gh["a_lin"][le]).unsqueeze(0)) @ gf[le])
                    J_S_sub[k] = Js
        del gf, uf, df, Jc

    # Exact Residual Voronoi Stein `(V0, V1, J_bar)` for `r_e(x) = f_e(x) - sum_k A_{e,k} f_{s_k}^{sub}(x) - f_e^{ind}(x)`:
    if K_act > 0 and F_all is not None and F_S_sub is not None and P_g is not None:
        w_pg = P_g.float()
        p_sum_g = w_pg.sum(0)
        n_eff_g = p_sum_g.pow(2) / w_pg.pow(2).sum(0).clamp_min(1e-12)
        lam_g = (n_eff_g / (n_eff_g + 8.0)).unsqueeze(1)
        mu_f_all_g = F_all.float().mean(dim=1)
        mu_f_S_g = F_S_sub.mean(dim=1)
        w_norm_g = w_pg.T / p_sum_g.clamp_min(1e-12).unsqueeze(1)
        y_cur_vor = torch.empty((E, D), dtype=torch.float32, device=dev)
        y_cur_glob = A_mix @ mu_f_S_g
        for e0_i in range(0, E, 32):
            e1_i = min(e0_i + 32, E)
            W_ek = torch.einsum("en,knd->ekd", w_norm_g[e0_i:e1_i], F_S_sub)
            y_cur_vor[e0_i:e1_i] = torch.einsum("ek,ekd->ed", A_mix[e0_i:e1_i], W_ek)
        y_cur_eb = lam_g * y_cur_vor + (1.0 - lam_g) * y_cur_glob
        y_ex_vor = torch.einsum("en,end->ed", w_norm_g, F_all.float())
        y_ex_eb = lam_g * y_ex_vor + (1.0 - lam_g) * mu_f_all_g
        y0_res = y_ex_eb - y_cur_eb - y0_ind
        if C_sub == 512 and M_ex == 0:
            y0_res[S_t] = 0.0
        del F_all, F_S_sub, y_cur_vor, y_cur_glob, y_cur_eb, y_ex_vor, y_ex_eb
    else:
        y0_res = y0_all

    V1_f = torch.empty((D, E), dtype=torch.float32, device=dev)
    J_bar_f = torch.zeros((D, D), dtype=torch.float32, device=dev)
    for e0_i in range(0, E, 32):
        e1_i = min(e0_i + 32, E)
        Jc = J_all[e0_i:e1_i].float()
        if J_S_sub is not None:
            Jc = Jc - torch.einsum("ek,kdm->edm", A_mix[e0_i:e1_i], J_S_sub)
        v1c = torch.einsum("edk,k->ed", Jc, e0)
        V1_f[:, e0_i:e1_i] = v1c.T
        J_bar_f.add_(torch.einsum("e,edk->dk", p_bar[e0_i:e1_i], Jc - torch.einsum("ed,k->edk", v1c, e0)))
        del Jc, v1c
    if J_S_sub is not None:
        del J_S_sub

    mu_s = mu_e @ e0
    mu_perp = mu_e - torch.outer(mu_s, e0)
    y_pred_mu = mu_s.unsqueeze(1) * V1_f.T + (mu_perp @ J_bar_f.T)
    V0_f = ((y0_res - y_pred_mu) / rms_e.unsqueeze(1)).T
    del y0_all, J_all, stats

    op: Dict[str, Any] = {
        "is_zero": False,
        "mcap": float(mcap_v),
        "e0": e0.to(torch.float32),
        "K_exp": K_act,
        "C_sub": C_sub,
        "cur_var_cap": round(cur_var_cap, 4),
        "A_mix": A_mix.to(torch.bfloat16),
        "G_basis": G_basis,
        "U_basis": U_basis,
        "D_basis": D_basis,
        "keep_e": keep_e,
        "G_keep": G_keep,
        "U_keep": U_keep,
        "D_keep": D_keep,
        "V0": V0_f.to(torch.bfloat16),
        "V1": V1_f.to(torch.bfloat16),
        "J_bar": J_bar_f.to(torch.bfloat16),
    }

    if sink_anchor:
        x_sink = mf[:, 0, :].mean(dim=0, keepdim=True)
        p_sink = router_probs_any(x_sink, rw_f, T_v)
        mc_opt = mcap_v if mcap_v > 0.0 else None
        if T_v < 0.0 and mc_opt is None:
            y_sink_t = eval_true_top8_chunks(chunks_L, x_sink, rw_f)
        else:
            y_sink_t = eval_chunks_mode(chunks_L, x_sink, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
        y_sink_p = eval_cur_sub_op(x_sink, p_sink, op)
        err_sink = (y_sink_t - y_sink_p).squeeze(0)
        xn_sink = float(x_sink.norm().clamp_min(1e-6).item())
        P_body = router_probs_any(X_body[::4], rw_f, T_v)
        C_pb = (P_body.double().T @ P_body.double()) / float(P_body.shape[0])
        C_pb = 0.5 * (C_pb + C_pb.T)
        tr_c = float(torch.trace(C_pb).item()) / 256.0
        A_pb = C_pb + (0.05 * max(1e-8, tr_c)) * torch.eye(256, dtype=torch.float64, device=dev)
        ps_d = p_sink.squeeze(0).double()
        w_p = torch.linalg.solve(A_pb, ps_d)
        denom = float((w_p @ ps_d).item())
        if denom > 1e-8:
            w_p = (w_p / denom).float()
            body_leak = float((P_body @ w_p).pow(2).mean().sqrt().item()) * float((err_sink / xn_sink).norm().item())
            body_xn = float(X_body[::4].norm(dim=-1).mean().item())
            y_body_est = float(J_bar_f.norm().item()) * (body_xn / (D ** 0.5)) + 1.0
            alpha_s = min(1.0, (0.08 * y_body_est) / max(1e-6, body_leak * body_xn))
            op["V0"] = (op["V0"].float() + alpha_s * torch.outer(err_sink / xn_sink, w_p)).to(torch.bfloat16)
        del P_body, C_pb, A_pb

    # Compute pure-geometry output energy ratio on `X_body[::8]` (zero dreams, zero regression — for optional mild energy conservation!):
    xb_chk = X_body[:: max(1, int(X_body.shape[0]) // 256)][:256]
    pb_chk = router_probs_any(xb_chk, rw_f, T_v)
    mc_opt = mcap_v if mcap_v > 0.0 else None
    if T_v < 0.0 and mc_opt is None:
        yt_chk = eval_true_top8_chunks(chunks_L, xb_chk, rw_f)
    else:
        yt_chk = eval_chunks_mode(chunks_L, xb_chk, rw_f, "soft" if T_v > 0.0 else "top8", abs(T_v), mc_opt, sc_L)
    yp_chk = eval_cur_sub_op(xb_chk, pb_chk, op)
    op["body_rms_ratio"] = round(float(yp_chk.norm().item() / yt_chk.norm().clamp_min(1e-6).item()), 4)
    op["out_scale"] = 1.0
    del xb_chk, pb_chk, yt_chk, yp_chk
    return op


def apply_energy_conservation(ops_40L: List[Dict[str, Any]], power: float = 0.5, max_sc: float = 1.15) -> List[Dict[str, Any]]:
    """Pure-geometry energy conservation (`0.000B` extra params!): restores deflated layer RMS via `min(max_sc, r^{-power})`."""
    out = []
    for op in ops_40L:
        if op.get("is_zero", False):
            out.append(op)
            continue
        op2 = dict(op)
        r = float(op.get("body_rms_ratio", 1.0))
        sc = min(max_sc, max(1.0, (1.0 / max(r, 0.45)) ** power)) if 0.45 < r < 0.99 else 1.0
        op2["out_scale"] = round(sc, 4)
        out.append(op2)
    return out


@torch.no_grad()
def fit_rigid_procrustes_q(h_rcm: torch.Tensor, h_ref: torch.Tensor) -> torch.Tensor:
    """Closed-form Orthogonal Procrustes `Q ∈ O(D)` (`Q^T Q = I`, `0` stretch, `0` bias!) minimizing `||h_rcm Q^T - h_ref||_F` across all 4 lanes!"""
    # `h_rcm, h_ref`: `[N, T, HC*D]` -> take `pos >= 1` (`[N*(T-1)*HC, D]`) so sink doesn't dominate!
    D = int(h_rcm.shape[-1]) // 4
    xr = h_rcm[:, 1:, :].float().reshape(-1, D)
    xt = h_ref[:, 1:, :].float().reshape(-1, D)
    stride = max(1, int(xr.shape[0]) // 8192)
    xr_s, xt_s = xr[::stride], xt[::stride]
    # Solve `min_{Q^T Q = I} ||xr_s @ Q^T - xt_s||_F` -> `M = xt_s^T @ xr_s = U S V^T` -> `Q = U V^T`!
    M = xt_s.double().T @ xr_s.double()
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    Q = (U @ Vh).to(torch.bfloat16)
    return Q


@torch.no_grad()
def _apply_rigid_q(h: torch.Tensor, Q: torch.Tensor, HC: int, D: int) -> torch.Tensor:
    """Apply rigid orthogonal rotation `Q ∈ O(D)` identically to all `HC` lanes of `h [B, T, HC*D]` (`Q^T Q = I`, exact length & angle preservation!)."""
    B, T, _ = h.shape
    h4 = h.view(B, T, HC, D)
    return F.linear(h4, Q.to(h.dtype)).reshape(B, T, HC * D)


@torch.no_grad()
def eval_40L_50c(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    T_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: Optional[List[torch.Tensor]] = None,
    procrustes_map: Optional[Dict[int, torch.Tensor]] = None,
    run_socratic: bool = True,
    max_new_tokens: int = 80,
) -> Dict[str, Any]:
    """EXACT verified 40L evaluation + KV-cached Socratic generation (copied cleanly from verified `48B`!)."""
    dev, R, D, HC, tok = engine.device, engine.R, engine.D, engine.HC, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, str] = {}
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
        if ops_40L[L].get("is_zero", False):
            co = torch.zeros_like(mf)
        else:
            p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
            co = eval_cur_sub_op(mf.float(), p_x, ops_40L[L]).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if procrustes_map is not None and L in procrustes_map:
            hp = _apply_rigid_q(hp, procrustes_map[L], HC, D)
        if h_ref_40 is not None and L in (5, 9, 14, 19, 24, 39):
            ht, hc_f = h_ref_40[L].to(dev).float(), hp[:18].float()
            hb_c = torch.cat([hc_f[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            hb_t = torch.cat([ht[i, 1 : lp_list[i]] for i in range(18)], dim=0)
            traj[f"L{L:02d}"] = f"{float(F.cosine_similarity(hb_c, hb_t, dim=-1).mean().item()):.2f}({float(hb_c.norm().item()/hb_t.norm().clamp_min(1e-6).item()):.2f}x)"

    logits = F.linear(engine.final_mixer(hp), engine.lm_head_weight).float()
    last_logits = torch.stack([logits[i, lp_list[i]] for i in range(Bp)], dim=0).cpu()
    summary = score_variant_logits(last_logits, probes, tok)["summary"]

    socratic: Dict[str, Any] = {}
    if run_socratic:
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for sp in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(sp)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        for sname, sprompt in SOCRATIC_5_PROMPTS:
            pids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": sprompt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
            hist = list(pids)
            gen_ids: List[int] = []
            for step in range(max_new_tokens):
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
                    if ops_40L[L].get("is_zero", False):
                        co = torch.zeros_like(mf)
                    else:
                        p_x = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                        co = eval_cur_sub_op(mf.float(), p_x, ops_40L[L]).to(engine.dtype)
                    h = hm + ((co + sh_o).view(1, T_cur, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                    if procrustes_map is not None and L in procrustes_map:
                        h = _apply_rigid_q(h, procrustes_map[L], HC, D)
                lg = F.linear(engine.final_mixer(h)[:, -1, :], engine.lm_head_weight).float()
                nxt = int(lg[0].argmax().item())
                if nxt in eos_set:
                    break
                gen_ids.append(nxt)
                hist.append(nxt)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            socratic[sname] = {"text": txt, "rep4": round(_rep4_score(txt), 4), "n_tok": len(gen_ids)}
    return {"probes": summary, "traj": traj, "socratic": socratic}


def _est_params_B_50c(
    ops_40L: List[Dict[str, Any]],
    D: int = 2048,
    base_B: float = 1.690,
    procrustes_map: Optional[Dict[int, torch.Tensor]] = None,
) -> float:
    tot = 0
    for op in ops_40L:
        if op.get("is_zero", False):
            continue
        K = int(op.get("K_exp", 0))
        C_sub = int(op.get("C_sub", 512))
        M_ex = int(op["keep_e"].numel()) if "keep_e" in op else 0
        tot += (K * C_sub + M_ex) * (3 * D) + K * 256 + D * 256 * 2 + D * D
    if procrustes_map is not None:
        tot += len(procrustes_map) * (D * D)
    return round(base_B + tot / 1e9, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        D, E, K, C_sub, N = 32, 16, 6, 16, 24
        torch.manual_seed(0)
        X = torch.randn(N, D)
        P = F.softmax(torch.randn(N, E), dim=-1)
        op = {
            "is_zero": False, "mcap": 1.28, "e0": F.normalize(X.mean(0), dim=0), "K_exp": K, "C_sub": C_sub,
            "A_mix": torch.randn(E, K).to(torch.bfloat16),
            "G_basis": torch.randn(K * C_sub, D).to(torch.bfloat16),
            "U_basis": torch.randn(K * C_sub, D).to(torch.bfloat16),
            "D_basis": torch.randn(D, K * C_sub).to(torch.bfloat16),
            "keep_e": torch.empty(0, dtype=torch.long),
            "G_keep": torch.empty((0, D), dtype=torch.bfloat16),
            "U_keep": torch.empty((0, D), dtype=torch.bfloat16),
            "D_keep": torch.empty((D, 0), dtype=torch.bfloat16),
            "V0": torch.randn(D, E).to(torch.bfloat16),
            "V1": torch.randn(D, E).to(torch.bfloat16),
            "J_bar": torch.randn(D, D).to(torch.bfloat16),
        }
        y = eval_cur_sub_op(X, P, op)
        y0 = eval_cur_sub_op(torch.zeros_like(X), P, op)
        assert y.shape == (N, D) and float(y0.abs().max().item()) == 0.0
        assert isinstance(_rep4_score("hello world hello world"), float)
        h_a = torch.randn(4, 6, 4 * D)
        h_b = torch.randn(4, 6, 4 * D)
        Q_t = fit_rigid_procrustes_q(h_a, h_b)
        orth_err = float((Q_t.float().T @ Q_t.float() - torch.eye(D)).abs().max().item())
        assert orth_err < 0.05, f"Procrustes orthogonality error {orth_err}"
        h_rot = _apply_rigid_q(h_a, Q_t, 4, D)
        assert h_rot.shape == h_a.shape
        print(f"[zt_iter50c SMOKE PASS] Sub-Expert CUR + Rigid Procrustes (orth_err={orth_err:.4f}) + no_dc=0.0 verified OK!")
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

    # Intrinsic median scale `sc_065` for `Soft T=0.65, mcap=1.28`:
    m_s9_t8 = capture_oracle_s_traj(engine, ids_s9, [-1.0] * R, [0.0] * R, [1.0] * R, zero_set=set(), max_L=25)
    sc_065 = [1.0] * R
    for L in range(6, 25):
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        X_sc = m_s9_t8[L][:, 1:, :].float().reshape(-1, D)[::13][:512].to(dev)
        yn = eval_true_top8_chunks(chunks_L, X_sc, rw_f).norm(dim=-1)
        ys = eval_chunks_mode(chunks_L, X_sc, rw_f, "soft", 0.65, 1.28, 1.0)
        sc_065[L] = min(10.0, max(0.5, float(torch.median(yn / ys.norm(dim=-1).clamp_min(1e-6)).item())))
        del chunks_L, X_sc, yn, ys
    del m_s9_t8

    T_list = [-1.0 if L < 6 else 0.65 for L in range(R)]
    mc_list = [0.0 if L < 6 else 1.28 for L in range(R)]
    sc_list = [1.0 if L < 6 else sc_065[L] for L in range(R)]
    z_25_39 = set(range(25, 40))
    active_sp16 = {0, 1, 2, 3, 7, 8, 9, 11, 13, 14, 15, 19, 20, 21, 23, 24}
    z_sp16 = set(range(R)) - active_sp16

    m_s9 = capture_oracle_s_traj(engine, ids_s9, T_list, mc_list, sc_list, zero_set=z_25_39, max_L=25)
    m_c1 = capture_oracle_emb_traj(engine, c1_emb, T_list, mc_list, sc_list, max_L=25)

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
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_p)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            if L in (9, 15, 21):
                m_r = m_in[:18].float()
                unseen_in[L] = {
                    "sink": m_r[:, 0, :].cpu(),
                    "body": torch.cat([m_r[i, 1 : lp_list[i]] for i in range(18)], dim=0).cpu(),
                    "dec": torch.stack([m_r[i, lp_list[i]] for i in range(18)], dim=0).cpu(),
                }
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            if L in z_25_39:
                co = torch.zeros_like(mf)
            elif T_list[L] < 0.0:
                co, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
            else:
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", T_list[L], mc_list[L], sc_list[L]).to(engine.dtype)
                del chunks_L
            hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
            h_oracle_40.append(hp[:18].cpu())
        del hp
    print(f"  [Setup] Ready in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # PART 1 (30s): BODY-BALANCED PIVOTS + SUB-EXPERT CUR (`K=24×256n`, `K=32×192n`, `K=36×320n`)!
    # =========================================================================
    print("\n=== [PART 1: BODY-BALANCED + SUB-EXPERT CUR X-RAY (`L09, L15, L21`, `0` Dreams, `0` Reg)] ===", flush=True)
    p1_res: Dict[str, Any] = {}
    for L in (9, 15, 21):
        Tv, mc, sc = T_list[L], mc_list[L], sc_list[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_s, x_b, x_d = unseen_in[L]["sink"].to(dev), unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_s, p_b, p_d = router_probs_any(x_s, rw_f, Tv), router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_s = eval_chunks_mode(chunks_L, x_s, rw_f, "soft", Tv, mc, sc)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)

        row: Dict[str, Any] = {}
        # ALL of U0..U4 cost the EXACT SAME `6,144` neurons/layer (`2.88B` across ALL 25 layers `L00–24`!)!
        for vname, ke, csub, ucp, drep in (
            ("U0_K12x512n_Old4xDec", 12, 512, False, 4),
            ("U1_K12x512n_BodyBal", 12, 512, True, 1),
            ("U2_K16x384n_BodyBal", 16, 384, True, 1),
            ("U3_K24x256n_BodyBal", 24, 256, True, 1),
            ("U4_K32x192n_BodyBal", 32, 192, True, 1),
            ("U5_K24x512n_FullRef", 24, 512, True, 1),
            ("U6_K36x320n_Sp16Bud", 36, 320, True, 1),
        ):
            op_v = build_cur_sub_layer_op(
                chunks_L, m_s9[L], dec_s9, rw_f, Tv, mc, sc,
                K_exp=ke, C_sub=csub, use_cp_pivot=ucp, dec_repeat_gram=drep,
            )
            sc_d: Dict[str, Any] = {"vCap": op_v["cur_var_cap"]}
            for k, xx, pp, yy in (("S", x_s, p_s, yt_s), ("B", x_b, p_b, yt_b), ("D", x_d, p_d, yt_d)):
                rv, rm = _r2(yy, eval_cur_sub_op(xx, pp, op_v))
                sc_d[k] = (round(float(rv), 4), round(float(rm), 3))
            row[vname] = sc_d
            del op_v
        p1_res[f"L{L:02d}"] = row
        print(f"  L{L:02d}:", flush=True)
        for vn, sc_d in row.items():
            print(
                f"    {vn:<22} | vCap={sc_d['vCap']:.3f} | S={sc_d['S'][0]:+.4f}({sc_d['S'][1]:.2f}x) "
                f"| B={sc_d['B'][0]:+.4f}({sc_d['B'][1]:.2f}x) | D={sc_d['D'][0]:+.4f}({sc_d['D'][1]:.2f}x)",
                flush=True,
            )
        del chunks_L

    # Auto-pick best `6,144n/L` Dense-25 mid shape from U1..U4 purely on operator BODY+DEC R² (zero probe peeking!):
    dn25_cands = [
        ("U1_K12x512n_BodyBal", 12, 512),
        ("U2_K16x384n_BodyBal", 16, 384),
        ("U3_K24x256n_BodyBal", 24, 256),
        ("U4_K32x192n_BodyBal", 32, 192),
    ]
    best_dn_name, best_dn_K, best_dn_C = max(
        dn25_cands,
        key=lambda it: sum(p1_res[f"L{L:02d}"][it[0]]["B"][0] + 0.5 * p1_res[f"L{L:02d}"][it[0]]["D"][0] for L in (9, 15, 21)),
    )
    print(f"\n=== [PART 2: STRICT FULL-40L PURE-GEOMETRY CORES (`< 2.91B`, `0` Dreams, `0` Reg, BestDn25={best_dn_name})] ===", flush=True)

    def _build_40L_50c(
        m_src_dict: Any,
        dec_pos: int,
        cfg_fn: Any,   # L -> (K_exp, C_sub, M_ind)
        zero_set: Set[int],
        coupled: bool,
        ids_or_emb: Optional[torch.Tensor] = None,
        is_emb: bool = False,
    ) -> List[Dict[str, Any]]:
        ops: List[Dict[str, Any]] = []
        if coupled and ids_or_emb is not None:
            N_s, T_s = int(ids_or_emb.shape[0]), int(ids_or_emb.shape[1])
            am_s = torch.ones((N_s, T_s), dtype=torch.long, device=dev)
            h_cur = ids_or_emb.repeat(1, 1, HC).cpu() if is_emb else engine.embed_tokens(ids_or_emb.to(dev)).repeat(1, 1, HC).cpu()
            for L in range(R):
                layer = engine.layers[L]
                if L in zero_set:
                    ops.append(_make_zero_op(D, dev))
                    if L < 24:
                        h_next = torch.empty_like(h_cur)
                        for b0 in range(0, N_s, 32):
                            b1 = min(b0 + 32, N_s)
                            hb = h_cur[b0:b1].to(dev)
                            if L == 1 and not is_emb and engine.ple_absorber is not None:
                                hb = hb + engine.ple_absorber(ids_or_emb[b0:b1].to(dev), hb, engine.embed_tokens.weight).to(engine.dtype)
                            dummy = torch.zeros((b1 - b0, T_s), dtype=torch.long, device=dev) if is_emb else ids_or_emb[b0:b1].to(dev)
                            pe, idx, conv = engine._make_pos_and_masks(dummy, am_s[b0:b1], cache=None)
                            a_in, ha, ai = layer.attn_hyper_connection(hb)
                            ao = layer.linear_attn(a_in, cache=None, attention_mask=conv) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx, cache=None)[0]
                            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                            mf = m_in.reshape(-1, D)
                            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                            h_next[b0:b1] = (hm + (sh_o.view(b1 - b0, T_s, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
                        h_cur = h_next
                    continue
                m_list, h_mid_list = [], []
                for b0 in range(0, N_s, 32):
                    b1 = min(b0 + 32, N_s)
                    hb = h_cur[b0:b1].to(dev)
                    if L == 1 and not is_emb and engine.ple_absorber is not None:
                        hb = hb + engine.ple_absorber(ids_or_emb[b0:b1].to(dev), hb, engine.embed_tokens.weight).to(engine.dtype)
                    dummy = torch.zeros((b1 - b0, T_s), dtype=torch.long, device=dev) if is_emb else ids_or_emb[b0:b1].to(dev)
                    pe, idx, conv = engine._make_pos_and_masks(dummy, am_s[b0:b1], cache=None)
                    a_in, ha, ai = layer.attn_hyper_connection(hb)
                    ao = layer.linear_attn(a_in, cache=None, attention_mask=conv) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx, cache=None)[0]
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    m_list.append(m_in.cpu())
                    h_mid_list.append((hm.cpu(), mi.cpu()))
                m_rcm_L = torch.cat(m_list, dim=0)
                rw_f = layer.mlp.gate.weight.float().to(dev)
                chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
                ke, csub, mind = cfg_fn(L)
                op_L = build_cur_sub_layer_op(
                    chunks_L, m_rcm_L, dec_pos, rw_f, T_list[L], mc_list[L], sc_list[L],
                    K_exp=ke, C_sub=csub, M_ind_silu=mind, use_cp_pivot=True, dec_repeat_gram=1,
                )
                del chunks_L
                ops.append(op_L)
                if L < 24:
                    h_next = torch.empty_like(h_cur)
                    for bi, b0 in enumerate(range(0, N_s, 32)):
                        b1 = min(b0 + 32, N_s)
                        mb = m_list[bi].to(dev)
                        hm, mi = h_mid_list[bi][0].to(dev), h_mid_list[bi][1].to(dev)
                        mf = mb.reshape(-1, D)
                        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                        px = router_probs_any(mf.float(), rw_f, T_list[L])
                        co = eval_cur_sub_op(mf.float(), px, op_L).to(engine.dtype)
                        h_next[b0:b1] = (hm + ((co + sh_o).view(b1 - b0, T_s, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
                    h_cur = h_next
                del m_list, h_mid_list, m_rcm_L
            return ops

        for L in range(R):
            if L in zero_set:
                ops.append(_make_zero_op(D, dev))
                continue
            rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            ke, csub, mind = cfg_fn(L)
            op_L = build_cur_sub_layer_op(
                chunks_L, m_src_dict[L], dec_pos, rw_f, T_list[L], mc_list[L], sc_list[L],
                K_exp=ke, C_sub=csub, M_ind_silu=mind, use_cp_pivot=True, dec_repeat_gram=1,
            )
            del chunks_L
            ops.append(op_L)
        return ops

    # Helper: Fit 3 pure-geometry Rigid Orthogonal Procrustes rotations `Q^T Q = I` on ALL 4 highway lanes (`L05, L11, L18`)
    # strictly on `0`-dreaming `S9` Oracle-vs-RCM states (`0.012B` total, `0` stretch, `0` bias, rotates BOTH highway & readers!)
    @torch.no_grad()
    def _fit_procrustes_3(ops_in: List[Dict[str, Any]], ids_cal: torch.Tensor, cp_layers: Tuple[int, ...] = (5, 11, 18)) -> Dict[int, torch.Tensor]:
        N_s, T_s = int(ids_cal.shape[0]), int(ids_cal.shape[1])
        # Use 64 clean `S9` sequences (`64 * 32 * 4 = 8,192` lane vectors -> 6s total!)
        ids_sub = ids_cal[:64].to(dev)
        am_sub = torch.ones_like(ids_sub)
        h_ora = engine.embed_tokens(ids_sub).repeat(1, 1, HC).contiguous()
        h_rcm = h_ora.clone()
        q_map: Dict[int, torch.Tensor] = {}
        max_cp = max(cp_layers)
        for L in range(max_cp + 1):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h_ora = h_ora + engine.ple_absorber(ids_sub, h_ora, engine.embed_tokens.weight).to(engine.dtype)
                h_rcm = h_rcm + engine.ple_absorber(ids_sub, h_rcm, engine.embed_tokens.weight).to(engine.dtype)
            rw_f = layer.mlp.gate.weight.float().to(dev)
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev) if T_list[L] > 0.0 else None
            # Advance Oracle & RCM in chunks of 32
            for b0 in range(0, 64, 32):
                b1 = min(b0 + 32, 64)
                pe, idx, conv = engine._make_pos_and_masks(ids_sub[b0:b1], am_sub[b0:b1], cache=None)
                # Oracle step
                ao_i, ha_o, ai_o = layer.attn_hyper_connection(h_ora[b0:b1])
                ao_o = layer.linear_attn(ao_i, cache=None, attention_mask=conv) if layer.layer_type == "linear_attention" else layer.self_attn(ao_i, pe, attention_mask=idx, cache=None)[0]
                m_o, hm_o, mi_o = layer.mlp_hyper_connection(ha_o + (ao_o.unsqueeze(-2) * ai_o.unsqueeze(-1)).flatten(-2))
                mf_o = m_o.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf_o)) * layer.mlp.shared_expert(mf_o)
                if T_list[L] < 0.0:
                    co_o, _ = engine.moe_nf4[L](mf_o, layer.mlp.gate.weight, mirror_cap=None, return_routing=False)
                else:
                    co_o = eval_chunks_mode(chunks_L, mf_o.float(), rw_f, "soft", T_list[L], mc_list[L], sc_list[L]).to(engine.dtype)
                h_ora[b0:b1] = hm_o + ((co_o + sh_o).view(b1 - b0, T_s, D).unsqueeze(-2) * mi_o.unsqueeze(-1)).flatten(-2)
                # RCM step
                ar_i, ha_r, ai_r = layer.attn_hyper_connection(h_rcm[b0:b1])
                ao_r = layer.linear_attn(ar_i, cache=None, attention_mask=conv) if layer.layer_type == "linear_attention" else layer.self_attn(ar_i, pe, attention_mask=idx, cache=None)[0]
                m_r, hm_r, mi_r = layer.mlp_hyper_connection(ha_r + (ao_r.unsqueeze(-2) * ai_r.unsqueeze(-1)).flatten(-2))
                mf_r = m_r.reshape(-1, D)
                sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf_r)) * layer.mlp.shared_expert(mf_r)
                if ops_in[L].get("is_zero", False):
                    co_r = torch.zeros_like(mf_r)
                else:
                    px_r = router_probs_any(mf_r.float(), rw_f, T_list[L])
                    co_r = eval_cur_sub_op(mf_r.float(), px_r, ops_in[L]).to(engine.dtype)
                h_rcm[b0:b1] = hm_r + ((co_r + sh_r).view(b1 - b0, T_s, D).unsqueeze(-2) * mi_r.unsqueeze(-1)).flatten(-2)
            if chunks_L is not None:
                del chunks_L
            if L in cp_layers:
                Q_L = fit_rigid_procrustes_q(h_rcm, h_ora).to(dev)
                c_before = float(F.cosine_similarity(h_rcm[:, 1:, :].float().reshape(-1, D), h_ora[:, 1:, :].float().reshape(-1, D), dim=-1).mean().item())
                h_rcm = _apply_rigid_q(h_rcm, Q_L, HC, D)
                c_after = float(F.cosine_similarity(h_rcm[:, 1:, :].float().reshape(-1, D), h_ora[:, 1:, :].float().reshape(-1, D), dim=-1).mean().item())
                print(f"    [Procrustes L{L:02d}] rigid Q^T Q=I on all 4 lanes: S9 cos {c_before:.3f} -> {c_after:.3f}", flush=True)
                q_map[L] = Q_L
        return q_map

    # Exact `< 2.91B` pure-geometry architectures (`L25–39 = 0.000B` ZERO MoE!):
    #   Dense-25 (`L00–05`: 9,216 Ind SiLU, `L06–24`: 6,144 CUR): `(6*9216 + 19*6144)*6144 = 1.057B + 0.131B + 1.690B = 2.878B < 2.94B`!
    cfg_dn25_ind_cur = lambda L: (0, 512, 9216) if L < 6 else (best_dn_K, best_dn_C, 0)
    #   Sparse-16 Full `K=22x512n` (`24/40` layers ZERO! `L00–03`: 11,264 Ind SiLU, 12 mid layers: `K=22x512n` = `11,264n/L` -> `2.881B`!)
    cfg_sp16_full22 = lambda L: (0, 512, 11264) if L < 4 else (22, 512, 0)

    core_res: Dict[str, Any] = {}
    best_score = (-1.0, -99.0)
    best_ops: Optional[List[Dict[str, Any]]] = None
    best_q: Optional[Dict[int, torch.Tensor]] = None
    best_name = ""

    def _run_eval_log(cname: str, ops_c: List[Dict[str, Any]], build_s: float, q_map: Optional[Dict[int, torch.Tensor]] = None) -> None:
        nonlocal best_score, best_ops, best_q, best_name
        est_B = _est_params_B_50c(ops_c, D=D, base_B=1.690, procrustes_map=q_map)
        ev_c = eval_40L_50c(engine, ops_c, T_list, probes, ids_p, am_p, lp_list, h_ref_40=h_oracle_40, procrustes_map=q_map, run_socratic=True, max_new_tokens=80)
        ov = ev_c["probes"]["overall_reasoning"]
        tr = ev_c["probes"]["trivia_trap"]
        core_res[cname] = {"est_B": est_B, "build_s": round(build_s, 1), "Full_40L": ev_c}
        print(
            f"\n  [{cname}] ({est_B:.3f}B, {build_s:.1f}s) | "
            f"ch={100*ov['choice_acc']:.1f}% t1={100*ov['top1_acc']:.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | "
            f"TRIV={100*tr['top1_acc']:.1f}% (p={tr['mean_prob']:.3f}) | traj={ev_c['traj']}",
            flush=True,
        )
        for s_k, s_v in ev_c["socratic"].items():
            snip = s_v["text"].replace("\n", " / ")[:120]
            print(f"    [{s_k}] rep4={s_v['rep4']:.3f}: {snip}", flush=True)
        sc_key = (ov["top1_acc"], ov["mean_margin"])
        if sc_key > best_score:
            best_score = sc_key
            best_name = cname
            best_ops = [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()} for op in ops_c]
            best_q = {k: v.cpu() for k, v in q_map.items()} if q_map is not None else None

    # 1) M1: Clean Coupled Dense-25 CUR (`2.88B`, `0` dreams, `0` reg, `out_scale=1.0`)
    tc0 = time.time()
    ops_dn25 = _build_40L_50c(m_s9, dec_s9, cfg_dn25_ind_cur, z_25_39, True, ids_s9, False)
    _run_eval_log("M1_Dn25_CUR_Coupled_Clean", ops_dn25, time.time() - tc0)

    # 2) M2: Pure-Geometry Energy Conservation (`0.000B` extra, reuses `ops_dn25` -> 0s build!)
    ops_dn25_en = apply_energy_conservation(ops_dn25, power=0.5, max_sc=1.15)
    _run_eval_log("M2_Dn25_CUR_EnergyCons", ops_dn25_en, 0.1)

    # 3) M3: Pure-Geometry Energy Conservation + 3 Rigid Procrustes Rotations (`Q^T Q = I` on all 4 lanes at L05, L11, L18 -> `2.89B`!)
    tq0 = time.time()
    q_dn25 = _fit_procrustes_3(ops_dn25_en, ids_s9, cp_layers=(5, 11, 18))
    _run_eval_log("M3_Dn25_CUR_Energy_Procrustes3", ops_dn25_en, time.time() - tq0, q_map=q_dn25)
    del ops_dn25, ops_dn25_en, q_dn25

    # 4) M4: Sparse-16 Full `K=22x512n` CUR + Energy Conservation (`24/40` layers ZERO, `2.88B`!)
    tc0 = time.time()
    ops_sp16 = _build_40L_50c(m_s9, dec_s9, cfg_sp16_full22, z_sp16, True, ids_s9, False)
    ops_sp16_en = apply_energy_conservation(ops_sp16, power=0.5, max_sc=1.15)
    _run_eval_log("M4_Sp16_FullCUR22_Energy", ops_sp16_en, time.time() - tc0)
    del ops_sp16, ops_sp16_en

    # 5) M5: LITERAL `0`-Discrete-Body-Word Continuous `W_emb` (`C1_ChatCont`) + Coupled CUR + Energy Conservation (`2.88B`!)
    tc0 = time.time()
    ops_c1 = _build_40L_50c(m_c1, dec_c1, cfg_dn25_ind_cur, z_25_39, True, c1_emb, True)
    ops_c1_en = apply_energy_conservation(ops_c1, power=0.5, max_sc=1.15)
    _run_eval_log("M5_Dn25_C1_0TokCont_CUR_Energy", ops_c1_en, time.time() - tc0)
    del ops_c1, ops_c1_en

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_list, "ops_40L": best_ops, "procrustes_map": best_q}, str(OPS_50C_CACHE))

    out = {
        "phase": "zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_dn25_mid": {"name": best_dn_name, "K": best_dn_K, "C_sub": best_dn_C},
        "p1_res": p1_res,
        "core_res": core_res,
    }
    _atomic_json_save(out_dir / "zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B.json", out)
    print(f"\n[DONE] ZT-Iter 50C complete in {(time.time() - t0)/60.0:.2f} min! Best={best_name}", flush=True)


if __name__ == "__main__":
    main()
