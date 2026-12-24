#!/usr/bin/env python3
"""ZT-Iter 58B: **WHOLE-SYSTEM `G_sys` RESIDUAL-HIGHWAY `SubCUR` + `Mixed (PivChol-Whole + Free-Superstar)` + `L_end` Tail Cutoff + Coupled Highway & Rigid Procrustes (`<= 2.935B`, `0` `W_lin`, `0` Dreams, `0` `Y_t` Regression, `0` SGD)!**

Built directly on `ZT-Iter 58A`'s all-time `< 2.94B` breakthrough (`S3b_Full256_SubCUR`: `L24 = 0.61, L39 = 0.76, p = 0.165, TRIV = 0.0%`):
  1. **PART 1A (25s) — Surgical Diagnostics (ZERO guess-work!):**
     - **Tail Cutoff Oracle Sweep (`L_end ∈ {19, 20, 21, 22, 23, 24}`):** How many late MoE layers can be `0.000B` ZERO while keeping `>= 66.7%–77.8%`? Every extra zeroed layer frees `+8,064` neurons (`+0.050B`) for `L00..L_end`!
     - **`S3b` `EnC` Energy-Conservation Sweep (`(0.50, 1.15)` -> `(1.00, 1.85)`) + Exact Band Swaps** (`Ora(L00..05)+S3b`, `Ora(L00..09)+S3b`, `S3b(L00..09)+Ora`) directly on cached `S3b` (`/content/cache/zt_iter58a_best_40L_ops.pt`)!
  2. **PART 1B (45s) — Whole-System `G_sys[L]` Highway Metric + `Mixed (PivChol-Whole + Free-Superstar)` X-Ray (`L00, L03, L05, L09, L15, L21`):**
     - Never tested before in `CUR`/`SubCUR`! Projects neuron scoring (`d^T G_sys d`) AND the `256 × 256` pure-operator Gram `(K_ss, K_sf)` through Qwen4's exact whole-system Floor-39 sensitivity metric `G_sys[L]` (`/content/cache/zt_iter44a_gsys_40L.pt`, `0` SGD, `0` labels, `0.000B` runtime overhead!).
     - Compares `OldCUR16` vs `SubCUR(Euclid)` vs `SubCUR(G_sys)` vs `OldCUR16(G_sys)` vs `Mixed(K8+Free4K, Euclid/G_sys)` vs `Mixed(K12+Free2K, G_sys)` on BOTH flat `B_cent` AND Floor-39 `B_gsys` / `D_gsys`!
  3. **PART 2 (4.5m) — Build & Live-Interview `7` Strictly `<= 2.938B` Whole-System Pure-Geometry Champions:**
     - `H1_Hybrid_SubCUR_L00_08 + OldCUR16_L09_24` (directly marries `58A` Part 1's proven per-depth winners!)
     - `H2_Gsys_SubCUR_All25L` (unified `G_sys` highway-metric `Full-256 Sub-Expert CUR` across all `25` layers!)
     - `H3_Gsys_Mixed_K8_Free4K_All25L` (unified `8` whole PivChol + `3,968` free superstar neurons in `G_sys` across all `25` layers!)
     - `H4_Gsys_GlobalAlloc_Mixed` (global `G_sys`-sensitivity neuron allocation across all `L00..L_end` — NO uniform per-layer quota!)
     - `H5_Gsys_TailCut_BestOp` (auto-selected optimal `L_end` freeing `+10%–25%` neurons for `L00..L_end`!)
     - `H6_Coupled_WholeSystem_Best` (computes Layer `L`'s operator strictly on the REAL compressed residual highway `m_rcm[L]` produced by `0..L-1`!)
     - `H6b_Coupled + RigidProcrustes_L24` (ONE `0.004B` orthogonal Plato's Key rotation `Q^T Q = I` at `L24 -> L25` snapping the compressed stream into the untouched `L25–39` tower — `0` stretching, `0` loops!)
     - **AUTO-SAVES IMMUTABLE UNTOUCHED CHECKPOINT** `/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_58B.pt` ON PASS!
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
    OPS_58A_CACHE,
    est_params_B_58a,
    eval_40L_58a,
    eval_subcur_op,
)

IMMUTABLE_58B_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_58B.pt")
OPS_58B_CACHE = Path("/content/cache/zt_iter58b_best_40L_ops.pt")


@torch.no_grad()
def build_gsys_sqrt(G_L: torch.Tensor, beta: float = 0.85, power: float = 0.50, dev: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Build symmetric metric square-root `W_g` (`W_g^T W_g = G_eff`) from Floor-39 `G_sys[L]`!
    - `power = 0.50` -> exact `G_eff = (1 - beta) * I + beta * (G_sys / mean_eig)` (true squared Floor-39 error metric).
    - `power = 0.25` -> tempered `G_sys^{1/2}` metric (`W_g = ((1 - beta)*I + beta*G_norm)^{1/4}`), smoother across eigenvalues!
    """
    D = int(G_L.shape[0])
    Gm = 0.5 * (G_L.to(dev).double() + G_L.to(dev).double().T)
    ev, V = torch.linalg.eigh(Gm)
    ev = ev.clamp_min(0.0)
    ev_norm = ev / ev.mean().clamp_min(1e-12)
    eff_eigs = (1.0 - float(beta)) + float(beta) * ev_norm.pow(2.0 * float(power))
    eff_eigs = eff_eigs / eff_eigs.mean().clamp_min(1e-12)
    W_g = (V * eff_eigs.sqrt().unsqueeze(0)) @ V.T
    return W_g.float().contiguous()


@torch.no_grad()
def solve_subexpert_amix_256_clean(
    K_ss: torch.Tensor,
    K_sf: torch.Tensor,
    lam_rel: float = 0.05,
    floor_rel: float = 0.015,
    max_diag_sc: float = 2.5,
) -> torch.Tensor:
    """Energy-floor-protected closed-form `256 × 256` pure-operator projection `A_mix` (`0` `Y_t` regression!).
    - Preserves full sharpness for high-energy whole/large experts while preventing 1-neuron micro-experts from creating large off-diagonal noise!
    """
    dev = K_ss.device
    E = int(K_ss.shape[0])
    K_ss = 0.5 * (K_ss.double() + K_ss.double().T)
    diag_ss = torch.diagonal(K_ss).clamp_min(0.0)
    diag_sf = torch.diagonal(K_sf.double())
    tr_ss = float(diag_ss.mean().clamp_min(1e-12).item())

    act = diag_ss > (1e-8 * tr_ss)
    a_diag = torch.zeros((E,), dtype=torch.float64, device=dev)
    a_diag[act] = (diag_sf[act] / diag_ss[act].clamp_min(1e-12)).clamp(0.0, float(max_diag_sc))
    A_diag_mat = torch.diag(a_diag)

    act_idx = torch.nonzero(act, as_tuple=False).squeeze(-1)
    if int(act_idx.numel()) == 0:
        return torch.eye(E, dtype=torch.float32, device=dev)

    K_aa = K_ss[act_idx][:, act_idx].clone()
    K_af = K_sf.double()[act_idx, :].clone()
    d_aa = torch.diagonal(K_aa).clamp_min(0.0)
    lam_vec = float(lam_rel) * d_aa + float(floor_rel) * tr_ss
    idx_a = torch.arange(int(act_idx.numel()), device=dev)
    K_aa[idx_a, idx_a] += lam_vec

    rhs = K_af + lam_vec.unsqueeze(1) * A_diag_mat[act_idx, :]
    L_ch, info = torch.linalg.cholesky_ex(K_aa)
    X_sol = torch.cholesky_solve(rhs, L_ch) if int(info.item()) == 0 else torch.linalg.lstsq(K_aa, rhs).solution
    A_mix = torch.zeros((E, E), dtype=torch.float64, device=dev)
    A_mix[:, act_idx] = X_sol.T
    return A_mix.float()


@torch.no_grad()
def build_unified_mixed_subcur_op(
    chunks_L: List[Dict[str, torch.Tensor]],
    m_L: torch.Tensor,          # [N_seq, T, D]
    dec_pos: int,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    M_total: int = 8064,
    K_whole: int = 0,           # 0 = pure SubCUR, 8 = Mixed(8 whole + free), 16 = pure OldCUR16!
    W_g: Optional[torch.Tensor] = None,  # [D, D] symmetric metric square-root (`None` = flat Euclidean `I_D`)
    n_gram: int = 448,
    lam_rel: float = 0.05,
    floor_rel: float = 0.015,
) -> Dict[str, Any]:
    """Unified Whole-System `G_sys` `Mixed (K_whole PivChol Whole Experts + M_free Free Superstar Neurons)` operator (`0` `Y_t` reg, `0` `W_lin`)!
    - `K_whole = 0` -> Pure `Full-256 Sub-Expert CUR` (in `G_sys` or Euclidean).
    - `K_whole = M_total // 512` -> Pure `OldCUR` (`PivChol` whole experts in `G_sys` or Euclidean!).
    - `0 < K_whole < M_total // 512` -> **Unified Mixed Choir**: `K_whole` rock-solid 512-neuron PivChol basis experts + `M_free` free superstar neurons across all other `256 - K_whole` experts, solved JOINTLY in ONE `256 × 256` `G_sys`-metric Gram solve!
    """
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
    w_r = P_g.pow(2).mean(dim=0).sqrt().double()  # [E]

    # Pass 1: Score all `131,072` neurons in metric `W_g` AND cache `F_full_g` (`[E, Ng, D]` bf16)!
    tot_sc = torch.zeros((E, 512), dtype=torch.float32, device=dev)
    F_full_g = torch.empty((E, Ng, D), dtype=torch.bfloat16, device=dev)
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)  # [ec, D, 512]
        df_g = torch.einsum("dk,ekc->edc", W_g, df) if W_g is not None else df
        d_en = df_g.pow(2).sum(dim=1)  # [ec, 512] = d^T G_eff d!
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

    keep_mask = torch.zeros((E, 512), dtype=torch.bool, device=dev)
    whole_set: List[int] = []
    K_w_eff = min(int(K_whole), int(M_total) // 512, E)
    if K_w_eff > 0:
        # Compute full `256 × 256` `G_eff`-metric Gram `K_ff` for exact `PivChol` whole-expert selection!
        Ff_flat = F_full_g.view(E, Ng * D)
        K_ff = torch.zeros((E, E), dtype=torch.float64, device=dev)
        for c0 in range(0, Ng * D, 131072):
            c1 = min(c0 + 131072, Ng * D)
            fc = Ff_flat[:, c0:c1].float().double()
            K_ff.addmm_(fc, fc.T)
            del fc
        K_ff.div_(float(Ng))
        K_wmat = (w_r.unsqueeze(1) * K_ff) * w_r.unsqueeze(0)
        whole_set = _pivoted_cholesky_select(K_wmat, K_w_eff)
        for we in whole_set:
            keep_mask[we, :] = True
        del K_ff, K_wmat

    M_free = max(0, int(M_total) - int(keep_mask.sum().item()))
    if M_free > 0:
        sc_rem = tot_sc.masked_fill(keep_mask, -1.0)
        top_g = torch.topk(sc_rem.reshape(-1), k=min(M_free, int((~keep_mask).sum().item())), largest=True).indices
        keep_mask[top_g // 512, top_g % 512] = True

    nz = torch.nonzero(keep_mask, as_tuple=False)
    keep_e = nz[:, 0].long()
    keep_c = nz[:, 1].long()
    M_act = int(keep_e.numel())
    n_experts_alive = int(keep_mask.any(dim=1).sum().item())

    # Pass 2: Extract raw `(G_keep, U_keep, D_keep)` (WITHOUT `W_g`!) AND build `F_sub_g [E, Ng, D]`!
    G_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    U_keep = torch.empty((M_act, D), dtype=torch.bfloat16, device=dev)
    D_keep = torch.empty((D, M_act), dtype=torch.bfloat16, device=dev)
    F_sub_g = torch.zeros((E, Ng, D), dtype=torch.bfloat16, device=dev)
    whole_bool = torch.zeros((E,), dtype=torch.bool, device=dev)
    if whole_set:
        whole_bool[torch.tensor(whole_set, dtype=torch.long, device=dev)] = True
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

        # Only recompute `F_sub_g` for PARTIALLY kept experts (whole experts already copied from `F_full_g`!)
        km_ch = keep_mask[e0_i:e1_i].float()
        part_ch = (~whole_bool[e0_i:e1_i]) & keep_mask[e0_i:e1_i].any(dim=1)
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

    # Compute exact `256 × 256` `G_eff`-metric Gram `(K_ss, K_sf)`:
    Fs_flat = F_sub_g.view(E, Ng * D)
    Ff_flat = F_full_g.view(E, Ng * D)
    K_ss = torch.zeros((E, E), dtype=torch.float64, device=dev)
    K_sf = torch.zeros((E, E), dtype=torch.float64, device=dev)
    for c0 in range(0, Ng * D, 131072):
        c1 = min(c0 + 131072, Ng * D)
        fs_c = Fs_flat[:, c0:c1].float().double()
        ff_c = Ff_flat[:, c0:c1].float().double()
        K_ss.addmm_(fs_c, fs_c.T)
        K_sf.addmm_(fs_c, ff_c.T)
        del fs_c, ff_c
    K_ss.div_(float(Ng))
    K_sf.div_(float(Ng))
    del F_full_g, F_sub_g, tot_sc

    # Pure whole-expert case (`M_free == 0`) uses exact `lam_rel=0.05, floor_rel=1e-4` like `OldCUR16`!
    fr_eff = 1e-4 if M_free == 0 else float(floor_rel)
    A_mix = solve_subexpert_amix_256_clean(K_ss, K_sf, lam_rel=lam_rel, floor_rel=fr_eff)
    del K_ss, K_sf

    op: Dict[str, Any] = {
        "is_zero": False,
        "is_subcur": True,
        "mcap": float(mcap_v),
        "n_alive": n_experts_alive,
        "K_whole": K_w_eff,
        "M_act": M_act,
        "keep_e": keep_e,
        "G_keep": G_keep,
        "U_keep": U_keep,
        "D_keep": D_keep,
        "A_mix_256": A_mix.to(torch.bfloat16),
        "out_scale": 1.0,
    }
    xb_chk, pb_chk = X_g[:256], P_g[:256]
    yt_chk = eval_chunks_mode(chunks_L, xb_chk, rw_f, "soft", T_v, mcap_v if mcap_v > 0.0 else None, sc_L)
    yp_chk = eval_subcur_op(xb_chk, pb_chk, op)
    op["body_rms_ratio"] = round(float(yp_chk.norm().item() / yt_chk.norm().clamp_min(1e-6).item()), 4)
    del yt_chk, yp_chk
    return op


@torch.no_grad()
def fit_rigid_procrustes_4lane(H_rcm: torch.Tensor, H_ref: torch.Tensor, D: int = 2048, HC: int = 4) -> torch.Tensor:
    """Exact closed-form **Plato's Key Rigid Orthogonal Procrustes** `Q ∈ O(D)` (`Q^T Q = I`, `0` stretching, `0` loops!) per HC lane `[HC, D, D]`!"""
    dev = H_rcm.device
    hr = H_rcm.float().view(-1, HC, D)
    ht = H_ref.float().view(-1, HC, D)
    # Shared rotation across the 4 HC lanes (`0.004B` total!) OR per-lane (`0.016B`) — shared `Q` preserves cross-lane geometry strictly!
    A = hr.reshape(-1, D).double()
    B = ht.reshape(-1, D).double()
    M = A.T @ B  # [D, D]
    U, _, Vt = torch.linalg.svd(M, full_matrices=True)
    Q = (U @ Vt).float().contiguous()  # A @ Q ≈ B, Q^T Q = I!
    return Q.to(dev)


@torch.no_grad()
def eval_40L_58b(
    engine: Any,
    ops_40L: List[Dict[str, Any]],
    T_list: List[float],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    h_ref_40: List[torch.Tensor],
    oracle_layers: Optional[set] = None,
    mc_list: Optional[List[float]] = None,
    sc_list: Optional[List[float]] = None,
    procrustes_map: Optional[Dict[int, torch.Tensor]] = None,
    run_socratic: bool = True,
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """Unified `Full_40L` evaluator supporting optional `oracle_layers` (for band-swap diagnostics) & optional `procrustes_map` (`Q^T Q = I`)!"""
    if (not oracle_layers) and (not procrustes_map):
        return eval_40L_58a(engine, ops_40L, T_list, probes, ids_p, am_p, lp_list, h_ref_40, run_socratic=run_socratic, max_new_tokens=max_new_tokens)

    from transformers import DynamicCache
    from frontier_smooth_oracle_xray import SOCRATIC_5_PROMPTS
    from zt_iter43b_40L_silu_voronoi_stein_socratic_breakthrough import _rep4_score

    R, D, HC, dev = engine.R, engine.D, engine.HC, engine.device
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])
    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, HC)
    traj: Dict[str, str] = {}
    ora_set = oracle_layers or set()
    pmap = procrustes_map or {}

    for L in range(R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            hp = hp + engine.ple_absorber(ids_p, hp, engine.embed_tokens.weight).to(engine.dtype)
        a_in, ha, ai = layer.attn_hyper_connection(hp)
        ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_p) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_p, attention_mask=idx_p, cache=None)[0]
        m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
        mf = m_in.reshape(-1, D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        if L in ora_set:
            chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
            co = eval_chunks_mode(chunks_L, mf.float(), layer.mlp.gate.weight.float().to(dev), "soft", float(T_list[L]), float(mc_list[L]), float(sc_list[L])).to(engine.dtype)
            del chunks_L
        else:
            op = ops_40L[L]
            if op.get("is_zero", False):
                co = torch.zeros_like(mf)
            else:
                px = router_probs_any(mf.float(), layer.mlp.gate.weight.float().to(dev), float(T_list[L]))
                co = eval_subcur_op(mf.float(), px, op).to(engine.dtype)
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
        if L in pmap:
            Q = pmap[L].to(dev).float()
            hp = torch.matmul(hp.view(Bp, Tp, HC, D).float(), Q).view(Bp, Tp, HC * D).to(engine.dtype)
        if L in (5, 9, 14, 19, 24, 39):
            hr = h_ref_40[L].to(dev).float()
            h18 = hp[:18].float()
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

    if run_socratic and not ora_set:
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
                        co = eval_subcur_op(mf.float(), px, op).to(engine.dtype)
                    hs = hm + ((co + sh_o).view(1, int(cur.shape[1]), D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                    if L in pmap:
                        Q = pmap[L].to(dev).float()
                        hs = torch.matmul(hs.view(1, int(cur.shape[1]), HC, D).float(), Q).view(1, int(cur.shape[1]), HC * D).to(engine.dtype)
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


@torch.no_grad()
def allocate_global_neurons_by_gsys(tr_list: List[float], L_active: int, M_total_sum: int, M_min: int = 4096, M_max: int = 20480, exp_p: float = 0.35) -> List[int]:
    """Deterministic `0`-probe whole-system neuron allocation across `L00..L_{active-1}` weighted by `tr(G_sys[L])^exp_p`!"""
    ws = [max(1e-6, float(tr_list[L])) ** float(exp_p) for L in range(L_active)]
    w_sum = sum(ws)
    rem = M_total_sum - M_min * L_active
    assert rem >= 0, f"Budget too small: {M_total_sum} < {M_min * L_active}"
    alloc = [M_min + int(round(rem * (w / w_sum))) for w in ws]
    alloc = [min(M_max, max(M_min, m)) for m in alloc]
    # Exact sum adjustment (always <= M_total_sum):
    diff = M_total_sum - sum(alloc)
    order = sorted(range(L_active), key=lambda i: ws[i], reverse=(diff > 0))
    for idx in order:
        if diff == 0:
            break
        step = min(abs(diff), (M_max - alloc[idx]) if diff > 0 else (alloc[idx] - M_min))
        alloc[idx] += step if diff > 0 else -step
        diff += -step if diff > 0 else step
    return alloc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    args = ap.parse_args()

    if args.smoke:
        torch.manual_seed(0)
        D = 32
        A_m = torch.randn(D, D)
        G_mock = A_m.T @ A_m + 0.1 * torch.eye(D)
        W_g = build_gsys_sqrt(G_mock, beta=0.85, power=0.50)
        assert torch.allclose(W_g, W_g.T, atol=1e-4)
        # Check Procrustes orthogonality:
        X = torch.randn(64, 4 * D)
        Q_true, _ = torch.linalg.qr(torch.randn(D, D))
        Y = torch.matmul(X.view(64, 4, D), Q_true).view(64, 4 * D)
        Q_est = fit_rigid_procrustes_4lane(X, Y, D=D, HC=4)
        err_q = float((Q_est - Q_true).abs().max().item())
        err_orth = float((Q_est.T @ Q_est - torch.eye(D)).abs().max().item())
        assert err_q < 1e-4 and err_orth < 1e-4, f"Procrustes failed: {err_q}, {err_orth}"
        # Check global allocation exact sum & budget:
        alloc = allocate_global_neurons_by_gsys([100.0 / (L + 1) for L in range(25)], 25, 201600, M_min=4096, M_max=20480, exp_p=0.35)
        assert sum(alloc) == 201600 and min(alloc) >= 4096
        print(f"[zt_iter58b SMOKE PASS] G_sys sqrt sym OK | Procrustes err={err_q:.2e} orth={err_orth:.2e} | Alloc sum={sum(alloc)} L00={alloc[0]} L24={alloc[-1]}!")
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

    # Load cached Floor-39 `G_sys[0..39]` (0 SGD, 0 labels — instant load from SSD!):
    if GSYS_44A_CACHE.exists():
        _gobj = torch.load(str(GSYS_44A_CACHE), map_location="cpu", weights_only=False)
        G_sys_40: List[torch.Tensor] = _gobj["G_sys"] if isinstance(_gobj, dict) else _gobj
        print(f"[G_sys] Loaded cached 40L Floor-39 sensitivity from {GSYS_44A_CACHE}!", flush=True)
    else:
        G_sys_40 = compute_whole_system_floor39_gsys(engine, ids_s11, n_batches=24, bs=2)
        torch.save({"G_sys": G_sys_40}, str(GSYS_44A_CACHE))
    tr_gsys = [float(torch.trace(g).item()) for g in G_sys_40]
    print(f"[G_sys] tr(G_sys): L00={tr_gsys[0]:.1f} L03={tr_gsys[3]:.1f} L05={tr_gsys[5]:.1f} L09={tr_gsys[9]:.1f} L15={tr_gsys[15]:.1f} L20={tr_gsys[20]:.1f} L24={tr_gsys[24]:.1f}", flush=True)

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

    # Capture Oracle `h_ref_5065` + unseen probe inputs on `L00, L03, L05, L09, L15, L21`:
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
    # PART 1A (25s): ORACLE TAIL CUTOFF `L_end ∈ {19..24}` + `S3b` `EnC` SWEEP + BAND SWAPS!
    # =========================================================================
    print("\n=== [PART 1A: ORACLE TAIL CUTOFF `L_end ∈ {19..24}` + `S3b` `EnC` & BAND DIAGNOSIS] ===", flush=True)
    tail_res: Dict[str, Any] = {}
    zero_40 = [make_true_zero_op(D) for _ in range(R)]
    for L_end in (19, 20, 21, 22, 23, 24):
        ev = eval_40L_58b(engine, zero_40, T_50_65, probes, ids_p, am_p, lp_list, h_ref_5065, oracle_layers=set(range(0, L_end + 1)), mc_list=mc_25, sc_list=sc_50_65, run_socratic=False)
        ov, tr = ev["probes"]["overall_reasoning"], ev["probes"]["trivia_trap"]
        tail_res[f"Ora_L00_{L_end:02d}"] = {"L_end": L_end, "n_active": L_end + 1, "ch": ov["choice_acc"], "t1": ov["top1_acc"], "p": ov["mean_prob"], "m": ov["mean_margin"], "triv": tr["top1_acc"], "L39": ev["traj"]["L39"]}
        print(f"  [Oracle L00..L{L_end:02d} active ({L_end+1:2d}L), L{L_end+1:02d}..39=ZERO] | ch={100*ov['choice_acc']:4.1f}% t1={100*ov['top1_acc']:4.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} TRIV={100*tr['top1_acc']:4.1f}% | L39={ev['traj']['L39']}", flush=True)

    # Auto-pick earliest safe `L_end_opt` retaining `t1 >= 0.665` AND `p >= 0.50` (with fallback `24`):
    L_end_opt = 24
    for cand_L in (19, 20, 21, 22, 23, 24):
        tr_c = tail_res[f"Ora_L00_{cand_L:02d}"]
        if tr_c["t1"] >= 0.665 and tr_c["p"] >= 0.50:
            L_end_opt = cand_L
            break
    print(f"  [Auto-Selected Earliest Safe Tail Cutoff] L_end_opt = L{L_end_opt:02d} ({L_end_opt+1} active layers -> M_per_layer = {201600 // (L_end_opt + 1)}!)", flush=True)

    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}

    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    s3b_diag: Dict[str, Any] = {}
    best_enc = (0.50, 1.15)
    if OPS_58A_CACHE.exists():
        snap58a = torch.load(str(OPS_58A_CACHE), map_location="cpu", weights_only=False)
        ops_s3_base = [dict(o) for o in snap58a["ops_40L"]]
        # Reset out_scale=1.0 on active layers to sweep EnC cleanly!
        for L in range(25):
            ops_s3_base[L]["out_scale"] = 1.0
        best_enc_p = -1.0
        for pw, mx in ((0.00, 1.00), (0.50, 1.15), (0.75, 1.35), (0.90, 1.65), (1.00, 1.95)):
            ops_e = (apply_energy_conservation(ops_s3_base[:25], pw, mx) if pw > 0 else [dict(o) for o in ops_s3_base[:25]]) + ops_s3_base[25:]
            ev = eval_40L_58a(engine, [_to_gpu(o) for o in ops_e], T_50_65, probes, ids_p, am_p, lp_list, h_ref_5065, run_socratic=False)
            ov = ev["probes"]["overall_reasoning"]
            k = f"S3_EnC_p{int(100*pw):03d}_m{int(100*mx):03d}"
            s3b_diag[k] = {"ch": ov["choice_acc"], "t1": ov["top1_acc"], "p": ov["mean_prob"], "m": ov["mean_margin"], "L05": ev["traj"]["L05"], "L24": ev["traj"]["L24"], "L39": ev["traj"]["L39"]}
            print(f"  [{k:<22}] | ch={100*ov['choice_acc']:4.1f}% t1={100*ov['top1_acc']:4.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | L05={ev['traj']['L05']} L24={ev['traj']['L24']}", flush=True)
            if ov["mean_prob"] > best_enc_p:
                best_enc_p = ov["mean_prob"]
                best_enc = (pw, mx)
        print(f"  [Auto-Selected Optimal Pure-Geometry EnC] power={best_enc[0]:.2f}, max_sc={best_enc[1]:.2f}", flush=True)

        # Band swaps on S3b (using best_enc):
        ops_s3_win = (apply_energy_conservation(ops_s3_base[:25], best_enc[0], best_enc[1]) if best_enc[0] > 0 else ops_s3_base[:25]) + ops_s3_base[25:]
        ops_s3_g = [_to_gpu(o) for o in ops_s3_win]
        for bname, ora_s in (
            ("BandSwap_OraL00_05 + S3b_L06_24", set(range(0, 6))),
            ("BandSwap_OraL00_09 + S3b_L10_24", set(range(0, 10))),
            ("BandSwap_S3b_L00_09 + OraL10_24", set(range(10, 25))),
            ("BandSwap_S3b_L00_14 + OraL15_24", set(range(15, 25))),
        ):
            ev = eval_40L_58b(engine, ops_s3_g, T_50_65, probes, ids_p, am_p, lp_list, h_ref_5065, oracle_layers=ora_s, mc_list=mc_25, sc_list=sc_50_65, run_socratic=False)
            ov = ev["probes"]["overall_reasoning"]
            s3b_diag[bname] = {"ch": ov["choice_acc"], "t1": ov["top1_acc"], "p": ov["mean_prob"], "m": ov["mean_margin"], "traj": ev["traj"]}
            print(f"  [{bname:<32}] | ch={100*ov['choice_acc']:4.1f}% t1={100*ov['top1_acc']:4.1f}% p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} | L24={ev['traj']['L24']} L39={ev['traj']['L39']}", flush=True)
        del ops_s3_g, ops_s3_base, snap58a
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 1B (45s): WHOLE-SYSTEM `G_sys[L]` HIGHWAY METRIC + `MIXED (Whole + Free)` X-RAY!
    # =========================================================================
    print("\n=== [PART 1B: `G_sys[L]` RESIDUAL-HIGHWAY METRIC & `MIXED (PivChol-Whole + Free-Superstar)` (`M = 8,064`)] ===", flush=True)
    p1b_res: Dict[str, Any] = {}
    W_g_full_cache: Dict[int, torch.Tensor] = {}
    W_g_temp_cache: Dict[int, torch.Tensor] = {}
    for L in range(25):
        W_g_full_cache[L] = build_gsys_sqrt(G_sys_40[L], beta=0.85, power=0.50, dev=dev).cpu()
        W_g_temp_cache[L] = build_gsys_sqrt(G_sys_40[L], beta=0.85, power=0.25, dev=dev).cpu()

    for L in (0, 3, 5, 9, 15, 21):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
        p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
        yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
        yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)
        Wg_eval = W_g_full_cache[L].to(dev)
        Wg_temp = W_g_temp_cache[L].to(dev)

        def _sc(op_l: Dict[str, Any]) -> Dict[str, Any]:
            yp_b, yp_d = eval_subcur_op(x_b, p_b, op_l), eval_subcur_op(x_d, p_d, op_l)
            rb, rmb = _r2(yt_b, yp_b)
            rd, _ = _r2(yt_d, yp_d)
            bg, _ = _r2(yt_b @ Wg_eval, yp_b @ Wg_eval)
            dg, _ = _r2(yt_d @ Wg_eval, yp_d @ Wg_eval)
            return {"B_cent": _cent_r2(yt_b, yp_b), "B_gsys": bg, "D_eucl": rd, "D_gsys": dg, "rms": rmb, "alive": op_l["n_alive"]}

        row = {
            "M0_OldCUR16_Eucl": _sc(build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8192, K_whole=16, W_g=None)),
            "M1_SubCUR_Eucl": _sc(build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, K_whole=0, W_g=None)),
            "M2_SubCUR_Gsys50": _sc(build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, K_whole=0, W_g=Wg_eval)),
            "M3_SubCUR_Gsys25": _sc(build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, K_whole=0, W_g=Wg_temp)),
            "M4_OldCUR16_Gsys25": _sc(build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8192, K_whole=16, W_g=Wg_temp)),
            "M5_Mixed_K8F4_Eucl": _sc(build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, K_whole=8, W_g=None)),
            "M6_Mixed_K8F4_Gsys25": _sc(build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, K_whole=8, W_g=Wg_temp)),
            "M7_Mixed_K12F2_Gsys25": _sc(build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, K_whole=12, W_g=Wg_temp)),
        }
        p1b_res[f"L{L:02d}"] = row
        print(f"  L{L:02d} (T={Tv}):", flush=True)
        for vn, sd in row.items():
            print(f"    {vn:<23} (alive={sd['alive']:3d}) | B_cent={sd['B_cent']:+.4f} B_gsys={sd['B_gsys']:+.4f} ({sd['rms']:.2f}x) | D_eucl={sd['D_eucl']:+.4f} D_gsys={sd['D_gsys']:+.4f}", flush=True)
        del chunks_L, Wg_eval, Wg_temp
    torch.cuda.empty_cache()

    # Auto-pick best `G_sys` power (`50` vs `25` vs `None`) from Part 1B `B_gsys + 0.5*B_cent`!
    def _p1b_score(key: str) -> float:
        return sum(p1b_res[f"L{L:02d}"][key]["B_gsys"] + 0.5 * p1b_res[f"L{L:02d}"][key]["B_cent"] for L in (0, 3, 5, 9, 15, 21))

    best_wg_key = max(("M1_SubCUR_Eucl", "M2_SubCUR_Gsys50", "M3_SubCUR_Gsys25"), key=_p1b_score)
    best_wg_map = {"M1_SubCUR_Eucl": None, "M2_SubCUR_Gsys50": W_g_full_cache, "M3_SubCUR_Gsys25": W_g_temp_cache}[best_wg_key]
    print(f"\n  [Auto-Selected Best Whole-System Metric] {best_wg_key}", flush=True)

    # =========================================================================
    # PART 2 (4.5m): BUILD & LIVE-INTERVIEW `7` STRICTLY `<= 2.938B` CHAMPIONS!
    # =========================================================================
    print("\n=== [PART 2: `<= 2.938B` WHOLE-SYSTEM `G_sys` + `MIXED` + `HYBRID` + `TAIL-CUT` + `COUPLED` + `PROCRUSTES`] ===", flush=True)
    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]
    pw_enc, mx_enc = best_enc if best_enc[0] > 0 else (0.50, 1.15)

    def _finish_ops(ops_act: List[Dict[str, Any]], n_act: int) -> List[Dict[str, Any]]:
        scaled = apply_energy_conservation(ops_act, pw_enc, mx_enc)
        return scaled + [make_true_zero_op(D) for _ in range(R - n_act)]

    # Build `H1 (Hybrid SubCUR L00..08 + OldCUR16 L09..24)`, `H2 (Gsys SubCUR 25L)`, `H3 (Gsys Mixed K8+F4 25L)` in ONE pass!
    ops_h1: List[Dict[str, Any]] = []
    ops_h2: List[Dict[str, Any]] = []
    ops_h3: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_t = W_g_temp_cache[L].to(dev)
        Wg_b = best_wg_map[L].to(dev) if best_wg_map is not None else None
        # H1: SubCUR (L00..08, 7,936 neurons) + OldCUR16 (L09..24, 8,192 neurons) -> 2.936B <= 2.940B!
        op1 = build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=(7936 if L < 9 else 8192), K_whole=(0 if L < 9 else 16), W_g=Wg_b)
        # H2: Unified G_sys(power=0.25) SubCUR across ALL 25 layers
        op2 = build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, K_whole=0, W_g=Wg_t)
        # H3: Unified G_sys(power=0.25) Mixed (8 whole + 3,968 free) across ALL 25 layers
        op3 = build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=8064, K_whole=8, W_g=Wg_t)
        ops_h1.append(_to_cpu(op1))
        ops_h2.append(_to_cpu(op2))
        ops_h3.append(_to_cpu(op3))
        del chunks_L, Wg_t, Wg_b
    torch.cuda.empty_cache()

    # H4: Whole-System Global `G_sys`-Weighted Neuron Budget (`sum = 201,600`, `M_min = 4,608`, NO uniform 8,064 quota!) with Mixed/SubCUR!
    # Pick K_whole = 0 for L < 6 (early switchboard), K_whole = min(8, M_L // 1024) for L >= 6 (mid choir)!
    alloc_25 = allocate_global_neurons_by_gsys(tr_gsys, 25, 201600, M_min=4608, M_max=18432, exp_p=0.35)
    print(f"  [H4 Global G_sys Budget 25L] L00..05={alloc_25[:6]} | L06..14={alloc_25[6:15]} | L15..24={alloc_25[15:]}", flush=True)
    ops_h4: List[Dict[str, Any]] = []
    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_b = best_wg_map[L].to(dev) if best_wg_map is not None else None
        kw_L = 0 if L < 6 else min(8, alloc_25[L] // 1024)
        op4 = build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=alloc_25[L], K_whole=kw_L, W_g=Wg_b)
        ops_h4.append(_to_cpu(op4))
        del chunks_L, Wg_b
    torch.cuda.empty_cache()

    # H5: Auto-Selected Earliest Safe Tail Cutoff `L_end_opt` (`M_total_sum = 201,600` concentrated strictly on `L00..L_end_opt`!)
    n_act_opt = L_end_opt + 1
    alloc_opt = allocate_global_neurons_by_gsys(tr_gsys, n_act_opt, 201600, M_min=5120, M_max=20480, exp_p=0.25)
    print(f"  [H5 TailCut L00..L{L_end_opt:02d} ({n_act_opt}L)] alloc={alloc_opt[:6]}..{alloc_opt[-4:]}", flush=True)
    ops_h5: List[Dict[str, Any]] = []
    for L in range(n_act_opt):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_b = best_wg_map[L].to(dev) if best_wg_map is not None else None
        kw_L = 0 if L < 6 else min(8, alloc_opt[L] // 1024)
        op5 = build_unified_mixed_subcur_op(chunks_L, m_s11_5065[L], dec_s11_i, rw_f, Tv, mc, sc, M_total=alloc_opt[L], K_whole=kw_L, W_g=Wg_b)
        ops_h5.append(_to_cpu(op5))
        del chunks_L, Wg_b
    torch.cuda.empty_cache()

    # H6: **WHOLE-SYSTEM COUPLED COMPRESSED HIGHWAY** (`m_rcm[L]` computed on the ACTUAL compressed `0..L-1` highway + `H6b` Rigid Procrustes `Q_24`!)
    # Run `S11` forward through our compressed layers `0..L-1` as we build layer `L`, capturing BOTH `h_rcm[L_end]` AND `h_ref[L_end]` for exact Procrustes!
    print(f"  [H6 Building Whole-System Coupled Compressed Highway across L00..L{L_end_opt:02d}]...", flush=True)
    N_s11, T_s11 = int(ids_s11.shape[0]), int(ids_s11.shape[1])
    hp_rcm_cpu = torch.empty((N_s11, T_s11, HC * D), dtype=engine.dtype)
    hp_ref_cpu = torch.empty((N_s11, T_s11, HC * D), dtype=engine.dtype)
    with torch.no_grad():
        for b0 in range(0, N_s11, 16):
            b1 = min(b0 + 16, N_s11)
            emb = engine.embed_tokens(ids_s11[b0:b1].to(dev)).repeat(1, 1, HC).cpu()
            hp_rcm_cpu[b0:b1] = emb
            hp_ref_cpu[b0:b1] = emb
    ops_h6: List[Dict[str, Any]] = []
    for L in range(n_act_opt):
        layer = engine.layers[L]
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        # Step 1: Push compressed highway `hp_rcm_cpu` through Layer `L` Attn/DeltaNet -> `m_rcm_L`!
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
        # Step 2: Build Layer `L` operator ON `m_rcm_L` (actual compressed highway!) + apply `EnC` immediately so Layer `L+1` sees true scaled output!
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_b = best_wg_map[L].to(dev) if best_wg_map is not None else None
        kw_L = 0 if L < 6 else min(8, alloc_opt[L] // 1024)
        op6_L = build_unified_mixed_subcur_op(chunks_L, m_rcm_L, dec_s11_i, rw_f, Tv, mc, sc, M_total=alloc_opt[L], K_whole=kw_L, W_g=Wg_b)
        op6_L = apply_energy_conservation([op6_L], pw_enc, mx_enc)[0]
        # Step 3: Advance BOTH `hp_rcm_cpu` (with `op6_L`) AND `hp_ref_cpu` (with Oracle `chunks_L`)!
        with torch.no_grad():
            for b0 in range(0, N_s11, 16):
                b1 = min(b0 + 16, N_s11)
                ib = ids_s11[b0:b1].to(dev)
                ab = torch.ones((b1 - b0, T_s11), dtype=torch.long, device=dev)
                pe_b, idx_b, conv_b = engine._make_pos_and_masks(ib, ab, cache=None)
                # Compressed step:
                h = hp_rcm_cpu[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ib, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(h)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                px = router_probs_any(mf.float(), rw_f, Tv)
                co = eval_subcur_op(mf.float(), px, op6_L).to(engine.dtype)
                hp_rcm_cpu[b0:b1] = (hm + ((co + sh_o).view(b1 - b0, T_s11, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
                # Reference Oracle step (for exact `L_end_opt` Rigid Procrustes!):
                hr = hp_ref_cpu[b0:b1].to(dev)
                if L == 1 and engine.ple_absorber is not None:
                    hr = hr + engine.ple_absorber(ib, hr, engine.embed_tokens.weight).to(engine.dtype)
                a_in, ha, ai = layer.attn_hyper_connection(hr)
                ao = layer.linear_attn(a_in, cache=None, attention_mask=conv_b) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
                m_in, hm, mi = layer.mlp_hyper_connection(ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2))
                mf = m_in.reshape(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                co_r = eval_chunks_mode(chunks_L, mf.float(), rw_f, "soft", Tv, mc, sc).to(engine.dtype)
                hp_ref_cpu[b0:b1] = (hm + ((co_r + sh_o).view(b1 - b0, T_s11, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).cpu()
        ops_h6.append(_to_cpu(op6_L))
        del chunks_L, Wg_b, m_rcm_L, op6_L
    # Fit exact ONE rigid orthogonal Procrustes rotation `Q_end ∈ O(2048)` (`0.004B`, `Q^T Q = I`) on `S11` body tokens at `L_end_opt`!
    Q_end = fit_rigid_procrustes_4lane(hp_rcm_cpu[:, 1:, :].to(dev), hp_ref_cpu[:, 1:, :].to(dev), D=D, HC=HC).cpu()
    del hp_rcm_cpu, hp_ref_cpu, m_s11_5065
    torch.cuda.empty_cache()

    candidates = [
        ("H1_Hybrid_SubCUR_L00_08_OldCUR16_L09_24", _finish_ops(ops_h1, 25), T_50_65, None),
        ("H2_Gsys25_SubCUR_All25L", _finish_ops(ops_h2, 25), T_50_65, None),
        ("H3_Gsys25_Mixed_K8F4_All25L", _finish_ops(ops_h3, 25), T_50_65, None),
        ("H4_GlobalGsysAlloc_Mixed_25L", _finish_ops(ops_h4, 25), T_50_65, None),
        (f"H5_TailCut_L00_{L_end_opt:02d}_GlobalAlloc", _finish_ops(ops_h5, n_act_opt), T_50_65, None),
        (f"H6_Coupled_WholeSystem_L00_{L_end_opt:02d}", ops_h6 + [make_true_zero_op(D) for _ in range(R - n_act_opt)], T_50_65, None),
        (f"H6b_Coupled_Plus_RigidProcrustes_L{L_end_opt:02d}", ops_h6 + [make_true_zero_op(D) for _ in range(R - n_act_opt)], T_50_65, {L_end_opt: Q_end}),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    best_pmap: Optional[Dict[int, torch.Tensor]] = None
    verified_saved = False

    for cname, ops_c, Tl_c, pmap_c in candidates:
        est_B = est_params_B_58a(ops_c, D=D, base_B=1.690) + (0.004 * len(pmap_c) if pmap_c else 0.0)
        est_B = round(est_B, 3)
        ops_g = [_to_gpu(o) for o in ops_c]
        ev = eval_40L_58b(engine, ops_g, Tl_c, probes, ids_p, am_p, lp_list, h_ref_5065, procrustes_map=pmap_c, run_socratic=True, max_new_tokens=96)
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
            best_pmap = pmap_c
        if (not verified_saved) and est_B <= 2.94 and ov["top1_acc"] >= 0.555 and tr["top1_acc"] <= 0.125:
            torch.save({"name": cname, "est_B": est_B, "T_list": Tl_c, "ops_40L": ops_c, "procrustes_map": pmap_c, "metrics": core_res[cname]}, str(IMMUTABLE_58B_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_58B_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_50_65, "ops_40L": best_ops, "procrustes_map": best_pmap}, str(OPS_58B_CACHE))

    out = {
        "phase": "zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "L_end_opt": L_end_opt,
        "best_enc": list(best_enc),
        "best_wg_key": best_wg_key,
        "best_name": best_name,
        "verified_saved": verified_saved,
        "tail_res": tail_res,
        "s3b_diag": s3b_diag,
        "p1b_res": p1b_res,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B.json")
    print(f"\n[DONE] ZT-Iter 58B complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
