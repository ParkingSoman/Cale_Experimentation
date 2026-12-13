#!/usr/bin/env python3
"""ZT-Iter 63A: **ANCHOR-PROTECTED EULER-FIXED ANALYTIC JACOBIAN (`B = 1 & B = 4` ROUTED `W_Jac_perp`, `0` `Y_t` REGRESSION!) + WHOLE-WORD CLEAN ENGLISH `S17` + ANCHOR-PROTECTED `W_lin_perp` (`2.930B < 2.94B`, `0` Dreams, `0` Human Text, `0` SGD, `no_dc = 0.0`)!**

Why `ZT-Iter 63A` directly resolves the exact physics proven across `ZT-Iter 56A -> 62B`:
  1. `60B + 62B` proved NO pure subset of `K <= 48` experts (`CUR/SubCUR/Mixed` alone, even `DIAG_Top16_Ceiling`!) can cross the phase transition without collapsing the smooth part of the remaining `~240` dropped experts.
  2. `55B / 56A` proved adding ONE `2048 × 2048` smooth matrix (`0.105B`/25L) IMMEDIATELY jumped `L24` from `0.52 -> 0.66 (tc=0.61, sk=1.00)` at `2.896B` (beating `4.21B K=32`!), YET failed `p` ONLY for two exact mathematical reasons we just caught:
     - **Bug A (Euler's Homogeneous Theorem on `W_Jac`):** Because `SwiGLU` is homogeneous degree ~2, `(∂R/∂x) · μ_x ≈ 2 R(μ_x)`, crashing `B_unc` (`+0.37 -> -0.77`) and `DEC` (`0.79 -> 0.26`) EVEN WHILE BOOSTING `B_cent` on EVERY layer!
     - **Bug B (`DEC` Contamination + Subword-Soup `"oretyients"`):** Unprotected `W_lin` fired word-salad gibberish straight onto `x_dec`, AND `62B`'s missing leading-space regex glued subwords into `"oretyients"`!
  3. **THE CLEAN PURE-GEOMETRY FIX (`no_dc = 0.0`, `0` Dreams, `0` Human Text, `0` SGD):**
     - **Whole-Word `S17_WholeWordEng`:** Strictly requires leading space `^ (?:[a-z]{1,12}|[A-Z][a-z]{1,10})$` + clean punctuation `. , ? : \n` -> 100% real whole English words!
     - **Anchor Orthogonal Projection `P_perp = I - U_anc U_anc^T`** where `U_anc = orth([x_sink, μ_dec, μ_body])`:
       - Guarantees `W @ x_sink == 0`, `W @ μ_dec == 0`, `W @ μ_body == 0` EXACTLY (`no_dc = 0.0`!) — ZERO Euler `B_unc` crash, ZERO `DEC` destruction, ZERO `SINK` drift!
     - Tests **BOTH**:
       (i) **`B = 1` & `B = 4` Routed Exact Analytic Residual Jacobian `W_Jac_perp`** (`0` `Y_t` target regression — pure closed-form `capped_silu_and_deriv`!), AND
       (ii) **Anchor-Protected `W_lin_perp`** (`min_W ||(X P_perp) W^T - R||^2` on clean Whole-Word `S17`, ZERO `DEC/SINK/Mean` bias!)!
"""
from __future__ import annotations

import argparse
import re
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
from zt_iter50c_cur_manifold_body_balanced_and_subexpert_2p88B import apply_energy_conservation  # noqa: E402
from zt_iter52b_joint_coactivation_cur_and_total_energy_early_2p9B import _cent_r2  # noqa: E402
from zt_iter55a_10000x_gaussian_operator_dfolding_and_choir_xray import make_true_zero_op  # noqa: E402
from zt_iter58a_full256_subexpert_cur_and_indsilu_only_2p94B import eval_subcur_op  # noqa: E402
from zt_iter58b_gsys_mixed_subcur_tail_and_coupled_2p94B import build_gsys_sqrt  # noqa: E402
from zt_iter59a_router_cone_weighted_mixed_subcur_2p94B import (  # noqa: E402
    build_cone_mixed_ops_from_bundle,
    precompute_layer_cone_bundle,
)
from zt_iter62b_clean_freqbpe_super_experts_and_union_pivchol_2p94B import build_clean_wgraph_dualrole  # noqa: E402

IMMUTABLE_63A_SNAP = Path("/content/cache/RCM_PURE_GEOM_VERIFIED_UNTOUCHED_63A.pt")
OPS_63A_CACHE = Path("/content/cache/zt_iter63a_best_40L_ops.pt")


def get_whole_word_english_bpe_ids(tok: Any, max_id: int = 8192) -> List[int]:
    """STRICTLY whole-word space-prefixed plain English tokens (`^ (?:[a-z]{1,12}|[A-Z][a-z]{1,10})$`) + clean punctuation!
    - ZERO mid-word subword fragments (NO `"oretyients"`!) and ZERO camelCase/code garbage (NO `"Pop.CharField"`!)!
    """
    pat_word = re.compile(r"^(?: [a-z]{1,12}| [A-Z][a-z]{1,10}| [0-9]{1,2}|[.,?!:\n])$")
    ids: List[int] = []
    V = min(int(max_id), int(len(tok)))
    for tid in range(V):
        s = tok.decode([tid], skip_special_tokens=False)
        if not s or "<|" in s or "\ufffd" in s:
            continue
        if pat_word.match(s):
            ids.append(tid)
    return ids


@torch.no_grad()
def build_anchor_perp_projector(X_body: torch.Tensor, X_dec: torch.Tensor, x_sink: torch.Tensor, include_body_mean: bool = True) -> torch.Tensor:
    """Build exact symmetric orthogonal projector `P_perp = I - U_anc U_anc^T` (`[D, D]` fp32) killing `[x_sink, μ_dec (, μ_body)]`!
    - Guarantees `W @ P_perp` has ZERO effect on sink, ZERO effect on `DEC` mean, and (when `include_body_mean=True`) ZERO Euler mean blow-up!
    """
    dev, D = X_body.device, int(X_body.shape[-1])
    vecs = [x_sink.reshape(1, D).double(), X_dec.double().mean(dim=0, keepdim=True)]
    if include_body_mean:
        vecs.append(X_body.double().mean(dim=0, keepdim=True))
    # Also include top-2 principal directions of `X_dec` variation so EVERY prompt's `DEC` token is protected!
    Xd_c = X_dec.double() - X_dec.double().mean(dim=0, keepdim=True)
    if int(Xd_c.shape[0]) >= 4:
        _, _, Vh = torch.linalg.svd(Xd_c, full_matrices=False)
        vecs.append(Vh[:2, :])
    M = torch.cat(vecs, dim=0)  # [k, D]
    Q, _ = torch.linalg.qr(M.T, mode="reduced")  # [D, k] orthonormal
    P_perp = torch.eye(D, dtype=torch.float64, device=dev) - Q @ Q.T
    P_perp = 0.5 * (P_perp + P_perp.T)
    return P_perp.float()


@torch.no_grad()
def compute_exact_routed_residual_jacobians(
    chunks_L: List[Dict[str, torch.Tensor]],
    op_subcur: Dict[str, Any],
    X_body: torch.Tensor,      # [Nb, D] fp32 on GPU
    rw_f: torch.Tensor,        # [E, D] fp32 on GPU
    T_v: float,
    mcap_v: float,
    sc_L: float,
    P_perp: torch.Tensor,      # [D, D] fp32 anchor projector
    n_clusters: int = 1,       # 1 = unrouted W_Jac_perp; 4 = 4-cluster routed analytic Jacobian!
    n_samples: int = 384,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """EXACT Closed-Form Analytic Residual Jacobian (`0` `Y_t` regression, `0` dreams, `no_dc = 0.0`!) for `B ∈ {1, 4}` clusters!
    - Partitions the `E = 256` experts into `B` clusters strictly from pure router weight geometry (`rw_f` top-2 SVD quadrants — 0 tokens!).
    - For each cluster `k`: computes exact `J_k = E_x[ w_k(x) * ∂(f_k^{full}(x) - f_k^{sub}(x)) / ∂x ] @ P_perp`!
    - Returns `(W_jac_B [B, D, D] bf16, cluster_mask [E, B] float32)` where `cluster_mask[e, k] = 1` if expert `e ∈ cluster k`!
    """
    dev = rw_f.device
    E, D = int(rw_f.shape[0]), int(rw_f.shape[1])
    st = max(1, int(X_body.shape[0]) // n_samples)
    X_s = X_body[::st][:n_samples].float()
    N = int(X_s.shape[0])
    P_s = router_probs_any(X_s, rw_f, T_v)  # [N, E]

    # Pure 0-token router weight clustering into `B = n_clusters` clusters:
    cluster_mask = torch.zeros((E, n_clusters), dtype=torch.float32, device=dev)
    if n_clusters == 1:
        cluster_mask[:, 0] = 1.0
    else:
        rw_c = rw_f - rw_f.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(rw_c.double(), full_matrices=False)
        proj2 = (rw_c.double() @ Vh[:2, :].T).float()  # [E, 2]
        m0, m1 = proj2[:, 0].median(), proj2[:, 1].median()
        c_id = (proj2[:, 0] >= m0).long() * 2 + (proj2[:, 1] >= m1).long()  # 0..3
        if n_clusters == 2:
            c_id = (proj2[:, 0] >= m0).long()
        cluster_mask[torch.arange(E, device=dev), c_id.clamp(0, n_clusters - 1)] = 1.0

    # Cluster router probability `P_c [N, B]`, mean cluster probability `mean_pc [B]`:
    P_c = P_s @ cluster_mask  # [N, B]
    mean_pc = P_c.mean(dim=0).clamp_min(1e-6)  # [B]

    # Accumulate `J_full_B [B, D, D]` = `E_x[ sum_{e ∈ k} p_e(x) * ∂f_e^{full}(x)/∂x ] / mean_pc[k]`!
    # Wait: notice `y_res(x) = sum_k p_k(x) * [sum_{e ∈ k} (p_e(x)/p_k(x)) r_e(x)]` ->
    # Weighted by `p_k(x)` so the L2-optimal `J_k` on `p_k(x) * (J_k x)` weights token `x` by `p_k(x)^2`, meaning
    # `J_k = E_x[ sum_{e ∈ k} (p_k(x) * p_e(x)) * ∂r_e(x)/∂x ] / E_x[p_k(x)^2]`!
    # Check `B = 1`: `p_0(x) = 1.0`, so `J_0 = E_x[ sum_e p_e(x) * ∂r_e(x)/∂x ]` — EXACT!!
    denom_k = P_c.pow(2).mean(dim=0).clamp_min(1e-8)  # [B]
    J_B = torch.zeros((n_clusters, D, D), dtype=torch.float64, device=dev)

    # 1. Full 256-expert Jacobian contribution:
    # For neuron `c` of expert `e`: `∂[d * capped_silu(g·x) * (u·x)] / ∂x = d * [(s'(g·x)*(u·x)) g^T + (s(g·x)) u^T]`!
    for ch in chunks_L:
        e0_i, e1_i = int(ch["e0"]), int(ch["e1"])
        gf, uf = ch["g_full"].float(), ch["u_full"].float()
        df = ch["dn_full"].float() * float(sc_L)
        for b0 in range(0, e1_i - e0_i, 16):
            b1 = min(b0 + 16, e1_i - e0_i)
            ec = b1 - b0
            gx = torch.einsum("ecd,nd->enc", gf[b0:b1], X_s)
            ux = torch.einsum("ecd,nd->enc", uf[b0:b1], X_s)
            sv, sd = capped_silu_and_deriv(gx, mcap_v) if mcap_v > 0.0 else (F.silu(gx), torch.sigmoid(gx) * (1.0 + gx * (1.0 - torch.sigmoid(gx))))
            # `cg[e, n, c] = sd * ux`, `cu[e, n, c] = sv`!
            # Weight by `W_en[e, n] = p_e(x_n) * p_{cluster(e)}(x_n)`:
            cm_b = cluster_mask[e0_i + b0 : e0_i + b1]  # [ec, B]
            pc_for_e = P_c @ cm_b.T  # [N, ec]
            w_en = (P_s[:, e0_i + b0 : e0_i + b1] * pc_for_e).T  # [ec, N]
            # Mean over `N`: `w_cg[e, c] = mean_n(w_en[e, n] * sd[e, n, c] * ux[e, n, c])` -> `[ec, 512]`!
            w_cg = (w_en.unsqueeze(-1) * (sd * ux)).mean(dim=1)  # [ec, 512]
            w_cu = (w_en.unsqueeze(-1) * sv).mean(dim=1)          # [ec, 512]
            # Per-cluster sum: `J_k += sum_{e ∈ k} D_e @ diag(w_cg[e]) @ G_e + D_e @ diag(w_cu[e]) @ U_e`!
            for k in range(n_clusters):
                mk = cm_b[:, k] > 0.5
                if not mk.any():
                    continue
                d_k = df[b0:b1][mk]   # [ek, D, 512]
                g_k = gf[b0:b1][mk]   # [ek, 512, D]
                u_k = uf[b0:b1][mk]
                cg_k = w_cg[mk]       # [ek, 512]
                cu_k = w_cu[mk]
                J_B[k].add_(torch.einsum("edc,ec,eck->dk", d_k, cg_k, g_k).double())
                J_B[k].add_(torch.einsum("edc,ec,eck->dk", d_k, cu_k, u_k).double())
            del gx, ux, sv, sd, w_en, w_cg, w_cu
        del gf, uf, df

    # 2. Subtract kept `SubCUR` operator's exact Jacobian (`A_mix` projects target cluster `k` onto kept neurons `m`!):
    # For target cluster `k`: target sum is `sum_{e ∈ k} p_e(x) * sum_b A_mix[e, b] f_sub_b(x)` ->
    # weight on kept neuron `m` (in basis expert `b = keep_e[m]`) for cluster `k` is `p_k(x) * (P_s_k @ A_mix)[n, b]`!
    G_k = op_subcur["G_keep"].float()
    U_k = op_subcur["U_keep"].float()
    D_k = op_subcur["D_keep"].float()
    keep_e = op_subcur["keep_e"]
    A_mix = op_subcur["A_mix_256"].float() if op_subcur.get("A_mix_256") is not None else torch.eye(E, device=dev)
    osc = float(op_subcur.get("out_scale", 1.0))

    gk_s = F.linear(X_s, G_k)  # [N, M]
    uk_s = F.linear(X_s, U_k)
    sv_s, sd_s = capped_silu_and_deriv(gk_s, mcap_v) if mcap_v > 0.0 else (F.silu(gk_s), torch.sigmoid(gk_s) * (1.0 + gk_s * (1.0 - torch.sigmoid(gk_s))))
    for k in range(n_clusters):
        P_sk = P_s * cluster_mask[:, k].unsqueeze(0)        # [N, E]
        P_eff_k = (P_sk @ A_mix) * P_c[:, k : k + 1]        # [N, E]
        w_nm = P_eff_k[:, keep_e] * osc                     # [N, M]
        w_cg = (w_nm * (sd_s * uk_s)).mean(dim=0)           # [M]
        w_cu = (w_nm * sv_s).mean(dim=0)                    # [M]
        J_B[k].sub_((D_k * w_cg.unsqueeze(0)).double() @ G_k.double())
        J_B[k].sub_((D_k * w_cu.unsqueeze(0)).double() @ U_k.double())
    del gk_s, uk_s, sv_s, sd_s

    P_perp_d = P_perp.double()
    for k in range(n_clusters):
        J_B[k] = (J_B[k] / float(denom_k[k].item())) @ P_perp_d
    return J_B.to(torch.bfloat16), cluster_mask


@torch.no_grad()
def fit_anchor_protected_wlin_perp(
    chunks_L: List[Dict[str, torch.Tensor]],
    op_subcur: Dict[str, Any],
    X_body: torch.Tensor,
    rw_f: torch.Tensor,
    T_v: float,
    mcap_v: float,
    sc_L: float,
    P_perp: torch.Tensor,
    lam_rel: float = 0.05,
) -> torch.Tensor:
    """Fit Anchor-Protected `W_lin_perp = W @ P_perp` strictly on `X_perp = X_body @ P_perp` (`no_dc = 0.0`, `0` `DEC/SINK/Mean` bias!)!"""
    dev, D = X_body.device, int(X_body.shape[-1])
    st = max(1, int(X_body.shape[0]) // 2048)
    Xf = X_body[::st][:2048].float()
    Pf = router_probs_any(Xf, rw_f, T_v)
    Yt = eval_chunks_mode(chunks_L, Xf, rw_f, "soft", T_v, mcap_v if mcap_v > 0.0 else None, sc_L)
    Yc = eval_subcur_op(Xf, Pf, op_subcur)
    Res = (Yt - Yc).double()
    Xp = (Xf @ P_perp).double()
    Cxx = (Xp.T @ Xp) / float(Xf.shape[0])
    Cxy = (Xp.T @ Res) / float(Xf.shape[0])
    tr_x = float(torch.diagonal(Cxx).mean().clamp_min(1e-12).item())
    W_T = torch.linalg.solve(Cxx + (lam_rel * tr_x) * torch.eye(D, dtype=torch.float64, device=dev), Cxy)
    W_perp = (W_T.T @ P_perp.double()).to(torch.bfloat16)  # Guarantees `W_perp @ U_anc == 0` to float precision!
    return W_perp


@torch.no_grad()
def eval_63a_op(x: torch.Tensor, p: torch.Tensor, op: Dict[str, Any]) -> torch.Tensor:
    if op.get("is_zero", False):
        return torch.zeros_like(x, dtype=torch.float32)
    y = eval_subcur_op(x, p, op)
    if op.get("W_jac_B") is not None:
        W_B = op["W_jac_B"]        # [B, D, D] bf16
        cm = op["cluster_mask"]    # [E, B] fp32
        gamma = float(op.get("jac_gamma", 0.50))
        xb = x.to(torch.bfloat16)
        B = int(W_B.shape[0])
        if B == 1:
            y = y + gamma * F.linear(xb, W_B[0]).float()
        else:
            pc = torch.matmul(p.float(), cm.float())  # [N, B]
            for k in range(B):
                y = y + (gamma * pc[:, k : k + 1]) * F.linear(xb, W_B[k]).float()
    if op.get("W_lin_perp") is not None:
        alpha_w = float(op.get("wlin_alpha", 1.0))
        y = y + alpha_w * F.linear(x.to(torch.bfloat16), op["W_lin_perp"]).float()
    return y


def est_params_B_63a(ops_40L: List[Dict[str, Any]], D: int = 2048, base_B: float = 1.690) -> float:
    tot = 0
    for op in ops_40L:
        if op.get("is_zero", False):
            continue
        tot += int(op["keep_e"].numel()) * (3 * D)
        if op.get("A_mix_256") is not None:
            tot += int(op["A_mix_256"].numel())
        if op.get("W_jac_B") is not None:
            tot += int(op["W_jac_B"].numel()) + int(op["cluster_mask"].numel())
        if op.get("W_lin_perp") is not None:
            tot += int(op["W_lin_perp"].numel())
    return round(base_B + tot / 1e9, 3)


@torch.no_grad()
def eval_40L_63a(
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
            co = eval_63a_op(mf.float(), px, op).to(engine.dtype)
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
                        co = eval_63a_op(mf.float(), px, op).to(engine.dtype)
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
        D = 32
        Xb, Xd, xs = torch.randn(40, D), torch.randn(10, D), torch.randn(1, D)
        Pp = build_anchor_perp_projector(Xb, Xd, xs, include_body_mean=True)
        assert float((Pp @ xs.T).abs().max().item()) < 1e-5
        assert float((Pp @ Xd.mean(dim=0)).abs().max().item()) < 1e-5
        assert float((Pp @ Xb.mean(dim=0)).abs().max().item()) < 1e-5
        # Budget check for `M=7,360` + `1` matrix (`W_jac_B [1, 2048, 2048]`) -> `2.927B < 2.94B`, and `M=5,312` + `4` matrices -> `2.926B < 2.94B`!
        o1 = [{"is_zero": False, "keep_e": torch.empty(7360), "A_mix_256": torch.empty(256, 256), "W_jac_B": torch.empty(1, 2048, 2048), "cluster_mask": torch.empty(256, 1)} for _ in range(25)] + [make_true_zero_op(2048)] * 15
        o4 = [{"is_zero": False, "keep_e": torch.empty(5312), "A_mix_256": torch.empty(256, 256), "W_jac_B": torch.empty(4, 2048, 2048), "cluster_mask": torch.empty(256, 4)} for _ in range(25)] + [make_true_zero_op(2048)] * 15
        b1, b4 = est_params_B_63a(o1), est_params_B_63a(o4)
        assert b1 < 2.94 and b4 < 2.94
        print(f"[zt_iter63a SMOKE PASS] Anchor P_perp exact zero on sink/dec/body | B1={b1:.3f}B < 2.94B | B4={b4:.3f}B < 2.94B!")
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
    ids_s17, dec_s17_i = build_clean_wgraph_dualrole(engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, ww_vocab, n_seqs=160, u_len=20, a_len=20, top_k=8, temp=0.70, seed=631)
    print(f"  [Whole-Word S17 Vocab] {len(ww_vocab)} strict space-prefixed words (max_id=8192)", flush=True)
    print(f"  [S17 sample 0] {tok.decode(ids_s17[0].tolist(), skip_special_tokens=False)[:190]!r}", flush=True)
    print(f"  [S17 sample 1] {tok.decode(ids_s17[1].tolist(), skip_special_tokens=False)[:190]!r}", flush=True)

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

    # Intrinsic median scales `sc_50_65` (~12s):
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
    # PART 1 + PART 2 BUILD IN ONE PASS OVER `L00..24` (~85s!):
    # =========================================================================
    print("\n=== [PART 1: ANCHOR-PROTECTED `W_Jac_perp (B=1 & B=4)` & `W_lin_perp` ON WHOLE-WORD `S17` (`2.93B`)] ===", flush=True)
    def _to_cpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in op.items()}
    def _to_gpu(op: Dict[str, Any]) -> Dict[str, Any]:
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in op.items()}

    zero_15_cpu = [make_true_zero_op(D) for _ in range(15)]

    ops_a1_s17_only: List[Dict[str, Any]] = []
    ops_a2_jac1_g50: List[Dict[str, Any]] = []
    ops_a3_jac1_g100: List[Dict[str, Any]] = []
    ops_a4_jac4_g50: List[Dict[str, Any]] = []
    ops_a5_wlin_perp: List[Dict[str, Any]] = []
    ops_a6_wlin_perp_half: List[Dict[str, Any]] = []
    p1_xray: Dict[str, Any] = {}

    for L in range(25):
        Tv, mc, sc = T_50_65[L], mc_25[L], sc_50_65[L]
        rw_f = engine.layers[L].mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        Wg_L = W_g_25[L].to(dev)
        b17 = precompute_layer_cone_bundle(chunks_L, m_s17[L], dec_s17_i, rw_f, Tv, mc, sc, W_g=Wg_L, n_gram=384)
        b17_w05 = dict(b17); b17_w05["w_r"] = b17["w_r"].clamp_min(1e-12).pow(0.5)

        mf_L = m_s17[L].to(dev).float()
        Xb_L, Xd_L, xs_L = mf_L[:, 1:, :].reshape(-1, D), mf_L[:, dec_s17_i, :], mf_L[:, 0, :].mean(dim=0, keepdim=True)
        P_perp_L = build_anchor_perp_projector(Xb_L, Xd_L, xs_L, include_body_mean=True)

        # Base `A1`: Pure `S17` `Wr05 MixedK12` (`8,064` neurons, `0` W_lin/W_jac -> `2.930B`)!
        o_base = build_cone_mixed_ops_from_bundle(chunks_L, b17_w05, mc, sc, M_total=8064, K_whole=12, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        ops_a1_s17_only.append(_to_cpu(o_base))

        # `M = 7,360` (`11` whole + `1,728` free) + 1 `[2048, 2048]` matrix -> `2.927B < 2.94B`!
        o_7k = build_cone_mixed_ops_from_bundle(chunks_L, b17_w05, mc, sc, M_total=7360, K_whole=11, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        W_j1, cm1 = compute_exact_routed_residual_jacobians(chunks_L, o_7k, Xb_L, rw_f, Tv, mc, sc, P_perp_L, n_clusters=1, n_samples=384)
        W_lp = fit_anchor_protected_wlin_perp(chunks_L, o_7k, Xb_L, rw_f, Tv, mc, sc, P_perp_L, lam_rel=0.05)

        o_j1_50 = dict(o_7k); o_j1_50["W_jac_B"] = W_j1; o_j1_50["cluster_mask"] = cm1; o_j1_50["jac_gamma"] = 0.50
        o_j1_100 = dict(o_7k); o_j1_100["W_jac_B"] = W_j1; o_j1_100["cluster_mask"] = cm1; o_j1_100["jac_gamma"] = 0.85
        o_wl_100 = dict(o_7k); o_wl_100["W_lin_perp"] = W_lp; o_wl_100["wlin_alpha"] = 1.00
        o_wl_050 = dict(o_7k); o_wl_050["W_lin_perp"] = W_lp; o_wl_050["wlin_alpha"] = 0.60

        # `M = 5,312` (`8` whole + `1,216` free) + `B = 4` Routed Analytic Jacobians (`4 × 4.19M`) -> `2.926B < 2.94B`!
        o_5k = build_cone_mixed_ops_from_bundle(chunks_L, b17_w05, mc, sc, M_total=5312, K_whole=8, W_g=Wg_L, configs=[("a0", 0.0, 0.015, 0.002, 0.0, 1.0)])["a0"]
        W_j4, cm4 = compute_exact_routed_residual_jacobians(chunks_L, o_5k, Xb_L, rw_f, Tv, mc, sc, P_perp_L, n_clusters=4, n_samples=384)
        o_j4_50 = dict(o_5k); o_j4_50["W_jac_B"] = W_j4; o_j4_50["cluster_mask"] = cm4; o_j4_50["jac_gamma"] = 0.50

        # Recompute exact `body_rms_ratio` AFTER adding `W_jac_B` / `W_lin_perp`!
        for ox in (o_j1_50, o_j1_100, o_j4_50, o_wl_100, o_wl_050):
            yp_c = eval_63a_op(b17["xb_chk"], b17["pb_chk"], ox)
            ox["body_rms_ratio"] = round(float(yp_c.norm().item() / b17["yt_chk_norm"]), 4)

        ops_a2_jac1_g50.append(_to_cpu(o_j1_50))
        ops_a3_jac1_g100.append(_to_cpu(o_j1_100))
        ops_a4_jac4_g50.append(_to_cpu(o_j4_50))
        ops_a5_wlin_perp.append(_to_cpu(o_wl_100))
        ops_a6_wlin_perp_half.append(_to_cpu(o_wl_050))

        if L in (0, 3, 5, 9, 15, 21):
            x_b, x_d = unseen_in[L]["body"].to(dev), unseen_in[L]["dec"].to(dev)
            p_b, p_d = router_probs_any(x_b, rw_f, Tv), router_probs_any(x_d, rw_f, Tv)
            yt_b = eval_chunks_mode(chunks_L, x_b, rw_f, "soft", Tv, mc, sc)
            yt_d = eval_chunks_mode(chunks_L, x_d, rw_f, "soft", Tv, mc, sc)
            print(f"  L{L:02d} (T={Tv}):", flush=True)
            row_x: Dict[str, Any] = {}
            for tag, op_l in (("A1_S17_NoW", o_base), ("A2_Jac1_g50", o_j1_50), ("A3_Jac1_g85", o_j1_100), ("A4_Jac4_g50", o_j4_50), ("A5_WlinP_100", o_wl_100), ("A6_WlinP_060", o_wl_050)):
                yp_b, yp_d = eval_63a_op(x_b, p_b, op_l), eval_63a_op(x_d, p_d, op_l)
                rb, rmb = _r2(yt_b, yp_b); bc = _cent_r2(yt_b, yp_b); bg, _ = _r2(yt_b @ Wg_L, yp_b @ Wg_L); rd, _ = _r2(yt_d, yp_d)
                row_x[tag] = {"B_unc": rb, "B_cent": bc, "B_gsys": bg, "rms": rmb, "DEC": rd}
                print(f"    {tag:<14} | B_unc={rb:+.4f} B_cent={bc:+.4f} B_gsys={bg:+.4f} ({rmb:.2f}x) | DEC={rd:+.4f}", flush=True)
            p1_xray[f"L{L:02d}"] = row_x
        del chunks_L, Wg_L, b17, b17_w05, P_perp_L, Xb_L, Xd_L, xs_L, mf_L
    del m_s17
    torch.cuda.empty_cache()

    print("\n=== [PART 2: FULL-40L + LIVE SOCRATIC (`<= 2.93B`, ANCHOR-PROTECTED `W_Jac_perp` & `W_lin_perp` ON WHOLE-WORD `S17`!)] ===", flush=True)
    candidates = [
        ("A1_S17_WholeWord_Wr05_M12_EnC", apply_energy_conservation(ops_a1_s17_only, 1.00, 2.20) + zero_15_cpu),
        ("A2_Jac1_Perp_g50_0Reg_EnC", apply_energy_conservation(ops_a2_jac1_g50, 0.75, 1.60) + zero_15_cpu),
        ("A3_Jac1_Perp_g85_0Reg_NoEnC", ops_a3_jac1_g100 + zero_15_cpu),
        ("A4_RoutedJac4_Perp_g50_0Reg_EnC", apply_energy_conservation(ops_a4_jac4_g50, 0.75, 1.60) + zero_15_cpu),
        ("A5_S17_WlinPerp_100_NoEnC", ops_a5_wlin_perp + zero_15_cpu),
        ("A5b_S17_WlinPerp_100_MildEnC", apply_energy_conservation(ops_a5_wlin_perp, 0.60, 1.40) + zero_15_cpu),
        ("A6_S17_WlinPerp_060_MildEnC", apply_energy_conservation(ops_a6_wlin_perp_half, 0.75, 1.60) + zero_15_cpu),
    ]

    core_res: Dict[str, Any] = {}
    best_key = (-1.0, -99.0)
    best_name = ""
    best_ops: Optional[List[Dict[str, Any]]] = None
    verified_saved = False

    for cname, ops_c in candidates:
        est_B = est_params_B_63a(ops_c, D=D, base_B=1.690)
        ev = eval_40L_63a(engine, [_to_gpu(o) for o in ops_c], T_50_65, probes, ids_p, am_p, lp_list, h_ref_40=h_ref_5065, run_socratic=True, max_new_tokens=96)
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
            torch.save({"name": cname, "est_B": est_B, "T_list": T_50_65, "ops_40L": ops_c, "metrics": core_res[cname]}, str(IMMUTABLE_63A_SNAP))
            verified_saved = True
            print(f"\n  *** [IMMUTABLE VERIFIED CHECKPOINT SAVED!] -> {IMMUTABLE_63A_SNAP} ({cname}, {est_B:.3f}B, t1={100*ov['top1_acc']:.1f}%) ***", flush=True)

    if best_ops is not None:
        torch.save({"name": best_name, "T_list": T_50_65, "ops_40L": best_ops}, str(OPS_63A_CACHE))

    out = {
        "phase": "zt_iter63a_anchor_protected_routed_jacobian_and_wholeword_2p93B",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_name": best_name,
        "verified_saved": verified_saved,
        "p1_xray": p1_xray,
        "core_res": core_res,
    }
    _atomic_json_save(out, out_dir / "zt_iter63a_anchor_protected_routed_jacobian_and_wholeword_2p93B.json")
    print(f"\n[DONE] ZT-Iter 63A complete in {(time.time() - t0)/60.0:.2f} min! Best(<2.94B)={best_name}", flush=True)


if __name__ == "__main__":
    main()
