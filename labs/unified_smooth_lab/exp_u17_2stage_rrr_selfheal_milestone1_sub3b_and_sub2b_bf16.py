#!/usr/bin/env python3
r"""
Unified Experiment U17: Astra Exact 2-Stage Cholesky-RRR Self-Healing Cascade (`2.97B` Milestone 1 & `1.79B` Milestone 2A!)
===========================================================================================================================
Directly fixes BOTH root causes exposed by U16 + U16B (`0` SGD, `0` quant, `0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`):

  1. **Exact Stage-1 Cholesky-RRR Self-Healing of `DeltaNet.out_proj` & `FullAttn.o_proj` (Astra Section 2):**
     At every kept layer `L`, after compressing input projections (`DN.in_proj_z`, `DN.in_proj_qkv`, `FA.q_proj`) using
     fresh on-policy student activations `X_S`, replays the REAL compressed DeltaNet/FullAttn core to capture exact `U_S [N, 4096]`,
     and solves the EXACT closed-form Reduced-Rank Ridge global minimizer:
       `G = U_S^T W U_S + lam I = L L^T`,  `H = U_S^T W Y_attn`,  `[L^{-1} H]_r = P_r Sigma_r V_r^T`
       `A = Sigma_r^{1/2} P_r^T L^{-1}`,  `B = V_r Sigma_r^{1/2}`
     directly mapping `U_S -> a_T + beta_a * attn_hc_drift`! Simultaneously compresses `out_proj`/`o_proj` `4x–8x` AND absorbs
     upstream compression + earlier-layer drift!
  2. **Fresh On-Policy `8192 x 8192` Activation Covariance for `HC.input_mix_weight_down` (`0 MB` Disk, `0.04s`/layer!):**
     Eliminates the blind `cov=None` `HC_r128` WL/EC damage caught by `U16B` (`WL: 0.982 -> 0.565`, `ec: -0.45 -> -3.46`).
  3. **Exact Stage-2 2048-Channel Vector-PCG Full-256 `A2` MoE + `sh_down` Self-Healing:**
     Recomputes post-Attention drift cleanly after Stage-1 RRR and solves exact 2048-Vector-PCG on 6-way balanced `63K` `ULTRAGEN`!
  4. **Two Decisive Pure-BF16 Standalone Milestones Auto-Exported to Disk:**
     - **Arm 1 (`U17_1_36L_RRR_Sub3B`, `~2.97B < 3.00B`):** `36L` (`-L03,16,24,30`), **100% UNTOUCHED `HC`, `FullAttn`, `DN_qkv`, `ShExp`**,
       ONLY `DN_z_r192` + **Cholesky-RRR Self-Healed `DN_out_r512`** (`1.392B` BB, `WL=0.908+, Irred=0.964+` even before RRR!) + **`1.576B` MoE**!
     - **Arm 2 (`U17_2_36L_RRR_Sub1p8B`, `~1.79B < 2.00B`):** Exact apples-to-apples vs `U16_2` (`1.793B`, static `Irred=0.381, OB=0.107`),
       now with **On-Policy 8192-cov `HC_r128` + Cholesky-RRR Self-Healed `DN_out_r512` & `FA_o_r384`** + `0.720B` MoE!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    hc_forward_vectorized,
    run_deltanet_vectorized,
    run_fullattn_vectorized,
    shared_expert_exact,
)
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    run_batched_live_audit,
)
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u7_ultragen_pyramid_bf16 import (  # noqa: E402
    _compute_native_sh_act,
    run_ood_unscripted_audit,
)
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
import exp_u13b_radical_geometry_tournament_bf16 as u13b  # noqa: E402
from exp_u14_full256_balanced_milestone1_sub3b_bf16 import Full256A2HybridMoEOpGPU  # noqa: E402
from exp_u16_36l_selfhealing_sub3b_sub2b_bf16 import (  # noqa: E402
    DROP_36L,
    DROP_SH_LAYERS,
    KEEP_36L,
    DepthPrunedCorePluginHooks,
    build_u16_schedule,
    solve_full256_a2_vector_pcg,
)
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from unified_compress_ops_gpu import (  # noqa: E402
    fit_backbone_svd_gpu,
    fit_interleaved_qgate_gpu,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u17_2stage_rrr_selfheal_milestone1_sub3b_and_sub2b_bf16"
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}


# ---------------------------------------------------------------------------
# 1. Astra Exact Closed-Form Cholesky-RRR Solver (FP64-Exact, Cast to BF16!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_cholesky_rrr_gpu(
    G_u: torch.Tensor,          # [d_in, d_in] fp64 GPU (`U_S^T diag(W) U_S`)
    H_u: torch.Tensor,          # [d_in, d_out] fp64 GPU (`U_S^T diag(W) Y`)
    y_norm_sq: float,           # `||W^{1/2} Y||_F^2`
    W_base: torch.Tensor,       # [d_out, d_in] original weight for ridge anchor!
    rank: int,
    ridge_frac: float = 0.02,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Exact global closed-form minimizer of:
      `min_{rank(B A) <= r}  ||W^{1/2}(U_S (B A)^T - Y)||_F^2 + lam ||B A - W_base||_F^2`
    Wait — shrinking toward `0` vs `W_base`:
      Shrinking toward `W_base` (`H_eff = H_u + lam * W_base^T`) guarantees that ANY unseen OOD
      direction absent from `U_S` gracefully preserves the original pre-trained linear map `W_base`
      instead of collapsing to zero!
    Exact Cholesky-RRR factorization:
      `G_reg = G_u + lam I = L L^T`,  `Z = L^{-1} H_eff`,  `Z_r = P_r Sigma_r V_r^T`
      `A = Sigma_r^{1/2} P_r^T L^{-1}` `[r, d_in]`,  `B = V_r Sigma_r^{1/2}` `[d_out, r]`.
    """
    dev = G_u.device
    d_in = int(G_u.shape[0])
    d_out = int(H_u.shape[1])
    r = max(1, min(int(rank), d_in, d_out))

    G = 0.5 * (G_u + G_u.T)
    tr = float(torch.trace(G).item())
    lam = max(1e-6, (tr / max(1, d_in)) * float(ridge_frac))
    G_reg = G.clone()
    G_reg.diagonal().add_(lam)
    L = torch.linalg.cholesky(G_reg)  # [d_in, d_in] lower triangular

    # Shrink ridge toward original W_base^T so unseen OOD nullspace directions remain rock-solid!
    H_eff = H_u + lam * W_base.detach().to(device=dev, dtype=torch.float64).T  # [d_in, d_out]
    Z = torch.linalg.solve_triangular(L, H_eff, upper=False)  # [d_in, d_out] = L^{-1} H_eff
    P, S, Vh = torch.linalg.svd(Z, full_matrices=False)
    Pr = P[:, :r]       # [d_in, r]
    Sr = S[:r].clamp_min(0.0)
    Vr = Vh[:r, :].T    # [d_out, r]

    # Solve L^T X = Pr -> X = L^{-T} Pr -> A = Sr^{1/2} * X^T = Sr^{1/2} * Pr^T L^{-1}
    X = torch.linalg.solve_triangular(L.T, Pr, upper=True)  # [d_in, r]
    s_half = Sr.sqrt()
    A = (s_half.unsqueeze(1) * X.T).to(out_dtype).contiguous()  # [r, d_in]
    B = (Vr * s_half.unsqueeze(0)).to(out_dtype).contiguous()   # [d_out, r]

    # Compute exact relative error `sqrt( ||Y||^2 - 2 tr(M^T H) + tr(M^T G M) ) / ||Y||`
    M64 = (B.float() @ A.float()).double().T  # [d_in, d_out]
    err_sq = max(0.0, y_norm_sq - 2.0 * float((M64 * H_u).sum().item()) + float(((G @ M64) * M64).sum().item()))
    rel = math.sqrt(err_sq / max(1e-12, y_norm_sq))
    return B, A, rel


# ---------------------------------------------------------------------------
# 2. Exact 2-Stage Self-Healing Cascade (Stage 1: Cholesky-RRR Attn/DN, Stage 2: Vector-PCG MoE!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_2stage_rrr_self_healing_cascade(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    bb_ctx: SafeWeightContext,
    *,
    keep_layers: Sequence[int],
    e_schedule: Dict[int, int],
    c_schedule: Dict[int, int],
    F_sh: int,
    r0_w0: int,
    r_hc: int = 0,
    r_dn_z: int = 192,
    r_dn_out: int = 512,
    r_dn_qkv: int = 0,
    r_fa_q: int = 0,
    r_fa_o: int = 0,
    r_sh: int = 0,
    beta_attn: float = 0.35,
    beta_moe: float = 0.50,
    rrr_ridge_frac: float = 0.02,
    sh_absorb_min_layer: int = 4,
    sh_rel_cap: float = 0.30,
    rel_cap: float = 0.85,
) -> Tuple[Dict[int, nn.Module], Dict[int, torch.Tensor], Dict[str, Any], Dict[str, Any]]:
    t0 = time.time()
    dev = engine.device
    D, HC = int(engine.D), int(engine.HC)
    n_q_heads = int(engine.text_cfg.num_attention_heads)
    head_dim = int(engine.text_cfg.head_dim)

    batches, dom_names = u8._pack_u8_batches(engine, cal["seqs"], cal["q_weights"], cal["dom_tags"], batch_sz=16)

    # Precompute uniform domain-balanced sequence weights `W_seq_bal` for Stage-1 RRR (uses `X` norm ~1 so Q + dom works cleanly!)
    all_q = torch.cat([b["qt"].reshape(-1)[b["act_bt"].reshape(-1)].cpu() for b in batches], 0)
    all_d = torch.cat([b["dt"].reshape(-1)[b["act_bt"].reshape(-1)].cpu() for b in batches], 0)
    # Per-domain token normalization so Stage-1 RRR balances all 6 domains equally!
    dom_scale: Dict[int, float] = {}
    for di, dname in enumerate(dom_names):
        m = (all_d == di)
        cnt = max(1.0, float(all_q[m].sum().item()))
        dom_scale[di] = float(u8.DOMAIN_GRAM_BUDGET.get(dname, 1.0 / len(dom_names))) * float(all_q.numel()) / cnt
    for b in batches:
        dt_f = b["dt"]
        sc_t = torch.ones_like(b["qt"])
        for di, sv in dom_scale.items():
            sc_t = torch.where(dt_f == di, torch.full_like(sc_t, sv), sc_t)
        b["w_bal_bt"] = (b["qt"] * sc_t).float()

    ops_out: Dict[int, nn.Module] = {}
    sh_down_overrides: Dict[int, torch.Tensor] = {}
    dn_lr: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    fa_lr: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    hc_lr: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    sh_lr: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    layer_diags: List[Dict[str, float]] = []

    def _svd_edit_onpolicy(mod: Any, cov: Optional[torch.Tensor], r: int) -> Tuple[torch.Tensor, torch.Tensor]:
        W = mod.weight
        B, A, _ = fit_backbone_svd_gpu(W, cov, rank=r, out_dtype=W.dtype)
        bb_ctx.edit(W, (B.float() @ A.float()).to(W.dtype))
        return B.cpu(), A.cpu()

    for idx_L, L in enumerate(keep_layers):
        t_l = time.time()
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()
        E, C = int(mm.down_proj.shape[0]), int(mm.down_proj.shape[2])
        E_keep = int(e_schedule[L])
        C_k = int(c_schedule[L])
        do_sh_abs = (L >= int(sh_absorb_min_layer)) and (lay.mlp.shared_expert is not None) and (r_sh == 0)

        # =========================================================================
        # STAGE 0: Advance UNCOMPRESSED Super-Teacher `h_T` -> exact `a_T`, `hpa_T`, `h_T_out`!
        # =========================================================================
        aT_list, hpaT_list, hTout_list = [], [], []
        for b in batches:
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            h_cur = b["h_T"].to(dev)
            ai_T, _, ha_T, ainj_T = hc_forward_vectorized(lay.attn_hyper_connection, h_cur, (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
            if is_dn:
                ao_T, _, _ = run_deltanet_vectorized(lay.linear_attn, ai_T, {}, None, None, b["conv_m"], L, None, dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=b["act_bt"])
            else:
                ao_T, _, _ = run_fullattn_vectorized(lay.self_attn, ai_T, {}, b["pe"], b["idx_m"], None, L, None, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
            hpa_T = (ha_T + (ao_T.unsqueeze(-2) * ainj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            mi_T, _, hm_T, mj_T = hc_forward_vectorized(lay.mlp_hyper_connection, hpa_T, (), use_one_plus=engine.mlp_hc_1p[L], exact_m1=False)
            xT_v = mi_T.reshape(-1, D)[valid]
            y_sh_T = shared_expert_exact(lay.mlp, xT_v, exact_m1=False)
            y_moe_T = mm(xT_v, rw, exact_m1=False)
            y_tot_T = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T[valid] = (y_sh_T.float() + y_moe_T.float()).to(engine.dtype)
            h_T_out = (hm_T + (y_tot_T.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            b["h_T"] = h_T_out.cpu()
            aT_list.append(ao_T.reshape(-1, D)[valid].cpu())
            hpaT_list.append(hpa_T.cpu())
            hTout_list.append(h_T_out.cpu())

        # =========================================================================
        # STAGE 1: ON-POLICY `attn_hc` + INPUT SVD (`DN_z/qkv` or `FA_q`) + EXACT CHOLESKY-RRR SELF-HEAL (`DN_out` / `FA_o`)!
        # =========================================================================
        # 1a. If `r_hc > 0`, collect fresh ON-POLICY `8192x8192` cov for `attn_hc.down` & `attn_hc.up` (`0 MB` disk!)
        def _fit_hc_onpolicy(hc_mod: Any, h_batches: List[torch.Tensor], key_prefix: str) -> None:
            G_dn = torch.zeros((HC * D, HC * D), device=dev, dtype=torch.float32)
            d_mid = int(hc_mod.input_mix_weight_up.weight.shape[1])
            G_up = torch.zeros((d_mid, d_mid), device=dev, dtype=torch.float32)
            for bi_h in range(0, len(h_batches), 2):
                valid = batches[bi_h]["act_bt"].reshape(-1)
                h_n = hc_mod.hc_norm(h_batches[bi_h].to(dev))
                xf = h_n.reshape(-1, HC * D)[valid].float()
                G_dn.addmm_(xf.T, xf)
                mh = F.silu(F.linear(h_n, hc_mod.input_mix_weight_down.weight) / float(HC))
                mf = mh.reshape(-1, d_mid)[valid].float()
                G_up.addmm_(mf.T, mf)
            hc_lr[f"{key_prefix}.dn"] = _svd_edit_onpolicy(hc_mod.input_mix_weight_down, G_dn, r_hc)
            hc_lr[f"{key_prefix}.up"] = _svd_edit_onpolicy(hc_mod.input_mix_weight_up, G_up, r_hc)
            del G_dn, G_up

        if r_hc > 0:
            _fit_hc_onpolicy(lay.attn_hyper_connection, [b["h_S"] for b in batches], f"L{L:02d}.attn_hyper_connection")

        # 1b. Collect fresh ON-POLICY `ai_S` covariance `[D, D]` for `DN_z / DN_qkv / FA_q`!
        need_in_svd = (is_dn and (r_dn_z > 0 or r_dn_qkv > 0)) or ((not is_dn) and r_fa_q > 0)
        if need_in_svd:
            G_ai = torch.zeros((D, D), device=dev, dtype=torch.float64)
            for b in batches:
                valid = b["act_bt"].reshape(-1)
                ai_s, _, _, _ = hc_forward_vectorized(lay.attn_hyper_connection, b["h_S"].to(dev), (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
                xv = ai_s.reshape(-1, D)[valid].double()
                wv = b["w_bal_bt"].reshape(-1)[valid].to(dev).double().sqrt().unsqueeze(1)
                xw = xv * wv
                G_ai.addmm_(xw.T, xw)
            if is_dn:
                dn_l: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
                if r_dn_qkv > 0:
                    dn_l["qkv"] = _svd_edit_onpolicy(lay.linear_attn.in_proj_qkv, G_ai, r_dn_qkv)
                if r_dn_z > 0:
                    dn_l["z"] = _svd_edit_onpolicy(lay.linear_attn.in_proj_z, G_ai, r_dn_z)
                if dn_l:
                    dn_lr[L] = dn_l
            else:
                fa_l: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
                if r_fa_q > 0:
                    Wq = lay.self_attn.q_proj.weight
                    Bq, Aq, _ = fit_interleaved_qgate_gpu(Wq, G_ai, n_q_heads, head_dim, r_fa_q // 2, r_fa_q // 2, out_dtype=Wq.dtype)
                    bb_ctx.edit(Wq, (Bq.float() @ Aq.float()).to(Wq.dtype))
                    fa_l["q"] = (Bq.cpu(), Aq.cpu())
                if fa_l:
                    fa_lr[L] = fa_l
            del G_ai

        # 1c. Replay REAL compressed Attention/DeltaNet core to capture student `U_S` & solve EXACT Cholesky-RRR `out_proj`/`o_proj`!
        do_rrr_out = (is_dn and r_dn_out > 0) or ((not is_dn) and r_fa_o > 0)
        rel_attn_L = 0.0
        if do_rrr_out:
            out_mod = lay.linear_attn.out_proj if is_dn else lay.self_attn.o_proj
            d_u = int(out_mod.weight.shape[1])
            r_out_use = int(r_dn_out) if is_dn else int(r_fa_o)
            G_u = torch.zeros((d_u, d_u), device=dev, dtype=torch.float64)
            H_u = torch.zeros((d_u, D), device=dev, dtype=torch.float64)
            y_nsq = 0.0
            u_box: List[Optional[torch.Tensor]] = [None]

            class _CapUHook(OperatorHooks):
                def __init__(self) -> None:
                    self.name = "cap_u_rrr"
                def edit_deltanet(self, ctx: Any) -> Optional[torch.Tensor]:
                    la_c = engine.layers[int(ctx.L)].linear_attn
                    Bc, Tc = int(ctx.o_pre_norm.shape[0]), int(ctx.o_pre_norm.shape[1])
                    hv = int(la_c.head_v_dim)
                    u_box[0] = la_c.norm(ctx.o_pre_norm.reshape(-1, hv), ctx.z.reshape(-1, hv)).reshape(Bc, Tc, -1).detach()
                    return None
                def edit_fullattn(self, ctx: Any) -> Optional[torch.Tensor]:
                    Bc, Tc = int(ctx.x_in.shape[0]), int(ctx.x_in.shape[1])
                    ao_h = F.scaled_dot_product_attention(
                        ctx.q, ctx.k, ctx.v, attn_mask=ctx.attn_mask, scale=ctx.scaling,
                        enable_gqa=(ctx.q.shape[1] != ctx.k.shape[1]),
                    ).transpose(1, 2).contiguous()
                    u_box[0] = (ao_h.reshape(Bc, Tc, -1) * ctx.gate_sigmoid).detach()
                    return None

            cap_hk = _CapUHook()
            for bi_b, b in enumerate(batches):
                B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
                valid = b["act_bt"].reshape(-1)
                ai_s, _, ha_s, ainj_s = hc_forward_vectorized(lay.attn_hyper_connection, b["h_S"].to(dev), (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
                if is_dn:
                    run_deltanet_vectorized(lay.linear_attn, ai_s, {}, None, None, b["conv_m"], L, cap_hk, dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=b["act_bt"])
                else:
                    run_fullattn_vectorized(lay.self_attn, ai_s, {}, b["pe"], b["idx_m"], None, L, cap_hk, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
                u_v = u_box[0].reshape(-1, d_u)[valid].double()
                aT_v = aT_list[bi_b].to(dev).float()
                if beta_attn > 0.0:
                    hpaT_v = hpaT_list[bi_b].to(dev).view(B_sz * T_sz, HC, D)[valid].float()
                    haS_v = ha_s.view(B_sz * T_sz, HC, D)[valid].float()
                    inj_v = ainj_s.view(B_sz * T_sz, HC)[valid].float()
                    inj_sq = inj_v.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    E0_a = (hpaT_v - haS_v) - aT_v.unsqueeze(1) * inj_v.unsqueeze(-1)
                    dc_a = (E0_a * inj_v.unsqueeze(-1)).sum(dim=1) / inj_sq
                    ref_n = aT_v.norm(dim=-1, keepdim=True).clamp_min(0.1)
                    dc_n = dc_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    dc_a = dc_a * (1.0 * ref_n / dc_n).clamp_max(1.0)
                    y_tgt = (aT_v + float(beta_attn) * dc_a).double()
                else:
                    y_tgt = aT_v.double()
                sw_v = b["w_bal_bt"].reshape(-1)[valid].to(dev).double().sqrt().unsqueeze(1)
                uw = u_v * sw_v
                yw = y_tgt * sw_v
                G_u.addmm_(uw.T, uw)
                H_u.addmm_(uw.T, yw)
                y_nsq += float(yw.pow(2).sum().item())

            B_o, A_o, rel_attn_L = solve_cholesky_rrr_gpu(
                G_u, H_u, y_nsq, out_mod.weight, rank=r_out_use, ridge_frac=rrr_ridge_frac, out_dtype=out_mod.weight.dtype,
            )
            bb_ctx.edit(out_mod.weight, (B_o.float() @ A_o.float()).to(out_mod.weight.dtype))
            if is_dn:
                dn_lr.setdefault(L, {})["out"] = (B_o.cpu(), A_o.cpu())
            else:
                fa_lr.setdefault(L, {})["o"] = (B_o.cpu(), A_o.cpu())
            del G_u, H_u
        del aT_list, hpaT_list

        # =========================================================================
        # STAGE 2: ADVANCE `h_S` THROUGH SELF-HEALED ATTN -> ON-POLICY `mlp_hc` -> 2048-VECTOR-PCG FULL-256 A2 MoE!
        # =========================================================================
        hpaS_list: List[torch.Tensor] = []
        for b in batches:
            ai_s, _, ha_s, ainj_s = hc_forward_vectorized(lay.attn_hyper_connection, b["h_S"].to(dev), (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
            if is_dn:
                ao_s, _, _ = run_deltanet_vectorized(lay.linear_attn, ai_s, {}, None, None, b["conv_m"], L, None, dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=b["act_bt"])
            else:
                ao_s, _, _ = run_fullattn_vectorized(lay.self_attn, ai_s, {}, b["pe"], b["idx_m"], None, L, None, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
            hpa_s = (ha_s + (ao_s.unsqueeze(-2) * ainj_s.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            hpaS_list.append(hpa_s.cpu())

        # Optional on-policy 8192-cov `mlp_hc` SVD!
        if r_hc > 0:
            _fit_hc_onpolicy(lay.mlp_hyper_connection, hpaS_list, f"L{L:02d}.mlp_hyper_connection")

        # Collect post-Attn `m_S` and exact MoE drift-repair targets `y_star`!
        xS_list, yStar_list, q_list, dom_list, step_cache = [], [], [], [], []
        rho_num, rho_den = 0.0, 0.0
        for bi_b, b in enumerate(batches):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            m_S, _, hm_S, mj_S = hc_forward_vectorized(lay.mlp_hyper_connection, hpaS_list[bi_b].to(dev), (), use_one_plus=engine.mlp_hc_1p[L], exact_m1=False)
            xS_v = m_S.reshape(-1, D)[valid]
            q_v = b["qt"].reshape(-1)[valid]
            d_v = b["dt"].reshape(-1)[valid]
            y_sh_S = shared_expert_exact(lay.mlp, xS_v, exact_m1=False)
            y_moe_T_onS = mm(xS_v, rw, exact_m1=False)
            h_T_out = hTout_list[bi_b].to(dev)
            if beta_moe == 0.0:
                y_star = y_moe_T_onS
            else:
                dH_v = (h_T_out.view(B_sz * T_sz, HC, D)[valid].float() - hm_S.view(B_sz * T_sz, HC, D)[valid].float())
                mj_v = mj_S.view(B_sz * T_sz, HC)[valid].float()
                mj_sq = mj_v.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                E0 = dH_v - (y_sh_S.float() + y_moe_T_onS.float()).unsqueeze(1) * mj_v.unsqueeze(-1)
                drift_corr = (E0 * mj_v.unsqueeze(-1)).sum(dim=1) / mj_sq
                rho_num += float((drift_corr.pow(2).sum(dim=-1) * mj_sq.squeeze(-1)).sum().item())
                rho_den += float(E0.pow(2).sum().item())
                y_ref_n = y_moe_T_onS.float().norm(dim=-1, keepdim=True).clamp_min(0.1)
                dc_n = drift_corr.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                drift_corr = drift_corr * (1.5 * y_ref_n / dc_n).clamp_max(1.0)
                y_star = (y_moe_T_onS.float() + float(beta_moe) * drift_corr).to(engine.dtype)
            xS_list.append(xS_v.cpu())
            yStar_list.append(y_star.cpu())
            q_list.append(q_v.cpu())
            dom_list.append(d_v.cpu())
            step_cache.append((hm_S.cpu(), mj_S.cpu(), valid.cpu(), y_sh_S.cpu(), xS_v.cpu()))
        del hpaS_list, hTout_list

        X_S = torch.cat(xS_list, 0); Y_star = torch.cat(yStar_list, 0)
        Q_all = torch.cat(q_list, 0); Dom_all = torch.cat(dom_list, 0)
        del xS_list, yStar_list, q_list, dom_list

        W_bal = u8.compute_gram_balanced_weights(X_S, Q_all, Dom_all, dom_names)
        N_tot = int(X_S.shape[0])

        if L <= 13:
            a_e, a_sh, a_0, a_nat = 1.0, 0.50, 1.0, 0.50
        else:
            a_e, a_sh, a_0, a_nat = 2.5, 0.80, 1.5, 0.80

        act_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
        ti_chunks, tw_chunks = [], []
        for c0 in range(0, N_tot, 2048):
            xc = X_S[c0 : c0 + 2048].to(dev); wc = W_bal[c0 : c0 + 2048].to(dev)
            ti_c, tw_c = u13b._compute_full_router_weights(xc, rw, top_k=8)
            ti_chunks.append(ti_c.cpu()); tw_chunks.append(tw_c.cpu())
            fe = ti_c.reshape(-1)
            ft = torch.arange(xc.shape[0], device=dev, dtype=torch.long).unsqueeze(1).expand(-1, 8).reshape(-1)
            fw = tw_c.reshape(-1)
            ord_i = torch.argsort(fe, stable=True)
            tok_s = ft.index_select(0, ord_i); w_s = fw.index_select(0, ord_i); e_s = fe.index_select(0, ord_i)
            cnts = torch.bincount(fe, minlength=E)
            offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
            gu_h = F.grouped_mm(xc.index_select(0, tok_s).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
            gp, up = gu_h.chunk(2, dim=-1)
            act = F.silu(gp.float()) * up.float()
            act_sq.index_add_(0, e_s, act.pow(2) * (w_s.pow(2) * wc.index_select(0, tok_s)).unsqueeze(-1))

        dn_norm = mm.down_proj.float().norm(dim=1)
        score_ec = act_sq.sqrt() * dn_norm

        flat_top = torch.topk(score_ec.reshape(-1), k=int(F_sh), dim=0).indices
        sh_gate = mm.gate_up_proj[flat_top // C, flat_top % C, :].contiguous()
        sh_up = mm.gate_up_proj[flat_top // C, C + (flat_top % C), :].contiguous()

        exp_scores = torch.topk(score_ec, k=C_k, dim=1).values.sum(dim=1)
        kept_experts = torch.sort(torch.topk(exp_scores, k=E_keep, dim=0).indices).values
        lut = torch.full((E,), -1, dtype=torch.long, device=dev)
        lut[kept_experts] = torch.arange(E_keep, device=dev, dtype=torch.long)

        gu_sel = mm.gate_up_proj.index_select(0, kept_experts)
        dn_sel = mm.down_proj.index_select(0, kept_experts)
        idx_c = torch.sort(torch.topk(score_ec.index_select(0, kept_experts), k=C_k, dim=1).indices, dim=1).values
        idx_gu = torch.cat([idx_c, idx_c + C], dim=1)
        gu_keep = gu_sel.gather(1, idx_gu.unsqueeze(-1).expand(E_keep, 2 * C_k, D)).contiguous()
        dn_init = dn_sel.gather(2, idx_c.unsqueeze(1).expand(E_keep, D, C_k)).contiguous()

        X_dev = X_S.to(dev); Y_dev = Y_star.to(dev).float(); W_dev = W_bal.to(dev)
        sh_act_dev = torch.empty((N_tot, int(F_sh)), device=dev, dtype=torch.float32)
        nat_act_dev = torch.empty((N_tot, int(lay.mlp.shared_expert.down_proj.weight.shape[1])), device=dev, dtype=torch.float32) if do_sh_abs else None
        y_init_dev = torch.zeros((N_tot, D), device=dev, dtype=torch.float32)
        tok_parts, e_parts, act_parts = [], [], []
        m_drop_sum = 0.0

        for ci, c0 in enumerate(range(0, N_tot, 2048)):
            c1 = min(N_tot, c0 + 2048); nc = c1 - c0
            xc = X_dev[c0:c1]; wc = W_dev[c0:c1]
            sh_act_dev[c0:c1] = F.silu(F.linear(xc, sh_gate).float()) * F.linear(xc, sh_up).float()
            if nat_act_dev is not None:
                nat_act_dev[c0:c1] = _compute_native_sh_act(lay.mlp, xc)
            ti_c = ti_chunks[ci].to(dev); tw_c = tw_chunks[ci].to(dev)
            loc = lut[ti_c]; surv = loc >= 0
            m_drop_sum += float((1.0 - (tw_c * surv.float()).sum(dim=-1)).sum().item())
            vf = surv.reshape(-1)
            if bool(vf.any().item()):
                fe = loc.reshape(-1)[vf]
                ft = torch.arange(nc, device=dev, dtype=torch.long).unsqueeze(1).expand(nc, 8).reshape(-1)[vf]
                fw = tw_c.reshape(-1)[vf]
                ord_i = torch.argsort(fe, stable=True)
                tok_l = ft.index_select(0, ord_i); w_l = fw.index_select(0, ord_i); e_l = fe.index_select(0, ord_i)
                cnts = torch.bincount(fe, minlength=E_keep)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_h = F.grouped_mm(xc.index_select(0, tok_l).contiguous(), gu_keep.transpose(1, 2), offs=offs)
                gp, up = gu_h.chunk(2, dim=-1)
                act_bf = (F.silu(gp.float()) * up.float()).to(dn_init.dtype).contiguous()
                ye = F.grouped_mm(act_bf, dn_init.transpose(1, 2), offs=offs)
                y_init_dev[c0:c1].index_add_(0, tok_l, ye.float() * w_l.unsqueeze(-1))
                g_tok = tok_l + c0
                tok_parts.append(g_tok); e_parts.append(e_l)
                act_parts.append((act_bf.float() * (w_l * wc.sqrt().index_select(0, tok_l)).unsqueeze(-1)).to(torch.bfloat16))

        e_all = torch.cat(e_parts, 0); t_all = torch.cat(tok_parts, 0); a_all = torch.cat(act_parts, 0)
        del e_parts, tok_parts, act_parts, ti_chunks, tw_chunks
        g_ord = torch.argsort(e_all, stable=True)
        tok_s = t_all.index_select(0, g_ord)
        act_s = a_all.index_select(0, g_ord).float()
        offs_c = [0] + torch.cumsum(torch.bincount(e_all, minlength=E_keep), dim=0).cpu().tolist()
        del e_all, t_all, a_all, g_ord

        W0_full, W_sh_down, d_sh_nat, d_dn = solve_full256_a2_vector_pcg(
            X_dev, Y_dev, W_dev, sh_act_dev, nat_act_dev, tok_s, offs_c, act_s, y_init_dev,
            alpha_0=a_0, alpha_sh=a_sh, alpha_nat=a_nat, alpha_e=a_e, n_pcg=10,
        )
        del X_dev, Y_dev, W_dev, sh_act_dev, nat_act_dev, y_init_dev, tok_s, act_s

        dn_init_n = dn_init.float().norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        dd_n = d_dn.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        d_dn = d_dn * (float(rel_cap) * dn_init_n / dd_n).clamp_max(1.0)
        dn_new = (dn_init.float() + d_dn).to(engine.dtype).contiguous()

        u0, s0, vh0 = torch.linalg.svd(W0_full.float(), full_matrices=False)
        k0 = min(int(r0_w0), int(s0.numel()))
        w0_B = (u0[:, :k0] * s0[:k0].sqrt().unsqueeze(0)).to(engine.dtype).contiguous()
        w0_A = (s0[:k0].sqrt().unsqueeze(1) * vh0[:k0, :]).to(engine.dtype).contiguous()

        d_sh_applied = None
        if do_sh_abs and d_sh_nat is not None:
            w_sh_orig = lay.mlp.shared_expert.down_proj.weight.detach().float()
            orig_n = float(w_sh_orig.norm().item()); d_n = float(d_sh_nat.norm().item())
            if d_n > float(sh_rel_cap) * orig_n and d_n > 1e-8:
                d_sh_nat = d_sh_nat * (float(sh_rel_cap) * orig_n / d_n)
            d_sh_applied = d_sh_nat.to(engine.dtype).contiguous()
            sh_down_overrides[L] = (w_sh_orig + d_sh_applied.float()).to(engine.dtype).cpu().contiguous()

        op = Full256A2HybridMoEOpGPU(
            gate_up=gu_keep, down=dn_new, kept_experts=kept_experts,
            sh_gate=sh_gate, sh_up=sh_up, sh_down=W_sh_down.to(engine.dtype).contiguous(),
            w0_A=w0_A, w0_B=w0_B, top_k=8, n_full_experts=E,
        ).to(dev)

        for b, (hm_S_c, mj_S_c, valid_c, y_sh_S_c, xS_v_c) in zip(batches, step_cache):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = valid_c.to(dev); xS_v = xS_v_c.to(dev)
            y_pred = op(xS_v, rw, exact_m1=False).float()
            if d_sh_applied is not None:
                y_pred = y_pred + F.linear(_compute_native_sh_act(lay.mlp, xS_v), d_sh_applied.float())
            y_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_full[valid] = (y_sh_S_c.to(dev).float() + y_pred).to(engine.dtype)
            b["h_S"] = (hm_S_c.to(dev) + (y_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_S_c.to(dev).unsqueeze(-1)).flatten(-2)).mul_(b["am_f"]).cpu()

        chk_idx = torch.linspace(0, N_tot - 1, 2048).long()
        x_chk = X_S.index_select(0, chk_idx).to(dev)
        y_chk = Y_star.index_select(0, chk_idx).to(dev).float()
        yp_chk = op(x_chk, rw, exact_m1=False).float()
        if d_sh_applied is not None:
            yp_chk = yp_chk + F.linear(_compute_native_sh_act(lay.mlp, x_chk), d_sh_applied.float())
        rel_moe = float((y_chk - yp_chk).norm().item() / (y_chk.norm().item() + 1e-12))
        rho_L = (rho_num / (rho_den + 1e-12)) if rho_den > 1e-12 else 1.0
        md_L = m_drop_sum / max(1, N_tot)
        layer_diags.append({"L": L, "E": E_keep, "C_k": C_k, "rel_attn": round(rel_attn_L, 4), "rel_moe": round(rel_moe, 4), "m_drop": round(md_L, 3), "rho": round(rho_L, 4), "s": round(time.time() - t_l, 2)})
        ops_out[L] = op.cpu()
        del op, W0_full, W_sh_down, d_sh_nat, d_dn, gu_keep, dn_init, dn_new, d_sh_applied
        torch.cuda.empty_cache()
        if L in (0, 4, 8, 14, 19, 25, 28, 31, 34, 39):
            print(f"    [L{L:02d} E={E_keep:3d} C={C_k:3d} md={md_L:.2f}] rel_attn={rel_attn_L:.4f} rel_moe={rel_moe:.4f} rho={rho_L:.3f} ({time.time()-t_l:.2f}s)", flush=True)

    # Final HC mixer on-policy SVD if `r_hc > 0`
    if r_hc > 0:
        _fit_hc_onpolicy(engine.final_mixer, [b["h_S"] for b in batches], "final")

    mean_rel_m = sum(x["rel_moe"] for x in layer_diags) / len(layer_diags)
    mean_rel_a = sum(x["rel_attn"] for x in layer_diags) / len(layer_diags)
    print(f"  [U17 2-STAGE RRR CASCADE DONE] {len(keep_layers)}L mean_rel_attn={mean_rel_a:.4f} mean_rel_moe={mean_rel_m:.4f} in {time.time()-t0:.1f}s!", flush=True)
    bb_factors = {"dn_lr": dn_lr, "fa_lr": fa_lr, "hc_lr": hc_lr, "sh_lr": sh_lr}
    diag = {"mean_rel_attn": round(mean_rel_a, 4), "mean_rel_moe": round(mean_rel_m, 4), "n_tok": N_tot, "keep_L": len(keep_layers), "elapsed_s": round(time.time() - t0, 1), "layers": layer_diags}
    return ops_out, sh_down_overrides, bb_factors, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args, _ = ap.parse_known_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    fast_scr = FastUnifiedScreen(engine, pad_id)

    u8.DOMAIN_GRAM_BUDGET.clear()
    u8.DOMAIN_GRAM_BUDGET.update(u13b.U13_DOMAIN_BUDGET)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=[], sh_layers=[0, 1, 2, 3])
    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}
    ood_audits: Dict[str, Any] = {}

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        cal = u13b.get_or_build_balanced_ultragen_cal(engine, out_dir)

        def _eval_arm(label: str, hk: DepthPrunedCorePluginHooks, moe_B: float, diag: Dict[str, Any]) -> Dict[str, Any]:
            fs = fast_scr.eval(engine, hk, exact_m1=False)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  [VERDICT {label:30s}] MoE={moe_B:4.2f}B | relA={diag['mean_rel_attn']:.3f} relM={diag['mean_rel_moe']:.3f} | "
                f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
                f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                flush=True,
            )
            results[label] = {"moe_B": round(moe_B, 4), "diag": diag, "train36": c, "bb": b, "fast": fs}
            live_audits[label] = run_batched_live_audit(engine, hk, label)
            ood_audits[label] = run_ood_unscripted_audit(engine, hk, label)
            for oid, r in ood_audits[label]["rows"].items():
                print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:120]!r}", flush=True)
            for sid in ("Seating_Base", "Seating_Twist", "Nerva_Cut", "Python_7x2", "Python_Slice", "OpenBook_Veyra"):
                sr = live_audits[label]["socratic_rows"].get(sid, {})
                print(f"    [SOC {sid:16s}] ok={str(sr.get('pass')):5s} r4={sr.get('rep4',0):.3f} | {str(sr.get('text', sr.get('txt', '')))[:110]!r}", flush=True)
            return results[label]

        # ---- ARM 1: MILESTONE 1 `< 3.00B` (`~2.97B`: UNTOUCHED HC/FA/QKV/ShExp + `DN_z_r192` + RRR `DN_out_r512` + `1.58B` MoE!) ----
        print("\n=== ARM 1: U17_1_36L_RRR_Milestone1_Sub3B (`~2.97B` UNTOUCHED HC + RRR DN_out_r512!) ===", flush=True)
        e1, c1, f1, r1 = build_u16_schedule("36l_sub3b", KEEP_36L)
        bb_ctx1 = SafeWeightContext()
        ops1_g: Dict[int, nn.Module] = {}
        try:
            ops1, sh1, bbf1, diag1 = run_2stage_rrr_self_healing_cascade(
                engine, cal, bb_ctx1, keep_layers=KEEP_36L,
                e_schedule=e1, c_schedule=c1, F_sh=f1, r0_w0=r1,
                r_hc=0, r_dn_z=192, r_dn_out=512, r_dn_qkv=0, r_fa_q=0, r_fa_o=0, r_sh=0,
            )
            gc.collect(); torch.cuda.empty_cache()

            man1 = export_standalone_rcm_bf16(
                engine, ops1, out_dir / "u17_1_36l_rrr_milestone1_sub3b_bf16.safetensors",
                vocab_mode="core_bpe_raw", v_sub_target=32768,
                dn_lr_factors=bbf1["dn_lr"], fa_lr_factors=bbf1["fa_lr"], hc_lr_factors=bbf1["hc_lr"], sh_lr_factors=bbf1["sh_lr"],
                shared_expert_down_overrides=sh1, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
                keep_layers=KEEP_36L,
                manifest_extra={"source_arm": "U17_1_36L_RRR_Milestone1_Sub3B", "phase": PHASE_TAG, "router_mode": "full256_a2", "sh_scales": SH_SCALES_STAB},
            )
            sh_ctx1 = SafeWeightContext()
            try:
                for L, w in sh1.items():
                    sh_ctx1.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w)
                ops1_g = {L: o.to(engine.device) for L, o in ops1.items()}
                moe1_B = sum(o.param_count() for o in ops1_g.values()) / 1e9
                hk1 = DepthPrunedCorePluginHooks("U17_1_36L_RRR_Sub3B", engine, core_ops=ops1_g, skip_layers=DROP_36L)
                _eval_arm("U17_1_36L_RRR_Sub3B", hk1, moe1_B, diag1)
                results["U17_1_36L_RRR_Sub3B"]["export_manifest"] = {k: man1[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")}
            finally:
                sh_ctx1.restore_all()
        finally:
            bb_ctx1.restore_all()
            for L in list(ops1_g.keys()):
                ops1_g[L].cpu()
            del ops1_g; gc.collect(); torch.cuda.empty_cache()

        # ---- ARM 2: MILESTONE 2A `< 2.00B` (`~1.79B`: On-Policy 8192-cov `HC_r128` + RRR `DN_out_r512` & `FA_o_r384` + `0.72B` MoE!) ----
        print("\n=== ARM 2: U17_2_36L_RRR_Milestone2_Sub1p8B (`~1.79B` 2-STAGE CHOLESKY-RRR vs U16_2!) ===", flush=True)
        e2, c2, f2, r2 = build_u16_schedule("36l_sub1p8b", KEEP_36L)
        bb_ctx2 = SafeWeightContext()
        ops2_g: Dict[int, nn.Module] = {}
        try:
            ops2, sh2, bbf2, diag2 = run_2stage_rrr_self_healing_cascade(
                engine, cal, bb_ctx2, keep_layers=KEEP_36L,
                e_schedule=e2, c_schedule=c2, F_sh=f2, r0_w0=r2,
                r_hc=128, r_dn_z=192, r_dn_out=512, r_dn_qkv=0, r_fa_q=384, r_fa_o=384, r_sh=0,
            )
            gc.collect(); torch.cuda.empty_cache()

            man2 = export_standalone_rcm_bf16(
                engine, ops2, out_dir / "u17_2_36l_rrr_milestone2_sub1p8b_bf16.safetensors",
                vocab_mode="core_bpe_raw", v_sub_target=32768,
                dn_lr_factors=bbf2["dn_lr"], fa_lr_factors=bbf2["fa_lr"], hc_lr_factors=bbf2["hc_lr"], sh_lr_factors=bbf2["sh_lr"],
                shared_expert_down_overrides=sh2, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
                keep_layers=KEEP_36L,
                manifest_extra={"source_arm": "U17_2_36L_RRR_Milestone2_Sub1p8B", "phase": PHASE_TAG, "router_mode": "full256_a2", "sh_scales": SH_SCALES_STAB},
            )
            sh_ctx2 = SafeWeightContext()
            try:
                for L, w in sh2.items():
                    sh_ctx2.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w)
                ops2_g = {L: o.to(engine.device) for L, o in ops2.items()}
                moe2_B = sum(o.param_count() for o in ops2_g.values()) / 1e9
                hk2 = DepthPrunedCorePluginHooks("U17_2_36L_RRR_Sub1p8B", engine, core_ops=ops2_g, skip_layers=DROP_36L)
                _eval_arm("U17_2_36L_RRR_Sub1p8B", hk2, moe2_B, diag2)
                results["U17_2_36L_RRR_Sub1p8B"]["export_manifest"] = {k: man2[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")}
            finally:
                sh_ctx2.restore_all()
        finally:
            bb_ctx2.restore_all()
            for L in list(ops2_g.keys()):
                ops2_g[L].cpu()
            del ops2_g; gc.collect(); torch.cuda.empty_cache()

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U17 RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U17 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
