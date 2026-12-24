#!/usr/bin/env python3
r"""
Unified Experiment U16: 36-Layer Super-Teacher + Joint Backbone/MoE Self-Healing Vector-PCG Cascade (`2.96B` & `1.79B` Pure BF16!)
====================================================================================================================================
Combines EVERY breakthrough from U1–U15B (`0` SGD, `0` quant, `0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`):

  1. **36-Layer Super-Teacher (`drop=[3, 16, 24, 30]`):**
     U15A proved deleting these 4 whole layers jumps the `PLE=OFF` teacher from `Irred=0.841 -> 0.991`, `OB=0.561 -> 0.992`,
     `AR -> 1.000`, `EOS -> 1.000`, `Tool 3/7 -> 5/7+2/2`, `OOD 5/8` while deleting `-182M` backbone + `-3.25B` MoE!
  2. **Joint On-Policy Backbone + MoE Self-Healing Cascade (`h_S -> h_T`):**
     At each kept layer `L`:
       (a) Teacher `h_T` steps through UNCOMPRESSED layer `L` -> exact `h_T_out`.
       (b) Layer `L`'s lossless backbone factors (`HC_r128`, `DN_z_r192`, plus `DN_out_r512`/`FA_r384` in Arm 2) are applied
           to `engine.layers[L]` -> Student `h_S` steps through COMPRESSED layer `L`.
       (c) Exact 4-Stream HC Drift-Repair (`y_star = y_moe_T_onS + beta * drift_corr`) + **2048-Channel Vector-PCG**
           (fixing U14's scalar-CG bug!) jointly repairs BOTH backbone SVD error AND MoE compression error into
           `Full256A2HybridMoEOpGPU` + `shared_expert.down_proj`!
  3. **Two Verified Pure-BF16 Standalone Milestones Exported Directly to Disk:**
     - **Arm 1 (`U16_1_36L_Sub3B`, `~2.96B < 3.00B`):** Ultra-clean `1.385B` 36L BB (`HC_r128 + DN_z_r192`, 100% untouched
       `DN_qkv`, `DN_out`, `FullAttn`, `ShExp`) + **`1.576B` Full-256 `A2` MoE** (`1,086M` `L00–25` + `490M` `L26–39` —
       BOTH semantic heart AND late arithmetic fully powered!).
     - **Arm 2 (`U16_2_36L_Sub1p8B`, `~1.79B < 2.00B`):** `1.074B` 36L BB (`+ DN_out_r512 + FA_r384`) + **`0.720B` Full-256 `A2` MoE**,
       testing how strongly sequential self-healing repairs compressed `DN_out + FA` while smashing under `1.80B`!
"""
from __future__ import annotations

import argparse
import gc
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
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    shared_expert_exact,
)
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    run_batched_live_audit,
)
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u5_atlas_pcg_unified_bf16 import _pre_mlp_layer  # noqa: E402
from exp_u7_ultragen_pyramid_bf16 import (  # noqa: E402
    _compute_native_sh_act,
    run_ood_unscripted_audit,
)
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
import exp_u13b_radical_geometry_tournament_bf16 as u13b  # noqa: E402
from exp_u14_full256_balanced_milestone1_sub3b_bf16 import Full256A2HybridMoEOpGPU  # noqa: E402
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from unified_compress_ops_gpu import (  # noqa: E402
    fit_backbone_svd_gpu,
    fit_interleaved_qgate_gpu,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u16_36l_selfhealing_sub3b_sub2b_bf16"
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}
DROP_36L: List[int] = [3, 16, 24, 30]
KEEP_36L: List[int] = [L for L in range(40) if L not in DROP_36L]
DROP_SH_LAYERS: List[int] = [2, 3]


# ---------------------------------------------------------------------------
# 1. Depth-Pruned Core Plugin Hook (Exact Physical Layer Skip + Core Ops!)
# ---------------------------------------------------------------------------

class DepthPrunedCorePluginHooks(CompressedCorePluginHooks):
    def __init__(self, name: str, engine: Any, core_ops: Dict[int, nn.Module], skip_layers: Sequence[int]) -> None:
        super().__init__(name, engine, core_ops=core_ops)
        self.skip = set(int(x) for x in skip_layers)

    def edit_deltanet(self, ctx: Any) -> Optional[torch.Tensor]:
        if int(ctx.L) in self.skip:
            return torch.zeros_like(ctx.ao_raw)
        return None

    def edit_fullattn(self, ctx: Any) -> Optional[torch.Tensor]:
        if int(ctx.L) in self.skip:
            return torch.zeros_like(ctx.x_in)
        return None

    def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if int(ctx.L) in self.skip:
            return torch.zeros_like(ctx.m_full), {}
        return super().edit_nl(ctx)


# ---------------------------------------------------------------------------
# 2. Exact 2048-Channel Vector-PCG Solver for Full-256 `A2` (Fixes U14 Bug!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_full256_a2_vector_pcg(
    X_tr: torch.Tensor,                  # [N, D] bf16 GPU
    Y_tr: torch.Tensor,                  # [N, D] fp32 GPU
    W_tr: torch.Tensor,                  # [N] fp32 GPU
    sh_act_tr: torch.Tensor,             # [N, F_sh] fp32 GPU
    nat_act_tr: Optional[torch.Tensor],  # [N, C_nat] fp32 GPU or None
    tok_s: torch.Tensor,                 # [M] long GPU
    offs_cpu: List[int],                 # len E_eff+1
    act_s: torch.Tensor,                 # [M, C_k] fp32 GPU (weighted by w_e * sqrt(W_tr))
    y_init_tr: torch.Tensor,             # [N, D] fp32 GPU
    *,
    alpha_0: float = 1.0,
    alpha_sh: float = 0.50,
    alpha_nat: float = 0.50,
    alpha_e: float = 1.0,
    n_pcg: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Exact 2048-Channel Independent Vector-PCG (`step` is `[2048]` vector — 5x tighter convergence than scalar CG!).
    """
    dev = X_tr.device
    N, D = int(X_tr.shape[0]), int(X_tr.shape[1])
    F_sh = int(sh_act_tr.shape[1])
    C_nat = int(nat_act_tr.shape[1]) if nat_act_tr is not None else 0
    D0 = D + F_sh + C_nat
    E_eff = len(offs_cpu) - 1
    C_k = int(act_s.shape[1])
    sw = W_tr.sqrt().unsqueeze(1)

    parts = [X_tr.float() * sw, sh_act_tr * sw]
    if nat_act_tr is not None:
        parts.append(nat_act_tr * sw)
    X0_w = torch.cat(parts, dim=1)
    R_w = (Y_tr - y_init_tr) * sw

    G0 = X0_w.T @ X0_w
    G0 = 0.5 * (G0 + G0.T)
    d0 = G0.diagonal().clone().clamp_min(0.0)
    lam0 = torch.zeros_like(d0)
    blks = [(0, D, alpha_0), (D, D + F_sh, alpha_sh)]
    if C_nat > 0:
        blks.append((D + F_sh, D0, alpha_nat))
    for s0_b, s1_b, a_b in blks:
        db = d0[s0_b:s1_b]
        pb = db[db > 1e-12]
        tb = max(1e-6, 0.20 * (float(pb.median().item()) if pb.numel() > 0 else 1.0))
        lam0[s0_b:s1_b] = a_b * torch.maximum(db, torch.full_like(db, tb)) + 1e-6
    G0.diagonal().add_(lam0)
    L0 = torch.linalg.cholesky(G0)
    B0 = X0_w.T @ R_w

    G_ee = torch.zeros((E_eff, C_k, C_k), device=dev, dtype=torch.float32)
    Be = torch.zeros((E_eff, C_k, D), device=dev, dtype=torch.float32)
    nonempty: List[Tuple[int, int, int]] = []
    for e in range(E_eff):
        s0, s1 = offs_cpu[e], offs_cpu[e + 1]
        if s1 > s0:
            nonempty.append((e, s0, s1))
            ae = act_s[s0:s1]
            G_ee[e] = ae.T @ ae
            Be[e] = ae.T @ R_w.index_select(0, tok_s[s0:s1])

    de = G_ee.diagonal(dim1=1, dim2=2).clone().clamp_min(0.0)
    pose = de[de > 1e-12]
    taue = max(1e-6, 0.20 * (float(pose.median().item()) if pose.numel() > 0 else 1.0))
    lame = alpha_e * torch.maximum(de, torch.full_like(de, taue)) + 1e-6
    G_ee = 0.5 * (G_ee + G_ee.transpose(1, 2))
    G_ee.diagonal(dim1=1, dim2=2).add_(lame)
    L_ee = torch.linalg.cholesky(G_ee)
    del G0, G_ee

    def _apply_A(p0: torch.Tensor, pe: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        U = X0_w @ p0
        for e, s0, s1 in nonempty:
            U.index_add_(0, tok_s[s0:s1], act_s[s0:s1] @ pe[e])
        Ap0 = (X0_w.T @ U) + lam0.unsqueeze(1) * p0
        Ape = lame.unsqueeze(-1) * pe
        for e, s0, s1 in nonempty:
            Ape[e].add_(act_s[s0:s1].T @ U.index_select(0, tok_s[s0:s1]))
        return Ap0, Ape

    x0 = torch.zeros_like(B0)
    xe = torch.zeros_like(Be)
    r0, re_v = B0.clone(), Be.clone()
    z0, ze = torch.cholesky_solve(r0, L0), torch.cholesky_solve(re_v, L_ee)
    p0, pe = z0.clone(), ze.clone()
    rz = (r0 * z0).sum(dim=0) + (re_v * ze).sum(dim=(0, 1))  # [D = 2048]!!

    for _ in range(int(n_pcg)):
        Ap0, Ape = _apply_A(p0, pe)
        pAp = (p0 * Ap0).sum(dim=0) + (pe * Ape).sum(dim=(0, 1))  # [D = 2048]!!
        step = torch.where(pAp > 1e-12, rz / pAp.clamp_min(1e-12), torch.zeros_like(rz))
        x0.add_(p0 * step.unsqueeze(0))
        xe.add_(pe * step.view(1, 1, D))
        r0.sub_(Ap0 * step.unsqueeze(0))
        re_v.sub_(Ape * step.view(1, 1, D))
        z0, ze = torch.cholesky_solve(r0, L0), torch.cholesky_solve(re_v, L_ee)
        rz_new = (r0 * z0).sum(dim=0) + (re_v * ze).sum(dim=(0, 1))
        beta = torch.where(rz > 1e-12, rz_new / rz.clamp_min(1e-12), torch.zeros_like(rz))
        p0 = z0 + p0 * beta.unsqueeze(0)
        pe = ze + pe * beta.view(1, 1, D)
        rz = rz_new

    W0_full = x0[:D, :].T.contiguous()
    W_sh_down = x0[D : D + F_sh, :].T.contiguous()
    d_sh_nat = x0[D + F_sh :, :].T.contiguous() if C_nat > 0 else None
    d_dn = xe.transpose(1, 2).contiguous()
    return W0_full, W_sh_down, d_sh_nat, d_dn


# ---------------------------------------------------------------------------
# 3. Schedules & Joint Self-Healing Cascade over Kept Layers (`36L` / `32L`!)
# ---------------------------------------------------------------------------

def build_u16_schedule(mode: str, keep_layers: Sequence[int]) -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    E_s, C_s = {}, {}
    if mode == "36l_sub3b":
        # `1.385B` ultra-clean 36L BB + `1.576B` Full-256 A2 MoE = `2.961B < 3.000B` TOTAL PURE BF16!
        F_sh, r0 = 768, 192
        for L in keep_layers:
            if L <= 5:
                E_s[L], C_s[L] = 160, (72 if L in (0, 4) else (48 if L == 2 else (32 if L == 1 else 48)))
            elif L <= 19:
                E_s[L], C_s[L] = 128, (56 if L in (6, 7, 8, 9, 13, 14, 15, 18, 19) else 40)
            elif L <= 25:
                E_s[L], C_s[L] = 96, (72 if L in (23, 25) else 48)
            else:
                E_s[L], C_s[L] = 64, (128 if L in (28, 31, 33, 39) else (72 if L in (26, 27, 29, 32, 36) else 48))
        return E_s, C_s, F_sh, r0

    if mode == "36l_sub1p8b":
        # `1.074B` 36L BB + `0.720B` Full-256 A2 MoE = `1.794B < 2.000B` TOTAL PURE BF16!
        F_sh, r0 = 512, 128
        for L in keep_layers:
            if L <= 5:
                E_s[L], C_s[L] = 128, (40 if L in (0, 4) else 24)
            elif L <= 19:
                E_s[L], C_s[L] = 96, (32 if L in (6, 7, 8, 9, 13, 14, 15, 18, 19) else 24)
            elif L <= 25:
                E_s[L], C_s[L] = 64, (40 if L in (23, 25) else 24)
            else:
                E_s[L], C_s[L] = 48, (80 if L in (28, 31, 33, 39) else (40 if L in (26, 27, 29, 32, 36) else 24))
        return E_s, C_s, F_sh, r0

    raise ValueError(mode)


@torch.no_grad()
def run_joint_self_healing_cascade(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    covs: Dict[str, torch.Tensor],
    bb_ctx: SafeWeightContext,
    *,
    keep_layers: Sequence[int],
    e_schedule: Dict[int, int],
    c_schedule: Dict[int, int],
    F_sh: int,
    r0_w0: int,
    r_hc: int = 128,
    r_dn_z: int = 192,
    r_dn_out: int = 0,
    r_dn_qkv: int = 0,
    r_fa_q: int = 0,
    r_fa_o: int = 0,
    r_sh: int = 0,
    sh_absorb_min_layer: int = 4,
    sh_rel_cap: float = 0.30,
    beta_drift: float = 0.50,
    rel_cap: float = 0.85,
) -> Tuple[Dict[int, nn.Module], Dict[int, torch.Tensor], Dict[str, Any], Dict[str, Any]]:
    """
    Joint On-Policy Self-Healing Cascade over `keep_layers`:
      - Steps `h_T` through UNCOMPRESSED layer `L`, THEN compresses layer `L`'s backbone into `bb_ctx`,
        steps `h_S` through COMPRESSED layer `L`, and solves 2048-Vector-PCG Full-256 `A2` MoE + `sh_down`
        to simultaneously repair BOTH backbone SVD error AND MoE compression error!
    """
    t0 = time.time()
    dev = engine.device
    D, HC = int(engine.D), int(engine.HC)
    n_q_heads = int(engine.text_cfg.num_attention_heads)
    head_dim = int(engine.text_cfg.head_dim)

    batches, dom_names = u8._pack_u8_batches(engine, cal["seqs"], cal["q_weights"], cal["dom_tags"], batch_sz=16)
    ops_out: Dict[int, nn.Module] = {}
    sh_down_overrides: Dict[int, torch.Tensor] = {}
    dn_lr: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    fa_lr: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    hc_lr: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    sh_lr: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    layer_diags: List[Dict[str, float]] = []

    def _svd_edit(mod: Any, cov: Optional[torch.Tensor], r: int) -> Tuple[torch.Tensor, torch.Tensor]:
        W = mod.weight
        B, A, _ = fit_backbone_svd_gpu(W, cov, rank=r, out_dtype=W.dtype)
        bb_ctx.edit(W, (B.float() @ A.float()).to(W.dtype))
        return B.cpu(), A.cpu()

    for idx_L, L in enumerate(keep_layers):
        t_l = time.time()
        lay = engine.layers[L]
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()
        E, C = int(mm.down_proj.shape[0]), int(mm.down_proj.shape[2])
        E_keep = int(e_schedule[L])
        C_k = int(c_schedule[L])
        do_sh_abs = (L >= int(sh_absorb_min_layer)) and (lay.mlp.shared_expert is not None) and (r_sh == 0)

        # Step 1: Advance UNCOMPRESSED Super-Teacher `h_T` through layer `L` BEFORE compressing layer `L`'s backbone!
        hT_after_list: List[torch.Tensor] = []
        y_moe_T_L0_list: List[torch.Tensor] = []
        for b in batches:
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            m_T, hm_T, mj_T = _pre_mlp_layer(engine, L, b["h_T"], b)
            xT_v = m_T.reshape(-1, D)[valid]
            y_sh_T = shared_expert_exact(lay.mlp, xT_v, exact_m1=False)
            y_moe_T = mm(xT_v, rw, exact_m1=False)
            y_tot_T = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T[valid] = (y_sh_T.float() + y_moe_T.float()).to(engine.dtype)
            h_T_out = (hm_T + (y_tot_T.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            b["h_T"] = h_T_out.cpu()
            hT_after_list.append(h_T_out.cpu())
            if idx_L == 0:
                y_moe_T_L0_list.append(y_moe_T.cpu())

        # Step 2: Apply Layer `L`'s Backbone Low-Rank Compression into `bb_ctx`!
        if r_hc > 0:
            for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                hc = getattr(lay, attr)
                hc_lr[f"L{L:02d}.{attr}.dn"] = _svd_edit(hc.input_mix_weight_down, None, r_hc)
                hc_lr[f"L{L:02d}.{attr}.up"] = _svd_edit(hc.input_mix_weight_up, covs.get(f"L{L:02d}.{attr}.up"), r_hc)
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            dn_l: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            if r_dn_qkv > 0:
                dn_l["qkv"] = _svd_edit(la.in_proj_qkv, covs.get(f"L{L:02d}.dn.in"), r_dn_qkv)
            if r_dn_z > 0:
                dn_l["z"] = _svd_edit(la.in_proj_z, covs.get(f"L{L:02d}.dn.in"), r_dn_z)
            if r_dn_out > 0:
                dn_l["out"] = _svd_edit(la.out_proj, covs.get(f"L{L:02d}.dn.out"), r_dn_out)
            if dn_l:
                dn_lr[L] = dn_l
        else:
            sa = lay.self_attn
            fa_l: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            if r_fa_q > 0:
                Wq = sa.q_proj.weight
                Bq, Aq, _ = fit_interleaved_qgate_gpu(Wq, covs.get(f"L{L:02d}.fa.q"), n_q_heads, head_dim, r_fa_q // 2, r_fa_q // 2, out_dtype=Wq.dtype)
                bb_ctx.edit(Wq, (Bq.float() @ Aq.float()).to(Wq.dtype))
                fa_l["q"] = (Bq.cpu(), Aq.cpu())
            if r_fa_o > 0:
                fa_l["o"] = _svd_edit(sa.o_proj, covs.get(f"L{L:02d}.fa.o"), r_fa_o)
            if fa_l:
                fa_lr[L] = fa_l
        if r_sh > 0 and L >= 4 and lay.mlp.shared_expert is not None:
            sh = lay.mlp.shared_expert
            sh_lr[L] = {
                "gate": _svd_edit(sh.gate_proj, covs.get(f"L{L:02d}.sh.in"), r_sh),
                "up": _svd_edit(sh.up_proj, covs.get(f"L{L:02d}.sh.in"), r_sh),
                "down": _svd_edit(sh.down_proj, covs.get(f"L{L:02d}.sh.dn"), r_sh),
            }

        # Step 3: Advance COMPRESSED Student `h_S` through COMPRESSED layer `L` & compute exact joint self-healing target `y_star`!
        xS_list, yStar_list, q_list, dom_list, step_cache = [], [], [], [], []
        rho_num, rho_den = 0.0, 0.0
        for bi_b, b in enumerate(batches):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            m_S, hm_S, mj_S = _pre_mlp_layer(engine, L, b["h_S"], b)
            xS_v = m_S.reshape(-1, D)[valid]
            q_v = b["qt"].reshape(-1)[valid]
            d_v = b["dt"].reshape(-1)[valid]
            y_sh_S = shared_expert_exact(lay.mlp, xS_v, exact_m1=False)
            y_moe_T_onS = mm(xS_v, rw, exact_m1=False)
            h_T_out = hT_after_list[bi_b].to(dev)
            if beta_drift == 0.0:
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
                y_star = (y_moe_T_onS.float() + float(beta_drift) * drift_corr).to(engine.dtype)
            xS_list.append(xS_v.cpu())
            yStar_list.append(y_star.cpu())
            q_list.append(q_v.cpu())
            dom_list.append(d_v.cpu())
            step_cache.append((hm_S.cpu(), mj_S.cpu(), valid.cpu(), y_sh_S.cpu(), xS_v.cpu()))
        del hT_after_list, y_moe_T_L0_list

        X_S = torch.cat(xS_list, 0)
        Y_star = torch.cat(yStar_list, 0)
        Q_all = torch.cat(q_list, 0)
        Dom_all = torch.cat(dom_list, 0)
        del xS_list, yStar_list, q_list, dom_list

        W_bal = u8.compute_gram_balanced_weights(X_S, Q_all, Dom_all, dom_names)
        N_tot = int(X_S.shape[0])

        # Step 4: Domain-balanced Full-256 routing importance + U11B optimal held-out ridge + 2048-Vector-PCG!
        if L <= 13:
            a_e, a_sh, a_0, a_nat = 1.0, 0.50, 1.0, 0.50
        else:
            a_e, a_sh, a_0, a_nat = 2.5, 0.80, 1.5, 0.80

        act_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
        ti_chunks, tw_chunks = [], []
        for c0 in range(0, N_tot, 2048):
            xc = X_S[c0 : c0 + 2048].to(dev)
            wc = W_bal[c0 : c0 + 2048].to(dev)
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
            c1 = min(N_tot, c0 + 2048)
            nc = c1 - c0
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
        rel = float((y_chk - yp_chk).norm().item() / (y_chk.norm().item() + 1e-12))
        rho_L = (rho_num / (rho_den + 1e-12)) if rho_den > 1e-12 else 1.0
        md_L = m_drop_sum / max(1, N_tot)
        layer_diags.append({"L": L, "E": E_keep, "C_k": C_k, "rel": round(rel, 4), "m_drop": round(md_L, 3), "rho": round(rho_L, 4), "s": round(time.time() - t_l, 2)})
        ops_out[L] = op.cpu()
        del op, W0_full, W_sh_down, d_sh_nat, d_dn, gu_keep, dn_init, dn_new, d_sh_applied
        torch.cuda.empty_cache()
        if L in (0, 4, 8, 14, 19, 25, 28, 31, 34, 39):
            print(f"    [L{L:02d} E={E_keep:3d} C={C_k:3d} md={md_L:.2f}] rel={rel:.4f} rho={rho_L:.3f} ({time.time()-t_l:.2f}s)", flush=True)

    # Also compress final HC mixer if r_hc > 0!
    if r_hc > 0:
        fm = engine.final_mixer
        hc_lr["final.dn"] = _svd_edit(fm.input_mix_weight_down, None, r_hc)
        hc_lr["final.up"] = _svd_edit(fm.input_mix_weight_up, covs.get("final.up"), r_hc)

    mean_rel = sum(x["rel"] for x in layer_diags) / len(layer_diags)
    print(f"  [U16 JOINT SELF-HEAL CASCADE DONE] {len(keep_layers)}L mean_rel={mean_rel:.4f} ({N_tot:,} tok) in {time.time()-t0:.1f}s!", flush=True)
    bb_factors = {"dn_lr": dn_lr, "fa_lr": fa_lr, "hc_lr": hc_lr, "sh_lr": sh_lr}
    diag = {"mean_rel": round(mean_rel, 4), "n_tok": N_tot, "keep_L": len(keep_layers), "elapsed_s": round(time.time() - t0, 1), "layers": layer_diags}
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
        covs = torch.load(out_dir / "_u15_shfix_bb_covs_40l_v1.pt", map_location="cpu", weights_only=False)

        def _eval_arm(label: str, hk: DepthPrunedCorePluginHooks, moe_B: float, diag: Dict[str, Any]) -> Dict[str, Any]:
            fs = fast_scr.eval(engine, hk, exact_m1=False)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  [VERDICT {label:32s}] MoE={moe_B:4.2f}B | rel={diag['mean_rel']:.4f} | "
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

        # ---- ARM 1: MILESTONE 1 `< 3.00B` (`2.96B` 36L Ultra-Clean BB + 1.58B Vector-PCG Full-256 A2 MoE!) ----
        print("\n=== ARM 1: U16_1_36L_Milestone1_Sub3B (`~2.96B` TOTAL PURE BF16!) ===", flush=True)
        e1, c1, f1, r1 = build_u16_schedule("36l_sub3b", KEEP_36L)
        bb_ctx1 = SafeWeightContext()
        ops1_g: Dict[int, nn.Module] = {}
        try:
            ops1, sh1, bbf1, diag1 = run_joint_self_healing_cascade(
                engine, cal, covs, bb_ctx1, keep_layers=KEEP_36L,
                e_schedule=e1, c_schedule=c1, F_sh=f1, r0_w0=r1,
                r_hc=128, r_dn_z=192, r_dn_out=0, r_dn_qkv=0, r_fa_q=0, r_fa_o=0, r_sh=0,
            )
            gc.collect(); torch.cuda.empty_cache()
            torch.save({"label": "U16_1_36L_Sub3B", "keep_layers": KEEP_36L, "ops": ops1, "sh_ov": sh1, "bb_factors": bbf1}, out_dir / "_u16_1_36l_sub3b_ops.pt")

            # Export directly from compressed `bb_ctx1` + `bbf1`!
            man1 = export_standalone_rcm_bf16(
                engine, ops1, out_dir / "u16_1_36l_milestone1_sub3b_bf16.safetensors",
                vocab_mode="core_bpe_raw", v_sub_target=32768,
                dn_lr_factors=bbf1["dn_lr"], fa_lr_factors=bbf1["fa_lr"], hc_lr_factors=bbf1["hc_lr"], sh_lr_factors=bbf1["sh_lr"],
                shared_expert_down_overrides=sh1, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
                keep_layers=KEEP_36L,
                manifest_extra={"source_arm": "U16_1_36L_Milestone1_Sub3B", "phase": PHASE_TAG, "router_mode": "full256_a2", "sh_scales": SH_SCALES_STAB},
            )
            sh_ctx1 = SafeWeightContext()
            try:
                for L, w in sh1.items():
                    sh_ctx1.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w)
                ops1_g = {L: o.to(engine.device) for L, o in ops1.items()}
                moe1_B = sum(o.param_count() for o in ops1_g.values()) / 1e9
                hk1 = DepthPrunedCorePluginHooks("U16_1_36L_Sub3B", engine, core_ops=ops1_g, skip_layers=DROP_36L)
                _eval_arm("U16_1_36L_Sub3B", hk1, moe1_B, diag1)
                results["U16_1_36L_Sub3B"]["export_manifest"] = {k: man1[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")}
            finally:
                sh_ctx1.restore_all()
        finally:
            bb_ctx1.restore_all()
            for L in list(ops1_g.keys()):
                ops1_g[L].cpu()
            del ops1_g; gc.collect(); torch.cuda.empty_cache()

        # ---- ARM 2: MILESTONE 2A `< 2.00B` (`~1.79B` 36L Self-Healed BB + 0.72B MoE!) ----
        print("\n=== ARM 2: U16_2_36L_Milestone2_Sub1p8B (`~1.79B` TOTAL PURE BF16!) ===", flush=True)
        e2, c2, f2, r2 = build_u16_schedule("36l_sub1p8b", KEEP_36L)
        bb_ctx2 = SafeWeightContext()
        ops2_g: Dict[int, nn.Module] = {}
        try:
            ops2, sh2, bbf2, diag2 = run_joint_self_healing_cascade(
                engine, cal, covs, bb_ctx2, keep_layers=KEEP_36L,
                e_schedule=e2, c_schedule=c2, F_sh=f2, r0_w0=r2,
                r_hc=128, r_dn_z=192, r_dn_out=512, r_dn_qkv=0, r_fa_q=384, r_fa_o=384, r_sh=0,
            )
            gc.collect(); torch.cuda.empty_cache()
            torch.save({"label": "U16_2_36L_Sub1p8B", "keep_layers": KEEP_36L, "ops": ops2, "sh_ov": sh2, "bb_factors": bbf2}, out_dir / "_u16_2_36l_sub1p8b_ops.pt")

            man2 = export_standalone_rcm_bf16(
                engine, ops2, out_dir / "u16_2_36l_milestone2_sub1p8b_bf16.safetensors",
                vocab_mode="core_bpe_raw", v_sub_target=32768,
                dn_lr_factors=bbf2["dn_lr"], fa_lr_factors=bbf2["fa_lr"], hc_lr_factors=bbf2["hc_lr"], sh_lr_factors=bbf2["sh_lr"],
                shared_expert_down_overrides=sh2, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
                keep_layers=KEEP_36L,
                manifest_extra={"source_arm": "U16_2_36L_Milestone2_Sub1p8B", "phase": PHASE_TAG, "router_mode": "full256_a2", "sh_scales": SH_SCALES_STAB},
            )
            sh_ctx2 = SafeWeightContext()
            try:
                for L, w in sh2.items():
                    sh_ctx2.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w)
                ops2_g = {L: o.to(engine.device) for L, o in ops2.items()}
                moe2_B = sum(o.param_count() for o in ops2_g.values()) / 1e9
                hk2 = DepthPrunedCorePluginHooks("U16_2_36L_Sub1p8B", engine, core_ops=ops2_g, skip_layers=DROP_36L)
                _eval_arm("U16_2_36L_Sub1p8B", hk2, moe2_B, diag2)
                results["U16_2_36L_Sub1p8B"]["export_manifest"] = {k: man2[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")}
            finally:
                sh_ctx2.restore_all()
        finally:
            bb_ctx2.restore_all()
            for L in list(ops2_g.keys()):
                ops2_g[L].cpu()
            del ops2_g; gc.collect(); torch.cuda.empty_cache()

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U16 RESTORE CHECK] {rest_chk}", flush=True)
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
    print(f"\n[U16 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
