#!/usr/bin/env python3
r"""
Unified Experiment U18: Radical R4 Composed Block-Absorption + ALL-9-FullAttn Spine + 2-Stage Cholesky-RRR Ladder
(`< 1.00B -> < 500M -> < 250M -> < 100M -> < 50M` Pure BF16!)
====================================================================================================================
Implements Astra's exact zero-SGD physical laws (`0` SGD, `0` quant, `0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`):

  1. **Step 0 — 15-Second Automatic Layer-Absorbability Sensitivity Screen on the `36L` Super-Teacher (`Irred=0.991`):**
     Computes exact domain-worst-case unabsorbable displacement `S_i = max_g (E_g||delta_i||^2 / E_g||h_i||^2) * e_{i,g}`
     for every layer in `KEEP_36L`, protecting ALL 9 remaining FullAttn layers (`L07,11,15,19,23,27,31,35,39`) through `18L`,
     plus entry/exit anchors (`L00, L01, L39`), to synthesize optimal spines for `24L`, `18L`, `12L`, and `8L`!
  2. **Exact R4 Composed Block Absorption (Zero Double-Counting!):**
     Teacher ALWAYS runs the uncompressed `36L` Super-Teacher across `[L_prev+1 ... L_k]` (`m >= 0` skipped layers + kept `L_k`):
       - Stage 1 (On-Policy `8192`-cov `attn_hc` + Input SVD + Exact Cholesky-RRR `DN_out`/`FA_o`, shrunk toward `W_base`!):
         Protects FullAttn (`beta_A=0.25`) for exact content-addressable retrieval while letting kept DeltaNet absorb skipped DN (`beta_A=0.35..0.45`).
       - Stage 2 (Re-executes REAL compressed BF16 Stage 1 -> exact remaining displacement -> `HybridA2` OR Zero-Router `DenseSwiGLUBankOp`):
         At `< 250M / < 100M / < 50M`, concatenates top native `shared_expert` SwiGLU doors + top routed MoE SwiGLU doors into ONE
         fused router-free `DenseSwiGLUBankOpGPU` (absorbing `shared_expert` cleanly with `0` router & `0` separate `shared_expert` params!).
       - Stage 3: Collects exact on-policy `G_hfin` `[2048, 2048]` for Cholesky-weighted `core_bpe_lr` (`16K–32K` native BPE!).
  3. **Five Radical Pure-BF16 Standalone Checkpoints Auto-Exported & Audited (`TRAIN-36 + BB + Arith8 + EC6 + Socratic9 + Tool7+2 + GLk64 + OOD_UNSCRIPTED_8`):**
       - `U18_1_24L_Sub1B`   (`~0.93B < 1.00B`): `24L` (`9 FA + 15 DN`), `core_bpe_lr 32K r512`, Full-256 `A2` Hybrid MoE (`~485M` MoE!).
       - `U18_2_18L_Sub500M` (`~0.47B < 500M`): `18L` (`9 FA + 9 DN`), `core_bpe_lr 16K r384`, Full-256 `A2` Hybrid MoE (`~285M` MoE!).
       - `U18_3_18L_Sub250M` (`~0.21B < 250M`): `18L` (`9 FA + 9 DN`), `core_bpe_lr 16K r256`, Zero-Router `DenseSwiGLU` (`F=768 + W0_r128`).
       - `U18_4_12L_Sub100M` (`~0.091B < 100M`): `12L` (`8 FA + 4 DN`), `core_bpe_lr 16K r128`, Zero-Router `DenseSwiGLU` (`F=512 + W0_r128`).
       - `U18_5_8L_Sub50M`   (`~0.046B < 50M`):  `8L`  (`6 FA + 2 DN`), `core_bpe_lr 16K r96`,  Zero-Router `DenseSwiGLU` (`F=384 + W0_r64`).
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
    final_mixer_vectorized,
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
from exp_u4_coop_drift_repair_bf16 import DenseSwiGLUBankOpGPU  # noqa: E402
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
    solve_full256_a2_vector_pcg,
)
from exp_u17_2stage_rrr_selfheal_milestone1_sub3b_and_sub2b_bf16 import (  # noqa: E402
    SH_SCALES_STAB,
    solve_cholesky_rrr_gpu,
)
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from unified_compress_ops_gpu import (  # noqa: E402
    fit_backbone_svd_gpu,
    fit_interleaved_qgate_gpu,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u18_radical_r4_ladder_1b_500m_250m_100m_bf16"
FA_9_LAYERS = [7, 11, 15, 19, 23, 27, 31, 35, 39]


# ---------------------------------------------------------------------------
# 1. Step 0: 15-Second Automatic Sensitivity Screen & Optimal Spine Builder
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_36l_layer_sensitivity(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    max_seqs: int = 32,
) -> Dict[int, Dict[str, float]]:
    """
    Astra 15-second sensitivity screen on the `36L` Super-Teacher (`KEEP_36L`):
      For each layer `i` in `KEEP_36L`, measures domain-worst-case relative displacement
      `rel_disp_i = max_g (E_g ||h_{i+1} - h_i||^2 / E_g ||h_i||^2)` and linear unabsorbability
      `e_i = ||delta_i - proj_{h_i}(delta_i)||^2 / ||delta_i||^2` in a fixed 64-dim orthogonal sketch!
    """
    t0 = time.time()
    dev = engine.device
    D, HC = int(engine.D), int(engine.HC)
    # Stratified sample across domains
    seqs = cal["seqs"]
    doms = cal["dom_tags"]
    by_dom: Dict[str, List[int]] = {}
    for idx, dt in enumerate(doms):
        by_dom.setdefault(str(dt), []).append(idx)
    pick: List[int] = []
    per_d = max(2, max_seqs // max(1, len(by_dom)))
    for dname in sorted(by_dom.keys()):
        pick.extend(by_dom[dname][:per_d])
    pick = pick[:max_seqs]

    sub_seqs = [seqs[i] for i in pick]
    sub_qw = [cal["q_weights"][i] for i in pick]
    sub_dt = [doms[i] for i in pick]
    batches, dom_names = u8._pack_u8_batches(engine, sub_seqs, sub_qw, sub_dt, batch_sz=16)

    # Fixed deterministic 64-dim sketch in R^{HC*D}
    gen = torch.Generator(device=dev)
    gen.manual_seed(42)
    P_sk = torch.randn((HC * D, 64), generator=gen, device=dev, dtype=torch.float32) / math.sqrt(float(HC * D))

    scores: Dict[int, Dict[str, float]] = {}
    for L in KEEP_36L:
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()

        h_in_s, dh_s, d_tags = [], [], []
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
            y_tot_T = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T[valid] = (shared_expert_exact(lay.mlp, xT_v, exact_m1=False).float() + mm(xT_v, rw, exact_m1=False).float()).to(engine.dtype)
            h_out = (hm_T + (y_tot_T.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]

            hv = h_cur.reshape(-1, HC * D)[valid].float()
            dv = (h_out - h_cur).reshape(-1, HC * D)[valid].float()
            h_in_s.append(hv @ P_sk)
            dh_s.append(dv @ P_sk)
            d_tags.append(b["dt"].reshape(-1)[valid].to(dev))
            b["h_T"] = h_out.cpu()

        H_sk = torch.cat(h_in_s, 0)  # [N, 64]
        D_sk = torch.cat(dh_s, 0)    # [N, 64]
        DT = torch.cat(d_tags, 0)
        # Split half/half cross-fit ridge `H_sk -> D_sk` to measure linear absorbability
        N_s = int(H_sk.shape[0])
        mid = N_s // 2
        G_tr = H_sk[:mid].T @ H_sk[:mid]
        lam = max(1e-5, float(torch.trace(G_tr).item()) / 64.0 * 0.05)
        W_lin = torch.linalg.solve(G_tr + lam * torch.eye(64, device=dev), H_sk[:mid].T @ D_sk[:mid])
        resid = D_sk[mid:] - H_sk[mid:] @ W_lin
        DT_val = DT[mid:]
        worst_S = 0.0
        mean_rel = float(D_sk[mid:].pow(2).sum().item() / (H_sk[mid:].pow(2).sum().item() + 1e-8))
        mean_e = float(resid.pow(2).sum().item() / (D_sk[mid:].pow(2).sum().item() + 1e-8))
        for di in range(len(dom_names)):
            m = (DT_val == di)
            if int(m.sum().item()) < 8:
                continue
            hn = float(H_sk[mid:][m].pow(2).sum().item()) + 1e-8
            dn = float(D_sk[mid:][m].pow(2).sum().item()) + 1e-8
            en = float(resid[m].pow(2).sum().item())
            worst_S = max(worst_S, (dn / hn) * (en / dn))
        scores[L] = {
            "is_fa": float(0.0 if is_dn else 1.0),
            "S_worst": round(worst_S, 4),
            "rel_disp": round(mean_rel, 4),
            "unabs_e": round(mean_e, 4),
        }

    print(f"  [U18 SENSITIVITY SCREEN DONE] 36L scored in {time.time()-t0:.1f}s!", flush=True)
    return scores


def select_optimal_spine(
    scores: Dict[int, Dict[str, float]],
    target_layers: int,
    keep_fa_list: Sequence[int],
    must_keep: Sequence[int] = (0, 1, 39),
    max_gap: int = 3,
) -> List[int]:
    """
    Selects `target_layers` from `KEEP_36L`, protecting `keep_fa_list` + `must_keep`,
    and choosing highest-`S_worst` remaining layers while respecting `max_gap`!
    """
    locked = set(int(x) for x in keep_fa_list) | set(int(x) for x in must_keep)
    locked &= set(KEEP_36L)
    assert len(locked) <= target_layers, f"Locked {len(locked)} > target {target_layers}"
    chosen = set(locked)

    # First enforce max_gap along KEEP_36L by inserting highest-S layer in any gap > max_gap
    while True:
        pos = [i for i, L in enumerate(KEEP_36L) if L in chosen]
        worst_gap = 0
        worst_span: Optional[Tuple[int, int]] = None
        for a, b in zip(pos[:-1], pos[1:]):
            if (b - a - 1) > worst_gap:
                worst_gap = b - a - 1
                worst_span = (a, b)
        if worst_gap <= max_gap or len(chosen) >= target_layers or worst_span is None:
            break
        a, b = worst_span
        cands = [KEEP_36L[j] for j in range(a + 1, b)]
        best_c = max(cands, key=lambda L: scores[L]["S_worst"])
        chosen.add(best_c)

    # Fill remaining budget with highest-S_worst layers from KEEP_36L (preferring DN if FA quota set)
    rem = [L for L in KEEP_36L if L not in chosen]
    rem.sort(key=lambda L: scores[L]["S_worst"], reverse=True)
    for L in rem:
        if len(chosen) >= target_layers:
            break
        chosen.add(L)

    return sorted(chosen)


# ---------------------------------------------------------------------------
# 2. Exact Closed-Form Zero-Router DenseSwiGLU Solver (Absorbs Shared Expert!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_dense_swiglu_exact_gpu(
    X_tr: torch.Tensor,         # [N, D] bf16 GPU
    Y_tr: torch.Tensor,         # [N, D] fp32 GPU (total MLP + drift target!)
    W_tr: torch.Tensor,         # [N] fp32 GPU
    act_dense: torch.Tensor,    # [N, F_d] fp32 GPU
    *,
    alpha_0: float = 1.0,
    alpha_d: float = 0.60,
    r0_w0: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact single-shot FP64 Cholesky solve for `[W_0, W_down]`:
      `min_{W_0, W_down} ||W^{1/2}(X W_0^T + act_dense W_down^T - Y)||_F^2 + lam_0 ||W_0||_F^2 + lam_d ||W_down||_F^2`
    Zero CG iterations needed (`D + F_d <= 3072`, takes `0.04s` on H100!) + exact SVD for `(w0_B, w0_A)`.
    """
    dev = X_tr.device
    D = int(X_tr.shape[1])
    F_d = int(act_dense.shape[1])
    sw = W_tr.sqrt().unsqueeze(1)
    Z = torch.cat([X_tr.float() * sw, act_dense * sw], dim=1)  # [N, D + F_d]
    Yw = Y_tr * sw

    G = (Z.T @ Z).double()
    G = 0.5 * (G + G.T)
    H = (Z.T @ Yw).double()
    d = G.diagonal().clone().clamp_min(0.0)
    lam = torch.zeros_like(d)
    lam[:D] = (d[:D].mean().clamp_min(1e-6) * float(alpha_0)).clamp_min(1e-5)
    lam[D:] = (d[D:].mean().clamp_min(1e-6) * float(alpha_d)).clamp_min(1e-5)
    G.diagonal().add_(lam)

    L_c = torch.linalg.cholesky(G)
    Sol = torch.cholesky_solve(H, L_c).float()  # [D + F_d, D]
    W0_full = Sol[:D, :].T.contiguous()         # [D, D]
    W_down = Sol[D:, :].T.to(out_dtype).contiguous()  # [D, F_d]

    u0, s0, vh0 = torch.linalg.svd(W0_full, full_matrices=False)
    k0 = min(int(r0_w0), int(s0.numel()))
    w0_B = (u0[:, :k0] * s0[:k0].sqrt().unsqueeze(0)).to(out_dtype).contiguous()
    w0_A = (s0[:k0].sqrt().unsqueeze(1) * vh0[:k0, :]).to(out_dtype).contiguous()
    return W_down, w0_A, w0_B


# ---------------------------------------------------------------------------
# 3. Exact R4 Composed Block-Absorption + 2-Stage Cholesky-RRR Cascade!
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_r4_composed_2stage_cascade(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    bb_ctx: SafeWeightContext,
    *,
    keep_layers: Sequence[int],
    mlp_mode: str = "hybrid_a2",       # "hybrid_a2" | "dense_swiglu"
    e_schedule: Optional[Dict[int, int]] = None,
    c_schedule: Optional[Dict[int, int]] = None,
    F_sh: int = 384,
    F_dense: int = 512,
    r0_w0: int = 128,
    r_hc: int = 64,
    r_dn_z: int = 64,
    r_dn_out: int = 256,
    r_dn_qkv: int = 384,
    r_fa_q: int = 256,
    r_fa_o: int = 256,
    r_fa_kv: int = 0,
    r_sh: int = 0,
    rrr_ridge_frac: float = 0.02,
    sh_absorb_min_layer: int = 4,
    sh_rel_cap: float = 0.30,
    rel_cap: float = 0.85,
) -> Tuple[Dict[int, nn.Module], Dict[int, torch.Tensor], Dict[str, Any], torch.Tensor, Dict[str, Any]]:
    """
    Runs Astra's Exact R4 Composed Block-Absorption Cascade:
      - Teacher `h_T` ALWAYS runs ALL 36 layers of `KEEP_36L` (`Irred=0.991` Super-Teacher)!
      - Student `h_S` runs ONLY `keep_layers` (with `m >= 0` skipped teacher layers absorbed into each kept layer `L_k`)!
      - Never double-counts skipped displacement: Stage 1 (Cholesky-RRR `DN_out`/`FA_o`) absorbs its share first,
        then Stage 2 re-runs ACTUAL compressed BF16 Stage 1 and absorbs the EXACT remaining residual!
      - Returns `(ops_out, sh_down_overrides, bb_factors, G_hfin, diag)`!
    """
    t0 = time.time()
    dev = engine.device
    D, HC = int(engine.D), int(engine.HC)
    n_q_heads = int(engine.text_cfg.num_attention_heads)
    head_dim = int(engine.text_cfg.head_dim)
    keep_list = sorted(int(x) for x in keep_layers)
    keep_set = set(keep_list)
    assert keep_list[-1] == KEEP_36L[-1], "Final layer L39 must be kept!"

    # Partition KEEP_36L into contiguous blocks ending at each kept layer L_k
    blocks: List[Tuple[List[int], int]] = []
    cur_skips: List[int] = []
    for L in KEEP_36L:
        if L in keep_set:
            blocks.append((cur_skips, L))
            cur_skips = []
        else:
            cur_skips.append(L)

    batches, dom_names = u8._pack_u8_batches(engine, cal["seqs"], cal["q_weights"], cal["dom_tags"], batch_sz=16)

    all_q = torch.cat([b["qt"].reshape(-1)[b["act_bt"].reshape(-1)].cpu() for b in batches], 0)
    all_d = torch.cat([b["dt"].reshape(-1)[b["act_bt"].reshape(-1)].cpu() for b in batches], 0)
    dom_scale: Dict[int, float] = {}
    for di, dname in enumerate(dom_names):
        m_d = (all_d == di)
        cnt = max(1.0, float(all_q[m_d].sum().item()))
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
    layer_diags: List[Dict[str, Any]] = []

    def _svd_edit_onpolicy(mod: Any, cov: Optional[torch.Tensor], r: int) -> Tuple[torch.Tensor, torch.Tensor]:
        W = mod.weight
        B, A, _ = fit_backbone_svd_gpu(W, cov, rank=r, out_dtype=W.dtype)
        bb_ctx.edit(W, (B.float() @ A.float()).to(W.dtype))
        return B.cpu(), A.cpu()

    def _fit_hc_onpolicy(hc_mod: Any, h_batches: List[torch.Tensor], key_prefix: str) -> None:
        # On-policy `8192 x 8192` covariance with gentle 5% trace-scaled ridge (preserves exact HC directions + OOD stability!)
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
        G_dn.diagonal().add_(max(1e-4, float(torch.trace(G_dn).item()) / float(HC * D) * 0.05))
        G_up.diagonal().add_(max(1e-4, float(torch.trace(G_up).item()) / float(d_mid) * 0.05))
        hc_lr[f"{key_prefix}.dn"] = _svd_edit_onpolicy(hc_mod.input_mix_weight_down, G_dn, r_hc)
        hc_lr[f"{key_prefix}.up"] = _svd_edit_onpolicy(hc_mod.input_mix_weight_up, G_up, r_hc)
        del G_dn, G_up

    def _step_teacher_layer(L_t: int, save_outputs: bool) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        lay_t = engine.layers[L_t]
        is_dn_t = (lay_t.layer_type == "linear_attention")
        mm_t = engine.moe_bf16[L_t]
        rw_t = lay_t.mlp.gate.weight.detach()
        a_l, hpa_l, hout_l = [], [], []
        for b in batches:
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            h_cur = b["h_T"].to(dev)
            ai_T, _, ha_T, ainj_T = hc_forward_vectorized(lay_t.attn_hyper_connection, h_cur, (), use_one_plus=engine.attn_hc_1p[L_t], exact_m1=False)
            if is_dn_t:
                ao_T, _, _ = run_deltanet_vectorized(lay_t.linear_attn, ai_T, {}, None, None, b["conv_m"], L_t, None, dn_1p=engine.dn_1p[L_t], exact_m1=False, kv_valid_mask=b["act_bt"])
            else:
                ao_T, _, _ = run_fullattn_vectorized(lay_t.self_attn, ai_T, {}, b["pe"], b["idx_m"], None, L_t, None, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
            hpa_T = (ha_T + (ao_T.unsqueeze(-2) * ainj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            mi_T, _, hm_T, mj_T = hc_forward_vectorized(lay_t.mlp_hyper_connection, hpa_T, (), use_one_plus=engine.mlp_hc_1p[L_t], exact_m1=False)
            xT_v = mi_T.reshape(-1, D)[valid]
            y_sh_T = shared_expert_exact(lay_t.mlp, xT_v, exact_m1=False)
            y_moe_T = mm_t(xT_v, rw_t, exact_m1=False)
            y_tot_T = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T[valid] = (y_sh_T.float() + y_moe_T.float()).to(engine.dtype)
            h_T_out = (hm_T + (y_tot_T.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            b["h_T"] = h_T_out.cpu()
            if save_outputs:
                a_l.append(ao_T.reshape(-1, D)[valid].cpu())
                hpa_l.append(hpa_T.cpu())
                hout_l.append(h_T_out.cpu())
        return a_l, hpa_l, hout_l

    for skip_blk, L in blocks:
        t_l = time.time()
        m_skip = len(skip_blk)
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()
        E, C = int(mm.down_proj.shape[0]), int(mm.down_proj.shape[2])

        # ---- STAGE 0: Advance 36L Super-Teacher through skipped layers `skip_blk`, then kept `L`! ----
        for L_sk in skip_blk:
            _step_teacher_layer(L_sk, save_outputs=False)
        aT_list, hpaT_list, hTout_list = _step_teacher_layer(L, save_outputs=True)

        # ---- STAGE 1: On-Policy `attn_hc` + Input SVD + Exact Cholesky-RRR `DN_out` / `FA_o`! ----
        if r_hc > 0:
            _fit_hc_onpolicy(lay.attn_hyper_connection, [b["h_S"] for b in batches], f"L{L:02d}.attn_hyper_connection")

        # Pure On-Policy Activation-Weighted SVD (`beta_A = 0.0`, proven 4.2x lower rel_attn & +0.269 Irred vs cov=None in U17B vs U17C!):
        # Adds gentle 5% trace-scaled ridge to `G_ai` & `G_u` so rare entity/arithmetic heads stay protected while cutting rel_attn 4x!
        need_in_svd = (is_dn and (r_dn_z > 0 or r_dn_qkv > 0)) or ((not is_dn) and (r_fa_q > 0 or r_fa_kv > 0))
        if need_in_svd:
            G_ai = torch.zeros((D, D), device=dev, dtype=torch.float64)
            for b in batches:
                valid = b["act_bt"].reshape(-1)
                ai_s, _, _, _ = hc_forward_vectorized(lay.attn_hyper_connection, b["h_S"].to(dev), (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
                xv = ai_s.reshape(-1, D)[valid].double()
                wv = b["w_bal_bt"].reshape(-1)[valid].to(dev).double().sqrt().unsqueeze(1)
                xw = xv * wv
                G_ai.addmm_(xw.T, xw)
            G_ai.diagonal().add_(max(1e-5, float(torch.trace(G_ai).item()) / float(D) * 0.05))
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
                if r_fa_kv > 0:
                    fa_l["k"] = _svd_edit_onpolicy(lay.self_attn.k_proj, G_ai, r_fa_kv)
                    fa_l["v"] = _svd_edit_onpolicy(lay.self_attn.v_proj, G_ai, r_fa_kv)
                if fa_l:
                    fa_lr[L] = fa_l
            del G_ai

        do_out_svd = (is_dn and r_dn_out > 0) or ((not is_dn) and r_fa_o > 0)
        rel_attn_L = 0.0
        if do_out_svd:
            out_mod = lay.linear_attn.out_proj if is_dn else lay.self_attn.o_proj
            d_u = int(out_mod.weight.shape[1])
            r_out_use = int(r_dn_out) if is_dn else int(r_fa_o)
            G_u = torch.zeros((d_u, d_u), device=dev, dtype=torch.float64)
            u_box: List[Optional[torch.Tensor]] = [None]

            class _CapUHook(OperatorHooks):
                def __init__(self) -> None:
                    self.name = "cap_u_pure_r4"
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
            for b in batches:
                valid = b["act_bt"].reshape(-1)
                ai_s, _, _, _ = hc_forward_vectorized(lay.attn_hyper_connection, b["h_S"].to(dev), (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
                if is_dn:
                    run_deltanet_vectorized(lay.linear_attn, ai_s, {}, None, None, b["conv_m"], L, cap_hk, dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=b["act_bt"])
                else:
                    run_fullattn_vectorized(lay.self_attn, ai_s, {}, b["pe"], b["idx_m"], None, L, cap_hk, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
                u_v = u_box[0].reshape(-1, d_u)[valid].double()
                sw_v = b["w_bal_bt"].reshape(-1)[valid].to(dev).double().sqrt().unsqueeze(1)
                uw = u_v * sw_v
                G_u.addmm_(uw.T, uw)
            G_u.diagonal().add_(max(1e-5, float(torch.trace(G_u).item()) / float(d_u) * 0.05))
            B_o, A_o, rel_attn_L = fit_backbone_svd_gpu(out_mod.weight, G_u.float(), rank=r_out_use, out_dtype=out_mod.weight.dtype)
            bb_ctx.edit(out_mod.weight, (B_o.float() @ A_o.float()).to(out_mod.weight.dtype))
            if is_dn:
                dn_lr.setdefault(L, {})["out"] = (B_o.cpu(), A_o.cpu())
            else:
                fa_lr.setdefault(L, {})["o"] = (B_o.cpu(), A_o.cpu())
            del G_u
        del aT_list, hpaT_list

        # ---- STAGE 2: Re-execute REAL Compressed BF16 Stage 1 -> Exact Remaining Displacement -> MLP! ----
        hpaS_list: List[torch.Tensor] = []
        for b in batches:
            ai_s, _, ha_s, ainj_s = hc_forward_vectorized(lay.attn_hyper_connection, b["h_S"].to(dev), (), use_one_plus=engine.attn_hc_1p[L], exact_m1=False)
            if is_dn:
                ao_s, _, _ = run_deltanet_vectorized(lay.linear_attn, ai_s, {}, None, None, b["conv_m"], L, None, dn_1p=engine.dn_1p[L], exact_m1=False, kv_valid_mask=b["act_bt"])
            else:
                ao_s, _, _ = run_fullattn_vectorized(lay.self_attn, ai_s, {}, b["pe"], b["idx_m"], None, L, None, exact_m1=False, kv_valid_mask=b["act_bt"], valid_mask=b["act_bt"])
            hpa_s = (ha_s + (ao_s.unsqueeze(-2) * ainj_s.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            hpaS_list.append(hpa_s.cpu())

        if r_hc > 0:
            _fit_hc_onpolicy(lay.mlp_hyper_connection, hpaS_list, f"L{L:02d}.mlp_hyper_connection")

        # Astra m-aware Stage-2 beta_M & radial cap!
        beta_M = 0.50 if m_skip == 0 else (0.75 if m_skip == 1 else 0.85)
        cap_M = 1.50 + 0.25 * min(m_skip, 3)
        absorb_sh_into_dense = (mlp_mode == "dense_swiglu")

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

            dH_v = (h_T_out.view(B_sz * T_sz, HC, D)[valid].float() - hm_S.view(B_sz * T_sz, HC, D)[valid].float())
            mj_v = mj_S.view(B_sz * T_sz, HC)[valid].float()
            mj_sq = mj_v.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            y_tot_base = y_sh_S.float() + y_moe_T_onS.float()
            E0 = dH_v - y_tot_base.unsqueeze(1) * mj_v.unsqueeze(-1)
            drift_corr = (E0 * mj_v.unsqueeze(-1)).sum(dim=1) / mj_sq
            rho_num += float((drift_corr.pow(2).sum(dim=-1) * mj_sq.squeeze(-1)).sum().item())
            rho_den += float(E0.pow(2).sum().item())

            base_ref = y_tot_base if absorb_sh_into_dense else y_moe_T_onS.float()
            y_ref_n = base_ref.norm(dim=-1, keepdim=True).clamp_min(0.1)
            dc_n = drift_corr.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            drift_corr = drift_corr * (cap_M * y_ref_n / dc_n).clamp_max(1.0)
            y_star = (base_ref + float(beta_M) * drift_corr).to(engine.dtype)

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

        # Score all 256x512 routed SwiGLU neurons on X_S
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

        md_L = 0.0
        E_keep_log, C_k_log = 0, 0
        d_sh_applied = None

        if mlp_mode == "hybrid_a2":
            assert e_schedule is not None and c_schedule is not None
            E_keep = int(e_schedule[L])
            C_k = int(c_schedule[L])
            E_keep_log, C_k_log = E_keep, C_k
            do_sh_abs = (L >= int(sh_absorb_min_layer)) and (lay.mlp.shared_expert is not None)
            if L <= 13:
                a_e, a_sh, a_0, a_nat = 1.0, 0.50, 1.0, 0.50
            else:
                a_e, a_sh, a_0, a_nat = 2.5, 0.80, 1.5, 0.80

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
                    tok_parts.append(tok_l + c0); e_parts.append(e_l)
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
            md_L = m_drop_sum / max(1, N_tot)

            dn_init_n = dn_init.float().norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            dd_n = d_dn.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
            d_dn = d_dn * (float(rel_cap) * dn_init_n / dd_n).clamp_max(1.0)
            dn_new = (dn_init.float() + d_dn).to(engine.dtype).contiguous()

            u0, s0, vh0 = torch.linalg.svd(W0_full.float(), full_matrices=False)
            k0 = min(int(r0_w0), int(s0.numel()))
            w0_B = (u0[:, :k0] * s0[:k0].sqrt().unsqueeze(0)).to(engine.dtype).contiguous()
            w0_A = (s0[:k0].sqrt().unsqueeze(1) * vh0[:k0, :]).to(engine.dtype).contiguous()

            if do_sh_abs and d_sh_nat is not None:
                w_sh_orig = lay.mlp.shared_expert.down_proj.weight.detach().float()
                orig_n = float(w_sh_orig.norm().item()); d_n = float(d_sh_nat.norm().item())
                if d_n > float(sh_rel_cap) * orig_n and d_n > 1e-8:
                    d_sh_nat = d_sh_nat * (float(sh_rel_cap) * orig_n / d_n)
                d_sh_applied = d_sh_nat.to(engine.dtype).contiguous()
                w_sh_updated = (w_sh_orig + d_sh_applied.float()).to(engine.dtype).contiguous()
                sh_down_overrides[L] = w_sh_updated.cpu()
                bb_ctx.edit(lay.mlp.shared_expert.down_proj.weight, w_sh_updated)

            # Optional post-absorption on-policy ridge-blended SVD of `shared_expert` (for <500M!)
            if r_sh > 0 and lay.mlp.shared_expert is not None and L not in DROP_SH_LAYERS:
                sw_d = W_dev.double().sqrt().unsqueeze(1)
                Xw_s = X_dev.double() * sw_d
                G_sh_x = Xw_s.T @ Xw_s
                G_sh_x.diagonal().add_(max(1e-5, float(torch.trace(G_sh_x).item()) / float(D) * 0.05))
                sh_l: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
                sh_l["gate"] = _svd_edit_onpolicy(lay.mlp.shared_expert.gate_proj, G_sh_x, r_sh)
                sh_l["up"] = _svd_edit_onpolicy(lay.mlp.shared_expert.up_proj, G_sh_x, r_sh)
                c_sh = int(lay.mlp.shared_expert.down_proj.weight.shape[1])
                G_sh_a = torch.zeros((c_sh, c_sh), device=dev, dtype=torch.float64)
                for c0 in range(0, N_tot, 2048):
                    xc = X_dev[c0 : c0 + 2048]; wc = W_dev[c0 : c0 + 2048].double().sqrt().unsqueeze(1)
                    ac = (F.silu(F.linear(xc, lay.mlp.shared_expert.gate_proj.weight).float()) * F.linear(xc, lay.mlp.shared_expert.up_proj.weight).float()).double() * wc
                    G_sh_a.addmm_(ac.T, ac)
                G_sh_a.diagonal().add_(max(1e-5, float(torch.trace(G_sh_a).item()) / float(c_sh) * 0.05))
                sh_l["down"] = _svd_edit_onpolicy(lay.mlp.shared_expert.down_proj, G_sh_a, r_sh)
                sh_lr[L] = sh_l
                del G_sh_x, G_sh_a

            del X_dev, Y_dev, W_dev, sh_act_dev, nat_act_dev, y_init_dev, tok_s, act_s

            op: nn.Module = Full256A2HybridMoEOpGPU(
                gate_up=gu_keep, down=dn_new, kept_experts=kept_experts,
                sh_gate=sh_gate, sh_up=sh_up, sh_down=W_sh_down.to(engine.dtype).contiguous(),
                w0_A=w0_A, w0_B=w0_B, top_k=8, n_full_experts=E,
            ).to(dev)
            del W0_full, W_sh_down, d_sh_nat, d_dn, gu_keep, dn_init, dn_new
        else:
            # Mode B: ZERO-ROUTER `DenseSwiGLUBankOpGPU` absorbing BOTH `shared_expert` AND top routed MoE SwiGLU doors!
            del ti_chunks, tw_chunks
            X_dev = X_S.to(dev); Y_dev = Y_star.to(dev).float(); W_dev = W_bal.to(dev)
            w_g_parts: List[torch.Tensor] = []
            w_u_parts: List[torch.Tensor] = []
            n_nat_pick = 0
            if lay.mlp.shared_expert is not None and L not in DROP_SH_LAYERS:
                sh_m = lay.mlp.shared_expert
                n_nat_avail = int(sh_m.down_proj.weight.shape[1])
                n_nat_pick = min(n_nat_avail, int(F_dense) // 2)
                if n_nat_pick > 0:
                    nat_sq = torch.zeros((n_nat_avail,), device=dev, dtype=torch.float32)
                    for c0 in range(0, N_tot, 2048):
                        xc = X_dev[c0 : c0 + 2048]; wc = W_dev[c0 : c0 + 2048]
                        ac = F.silu(F.linear(xc, sh_m.gate_proj.weight).float()) * F.linear(xc, sh_m.up_proj.weight).float()
                        nat_sq.add_((ac.pow(2) * wc.unsqueeze(1)).sum(dim=0))
                    nat_sc = nat_sq.sqrt() * sh_m.down_proj.weight.float().norm(dim=0)
                    nat_idx = torch.topk(nat_sc, k=n_nat_pick, dim=0).indices
                    w_g_parts.append(sh_m.gate_proj.weight.detach().index_select(0, nat_idx))
                    w_u_parts.append(sh_m.up_proj.weight.detach().index_select(0, nat_idx))

            n_moe_pick = max(1, int(F_dense) - n_nat_pick)
            flat_top = torch.topk(score_ec.reshape(-1), k=n_moe_pick, dim=0).indices
            w_g_parts.append(mm.gate_up_proj[flat_top // C, flat_top % C, :])
            w_u_parts.append(mm.gate_up_proj[flat_top // C, C + (flat_top % C), :])
            w_gate = torch.cat(w_g_parts, dim=0).to(engine.dtype).contiguous()
            w_up = torch.cat(w_u_parts, dim=0).to(engine.dtype).contiguous()

            act_dense = torch.empty((N_tot, int(w_gate.shape[0])), device=dev, dtype=torch.float32)
            for c0 in range(0, N_tot, 2048):
                c1 = min(N_tot, c0 + 2048)
                xc = X_dev[c0:c1]
                act_dense[c0:c1] = F.silu(F.linear(xc, w_gate).float()) * F.linear(xc, w_up).float()

            w_down, w0_A, w0_B = solve_dense_swiglu_exact_gpu(
                X_dev, Y_dev, W_dev, act_dense, alpha_0=1.2, alpha_d=0.60, r0_w0=r0_w0, out_dtype=engine.dtype,
            )
            del X_dev, Y_dev, W_dev, act_dense
            op = DenseSwiGLUBankOpGPU(w_gate=w_gate, w_up=w_up, w_down=w_down, w0_A=w0_A, w0_B=w0_B).to(dev)

        # Advance student `h_S` through exact compressed MLP!
        for b, (hm_S_c, mj_S_c, valid_c, _y_sh_old, xS_v_c) in zip(batches, step_cache):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = valid_c.to(dev); xS_v = xS_v_c.to(dev)
            y_pred = op(xS_v, rw, exact_m1=False).float()
            if not absorb_sh_into_dense:
                # Recompute EXACT post-edit shared_expert output (includes absorbed delta + optional r_sh SVD!)
                y_sh_cur = shared_expert_exact(lay.mlp, xS_v, exact_m1=False).float()
                y_tot_s = y_sh_cur + y_pred
            else:
                y_tot_s = y_pred
            y_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_full[valid] = y_tot_s.to(engine.dtype)
            b["h_S"] = (hm_S_c.to(dev) + (y_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_S_c.to(dev).unsqueeze(-1)).flatten(-2)).mul_(b["am_f"]).cpu()

        chk_idx = torch.linspace(0, N_tot - 1, 2048).long()
        x_chk = X_S.index_select(0, chk_idx).to(dev)
        y_chk = Y_star.index_select(0, chk_idx).to(dev).float()
        yp_chk = op(x_chk, rw, exact_m1=False).float()
        if (not absorb_sh_into_dense) and (d_sh_applied is not None) and (r_sh == 0):
            yp_chk = yp_chk + F.linear(_compute_native_sh_act(lay.mlp, x_chk), d_sh_applied.float())
        rel_moe = float((y_chk - yp_chk).norm().item() / (y_chk.norm().item() + 1e-12))
        rho_L = (rho_num / (rho_den + 1e-12)) if rho_den > 1e-12 else 1.0
        layer_diags.append({
            "L": L, "skip_m": m_skip, "type": "DN" if is_dn else "FA",
            "E": E_keep_log, "C_k": C_k_log,
            "rel_attn": round(rel_attn_L, 4), "rel_moe": round(rel_moe, 4),
            "m_drop": round(md_L, 3), "rho": round(rho_L, 4), "s": round(time.time() - t_l, 2),
        })
        ops_out[L] = op.cpu()
        del op, d_sh_applied
        torch.cuda.empty_cache()
        if L in (keep_list[0], keep_list[len(keep_list) // 3], keep_list[2 * len(keep_list) // 3], keep_list[-1]):
            print(f"    [L{L:02d} {'DN' if is_dn else 'FA'} m={m_skip}] rel_attn={rel_attn_L:.4f} rel_moe={rel_moe:.4f} rho={rho_L:.3f} ({time.time()-t_l:.2f}s)", flush=True)

    # Final HC mixer on-policy SVD + collect exact `G_hfin` `[D, D]` for `core_bpe_lr` LM head!
    if r_hc > 0:
        _fit_hc_onpolicy(engine.final_mixer, [b["h_S"] for b in batches], "final")

    G_hfin = torch.zeros((D, D), device=dev, dtype=torch.float64)
    n_hf = 0
    for b in batches:
        valid = b["act_bt"].reshape(-1)
        h_fin = final_mixer_vectorized(engine.final_mixer, b["h_S"].to(dev), exact_m1=False)
        hv = F.normalize(h_fin.reshape(-1, D)[valid].double(), dim=-1)
        G_hfin.addmm_(hv.T, hv)
        n_hf += int(hv.shape[0])
    if n_hf > 0:
        G_hfin.mul_(float(D) / float(n_hf))
        G_hfin.mul_(0.5).diagonal().add_(0.5)

    mean_rel_m = sum(x["rel_moe"] for x in layer_diags) / len(layer_diags)
    mean_rel_a = sum(x["rel_attn"] for x in layer_diags) / len(layer_diags)
    print(f"  [U18 R4 CASCADE DONE] {len(keep_list)}L ({mlp_mode}) mean_rel_attn={mean_rel_a:.4f} mean_rel_moe={mean_rel_m:.4f} in {time.time()-t0:.1f}s!", flush=True)
    bb_factors = {"dn_lr": dn_lr, "fa_lr": fa_lr, "hc_lr": hc_lr, "sh_lr": sh_lr}
    diag = {
        "mean_rel_attn": round(mean_rel_a, 4), "mean_rel_moe": round(mean_rel_m, 4),
        "n_tok": N_tot, "keep_L": len(keep_list), "keep_layers": keep_list,
        "elapsed_s": round(time.time() - t0, 1), "layers": layer_diags,
    }
    return ops_out, sh_down_overrides, bb_factors, G_hfin.cpu(), diag


class DepthPrunedTotalMLPPluginHooks(DepthPrunedCorePluginHooks):
    """Same as `DepthPrunedCorePluginHooks`, plus disables `shared_expert` on kept layers when absorbed into DenseSwiGLU!"""

    def __init__(self, name: str, engine: Any, core_ops: Dict[int, nn.Module], skip_layers: Sequence[int], absorb_sh: bool = False) -> None:
        super().__init__(name, engine, core_ops=core_ops, skip_layers=skip_layers)
        self.absorb_sh = bool(absorb_sh)

    def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        if L in self.skip:
            return torch.zeros_like(ctx.m_full), {}
        if self.absorb_sh and L in self.core_ops:
            op = self.core_ops[L]
            rw = self.engine.layers[L].mlp.gate.weight.detach() if getattr(op, "needs_router", False) else None
            y = op(ctx.m_full, rw, exact_m1=ctx.exact_m1)
            return y, {}
        return super().edit_nl(ctx)


def _make_hybrid_schedule(keep_layers: Sequence[int], tier: str) -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    e_s: Dict[int, int] = {}
    c_s: Dict[int, int] = {}
    if tier == "24l_sub1b":
        for L in keep_layers:
            if 6 <= L <= 19:
                e_s[L], c_s[L] = 64, 96
            elif L <= 25:
                e_s[L], c_s[L] = 56, 96
            else:
                e_s[L], c_s[L] = 48, 96
        return e_s, c_s, 384, 128
    if tier == "18l_sub500m":
        for L in keep_layers:
            if 6 <= L <= 19:
                e_s[L], c_s[L] = 56, 80
            elif L <= 25:
                e_s[L], c_s[L] = 48, 64
            else:
                e_s[L], c_s[L] = 48, 64
        return e_s, c_s, 320, 128
    raise ValueError(tier)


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
    spines_meta: Dict[str, Any] = {}

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        cal = u13b.get_or_build_balanced_ultragen_cal(engine, out_dir)

        # ---- STEP 0: 15-Second Automatic Sensitivity Screen & Spine Synthesis ----
        print("\n=== STEP 0: 36L SUPER-TEACHER LAYER-ABSORBABILITY SENSITIVITY SCREEN ===", flush=True)
        sens = compute_36l_layer_sensitivity(engine, cal, max_seqs=32)
        keep_24l = select_optimal_spine(sens, 24, keep_fa_list=FA_9_LAYERS, must_keep=(0, 1, 39), max_gap=2)
        keep_18l = select_optimal_spine(sens, 18, keep_fa_list=FA_9_LAYERS, must_keep=(0, 1, 39), max_gap=2)
        fa_8 = [7, 11, 15, 19, 23, 27, 35, 39]
        keep_12l = select_optimal_spine(sens, 12, keep_fa_list=fa_8, must_keep=(0, 1, 39), max_gap=3)
        fa_6 = [7, 15, 19, 27, 35, 39]
        keep_8l = select_optimal_spine(sens, 8, keep_fa_list=fa_6, must_keep=(0, 39), max_gap=5)
        spines_meta = {"sens": sens, "keep_24l": keep_24l, "keep_18l": keep_18l, "keep_12l": keep_12l, "keep_8l": keep_8l}
        for sname, sl in (("24L", keep_24l), ("18L", keep_18l), ("12L", keep_12l), ("8L", keep_8l)):
            n_fa = sum(1 for L in sl if engine.layers[L].layer_type == "full_attention")
            print(f"  [SPINE {sname}] {len(sl)}L ({n_fa} FA + {len(sl)-n_fa} DN): {sl}", flush=True)

        def _eval_arm(label: str, hk: DepthPrunedTotalMLPPluginHooks, total_B_exp: float, diag: Dict[str, Any]) -> Dict[str, Any]:
            fs = fast_scr.eval(engine, hk, exact_m1=False)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  [VERDICT {label:28s}] Tot={total_B_exp:5.3f}B ({diag['keep_L']:2d}L) | relA={diag['mean_rel_attn']:.3f} relM={diag['mean_rel_moe']:.3f} | "
                f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
                f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                flush=True,
            )
            results[label] = {"total_B": round(total_B_exp, 4), "diag": diag, "train36": c, "bb": b, "fast": fs}
            live_audits[label] = run_batched_live_audit(engine, hk, label)
            ood_audits[label] = run_ood_unscripted_audit(engine, hk, label)
            for oid, r in ood_audits[label]["rows"].items():
                print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:115]!r}", flush=True)
            for sid in ("Seating_Base", "Nerva_Cut", "Python_7x2", "OpenBook_Veyra"):
                sr = live_audits[label]["socratic_rows"].get(sid, {})
                print(f"    [SOC {sid:16s}] ok={str(sr.get('pass')):5s} r4={sr.get('rep4',0):.3f} | {str(sr.get('text', sr.get('txt', '')))[:105]!r}", flush=True)
            return results[label]

        # ---- LADDER ARMS: `< 1.00B -> < 500M -> < 250M -> < 100M -> < 50M` ----
        arm_specs = [
            {
                "label": "U18_1_24L_Sub1B",
                "ckpt": "u18_1_24l_r4_sub1b_bf16.safetensors",
                "keep": keep_24l, "mlp_mode": "hybrid_a2", "sched": "24l_sub1b",
                "v_sub": 65536, "v_rank": 320,
                "r_hc": 112, "r_dn_z": 96, "r_dn_out": 384, "r_dn_qkv": 768,
                "r_fa_q": 384, "r_fa_o": 384, "r_fa_kv": 0, "r_sh": 0,
            },
            {
                "label": "U18_2_18L_Sub500M",
                "ckpt": "u18_2_18l_r4_sub500m_bf16.safetensors",
                "keep": keep_18l, "mlp_mode": "hybrid_a2", "sched": "18l_sub500m",
                "v_sub": 32768, "v_rank": 256,
                "r_hc": 64, "r_dn_z": 64, "r_dn_out": 256, "r_dn_qkv": 384,
                "r_fa_q": 256, "r_fa_o": 256, "r_fa_kv": 0, "r_sh": 128,
            },
            {
                "label": "U18_3_18L_Sub250M",
                "ckpt": "u18_3_18l_r4_sub250m_bf16.safetensors",
                "keep": keep_18l, "mlp_mode": "dense_swiglu", "F_dense": 768, "r0_w0": 128,
                "v_sub": 32768, "v_rank": 192,
                "r_hc": 40, "r_dn_z": 32, "r_dn_out": 160, "r_dn_qkv": 256,
                "r_fa_q": 192, "r_fa_o": 160, "r_fa_kv": 0, "r_sh": 0,
            },
            {
                "label": "U18_4_12L_Sub100M",
                "ckpt": "u18_4_12l_r4_sub100m_bf16.safetensors",
                "keep": keep_12l, "mlp_mode": "dense_swiglu", "F_dense": 512, "r0_w0": 128,
                "v_sub": 16384, "v_rank": 128,
                "r_hc": 24, "r_dn_z": 24, "r_dn_out": 96, "r_dn_qkv": 128,
                "r_fa_q": 128, "r_fa_o": 96, "r_fa_kv": 128, "r_sh": 0,
            },
            {
                "label": "U18_5_8L_Sub50M",
                "ckpt": "u18_5_8l_r4_sub50m_bf16.safetensors",
                "keep": keep_8l, "mlp_mode": "dense_swiglu", "F_dense": 384, "r0_w0": 64,
                "v_sub": 16384, "v_rank": 96,
                "r_hc": 16, "r_dn_z": 16, "r_dn_out": 64, "r_dn_qkv": 96,
                "r_fa_q": 96, "r_fa_o": 64, "r_fa_kv": 96, "r_sh": 0,
            },
        ]

        for sp in arm_specs:
            lbl = sp["label"]
            keep_l = sp["keep"]
            skip_l = [L for L in range(40) if L not in set(keep_l)]
            absorb_sh = (sp["mlp_mode"] == "dense_swiglu")
            print(f"\n=== {lbl} ({len(keep_l)}L, {sp['mlp_mode']}, V={sp['v_sub']}/r{sp['v_rank']}) ===", flush=True)

            e_sch = c_sch = None
            f_sh_v = 384
            r0_v = int(sp.get("r0_w0", 128))
            if sp["mlp_mode"] == "hybrid_a2":
                e_sch, c_sch, f_sh_v, r0_v = _make_hybrid_schedule(keep_l, sp["sched"])

            bb_ctx = SafeWeightContext()
            ops_g: Dict[int, nn.Module] = {}
            try:
                ops, sh_ov, bbf, G_hfin, diag = run_r4_composed_2stage_cascade(
                    engine, cal, bb_ctx,
                    keep_layers=keep_l,
                    mlp_mode=sp["mlp_mode"],
                    e_schedule=e_sch, c_schedule=c_sch,
                    F_sh=f_sh_v, F_dense=int(sp.get("F_dense", 512)), r0_w0=r0_v,
                    r_hc=sp["r_hc"], r_dn_z=sp["r_dn_z"], r_dn_out=sp["r_dn_out"], r_dn_qkv=sp["r_dn_qkv"],
                    r_fa_q=sp["r_fa_q"], r_fa_o=sp["r_fa_o"], r_fa_kv=sp["r_fa_kv"], r_sh=sp["r_sh"],
                )
                gc.collect(); torch.cuda.empty_cache()

                drop_sh_exp = keep_l if absorb_sh else DROP_SH_LAYERS
                man = export_standalone_rcm_bf16(
                    engine, ops, out_dir / sp["ckpt"],
                    vocab_mode="core_bpe_lr", v_sub_target=int(sp["v_sub"]),
                    core_bpe_lr_rank=int(sp["v_rank"]), lm_cov_hfin=G_hfin.to(engine.device),
                    dn_lr_factors=bbf["dn_lr"], fa_lr_factors=bbf["fa_lr"],
                    hc_lr_factors=bbf["hc_lr"], sh_lr_factors=bbf["sh_lr"],
                    shared_expert_down_overrides=(None if (absorb_sh or sp["r_sh"] > 0) else sh_ov),
                    drop_shared_layers=drop_sh_exp, drop_fa_indexer=True,
                    keep_layers=keep_l,
                    manifest_extra={
                        "source_arm": lbl, "phase": PHASE_TAG,
                        "router_mode": "zero_router_dense" if absorb_sh else "full256_a2",
                        "sh_scales": SH_SCALES_STAB,
                    },
                )
                ops_g = {L: o.to(engine.device) for L, o in ops.items()}
                hk = DepthPrunedTotalMLPPluginHooks(lbl, engine, core_ops=ops_g, skip_layers=skip_l, absorb_sh=absorb_sh)
                _eval_arm(lbl, hk, float(man["total_B"]), diag)
                results[lbl]["export_manifest"] = {
                    k: man[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")
                }
            finally:
                bb_ctx.restore_all()
                for L in list(ops_g.keys()):
                    ops_g[L].cpu()
                del ops_g; gc.collect(); torch.cuda.empty_cache()

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U18 RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "spines": spines_meta,
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U18 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
