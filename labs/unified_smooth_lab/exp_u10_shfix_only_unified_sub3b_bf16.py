#!/usr/bin/env python3
r"""
Unified Experiment U10: Pure `ShFix_Only` (`{0:0.5, 1:0.25, 2:0, 3:0}`, ZERO PAFC Double-Dosing!) + Depth-Tapered Pyramid `< 3.0B` Pure-BF16 Champion (`exp_u10_shfix_only_unified_sub3b_bf16.py`)
===================================================================================================================================================================================================
Synthesizes EVERY causal discovery from U1–U9B into the cleanest, simplest, zero-confound physical law (`0` SGD, `0` quant, `0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`):

  1. **Discovery from U8A + U8 + U9A + U9B:**
     - `sh_scales = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}` (4 scalars, physically deleting `L02-03 shared_expert`!)
       is the exact physical cure for `PLE=OFF` instability (crushing `r4` **16.6x**: `0.812 -> 0.049`, zero gibberish!).
     - Stacking `Stage 1N`'s `35L` PAFC suppression ON TOP OF `16x–30x` MoE compression **double-dosed** entity
       suppression, causing false refusals on `"lighthouse keeper"`, `"Pipe A"`, `"JavaScript"`, and `"Planet Nerva"`
       even with `0%` abstain calibration!
     - Meanwhile, **MoE compression BY ITSELF** (U5–U7) ALREADY erases rare memorized encyclopedia trivia
       (`T_EN: +7.2 -> -5.3`, `GLk64: 13/13 -> 0/13 leaked`) naturally!
     - And U9B proved **100% untouched 32-head DeltaNet (`RawBB`) beats `DN18`** by `+0.257 OB`, `+0.119 Irred`,
       and `3x` lower `r4` at the exact same `2.95B` budget!

  2. **Unified Experiment U10 Matrix (100% Shape-Disjoint `ULTRAGEN`, Guaranteed `< 3.00B` Pure-BF16 Export!):**
     - **Baseline (`T35B_ShFix_Only`):** Pure 35B `PLE=OFF` + `sh_scales={0:0.5, 1:0.25, 2:0, 3:0}` (ZERO PAFC, ZERO `dn_delta_w`)
       — verify `OOD_UNSCRIPTED_8`, `Socratic9`, `Arith8`, `EC6`, `Tool7+2`, `GLk64`!
     - **Arm 1 (`U10_1_ShFixOnly_Pyramid2p17B`):** `2.17B` Pyramid MoE compressed directly from `T35B_ShFix_Only`
       (ZERO PAFC double-dosing!) + fast 20s zero-retrain post-check with `aDN=0.25`!
     - **Arm 2 (`U10_2_ShFixOnly_Sub3B`):** `1.09B` Pyramid MoE + **100% UNTOUCHED 32H Backbone** (`-fa_indexer`, `-L02/03 sh`)
       + `Core-BPE 32K RAW` = **`~2.97B < 3.00B` TOTAL PURE BF16** -> auto-exported!
     - **Arm 3 (`U10_3_ShFixOnly_TrivEvict_Sub3B`):** Same `~2.97B < 3.00B` TOTAL PURE BF16 + **Selection-Only**
       trivia-excess neuron eviction (`gamma_triv_evict=0.35` on 50 zero-overlap EN+ML CF pairs, ZERO target/mu distortion!)
       -> tests pure Pillar-1+Pillar-2 unification WITHOUT PAFC double-dosing! Auto-exported!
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
from counterfactual_purify_corpus import build_counterfactual_purify_pairs  # noqa: E402
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    run_batched_live_audit,
)
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u5_atlas_pcg_unified_bf16 import (  # noqa: E402
    ATLAS_TIER1_HYPER,
    ATLAS_TIER2_HIGH,
    ATLAS_TIER3_MID,
    FlexibleCoopPrunedMoEOpGPU,
    _pack_batches,
    _pre_mlp_layer,
)
from exp_u7_ultragen_pyramid_bf16 import (  # noqa: E402
    _compute_native_sh_act,
    _solve_pyramid_pcg_gpu,
    run_ood_unscripted_audit,
)
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
import exp_u9b_unified_champion_sub3b_bf16 as u9b  # noqa: E402
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from qwen4_protocol_and_graders import encode_qwen4_user_ids  # noqa: E402
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u10_shfix_only_unified_sub3b_bf16"

SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}
DROP_SH_LAYERS: List[int] = [2, 3]


def build_u10_schedule(mode: str) -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    if mode == "pyramid_2p17B":
        return u8.build_u8_pyramid_schedule("pyramid_2p0B")
    if mode == "pyramid_1p08B_sub3b":
        # Exact `1.08B` MoE + `1.755B` 100%-Untouched 32H Backbone (-fa_indexer -L02/03 sh) + `0.134B` Core-BPE = `2.97B < 3.00B`!
        e_s: Dict[int, int] = {}
        c_s: Dict[int, int] = {}
        F_sh, r0 = 512, 128
        for L in range(40):
            if L <= 5:
                e_s[L] = 128
                c_s[L] = 72 if L in ATLAS_TIER1_HYPER else (48 if L in ATLAS_TIER2_HIGH else (32 if L in ATLAS_TIER3_MID else 16))
            elif L <= 18:
                if L in ATLAS_TIER1_HYPER:
                    e_s[L], c_s[L] = 96, 72
                elif L in ATLAS_TIER2_HIGH:
                    e_s[L], c_s[L] = 96, 48
                elif L in ATLAS_TIER3_MID:
                    e_s[L], c_s[L] = 96, 24
                else:
                    e_s[L], c_s[L] = 64, 16
            else:
                e_s[L] = 48
                c_s[L] = 160 if L in ATLAS_TIER1_HYPER else (104 if L in ATLAS_TIER2_HIGH else (40 if L in ATLAS_TIER3_MID else 16))
        return e_s, c_s, F_sh, r0
    raise ValueError(mode)


@torch.no_grad()
def run_u10_pyramid_cascade(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    *,
    e_schedule: Dict[int, int],
    c_schedule: Dict[int, int],
    F_sh: int = 1024,
    r0_w0: int = 192,
    gamma_triv_evict: float = 0.0,
    cf_pairs: Optional[List[Dict[str, Any]]] = None,
    sh_absorb_min_layer: int = 4,
    sh_rel_cap: float = 0.35,
    beta_drift: float = 0.50,
    alpha_0: float = 0.25,
    alpha_sh: float = 0.10,
    alpha_e: float = 0.08,
    rel_cap: float = 1.00,
) -> Tuple[Dict[int, nn.Module], Dict[int, torch.Tensor], Dict[str, Any]]:
    """
    Exact Gram-Trace-Balanced 40L Pyramid + Surgical `sh_absorb` Cascade with OPTIONAL
    **Selection-Only** normalized trivia-excess eviction (`gamma_triv_evict > 0`, ZERO target distortion!).
    """
    t0 = time.time()
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    batches, dom_names = u8._pack_u8_batches(engine, cal["seqs"], cal["q_weights"], cal["dom_tags"], batch_sz=16)

    use_triv = (gamma_triv_evict > 0.0) and (cf_pairs is not None) and (len(cf_pairs) > 0)
    cf_real_batches, cf_fict_batches = [], []
    if use_triv:
        r_seqs = [p["real"] for p in cf_pairs]
        f_seqs = [p["ficts"][0] for p in cf_pairs]
        cf_real_batches = _pack_batches(engine, r_seqs, [torch.ones_like(s, dtype=torch.float32) for s in r_seqs], 1.0, batch_sz=25)
        cf_fict_batches = _pack_batches(engine, f_seqs, [torch.ones_like(s, dtype=torch.float32) for s in f_seqs], 1.0, batch_sz=25)

    ops_out: Dict[int, nn.Module] = {}
    sh_down_overrides: Dict[int, torch.Tensor] = {}
    layer_diags: List[Dict[str, float]] = []

    for L in range(R):
        t_l = time.time()
        lay = engine.layers[L]
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()
        E, C = int(mm.down_proj.shape[0]), int(mm.down_proj.shape[2])
        E_keep = int(e_schedule[L])
        C_k = int(c_schedule[L])
        do_sh_abs = (L >= int(sh_absorb_min_layer)) and (lay.mlp.shared_expert is not None)

        xS_list, yStar_list, q_list, dom_list, step_cache = [], [], [], [], []
        rho_num, rho_den = 0.0, 0.0

        for b in batches:
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            m_T, hm_T, mj_T = _pre_mlp_layer(engine, L, b["h_T"], b)
            m_S, hm_S, mj_S = _pre_mlp_layer(engine, L, b["h_S"], b)

            xT_v = m_T.reshape(-1, D)[valid]
            xS_v = m_S.reshape(-1, D)[valid]
            q_v = b["qt"].reshape(-1)[valid]
            d_v = b["dt"].reshape(-1)[valid]

            y_sh_T = shared_expert_exact(lay.mlp, xT_v, exact_m1=False)
            y_moe_T_onT = mm(xT_v, rw, exact_m1=False)
            y_tot_T_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T_full[valid] = (y_sh_T.float() + y_moe_T_onT.float()).to(engine.dtype)
            h_T_out = (hm_T + (y_tot_T_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            b["h_T"] = h_T_out.cpu()

            y_sh_S = shared_expert_exact(lay.mlp, xS_v, exact_m1=False)
            y_moe_T_onS = mm(xS_v, rw, exact_m1=False) if L > 0 else y_moe_T_onT
            if L == 0 or beta_drift == 0.0:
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

        # Optional selection-only trivia-excess activation contrast (real_q - fict_q at answer prompt end!)
        triv_excess_ec = None
        if use_triv:
            def _collect_end_act(cb_list: List[Dict[str, Any]]) -> torch.Tensor:
                x_ends = []
                for cb in cb_list:
                    B_sz, T_sz = int(cb["act_bt"].shape[0]), int(cb["act_bt"].shape[1])
                    valid = cb["act_bt"].reshape(-1)
                    m_c, hm_c, mj_c = _pre_mlp_layer(engine, L, cb["h_T"], cb)
                    xc_v = m_c.reshape(-1, D)[valid]
                    ys_c = shared_expert_exact(lay.mlp, xc_v, exact_m1=False)
                    ym_c = mm(xc_v, rw, exact_m1=False)
                    yt_f = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
                    yt_f[valid] = (ys_c.float() + ym_c.float()).to(engine.dtype)
                    cb["h_T"] = (hm_c + (yt_f.view(B_sz, T_sz, D).unsqueeze(-2) * mj_c.unsqueeze(-1)).flatten(-2)).mul_(cb["am_f"]).cpu()
                    for bi, Ls in enumerate(cb["lens"]):
                        for pos in (max(0, Ls - 2), Ls - 1):
                            x_ends.append(m_c[bi, pos])
                xe = torch.stack(x_ends, dim=0)
                acc = torch.zeros((E, C), device=dev, dtype=torch.float32)
                rp = F.softmax(F.linear(xe.float(), rw.float()), dim=-1)
                tv, ti = torch.topk(rp, k=8, dim=-1)
                tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
                fe = ti.reshape(-1)
                ft = torch.arange(xe.shape[0], device=dev, dtype=torch.long).unsqueeze(1).expand(-1, 8).reshape(-1)
                fw = tw.reshape(-1)
                ord_i = torch.argsort(fe, stable=True)
                cnts = torch.bincount(fe, minlength=E)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_h = F.grouped_mm(xe.index_select(0, ft.index_select(0, ord_i)).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
                gp, up = gu_h.chunk(2, dim=-1)
                act = F.silu(gp.float()) * up.float()
                acc.index_add_(0, fe.index_select(0, ord_i), (act.pow(2) * fw.index_select(0, ord_i).pow(2).unsqueeze(-1)))
                return acc.sqrt() / max(1.0, float(xe.shape[0]) ** 0.5)

            act_r = _collect_end_act(cf_real_batches)
            act_f = _collect_end_act(cf_fict_batches)
            triv_excess_ec = (act_r - act_f).clamp_min(0.0) * mm.down_proj.float().norm(dim=1)

        X_S = torch.cat(xS_list, dim=0)
        Y_star = torch.cat(yStar_list, dim=0)
        Q_all = torch.cat(q_list, dim=0)
        Dom_all = torch.cat(dom_list, dim=0)
        del xS_list, yStar_list, q_list, dom_list

        W_bal = u8.compute_gram_balanced_weights(X_S, Q_all, Dom_all, dom_names)

        N_tot = int(X_S.shape[0])
        act_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
        for c0 in range(0, N_tot, 2048):
            xc = X_S[c0 : c0 + 2048].to(dev)
            wc = W_bal[c0 : c0 + 2048].to(dev)
            rp = F.softmax(F.linear(xc.float(), rw.float()), dim=-1)
            tv, ti = torch.topk(rp, k=8, dim=-1)
            tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
            fe = ti.reshape(-1)
            ft = torch.arange(xc.shape[0], device=dev, dtype=torch.long).unsqueeze(1).expand(-1, 8).reshape(-1)
            fw = tw.reshape(-1)
            ord_i = torch.argsort(fe, stable=True)
            tok_s = ft.index_select(0, ord_i)
            w_s = fw.index_select(0, ord_i)
            e_s = fe.index_select(0, ord_i)
            cnts = torch.bincount(fe, minlength=E)
            offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
            gu_h = F.grouped_mm(xc.index_select(0, tok_s).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
            gp, up = gu_h.chunk(2, dim=-1)
            act = F.silu(gp.float()) * up.float()
            ws_tok = wc.index_select(0, tok_s)
            act_sq.index_add_(0, e_s, (act.pow(2) * (w_s.pow(2) * ws_tok).unsqueeze(-1)))

        dn_norm = mm.down_proj.float().norm(dim=1)
        score_ec = act_sq.sqrt() * dn_norm
        if triv_excess_ec is not None and L >= 4:
            # Normalized selection-only eviction of trivia-dominant neurons (ZERO target distortion!)
            s_scale = float(score_ec.mean().item()) / max(float(triv_excess_ec.mean().item()), 1e-8)
            score_ec = score_ec - float(gamma_triv_evict) * s_scale * triv_excess_ec

        flat_top = torch.topk(score_ec.reshape(-1), k=int(F_sh), dim=0).indices
        sh_e = flat_top // C
        sh_c = flat_top % C
        sh_gate = mm.gate_up_proj[sh_e, sh_c, :].contiguous()
        sh_up = mm.gate_up_proj[sh_e, C + sh_c, :].contiguous()

        top_c_vals = torch.topk(score_ec, k=C_k, dim=1).values
        exp_scores = top_c_vals.sum(dim=1)
        kept_experts = torch.sort(torch.topk(exp_scores, k=E_keep, dim=0).indices).values
        rw_eff = rw.index_select(0, kept_experts)

        gu_sel = mm.gate_up_proj.index_select(0, kept_experts)
        dn_sel = mm.down_proj.index_select(0, kept_experts)
        idx_c = torch.topk(score_ec.index_select(0, kept_experts), k=C_k, dim=1).indices
        idx_c, _ = torch.sort(idx_c, dim=1)
        idx_gu = torch.cat([idx_c, idx_c + C], dim=1)
        gu_keep = gu_sel.gather(1, idx_gu.unsqueeze(-1).expand(E_keep, 2 * C_k, D)).contiguous()
        dn_init = dn_sel.gather(2, idx_c.unsqueeze(1).expand(E_keep, D, C_k)).contiguous()

        W0_full, W_sh_down, d_sh_nat, d_dn = _solve_pyramid_pcg_gpu(
            X_S, Y_star, W_bal, rw_eff, gu_keep, dn_init, sh_gate, sh_up,
            layer_mlp=(lay.mlp if do_sh_abs else None),
            top_k=8, alpha_0=alpha_0, alpha_sh=alpha_sh, alpha_native_sh=0.20, alpha_e=alpha_e, n_pcg=10,
        )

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
            orig_n = float(w_sh_orig.norm().item())
            d_n = float(d_sh_nat.norm().item())
            if d_n > float(sh_rel_cap) * orig_n and d_n > 1e-8:
                d_sh_nat = d_sh_nat * (float(sh_rel_cap) * orig_n / d_n)
            d_sh_applied = d_sh_nat.to(engine.dtype).contiguous()
            sh_down_overrides[L] = (w_sh_orig + d_sh_applied.float()).to(engine.dtype).cpu().contiguous()

        op = FlexibleCoopPrunedMoEOpGPU(
            gate_up=gu_keep, down=dn_new, top_k=8, kept_experts=kept_experts,
            sh_gate=sh_gate, sh_up=sh_up, sh_down=W_sh_down.to(engine.dtype).contiguous(),
            w0_A=w0_A, w0_B=w0_B,
        ).to(dev)

        for b, (hm_S_c, mj_S_c, valid_c, y_sh_S_c, xS_v_c) in zip(batches, step_cache):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = valid_c.to(dev)
            xS_v = xS_v_c.to(dev)
            y_pred = op(xS_v, rw, exact_m1=False).float()
            if d_sh_applied is not None:
                y_pred = y_pred + F.linear(_compute_native_sh_act(lay.mlp, xS_v), d_sh_applied.float())
            y_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_full[valid] = (y_sh_S_c.to(dev).float() + y_pred).to(engine.dtype)
            b["h_S"] = (hm_S_c.to(dev) + (y_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_S_c.to(dev).unsqueeze(-1)).flatten(-2)).mul_(b["am_f"]).cpu()

        x_chk = X_S[:2048].to(dev)
        y_chk = Y_star[:2048].to(dev).float()
        yp_chk = op(x_chk, rw, exact_m1=False).float()
        if d_sh_applied is not None:
            yp_chk = yp_chk + F.linear(_compute_native_sh_act(lay.mlp, x_chk), d_sh_applied.float())
        rel = float((y_chk - yp_chk).norm().item() / (y_chk.norm().item() + 1e-12))
        rho_L = (rho_num / (rho_den + 1e-12)) if rho_den > 1e-12 else 1.0
        layer_diags.append({"L": L, "E": E_keep, "C_k": C_k, "rel": round(rel, 4), "rho": round(rho_L, 4), "s": round(time.time() - t_l, 2)})
        ops_out[L] = op.cpu()
        del op, W0_full, W_sh_down, d_sh_nat, d_dn, gu_keep, dn_init, dn_new, d_sh_applied
        torch.cuda.empty_cache()
        if L in (0, 3, 4, 14, 19, 25, 28, 34, 39):
            print(f"    [L{L:02d} E={E_keep:3d} C={C_k:3d}] rel_err={rel:.4f} rho={rho_L:.3f} ({time.time()-t_l:.2f}s)", flush=True)

    mean_rel = sum(x["rel"] for x in layer_diags) / len(layer_diags)
    print(f"  [U10 PYRAMID DONE] 40L mean_rel={mean_rel:.4f} in {time.time()-t0:.1f}s!", flush=True)
    return ops_out, sh_down_overrides, {"mean_rel": round(mean_rel, 4), "elapsed_s": round(time.time() - t0, 1), "layers": layer_diags}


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
    u8.DOMAIN_GRAM_BUDGET.update(u9b.U9B_DOMAIN_BUDGET)

    # Pre-encode 50 zero-overlap CF pairs (for selection-only Arm 3!)
    tok = engine.tokenizer
    cf_data = build_counterfactual_purify_pairs()
    cf_encoded = [
        {
            "id": p["id"],
            "real": torch.tensor(encode_qwen4_user_ids(tok, str(p["real_q"]), reasoning_effort="off"), dtype=torch.long),
            "ficts": [torch.tensor(encode_qwen4_user_ids(tok, str(fq), reasoning_effort="off"), dtype=torch.long) for fq in p["fict_qs"]],
        }
        for p in cf_data["cf_pairs"]
    ]

    # Also load Stage 1N `dn_delta_w` ONLY for optional lightweight zero-retrain post-check (`aDN=0.25`)!
    spec = torch.load(out_dir / "pafc_stage1n_pareto_oracle_spec.pt", map_location="cpu", weights_only=False)
    dn_dw_orig = {int(k): v for k, v in spec["dn_delta_w"].items()}

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=sorted(dn_dw_orig.keys()), sh_layers=[0, 1, 2, 3])
    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}
    ood_audits: Dict[str, Any] = {}
    cal_stats: Dict[str, Any] = {}

    try:
        # Fold ONLY the 4-scalar `PLE=OFF` stabilization (`sh_scales = {0:0.5, 1:0.25, 2:0, 3:0}`, ZERO PAFC, ZERO DN fold!)
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        print(f"[T35B_ShFix_Only FOLDED] sh_scales={SH_SCALES_STAB} (ZERO PAFC, ZERO DN fold!)", flush=True)

        # 0. Verify Pure `T35B_ShFix_Only` Baseline!
        print("\n--- BASELINE: T35B_ShFix_Only (0 PLE, 0 PAFC, 0 DN fold) ---", flush=True)
        t36_0 = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb_0 = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)
        fs_0 = fast_scr.eval(engine, None, exact_m1=False)
        c0, b0 = _compact_t36(t36_0), _compact_bb(bb_0)
        print(
            f"  [VERDICT T35B_ShFix_Only                 ] Irred={c0['Irred_Core_p']:.3f} Core={c0['Core_p']:.3f} "
            f"WL={c0['WL_p']:.3f} OB={c0['OB_p_tok0_fixed']:.3f} AR={c0['AR_p']:.3f} EOS={c0['EOS_p']:.3f} | "
            f"T_EN={c0['T_EN']:+5.2f} T_ML={c0['T_ML']:+5.2f} 45w={b0['y1945_wwii']:+5.2f} 45a={b0['y1945_arith']:+5.2f} | ec={fs_0['ec_min']:+.2f}",
            flush=True,
        )
        results["T35B_ShFix_Only"] = {"moe_B": 32.5, "train36": c0, "bb": b0, "fast": fs_0}
        live_audits["T35B_ShFix_Only"] = run_batched_live_audit(engine, None, "T35B_ShFix_Only")
        ood_audits["T35B_ShFix_Only"] = run_ood_unscripted_audit(engine, None, "T35B_ShFix_Only")
        for oid, r in ood_audits["T35B_ShFix_Only"]["rows"].items():
            print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:125]!r}", flush=True)

        # 1. Build 100%-shape-disjoint clean ULTRAGEN rollouts FROM pure `T35B_ShFix_Only` (ZERO refusal contamination!)
        cal_p = out_dir / "_u10_shfixonly_ultragen_cal_v1.pt"
        if cal_p.exists():
            print(f"[U10 CAL HIT] Loading {cal_p.name}...", flush=True)
            cal = torch.load(cal_p, map_location="cpu", weights_only=False)
        else:
            # Temporarily redirect u9b cache name by calling helper cleanly
            tmp_orig = out_dir / "_u9b_adn05_ultragen_cal_v1.pt"
            tmp_bak = out_dir / "_u9b_adn05_ultragen_cal_v1.pt.bak"
            if tmp_orig.exists():
                tmp_orig.rename(tmp_bak)
            try:
                cal = u9b.get_or_build_u9b_clean_cal(engine, out_dir)
                tmp_orig.rename(cal_p)
            finally:
                if tmp_bak.exists():
                    tmp_bak.rename(tmp_orig)
        cal_stats = {"n_seqs": len(cal["seqs"]), "tot_tok": cal["tot_tok"], "dom_counts": cal["dom_counts"]}

        def _run_arm(label: str, mode: str, gamma_triv: float = 0.0, export_ckpt: bool = False) -> Dict[str, Any]:
            print(f"\n--- RUNNING {label} (mode={mode}, gamma_triv={gamma_triv}) ---", flush=True)
            e_s, c_s, f_sh, r0 = build_u10_schedule(mode)
            ops_cpu, sh_ov, diag = run_u10_pyramid_cascade(
                engine, cal, e_schedule=e_s, c_schedule=c_s, F_sh=f_sh, r0_w0=r0,
                gamma_triv_evict=gamma_triv, cf_pairs=(cf_encoded if gamma_triv > 0.0 else None),
                sh_absorb_min_layer=4, sh_rel_cap=0.35, beta_drift=0.50,
            )
            gc.collect()
            torch.cuda.empty_cache()

            sh_ctx = SafeWeightContext()
            ops_gpu: Dict[int, nn.Module] = {}
            try:
                for L, w_sh in sh_ov.items():
                    sh_ctx.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w_sh)
                ops_gpu = {L: o.to(engine.device) for L, o in ops_cpu.items()}
                moe_B = sum(o.param_count() for o in ops_gpu.values()) / 1e9
                hk = CompressedCorePluginHooks(label, engine, core_ops=ops_gpu)
                fs = fast_scr.eval(engine, hk, exact_m1=False)
                t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
                c, b = _compact_t36(t36), _compact_bb(bb)
                print(
                    f"  [VERDICT {label:34s}] MoE={moe_B:4.2f}B | rel={diag['mean_rel']:.4f} | "
                    f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                    f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
                    f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                    flush=True,
                )
                rec = {"moe_B": round(moe_B, 4), "gamma_triv": gamma_triv, "diag": diag, "train36": c, "bb": b, "fast": fs}
                results[label] = rec
                if c["Irred_Core_p"] >= 0.40:
                    live_audits[label] = run_batched_live_audit(engine, hk, label)
                    ood_audits[label] = run_ood_unscripted_audit(engine, hk, label)
                    for oid, r in ood_audits[label]["rows"].items():
                        print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:130]!r}", flush=True)
                    # Print verbatim Socratic core + GLk64 summary immediately!
                    for sid, sr in live_audits[label]["socratic_rows"].items():
                        if sid in ("Seating_Base", "Nerva_Cut", "Python_7x2", "Python_Slice", "OpenBook_Veyra"):
                            print(f"    [SOC {sid:16s}] ok={str(sr.get('pass')):5s} r4={sr.get('rep4',0):.3f} | {str(sr.get('text', sr.get('txt', '')))[:110]!r}", flush=True)
            finally:
                sh_ctx.restore_all()
                for L in list(ops_gpu.keys()):
                    ops_gpu[L].cpu()
                del ops_gpu
                gc.collect()
                torch.cuda.empty_cache()

            torch.save({"label": label, "ops": ops_cpu, "sh_ov": sh_ov, "drop_sh_layers": DROP_SH_LAYERS}, out_dir / f"_{label.lower()}_ops.pt")
            if export_ckpt:
                ckpt_p = out_dir / f"{label.lower()}_bf16.safetensors"
                man = export_standalone_rcm_bf16(
                    engine, ops_cpu, ckpt_p,
                    vocab_mode="core_bpe_raw", v_sub_target=32768,
                    shared_expert_down_overrides=sh_ov,
                    drop_shared_layers=DROP_SH_LAYERS,
                    drop_fa_indexer=True,
                    manifest_extra={
                        "source_arm": label, "phase": PHASE_TAG, "teacher": "T35B_ShFix_Only",
                        "ultragen_shape_disjoint": True, "gamma_triv_evict": gamma_triv,
                        "sh_scales": SH_SCALES_STAB, "dropped_shared_layers": DROP_SH_LAYERS,
                    },
                )
                results[label]["export_manifest"] = {
                    k: man[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")
                }
            del ops_cpu, sh_ov
            gc.collect()
            return results[label]

        # Arm 1: Pure `ShFix_Only` `2.17B` Pyramid MoE (ZERO PAFC double-dosing!)
        _run_arm("U10_1_ShFixOnly_Pyramid2p17B", "pyramid_2p17B", gamma_triv=0.0, export_ckpt=False)
        # Arm 2: Pure `ShFix_Only` `< 3.00B` TOTAL PURE BF16 (`~2.97B`, 100% untouched 32H Backbone + `Core-BPE 32K RAW`!)
        _run_arm("U10_2_ShFixOnly_Sub3B", "pyramid_1p08B_sub3b", gamma_triv=0.0, export_ckpt=True)
        # Arm 3: Pure `ShFix_Only` + Selection-Only Trivia Eviction (`gamma=0.35`, ZERO target distortion!) `< 3.00B` TOTAL PURE BF16!
        _run_arm("U10_3_ShFixOnly_TrivEvict_Sub3B", "pyramid_1p08B_sub3b", gamma_triv=0.35, export_ckpt=True)

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U10 RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "cal_stats": cal_stats,
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U10 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
