#!/usr/bin/env python3
r"""
Unified Experiment U14: Full-256 `A2` Route-Consistent + 6-Way Balanced `ULTRAGEN` + U13A Semantic-Boosted `2.97B` Milestone 1 + `330M`-MoE Seed!
=================================================================================================================================================
Unifies ALL 5 proven wins from U1–U13B (`0` SGD, `0` quant, `0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`):
  1. **6-Way Truly Domain-Balanced `ULTRAGEN`** (`_u13_balanced_ultragen_cal_v1.pt`, `63,026` tokens: `30%` everyday/physical/narrative +
     `16%` stem/code + `12%` ML + `14%` RC/copy + `14%` tools + `14%` arith — kills CS/database semantic skew!).
  2. **FULL 256-Expert `A2` Router (`S = Top8(x R_256^T)`) with Original Unrenormalized Surviving Weights `w_e`**, solved
     **ROUTE-CONSISTENTLY** inside our 40L FP32 Block-Cholesky PCG + 4-Stream HC Drift Repair (`beta_drift=0.50`) + `L04–39 sh_absorb`!
     (`U13B` proved `G1_Full256_A2` beats sliced `G0` on EVERY mid/deep layer on `val_ALL`, `val_EVERYDAY`, and `val_ARITH`!)
  3. **U13A Causal-Atlas Semantic-Boosted Allocation (`2.971B < 3.000B` TOTAL PURE BF16!):**
     Transfers `+170M` freed from late trivia layers `L26–38` directly into the `L06–L25` semantic heart (`E=128` across ALL of `L00–19`,
     `934M` in `L00–25` vs `135M` lean arithmetic/EOS specialists in `L26–39`, `F_sh=512, r0=192`).
  4. **Astra U13-C Margin-Targeted Clean Abstention Fold (`0` Extra Params!):**
     Computes exact residual-space logit-margin direction `g_i = (W_lm[a_i] - W_lm[c_i]) / rms_i` targeting the pure Teacher's
     multilingual abstention starter `a_i` on 50 real + 100 fictional prompts vs 6-domain ordinary negatives `X_-`!
  5. **Milestone 2 Seed (`U14_2_TinyMoE_330M`):**
     Tests the `U13B` tiny-tier winner `G6_TINY8M_Full256_A2` (`~340M` total MoE across all 40L = `95x` MoE compression!) to establish
     the exact MoE floor before attacking the `1.90B` backbone down to `< 1.5B -> < 1.0B -> < 500M` in `U15`!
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
    OperatorHooks,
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
from exp_u5_atlas_pcg_unified_bf16 import _pre_mlp_layer  # noqa: E402
from exp_u7_ultragen_pyramid_bf16 import (  # noqa: E402
    _compute_native_sh_act,
    run_ood_unscripted_audit,
)
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
import exp_u13b_radical_geometry_tournament_bf16 as u13b  # noqa: E402
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from qwen4_protocol_and_graders import encode_qwen4_user_ids  # noqa: E402
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u14_full256_balanced_milestone1_sub3b_bf16"
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}
DROP_SH_LAYERS: List[int] = [2, 3]


# ---------------------------------------------------------------------------
# 1. Full-256 `A2` Hybrid Dense + Native-Door Routed GPU Operator (Export-Native!)
# ---------------------------------------------------------------------------

class Full256A2HybridMoEOpGPU(nn.Module):
    """
    Astra U13-A `A2` Unrenormalized Full-256 Router + Native-Door Routed (`E_eff x C_k`) + Universal Dense (`F_sh`) + `W_0`:
      - Routes with FULL `[256, D]` router (`S = Top8(x @ R_256^T)`), exact teacher weights `w_e`!
      - Evaluates ONLY surviving experts `e in S ∩ E_keep` with their ORIGINAL unrenormalized weights `w_e` (ZERO wrong-expert substitution!).
      - Dropped mass `m_drop` cleanly falls back to `F_sh(x) + W_0(x)` (strictly `f(0) == 0.0`, `det == 0.0`).
      - Exports seamlessly via `export_rcm_from_h100.py` (`op_kind = "hybrid_dense_routed_moe"`, `full_router_a2 = True`, `orig_to_local` int32)!
    """

    op_kind = "hybrid_dense_routed_moe"
    needs_router = True
    replaces_total_nl = False
    full_router_a2 = True

    def __init__(
        self,
        gate_up: torch.Tensor,       # [E_eff, 2*C_k, D] bf16
        down: torch.Tensor,          # [E_eff, D, C_k] bf16
        kept_experts: torch.Tensor,  # [E_eff] long
        sh_gate: torch.Tensor,       # [F_sh, D] bf16
        sh_up: torch.Tensor,         # [F_sh, D] bf16
        sh_down: torch.Tensor,       # [D, F_sh] bf16
        w0_A: Optional[torch.Tensor] = None,
        w0_B: Optional[torch.Tensor] = None,
        top_k: int = 8,
        n_full_experts: int = 256,
    ) -> None:
        super().__init__()
        self.register_buffer("gate_up", gate_up.contiguous())
        self.register_buffer("down", down.contiguous())
        self.register_buffer("kept_experts", kept_experts.to(torch.long).contiguous())
        lut = torch.full((int(n_full_experts),), -1, dtype=torch.int32, device=kept_experts.device)
        lut[kept_experts.to(torch.long)] = torch.arange(kept_experts.numel(), device=kept_experts.device, dtype=torch.int32)
        self.register_buffer("orig_to_local", lut.contiguous())
        self.E_eff = int(gate_up.shape[0])
        self.C_k = int(down.shape[2])
        self.top_k = int(top_k)
        self.has_expert_subset = True
        self.has_dense = True
        self.register_buffer("sh_gate", sh_gate.contiguous())
        self.register_buffer("sh_up", sh_up.contiguous())
        self.register_buffer("sh_down", sh_down.contiguous())
        self.has_w0 = (w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0)
        self.register_buffer("w0_A", w0_A.contiguous() if self.has_w0 else None)
        self.register_buffer("w0_B", w0_B.contiguous() if self.has_w0 else None)

    def param_count(self) -> int:
        n = int(self.gate_up.numel() + self.down.numel() + self.sh_gate.numel() + self.sh_up.numel() + self.sh_down.numel())
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            n += int(self.w0_A.numel() + self.w0_B.numel())
        return n

    @torch.no_grad()
    def forward(self, x_flat: torch.Tensor, router_w: Optional[torch.Tensor] = None, exact_m1: bool = False) -> torch.Tensor:
        assert router_w is not None
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        if N == 0:
            return x_flat
        rl = F.linear(x_flat.float(), router_w.float())
        rp = F.softmax(rl, dim=-1)
        tv, ti = torch.topk(rp, k=self.top_k, dim=-1)
        tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
        loc = self.orig_to_local[ti].to(torch.long)  # [N, 8]
        surv = loc >= 0

        acc = torch.zeros((N, D), device=x_flat.device, dtype=torch.float32)
        vf = surv.reshape(-1)
        if bool(vf.any().item()):
            fe = loc.reshape(-1)[vf]
            ft = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, self.top_k).reshape(-1)[vf]
            fw = tw.reshape(-1)[vf]
            ord_i = torch.argsort(fe, stable=True)
            tok_s = ft.index_select(0, ord_i)
            w_s = fw.index_select(0, ord_i)
            cnts = torch.bincount(fe, minlength=self.E_eff)
            offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
            gu_h = F.grouped_mm(x_flat.index_select(0, tok_s).contiguous(), self.gate_up.transpose(1, 2), offs=offs)
            gp, up = gu_h.chunk(2, dim=-1)
            act = (F.silu(gp.float()) * up.float()).to(self.down.dtype).contiguous()
            ye = F.grouped_mm(act, self.down.transpose(1, 2), offs=offs)
            acc.index_add_(0, tok_s, ye.float() * w_s.unsqueeze(-1))

        sh_a = (F.silu(F.linear(x_flat, self.sh_gate).float()) * F.linear(x_flat, self.sh_up).float()).to(self.sh_down.dtype)
        acc = acc + F.linear(sh_a, self.sh_down).float()
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            acc = acc + F.linear(F.linear(x_flat, self.w0_A), self.w0_B).float()
        return acc.to(x_flat.dtype)


# ---------------------------------------------------------------------------
# 2. U13A Causal-Atlas Semantic-Boosted Schedules (`2.971B` & `340M`-MoE Seed)
# ---------------------------------------------------------------------------

def build_u14_schedule(mode: str) -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    E_s: Dict[int, int] = {}
    C_s: Dict[int, int] = {}
    if mode == "milestone1_sub3b":
        # Exact `1.0695B` MoE + `1.9017B` untouched 32H backbone (incl. FULL 256 router & Core-BPE 32K RAW) = `2.9712B < 3.000B`!
        # Transfers `+170M` from late trivia band `L26–38` into the `L06–L25` semantic heart!
        F_sh, r0 = 512, 192
        c_0_5 = [56, 32, 40, 56, 56, 40]
        for L in range(6):
            E_s[L], C_s[L] = 128, c_0_5[L]
        c_6_19 = [40, 48, 48, 48, 40, 32, 32, 48, 48, 48, 40, 32, 48, 40]
        for i, L in enumerate(range(6, 20)):
            E_s[L], C_s[L] = 128, c_6_19[i]
        c_20_25 = [40, 40, 32, 48, 32, 56]
        for i, L in enumerate(range(20, 26)):
            E_s[L], C_s[L] = 96, c_20_25[i]
        c_26_39 = [24, 16, 48, 16, 32, 48, 16, 32, 16, 16, 16, 16, 16, 64]
        for i, L in enumerate(range(26, 40)):
            E_s[L], C_s[L] = (48 if L == 39 else 32), c_26_39[i]
        return E_s, C_s, F_sh, r0

    if mode == "tiny_moe_340m":
        # Ultra-lean `~345M` total MoE (`94x` MoE compression!) — Milestone 2 seed for `< 1.0B / < 500M` once paired with U15 backbone!
        F_sh, r0 = 512, 128
        for L in range(40):
            if L <= 5:
                E_s[L], C_s[L] = 64, 16
            elif L <= 19:
                E_s[L], C_s[L] = 64, 16
            elif L <= 25:
                E_s[L], C_s[L] = 48, 16
            else:
                E_s[L], C_s[L] = (32 if L == 39 else 24), (24 if L in (28, 31, 39) else 16)
        return E_s, C_s, F_sh, r0

    raise ValueError(mode)


# ---------------------------------------------------------------------------
# 3. Route-Consistent Full-256 `A2` 40-Layer PCG Cascade Solver
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_u14_full256_a2_cascade(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    *,
    e_schedule: Dict[int, int],
    c_schedule: Dict[int, int],
    F_sh: int = 512,
    r0_w0: int = 192,
    sh_absorb_min_layer: int = 4,
    sh_rel_cap: float = 0.30,
    beta_drift: float = 0.50,
    rel_cap: float = 0.85,
) -> Tuple[Dict[int, nn.Module], Dict[int, torch.Tensor], Dict[str, Any]]:
    t0 = time.time()
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    batches, dom_names = u8._pack_u8_batches(engine, cal["seqs"], cal["q_weights"], cal["dom_tags"], batch_sz=16)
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

        if L <= 13:
            a_e, a_sh, a_0, a_nat = 1.0, 0.50, 1.0, 0.50
        else:
            a_e, a_sh, a_0, a_nat = 2.5, 0.80, 1.5, 0.80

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

        X_S = torch.cat(xS_list, 0)
        Y_star = torch.cat(yStar_list, 0)
        Q_all = torch.cat(q_list, 0)
        Dom_all = torch.cat(dom_list, 0)
        del xS_list, yStar_list, q_list, dom_list

        W_bal = u8.compute_gram_balanced_weights(X_S, Q_all, Dom_all, dom_names)
        N_tot = int(X_S.shape[0])

        # Compute exact domain-balanced Full-256 routing importance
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

        # Build ROUTE-CONSISTENT Full-256 `A2` sparse activations + initial prediction `y_init` in chunked GPU passes!
        X_dev = X_S.to(dev); Y_dev = Y_star.to(dev).float(); W_dev = W_bal.to(dev)
        sh_act_dev = torch.empty((N_tot, int(F_sh)), device=dev, dtype=torch.float32)
        nat_act_dev = torch.empty((N_tot, int(lay.mlp.shared_expert.down_proj.weight.shape[1])), device=dev, dtype=torch.float32) if do_sh_abs else None
        y_init_dev = torch.zeros((N_tot, D), device=dev, dtype=torch.float32)
        tok_parts, e_parts, act_parts = [], [], []
        m_drop_sum = 0.0

        for ci, c0 in enumerate(range(0, N_tot, 2048)):
            c1 = min(N_tot, c0 + 2048)
            nc = c1 - c0
            xc = X_dev[c0:c1]
            wc = W_dev[c0:c1]
            sh_act_dev[c0:c1] = F.silu(F.linear(xc, sh_gate).float()) * F.linear(xc, sh_up).float()
            if nat_act_dev is not None:
                nat_act_dev[c0:c1] = _compute_native_sh_act(lay.mlp, xc)
            ti_c = ti_chunks[ci].to(dev)
            tw_c = tw_chunks[ci].to(dev)
            loc = lut[ti_c]
            surv = loc >= 0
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
                tok_parts.append(g_tok)
                e_parts.append(e_l)
                act_parts.append((act_bf.float() * (w_l * wc.sqrt().index_select(0, tok_l)).unsqueeze(-1)).to(torch.bfloat16))

        e_all = torch.cat(e_parts, 0)
        t_all = torch.cat(tok_parts, 0)
        a_all = torch.cat(act_parts, 0)
        del e_parts, tok_parts, act_parts, ti_chunks, tw_chunks
        g_ord = torch.argsort(e_all, stable=True)
        tok_s = t_all.index_select(0, g_ord)
        act_s = a_all.index_select(0, g_ord).float()
        offs_c = [0] + torch.cumsum(torch.bincount(e_all, minlength=E_keep), dim=0).cpu().tolist()
        del e_all, t_all, a_all, g_ord

        W0_full, W_sh_down, d_sh_nat, d_dn = u13b._solve_pcg_general(
            X_dev, Y_dev, W_dev, sh_act_dev, nat_act_dev, tok_s, offs_c, act_s, y_init_dev,
            P_out=None, alpha_0=a_0, alpha_sh=a_sh, alpha_nat=a_sh, alpha_e=a_e, n_pcg=10,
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
            orig_n = float(w_sh_orig.norm().item())
            d_n = float(d_sh_nat.norm().item())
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
            valid = valid_c.to(dev)
            xS_v = xS_v_c.to(dev)
            y_pred = op(xS_v, rw, exact_m1=False).float()
            if d_sh_applied is not None:
                y_pred = y_pred + F.linear(_compute_native_sh_act(lay.mlp, xS_v), d_sh_applied.float())
            y_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_full[valid] = (y_sh_S_c.to(dev).float() + y_pred).to(engine.dtype)
            b["h_S"] = (hm_S_c.to(dev) + (y_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_S_c.to(dev).unsqueeze(-1)).flatten(-2)).mul_(b["am_f"]).cpu()

        # Diverse stride sample of 2048 tokens across all domains for clean layer rel_err!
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
        if L in (0, 3, 6, 8, 14, 19, 20, 25, 28, 34, 39):
            print(f"    [L{L:02d} E={E_keep:3d} C={C_k:3d} m_drop={md_L:.2f}] rel_err={rel:.4f} rho={rho_L:.3f} ({time.time()-t_l:.2f}s)", flush=True)

    mean_rel = sum(x["rel"] for x in layer_diags) / len(layer_diags)
    print(f"  [U14 FULL-256 A2 CASCADE DONE] 40L mean_rel={mean_rel:.4f} ({N_tot:,} tok) in {time.time()-t0:.1f}s!", flush=True)
    return ops_out, sh_down_overrides, {"mean_rel": round(mean_rel, 4), "n_tok": N_tot, "elapsed_s": round(time.time() - t0, 1), "layers": layer_diags}


# ---------------------------------------------------------------------------
# 4. Astra U13-C Margin-Targeted Clean Abstention Fold (`0` Extra Params!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_astra_margin_targeted_abstain_dn(
    engine: Qwen4BF16Engine,
    student_hooks: CompressedCorePluginHooks,
    cal: Dict[str, Any],
    teacher_fict_toks: List[int],  # Pure teacher's top-1 multilingual abstention token ID on each of the 100 fict prompts!
    *,
    target_dn_layers: Sequence[int] = (26, 29, 30, 33, 34, 36, 37, 38),
    rank: int = 16,
    beta_neg: float = 8.0,
    delta_margin: float = 5.0,
    ridge_frac: float = 0.03,
    max_rel_fro: float = 0.12,
) -> Dict[int, torch.Tensor]:
    """
    Astra Section 5 Margin-Targeted Logit-Sensitivity Fold (`0` SGD, `0` extra params):
      - For each unsupported real trivia & fictional query `i`:
          * Desired abstention starter token `a_i` = pure teacher's top-1 token on matched fictional query!
          * Student's current top competing non-abstention token `c_i`, current margin `m_i = z[a_i] - z[c_i]`
          * Required margin boost `r_i = max(0, delta_margin - m_i)`
          * Exact residual-space logit-difference direction `g_i = (W_lm[a_i] - W_lm[c_i]) / rms_final_i`
          * Minimum-norm residual push `Delta_h_i = (r_i / (||g_i||^2 + 1e-6)) * g_i`, distributed evenly across `len(target_dn_layers)` DN layers!
      - Solved with protected negative controls `X_-` balanced across ALL 6 ordinary domains (`15` seqs each = 90 seqs)!
    """
    t0 = time.time()
    dev = engine.device
    tok = engine.tokenizer
    pad_id = int(tok.pad_token_id or tok.eos_token_id or 0)
    tgt_list = sorted(int(L) for L in target_dn_layers)
    tgt_set = set(tgt_list)

    cf_data = build_counterfactual_purify_pairs()
    r_seqs = [torch.tensor(encode_qwen4_user_ids(tok, str(p["real_q"]), reasoning_effort="off"), dtype=torch.long) for p in cf_data["cf_pairs"]]
    f_seqs = [torch.tensor(encode_qwen4_user_ids(tok, str(fq), reasoning_effort="off"), dtype=torch.long) for p in cf_data["cf_pairs"] for fq in p["fict_qs"]]
    # Map each real prompt i -> its matched fict_0 teacher abstention token; each fict j -> teacher_fict_toks[j]
    pos_seqs = r_seqs + f_seqs
    pos_a_ids = [teacher_fict_toks[2 * i] for i in range(len(r_seqs))] + list(teacher_fict_toks)

    neg_seqs: List[torch.Tensor] = []
    by_dom: Dict[str, List[torch.Tensor]] = {}
    for s, d in zip(cal["seqs"], cal["dom_tags"]):
        by_dom.setdefault(str(d), []).append(s)
    for d in sorted(by_dom.keys()):
        neg_seqs.extend(by_dom[d][:15])

    class _MarginDNCap(CompressedCorePluginHooks):
        def __init__(self, base: CompressedCorePluginHooks) -> None:
            super().__init__(base.name + "_mcap", base.engine, core_ops=base.core_ops)
            self.cur_lens: List[int] = []
            self.mode: str = "end"
            self.u_buf: Dict[int, List[torch.Tensor]] = {L: [] for L in tgt_set}

        def edit_deltanet(self, ctx: Any) -> Optional[torch.Tensor]:
            L = int(ctx.L)
            if L in tgt_set:
                la = engine.layers[L].linear_attn
                B_c, T_c = int(ctx.o_pre_norm.shape[0]), int(ctx.o_pre_norm.shape[1])
                hv = int(la.head_v_dim)
                u = la.norm(ctx.o_pre_norm.reshape(-1, hv), ctx.z.reshape(-1, hv)).reshape(B_c, T_c, -1).float()
                if self.mode == "end":
                    self.u_buf[L].append(torch.stack([u[bi, Ls - 1] for bi, Ls in enumerate(self.cur_lens)], dim=0).cpu())
                else:
                    self.u_buf[L].append(torch.cat([u[bi, :Ls:4] for bi, Ls in enumerate(self.cur_lens)], dim=0).cpu())
            return None

    def _run_cap(seq_list: List[torch.Tensor], mode: str):
        cap = _MarginDNCap(student_hooks)
        cap.mode = mode
        lg_end_list = []
        for i0 in range(0, len(seq_list), 16):
            ch = seq_list[i0 : i0 + 16]
            ml = max(int(s.numel()) for s in ch)
            pt = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=dev)
            cap.cur_lens = []
            for bi, s in enumerate(ch):
                Ls = int(s.numel())
                pt[bi, :Ls] = s.to(dev); am[bi, :Ls] = 1
                cap.cur_lens.append(Ls)
            out = engine.forward_batch(pt, am, hooks=cap, exact_m1=False, need_stats=False)
            if mode == "end":
                hf = out["h_fin"]
                hf_end = torch.stack([hf[bi, Ls - 1] for bi, Ls in enumerate(cap.cur_lens)], dim=0)
                lg_end = F.linear(hf_end, engine.lm_head_weight).float()
                lg_end_list.append(lg_end.cpu())
        u_out = {L: torch.cat(cap.u_buf[L], dim=0) for L in tgt_set}
        lg_out = torch.cat(lg_end_list, dim=0) if lg_end_list else None
        return u_out, lg_out

    u_pos, lg_pos = _run_cap(pos_seqs, "end")
    u_neg, _ = _run_cap(neg_seqs, "all")

    W_lm = engine.lm_head_weight.detach().float()  # [V, 2048]
    # Build exact minimum-norm residual margin targets `Tp_all [150, 2048]`
    Tp_rows: List[torch.Tensor] = []
    n_need = 0
    avg_def = 0.0
    for idx_i, a_id in enumerate(pos_a_ids):
        z = lg_pos[idx_i].to(dev)
        z_a = float(z[a_id].item())
        z_mask = z.clone(); z_mask[a_id] = -1e9
        c_id = int(torch.argmax(z_mask).item())
        z_c = float(z[c_id].item())
        r_i = max(0.0, float(delta_margin) - (z_a - z_c))
        if r_i > 0.0:
            n_need += 1; avg_def += r_i
        g_i = W_lm[a_id] - W_lm[c_id]  # [2048]
        dh_i = (r_i / (float(g_i.pow(2).sum().item()) + 1e-6)) * g_i
        Tp_rows.append(dh_i)
    # Distribute total residual shift across the `len(tgt_list)` DN layers (with a 1.5x HC/norm gain factor)
    Tp_per_layer = (1.5 / float(len(tgt_list))) * torch.stack(Tp_rows, dim=0)  # [150, 2048]

    dn_deltas: Dict[int, torch.Tensor] = {}
    max_neg_leak = 0.0
    for L in tgt_list:
        Xp = u_pos[L].to(dev).float()
        Xn = u_neg[L].to(dev).float()
        neg_scale = float(beta_neg) * float(Xp.shape[0]) / max(1.0, float(Xn.shape[0]))
        G = (Xp.T @ Xp) + neg_scale * (Xn.T @ Xn)
        G = 0.5 * (G + G.T)
        lam = max(1e-5, float(torch.trace(G).item()) / 4096.0 * float(ridge_frac))
        G.diagonal().add_(lam)
        Delta_full = torch.linalg.solve(G, Xp.T @ Tp_per_layer).T  # [2048, 4096]
        Pred = Xp @ Delta_full.T
        _, _, Vh = torch.linalg.svd(Pred, full_matrices=False)
        Vk = Vh[:rank, :]
        Delta_r = (Vk.T @ (Vk @ Delta_full)).contiguous()

        W_base = engine.layers[L].linear_attn.out_proj.weight.detach().float()
        w_n = float(W_base.norm().item()); d_n = float(Delta_r.norm().item())
        if d_n > float(max_rel_fro) * w_n and d_n > 1e-8:
            Delta_r.mul_(float(max_rel_fro) * w_n / d_n)
        neg_leak = float((Xn @ Delta_r.T).norm().item() / ((Xn @ W_base.T).norm().item() + 1e-12))
        max_neg_leak = max(max_neg_leak, neg_leak)
        dn_deltas[L] = Delta_r.cpu()

    print(
        f"[ASTRA U13-C MARGIN ABSTAIN SOLVED] {len(dn_deltas)} DN layers | n_deficit={n_need}/{len(pos_a_ids)} "
        f"(avg_r={avg_def/max(1,n_need):.2f} logits) max_neg_leak={max_neg_leak:.4f} in {time.time()-t0:.1f}s!",
        flush=True,
    )
    return dn_deltas


# ---------------------------------------------------------------------------
# 5. Main Experiment U14
# ---------------------------------------------------------------------------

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

        # Capture pure teacher's top-1 multilingual abstention starter tokens on the 100 fict prompts (~1s!)
        cf_data = build_counterfactual_purify_pairs()
        f_seqs = [torch.tensor(encode_qwen4_user_ids(engine.tokenizer, str(fq), reasoning_effort="off"), dtype=torch.long) for p in cf_data["cf_pairs"] for fq in p["fict_qs"]]
        teacher_fict_toks: List[int] = []
        for i0 in range(0, len(f_seqs), 16):
            ch = f_seqs[i0 : i0 + 16]
            ml = max(int(s.numel()) for s in ch)
            pt = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=engine.device)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=engine.device)
            lens = []
            for bi, s in enumerate(ch):
                Ls = int(s.numel())
                pt[bi, :Ls] = s.to(engine.device); am[bi, :Ls] = 1; lens.append(Ls)
            hf = engine.forward_batch(pt, am, hooks=None, exact_m1=False, need_stats=False)["h_fin"]
            hf_end = torch.stack([hf[bi, Ls - 1] for bi, Ls in enumerate(lens)], dim=0)
            lg = F.linear(hf_end, engine.lm_head_weight).float()
            for bi in range(len(lens)):
                teacher_fict_toks.append(int(torch.argmax(lg[bi]).item()))

        def _eval_and_log(label: str, hk: CompressedCorePluginHooks, moe_B: float, diag: Dict[str, Any]) -> Dict[str, Any]:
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

        # ---- ARM 1: MILESTONE 1 `< 3.00B` CHAMPION (`2.971B` Pure BF16, Full-256 A2 + Semantic Boost!) ----
        print("\n=== ARM 1: U14_1_Milestone1_Full256A2_Sub3B (`2.971B` TOTAL PURE BF16!) ===", flush=True)
        e1, c1, f1, r1 = build_u14_schedule("milestone1_sub3b")
        ops1, sh1, diag1 = run_u14_full256_a2_cascade(engine, cal, e_schedule=e1, c_schedule=c1, F_sh=f1, r0_w0=r1)
        gc.collect(); torch.cuda.empty_cache()
        torch.save({"label": "U14_1_Milestone1_Full256A2_Sub3B", "ops": ops1, "sh_ov": sh1, "drop_sh_layers": DROP_SH_LAYERS}, out_dir / "_u14_1_milestone1_sub3b_ops.pt")

        man1 = export_standalone_rcm_bf16(
            engine, ops1, out_dir / "u14_1_milestone1_sub3b_bf16.safetensors",
            vocab_mode="core_bpe_raw", v_sub_target=32768,
            shared_expert_down_overrides=sh1, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
            manifest_extra={"source_arm": "U14_1_Milestone1_Sub3B", "phase": PHASE_TAG, "router_mode": "full256_a2", "sh_scales": SH_SCALES_STAB},
        )

        sh_ctx1 = SafeWeightContext()
        ops1_g: Dict[int, nn.Module] = {}
        try:
            for L, w in sh1.items():
                sh_ctx1.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w)
            ops1_g = {L: o.to(engine.device) for L, o in ops1.items()}
            moe1_B = sum(o.param_count() for o in ops1_g.values()) / 1e9
            hk1 = CompressedCorePluginHooks("U14_1_Base_Sub3B", engine, core_ops=ops1_g)
            _eval_and_log("U14_1_Base_Sub3B", hk1, moe1_B, diag1)
            results["U14_1_Base_Sub3B"]["export_manifest"] = {k: man1[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")}

            # Astra U13-C Margin-Targeted Clean Abstention Shootout (`scale=1.0` & `scale=2.0`)
            print("\n=== U14_1 + ASTRA U13-C MARGIN-TARGETED ABSTENTION ===", flush=True)
            m_deltas = fit_astra_margin_targeted_abstain_dn(engine, hk1, cal, teacher_fict_toks, rank=16, beta_neg=8.0, delta_margin=5.0)
            torch.save(m_deltas, out_dir / "_u14_1_margin_abstain_deltas.pt")
            for sc_tag, sc_val in (("s10", 1.0), ("s20", 2.0)):
                dn_ctx = SafeWeightContext()
                try:
                    for L, dw in m_deltas.items():
                        w_cur = engine.layers[L].linear_attn.out_proj.weight.detach()
                        dn_ctx.edit(engine.layers[L].linear_attn.out_proj.weight, (w_cur.float() + sc_val * dw.to(w_cur.device).float()).to(w_cur.dtype))
                    lbl = f"U14_1_MarginAbst_{sc_tag}_Sub3B"
                    _eval_and_log(lbl, hk1, moe1_B, diag1)
                    man_m = export_standalone_rcm_bf16(
                        engine, ops1, out_dir / f"u14_1_margin_{sc_tag}_sub3b_bf16.safetensors",
                        vocab_mode="core_bpe_raw", v_sub_target=32768,
                        shared_expert_down_overrides=sh1, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
                        manifest_extra={"source_arm": lbl, "phase": PHASE_TAG, "margin_scale": sc_val, "router_mode": "full256_a2", "sh_scales": SH_SCALES_STAB},
                    )
                    results[lbl]["export_manifest"] = {k: man_m[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")}
                finally:
                    dn_ctx.restore_all()
        finally:
            sh_ctx1.restore_all()
            for L in list(ops1_g.keys()):
                ops1_g[L].cpu()
            del ops1_g, ops1, sh1; gc.collect(); torch.cuda.empty_cache()

        # ---- ARM 2: MILESTONE 2 SEED (`~345M` MoE Total across 40L — Ready for `< 1.0B / < 500M` with U15 Backbone!) ----
        print("\n=== ARM 2: U14_2_TinyMoE_345M_Full256A2 (94x MoE Compression Seed!) ===", flush=True)
        e2, c2, f2, r2 = build_u14_schedule("tiny_moe_340m")
        ops2, sh2, diag2 = run_u14_full256_a2_cascade(engine, cal, e_schedule=e2, c_schedule=c2, F_sh=f2, r0_w0=r2)
        gc.collect(); torch.cuda.empty_cache()
        torch.save({"label": "U14_2_TinyMoE_345M_Full256A2", "ops": ops2, "sh_ov": sh2, "drop_sh_layers": DROP_SH_LAYERS}, out_dir / "_u14_2_tinymoe_345m_ops.pt")

        man2 = export_standalone_rcm_bf16(
            engine, ops2, out_dir / "u14_2_tinymoe345m_sub2p3b_bf16.safetensors",
            vocab_mode="core_bpe_raw", v_sub_target=32768,
            shared_expert_down_overrides=sh2, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
            manifest_extra={"source_arm": "U14_2_TinyMoE_345M", "phase": PHASE_TAG, "router_mode": "full256_a2", "sh_scales": SH_SCALES_STAB},
        )
        sh_ctx2 = SafeWeightContext()
        ops2_g: Dict[int, nn.Module] = {}
        try:
            for L, w in sh2.items():
                sh_ctx2.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w)
            ops2_g = {L: o.to(engine.device) for L, o in ops2.items()}
            moe2_B = sum(o.param_count() for o in ops2_g.values()) / 1e9
            hk2 = CompressedCorePluginHooks("U14_2_TinyMoE_345M", engine, core_ops=ops2_g)
            _eval_and_log("U14_2_TinyMoE_345M", hk2, moe2_B, diag2)
            results["U14_2_TinyMoE_345M"]["export_manifest"] = {k: man2[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")}
        finally:
            sh_ctx2.restore_all()
            for L in list(ops2_g.keys()):
                ops2_g[L].cpu()
            del ops2_g, ops2, sh2; gc.collect(); torch.cuda.empty_cache()

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U14 RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "cal_stats": {"n_seqs": len(cal["seqs"]), "tot_tok": cal["tot_tok"], "dom_counts": cal["dom_counts"]},
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U14 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
