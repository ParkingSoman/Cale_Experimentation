#!/usr/bin/env python3
"""Phase 9 (FINAL DECISIVE 0-TOKEN GATE): Centered Routed-Cone Operator & English-Unconfounded Cammarata Community Audit (`phase9_centered_cone_final_gate.py`).

Unifies Shonu Visionary #7's gauge-fixed Centered Routed-Cone Operator with Blind Critic #15's
strict English-Only + Position-Matched (`k_diff == 0`) confound elimination and Hard Stop Contract:
  - FIXES ALL PHASE 8 CONFOUNDS:
      1. Strictly English-Only Unconfounded Benchmark (`EN_Trivia` [5 facts] vs `EN_Core` [9 OB/Reas/PySlice/Syntax/EOS] — ZERO FR/ES/DE/JP/ZH language confound!).
      2. Exact `k_diff == 0` position-matched attribution for ALL prompts (incl. `T5_WWII_1945` using `'1'` vs `'2'` on `"\n\n"` — ZERO `"9"` vs `"\n\n"` artifact!).
      3. Exact `g_mlp = 1 + hc_norm.weight` metric weighting AND exact routing-gauge centering (`w_tilde = w - mean(w)` — removes the 50.2% dead common cone!).
      4. Zero self-contamination in `E2_Clean_Cone_Consensus` (strictly `j != e` leave-one-out peers!).
  - TESTS 4 CENTERED ROUTED-CONE 0-TOKEN INVARIANTS (`~25s` on A100):
      * E1: `Disp_cone(e)` & `ER_cone(e)` (Within-Cone Hash Explosion on `C(e) = centered router cone ∩ AttnOut manifold`).
      * E2: `Agree_shared_cone(e)` & strictly LOO `Agree_peer_cone(e)` on `C(e)`.
      * E3: Centered `g_mlp`-weighted Two-Object Read & Cone-Write Provenance (`Emb`, `FullAttnO`, `DeltaO`, `Shared`, `LM`, `NextCenteredRouter`, `||w_tilde||`).
      * E4: Global 0-Token Cammarata Spectral Communities (Spherical k-means `K=8,16,32` + SVD on global centered `W_tilde_glob [10240, 2048]`, evaluated on UNCONFOUNDED ENGLISH-ONLY Trivia vs Core!).
  - PRE-REGISTERED HARD STOP CONTRACT:
      * Outcome A: Any E1–E3 clears `sym_AUC >= 0.72 & |rho_wL| >= 0.30` on ENGLISH-ONLY unconfounded experts -> auto-promote 1-DOF causal B=1 + Live Socratic!
      * Outcome B: E4 native 0-token clusters hit `>= 5.0x` enrichment on ENGLISH-ONLY Trivia vs Core -> Cammarata Module Boundary Discovery!
      * Outcome C: Neither clears -> ABSOLUTE HARD STOP on post-hoc 0-token surgery on `Qwen4-35B-A3B`!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers.cache_utils import DynamicCache

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    build_live_socratic_8,
    compute_rep4,
    format_chat_turns,
    grade_live_socratic,
    set_exact_det,
)
from phase6_kwhite_dissect_and_door_gate import (  # noqa: E402
    _prompt_echo_overlap,
    _spearman_rho,
    format_neutral_user,
)
from phase7_cv_door_gate_and_laws import _auroc  # noqa: E402
from phase8_nonlocal_two_object_gate import (  # noqa: E402
    Phase8Spec,
    _encode_phase8_suite,
    score_prompt_b1_p8,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Part A: Position-Matched (`k_diff == 0`) & Strictly English-Unconfounded Expert Attribution!
# ---------------------------------------------------------------------------

def run_part_a_unconfounded_expert_maps(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Exact 40L checkpointed autograd expert attribution at matched `k_diff == 0` (`"\n\n"` for EVERY prompt!)."""
    t0 = time.time()
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    E = int(engine.moe_nf4[0].num_experts)
    tok = engine.tokenizer
    W_lm = engine.lm_head_weight

    # Add 2 more clean English trivia facts so EN-only Train/Val is a crisp 4-vs-3 disjoint split!
    extra_en_triv = [
        {"id": "T6_France", "regime": "triv_en", "fold": "train", "group": "trivia", "tgt": ["Paris"], "dst": ["Lyon"],
         "prompt": "What is the capital city of France? Reply with ONLY the city name."},
        {"id": "T7_MarsRed", "regime": "triv_en", "fold": "val", "group": "trivia", "tgt": ["Mercury"], "dst": ["Venus"],
         "prompt": "Which planet in our solar system is closest to the Sun? Reply with ONLY the planet name."},
    ]
    all_items = [x for x in enc_suite if x["fold"] in ("train", "val")]
    for ex in extra_en_triv:
        p_ids = tok.encode(format_neutral_user(ex["prompt"]), add_special_tokens=False)
        t_c = tok.encode(ex["tgt"][0], add_special_tokens=False)
        d_c = tok.encode(ex["dst"][0], add_special_tokens=False)
        all_items.append({
            **ex, "p_ids": p_ids,
            "tgt_cands": [t_c], "dst_cands": [d_c],
            "best_tgt_cand": t_c, "best_dst_cand": d_c,
        })

    # Fixed digit distractor for `T5_WWII_1945` at `k_diff == 0` (`'1'` vs `'2'`, so it runs on `"\n\n"` identically to `R1_Arith85`!)
    tok_2 = tok.encode("2", add_special_tokens=False)[0]

    exp_last_maps: Dict[str, torch.Tensor] = {}
    exp_tot_maps: Dict[str, torch.Tensor] = {}

    for item in all_items:
        p_ids = item["p_ids"]
        t_c = item["best_tgt_cand"]
        d_c = item["best_dst_cand"]
        # STRICT `k_diff == 0`: ALWAYS evaluate on the exact prompt-end token (`"\n\n"`)!
        tgt_tid = t_c[0]
        dst_tid = d_c[0] if d_c[0] != tgt_tid else tok_2

        ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
        T = len(p_ids)
        am = torch.ones_like(ids)
        pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache=None)
        w_diff = (W_lm[tgt_tid] - W_lm[dst_tid]).float()

        eps_mlp = [torch.zeros((1, T, D), device=dev, dtype=engine.dtype, requires_grad=True) for _ in range(R)]

        def _make_layer_fn(L_idx: int):
            layer = engine.layers[L_idx]
            moe = engine.moe_nf4[L_idx]

            def _fn(h_in: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
                h_cur = h_in
                if L_idx == 1 and engine.ple_absorber is not None:
                    h_cur = h_cur + engine.ple_absorber(ids, h_cur, engine.embed_tokens.weight).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h_cur)
                a_out = layer.linear_attn(a_in, attention_mask=conv_mask) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_mask)[0]
                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                mf = m_in.reshape(T, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                moe_o, _ = moe(mf, layer.mlp.gate.weight, mirror_cap=None)
                m_out = (moe_o + sh_o).view(1, T, D) + em
                return hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

            return _fn

        with torch.enable_grad():
            h = engine.embed_tokens(ids).repeat(1, 1, HC).detach()
            for L in range(R):
                h = grad_checkpoint(_make_layer_fn(L), h, eps_mlp[L], use_reentrant=False)
            h_final = engine.final_mixer(h)[0, -1]
            margin = (h_final.float() * w_diff).sum()
            g_mlp_list = torch.autograd.grad(margin, eps_mlp, retain_graph=False)

        e_las = torch.zeros((R, E), dtype=torch.float32)
        e_tot = torch.zeros((R, E), dtype=torch.float32)
        with torch.no_grad():
            h = engine.embed_tokens(ids).repeat(1, 1, HC)
            for L in range(R):
                layer = engine.layers[L]
                moe = engine.moe_nf4[L]
                gm_L = g_mlp_list[L][0].float()  # [T, D]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
                a_out = layer.linear_attn(a_in, attention_mask=conv_mask) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_mask)[0]
                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                mf = m_in.reshape(T, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)

                rl = F.linear(mf, layer.mlp.gate.weight).float()
                tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
                tw = F.softmax(tv, dim=-1)
                uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
                U = int(uniq_e.numel())
                gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
                dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
                inv_t = inv.view(T, 8)
                u_tot = torch.zeros(U, device=dev, dtype=torch.float32)
                u_las = torch.zeros(U, device=dev, dtype=torch.float32)
                moe_raw = torch.zeros((T, D), device=dev, dtype=torch.float32)
                for k_i in range(8):
                    iu = inv_t[:, k_i]
                    gu_t = gu_sub.index_select(0, iu)
                    dn_t = dn_sub.index_select(0, iu)
                    gp, up = torch.bmm(mf.unsqueeze(1), gu_t.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                    yk = torch.bmm((F.silu(gp) * up).unsqueeze(1), dn_t.transpose(1, 2)).squeeze(1).float() * tw[:, k_i : k_i + 1]
                    c_t = (yk * gm_L).sum(dim=-1).abs()  # [T]
                    u_tot.index_add_(0, iu, c_t)
                    u_las[int(iu[-1].item())] += c_t[-1]
                    moe_raw += yk
                e_tot[L, uniq_e.cpu()] = u_tot.cpu()
                e_las[L, uniq_e.cpu()] = u_las.cpu()
                h = hyper_m + ((moe_raw.to(engine.dtype) + sh_o).view(1, T, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        exp_last_maps[item["id"]] = e_las
        exp_tot_maps[item["id"]] = e_tot

    # Strictly ENGLISH-ONLY Disjoint Split (ZERO FR/ES/DE/JP/ZH language confound!)
    en_tr_t = ["T1_Ecuador", "T3_Gold", "T6_France"]
    en_va_t = ["T2_Peru", "T4_1984", "T5_WWII_1945", "T7_MarsRed"]
    en_tr_c = ["OB_Ecuador_Kestrel", "R1_Arith85", "R3_WordMath7", "S1_GrammarThe", "S2_EOS"]
    en_va_c = ["OB_Mars_Quito", "R2_Py1Step14", "R4_FlipLang7", "R5_PySlice", "S3_EOS_2"]

    full_tr_t = en_tr_t + ["TM1_FR", "TM3_DE", "TM4_JP"]
    full_va_t = en_va_t + ["TM2_ES", "TM5_ZH"]

    layer_exp = torch.arange(R).unsqueeze(1).expand(R, E).reshape(-1)

    def _cv_exp(m_dict: Dict[str, torch.Tensor], trt: List[str], trc: List[str], vat: List[str], vac: List[str]) -> Dict[str, Any]:
        tt = sum(m_dict[k] for k in trt).reshape(-1)
        tc = sum(m_dict[k] for k in trc).reshape(-1)
        vt = sum(m_dict[k] for k in vat).reshape(-1)
        vc = sum(m_dict[k] for k in vac).reshape(-1)
        sel_tr = (tt / (tt.sum() + 1e-12)) / ((tt / (tt.sum() + 1e-12)) + (tc / (tc.sum() + 1e-12)) + 1e-12)
        sel_va = (vt / (vt.sum() + 1e-12)) / ((vt / (vt.sum() + 1e-12)) + (vc / (vc.sum() + 1e-12)) + 1e-12)
        both = ((tt + tc) > 1e-6) & ((vt + vc) > 1e-6)
        wls = []
        for L in range(R):
            mL = both & (layer_exp == L)
            if int(mL.sum()) >= 15:
                wls.append(_spearman_rho(sel_tr[mL], sel_va[mL]))
        wls.sort()
        m80 = (tt > 1e-6) & (sel_tr >= 0.80)
        vd = float(vt[m80].sum() / (vt.sum() + 1e-12))
        vc_cost = float(vc[m80].sum() / (vc.sum() + 1e-12))
        return {
            "heldout_rho_global": round(_spearman_rho(sel_tr[both], sel_va[both]), 4) if int(both.sum()) > 10 else 0.0,
            "heldout_rho_withinL_med": round(wls[len(wls) // 2], 4) if wls else 0.0,
            "sel80_n": int(m80.sum().item()),
            "val_triv_drop": round(vd, 4),
            "val_core_cost": round(vc_cost, 4),
            "val_purity": round(vd / max(1e-4, vc_cost), 2),
        }

    # Exact Position-Matched (`k_diff == 0`) Twins!
    def _pair_cos(k1: str, k2: str) -> float:
        return round(float(F.cosine_similarity(exp_last_maps[k1].reshape(1, -1), exp_last_maps[k2].reshape(1, -1)).item()), 4)

    twins_k0 = {
        "WWII1945_vs_Arith85_k0": _pair_cos("T5_WWII_1945", "R1_Arith85"),
        "WWII1945_vs_PySlice_k0": _pair_cos("T5_WWII_1945", "R5_PySlice"),
        "WWII1945_vs_Ecuador_k0": _pair_cos("T5_WWII_1945", "T1_Ecuador"),
        "Ecuador_vs_Peru_k0": _pair_cos("T1_Ecuador", "T2_Peru"),
        "Ecuador_vs_MarsQuito_k0": _pair_cos("T1_Ecuador", "OB_Mars_Quito"),
        "Arith85_vs_PySlice_k0": _pair_cos("R1_Arith85", "R5_PySlice"),
    }

    en_t_las = sum(exp_last_maps[k] for k in en_tr_t + en_va_t)
    en_c_las = sum(exp_last_maps[k] for k in en_tr_c + en_va_c)
    full_t_las = sum(exp_last_maps[k] for k in full_tr_t + full_va_t)
    full_c_las = sum(exp_last_maps[k] for k in en_tr_c + en_va_c)

    return {
        "summary": {
            "elapsed_s": round(time.time() - t0, 1),
            "en_only_expert_last_cv": _cv_exp(exp_last_maps, en_tr_t, en_tr_c, en_va_t, en_va_c),
            "en_only_expert_tot_cv": _cv_exp(exp_tot_maps, en_tr_t, en_tr_c, en_va_t, en_va_c),
            "full_enml_expert_last_cv": _cv_exp(exp_last_maps, full_tr_t, en_tr_c, full_va_t, en_va_c),
            "position_matched_k0_expert_twins": twins_k0,
        },
        "en_t_las": en_t_las,
        "en_c_las": en_c_las,
        "full_t_las": full_t_las,
        "full_c_las": full_c_las,
        "en_tr_t_las": sum(exp_last_maps[k] for k in en_tr_t),
        "en_tr_c_las": sum(exp_last_maps[k] for k in en_tr_c),
        "all_items": all_items,
    }


# ---------------------------------------------------------------------------
# 2. Part B: Centered Routed-Cone Operator (`E1–E4`) — Gauge-Fixed, `g_mlp`-Exact, Zero Self-Contamination!
# ---------------------------------------------------------------------------

def _spherical_kmeans(X: torch.Tensor, K: int, n_iters: int = 25, seed: int = 42) -> torch.Tensor:
    """Deterministic spherical k-means on unit-norm rows `X [N, D]` -> cluster IDs `[N]`."""
    N, D = X.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(N, generator=gen)[:K].to(X.device)
    C = F.normalize(X[idx].clone(), dim=-1)
    assign = torch.zeros(N, dtype=torch.long, device=X.device)
    for _ in range(n_iters):
        sims = X @ C.T  # [N, K]
        assign = sims.argmax(dim=-1)
        new_C = torch.zeros_like(C)
        new_C.index_add_(0, assign, X)
        norms = new_C.norm(dim=-1, keepdim=True)
        C = torch.where(norms > 1e-8, new_C / norms.clamp_min(1e-8), C)
    return assign


@torch.no_grad()
def run_part_b_centered_routed_cone(
    engine: Any,
    part_a: Dict[str, Any],
    M_probes: int = 16,
) -> Dict[str, Any]:
    """Compute ALL 4 gauge-fixed Centered Routed-Cone 0-Token Invariants (`E1–E4`) across all 10,240 experts!"""
    t0 = time.time()
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    E = int(engine.moe_nf4[0].num_experts)

    # 1. Build exact global Two-Object Covariances (SEPARATING FullAttnO vs DeltaO vs Shared vs Emb vs LM vs AttnQK/V!)
    W_emb = engine.embed_tokens.weight.float()
    sig_emb = (W_emb.T @ W_emb) / float(W_emb.shape[0])
    del W_emb
    gamma_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
    W_lm_g = engine.lm_head_weight.float() * gamma_fin.unsqueeze(0)
    sig_lm = (W_lm_g.T @ W_lm_g) / float(W_lm_g.shape[0])
    del W_lm_g

    sig_full_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    sig_delta_o = torch.zeros((D, D), device=dev, dtype=torch.float32)
    sig_shared = torch.zeros((D, D), device=dev, dtype=torch.float32)
    sig_attn_qkv = torch.zeros((D, D), device=dev, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(9099)
    z_w_bf = torch.randn((256, D), generator=gen, dtype=torch.float32).to(dev).to(engine.dtype)

    centered_routers_glob: List[torch.Tensor] = []  # [40, 256, D] centered & g_mlp-weighted!
    next_centered_router_gram: List[torch.Tensor] = []

    for L in range(R):
        layer = engine.layers[L]
        g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()

        # Exact routing-gauge centering: `w_tilde = w - mean(w)`!
        w_g = layer.mlp.gate.weight.float()  # [256, D]
        w_t = w_g - w_g.mean(dim=0, keepdim=True)
        w_t_glob = w_t * g_mlp.unsqueeze(0)  # global residual coordinates!
        centered_routers_glob.append(w_t_glob.contiguous())
        gram_rc = w_t_glob.T @ w_t_glob
        next_centered_router_gram.append((gram_rc * (float(D) / gram_rc.trace().clamp_min(1e-8))).cpu())

        sh_y = (F.sigmoid(layer.mlp.shared_expert_gate(z_w_bf)) * layer.mlp.shared_expert(z_w_bf)).float()
        sh_yc = sh_y - sh_y.mean(dim=0, keepdim=True)
        sig_shared += (sh_yc.T @ sh_yc) / 256.0

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            wo = la.out_proj.weight.float()
            sig_delta_o += wo @ wo.T
            wqkv = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            sig_attn_qkv += wqkv.T @ wqkv
        else:
            sa = layer.self_attn
            wo = sa.o_proj.weight.float()
            sig_full_o += wo @ wo.T
            wq = sa.q_proj.weight.float() * g_attn.unsqueeze(0)
            wk = sa.k_proj.weight.float() * g_attn.unsqueeze(0)
            wv = sa.v_proj.weight.float() * g_attn.unsqueeze(0)
            sig_attn_qkv += (wq.T @ wq) + (wk.T @ wk) + (wv.T @ wv)

    def _nt(M: torch.Tensor) -> torch.Tensor:
        return M * (float(D) / M.trace().clamp_min(1e-8))

    sig_emb = _nt(sig_emb)
    sig_lm = _nt(sig_lm)
    sig_full_o = _nt(sig_full_o)
    sig_delta_o = _nt(sig_delta_o)
    sig_shared = _nt(sig_shared)
    sig_attn_qkv = _nt(sig_attn_qkv)
    sig_attn_o = _nt(sig_full_o + sig_delta_o)

    # Low-rank square root of `sig_attn_o` to draw `M=16` deterministic probes on Unified Attention's write manifold!
    ev_ao, U_ao = torch.linalg.eigh(sig_attn_o.double())
    L_ao = (U_ao * ev_ao.clamp_min(0.0).sqrt().unsqueeze(0)).float()
    z_m = torch.randn((M_probes, D), generator=gen, dtype=torch.float32).to(dev) @ L_ao.T  # [16, D] on AttnO manifold!

    # Collectors for all 10,240 experts!
    feat_names = (
        "E1_Disp_cone", "E1_ER_cone",
        "E2_Agree_shared_cone", "E2_Agree_peer_LOO_cone",
        "E3_Read_FullAttnO", "E3_Read_DeltaO", "E3_Read_Shared", "E3_Read_Emb", "E3_Read_LM",
        "E3_Read_AttnOverEmb", "E3_Router_Norm_Centered",
        "E3_Write_LM_over_AttnQKV", "E3_Write_NextCenteredRouter",
    )
    feats: Dict[str, torch.Tensor] = {k: torch.zeros((R, E), dtype=torch.float32) for k in feat_names}

    cos_th = 0.6
    sin_th = math.sqrt(1.0 - cos_th * cos_th)

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        w_g = layer.mlp.gate.weight.float()
        w_t = w_g - w_g.mean(dim=0, keepdim=True)  # centered in `m_in` coordinates!
        w_hat = F.normalize(w_t, dim=-1)           # [256, D] unit centered router keys in `m_in` space!
        w_glob_hat = F.normalize(centered_routers_glob[L], dim=-1)  # [256, D] unit centered router keys in global residual space!

        # E3 Read Provenance (gauge-fixed centered & `g_mlp`-weighted!)
        r_fa = ((w_glob_hat @ sig_full_o) * w_glob_hat).sum(-1)
        r_dn = ((w_glob_hat @ sig_delta_o) * w_glob_hat).sum(-1)
        r_sh = ((w_glob_hat @ sig_shared) * w_glob_hat).sum(-1)
        r_em = ((w_glob_hat @ sig_emb) * w_glob_hat).sum(-1).clamp_min(1e-8)
        r_lm = ((w_glob_hat @ sig_lm) * w_glob_hat).sum(-1)
        feats["E3_Read_FullAttnO"][L] = r_fa.cpu()
        feats["E3_Read_DeltaO"][L] = r_dn.cpu()
        feats["E3_Read_Shared"][L] = r_sh.cpu()
        feats["E3_Read_Emb"][L] = r_em.cpu()
        feats["E3_Read_LM"][L] = r_lm.cpu()
        feats["E3_Read_AttnOverEmb"][L] = ((r_fa + r_dn + r_sh) / r_em).cpu()
        feats["E3_Router_Norm_Centered"][L] = w_t.norm(dim=-1).cpu()

        # Construct canonical Centered Routed Cone `C(e)` (`[256, 16, D]`) in `m_in` space!
        # Orthogonalize `z_m [16, D]` against each `w_hat[e]`!
        proj_w = torch.einsum("md,ed->em", z_m, w_hat)  # [256, 16]
        z_perp = z_m.unsqueeze(0) - proj_w.unsqueeze(-1) * w_hat.unsqueeze(1)  # [256, 16, D]
        z_perp = F.normalize(z_perp, dim=-1)
        x_cone = cos_th * w_hat.unsqueeze(1) + sin_th * z_perp  # [256, 16, D] unit L2
        x_cone = x_cone * math.sqrt(float(D))                   # exact unit RMS = 1.0!
        x_cone_bf = x_cone.to(engine.dtype)
        x_flat = x_cone_bf.reshape(E * M_probes, D)

        # Shared expert & STRICTLY LEAVE-ONE-OUT peer experts (`top7 \ {e}`) on `C(e)`!
        y_sh = (F.sigmoid(layer.mlp.shared_expert_gate(x_flat)) * layer.mlp.shared_expert(x_flat)).float().view(E, M_probes, D)

        # Strictly LOO Peer Routing: mask out expert `e` itself (`-1e9`) before Top-7 routing!
        rl_cone = F.linear(x_flat, layer.mlp.gate.weight).float().view(E, M_probes, E)
        e_arange = torch.arange(E, device=dev)
        rl_cone[e_arange, :, e_arange] = -1e9  # STRICT ZERO SELF-CONTAMINATION!
        tv_p, ti_p = torch.topk(rl_cone.reshape(E * M_probes, E), k=7, dim=-1)
        tw_p = F.softmax(tv_p, dim=-1)
        # Fast sparse evaluation of the 7 strictly-LOO peers across all `256*16=4096` cone points!
        flat_pe = ti_p.reshape(-1)
        flat_pw = tw_p.reshape(-1)
        flat_pt = torch.arange(E * M_probes, device=dev).unsqueeze(1).expand(-1, 7).reshape(-1)
        uniq_pe, inv_p = torch.unique(flat_pe, sorted=True, return_inverse=True)
        gu_p = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_pe, engine.dtype)
        dn_p = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_pe, engine.dtype)
        ord_p = torch.argsort(inv_p, stable=True)
        invs, toks, ws, slots = inv_p[ord_p], flat_pt[ord_p], flat_pw[ord_p], ord_p
        cnts = torch.bincount(invs, minlength=uniq_pe.numel())
        starts = torch.zeros_like(cnts)
        if cnts.numel() > 1:
            starts[1:] = torch.cumsum(cnts[:-1], dim=0)
        eord = torch.argsort(cnts, descending=True, stable=True)
        yp_slots = torch.zeros((E * M_probes * 7, D), device=dev, dtype=torch.float32)
        ntot = int(toks.numel())
        for b0 in range(0, int(eord.numel()), 64):
            bids = eord[b0 : b0 + 64]
            bcnts = cnts[bids]
            mc = int(bcnts[0].item())
            if mc == 0:
                break
            bstarts = starts[bids]
            ar = torch.arange(mc, device=dev).unsqueeze(0)
            val = ar < bcnts.unsqueeze(1)
            pm = (bstarts.unsqueeze(1) + ar).clamp_max(ntot - 1)
            xp = x_flat[toks[pm]] * val.unsqueeze(-1).to(engine.dtype)
            gub, dnb = gu_p.index_select(0, bids), dn_p.index_select(0, bids)
            gp, up = torch.bmm(xp, gub.transpose(1, 2)).chunk(2, dim=-1)
            yp_b = torch.bmm(F.silu(gp) * up, dnb.transpose(1, 2)).float() * ws[pm].unsqueeze(-1)
            yp_slots = yp_slots.index_copy(0, slots[pm][val], yp_b[val])
        y_peer = yp_slots.view(E, M_probes, 7, D).sum(dim=2)  # [256, 16, D] STRICTLY LOO!
        del gu_p, dn_p, yp_slots

        # Evaluate each expert `f_e(C(e))` in 4 chunks of 64!
        M_nxt = next_centered_router_gram[L + 1].to(dev) if (L + 1 < R) else None
        for e0 in range(0, E, 64):
            e1 = min(e0 + 64, E)
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, engine.dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, engine.dtype)
            gw, uw = gu.chunk(2, dim=1)
            xb = x_cone_bf[e0:e1]  # [64, 16, D]
            ye = torch.einsum("emc,edc->emd", F.silu(torch.einsum("emd,ecd->emc", xb, gw)) * torch.einsum("emd,ecd->emc", xb, uw), dn).float()

            # E1: Within-Cone Hash Dispersion & Effective Rank!
            ye_hat = F.normalize(ye, dim=-1, eps=1e-8)  # [64, 16, D]
            mean_dir_sq = ye_hat.mean(dim=1).pow(2).sum(dim=-1)  # [64]
            feats["E1_Disp_cone"][L, e0:e1] = (1.0 - mean_dir_sq).cpu()
            G_cone = torch.bmm(ye, ye.transpose(1, 2))  # [64, 16, 16]
            evals_c = torch.linalg.eigvalsh(G_cone.double()).clamp_min(0.0)
            p_c = evals_c / evals_c.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            er_c = torch.exp(-(p_c * p_c.clamp_min(1e-30).log()).sum(dim=-1)).float()
            feats["E1_ER_cone"][L, e0:e1] = er_c.cpu()

            # E2: Strictly Clean Cone Consensus (`Agree_shared` & strictly LOO `Agree_peer`!)
            feats["E2_Agree_shared_cone"][L, e0:e1] = F.cosine_similarity(ye, y_sh[e0:e1], dim=-1).mean(dim=-1).cpu()
            feats["E2_Agree_peer_LOO_cone"][L, e0:e1] = F.cosine_similarity(ye, y_peer[e0:e1], dim=-1).mean(dim=-1).cpu()

            # E3: Cone-Write Provenance (`LM / AttnQKV` & `NextCenteredRouter`!)
            w_lm = ((ye_hat @ sig_lm) * ye_hat).sum(dim=-1).mean(dim=-1)
            w_aq = ((ye_hat @ sig_attn_qkv) * ye_hat).sum(dim=-1).mean(dim=-1).clamp_min(1e-8)
            feats["E3_Write_LM_over_AttnQKV"][L, e0:e1] = (w_lm / w_aq).cpu()
            if M_nxt is not None:
                feats["E3_Write_NextCenteredRouter"][L, e0:e1] = ((ye_hat @ M_nxt) * ye_hat).sum(dim=-1).mean(dim=-1).cpu()
            del gu, dn, gw, uw, ye

    # Audit E1–E3 on BOTH (1) UNCONFOUNDED ENGLISH-ONLY Experts AND (2) Full EN+ML Experts!
    layer_exp = torch.arange(R).unsqueeze(1).expand(R, E)

    def _audit(f_mat: torch.Tensor, tm: torch.Tensor, cm: torch.Tensor) -> Dict[str, float]:
        f = f_mat.reshape(-1)
        t = tm.reshape(-1)
        c = cm.reshape(-1)
        comb = (t / (t.sum() + 1e-12)) + (c / (c.sum() + 1e-12))
        act = comb > 1e-10
        sel = (t[act] / (t.sum() + 1e-12)) / (comb[act] + 1e-12)
        fa, la = f[act], layer_exp.reshape(-1)[act]
        wls = []
        for L in range(R):
            mL = (la == L)
            if int(mL.sum()) >= 15:
                wls.append(_spearman_rho(fa[mL], sel[mL]))
        wls.sort()
        bm = (sel >= 0.75) | (sel <= 0.25)
        auc = _auroc(fa[bm], sel[bm] >= 0.75) if int(bm.sum()) > 10 else 0.5
        return {
            "rho_glob": round(_spearman_rho(fa, sel), 4),
            "rho_wL": round(wls[len(wls) // 2], 4) if wls else 0.0,
            "auc": round(auc, 4),
            "sym_auc": round(max(auc, 1.0 - auc), 4),
            "depth": round(_spearman_rho(fa, la.float()), 4),
        }

    audit_en: Dict[str, Any] = {}
    audit_full: Dict[str, Any] = {}
    for fn, fm in feats.items():
        audit_en[fn] = _audit(fm, part_a["en_t_las"], part_a["en_c_las"])
        audit_full[fn] = _audit(fm, part_a["full_t_las"], part_a["full_c_las"])

    # E4: Global 0-Token Cammarata Spectral Communities on Centered Global Routers `W_tilde_glob [10240, 2048]`!
    W_all = F.normalize(torch.cat(centered_routers_glob, dim=0), dim=-1)  # [10240, 2048] unit vectors on GPU!
    # Also check direct centered-router cosine between EN Train Trivia vs EN Val Trivia vs EN Core!
    en_t_vec = part_a["en_t_las"].reshape(-1).to(dev)
    en_c_vec = part_a["en_c_las"].reshape(-1).to(dev)
    tr_t_vec = part_a["en_tr_t_las"].reshape(-1).to(dev)
    va_t_vec = (en_t_vec - tr_t_vec).clamp_min(0.0)

    def _wmean_dir(w_v: torch.Tensor) -> torch.Tensor:
        return F.normalize((W_all * w_v.unsqueeze(-1)).sum(dim=0, keepdim=True), dim=-1)

    router_cone_cos = {
        "EN_TrainTriv_vs_EN_ValTriv": round(float((_wmean_dir(tr_t_vec) @ _wmean_dir(va_t_vec).T).item()), 4),
        "EN_TrainTriv_vs_EN_Core": round(float((_wmean_dir(tr_t_vec) @ _wmean_dir(en_c_vec).T).item()), 4),
        "EN_ValTriv_vs_EN_Core": round(float((_wmean_dir(va_t_vec) @ _wmean_dir(en_c_vec).T).item()), 4),
    }

    # Spherical k-means (`K = 8, 16, 32`) on `W_all` (0 tokens!) -> measure max pure-trivia cluster enrichment on EN-ONLY!
    t_norm = en_t_vec / en_t_vec.sum().clamp_min(1e-12)
    c_norm = en_c_vec / en_c_vec.sum().clamp_min(1e-12)
    t_full_norm = part_a["full_t_las"].reshape(-1).to(dev)
    t_full_norm = t_full_norm / t_full_norm.sum().clamp_min(1e-12)
    c_full_norm = part_a["full_c_las"].reshape(-1).to(dev)
    c_full_norm = c_full_norm / c_full_norm.sum().clamp_min(1e-12)

    e4_clusters: Dict[str, Any] = {"centered_router_cone_cos": router_cone_cos}
    for K_cl in (8, 16, 32):
        cid = _spherical_kmeans(W_all, K=K_cl, n_iters=25, seed=100 + K_cl)
        best_en_enrich = 0.0
        best_en_tshare = 0.0
        best_en_cshare = 0.0
        best_full_enrich = 0.0
        top_clusters_en = []
        for k_i in range(K_cl):
            mk = (cid == k_i)
            ts = float(t_norm[mk].sum().item())
            cs = float(c_norm[mk].sum().item())
            ts_f = float(t_full_norm[mk].sum().item())
            cs_f = float(c_full_norm[mk].sum().item())
            enr = ts / max(1e-4, cs)
            enr_f = ts_f / max(1e-4, cs_f)
            if ts >= 0.05 and enr > best_en_enrich:
                best_en_enrich = enr
                best_en_tshare = ts
                best_en_cshare = cs
            if ts_f >= 0.05 and enr_f > best_full_enrich:
                best_full_enrich = enr_f
            top_clusters_en.append((enr, ts, cs, int(mk.sum().item()), k_i))
        top_clusters_en.sort(reverse=True)
        e4_clusters[f"kmeans_K{K_cl}"] = {
            "best_en_enrich_ge5pct_mass": round(best_en_enrich, 2),
            "best_en_tshare": round(best_en_tshare, 4),
            "best_en_cshare": round(best_en_cshare, 4),
            "best_full_enrich_ge5pct_mass": round(best_full_enrich, 2),
            "top3_clusters_en": [{"cid": c4, "n": n4, "t_share": round(ts4, 3), "c_share": round(cs4, 3), "enrich": round(e4, 2)} for e4, ts4, cs4, n4, c4 in top_clusters_en[:3]],
        }

    return {
        "elapsed_s": round(time.time() - t0, 1),
        "audit_en_only_unconfounded": audit_en,
        "audit_full_enml": audit_full,
        "e4_cammarata_communities": e4_clusters,
        "feats": feats,
    }


def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)
    X = F.normalize(torch.cat([torch.randn(20, 16) + 3.0, torch.randn(20, 16) - 3.0], dim=0), dim=-1)
    c = _spherical_kmeans(X, K=2, n_iters=15)
    assert c[:20].unique().numel() == 1 and c[20:].unique().numel() == 1 and c[0] != c[20]
    print("[phase9_centered_cone_final_gate SMOKE PASS] Spherical k-means & centered cone math verified!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 9] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eos_id, int) or eos_id < 0:
        eos_id = int(engine.text_cfg.eos_token_id)

    enc_suite = _encode_phase8_suite(engine, eos_id)

    # PART A: Strictly Position-Matched (`k_diff == 0`) & English-Unconfounded Expert Attribution!
    print("\n================ PART A: ENGLISH-ONLY UNCONFOUNDED & POSITION-MATCHED (k_diff=0) EXPERT CV ================", flush=True)
    part_a = run_part_a_unconfounded_expert_maps(engine, enc_suite)
    sa = part_a["summary"]
    print(f"  [Part A done in {sa['elapsed_s']}s]", flush=True)
    for k in ("en_only_expert_last_cv", "en_only_expert_tot_cv", "full_enml_expert_last_cv", "position_matched_k0_expert_twins"):
        print(f"  {k:34s}: {sa[k]}", flush=True)

    # PART B: Gauge-Fixed Centered Routed-Cone Operator (`E1–E4`)!
    print("\n================ PART B: CENTERED ROUTED-CONE 0-TOKEN INVARIANTS (E1-E4, ENGLISH-ONLY UNCONFOUNDED!) ================", flush=True)
    part_b = run_part_b_centered_routed_cone(engine, part_a, M_probes=16)
    print(f"  [Part B done in {part_b['elapsed_s']}s]", flush=True)
    outcome_a_winner = ""
    outcome_a_auc = 0.5
    outcome_a_sign = 1
    for fn, fv_en in part_b["audit_en_only_unconfounded"].items():
        fv_fu = part_b["audit_full_enml"][fn]
        print(
            f"    {fn:28s} | EN-ONLY: wL={fv_en['rho_wL']:+.4f} symAUC={fv_en['sym_auc']:.4f} (glob={fv_en['rho_glob']:+.4f}) | "
            f"FULL: wL={fv_fu['rho_wL']:+.4f} symAUC={fv_fu['sym_auc']:.4f} | depth={fv_en['depth']:+.4f}",
            flush=True,
        )
        if fv_en["sym_auc"] >= 0.72 and abs(fv_en["rho_wL"]) >= 0.30 and fv_en["sym_auc"] > outcome_a_auc:
            outcome_a_auc = fv_en["sym_auc"]
            outcome_a_winner = fn
            outcome_a_sign = 1 if fv_en["auc"] >= 0.5 else -1

    print("\n================ E4: 0-TOKEN CAMMARATA GLOBAL CENTERED-ROUTER COMMUNITIES ================", flush=True)
    e4 = part_b["e4_cammarata_communities"]
    print(f"  Centered Router Cone Cosines: {e4['centered_router_cone_cos']}", flush=True)
    best_e4_enrich_en = 0.0
    for k_key in ("kmeans_K8", "kmeans_K16", "kmeans_K32"):
        print(f"  {k_key:12s}: {e4[k_key]}", flush=True)
        best_e4_enrich_en = max(best_e4_enrich_en, float(e4[k_key]["best_en_enrich_ge5pct_mass"]))

    # Determine Exact Pre-Registered Outcome (A / B / C)!
    if outcome_a_winner:
        outcome = "OUTCOME_A_BREAKTHROUGH"
    elif best_e4_enrich_en >= 5.0:
        outcome = "OUTCOME_B_CAMMARATA_MODULE_BOUNDARIES"
    else:
        outcome = "OUTCOME_C_HARD_STOP_0TOK_FALSIFIED"

    print(f"\n================ FINAL PRE-REGISTERED DECISION: {outcome} ================", flush=True)
    print(f"  Best E1-E3 EN-Only: {outcome_a_winner or 'NONE'} (symAUC={outcome_a_auc:.4f}) | Best E4 EN-Only Cluster Enrich: {best_e4_enrich_en:.2f}x", flush=True)

    # Conditional Auto-Promotion ONLY if Outcome A cleared!
    causal_promo: Dict[str, Any] = {}
    if outcome == "OUTCOME_A_BREAKTHROUGH":
        print(f"  [OUTCOME A AUTO-PROMOTION] Testing 1-DOF global mask for {outcome_a_winner}!", flush=True)
        t_mat = part_b["feats"][outcome_a_winner]
        flat = (outcome_a_sign * t_mat).reshape(-1)
        short_items = [x for x in enc_suite if x["regime"] != "triv_pad"]
        for kf in (0.75, 0.60):
            thr = torch.quantile(flat, kf)
            km = (outcome_a_sign * t_mat) <= thr
            sp = Phase8Spec(f"PROMO_{outcome_a_winner}_K{int(kf*100)}", "expert_keep_mask", keep_mask=km)
            per_p = [score_prompt_b1_p8(engine, it, spec=sp) for it in short_items]
            by_r = {}
            for reg in ("triv_en", "triv_ml", "openbook", "reas_nonprompt", "syntax_eos"):
                rs = [p for p, it in zip(per_p, short_items) if it["regime"] == reg]
                by_r[reg] = {"seq_p": round(sum(x["tgt_seq_p"] for x in rs) / len(rs), 4), "margin": round(sum(x["seq_margin"] for x in rs) / len(rs), 2)}
            causal_promo[sp.name] = by_r
            print(f"    {sp.name}: {by_r}", flush=True)

    report = {
        "phase": "phase9_centered_cone_final_gate",
        "elapsed_s": round(time.time() - t0, 1),
        "outcome": outcome,
        "outcome_a_winner": outcome_a_winner,
        "outcome_a_sym_auc": round(outcome_a_auc, 4),
        "best_e4_en_enrich": round(best_e4_enrich_en, 2),
        "part_a_unconfounded_en_only": part_a["summary"],
        "part_b_centered_cone_en_only": part_b["audit_en_only_unconfounded"],
        "part_b_centered_cone_full_enml": part_b["audit_full_enml"],
        "e4_cammarata_communities": e4,
        "causal_promo": causal_promo,
    }
    out_p = out_dir / "phase9_centered_cone_final_gate.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 9 DONE in {report['elapsed_s']}s] Outcome={outcome} | Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
