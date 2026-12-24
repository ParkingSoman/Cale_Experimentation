#!/usr/bin/env python3
"""ZT-Iter 21B: Rigid "Plato's Key" Orthogonal Procrustes Alignment (`0` Extra Params, `0` SGD, `Q^T Q = I`, ~6 Min!).

Inspired by Stanford Hazy Research's "Plato's Key":
  - Our compressed `< 2.94B` blocks ALREADY perform strongly in isolation (`L00–09` = `66.7%` choice,
    `L10–39` = `61.1%–66.7%` = `110%–120%` of 35B teacher with `0%` trivia!), yet stacking all 40 layers drops
    because each compressed block slightly rotates/drifts the hidden state (`in_cos ~ 0.85`).
  - Unconstrained regression (`o_proj` / heavy `W_0`) stretched/collapsed directions and induced DeltaNet loops.
  - **Regularized Closed-Form Orthogonal Procrustes (`C_reg = X_ora^T X_rcm + lam * I = U S V^T`, `Q = U V^T`):**
      1. `Q^T Q = I` EXACTLY (all singular values == `1.0` -> physically CANNOT stretch, collapse, or create loops!).
      2. Active directions align `X_rcm Q^T -> X_ora` optimally; unseen OOD directions anchor smoothly to `I`!
      3. Folds cleanly with **ZERO extra parameters (`0.0000B`)** into `mac_core_runtime.py`'s native
         `L{L:02d}.M_a_fold` (`in_proj_qkv/z/a/b`, `q/k/v_proj`) and `L{L:02d}.M_m_fold` (`gate, shared_expert, core_op`)!

Tests 5 Rigid Plato's Key configurations (~1 min each!) on our saved `< 2.94B` 40L cores (`ZT-Iter 15B Pure EP` &
`ZT-Iter 17A R4_Top8 + 15B_L10–39`), including **100% Zero-Dreaming `G1/G2` Full-Vocab Procrustes**!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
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

from core_operators import UniSwiGLUCoreOp, load_rcm_core_file  # noqa: E402
from fast_socratic_gpu_eval import _rep4_score  # noqa: E402
from frontier_smooth_oracle_xray import eval_chunks_mode  # noqa: E402
from jspace_qwen4_engine import set_exact_det_autograd  # noqa: E402
from mac_core_runtime import format_qwen4_chat  # noqa: E402
from quarry_pure_law_microscope import build_microscope_probes, score_variant_logits  # noqa: E402
from stage_and_probe_qwen4 import _atomic_json_save  # noqa: E402
from zt_engine_utils import dequant_chunks_any, load_engine_adaptive  # noqa: E402
from zt_foundry_40L import pack_uniswiglu_layer  # noqa: E402
from zt_foundry_exactprune_40L import build_chatwrap_token_dataset  # noqa: E402
from zt_iter9_chat_wrapped_clean_asst_and_u_polish import ASST_FP_CACHE  # noqa: E402
from zt_iter10_top8_vs_smooth_and_hybrid_xray import eval_true_top8_chunks  # noqa: E402
from zt_iter12_autopsy_iter11_and_soft050_oracle import QUICK_SOCRATIC_PROMPTS  # noqa: E402
from zt_iter14_scale_clean_asst_192_and_iter13_autopsy import ASST_FP_V4_CACHE  # noqa: E402
from zt_iter19a_pure_geometry_zero_dream_xray import build_zero_dream_weight_graph_tokens  # noqa: E402


@torch.no_grad()
def solve_regularized_procrustes(
    X_ora: torch.Tensor,      # [N, D] target teacher state
    X_rcm: torch.Tensor,      # [N, D] drifted RCM state
    lam_rel: float = 0.05,    # anchors unseen OOD orthogonal directions smoothly to Identity `I`!
    allow_scale: bool = False,
) -> Tuple[torch.Tensor, float, float, float]:
    """Closed-form Regularized Orthogonal Procrustes: finds `M = s * Q` (`Q^T Q == I`) minimizing `||X_ora - X_rcm M^T||_F^2`!

    Returns `(M [D, D] fp32, scale_s, cos_before, cos_after)`.
    """
    dev = X_ora.device
    D = int(X_ora.shape[1])
    Xo = X_ora.double()
    Xr = X_rcm.double()
    cos_before = float(F.cosine_similarity(Xo, Xr, dim=-1).mean().item())

    C = Xo.T @ Xr  # [D, D]
    tr_scale = float(torch.diagonal(C).abs().mean().clamp_min(1e-8).item())
    C_reg = C + (float(lam_rel) * tr_scale) * torch.eye(D, dtype=torch.float64, device=dev)
    U, _, Vh = torch.linalg.svd(C_reg, full_matrices=True)
    Q = U @ Vh  # EXACT orthogonal: Q^T Q == I!

    Xr_rot = Xr @ Q.T
    cos_after = float(F.cosine_similarity(Xo, Xr_rot, dim=-1).mean().item())
    if allow_scale:
        num = float((Xo * Xr_rot).sum().item())
        den = max(float(Xr_rot.pow(2).sum().item()), 1e-12)
        s = max(0.85, min(1.15, num / den))
    else:
        s = 1.0
    M = (s * Q).float().contiguous()
    return M, round(s, 4), round(cos_before, 4), round(cos_after, 4)


def snapshot_foldable_weights(engine: Any, ops_gpu: List[UniSwiGLUCoreOp]) -> Dict[str, Any]:
    """Save pristine copies of all attention/MLP/core input weights that `M_a_fold / M_m_fold` rotate."""
    a_snap: List[List[Tuple[nn.Linear, torch.Tensor]]] = []
    m_snap: List[List[Tuple[nn.Linear, torch.Tensor]]] = []
    op_snap: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for L in range(engine.R):
        layer = engine.layers[L]
        if layer.layer_type == "linear_attention":
            a_mods = [layer.linear_attn.in_proj_qkv, layer.linear_attn.in_proj_z, layer.linear_attn.in_proj_a, layer.linear_attn.in_proj_b]
        else:
            a_mods = [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]
            if hasattr(layer.self_attn, "indexer") and hasattr(layer.self_attn.indexer, "index_qk_proj"):
                a_mods.append(layer.self_attn.indexer.index_qk_proj)
        a_snap.append([(m, m.weight.data.clone()) for m in a_mods if isinstance(m, nn.Linear)])
        m_mods = [layer.mlp.gate, layer.mlp.shared_expert_gate, layer.mlp.shared_expert.gate_proj, layer.mlp.shared_expert.up_proj]
        m_snap.append([(m, m.weight.data.clone()) for m in m_mods if isinstance(m, nn.Linear)])
        op = ops_gpu[L]
        op_snap.append((op.w0.data.clone(), op.g_mat.data.clone(), op.u_mat.data.clone()))
    return {"a": a_snap, "m": m_snap, "op": op_snap}


@torch.no_grad()
def restore_foldable_weights(snap: Dict[str, Any], ops_gpu: List[UniSwiGLUCoreOp]) -> None:
    for L in range(len(ops_gpu)):
        for mod, w in snap["a"][L]:
            mod.weight.data.copy_(w)
        for mod, w in snap["m"][L]:
            mod.weight.data.copy_(w)
        w0, gm, um = snap["op"][L]
        ops_gpu[L].w0.data.copy_(w0)
        ops_gpu[L].g_mat.data.copy_(gm)
        ops_gpu[L].u_mat.data.copy_(um)


@torch.no_grad()
def apply_fold_layer(
    L: int,
    snap: Dict[str, Any],
    ops_gpu: List[UniSwiGLUCoreOp],
    Ma: Optional[torch.Tensor],
    Mm: Optional[torch.Tensor],
    dtype: torch.dtype,
) -> None:
    """Fold `Ma` / `Mm` natively into layer L's reader weights (`W_new = W_pristine @ M`, exact match with `mac_core_runtime.py`!)."""
    if Ma is not None:
        Ma_f = Ma.float()
        for mod, w in snap["a"][L]:
            mod.weight.data.copy_((w.float() @ Ma_f).to(dtype=dtype))
    if Mm is not None:
        Mm_f = Mm.float()
        for mod, w in snap["m"][L]:
            mod.weight.data.copy_((w.float() @ Mm_f).to(dtype=dtype))
        w0, gm, um = snap["op"][L]
        ops_gpu[L].w0.data.copy_((w0.float() @ Mm_f).to(dtype=dtype))
        ops_gpu[L].g_mat.data.copy_((gm.float() @ Mm_f).to(dtype=dtype))
        ops_gpu[L].u_mat.data.copy_((um.float() @ Mm_f).to(dtype=dtype))


@torch.no_grad()
def eval_full40_probes_and_socratic(
    engine: Any,
    ops_gpu: List[UniSwiGLUCoreOp],
    probes: List[Dict[str, Any]],
    ids_p: torch.Tensor,
    am_p: torch.Tensor,
    lp_list: List[int],
    label: str,
    Q_fin: Optional[torch.Tensor] = None,
    run_socratic: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    dev, R, D, tok = engine.device, engine.R, engine.D, engine.tokenizer
    Bp, Tp = int(ids_p.shape[0]), int(ids_p.shape[1])

    pe_p, idx_p, conv_p = engine._make_pos_and_masks(ids_p, am_p, cache=None)
    hp = engine.embed_tokens(ids_p).repeat(1, 1, engine.HC)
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
        co = ops_gpu[L](mf, mf, F.linear(mf, layer.mlp.gate.weight))
        hp = hm + ((co + sh_o).view(Bp, Tp, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)

    h_fin = engine.final_mixer(hp)[torch.arange(Bp, device=dev), torch.tensor(lp_list, dtype=torch.long, device=dev)]
    if Q_fin is not None:
        h_fin = (h_fin.float() @ Q_fin.float().T).to(engine.dtype)
    lg_p = F.linear(h_fin, engine.lm_head_weight).float().cpu()
    p_sum = score_variant_logits(lg_p, probes, tok)["summary"]

    replies: Dict[str, Any] = {}
    if run_socratic:
        eos_set = {int(engine.text_cfg.eos_token_id)}
        for ts in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(ts)
            if isinstance(tid, int) and tid >= 0:
                eos_set.add(tid)
        for pname, ptxt in QUICK_SOCRATIC_PROMPTS:
            pids = tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": ptxt}]), add_special_tokens=False)
            cache = DynamicCache(config=engine.text_cfg)
            cur_ids = torch.tensor([pids], dtype=torch.long, device=dev)
            cur_am = torch.ones((1, len(pids)), dtype=torch.long, device=dev)
            prev2: Optional[torch.Tensor] = None
            gen_ids: List[int] = []
            for _ in range(72 + 1):
                pe, idx_m, conv_m = engine._make_pos_and_masks(cur_ids, cur_am, cache)
                h = engine.embed_tokens(cur_ids).repeat(1, 1, engine.HC)
                T_c = int(cur_ids.shape[1])
                for L in range(R):
                    layer = engine.layers[L]
                    if L == 1 and engine.ple_absorber is not None:
                        h = h + engine.ple_absorber(cur_ids, h, engine.embed_tokens.weight, prev_two_ids=prev2).to(engine.dtype)
                    a_in, ha, ai = layer.attn_hyper_connection(h)
                    ao = (
                        layer.linear_attn(a_in, cache=cache, attention_mask=conv_m)
                        if layer.layer_type == "linear_attention"
                        else layer.self_attn(a_in, pe, attention_mask=idx_m, cache=cache)[0]
                    )
                    hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
                    m_in, hm, mi = layer.mlp_hyper_connection(hpa)
                    mf = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                    co = ops_gpu[L](mf, mf, F.linear(mf, layer.mlp.gate.weight))
                    h = hm + ((co + sh_o).view(1, T_c, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)
                h_last = engine.final_mixer(h[:, -1:, :])
                if Q_fin is not None:
                    h_last = (h_last.float() @ Q_fin.float().T).to(engine.dtype)
                nxt = int(F.linear(h_last, engine.lm_head_weight).float().argmax(dim=-1).item())
                if nxt in eos_set or len(gen_ids) >= 72:
                    break
                gen_ids.append(nxt)
                all_ids = pids + gen_ids
                prev2 = torch.tensor([[all_ids[-3] if len(all_ids) >= 3 else 0, all_ids[-2] if len(all_ids) >= 2 else 0]], dtype=torch.long, device=dev)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                cur_am = torch.ones((1, len(all_ids)), dtype=torch.long, device=dev)
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            replies[pname] = {"text": txt, "rep4": _rep4_score(txt)}

    ov, dd, cf, cs, tr = p_sum["overall_reasoning"], p_sum["deduction"], p_sum["counterfactual"], p_sum["code_state"], p_sum["trivia_trap"]
    mean_rep4 = round(sum(r["rep4"] for r in replies.values()) / max(len(replies), 1), 3) if replies else 0.0
    print(
        f"\n=== [{label}] ({time.time()-t0:.1f}s) REAS: ch={ov['choice_acc']:.3f} t1={ov['top1_acc']:.3f} p={ov['mean_prob']:.3f} m={ov['mean_margin']:+.2f} col={ov['top1_collapse_rate']:.2f}({ov['dominant_top1']}) "
        f"| DED(ch={dd['choice_acc']:.2f},t1={dd['top1_acc']:.2f},m={dd['mean_margin']:+.2f}) CF(t1={cf['top1_acc']:.2f},m={cf['mean_margin']:+.2f}) CS(t1={cs['top1_acc']:.2f},m={cs['mean_margin']:+.2f}) "
        f"| TRIV(t1={tr['top1_acc']:.2f},p={tr['mean_prob']:.4f}) | mean_rep4={mean_rep4:.3f} ===",
        flush=True,
    )
    for pn, rd in replies.items():
        print(f"  [{pn:12s} rep4={rd['rep4']:.2f}] {rd['text'].replace(chr(10), ' | ')[:210]}", flush=True)
    return {"probes": p_sum, "mean_rep4": mean_rep4, "replies": replies, "elapsed_s": round(time.time() - t0, 1)}


@torch.no_grad()
def run_causal_procrustes_alignment(
    engine: Any,
    ops_gpu: List[UniSwiGLUCoreOp],
    snap: Dict[str, Any],
    ids_cal: torch.Tensor,
    am_cal: torch.Tensor,
    lens_cal: List[int],
    skips_cal: List[int],
    ora_target_mode: str,     # "top8" or "super" (0-19:0.75, 20-39:1.25:1.28)
    align_layers: Set[int],
    lam_rel: float = 0.05,
    allow_scale: bool = False,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], torch.Tensor, Dict[str, Any]]:
    """Causally compute & install Rigid Plato's Key Orthogonal Procrustes `(M_a_fold, M_m_fold)` across layers + `Q_fin`!"""
    t0 = time.time()
    dev, R, D = engine.device, engine.R, engine.D
    B, T_seq = int(ids_cal.shape[0]), int(ids_cal.shape[1])
    bs = 32

    # Step 1: Precompute EXACT Teacher/Super-Teacher `(a_in_ora, m_in_ora, h_fin_ora)` on unmodified backbone!
    restore_foldable_weights(snap, ops_gpu)
    h_ora_buf = [
        engine.embed_tokens(ids_cal[i0 : min(i0 + bs, B)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        for i0 in range(0, B, bs)
    ]
    a_ora_by_L: Dict[int, torch.Tensor] = {}
    m_ora_by_L: Dict[int, torch.Tensor] = {}

    for L in range(R):
        layer = engine.layers[L]
        rw_f = layer.mlp.gate.weight.float().to(dev)
        chunks_L = dequant_chunks_any(engine.moe_nf4[L], dev)
        tp_L, mc_L = (-1.0, 0.0) if ora_target_mode == "top8" else ((0.75, 0.0) if L < 20 else (1.25, 1.28))
        mc_opt = mc_L if mc_L > 0.0 else None
        a_l, m_l = [], []

        # Calibrate smooth scale if super-teacher mode
        sc_L = 1.0
        for k, i0 in enumerate(range(0, B, bs)):
            i1 = min(i0 + bs, B)
            bs_k = i1 - i0
            bi, ba = ids_cal[i0:i1].to(dev), am_cal[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            ho = h_ora_buf[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                ho = ho + engine.ple_absorber(bi, ho, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(ho)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            if L in align_layers:
                for j in range(bs_k):
                    lp, sk = lens_cal[i0 + j], skips_cal[i0 + j]
                    if lp > sk:
                        a_l.append(a_in[j, sk:lp].to(torch.float16).cpu())
                        m_l.append(m_in[j, sk:lp].to(torch.float16).cpu())
            mf = m_in.reshape(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            vm = ba.bool().reshape(-1)
            if k == 0 and tp_L > 0.0:
                mv = mf[vm][:2048].float()
                yr_c = eval_true_top8_chunks(chunks_L, mv, rw_f)
                ys_c = eval_chunks_mode(chunks_L, mv, rw_f, "soft", tp_L, mc_opt, 1.0)
                sc_L = min(10.0, max(0.5, float(yr_c.pow(2).mean().sqrt().clamp_min(1e-6).item()) / float(ys_c.pow(2).mean().sqrt().clamp_min(1e-6).item())))
            co = torch.zeros((int(mf.shape[0]), D), dtype=torch.float32, device=dev)
            if bool(vm.any().item()):
                mv = mf[vm].float()
                co[vm] = eval_true_top8_chunks(chunks_L, mv, rw_f) if tp_L < 0.0 else eval_chunks_mode(chunks_L, mv, rw_f, "soft", tp_L, mc_opt, sc_L)
            h_ora_buf[k] = (hm + ((co.to(engine.dtype) + sh_o).view(bs_k, T_seq, D).unsqueeze(-2) * mi.unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
            del bi, ba, pe_b, idx_b, conv_b, ho, a_in, ha, ai, ao, hpa, m_in, hm, mi, mf, sh_o, co
        if L in align_layers:
            a_ora_by_L[L] = torch.cat(a_l, dim=0)
            m_ora_by_L[L] = torch.cat(m_l, dim=0)
        del chunks_L
        torch.cuda.empty_cache()

    # Final teacher h_fin
    hfin_o_l = []
    for k, i0 in enumerate(range(0, B, bs)):
        i1 = min(i0 + bs, B)
        hf = engine.final_mixer(h_ora_buf[k].to(dev, dtype=engine.dtype)).float()
        for j in range(i1 - i0):
            lp, sk = lens_cal[i0 + j], skips_cal[i0 + j]
            if lp > sk:
                hfin_o_l.append(hf[j, sk:lp].to(torch.float16).cpu())
    hfin_ora = torch.cat(hfin_o_l, dim=0)
    del h_ora_buf

    # Step 2: Causal RCM rollout solving & installing `(Ma_L, Mm_L)` sequentially at every `L in align_layers`!
    h_rcm_buf = [
        engine.embed_tokens(ids_cal[i0 : min(i0 + bs, B)].to(dev)).repeat(1, 1, engine.HC).to(torch.float16).cpu()
        for i0 in range(0, B, bs)
    ]
    Ma_dict: Dict[int, torch.Tensor] = {}
    Mm_dict: Dict[int, torch.Tensor] = {}
    cos_logs: List[Dict[str, Any]] = []

    for L in range(R):
        layer = engine.layers[L]
        # 2A. Collect `a_in_rcm` -> solve Rigid Procrustes `Ma_L` -> fold immediately into layer L's attention readers!
        if L in align_layers:
            a_r_l = []
            for k, i0 in enumerate(range(0, B, bs)):
                i1 = min(i0 + bs, B)
                bi = ids_cal[i0:i1].to(dev)
                hr = h_rcm_buf[k].to(dev, dtype=engine.dtype)
                if L == 1 and engine.ple_absorber is not None:
                    hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
                a_in, _, _ = layer.attn_hyper_connection(hr)
                for j in range(i1 - i0):
                    lp, sk = lens_cal[i0 + j], skips_cal[i0 + j]
                    if lp > sk:
                        a_r_l.append(a_in[j, sk:lp].to(torch.float16).cpu())
            a_rcm_L = torch.cat(a_r_l, dim=0)
            Ma_L, sa_L, cab, caa = solve_regularized_procrustes(a_ora_by_L[L].to(dev), a_rcm_L.to(dev), lam_rel=lam_rel, allow_scale=allow_scale)
            Ma_dict[L] = Ma_L.cpu()
            apply_fold_layer(L, snap, ops_gpu, Ma=Ma_L, Mm=None, dtype=engine.dtype)
            del a_rcm_L, a_ora_by_L[L]
        else:
            sa_L, cab, caa = 1.0, 1.0, 1.0

        # 2B. Run now-aligned Attention -> collect `m_in_rcm` -> solve Rigid Procrustes `Mm_L` -> fold into layer L's MLP readers & `op_L`!
        m_r_l, hm_list, mi_list, mf_list = [], [], [], []
        for k, i0 in enumerate(range(0, B, bs)):
            i1 = min(i0 + bs, B)
            bi, ba = ids_cal[i0:i1].to(dev), am_cal[i0:i1].to(dev)
            pe_b, idx_b, conv_b = engine._make_pos_and_masks(bi, ba, cache=None)
            hr = h_rcm_buf[k].to(dev, dtype=engine.dtype)
            if L == 1 and engine.ple_absorber is not None:
                hr = hr + engine.ple_absorber(bi, hr, engine.embed_tokens.weight).to(engine.dtype)
            a_in, ha, ai = layer.attn_hyper_connection(hr)
            ao = (
                layer.linear_attn(a_in, cache=None, attention_mask=conv_b)
                if layer.layer_type == "linear_attention"
                else layer.self_attn(a_in, pe_b, attention_mask=idx_b, cache=None)[0]
            )
            hpa = ha + (ao.unsqueeze(-2) * ai.unsqueeze(-1)).flatten(-2)
            m_in, hm, mi = layer.mlp_hyper_connection(hpa)
            hm_list.append(hm.to(torch.float16).cpu())
            mi_list.append(mi.to(torch.float16).cpu())
            mf_list.append(m_in.reshape(-1, D).to(torch.float16).cpu())
            if L in align_layers:
                for j in range(i1 - i0):
                    lp, sk = lens_cal[i0 + j], skips_cal[i0 + j]
                    if lp > sk:
                        m_r_l.append(m_in[j, sk:lp].to(torch.float16).cpu())
            del bi, ba, pe_b, idx_b, conv_b, hr, a_in, ha, ai, ao, hpa, m_in, hm, mi

        if L in align_layers:
            m_rcm_L = torch.cat(m_r_l, dim=0)
            Mm_L, sm_L, cmb, cma = solve_regularized_procrustes(m_ora_by_L[L].to(dev), m_rcm_L.to(dev), lam_rel=lam_rel, allow_scale=allow_scale)
            Mm_dict[L] = Mm_L.cpu()
            apply_fold_layer(L, snap, ops_gpu, Ma=None, Mm=Mm_L, dtype=engine.dtype)
            del m_rcm_L, m_ora_by_L[L]
            cos_logs.append({"L": L, "a_cos_b": cab, "a_cos_a": caa, "m_cos_b": cmb, "m_cos_a": cma, "sa": sa_L, "sm": sm_L})
            if L in (1, 9, 10, 19, 20, 29, 30, 39):
                print(f"    [Procrustes L{L:02d}] a_cos: {cab:.4f} -> {caa:.4f} (s={sa_L}) | m_cos: {cmb:.4f} -> {cma:.4f} (s={sm_L})", flush=True)

        # 2C. Advance `h_rcm_buf` through now-aligned MLP!
        for k, i0 in enumerate(range(0, B, bs)):
            bs_k = min(bs, B - i0)
            mf = mf_list[k].to(dev, dtype=engine.dtype)
            sh_r = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
            co = ops_gpu[L](mf, mf, F.linear(mf, layer.mlp.gate.weight)).to(engine.dtype)
            h_rcm_buf[k] = (hm_list[k].to(dev, dtype=engine.dtype) + ((co + sh_r).view(bs_k, T_seq, D).unsqueeze(-2) * mi_list[k].to(dev, dtype=engine.dtype).unsqueeze(-1)).flatten(-2)).to(torch.float16).cpu()
        del hm_list, mi_list, mf_list

    # Final readout rigid rotation `Q_fin`
    hfin_r_l = []
    for k, i0 in enumerate(range(0, B, bs)):
        i1 = min(i0 + bs, B)
        hf = engine.final_mixer(h_rcm_buf[k].to(dev, dtype=engine.dtype)).float()
        for j in range(i1 - i0):
            lp, sk = lens_cal[i0 + j], skips_cal[i0 + j]
            if lp > sk:
                hfin_r_l.append(hf[j, sk:lp].to(torch.float16).cpu())
    hfin_rcm = torch.cat(hfin_r_l, dim=0)
    Q_fin, sf, cfb, cfa = solve_regularized_procrustes(hfin_ora.to(dev), hfin_rcm.to(dev), lam_rel=lam_rel, allow_scale=False)
    print(f"    [Procrustes FINAL] h_fin_cos: {cfb:.4f} -> {cfa:.4f} (total align {time.time()-t0:.1f}s)", flush=True)
    del h_rcm_buf, hfin_ora, hfin_rcm
    return Ma_dict, Mm_dict, Q_fin.cpu(), {"final_cos_before": cfb, "final_cos_after": cfa, "layers": cos_logs}


def run_smoke_test() -> None:
    set_exact_det_autograd()
    torch.manual_seed(21)
    N, D = 512, 64
    # Create an exact random orthogonal rotation Q_true + verify exact recovery & OOD identity preservation!
    Q_true, _ = torch.linalg.qr(torch.randn(D, D))
    X_r = torch.randn(N, D)
    X_o = X_r @ Q_true.T  # X_o = (Q_true X_r^T)^T
    M, sc, cb, ca = solve_regularized_procrustes(X_o, X_r, lam_rel=1e-4, allow_scale=False)
    ortho_err = float((M.T @ M - torch.eye(D)).abs().max().item())
    assert ortho_err < 1e-5, f"Not orthogonal: {ortho_err}"
    assert ca > 0.999, f"Alignment failed: {cb} -> {ca}"
    # Verify exact right-fold weight equivalence: F.linear(x, W @ M) == F.linear(x @ M^T, W)
    W = torch.randn(32, D)
    y1 = F.linear(X_r, W @ M)
    y2 = F.linear(X_r @ M.T, W)
    fold_err = float((y1 - y2).abs().max().item())
    assert fold_err < 1e-4, f"Fold parity mismatch: {fold_err}"
    print(f"[zt_iter21b SMOKE PASS] ortho_err={ortho_err:.1e} | cos: {cb:.4f} -> {ca:.4f} | fold_err={fold_err:.1e} OK!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/zt_out")
    ap.add_argument("--base_ckpt", type=str, default="/content/zt_out/rcm_zt_iter15b_ep_superteacher_240seq_40L_40L.safetensors")
    ap.add_argument("--r4_front_ckpt", type=str, default="/content/zt_out/zt_iter17a_best_L00_09_ops.safetensors")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    set_exact_det_autograd()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine_adaptive(cache_dir=Path(args.cache_dir), force_streaming=True)
    R, D, dev = engine.R, engine.D, engine.device
    tok = engine.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else int(engine.text_cfg.eos_token_id)

    # Load pristine `15B` Pure-EP ops (`o_proj=OFF, sh_down=OFF`) + optionally `17A R4` front-10 ops!
    base_ops_cpu, _ = load_rcm_core_file(Path(args.base_ckpt), dtype=engine.dtype)
    ops_15b = [op.to(dev).eval() for op in base_ops_cpu]
    ops_r4 = [op for op in ops_15b]
    if Path(args.r4_front_ckpt).exists():
        sd_r4 = load_safetensors(str(args.r4_front_ckpt), device="cpu")
        for L in range(10):
            pfx = f"L{L:02d}."
            ops_r4[L] = UniSwiGLUCoreOp(
                w0=sd_r4[pfx + "us_w0"].to(dev, dtype=engine.dtype),
                g_mat=sd_r4[pfx + "us_g_mat"].to(dev, dtype=engine.dtype),
                u_mat=sd_r4[pfx + "us_u_mat"].to(dev, dtype=engine.dtype),
                d_mat=sd_r4[pfx + "us_d_mat"].to(dev, dtype=engine.dtype),
                r_mat=sd_r4[pfx + "us_r_mat"].to(dev, dtype=engine.dtype),
                p_bar=sd_r4[pfx + "us_p_bar"].float().to(dev),
                c_route=sd_r4[pfx + "us_c_route"].float().to(dev),
                inv_pc_rms=float(sd_r4[pfx + "us_inv_pc_rms"].item()),
                chart_temp=float(sd_r4[pfx + "us_chart_temp"].item()),
                mirror_cap=float(sd_r4[pfx + "us_mirror_cap"].item()),
                out_scale=float(sd_r4[pfx + "us_out_scale"].item()),
            ).eval()
        print(f"[zt_iter21b] Loaded R4 front-10 ops from {args.r4_front_ckpt}!", flush=True)

    # Precompute 26 probes
    probes = build_microscope_probes()
    p_toks = [tok.encode(format_qwen4_chat(tok, [{"role": "user", "content": pr["prompt"]}]), add_special_tokens=False) for pr in probes]
    Bp, Tp = len(p_toks), max(len(s) for s in p_toks)
    ids_p = torch.full((Bp, Tp), pad_id, dtype=torch.long, device=dev)
    am_p = torch.zeros((Bp, Tp), dtype=torch.long, device=dev)
    lp_list = []
    for i, s in enumerate(p_toks):
        ids_p[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am_p[i, : len(s)] = 1
        lp_list.append(len(s) - 1)

    # Calibration set A: `96` CleanAsst ChatWrap sequences (~8,500 tokens -> fast 60s alignment!)
    ds_cw = build_chatwrap_token_dataset(tok, pad_id, asst_cache=ASST_FP_V4_CACHE, extra_asst_caches=[ASST_FP_CACHE], max_len=128)
    n_c = min(96, int(ds_cw["n_tr_seqs"]))
    st = max(1, int(ds_cw["n_tr_seqs"]) // n_c)
    c_idx = list(range(0, int(ds_cw["n_tr_seqs"]), st))[:n_c]
    ids_cw, am_cw = ds_cw["ids"][c_idx], ds_cw["am"][c_idx]
    lens_cw = [ds_cw["lens"][i] for i in c_idx]
    skips_cw = [ds_cw["skips"][i] for i in c_idx]

    # Calibration set B: `128` 100% ZERO-DREAMING `G1 + G2` Full-Vocab Weight-Graph sequences!
    ids_g1, am_g1, lens_g1, skips_g1 = build_zero_dream_weight_graph_tokens(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, engine.V, n_seqs=64, seq_len=64, chat_frame=False, seed=19
    )
    ids_g2, am_g2, lens_g2, skips_g2 = build_zero_dream_weight_graph_tokens(
        engine.embed_tokens.weight.data, engine.lm_head_weight.data, tok, engine.V, n_seqs=64, seq_len=64, chat_frame=True, seed=23
    )
    ids_zd = torch.cat([ids_g1, ids_g2], dim=0)
    am_zd = torch.cat([am_g1, am_g2], dim=0)
    lens_zd = lens_g1 + lens_g2
    skips_zd = skips_g1 + skips_g2

    results: Dict[str, Any] = {}
    snap_15b = snapshot_foldable_weights(engine, ops_15b)

    # P0: Baseline `15B Pure EP`
    results["P0_15B_Baseline"] = eval_full40_probes_and_socratic(engine, ops_15b, probes, ids_p, am_p, lp_list, "P0_15B_Baseline", run_socratic=True)

    # P1: Block-Boundary ONLY (`L10, L20, L30`) Rigid Orthogonal Procrustes (`lam=0.05, s=1.0`) vs Super-Teacher!
    Ma1, Mm1, Qf1, log1 = run_causal_procrustes_alignment(
        engine, ops_15b, snap_15b, ids_cw, am_cw, lens_cw, skips_cw, "super", {10, 20, 30}, lam_rel=0.05, allow_scale=False
    )
    results["P1_15B_BlockBounds_10_20_30"] = {
        "align_log": log1,
        "eval": eval_full40_probes_and_socratic(engine, ops_15b, probes, ids_p, am_p, lp_list, "P1_15B_BlockBounds_10_20_30", run_socratic=True),
    }

    # P2: ALL 40 Layers (`L1..39`) Rigid Orthogonal Procrustes (`lam=0.05, s=1.0`, `Q^T Q == I`) vs Super-Teacher!
    Ma2, Mm2, Qf2, log2 = run_causal_procrustes_alignment(
        engine, ops_15b, snap_15b, ids_cw, am_cw, lens_cw, skips_cw, "super", set(range(1, 40)), lam_rel=0.05, allow_scale=False
    )
    results["P2_15B_All40_Rigid_Super"] = {
        "align_log": log2,
        "eval": eval_full40_probes_and_socratic(engine, ops_15b, probes, ids_p, am_p, lp_list, "P2_15B_All40_Rigid_Super", run_socratic=True),
        "eval_plus_Qfin": eval_full40_probes_and_socratic(engine, ops_15b, probes, ids_p, am_p, lp_list, "P2_15B_All40_Rigid_Super+Qfin", Q_fin=Qf2, run_socratic=False),
    }

    # P3: ALL 40 Layers (`L1..39`) Rigid Procrustes + 1 Global Scale (`lam=0.01, s=True`) vs Top-8 Teacher!
    Ma3, Mm3, Qf3, log3 = run_causal_procrustes_alignment(
        engine, ops_15b, snap_15b, ids_cw, am_cw, lens_cw, skips_cw, "top8", set(range(1, 40)), lam_rel=0.01, allow_scale=True
    )
    results["P3_15B_All40_Scaled_Top8"] = {
        "align_log": log3,
        "eval": eval_full40_probes_and_socratic(engine, ops_15b, probes, ids_p, am_p, lp_list, "P3_15B_All40_Scaled_Top8", run_socratic=True),
    }

    # P4: ALL 40 Layers (`L1..39`) 100% ZERO-DREAMING `G1+G2` Full-Vocab Rigid Procrustes (`0` dreams, `0` human data!)
    Ma4, Mm4, Qf4, log4 = run_causal_procrustes_alignment(
        engine, ops_15b, snap_15b, ids_zd, am_zd, lens_zd, skips_zd, "super", set(range(1, 40)), lam_rel=0.05, allow_scale=False
    )
    results["P4_15B_All40_ZeroDream_G1G2"] = {
        "align_log": log4,
        "eval": eval_full40_probes_and_socratic(engine, ops_15b, probes, ids_p, am_p, lp_list, "P4_15B_All40_ZeroDream_G1G2", run_socratic=True),
    }

    # Restore pristine backbone before testing R4 (44.4% baseline)!
    restore_foldable_weights(snap_15b, ops_15b)
    snap_r4 = snapshot_foldable_weights(engine, ops_r4)
    results["P5a_R4_17A_Baseline"] = eval_full40_probes_and_socratic(engine, ops_r4, probes, ids_p, am_p, lp_list, "P5a_R4_17A_Baseline", run_socratic=False)
    Ma5, Mm5, Qf5, log5 = run_causal_procrustes_alignment(
        engine, ops_r4, snap_r4, ids_cw, am_cw, lens_cw, skips_cw, "super", set(range(1, 40)), lam_rel=0.05, allow_scale=False
    )
    results["P5b_R4_17A_All40_Rigid_Super"] = {
        "align_log": log5,
        "eval": eval_full40_probes_and_socratic(engine, ops_r4, probes, ids_p, am_p, lp_list, "P5b_R4_17A_All40_Rigid_Super", run_socratic=True),
        "eval_plus_Qfin": eval_full40_probes_and_socratic(engine, ops_r4, probes, ids_p, am_p, lp_list, "P5b_R4_17A_All40_Rigid_Super+Qfin", Q_fin=Qf5, run_socratic=False),
    }

    out_p = out_dir / "zt_iter21b_platos_key_procrustes_xray.json"
    _atomic_json_save(
        {
            "phase": "zt_iter21b_platos_key_procrustes_xray",
            "external_datasets_used": 0,
            "extra_params": 0,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "results": results,
        },
        out_p,
    )
    print(f"\n[zt_iter21b] COMPLETE in {(time.time()-t0)/60:.2f} min -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
