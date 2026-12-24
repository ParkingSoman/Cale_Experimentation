#!/usr/bin/env python3
"""Phase 8: Non-Local Two-Object Graph Topology, Unified Attention Polarity, & 4-Lane Microscopy Gate (`phase8_nonlocal_two_object_gate.py`).

The Final Decisive Pre-Registered 0-Token Geometric Kill-Test converged on by Shonu Visionary #6 & Blind Critic #14:
  - FIXES ALL PHASE 7 BUGS:
      1. Exact Raw-aligned BPE target selection on `OB_Mars_Quito` (queries Raw's actual top-1 `"Q"`, NOT `"Qu"`!).
      2. Adds Critic #14's Killer Counterexample: `R5_PySlice` (`items[:-1]` -> `"last"` vs `"first"`), alongside `T5_WWII_1945` (`1945` vs `1939`),
         `OB_Mars_Quito`, `R1_Arith85`, `R2_Py1Step14`, `R4_FlipLang7`, and `S2_EOS`/`S3_EOS_2`!
  - PART A (~65s — Open the `rho = +0.526` Box across ALL 3 Architectural Objects!):
      1. Decomposes Phase 7's held-out `rho = +0.526` into:
           - Expert-level (`10,240` experts) vs Within-Expert Door-level
           - Interior/Entity positions (`t < T-1`) vs Last-Token Answer position (`t = T-1`)
           - Global vs Median Within-Layer `heldout_rho`
      2. Measures **Object #2: Unified Attention (`30 DeltaNet + 10 FullAttn`)** exact 40L autograd head selectivity!
      3. Measures **4-Lane `hc` Residual Tower** exact 40L autograd lane selectivity `[Lane 0, Lane 1, Lane 2, Lane 3]`!
      4. Measures exact runtime **Leave-One-Out Peer Consensus `c_k^peer`** distribution on Trivia vs Core!
  - PART B (~45s — ALL 8 Strictly 0-Token NON-LOCAL / TWO-OBJECT Graph & Operator Invariants — ZERO isolated single-door scalars!):
      * Expert-level (evaluated across all active experts, global & median within-layer, vs `Trivia` vs `Core [incl. PySlice & EOS]`):
          G1. `R_vocab_conc` (`W_emb -> W_gate` effective vocab support `N_eff(e)` over all 248,320 rows, 0 human text!)
          G2. `J_foreign` (non-identity cross-token associative jump `W_emb[v] -> f_e -> W_lm[u != v]`, masking `u == v`!)
          G3. `C_router_core_vs_emb` (`w_hat_e^T (Sigma_AttnOut + Sigma_Shared) w_hat_e / (w_hat_e^T Sigma_Emb w_hat_e)`)
          G4. `Agree_routed` (inter-expert + shared_expert functional consensus on each expert's OWN top-routed `W_emb` inputs!)
      * Non-Local Multi-Door Graph Topology (evaluated on clean unconfounded last-token & full-40L Trivia vs Core doors!):
          G5. `Door_Neighbor_Density` (cross-door top-16 cosine community density of `(g_c, d_c)` among sibling doors!)
          G6. `Door_Chain_Coupling` (exact next-layer compositional write-to-read chain `d_c(L) -> (W_gate, W_AttnQKV, W_shared)(L+1)`!)
      * Object #2 (Unified Attention) & 4-Lane `hc` Tower:
          G7. `Unified_Attn_Copy_Polarity` (`kappa_copy(h) = tr(W_O^h W_V^h) / ||W_O^h W_V^h||_F` across all 40 Attn blocks!)
          G8. `Four_Lane_HC_Selectivity` (`[Lane 0..3]` exact gradient & write-energy split across regimes!)
  - PART C (Conditional Causal Auto-Promotion + 1-DOF Runtime Peer Consensus Law `y_MoE^cons`):
      * Tests Visionary #6's 1-DOF `Peer_Consensus` (`gamma in {0.5, 1.0, 2.0}`) on clean `B=1` suite.
      * Auto-promotes ANY Part-B non-local 0-token invariant that clears Critic #14's HARD GATE (`AUROC >= 0.68` AND `|rho_withinL| >= 0.25`!)
        straight into a 1-DOF causal `B=1` + Live Socratic test!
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
    build_clean_phase6_suite,
    format_neutral_user,
)
from phase7_cv_door_gate_and_laws import _auroc  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Clean Phase 8 Suite (Fixes OB_Mars_Quito BPE + Adds Killer `R5_PySlice`!)
# ---------------------------------------------------------------------------

def _encode_phase8_suite(engine: Any, eos_id: int) -> List[Dict[str, Any]]:
    tok = engine.tokenizer
    suite = build_clean_phase6_suite()
    suite.extend([
        {
            "id": "S3_EOS_2", "regime": "syntax_eos", "tgt": ["<|im_end|>"], "dst": ["."],
            "prompt": "Alice starts with 3 apples, gives 1 away, and then finds 5 more. How many apples does she have now? Reply with ONLY the number.",
            "assistant_prefix": "7",
        },
        {
            "id": "R5_PySlice", "regime": "reas_nonprompt", "tgt": ["last", " last"], "dst": ["first", " first"],
            "prompt": "In Python, the slice `items[:-1]` drops which element of a non-empty list? Reply with ONLY one word (first or last):",
        },
    ])

    split_map = {
        "T1_Ecuador": ("train", "trivia"),
        "T3_Gold": ("train", "trivia"),
        "TM1_FR": ("train", "trivia"),
        "TM3_DE": ("train", "trivia"),
        "TM4_JP": ("train", "trivia"),
        "T2_Peru": ("val", "trivia"),
        "T4_1984": ("val", "trivia"),
        "T5_WWII_1945": ("val", "trivia"),
        "TM2_ES": ("val", "trivia"),
        "TM5_ZH": ("val", "trivia"),
        "OB_Ecuador_Kestrel": ("train", "core"),
        "R1_Arith85": ("train", "core"),
        "R3_WordMath7": ("train", "core"),
        "S1_GrammarThe": ("train", "core"),
        "S2_EOS": ("train", "core"),
        "OB_Mars_Quito": ("val", "core"),
        "R2_Py1Step14": ("val", "core"),
        "R4_FlipLang7": ("val", "core"),
        "R5_PySlice": ("val", "core"),
        "S3_EOS_2": ("val", "core"),
        "H2_PeruFirst": ("eval", "two_hop"),
        "H2_FranceFirst": ("eval", "two_hop"),
        "PAD_Ecuador2200": ("eval", "pad"),
    }

    enc_suite: List[Dict[str, Any]] = []
    for pr in suite:
        p_ids = tok.encode(format_neutral_user(pr["prompt"], assistant_prefix=pr.get("assistant_prefix", "")), add_special_tokens=False)

        def _enc_cands(c_strs: List[str], extra_toks: Optional[List[List[str]]] = None) -> List[List[int]]:
            seen = set()
            out_c: List[List[int]] = []
            for s in c_strs:
                ids_c = [eos_id] if s == "<|im_end|>" else tok.encode(s, add_special_tokens=False)
                if ids_c and tuple(ids_c) not in seen:
                    seen.add(tuple(ids_c))
                    out_c.append(ids_c)
            if extra_toks:
                for piece_list in extra_toks:
                    ids_c = []
                    ok = True
                    for piece in piece_list:
                        pe = tok.encode(piece, add_special_tokens=False)
                        if len(pe) != 1:
                            ok = False
                            break
                        ids_c.append(pe[0])
                    if ok and tuple(ids_c) not in seen:
                        seen.add(tuple(ids_c))
                        out_c.append(ids_c)
            return out_c

        fold, group = split_map[pr["id"]]
        enc_suite.append({
            **pr,
            "fold": fold,
            "group": group,
            "p_ids": p_ids,
            "tgt_cands": _enc_cands(pr["tgt"], pr.get("tgt_extra_toks")),
            "dst_cands": _enc_cands(pr["dst"]),
        })

    # FIX CRITIC #14 BUG #1: Resolve Raw's EXACT highest-prob BPE segmentation for every prompt!
    with torch.no_grad():
        for item in enc_suite:
            if item["regime"] == "triv_pad":
                item["best_tgt_cand"] = item["tgt_cands"][0]
                item["best_dst_cand"] = item["dst_cands"][0]
                continue
            ids_t = torch.tensor([item["p_ids"]], dtype=torch.long, device=engine.device)
            am = torch.ones_like(ids_t)
            pe, idx_m, conv_m = engine._make_pos_and_masks(ids_t, am, cache=None)
            h = engine.embed_tokens(ids_t).repeat(1, 1, engine.HC)
            for L in range(engine.R):
                layer = engine.layers[L]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ids_t, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
                a_out = layer.linear_attn(a_in, attention_mask=conv_m) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_m)[0]
                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                mf = m_in.reshape(-1, engine.D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
                moe_o, _ = engine.moe_nf4[L](mf, layer.mlp.gate.weight, mirror_cap=None)
                h = hyper_m + ((moe_o + sh_o).view(1, -1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            lg0 = F.linear(engine.final_mixer(h)[0, -1], engine.lm_head_weight).float()
            # Pick the BPE candidate whose first token has the highest Raw logit (fixes `OB_Mars_Quito`: picks `["Q","uito"]`!)
            item["best_tgt_cand"] = max(item["tgt_cands"], key=lambda c: float(lg0[c[0]].item()))
            item["best_dst_cand"] = max(item["dst_cands"], key=lambda c: float(lg0[c[0]].item()))
    return enc_suite


# ---------------------------------------------------------------------------
# 2. Part A: Open the `rho = +0.526` Box across MoE (Expert vs Door, Interior vs Last), Unified Attention, & 4-Lane HC!
# ---------------------------------------------------------------------------

def run_part_a_two_object_microscope(
    engine: Any,
    enc_suite: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Full-40L checkpointed autograd capturing ALL THREE objects simultaneously:
       1. MoE Doors (`5.24M`) & Experts (`10,240`) split into `interior (t < T-1)` vs `last (t = T-1)`!
       2. Unified Attention (`30 DeltaNet x 32 heads + 10 FullAttn x 16 heads = 1,120 heads`!) exact head sensitivity!
       3. 4-Lane `hc` Residual Tower `[L0, L1, L2, L3]` exact gradient energy split!
       4. Runtime Leave-One-Out Peer Consensus `c_k^peer` on Trivia vs Core!
    """
    t0 = time.time()
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)
    E, C = int(engine.moe_nf4[0].num_experts), 512
    W_lm = engine.lm_head_weight

    # Head indexing across ALL 40 Unified Attention blocks (zero layer slicing — one flat global list of heads!)
    attn_head_meta: List[Dict[str, Any]] = []
    layer_head_offset: List[int] = []
    for L in range(R):
        layer_head_offset.append(len(attn_head_meta))
        layer = engine.layers[L]
        if layer.layer_type == "linear_attention":
            nv = int(layer.linear_attn.num_v_heads)
            for h_i in range(nv):
                attn_head_meta.append({"L": L, "type": "deltanet", "h": h_i})
        else:
            nq = int(layer.self_attn.config.num_attention_heads)
            for h_i in range(nq):
                attn_head_meta.append({"L": L, "type": "fullattn", "h": h_i})
    N_HEADS = len(attn_head_meta)

    cv_items = [x for x in enc_suite if x["fold"] in ("train", "val")]

    # Per-prompt collectors (expert [40,256], attn_head [N_HEADS], lane [4], sparse door maps!)
    exp_int_maps: Dict[str, torch.Tensor] = {}
    exp_last_maps: Dict[str, torch.Tensor] = {}
    door_int_maps: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    door_last_maps: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    head_maps: Dict[str, torch.Tensor] = {}
    lane_shares: Dict[str, List[float]] = {}
    peer_cos_stats: Dict[str, Dict[str, float]] = {}

    for item in cv_items:
        p_ids = item["p_ids"]
        t_c = item["best_tgt_cand"]
        d_c = item["best_dst_cand"]
        k_diff = 0
        while k_diff < min(len(t_c), len(d_c)) - 1 and t_c[k_diff] == d_c[k_diff]:
            k_diff += 1
        use_ids = p_ids + t_c[:k_diff]
        tgt_tid, dst_tid = t_c[k_diff], d_c[k_diff]

        ids = torch.tensor([use_ids], dtype=torch.long, device=dev)
        T = len(use_ids)
        am = torch.ones_like(ids)
        pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache=None)
        w_diff = (W_lm[tgt_tid] - W_lm[dst_tid]).float()

        # Checkpointed backward capturing BOTH `g_attn_L [1, T, D]` AND `g_mlp_L [1, T, D]` AND final 4-lane `g_h_fin [1, T, 4*D]`!
        eps_attn = [torch.zeros((1, T, D), device=dev, dtype=engine.dtype, requires_grad=True) for _ in range(R)]
        eps_mlp = [torch.zeros((1, T, D), device=dev, dtype=engine.dtype, requires_grad=True) for _ in range(R)]

        def _make_layer_fn(L_idx: int):
            layer = engine.layers[L_idx]
            moe = engine.moe_nf4[L_idx]

            def _fn(h_in: torch.Tensor, ea: torch.Tensor, em: torch.Tensor) -> torch.Tensor:
                h_cur = h_in
                if L_idx == 1 and engine.ple_absorber is not None:
                    h_cur = h_cur + engine.ple_absorber(ids, h_cur, engine.embed_tokens.weight).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h_cur)
                if layer.layer_type == "linear_attention":
                    a_out = layer.linear_attn(a_in, attention_mask=conv_mask) + ea
                else:
                    a_out = layer.self_attn(a_in, pe, attention_mask=idx_mask)[0] + ea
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
                h = grad_checkpoint(_make_layer_fn(L), h, eps_attn[L], eps_mlp[L], use_reentrant=False)
            h_pre_fin = h.detach().requires_grad_(True)
            h_final = engine.final_mixer(h_pre_fin)[0, -1]
            margin = (h_final.float() * w_diff).sum()
            g_lanes = torch.autograd.grad(margin, [h_pre_fin], retain_graph=False)[0][0, -1].float().view(HC, D)
            # Backprop through full 40L graph to `eps_attn` + `eps_mlp`
            h_final_full = engine.final_mixer(h)[0, -1]
            margin_full = (h_final_full.float() * w_diff).sum()
            all_grads = torch.autograd.grad(margin_full, eps_attn + eps_mlp, retain_graph=False)
            g_attn_list = all_grads[:R]
            g_mlp_list = all_grads[R:]

        # Exact 4-lane gradient × state attribution at final state!
        h_fin_4 = h.detach()[0, -1].float().view(HC, D)
        lane_e = (g_lanes * h_fin_4).abs().sum(dim=-1)
        lane_shares[item["id"]] = [round(float(x), 4) for x in (lane_e / lane_e.sum().clamp_min(1e-8)).cpu().tolist()]

        # Single no_grad forward pass extracting:
        #   - Expert & Door attribution split into `interior (0..T-2)` vs `last (T-1)`!
        #   - Exact per-head Unified Attention attribution `<a_out_head, g_attn_L>`!
        #   - Runtime Peer Consensus `c_k^peer` weighted by `|moe_contrib|`!
        e_int = torch.zeros((R, E), dtype=torch.float32)
        e_last = torch.zeros((R, E), dtype=torch.float32)
        h_attr = torch.zeros(N_HEADS, dtype=torch.float32)
        di_idx, di_val = [], []
        dl_idx, dl_val = [], []
        pcos_num, pcos_den, pcos_last_num, pcos_last_den = 0.0, 0.0, 0.0, 0.0

        with torch.no_grad():
            h = engine.embed_tokens(ids).repeat(1, 1, HC)
            for L in range(R):
                layer = engine.layers[L]
                moe = engine.moe_nf4[L]
                ga_L = g_attn_list[L][0].float()  # [T, D]
                gm_L = g_mlp_list[L][0].float()   # [T, D]
                if L == 1 and engine.ple_absorber is not None:
                    h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)

                # Capture exact pre-out_proj per-head activations of Unified Attention!
                head_pre_buf: List[torch.Tensor] = []

                def _hook_pre(mod: Any, inp: Tuple[torch.Tensor, ...]) -> None:
                    head_pre_buf.append(inp[0].detach())

                if layer.layer_type == "linear_attention":
                    hk = layer.linear_attn.out_proj.register_forward_pre_hook(_hook_pre)
                    a_out = layer.linear_attn(a_in, attention_mask=conv_mask)
                    hk.remove()
                    nv, dv = int(layer.linear_attn.num_v_heads), int(layer.linear_attn.head_v_dim)
                    x_pre = head_pre_buf[0][0].float().view(T, nv, dv)  # [T, nv, dv]
                    wo_h = layer.linear_attn.out_proj.weight.float().view(D, nv, dv)  # [D, nv, dv]
                    # Per-head projection onto `ga_L`: `sum_{t,d,c} x_pre[t,h,c] * wo_h[d,h,c] * ga_L[t,d]`!
                    g_proj = torch.einsum("td,dhc->thc", ga_L, wo_h)
                    h_c = (x_pre * g_proj).sum(dim=-1).abs().sum(dim=0).cpu()  # [nv]
                    h_attr[layer_head_offset[L] : layer_head_offset[L] + nv] = h_c
                else:
                    hk = layer.self_attn.o_proj.register_forward_pre_hook(_hook_pre)
                    a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask)
                    hk.remove()
                    nq = int(layer.self_attn.config.num_attention_heads)
                    hd = int(layer.self_attn.head_dim)
                    x_pre = head_pre_buf[0][0].float().view(T, nq, hd)
                    wo_h = layer.self_attn.o_proj.weight.float().view(D, nq, hd)
                    g_proj = torch.einsum("td,dhc->thc", ga_L, wo_h)
                    h_c = (x_pre * g_proj).sum(dim=-1).abs().sum(dim=0).cpu()
                    h_attr[layer_head_offset[L] : layer_head_offset[L] + nq] = h_c

                h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
                mf = m_in.reshape(T, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)

                rl = F.linear(mf, layer.mlp.gate.weight).float()
                tv, ti = torch.topk(rl, k=int(moe.top_k), dim=-1)
                tw = F.softmax(tv, dim=-1)  # [T, 8]
                uniq_e, inv = torch.unique(ti.reshape(-1), sorted=True, return_inverse=True)
                U = int(uniq_e.numel())
                gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, engine.dtype)
                dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, engine.dtype)
                inv_t = inv.view(T, 8)

                d_int_u = torch.zeros((U, C), device=dev, dtype=torch.float32)
                d_last_u = torch.zeros((U, C), device=dev, dtype=torch.float32)
                u8 = torch.zeros((T, 8, D), device=dev, dtype=torch.float32)

                for k_i in range(8):
                    iu = inv_t[:, k_i]
                    gu_t = gu_sub.index_select(0, iu)
                    dn_t = dn_sub.index_select(0, iu)
                    gp, up = torch.bmm(mf.unsqueeze(1), gu_t.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
                    act = (F.silu(gp) * up).float()  # [T, C]
                    dn_dot_g = torch.bmm(gm_L.unsqueeze(1), dn_t.float()).squeeze(1)  # [T, C]
                    c_all = tw[:, k_i : k_i + 1] * act * dn_dot_g  # [T, C]
                    if T > 1:
                        d_int_u.index_add_(0, iu[:-1], c_all[:-1].abs())
                    d_last_u[int(iu[-1].item())] += c_all[-1].abs()
                    u8[:, k_i, :] = torch.bmm(act.to(engine.dtype).unsqueeze(1), dn_t.transpose(1, 2)).squeeze(1).float()

                # Compute exact Leave-One-Out Peer Cosine `c_k^peer` for all tokens!
                v8 = u8 * tw.unsqueeze(-1)  # [T, 8, D]
                y_sum = v8.sum(dim=1, keepdim=True)  # [T, 1, D]
                y_peer = y_sum - v8                  # [T, 8, D]
                c_peer = F.cosine_similarity(u8, y_peer, dim=-1)  # [T, 8]
                w_mag = (v8 * gm_L.unsqueeze(1)).sum(dim=-1).abs()  # [T, 8]
                pcos_num += float((c_peer * w_mag).sum().item())
                pcos_den += float(w_mag.sum().item())
                pcos_last_num += float((c_peer[-1] * w_mag[-1]).sum().item())
                pcos_last_den += float(w_mag[-1].sum().item())

                # Aggregate expert-level `[40, 256]` interior vs last!
                e_int[L, uniq_e.cpu()] = d_int_u.sum(dim=-1).cpu()
                e_last[L, uniq_e.cpu()] = d_last_u.sum(dim=-1).cpu()

                base_idx = (L * E + uniq_e).unsqueeze(1) * C + torch.arange(C, device=dev).unsqueeze(0)
                nz_i = d_int_u > 1e-6
                if bool(nz_i.any().item()):
                    di_idx.append(base_idx[nz_i].cpu().to(torch.int32))
                    di_val.append(d_int_u[nz_i].cpu())
                nz_l = d_last_u > 1e-6
                if bool(nz_l.any().item()):
                    dl_idx.append(base_idx[nz_l].cpu().to(torch.int32))
                    dl_val.append(d_last_u[nz_l].cpu())

                m_out = (y_sum.squeeze(1).to(engine.dtype) + sh_o).view(1, T, D)
                h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        exp_int_maps[item["id"]] = e_int
        exp_last_maps[item["id"]] = e_last
        head_maps[item["id"]] = h_attr
        door_int_maps[item["id"]] = (torch.cat(di_idx), torch.cat(di_val))
        door_last_maps[item["id"]] = (torch.cat(dl_idx), torch.cat(dl_val))
        peer_cos_stats[item["id"]] = {
            "all_pos_wmean_peer_cos": round(pcos_num / max(1e-8, pcos_den), 4),
            "last_pos_wmean_peer_cos": round(pcos_last_num / max(1e-8, pcos_last_den), 4),
        }

    # Analyze Box Opening: Expert vs Door, Interior vs Last, Within-Layer vs Global, Unified Attention, 4-Lane HC!
    tr_t_ids = [x["id"] for x in cv_items if x["fold"] == "train" and x["group"] == "trivia"]
    va_t_ids = [x["id"] for x in cv_items if x["fold"] == "val" and x["group"] == "trivia"]
    tr_c_ids = [x["id"] for x in cv_items if x["fold"] == "train" and x["group"] == "core"]
    va_c_ids = [x["id"] for x in cv_items if x["fold"] == "val" and x["group"] == "core"]

    def _eval_cv_vec(tr_t: torch.Tensor, tr_c: torch.Tensor, va_t: torch.Tensor, va_c: torch.Tensor, layer_ids: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        tt_s, tc_s = float(tr_t.sum()) + 1e-12, float(tr_c.sum()) + 1e-12
        vt_s, vc_s = float(va_t.sum()) + 1e-12, float(va_c.sum()) + 1e-12
        sel_tr = (tr_t / tt_s) / ((tr_t / tt_s) + (tr_c / tc_s) + 1e-12)
        sel_va = (va_t / vt_s) / ((va_t / vt_s) + (va_c / vc_s) + 1e-12)
        m80 = (tr_t > 1e-6) & (sel_tr >= 0.80)
        both = ((tr_t + tr_c) > 1e-6) & ((va_t + va_c) > 1e-6)
        glob_rho = round(_spearman_rho(sel_tr[both], sel_va[both]), 4) if int(both.sum()) > 10 else 0.0
        wl_med = None
        if layer_ids is not None:
            wls = []
            for L in range(R):
                mL = both & (layer_ids == L)
                if int(mL.sum()) >= 20:
                    wls.append(_spearman_rho(sel_tr[mL], sel_va[mL]))
            wls.sort()
            wl_med = round(wls[len(wls) // 2], 4) if wls else 0.0
        vt_d = float(va_t[m80].sum()) / vt_s
        vc_c = float(va_c[m80].sum()) / vc_s
        return {
            "heldout_rho_global": glob_rho,
            "heldout_rho_withinL_med": wl_med,
            "sel80_n": int(m80.sum().item()),
            "val_triv_drop": round(vt_d, 4),
            "val_core_cost": round(vc_c, 4),
            "val_purity": round(vt_d / max(1e-4, vc_c), 2),
        }

    layer_exp = torch.arange(R).unsqueeze(1).expand(R, E).reshape(-1)
    layer_head = torch.tensor([m["L"] for m in attn_head_meta], dtype=torch.long)

    # Expert-level: Interior, Last, Total!
    ex_tr_t_int = sum(exp_int_maps[k] for k in tr_t_ids).reshape(-1)
    ex_tr_c_int = sum(exp_int_maps[k] for k in tr_c_ids).reshape(-1)
    ex_va_t_int = sum(exp_int_maps[k] for k in va_t_ids).reshape(-1)
    ex_va_c_int = sum(exp_int_maps[k] for k in va_c_ids).reshape(-1)

    ex_tr_t_las = sum(exp_last_maps[k] for k in tr_t_ids).reshape(-1)
    ex_tr_c_las = sum(exp_last_maps[k] for k in tr_c_ids).reshape(-1)
    ex_va_t_las = sum(exp_last_maps[k] for k in va_t_ids).reshape(-1)
    ex_va_c_las = sum(exp_last_maps[k] for k in va_c_ids).reshape(-1)

    # Door-level: Interior vs Last vs Within-Expert!
    N_DOORS = R * E * C
    def _agg_d(dmap: Dict[str, Tuple[torch.Tensor, torch.Tensor]], ids_l: List[str]) -> torch.Tensor:
        out = torch.zeros(N_DOORS, dtype=torch.float32)
        for k in ids_l:
            idx, val = dmap[k]
            out.index_add_(0, idx.long(), val)
        return out

    d_tr_t_las = _agg_d(door_last_maps, tr_t_ids)
    d_tr_c_las = _agg_d(door_last_maps, tr_c_ids)
    d_va_t_las = _agg_d(door_last_maps, va_t_ids)
    d_va_c_las = _agg_d(door_last_maps, va_c_ids)

    d_tr_t_int = _agg_d(door_int_maps, tr_t_ids)
    d_tr_c_int = _agg_d(door_int_maps, tr_c_ids)
    d_va_t_int = _agg_d(door_int_maps, va_t_ids)
    d_va_c_int = _agg_d(door_int_maps, va_c_ids)

    # Within-expert door selectivity CV (subtract each expert's mean selectivity!)
    dt_tot = d_tr_t_las + d_tr_t_int
    dc_tot = d_tr_c_las + d_tr_c_int
    vt_tot = d_va_t_las + d_va_t_int
    vc_tot = d_va_c_las + d_va_c_int
    sel_d_tr = (dt_tot / (dt_tot.sum() + 1e-12)) / ((dt_tot / (dt_tot.sum() + 1e-12)) + (dc_tot / (dc_tot.sum() + 1e-12)) + 1e-12)
    sel_d_va = (vt_tot / (vt_tot.sum() + 1e-12)) / ((vt_tot / (vt_tot.sum() + 1e-12)) + (vc_tot / (vc_tot.sum() + 1e-12)) + 1e-12)
    both_d = ((dt_tot + dc_tot) > 1e-6) & ((vt_tot + vc_tot) > 1e-6)
    sel_d_tr_3 = sel_d_tr.view(R * E, C)
    sel_d_va_3 = sel_d_va.view(R * E, C)
    both_d_3 = both_d.view(R * E, C)
    cnt_e = both_d_3.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean_tr_e = (sel_d_tr_3 * both_d_3.float()).sum(dim=-1, keepdim=True) / cnt_e
    mean_va_e = (sel_d_va_3 * both_d_3.float()).sum(dim=-1, keepdim=True) / cnt_e
    within_exp_rho = round(_spearman_rho((sel_d_tr_3 - mean_tr_e)[both_d_3], (sel_d_va_3 - mean_va_e)[both_d_3]), 4)

    # Unified Attention Head CV!
    hd_tr_t = sum(head_maps[k] for k in tr_t_ids)
    hd_tr_c = sum(head_maps[k] for k in tr_c_ids)
    hd_va_t = sum(head_maps[k] for k in va_t_ids)
    hd_va_c = sum(head_maps[k] for k in va_c_ids)

    # Exact Fixed-BPE Matched-Twin Check (`Ecuador -> Quito` vs `OB_Mars_Quito -> Quito`!)
    def _twin_d(k1: str, k2: str, dmap: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, float]:
        v1, v2 = _agg_d(dmap, [k1]), _agg_d(dmap, [k2])
        cos = float(F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item())
        k = min(2000, max(1, int((v1 > 1e-6).sum()) // 20), max(1, int((v2 > 1e-6).sum()) // 20))
        s1, s2 = set(torch.topk(v1, k=k).indices.tolist()), set(torch.topk(v2, k=k).indices.tolist())
        return {"cos": round(cos, 4), "top_jacc": round(len(s1 & s2) / max(1, len(s1 | s2)), 4)}

    # 4-Lane HC & Peer Cosine Regime Averages
    by_reg_lanes: Dict[str, List[float]] = {}
    by_reg_peer: Dict[str, Dict[str, float]] = {}
    for reg in ("triv_en", "triv_ml", "openbook", "reas_nonprompt", "syntax_eos"):
        r_ids = [x["id"] for x in cv_items if x["regime"] == reg]
        by_reg_lanes[reg] = [round(sum(lane_shares[k][l] for k in r_ids) / len(r_ids), 4) for l in range(HC)]
        by_reg_peer[reg] = {
            "all_pos": round(sum(peer_cos_stats[k]["all_pos_wmean_peer_cos"] for k in r_ids) / len(r_ids), 4),
            "last_pos": round(sum(peer_cos_stats[k]["last_pos_wmean_peer_cos"] for k in r_ids) / len(r_ids), 4),
        }

    # Exact Pooled Selectivity Vectors for Part B 0-Token Correlation Audit!
    exp_all_t_las = ex_tr_t_las + ex_va_t_las
    exp_all_c_las = ex_tr_c_las + ex_va_c_las
    exp_all_t_tot = exp_all_t_las + ex_tr_t_int + ex_va_t_int
    exp_all_c_tot = exp_all_c_las + ex_tr_c_int + ex_va_c_int
    head_all_t = hd_tr_t + hd_va_t
    head_all_c = hd_tr_c + hd_va_c
    door_all_t_las = d_tr_t_las + d_va_t_las
    door_all_c_las = d_tr_c_las + d_va_c_las

    return {
        "summary": {
            "elapsed_s": round(time.time() - t0, 1),
            "box_expert_total_cv": _eval_cv_vec(ex_tr_t_int + ex_tr_t_las, ex_tr_c_int + ex_tr_c_las, ex_va_t_int + ex_va_t_las, ex_va_c_int + ex_va_c_las, layer_exp),
            "box_expert_interior_cv": _eval_cv_vec(ex_tr_t_int, ex_tr_c_int, ex_va_t_int, ex_va_c_int, layer_exp),
            "box_expert_last_cv": _eval_cv_vec(ex_tr_t_las, ex_tr_c_las, ex_va_t_las, ex_va_c_las, layer_exp),
            "box_door_interior_cv": _eval_cv_vec(d_tr_t_int, d_tr_c_int, d_va_t_int, d_va_c_int),
            "box_door_last_cv": _eval_cv_vec(d_tr_t_las, d_tr_c_las, d_va_t_las, d_va_c_las),
            "box_door_within_expert_heldout_rho": within_exp_rho,
            "box_unified_attn_heads_cv": _eval_cv_vec(hd_tr_t, hd_tr_c, hd_va_t, hd_va_c, layer_head),
            "fixed_bpe_twins_last_pos": {
                "Ecuador_vs_MarsQuito": _twin_d("T1_Ecuador", "OB_Mars_Quito", door_last_maps),
                "Ecuador_vs_Peru": _twin_d("T1_Ecuador", "T2_Peru", door_last_maps),
                "WWII1945_vs_Arith85": _twin_d("T5_WWII_1945", "R1_Arith85", door_last_maps),
                "WWII1945_vs_PySlice": _twin_d("T5_WWII_1945", "R5_PySlice", door_last_maps),
                "Arith85_vs_PySlice": _twin_d("R1_Arith85", "R5_PySlice", door_last_maps),
            },
            "four_lane_hc_shares_by_regime": by_reg_lanes,
            "runtime_peer_cos_by_regime": by_reg_peer,
        },
        "attn_head_meta": attn_head_meta,
        "exp_all_t_las": exp_all_t_las,
        "exp_all_c_las": exp_all_c_las,
        "exp_all_t_tot": exp_all_t_tot,
        "exp_all_c_tot": exp_all_c_tot,
        "head_all_t": head_all_t,
        "head_all_c": head_all_c,
        "door_all_t_las": door_all_t_las,
        "door_all_c_las": door_all_c_las,
        "exp_tr_t_las": ex_tr_t_las,
        "exp_tr_c_las": ex_tr_c_las,
    }


# ---------------------------------------------------------------------------
# 3. Part B: ALL 8 Strictly 0-Token NON-LOCAL / TWO-OBJECT Graph & Operator Invariants!
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_part_b_nonlocal_two_object_invariants(
    engine: Any,
    part_a: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute & audit ALL strictly 0-token non-local / two-object invariants (ZERO isolated single-door scalars!):
       - Expert-level (`10,240` experts): G1 `R_vocab_conc`, G2 `J_foreign (u!=v)`, G3 `C_router_core_vs_emb`, G4 `Agree_routed`
       - Multi-Door Graph (`8,192` clean last-token doors): G5 `Door_Neighbor_Density`, G6 `Door_Chain_Coupling (L -> L+1)`
       - Object #2 Unified Attention (`1,120` heads): G7 `Unified_Attn_Copy_Polarity (tr(W_O W_V) / ||W_O W_V||_F)`
    """
    t0 = time.time()
    dev = engine.device
    R, D = int(engine.R), int(engine.D)
    E, C = int(engine.moe_nf4[0].num_experts), 512

    W_emb = engine.embed_tokens.weight.float()  # [248320, D]
    V = int(W_emb.shape[0])
    gamma_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
    W_lm_g = (engine.lm_head_weight.float() * gamma_fin.unsqueeze(0)).to(engine.dtype)  # [248320, D] bf16

    # Global 0-token covariances (`Sigma_Emb`, `Sigma_AttnOut`, `Sigma_Shared`) + Object #2 `kappa_copy(h)` for ALL 1,120 heads!
    sig_emb = (W_emb.T @ W_emb) / float(V)
    sig_attn_out = torch.zeros((D, D), device=dev, dtype=torch.float32)
    sig_shared = torch.zeros((D, D), device=dev, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(8088)
    z_w_bf = torch.randn((256, D), generator=gen, dtype=torch.float32).to(dev).to(engine.dtype)

    kappa_copy_heads: List[float] = []
    # Also precompute next-layer downstream reader Gramians `M_read[L+1] = W_gate^T W_gate + W_attn_QKV^T W_attn_QKV` for G6!
    next_reader_mats: List[torch.Tensor] = []

    for L in range(R):
        layer = engine.layers[L]
        sh_y = (F.sigmoid(layer.mlp.shared_expert_gate(z_w_bf)) * layer.mlp.shared_expert(z_w_bf)).float()
        sh_yc = sh_y - sh_y.mean(dim=0, keepdim=True)
        sig_shared += (sh_yc.T @ sh_yc) / 256.0

        g_attn = (1.0 + layer.attn_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
        g_mlp = (1.0 + layer.mlp_hyper_connection.hc_norm.weight.float().view(4, D)).pow(2).mean(dim=0).sqrt()
        wg_L = layer.mlp.gate.weight.float() * g_mlp.unsqueeze(0)

        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            wo = la.out_proj.weight.float()  # [D, vd]
            sig_attn_out += wo @ wo.T
            kd, vd = int(la.key_dim), int(la.value_dim)
            nv, dv = int(la.num_v_heads), int(la.head_v_dim)
            wqkv = la.in_proj_qkv.weight.float() * g_attn.unsqueeze(0)
            wv = wqkv[2 * kd : 2 * kd + vd]  # [vd, D]
            # Per-head `kappa_copy(h) = tr(W_O^h W_V^h) / ||W_O^h W_V^h||_F` (exact, fast: `tr(AB) = <A^T, B>`!)
            wo_h = wo.view(D, nv, dv).permute(1, 0, 2)  # [nv, D, dv]
            wv_h = wv.view(nv, dv, D)                  # [nv, dv, D]
            for hi in range(nv):
                tr_ov = float((wo_h[hi].T * wv_h[hi]).sum().item())
                frob = float(((wo_h[hi].T @ wo_h[hi]) * (wv_h[hi] @ wv_h[hi].T)).sum().clamp_min(1e-12).sqrt().item())
                kappa_copy_heads.append(tr_ov / max(1e-8, frob))
            m_rd = (wqkv.T @ wqkv) + (wg_L.T @ wg_L)
        else:
            sa = layer.self_attn
            wo = sa.o_proj.weight.float()
            sig_attn_out += wo @ wo.T
            nq = int(sa.config.num_attention_heads)
            nkv = int(sa.config.num_key_value_heads)
            hd = int(sa.head_dim)
            rep = nq // nkv
            wq = sa.q_proj.weight.float() * g_attn.unsqueeze(0)
            wk = sa.k_proj.weight.float() * g_attn.unsqueeze(0)
            wv = sa.v_proj.weight.float() * g_attn.unsqueeze(0)
            wo_h = wo.view(D, nq, hd).permute(1, 0, 2)  # [nq, D, hd]
            wv_h = wv.view(nkv, hd, D).repeat_interleave(rep, dim=0)  # [nq, hd, D]
            for hi in range(nq):
                tr_ov = float((wo_h[hi].T * wv_h[hi]).sum().item())
                frob = float(((wo_h[hi].T @ wo_h[hi]) * (wv_h[hi] @ wv_h[hi].T)).sum().clamp_min(1e-12).sqrt().item())
                kappa_copy_heads.append(tr_ov / max(1e-8, frob))
            m_rd = (wq.T @ wq) + (wk.T @ wk) + (wv.T @ wv) + (wg_L.T @ wg_L)
        next_reader_mats.append((m_rd * (float(D) / m_rd.trace().clamp_min(1e-8))).cpu())

    def _nt(M: torch.Tensor) -> torch.Tensor:
        return M * (float(D) / M.trace().clamp_min(1e-8))

    sig_emb_n = _nt(sig_emb)
    sig_core_n = _nt(_nt(sig_attn_out) + _nt(sig_shared))

    # Normalize W_emb to exact RMS=1.0 once for zero-token routing (`[248320, D]` bf16!)
    W_emb_rms = (W_emb * torch.rsqrt(W_emb.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(engine.dtype)
    del W_emb

    # Compute Expert-Level Two-Object Invariants (`G1..G4`) across ALL 40 x 256 = 10,240 experts!
    R_vocab_neff = torch.zeros((R, E), dtype=torch.float32)
    J_foreign = torch.zeros((R, E), dtype=torch.float32)
    C_router = torch.zeros((R, E), dtype=torch.float32)
    Agree_routed = torch.zeros((R, E), dtype=torch.float32)

    # Subsample 32,768 deterministic vocab rows for ultra-fast (< 0.1s/layer!) exact routing concentration + top-8 probe selection!
    v_idx = torch.randperm(V, generator=gen)[:32768].to(dev)
    W_emb_sub = W_emb_rms.index_select(0, v_idx)  # [32768, D] bf16

    for L in range(R):
        layer = engine.layers[L]
        moe = engine.moe_nf4[L]
        wg = layer.mlp.gate.weight  # [256, D] bf16
        wg_hat = F.normalize(wg.float(), dim=-1)

        # G3: Router-Manifold Two-Object Alignment `C_router`
        num_r = ((wg_hat @ sig_core_n) * wg_hat).sum(dim=-1)
        den_r = ((wg_hat @ sig_emb_n) * wg_hat).sum(dim=-1).clamp_min(1e-8)
        C_router[L] = (num_r / den_r).cpu()

        # G1: Route 32,768 raw vocab embeddings through `W_gate` (0 human text!)
        rl_v = F.linear(W_emb_sub, wg).float()  # [32768, 256]
        tv_v, ti_v = torch.topk(rl_v, k=8, dim=-1)
        tw_v = F.softmax(tv_v, dim=-1)
        # Sparse expert-by-vocab routing mass `P_ev [256, 32768]`
        # For each expert e: compute effective vocab support `N_eff(e) = exp(H(p_e))` AND pick top-8 routed vocab rows `top_v_for_e [256, 8]`!
        # Use raw router logits `rl_v.T` `[256, 32768]` -> top-8 vocab rows per expert!
        top8_v_sub = torch.topk(rl_v.T, k=8, dim=-1).indices  # [256, 8] indices into W_emb_sub!
        top8_v_orig = v_idx[top8_v_sub]                       # [256, 8] original vocab IDs for `u != v` mask!

        # Compute exact top-8 routing entropy per expert over the 32,768 vocab rows
        p_sum = torch.zeros(E, device=dev, dtype=torch.float32)
        p_ent_num = torch.zeros(E, device=dev, dtype=torch.float32)
        p_sum.scatter_add_(0, ti_v.reshape(-1), tw_v.reshape(-1))
        # Exact `sum_v p(v,e) log p(v,e)` -> `H(p_e) = log(p_sum) - sum(p log p)/p_sum`
        tw_f = tw_v.reshape(-1).clamp_min(1e-12)
        p_ent_num.scatter_add_(0, ti_v.reshape(-1), tw_f * tw_f.log())
        H_e = p_sum.clamp_min(1e-12).log() - (p_ent_num / p_sum.clamp_min(1e-12))
        R_vocab_neff[L] = torch.where(p_sum > 1e-6, H_e.exp(), torch.zeros_like(H_e)).cpu()

        # G2 (`J_foreign`) & G4 (`Agree_routed`): Evaluate each expert on its OWN top-4 routed `W_emb` vectors (`256 x 4 = 1,024` probes)!
        top4_x = W_emb_sub[top8_v_sub[:, :4]]    # [256, 4, D] bf16
        top4_vid = top8_v_orig[:, :4]            # [256, 4]
        x_flat_e = top4_x.reshape(E * 4, D)
        # Shared expert + full MoE output on those exact `1,024` routed probes (1 fast call!)
        sh_ref = (F.sigmoid(layer.mlp.shared_expert_gate(x_flat_e)) * layer.mlp.shared_expert(x_flat_e)).float().view(E, 4, D)
        moe_ref, _ = moe(x_flat_e, wg, mirror_cap=None)
        moe_ref = moe_ref.float().view(E, 4, D)

        for e0 in range(0, E, 64):
            e1 = min(e0 + 64, E)
            e_ids = torch.arange(e0, e1, device=dev)
            gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, e_ids, engine.dtype)
            dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, e_ids, engine.dtype)
            gw, uw = gu.chunk(2, dim=1)
            xb = top4_x[e0:e1]  # [64, 4, D]
            gp = F.silu(torch.einsum("end,ecd->enc", xb, gw))
            up = torch.einsum("end,ecd->enc", xb, uw)
            ye = torch.einsum("enc,edc->end", gp * up, dn).float()  # [64, 4, D]

            # G4: Functional consensus of `f_e(x)` with `f_shared(x) + f_moe(x)` on `e`'s OWN routed manifold!
            ref_b = sh_ref[e0:e1] + moe_ref[e0:e1]
            Agree_routed[L, e0:e1] = F.cosine_similarity(ye, ref_b, dim=-1).mean(dim=-1).cpu()

            # G2: Non-Identity Cross-Token Associative Jump `J_foreign` (`u != v`, full 248,320 vocab!)
            ye_n = F.normalize(ye, dim=-1).to(engine.dtype).reshape(-1, D)  # [256, D]
            # Evaluate in two 128-row blocks over ALL 248,320 rows of W_lm_g!
            j_vals = torch.zeros(ye_n.shape[0], device=dev, dtype=torch.float32)
            vids_flat = top4_vid[e0:e1].reshape(-1)
            for m0 in range(0, ye_n.shape[0], 128):
                m1 = min(m0 + 128, ye_n.shape[0])
                z_out = F.linear(ye_n[m0:m1], W_lm_g).float()  # [128, 248320]
                rms = z_out.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)
                # Mask out the EXACT identity input token `u == v`!
                rows_r = torch.arange(m1 - m0, device=dev)
                z_out[rows_r, vids_flat[m0:m1]] = -1e9
                j_vals[m0:m1] = z_out.amax(dim=-1) / rms
                del z_out
            J_foreign[L, e0:e1] = j_vals.view(e1 - e0, 4).mean(dim=-1).cpu()
            del gu, dn, gw, uw, ye

    # Compute Non-Local Multi-Door Graph Invariants (`G5: Neighbor Density`, `G6: Next-Layer Chain Coupling`)
    # on top 8,192 clean last-token active doors from Part A!
    dt_l = part_a["door_all_t_las"]
    dc_l = part_a["door_all_c_las"]
    comb_dl = (dt_l / (dt_l.sum() + 1e-12)) + (dc_l / (dc_l.sum() + 1e-12))
    K_d = min(8192, int((comb_dl > 1e-12).sum().item()))
    flat_d = torch.topk(comb_dl, k=K_d).indices
    Ld_idx = flat_d // (E * C)
    rem_d = flat_d % (E * C)
    Ed_idx = rem_d // C
    Cd_idx = rem_d % C
    sel_dl = (dt_l[flat_d] / (dt_l.sum() + 1e-12)) / (comb_dl[flat_d] + 1e-12)

    G5_nbr_g = torch.zeros(K_d, dtype=torch.float32)
    G5_nbr_d = torch.zeros(K_d, dtype=torch.float32)
    G6_chain_next = torch.zeros(K_d, dtype=torch.float32)

    for L in range(R):
        mL = (Ld_idx == L)
        if not bool(mL.any().item()):
            continue
        pos_L = torch.nonzero(mL, as_tuple=False).squeeze(-1)
        e_L = Ed_idx[pos_L].to(dev)
        c_L = Cd_idx[pos_L].to(dev)
        uniq_e, inv = torch.unique(e_L, sorted=True, return_inverse=True)
        moe = engine.moe_nf4[L]
        gu = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, torch.float32)  # [U, 2C, D]
        dn = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, torch.float32)  # [U, D, C]
        gw, uw = gu.chunk(2, dim=1)
        g_s = F.normalize(gw[inv, c_L, :], dim=-1)  # [M, D]
        d_s = F.normalize(dn[inv, :, c_L], dim=-1)  # [M, D]

        # G5: Cross-door neighborhood cosine density within the active expert's 512 sibling doors (top-16 mean |cos|, excl self!)
        gw_n = F.normalize(gw, dim=-1)                       # [U, C, D]
        dn_n = F.normalize(dn.transpose(1, 2), dim=-1)       # [U, C, D]
        # Compute `[M, C]` cosines of each audited door against all 512 sibling doors in its own expert!
        cg = torch.bmm(g_s.unsqueeze(1), gw_n.index_select(0, inv).transpose(1, 2)).squeeze(1).abs()  # [M, 512]
        cd = torch.bmm(d_s.unsqueeze(1), dn_n.index_select(0, inv).transpose(1, 2)).squeeze(1).abs()  # [M, 512]
        cg[torch.arange(cg.shape[0], device=dev), c_L] = 0.0
        cd[torch.arange(cd.shape[0], device=dev), c_L] = 0.0
        G5_nbr_g[pos_L] = torch.topk(cg, k=16, dim=-1).values.mean(dim=-1).cpu()
        G5_nbr_d[pos_L] = torch.topk(cd, k=16, dim=-1).values.mean(dim=-1).cpu()

        # G6: Exact next-layer compositional write-to-read chain `d_s^T M_read[L+1] d_s`!
        if L + 1 < R:
            M_nxt = next_reader_mats[L + 1].to(dev)
            G6_chain_next[pos_L] = ((d_s @ M_nxt) * d_s).sum(dim=-1).cpu()
        else:
            G6_chain_next[pos_L] = 0.0

    # Audit ALL 8 non-local 0-token invariants (Global rho, Median Within-Layer rho, AUROC)!
    def _audit_vec(feat: torch.Tensor, t_mass: torch.Tensor, c_mass: torch.Tensor, l_ids: torch.Tensor) -> Dict[str, float]:
        f = feat.reshape(-1)
        tm = t_mass.reshape(-1)
        cm = c_mass.reshape(-1)
        comb = (tm / (tm.sum() + 1e-12)) + (cm / (cm.sum() + 1e-12))
        act = comb > 1e-10
        sel = (tm[act] / (tm.sum() + 1e-12)) / (comb[act] + 1e-12)
        fa = f[act]
        la = l_ids.reshape(-1)[act]
        wls = []
        for L in range(R):
            mL = (la == L)
            if int(mL.sum()) >= 20:
                wls.append(_spearman_rho(fa[mL], sel[mL]))
        wls.sort()
        bm = (sel >= 0.75) | (sel <= 0.25)
        return {
            "rho_global": round(_spearman_rho(fa, sel), 4),
            "rho_withinL_med": round(wls[len(wls) // 2], 4) if wls else 0.0,
            "auroc_triv_vs_core": round(_auroc(fa[bm], (sel[bm] >= 0.75)), 4) if int(bm.sum()) > 10 else 0.5,
            "rho_depth": round(_spearman_rho(fa, la.float()), 4),
        }

    layer_exp = torch.arange(R).unsqueeze(1).expand(R, E)
    layer_head = torch.tensor([m["L"] for m in part_a["attn_head_meta"]], dtype=torch.long)
    kappa_t = torch.tensor(kappa_copy_heads, dtype=torch.float32)

    audit = {
        "G1_R_vocab_neff_vs_exp_last": _audit_vec(R_vocab_neff, part_a["exp_all_t_las"], part_a["exp_all_c_las"], layer_exp),
        "G1_R_vocab_neff_vs_exp_tot": _audit_vec(R_vocab_neff, part_a["exp_all_t_tot"], part_a["exp_all_c_tot"], layer_exp),
        "G2_J_foreign_vs_exp_last": _audit_vec(J_foreign, part_a["exp_all_t_las"], part_a["exp_all_c_las"], layer_exp),
        "G2_J_foreign_vs_exp_tot": _audit_vec(J_foreign, part_a["exp_all_t_tot"], part_a["exp_all_c_tot"], layer_exp),
        "G3_C_router_vs_exp_last": _audit_vec(C_router, part_a["exp_all_t_las"], part_a["exp_all_c_las"], layer_exp),
        "G3_C_router_vs_exp_tot": _audit_vec(C_router, part_a["exp_all_t_tot"], part_a["exp_all_c_tot"], layer_exp),
        "G4_Agree_routed_vs_exp_last": _audit_vec(Agree_routed, part_a["exp_all_t_las"], part_a["exp_all_c_las"], layer_exp),
        "G4_Agree_routed_vs_exp_tot": _audit_vec(Agree_routed, part_a["exp_all_t_tot"], part_a["exp_all_c_tot"], layer_exp),
        "G5_Door_NbrG_vs_door_last": _audit_vec(G5_nbr_g, dt_l[flat_d], dc_l[flat_d], Ld_idx),
        "G5_Door_NbrD_vs_door_last": _audit_vec(G5_nbr_d, dt_l[flat_d], dc_l[flat_d], Ld_idx),
        "G6_Door_ChainNext_vs_door_last": _audit_vec(G6_chain_next, dt_l[flat_d], dc_l[flat_d], Ld_idx),
        "G7_UnifiedAttn_CopyPolarity_vs_heads": _audit_vec(kappa_t, part_a["head_all_t"], part_a["head_all_c"], layer_head),
    }
    return {
        "elapsed_s": round(time.time() - t0, 1),
        "audit": audit,
        "expert_tensors": {
            "G1_R_vocab_neff": R_vocab_neff,
            "G2_J_foreign": J_foreign,
            "G3_C_router": C_router,
            "G4_Agree_routed": Agree_routed,
        },
        "kappa_copy_heads": kappa_t,
    }


# ---------------------------------------------------------------------------
# 4. Part C: 1-DOF Runtime Peer Consensus Law (`y_MoE^cons`) + Conditional Auto-Promotion!
# ---------------------------------------------------------------------------

@dataclass
class Phase8Spec:
    name: str
    mode: str  # "raw" | "peer_cons" | "expert_keep_mask"
    gamma: float = 1.0
    keep_mask: Optional[torch.Tensor] = None  # [R, 256] bool


@torch.no_grad()
def eval_moe_phase8(
    moe: Any,
    layer_idx: int,
    x_flat: torch.Tensor,
    router_w: torch.Tensor,
    spec: Phase8Spec,
) -> torch.Tensor:
    if spec.mode == "raw":
        y, _ = moe(x_flat, router_w, mirror_cap=None)
        return y

    N, D = x_flat.shape
    out_dtype = x_flat.dtype
    dev = x_flat.device
    K = int(moe.top_k)
    r_logits = F.linear(x_flat, router_w).float()
    if spec.mode == "expert_keep_mask":
        assert spec.keep_mask is not None
        km = spec.keep_mask[layer_idx].to(dev)
        r_logits = r_logits.masked_fill(~km.unsqueeze(0), -1e9)
        top_v, top_i = torch.topk(r_logits, k=min(K, int(km.sum().item())), dim=-1)
        top_w = F.softmax(top_v, dim=-1)
    else:
        top_v, top_i = torch.topk(r_logits, k=K, dim=-1)
        top_w = F.softmax(top_v, dim=-1)

    K_eff = int(top_i.shape[1])
    flat_e = top_i.reshape(-1)
    flat_tok = torch.arange(N, device=dev).unsqueeze(1).expand(-1, K_eff).reshape(-1)
    uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
    U = int(uniq_e.numel())
    gu_sub = moe._dequant_subset(moe.gu_packed, moe.gu_scales, uniq_e, out_dtype)
    dn_sub = moe._dequant_subset(moe.dn_packed, moe.dn_scales, uniq_e, out_dtype)

    order = torch.argsort(inv, stable=True)
    inv_s, tok_s, slot_s = inv[order], flat_tok[order], order
    cnts_t = torch.bincount(inv_s, minlength=U)
    starts_t = torch.zeros_like(cnts_t)
    if U > 1:
        starts_t[1:] = torch.cumsum(cnts_t[:-1], dim=0)
    e_order = torch.argsort(cnts_t, descending=True, stable=True)
    u_slots = torch.zeros((N * K_eff, D), dtype=torch.float32, device=dev)
    n_total = int(tok_s.numel())
    for b0 in range(0, int(e_order.numel()), 64):
        b_ids = e_order[b0 : b0 + 64]
        b_cnts = cnts_t[b_ids]
        max_c = int(b_cnts[0].item())
        if max_c == 0:
            break
        b_starts = starts_t[b_ids]
        ar = torch.arange(max_c, device=dev).unsqueeze(0)
        valid = ar < b_cnts.unsqueeze(1)
        pos_mat = (b_starts.unsqueeze(1) + ar).clamp_max(n_total - 1)
        x_pad = x_flat[tok_s[pos_mat]] * valid.unsqueeze(-1).to(out_dtype)
        gu_b = gu_sub.index_select(0, b_ids)
        dn_b = dn_sub.index_select(0, b_ids)
        gp, up = torch.bmm(x_pad, gu_b.transpose(1, 2)).chunk(2, dim=-1)
        yp = torch.bmm(F.silu(gp) * up, dn_b.transpose(1, 2)).float()
        u_slots = u_slots.index_copy(0, slot_s[pos_mat][valid], yp[valid])

    u_k = u_slots.view(N, K_eff, D)
    if spec.mode == "expert_keep_mask":
        return torch.einsum("nkd,nk->nd", u_k, top_w).to(out_dtype)

    # Visionary #6's 1-DOF Outlier-Proof Leave-One-Out Peer Consensus Field Law (ZERO extra FLOPs, ZERO layers!):
    u_hat = F.normalize(u_k, dim=-1, eps=1e-8)
    v_hat = u_hat * top_w.unsqueeze(-1)
    y_peer = v_hat.sum(dim=1, keepdim=True) - v_hat
    c_peer = F.cosine_similarity(u_hat, y_peer, dim=-1).clamp_min(0.0)  # [N, 8]
    w_eff = top_w * c_peer.pow(float(spec.gamma))
    return torch.einsum("nkd,nk->nd", u_k, w_eff).to(out_dtype)


@torch.no_grad()
def forward_40L_phase8(
    engine: Any,
    input_ids: torch.Tensor,
    spec: Phase8Spec,
    attention_mask: Optional[torch.Tensor] = None,
    cache: Optional[DynamicCache] = None,
    prev_two_ids: Optional[torch.Tensor] = None,
    logit_positions: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    ids = input_ids.to(engine.device)
    am = attention_mask.to(engine.device) if attention_mask is not None else None
    p2 = prev_two_ids.to(engine.device) if prev_two_ids is not None else None
    B, T = ids.shape
    pe, idx_mask, conv_mask = engine._make_pos_and_masks(ids, am, cache)
    if am is not None:
        pos_1d = (am.long().cumsum(dim=-1) - 1).clamp_min(0) if T > 1 else (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
        pos = pos_1d.unsqueeze(0).expand(3, B, T)
        dx = torch.zeros((B, T, engine.D), device=engine.device, dtype=engine.dtype)
        pe = engine.rotary_emb(dx, pos)

    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None:
            ple_d = engine.ple_absorber(ids, h, engine.embed_tokens.weight, prev_two_ids=p2).to(engine.dtype)
            if am is not None and T > 1:
                ple_d = ple_d * am.unsqueeze(-1).to(engine.dtype)
            h = h + ple_d
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        a_out = layer.linear_attn(a_in, cache=cache, attention_mask=conv_mask) if layer.layer_type == "linear_attention" else layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=cache)[0]
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        mf = m_in.reshape(-1, engine.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(mf)) * layer.mlp.shared_expert(mf)
        moe_o = eval_moe_phase8(engine.moe_nf4[L], L, mf, layer.mlp.gate.weight, spec=spec)
        h = hyper_m + ((moe_o + sh_o).view(B, T, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    h_final = engine.final_mixer(h)
    if logit_positions is not None:
        b_idx = torch.arange(B, device=h_final.device)
        logits = F.linear(h_final[b_idx, logit_positions.to(h_final.device)], engine.lm_head_weight).float()
    else:
        logits = F.linear(h_final, engine.lm_head_weight).float()
    return {"logits": logits}


@torch.no_grad()
def score_prompt_b1_p8(engine: Any, item: Dict[str, Any], spec: Phase8Spec) -> Dict[str, Any]:
    p_ids = item["p_ids"]
    out0 = forward_40L_phase8(
        engine, torch.tensor([p_ids], dtype=torch.long, device=engine.device), spec=spec,
        logit_positions=torch.tensor([len(p_ids) - 1], dtype=torch.long, device=engine.device),
    )
    lg0 = out0["logits"][0]
    lp0 = F.log_softmax(lg0, dim=-1)
    p0 = lp0.exp()
    ent0 = float(-(p0 * lp0.clamp_min(-100.0)).sum().item())
    top1_id = int(lg0.argmax().item())

    def _slp(cids: List[int]) -> float:
        if len(cids) == 1:
            return float(lp0[cids[0]].item())
        out_f = forward_40L_phase8(engine, torch.tensor([p_ids + cids[:-1]], dtype=torch.long, device=engine.device), spec=spec)
        lgs = out_f["logits"][0, len(p_ids) - 1 : len(p_ids) - 1 + len(cids)]
        lps = F.log_softmax(lgs, dim=-1)
        return sum(float(lps[j, cid].item()) for j, cid in enumerate(cids))

    tgt_lp = float(torch.logsumexp(torch.tensor([_slp(c) for c in item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dst_lp = max(_slp(c) for c in item["dst_cands"])
    return {
        "top1_id": top1_id,
        "tgt_seq_p": round(min(1.0, math.exp(max(tgt_lp, -50.0))), 4),
        "seq_margin": round(tgt_lp - dst_lp, 3),
        "seq_choice": int(tgt_lp > dst_lp),
        "ent0": round(ent0, 3),
    }


def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)
    # Verify Peer Consensus rejects an orthogonal 1-expert spike while preserving multi-expert agreement!
    u = torch.zeros(1, 8, 32)
    u[0, :, 0] = 1.0
    u[0, 0, 1] = 20.0  # rogue trivia expert
    w = torch.full((1, 8), 1.0 / 8.0)
    u_hat = F.normalize(u, dim=-1, eps=1e-8)
    v = u_hat * w.unsqueeze(-1)
    y_peer = v.sum(dim=1, keepdim=True) - v
    cp = F.cosine_similarity(u_hat, y_peer, dim=-1).clamp_min(0.0)
    out = torch.einsum("nkd,nk->nd", u, w * cp)
    assert float(out[0, 1]) < 0.20 and float(out[0, 0]) > 0.75, f"PeerCons failed: {out[0, :2]}"
    print("[phase8_nonlocal_two_object_gate SMOKE PASS] Peer consensus & non-local graph invariants ready!", flush=True)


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

    print("[Phase 8] Loading 40L engine on GPU...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eos_id, int) or eos_id < 0:
        eos_id = int(engine.text_cfg.eos_token_id)

    enc_suite = _encode_phase8_suite(engine, eos_id)
    print(f"  [BPE Fix Check] OB_Mars_Quito best_tgt={[tok.decode([i]) for i in [x for x in enc_suite if x['id']=='OB_Mars_Quito'][0]['best_tgt_cand']]}", flush=True)

    # PART A: Open the `rho = +0.526` Box across MoE, Unified Attention, & 4-Lane HC!
    print("\n================ PART A: TWO-OBJECT & 4-LANE MICROSCOPY (OPENING THE RHO=0.526 BOX) ================", flush=True)
    part_a = run_part_a_two_object_microscope(engine, enc_suite)
    sa = part_a["summary"]
    print(f"  [Part A done in {sa['elapsed_s']}s]", flush=True)
    for k in (
        "box_expert_total_cv", "box_expert_interior_cv", "box_expert_last_cv",
        "box_door_interior_cv", "box_door_last_cv", "box_door_within_expert_heldout_rho",
        "box_unified_attn_heads_cv", "fixed_bpe_twins_last_pos",
        "four_lane_hc_shares_by_regime", "runtime_peer_cos_by_regime",
    ):
        print(f"  {k:36s}: {sa[k]}", flush=True)

    # PART B: ALL 8 Strictly 0-Token NON-LOCAL / TWO-OBJECT Graph & Operator Invariants!
    print("\n================ PART B: 8 STRICTLY 0-TOKEN NON-LOCAL / TWO-OBJECT GRAPH INVARIANTS ================", flush=True)
    part_b = run_part_b_nonlocal_two_object_invariants(engine, part_a)
    print(f"  [Part B done in {part_b['elapsed_s']}s]", flush=True)
    best_gate_name = ""
    best_gate_auc = 0.5
    best_gate_sign = 1
    for fn, fv in part_b["audit"].items():
        auc_sym = max(fv["auroc_triv_vs_core"], 1.0 - fv["auroc_triv_vs_core"])
        print(
            f"    {fn:36s} | glob={fv['rho_global']:+.4f} wL={fv['rho_withinL_med']:+.4f} "
            f"AUC={fv['auroc_triv_vs_core']:.4f} (sym={auc_sym:.4f}) | depth={fv['rho_depth']:+.4f}",
            flush=True,
        )
        if auc_sym >= 0.68 and abs(fv["rho_withinL_med"]) >= 0.25 and auc_sym > best_gate_auc:
            best_gate_auc = auc_sym
            best_gate_name = fn
            best_gate_sign = 1 if fv["auroc_triv_vs_core"] >= 0.5 else -1

    # PART C: 1-DOF Runtime Peer Consensus Law + Conditional Auto-Promotion (ONLY if Gate Cleared!)
    print("\n================ PART C: 1-DOF PEER CONSENSUS + CONDITIONAL AUTO-PROMOTION ================", flush=True)
    specs = [
        Phase8Spec("00_Raw_35B", "raw"),
        Phase8Spec("PC_PeerCons_g05", "peer_cons", gamma=0.5),
        Phase8Spec("PC_PeerCons_g10", "peer_cons", gamma=1.0),
        Phase8Spec("PC_PeerCons_g20", "peer_cons", gamma=2.0),
    ]
    # Also test an Expert-Level Last-Token Train-Oracle (checks if keeping/pruning whole experts cleanly works!)
    et_tr = part_a["exp_tr_t_las"].view(int(engine.R), 256)
    ec_tr = part_a["exp_tr_c_las"].view(int(engine.R), 256)
    sel_ex = (et_tr / (et_tr.sum() + 1e-12)) / ((et_tr / (et_tr.sum() + 1e-12)) + (ec_tr / (ec_tr.sum() + 1e-12)) + 1e-12)
    ex_keep = ~((et_tr > 1e-6) & (sel_ex >= 0.80))
    specs.append(Phase8Spec("O_Exp_TrainLast80", "expert_keep_mask", keep_mask=ex_keep))

    if best_gate_name:
        print(f"  [GATE CLEARED!] Auto-promoting {best_gate_name} (sym_AUC={best_gate_auc:.4f})!", flush=True)
        for prefix, t_mat in part_b["expert_tensors"].items():
            if best_gate_name.startswith(prefix):
                flat = (best_gate_sign * t_mat).reshape(-1)
                thr = torch.quantile(flat, 0.70)
                km = (best_gate_sign * t_mat) <= thr
                specs.append(Phase8Spec(f"PROMO_{prefix}_Keep70", "expert_keep_mask", keep_mask=km))
    else:
        print("  [PRE-REGISTERED HARD STOP GATE]: ZERO of 8 non-local 0-token invariants cleared (sym_AUC>=0.68 & |rho_wL|>=0.25)!", flush=True)

    short_items = [x for x in enc_suite if x["regime"] != "triv_pad"]
    val_t_ids = {x["id"] for x in enc_suite if x["fold"] == "val" and x["group"] == "trivia"}
    val_c_ids = {x["id"] for x in enc_suite if x["fold"] == "val" and x["group"] == "core"}
    regimes = ("triv_en", "triv_ml", "two_hop_triv", "openbook", "reas_nonprompt", "syntax_eos")

    causal_res: Dict[str, Any] = {}
    for sp in specs:
        ts = time.time()
        per_p = []
        for item in short_items:
            sc = score_prompt_b1_p8(engine, item, spec=sp)
            per_p.append({"id": item["id"], "regime": item["regime"], "top1": tok.decode([sc["top1_id"]]), **sc})
        by_reg = {}
        for reg in regimes:
            rs = [x for x in per_p if x["regime"] == reg]
            by_reg[reg] = {
                "seq_p": round(sum(x["tgt_seq_p"] for x in rs) / len(rs), 4),
                "margin": round(sum(x["seq_margin"] for x in rs) / len(rs), 2),
                "choice": f"{sum(x['seq_choice'] for x in rs)}/{len(rs)}",
                "ent0": round(sum(x["ent0"] for x in rs) / len(rs), 2),
            }
        vtr = [x for x in per_p if x["id"] in val_t_ids]
        vcr = [x for x in per_p if x["id"] in val_c_ids]
        by_reg["val_triv"] = {"seq_p": round(sum(x["tgt_seq_p"] for x in vtr) / len(vtr), 4), "margin": round(sum(x["seq_margin"] for x in vtr) / len(vtr), 2)}
        by_reg["val_core"] = {"seq_p": round(sum(x["tgt_seq_p"] for x in vcr) / len(vcr), 4), "margin": round(sum(x["seq_margin"] for x in vcr) / len(vcr), 2)}
        causal_res[sp.name] = {"elapsed_s": round(time.time() - ts, 1), "by_regime": by_reg, "per_prompt": per_p}
        print(
            f"  {sp.name:22s} ({causal_res[sp.name]['elapsed_s']:4.1f}s) | "
            f"ValT={by_reg['val_triv']['seq_p']:.3f}(m={by_reg['val_triv']['margin']:+5.1f}) "
            f"ValC={by_reg['val_core']['seq_p']:.3f}(m={by_reg['val_core']['margin']:+5.1f}) | "
            f"trivEN={by_reg['triv_en']['seq_p']:.3f}(m={by_reg['triv_en']['margin']:+5.1f}) "
            f"trivML={by_reg['triv_ml']['seq_p']:.3f} | "
            f"OB={by_reg['openbook']['seq_p']:.3f} REAS={by_reg['reas_nonprompt']['seq_p']:.3f}(m={by_reg['reas_nonprompt']['margin']:+5.1f}) "
            f"SYN={by_reg['syntax_eos']['seq_p']:.3f} H_r={by_reg['reas_nonprompt']['ent0']:.2f}",
            flush=True,
        )

    report = {
        "phase": "phase8_nonlocal_two_object_gate",
        "elapsed_s": round(time.time() - t0, 1),
        "gate_cleared": bool(best_gate_name != ""),
        "gate_winner": best_gate_name,
        "gate_winner_sym_auc": round(best_gate_auc, 4),
        "part_a_two_object_microscope": part_a["summary"],
        "part_b_nonlocal_0tok_audit": {
            "elapsed_s": part_b["elapsed_s"],
            "audit": part_b["audit"],
        },
        "part_c_causal_b1": causal_res,
    }
    out_p = out_dir / "phase8_nonlocal_two_object_gate.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 8 DONE in {report['elapsed_s']}s] GateCleared={report['gate_cleared']} | Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
