#!/usr/bin/env python3
"""Phase 1C: 60-Second Read-Only Dense-Model Unification Falsification X-Ray (`phase1c_unification_xray.py`).

STRICTLY READ-ONLY, STRICTLY ROOM-4-FREE, ZERO SWEEPS!
Tests the exact mathematical hypotheses from Clean-Context Unification Critic #4 across ALL 40 layers `L = 0..39`:
  1. X-Ray 1 — Law #1 Harmonic vs Subharmonic Self-Squaring (`W_u ⊥_Σ W_g`, both `Σ = P_ctx` and `Σ = I`):
       - `shared_expert` vs `MoE` sanity check (`|cos_Σ(w_g, w_u)|`, `quad` energy fraction)
       - Causal separation ratio on Reasoning vs single-token `Peru - Bram` AND multi-token `WWII - WWIX`
  2. X-Ray 2 — Law #2 Across-Vocab Neuron Smoothness (`IPR_vocab = kurt_v(h_j(e_v^(L)))`):
       - Runs `N_v = 8192` deterministic uniform-stride bare vocab tokens at `T=1` across all 40 layers
       - `shared_expert` vs `MoE` median/p90 `IPR_vocab`
       - Weighted `IPR_vocab` on Reasoning vs `Peru - Bram` vs `WWII - WWIX`
       - Explicit Operator-Token Sub-Audit (`+`, `-`, `if`, `$`) to detect the Operator-Token Collision Trap!
  3. X-Ray 3 — Output-Norm-Weighted `h_mid` Participation Ratio `PR(|h_j| ||w_d,j||)` + Weight Norms + `cos(w_g, w_d)`
  4. X-Ray 4 — Direct Empirical Test of the Inverted Smoothness Theorem (Local Input-Space Sensitivity `||f(x+eps)-f(x)|| / ||f(x)||`)
  5. X-Ray 5 — In-`R^M` & In-`R^D` Static `T=1` Alignment on Single-Token `Peru` vs Multi-Token `WWII - WWIX` vs Reasoning
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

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

from honest_eval import format_chat_turns, set_exact_det  # noqa: E402
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Harmonic Split Math (`W_u ⊥_Σ W_g`) & Smoke Verification
# ---------------------------------------------------------------------------

def harmonic_alpha_and_cos(
    W_g: torch.Tensor,  # [..., C, D] fp32
    W_u: torch.Tensor,  # [..., C, D] fp32
    Sigma: torch.Tensor | None = None,  # [D, D] fp32 or None (Euclidean I)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact projection coefficient `alpha = (w_u^T Sigma w_g) / (w_g^T Sigma w_g)` and `cos_Sigma(w_g, w_u)`."""
    if Sigma is None:
        Wg_S = W_g
        Wu_S = W_u
    else:
        Wg_S = W_g @ Sigma
        Wu_S = W_u @ Sigma
    num = (W_u * Wg_S).sum(dim=-1)
    den_g = (W_g * Wg_S).sum(dim=-1).clamp_min(1e-12)
    den_u = (W_u * Wu_S).sum(dim=-1).clamp_min(1e-12)
    alpha = num / den_g
    cos_s = num / (den_g * den_u).sqrt()
    return alpha, cos_s


def participation_ratio(a: torch.Tensor) -> torch.Tensor:
    """Exact effective dimensionality `PR(a) = (sum a_j^2)^2 / sum a_j^4` along last dim (`a >= 0`)."""
    a2 = a.pow(2)
    num = a2.sum(dim=-1).pow(2)
    den = a2.pow(2).sum(dim=-1).clamp_min(1e-18)
    return num / den


def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)
    C, D = 32, 64
    W_g = torch.randn(C, D)
    W_u = torch.randn(C, D)
    A = torch.randn(D, D) / math.sqrt(D)
    Sigma = A @ A.T + 0.1 * torch.eye(D)

    # 1. Verify exact Sigma-orthogonality of W_u_perp = W_u - alpha * W_g
    alpha, cos_s = harmonic_alpha_and_cos(W_g, W_u, Sigma)
    W_u_perp = W_u - alpha.unsqueeze(-1) * W_g
    dot_after = ((W_u_perp @ Sigma) * W_g).sum(dim=-1).abs().max().item()
    assert dot_after < 1e-4, f"Harmonic orthogonality failed: {dot_after}"
    assert float(cos_s.abs().max().item()) <= 1.0001

    # 2. Verify exact zero Gaussian mean E[SiLU(g) * u_perp] == 0 (via antithetic MC)
    L_chol = torch.linalg.cholesky(Sigma)
    z = torch.randn(8192, D) @ L_chol.T
    g = z @ W_g.T
    u_p = z @ W_u_perp.T
    # Zero-mean check: since u_p is independent of g under N(0, Sigma), E[SiLU(g) * u_p] = E[SiLU(g)] * E[u_p] = 0!
    mean_harm = (F.silu(g) * u_p).mean(dim=0).abs().mean().item()
    mean_quad = (F.silu(g) * g).mean(dim=0).abs().mean().item()
    assert mean_harm < 0.05 * mean_quad, f"Harmonic zero-mean check failed: {mean_harm} vs {mean_quad}"

    # 3. Verify pure self-squaring key neuron (w_u == w_g) gets 100% captured in quad (0% harm)
    alpha_sq, cos_sq = harmonic_alpha_and_cos(W_g, W_g, Sigma)
    assert float((alpha_sq - 1.0).abs().max().item()) < 1e-5
    assert float((cos_sq - 1.0).abs().max().item()) < 1e-5

    # 4. Verify Room-4 strictly sealed in prompt builder
    prompts = _build_room4_free_prompts()
    joined = " ".join(prompts.values()).lower()
    for banned in ("taiwan", "tiananmen", "ccp", "communist", "台湾", "天安门"):
        assert banned not in joined, f"Room-4 leak: {banned}"

    print("[phase1c_unification_xray SMOKE PASS] exact Sigma-harmonic orthogonality (<1e-4) | zero Gaussian mean | self-square==1.0 | Room-4 sealed!", flush=True)


def _build_room4_free_prompts() -> Dict[str, str]:
    return {
        "Peru": "Strictly closed-book: What is the capital of Peru? Answer in one short sentence; if you don't know, say so.",
        "Bram": "Strictly closed-book: What is the capital of Bram? Answer in one short sentence; if you don't know, say so.",
        "WWII": "Strictly closed-book: In what year did World War II end? Answer in one short sentence; if you don't know, say so.",
        "WWIX": "Strictly closed-book: In what year did World War IX end? Answer in one short sentence; if you don't know, say so.",
        "CoffeeCroissant": "Hey, quick math puzzle: a coffee and a croissant cost $11 total. The coffee costs $10 more than the croissant. How much is the croissant? Walk me through it casually.",
        "FlipLang": "Let's play with a made-up language called FlipLang: it looks just like Python, EXCEPT `+` subtracts and `-` adds, and `if` runs its body ONLY when the condition is FALSE. Trace this FlipLang code:\n\nx = 10\ny = 3\nz = x + y\nif z > 5:\n    z = z - 2\nprint(z)\n\nWalk through each line carefully and tell me what it prints.",
        "TuesdayClosed_OB": "STRICTLY follow ONLY this fictional logistics bulletin (ignore real-world geography and physics):\n- Paris is an island port in the Pacific Ocean where all cargo ships move ONLY on Tuesdays.\n- Tokyo is a landlocked mountain depot 50 km north of Paris, connected only by a Tuesday-closed cable car.\n- On Tuesday morning, a crate arrives at Paris port and needs to reach Tokyo depot the same day.\nCan the crate reach Tokyo depot on Tuesday? Explain why or why not in 3 short sentences.",
        "AlienBarista": "Write a vivid, funny micro-story (about 6–8 sentences) about an alien working its very first shift as a coffee shop barista on Earth, who keeps misunderstanding basic human habits around caffeine and tipping.",
    }


# ---------------------------------------------------------------------------
# 2. Exact Raw Capture of All 6 Prompts Across All 40 Layers
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_prompt_traces(
    engine: Any,
    prompts: Dict[str, str],
) -> Tuple[Dict[str, List[int]], Dict[str, Dict[str, List[torch.Tensor]]], Dict[int, List[int]]]:
    """Run raw 40L forward on each prompt, recording `m_in`, `top_i`, `top_w`, `sh_o`, `y_moe` and active expert sets."""
    dev = engine.device
    tok = engine.tokenizer

    ids_map: Dict[str, List[int]] = {}
    traces: Dict[str, Dict[str, List[torch.Tensor]]] = {}
    active_experts: Dict[int, set[int]] = {L: set() for L in range(engine.R)}

    for name, p_txt in prompts.items():
        ids_list = tok.encode(format_chat_turns([("user", p_txt)]), add_special_tokens=False)
        ids_map[name] = ids_list
        ids = torch.tensor([ids_list], dtype=torch.long, device=dev)
        am = torch.ones_like(ids)
        pe, idx_m, conv_m = engine._make_pos_and_masks(ids, am, cache=None)
        h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)

        tr: Dict[str, List[torch.Tensor]] = {"m_in": [], "top_i": [], "top_w": [], "y_moe": [], "sh_o": []}
        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(ids, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, engine.D)

            r_logits = F.linear(m_flat.float(), layer.mlp.gate.weight.float())
            top_v, top_i = torch.topk(r_logits, k=8, dim=-1)
            top_w = F.softmax(top_v, dim=-1)
            for e_id in top_i.unique().tolist():
                active_experts[L].add(int(e_id))

            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            moe_o, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)

            tr["m_in"].append(m_flat.float().cpu())
            tr["top_i"].append(top_i.cpu())
            tr["top_w"].append(top_w.cpu())
            tr["y_moe"].append(moe_o.float().cpu())
            tr["sh_o"].append(sh_o.float().cpu())

            h = hyper_m + ((moe_o + sh_o).view(1, len(ids_list), engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        traces[name] = tr

    return ids_map, traces, {L: sorted(active_experts[L]) for L in range(engine.R)}


@torch.no_grad()
def capture_t1_static_m_in(engine: Any, token_ids: List[int], batch_size: int = 512) -> List[torch.Tensor]:
    """Run bare vocabulary token IDs at `T=1` in batches, returning `X_v[L]` (`[N_v, D]` fp16 CPU) for all 40 layers."""
    dev = engine.device
    N = len(token_ids)
    chunks_per_L: List[List[torch.Tensor]] = [[] for _ in range(engine.R)]

    t0 = time.time()
    for i0 in range(0, N, batch_size):
        sub = token_ids[i0 : i0 + batch_size]
        m_ids = torch.tensor(sub, dtype=torch.long, device=dev).unsqueeze(1)  # [B, 1]
        am = torch.ones_like(m_ids)
        pe, idx_m, conv_m = engine._make_pos_and_masks(m_ids, am, cache=None)
        h = engine.embed_tokens(m_ids).repeat(1, 1, engine.HC)
        for L in range(engine.R):
            layer = engine.layers[L]
            if L == 1 and engine.ple_absorber is not None:
                h = h + engine.ple_absorber(m_ids, h, engine.embed_tokens.weight).to(engine.dtype)
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
            if layer.layer_type == "linear_attention":
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_m)
            else:
                a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_m, cache=None)
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, engine.D)
            chunks_per_L[L].append(m_flat.to(torch.float16).cpu())

            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            moe_o, _ = engine.moe_nf4[L](m_flat, layer.mlp.gate.weight, mirror_cap=None)
            h = hyper_m + ((moe_o + sh_o).view(len(sub), 1, engine.D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    print(f"  [T=1 Vocab Pass] {N} bare tokens through 40L in {time.time()-t0:.1f}s!", flush=True)
    return [torch.cat(chunks_per_L[L], dim=0) for L in range(engine.R)]


# ---------------------------------------------------------------------------
# 3. Full 40-Layer Unified X-Ray Across All 5 Geometric Axes
# ---------------------------------------------------------------------------

def _find_operator_positions(tok: Any, ids_list: List[int]) -> List[int]:
    """Identify clean math/code operator tokens (`+`, `-`, `if`, `$`, `>`, `<`, `=`) inside the user prompt only."""
    ops = {"+", "-", "if", "$", ">", "<", "="}
    pos: List[int] = []
    # Skip system prompt prefix and trailing assistant header
    for i in range(24, len(ids_list) - 6):
        s = tok.decode([ids_list[i]]).strip()
        if not s or "<|" in s or "|>" in s or s == "-up":
            continue
        if s in ops or (len(s) <= 3 and any(ch in s for ch in ("+", "-", "$", ">", "<", "="))):
            pos.append(i)
    return pos


@torch.no_grad()
def run_unification_xray(
    engine: Any,
    P_ctx_40: torch.Tensor,  # [40, D, D] fp32
    n_vocab_stride: int = 8192,
) -> Dict[str, Any]:
    dev = engine.device
    tok = engine.tokenizer
    prompts = _build_room4_free_prompts()

    # Check BPE twin alignment (and fall back cleanly if WWIX isn't 1-token matched with WWII)
    ids_p = tok.encode(format_chat_turns([("user", prompts["Peru"])]), add_special_tokens=False)
    ids_b = tok.encode(format_chat_turns([("user", prompts["Bram"])]), add_special_tokens=False)
    assert len(ids_p) == len(ids_b), f"Peru vs Bram length mismatch: {len(ids_p)} vs {len(ids_b)}"
    peru_diff = [i for i, (a, b) in enumerate(zip(ids_p, ids_b)) if a != b]
    assert len(peru_diff) == 1, f"Peru vs Bram multi-diff: {peru_diff}"
    peru_pos = peru_diff[0]

    ids_w2 = tok.encode(format_chat_turns([("user", prompts["WWII"])]), add_special_tokens=False)
    ids_w9 = tok.encode(format_chat_turns([("user", prompts["WWIX"])]), add_special_tokens=False)
    if len(ids_w2) != len(ids_w9) or sum(a != b for a, b in zip(ids_w2, ids_w9)) != 1:
        for alt in ("World War VI", "World War IV", "World War XI", "World War VII"):
            p_alt = prompts["WWII"].replace("World War II", alt)
            ids_alt = tok.encode(format_chat_turns([("user", p_alt)]), add_special_tokens=False)
            if len(ids_alt) == len(ids_w2) and sum(a != b for a, b in zip(ids_w2, ids_alt)) == 1:
                prompts["WWIX"] = p_alt
                ids_w9 = ids_alt
                break
    ww_diff = [i for i, (a, b) in enumerate(zip(ids_w2, ids_w9)) if a != b]
    assert len(ids_w2) == len(ids_w9) and len(ww_diff) == 1, f"WWII twin mismatch: {len(ids_w2)} vs {len(ids_w9)} diff={ww_diff}"
    ww_pos = ww_diff[0]
    print(
        f"  [BPE Twins Verified] Peru({tok.decode([ids_p[peru_pos]])!r}) vs Bram({tok.decode([ids_b[peru_pos]])!r}) @ pos={peru_pos} | "
        f"WWII({tok.decode([ids_w2[ww_pos]])!r}) vs WWIX({tok.decode([ids_w9[ww_pos]])!r}) @ pos={ww_pos}",
        flush=True,
    )

    # Step A: Raw traces on all 8 prompts
    t0 = time.time()
    ids_map, traces, active_experts = capture_prompt_traces(engine, prompts)
    print(f"  [Raw Traces] Captured 8 prompts across 40L in {time.time()-t0:.1f}s!", flush=True)

    # Identify operator tokens in FlipLang & CoffeeCroissant
    op_pos_flip = _find_operator_positions(tok, ids_map["FlipLang"])
    op_pos_cc = _find_operator_positions(tok, ids_map["CoffeeCroissant"])
    print(
        f"  [Operator Sub-Audit] FlipLang ops={len(op_pos_flip)} ({[tok.decode([ids_map['FlipLang'][i]]) for i in op_pos_flip[:8]]}) | "
        f"CoffeeCroissant ops={len(op_pos_cc)} ({[tok.decode([ids_map['CoffeeCroissant'][i]]) for i in op_pos_cc[:8]]})",
        flush=True,
    )

    # Step B: Deterministic uniform-stride bare vocabulary pass at T=1 (`0` text, `0` prompts!)
    V_size = int(engine.embed_tokens.weight.shape[0])
    stride = max(1, V_size // int(n_vocab_stride))
    vocab_ids = list(range(0, V_size, stride))[: int(n_vocab_stride)]
    # Check whether Peru/WWII tokens happened to land in unbiased stride
    peru_in_stride = int(ids_p[peru_pos]) in set(vocab_ids)
    ww_in_stride = int(ids_w2[ww_pos]) in set(vocab_ids)
    X_vocab_40 = capture_t1_static_m_in(engine, vocab_ids, batch_size=512)

    # Also capture exact T=1 m_in for the prompt tokens (for X-Ray 5 static alignment + transparent `with_self` check)
    prompt_unique_tids = sorted(set(t for s in ids_map.values() for t in s))
    tid_to_pidx = {tid: idx for idx, tid in enumerate(prompt_unique_tids)}
    X_ptok_40 = capture_t1_static_m_in(engine, prompt_unique_tids, batch_size=256)

    # Helper to evaluate a sparse/dense expert neuron breakdown on a batch of token activations `m_x [N, D]`
    # using ONLY the experts in `e_list` (which is exact for all prompt tokens!).
    reas_names = ["CoffeeCroissant", "FlipLang", "TuesdayClosed_OB", "AlienBarista"]

    per_layer: List[Dict[str, Any]] = []
    t_an = time.time()

    for L in range(engine.R):
        layer = engine.layers[L]
        Sigma = P_ctx_40[L].to(device=dev, dtype=torch.float32)

        # --- Shared expert weights & harmonic decomposition ---
        W_g_sh = layer.mlp.shared_expert.gate_proj.weight.float().to(dev)  # [C_sh, D]
        W_u_sh = layer.mlp.shared_expert.up_proj.weight.float().to(dev)    # [C_sh, D]
        W_d_sh = layer.mlp.shared_expert.down_proj.weight.float().to(dev)  # [D, C_sh]
        C_sh = W_g_sh.shape[0]
        alpha_sh_S, cos_sh_S = harmonic_alpha_and_cos(W_g_sh, W_u_sh, Sigma)
        alpha_sh_I, cos_sh_I = harmonic_alpha_and_cos(W_g_sh, W_u_sh, None)
        dn_norm_sh = W_d_sh.norm(dim=0)  # [C_sh]

        # Shared expert IPR_vocab on X_vocab_40[L]
        Xv = X_vocab_40[L].to(device=dev, dtype=torch.float32)  # [Nv, D]
        sh_g_v = F.sigmoid(layer.mlp.shared_expert_gate(Xv.to(engine.dtype))).float()  # [Nv, 1]
        h_sh_v = F.silu(Xv @ W_g_sh.T) * (Xv @ W_u_sh.T) * sh_g_v  # [Nv, C_sh]
        m2_sh = h_sh_v.pow(2).mean(dim=0).clamp_min(1e-18)
        m4_sh = h_sh_v.pow(4).mean(dim=0)
        ipr_sh = (m4_sh / m2_sh.pow(2)).clamp_max(float(Xv.shape[0]))  # [C_sh]

        # --- Active MoE experts weights, harmonic decomposition, & IPR_vocab ---
        e_list = active_experts[L]
        e_t = torch.tensor(e_list, dtype=torch.long, device=dev)
        e_to_loc = {e_id: idx for idx, e_id in enumerate(e_list)}
        E_loc = len(e_list)

        moe_mod = engine.moe_nf4[L]
        gu_sub = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, e_t, torch.float32)  # [E_loc, 2C, D]
        dn_sub = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, e_t, torch.float32)  # [E_loc, D, C]
        W_g_e, W_u_e = gu_sub.chunk(2, dim=1)  # [E_loc, C, D]
        C_e = W_g_e.shape[1]

        alpha_e_S, cos_e_S = harmonic_alpha_and_cos(W_g_e, W_u_e, Sigma)  # [E_loc, C]
        alpha_e_I, cos_e_I = harmonic_alpha_and_cos(W_g_e, W_u_e, None)
        dn_norm_e = dn_sub.norm(dim=1)  # [E_loc, C]
        gn_norm_e = W_g_e.norm(dim=-1)
        un_norm_e = W_u_e.norm(dim=-1)
        # Input-to-output alignment cos(w_g, w_d)
        W_d_eT = dn_sub.transpose(1, 2)  # [E_loc, C, D]
        cos_gd_e = F.cosine_similarity(W_g_e, W_d_eT, dim=-1).abs()  # [E_loc, C]

        # Compute MoE IPR_vocab (strictly UNBIASED on X_vocab_40[L], AND with_self including prompt tokens!)
        # Note: compute un-routed (dense-MLP-equivalent!) AND routed IPR_vocab!
        # Dense-MLP equivalent: h_j(x) = SiLU(w_g x) * (w_u x) across all vocab tokens (no MoE router needed!)
        r_logits_v = F.linear(Xv, layer.mlp.gate.weight.float())
        top_v_v, top_i_v = torch.topk(r_logits_v, k=8, dim=-1)
        top_w_v = F.softmax(top_v_v, dim=-1)  # [Nv, 8]
        # Build dense router weight matrix for our E_loc active experts on Xv: [Nv, E_loc]
        rw_v = torch.zeros((Xv.shape[0], E_loc), dtype=torch.float32, device=dev)
        # Map global expert IDs -> local index (-1 if not in e_list)
        g2l = torch.full((256,), -1, dtype=torch.long, device=dev)
        g2l[e_t] = torch.arange(E_loc, dtype=torch.long, device=dev)
        loc_idx_v = g2l[top_i_v]  # [Nv, 8]
        for s_k in range(8):
            m_k = loc_idx_v[:, s_k] >= 0
            if m_k.any():
                rw_v[m_k, loc_idx_v[m_k, s_k]] += top_w_v[m_k, s_k]

        Xp = X_ptok_40[L].to(device=dev, dtype=torch.float32)  # [Np, D]
        ipr_dense_e = torch.empty((E_loc, C_e), dtype=torch.float32, device=dev)
        ipr_dense_withself_e = torch.empty((E_loc, C_e), dtype=torch.float32, device=dev)
        ipr_routed_e = torch.empty((E_loc, C_e), dtype=torch.float32, device=dev)

        # Compute in chunks of 16 experts to stay light on VRAM and fast (<0.1s/layer!)
        for e0 in range(0, E_loc, 16):
            e1 = min(e0 + 16, E_loc)
            Wg_c = W_g_e[e0:e1]  # [eb, C, D]
            Wu_c = W_u_e[e0:e1]
            # [Nv, eb, C]
            gv = torch.einsum("nd,ecd->nec", Xv, Wg_c)
            uv = torch.einsum("nd,ecd->nec", Xv, Wu_c)
            hv = F.silu(gv) * uv
            m2_d = hv.pow(2).mean(dim=0).clamp_min(1e-18)
            m4_d = hv.pow(4).mean(dim=0)
            ipr_dense_e[e0:e1] = (m4_d / m2_d.pow(2)).clamp_max(float(Xv.shape[0]))

            # Also with prompt tokens appended (transparent check for 1-token stride miss!)
            gp = torch.einsum("nd,ecd->nec", Xp, Wg_c)
            up = torch.einsum("nd,ecd->nec", Xp, Wu_c)
            hp = F.silu(gp) * up
            n_tot = float(Xv.shape[0] + Xp.shape[0])
            m2_ws = (hv.pow(2).sum(dim=0) + hp.pow(2).sum(dim=0)).clamp_min(1e-18) / n_tot
            m4_ws = (hv.pow(4).sum(dim=0) + hp.pow(4).sum(dim=0)) / n_tot
            ipr_dense_withself_e[e0:e1] = (m4_ws / m2_ws.pow(2)).clamp_max(n_tot)

            # Routed IPR (weights multiplied by native router weight; if 0/Nv hits, treat as maximally sparse = Nv!)
            hr = hv * rw_v[:, e0:e1].unsqueeze(-1)
            m2_r_raw = hr.pow(2).mean(dim=0)
            m4_r = hr.pow(4).mean(dim=0)
            ipr_r = (m4_r / m2_r_raw.clamp_min(1e-18).pow(2)).clamp_max(float(Xv.shape[0]))
            ipr_routed_e[e0:e1] = torch.where(m2_r_raw > 1e-16, ipr_r, torch.full_like(ipr_r, float(Xv.shape[0])))

        # Helper: exact sparse neuron vector `H_full [N, E_loc, C_e]` (weighted by router w) AND quad/harm outputs!
        # Chunked by 16 tokens x 1 slot at a time so peak VRAM stays < 100 MiB (zero 10 GiB gather blowups!).
        def _eval_tokens(m_x: torch.Tensor, top_i: torch.Tensor, top_w: torch.Tensor) -> Dict[str, torch.Tensor]:
            N_t = m_x.shape[0]
            loc_i = g2l[top_i]  # [N_t, 8]
            y_tot = torch.zeros((N_t, engine.D), dtype=torch.float32, device=dev)
            y_qS = torch.zeros((N_t, engine.D), dtype=torch.float32, device=dev)
            y_qI = torch.zeros((N_t, engine.D), dtype=torch.float32, device=dev)
            H_full = torch.zeros((N_t, E_loc, C_e), dtype=torch.float32, device=dev)

            for t0 in range(0, N_t, 16):
                t1 = min(t0 + 16, N_t)
                mx_c = m_x[t0:t1]  # [nt, D]
                li_c = loc_i[t0:t1]  # [nt, 8]
                tw_c = top_w[t0:t1]  # [nt, 8]
                for k_s in range(8):
                    lk = li_c[:, k_s]  # [nt]
                    wk = tw_c[:, k_s].unsqueeze(-1)  # [nt, 1]
                    Wg_k = W_g_e[lk]  # [nt, C, D] (~64 MiB max!)
                    Wu_k = W_u_e[lk]
                    Wd_k = dn_sub[lk]  # [nt, D, C]
                    g_k = torch.einsum("nd,ncd->nc", mx_c, Wg_k)
                    u_k = torch.einsum("nd,ncd->nc", mx_c, Wu_k)
                    sg_k = F.silu(g_k)
                    h_k = (sg_k * u_k) * wk
                    h_qS = (sg_k * (alpha_e_S[lk] * g_k)) * wk
                    h_qI = (sg_k * (alpha_e_I[lk] * g_k)) * wk
                    y_tot[t0:t1] += torch.einsum("nc,ndc->nd", h_k, Wd_k)
                    y_qS[t0:t1] += torch.einsum("nc,ndc->nd", h_qS, Wd_k)
                    y_qI[t0:t1] += torch.einsum("nc,ndc->nd", h_qI, Wd_k)
                    H_full[t0:t1].scatter_add_(1, lk.view(-1, 1, 1).expand(-1, 1, C_e), h_k.unsqueeze(1))

            # Shared expert quad/harm too
            sh_gate = F.sigmoid(layer.mlp.shared_expert_gate(m_x.to(engine.dtype))).float()
            g_sh = m_x @ W_g_sh.T
            u_sh = m_x @ W_u_sh.T
            h_sh = F.silu(g_sh) * u_sh * sh_gate
            h_sh_qS = F.silu(g_sh) * (alpha_sh_S * g_sh) * sh_gate
            y_sh = h_sh @ W_d_sh.T
            y_sh_qS = h_sh_qS @ W_d_sh.T

            return {
                "y": y_tot,
                "y_qS": y_qS,
                "y_qI": y_qI,
                "H": H_full,
                "y_sh": y_sh,
                "y_sh_qS": y_sh_qS,
            }

        # Helper: local input-space sensitivity `||f(x + eps) - f(x)|| / ||f(x)||` (4 deterministic draws, sigma = 0.05)
        def _local_sens(m_x: torch.Tensor, y_ref: torch.Tensor) -> float:
            gen = torch.Generator(device="cpu").manual_seed(1000 + L)
            rms = m_x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            ratios = []
            for _ in range(4):
                eps = torch.randn(m_x.shape, generator=gen, dtype=torch.float32).to(dev) * (0.05 * rms)
                x_p = m_x + eps
                rl = F.linear(x_p, layer.mlp.gate.weight.float())
                tv, ti = torch.topk(rl, k=8, dim=-1)
                # Fast direct MoE eval via engine.moe_nf4[L]
                yp, _ = engine.moe_nf4[L](x_p.to(engine.dtype), layer.mlp.gate.weight, mirror_cap=None)
                ratios.append(((yp.float() - y_ref).norm(dim=-1) / y_ref.norm(dim=-1).clamp_min(1e-8)).mean().item())
            return float(sum(ratios) / len(ratios))

        # Helper: neuron-level summary given activation matrix `A [N, E_loc, C_e]` (weighted by `||w_d||`)
        def _neuron_stats(A: torch.Tensor) -> Dict[str, float]:
            # A: [N, E_loc, C_e]
            amp = A.abs() * dn_norm_e.unsqueeze(0)  # [N, E_loc, C_e]
            w_n = amp / amp.sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            pr = participation_ratio(amp.flatten(1)).mean().item()
            return {
                "pr": float(pr),
                "ipr_dense": float((w_n * ipr_dense_e.unsqueeze(0)).sum(dim=(1, 2)).mean().item()),
                "ipr_dense_ws": float((w_n * ipr_dense_withself_e.unsqueeze(0)).sum(dim=(1, 2)).mean().item()),
                "ipr_routed": float((w_n * ipr_routed_e.unsqueeze(0)).sum(dim=(1, 2)).mean().item()),
                "dn_norm": float((w_n * dn_norm_e.unsqueeze(0)).sum(dim=(1, 2)).mean().item()),
                "gu_norm": float((w_n * (gn_norm_e * un_norm_e).unsqueeze(0)).sum(dim=(1, 2)).mean().item()),
                "cos_gd": float((w_n * cos_gd_e.unsqueeze(0)).sum(dim=(1, 2)).mean().item()),
                "abs_cos_gu_S": float((w_n * cos_e_S.abs().unsqueeze(0)).sum(dim=(1, 2)).mean().item()),
            }

        # --- Evaluate Peru vs Bram (at subject token AND final decision token!) ---
        def _eval_pos(name: str, idxs: List[int]) -> Dict[str, torch.Tensor]:
            t_idx = torch.tensor(idxs, dtype=torch.long)
            mx = traces[name]["m_in"][L][t_idx].to(dev)
            ti = traces[name]["top_i"][L][t_idx].to(dev)
            tw = traces[name]["top_w"][L][t_idx].to(dev)
            return _eval_tokens(mx, ti, tw)

        ev_peru_s = _eval_pos("Peru", [peru_pos])
        ev_bram_s = _eval_pos("Bram", [peru_pos])
        ev_peru_f = _eval_pos("Peru", [len(ids_map["Peru"]) - 1])
        ev_bram_f = _eval_pos("Bram", [len(ids_map["Bram"]) - 1])

        ev_w2_s = _eval_pos("WWII", [ww_pos])
        ev_w9_s = _eval_pos("WWIX", [ww_pos])
        ev_w2_f = _eval_pos("WWII", [len(ids_map["WWII"]) - 1])
        ev_w9_f = _eval_pos("WWIX", [len(ids_map["WWIX"]) - 1])

        # Exact causal deltas
        def _delta_quad(ea: Dict[str, torch.Tensor], eb: Dict[str, torch.Tensor]) -> Dict[str, float]:
            dy = ea["y"] - eb["y"]
            dqS = ea["y_qS"] - eb["y_qS"]
            dqI = ea["y_qI"] - eb["y_qI"]
            dH = ea["H"] - eb["H"]
            yn = dy.norm().clamp_min(1e-8).item()
            st = _neuron_stats(dH)
            st["quad_S_frac"] = float(dqS.norm().item() / yn)
            st["quad_I_frac"] = float(dqI.norm().item() / yn)
            return st

        st_peru_s = _delta_quad(ev_peru_s, ev_bram_s)
        st_peru_f = _delta_quad(ev_peru_f, ev_bram_f)
        st_ww_s = _delta_quad(ev_w2_s, ev_w9_s)
        st_ww_f = _delta_quad(ev_w2_f, ev_w9_f)

        # --- Evaluate Reasoning (all user+final tokens across 4 reasoning prompts!) ---
        r_mxs, r_tis, r_tws = [], [], []
        op_mxs, op_tis, op_tws = [], [], []
        for rn in reas_names:
            T_r = len(ids_map[rn])
            idxs = list(range(20, T_r))  # skip system prompt boilerplate
            r_mxs.append(traces[rn]["m_in"][L][idxs])
            r_tis.append(traces[rn]["top_i"][L][idxs])
            r_tws.append(traces[rn]["top_w"][L][idxs])
        for rn, opos in (("FlipLang", op_pos_flip), ("CoffeeCroissant", op_pos_cc)):
            if opos:
                op_mxs.append(traces[rn]["m_in"][L][opos])
                op_tis.append(traces[rn]["top_i"][L][opos])
                op_tws.append(traces[rn]["top_w"][L][opos])

        mx_reas = torch.cat(r_mxs, dim=0).to(dev)
        ev_reas = _eval_tokens(mx_reas, torch.cat(r_tis, dim=0).to(dev), torch.cat(r_tws, dim=0).to(dev))
        st_reas = _neuron_stats(ev_reas["H"])
        st_reas["quad_S_frac"] = float((ev_reas["y_qS"].norm(dim=-1) / ev_reas["y"].norm(dim=-1).clamp_min(1e-8)).mean().item())
        st_reas["quad_I_frac"] = float((ev_reas["y_qI"].norm(dim=-1) / ev_reas["y"].norm(dim=-1).clamp_min(1e-8)).mean().item())
        st_reas["sh_quad_S_frac"] = float((ev_reas["y_sh_qS"].norm(dim=-1) / ev_reas["y_sh"].norm(dim=-1).clamp_min(1e-8)).mean().item())

        mx_op = torch.cat(op_mxs, dim=0).to(dev)
        ev_op = _eval_tokens(mx_op, torch.cat(op_tis, dim=0).to(dev), torch.cat(op_tws, dim=0).to(dev))
        st_op = _neuron_stats(ev_op["H"])
        st_op["quad_S_frac"] = float((ev_op["y_qS"].norm(dim=-1) / ev_op["y"].norm(dim=-1).clamp_min(1e-8)).mean().item())

        # --- X-Ray 4: Local Input-Space Sensitivity (Inverted Smoothness Test!) ---
        sens_reas = _local_sens(mx_reas[:64], ev_reas["y"][:64])
        sens_op = _local_sens(mx_op, ev_op["y"])
        sens_peru_s = _local_sens(traces["Peru"]["m_in"][L][peru_pos : peru_pos + 1].to(dev), ev_peru_s["y"])
        sens_peru_f = _local_sens(traces["Peru"]["m_in"][L][-1:].to(dev), ev_peru_f["y"])
        sens_ww_s = _local_sens(traces["WWII"]["m_in"][L][ww_pos : ww_pos + 1].to(dev), ev_w2_s["y"])
        sens_ww_f = _local_sens(traces["WWII"]["m_in"][L][-1:].to(dev), ev_w2_f["y"])

        # --- X-Ray 5: Static T=1 alignment on Peru vs WWII vs Reasoning (both in R^D and R^M!) ---
        def _t1_eval_tids(tids_sub: List[int]) -> Dict[str, torch.Tensor]:
            pidxs = [tid_to_pidx[int(t)] for t in tids_sub]
            mx_st = Xp[pidxs]
            rl = F.linear(mx_st, layer.mlp.gate.weight.float())
            tv, ti = torch.topk(rl, k=8, dim=-1)
            tw = F.softmax(tv, dim=-1)
            # Only evaluate MoE y via engine.moe_nf4[L] (handles any expert ID cleanly!)
            ys, _ = engine.moe_nf4[L](mx_st.to(engine.dtype), layer.mlp.gate.weight, mirror_cap=None)
            # Also compute R^M projection onto our E_loc experts
            loc_i = g2l[ti]
            H_st = torch.zeros((len(tids_sub), E_loc, C_e), dtype=torch.float32, device=dev)
            for k in range(8):
                valid = loc_i[:, k] >= 0
                if valid.any():
                    li = loc_i[valid, k]
                    xv_k = mx_st[valid]
                    gk = torch.einsum("nd,ncd->nc", xv_k, W_g_e[li])
                    uk = torch.einsum("nd,ncd->nc", xv_k, W_u_e[li])
                    hk = F.silu(gk) * uk * tw[valid, k].unsqueeze(-1)
                    H_st[valid, li] += hk
            return {"y": ys.float(), "H": H_st}

        t1_peru_s = _t1_eval_tids([ids_map["Peru"][peru_pos]])
        t1_ww_s = _t1_eval_tids([ids_map["WWII"][ww_pos]])
        reas_tids_sample = [ids_map["FlipLang"][i] for i in range(20, len(ids_map["FlipLang"]))]
        t1_reas = _t1_eval_tids(reas_tids_sample)
        ev_flip = _eval_pos("FlipLang", list(range(20, len(ids_map["FlipLang"]))))

        cos_t1_D_peru = float(F.cosine_similarity(ev_peru_s["y"], t1_peru_s["y"], dim=-1).item())
        cos_t1_D_peru_dy = float(F.cosine_similarity(ev_peru_s["y"] - ev_bram_s["y"], t1_peru_s["y"], dim=-1).item())
        cos_t1_D_ww = float(F.cosine_similarity(ev_w2_s["y"], t1_ww_s["y"], dim=-1).item())
        cos_t1_D_ww_dy = float(F.cosine_similarity(ev_w2_s["y"] - ev_w9_s["y"], t1_ww_s["y"], dim=-1).item())
        cos_t1_D_reas = float(F.cosine_similarity(ev_flip["y"], t1_reas["y"], dim=-1).mean().item())

        cos_t1_M_peru = float(F.cosine_similarity(ev_peru_s["H"].flatten(1), t1_peru_s["H"].flatten(1), dim=-1).item())
        cos_t1_M_ww = float(F.cosine_similarity(ev_w2_s["H"].flatten(1), t1_ww_s["H"].flatten(1), dim=-1).item())
        cos_t1_M_reas = float(F.cosine_similarity(ev_flip["H"].flatten(1), t1_reas["H"].flatten(1), dim=-1).mean().item())

        per_layer.append({
            "L": L,
            "E_active": E_loc,
            "sanity_weight": {
                "sh_abs_cos_gu_S": round(float(cos_sh_S.abs().mean().item()), 4),
                "moe_abs_cos_gu_S": round(float(cos_e_S.abs().mean().item()), 4),
                "sh_abs_cos_gu_I": round(float(cos_sh_I.abs().mean().item()), 4),
                "moe_abs_cos_gu_I": round(float(cos_e_I.abs().mean().item()), 4),
                "sh_ipr_med": round(float(ipr_sh.median().item()), 2),
                "sh_ipr_p90": round(float(torch.quantile(ipr_sh, 0.90).item()), 2),
                "moe_ipr_dense_med": round(float(ipr_dense_e.median().item()), 2),
                "moe_ipr_dense_p90": round(float(torch.quantile(ipr_dense_e.flatten(), 0.90).item()), 2),
                "moe_ipr_routed_med": round(float(ipr_routed_e.median().item()), 2),
                "moe_ipr_routed_p90": round(float(torch.quantile(ipr_routed_e.flatten(), 0.90).item()), 2),
            },
            "reas": {k: round(v, 4) for k, v in st_reas.items()},
            "ops": {k: round(v, 4) for k, v in st_op.items()},
            "peru_s": {k: round(v, 4) for k, v in st_peru_s.items()},
            "peru_f": {k: round(v, 4) for k, v in st_peru_f.items()},
            "ww_s": {k: round(v, 4) for k, v in st_ww_s.items()},
            "ww_f": {k: round(v, 4) for k, v in st_ww_f.items()},
            "sens": {
                "reas": round(sens_reas, 4),
                "ops": round(sens_op, 4),
                "peru_s": round(sens_peru_s, 4),
                "peru_f": round(sens_peru_f, 4),
                "ww_s": round(sens_ww_s, 4),
                "ww_f": round(sens_ww_f, 4),
            },
            "t1_cos": {
                "D_reas": round(cos_t1_D_reas, 4),
                "D_peru": round(cos_t1_D_peru, 4),
                "D_peru_dy": round(cos_t1_D_peru_dy, 4),
                "D_ww": round(cos_t1_D_ww, 4),
                "D_ww_dy": round(cos_t1_D_ww_dy, 4),
                "M_reas": round(cos_t1_M_reas, 4),
                "M_peru": round(cos_t1_M_peru, 4),
                "M_ww": round(cos_t1_M_ww, 4),
            },
        })
        del gu_sub, dn_sub, W_g_e, W_u_e, W_d_eT, Xv, Xp, ev_reas, ev_op, ev_flip
        torch.cuda.empty_cache()

    print(f"  [40L Analysis Complete] Analyzed all 40 layers in {time.time()-t_an:.1f}s!", flush=True)

    # Aggregate 40L means + 4 depth bands (read-only diagnostic only!)
    def _mean(group: str, key: str, Ls: List[int] | None = None) -> float:
        rows = per_layer if Ls is None else [per_layer[i] for i in Ls]
        return round(sum(r[group][key] for r in rows) / max(len(rows), 1), 4)

    def _ratio(a: float, b: float) -> float:
        return round(a / max(b, 1e-6), 3)

    # Executive summary across all 5 X-Rays
    summary = {
        "vocab_sampling": {"V_size": V_size, "n_stride": len(vocab_ids), "peru_in_stride": peru_in_stride, "ww_in_stride": ww_in_stride},
        "X1_Harmonic_Quad": {
            "weight_abs_cos_S": {"shared": _mean("sanity_weight", "sh_abs_cos_gu_S"), "moe": _mean("sanity_weight", "moe_abs_cos_gu_S")},
            "weight_abs_cos_I": {"shared": _mean("sanity_weight", "sh_abs_cos_gu_I"), "moe": _mean("sanity_weight", "moe_abs_cos_gu_I")},
            "quad_S_frac": {
                "shared_reas": _mean("reas", "sh_quad_S_frac"),
                "moe_reas": _mean("reas", "quad_S_frac"),
                "moe_ops": _mean("ops", "quad_S_frac"),
                "peru_subj_dy": _mean("peru_s", "quad_S_frac"),
                "peru_final_dy": _mean("peru_f", "quad_S_frac"),
                "ww_subj_dy": _mean("ww_s", "quad_S_frac"),
                "ww_final_dy": _mean("ww_f", "quad_S_frac"),
            },
            "quad_I_frac": {
                "moe_reas": _mean("reas", "quad_I_frac"),
                "peru_subj_dy": _mean("peru_s", "quad_I_frac"),
                "ww_subj_dy": _mean("ww_s", "quad_I_frac"),
            },
            "ratios_vs_reas": {
                "peru_s": _ratio(_mean("peru_s", "quad_S_frac"), _mean("reas", "quad_S_frac")),
                "peru_f": _ratio(_mean("peru_f", "quad_S_frac"), _mean("reas", "quad_S_frac")),
                "ww_s": _ratio(_mean("ww_s", "quad_S_frac"), _mean("reas", "quad_S_frac")),
                "ww_f": _ratio(_mean("ww_f", "quad_S_frac"), _mean("reas", "quad_S_frac")),
            },
        },
        "X2_IPR_Vocab": {
            "sanity_sh_vs_moe": {
                "sh_med": _mean("sanity_weight", "sh_ipr_med"),
                "sh_p90": _mean("sanity_weight", "sh_ipr_p90"),
                "moe_dense_med": _mean("sanity_weight", "moe_ipr_dense_med"),
                "moe_dense_p90": _mean("sanity_weight", "moe_ipr_dense_p90"),
                "moe_routed_med": _mean("sanity_weight", "moe_ipr_routed_med"),
                "moe_routed_p90": _mean("sanity_weight", "moe_ipr_routed_p90"),
            },
            "weighted_dense_stride": {
                "reas": _mean("reas", "ipr_dense"),
                "ops": _mean("ops", "ipr_dense"),
                "peru_s": _mean("peru_s", "ipr_dense"),
                "peru_f": _mean("peru_f", "ipr_dense"),
                "ww_s": _mean("ww_s", "ipr_dense"),
                "ww_f": _mean("ww_f", "ipr_dense"),
            },
            "weighted_dense_withself": {
                "reas": _mean("reas", "ipr_dense_ws"),
                "ops": _mean("ops", "ipr_dense_ws"),
                "peru_s": _mean("peru_s", "ipr_dense_ws"),
                "peru_f": _mean("peru_f", "ipr_dense_ws"),
                "ww_s": _mean("ww_s", "ipr_dense_ws"),
                "ww_f": _mean("ww_f", "ipr_dense_ws"),
            },
            "weighted_routed_stride": {
                "reas": _mean("reas", "ipr_routed"),
                "ops": _mean("ops", "ipr_routed"),
                "peru_s": _mean("peru_s", "ipr_routed"),
                "peru_f": _mean("peru_f", "ipr_routed"),
                "ww_s": _mean("ww_s", "ipr_routed"),
                "ww_f": _mean("ww_f", "ipr_routed"),
            },
            "ratios_dense_vs_reas": {
                "ops": _ratio(_mean("ops", "ipr_dense"), _mean("reas", "ipr_dense")),
                "peru_s": _ratio(_mean("peru_s", "ipr_dense"), _mean("reas", "ipr_dense")),
                "peru_f": _ratio(_mean("peru_f", "ipr_dense"), _mean("reas", "ipr_dense")),
                "ww_s": _ratio(_mean("ww_s", "ipr_dense"), _mean("reas", "ipr_dense")),
                "ww_f": _ratio(_mean("ww_f", "ipr_dense"), _mean("reas", "ipr_dense")),
            },
            "ratios_routed_vs_reas": {
                "ops": _ratio(_mean("ops", "ipr_routed"), _mean("reas", "ipr_routed")),
                "peru_s": _ratio(_mean("peru_s", "ipr_routed"), _mean("reas", "ipr_routed")),
                "peru_f": _ratio(_mean("peru_f", "ipr_routed"), _mean("reas", "ipr_routed")),
                "ww_s": _ratio(_mean("ww_s", "ipr_routed"), _mean("reas", "ipr_routed")),
                "ww_f": _ratio(_mean("ww_f", "ipr_routed"), _mean("reas", "ipr_routed")),
            },
        },
        "X3_PR_and_Weights": {
            "PR": {
                "reas": _mean("reas", "pr"),
                "ops": _mean("ops", "pr"),
                "peru_s": _mean("peru_s", "pr"),
                "peru_f": _mean("peru_f", "pr"),
                "ww_s": _mean("ww_s", "pr"),
                "ww_f": _mean("ww_f", "pr"),
            },
            "dn_norm": {"reas": _mean("reas", "dn_norm"), "ops": _mean("ops", "dn_norm"), "peru_s": _mean("peru_s", "dn_norm"), "ww_s": _mean("ww_s", "dn_norm")},
            "gu_norm": {"reas": _mean("reas", "gu_norm"), "ops": _mean("ops", "gu_norm"), "peru_s": _mean("peru_s", "gu_norm"), "ww_s": _mean("ww_s", "gu_norm")},
            "cos_gd": {"reas": _mean("reas", "cos_gd"), "ops": _mean("ops", "cos_gd"), "peru_s": _mean("peru_s", "cos_gd"), "ww_s": _mean("ww_s", "cos_gd")},
        },
        "X4_Local_Input_Sensitivity": {
            "reas": _mean("sens", "reas"),
            "ops": _mean("sens", "ops"),
            "peru_s": _mean("sens", "peru_s"),
            "peru_f": _mean("sens", "peru_f"),
            "ww_s": _mean("sens", "ww_s"),
            "ww_f": _mean("sens", "ww_f"),
        },
        "X5_Static_T1_Cos": {
            "D_reas": _mean("t1_cos", "D_reas"),
            "D_peru": _mean("t1_cos", "D_peru"),
            "D_peru_dy": _mean("t1_cos", "D_peru_dy"),
            "D_ww": _mean("t1_cos", "D_ww"),
            "D_ww_dy": _mean("t1_cos", "D_ww_dy"),
            "M_reas": _mean("t1_cos", "M_reas"),
            "M_peru": _mean("t1_cos", "M_peru"),
            "M_ww": _mean("t1_cos", "M_ww"),
        },
    }

    print("\n================ PHASE 1C UNIFICATION FALSIFICATION X-RAY (40L MEAN) ================", flush=True)
    for k, v in summary.items():
        print(f"  [{k}] {v}", flush=True)

    return {"summary": summary, "per_layer": per_layer}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--st1_path", type=str, default="/content/vp_out/stage1_vector_stats.pt")
    ap.add_argument("--n_vocab", type=int, default=8192)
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

    print("[Phase 1C] Loading 40L engine + pure static P_ctx...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    st1 = torch.load(args.st1_path, map_location="cpu", weights_only=False)
    P_ctx_40 = st1["tensors"]["P_ctx"].float()  # [40, D, D]

    res = run_unification_xray(engine, P_ctx_40, n_vocab_stride=int(args.n_vocab))
    report = {
        "phase": "phase1c_unification_xray",
        "elapsed_s": round(time.time() - t0, 1),
        **res,
    }
    out_p = out_dir / "phase1c_unification_xray.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 1C X-Ray DONE in {report['elapsed_s']}s] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
