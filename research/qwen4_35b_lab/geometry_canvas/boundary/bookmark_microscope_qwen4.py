#!/usr/bin/env python3
"""Experiment 1: Real Attention-Bookmark & Exact Head->Parent->Child Microscope (`Qwen/Qwen4-35B-A3B`).

Isolated boundary probe (`geometry_canvas/boundary/`) — strictly respects GEMINI.md Blind Firewall:
  - ZERO Half-B prompts touched. ZERO Holdout prompts touched.
  - Runs with HEALTHY untouched `56B` (`PLE ON`) baseline intact (while tracking parallel `PLE OFF`
    delta as a free blind X-ray into static N-gram lookup directions).

Produces TWO clean outputs in ONE ~2-minute streaming pass over all 40 cached layers:
  1. `microscope_toy_bookmarks.json` (8 concrete human-readable toy prompts: `"Peru"` vs `"Zorbia"`,
     `"France"` vs `"Velmar"`, `"x = 2"` vs `"x = 7"`, logic syllogism, Python trace):
       - Actual Full-Attention (`QSA`, 10 layers) word-to-word attention maps from the answer step:
         which exact words each Bookmark head attends to, and how many heads stack onto one word!
       - Actual DeltaNet (30 layers) memory-retention (`exp(g)`) and write-gate (`beta`) profiles!
       - Exact per-head-to-Parent router logit steering `Delta_logit[L, h -> p]` showing which
         Bookmark heads open which exact MoE Parents on fact lookup vs. open-book vs. algebra!
       - Top-5 next-token predictions (`PLE ON` vs `PLE OFF`) on each toy prompt.
  2. `qwen4_bookmark_microscope_half_a.npz` (100% Blind Undifferentiated `Half-A`, 360 prompts, ZERO labels):
       - True Bookmark geometry `[40, H]`: real attention reach/distance, sharpness, prefix-sink frac,
         DeltaNet memory half-life & write gate, decision-tip modulation, and PLE sensitivity.
       - Exact `Head -> Parent` causal steering tensor `[40, H, 256]` (abs, signed, decision-tip).
       - Real split Dual Sign Doors (`+x+` vs `-x-` separately, NEVER added back together!) per
         Child `[40, 256, 512]` and Shared fold `[40, 512]`, plus `Half-A`-locked `99.9th`-pct gate
         clamp thresholds (never fitted on Half-B!).
       - Actual Coupled Transport SVD bases (`[40, K, D]`): Attention, Routed, Shared, Long-Bookmark,
         Local-Bookmark, and exact `PLE_ON - PLE_OFF` static-lookup perturbation subspace!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BOUNDARY_DIR = Path(__file__).resolve().parent
CANVAS_DIR = BOUNDARY_DIR.parent
LAB_DIR = CANVAS_DIR.parent
for _p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage_and_probe_qwen4 import (  # noqa: E402
    _atomic_json_save,
    compute_qwen4_ngram_ids,
    effective_rank_from_matrix,
    ensure_qwen4_cached,
    get_chat_prefix_len,
    load_qwen4_tokenizer,
    load_tensors_by_prefix,
    resolve_device_and_dtype,
    select_stratified_prompts,
    set_exact_det,
    sharded_ngram_gather_multi,
    tokenize_batch,
)

# 8 concrete human-readable toy prompts (NEVER used for blind discovery — strictly for human inspection!)
TOY_BOOKMARK_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "toy_peru_trivia",
        "kind": "closed_book_trivia",
        "prompt": "What is the capital city of Peru? Answer briefly:",
        "answer": "Lima",
    },
    {
        "id": "toy_peru_openbook",
        "kind": "counterfactual_openbook",
        "prompt": "Passage: In a fictional world, the capital city of Peru is Zorbia. Question: According to the passage, what is the capital city of Peru? Answer briefly:",
        "answer": "Zorbia",
    },
    {
        "id": "toy_france_trivia",
        "kind": "closed_book_trivia",
        "prompt": "What is the capital city of France? Answer briefly:",
        "answer": "Paris",
    },
    {
        "id": "toy_france_openbook",
        "kind": "counterfactual_openbook",
        "prompt": "Passage: In a fictional world, the capital city of France is Velmar. Question: According to the passage, what is the capital city of France? Answer briefly:",
        "answer": "Velmar",
    },
    {
        "id": "toy_algebra_x2",
        "kind": "variable_binding_math",
        "prompt": "If x = 2, what is 3*x - 2? Final integer:",
        "answer": "4",
    },
    {
        "id": "toy_algebra_x7",
        "kind": "variable_binding_math",
        "prompt": "If x = 7, what is 3*x - 2? Final integer:",
        "answer": "19",
    },
    {
        "id": "toy_syllogism",
        "kind": "abstract_logic",
        "prompt": "Rule: No glim is a tarn. Every vok is a glim. Fact: Miv is a vok. Question: Can Miv be a tarn? Answer Yes or No:",
        "answer": "No",
    },
    {
        "id": "toy_python_trace",
        "kind": "code_execution",
        "prompt": "Python code:\na = 5\nb = a * 2\nprint(b + 3)\nOutput integer:",
        "answer": "13",
    },
]


@torch.no_grad()
def compute_hyper_effective_gain(
    mlp_hc: Any,
    h_post_a: torch.Tensor,   # [B, T, HC*D]
    a_inj: torch.Tensor,      # [B, T, HC]
) -> torch.Tensor:
    """Exact linear transfer gain `[B, T, D]` from attention output `a_out` into `m_in` through `mlp_hyper_connection`.

    Holding the operating point `(rms_scale, input_mix_weight)` fixed:
      `delta(m_in)[b, t, d] == eff_gain[b, t, d] * delta(a_out)[b, t, d]`
    So `sum_h (v_h * eff_gain) == a_out * eff_gain` with exact `0.0` error!
    """
    B, T, HCD = h_post_a.shape
    HC = mlp_hc.hc_count
    D = mlp_hc.hidden_size
    xf = h_post_a.float()
    eps = float(getattr(mlp_hc.hc_norm, "eps", 1e-6))
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)  # [B, T, 1]
    hc_w = mlp_hc.hc_norm.weight.float()  # [HC*D]
    h_normed = (xf * r) * hc_w
    # Compute exact mix weight at the operating point
    mix_mid = F.silu(F.linear(h_normed.to(mlp_hc.input_mix_weight_down.weight.dtype), mlp_hc.input_mix_weight_down.weight) / HC)
    mix_w = torch.sigmoid(F.linear(mix_mid, mlp_hc.input_mix_weight_up.weight)).float()  # [B, T, HC*D]
    mix_w_4d = mix_w.view(B, T, HC, D)
    hc_w_4d = hc_w.view(1, 1, HC, D)
    # Effective gain per stream c: a_inj[b,t,c] * mix_w[b,t,c,d] * hc_w[c,d] * r[b,t] / HC
    eff_gain = (a_inj.float().unsqueeze(-1) * mix_w_4d * hc_w_4d).mean(dim=2) * r  # [B, T, D]
    return eff_gain


@torch.no_grad()
def compute_head_to_parent_steering(
    pre_o: torch.Tensor,      # [N, H, hd] fp32
    o_w: torch.Tensor,        # [D, H*hd] fp32
    eff_gain: torch.Tensor,   # [N, D] fp32
    r_w: torch.Tensor,        # [P, D] fp32
    chunk_n: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact per-head router logit steering `Delta_logit[n, h, p] = ((pre_o[n,h] @ W_o_h^T) * eff_gain[n]) @ W_router^T`.

    Returns `(mean_abs [H, P], mean_signed [H, P])` on `pre_o.device` in fp32 without materializing huge `[N, H, P]`.
    """
    N, H, hd = pre_o.shape
    P, D = r_w.shape
    o_3d = o_w.view(D, H, hd)  # [D, H, hd]
    abs_acc = torch.zeros((H, P), dtype=torch.float64, device=pre_o.device)
    sgn_acc = torch.zeros((H, P), dtype=torch.float64, device=pre_o.device)
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        # v_h: [n, H, D]
        vh = torch.einsum("nhk,dhk->nhd", pre_o[i0:i1], o_3d)
        vh_g = vh * eff_gain[i0:i1].unsqueeze(1)  # [n, H, D]
        # d_logit: [n, H, P]
        dl = torch.einsum("nhd,pd->nhp", vh_g, r_w)
        abs_acc += dl.abs().double().sum(dim=0)
        sgn_acc += dl.double().sum(dim=0)
    denom = max(float(N), 1.0)
    return (abs_acc / denom).float(), (sgn_acc / denom).float()


@torch.no_grad()
def compute_head_to_parent_exact_single(
    pre_o: torch.Tensor,      # [B, H, hd] fp32
    o_w: torch.Tensor,        # [D, H*hd] fp32
    eff_gain: torch.Tensor,   # [B, D] fp32
    r_w: torch.Tensor,        # [P, D] fp32
) -> torch.Tensor:
    """Return exact `[B, H, P]` steering tensor for a small batch (e.g. toy decision tips)."""
    _, H, hd = pre_o.shape
    D = r_w.shape[1]
    o_3d = o_w.view(D, H, hd)
    vh = torch.einsum("bhk,dhk->bhd", pre_o, o_3d)
    vh_g = vh * eff_gain.unsqueeze(1)
    return torch.einsum("bhd,pd->bhp", vh_g, r_w)


@torch.no_grad()
def top_svd_basis(X: torch.Tensor, k: int, max_rows: int = 2048) -> Tuple[np.ndarray, np.ndarray, float]:
    """Deterministic top-`k` right singular vectors `[k, D]` (fp16), top-256 singular values `[256]`, and eff_rank."""
    N, D = X.shape
    if N > max_rows:
        step = max(1, N // max_rows)
        X = X[::step][:max_rows]
    Xf = X.float()
    if Xf.shape[0] < 2:
        return np.zeros((k, D), dtype=np.float16), np.zeros(256, dtype=np.float32), 1.0
    # Center-free exact SVD (preserves zero-mean / sign-cancellation directions faithfully!)
    _, S, Vh = torch.linalg.svd(Xf, full_matrices=False)
    e = S * S
    tot = float(e.sum().item())
    if tot <= 1e-12:
        return np.zeros((k, D), dtype=np.float16), np.zeros(256, dtype=np.float32), 1.0
    p = (e / tot).clamp_min(1e-15)
    eff = float(math.exp(float(-(p * p.log()).sum().item())))
    k_use = min(k, Vh.shape[0])
    basis = np.zeros((k, D), dtype=np.float16)
    basis[:k_use] = Vh[:k_use].cpu().numpy().astype(np.float16)
    s_out = np.zeros(256, dtype=np.float32)
    s_n = min(256, S.shape[0])
    s_out[:s_n] = S[:s_n].cpu().numpy().astype(np.float32)
    return basis, s_out, eff


@torch.no_grad()
def run_attention_microscope(
    layer: Any,
    h_in: torch.Tensor,            # [B, T, D]
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    indexed_mask: Any,
    conv_mask: Optional[torch.Tensor],
    want_full_weights: bool = True,
) -> Dict[str, Any]:
    """Run exact official Qwen4 linear/full attention and capture rich Bookmark telemetry.

    Returns dict with:
      - `out`: `[B, T, D]` exact attention output
      - `pre_o`: `[B, T, H, hd]` fp32 pre-output-projection per-head vectors (`o_proj(pre_o) == out`!)
      - For `full_attention`: `attn_weights`: `[B, H, T, T]` fp32 exact post-softmax attention weights
      - For `linear_attention`: `retention`: `[B, T, H]` fp32 `exp(g)` in `(0, 1]`, `beta`: `[B, T, H]` fp32 write gate
    """
    pre_o_box: List[torch.Tensor] = []
    if layer.layer_type == "linear_attention":
        mod = layer.linear_attn
        n_heads = mod.num_v_heads
        h_dim = mod.head_v_dim
        b_box: List[torch.Tensor] = []
        a_box: List[torch.Tensor] = []

        def _pre_o_hook(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
            x = args[0]
            pre_o_box.append(x.float().view(*x.shape[:-1], n_heads, h_dim))

        def _b_hook(_m: nn.Module, _args: Tuple[torch.Tensor, ...], out_t: torch.Tensor) -> None:
            b_box.append(out_t.float())

        def _a_hook(_m: nn.Module, _args: Tuple[torch.Tensor, ...], out_t: torch.Tensor) -> None:
            a_box.append(out_t.float())

        h1 = mod.out_proj.register_forward_pre_hook(_pre_o_hook)
        h2 = mod.in_proj_b.register_forward_hook(_b_hook)
        h3 = mod.in_proj_a.register_forward_hook(_a_hook)
        try:
            out = mod(h_in, cache=None, attention_mask=conv_mask)
        finally:
            h1.remove()
            h2.remove()
            h3.remove()

        beta = torch.sigmoid(b_box[0])  # [B, T, H]
        g = -mod.A_log.float().exp() * F.softplus(a_box[0] + mod.dt_bias.float())  # [B, T, H] <= 0
        retention = torch.exp(g).clamp(0.0, 1.0)
        return {
            "out": out,
            "pre_o": pre_o_box[0],
            "attn_weights": None,
            "retention": retention,
            "beta": beta,
        }
    else:
        mod = layer.self_attn
        n_heads = mod.config.num_attention_heads
        h_dim = mod.head_dim

        def _pre_o_hook(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
            x = args[0]
            pre_o_box.append(x.float().view(*x.shape[:-1], n_heads, h_dim))

        old_impl = mod.config._attn_implementation
        if want_full_weights:
            mod.config._attn_implementation = "eager"
        h1 = mod.o_proj.register_forward_pre_hook(_pre_o_hook)
        try:
            out, attn_w = mod(h_in, position_embeddings, attention_mask=indexed_mask, cache=None)
        finally:
            h1.remove()
            mod.config._attn_implementation = old_impl
        return {
            "out": out,
            "pre_o": pre_o_box[0],
            "attn_weights": attn_w.float() if attn_w is not None else None,
            "retention": None,
            "beta": None,
        }


def run_smoke_test() -> None:
    """Verify exact 0.0 head-to-parent steering sum parity, dual sign-door identity, and SVD determinism."""
    set_exact_det()
    N, H, hd, D, P, C = 24, 8, 16, 64, 12, 32
    pre_o = torch.randn(N, H, hd)
    o_w = torch.randn(D, H * hd)
    eff_gain = torch.randn(N, D)
    r_w = torch.randn(P, D)

    # 1. Exact head-to-parent steering sum parity: sum_h Delta_logit[n,h,p] == ((a_out * eff_gain) @ r_w^T)[n,p]
    a_out = F.linear(pre_o.reshape(N, H * hd), o_w)  # [N, D]
    ref_shift = (a_out * eff_gain) @ r_w.T  # [N, P]
    dl_exact = compute_head_to_parent_exact_single(pre_o, o_w, eff_gain, r_w)  # [N, H, P]
    diff_steer = float((dl_exact.sum(dim=1) - ref_shift).abs().max().item())
    rel_steer = diff_steer / max(float(ref_shift.abs().max().item()), 1e-8)
    assert rel_steer < 1e-5, f"Head->Parent steering sum mismatch: abs={diff_steer}, rel={rel_steer}"

    # Verify chunked aggregator matches exact
    m_abs, m_sgn = compute_head_to_parent_steering(pre_o, o_w, eff_gain, r_w, chunk_n=7)
    assert float((m_abs - dl_exact.abs().mean(dim=0)).abs().max().item()) < 1e-4
    assert float((m_sgn - dl_exact.mean(dim=0)).abs().max().item()) < 1e-4

    # 2. Exact Dual Sign-Door reconstruction: (+x+) + (-x-) + mixed == full SwiGLU output!
    g = torch.randn(N, C)
    u = torch.randn(N, C)
    a = F.silu(g) * u
    m_pp = (g > 0) & (u > 0)
    m_nn = (g < 0) & (u < 0)
    m_mx = ~(m_pp | m_nn)
    recon = a * m_pp.float() + a * m_nn.float() + a * m_mx.float()
    diff_sd = float((a - recon).abs().max().item())
    assert diff_sd == 0.0, f"Dual sign door reconstruction mismatch: {diff_sd}"

    # 3. Deterministic SVD basis
    b1, s1, e1 = top_svd_basis(a_out, k=16)
    b2, s2, e2 = top_svd_basis(a_out, k=16)
    assert float(np.max(np.abs(b1.astype(np.float32) - b2.astype(np.float32)))) == 0.0
    assert e1 == e2

    print(
        f"[bookmark_microscope_qwen4 SMOKE PASS] "
        f"steer_sum_diff={diff_steer:.2e} sign_door_diff={diff_sd:.1f} svd_det=0.0 eff_rank={e1:.2f}"
    )


@torch.no_grad()
def run_microscope(args: argparse.Namespace) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.time()
    print(f"[microscope] dev={dev} dtype={dtype} bf16={use_bf16} repo={args.repo_id}", flush=True)

    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextNGramEmbedding,
        Qwen4MoeTextRotaryEmbedding,
        _build_layer_multipliers,
        _find_nth_prime_after,
    )

    cache_dir, raw_cfg, wm = ensure_qwen4_cached(args.repo_id, Path(args.cache_dir))
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tokenizer = load_qwen4_tokenizer(cache_dir)
    prefix_len = get_chat_prefix_len(tokenizer)
    print(f"[microscope] tokenizer={type(tokenizer).__name__} shared_chat_prefix_len={prefix_len}", flush=True)

    # STRICT FIREWALL: Load ONLY Half-A (360 undifferentiated prompts) + 8 human-readable toy prompts!
    # Half-B = 0 touched, Holdout = 0 touched!
    prompts_a, _, _ = select_stratified_prompts(Path(args.suite_path), per_ring_a=args.per_ring_a, per_ring_b=1)
    ids_a, mask_a, last_a, _ = tokenize_batch(tokenizer, prompts_a, max_len=args.max_len)
    ids_toy, mask_toy, last_toy, ans_toy = tokenize_batch(tokenizer, TOY_BOOKMARK_PROMPTS, max_len=args.max_len)
    Ba, Ta = ids_a.shape
    Bt, Tt = ids_toy.shape
    print(f"[microscope] Firewall OK: Half-A=({Ba},{Ta}) | Toy=({Bt},{Tt}) | Half-B=0 | Holdout=0", flush=True)

    # Decode exact token strings for each toy prompt so word-to-word attention maps are 100% readable!
    toy_tok_strs: List[List[str]] = []
    for bi in range(Bt):
        L_i = int(last_toy[bi].item()) + 1
        toy_tok_strs.append([tokenizer.decode([int(ids_toy[bi, t].item())]) for t in range(L_i)])

    R = text_cfg.num_hidden_layers       # 40
    D = text_cfg.hidden_size             # 2048
    HC = text_cfg.hc_count               # 4
    P = text_cfg.num_experts             # 256
    C = text_cfg.moe_intermediate_size   # 512
    S = text_cfg.shared_expert_intermediate_size  # 512
    H_max = max(text_cfg.num_attention_heads, text_cfg.linear_num_value_heads)  # 32
    K_svd_main = 96
    K_svd_spec = 64
    K_tr = 16

    # Embed once on GPU
    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    h_a = F.embedding(ids_a.to(dev), w_emb).repeat(1, 1, HC)
    h_a_nople = h_a.clone()
    h_toy = F.embedding(ids_toy.to(dev), w_emb).repeat(1, 1, HC)
    h_toy_nople = h_toy.clone()
    del w_emb, emb_sd
    torch.cuda.empty_cache()

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)

    def _make_pe(Bx: int, Tx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
        d0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        pe = rotary(d0, pos)
        return (pe[0], pe[1])

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        d0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": d0, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    pe_a = _make_pe(Ba, Ta)
    pe_toy = _make_pe(Bt, Tt)
    del rotary

    pos_a = torch.arange(Ta).unsqueeze(0).expand(Ba, Ta)
    valid_a_bool = mask_a.bool()
    nonsink_a_bool = valid_a_bool & (pos_a >= max(1, prefix_len))
    dec_a_bool = pos_a == last_a.unsqueeze(1)
    n_ns_a = int(nonsink_a_bool.sum().item())
    seq_of_ns_a = torch.arange(Ba).unsqueeze(1).expand(Ba, Ta)[nonsink_a_bool]

    mb = int(args.micro_batch)

    # ---- Allocate 100% Blind Half-A Microscope Arrays ----
    bk_valid = np.zeros((R, H_max), dtype=bool)
    bk_is_full = np.zeros((R, H_max), dtype=bool)
    bk_all_amp = np.zeros((R, H_max), dtype=np.float32)
    bk_dec_amp = np.zeros((R, H_max), dtype=np.float32)
    bk_dec_cv = np.zeros((R, H_max), dtype=np.float32)
    bk_reach_dist = np.zeros((R, H_max), dtype=np.float32)       # Full: mean attended distance; Lin: mean half-life
    bk_long_frac = np.zeros((R, H_max), dtype=np.float32)        # Full: frac attn >=4 tok back (non-prefix); Lin: frac exp(g)>0.90
    bk_sharpness = np.zeros((R, H_max), dtype=np.float32)        # Full: 1 - norm entropy; Lin: mean write gate beta
    bk_prefix_sink_frac = np.zeros((R, H_max), dtype=np.float32) # Full: frac attn on system prefix; Lin: 1 - mean exp(g)
    bk_ple_dep = np.zeros((R, H_max), dtype=np.float32)          # Per-head causal shift from PLE ON vs PLE OFF!
    bk_mass = np.zeros((R, H_max), dtype=np.float32)

    # Exact Head -> Parent causal steering [R, H_max, P]!
    h2p_abs = np.zeros((R, H_max, P), dtype=np.float16)
    h2p_signed = np.zeros((R, H_max, P), dtype=np.float16)
    h2p_dec_abs = np.zeros((R, H_max, P), dtype=np.float16)

    # Explicit Parents [R, P]
    par_freq = np.zeros((R, P), dtype=np.float32)
    par_mean_w = np.zeros((R, P), dtype=np.float32)
    par_breadth = np.zeros((R, P), dtype=np.float32)
    par_ple_dep = np.zeros((R, P), dtype=np.float32)
    par_long_bk_drive = np.zeros((R, P), dtype=np.float32)
    par_local_bk_drive = np.zeros((R, P), dtype=np.float32)
    par_trans_idx = np.zeros((R - 1, P, K_tr), dtype=np.int16)
    par_trans_val = np.zeros((R - 1, P, K_tr), dtype=np.float16)

    # Real Split Dual Sign Doors (`+x+` vs `-x-` SEPARATELY!) per Child [R, P, C]
    ch_pp_abs = np.zeros((R, P, C), dtype=np.float16)
    ch_nn_abs = np.zeros((R, P, C), dtype=np.float16)
    ch_pp_breadth = np.zeros((R, P, C), dtype=np.float16)
    ch_nn_breadth = np.zeros((R, P, C), dtype=np.float16)
    ch_pp_ple_dep = np.zeros((R, P, C), dtype=np.float16)
    ch_nn_ple_dep = np.zeros((R, P, C), dtype=np.float16)
    ch_gate_q999 = np.zeros((R, P, C), dtype=np.float16)  # Half-A locked 99.9th clamp threshold!
    ch_out_norm = np.zeros((R, P, C), dtype=np.float16)

    # Shared Folds [R, S] (Dual Sign Doors + Half-A 99.9th clamp!)
    sh_pp_abs = np.zeros((R, S), dtype=np.float32)
    sh_nn_abs = np.zeros((R, S), dtype=np.float32)
    sh_pp_ple_dep = np.zeros((R, S), dtype=np.float32)
    sh_nn_ple_dep = np.zeros((R, S), dtype=np.float32)
    sh_gate_q999 = np.zeros((R, S), dtype=np.float32)
    sh_out_norm = np.zeros((R, S), dtype=np.float32)

    # Actual Coupled Transport Subspace SVD Bases (NOT discarded!)
    svd_attn_basis = np.zeros((R, K_svd_main, D), dtype=np.float16)
    svd_routed_basis = np.zeros((R, K_svd_main, D), dtype=np.float16)
    svd_shared_basis = np.zeros((R, K_svd_main, D), dtype=np.float16)
    svd_ple_delta_basis = np.zeros((R, K_svd_spec, D), dtype=np.float16)
    svd_long_bk_basis = np.zeros((R, K_svd_spec, D), dtype=np.float16)
    svd_local_bk_basis = np.zeros((R, K_svd_spec, D), dtype=np.float16)

    svd_attn_s = np.zeros((R, 256), dtype=np.float32)
    svd_routed_s = np.zeros((R, 256), dtype=np.float32)
    svd_shared_s = np.zeros((R, 256), dtype=np.float32)
    svd_ple_delta_s = np.zeros((R, 256), dtype=np.float32)
    r_resid_er = np.zeros(R, dtype=np.float32)
    r_shared_er = np.zeros(R, dtype=np.float32)
    r_attn_er = np.zeros(R, dtype=np.float32)
    r_routed_er = np.zeros(R, dtype=np.float32)
    r_ple_delta_er = np.zeros(R, dtype=np.float32)
    r_no_dc = np.zeros(R, dtype=bool)

    # Human-readable Toy Microscope Log
    toy_layers_report: List[Dict[str, Any]] = []
    prev_par_tok_w: Optional[torch.Tensor] = None

    for L in range(R):
        tl = time.time()
        prefix = f"model.language_model.layers.{L}."
        sd_raw = load_tensors_by_prefix(cache_dir, wm, [prefix], device=str(dev))
        sd_local = {
            k[len(prefix) :]: (v if ("A_log" in k or "dt_bias" in k) else v.to(dtype=dtype))
            for k, v in sd_raw.items()
        }
        del sd_raw

        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=L)
        if layer.ple is not None:
            layer.ple.ple_embedding = None
        layer.load_state_dict(sd_local, strict=False, assign=True)
        layer.eval()
        del sd_local

        # Layer 1 PLE (`20.5B` N-gram table) — apply to healthy `h_a` & `h_toy`, keep `h_a_nople` & `h_toy_nople` clean!
        if layer.ple is not None:
            ple_helper = object.__new__(Qwen4MoeTextNGramEmbedding)
            ple_helper.layer_idx = L
            ple_helper.ngram_size = text_cfg.ngram_size
            ple_helper.context_len = text_cfg.ngram_size - 1
            ple_helper.heads_per_ngram = text_cfg.heads_per_ngram
            ple_helper.ngram_heads = (text_cfg.ngram_size - 1) * text_cfg.heads_per_ngram
            ple_helper.ple_layer_index = text_cfg.ple_layer_ids.index(L + 1)
            ple_helper.unigram_vocab_size = text_cfg.vocab_size
            ple_helper.ngram_vocab_size_base = text_cfg.ngram_vocab_size_base
            ple_helper.seed = text_cfg.seed
            ple_helper.eos_token_id = text_cfg.eos_token_id[0] if isinstance(text_cfg.eos_token_id, list) else text_cfg.eos_token_id
            hv, ho, tot = [], [], 0
            for hi in range(ple_helper.ngram_heads):
                sz = _find_nth_prime_after(ple_helper.ngram_vocab_size_base - 1, ple_helper.ple_layer_index * ple_helper.ngram_heads + hi + 1)
                hv.append(sz)
                ho.append(tot)
                tot += sz
            lm_key = f"{prefix}ple.ple_embedding.layer_multipliers"
            if lm_key in wm:
                ple_helper.layer_multipliers = load_tensors_by_prefix(cache_dir, wm, [lm_key], exclude_substrings=())[lm_key].cpu().long()
            else:
                ple_helper.layer_multipliers = _build_layer_multipliers(
                    ple_helper.unigram_vocab_size, ple_helper.ngram_size, ple_helper.ple_layer_index, ple_helper.seed
                )
            ple_helper.ngram_heads_vocab_sizes = torch.tensor(hv, dtype=torch.long)
            ple_helper.ngram_heads_offsets = torch.tensor(ho, dtype=torch.long)
            ple_helper._shift_right_ignore_eos = Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos.__get__(ple_helper)

            n_parts = int(text_cfg.split_ngram_parts)
            shard_specs = [
                (cache_dir / wm[f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight"], f"{prefix}ple.ple_embedding.ngram_embedding.shard_{sk}.weight")
                for sk in range(n_parts)
            ]
            eos_id = ple_helper.eos_token_id
            # Reuse cached Half-A PLE embeddings if present on persistent Modal volume!
            ple_cache_micro = Path(args.out_dir) / f"ple_emb_micro_a{Ba}_t{Ta}_toy{Bt}_{Tt}.pt"
            if ple_cache_micro.exists():
                print(f"[L{L:02d}] Loading cached microscope PLE embeddings from {ple_cache_micro}", flush=True)
                blob = torch.load(ple_cache_micro, map_location="cpu", weights_only=True)
                ng_emb_a, ng_emb_toy = blob["a"].to(dtype), blob["toy"].to(dtype)
            else:
                t_ple = time.time()
                ng_ids_a = compute_qwen4_ngram_ids(ple_helper, ids_a, conv_mask=mask_a.bool(), eos_token_id=eos_id)
                ng_ids_toy = compute_qwen4_ngram_ids(ple_helper, ids_toy, conv_mask=mask_toy.bool(), eos_token_id=eos_id)
                ng_emb_a, ng_emb_toy = sharded_ngram_gather_multi(
                    [ng_ids_a, ng_ids_toy], [mask_a.bool(), mask_toy.bool()], shard_specs, dtype=dtype
                )
                print(f"[L{L:02d}] PLE ONE-PASS gather (Half-A+Toy) finished in {time.time()-t_ple:.1f}s!", flush=True)
                Path(args.out_dir).mkdir(parents=True, exist_ok=True)
                torch.save({"a": ng_emb_a.cpu(), "toy": ng_emb_toy.cpu()}, ple_cache_micro)

            def _apply_ple(h_buf: torch.Tensor, ng_emb: torch.Tensor, mask_x: torch.Tensor) -> None:
                ple_m = layer.ple
                Bx = h_buf.shape[0]
                for i0 in range(0, Bx, mb):
                    i1 = min(i0 + mb, Bx)
                    hx = h_buf[i0:i1].to(dev)
                    ex = ng_emb[i0:i1].to(dev)
                    _, cm_sub = _make_mb_masks(mask_x[i0:i1])
                    key_n = ple_m.norm_key(ple_m.key_proj(ex)).unflatten(-1, (HC, D))
                    val = ple_m.value_proj(ex)
                    q_n = ple_m.norm_query(hx).unflatten(-1, (HC, D))
                    gate = (key_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(D)
                    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                    gv = torch.sigmoid(gate) * val.unsqueeze(-2)
                    gv_n = ple_m.norm_conv(gv.flatten(-2))
                    gv_f = gv.flatten(-2)
                    if cm_sub is not None:
                        gv_f = gv_f * cm_sub.unsqueeze(-1).to(gv_f.dtype)
                        gv_n = gv_n * cm_sub.unsqueeze(-1).to(gv_n.dtype)
                    h_buf[i0:i1] = hx + gv_f + ple_m._short_conv(gv_n, None)

            _apply_ple(h_a, ng_emb_a, mask_a)
            _apply_ple(h_toy, ng_emb_toy, mask_toy)
            del ng_emb_a, ng_emb_toy
            layer.ple = None

        is_full = layer.layer_type != "linear_attention"
        n_heads = text_cfg.num_attention_heads if is_full else text_cfg.linear_num_value_heads
        h_dim = text_cfg.head_dim if is_full else text_cfg.linear_value_head_dim
        bk_valid[L, :n_heads] = True
        bk_is_full[L, :n_heads] = is_full
        o_w = (layer.self_attn.o_proj.weight if is_full else layer.linear_attn.out_proj.weight).float()  # [D, H*hd]
        r_w = layer.mlp.gate.weight.float()  # [P, D]
        attn_total_p = sum(p.numel() for p in (layer.self_attn if is_full else layer.linear_attn).parameters())
        bk_mass[L, :n_heads] = float(attn_total_p) / float(n_heads)

        # ---- PART A: 8 Concrete Toy Prompts (Readable Word-to-Word Bookmarks + Exact Head->Parent Steering!) ----
        idx_toy_m, cm_toy_m = _make_mb_masks(mask_toy)
        a_in_t, hyper_at, a_inj_t = layer.attn_hyper_connection(h_toy)
        t_attn = run_attention_microscope(layer, a_in_t, pe_toy, idx_toy_m, cm_toy_m, want_full_weights=is_full)
        h_post_at = hyper_at + (t_attn["out"].unsqueeze(-2) * a_inj_t.unsqueeze(-1)).flatten(-2)
        eff_g_t = compute_hyper_effective_gain(layer.mlp_hyper_connection, h_post_at, a_inj_t)  # [Bt, Tt, D]
        m_in_t, hyper_mt, m_inj_t = layer.mlp_hyper_connection(h_post_at)
        # Decision-tip exact Head->Parent steering & top-K routed Parents on each toy prompt!
        b_arange = torch.arange(Bt, device=dev)
        dec_idx_t = last_toy.to(dev)
        pre_o_dec_t = t_attn["pre_o"][b_arange, dec_idx_t]      # [Bt, H, hd]
        eff_g_dec_t = eff_g_t[b_arange, dec_idx_t]              # [Bt, D]
        dl_toy = compute_head_to_parent_exact_single(pre_o_dec_t, o_w, eff_g_dec_t, r_w)  # [Bt, H, P]
        _, rw_t_dec, se_t_dec = layer.mlp.gate(m_in_t[b_arange, dec_idx_t])  # [Bt, top_k]

        # Record concise readable report for ALL 10 Full-Attention layers + key DeltaNet layers (L0, 10, 20, 30, 38)
        if is_full or L in (0, 10, 20, 30, 34, 38):
            per_toy: Dict[str, Any] = {}
            for bi, tp in enumerate(TOY_BOOKMARK_PROMPTS):
                L_i = int(last_toy[bi].item()) + 1
                dec_p = L_i - 1
                toks_i = toy_tok_strs[bi]
                top_parents = [
                    {"parent": int(se_t_dec[bi, k].item()), "w": round(float(rw_t_dec[bi, k].item()), 4)}
                    for k in range(se_t_dec.shape[1])
                ]
                # Top-6 (head -> active parent) positive steering pushes into the actually-fired top-K Parents!
                fired_p = [tp_["parent"] for tp_ in top_parents]
                dl_fired = dl_toy[bi, :, fired_p]  # [H, K]
                flat_v, flat_ix = torch.topk(dl_fired.reshape(-1), k=min(8, dl_fired.numel()))
                K_f = len(fired_p)
                top_pushes = []
                for v_i, ix_i in zip(flat_v.tolist(), flat_ix.tolist()):
                    hi_ = ix_i // K_f
                    pi_ = fired_p[ix_i % K_f]
                    entry: Dict[str, Any] = {"head": int(hi_), "parent": int(pi_), "d_logit": round(float(v_i), 3)}
                    if is_full and t_attn["attn_weights"] is not None:
                        # Which exact words did this head bookmark at the answer step?
                        aw = t_attn["attn_weights"][bi, hi_, dec_p, :L_i]  # [L_i]
                        # Exclude shared system prefix to show content bookmarks clearly (also report prefix total)
                        pref_sum = float(aw[: min(prefix_len, L_i)].sum().item())
                        content_aw = aw.clone()
                        content_aw[: min(prefix_len, L_i)] = 0.0
                        tv_w, ti_w = torch.topk(content_aw, k=min(4, L_i))
                        entry["prefix_attn"] = round(pref_sum, 3)
                        entry["top_words"] = [
                            [toks_i[int(pos_)], int(pos_), round(float(wt_), 3)]
                            for wt_, pos_ in zip(tv_w.tolist(), ti_w.tolist())
                            if wt_ > 0.01
                        ]
                    elif t_attn["retention"] is not None:
                        entry["retention"] = round(float(t_attn["retention"][bi, dec_p, hi_].item()), 4)
                        entry["beta"] = round(float(t_attn["beta"][bi, dec_p, hi_].item()), 4)
                    top_pushes.append(entry)

                # For Full-Attn: also report word-level Bookmark pile-up (how many heads put >=10% content attn on each word!)
                word_pileup = []
                if is_full and t_attn["attn_weights"] is not None:
                    aw_all = t_attn["attn_weights"][bi, :, dec_p, :L_i]  # [H, L_i]
                    for pos_ in range(min(prefix_len, L_i), L_i):
                        col = aw_all[:, pos_]
                        n_ge10 = int((col >= 0.10).sum().item())
                        tot_w = float(col.sum().item())
                        if n_ge10 >= 1 or tot_w >= 0.30:
                            heads_here = (col >= 0.10).nonzero(as_tuple=False).squeeze(-1).tolist()
                            word_pileup.append(
                                {
                                    "pos": pos_,
                                    "word": toks_i[pos_],
                                    "n_heads_ge10pct": n_ge10,
                                    "sum_attn_across_heads": round(tot_w, 3),
                                    "heads": heads_here[:8],
                                }
                            )
                    word_pileup.sort(key=lambda z: -z["sum_attn_across_heads"])
                    word_pileup = word_pileup[:8]

                per_toy[tp["id"]] = {
                    "top_parents": top_parents[:4],
                    "top_head_to_parent_pushes": top_pushes[:6],
                    "word_bookmark_pileup": word_pileup,
                }
            toy_layers_report.append({"layer": L, "type": "full_qsa" if is_full else "deltanet", "prompts": per_toy})

        # Advance toy streams (PLE ON + PLE OFF)
        m_out_t = layer.mlp(m_in_t)
        h_toy = hyper_mt + (m_out_t.unsqueeze(-2) * m_inj_t.unsqueeze(-1)).flatten(-2)

        a_in_tn, hyper_atn, a_inj_tn = layer.attn_hyper_connection(h_toy_nople)
        a_out_tn = run_attention_microscope(layer, a_in_tn, pe_toy, idx_toy_m, cm_toy_m, want_full_weights=False)["out"]
        h_post_atn = hyper_atn + (a_out_tn.unsqueeze(-2) * a_inj_tn.unsqueeze(-1)).flatten(-2)
        m_in_tn, hyper_mtn, m_inj_tn = layer.mlp_hyper_connection(h_post_atn)
        m_out_tn = layer.mlp(m_in_tn)
        h_toy_nople = hyper_mtn + (m_out_tn.unsqueeze(-2) * m_inj_tn.unsqueeze(-1)).flatten(-2)
        del t_attn, eff_g_t, dl_toy

        # ---- PART B: 100% Blind Undifferentiated Half-A (360 prompts, ZERO labels!) ----
        ns_mlp_in = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_mlp_in_nople = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_attn_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_sh_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_routed_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_resid_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_ple_delta = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_pre_o = torch.empty((n_ns_a, n_heads, h_dim), dtype=torch.float32, device=dev)
        ns_eff_gain = torch.empty((n_ns_a, D), dtype=torch.float32, device=dev)

        dec_pre_o = torch.empty((Ba, n_heads, h_dim), dtype=torch.float32, device=dev)
        dec_eff_gain = torch.empty((Ba, D), dtype=torch.float32, device=dev)

        head_ns_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_dec_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_dec_sq_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_reach_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_long_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_sharp_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_sink_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_ple_num = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_ple_den = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_ns_cnt = 0
        head_dec_cnt = 0

        ns_ptr = 0
        dec_ptr = 0
        for i0 in range(0, Ba, mb):
            i1 = min(i0 + mb, Ba)
            B_sub = i1 - i0
            hx = h_a[i0:i1].to(dev)
            hx_np = h_a_nople[i0:i1].to(dev)
            pe_sub = (pe_a[0][i0:i1].to(dev), pe_a[1][i0:i1].to(dev))
            idx_sub, cm_sub = _make_mb_masks(mask_a[i0:i1])

            # Healthy PLE-ON stream
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            a_res = run_attention_microscope(layer, a_in, pe_sub, idx_sub, cm_sub, want_full_weights=is_full)
            a_out = a_res["out"]
            pre_o_sub = a_res["pre_o"]  # [B_sub, Ta, H, hd] fp32
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            eff_g_sub = compute_hyper_effective_gain(layer.mlp_hyper_connection, h_post_a, a_inj)  # [B_sub, Ta, D]

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
            m_flat = m_in.view(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw, se = layer.mlp.gate(m_flat)
            rt_o = layer.mlp.experts(m_flat, se, rw)
            m_out = (rt_o + sh_o).view(B_sub, Ta, D)
            h_next = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            h_a[i0:i1] = h_next

            # Parallel PLE-OFF stream (for exact blind static-lookup delta!)
            a_in_np, hyper_np, a_inj_np = layer.attn_hyper_connection(hx_np)
            a_res_np = run_attention_microscope(layer, a_in_np, pe_sub, idx_sub, cm_sub, want_full_weights=False)
            a_out_np = a_res_np["out"]
            pre_o_np = a_res_np["pre_o"]
            h_post_np = hyper_np + (a_out_np.unsqueeze(-2) * a_inj_np.unsqueeze(-1)).flatten(-2)
            m_in_np, hyper_m_np, m_inj_np = layer.mlp_hyper_connection(h_post_np)
            m_out_np = layer.mlp(m_in_np)
            h_next_np = hyper_m_np + (m_out_np.unsqueeze(-2) * m_inj_np.unsqueeze(-1)).flatten(-2)
            h_a_nople[i0:i1] = h_next_np

            ns_m = nonsink_a_bool[i0:i1].to(dev)
            dec_m = dec_a_bool[i0:i1].to(dev)
            n_here = int(ns_m.sum().item())
            if n_here > 0:
                po_ns = pre_o_sub[ns_m]        # [n_here, H, hd]
                po_np_ns = pre_o_np[ns_m]
                hn_ns = po_ns.norm(dim=-1)     # [n_here, H]
                head_ns_sum += hn_ns.double().sum(dim=0)
                head_ple_num += (po_ns - po_np_ns).norm(dim=-1).double().sum(dim=0)
                head_ple_den += (hn_ns + po_np_ns.norm(dim=-1)).double().sum(dim=0)
                head_ns_cnt += n_here

                # Real Bookmark reach / sharpness / sink stats!
                if is_full and a_res["attn_weights"] is not None:
                    aw = a_res["attn_weights"]  # [B_sub, H, Ta, Ta]
                    # Compute per-(b,t) stats for non-sink positions vectorized!
                    b_idx, t_idx = ns_m.nonzero(as_tuple=True)
                    aw_ns = aw[b_idx, :, t_idx, :]  # [n_here, H, Ta]
                    k_pos = torch.arange(Ta, device=dev).unsqueeze(0)  # [1, Ta]
                    q_pos = t_idx.unsqueeze(1)  # [n_here, 1]
                    dist = (q_pos - k_pos).clamp_min(0).float().unsqueeze(1)  # [n_here, 1, Ta]
                    is_pref = (k_pos < prefix_len).unsqueeze(1)  # [1, 1, Ta]
                    is_long = ((q_pos - k_pos) >= 4) & (k_pos >= prefix_len)  # [n_here, Ta]
                    sink_f = (aw_ns * is_pref.float()).sum(dim=-1)  # [n_here, H]
                    long_f = (aw_ns * is_long.unsqueeze(1).float()).sum(dim=-1)
                    # Content-only mean distance (exclude prefix sink so reach reflects real word-to-word links!)
                    cont_w = aw_ns * (~is_pref).float()
                    cont_sum = cont_w.sum(dim=-1).clamp_min(1e-6)
                    mean_d = (cont_w * dist).sum(dim=-1) / cont_sum
                    # Sharpness = 1 - normalized entropy over valid causal positions
                    ent = -(aw_ns.clamp_min(1e-9) * aw_ns.clamp_min(1e-9).log()).sum(dim=-1)
                    max_ent = torch.log((t_idx.float() + 1.0).clamp_min(2.0)).unsqueeze(1)
                    sharp = (1.0 - ent / max_ent).clamp(0.0, 1.0)
                    head_reach_sum += mean_d.double().sum(dim=0)
                    head_long_sum += long_f.double().sum(dim=0)
                    head_sharp_sum += sharp.double().sum(dim=0)
                    head_sink_sum += sink_f.double().sum(dim=0)
                elif a_res["retention"] is not None:
                    ret_ns = a_res["retention"][ns_m]  # [n_here, H]
                    bet_ns = a_res["beta"][ns_m]       # [n_here, H]
                    # Memory half-life in tokens: -ln(2) / ln(ret) capped at 256
                    hl = (-0.693147 / ret_ns.clamp(1e-5, 0.9999).log()).clamp(0.0, 256.0)
                    head_reach_sum += hl.double().sum(dim=0)
                    head_long_sum += (ret_ns > 0.90).double().sum(dim=0)
                    head_sharp_sum += bet_ns.double().sum(dim=0)
                    head_sink_sum += (1.0 - ret_ns).double().sum(dim=0)

                ns_pre_o[ns_ptr : ns_ptr + n_here] = po_ns
                ns_eff_gain[ns_ptr : ns_ptr + n_here] = eff_g_sub[ns_m]
                ns_mlp_in[ns_ptr : ns_ptr + n_here] = m_in[ns_m]
                ns_mlp_in_nople[ns_ptr : ns_ptr + n_here] = m_in_np[ns_m]
                ns_attn_out[ns_ptr : ns_ptr + n_here] = a_out[ns_m]
                ns_sh_out[ns_ptr : ns_ptr + n_here] = sh_o.view(B_sub, Ta, D)[ns_m]
                ns_routed_out[ns_ptr : ns_ptr + n_here] = rt_o.view(B_sub, Ta, D)[ns_m]
                resid_on = h_next.view(B_sub, Ta, HC, D).mean(dim=2)[ns_m]
                resid_off = h_next_np.view(B_sub, Ta, HC, D).mean(dim=2)[ns_m]
                ns_resid_out[ns_ptr : ns_ptr + n_here] = resid_on
                ns_ple_delta[ns_ptr : ns_ptr + n_here] = (resid_on.float() - resid_off.float()).to(dtype)
                ns_ptr += n_here

            n_dec = int(dec_m.sum().item())
            if n_dec > 0:
                po_d = pre_o_sub[dec_m]
                hd_n = po_d.norm(dim=-1).double()
                head_dec_sum += hd_n.sum(dim=0)
                head_dec_sq_sum += (hd_n * hd_n).sum(dim=0)
                head_dec_cnt += n_dec
                dec_pre_o[dec_ptr : dec_ptr + n_dec] = po_d
                dec_eff_gain[dec_ptr : dec_ptr + n_dec] = eff_g_sub[dec_m]
                dec_ptr += n_dec

        assert ns_ptr == n_ns_a and dec_ptr == Ba
        denom_ns = max(float(head_ns_cnt), 1.0)
        bk_all_amp[L, :n_heads] = (head_ns_sum / denom_ns).cpu().numpy().astype(np.float32)
        dec_m_v = head_dec_sum / max(float(head_dec_cnt), 1.0)
        dec_var = (head_dec_sq_sum / max(float(head_dec_cnt), 1.0) - dec_m_v * dec_m_v).clamp_min(0.0)
        bk_dec_amp[L, :n_heads] = dec_m_v.cpu().numpy().astype(np.float32)
        bk_dec_cv[L, :n_heads] = (dec_var.sqrt() / dec_m_v.clamp_min(1e-6)).cpu().numpy().astype(np.float32)
        bk_reach_dist[L, :n_heads] = (head_reach_sum / denom_ns).cpu().numpy().astype(np.float32)
        bk_long_frac[L, :n_heads] = (head_long_sum / denom_ns).cpu().numpy().astype(np.float32)
        bk_sharpness[L, :n_heads] = (head_sharp_sum / denom_ns).cpu().numpy().astype(np.float32)
        bk_prefix_sink_frac[L, :n_heads] = (head_sink_sum / denom_ns).cpu().numpy().astype(np.float32)
        bk_ple_dep[L, :n_heads] = (head_ple_num / head_ple_den.clamp_min(1e-6)).cpu().numpy().astype(np.float32)

        # ---- Exact Head -> Parent Causal Steering [H, 256] on Blind Half-A! ----
        # Subsample up to 4096 evenly-spaced tokens for exact steering stats (0.0 deterministic, <20ms!)
        st_step = max(1, n_ns_a // 4096)
        m_abs_h2p, m_sgn_h2p = compute_head_to_parent_steering(
            ns_pre_o[::st_step], o_w, ns_eff_gain[::st_step], r_w
        )
        m_dec_h2p, _ = compute_head_to_parent_steering(dec_pre_o, o_w, dec_eff_gain, r_w)
        h2p_abs[L, :n_heads] = m_abs_h2p.cpu().numpy().astype(np.float16)
        h2p_signed[L, :n_heads] = m_sgn_h2p.cpu().numpy().astype(np.float16)
        h2p_dec_abs[L, :n_heads] = m_dec_h2p.cpu().numpy().astype(np.float16)

        # Split Long-Range Bookmark Drive vs Local-Filter Drive per Parent directly from `h2p_abs`!
        lf_t = torch.from_numpy(bk_long_frac[L, :n_heads]).to(dev)
        long_w = lf_t / lf_t.sum().clamp_min(1e-6)
        loc_w = (1.0 - lf_t) / (1.0 - lf_t).sum().clamp_min(1e-6)
        par_long_bk_drive[L] = (long_w.unsqueeze(1) * m_abs_h2p).sum(dim=0).cpu().numpy()
        par_local_bk_drive[L] = (loc_w.unsqueeze(1) * m_abs_h2p).sum(dim=0).cpu().numpy()

        # Also build exact Long-Bookmark vs Local-Bookmark output vectors for SVD subspaces!
        o_3d = o_w.view(D, n_heads, h_dim)
        # Partition heads cleanly by median `bk_long_frac` within this rung
        med_lf = float(np.median(bk_long_frac[L, :n_heads]))
        is_long_h = torch.from_numpy(bk_long_frac[L, :n_heads] >= med_lf).to(dev)
        sub_po = ns_pre_o[:: max(1, n_ns_a // 1024)]
        long_vecs = torch.einsum("nhk,dhk->nd", sub_po * is_long_h.view(1, n_heads, 1).float(), o_3d)
        local_vecs = torch.einsum("nhk,dhk->nd", sub_po * (~is_long_h).view(1, n_heads, 1).float(), o_3d)
        svd_long_bk_basis[L], _, _ = top_svd_basis(long_vecs, k=K_svd_spec)
        svd_local_bk_basis[L], _, _ = top_svd_basis(local_vecs, k=K_svd_spec)
        del long_vecs, local_vecs, sub_po, o_3d

        # ---- Explicit Parent Stats & Parent->Grandchild Transitions ----
        def _dense_w(x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            _, rw_k, idx_k = layer.mlp.gate(x_in)
            Wd = torch.zeros((x_in.shape[0], P), dtype=torch.float32, device=dev)
            Wd.scatter_(1, idx_k.long(), rw_k.float())
            return Wd, idx_k

        W_norm, idx_norm = _dense_w(ns_mlp_in)
        W_nople, _ = _dense_w(ns_mlp_in_nople)
        par_freq[L] = (W_norm > 0).float().mean(dim=0).cpu().numpy()
        par_mean_w[L] = W_norm.mean(dim=0).cpu().numpy()
        traj_w = torch.zeros((Ba, P), dtype=torch.float32, device=dev)
        traj_cnt = torch.zeros((Ba, 1), dtype=torch.float32, device=dev)
        seq_t = seq_of_ns_a.to(dev)
        traj_w.index_add_(0, seq_t, W_norm)
        traj_cnt.index_add_(0, seq_t, torch.ones((n_ns_a, 1), dtype=torch.float32, device=dev))
        traj_w = traj_w / traj_cnt.clamp_min(1.0)
        s1 = traj_w.sum(dim=0)
        s2 = (traj_w * traj_w).sum(dim=0)
        par_breadth[L] = torch.where(s1 > 1e-12, (s1 * s1) / (float(Ba) * s2.clamp_min(1e-12)), torch.zeros_like(s1)).clamp(0.0, 1.0).cpu().numpy()
        par_ple_dep[L] = ((W_norm - W_nople).abs().mean(dim=0) / (W_norm.mean(dim=0) + W_nople.mean(dim=0) + 1e-6)).clamp(0.0, 2.0).cpu().numpy()

        W_norm_cpu = W_norm.cpu()
        if prev_par_tok_w is not None:
            T_mat = (prev_par_tok_w.to(dev).T @ W_norm) / float(n_ns_a)
            tv_, ti_ = torch.topk(T_mat, k=min(K_tr, P), dim=1)
            par_trans_idx[L - 1] = ti_.cpu().numpy().astype(np.int16)
            par_trans_val[L - 1] = tv_.cpu().numpy().astype(np.float16)
        prev_par_tok_w = W_norm_cpu

        # ---- Shared Folds [S]: Real Split Dual Sign Doors (`+x+` vs `-x-`) + Half-A 99.9th Clamp! ----
        sh_g = F.linear(ns_mlp_in, layer.mlp.shared_expert.gate_proj.weight).float()
        sh_u = F.linear(ns_mlp_in, layer.mlp.shared_expert.up_proj.weight).float()
        sh_a = F.silu(sh_g) * sh_u
        sh_g_np = F.linear(ns_mlp_in_nople, layer.mlp.shared_expert.gate_proj.weight).float()
        sh_u_np = F.linear(ns_mlp_in_nople, layer.mlp.shared_expert.up_proj.weight).float()
        sh_a_np = F.silu(sh_g_np) * sh_u_np

        m_pp_s = (sh_g > 0) & (sh_u > 0)
        m_nn_s = (sh_g < 0) & (sh_u < 0)
        a_pp_s = sh_a * m_pp_s.float()
        a_nn_s = sh_a * m_nn_s.float()
        a_pp_snp = sh_a_np * ((sh_g_np > 0) & (sh_u_np > 0)).float()
        a_nn_snp = sh_a_np * ((sh_g_np < 0) & (sh_u_np < 0)).float()
        sh_pp_abs[L] = a_pp_s.abs().mean(dim=0).cpu().numpy()
        sh_nn_abs[L] = a_nn_s.abs().mean(dim=0).cpu().numpy()
        sh_pp_ple_dep[L] = ((a_pp_s - a_pp_snp).abs().mean(dim=0) / (a_pp_s.abs().mean(dim=0) + a_pp_snp.abs().mean(dim=0) + 1e-6)).cpu().numpy()
        sh_nn_ple_dep[L] = ((a_nn_s - a_nn_snp).abs().mean(dim=0) / (a_nn_s.abs().mean(dim=0) + a_nn_snp.abs().mean(dim=0) + 1e-6)).cpu().numpy()
        sh_gate_q999[L] = torch.quantile(sh_g.abs(), 0.999, dim=0).cpu().numpy()
        sh_out_norm[L] = layer.mlp.shared_expert.down_proj.weight.float().norm(dim=0).cpu().numpy()
        del sh_g, sh_u, sh_a, sh_g_np, sh_u_np, sh_a_np, a_pp_s, a_nn_s, a_pp_snp, a_nn_snp

        # ---- Routed MoE Children [256 x 512]: Real Split Dual Sign Doors + Half-A 99.9th Clamp! ----
        exp_gu = layer.mlp.experts.gate_up_proj
        exp_dn = layer.mlp.experts.down_proj
        ch_out_norm[L] = exp_dn.float().norm(dim=1).cpu().numpy().astype(np.float16)
        exp_mask = F.one_hot(idx_norm.long(), num_classes=P).any(dim=1)  # [n_ns_a, P]
        for e_id in range(P):
            tok_ids = exp_mask[:, e_id].nonzero(as_tuple=False).squeeze(1)
            if tok_ids.numel() == 0:
                continue
            xe = ns_mlp_in[tok_ids]
            xe_np = ns_mlp_in_nople[tok_ids]
            g_e, u_e = F.linear(xe, exp_gu[e_id]).float().chunk(2, dim=-1)
            a_e = F.silu(g_e) * u_e
            g_np, u_np = F.linear(xe_np, exp_gu[e_id]).float().chunk(2, dim=-1)
            a_np = F.silu(g_np) * u_np

            mpp = (g_e > 0) & (u_e > 0)
            mnn = (g_e < 0) & (u_e < 0)
            app = a_e * mpp.float()
            ann = a_e * mnn.float()
            app_np = a_np * ((g_np > 0) & (u_np > 0)).float()
            ann_np = a_np * ((g_np < 0) & (u_np < 0)).float()

            me_pp = app.abs().mean(dim=0)
            me_nn = ann.abs().mean(dim=0)
            ch_pp_abs[L, e_id] = me_pp.cpu().numpy().astype(np.float16)
            ch_nn_abs[L, e_id] = me_nn.cpu().numpy().astype(np.float16)
            ch_pp_breadth[L, e_id] = (app.abs() > 0.1 * me_pp.unsqueeze(0)).float().mean(dim=0).cpu().numpy().astype(np.float16)
            ch_nn_breadth[L, e_id] = (ann.abs() > 0.1 * me_nn.unsqueeze(0)).float().mean(dim=0).cpu().numpy().astype(np.float16)
            ch_pp_ple_dep[L, e_id] = ((app - app_np).abs().mean(dim=0) / (me_pp + app_np.abs().mean(dim=0) + 1e-6)).clamp(0.0, 2.0).cpu().numpy().astype(np.float16)
            ch_nn_ple_dep[L, e_id] = ((ann - ann_np).abs().mean(dim=0) / (me_nn + ann_np.abs().mean(dim=0) + 1e-6)).clamp(0.0, 2.0).cpu().numpy().astype(np.float16)
            if tok_ids.numel() >= 8:
                ch_gate_q999[L, e_id] = torch.quantile(g_e.abs(), 0.999, dim=0).cpu().numpy().astype(np.float16)
            else:
                ch_gate_q999[L, e_id] = g_e.abs().max(dim=0).values.cpu().numpy().astype(np.float16)

        # ---- Actual Coupled Transport Subspace SVD Bases (SAVED!) ----
        svd_attn_basis[L], svd_attn_s[L], r_attn_er[L] = top_svd_basis(ns_attn_out, k=K_svd_main)
        svd_routed_basis[L], svd_routed_s[L], r_routed_er[L] = top_svd_basis(ns_routed_out, k=K_svd_main)
        svd_shared_basis[L], svd_shared_s[L], r_shared_er[L] = top_svd_basis(ns_sh_out, k=K_svd_main)
        svd_ple_delta_basis[L], svd_ple_delta_s[L], r_ple_delta_er[L] = top_svd_basis(ns_ple_delta, k=K_svd_spec)
        r_resid_er[L], _, _ = effective_rank_from_matrix(ns_resid_out)
        r_no_dc[L] = bool(r_shared_er[L] < 16.0 or r_resid_er[L] < 16.0)

        del ns_mlp_in, ns_mlp_in_nople, ns_attn_out, ns_sh_out, ns_routed_out, ns_resid_out, ns_ple_delta
        del ns_pre_o, ns_eff_gain, dec_pre_o, dec_eff_gain, W_norm, W_nople, idx_norm, exp_mask, o_w, r_w
        del layer
        gc.collect()
        torch.cuda.empty_cache()

        if is_full or L in (0, 1, 2, 10, 20, 30, 38, 39):
            print(
                f"[microscope L{L:02d}/{R-1}] ({'FULL' if is_full else 'LIN '}) dt={time.time()-tl:.1f}s | "
                f"reach={bk_reach_dist[L,:n_heads].mean():.1f} long={bk_long_frac[L,:n_heads].mean():.2f} "
                f"sink={bk_prefix_sink_frac[L,:n_heads].mean():.2f} bk_ple={bk_ple_dep[L,:n_heads].mean():.3f} | "
                f"er(attn={r_attn_er[L]:.1f}, rt={r_routed_er[L]:.1f}, sh={r_shared_er[L]:.1f}, ple_d={r_ple_delta_er[L]:.1f})",
                flush=True,
            )

    # Final HyperConnection Mixer + LM Head on the 8 Toy Prompts (PLE ON vs PLE OFF top-5!)
    tail_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.hyper_connection_mixer.", "lm_head.weight"])
    mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    mixer.load_state_dict(
        {k[len("model.language_model.hyper_connection_mixer.") :]: v for k, v in tail_sd.items() if k.startswith("model.language_model.hyper_connection_mixer.")},
        strict=True,
    )
    mixer = mixer.to(device=dev, dtype=dtype).eval()
    lm_w = tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)

    def _top5_toy(h_buf: torch.Tensor) -> List[Dict[str, Any]]:
        idx_l = last_toy.to(dev).view(Bt, 1, 1).expand(Bt, 1, HC * D)
        logits = F.linear(mixer(h_buf.gather(1, idx_l)).squeeze(1), lm_w).float()
        probs = F.softmax(logits, dim=-1)
        out_rows = []
        for bi, tp in enumerate(TOY_BOOKMARK_PROMPTS):
            vs, ixs = torch.topk(probs[bi], 5)
            out_rows.append(
                {
                    "id": tp["id"],
                    "kind": tp["kind"],
                    "target": tp["answer"],
                    "top5": [[tokenizer.decode([int(ix)]), round(float(v), 4)] for v, ix in zip(vs.tolist(), ixs.tolist())],
                }
            )
        return out_rows

    toy_preds_on = _top5_toy(h_toy)
    toy_preds_off = _top5_toy(h_toy_nople)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "qwen4_bookmark_microscope_half_a.npz"
    np.savez_compressed(
        npz_path,
        n_rungs=np.int32(R),
        n_bookmarks_per_rung=np.int32(H_max),
        n_parents_per_rung=np.int32(P),
        n_children_per_parent=np.int32(C),
        n_shared_per_rung=np.int32(S),
        n_discovery_trajectories=np.int32(Ba),
        bk_valid=bk_valid,
        bk_is_full=bk_is_full,
        bk_all_amp=bk_all_amp,
        bk_dec_amp=bk_dec_amp,
        bk_dec_cv=bk_dec_cv,
        bk_reach_dist=bk_reach_dist,
        bk_long_frac=bk_long_frac,
        bk_sharpness=bk_sharpness,
        bk_prefix_sink_frac=bk_prefix_sink_frac,
        bk_ple_dep=bk_ple_dep,
        bk_mass=bk_mass,
        h2p_abs=h2p_abs,
        h2p_signed=h2p_signed,
        h2p_dec_abs=h2p_dec_abs,
        par_freq=par_freq,
        par_mean_w=par_mean_w,
        par_breadth=par_breadth,
        par_ple_dep=par_ple_dep,
        par_long_bk_drive=par_long_bk_drive,
        par_local_bk_drive=par_local_bk_drive,
        par_trans_idx=par_trans_idx,
        par_trans_val=par_trans_val,
        ch_pp_abs=ch_pp_abs,
        ch_nn_abs=ch_nn_abs,
        ch_pp_breadth=ch_pp_breadth,
        ch_nn_breadth=ch_nn_breadth,
        ch_pp_ple_dep=ch_pp_ple_dep,
        ch_nn_ple_dep=ch_nn_ple_dep,
        ch_gate_q999=ch_gate_q999,
        ch_out_norm=ch_out_norm,
        sh_pp_abs=sh_pp_abs,
        sh_nn_abs=sh_nn_abs,
        sh_pp_ple_dep=sh_pp_ple_dep,
        sh_nn_ple_dep=sh_nn_ple_dep,
        sh_gate_q999=sh_gate_q999,
        sh_out_norm=sh_out_norm,
        svd_attn_basis=svd_attn_basis,
        svd_routed_basis=svd_routed_basis,
        svd_shared_basis=svd_shared_basis,
        svd_ple_delta_basis=svd_ple_delta_basis,
        svd_long_bk_basis=svd_long_bk_basis,
        svd_local_bk_basis=svd_local_bk_basis,
        svd_attn_s=svd_attn_s,
        svd_routed_s=svd_routed_s,
        svd_shared_s=svd_shared_s,
        svd_ple_delta_s=svd_ple_delta_s,
        r_resid_er=r_resid_er,
        r_shared_er=r_shared_er,
        r_attn_er=r_attn_er,
        r_routed_er=r_routed_er,
        r_ple_delta_er=r_ple_delta_er,
        r_no_dc=r_no_dc,
    )
    npz_mib = npz_path.stat().st_size / (1024 * 1024)

    # Compact Blind Half-A Summary Statistics (for instant inspection)
    full_m = bk_valid & bk_is_full
    lin_m = bk_valid & (~bk_is_full)
    report = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts": Ba,
        "half_b_touched": 0,
        "holdout_touched": 0,
        "prefix_len": prefix_len,
        "microscope_npz_mib": round(npz_mib, 2),
        "blind_half_a_summary": {
            "n_full_heads": int(full_m.sum()),
            "n_lin_heads": int(lin_m.sum()),
            "full_mean_reach_toks": round(float(bk_reach_dist[full_m].mean()), 2),
            "full_mean_long_frac": round(float(bk_long_frac[full_m].mean()), 4),
            "full_mean_prefix_sink_frac": round(float(bk_prefix_sink_frac[full_m].mean()), 4),
            "full_mean_ple_dep": round(float(bk_ple_dep[full_m].mean()), 4),
            "lin_mean_halflife_toks": round(float(bk_reach_dist[lin_m].mean()), 2),
            "lin_mean_long_frac": round(float(bk_long_frac[lin_m].mean()), 4),
            "lin_mean_ple_dep": round(float(bk_ple_dep[lin_m].mean()), 4),
            "mean_dual_door_pp_to_nn_ratio": round(
                float(ch_pp_abs.astype(np.float32).mean() / max(float(ch_nn_abs.astype(np.float32).mean()), 1e-6)), 3
            ),
            "n_no_dc_rungs": int(r_no_dc.sum()),
            "mean_eff_rank": {
                "resid": round(float(r_resid_er.mean()), 2),
                "attn": round(float(r_attn_er.mean()), 2),
                "routed": round(float(r_routed_er.mean()), 2),
                "shared": round(float(r_shared_er.mean()), 2),
                "ple_delta": round(float(r_ple_delta_er.mean()), 2),
            },
        },
        "toy_predictions_56B_PLE_ON": toy_preds_on,
        "toy_predictions_35B_PLE_OFF": toy_preds_off,
        "toy_layers": toy_layers_report,
    }
    rep_path = out_dir / "microscope_toy_bookmarks.json"
    _atomic_json_save(report, rep_path)
    print(
        f"\n=== EXPERIMENT 1 MICROSCOPE COMPLETE ({report['elapsed_min']}m, {npz_mib:.1f} MiB) ===\n"
        f"  Half-B=0 | Holdout=0 | Full-Attn reach={report['blind_half_a_summary']['full_mean_reach_toks']} toks "
        f"| DeltaNet halflife={report['blind_half_a_summary']['lin_mean_halflife_toks']} toks "
        f"| PLE-delta eff_rank={report['blind_half_a_summary']['mean_eff_rank']['ple_delta']}",
        flush=True,
    )
    print("  Toy predictions (56B PLE-ON vs 35B PLE-OFF):")
    for r_on, r_off in zip(toy_preds_on, toy_preds_off):
        print(f"    {r_on['id']:22s} target={r_on['target']:8s} | ON={r_on['top5'][0]} | OFF={r_off['top5'][0]}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--repo_id", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--cache_dir", default="/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", default="/workspace/master_probe_suite.json")
    ap.add_argument("--out_dir", default="/cache/out")
    ap.add_argument("--per_ring_a", type=int, default=40)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=32)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_microscope(args)


if __name__ == "__main__":
    main()
