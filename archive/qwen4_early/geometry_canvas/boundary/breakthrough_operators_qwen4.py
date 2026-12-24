#!/usr/bin/env python3
"""Blind Half-A Physics & Universal Operator Extraction (`boundary/breakthrough_operators_qwen4.py`).

Strictly enforces GEMINI.md Blind Firewall & Audit Fixes:
  - Uses ONLY undifferentiated `Half-A` (`360` prompts, ZERO labels, `0` Half-B, `0` Holdout).
  - Runs on HEALTHY `56B` (`PLE ON`) baseline while tracking parallel `PLE OFF` delta as a blind
    static-lookup X-ray.
  - FIX 1 (Full-Spectrum SVD): Saves ALL `2,048` singular values for Routed, Shared, Attention,
    and Static-Lookup (`PLE_ON - PLE_OFF`) deltas plus top-`512` Routed bases (no 256-truncation!).
  - FIX 2 (All 4 SwiGLU Quadrants): Measures `(+x+)`, `(+x-)`, `(-x-)`, and `(-x+)` separately
    plus blind `Half-A` positive-gate `95th`-pct ceilings (`ch_gate_pos_q95`).
  - FIX 3 (Direct 256x256 Parent Functional Similarity): Evaluates all `256` MoE Parents on the
    exact same blind `Half-A` token probe to measure true load-balancing redundancy directly!
  - FIX 4 (Closed-Form Blind Universal Linear Operator): Fits exact `fp64` ridge regression
    `W_univ[L] @ m_in ≈ rt_out` per rung purely on blind `Half-A` trajectories.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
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

from bookmark_microscope_qwen4 import run_attention_microscope  # noqa: E402
from stage_and_probe_qwen4 import (  # noqa: E402
    _atomic_json_save,
    compute_qwen4_ngram_ids,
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


@torch.no_grad()
def full_spectrum_svd(
    X: torch.Tensor,
    k_basis: int,
    max_rows: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Deterministic center-free SVD returning `(top_k_basis [k_basis, D] fp16, full_S [D] fp32, eff_rank)`."""
    N, D = X.shape
    if N > max_rows:
        step = max(1, N // max_rows)
        X = X[::step][:max_rows]
    Xf = X.float()
    if Xf.shape[0] < 2:
        return np.zeros((k_basis, D), dtype=np.float16), np.zeros(D, dtype=np.float32), 1.0
    _, S, Vh = torch.linalg.svd(Xf, full_matrices=False)
    e = S * S
    tot = float(e.sum().item())
    if tot <= 1e-12:
        return np.zeros((k_basis, D), dtype=np.float16), np.zeros(D, dtype=np.float32), 1.0
    p = (e / tot).clamp_min(1e-15)
    eff = float(math.exp(float(-(p * p.log()).sum().item())))

    k_use = min(k_basis, Vh.shape[0])
    basis = np.zeros((k_basis, D), dtype=np.float16)
    basis[:k_use] = Vh[:k_use].cpu().numpy().astype(np.float16)

    s_full = np.zeros(D, dtype=np.float32)
    s_n = min(D, S.shape[0])
    s_full[:s_n] = S[:s_n].cpu().numpy().astype(np.float32)
    return basis, s_full, eff


@torch.no_grad()
def compute_parent_functional_similarity(
    experts: Any,
    x_probe: torch.Tensor,  # [N_probe, D] on device
    chunk_n: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact `256 x 256` pairwise functional cosine between ALL MoE Parents on identical blind tokens.

    For each token chunk `t`, computes `Y[p, t, d] = Expert_p(x_probe[t])` across all `P` Parents,
    accumulating the exact global Gram matrix `G[i, j] = sum_{t,d} Y[i,t,d] * Y[j,t,d]` in fp64
    without ever allocating `[P, N_probe * D]`.
    """
    dev = x_probe.device
    P = int(experts.num_experts)
    N = int(x_probe.shape[0])
    gu_w = experts.gate_up_proj  # [P, 2*C, D]
    dn_w = experts.down_proj     # [P, D, C]

    gram = torch.zeros((P, P), dtype=torch.float64, device=dev)
    for t0 in range(0, N, chunk_n):
        t1 = min(t0 + chunk_n, N)
        xb = x_probe[t0:t1]  # [nc, D]
        nc = xb.shape[0]
        # Compute all P experts on these nc tokens via batched matmul: [P, nc, 2*C]
        # einsum("nd,pkd->pnk") -> use linear/matmul for maximum TensorCore speed
        xb_exp = xb.unsqueeze(0).expand(P, nc, -1)
        gu = torch.bmm(xb_exp, gu_w.transpose(1, 2))  # [P, nc, 2*C]
        g, u = gu.chunk(2, dim=-1)
        act = experts.act_fn(g) * u  # [P, nc, C]
        y = torch.bmm(act, dn_w.transpose(1, 2))  # [P, nc, D]
        y_flat = y.float().reshape(P, -1)  # [P, nc*D]
        gram += (y_flat @ y_flat.T).double()

    diag = torch.diagonal(gram).clamp_min(1e-18)
    norms = diag.sqrt()  # [P] fp64
    cos_mat = (gram / (norms.unsqueeze(1) * norms.unsqueeze(0))).clamp(-1.0, 1.0)
    mean_tok_norm = (norms / math.sqrt(max(float(N), 1.0))).float()
    return cos_mat.cpu().numpy().astype(np.float16), mean_tok_norm.cpu().numpy().astype(np.float32)


@torch.no_grad()
def fit_blind_universal_linear(
    X: torch.Tensor,  # [N, D]
    Y: torch.Tensor,  # [N, D]
    ridge_rel: float = 1e-2,
) -> Tuple[np.ndarray, float]:
    """Closed-form fp64 ridge regression `W @ x ≈ y` purely on blind Half-A pairs `(m_in, rt_out)`."""
    D = X.shape[1]
    Xf = X.double()
    Yf = Y.double()
    xtx = Xf.T @ Xf  # [D, D]
    xty = Xf.T @ Yf  # [D, D]
    mean_diag = float(torch.diagonal(xtx).mean().item())
    lam = max(ridge_rel * mean_diag, 1e-6)
    eye = torch.eye(D, dtype=torch.float64, device=X.device)
    W_T = torch.linalg.solve(xtx + lam * eye, xty)  # [D, D]
    pred = Xf @ W_T
    num = float(((Yf - pred) ** 2).sum().item())
    den = max(float((Yf ** 2).sum().item()), 1e-12)
    r2 = 1.0 - num / den
    return W_T.T.cpu().numpy().astype(np.float16), float(r2)


def run_smoke_test() -> None:
    """Verify full-spectrum SVD, 256x256 functional cosine, and closed-form linear operator on CPU."""
    set_exact_det()
    N, D, P, C = 64, 32, 8, 16

    class _DummyExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = P
            self.gate_up_proj = nn.Parameter(torch.randn(P, 2 * C, D))
            self.down_proj = nn.Parameter(torch.randn(P, D, C))
            self.act_fn = F.silu

    exp = _DummyExperts().eval()
    # Make expert 1 an exact copy of expert 0 to verify cos(0, 1) == 1.0!
    with torch.no_grad():
        exp.gate_up_proj[1].copy_(exp.gate_up_proj[0])
        exp.down_proj[1].copy_(exp.down_proj[0])

    x = torch.randn(N, D)
    cos_m, norms = compute_parent_functional_similarity(exp, x, chunk_n=13)
    assert cos_m.shape == (P, P)
    assert abs(float(cos_m[0, 1]) - 1.0) < 1e-3, f"Twin cosine expected 1.0, got {cos_m[0,1]}"
    assert np.allclose(np.diag(cos_m.astype(np.float32)), 1.0, atol=1e-2)

    # Full-spectrum SVD preserves ALL D singular values
    basis, s_full, er = full_spectrum_svd(x, k_basis=16)
    assert basis.shape == (16, D) and s_full.shape == (D,) and er > 1.0

    # Closed-form linear fit recovers exact linear map
    W_true = torch.randn(D, D)
    y_lin = x @ W_true.T
    W_hat, r2 = fit_blind_universal_linear(x, y_lin, ridge_rel=1e-6)
    assert r2 > 0.999, f"Expected R^2 > 0.999 on exact linear map, got {r2}"
    print(f"[breakthrough_operators_qwen4 SMOKE PASS] twin_cos={cos_m[0,1]:.4f} r2={r2:.5f} er={er:.2f}")


def _energy_rank_thresholds(s_full: np.ndarray) -> Dict[str, float]:
    """Compute exact full-spectrum r50, r80, r90, r95 from ALL 2048 singular values."""
    e = s_full.astype(np.float64) ** 2
    tot = np.maximum(e.sum(axis=-1, keepdims=True), 1e-18)
    cdf = np.cumsum(e, axis=-1) / tot
    out: Dict[str, float] = {}
    for pct, name in ((0.50, "r50"), (0.80, "r80"), (0.90, "r90"), (0.95, "r95")):
        ranks = (cdf < pct).sum(axis=-1) + 1
        out[name] = round(float(ranks.mean()), 2)
    return out


@torch.no_grad()
def run_extraction(args: argparse.Namespace) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.time()
    print(f"[breakthrough-ops] dev={dev} dtype={dtype} bf16={use_bf16} repo={args.repo_id}", flush=True)

    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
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

    # STRICT FIREWALL: Load ONLY Half-A (`per_ring_a` * 9 = 360 undifferentiated prompts). Half-B=0, Holdout=0!
    prompts_a, _, _ = select_stratified_prompts(Path(args.suite_path), per_ring_a=args.per_ring_a, per_ring_b=1)
    ids_a, mask_a, last_a, _ = tokenize_batch(tokenizer, prompts_a, max_len=args.max_len)
    Ba, Ta = ids_a.shape
    print(f"[breakthrough-ops] Firewall OK: Half-A=({Ba},{Ta}) | Half-B=0 | Holdout=0", flush=True)

    R = text_cfg.num_hidden_layers       # 40
    D = text_cfg.hidden_size             # 2048
    HC = text_cfg.hc_count               # 4
    P = text_cfg.num_experts             # 256
    C = text_cfg.moe_intermediate_size   # 512
    S = text_cfg.shared_expert_intermediate_size  # 512
    H_max = max(text_cfg.num_attention_heads, text_cfg.linear_num_value_heads)  # 32
    K_rt, K_sh, K_at, K_sp = 512, 96, 96, 64

    # Embed once on GPU
    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    h_a = F.embedding(ids_a.to(dev), w_emb).repeat(1, 1, HC)
    h_a_nople = h_a.clone()
    del w_emb, emb_sd
    torch.cuda.empty_cache()

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)
    pos = torch.arange(Ta, device=dev).view(1, 1, -1).expand(3, Ba, -1)
    d0 = torch.zeros((Ba, Ta, D), device=dev, dtype=dtype)
    pe = rotary(d0, pos)
    pe_a = (pe[0], pe[1])
    del rotary, d0

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": dx, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    pos_a = torch.arange(Ta).unsqueeze(0).expand(Ba, Ta)
    nonsink_a_bool = mask_a.bool() & (pos_a >= max(1, prefix_len))
    n_ns_a = int(nonsink_a_bool.sum().item())
    mb = int(args.micro_batch)

    # Allocate blind output arrays
    bk_valid = np.zeros((R, H_max), dtype=bool)
    bk_long_frac = np.zeros((R, H_max), dtype=np.float32)
    parent_func_cos = np.zeros((R, P, P), dtype=np.float16)
    parent_func_norm = np.zeros((R, P), dtype=np.float32)
    parent_mean_w = np.zeros((R, P), dtype=np.float32)

    svd_routed_basis = np.zeros((R, K_rt, D), dtype=np.float16)
    svd_shared_basis = np.zeros((R, K_sh, D), dtype=np.float16)
    svd_attn_basis = np.zeros((R, K_at, D), dtype=np.float16)
    svd_long_bk_basis = np.zeros((R, K_sp, D), dtype=np.float16)
    svd_static_delta_basis = np.zeros((R, K_sp, D), dtype=np.float16)

    svd_routed_s_full = np.zeros((R, D), dtype=np.float32)
    svd_shared_s_full = np.zeros((R, D), dtype=np.float32)
    svd_attn_s_full = np.zeros((R, D), dtype=np.float32)
    svd_static_delta_s_full = np.zeros((R, D), dtype=np.float32)

    quad_energy = np.zeros((R, 4), dtype=np.float32)   # (+x+, +x-, -x-, -x+)
    quad_breadth = np.zeros((R, 4), dtype=np.float32)
    ch_gate_pos_q95 = np.zeros((R, P, C), dtype=np.float16)

    univ_linear_w = np.zeros((R, D, D), dtype=np.float16)
    univ_linear_r2 = np.zeros(R, dtype=np.float32)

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

        # Layer 1 PLE (`20.5B` N-gram table) — apply to healthy `h_a`, keep `h_a_nople` clean!
        if layer.ple is not None:
            out_dir_p = Path(args.out_dir)
            ng_emb_a = None
            # Reuse cached Half-A PLE embeddings if already on persistent volume!
            for cand in sorted(out_dir_p.glob(f"ple_emb_*a{Ba}*t{Ta}*.pt")):
                blob = torch.load(cand, map_location="cpu", weights_only=True)
                if "a" in blob and tuple(blob["a"].shape[:2]) == (Ba, Ta):
                    print(f"[L{L:02d}] Reusing cached Half-A PLE embeddings from {cand.name}", flush=True)
                    ng_emb_a = blob["a"].to(dtype)
                    break
            if ng_emb_a is None:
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
                ng_ids_a = compute_qwen4_ngram_ids(ple_helper, ids_a, conv_mask=mask_a.bool(), eos_token_id=ple_helper.eos_token_id)
                ng_emb_a = sharded_ngram_gather_multi([ng_ids_a], [mask_a.bool()], shard_specs, dtype=dtype)[0]
                out_dir_p.mkdir(parents=True, exist_ok=True)
                torch.save({"a": ng_emb_a.cpu()}, out_dir_p / f"ple_emb_breakthrough_a{Ba}_t{Ta}.pt")

            ple_m = layer.ple
            for i0 in range(0, Ba, mb):
                i1 = min(i0 + mb, Ba)
                hx = h_a[i0:i1].to(dev)
                ex = ng_emb_a[i0:i1].to(dev)
                _, cm_sub = _make_mb_masks(mask_a[i0:i1])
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
                h_a[i0:i1] = hx + gv_f + ple_m._short_conv(gv_n, None)
            del ng_emb_a
            layer.ple = None

        is_full = layer.layer_type != "linear_attention"
        n_heads = text_cfg.num_attention_heads if is_full else text_cfg.linear_num_value_heads
        h_dim = text_cfg.head_dim if is_full else text_cfg.linear_value_head_dim
        bk_valid[L, :n_heads] = True
        o_w = (layer.self_attn.o_proj.weight if is_full else layer.linear_attn.out_proj.weight).float()

        ns_mlp_in = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_attn_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_sh_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_routed_out = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_ple_delta = torch.empty((n_ns_a, D), dtype=dtype, device=dev)
        ns_pre_o = torch.empty((n_ns_a, n_heads, h_dim), dtype=torch.float32, device=dev)

        head_long_sum = torch.zeros(n_heads, dtype=torch.float64, device=dev)
        head_ns_cnt = 0
        ns_ptr = 0

        for i0 in range(0, Ba, mb):
            i1 = min(i0 + mb, Ba)
            B_sub = i1 - i0
            hx = h_a[i0:i1].to(dev)
            hx_np = h_a_nople[i0:i1].to(dev)
            pe_sub = (pe_a[0][i0:i1].to(dev), pe_a[1][i0:i1].to(dev))
            idx_sub, cm_sub = _make_mb_masks(mask_a[i0:i1])

            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            a_res = run_attention_microscope(layer, a_in, pe_sub, idx_sub, cm_sub, want_full_weights=is_full)
            a_out = a_res["out"]
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
            m_flat = m_in.view(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            _, rw, se = layer.mlp.gate(m_flat)
            rt_o = layer.mlp.experts(m_flat, se, rw)
            m_out = (rt_o + sh_o).view(B_sub, Ta, D)
            h_next = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            h_a[i0:i1] = h_next

            # Parallel PLE-OFF stream for blind static-lookup perturbation delta
            a_in_np, hyper_np, a_inj_np = layer.attn_hyper_connection(hx_np)
            a_out_np = run_attention_microscope(layer, a_in_np, pe_sub, idx_sub, cm_sub, want_full_weights=False)["out"]
            h_post_np = hyper_np + (a_out_np.unsqueeze(-2) * a_inj_np.unsqueeze(-1)).flatten(-2)
            m_in_np, hyper_m_np, m_inj_np = layer.mlp_hyper_connection(h_post_np)
            m_out_np = layer.mlp(m_in_np)
            h_next_np = hyper_m_np + (m_out_np.unsqueeze(-2) * m_inj_np.unsqueeze(-1)).flatten(-2)
            h_a_nople[i0:i1] = h_next_np

            ns_m = nonsink_a_bool[i0:i1].to(dev)
            n_here = int(ns_m.sum().item())
            if n_here > 0:
                if is_full and a_res["attn_weights"] is not None:
                    aw = a_res["attn_weights"]
                    b_idx, t_idx = ns_m.nonzero(as_tuple=True)
                    aw_ns = aw[b_idx, :, t_idx, :]
                    k_pos = torch.arange(Ta, device=dev).unsqueeze(0)
                    q_pos = t_idx.unsqueeze(1)
                    is_long = ((q_pos - k_pos) >= 4) & (k_pos >= prefix_len)
                    long_f = (aw_ns * is_long.unsqueeze(1).float()).sum(dim=-1)
                    head_long_sum += long_f.double().sum(dim=0)
                elif a_res["retention"] is not None:
                    ret_ns = a_res["retention"][ns_m]
                    head_long_sum += (ret_ns > 0.90).double().sum(dim=0)
                head_ns_cnt += n_here

                ns_pre_o[ns_ptr : ns_ptr + n_here] = a_res["pre_o"][ns_m]
                ns_mlp_in[ns_ptr : ns_ptr + n_here] = m_in[ns_m]
                ns_attn_out[ns_ptr : ns_ptr + n_here] = a_out[ns_m]
                ns_sh_out[ns_ptr : ns_ptr + n_here] = sh_o.view(B_sub, Ta, D)[ns_m]
                ns_routed_out[ns_ptr : ns_ptr + n_here] = rt_o.view(B_sub, Ta, D)[ns_m]
                resid_on = h_next.view(B_sub, Ta, HC, D).mean(dim=2)[ns_m]
                resid_off = h_next_np.view(B_sub, Ta, HC, D).mean(dim=2)[ns_m]
                ns_ple_delta[ns_ptr : ns_ptr + n_here] = (resid_on.float() - resid_off.float()).to(dtype)
                ns_ptr += n_here

        assert ns_ptr == n_ns_a
        bk_long_frac[L, :n_heads] = (head_long_sum / max(float(head_ns_cnt), 1.0)).cpu().numpy().astype(np.float32)

        # 1. Long-range Bookmark output subspace (top-50% long_frac heads)
        o_3d = o_w.view(D, n_heads, h_dim)
        med_lf = float(np.median(bk_long_frac[L, :n_heads]))
        is_long_h = torch.from_numpy(bk_long_frac[L, :n_heads] >= med_lf).to(dev)
        sub_po = ns_pre_o[:: max(1, n_ns_a // 2048)]
        long_vecs = torch.einsum("nhk,dhk->nd", sub_po * is_long_h.view(1, n_heads, 1).float(), o_3d)
        svd_long_bk_basis[L], _, _ = full_spectrum_svd(long_vecs, k_basis=K_sp)
        del long_vecs, sub_po, o_3d

        # 2. Full-Spectrum SVD (ALL 2,048 singular values — fixes 256-truncation bug!)
        svd_routed_basis[L], svd_routed_s_full[L], er_rt = full_spectrum_svd(ns_routed_out, k_basis=K_rt)
        svd_shared_basis[L], svd_shared_s_full[L], er_sh = full_spectrum_svd(ns_sh_out, k_basis=K_sh)
        svd_attn_basis[L], svd_attn_s_full[L], er_at = full_spectrum_svd(ns_attn_out, k_basis=K_at)
        svd_static_delta_basis[L], svd_static_delta_s_full[L], er_pl = full_spectrum_svd(ns_ple_delta, k_basis=K_sp)

        # 3. Direct 256x256 Parent Functional Similarity on identical blind Half-A tokens!
        p_step = max(1, n_ns_a // int(args.func_probe_tokens))
        x_probe = ns_mlp_in[::p_step][: int(args.func_probe_tokens)]
        parent_func_cos[L], parent_func_norm[L] = compute_parent_functional_similarity(
            layer.mlp.experts, x_probe, chunk_n=32
        )

        # 4. Closed-Form Blind Universal Linear Operator (m_in -> rt_out)
        univ_linear_w[L], univ_linear_r2[L] = fit_blind_universal_linear(ns_mlp_in, ns_routed_out)

        # 5. Routing mass + All 4 SwiGLU Quadrants (+x+, +x-, -x-, -x+) + Blind Positive-Gate Ceiling (q95)!
        _, rw_all, idx_all = layer.mlp.gate(ns_mlp_in)
        W_dense = torch.zeros((n_ns_a, P), dtype=torch.float32, device=dev)
        W_dense.scatter_(1, idx_all.long(), rw_all.float())
        parent_mean_w[L] = W_dense.mean(dim=0).cpu().numpy()

        exp_gu = layer.mlp.experts.gate_up_proj
        exp_mask = F.one_hot(idx_all.long(), num_classes=P).any(dim=1)
        q_en_acc = np.zeros(4, dtype=np.float64)
        q_br_acc = np.zeros(4, dtype=np.float64)
        q_tok_tot = 0
        for e_id in range(P):
            tok_ids = exp_mask[:, e_id].nonzero(as_tuple=False).squeeze(1)
            n_e = int(tok_ids.numel())
            if n_e == 0:
                continue
            xe = ns_mlp_in[tok_ids]
            g_e, u_e = F.linear(xe, exp_gu[e_id]).float().chunk(2, dim=-1)
            a_e = F.silu(g_e) * u_e
            a_abs = a_e.abs()
            masks = (
                (g_e > 0) & (u_e > 0),  # 0: +x+
                (g_e > 0) & (u_e < 0),  # 1: +x-
                (g_e < 0) & (u_e < 0),  # 2: -x-
                (g_e < 0) & (u_e > 0),  # 3: -x+
            )
            for qi, qm in enumerate(masks):
                qf = qm.float()
                q_en_acc[qi] += float((a_abs * qf).sum().item())
                q_br_acc[qi] += float(qf.sum().item())
            q_tok_tot += n_e * C
            g_pos = g_e.clamp_min(0.0)
            if n_e >= 8:
                ch_gate_pos_q95[L, e_id] = torch.quantile(g_pos, 0.95, dim=0).cpu().numpy().astype(np.float16)
            else:
                ch_gate_pos_q95[L, e_id] = g_pos.max(dim=0).values.cpu().numpy().astype(np.float16)

        if q_tok_tot > 0:
            quad_energy[L] = (q_en_acc / float(q_tok_tot)).astype(np.float32)
            quad_breadth[L] = (q_br_acc / float(q_tok_tot)).astype(np.float32)

        off_diag = parent_func_cos[L].astype(np.float32).copy()
        np.fill_diagonal(off_diag, -2.0)
        nn_cos = float(off_diag.max(axis=1).mean())
        mean_cos = float((parent_func_cos[L].astype(np.float32).sum() - P) / (P * (P - 1)))

        del ns_mlp_in, ns_attn_out, ns_sh_out, ns_routed_out, ns_ple_delta, ns_pre_o
        del W_dense, idx_all, rw_all, exp_mask, o_w, layer
        gc.collect()
        torch.cuda.empty_cache()

        if L % 5 == 0 or L in (0, 1, 38, 39):
            print(
                f"[ops L{L:02d}/{R-1}] dt={time.time()-tl:.1f}s | "
                f"256x256_cos(mean={mean_cos:.3f}, nn={nn_cos:.3f}) | "
                f"univ_lin_R2={univ_linear_r2[L]:.3f} | "
                f"er(rt={er_rt:.1f}, sh={er_sh:.1f}, at={er_at:.1f}, ple={er_pl:.1f}) | "
                f"quad(++={quad_energy[L,0]:.4f}, +-={quad_energy[L,1]:.4f}, --={quad_energy[L,2]:.4f}, -+={quad_energy[L,3]:.4f})",
                flush=True,
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ops_path = out_dir / "qwen4_breakthrough_half_a_ops.npz"
    # Uncompressed save on local SSD is ~10x faster (~1s vs ~20s for 450MB)
    np.savez(
        ops_path,
        n_rungs=np.int32(R),
        n_bookmarks_per_rung=np.int32(H_max),
        n_parents_per_rung=np.int32(P),
        n_children_per_parent=np.int32(C),
        n_shared_per_rung=np.int32(S),
        transport_dim=np.int32(D),
        n_discovery_trajectories=np.int32(Ba),
        bookmark_valid=bk_valid,
        bookmark_long_frac=bk_long_frac,
        parent_func_cos=parent_func_cos,
        parent_func_norm=parent_func_norm,
        parent_mean_w=parent_mean_w,
        svd_routed_basis=svd_routed_basis,
        svd_shared_basis=svd_shared_basis,
        svd_attn_basis=svd_attn_basis,
        svd_long_bk_basis=svd_long_bk_basis,
        svd_static_delta_basis=svd_static_delta_basis,
        svd_routed_s_full=svd_routed_s_full,
        svd_shared_s_full=svd_shared_s_full,
        svd_attn_s_full=svd_attn_s_full,
        svd_static_delta_s_full=svd_static_delta_s_full,
        quad_energy=quad_energy,
        quad_breadth=quad_breadth,
        ch_gate_pos_q95=ch_gate_pos_q95,
        univ_linear_w=univ_linear_w,
        univ_linear_r2=univ_linear_r2,
    )

    # Compact human-readable physics summary JSON (returned locally!)
    nn_per_l = []
    mean_per_l = []
    for L in range(R):
        od = parent_func_cos[L].astype(np.float32).copy()
        np.fill_diagonal(od, -2.0)
        nn_per_l.append(round(float(od.max(axis=1).mean()), 4))
        mean_per_l.append(round(float((parent_func_cos[L].astype(np.float32).sum() - P) / (P * (P - 1))), 4))

    q_tot = float(quad_energy.sum())
    summary = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "half_a_prompts": Ba,
        "half_b_touched": 0,
        "holdout_touched": 0,
        "ops_npz_mib": round(ops_path.stat().st_size / (1024 * 1024), 2),
        "full_spectrum_true_ranks_2048": {
            "routed": _energy_rank_thresholds(svd_routed_s_full),
            "shared": _energy_rank_thresholds(svd_shared_s_full),
            "attn": _energy_rank_thresholds(svd_attn_s_full),
            "static_delta": _energy_rank_thresholds(svd_static_delta_s_full),
        },
        "parent_256x256_redundancy": {
            "mean_pairwise_cos": round(float(np.mean(mean_per_l)), 4),
            "mean_nearest_neighbor_cos": round(float(np.mean(nn_per_l)), 4),
            "early_L0_9_nn_cos": round(float(np.mean(nn_per_l[:10])), 4),
            "mid_L10_29_nn_cos": round(float(np.mean(nn_per_l[10:30])), 4),
            "late_L30_39_nn_cos": round(float(np.mean(nn_per_l[30:])), 4),
            "per_layer_nn_cos": nn_per_l,
        },
        "universal_linear_operator_r2": {
            "mean": round(float(univ_linear_r2.mean()), 4),
            "min": round(float(univ_linear_r2.min()), 4),
            "max": round(float(univ_linear_r2.max()), 4),
            "per_layer": [round(float(x), 4) for x in univ_linear_r2.tolist()],
        },
        "swiglu_4quadrant_physics": {
            "energy_share": {
                "plus_plus": round(float(quad_energy[:, 0].sum() / max(q_tot, 1e-12)), 4),
                "plus_minus": round(float(quad_energy[:, 1].sum() / max(q_tot, 1e-12)), 4),
                "minus_minus": round(float(quad_energy[:, 2].sum() / max(q_tot, 1e-12)), 4),
                "minus_plus": round(float(quad_energy[:, 3].sum() / max(q_tot, 1e-12)), 4),
                "gate_pos_total": round(float((quad_energy[:, 0].sum() + quad_energy[:, 1].sum()) / max(q_tot, 1e-12)), 4),
                "gate_neg_total": round(float((quad_energy[:, 2].sum() + quad_energy[:, 3].sum()) / max(q_tot, 1e-12)), 4),
            },
            "mean_firing_frac": {
                "plus_plus": round(float(quad_breadth[:, 0].mean()), 4),
                "plus_minus": round(float(quad_breadth[:, 1].mean()), 4),
                "minus_minus": round(float(quad_breadth[:, 2].mean()), 4),
                "minus_plus": round(float(quad_breadth[:, 3].mean()), 4),
            },
        },
    }
    _atomic_json_save(summary, out_dir / "half_a_parent_redundancy_summary.json")
    print(f"\n=== BLIND HALF-A BREAKTHROUGH OPERATORS SAVED ({summary['elapsed_min']}m, {summary['ops_npz_mib']} MiB) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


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
    ap.add_argument("--func_probe_tokens", type=int, default=256)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_extraction(args)


if __name__ == "__main__":
    main()
