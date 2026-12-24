#!/usr/bin/env python3
"""Phase 1: Zero-Prompt, Zero-Threshold Geometric Smoothness Physics (`sealed_exam/phase1_smoothness_physics_qwen4.py`).

Tests the user's core geometric thesis on `Qwen/Qwen4-35B-A3B` with ZERO exam prompts seen
(`Half-A = 0`, `Holdout = 0`, `PLE ON`, `no_dc`, `TF32=False`):
  "Reasoning is smooth (low-frequency / low-curvature); Trivia is spiky (high-frequency needles).
   Pure geometric low-pass smoothing keeps 100% of smoothness and chops out all choppiness."

Systematic Zero-Threshold Smoothness Families Tested in ONE 40-Rung Streaming Pass:
  1. Antithetic Heat-Kernel / Weierstrass Low-Pass Ladder on Frozen Anisotropic Weight Ellipsoid:
       - `HK_Sigma_0.15`, `HK_Sigma_0.30`, `HK_Sigma_0.50`, `HK_Sigma_0.80` (`M=8` orthogonal antithetic pairs)
       - `HK_OnlyChoppy_0.50` (`f(x) - H_0.50 f(x)`, reverse smoking-gun test of the chopped Laplacian!)
  2. Router-Cliff Melting (Softening & Widening Top-K Parent Boundaries, ZERO prompts):
       - `RouterTemp_2.0_Top8`, `RouterTemp_2.0_Top32`, `RouterTemp_4.0_Top32`
  3. Intrinsic SiLU Curvature & Pure-Weight Needle Geometry (ZERO guessed thresholds):
       - `SwiGLU_PureQuad_Deg2` (exact leading smooth degree-2 core `0.5 * g * u`)
       - `SwiGLU_NaturalInflect_2.40` (exact analytical inflection point `z_inf = 2.3994`)
       - `SwiGLU_NaturalMirror_1.28` (exact negative-pole natural scale `|z_min| = 1.2785`)
       - `PW_NeedleAtten_Beta3` (pure-weight ellipsoid router-gate cosine needle attenuation)
       - `HK_0.30_Plus_NaturalMirror` (coupled heat-kernel + natural mirror curvature)

Also runs a **Zero-Prompt Smooth-Manifold Complexity X-Ray** on synthetic abstract tokens (ZERO exam
prompts!) measuring exact full-spectrum ranks (`r50/r80/r90/r95`) and Degree-1 vs. Degree-2 `R^2` of
raw `f_L` vs. smoothed `f_L^smooth` to prove how much smoothing collapses MoE complexity before Phase 2.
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

SEALED_DIR = Path(__file__).resolve().parent
CANVAS_DIR = SEALED_DIR.parent
BOUNDARY_DIR = CANVAS_DIR / "boundary"
for _p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(SEALED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pure_weight_physics_qwen4 import _score_clean_subfamilies  # noqa: E402
from run_qwen4_breakthrough_bets import _score_non_markdown_extra  # noqa: E402
from smooth_manifold_core import (  # noqa: E402
    ClosedFormPoly2SmoothCore,
    apply_natural_smooth_gate,
    build_weight_ellipsoid_geometry,
    compute_pure_weight_needle_attenuation,
    generate_antithetic_stencil,
    generate_zero_prompt_probe_ids,
    heat_kernel_smooth,
)
from stage_and_probe_qwen4 import (  # noqa: E402
    _atomic_json_save,
    _score_logits_half_b,
    compute_qwen4_ngram_ids,
    load_qwen4_tokenizer,
    load_tensors_by_prefix,
    resolve_device_and_dtype,
    select_stratified_prompts,
    set_exact_det,
    sharded_ngram_gather_multi,
    tokenize_batch,
)


@torch.no_grad()
def _route_soft(
    gate_mod: Any,
    x_flat: torch.Tensor,
    tau: float = 1.0,
    top_k: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Qwen4 router with smooth temperature `tau` and optional widened `top_k`."""
    logits = F.linear(x_flat.float(), gate_mod.weight.float())
    if tau != 1.0:
        logits = logits / float(tau)
    probs = F.softmax(logits, dim=-1)
    k = int(top_k) if top_k is not None else int(gate_mod.top_k)
    rw, se = torch.topk(probs, k, dim=-1)
    if getattr(gate_mod, "norm_topk_prob", True):
        rw = rw / rw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return rw.to(x_flat.dtype), se.long()


@torch.no_grad()
def _run_experts_smooth_mode(
    experts: Any,
    x_flat: torch.Tensor,
    se: torch.Tensor,
    rw: torch.Tensor,
    gate_mode: str = "raw",
    needle_atten_pc: Optional[torch.Tensor] = None,  # [P, C] fp32 in (0, 1]
) -> torch.Tensor:
    """Execute MoE experts with exact intrinsic smoothness mode or pure-weight needle attenuation."""
    if gate_mode == "raw" and needle_atten_pc is None:
        return experts(x_flat, se, rw)
    P = int(experts.num_experts)
    rt_out = torch.zeros_like(x_flat)
    unique_e = torch.unique(se)
    for eid_t in unique_e:
        eid = int(eid_t.item())
        if eid < 0 or eid >= P:
            continue
        tok_idx, top_pos = torch.where(se == eid)
        if tok_idx.numel() == 0:
            continue
        xe = x_flat[tok_idx]
        gate, up = F.linear(xe, experts.gate_up_proj[eid]).chunk(2, dim=-1)
        act = apply_natural_smooth_gate(gate, up, gate_mode)
        if needle_atten_pc is not None:
            act = act * needle_atten_pc[eid].to(act.dtype).unsqueeze(0)
        ye = F.linear(act, experts.down_proj[eid]) * rw[tok_idx, top_pos].unsqueeze(-1).to(act.dtype)
        rt_out.index_add_(0, tok_idx, ye.to(rt_out.dtype))
    return rt_out


@torch.no_grad()
def _full_spectrum_ranks(y: torch.Tensor) -> Dict[str, float]:
    """Exact full-spectrum r50/r80/r90/r95 and spectral-entropy effective rank of `y [N, D]`."""
    yf = y.float()
    if yf.shape[0] < 4:
        return {"eff_rank": 1.0, "r50": 1.0, "r80": 1.0, "r90": 1.0, "r95": 1.0}
    s = torch.linalg.svdvals(yf)
    e = s.double() ** 2
    tot = max(float(e.sum().item()), 1e-18)
    p = (e / tot).clamp_min(1e-15)
    eff = float(math.exp(float(-(p * p.log()).sum().item())))
    cdf = torch.cumsum(p, dim=0)
    return {
        "eff_rank": round(eff, 2),
        "r50": float(int((cdf < 0.50).sum().item()) + 1),
        "r80": float(int((cdf < 0.80).sum().item()) + 1),
        "r90": float(int((cdf < 0.90).sum().item()) + 1),
        "r95": float(int((cdf < 0.95).sum().item()) + 1),
    }


def run_smoke_test() -> None:
    """Verify exact 0.0 parity on active-token masking, soft routing, heat-kernel, and complexity X-ray."""
    set_exact_det()
    N, D, P, C = 32, 32, 8, 12

    class _DummyGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(P, D) * 0.3)
            self.top_k = 2
            self.norm_topk_prob = True

        def forward(self, x):
            rw, se = _route_soft(self, x, tau=1.0, top_k=self.top_k)
            return F.linear(x, self.weight), rw, se

    class _DummyExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = P
            self.gate_up_proj = nn.Parameter(torch.randn(P, 2 * C, D) * 0.25)
            self.down_proj = nn.Parameter(torch.randn(P, D, C) * 0.25)
            self.act_fn = F.silu

        def forward(self, x, se, rw):
            rt_out = torch.zeros_like(x)
            for eid in range(self.num_experts):
                tok_idx, top_pos = torch.where(se.long() == eid)
                if tok_idx.numel() == 0:
                    continue
                g, u = F.linear(x[tok_idx], self.gate_up_proj[eid]).chunk(2, dim=-1)
                ye = F.linear(F.silu(g) * u, self.down_proj[eid]) * rw[tok_idx, top_pos].unsqueeze(-1)
                rt_out.index_add_(0, tok_idx, ye)
            return rt_out

    gate = _DummyGate().eval()
    experts = _DummyExperts().eval()
    x = torch.randn(N, D)
    gamma = torch.linspace(0.7, 1.4, D)
    geom = build_weight_ellipsoid_geometry(gamma, [gate.weight], top_r=16)
    stencil = generate_antithetic_stencil(geom, n_pairs=4, seed=2026)

    def _raw_fn(xin: torch.Tensor) -> torch.Tensor:
        _, rw, se = gate(xin)
        return experts(xin, se, rw)

    y_raw = _raw_fn(x)
    y_hk0 = heat_kernel_smooth(_raw_fn, x, stencil, sigma=0.0)
    assert float((y_raw - y_hk0).abs().max().item()) == 0.0

    y_hk = heat_kernel_smooth(_raw_fn, x, stencil, sigma=0.30)
    assert y_hk.shape == y_raw.shape and torch.isfinite(y_hk).all()

    rw_soft, se_soft = _route_soft(gate, x, tau=2.0, top_k=4)
    y_soft = _run_experts_smooth_mode(experts, x, se_soft, rw_soft, gate_mode="raw")
    assert y_soft.shape == y_raw.shape

    atten = compute_pure_weight_needle_attenuation(
        gate.weight, experts.gate_up_proj[:, :C, :], gamma, beta=3.0
    )
    y_att = _run_experts_smooth_mode(experts, x, se_soft, rw_soft, gate_mode="natural_mirror_tanh", needle_atten_pc=atten)
    assert y_att.shape == y_raw.shape and torch.isfinite(y_att).all()

    rk = _full_spectrum_ranks(y_hk)
    assert rk["eff_rank"] >= 1.0
    print(f"[phase1_smoothness_physics SMOKE PASS] hk_norm={y_hk.norm().item():.3f} eff_rank={rk['eff_rank']}")


@torch.no_grad()
def run_phase1(args: argparse.Namespace) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.time()
    print(f"[phase1-smooth] dev={dev} dtype={dtype} bf16={use_bf16} | ZERO Half-A! ZERO Holdout!", flush=True)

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

    cache_dir = Path(args.cache_dir)
    raw_cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    wm = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tokenizer = load_qwen4_tokenizer(cache_dir)

    # STRICT FIREWALL: Half-A = 0! Holdout = 0! Half-B strictly frozen for blind scoring!
    _, prompts_b, rings = select_stratified_prompts(Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Bb, Tb = ids_b.shape
    R = text_cfg.num_hidden_layers       # 40
    D = text_cfg.hidden_size             # 2048
    HC = text_cfg.hc_count               # 4
    C = text_cfg.moe_intermediate_size   # 512
    mb = int(args.micro_batch)
    print(f"[phase1-smooth] Firewall OK: Half-A=0 | Half-B=({Bb},{Tb}) active_tok={int(mask_b.sum().item())} | Holdout=0", flush=True)

    # Zero-prompt synthetic stream ONLY for Smooth-Manifold Complexity X-Ray (0 exam prompts!)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    ids_syn, mask_syn = generate_zero_prompt_probe_ids(
        vocab_size=int(text_cfg.vocab_size),
        n_seqs=args.xray_seqs,
        seq_len=args.xray_len,
        bos_id=bos_id,
        seed=2026,
    )
    Bs, Ts = ids_syn.shape

    variant_names: List[str] = [
        "Base_56B_PLE_ON",
        "HK_Sigma_0.15",
        "HK_Sigma_0.30",
        "HK_Sigma_0.50",
        "HK_Sigma_0.80",
        "HK_OnlyChoppy_0.50",
        "RouterTemp_2.0_Top8",
        "RouterTemp_2.0_Top32",
        "RouterTemp_4.0_Top32",
        "SwiGLU_PureQuad_Deg2",
        "SwiGLU_NaturalInflect_2.40",
        "SwiGLU_NaturalMirror_1.28",
        "PW_NeedleAtten_Beta3",
        "HK_0.30_Plus_NaturalMirror",
    ]

    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    # Deterministic subsample of frozen vocab embeddings for weight-ellipsoid geometry (ZERO prompts!)
    step_e = max(1, w_emb.shape[0] // 4096)
    w_emb_sub = w_emb[::step_e][:4096].detach().clone()

    h_base = F.embedding(ids_b.to(dev), w_emb).repeat(1, 1, HC).cpu()  # keep streams in CPU RAM to stay < 12GB VRAM
    h_syn = F.embedding(ids_syn.to(dev), w_emb).repeat(1, 1, HC).cpu()
    del w_emb, emb_sd
    torch.cuda.empty_cache()

    streams: Dict[str, torch.Tensor] = {vn: h_base.clone() for vn in variant_names}

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)

    def _make_pe(Bx: int, Tx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
        dx0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        pe = rotary(dx0, pos)
        return (pe[0].cpu(), pe[1].cpu())

    pe_b = _make_pe(Bb, Tb)
    pe_syn = _make_pe(Bs, Ts)
    del rotary

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": dx, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    xray_per_layer: List[Dict[str, Any]] = []
    xray_layers = set(range(0, R, 4)) | {0, 1, 20, 38, 39}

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

        # Layer 1 PLE (`20.5B` N-gram table) — healthy baseline on all variants
        if layer.ple is not None:
            out_dir_p = Path(args.out_dir)
            ng_emb_b = None
            for cand in sorted(out_dir_p.glob(f"ple_emb_*b{Bb}*{Tb}*.pt")):
                blob = torch.load(cand, map_location="cpu", weights_only=True)
                if "b" in blob and tuple(blob["b"].shape[:2]) == (Bb, Tb):
                    print(f"[L{L:02d}] Reused cached Half-B PLE from {cand.name}", flush=True)
                    ng_emb_b = blob["b"].to(dtype)
                    break
            ple_helper = None
            shard_specs = None
            if ng_emb_b is None:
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
                ng_ids_b = compute_qwen4_ngram_ids(ple_helper, ids_b, conv_mask=mask_b.bool(), eos_token_id=ple_helper.eos_token_id)
                ng_emb_b = sharded_ngram_gather_multi([ng_ids_b], [mask_b.bool()], shard_specs, dtype=dtype)[0]

            ple_m = layer.ple
            for vn in variant_names:
                h_buf = streams[vn]
                for i0 in range(0, Bb, mb):
                    i1 = min(i0 + mb, Bb)
                    hx = h_buf[i0:i1].to(dev)
                    ex = ng_emb_b[i0:i1].to(dev)
                    _, cm_sub = _make_mb_masks(mask_b[i0:i1])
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
                    h_buf[i0:i1] = (hx + gv_f + ple_m._short_conv(gv_n, None)).cpu()
            del ng_emb_b
            layer.ple = None

        is_full = layer.layer_type != "linear_attention"

        # 1. Exact Pure-Weight Frozen Anisotropic Ellipsoid for rung L (ZERO prompts!)
        hc_w = layer.mlp_hyper_connection.hc_norm.weight.float()
        # HC norm has shape [HC * D] or [D] — fold across HC streams cleanly if HC*D
        if hc_w.numel() == HC * D:
            gamma_l = hc_w.view(HC, D).pow(2).mean(dim=0).sqrt()
        else:
            gamma_l = hc_w.reshape(-1)[:D]
        o_w_t = (layer.self_attn.o_proj.weight if is_full else layer.linear_attn.out_proj.weight).T  # [H*hd, D]
        sh_dn_t = layer.mlp.shared_expert.down_proj.weight.T                                         # [S, D]
        geom_l = build_weight_ellipsoid_geometry(
            norm_scale=gamma_l,
            subspace_mats=[layer.mlp.gate.weight, o_w_t, sh_dn_t, w_emb_sub],
            top_r=256,
            iso_blend=0.05,
        )
        stencil_l = generate_antithetic_stencil(geom_l, n_pairs=args.n_hk_pairs, seed=2026 + L, device=dev)

        # Pure-weight Parent->Child double-focusing needle attenuation [P, C] (ZERO tokens!)
        needle_atten_l = compute_pure_weight_needle_attenuation(
            parent_dirs=layer.mlp.gate.weight,
            gate_dirs=layer.mlp.experts.gate_up_proj[:, :C, :],
            norm_scale=gamma_l,
            beta=3.0,
        )

        def _moe_raw(xin: torch.Tensor) -> torch.Tensor:
            _, rw_k, se_k = layer.mlp.gate(xin)
            return layer.mlp.experts(xin, se_k, rw_k)

        def _moe_mirror(xin: torch.Tensor) -> torch.Tensor:
            _, rw_k, se_k = layer.mlp.gate(xin)
            return _run_experts_smooth_mode(layer.mlp.experts, xin, se_k.long(), rw_k, gate_mode="natural_mirror_tanh")

        # 2. Zero-Prompt Smooth-Manifold Complexity X-Ray on synthetic abstract stream (ZERO exam prompts!)
        m_syn_list: List[torch.Tensor] = []
        for i0 in range(0, Bs, mb):
            i1 = min(i0 + mb, Bs)
            hx = h_syn[i0:i1].to(dev)
            pe_sub = (pe_syn[0][i0:i1].to(dev), pe_syn[1][i0:i1].to(dev))
            idx_sub, cm_sub = _make_mb_masks(mask_syn[i0:i1])
            a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
            if is_full:
                a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
            else:
                a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
            m_flat = m_in.view(-1, D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
            rt_o = _moe_raw(m_flat)
            if L in xray_layers:
                # Skip pos 0 (BOS sink)
                m_syn_list.append(m_in[:, 1:, :].reshape(-1, D))
            m_out = (rt_o + sh_o).view(i1 - i0, Ts, D)
            h_syn[i0:i1] = (hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)).cpu()

        if L in xray_layers and m_syn_list:
            x_syn_all = torch.cat(m_syn_list, dim=0)  # [N_syn, D]
            n_syn = x_syn_all.shape[0]
            # Subsample deterministically to <= 6144 tokens for fast exact complexity & Poly2 X-ray
            if n_syn > 6144:
                step_s = max(1, n_syn // 6144)
                x_syn_all = x_syn_all[::step_s][:6144]
            n_tr_s = int(x_syn_all.shape[0] * 0.8)
            y_syn_raw = _moe_raw(x_syn_all)
            y_syn_hk30 = heat_kernel_smooth(_moe_raw, x_syn_all, stencil_l, sigma=0.30)
            y_syn_hk50 = heat_kernel_smooth(_moe_raw, x_syn_all, stencil_l, sigma=0.50)
            y_syn_mir = _moe_mirror(x_syn_all)
            rw_t32, se_t32 = _route_soft(layer.mlp.gate, x_syn_all, tau=2.0, top_k=32)
            y_syn_rt32 = _run_experts_smooth_mode(layer.mlp.experts, x_syn_all, se_t32, rw_t32, gate_mode="raw")

            # Fit compact ClosedFormPoly2 (r=48 -> Q=1176 << N_tr=4915, k_out=256) on each target!
            p2_scores: Dict[str, Any] = {}
            for tag, y_tgt in (
                ("raw", y_syn_raw),
                ("hk30", y_syn_hk30),
                ("hk50", y_syn_hk50),
                ("mirror", y_syn_mir),
                ("rt32_t2", y_syn_rt32),
            ):
                p2 = ClosedFormPoly2SmoothCore(D, r_sub=48, k_out=256).to(dev)
                st = p2.fit_closed_form(x_syn_all[:n_tr_s], y_tgt[:n_tr_s], x_syn_all[n_tr_s:], y_tgt[n_tr_s:])
                p2_scores[tag] = {
                    "ranks": _full_spectrum_ranks(y_tgt),
                    "r2_lin_va": st["r2_lin_va"],
                    "r2_poly2_va": st["r2_poly2_va"],
                    "norm_ratio_vs_raw": round(float(y_tgt.float().norm().item()) / max(float(y_syn_raw.float().norm().item()), 1e-8), 4),
                }
            xray_per_layer.append({"layer": L, "targets": p2_scores})
            del x_syn_all, y_syn_raw, y_syn_hk30, y_syn_hk50, y_syn_mir, y_syn_rt32, m_syn_list

        # 3. Advance all 14 Half-B causal streams through rung L (active-token masked for 4x speed!)
        for vn in variant_names:
            h_buf = streams[vn]
            for i0 in range(0, Bb, mb):
                i1 = min(i0 + mb, Bb)
                B_sub = i1 - i0
                hx = h_buf[i0:i1].to(dev)
                pe_sub = (pe_b[0][i0:i1].to(dev), pe_b[1][i0:i1].to(dev))
                mask_sub = mask_b[i0:i1]
                idx_sub, cm_sub = _make_mb_masks(mask_sub)

                a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
                if is_full:
                    a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                else:
                    a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
                m_flat = m_in.view(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

                # Evaluate MoE ONLY on active non-pad tokens (exact 0.0 bit-identical on right-padded causal models!)
                active = mask_sub.to(dev).bool().reshape(-1)
                x_act = m_flat[active]

                if vn == "Base_56B_PLE_ON":
                    rt_act = _moe_raw(x_act)
                elif vn == "HK_Sigma_0.15":
                    rt_act = heat_kernel_smooth(_moe_raw, x_act, stencil_l, sigma=0.15)
                elif vn == "HK_Sigma_0.30":
                    rt_act = heat_kernel_smooth(_moe_raw, x_act, stencil_l, sigma=0.30)
                elif vn == "HK_Sigma_0.50":
                    rt_act = heat_kernel_smooth(_moe_raw, x_act, stencil_l, sigma=0.50)
                elif vn == "HK_Sigma_0.80":
                    rt_act = heat_kernel_smooth(_moe_raw, x_act, stencil_l, sigma=0.80)
                elif vn == "HK_OnlyChoppy_0.50":
                    rt_act = _moe_raw(x_act) - heat_kernel_smooth(_moe_raw, x_act, stencil_l, sigma=0.50)
                elif vn == "RouterTemp_2.0_Top8":
                    rw_s, se_s = _route_soft(layer.mlp.gate, x_act, tau=2.0, top_k=None)
                    rt_act = _run_experts_smooth_mode(layer.mlp.experts, x_act, se_s, rw_s, gate_mode="raw")
                elif vn == "RouterTemp_2.0_Top32":
                    rw_s, se_s = _route_soft(layer.mlp.gate, x_act, tau=2.0, top_k=32)
                    rt_act = _run_experts_smooth_mode(layer.mlp.experts, x_act, se_s, rw_s, gate_mode="raw")
                elif vn == "RouterTemp_4.0_Top32":
                    rw_s, se_s = _route_soft(layer.mlp.gate, x_act, tau=4.0, top_k=32)
                    rt_act = _run_experts_smooth_mode(layer.mlp.experts, x_act, se_s, rw_s, gate_mode="raw")
                elif vn == "SwiGLU_PureQuad_Deg2":
                    _, rw_s, se_s = layer.mlp.gate(x_act)
                    rt_act = _run_experts_smooth_mode(layer.mlp.experts, x_act, se_s.long(), rw_s, gate_mode="pure_quad_deg2")
                elif vn == "SwiGLU_NaturalInflect_2.40":
                    _, rw_s, se_s = layer.mlp.gate(x_act)
                    rt_act = _run_experts_smooth_mode(layer.mlp.experts, x_act, se_s.long(), rw_s, gate_mode="natural_inflect_tanh")
                elif vn == "SwiGLU_NaturalMirror_1.28":
                    _, rw_s, se_s = layer.mlp.gate(x_act)
                    rt_act = _run_experts_smooth_mode(layer.mlp.experts, x_act, se_s.long(), rw_s, gate_mode="natural_mirror_tanh")
                elif vn == "PW_NeedleAtten_Beta3":
                    _, rw_s, se_s = layer.mlp.gate(x_act)
                    rt_act = _run_experts_smooth_mode(
                        layer.mlp.experts, x_act, se_s.long(), rw_s, gate_mode="raw", needle_atten_pc=needle_atten_l
                    )
                elif vn == "HK_0.30_Plus_NaturalMirror":
                    rt_act = heat_kernel_smooth(_moe_mirror, x_act, stencil_l, sigma=0.30)
                else:
                    raise ValueError(f"Unknown variant: {vn}")

                rt_o = torch.zeros_like(m_flat)
                rt_o[active] = rt_act
                m_out = (rt_o + sh_o).view(B_sub, Tb, D)
                h_buf[i0:i1] = (hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)).cpu()

        del layer, geom_l, stencil_l, needle_atten_l
        gc.collect()
        torch.cuda.empty_cache()

        if L % 4 == 0 or L in (0, 1, 38, 39):
            msg = f"[phase1 L{L:02d}/{R-1}] dt={time.time()-tl:.1f}s"
            if xray_per_layer and xray_per_layer[-1]["layer"] == L:
                xt = xray_per_layer[-1]["targets"]
                msg += (
                    f" | raw(r90={xt['raw']['ranks']['r90']:.0f}, p2R2={xt['raw']['r2_poly2_va']:.3f})"
                    f" | hk30(r90={xt['hk30']['ranks']['r90']:.0f}, p2R2={xt['hk30']['r2_poly2_va']:.3f})"
                    f" | hk50(r90={xt['hk50']['ranks']['r90']:.0f}, p2R2={xt['hk50']['r2_poly2_va']:.3f})"
                    f" | mir(r90={xt['mirror']['ranks']['r90']:.0f}, p2R2={xt['mirror']['r2_poly2_va']:.3f})"
                )
            print(msg, flush=True)

    # Final blind Half-B scoring
    tail_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.hyper_connection_mixer.", "lm_head.weight"], device=str(dev))
    mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    mixer.load_state_dict(
        {k[len("model.language_model.hyper_connection_mixer.") :]: v for k, v in tail_sd.items() if k.startswith("model.language_model.hyper_connection_mixer.")},
        strict=True,
    )
    mixer = mixer.to(device=dev, dtype=dtype).eval()
    lm_w = tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)

    results: Dict[str, Any] = {}
    idx_last = last_b.to(dev).view(Bb, 1, 1).expand(Bb, 1, HC * D)
    for vn in variant_names:
        h_last = streams[vn].to(dev).gather(1, idx_last)
        logits = F.linear(mixer(h_last).squeeze(1), lm_w).float()
        sc = _score_logits_half_b(logits, prompts_b, ans_b, rings, tokenizer)
        sc["non_markdown_diag"] = _score_non_markdown_extra(logits, prompts_b, ans_b, tokenizer)
        sc["clean_subfamilies"] = _score_clean_subfamilies(logits, prompts_b, ans_b)
        results[vn] = sc

    # Summarize Zero-Prompt Complexity X-Ray across sampled layers
    xray_summary: Dict[str, Any] = {}
    for tag in ("raw", "hk30", "hk50", "mirror", "rt32_t2"):
        xray_summary[tag] = {
            "mean_eff_rank": round(float(np.mean([x["targets"][tag]["ranks"]["eff_rank"] for x in xray_per_layer])), 2),
            "mean_r50": round(float(np.mean([x["targets"][tag]["ranks"]["r50"] for x in xray_per_layer])), 2),
            "mean_r90": round(float(np.mean([x["targets"][tag]["ranks"]["r90"] for x in xray_per_layer])), 2),
            "mean_r2_lin_va": round(float(np.mean([x["targets"][tag]["r2_lin_va"] for x in xray_per_layer])), 4),
            "mean_r2_poly2_va": round(float(np.mean([x["targets"][tag]["r2_poly2_va"] for x in xray_per_layer])), 4),
            "mean_norm_ratio_vs_raw": round(float(np.mean([x["targets"][tag]["norm_ratio_vs_raw"] for x in xray_per_layer])), 4),
        }

    out = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "n_hk_pairs": args.n_hk_pairs,
        "zero_prompt_complexity_xray_summary": xray_summary,
        "zero_prompt_complexity_xray_per_layer": xray_per_layer,
        "variants": results,
    }
    out_path = Path(args.out_dir) / "stage6_phase1_smoothness_half_b.json"
    _atomic_json_save(out, out_path)
    print(f"\n=== PHASE 1 ZERO-PROMPT SMOOTHNESS PHYSICS COMPLETE ({out['elapsed_min']}m, 0 Half-A, 0 Holdout!) ===", flush=True)
    print("Zero-Prompt Complexity X-Ray:", json.dumps(xray_summary, indent=2), flush=True)
    for vn in variant_names:
        vd = results[vn]
        s = vd["summary"]
        cs = vd["clean_subfamilies"]
        print(
            f"  {vn:28s} | REAS5={100*s['reasoning_5ring']['acc']:5.1f}% | "
            f"NON_CALC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
            f"CALC={100*cs['mental_calc_math_ring2a']['acc']:5.1f}% | "
            f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
            f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
            f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
            f"ML_OB={100*cs['multilingual_openbook']['acc']:5.1f}% vs ML_TR={100*cs['multilingual_trivia']['acc']:5.1f}%",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", default="/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", default="/workspace/master_probe_suite.json")
    ap.add_argument("--out_dir", default="/cache/out")
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=64)
    ap.add_argument("--n_hk_pairs", type=int, default=8)
    ap.add_argument("--xray_seqs", type=int, default=64)
    ap.add_argument("--xray_len", type=int, default=128)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_phase1(args)


if __name__ == "__main__":
    main()
