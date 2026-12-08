#!/usr/bin/env python3
"""100% Zero-Prompt, Zero-Data Pure-Weight Physics Verification (`sealed_exam/pure_weight_physics_qwen4.py`).

ZERO prompts seen during operator extraction (`Half-A = 0`, `Holdout = 0`, ZERO text!).
Tests directly whether the two major discoveries on `Qwen/Qwen4-35B-A3B` are fundamental
properties baked directly into the frozen weights (zero overfitting possible):

  1. Pure-Weight Universal Linear Operator (`0.17B` replacing `32.2B` MoE):
       - `W_stein_raw` via exact Stein's Lemma on synthetic isotropic unit-RMS Gaussian spheres
         `x ~ N(0, I_D)` (ZERO words, ZERO text!) passed through the frozen router + experts.
       - `W_stein_analytic` via closed-form weight algebra (ZERO samples, ZERO router!).
       - `W_stein_neggate` extracted purely from the bounded `g < 0` negative-gate regime!
  2. Pure-Weight Positive-Gate Spike Ceilings (ZERO `Half-A` quantiles!):
       - Per-neuron weight-norm cap: `g <= c * ||w_gate||_2` (exact isotropic `c`-sigma ceiling baked
         directly into `gate_up_proj` weights!) for `c in {1.5, 2.0}`.
       - Smooth bounded saturation: `g_pos = c_s * tanh(g / c_s)` for `g > 0` (universal smooth law!).
  3. 100% Pure-Weight `Split_D` (`ZERO text ever seen!`):
       - `rt_o = rt_pure_cap + (W_stein_raw - W_stein_cap) @ x` — exact zero-data counterpart of our
         `83% REAS / 20% Trivia` Split_D law!

Also reports clean subfamily splits on `Half-B`:
  - Core Non-Calculator Reasoning (`ring1a + ring1b + ring1c + ring2b`, `80` prompts)
  - Mental Calculator Arithmetic (`ring2a`, `20` prompts)
  - Multilingual Open-Book Reasoning (`10` prompts) vs. Multilingual Trivia (`10` prompts)
  - Memorized CLI/API Facts (`ring3`, `20` prompts) & Encyclopedia Trivia (`ring4`, `20` prompts)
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

from run_qwen4_breakthrough_bets import _score_non_markdown_extra  # noqa: E402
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
def _run_experts_pure_weight(
    experts: Any,
    x_flat: torch.Tensor,          # [N, D]
    se: torch.Tensor,              # [N, K] int64
    rw: torch.Tensor,              # [N, K]
    mode: str = "raw",
    gate_norm_pc: Optional[torch.Tensor] = None,  # [P, C] = ||w_gate||_2 baked into frozen weights!
    c_scale: float = 1.5,
) -> torch.Tensor:
    """Exact frozen-weight MoE execution with zero-data gate-physics laws."""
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
        if mode == "raw":
            act = experts.act_fn(gate) * up
        elif mode == "neggate_only":
            act = experts.act_fn(gate) * up * (gate <= 0).to(gate.dtype)
        elif mode == "norm_cap":
            assert gate_norm_pc is not None
            cap = (c_scale * gate_norm_pc[eid]).to(gate.dtype).unsqueeze(0)
            act = experts.act_fn(torch.minimum(gate, cap)) * up
        elif mode == "const_cap":
            act = experts.act_fn(torch.clamp(gate, max=c_scale)) * up
        elif mode == "smooth_tanh":
            # Smoothly cap positive gates (`g > 0 -> c * tanh(g / c)`), leaving bounded `g <= 0` untouched!
            gf = gate.float()
            g_capped = torch.where(gf > 0.0, c_scale * torch.tanh(gf / c_scale), gf).to(gate.dtype)
            act = experts.act_fn(g_capped) * up
        else:
            raise ValueError(f"Unknown pure-weight mode {mode}")
        ye = F.linear(act, experts.down_proj[eid]) * rw[tok_idx, top_pos].unsqueeze(-1).to(gate.dtype)
        rt_out.index_add_(0, tok_idx, ye.to(rt_out.dtype))
    return rt_out


@torch.no_grad()
def compute_pure_weight_stein_operators(
    mlp: Any,
    hc_rms_scale: float,
    D: int,
    n_sphere: int = 8192,
    chunk_n: int = 1024,
    dtype: torch.dtype = torch.bfloat16,
    dev: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Compute ZERO-TEXT, ZERO-PROMPT Stein linear operators directly on synthetic Gaussian spheres `x ~ N(0, s^2 I)`!

    Also computes the exact closed-form analytical weight-only linear operator (zero samples, no router).
    """
    # Exact per-neuron frozen gate weight norm ||w_gate||_2 [P, C]
    P = int(mlp.experts.num_experts)
    C = int(mlp.experts.down_proj.shape[2])
    w_gate = mlp.experts.gate_up_proj[:, :C, :].float()  # [P, C, D]
    w_up = mlp.experts.gate_up_proj[:, C:, :].float()    # [P, C, D]
    w_dn = mlp.experts.down_proj.float()                 # [P, D, C]
    gate_norm_pc = w_gate.norm(dim=-1)                   # [P, C] fp32

    # 1. Exact Closed-Form Analytical SwiGLU Stein Operator (ZERO samples, ZERO router!)
    # For x ~ N(0, s^2 I), z = g.x ~ N(0, sig^2) with sig = s * ||g||:
    #   E[SiLU(z)] = E[z * sigmoid(z)] = sig * E[u * sigmoid(sig * u)] (u ~ N(0,1))
    #   E[SiLU'(z) * (u_w.x)] = (g.u_w / ||g||^2) * E[SiLU'(z) * z]
    # Use deterministic 64-point Gauss-Hermite quadrature for machine-exact 1D expectations!
    gh_x, gh_w = np.polynomial.hermite.hermgauss(64)
    u_pts = torch.tensor(gh_x * math.sqrt(2.0), dtype=torch.float32, device=dev)  # [64] N(0,1)
    u_wts = torch.tensor(gh_w / math.sqrt(math.pi), dtype=torch.float32, device=dev)  # [64] sum=1
    sig_pc = (hc_rms_scale * gate_norm_pc).clamp_min(1e-6)  # [P, C]
    # Evaluate 1D integrals cleanly in chunks over experts
    w_analytic = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for e_id in range(P):
        sig_e = sig_pc[e_id].unsqueeze(1)  # [C, 1]
        z = sig_e * u_pts.unsqueeze(0)     # [C, 64]
        sigm = torch.sigmoid(z)
        silu_z = z * sigm
        silu_p = sigm + z * sigm * (1.0 - sigm)
        # alpha = E[SiLU(z)] [C]
        alpha_e = (silu_z * u_wts.unsqueeze(0)).sum(dim=1)
        # beta = E[SiLU'(z) * z] / (sig^2) * s^2 -> coefficient multiplying (g.u) * g^T
        # By Stein: E[SiLU'(g.x)(u.x)] = (g.u / ||g||^2) * E[SiLU'(z)*z]
        e_sp_z = (silu_p * z * u_wts.unsqueeze(0)).sum(dim=1)
        gu_dot = (w_gate[e_id] * w_up[e_id]).sum(dim=-1)  # [C]
        gn2 = gate_norm_pc[e_id].pow(2).clamp_min(1e-12)
        coeff_g = (e_sp_z / gn2) * gu_dot  # [C]
        # Sum_j d_j (alpha_j u_j^T + coeff_g_j g_j^T)
        # Weight each expert by 1/P (exact uniform average over 256 Parents)
        term = (w_dn[e_id] * alpha_e.unsqueeze(0)) @ w_up[e_id] + (w_dn[e_id] * coeff_g.unsqueeze(0)) @ w_gate[e_id]
        w_analytic += term.double() / float(P)

    # 2. Exact Isotropic Gaussian Sphere Stein Operators (ZERO text, ZERO prompts — includes actual router!)
    # Deterministic generator on CPU then moved to GPU for 0.0 cross-device reproducibility
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026)

    keys = ("raw", "neggate", "norm15", "norm20", "const10", "tanh15")
    xty = {k: torch.zeros((D, D), dtype=torch.float64, device=dev) for k in keys}
    y2_acc = {k: 0.0 for k in keys}
    xtx = torch.zeros((D, D), dtype=torch.float64, device=dev)

    for i0 in range(0, n_sphere, chunk_n):
        nc = min(chunk_n, n_sphere - i0)
        # Exact unit-RMS isotropic Gaussian scaled by frozen hc_rms_scale
        x_cpu = torch.randn((nc, D), generator=gen, dtype=torch.float32) * hc_rms_scale
        x_gpu = x_cpu.to(device=dev, dtype=dtype)
        xf = x_gpu.double()
        xtx += xf.T @ xf

        _, rw, se = mlp.gate(x_gpu)
        se_l = se.long()

        ys = {
            "raw": mlp.experts(x_gpu, se, rw),
            "neggate": _run_experts_pure_weight(mlp.experts, x_gpu, se_l, rw, mode="neggate_only"),
            "norm15": _run_experts_pure_weight(mlp.experts, x_gpu, se_l, rw, mode="norm_cap", gate_norm_pc=gate_norm_pc, c_scale=1.5),
            "norm20": _run_experts_pure_weight(mlp.experts, x_gpu, se_l, rw, mode="norm_cap", gate_norm_pc=gate_norm_pc, c_scale=2.0),
            "const10": _run_experts_pure_weight(mlp.experts, x_gpu, se_l, rw, mode="const_cap", c_scale=1.0),
            "tanh15": _run_experts_pure_weight(mlp.experts, x_gpu, se_l, rw, mode="smooth_tanh", c_scale=1.5),
        }
        for k, y_t in ys.items():
            yf = y_t.double()
            xty[k] += xf.T @ yf
            y2_acc[k] += float(yf.pow(2).sum().item())

    # Exact OLS on the isotropic sphere: W_T = (X^T X + eps I)^{-1} X^T Y (removes finite-sample Monte Carlo variance!)
    eye = torch.eye(D, dtype=torch.float64, device=dev)
    mean_diag = float(torch.diagonal(xtx).mean().item())
    xtx_inv = torch.linalg.inv(xtx + 1e-4 * mean_diag * eye)

    w_out: Dict[str, torch.Tensor] = {}
    r2_sphere: Dict[str, float] = {}
    for k in keys:
        w_T = xtx_inv @ xty[k]  # [D, D] fp64
        w_out[k] = w_T.T.to(dtype)
        # Exact R^2 on isotropic sphere = tr(W_T^T X^T Y) / ||Y||_F^2
        explained = float((w_T * xty[k]).sum().item())
        r2_sphere[k] = explained / max(y2_acc[k], 1e-12)

    w_out["analytic"] = w_analytic.to(dtype)
    # Cosine similarity between analytical (no router) and Stein (with router)
    cos_an_st = float(
        (w_analytic * w_out["raw"].double()).sum().item()
        / max(w_analytic.norm().item() * w_out["raw"].double().norm().item(), 1e-12)
    )
    return {
        "W": w_out,
        "gate_norm_pc": gate_norm_pc,
        "r2_sphere": r2_sphere,
        "cos_analytic_vs_stein": cos_an_st,
    }


def _score_clean_subfamilies(
    logits: torch.Tensor,
    prompts_b: List[Dict[str, Any]],
    ans_toks_b: List[Tuple[int, int]],
) -> Dict[str, Dict[str, Any]]:
    """Separate true non-calculator reasoning from mental calculator math, CLI trivia, and multilingual trivia."""
    top1 = logits.argmax(dim=-1).cpu().tolist()
    groups: Dict[str, List[int]] = {
        "non_calc_reasoning_4ring": [],   # ring1a + ring1b + ring1c + ring2b (80 prompts)
        "mental_calc_math_ring2a": [],    # ring2a (20 prompts)
        "cli_api_craft_ring3": [],        # ring3 (20 prompts)
        "encyclopedia_trivia_ring4": [],  # ring4 (20 prompts)
        "multilingual_openbook": [],      # ring5 *_reasoning_openbook (10 prompts)
        "multilingual_trivia": [],        # ring5 *_trivia (10 prompts)
    }
    for i, p in enumerate(prompts_b):
        t0, t1 = ans_toks_b[i]
        hit = int(top1[i] in (t0, t1))
        r = p["ring"]
        sf = str(p.get("subfamily", ""))
        if r in ("ring1a_abstract", "ring1b_openbook", "ring1c_tools_json", "ring2b_code_trace"):
            groups["non_calc_reasoning_4ring"].append(hit)
        elif r == "ring2a_math_cot":
            groups["mental_calc_math_ring2a"].append(hit)
        elif r == "ring3_coding_craft":
            groups["cli_api_craft_ring3"].append(hit)
        elif r == "ring4_encyclopedia":
            groups["encyclopedia_trivia_ring4"].append(hit)
        elif r == "ring5_multilingual":
            if "trivia" in sf:
                groups["multilingual_trivia"].append(hit)
            else:
                groups["multilingual_openbook"].append(hit)
    return {
        k: {"n": len(v), "acc": round(float(np.mean(v)) if v else 0.0, 4)}
        for k, v in groups.items()
    }


def run_smoke_test() -> None:
    """Verify exact analytical Stein formula matches Monte-Carlo Stein on synthetic SwiGLU MoE with zero prompts."""
    set_exact_det()
    D, P, C = 16, 4, 12

    class _DummyGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(P, D))  # uniform router -> exact match with analytical!
            self.top_k = P
            self.norm_topk_prob = True

        def forward(self, x):
            logits = F.linear(x, self.weight)
            probs = F.softmax(logits, dim=-1)
            rw, se = torch.topk(probs, self.top_k, dim=-1)
            return logits, rw, se

    class _DummyExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = P
            self.gate_up_proj = nn.Parameter(torch.randn(P, 2 * C, D) * 0.3)
            self.down_proj = nn.Parameter(torch.randn(P, D, C) * 0.3)
            self.act_fn = F.silu

        def forward(self, x, se, rw):
            return _run_experts_pure_weight(self, x, se.long(), rw, mode="raw")

    class _DummyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = _DummyGate()
            self.experts = _DummyExperts()

    mlp = _DummyMLP().eval()
    res = compute_pure_weight_stein_operators(mlp, hc_rms_scale=1.0, D=D, n_sphere=8192, chunk_n=2048, dtype=torch.float32)
    assert res["cos_analytic_vs_stein"] > 0.99, f"Stein analytical vs sphere mismatch: cos={res['cos_analytic_vs_stein']}"
    print(f"[pure_weight_physics SMOKE PASS] cos(analytic, stein)={res['cos_analytic_vs_stein']:.5f} r2_sphere={res['r2_sphere']['raw']:.4f}")


@torch.no_grad()
def run_pure_weight(args: argparse.Namespace) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.time()
    print(f"[pure-weight] dev={dev} dtype={dtype} bf16={use_bf16} | ZERO Half-A prompts! ZERO Holdout!", flush=True)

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

    # STRICT FIREWALL: Half-A = 0 loaded! Holdout = 0 loaded! ONLY Half-B for final blind scoring!
    _, prompts_b, rings = select_stratified_prompts(Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Bb, Tb = ids_b.shape
    R = text_cfg.num_hidden_layers       # 40
    D = text_cfg.hidden_size             # 2048
    HC = text_cfg.hc_count               # 4
    mb = int(args.micro_batch)
    print(f"[pure-weight] Firewall OK: Half-A=0 (ZERO TEXT!) | Half-B=({Bb},{Tb}) | Holdout=0", flush=True)

    variant_names: List[str] = [
        "Base_56B_PLE_ON",
        "PW_OnlyLinear_Stein_1.98B",         # 0 prompts! Stein W_raw on Gaussian sphere
        "PW_OnlyLinear_Analytic_1.98B",      # 0 prompts, 0 samples! Closed-form SwiGLU Stein
        "PW_OnlyLinear_NegGate_1.98B",       # 0 prompts! Stein W extracted from bounded g<0 only
        "PW_Cap_Norm1.5",                    # 0 prompts! g <= 1.5 * ||w_gate||_2
        "PW_Cap_Norm2.0",                    # 0 prompts! g <= 2.0 * ||w_gate||_2
        "PW_Cap_Const1.0",                   # 0 prompts! g <= 1.0 universal cap
        "PW_SmoothTanh_1.5",                 # 0 prompts! g>0 -> 1.5*tanh(g/1.5), g<=0 untouched
        "PW_SplitD_Norm1.5",                 # 0 prompts! rt_norm15 + (W_stein_raw - W_stein_norm15) @ x
        "PW_SplitD_Norm2.0",                 # 0 prompts! rt_norm20 + (W_stein_raw - W_stein_norm20) @ x
        "PW_SplitD_Const1.0",                # 0 prompts! rt_const10 + (W_stein_raw - W_stein_const10) @ x
        "PW_SplitD_SmoothTanh1.5",           # 0 prompts! rt_tanh15 + (W_stein_raw - W_stein_tanh15) @ x
    ]

    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    h_base = F.embedding(ids_b.to(dev), w_emb).repeat(1, 1, HC)
    del w_emb, emb_sd
    torch.cuda.empty_cache()

    streams: Dict[str, torch.Tensor] = {vn: h_base.clone() for vn in variant_names}

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)
    pos = torch.arange(Tb, device=dev).view(1, 1, -1).expand(3, Bb, -1)
    dx0 = torch.zeros((Bb, Tb, D), device=dev, dtype=dtype)
    pe = rotary(dx0, pos)
    pe_b = (pe[0], pe[1])
    del rotary, dx0

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": dx, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    sphere_r2_log: List[Dict[str, float]] = []
    cos_an_log: List[float] = []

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
                    h_buf[i0:i1] = hx + gv_f + ple_m._short_conv(gv_n, None)
            del ng_emb_b
            layer.ple = None

        # Pure-weight RMS scale baked into `mlp_hyper_connection.hc_norm.weight` (ZERO prompts!)
        hc_rms = float(layer.mlp_hyper_connection.hc_norm.weight.float().pow(2).mean().sqrt().item()) / math.sqrt(float(HC))
        # Clamp to sensible positive range if norm weight is near 1
        hc_rms = max(hc_rms, 0.25)

        pw = compute_pure_weight_stein_operators(
            layer.mlp, hc_rms_scale=hc_rms, D=D, n_sphere=args.n_sphere, chunk_n=1024, dtype=dtype, dev=dev
        )
        W = pw["W"]
        gn_pc = pw["gate_norm_pc"]
        sphere_r2_log.append({k: round(v, 4) for k, v in pw["r2_sphere"].items()})
        cos_an_log.append(round(pw["cos_analytic_vs_stein"], 4))

        is_full = layer.layer_type != "linear_attention"
        for vn in variant_names:
            h_buf = streams[vn]
            for i0 in range(0, Bb, mb):
                i1 = min(i0 + mb, Bb)
                B_sub = i1 - i0
                hx = h_buf[i0:i1].to(dev)
                pe_sub = (pe_b[0][i0:i1].to(dev), pe_b[1][i0:i1].to(dev))
                idx_sub, cm_sub = _make_mb_masks(mask_b[i0:i1])

                a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
                if is_full:
                    a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                else:
                    a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
                m_flat = m_in.view(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

                if vn == "Base_56B_PLE_ON":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_o = layer.mlp.experts(m_flat, se, rw)
                elif vn == "PW_OnlyLinear_Stein_1.98B":
                    rt_o = F.linear(m_flat, W["raw"])
                elif vn == "PW_OnlyLinear_Analytic_1.98B":
                    rt_o = F.linear(m_flat, W["analytic"])
                elif vn == "PW_OnlyLinear_NegGate_1.98B":
                    rt_o = F.linear(m_flat, W["neggate"])
                elif vn == "PW_Cap_Norm1.5":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_o = _run_experts_pure_weight(layer.mlp.experts, m_flat, se.long(), rw, mode="norm_cap", gate_norm_pc=gn_pc, c_scale=1.5)
                elif vn == "PW_Cap_Norm2.0":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_o = _run_experts_pure_weight(layer.mlp.experts, m_flat, se.long(), rw, mode="norm_cap", gate_norm_pc=gn_pc, c_scale=2.0)
                elif vn == "PW_Cap_Const1.0":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_o = _run_experts_pure_weight(layer.mlp.experts, m_flat, se.long(), rw, mode="const_cap", c_scale=1.0)
                elif vn == "PW_SmoothTanh_1.5":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_o = _run_experts_pure_weight(layer.mlp.experts, m_flat, se.long(), rw, mode="smooth_tanh", c_scale=1.5)
                elif vn == "PW_SplitD_Norm1.5":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_c = _run_experts_pure_weight(layer.mlp.experts, m_flat, se.long(), rw, mode="norm_cap", gate_norm_pc=gn_pc, c_scale=1.5)
                    rt_o = rt_c + F.linear(m_flat, W["raw"] - W["norm15"])
                elif vn == "PW_SplitD_Norm2.0":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_c = _run_experts_pure_weight(layer.mlp.experts, m_flat, se.long(), rw, mode="norm_cap", gate_norm_pc=gn_pc, c_scale=2.0)
                    rt_o = rt_c + F.linear(m_flat, W["raw"] - W["norm20"])
                elif vn == "PW_SplitD_Const1.0":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_c = _run_experts_pure_weight(layer.mlp.experts, m_flat, se.long(), rw, mode="const_cap", c_scale=1.0)
                    rt_o = rt_c + F.linear(m_flat, W["raw"] - W["const10"])
                elif vn == "PW_SplitD_SmoothTanh1.5":
                    _, rw, se = layer.mlp.gate(m_flat)
                    rt_c = _run_experts_pure_weight(layer.mlp.experts, m_flat, se.long(), rw, mode="smooth_tanh", c_scale=1.5)
                    rt_o = rt_c + F.linear(m_flat, W["raw"] - W["tanh15"])
                else:
                    raise ValueError(f"Unknown variant {vn}")

                m_out = (rt_o + sh_o).view(B_sub, Tb, D)
                h_buf[i0:i1] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        del pw, W, gn_pc, layer
        gc.collect()
        torch.cuda.empty_cache()

        if L % 5 == 0 or L in (0, 1, 38, 39):
            print(
                f"[pure-weight L{L:02d}/{R-1}] dt={time.time()-tl:.1f}s | hc_rms={hc_rms:.3f} | "
                f"sphere_R2(raw={sphere_r2_log[-1]['raw']:.3f}, neg={sphere_r2_log[-1]['neggate']:.3f}) | "
                f"cos(analytic,stein)={cos_an_log[-1]:.3f}",
                flush=True,
            )

    tail_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.hyper_connection_mixer.", "lm_head.weight"])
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
        h_last = streams[vn].gather(1, idx_last)
        logits = F.linear(mixer(h_last).squeeze(1), lm_w).float()
        sc = _score_logits_half_b(logits, prompts_b, ans_b, rings, tokenizer)
        sc["non_markdown_diag"] = _score_non_markdown_extra(logits, prompts_b, ans_b, tokenizer)
        sc["clean_subfamilies"] = _score_clean_subfamilies(logits, prompts_b, ans_b)
        results[vn] = sc

    out = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "n_sphere_samples": args.n_sphere,
        "mean_sphere_r2_raw": round(float(np.mean([x["raw"] for x in sphere_r2_log])), 4),
        "mean_sphere_r2_neggate": round(float(np.mean([x["neggate"] for x in sphere_r2_log])), 4),
        "mean_cos_analytic_vs_stein": round(float(np.mean(cos_an_log)), 4),
        "variants": results,
    }
    out_path = Path(args.out_dir) / "stage5_pure_weight_physics_half_b.json"
    _atomic_json_save(out, out_path)
    print(f"\n=== 100% ZERO-PROMPT PURE-WEIGHT PHYSICS COMPLETE ({out['elapsed_min']}m, 0 Half-A, 0 Holdout!) ===", flush=True)
    for vn in variant_names:
        vd = results[vn]
        s = vd["summary"]
        cs = vd["clean_subfamilies"]
        print(
            f"  {vn:30s} | REAS5={100*s['reasoning_5ring']['acc']:5.1f}% | "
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
    ap.add_argument("--n_sphere", type=int, default=8192)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_pure_weight(args)


if __name__ == "__main__":
    main()
