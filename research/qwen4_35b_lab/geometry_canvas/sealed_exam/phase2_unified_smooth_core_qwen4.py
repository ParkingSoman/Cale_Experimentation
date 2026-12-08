#!/usr/bin/env python3
"""Phase 2: Collapse ALL 32.2B of 256 MoE Parents into ONE Combined Smooth Component (`sealed_exam/phase2_unified_smooth_core_qwen4.py`).

100% ZERO-EXAM-PROMPT EXTRACTION (`Half-A = 0`, `Holdout = 0`, `PLE ON`, `no_dc`, `TF32=False`):
  Replaces the ENTIRE `32.2B` 256-Parent MoE wall across all 40 rungs of `Qwen/Qwen4-35B-A3B` with
  ONE single combined smooth operator (`~1.98B–3.5B` total active Core, `0` of 256 experts kept!),
  using ONLY:
    - Source A (`0` tokens): Frozen anisotropic weight ellipsoid (`hc_norm.weight` x frozen weight subspace)
    - Source B (`~65k–131k` zero-prompt synthetic abstract tokens): pure copy/binding/mirror/random-walk
      token IDs with ZERO real-world facts, ZERO English trivia, and ZERO exam overlap.

Crucial Architectural Breakthroughs Tested Side-by-Side:
  1. Anisotropic Pure-Weight Ellipsoid Stein (`Core_0Tok_AnisoStein_1.98B`, 0 tokens — fixes Stage 5's isotropic bug!)
  2. Teacher-Forced vs. On-Manifold 40-Rung Sequential Rollout (`Core_Synth_LinearTF_1.98B` vs. `Core_Synth_LinearRoll_1.98B`)
  3. Closed-Form Degree-1 + Degree-2 Smooth Bilinear Core (`Core_Synth_Poly2_TF_2.45B` & `Core_Synth_Poly2_Roll_2.45B`, ZERO SGD!)
  4. ONE Combined Bounded-Curvature Smooth-SwiGLU Core (`Core_Synth_SmoothSwiGLU_Roll_2.8B` [H=2048] & `Core_Synth_WideSmoothSwiGLU_Roll_3.5B` [H=4096])
  5. ONE Combined Bookmark-Gated Smooth Core (`Core_Synth_BookmarkGated_Roll_3.0B`, explicitly gating on `a_out x m_in`!)

All single-component cores solve for the Phase-1 verified smooth target `f_smooth` (`--smooth_target`)
so 100% of compact capacity goes into smooth reasoning — zero wasted on high-frequency trivia spikes.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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

from phase1_smoothness_physics_qwen4 import _route_soft, _run_experts_smooth_mode  # noqa: E402
from pure_weight_physics_qwen4 import _score_clean_subfamilies  # noqa: E402
from run_qwen4_breakthrough_bets import _score_non_markdown_extra  # noqa: E402
from smooth_manifold_core import (  # noqa: E402
    ClosedFormPoly2SmoothCore,
    EllipsoidGeometry,
    UnifiedSmoothSwiGLUCore,
    build_weight_ellipsoid_geometry,
    fit_unified_smooth_swiglu,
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
def fit_closed_form_linear_gpu(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: Optional[torch.Tensor] = None,
    y_va: Optional[torch.Tensor] = None,
    ridge_rel: float = 1e-2,
    chunk_size: int = 4096,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact fp64 closed-form ridge linear operator `W @ x ≈ y` on GPU."""
    dev = x_tr.device
    N, D = x_tr.shape
    xtx = torch.zeros((D, D), dtype=torch.float64, device=dev)
    xty = torch.zeros((D, D), dtype=torch.float64, device=dev)
    y2_tr = 0.0
    for i0 in range(0, N, chunk_size):
        xb = x_tr[i0 : i0 + chunk_size].double()
        yb = y_tr[i0 : i0 + chunk_size].double()
        xtx += xb.T @ xb
        xty += xb.T @ yb
        y2_tr += float(yb.pow(2).sum().item())
    mean_d = float(torch.diagonal(xtx).mean().item())
    eye = torch.eye(D, dtype=torch.float64, device=dev)

    cand_ridges = [ridge_rel]
    if x_va is not None and y_va is not None and x_va.shape[0] > 0:
        cand_ridges = sorted(set([ridge_rel, 1e-1, 1.0, 10.0]))

    best_w = None
    best_va_err = float("inf")
    y2_va = 0.0
    if x_va is not None and y_va is not None and x_va.shape[0] > 0:
        for i0 in range(0, x_va.shape[0], chunk_size):
            y2_va += float(y_va[i0 : i0 + chunk_size].float().pow(2).sum().item())

    for r_rel in cand_ridges:
        w_T = torch.linalg.solve(xtx + max(r_rel * mean_d, 1e-6) * eye, xty)
        w_c = w_T.T.float()
        if x_va is not None and y_va is not None and x_va.shape[0] > 0:
            err_va = 0.0
            for i0 in range(0, x_va.shape[0], chunk_size):
                xb = x_va[i0 : i0 + chunk_size].float()
                yb = y_va[i0 : i0 + chunk_size].float()
                err_va += float((yb - F.linear(xb, w_c)).pow(2).sum().item())
            if err_va < best_va_err:
                best_va_err = err_va
                best_w = w_c
        else:
            best_w = w_c
            break

    assert best_w is not None
    w = best_w
    err_tr = 0.0
    for i0 in range(0, N, chunk_size):
        xb = x_tr[i0 : i0 + chunk_size].float()
        yb = y_tr[i0 : i0 + chunk_size].float()
        err_tr += float((yb - F.linear(xb, w)).pow(2).sum().item())
    stats = {"r2_tr": round(1.0 - err_tr / max(y2_tr, 1e-12), 4)}
    if x_va is not None and y_va is not None and x_va.shape[0] > 0:
        stats["r2_va"] = round(1.0 - best_va_err / max(y2_va, 1e-12), 4)
    return w, stats


@torch.no_grad()
def fit_anisotropic_ellipsoid_stein_0tok(
    target_fn: Callable[[torch.Tensor], torch.Tensor],
    geom: EllipsoidGeometry,
    n_samples: int = 16384,
    chunk_size: int = 2048,
    dtype: torch.dtype = torch.bfloat16,
    dev: torch.device = torch.device("cpu"),
    seed: int = 2026,
) -> Tuple[torch.Tensor, float]:
    """100% ZERO-TOKEN pure-weight linear operator on frozen anisotropic weight ellipsoid `geom`."""
    r, D = geom.eig_vecs.shape
    v_dev = geom.eig_vecs.to(dev)
    s_dev = geom.eig_sqrt.to(dev)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    xtx = torch.zeros((D, D), dtype=torch.float64, device=dev)
    xty = torch.zeros((D, D), dtype=torch.float64, device=dev)
    y2 = 0.0
    for i0 in range(0, n_samples, chunk_size):
        nc = min(chunk_size, n_samples - i0)
        z = torch.randn((nc, r), generator=gen, dtype=torch.float32).to(dev)
        x = ((z * s_dev.unsqueeze(0)) @ v_dev).to(dtype)
        y = target_fn(x)
        xf = x.double()
        yf = y.double()
        xtx += xf.T @ xf
        xty += xf.T @ yf
        y2 += float(yf.pow(2).sum().item())

    mean_d = float(torch.diagonal(xtx).mean().item())
    eye = torch.eye(D, dtype=torch.float64, device=dev)
    w_T = torch.linalg.solve(xtx + max(1e-2 * mean_d, 1e-6) * eye, xty)
    r2 = float((w_T * xty).sum().item()) / max(y2, 1e-12)
    return w_T.T.float(), round(r2, 4)


def build_smooth_target_fn(
    mlp: Any,
    stencil: torch.Tensor,
    smooth_target: str,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build exact Phase-1 verified zero-prompt smooth teacher function `f_smooth(x)`."""

    @torch.no_grad()
    def _raw(xin: torch.Tensor) -> torch.Tensor:
        _, rw, se = mlp.gate(xin)
        return mlp.experts(xin, se, rw)

    @torch.no_grad()
    def _mirror(xin: torch.Tensor) -> torch.Tensor:
        _, rw, se = mlp.gate(xin)
        return _run_experts_smooth_mode(mlp.experts, xin, se.long(), rw, gate_mode="natural_mirror_tanh")

    @torch.no_grad()
    def _inflect(xin: torch.Tensor) -> torch.Tensor:
        _, rw, se = mlp.gate(xin)
        return _run_experts_smooth_mode(mlp.experts, xin, se.long(), rw, gate_mode="natural_inflect_tanh")

    if smooth_target == "raw":
        return _raw
    if smooth_target == "mirror":
        return _mirror
    if smooth_target == "inflect":
        return _inflect
    if smooth_target == "hk15":
        return lambda x: heat_kernel_smooth(_raw, x, stencil, sigma=0.15)
    if smooth_target == "hk30":
        return lambda x: heat_kernel_smooth(_raw, x, stencil, sigma=0.30)
    if smooth_target == "hk50":
        return lambda x: heat_kernel_smooth(_raw, x, stencil, sigma=0.50)
    if smooth_target == "hk30_mirror":
        return lambda x: heat_kernel_smooth(_mirror, x, stencil, sigma=0.30)
    if smooth_target == "hk50_mirror":
        return lambda x: heat_kernel_smooth(_mirror, x, stencil, sigma=0.50)
    if smooth_target == "rt32_t2":
        @torch.no_grad()
        def _rt32(xin: torch.Tensor) -> torch.Tensor:
            rw, se = _route_soft(mlp.gate, xin, tau=2.0, top_k=32)
            return _run_experts_smooth_mode(mlp.experts, xin, se, rw, gate_mode="raw")
        return _rt32
    if smooth_target == "rt32_t2_mirror":
        @torch.no_grad()
        def _rt32_mir(xin: torch.Tensor) -> torch.Tensor:
            rw, se = _route_soft(mlp.gate, xin, tau=2.0, top_k=32)
            return _run_experts_smooth_mode(mlp.experts, xin, se, rw, gate_mode="natural_mirror_tanh")
        return _rt32_mir
    raise ValueError(f"Unknown smooth_target: {smooth_target}")


def run_smoke_test() -> None:
    """Verify 0-token anisotropic ellipsoid Stein, Poly2, and Smooth-SwiGLU on synthetic MoE."""
    set_exact_det()
    N, D = 2048, 32
    gamma = torch.linspace(0.6, 1.5, D)
    basis = torch.randn(16, D)
    geom = build_weight_ellipsoid_geometry(gamma, [basis], top_r=16)

    w_true = torch.randn(D, D) * 0.25
    a1 = torch.randn(4, D) * 0.35
    b1 = torch.randn(4, D) * 0.35
    c1 = torch.randn(D, 4) * 0.35

    def _smooth_teacher(x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, w_true) + ((x @ a1.T) * (x @ b1.T)) @ c1.T

    w0, r2_0 = fit_anisotropic_ellipsoid_stein_0tok(_smooth_teacher, geom, n_samples=2048, chunk_size=512, dtype=torch.float32)
    assert w0.shape == (D, D) and r2_0 > 0.05

    x = torch.randn(N, D)
    y = _smooth_teacher(x)
    p2 = ClosedFormPoly2SmoothCore(D, r_sub=D, k_out=D)
    st_p2 = p2.fit_closed_form(x[:1600], y[:1600], x[1600:], y[1600:], ridge_lin=1e-4, ridge_quad=1e-4)
    assert st_p2["r2_poly2_va"] > 0.98

    sw = UnifiedSmoothSwiGLUCore(D, h_dim=64, gate_mode="natural_inflect_tanh", bookmark_dim=D, bookmark_rank=16)
    bk = torch.randn(N, D)
    st_sw = fit_unified_smooth_swiglu(sw, x[:1600], y[:1600], x[1600:], y[1600:], bk_tr=bk[:1600], bk_va=bk[1600:], epochs=16, batch_size=256)
    assert st_sw["r2_tot_va"] > st_sw["r2_lin_va"] + 0.15
    print(f"[phase2_unified_smooth_core SMOKE PASS] 0tok_R2={r2_0:.3f} | poly2_va={st_p2['r2_poly2_va']:.4f} | swiglu_va={st_sw['r2_tot_va']:.4f}")


@torch.no_grad()
def _eval_batched(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    outs: List[torch.Tensor] = []
    for i0 in range(0, x.shape[0], chunk):
        outs.append(fn(x[i0 : i0 + chunk]))
    return torch.cat(outs, dim=0)


def run_phase2(args: argparse.Namespace) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.time()
    print(
        f"[phase2-core] dev={dev} dtype={dtype} bf16={use_bf16} | smooth_target={args.smooth_target} | "
        f"synth={args.synth_seqs}x{args.synth_len} | ZERO Half-A! ZERO Holdout!",
        flush=True,
    )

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
    mb = int(args.micro_batch)

    # Extract pure low-ID printable ASCII structural token pool directly from frozen tokenizer (ZERO prompts!)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    special_set = set(getattr(tokenizer, "all_special_ids", []) or [])
    allowed_structural_ids: List[int] = []
    for tid in range(min(8192, int(text_cfg.vocab_size))):
        if tid in special_set:
            continue
        try:
            s_tok = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        if 1 <= len(s_tok) <= 6 and all(32 <= ord(ch) <= 126 or ch in "\n\t" for ch in s_tok):
            allowed_structural_ids.append(tid)
    print(f"[phase2-core] Frozen tokenizer structural ASCII pool: {len(allowed_structural_ids)} low-ID tokens (0 prompts!)", flush=True)

    # Zero-prompt synthetic structural probe stream (ZERO real sentences, ZERO facts, ZERO prompts!)
    ids_syn, mask_syn = generate_zero_prompt_probe_ids(
        vocab_size=int(text_cfg.vocab_size),
        n_seqs=args.synth_seqs,
        seq_len=args.synth_len,
        bos_id=bos_id,
        allowed_ids=allowed_structural_ids,
        seed=2026,
    )
    Bs, Ts = ids_syn.shape
    # Sequence-level 85/15 train/val split inside zero-prompt synthetic stream (zero leakage)
    is_val_syn = (torch.arange(Bs) % 7 == 0)
    pos_syn = torch.arange(Ts).unsqueeze(0).expand(Bs, Ts)
    tr_mask_syn = (pos_syn >= 1) & (~is_val_syn).unsqueeze(1)
    va_mask_syn = (pos_syn >= 1) & is_val_syn.unsqueeze(1)
    n_tr_syn = int(tr_mask_syn.sum().item())
    n_va_syn = int(va_mask_syn.sum().item())
    print(
        f"[phase2-core] Firewall OK: Half-A=0 | ZeroPromptSynth train={n_tr_syn} val={n_va_syn} | "
        f"Half-B=({Bb},{Tb}) | Holdout=0",
        flush=True,
    )

    variant_names: List[str] = [
        "Base_56B_PLE_ON",
        f"Target_Smooth_{args.smooth_target}",
        "Core_0Tok_AnisoStein_1.98B",
        "Core_Synth_LinearTF_1.98B",
        "Core_Synth_LinearRoll_1.98B",
        "Core_Synth_Poly2_TF_2.45B",
        "Core_Synth_Poly2_Roll_2.45B",
        "Core_Synth_SmoothSwiGLU_Roll_2.8B",
        "Core_Synth_BookmarkGated_Roll_3.0B",
        "Core_Synth_WideSmoothSwiGLU_Roll_3.5B",
    ]
    # Exact estimated backbone parameter mass (1.81B Bookmarks+Shared + single smooth MoE replacement)
    base_non_moe_B = 1.81

    with torch.no_grad():
        emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
        w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
        step_e = max(1, w_emb.shape[0] // 4096)
        w_emb_sub = w_emb[::step_e][:4096].detach().clone()

        h_b0 = F.embedding(ids_b.to(dev), w_emb).repeat(1, 1, HC).cpu()
        h_s0 = F.embedding(ids_syn.to(dev), w_emb).repeat(1, 1, HC).cpu()
        del w_emb, emb_sd
        torch.cuda.empty_cache()

    streams_b: Dict[str, torch.Tensor] = {vn: h_b0.clone() for vn in variant_names}
    # Separate synthetic rollout states (CPU RAM) so each rolled-out Core calibrates on its OWN trajectory!
    roll_keys = ("teacher", "lin_roll", "poly2_roll", "swiglu_roll", "bk_roll", "wide_roll")
    streams_syn: Dict[str, torch.Tensor] = {rk: h_s0.clone() for rk in roll_keys}
    del h_b0, h_s0

    with torch.no_grad():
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

    per_layer_fit_log: List[Dict[str, Any]] = []
    param_counts_B: Dict[str, float] = {
        "Base_56B_PLE_ON": 34.01,
        f"Target_Smooth_{args.smooth_target}": 34.01,
        "Core_0Tok_AnisoStein_1.98B": round(base_non_moe_B + R * (D * D) / 1e9, 2),
        "Core_Synth_LinearTF_1.98B": round(base_non_moe_B + R * (D * D) / 1e9, 2),
        "Core_Synth_LinearRoll_1.98B": round(base_non_moe_B + R * (D * D) / 1e9, 2),
    }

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
        for p in layer.parameters():
            p.requires_grad_(False)
        del sd_local

        # Layer 1 PLE (`20.5B` N-gram table) — healthy baseline on Half-B (synthetic stream stays PLE-free/zero-trivia!)
        if layer.ple is not None:
            with torch.no_grad():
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
                    h_buf = streams_b[vn]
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

        # 1. Pure-Weight Frozen Anisotropic Ellipsoid + Verified Smooth Teacher Target `f_smooth`
        with torch.no_grad():
            hc_w = layer.mlp_hyper_connection.hc_norm.weight.float()
            gamma_l = hc_w.view(HC, D).pow(2).mean(dim=0).sqrt() if hc_w.numel() == HC * D else hc_w.reshape(-1)[:D]
            o_w_t = (layer.self_attn.o_proj.weight if is_full else layer.linear_attn.out_proj.weight).T
            sh_dn_t = layer.mlp.shared_expert.down_proj.weight.T
            geom_l = build_weight_ellipsoid_geometry(
                norm_scale=gamma_l,
                subspace_mats=[layer.mlp.gate.weight, o_w_t, sh_dn_t, w_emb_sub],
                top_r=256,
                iso_blend=0.05,
            )
            stencil_l = generate_antithetic_stencil(geom_l, n_pairs=args.n_hk_pairs, seed=2026 + L, device=dev)
            f_smooth = build_smooth_target_fn(layer.mlp, stencil_l, args.smooth_target)

            # 1a. 100% Zero-Token Anisotropic Weight-Ellipsoid Stein Linear Operator
            w_0tok, r2_0tok = fit_anisotropic_ellipsoid_stein_0tok(
                f_smooth, geom_l, n_samples=args.n_ellipsoid, chunk_size=2048, dtype=dtype, dev=dev, seed=2026 + L
            )

        # Helper to compute attention + pre-MLP inputs on a synthetic rollout stream
        @torch.no_grad()
        def _collect_syn_inputs(
            h_cpu: torch.Tensor,
            need_bk: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]]:
            """Returns `(x_tr, x_va, bk_tr, bk_va, cache_chunks)` for fitting + rolling out."""
            x_tr_l, x_va_l = [], []
            bk_tr_l, bk_va_l = [], []
            chunks_meta = []
            for i0 in range(0, Bs, mb):
                i1 = min(i0 + mb, Bs)
                hx = h_cpu[i0:i1].to(dev)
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

                tr_sub = tr_mask_syn[i0:i1].to(dev)
                va_sub = va_mask_syn[i0:i1].to(dev)
                if tr_sub.any():
                    x_tr_l.append(m_in[tr_sub].float())
                    if need_bk:
                        bk_tr_l.append(a_out[tr_sub].float())
                if va_sub.any():
                    x_va_l.append(m_in[va_sub].float())
                    if need_bk:
                        bk_va_l.append(a_out[va_sub].float())
                chunks_meta.append((
                    m_in.cpu(),
                    hyper_m.cpu(),
                    m_inj.cpu(),
                    sh_o.view(i1 - i0, Ts, D).cpu(),
                    a_out.cpu() if need_bk else None,
                ))
            x_tr = torch.cat(x_tr_l, dim=0)
            x_va = torch.cat(x_va_l, dim=0)
            bk_tr = torch.cat(bk_tr_l, dim=0) if need_bk else None
            bk_va = torch.cat(bk_va_l, dim=0) if need_bk else None
            return x_tr, x_va, bk_tr, bk_va, chunks_meta

        @torch.no_grad()
        def _advance_syn_stream(
            h_cpu: torch.Tensor,
            chunks_meta: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
            op_fn: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
        ) -> None:
            for ci, (m_in_c, hyper_m_c, m_inj_c, sh_o_c, a_out_c) in enumerate(chunks_meta):
                i0 = ci * mb
                i1 = i0 + m_in_c.shape[0]
                B_sub = i1 - i0
                m_flat = m_in_c.to(dev).view(-1, D)
                bk_flat = a_out_c.to(dev).view(-1, D) if a_out_c is not None else None
                rt_o = op_fn(m_flat, bk_flat).view(B_sub, Ts, D)
                m_out = rt_o + sh_o_c.to(dev)
                h_cpu[i0:i1] = (hyper_m_c.to(dev) + (m_out.unsqueeze(-2) * m_inj_c.to(dev).unsqueeze(-1)).flatten(-2)).cpu()

        # 2. Teacher Synthetic Stream -> Fit Teacher-Forced Linear & Poly2
        x_tr_t, x_va_t, _, _, meta_t = _collect_syn_inputs(streams_syn["teacher"], need_bk=False)
        with torch.no_grad():
            y_tr_t = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_tr_t, chunk=4096)
            y_va_t = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_va_t, chunk=4096)
            w_lin_tf, st_lin_tf = fit_closed_form_linear_gpu(x_tr_t, y_tr_t, x_va_t, y_va_t)
            poly2_tf = ClosedFormPoly2SmoothCore(D, r_sub=args.poly2_r, k_out=args.poly2_k).to(dev)
            st_p2_tf = poly2_tf.fit_closed_form(x_tr_t, y_tr_t, x_va_t, y_va_t)
            # Advance teacher synthetic stream via untouched raw MoE
            _advance_syn_stream(
                streams_syn["teacher"],
                meta_t,
                lambda xf, _: layer.mlp.experts(xf, layer.mlp.gate(xf)[2], layer.mlp.gate(xf)[1]),
            )
            del x_tr_t, x_va_t, y_tr_t, y_va_t, meta_t

        # 3. Linear Sequential Rollout Core (`1.98B`)
        x_tr_lr, x_va_lr, _, _, meta_lr = _collect_syn_inputs(streams_syn["lin_roll"], need_bk=False)
        with torch.no_grad():
            y_tr_lr = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_tr_lr, chunk=4096)
            y_va_lr = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_va_lr, chunk=4096)
            w_lin_roll, st_lin_roll = fit_closed_form_linear_gpu(x_tr_lr, y_tr_lr, x_va_lr, y_va_lr)
            _advance_syn_stream(streams_syn["lin_roll"], meta_lr, lambda xf, _: F.linear(xf, w_lin_roll.to(dtype)))
            del x_tr_lr, x_va_lr, y_tr_lr, y_va_lr, meta_lr

        # 4. Closed-Form Degree 1+2 Bilinear Sequential Rollout Core (`~2.45B`, ZERO SGD!)
        x_tr_p2, x_va_p2, _, _, meta_p2 = _collect_syn_inputs(streams_syn["poly2_roll"], need_bk=False)
        with torch.no_grad():
            y_tr_p2 = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_tr_p2, chunk=4096)
            y_va_p2 = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_va_p2, chunk=4096)
            poly2_roll = ClosedFormPoly2SmoothCore(D, r_sub=args.poly2_r, k_out=args.poly2_k).to(dev)
            st_p2_roll = poly2_roll.fit_closed_form(x_tr_p2, y_tr_p2, x_va_p2, y_va_p2)
            _advance_syn_stream(streams_syn["poly2_roll"], meta_p2, lambda xf, _: poly2_roll(xf))
            del x_tr_p2, x_va_p2, y_tr_p2, y_va_p2, meta_p2

        # 5. ONE Combined Smooth-SwiGLU Sequential Rollout Core (`H=2048`, `~2.8B`)
        x_tr_sw, x_va_sw, _, _, meta_sw = _collect_syn_inputs(streams_syn["swiglu_roll"], need_bk=False)
        with torch.no_grad():
            y_tr_sw = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_tr_sw, chunk=4096)
            y_va_sw = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_va_sw, chunk=4096)
        core_swiglu = UnifiedSmoothSwiGLUCore(D, h_dim=args.swiglu_h, gate_mode="natural_inflect_tanh").to(dev)
        st_sw = fit_unified_smooth_swiglu(
            core_swiglu, x_tr_sw, y_tr_sw, x_va_sw, y_va_sw,
            epochs=args.swiglu_epochs, batch_size=4096, lr=2e-3, seed=L,
        )
        with torch.no_grad():
            _advance_syn_stream(streams_syn["swiglu_roll"], meta_sw, lambda xf, _: core_swiglu(xf))
            del x_tr_sw, x_va_sw, y_tr_sw, y_va_sw, meta_sw

        # 6. ONE Combined Bookmark-Gated Smooth Core (`H=2048 + bk_rank=256`, `~3.0B`)
        x_tr_bk, x_va_bk, bk_tr, bk_va, meta_bk = _collect_syn_inputs(streams_syn["bk_roll"], need_bk=True)
        with torch.no_grad():
            y_tr_bk = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_tr_bk, chunk=4096)
            y_va_bk = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_va_bk, chunk=4096)
        core_bk = UnifiedSmoothSwiGLUCore(
            D, h_dim=args.swiglu_h, gate_mode="natural_inflect_tanh", bookmark_dim=D, bookmark_rank=256
        ).to(dev)
        st_bk = fit_unified_smooth_swiglu(
            core_bk, x_tr_bk, y_tr_bk, x_va_bk, y_va_bk,
            bk_tr=bk_tr, bk_va=bk_va, epochs=args.swiglu_epochs, batch_size=4096, lr=2e-3, seed=100 + L,
        )
        with torch.no_grad():
            _advance_syn_stream(streams_syn["bk_roll"], meta_bk, lambda xf, bkf: core_bk(xf, bkf))
            del x_tr_bk, x_va_bk, bk_tr, bk_va, y_tr_bk, y_va_bk, meta_bk

        # 7. ONE Combined Wide Smooth-SwiGLU Sequential Rollout Core (`H=4096`, `~3.5B`)
        x_tr_wd, x_va_wd, _, _, meta_wd = _collect_syn_inputs(streams_syn["wide_roll"], need_bk=False)
        with torch.no_grad():
            y_tr_wd = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_tr_wd, chunk=4096)
            y_va_wd = _eval_batched(lambda xb: f_smooth(xb.to(dtype)).float(), x_va_wd, chunk=4096)
        core_wide = UnifiedSmoothSwiGLUCore(D, h_dim=args.wide_h, gate_mode="natural_inflect_tanh").to(dev)
        st_wd = fit_unified_smooth_swiglu(
            core_wide, x_tr_wd, y_tr_wd, x_va_wd, y_va_wd,
            epochs=args.swiglu_epochs, batch_size=4096, lr=2e-3, seed=200 + L,
        )
        with torch.no_grad():
            _advance_syn_stream(streams_syn["wide_roll"], meta_wd, lambda xf, _: core_wide(xf))
            del x_tr_wd, x_va_wd, y_tr_wd, y_va_wd, meta_wd

        if L == 0:
            param_counts_B["Core_Synth_Poly2_TF_2.45B"] = round(base_non_moe_B + R * poly2_tf.param_count() / 1e9, 2)
            param_counts_B["Core_Synth_Poly2_Roll_2.45B"] = round(base_non_moe_B + R * poly2_roll.param_count() / 1e9, 2)
            param_counts_B["Core_Synth_SmoothSwiGLU_Roll_2.8B"] = round(base_non_moe_B + R * core_swiglu.param_count() / 1e9, 2)
            param_counts_B["Core_Synth_BookmarkGated_Roll_3.0B"] = round(base_non_moe_B + R * core_bk.param_count() / 1e9, 2)
            param_counts_B["Core_Synth_WideSmoothSwiGLU_Roll_3.5B"] = round(base_non_moe_B + R * core_wide.param_count() / 1e9, 2)

        per_layer_fit_log.append({
            "layer": L,
            "r2_0tok_ellipsoid": r2_0tok,
            "lin_tf_va": st_lin_tf["r2_va"],
            "lin_roll_va": st_lin_roll["r2_va"],
            "poly2_tf_va": st_p2_tf["r2_poly2_va"],
            "poly2_roll_va": st_p2_roll["r2_poly2_va"],
            "swiglu_roll_va": st_sw["r2_tot_va"],
            "swiglu_res_va": st_sw["r2_res_va"],
            "bk_roll_va": st_bk["r2_tot_va"],
            "wide_roll_va": st_wd["r2_tot_va"],
        })

        # 8. Advance ALL 10 Blind Half-B Streams Through Rung L (`no_grad`, active-token masked!)
        with torch.no_grad():
            for vn in variant_names:
                h_buf = streams_b[vn]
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

                    active = mask_sub.to(dev).bool().reshape(-1)
                    x_act = m_flat[active]

                    if vn == "Base_56B_PLE_ON":
                        _, rw, se = layer.mlp.gate(x_act)
                        rt_act = layer.mlp.experts(x_act, se, rw)
                    elif vn == f"Target_Smooth_{args.smooth_target}":
                        rt_act = f_smooth(x_act)
                    elif vn == "Core_0Tok_AnisoStein_1.98B":
                        rt_act = F.linear(x_act, w_0tok.to(dtype))
                    elif vn == "Core_Synth_LinearTF_1.98B":
                        rt_act = F.linear(x_act, w_lin_tf.to(dtype))
                    elif vn == "Core_Synth_LinearRoll_1.98B":
                        rt_act = F.linear(x_act, w_lin_roll.to(dtype))
                    elif vn == "Core_Synth_Poly2_TF_2.45B":
                        rt_act = poly2_tf(x_act)
                    elif vn == "Core_Synth_Poly2_Roll_2.45B":
                        rt_act = poly2_roll(x_act)
                    elif vn == "Core_Synth_SmoothSwiGLU_Roll_2.8B":
                        rt_act = core_swiglu(x_act)
                    elif vn == "Core_Synth_BookmarkGated_Roll_3.0B":
                        bk_act = a_out.view(-1, D)[active]
                        rt_act = core_bk(x_act, bk_act)
                    elif vn == "Core_Synth_WideSmoothSwiGLU_Roll_3.5B":
                        rt_act = core_wide(x_act)
                    else:
                        raise ValueError(f"Unknown variant: {vn}")

                    rt_o = torch.zeros_like(m_flat)
                    rt_o[active] = rt_act
                    m_out = (rt_o + sh_o).view(B_sub, Tb, D)
                    h_buf[i0:i1] = (hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)).cpu()

        del layer, geom_l, stencil_l, w_0tok, w_lin_tf, w_lin_roll, poly2_tf, poly2_roll, core_swiglu, core_bk, core_wide
        gc.collect()
        torch.cuda.empty_cache()

        if L % 4 == 0 or L in (0, 1, 38, 39):
            fl = per_layer_fit_log[-1]
            print(
                f"[phase2 L{L:02d}/{R-1}] dt={time.time()-tl:.1f}s | 0tok={fl['r2_0tok_ellipsoid']:.3f} | "
                f"lin(tf={fl['lin_tf_va']:.3f}, roll={fl['lin_roll_va']:.3f}) | "
                f"poly2(tf={fl['poly2_tf_va']:.3f}, roll={fl['poly2_roll_va']:.3f}) | "
                f"swiglu={fl['swiglu_roll_va']:.3f} | bk={fl['bk_roll_va']:.3f} | wide={fl['wide_roll_va']:.3f}",
                flush=True,
            )

    # Final Blind Half-B Scoring
    with torch.no_grad():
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
            h_last = streams_b[vn].to(dev).gather(1, idx_last)
            logits = F.linear(mixer(h_last).squeeze(1), lm_w).float()
            sc = _score_logits_half_b(logits, prompts_b, ans_b, rings, tokenizer)
            sc["non_markdown_diag"] = _score_non_markdown_extra(logits, prompts_b, ans_b, tokenizer)
            sc["clean_subfamilies"] = _score_clean_subfamilies(logits, prompts_b, ans_b)
            sc["est_backbone_mass_B"] = param_counts_B.get(vn)
            results[vn] = sc

    fit_summary = {
        k: round(float(np.mean([x[k] for x in per_layer_fit_log])), 4)
        for k in per_layer_fit_log[0].keys()
        if k != "layer"
    }
    out = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "smooth_target": args.smooth_target,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "zero_prompt_synth_train_tokens": n_tr_syn,
        "zero_prompt_synth_val_tokens": n_va_syn,
        "param_counts_B": param_counts_B,
        "mean_zero_prompt_fit_r2": fit_summary,
        "per_layer_fit_log": per_layer_fit_log,
        "variants": results,
    }
    out_path = Path(args.out_dir) / "stage7_phase2_unified_smooth_core_half_b.json"
    _atomic_json_save(out, out_path)
    print(f"\n=== PHASE 2 UNIFIED SMOOTH CORE COMPLETE ({out['elapsed_min']}m, 0 Half-A, 0 Holdout!) ===", flush=True)
    print("Mean Zero-Prompt Val R^2:", json.dumps(fit_summary, indent=2), flush=True)
    for vn in variant_names:
        vd = results[vn]
        s = vd["summary"]
        cs = vd["clean_subfamilies"]
        mb_str = f"{vd['est_backbone_mass_B']:>5.2f}B" if vd["est_backbone_mass_B"] is not None else "   -- "
        print(
            f"  {vn:38s} | {mb_str} | REAS5={100*s['reasoning_5ring']['acc']:5.1f}% | "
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
    ap.add_argument("--smooth_target", default="hk50")
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=64)
    ap.add_argument("--n_hk_pairs", type=int, default=4)
    ap.add_argument("--n_ellipsoid", type=int, default=16384)
    ap.add_argument("--synth_seqs", type=int, default=160)
    ap.add_argument("--synth_len", type=int, default=256)
    ap.add_argument("--poly2_r", type=int, default=128)
    ap.add_argument("--poly2_k", type=int, default=384)
    ap.add_argument("--swiglu_h", type=int, default=2048)
    ap.add_argument("--wide_h", type=int, default=4096)
    ap.add_argument("--swiglu_epochs", type=int, default=14)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_phase2(args)


if __name__ == "__main__":
    main()
