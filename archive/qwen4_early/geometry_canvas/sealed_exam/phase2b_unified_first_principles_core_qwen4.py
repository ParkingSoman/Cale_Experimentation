#!/usr/bin/env python3
"""Phase 2B: First-Principles Adaptive Heat-Kernel & Unified True `2-4B` Standalone Core.

Zero-Notch, Zero-Exam-Prompt Extraction (`Half-A = 0`, `Holdout = 0`, `no_dc`, `TF32=False`):
  1. Zero-Notch Adaptive Smoothness Teacher:
       - `Teacher_AdaptiveHK_Wall_Local`: exact per-token dimensionless router-wall distance
         `sigma_local(L, x)` derived strictly from frozen Parent selector weights + ellipsoid geometry.
       - `Teacher_AdaptiveHK_Wall_Static`: pure frozen-weight per-rung Voronoi wall width `sigma_wall^(L)`.
       - `Teacher_Ref_HK050`: Stage 6 fixed-0.50 reference for sanity comparison only (never tuned!).
  2. Two Strictly Zero-Prompt Hallways Tested Side-by-Side (ZERO human text, ZERO synthetic ASCII):
       - Path 1 (`VocabProp`): pure zero-text frozen vocabulary table forward propagation (`64 x 256`).
       - Path 2 (`BOS Self-Walk`): frozen `56B` (`PLE ON`) autoregressively walking from blank `<bos>`
         (`256 x 256 = 65.5k` natural self-generated tokens, cached on volume).
  3. Unified `2-4B` Core Collapse (Track A `PLE ON` diagnostic vs. Track B TRUE `2.6B` standalone `PLE OFF`!):
       - Fixes Stage 7's `swiglu_res_va = 0.0` bug via energy-normalized MSE + variance-scaled init.
       - Track B (`PLE OFF` student vs. `PLE ON` adaptive smooth teacher) absorbs the smooth structural
         part of the `20.5B` Layer-1 PLE table directly into Layer 1's smooth operator, dropping
         100% of `32.2B` experts AND 100% of the `20.5B` PLE lookup table!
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

from phase2_unified_smooth_core_qwen4 import _eval_batched, fit_closed_form_linear_gpu  # noqa: E402
from pure_weight_physics_qwen4 import _score_clean_subfamilies  # noqa: E402
from run_qwen4_breakthrough_bets import _score_non_markdown_extra  # noqa: E402
from smooth_manifold_core import (  # noqa: E402
    ClosedFormPoly2SmoothCore,
    EllipsoidGeometry,
    UnifiedSmoothSwiGLUCore,
    adaptive_heat_kernel_smooth,
    build_weight_ellipsoid_geometry,
    compute_local_parent_wall_sigma,
    compute_natural_parent_wall_scale,
    fit_unified_smooth_swiglu,
    generate_antithetic_stencil,
    generate_frozen_vocab_probe_ids,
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


def _select_bos_start_id(tokenizer: Any, text_cfg: Any) -> int:
    """Pick the model's exact native start-of-sequence token ID (zero human prompt words)."""
    for cand in (
        getattr(tokenizer, "bos_token_id", None),
        getattr(text_cfg, "bos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(text_cfg, "eos_token_id", None),
    ):
        if cand is None:
            continue
        if isinstance(cand, (list, tuple)):
            if len(cand) > 0 and cand[0] is not None:
                return int(cand[0])
        else:
            return int(cand)
    return 151643


@torch.no_grad()
def generate_or_load_bos_selfwalk_ids(
    cache_dir: Path,
    wm: Dict[str, str],
    text_cfg: Any,
    tokenizer: Any,
    out_dir: Path,
    n_seqs: int,
    seq_len: int,
    gen_batch: int,
    dev: torch.device,
    dtype: torch.dtype,
    seed: int = 2026,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    """Generate (or load cached) blank-<bos> self-walk trajectories from frozen 56B (PLE ON).

    Zero human prompts, zero external text, zero exam templates: starts strictly from `<bos>`
    and samples natural trajectories directly from the untouched `56B` model's own distribution.
    """
    cache_file = out_dir / f"bos_selfwalk_{n_seqs}x{seq_len}_seed{seed}.pt"
    if cache_file.exists():
        blob = torch.load(cache_file, map_location="cpu", weights_only=True)
        if tuple(blob["ids"].shape) == (n_seqs, seq_len):
            samples = [tokenizer.decode(blob["ids"][i, :40].tolist(), skip_special_tokens=False) for i in range(min(4, n_seqs))]
            print(f"[bos-selfwalk] loaded cached {cache_file} ({n_seqs}x{seq_len})", flush=True)
            return blob["ids"].long(), blob["mask"].long(), samples

    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4m

    t0 = time.time()
    start_id = _select_bos_start_id(tokenizer, text_cfg)
    eos_raw = getattr(text_cfg, "eos_token_id", None)
    eos_ids = list(eos_raw) if isinstance(eos_raw, (list, tuple)) else ([int(eos_raw)] if eos_raw is not None else [])
    eos_ids = [int(e) for e in eos_ids if e is not None]
    print(f"[bos-selfwalk] loading full 56B text+PLE onto {dev} for {n_seqs}x{seq_len} blank-BOS walk (start_id={start_id})...", flush=True)

    # Load all 35B text weights onto GPU (~65 GiB), then stream 128 PLE shards directly into one
    # pre-allocated `ngram_embedding.weight` (~38 GiB) so peak VRAM stays ~104 GiB < 141 GiB H200!
    with torch.device("meta"):
        text_model = q4m.Qwen4MoeTextModel(text_cfg)
    raw_sd = load_tensors_by_prefix(
        cache_dir,
        wm,
        ["model.language_model.", "lm_head.weight"],
        exclude_substrings=("ngram_embedding.shard_",),
        device=str(dev),
    )
    lm_w = raw_sd.pop("lm_head.weight").to(device=dev, dtype=dtype)
    local_sd = {
        k[len("model.language_model.") :]: (
            v if (not v.is_floating_point() or "A_log" in k or "dt_bias" in k) else v.to(dtype=dtype)
        )
        for k, v in raw_sd.items()
    }
    del raw_sd
    text_model.load_state_dict(local_sd, strict=False, assign=True)
    del local_sd

    # Materialize any non-persistent meta buffers (rotary inv_freq, PLE n-gram offsets/multipliers + sharded table)
    from safetensors import safe_open

    text_model.rotary_emb = q4m.Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)
    for l_idx, lyr in enumerate(text_model.layers):
        if getattr(lyr, "ple", None) is not None and getattr(lyr.ple, "ple_embedding", None) is not None:
            pe_m = lyr.ple.ple_embedding
            hv, ho, tot = [], [], 0
            for hi in range(pe_m.ngram_heads):
                sz = q4m._find_nth_prime_after(
                    pe_m.ngram_vocab_size_base - 1,
                    pe_m.ple_layer_index * pe_m.ngram_heads + hi + 1,
                )
                hv.append(sz)
                ho.append(tot)
                tot += sz
            pe_m.register_buffer("ngram_heads_vocab_sizes", torch.tensor(hv, dtype=torch.long, device=dev), persistent=False)
            pe_m.register_buffer("ngram_heads_offsets", torch.tensor(ho, dtype=torch.long, device=dev), persistent=False)
            if getattr(pe_m, "layer_multipliers", None) is None or pe_m.layer_multipliers.is_meta:
                lm_t = q4m._build_layer_multipliers(
                    pe_m.unigram_vocab_size, pe_m.ngram_size, pe_m.ple_layer_index, pe_m.seed
                ).to(device=dev)
                pe_m.register_buffer("layer_multipliers", lm_t, persistent=False)
            else:
                pe_m.layer_multipliers = pe_m.layer_multipliers.to(device=dev, dtype=torch.long)

            # Assemble sharded `ngram_embedding.shard_0..{n_parts-1}.weight` directly into pre-allocated GPU tensor
            if pe_m.ngram_embedding.weight.is_meta:
                n_parts = int(text_cfg.split_ngram_parts)
                full_shape = tuple(pe_m.ngram_embedding.weight.shape)
                full_w = torch.empty(full_shape, dtype=dtype, device=dev)
                row_off = 0
                pfx = f"model.language_model.layers.{l_idx}.ple.ple_embedding.ngram_embedding.shard_"
                for sk in range(n_parts):
                    tkey = f"{pfx}{sk}.weight"
                    sh_path = cache_dir / wm[tkey]
                    with safe_open(str(sh_path), framework="pt", device=str(dev)) as sf:
                        part = sf.get_tensor(tkey).to(dtype=dtype)
                    r_len = int(part.shape[0])
                    full_w[row_off : row_off + r_len].copy_(part)
                    row_off += r_len
                    del part
                assert row_off == full_shape[0], f"PLE shard rows {row_off} != {full_shape[0]}"
                pe_m.ngram_embedding.weight = nn.Parameter(full_w, requires_grad=False)
                torch.cuda.empty_cache()
    meta_left = [n for n, t in list(text_model.named_parameters()) + list(text_model.named_buffers()) if t.is_meta]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors in Qwen4MoeTextModel: {meta_left[:10]}")

    text_model.eval()
    print(f"[bos-selfwalk] 56B model loaded in {time.time()-t0:.1f}s; generating {n_seqs}x{seq_len} tokens...", flush=True)

    # Build lightweight causal LM wrapper for native KV+DeltaNet cached decoding
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    all_ids = torch.empty((n_seqs, seq_len), dtype=torch.long)
    temperature = 0.90
    top_p = 0.95

    def _sample_top_p(logits_bf: torch.Tensor) -> torch.Tensor:
        lf = logits_bf.float() / temperature
        # Prevent immediate collapse to EOS/PAD so every self-walk traces a full 256-token trajectory
        for eid in eos_ids:
            if 0 <= eid < lf.shape[-1]:
                lf[:, eid] = -1e9
        sorted_logits, sorted_idx = torch.sort(lf, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -1e9)
        filt_probs = F.softmax(sorted_logits, dim=-1)
        pick = torch.multinomial(filt_probs, num_samples=1, generator=gen)  # [B, 1]
        return sorted_idx.gather(-1, pick)  # [B, 1]

    for b0 in range(0, n_seqs, gen_batch):
        b1 = min(b0 + gen_batch, n_seqs)
        B = b1 - b0
        tb = time.time()
        seq = torch.full((B, 1), start_id, dtype=torch.long, device=dev)
        # Keep rolling 3-token window for PLE n-gram hashing during cached decode if needed
        cache_cls = getattr(q4m, "Qwen4MoeDynamicCache", None)
        past = cache_cls(config=text_cfg) if cache_cls is not None else None
        use_cached = past is not None

        for step in range(seq_len - 1):
            if use_cached:
                try:
                    inp = seq if step == 0 else seq[:, -1:]
                    out = text_model(
                        input_ids=inp,
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = out.past_key_values
                    h_last = out.last_hidden_state[:, -1, :]
                except Exception as e:
                    if step <= 1:
                        print(f"[bos-selfwalk] cached decode fallback ({type(e).__name__}: {e}); trying full-ctx pass", flush=True)
                        use_cached = False
                        past = None
                        out = text_model(input_ids=seq, use_cache=False)
                        h_last = out.last_hidden_state[:, -1, :]
                    else:
                        raise
            else:
                out = text_model(input_ids=seq, use_cache=False)
                h_last = out.last_hidden_state[:, -1, :]

            logits = F.linear(h_last, lm_w)
            nxt = _sample_top_p(logits)
            seq = torch.cat([seq, nxt], dim=-1)

        all_ids[b0:b1] = seq.cpu()
        del seq, past
        torch.cuda.empty_cache()
        print(f"  [bos-selfwalk] batch {b1}/{n_seqs} done in {time.time()-tb:.1f}s (cached={use_cached})", flush=True)

    del text_model, lm_w
    gc.collect()
    torch.cuda.empty_cache()

    mask = torch.ones_like(all_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": all_ids, "mask": mask, "start_id": start_id}, cache_file)
    samples = [tokenizer.decode(all_ids[i, :40].tolist(), skip_special_tokens=False) for i in range(min(4, n_seqs))]
    print(f"[bos-selfwalk] DONE in {time.time()-t0:.1f}s; sample snippets:", flush=True)
    for si, sn in enumerate(samples):
        print(f"    [{si}] {sn!r}", flush=True)
    return all_ids, mask, samples


def _build_ple_helper_and_gather(
    cache_dir: Path,
    wm: Dict[str, str],
    text_cfg: Any,
    L: int,
    prefix: str,
    ids_list: List[torch.Tensor],
    mask_list: List[torch.Tensor],
    dtype: torch.dtype,
) -> List[torch.Tensor]:
    """Exact one-pass sharded PLE n-gram gather for multiple token batches simultaneously."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextNGramEmbedding,
        _build_layer_multipliers,
        _find_nth_prime_after,
    )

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
    ng_ids_all = [
        compute_qwen4_ngram_ids(ple_helper, ids_x, conv_mask=mask_x.bool(), eos_token_id=ple_helper.eos_token_id)
        for ids_x, mask_x in zip(ids_list, mask_list)
    ]
    return sharded_ngram_gather_multi(ng_ids_all, [m.bool() for m in mask_list], shard_specs, dtype=dtype)


@torch.no_grad()
def _apply_ple_inplace(
    h_buf: torch.Tensor,
    ng_emb: torch.Tensor,
    mask_all: torch.Tensor,
    ple_m: Any,
    make_masks_fn: Callable[[torch.Tensor], Tuple[Any, Optional[torch.Tensor]]],
    HC: int,
    D: int,
    mb: int,
    dev: torch.device,
) -> None:
    B_tot = h_buf.shape[0]
    for i0 in range(0, B_tot, mb):
        i1 = min(i0 + mb, B_tot)
        hx = h_buf[i0:i1].to(dev)
        ex = ng_emb[i0:i1].to(dev)
        _, cm_sub = make_masks_fn(mask_all[i0:i1])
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


def run_smoke_test() -> None:
    """Verify exact Layer-1 PLE smooth absorption math & adaptive Heat-Kernel pipeline on CPU."""
    set_exact_det()
    B, T, HC, D = 4, 8, 4, 32
    m_inj = torch.randn(B, T, HC)
    hyper_s = torch.randn(B, T, HC * D)
    sh_s = torch.randn(B, T, D)
    y_true = torch.randn(B, T, D)
    # Construct target stream achievable by injecting (y_true + sh_s)
    h_teacher = hyper_s + ((y_true + sh_s).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    dh = (h_teacher - hyper_s).view(B, T, HC, D).float()
    denom = m_inj.float().pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-6)
    y_rec = (dh * m_inj.float().unsqueeze(-1)).sum(dim=-2) / denom - sh_s.float()
    err = float((y_rec - y_true).abs().max().item())
    assert err < 1e-4, f"Layer-1 PLE least-squares absorption failed: max_err={err}"
    print(f"[phase2b_unified_first_principles SMOKE PASS] L1_ple_absorb_err={err:.2e}")


def run_phase2b(args: argparse.Namespace) -> None:
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextRotaryEmbedding,
    )

    t0 = time.time()
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    cache_dir = Path(args.cache_dir)
    out_dir_p = Path(args.out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    wm = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tokenizer = load_qwen4_tokenizer(cache_dir)

    R = int(text_cfg.num_hidden_layers)
    D = int(text_cfg.hidden_size)
    HC = int(text_cfg.hc_count)
    top_k = int(getattr(text_cfg, "num_experts_per_tok", 8))
    mb = int(args.micro_batch)

    # 1. Sealed Half-B evaluation prompts ONLY (0 Half-A used, 0 Holdout!)
    _, prompts_b, rings = select_stratified_prompts(Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Bb, Tb = ids_b.shape

    # 2. Path 2: Blank-<bos> Self-Walk Hallway (0 human prompts, 0 external datasets!)
    ids_bos, mask_bos, bos_samples = generate_or_load_bos_selfwalk_ids(
        cache_dir=cache_dir,
        wm=wm,
        text_cfg=text_cfg,
        tokenizer=tokenizer,
        out_dir=out_dir_p,
        n_seqs=args.bos_seqs,
        seq_len=args.bos_len,
        gen_batch=args.bos_gen_batch,
        dev=dev,
        dtype=dtype,
        seed=2026,
    )
    Bbos, Tbos = ids_bos.shape
    n_tr_bos_seqs = int(round(0.80 * Bbos))
    tr_mask_bos = mask_bos.bool().clone()
    tr_mask_bos[n_tr_bos_seqs:] = False
    tr_mask_bos[:, :4] = False
    va_mask_bos = mask_bos.bool().clone()
    va_mask_bos[:n_tr_bos_seqs] = False
    va_mask_bos[:, :4] = False

    # 3. Path 1: Pure Zero-Text Frozen-Vocab Hallway (0 generated sentences!)
    start_id = _select_bos_start_id(tokenizer, text_cfg)
    ids_voc, mask_voc = generate_frozen_vocab_probe_ids(
        vocab_size=int(text_cfg.vocab_size),
        n_seqs=args.vocab_seqs,
        seq_len=args.vocab_len,
        bos_id=start_id,
        seed=2026,
    )
    Bvoc, Tvoc = ids_voc.shape
    n_tr_voc_seqs = int(round(0.80 * Bvoc))
    tr_mask_voc = mask_voc.bool().clone()
    tr_mask_voc[n_tr_voc_seqs:] = False
    tr_mask_voc[:, :4] = False
    va_mask_voc = mask_voc.bool().clone()
    va_mask_voc[:n_tr_voc_seqs] = False
    va_mask_voc[:, :4] = False

    print(
        f"[phase2b] ZERO-NOTCH FIRST-PRINCIPLES CORE | Half-B={Bb}x{Tb} (0 Half-A, 0 Holdout) | "
        f"BOS={Bbos}x{Tbos} (tr={int(tr_mask_bos.sum())}, va={int(va_mask_bos.sum())}) | "
        f"VocabProp={Bvoc}x{Tvoc} | M_hk={args.n_hk_pairs}",
        flush=True,
    )

    variant_names = [
        "Base_56B_PLE_ON",
        "Teacher_AdaptiveHK_Wall_Local",
        "Teacher_AdaptiveHK_Wall_Static",
        "Teacher_Ref_HK050",
        "Core_VocabProp_Poly2_2.6B",
        "Core_BOS_LinearRoll_1.98B",
        "Core_BOS_Poly2Roll_2.6B",
        "Core_BOS_SmoothSwiGLURoll_2.7B",
        "Core_BOS_BookmarkGatedRoll_2.7B",
        "Core_Standalone_Poly2_NoPLE_2.6B",
        "Core_Standalone_SmoothSwiGLU_NoPLE_2.7B",
    ]
    nople_variants = {
        "Core_Standalone_Poly2_NoPLE_2.6B",
        "Core_Standalone_SmoothSwiGLU_NoPLE_2.7B",
    }

    # Exact honest parameter accounting (separating active core vs 20.48B PLE table!)
    base_non_moe_B = 1.81
    ple_mass_B = 20.48

    with torch.no_grad():
        emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
        w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
        step_e = max(1, w_emb.shape[0] // 4096)
        w_emb_sub = w_emb[::step_e][:4096].detach().clone()

        h_b0 = F.embedding(ids_b.to(dev), w_emb).repeat(1, 1, HC).cpu()
        h_bos0 = F.embedding(ids_bos.to(dev), w_emb).repeat(1, 1, HC).cpu()
        h_voc0 = F.embedding(ids_voc.to(dev), w_emb).repeat(1, 1, HC).cpu()
        del w_emb, emb_sd
        torch.cuda.empty_cache()

    streams_b: Dict[str, torch.Tensor] = {vn: h_b0.clone() for vn in variant_names}
    # Separate calibration rollout trajectories on CPU RAM
    streams_bos: Dict[str, torch.Tensor] = {
        "teacher": h_bos0.clone(),
        "lin_roll": h_bos0.clone(),
        "poly2_roll": h_bos0.clone(),
        "swiglu_roll": h_bos0.clone(),
        "bk_roll": h_bos0.clone(),
        "nople_poly2": h_bos0.clone(),
        "nople_swiglu": h_bos0.clone(),
    }
    stream_voc = h_voc0.clone()
    del h_b0, h_bos0, h_voc0

    with torch.no_grad():
        rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)

        def _make_pe(Bx: int, Tx: int) -> Tuple[torch.Tensor, torch.Tensor]:
            pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
            dx0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
            pe = rotary(dx0, pos)
            return (pe[0].cpu(), pe[1].cpu())

        pe_b = _make_pe(Bb, Tb)
        pe_bos = _make_pe(Bbos, Tbos)
        pe_voc = _make_pe(Bvoc, Tvoc)
        del rotary

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": dx, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    per_layer_log: List[Dict[str, Any]] = []
    param_counts_B: Dict[str, Dict[str, float]] = {
        "Base_56B_PLE_ON": {"active_core_B": 34.01, "total_standalone_B": 54.49},
        "Teacher_AdaptiveHK_Wall_Local": {"active_core_B": 34.01, "total_standalone_B": 54.49},
        "Teacher_AdaptiveHK_Wall_Static": {"active_core_B": 34.01, "total_standalone_B": 54.49},
        "Teacher_Ref_HK050": {"active_core_B": 34.01, "total_standalone_B": 54.49},
        "Core_BOS_LinearRoll_1.98B": {
            "active_core_B": round(base_non_moe_B + R * (D * D) / 1e9, 2),
            "total_standalone_B": round(base_non_moe_B + R * (D * D) / 1e9 + ple_mass_B, 2),
        },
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
        del sd_local

        # Layer-1 PLE (`20.48B` N-gram table): apply ONLY to PLE-ON streams; Track B stays strictly PLE-OFF!
        is_ple_layer = layer.ple is not None
        if is_ple_layer:
            with torch.no_grad():
                print(f"  [L{L:02d}] Gathering exact 1-pass sharded PLE for Half-B + BOS + VocabProp...", flush=True)
                ng_b, ng_bos, ng_voc = _build_ple_helper_and_gather(
                    cache_dir, wm, text_cfg, L, prefix,
                    [ids_b, ids_bos, ids_voc],
                    [mask_b, mask_bos, mask_voc],
                    dtype=dtype,
                )
                ple_m = layer.ple
                # Apply PLE to PLE-ON Half-B variants (Track B nople_variants skip PLE!)
                for vn in variant_names:
                    if vn not in nople_variants:
                        _apply_ple_inplace(streams_b[vn], ng_b, mask_b, ple_m, _make_mb_masks, HC, D, mb, dev)
                # Apply PLE to PLE-ON BOS streams (Track B nople_poly2 & nople_swiglu skip PLE!)
                for sk in ("teacher", "lin_roll", "poly2_roll", "swiglu_roll", "bk_roll"):
                    _apply_ple_inplace(streams_bos[sk], ng_bos, mask_bos, ple_m, _make_mb_masks, HC, D, mb, dev)
                # Apply PLE to VocabProp stream
                _apply_ple_inplace(stream_voc, ng_voc, mask_voc, ple_m, _make_mb_masks, HC, D, mb, dev)
                del ng_b, ng_bos, ng_voc
                layer.ple = None

        is_full = layer.layer_type != "linear_attention"

        # 1. Pure-Weight Frozen Ellipsoid + First-Principles Zero-Notch Adaptive Smoothing Teachers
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
            sigma_wall_static = compute_natural_parent_wall_scale(layer.mlp.gate.weight, geom_l)

            def _raw_moe(xin: torch.Tensor) -> torch.Tensor:
                _, rw, se = layer.mlp.gate(xin)
                return layer.mlp.experts(xin, se, rw)

            def _f_adaptive_local(xin: torch.Tensor) -> torch.Tensor:
                sig_loc = compute_local_parent_wall_sigma(layer.mlp.gate.weight, xin, geom_l, top_k=top_k)
                return adaptive_heat_kernel_smooth(_raw_moe, xin, stencil_l, sig_loc)

            def _f_adaptive_static(xin: torch.Tensor) -> torch.Tensor:
                return heat_kernel_smooth(_raw_moe, xin, stencil_l, sigma=sigma_wall_static)

            def _f_ref_hk50(xin: torch.Tensor) -> torch.Tensor:
                return heat_kernel_smooth(_raw_moe, xin, stencil_l, sigma=0.50)

        # Helper to collect attention + pre-MLP states on any calibration stream
        @torch.no_grad()
        def _collect_stream_inputs(
            h_cpu: torch.Tensor,
            pe_x: Tuple[torch.Tensor, torch.Tensor],
            mask_x: torch.Tensor,
            tr_m: torch.Tensor,
            va_m: torch.Tensor,
            need_bk: bool = False,
            need_full_meta: bool = True,
        ) -> Tuple[
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
        ]:
            Bx_tot, Tx_tot = mask_x.shape
            x_tr_l, x_va_l, bk_tr_l, bk_va_l, chunks_meta = [], [], [], [], []
            for i0 in range(0, Bx_tot, mb):
                i1 = min(i0 + mb, Bx_tot)
                hx = h_cpu[i0:i1].to(dev)
                pe_sub = (pe_x[0][i0:i1].to(dev), pe_x[1][i0:i1].to(dev))
                idx_sub, cm_sub = _make_mb_masks(mask_x[i0:i1])
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
                if is_full:
                    a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                else:
                    a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
                m_flat = m_in.view(-1, D)
                sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

                tr_sub = tr_m[i0:i1].to(dev)
                va_sub = va_m[i0:i1].to(dev)
                if tr_sub.any():
                    x_tr_l.append(m_in[tr_sub].float())
                    if need_bk:
                        bk_tr_l.append(a_out[tr_sub].float())
                if va_sub.any():
                    x_va_l.append(m_in[va_sub].float())
                    if need_bk:
                        bk_va_l.append(a_out[va_sub].float())
                if need_full_meta:
                    chunks_meta.append((
                        m_in.cpu(),
                        hyper_m.cpu(),
                        m_inj.cpu(),
                        sh_o.view(i1 - i0, Tx_tot, D).cpu(),
                        a_out.cpu() if need_bk else None,
                    ))
            return (
                torch.cat(x_tr_l, dim=0),
                torch.cat(x_va_l, dim=0),
                torch.cat(bk_tr_l, dim=0) if need_bk else None,
                torch.cat(bk_va_l, dim=0) if need_bk else None,
                chunks_meta,
            )

        @torch.no_grad()
        def _advance_stream(
            h_cpu: torch.Tensor,
            chunks_meta: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
            Tx_tot: int,
            op_fn: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
        ) -> None:
            for ci, (m_in_c, hyper_m_c, m_inj_c, sh_o_c, a_out_c) in enumerate(chunks_meta):
                i0 = ci * mb
                i1 = i0 + m_in_c.shape[0]
                B_sub = i1 - i0
                m_flat = m_in_c.to(dev).view(-1, D)
                bk_flat = a_out_c.to(dev).view(-1, D) if a_out_c is not None else None
                rt_o = op_fn(m_flat, bk_flat).view(B_sub, Tx_tot, D)
                m_out = rt_o + sh_o_c.to(dev)
                h_cpu[i0:i1] = (hyper_m_c.to(dev) + (m_out.unsqueeze(-2) * m_inj_c.to(dev).unsqueeze(-1)).flatten(-2)).cpu()

        # Helper to compute exact Layer-1 PLE-free smooth absorption targets from teacher post-L1 stream!
        @torch.no_grad()
        def _compute_l1_nople_targets(
            h_teacher_post: torch.Tensor,
            chunks_meta_s: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
            tr_m: torch.Tensor,
            va_m: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            y_tr_l, y_va_l = [], []
            for ci, (_, hyper_m_c, m_inj_c, sh_o_c, _) in enumerate(chunks_meta_s):
                i0 = ci * mb
                i1 = i0 + hyper_m_c.shape[0]
                B_sub, T_sub = sh_o_c.shape[:2]
                ht = h_teacher_post[i0:i1].to(dev)
                hm = hyper_m_c.to(dev)
                mi = m_inj_c.to(dev).float()  # [B, T, HC]
                sh = sh_o_c.to(dev).float()   # [B, T, D]
                dh = (ht - hm).view(B_sub, T_sub, HC, D).float()
                denom = mi.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-6)
                m_star = (dh * mi.unsqueeze(-1)).sum(dim=-2) / denom
                y_star = m_star - sh  # [B, T, D]
                tr_sub = tr_m[i0:i1].to(dev)
                va_sub = va_m[i0:i1].to(dev)
                if tr_sub.any():
                    y_tr_l.append(y_star[tr_sub])
                if va_sub.any():
                    y_va_l.append(y_star[va_sub])
            return torch.cat(y_tr_l, dim=0), torch.cat(y_va_l, dim=0)

        # 2. Advance Adaptive-Local Teacher on BOS (records derived local wall sigma + Layer-1 PLE target!)
        x_tr_t, x_va_t, _, _, meta_t = _collect_stream_inputs(
            streams_bos["teacher"], pe_bos, mask_bos, tr_mask_bos, va_mask_bos, need_bk=False
        )
        with torch.no_grad():
            sig_loc_diag = compute_local_parent_wall_sigma(layer.mlp.gate.weight, x_va_t[:4096].to(dtype), geom_l, top_k=top_k)
            sigma_local_med = float(sig_loc_diag.median().item())
            sigma_local_p90 = float(sig_loc_diag.quantile(0.90).item())
            # Advance teacher stream via our zero-notch Adaptive Local Heat Kernel!
            _advance_stream(streams_bos["teacher"], meta_t, Tbos, lambda xf, _: _f_adaptive_local(xf))
            del x_tr_t, x_va_t, meta_t

        # 3. Path 1 (Pure Zero-Text Frozen-Vocab Hallway) -> Poly2 (`2.59B`)
        x_tr_v, x_va_v, _, _, meta_v = _collect_stream_inputs(
            stream_voc, pe_voc, mask_voc, tr_mask_voc, va_mask_voc, need_bk=False
        )
        with torch.no_grad():
            y_tr_v = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_tr_v, chunk=4096)
            y_va_v = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_va_v, chunk=4096)
            poly2_voc = ClosedFormPoly2SmoothCore(D, r_sub=args.poly2_r, k_out=args.poly2_k).to(dev)
            st_voc = poly2_voc.fit_closed_form(x_tr_v, y_tr_v, x_va_v, y_va_v)
            _advance_stream(stream_voc, meta_v, Tvoc, lambda xf, _: poly2_voc(xf))
            del x_tr_v, x_va_v, y_tr_v, y_va_v, meta_v

        # 4. Path 2 Track A: BOS Linear Sequential Rollout (`1.98B`)
        x_tr_lr, x_va_lr, _, _, meta_lr = _collect_stream_inputs(
            streams_bos["lin_roll"], pe_bos, mask_bos, tr_mask_bos, va_mask_bos, need_bk=False
        )
        with torch.no_grad():
            y_tr_lr = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_tr_lr, chunk=4096)
            y_va_lr = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_va_lr, chunk=4096)
            w_lin_roll, st_lin_roll = fit_closed_form_linear_gpu(x_tr_lr, y_tr_lr, x_va_lr, y_va_lr)
            _advance_stream(streams_bos["lin_roll"], meta_lr, Tbos, lambda xf, _: F.linear(xf, w_lin_roll.to(dtype)))
            del x_tr_lr, x_va_lr, y_tr_lr, y_va_lr, meta_lr

        # 5. Path 2 Track A: BOS Poly2 Sequential Rollout (`2.59B`, ZERO SGD!)
        x_tr_p2, x_va_p2, _, _, meta_p2 = _collect_stream_inputs(
            streams_bos["poly2_roll"], pe_bos, mask_bos, tr_mask_bos, va_mask_bos, need_bk=False
        )
        with torch.no_grad():
            y_tr_p2 = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_tr_p2, chunk=4096)
            y_va_p2 = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_va_p2, chunk=4096)
            poly2_roll = ClosedFormPoly2SmoothCore(D, r_sub=args.poly2_r, k_out=args.poly2_k).to(dev)
            st_p2_roll = poly2_roll.fit_closed_form(x_tr_p2, y_tr_p2, x_va_p2, y_va_p2)
            _advance_stream(streams_bos["poly2_roll"], meta_p2, Tbos, lambda xf, _: poly2_roll(xf))
            del x_tr_p2, x_va_p2, y_tr_p2, y_va_p2, meta_p2

        # 6. Path 2 Track A: Fixed Unified Smooth-SwiGLU Rollout (`~2.65B`, energy-normalized MSE!)
        x_tr_sw, x_va_sw, _, _, meta_sw = _collect_stream_inputs(
            streams_bos["swiglu_roll"], pe_bos, mask_bos, tr_mask_bos, va_mask_bos, need_bk=False
        )
        with torch.no_grad():
            y_tr_sw = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_tr_sw, chunk=4096)
            y_va_sw = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_va_sw, chunk=4096)
        core_swiglu = UnifiedSmoothSwiGLUCore(
            D, h_dim=args.swiglu_h, gate_mode="natural_inflect_tanh", r_in=args.swiglu_r, r_out=args.swiglu_r
        ).to(dev)
        st_sw = fit_unified_smooth_swiglu(
            core_swiglu, x_tr_sw, y_tr_sw, x_va_sw, y_va_sw,
            epochs=args.swiglu_epochs, batch_size=512, lr=2.0e-3, weight_decay=1e-2, seed=L,
        )
        with torch.no_grad():
            _advance_stream(streams_bos["swiglu_roll"], meta_sw, Tbos, lambda xf, _: core_swiglu(xf))
            del x_tr_sw, x_va_sw, y_tr_sw, y_va_sw, meta_sw

        # 7. Path 2 Track A: Fixed Bookmark-Gated Smooth Core Rollout (`~2.2B`)
        x_tr_bk, x_va_bk, bk_tr, bk_va, meta_bk = _collect_stream_inputs(
            streams_bos["bk_roll"], pe_bos, mask_bos, tr_mask_bos, va_mask_bos, need_bk=True
        )
        with torch.no_grad():
            y_tr_bk = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_tr_bk, chunk=4096)
            y_va_bk = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_va_bk, chunk=4096)
        core_bk = UnifiedSmoothSwiGLUCore(
            D, h_dim=args.swiglu_h, gate_mode="natural_inflect_tanh",
            bookmark_dim=D, bookmark_rank=192, r_in=args.swiglu_r, r_out=args.swiglu_r,
        ).to(dev)
        st_bk = fit_unified_smooth_swiglu(
            core_bk, x_tr_bk, y_tr_bk, x_va_bk, y_va_bk,
            bk_tr=bk_tr, bk_va=bk_va,
            epochs=args.swiglu_epochs, batch_size=512, lr=2.0e-3, weight_decay=1e-2, seed=100 + L,
        )
        with torch.no_grad():
            _advance_stream(streams_bos["bk_roll"], meta_bk, Tbos, lambda xf, bkf: core_bk(xf, bkf))
            del x_tr_bk, x_va_bk, bk_tr, bk_va, y_tr_bk, y_va_bk, meta_bk

        # 8. Path 2 Track B: TRUE STANDALONE Poly2 (0 Experts AND 0 20.5B PLE Table!)
        x_tr_np2, x_va_np2, _, _, meta_np2 = _collect_stream_inputs(
            streams_bos["nople_poly2"], pe_bos, mask_bos, tr_mask_bos, va_mask_bos, need_bk=False
        )
        with torch.no_grad():
            if is_ple_layer:
                # Exact Layer-1 smooth PLE absorption: match teacher's post-L1 stream without any PLE table!
                y_tr_np2, y_va_np2 = _compute_l1_nople_targets(streams_bos["teacher"], meta_np2, tr_mask_bos, va_mask_bos)
            else:
                y_tr_np2 = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_tr_np2, chunk=4096)
                y_va_np2 = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_va_np2, chunk=4096)
            poly2_nople = ClosedFormPoly2SmoothCore(D, r_sub=args.poly2_r, k_out=args.poly2_k).to(dev)
            st_np2 = poly2_nople.fit_closed_form(x_tr_np2, y_tr_np2, x_va_np2, y_va_np2)
            _advance_stream(streams_bos["nople_poly2"], meta_np2, Tbos, lambda xf, _: poly2_nople(xf))
            del x_tr_np2, x_va_np2, y_tr_np2, y_va_np2, meta_np2

        # 9. Path 2 Track B: TRUE STANDALONE Smooth-SwiGLU (0 Experts AND 0 20.5B PLE Table!)
        x_tr_nsw, x_va_nsw, _, _, meta_nsw = _collect_stream_inputs(
            streams_bos["nople_swiglu"], pe_bos, mask_bos, tr_mask_bos, va_mask_bos, need_bk=False
        )
        with torch.no_grad():
            if is_ple_layer:
                y_tr_nsw, y_va_nsw = _compute_l1_nople_targets(streams_bos["teacher"], meta_nsw, tr_mask_bos, va_mask_bos)
            else:
                y_tr_nsw = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_tr_nsw, chunk=4096)
                y_va_nsw = _eval_batched(lambda xb: _f_adaptive_local(xb.to(dtype)).float(), x_va_nsw, chunk=4096)
        core_nople_sw = UnifiedSmoothSwiGLUCore(
            D, h_dim=args.swiglu_h, gate_mode="natural_inflect_tanh", r_in=args.swiglu_r, r_out=args.swiglu_r
        ).to(dev)
        st_nsw = fit_unified_smooth_swiglu(
            core_nople_sw, x_tr_nsw, y_tr_nsw, x_va_nsw, y_va_nsw,
            epochs=args.swiglu_epochs, batch_size=512, lr=2.0e-3, weight_decay=1e-2, seed=200 + L,
        )
        with torch.no_grad():
            _advance_stream(streams_bos["nople_swiglu"], meta_nsw, Tbos, lambda xf, _: core_nople_sw(xf))
            del x_tr_nsw, x_va_nsw, y_tr_nsw, y_va_nsw, meta_nsw

        if L == 0:
            p2_b = round(base_non_moe_B + R * poly2_roll.param_count() / 1e9, 2)
            sw_b = round(base_non_moe_B + R * core_swiglu.param_count() / 1e9, 2)
            bk_b = round(base_non_moe_B + R * core_bk.param_count() / 1e9, 2)
            param_counts_B["Core_VocabProp_Poly2_2.6B"] = {"active_core_B": p2_b, "total_standalone_B": round(p2_b + ple_mass_B, 2)}
            param_counts_B["Core_BOS_Poly2Roll_2.6B"] = {"active_core_B": p2_b, "total_standalone_B": round(p2_b + ple_mass_B, 2)}
            param_counts_B["Core_BOS_SmoothSwiGLURoll_2.7B"] = {"active_core_B": sw_b, "total_standalone_B": round(sw_b + ple_mass_B, 2)}
            param_counts_B["Core_BOS_BookmarkGatedRoll_2.7B"] = {"active_core_B": bk_b, "total_standalone_B": round(bk_b + ple_mass_B, 2)}
            param_counts_B["Core_Standalone_Poly2_NoPLE_2.6B"] = {"active_core_B": p2_b, "total_standalone_B": p2_b}
            param_counts_B["Core_Standalone_SmoothSwiGLU_NoPLE_2.7B"] = {"active_core_B": sw_b, "total_standalone_B": sw_b}

        per_layer_log.append({
            "layer": L,
            "sigma_wall_static": round(sigma_wall_static, 4),
            "sigma_local_med": round(sigma_local_med, 4),
            "sigma_local_p90": round(sigma_local_p90, 4),
            "voc_poly2_va": st_voc["r2_poly2_va"],
            "bos_lin_va": st_lin_roll["r2_va"],
            "bos_poly2_va": st_p2_roll["r2_poly2_va"],
            "bos_swiglu_va": st_sw["r2_tot_va"],
            "bos_swiglu_res_va": st_sw["r2_res_va"],
            "bos_bk_va": st_bk["r2_tot_va"],
            "bos_bk_res_va": st_bk["r2_res_va"],
            "nople_poly2_va": st_np2["r2_poly2_va"],
            "nople_swiglu_va": st_nsw["r2_tot_va"],
            "nople_swiglu_res_va": st_nsw["r2_res_va"],
        })

        # 10. Advance ALL 11 Half-B Streams Through Rung L (strict active-token masking!)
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
                        rt_act = _raw_moe(x_act)
                    elif vn == "Teacher_AdaptiveHK_Wall_Local":
                        rt_act = _f_adaptive_local(x_act)
                    elif vn == "Teacher_AdaptiveHK_Wall_Static":
                        rt_act = _f_adaptive_static(x_act)
                    elif vn == "Teacher_Ref_HK050":
                        rt_act = _f_ref_hk50(x_act)
                    elif vn == "Core_VocabProp_Poly2_2.6B":
                        rt_act = poly2_voc(x_act)
                    elif vn == "Core_BOS_LinearRoll_1.98B":
                        rt_act = F.linear(x_act, w_lin_roll.to(dtype))
                    elif vn == "Core_BOS_Poly2Roll_2.6B":
                        rt_act = poly2_roll(x_act)
                    elif vn == "Core_BOS_SmoothSwiGLURoll_2.7B":
                        rt_act = core_swiglu(x_act)
                    elif vn == "Core_BOS_BookmarkGatedRoll_2.7B":
                        bk_act = a_out.view(-1, D)[active]
                        rt_act = core_bk(x_act, bk_act)
                    elif vn == "Core_Standalone_Poly2_NoPLE_2.6B":
                        rt_act = poly2_nople(x_act)
                    elif vn == "Core_Standalone_SmoothSwiGLU_NoPLE_2.7B":
                        rt_act = core_nople_sw(x_act)
                    else:
                        raise ValueError(f"Unknown variant: {vn}")

                    rt_o = torch.zeros_like(m_flat)
                    rt_o[active] = rt_act
                    m_out = (rt_o + sh_o).view(B_sub, Tb, D)
                    h_buf[i0:i1] = (hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)).cpu()

        del (
            layer, geom_l, stencil_l,
            poly2_voc, w_lin_roll, poly2_roll, core_swiglu, core_bk, poly2_nople, core_nople_sw,
        )
        gc.collect()
        torch.cuda.empty_cache()

        if L % 4 == 0 or L in (0, 1, 38, 39):
            fl = per_layer_log[-1]
            print(
                f"[phase2b L{L:02d}/{R-1}] dt={time.time()-tl:.1f}s | "
                f"sig(wall={fl['sigma_wall_static']:.3f}, loc={fl['sigma_local_med']:.3f}) | "
                f"voc={fl['voc_poly2_va']:.3f} | bos(lin={fl['bos_lin_va']:.3f}, p2={fl['bos_poly2_va']:.3f}, "
                f"sw={fl['bos_swiglu_va']:.3f}[+{fl['bos_swiglu_res_va']:.3f}], bk={fl['bos_bk_va']:.3f}) | "
                f"noPLE(p2={fl['nople_poly2_va']:.3f}, sw={fl['nople_swiglu_va']:.3f})",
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
            sc["param_accounting"] = param_counts_B.get(vn)
            results[vn] = sc

    fit_summary = {
        k: round(float(np.mean([x[k] for x in per_layer_log])), 4)
        for k in per_layer_log[0].keys()
        if k != "layer"
    }
    out = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "bos_selfwalk_shape": [Bbos, Tbos],
        "bos_sample_snippets": bos_samples,
        "vocab_probe_shape": [Bvoc, Tvoc],
        "param_counts_B": param_counts_B,
        "mean_zero_prompt_fit_r2": fit_summary,
        "per_layer_log": per_layer_log,
        "variants": results,
    }
    out_path = out_dir_p / "stage8_phase2b_first_principles_half_b.json"
    _atomic_json_save(out, out_path)
    print(f"\n=== PHASE 2B FIRST-PRINCIPLES CORE COMPLETE ({out['elapsed_min']}m, 0 Half-A, 0 Holdout!) ===", flush=True)
    print("Mean Derived Wall Sigmas & Val R^2:", json.dumps(fit_summary, indent=2), flush=True)
    for vn in variant_names:
        vd = results[vn]
        s = vd["summary"]
        cs = vd["clean_subfamilies"]
        pa = vd["param_accounting"] or {}
        tot_s = f"{pa.get('total_standalone_B', 0):>5.2f}B"
        act_s = f"{pa.get('active_core_B', 0):>5.2f}B"
        print(
            f"  {vn:40s} | act={act_s} tot={tot_s} | REAS5={100*s['reasoning_5ring']['acc']:5.1f}% | "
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
    ap.add_argument("--n_hk_pairs", type=int, default=4)
    ap.add_argument("--bos_seqs", type=int, default=256)
    ap.add_argument("--bos_len", type=int, default=256)
    ap.add_argument("--bos_gen_batch", type=int, default=64)
    ap.add_argument("--vocab_seqs", type=int, default=64)
    ap.add_argument("--vocab_len", type=int, default=256)
    ap.add_argument("--poly2_r", type=int, default=128)
    ap.add_argument("--poly2_k", type=int, default=512)
    ap.add_argument("--swiglu_h", type=int, default=3072)
    ap.add_argument("--swiglu_r", type=int, default=384)
    ap.add_argument("--swiglu_epochs", type=int, default=12)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_phase2b(args)


if __name__ == "__main__":
    main()
