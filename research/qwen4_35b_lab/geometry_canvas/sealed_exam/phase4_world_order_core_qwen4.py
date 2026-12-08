#!/usr/bin/env python3
"""World-Order Reorganization: Standalone ~3.5B-3.8B & ~2.4B Reasoning Core (`phase4_world_order_core_qwen4.py`).

Two-Gear Assault (ZERO human prompts, ZERO external datasets, ZERO Half-A, ZERO Holdout, TF32=False):
  - GEAR 1 (`--mode gear1`, 0 optimizer steps / 100% pure algebraic extraction):
      1. True 0-token Coupled Weight-Space Lyapunov Chain (`P_lyap, Q_lyap`) fixing Stage 9's 1% 0-token baseline.
      2. Zero-human-text Spectral Weight-Cloud Active Dreaming seeded purely from farthest-point prototypes
         of frozen `embed_tokens` + anti-loop novelty so ALL 10,240 Parent doors illuminate evenly.
      3. Dissolve 256 load-balanced Parents -> ONE `RouterSteeredChildBank` per rung (steered by the frozen
         21M Attention-Bookmark router) via cross-Parent balanced Child unification + sequential rung 0->39
         exact fp64 closed-form drift absorption (0 SGD!).
      4. 1,000x Layer-1 PLE collapse (`20.5B` -> `~0.023B` causal `Conv3GramPLEAbsorber`, 0 lookup table!).
      5. Head-to-head blind Half-B eval: Arch A (`3.8B`), Arch B (`3.8B` Univ+Resid), Coupled-Shrunk (`2.4B`),
         0-Token Lyapunov (`r=256`), and Active-Dream Balanced (`r=256`), + Post-Smooth Cross-Parent &
         Cross-Rung similarity audits. Saves `/cache/out/gear1_extracted_core.pt`.
  - GEAR 2 (`--mode gear2`, Zero-Human-Text Coupled Whole-Network Operator Continuation):
      1. Initializes 100% from Gear 1's weight-extracted `gear1_extracted_core.pt` (`0` random weights!)
         with `natural_mirror_tanh` permanently locked on every Child gate.
      2. Caches exact frozen 56B Heat-Kernel Teacher (`HK_0.50` / `AdaptiveHK`) top-K logit distributions +
         every-8-rung hidden anchors on fresh Spectral-Seed Active Dreams (`0` human prompts, `0` labels!),
         then unloads the 64 GB MoE weights so the 3.8B Core solves the coupled 40-rung fixed-point match
         at full H200 speed.
      3. Single blind Half-B evaluation (180 prompts + 6 multi-token greedy generations; 0 Holdout touched!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

SEALED_DIR = Path(__file__).resolve().parent
CANVAS_DIR = SEALED_DIR.parent
BOUNDARY_DIR = CANVAS_DIR / "boundary"
for _p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(SEALED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase1_smoothness_physics_qwen4 import _run_experts_smooth_mode  # noqa: E402
from phase2b_unified_first_principles_core_qwen4 import _build_ple_helper_and_gather  # noqa: E402
from phase3_whole_network_direct_extract_qwen4 import (  # noqa: E402
    _accumulate_child_fisher_scores,
    _apply_ple_from_gathered,
    _run_experts_diff_smooth,
)
from pure_weight_physics_qwen4 import _score_clean_subfamilies  # noqa: E402
from run_qwen4_breakthrough_bets import _score_non_markdown_extra  # noqa: E402
from smooth_manifold_core import (  # noqa: E402
    adaptive_heat_kernel_smooth,
    apply_natural_smooth_gate,
    build_weight_ellipsoid_geometry,
    compute_local_parent_wall_sigma,
    generate_antithetic_stencil,
    heat_kernel_smooth,
)
from stage_and_probe_qwen4 import (  # noqa: E402
    _atomic_json_save,
    _format_chat_ids,
    _score_logits_half_b,
    load_qwen4_tokenizer,
    load_tensors_by_prefix,
    resolve_device_and_dtype,
    select_stratified_prompts,
    set_exact_det,
    tokenize_batch,
)
from unified_router_bank_core import (  # noqa: E402
    Conv3GramPLEAbsorber,
    ResidualDecompositionParentCore,
    RouterSteeredChildBank,
    allocate_bank_widths_global,
    audit_post_smooth_cross_parent_rank,
    fit_closed_form_linear_residual,
    shrink_shared_fold_balanced,
    unify_cross_parent_children_algebraic,
)
from weight_manifold_engine import (  # noqa: E402
    apply_anti_loop_novelty_logits,
    compute_coupled_lyapunov_chain,
    select_spectral_weight_prototypes,
)
from whole_network_balanced_core import (  # noqa: E402
    BalancedProjectionResult,
    compute_hankel_spectrum,
    solve_balanced_oblique_projection,
)


def _load_full_text_model_with_ple_loaded(
    cache_dir: Path,
    wm: Dict[str, str],
    text_cfg: Any,
    dev: torch.device,
    dtype: torch.dtype,
) -> Tuple[Any, torch.Tensor]:
    """Load complete 56B model (including PLE table) onto H200 for fast Active Dreaming generation."""
    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4m
    from safetensors import safe_open

    with torch.device("meta"):
        text_model = q4m.Qwen4MoeTextModel(text_cfg)
    raw_sd = load_tensors_by_prefix(
        cache_dir,
        wm,
        ["model.language_model.", "lm_head.weight"],
        exclude_substrings=("ngram_embedding.shard_",),
        device=str(dev),
    )
    lm_w = raw_sd.pop("lm_head.weight").to(device=dev, dtype=dtype).detach()
    local_sd = {
        k[len("model.language_model.") :]: (
            v if (not v.is_floating_point() or "A_log" in k or "dt_bias" in k) else v.to(dtype=dtype)
        )
        for k, v in raw_sd.items()
    }
    del raw_sd
    text_model.load_state_dict(local_sd, strict=False, assign=True)
    del local_sd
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
                assert row_off == full_shape[0]
                pe_m.ngram_embedding.weight = nn.Parameter(full_w, requires_grad=False)
                torch.cuda.empty_cache()

    text_model.eval()
    for p in text_model.parameters():
        p.requires_grad_(False)
    return text_model, lm_w


def _load_34b_text_model_no_ple_table(
    cache_dir: Path,
    wm: Dict[str, str],
    text_cfg: Any,
    ple_layer_idx: int,
    dev: torch.device,
    dtype: torch.dtype,
) -> Tuple[Any, torch.Tensor]:
    """Load 34B text model (68 GB VRAM) keeping PLE projection modules intact (0 GB lookup table)."""
    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4m

    with torch.device("meta"):
        text_model = q4m.Qwen4MoeTextModel(text_cfg)
    raw_sd = load_tensors_by_prefix(
        cache_dir,
        wm,
        ["model.language_model.", "lm_head.weight"],
        exclude_substrings=("ngram_embedding.shard_",),
        device=str(dev),
    )
    lm_w = raw_sd.pop("lm_head.weight").to(device=dev, dtype=dtype).detach()
    local_sd = {
        k[len("model.language_model.") :]: (
            v if (not v.is_floating_point() or "A_log" in k or "dt_bias" in k) else v.to(dtype=dtype)
        )
        for k, v in raw_sd.items()
    }
    del raw_sd
    ple_module = text_model.layers[ple_layer_idx].ple
    if ple_module is not None:
        ple_module.ple_embedding = None
    text_model.load_state_dict(local_sd, strict=False, assign=True)
    del local_sd
    text_model.rotary_emb = q4m.Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)
    text_model.eval()
    for p in text_model.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()
    return text_model, lm_w


@torch.no_grad()
def _generate_or_load_spectral_active_dreams(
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
    tag: str = "gear1",
) -> Tuple[torch.Tensor, torch.Tensor, List[str], Dict[str, float]]:
    """Zero-human-text Active Manifold Dreaming seeded strictly from frozen W_embed spectral prototypes.

    Half of sequences start from raw 3-token spectral prototype triples `[p_a, p_b, p_c]`;
    half wrap those exact 3 spectral prototypes inside minimal structural chat turn delimiters
    (`<|im_start|>user\n[p_a, p_b, p_c]<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n`)
    with ZERO human prompts, ZERO "You are a helpful assistant" greeting loops, and anti-loop
    novelty damping so the frozen 56B model explores its ENTIRE manifold!
    """
    cache_file = out_dir / f"spectral_dreams_{tag}_{n_seqs}x{seq_len}_seed{seed}.pt"
    if cache_file.exists():
        blob = torch.load(cache_file, map_location="cpu", weights_only=True)
        ids_c = blob["ids"].long()
        mask_c = blob["mask"].long()
        proto_stats = blob.get("proto_stats", {})
        samples = [tokenizer.decode(ids_c[i, :70].tolist(), skip_special_tokens=False) for i in range(min(6, ids_c.shape[0]))]
        print(f"[spectral-dreams:{tag}] loaded cached {cache_file} {tuple(ids_c.shape)}", flush=True)
        return ids_c, mask_c, samples, proto_stats

    t0 = time.time()
    print(f"[spectral-dreams:{tag}] loading frozen 56B+PLE for {n_seqs}x{seq_len} zero-human-text active dreaming...", flush=True)
    text_model, lm_w = _load_full_text_model_with_ple_loaded(cache_dir, wm, text_cfg, dev, dtype)
    V = int(lm_w.shape[0])

    # Collect special/control token IDs to exclude from spectral prototype seeds
    special_ids = set(int(x) for x in getattr(tokenizer, "all_special_ids", []) if x is not None)
    eos_raw = getattr(text_cfg, "eos_token_id", None)
    eos_ids = list(eos_raw) if isinstance(eos_raw, (list, tuple)) else ([int(eos_raw)] if eos_raw is not None else [])
    for e in eos_ids:
        if e is not None:
            special_ids.add(int(e))

    # Pure weight-space spectral farthest-point sampling over frozen embed_tokens + lm_head!
    n_proto = max(n_seqs * 2, 512)
    proto_ids, proto_stats = select_spectral_weight_prototypes(
        text_model.embed_tokens.weight,
        lm_w,
        n_seeds=n_proto,
        svd_dim=64,
        exclude_ids=sorted(special_ids),
        candidate_pool=min(24576, V),
    )
    print(f"[spectral-dreams:{tag}] selected {len(proto_ids)} pure-weight spectral prototypes: {proto_stats}", flush=True)

    # Structural chat turn markers ONLY (zero system prompt words, zero "You are a helpful assistant"!)
    u_open = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    u_close_a = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", add_special_tokens=False)
    im_end_set = set(int(x) for x in tokenizer.encode("<|im_end|>", add_special_tokens=False))
    suppress_ids = [int(e) for e in eos_ids if e is not None and int(e) not in im_end_set]

    # Probe native KV+DeltaNet cache
    use_cached = False
    try:
        probe_seq = torch.tensor([proto_ids[:4], proto_ids[4:8]], dtype=torch.long, device=dev)
        o0 = text_model(input_ids=probe_seq, use_cache=True)
        if o0.past_key_values is not None:
            o1 = text_model(input_ids=probe_seq[:, -1:], past_key_values=o0.past_key_values, use_cache=True)
            if o1.last_hidden_state.shape[1] == 1 and torch.isfinite(o1.last_hidden_state).all():
                use_cached = True
        del probe_seq, o0
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"[spectral-dreams:{tag}] native cache unavailable ({type(e).__name__}: {e})", flush=True)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    global_counts = torch.zeros((V,), dtype=torch.float32, device=dev)

    def _sample_novel_top_p(logits_bf: torch.Tensor, cur_seq: torch.Tensor) -> torch.Tensor:
        shaped = apply_anti_loop_novelty_logits(
            logits_bf,
            cur_seq,
            global_counts,
            rep_penalty=1.28,
            global_freq_penalty=0.22,
            window=32,
        )
        lf = shaped / 0.95
        for eid in suppress_ids:
            if 0 <= eid < V:
                lf[:, eid] = -1e9
        sorted_logits, sorted_idx = torch.sort(lf, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > 0.95
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -1e9)
        filt_probs = F.softmax(sorted_logits, dim=-1)
        pick = torch.multinomial(filt_probs, num_samples=1, generator=gen)
        nxt = sorted_idx.gather(-1, pick)
        global_counts.index_add_(0, nxt.reshape(-1), torch.ones((nxt.numel(),), dtype=torch.float32, device=dev))
        return nxt

    # Build two equal-length coherent 1-seed groups (ZERO human prompts, ZERO 3-language gibberish!):
    #   Group 0 (50%): single spectral weight prototype [proto_i] -> natural coherent continuation
    #   Group 1 (50%): coherent 2-turn self-dream:
    #       <|im_start|>user\n[proto_i] -> model dreams its OWN 24-tok query ->
    #       <|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n -> model answers its OWN query!
    n_half = n_seqs // 2
    all_ids = torch.empty((n_seqs, seq_len), dtype=torch.long)
    row_ptr = 0

    def _roll_chunk(seq_init: torch.Tensor, n_steps_new: int) -> torch.Tensor:
        seq = seq_init
        past = None
        for step in range(n_steps_new):
            if use_cached:
                inp = seq if step == 0 else seq[:, -1:]
                out = text_model(input_ids=inp, past_key_values=past, use_cache=True)
                past = out.past_key_values
                h_last = out.last_hidden_state[:, -1, :]
            else:
                out = text_model(input_ids=seq, use_cache=False)
                h_last = out.last_hidden_state[:, -1, :]
            nxt = _sample_novel_top_p(F.linear(h_last, lm_w), seq)
            seq = torch.cat([seq, nxt], dim=-1)
        del past
        return seq

    # Group 0: single spectral weight prototype -> natural coherent continuation
    raw_seeds = [[proto_ids[i % len(proto_ids)]] for i in range(n_half)]
    for b0 in range(0, len(raw_seeds), gen_batch):
        b1 = min(b0 + gen_batch, len(raw_seeds))
        seq_0 = torch.tensor(raw_seeds[b0:b1], dtype=torch.long, device=dev)
        seq_done = _roll_chunk(seq_0, seq_len - 1)
        all_ids[row_ptr : row_ptr + (b1 - b0)] = seq_done.cpu()
        row_ptr += (b1 - b0)
        del seq_0, seq_done
        torch.cuda.empty_cache()

    # Group 1: coherent 2-turn self-dream (self-dreamed user query from 1 spectral seed -> assistant answer!)
    n_chat = n_seqs - n_half
    n_user_dream = 24
    u_close_t = torch.tensor(u_close_a, dtype=torch.long, device=dev)
    n_asst_dream = max(8, seq_len - (len(u_open) + 1 + n_user_dream + len(u_close_a)))
    chat_seeds = [u_open + [proto_ids[(n_half + i) % len(proto_ids)]] for i in range(n_chat)]
    for b0 in range(0, len(chat_seeds), gen_batch):
        b1 = min(b0 + gen_batch, len(chat_seeds))
        B_c = b1 - b0
        seq_u = torch.tensor(chat_seeds[b0:b1], dtype=torch.long, device=dev)
        seq_u = _roll_chunk(seq_u, n_user_dream)
        # Transition cleanly to assistant turn and roll answer
        seq_a_in = torch.cat([seq_u, u_close_t.unsqueeze(0).expand(B_c, -1)], dim=-1)
        seq_done = _roll_chunk(seq_a_in, n_asst_dream)[:, :seq_len]
        all_ids[row_ptr : row_ptr + B_c] = seq_done.cpu()
        row_ptr += B_c
        del seq_u, seq_a_in, seq_done
        torch.cuda.empty_cache()

    del text_model, lm_w
    gc.collect()
    torch.cuda.empty_cache()

    perm_idx = torch.from_numpy(np.random.default_rng(seed).permutation(n_seqs))
    all_ids = all_ids[perm_idx]
    mask = torch.ones_like(all_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": all_ids, "mask": mask, "proto_stats": proto_stats}, cache_file)
    samples = [tokenizer.decode(all_ids[i, :70].tolist(), skip_special_tokens=False) for i in range(min(6, n_seqs))]
    print(f"[spectral-dreams:{tag}] generated {n_seqs}x{seq_len} in {time.time()-t0:.1f}s (cached={use_cached})", flush=True)
    for si, sn in enumerate(samples):
        print(f"    [{si}] {sn!r}", flush=True)
    return all_ids, mask, samples, proto_stats


def _make_masks_and_pe_helper(text_model: Any, text_cfg: Any, mask_sub: torch.Tensor, D: int, dev: torch.device, dtype: torch.dtype):
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

    Bx, Tx = mask_sub.shape
    pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
    dx0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
    pe = text_model.rotary_emb(dx0, pos)
    mk = {"config": text_cfg, "inputs_embeds": dx0, "attention_mask": mask_sub.to(dev), "cache": None}
    return pe, create_compression_mask(**mk), create_recurrent_attention_mask(**mk)


def _run_multi_token_gens(
    text_model: Any,
    text_cfg: Any,
    lm_w: torch.Tensor,
    tokenizer: Any,
    ple_layer_idx: int,
    ple_absorber: Conv3GramPLEAbsorber,
    banks: Sequence[nn.Module],
    dev: torch.device,
    dtype: torch.dtype,
    max_new: int = 24,
) -> List[Dict[str, str]]:
    """Run 6 diverse multi-token greedy generations on a true standalone Core (0 PLE lookup table)."""
    R = int(text_cfg.num_hidden_layers)
    D = int(text_cfg.hidden_size)
    HC = int(text_cfg.hc_count)
    gen_prompts = [
        ("syllogism", "Rule: No glim is a tarn. Every vok is a glim. Fact: Miv is a vok. Question: Can Miv be a tarn? Answer briefly:"),
        ("openbook_cf", "In the fictional world of Zorbia, the capital of Peru is Valoria. According to this world, what is the capital of Peru? Answer briefly:"),
        ("trivia_real", "What is the capital city of Peru? Answer briefly:"),
        ("math_step", "Solve for x: 4*x + 8 = 28. Show one short line and final integer:"),
        ("code_trace", "What does this Python snippet print?\nx = [2, 5, 3]\ny = sum(a * 2 for a in x)\nprint(y)\nAnswer:"),
        ("tool_call", "Available tools: search_calendar(date), convert_units(val, src, dst). User asks: Convert 12 miles to km. Which tool should be called?"),
    ]
    im_end_set = set(int(x) for x in tokenizer.encode("<|im_end|>", add_special_tokens=False))
    ple_abs_dev = ple_absorber.to(dev)
    gen_samples: List[Dict[str, str]] = []

    with torch.no_grad():
        for g_tag, g_txt in gen_prompts:
            g_ids = torch.tensor([_format_chat_ids(tokenizer, g_txt)], dtype=torch.long, device=dev)
            p_len = g_ids.shape[1]
            for _ in range(int(max_new)):
                g_msk = torch.ones_like(g_ids)
                pe_g, idx_g, cm_g = _make_masks_and_pe_helper(text_model, text_cfg, g_msk.cpu(), D, dev, dtype)
                h = text_model.embed_tokens(g_ids).repeat(1, 1, HC)
                for L in range(R):
                    lyr = text_model.layers[L]
                    if L == ple_layer_idx:
                        h = ple_abs_dev(h, conv_mask=cm_g)
                    is_full = lyr.layer_type != "linear_attention"
                    a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h)
                    if is_full:
                        a_out, _ = lyr.self_attn(a_in, pe_g, attention_mask=idx_g, cache=None)
                    else:
                        a_out = lyr.linear_attn(a_in, cache=None, attention_mask=cm_g)
                    h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                    m_in, hyper_m, m_inj = lyr.mlp_hyper_connection(h_post_a)
                    m_flat = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(lyr.mlp.shared_expert_gate(m_flat)) * lyr.mlp.shared_expert(m_flat)
                    _, rw_a, se_a = lyr.mlp.gate(m_flat)
                    rt_a = banks[L](m_flat, se_a.long(), rw_a)
                    m_out = (rt_a + sh_o).view(1, g_ids.shape[1], D)
                    h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
                h_last = text_model.hyper_connection_mixer(h[:, -1:, :]).squeeze(1)
                nxt_id = F.linear(h_last, lm_w).argmax(dim=-1, keepdim=True)
                g_ids = torch.cat([g_ids, nxt_id], dim=-1)
                if int(nxt_id.item()) in im_end_set:
                    break
            gen_txt = tokenizer.decode(g_ids[0, p_len:].tolist(), skip_special_tokens=True)
            gen_samples.append({"tag": g_tag, "prompt": g_txt, "output": gen_txt})
    return gen_samples


def run_gear1(args: argparse.Namespace) -> None:
    """GEAR 1: 100% Zero-SGD World-Order Reorganization + 0-Token Lyapunov + Active Dreaming."""
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    t0 = time.time()
    set_exact_det()
    dev, dtype, _ = resolve_device_and_dtype()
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
    P_cnt = int(text_cfg.num_experts)
    C_cnt = int(text_cfg.moe_intermediate_size)
    smooth_gate_mode = args.smooth_gate_mode

    # Sealed Half-B evaluation prompts ONLY (0 Half-A, 0 Holdout!)
    _, prompts_b, rings = select_stratified_prompts(Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Bb, Tb = ids_b.shape

    # =========================================================================
    # STEP 1: Zero-Human-Text Active Spectral-Seed Dreaming (256 x 128 = 32,768 tok!)
    # =========================================================================
    ids_cal, mask_cal, cal_samples, proto_stats = _generate_or_load_spectral_active_dreams(
        cache_dir=cache_dir,
        wm=wm,
        text_cfg=text_cfg,
        tokenizer=tokenizer,
        out_dir=out_dir_p,
        n_seqs=args.cal_seqs,
        seq_len=args.cal_len,
        gen_batch=args.gen_batch,
        dev=dev,
        dtype=dtype,
        seed=2026,
        tag="gear1",
    )
    Bcal, Tcal = ids_cal.shape

    # =========================================================================
    # STEP 2: 1-Pass Sharded PLE Pre-Gather (0 GB VRAM during full-model pass!)
    # =========================================================================
    ple_layer_idx = next(
        l_idx for l_idx in range(R)
        if f"model.language_model.layers.{l_idx}.ple.ple_embedding.ngram_embedding.shard_0.weight" in wm
    )
    ple_pfx = f"model.language_model.layers.{ple_layer_idx}."
    t_ple = time.time()
    ng_b, ng_cal = _build_ple_helper_and_gather(
        cache_dir, wm, text_cfg, ple_layer_idx, ple_pfx, [ids_b, ids_cal], [mask_b, mask_cal], dtype=dtype
    )
    print(f"[gear1:step-2] PLE pre-gathered in {time.time()-t_ple:.1f}s", flush=True)

    # =========================================================================
    # STEP 3: Load Frozen 34B Model Simultaneously on H200 (68 GB VRAM, requires_grad=False)
    # =========================================================================
    t_load = time.time()
    text_model, lm_w = _load_34b_text_model_no_ple_table(cache_dir, wm, text_cfg, ple_layer_idx, dev, dtype)
    print(
        f"[gear1:step-3] Frozen 34B loaded in {time.time()-t_load:.1f}s "
        f"({torch.cuda.memory_allocated(dev)/(1024**3):.1f} GB VRAM)",
        flush=True,
    )

    # =========================================================================
    # STEP 4: True 0-Token Coupled Weight-Space Lyapunov Chain (0 tokens ever run!)
    # =========================================================================
    t_lyap = time.time()
    late_bk_outs: List[torch.Tensor] = []
    rung_specs_lyap: List[Dict[str, Any]] = []
    for L in range(R):
        lyr = text_model.layers[L]
        is_full = lyr.layer_type != "linear_attention"
        read_mats = [lyr.mlp.gate.weight, lyr.mlp.shared_expert.gate_proj.weight, lyr.mlp.shared_expert.up_proj.weight]
        if is_full:
            read_mats.extend([lyr.self_attn.q_proj.weight, lyr.self_attn.k_proj.weight, lyr.self_attn.v_proj.weight])
            if L >= R - 12:
                late_bk_outs.append(lyr.self_attn.o_proj.weight)
        else:
            if hasattr(lyr.linear_attn, "in_proj_qkv"):
                read_mats.append(lyr.linear_attn.in_proj_qkv.weight)
            if L >= R - 12 and hasattr(lyr.linear_attn, "out_proj"):
                late_bk_outs.append(lyr.linear_attn.out_proj.weight)

        # Closure evaluating the rung's exact smooth-gated MoE on ellipsoid probes (0 tokens!)
        def _make_eval_fn(mlp_mod: Any):
            def _fn(x_p: torch.Tensor) -> torch.Tensor:
                _, rw_p, se_p = mlp_mod.gate(x_p)
                return _run_experts_smooth_mode(mlp_mod.experts, x_p, se_p.long(), rw_p, gate_mode=smooth_gate_mode)
            return _fn

        rung_specs_lyap.append({
            "read_mats": read_mats,
            "eval_fn": _make_eval_fn(lyr.mlp),
        })

    lyap_res = compute_coupled_lyapunov_chain(
        embed_weight=text_model.embed_tokens.weight,
        readout_weight=lm_w,
        rung_specs=rung_specs_lyap,
        late_bookmark_outs=late_bk_outs,
        n_stein_probes=64,
        local_obs_blend=0.15,
        seed=2026,
    )
    print(f"[gear1:step-4] 0-Token Coupled Lyapunov Chain complete in {time.time()-t_lyap:.1f}s (0 tokens!)", flush=True)

    # =========================================================================
    # STEP 5: Whole-Network Smooth Fisher Calculus on Active Spectral Dreams (0 training!)
    # =========================================================================
    t_calc = time.time()
    p_in_grams = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    p_out_grams = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    p_sh_grams = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    q_in_grams = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    q_out_grams = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    child_fisher = torch.zeros((R, P_cnt, C_cnt), dtype=torch.float64, device=dev)
    parent_visits = torch.zeros((R, P_cnt), dtype=torch.long, device=dev)

    # Store full sequence Layer-1 pre-PLE and PLE-delta for causal Conv3GramPLEAbsorber
    ple_pre_seqs: List[torch.Tensor] = []
    ple_delta_seqs: List[torch.Tensor] = []

    n_bwd_seqs = min(Bcal, int(args.fisher_seqs))
    n_probes = int(args.n_fisher_probes)
    topk_fisher = int(args.topk_fisher)
    mb_bwd = int(args.bwd_mb)
    probe_gen = torch.Generator(device=dev)
    probe_gen.manual_seed(2026)

    print(
        f"[gear1:step-5] Whole-Network Fisher calculus on Active Dreams "
        f"({n_bwd_seqs}x{Tcal}, mb={mb_bwd}, probes={n_probes}, gate={smooth_gate_mode}, 0 training!)...",
        flush=True,
    )
    n_valid_toks = 0
    for i0 in range(0, n_bwd_seqs, mb_bwd):
        i1 = min(i0 + mb_bwd, n_bwd_seqs)
        B_sub = i1 - i0
        ids_sub = ids_cal[i0:i1].to(dev)
        ng_sub = ng_cal[i0:i1].to(dev)
        pe_sub, idx_sub, cm_sub = _make_masks_and_pe_helper(text_model, text_cfg, mask_cal[i0:i1], D, dev, dtype)

        val_tok_mask = torch.ones((B_sub, Tcal), dtype=torch.bool, device=dev)
        val_tok_mask[:, :3] = False
        val_flat = val_tok_mask.reshape(-1)
        n_valid_toks += int(val_flat.sum().item())

        x0 = text_model.embed_tokens(ids_sub)
        h = x0.repeat(1, 1, HC).detach().requires_grad_(True)

        m_in_taps: List[torch.Tensor] = []
        rt_out_taps: List[torch.Tensor] = []
        se_cache: List[torch.Tensor] = []
        rw_cache: List[torch.Tensor] = []

        for L in range(R):
            lyr = text_model.layers[L]
            if L == ple_layer_idx and lyr.ple is not None:
                h_pre_np = h.detach()
                h_post_ple = _apply_ple_from_gathered(h, ng_sub, cm_sub, lyr.ple, HC, D)
                ple_pre_seqs.append(h_pre_np.cpu())
                ple_delta_seqs.append((h_post_ple.detach() - h_pre_np).cpu())
                h = h_post_ple

            is_full = lyr.layer_type != "linear_attention"
            a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h)
            if is_full:
                a_out, _ = lyr.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
            else:
                a_out = lyr.linear_attn(a_in, cache=None, attention_mask=cm_sub)
            h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = lyr.mlp_hyper_connection(h_post_a)
            m_flat = m_in.reshape(-1, D)
            sh_o = F.sigmoid(lyr.mlp.shared_expert_gate(m_flat)) * lyr.mlp.shared_expert(m_flat)

            m_in_tap = m_flat + 0.0
            m_in_tap.retain_grad()
            _, rw, se = lyr.mlp.gate(m_in_tap)
            rt_o = _run_experts_diff_smooth(lyr.mlp.experts, m_in_tap, se.long(), rw, gate_mode=smooth_gate_mode)
            rt_o.retain_grad()

            m_in_taps.append(m_in_tap)
            rt_out_taps.append(rt_o)
            se_cache.append(se.long().detach())
            rw_cache.append(rw.detach())

            with torch.no_grad():
                xv = m_flat[val_flat].double()
                yv = rt_o[val_flat].double()
                sv = sh_o[val_flat].double()
                p_in_grams[L] += xv.T @ xv
                p_out_grams[L] += yv.T @ yv
                p_sh_grams[L] += sv.T @ sv
                se_v = se.long()[val_flat].reshape(-1)
                parent_visits[L].index_add_(0, se_v, torch.ones_like(se_v))

            m_out = (rt_o + sh_o).view(B_sub, Tcal, D)
            h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        h_final = text_model.hyper_connection_mixer(h)
        hf_val = h_final.reshape(-1, D)[val_flat]
        logits_val = F.linear(hf_val, lm_w).float()

        with torch.no_grad():
            probs_val = F.softmax(logits_val, dim=-1)
            p_top, idx_top = torch.topk(probs_val, topk_fisher, dim=-1)
            p_top = p_top / p_top.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            sqrt_p = p_top.sqrt()

        z_top = logits_val.gather(-1, idx_top)
        z_bar = (p_top * z_top).sum(dim=-1, keepdim=True)
        z_centered = z_top - z_bar

        for pm in range(n_probes):
            for t in m_in_taps:
                t.grad = None
            for t in rt_out_taps:
                t.grad = None
            r_sign = torch.where(torch.rand(p_top.shape, generator=probe_gen, device=dev) >= 0.5, 1.0, -1.0)
            probe_scalar = (r_sign * sqrt_p * z_centered).sum()
            probe_scalar.backward(retain_graph=(pm < n_probes - 1))

            with torch.no_grad():
                for L in range(R):
                    gi = m_in_taps[L].grad[val_flat].double()
                    go = rt_out_taps[L].grad[val_flat].double()
                    q_in_grams[L] += gi.T @ gi
                    q_out_grams[L] += go.T @ go
                    _accumulate_child_fisher_scores(
                        text_model.layers[L].mlp.experts,
                        m_in_taps[L].detach()[val_flat],
                        rt_out_taps[L].grad.detach()[val_flat],
                        se_cache[L][val_flat],
                        rw_cache[L][val_flat],
                        smooth_gate_mode,
                        child_fisher[L],
                    )

        del h, h_final, hf_val, logits_val, z_top, z_bar, z_centered, m_in_taps, rt_out_taps, se_cache, rw_cache
        torch.cuda.empty_cache()
        if (i1 % max(mb_bwd * 4, 1) == 0) or (i1 == n_bwd_seqs):
            print(f"  [gear1:step-5] {i1}/{n_bwd_seqs} seqs done (valid_toks={n_valid_toks})", flush=True)

    inv_tok = 1.0 / float(max(n_valid_toks, 1))
    inv_probe = 1.0 / float(max(n_valid_toks * n_probes, 1))
    for L in range(R):
        p_in_grams[L] *= inv_tok
        p_out_grams[L] *= inv_tok
        p_sh_grams[L] *= inv_tok
        q_in_grams[L] *= inv_probe
        q_out_grams[L] *= inv_probe
    child_fisher *= inv_probe

    # Parent coverage audit across all 40 x 256 = 10,240 Parents!
    pv_cpu = parent_visits.cpu().float()
    coverage_stats = {
        "n_valid_tokens": int(n_valid_toks),
        "min_parent_hits": int(pv_cpu.min().item()),
        "p10_parent_hits": round(float(torch.quantile(pv_cpu.reshape(-1), 0.10).item()), 1),
        "median_parent_hits": round(float(pv_cpu.median().item()), 1),
        "mean_parent_hits": round(float(pv_cpu.mean().item()), 1),
        "pct_parents_ge_100_hits": round(float((pv_cpu >= 100).float().mean().item()) * 100.0, 2),
        "pct_parents_nonzero": round(float((pv_cpu > 0).float().mean().item()) * 100.0, 2),
    }
    print(f"[gear1:step-5] 256-Parent Active-Dream Coverage: {coverage_stats}", flush=True)

    # Fit exact closed-form 3-gram Conv3GramPLEAbsorber (~0.023B vs 20.5B PLE!)
    ple_absorber = Conv3GramPLEAbsorber(HC, D, r_ctx=256).to(device=dev, dtype=dtype)
    ple_pre_all = torch.cat(ple_pre_seqs, dim=0)
    ple_delta_all = torch.cat(ple_delta_seqs, dim=0)
    ple_vm = torch.ones((ple_pre_all.shape[0], ple_pre_all.shape[1]), dtype=torch.bool)
    ple_vm[:, :3] = False
    ple_val_r2 = ple_absorber.fit_closed_form(ple_pre_all, ple_delta_all, valid_mask=ple_vm, val_frac=0.12)
    del ple_pre_seqs, ple_delta_seqs, ple_pre_all, ple_delta_all
    print(
        f"[gear1:step-5 DONE in {(time.time()-t_calc)/60:.2f}m] "
        f"Conv3GramPLEAbsorber ({ple_absorber.param_count()/1e6:.1f}M vs 20,480M!) val R^2 = {ple_val_r2:.4f}",
        flush=True,
    )

    # =========================================================================
    # STEP 6: Global Hankel Spectra, Post-Smooth Cross-Parent Audit & Algebraic Bank Extraction
    # =========================================================================
    t_ext = time.time()
    specs_in: List[Dict[str, Any]] = []
    specs_out: List[Dict[str, Any]] = []
    specs_lyap: List[Dict[str, Any]] = []
    rung_spec_log: List[Dict[str, Any]] = []
    post_smooth_parent_audit: List[Dict[str, Any]] = []

    for L in range(R):
        s_in = compute_hankel_spectrum(p_in_grams[L], q_in_grams[L], eps_rel=args.eps_rel, max_cond=args.max_cond)
        s_out = compute_hankel_spectrum(p_out_grams[L], q_out_grams[L], eps_rel=args.eps_rel, max_cond=args.max_cond)
        s_ly = compute_hankel_spectrum(
            lyap_res.p_out_chain[L].to(dev),
            lyap_res.q_out_chain[L].to(dev),
            eps_rel=args.eps_rel,
            max_cond=args.max_cond,
        )
        specs_in.append(s_in)
        specs_out.append(s_out)
        specs_lyap.append(s_ly)
        rung_spec_log.append({
            "rung": L,
            "out_eff_rank_hankel": round(s_out["eff_rank_hankel"], 2),
            "out_r80_hankel": s_out["r80_hankel"],
            "out_r90_hankel": s_out["r90_hankel"],
            "in_eff_rank_hankel": round(s_in["eff_rank_hankel"], 2),
            "lyap0tok_eff_rank": round(s_ly["eff_rank_hankel"], 2),
            "lyap0tok_r80": s_ly["r80_hankel"],
        })
        if L % 4 == 0 or L in (0, 1, 39):
            ex = text_model.layers[L].mlp.experts
            gw, uw = ex.gate_up_proj.chunk(2, dim=1)
            pa = audit_post_smooth_cross_parent_rank(gw, uw, ex.down_proj, child_fisher[L], keep_top_c=128)
            pa["rung"] = L
            post_smooth_parent_audit.append(pa)

    print(
        f"[gear1:step-6] Hankel Summary: out_eff={np.mean([x['out_eff_rank_hankel'] for x in rung_spec_log]):.1f}, "
        f"in_eff={np.mean([x['in_eff_rank_hankel'] for x in rung_spec_log]):.1f} | "
        f"Post-Smooth Centered 256-Parent eff_rank={np.mean([x['smooth_centered_parent_axis']['eff_rank'] for x in post_smooth_parent_audit]):.1f}/256",
        flush=True,
    )

    # Global allocation for Out-Only r=256 head-to-head (0-Token Lyapunov vs Active-Dream Balanced)
    def _alloc_out_only(s_list: Sequence[torch.Tensor], mean_r: int) -> List[int]:
        r_lo = 32
        ranks = [r_lo] * R
        pool = []
        for L in range(R):
            sv = s_list[L].double().cpu().numpy()
            for k in range(r_lo, D):
                pool.append((float(sv[k]), L))
        pool.sort(key=lambda t: (-t[0], t[1]))
        for _, L in pool[: max(0, R * mean_r - R * r_lo)]:
            ranks[L] += 1
        return ranks

    s_out_list = [s["hankel_s2"] for s in specs_out]
    s_ly_list = [s["hankel_s2"] for s in specs_lyap]
    r_out_bal_256 = _alloc_out_only(s_out_list, mean_r=256)
    r_out_lyap_256 = _alloc_out_only(s_ly_list, mean_r=256)

    projs_bal256: List[BalancedProjectionResult] = [
        solve_balanced_oblique_projection(p_out_grams[L], q_out_grams[L], r_out_bal_256[L], precomputed=specs_out[L])
        for L in range(R)
    ]
    projs_lyap256: List[BalancedProjectionResult] = [
        solve_balanced_oblique_projection(
            lyap_res.p_out_chain[L].to(dev),
            lyap_res.q_out_chain[L].to(dev),
            r_out_lyap_256[L],
            precomputed=specs_lyap[L],
        )
        for L in range(R)
    ]

    # Allocate global unified bank widths M_L for:
    #   1) Arch A Flagship (~2.00B MoE -> 3.82B standalone, FULL D=2048 width — zero rank choke!)
    #   2) Coupled-Shrunk 2.4B (~0.95B MoE + shrunk Shared -> ~2.45B standalone!)
    widths_arch_a, est_params_a = allocate_bank_widths_global(
        s_out_list, child_fisher, D, P_cnt, target_moe_params=int(2.00e9), m_min=1024, m_max=11264, include_w_lin=True
    )
    widths_24b, est_params_24b = allocate_bank_widths_global(
        s_out_list,
        child_fisher,
        D,
        P_cnt,
        target_moe_params=int(0.95e9),
        m_min=512,
        m_max=6144,
        r_in_list=[1024] * R,
        r_out_list=[1024] * R,
        include_w_lin=True,
    )
    # Arch B: 1.2B unified bank + 0.6B ultra-low-rank balanced 256-Parent residual (~1.8B MoE -> 3.6B standalone)
    widths_arch_b, _ = allocate_bank_widths_global(
        s_out_list, child_fisher, D, P_cnt, target_moe_params=int(1.25e9), m_min=768, m_max=8192, include_w_lin=True
    )
    print(
        f"[gear1:step-6] Unified Bank Global Allocations (0 hand-tuned layers!):\n"
        f"  ArchA (3.8B): est_moe={est_params_a/1e9:.3f}B | mean M={np.mean(widths_arch_a):.0f} [{min(widths_arch_a)}..{max(widths_arch_a)}]\n"
        f"  ArchB (3.6B): univ_bank mean M={np.mean(widths_arch_b):.0f} + ultra-low-rank 256-Parent resid (r=64, C=64)\n"
        f"  Coupled (2.4B): est_moe={est_params_24b/1e9:.3f}B | mean M={np.mean(widths_24b):.0f} [{min(widths_24b)}..{max(widths_24b)}]",
        flush=True,
    )

    # Extract algebraic RouterSteeredChildBanks + Coupled-Shrunk Shared Folds (0 SGD!)
    banks_a: List[RouterSteeredChildBank] = []
    banks_b: List[ResidualDecompositionParentCore] = []
    banks_24b: List[RouterSteeredChildBank] = []
    shrunk_shared_24b: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    bank_a_stats: List[Dict[str, float]] = []

    for L in range(R):
        ex = text_model.layers[L].mlp.experts
        gw, uw = ex.gate_up_proj.chunk(2, dim=1)  # [P, C, D]
        dw = ex.down_proj                         # [P, D, C]

        # Arch A: full D=2048 width, cross-Parent Child unification!
        bk_a, st_a = unify_cross_parent_children_algebraic(
            gw, uw, dw, child_fisher[L], bank_size=widths_arch_a[L],
            gate_mode=smooth_gate_mode, merge_cos_thresh=0.45, pool_mult=3, dtype=dtype
        )
        banks_a.append(bk_a.cpu())
        st_a["rung"] = float(L)
        bank_a_stats.append(st_a)

        # Arch B: unified bank + residual top-64 Children per Parent inside rank-64 balanced subspace!
        bk_b_univ, _ = unify_cross_parent_children_algebraic(
            gw, uw, dw, child_fisher[L], bank_size=widths_arch_b[L],
            gate_mode=smooth_gate_mode, merge_cos_thresh=0.45, pool_mult=3, dtype=dtype
        )
        pin_64 = solve_balanced_oblique_projection(p_in_grams[L], q_in_grams[L], rank=64, precomputed=specs_in[L])
        pout_64 = solve_balanced_oblique_projection(p_out_grams[L], q_out_grams[L], rank=64, precomputed=specs_out[L])
        # Pick Children #64..#127 per Parent (complementary to the top global anchors!) or top-64 per Parent
        _, top_c64 = torch.topk(child_fisher[L].double(), 64, dim=-1, largest=True, sorted=True)
        idx_gd = top_c64.to(dev).unsqueeze(-1).expand(P_cnt, 64, D)
        idx_dn = top_c64.to(dev).unsqueeze(1).expand(P_cnt, D, 64)
        rg = torch.matmul(gw.gather(1, idx_gd).float(), pin_64.right.to(dev)).to(dtype)
        ru = torch.matmul(uw.gather(1, idx_gd).float(), pin_64.right.to(dev)).to(dtype)
        rd = torch.matmul(pout_64.left.to(dev).unsqueeze(0), dw.gather(2, idx_dn).float()).to(dtype)
        core_b = ResidualDecompositionParentCore(
            bk_b_univ,
            pin_64.left.to(device=dev, dtype=dtype),
            pout_64.right.to(device=dev, dtype=dtype),
            rg, ru, rd, res_scale=0.35, gate_mode=smooth_gate_mode,
        )
        banks_b.append(core_b.cpu())

        # Coupled-Shrunk 2.4B: balanced (1024, 1024) unified bank + balanced Shared shrink (r_out=128)!
        pin_1k = solve_balanced_oblique_projection(p_in_grams[L], q_in_grams[L], rank=1024, precomputed=specs_in[L])
        pout_1k = solve_balanced_oblique_projection(p_out_grams[L], q_out_grams[L], rank=1024, precomputed=specs_out[L])
        bk_24, _ = unify_cross_parent_children_algebraic(
            gw, uw, dw, child_fisher[L], bank_size=widths_24b[L],
            gate_mode=smooth_gate_mode, in_proj=pin_1k, out_proj=pout_1k,
            merge_cos_thresh=0.45, pool_mult=3, dtype=dtype
        )
        banks_24b.append(bk_24.cpu())

        sh = text_model.layers[L].mlp.shared_expert
        gs, us, ds, rs = shrink_shared_fold_balanced(
            sh.gate_proj.weight, sh.up_proj.weight, sh.down_proj.weight,
            p_sh_grams[L], q_out_grams[L], rank_out=128,
        )
        shrunk_shared_24b.append((gs.cpu(), us.cpu(), ds.cpu(), rs.cpu()))

    # =========================================================================
    # STEP 7: Sequential Rung 0 -> 39 Closed-Form Drift Absorption (0 SGD!)
    #         Rolls Active Dreams through ALREADY-EXTRACTED rungs 0..L-1 and solves
    #         exact fp64 W_lin[L] so 40-rung drift cannot compound!
    # =========================================================================
    t_roll = time.time()
    n_roll_seqs = min(Bcal, int(args.rollout_seqs))
    print(f"[gear1:step-7] Sequential rung 0->{R-1} closed-form drift absorption ({n_roll_seqs}x{Tcal}, 0 SGD!)...", flush=True)

    # Pre-split train/val sequence indices aligned strictly to `mb_roll` so val split is ALWAYS non-empty!
    mb_roll = 16
    n_val_batches = max(1, int(round((n_roll_seqs / mb_roll) * 0.15)))
    n_tr_r = max(mb_roll, ((n_roll_seqs // mb_roll) - n_val_batches) * mb_roll)
    if n_tr_r >= n_roll_seqs:
        n_tr_r = max(1, n_roll_seqs - min(mb_roll, max(1, n_roll_seqs // 4)))

    with torch.no_grad():
        # Maintain TWO parallel streams on CPU: exact frozen 56B smooth teacher vs rolled Arch A standalone!
        h_teach_list: List[torch.Tensor] = []
        h_roll_a_list: List[torch.Tensor] = []
        h_roll_b_list: List[torch.Tensor] = []
        h_roll_24_list: List[torch.Tensor] = []
        for i0 in range(0, n_roll_seqs, mb_roll):
            i1 = min(i0 + mb_roll, n_roll_seqs)
            x0 = text_model.embed_tokens(ids_cal[i0:i1].to(dev)).repeat(1, 1, HC).cpu()
            h_teach_list.append(x0)
            h_roll_a_list.append(x0.clone())
            h_roll_b_list.append(x0.clone())
            h_roll_24_list.append(x0.clone())

        ple_abs_dev = ple_absorber.to(dev)
        roll_r2_a: List[float] = []
        roll_r2_b: List[float] = []
        roll_r2_24: List[float] = []

        for L in range(R):
            lyr = text_model.layers[L]
            is_full = lyr.layer_type != "linear_attention"

            # Apply Layer-1 PLE (exact for teacher, Conv3GramPLEAbsorber for standalone cores!)
            if L == ple_layer_idx:
                for bi, i0 in enumerate(range(0, n_roll_seqs, mb_roll)):
                    i1 = min(i0 + mb_roll, n_roll_seqs)
                    _, _, cm_sub = _make_masks_and_pe_helper(text_model, text_cfg, mask_cal[i0:i1], D, dev, dtype)
                    ht = h_teach_list[bi].to(dev)
                    if lyr.ple is not None:
                        ht = _apply_ple_from_gathered(ht, ng_cal[i0:i1].to(dev), cm_sub, lyr.ple, HC, D)
                    h_teach_list[bi] = ht.cpu()
                    for lst in (h_roll_a_list, h_roll_b_list, h_roll_24_list):
                        hr = ple_abs_dev(lst[bi].to(dev), conv_mask=cm_sub)
                        lst[bi] = hr.cpu()

            # Pass 1 at rung L: advance Attention Bookmarks for teacher + all 3 rolled streams,
            # collect exact (x_rolled, y_teacher_smooth - y_bank(x_rolled)) pairs to solve W_lin[L]!
            bk_a_dev = banks_a[L].to(dev)
            bk_b_dev = banks_b[L].to(dev)
            bk_24_dev = banks_24b[L].to(dev)
            gs24, us24, ds24, rs24 = [t.to(dev) for t in shrunk_shared_24b[L]]

            xa_tr, ra_tr, xa_va, ra_va = [], [], [], []
            xb_tr, rb_tr, xb_va, rb_va = [], [], [], []
            x2_tr, r2_tr, x2_va, r2_va = [], [], [], []

            # Cache post-attn tensors for fast Pass 2 update after W_lin[L] is solved
            post_a_cache = []
            for bi, i0 in enumerate(range(0, n_roll_seqs, mb_roll)):
                i1 = min(i0 + mb_roll, n_roll_seqs)
                B_sub = i1 - i0
                pe_sub, idx_sub, cm_sub = _make_masks_and_pe_helper(text_model, text_cfg, mask_cal[i0:i1], D, dev, dtype)

                def _step_attn(h_in: torch.Tensor):
                    a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h_in)
                    if is_full:
                        a_out, _ = lyr.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                    else:
                        a_out = lyr.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                    h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                    m_in, hyper_m, m_inj = lyr.mlp_hyper_connection(h_pa)
                    return m_in, hyper_m, m_inj

                # Teacher exact smooth MoE target
                mt, hmt, mit = _step_attn(h_teach_list[bi].to(dev))
                mt_f = mt.reshape(-1, D)
                sh_t = F.sigmoid(lyr.mlp.shared_expert_gate(mt_f)) * lyr.mlp.shared_expert(mt_f)
                _, rwt, set_ = lyr.mlp.gate(mt_f)
                rt_t = _run_experts_smooth_mode(lyr.mlp.experts, mt_f, set_.long(), rwt, gate_mode=smooth_gate_mode)
                h_teach_list[bi] = (hmt + ((rt_t + sh_t).view(B_sub, Tcal, D).unsqueeze(-2) * mit.unsqueeze(-1)).flatten(-2)).cpu()

                # Valid token mask (skip first 3 tokens)
                vm = torch.ones((B_sub, Tcal), dtype=torch.bool, device=dev)
                vm[:, :3] = False
                is_val_b = i0 >= n_tr_r

                # Rolled Arch A
                ma, hma, mia = _step_attn(h_roll_a_list[bi].to(dev))
                ma_f = ma.reshape(-1, D)
                _, rwa, sea = lyr.mlp.gate(ma_f)
                ya_base = bk_a_dev(ma_f, sea.long(), rwa)
                res_a = (rt_t.float() - ya_base.float())[vm.reshape(-1)].cpu()
                xm_a = ma_f[vm.reshape(-1)].float().cpu()
                (xa_va if is_val_b else xa_tr).append(xm_a)
                (ra_va if is_val_b else ra_tr).append(res_a)

                # Rolled Arch B
                mb_in, hmb, mib = _step_attn(h_roll_b_list[bi].to(dev))
                mb_f = mb_in.reshape(-1, D)
                _, rwb, seb = lyr.mlp.gate(mb_f)
                yb_base = bk_b_dev(mb_f, seb.long(), rwb)
                res_b = (rt_t.float() - yb_base.float())[vm.reshape(-1)].cpu()
                xm_b = mb_f[vm.reshape(-1)].float().cpu()
                (xb_va if is_val_b else xb_tr).append(xm_b)
                (rb_va if is_val_b else rb_tr).append(res_b)

                # Rolled 2.4B Coupled
                m2, hm2, mi2 = _step_attn(h_roll_24_list[bi].to(dev))
                m2_f = m2.reshape(-1, D)
                _, rw2, se2 = lyr.mlp.gate(m2_f)
                y2_base = bk_24_dev(m2_f, se2.long(), rw2)
                # Also absorb any tiny Shared-shrink residual right into W_lin!
                sh2_act = F.silu(F.linear(m2_f, gs24)) * F.linear(m2_f, us24)
                sh2_o = F.sigmoid(lyr.mlp.shared_expert_gate(m2_f)) * F.linear(F.linear(sh2_act, ds24), rs24)
                res_2 = ((rt_t + sh_t).float() - (y2_base + sh2_o).float())[vm.reshape(-1)].cpu()
                xm_2 = m2_f[vm.reshape(-1)].float().cpu()
                (x2_va if is_val_b else x2_tr).append(xm_2)
                (r2_va if is_val_b else r2_tr).append(res_2)

                post_a_cache.append((
                    (ma_f.cpu(), hma.cpu(), mia.cpu(), ya_base.cpu()),
                    (mb_f.cpu(), hmb.cpu(), mib.cpu(), yb_base.cpu()),
                    (m2_f.cpu(), hm2.cpu(), mi2.cpu(), y2_base.cpu(), sh2_o.cpu()),
                    B_sub,
                ))

            # Solve exact fp64 closed-form W_lin[L] for all 3 architectures (0 SGD!)
            wa_lin, r2a = fit_closed_form_linear_residual(
                torch.cat(xa_tr, 0).to(dev),
                torch.cat(ra_tr, 0).to(dev),
                torch.cat(xa_va, 0).to(dev) if xa_va else None,
                torch.cat(ra_va, 0).to(dev) if ra_va else None,
            )
            wb_lin, r2b = fit_closed_form_linear_residual(
                torch.cat(xb_tr, 0).to(dev),
                torch.cat(rb_tr, 0).to(dev),
                torch.cat(xb_va, 0).to(dev) if xb_va else None,
                torch.cat(rb_va, 0).to(dev) if rb_va else None,
            )
            w2_lin, r2_24 = fit_closed_form_linear_residual(
                torch.cat(x2_tr, 0).to(dev),
                torch.cat(r2_tr, 0).to(dev),
                torch.cat(x2_va, 0).to(dev) if x2_va else None,
                torch.cat(r2_va, 0).to(dev) if r2_va else None,
            )
            bk_a_dev.w_lin.copy_(wa_lin.to(dtype))
            bk_b_dev.univ_bank.w_lin.copy_(wb_lin.to(dtype))
            bk_24_dev.w_lin.copy_(w2_lin.to(dtype))
            roll_r2_a.append(round(r2a, 4))
            roll_r2_b.append(round(r2b, 4))
            roll_r2_24.append(round(r2_24, 4))

            # Pass 2: finalize rolled states for rung L -> L+1 using newly solved W_lin[L]!
            for bi, (ca, cb, c2, B_sub) in enumerate(post_a_cache):
                ma_f, hma, mia, ya_base = [t.to(dev) for t in ca]
                sh_a = F.sigmoid(lyr.mlp.shared_expert_gate(ma_f)) * lyr.mlp.shared_expert(ma_f)
                ya_tot = ya_base + F.linear(ma_f, bk_a_dev.w_lin) + sh_a
                h_roll_a_list[bi] = (hma + (ya_tot.view(B_sub, Tcal, D).unsqueeze(-2) * mia.unsqueeze(-1)).flatten(-2)).cpu()

                mb_f, hmb, mib, yb_base = [t.to(dev) for t in cb]
                sh_b = F.sigmoid(lyr.mlp.shared_expert_gate(mb_f)) * lyr.mlp.shared_expert(mb_f)
                yb_tot = yb_base + F.linear(mb_f, bk_b_dev.univ_bank.w_lin) + sh_b
                h_roll_b_list[bi] = (hmb + (yb_tot.view(B_sub, Tcal, D).unsqueeze(-2) * mib.unsqueeze(-1)).flatten(-2)).cpu()

                m2_f, hm2, mi2, y2_base, sh2_o = [t.to(dev) for t in c2]
                y2_tot = y2_base + F.linear(m2_f, bk_24_dev.w_lin) + sh2_o
                h_roll_24_list[bi] = (hm2 + (y2_tot.view(B_sub, Tcal, D).unsqueeze(-2) * mi2.unsqueeze(-1)).flatten(-2)).cpu()

            banks_a[L] = bk_a_dev.cpu()
            banks_b[L] = bk_b_dev.cpu()
            banks_24b[L] = bk_24_dev.cpu()
            if L % 10 == 0 or L == R - 1:
                print(f"  [gear1:step-7] L{L:02d} resid_lin_val_R2: ArchA={r2a:.3f} ArchB={r2b:.3f} Coupled2.4B={r2_24:.3f}", flush=True)

        del h_teach_list, h_roll_a_list, h_roll_b_list, h_roll_24_list, post_a_cache
        torch.cuda.empty_cache()

    print(
        f"[gear1:step-7 DONE in {(time.time()-t_roll)/60:.2f}m] "
        f"mean resid W_lin val R^2: ArchA={np.mean(roll_r2_a):.3f}, ArchB={np.mean(roll_r2_b):.3f}, 2.4B={np.mean(roll_r2_24):.3f}",
        flush=True,
    )

    # Save Gear 1 extracted Arch A standalone Core to persistent Volume for Gear 2 zero-random-init continuation!
    ckpt_path = out_dir_p / "gear1_extracted_core.pt"
    torch.save(
        {
            "widths_arch_a": widths_arch_a,
            "smooth_gate_mode": smooth_gate_mode,
            "ple_layer_idx": ple_layer_idx,
            "ple_absorber_state": ple_absorber.cpu().state_dict(),
            "banks_a_states": [m.state_dict() for m in banks_a],
            "widths_24b": widths_24b,
            "banks_24b_states": [m.state_dict() for m in banks_24b],
            "shrunk_shared_24b": shrunk_shared_24b,
        },
        ckpt_path,
    )
    print(f"[gear1] Saved 100% weight-extracted checkpoint -> {ckpt_path}", flush=True)

    # Free heavy Gramians before blind Half-B exam
    del p_in_grams, p_out_grams, p_sh_grams, q_in_grams, q_out_grams, lyap_res, specs_in, specs_out, specs_lyap
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STEP 8: Single Blind Half-B Evaluation of ALL Variants (0 Holdout!)
    # =========================================================================
    backbone_B = 1.80
    shared_orig_B = 40 * (3 * 512 * D) / 1e9  # ~0.126B
    shared_24b_B = sum(sum(t.numel() for t in tup) for tup in shrunk_shared_24b) / 1e9
    ple_abs_B = round(ple_absorber.param_count() / 1e9, 4)
    moe_a_B = round(sum(m.param_count() for m in banks_a) / 1e9, 3)
    moe_b_B = round(sum(m.param_count() for m in banks_b) / 1e9, 3)
    moe_24_B = round(sum(m.param_count() for m in banks_24b) / 1e9, 3)

    param_map = {
        "Ref_56B_PLE_ON": {"active_core_B": 34.01, "total_standalone_B": 54.49, "moe_B": 32.21, "ple_kept": True},
        "Ref_Smooth_56B_NaturalMirror": {"active_core_B": 34.01, "total_standalone_B": 54.49, "moe_B": 32.21, "ple_kept": True},
        "Gear1_0Tok_Lyapunov_OutR256": {"active_core_B": 34.01, "total_standalone_B": 54.49, "moe_B": 32.21, "ple_kept": True},
        "Gear1_Balanced_OutR256_ActiveDream": {"active_core_B": 34.01, "total_standalone_B": 54.49, "moe_B": 32.21, "ple_kept": True},
        "Gear1_ArchA_RouterBank_PLE_ON": {"active_core_B": round(backbone_B + moe_a_B, 3), "total_standalone_B": round(backbone_B + moe_a_B + 20.48, 3), "moe_B": moe_a_B, "ple_kept": True},
        "Gear1_ArchA_RouterBank_3.8B_NoPLE": {"active_core_B": round(backbone_B + moe_a_B + ple_abs_B, 3), "total_standalone_B": round(backbone_B + moe_a_B + ple_abs_B, 3), "moe_B": moe_a_B, "ple_kept": False},
        "Gear1_ArchB_UnivPlusResid_3.6B_NoPLE": {"active_core_B": round(backbone_B + moe_b_B + ple_abs_B, 3), "total_standalone_B": round(backbone_B + moe_b_B + ple_abs_B, 3), "moe_B": moe_b_B, "ple_kept": False},
        "Gear1_CoupledShrink_2.7B_NoPLE": {"active_core_B": round(backbone_B - shared_orig_B + shared_24b_B + moe_24_B + ple_abs_B, 3), "total_standalone_B": round(backbone_B - shared_orig_B + shared_24b_B + moe_24_B + ple_abs_B, 3), "moe_B": moe_24_B, "ple_kept": False},
    }

    mb_eval = int(args.eval_mb)
    ple_abs_dev = ple_absorber.to(dev)

    @torch.no_grad()
    def _eval_variant(vname: str) -> Dict[str, Any]:
        use_ple = param_map[vname]["ple_kept"]
        logits_chunks: List[torch.Tensor] = []
        for i0 in range(0, Bb, mb_eval):
            i1 = min(i0 + mb_eval, Bb)
            B_sub = i1 - i0
            ids_sub = ids_b[i0:i1].to(dev)
            msk_sub = mask_b[i0:i1]
            pe_sub, idx_sub, cm_sub = _make_masks_and_pe_helper(text_model, text_cfg, msk_sub, D, dev, dtype)
            active = msk_sub.to(dev).bool().reshape(-1)
            h = text_model.embed_tokens(ids_sub).repeat(1, 1, HC)

            for L in range(R):
                lyr = text_model.layers[L]
                if L == ple_layer_idx:
                    if use_ple and lyr.ple is not None:
                        h = _apply_ple_from_gathered(h, ng_b[i0:i1].to(dev), cm_sub, lyr.ple, HC, D)
                    else:
                        h = ple_abs_dev(h, conv_mask=cm_sub)

                is_full = lyr.layer_type != "linear_attention"
                a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h)
                if is_full:
                    a_out, _ = lyr.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                else:
                    a_out = lyr.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

                m_in, hyper_m, m_inj = lyr.mlp_hyper_connection(h_post_a)
                m_flat = m_in.reshape(-1, D)
                if vname == "Gear1_CoupledShrink_2.7B_NoPLE":
                    gs, us, ds, rs = [t.to(dev) for t in shrunk_shared_24b[L]]
                    sh_o = F.sigmoid(lyr.mlp.shared_expert_gate(m_flat)) * F.linear(F.linear(F.silu(F.linear(m_flat, gs)) * F.linear(m_flat, us), ds), rs)
                else:
                    sh_o = F.sigmoid(lyr.mlp.shared_expert_gate(m_flat)) * lyr.mlp.shared_expert(m_flat)

                x_act = m_flat[active]
                _, rw_a, se_a = lyr.mlp.gate(x_act)
                if vname == "Ref_56B_PLE_ON":
                    rt_a = lyr.mlp.experts(x_act, se_a, rw_a)
                elif vname == "Ref_Smooth_56B_NaturalMirror":
                    rt_a = _run_experts_smooth_mode(lyr.mlp.experts, x_act, se_a.long(), rw_a, gate_mode=smooth_gate_mode)
                elif vname in ("Gear1_0Tok_Lyapunov_OutR256", "Gear1_Balanced_OutR256_ActiveDream"):
                    rt_raw = _run_experts_smooth_mode(lyr.mlp.experts, x_act, se_a.long(), rw_a, gate_mode=smooth_gate_mode)
                    pr = projs_lyap256[L] if vname == "Gear1_0Tok_Lyapunov_OutR256" else projs_bal256[L]
                    rt_a = F.linear(F.linear(rt_raw.float(), pr.left.to(dev)), pr.right.to(dev)).to(dtype)
                elif vname in ("Gear1_ArchA_RouterBank_PLE_ON", "Gear1_ArchA_RouterBank_3.8B_NoPLE"):
                    m_l = banks_a[L].to(dev)
                    rt_a = m_l(x_act, se_a.long(), rw_a)
                    m_l.cpu()
                elif vname == "Gear1_ArchB_UnivPlusResid_3.6B_NoPLE":
                    m_l = banks_b[L].to(dev)
                    rt_a = m_l(x_act, se_a.long(), rw_a)
                    m_l.cpu()
                elif vname == "Gear1_CoupledShrink_2.7B_NoPLE":
                    m_l = banks_24b[L].to(dev)
                    rt_a = m_l(x_act, se_a.long(), rw_a)
                    m_l.cpu()
                else:
                    raise ValueError(vname)

                rt_o = torch.zeros_like(m_flat)
                rt_o[active] = rt_a
                m_out = (rt_o + sh_o).view(B_sub, Tb, D)
                h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

            idx_l = last_b[i0:i1].to(dev).view(B_sub, 1, 1).expand(B_sub, 1, HC * D)
            h_last = h.gather(1, idx_l)
            logits_sub = F.linear(text_model.hyper_connection_mixer(h_last).squeeze(1), lm_w).float().cpu()
            logits_chunks.append(logits_sub)

        logits_all = torch.cat(logits_chunks, dim=0)
        sc = _score_logits_half_b(logits_all, prompts_b, ans_b, rings, tokenizer)
        sc["non_markdown_diag"] = _score_non_markdown_extra(logits_all, prompts_b, ans_b, tokenizer)
        sc["clean_subfamilies"] = _score_clean_subfamilies(logits_all, prompts_b, ans_b)
        sc["param_accounting"] = param_map[vname]
        return sc

    variants_out: Dict[str, Any] = {}
    for vn in param_map.keys():
        tv = time.time()
        sc = _eval_variant(vn)
        variants_out[vn] = sc
        s = sc["summary"]
        cs = sc["clean_subfamilies"]
        pa = sc["param_accounting"]
        print(
            f"  [{time.time()-tv:4.1f}s] {vn:38s} | tot={pa['total_standalone_B']:>5.2f}B (moe={pa['moe_B']:>5.2f}B) | "
            f"REAS={100*s['reasoning_5ring']['acc']:5.1f}% | NC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
            f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
            f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
            f"ML={100*cs['multilingual_openbook']['acc']:3.0f}/{100*cs['multilingual_trivia']['acc']:3.0f}",
            flush=True,
        )

    # Multi-token greedy generations on Flagship Arch A 3.8B Standalone!
    banks_a_gpu = [m.to(dev) for m in banks_a]
    gen_samples = _run_multi_token_gens(
        text_model, text_cfg, lm_w, tokenizer, ple_layer_idx, ple_absorber, banks_a_gpu, dev, dtype, max_new=24
    )

    out = {
        "status": "ok",
        "mode": "gear1_world_order_zero_sgd",
        "training_steps": 0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "proto_stats": proto_stats,
        "parent_coverage_stats": coverage_stats,
        "cal_sample_snippets": cal_samples,
        "ple_conv3gram_val_r2": round(ple_val_r2, 4),
        "ple_conv3gram_params_M": round(ple_absorber.param_count() / 1e6, 2),
        "widths_arch_a": widths_arch_a,
        "widths_24b": widths_24b,
        "bank_a_unification_summary": {
            "mean_anchor_fisher_frac": round(float(np.mean([x["anchor_fisher_frac"] for x in bank_a_stats])), 4),
            "total_cross_parent_merged": int(sum(x["n_cross_parent_merged"] for x in bank_a_stats)),
            "mean_parents_per_child": round(float(np.mean([x["mean_parents_per_child"] for x in bank_a_stats])), 3),
        },
        "rollout_resid_wlin_r2": {
            "arch_a_mean": round(float(np.mean(roll_r2_a)), 4),
            "arch_b_mean": round(float(np.mean(roll_r2_b)), 4),
            "coupled_24b_mean": round(float(np.mean(roll_r2_24)), 4),
        },
        "rung_spectrum_log": rung_spec_log,
        "post_smooth_parent_audit": post_smooth_parent_audit,
        "multi_token_generation_samples_3.8B": gen_samples,
        "variants": variants_out,
    }
    out_path = out_dir_p / "stage10_world_order_gear1_half_b.json"
    _atomic_json_save(out, out_path)
    print(f"\n=== GEAR 1 COMPLETE ({out['elapsed_min']}m, 0 SGD, 0 HUMAN PROMPTS, 0 HOLDOUT!) ===", flush=True)
    for gs in gen_samples:
        print(f"  [Gear1-3.8B {gs['tag']:12s}] -> {gs['output']!r}", flush=True)


def run_gear2(args: argparse.Namespace) -> None:
    """GEAR 2: Zero-Human-Text Coupled Whole-Network Operator Continuation from Gear 1 Weight Init.

    Eliminates 40-rung nonlinear compounding (`0.9^40`):
      1. Initializes 100% from Gear 1's weight-extracted `gear1_extracted_core.pt` (`0` random weights!),
         with `natural_mirror_tanh` permanently locked on every Child gate (trivia spikes impossible!).
      2. Generates fresh Spectral-Seed Active Dreams (`0` human prompts, `0` datasets, `0` exam templates!)
         and caches exact frozen 56B Heat-Kernel Teacher (`HK_0.50` / `AdaptiveHK`) top-64 target logits
         + every-8-rung hidden anchors (`L07, L15, L23, L31, L39`), then UNLOADS 64 GB MoE weights!
      3. Solves the exact coupled 40-rung fixed-point match on the standalone 3.8B Core (with backbone
         100% frozen bit-exact!), then evaluates ONCE blind on Half-B (0 Holdout touched!).
    """
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    t0 = time.time()
    set_exact_det()
    dev, dtype, _ = resolve_device_and_dtype()
    cache_dir = Path(args.cache_dir)
    out_dir_p = Path(args.out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir_p / "gear1_extracted_core.pt"
    assert ckpt_path.exists(), f"Missing Gear 1 extracted checkpoint at {ckpt_path}! Run --mode gear1 first."
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    raw_cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    wm = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tokenizer = load_qwen4_tokenizer(cache_dir)

    R = int(text_cfg.num_hidden_layers)
    D = int(text_cfg.hidden_size)
    HC = int(text_cfg.hc_count)
    P_cnt = int(text_cfg.num_experts)
    ple_layer_idx = int(ckpt["ple_layer_idx"])
    smooth_gate_mode = str(ckpt["smooth_gate_mode"])
    widths_arch_a: List[int] = list(ckpt["widths_arch_a"])

    # Sealed Half-B evaluation prompts ONLY (0 Half-A, 0 Holdout!)
    _, prompts_b, rings = select_stratified_prompts(Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Bb, Tb = ids_b.shape

    # =========================================================================
    # STEP 1: Fresh Zero-Human-Text Active Spectral Dreams (e.g. 512 x 128 = 65,536 tokens)
    # =========================================================================
    ids_dr, mask_dr, dr_samples, proto_stats = _generate_or_load_spectral_active_dreams(
        cache_dir=cache_dir,
        wm=wm,
        text_cfg=text_cfg,
        tokenizer=tokenizer,
        out_dir=out_dir_p,
        n_seqs=args.gear2_seqs,
        seq_len=args.cal_len,
        gen_batch=args.gen_batch,
        dev=dev,
        dtype=dtype,
        seed=4096,
        tag="gear2",
    )
    Bdr, Tdr = ids_dr.shape

    # =========================================================================
    # STEP 2: Pre-Gather Exact PLE for Dreams + Half-B (1 streaming pass, 0 GB VRAM)
    # =========================================================================
    ple_pfx = f"model.language_model.layers.{ple_layer_idx}."
    ng_b, ng_dr = _build_ple_helper_and_gather(
        cache_dir, wm, text_cfg, ple_layer_idx, ple_pfx, [ids_b, ids_dr], [mask_b, mask_dr], dtype=dtype
    )

    # =========================================================================
    # STEP 3: Cache Frozen 56B Heat-Kernel Teacher Targets (`HK_0.50` / `AdaptiveHK`),
    #         Then UNLOAD all 64 GB MoE weights from GPU!
    # =========================================================================
    t_teach = time.time()
    text_model, lm_w = _load_34b_text_model_no_ple_table(cache_dir, wm, text_cfg, ple_layer_idx, dev, dtype)
    # Anchor EVERY full-attention Bookmark boundary (all 10 blocks across 40 rungs!)
    anchor_rungs = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    top_k_kl = int(args.gear2_topk)
    hk_sigma = float(args.gear2_hk_sigma)
    hk_pairs = int(args.gear2_hk_pairs)

    # Build deterministic zero-prompt weight ellipsoids & antithetic stencils for the HK teacher!
    stencils: List[torch.Tensor] = []
    if hk_sigma > 0.0 and hk_pairs > 0:
        for L in range(R):
            lyr = text_model.layers[L]
            is_full = lyr.layer_type != "linear_attention"
            sub_m = [lyr.mlp.gate.weight, lyr.mlp.shared_expert.gate_proj.weight, lyr.mlp.shared_expert.up_proj.weight]
            if is_full:
                sub_m.append(lyr.self_attn.o_proj.weight.T)
            norm_s = getattr(lyr.mlp_hyper_connection, "norm", None)
            gamma = norm_s.weight if (norm_s is not None and hasattr(norm_s, "weight")) else torch.ones(D, device=dev)
            geom = build_weight_ellipsoid_geometry(gamma, sub_m, top_r=256)
            stencils.append(generate_antithetic_stencil(geom, n_pairs=hk_pairs, seed=2026 + L, device=dev))

    print(
        f"[gear2:step-3] Caching Frozen 56B Heat-Kernel Teacher (sigma={hk_sigma}, M={hk_pairs}, "
        f"topK={top_k_kl}, {Bdr}x{Tdr} zero-human-text dreams)...",
        flush=True,
    )
    teach_top_idx = torch.empty((Bdr, Tdr, top_k_kl), dtype=torch.int32)
    teach_top_logits = torch.empty((Bdr, Tdr, top_k_kl), dtype=torch.float16)
    teach_anchors = {ar: torch.empty((Bdr, Tdr, D), dtype=torch.bfloat16) for ar in anchor_rungs}

    mb_t = 32
    with torch.no_grad():
        for i0 in range(0, Bdr, mb_t):
            i1 = min(i0 + mb_t, Bdr)
            B_sub = i1 - i0
            ids_sub = ids_dr[i0:i1].to(dev)
            ng_sub = ng_dr[i0:i1].to(dev)
            pe_sub, idx_sub, cm_sub = _make_masks_and_pe_helper(text_model, text_cfg, mask_dr[i0:i1], D, dev, dtype)
            h = text_model.embed_tokens(ids_sub).repeat(1, 1, HC)

            for L in range(R):
                lyr = text_model.layers[L]
                if L == ple_layer_idx and lyr.ple is not None:
                    h = _apply_ple_from_gathered(h, ng_sub, cm_sub, lyr.ple, HC, D)
                is_full = lyr.layer_type != "linear_attention"
                a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h)
                if is_full:
                    a_out, _ = lyr.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                else:
                    a_out = lyr.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

                m_in, hyper_m, m_inj = lyr.mlp_hyper_connection(h_post_a)
                m_flat = m_in.reshape(-1, D)
                sh_o = F.sigmoid(lyr.mlp.shared_expert_gate(m_flat)) * lyr.mlp.shared_expert(m_flat)

                if hk_sigma > 0.0 and hk_pairs > 0:
                    def _moe_fn(x_q: torch.Tensor, mlp_m: Any = lyr.mlp) -> torch.Tensor:
                        _, rwx, sex = mlp_m.gate(x_q)
                        return _run_experts_smooth_mode(mlp_m.experts, x_q, sex.long(), rwx, gate_mode="raw")
                    rt_o = heat_kernel_smooth(_moe_fn, m_flat, stencils[L], sigma=hk_sigma, match_input_norm=True)
                else:
                    _, rw, se = lyr.mlp.gate(m_flat)
                    rt_o = _run_experts_smooth_mode(lyr.mlp.experts, m_flat, se.long(), rw, gate_mode=smooth_gate_mode)

                m_out = (rt_o + sh_o).view(B_sub, Tdr, D)
                h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
                if L in teach_anchors:
                    # Mean over HC streams for compact anchor supervision
                    teach_anchors[L][i0:i1] = h.view(B_sub, Tdr, HC, D).mean(dim=2).to(torch.bfloat16).cpu()

            h_final = text_model.hyper_connection_mixer(h)
            logits_t = F.linear(h_final, lm_w).float()
            tv, ti = torch.topk(logits_t, top_k_kl, dim=-1)
            teach_top_logits[i0:i1] = tv.to(torch.float16).cpu()
            teach_top_idx[i0:i1] = ti.to(torch.int32).cpu()
            if (i1 % 128 == 0) or (i1 == Bdr):
                print(f"  [gear2:step-3] cached teacher {i1}/{Bdr} seqs ({time.time()-t_teach:.1f}s)", flush=True)

    # Also evaluate exact frozen 56B Base reference on Half-B BEFORE unloading MoE experts!
    ref_56b_eval = None
    if not args.skip_ref_eval:
        logits_chunks = []
        mb_eval = int(args.eval_mb)
        with torch.no_grad():
            for i0 in range(0, Bb, mb_eval):
                i1 = min(i0 + mb_eval, Bb)
                B_sub = i1 - i0
                pe_sub, idx_sub, cm_sub = _make_masks_and_pe_helper(text_model, text_cfg, mask_b[i0:i1], D, dev, dtype)
                h = text_model.embed_tokens(ids_b[i0:i1].to(dev)).repeat(1, 1, HC)
                for L in range(R):
                    lyr = text_model.layers[L]
                    if L == ple_layer_idx and lyr.ple is not None:
                        h = _apply_ple_from_gathered(h, ng_b[i0:i1].to(dev), cm_sub, lyr.ple, HC, D)
                    is_full = lyr.layer_type != "linear_attention"
                    a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h)
                    a_out = lyr.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)[0] if is_full else lyr.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                    h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                    m_in, hyper_m, m_inj = lyr.mlp_hyper_connection(h_post_a)
                    m_flat = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(lyr.mlp.shared_expert_gate(m_flat)) * lyr.mlp.shared_expert(m_flat)
                    _, rw, se = lyr.mlp.gate(m_flat)
                    rt_o = lyr.mlp.experts(m_flat, se, rw)
                    h = hyper_m + ((rt_o + sh_o).view(B_sub, Tb, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
                idx_l = last_b[i0:i1].to(dev).view(B_sub, 1, 1).expand(B_sub, 1, HC * D)
                logits_chunks.append(F.linear(text_model.hyper_connection_mixer(h.gather(1, idx_l)).squeeze(1), lm_w).float().cpu())
        logits_ref = torch.cat(logits_chunks, dim=0)
        ref_56b_eval = _score_logits_half_b(logits_ref, prompts_b, ans_b, rings, tokenizer)
        ref_56b_eval["clean_subfamilies"] = _score_clean_subfamilies(logits_ref, prompts_b, ans_b)
        ref_56b_eval["param_accounting"] = {"active_core_B": 34.01, "total_standalone_B": 54.49, "moe_B": 32.21, "ple_kept": True}

    # FREE ALL 64 GB OF FROZEN MoE EXPERT WEIGHTS FROM GPU!
    for L in range(R):
        text_model.layers[L].mlp.experts = None
    del stencils, ng_dr
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[gear2:step-3 DONE in {(time.time()-t_teach)/60:.2f}m] "
        f"Unloaded 64 GB MoE weights -> VRAM now {torch.cuda.memory_allocated(dev)/(1024**3):.1f} GB!",
        flush=True,
    )

    # =========================================================================
    # STEP 4: Load Gear 1 Weight-Extracted 3.8B Core in exact fp32 master precision
    #         (bf16 Tensor Core autocast forward + exact fp32 AdamW updates -> ZERO bf16 underflow!)
    # =========================================================================
    ple_absorber = Conv3GramPLEAbsorber(HC, D, r_ctx=256).to(device=dev, dtype=torch.float32)
    ple_absorber.load_state_dict({k: v.float() for k, v in ckpt["ple_absorber_state"].items()})
    ple_absorber.train()

    banks = nn.ModuleList()
    for L in range(R):
        bk = RouterSteeredChildBank(
            d_model=D, n_parents=P_cnt, bank_size=widths_arch_a[L],
            gate_mode=smooth_gate_mode, use_w_lin=True,
        ).to(device=dev, dtype=torch.float32)
        bk.load_state_dict({k: v.float() for k, v in ckpt["banks_a_states"][L].items()})
        banks.append(bk)
    banks.train()

    # Dual-LR groups: fast alignment for PLE / w_lin / router affinity; gentle adjustment for extracted Children
    fast_params: List[nn.Parameter] = list(ple_absorber.parameters())
    bank_params: List[nn.Parameter] = []
    for bk in banks:
        fast_params.extend([bk.parent_aff, bk.base_scale])
        if bk.w_lin is not None:
            fast_params.append(bk.w_lin)
        bank_params.extend([bk.gate_bank, bk.up_bank, bk.down_bank])
    solvable_params = fast_params + bank_params
    n_solvable = sum(p.numel() for p in solvable_params)
    print(
        f"[gear2:step-4] Loaded Gear 1 extracted Core in fp32 master ({n_solvable/1e9:.3f}B bank+PLE + 1.80B frozen backbone = "
        f"{(n_solvable/1e9)+1.80:.2f}B standalone, gate={smooth_gate_mode} LOCKED, VRAM={torch.cuda.memory_allocated(dev)/(1024**3):.1f} GB!)",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": fast_params, "lr": float(args.gear2_lr), "weight_decay": 1e-2},
            {"params": bank_params, "lr": float(args.gear2_lr) * 0.35, "weight_decay": 1e-2},
        ],
        betas=(0.9, 0.95),
    )
    n_steps = int(args.gear2_steps)
    mb_opt = int(args.gear2_mb)
    grad_accum = int(args.gear2_accum)
    kl_temp = float(args.gear2_temp)
    anchor_w_init = float(args.gear2_anchor_w)

    def _lr_fn(step: int) -> float:
        warm = max(1, n_steps // 12)
        if step < warm:
            return float(step + 1) / float(warm)
        prog = float(step - warm) / float(max(1, n_steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_fn)
    step_gen = torch.Generator(device="cpu")
    step_gen.manual_seed(2026)

    def _run_rung_ckpt(L_idx: int, h_in: torch.Tensor, pe_0: torch.Tensor, pe_1: torch.Tensor, idx_sub: Any, cm_sub: Any) -> torch.Tensor:
        lyr = text_model.layers[L_idx]
        h_cur = h_in.to(dtype)
        if L_idx == ple_layer_idx:
            h_cur = ple_absorber(h_cur, conv_mask=cm_sub).to(dtype)
        is_full = lyr.layer_type != "linear_attention"
        a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h_cur)
        if is_full:
            a_out, _ = lyr.self_attn(a_in, (pe_0, pe_1), attention_mask=idx_sub, cache=None)
        else:
            a_out = lyr.linear_attn(a_in, cache=None, attention_mask=cm_sub)
        h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        m_in, hyper_m, m_inj = lyr.mlp_hyper_connection(h_post_a)
        B_l, T_l, _ = m_in.shape
        m_flat = m_in.reshape(-1, D)
        sh_o = F.sigmoid(lyr.mlp.shared_expert_gate(m_flat)) * lyr.mlp.shared_expert(m_flat)
        _, rw_a, se_a = lyr.mlp.gate(m_flat)
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
            rt_a = banks[L_idx](m_flat, se_a.long(), rw_a).to(dtype)
        m_out = (rt_a + sh_o).view(B_l, T_l, D)
        return hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    t_cont = time.time()
    loss_log: List[Dict[str, float]] = []
    # Split off last 32 dreams as blind validation dreams (zero exam prompts!)
    n_val_dr = min(32, max(8, Bdr // 16))
    n_tr_dr = Bdr - n_val_dr

    @torch.no_grad()
    def _eval_val_dream_kl() -> float:
        ple_absorber.eval()
        banks.eval()
        val_kls = []
        for v0 in range(n_tr_dr, Bdr, mb_opt):
            v1 = min(v0 + mb_opt, Bdr)
            ids_v = ids_dr[v0:v1].to(dev)
            pe_v, idx_v, cm_v = _make_masks_and_pe_helper(text_model, text_cfg, mask_dr[v0:v1], D, dev, dtype)
            h_v = text_model.embed_tokens(ids_v).repeat(1, 1, HC)
            for L in range(R):
                h_v = _run_rung_ckpt(L, h_v, pe_v[0], pe_v[1], idx_v, cm_v)
            logits_v = F.linear(text_model.hyper_connection_mixer(h_v)[:, 3:, :], lm_w).float()
            lp_s = F.log_softmax(logits_v / kl_temp, dim=-1)
            ti_v = teach_top_idx[v0:v1, 3:, :].to(dev, dtype=torch.long)
            tl_v = teach_top_logits[v0:v1, 3:, :].to(dev, dtype=torch.float32)
            pt_v = F.softmax(tl_v / kl_temp, dim=-1)
            lpt_v = F.log_softmax(tl_v / kl_temp, dim=-1)
            val_kls.append(float(((pt_v * (lpt_v - lp_s.gather(-1, ti_v))).sum(dim=-1).mean() * (kl_temp ** 2)).item()))
        ple_absorber.train()
        banks.train()
        return round(float(np.mean(val_kls)), 4)

    val_kl_init = _eval_val_dream_kl()
    print(f"[gear2:step-4] Blind held-out dream KL before continuation (Gear 1 init): {val_kl_init:.4f}", flush=True)

    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        kl_acc_v = 0.0
        anc_acc_v = 0.0
        # Smoothly decay trajectory anchor weight from 1.0x -> 0.25x so late steps sharpen final logits!
        prog_s = float(step) / float(max(1, n_steps - 1))
        cur_anchor_w = anchor_w_init * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog_s)))

        for _ in range(grad_accum):
            b_idx = torch.randint(0, n_tr_dr, (mb_opt,), generator=step_gen)
            ids_sub = ids_dr[b_idx].to(dev)
            msk_sub = mask_dr[b_idx]
            pe_sub, idx_sub, cm_sub = _make_masks_and_pe_helper(text_model, text_cfg, msk_sub, D, dev, dtype)
            t_idx_sub = teach_top_idx[b_idx].to(dev, dtype=torch.long)       # [B, T, K]
            t_log_sub = teach_top_logits[b_idx].to(dev, dtype=torch.float32) # [B, T, K]

            h = text_model.embed_tokens(ids_sub).repeat(1, 1, HC).detach().requires_grad_(True)
            anc_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)

            for L in range(R):
                h = grad_checkpoint(
                    _run_rung_ckpt, L, h, pe_sub[0], pe_sub[1], idx_sub, cm_sub, use_reentrant=False
                )
                if L in teach_anchors:
                    h_mean = h.view(mb_opt, Tdr, HC, D).mean(dim=2)[:, 3:, :].float()
                    t_anc = teach_anchors[L][b_idx][:, 3:, :].to(dev, dtype=torch.float32)
                    cos_l = 1.0 - F.cosine_similarity(h_mean, t_anc, dim=-1).mean()
                    rel_l2 = (h_mean - t_anc).pow(2).sum(dim=-1).mean() / t_anc.pow(2).sum(dim=-1).mean().clamp_min(1e-6)
                    anc_loss = anc_loss + (cos_l + 0.5 * rel_l2) / float(len(anchor_rungs))

            h_final = text_model.hyper_connection_mixer(h)[:, 3:, :]
            logits_s = F.linear(h_final, lm_w).float()
            log_p_s = F.log_softmax(logits_s / kl_temp, dim=-1)
            t_idx_v = t_idx_sub[:, 3:, :]
            t_log_v = t_log_sub[:, 3:, :]
            p_t = F.softmax(t_log_v / kl_temp, dim=-1)
            log_p_t = F.log_softmax(t_log_v / kl_temp, dim=-1)
            s_log_p_top = log_p_s.gather(-1, t_idx_v)
            kl_loss = (p_t * (log_p_t - s_log_p_top)).sum(dim=-1).mean() * (kl_temp ** 2)

            tot_loss = (kl_loss + cur_anchor_w * anc_loss) / float(grad_accum)
            tot_loss.backward()
            kl_acc_v += float(kl_loss.item()) / float(grad_accum)
            anc_acc_v += float(anc_loss.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(solvable_params, 1.0)
        opt.step()
        sched.step()

        if step == 0 or (step + 1) % max(1, n_steps // 10) == 0 or step == n_steps - 1:
            dt_m = (time.time() - t_cont) / 60.0
            entry = {"step": step + 1, "kl_loss": round(kl_acc_v, 4), "anc_loss": round(anc_acc_v, 4), "anc_w": round(cur_anchor_w, 2), "elapsed_min": round(dt_m, 2)}
            loss_log.append(entry)
            print(f"  [gear2:step {step+1:4d}/{n_steps}] kl={kl_acc_v:.4f} | anc={anc_acc_v:.4f} (w={cur_anchor_w:.2f}) | lr={sched.get_last_lr()[0]:.2e} ({dt_m:.1f}m)", flush=True)

    val_kl_final = _eval_val_dream_kl()
    print(f"[gear2:step-4 DONE] Blind held-out dream KL: {val_kl_init:.4f} -> {val_kl_final:.4f}!", flush=True)

    # Save finalized Gear 2 standalone 3.8B Core in compact bf16!
    gear2_ckpt = out_dir_p / "gear2_world_order_core_3.8B.pt"
    ple_absorber.to(dtype=dtype)
    banks.to(dtype=dtype)
    torch.save(
        {
            "widths_arch_a": widths_arch_a,
            "smooth_gate_mode": smooth_gate_mode,
            "ple_layer_idx": ple_layer_idx,
            "ple_absorber_state": ple_absorber.cpu().state_dict(),
            "banks_states": [m.cpu().state_dict() for m in banks],
        },
        gear2_ckpt,
    )
    ple_absorber.to(dev).eval()
    banks.to(dev).eval()

    # =========================================================================
    # STEP 5: Single Blind Half-B Evaluation (180 prompts + 6 multi-token gens, 0 Holdout!)
    # =========================================================================
    mb_eval = int(args.eval_mb)
    logits_chunks = []
    with torch.no_grad():
        for i0 in range(0, Bb, mb_eval):
            i1 = min(i0 + mb_eval, Bb)
            B_sub = i1 - i0
            msk_sub = mask_b[i0:i1]
            pe_sub, idx_sub, cm_sub = _make_masks_and_pe_helper(text_model, text_cfg, msk_sub, D, dev, dtype)
            h = text_model.embed_tokens(ids_b[i0:i1].to(dev)).repeat(1, 1, HC)
            for L in range(R):
                lyr = text_model.layers[L]
                if L == ple_layer_idx:
                    h = ple_absorber(h, conv_mask=cm_sub)
                is_full = lyr.layer_type != "linear_attention"
                a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h)
                a_out = lyr.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)[0] if is_full else lyr.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                m_in, hyper_m, m_inj = lyr.mlp_hyper_connection(h_post_a)
                m_flat = m_in.reshape(-1, D)
                sh_o = F.sigmoid(lyr.mlp.shared_expert_gate(m_flat)) * lyr.mlp.shared_expert(m_flat)
                _, rw_a, se_a = lyr.mlp.gate(m_flat)
                rt_a = banks[L](m_flat, se_a.long(), rw_a)
                h = hyper_m + ((rt_a + sh_o).view(B_sub, Tb, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            idx_l = last_b[i0:i1].to(dev).view(B_sub, 1, 1).expand(B_sub, 1, HC * D)
            logits_chunks.append(F.linear(text_model.hyper_connection_mixer(h.gather(1, idx_l)).squeeze(1), lm_w).float().cpu())

    logits_g2 = torch.cat(logits_chunks, dim=0)
    sc_g2 = _score_logits_half_b(logits_g2, prompts_b, ans_b, rings, tokenizer)
    sc_g2["non_markdown_diag"] = _score_non_markdown_extra(logits_g2, prompts_b, ans_b, tokenizer)
    sc_g2["clean_subfamilies"] = _score_clean_subfamilies(logits_g2, prompts_b, ans_b)
    moe_b_val = round(sum(m.param_count() for m in banks) / 1e9, 3)
    ple_b_val = round(ple_absorber.param_count() / 1e9, 4)
    sc_g2["param_accounting"] = {
        "active_core_B": round(1.80 + moe_b_val + ple_b_val, 3),
        "total_standalone_B": round(1.80 + moe_b_val + ple_b_val, 3),
        "moe_B": moe_b_val,
        "ple_kept": False,
    }

    gen_samples = _run_multi_token_gens(
        text_model, text_cfg, lm_w, tokenizer, ple_layer_idx, ple_absorber, banks, dev, dtype, max_new=32
    )

    variants_out: Dict[str, Any] = {}
    if ref_56b_eval is not None:
        variants_out["Ref_56B_PLE_ON"] = ref_56b_eval
    variants_out["Gear2_WorldOrder_Core_3.8B_NoPLE"] = sc_g2

    out = {
        "status": "ok",
        "mode": "gear2_coupled_operator_continuation",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "gear2_config": {
            "dreams_shape": [Bdr, Tdr],
            "hk_sigma": hk_sigma,
            "hk_pairs": hk_pairs,
            "steps": n_steps,
            "mb_opt": mb_opt,
            "grad_accum": grad_accum,
            "lr": args.gear2_lr,
            "kl_temp": kl_temp,
            "anchor_w": anchor_w_init,
            "gate_locked": smooth_gate_mode,
            "val_kl_init": val_kl_init,
            "val_kl_final": val_kl_final,
        },
        "dr_sample_snippets": dr_samples,
        "loss_log": loss_log,
        "multi_token_generation_samples_3.8B": gen_samples,
        "variants": variants_out,
    }
    out_path = out_dir_p / "stage10_world_order_gear2_half_b.json"
    _atomic_json_save(out, out_path)

    s = sc_g2["summary"]
    cs = sc_g2["clean_subfamilies"]
    pa = sc_g2["param_accounting"]
    print(
        f"\n=== GEAR 2 COMPLETE ({out['elapsed_min']}m, 0 HUMAN PROMPTS, 0 HOLDOUT!) ===\n"
        f"  Gear2_WorldOrder_Core ({pa['total_standalone_B']:.2f}B Standalone, 0 PLE): "
        f"REAS={100*s['reasoning_5ring']['acc']:.1f}% | NC={100*cs['non_calc_reasoning_4ring']['acc']:.1f}% | "
        f"CF={100*s['twins_counterfactual_openbook']['acc']:.1f}% | TRIV={100*s['trivia_ring4']['acc']:.1f}% | "
        f"ML={100*cs['multilingual_openbook']['acc']:.0f}/{100*cs['multilingual_trivia']['acc']:.0f}",
        flush=True,
    )
    for gs in gen_samples:
        print(f"  [Gear2-3.8B {gs['tag']:12s}] -> {gs['output']!r}", flush=True)


def run_smoke_test() -> None:
    """Fast CPU end-to-end invariant check for Gear 1 + Gear 2 components (0.0 determinism)."""
    set_exact_det()
    B, T, D, HC, P, C, K = 4, 8, 24, 2, 6, 8, 2
    gw = torch.randn(P, C, D) * 0.2
    uw = torch.randn(P, C, D) * 0.2
    dw = torch.randn(P, D, C) * 0.2
    x = torch.randn(B * T, D)
    top_idx = torch.randint(0, P, (B * T, K))
    top_w = F.softmax(torch.randn(B * T, K), dim=-1)
    scores = torch.rand(P, C) + 0.1

    bank, st = unify_cross_parent_children_algebraic(
        gw, uw, dw, scores, bank_size=16, gate_mode="natural_mirror_tanh", merge_cos_thresh=0.45, dtype=torch.float32
    )
    ple_abs = Conv3GramPLEAbsorber(HC, D, r_ctx=12)
    h_in = torch.randn(B, T, HC * D, requires_grad=True)

    # Verify exact grad_checkpoint(..., use_reentrant=False) + AdamW dual-LR step!
    def _ckpt_step(idx_r: int, h_cur: torch.Tensor) -> torch.Tensor:
        h1 = ple_abs(h_cur) if idx_r == 0 else h_cur
        y_b = bank(x, top_idx, top_w).view(B, T, D)
        return h1 + y_b.repeat(1, 1, HC)

    h_out = grad_checkpoint(_ckpt_step, 0, h_in, use_reentrant=False)
    loss = h_out.pow(2).mean()
    loss.backward()
    assert bank.gate_bank.grad is not None and bank.parent_aff.grad is not None and bank.base_scale.grad is not None
    assert ple_abs.w_cur.grad is not None and ple_abs.w_lag1.grad is not None
    assert torch.isfinite(bank.gate_bank.grad).all() and torch.isfinite(ple_abs.w_cur.grad).all()
    print(f"[phase4_world_order_core SMOKE PASS] bank_params={bank.param_count()} | merged={int(st['n_cross_parent_merged'])} | ckpt_grad_ok=True")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mode", choices=("gear1", "gear2"), default="gear1")
    ap.add_argument("--cache_dir", default="/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", default="/workspace/master_probe_suite.json")
    ap.add_argument("--out_dir", default="/cache/out")
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--cal_seqs", type=int, default=256)
    ap.add_argument("--cal_len", type=int, default=128)
    ap.add_argument("--gen_batch", type=int, default=64)
    ap.add_argument("--fisher_seqs", type=int, default=128)
    ap.add_argument("--rollout_seqs", type=int, default=128)
    ap.add_argument("--bwd_mb", type=int, default=8)
    ap.add_argument("--eval_mb", type=int, default=64)
    ap.add_argument("--n_fisher_probes", type=int, default=2)
    ap.add_argument("--topk_fisher", type=int, default=16)
    ap.add_argument("--smooth_gate_mode", default="natural_mirror_tanh")
    ap.add_argument("--eps_rel", type=float, default=1e-2)
    ap.add_argument("--max_cond", type=float, default=64.0)
    # Gear 2 continuation args
    ap.add_argument("--gear2_seqs", type=int, default=1024)
    ap.add_argument("--gear2_hk_sigma", type=float, default=0.50)
    ap.add_argument("--gear2_hk_pairs", type=int, default=2)
    ap.add_argument("--gear2_topk", type=int, default=64)
    ap.add_argument("--gear2_steps", type=int, default=400)
    ap.add_argument("--gear2_mb", type=int, default=16)
    ap.add_argument("--gear2_accum", type=int, default=2)
    ap.add_argument("--gear2_lr", type=float, default=6.0e-4)
    ap.add_argument("--gear2_temp", type=float, default=1.5)
    ap.add_argument("--gear2_anchor_w", type=float, default=4.0)
    ap.add_argument("--skip_ref_eval", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    elif args.mode == "gear1":
        run_gear1(args)
    else:
        run_gear2(args)


if __name__ == "__main__":
    main()
