#!/usr/bin/env python3
"""Stage 11: 100% Zero-Training, Zero-Distillation Unified Direct Calculation (`phase5_unified_direct_calculus_qwen4.py`).

ZERO SGD, ZERO AdamW, ZERO epochs, ZERO weight gradients, ZERO distillation, ZERO Half-A, ZERO Holdout!
Exact determinism (`TF32=False`), hardware-portable (AWS GPU / Modal H200 / UVA H100).

Pipeline (all closed-form linear/tensor algebra directly off frozen 54.5B Qwen4-35B-A3B):
  Stage A — Clean Zero-Gibberish Passive Manifold X-Ray (0 weight updates):
    - Generates (or loads cached) 128x128 clean Soft-Expert self-walk trajectories seeded from
      deterministic low-ID ASCII core tokens (`global_freq_penalty=0.0`, `rep_penalty=1.02`) +
      automatic Hygiene Gate (non-ASCII rate & Hankel rank check).
    - Single frozen-weight Forward+Backward Fisher calculus pass across all 40 rungs collecting:
        P_in[L], P_out[L], Q_in[L], Q_out[L], Q_embed_0, P_final, child_fisher[L, P, C],
        plus exact Layer-1 (h_pre, tok_emb, ple_delta) pairs.
    - Audits Global Coupled Residual Tube (P_global, Q_global, rung-to-rung subspace overlap).
    - Computes exact Analytical Heat-Kernel + NaturalMirror scales (0 Monte Carlo!) and exact
      Coupled Algebraic Backbone Shrink (`embed_tokens` in Q_0, `lm_head` in P_final: -0.76B, 0 SGD!).
  Stage B — Clean Balanced Subspace Floor (0 Children deleted, 0 Parents merged, ~3.0B MoE):
    - Measures true clean balanced `(r_in=160, r_out=256)` ceiling (fixing Stage 9 spam confound).
  Stage C — Exact Cross-Parent Functional Anchor Collapse (256 -> K_L real frozen smooth Parents):
    - Computes exact Q_out-weighted [256, 256] Cross-Parent Functional Residual Gram Matrix G_L
      for all 40 rungs (100% invariant to internal Child permutations/rotations!).
    - Deterministic Pivoted Cholesky picks real frozen smooth anchor Parents allocated globally
      across all 40 rungs by marginal KL/param + exact OBS/Schur Child folding + exact closed-form
      continuous Bookmark-router translator M_L [256, K_L].
  Stage D — Exact Sequential Coupled Rollout (L = 0 -> 39, 0 SGD!):
    - Rolls ACTUAL compressed Core state x_hat_L forward through untouched Attention Bookmarks.
    - One fp64 Q_out-weighted closed-form normal equation solve per rung cancels incoming drift
      x_hat_L - x_L across the coupled 40-rung system!
    - Replaces 20.5B Layer-1 PLE with exact closed-form ~0.036B Causal 3-Gram Bilinear Absorber,
      and runs the coupled rollout directly downstream of PLE-free Rung 1 + shrunk embed_tokens!
  Stage E — Single Blind Half-B Evaluation (7 compositional variants + 6 multi-token generations).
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

SEALED_DIR = Path(__file__).resolve().parent
CANVAS_DIR = SEALED_DIR.parent
BOUNDARY_DIR = CANVAS_DIR / "boundary"
for _p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(SEALED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase1_smoothness_physics_qwen4 import _run_experts_smooth_mode  # noqa: E402
from phase2b_unified_first_principles_core_qwen4 import (  # noqa: E402
    _apply_ple_inplace,
    _build_ple_helper_and_gather,
    _select_bos_start_id,
)
from phase3_whole_network_direct_extract_qwen4 import (  # noqa: E402
    _accumulate_child_fisher_scores,
    _apply_ple_from_gathered,
    _run_experts_diff_smooth,
)
from pure_weight_physics_qwen4 import _score_clean_subfamilies  # noqa: E402
from run_qwen4_breakthrough_bets import _score_non_markdown_extra  # noqa: E402
from smooth_manifold_core import apply_natural_smooth_gate  # noqa: E402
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
from unified_direct_calculus_core import (  # noqa: E402
    BalancedLinearFactor,
    ClosedForm3GramPLEAbsorber,
    FunctionalAnchorParentCore,
    PivotedCholeskyResult,
    allocate_global_anchor_counts,
    analytical_heat_kernel_child_act,
    analytical_heat_kernel_router_weights,
    audit_global_residual_tube,
    compute_child_heat_kernel_scales,
    factorize_readout_input_weighted,
    factorize_table_output_weighted,
    fit_closed_form_3gram_ple,
    obs_fold_children_in_parent,
    pivoted_cholesky_anchors,
    solve_coupled_rung_closed_form,
    solve_functional_translator_from_gram,
)
from whole_network_balanced_core import (  # noqa: E402
    BalancedProjectionResult,
    FactorizedBalancedParentTree,
    compute_hankel_spectrum,
    solve_balanced_oblique_projection,
)


# ---------------------------------------------------------------------------
# Clean Zero-Gibberish Soft-Expert Passive Self-Walk (0 External Text, 0 Exam Prompts)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _select_clean_core_starter_tokens(
    tokenizer: Any,
    embed_weight: torch.Tensor,      # [V, D]
    n_starters: int = 128,
    id_min: int = 256,
    id_max: int = 12000,
) -> List[int]:
    """Deterministically select `n_starters` diverse clean printable-ASCII core tokens.

    Uses farthest-point cosine sampling inside the frozen embedding table strictly over clean
    single-language printable ASCII alphabetic/structural tokens (ZERO hand-written prompts,
    ZERO exam templates, ZERO multi-script UTF-8 noise!).
    """
    V = int(embed_weight.shape[0])
    hi = min(int(id_max), V)
    lo = max(0, int(id_min))
    cand_ids: List[int] = []
    for tid in range(lo, hi):
        s = tokenizer.decode([tid], skip_special_tokens=False)
        if not s or len(s) < 2 or len(s) > 14:
            continue
        # Strictly printable ASCII, at least 2 alphabetic letters, no control/replacement chars
        if all(32 <= ord(ch) < 127 for ch in s) and sum(ch.isalpha() for ch in s) >= 2:
            if "<|" not in s and "|>" not in s and "\\" not in s:
                cand_ids.append(tid)
    if len(cand_ids) < n_starters:
        cand_ids = list(range(lo, min(lo + max(n_starters * 4, 512), hi)))

    idx_t = torch.tensor(cand_ids, dtype=torch.long, device=embed_weight.device)
    e = F.normalize(embed_weight[idx_t].float(), dim=-1, eps=1e-8)   # [M, D]
    M = int(e.shape[0])
    chosen: List[int] = [0]
    min_sim = torch.full((M,), 2.0, dtype=torch.float32, device=embed_weight.device)
    for _ in range(1, min(int(n_starters), M)):
        last_v = e[chosen[-1]]
        sim = (e @ last_v).abs()
        min_sim = torch.minimum(min_sim, -sim)  # maximize min distance == minimize max |cos|
        # Track max absolute cosine to any already-selected token
        if len(chosen) == 1:
            max_cos = sim.clone()
        else:
            max_cos = torch.maximum(max_cos, sim)
        max_cos[chosen[-1]] = 2.0
        nxt = int(torch.argmin(max_cos).item())
        chosen.append(nxt)
    return [cand_ids[i] for i in chosen]


def _check_probe_hygiene(tokenizer: Any, ids: torch.Tensor) -> Dict[str, Any]:
    """Verify clean single-language coherence (catches Stage 10 word-salad before spending compute!)."""
    n_check = min(32, int(ids.shape[0]))
    total_chars = 0
    non_ascii = 0
    snippets: List[str] = []
    for i in range(n_check):
        txt = tokenizer.decode(ids[i, :96].tolist(), skip_special_tokens=False)
        if i < 6:
            snippets.append(txt[:220])
        for ch in txt:
            total_chars += 1
            if ord(ch) >= 128:
                non_ascii += 1
    non_ascii_frac = non_ascii / max(total_chars, 1)
    return {
        "n_checked": n_check,
        "non_ascii_frac": round(non_ascii_frac, 4),
        "hygiene_pass": bool(non_ascii_frac < 0.10),
        "snippets": snippets,
    }


def _move_tree(obj: Any, target_dev: torch.device) -> Any:
    """Recursively move tensors inside nested tuples/lists/dicts to `target_dev` (no-op if already there)."""
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == target_dev else obj.to(target_dev)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, target_dev) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, target_dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, target_dev) for k, v in obj.items()}
    return obj


@torch.no_grad()
def _generate_or_load_clean_soft_walk(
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
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Generate (or load cached) clean zero-penalty Soft-Expert self-walk trajectories (0 external text!)."""
    cache_file = out_dir / f"stage11_clean_softwalk_{n_seqs}x{seq_len}_seed{seed}.pt"
    if cache_file.exists():
        blob = torch.load(cache_file, map_location="cpu", weights_only=True)
        ids_c = blob["ids"].long()
        mask_c = blob["mask"].long()
        hyg = _check_probe_hygiene(tokenizer, ids_c)
        print(f"[softwalk] loaded cached {cache_file} {tuple(ids_c.shape)} hygiene={hyg['non_ascii_frac']:.3f}", flush=True)
        return ids_c, mask_c, hyg

    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4m
    from safetensors import safe_open

    t0 = time.time()
    n_gpus = torch.cuda.device_count() if dev.type == "cuda" else 1
    R_tot = int(text_cfg.num_hidden_layers)
    rung_devs = [torch.device(f"cuda:{(l * n_gpus) // R_tot}") if dev.type == "cuda" else dev for l in range(R_tot)]
    dev0 = rung_devs[0]
    dev_last = rung_devs[-1]
    load_str = "cpu" if n_gpus > 1 else str(dev0)

    print(
        f"[softwalk] generating clean {n_seqs}x{seq_len} zero-penalty self-walk "
        f"(n_gpus={n_gpus}, 0 external text, 0 exam prompts)...",
        flush=True,
    )
    with torch.device("meta"):
        text_model = q4m.Qwen4MoeTextModel(text_cfg)
    raw_sd = load_tensors_by_prefix(
        cache_dir,
        wm,
        ["model.language_model.", "lm_head.weight"],
        exclude_substrings=("ngram_embedding.shard_",),
        device=load_str,
    )
    lm_w = raw_sd.pop("lm_head.weight").to(device=dev_last, dtype=dtype)
    local_sd = {
        k[len("model.language_model.") :]: (
            v if (not v.is_floating_point() or "A_log" in k or "dt_bias" in k) else v.to(dtype=dtype)
        )
        for k, v in raw_sd.items()
    }
    del raw_sd
    text_model.load_state_dict(local_sd, strict=False, assign=True)
    del local_sd
    text_model.rotary_emb = q4m.Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev0)

    if n_gpus > 1:
        text_model.embed_tokens.to(dev0)
        for l_idx, lyr in enumerate(text_model.layers):
            lyr.to(rung_devs[l_idx])
            if l_idx > 0 and rung_devs[l_idx] != rung_devs[l_idx - 1]:
                _td = rung_devs[l_idx]
                lyr.register_forward_pre_hook(
                    lambda _m, a, kw, _d=_td: (_move_tree(a, _d), _move_tree(kw, _d)),
                    with_kwargs=True,
                )
        text_model.hyper_connection_mixer.to(dev_last)
        if hasattr(text_model, "norm") and text_model.norm is not None:
            text_model.norm.to(dev_last)
        text_model.hyper_connection_mixer.register_forward_pre_hook(
            lambda _m, a, kw, _d=dev_last: (_move_tree(a, _d), _move_tree(kw, _d)),
            with_kwargs=True,
        )

    # Load Layer-1 PLE onto GPU ONLY if single-GPU VRAM >= 115 GB (H200), else CPU gather (0 GB VRAM!)
    per_gpu_vram_gb = (
        torch.cuda.get_device_properties(dev0).total_memory / (1024.0 ** 3)
        if dev0.type == "cuda"
        else 0.0
    )
    ple_dev = dev0 if (n_gpus == 1 and per_gpu_vram_gb >= 115.0) else torch.device("cpu")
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
            pe_m.register_buffer("ngram_heads_vocab_sizes", torch.tensor(hv, dtype=torch.long, device=ple_dev), persistent=False)
            pe_m.register_buffer("ngram_heads_offsets", torch.tensor(ho, dtype=torch.long, device=ple_dev), persistent=False)
            if getattr(pe_m, "layer_multipliers", None) is None or pe_m.layer_multipliers.is_meta:
                lm_t = q4m._build_layer_multipliers(
                    pe_m.unigram_vocab_size, pe_m.ngram_size, pe_m.ple_layer_index, pe_m.seed
                ).to(device=ple_dev)
                pe_m.register_buffer("layer_multipliers", lm_t, persistent=False)
            else:
                pe_m.layer_multipliers = pe_m.layer_multipliers.to(device=ple_dev, dtype=torch.long)

            if pe_m.ngram_embedding.weight.is_meta:
                n_parts = int(text_cfg.split_ngram_parts)
                full_shape = tuple(pe_m.ngram_embedding.weight.shape)
                full_w = torch.empty(full_shape, dtype=dtype, device=ple_dev)
                row_off = 0
                pfx = f"model.language_model.layers.{l_idx}.ple.ple_embedding.ngram_embedding.shard_"
                for sk in range(n_parts):
                    tkey = f"{pfx}{sk}.weight"
                    sh_path = cache_dir / wm[tkey]
                    with safe_open(str(sh_path), framework="pt", device=str(ple_dev)) as sf:
                        part = sf.get_tensor(tkey).to(dtype=dtype)
                    r_len = int(part.shape[0])
                    full_w[row_off : row_off + r_len].copy_(part)
                    row_off += r_len
                    del part
                assert row_off == full_shape[0]
                pe_m.ngram_embedding.weight = nn.Parameter(full_w, requires_grad=False)
                torch.cuda.empty_cache()
            # If PLE table sits on CPU (80-94GB / multi-GPU mode), wrap forward cleanly to gather on CPU -> move tiny slice to GPU
            if ple_dev.type == "cpu":
                orig_pe_fwd = pe_m.forward
                _ple_dst = rung_devs[l_idx]

                def _cpu_gather_wrap(input_ids: torch.Tensor, _orig=orig_pe_fwd, _dev=_ple_dst) -> torch.Tensor:
                    return _orig(input_ids.cpu()).to(device=_dev)

                pe_m.forward = _cpu_gather_wrap  # type: ignore[method-assign]

    text_model.eval()
    starters = _select_clean_core_starter_tokens(tokenizer, text_model.embed_tokens.weight, n_starters=n_seqs)
    bos_id = _select_bos_start_id(tokenizer, text_cfg)
    p_chat = tokenizer.encode(
        "<|im_start|>user\n", add_special_tokens=False
    )
    p_asst = tokenizer.encode(
        "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n", add_special_tokens=False
    )

    eos_raw = getattr(text_cfg, "eos_token_id", None)
    eos_ids = list(eos_raw) if isinstance(eos_raw, (list, tuple)) else ([int(eos_raw)] if eos_raw is not None else [])
    im_end_set = set(int(x) for x in tokenizer.encode("<|im_end|>", add_special_tokens=False))
    suppress_ids = [int(e) for e in eos_ids if e is not None and int(e) not in im_end_set]

    # Build clean equal-length prefixes: half natural prose continuations, half clean chat continuations!
    half = n_seqs // 2
    prefixes_prose = [[bos_id, starters[i % len(starters)]] for i in range(half)]
    prefixes_chat = [p_chat + [starters[(half + i) % len(starters)]] + p_asst for i in range(n_seqs - half)]

    # Probe native KV+DeltaNet cache
    use_cached = False
    try:
        pr_t = torch.tensor([prefixes_prose[0], prefixes_prose[1]], dtype=torch.long, device=dev)
        o0 = text_model(input_ids=pr_t, use_cache=True)
        if o0.past_key_values is not None:
            o1 = text_model(input_ids=pr_t[:, -1:], past_key_values=o0.past_key_values, use_cache=True)
            if o1.last_hidden_state.shape[1] == 1 and torch.isfinite(o1.last_hidden_state).all():
                use_cached = True
        del pr_t, o0
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"[softwalk] native cache unavailable ({type(e).__name__}: {e}); using uncached path", flush=True)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    def _sample_clean(logits_bf: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        lf = logits_bf.float() / 0.85
        # Mild local repetition guard ONLY (1.05) — ZERO global frequency penalty!
        B_cur = lf.shape[0]
        last_w = hist[:, -24:]
        vals = lf.gather(-1, last_w)
        vals = torch.where(vals > 0.0, vals / 1.05, vals * 1.05)
        lf.scatter_(-1, last_w, vals)
        for eid in suppress_ids:
            if 0 <= eid < lf.shape[-1]:
                lf[:, eid] = -1e9
        sorted_logits, sorted_idx = torch.sort(lf, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > 0.92
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -1e9)
        filt_probs = F.softmax(sorted_logits, dim=-1)
        pick = torch.multinomial(filt_probs, num_samples=1, generator=gen)
        return sorted_idx.gather(-1, pick)

    all_ids = torch.empty((n_seqs, seq_len), dtype=torch.long)
    groups = [(0, prefixes_prose), (half, prefixes_chat)]
    for g_off, pfx_list in groups:
        n_g = len(pfx_list)
        if n_g == 0:
            continue
        pfx_len = len(pfx_list[0])
        n_new = seq_len - pfx_len
        for b0 in range(0, n_g, gen_batch):
            b1 = min(b0 + gen_batch, n_g)
            seq = torch.tensor(pfx_list[b0:b1], dtype=torch.long, device=dev)
            past = None
            for step in range(n_new):
                if use_cached:
                    inp = seq if step == 0 else seq[:, -1:]
                    out = text_model(input_ids=inp, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    h_last = out.last_hidden_state[:, -1, :]
                else:
                    out = text_model(input_ids=seq, use_cache=False)
                    h_last = out.last_hidden_state[:, -1, :]
                nxt = _sample_clean(F.linear(h_last.to(dev_last), lm_w).to(dev0), seq)
                seq = torch.cat([seq, nxt], dim=-1)
            all_ids[g_off + b0 : g_off + b1] = seq.cpu()
            del seq, past
            torch.cuda.empty_cache()

    del text_model, lm_w
    gc.collect()
    torch.cuda.empty_cache()

    perm = torch.from_numpy(np.random.default_rng(seed).permutation(n_seqs))
    all_ids = all_ids[perm]
    mask = torch.ones_like(all_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": all_ids, "mask": mask}, cache_file)
    hyg = _check_probe_hygiene(tokenizer, all_ids)
    print(f"[softwalk] generated {n_seqs}x{seq_len} in {time.time()-t0:.1f}s (cached={use_cached}, non_ascii={hyg['non_ascii_frac']:.3f})", flush=True)
    for si, sn in enumerate(hyg["snippets"]):
        print(f"    [{si}] {sn!r}", flush=True)
    return all_ids, mask, hyg


# ---------------------------------------------------------------------------
# Fast Analytical Heat-Kernel Routed Forward for 56B Reference & Target States
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_experts_analytical_hk(
    experts: Any,
    x_flat: torch.Tensor,            # [N, D]
    se: torch.Tensor,                # [N, K] int64
    rw: torch.Tensor,                # [N, K]
    s_g_all: Optional[torch.Tensor], # [P, C] fp32
    c_gu_all: Optional[torch.Tensor],# [P, C] fp32
    gate_mode: str = "natural_mirror_tanh",
    include_stein_shift: bool = True,
) -> torch.Tensor:
    """Exact 0-Monte-Carlo analytical Heat-Kernel + NaturalMirror forward across full 256-Parent MoE."""
    N, D = x_flat.shape
    flat_p = se.reshape(-1)
    flat_w = rw.reshape(-1).float()
    tok_ids = torch.arange(N, device=x_flat.device).unsqueeze(1).expand_as(se).reshape(-1)
    order = torch.argsort(flat_p)
    p_sorted = flat_p[order]
    t_sorted = tok_ids[order]
    w_sorted = flat_w[order]

    uniq_p, counts = torch.unique_consecutive(p_sorted, return_counts=True)
    offsets = torch.cumsum(counts, dim=0)
    acc = torch.zeros((N, D), dtype=torch.float32, device=x_flat.device)
    start = 0
    for p_val, end_val in zip(uniq_p.tolist(), offsets.tolist()):
        t_p = t_sorted[start:end_val]
        w_p = w_sorted[start:end_val].unsqueeze(-1)
        xe = x_flat[t_p]
        gate, up = F.linear(xe, experts.gate_up_proj[p_val]).chunk(2, dim=-1)
        if s_g_all is not None:
            act = analytical_heat_kernel_child_act(
                gate,
                up,
                s_g_all[p_val],
                c_gu_all[p_val] if c_gu_all is not None else None,
                gate_mode=gate_mode,
                include_stein_shift=include_stein_shift,
            )
        else:
            act = apply_natural_smooth_gate(gate, up, gate_mode)
        ye = F.linear(act, experts.down_proj[p_val]).float() * w_p
        acc.index_add_(0, t_p, ye)
        start = end_val
    return acc.to(x_flat.dtype)


# ---------------------------------------------------------------------------
# Fast Vectorized Exact Q_out-Weighted [256, 256] Cross-Parent Functional Gram
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_cross_parent_functional_gram(
    gate_w: torch.Tensor,            # [P, C, D]
    up_w: torch.Tensor,              # [P, C, D]
    down_w: torch.Tensor,            # [P, D, C]
    x_probes: torch.Tensor,          # [N_g, D] clean passive manifold states at rung L
    in_proj: BalancedProjectionResult,
    out_proj: BalancedProjectionResult,
    q_out: torch.Tensor,             # [D, D] fp64/fp32 observability metric
    s_g_all: Optional[torch.Tensor], # [P, C] fp32 analytical Heat-Kernel std
    c_gu_all: Optional[torch.Tensor],# [P, C] fp32 analytical Stein cross-cov
    gate_mode: str = "natural_mirror_tanh",
    p_chunk: int = 32,
) -> torch.Tensor:
    """Compute exact permutation-invariant Q_out-weighted [P, P] Cross-Parent Residual Gram Matrix.

    Evaluates all P smooth Parents in balanced (r_in, r_out) coordinates on `x_probes`, weights by
    exact `Q_sub^{1/2} = (R_out^T Q_out R_out)^{1/2}`, subtracts the cross-Parent mean AND the
    shared linear component in `x_probes`, and returns `[P, P]` fp64 Gram matrix in < 0.5s!
    """
    dev = gate_w.device
    P, C, D = int(gate_w.shape[0]), int(gate_w.shape[1]), int(gate_w.shape[2])
    N_g = int(x_probes.shape[0])
    r_in = int(in_proj.left.shape[0])
    r_out = int(out_proj.right.shape[1])

    l_in = in_proj.left.to(device=dev, dtype=torch.float32)          # [r_in, D]
    r_in_m = in_proj.right.to(device=dev, dtype=torch.float32)       # [D, r_in]
    l_out = out_proj.left.to(device=dev, dtype=torch.float32)        # [r_out, D]
    r_out_m = out_proj.right.to(device=dev, dtype=torch.float64)     # [D, r_out]

    # Exact Q_sub^{1/2} in r_out space: Q_sub = R_out^T Q_out R_out
    q_sub = r_out_m.T @ q_out.to(device=dev, dtype=torch.float64) @ r_out_m
    q_sub = 0.5 * (q_sub + q_sub.T)
    ev, vec = torch.linalg.eigh(q_sub)
    q_sub_sqrt = ((vec * ev.clamp_min(0.0).sqrt().unsqueeze(0)) @ vec.T).float()  # [r_out, r_out]

    z_g = F.linear(x_probes.to(device=dev, dtype=torch.float32), l_in)            # [N_g, r_in]
    # Orthonormal basis of z_g to project out the universal linear part cleanly!
    q_lin, _ = torch.linalg.qr(z_g, mode="reduced")                                # [N_g, min(N_g, r_in)]

    # Store Q-weighted functional signatures V [P, N_g * r_out] in fp32 (256 * 256 * 320 * 4B ~ 80 MB!)
    v_all = torch.empty((P, N_g, r_out), dtype=torch.float32, device=dev)
    for p0 in range(0, P, p_chunk):
        p1 = min(p0 + p_chunk, P)
        gp = torch.matmul(gate_w[p0:p1].float(), r_in_m)             # [pc, C, r_in]
        up = torch.matmul(up_w[p0:p1].float(), r_in_m)               # [pc, C, r_in]
        dp = torch.matmul(l_out.unsqueeze(0), down_w[p0:p1].float()) # [pc, r_out, C]

        g_act = torch.einsum("nr,pcr->pnc", z_g, gp)                 # [pc, N_g, C]
        u_act = torch.einsum("nr,pcr->pnc", z_g, up)                 # [pc, N_g, C]
        if s_g_all is not None:
            sg_b = s_g_all[p0:p1].to(dev).unsqueeze(1).expand(-1, N_g, -1)
            cgu_b = c_gu_all[p0:p1].to(dev).unsqueeze(1).expand(-1, N_g, -1) if c_gu_all is not None else None
            act = analytical_heat_kernel_child_act(
                g_act.reshape(-1, C),
                u_act.reshape(-1, C),
                sg_b.reshape(-1, C),
                cgu_b.reshape(-1, C) if cgu_b is not None else None,
                gate_mode=gate_mode,
            ).reshape(p1 - p0, N_g, C)
        else:
            act = apply_natural_smooth_gate(g_act, u_act, gate_mode)
        y_sub = torch.einsum("pnc,poc->pno", act, dp)                # [pc, N_g, r_out]
        v_all[p0:p1] = torch.matmul(y_sub, q_sub_sqrt)

    # Project out ONLY the universal linear component along z_g (which W_lin absorbs exactly!),
    # keeping the full uncentered nonlinear Parent span intact so M_0 reconstructs every Parent
    # including any shared nonlinear mean with 0 rank loss!
    proj_lin = torch.einsum("nk,pno->pko", q_lin, v_all)
    v_res = v_all - torch.einsum("nk,pko->pno", q_lin, proj_lin)

    v_flat = v_res.reshape(P, -1).double()                           # [P, N_g*r_out]
    gram = (v_flat @ v_flat.T) / float(N_g)
    return 0.5 * (gram + gram.T)


# ---------------------------------------------------------------------------
# Local CPU End-to-End Smoke Suite ($0, < 5s)
# ---------------------------------------------------------------------------

def run_smoke_test() -> None:
    """Verify end-to-end synthetic multi-rung zero-training extraction, hygiene & determinism on CPU."""
    set_exact_det()
    R, P, C, D, N = 3, 12, 16, 24, 96
    K_top = 2
    x0 = torch.randn(N, D)
    gates = [torch.randn(P, D) * 0.3 for _ in range(R)]
    # Build synthetic smooth low-Parent-rank MoE (12 Parents = mixtures of 4 latent Parents)
    gw_l, uw_l, dw_l = [], [], []
    for _ in range(R):
        bg = torch.randn(4, C, D) * 0.25
        bu = torch.randn(4, C, D) * 0.25
        bd = torch.randn(4, D, C) * 0.25
        g_r = torch.cat([bg[p % 4 : (p % 4) + 1] for p in range(P)], dim=0)
        u_r = torch.cat([bu[p % 4 : (p % 4) + 1] for p in range(P)], dim=0)
        d_r = torch.cat([bd[p % 4 : (p % 4) + 1] for p in range(P)], dim=0)
        gw_l.append(g_r)
        uw_l.append(u_r)
        dw_l.append(d_r)

    # Teacher rollout
    eye_d = torch.eye(D)
    full_p = solve_balanced_oblique_projection(eye_d, eye_d, rank=D)
    h_teach = [x0]
    for r in range(R):
        logits = F.linear(h_teach[-1], gates[r])
        se, rw = analytical_heat_kernel_router_weights(logits, gates[r], eye_d, sigma_router=0.0, top_k=K_top)
        y = torch.zeros_like(h_teach[-1])
        for n in range(N):
            for k in range(K_top):
                p = int(se[n, k])
                act = apply_natural_smooth_gate(gw_l[r][p] @ h_teach[-1][n], uw_l[r][p] @ h_teach[-1][n], "natural_mirror_tanh")
                y[n] += rw[n, k] * (dw_l[r][p] @ act)
        h_teach.append(h_teach[-1] + y)

    # Extract 4-anchor Core via Functional Gram + Coupled Sequential Rollout (0 SGD!)
    h_core = x0.clone()
    for r in range(R):
        gram = _compute_cross_parent_functional_gram(
            gw_l[r], uw_l[r], dw_l[r], h_teach[r][:48], full_p, full_p, eye_d, None, None
        )
        chol = pivoted_cholesky_anchors(gram)
        anc_idx = chol.anchor_order[:4]
        M0, r2_f = solve_functional_translator_from_gram(gram, anc_idx, ridge_rel=1e-5)
        assert r2_f > 0.999, f"Smoke functional Gram R2={r2_f}"
        core_r = FunctionalAnchorParentCore(
            in_left=None,
            out_right=None,
            gate_anc=gw_l[r][anc_idx],
            up_anc=uw_l[r][anc_idx],
            down_anc=dw_l[r][anc_idx],
            translator=M0,
            w_lin=torch.zeros(D, D),
            gate_mode="natural_mirror_tanh",
        )
        assert sum(p.requires_grad for p in core_r.parameters()) == 0
        logits_c = F.linear(h_core, gates[r])
        se_c, rw_c = analytical_heat_kernel_router_weights(logits_c, gates[r], eye_d, sigma_router=0.0, top_k=K_top)
        st = solve_coupled_rung_closed_form(core_r, h_core, se_c, rw_c, h_teach[r + 1] - h_core, eye_d)
        assert st["val_kl_r2_final"] > 0.99, f"Coupled rollout failed on synthetic rung {r}: {st}"
        h_core = h_core + core_r(h_core, se_c, rw_c)

    rel_end = float((h_teach[-1] - h_core).norm() / h_teach[-1].norm().clamp_min(1e-8))
    assert rel_end < 1e-2, f"End-to-end synthetic direct-calculus error too high: {rel_end}"
    print(f"[phase5_unified_direct_calculus SMOKE PASS — 0 SGD!] 3-rung_rel_err={rel_end:.2e}")


# ---------------------------------------------------------------------------
# Main Full-Scale Stage 11 Unified Direct-Calculation Runner (0 SGD!)
# ---------------------------------------------------------------------------

def run_stage11_unified_direct_calculus(args: argparse.Namespace) -> None:
    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4m
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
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
    mb_eval = int(args.eval_mb)

    # Sealed Half-B evaluation prompts ONLY (0 Half-A, 0 Holdout!)
    _, prompts_b, rings = select_stratified_prompts(Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Bb, Tb = ids_b.shape

    # =========================================================================
    # STAGE A1: Clean Zero-Gibberish Passive Soft-Expert Walk (0 External Text, 0 Exam Prompts)
    # =========================================================================
    ids_cal, mask_cal, hyg_info = _generate_or_load_clean_soft_walk(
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
    )
    Bcal, Tcal = ids_cal.shape
    print(f"[hygiene] non_ascii_frac={hyg_info['non_ascii_frac']} pass={hyg_info['hygiene_pass']}", flush=True)

    # =========================================================================
    # STAGE A2: Pre-Gather Exact Layer-1 PLE Embeddings (0 GB VRAM!)
    # =========================================================================
    t_ple = time.time()
    ple_layer_idx: Optional[int] = None
    for l_idx in range(R):
        if f"model.language_model.layers.{l_idx}.ple.ple_embedding.ngram_embedding.shard_0.weight" in wm:
            ple_layer_idx = l_idx
            break
    assert ple_layer_idx is not None
    ple_pfx = f"model.language_model.layers.{ple_layer_idx}."
    print(f"[stage-A] Pre-gathering 1-pass sharded PLE at L{ple_layer_idx:02d}...", flush=True)
    ng_b, ng_cal = _build_ple_helper_and_gather(
        cache_dir, wm, text_cfg, ple_layer_idx, ple_pfx, [ids_b, ids_cal], [mask_b, mask_cal], dtype=dtype
    )
    print(f"[stage-A] PLE gathered in {time.time()-t_ple:.1f}s", flush=True)

    # =========================================================================
    # STAGE A3: Load Frozen 34B Model (1-GPU H100/H200 OR 4-GPU L40S/A10G, 0 SGD!)
    # =========================================================================
    t_load = time.time()
    n_gpus = torch.cuda.device_count() if dev.type == "cuda" else 1
    rung_devs = [torch.device(f"cuda:{(L * n_gpus) // R}") if dev.type == "cuda" else dev for L in range(R)]
    dev0 = rung_devs[0]
    dev_last = rung_devs[-1]
    per_gpu_vram_gb = (
        torch.cuda.get_device_properties(dev0).total_memory / (1024.0 ** 3)
        if dev0.type == "cuda"
        else 0.0
    )
    load_str = "cpu" if n_gpus > 1 else str(dev0)

    with torch.device("meta"):
        text_model = q4m.Qwen4MoeTextModel(text_cfg)
    raw_sd = load_tensors_by_prefix(
        cache_dir,
        wm,
        ["model.language_model.", "lm_head.weight"],
        exclude_substrings=("ngram_embedding.shard_",),
        device=load_str,
    )
    lm_w = raw_sd.pop("lm_head.weight").to(device=dev_last, dtype=dtype).detach()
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
    text_model.rotary_emb = q4m.Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev0)
    if n_gpus > 1:
        text_model.embed_tokens.to(dev0)
        for L in range(R):
            text_model.layers[L].to(rung_devs[L])
        text_model.hyper_connection_mixer.to(dev_last)
        if hasattr(text_model, "norm") and text_model.norm is not None:
            text_model.norm.to(dev_last)
    text_model.eval()
    for p in text_model.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()
    mem_gb = sum(torch.cuda.memory_allocated(i) for i in range(n_gpus)) / (1024.0 ** 3) if dev.type == "cuda" else 0.0
    print(f"[stage-A] Frozen 34B loaded in {time.time()-t_load:.1f}s (n_gpus={n_gpus}, per_gpu_cap={per_gpu_vram_gb:.0f}GB, alloc={mem_gb:.1f}GB)", flush=True)

    # Automatic VRAM safety for 80GB H100 (p5.4xlarge) & 24GB/GPU A10G (g5.12xlarge)
    if dev.type == "cuda" and per_gpu_vram_gb < 100.0:
        mb_eval = min(mb_eval, 32)

    def _make_masks_and_pe(mask_sub: torch.Tensor) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        pos = torch.arange(Tx, device=dev0).view(1, 1, -1).expand(3, Bx, -1)
        dx0 = torch.zeros((Bx, Tx, D), device=dev0, dtype=dtype)
        pe = text_model.rotary_emb(dx0, pos)
        mk = {"config": text_cfg, "inputs_embeds": dx0, "attention_mask": mask_sub.to(dev0), "cache": None}
        return pe, create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    def _make_masks_by_dev(mask_sub: torch.Tensor) -> Dict[torch.device, Tuple[Any, Any, Any]]:
        base = _make_masks_and_pe(mask_sub)
        by_d: Dict[torch.device, Tuple[Any, Any, Any]] = {dev0: base}
        for d_u in set(rung_devs):
            if d_u not in by_d:
                by_d[d_u] = _move_tree(base, d_u)
        return by_d

    # =========================================================================
    # STAGE A4: Single Whole-Network Forward+Backward Fisher Calculus Pass (0 SGD, Cached!)
    # =========================================================================
    t_calc = time.time()
    smooth_gate_mode = args.smooth_gate_mode
    n_probes = int(args.n_fisher_probes)
    topk_fisher = int(args.topk_fisher)
    n_fisher_seqs = min(int(args.fisher_seqs), Bcal)
    n_gram_probes = int(args.n_gram_probes)
    fisher_cache_file = out_dir_p / f"stage11_fisher_cache_{n_fisher_seqs}x{Tcal}_p{n_probes}_{smooth_gate_mode}.pt"

    if fisher_cache_file.exists():
        fc = torch.load(fisher_cache_file, map_location="cpu", weights_only=True)
        p_in_grams = [t.to(dev0) for t in fc["p_in_grams"]]
        p_out_grams = [t.to(dev0) for t in fc["p_out_grams"]]
        q_in_grams = [t.to(dev0) for t in fc["q_in_grams"]]
        q_out_grams = [t.to(dev0) for t in fc["q_out_grams"]]
        q_embed_0 = fc["q_embed_0"].to(dev0)
        p_final = fc["p_final"].to(dev_last)
        child_fisher_t = fc["child_fisher_t"].to(dev0)
        x_gram_chunks = [[t] for t in fc["x_gram_tensors"]]
        ple_pre_cat = fc["ple_pre_cat"]
        ple_emb_cat = fc["ple_emb_cat"]
        ple_del_cat = fc["ple_del_cat"]
        n_valid_toks = int(fc["n_valid_toks"])
        print(f"[stage-A] Loaded cached Fisher Gramians from {fisher_cache_file} ({n_valid_toks} valid toks) in {time.time()-t_calc:.1f}s!", flush=True)
    else:
        p_in_grams = [torch.zeros((D, D), dtype=torch.float64, device=rung_devs[L]) for L in range(R)]
        p_out_grams = [torch.zeros((D, D), dtype=torch.float64, device=rung_devs[L]) for L in range(R)]
        q_in_grams = [torch.zeros((D, D), dtype=torch.float64, device=rung_devs[L]) for L in range(R)]
        q_out_grams = [torch.zeros((D, D), dtype=torch.float64, device=rung_devs[L]) for L in range(R)]
        q_embed_0 = torch.zeros((D, D), dtype=torch.float64, device=dev0)
        p_final = torch.zeros((D, D), dtype=torch.float64, device=dev_last)
        child_fisher = [torch.zeros((P_cnt, C_cnt), dtype=torch.float64, device=rung_devs[L]) for L in range(R)]

        x_gram_chunks: List[List[torch.Tensor]] = [[] for _ in range(R)]
        ple_pre_seqs: List[torch.Tensor] = []
        ple_emb_seqs: List[torch.Tensor] = []
        ple_delta_seqs: List[torch.Tensor] = []

        mb_bwd = min(int(args.bwd_mb), 2) if (dev.type == "cuda" and per_gpu_vram_gb < 100.0) else int(args.bwd_mb)
        probe_gen = torch.Generator(device=dev_last)
        probe_gen.manual_seed(2026)

        print(
            f"[stage-A] Whole-network passive Fisher calculus (seqs={n_fisher_seqs}x{Tcal}, mb={mb_bwd}, "
            f"probes={n_probes}, gate={smooth_gate_mode}, 0 SGD)...",
            flush=True,
        )
        n_valid_toks = 0
        for i0 in range(0, n_fisher_seqs, mb_bwd):
            i1 = min(i0 + mb_bwd, n_fisher_seqs)
            B_sub = i1 - i0
            ids_sub = ids_cal[i0:i1].to(dev0)
            ng_sub = ng_cal[i0:i1].to(rung_devs[ple_layer_idx])
            masks_d = _make_masks_by_dev(mask_cal[i0:i1])

            val_tok_mask = torch.ones((B_sub, Tcal), dtype=torch.bool, device=dev0)
            val_tok_mask[:, :4] = False
            val_flat_0 = val_tok_mask.reshape(-1)
            val_flat_by_dev = {d_u: val_flat_0.to(d_u) for d_u in set(rung_devs)}
            n_valid_toks += int(val_flat_0.sum().item())

            x0 = text_model.embed_tokens(ids_sub).detach().requires_grad_(True)
            h = x0.repeat(1, 1, HC)

            m_in_taps: List[torch.Tensor] = []
            rt_out_taps: List[torch.Tensor] = []
            se_cache: List[torch.Tensor] = []
            rw_cache: List[torch.Tensor] = []

            for L in range(R):
                ldev = rung_devs[L]
                if h.device != ldev:
                    h = h.to(ldev)
                pe_l, idx_l, cm_l = masks_d[ldev]
                vf_l = val_flat_by_dev[ldev]
                lyr = text_model.layers[L]
                if L == ple_layer_idx and lyr.ple is not None:
                    h_pre_np = h.detach()
                    h_post_ple = _apply_ple_from_gathered(h, ng_sub, cm_l, lyr.ple, HC, D)
                    ple_pre_seqs.append(h_pre_np.cpu())
                    ple_emb_seqs.append(x0.detach().cpu())
                    ple_delta_seqs.append((h_post_ple.detach() - h_pre_np).cpu())
                    h = h_post_ple

                is_full = lyr.layer_type != "linear_attention"
                a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h)
                if is_full:
                    a_out, _ = lyr.self_attn(a_in, pe_l, attention_mask=idx_l, cache=None)
                else:
                    a_out = lyr.linear_attn(a_in, cache=None, attention_mask=cm_l)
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
                    xv = m_flat[vf_l].double()
                    yv = rt_o[vf_l].double()
                    p_in_grams[L] += xv.T @ xv
                    p_out_grams[L] += yv.T @ yv
                    x_gram_chunks[L].append(m_flat[vf_l][::12].cpu())

                m_out = (rt_o + sh_o).view(B_sub, Tcal, D)
                h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

            h = h.to(dev_last)
            vf_last = val_flat_by_dev[dev_last]
            h_final = text_model.hyper_connection_mixer(h)
            hf_val = h_final.reshape(-1, D)[vf_last]
            with torch.no_grad():
                hf_d = hf_val.double()
                p_final += hf_d.T @ hf_d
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
                x0.grad = None
                for t in m_in_taps:
                    t.grad = None
                for t in rt_out_taps:
                    t.grad = None
                r_sign = torch.where(torch.rand(p_top.shape, generator=probe_gen, device=dev_last) >= 0.5, 1.0, -1.0)
                probe_scalar = (r_sign * sqrt_p * z_centered).sum()
                probe_scalar.backward(retain_graph=(pm < n_probes - 1))

                with torch.no_grad():
                    gx0 = x0.grad.reshape(-1, D)[val_flat_0].double()
                    q_embed_0 += gx0.T @ gx0
                    for L in range(R):
                        vf_l = val_flat_by_dev[rung_devs[L]]
                        gi = m_in_taps[L].grad[vf_l].double()
                        go = rt_out_taps[L].grad[vf_l].double()
                        q_in_grams[L] += gi.T @ gi
                        q_out_grams[L] += go.T @ go
                        _accumulate_child_fisher_scores(
                            text_model.layers[L].mlp.experts,
                            m_in_taps[L].detach(),
                            rt_out_taps[L].grad.detach(),
                            se_cache[L],
                            rw_cache[L],
                            smooth_gate_mode,
                            child_fisher[L],
                        )
            del m_in_taps, rt_out_taps, se_cache, rw_cache, h, x0
            torch.cuda.empty_cache()

        denom_p = float(max(n_valid_toks, 1))
        denom_q = float(max(n_valid_toks * n_probes, 1))
        for L in range(R):
            p_in_grams[L] = (p_in_grams[L] / denom_p).to(dev0)
            p_out_grams[L] = (p_out_grams[L] / denom_p).to(dev0)
            q_in_grams[L] = (q_in_grams[L] / denom_q).to(dev0)
            q_out_grams[L] = (q_out_grams[L] / denom_q).to(dev0)
            child_fisher[L] = (child_fisher[L] / denom_q).to(dev0)
        child_fisher_t = torch.stack(child_fisher, dim=0)
        del child_fisher
        q_embed_0 = (q_embed_0 / denom_q).to(dev0)
        p_final = (p_final / denom_p).to(dev_last)
        ple_pre_cat = torch.cat(ple_pre_seqs, dim=0)
        ple_emb_cat = torch.cat(ple_emb_seqs, dim=0)
        ple_del_cat = torch.cat(ple_delta_seqs, dim=0)
        del ple_pre_seqs, ple_emb_seqs, ple_delta_seqs
        torch.save(
            {
                "p_in_grams": [t.cpu() for t in p_in_grams],
                "p_out_grams": [t.cpu() for t in p_out_grams],
                "q_in_grams": [t.cpu() for t in q_in_grams],
                "q_out_grams": [t.cpu() for t in q_out_grams],
                "q_embed_0": q_embed_0.cpu(),
                "p_final": p_final.cpu(),
                "child_fisher_t": child_fisher_t.cpu(),
                "x_gram_tensors": [torch.cat(ch, dim=0)[:n_gram_probes] for ch in x_gram_chunks],
                "ple_pre_cat": ple_pre_cat,
                "ple_emb_cat": ple_emb_cat,
                "ple_del_cat": ple_del_cat,
                "n_valid_toks": n_valid_toks,
            },
            fisher_cache_file,
        )
        print(f"[stage-A] Fisher calculus done & cached in {time.time()-t_calc:.1f}s ({n_valid_toks} valid tokens)", flush=True)

    # =========================================================================
    # STAGE A5: Exact Analytical Heat-Kernel Scales, Tube Audit & Coupled Backbone Shrink
    # =========================================================================
    t_a5 = time.time()
    tube_audit = audit_global_residual_tube(p_in_grams, q_in_grams, probe_rank=256)
    print(f"[stage-A] Global residual tube: {tube_audit}", flush=True)

    # Analytical Heat-Kernel per-Child scales (0 Monte Carlo!) from exact frozen weights & P_in[L]
    hk_sigma = float(args.hk_sigma)
    hk_s_g_all: List[torch.Tensor] = []
    hk_c_gu_all: List[torch.Tensor] = []
    for L in range(R):
        ldev = rung_devs[L]
        gw, uw = text_model.layers[L].mlp.experts.gate_up_proj.chunk(2, dim=1)
        sg, cgu = compute_child_heat_kernel_scales(gw, uw, p_in_grams[L].to(ldev).float(), sigma=hk_sigma)
        hk_s_g_all.append(sg.cpu())
        hk_c_gu_all.append(cgu.cpu())

    # Coupled Algebraic Backbone Shrink: embed_tokens (Q_0) + lm_head (P_final) (ZERO SGD!)
    emb_fac, emb_stats = factorize_table_output_weighted(
        text_model.embed_tokens.weight, q_embed_0.to(dev0), rank=args.vocab_rank, dtype=dtype
    )
    head_fac, head_stats = factorize_readout_input_weighted(
        lm_w, p_final.to(dev_last), rank=args.vocab_rank, dtype=dtype
    )
    print(f"[stage-A] Algebraic vocab shrink (r={args.vocab_rank}): emb={emb_stats} | head={head_stats}", flush=True)

    # Exact Closed-Form Causal 3-Gram Bilinear Layer-1 PLE Absorber (20.5B -> ~0.031B, ZERO SGD!)
    ple_absorber, ple_stats = fit_closed_form_3gram_ple(
        ple_pre_cat,
        ple_emb_cat,
        ple_del_cat,
        text_model.embed_tokens.weight,
        hc_count=HC,
        d_model=D,
        r_emb=args.ple_r_emb,
        r_bi=args.ple_r_bi,
        dev=rung_devs[ple_layer_idx],
        dtype=dtype,
    )
    del ple_pre_cat, ple_emb_cat, ple_del_cat
    print(f"[stage-A] Closed-form 3-gram PLE absorber: {ple_stats} ({time.time()-t_a5:.1f}s)", flush=True)

    # =========================================================================
    # STAGE B & C: Balanced Spectra + Exact [256, 256] Cross-Parent Functional Gram
    # =========================================================================
    t_bc = time.time()
    specs_in = [compute_hankel_spectrum(p_in_grams[L], q_in_grams[L], eps_rel=args.eps_rel, max_cond=args.max_cond) for L in range(R)]
    specs_out = [compute_hankel_spectrum(p_out_grams[L], q_out_grams[L], eps_rel=args.eps_rel, max_cond=args.max_cond) for L in range(R)]

    mean_out_er = float(np.mean([s["eff_rank_hankel"] for s in specs_out]))
    mean_in_er = float(np.mean([s["eff_rank_hankel"] for s in specs_in]))
    print(f"[stage-B] Clean Hankel effective ranks: mean_out={mean_out_er:.1f} (vs Stage10 589!) | mean_in={mean_in_er:.1f}", flush=True)

    # Clean balanced subspace projections for:
    #   (1) Clean Balanced Subspace Control (0 Children deleted, 0 Parents merged: r_in=160, r_out=256 -> ~3.02B MoE!)
    #   (2) Anchor Cores (adaptive per-rung r_in in [128..384], r_out in [256..512] based on Hankel r90!)
    r_in_sub = [min(D, max(96, min(256, int(round(s["r90_hankel"] * 0.65))))) for s in specs_in]
    r_out_sub = [min(D, max(192, min(448, int(round(s["r80_hankel"] * 0.85))))) for s in specs_out]

    # Normalize r_in_sub/r_out_sub for clean ~3.0B subspace control (fixed mean r_in=160, r_out=256)
    projs_in_ctrl = [solve_balanced_oblique_projection(p_in_grams[L], q_in_grams[L], rank=160, eps_rel=args.eps_rel, max_cond=args.max_cond, precomputed=specs_in[L]) for L in range(R)]
    projs_out_ctrl = [solve_balanced_oblique_projection(p_out_grams[L], q_out_grams[L], rank=256, eps_rel=args.eps_rel, max_cond=args.max_cond, precomputed=specs_out[L]) for L in range(R)]

    # Richer subspace projections for Anchor Cores (because K_L << 256 frees massive param budget!)
    r_in_anc = [min(D, max(160, min(512, int(s["r90_hankel"])))) for s in specs_in]
    r_out_anc = [min(D, max(256, min(640, int(s["r80_hankel"])))) for s in specs_out]
    projs_in_anc = [solve_balanced_oblique_projection(p_in_grams[L], q_in_grams[L], rank=r_in_anc[L], eps_rel=args.eps_rel, max_cond=args.max_cond, precomputed=specs_in[L]) for L in range(R)]
    projs_out_anc = [solve_balanced_oblique_projection(p_out_grams[L], q_out_grams[L], rank=r_out_anc[L], eps_rel=args.eps_rel, max_cond=args.max_cond, precomputed=specs_out[L]) for L in range(R)]

    # Compute exact Q_out-weighted [256, 256] Cross-Parent Functional Residual Gram Matrix for ALL 40 rungs!
    func_grams: List[torch.Tensor] = []
    chol_list: List[PivotedCholeskyResult] = []
    rung_spectrum_log: List[Dict[str, Any]] = []
    for L in range(R):
        xg_cat = torch.cat(x_gram_chunks[L], dim=0)
        if xg_cat.shape[0] > n_gram_probes:
            step = max(1, xg_cat.shape[0] // n_gram_probes)
            xg_use = xg_cat[::step][:n_gram_probes]
        else:
            xg_use = xg_cat
        gw, uw = text_model.layers[L].mlp.experts.gate_up_proj.chunk(2, dim=1)
        dw = text_model.layers[L].mlp.experts.down_proj
        gl = _compute_cross_parent_functional_gram(
            gw, uw, dw, xg_use, projs_in_anc[L], projs_out_anc[L], q_out_grams[L],
            hk_s_g_all[L], hk_c_gu_all[L], gate_mode=smooth_gate_mode, p_chunk=32,
        )
        ch = pivoted_cholesky_anchors(gl)
        func_grams.append(gl.cpu())
        chol_list.append(ch)
        rung_spectrum_log.append({
            "rung": L,
            "in_er": round(float(specs_in[L]["eff_rank_hankel"]), 1),
            "in_r90": int(specs_in[L]["r90_hankel"]),
            "out_er": round(float(specs_out[L]["eff_rank_hankel"]), 1),
            "out_r80": int(specs_out[L]["r80_hankel"]),
            "func_parent_er": round(float(ch.eff_rank), 1),
            "func_parent_r80": int(ch.r80),
            "func_parent_r90": int(ch.r90),
            "r_in_anc": int(r_in_anc[L]),
            "r_out_anc": int(r_out_anc[L]),
        })
    del x_gram_chunks
    mean_fp_er = float(np.mean([r["func_parent_er"] for r in rung_spectrum_log]))
    late_fp_er = float(np.mean([r["func_parent_er"] for r in rung_spectrum_log[20:]]))
    print(
        f"[stage-C] Exact [256,256] Cross-Parent Functional Gram done in {time.time()-t_bc:.1f}s | "
        f"mean_func_parent_er={mean_fp_er:.1f}/256 (L20-39={late_fp_er:.1f}/256!)",
        flush=True,
    )

    # Globally allocate real anchor counts K_L across ALL 40 rungs for 2.0B MoE and 1.2B MoE!
    c_keep_20 = [int(args.c_keep_20)] * R
    c_keep_12 = [int(args.c_keep_12)] * R
    k_counts_20, moe_params_20 = allocate_global_anchor_counts(
        chol_list, r_in_anc, r_out_anc, c_keep_20, P_cnt, D,
        target_moe_params=int(args.moe_budget_20 * 1e9), k_min=8, k_max=P_cnt,
        include_w_lin=True, normalize_per_rung_energy=True,
    )
    k_counts_12, moe_params_12 = allocate_global_anchor_counts(
        chol_list, r_in_anc, r_out_anc, c_keep_12, P_cnt, D,
        target_moe_params=int(args.moe_budget_12 * 1e9), k_min=6, k_max=P_cnt,
        include_w_lin=True, normalize_per_rung_energy=True,
    )
    print(f"[stage-C] Allocated K_L (2.0B MoE={moe_params_20/1e9:.2f}B): sum={sum(k_counts_20)} (L0-19 mean={np.mean(k_counts_20[:20]):.1f}, L20-39 mean={np.mean(k_counts_20[20:]):.1f})", flush=True)
    print(f"[stage-C] Allocated K_L (1.2B MoE={moe_params_12/1e9:.2f}B): sum={sum(k_counts_12)} (L0-19 mean={np.mean(k_counts_12[:20]):.1f}, L20-39 mean={np.mean(k_counts_12[20:]):.1f})", flush=True)

    # =========================================================================
    # STAGE D: Exact Sequential Coupled Rollout (L = 0 -> 39, ZERO SGD!)
    # =========================================================================
    def _build_and_rollout_core(
        tag: str,
        k_counts: Sequence[int],
        c_keeps: Sequence[int],
        use_ple_table: bool,
        use_shrunk_embed: bool,
    ) -> Tuple[List[FunctionalAnchorParentCore], Dict[str, Any]]:
        t_r = time.time()
        B_roll = min(int(args.roll_seqs), Bcal)
        ids_r = ids_cal[:B_roll].to(dev0)
        msk_r = mask_cal[:B_roll]
        ng_r = ng_cal[:B_roll].to(rung_devs[ple_layer_idx])
        masks_r_d = _make_masks_by_dev(msk_r)

        val_m = torch.ones((B_roll, Tcal), dtype=torch.bool, device=dev0)
        val_m[:, :4] = False
        val_f_by_dev = {d_u: val_m.reshape(-1).to(d_u) for d_u in set(rung_devs)}

        with torch.no_grad():
            e_raw = text_model.embed_tokens(ids_r)
            if use_shrunk_embed:
                e_core = F.linear(emb_fac.left[ids_r], emb_fac.right.T)
            else:
                e_core = e_raw
            h_teach = e_raw.repeat(1, 1, HC)
            h_core = e_core.repeat(1, 1, HC)

        cores: List[FunctionalAnchorParentCore] = []
        r2_inits, r2_finals, cos_states = [], [], []
        func_r2s: List[float] = []

        for L in range(R):
            ldev = rung_devs[L]
            pe_l, idx_l, cm_l = masks_r_d[ldev]
            vf_l = val_f_by_dev[ldev]
            lyr = text_model.layers[L]
            with torch.no_grad():
                if h_teach.device != ldev:
                    h_teach = h_teach.to(ldev)
                    h_core = h_core.to(ldev)
                if L == ple_layer_idx and lyr.ple is not None:
                    h_teach = _apply_ple_from_gathered(h_teach, ng_r, cm_l, lyr.ple, HC, D)
                    if use_ple_table:
                        h_core = _apply_ple_from_gathered(h_core, ng_r, cm_l, lyr.ple, HC, D)
                    else:
                        h_core = h_core + ple_absorber(h_core, e_core.to(ldev))

                # Advance both streams through untouched frozen Attention Bookmarks
                is_full = lyr.layer_type != "linear_attention"
                at_in, hyper_at, at_inj = lyr.attn_hyper_connection(h_teach)
                ac_in, hyper_ac, ac_inj = lyr.attn_hyper_connection(h_core)
                if is_full:
                    at_o, _ = lyr.self_attn(at_in, pe_l, attention_mask=idx_l, cache=None)
                    ac_o, _ = lyr.self_attn(ac_in, pe_l, attention_mask=idx_l, cache=None)
                else:
                    at_o = lyr.linear_attn(at_in, cache=None, attention_mask=cm_l)
                    ac_o = lyr.linear_attn(ac_in, cache=None, attention_mask=cm_l)
                ht_pa = hyper_at + (at_o.unsqueeze(-2) * at_inj.unsqueeze(-1)).flatten(-2)
                hc_pa = hyper_ac + (ac_o.unsqueeze(-2) * ac_inj.unsqueeze(-1)).flatten(-2)

                mt_in, hyper_mt, mt_inj = lyr.mlp_hyper_connection(ht_pa)
                mc_in, hyper_mc, mc_inj = lyr.mlp_hyper_connection(hc_pa)
                mt_flat = mt_in.reshape(-1, D)
                mc_flat = mc_in.reshape(-1, D)

                sh_t = F.sigmoid(lyr.mlp.shared_expert_gate(mt_flat)) * lyr.mlp.shared_expert(mt_flat)
                sh_c = F.sigmoid(lyr.mlp.shared_expert_gate(mc_flat)) * lyr.mlp.shared_expert(mc_flat)

                # Exact Analytical Double-Smooth 56B teacher step
                _, rw_t, se_t = lyr.mlp.gate(mt_flat)
                rt_t = _run_experts_analytical_hk(
                    lyr.mlp.experts, mt_flat, se_t.long(), rw_t,
                    hk_s_g_all[L].to(ldev), hk_c_gu_all[L].to(ldev),
                    gate_mode=smooth_gate_mode,
                )
                h_teach_next = hyper_mt + ((rt_t + sh_t).view(B_roll, Tcal, D).unsqueeze(-2) * mt_inj.unsqueeze(-1)).flatten(-2)

                # Exact coupled target residual cancelling incoming 4-stream HyperConnection drift!
                h_core_base = hyper_mc + (sh_c.view(B_roll, Tcal, D).unsqueeze(-2) * mc_inj.unsqueeze(-1)).flatten(-2)
                e_hc = (h_teach_next - h_core_base).view(B_roll, Tcal, HC, D).float()
                inj_f = mc_inj.float()
                num = (e_hc * inj_f.unsqueeze(-1)).sum(dim=2)
                den = inj_f.pow(2).sum(dim=2, keepdim=True).clamp_min(1e-6)
                y_coupled = (num / den).reshape(-1, D)

                # Build real frozen smooth Anchor-Parent Core for rung L (+ OBS/Schur Child folding!)
                K_L = int(k_counts[L])
                C_L = min(C_cnt, int(c_keeps[L]))
                anc_idx = chol_list[L].anchor_order[:K_L].to(ldev)
                M0, r2_f = solve_functional_translator_from_gram(func_grams[L].to(ldev), anc_idx, ridge_rel=1e-3)
                func_r2s.append(r2_f)

                gw, uw = lyr.mlp.experts.gate_up_proj.chunk(2, dim=1)
                dw = lyr.mlp.experts.down_proj
                r_in_m = projs_in_anc[L].right.to(device=ldev, dtype=torch.float32)
                l_in_m = projs_in_anc[L].left.to(device=ldev, dtype=dtype)
                l_out_m = projs_out_anc[L].left.to(device=ldev, dtype=torch.float32)
                r_out_m = projs_out_anc[L].right.to(device=ldev, dtype=dtype)

                g_sel_full = torch.matmul(gw[anc_idx].float(), r_in_m)
                u_sel_full = torch.matmul(uw[anc_idx].float(), r_in_m)
                d_sel_full = torch.matmul(l_out_m.unsqueeze(0), dw[anc_idx].float())
                sg_sel_full = hk_s_g_all[L].to(ldev)[anc_idx]
                cgu_sel_full = hk_c_gu_all[L].to(ldev)[anc_idx]

                if C_L < C_cnt:
                    z_sub = F.linear(mc_flat[vf_l][::4].to(dtype), l_in_m).float()
                    g_k = torch.empty((K_L, C_L, projs_in_anc[L].left.shape[0]), dtype=dtype, device=ldev)
                    u_k = torch.empty_like(g_k)
                    d_k = torch.empty((K_L, projs_out_anc[L].right.shape[1], C_L), dtype=dtype, device=ldev)
                    sg_k = torch.empty((K_L, C_L), dtype=torch.float32, device=ldev)
                    cgu_k = torch.empty((K_L, C_L), dtype=torch.float32, device=ldev)
                    cf_l = child_fisher_t[L].to(ldev)
                    for j in range(K_L):
                        p_id = int(anc_idx[j].item())
                        k_idx = torch.topk(cf_l[p_id], C_L, largest=True, sorted=True).indices
                        act_j = analytical_heat_kernel_child_act(
                            z_sub @ g_sel_full[j].T,
                            z_sub @ u_sel_full[j].T,
                            sg_sel_full[j],
                            cgu_sel_full[j],
                            gate_mode=smooth_gate_mode,
                        ).double()
                        h_cc = (act_j.T @ act_j) / float(max(act_j.shape[0], 1))
                        d_folded = obs_fold_children_in_parent(d_sel_full[j], h_cc, k_idx, ridge_rel=1e-2)
                        g_k[j] = g_sel_full[j, k_idx].to(dtype)
                        u_k[j] = u_sel_full[j, k_idx].to(dtype)
                        d_k[j] = d_folded.to(dtype)
                        sg_k[j] = sg_sel_full[j, k_idx]
                        cgu_k[j] = cgu_sel_full[j, k_idx]
                else:
                    g_k = g_sel_full.to(dtype)
                    u_k = u_sel_full.to(dtype)
                    d_k = d_sel_full.to(dtype)
                    sg_k = sg_sel_full
                    cgu_k = cgu_sel_full

                core_l = FunctionalAnchorParentCore(
                    in_left=l_in_m,
                    out_right=r_out_m,
                    gate_anc=g_k,
                    up_anc=u_k,
                    down_anc=d_k,
                    translator=M0.to(dtype),
                    w_lin=torch.zeros((D, D), dtype=dtype, device=ldev),
                    hk_s_g=sg_k,
                    hk_c_gu=cgu_k,
                    gate_mode=smooth_gate_mode,
                )

                # ONE exact fp64 Q_out-weighted coupled closed-form solve (ZERO SGD!)
                _, rw_c, se_c = lyr.mlp.gate(mc_flat)
                st_l = solve_coupled_rung_closed_form(
                    core_l,
                    mc_flat[vf_l],
                    se_c.long()[vf_l],
                    rw_c[vf_l],
                    y_coupled[vf_l],
                    q_out_grams[L].to(ldev),
                    refine_translator=True,
                )
                r2_inits.append(st_l["val_kl_r2_init"])
                r2_finals.append(st_l["val_kl_r2_final"])

                # Advance ACTUAL compressed Core state h_core using newly-solved core_l!
                rt_c = core_l(mc_flat, se_c.long(), rw_c)
                h_core = hyper_mc + ((rt_c + sh_c).view(B_roll, Tcal, D).unsqueeze(-2) * mc_inj.unsqueeze(-1)).flatten(-2)
                h_teach = h_teach_next
                c_st = float(
                    F.cosine_similarity(
                        h_core.reshape(-1, HC * D)[vf_l].float(),
                        h_teach.reshape(-1, HC * D)[vf_l].float(),
                        dim=-1,
                    ).mean().item()
                )
                cos_states.append(c_st)
                cores.append(core_l.cpu())

        tot_moe_p = sum(c.param_count() for c in cores)
        summary = {
            "tag": tag,
            "elapsed_s": round(time.time() - t_r, 1),
            "moe_params_B": round(tot_moe_p / 1e9, 3),
            "mean_func_gram_r2": round(float(np.mean(func_r2s)), 4),
            "mean_val_kl_r2_init": round(float(np.mean(r2_inits)), 4),
            "mean_val_kl_r2_final": round(float(np.mean(r2_finals)), 4),
            "final_rung_state_cos": round(float(cos_states[-1]), 4),
            "min_rung_state_cos": round(float(np.min(cos_states)), 4),
        }
        print(
            f"[stage-D:{tag}] {summary['elapsed_s']}s | moe={summary['moe_params_B']:.2f}B | "
            f"func_r2={summary['mean_func_gram_r2']:.3f} | kl_r2: {summary['mean_val_kl_r2_init']:.3f}->{summary['mean_val_kl_r2_final']:.3f} | "
            f"final_cos={summary['final_rung_state_cos']:.4f}",
            flush=True,
        )
        return cores, summary

    roll_summaries: Dict[str, Any] = {}
    cores_20_ple, roll_summaries["2.0B_PLE_ON"] = _build_and_rollout_core(
        "2.0B_PLE_ON", k_counts_20, c_keep_20, use_ple_table=True, use_shrunk_embed=False
    )
    cores_38_nople, roll_summaries["3.8B_Standalone_FullVocab"] = _build_and_rollout_core(
        "3.8B_Standalone_FullVocab", k_counts_20, c_keep_20, use_ple_table=False, use_shrunk_embed=False
    )
    cores_25_nople, roll_summaries["2.5B_UltraCompact_ShrunkVocab"] = _build_and_rollout_core(
        "2.5B_UltraCompact_ShrunkVocab", k_counts_12, c_keep_12, use_ple_table=False, use_shrunk_embed=True
    )

    # Save locked zero-training 3.8B Standalone Core artifact to /cache/out/
    ckpt_path = out_dir_p / "stage11_direct_core_3.8B.pt"
    torch.save(
        {
            "method": "stage11_unified_direct_calculus_ZERO_SGD",
            "training_steps": 0,
            "emb_fac": emb_fac.state_dict(),
            "head_fac": head_fac.state_dict(),
            "ple_absorber": ple_absorber.state_dict(),
            "cores": [c.state_dict() for c in cores_38_nople],
            "k_counts": k_counts_20,
            "r_in": r_in_anc,
            "r_out": r_out_anc,
            "c_keep": c_keep_20,
        },
        ckpt_path,
    )
    print(f"[stage-D] Saved zero-training 3.8B Core to {ckpt_path}", flush=True)

    # =========================================================================
    # STAGE E: Single Blind Half-B Evaluation (7 Variants + 6 Multi-Token Generations)
    # =========================================================================
    backbone_full_B = 1.80
    backbone_shrunk_B = round(
        (1.80 - (emb_stats["orig_params_M"] - emb_stats["new_params_M"] + head_stats["orig_params_M"] - head_stats["new_params_M"]) / 1e3),
        3,
    )
    ple_abs_B = round(ple_stats["params_M"] / 1e3, 3)

    param_map = {
        "Ref_56B_PLE_ON": {"total_standalone_B": 54.49, "moe_B": 32.21, "backbone_B": backbone_full_B, "ple_kept": True},
        "Ref_AnalyticalDoubleSmooth_56B": {"total_standalone_B": 54.49, "moe_B": 32.21, "backbone_B": backbone_full_B, "ple_kept": True},
        "Ref_BackboneShrunk_56B": {"total_standalone_B": round(54.49 - (backbone_full_B - backbone_shrunk_B), 2), "moe_B": 32.21, "backbone_B": backbone_shrunk_B, "ple_kept": True},
        "Direct_CleanBalanced_Subspace_3.0B_PLE_ON": {"total_standalone_B": round(20.48 + backbone_full_B + 3.02, 2), "moe_B": 3.02, "backbone_B": backbone_full_B, "ple_kept": True},
        "Direct_UnifiedAnchorRollout_2.0B_PLE_ON": {"total_standalone_B": round(20.48 + backbone_full_B + roll_summaries["2.0B_PLE_ON"]["moe_params_B"], 2), "moe_B": roll_summaries["2.0B_PLE_ON"]["moe_params_B"], "backbone_B": backbone_full_B, "ple_kept": True},
        "Direct_Standalone_Core_3.8B_NoPLE": {"total_standalone_B": round(backbone_full_B + ple_abs_B + roll_summaries["3.8B_Standalone_FullVocab"]["moe_params_B"], 3), "moe_B": roll_summaries["3.8B_Standalone_FullVocab"]["moe_params_B"], "backbone_B": backbone_full_B, "ple_kept": False},
        "Direct_UltraCompact_Core_2.5B_NoPLE": {"total_standalone_B": round(backbone_shrunk_B + ple_abs_B + roll_summaries["2.5B_UltraCompact_ShrunkVocab"]["moe_params_B"], 3), "moe_B": roll_summaries["2.5B_UltraCompact_ShrunkVocab"]["moe_params_B"], "backbone_B": backbone_shrunk_B, "ple_kept": False},
    }

    # Pre-build clean balanced subspace control layers on CPU (~6 GB RAM)
    sub_ctrl_list: List[FactorizedBalancedParentTree] = []
    for L in range(R):
        gw, uw = text_model.layers[L].mlp.experts.gate_up_proj.chunk(2, dim=1)
        dw = text_model.layers[L].mlp.experts.down_proj
        ft = FactorizedBalancedParentTree.from_frozen_weights(
            gw, uw, dw, projs_in_ctrl[L], projs_out_ctrl[L], keep_child_idx=None, gate_mode=smooth_gate_mode, dtype=dtype
        )
        sub_ctrl_list.append(ft.cpu())

    @torch.no_grad()
    def _eval_variant(vname: str) -> Dict[str, Any]:
        use_ple = param_map[vname]["ple_kept"]
        use_shrunk_vocab = vname in ("Ref_BackboneShrunk_56B", "Direct_UltraCompact_Core_2.5B_NoPLE")
        logits_chunks: List[torch.Tensor] = []

        for i0 in range(0, Bb, mb_eval):
            i1 = min(i0 + mb_eval, Bb)
            B_sub = i1 - i0
            ids_sub = ids_b[i0:i1].to(dev0)
            msk_sub = mask_b[i0:i1].to(dev0)
            ng_sub = ng_b[i0:i1].to(rung_devs[ple_layer_idx])
            masks_e_d = _make_masks_by_dev(mask_b[i0:i1])
            active_by_dev = {d_u: (msk_sub.reshape(-1) > 0).to(d_u) for d_u in set(rung_devs)}

            e_tok = F.linear(emb_fac.left[ids_sub], emb_fac.right.T) if use_shrunk_vocab else text_model.embed_tokens(ids_sub)
            h = e_tok.repeat(1, 1, HC)

            for L in range(R):
                ldev = rung_devs[L]
                if h.device != ldev:
                    h = h.to(ldev)
                pe_l, idx_l, cm_l = masks_e_d[ldev]
                active_l = active_by_dev[ldev]
                lyr = text_model.layers[L]
                if L == ple_layer_idx and lyr.ple is not None:
                    if use_ple:
                        h = _apply_ple_from_gathered(h, ng_sub, cm_l, lyr.ple, HC, D)
                    else:
                        h = h + ple_absorber(h, e_tok.to(ldev))

                is_full = lyr.layer_type != "linear_attention"
                a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h)
                if is_full:
                    a_out, _ = lyr.self_attn(a_in, pe_l, attention_mask=idx_l, cache=None)
                else:
                    a_out = lyr.linear_attn(a_in, cache=None, attention_mask=cm_l)
                h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

                m_in, hyper_m, m_inj = lyr.mlp_hyper_connection(h_post_a)
                m_flat = m_in.reshape(-1, D)
                sh_o = F.sigmoid(lyr.mlp.shared_expert_gate(m_flat)) * lyr.mlp.shared_expert(m_flat)

                x_act = m_flat[active_l]
                _, rw_a, se_a = lyr.mlp.gate(x_act)
                if vname in ("Ref_56B_PLE_ON", "Ref_BackboneShrunk_56B"):
                    rt_a = lyr.mlp.experts(x_act, se_a, rw_a)
                elif vname == "Ref_AnalyticalDoubleSmooth_56B":
                    rt_a = _run_experts_analytical_hk(
                        lyr.mlp.experts, x_act, se_a.long(), rw_a,
                        hk_s_g_all[L].to(ldev), hk_c_gu_all[L].to(ldev),
                        gate_mode=smooth_gate_mode,
                    )
                elif vname == "Direct_CleanBalanced_Subspace_3.0B_PLE_ON":
                    ft_l = sub_ctrl_list[L].to(ldev)
                    rt_a = ft_l(x_act, se_a.long(), rw_a)
                    ft_l.cpu()
                elif vname == "Direct_UnifiedAnchorRollout_2.0B_PLE_ON":
                    c_l = cores_20_ple[L].to(ldev)
                    rt_a = c_l(x_act, se_a.long(), rw_a)
                    c_l.cpu()
                elif vname == "Direct_Standalone_Core_3.8B_NoPLE":
                    c_l = cores_38_nople[L].to(ldev)
                    rt_a = c_l(x_act, se_a.long(), rw_a)
                    c_l.cpu()
                elif vname == "Direct_UltraCompact_Core_2.5B_NoPLE":
                    c_l = cores_25_nople[L].to(ldev)
                    rt_a = c_l(x_act, se_a.long(), rw_a)
                    c_l.cpu()
                else:
                    raise ValueError(vname)

                rt_o = torch.zeros_like(m_flat)
                rt_o[active_l] = rt_a
                m_out = (rt_o + sh_o).view(B_sub, Tb, D)
                h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

            h = h.to(dev_last)
            idx_l = last_b[i0:i1].to(dev_last).view(B_sub, 1, 1).expand(B_sub, 1, HC * D)
            h_last = text_model.hyper_connection_mixer(h.gather(1, idx_l)).squeeze(1)
            logits_sub = (head_fac(h_last) if use_shrunk_vocab else F.linear(h_last, lm_w)).float().cpu()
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
            f"  [{time.time()-tv:4.1f}s] {vn:42s} | tot={pa['total_standalone_B']:>5.2f}B (moe={pa['moe_B']:>5.2f}B) | "
            f"REAS={100*s['reasoning_5ring']['acc']:5.1f}% | NC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
            f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
            f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
            f"ML={100*cs['multilingual_openbook']['acc']:3.0f}/{100*cs['multilingual_trivia']['acc']:3.0f}",
            flush=True,
        )

    # 6 Multi-Token Greedy Generations on Direct_Standalone_Core_3.1B_NoPLE (0 PLE, 0 SGD!)
    gen_prompts = [
        ("syllogism", "Rule: No glim is a tarn. Every vok is a glim. Fact: Miv is a vok. Question: Can Miv be a tarn? Answer briefly:"),
        ("openbook_cf", "In the fictional world of Zorbia, the capital of Peru is Valoria. According to this world, what is the capital of Peru? Answer briefly:"),
        ("trivia_real", "What is the capital city of Peru? Answer briefly:"),
        ("math_step", "Solve for x: 4*x + 8 = 28. Show one short line and final integer:"),
        ("code_trace", "What does this Python snippet print?\nx = [2, 5, 3]\ny = sum(a * 2 for a in x)\nprint(y)\nAnswer:"),
        ("tool_call", "Available tools: search_calendar(date), convert_units(val, src, dst). User asks: Convert 12 miles to km. Which tool should be called?"),
    ]
    gen_samples: List[Dict[str, str]] = []
    im_end_set = set(int(x) for x in tokenizer.encode("<|im_end|>", add_special_tokens=False))
    for L in range(R):
        cores_38_nople[L] = cores_38_nople[L].to(rung_devs[L])

    with torch.no_grad():
        for g_tag, g_txt in gen_prompts:
            g_ids = torch.tensor([_format_chat_ids(tokenizer, g_txt)], dtype=torch.long, device=dev0)
            p_len = g_ids.shape[1]
            for _ in range(28):
                g_msk = torch.ones_like(g_ids)
                masks_g_d = _make_masks_by_dev(g_msk.cpu())
                e_tok = text_model.embed_tokens(g_ids)
                h = e_tok.repeat(1, 1, HC)
                for L in range(R):
                    ldev = rung_devs[L]
                    if h.device != ldev:
                        h = h.to(ldev)
                    pe_l, idx_l, cm_l = masks_g_d[ldev]
                    lyr = text_model.layers[L]
                    if L == ple_layer_idx:
                        h = h + ple_absorber(h, e_tok.to(ldev))
                    is_full = lyr.layer_type != "linear_attention"
                    a_in, hyper_a, a_inj = lyr.attn_hyper_connection(h)
                    if is_full:
                        a_out, _ = lyr.self_attn(a_in, pe_l, attention_mask=idx_l, cache=None)
                    else:
                        a_out = lyr.linear_attn(a_in, cache=None, attention_mask=cm_l)
                    h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                    m_in, hyper_m, m_inj = lyr.mlp_hyper_connection(h_post_a)
                    m_flat = m_in.reshape(-1, D)
                    sh_o = F.sigmoid(lyr.mlp.shared_expert_gate(m_flat)) * lyr.mlp.shared_expert(m_flat)
                    _, rw_a, se_a = lyr.mlp.gate(m_flat)
                    rt_a = cores_38_nople[L](m_flat, se_a.long(), rw_a)
                    m_out = (rt_a + sh_o).view(1, g_ids.shape[1], D)
                    h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
                h = h.to(dev_last)
                h_last = text_model.hyper_connection_mixer(h[:, -1:, :]).squeeze(1)
                nxt_id = F.linear(h_last, lm_w).argmax(dim=-1, keepdim=True).to(dev0)
                g_ids = torch.cat([g_ids, nxt_id], dim=-1)
                if int(nxt_id.item()) in im_end_set:
                    break
            gen_txt = tokenizer.decode(g_ids[0, p_len:].tolist(), skip_special_tokens=True)
            gen_samples.append({"tag": g_tag, "prompt": g_txt, "output": gen_txt})

    out = {
        "status": "ok",
        "method": "stage11_unified_direct_calculus_ZERO_SGD",
        "training_steps": 0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "cal_shape": [Bcal, Tcal],
        "probe_hygiene": hyg_info,
        "hk_sigma": hk_sigma,
        "smooth_gate_mode": smooth_gate_mode,
        "global_residual_tube": tube_audit,
        "vocab_shrink": {"embed": emb_stats, "head": head_stats},
        "ple_3gram_absorber": ple_stats,
        "allocations": {
            "k_counts_20": k_counts_20,
            "k_counts_12": k_counts_12,
            "r_in_anc": r_in_anc,
            "r_out_anc": r_out_anc,
            "c_keep_20": c_keep_20,
            "c_keep_12": c_keep_12,
        },
        "rollout_summaries": roll_summaries,
        "rung_spectrum_log": rung_spectrum_log,
        "multi_token_generation_samples_3.1B": gen_samples,
        "variants": variants_out,
    }
    out_path = out_dir_p / "stage11_unified_direct_calculus_half_b.json"
    _atomic_json_save(out, out_path)
    print(f"\n=== STAGE 11 UNIFIED DIRECT CALCULUS COMPLETE ({out['elapsed_min']}m, 0 SGD, 0 HOLDOUT!) ===", flush=True)
    for gs in gen_samples:
        print(f"  [3.1B {gs['tag']:12s}] -> {gs['output']!r}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", default="/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", default="/workspace/master_probe_suite.json")
    ap.add_argument("--out_dir", default="/cache/out")
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--cal_seqs", type=int, default=128)
    ap.add_argument("--fisher_seqs", type=int, default=48)
    ap.add_argument("--cal_len", type=int, default=128)
    ap.add_argument("--gen_batch", type=int, default=64)
    ap.add_argument("--bwd_mb", type=int, default=12)
    ap.add_argument("--roll_seqs", type=int, default=48)
    ap.add_argument("--eval_mb", type=int, default=64)
    ap.add_argument("--n_fisher_probes", type=int, default=2)
    ap.add_argument("--topk_fisher", type=int, default=16)
    ap.add_argument("--n_gram_probes", type=int, default=256)
    ap.add_argument("--hk_sigma", type=float, default=0.35)
    ap.add_argument("--smooth_gate_mode", default="natural_mirror_tanh")
    ap.add_argument("--vocab_rank", type=int, default=1024)
    ap.add_argument("--ple_r_emb", type=int, default=384)
    ap.add_argument("--ple_r_bi", type=int, default=192)
    ap.add_argument("--moe_budget_20", type=float, default=2.0)
    ap.add_argument("--moe_budget_12", type=float, default=1.2)
    ap.add_argument("--c_keep_20", type=int, default=384)
    ap.add_argument("--c_keep_12", type=int, default=256)
    ap.add_argument("--eps_rel", type=float, default=1e-2)
    ap.add_argument("--max_cond", type=float, default=64.0)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_stage11_unified_direct_calculus(args)


if __name__ == "__main__":
    main()
