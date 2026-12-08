#!/usr/bin/env python3
"""Phase 3: Coupled End-to-End `~3.6B` Standalone Smooth Reasoning Core (`0` Experts, `0` PLE Table!).

Zero-Exam-Prompt, Zero-Notch End-to-End Extraction (`Half-A = 0`, `Holdout = 0`, `TF32=False`):
  - Stage A1 (Zero-Exam-Prompt Blank-Chat Self-Walk):
      Uses ONLY Qwen4's own native chat template header (`<|im_start|>user\\n` / native system header)
      to let the frozen `56B` model (`PLE ON`) generate `512 x 256` (`131k` tokens) of its own natural
      interactive trajectories (zero human questions, zero external datasets, zero exam templates).
  - Stage A2 (Zero-Notch Background-Wall Adaptive Heat-Kernel Teacher):
      Streams all 40 layers of `Qwen4-35B-A3B` (`PLE ON`) using `compute_background_wall_sigma`
      (100% scale-invariant distance from active Parents back to neutral background mean — ZERO magic
      notches!). Evaluates `Base_56B_PLE_ON` and `Teacher_AdaptiveHK_BgWall` on `Half-B`, fits exact
      closed-form linear warm-starts `w_lin_init[0..39]`, and caches sparse Top-64 teacher log-probs
      + 4 intermediate anchor states (`L09, L19, L29, L39`) to disk (`~2 GB`).
  - Stage B (Coupled End-to-End `~3.63B` Standalone Smooth Core Solve):
      Deletes 100% of the `32.2B` 256-expert MoE AND 100% of the `20.5B` Layer-1 PLE table.
      Replaces every layer's MoE with ONE `CoupledSmoothSwiGLUBlock` (`H=6656`, bounded positive gate
      at exact analytical SiLU inflection `2.3994`, warm-started with `w_lin_init`) and optimizes all
      40 layers COUPLED END-TO-END via exact full-vocab Top-64 KL logit geometry + 4-anchor cosine/MSE
      alignment (strictly on the self-walk corpus — ZERO Half-B and ZERO Holdout touched!).
  - Stage C (Single Blind `Half-B` Exam + Multi-Token Generation Sanity Check + Standalone Checkpoint):
      Scores the locked `~3.63B` Standalone Smooth Core once on `Half-B` (`180` prompts), runs 10
      multi-token greedy generations (`32` tokens each) for direct inspection, and saves the standalone
      checkpoint to `/cache/out/qwen4_standalone_smooth_core_3.6B.pt`.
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
from torch.utils.checkpoint import checkpoint as grad_checkpoint

SEALED_DIR = Path(__file__).resolve().parent
CANVAS_DIR = SEALED_DIR.parent
BOUNDARY_DIR = CANVAS_DIR / "boundary"
for _p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(SEALED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase1_smoothness_physics_qwen4 import _run_experts_smooth_mode  # noqa: E402
from phase2_unified_smooth_core_qwen4 import _eval_batched, fit_closed_form_linear_gpu  # noqa: E402
from phase2b_unified_first_principles_core_qwen4 import (  # noqa: E402
    _apply_ple_inplace,
    _build_ple_helper_and_gather,
    _select_bos_start_id,
)
from pure_weight_physics_qwen4 import _score_clean_subfamilies  # noqa: E402
from run_qwen4_breakthrough_bets import _score_non_markdown_extra  # noqa: E402
from smooth_manifold_core import (  # noqa: E402
    CoupledSmoothSwiGLUBlock,
    adaptive_heat_kernel_smooth,
    build_weight_ellipsoid_geometry,
    compute_local_parent_wall_sigma,
    generate_antithetic_stencil,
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


def _build_native_chat_prefixes(tokenizer: Any, text_cfg: Any) -> Tuple[List[int], List[int]]:
    """Build pure structural Qwen4 chat-header prefixes (ZERO human questions, ZERO exam text).

    Both halves use Qwen4's native system header (which produced clean self-generated English
    reasoning & math in Stage 9 pre-check, avoiding raw-`<|im_start|>user` repetition loops):
      - Half 1: native system header + open user turn (model invents user query + assistant reply)
      - Half 2: native system header + empty user turn + direct non-thinking assistant turn
    """
    p_sys_usr = tokenizer.encode(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
        add_special_tokens=False,
    )
    p_sys_asst = tokenizer.encode(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
        add_special_tokens=False,
    )
    if not p_sys_usr:
        p_sys_usr = [_select_bos_start_id(tokenizer, text_cfg)]
    if not p_sys_asst:
        p_sys_asst = p_sys_usr
    return p_sys_usr, p_sys_asst


@torch.no_grad()
def generate_or_load_chat_selfwalk(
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
    """Generate (or load cached) blank-chat self-walk trajectories from untouched 56B (PLE ON)."""
    cache_file = out_dir / f"chat_selfwalk_{n_seqs}x{seq_len}_seed{seed}.pt"
    if cache_file.exists():
        blob = torch.load(cache_file, map_location="cpu", weights_only=True)
        ids_c = blob["ids"].long()
        mask_c = blob["mask"].long()
        samples = [tokenizer.decode(ids_c[i, :60].tolist(), skip_special_tokens=False) for i in range(min(4, ids_c.shape[0]))]
        print(f"[chat-selfwalk] loaded cached {cache_file} {tuple(ids_c.shape)}", flush=True)
        return ids_c, mask_c, samples

    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4m
    from safetensors import safe_open

    t0 = time.time()
    p_sys, p_usr = _build_native_chat_prefixes(tokenizer, text_cfg)
    eos_raw = getattr(text_cfg, "eos_token_id", None)
    eos_ids = list(eos_raw) if isinstance(eos_raw, (list, tuple)) else ([int(eos_raw)] if eos_raw is not None else [])
    eos_ids = [int(e) for e in eos_ids if e is not None]
    # Note: allow <|im_end|> so the model naturally finishes its own self-invented user turn
    # and transitions into <|im_start|>assistant\n! Only suppress hard <|endoftext|> termination.
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    im_end_set = set(int(x) for x in im_end_ids)
    suppress_ids = [e for e in eos_ids if e not in im_end_set]

    print(
        f"[chat-selfwalk] loading 56B text+PLE onto {dev} for {n_seqs}x{seq_len} blank-chat walk "
        f"(p_sys_len={len(p_sys)}, p_usr_len={len(p_usr)}, suppress={suppress_ids})...",
        flush=True,
    )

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
    print(f"[chat-selfwalk] 56B loaded in {time.time()-t0:.1f}s; probing native KV+DeltaNet cache...", flush=True)

    # Probe native `use_cache=True` on B=2, 2 steps (1s check) so we get 10x speedup if supported!
    use_cached = False
    try:
        probe_seq = torch.tensor([p_usr, p_usr], dtype=torch.long, device=dev)
        o0 = text_model(input_ids=probe_seq, use_cache=True)
        pkv = o0.past_key_values
        if pkv is not None:
            o1 = text_model(input_ids=probe_seq[:, -1:], past_key_values=pkv, use_cache=True)
            if o1.last_hidden_state.shape[1] == 1 and torch.isfinite(o1.last_hidden_state).all():
                use_cached = True
        del probe_seq, o0
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"[chat-selfwalk] native cache probe failed ({type(e).__name__}: {e}); using bounded uncached fallback", flush=True)
        use_cached = False

    # If uncached fallback, cap at 256 x 192 (~5 min) so Modal spend stays strictly bounded!
    eff_n_seqs = n_seqs if use_cached else min(n_seqs, 256)
    eff_seq_len = seq_len if use_cached else min(seq_len, 192)
    print(f"[chat-selfwalk] native_cache={use_cached} -> generating {eff_n_seqs}x{eff_seq_len}...", flush=True)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    temperature = 0.90
    top_p = 0.95

    def _sample_top_p(logits_bf: torch.Tensor) -> torch.Tensor:
        lf = logits_bf.float() / temperature
        for eid in suppress_ids:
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
        pick = torch.multinomial(filt_probs, num_samples=1, generator=gen)
        return sorted_idx.gather(-1, pick)

    all_ids = torch.empty((eff_n_seqs, eff_seq_len), dtype=torch.long)
    # Split half native system-chat header, half raw user-chat header (aligned batch prefix lengths!)
    n_half = eff_n_seqs // 2
    batch_specs = [
        (0, n_half, p_sys),
        (n_half, eff_n_seqs, p_usr),
    ]
    for seg_start, seg_end, pfx_ids in batch_specs:
        pfx_t = torch.tensor(pfx_ids, dtype=torch.long, device=dev)
        pfx_len = int(pfx_t.numel())
        n_new = eff_seq_len - pfx_len
        for b0 in range(seg_start, seg_end, gen_batch):
            b1 = min(b0 + gen_batch, seg_end)
            B = b1 - b0
            tb = time.time()
            seq = pfx_t.unsqueeze(0).expand(B, pfx_len).clone()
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
                nxt = _sample_top_p(F.linear(h_last, lm_w))
                seq = torch.cat([seq, nxt], dim=-1)
            all_ids[b0:b1] = seq.cpu()
            del seq, past
            torch.cuda.empty_cache()
            print(f"  [chat-selfwalk] {b1}/{eff_n_seqs} done in {time.time()-tb:.1f}s (cached={use_cached})", flush=True)

    del text_model, lm_w
    gc.collect()
    torch.cuda.empty_cache()

    # Deterministic permutation so train/val split mixes both system-chat and raw-user-chat evenly
    perm_rng = np.random.default_rng(seed)
    perm_idx = torch.from_numpy(perm_rng.permutation(eff_n_seqs))
    all_ids = all_ids[perm_idx]
    mask = torch.ones_like(all_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save under both exact and requested name for clean reuse
    torch.save({"ids": all_ids, "mask": mask}, cache_file)
    samples = [tokenizer.decode(all_ids[i, :60].tolist(), skip_special_tokens=False) for i in range(min(4, eff_n_seqs))]
    print(f"[chat-selfwalk] DONE in {time.time()-t0:.1f}s; sample snippets:", flush=True)
    for si, sn in enumerate(samples):
        print(f"    [{si}] {sn!r}", flush=True)
    return all_ids, mask, samples


class StandaloneSmoothMLP(nn.Module):
    """Drop-in replacement for Qwen4MoeTextSparseMoeBlock: Shared Expert + ONE Smooth SwiGLU (`0` MoE experts)."""

    def __init__(
        self,
        shared_expert: nn.Module,
        shared_expert_gate: nn.Module,
        d_model: int,
        h_dim: int = 6656,
        gate_mode: str = "natural_inflect_tanh",
    ) -> None:
        super().__init__()
        self.shared_expert = shared_expert
        self.shared_expert_gate = shared_expert_gate
        self.smooth_core = CoupledSmoothSwiGLUBlock(
            d_model=d_model,
            h_dim=h_dim,
            gate_mode=gate_mode,
            use_linear_skip=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, orig_shape[-1])
        sh_o = F.sigmoid(self.shared_expert_gate(x_flat)) * self.shared_expert(x_flat)
        sm_o = self.smooth_core(x_flat)
        return (sm_o + sh_o).view(orig_shape)


class Qwen4StandaloneSmoothCore(nn.Module):
    """True `~3.6B` Standalone Smooth Reasoning Core (`0` of 256 Experts, `0` of 20.5B PLE Table!)."""

    def __init__(
        self,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        layers: nn.ModuleList,
        mixer: nn.Module,
        rotary: nn.Module,
        text_cfg: Any,
        anchor_layers: Tuple[int, ...] = (9, 19, 29, 39),
    ) -> None:
        super().__init__()
        self.text_cfg = text_cfg
        self.hc_count = int(text_cfg.hc_count)
        self.d_model = int(text_cfg.hidden_size)
        self.anchor_layers = tuple(int(a) for a in anchor_layers)
        self.embed_tokens = nn.Embedding(embed_weight.shape[0], embed_weight.shape[1])
        self.embed_tokens.weight = nn.Parameter(embed_weight, requires_grad=False)
        self.lm_head_weight = nn.Parameter(lm_head_weight, requires_grad=False)
        self.layers = layers
        self.mixer = mixer
        self.rotary = rotary
        self.use_grad_checkpointing = False

    def _run_one_layer(
        self,
        layer: nn.Module,
        h: torch.Tensor,
        pe_cos: torch.Tensor,
        pe_sin: torch.Tensor,
        idx_mask: Any,
        conv_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        is_full = layer.layer_type != "linear_attention"
        a_in, hyper_a, a_inj = layer.attn_hyper_connection(h)
        if is_full:
            a_out, _ = layer.self_attn(a_in, (pe_cos, pe_sin), attention_mask=idx_mask, cache=None)
        else:
            a_out = layer.linear_attn(a_in, cache=None, attention_mask=conv_mask)
        h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
        m_out = layer.mlp(m_in)
        return hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

    def forward_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_anchors: bool = False,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

        B, T = input_ids.shape
        dev = input_ids.device
        x0 = self.embed_tokens(input_ids)
        dtype = x0.dtype
        h = x0.repeat(1, 1, self.hc_count)

        pos = torch.arange(T, device=dev).view(1, 1, -1).expand(3, B, -1)
        dx0 = torch.zeros((B, T, self.d_model), device=dev, dtype=dtype)
        pe_cos, pe_sin = self.rotary(dx0, pos)
        mk = {"config": self.text_cfg, "inputs_embeds": dx0, "attention_mask": attention_mask, "cache": None}
        idx_mask = create_compression_mask(**mk)
        conv_mask = create_recurrent_attention_mask(**mk)

        anchors: Dict[int, torch.Tensor] = {}
        anchor_set = set(self.anchor_layers)
        for l_idx, layer in enumerate(self.layers):
            if self.use_grad_checkpointing and self.training:
                def _ckpt_step(h_in: torch.Tensor, _lyr: nn.Module = layer) -> torch.Tensor:
                    return self._run_one_layer(_lyr, h_in, pe_cos, pe_sin, idx_mask, conv_mask)

                h = grad_checkpoint(_ckpt_step, h, use_reentrant=False)
            else:
                h = self._run_one_layer(layer, h, pe_cos, pe_sin, idx_mask, conv_mask)
            if return_anchors and l_idx in anchor_set:
                # Stream-averaged anchor representation [B, T, D]
                anchors[l_idx] = h.view(B, T, self.hc_count, self.d_model).mean(dim=-2)

        h_final = self.mixer(h)  # [B, T, D]
        return h_final, anchors


def chunked_topk_kl_loss(
    h_final: torch.Tensor,     # [N, D] student pre-head features (requires_grad)
    lm_w: torch.Tensor,        # [V, D] frozen lm_head
    t_ids: torch.Tensor,       # [N, K] teacher top-K token ids (long)
    t_probs: torch.Tensor,     # [N, K] teacher top-K normalized probs (fp32)
    chunk_size: int = 512,
) -> torch.Tensor:
    """Exact full-vocabulary KL(p_teacher_topK || p_student) computed in memory-safe chunks."""
    N = int(h_final.shape[0])
    total_kl = h_final.new_zeros((), dtype=torch.float32)
    for i0 in range(0, N, chunk_size):
        i1 = min(i0 + chunk_size, N)
        h_c = h_final[i0:i1]
        logits = F.linear(h_c.to(lm_w.dtype), lm_w).float()        # [c, V]
        log_z = torch.logsumexp(logits, dim=-1, keepdim=True)       # [c, 1]
        ids_c = t_ids[i0:i1]                                        # [c, K]
        tp_c = t_probs[i0:i1].float()                               # [c, K]
        s_logp = logits.gather(-1, ids_c) - log_z                   # [c, K]
        t_logp = tp_c.clamp_min(1e-12).log()
        kl_c = (tp_c * (t_logp - s_logp)).sum(dim=-1).sum()
        total_kl = total_kl + kl_c
    return total_kl / float(max(N, 1))


def anchor_alignment_loss(
    s_anchors: Dict[int, torch.Tensor],
    t_anchors: Dict[int, torch.Tensor],
    valid_mask: torch.Tensor,  # [B, T] bool
) -> torch.Tensor:
    """Scale-free coupled hidden alignment across anchor rungs (cosine + relative L2)."""
    losses = []
    for l_idx, sh in s_anchors.items():
        th = t_anchors[l_idx].to(device=sh.device, dtype=torch.float32)
        sv = sh[valid_mask].float()
        tv = th[valid_mask]
        cos_l = 1.0 - F.cosine_similarity(sv, tv, dim=-1).mean()
        rel_l2 = (sv - tv).pow(2).sum(dim=-1).mean() / tv.pow(2).sum(dim=-1).mean().clamp_min(1e-6)
        losses.append(cos_l + 0.5 * rel_l2)
    return sum(losses) / float(max(len(losses), 1))


def run_smoke_test() -> None:
    """Verify coupled end-to-end KL + anchor loss decreases monotonically on CPU with 0.0 determinism."""
    set_exact_det()
    N, D, V, K = 64, 32, 128, 16
    x = torch.randn(N, D)
    lm_w = torch.randn(V, D) * 0.2
    blk1 = CoupledSmoothSwiGLUBlock(D, h_dim=48, gate_mode="natural_inflect_tanh")
    blk2 = CoupledSmoothSwiGLUBlock(D, h_dim=48, gate_mode="natural_inflect_tanh")
    # Synthetic smooth teacher targets
    with torch.no_grad():
        t_h1 = x + 0.3 * torch.tanh(x)
        t_h2 = t_h1 + 0.3 * F.silu(t_h1)
        t_logits = F.linear(t_h2, lm_w)
        tv, ti = torch.topk(t_logits, K, dim=-1)
        tp = F.softmax(tv, dim=-1)

    opt = torch.optim.AdamW(list(blk1.parameters()) + list(blk2.parameters()), lr=1e-2)
    losses = []
    vm = torch.ones((1, N), dtype=torch.bool)
    for _ in range(25):
        h1 = x + blk1(x)
        h2 = h1 + blk2(h1)
        l_kl = chunked_topk_kl_loss(h2, lm_w, ti, tp, chunk_size=32)
        l_anc = anchor_alignment_loss({0: h1.unsqueeze(0), 1: h2.unsqueeze(0)}, {0: t_h1.unsqueeze(0), 1: t_h2.unsqueeze(0)}, vm)
        loss = l_kl + 0.5 * l_anc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.35, f"End-to-end smoke loss did not converge: {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(f"[phase3_end2end_smooth_core SMOKE PASS] loss {losses[0]:.4f} -> {losses[-1]:.4f} (ratio={losses[-1]/losses[0]:.3f})")


def run_phase3(args: argparse.Namespace) -> None:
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
    top_k_moe = int(getattr(text_cfg, "num_experts_per_tok", 8))
    mb = int(args.micro_batch)
    anchor_layers = (9, 19, 29, 39)

    # Sealed Half-B evaluation prompts ONLY (0 Half-A used, 0 Holdout touched!)
    _, prompts_b, rings = select_stratified_prompts(Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Bb, Tb = ids_b.shape

    # =========================================================================
    # STAGE A1: Zero-Exam-Prompt Blank-Chat Self-Walk Corpus
    # =========================================================================
    ids_cal, mask_cal, cal_samples = generate_or_load_chat_selfwalk(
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
    n_val_seqs = max(16, int(round(0.08 * Bcal)))
    n_tr_seqs = Bcal - n_val_seqs

    # =========================================================================
    # STAGE A2: Zero-Notch Background-Wall Adaptive Heat-Kernel Teacher Pass
    # =========================================================================
    t_a2 = time.time()
    teacher_cache_path = out_dir_p / f"phase3_teacher_wallmirror_{Bcal}x{Tcal}_k{args.topk_kl}.pt"
    base_halfb_res: Optional[Dict[str, Any]] = None
    teacher_halfb_res: Optional[Dict[str, Any]] = None
    teacher_sigma_log: List[Dict[str, float]] = []

    if teacher_cache_path.exists() and not args.recompute_teacher:
        print(f"[stage-A2] loading cached Adaptive-BgWall teacher targets from {teacher_cache_path}", flush=True)
        t_blob = torch.load(teacher_cache_path, map_location="cpu", weights_only=False)
        t_topk_ids = t_blob["topk_ids"]
        t_topk_probs = t_blob["topk_probs"]
        t_anchors = t_blob["anchors"]
        w_lin_inits = t_blob["w_lin_inits"]
        base_halfb_res = t_blob["base_halfb_res"]
        teacher_halfb_res = t_blob["teacher_halfb_res"]
        teacher_sigma_log = t_blob["teacher_sigma_log"]
        del t_blob
    else:
        print(
            f"[stage-A2] streaming 40-rung Zero-Notch Background-Wall Adaptive HK Teacher "
            f"(cal={Bcal}x{Tcal}, Half-B={Bb}x{Tb}, M_hk={args.n_hk_pairs})...",
            flush=True,
        )
        with torch.no_grad():
            emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
            w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
            step_e = max(1, w_emb.shape[0] // 4096)
            w_emb_sub = w_emb[::step_e][:4096].detach().clone()
            h_cal = F.embedding(ids_cal.to(dev), w_emb).repeat(1, 1, HC).cpu()
            h_b_base = F.embedding(ids_b.to(dev), w_emb).repeat(1, 1, HC).cpu()
            h_b_teach = h_b_base.clone()
            del w_emb, emb_sd
            torch.cuda.empty_cache()

            rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)

            def _make_pe(Bx: int, Tx: int) -> Tuple[torch.Tensor, torch.Tensor]:
                pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
                dx0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
                pe = rotary(dx0, pos)
                return (pe[0].cpu(), pe[1].cpu())

            pe_cal = _make_pe(Bcal, Tcal)
            pe_b = _make_pe(Bb, Tb)
            del rotary

        def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
            Bx, Tx = mask_sub.shape
            dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
            mk = {"config": text_cfg, "inputs_embeds": dx, "attention_mask": mask_sub.to(dev), "cache": None}
            return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

        t_anchors: Dict[int, torch.Tensor] = {}
        w_lin_inits: List[torch.Tensor] = []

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

            # Layer-1 PLE ON for the healthy 56B teacher!
            if layer.ple is not None:
                with torch.no_grad():
                    print(f"  [stage-A2 L{L:02d}] Gathering exact 1-pass sharded PLE for Half-B + self-walk...", flush=True)
                    ng_b, ng_cal = _build_ple_helper_and_gather(
                        cache_dir, wm, text_cfg, L, prefix, [ids_b, ids_cal], [mask_b, mask_cal], dtype=dtype
                    )
                    ple_m = layer.ple
                    _apply_ple_inplace(h_b_base, ng_b, mask_b, ple_m, _make_mb_masks, HC, D, mb, dev)
                    _apply_ple_inplace(h_b_teach, ng_b, mask_b, ple_m, _make_mb_masks, HC, D, mb, dev)
                    _apply_ple_inplace(h_cal, ng_cal, mask_cal, ple_m, _make_mb_masks, HC, D, mb, dev)
                    del ng_b, ng_cal
                    layer.ple = None

            is_full = layer.layer_type != "linear_attention"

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

                def _raw_moe(xin: torch.Tensor) -> torch.Tensor:
                    _, rw, se = layer.mlp.gate(xin)
                    return layer.mlp.experts(xin, se, rw)

                def _mirror_moe(xin: torch.Tensor) -> torch.Tensor:
                    _, rw, se = layer.mlp.gate(xin)
                    return _run_experts_smooth_mode(layer.mlp.experts, xin, se.long(), rw, gate_mode="natural_mirror_tanh")

                def _f_smooth_teacher(xin: torch.Tensor) -> torch.Tensor:
                    # Zero-Notch Coupled First-Principles Teacher:
                    # 1) Scale-invariant local Parent-wall Heat Kernel (`sigma_med ~ 0.22`, verified 83% REAS)
                    # 2) Exact analytical SiLU natural mirror gate (`|z_min| = 1.2785`, verified 84% non-md REAS & -50 pts ML Trivia!)
                    sig_loc = compute_local_parent_wall_sigma(layer.mlp.gate.weight, xin, geom_l, top_k=top_k_moe)
                    return adaptive_heat_kernel_smooth(_mirror_moe, xin, stencil_l, sig_loc)

                # Advance calibration stream through Zero-Notch Coupled Smooth Teacher & fit closed-form linear warm-start!
                xtx = torch.zeros((D, D), dtype=torch.float64, device=dev)
                xty = torch.zeros((D, D), dtype=torch.float64, device=dev)
                sig_meds: List[float] = []
                for i0 in range(0, Bcal, mb):
                    i1 = min(i0 + mb, Bcal)
                    B_sub = i1 - i0
                    hx = h_cal[i0:i1].to(dev)
                    pe_sub = (pe_cal[0][i0:i1].to(dev), pe_cal[1][i0:i1].to(dev))
                    idx_sub, cm_sub = _make_mb_masks(mask_cal[i0:i1])
                    a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
                    if is_full:
                        a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                    else:
                        a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)
                    h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
                    m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
                    m_flat = m_in.view(-1, D)
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

                    if i0 == 0:
                        s_diag = compute_local_parent_wall_sigma(layer.mlp.gate.weight, m_flat[:4096], geom_l, top_k=top_k_moe)
                        sig_meds.append(float(s_diag.median().item()))
                        sig_p90 = float(s_diag.quantile(0.90).item())

                    rt_o = _eval_batched(_f_smooth_teacher, m_flat, chunk=4096)
                    # Accumulate fp64 normal equations on training slice ONLY for closed-form linear warm-start
                    if i0 < n_tr_seqs:
                        tr_take = min(i1, n_tr_seqs) - i0
                        xf = m_in[:tr_take, 4:].reshape(-1, D).double()
                        yf = rt_o.view(B_sub, Tcal, D)[:tr_take, 4:].reshape(-1, D).double()
                        xtx += xf.T @ xf
                        xty += xf.T @ yf
                    m_out = (rt_o + sh_o).view(B_sub, Tcal, D)
                    h_cal[i0:i1] = (hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)).cpu()

                mean_d = float(torch.diagonal(xtx).mean().item())
                w_lin_l = torch.linalg.solve(
                    xtx + max(0.5 * mean_d, 1e-6) * torch.eye(D, dtype=torch.float64, device=dev), xty
                ).T.to(dtype=dtype).cpu()
                w_lin_inits.append(w_lin_l)
                teacher_sigma_log.append({
                    "layer": L,
                    "sigma_bg_med": round(sig_meds[0], 4),
                    "sigma_bg_p90": round(sig_p90, 4),
                })

                if L in anchor_layers:
                    # Save stream-mean teacher anchor [Bcal, Tcal, D] in bf16
                    t_anchors[L] = h_cal.view(Bcal, Tcal, HC, D).mean(dim=-2).to(dtype=dtype).clone()

                # Advance Half-B Base and Adaptive BgWall Teacher
                for h_buf, is_t in ((h_b_base, False), (h_b_teach, True)):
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
                        rt_act = _f_smooth_teacher(m_flat[active]) if is_t else _raw_moe(m_flat[active])
                        rt_o = torch.zeros_like(m_flat)
                        rt_o[active] = rt_act
                        m_out = (rt_o + sh_o).view(B_sub, Tb, D)
                        h_buf[i0:i1] = (hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)).cpu()

            del layer, geom_l, stencil_l
            gc.collect()
            torch.cuda.empty_cache()
            if L % 8 == 0 or L in (0, 1, 39):
                sl = teacher_sigma_log[-1]
                print(
                    f"  [stage-A2 L{L:02d}/{R-1}] dt={time.time()-tl:.1f}s | "
                    f"sigma_bg(med={sl['sigma_bg_med']:.3f}, p90={sl['sigma_bg_p90']:.3f})",
                    flush=True,
                )

        # Compute exact sparse Top-K teacher probabilities & Half-B teacher scores
        with torch.no_grad():
            tail_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.hyper_connection_mixer.", "lm_head.weight"], device=str(dev))
            mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
            mixer.load_state_dict(
                {k[len("model.language_model.hyper_connection_mixer.") :]: v for k, v in tail_sd.items() if k.startswith("model.language_model.hyper_connection_mixer.")},
                strict=True,
            )
            mixer = mixer.to(device=dev, dtype=dtype).eval()
            lm_w = tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)

            # Half-B reference scores
            idx_last = last_b.to(dev).view(Bb, 1, 1).expand(Bb, 1, HC * D)
            for tag, h_buf in (("base", h_b_base), ("teacher", h_b_teach)):
                h_last = h_buf.to(dev).gather(1, idx_last)
                logits_b = F.linear(mixer(h_last).squeeze(1), lm_w).float()
                sc = _score_logits_half_b(logits_b, prompts_b, ans_b, rings, tokenizer)
                sc["non_markdown_diag"] = _score_non_markdown_extra(logits_b, prompts_b, ans_b, tokenizer)
                sc["clean_subfamilies"] = _score_clean_subfamilies(logits_b, prompts_b, ans_b)
                if tag == "base":
                    base_halfb_res = sc
                else:
                    teacher_halfb_res = sc

            # Sparse Top-K teacher probabilities on calibration corpus (in small chunks -> tiny VRAM)
            K = int(args.topk_kl)
            t_topk_ids = torch.empty((Bcal, Tcal, K), dtype=torch.int32)
            t_topk_probs = torch.empty((Bcal, Tcal, K), dtype=torch.float16)
            for i0 in range(0, Bcal, 8):
                i1 = min(i0 + 8, Bcal)
                hf = mixer(h_cal[i0:i1].to(dev))  # [b, T, D]
                logits_c = F.linear(hf, lm_w).float()
                tv, ti = torch.topk(logits_c, K, dim=-1)
                tp = F.softmax(tv, dim=-1)
                t_topk_ids[i0:i1] = ti.to(torch.int32).cpu()
                t_topk_probs[i0:i1] = tp.to(torch.float16).cpu()
                del hf, logits_c, tv, ti, tp

            del mixer, lm_w, tail_sd, h_cal, h_b_base, h_b_teach
            gc.collect()
            torch.cuda.empty_cache()

        torch.save(
            {
                "topk_ids": t_topk_ids,
                "topk_probs": t_topk_probs,
                "anchors": t_anchors,
                "w_lin_inits": w_lin_inits,
                "base_halfb_res": base_halfb_res,
                "teacher_halfb_res": teacher_halfb_res,
                "teacher_sigma_log": teacher_sigma_log,
            },
            teacher_cache_path,
        )
        sb = base_halfb_res["summary"]
        st = teacher_halfb_res["summary"]
        cst = teacher_halfb_res["clean_subfamilies"]
        print(
            f"[stage-A2 DONE in {(time.time()-t_a2)/60:.1f}m] "
            f"Base56B REAS={100*sb['reasoning_5ring']['acc']:.1f}% TRIV={100*sb['trivia_ring4']['acc']:.1f}% | "
            f"Teacher_AdaptiveWallMirror (0 notches, med_sig={np.mean([x['sigma_bg_med'] for x in teacher_sigma_log]):.3f}) "
            f"REAS={100*st['reasoning_5ring']['acc']:.1f}% CF={100*st['twins_counterfactual_openbook']['acc']:.1f}% "
            f"TRIV={100*st['trivia_ring4']['acc']:.1f}% ML_OB={100*cst['multilingual_openbook']['acc']:.1f}% "
            f"ML_TR={100*cst['multilingual_trivia']['acc']:.1f}%",
            flush=True,
        )
        # Hard safety guard: NEVER spend training minutes on a broken teacher!
        if st["reasoning_5ring"]["acc"] < 0.72:
            raise RuntimeError(f"HARD STOP: Teacher REAS={st['reasoning_5ring']['acc']:.3f} < 0.72; aborting before Stage B!")

    # =========================================================================
    # STAGE B: Assemble & Train ONE Coupled End-to-End `~3.6B` Standalone Core
    #          (`0` Experts, `0` `20.5B` PLE Table!)
    # =========================================================================
    t_b = time.time()
    print(
        f"[stage-B] assembling TRUE standalone Smooth Core (H={args.core_h}, gate={args.gate_mode}, 0 experts, PLE=OFF)...",
        flush=True,
    )
    with torch.no_grad():
        emb_tail_sd = load_tensors_by_prefix(
            cache_dir,
            wm,
            ["model.language_model.embed_tokens.weight", "model.language_model.hyper_connection_mixer.", "lm_head.weight"],
            device=str(dev),
        )
        w_emb = emb_tail_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
        lm_w = emb_tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)
        mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
        mixer.load_state_dict(
            {k[len("model.language_model.hyper_connection_mixer.") :]: v for k, v in emb_tail_sd.items() if k.startswith("model.language_model.hyper_connection_mixer.")},
            strict=True,
        )
        mixer = mixer.to(device=dev, dtype=dtype)
        del emb_tail_sd

        student_layers = nn.ModuleList()
        for L in range(R):
            prefix = f"model.language_model.layers.{L}."
            # Load ONLY non-expert, non-PLE weights for rung L (tiny ~20M params/layer!)
            sd_raw = load_tensors_by_prefix(
                cache_dir,
                wm,
                [prefix],
                exclude_substrings=("ngram_embedding.shard_", ".mlp.experts.", ".mlp.gate.", ".ple."),
                device=str(dev),
            )
            sd_local = {
                k[len(prefix) :]: (v if ("A_log" in k or "dt_bias" in k) else v.to(dtype=dtype))
                for k, v in sd_raw.items()
            }
            del sd_raw

            with torch.device("meta"):
                layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=L)
            # Strip 20.5B PLE and 32.2B MoE experts completely!
            layer.ple = None
            layer.mlp.experts = None
            layer.mlp.gate = None
            layer.load_state_dict(sd_local, strict=False, assign=True)
            del sd_local

            # Build drop-in SmoothCoreMLP warm-started from closed-form linear operator!
            sm_mlp = StandaloneSmoothMLP(
                shared_expert=layer.mlp.shared_expert,
                shared_expert_gate=layer.mlp.shared_expert_gate,
                d_model=D,
                h_dim=args.core_h,
                gate_mode=args.gate_mode,
            ).to(device=dev, dtype=dtype)
            sm_mlp.smooth_core.w_lin.weight.copy_(w_lin_inits[L].to(device=dev, dtype=dtype))
            layer.mlp = sm_mlp
            student_layers.append(layer)

        rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)
        student = Qwen4StandaloneSmoothCore(
            embed_weight=w_emb,
            lm_head_weight=lm_w,
            layers=student_layers,
            mixer=mixer,
            rotary=rotary,
            text_cfg=text_cfg,
            anchor_layers=anchor_layers,
        )
        # Keep trainable weights in fp32 master precision (run forward under bf16 autocast!) so
        # gentle 3e-5 coupled backbone updates never underflow bf16 mantissa (~49 GB / 141 GB H200).
        student.layers.float()
        student.mixer.float()
        del w_lin_inits
        torch.cuda.empty_cache()

    total_params_B = round(sum(p.numel() for p in student.parameters()) / 1e9, 3)
    core_params_list: List[nn.Parameter] = []
    backbone_params_list: List[nn.Parameter] = []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if ".smooth_core." in name:
            core_params_list.append(p)
        else:
            backbone_params_list.append(p)

    core_params_B = round(sum(p.numel() for p in core_params_list) / 1e9, 3)
    backbone_train_B = round(sum(p.numel() for p in backbone_params_list) / 1e9, 3)
    print(
        f"[stage-B] STANDALONE CORE READY: total={total_params_B:.3f}B "
        f"(smooth_core={core_params_B:.3f}B, coupled_backbone={backbone_train_B:.3f}B, frozen_vocab={total_params_B - core_params_B - backbone_train_B:.3f}B; "
        f"0 experts, 0 PLE table!)",
        flush=True,
    )

    # Evaluate blind val KL BEFORE training (warm-start baseline)
    valid_mask_cal = torch.ones((Bcal, Tcal), dtype=torch.bool)
    valid_mask_cal[:, :4] = False

    use_amp = dev.type == "cuda"

    @torch.no_grad()
    def _eval_blind_val() -> Tuple[float, float]:
        student.eval()
        kl_sum, anc_sum, n_b = 0.0, 0.0, 0
        for v0 in range(n_tr_seqs, Bcal, args.train_mb):
            v1 = min(v0 + args.train_mb, Bcal)
            ids_v = ids_cal[v0:v1].to(dev)
            msk_v = mask_cal[v0:v1].to(dev)
            vm_v = valid_mask_cal[v0:v1].to(dev)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                hf, anc_s = student.forward_features(ids_v, msk_v, return_anchors=True)
            kl_v = chunked_topk_kl_loss(
                hf[vm_v],
                student.lm_head_weight,
                t_topk_ids[v0:v1].to(dev).long()[vm_v],
                t_topk_probs[v0:v1].to(dev).float()[vm_v],
                chunk_size=512,
            )
            anc_t_sub = {k: t_anchors[k][v0:v1] for k in anchor_layers}
            anc_v = anchor_alignment_loss(anc_s, anc_t_sub, vm_v)
            kl_sum += float(kl_v.item())
            anc_sum += float(anc_v.item())
            n_b += 1
        return kl_sum / max(n_b, 1), anc_sum / max(n_b, 1)

    init_kl, init_anc = _eval_blind_val()
    print(f"[stage-B] step=0 (linear warm-start) | blind_val_kl={init_kl:.4f} | blind_val_anc={init_anc:.4f}", flush=True)

    # Differential AdamW: fast on new smooth_core, 10x gentler on coupled backbone (preserves Attention Bookmarks!)
    opt = torch.optim.AdamW(
        [
            {"params": core_params_list, "lr": args.lr_core, "weight_decay": 1e-2},
            {"params": backbone_params_list, "lr": args.lr_backbone, "weight_decay": 1e-3},
        ],
        betas=(0.9, 0.95),
    )

    grad_accum = max(1, args.eff_batch // args.train_mb)
    steps_per_ep = max(1, math.ceil(n_tr_seqs / args.eff_batch))
    tot_steps = max(1, args.epochs * steps_per_ep)
    warmup_steps = max(2, int(round(0.06 * tot_steps)))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, tot_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    student.use_grad_checkpointing = True
    train_log: List[Dict[str, Any]] = [{"epoch": 0, "step": 0, "val_kl": round(init_kl, 4), "val_anc": round(init_anc, 4)}]

    gen_tr = np.random.default_rng(2026)
    global_step = 0
    best_val_kl = init_kl
    best_ckpt_path = out_dir_p / "qwen4_standalone_smooth_core_3.6B.pt"

    for ep in range(1, args.epochs + 1):
        elapsed_train_min = (time.time() - t_b) / 60.0
        if elapsed_train_min >= args.max_train_min:
            print(f"[stage-B] reached wall-clock cap {elapsed_train_min:.1f}m >= {args.max_train_min:.1f}m; stopping cleanly.", flush=True)
            break
        student.train()
        order = gen_tr.permutation(n_tr_seqs)
        ep_kl, ep_anc, ep_steps = 0.0, 0.0, 0
        opt.zero_grad(set_to_none=True)
        accum_cnt = 0

        for i0 in range(0, n_tr_seqs, args.train_mb):
            idx = order[i0 : i0 + args.train_mb]
            idx_t = torch.from_numpy(idx)
            ids_mb = ids_cal[idx_t].to(dev)
            msk_mb = mask_cal[idx_t].to(dev)
            vm_mb = valid_mask_cal[idx_t].to(dev)

            with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                hf, anc_s = student.forward_features(ids_mb, msk_mb, return_anchors=True)
                l_kl = chunked_topk_kl_loss(
                    hf[vm_mb],
                    student.lm_head_weight,
                    t_topk_ids[idx_t].to(dev).long()[vm_mb],
                    t_topk_probs[idx_t].to(dev).float()[vm_mb],
                    chunk_size=512,
                )
                anc_t_sub = {k: t_anchors[k][idx_t] for k in anchor_layers}
                l_anc = anchor_alignment_loss(anc_s, anc_t_sub, vm_mb)
                loss = (l_kl + args.lambda_anc * l_anc) / float(grad_accum)
            loss.backward()

            ep_kl += float(l_kl.item())
            ep_anc += float(l_anc.item())
            accum_cnt += 1

            if accum_cnt == grad_accum or (i0 + args.train_mb) >= n_tr_seqs:
                torch.nn.utils.clip_grad_norm_(core_params_list + backbone_params_list, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                ep_steps += 1
                accum_cnt = 0

                if (time.time() - t_b) / 60.0 >= args.max_train_min:
                    break

        val_kl, val_anc = _eval_blind_val()
        rec = {
            "epoch": ep,
            "step": global_step,
            "train_kl": round(ep_kl / max(ep_steps * grad_accum, 1), 4),
            "train_anc": round(ep_anc / max(ep_steps * grad_accum, 1), 4),
            "val_kl": round(val_kl, 4),
            "val_anc": round(val_anc, 4),
            "elapsed_train_min": round((time.time() - t_b) / 60.0, 2),
        }
        train_log.append(rec)
        print(
            f"[stage-B ep={ep:02d}/{args.epochs} step={global_step:03d}] "
            f"tr_kl={rec['train_kl']:.4f} tr_anc={rec['train_anc']:.4f} | "
            f"val_kl={rec['val_kl']:.4f} val_anc={rec['val_anc']:.4f} | t={rec['elapsed_train_min']:.1f}m",
            flush=True,
        )
        if val_kl < best_val_kl:
            best_val_kl = val_kl
            # Save best standalone bf16 weights cleanly on volume (~7.3 GB)
            torch.save(
                {k: (v.detach().to(dtype=dtype).cpu() if (v.is_floating_point() and "A_log" not in k and "dt_bias" not in k) else v.detach().cpu()) for k, v in student.state_dict().items()},
                best_ckpt_path,
            )

    # Reload best blind-val checkpoint before the ONE blind Half-B exam!
    if best_ckpt_path.exists():
        best_sd = torch.load(best_ckpt_path, map_location=dev, weights_only=True)
        student.load_state_dict(best_sd, strict=True)
        del best_sd
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE C: Single Blind Half-B Evaluation + Multi-Token Generation Check
    # =========================================================================
    student.eval()
    student.use_grad_checkpointing = False
    with torch.no_grad():
        logits_all = []
        for i0 in range(0, Bb, mb):
            i1 = min(i0 + mb, Bb)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                hf_b, _ = student.forward_features(ids_b[i0:i1].to(dev), mask_b[i0:i1].to(dev), return_anchors=False)
            idx_l = last_b[i0:i1].to(dev).view(i1 - i0, 1, 1).expand(i1 - i0, 1, D)
            h_last = hf_b.gather(1, idx_l).squeeze(1)
            logits_all.append(F.linear(h_last.to(student.lm_head_weight.dtype), student.lm_head_weight).float().cpu())
        logits_student = torch.cat(logits_all, dim=0)

        student_res = _score_logits_half_b(logits_student, prompts_b, ans_b, rings, tokenizer)
        student_res["non_markdown_diag"] = _score_non_markdown_extra(logits_student, prompts_b, ans_b, tokenizer)
        student_res["clean_subfamilies"] = _score_clean_subfamilies(logits_student, prompts_b, ans_b)
        student_res["param_accounting"] = {
            "active_core_B": total_params_B,
            "total_standalone_B": total_params_B,
            "experts_kept": 0,
            "ple_kept": False,
        }

        # 6 real multi-token greedy generation sanity checks (24 tokens each) on the ~3.6B standalone core!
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
        for g_tag, g_txt in gen_prompts:
            g_ids = torch.tensor([_format_chat_ids(tokenizer, g_txt)], dtype=torch.long, device=dev)
            p_len = g_ids.shape[1]
            for _ in range(24):
                g_msk = torch.ones_like(g_ids)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                    hf_g, _ = student.forward_features(g_ids, g_msk, return_anchors=False)
                nxt_id = F.linear(hf_g[:, -1, :].to(student.lm_head_weight.dtype), student.lm_head_weight).argmax(dim=-1, keepdim=True)
                g_ids = torch.cat([g_ids, nxt_id], dim=-1)
                if int(nxt_id.item()) in im_end_set:
                    break
            gen_txt = tokenizer.decode(g_ids[0, p_len:].tolist(), skip_special_tokens=True)
            gen_samples.append({"tag": g_tag, "prompt": g_txt, "output": gen_txt})

    base_halfb_res["param_accounting"] = {"active_core_B": 34.01, "total_standalone_B": 54.49, "experts_kept": 256, "ple_kept": True}
    teacher_halfb_res["param_accounting"] = {"active_core_B": 34.01, "total_standalone_B": 54.49, "experts_kept": 256, "ple_kept": True}

    variants_out = {
        "Base_56B_PLE_ON": base_halfb_res,
        "Teacher_AdaptiveWall_Mirror": teacher_halfb_res,
        f"Core_E2E_Standalone_NoPLE_{total_params_B:.2f}B": student_res,
    }
    out = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "cal_selfwalk_shape": [Bcal, Tcal],
        "cal_sample_snippets": cal_samples,
        "standalone_total_params_B": total_params_B,
        "core_h": args.core_h,
        "gate_mode": args.gate_mode,
        "teacher_sigma_summary": {
            "mean_sigma_bg_med": round(float(np.mean([x["sigma_bg_med"] for x in teacher_sigma_log])), 4),
            "mean_sigma_bg_p90": round(float(np.mean([x["sigma_bg_p90"] for x in teacher_sigma_log])), 4),
        },
        "teacher_sigma_log": teacher_sigma_log,
        "train_log": train_log,
        "multi_token_generation_samples": gen_samples,
        "variants": variants_out,
    }
    out_path = out_dir_p / "stage9_phase3_e2e_standalone_core_half_b.json"
    _atomic_json_save(out, out_path)

    print(f"\n=== PHASE 3 END-TO-END STANDALONE CORE COMPLETE ({out['elapsed_min']}m, 0 Half-A, 0 Holdout!) ===", flush=True)
    for vn, vd in variants_out.items():
        s = vd["summary"]
        cs = vd["clean_subfamilies"]
        pa = vd["param_accounting"]
        print(
            f"  {vn:42s} | tot={pa['total_standalone_B']:>5.2f}B | REAS5={100*s['reasoning_5ring']['acc']:5.1f}% | "
            f"NON_CALC={100*cs['non_calc_reasoning_4ring']['acc']:5.1f}% | "
            f"CALC={100*cs['mental_calc_math_ring2a']['acc']:5.1f}% | "
            f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
            f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
            f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% | "
            f"ML_OB={100*cs['multilingual_openbook']['acc']:5.1f}% vs ML_TR={100*cs['multilingual_trivia']['acc']:5.1f}%",
            flush=True,
        )
    print("\n=== MULTI-TOKEN GENERATION SAMPLES (TRUE STANDALONE CORE) ===", flush=True)
    for gs in gen_samples:
        print(f"  [{gs['tag']:12s}] -> {gs['output']!r}", flush=True)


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
    ap.add_argument("--cal_seqs", type=int, default=512)
    ap.add_argument("--cal_len", type=int, default=256)
    ap.add_argument("--gen_batch", type=int, default=64)
    ap.add_argument("--topk_kl", type=int, default=64)
    ap.add_argument("--core_h", type=int, default=3840)
    ap.add_argument("--gate_mode", default="natural_inflect_tanh")
    ap.add_argument("--train_mb", type=int, default=8)
    ap.add_argument("--eff_batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr_core", type=float, default=3e-4)
    ap.add_argument("--lr_backbone", type=float, default=3e-5)
    ap.add_argument("--lambda_anc", type=float, default=0.5)
    ap.add_argument("--max_train_min", type=float, default=14.0)
    ap.add_argument("--recompute_teacher", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_phase3(args)


if __name__ == "__main__":
    main()
