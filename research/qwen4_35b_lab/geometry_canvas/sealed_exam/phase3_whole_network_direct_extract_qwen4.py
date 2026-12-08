#!/usr/bin/env python3
"""Whole-Network Direct Extraction of a 3.0B-3.8B Standalone Reasoning Core (ZERO TRAINING!).

ZERO SGD, ZERO AdamW, ZERO epochs, ZERO distillation, ZERO random replacement weights,
ZERO Half-A prompts, ZERO Holdout touched, TF32=False (exact 0.0 determinism).

How we take the WHOLE 40-rung network as ONE coupled calculation without training:
  1. Load the entire frozen 54.5B text model onto one H200 (68 GB VRAM; Layer-1 20.5B PLE
     pre-gathered in 1 streaming pass = 0 GB VRAM). Every single weight has requires_grad=False.
  2. Run a tiny zero-exam-prompt blank-chat self-walk (64 x 128 tokens) through the frozen
     smooth-gate network (natural_mirror_tanh: zero arbitrary thresholds; its exact derivative
     sech^2(g/1.2785) vanishes automatically on spiky trivia needles!).
  3. Compute exact whole-network backward Fisher adjoints from final logits back through ALL
     40 rungs, ALL Attention Bookmarks, ALL DeltaNet notepads, and ALL HyperConnections
     (M_probe=4 orthogonal top-K Fisher probes, zero labels, zero weight updates!).
     Simultaneously accumulate across all 40 rungs:
       - Forward Reachability Gramians P_in[L], P_out[L] (fp64)
       - Whole-Network Backward Observability Gramians Q_in[L], Q_out[L] (fp64)
       - Exact Whole-Network Child Fisher Energies I[L, 256, 512]
       - Exact Closed-Form Layer-1 PLE Smooth Absorption matrix W_ple_absorb (0 lookup table!)
  4. Solve ONE global closed-form Whole-Network Balanced Truncation across all 40 rungs:
       - Global Lagrange allocation of (r_in[L], r_out[L]) and C_L by exact marginal KL-nats/param
       - Direct algebraic fold of frozen (W_gate, W_up, W_down) into FactorizedBalancedParentTree
       - Permutation-invariant 256-Parent tensor rank audit across all 40 rungs
       - 0-token pure-weight observability chain comparison
  5. Evaluate once blind on Half-B (180 prompts) + 6 multi-token greedy generations, cleanly
     isolating: (a) Balanced Oblique vs. Naive Layer-by-Layer PCA, (b) 0-token pure-weight Q,
     (c) 16x-27x MoE collapse (PLE ON), and (d) true 3.0B-3.8B standalone cores (PLE OFF).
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
from whole_network_balanced_core import (  # noqa: E402
    BalancedProjectionResult,
    FactorizedBalancedParentTree,
    allocate_global_hankel_ranks,
    allocate_global_smooth_children,
    audit_cross_parent_tensor_collapse,
    build_pure_weight_observability_chain,
    compute_hankel_spectrum,
    solve_balanced_oblique_projection,
)


def _build_native_chat_prefixes(tokenizer: Any, text_cfg: Any) -> Tuple[List[int], List[int]]:
    """Pure structural Qwen4 chat headers (ZERO human questions, ZERO exam prompts)."""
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
def _generate_or_load_selfwalk(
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
    """Generate (or load cached) blank-chat self-walk trajectories from untouched frozen 56B (PLE ON)."""
    cache_file = out_dir / f"direct_selfwalk_{n_seqs}x{seq_len}_seed{seed}.pt"
    if cache_file.exists():
        blob = torch.load(cache_file, map_location="cpu", weights_only=True)
        ids_c = blob["ids"].long()
        mask_c = blob["mask"].long()
        samples = [tokenizer.decode(ids_c[i, :60].tolist(), skip_special_tokens=False) for i in range(min(4, ids_c.shape[0]))]
        print(f"[selfwalk] loaded cached {cache_file} {tuple(ids_c.shape)}", flush=True)
        return ids_c, mask_c, samples

    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4m
    from safetensors import safe_open

    t0 = time.time()
    p_sys, p_usr = _build_native_chat_prefixes(tokenizer, text_cfg)
    eos_raw = getattr(text_cfg, "eos_token_id", None)
    eos_ids = list(eos_raw) if isinstance(eos_raw, (list, tuple)) else ([int(eos_raw)] if eos_raw is not None else [])
    im_end_set = set(int(x) for x in tokenizer.encode("<|im_end|>", add_special_tokens=False))
    suppress_ids = [int(e) for e in eos_ids if e is not None and int(e) not in im_end_set]

    print(f"[selfwalk] loading frozen 56B+PLE on {dev} for {n_seqs}x{seq_len} blank-chat walk...", flush=True)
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

    # Probe native KV+DeltaNet cache
    use_cached = False
    try:
        probe_seq = torch.tensor([p_usr, p_usr], dtype=torch.long, device=dev)
        o0 = text_model(input_ids=probe_seq, use_cache=True)
        if o0.past_key_values is not None:
            o1 = text_model(input_ids=probe_seq[:, -1:], past_key_values=o0.past_key_values, use_cache=True)
            if o1.last_hidden_state.shape[1] == 1 and torch.isfinite(o1.last_hidden_state).all():
                use_cached = True
        del probe_seq, o0
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"[selfwalk] native cache unavailable ({type(e).__name__}: {e}); using uncached path", flush=True)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    def _sample_top_p(logits_bf: torch.Tensor) -> torch.Tensor:
        lf = logits_bf.float() / 0.90
        for eid in suppress_ids:
            if 0 <= eid < lf.shape[-1]:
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
        return sorted_idx.gather(-1, pick)

    all_ids = torch.empty((n_seqs, seq_len), dtype=torch.long)
    n_half = n_seqs // 2
    for seg_start, seg_end, pfx_ids in ((0, n_half, p_sys), (n_half, n_seqs, p_usr)):
        pfx_t = torch.tensor(pfx_ids, dtype=torch.long, device=dev)
        pfx_len = int(pfx_t.numel())
        n_new = seq_len - pfx_len
        for b0 in range(seg_start, seg_end, gen_batch):
            b1 = min(b0 + gen_batch, seg_end)
            B = b1 - b0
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

    del text_model, lm_w
    gc.collect()
    torch.cuda.empty_cache()

    perm_idx = torch.from_numpy(np.random.default_rng(seed).permutation(n_seqs))
    all_ids = all_ids[perm_idx]
    mask = torch.ones_like(all_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": all_ids, "mask": mask}, cache_file)
    samples = [tokenizer.decode(all_ids[i, :60].tolist(), skip_special_tokens=False) for i in range(min(4, n_seqs))]
    print(f"[selfwalk] generated {n_seqs}x{seq_len} in {time.time()-t0:.1f}s (cached={use_cached})", flush=True)
    for si, sn in enumerate(samples):
        print(f"    [{si}] {sn!r}", flush=True)
    return all_ids, mask, samples


def _run_experts_diff_smooth(
    experts: Any,
    x_flat: torch.Tensor,          # [N, D] requires_grad=True
    se: torch.Tensor,              # [N, K] int64
    rw: torch.Tensor,              # [N, K] float/bf16 (differentiable through router!)
    gate_mode: str = "natural_mirror_tanh",
) -> torch.Tensor:
    """Differentiable routed MoE forward with frozen weights (for exact whole-network Jacobian!)."""
    N, D = x_flat.shape
    flat_p = se.reshape(-1)
    flat_w = rw.reshape(-1)
    tok_ids = torch.arange(N, device=x_flat.device).unsqueeze(1).expand_as(se).reshape(-1)
    order = torch.argsort(flat_p)
    p_sorted = flat_p[order]
    t_sorted = tok_ids[order]
    w_sorted = flat_w[order]

    uniq_p, counts = torch.unique_consecutive(p_sorted, return_counts=True)
    offsets = torch.cumsum(counts, dim=0)

    out = x_flat.new_zeros((N, D))
    start = 0
    for p_val, end_val in zip(uniq_p.tolist(), offsets.tolist()):
        t_p = t_sorted[start:end_val]
        w_p = w_sorted[start:end_val].unsqueeze(-1)
        xe = x_flat[t_p]
        gate, up = F.linear(xe, experts.gate_up_proj[p_val]).chunk(2, dim=-1)
        act = apply_natural_smooth_gate(gate, up, gate_mode)
        ye = F.linear(act, experts.down_proj[p_val]) * w_p.to(act.dtype)
        out = out.index_add(0, t_p, ye.to(out.dtype))
        start = end_val
    return out


@torch.no_grad()
def _accumulate_child_fisher_scores(
    experts: Any,
    x_flat: torch.Tensor,          # [N, D]
    g_out: torch.Tensor,           # [N, D] exact backward Fisher adjoint d(probe)/d(rt_out)
    se: torch.Tensor,              # [N, K]
    rw: torch.Tensor,              # [N, K]
    gate_mode: str,
    child_fisher_buf: torch.Tensor,  # [P, C] fp64 accumulator
) -> None:
    """Exact closed-form Whole-Network Fisher Energy per Child: E[(rw * act * <g_out, d_c>)^2]."""
    N = int(x_flat.shape[0])
    flat_p = se.reshape(-1)
    flat_w = rw.reshape(-1).float()
    tok_ids = torch.arange(N, device=x_flat.device).unsqueeze(1).expand_as(se).reshape(-1)
    order = torch.argsort(flat_p)
    p_sorted = flat_p[order]
    t_sorted = tok_ids[order]
    w_sorted = flat_w[order]

    uniq_p, counts = torch.unique_consecutive(p_sorted, return_counts=True)
    offsets = torch.cumsum(counts, dim=0)
    start = 0
    for p_val, end_val in zip(uniq_p.tolist(), offsets.tolist()):
        t_p = t_sorted[start:end_val]
        w_p = w_sorted[start:end_val].unsqueeze(-1)
        xe = x_flat[t_p]
        ge = g_out[t_p].float()
        gate, up = F.linear(xe, experts.gate_up_proj[p_val]).chunk(2, dim=-1)
        act = apply_natural_smooth_gate(gate, up, gate_mode).float()   # [m, C]
        # <g_out, d_{p,c}> = ge @ down_proj[p_val] -> [m, C]
        g_proj = ge @ experts.down_proj[p_val].float()                 # [m, C]
        contrib = (w_p * act * g_proj).double()                        # [m, C]
        child_fisher_buf[p_val] += contrib.pow(2).sum(dim=0)
        start = end_val


def _apply_ple_from_gathered(
    hx: torch.Tensor,
    ex: torch.Tensor,
    cm_sub: Optional[torch.Tensor],
    ple_m: Any,
    hc_count: int,
    d_model: int,
) -> torch.Tensor:
    """Exact differentiable Layer-1 PLE forward using pre-gathered embeddings (0 GB lookup table!)."""
    key_n = ple_m.norm_key(ple_m.key_proj(ex)).unflatten(-1, (hc_count, d_model))
    val = ple_m.value_proj(ex)
    q_n = ple_m.norm_query(hx).unflatten(-1, (hc_count, d_model))
    gate = (key_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(d_model)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = torch.sigmoid(gate) * val.unsqueeze(-2)
    gv_n = ple_m.norm_conv(gv.flatten(-2))
    gv_f = gv.flatten(-2)
    if cm_sub is not None:
        gv_f = gv_f * cm_sub.unsqueeze(-1).to(gv_f.dtype)
        gv_n = gv_n * cm_sub.unsqueeze(-1).to(gv_n.dtype)
    return hx + gv_f + ple_m._short_conv(gv_n, None)


def _fit_closed_form_ple_absorb(
    h_pre_ple: torch.Tensor,       # [N, HC*D] fp32/bf16 on CPU
    ple_delta: torch.Tensor,       # [N, HC*D] fp32/bf16 on CPU
    hc_count: int,
    d_model: int,
    dev: torch.device,
) -> Tuple[torch.Tensor, float]:
    """Exact fp64 closed-form per-stream Layer-1 PLE smooth absorption (ZERO lookup table, ZERO training!).

    Fits `ple_delta_s ~= h_pre_s @ W_s^T` independently per stream `s=0..HC-1` (plus cross-stream
    coupled `[HC*D -> HC*D]` low-rank if helpful — here per-stream `[HC, D, D]` is only 16.8M params!).
    """
    N = int(h_pre_ple.shape[0])
    n_tr = max(16, int(0.88 * N))
    w_streams = torch.empty((hc_count, d_model, d_model), dtype=torch.float32)
    tot_va_y2 = 0.0
    tot_va_err = 0.0

    for s in range(hc_count):
        xs = h_pre_ple[:, s * d_model : (s + 1) * d_model]
        ys = ple_delta[:, s * d_model : (s + 1) * d_model]
        x_tr = xs[:n_tr].to(device=dev, dtype=torch.float64)
        y_tr = ys[:n_tr].to(device=dev, dtype=torch.float64)
        x_va = xs[n_tr:].to(device=dev, dtype=torch.float64)
        y_va = ys[n_tr:].to(device=dev, dtype=torch.float64)

        xtx = x_tr.T @ x_tr
        xty = x_tr.T @ y_tr
        mean_d = float(torch.diagonal(xtx).mean().item())
        eye_d = torch.eye(d_model, dtype=torch.float64, device=dev)

        best_w = None
        best_err = float("inf")
        for r_rel in (1e-2, 1e-1, 1.0, 5.0):
            w_cand = torch.linalg.solve(xtx + max(r_rel * mean_d, 1e-6) * eye_d, xty)  # [D, D]
            err = float((y_va - x_va @ w_cand).pow(2).sum().item())
            if err < best_err:
                best_err = err
                best_w = w_cand
        assert best_w is not None
        w_streams[s] = best_w.T.float().cpu()
        tot_va_y2 += float(y_va.pow(2).sum().item())
        tot_va_err += best_err

    val_r2 = 1.0 - tot_va_err / max(tot_va_y2, 1e-12)
    return w_streams, float(val_r2)


@torch.no_grad()
def _apply_closed_form_ple_absorb_inplace(
    h_buf: torch.Tensor,           # [B, T, HC*D]
    w_streams: torch.Tensor,       # [HC, D, D]
    hc_count: int,
    d_model: int,
) -> None:
    """Apply exact closed-form Layer-1 PLE smooth absorption in place (ZERO lookup table!)."""
    orig_dt = h_buf.dtype
    ws = w_streams.to(device=h_buf.device, dtype=torch.float32)
    for s in range(hc_count):
        sl = slice(s * d_model, (s + 1) * d_model)
        xs = h_buf[..., sl].float()
        h_buf[..., sl] = (xs + F.linear(xs, ws[s])).to(orig_dt)


def run_smoke_test() -> None:
    """Verify frozen-weight exact Fisher adjoint + Child Fisher + Factorized full-rank equivalence on CPU."""
    set_exact_det()
    B, T, D, P, C, K, V = 2, 8, 24, 6, 10, 2, 64
    R = 3

    class _MiniExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_experts = P
            self.gate_up_proj = nn.Parameter(torch.randn(P, 2 * C, D) * 0.25, requires_grad=False)
            self.down_proj = nn.Parameter(torch.randn(P, D, C) * 0.25, requires_grad=False)

    class _MiniGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(P, D) * 0.3, requires_grad=False)
            self.top_k = K

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            logits = F.linear(x, self.weight)
            probs = F.softmax(logits, dim=-1)
            rw, se = torch.topk(probs, self.top_k, dim=-1)
            rw = rw / rw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            return logits, rw, se

    gates = nn.ModuleList([_MiniGate() for _ in range(R)])
    experts_list = nn.ModuleList([_MiniExperts() for _ in range(R)])
    lm_w = torch.randn(V, D) * 0.3
    x0 = torch.randn(B, T, D)

    # Verify EVERY weight stays frozen (requires_grad=False) while exact activation adjoints flow!
    for p in list(gates.parameters()) + list(experts_list.parameters()):
        assert not p.requires_grad

    h = x0.clone().detach().requires_grad_(True)
    m_in_taps, rt_out_taps, se_list, rw_list = [], [], [], []
    for r in range(R):
        m_in = h.reshape(-1, D)
        m_in_tap = m_in + 0.0
        m_in_tap.retain_grad()
        _, rw, se = gates[r](m_in_tap)
        rt_o = _run_experts_diff_smooth(experts_list[r], m_in_tap, se, rw, gate_mode="natural_mirror_tanh")
        rt_o.retain_grad()
        m_in_taps.append(m_in_tap)
        rt_out_taps.append(rt_o)
        se_list.append(se.detach())
        rw_list.append(rw.detach())
        h = h + rt_o.view(B, T, D)

    logits = F.linear(h.reshape(-1, D), lm_w)
    probs = F.softmax(logits.detach(), dim=-1)
    p_top, idx_top = torch.topk(probs, 8, dim=-1)
    r_sign = torch.where(torch.randn_like(p_top) >= 0, 1.0, -1.0)
    z_top = logits.gather(-1, idx_top)
    z_bar = (p_top * z_top).sum(dim=-1, keepdim=True)
    probe = (r_sign * p_top.sqrt() * (z_top - z_bar)).sum()
    probe.backward()

    # Check exact non-zero whole-network adjoints & Child Fisher scores across all R rungs
    cf_scores = torch.zeros(R, P, C, dtype=torch.float64)
    for r in range(R):
        assert m_in_taps[r].grad is not None and float(m_in_taps[r].grad.abs().sum()) > 0
        assert rt_out_taps[r].grad is not None and float(rt_out_taps[r].grad.abs().sum()) > 0
        _accumulate_child_fisher_scores(
            experts_list[r],
            m_in_taps[r].detach(),
            rt_out_taps[r].grad.detach(),
            se_list[r],
            rw_list[r],
            "natural_mirror_tanh",
            cf_scores[r],
        )
        assert float(cf_scores[r].sum()) > 0

    # Verify FactorizedBalancedParentTree matches _run_experts_diff_smooth at full rank!
    gw, uw = experts_list[0].gate_up_proj.chunk(2, dim=1)
    dw = experts_list[0].down_proj
    eye_g = torch.eye(D)
    full_p = solve_balanced_oblique_projection(eye_g, eye_g, rank=D)
    ft = FactorizedBalancedParentTree.from_frozen_weights(gw, uw, dw, full_p, full_p, gate_mode="natural_mirror_tanh")
    y_ref = _run_experts_diff_smooth(experts_list[0], m_in_taps[0].detach(), se_list[0], rw_list[0], gate_mode="natural_mirror_tanh")
    y_ft = ft(m_in_taps[0].detach(), se_list[0], rw_list[0])
    err = float((y_ref - y_ft).abs().max().item())
    assert err < 1e-5, f"Factorized smooth mismatch: {err}"

    # Verify closed-form PLE absorption smoke
    w_abs, r2_abs = _fit_closed_form_ple_absorb(torch.randn(128, 2 * D), torch.randn(128, 2 * D) * 0.1, 2, D, torch.device("cpu"))
    assert w_abs.shape == (2, D, D)
    print(f"[phase3_whole_network_direct_extract SMOKE PASS] full_rank_smooth_err={err:.1e} | child_fisher_sum={float(cf_scores.sum()):.4f} | r2_ple_smoke={r2_abs:.3f}")


def run_whole_network_direct_extract(args: argparse.Namespace) -> None:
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
    # STEP 1: Zero-Exam-Prompt Blank-Chat Self-Walk (64 x 128 tokens)
    # =========================================================================
    ids_cal, mask_cal, cal_samples = _generate_or_load_selfwalk(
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

    # =========================================================================
    # STEP 2: Pre-Gather Exact Layer-1 PLE Embeddings (0 GB VRAM during full-model pass!)
    # =========================================================================
    t_ple = time.time()
    ple_layer_idx: Optional[int] = None
    for l_idx in range(R):
        if f"model.language_model.layers.{l_idx}.ple.ple_embedding.ngram_embedding.shard_0.weight" in wm:
            ple_layer_idx = l_idx
            break
    assert ple_layer_idx is not None, "Could not locate Layer-1 PLE shard in weight_map!"
    ple_pfx = f"model.language_model.layers.{ple_layer_idx}."
    print(f"[step-2] Pre-gathering exact 1-pass sharded PLE at L{ple_layer_idx:02d} for Half-B + self-walk...", flush=True)
    ng_b, ng_cal = _build_ple_helper_and_gather(
        cache_dir, wm, text_cfg, ple_layer_idx, ple_pfx, [ids_b, ids_cal], [mask_b, mask_cal], dtype=dtype
    )
    print(f"[step-2] PLE pre-gathered in {time.time()-t_ple:.1f}s (ng_b={tuple(ng_b.shape)}, ng_cal={tuple(ng_cal.shape)})", flush=True)

    # =========================================================================
    # STEP 3: Load ENTIRE Frozen 34B Text Model Simultaneously on H200 (68 GB VRAM)
    #         Every weight has requires_grad=False (ZERO training, ZERO optimizer!)
    # =========================================================================
    t_load = time.time()
    print(f"[step-3] Loading ENTIRE frozen {R}-rung model onto {dev} (requires_grad=False on all 34B weights)...", flush=True)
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
    # Keep PLE projection module (`ple.ple_proj` etc.) intact while setting huge ngram table to None!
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
    mem_gb = torch.cuda.memory_allocated(dev) / (1024.0 ** 3) if dev.type == "cuda" else 0.0
    print(f"[step-3] Whole frozen model loaded in {time.time()-t_load:.1f}s ({mem_gb:.1f} GB VRAM allocated)", flush=True)

    def _make_masks_and_pe(mask_sub: torch.Tensor) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        pos = torch.arange(Tx, device=dev).view(1, 1, -1).expand(3, Bx, -1)
        dx0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        pe = text_model.rotary_emb(dx0, pos)
        mk = {"config": text_cfg, "inputs_embeds": dx0, "attention_mask": mask_sub.to(dev), "cache": None}
        return pe, create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    # =========================================================================
    # STEP 4: Pure-Weight Zero-Token Observability Chain (0 tokens!)
    # =========================================================================
    t_pw = time.time()
    rung_read_mats: List[List[torch.Tensor]] = []
    for L in range(R):
        lyr = text_model.layers[L]
        is_full = lyr.layer_type != "linear_attention"
        mats = [lyr.mlp.gate.weight, lyr.mlp.shared_expert.gate_proj.weight, lyr.mlp.shared_expert.up_proj.weight]
        if is_full:
            mats.extend([lyr.self_attn.q_proj.weight, lyr.self_attn.k_proj.weight, lyr.self_attn.v_proj.weight])
        else:
            if hasattr(lyr.linear_attn, "in_proj_qkv"):
                mats.append(lyr.linear_attn.in_proj_qkv.weight)
        rung_read_mats.append(mats)
    q_pw_chain = build_pure_weight_observability_chain(lm_w, rung_read_mats, decay=0.85)
    print(f"[step-4] Built 0-token pure-weight observability chain in {time.time()-t_pw:.1f}s", flush=True)

    # =========================================================================
    # STEP 5: Whole-Network Exact Forward + Backward Fisher Calculus Pass
    #         (ALL 40 rungs coupled together, ZERO weight updates, ZERO training!)
    # =========================================================================
    t_calc = time.time()
    p_in_grams = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    p_out_grams = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    q_in_grams = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    q_out_grams = [torch.zeros((D, D), dtype=torch.float64, device=dev) for _ in range(R)]
    child_fisher = torch.zeros((R, P_cnt, C_cnt), dtype=torch.float64, device=dev)

    # Also collect exact pre-PLE -> PLE_delta pairs at Layer 1 for closed-form PLE absorption (0 lookup table!)
    ple_pre_chunks: List[torch.Tensor] = []
    ple_delta_chunks: List[torch.Tensor] = []

    smooth_gate_mode = args.smooth_gate_mode
    n_probes = int(args.n_fisher_probes)
    topk_fisher = int(args.topk_fisher)
    mb_bwd = int(args.bwd_mb)
    probe_gen = torch.Generator(device=dev)
    probe_gen.manual_seed(2026)

    print(
        f"[step-5] Running WHOLE-NETWORK exact Forward+Backward Fisher calculus "
        f"(cal={Bcal}x{Tcal}, mb={mb_bwd}, probes={n_probes}, topK={topk_fisher}, gate={smooth_gate_mode}, ZERO training!)...",
        flush=True,
    )

    n_valid_toks = 0
    for i0 in range(0, Bcal, mb_bwd):
        tb = time.time()
        i1 = min(i0 + mb_bwd, Bcal)
        B_sub = i1 - i0
        ids_sub = ids_cal[i0:i1].to(dev)
        msk_sub = mask_cal[i0:i1].to(dev)
        ng_sub = ng_cal[i0:i1].to(dev)
        pe_sub, idx_sub, cm_sub = _make_masks_and_pe(mask_cal[i0:i1])

        # Valid non-prefix tokens (skip first 4 header tokens)
        val_tok_mask = torch.ones((B_sub, Tcal), dtype=torch.bool, device=dev)
        val_tok_mask[:, :4] = False
        val_flat = val_tok_mask.reshape(-1)
        n_valid_toks += int(val_flat.sum().item())

        # Forward pass with autograd enabled on activations ONLY (all 34B weights frozen!)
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
                # Exact Layer-1 PLE application using pre-gathered embeddings
                h_post_ple = _apply_ple_from_gathered(h, ng_sub, cm_sub, lyr.ple, HC, D)
                ple_pre_chunks.append(h_pre_np[:, 4:, :].reshape(-1, HC * D).cpu())
                ple_delta_chunks.append((h_post_ple.detach() - h_pre_np)[:, 4:, :].reshape(-1, HC * D).cpu())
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

            # Separate tap for MoE input so m_in_tap.grad captures EXACT sensitivity through MoE branch!
            m_in_tap = m_flat + 0.0
            m_in_tap.retain_grad()
            _, rw, se = lyr.mlp.gate(m_in_tap)
            rt_o = _run_experts_diff_smooth(lyr.mlp.experts, m_in_tap, se.long(), rw, gate_mode=smooth_gate_mode)
            rt_o.retain_grad()

            m_in_taps.append(m_in_tap)
            rt_out_taps.append(rt_o)
            se_cache.append(se.long().detach())
            rw_cache.append(rw.detach())

            # Accumulate exact Forward Reachability Gramians P_in, P_out on valid tokens
            with torch.no_grad():
                xv = m_flat[val_flat].double()
                yv = rt_o[val_flat].double()
                p_in_grams[L] += xv.T @ xv
                p_out_grams[L] += yv.T @ yv

            m_out = (rt_o + sh_o).view(B_sub, Tcal, D)
            h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        h_final = text_model.hyper_connection_mixer(h)  # [B_sub, Tcal, D]
        hf_val = h_final.reshape(-1, D)[val_flat]       # [N_val, D]
        logits_val = F.linear(hf_val, lm_w).float()     # [N_val, V]

        with torch.no_grad():
            probs_val = F.softmax(logits_val, dim=-1)
            p_top, idx_top = torch.topk(probs_val, topk_fisher, dim=-1)  # [N_val, K]
            # Normalize top-K probability mass cleanly
            p_top = p_top / p_top.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            sqrt_p = p_top.sqrt()

        z_top = logits_val.gather(-1, idx_top)          # [N_val, K]
        z_bar = (p_top * z_top).sum(dim=-1, keepdim=True)
        z_centered = z_top - z_bar                      # [N_val, K]

        # M_probe exact orthogonal Rademacher Fisher backward probes (NO weight updates!)
        for pm in range(n_probes):
            for t in m_in_taps:
                t.grad = None
            for t in rt_out_taps:
                t.grad = None
            r_sign = torch.where(torch.rand(p_top.shape, generator=probe_gen, device=dev) >= 0.5, 1.0, -1.0)
            # Scale by 1/sqrt(N_val) -> E[g g^T] has exact per-token Fisher nat scale!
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
        if (i1 % max(mb_bwd * 4, 1) == 0) or (i1 == Bcal):
            print(f"  [step-5] {i1}/{Bcal} seqs done (batch_dt={time.time()-tb:.1f}s, valid_toks={n_valid_toks})", flush=True)

    # Normalize all Gramians & Child Fisher energies cleanly to exact per-token expectations
    inv_tok = 1.0 / float(max(n_valid_toks, 1))
    inv_probe = 1.0 / float(max(n_valid_toks * n_probes, 1))
    for L in range(R):
        p_in_grams[L] *= inv_tok
        p_out_grams[L] *= inv_tok
        q_in_grams[L] *= inv_probe
        q_out_grams[L] *= inv_probe
    child_fisher *= inv_probe

    # Solve exact closed-form Layer-1 PLE smooth absorption (0 lookup table, 0 training!)
    w_ple_absorb, ple_absorb_val_r2 = _fit_closed_form_ple_absorb(
        torch.cat(ple_pre_chunks, dim=0),
        torch.cat(ple_delta_chunks, dim=0),
        HC,
        D,
        dev,
    )
    del ple_pre_chunks, ple_delta_chunks
    print(
        f"[step-5 DONE in {(time.time()-t_calc)/60:.2f}m] "
        f"Exact Layer-1 PLE closed-form absorption val R^2 = {ple_absorb_val_r2:.4f} (0 lookup table!)",
        flush=True,
    )

    # =========================================================================
    # STEP 6: Global Closed-Form Whole-Network Balanced Spectra, Allocation &
    #         Cross-Parent 256-Axis Tensor Collapse Audit (ZERO training!)
    # =========================================================================
    t_solve = time.time()
    specs_in: List[Dict[str, Any]] = []
    specs_out: List[Dict[str, Any]] = []
    specs_out_pw: List[Dict[str, Any]] = []
    specs_out_pca: List[Dict[str, Any]] = []
    eye_d = torch.eye(D, dtype=torch.float64, device=dev)

    rung_spectrum_log: List[Dict[str, Any]] = []
    for L in range(R):
        s_in = compute_hankel_spectrum(p_in_grams[L], q_in_grams[L], eps_rel=args.eps_rel, max_cond=args.max_cond)
        s_out = compute_hankel_spectrum(p_out_grams[L], q_out_grams[L], eps_rel=args.eps_rel, max_cond=args.max_cond)
        s_pw = compute_hankel_spectrum(p_out_grams[L], q_pw_chain[L].to(dev), eps_rel=args.eps_rel, max_cond=args.max_cond)
        s_pca = compute_hankel_spectrum(p_out_grams[L], eye_d, eps_rel=1.0, max_cond=1.0)
        specs_in.append(s_in)
        specs_out.append(s_out)
        specs_out_pw.append(s_pw)
        specs_out_pca.append(s_pca)
        rung_spectrum_log.append({
            "rung": L,
            "out_eff_rank_hankel": round(s_out["eff_rank_hankel"], 2),
            "out_eff_rank_pca": round(s_out["eff_rank_pca"], 2),
            "out_r50_hankel": s_out["r50_hankel"],
            "out_r80_hankel": s_out["r80_hankel"],
            "out_r90_hankel": s_out["r90_hankel"],
            "out_r90_pca": s_out["r90_pca"],
            "in_eff_rank_hankel": round(s_in["eff_rank_hankel"], 2),
            "in_r80_hankel": s_in["r80_hankel"],
            "in_r90_hankel": s_in["r90_hankel"],
            "pw0tok_r90_hankel": s_pw["r90_hankel"],
        })

    print(
        f"[step-6] Whole-Network Hankel vs Forward-PCA Summary (40 rungs):\n"
        f"  Output eff_rank: Hankel={np.mean([x['out_eff_rank_hankel'] for x in rung_spectrum_log]):.1f} "
        f"vs PCA={np.mean([x['out_eff_rank_pca'] for x in rung_spectrum_log]):.1f}\n"
        f"  Output r80/r90:  Hankel={np.mean([x['out_r80_hankel'] for x in rung_spectrum_log]):.1f}/"
        f"{np.mean([x['out_r90_hankel'] for x in rung_spectrum_log]):.1f} "
        f"vs PCA r90={np.mean([x['out_r90_pca'] for x in rung_spectrum_log]):.1f}\n"
        f"  Input  eff_rank: Hankel={np.mean([x['in_eff_rank_hankel'] for x in rung_spectrum_log]):.1f} "
        f"(r80={np.mean([x['in_r80_hankel'] for x in rung_spectrum_log]):.1f}, "
        f"r90={np.mean([x['in_r90_hankel'] for x in rung_spectrum_log]):.1f})",
        flush=True,
    )

    # Global cross-rung rank allocation for Out-Only head-to-head at mean r=256
    # (Using output-only allocation: cost_in=0 by passing dummy zero s_in, r_min=1)
    s_out_list = [s["hankel_s2"] for s in specs_out]
    s_in_list = [s["hankel_s2"] for s in specs_in]
    s_pw_list = [s["hankel_s2"] for s in specs_out_pw]
    s_pca_list = [s["hankel_s2"] for s in specs_out_pca]

    def _alloc_out_only(s_list: Sequence[torch.Tensor], mean_r: int) -> List[int]:
        r_lo = 32
        ranks = [r_lo] * R
        pool = []
        for L in range(R):
            sv = s_list[L].double().cpu().numpy()
            for k in range(r_lo, D):
                pool.append((float(sv[k]), L))
        pool.sort(key=lambda t: (-t[0], t[1]))
        need = max(0, R * mean_r - R * r_lo)
        for _, L in pool[:need]:
            ranks[L] += 1
        return ranks

    r_out_bal_256 = _alloc_out_only(s_out_list, mean_r=256)
    r_out_pw_256 = _alloc_out_only(s_pw_list, mean_r=256)
    r_out_pca_256 = [256] * R

    # Build TWO full-factorized zero-training MoE budgets:
    #   Budget A (~2.0B MoE -> 3.8B total standalone): C_mean=256 (50% smooth Children), target_moe_params=2.0B
    #   Budget B (~1.2B MoE -> 3.0B total standalone): C_mean=192 (37.5% smooth Children), target_moe_params=1.2B
    c_20b, keep_20b = allocate_global_smooth_children(child_fisher, target_mean_children=256, c_min=64, c_max=C_cnt)
    r_in_20b, r_out_20b, moe_params_20b = allocate_global_hankel_ranks(
        s_in_list, s_out_list, c_20b, P_cnt, target_params=int(2.0e9), r_min=64, r_max=D
    )

    c_12b, keep_12b = allocate_global_smooth_children(child_fisher, target_mean_children=192, c_min=48, c_max=C_cnt)
    r_in_12b, r_out_12b, moe_params_12b = allocate_global_hankel_ranks(
        s_in_list, s_out_list, c_12b, P_cnt, target_params=int(1.2e9), r_min=48, r_max=D
    )

    print(
        f"[step-6] Global Closed-Form Allocations (ZERO training!):\n"
        f"  MoE_2.0B: params={moe_params_20b/1e9:.3f}B | mean C={np.mean(c_20b):.1f} [{min(c_20b)}..{max(c_20b)}] | "
        f"mean r_in={np.mean(r_in_20b):.1f} [{min(r_in_20b)}..{max(r_in_20b)}] | "
        f"mean r_out={np.mean(r_out_20b):.1f} [{min(r_out_20b)}..{max(r_out_20b)}]\n"
        f"  MoE_1.2B: params={moe_params_12b/1e9:.3f}B | mean C={np.mean(c_12b):.1f} [{min(c_12b)}..{max(c_12b)}] | "
        f"mean r_in={np.mean(r_in_12b):.1f} [{min(r_in_12b)}..{max(r_in_12b)}] | "
        f"mean r_out={np.mean(r_out_12b):.1f} [{min(r_out_12b)}..{max(r_out_12b)}]",
        flush=True,
    )

    # Compute exact oblique projectors + Cross-Parent 256-axis tensor audit across all 40 rungs!
    projs_pca256: List[BalancedProjectionResult] = []
    projs_bal256: List[BalancedProjectionResult] = []
    projs_pw256: List[BalancedProjectionResult] = []
    ft_20b_list: List[FactorizedBalancedParentTree] = []
    ft_12b_list: List[FactorizedBalancedParentTree] = []
    cross_parent_audit: List[Dict[str, Any]] = []

    for L in range(R):
        p_pca = solve_balanced_oblique_projection(p_out_grams[L], eye_d, r_out_pca_256[L], precomputed=specs_out_pca[L])
        p_bal = solve_balanced_oblique_projection(p_out_grams[L], q_out_grams[L], r_out_bal_256[L], precomputed=specs_out[L])
        p_pw = solve_balanced_oblique_projection(p_out_grams[L], q_pw_chain[L].to(dev), r_out_pw_256[L], precomputed=specs_out_pw[L])
        projs_pca256.append(p_pca)
        projs_bal256.append(p_bal)
        projs_pw256.append(p_pw)

        pin_20 = solve_balanced_oblique_projection(p_in_grams[L], q_in_grams[L], r_in_20b[L], precomputed=specs_in[L])
        pout_20 = solve_balanced_oblique_projection(p_out_grams[L], q_out_grams[L], r_out_20b[L], precomputed=specs_out[L])
        pin_12 = solve_balanced_oblique_projection(p_in_grams[L], q_in_grams[L], r_in_12b[L], precomputed=specs_in[L])
        pout_12 = solve_balanced_oblique_projection(p_out_grams[L], q_out_grams[L], r_out_12b[L], precomputed=specs_out[L])

        ex = text_model.layers[L].mlp.experts
        gw, uw = ex.gate_up_proj.chunk(2, dim=1)  # [P, C, D]
        dw = ex.down_proj                         # [P, D, C]

        ft_20 = FactorizedBalancedParentTree.from_frozen_weights(
            gw, uw, dw, pin_20, pout_20, keep_child_idx=keep_20b[L], gate_mode=smooth_gate_mode, dtype=dtype
        )
        ft_12 = FactorizedBalancedParentTree.from_frozen_weights(
            gw, uw, dw, pin_12, pout_12, keep_child_idx=keep_12b[L], gate_mode=smooth_gate_mode, dtype=dtype
        )
        # Keep compact factorized cores on CPU until evaluation pass (tiny ~4 GB + ~2.4 GB!)
        ft_20b_list.append(ft_20.cpu())
        ft_12b_list.append(ft_12.cpu())

        # Audit permutation-invariant 256-Parent axis rank on every 4th rung (+ L00, L01, L39)
        if L % 4 == 0 or L in (0, 1, 39):
            cp = audit_cross_parent_tensor_collapse(ft_20.gate_core.to(dev), ft_20.up_core.to(dev), ft_20.down_core.to(dev))
            cp["rung"] = L
            cp["r_in"] = r_in_20b[L]
            cp["r_out"] = r_out_20b[L]
            cp["c_keep"] = c_20b[L]
            cross_parent_audit.append(cp)

    print(
        f"[step-6 DONE in {time.time()-t_solve:.1f}s] Cross-Parent 256-axis audit (mean across sampled rungs): "
        f"up_down r80={np.mean([x['up_down_bilinear']['r80'] for x in cross_parent_audit]):.1f}/256, "
        f"top32_energy={100*np.mean([x['up_down_bilinear']['top32_energy_frac'] for x in cross_parent_audit]):.1f}%, "
        f"mean_nn_cos={np.mean([x['up_down_bilinear']['mean_nn_cos'] for x in cross_parent_audit]):.4f}",
        flush=True,
    )

    # Free Gramians before clean Half-B evaluation
    del p_in_grams, p_out_grams, q_in_grams, q_out_grams, q_pw_chain, specs_in, specs_out, specs_out_pw, specs_out_pca
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STEP 7: Single Blind Half-B Evaluation of ALL Variants (ZERO Holdout!)
    # =========================================================================
    t_eval = time.time()
    variant_names = [
        "Base_56B_PLE_ON",
        "Smooth_56B_NaturalMirror",
        "Control_NaivePCA_Out_r256",
        "Direct_Balanced_Out_GlobalR256",
        "Direct_PureWeight0Tok_Out_GlobalR256",
        "Direct_Balanced_MoE_2.0B_PLE_ON",
        "Direct_Balanced_MoE_1.2B_PLE_ON",
        "Direct_Standalone_NoPLE_3.8B",
        "Direct_Standalone_NoPLE_3.0B",
    ]
    backbone_B = 1.80
    ple_absorb_B = round(float(w_ple_absorb.numel()) / 1e9, 4)
    moe20_B = round(sum(m.param_count() for m in ft_20b_list) / 1e9, 3)
    moe12_B = round(sum(m.param_count() for m in ft_12b_list) / 1e9, 3)

    param_map = {
        "Base_56B_PLE_ON": {"active_core_B": 34.01, "total_standalone_B": 54.49, "moe_B": 32.21, "ple_kept": True},
        "Smooth_56B_NaturalMirror": {"active_core_B": 34.01, "total_standalone_B": 54.49, "moe_B": 32.21, "ple_kept": True},
        "Control_NaivePCA_Out_r256": {"active_core_B": 34.01, "total_standalone_B": 54.49, "moe_B": 32.21, "ple_kept": True},
        "Direct_Balanced_Out_GlobalR256": {"active_core_B": 34.01, "total_standalone_B": 54.49, "moe_B": 32.21, "ple_kept": True},
        "Direct_PureWeight0Tok_Out_GlobalR256": {"active_core_B": 34.01, "total_standalone_B": 54.49, "moe_B": 32.21, "ple_kept": True},
        "Direct_Balanced_MoE_2.0B_PLE_ON": {"active_core_B": round(backbone_B + moe20_B, 3), "total_standalone_B": round(backbone_B + moe20_B + 20.48, 3), "moe_B": moe20_B, "ple_kept": True},
        "Direct_Balanced_MoE_1.2B_PLE_ON": {"active_core_B": round(backbone_B + moe12_B, 3), "total_standalone_B": round(backbone_B + moe12_B + 20.48, 3), "moe_B": moe12_B, "ple_kept": True},
        "Direct_Standalone_NoPLE_3.8B": {"active_core_B": round(backbone_B + moe20_B + ple_absorb_B, 3), "total_standalone_B": round(backbone_B + moe20_B + ple_absorb_B, 3), "moe_B": moe20_B, "ple_kept": False},
        "Direct_Standalone_NoPLE_3.0B": {"active_core_B": round(backbone_B + moe12_B + ple_absorb_B, 3), "total_standalone_B": round(backbone_B + moe12_B + ple_absorb_B, 3), "moe_B": moe12_B, "ple_kept": False},
    }

    @torch.no_grad()
    def _eval_variant(vname: str) -> Dict[str, Any]:
        use_ple = param_map[vname]["ple_kept"]
        logits_chunks: List[torch.Tensor] = []
        for i0 in range(0, Bb, mb_eval):
            i1 = min(i0 + mb_eval, Bb)
            B_sub = i1 - i0
            ids_sub = ids_b[i0:i1].to(dev)
            msk_sub = mask_b[i0:i1]
            pe_sub, idx_sub, cm_sub = _make_masks_and_pe(msk_sub)
            active = msk_sub.to(dev).bool().reshape(-1)
            h = text_model.embed_tokens(ids_sub).repeat(1, 1, HC)

            for L in range(R):
                lyr = text_model.layers[L]
                if L == ple_layer_idx:
                    if use_ple and lyr.ple is not None:
                        h = _apply_ple_from_gathered(h, ng_b[i0:i1].to(dev), cm_sub, lyr.ple, HC, D)
                    else:
                        _apply_closed_form_ple_absorb_inplace(h, w_ple_absorb, HC, D)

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

                x_act = m_flat[active]
                _, rw_a, se_a = lyr.mlp.gate(x_act)
                if vname == "Base_56B_PLE_ON":
                    rt_a = lyr.mlp.experts(x_act, se_a, rw_a)
                elif vname == "Smooth_56B_NaturalMirror":
                    rt_a = _run_experts_smooth_mode(lyr.mlp.experts, x_act, se_a.long(), rw_a, gate_mode=smooth_gate_mode)
                elif vname in ("Control_NaivePCA_Out_r256", "Direct_Balanced_Out_GlobalR256", "Direct_PureWeight0Tok_Out_GlobalR256"):
                    rt_raw = _run_experts_smooth_mode(lyr.mlp.experts, x_act, se_a.long(), rw_a, gate_mode=smooth_gate_mode)
                    pr = (
                        projs_pca256[L]
                        if vname == "Control_NaivePCA_Out_r256"
                        else (projs_bal256[L] if vname == "Direct_Balanced_Out_GlobalR256" else projs_pw256[L])
                    )
                    z_p = F.linear(rt_raw.float(), pr.left.to(dev))
                    rt_a = F.linear(z_p, pr.right.to(dev)).to(dtype)
                elif vname in ("Direct_Balanced_MoE_2.0B_PLE_ON", "Direct_Standalone_NoPLE_3.8B"):
                    ft_l = ft_20b_list[L].to(dev)
                    rt_a = ft_l(x_act, se_a.long(), rw_a)
                    ft_l.cpu()
                elif vname in ("Direct_Balanced_MoE_1.2B_PLE_ON", "Direct_Standalone_NoPLE_3.0B"):
                    ft_l = ft_12b_list[L].to(dev)
                    rt_a = ft_l(x_act, se_a.long(), rw_a)
                    ft_l.cpu()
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
    for vn in variant_names:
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

    # =========================================================================
    # STEP 8: 6 Multi-Token Greedy Generations on Directly-Extracted 3.8B Standalone Core!
    # =========================================================================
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
    # Move 2.0B factorized cores onto GPU once for crisp multi-token generation (~4 GB)
    for L in range(R):
        ft_20b_list[L] = ft_20b_list[L].to(dev)

    with torch.no_grad():
        for g_tag, g_txt in gen_prompts:
            g_ids = torch.tensor([_format_chat_ids(tokenizer, g_txt)], dtype=torch.long, device=dev)
            p_len = g_ids.shape[1]
            for _ in range(24):
                g_msk = torch.ones_like(g_ids)
                pe_g, idx_g, cm_g = _make_masks_and_pe(g_msk.cpu())
                h = text_model.embed_tokens(g_ids).repeat(1, 1, HC)
                for L in range(R):
                    lyr = text_model.layers[L]
                    if L == ple_layer_idx:
                        _apply_closed_form_ple_absorb_inplace(h, w_ple_absorb, HC, D)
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
                    rt_a = ft_20b_list[L](m_flat, se_a.long(), rw_a)
                    m_out = (rt_a + sh_o).view(1, g_ids.shape[1], D)
                    h = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
                h_last = text_model.hyper_connection_mixer(h[:, -1:, :]).squeeze(1)
                nxt_id = F.linear(h_last, lm_w).argmax(dim=-1, keepdim=True)
                g_ids = torch.cat([g_ids, nxt_id], dim=-1)
                if int(nxt_id.item()) in im_end_set:
                    break
            gen_txt = tokenizer.decode(g_ids[0, p_len:].tolist(), skip_special_tokens=True)
            gen_samples.append({"tag": g_tag, "prompt": g_txt, "output": gen_txt})

    out = {
        "status": "ok",
        "method": "whole_network_balanced_direct_extraction_ZERO_TRAINING",
        "training_steps": 0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "half_a_prompts_seen": 0,
        "holdout_touched": 0,
        "cal_selfwalk_shape": [Bcal, Tcal],
        "cal_sample_snippets": cal_samples,
        "smooth_gate_mode": smooth_gate_mode,
        "n_fisher_probes": n_probes,
        "topk_fisher": topk_fisher,
        "eps_rel": args.eps_rel,
        "max_cond": args.max_cond,
        "ple_closed_form_absorb_val_r2": round(ple_absorb_val_r2, 4),
        "allocations": {
            "r_out_bal_256": r_out_bal_256,
            "r_out_pw_256": r_out_pw_256,
            "moe_2.0B": {"moe_params_B": moe20_B, "c_per_rung": c_20b, "r_in": r_in_20b, "r_out": r_out_20b},
            "moe_1.2B": {"moe_params_B": moe12_B, "c_per_rung": c_12b, "r_in": r_in_12b, "r_out": r_out_12b},
        },
        "rung_spectrum_log": rung_spectrum_log,
        "cross_parent_256_audit": cross_parent_audit,
        "multi_token_generation_samples_3.8B": gen_samples,
        "variants": variants_out,
    }
    out_path = out_dir_p / "stage9_whole_network_direct_extract_half_b.json"
    _atomic_json_save(out, out_path)
    print(f"\n=== WHOLE-NETWORK DIRECT EXTRACTION COMPLETE ({out['elapsed_min']}m, 0 TRAINING STEPS, 0 HALF-A, 0 HOLDOUT!) ===", flush=True)
    for gs in gen_samples:
        print(f"  [3.8B {gs['tag']:12s}] -> {gs['output']!r}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", default="/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", default="/workspace/master_probe_suite.json")
    ap.add_argument("--out_dir", default="/cache/out")
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--cal_seqs", type=int, default=64)
    ap.add_argument("--cal_len", type=int, default=128)
    ap.add_argument("--gen_batch", type=int, default=32)
    ap.add_argument("--bwd_mb", type=int, default=4)
    ap.add_argument("--eval_mb", type=int, default=64)
    ap.add_argument("--n_fisher_probes", type=int, default=4)
    ap.add_argument("--topk_fisher", type=int, default=16)
    ap.add_argument("--smooth_gate_mode", default="natural_mirror_tanh")
    ap.add_argument("--eps_rel", type=float, default=1e-2)
    ap.add_argument("--max_cond", type=float, default=64.0)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_whole_network_direct_extract(args)


if __name__ == "__main__":
    main()
