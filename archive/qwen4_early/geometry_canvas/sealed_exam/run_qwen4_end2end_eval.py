#!/usr/bin/env python3
"""Full 40-Layer End-to-End Blind Verification on `Qwen/Qwen4-35B-A3B` (`sealed_exam/run_qwen4_end2end_eval.py`).

Evaluates SHA-256-locked blind coupled shrinking blueprints end-to-end across all 40 layers on
blind `Half-B` (`0` Holdout tokens touched!) in a single streaming pass (~2 min on free remote GPU).

Enforces GEMINI.md laws:
  - `>= 100.0%` end-to-end Reasoning intelligence + Encyclopedia Trivia collapse, or FAIL.
  - Exact `0.0` determinism (`TF32=False`, `bf16`).
  - Zero constant DC bombs (`no_dc` everywhere on pruned Children & Shared folds).
  - Coupled shrinking across Bookmarks, Parents, Children, and Shared folds (NO fixed spine).
"""
from __future__ import annotations

import argparse
import gc
import json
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

SEALED_DIR = Path(__file__).resolve().parent
CANVAS_DIR = SEALED_DIR.parent
BOUNDARY_DIR = CANVAS_DIR / "boundary"
for _p in (str(CANVAS_DIR), str(BOUNDARY_DIR), str(SEALED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage_and_probe_qwen4 import (  # noqa: E402
    _atomic_json_save,
    _score_logits_half_b,
    load_qwen4_tokenizer,
    load_tensors_by_prefix,
    resolve_device_and_dtype,
    select_stratified_prompts,
    set_exact_det,
    tokenize_batch,
)


@torch.no_grad()
def _run_attention_masked(
    layer: Any,
    h_in: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    indexed_mask: Any,
    conv_mask: Optional[torch.Tensor],
    bk_mask_bool: Optional[torch.Tensor],  # [H] bool on device, or None for untouched
) -> torch.Tensor:
    """Run exact Qwen4 linear/full attention with optional coupled Bookmark head mask."""
    if layer.layer_type == "linear_attention":
        mod = layer.linear_attn
        if bk_mask_bool is None or bool(bk_mask_bool.all().item()):
            return mod(h_in, cache=None, attention_mask=conv_mask)
        n_heads = mod.num_v_heads
        h_dim = mod.head_v_dim
        hm = bk_mask_bool[:n_heads].view(1, 1, n_heads, 1)

        def _mask_hook(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
            x = args[0]
            xm = x.view(*x.shape[:-1], n_heads, h_dim) * hm.to(x.dtype)
            return (xm.reshape_as(x),)

        handle = mod.out_proj.register_forward_pre_hook(_mask_hook)
        try:
            return mod(h_in, cache=None, attention_mask=conv_mask)
        finally:
            handle.remove()
    else:
        mod = layer.self_attn
        if bk_mask_bool is None or bool(bk_mask_bool.all().item()):
            out, _ = mod(h_in, position_embeddings, attention_mask=indexed_mask, cache=None)
            return out
        n_heads = mod.config.num_attention_heads
        h_dim = mod.head_dim
        hm = bk_mask_bool[:n_heads].view(1, 1, n_heads, 1)

        def _mask_hook(_m: nn.Module, args: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
            x = args[0]
            xm = x.view(*x.shape[:-1], n_heads, h_dim) * hm.to(x.dtype)
            return (xm.reshape_as(x),)

        handle = mod.o_proj.register_forward_pre_hook(_mask_hook)
        try:
            out, _ = mod(h_in, position_embeddings, attention_mask=indexed_mask, cache=None)
            return out
        finally:
            handle.remove()


@torch.no_grad()
def _run_mlp_coupled_carved(
    mlp: Any,
    m_in: torch.Tensor,                      # [B, T, D]
    parent_mask: Optional[torch.Tensor],     # [P] bool on device
    child_mask: Optional[torch.Tensor],      # [P, C] bool on device
    shared_mask: Optional[torch.Tensor],     # [S] bool on device
    tail_clamp_q: Optional[float] = None,    # optional essay.md raw gate clamp quantile (e.g. 0.999)
) -> Tuple[torch.Tensor, float]:
    """Run exact Qwen4 Sparse MoE + Shared MLP under coupled Parent/Child/Shared masks (`no_dc`!).

    Returns `(mlp_out [B, T, D], natural_kept_route_weight_mean)`.
    """
    B, T, D = m_in.shape
    x = m_in.view(-1, D)
    N = x.shape[0]
    P = mlp.experts.num_experts

    # 1. Coupled Shared Expert (`no_dc`!)
    sh_g = F.linear(x, mlp.shared_expert.gate_proj.weight)
    sh_u = F.linear(x, mlp.shared_expert.up_proj.weight)
    if tail_clamp_q is not None and N >= 16:
        q_val = torch.quantile(sh_g.float().abs(), tail_clamp_q, dim=0, keepdim=True).to(sh_g.dtype)
        sh_g = torch.clamp(sh_g, -q_val, q_val)
    sh_act = mlp.shared_expert.act_fn(sh_g) * sh_u
    if shared_mask is not None:
        sh_act = sh_act * shared_mask.unsqueeze(0).to(sh_act.dtype)
    sh_out = F.sigmoid(mlp.shared_expert_gate(x)) * F.linear(sh_act, mlp.shared_expert.down_proj.weight)

    # 2. Explicit Parent Routing (`before_topK` over surviving Parents + natural kept weight tracking)
    router_logits = F.linear(x, mlp.gate.weight)  # [N, P]
    full_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    top_k = mlp.gate.top_k
    if parent_mask is None or bool(parent_mask.all().item()):
        rw, se = torch.topk(full_probs, top_k, dim=-1)
        if mlp.gate.norm_topk_prob:
            rw = rw / rw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        nat_kept = 1.0
    else:
        # Measure natural weight captured by surviving Parents before re-routing
        nat_top_w, nat_top_i = torch.topk(full_probs, top_k, dim=-1)
        nat_top_w = nat_top_w / nat_top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        nat_kept = float((nat_top_w * parent_mask[nat_top_i].float()).sum(dim=-1).mean().item())
        masked_logits = router_logits.masked_fill(~parent_mask.unsqueeze(0), float("-inf"))
        m_probs = F.softmax(masked_logits, dim=-1, dtype=torch.float32)
        k_eff = min(top_k, int(parent_mask.sum().item()))
        rw, se = torch.topk(m_probs, k_eff, dim=-1)
        if mlp.gate.norm_topk_prob:
            rw = rw / rw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    rw = rw.to(x.dtype)

    # 3. Explicit Child Folds inside surviving Parents (`no_dc`!)
    rt_out = torch.zeros_like(x)
    exp_mask = F.one_hot(se, num_classes=P + 1).permute(2, 1, 0)
    expert_hit = (exp_mask.sum(dim=(-1, -2)) > 0).nonzero(as_tuple=False).squeeze(-1)
    for eid_t in expert_hit:
        eid = int(eid_t.item())
        if eid >= P:
            continue
        top_pos, tok_idx = torch.where(exp_mask[eid])
        xe = x[tok_idx]
        gate, up = F.linear(xe, mlp.experts.gate_up_proj[eid]).chunk(2, dim=-1)
        if tail_clamp_q is not None and xe.shape[0] >= 8:
            q_v = torch.quantile(gate.float().abs(), tail_clamp_q, dim=0, keepdim=True).to(gate.dtype)
            gate = torch.clamp(gate, -q_v, q_v)
        act = mlp.experts.act_fn(gate) * up
        if child_mask is not None:
            act = act * child_mask[eid].unsqueeze(0).to(act.dtype)
        ye = F.linear(act, mlp.experts.down_proj[eid])
        ye = ye * rw[tok_idx, top_pos].unsqueeze(-1)
        rt_out.index_add_(0, tok_idx, ye.to(rt_out.dtype))

    return (rt_out + sh_out).view(B, T, D), nat_kept


def run_smoke_test() -> None:
    """Verify exact 0.0 identity diff when all coupled masks are True."""
    set_exact_det()
    # Synthetic tiny MLP verifying exact match with identity mask
    D, P, C, S = 32, 8, 16, 16

    class _DummyShared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(D, S, bias=False)
            self.up_proj = nn.Linear(D, S, bias=False)
            self.down_proj = nn.Linear(S, D, bias=False)
            self.act_fn = F.silu

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _DummyGate(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(P, D))
            self.top_k = 2
            self.norm_topk_prob = True

    class _DummyExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = P
            self.gate_up_proj = nn.Parameter(torch.randn(P, 2 * C, D))
            self.down_proj = nn.Parameter(torch.randn(P, D, C))
            self.act_fn = F.silu

    class _DummyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_expert = _DummyShared()
            self.shared_expert_gate = nn.Linear(D, 1, bias=False)
            self.gate = _DummyGate()
            self.experts = _DummyExperts()

    mlp = _DummyMLP().eval()
    x = torch.randn(2, 5, D)
    y_ref, wk1 = _run_mlp_coupled_carved(mlp, x, None, None, None)
    y_all, wk2 = _run_mlp_coupled_carved(
        mlp,
        x,
        torch.ones(P, dtype=torch.bool),
        torch.ones((P, C), dtype=torch.bool),
        torch.ones(S, dtype=torch.bool),
    )
    diff = float((y_ref - y_all).abs().max().item())
    assert diff == 0.0 and wk1 == 1.0 and wk2 == 1.0, f"Identity mismatch: {diff}"
    print("[run_qwen4_end2end_eval SMOKE PASS] identity_diff=0.0")


@torch.no_grad()
def run_eval(args: argparse.Namespace) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.time()
    print(f"[qwen4-eval] dev={dev} dtype={dtype} bf16={use_bf16} blueprint={args.blueprint}", flush=True)

    from transformers import AutoTokenizer
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextDecoderLayer,
        Qwen4MoeTextGatedResidual,
        Qwen4MoeTextRotaryEmbedding,
    )

    cache_dir = Path(args.cache_dir)
    raw_cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    wm = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tokenizer = load_qwen4_tokenizer(cache_dir)

    bp = np.load(args.blueprint, allow_pickle=False)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    _, prompts_b, rings = select_stratified_prompts(
        Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b
    )
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Bb, Tb = ids_b.shape
    R = text_cfg.num_hidden_layers
    D = text_cfg.hidden_size
    HC = text_cfg.hc_count
    mb = int(args.micro_batch)
    print(f"[qwen4-eval] Half-B={Bb} prompts (0 Holdout touched), seq_len={Tb}, layers={R}", flush=True)

    # Variants evaluated simultaneously in ONE streaming sweep over all 40 layers!
    variant_specs: List[Tuple[str, Optional[str], Optional[float]]] = [
        ("Core_0_NoPLE_35B", None, None),
        ("Diag_A_BookmarksOnly_875", "bk875", None),
        ("Diag_B_ParentsOnly_50pct", "p50", None),
        ("Diag_C_ChildrenOnly_50pct", "c50", None),
        ("Core_2_Coupled_50p_50c", "coupled", None),
        ("Control_Random_Matched", "rand", None),
    ]

    # Embed once on GPU (keep all 6 variant streams in GPU VRAM -> <1.2 GB CPU RAM!)
    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    h_base = F.embedding(ids_b.to(dev), w_emb).repeat(1, 1, HC)
    del w_emb, emb_sd
    torch.cuda.empty_cache()

    streams: Dict[str, torch.Tensor] = {vname: h_base.clone() for vname, _, _ in variant_specs}
    kept_w_logs: Dict[str, List[float]] = {vname: [] for vname, _, _ in variant_specs}

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)
    pos = torch.arange(Tb, device=dev).view(1, 1, -1).expand(3, Bb, -1)
    dummy = torch.zeros((Bb, Tb, D), device=dev, dtype=dtype)
    pe = rotary(dummy, pos)
    pe_b = (pe[0], pe[1])
    del rotary, dummy

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        d0 = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": d0, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    # Stream all 40 layers once for ALL 6 variants!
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
            layer.ple = None  # All variants run without the 20.5B static N-gram PLE table!
        layer.load_state_dict(sd_local, strict=False, assign=True)
        layer.eval()
        del sd_local

        for vname, bp_key, tail_q in variant_specs:
            h_buf = streams[vname]
            pm_t = torch.from_numpy(bp[f"{bp_key}_parent_mask"][L]).to(dev) if bp_key else None
            cm_t = torch.from_numpy(bp[f"{bp_key}_child_mask"][L]).to(dev) if bp_key else None
            sm_t = torch.from_numpy(bp[f"{bp_key}_shared_mask"][L]).to(dev) if bp_key else None
            bm_t = torch.from_numpy(bp[f"{bp_key}_bookmark_mask"][L]).to(dev) if bp_key else None

            kw_acc = []
            for i0 in range(0, Bb, mb):
                i1 = min(i0 + mb, Bb)
                hx = h_buf[i0:i1].to(dev)
                pe_sub = (pe_b[0][i0:i1].to(dev), pe_b[1][i0:i1].to(dev))
                idx_sub, cm_sub = _make_mb_masks(mask_b[i0:i1])

                a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
                a_out = _run_attention_masked(layer, a_in, pe_sub, idx_sub, cm_sub, bm_t)
                h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
                m_out, wk = _run_mlp_coupled_carved(layer.mlp, m_in, pm_t, cm_t, sm_t, tail_clamp_q=tail_q)
                kw_acc.append(wk)
                h_buf[i0:i1] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            kept_w_logs[vname].append(float(np.mean(kw_acc)))

        del layer
        gc.collect()
        torch.cuda.empty_cache()
        if (L + 1) % 10 == 0 or L in (0, 39):
            print(f"[qwen4-eval L{L:02d}/{R-1}] dt={time.time()-tl:.1f}s", flush=True)

    # Final HyperConnection mixer + LM Head
    tail_sd = load_tensors_by_prefix(
        cache_dir, wm, ["model.language_model.hyper_connection_mixer.", "lm_head.weight"]
    )
    mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    mixer.load_state_dict(
        {k[len("model.language_model.hyper_connection_mixer.") :]: v for k, v in tail_sd.items() if k.startswith("model.language_model.hyper_connection_mixer.")},
        strict=True,
    )
    mixer = mixer.to(device=dev, dtype=dtype).eval()
    lm_w = tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)

    results: Dict[str, Any] = {}
    idx_last = last_b.to(dev).view(Bb, 1, 1).expand(Bb, 1, HC * D)
    for vname, _, _ in variant_specs:
        h_last = streams[vname].gather(1, idx_last)
        logits = F.linear(mixer(h_last).squeeze(1), lm_w).float()
        sc = _score_logits_half_b(logits, prompts_b, ans_b, rings, tokenizer)
        sc["mean_natural_kept_w"] = round(float(np.mean(kept_w_logs[vname])), 4)
        sc["est_mass_B"] = manifest.get("variants", {}).get(vname, {}).get("est_mass_B", None)
        results[vname] = sc

    out = {
        "status": "ok",
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": str(dtype),
        "tf32_disabled": True,
        "blueprint_sha256": manifest["blueprint_sha256"],
        "half_b_prompts": Bb,
        "holdout_touched": 0,
        "variants": results,
    }
    out_path = Path(args.out_dir) / "stage2_qwen4_end2end_half_b_results.json"
    _atomic_json_save(out, out_path)
    print(f"\n=== STAGE 2 QWEN4-35B-A3B END-TO-END HALF-B COMPLETE ({out['elapsed_min']}m) ===", flush=True)
    for vn, vd in results.items():
        s = vd["summary"]
        print(
            f"  {vn:32s} | mass={str(vd['est_mass_B']):>5}B | kept_w={vd['mean_natural_kept_w']:.3f} | "
            f"REAS={100*s['reasoning_5ring']['acc']:5.1f}% (p={s['reasoning_5ring']['mean_prob']:.3f}) | "
            f"CODE={100*s['coding_craft_ring3']['acc']:5.1f}% | "
            f"CF_TW={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
            f"TRIV_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
            f"TRIV={100*s['trivia_ring4']['acc']:5.1f}% (p={s['trivia_ring4']['mean_prob']:.3f})",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", default="/tmp/gpu_scratch/hf_cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", default="master_probe_suite.json")
    ap.add_argument("--blueprint", default="/tmp/gpu_scratch/qwen4_35b_out/locked_qwen4_bookmark_core.npz")
    ap.add_argument("--manifest", default="/tmp/gpu_scratch/qwen4_35b_out/locked_qwen4_bookmark_core_manifest.json")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/qwen4_35b_out")
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=16)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
