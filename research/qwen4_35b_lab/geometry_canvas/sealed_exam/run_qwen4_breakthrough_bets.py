#!/usr/bin/env python3
"""Single-Pass 40-Layer Causal Verification of All 3 Breakthrough Bets (`sealed_exam/run_qwen4_breakthrough_bets.py`).

Evaluates 18 variants simultaneously in ONE streaming pass over all 40 Qwen4-35B-A3B layers on
`Half-B` (`180` prompts, `0` Holdout touched!) using strictly `Half-A`-locked blind operators:
  - Healthy `56B` (`PLE ON`) baseline intact across all 16 active breakthrough bets + `Base_56B_PLE_ON`
    and `Base_35B_PLE_OFF` (with zero-cost non-markdown argmax diagnostic on every variant).
  - Exact `0.0` determinism (`TF32=False`, `bf16`), zero constant DC injection (`no_dc` everywhere).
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

from bookmark_microscope_qwen4 import compute_hyper_effective_gain, run_attention_microscope  # noqa: E402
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

# Bounded SwiGLU mirror constant: max_{g<0} |SiLU(g)| = 0.278465; SiLU(0.45) = 0.27478
BOUNDED_MIRROR_GATE_CAP = 0.45


@torch.no_grad()
def _project_onto_basis(x: torch.Tensor, basis_kd: torch.Tensor) -> torch.Tensor:
    """Orthogonally project `x [..., D]` onto orthonormal rows `basis_kd [K, D]` (`no_dc`!)."""
    orig_dtype = x.dtype
    xf = x.float()
    u = basis_kd.float()
    proj = (xf @ u.T) @ u
    return proj.to(orig_dtype)


@torch.no_grad()
def _detach_basis(x: torch.Tensor, basis_kd: torch.Tensor) -> torch.Tensor:
    """Detach orthogonal subspace `basis_kd [K, D]` from `x [..., D]` (`no_dc`!)."""
    orig_dtype = x.dtype
    xf = x.float()
    u = basis_kd.float()
    out = xf - (xf @ u.T) @ u
    return out.to(orig_dtype)


@torch.no_grad()
def _run_experts_custom(
    experts: Any,
    x_flat: torch.Tensor,       # [N, D]
    se: torch.Tensor,           # [N, K] int64 expert indices
    rw: torch.Tensor,           # [N, K] routing weights
    sign_mode: Optional[str] = None,
    gate_cap_pc: Optional[torch.Tensor] = None,  # [P, C] blind Half-A cap
) -> torch.Tensor:
    """Exact MoE expert execution supporting functional-twin remapping and 4-quadrant SwiGLU laws."""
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
        if sign_mode == "kill_gate_pos":
            act = experts.act_fn(gate) * up * (gate <= 0).to(gate.dtype)
        elif sign_mode == "kill_gate_neg":
            act = experts.act_fn(gate) * up * (gate >= 0).to(gate.dtype)
        elif sign_mode == "kill_plus_plus":
            act = experts.act_fn(gate) * up * (~((gate > 0) & (up > 0))).to(gate.dtype)
        elif sign_mode == "cap_bounded_mirror":
            act = experts.act_fn(torch.clamp(gate, max=BOUNDED_MIRROR_GATE_CAP)) * up
        elif sign_mode == "cap_blind_q95":
            assert gate_cap_pc is not None
            cap = gate_cap_pc[eid].to(gate.dtype).unsqueeze(0)
            act = experts.act_fn(torch.minimum(gate, cap)) * up
        else:
            act = experts.act_fn(gate) * up
        ye = F.linear(act, experts.down_proj[eid])
        ye = ye * rw[tok_idx, top_pos].unsqueeze(-1).to(ye.dtype)
        rt_out.index_add_(0, tok_idx, ye.to(rt_out.dtype))
    return rt_out


@torch.no_grad()
def _score_non_markdown_extra(
    logits: torch.Tensor,
    prompts_b: List[Dict[str, Any]],
    ans_toks_b: List[Tuple[int, int]],
    tokenizer: Any,
) -> Dict[str, Any]:
    """Zero-cost diagnostic checking whether misses only put markdown (`**`, `` ` ``) ahead of the exact answer."""
    md_ids: List[int] = []
    for s in ("**", "`", "```", "*", " ", "\n", "\n\n", '"', "'"):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            md_ids.append(int(ids[0]))
    md_ids = sorted(set(md_ids))
    logits_clean = logits.clone()
    if md_ids:
        logits_clean[:, md_ids] = float("-inf")
    top1_clean = logits_clean.argmax(dim=-1).cpu().tolist()

    reas_rings = {"ring1a_abstract", "ring1b_openbook", "ring1c_tools_json", "ring2a_math_cot", "ring2b_code_trace"}
    reas_hits, reas_n = 0, 0
    code_hits, code_n = 0, 0
    triv_hits, triv_n = 0, 0
    for i, p in enumerate(prompts_b):
        t0, t1 = ans_toks_b[i]
        hit = top1_clean[i] in (t0, t1)
        r = p["ring"]
        if r in reas_rings:
            reas_n += 1
            reas_hits += int(hit)
        elif r == "ring3_coding_craft":
            code_n += 1
            code_hits += int(hit)
        elif r == "ring4_encyclopedia":
            triv_n += 1
            triv_hits += int(hit)
    return {
        "reas_nonmd_acc": round(reas_hits / max(reas_n, 1), 4),
        "code_nonmd_acc": round(code_hits / max(code_n, 1), 4),
        "triv_nonmd_acc": round(triv_hits / max(triv_n, 1), 4),
    }


def run_smoke_test() -> None:
    """Verify exact 0.0 identity, 4-quadrant completeness, twin-map identity, and orthogonal projector."""
    set_exact_det()
    N, D, P, C = 16, 32, 8, 16

    class _DummyExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = P
            self.gate_up_proj = nn.Parameter(torch.randn(P, 2 * C, D))
            self.down_proj = nn.Parameter(torch.randn(P, D, C))
            self.act_fn = F.silu

    exp = _DummyExperts().eval()
    x = torch.randn(N, D)
    se = torch.randint(0, P, (N, 2))
    rw = F.softmax(torch.randn(N, 2), dim=-1)

    y_ref = _run_experts_custom(exp, x, se, rw, sign_mode=None)
    # 1. Functional twin identity map matches exact 0.0
    id_map = torch.arange(P, dtype=torch.long)
    y_id = _run_experts_custom(exp, x, id_map[se], rw, sign_mode=None)
    assert float((y_ref - y_id).abs().max().item()) == 0.0

    # 2. Exact regime partition: kill_gate_pos + kill_gate_neg == exact full SwiGLU!
    y_neg = _run_experts_custom(exp, x, se, rw, sign_mode="kill_gate_pos")
    y_pos = _run_experts_custom(exp, x, se, rw, sign_mode="kill_gate_neg")
    part_diff = float((y_ref - (y_neg + y_pos)).abs().max().item())
    part_rel = part_diff / max(float(y_ref.abs().max().item()), 1e-8)
    assert part_rel < 1e-6, f"Regime partition rel diff too large: abs={part_diff}, rel={part_rel}"

    # 3. Duplicate expert remap works cleanly without error
    const_map = torch.zeros(P, dtype=torch.long)
    y_dup = _run_experts_custom(exp, x, const_map[se], rw, sign_mode=None)
    # Since rw sums to 1 per token, routing both slots to expert 0 equals running expert 0 with weight 1!
    y_e0 = _run_experts_custom(exp, x, torch.zeros((N, 1), dtype=torch.long), torch.ones((N, 1)), sign_mode=None)
    dup_diff = float((y_dup - y_e0).abs().max().item())
    dup_rel = dup_diff / max(float(y_e0.abs().max().item()), 1e-8)
    assert dup_rel < 1e-6, f"Duplicate twin remap rel diff too large: abs={dup_diff}, rel={dup_rel}"

    # 4. Projection + detachment identity: proj(x, U) + detach(x, U) == x
    _, _, vh = torch.linalg.svd(torch.randn(10, D), full_matrices=False)
    u = vh[:8]
    recon = _project_onto_basis(x, u) + _detach_basis(x, u)
    orth_diff = float((x - recon).abs().max().item())
    assert orth_diff < 1e-5, f"Proj+detach diff too large: {orth_diff}"

    print(
        f"[run_qwen4_breakthrough_bets SMOKE PASS] "
        f"part_rel={part_rel:.2e} dup_rel={dup_rel:.2e} orth_diff={orth_diff:.2e}"
    )


@torch.no_grad()
def run_sweep(args: argparse.Namespace) -> None:
    set_exact_det()
    dev, dtype, use_bf16 = resolve_device_and_dtype()
    t0 = time.time()
    print(f"[breakthrough-eval] dev={dev} dtype={dtype} bf16={use_bf16}", flush=True)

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

    ops = np.load(args.ops_npz, allow_pickle=False)
    bp = np.load(args.blueprint_npz, allow_pickle=False)
    manifest = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))

    # STRICT FIREWALL: Load ONLY Half-B (180 prompts). Holdout = 0 touched!
    _, prompts_b, rings = select_stratified_prompts(Path(args.suite_path), per_ring_a=1, per_ring_b=args.per_ring_b)
    ids_b, mask_b, last_b, ans_b = tokenize_batch(tokenizer, prompts_b, max_len=args.max_len)
    Bb, Tb = ids_b.shape
    R = text_cfg.num_hidden_layers       # 40
    D = text_cfg.hidden_size             # 2048
    HC = text_cfg.hc_count               # 4
    mb = int(args.micro_batch)
    print(f"[breakthrough-eval] Firewall OK: Half-B=({Bb},{Tb}) | Holdout=0 | sha={manifest['blueprint_sha256'][:12]}", flush=True)

    # All 18 variants evaluated simultaneously in ONE streaming 40-layer pass!
    variant_names: List[str] = [
        "Base_56B_PLE_ON",
        "Base_35B_PLE_OFF",
        "Bet1a_ZeroMoE_All40",
        "Bet1b_ZeroMoE_Late20",
        "Bet1c_UniversalLinear_All40",
        "Bet1d_FuncTwinCluster_K8",
        "Bet1e_FuncTwinCluster_K16",
        "Bet1f_RoutedSubspace_r128",
        "Bet1g_RoutedSubspace_r256",
        "Bet1h_RoutedSubspace_r512",
        "Bet2a_Kill_GatePos_Unbounded",
        "Bet2b_Kill_GateNeg_Bounded",
        "Bet2c_Kill_PlusPlus_Only",
        "Bet2d_Cap_GatePos_BoundedMirror",
        "Bet2e_Cap_GatePos_BlindQ95",
        "Bet3a_BookmarkOnlyRouter_L20_39",
        "Bet3b_OrthoPLEDetach_L20_39",
        "Bet3c_CoupledCollapse_OrthoDetach",
    ]

    emb_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.embed_tokens.weight"], device=str(dev))
    w_emb = emb_sd["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype)
    h_base = F.embedding(ids_b.to(dev), w_emb).repeat(1, 1, HC)
    del w_emb, emb_sd
    torch.cuda.empty_cache()

    streams: Dict[str, torch.Tensor] = {vn: h_base.clone() for vn in variant_names}

    rotary = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=dev)
    pos = torch.arange(Tb, device=dev).view(1, 1, -1).expand(3, Bb, -1)
    dummy = torch.zeros((Bb, Tb, D), device=dev, dtype=dtype)
    pe = rotary(dummy, pos)
    pe_b = (pe[0], pe[1])
    del rotary, dummy

    def _make_mb_masks(mask_sub: torch.Tensor) -> Tuple[Any, Optional[torch.Tensor]]:
        Bx, Tx = mask_sub.shape
        dx = torch.zeros((Bx, Tx, D), device=dev, dtype=dtype)
        mk = {"config": text_cfg, "inputs_embeds": dx, "attention_mask": mask_sub.to(dev), "cache": None}
        return create_compression_mask(**mk), create_recurrent_attention_mask(**mk)

    # Stream all 40 layers once for ALL 18 variants!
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

        # Layer 1 PLE (`20.5B` N-gram table) — apply to ALL healthy PLE-ON variants (skip Base_35B_PLE_OFF)!
        if layer.ple is not None:
            out_dir_p = Path(args.out_dir)
            ng_emb_b = None
            for cand in sorted(out_dir_p.glob(f"ple_emb_*b{Bb}*{Tb}*.pt")):
                blob = torch.load(cand, map_location="cpu", weights_only=True)
                if "b" in blob and tuple(blob["b"].shape[:2]) == (Bb, Tb):
                    print(f"[L{L:02d}] Reusing cached Half-B PLE embeddings from {cand.name}", flush=True)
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
                out_dir_p.mkdir(parents=True, exist_ok=True)
                torch.save({"b": ng_emb_b.cpu()}, out_dir_p / f"ple_emb_breakthrough_b{Bb}_t{Tb}.pt")

            ple_m = layer.ple
            for vn in variant_names:
                if vn == "Base_35B_PLE_OFF":
                    continue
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

        # Preload layer-L blind Half-A operators onto GPU once for all 18 variants!
        w_univ_t = torch.from_numpy(ops["univ_linear_w"][L]).to(device=dev, dtype=dtype)
        u_rt_512 = torch.from_numpy(ops["svd_routed_basis"][L]).to(device=dev, dtype=torch.float32)  # [512, D]
        u_sh_32 = torch.from_numpy(ops["svd_shared_basis"][L, :32]).to(device=dev, dtype=torch.float32)
        u_at_64 = torch.from_numpy(ops["svd_attn_basis"][L, :64]).to(device=dev, dtype=torch.float32)
        u_ple_32 = torch.from_numpy(ops["svd_static_delta_basis"][L, :32]).to(device=dev, dtype=torch.float32)
        u_det_32 = torch.from_numpy(bp["u_detach_ortho"][L]).to(device=dev, dtype=torch.float32)
        twin_k8 = torch.from_numpy(bp["twin_map_k8"][L]).to(device=dev, dtype=torch.long)
        twin_k16 = torch.from_numpy(bp["twin_map_k16"][L]).to(device=dev, dtype=torch.long)
        gate_q95 = torch.from_numpy(ops["ch_gate_pos_q95"][L]).to(device=dev, dtype=dtype)
        bk_long_h = torch.from_numpy(bp["bk_long_mask"][L]).to(device=dev)

        is_full = layer.layer_type != "linear_attention"
        n_heads = text_cfg.num_attention_heads if is_full else text_cfg.linear_num_value_heads
        o_w = (layer.self_attn.o_proj.weight if is_full else layer.linear_attn.out_proj.weight).float()

        for vn in variant_names:
            h_buf = streams[vn]
            for i0 in range(0, Bb, mb):
                i1 = min(i0 + mb, Bb)
                B_sub = i1 - i0
                hx = h_buf[i0:i1].to(dev)
                pe_sub = (pe_b[0][i0:i1].to(dev), pe_b[1][i0:i1].to(dev))
                idx_sub, cm_sub = _make_mb_masks(mask_b[i0:i1])

                # --- Attention step ---
                a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
                a_out_local: Optional[torch.Tensor] = None
                if vn == "Bet3a_BookmarkOnlyRouter_L20_39" and L >= 20:
                    a_res = run_attention_microscope(layer, a_in, pe_sub, idx_sub, cm_sub, want_full_weights=False)
                    a_out = a_res["out"]
                    # Compute local-head output vector directly from captured pre_o
                    loc_m = (~bk_long_h[:n_heads]).view(1, 1, n_heads, 1).float()
                    pre_loc = (a_res["pre_o"] * loc_m).reshape(B_sub, Tb, -1)
                    a_out_local = F.linear(pre_loc, o_w).to(dtype)
                else:
                    if is_full:
                        a_out, _ = layer.self_attn(a_in, pe_sub, attention_mask=idx_sub, cache=None)
                    else:
                        a_out = layer.linear_attn(a_in, cache=None, attention_mask=cm_sub)

                if vn == "Bet3c_CoupledCollapse_OrthoDetach":
                    a_out = _project_onto_basis(a_out, u_at_64)

                h_post_a = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

                # --- MLP step ---
                m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_post_a)
                m_flat = m_in.view(-1, D)

                if vn in ("Base_56B_PLE_ON", "Base_35B_PLE_OFF") or (
                    vn in ("Bet1b_ZeroMoE_Late20", "Bet3a_BookmarkOnlyRouter_L20_39", "Bet3b_OrthoPLEDetach_L20_39")
                    and L < 20
                ):
                    m_out = layer.mlp(m_in)
                else:
                    sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)
                    if vn == "Bet3c_CoupledCollapse_OrthoDetach":
                        sh_o = _project_onto_basis(sh_o, u_sh_32)

                    if vn in ("Bet1a_ZeroMoE_All40", "Bet1b_ZeroMoE_Late20"):
                        rt_o = torch.zeros_like(m_flat)
                    elif vn == "Bet1c_UniversalLinear_All40":
                        rt_o = F.linear(m_flat, w_univ_t)
                    elif vn == "Bet1d_FuncTwinCluster_K8":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _run_experts_custom(layer.mlp.experts, m_flat, twin_k8[se.long()], rw)
                    elif vn == "Bet1e_FuncTwinCluster_K16":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _run_experts_custom(layer.mlp.experts, m_flat, twin_k16[se.long()], rw)
                    elif vn == "Bet1f_RoutedSubspace_r128":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _project_onto_basis(layer.mlp.experts(m_flat, se, rw), u_rt_512[:128])
                    elif vn == "Bet1g_RoutedSubspace_r256":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _project_onto_basis(layer.mlp.experts(m_flat, se, rw), u_rt_512[:256])
                    elif vn == "Bet1h_RoutedSubspace_r512":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _project_onto_basis(layer.mlp.experts(m_flat, se, rw), u_rt_512[:512])
                    elif vn == "Bet2a_Kill_GatePos_Unbounded":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _run_experts_custom(layer.mlp.experts, m_flat, se.long(), rw, sign_mode="kill_gate_pos")
                    elif vn == "Bet2b_Kill_GateNeg_Bounded":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _run_experts_custom(layer.mlp.experts, m_flat, se.long(), rw, sign_mode="kill_gate_neg")
                    elif vn == "Bet2c_Kill_PlusPlus_Only":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _run_experts_custom(layer.mlp.experts, m_flat, se.long(), rw, sign_mode="kill_plus_plus")
                    elif vn == "Bet2d_Cap_GatePos_BoundedMirror":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _run_experts_custom(layer.mlp.experts, m_flat, se.long(), rw, sign_mode="cap_bounded_mirror")
                    elif vn == "Bet2e_Cap_GatePos_BlindQ95":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _run_experts_custom(layer.mlp.experts, m_flat, se.long(), rw, sign_mode="cap_blind_q95", gate_cap_pc=gate_q95)
                    elif vn == "Bet3a_BookmarkOnlyRouter_L20_39":
                        assert a_out_local is not None
                        eff_g = compute_hyper_effective_gain(layer.mlp_hyper_connection, h_post_a, a_inj)
                        m_clean = m_in.float() - (a_out_local.float() * eff_g)
                        m_clean_flat = _detach_basis(m_clean.view(-1, D), u_ple_32)
                        # Preserve exact per-token RMS scale so router temperature is undisturbed
                        orig_n = m_flat.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        cln_n = m_clean_flat.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        m_route = (m_clean_flat.float() * (orig_n / cln_n)).to(dtype)
                        _, rw, se = layer.mlp.gate(m_route)
                        rt_o = layer.mlp.experts(m_flat, se, rw)
                    elif vn == "Bet3b_OrthoPLEDetach_L20_39":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = layer.mlp.experts(m_flat, se, rw)
                    elif vn == "Bet3c_CoupledCollapse_OrthoDetach":
                        _, rw, se = layer.mlp.gate(m_flat)
                        rt_o = _project_onto_basis(layer.mlp.experts(m_flat, se, rw), u_rt_512[:256])
                    else:
                        raise ValueError(f"Unknown variant {vn}")

                    m_comb = rt_o + sh_o
                    if vn in ("Bet3b_OrthoPLEDetach_L20_39", "Bet3c_CoupledCollapse_OrthoDetach") and L >= 20:
                        m_comb = _detach_basis(m_comb, u_det_32)
                    m_out = m_comb.view(B_sub, Tb, D)

                h_buf[i0:i1] = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)

        del w_univ_t, u_rt_512, u_sh_32, u_at_64, u_ple_32, u_det_32, twin_k8, twin_k16, gate_q95, bk_long_h, o_w, layer
        gc.collect()
        torch.cuda.empty_cache()
        if (L + 1) % 10 == 0 or L in (0, 1, 19, 20, 39):
            print(f"[breakthrough-eval L{L:02d}/{R-1}] dt={time.time()-tl:.1f}s", flush=True)

    # Final HyperConnection mixer + LM Head
    tail_sd = load_tensors_by_prefix(cache_dir, wm, ["model.language_model.hyper_connection_mixer.", "lm_head.weight"])
    mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    mixer.load_state_dict(
        {k[len("model.language_model.hyper_connection_mixer.") :]: v for k, v in tail_sd.items() if k.startswith("model.language_model.hyper_connection_mixer.")},
        strict=True,
    )
    mixer = mixer.to(device=dev, dtype=dtype).eval()
    lm_w = tail_sd["lm_head.weight"].to(device=dev, dtype=dtype)

    est_masses = manifest.get("est_backbone_mass_B", {})
    results: Dict[str, Any] = {}
    idx_last = last_b.to(dev).view(Bb, 1, 1).expand(Bb, 1, HC * D)
    for vn in variant_names:
        h_last = streams[vn].gather(1, idx_last)
        logits = F.linear(mixer(h_last).squeeze(1), lm_w).float()
        sc = _score_logits_half_b(logits, prompts_b, ans_b, rings, tokenizer)
        sc["non_markdown_diag"] = _score_non_markdown_extra(logits, prompts_b, ans_b, tokenizer)
        sc["est_backbone_mass_B"] = est_masses.get(vn, None)
        results[vn] = sc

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
    out_path = Path(args.out_dir) / "stage3_breakthrough_bets_half_b.json"
    _atomic_json_save(out, out_path)
    print(f"\n=== STAGE 3 BREAKTHROUGH BETS HALF-B COMPLETE ({out['elapsed_min']}m, 0 Holdout touched!) ===", flush=True)
    for vn in variant_names:
        vd = results[vn]
        s = vd["summary"]
        nm = vd["non_markdown_diag"]
        ms = f"{vd['est_backbone_mass_B']:>4.2f}B" if vd["est_backbone_mass_B"] is not None else "  -- "
        print(
            f"  {vn:34s} | {ms} | "
            f"REAS={100*s['reasoning_5ring']['acc']:5.1f}% (nm={100*nm['reas_nonmd_acc']:5.1f}%) | "
            f"CODE={100*s['coding_craft_ring3']['acc']:5.1f}% (nm={100*nm['code_nonmd_acc']:5.1f}%) | "
            f"CF={100*s['twins_counterfactual_openbook']['acc']:5.1f}% | "
            f"TR_TW={100*s['twins_closed_book_trivia']['acc']:5.1f}% | "
            f"TRIV={100*s['trivia_ring4']['acc']:5.1f}%",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", default="/cache/qwen4_35b_a3b")
    ap.add_argument("--suite_path", default="/workspace/master_probe_suite.json")
    ap.add_argument("--ops_npz", default="/cache/out/qwen4_breakthrough_half_a_ops.npz")
    ap.add_argument("--blueprint_npz", default="/cache/out/locked_breakthrough_blueprint.npz")
    ap.add_argument("--manifest_json", default="/cache/out/locked_breakthrough_manifest.json")
    ap.add_argument("--out_dir", default="/cache/out")
    ap.add_argument("--per_ring_b", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--micro_batch", type=int, default=64)
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test()
    else:
        run_sweep(args)


if __name__ == "__main__":
    main()
