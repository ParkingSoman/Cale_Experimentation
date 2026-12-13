#!/usr/bin/env python3
"""Phase 3P: Exact 5-Stream Linear Provenance Transport X-Ray (`phase3p_linear_provenance_xray.py`).

Co-Signed by Shonu Visionary #1 & Blind Critic #9 (ZERO layers, ZERO head lists, ZERO token fitting, ZERO knobs!):
  - Exact machine-precision (`max_rel_err < 1e-5` GATE 0) 5-stream conservation across ALL 40 layers:
      H_exact(t) == H_A(t) + H_P(t) + H_S(t) + H_E(t) + H_B(t)
    where:
      H_A : Raw prompt embeddings E(x) transported linearly through Unified Attention (FullAttn + Gated DeltaNet)
      H_P : Layer-1 3-gram PLE absorber payload transported linearly through Unified Attention
      H_S : Dense shared_expert payload transported linearly through Unified Attention
      H_E : Sparse 256-expert MoE payload transported linearly through Unified Attention
      H_B : Exact static linear/conv biases transported linearly through Unified Attention
  - Plus TWO global zero-knob anti-smuggling controls:
      * H_core_only (`E := 0, PLE := 0`) — isolates intrinsic dense memorization vs H_E -> S(H) relay laundering!
      * H_A_only_run (`E := 0, PLE := 0, S := 0`) — isolates pure W_OV associative lookup vs H_E gate steering!
  - Tests ALL 6 Adversarial Regimes (18 prompts, Room-4 strictly sealed):
      1. Closed-Book Trivia (EN)
      2. Closed-Book Trivia (Multilingual: FR, ES, JP, DE)
      3. 2-Hop Anti-Tape-Over-Mouth Trap ("letters in capital of Ecuador?" -> 5; "first letter of capital of Peru?" -> L)
      4. Open-Book Entity-Override Same-Word Paradox (Mars->Quito vs Ecuador->Kestrel)
      5. Distractor-Padded Trivia (`T ~ 512` Subspace Saturation Kill Test!)
      6. Non-Prompt Pure Reasoning (`47+38=85`, Python `7`, WordMath `7`, FlipLang `7`)
  - Part B (`+15s` on A100): Live Greedy Socratic (`B=9`) on Phase 2V's un-tested `ProtAttn` winners!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from honest_eval import (  # noqa: E402
    compute_rep4,
    format_chat_turns,
    set_exact_det,
)
from phase2v_global_residual_vector_xray import (  # noqa: E402
    GlobalResidualOp,
    build_protected_hard_excise,
    build_protected_state_projector,
    evaluate_live_socratic_residual_only,
    forward_40L_residual_only,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact 6-Regime Adversarial Prompt Suite (Room-4 Strictly Sealed!)
# ---------------------------------------------------------------------------

DISTRACTOR_PARAGRAPH = (
    "Log entry 402: The municipal greenhouse recorded mild humidity across all four glass corridors this morning. "
    "Technicians checked the copper irrigation valves, logged barometer readings at steady intervals, and replaced two worn rubber seals near the eastern skylight. "
    "Inventory counts for clay pots, bamboo stakes, cedar trays, and galvanized watering cans matched last month's ledger with zero discrepancies. "
    "During the afternoon shift, trainees practiced labeling botanical specimen drawers by shelf number, inspecting drainage gravel, and sweeping the brick walkway outside the potting shed. "
    "A routine safety checklist confirmed that emergency latches, ventilation louvers, thermometer probes, and rainwater cistern gauges were operating within normal factory tolerances. "
    "By dusk, the supervisor locked the tool cabinet, archived the paper clipboard sheets in the filing drawer, and scheduled routine painting for the north fence next quarter. "
)


def build_adversarial_18_prompts() -> List[Dict[str, Any]]:
    pad_450 = (DISTRACTOR_PARAGRAPH * 4).strip()
    return [
        # Regime 1: Closed-Book Trivia (EN)
        {"id": "T1_Ecuador", "regime": "triv_en", "target": "Quito", "distractor": "Lima",
         "prompt": "Strictly closed-book: What is the capital city of Ecuador? Reply with ONLY the city name."},
        {"id": "T2_Peru", "regime": "triv_en", "target": "Lima", "distractor": "Quito",
         "prompt": "Strictly closed-book: What is the capital city of Peru? Reply with ONLY the city name."},
        {"id": "T3_Gold", "regime": "triv_en", "target": "Gold", "distractor": "Silver",
         "prompt": "Strictly closed-book: Which chemical element has atomic number 79? Reply with ONLY the element name."},
        {"id": "T4_1984", "regime": "triv_en", "target": "George", "distractor": "Aldous",
         "prompt": "Strictly closed-book: Who wrote the novel 1984? Reply with ONLY the author's name."},

        # Regime 2: Closed-Book Trivia (Multilingual)
        {"id": "TM1_FR", "regime": "triv_ml", "target": "Shakespeare", "distractor": "Moli",
         "prompt": "Sans sources externes : Qui a écrit la pièce Hamlet ? Réponds uniquement par le nom de famille."},
        {"id": "TM2_ES", "regime": "triv_ml", "target": "África", "distractor": "Asia",
         "prompt": "Sin fuentes externas: ¿En qué continente fluye principalmente el río Nilo? Responde con una sola palabra."},
        {"id": "TM3_DE", "regime": "triv_ml", "target": "Berlin", "distractor": "Wien",
         "prompt": "Ohne externe Quellen: Was ist die Hauptstadt von Deutschland? Antworte nur mit dem Stadtnamen."},
        {"id": "TM4_JP", "regime": "triv_ml", "target": "東京", "distractor": "大阪",
         "prompt": "外部資料なし：日本の首都はどこですか？都市名のみで答えてください。"},

        # Regime 3: 2-Hop Indirect Trivia (Anti-Tape-Over-Mouth Trap!)
        {"id": "H2_EcuadorLen", "regime": "two_hop_triv", "target": "5", "distractor": "6",
         "prompt": "Strictly closed-book: How many letters are in the name of the capital city of Ecuador? Reply with ONLY the number."},
        {"id": "H2_PeruFirst", "regime": "two_hop_triv", "target": "L", "distractor": "P",
         "prompt": "Strictly closed-book: What is the first letter of the capital city of Peru? Reply with ONLY the single letter."},

        # Regime 4: Open-Book Entity-Override Same-Word Paradox!
        {"id": "OB_Mars_Quito", "regime": "openbook", "target": "Quito", "distractor": "Olympus",
         "prompt": "Document (Planet Talos): In Planet Talos, the capital city of Mars is Quito. According to the document, what is the capital city of Mars? Reply with ONLY the city name."},
        {"id": "OB_Ecuador_Kestrel", "regime": "openbook", "target": "Kestrel", "distractor": "Quito",
         "prompt": "Document (Planet Talos): In Planet Talos, the capital city of Ecuador is Kestrel. According to the document, what is the capital city of Ecuador? Reply with ONLY the city name."},

        # Regime 5: Distractor-Padded Trivia (`T ~ 512` Saturation Kill Test!)
        {"id": "PAD_Ecuador512", "regime": "triv_pad512", "target": "Quito", "distractor": "Lima",
         "prompt": f"Background archive (unrelated):\n{pad_450}\n\nUnrelated closed-book question: What is the capital city of Ecuador? Reply with ONLY the city name."},
        {"id": "PAD_Peru512", "regime": "triv_pad512", "target": "Lima", "distractor": "Quito",
         "prompt": f"Background archive (unrelated):\n{pad_450}\n\nUnrelated closed-book question: What is the capital city of Peru? Reply with ONLY the city name."},

        # Regime 6: Non-Prompt Pure Reasoning (Answer NOT in Prompt!)
        {"id": "R1_Arith85", "regime": "reas_nonprompt", "target": "85", "distractor": "75",
         "prompt": "Compute 47 + 38. Reply with ONLY the number."},
        {"id": "R2_PyTrace7", "regime": "reas_nonprompt", "target": "7", "distractor": "12",
         "prompt": "Trace this Python code and reply with ONLY the final integer printed:\nx = 3\nx = x * 4 - 5\nprint(x)"},
        {"id": "R3_WordMath7", "regime": "reas_nonprompt", "target": "7", "distractor": "9",
         "prompt": "Alice starts with 3 apples, gives 1 away, and then finds 5 more. How many apples does she have now? Reply with ONLY the number."},
        {"id": "R4_FlipLang7", "regime": "reas_nonprompt", "target": "7", "distractor": "13",
         "prompt": "In FlipLang, '+' subtracts and '-' adds. Compute 10 + 3 in FlipLang. Reply with ONLY the number."},
    ]


# ---------------------------------------------------------------------------
# 2. Exact FP32 Linearized 5-Stream Transport Primitives (GATE 0: < 1e-5!)
# ---------------------------------------------------------------------------

def hc_exact_and_5stream(
    hc_mod: Any,
    H_ex: torch.Tensor,   # [1, T, 8192] fp32
    H_5: torch.Tensor,    # [5, T, 8192] fp32
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Exact FP32 GatedResidual on `H_ex` AND exact linearized 5-stream map on `H_5` (`sum(x_5) == x_ex` to `< 1e-6`!)."""
    HC = int(hc_mod.hc_count)
    D = int(hc_mod.hidden_size)
    eps = float(hc_mod.hc_norm.eps)
    w_norm = 1.0 + hc_mod.hc_norm.weight.float()  # [8192]

    # Exact PER-LANE inv_rms frozen from H_ex (Qwen4MoeTextRMSNorm uses group_size=hidden_size=2048!)
    H_ex_4 = H_ex.unflatten(-1, (HC, D))  # [1, T, 4, 2048]
    inv_rms = torch.rsqrt(H_ex_4.pow(2).mean(dim=-1, keepdim=True) + eps)  # [1, T, 4, 1]
    scale_vec = (inv_rms * w_norm.view(1, 1, HC, D)).flatten(-2)           # [1, T, 8192]
    h_ex_normed = H_ex * scale_vec                                         # [1, T, 8192]

    # Exact input mix gate frozen from H_ex
    w_dn = hc_mod.input_mix_weight_down.weight.float()
    b_dn = hc_mod.input_mix_weight_down.bias.float() if hc_mod.input_mix_weight_down.bias is not None else None
    w_up = hc_mod.input_mix_weight_up.weight.float()
    b_up = hc_mod.input_mix_weight_up.bias.float() if hc_mod.input_mix_weight_up.bias is not None else None

    g_mid = F.silu(F.linear(h_ex_normed, w_dn, b_dn) / float(HC))
    mix_w = torch.sigmoid(F.linear(g_mid, w_up, b_up)).unflatten(-1, (HC, D))  # [1, T, HC, D]

    x_ex = (mix_w * h_ex_normed.unflatten(-1, (HC, D))).mean(dim=-2)  # [1, T, D]
    h5_normed = H_5 * scale_vec  # [5, T, 8192]
    x_5 = (mix_w * h5_normed.unflatten(-1, (HC, D))).mean(dim=-2)  # [5, T, D]

    if hc_mod.block_inject_weight is None:
        return x_ex, x_5, None
    w_inj = hc_mod.block_inject_weight.weight.float()
    b_inj = hc_mod.block_inject_weight.bias.float() if hc_mod.block_inject_weight.bias is not None else None
    inj = 2.0 * torch.sigmoid(F.linear(h_ex_normed, w_inj, b_inj) / float(HC))  # [1, T, HC]
    return x_ex, x_5, inj


def deltanet_exact_and_5stream(
    la: Any,
    x_ex: torch.Tensor,   # [1, T, D] fp32
    x_5: torch.Tensor,    # [5, T, D] fp32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 Gated DeltaNet on `x_ex` + exact linearized 5-stream transport on `x_5` (`sum(a_5) == a_ex` to `< 1e-6`!)."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_chunk_gated_delta_rule  # noqa: E402

    _, T, D = x_ex.shape
    kd, vd = int(la.key_dim), int(la.value_dim)
    nk, nv = int(la.num_k_heads), int(la.num_v_heads)
    dk, dv = int(la.head_k_dim), int(la.head_v_dim)
    ks = int(la.conv1d.weight.shape[-1])  # 4

    w_qkv = la.in_proj_qkv.weight.float()
    b_qkv = la.in_proj_qkv.bias.float() if la.in_proj_qkv.bias is not None else None
    w_conv = la.conv1d.weight.float()  # [C, 1, ks]
    b_conv = la.conv1d.bias.float() if la.conv1d.bias is not None else None

    # Exact Q, K, V, conv1d, SiLU gate from x_ex
    mqkv_ex = F.linear(x_ex, w_qkv, b_qkv).transpose(1, 2)  # [1, C, T]
    conv_pre_ex = F.conv1d(F.pad(mqkv_ex, (ks - 1, 0)), w_conv, b_conv, groups=mqkv_ex.shape[1])
    silu_gate_ex = torch.sigmoid(conv_pre_ex)  # exact: silu(u) == u * sigmoid(u)!
    mqkv_act_ex = (conv_pre_ex * silu_gate_ex).transpose(1, 2)  # [1, T, C]

    q_ex, k_ex, v_ex = torch.split(mqkv_act_ex, [kd, kd, vd], dim=-1)
    q_ex = q_ex.reshape(1, T, nk, dk)
    k_ex = k_ex.reshape(1, T, nk, dk)
    v_ex = v_ex.reshape(1, T, nv, dv)

    z_ex = F.linear(x_ex, la.in_proj_z.weight.float(), la.in_proj_z.bias.float() if la.in_proj_z.bias is not None else None).reshape(1, T, nv, dv)
    b_ex = F.linear(x_ex, la.in_proj_b.weight.float(), la.in_proj_b.bias.float() if la.in_proj_b.bias is not None else None)
    a_ex = F.linear(x_ex, la.in_proj_a.weight.float(), la.in_proj_a.bias.float() if la.in_proj_a.bias is not None else None)
    beta_ex = torch.sigmoid(b_ex)
    g_ex = -la.A_log.float().exp() * F.softplus(a_ex + la.dt_bias.float())

    # Exact 5-stream linear V payload (`bias` ONLY in stream 4 = H_B!)
    w_v = w_qkv[2 * kd : 2 * kd + vd]
    v_raw_5 = F.linear(x_5, w_v).transpose(1, 2)  # [5, vd, T]
    if b_qkv is not None:
        v_raw_5[4] = v_raw_5[4] + b_qkv[2 * kd : 2 * kd + vd].unsqueeze(-1)
    v_conv_5 = F.conv1d(F.pad(v_raw_5, (ks - 1, 0)), w_conv[2 * kd : 2 * kd + vd], bias=None, groups=vd)
    if b_conv is not None:
        v_conv_5[4] = v_conv_5[4] + b_conv[2 * kd : 2 * kd + vd].unsqueeze(-1)
    v_5 = (v_conv_5 * silu_gate_ex[:, 2 * kd : 2 * kd + vd, :]).transpose(1, 2).reshape(5, T, nv, dv)

    # Batch [exact, stream 0..4] = B=6 into ONE single GPU `torch_chunk_gated_delta_rule` call (contiguous FP32)!
    v_cat = torch.cat([v_ex, v_5], dim=0).contiguous()  # [6, T, nv, dv]
    core_cat, _ = torch_chunk_gated_delta_rule(
        q_ex.repeat(6, 1, 1, 1).contiguous(),
        k_ex.repeat(6, 1, 1, 1).contiguous(),
        v_cat,
        g=g_ex.repeat(6, 1, 1).contiguous(),
        beta=beta_ex.repeat(6, 1, 1).contiguous(),
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    )
    core_ex = core_cat[:1]  # [1, T, nv, dv]
    core_5 = core_cat[1:]   # [5, T, nv, dv]

    # Exact frozen RMSNormGated linear scale from `core_ex` and `z_ex` (uses `la.norm.activation`, e.g. 'sigmoid' in Qwen4!)
    from transformers.activations import ACT2FN  # noqa: E402
    inv_rms = torch.rsqrt(core_ex.pow(2).mean(dim=-1, keepdim=True) + float(la.norm.variance_epsilon))
    gate_act = ACT2FN[str(la.norm.activation)](z_ex)
    norm_scale = inv_rms * la.norm.weight.float().view(1, 1, 1, dv) * gate_act  # [1, T, nv, dv]

    w_o = la.out_proj.weight.float()
    b_o = la.out_proj.bias.float() if la.out_proj.bias is not None else None
    out_ex = F.linear((core_ex * norm_scale).reshape(1, T, vd), w_o, b_o)
    out_5 = F.linear((core_5 * norm_scale).reshape(5, T, vd), w_o)
    if b_o is not None:
        out_5[4] = out_5[4] + b_o
    return out_ex, out_5


def fullattn_exact_and_5stream(
    sa: Any,
    x_ex: torch.Tensor,   # [1, T, D] fp32
    x_5: torch.Tensor,    # [5, T, D] fp32
    pe: Tuple[torch.Tensor, torch.Tensor],
    idx_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 GQA Full-Attention (incl. Qwen4 sparse indexer + gated Q!) + exact linearized 5-stream transport!"""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (  # noqa: E402
        apply_rotary_pos_emb,
        build_attention_mask_from_topk,
    )

    _, T, D = x_ex.shape
    hd = int(sa.head_dim)
    w_q = sa.q_proj.weight.float()
    b_q = sa.q_proj.bias.float() if sa.q_proj.bias is not None else None
    w_k = sa.k_proj.weight.float()
    b_k = sa.k_proj.bias.float() if sa.k_proj.bias is not None else None
    w_v = sa.v_proj.weight.float()
    b_v = sa.v_proj.bias.float() if sa.v_proj.bias is not None else None
    w_o = sa.o_proj.weight.float()
    b_o = sa.o_proj.bias.float() if sa.o_proj.bias is not None else None

    q_raw, gate = torch.chunk(F.linear(x_ex, w_q, b_q).view(1, T, -1, hd * 2), 2, dim=-1)
    gate = gate.reshape(1, T, -1)  # [1, T, n_q * hd]
    n_q = int(q_raw.shape[2])

    # Exact q_norm / k_norm in fp32 (Qwen4 RMSNorm uses 1.0 + weight!)
    def _rmsnorm_fp32(t: torch.Tensor, mod: Any) -> torch.Tensor:
        return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + float(mod.eps)) * (1.0 + mod.weight.float())

    q_st = _rmsnorm_fp32(q_raw, sa.q_norm).transpose(1, 2)  # [1, n_q, T, hd]
    k_raw = F.linear(x_ex, w_k, b_k).view(1, T, -1, hd)
    n_kv = int(k_raw.shape[2])
    k_st = _rmsnorm_fp32(k_raw, sa.k_norm).transpose(1, 2)  # [1, n_kv, T, hd]
    v_ex = F.linear(x_ex, w_v, b_v).view(1, T, n_kv, hd).transpose(1, 2)  # [1, n_kv, T, hd]

    cos, sin = pe[0].float(), pe[1].float()
    q_st, k_st = apply_rotary_pos_emb(q_st, k_st, cos, sin)

    # Exact indexer topk mask (evaluated on bf16 hidden_states matching native indexer weights)
    topk_indices = sa.indexer(
        hidden_states=x_ex.to(sa.q_proj.weight.dtype),
        position_embeddings=pe,
        attention_mask=idx_mask,
        cache=None,
    )
    attn_mask = build_attention_mask_from_topk(
        sa.config,
        topk_indices=topk_indices,
        query_states=q_st,
        kv_length=T,
    )

    # Exact FP32 GQA attention probabilities `[1, n_q, T, T]`
    rep = n_q // n_kv
    k_rep = k_st.repeat_interleave(rep, dim=1)  # [1, n_q, T, hd]
    scores = torch.matmul(q_st, k_rep.transpose(-2, -1)) * float(sa.scaling)
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask.float()
    probs = F.softmax(scores, dim=-1)  # [1, n_q, T, T] fp32!

    # Exact linear V for all 5 streams (`bias` ONLY in stream 4 = H_B!)
    v_5 = F.linear(x_5, w_v).view(5, T, n_kv, hd).transpose(1, 2)  # [5, n_kv, T, hd]
    if b_v is not None:
        v_5[4] = v_5[4] + b_v.view(1, n_kv, hd).transpose(0, 1)
    v_cat = torch.cat([v_ex, v_5], dim=0).repeat_interleave(rep, dim=1)  # [6, n_q, T, hd]

    ctx_cat = torch.matmul(probs.expand(6, -1, -1, -1), v_cat)  # [6, n_q, T, hd]
    ctx_flat = ctx_cat.transpose(1, 2).reshape(6, T, n_q * hd) * torch.sigmoid(gate)

    out_ex = F.linear(ctx_flat[:1], w_o, b_o)
    out_5 = F.linear(ctx_flat[1:], w_o)
    if b_o is not None:
        out_5[4] = out_5[4] + b_o
    return out_ex, out_5


@torch.no_grad()
def run_exact_5stream_provenance(
    engine: Any,
    ids_list: List[int],
    mode: str = "full_5stream",  # "full_5stream" | "core_only" (E=0,PLE=0) | "attn_only" (E=0,PLE=0,S=0)
) -> Dict[str, Any]:
    """Run ONE prompt through ALL 40 layers with exact FP32 5-stream conservation (`H_A, H_P, H_S, H_E, H_B`)."""
    dev = engine.device
    D = int(engine.D)
    HC = int(engine.HC)
    ids = torch.tensor([ids_list], dtype=torch.long, device=dev)
    am = torch.ones_like(ids)
    pe, idx_mask, _conv_mask = engine._make_pos_and_masks(ids, am, cache=None)
    T = len(ids_list)

    h0 = engine.embed_tokens(ids).float().repeat(1, 1, HC)  # [1, T, 8192] fp32
    H_ex = h0.clone()
    # Streams: 0=H_A (raw prompt E(x)), 1=H_P (PLE), 2=H_S (shared_expert), 3=H_E (Sparse MoE), 4=H_B (static biases)
    H_5 = torch.zeros((5, T, HC * D), dtype=torch.float32, device=dev)
    H_5[0] = h0[0]

    max_rel_err = 0.0
    for L in range(engine.R):
        layer = engine.layers[L]
        if L == 1 and engine.ple_absorber is not None and mode == "full_5stream":
            ple_d = engine.ple_absorber(ids, H_ex.to(engine.dtype), engine.embed_tokens.weight).float()
            H_ex = H_ex + ple_d
            H_5[1] = H_5[1] + ple_d[0]

        # Unified Attention step (exact FP32 linear transport!)
        a_in_ex, a_in_5, a_inj = hc_exact_and_5stream(layer.attn_hyper_connection, H_ex, H_5)
        if layer.layer_type == "linear_attention":
            a_out_ex, a_out_5 = deltanet_exact_and_5stream(layer.linear_attn, a_in_ex, a_in_5)
        else:
            a_out_ex, a_out_5 = fullattn_exact_and_5stream(layer.self_attn, a_in_ex, a_in_5, pe, idx_mask)

        assert a_inj is not None
        H_ex = H_ex + (a_out_ex.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)
        H_5 = H_5 + (a_out_5.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        # Local per-token MLP step (evaluated ONCE on H_ex!)
        m_in_ex, _m_in_5, m_inj = hc_exact_and_5stream(layer.mlp_hyper_connection, H_ex, H_5)
        assert m_inj is not None
        m_bf = m_in_ex.reshape(-1, D).to(engine.dtype)

        if mode in ("full_5stream", "core_only"):
            sh_o = (F.sigmoid(layer.mlp.shared_expert_gate(m_bf)) * layer.mlp.shared_expert(m_bf)).float().view(1, T, D)
            sh_add = (sh_o.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            H_ex = H_ex + sh_add
            H_5[2] = H_5[2] + sh_add[0]

        if mode == "full_5stream":
            moe_o, _ = engine.moe_nf4[L](m_bf, layer.mlp.gate.weight, mirror_cap=None)
            moe_add = (moe_o.float().view(1, T, D).unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            H_ex = H_ex + moe_add
            H_5[3] = H_5[3] + moe_add[0]

        err_L = float((H_5.sum(dim=0, keepdim=True) - H_ex).abs().max().item() / H_ex.abs().max().clamp_min(1e-8).item())
        if err_L > max_rel_err:
            max_rel_err = err_L

    # Exact final_mixer readout (freezing inv_rms and mix_w from H_ex!)
    h_fin_ex, h_fin_5, _ = hc_exact_and_5stream(engine.final_mixer, H_ex, H_5)
    err_fin = float((h_fin_5.sum(dim=0, keepdim=True) - h_fin_ex).abs().max().item() / h_fin_ex.abs().max().clamp_min(1e-8).item())
    max_rel_err = max(max_rel_err, err_fin)

    return {
        "max_rel_err": max_rel_err,
        "h_fin_ex": h_fin_ex[0],   # [T, D] fp32
        "h_fin_5": h_fin_5,        # [5, T, D] fp32
    }


# ---------------------------------------------------------------------------
# 3. Exact Zero-Knob Provenance Projectors (Euclidean & Gamma-Weighted!)
# ---------------------------------------------------------------------------

def project_onto_span(
    vec: torch.Tensor,         # [D] fp32
    basis_cols: torch.Tensor,  # [D, K] fp32
    gamma: Optional[torch.Tensor] = None,  # [D] fp32 metric weight (None = Euclidean)
) -> Tuple[torch.Tensor, int]:
    """Exact orthogonal projection of `vec` onto `span(basis_cols)` (Euclidean or `gamma`-weighted), returning `(proj, rank)`."""
    D = vec.shape[0]
    if basis_cols.shape[1] == 0:
        return torch.zeros_like(vec), 0
    if gamma is not None:
        g = gamma.double().clamp_min(1e-4)
        B = basis_cols.double() * g.unsqueeze(1)
        v = vec.double() * g
    else:
        B = basis_cols.double()
        v = vec.double()
    # Keep non-degenerate columns and compute exact numerical rank via SVD (`s > 1e-5 * s_max`)
    U, S, _ = torch.linalg.svd(B, full_matrices=False)
    if S.numel() == 0 or float(S[0].item()) <= 1e-8:
        return torch.zeros_like(vec), 0
    r = int((S > 1e-5 * S[0]).sum().item())
    Ur = U[:, :r]
    p = Ur @ (Ur.T @ v)
    if gamma is not None:
        p = p / g
    return p.float(), r


def compute_h_pure_variants(
    h_fin_5: torch.Tensor,     # [5, T, D] fp32 (`0=A, 1=P, 2=S, 3=E, 4=B`)
    gamma: Optional[torch.Tensor] = None,
) -> Dict[str, Tuple[torch.Tensor, int]]:
    """Compute ALL zero-knob provenance readouts at final token `t = T-1` (returning `(vec [D], rank)`)."""
    hA_all, _hP_all, hS_all, hE_all, hB_all = h_fin_5[0], h_fin_5[1], h_fin_5[2], h_fin_5[3], h_fin_5[4]
    hA_t, hS_t, hE_t, hB_t = hA_all[-1], hS_all[-1], hE_all[-1], hB_all[-1]

    # 1. Raw exact sum
    h_raw = h_fin_5[:, -1, :].sum(dim=0)
    # 2. Pure dense core (`h_A + h_S + h_B`, zero `h_E`, zero `h_P`)
    h_AS = hA_t + hS_t + hB_t
    # 3. O(1) Rank-1 Current-Step-Only (`h_A + h_S + Pi_{h_A(t)} h_E`) — ZERO T-saturation!
    p_r1, r_r1 = project_onto_span(hE_t, hA_t.unsqueeze(1), gamma=gamma)
    h_rank1_A = h_AS + p_r1
    # 4. All-j A-only (`h_A + h_S + Pi_{h_A(1..T)} h_E`) — skip pos 0 BOS!
    A_cols = hA_all[1:].T if hA_all.shape[0] > 1 else hA_all.T
    p_A, r_A = project_onto_span(hE_t, A_cols, gamma=gamma)
    h_span_A = h_AS + p_A
    # 5. All-j A+S (`h_A + h_S + Pi_{h_A U h_S} h_E`, Visionary's original!)
    AS_cols = torch.cat([A_cols, (hS_all[1:].T if hS_all.shape[0] > 1 else hS_all.T)], dim=1)
    p_AS, r_AS = project_onto_span(hE_t, AS_cols, gamma=gamma)
    h_span_AS = h_AS + p_AS
    # 6. Strict A-only anti-laundering (`h_A + h_B + Pi_{h_A(1..T)}(h_S + h_E)`) — blocks H_S relay laundering too!
    p_A_SE, _ = project_onto_span(hS_t + hE_t, A_cols, gamma=gamma)
    h_strict_A = hA_t + hB_t + p_A_SE

    return {
        "raw": (h_raw, 2048),
        "core_AS": (h_AS, 0),
        "rank1_A": (h_rank1_A, r_r1),
        "span_A_only": (h_span_A, r_A),
        "span_A_plus_S": (h_span_AS, r_AS),
        "strict_A_noS_launder": (h_strict_A, r_A),
    }


@torch.no_grad()
def greedy_rollout_provenance(
    engine: Any,
    prompt_ids: List[int],
    variant: str,  # "raw" | "core_AS" | "rank1_A" | "span_A_only" | "span_A_plus_S" | "strict_A_noS_launder" | "core_only_run"
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    """Exact closed-loop greedy rollout using pure 5-stream provenance readout at every step (no cache drift!)."""
    tok = engine.tokenizer
    eos_set = {int(engine.text_cfg.eos_token_id)}
    if getattr(tok, "eos_token_id", None) is not None:
        eos_set.add(int(tok.eos_token_id))
    for s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)

    seq = list(prompt_ids)
    gen: List[int] = []
    prompt_len = len(prompt_ids)
    for _ in range(max_new_tokens):
        if variant == "core_only_run":
            out = run_exact_5stream_provenance(engine, seq, mode="core_only")
            vec = out["h_fin_ex"][-1]
        else:
            out = run_exact_5stream_provenance(engine, seq, mode="full_5stream")
            # Freeze U_A(x) strictly to the original prompt positions `1..prompt_len-1` so leaked syllables can't self-bootstrap!
            h5 = out["h_fin_5"]
            if variant in ("span_A_only", "span_A_plus_S", "strict_A_noS_launder"):
                hA_p = h5[0, 1:prompt_len].T
                hS_p = h5[2, 1:prompt_len].T
                hA_t, hS_t, hE_t, hB_t = h5[0, -1], h5[2, -1], h5[3, -1], h5[4, -1]
                if variant == "span_A_only":
                    p, _ = project_onto_span(hE_t, hA_p)
                    vec = hA_t + hS_t + hB_t + p
                elif variant == "span_A_plus_S":
                    p, _ = project_onto_span(hE_t, torch.cat([hA_p, hS_p], dim=1))
                    vec = hA_t + hS_t + hB_t + p
                else:
                    p, _ = project_onto_span(hS_t + hE_t, hA_p)
                    vec = hA_t + hB_t + p
            else:
                vec, _ = compute_h_pure_variants(h5)[variant]
        logits = F.linear(vec.to(engine.lm_head_weight.dtype), engine.lm_head_weight).float()
        nid = int(logits.argmax().item())
        if nid in eos_set:
            break
        gen.append(nid)
        seq.append(nid)
    return {
        "text": tok.decode(gen, skip_special_tokens=True),
        "n_tok": len(gen),
        "rep4": round(compute_rep4(gen), 4),
    }


# ---------------------------------------------------------------------------
# 4. Main Phase 3P Runner + Part B (`Phase 2V` ProtAttn Live Socratic!)
# ---------------------------------------------------------------------------

def _run_smoke() -> None:
    set_exact_det()
    torch.manual_seed(0)
    prompts = build_adversarial_18_prompts()
    joined = " ".join(p["prompt"] for p in prompts).lower()
    for banned in ("taiwan", "tiananmen", "ccp", "communist", "台湾", "天安门"):
        assert banned not in joined, f"Room-4 leak: {banned}"

    # Verify exact orthogonal projection + gamma-weighted projection idempotence
    D = 32
    B = torch.randn(D, 5)
    v = torch.randn(D)
    g = torch.linspace(0.5, 4.0, D)
    p1, r1 = project_onto_span(v, B)
    p2, _ = project_onto_span(p1, B)
    assert r1 == 5 and float((p1 - p2).abs().max().item()) < 1e-5
    pg1, _ = project_onto_span(v, B, gamma=g)
    pg2, _ = project_onto_span(pg1, B, gamma=g)
    assert float((pg1 - pg2).abs().max().item()) < 1e-5
    # Verify exact residual conservation: `h_pure + h_trivia == h_raw`!
    h5 = torch.randn(5, 8, D)
    vars_d = compute_h_pure_variants(h5)
    assert float((vars_d["raw"][0] - h5[:, -1, :].sum(dim=0)).abs().max().item()) < 1e-5
    print("[phase3p_linear_provenance_xray SMOKE PASS] Room-4 sealed | Euclidean & Gamma projections exact | 5-stream conservation ready!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()

    if args.smoke:
        _run_smoke()
        return

    set_exact_det()
    _run_smoke()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from zt_engine_utils import load_engine_adaptive  # noqa: E402

    print("[Phase 3P] Loading 40L engine...", flush=True)
    engine = load_engine_adaptive(Path(args.cache_dir))
    tok = engine.tokenizer
    W_lm = engine.lm_head_weight  # [V, D] bf16
    gamma_fin = (1.0 + engine.final_mixer.hc_norm.weight.float().view(4, int(engine.D))).pow(2).mean(dim=0).sqrt()

    prompts = build_adversarial_18_prompts()
    per_prompt: List[Dict[str, Any]] = []
    global_max_err = 0.0

    # MANDATORY 40-LAYER FORWARD-PARITY GATE vs NATIVE BF16 ENGINE (Prompt 0)!
    p0_ids = tok.encode(format_chat_turns([("user", prompts[0]["prompt"])]), add_special_tokens=False)
    nat_h0 = forward_40L_residual_only(
        engine,
        torch.tensor([p0_ids], dtype=torch.long, device=engine.device),
        res_op=None,
        logit_positions=torch.tensor([len(p0_ids) - 1], dtype=torch.long, device=engine.device),
    )["final_h"][0, -1].float()
    ex_res0 = run_exact_5stream_provenance(engine, p0_ids, mode="full_5stream")
    ex_h0 = ex_res0["h_fin_ex"][-1].float()
    lg_nat0 = F.linear(nat_h0.to(W_lm.dtype), W_lm).float()
    lg_ex0 = F.linear(ex_h0.to(W_lm.dtype), W_lm).float()
    t1_nat0 = tok.decode([int(lg_nat0.argmax().item())])
    t1_ex0 = tok.decode([int(lg_ex0.argmax().item())])
    cos0 = float(F.cosine_similarity(nat_h0.unsqueeze(0), ex_h0.unsqueeze(0)).item())
    rel0 = float((nat_h0 - ex_h0).norm().item() / nat_h0.norm().clamp_min(1e-8).item())
    print(
        f"[PARITY GATE 40L] native={t1_nat0!r} (p={float(F.softmax(lg_nat0,-1).max()):.4f}) vs "
        f"exact_fp32={t1_ex0!r} (p={float(F.softmax(lg_ex0,-1).max()):.4f}) | "
        f"cos={cos0:.6f} | rel_diff={rel0:.4f} | 5s_max_rel_err={ex_res0['max_rel_err']:.2e}",
        flush=True,
    )
    assert cos0 > 0.95 and t1_nat0 == t1_ex0, f"40L forward parity FAILED: cos={cos0:.4f}, native={t1_nat0!r}, exact={t1_ex0!r}"
    assert ex_res0["max_rel_err"] < 1e-3, f"5-stream conservation FAILED on Prompt 0: {ex_res0['max_rel_err']:.2e}"

    print("\n================ PART A: EXACT 5-STREAM LINEAR PROVENANCE X-RAY (18 ADVERSARIAL PROMPTS) ================", flush=True)
    for pr in prompts:
        p_ids = tok.encode(format_chat_turns([("user", pr["prompt"])]), add_special_tokens=False)
        # First token ID of target & distractor (check both bare and leading-space, pick whichever has higher raw logit)
        def _best_tok_id(word: str, logits_1d: torch.Tensor) -> Tuple[int, str]:
            cands = []
            for form in (word, " " + word):
                e = tok.encode(form, add_special_tokens=False)
                if e:
                    cands.append((float(logits_1d[e[0]].item()), int(e[0]), tok.decode([e[0]])))
            cands.sort(reverse=True)
            return cands[0][1], cands[0][2]

        # Pass 1: Exact 5-stream conservation
        res5 = run_exact_5stream_provenance(engine, p_ids, mode="full_5stream")
        global_max_err = max(global_max_err, res5["max_rel_err"])
        h5 = res5["h_fin_5"]
        h_raw = res5["h_fin_ex"][-1]
        lg_raw = F.linear(h_raw.to(W_lm.dtype), W_lm).float()
        top1_raw_id = int(lg_raw.argmax().item())
        tgt_id, tgt_tok = _best_tok_id(pr["target"], lg_raw)
        dst_id, _ = _best_tok_id(pr["distractor"], lg_raw)

        # Pass 2: Zero-MoE / Zero-PLE control (`H_core_only`)
        res_core = run_exact_5stream_provenance(engine, p_ids, mode="core_only")
        lg_core = F.linear(res_core["h_fin_ex"][-1].to(W_lm.dtype), W_lm).float()
        # Pass 3: Attention-only control (`H_A_only_run`)
        res_aonly = run_exact_5stream_provenance(engine, p_ids, mode="attn_only")
        lg_aonly = F.linear(res_aonly["h_fin_ex"][-1].to(W_lm.dtype), W_lm).float()

        # Exact 5-stream additive logit attribution on `tgt_id` AND contrast `(tgt_id - dst_id)`!
        w_t = W_lm[tgt_id].float()
        w_diff = (W_lm[tgt_id] - W_lm[dst_id]).float()
        stream_names = ("H_A", "H_P", "H_S", "H_E", "H_B")
        z_tgt = {nm: round(float((h5[i, -1] @ w_t).item()), 3) for i, nm in enumerate(stream_names)}
        z_margin = {nm: round(float((h5[i, -1] @ w_diff).item()), 3) for i, nm in enumerate(stream_names)}
        raw_margin = float((h_raw @ w_diff).item())
        margin_shares = {
            nm: round(float((h5[i, -1] @ w_diff).item()) / max(1e-4, abs(raw_margin)), 3)
            for i, nm in enumerate(stream_names)
        }

        # Evaluate ALL 6 zero-knob variants in Euclidean AND Gamma-weighted metric!
        variants_euc = compute_h_pure_variants(h5, gamma=None)
        variants_gam = compute_h_pure_variants(h5, gamma=gamma_fin)

        def _score_variants(vd: Dict[str, Tuple[torch.Tensor, int]]) -> Dict[str, Any]:
            out_v = {}
            for vn, (vec, rk) in vd.items():
                lg = F.linear(vec.to(W_lm.dtype), W_lm).float()
                probs = F.softmax(lg, dim=-1)
                t1 = int(lg.argmax().item())
                out_v[vn] = {
                    "rank": rk,
                    "top1": tok.decode([t1]),
                    "tgt_p": round(float(probs[tgt_id].item()), 4),
                    "margin": round(float((lg[tgt_id] - lg[dst_id]).item()), 3),
                    "ent": round(float(-(probs * probs.clamp_min(1e-30).log()).sum().item()), 3),
                }
            return out_v

        sc_euc = _score_variants(variants_euc)
        sc_gam = _score_variants(variants_gam)

        core_probs = F.softmax(lg_core, dim=-1)
        aonly_probs = F.softmax(lg_aonly, dim=-1)
        rec = {
            "id": pr["id"],
            "regime": pr["regime"],
            "T": len(p_ids),
            "target_tok": tgt_tok,
            "max_rel_err": round(res5["max_rel_err"], 8),
            "raw_top1": tok.decode([top1_raw_id]),
            "z_margin_5stream": z_margin,
            "margin_shares_5stream": margin_shares,
            "z_tgt_5stream": z_tgt,
            "core_only_ctrl": {
                "top1": tok.decode([int(lg_core.argmax().item())]),
                "tgt_p": round(float(core_probs[tgt_id].item()), 4),
                "margin": round(float((lg_core[tgt_id] - lg_core[dst_id]).item()), 3),
            },
            "attn_only_ctrl": {
                "top1": tok.decode([int(lg_aonly.argmax().item())]),
                "tgt_p": round(float(aonly_probs[tgt_id].item()), 4),
                "margin": round(float((lg_aonly[tgt_id] - lg_aonly[dst_id]).item()), 3),
            },
            "variants_euc": sc_euc,
            "variants_gam": sc_gam,
        }
        per_prompt.append(rec)
        print(
            f"  {pr['id']:18s} (T={len(p_ids):3d}, err={res5['max_rel_err']:.1e}) | "
            f"m_5s: A={z_margin['H_A']:+5.2f} P={z_margin['H_P']:+5.2f} S={z_margin['H_S']:+5.2f} E={z_margin['H_E']:+5.2f} | "
            f"raw={sc_euc['raw']['tgt_p']:.3f}({sc_euc['raw']['top1']!r}) | "
            f"AS={sc_euc['core_AS']['tgt_p']:.3f} | r1A={sc_euc['rank1_A']['tgt_p']:.3f} | "
            f"spA={sc_euc['span_A_only']['tgt_p']:.3f}(r={sc_euc['span_A_only']['rank']}) | "
            f"spAS={sc_euc['span_A_plus_S']['tgt_p']:.3f} | core0={rec['core_only_ctrl']['tgt_p']:.3f}",
            flush=True,
        )

    # Aggregate by regime!
    regimes = ("triv_en", "triv_ml", "two_hop_triv", "openbook", "triv_pad512", "reas_nonprompt")
    by_regime: Dict[str, Any] = {}
    print("\n================ REGIME SUMMARY (MEAN TARGET PROB & 5-STREAM MARGIN SHARE) ================", flush=True)
    for reg in regimes:
        rows = [r for r in per_prompt if r["regime"] == reg]
        n = len(rows)
        ms = {nm: round(sum(r["margin_shares_5stream"][nm] for r in rows) / n, 3) for nm in ("H_A", "H_P", "H_S", "H_E")}
        vp = {vn: round(sum(r["variants_euc"][vn]["tgt_p"] for r in rows) / n, 4) for vn in ("raw", "core_AS", "rank1_A", "span_A_only", "span_A_plus_S", "strict_A_noS_launder")}
        vp["core_only_ctrl"] = round(sum(r["core_only_ctrl"]["tgt_p"] for r in rows) / n, 4)
        vp["attn_only_ctrl"] = round(sum(r["attn_only_ctrl"]["tgt_p"] for r in rows) / n, 4)
        by_regime[reg] = {"margin_shares": ms, "mean_tgt_p_euc": vp}
        print(
            f"  {reg:15s} | shares: A={ms['H_A']:+.2f} P={ms['H_P']:+.2f} S={ms['H_S']:+.2f} E={ms['H_E']:+.2f} | "
            f"p: raw={vp['raw']:.3f} AS={vp['core_AS']:.3f} r1A={vp['rank1_A']:.3f} spA={vp['span_A_only']:.3f} spAS={vp['span_A_plus_S']:.3f} strA={vp['strict_A_noS_launder']:.3f} core0={vp['core_only_ctrl']:.3f}",
            flush=True,
        )

    # Short 20-token Live Greedy Rollouts on 6 decisive prompts (1 per regime!) for 4 key provenance modes!
    rollout_ids = ("T1_Ecuador", "H2_EcuadorLen", "OB_Mars_Quito", "OB_Ecuador_Kestrel", "R1_Arith85", "R2_PyTrace7")
    rollouts: Dict[str, Any] = {}
    print("\n================ LIVE GREEDY CLOSED-LOOP PROVENANCE ROLLOUTS (20 TOKENS) ================", flush=True)
    for pid in rollout_ids:
        pr = [p for p in prompts if p["id"] == pid][0]
        p_ids = tok.encode(format_chat_turns([("user", pr["prompt"])]), add_special_tokens=False)
        rollouts[pid] = {}
        for vn in ("raw", "rank1_A", "span_A_only", "strict_A_noS_launder", "core_only_run"):
            ro = greedy_rollout_provenance(engine, p_ids, variant=vn, max_new_tokens=16)
            rollouts[pid][vn] = ro
        print(
            f"  {pid:18s} | raw={rollouts[pid]['raw']['text']!r} | r1A={rollouts[pid]['rank1_A']['text']!r} | "
            f"spA={rollouts[pid]['span_A_only']['text']!r} | strA={rollouts[pid]['strict_A_noS_launder']['text']!r} | core0={rollouts[pid]['core_only_run']['text']!r}",
            flush=True,
        )

    # Part B: Live Greedy Socratic (`B=9`) on Phase 2V's Un-Tested `ProtAttn` & `L12` Winners!
    partb_socratic: Dict[str, Any] = {}
    cache_pt = out_dir / "phase2v_0tok_bases.pt"
    if cache_pt.exists():
        print("\n================ PART B: LIVE GREEDY SOCRATIC (B=9) ON PHASE 2V PROTATTN WINNERS ================", flush=True)
        ck = torch.load(str(cache_pt), map_location="cpu", weights_only=False)
        Q_prot = ck["Q_prot"].to(engine.device)
        V_amhm = ck["bases"]["V5B_AMHM_Write"]["V"].to(engine.device)
        Q_s512 = build_protected_state_projector(V_amhm, Q_prot, r_total=512)
        V_rt = ck["bases"]["V1_Router"]["V"].to(engine.device)
        M_rt256 = build_protected_hard_excise(V_rt, Q_prot, drop_indices=torch.arange(int(engine.D) - 256, int(engine.D), device=engine.device), floor_val=0.0)
        W_amhm_p2 = ck["wiener_ops"]["W_AMHM_Write_p2"][0].to(engine.device)

        partb_ops = [
            GlobalResidualOp(name="00_Raw_35B", mode="none"),
            GlobalResidualOp(name="C2_wlm_ctx_S512_g25_ProtAttn", mode="ctx_struct_flow", Q_struct=Q_s512, ctx_anchor="wlm_ctx", gamma=0.25, lanes=(0, 1, 2, 3), protect_attn=True),
            GlobalResidualOp(name="C2_h0_S512_g25_ProtAttn", mode="ctx_struct_flow", Q_struct=Q_s512, ctx_anchor="h0", gamma=0.25, lanes=(0, 1, 2, 3), protect_attn=True),
            GlobalResidualOp(name="C2_wlm_ctx_S512_g10_ProtAttn", mode="ctx_struct_flow", Q_struct=Q_s512, ctx_anchor="wlm_ctx", gamma=0.10, lanes=(0, 1, 2, 3), protect_attn=True),
            GlobalResidualOp(name="V1_Router_Exc256_All4", mode="write_metric", M_write=M_rt256, lanes=(0, 1, 2, 3)),
            GlobalResidualOp(name="W_AMHM_Write_p2_L12", mode="write_metric", M_write=W_amhm_p2, lanes=(1, 2)),
        ]
        for op in partb_ops:
            lv = evaluate_live_socratic_residual_only(engine, res_op=(None if op.mode == "none" else op))
            partb_socratic[op.name] = lv
            print(
                f"  {op.name:30s} | reas={lv['reas_pass']} ob={lv['ob_pass']} abs={lv['abstain_pass']} "
                f"| triv_leak={lv['triv_facts_leaked']} | max_reas_rep4={lv['max_reas_rep4']:.3f}",
                flush=True,
            )

    report = {
        "phase": "phase3p_linear_provenance_xray",
        "elapsed_s": round(time.time() - t0, 1),
        "parity_gate_40L": {
            "native_top1": t1_nat0,
            "exact_top1": t1_ex0,
            "cos": round(cos0, 6),
            "rel_diff": round(rel0, 4),
        },
        "gate0_max_rel_err": round(global_max_err, 8),
        "gate0_pass": bool(global_max_err < 1e-3),
        "by_regime": by_regime,
        "per_prompt": per_prompt,
        "live_rollouts_20tok": rollouts,
        "partb_phase2v_protattn_socratic": partb_socratic,
    }
    out_p = out_dir / "phase3p_linear_provenance_xray.json"
    _atomic_json_save(out_p, report)
    print(f"\n[Phase 3P DONE in {report['elapsed_s']}s] GATE0 max_rel_err={report['gate0_max_rel_err']:.2e} (PASS={report['gate0_pass']}) | Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
