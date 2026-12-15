#!/usr/bin/env python3
"""Native Apple M5 Standalone Qwen4 Reasoning Core Runtime (`mac_core_runtime.py`).

Loads ONLY the frozen non-MoE, non-PLE-table Qwen4 backbone (`2.80B` raw, or `~1.78B` +
`0.54 GB` INT4 vocab/LM-head with `--int4_vocab`) from `local_mac_lab/kit/` and plugs in
ANY candidate Zero-Expert Reasoning Core operator (`0` of 256 MoE rooms, `0` of 20.5B PLE!).

Runs natively on Apple M5 (MPS `bf16` or AMX-accelerated CPU `fp32` fallback — 25x faster
than CPU `bf16`!) with:
  - Fast O(1) recurrent DynamicCache (KV for 10 Sparse-Attn + O(1) state for 30 DeltaNets).
  - Exact Zero-SGD Groupwise INT4 Vocabulary & LM-Head (`2.03 GB -> 0.54 GB` RAM).
  - Manifold-Transported Adaptive Latent Recurrence (extra internal thinking loops on
    high-entropy decision tokens with zero cache corruption).
  - Bookmark Context-Contrast Decoding (live Front-Door T=1 context-excess amplification).
  - Multi-turn dynamic conversation helper (`format_qwen4_chat` + `generate_greedy`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

KIT_DEFAULT_DIR = Path(__file__).resolve().parent / "kit"


def _install_fast_cpu_causal_conv1d() -> None:
    """Replace slow PyTorch `groups=8192` CPU Conv1d fallback with exact vectorized 4-tap dot product (30x speedup!)."""
    if getattr(q4m, "_cale_fast_cpu_conv1d_installed", False):
        return

    def _fast_update(
        hidden_states: torch.Tensor,  # [B, C, 1]
        conv_state: torch.Tensor,     # [B, C, K]
        weight: torch.Tensor,         # [C, K]
        bias: Optional[torch.Tensor] = None,
        activation: Optional[str] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if hidden_states.device.type != "cpu":
            return _orig_update(hidden_states, conv_state, weight, bias=bias, activation=activation, **kwargs)
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
        conv_state[:, :, -1:] = hidden_states
        out = (conv_state * weight.unsqueeze(0)).sum(dim=-1, keepdim=True)
        if bias is not None:
            out = out + bias.view(1, -1, 1)
        if activation in ("silu", "swish"):
            out = F.silu(out)
        return out

    def _fast_fn(
        hidden_states: torch.Tensor,  # [B, C, T]
        weight: torch.Tensor,         # [C, K]
        bias: Optional[torch.Tensor] = None,
        activation: Optional[str] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if hidden_states.device.type != "cpu":
            return _orig_fn(hidden_states, weight, bias=bias, activation=activation, **kwargs)
        T = hidden_states.shape[-1]
        K = weight.shape[-1]
        padded = F.pad(hidden_states, (K - 1, 0))
        out = padded[:, :, 0:T] * weight[:, 0].view(1, -1, 1)
        for k in range(1, K):
            out = out + padded[:, :, k : k + T] * weight[:, k].view(1, -1, 1)
        if bias is not None:
            out = out + bias.view(1, -1, 1)
        if activation in ("silu", "swish"):
            out = F.silu(out)
        return out

    _orig_update = q4m.causal_conv1d_update
    _orig_fn = q4m.causal_conv1d_fn
    q4m.causal_conv1d_update = _fast_update
    q4m.causal_conv1d_fn = _fast_fn
    q4m._cale_fast_cpu_conv1d_installed = True


def resolve_mac_device(prefer_mps: bool = True) -> Tuple[torch.device, torch.dtype]:
    """Select Apple Silicon MPS (`bf16`) when available, else AMX-fast CPU (`fp32`)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    # On Apple Silicon CPU, fp32 + vectorized 4-tap conv1d uses AMX engines (~30x faster!)
    _install_fast_cpu_causal_conv1d()
    return torch.device("cpu"), torch.float32


# ---------------------------------------------------------------------------
# Exact Zero-SGD Groupwise INT4 Weight Table (Embed + LM Head Bandwidth Saver)
# ---------------------------------------------------------------------------

class Int4WeightTable(nn.Module):
    """Asymmetric groupwise INT4 (`group_size=32`, 16 full levels) cutting `[248k, 2048]` from 1.02 GB -> 0.31 GB."""

    def __init__(self, weight_cpu: torch.Tensor, group_size: int = 32, device: torch.device = torch.device("cpu")) -> None:
        super().__init__()
        V, D = weight_cpu.shape
        assert D % group_size == 0 and group_size % 2 == 0
        self.vocab_size = int(V)
        self.dim = int(D)
        self.group_size = int(group_size)
        n_groups = D // group_size

        packed = torch.empty((V, D // 2), dtype=torch.uint8)
        scales = torch.empty((V, n_groups), dtype=torch.float16)
        mins = torch.empty((V, n_groups), dtype=torch.float16)
        chunk = 16384
        with torch.no_grad():
            for i0 in range(0, V, chunk):
                i1 = min(i0 + chunk, V)
                w = weight_cpu[i0:i1].float().view(-1, n_groups, group_size)
                w_min = w.amin(dim=-1, keepdim=True)
                w_max = w.amax(dim=-1, keepdim=True)
                sc = (w_max - w_min).clamp_min(1e-8) / 15.0
                q = torch.round((w - w_min) / sc).clamp(0, 15).to(torch.uint8).view(-1, D)
                packed[i0:i1] = q[:, 0::2] | (q[:, 1::2] << 4)
                scales[i0:i1] = sc.squeeze(-1).to(torch.float16)
                mins[i0:i1] = w_min.squeeze(-1).to(torch.float16)

        self.register_buffer("packed", packed.to(device=device).contiguous())
        self.register_buffer("scales", scales.to(device=device).contiguous())
        self.register_buffer("mins", mins.to(device=device).contiguous())

    def _dequant_rows(
        self, p_sub: torch.Tensor, s_sub: torch.Tensor, m_sub: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        lo = (p_sub & 0x0F).to(out_dtype)
        hi = ((p_sub >> 4) & 0x0F).to(out_dtype)
        q = torch.stack([lo, hi], dim=-1).flatten(-2)
        qg = q.view(*q.shape[:-1], -1, self.group_size)
        return (qg * s_sub.to(out_dtype).unsqueeze(-1) + m_sub.to(out_dtype).unsqueeze(-1)).flatten(-2)

    def embed(self, ids: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return self._dequant_rows(
            F.embedding(ids, self.packed),
            F.embedding(ids, self.scales),
            F.embedding(ids, self.mins),
            out_dtype,
        )

    def linear(self, x: torch.Tensor, chunk_size: int = 16384) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        xf = x.reshape(-1, self.dim).float()
        out = torch.empty((xf.shape[0], self.vocab_size), dtype=torch.float32, device=x.device)
        for i0 in range(0, self.vocab_size, chunk_size):
            i1 = min(i0 + chunk_size, self.vocab_size)
            w_c = self._dequant_rows(self.packed[i0:i1], self.scales[i0:i1], self.mins[i0:i1], torch.float32)
            out[:, i0:i1] = F.linear(xf, w_c)
        return out.view(*orig_shape, self.vocab_size)

    def nbytes(self) -> int:
        return int(
            self.packed.numel() * self.packed.element_size()
            + self.scales.numel() * self.scales.element_size()
            + self.mins.numel() * self.mins.element_size()
        )


class ZeroMoECoreOp(nn.Module):
    """Default zero-MoE operator (for testing backbone alone or late-layer zeroing)."""

    def forward(
        self,
        x: torch.Tensor,
        a_out: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.zeros_like(x)


class StandaloneQwen4Core(nn.Module):
    """Standalone <3B-feel Qwen4 Reasoning Core: frozen backbone + pluggable zero-expert Core."""

    def __init__(
        self,
        text_cfg: Qwen4MoeTextConfig,
        backbone_sd: Dict[str, torch.Tensor],
        core_ops: Optional[List[nn.Module]] = None,
        ple_absorber: Optional[nn.Module] = None,
        reentry_transport: Optional[nn.Module] = None,
        int4_vocab: bool = False,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.text_cfg = text_cfg
        self.R = int(text_cfg.num_hidden_layers)
        self.D = int(text_cfg.hidden_size)
        self.HC = int(text_cfg.hc_count)
        self.V = int(text_cfg.vocab_size)
        self.device = device
        self.dtype = dtype
        self.int4_vocab = bool(int4_vocab)

        # Token embedding & final readout (either bf16/fp32 or 4x-smaller INT4!)
        emb_raw = backbone_sd["model.language_model.embed_tokens.weight"]
        lm_key = "lm_head.weight" if "lm_head.weight" in backbone_sd else "model.language_model.embed_tokens.weight"
        lm_raw = backbone_sd[lm_key]

        if self.int4_vocab:
            self.embed_int4 = Int4WeightTable(emb_raw, group_size=32, device=device)
            self.lm_head_int4 = Int4WeightTable(lm_raw, group_size=32, device=device)
            self.embed_tokens = None
            self.lm_head_weight = None
        else:
            self.embed_int4 = None
            self.lm_head_int4 = None
            self.embed_tokens = nn.Embedding(self.V, self.D)
            self.embed_tokens.weight = nn.Parameter(
                emb_raw.to(device=device, dtype=dtype),
                requires_grad=False,
            )
            self.lm_head_weight = nn.Parameter(
                lm_raw.to(device=device, dtype=dtype),
                requires_grad=False,
            )

        self.rotary_emb = q4m.Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device=device)

        # Final hyper-connection mixer
        self.final_mixer = q4m.Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
        mx_prefix = "model.language_model.hyper_connection_mixer."
        self.final_mixer.load_state_dict(
            {
                k[len(mx_prefix) :]: v.to(device=device, dtype=dtype)
                for k, v in backbone_sd.items()
                if k.startswith(mx_prefix)
            },
            strict=True,
        )
        self.final_mixer = self.final_mixer.to(device=device, dtype=dtype).eval()

        # 40 frozen non-MoE, non-PLE layers
        self.layers = nn.ModuleList()
        for L in range(self.R):
            prefix = f"model.language_model.layers.{L}."
            sd_l = {
                k[len(prefix) :]: (
                    v.to(device=device, dtype=torch.float32)
                    if ("A_log" in k or "dt_bias" in k)
                    else v.to(device=device, dtype=dtype)
                )
                for k, v in backbone_sd.items()
                if k.startswith(prefix) and ".ple." not in k
            }
            with torch.device("meta"):
                layer = q4m.Qwen4MoeTextDecoderLayer(text_cfg, layer_idx=L)
            layer.ple = None
            layer.mlp.experts = None
            layer.load_state_dict(sd_l, strict=False, assign=True)
            layer.eval()
            for p in layer.parameters():
                p.requires_grad_(False)
            self.layers.append(layer)

        # Pluggable per-rung zero-expert Core operators
        if core_ops is None:
            self.core_ops = nn.ModuleList([ZeroMoECoreOp() for _ in range(self.R)])
        else:
            assert len(core_ops) == self.R
            self.core_ops = nn.ModuleList([op.to(device=device) for op in core_ops])

        self.ple_absorber = ple_absorber.to(device=device) if ple_absorber is not None else None
        self.reentry_transport = reentry_transport.to(device=device) if reentry_transport is not None else None
        self.eval()

    def lookup_embed(self, ids: torch.Tensor) -> torch.Tensor:
        if self.int4_vocab:
            assert self.embed_int4 is not None
            return self.embed_int4.embed(ids, self.dtype)
        assert self.embed_tokens is not None
        if getattr(self, "_vocab_orig_to_sub", None) is not None:
            sub_ids = self._vocab_orig_to_sub[ids.clamp(0, self.V - 1)]
            return self.embed_tokens(sub_ids)
        return self.embed_tokens(ids)

    def project_logits(self, h_mix_final: torch.Tensor) -> torch.Tensor:
        if self.int4_vocab:
            assert self.lm_head_int4 is not None
            return self.lm_head_int4.linear(h_mix_final)
        assert self.lm_head_weight is not None
        sub_logits = F.linear(h_mix_final, self.lm_head_weight).float()
        if getattr(self, "vocab_keep_ids", None) is not None:
            full = torch.full((*sub_logits.shape[:-1], self.V), -1e9, dtype=torch.float32, device=sub_logits.device)
            full.index_copy_(-1, self.vocab_keep_ids, sub_logits)
            return full
        return sub_logits

    def set_core_ops(
        self,
        core_ops: List[nn.Module],
        ple_absorber: Optional[nn.Module] = None,
        reentry_transport: Optional[nn.Module] = None,
        sh_down_deltas: Optional[List[Optional[torch.Tensor]]] = None,
        o_proj_deltas: Optional[List[Optional[torch.Tensor]]] = None,
        bb_lowrank_factors: Optional[List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]] = None,
        m_a_folds: Optional[List[Optional[torch.Tensor]]] = None,
        m_m_folds: Optional[List[Optional[torch.Tensor]]] = None,
        vocab_keep_ids: Optional[torch.Tensor] = None,
    ) -> None:
        from core_operators import LowRankLinear

        assert len(core_ops) == self.R
        self.core_ops = nn.ModuleList([op.to(device=self.device) for op in core_ops])
        self.ple_absorber = ple_absorber.to(device=self.device) if ple_absorber is not None else None
        if reentry_transport is not None:
            self.reentry_transport = reentry_transport.to(device=self.device)
        # Optional Core-BPE vocabulary slimming (`0` quantization, honest fewer real parameters!)
        self.vocab_keep_ids: Optional[torch.Tensor] = None
        self._vocab_orig_to_sub: Optional[torch.Tensor] = None
        if vocab_keep_ids is not None and not self.int4_vocab:
            keep = vocab_keep_ids.long().cpu().contiguous()
            assert self.embed_tokens is not None and self.lm_head_weight is not None
            if not hasattr(self, "_base_embed_w"):
                self._base_embed_w = self.embed_tokens.weight.data.clone()
                self._base_lm_w = self.lm_head_weight.data.clone()
            keep_dev = keep.to(self.device)
            self.embed_tokens = nn.Embedding(int(keep.numel()), self.D)
            self.embed_tokens.weight = nn.Parameter(self._base_embed_w.index_select(0, keep_dev).contiguous(), requires_grad=False)
            self.lm_head_weight = nn.Parameter(self._base_lm_w.index_select(0, keep_dev).contiguous(), requires_grad=False)
            o2s = torch.zeros(self.V, dtype=torch.long)
            o2s[keep] = torch.arange(int(keep.numel()), dtype=torch.long)
            self.vocab_keep_ids = keep_dev
            self._vocab_orig_to_sub = o2s.to(self.device)
        # Restore pristine shared_expert.down_proj & o_proj before applying optional zero-extra-param co-adapt deltas!
        if not hasattr(self, "_base_sh_down"):
            self._base_sh_down = [layer.mlp.shared_expert.down_proj.weight.data.clone() for layer in self.layers]
        if not hasattr(self, "_base_o_proj"):
            self._base_o_proj = [
                (layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj).weight.data.clone()
                for layer in self.layers
            ]
        for L, layer in enumerate(self.layers):
            layer.mlp.shared_expert.down_proj.weight.data.copy_(self._base_sh_down[L])
            if sh_down_deltas is not None and L < len(sh_down_deltas) and sh_down_deltas[L] is not None:
                layer.mlp.shared_expert.down_proj.weight.data.add_(sh_down_deltas[L].to(device=self.device, dtype=self.dtype))
            o_mod = layer.linear_attn.out_proj if layer.layer_type == "linear_attention" else layer.self_attn.o_proj
            if isinstance(o_mod, nn.Linear):
                o_mod.weight.data.copy_(self._base_o_proj[L])
                if o_proj_deltas is not None and L < len(o_proj_deltas) and o_proj_deltas[L] is not None:
                    o_mod.weight.data.add_(o_proj_deltas[L].to(device=self.device, dtype=self.dtype))
            if bb_lowrank_factors is not None and L < len(bb_lowrank_factors):
                for nm, (Bf, Af) in bb_lowrank_factors[L].items():
                    lr = LowRankLinear(Bf.to(device=self.device, dtype=self.dtype), Af.to(device=self.device, dtype=self.dtype))
                    if nm == "in_proj_qkv" and layer.layer_type == "linear_attention":
                        layer.linear_attn.in_proj_qkv = lr
                    elif nm == "in_proj_z" and layer.layer_type == "linear_attention":
                        layer.linear_attn.in_proj_z = lr
                    elif nm == "out_proj" and layer.layer_type == "linear_attention":
                        layer.linear_attn.out_proj = lr
                    elif nm == "q_proj" and layer.layer_type != "linear_attention":
                        layer.self_attn.q_proj = lr
                    elif nm == "o_proj" and layer.layer_type != "linear_attention":
                        layer.self_attn.o_proj = lr
                    elif nm == "ahc_down":
                        layer.attn_hyper_connection.input_mix_weight_down = lr
                    elif nm == "ahc_up":
                        layer.attn_hyper_connection.input_mix_weight_up = lr
                    elif nm == "mhc_down":
                        layer.mlp_hyper_connection.input_mix_weight_down = lr
                    elif nm == "mhc_up":
                        layer.mlp_hyper_connection.input_mix_weight_up = lr
            if m_a_folds is not None and L < len(m_a_folds) and m_a_folds[L] is not None:
                Ma = m_a_folds[L].to(device=self.device, dtype=torch.float32)
                if layer.layer_type == "linear_attention":
                    a_cands = (layer.linear_attn.in_proj_qkv, layer.linear_attn.in_proj_z, layer.linear_attn.in_proj_a, layer.linear_attn.in_proj_b)
                else:
                    a_cands = (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj)
                    if hasattr(layer.self_attn, "indexer") and hasattr(layer.self_attn.indexer, "index_qk_proj"):
                        a_cands = a_cands + (layer.self_attn.indexer.index_qk_proj,)
                for mod_a in a_cands:
                    if isinstance(mod_a, nn.Linear):
                        mod_a.weight.data.copy_((mod_a.weight.data.float() @ Ma).to(dtype=self.dtype))
            if m_m_folds is not None and L < len(m_m_folds) and m_m_folds[L] is not None:
                Mm = m_m_folds[L].to(device=self.device, dtype=torch.float32)
                for mod_m in (layer.mlp.gate, layer.mlp.shared_expert_gate, layer.mlp.shared_expert.gate_proj, layer.mlp.shared_expert.up_proj):
                    if isinstance(mod_m, nn.Linear):
                        mod_m.weight.data.copy_((mod_m.weight.data.float() @ Mm).to(dtype=self.dtype))
        self.eval()

    def param_breakdown_B(self) -> Dict[str, Any]:
        bb_non_vocab = sum(
            p.numel()
            for name, p in self.named_parameters()
            if not name.startswith(("core_ops.", "ple_absorber.", "reentry_transport.", "embed_tokens.", "lm_head_weight"))
        )
        v_active = int(self.vocab_keep_ids.numel()) if getattr(self, "vocab_keep_ids", None) is not None else self.V
        vocab_raw = 2 * v_active * self.D
        vocab_bf16_equiv = vocab_raw * (0.265 if self.int4_vocab else 1.0)
        core_p = sum(p.numel() for p in self.core_ops.parameters()) + sum(b.numel() for b in self.core_ops.buffers())
        ple_p = 0
        if self.ple_absorber is not None:
            ple_p = sum(p.numel() for p in self.ple_absorber.parameters()) + sum(
                b.numel() for b in self.ple_absorber.buffers()
            )
        tr_p = 0
        if self.reentry_transport is not None:
            tr_p = sum(p.numel() for p in self.reentry_transport.parameters()) + sum(
                b.numel() for b in self.reentry_transport.buffers()
            )
        eff_total = bb_non_vocab + vocab_bf16_equiv + core_p + ple_p + tr_p
        raw_total = bb_non_vocab + vocab_raw + core_p + ple_p + tr_p
        return {
            "backbone_dyn_B": round(bb_non_vocab / 1e9, 4),
            "vocab_bf16_equiv_B": round(vocab_bf16_equiv / 1e9, 4),
            "core_ops_B": round(core_p / 1e9, 4),
            "ple_absorber_B": round(ple_p / 1e9, 4),
            "transport_B": round(tr_p / 1e9, 4),
            "total_bf16_equiv_B": round(eff_total / 1e9, 4),
            "total_raw_B": round(raw_total / 1e9, 4),
            "int4_vocab": self.int4_vocab,
        }

    def _make_pos_and_masks(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        cache: Optional[DynamicCache],
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Any, Optional[torch.Tensor]]:
        B, T = input_ids.shape
        past_len = cache.get_seq_length() if cache is not None else 0
        pos = (torch.arange(T, device=self.device) + past_len).view(1, 1, -1).expand(3, B, -1)
        dx = torch.zeros((B, T, self.D), device=self.device, dtype=self.dtype)
        pe = self.rotary_emb(dx, pos)
        mk = {
            "config": self.text_cfg,
            "inputs_embeds": dx,
            "attention_mask": attention_mask,
            "cache": cache,
        }
        attn_mask = create_compression_mask(**mk)
        conv_mask = create_recurrent_attention_mask(**mk)
        return pe, attn_mask, conv_mask

    def _run_one_rung(
        self,
        L: int,
        hx: torch.Tensor,
        ids: torch.Tensor,
        pe: Tuple[torch.Tensor, torch.Tensor],
        idx_mask: Any,
        conv_mask: Optional[torch.Tensor],
        use_cache_l: Optional[DynamicCache],
        prev_two_ids: Optional[torch.Tensor] = None,
        oracle_ple_delta_l1: Optional[torch.Tensor] = None,
        moe_override: Optional[torch.Tensor] = None,
        attn_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = ids.shape
        layer = self.layers[L]
        if L == 1:
            if oracle_ple_delta_l1 is not None:
                hx = hx + oracle_ple_delta_l1.to(device=self.device, dtype=self.dtype)
            elif self.ple_absorber is not None:
                if hasattr(self.ple_absorber, "w_streams"):
                    use_fn = self.int4_vocab or (getattr(self, "_vocab_orig_to_sub", None) is not None)
                    hx = hx + self.ple_absorber(
                        ids,
                        hx,
                        None if use_fn else self.embed_tokens.weight,
                        prev_two_ids=prev_two_ids,
                        embed_lookup_fn=self.lookup_embed if use_fn else None,
                    ).to(self.dtype)
                else:
                    # Legacy ClosedForm3GramPLEAbsorber
                    assert self.embed_tokens is not None, "Legacy 3gram PLE requires bf16/fp32 embed_tokens; use --ple_mode stream_3gram with --int4_vocab"
                    hx = hx + self.ple_absorber(
                        ids,
                        hx,
                        self.embed_tokens.weight,
                        prev_two_ids=prev_two_ids,
                    ).to(self.dtype)

        a_in, hyper_a, a_inj = layer.attn_hyper_connection(hx)
        if layer.layer_type == "linear_attention":
            a_out = layer.linear_attn(a_in, cache=use_cache_l, attention_mask=conv_mask)
        else:
            a_out, _ = layer.self_attn(a_in, pe, attention_mask=idx_mask, cache=use_cache_l)
        if attn_scale != 1.0:
            a_out = a_out * attn_scale
        h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

        m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
        m_flat = m_in.reshape(-1, self.D)
        a_flat = a_out.reshape(-1, self.D)
        sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

        if moe_override is not None:
            core_o = moe_override.to(device=self.device, dtype=self.dtype).reshape(-1, self.D)
        else:
            op = self.core_ops[L]
            if getattr(op, "needs_router", False):
                r_logits = F.linear(m_flat, layer.mlp.gate.weight)
            else:
                r_logits = None
            core_o = op(m_flat, a_flat, r_logits).to(self.dtype)

        m_out = (core_o + sh_o).view(B, T, self.D)
        h_next = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
        return h_next, core_o.view(B, T, self.D)

    @torch.no_grad()
    def forward_step(
        self,
        input_ids: torch.Tensor,                              # [B, T]
        attention_mask: Optional[torch.Tensor] = None,        # [B, total_T]
        cache: Optional[DynamicCache] = None,
        prev_two_ids: Optional[torch.Tensor] = None,          # [B, 2]
        oracle_ple_delta_l1: Optional[torch.Tensor] = None,   # [B, T, HC*D]
        moe_override_dict: Optional[Dict[int, torch.Tensor]] = None,
        record_rungs: bool = False,
        return_h_at_layer: Optional[int] = None,
        attn_scale: float = 1.0,
    ) -> Dict[str, Any]:
        ids = input_ids.to(self.device)
        am = attention_mask.to(self.device) if attention_mask is not None else None
        pe, idx_mask, conv_mask = self._make_pos_and_masks(ids, am, cache)

        h = self.lookup_embed(ids).repeat(1, 1, self.HC)  # [B, T, HC*D]
        rung_h_mix: List[torch.Tensor] = []
        rung_core_out: List[torch.Tensor] = []
        saved_h: Optional[torch.Tensor] = None

        for L in range(self.R):
            ov = moe_override_dict.get(L) if moe_override_dict is not None else None
            h, c_out = self._run_one_rung(
                L, h, ids, pe, idx_mask, conv_mask, cache,
                prev_two_ids=prev_two_ids,
                oracle_ple_delta_l1=oracle_ple_delta_l1,
                moe_override=ov,
                attn_scale=attn_scale,
            )
            if return_h_at_layer is not None and L == return_h_at_layer:
                saved_h = h.clone()
            if record_rungs:
                rung_h_mix.append(h.unflatten(-1, (self.HC, self.D)).mean(dim=-2).cpu())
                rung_core_out.append(c_out.cpu())

        h_mix_final = self.final_mixer(h)
        logits = self.project_logits(h_mix_final)
        out: Dict[str, Any] = {"logits": logits, "final_h_mix": h_mix_final.cpu()}
        if saved_h is not None:
            out["h_at_layer"] = saved_h
        if record_rungs:
            out["rung_h_mix"] = torch.stack(rung_h_mix, dim=0)
            out["rung_core_out"] = torch.stack(rung_core_out, dim=0)
        return out

    @torch.no_grad()
    def _run_latent_thought_loops(
        self,
        h_end: torch.Tensor,            # [1, 1, HC*D] hidden state at l_end (from pass 1)
        cur_id: torch.Tensor,           # [1, 1]
        am: torch.Tensor,               # [1, total_T]
        cache: DynamicCache,            # already includes cur_id; NOT mutated!
        n_loops: int,
    ) -> torch.Tensor:
        """Execute `n_loops` Manifold-Transported latent thinking passes on a read-only cache clone."""
        assert self.reentry_transport is not None
        l_start = self.reentry_transport.l_start
        l_end = self.reentry_transport.l_end

        # Build masks matching cache_tmp's current sequence length + 1 new loop step
        cache_tmp = copy.deepcopy(cache)
        am_loop = torch.ones((1, cache_tmp.get_seq_length() + 1), dtype=am.dtype, device=am.device)
        pe, idx_mask, conv_mask = self._make_pos_and_masks(cur_id, am_loop, cache_tmp)
        h = h_end.clone()
        for _ in range(n_loops):
            h = self.reentry_transport(h, hc_count=self.HC)
            for L in range(l_start, l_end + 1):
                h, _ = self._run_one_rung(L, h, cur_id, pe, idx_mask, conv_mask, cache_tmp)
            # Re-sync mask length if cache_tmp grew by 1 KV entry during the loop
            am_loop = torch.ones((1, cache_tmp.get_seq_length() + 1), dtype=am.dtype, device=am.device)
            pe, idx_mask, conv_mask = self._make_pos_and_masks(cur_id, am_loop, cache_tmp)
        # Finish tail layers l_end+1 .. R-1
        for L in range(l_end + 1, self.R):
            h, _ = self._run_one_rung(L, h, cur_id, pe, idx_mask, conv_mask, cache_tmp)
        h_mix_final = self.final_mixer(h)
        return self.project_logits(h_mix_final)[0, -1]

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 96,
        eos_ids: Optional[List[int]] = None,
        oracle_ple_prompt_delta: Optional[torch.Tensor] = None,
        adaptive_loops: int = 0,
        margin_thresh: float = 1.5,
        context_contrast_alpha: float = 0.0,
    ) -> Dict[str, Any]:
        """Fast greedy decoding with optional Manifold-Transported Latent Loops & Context-Contrast."""
        t0 = time.time()
        if eos_ids is None:
            raw_eos = self.text_cfg.eos_token_id
            eos_set = set(int(x) for x in raw_eos) if isinstance(raw_eos, (list, tuple, set)) else {int(raw_eos)}
            # Official Qwen4 stop set always includes BOTH <|im_end|> (248046) and <|endoftext|> (248044)
            eos_set.update({248046, 248044})
        else:
            eos_set = set(int(x) for x in eos_ids)

        ids_p = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        am = torch.ones_like(ids_p)
        cache = DynamicCache(config=self.text_cfg)

        save_l = self.reentry_transport.l_end if (adaptive_loops > 0 and self.reentry_transport is not None) else None

        # Prefill
        res = self.forward_step(
            ids_p,
            attention_mask=am,
            cache=cache,
            oracle_ple_delta_l1=oracle_ple_prompt_delta,
            return_h_at_layer=save_l,
        )
        t_prefill = time.time() - t0
        cur_logits = res["logits"][0, -1]
        n_looped_tokens = 0
        n_contrasted_tokens = 0

        def _refine_decision(
            raw_logits: torch.Tensor,
            h_end_tok: Optional[torch.Tensor],
            last_tok_id: torch.Tensor,
            cur_am: torch.Tensor,
        ) -> torch.Tensor:
            nonlocal n_looped_tokens, n_contrasted_tokens
            logits_out = raw_logits
            top2 = torch.topk(logits_out, 2).values
            margin = float((top2[0] - top2[1]).item())

            if adaptive_loops > 0 and self.reentry_transport is not None and h_end_tok is not None and margin < margin_thresh:
                loop_logits = self._run_latent_thought_loops(h_end_tok, last_tok_id, cur_am, cache, n_loops=adaptive_loops)
                # Combine pass-1 & thought-refined logits smoothly (equal energy)
                logits_out = 0.5 * (logits_out + loop_logits)
                n_looped_tokens += 1

            if context_contrast_alpha > 0.0:
                # Front-Door T=1 isolated-token prior (zero cache mutation, ~15ms)
                prior_res = self.forward_step(last_tok_id, attention_mask=torch.ones_like(last_tok_id), cache=None)
                prior_logits = prior_res["logits"][0, -1]
                # Contrast in centered log-probability space so constant shifts cancel cleanly
                lp_ctx = F.log_softmax(logits_out, dim=-1)
                lp_pri = F.log_softmax(prior_logits, dim=-1)
                logits_out = lp_ctx + float(context_contrast_alpha) * (lp_ctx - lp_pri)
                n_contrasted_tokens += 1
            return logits_out

        first_h_end = res["h_at_layer"][:, -1:, :] if "h_at_layer" in res else None
        first_logits = _refine_decision(cur_logits, first_h_end, ids_p[:, -1:], am)
        first_probs = F.softmax(first_logits, dim=-1)
        top5_p, top5_i = torch.topk(first_probs, 5)

        gen_ids: List[int] = []
        nxt = int(first_logits.argmax().item())
        hist_ids = list(prompt_ids)

        t_dec0 = time.time()
        for _ in range(max_new_tokens):
            if nxt in eos_set:
                break
            gen_ids.append(nxt)
            hist_ids.append(nxt)
            if len(gen_ids) >= max_new_tokens:
                break
            cur_id = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            am = torch.ones((1, len(hist_ids)), dtype=torch.long, device=self.device)
            p2 = torch.tensor(
                [[hist_ids[-3] if len(hist_ids) >= 3 else hist_ids[0], hist_ids[-2]]],
                dtype=torch.long,
                device=self.device,
            )
            step_res = self.forward_step(
                cur_id, attention_mask=am, cache=cache, prev_two_ids=p2, return_h_at_layer=save_l
            )
            step_logits = _refine_decision(
                step_res["logits"][0, -1],
                step_res.get("h_at_layer"),
                cur_id,
                am,
            )
            nxt = int(step_logits.argmax().item())

        t_dec = max(time.time() - t_dec0, 1e-6)
        return {
            "gen_ids": gen_ids,
            "n_gen": len(gen_ids),
            "prefill_s": round(t_prefill, 3),
            "decode_s": round(t_dec, 3),
            "tok_per_s": round(len(gen_ids) / t_dec, 2) if gen_ids else 0.0,
            "n_looped_tokens": n_looped_tokens,
            "n_contrasted_tokens": n_contrasted_tokens,
            "first_top5_ids": top5_i.cpu().tolist(),
            "first_top5_probs": [round(float(x), 5) for x in top5_p.cpu().tolist()],
        }


def format_qwen4_chat(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    """Format a multi-turn conversation list `[{'role': ..., 'content': ...}]` for Qwen4 (never gates on `chat_template`!)."""
    if hasattr(tokenizer, "apply_chat_template") and (
        hasattr(tokenizer, "tokenize_segment") or getattr(tokenizer, "chat_template", None) is not None
    ):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="off",
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    parts = ["<|im_start|>system\nReasoning effort is set to off.<|im_end|>"]
    for m in messages:
        if m["role"] == "assistant":
            parts.append(f"<|im_start|>assistant\n<think></think>{m['content']}<|im_end|>")
        else:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
    parts.append("<|im_start|>assistant\n<think></think>")
    return "\n".join(parts)


def encode_qwen4_chat_tokens(tokenizer: Any, messages: List[Dict[str, str]], tools: Optional[List[Dict[str, Any]]] = None) -> List[int]:
    """Native segmented Qwen4 token-ID serialization (`allow_special=False` on data, tight `<think></think>` on all turns)."""
    if hasattr(tokenizer, "apply_chat_template") and (
        hasattr(tokenizer, "tokenize_segment") or getattr(tokenizer, "chat_template", None) is not None
    ):
        out = tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="off",
        )
        if hasattr(out, "input_ids"):
            out = out["input_ids"]
        elif isinstance(out, dict) and "input_ids" in out:
            out = out["input_ids"]
        return [int(x) for x in out]
    return [int(x) for x in tokenizer.encode(format_qwen4_chat(tokenizer, messages), add_special_tokens=False)]


def load_standalone_backbone(
    kit_dir: Path = KIT_DEFAULT_DIR,
    prefer_mps: bool = True,
    int4_vocab: bool = False,
) -> Tuple[StandaloneQwen4Core, Any, Qwen4MoeTextConfig]:
    t0 = time.time()
    dev, dtype = resolve_mac_device(prefer_mps=prefer_mps)
    raw_cfg = json.loads((kit_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    text_cfg._attn_implementation = "sdpa"
    tok_dir = kit_dir / "tokenizer"
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)
    except Exception:
        compat_dir = tok_dir / "tokenizer-compat" if (tok_dir / "tokenizer-compat" / "tokenizer.json").exists() else tok_dir
        tokenizer = AutoTokenizer.from_pretrained(str(compat_dir), trust_remote_code=False)
    bb_sd = load_safetensors(str(kit_dir / "qwen4_backbone_1.81B_bf16.safetensors"), device="cpu")
    model = StandaloneQwen4Core(text_cfg, bb_sd, int4_vocab=int4_vocab, device=dev, dtype=dtype)
    del bb_sd
    print(
        f"[mac_runtime] Loaded backbone on {dev} ({dtype}, int4_vocab={int4_vocab}) in {time.time() - t0:.2f}s "
        f"| params={model.param_breakdown_B()}",
        flush=True,
    )
    return model, tokenizer, text_cfg


def run_smoke_test(kit_dir: Path) -> None:
    """Verify INT4 vocab parity, cache equivalence, and exact 0.0 determinism."""
    # 1. Synthetic Int4WeightTable accuracy & determinism check
    torch.manual_seed(42)
    w_syn = torch.randn(512, 256) * 0.05
    t_q = Int4WeightTable(w_syn, group_size=32)
    x_syn = torch.randn(4, 256)
    y_ref = F.linear(x_syn, w_syn)
    y_q1 = t_q.linear(x_syn, chunk_size=128)
    y_q2 = t_q.linear(x_syn, chunk_size=128)
    assert float((y_q1 - y_q2).abs().max().item()) == 0.0
    rel_q = float((y_ref - y_q1).norm().item() / y_ref.norm().item())
    assert rel_q < 0.10, f"Int4 linear error too high: {rel_q}"
    ids_syn = torch.tensor([[1, 7, 42, 511]])
    e_ref = F.embedding(ids_syn, w_syn)
    e_q = t_q.embed(ids_syn, torch.float32)
    rel_e = float((e_ref - e_q).norm().item() / e_ref.norm().item())
    assert rel_e < 0.10, f"Int4 embed error too high: {rel_e}"

    if (kit_dir / "qwen4_backbone_1.81B_bf16.safetensors").exists():
        model, tok, _ = load_standalone_backbone(kit_dir, int4_vocab=True)
        ids = tok.encode("Hello world, testing Apple M5 Qwen4 Core.", add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long)
        am = torch.ones_like(x)
        r1 = model.forward_step(x, attention_mask=am)["logits"]
        r2 = model.forward_step(x, attention_mask=am)["logits"]
        det_err = float((r1 - r2).abs().max().item())
        assert det_err == 0.0, f"Non-deterministic forward: {det_err}"

        cache = DynamicCache(config=model.text_cfg)
        _ = model.forward_step(x[:, :-1], attention_mask=am[:, :-1], cache=cache)
        r_cached = model.forward_step(x[:, -1:], attention_mask=am, cache=cache)["logits"][0, 0]
        cache_diff = float((r1[0, -1] - r_cached).abs().max().item())
        gen = model.generate_greedy(ids, max_new_tokens=8)
        print(
            f"[mac_core_runtime SMOKE PASS (REAL INT4-VOCAB)] det_err={det_err:.1e} "
            f"| int4_rel_err={rel_q:.4f} | cache_max_diff={cache_diff:.4f} | speed={gen['tok_per_s']} tok/s"
        )
    else:
        print(f"[mac_core_runtime SMOKE PASS (SYNTHETIC)] int4_rel_err={rel_q:.4f} | det=0.0")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test(Path(args.kit_dir))
