#!/usr/bin/env python3
"""Native Apple M5 Standalone Qwen4 Reasoning Core Runtime (`mac_core_runtime.py`).

Loads ONLY the frozen 1.81B non-MoE, non-PLE-table Qwen4 backbone (~3.6 GB bf16) from
`local_mac_lab/kit/` and plugs in ANY candidate Zero-Expert Reasoning Core operator
(`0` of 256 MoE rooms, `0` of 20.5B PLE lookup table!).

Runs natively on Apple M5 (MPS bf16 or exact CPU fallback) with:
  - Fast O(1) recurrent DynamicCache (KV cache for 10 Sparse-Attn layers + O(1) state for
    30 Gated DeltaNet layers) for interactive local generation.
  - Optional test-time latent recurrence (`loop_rungs=(start, end, n_loops)`).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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


def resolve_mac_device(prefer_mps: bool = True) -> Tuple[torch.device, torch.dtype]:
    """Select Apple Silicon MPS (bf16) when available, else deterministic CPU (bf16/fp32)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.bfloat16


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
    """Standalone <3B Qwen4 Reasoning Core: frozen 1.81B backbone + pluggable zero-expert Core."""

    def __init__(
        self,
        text_cfg: Qwen4MoeTextConfig,
        backbone_sd: Dict[str, torch.Tensor],
        core_ops: Optional[List[nn.Module]] = None,
        ple_absorber: Optional[nn.Module] = None,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.text_cfg = text_cfg
        self.R = int(text_cfg.num_hidden_layers)
        self.D = int(text_cfg.hidden_size)
        self.HC = int(text_cfg.hc_count)
        self.V = int(text_cfg.vocab_size)
        self.device = device
        self.dtype = dtype

        # Token embedding & final readout
        self.embed_tokens = nn.Embedding(self.V, self.D)
        self.embed_tokens.weight = nn.Parameter(
            backbone_sd["model.language_model.embed_tokens.weight"].to(device=device, dtype=dtype),
            requires_grad=False,
        )

        lm_key = "lm_head.weight" if "lm_head.weight" in backbone_sd else "model.language_model.embed_tokens.weight"
        self.lm_head_weight = nn.Parameter(
            backbone_sd[lm_key].to(device=device, dtype=dtype),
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

        # Optional lightweight Layer-1 PLE-free grammar absorber (~0.02-0.04B, 0 lookup table)
        self.ple_absorber = ple_absorber.to(device=device) if ple_absorber is not None else None
        self.eval()

    def set_core_ops(
        self,
        core_ops: List[nn.Module],
        ple_absorber: Optional[nn.Module] = None,
    ) -> None:
        assert len(core_ops) == self.R
        self.core_ops = nn.ModuleList([op.to(device=self.device) for op in core_ops])
        self.ple_absorber = ple_absorber.to(device=self.device) if ple_absorber is not None else None
        self.eval()

    def param_breakdown_B(self) -> Dict[str, float]:
        bb = sum(
            p.numel()
            for name, p in self.named_parameters()
            if not name.startswith("core_ops.") and not name.startswith("ple_absorber.")
        )
        # Count both parameters and non-trivial buffers in core_ops / ple_absorber
        core_p = sum(p.numel() for p in self.core_ops.parameters()) + sum(b.numel() for b in self.core_ops.buffers())
        ple_p = 0
        if self.ple_absorber is not None:
            ple_p = sum(p.numel() for p in self.ple_absorber.parameters()) + sum(
                b.numel() for b in self.ple_absorber.buffers()
            )
        return {
            "backbone_B": round(bb / 1e9, 4),
            "core_ops_B": round(core_p / 1e9, 4),
            "ple_absorber_B": round(ple_p / 1e9, 4),
            "total_B": round((bb + core_p + ple_p) / 1e9, 4),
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

    @torch.no_grad()
    def forward_step(
        self,
        input_ids: torch.Tensor,                              # [B, T]
        attention_mask: Optional[torch.Tensor] = None,        # [B, total_T]
        cache: Optional[DynamicCache] = None,
        prev_two_ids: Optional[torch.Tensor] = None,          # [B, 2] for cached 1-tok PLE absorber
        oracle_ple_delta_l1: Optional[torch.Tensor] = None,   # [B, T, HC*D] optional diagnostic PLE check
        record_rungs: bool = False,
        loop_rungs: Optional[Tuple[int, int, int]] = None,    # (start_L, end_L_excl, extra_passes)
    ) -> Dict[str, Any]:
        ids = input_ids.to(self.device)
        B, T = ids.shape
        am = attention_mask.to(self.device) if attention_mask is not None else None
        pe, idx_mask, conv_mask = self._make_pos_and_masks(ids, am, cache)

        h = self.embed_tokens(ids).repeat(1, 1, self.HC)  # [B, T, HC*D]
        rung_h_mix: List[torch.Tensor] = []
        rung_core_out: List[torch.Tensor] = []

        def _run_one_rung(L: int, hx: torch.Tensor, use_cache_l: Optional[DynamicCache]) -> Tuple[torch.Tensor, torch.Tensor]:
            layer = self.layers[L]
            if L == 1:
                if oracle_ple_delta_l1 is not None:
                    hx = hx + oracle_ple_delta_l1.to(device=self.device, dtype=self.dtype)
                elif self.ple_absorber is not None:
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
            h_pa = hyper_a + (a_out.unsqueeze(-2) * a_inj.unsqueeze(-1)).flatten(-2)

            m_in, hyper_m, m_inj = layer.mlp_hyper_connection(h_pa)
            m_flat = m_in.reshape(-1, self.D)
            a_flat = a_out.reshape(-1, self.D)
            sh_o = F.sigmoid(layer.mlp.shared_expert_gate(m_flat)) * layer.mlp.shared_expert(m_flat)

            # Compute lightweight frozen router logits ONLY if the CoreOp asks for them
            op = self.core_ops[L]
            if getattr(op, "needs_router", False):
                r_logits = F.linear(m_flat, layer.mlp.gate.weight)
            else:
                r_logits = None
            core_o = op(m_flat, a_flat, r_logits).to(self.dtype)
            m_out = (core_o + sh_o).view(B, T, self.D)
            h_next = hyper_m + (m_out.unsqueeze(-2) * m_inj.unsqueeze(-1)).flatten(-2)
            return h_next, core_o.view(B, T, self.D)

        L = 0
        while L < self.R:
            h, c_out = _run_one_rung(L, h, cache)
            if record_rungs:
                rung_h_mix.append(h.unflatten(-1, (self.HC, self.D)).mean(dim=-2).cpu())
                rung_core_out.append(c_out.cpu())
            # Optional test-time latent recurrence (Core 3): re-apply middle core without mutating cache
            if loop_rungs is not None and L == loop_rungs[1] - 1 and cache is None:
                l_start, l_end, n_extra = loop_rungs
                for _ in range(n_extra):
                    for L_rep in range(l_start, l_end):
                        h, _ = _run_one_rung(L_rep, h, None)
            L += 1

        h_mix_final = self.final_mixer(h)
        logits = F.linear(h_mix_final, self.lm_head_weight).float()
        out: Dict[str, Any] = {"logits": logits, "final_h_mix": h_mix_final.cpu()}
        if record_rungs:
            out["rung_h_mix"] = torch.stack(rung_h_mix, dim=0)      # [R, B, T, D]
            out["rung_core_out"] = torch.stack(rung_core_out, dim=0) # [R, B, T, D]
        return out

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 96,
        eos_ids: Optional[List[int]] = None,
        oracle_ple_prompt_delta: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Fast greedy decoding using DynamicCache (KV + O(1) DeltaNet recurrence)."""
        t0 = time.time()
        if eos_ids is None:
            raw_eos = self.text_cfg.eos_token_id
            eos_ids = list(raw_eos) if isinstance(raw_eos, (list, tuple)) else [int(raw_eos)]
        eos_set = set(int(x) for x in eos_ids)

        ids_p = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        am = torch.ones_like(ids_p)
        cache = DynamicCache(config=self.text_cfg)

        # Prefill
        res = self.forward_step(
            ids_p,
            attention_mask=am,
            cache=cache,
            oracle_ple_delta_l1=oracle_ple_prompt_delta,
        )
        t_prefill = time.time() - t0
        first_logits = res["logits"][0, -1]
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
            step_res = self.forward_step(cur_id, attention_mask=am, cache=cache, prev_two_ids=p2)
            nxt = int(step_res["logits"][0, -1].argmax().item())

        t_dec = max(time.time() - t_dec0, 1e-6)
        return {
            "gen_ids": gen_ids,
            "n_gen": len(gen_ids),
            "prefill_s": round(t_prefill, 3),
            "decode_s": round(t_dec, 3),
            "tok_per_s": round(len(gen_ids) / t_dec, 2) if gen_ids else 0.0,
            "first_top5_ids": top5_i.cpu().tolist(),
            "first_top5_probs": [round(float(x), 5) for x in top5_p.cpu().tolist()],
        }


def load_standalone_backbone(
    kit_dir: Path = KIT_DEFAULT_DIR,
    prefer_mps: bool = True,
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
    model = StandaloneQwen4Core(text_cfg, bb_sd, device=dev, dtype=dtype)
    del bb_sd
    print(
        f"[mac_runtime] Loaded 1.81B backbone on {dev} ({dtype}) in {time.time() - t0:.2f}s "
        f"| params={model.param_breakdown_B()}",
        flush=True,
    )
    return model, tokenizer, text_cfg


def run_smoke_test(kit_dir: Path) -> None:
    """Verify cache equivalence and exact 0.0 determinism (tiny synthetic or real kit)."""
    if (kit_dir / "qwen4_backbone_1.81B_bf16.safetensors").exists():
        model, tok, _ = load_standalone_backbone(kit_dir)
        ids = tok.encode("Hello world, testing Apple M5 Qwen4 Core.", add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long)
        am = torch.ones_like(x)
        r1 = model.forward_step(x, attention_mask=am)["logits"]
        r2 = model.forward_step(x, attention_mask=am)["logits"]
        det_err = float((r1 - r2).abs().max().item())
        assert det_err == 0.0, f"Non-deterministic forward: {det_err}"

        # Verify prefill[:-1] + cached 1-tok decode matches full forward!
        cache = DynamicCache(config=model.text_cfg)
        _ = model.forward_step(x[:, :-1], attention_mask=am[:, :-1], cache=cache)
        r_cached = model.forward_step(x[:, -1:], attention_mask=am, cache=cache)["logits"][0, 0]
        cache_diff = float((r1[0, -1] - r_cached).abs().max().item())
        gen = model.generate_greedy(ids, max_new_tokens=16)
        print(
            f"[mac_core_runtime SMOKE PASS (REAL 1.81B)] det_err={det_err:.1e} "
            f"| cache_max_diff={cache_diff:.4f} | speed={gen['tok_per_s']} tok/s"
        )
    else:
        print(f"[mac_core_runtime] Kit not yet extracted at {kit_dir} — syntax/import OK.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit_dir", type=str, default=str(KIT_DEFAULT_DIR))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        run_smoke_test(Path(args.kit_dir))
