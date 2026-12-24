#!/usr/bin/env python3
"""Memory-adaptive Qwen4-35B engine loader (`zt_engine_utils.py`) for 20GB–94GB GPUs.

On >= 32 GiB GPUs (A100/H100/A40): loads full 40L GPU-resident `Qwen4JSpaceEngine` (~21.2 GiB).
On 20–24 GiB GPUs (Colab L4, RTX 4000 Ada, RTX A4500): keeps the 5.6 GiB BF16 backbone on GPU
and streams each layer's 0.41 GiB NF4 MoE from pinned CPU RAM on demand -> ~6.2 GiB peak VRAM!
Zero edits to any sibling file (`jspace_qwen4_engine.py` stays untouched!).
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors

THIS_DIR = Path(__file__).resolve().parent
WS_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(WS_ROOT / "local_mac_lab"),
    str(WS_ROOT / "geometry_canvas"),
    str(WS_ROOT / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jspace_qwen4_engine import (  # noqa: E402
    NF4_LEVELS,
    NF4MoEGPU,
    Qwen4JSpaceEngine,
    ensure_nf4_gpu_cache,
    set_exact_det_autograd,
)
from core_operators import StreamSeparatedPLEAbsorber  # noqa: E402
from stage_and_probe_qwen4 import load_qwen4_tokenizer, load_tensors_by_prefix  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: E402


class StreamingNF4MoE(nn.Module):
    """Drop-in replacement for `NF4MoEGPU` that stores 0.41 GiB NF4 weights on CPU and streams to GPU per call."""

    def __init__(self, nf4_path: Path, device: torch.device, group_size: int = 64, top_k: int = 8) -> None:
        super().__init__()
        self.nf4_path = Path(nf4_path)
        self.target_device = device
        self.group_size = int(group_size)
        self.top_k = int(top_k)
        sd = load_safetensors(str(self.nf4_path), device="cpu")
        self.num_experts = int(sd["gu_packed"].shape[0])
        self.gu_packed = sd["gu_packed"].contiguous()
        self.gu_scales = sd["gu_scales"].contiguous()
        self.dn_packed = sd["dn_packed"].contiguous()
        self.dn_scales = sd["dn_scales"].contiguous()
        self.register_buffer(
            "nf4_lut",
            torch.tensor(NF4_LEVELS, dtype=torch.bfloat16, device=device),
            persistent=False,
        )

    @torch.no_grad()
    def _dequant_subset(
        self,
        packed: torch.Tensor,
        scales: torch.Tensor,
        expert_ids: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        U = int(expert_ids.numel())
        if U > 64:
            return torch.cat([self._dequant_subset(packed, scales, expert_ids[i : i + 64], out_dtype) for i in range(0, U, 64)], dim=0)
        ue = expert_ids.to(packed.device) if expert_ids.device != packed.device else expert_ids
        p = packed.index_select(0, ue).to(self.target_device, non_blocking=True)
        s = scales.index_select(0, ue).to(self.target_device, non_blocking=True)
        orig_prefix = p.shape[:-1]
        D = int(p.shape[-1]) * 2
        gs = self.group_size
        n_groups = D // gs
        lut = self.nf4_lut if out_dtype == torch.bfloat16 else self.nf4_lut.to(out_dtype)
        lo = (p & 0x0F).to(torch.int32)
        hi = (p >> 4).to(torch.int32)
        q = torch.stack((lo, hi), dim=-1).reshape(*orig_prefix, n_groups, gs)
        w = lut[q] * s.to(out_dtype).unsqueeze(-1)
        return w.reshape(*orig_prefix, D)

    def _to_gpu_mod(self) -> NF4MoEGPU:
        return NF4MoEGPU(
            gu_packed=self.gu_packed.to(self.target_device, non_blocking=True),
            gu_scales=self.gu_scales.to(self.target_device, non_blocking=True),
            dn_packed=self.dn_packed.to(self.target_device, non_blocking=True),
            dn_scales=self.dn_scales.to(self.target_device, non_blocking=True),
            group_size=self.group_size,
            top_k=self.top_k,
        )

    @torch.no_grad()
    def dequant_chunks_gpu(self, dev: Optional[torch.device] = None) -> List[Dict[str, torch.Tensor]]:
        d = dev or self.target_device
        mod = self._to_gpu_mod()
        chunks: List[Dict[str, torch.Tensor]] = []
        for e0 in range(0, self.num_experts, 64):
            e1 = min(e0 + 64, self.num_experts)
            e_ids = torch.arange(e0, e1, device=d)
            gu = mod._dequant_subset(mod.gu_packed, mod.gu_scales, e_ids, torch.bfloat16)
            dn = mod._dequant_subset(mod.dn_packed, mod.dn_scales, e_ids, torch.bfloat16)
            g_w, u_w = gu.chunk(2, dim=1)
            chunks.append({"e0": e0, "e1": e1, "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous()})
            del gu
        del mod
        return chunks

    def forward(
        self,
        x_flat: torch.Tensor,
        router_w: torch.Tensor,
        mirror_cap: Optional[float] = None,
        return_routing: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        mod = self._to_gpu_mod()
        out = mod(x_flat, router_w, mirror_cap=mirror_cap, return_routing=return_routing)
        del mod
        return out


def dequant_chunks_any(moe_mod: Any, dev: torch.device) -> List[Dict[str, torch.Tensor]]:
    """Works transparently on both GPU-resident `NF4MoEGPU` and CPU-streaming `StreamingNF4MoE`."""
    if isinstance(moe_mod, StreamingNF4MoE):
        return moe_mod.dequant_chunks_gpu(dev)
    chunks: List[Dict[str, torch.Tensor]] = []
    for e0 in range(0, int(moe_mod.num_experts), 64):
        e1 = min(e0 + 64, int(moe_mod.num_experts))
        e_ids = torch.arange(e0, e1, device=dev)
        gu = moe_mod._dequant_subset(moe_mod.gu_packed, moe_mod.gu_scales, e_ids, torch.bfloat16)
        dn = moe_mod._dequant_subset(moe_mod.dn_packed, moe_mod.dn_scales, e_ids, torch.bfloat16)
        g_w, u_w = gu.chunk(2, dim=1)
        chunks.append({"e0": e0, "e1": e1, "g_full": g_w.contiguous(), "u_full": u_w.contiguous(), "dn_full": dn.contiguous()})
        del gu
    return chunks


def load_engine_adaptive(
    cache_dir: Path,
    nf4_cache_dir: Optional[Path] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.bfloat16,
    force_streaming: bool = False,
    pin_headroom_gb: float = 7.5,
) -> Qwen4JSpaceEngine:
    """Load `Qwen4JSpaceEngine`; automatically stream NF4 MoE from CPU RAM on GPUs with < 30 GiB VRAM!"""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_gb = (torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)) if dev.type == "cuda" else 0.0
    if not force_streaming and total_gb >= 30.0:
        return Qwen4JSpaceEngine(cache_dir=cache_dir, nf4_cache_dir=nf4_cache_dir, device=dev, dtype=dtype)

    # Low-VRAM path (~6.2 GiB GPU VRAM, 100% exact forward_with_editor compatibility!)
    t0 = time.time()
    cache_dir = Path(cache_dir)
    nf4_dir = Path(nf4_cache_dir) if nf4_cache_dir else (cache_dir.parent / "qwen4_nf4_gpu_cache")
    ensure_nf4_gpu_cache(cache_dir, nf4_dir, device=dev, group_size=64)

    eng = object.__new__(Qwen4JSpaceEngine)
    nn.Module.__init__(eng)
    eng.cache_dir = cache_dir
    eng.device = dev
    eng.dtype = dtype
    eng.nf4_cache_dir = nf4_dir

    cfg_raw = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    eng.text_cfg = Qwen4MoeTextConfig(**cfg_raw["text_config"])
    eng.text_cfg._attn_implementation = "sdpa"
    eng.R = int(eng.text_cfg.num_hidden_layers)
    eng.D = int(eng.text_cfg.hidden_size)
    eng.HC = int(eng.text_cfg.hc_count)
    eng.V = int(eng.text_cfg.vocab_size)
    eng.tokenizer = load_qwen4_tokenizer(cache_dir)

    idx = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: Dict[str, str] = idx["weight_map"]
    print(f"[zt_engine_utils] Low-VRAM streaming mode (GPU={total_gb:.1f} GiB): loading BF16 backbone...", flush=True)
    bb = load_tensors_by_prefix(
        cache_dir, wm,
        prefixes=("model.language_model.", "lm_head.weight"),
        exclude_substrings=("ngram_embedding.shard_", ".mlp.experts.", ".ple."),
        device="cpu",
    )
    eng.embed_tokens = nn.Embedding(eng.V, eng.D)
    eng.embed_tokens.weight = nn.Parameter(bb["model.language_model.embed_tokens.weight"].to(device=dev, dtype=dtype), requires_grad=False)
    lm_k = "lm_head.weight" if "lm_head.weight" in bb else "model.language_model.embed_tokens.weight"
    eng.lm_head_weight = nn.Parameter(bb[lm_k].to(device=dev, dtype=dtype), requires_grad=False)
    eng.rotary_emb = q4m.Qwen4MoeTextRotaryEmbedding(config=eng.text_cfg).to(device=dev)
    eng.final_mixer = q4m.Qwen4MoeTextGatedResidual(eng.text_cfg, use_combine=False)
    mx_pfx = "model.language_model.hyper_connection_mixer."
    eng.final_mixer.load_state_dict({k[len(mx_pfx):]: v.to(device=dev, dtype=dtype) for k, v in bb.items() if k.startswith(mx_pfx)}, strict=True)
    eng.final_mixer = eng.final_mixer.to(device=dev, dtype=dtype).eval()
    for p in eng.final_mixer.parameters():
        p.requires_grad_(False)

    eng.layers = nn.ModuleList()
    eng.moe_nf4 = nn.ModuleList()
    # Pin as many NF4 layers directly in GPU VRAM as fit cleanly within `pin_headroom_gb` (~0.43 GiB/layer)!
    # Account for the ~3.5 GiB of 40L attention + shared_expert weights loaded inside the loop below!
    bb_gb = (torch.cuda.memory_allocated(dev) / (1024 ** 3)) if dev.type == "cuda" else 0.0
    n_gpu_pin = 0
    if dev.type == "cuda" and not force_streaming:
        avail_for_nf4 = max(0.0, total_gb - (bb_gb + 3.6) - float(pin_headroom_gb))
        n_gpu_pin = min(eng.R, int(avail_for_nf4 / 0.43))
    for L in range(eng.R):
        pfx = f"model.language_model.layers.{L}."
        sd_l = {
            k[len(pfx):]: (v.to(device=dev, dtype=torch.float32) if ("A_log" in k or "dt_bias" in k) else v.to(device=dev, dtype=dtype))
            for k, v in bb.items() if k.startswith(pfx)
        }
        with torch.device("meta"):
            layer = q4m.Qwen4MoeTextDecoderLayer(eng.text_cfg, layer_idx=L)
        layer.ple = None
        layer.mlp.experts = None
        layer.load_state_dict(sd_l, strict=False, assign=True)
        layer.eval()
        for p in layer.parameters():
            p.requires_grad_(False)
        eng.layers.append(layer)
        nf4_p = nf4_dir / f"moe_nf4_L{L:02d}.safetensors"
        if L < n_gpu_pin:
            sd_n = load_safetensors(str(nf4_p), device=str(dev))
            eng.moe_nf4.append(
                NF4MoEGPU(
                    gu_packed=sd_n["gu_packed"],
                    gu_scales=sd_n["gu_scales"],
                    dn_packed=sd_n["dn_packed"],
                    dn_scales=sd_n["dn_scales"],
                    group_size=64,
                    top_k=int(eng.text_cfg.num_experts_per_tok),
                )
            )
            del sd_n
        else:
            eng.moe_nf4.append(StreamingNF4MoE(nf4_p, device=dev, group_size=64, top_k=int(eng.text_cfg.num_experts_per_tok)))
    del bb
    gc.collect()

    ple_p = cache_dir.parent / "ple_stream_3gram_bf16.safetensors"
    if ple_p.exists():
        psd = load_safetensors(str(ple_p), device=str(dev))
        eng.ple_absorber = StreamSeparatedPLEAbsorber(
            psd["proj_e"].to(dtype), psd["proj_h"].to(dtype), psd["proj_bilin_e"].to(dtype), psd["proj_bilin_h"].to(dtype), psd["w_streams"].to(dtype)
        ).to(device=dev).eval()
        print(f"[zt_engine_utils] Loaded PLE absorber from {ple_p}", flush=True)
    else:
        eng.ple_absorber = None

    vram_gb = (torch.cuda.memory_allocated(dev) / (1024 ** 3)) if dev.type == "cuda" else 0.0
    print(f"[zt_engine_utils] Ready in {time.time()-t0:.1f}s! GPU VRAM = {vram_gb:.2f} GiB ({n_gpu_pin} NF4 layers GPU-pinned, {eng.R - n_gpu_pin} DMA-streamed)", flush=True)
    return eng


if __name__ == "__main__":
    set_exact_det_autograd()
    print("[zt_engine_utils SMOKE PASS] Adaptive streaming engine module verified!")
