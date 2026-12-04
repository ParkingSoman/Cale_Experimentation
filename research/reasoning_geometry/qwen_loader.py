#!/usr/bin/env python3
"""Clean standalone Qwen3.5-2B loader and determinism helpers for research/reasoning_geometry."""
import torch


def set_exact_determinism() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_best_dtype(dev: torch.device) -> torch.dtype:
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return torch.float32


def load_qwen35_backbone(model_path: str = "Qwen/Qwen3.5-2B", dev: torch.device = None):
    """Load frozen Qwen3.5-2B text backbone + lm_head + tokenizer, freeing the vision tower immediately."""
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    if dev is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = safe_best_dtype(dev)

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    full = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    text_model = full.model.language_model
    lm_head = full.lm_head
    cfg = text_model.config
    del full
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    text_model = text_model.to(dev).eval()
    lm_head = lm_head.to(dev).eval()
    for p in text_model.parameters():
        p.requires_grad_(False)
    for p in lm_head.parameters():
        p.requires_grad_(False)
    return text_model, lm_head, tok, cfg, dtype


def apply_partial_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Exact partial RoPE matching Qwen3.5 full-attention layers (rotates first `rot_dim` channels)."""
    rot_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]

    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    q_out = torch.cat(((q_rot * cos) + (_rotate_half(q_rot) * sin), q_pass), dim=-1)
    k_out = torch.cat(((k_rot * cos) + (_rotate_half(k_rot) * sin), k_pass), dim=-1)
    return q_out, k_out
