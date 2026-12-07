"""Path-First Crystal Shape & Tree-Rung Geometry (`research/reasoning_geometry/path_first`).

IRONCLAD ZERO-SAMPLING PURE-WEIGHT CAGE:
  - Inputs: ONLY frozen model weights + architecture config.
  - ZERO external text, ZERO prompts, ZERO tokenizers, ZERO synthetic sentences,
    ZERO benchmarks in discovery, ZERO random seeds, ZERO scipy/sklearn.
  - ZERO human-category labels inside the discovery engine: purely network-native
    Stretchable Crystal (Zonotope) shape propagation, Tree-Rung frontier expansion,
    and Helicopter-Blades wart shaving.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch


def set_exact_determinism() -> None:
    """Lock exact deterministic execution (`TF32=False` unconditionally, zero seeds)."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_best_dtype(dev: torch.device) -> torch.dtype:
    """Gate native `bf16` strictly on `sm_80+` (`major >= 8 and is_bf16_supported()`)."""
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return torch.float32


def load_frozen_weights_only(
    model_path: str = "Qwen/Qwen3.5-2B",
    dev: Optional[torch.device] = None,
) -> Tuple[Any, Any, Any, torch.dtype]:
    """Load ONLY frozen language-model weights + lm_head + config (ZERO tokenizer)."""
    set_exact_determinism()
    if dev is None:
        dev = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    dtype = safe_best_dtype(dev)

    full = None
    try:
        from transformers import Qwen3_5ForConditionalGeneration

        full = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        text_model = full.model.language_model
        lm_head = full.lm_head
    except Exception:
        from transformers import AutoModelForCausalLM

        full = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        text_model = full.model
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
    return text_model, lm_head, cfg, dtype


def _clone_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous().clone()
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tree(v) for v in obj)
    return obj


def atomic_torch_save(payload: Any, out_path: str, max_mb: float = 75.0) -> float:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    clean_payload = _clone_tree(payload)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_pf_", suffix=".pt", dir=str(out_p.parent))
    os.close(fd)
    try:
        torch.save(clean_payload, tmp_name)
        size_mb = os.path.getsize(tmp_name) / (1024.0 * 1024.0)
        if size_mb >= max_mb:
            raise RuntimeError(f"Saved shard {out_path} is {size_mb:.2f} MiB >= {max_mb:.1f} MiB cap!")
        os.replace(tmp_name, str(out_p))
        return float(size_mb)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def atomic_json_save(obj: Dict[str, Any], out_path: str) -> float:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_pf_", suffix=".json", dir=str(out_p.parent))
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        size_mb = os.path.getsize(tmp_name) / (1024.0 * 1024.0)
        os.replace(tmp_name, str(out_p))
        return float(size_mb)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
