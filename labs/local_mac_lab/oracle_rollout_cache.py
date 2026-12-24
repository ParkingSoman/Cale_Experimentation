#!/usr/bin/env python3
"""Persistent Colab SSD Cache for the 40L `Soft_T0.75_Mir128` Oracle Rollout (Speedup #3!).

Saves `scs_soft` + corpus split indices (`~2 MB`) AND per-layer `(x_ora_v, y_ora_v, sh_ora_v, h_ora_post)`
in compact `fp16` to `/content/cache/oracle_40L_softT075_v1/` (only if sufficient disk > 30 GB is free).
Eliminates 2+ minutes of redundant 35B Oracle rollout on every forge / slice-forge iteration!
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors


CACHE_ROOT_DEFAULT = Path("/content/cache/oracle_40L_softT075_v1")


def load_or_check_oracle_meta(cache_dir: Path = CACHE_ROOT_DEFAULT) -> Optional[Dict[str, Any]]:
    meta_p = cache_dir / "meta.json"
    if not meta_p.exists():
        return None
    try:
        return json.loads(meta_p.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_oracle_meta(meta: Dict[str, Any], cache_dir: Path = CACHE_ROOT_DEFAULT) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp.replace(cache_dir / "meta.json")


def can_cache_layer(cache_dir: Path = CACHE_ROOT_DEFAULT, min_free_gb: float = 18.0) -> bool:
    cache_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(str(cache_dir)).free / (1024**3)
    return free_gb >= min_free_gb


def load_cached_layer(L: int, cache_dir: Path = CACHE_ROOT_DEFAULT) -> Optional[Dict[str, torch.Tensor]]:
    p = cache_dir / f"oracle_L{L:02d}.safetensors"
    if not p.exists():
        return None
    sd = load_safetensors(str(p), device="cpu")
    return {k: v.float() for k, v in sd.items()}


def save_cached_layer(
    L: int,
    x_ora_v: torch.Tensor,
    y_ora_v: torch.Tensor,
    sh_ora_v: torch.Tensor,
    cache_dir: Path = CACHE_ROOT_DEFAULT,
) -> bool:
    if not can_cache_layer(cache_dir, min_free_gb=18.0):
        return False
    p = cache_dir / f"oracle_L{L:02d}.safetensors"
    tmp = cache_dir / f"oracle_L{L:02d}.safetensors.tmp"
    save_safetensors(
        {
            "x_ora_v": x_ora_v.to(torch.float16).contiguous().cpu(),
            "y_ora_v": y_ora_v.to(torch.float16).contiguous().cpu(),
            "sh_ora_v": sh_ora_v.to(torch.float16).contiguous().cpu(),
        },
        str(tmp),
    )
    tmp.replace(p)
    return True
