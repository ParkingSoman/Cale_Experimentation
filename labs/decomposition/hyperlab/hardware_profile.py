#!/usr/bin/env python3
"""Auto-detected Apple Silicon hardware profiles for HyperLab (`hardware_profile.py`).

Removes 24 GB laptop safety brakes (64-128 MiB Metal cache limits, per-layer disk
reloading of parent MoE weights, single-slot restriction) automatically on 48 GB+
Mac Studio / Max / Ultra machines while preserving 100% backward-compatible
conservative defaults on 24 GB laptops and pure-CPU test environments.

Environment overrides:
  HYPERLAB_PROFILE=studio|laptop   Force a specific profile
  HYPERLAB_CHILD_BITS=4|6          Override default child MoE packing bit-width
  HYPERLAB_CACHE_LIMIT_MB=<int>    Override Metal allocator cache limit (MiB)
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from ._mlx_compat import HAS_MLX, mx


@dataclass(frozen=True)
class HardwareProfile:
    name: str                        # "studio_48g" | "laptop_24g" | "cpu_only"
    device_name: str
    memory_gib: float
    metal_cache_limit_bytes: int
    keep_parent_resident: bool
    default_child_bits: int
    arena_max_batch: int
    max_resident_child_slots: int
    enable_mtp_tail_default: bool
    allow_concurrent_default: bool
    cpu_workers: int = 4
    prefill_step_size: int = 512
    microscope_max_active_gb: float = 15.8
    skip_midrun_clear_cache: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["metal_cache_limit_mib"] = int(self.metal_cache_limit_bytes >> 20)
        return d


def _detect_host_memory_and_device() -> tuple[float, str]:
    """Detect total unified/host RAM (GiB) and GPU device name without crashing on CPU."""
    if HAS_MLX and mx is not None:
        try:
            info = mx.device_info()
            mem_b = int(info.get("memory_size", 0))
            dev = str(info.get("device_name", "Apple Silicon"))
            if mem_b > 0:
                return round(mem_b / (1024**3), 2), dev
        except Exception:
            pass

    # Pure-CPU fallback (POSIX sysconf -> macOS sysctl)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return round((pages * psize) / (1024**3), 2), "CPU"
    except Exception:
        pass
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return round(int(out) / (1024**3), 2), "CPU"
    except Exception:
        return 24.0, "Unknown"


_CACHED_PROFILE: Optional[HardwareProfile] = None


def get_hardware_profile(*, refresh: bool = False) -> HardwareProfile:
    """Return the active HardwareProfile (cached per process unless `refresh=True`)."""
    global _CACHED_PROFILE
    if _CACHED_PROFILE is not None and not refresh:
        return _CACHED_PROFILE

    mem_gib, dev_name = _detect_host_memory_and_device()
    forced = os.environ.get("HYPERLAB_PROFILE", "").strip().lower()

    if forced in ("studio", "studio_48g", "max", "ultra"):
        is_studio = True
    elif forced in ("laptop", "laptop_24g", "24g"):
        is_studio = False
    else:
        is_studio = mem_gib >= 44.0

    bits_env = os.environ.get("HYPERLAB_CHILD_BITS", "").strip()
    cache_env = os.environ.get("HYPERLAB_CACHE_LIMIT_MB", "").strip()
    n_cpus = int(os.cpu_count() or 8)

    if is_studio:
        default_bits = int(bits_env) if bits_env else 4  # Parity-verified on M5 Max (11/12 V1-V12, 11/18 Micro18)
        cache_bytes = (int(cache_env) << 20) if cache_env else (6 << 30)  # 6 GiB Metal cache (48x laptop cap; safe headroom under 43 GiB wired limit!)
        prof = HardwareProfile(
            name="studio_48g",
            device_name=dev_name,
            memory_gib=mem_gib,
            metal_cache_limit_bytes=cache_bytes,
            keep_parent_resident=True,
            default_child_bits=default_bits,
            arena_max_batch=48,
            max_resident_child_slots=4,
            enable_mtp_tail_default=True,
            allow_concurrent_default=True,
            cpu_workers=max(4, min(16, n_cpus - 4)),
            prefill_step_size=4096,
            microscope_max_active_gb=36.0,
            skip_midrun_clear_cache=True,
        )
    else:
        default_bits = int(bits_env) if bits_env else 6
        cache_bytes = (int(cache_env) << 20) if cache_env else (128 << 20)  # 128 MiB on 24 GB laptop
        prof = HardwareProfile(
            name="laptop_24g" if HAS_MLX else "cpu_only",
            device_name=dev_name,
            memory_gib=mem_gib,
            metal_cache_limit_bytes=cache_bytes,
            keep_parent_resident=False,
            default_child_bits=default_bits,
            arena_max_batch=12,
            max_resident_child_slots=1,
            enable_mtp_tail_default=False,
            allow_concurrent_default=False,
            cpu_workers=4,
            prefill_step_size=512,
            microscope_max_active_gb=15.8,
            skip_midrun_clear_cache=False,
        )

    _CACHED_PROFILE = prof
    return prof


def apply_metal_profile(*, verbose: bool = False) -> HardwareProfile:
    """Apply the detected hardware profile's Metal cache limit (safe no-op in CPU mode)."""
    prof = get_hardware_profile()
    if HAS_MLX and mx is not None:
        mx.set_cache_limit(int(prof.metal_cache_limit_bytes))
    if verbose:
        print(
            f"[hardware_profile] {prof.name} | device={prof.device_name} | ram={prof.memory_gib:.1f} GiB "
            f"| metal_cache={prof.metal_cache_limit_bytes >> 20} MiB "
            f"| keep_parent_resident={prof.keep_parent_resident} "
            f"| child_bits={prof.default_child_bits} | slots={prof.max_resident_child_slots} "
            f"| arena_max_batch={prof.arena_max_batch} | cpu_workers={prof.cpu_workers}",
            flush=True,
        )
    return prof


def maybe_clear_cache(*, force: bool = False) -> None:
    """Clear MLX Metal cache on RAM-constrained laptops; no-op mid-run on 48 GB+ Studio unless `force=True`."""
    if not (HAS_MLX and mx is not None):
        return
    if force or not get_hardware_profile().skip_midrun_clear_cache:
        mx.clear_cache()
