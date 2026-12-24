"""Single-attempt MLX import guard (`_mlx_compat.py`).

Prevents nanobind duplicate `DeviceType` aborts in CPU-only / sandboxed environments
where a failed `import mlx.core` leaves partial bindings registered, and supports
explicit `HYPERLAB_CPU_ONLY=1` for guaranteed 0-Metal pure-CPU testing.
"""
from __future__ import annotations

import os
from typing import Any

HAS_MLX: bool = False
mx: Any = None
nn: Any = None

if os.environ.get("HYPERLAB_CPU_ONLY", "0") != "1":
    try:
        import mlx.core as _mx
        import mlx.nn as _nn

        mx = _mx
        nn = _nn
        HAS_MLX = True
    except Exception:  # pragma: no cover
        mx = None
        nn = None
        HAS_MLX = False
