r"""Fused CPU Schur update and lower bounds for individual removals.

Build in the decomposition directory on Apple Silicon:

    mkdir -p out/neuron_tree/live
    sdk="$(xcrun --show-sdk-path)"
    clang++ -isysroot "$sdk" -isystem "$sdk/usr/include/c++/v1" -std=c++17 \
        -O3 -mcpu=native -dynamiclib tree_live.cpp -o out/neuron_tree/live/updates.dylib

H is the precision matrix with ridge 0.15. W is the scaled write Gram.
All arrays must be native, aligned and C-contiguous. Inputs must be finite
and the penalty must be a nonnegative norm bound. Only live ids compete.
"""

import ctypes as ct
from operator import index
from pathlib import Path

import numpy as np

_LIB = ct.CDLL(
    str(Path(__file__).resolve().parent / "out/neuron_tree/live/updates.dylib")
)
_SIZE = ct.c_size_t
_PTR = ct.c_void_p
_LIB.live_bounds.restype = _LIB.live_update.restype = None
_LIB.live_bounds.argtypes = [_SIZE, _PTR, _PTR, _PTR, _PTR, _PTR]
_LIB.live_update.argtypes = [_SIZE, _PTR, _PTR, _PTR, _PTR, _SIZE, _PTR, _PTR]


def _ptr(a, shape, dtype, write=False):
    if (
        not isinstance(a, np.ndarray)
        or a.shape != shape
        or a.dtype != dtype
        or not a.flags.c_contiguous
        or not a.flags.aligned
        or (write and not a.flags.writeable)
    ):
        mode = "writable " if write else ""
        raise ValueError(
            f"Expected {mode}aligned C-contiguous {dtype} array of shape {shape}"
        )
    return a.ctypes.data


def bounds(H, W, live, penalty):
    """Return one lower bound per original id without modifying inputs."""
    n = len(live)
    out = np.empty(n, dtype=np.float64)
    _LIB.live_bounds(
        n,
        _ptr(H, (n, n), np.float64),
        _ptr(W, (n, n), np.float32),
        _ptr(live, (n,), np.bool_),
        _ptr(penalty, (n,), np.float64),
        out.ctypes.data,
    )
    return out


def update(H, W, live, penalty, j, f):
    """In-place update of H, W and live. Return fresh bounds, +inf on dead ids.

    f is the full normalized sibling coefficient column for j. The pivot
    and dead coefficients are ignored. Overlapping writable arrays are invalid.
    """
    n = len(live)
    j = index(j)
    h = _ptr(H, (n, n), np.float64, True)
    w = _ptr(W, (n, n), np.float32, True)
    alive = _ptr(live, (n,), np.bool_, True)
    p = _ptr(penalty, (n,), np.float64)
    coeff = _ptr(f, (n,), np.float64)
    if not 0 <= j < n or not live[j] or not H[j, j] > 0:
        raise ValueError("Expected a live pivot with positive diagonal")
    spans = sorted(
        (
            (h, h + H.nbytes),
            (w, w + W.nbytes),
            (alive, alive + live.nbytes),
        )
    )
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])) or any(
        left < read + size and read < right
        for left, right in spans
        for read, size in ((p, penalty.nbytes), (coeff, f.nbytes))
    ):
        raise ValueError("Overlapping kernel inputs")
    out = np.empty(n, dtype=np.float64)
    _LIB.live_update(n, h, w, alive, p, j, coeff, out.ctypes.data)
    return out
