#!/usr/bin/env python3
r"""
Native Apple M5 MLX Pure-BF16 Reasoning Core Operators (`mlx_qwen4_ops.py`)
===========================================================================
Zero-SGD, zero-quantization, zero-GPU->CPU-sync MLX operators compatible with the
`cale_cold_standalone_rcm_bf16_v2` `.safetensors` + `.manifest.json` schema:

  1. `ExactLowRankLinear`: two-factor `B(A x)` with zero dense `.weight` materialization.
  2. `ExactLowRankEmbedding` / `ExactLowRankLMHead`: two-factor pure-BF16 vocab with
     vectorized O(1) bit-exact protected control/ASCII/digit/XML row overrides.
  3. `CompactCoreBPEVocab` (`LosslessByteFallbackRemapper` + compact 2-factor embed/lm_head).
  4. `ZeroMoECoreOp` & `W0OnlyCoreOp`: zero-router / zero-expert linear transport (`f(0)==0`).
  5. `PerExpertSVDMoEOp`: fused `mx.gather_mm` private per-expert SVD + optional `W_0` skip.
  6. `ClusteredSubspaceMoEOp`: B expert-cluster orthonormal bases `(P_in, P_out)` + tiny
     cluster-local expert factors + optional `W_0` skip (`mx.gather_mm`, zero CPU sync).
  7. `CChartSwiOp` & `BandSharedSubspaceNLOp`: strict opaque-block degree-1 homogeneous
     ($O(\|x\|)$ bounded, `f(0)==0`, zero `NaN`, `0` experts, `0` routers).
  8. `NF4QuarryLayerOp`: STRICTLY READ-ONLY offline local teacher simulator (dequantizes one
     `teacher_quarry_nf4/quarry_Lxx.safetensors` layer on-the-fly with optional PAFC dual-gain
     overlay; NEVER exportable to standalone checkpoints!).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open


# Exact 16-level NF4 codebook (matches local_mac_lab/pack_teacher_quarry_nf4.py bit-for-bit!)
NF4_LEVELS_NP = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=np.float32,
)


# Enforce safe 1 GB Metal cache cap on 24 GB Apple Silicon Macs so macOS never swaps!
try:
    mx.set_cache_limit(1024 * 1024 * 1024)
except Exception:
    pass


def mx_clear_cache() -> None:
    fn = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
    if fn is not None:
        fn()


class LazySafetensorsDict:
    """Zero-RAM mmap reader for large `.safetensors` caches (handles BF16/F32/F16/I32/I64 natively!)."""

    def __init__(self, path: Union[str, Path]) -> None:
        import json as _json
        import struct as _struct
        self.path = str(path)
        self._fp = open(self.path, "rb")
        header_len = _struct.unpack("<Q", self._fp.read(8))[0]
        self._data_offset = 8 + header_len
        raw_hdr = _json.loads(self._fp.read(header_len).decode("utf-8"))
        self._meta: Dict[str, Dict[str, Any]] = {
            k: v for k, v in raw_hdr.items() if k != "__metadata__"
        }

    def __contains__(self, key: str) -> bool:
        return key in self._meta

    def __getitem__(self, key: str) -> mx.array:
        info = self._meta[key]
        dtype_str = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        self._fp.seek(self._data_offset + start)
        buf = self._fp.read(end - start)
        if dtype_str == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
            return mx.array(u16).view(mx.bfloat16)
        _np_map = {
            "F32": np.float32,
            "F16": np.float16,
            "F64": np.float64,
            "I32": np.int32,
            "I64": np.int64,
            "U8": np.uint8,
            "U16": np.uint16,
        }
        arr_np = np.frombuffer(buf, dtype=_np_map[dtype_str]).reshape(shape)
        return mx.array(arr_np)

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self._meta else default

    def keys(self) -> List[str]:
        return list(self._meta.keys())


def mx_to_np(arr: mx.array, dtype: Any = np.float32) -> np.ndarray:
    """Zero-copy MLX -> NumPy bridge (NEVER uses `.tolist()` Python-float heap bombs!)."""
    if dtype == np.int64:
        a = arr.astype(mx.int64)
        mx.eval(a)
        return np.array(np.asarray(a), dtype=np.int64, copy=True)
    if dtype == np.int32:
        a = arr.astype(mx.int32)
        mx.eval(a)
        return np.array(np.asarray(a), dtype=np.int32, copy=True)
    a = arr.astype(mx.float32)
    mx.eval(a)
    arr_np = np.asarray(a)
    return arr_np.astype(dtype, copy=False) if dtype != np.float32 else arr_np


def _is_float_mx(arr: mx.array) -> bool:
    return arr.dtype in (mx.bfloat16, mx.float16, mx.float32)


def _to_mx(arr: Any, dtype: Optional[mx.Dtype] = None) -> mx.array:
    if isinstance(arr, mx.array):
        return arr.astype(dtype) if dtype is not None else arr
    a = mx.array(arr)
    return a.astype(dtype) if dtype is not None else a


# ---------------------------------------------------------------------------
# 1. Exact Low-Rank Linear & Pure-BF16 Two-Factor Vocabulary
# ---------------------------------------------------------------------------

class ExactLowRankLinear(nn.Module):
    """Exact zero-SGD two-factor linear projection `y = B(A x)` (zero dense `.weight`)."""

    def __init__(self, B: mx.array, A: mx.array, bias: Optional[mx.array] = None) -> None:
        super().__init__()
        self.A = A  # [r, in]
        self.B = B  # [out, r]
        self.bias = bias
        self.out_features = int(B.shape[0])
        self.in_features = int(A.shape[1])
        self.rank = int(A.shape[0])
        assert int(B.shape[1]) == self.rank

    def __call__(self, x: mx.array) -> mx.array:
        h = x @ self.A.T
        y = h @ self.B.T
        if self.bias is not None:
            y = y + self.bias
        return y

    def param_count(self) -> int:
        n = int(self.A.size + self.B.size)
        if self.bias is not None:
            n += int(self.bias.size)
        return n


class ExactLowRankEmbedding(nn.Module):
    """Two-factor pure-BF16 token embedding `E ≈ V @ U^T` + vectorized bit-exact protected rows."""

    def __init__(
        self,
        V: mx.array,  # [vocab, r]
        U: mx.array,  # [D, r]
        exact_ids: Optional[mx.array] = None,   # [M_ex] int64/int32
        exact_rows: Optional[mx.array] = None,  # [M_ex, D]
    ) -> None:
        super().__init__()
        self.V = V
        self.U = U
        self.vocab_size = int(V.shape[0])
        self.rank = int(V.shape[1])
        self.embedding_dim = int(U.shape[0])
        assert int(U.shape[1]) == self.rank
        if exact_ids is not None and exact_rows is not None and int(exact_ids.size) > 0:
            self.has_exact = True
            self.exact_ids = exact_ids.astype(mx.int32)
            self.exact_rows = exact_rows
            lut_np = np.full((self.vocab_size,), -1, dtype=np.int32)
            ids_np = mx_to_np(self.exact_ids, np.int64)
            lut_np[ids_np] = np.arange(len(ids_np), dtype=np.int32)
            self._exact_lut = mx.array(lut_np)
        else:
            self.has_exact = False
            self.exact_ids = None
            self.exact_rows = None
            self._exact_lut = None

    def __call__(self, input_ids: mx.array) -> mx.array:
        ids = mx.clip(input_ids.astype(mx.int32), 0, self.vocab_size - 1)
        z = self.V[ids]  # [..., r]
        out = z @ self.U.T  # [..., D]
        if self.has_exact and self._exact_lut is not None and self.exact_rows is not None:
            slots = self._exact_lut[ids]
            mask = slots >= 0
            safe_slots = mx.maximum(slots, 0)
            ex = self.exact_rows[safe_slots].astype(out.dtype)
            out = mx.where(mask[..., None], ex, out)
        return out

    def param_count(self) -> int:
        n = int(self.V.size + self.U.size)
        if self.has_exact and self.exact_rows is not None:
            n += int(self.exact_rows.size)
        return n

    def export_tensors(self, prefix: str = "embed_tokens_lr") -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {f"{prefix}.V": self.V, f"{prefix}.U": self.U}
        if self.has_exact and self.exact_ids is not None and self.exact_rows is not None:
            out[f"{prefix}.exact_ids"] = self.exact_ids.astype(mx.int64)
            out[f"{prefix}.exact_rows"] = self.exact_rows
        return out


class ExactLowRankLMHead(nn.Module):
    """Two-factor pure-BF16 LM head `W_lm ≈ V @ U^T` + vectorized bit-exact protected logit rows."""

    def __init__(
        self,
        V: mx.array,  # [vocab, r]
        U: mx.array,  # [D, r]
        exact_ids: Optional[mx.array] = None,
        exact_rows: Optional[mx.array] = None,
    ) -> None:
        super().__init__()
        self.V = V
        self.U = U
        self.vocab_size = int(V.shape[0])
        self.rank = int(V.shape[1])
        self.hidden_size = int(U.shape[0])
        assert int(U.shape[1]) == self.rank
        if exact_ids is not None and exact_rows is not None and int(exact_ids.size) > 0:
            self.has_exact = True
            self.exact_ids = exact_ids.astype(mx.int32)
            self.exact_rows = exact_rows
        else:
            self.has_exact = False
            self.exact_ids = None
            self.exact_rows = None

    def __call__(self, h: mx.array) -> mx.array:
        hb = h.astype(self.U.dtype)
        z = hb @ self.U  # [..., r]
        logits = (z @ self.V.T).astype(mx.float32)  # [..., vocab]
        if self.has_exact and self.exact_ids is not None and self.exact_rows is not None:
            ex_logits = (hb @ self.exact_rows.T).astype(mx.float32)  # [..., M_ex]
            logits[..., self.exact_ids] = ex_logits
        return logits

    def param_count(self) -> int:
        n = int(self.V.size + self.U.size)
        if self.has_exact and self.exact_rows is not None:
            n += int(self.exact_rows.size)
        return n

    def export_tensors(self, prefix: str = "lm_head_lr") -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {f"{prefix}.V": self.V, f"{prefix}.U": self.U}
        if self.has_exact and self.exact_ids is not None and self.exact_rows is not None:
            out[f"{prefix}.exact_ids"] = self.exact_ids.astype(mx.int64)
            out[f"{prefix}.exact_rows"] = self.exact_rows
        return out


# ---------------------------------------------------------------------------
# 2. Core-BPE + Lossless 256-Byte Fallback Remapper & Compact Two-Factor Vocab
# ---------------------------------------------------------------------------

class LosslessByteFallbackRemapper:
    """
    Lossless UTF-8 token remapper: maps any original Qwen4 token ID into `[0..V_sub-1]`.
    Kept tokens include top-frequency Core-BPE + ALL special/control/tool/ASCII/digit tokens +
    ALL 256 single-byte tokens, guaranteeing 100.0% lossless round-trip on arbitrary UTF-8!
    """

    def __init__(
        self,
        keep_orig_ids: Sequence[int],
        byte_to_sub_id: Dict[int, int],
        orig_id_to_utf8_bytes: Dict[int, bytes],
        special_orig_ids: Sequence[int] = (),
    ) -> None:
        self.keep_orig_ids = [int(x) for x in keep_orig_ids]
        self.V_sub = len(self.keep_orig_ids)
        self.orig_to_sub = {oid: sid for sid, oid in enumerate(self.keep_orig_ids)}
        self.sub_to_orig = list(self.keep_orig_ids)
        self.byte_to_sub = {int(b): int(s) for b, s in byte_to_sub_id.items()}
        assert len(self.byte_to_sub) == 256, f"Must cover all 256 byte values, got {len(self.byte_to_sub)}"
        self.orig_id_to_bytes = dict(orig_id_to_utf8_bytes)
        self.special_set = set(int(x) for x in special_orig_ids)
        for sid in self.special_set:
            assert sid in self.orig_to_sub, f"Special token {sid} missing from keep_orig_ids!"
        # Build longest-match subword table over ALL kept non-special tokens (avoids single-byte shattering!)
        self.bytes_to_sub: Dict[bytes, int] = {}
        max_len = 1
        for sid, oid in enumerate(self.keep_orig_ids):
            if oid in self.special_set:
                continue
            raw_b = self.orig_id_to_bytes.get(oid)
            if raw_b and len(raw_b) >= 2 and raw_b not in self.bytes_to_sub:
                self.bytes_to_sub[raw_b] = sid
                if len(raw_b) > max_len:
                    max_len = len(raw_b)
        self._max_sub_bytes = max_len

    def encode_orig_ids_to_sub(self, orig_ids: Sequence[int]) -> List[int]:
        out: List[int] = []
        for oid in orig_ids:
            oi = int(oid)
            sub = self.orig_to_sub.get(oi)
            if sub is not None:
                out.append(sub)
            else:
                raw = self.orig_id_to_bytes[oi]
                i, n = 0, len(raw)
                while i < n:
                    matched: Optional[int] = None
                    hi = min(n, i + self._max_sub_bytes)
                    for j in range(hi, i + 1, -1):
                        sm = self.bytes_to_sub.get(raw[i:j])
                        if sm is not None:
                            matched = sm
                            i = j
                            break
                    if matched is not None:
                        out.append(matched)
                    else:
                        out.append(self.byte_to_sub[raw[i]])
                        i += 1
        return out

    def decode_sub_ids_to_orig(self, sub_ids: Sequence[int]) -> List[int]:
        return [self.sub_to_orig[int(s)] for s in sub_ids]


class CompactCoreBPEEmbedding(nn.Module):
    """Compact two-factor pure-BF16 embedding over `V_sub` tokens (e.g. `33K x 512 = 18M`!)."""

    def __init__(
        self,
        V: mx.array,            # [V_sub, r]
        U: mx.array,            # [D, r]
        sub_to_orig: mx.array,  # [V_sub] int64
        full_vocab_size: int = 248320,
        exact_sub_ids: Optional[mx.array] = None,
        exact_rows: Optional[mx.array] = None,
    ) -> None:
        super().__init__()
        self.V = V
        self.U = U
        self.sub_to_orig = sub_to_orig.astype(mx.int64)
        self.V_sub = int(V.shape[0])
        self.rank = int(V.shape[1])
        self.embedding_dim = int(U.shape[0])
        self.full_vocab_size = int(full_vocab_size)
        # Direct orig_id -> sub_id LUT for fast runtime lookup when caller passes orig IDs!
        o2s = np.full((self.full_vocab_size,), -1, dtype=np.int32)
        s2o_np = mx_to_np(self.sub_to_orig, np.int64)
        o2s[s2o_np] = np.arange(len(s2o_np), dtype=np.int32)
        self._orig_to_sub_lut = mx.array(o2s)
        if exact_sub_ids is not None and exact_rows is not None and int(exact_sub_ids.size) > 0:
            self.has_exact = True
            self.exact_sub_ids = exact_sub_ids.astype(mx.int32)
            self.exact_rows = exact_rows
            elut = np.full((self.V_sub,), -1, dtype=np.int32)
            eids_np = mx_to_np(self.exact_sub_ids, np.int64)
            elut[eids_np] = np.arange(len(eids_np), dtype=np.int32)
            self._exact_lut = mx.array(elut)
        else:
            self.has_exact = False
            self.exact_sub_ids = None
            self.exact_rows = None
            self._exact_lut = None

    def forward_sub_ids(self, sub_ids: mx.array) -> mx.array:
        sids = mx.clip(sub_ids.astype(mx.int32), 0, self.V_sub - 1)
        out = self.V[sids] @ self.U.T
        if self.has_exact and self._exact_lut is not None and self.exact_rows is not None:
            slots = self._exact_lut[sids]
            mask = slots >= 0
            ex = self.exact_rows[mx.maximum(slots, 0)].astype(out.dtype)
            out = mx.where(mask[..., None], ex, out)
        return out

    def __call__(self, ids: mx.array, already_sub_ids: bool = False) -> mx.array:
        if already_sub_ids:
            return self.forward_sub_ids(ids)
        sids = self._orig_to_sub_lut[mx.clip(ids.astype(mx.int32), 0, self.full_vocab_size - 1)]
        return self.forward_sub_ids(mx.maximum(sids, 0))

    def param_count(self) -> int:
        n = int(self.V.size + self.U.size)
        if self.has_exact and self.exact_rows is not None:
            n += int(self.exact_rows.size)
        return n

    def export_tensors(self, prefix: str = "embed_corebpe_lr") -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {
            f"{prefix}.V": self.V,
            f"{prefix}.U": self.U,
            f"{prefix}.sub_to_orig": self.sub_to_orig,
        }
        if self.has_exact and self.exact_sub_ids is not None and self.exact_rows is not None:
            out[f"{prefix}.exact_sub_ids"] = self.exact_sub_ids.astype(mx.int64)
            out[f"{prefix}.exact_rows"] = self.exact_rows
        return out


class CompactCoreBPELMHead(nn.Module):
    """Compact two-factor pure-BF16 LM head over `V_sub` tokens (decodes directly in `V_sub`!)."""

    def __init__(
        self,
        V: mx.array,            # [V_sub, r]
        U: mx.array,            # [D, r]
        sub_to_orig: mx.array,  # [V_sub] int64
        full_vocab_size: int = 248320,
        exact_sub_ids: Optional[mx.array] = None,
        exact_rows: Optional[mx.array] = None,
    ) -> None:
        super().__init__()
        self.V = V
        self.U = U
        self.sub_to_orig = sub_to_orig.astype(mx.int64)
        self.sub_to_orig_i32 = sub_to_orig.astype(mx.int32)
        self.V_sub = int(V.shape[0])
        self.rank = int(V.shape[1])
        self.hidden_size = int(U.shape[0])
        self.full_vocab_size = int(full_vocab_size)
        if exact_sub_ids is not None and exact_rows is not None and int(exact_sub_ids.size) > 0:
            self.has_exact = True
            self.exact_sub_ids = exact_sub_ids.astype(mx.int32)
            self.exact_rows = exact_rows
        else:
            self.has_exact = False
            self.exact_sub_ids = None
            self.exact_rows = None

    def forward_sub_logits(self, h: mx.array) -> mx.array:
        hb = h.astype(self.U.dtype)
        z = hb @ self.U
        logits = (z @ self.V.T).astype(mx.float32)  # [..., V_sub]
        if self.has_exact and self.exact_sub_ids is not None and self.exact_rows is not None:
            ex = (hb @ self.exact_rows.T).astype(mx.float32)
            logits[..., self.exact_sub_ids] = ex
        return logits

    def __call__(self, h: mx.array, scatter_full: bool = False) -> mx.array:
        sub_logits = self.forward_sub_logits(h)
        if not scatter_full:
            return sub_logits
        full = mx.full((*sub_logits.shape[:-1], self.full_vocab_size), -1e9, dtype=mx.float32)
        full[..., self.sub_to_orig_i32] = sub_logits
        return full

    def param_count(self) -> int:
        n = int(self.V.size + self.U.size)
        if self.has_exact and self.exact_rows is not None:
            n += int(self.exact_rows.size)
        return n

    def export_tensors(self, prefix: str = "lm_head_corebpe_lr") -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {
            f"{prefix}.V": self.V,
            f"{prefix}.U": self.U,
            f"{prefix}.sub_to_orig": self.sub_to_orig,
        }
        if self.has_exact and self.exact_sub_ids is not None and self.exact_rows is not None:
            out[f"{prefix}.exact_sub_ids"] = self.exact_sub_ids.astype(mx.int64)
            out[f"{prefix}.exact_rows"] = self.exact_rows
        return out


# ---------------------------------------------------------------------------
# 3. Core MoE / Nonlinear Operators (Zero GPU->CPU Sync, Strict f(0) == 0.0)
# ---------------------------------------------------------------------------

def _topk_router_fp32(x_flat: mx.array, router_w: mx.array, top_k: int) -> Tuple[mx.array, mx.array]:
    """Exact FP32 top-K softmax routing matching Qwen4 BF16MoEGPU."""
    rl = x_flat.astype(mx.float32) @ router_w.astype(mx.float32).T  # [N, E]
    E = int(rl.shape[-1])
    K = min(int(top_k), E)
    # Deterministic top-K indices via argpartition on -rl
    ti = mx.argpartition(-rl, kth=K - 1, axis=-1)[..., :K].astype(mx.uint32)  # [N, K]
    tv = mx.take_along_axis(rl, ti.astype(mx.int32), axis=-1)  # [N, K]
    tw = mx.softmax(tv, axis=-1)  # [N, K] fp32
    return ti, tw


class ZeroMoECoreOp(nn.Module):
    """Zero-parameter MoE placeholder (`f(x) == 0`)."""

    op_kind = "zero_moe"
    needs_router = False
    replaces_total_nl = False

    def __call__(self, x_flat: mx.array, router_w: Optional[mx.array] = None) -> mx.array:
        return mx.zeros_like(x_flat)

    def param_count(self) -> int:
        return 0

    def export_tensors(self, prefix: str) -> Dict[str, mx.array]:
        return {}


class W0OnlyCoreOp(nn.Module):
    """
    Pure low-rank linear transport `y = w0_B @ (w0_A @ x)` (0 experts, 0 router, `f(0) == 0.0`).
    Matches `c_rpm` with 0 kept experts for seamless cross-runtime compatibility!
    """

    op_kind = "c_rpm"
    needs_router = False
    replaces_total_nl = False

    def __init__(self, w0_A: mx.array, w0_B: mx.array, num_experts: int = 256, top_k: int = 8) -> None:
        super().__init__()
        self.w0_A = w0_A  # [r0, D]
        self.w0_B = w0_B  # [D, r0]
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)

    def __call__(self, x_flat: mx.array, router_w: Optional[mx.array] = None) -> mx.array:
        xb = x_flat.astype(self.w0_A.dtype)
        h0 = xb @ self.w0_A.T
        return (h0 @ self.w0_B.T).astype(x_flat.dtype)

    def param_count(self) -> int:
        return int(self.w0_A.size + self.w0_B.size)

    def export_tensors(self, prefix: str) -> Dict[str, mx.array]:
        return {
            f"{prefix}.w0_A": self.w0_A,
            f"{prefix}.w0_B": self.w0_B,
            f"{prefix}.meta_etopk": mx.array([self.num_experts, self.top_k], dtype=mx.int64),
        }


class PerExpertSVDMoEOp(nn.Module):
    """
    Fused Metal `mx.gather_mm` Private Per-Expert SVD MoE + Optional On-Policy Residual Skip `W_0`:
      - Keeps ALL `E=256` experts, ALL `C=512` SwiGLU neurons, and each expert's private directions.
      - Zero GPU->CPU syncs, exact FP32 top-K routing & accumulation, strict `f(0) == 0.0`!
    """

    op_kind = "per_expert_svd_moe"
    needs_router = True
    replaces_total_nl = False

    def __init__(
        self,
        gu_A: mx.array,  # [E, r_gu, D]
        gu_B: mx.array,  # [E, 2C, r_gu]
        dn_A: mx.array,  # [E, r_dn, C]
        dn_B: mx.array,  # [E, D, r_dn]
        top_k: int = 8,
        w0_A: Optional[mx.array] = None,  # [r0, D]
        w0_B: Optional[mx.array] = None,  # [D, r0]
    ) -> None:
        super().__init__()
        self.gu_A = gu_A
        self.gu_B = gu_B
        self.dn_A = dn_A
        self.dn_B = dn_B
        self.top_k = int(top_k)
        self.E = int(gu_A.shape[0])
        self.r_gu = int(gu_A.shape[1])
        self.D = int(gu_A.shape[2])
        self.C = int(dn_A.shape[2])
        self.r_dn = int(dn_A.shape[1])
        # Pre-transposed contiguous views for `mx.gather_mm` (not serialized twice!)
        self._gu_A_T = mx.swapaxes(gu_A, -1, -2)  # [E, D, r_gu]
        self._gu_B_T = mx.swapaxes(gu_B, -1, -2)  # [E, r_gu, 2C]
        self._dn_A_T = mx.swapaxes(dn_A, -1, -2)  # [E, C, r_dn]
        self._dn_B_T = mx.swapaxes(dn_B, -1, -2)  # [E, r_dn, D]
        if w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0:
            self.has_w0 = True
            self.w0_A = w0_A
            self.w0_B = w0_B
        else:
            self.has_w0 = False
            self.w0_A = None
            self.w0_B = None

    def __call__(self, x_flat: mx.array, router_w: Optional[mx.array] = None) -> mx.array:
        assert router_w is not None, "PerExpertSVDMoEOp requires router_w!"
        N = int(x_flat.shape[0])
        if N == 0:
            return x_flat
        out_dtype = x_flat.dtype
        ti, tw = _topk_router_fp32(x_flat, router_w, self.top_k)  # [N, K] uint32, [N, K] fp32
        xb = x_flat.astype(self.gu_A.dtype)

        # 4 fused Metal `gather_mm` ops — zero CPU sync!
        h1 = mx.gather_mm(xb[:, None, None, :], self._gu_A_T, rhs_indices=ti)  # [N, K, 1, r_gu]
        gu = mx.gather_mm(h1, self._gu_B_T, rhs_indices=ti)                    # [N, K, 1, 2C]
        g_part, u_part = mx.split(gu, 2, axis=-1)                              # [N, K, 1, C] each
        act = (nn.silu(g_part) * u_part).astype(self.dn_A.dtype)               # [N, K, 1, C]
        h2 = mx.gather_mm(act, self._dn_A_T, rhs_indices=ti)                   # [N, K, 1, r_dn]
        ye = mx.gather_mm(h2, self._dn_B_T, rhs_indices=ti).squeeze(2)         # [N, K, D]

        acc = mx.sum(ye.astype(mx.float32) * tw[..., None], axis=1)            # [N, D] fp32
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            h0 = xb.astype(self.w0_A.dtype) @ self.w0_A.T
            acc = acc + (h0 @ self.w0_B.T).astype(mx.float32)
        return acc.astype(out_dtype)

    def param_count(self) -> int:
        n = int(self.gu_A.size + self.gu_B.size + self.dn_A.size + self.dn_B.size)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            n += int(self.w0_A.size + self.w0_B.size)
        return n

    def export_tensors(self, prefix: str) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {
            f"{prefix}.gu_A": self.gu_A,
            f"{prefix}.gu_B": self.gu_B,
            f"{prefix}.dn_A": self.dn_A,
            f"{prefix}.dn_B": self.dn_B,
        }
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            out[f"{prefix}.w0_A"] = self.w0_A
            out[f"{prefix}.w0_B"] = self.w0_B
        return out


class ClusteredSubspaceMoEOp(nn.Module):
    """
    Prototype-2 Breakthrough Operator — Clustered-Subspace Shared-Basis MoE (`clustered_subspace_moe`):
      - Groups the `E=256` experts into `B` clusters (e.g. `B=16` or `32`), each with a private
        orthonormal input/output subspace `(p_in [B, r_in, D], p_out [B, D, r_out])`.
      - Inside cluster `b = cluster_id[e]`, expert `e` operates purely in compact latent space:
          `c_gu_A [E, r_gu, r_in]`, `c_gu_B [E, 2C, r_gu]`, `c_dn_A [E, r_dn, C]`, `c_dn_B [E, r_out, r_dn]`.
      - Eliminates 256x redundant `[r, 2048]` basis storage while preserving local private expert geometry!
      - 100% `mx.gather_mm`, zero CPU syncs, strict `f(0) == 0.0`, exact FP32 routing & reduction!
    """

    op_kind = "clustered_subspace_moe"
    needs_router = True
    replaces_total_nl = False

    def __init__(
        self,
        p_in: mx.array,        # [B, r_in, D]
        p_out: mx.array,       # [B, D, r_out]
        cluster_id: mx.array,  # [E] int32/int64 in [0..B-1]
        c_gu_A: mx.array,      # [E, r_gu, r_in]
        c_gu_B: mx.array,      # [E, 2C, r_gu]
        c_dn_A: mx.array,      # [E, r_dn, C]
        c_dn_B: mx.array,      # [E, r_out, r_dn]
        top_k: int = 8,
        w0_A: Optional[mx.array] = None,
        w0_B: Optional[mx.array] = None,
    ) -> None:
        super().__init__()
        self.p_in = p_in
        self.p_out = p_out
        self.cluster_id = cluster_id.astype(mx.uint32)
        self.c_gu_A = c_gu_A
        self.c_gu_B = c_gu_B
        self.c_dn_A = c_dn_A
        self.c_dn_B = c_dn_B
        self.top_k = int(top_k)
        self.B_clusters = int(p_in.shape[0])
        self.r_in = int(p_in.shape[1])
        self.D = int(p_in.shape[2])
        self.r_out = int(p_out.shape[2])
        self.E = int(c_gu_A.shape[0])
        self._p_in_T = mx.swapaxes(p_in, -1, -2)      # [B, D, r_in]
        self._p_out_T = mx.swapaxes(p_out, -1, -2)    # [B, r_out, D]
        self._c_gu_A_T = mx.swapaxes(c_gu_A, -1, -2)  # [E, r_in, r_gu]
        self._c_gu_B_T = mx.swapaxes(c_gu_B, -1, -2)  # [E, r_gu, 2C]
        self._c_dn_A_T = mx.swapaxes(c_dn_A, -1, -2)  # [E, C, r_dn]
        self._c_dn_B_T = mx.swapaxes(c_dn_B, -1, -2)  # [E, r_dn, r_out]
        if w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0:
            self.has_w0 = True
            self.w0_A = w0_A
            self.w0_B = w0_B
        else:
            self.has_w0 = False
            self.w0_A = None
            self.w0_B = None

    def __call__(self, x_flat: mx.array, router_w: Optional[mx.array] = None) -> mx.array:
        assert router_w is not None, "ClusteredSubspaceMoEOp requires router_w!"
        N = int(x_flat.shape[0])
        if N == 0:
            return x_flat
        out_dtype = x_flat.dtype
        ti, tw = _topk_router_fp32(x_flat, router_w, self.top_k)  # [N, K]
        ci = self.cluster_id[ti.astype(mx.int32)]                 # [N, K] uint32
        xb = x_flat.astype(self.p_in.dtype)

        x_lat = mx.gather_mm(xb[:, None, None, :], self._p_in_T, rhs_indices=ci)  # [N, K, 1, r_in]
        h1 = mx.gather_mm(x_lat, self._c_gu_A_T, rhs_indices=ti)                  # [N, K, 1, r_gu]
        gu = mx.gather_mm(h1, self._c_gu_B_T, rhs_indices=ti)                     # [N, K, 1, 2C]
        g_part, u_part = mx.split(gu, 2, axis=-1)
        act = (nn.silu(g_part) * u_part).astype(self.c_dn_A.dtype)
        h2 = mx.gather_mm(act, self._c_dn_A_T, rhs_indices=ti)                    # [N, K, 1, r_dn]
        y_lat = mx.gather_mm(h2, self._c_dn_B_T, rhs_indices=ti)                  # [N, K, 1, r_out]
        ye = mx.gather_mm(y_lat, self._p_out_T, rhs_indices=ci).squeeze(2)        # [N, K, D]

        acc = mx.sum(ye.astype(mx.float32) * tw[..., None], axis=1)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            h0 = xb.astype(self.w0_A.dtype) @ self.w0_A.T
            acc = acc + (h0 @ self.w0_B.T).astype(mx.float32)
        return acc.astype(out_dtype)

    def param_count(self) -> int:
        n = int(
            self.p_in.size
            + self.p_out.size
            + self.c_gu_A.size
            + self.c_gu_B.size
            + self.c_dn_A.size
            + self.c_dn_B.size
        )
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            n += int(self.w0_A.size + self.w0_B.size)
        return n

    def export_tensors(self, prefix: str) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {
            f"{prefix}.p_in": self.p_in,
            f"{prefix}.p_out": self.p_out,
            f"{prefix}.cluster_id": self.cluster_id.astype(mx.int64),
            f"{prefix}.c_gu_A": self.c_gu_A,
            f"{prefix}.c_gu_B": self.c_gu_B,
            f"{prefix}.c_dn_A": self.c_dn_A,
            f"{prefix}.c_dn_B": self.c_dn_B,
        }
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            out[f"{prefix}.w0_A"] = self.w0_A
            out[f"{prefix}.w0_B"] = self.w0_B
        return out


class CChartSwiOp(nn.Module):
    """
    Strict Opaque-Block `C-ChartSwi` (replaces total NL = shared + MoE, `0` experts, `0` router):
      - Strictly degree-1 homogeneous (`f(alpha x) == alpha f(x)`), `f(0) == 0.0`, zero `NaN`!
    """

    op_kind = "c_chart_swi"
    needs_router = False
    replaces_total_nl = True

    def __init__(
        self,
        p_in: mx.array,       # [r_in, D]
        p_out: mx.array,      # [D, r_out]
        centroids: mx.array,  # [G, r_in]
        w_lin: mx.array,      # [G, r_out, r_in]
        w_gate: mx.array,     # [G, H_c, r_in]
        w_up: mx.array,       # [G, H_c, r_in]
        w_down: mx.array,     # [G, r_out, H_c]
        tau: float = 4.0,
        w0_A: Optional[mx.array] = None,
        w0_B: Optional[mx.array] = None,
    ) -> None:
        super().__init__()
        self.p_in = p_in
        self.p_out = p_out
        self.centroids = centroids
        self.w_lin = w_lin
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down
        self.tau = float(tau)
        self.G = int(centroids.shape[0])
        if w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0:
            self.has_w0 = True
            self.w0_A = w0_A
            self.w0_B = w0_B
        else:
            self.has_w0 = False
            self.w0_A = None
            self.w0_B = None

    def __call__(self, x_flat: mx.array, router_w: Optional[mx.array] = None) -> mx.array:
        N = int(x_flat.shape[0])
        if N == 0:
            return x_flat
        out_dtype = x_flat.dtype
        xb = x_flat.astype(self.p_in.dtype)
        x_lat = (xb @ self.p_in.T).astype(mx.float32)  # [N, r_in]
        s = mx.sqrt(mx.sum(x_lat * x_lat, axis=-1, keepdims=True))  # [N, 1]
        nonzero = s > 1e-12
        s_safe = mx.where(nonzero, s, mx.ones_like(s))
        u = mx.where(nonzero, x_lat / s_safe, mx.zeros_like(x_lat))  # [N, r_in]

        w_chart = mx.softmax((u @ self.centroids.astype(mx.float32).T) * self.tau, axis=-1)  # [N, G]
        ub = u.astype(self.w_gate.dtype)
        xlb = x_lat.astype(self.w_lin.dtype)

        # Vectorized across all G charts: [G, N, ...]
        g_all = mx.matmul(ub[None, :, :], mx.swapaxes(self.w_gate, -1, -2))  # [G, N, H_c]
        u_all = mx.matmul(ub[None, :, :], mx.swapaxes(self.w_up, -1, -2))    # [G, N, H_c]
        z_all = (nn.silu(g_all) * u_all).astype(self.w_down.dtype)           # [G, N, H_c]
        nl_all = mx.matmul(z_all, mx.swapaxes(self.w_down, -1, -2)).astype(mx.float32) * s[None, :, :]
        lin_all = mx.matmul(xlb[None, :, :], mx.swapaxes(self.w_lin, -1, -2)).astype(mx.float32)
        y_all = lin_all + nl_all  # [G, N, r_out]
        y_lat = mx.sum(y_all * w_chart.T[:, :, None], axis=0)  # [N, r_out]
        y_lat = mx.where(nonzero, y_lat, mx.zeros_like(y_lat))
        acc = (y_lat.astype(self.p_out.dtype) @ self.p_out.T).astype(mx.float32)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            h0 = xb.astype(self.w0_A.dtype) @ self.w0_A.T
            acc = acc + (h0 @ self.w0_B.T).astype(mx.float32)
        acc = mx.where(nonzero, acc, mx.zeros_like(acc))
        return acc.astype(out_dtype)

    def param_count(self) -> int:
        n = int(
            self.p_in.size + self.p_out.size + self.centroids.size
            + self.w_lin.size + self.w_gate.size + self.w_up.size + self.w_down.size
        )
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            n += int(self.w0_A.size + self.w0_B.size)
        return n

    def export_tensors(self, prefix: str) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {
            f"{prefix}.p_in": self.p_in,
            f"{prefix}.p_out": self.p_out,
            f"{prefix}.centroids": self.centroids,
            f"{prefix}.w_lin": self.w_lin,
            f"{prefix}.w_gate": self.w_gate,
            f"{prefix}.w_up": self.w_up,
            f"{prefix}.w_down": self.w_down,
            f"{prefix}.meta_tau": mx.array([self.tau], dtype=mx.float32),
        }
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            out[f"{prefix}.w0_A"] = self.w0_A
            out[f"{prefix}.w0_B"] = self.w0_B
        return out


class BandSharedSubspaceNLOp(nn.Module):
    """Band-shared orthonormal `(p_in, p_out)` + degree-1 homogeneous SwiGLU + optional `W_0`."""

    op_kind = "band_shared_nl"
    needs_router = False
    replaces_total_nl = True

    def __init__(
        self,
        p_in: mx.array,
        p_out: mx.array,
        w_lin: mx.array,
        w_gate: mx.array,
        w_up: mx.array,
        w_down: mx.array,
        w0_A: Optional[mx.array] = None,
        w0_B: Optional[mx.array] = None,
        band_key: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.p_in = p_in
        self.p_out = p_out
        self.w_lin = w_lin
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down
        self.band_key = str(band_key) if band_key else None
        if w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0:
            self.has_w0 = True
            self.w0_A = w0_A
            self.w0_B = w0_B
        else:
            self.has_w0 = False
            self.w0_A = None
            self.w0_B = None

    def __call__(self, x_flat: mx.array, router_w: Optional[mx.array] = None) -> mx.array:
        N = int(x_flat.shape[0])
        if N == 0:
            return x_flat
        out_dtype = x_flat.dtype
        xb = x_flat.astype(self.p_in.dtype)
        x_lat = (xb @ self.p_in.T).astype(mx.float32)
        s = mx.sqrt(mx.sum(x_lat * x_lat, axis=-1, keepdims=True))
        nonzero = s > 1e-12
        s_safe = mx.where(nonzero, s, mx.ones_like(s))
        u = mx.where(nonzero, x_lat / s_safe, mx.zeros_like(x_lat))

        y_lat = (x_lat.astype(self.w_lin.dtype) @ self.w_lin.T).astype(mx.float32)
        if int(self.w_gate.shape[0]) > 0:
            ub = u.astype(self.w_gate.dtype)
            z = (nn.silu(ub @ self.w_gate.T) * (ub @ self.w_up.T)).astype(self.w_down.dtype)
            y_lat = y_lat + (z @ self.w_down.T).astype(mx.float32) * s
        y_lat = mx.where(nonzero, y_lat, mx.zeros_like(y_lat))
        acc = (y_lat.astype(self.p_out.dtype) @ self.p_out.T).astype(mx.float32)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            h0 = xb.astype(self.w0_A.dtype) @ self.w0_A.T
            acc = acc + (h0 @ self.w0_B.T).astype(mx.float32)
        acc = mx.where(nonzero, acc, mx.zeros_like(acc))
        return acc.astype(out_dtype)

    def param_count(self) -> int:
        n = int(self.w_lin.size + self.w_gate.size + self.w_up.size + self.w_down.size)
        if not self.band_key:
            n += int(self.p_in.size + self.p_out.size)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            n += int(self.w0_A.size + self.w0_B.size)
        return n

    def export_tensors(self, prefix: str) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {
            f"{prefix}.w_lin": self.w_lin,
            f"{prefix}.w_gate": self.w_gate,
            f"{prefix}.w_up": self.w_up,
            f"{prefix}.w_down": self.w_down,
        }
        if self.band_key:
            out[f"core_ops.bands.{self.band_key}.p_in"] = self.p_in
            out[f"core_ops.bands.{self.band_key}.p_out"] = self.p_out
        else:
            out[f"{prefix}.p_in"] = self.p_in
            out[f"{prefix}.p_out"] = self.p_out
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            out[f"{prefix}.w0_A"] = self.w0_A
            out[f"{prefix}.w0_B"] = self.w0_B
        return out


class CompactCoreBPERawEmbedding(nn.Module):
    """Exact 0%-error pure-BF16 embedding table over `V_sub` Core-BPE + 256-byte tokens (`33K x 2048 = 67M`!)."""

    def __init__(self, weight: mx.array, sub_to_orig: mx.array, full_vocab_size: int = 248320) -> None:
        super().__init__()
        self.weight = weight  # [V_sub, D]
        self.sub_to_orig = sub_to_orig.astype(mx.int64)
        self.V_sub = int(weight.shape[0])
        self.embedding_dim = int(weight.shape[1])
        self.full_vocab_size = int(full_vocab_size)
        o2s = np.full((self.full_vocab_size,), -1, dtype=np.int32)
        s2o_np = mx_to_np(self.sub_to_orig, np.int64)
        o2s[s2o_np] = np.arange(len(s2o_np), dtype=np.int32)
        self._orig_to_sub_lut = mx.array(o2s)

    def forward_sub_ids(self, sub_ids: mx.array) -> mx.array:
        return self.weight[mx.clip(sub_ids.astype(mx.int32), 0, self.V_sub - 1)]

    def __call__(self, ids: mx.array, already_sub_ids: bool = False) -> mx.array:
        if already_sub_ids:
            return self.forward_sub_ids(ids)
        sids = self._orig_to_sub_lut[mx.clip(ids.astype(mx.int32), 0, self.full_vocab_size - 1)]
        return self.forward_sub_ids(mx.maximum(sids, 0))

    def param_count(self) -> int:
        return int(self.weight.size)

    def export_tensors(self, prefix: str = "embed_corebpe_raw") -> Dict[str, mx.array]:
        return {f"{prefix}.weight": self.weight, f"{prefix}.sub_to_orig": self.sub_to_orig}


class CompactCoreBPERawLMHead(nn.Module):
    """Exact 0%-error pure-BF16 LM head over `V_sub` Core-BPE + 256-byte tokens (`33K x 2048 = 67M`!)."""

    def __init__(self, weight: mx.array, sub_to_orig: mx.array, full_vocab_size: int = 248320) -> None:
        super().__init__()
        self.weight = weight  # [V_sub, D]
        self.sub_to_orig = sub_to_orig.astype(mx.int64)
        self.sub_to_orig_i32 = sub_to_orig.astype(mx.int32)
        self.V_sub = int(weight.shape[0])
        self.hidden_size = int(weight.shape[1])
        self.full_vocab_size = int(full_vocab_size)

    def forward_sub_logits(self, h: mx.array) -> mx.array:
        return (h.astype(self.weight.dtype) @ self.weight.T).astype(mx.float32)

    def __call__(self, h: mx.array, scatter_full: bool = False) -> mx.array:
        sub_logits = self.forward_sub_logits(h)
        if not scatter_full:
            return sub_logits
        full = mx.full((*sub_logits.shape[:-1], self.full_vocab_size), -1e9, dtype=mx.float32)
        full[..., self.sub_to_orig_i32] = sub_logits
        return full

    def param_count(self) -> int:
        return int(self.weight.size)

    def export_tensors(self, prefix: str = "lm_head_corebpe_raw") -> Dict[str, mx.array]:
        return {f"{prefix}.weight": self.weight, f"{prefix}.sub_to_orig": self.sub_to_orig}


class CoopPrunedMoEOp(nn.Module):
    """
    Blazing 2-kernel Metal `mx.gather_mm` Native-Door Cooperative Pruned MoE + Optional `W_0`:
    `y(x) = sum_{k=1..8} w_k W_down[e_k] (SiLU(W_gate[e_k] x) * W_up[e_k] x) + w0_B (w0_A x)`
    """

    op_kind = "coop_pruned_moe"
    needs_router = True
    replaces_total_nl = False

    def __init__(
        self,
        gate_up: mx.array,  # [E, 2*C_k, D]
        down: mx.array,     # [E, D, C_k]
        top_k: int = 8,
        w0_A: Optional[mx.array] = None,
        w0_B: Optional[mx.array] = None,
    ) -> None:
        super().__init__()
        self.gate_up = gate_up
        self.down = down
        self.top_k = int(top_k)
        self._gu_T = mx.swapaxes(gate_up, -1, -2)  # [E, D, 2*C_k]
        self._dn_T = mx.swapaxes(down, -1, -2)     # [E, C_k, D]
        self.has_w0 = (w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0)
        self.w0_A = w0_A if self.has_w0 else None
        self.w0_B = w0_B if self.has_w0 else None

    def __call__(self, x_flat: mx.array, router_w: Optional[mx.array] = None) -> mx.array:
        assert router_w is not None, "CoopPrunedMoEOp requires router_w!"
        if int(x_flat.shape[0]) == 0:
            return x_flat
        out_dtype = x_flat.dtype
        ti, tw = _topk_router_fp32(x_flat, router_w, self.top_k)
        xb = x_flat.astype(self.gate_up.dtype)
        gu = mx.gather_mm(xb[:, None, None, :], self._gu_T, rhs_indices=ti)
        g_part, u_part = mx.split(gu, 2, axis=-1)
        act = (nn.silu(g_part.astype(mx.float32)) * u_part.astype(mx.float32)).astype(self.down.dtype)
        ye = mx.gather_mm(act, self._dn_T, rhs_indices=ti).squeeze(2)
        acc = mx.sum(ye.astype(mx.float32) * tw[..., None], axis=1)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            h0 = xb.astype(self.w0_A.dtype) @ self.w0_A.T
            acc = acc + (h0 @ self.w0_B.T).astype(mx.float32)
        return acc.astype(out_dtype)

    def param_count(self) -> int:
        n = int(self.gate_up.size + self.down.size)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            n += int(self.w0_A.size + self.w0_B.size)
        return n

    def export_tensors(self, prefix: str) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {f"{prefix}.gate_up": self.gate_up, f"{prefix}.down": self.down}
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            out[f"{prefix}.w0_A"] = self.w0_A
            out[f"{prefix}.w0_B"] = self.w0_B
        return out


class DenseSwiGLUBankOp(nn.Module):
    """Zero-Expert, Zero-Router Pure-BF16 Dense SwiGLU + Optional `W_0` (`100+ tok/s` on Apple M5!)."""

    op_kind = "dense_swiglu_bank"
    needs_router = False
    replaces_total_nl = False

    def __init__(
        self,
        w_gate: mx.array,  # [F, D]
        w_up: mx.array,    # [F, D]
        w_down: mx.array,  # [D, F]
        w0_A: Optional[mx.array] = None,
        w0_B: Optional[mx.array] = None,
    ) -> None:
        super().__init__()
        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down
        self.has_w0 = (w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0)
        self.w0_A = w0_A if self.has_w0 else None
        self.w0_B = w0_B if self.has_w0 else None

    def __call__(self, x_flat: mx.array, router_w: Optional[mx.array] = None) -> mx.array:
        if int(x_flat.shape[0]) == 0:
            return x_flat
        xb = x_flat.astype(self.w_gate.dtype)
        act = (nn.silu((xb @ self.w_gate.T).astype(mx.float32)) * (xb @ self.w_up.T).astype(mx.float32)).astype(self.w_down.dtype)
        acc = (act @ self.w_down.T).astype(mx.float32)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            h0 = xb.astype(self.w0_A.dtype) @ self.w0_A.T
            acc = acc + (h0 @ self.w0_B.T).astype(mx.float32)
        return acc.astype(x_flat.dtype)

    def param_count(self) -> int:
        n = int(self.w_gate.size + self.w_up.size + self.w_down.size)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            n += int(self.w0_A.size + self.w0_B.size)
        return n

    def export_tensors(self, prefix: str) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {
            f"{prefix}.w_gate": self.w_gate,
            f"{prefix}.w_up": self.w_up,
            f"{prefix}.w_down": self.w_down,
        }
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            out[f"{prefix}.w0_A"] = self.w0_A
            out[f"{prefix}.w0_B"] = self.w0_B
        return out


class DirectClusterCoreMoEOp(nn.Module):
    """Astra's Direct Cluster-Shared Latent Core (`B` cluster bases, `E` direct latent cores + optional `W_0`)."""

    op_kind = "direct_cluster_core_moe"
    needs_router = True
    replaces_total_nl = False

    def __init__(
        self,
        p_in: mx.array,            # [B, rg, D]
        p_out: mx.array,           # [B, D, rd]
        expert_cluster: mx.array,  # [E] int64/uint32
        c_gu: mx.array,            # [E, 2C, rg]
        c_dn: mx.array,            # [E, rd, C]
        top_k: int = 8,
        w0_A: Optional[mx.array] = None,
        w0_B: Optional[mx.array] = None,
    ) -> None:
        super().__init__()
        self.p_in = p_in
        self.p_out = p_out
        self.expert_cluster = expert_cluster.astype(mx.uint32)
        self.c_gu = c_gu
        self.c_dn = c_dn
        self.top_k = int(top_k)
        self._p_in_T = mx.swapaxes(p_in, -1, -2)
        self._p_out_T = mx.swapaxes(p_out, -1, -2)
        self._c_gu_T = mx.swapaxes(c_gu, -1, -2)
        self._c_dn_T = mx.swapaxes(c_dn, -1, -2)
        self.has_w0 = (w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0)
        self.w0_A = w0_A if self.has_w0 else None
        self.w0_B = w0_B if self.has_w0 else None

    def __call__(self, x_flat: mx.array, router_w: Optional[mx.array] = None) -> mx.array:
        assert router_w is not None, "DirectClusterCoreMoEOp requires router_w!"
        if int(x_flat.shape[0]) == 0:
            return x_flat
        out_dtype = x_flat.dtype
        ti, tw = _topk_router_fp32(x_flat, router_w, self.top_k)
        ci = self.expert_cluster[ti.astype(mx.int32)]
        xb = x_flat.astype(self.p_in.dtype)
        z = mx.gather_mm(xb[:, None, None, :], self._p_in_T, rhs_indices=ci)
        gu = mx.gather_mm(z, self._c_gu_T, rhs_indices=ti)
        g_part, u_part = mx.split(gu, 2, axis=-1)
        act = (nn.silu(g_part) * u_part).astype(self.c_dn.dtype)
        yl = mx.gather_mm(act, self._c_dn_T, rhs_indices=ti)
        ye = mx.gather_mm(yl, self._p_out_T, rhs_indices=ci).squeeze(2)
        acc = mx.sum(ye.astype(mx.float32) * tw[..., None], axis=1)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            h0 = xb.astype(self.w0_A.dtype) @ self.w0_A.T
            acc = acc + (h0 @ self.w0_B.T).astype(mx.float32)
        return acc.astype(out_dtype)

    def param_count(self) -> int:
        n = int(self.p_in.size + self.p_out.size + self.c_gu.size + self.c_dn.size)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            n += int(self.w0_A.size + self.w0_B.size)
        return n

    def export_tensors(self, prefix: str) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {
            f"{prefix}.p_in": self.p_in,
            f"{prefix}.p_out": self.p_out,
            f"{prefix}.expert_cluster": self.expert_cluster.astype(mx.int64),
            f"{prefix}.c_gu": self.c_gu,
            f"{prefix}.c_dn": self.c_dn,
        }
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            out[f"{prefix}.w0_A"] = self.w0_A
            out[f"{prefix}.w0_B"] = self.w0_B
        return out


class HybridDenseRoutedMoEOp(nn.Module):
    """
    Universal-Dense (`F_sh` global SwiGLU doors) + Native-Door Routed (`E_eff x C_k` gather_mm) + Optional `W_0`:
    Blazing Metal execution on Apple M5 (`3` dense matmuls + `2` gather_mm ops, zero CPU sync!).
    """

    op_kind = "hybrid_dense_routed_moe"
    needs_router = True
    replaces_total_nl = False

    def __init__(
        self,
        gate_up: mx.array,  # [E_eff, 2*C_k, D]
        down: mx.array,     # [E_eff, D, C_k]
        sh_gate: mx.array,  # [F_sh, D]
        sh_up: mx.array,    # [F_sh, D]
        sh_down: mx.array,  # [D, F_sh]
        top_k: int = 8,
        w0_A: Optional[mx.array] = None,
        w0_B: Optional[mx.array] = None,
        orig_to_local: Optional[mx.array] = None,  # Optional [256] int32 for Full-256 A2 unrenormalized routing!
    ) -> None:
        super().__init__()
        self.gate_up = gate_up
        self.down = down
        self.sh_gate = sh_gate
        self.sh_up = sh_up
        self.sh_down = sh_down
        self.top_k = int(top_k) if orig_to_local is not None else min(int(top_k), int(gate_up.shape[0]))
        self._gu_T = mx.swapaxes(gate_up, -1, -2)
        self._dn_T = mx.swapaxes(down, -1, -2)
        self.has_w0 = (w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0)
        self.w0_A = w0_A if self.has_w0 else None
        self.w0_B = w0_B if self.has_w0 else None
        self.orig_to_local = orig_to_local.astype(mx.int32) if orig_to_local is not None else None

    def __call__(self, x_flat: mx.array, router_w: Optional[mx.array] = None) -> mx.array:
        assert router_w is not None, "HybridDenseRoutedMoEOp requires router_w!"
        if int(x_flat.shape[0]) == 0:
            return x_flat
        out_dtype = x_flat.dtype
        ti, tw = _topk_router_fp32(x_flat, router_w, self.top_k)
        if self.orig_to_local is not None:
            loc = self.orig_to_local[ti.astype(mx.int32)]
            surv = loc >= 0
            ti_eff = mx.where(surv, loc, 0).astype(mx.uint32)
            tw_eff = mx.where(surv, tw, 0.0)
        else:
            ti_eff, tw_eff = ti, tw
        xb = x_flat.astype(self.gate_up.dtype)
        gu = mx.gather_mm(xb[:, None, None, :], self._gu_T, rhs_indices=ti_eff)
        g_part, u_part = mx.split(gu, 2, axis=-1)
        act = (nn.silu(g_part.astype(mx.float32)) * u_part.astype(mx.float32)).astype(self.down.dtype)
        ye = mx.gather_mm(act, self._dn_T, rhs_indices=ti_eff).squeeze(2)
        acc = mx.sum(ye.astype(mx.float32) * tw_eff[..., None], axis=1)

        d_act = (nn.silu((xb @ self.sh_gate.T).astype(mx.float32)) * (xb @ self.sh_up.T).astype(mx.float32)).astype(self.sh_down.dtype)
        acc = acc + (d_act @ self.sh_down.T).astype(mx.float32)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            h0 = xb.astype(self.w0_A.dtype) @ self.w0_A.T
            acc = acc + (h0 @ self.w0_B.T).astype(mx.float32)
        return acc.astype(out_dtype)

    def param_count(self) -> int:
        n = int(self.gate_up.size + self.down.size + self.sh_gate.size + self.sh_up.size + self.sh_down.size)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            n += int(self.w0_A.size + self.w0_B.size)
        return n

    def export_tensors(self, prefix: str) -> Dict[str, mx.array]:
        out: Dict[str, mx.array] = {
            f"{prefix}.gate_up": self.gate_up,
            f"{prefix}.down": self.down,
            f"{prefix}.sh_gate": self.sh_gate,
            f"{prefix}.sh_up": self.sh_up,
            f"{prefix}.sh_down": self.sh_down,
        }
        if self.orig_to_local is not None:
            out[f"{prefix}.orig_to_local"] = self.orig_to_local.astype(mx.int32)
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            out[f"{prefix}.w0_A"] = self.w0_A
            out[f"{prefix}.w0_B"] = self.w0_B
        return out


# ---------------------------------------------------------------------------
# 4. Strictly Read-Only Offline Local Quarry Layer Dequantizer (NEVER Exported!)
# ---------------------------------------------------------------------------

def dequantize_quarry_layer_mlx(
    quarry_path: Path,
    pafc_dual_cfg: Optional[Dict[str, Any]] = None,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> Tuple[mx.array, mx.array]:
    """
    Strictly READ-ONLY local offline proxy helper: dequantizes ONE layer of `teacher_quarry_nf4`
    (`quarry_Lxx.safetensors`, 408 MB) into `(gate_up [256, 1024, 2048], down [256, 2048, 512])`
    on Apple M5 MLX (`< 0.3s/layer`), optionally applying an exact Pillar-1 PAFC dual-gain fold:
        w_i' = g_{i,H} * H(H^T w_i) + g_{i,P} * (I - H H^T) w_i
    NEVER exported into any standalone checkpoint!
    """
    raw = mx.load(str(quarry_path))
    lut = mx.array(NF4_LEVELS_NP, dtype=mx.float32)
    gs = int(raw["group_size"].item()) if "group_size" in raw else 64

    def _deq(packed: mx.array, scales: mx.array) -> mx.array:
        # packed: [..., D//2] uint8 -> lo nibble even, hi nibble odd
        lo = (packed & 0x0F).astype(mx.int32)
        hi = ((packed >> 4) & 0x0F).astype(mx.int32)
        q = mx.stack([lo, hi], axis=-1).reshape(*packed.shape[:-1], -1)  # [..., D]
        vals = lut[q]  # [..., D] fp32
        n_groups = vals.shape[-1] // gs
        vals = vals.reshape(*vals.shape[:-1], n_groups, gs) * scales.astype(mx.float32)[..., None]
        return vals.reshape(*packed.shape[:-1], -1)

    gu = _deq(raw["gate_up_packed"], raw["gate_up_scales"]).astype(out_dtype)  # [256, 1024, 2048]
    dn = _deq(raw["down_packed"], raw["down_scales"])  # [256, 2048, 512] fp32

    if pafc_dual_cfg is not None:
        # Apply exact PAFC dual-gain fold on `down_proj` columns [256, 2048, 512] -> [2048, 131072]
        E, D, C = int(dn.shape[0]), int(dn.shape[1]), int(dn.shape[2])
        W = mx.transpose(dn, (1, 0, 2)).reshape(D, E * C)  # [D, E*C] fp32
        H = _to_mx(pafc_dual_cfg["H"], mx.float32)         # [D, k]
        g_P = _to_mx(pafc_dual_cfg["g_P"], mx.float32)     # [E*C]
        g_H = _to_mx(pafc_dual_cfg["g_H"], mx.float32)     # [E*C]
        W_H = H @ (H.T @ W) if int(H.shape[1]) > 0 else mx.zeros_like(W)
        W_P = W - W_H
        W_new = W_H * g_H[None, :] + W_P * g_P[None, :]
        dn = mx.transpose(W_new.reshape(D, E, C), (1, 0, 2))

    return gu, dn.astype(out_dtype)


def eval_dense_moe_layer_mlx(
    x_flat: mx.array,   # [N, D]
    router_w: mx.array, # [E, D]
    gu_w: mx.array,     # [E, 2C, D]
    dn_w: mx.array,     # [E, D, C]
    top_k: int = 8,
) -> mx.array:
    """Exact top-K SwiGLU MoE forward using fused Metal `mx.gather_mm` (used for offline teacher ref)."""
    ti, tw = _topk_router_fp32(x_flat, router_w, top_k)
    xb = x_flat.astype(gu_w.dtype)
    gu = mx.gather_mm(xb[:, None, None, :], mx.swapaxes(gu_w, -1, -2), rhs_indices=ti)  # [N, K, 1, 2C]
    g_part, u_part = mx.split(gu, 2, axis=-1)
    act = (nn.silu(g_part) * u_part).astype(dn_w.dtype)
    ye = mx.gather_mm(act, mx.swapaxes(dn_w, -1, -2), rhs_indices=ti).squeeze(2)  # [N, K, D]
    return mx.sum(ye.astype(mx.float32) * tw[..., None], axis=1).astype(x_flat.dtype)
