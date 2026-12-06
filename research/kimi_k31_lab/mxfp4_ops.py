#!/usr/bin/env python3
"""Exact deterministic MXFP4 (`compressed-tensors` mxfp4-pack-quantized) unpacker.

Format verified directly from `moonshotai/Kimi-K3.1-Pro` config.json & safetensors headers:
  - `weight_packed`: uint8 `[out_features, in_features // 2]`, packing 2 FP4-E2M1 nibbles
    per byte (low nibble = even column `2*j`, high nibble = odd column `2*j + 1`).
  - `weight_scale`: uint8 `[out_features, in_features // 32]`, OCP MX E8M0 unsigned
    biased exponent (`scale = 2.0 ** (int(u8) - 127)` for `u8 < 255`, `0.0` if NaN/255).
  - FP4 E2M1 nibble decoding (bit3=sign, bits2..1=exp, bit0=mantissa):
      0..7  ->  +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0
      8..15 ->  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
"""
from __future__ import annotations

import argparse
import torch

_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_fp4_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(_FP4_E2M1_TABLE, device=device, dtype=dtype)
        _LUT_CACHE[key] = lut
    return lut


def e8m0_to_float(scale_u8: torch.Tensor) -> torch.Tensor:
    """Convert uint8 E8M0 biased-127 exponent scales to exact float32 powers of two."""
    s = scale_u8.to(torch.int32)
    # Exact bit-shift into IEEE-754 float32 exponent bits (bits 23..30):
    # u8 == 0 -> 2^-127 (subnormal float32 = 2^-126 * 2^-1, handle via ldexp for exactness)
    # Using torch.ldexp(1.0, s - 127) is exact across all 0..254 (and masks 255 -> 0.0).
    exp = s - 127
    out = torch.ldexp(torch.ones_like(s, dtype=torch.float32), exp)
    if (s == 255).any():
        out = torch.where(s == 255, torch.zeros_like(out), out)
    return out


def dequantize_mxfp4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    group_size: int = 32,
) -> torch.Tensor:
    """Dequantize a single MXFP4 weight matrix `[O, I//2]` + `[O, I//32]` -> `[O, I]`.

    Pure PyTorch, zero custom extensions, bit-exact across CPU / MPS / CUDA.
    """
    assert weight_packed.dtype == torch.uint8, f"Expected uint8 packed, got {weight_packed.dtype}"
    assert weight_scale.dtype == torch.uint8, f"Expected uint8 scale, got {weight_scale.dtype}"
    assert weight_packed.ndim == 2 and weight_scale.ndim == 2
    O, I_half = weight_packed.shape
    I = I_half * 2
    assert I % group_size == 0, f"I={I} not divisible by group_size={group_size}"
    assert weight_scale.shape == (O, I // group_size), (
        f"Scale shape {tuple(weight_scale.shape)} != ({O}, {I // group_size})"
    )

    device = weight_packed.device
    lut = _get_fp4_lut(device, torch.float32)

    low = (weight_packed & 0x0F).to(torch.long)
    high = ((weight_packed >> 4) & 0x0F).to(torch.long)
    # Interleave [low_0, high_0, low_1, high_1, ...] -> [O, I]
    vals = torch.stack((lut[low], lut[high]), dim=-1).reshape(O, I // group_size, group_size)
    scales = e8m0_to_float(weight_scale).unsqueeze(-1)  # [O, I//32, 1]
    out = (vals * scales).reshape(O, I)
    return out.to(out_dtype)


def dequantize_mxfp4_batch(
    weights_packed: torch.Tensor,
    weights_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    group_size: int = 32,
) -> torch.Tensor:
    """Dequantize a batch `[E, O, I//2]` + `[E, O, I//32]` -> `[E, O, I]`."""
    assert weights_packed.ndim == 3 and weights_scale.ndim == 3
    E, O, I_half = weights_packed.shape
    I = I_half * 2
    device = weights_packed.device
    lut = _get_fp4_lut(device, torch.float32)

    low = (weights_packed & 0x0F).to(torch.long)
    high = ((weights_packed >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((lut[low], lut[high]), dim=-1).reshape(E, O, I // group_size, group_size)
    scales = e8m0_to_float(weights_scale).unsqueeze(-1)
    return (vals * scales).reshape(E, O, I).to(out_dtype)


def _selftest() -> None:
    # Deterministic reference check against brute-force per-nibble FP4 E2M1 + E8M0
    O, I = 16, 64
    gen = torch.Generator().manual_seed(0)
    packed = torch.randint(0, 256, (O, I // 2), generator=gen, dtype=torch.uint8)
    scale = torch.randint(120, 134, (O, I // 32), generator=gen, dtype=torch.uint8)

    got = dequantize_mxfp4(packed, scale, out_dtype=torch.float32)

    # Brute-force Python loop reference
    ref = torch.zeros((O, I), dtype=torch.float32)
    for o in range(O):
        for j in range(I // 2):
            b = int(packed[o, j].item())
            lo = b & 0xF
            hi = (b >> 4) & 0xF
            for off, nib in ((0, lo), (1, hi)):
                col = 2 * j + off
                sgn = -1.0 if (nib & 8) else 1.0
                e = (nib >> 1) & 3
                m = nib & 1
                if e == 0:
                    val = sgn * (0.5 * m)
                else:
                    val = sgn * (1.0 + 0.5 * m) * (2.0 ** (e - 1))
                sc = 2.0 ** (int(scale[o, col // 32].item()) - 127)
                ref[o, col] = val * sc

    max_err = float((got - ref).abs().max().item())
    assert max_err == 0.0, f"MXFP4 unpack mismatch: max_err={max_err}"

    # Batch parity check
    got_b = dequantize_mxfp4_batch(packed.unsqueeze(0), scale.unsqueeze(0), out_dtype=torch.float32)[0]
    b_err = float((got_b - ref).abs().max().item())
    assert b_err == 0.0, f"MXFP4 batch mismatch: b_err={b_err}"

    # Edge scale check (u8=0 -> 2^-127, u8=127 -> 1.0, u8=255 -> 0.0)
    edge_s = torch.tensor([[0, 127, 255]], dtype=torch.uint8)
    edge_f = e8m0_to_float(edge_s)
    assert float(edge_f[0, 0].item()) == 2.0 ** -127
    assert float(edge_f[0, 1].item()) == 1.0
    assert float(edge_f[0, 2].item()) == 0.0

    # Determinism check
    got2 = dequantize_mxfp4(packed, scale, out_dtype=torch.float32)
    assert float((got - got2).abs().max().item()) == 0.0

    print(f"mxfp4_ops --selftest PASS: max_err={max_err:.1f}, batch_err={b_err:.1f}, edge=OK, det=0.0")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
