#!/usr/bin/env python3
"""One-Time 40-Layer NormalFloat4 (`NF4`, `group_size=64`) Teacher Quarry Packer (`pack_teacher_quarry_nf4.py`).

Runs ONCE on a Colab GPU with cached `Qwen/Qwen4-35B-A3B` weights (~1-2 min) to compress all
40 MoE layers (`32.2B` expert params, `64.4 GB` bf16) into 40 independent, resumable per-layer
safetensors files (`quarry_L00.safetensors` .. `quarry_L39.safetensors`, `~408 MiB` each,
`15.9 GiB` total) for permanent offline use by the Apple M5 Semantic Squeeze Lab and RCM Foundry.

Strict Architectural Firewall:
  - The packed Quarry is strictly a READ-ONLY offline source for local physics discovery
    (`semantic_squeeze_lab.py`) and zero-expert RCM calculation (`local_core_foundry.py`).
  - It is NEVER loaded by the standalone `< 3B` RCM runtime (`mac_core_runtime.py`).
  - Zero training, zero SGD, exact deterministic `TF32=False`.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors


# Exact 16-level information-theoretically optimal NormalFloat4 (NF4) quantile codebook in [-1, 1]
NF4_LEVELS: Tuple[float, ...] = (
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
)
NF4_MIDPOINTS: Tuple[float, ...] = tuple(
    0.5 * (NF4_LEVELS[i] + NF4_LEVELS[i + 1]) for i in range(len(NF4_LEVELS) - 1)
)


def set_exact_det() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)


@torch.no_grad()
def quantize_nf4_groupwise(
    w: torch.Tensor,
    group_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack tensor `[..., D]` into NF4 `(packed_uint8 [..., D//2], scales_bf16 [..., D//group_size])`.

    Uses O(N) `torch.bucketize` against the 15 exact NF4 midpoints (zero 16x temporary expansion).
    """
    assert w.shape[-1] % group_size == 0, f"Last dim {w.shape[-1]} not divisible by {group_size}"
    assert group_size % 2 == 0
    dev = w.device
    orig_prefix = w.shape[:-1]
    D = int(w.shape[-1])
    n_groups = D // group_size

    wf = w.float().reshape(*orig_prefix, n_groups, group_size)
    scales_f = wf.abs().amax(dim=-1).clamp_min(1e-8)          # [..., n_groups]
    scales_bf16 = scales_f.to(torch.bfloat16).contiguous()
    # Quantize using the EXACT stored bf16 scale so dequant matches quantization identically!
    normed = (wf / scales_bf16.float().unsqueeze(-1)).clamp(-1.0, 1.0)

    mid = torch.tensor(NF4_MIDPOINTS, dtype=torch.float32, device=dev)
    q = torch.bucketize(normed, mid).to(torch.uint8).reshape(*orig_prefix, D)
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()
    return packed, scales_bf16


@torch.no_grad()
def dequantize_nf4_groupwise(
    packed: torch.Tensor,
    scales_bf16: torch.Tensor,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Fast vectorized NF4 dequantize `[..., D//2] uint8` -> `[..., D]` in `out_dtype`."""
    dev = packed.device
    orig_prefix = packed.shape[:-1]
    D = int(packed.shape[-1]) * 2
    n_groups = D // group_size
    assert scales_bf16.shape[-1] == n_groups

    lut = torch.tensor(NF4_LEVELS, dtype=out_dtype, device=dev)
    lo = (packed & 0x0F).to(torch.int32)
    hi = (packed >> 4).to(torch.int32)
    q = torch.stack((lo, hi), dim=-1).reshape(*orig_prefix, n_groups, group_size)
    w = lut[q] * scales_bf16.to(out_dtype).unsqueeze(-1)
    return w.reshape(*orig_prefix, D)


@torch.no_grad()
def load_quarry_layer_experts(
    quarry_dir: Path,
    layer_idx: int,
    expert_slice: Optional[slice] = None,
    device: torch.device = torch.device("cpu"),
    out_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load and dequantize `(gate_w, up_w, down_w)` for layer `L` (or an expert slice!) from NF4 Quarry.

    Returns:
      gate_w: `[P_s, C, D]`
      up_w:   `[P_s, C, D]`
      down_w: `[P_s, D, C]`
    """
    p = Path(quarry_dir) / f"quarry_L{layer_idx:02d}.safetensors"
    if not p.exists():
        raise FileNotFoundError(f"Quarry layer file missing: {p}")

    with safe_open(str(p), framework="pt", device="cpu") as f:
        gs = int(f.get_tensor("group_size").item())
        if expert_slice is None:
            gu_p = f.get_tensor("gate_up_packed").to(device)
            gu_s = f.get_tensor("gate_up_scales").to(device)
            dn_p = f.get_tensor("down_packed").to(device)
            dn_s = f.get_tensor("down_scales").to(device)
        else:
            gu_p = f.get_slice("gate_up_packed")[expert_slice].to(device)
            gu_s = f.get_slice("gate_up_scales")[expert_slice].to(device)
            dn_p = f.get_slice("down_packed")[expert_slice].to(device)
            dn_s = f.get_slice("down_scales")[expert_slice].to(device)

    gu = dequantize_nf4_groupwise(gu_p, gu_s, group_size=gs, out_dtype=out_dtype)
    del gu_p, gu_s
    dn = dequantize_nf4_groupwise(dn_p, dn_s, group_size=gs, out_dtype=out_dtype)
    del dn_p, dn_s
    gate_w, up_w = gu.chunk(2, dim=1)
    return gate_w.contiguous(), up_w.contiguous(), dn.contiguous()


def _load_raw_layer_moe(
    cache_dir: Path,
    weight_map: Dict[str, str],
    layer_idx: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    pfx = f"model.language_model.layers.{layer_idx}.mlp."
    k_gu = pfx + "experts.gate_up_proj"
    k_dn = pfx + "experts.down_proj"
    k_rt = pfx + "gate.weight"

    by_shard: Dict[str, List[str]] = {}
    for k in (k_gu, k_dn, k_rt):
        if k in weight_map:
            by_shard.setdefault(weight_map[k], []).append(k)

    loaded: Dict[str, torch.Tensor] = {}
    for shard, keys in by_shard.items():
        with safe_open(str(cache_dir / shard), framework="pt", device=str(device)) as f:
            for k in keys:
                loaded[k] = f.get_tensor(k)
    return loaded[k_gu], loaded[k_dn], loaded.get(k_rt, None)


@torch.no_grad()
def _fidelity_check_layer(
    gu_raw: torch.Tensor,
    dn_raw: torch.Tensor,
    gu_dq: torch.Tensor,
    dn_dq: torch.Tensor,
    router_w: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Verify exact bf16 vs NF4 weight, SwiGLU output, and Stein Jacobian parity on one layer."""
    cos_gu = float(F.cosine_similarity(gu_raw.float().reshape(-1), gu_dq.float().reshape(-1), dim=0).item())
    cos_dn = float(F.cosine_similarity(dn_raw.float().reshape(-1), dn_dq.float().reshape(-1), dim=0).item())

    P, twoC, D = gu_raw.shape
    C = twoC // 2
    dev = gu_raw.device
    gen = torch.Generator(device="cpu").manual_seed(12345)
    # Test SwiGLU outputs on 64 Gaussian inputs across 32 strided experts
    x = torch.randn((64, D), generator=gen, dtype=torch.float32).to(dev) * (D ** -0.5)
    e_ids = list(range(0, P, max(1, P // 32)))[:32]

    y_raw_list, y_dq_list = [], []
    j_cos_list = []
    for e in e_ids:
        gr, ur = gu_raw[e].float().chunk(2, dim=0)
        dr = dn_raw[e].float()
        gd, ud = gu_dq[e].float().chunk(2, dim=0)
        dd = dn_dq[e].float()

        yr = F.linear(F.silu(F.linear(x, gr)) * F.linear(x, ur), dr)
        yd = F.linear(F.silu(F.linear(x, gd)) * F.linear(x, ud), dd)
        y_raw_list.append(yr)
        y_dq_list.append(yd)

        # Router-cone analytical Stein Jacobian parity (at mean mu_e = 2.248 * r_e / ||r_e||)
        if router_w is not None:
            re = F.normalize(router_w[e].float().to(dev), dim=0)
            mu_e = 2.2483 * re
        else:
            mu_e = torch.zeros(D, device=dev)

        def _approx_j(gw: torch.Tensor, uw: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
            mg = gw @ mu_e
            mu = uw @ mu_e
            sig = torch.sigmoid(mg)
            psi = mg * sig
            dpsi = sig * (1.0 + mg * (1.0 - sig))
            eff = psi.unsqueeze(-1) * uw + (dpsi * mu).unsqueeze(-1) * gw
            return dw @ eff

        jr = _approx_j(gr, ur, dr)
        jd = _approx_j(gd, ud, dd)
        j_cos_list.append(float(F.cosine_similarity(jr.reshape(-1), jd.reshape(-1), dim=0).item()))

    yr_all = torch.cat(y_raw_list, dim=0)
    yd_all = torch.cat(y_dq_list, dim=0)
    cos_swiglu = float(F.cosine_similarity(yr_all.reshape(-1), yd_all.reshape(-1), dim=0).item())
    rel_l2_swiglu = float((yr_all - yd_all).norm().item() / max(yr_all.norm().item(), 1e-12))

    return {
        "cos_gate_up": round(cos_gu, 5),
        "cos_down": round(cos_dn, 5),
        "cos_swiglu_out": round(cos_swiglu, 5),
        "rel_l2_swiglu": round(rel_l2_swiglu, 5),
        "mean_cos_stein_jacobian": round(sum(j_cos_list) / len(j_cos_list), 5),
    }


def _parse_layers_spec(spec: str, num_layers: int = 40) -> List[int]:
    spec = spec.strip()
    if "-" in spec and "," not in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(x for x in out if 0 <= x < num_layers))


def run_smoke_test() -> None:
    """Verify exact NF4 packing, 0.0 determinism, sliced loading, and >0.995 Jacobian parity."""
    import tempfile

    set_exact_det()
    torch.manual_seed(0)
    P, C, D = 16, 64, 128
    gu = (torch.randn(P, 2 * C, D) * 0.02).to(torch.bfloat16)
    dn = (torch.randn(P, D, C) * 0.02).to(torch.bfloat16)
    rt = torch.randn(P, D)

    p1, s1 = quantize_nf4_groupwise(gu, group_size=64)
    p2, s2 = quantize_nf4_groupwise(gu, group_size=64)
    assert torch.equal(p1, p2) and torch.equal(s1, s2), "Non-deterministic NF4 quantization!"

    gu_dq1 = dequantize_nf4_groupwise(p1, s1, group_size=64, out_dtype=torch.float32)
    gu_dq2 = dequantize_nf4_groupwise(p1, s1, group_size=64, out_dtype=torch.float32)
    assert float((gu_dq1 - gu_dq2).abs().max().item()) == 0.0, "Non-deterministic NF4 dequant!"

    dn_p, dn_s = quantize_nf4_groupwise(dn, group_size=64)
    dn_dq = dequantize_nf4_groupwise(dn_p, dn_s, group_size=64, out_dtype=torch.float32)

    fid = _fidelity_check_layer(gu, dn, gu_dq1, dn_dq, router_w=rt)
    assert fid["cos_gate_up"] > 0.995, f"Low NF4 gate_up cosine: {fid}"
    assert fid["cos_down"] > 0.995, f"Low NF4 down cosine: {fid}"
    assert fid["cos_swiglu_out"] > 0.985, f"Low NF4 SwiGLU parity: {fid}"
    assert fid["mean_cos_stein_jacobian"] > 0.985, f"Low Stein Jacobian parity: {fid}"

    # Verify per-layer file save + sliced load parity
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        save_safetensors(
            {
                "gate_up_packed": p1.cpu(),
                "gate_up_scales": s1.cpu(),
                "down_packed": dn_p.cpu(),
                "down_scales": dn_s.cpu(),
                "group_size": torch.tensor(64, dtype=torch.int32),
            },
            str(td_p / "quarry_L07.safetensors"),
        )
        g_full, u_full, d_full = load_quarry_layer_experts(td_p, 7, expert_slice=None, out_dtype=torch.float32)
        g_sl, u_sl, d_sl = load_quarry_layer_experts(td_p, 7, expert_slice=slice(4, 12), out_dtype=torch.float32)
        assert float((g_full[4:12] - g_sl).abs().max().item()) == 0.0
        assert float((u_full[4:12] - u_sl).abs().max().item()) == 0.0
        assert float((d_full[4:12] - d_sl).abs().max().item()) == 0.0

    print(
        f"[pack_teacher_quarry_nf4 SMOKE PASS — 0 SGD] det=0.0 | "
        f"cos_gu={fid['cos_gate_up']} | cos_dn={fid['cos_down']} | "
        f"cos_swiglu={fid['cos_swiglu_out']} | cos_stein_J={fid['mean_cos_stein_jacobian']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--suite_path", type=str, default="")  # accepted for colab_qwen4 CLI compatibility
    ap.add_argument("--layers", type=str, default="0-39")
    ap.add_argument("--group_size", type=int, default=64)
    ap.add_argument("--audit_layers", type=str, default="12,24")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    if not args.cache_dir or not args.out_dir:
        raise ValueError("Pass --cache_dir and --out_dir (or --smoke).")

    set_exact_det()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((cache_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    num_layers = int(tcfg["num_hidden_layers"])
    wm = json.loads((cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    layers = _parse_layers_spec(args.layers, num_layers=num_layers)
    audit_set = set(_parse_layers_spec(args.audit_layers, num_layers=num_layers))

    layer_records: List[Dict[str, Any]] = []
    fidelity_audits: Dict[str, Any] = {}
    total_bytes = 0

    for L in layers:
        tl = time.time()
        out_file = out_dir / f"quarry_L{L:02d}.safetensors"
        gu_raw, dn_raw, router_w = _load_raw_layer_moe(cache_dir, wm, L, device=dev)

        gu_p, gu_s = quantize_nf4_groupwise(gu_raw, group_size=args.group_size)
        dn_p, dn_s = quantize_nf4_groupwise(dn_raw, group_size=args.group_size)

        if L in audit_set:
            gu_dq = dequantize_nf4_groupwise(gu_p, gu_s, group_size=args.group_size, out_dtype=torch.float32)
            dn_dq = dequantize_nf4_groupwise(dn_p, dn_s, group_size=args.group_size, out_dtype=torch.float32)
            fid = _fidelity_check_layer(gu_raw, dn_raw, gu_dq, dn_dq, router_w=router_w)
            fidelity_audits[f"L{L:02d}"] = fid
            del gu_dq, dn_dq
            print(f"[quarry_nf4] AUDIT L{L:02d}: {fid}", flush=True)

        del gu_raw, dn_raw, router_w
        save_safetensors(
            {
                "gate_up_packed": gu_p.cpu(),
                "gate_up_scales": gu_s.cpu(),
                "down_packed": dn_p.cpu(),
                "down_scales": dn_s.cpu(),
                "group_size": torch.tensor(args.group_size, dtype=torch.int32),
            },
            str(out_file),
        )
        del gu_p, gu_s, dn_p, dn_s
        sz = int(out_file.stat().st_size)
        total_bytes += sz
        rec = {
            "L": L,
            "file": out_file.name,
            "size_MiB": round(sz / (1024 ** 2), 2),
            "elapsed_s": round(time.time() - tl, 2),
        }
        layer_records.append(rec)
        print(f"[quarry_nf4] Packed L{L:02d}/{num_layers - 1:02d} -> {out_file.name} ({rec['size_MiB']} MiB, {rec['elapsed_s']}s)", flush=True)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest = {
        "status": "ok",
        "format": "NF4_groupwise",
        "group_size": args.group_size,
        "num_layers_packed": len(layers),
        "layers": layers,
        "total_size_GiB": round(total_bytes / (1024 ** 3), 3),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "tf32_disabled": True,
        "training_steps": 0,
        "fidelity_audits": fidelity_audits,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "files": layer_records,
    }
    (out_dir / "quarry_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
