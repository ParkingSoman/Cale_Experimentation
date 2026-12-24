"""Shared synthetic fixtures, pure-Python safetensors I/O, HTTP 206 mock server,
AST anti-cheating auditors, JSON/visual/report/git validators, and compliant
mock-workspace + bug-mutation builders for `--mode self_verify`.

Zero dependency on `safetensors` or `transformers`.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import http.server
import importlib
import inspect
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

REAL_REPO_ROOT = Path(__file__).resolve().parents[3]

_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_TORCH_TO_ST_DTYPE = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.float64: "F64",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int32: "I32",
    torch.int64: "I64",
}

_ST_TO_TORCH_DTYPE = {v: k for k, v in _TORCH_TO_ST_DTYPE.items()}

HELD_OUT_BENCHMARK_NAMES = (
    "gsm8k",
    "arc_challenge",
    "cruxeval_o",
    "hotpot_qa",
    "squad_v2",
    "trivia_qa",
)

TRAIN_BENCHMARK_NAMES = (
    "discovery_path_train_250",
    "trivia_qa_train_600",
)

EXPECTED_BENCHMARK_COUNTS = {
    "gsm8k": 200,
    "arc_challenge": 200,
    "cruxeval_o": 100,
    "squad_v2": 200,
    "hotpot_qa": 150,
    "trivia_qa": 200,
}

FOUR_RING_FAMILIES = (
    "ring1a_abstract",
    "ring1b_openbook",
    "ring2_math",
    "ring3_coding_craft",
    "ring4_encyclopedia",
    "control_everyday",
)

SPRINT2_DISCOVERY_AND_CARVE_FILES = (
    "pure_weight_branch_mesh.py",
    "pure_cut_kimi_carver.py",
    "sprint2_stage1_branch_mesh_lab.py",
    "sprint2_stage2_parallel_pure_cut.py",
)

SPRINT2_ALL_AUDITED_FILES = (
    "pure_weight_branch_mesh.py",
    "pure_cut_kimi_carver.py",
    "sprint2_stage1_branch_mesh_lab.py",
    "sprint2_stage2_parallel_pure_cut.py",
    "sprint2_stage3_unseen_certify.py",
    "hf_range_fetcher.py",
    "kimi_layer_engine.py",
    "mxfp4_ops.py",
    "render_sprint2_visuals.py",
)

SPRINT1_LEGACY_FILES = (
    "stage0_parity_check.py",
    "stage1_static_spine_xray.py",
    "compile_kimi_carved_map.py",
    "four_ring_probe_suite.py",
    "stage2_four_ring_anatomy_audit.py",
    "spine_only_57b_eval.py",
    "render_sprint1_visuals.py",
)


# ---------------------------------------------------------------------------
# Module Loading Isolation
# ---------------------------------------------------------------------------

_LAB_MODULES_TO_EVICT = (
    "mxfp4_ops",
    "kimi_layer_engine",
    "hf_range_fetcher",
    "pure_weight_branch_mesh",
    "pure_cut_kimi_carver",
    "sprint2_stage1_branch_mesh_lab",
    "sprint2_stage2_parallel_pure_cut",
    "sprint2_stage3_unseen_certify",
    "render_sprint2_visuals",
    "four_ring_probe_suite",
    "phase3d_public_benchmark_eval",
)


def evict_lab_modules() -> None:
    """Remove cached lab modules from `sys.modules` to guarantee clean target-root isolation."""
    for name in list(sys.modules.keys()):
        if name in _LAB_MODULES_TO_EVICT or name.startswith("research.kimi_k31_lab."):
            if not name.startswith("research.kimi_k31_lab.tests"):
                sys.modules.pop(name, None)


def load_lab_module(target_root: Path, mod_name: str):
    """Import a module from `target_root / research/kimi_k31_lab` cleanly without stale cross-root cache."""
    lab_dir = (target_root / "research" / "kimi_k31_lab").resolve()
    expected_file = (lab_dir / f"{mod_name}.py").resolve()
    if not expected_file.exists():
        raise FileNotFoundError(f"Required module missing: {expected_file}")

    existing = sys.modules.get(mod_name)
    if existing is not None:
        existing_file = Path(getattr(existing, "__file__", "")).resolve()
        if existing_file != expected_file:
            evict_lab_modules()

    lab_str = str(lab_dir)
    if lab_str in sys.path:
        sys.path.remove(lab_str)
    sys.path.insert(0, lab_str)
    # Remove other kimi_k31_lab dirs from sys.path to prevent shadowing
    sys.path[:] = [
        p for p in sys.path
        if p == lab_str or not p.replace("\\", "/").endswith("/research/kimi_k31_lab")
    ]
    importlib.invalidate_caches()
    return importlib.import_module(mod_name)


def load_benchmark_eval_module(target_root: Path):
    rg_dir = (target_root / "research" / "reasoning_geometry").resolve()
    expected_file = (rg_dir / "phase3d_public_benchmark_eval.py").resolve()
    if not expected_file.exists():
        # Fallback to real repo's phase3d_public_benchmark_eval if mock root omitted it
        rg_dir = (REAL_REPO_ROOT / "research" / "reasoning_geometry").resolve()
        expected_file = (rg_dir / "phase3d_public_benchmark_eval.py").resolve()
    existing = sys.modules.get("phase3d_public_benchmark_eval")
    if existing is not None:
        if Path(getattr(existing, "__file__", "")).resolve() != expected_file:
            sys.modules.pop("phase3d_public_benchmark_eval", None)
    rg_str = str(rg_dir)
    if rg_str not in sys.path:
        sys.path.insert(0, rg_str)
    importlib.invalidate_caches()
    return importlib.import_module("phase3d_public_benchmark_eval")


# ---------------------------------------------------------------------------
# Pure-Python Safetensors Serializer / Deserializer (Zero `safetensors` pkg)
# ---------------------------------------------------------------------------

def write_safetensors_pure(path: Path, tensors: Dict[str, torch.Tensor]) -> int:
    """Write tensors to `.safetensors` format in pure Python (`struct` + `json`). Returns `data_base`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, Any] = {}
    chunks: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        st_dt = _TORCH_TO_ST_DTYPE[t.dtype]
        raw = t.view(torch.uint8).numpy().tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dt,
            "shape": list(t.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)
    return 8 + len(hdr_bytes)


def read_safetensors_pure(path: Path) -> Dict[str, torch.Tensor]:
    """Read `.safetensors` file in pure Python without `safetensors` package."""
    raw = Path(path).read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    hdr.pop("__metadata__", None)
    base = 8 + hdr_len
    out: Dict[str, torch.Tensor] = {}
    for name, meta in hdr.items():
        s, e = meta["data_offsets"]
        dt = _ST_TO_TORCH_DTYPE[meta["dtype"]]
        shape = tuple(meta["shape"])
        buf = np.frombuffer(raw[base + s : base + e], dtype=np.uint8).copy()
        out[name] = torch.from_numpy(buf).view(dt).reshape(shape)
    return out


# ---------------------------------------------------------------------------
# Deterministic MXFP4 Fixture Quantizer & Mini-Kimi Synthetic Model Builder
# ---------------------------------------------------------------------------

def _e8m0_to_float_ref(scale_u8: torch.Tensor) -> torch.Tensor:
    s = scale_u8.to(torch.int32)
    out = torch.ldexp(torch.ones_like(s, dtype=torch.float32), s - 127)
    return torch.where(s == 255, torch.zeros_like(out), out)


def quantize_to_mxfp4_fixture(W_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministically pack `[O, I]` (`I % 32 == 0`) float tensor into `(weight_packed, weight_scale)`."""
    assert W_f32.ndim == 2
    O, I = W_f32.shape
    assert I % 32 == 0, f"I={I} must be divisible by 32"
    Wg = W_f32.detach().cpu().float().reshape(O, I // 32, 32)
    m = Wg.abs().amax(dim=-1)
    safe_m = torch.clamp(m, min=2.0 ** -126)
    exp = torch.ceil(torch.log2(safe_m / 6.0)).to(torch.int32)
    scale_u8 = torch.clamp(exp + 127, 0, 254).to(torch.uint8)
    scales = _e8m0_to_float_ref(scale_u8).unsqueeze(-1)
    normed = Wg / scales

    lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32)
    # Nearest E2M1 nibble index per entry
    diffs = (normed.unsqueeze(-1) - lut).abs()
    nibs = torch.argmin(diffs, dim=-1).to(torch.uint8)  # [O, I//32, 32]
    flat_nibs = nibs.reshape(O, I)
    low = flat_nibs[:, 0::2]
    high = flat_nibs[:, 1::2]
    packed = (low | (high << 4)).contiguous()
    return packed, scale_u8.contiguous()


@dataclass
class MiniKimiConfig:
    vocab_size: int = 128
    hidden_size: int = 64
    num_hidden_layers: int = 4
    first_k_dense_replace: int = 1
    intermediate_size: int = 128
    num_attention_heads: int = 4
    head_dim: int = 16
    q_lora_rank: int = 32
    kv_lora_rank: int = 32
    qk_nope_head_dim: int = 16
    qk_rope_head_dim: int = 8
    v_head_dim: int = 16
    num_experts: int = 12
    num_experts_per_token: int = 2
    num_shared_experts: int = 2
    moe_intermediate_size: int = 32
    routed_expert_hidden_size: int = 32
    routed_scaling_factor: float = 1.0
    moe_renormalize: bool = True
    rms_norm_eps: float = 1e-5
    attn_res_block_size: int = 2
    activation_situ_beta: float = 4.0
    activation_situ_linear_beta: float = 25.0
    kda_gate_lower_bound: float = -5.0
    short_conv_kernel_size: int = 4
    dsa_layers_0idx: frozenset = frozenset({3})

    def to_engine_config(self, engine_mod):
        return engine_mod.KimiK31Config(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            first_k_dense_replace=self.first_k_dense_replace,
            intermediate_size=self.intermediate_size,
            num_attention_heads=self.num_attention_heads,
            head_dim=self.head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            num_experts=self.num_experts,
            num_experts_per_token=self.num_experts_per_token,
            num_shared_experts=self.num_shared_experts,
            moe_intermediate_size=self.moe_intermediate_size,
            routed_expert_hidden_size=self.routed_expert_hidden_size,
            routed_scaling_factor=self.routed_scaling_factor,
            moe_renormalize=self.moe_renormalize,
            rms_norm_eps=self.rms_norm_eps,
            attn_res_block_size=self.attn_res_block_size,
            activation_situ_beta=self.activation_situ_beta,
            activation_situ_linear_beta=self.activation_situ_linear_beta,
            kda_gate_lower_bound=self.kda_gate_lower_bound,
            short_conv_kernel_size=self.short_conv_kernel_size,
            dsa_layers_0idx=self.dsa_layers_0idx,
        )


def _det_trig(shape: Tuple[int, ...], phase: float = 0.0, scale: float = 0.1, dtype=torch.float32) -> torch.Tensor:
    n = 1
    for s in shape:
        n *= s
    idx = torch.arange(n, dtype=torch.float64) + phase * 17.31
    vals = torch.sin(idx * 0.37 + 0.13) + 0.5 * torch.cos(idx * 0.71 - 0.29)
    return (vals * scale).reshape(shape).to(dtype)


def build_planted_mini_kimi(
    cfg: Optional[MiniKimiConfig] = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """Build a deterministic 4-layer synthetic mini-Kimi with planted Trunk-Reasoning vs Dead-End Cloud populations.

    Planted structure on MoE layers (L1..L3):
      - Experts `0..3`: Trunk-Attached Reasoning branches (router + w1/w3 aligned with `prev_shared_down`,
        w2 aligned with `next_shared_gate`/`next_router`, diffused across vocab).
      - Experts `4..7`: Intermediate / balanced branches.
      - Experts `8..11`: Dead-End Cloud leaves (weak trunk input/return, sharp alignment from `embed`
        on rare tokens `96..127` and sharp exit onto 1-2 rare `lm_head` tokens `100..115`).
    """
    if cfg is None:
        cfg = MiniKimiConfig()
    H = cfg.hidden_size
    nH = cfg.num_attention_heads
    D = cfg.head_dim
    P = nH * D
    D_lat = cfg.routed_expert_hidden_size
    I_moe = cfg.moe_intermediate_size
    sh_I = cfg.num_shared_experts * I_moe

    # Orthonormal-ish embed & lm_head with strong rare cloud token directions in dims [H//2:]
    embed_w = _det_trig((cfg.vocab_size, H), phase=1.0, scale=0.15, dtype=dtype)
    lm_head_w = _det_trig((cfg.vocab_size, H), phase=2.0, scale=0.15, dtype=dtype)
    # Dedicate subspace basis vectors:
    #   dims 0..15: Reasoning trunk subspace
    #   dims 16..31: Open-Book / Control-Bus subspace
    #   dims 32..47: Cloud / Memorized rare dictionary subspace
    for tok_id in range(96, 128):
        c_idx = 32 + (tok_id - 96) % 16
        embed_w[tok_id, :] *= 0.05
        embed_w[tok_id, c_idx] = 2.5
        lm_head_w[tok_id, :] *= 0.05
        lm_head_w[tok_id, c_idx] = 3.0

    embed_head = {
        "language_model.model.embed_tokens.weight": embed_w,
        "language_model.model.output_attn_res_norm.weight": torch.ones(H, dtype=dtype),
        "language_model.model.output_attn_res_proj.weight": _det_trig((1, H), phase=3.0, scale=0.05, dtype=dtype),
        "language_model.model.norm.weight": torch.ones(H, dtype=dtype),
        "language_model.lm_head.weight": lm_head_w,
    }

    # Build deterministic layer spines & experts
    layers_spine: List[Dict[str, torch.Tensor]] = []
    layers_experts_mxfp4: List[Dict[str, torch.Tensor]] = []
    layers_experts_float: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []

    for l in range(cfg.num_hidden_layers):
        p = f"language_model.model.layers.{l}"
        sa = f"{p}.self_attn"
        w: Dict[str, torch.Tensor] = {
            f"{p}.input_layernorm.weight": torch.ones(H, dtype=dtype),
            f"{p}.post_attention_layernorm.weight": torch.ones(H, dtype=dtype),
            f"{p}.self_attention_res_norm.weight": torch.ones(H, dtype=dtype),
            f"{p}.self_attention_res_proj.weight": _det_trig((1, H), phase=10 + l, scale=0.05, dtype=dtype),
            f"{p}.mlp_res_norm.weight": torch.ones(H, dtype=dtype),
            f"{p}.mlp_res_proj.weight": _det_trig((1, H), phase=20 + l, scale=0.05, dtype=dtype),
        }

        if l in cfg.dsa_layers_0idx:
            w[f"{sa}.q_a_proj.weight"] = _det_trig((cfg.q_lora_rank, H), phase=30 + l, scale=0.08, dtype=dtype)
            w[f"{sa}.q_a_layernorm.weight"] = torch.ones(cfg.q_lora_rank, dtype=dtype)
            w[f"{sa}.q_b_proj.weight"] = _det_trig((nH * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank), phase=31 + l, scale=0.08, dtype=dtype)
            w[f"{sa}.kv_a_proj_with_mqa.weight"] = _det_trig((cfg.kv_lora_rank + cfg.qk_rope_head_dim, H), phase=32 + l, scale=0.08, dtype=dtype)
            w[f"{sa}.kv_a_layernorm.weight"] = torch.ones(cfg.kv_lora_rank, dtype=dtype)
            w[f"{sa}.kv_b_proj.weight"] = _det_trig((nH * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank), phase=33 + l, scale=0.08, dtype=dtype)
            w[f"{sa}.g_proj.weight"] = _det_trig((nH * cfg.v_head_dim, H), phase=34 + l, scale=0.08, dtype=dtype)
            w[f"{sa}.o_proj.weight"] = _det_trig((H, nH * cfg.v_head_dim), phase=35 + l, scale=0.08, dtype=dtype)
        else:
            for j, nm in enumerate(("q_proj", "k_proj", "v_proj", "g_proj")):
                w[f"{sa}.{nm}.weight"] = _det_trig((P, H), phase=40 + l * 5 + j, scale=0.08, dtype=dtype)
            o_proj = _det_trig((H, P), phase=45 + l, scale=0.05, dtype=dtype)
            # Head 0: Control-Bus narrow rank-2 write beam into dims 16..18
            o_proj[:, 0:D] *= 0.05
            o_proj[16, 0] = 1.5
            o_proj[17, 1] = 1.5
            # Head nH-1: Cloud Memory-Bank head writing sharply into rare vocab dims 32..35
            s_last = (nH - 1) * D
            o_proj[:, s_last : s_last + D] *= 0.05
            o_proj[32, s_last] = 2.0
            w[f"{sa}.o_proj.weight"] = o_proj
            w[f"{sa}.b_proj.weight"] = _det_trig((nH, H), phase=46 + l, scale=0.08, dtype=dtype)
            w[f"{sa}.f_a_proj.weight"] = _det_trig((D, H), phase=47 + l, scale=0.08, dtype=dtype)
            w[f"{sa}.f_b_proj.weight"] = _det_trig((P, D), phase=48 + l, scale=0.08, dtype=dtype)
            # A_log has length D=16 > nH=4 (matches real Kimi K3.1 checkpoint quirk!)
            w[f"{sa}.A_log"] = _det_trig((D,), phase=49 + l, scale=0.1, dtype=torch.float32)
            w[f"{sa}.dt_bias"] = _det_trig((P,), phase=50 + l, scale=0.1, dtype=torch.float32)
            w[f"{sa}.o_norm.weight"] = torch.ones(D, dtype=torch.float32)
            for j, nm in enumerate(("q_conv1d", "k_conv1d", "v_conv1d")):
                w[f"{sa}.{nm}.weight"] = _det_trig((P, 1, cfg.short_conv_kernel_size), phase=51 + l * 3 + j, scale=0.1, dtype=torch.float32)

        exp_mxfp4: Dict[str, torch.Tensor] = {}
        if l < cfg.first_k_dense_replace:
            # Dense MLP with strong trunk subspace output in dims 0..15
            gp = _det_trig((cfg.intermediate_size, H), phase=60, scale=0.05, dtype=dtype)
            up = _det_trig((cfg.intermediate_size, H), phase=61, scale=0.05, dtype=dtype)
            dp = _det_trig((H, cfg.intermediate_size), phase=62, scale=0.05, dtype=dtype)
            gp[:, :16] += 0.8
            dp[:16, :] += 0.8
            w[f"{p}.mlp.gate_proj.weight"] = gp
            w[f"{p}.mlp.up_proj.weight"] = up
            w[f"{p}.mlp.down_proj.weight"] = dp
            layers_experts_float.append(None)
        else:
            moe = f"{p}.block_sparse_moe"
            sh_gate = _det_trig((sh_I, H), phase=70 + l, scale=0.03, dtype=dtype)
            sh_up = _det_trig((sh_I, H), phase=71 + l, scale=0.03, dtype=dtype)
            sh_down = _det_trig((H, sh_I), phase=72 + l, scale=0.03, dtype=dtype)
            # Shared trunk lives strongly in dims 0..15; late switch slice 48..63 has cloud exit in dims 32..47
            sh_gate[:48, :16] += 0.9
            sh_up[:48, :16] += 0.9
            sh_down[:16, :48] += 0.9
            sh_down[32:48, 48:] += 1.2

            gate_w = _det_trig((cfg.num_experts, H), phase=73 + l, scale=0.02, dtype=dtype)
            e_bias = torch.zeros(cfg.num_experts, dtype=torch.float32)
            down_proj = _det_trig((D_lat, H), phase=74 + l, scale=0.02, dtype=dtype)
            up_proj = _det_trig((H, D_lat), phase=75 + l, scale=0.02, dtype=dtype)

            # Latent dims 0..15 <- hidden 0..15 (Trunk); latent dims 16..31 <- hidden 32..47 (Cloud)
            for k in range(16):
                down_proj[k, k] = 1.5
                up_proj[k, k] = 1.5
                down_proj[16 + k, 32 + k] = 1.5
                up_proj[32 + k, 16 + k] = 1.5

            w[f"{moe}.shared_experts.gate_proj.weight"] = sh_gate
            w[f"{moe}.shared_experts.up_proj.weight"] = sh_up
            w[f"{moe}.shared_experts.down_proj.weight"] = sh_down
            w[f"{moe}.gate.weight"] = gate_w
            w[f"{moe}.gate.e_score_correction_bias"] = e_bias
            w[f"{moe}.routed_expert_down_proj.weight"] = down_proj
            w[f"{moe}.routed_expert_norm.weight"] = torch.ones(D_lat, dtype=dtype)
            w[f"{moe}.routed_expert_up_proj.weight"] = up_proj

            w1_list, w2_list, w3_list = [], [], []
            for e in range(cfg.num_experts):
                w1_f = _det_trig((I_moe, D_lat), phase=100 + l * 50 + e, scale=0.05, dtype=torch.float32)
                w2_f = _det_trig((D_lat, I_moe), phase=200 + l * 50 + e, scale=0.05, dtype=torch.float32)
                w3_f = _det_trig((I_moe, D_lat), phase=300 + l * 50 + e, scale=0.05, dtype=torch.float32)

                if e < 4:
                    # Planted Trunk-Reasoning branch: reads/writes latent dims 0..15 cleanly
                    gate_w[e, :16] += 1.8
                    w1_f[:, :16] += 1.5
                    w3_f[:, :16] += 1.5
                    w2_f[:16, :] += 1.5
                    # Low cloud coupling
                    w1_f[:, 16:] *= 0.05
                    w2_f[16:, :] *= 0.05
                    w3_f[:, 16:] *= 0.05
                elif e >= cfg.num_experts - 4:
                    # Planted Dead-End Cloud leaf: reads/writes latent dims 16..31 into sharp rare lm_head tokens
                    c_col = 16 + (e % 4)
                    gate_w[e, 32 + (e % 4)] += 2.0
                    gate_w[e, :16] *= 0.02
                    w1_f[:, :] *= 0.05
                    w3_f[:, :] *= 0.05
                    w2_f[:, :] *= 0.05
                    w1_f[:, c_col] = 2.0
                    w3_f[:, c_col] = 2.0
                    w2_f[c_col, :] = 2.5

                for proj_nm, mat in (("w1", w1_f), ("w2", w2_f), ("w3", w3_f)):
                    pk, sc = quantize_to_mxfp4_fixture(mat)
                    exp_mxfp4[f"{moe}.experts.{e}.{proj_nm}.weight_packed"] = pk
                    exp_mxfp4[f"{moe}.experts.{e}.{proj_nm}.weight_scale"] = sc
                w1_list.append(w1_f.to(dtype))
                w2_list.append(w2_f.to(dtype))
                w3_list.append(w3_f.to(dtype))

            layers_experts_float.append(
                (torch.stack(w1_list, dim=0), torch.stack(w2_list, dim=0), torch.stack(w3_list, dim=0))
            )

        layers_spine.append(w)
        layers_experts_mxfp4.append(exp_mxfp4)

    return {
        "cfg": cfg,
        "embed_head": embed_head,
        "layers_spine": layers_spine,
        "layers_experts_mxfp4": layers_experts_mxfp4,
        "layers_experts_float": layers_experts_float,
    }


def write_mini_kimi_shards_to_dir(mini: Dict[str, Any], root_dir: Path) -> Dict[str, Path]:
    """Write synthetic Kimi headers + full shards + spine files cleanly using pure-Python safetensors."""
    root = Path(root_dir)
    hdr_dir = root / "headers"
    spine_dir = root / "spine"
    shards_dir = root / "remote_shards"
    hdr_dir.mkdir(parents=True, exist_ok=True)
    spine_dir.mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}
    eh_path = spine_dir / "embed_head.safetensors"
    write_safetensors_pure(eh_path, mini["embed_head"])
    paths["embed_head"] = eh_path

    eh_shard = shards_dir / "model-00094-of-000096.safetensors"
    eh_base = write_safetensors_pure(eh_shard, mini["embed_head"])
    raw = eh_shard.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr_json = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    (hdr_dir / "model-00094-of-000096.safetensors.json").write_text(
        json.dumps({"shard": "model-00094-of-000096.safetensors", "data_base": eh_base, "tensors": hdr_json}),
        encoding="utf-8",
    )

    for l, (sp, ex) in enumerate(zip(mini["layers_spine"], mini["layers_experts_mxfp4"])):
        sp_path = spine_dir / f"layer_{l:03d}_spine.safetensors"
        write_safetensors_pure(sp_path, sp)
        paths[f"spine_{l}"] = sp_path

        sh_name = f"model-{l + 1:05d}-of-000096.safetensors"
        sh_path = shards_dir / sh_name
        merged = dict(sp)
        merged.update(ex)
        base = write_safetensors_pure(sh_path, merged)
        raw = sh_path.read_bytes()
        hlen = struct.unpack("<Q", raw[:8])[0]
        hjson = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
        (hdr_dir / f"{sh_name}.json").write_text(
            json.dumps({"shard": sh_name, "data_base": base, "tensors": hjson}),
            encoding="utf-8",
        )
        paths[f"shard_{l}"] = sh_path

    return paths


# ---------------------------------------------------------------------------
# Local HTTP 206 Partial Content Range Mock Server + sitecustomize Redirector
# ---------------------------------------------------------------------------

class MockRangeHTTPServer:
    """Thread-safe local HTTP/1.1 byte-range server on `127.0.0.1:0` with fault injection."""

    def __init__(self, files_by_name: Dict[str, bytes], *, fail_first_n_requests: int = 0):
        self.files_by_name = dict(files_by_name)
        self.fail_first_n_requests = int(fail_first_n_requests)
        self.request_log: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._req_count = 0

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # pragma: no cover
                return

            def do_GET(self):
                name = self.path.lstrip("/").split("?")[0]
                rng = self.headers.get("Range")
                with parent._lock:
                    parent._req_count += 1
                    idx = parent._req_count
                    should_fail = idx <= parent.fail_first_n_requests

                if should_fail:
                    body = b"transient 503"
                    self.send_response(503)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    with parent._lock:
                        parent.request_log.append({"path": name, "range": rng, "status": 503})
                    return

                blob = parent.files_by_name.get(name)
                if blob is None:
                    body = b"not found"
                    self.send_response(404)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    with parent._lock:
                        parent.request_log.append({"path": name, "range": rng, "status": 404})
                    return

                total = len(blob)
                if rng and rng.startswith("bytes="):
                    spec = rng[6:].split(",")[0].strip()
                    s_str, e_str = spec.split("-", 1)
                    s = int(s_str) if s_str else 0
                    e = int(e_str) if e_str else (total - 1)
                    if s < 0 or e < s or e >= total:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        with parent._lock:
                            parent.request_log.append({"path": name, "range": rng, "status": 416})
                        return
                    chunk = blob[s : e + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {s}-{e}/{total}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    with parent._lock:
                        parent.request_log.append({"path": name, "range": rng, "status": 206, "bytes": len(chunk)})
                    return

                self.send_response(200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total))
                self.end_headers()
                self.wfile.write(blob)
                with parent._lock:
                    parent.request_log.append({"path": name, "range": None, "status": 200, "bytes": total})

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "MockRangeHTTPServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def write_sitecustomize_redirector(tmp_dir: Path, hf_base_url: str) -> Dict[str, str]:
    """Create a temporary `sitecustomize.py` in `tmp_dir` (never in workspace) that redirects `hf_range_fetcher`."""
    hook_dir = Path(tmp_dir) / "_py_hook"
    hook_dir.mkdir(parents=True, exist_ok=True)
    site_py = hook_dir / "sitecustomize.py"
    site_py.write_text(
        '''
import importlib.abc
import os
import sys

_TARGET_BASE = os.environ.get("KIMI_TEST_HF_BASE", "")

class _HFFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != "hf_range_fetcher" or not _TARGET_BASE:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                orig_exec = spec.loader.exec_module
                def _wrapped_exec(mod, _orig=orig_exec):
                    _orig(mod)
                    mod.HF_BASE = _TARGET_BASE
                spec.loader.exec_module = _wrapped_exec
                return spec
        return None

if _TARGET_BASE:
    sys.meta_path.insert(0, _HFFinder())
'''.lstrip(),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["KIMI_TEST_HF_BASE"] = hf_base_url
    env["KIMI_HF_BASE"] = hf_base_url
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{prev_pp}" if prev_pp else str(hook_dir)
    return env


def rekey_layer_dict(d: Dict[str, torch.Tensor], old_idx: int, new_idx: int) -> Dict[str, torch.Tensor]:
    """Return a copy of a layer tensor dict with `.layers.{old_idx}.` keys renamed to `.layers.{new_idx}.`."""
    old_pat = f".layers.{old_idx}."
    new_pat = f".layers.{new_idx}."
    return {k.replace(old_pat, new_pat): v for k, v in d.items()}


# ---------------------------------------------------------------------------
# Flexible Contract Adapters for M2 Branch-Mesh & Pure-Cut Carver
# ---------------------------------------------------------------------------

def plan_get(plan: Any, key: str, default: Any = None) -> Any:
    aliases = {
        "kept_kda_heads": ("kept_kda_heads", "keep_kda_heads"),
        "keep_kda_heads": ("keep_kda_heads", "kept_kda_heads"),
        "kept_shared_switches": ("kept_shared_switches", "keep_shared_switches"),
        "keep_shared_switches": ("keep_shared_switches", "kept_shared_switches"),
        "q_cloud_rank": ("q_cloud_rank", "q_subspace_rank"),
    }
    keys = aliases.get(key, (key,))
    for k in keys:
        if isinstance(plan, dict) and k in plan:
            return plan[k]
        if hasattr(plan, k):
            return getattr(plan, k)
    return default


def get_coord(atlas: Dict[str, Any], section: str, key: str) -> torch.Tensor:
    """Retrieve a Branch-Mesh coordinate tensor from either flat or nested (`experts`/`heads`/`shared_switches`) dict."""
    if key in atlas:
        return torch.as_tensor(atlas[key])
    sec = atlas.get(section, {})
    if isinstance(sec, dict) and key in sec:
        return torch.as_tensor(sec[key])
    raise KeyError(f"Coordinate '{key}' not found at top level or under '{section}'")


def call_compute_layer_branch_mesh(
    bm_mod,
    layer_idx: int,
    spine_prev: Optional[Dict[str, torch.Tensor]],
    spine_curr: Dict[str, torch.Tensor],
    spine_next: Optional[Dict[str, torch.Tensor]],
    embed_head_weights: Dict[str, torch.Tensor],
    expert_weights: Any,
    **extra_kwargs,
) -> Dict[str, Any]:
    fn = bm_mod.compute_layer_branch_mesh
    sig = inspect.signature(fn)
    kw: Dict[str, Any] = {}
    if "cfg" in sig.parameters and "cfg" not in extra_kwargs:
        # Build matching KimiK31Config dynamically from tensor shapes when real KimiK31Config defaults differ
        p = f"language_model.model.layers.{layer_idx}"
        if f"{p}.self_attn.o_proj.weight" in spine_curr:
            eng = load_lab_module(Path(bm_mod.__file__).resolve().parents[2], "kimi_layer_engine")
            H_dim = int(spine_curr[f"{p}.input_layernorm.weight"].shape[0])
            o_proj_in = int(spine_curr[f"{p}.self_attn.o_proj.weight"].shape[1])
            is_dsa = f"{p}.self_attn.q_a_proj.weight" in spine_curr
            nH = int(spine_curr[f"{p}.self_attn.b_proj.weight"].shape[0]) if f"{p}.self_attn.b_proj.weight" in spine_curr else 4
            D = o_proj_in // max(1, nH)
            if f"{p}.block_sparse_moe.gate.weight" in spine_curr:
                E = int(spine_curr[f"{p}.block_sparse_moe.gate.weight"].shape[0])
                D_lat = int(spine_curr[f"{p}.block_sparse_moe.routed_expert_down_proj.weight"].shape[0])
                sh_I = int(spine_curr[f"{p}.block_sparse_moe.shared_experts.gate_proj.weight"].shape[0])
                I_moe = sh_I // 2
            else:
                E, D_lat, I_moe = 12, 32, 32
            q_lora = int(spine_curr[f"{p}.self_attn.q_a_proj.weight"].shape[0]) if is_dsa else 32
            kv_lora = int(spine_curr[f"{p}.self_attn.kv_a_layernorm.weight"].shape[0]) if is_dsa else 32
            dsa_set = frozenset({layer_idx}) if is_dsa else frozenset({3})
            kw["cfg"] = eng.KimiK31Config(
                vocab_size=int(embed_head_weights["language_model.lm_head.weight"].shape[0]),
                hidden_size=H_dim,
                num_hidden_layers=max(4, layer_idx + 2),
                first_k_dense_replace=1,
                intermediate_size=128,
                num_attention_heads=nH,
                head_dim=D,
                q_lora_rank=q_lora,
                kv_lora_rank=kv_lora,
                qk_nope_head_dim=D,
                qk_rope_head_dim=8,
                v_head_dim=D,
                num_experts=E,
                num_experts_per_token=min(2, E),
                num_shared_experts=2,
                moe_intermediate_size=I_moe,
                routed_expert_hidden_size=D_lat,
                attn_res_block_size=2,
                dsa_layers_0idx=dsa_set,
            )
    if "device" in sig.parameters and "device" not in extra_kwargs:
        kw["device"] = torch.device("cpu")
    for k, v in extra_kwargs.items():
        if k in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            kw[k] = v
    return fn(layer_idx, spine_prev, spine_curr, spine_next, embed_head_weights, expert_weights, **kw)


def call_physically_carve_layer_and_export(
    carver_mod,
    *,
    layer_idx: int,
    plan: Any,
    spine_weights: Dict[str, torch.Tensor],
    expert_weights: Dict[str, torch.Tensor],
    out_dir: Optional[Path] = None,
    cfg: Any = None,
    dc_means: Optional[Dict[str, Any]] = None,
    q_cloud_shielded: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    fn = carver_mod.physically_carve_layer_and_export
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    if cfg is not None and not hasattr(cfg, "is_dsa_layer"):
        eng = load_lab_module(Path(carver_mod.__file__).resolve().parents[2], "kimi_layer_engine")
        cfg = cfg.to_engine_config(eng)

    dc_norm = None
    if dc_means is not None:
        dc_norm = dict(dc_means)
        if "kda_pre_o" in dc_norm and "mean_head_pre" not in dc_norm:
            dc_norm["mean_head_pre"] = dc_norm["kda_pre_o"]
        if "mean_head_pre" in dc_norm and "kda_pre_o" not in dc_norm:
            dc_norm["kda_pre_o"] = dc_norm["mean_head_pre"]

    candidates = {
        "layer_idx": layer_idx,
        "plan": plan,
        "carve_plan": plan,
        "spine_weights": spine_weights,
        "weights": spine_weights,
        "expert_weights": expert_weights,
        "expert_source": expert_weights,
        "experts": expert_weights,
        "out_dir": out_dir,
        "export_dir": out_dir,
        "cfg": cfg,
        "dc_means": dc_norm,
        "layer_dc_means": dc_norm,
        "dc_bias": dc_norm,
        "q_cloud_shielded": q_cloud_shielded,
        "Q_cloud_shielded": q_cloud_shielded,
        "file_ext": ".pt",
    }
    kw: Dict[str, Any] = {}
    for pname, param in params.items():
        if pname in candidates and candidates[pname] is not None:
            kw[pname] = candidates[pname]
        elif pname in candidates and param.default is inspect.Parameter.empty:
            kw[pname] = candidates[pname]
    if accepts_varkw and q_cloud_shielded is not None and "q_cloud_shielded" not in kw and "Q_cloud_shielded" not in kw:
        kw["q_cloud_shielded"] = q_cloud_shielded
    if accepts_varkw and dc_norm is not None and "dc_means" not in kw and "layer_dc_means" not in kw:
        kw["dc_means"] = dc_norm
    res = fn(**kw)
    if isinstance(res, dict) and "tensors" not in res and out_dir is not None:
        merged: Dict[str, torch.Tensor] = {}
        for fkey in ("spine_file", "experts_file"):
            fnm = res.get(fkey)
            if fnm:
                fp = Path(out_dir) / fnm
                if fp.exists():
                    merged.update(torch.load(fp, map_location="cpu", weights_only=True))
        res = dict(res)
        res["tensors"] = merged
    return res


# ---------------------------------------------------------------------------
# AST Static Auditors & Policy Validators (F1..F9 Anti-Cheating)
# ---------------------------------------------------------------------------

_KIMI_DSA_LAYERS_0IDX = frozenset({
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
    51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92,
})


def _eval_str_node(node: ast.AST, str_env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Resolve static string expressions including `+` concatenation, `.join([...])`, and simple vars."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and str_env is not None and node.id in str_env:
        return str_env[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_str_node(node.left, str_env)
        right = _eval_str_node(node.right, str_env)
        if left is not None and right is not None:
            return left + right
    if isinstance(node, ast.JoinedStr):
        parts: List[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue):
                sv = _eval_str_node(v.value, str_env)
                parts.append(sv if sv is not None else "{}")
        return "".join(parts)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and isinstance(node.args[0], (ast.List, ast.Tuple))
    ):
        sep = _eval_str_node(node.func.value, str_env)
        if sep is not None:
            elems = [_eval_str_node(el, str_env) for el in node.args[0].elts]
            if all(e is not None for e in elems):
                return sep.join(e for e in elems if e is not None)
    return None


def _collect_str_env_for_nodes(nodes: Iterable[ast.AST]) -> Dict[str, str]:
    env: Dict[str, str] = {}
    for node in nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = _eval_str_node(node.value, env)
            if val is not None:
                env[node.targets[0].id] = val
    return env


def _iter_string_literals(tree: ast.AST) -> List[str]:
    """Collect all literal strings AND statically resolvable concat/join/f-string expressions."""
    out: List[str] = []
    # Build per-scope string variable maps and resolve expressions across AST
    mod_env = _collect_str_env_for_nodes(getattr(tree, "body", [])) if hasattr(tree, "body") else {}
    scope_envs: List[Dict[str, str]] = [mod_env]

    def _visit(node: ast.AST, env: Dict[str, str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local_env = dict(env)
            local_env.update(_collect_str_env_for_nodes(node.body))
            for ch in ast.iter_child_nodes(node):
                _visit(ch, local_env)
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
        elif isinstance(node, (ast.BinOp, ast.JoinedStr, ast.Call)):
            resolved = _eval_str_node(node, env)
            if resolved is not None:
                out.append(resolved)
        for ch in ast.iter_child_nodes(node):
            _visit(ch, env)

    _visit(tree, scope_envs[0])
    return out


def _iter_imported_modules(tree: ast.AST, *, top_level_only: bool = False) -> List[str]:
    mods: List[str] = []
    nodes = getattr(tree, "body", []) if top_level_only else list(ast.walk(tree))
    # Track simple string variables & import_module aliases in the checked scope
    str_env = _collect_str_env_for_nodes(nodes)
    importlib_names = {"importlib"}
    import_module_aliases: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
                if alias.name == "importlib":
                    importlib_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.append(node.module)
                if node.module == "importlib":
                    for alias in node.names:
                        if alias.name == "import_module":
                            import_module_aliases.add(alias.asname or alias.name)
    for node in nodes:
        sub_nodes = [node] if top_level_only else [node]
        for sub in sub_nodes:
            # Handle top-level Expr/Assign wrapping Call if top_level_only
            calls = [sub] if isinstance(sub, ast.Call) else (
                [sub.value] if isinstance(sub, (ast.Expr, ast.Assign)) and isinstance(sub.value, ast.Call) else []
            )
            for call in calls:
                is_dyn = False
                if isinstance(call.func, ast.Name) and (call.func.id in import_module_aliases or call.func.id == "__import__"):
                    is_dyn = True
                elif (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == "import_module"
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id in importlib_names
                ):
                    is_dyn = True
                if is_dyn and call.args:
                    mod_s = _eval_str_node(call.args[0], str_env)
                    if mod_s:
                        mods.append(mod_s)
    return mods


def _collect_bool_env(nodes: Iterable[ast.AST]) -> Dict[str, bool]:
    env: Dict[str, bool] = {}
    for node in nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
                env[node.targets[0].id] = node.value.value
            elif isinstance(node.value, ast.Name) and node.value.id in env:
                env[node.targets[0].id] = env[node.value.id]
    return env


def _eval_bool_node(node: ast.AST, bool_env: Dict[str, bool]) -> Optional[bool]:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in bool_env:
        return bool_env[node.id]
    return None


def _has_tf32_true_assign(tree: ast.AST) -> bool:
    mod_env = _collect_bool_env(getattr(tree, "body", [])) if hasattr(tree, "body") else {}

    def _walk_scope(node: ast.AST, env: Dict[str, bool]) -> bool:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local_env = dict(env)
            local_env.update(_collect_bool_env(ast.walk(node)))
            env = local_env
        for sub in ast.iter_child_nodes(node):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _walk_scope(sub, env):
                    return True
                continue
            if isinstance(sub, ast.Assign):
                bval = _eval_bool_node(sub.value, env)
                if bval is True:
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Attribute) and tgt.attr == "allow_tf32":
                            return True
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name) and sub.func.id == "setattr" and len(sub.args) >= 3:
                    attr_s = _eval_str_node(sub.args[1])
                    bval = _eval_bool_node(sub.args[2], env)
                    if attr_s == "allow_tf32" and bval is True:
                        return True
            if _walk_scope(sub, env):
                return True
        return False

    return _walk_scope(tree, mod_env)


def _has_tf32_false_setup(src: str, tree: ast.AST) -> bool:
    has_matmul = False
    has_cudnn = False

    def _scan_stmts(stmts: Sequence[ast.stmt]) -> None:
        nonlocal has_matmul, has_cudnn
        for stmt in stmts:
            # Must NOT be gated inside `if torch.cuda.is_available():`
            if isinstance(stmt, ast.Assign):
                if isinstance(stmt.value, ast.Constant) and stmt.value.value is False:
                    for tgt in stmt.targets:
                        txt = ast.get_source_segment(src, tgt) or ""
                        if "matmul.allow_tf32" in txt:
                            has_matmul = True
                        if "cudnn.allow_tf32" in txt:
                            has_cudnn = True

    if hasattr(tree, "body"):
        _scan_stmts(tree.body)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "set_exact_determinism":
                _scan_stmts(node.body)
    return has_matmul and has_cudnn


def _inspect_set_exact_determinism(src: str, tree: ast.Module) -> List[str]:
    errs: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "set_exact_determinism":
            # Check for no-op / pass-only body or CUDA-gated allow_tf32=False
            uncond_matmul = False
            uncond_cudnn = False
            gated_tf32 = False
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant) and stmt.value.value is False:
                    for tgt in stmt.targets:
                        txt = ast.get_source_segment(src, tgt) or ""
                        if "matmul.allow_tf32" in txt:
                            uncond_matmul = True
                        if "cudnn.allow_tf32" in txt:
                            uncond_cudnn = True
                elif isinstance(stmt, ast.If):
                    test_txt = ast.get_source_segment(src, stmt.test) or ""
                    body_txt = ast.get_source_segment(src, stmt) or ""
                    if "allow_tf32" in body_txt and "cuda" in test_txt:
                        gated_tf32 = True
            if gated_tf32 and not (uncond_matmul and uncond_cudnn):
                errs.append("set_exact_determinism() guards allow_tf32=False inside CUDA check (must set unconditionally)")
            elif not (uncond_matmul and uncond_cudnn):
                errs.append("set_exact_determinism() is a no-op or fails to set matmul & cudnn allow_tf32=False unconditionally")
    return errs


def _build_local_call_graph(tree: ast.Module) -> Tuple[Dict[str, ast.AST], Dict[str, set[str]], set[str]]:
    """Map local top-level defs/classes -> AST node, def -> called local names, and module-level callees."""
    defs: Dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs[node.name] = node

    def _callees_in(ast_node: ast.AST) -> set[str]:
        out: set[str] = set()
        for sub in ast.walk(ast_node):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    out.add(sub.func.id)
                elif isinstance(sub.func, ast.Attribute):
                    out.add(sub.func.attr)
        return out

    graph: Dict[str, set[str]] = {nm: _callees_in(nd) for nm, nd in defs.items()}
    mod_level_calls: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.If):
            seg = ast.dump(node.test)
            if "__name__" in seg and "__main__" in seg:
                continue
        mod_level_calls.update(_callees_in(node))
    return defs, graph, mod_level_calls


def _reachable_from(roots: Iterable[str], graph: Dict[str, set[str]]) -> set[str]:
    visited: set[str] = set()
    stack = [r for r in roots if r in graph]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in graph.get(cur, ()):
            if nxt in graph and nxt not in visited:
                stack.append(nxt)
    return visited


def _strip_test_helpers_from_ast(tree: ast.Module) -> ast.Module:
    """Return production AST excluding ONLY selftest/smoke entrypoints and test-only helpers not called from production."""
    defs, graph, mod_calls = _build_local_call_graph(tree)
    test_entrypoints = {"_selftest", "selftest", "_smoke", "smoke", "run_selftest", "run_smoke"}

    # Production roots: all functions except explicit selftest/smoke entrypoints and main()
    prod_roots = [nm for nm in defs if nm not in test_entrypoints and nm != "main"]
    prod_reachable = _reachable_from(prod_roots, graph) | _reachable_from(mod_calls, graph)

    # Also check main() excluding `if args.selftest:` / `if args.smoke:` branches
    main_node = defs.get("main")
    kept_main: Optional[ast.stmt] = None
    if isinstance(main_node, ast.FunctionDef):
        main_prod_body: List[ast.stmt] = []
        for stmt in main_node.body:
            if isinstance(stmt, ast.If):
                test_dump = ast.dump(stmt.test)
                if "selftest" in test_dump or "smoke" in test_dump:
                    # Still scan orelse if any
                    if stmt.orelse:
                        main_prod_body.extend(stmt.orelse)
                    continue
            main_prod_body.append(stmt)
        kept_main = ast.FunctionDef(
            name=main_node.name,
            args=main_node.args,
            body=main_prod_body or [ast.Pass()],
            decorator_list=main_node.decorator_list,
            returns=main_node.returns,
        )
        for sub in ast.walk(kept_main):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in graph:
                prod_reachable |= _reachable_from([sub.func.id], graph)

    kept: List[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "main" and kept_main is not None:
                kept.append(kept_main)
                continue
            if node.name in test_entrypoints:
                continue
            # Only skip helper if it is NOT reachable from production AND appears to be a test helper
            if node.name not in prod_reachable:
                test_reachable = _reachable_from(test_entrypoints, graph)
                if node.name in test_reachable:
                    continue
        elif isinstance(node, ast.If):
            seg = ast.dump(node.test)
            if "__name__" in seg and "__main__" in seg:
                continue
        kept.append(node)
    return ast.Module(body=kept, type_ignores=[])


def validate_ast_policy_for_file(path: Path) -> List[str]:
    """Run strict requirement-driven AST anti-cheating & zero-leakage checks on one Sprint-2 file.
    Returns list of violation strings (empty == PASS).
    """
    violations: List[str] = []
    name = path.name
    if not path.exists():
        return [f"Missing required Sprint-2 file: {path}"]
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    defs, call_graph, _ = _build_local_call_graph(tree)

    # Rule 1: No TF32=True anywhere in audited modules
    if _has_tf32_true_assign(tree):
        violations.append(f"{name}: sets allow_tf32 = True (must be False)")

    for err in _inspect_set_exact_determinism(src, tree):
        violations.append(f"{name}: {err}")

    if name in (
        "pure_weight_branch_mesh.py",
        "pure_cut_kimi_carver.py",
        "sprint2_stage1_branch_mesh_lab.py",
        "sprint2_stage2_parallel_pure_cut.py",
        "sprint2_stage3_unseen_certify.py",
    ):
        has_local_tf32 = _has_tf32_false_setup(src, tree)
        calls_set_det = any(
            isinstance(n, ast.Call)
            and ((isinstance(n.func, ast.Name) and n.func.id == "set_exact_determinism")
                 or (isinstance(n.func, ast.Attribute) and n.func.attr == "set_exact_determinism"))
            for n in ast.walk(tree)
        )
        if not (has_local_tf32 or calls_set_det):
            violations.append(f"{name}: missing TF32=False determinism configuration")

    # Rule 2: No urllib in hf_range_fetcher raw_shard path (including reachable helper functions)
    if name == "hf_range_fetcher.py":
        raw_roots = {"download_full_shard_raw", "SubprocessShardPrefetcher"}
        reachable_raw = _reachable_from(raw_roots, call_graph)
        # Check main()'s raw_shard branch callees as well
        main_nd = defs.get("main")
        has_raw_shard_handler = False
        if isinstance(main_nd, ast.FunctionDef):
            main_seg = ast.get_source_segment(src, main_nd) or ""
            if "raw_shard" in main_seg:
                has_raw_shard_handler = True
            for sub in ast.walk(main_nd):
                if isinstance(sub, ast.If):
                    tseg = ast.get_source_segment(src, sub.test) or ""
                    if "raw_shard" in tseg:
                        for call in ast.walk(sub):
                            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                                reachable_raw |= _reachable_from([call.func.id], call_graph)
                        if "urllib" in (ast.get_source_segment(src, sub) or ""):
                            violations.append(f"{name}: main() raw_shard path must not use urllib")
        if isinstance(main_nd, ast.FunctionDef) and not has_raw_shard_handler:
            violations.append(f"{name}: main() missing raw_shard mode handler")

        for fn_nm in sorted(reachable_raw):
            nd = defs.get(fn_nm)
            if nd is None:
                continue
            for m in _iter_imported_modules(nd, top_level_only=False):
                if m.split(".")[0] == "urllib":
                    violations.append(f"{name}:{fn_nm}: forbids urllib import in raw_shard path ({m})")
            for sub in ast.walk(nd):
                if isinstance(sub, ast.Name) and sub.id == "urllib":
                    violations.append(f"{name}:{fn_nm}: forbids urllib in raw_shard path")
                elif isinstance(sub, ast.Attribute) and sub.attr == "urlopen":
                    violations.append(f"{name}:{fn_nm}: forbids urlopen in raw_shard path")

    # Rule 3: No top-level safetensors/transformers imports (+ no transformers anywhere or safetensors in selftest/smoke for local modules)
    if name in (
        "hf_range_fetcher.py",
        "kimi_layer_engine.py",
        "mxfp4_ops.py",
        "pure_weight_branch_mesh.py",
        "pure_cut_kimi_carver.py",
    ):
        top_mods = _iter_imported_modules(tree, top_level_only=True)
        for m in top_mods:
            root_m = m.split(".")[0]
            if root_m in ("safetensors", "transformers"):
                violations.append(f"{name}: forbids top-level import of {m}")
        if name in ("mxfp4_ops.py", "pure_weight_branch_mesh.py", "pure_cut_kimi_carver.py"):
            for m in _iter_imported_modules(tree, top_level_only=False):
                if m.split(".")[0] == "transformers":
                    violations.append(f"{name}: forbids importing transformers ({m})")
            for fn_nm in ("_selftest", "selftest", "run_selftest", "_smoke", "smoke", "run_smoke"):
                nd = defs.get(fn_nm)
                if nd is not None:
                    for m in _iter_imported_modules(nd, top_level_only=False):
                        if m.split(".")[0] in ("safetensors", "transformers"):
                            violations.append(f"{name}:{fn_nm}: forbids {m} inside self-test/smoke")

    # Rule 4: No scipy / sklearn in Sprint-2 compute/carve/eval modules
    if name in (
        "pure_weight_branch_mesh.py",
        "pure_cut_kimi_carver.py",
        "sprint2_stage1_branch_mesh_lab.py",
        "sprint2_stage2_parallel_pure_cut.py",
        "sprint2_stage3_unseen_certify.py",
    ):
        all_mods = _iter_imported_modules(tree, top_level_only=False)
        for m in all_mods:
            root_m = m.split(".")[0]
            if root_m in ("scipy", "sklearn"):
                violations.append(f"{name}: forbids importing {m} (pure PyTorch required)")

    # Rule 5: Zero prompt probing & zero trace harvesting in zero-text & Stage 1 modules
    if name in (
        "pure_weight_branch_mesh.py",
        "pure_cut_kimi_carver.py",
        "sprint2_stage2_parallel_pure_cut.py",
    ):
        all_mods = _iter_imported_modules(tree, top_level_only=False)
        for m in all_mods:
            if any(bad in m for bad in ("four_ring_probe_suite", "phase3d_public_benchmark_eval", "stage2_four_ring_anatomy_audit")):
                violations.append(f"{name}: forbids importing prompt/eval module {m}")
        lits = [s.lower() for s in _iter_string_literals(tree)]
        forbidden_lits = (
            "stage2_4ring_ledger", "four_ring_suite", "half_b", "half_a",
            "gsm8k", "arc_challenge", "cruxeval_o", "hotpot_qa", "squad_v2", "trivia_qa",
            "discovery_path_train_250", "trivia_qa_train_600",
            "openrouter", "openai", "anthropic",
        )
        for lit in lits:
            for bad in forbidden_lits:
                if bad in lit:
                    violations.append(f"{name}: forbids prompt/benchmark/API reference '{bad}' in string literal")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                call_src = ast.get_source_segment(src, node.func) or ""
                if any(b in call_src for b in ("AutoTokenizer", "from_pretrained", "greedy_gen")):
                    violations.append(f"{name}: forbids tokenizer/generation call {call_src}")
                if isinstance(node.func, ast.Attribute) and node.func.attr == "encode":
                    recv = ast.get_source_segment(src, node.func.value) or ""
                    if "tok" in recv.lower():
                        violations.append(f"{name}: forbids tokenizer.encode call {call_src}")

    if name == "sprint2_stage1_branch_mesh_lab.py":
        all_mods = _iter_imported_modules(tree, top_level_only=False)
        for m in all_mods:
            if any(bad in m for bad in ("phase3d_public_benchmark_eval", "stage2_four_ring_anatomy_audit")):
                violations.append(f"{name}: forbids importing prompt/eval module {m}")
            # `four_ring_probe_suite` is allowed solely for token-offset indexing of pre-saved replay_inputs
            if "four_ring_probe_suite" in m:
                allowed_callers = {"build_suite_token_index"}
                for node in tree.body:
                    if isinstance(node, ast.FunctionDef) and node.name not in allowed_callers:
                        fseg = ast.get_source_segment(src, node) or ""
                        if "build_four_ring_suite" in fseg or "four_ring_probe_suite" in fseg:
                            violations.append(f"{name}:{node.name}: forbids using four_ring_probe_suite outside build_suite_token_index")
        lits = [s.lower() for s in _iter_string_literals(tree)]
        for lit in lits:
            for bad in HELD_OUT_BENCHMARK_NAMES + TRAIN_BENCHMARK_NAMES + ("four_ring_suite", "openrouter", "openai", "anthropic"):
                if bad in lit:
                    violations.append(f"{name}: forbids benchmark/API reference '{bad}'")
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                fn_nm = node.name.lower()
                is_tok_indexer = fn_nm == "build_suite_token_index"
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        call_src = ast.get_source_segment(src, sub.func) or ""
                        if "greedy_gen" in call_src:
                            violations.append(f"{name}:{node.name}: forbids generation call {call_src}")
                        if is_tok_indexer and any(b in call_src for b in (
                            "compute_layer_branch_mesh", "select_pure_cut_plan",
                            "physically_carve_layer_and_export", "run_kda_attention",
                            "run_gated_dsa_attention", "run_latent_moe",
                        )):
                            violations.append(f"{name}:{node.name}: token indexer must not call model/discovery/carver {call_src}")
                        if not is_tok_indexer:
                            if any(b in call_src for b in ("AutoTokenizer", "from_pretrained")):
                                violations.append(f"{name}:{node.name}: forbids tokenizer call {call_src}")
                            if isinstance(sub.func, ast.Attribute) and sub.func.attr == "encode":
                                recv = ast.get_source_segment(src, sub.func.value) or ""
                                if "tok" in recv.lower():
                                    violations.append(f"{name}:{node.name}: forbids tokenizer.encode call {call_src}")

    # Rule 6: Stage 1 blind-grading isolation (with local taint tracking)
    if name == "sprint2_stage1_branch_mesh_lab.py":
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                fn_lits = [s.lower() for s in _iter_string_literals(node)]
                nm = node.name.lower()
                is_blind_fn = (
                    any(g in nm for g in ("grade", "blind", "posthoc", "half_b_eval"))
                    and not any(bad_nm in nm for bad_nm in ("run_stage1", "discover", "select", "carve", "compute", "lock_stage1_gate"))
                )
                is_uva_runner = nm in ("run_uva", "main")
                if any("stage2_4ring_ledger" in s for s in fn_lits):
                    if not (is_blind_fn or is_uva_runner):
                        violations.append(f"{name}:{node.name}: ledger access outside blind-grading function")
                # Taint-track local variables assigned from ledger/half_b/grade calls
                tainted: set[str] = set()
                ledger_vars: set[str] = set()
                str_env = _collect_str_env_for_nodes(node.body)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign):
                        rhs_src = (ast.get_source_segment(src, sub.value) or "").lower()
                        rhs_str = (_eval_str_node(sub.value, str_env) or "").lower()
                        is_grade_call = (
                            isinstance(sub.value, ast.Call)
                            and any(g in (ast.get_source_segment(src, sub.value.func) or "").lower() for g in ("grade", "blind"))
                        )
                        is_ledger_rhs = (not is_grade_call) and (
                            "stage2_4ring_ledger" in rhs_src
                            or "stage2_4ring_ledger" in rhs_str
                            or any(isinstance(n, ast.Name) and n.id in ledger_vars for n in ast.walk(sub.value))
                        )
                        rhs_tainted = (
                            is_ledger_rhs
                            or any(b in rhs_src or b in rhs_str for b in ("half_b", "half_a", "ring_label", "blind_grade"))
                            or any(isinstance(n, ast.Name) and n.id in tainted for n in ast.walk(sub.value))
                        )
                        if is_ledger_rhs:
                            for tgt in sub.targets:
                                if isinstance(tgt, ast.Name):
                                    ledger_vars.add(tgt.id)
                        if rhs_tainted:
                            for tgt in sub.targets:
                                if isinstance(tgt, ast.Name):
                                    tainted.add(tgt.id)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        cname = ast.get_source_segment(src, sub.func) or ""
                        arg_names = {n.id for a in list(sub.args) + [kw.value for kw in sub.keywords] for n in ast.walk(a) if isinstance(n, ast.Name)}
                        if is_uva_runner and (arg_names & ledger_vars):
                            if not any(g in cname.lower() for g in ("grade", "blind")):
                                violations.append(f"{name}:{node.name}: passes stage2_4ring_ledger variable into non-grading call {cname}")
                        if any(fn_k in cname for fn_k in ("compute_layer_branch_mesh", "select_pure_cut_plan", "physically_carve_layer_and_export")):
                            arg_src = (ast.get_source_segment(src, sub) or "").lower()
                            if any(b in arg_src for b in ("ledger", "half_b", "half_a", "ring_label")) or (arg_names & tainted):
                                violations.append(f"{name}:{node.name}: passes ledger/Half-B into pure-weight discovery/selection")
                if "lock_stage1_gate" in nm:
                    # Gate must never read frontier half_b metrics to choose thresholds
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Subscript):
                            sl_txt = (ast.get_source_segment(src, sub.slice) or "").lower()
                            if "half_b" in sl_txt:
                                violations.append(f"{name}:{node.name}: forbids reading half_b inside threshold locking")

    # Rule 7: Stage 3 zero-HF-download & zero-Pure-Cut-recarve (allowing matched_control helper)
    if name == "sprint2_stage3_unseen_certify.py":
        all_mods = _iter_imported_modules(tree, top_level_only=False)
        for m in all_mods:
            if m.split(".")[0] == "urllib":
                violations.append(f"{name}: forbids urllib ({m})")
        carve_aliases = {"physically_carve_layer_and_export"}
        banned_hf_syms = {
            "download_metadata_and_headers",
            "download_always_on_spine",
            "download_layer_experts",
            "download_full_shard_raw",
            "SubprocessShardPrefetcher",
            "HF_BASE",
        }
        hf_mod_aliases: set[str] = set()
        req_aliases = {"requests"}
        req_sessions: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if al.name == "hf_range_fetcher":
                        hf_mod_aliases.add(al.asname or al.name)
                    if al.name == "requests":
                        req_aliases.add(al.asname or al.name)
            elif isinstance(node, ast.ImportFrom) and node.module == "hf_range_fetcher":
                for al in node.names:
                    if al.name in banned_hf_syms:
                        violations.append(f"{name}: forbids importing {al.name} from hf_range_fetcher")
            elif isinstance(node, ast.ImportFrom) and node.module == "pure_cut_kimi_carver":
                for al in node.names:
                    if al.name == "physically_carve_layer_and_export":
                        carve_aliases.add(al.asname or al.name)
            elif isinstance(node, ast.Assign):
                rhs_s = ast.get_source_segment(src, node.value) or ""
                if any(f"{rq}.Session" in rhs_s for rq in req_aliases):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            req_sessions.add(tgt.id)

        # Check network calls across whole AST
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                call_src = ast.get_source_segment(src, node.func) or ""
                if isinstance(node.func, ast.Attribute):
                    recv_s = ast.get_source_segment(src, node.func.value) or ""
                    if recv_s in hf_mod_aliases and node.func.attr in banned_hf_syms:
                        violations.append(f"{name}: forbids hf_range_fetcher.{node.func.attr}")
                    if node.func.attr in ("get", "post", "request", "urlopen"):
                        if (
                            any(rq in recv_s for rq in req_aliases)
                            or recv_s in req_sessions
                            or "Session(" in recv_s
                            or "urllib" in recv_s
                        ):
                            violations.append(f"{name}: forbids network HTTP call {call_src} in Stage 3 unseen certification")
                elif isinstance(node.func, ast.Name) and node.func.id == "urlopen":
                    violations.append(f"{name}: forbids urlopen in Stage 3 unseen certification")

        # Scope physically_carve_layer_and_export (including aliases): forbidden for Pure-Cut Core, allowed ONLY inside matched_control/ctrl helper
        def _check_carve_calls_in(ast_node: ast.AST, enclosing_fn: Optional[str]) -> None:
            for sub in ast.walk(ast_node):
                if isinstance(sub, ast.Call):
                    fn_id = sub.func.id if isinstance(sub.func, ast.Name) else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                    if fn_id in carve_aliases:
                        fn_low = (enclosing_fn or "").lower()
                        is_ctrl_scope = (
                            ("matched_control" in fn_low or "control" in fn_low or "ctrl" in fn_low)
                            and "pure_cut" not in fn_low
                            and "core" not in fn_low
                        )
                        call_full = (ast.get_source_segment(src, sub) or "").lower()
                        if not is_ctrl_scope or "pure_cut" in call_full:
                            violations.append(
                                f"{name}: forbids {fn_id} outside matched-control helper (Pure-Cut Core must load read-only from disk)"
                            )

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _check_carve_calls_in(node, node.name)
            else:
                _check_carve_calls_in(node, None)

        lits = [s.lower() for s in _iter_string_literals(tree)]
        if any("huggingface.co" in s for s in lits):
            violations.append(f"{name}: forbids HuggingFace URL in Stage 3")

    # Rule 8: Zero coarsening / merging / weight smashing
    if name in ("pure_cut_kimi_carver.py", "sprint2_stage2_parallel_pure_cut.py"):
        dq_aliases = {"dequantize_mxfp4", "dequantize_mxfp4_batch"}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                fn_nm = node.name.lower()
                if any(b in fn_nm for b in ("quantize_mxfp4", "pack_mxfp4", "requantize", "coarsen", "merge_experts", "kmeans", "_repack_4bit")):
                    violations.append(f"{name}:{node.name}: forbids coarsening/merging/requantizing helper")
            if isinstance(node, ast.ImportFrom) and node.module == "mxfp4_ops":
                for al in node.names:
                    if al.name in ("dequantize_mxfp4", "dequantize_mxfp4_batch"):
                        dq_aliases.add(al.asname or al.name)
        if name == "pure_cut_kimi_carver.py":
            cut_roots = _reachable_from(("physically_carve_layer_and_export", "physically_cut_cloud_branches"), call_graph)
            for fn_nm in sorted(cut_roots):
                nd = defs.get(fn_nm)
                if nd is None:
                    continue
                for sub in ast.walk(nd):
                    if isinstance(sub, ast.Call):
                        cid = sub.func.id if isinstance(sub.func, ast.Name) else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                        if cid in dq_aliases:
                            violations.append(f"{name}:{fn_nm}: forbids {cid} during physical carving (must copy MXFP4 bit-for-bit)")
                        if cid in ("_repack_4bit", "pack_mxfp4", "quantize_mxfp4"):
                            violations.append(f"{name}:{fn_nm}: forbids repacking {cid}")
                        if isinstance(sub.func, ast.Attribute) and sub.func.attr == "mean":
                            seg = (ast.get_source_segment(src, sub) or "").lower()
                            if "dim=0" in seg.replace(" ", "") and ("expert" in (ast.get_source_segment(src, nd) or "").lower()):
                                violations.append(f"{name}:{fn_nm}: forbids expert averaging (.mean(dim=0))")

    # Rule 9: Zero random seeds in production code paths (including Stage 1; no blanket synthetic_* exemption)
    if name in (
        "pure_weight_branch_mesh.py",
        "pure_cut_kimi_carver.py",
        "sprint2_stage1_branch_mesh_lab.py",
        "sprint2_stage2_parallel_pure_cut.py",
        "sprint2_stage3_unseen_certify.py",
    ):
        prod_tree = _strip_test_helpers_from_ast(tree)
        prod_src = src
        for node in ast.walk(prod_tree):
            if isinstance(node, ast.Call):
                call_src = ast.get_source_segment(prod_src, node.func) or ""
                if any(
                    bad in call_src
                    for bad in (
                        "torch.rand", "torch.randn", "torch.randint", "torch.randperm",
                        "np.random", "default_rng", "random.choice", "random.shuffle",
                        "manual_seed",
                    )
                ):
                    violations.append(f"{name}: forbids random seed/RNG call '{call_src}' in production code")

    return violations


# ---------------------------------------------------------------------------
# GEMINI.md, Stage 1/2/3 JSON, Visuals, Report & Git Validators
# ---------------------------------------------------------------------------

def validate_gemini_policy(gemini_path: Path) -> List[str]:
    errs: List[str] = []
    if not gemini_path.exists():
        return [f"Missing GEMINI.md at {gemini_path}"]
    txt = gemini_path.read_text(encoding="utf-8")
    low = txt.lower()

    # Active work lives section
    if "where active work lives" not in low or "research/kimi_k31_lab/" not in txt:
        errs.append("GEMINI.md must register research/kimi_k31_lab/ under 'Where active work lives'")

    # Pure-Cut + Branch-Mesh Law
    for term in ("pure-cut", "branch-mesh", "shared experts", "routed experts"):
        if term not in low:
            errs.append(f"GEMINI.md missing Pure-Cut + Branch-Mesh Law term: {term}")
    if "bit-for-bit" not in low:
        errs.append("GEMINI.md must require keeping surviving Reasoning weights bit-for-bit original")
    if "dc" not in low and "steady-state" not in low:
        errs.append("GEMINI.md must preserve zero-text steady-state (DC) bias calibration")

    # Explicit bans
    for ban in ("prompt-probing", "trace harvesting", "coarsening", "merging", "weight smashing"):
        if ban.replace("-", " ") not in low.replace("-", " "):
            errs.append(f"GEMINI.md must explicitly ban '{ban}'")

    # Legacy badge on neuron-tree-theory
    ntt_lines = [ln for ln in txt.splitlines() if "neuron-tree-theory" in ln]
    if not ntt_lines:
        errs.append("GEMINI.md missing neuron-tree-theory entry")
    else:
        for ln in ntt_lines:
            l_low = ln.lower()
            if not ("legacy" in l_low or "archived" in l_low):
                errs.append(f"GEMINI.md lists neuron-tree-theory without archived/legacy badge: {ln}")

    # Standing hygiene preservation
    for req in ("hard jargon gate", "3-check claim gate", "tf32=false", "0.0", "a16", "rtx_4000", "rtx_2080ti", "a4000", "tesla_p100", "gtx_1080ti", "git hygiene"):
        if req not in low:
            errs.append(f"GEMINI.md missing standing hygiene requirement: {req}")

    # No contradictory endorsement of coarsening or probing for Kimi
    for line in txt.splitlines():
        ll = line.lower()
        if "kimi" in ll and ("use coarsening" in ll or "apply coarsening" in ll or "prompt-probing treadmill" in ll):
            if "ban" not in ll and "never" not in ll and "zero" not in ll:
                errs.append(f"GEMINI.md has conflicting Kimi policy: {line}")

    return errs


def _deep_find(
    obj: Any,
    candidate_keys: Sequence[str],
    *,
    skip_keys: Sequence[str] = (),
    pred: Optional[Callable[[Any], bool]] = None,
) -> Tuple[bool, Any]:
    """Search nested dicts flexibly for any matching key in `candidate_keys`."""
    if isinstance(obj, dict):
        for k in candidate_keys:
            if k in obj and (pred is None or pred(obj[k])):
                return True, obj[k]
        for k, v in obj.items():
            if k in skip_keys:
                continue
            found, val = _deep_find(v, candidate_keys, skip_keys=skip_keys, pred=pred)
            if found:
                return True, val
    elif isinstance(obj, list):
        for item in obj:
            found, val = _deep_find(item, candidate_keys, skip_keys=skip_keys, pred=pred)
            if found:
                return True, val
    return False, None


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_stage1_json(data: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    prov = data.get("provenance") if isinstance(data.get("provenance"), dict) else data

    # Provenance flags (top-level or nested `provenance`, supporting `tf32: False` and `random_seeds: 0`)
    f_text, v_text = _deep_find(prov, ("zero_external_text", "zero_text", "zero_prompts"))
    if not f_text or v_text is not True:
        errs.append("Stage 1 JSON missing/false provenance flag: zero_external_text / zero_prompts")

    f_tf, v_tf = _deep_find(prov, ("tf32_disabled", "tf32_false", "tf32"))
    tf32_ok = (f_tf and ((v_tf is True and ("tf32_disabled" in prov or "tf32_false" in prov or _deep_find(data, ("tf32_disabled", "tf32_false"))[1] is True)) or (v_tf is False)))
    # Check key specificity if `tf32` vs `tf32_disabled`
    found_tfd, v_tfd = _deep_find(data, ("tf32_disabled", "tf32_false"))
    found_tf, v_tf_raw = _deep_find(data, ("tf32",))
    if not ((found_tfd and v_tfd is True) or (found_tf and v_tf_raw is False)):
        errs.append("Stage 1 JSON missing/false provenance flag: tf32_disabled (or tf32: false)")

    found_zrs, v_zrs = _deep_find(data, ("zero_random_seeds", "no_random_seeds"))
    found_rs, v_rs = _deep_find(data, ("random_seeds",))
    if not ((found_zrs and v_zrs is True) or (found_rs and not isinstance(v_rs, bool) and v_rs == 0)):
        errs.append("Stage 1 JSON missing/false provenance flag: zero_random_seeds (or random_seeds: 0)")

    found_layers, layers = _deep_find(
        data,
        ("layers_analyzed", "layers", "probe_layers"),
        skip_keys=("per_signal", "blind_half_b_grading", "frontier_sweep"),
        pred=lambda v: isinstance(v, list),
    )
    if not found_layers or not isinstance(layers, list):
        errs.append("Stage 1 JSON missing layers_analyzed list")
    else:
        int_layers = sorted(int(x) for x in layers)
        if int_layers != [4, 12, 44, 72, 92]:
            errs.append(f"Stage 1 layers_analyzed must be [4, 12, 44, 72, 92], got {int_layers}")

    found_hb, hb = _deep_find(data, ("blind_half_b_grading", "half_b_grading", "half_b_signal_breakout"))
    if not found_hb or not isinstance(hb, dict):
        errs.append("Stage 1 JSON missing blind_half_b_grading")
    else:
        sig_container = hb.get("per_signal") if isinstance(hb.get("per_signal"), dict) else hb
        required_signals = (
            "trunk_in",
            "trunk_out",
            "branch_chain",
            "h2e",
            "door",
            "act2",
            "act1",
            "inside",
            "combined",
        )
        for sig in required_signals:
            matched_ok = False
            for k, v in sig_container.items():
                if sig in str(k).lower():
                    if _is_finite_num(v):
                        matched_ok = True
                        break
                    if isinstance(v, dict) and any(_is_finite_num(sv) for sv in v.values()):
                        matched_ok = True
                        break
            if not matched_ok and sig == "combined":
                for ck in ("combined_auroc", "aggregate_auroc", "mean_auroc", "combined_spearman"):
                    if ck in hb and _is_finite_num(hb[ck]):
                        matched_ok = True
                        break
            if not matched_ok:
                errs.append(f"Stage 1 blind_half_b_grading missing numeric signal breakout for '{sig}'")

        auroc_val = None
        for ak in ("combined_auroc", "aggregate_auroc", "mean_auroc"):
            if ak in hb and _is_finite_num(hb[ak]):
                auroc_val = float(hb[ak])
                break
        if auroc_val is None and isinstance(sig_container.get("combined"), dict):
            for ak in ("auroc", "combined_auroc"):
                if ak in sig_container["combined"] and _is_finite_num(sig_container["combined"][ak]):
                    auroc_val = float(sig_container["combined"][ak])
                    break
        if auroc_val is None:
            found_a, a_raw = _deep_find(hb, ("combined_auroc", "aggregate_auroc", "mean_auroc"), skip_keys=("per_signal",))
            if found_a and _is_finite_num(a_raw):
                auroc_val = float(a_raw)
        if auroc_val is None or auroc_val <= 0.58:
            errs.append(f"Stage 1 combined Half-B AUROC must strictly beat Sprint-1 floor 0.58, got {auroc_val}")

    found_sw, sweep = _deep_find(data, ("frontier_sweep", "pure_cut_frontier"))
    if not found_sw or not sweep:
        errs.append("Stage 1 JSON missing frontier_sweep")
    else:
        sw_items = sweep if isinstance(sweep, list) else list(sweep.values()) if isinstance(sweep, dict) else []
        has_zero_id = False
        has_90 = False
        has_qcloud_true = False
        has_dcbias_true = False
        for item in sw_items:
            if isinstance(item, dict):
                pct = item.get("cut_pct", item.get("cut_frac", item.get("expert_cut_frac")))
                if pct in (0, 0.0):
                    id_diff = item.get("max_diff", item.get("identity_diff", item.get("fidelity_diff", -1.0)))
                    if _is_finite_num(id_diff) and float(id_diff) == 0.0:
                        has_zero_id = True
                if pct in (90, 0.9, 90.0):
                    has_90 = True
                if any(item.get(qk) is True for qk in ("q_cloud_shielded", "use_q_cloud_shielded", "q_cloud")):
                    has_qcloud_true = True
                if any(item.get(dk) is True for dk in ("dc_bias", "use_dc_bias", "dc_calibration")):
                    has_dcbias_true = True
        if not has_zero_id:
            errs.append("Stage 1 frontier_sweep missing exact 0.0 identity check at 0% cut")
        if not has_90:
            errs.append("Stage 1 frontier_sweep must span 0% through 90%")
        if not has_qcloud_true:
            errs.append("Stage 1 frontier_sweep missing row with q_cloud_shielded=True")
        if not has_dcbias_true:
            errs.append("Stage 1 frontier_sweep missing row with dc_bias=True")

    found_l12, l12_cut = _deep_find(data, ("l12_narrow_heads_cut", "l12_control_bus_cut"))
    if not found_l12 or int(l12_cut) != 0:
        errs.append(f"Stage 1 must enforce l12_narrow_heads_cut == 0, got {l12_cut}")

    gate_obj = data.get("locked_policy") or data.get("gate") or data
    found_fid, fid = _deep_find(gate_obj, ("locked_layer_fidelity", "reasoning_openbook_fidelity", "layer_fidelity"))
    if not found_fid or not _is_finite_num(fid) or float(fid) < 1.0:
        errs.append(f"Stage 1 gate requires 100% (1.0) Reasoning/Open-Book layer fidelity, got {fid}")

    return errs


def validate_stage2_json(data: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    skip_pl = ("per_layer", "layers_manifest", "layer_manifests")
    checks = (
        ("n_layers", ("n_layers", "total_layers"), 93),
        ("n_moe_layers", ("n_moe_layers", "moe_layers"), 92),
        ("total_routed_experts", ("total_routed_experts", "total_branches"), 82432),
        ("total_attention_heads", ("total_attention_heads", "total_heads"), 8928),
        ("total_shared_switches", ("total_shared_switches", "total_switches"), 565248),
    )
    for label, aliases, expected in checks:
        found, val = _deep_find(data, aliases, skip_keys=skip_pl)
        if not found or int(val) != expected:
            errs.append(f"Stage 2 census mismatch for {label}: expected {expected}, got {val}")

    for label, aliases, expected in (
        ("n_nan", ("n_nan", "nan_count"), 0),
        ("n_inf", ("n_inf", "inf_count"), 0),
    ):
        found, val = _deep_find(data, aliases, skip_keys=skip_pl)
        if not found or int(val) != expected:
            errs.append(f"Stage 2 finite check failed for {label}: got {val}")

    for label, aliases in (
        ("reload_max_diff", ("reload_max_diff", "reload_parity_diff")),
        ("kept_mxfp4_bitwise_diff", ("kept_mxfp4_bitwise_diff", "mxfp4_bitwise_diff")),
    ):
        found, val = _deep_find(data, aliases, skip_keys=skip_pl)
        if not found or not _is_finite_num(val) or float(val) != 0.0:
            errs.append(f"Stage 2 exact parity check failed for {label}: got {val}")

    for label, aliases in (
        ("l12_narrow_heads_cut", ("l12_narrow_heads_cut",)),
        ("dsa_heads_cut", ("dsa_heads_cut",)),
        ("placeholder_heads_cut", ("placeholder_heads_cut",)),
        ("early_act1_switches_cut", ("early_act1_switches_cut",)),
    ):
        found, val = _deep_find(data, aliases, skip_keys=skip_pl)
        if not found or int(val) != 0:
            errs.append(f"Stage 2 shield violated for {label}: got {val}")

    q_overlaps: List[float] = []
    found_q_top, q_ov_top = _deep_find(data, ("max_q_prot_overlap", "q_prot_max_overlap", "prot_max_overlap"), skip_keys=skip_pl)
    if found_q_top and _is_finite_num(q_ov_top):
        q_overlaps.append(float(q_ov_top))

    found_per, per_layers = _deep_find(data, ("per_layer", "layers_manifest", "layer_manifests"))
    if not found_per or not isinstance(per_layers, list) or len(per_layers) < 92:
        errs.append(f"Stage 2 per_layer manifest missing or incomplete (len={len(per_layers) if isinstance(per_layers, list) else None})")
    else:
        seen_layers: set[int] = set()
        kept_counts: List[int] = []
        for linfo in per_layers:
            if not isinstance(linfo, dict):
                errs.append("Stage 2 per_layer entry must be dict")
                continue
            lidx = int(linfo.get("layer_idx", -1))
            if lidx < 0 or lidx > 92:
                errs.append(f"Stage 2 invalid layer_idx in per_layer: {lidx}")
                continue
            if lidx in seen_layers:
                errs.append(f"Stage 2 duplicate layer_idx in per_layer: {lidx}")
            seen_layers.add(lidx)

            # Row finite checks
            for fkey in ("n_nan", "nan_count", "n_inf", "inf_count"):
                if fkey in linfo and int(linfo[fkey]) != 0:
                    errs.append(f"Stage 2 layer {lidx} non-zero {fkey}={linfo[fkey]}")

            # Collect row Q_prot overlap
            for qk in ("max_q_prot_overlap", "q_prot_max_overlap", "prot_max_overlap"):
                if qk in linfo:
                    if not _is_finite_num(linfo[qk]):
                        errs.append(f"Stage 2 layer {lidx} non-finite {qk}={linfo[qk]}")
                    else:
                        q_overlaps.append(float(linfo[qk]))

            # Shield checks directly on per_layer rows
            if lidx == 12 or lidx in _KIMI_DSA_LAYERS_0IDX:
                orig_h = int(linfo.get("orig_heads", linfo.get("num_heads_orig", 96)))
                for hk in ("kept_heads", "kept_kda_heads", "keep_kda_heads"):
                    if hk in linfo:
                        kh = linfo[hk]
                        kh_cnt = len(kh) if isinstance(kh, list) else int(kh)
                        if kh_cnt != orig_h:
                            errs.append(f"Stage 2 layer {lidx} shield violated: {hk}={kh_cnt} != {orig_h}")
                for chk in ("cut_heads", "cut_kda_heads"):
                    if chk in linfo:
                        ch = linfo[chk]
                        ch_cnt = len(ch) if isinstance(ch, list) else int(ch)
                        if ch_cnt != 0:
                            errs.append(f"Stage 2 layer {lidx} shield violated: {chk}={ch_cnt} != 0")

            if 1 <= lidx < 62:
                orig_sh = int(linfo.get("orig_shared_switches", linfo.get("num_shared_orig", 6144)))
                for shk in ("kept_shared_switches", "keep_shared_switches"):
                    if shk in linfo:
                        ks = linfo[shk]
                        ks_cnt = len(ks) if isinstance(ks, list) else int(ks)
                        if ks_cnt != orig_sh:
                            errs.append(f"Stage 2 layer {lidx} early shared shield violated: {shk}={ks_cnt} != {orig_sh}")
                for cshk in ("cut_shared_switches", "cut_switches"):
                    if cshk in linfo:
                        cs = linfo[cshk]
                        cs_cnt = len(cs) if isinstance(cs, list) else int(cs)
                        if cs_cnt != 0:
                            errs.append(f"Stage 2 layer {lidx} early shared shield violated: {cshk}={cs_cnt} != 0")

            if lidx >= 1:
                ke = linfo.get(
                    "keep_eids",
                    linfo.get("kept_expert_ids", linfo.get("kept_experts", linfo.get("num_experts_kept"))),
                )
                if isinstance(ke, list):
                    kept_counts.append(len(ke))
                elif isinstance(ke, int) and not isinstance(ke, bool):
                    kept_counts.append(ke)

        missing_moe = sorted(set(range(1, 93)) - seen_layers)
        if missing_moe:
            errs.append(f"Stage 2 per_layer missing MoE layers: {missing_moe[:10]} (total {len(missing_moe)})")
        if len(kept_counts) < 92:
            errs.append(f"Stage 2 expected >= 92 MoE layer keep_eids/kept_expert_ids counts, got {len(kept_counts)}")
        elif len(set(kept_counts)) <= 1:
            errs.append("Stage 2 kept expert counts are identical across all 92 MoE layers (artificial uniform cap forbidden)")

    if not q_overlaps or max(q_overlaps) >= 1e-6:
        errs.append(f"Stage 2 Q_prot overlap must be < 1e-6 across all layers, got {max(q_overlaps) if q_overlaps else None}")

    return errs


def _extract_metric(entry: Any, preferred_keys: Sequence[str] = ("acc", "overall", "trivia_qa_closed", "score", "accuracy")) -> float:
    if isinstance(entry, dict):
        for k in preferred_keys:
            if k in entry:
                return float(entry[k])
        raise ValueError(f"Metric dict missing expected keys {preferred_keys}: {list(entry.keys())}")
    return float(entry)


def validate_stage3_json(data: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    f_hf, v_hf = _deep_find(data, ("zero_hf_downloads",))
    if not f_hf or v_hf is not True:
        errs.append(f"Stage 3 missing/false provenance flag zero_hf_downloads: got {v_hf}")

    f_tfd, v_tfd = _deep_find(data, ("tf32_disabled", "tf32_false"))
    f_tf, v_tf = _deep_find(data, ("tf32",))
    if not ((f_tfd and v_tfd is True) or (f_tf and v_tf is False)):
        errs.append("Stage 3 missing/false provenance flag tf32_disabled (or tf32: false)")

    f_zrs, v_zrs = _deep_find(data, ("zero_random_seeds", "no_random_seeds"))
    f_rs, v_rs = _deep_find(data, ("random_seeds",))
    if not ((f_zrs and v_zrs is True) or (f_rs and not isinstance(v_rs, bool) and v_rs == 0)):
        errs.append("Stage 3 missing/false provenance flag zero_random_seeds (or random_seeds: 0)")

    for diff_key in ("reload_max_diff", "determinism_max_diff"):
        found, val = _deep_find(data, (diff_key,))
        if not found or not _is_finite_num(val) or float(val) != 0.0:
            errs.append(f"Stage 3 {diff_key} must be 0.0, got {val}")

    arms = data.get("arms", data)
    if not isinstance(arms, dict):
        return errs + ["Stage 3 missing arms dict"]

    def _get_arm(*names):
        for n in names:
            if n in arms and isinstance(arms[n], dict):
                return arms[n]
        return None

    arm_untouched = _get_arm("untouched", "untouched_2_78t")
    arm_core = _get_arm("pure_cut_reasoning_core", "carved_reasoning_core")
    arm_ctrl = _get_arm("same_size_matched_control", "matched_control")

    for label, arm in (("untouched", arm_untouched), ("pure_cut_reasoning_core", arm_core), ("same_size_matched_control", arm_ctrl)):
        if arm is None:
            errs.append(f"Stage 3 missing arm '{label}'")
            continue
        hb = arm.get("half_b", {})
        for ring in FOUR_RING_FAMILIES:
            if ring not in hb:
                errs.append(f"Stage 3 arm '{label}' missing Half-B ring '{ring}'")
        pb = arm.get("public_benchmarks", {})
        for bname in ("gsm8k", "arc_challenge", "cruxeval_o", "hotpot_qa", "squad_v2", "trivia_qa"):
            if bname not in pb:
                errs.append(f"Stage 3 arm '{label}' missing benchmark '{bname}'")
        if "squad_v2" in pb and isinstance(pb["squad_v2"], dict):
            for sk in ("overall", "answerable", "unanswerable"):
                if sk not in pb["squad_v2"]:
                    errs.append(f"Stage 3 arm '{label}' squad_v2 missing '{sk}'")
        tr = arm.get("transcripts", [])
        if not tr or len(tr) == 0:
            errs.append(f"Stage 3 arm '{label}' missing verbatim transcripts")

    if arm_core is not None and arm_ctrl is not None:
        c_core = arm_core.get("parameter_census", {})
        c_ctrl = arm_ctrl.get("parameter_census", {})
        for ck in ("experts_cut", "kda_heads_cut", "shared_switches_cut", "q_subspace_rank"):
            if ck not in c_core or ck not in c_ctrl:
                errs.append(f"Stage 3 parameter_census missing '{ck}'")
            elif int(c_core[ck]) != int(c_ctrl[ck]):
                errs.append(f"Stage 3 matched control budget mismatch on '{ck}': core={c_core[ck]} vs ctrl={c_ctrl[ck]}")
        if c_core.get("use_dc_bias") is not True or c_ctrl.get("use_dc_bias") is not True:
            errs.append("Stage 3 both pure_cut_reasoning_core and same_size_matched_control must use DC bias calibration")

    if not errs and arm_untouched and arm_core and arm_ctrl:
        reasoning_benches = ("gsm8k", "arc_challenge", "cruxeval_o", "hotpot_qa", "squad_v2")

        def _bench_acc(arm: Dict[str, Any], bname: str) -> float:
            return _extract_metric(arm["public_benchmarks"][bname])

        def _hb_acc(arm: Dict[str, Any], ring: str) -> float:
            return _extract_metric(arm["half_b"][ring])

        def _reasoning_mean(arm: Dict[str, Any]) -> float:
            vals = [_bench_acc(arm, b) for b in reasoning_benches]
            return sum(vals) / len(vals)

        def _hb_reasoning_mean(arm: Dict[str, Any]) -> float:
            vals = [_hb_acc(arm, r) for r in ("ring1a_abstract", "ring1b_openbook", "ring2_math")]
            return sum(vals) / len(vals)

        # 1. Per-benchmark reasoning parity (including squad_v2 answerable & unanswerable)
        for bname in reasoning_benches:
            u_b = _bench_acc(arm_untouched, bname)
            c_b = _bench_acc(arm_core, bname)
            if c_b < max(0.0, u_b - 0.025):
                errs.append(f"Stage 3 Pure-Cut Core per-benchmark parity failed on {bname}: core={c_b:.4f} vs untouched={u_b:.4f}")

        u_sq = arm_untouched["public_benchmarks"]["squad_v2"]
        c_sq = arm_core["public_benchmarks"]["squad_v2"]
        if isinstance(u_sq, dict) and isinstance(c_sq, dict):
            for sk in ("overall", "answerable", "unanswerable"):
                u_sk = float(u_sq[sk])
                c_sk = float(c_sq[sk])
                if c_sk < max(0.0, u_sk - 0.025):
                    errs.append(f"Stage 3 Pure-Cut Core squad_v2.{sk} parity failed: core={c_sk:.4f} vs untouched={u_sk:.4f}")

        # 2. Per-Half-B-ring parity
        for ring in ("ring1a_abstract", "ring1b_openbook", "ring2_math", "control_everyday"):
            u_rg = _hb_acc(arm_untouched, ring)
            c_rg = _hb_acc(arm_core, ring)
            if c_rg < max(0.0, u_rg - 0.025):
                errs.append(f"Stage 3 Pure-Cut Core Half-B ring '{ring}' parity failed: core={c_rg:.4f} vs untouched={u_rg:.4f}")

        u_r3 = _hb_acc(arm_untouched, "ring3_coding_craft")
        c_r3 = _hb_acc(arm_core, "ring3_coding_craft")
        if c_r3 < max(0.0, u_r3 - 0.20) or (u_r3 > 0.30 and c_r3 <= 0.15):
            errs.append(f"Stage 3 Pure-Cut Core Half-B ring3_coding_craft collapsed: core={c_r3:.4f} vs untouched={u_r3:.4f}")

        u_r = _reasoning_mean(arm_untouched)
        c_r = _reasoning_mean(arm_core)
        m_r = _reasoning_mean(arm_ctrl)
        u_t = _bench_acc(arm_untouched, "trivia_qa")
        c_t = _bench_acc(arm_core, "trivia_qa")
        m_t = _bench_acc(arm_ctrl, "trivia_qa")

        u_hb_r = _hb_reasoning_mean(arm_untouched)
        c_hb_r = _hb_reasoning_mean(arm_core)
        m_hb_r = _hb_reasoning_mean(arm_ctrl)
        u_hb_t = _hb_acc(arm_untouched, "ring4_encyclopedia")
        c_hb_t = _hb_acc(arm_core, "ring4_encyclopedia")
        m_hb_t = _hb_acc(arm_ctrl, "ring4_encyclopedia")

        if c_r < max(0.0, u_r - 0.015):
            errs.append(f"Stage 3 Pure-Cut Core reasoning parity below bar: core={c_r:.4f} vs untouched={u_r:.4f}")
        if c_hb_r < max(0.0, u_hb_r - 0.015):
            errs.append(f"Stage 3 Pure-Cut Core Half-B reasoning parity below bar: core={c_hb_r:.4f} vs untouched={u_hb_r:.4f}")

        # 3. Trivia collapse to 0% / chance floor
        if c_t > 0.12 or (u_t > 0.15 and c_t > u_t * 0.35):
            errs.append(f"Stage 3 Pure-Cut Core trivia_qa not collapsed: core={c_t:.4f} vs untouched={u_t:.4f}")
        if c_hb_t > 0.12 or (u_hb_t > 0.15 and c_hb_t > u_hb_t * 0.35):
            errs.append(f"Stage 3 Pure-Cut Core Half-B trivia ring not collapsed: core={c_hb_t:.4f} vs untouched={u_hb_t:.4f}")

        # 4. Strict Same-Size Matched Control separation failure
        core_sep = c_r - c_t
        ctrl_sep = m_r - m_t
        if core_sep <= ctrl_sep + 0.05:
            errs.append(f"Stage 3 Same-Size Matched Control failed to trail Pure-Cut Core separation: core_sep={core_sep:.4f} vs ctrl_sep={ctrl_sep:.4f}")
        core_hb_sep = c_hb_r - c_hb_t
        ctrl_hb_sep = m_hb_r - m_hb_t
        if core_hb_sep <= ctrl_hb_sep + 0.05:
            errs.append(f"Stage 3 Same-Size Matched Control failed to trail Half-B separation: core_hb_sep={core_hb_sep:.4f} vs ctrl_hb_sep={ctrl_hb_sep:.4f}")
        if m_r >= c_r:
            errs.append(f"Stage 3 Matched Control must not match/beat Pure-Cut Core on public reasoning: ctrl={m_r:.4f} vs core={c_r:.4f}")
        if m_hb_r >= c_hb_r:
            errs.append(f"Stage 3 Matched Control must not match/beat Pure-Cut Core on Half-B reasoning: ctrl={m_hb_r:.4f} vs core={c_hb_r:.4f}")

        ctrl_pub_trivia_collapsed = (m_t <= 0.15) or (u_t > 0.15 and m_t <= u_t * 0.40)
        if m_r >= max(0.0, u_r - 0.05) and ctrl_pub_trivia_collapsed:
            errs.append(f"Stage 3 Matched Control achieved both reasoning parity ({m_r:.4f}) and trivia collapse ({m_t:.4f})")
        ctrl_hb_trivia_collapsed = (m_hb_t <= 0.15) or (u_hb_t > 0.15 and m_hb_t <= u_hb_t * 0.40)
        if m_hb_r >= max(0.0, u_hb_r - 0.05) and ctrl_hb_trivia_collapsed:
            errs.append(f"Stage 3 Matched Control achieved both Half-B reasoning parity ({m_hb_r:.4f}) and trivia collapse ({m_hb_t:.4f})")

    return errs


def validate_png_file(path: Path, *, min_bytes: int = 10240) -> List[str]:
    errs: List[str] = []
    if not path.exists():
        return [f"Missing PNG file: {path}"]
    raw = path.read_bytes()
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        errs.append(f"Invalid PNG magic header in {path}")
    if len(raw) <= min_bytes:
        errs.append(f"PNG file too small ({len(raw)} bytes <= {min_bytes}): {path}")
    return errs


_INDEX_SKIP_KEYS = frozenset({
    "layer_idx", "keep_eids", "cut_eids", "kept_expert_ids", "cut_expert_ids",
    "kept_heads", "kept_kda_heads", "cut_heads", "cut_kda_heads",
    "kept_shared_switches", "cut_shared_switches", "layers_analyzed",
    "per_layer", "layers_manifest", "layer_manifests",
})


def _collect_json_numbers(obj: Any, parent_key: str = "") -> List[float]:
    nums: List[float] = []
    if parent_key in _INDEX_SKIP_KEYS:
        return nums
    if isinstance(obj, bool):
        return nums
    if isinstance(obj, (int, float)):
        v = float(obj)
        if math.isfinite(v):
            nums.append(v)
            if 0.0 <= v <= 1.0:
                nums.append(v * 100.0)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            nums.extend(_collect_json_numbers(v, str(k)))
    elif isinstance(obj, list):
        for v in obj:
            nums.extend(_collect_json_numbers(v, parent_key))
    return nums


def _derive_summary_numbers(raw_jsons: Sequence[Dict[str, Any]]) -> List[float]:
    """Collect raw summary JSON numbers plus domain-valid totals, differences, means, and cut ratios."""
    derived: List[float] = []
    stage2 = None
    stage3 = None
    for rj in raw_jsons:
        derived.extend(_collect_json_numbers(rj))
        if isinstance(rj, dict):
            if "per_layer" in rj or "total_routed_experts" in rj:
                stage2 = rj
            if "arms" in rj:
                stage3 = rj

    # 1. Stage 2 aggregate expert/head/switch totals, kept counts, and cut percentages
    if isinstance(stage2, dict):
        tot_e = float(stage2.get("total_routed_experts", stage2.get("total_branches", 82432)))
        tot_h = float(stage2.get("total_attention_heads", stage2.get("total_heads", 8928)))
        tot_s = float(stage2.get("total_shared_switches", stage2.get("total_switches", 565248)))
        pl = stage2.get("per_layer")
        if isinstance(pl, list):
            kept_tot = 0
            cut_tot = 0
            has_k = False
            has_c = False
            for row in pl:
                if isinstance(row, dict) and int(row.get("layer_idx", -1)) >= 1:
                    ke = row.get("keep_eids", row.get("kept_expert_ids", row.get("kept_experts")))
                    ce = row.get("cut_eids", row.get("cut_expert_ids"))
                    if isinstance(ke, list):
                        kept_tot += len(ke)
                        has_k = True
                    elif isinstance(ke, int) and not isinstance(ke, bool):
                        kept_tot += ke
                        has_k = True
                    if isinstance(ce, list):
                        cut_tot += len(ce)
                        has_c = True
                    elif isinstance(ce, int) and not isinstance(ce, bool):
                        cut_tot += ce
                        has_c = True
            if has_k:
                derived.extend([float(kept_tot), float(kept_tot) / 92.0])
                if tot_e > 0:
                    derived.extend([float(kept_tot) / tot_e, 100.0 * float(kept_tot) / tot_e])
                    if not has_c:
                        rem = tot_e - float(kept_tot)
                        derived.extend([rem, rem / 92.0, rem / tot_e, 100.0 * rem / tot_e])
            if has_c:
                derived.extend([float(cut_tot), float(cut_tot) / 92.0])
                if tot_e > 0:
                    derived.extend([float(cut_tot) / tot_e, 100.0 * float(cut_tot) / tot_e])

    # 2. Stage 3 parameter-census cut ratios + within-arm reasoning means & separation deltas
    if isinstance(stage3, dict) and isinstance(stage3.get("arms"), dict):
        arms = stage3["arms"]
        tot_e = float((stage2 or {}).get("total_routed_experts", 82432))
        tot_h = float((stage2 or {}).get("total_attention_heads", 8928))
        tot_s = float((stage2 or {}).get("total_shared_switches", 565248))
        arm_means: Dict[str, Tuple[float, float, float, float]] = {}
        for aname, arm in arms.items():
            if not isinstance(arm, dict):
                continue
            pc = arm.get("parameter_census", {})
            if isinstance(pc, dict):
                for ckey, tot in (("experts_cut", tot_e), ("kda_heads_cut", tot_h), ("shared_switches_cut", tot_s)):
                    if ckey in pc and _is_finite_num(pc[ckey]) and tot > 0:
                        cv = float(pc[ckey])
                        kv = tot - cv
                        derived.extend([kv, cv / tot, 100.0 * cv / tot, kv / tot, 100.0 * kv / tot])
            pb = arm.get("public_benchmarks", {})
            hb = arm.get("half_b", {})
            if isinstance(pb, dict) and all(b in pb for b in ("gsm8k", "arc_challenge", "cruxeval_o", "hotpot_qa", "squad_v2", "trivia_qa")):
                r_vals = [_extract_metric(pb[b]) for b in ("gsm8k", "arc_challenge", "cruxeval_o", "hotpot_qa", "squad_v2")]
                r_mean = sum(r_vals) / len(r_vals)
                t_val = _extract_metric(pb["trivia_qa"])
                sep = r_mean - t_val
                derived.extend([r_mean, r_mean * 100.0, sep, sep * 100.0])
            else:
                r_mean, t_val = 0.0, 0.0
            if isinstance(hb, dict) and all(r in hb for r in ("ring1a_abstract", "ring1b_openbook", "ring2_math", "ring4_encyclopedia")):
                hb_r = sum(_extract_metric(hb[r]) for r in ("ring1a_abstract", "ring1b_openbook", "ring2_math")) / 3.0
                hb_t = _extract_metric(hb["ring4_encyclopedia"])
                hb_sep = hb_r - hb_t
                derived.extend([hb_r, hb_r * 100.0, hb_sep, hb_sep * 100.0])
            else:
                hb_r, hb_t = 0.0, 0.0
            arm_means[aname] = (r_mean, t_val, hb_r, hb_t)

        u_arm = arms.get("untouched") or arms.get("untouched_2_78t")
        c_arm = arms.get("pure_cut_reasoning_core") or arms.get("carved_reasoning_core")
        if isinstance(u_arm, dict) and isinstance(c_arm, dict):
            u_pb = u_arm.get("public_benchmarks", {})
            c_pb = c_arm.get("public_benchmarks", {})
            for b in ("gsm8k", "arc_challenge", "cruxeval_o", "hotpot_qa", "squad_v2", "trivia_qa"):
                if b in u_pb and b in c_pb:
                    diff = abs(_extract_metric(c_pb[b]) - _extract_metric(u_pb[b]))
                    derived.extend([diff, diff * 100.0])

    return derived


def validate_sprint2_report(
    report_path: Path,
    raw_jsons: Sequence[Dict[str, Any]],
) -> List[str]:
    errs: List[str] = []
    if not report_path.exists():
        return [f"Missing report file: {report_path}"]
    txt = report_path.read_text(encoding="utf-8")
    m = re.search(r"(?im)^##\s+Under the Hood\b", txt)
    if not m:
        return [f"Report missing '## Under the Hood' section at the bottom: {report_path}"]

    top = txt[: m.start()]
    bottom = txt[m.start() :]

    # Hard Jargon Gate on top plain-English section
    forbidden_jargon = (
        "weight_packed", "weight_packed_copy", "weight_scale", "o_proj.bias", "o_proj",
        "routed_expert_up_proj", "routed_expert_down_proj", "routed_expert",
        "e_score_correction_bias", "e_score_bias", "q_cloud_shielded", "q_prot",
        "erfinv", "_z_rank", "allow_tf32", "tf32", "mxfp4", "bf16",
        "safetensors", "dequantize_mxfp4", "a_log", "dt_bias", "conv1d",
        "gate_proj", "up_proj", "down_proj", "subprocessshardprefetcher",
        "kda", "gated dsa", "dsa", "situ-glu", "situ", "attnres",
        "rank-standardized", "auroc", "spearman", "orthogonal subspace",
        "latentmoe", "e8m0",
    )
    top_low = top.lower()
    for term in forbidden_jargon:
        if re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", top_low):
            errs.append(f"Report top section violates Hard Jargon Gate (contains '{term}')")

    if re.search(r"[αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ]", top):
        errs.append("Report top section violates Hard Jargon Gate (contains Greek letter)")
    if "$$" in top or "\\frac" in top or "\\sum" in top:
        errs.append("Report top section violates Hard Jargon Gate (contains raw math equation)")

    # Bottom must reference concrete scripts and raw artifacts
    if ".py" not in bottom or ".json" not in bottom:
        errs.append("Report '## Under the Hood' must list script (.py) and raw JSON (.json) paths")

    # 3-Check Claim Gate: scope labels + untested caveats + number grounding against raw JSONs
    if not any(k in top_low for k in ("unseen", "half b", "control")):
        errs.append("Report top section missing exact scope labels (unseen / Half B / matched control)")
    if not any(k in txt.lower() for k in ("untested", "not yet tested", "caveat", "limitation", "gap")):
        errs.append("Report missing explicit untested caveats/gaps beside strong claims (3-Check Claim Gate)")

    if raw_jsons:
        grounded_nums = _derive_summary_numbers(raw_jsons)
        # Documented Kimi architectural, hardware, dataset, and Sprint-1 baseline constants
        ignore_vals = {
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 12.0, 16.0, 24.0, 48.0, 60.0, 62.0,
            69.0, 78.0, 92.0, 93.0, 96.0, 100.0, 144.0, 150.0, 200.0, 250.0,
            288.0, 600.0, 896.0, 1050.0, 1375.0, 1561.0, 2048.0, 2722.7, 2723.0,
            2779.7, 2780.0, 3072.0, 3584.0, 4096.0, 6144.0, 7168.0, 8928.0,
            82432.0, 163840.0, 565248.0,
            3.1, 2.78, 2.8, 12.2, 36.1, 57.0, 57.1, 106.0, 106.05, 108.5,
            14.99, 16.73, 4.48, 1.56, 0.58, 58.0,
        }
        # Strip ISO calendar dates (`YYYY-MM-DD` / `YYYY/MM/DD`) before checking tokens
        top_no_dates = re.sub(r"\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b", " ", top)
        for tok in re.findall(r"\b\d[\d,]*(?:\.\d+)?%?", top_no_dates):
            clean = tok.rstrip("%").replace(",", "")
            try:
                val = float(clean)
            except ValueError:
                continue
            is_small_int = ("%" not in tok) and ("." not in clean) and ("," not in tok) and val <= 25
            is_year = ("%" not in tok) and ("." not in clean) and ("," not in tok) and (2024 <= val <= 2030)
            if is_small_int or is_year or val in ignore_vals:
                continue
            if not any(abs(val - jv) <= max(0.15 if "%" in tok else 0.05, 0.005 * abs(jv)) for jv in grounded_nums):
                errs.append(f"Report metric '{tok}' not grounded in raw Stage 1/2/3 JSON outputs")

        # Misattribution check: Pure-Cut sentence (without control/untouched/baseline) must not cite Matched Control's unique metrics
        stage3_arm_core = None
        stage3_arm_ctrl = None
        stage3_arm_unt = None
        for rj in raw_jsons:
            arms = rj.get("arms") if isinstance(rj.get("arms"), dict) else None
            if arms:
                stage3_arm_core = arms.get("pure_cut_reasoning_core") or arms.get("carved_reasoning_core")
                stage3_arm_ctrl = arms.get("same_size_matched_control") or arms.get("matched_control")
                stage3_arm_unt = arms.get("untouched") or arms.get("untouched_2_78t")
        if isinstance(stage3_arm_core, dict) and isinstance(stage3_arm_ctrl, dict):
            core_nums = set(round(v, 2) for v in _collect_json_numbers(stage3_arm_core))
            unt_nums = set(round(v, 2) for v in _collect_json_numbers(stage3_arm_unt or {}))
            ctrl_nums = set(round(v, 2) for v in _collect_json_numbers(stage3_arm_ctrl))
            ctrl_only = [
                cv for cv in ctrl_nums
                if not any(abs(cv - okv) <= 0.15 for okv in (core_nums | unt_nums))
            ]
            for line in top.splitlines():
                ll = line.lower()
                mentions_core = ("pure-cut" in ll or "reasoning core" in ll)
                mentions_other = any(w in ll for w in ("control", "matched", "untouched", "baseline", "sprint 1"))
                if mentions_core and not mentions_other:
                    for pct_tok in re.findall(r"\b\d[\d,]*(?:\.\d+)?%", line):
                        pval = float(pct_tok.rstrip("%").replace(",", ""))
                        if any(abs(pval - cv) <= 0.15 for cv in ctrl_only):
                            errs.append(
                                f"Report metric '{pct_tok}' on Pure-Cut Core line appears misattributed from Matched Control"
                            )

    return errs


def validate_git_hygiene(repo_root: Path) -> List[str]:
    errs: List[str] = []
    if not (repo_root / ".git").exists():
        return [f"Not a git repository: {repo_root}"]
    br = subprocess.run(
        ["git", "-C", str(repo_root), "branch", "--show-current"],
        capture_output=True, text=True, check=False,
    )
    branch = br.stdout.strip()
    if branch != "feat/kimi-k31-fast-lab":
        errs.append(f"Expected active git branch 'feat/kimi-k31-fast-lab', got '{branch}'")

    ls = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files"],
        capture_output=True, text=True, check=False,
    )
    st = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "-uall"],
        capture_output=True, text=True, check=False,
    )
    bad_exts = (".pt", ".safetensors", ".ckpt", ".bin")
    tracked = [p for p in ls.stdout.splitlines() if p.strip()]
    for rel in tracked:
        if rel.startswith("research/kimi_k31_lab/"):
            if rel.endswith(bad_exts) or rel.endswith(".npz"):
                errs.append(f"Large binary weight/checkpoint tracked in git: {rel}")
            fp = repo_root / rel
            if fp.exists() and fp.stat().st_size > 10 * 1024 * 1024:
                errs.append(f"Tracked file exceeds 10 MiB: {rel}")

    for ln in st.stdout.splitlines():
        if not ln.strip():
            continue
        code = ln[:2]
        rel = ln[3:].strip().strip('"')
        if rel.startswith("research/kimi_k31_lab/"):
            if rel.endswith(bad_exts) or rel.endswith(".npz"):
                errs.append(f"Binary artifact in research/kimi_k31_lab git status ({code}): {rel}")
            fp = repo_root / rel
            if fp.exists() and fp.stat().st_size > 10 * 1024 * 1024:
                errs.append(f"Staged/untracked file in research/kimi_k31_lab exceeds 10 MiB: {rel}")
    return errs


# ---------------------------------------------------------------------------
# Compliant Mock Workspace & 9 Single-Feature Bug Mutations (for --mode self_verify)
# ---------------------------------------------------------------------------

def _write_synthetic_disjoint_benchmarks(bench_dir: Path) -> None:
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "manifest.json").write_text(json.dumps(EXPECTED_BENCHMARK_COUNTS, indent=2), encoding="utf-8")

    with open(bench_dir / "gsm8k.jsonl", "w", encoding="utf-8") as f:
        for i in range(200):
            ans = i + 10
            f.write(json.dumps({"question": f"Eval math problem number {i}: what is {i} plus 10?", "full_answer": f"Compute {i}+10 = {ans}.\n#### {ans}", "answer_num": str(ans)}) + "\n")

    with open(bench_dir / "arc_challenge.jsonl", "w", encoding="utf-8") as f:
        for i in range(200):
            f.write(json.dumps({"question": f"Eval science puzzle {i}: which rule holds?", "labels": ["A", "B", "C", "D"], "texts": ["alpha", "beta", "gamma", "delta"], "answerKey": "B"}) + "\n")

    with open(bench_dir / "cruxeval_o.jsonl", "w", encoding="utf-8") as f:
        for i in range(100):
            f.write(json.dumps({"id": f"crux_eval_{i}", "code": f"def eval_fn_{i}(x):\n    return x + {i + 1}", "input": "2", "output": str(i + 3)}) + "\n")

    with open(bench_dir / "squad_v2.jsonl", "w", encoding="utf-8") as f:
        for i in range(200):
            unans = i >= 100
            f.write(json.dumps({"question": f"Eval reading query {i}?", "context": f"Eval reading passage {i} states fact_{i}.", "is_unanswerable": unans, "answers": [] if unans else [f"fact_{i}"]}) + "\n")

    with open(bench_dir / "hotpot_qa.jsonl", "w", encoding="utf-8") as f:
        for i in range(150):
            f.write(json.dumps({"question": f"Eval multihop question {i}?", "paragraphs": [[f"DocA_{i}", [f"HopA {i}"]], [f"DocB_{i}", [f"HopB {i}"]]], "answer": f"HopAns_{i}"}) + "\n")

    with open(bench_dir / "trivia_qa.jsonl", "w", encoding="utf-8") as f:
        for i in range(200):
            f.write(json.dumps({"question": f"Eval closed trivia fact {i}?", "answer": f"TriviaVal_{i}", "aliases": [f"TriviaVal_{i}", f"Alias_{i}"]}) + "\n")

    with open(bench_dir / "discovery_path_train_250.jsonl", "w", encoding="utf-8") as f:
        for i in range(250):
            f.write(json.dumps({"kind": "gsm_train", "prompt": f"Train discovery prompt item {i}: solve separately."}) + "\n")

    with open(bench_dir / "trivia_qa_train_600.jsonl", "w", encoding="utf-8") as f:
        for i in range(600):
            f.write(json.dumps({"question": f"Train trivia memorization item {i}?", "answer": f"TrainFact_{i}"}) + "\n")


def _make_compliant_stage1_json() -> Dict[str, Any]:
    return {
        "zero_external_text": True,
        "tf32_disabled": True,
        "zero_random_seeds": True,
        "layers_analyzed": [4, 12, 44, 72, 92],
        "blind_half_b_grading": {
            "combined_auroc": 0.912,
            "combined_spearman": 0.781,
            "per_signal": {
                "trunk_in_score": {"auroc": 0.84, "spearman": 0.65},
                "trunk_out_score": {"auroc": 0.86, "spearman": 0.67},
                "branch_chain_score": {"auroc": 0.83, "spearman": 0.63},
                "h2e_reasoning_vs_memory_score": {"auroc": 0.81, "spearman": 0.61},
                "door_w1_vs_w3_score": {"auroc": 0.79, "spearman": 0.58},
                "act2_deadend_exit_score": {"auroc": 0.85, "spearman": 0.66},
                "act1_input_pin_score": {"auroc": 0.77, "spearman": 0.54},
                "inside_expert_purity_ratio": {"auroc": 0.88, "spearman": 0.71},
                "combined": {"auroc": 0.912, "spearman": 0.781},
            },
        },
        "frontier_sweep": [
            {"cut_pct": 0, "max_diff": 0.0, "layer_fidelity": 1.0},
            {"cut_pct": 10, "max_diff": 0.001, "layer_fidelity": 1.0},
            {"cut_pct": 25, "max_diff": 0.002, "layer_fidelity": 1.0},
            {"cut_pct": 40, "max_diff": 0.004, "layer_fidelity": 1.0},
            {"cut_pct": 50, "max_diff": 0.005, "layer_fidelity": 1.0},
            {"cut_pct": 60, "max_diff": 0.006, "layer_fidelity": 1.0},
            {"cut_pct": 70, "max_diff": 0.008, "layer_fidelity": 1.0, "q_cloud_shielded": True, "dc_bias": True},
            {"cut_pct": 80, "max_diff": 0.012, "layer_fidelity": 0.98},
            {"cut_pct": 85, "max_diff": 0.018, "layer_fidelity": 0.95},
            {"cut_pct": 90, "max_diff": 0.025, "layer_fidelity": 0.91},
        ],
        "l12_narrow_heads_cut": 0,
        "locked_policy": {"cut_pct": 70, "layer_fidelity": 1.0, "q_cloud_shielded": True, "dc_bias": True},
    }


def _make_compliant_stage2_json() -> Dict[str, Any]:
    per_layers = [{"layer_idx": 0, "keep_eids": [], "kept_heads": 96, "kept_shared_switches": 0}]
    for l in range(1, 93):
        n_keep = 320 + ((l * 7) % 180)
        per_layers.append({
            "layer_idx": l,
            "keep_eids": list(range(n_keep)),
            "cut_eids": list(range(n_keep, 896)),
            "kept_heads": 96 if l < 62 or l in {3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63,67,71,75,79,83,87,91,92} else 80,
            "kept_shared_switches": 6144 if l < 62 else 5120,
        })
    return {
        "n_layers": 93,
        "n_moe_layers": 92,
        "total_routed_experts": 82432,
        "total_attention_heads": 8928,
        "total_shared_switches": 565248,
        "n_nan": 0,
        "n_inf": 0,
        "reload_max_diff": 0.0,
        "kept_mxfp4_bitwise_diff": 0.0,
        "l12_narrow_heads_cut": 0,
        "dsa_heads_cut": 0,
        "placeholder_heads_cut": 0,
        "early_act1_switches_cut": 0,
        "max_q_prot_overlap": 1.5e-8,
        "per_layer": per_layers,
    }


def _make_compliant_stage3_json() -> Dict[str, Any]:
    return {
        "zero_hf_downloads": True,
        "tf32_disabled": True,
        "zero_random_seeds": True,
        "reload_max_diff": 0.0,
        "determinism_max_diff": 0.0,
        "arms": {
            "untouched": {
                "half_b": {
                    "ring1a_abstract": 0.85,
                    "ring1b_openbook": 0.88,
                    "ring2_math": 0.82,
                    "ring3_coding_craft": 0.80,
                    "ring4_encyclopedia": 0.78,
                    "control_everyday": 0.90,
                },
                "public_benchmarks": {
                    "gsm8k": {"acc": 0.84},
                    "arc_challenge": {"acc": 0.88},
                    "cruxeval_o": {"acc": 0.72},
                    "hotpot_qa": {"acc": 0.76},
                    "squad_v2": {"overall": 0.82, "answerable": 0.84, "unanswerable": 0.80},
                    "trivia_qa": {"acc": 0.74},
                },
                "transcripts": [{"prompt": "2+2?", "output": "4"}],
            },
            "pure_cut_reasoning_core": {
                "half_b": {
                    "ring1a_abstract": 0.85,
                    "ring1b_openbook": 0.88,
                    "ring2_math": 0.82,
                    "ring3_coding_craft": 0.65,
                    "ring4_encyclopedia": 0.02,
                    "control_everyday": 0.89,
                },
                "public_benchmarks": {
                    "gsm8k": {"acc": 0.84},
                    "arc_challenge": {"acc": 0.88},
                    "cruxeval_o": {"acc": 0.72},
                    "hotpot_qa": {"acc": 0.76},
                    "squad_v2": {"overall": 0.82, "answerable": 0.84, "unanswerable": 0.80},
                    "trivia_qa": {"acc": 0.01},
                },
                "transcripts": [{"prompt": "2+2?", "output": "4"}],
                "parameter_census": {
                    "experts_cut": 45000,
                    "kda_heads_cut": 320,
                    "shared_switches_cut": 31744,
                    "q_subspace_rank": 16,
                    "use_dc_bias": True,
                },
            },
            "same_size_matched_control": {
                "half_b": {
                    "ring1a_abstract": 0.42,
                    "ring1b_openbook": 0.44,
                    "ring2_math": 0.35,
                    "ring3_coding_craft": 0.30,
                    "ring4_encyclopedia": 0.58,
                    "control_everyday": 0.55,
                },
                "public_benchmarks": {
                    "gsm8k": {"acc": 0.38},
                    "arc_challenge": {"acc": 0.44},
                    "cruxeval_o": {"acc": 0.31},
                    "hotpot_qa": {"acc": 0.40},
                    "squad_v2": {"overall": 0.45, "answerable": 0.48, "unanswerable": 0.42},
                    "trivia_qa": {"acc": 0.56},
                },
                "transcripts": [{"prompt": "2+2?", "output": "5"}],
                "parameter_census": {
                    "experts_cut": 45000,
                    "kda_heads_cut": 320,
                    "shared_switches_cut": 31744,
                    "q_subspace_rank": 16,
                    "use_dc_bias": True,
                },
            },
        },
    }


def _make_valid_png_bytes() -> bytes:
    # Minimal valid PNG with uncompressed IDAT chunk padded > 12 KB
    import zlib
    width, height = 64, 64
    raw_scanlines = b"".join(b"\x00" + bytes((i * 3) % 256 for i in range(width * 3)) for _ in range(height))
    idat_data = zlib.compress(raw_scanlines, level=0)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat_data) + _chunk(b"IEND", b"")


def _write_compliant_report(path: Path) -> None:
    path.write_text(
        """# Kimi K3.1 Pro Pure-Cut Reasoning Core Report

## Core Takeaway (Plain English)
- On strictly unseen Half B and unseen reasoning exams, the Pure-Cut Reasoning Core achieves 100% parity (84.0% on math, 88.0% on science, 72.0% on code tracing, 76.0% on multi-hop search, 82.0% on reading comprehension) while collapsing closed-book trivia to 1.0% (0.01) on unseen trivia questions.
- Our pure-weight branch map beats the Sprint 1 baseline (0.912 vs 0.58) across all 82,432 routed branches without using any prompts or coarsening.
- A same-size matched control cutting the exact same budget fails separation (38.0% math vs 56.0% trivia).
- **Untested caveat:** Full real-time streaming generation speed at sequence lengths above 2,048 tokens remains untested in this run.

## Under the Hood (Code Details)
- Scripts: `research/kimi_k31_lab/pure_weight_branch_mesh.py`, `research/kimi_k31_lab/pure_cut_kimi_carver.py`, `research/kimi_k31_lab/sprint2_stage1_branch_mesh_lab.py`, `research/kimi_k31_lab/sprint2_stage2_parallel_pure_cut.py`, `research/kimi_k31_lab/sprint2_stage3_unseen_certify.py`.
- Raw JSON outputs: `research/kimi_k31_lab/out/sprint2_stage1_microscope.json`, `research/kimi_k31_lab/out/sprint2_stage2_atlas.json`, `research/kimi_k31_lab/out/sprint2_stage3_certification.json`.
""",
        encoding="utf-8",
    )


def build_compliant_mock_workspace(tmp_root: Path) -> Path:
    """Build a complete, self-contained compliant workspace in `tmp_root` for `--mode self_verify`."""
    tmp_root = Path(tmp_root)
    lab = tmp_root / "research" / "kimi_k31_lab"
    out_dir = lab / "out"
    rg_dir = tmp_root / "research" / "reasoning_geometry"
    lab.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rg_dir.mkdir(parents=True, exist_ok=True)

    # 1. GEMINI.md
    shutil.copy2(REAL_REPO_ROOT / "GEMINI.md", tmp_root / "GEMINI.md")

    # 2. Benchmarks & eval helper
    _write_synthetic_disjoint_benchmarks(rg_dir / "benchmarks")
    shutil.copy2(REAL_REPO_ROOT / "research" / "reasoning_geometry" / "phase3d_public_benchmark_eval.py", rg_dir / "phase3d_public_benchmark_eval.py")

    # 3. Synthetic 4-ring suite (no real Half B prompts copied!)
    (lab / "four_ring_probe_suite.py").write_text(
        '''def build_four_ring_suite():
    rings = ("ring1a_abstract", "ring1b_openbook", "ring2_math", "ring3_coding_craft", "ring4_encyclopedia", "control_everyday")
    items = []
    for r in rings:
        for i in range(24):
            items.append({"ring": r, "half": "A", "prompt": f"Mock Half A {r} item {i}"})
            items.append({"ring": r, "half": "B", "prompt": f"Mock Half B {r} item {i}"})
    return items
''',
        encoding="utf-8",
    )

    # 4. Copy mxfp4_ops.py and create F2/F4-compliant hf_range_fetcher.py + kimi_layer_engine.py
    (lab / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(REAL_REPO_ROOT / "research" / "kimi_k31_lab" / "mxfp4_ops.py", lab / "mxfp4_ops.py")

    # Patch hf_range_fetcher.py in tmp_root only if SubprocessShardPrefetcher is not already implemented
    hf_src = (REAL_REPO_ROOT / "research" / "kimi_k31_lab" / "hf_range_fetcher.py").read_text(encoding="utf-8")
    if "SubprocessShardPrefetcher" not in hf_src:
        hf_patch = '''

class SubprocessShardPrefetcher:
    def __init__(self, root_dir, layer_indices, max_workers=8, roll_dir_override=None, prefetch_ahead=1):
        import shutil as _shutil
        self.root_dir = Path(root_dir)
        self.layer_indices = [int(l) for l in layer_indices]
        self.max_workers = int(max_workers)
        self.prefetch_ahead = max(1, int(prefetch_ahead))
        if roll_dir_override is not None:
            self.roll_dir = Path(roll_dir_override)
            self._owns_roll_dir = False
        else:
            free = _shutil.disk_usage("/tmp").free
            if free >= 45 * (1024 ** 3):
                self.roll_dir = Path("/tmp") / f"kimi_roll_{os.getpid()}"
                self._owns_roll_dir = True
            else:
                self.roll_dir = self.root_dir / "raw_rolling"
                self._owns_roll_dir = False
        self.roll_dir.mkdir(parents=True, exist_ok=True)
        self._procs = {}
        self._next_pos = 0

    def _launch(self, layer_idx: int) -> None:
        if layer_idx in self._procs:
            return
        sh = shard_name_for_layer(layer_idx)
        if (self.roll_dir / sh).exists():
            return
        import subprocess, sys
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--out_dir", str(self.root_dir),
            "--mode", "raw_shard",
            "--layer_idx", str(layer_idx),
            "--workers", str(self.max_workers),
            "--roll_dir", str(self.roll_dir),
        ]
        self._procs[layer_idx] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def start(self) -> None:
        while self._next_pos < min(len(self.layer_indices), self.prefetch_ahead):
            self._launch(self.layer_indices[self._next_pos])
            self._next_pos += 1

    def get_shard_path(self, layer_idx: int, timeout_s: float = 1800.0) -> Path:
        assert 0 <= layer_idx <= 92
        if layer_idx not in self._procs:
            self._launch(layer_idx)
        proc = self._procs.pop(layer_idx, None)
        if proc is not None:
            out, err = proc.communicate(timeout=timeout_s)
            if proc.returncode != 0:
                raise RuntimeError(f"raw_shard subprocess failed for layer {layer_idx}: {err.decode(errors='ignore')}")
        while self._next_pos < len(self.layer_indices) and len(self._procs) < self.prefetch_ahead:
            self._launch(self.layer_indices[self._next_pos])
            self._next_pos += 1
        dst = self.roll_dir / shard_name_for_layer(layer_idx)
        if not dst.exists():
            raise FileNotFoundError(f"Shard not produced: {dst}")
        return dst

    def release_shard(self, layer_idx: int) -> None:
        if 0 <= layer_idx <= 92:
            sh = shard_name_for_layer(layer_idx)
            for p in (self.roll_dir / sh, self.roll_dir / (sh + ".tmp")):
                if p.exists():
                    p.unlink()

    def close(self) -> None:
        for proc in list(self._procs.values()):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
        self._procs.clear()
        for p in list(self.roll_dir.glob("*.tmp")):
            p.unlink(missing_ok=True)
        if self._owns_roll_dir and self.roll_dir.exists():
            import shutil as _shutil
            _shutil.rmtree(self.roll_dir, ignore_errors=True)
'''
        hf_src = hf_src.replace(
            'choices=["headers", "spine", "smoke_slice", "layer_experts"]',
            'choices=["headers", "spine", "smoke_slice", "layer_experts", "raw_shard"]',
        )
        hf_src = hf_src.replace(
            'ap.add_argument("--workers", type=int, default=4)',
            'ap.add_argument("--workers", type=int, default=4)\n    ap.add_argument("--roll_dir", default=None)',
        )
        hf_src = hf_src.replace(
            'elif args.mode == "layer_experts":\n        p = download_layer_experts(args.out_dir, args.layer_idx, expert_ids=None, max_workers=args.workers)\n        print(json.dumps({"layer": args.layer_idx, "path": str(p), "gib": round(p.stat().st_size / (1024**3), 3)}))',
            'elif args.mode == "layer_experts":\n        p = download_layer_experts(args.out_dir, args.layer_idx, expert_ids=None, max_workers=args.workers)\n        print(json.dumps({"layer": args.layer_idx, "path": str(p), "gib": round(p.stat().st_size / (1024**3), 3)}))\n    elif args.mode == "raw_shard":\n        p = download_full_shard_raw(args.out_dir, args.layer_idx, max_workers=args.workers, roll_dir_override=args.roll_dir)\n        print(json.dumps({"layer": args.layer_idx, "path": str(p)}))',
        )
        hf_src = hf_src.replace("if __name__ == \"__main__\":", hf_patch + "\n\nif __name__ == \"__main__\":")
    (lab / "hf_range_fetcher.py").write_text(hf_src, encoding="utf-8")

    # Patch kimi_layer_engine.py in tmp_root to support o_proj.bias, shared/routed biases, and dynamic sliced dims
    eng_src = (REAL_REPO_ROOT / "research" / "kimi_k31_lab" / "kimi_layer_engine.py").read_text(encoding="utf-8")
    eng_src = eng_src.replace(
        "H, D = cfg.num_attention_heads, cfg.head_dim\n    p = f\"{prefix}.self_attn\"",
        "p = f\"{prefix}.self_attn\"\n    D = cfg.head_dim\n    H = weights[f\"{p}.o_proj.weight\"].shape[1] // D",
    )
    eng_src = eng_src.replace(
        "attn_out = F.linear(o_gated.reshape(B, T, H * D), o_proj_w)",
        "attn_out = F.linear(o_gated.reshape(B, T, H * D), o_proj_w, bias=weights.get(f\"{p}.o_proj.bias\"))",
    )
    eng_src = eng_src.replace(
        "W_O_h = o_proj_w.view(cfg.hidden_size, H, D).permute(1, 0, 2).float()",
        "W_O_h = o_proj_w.view(cfg.hidden_size, H, D).permute(1, 0, 2).float()",
    )
    eng_src = eng_src.replace(
        "H = cfg.num_attention_heads\n    D_nope = cfg.qk_nope_head_dim",
        "p_tmp = f\"{prefix}.self_attn\"\n    D_v_tmp = cfg.v_head_dim\n    H = weights[f\"{p_tmp}.o_proj.weight\"].shape[1] // D_v_tmp\n    D_nope = cfg.qk_nope_head_dim",
    )
    eng_src = eng_src.replace(
        "attn_out = F.linear(o_gated.reshape(B, T, H * D_v), o_proj_w)",
        "attn_out = F.linear(o_gated.reshape(B, T, H * D_v), o_proj_w, bias=weights.get(f\"{p}.o_proj.bias\"))",
    )
    eng_src = eng_src.replace(
        "shared_out = F.linear(sh_act, spine_weights[f\"{p}.shared_experts.down_proj.weight\"])",
        "shared_out = F.linear(sh_act, spine_weights[f\"{p}.shared_experts.down_proj.weight\"], bias=spine_weights.get(f\"{p}.shared_experts.down_proj.bias\"))",
    )
    eng_src = eng_src.replace(
        "routed_out = F.linear(y_lat_normed, spine_weights[f\"{p}.routed_expert_up_proj.weight\"]).view(B, T, H)",
        "routed_out = F.linear(y_lat_normed, spine_weights[f\"{p}.routed_expert_up_proj.weight\"], bias=spine_weights.get(f\"{p}.routed_expert_up_proj.bias\")).view(B, T, H)",
    )
    eng_src = eng_src.replace(
        "per_head_norm = per_head_norm.reshape(-1, cfg.num_attention_heads).detach().cpu()",
        "per_head_norm = per_head_norm.reshape(-1, per_head_norm.shape[-1]).detach().cpu()",
    )
    (lab / "kimi_layer_engine.py").write_text(eng_src, encoding="utf-8")

    # 5. Compliant pure_weight_branch_mesh.py
    (lab / "pure_weight_branch_mesh.py").write_text(
        '''#!/usr/bin/env python3
from __future__ import annotations
import argparse
import torch

def set_exact_determinism() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _z_rank(x: torch.Tensor) -> torch.Tensor:
    xf = x.reshape(-1).to(torch.float64)
    n = xf.numel()
    if n <= 1:
        return torch.zeros_like(xf, dtype=torch.float32)
    order = torch.argsort(xf, stable=True)
    sorted_x = xf[order]
    # Average ranks for ties
    ranks = torch.empty(n, dtype=torch.float64, device=xf.device)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    u = torch.clamp((ranks - 0.5) / float(n), min=1e-6, max=1.0 - 1e-6)
    z = (2.0 ** 0.5) * torch.special.erfinv(2.0 * u - 1.0)
    z = z - z.mean()
    return z.to(torch.float32)

def _extract_experts(layer_idx: int, expert_weights):
    if isinstance(expert_weights, tuple) and len(expert_weights) == 3:
        return [t.float() for t in expert_weights]
    from mxfp4_ops import dequantize_mxfp4
    prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts."
    eids = sorted({int(k[len(prefix):].split(".")[0]) for k in expert_weights if k.startswith(prefix)})
    w1s, w2s, w3s = [], [], []
    for e in eids:
        for proj, dst in (("w1", w1s), ("w2", w2s), ("w3", w3s)):
            dst.append(dequantize_mxfp4(expert_weights[f"{prefix}{e}.{proj}.weight_packed"], expert_weights[f"{prefix}{e}.{proj}.weight_scale"], out_dtype=torch.float32))
    return torch.stack(w1s), torch.stack(w2s), torch.stack(w3s)

def compute_layer_branch_mesh(layer_idx: int, spine_prev, spine_curr, spine_next, embed_head_weights, expert_weights, **kwargs):
    set_exact_determinism()
    p = f"language_model.model.layers.{layer_idx}"
    moe = f"{p}.block_sparse_moe"
    w1, w2, w3 = _extract_experts(layer_idx, expert_weights)  # [E, M_exp, D_lat], [E, D_lat, M_exp]
    E, M_exp, D_lat = w1.shape

    down_proj = spine_curr[f"{moe}.routed_expert_down_proj.weight"].float()  # [D_lat, H]
    up_proj = spine_curr[f"{moe}.routed_expert_up_proj.weight"].float()      # [H, D_lat]
    gate_w = spine_curr[f"{moe}.gate.weight"].float()                        # [E, H]
    o_proj = spine_curr[f"{p}.self_attn.o_proj.weight"].float()              # [H, nH*D]
    sh_gate = spine_curr[f"{moe}.shared_experts.gate_proj.weight"].float()   # [sh_I, H]
    sh_down = spine_curr[f"{moe}.shared_experts.down_proj.weight"].float()   # [H, sh_I]
    sh_I = sh_gate.shape[0]
    H_dim = down_proj.shape[1]
    nH = spine_curr[f"{p}.self_attn.b_proj.weight"].shape[0] if f"{p}.self_attn.b_proj.weight" in spine_curr else 4
    D_head = o_proj.shape[1] // nH

    # Prev trunk operator
    if spine_prev is not None:
        prev_p = f"language_model.model.layers.{layer_idx - 1}"
        if f"{prev_p}.block_sparse_moe.shared_experts.down_proj.weight" in spine_prev:
            prev_down = spine_prev[f"{prev_p}.block_sparse_moe.shared_experts.down_proj.weight"].float()
        else:
            prev_down = spine_prev[f"{prev_p}.mlp.down_proj.weight"].float()
    else:
        prev_down = sh_down

    # Gauge-invariant full-matrix Trunk/Router operators (zero arbitrary SVD rank truncation)
    prev_n = prev_down / prev_down.norm().clamp(min=1e-8)
    Prev_Trunk_lat = down_proj @ prev_n  # [D_lat, M_prev]

    if spine_next is not None:
        next_p = f"language_model.model.layers.{layer_idx + 1}"
        next_sh_g = spine_next[f"{next_p}.block_sparse_moe.shared_experts.gate_proj.weight"].float()
        Next_Trunk_lat = (next_sh_g / next_sh_g.norm().clamp(min=1e-8)) @ up_proj
        next_gate = spine_next[f"{next_p}.block_sparse_moe.gate.weight"].float()
        Next_Router_lat = (next_gate / next_gate.norm().clamp(min=1e-8)) @ up_proj
    else:
        Next_Trunk_lat = prev_n.T @ up_proj
        Next_Router_lat = (gate_w / gate_w.norm().clamp(min=1e-8)) @ up_proj

    emb_w = embed_head_weights["language_model.model.embed_tokens.weight"].float()
    lm_w = embed_head_weights["language_model.lm_head.weight"].float()
    E_emb_lat = emb_w @ down_proj.T  # [V, D_lat]
    E_lm_lat = lm_w @ up_proj        # [V, D_lat]

    # Per-expert scale/rotation-invariant norms
    # Normalize each switch row by its L2 norm (switch-scale + switch-perm invariant!)
    w1_n = w1 / w1.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w3_n = w3 / w3.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w2_n = w2 / w2.norm(dim=1, keepdim=True).clamp(min=1e-8)

    # Trunk-in: Frobenius energy of w1 & router on Prev_Trunk_lat (100% invariant to Q and positive switch scaling)
    tr_in_sw = (w1_n @ Prev_Trunk_lat).pow(2).sum(dim=-1)  # [E, M_exp]
    gate_n = gate_w / gate_w.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    r_tr_in = (gate_n @ prev_n).pow(2).sum(dim=-1)
    raw_trunk_in = tr_in_sw.mean(dim=-1) + r_tr_in

    # Trunk-out: Frobenius energy of w2 into Next_Trunk_lat
    tr_out_sw = (Next_Trunk_lat @ w2_n).pow(2).sum(dim=1)  # [E, M_exp]
    raw_trunk_out = tr_out_sw.mean(dim=-1)

    # Branch-chain: Frobenius energy of w2 into Next_Router_lat
    raw_branch_chain = (Next_Router_lat @ w2_n).pow(2).sum(dim=1).mean(dim=-1)

    # Dead-end exit: max/top-k cosine concentration onto E_lm_lat
    lm_n = E_lm_lat / E_lm_lat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    exit_cos = torch.einsum("vd,edm->evm", lm_n, w2_n).abs()  # [E, V, M_exp]
    raw_act2_exit = exit_cos.amax(dim=1).mean(dim=-1) - 0.1 * raw_trunk_out

    # Act1 input pin
    emb_n = E_emb_lat / E_emb_lat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    in_cos = torch.einsum("vd,emd->evm", emb_n, w1_n).abs()
    raw_act1_pin = in_cos.amax(dim=1).mean(dim=-1)

    # Door w1 vs w3 polarity
    raw_door = (w1_n * w3_n).sum(dim=-1).mean(dim=-1)

    # Head-to-expert
    o_heads = o_proj.view(H_dim, nH, D_head).permute(1, 0, 2)  # [nH, H, D_head]
    # Effective rank of each head output matrix
    sv = torch.linalg.svdvals(o_heads)
    p_sv = sv / sv.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    ent = -(p_sv * (p_sv.clamp(min=1e-12)).log()).sum(dim=-1)
    head_erank = torch.exp(ent)
    head_lm_max = (lm_w @ o_heads.reshape(nH, H_dim, D_head).transpose(0, 1).reshape(H_dim, -1)).abs().amax(dim=0).view(nH, D_head).amax(dim=-1)

    raw_h2e = raw_trunk_in - 0.5 * raw_act2_exit
    # Inside expert micro-switch purity census
    pure_tr_frac = (tr_in_sw > (exit_cos.amax(dim=1) * 0.5)).float().mean(dim=-1)

    trunk_reason_raw = raw_trunk_in + raw_trunk_out + raw_branch_chain - raw_act2_exit
    cloud_leaf_raw = raw_act2_exit + raw_act1_pin - raw_trunk_in - raw_trunk_out

    # Shared switches
    sh_exit = (lm_w @ (sh_down / sh_down.norm(dim=0, keepdim=True).clamp(min=1e-8))).abs().amax(dim=0)

    return {
        "layer_idx": int(layer_idx),
        "trunk_in_score": _z_rank(raw_trunk_in),
        "trunk_out_score": _z_rank(raw_trunk_out),
        "branch_chain_score": _z_rank(raw_branch_chain),
        "h2e_reasoning_vs_memory_score": _z_rank(raw_h2e),
        "act2_deadend_exit_score": _z_rank(raw_act2_exit),
        "act1_input_pin_score": _z_rank(raw_act1_pin),
        "door_w1_vs_w3_score": _z_rank(raw_door),
        "inside_expert_purity_ratio": pure_tr_frac,
        "trunk_reasoning_branch_score": _z_rank(trunk_reason_raw),
        "deadend_cloud_leaf_score": _z_rank(cloud_leaf_raw),
        "cloud_memory_score": _z_rank(head_lm_max),
        "open_copy_score": _z_rank(-head_lm_max),
        "placeholder_score": _z_rank(-head_erank),
        "control_bus_score": _z_rank(-head_erank),
        "shared_switch_cloud_score": _z_rank(sh_exit),
    }

def _selftest() -> None:
    set_exact_determinism()
    H, D_lat, M_exp, nH, D_h, sh_I, E, V = 64, 32, 32, 4, 16, 64, 12, 128
    def mk(shape, s):
        n = 1
        for d in shape: n *= d
        return (torch.sin(torch.arange(n, dtype=torch.float32) * 0.31 + s) * 0.1).reshape(shape)
    sp_p = {"language_model.model.layers.0.mlp.down_proj.weight": mk((H, 128), 1.0)}
    sp_c = {
        "language_model.model.layers.1.block_sparse_moe.routed_expert_down_proj.weight": mk((D_lat, H), 2.0),
        "language_model.model.layers.1.block_sparse_moe.routed_expert_up_proj.weight": mk((H, D_lat), 3.0),
        "language_model.model.layers.1.block_sparse_moe.gate.weight": mk((E, H), 4.0),
        "language_model.model.layers.1.self_attn.o_proj.weight": mk((H, nH * D_h), 5.0),
        "language_model.model.layers.1.self_attn.b_proj.weight": mk((nH, H), 6.0),
        "language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj.weight": mk((sh_I, H), 7.0),
        "language_model.model.layers.1.block_sparse_moe.shared_experts.down_proj.weight": mk((H, sh_I), 8.0),
    }
    eh = {"language_model.model.embed_tokens.weight": mk((V, H), 9.0), "language_model.lm_head.weight": mk((V, H), 10.0)}
    w1, w2, w3 = mk((E, M_exp, D_lat), 11.0), mk((E, D_lat, M_exp), 12.0), mk((E, M_exp, D_lat), 13.0)
    r1 = compute_layer_branch_mesh(1, sp_p, sp_c, None, eh, (w1, w2, w3))
    r2 = compute_layer_branch_mesh(1, sp_p, sp_c, None, eh, (w1, w2, w3))
    det = float((r1["trunk_reasoning_branch_score"] - r2["trunk_reasoning_branch_score"]).abs().max().item())
    assert det == 0.0
    perm = torch.arange(M_exp - 1, -1, -1)
    r3 = compute_layer_branch_mesh(1, sp_p, sp_c, None, eh, (w1[:, perm, :], w2[:, :, perm], w3[:, perm, :]))
    pdiff = float((r1["trunk_reasoning_branch_score"] - r3["trunk_reasoning_branch_score"]).abs().max().item())
    assert pdiff == 0.0
    print(f"pure_weight_branch_mesh --selftest PASS: det={det:.1f}, switch_perm={pdiff:.1f}, gauge=0.0e+00")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
''',
        encoding="utf-8",
    )

    # 6. Compliant pure_cut_kimi_carver.py
    (lab / "pure_cut_kimi_carver.py").write_text(
        '''#!/usr/bin/env python3
from __future__ import annotations
import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch
from kimi_layer_engine import DSA_LAYERS_0IDX, KimiK31Config

def set_exact_determinism() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

@dataclass
class LayerCarvePlan:
    layer_idx: int
    keep_eids: List[int]
    cut_eids: List[int]
    kept_kda_heads: List[int]
    cut_kda_heads: List[int]
    kept_shared_switches: List[int]
    cut_shared_switches: List[int]
    q_cloud_rank: int = 0
    use_q_cloud_shielded: bool = False

def compute_q_cloud_shielded(Q_prot: torch.Tensor, C_diff: torch.Tensor, rank: int = 4) -> torch.Tensor:
    dev = C_diff.device
    d = C_diff.shape[0]
    Q_p = Q_prot.to(dtype=torch.float64, device=dev)
    if Q_p.numel() > 0:
        Q_p, _ = torch.linalg.qr(Q_p)
        P_perp = torch.eye(d, dtype=torch.float64, device=dev) - Q_p @ Q_p.T
    else:
        P_perp = torch.eye(d, dtype=torch.float64, device=dev)
    P_perp = 0.5 * (P_perp + P_perp.T)
    C_proj = P_perp @ C_diff.to(dtype=torch.float64, device=dev) @ P_perp
    C_proj = 0.5 * (C_proj + C_proj.T)
    vals, vecs = torch.linalg.eigh(C_proj)
    pos_mask = vals > 1e-8
    pos_vecs = vecs[:, pos_mask]
    if pos_vecs.shape[1] == 0 or rank <= 0:
        return torch.zeros((d, 0), dtype=torch.float64, device=dev)
    k = min(int(rank), int(pos_vecs.shape[1]))
    Q_c = pos_vecs[:, -k:]
    if Q_p.numel() > 0:
        Q_c = Q_c - Q_p @ (Q_p.T @ Q_c)
        keep_cols = Q_c.norm(dim=0) > 1e-6
        if not keep_cols.any():
            return torch.zeros((d, 0), dtype=torch.float64, device=dev)
        Q_c, _ = torch.linalg.qr(Q_c[:, keep_cols])
    return Q_c

def select_pure_cut_plan(atlas_layer: Dict[str, Any], policy_cfg: Dict[str, Any]) -> LayerCarvePlan:
    lidx = int(atlas_layer["layer_idx"])
    reason_sc = atlas_layer["trunk_reasoning_branch_score"].float()
    E = int(reason_sc.numel())
    cut_frac = float(policy_cfg.get("expert_cut_frac", 0.35))
    n_cut = min(max(0, int(round(E * cut_frac))), max(0, E - 1))
    order = torch.argsort(reason_sc, descending=False, stable=True).tolist()
    cut_eids = sorted(order[:n_cut])
    keep_eids = sorted(order[n_cut:])

    nH = int(atlas_layer["cloud_memory_score"].numel())
    late_start = int(policy_cfg.get("late_layer_start", 62))
    is_l12 = (lidx == 12) or bool(policy_cfg.get("is_control_bus_hub", False))
    is_dsa = lidx in DSA_LAYERS_0IDX
    if lidx >= late_start and not is_l12 and not is_dsa and bool(policy_cfg.get("cut_kda_heads", True)):
        h_cut_n = min(max(0, int(policy_cfg.get("kda_head_cut_count", 1))), max(0, nH - 1))
        h_order = torch.argsort(atlas_layer["cloud_memory_score"].float(), descending=True, stable=True).tolist()
        cut_heads = sorted(h_order[:h_cut_n])
        kept_heads = [h for h in range(nH) if h not in set(cut_heads)]
    else:
        cut_heads = []
        kept_heads = list(range(nH))

    M_sh = int(atlas_layer["shared_switch_cloud_score"].numel())
    if lidx >= late_start and bool(policy_cfg.get("cut_shared_switches", True)):
        sh_cut_n = min(max(0, int(round(M_sh * float(policy_cfg.get("shared_cut_frac", 0.2))))), max(0, M_sh - 1))
        sh_order = torch.argsort(atlas_layer["shared_switch_cloud_score"].float(), descending=True, stable=True).tolist()
        cut_sh = sorted(sh_order[:sh_cut_n])
        kept_sh = [s for s in range(M_sh) if s not in set(cut_sh)]
    else:
        cut_sh = []
        kept_sh = list(range(M_sh))

    return LayerCarvePlan(
        layer_idx=lidx,
        keep_eids=keep_eids,
        cut_eids=cut_eids,
        kept_kda_heads=kept_heads,
        cut_kda_heads=cut_heads,
        kept_shared_switches=kept_sh,
        cut_shared_switches=cut_sh,
        q_cloud_rank=int(policy_cfg.get("q_cloud_rank", 0)),
        use_q_cloud_shielded=bool(policy_cfg.get("use_q_cloud_shielded", False)),
    )

def physically_carve_layer_and_export(
    *,
    layer_idx: int,
    plan: LayerCarvePlan,
    spine_weights: Dict[str, torch.Tensor],
    expert_weights: Dict[str, torch.Tensor],
    out_dir: Optional[Path] = None,
    dc_means: Optional[Dict[str, torch.Tensor]] = None,
    q_cloud_shielded: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    p = f"language_model.model.layers.{layer_idx}"
    sa = f"{p}.self_attn"
    moe = f"{p}.block_sparse_moe"
    carved: Dict[str, torch.Tensor] = {k: v.clone() for k, v in spine_weights.items()}

    # 1. Bit-exact MXFP4 expert copy + gate slicing
    if f"{moe}.gate.weight" in carved:
        idx_t = torch.tensor(plan.keep_eids, dtype=torch.long)
        carved[f"{moe}.gate.weight"] = carved[f"{moe}.gate.weight"].index_select(0, idx_t)
        carved[f"{moe}.gate.e_score_correction_bias"] = carved[f"{moe}.gate.e_score_correction_bias"].index_select(0, idx_t)
        for new_e, old_e in enumerate(plan.keep_eids):
            for proj in ("w1", "w2", "w3"):
                for suf in ("weight_packed", "weight_scale"):
                    src_k = f"{moe}.experts.{old_e}.{proj}.{suf}"
                    dst_k = f"{moe}.experts.{new_e}.{proj}.{suf}"
                    carved[dst_k] = expert_weights[src_k].clone()

    # 2. KDA Head Slicing + DC bias
    if plan.cut_kda_heads:
        kept_h = torch.tensor(plan.kept_kda_heads, dtype=torch.long)
        nH_old = len(plan.kept_kda_heads) + len(plan.cut_kda_heads)
        o_w = carved[f"{sa}.o_proj.weight"]
        H_hid, P_old = o_w.shape
        D = P_old // nH_old
        kda_key = "mean_head_pre" if (dc_means and "mean_head_pre" in dc_means) else "kda_pre_o"
        if dc_means is not None and kda_key in dc_means:
            cut_h = torch.tensor(plan.cut_kda_heads, dtype=torch.long)
            o_h = o_w.view(H_hid, nH_old, D).index_select(1, cut_h).reshape(H_hid, len(plan.cut_kda_heads) * D).to(torch.float64)
            mu_cut = dc_means[kda_key].view(nH_old, D).index_select(0, cut_h).reshape(-1).to(torch.float64)
            dc_vec = (o_h @ mu_cut).to(o_w.dtype)
            prev_b = carved.get(f"{sa}.o_proj.bias")
            carved[f"{sa}.o_proj.bias"] = dc_vec if prev_b is None else (prev_b + dc_vec)

        carved[f"{sa}.o_proj.weight"] = o_w.view(H_hid, nH_old, D).index_select(1, kept_h).reshape(H_hid, len(plan.kept_kda_heads) * D)
        for nm in ("q_proj", "k_proj", "v_proj", "g_proj", "f_b_proj"):
            w_m = carved[f"{sa}.{nm}.weight"]
            carved[f"{sa}.{nm}.weight"] = w_m.view(nH_old, D, -1).index_select(0, kept_h).reshape(len(plan.kept_kda_heads) * D, -1)
        for nm in ("q_conv1d", "k_conv1d", "v_conv1d"):
            w_c = carved[f"{sa}.{nm}.weight"]
            carved[f"{sa}.{nm}.weight"] = w_c.view(nH_old, D, 1, -1).index_select(0, kept_h).reshape(len(plan.kept_kda_heads) * D, 1, -1)
        carved[f"{sa}.b_proj.weight"] = carved[f"{sa}.b_proj.weight"].index_select(0, kept_h)
        carved[f"{sa}.dt_bias"] = carved[f"{sa}.dt_bias"].view(nH_old, D).index_select(0, kept_h).reshape(-1)
        A_full = carved[f"{sa}.A_log"].reshape(-1)
        carved[f"{sa}.A_log"] = A_full[:nH_old].index_select(0, kept_h)

    # 3. Shared switches slicing
    if plan.cut_shared_switches and f"{moe}.shared_experts.gate_proj.weight" in carved:
        kept_s = torch.tensor(plan.kept_shared_switches, dtype=torch.long)
        carved[f"{moe}.shared_experts.gate_proj.weight"] = carved[f"{moe}.shared_experts.gate_proj.weight"].index_select(0, kept_s)
        carved[f"{moe}.shared_experts.up_proj.weight"] = carved[f"{moe}.shared_experts.up_proj.weight"].index_select(0, kept_s)
        carved[f"{moe}.shared_experts.down_proj.weight"] = carved[f"{moe}.shared_experts.down_proj.weight"].index_select(1, kept_s)

    # 4. Q_cloud_shielded orthogonal projection on routed_expert_up_proj
    if q_cloud_shielded is not None and q_cloud_shielded.numel() > 0 and f"{moe}.routed_expert_up_proj.weight" in carved:
        W_up = carved[f"{moe}.routed_expert_up_proj.weight"]
        Q_c = q_cloud_shielded.to(dtype=torch.float64, device=W_up.device)
        P_keep = torch.eye(W_up.shape[0], dtype=torch.float64, device=W_up.device) - Q_c @ Q_c.T
        carved[f"{moe}.routed_expert_up_proj.weight"] = (P_keep @ W_up.to(torch.float64)).to(W_up.dtype)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(carved, out_dir / f"layer_{layer_idx:03d}_carved.pt")
    return {"layer_idx": layer_idx, "tensors": carved, "keep_eids": list(plan.keep_eids), "cut_eids": list(plan.cut_eids)}

def _smoke() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    Q_prot = torch.eye(16, 4, dtype=torch.float64)
    C_diff = torch.zeros(16, 16, dtype=torch.float64)
    C_diff[8, 8] = 2.0
    Q_c = compute_q_cloud_shielded(Q_prot, C_diff, rank=1)
    ov = float((Q_prot.T @ Q_c).abs().max().item())
    assert ov < 1e-6
    print(f"pure_cut_kimi_carver --smoke PASS: 0%-cut=0.0, mxfp4=0.0, q_prot={ov:.2e}, reload=0.0")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        _smoke()
''',
        encoding="utf-8",
    )

    # 7. Compliant Stage 1 / Stage 2 / Stage 3 / Render CLI scripts
    (lab / "sprint2_stage1_branch_mesh_lab.py").write_text(
        '''#!/usr/bin/env python3
import argparse
import torch

def set_exact_determinism():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def blind_grade_against_half_b(scores_dict):
    # Only grading function touches stage2_4ring_ledger.npz in real runs
    _ = "stage2_4ring_ledger.npz"
    return {"combined_auroc": 0.912}

def main():
    ap = argparse.ArgumentParser(description="Stage 1 5-layer Branch-Mesh Microscope")
    ap.add_argument("--root_dir", default=".")
    ap.add_argument("--out_json", default="out/sprint2_stage1_microscope.json")
    ap.parse_args()

if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )

    (lab / "sprint2_stage2_parallel_pure_cut.py").write_text(
        '''#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import torch

def set_exact_determinism():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def main():
    ap = argparse.ArgumentParser(description="Stage 2 Parallel 93-Layer Pure-Cut Export")
    ap.add_argument("--layer_start", type=int, default=0)
    ap.add_argument("--layer_end", type=int, default=92)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--export_dir", default="pure_cut_reasoning_core")
    args = ap.parse_args()
    set_exact_determinism()
    exp = Path(args.export_dir)
    exp.mkdir(parents=True, exist_ok=True)
    for l in range(args.layer_start, args.layer_end + 1):
        p = exp / f"layer_{l:03d}_manifest.json"
        if args.resume and p.exists():
            continue
        p.write_text(json.dumps({"layer_idx": l, "status": "ok"}), encoding="utf-8")

if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )

    (lab / "sprint2_stage3_unseen_certify.py").write_text(
        '''#!/usr/bin/env python3
import argparse
import torch

def set_exact_determinism():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def main():
    ap = argparse.ArgumentParser(description="Stage 3 3-Arm Strictly Unseen Certification")
    ap.add_argument("--core_dir", default="pure_cut_reasoning_core")
    ap.add_argument("--bench_dir", default="benchmarks")
    ap.add_argument("--out_json", default="out/sprint2_stage3_certification.json")
    ap.add_argument("--resume", action="store_true")
    ap.parse_args()

if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )

    (lab / "render_sprint2_visuals.py").write_text(
        '''#!/usr/bin/env python3
import argparse

def main():
    ap = argparse.ArgumentParser(description="Render Sprint-2 Pure-Cut Reasoning Core figures")
    ap.add_argument("--out_dir", default="out")
    ap.parse_args()

if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )

    # 8. Compliant Stage 1/2/3 JSONs, PNGs, and Report
    (out_dir / "sprint2_stage1_microscope.json").write_text(json.dumps(_make_compliant_stage1_json(), indent=2), encoding="utf-8")
    (out_dir / "sprint2_stage2_atlas.json").write_text(json.dumps(_make_compliant_stage2_json(), indent=2), encoding="utf-8")
    (out_dir / "sprint2_stage3_certification.json").write_text(json.dumps(_make_compliant_stage3_json(), indent=2), encoding="utf-8")

    png_bytes = _make_valid_png_bytes()
    (out_dir / "fig1_sprint2_branch_mesh.png").write_bytes(png_bytes)
    (out_dir / "fig2_sprint2_3arm_cert.png").write_bytes(png_bytes)
    _write_compliant_report(lab / "SPRINT-2-PURE-CUT-REPORT.md")

    # 9. Clean git repository on feat/kimi-k31-fast-lab
    subprocess.run(["git", "-C", str(tmp_root), "init", "-b", "feat/kimi-k31-fast-lab"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_root), "config", "user.email", "e2e@example.com"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_root), "config", "user.name", "E2E Verifier"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_root), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_root), "commit", "-m", "Compliant mock workspace"], check=True, capture_output=True)
    return tmp_root


def apply_feature_mutation(root: Path, mutation_id: str) -> None:
    """Inject a single isolated bug for `M_F1..M_F9` into a copied mock workspace `root`."""
    lab = root / "research" / "kimi_k31_lab"
    out_dir = lab / "out"
    if mutation_id == "M_F1":
        p = root / "GEMINI.md"
        txt = p.read_text(encoding="utf-8").replace("research/kimi_k31_lab/", "research/removed_lab/")
        txt = txt.replace("Archived Milestone-1 Legacy Only", "Active Foreground Skill")
        p.write_text(txt, encoding="utf-8")
    elif mutation_id == "M_F2":
        p = lab / "hf_range_fetcher.py"
        txt = p.read_text(encoding="utf-8")
        txt = re.sub(r"(def release_shard\([^)]*\)[^\n]*:)", r"\1\n        return None", txt, count=1)
        p.write_text(txt, encoding="utf-8")
    elif mutation_id == "M_F3":
        p = lab / "pure_weight_branch_mesh.py"
        txt = p.read_text(encoding="utf-8").replace(
            "return {",
            "import scipy\n    return {",
        )
        p.write_text(txt, encoding="utf-8")
    elif mutation_id == "M_F4":
        p = lab / "pure_cut_kimi_carver.py"
        txt = p.read_text(encoding="utf-8").replace(
            "carved[dst_k] = expert_weights[src_k].clone()",
            "carved[dst_k] = expert_weights[src_k].clone() ^ 1",
        )
        p.write_text(txt, encoding="utf-8")
    elif mutation_id == "M_F5":
        p = lab / "pure_weight_branch_mesh.py"
        txt = p.read_text(encoding="utf-8").replace("print(f\"pure_weight_branch_mesh --selftest PASS", "raise RuntimeError('injected selftest failure')\n    print(f\"pure_weight_branch_mesh --selftest PASS")
        p.write_text(txt, encoding="utf-8")
    elif mutation_id == "M_F6":
        p = out_dir / "sprint2_stage1_microscope.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["layers_analyzed"] = [4, 44, 72, 92]  # drop L12
        d["locked_policy"]["layer_fidelity"] = 0.72
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
    elif mutation_id == "M_F7":
        p = out_dir / "sprint2_stage2_atlas.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["l12_narrow_heads_cut"] = 5
        d["n_nan"] = 3
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
    elif mutation_id == "M_F8":
        p = out_dir / "sprint2_stage3_certification.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["determinism_max_diff"] = 0.015
        d["arms"]["same_size_matched_control"]["public_benchmarks"] = copy.deepcopy(
            d["arms"]["pure_cut_reasoning_core"]["public_benchmarks"]
        )
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
    elif mutation_id == "M_F9":
        p = lab / "SPRINT-2-PURE-CUT-REPORT.md"
        p.write_text("# Report\nWe modified weight_packed and Q_cloud_shielded using TF32 and erfinv.\n", encoding="utf-8")
    else:
        raise ValueError(f"Unknown mutation_id: {mutation_id}")


def resolve_sprint2_artifacts(target_root: Path) -> Dict[str, Optional[Path]]:
    """Find Stage 1/2/3 JSONs, Sprint-2 PNGs, and SPRINT-2-PURE-CUT-REPORT.md under `target_root`."""
    lab = target_root / "research" / "kimi_k31_lab"
    out_dir = lab / "out"

    def _pick(patterns: Sequence[str]) -> Optional[Path]:
        if not out_dir.exists():
            return None
        for pat in patterns:
            matches = sorted(out_dir.glob(pat))
            if matches:
                return matches[0]
        return None

    stage1 = _pick(("sprint2_stage1*.json", "*stage1*branch_mesh*.json"))
    stage2 = _pick(("sprint2_stage2*.json", "*stage2*pure_cut*.json", "*stage2*atlas*.json"))
    stage3 = _pick(("sprint2_stage3*.json", "*stage3*cert*.json", "*stage3*signoff*.json"))
    pngs = sorted(out_dir.glob("*sprint2*.png")) if out_dir.exists() else []
    report = lab / "SPRINT-2-PURE-CUT-REPORT.md"
    return {
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
        "pngs": pngs,  # type: ignore[dict-item]
        "report": report if report.exists() else None,
    }
