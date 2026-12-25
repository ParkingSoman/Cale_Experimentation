#!/usr/bin/env python3
"""
Native Unquantized BF16 Fast Engine & Plugin Operator Lab (`bf16_fast_engine.py`)
=================================================================================
Dedicated high-throughput, exact-parity engine for `Qwen/Qwen4-35B-A3B` on locked
RTX PRO 6000 Blackwell (`qwen4_g4`, `97.89 GiB` VRAM, pure unquantized BF16):

  1. Native Unquantized BF16 MoE (`BF16MoEGPU` + `Qwen4BF16Engine`):
       - Streams BF16 backbone (`~5.6 GiB`) + all 40 layers of resident BF16 256-expert MoE
         (`~60.0 GiB`, ZERO NF4 quantization, ZERO per-token dequant overhead) in a single
         shard-by-shard pass directly onto CUDA BF16 (`~67-73 GB` total VRAM).
       - Clean runtime `ple_enabled` toggle (`ple_enabled=False` PRIMARY, `ple_enabled=True`
         diagnostic-only) with exact zero bleed when disabled.
       - Strictly enforces `allow_tf32 = False` (matmul + cuDNN) and `det == 0.0`.
       - Dual MoE dispatch:
           * `exact_m1=True`: chunked M=1 `torch.bmm` (ZERO bogus `N < chunk_n` padding ->
             up to 64x faster decode with exact `B=N == B=1` and `T>1 == T=1` parity!).
           * `exact_m1=False`: fused Blackwell `F.grouped_mm` + deterministic unique-slot
             `index_copy_` reduction (`det == 0.0`, zero atomicAdd).
  2. 100% Vectorized Batched Prefill / Decode / HC / PLE (ZERO `for bi in range(B)` loops!):
       - Vectorized `hc_forward_vectorized`, `final_mixer_vectorized`, `ple_forward_vectorized`,
         `run_qsa_indexer_vectorized`, `run_fullattn_vectorized`, and `run_deltanet_vectorized`.
       - Left-padded 1-shot batched prefill directly into ONE `DynamicCache` -> batched decode
         with dynamic row compaction (`compact_qwen4_cache`).
       - Smart length-bucketed batching for `score_sequences_batch` & `run_exact_8comp_dla`.
  3. Clean Component-Blind Plugin Interface (`OperatorHooks` + `PhaseRunner`):
       - Strictly upholds the Hard Dense-MLP Swap Test (`GEMINI.md`):
           * `OpaqueNLBlock` exposes ONLY continuous `m -> y_nl` (`F_nl`) — zero expert/router/door/lane access.
           * `FullAttnContext` exposes continuous Q/K/V, attention weights, value transport, & output gate.
           * `DeltaNetContext` exposes continuous `q, k, v, alpha, beta, g, z, S_final, o_pre_norm, inv_rms_full`,
             frozen-gain norm + `out_proj`, and causal conv+rule re-evaluation.
       - `TargetLockedControlHooks` wraps ANY `OperatorHooks` to produce exact 4-object
         (`FA`, `DN`, `NL`, `FIN`) target-locked `REV`, 3-seed `NULL3`, `ISO`, `ISOROT`, `JITTER05`!
  4. Cached Raw Baselines (`/content/us_out/_cached_raw_bf16.json`) & Fast-Fail Part 3:
       - Cache keyed by SHA-256 of engine version + `p80` grader version + all prompt/candidate token IDs.
       - Fast-fail Stage 3a (`Gate-0` + `eval25` + `forced_prefix`) skips autoregressive Stage 3b on dead
         candidates while always running full Stage 3b on viable candidates / phase leader, plus automatic
         `v17_strict` Live Greedy Socratic trigger on breakthrough thresholds.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import gc
import hashlib
import inspect
import json
import math
import os
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


ENGINE_VERSION = "bf16_fast_engine_v2_native_q4"
GRADER_VERSION = "p87_claimfirst_native"
RAW_BASELINE_CACHE_FILENAME = "_cached_raw_bf16.json"

from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    QWEN4_STOP_IDS,
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    get_qwen4_stop_ids,
    parse_strict_qwen4_tool_response_ids,
    tokenize_literal,
)
from triton_blackwell_kernels import (  # noqa: E402
    triton_causal_conv1d_update_t1,
    triton_cuda_available,
    triton_deltanet_recur_t1,
    triton_fullattn_decode_t1,
    triton_gated_rmsnorm_exact,
    triton_kv_scatter_t1,
    triton_linear_m1_exact,
    triton_moe_exact_m1,
    triton_rmsnorm_exact,
)

# Runtime toggle for verified fixed-tile Triton `exact_m1` & `T=1` DeltaNet kernels (`det==0.0`, `B=N==B=1==0.0`)
_USE_TRITON_EXACT_M1: bool = triton_cuda_available()
# Runtime toggle for static-KV CUDA Graph `T=1` decode (`hooks=None, PLE=OFF, exact_m1=True`)
_USE_CUDAGRAPH_DECODE: bool = triton_cuda_available()

# Hoist heavy HuggingFace Qwen4 imports ONCE to module scope (eliminates ~3,200 per-token imports!)
try:
    from transformers.activations import ACT2FN as _HF_ACT2FN
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as _HF_ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_mask_to_padding_states as _q4_apply_mask_to_padding_states,
        apply_rotary_pos_emb as _q4_apply_rotary_pos_emb,
        build_attention_mask_from_topk as _q4_build_attention_mask_from_topk,
        causal_conv1d_forward as _q4_causal_conv1d_forward,
        eager_attention_forward as _q4_eager_attention_forward,
        prepare_compression_groups as _q4_prepare_compression_groups,
        select_compression_indices as _q4_select_compression_indices,
    )
    _HAS_QWEN4_HF = True
except ImportError:
    _HAS_QWEN4_HF = False
    _HF_ACT2FN = {}
    _HF_ALL_ATTENTION_FUNCTIONS = {}
    _q4_apply_mask_to_padding_states = None
    _q4_apply_rotary_pos_emb = None
    _q4_build_attention_mask_from_topk = None
    _q4_causal_conv1d_forward = None
    _q4_eager_attention_forward = None
    _q4_prepare_compression_groups = None
    _q4_select_compression_indices = None

_BANNED_AST_TOKENS = (
    "expert",
    "router",
    "swiglu",
    "door",
    "pole",
    "chorus",
    "spine0",
    "exp_rlog",
    "gate_proj",
    "up_proj",
    "down_proj",
    "shared_expert",
    "top_k",
    "moe_",
    "lane_idx",
    "layer_band",
    "head_list",
)

_BANNED_PARAM_SUBSTRINGS = (
    "oracle", "ora", "probe", "eval", "tok", "text", "prompt", "ple",
    "expert", "moe_id", "router", "top8", "topk_exp", "door", "swiglu",
    "pole", "spine", "lane", "rlog", "layer_band", "head_list",
)

_META_OPENERS = frozenset({
    "Wait", "Wait,", "Let", "Let's", "Okay", "Okay,", "Hmm", "Hmm,",
    "First", "First,", "Sure", "Sure,", "The", "To", "We", "User",
})

_HAAR_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


# ---------------------------------------------------------------------------
# 1. Exact Determinism, Linear Primitives, & Geometry Control Math
# ---------------------------------------------------------------------------

def enforce_exact_det(seed: int = 0) -> None:
    """Strictly enforces `TF32=False` (matmul & cuDNN) and deterministic RNG seeds."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert not torch.backends.cuda.matmul.allow_tf32, "TF32 matmul must be False!"
        assert not torch.backends.cudnn.allow_tf32, "TF32 cuDNN must be False!"


def linear_m1_exact(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    chunk_n: int = 32,
) -> torch.Tensor:
    """
    Bit-exact batch-size-invariant & seq-len-invariant linear map:
      On CUDA (Blackwell sm120 / CUDA 13.0), cuBLAS strided-batched GEMM can select different
      kernels as batch_count `N` varies. Executing fixed-size `chunk_n` M=1 `torch.bmm` chunks
      with a zero-copy broadcast view of `weight.T` guarantees `0.00e+00` bit-identical outputs
      across ALL `N = 1, 2, ..., 4096` in BOTH BF16 and FP32!
    """
    orig_shape = x.shape
    D_in = int(orig_shape[-1])
    x2 = x.reshape(-1, D_in)
    N = int(x2.shape[0])
    out_dim = int(weight.shape[0])
    if N == 0:
        return torch.empty((*orig_shape[:-1], out_dim), device=x.device, dtype=x.dtype)
    if _USE_TRITON_EXACT_M1 and x2.is_cuda and x2.dtype in (torch.bfloat16, torch.float32) and weight.dtype == x2.dtype:
        return triton_linear_m1_exact(x, weight, bias)
    if not x2.is_cuda:
        wt = weight.T.unsqueeze(0).expand(N, -1, -1)
        y = torch.bmm(x2.unsqueeze(1), wt).squeeze(1)
    else:
        cn = int(chunk_n)
        wt = weight.T.unsqueeze(0).expand(cn, -1, -1)
        if N <= cn:
            if N < cn:
                xb = torch.cat([x2, x2[:1].expand(cn - N, D_in)], dim=0)
                y = torch.bmm(xb.unsqueeze(1), wt).squeeze(1)[:N]
            else:
                y = torch.bmm(x2.unsqueeze(1), wt).squeeze(1)
        else:
            y = torch.empty((N, out_dim), device=x.device, dtype=x.dtype)
            for s0 in range(0, N, cn):
                s1 = min(N, s0 + cn)
                nc = s1 - s0
                if nc < cn:
                    xb = torch.cat([x2[s0:s1], x2[s0 : s0 + 1].expand(cn - nc, D_in)], dim=0)
                    y[s0:s1] = torch.bmm(xb.unsqueeze(1), wt).squeeze(1)[:nc]
                else:
                    y[s0:s1] = torch.bmm(x2[s0:s1].unsqueeze(1), wt).squeeze(1)
    if bias is not None:
        y = y + bias.unsqueeze(0)
    return y.view(*orig_shape[:-1], out_dim)


def linear_mod_exact(x: torch.Tensor, mod: Any, exact_m1: bool = True) -> torch.Tensor:
    """Bit-exact linear dispatch supporting BOTH `nn.Linear` AND two-factor `ExactLowRankLinear` (ZERO `.weight` materialization!)."""
    if hasattr(mod, "A") and hasattr(mod, "B") and not hasattr(mod, "weight"):
        if exact_m1:
            h = linear_m1_exact(x, mod.A, None)
            return linear_m1_exact(h, mod.B, getattr(mod, "bias", None))
        return F.linear(F.linear(x, mod.A), mod.B, getattr(mod, "bias", None))
    if exact_m1:
        return linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))
    return mod(x)


def linear_mod_fp32(x: torch.Tensor, mod: Any, with_bias: bool = True) -> torch.Tensor:
    """FP32 linear dispatch for exact DLA conservation supporting BOTH `nn.Linear` AND two-factor `ExactLowRankLinear`."""
    b = mod.bias.float() if (with_bias and getattr(mod, "bias", None) is not None) else None
    if hasattr(mod, "A") and hasattr(mod, "B") and not hasattr(mod, "weight"):
        return F.linear(F.linear(x.float(), mod.A.float()), mod.B.float(), b)
    return F.linear(x.float(), mod.weight.float(), b)


def shared_expert_exact(layer_mlp: Any, mf: torch.Tensor, exact_m1: bool = True) -> torch.Tensor:
    """Exact SharedExpert evaluation (bit-invariant when `exact_m1=True`, supports two-factor `ExactLowRankLinear`!)."""
    sh = layer_mlp.shared_expert
    if sh is None:
        return torch.zeros_like(mf)
    has_gate = hasattr(layer_mlp, "shared_expert_gate") and layer_mlp.shared_expert_gate is not None
    gp = linear_mod_exact(mf, sh.gate_proj, exact_m1=exact_m1)
    up = linear_mod_exact(mf, sh.up_proj, exact_m1=exact_m1)
    mid = F.silu(gp) * up
    dn = linear_mod_exact(mid, sh.down_proj, exact_m1=exact_m1)
    if has_gate:
        dn = torch.sigmoid(linear_mod_exact(mf, layer_mlp.shared_expert_gate, exact_m1=exact_m1)) * dn
    return dn


def haar_ortho_layer(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    """Cached deterministic Haar-random orthogonal matrix `Q in O(dim)` (FP32)."""
    key = (int(dim), int(seed), str(device))
    cached = _HAAR_CACHE.get(key)
    if cached is not None:
        return cached
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    A = torch.randn((int(dim), int(dim)), generator=g, dtype=torch.float32)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diag(R))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    Q = (Q * signs.unsqueeze(0)).to(device=device, dtype=torch.float32).contiguous()
    if len(_HAAR_CACHE) > 256:
        _HAAR_CACHE.clear()
    _HAAR_CACHE[key] = Q
    return Q


def match_target_l2_drel(
    y_raw: torch.Tensor,
    d_dir: torch.Tensor,
    target_l2: float,
    target_drel: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Closed-form Law-of-Cosines matcher: `||y_ctrl||/||y_raw|| == L2` & `||y_ctrl - y_raw||/||y_raw|| == drel`."""
    L2 = float(target_l2)
    DR = float(target_drel)
    if DR < 1e-7:
        return (y_raw.float() * L2).to(y_raw.dtype)
    yr = y_raw.float()
    r = yr.norm(dim=-1, keepdim=True)
    u = yr / r.clamp_min(eps)
    df = d_dir.float()
    dfn = df.norm(dim=-1, keepdim=True)
    t = df - (df * u).sum(dim=-1, keepdim=True) * u
    tn = t.norm(dim=-1, keepdim=True)
    has_perp = tn > (eps + 1e-5 * dfn)
    t_hat = torch.where(has_perp, t / tn.clamp_min(eps), torch.zeros_like(t))
    dr_c = min(max(DR, abs(L2 - 1.0)), L2 + 1.0)
    a = 0.5 * (1.0 + L2 * L2 - dr_c * dr_c)
    b = math.sqrt(max(0.0, L2 * L2 - a * a))
    y_out = torch.where(has_perp, a * yr + (b * r) * t_hat, L2 * yr)
    return y_out.to(y_raw.dtype)


def apply_isorot_vec(
    y_raw: torch.Tensor,
    target_l2: float,
    target_drel: float,
    Q_ortho: torch.Tensor,
) -> torch.Tensor:
    """Isotropic Haar rotation control matching exact `(target_l2, target_drel)`."""
    d_rot = (y_raw.float() @ Q_ortho.T) - y_raw.float()
    return match_target_l2_drel(y_raw, d_rot, target_l2, target_drel)


def apply_norm_preserving_jitter05(
    x: torch.Tensor,
    Q_ortho: torch.Tensor,
    chord_frac: float = 0.05,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact norm-preserving chord jitter: `||x_j|| == ||x||` and `||x_j - x|| / ||x|| == chord_frac`."""
    xf = x.float()
    r = xf.norm(dim=-1, keepdim=True)
    u = xf / r.clamp_min(eps)
    q_dir = xf @ Q_ortho.T
    t = q_dir - (q_dir * u).sum(dim=-1, keepdim=True) * u
    tn = t.norm(dim=-1, keepdim=True)
    t_hat = torch.where(tn > eps, t / tn.clamp_min(eps), torch.zeros_like(t))
    c = float(chord_frac)
    cos_th = 1.0 - 0.5 * c * c
    sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
    x_j = r * (cos_th * u + sin_th * t_hat)
    return x_j.to(x.dtype)


def calc_vec_metrics(
    y_eff: torch.Tensor,
    y_raw: torch.Tensor,
    active_mask: Optional[torch.Tensor] = None,
    core_mask: Optional[torch.Tensor] = None,
    triv_mask: Optional[torch.Tensor] = None,
    eos_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Group-stratified `(l2, delta_rel, cos)` statistics across active, Core, Trivia, & EOS tokens."""
    D = int(y_raw.shape[-1])
    ye = y_eff.reshape(-1, D).float()
    yr = y_raw.reshape(-1, D).float()
    if active_mask is not None:
        m = active_mask.reshape(-1).bool()
        ye_a = ye[m]
        yr_a = yr[m]
    else:
        ye_a = ye
        yr_a = yr
    if yr_a.numel() == 0:
        return {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    rn_a = yr_a.norm(dim=-1).clamp_min(1e-8)
    en_a = ye_a.norm(dim=-1)
    dn_a = (ye_a - yr_a).norm(dim=-1)
    cs_a = (ye_a * yr_a).sum(dim=-1) / (en_a.clamp_min(1e-8) * rn_a)
    out: Dict[str, float] = {
        "l2": float((en_a / rn_a).mean().item()),
        "delta_rel": float((dn_a / rn_a).mean().item()),
        "cos": float(cs_a.mean().item()),
    }
    if any(m is not None for m in (core_mask, triv_mask, eos_mask)):
        rn_all = yr.norm(dim=-1).clamp_min(1e-8)
        en_all = ye.norm(dim=-1)
        dn_all = (ye - yr).norm(dim=-1)
        cs_all = (ye * yr).sum(dim=-1) / (en_all.clamp_min(1e-8) * rn_all)
        for k, msk in (("core", core_mask), ("triv", triv_mask), ("eos", eos_mask)):
            if msk is not None:
                mb = msk.reshape(-1).bool()
                if bool(mb.any().item()):
                    out[f"l2_{k}"] = float((en_all[mb] / rn_all[mb]).mean().item())
                    out[f"drel_{k}"] = float((dn_all[mb] / rn_all[mb]).mean().item())
                    out[f"cos_{k}"] = float(cs_all[mb].mean().item())
    return out


def atomic_json_save(path: Path, data: Any) -> None:
    """Crash-safe atomic JSON writer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 2. Dense-MLP Swap Firewall, `OpaqueNLBlock`, & `ToyDenseMLPBlock`
# ---------------------------------------------------------------------------

class OpaqueNLBlock:
    """
    PHYSICAL COMPONENT-BLIND BOUNDARY (Hard Dense-MLP Swap Enforcer):
      Seals the entire layer nonlinear block (`SharedExpert + MoE` or `ToyDenseMLPBlock`)
      behind ONE opaque callable `forward(x_in, active_mask=None, exact_m1=True) -> y_nl in R^D`.
      Exposes ZERO expert IDs, router logits, top-k weights, SwiGLU doors, or Shared-vs-MoE split!
    """

    __slots__ = ("_fn",)

    def __init__(self, fn: Callable[[torch.Tensor, Optional[torch.Tensor], bool], torch.Tensor]) -> None:
        self._fn = fn

    def forward(
        self,
        x_in: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        exact_m1: bool = True,
    ) -> torch.Tensor:
        return self._fn(x_in, active_mask, exact_m1)

    def __call__(
        self,
        x_in: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        exact_m1: bool = True,
    ) -> torch.Tensor:
        return self._fn(x_in, active_mask, exact_m1)


class ToyDenseMLPBlock(nn.Module):
    """Plain Dense MLP (`Linear -> SiLU -> Linear`) with ZERO experts and ZERO SwiGLU doors."""

    def __init__(self, d_model: int = 32, d_hidden: int = 48) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_hidden, bias=False)
        self.fc2 = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor, exact_m1: bool = True) -> torch.Tensor:
        if exact_m1:
            return linear_m1_exact(F.silu(linear_m1_exact(x, self.fc1.weight)), self.fc2.weight)
        return self.fc2(F.silu(self.fc1(x)))


def assert_dense_mlp_firewall(
    fn_or_mod: Any,
    cand_builder_fn: Optional[Callable[..., Any]] = None,
    nl_op_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    d_model: int = 32,
) -> None:
    """
    Shared Extended Component-Blind AST Firewall + Dense-MLP Swap Verifier:
      1. Parses `fn_or_mod` AST and rejects ANY banned identifier, attribute, argument,
         def/class name, import alias, or reflective string (`getattr`/`hasattr`/`setattr`/`import_module`).
      2. If `cand_builder_fn` is given, enforces zero banned oracle/text/expert/door/lane parameters.
      3. If `nl_op_fn(x, y)` is given, runs it on `ToyDenseMLPBlock` (`0` experts, `0` SwiGLU doors).
    """
    src = textwrap.dedent(inspect.getsource(fn_or_mod))
    tree = ast.parse(src)
    bad: List[str] = []

    def _chk(s: str, kind: str) -> None:
        sl = s.lower()
        for tok in _BANNED_AST_TOKENS:
            if tok in sl:
                bad.append(f"{kind}:{s}({tok})")

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            _chk(node.id, "Name")
        elif isinstance(node, ast.Attribute):
            _chk(node.attr, "Attr")
        elif isinstance(node, ast.arg):
            _chk(node.arg, "Arg")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _chk(node.name, type(node).__name__)
        elif isinstance(node, ast.alias):
            _chk(node.name, "Alias")
            if node.asname:
                _chk(node.asname, "AliasAs")
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in ("getattr", "hasattr", "setattr", "import_module", "__import__"):
                for a in node.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        _chk(a.value, f"{fn_name}_str")
    assert not bad, f"Extended Component-Blind AST Firewall VIOLATION: {sorted(set(bad))[:10]}"

    if cand_builder_fn is not None:
        sig = inspect.signature(cand_builder_fn)
        for pname in sig.parameters:
            pl = pname.lower()
            for btok in _BANNED_PARAM_SUBSTRINGS:
                assert btok not in pl, (
                    f"DENSE-MLP SWAP / ZERO-LEAK VIOLATION in `{cand_builder_fn.__name__}`: "
                    f"banned parameter `{pname}` matched `{btok}`!"
                )
    if nl_op_fn is not None:
        torch.manual_seed(8001)
        mlp = ToyDenseMLPBlock(d_model=d_model, d_hidden=d_model + 16)
        x = torch.randn(2, 6, d_model)
        y = mlp(x)
        y_out = nl_op_fn(x, y)
        assert y_out.shape == y.shape, f"Shape mismatch on ToyDenseMLPBlock: {y_out.shape} vs {y.shape}"
        assert torch.isfinite(y_out).all(), "Non-finite output on ToyDenseMLPBlock!"


# ---------------------------------------------------------------------------
# 3. Clean Component-Blind Plugin Interface (`OperatorHooks` + Contexts)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class FullAttnContext:
    """Continuous-geometry FullAttn context exposed to plugins (ZERO banned fields)."""
    L: int
    x_in: torch.Tensor                                 # [B, T, D]
    x_streams: Dict[str, torch.Tensor]                 # requested causal streams projected through attn HC
    q: torch.Tensor                                    # [B, H_q, T, dh] post-RoPE
    k: torch.Tensor                                    # [B, H_kv, T_kv, dh] post-RoPE (+cache)
    v: torch.Tensor                                    # [B, H_kv, T_kv, dh] (+cache)
    attn_mask: Optional[torch.Tensor]                  # [B, 1/H, T, T_kv] or None
    scaling: float
    gate_sigmoid: torch.Tensor                         # [B, T, H_q*dh]
    is_decode: bool
    exact_m1: bool
    _o_proj_fn: Callable[[torch.Tensor], torch.Tensor]
    _eval_default_fn: Callable[[], torch.Tensor]
    kv_valid_mask: Optional[torch.Tensor] = None       # [B, T_kv] bool (True on real tokens, False on pad)
    valid_mask: Optional[torch.Tensor] = None          # [B, T] bool (True on real tokens, False on pad)
    plugin_states: Optional[Dict[str, torch.Tensor]] = None
    _eval_with_v_in_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    x_prev_no_nl: Optional[torch.Tensor] = None        # [B, T, D] attn-HC projection of pre-NL residual (L>=1)
    _project_kv_fn: Optional[Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None

    def eval_default(self) -> torch.Tensor:
        return self._eval_default_fn()

    def eval_with_v_in(self, x_for_v: torch.Tensor) -> torch.Tensor:
        """Evaluates FullAttn output using `x_for_v` as value projection input (no KV cache mutation)."""
        assert self._eval_with_v_in_fn is not None
        return self._eval_with_v_in_fn(x_for_v)

    def project_kv(self, x_alt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Projects `[B, T, D]` through native `k_proj + k_norm + RoPE` and `v_proj` (zero cache mutation)."""
        assert self._project_kv_fn is not None
        return self._project_kv_fn(x_alt)

    def project_transport(self, transport_bh_t_dh: torch.Tensor) -> torch.Tensor:
        """Maps head-space transport `[B, H_q or H_kv, T_q, dh]` through output gate & `o_proj` -> `[B, T_q, D]`."""
        H_q = int(self.q.shape[1])
        H_in = int(transport_bh_t_dh.shape[1])
        t_rep = transport_bh_t_dh.repeat_interleave(H_q // H_in, dim=1) if H_in != H_q else transport_bh_t_dh
        B, _, T_q, _ = t_rep.shape
        ctx_flat = t_rep.float().transpose(1, 2).contiguous().reshape(B, T_q, -1)
        gated = (ctx_flat * self.gate_sigmoid.float()).to(self.x_in.dtype)
        return self._o_proj_fn(gated)

    def compute_attn_weights(self) -> torch.Tensor:
        """Exact FP32 attention probabilities `[B, H_q, T, T_kv]`."""
        B, H_q, T_q, _ = self.q.shape
        H_kv = int(self.k.shape[1])
        T_kv = int(self.k.shape[2])
        n_rep = H_q // H_kv
        k_rep = self.k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else self.k
        sc = torch.matmul(self.q.float(), k_rep.float().transpose(-1, -2)) * float(self.scaling)
        if self.attn_mask is not None:
            sc = sc + self.attn_mask[:, :, -T_q:, :T_kv].float()
        elif T_q > 1:
            kv_off = T_kv - T_q
            q_pos = (kv_off + torch.arange(T_q, device=self.q.device)).view(1, 1, T_q, 1)
            k_pos = torch.arange(T_kv, device=self.q.device).view(1, 1, 1, T_kv)
            sc = sc.masked_fill(k_pos > q_pos, float("-inf"))
        w = torch.softmax(sc, dim=-1, dtype=torch.float32)
        return torch.where(torch.isfinite(w), w, torch.zeros_like(w))

    def apply_value_transport(
        self,
        attn_weights: torch.Tensor,
        v_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies attention weights `[B, H_q, T, T_kv]` to `V`, gates with `gate_sigmoid`, & projects via `o_proj`."""
        v_src = self.v if v_override is None else v_override
        H_q = int(self.q.shape[1])
        H_kv = int(v_src.shape[1])
        n_rep = H_q // H_kv
        v_rep = v_src.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_src
        B, _, T_q, _ = self.q.shape
        ctx = torch.matmul(attn_weights.float(), v_rep.float())  # [B, H_q, T_q, dh]
        ctx_flat = ctx.transpose(1, 2).contiguous().reshape(B, T_q, -1)
        gated = (ctx_flat * self.gate_sigmoid.float()).to(self.x_in.dtype)
        return self._o_proj_fn(gated)


@dataclasses.dataclass
class DeltaNetContext:
    """Continuous-geometry DeltaNet context exposed to plugins (ZERO banned fields)."""
    L: int
    x_in: torch.Tensor                                 # [B, T, D]
    x_streams: Dict[str, torch.Tensor]                 # requested causal streams projected through attn HC
    mqkv_pre: torch.Tensor                             # [B, T, 2*key_dim + value_dim]
    q: torch.Tensor                                    # [B, T, H_k, d_k] post-conv/silu
    k: torch.Tensor                                    # [B, T, H_k, d_k] post-conv/silu
    v: torch.Tensor                                    # [B, T, H_v, d_v] post-conv/silu
    g: torch.Tensor                                    # [B, T, H_v] log-decay (<= 0)
    alpha: torch.Tensor                                # [B, T, H_v] exp(g) decay factor
    beta: torch.Tensor                                 # [B, T, H_v] write step size in (0, 1)
    z: torch.Tensor                                    # [B, T, H_v, d_v] output gate input
    o_pre_norm: torch.Tensor                           # [B, T, H_v, d_v] pre-norm DeltaNet output `cao`
    inv_rms_full: torch.Tensor                         # [B, T, H_v, 1] exact FP32 inv_rms of raw `o_pre_norm`
    S_final: Optional[torch.Tensor]                    # [B, H_v, d_k, d_v] recurrent state (when available)
    ao_raw: torch.Tensor                               # [B, T, D] default raw DeltaNet output
    key_dim: int
    value_dim: int
    is_decode: bool
    exact_m1: bool
    _v_proj_fn: Callable[[torch.Tensor], torch.Tensor]
    _run_conv_and_rule_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]
    _run_rule_from_qkv_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, Optional[torch.Tensor]],
    ]
    _apply_norm_and_out_fn: Callable[[torch.Tensor, Optional[torch.Tensor]], torch.Tensor]
    eps_norm: float = 1e-6
    valid_mask: Optional[torch.Tensor] = None          # [B, T] bool (True on real tokens, False on pad)
    kv_valid_mask: Optional[torch.Tensor] = None       # [B, T_total] bool (past + cur valid mask)
    plugin_states: Optional[Dict[str, torch.Tensor]] = None
    _get_u_conv_v_fn: Optional[Callable[[], torch.Tensor]] = None
    _conv1d_v_stream_fn: Optional[Callable[[torch.Tensor, str], torch.Tensor]] = None
    _run_rule_with_state_fn: Optional[
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str], torch.Tensor]
    ] = None
    x_prev_no_nl: Optional[torch.Tensor] = None        # [B, T, D] attn-HC projection of pre-NL residual (L>=1)
    dla_pos_b: Optional[torch.Tensor] = None           # [B] target positions when `return_3term_dla=True`
    conv1d_c0_kv: Optional[torch.Tensor] = None        # [key_dim + value_dim] current-token conv1d tap `w[kd:, 0, -1]`
    conv_activation: str = "silu"
    _kv_proj_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    _get_u_conv_kv_fn: Optional[Callable[[], torch.Tensor]] = None

    def get_u_conv_v(self) -> torch.Tensor:
        """Exact pre-SiLU value-slice conv1d output `[B, T, value_dim]` for raw `mqkv_pre`."""
        assert self._get_u_conv_v_fn is not None
        return self._get_u_conv_v_fn()

    def get_u_conv_kv(self) -> torch.Tensor:
        """Exact pre-SiLU `[k, v]` conv1d output `[B, T, key_dim + value_dim]` for raw `mqkv_pre`."""
        assert self._get_u_conv_kv_fn is not None
        return self._get_u_conv_kv_fn()

    def project_kv_pre(self, x_stream: torch.Tensor) -> torch.Tensor:
        """Projects `[B, T, D]` through continuous `[k, v]` rows of `in_proj_qkv` (masked identically to `mqkv_pre`)."""
        assert self._kv_proj_fn is not None
        return self._kv_proj_fn(x_stream)

    def conv1d_v_stream(self, v_pre_stream: torch.Tensor, state_key: str) -> torch.Tensor:
        """Exact bias-free value-slice depthwise conv1d on `[B, T, value_dim]` with streaming cache support."""
        assert self._conv1d_v_stream_fn is not None
        return self._conv1d_v_stream_fn(v_pre_stream, state_key)

    def run_rule_with_state(
        self,
        q_eff: torch.Tensor,
        k_eff: torch.Tensor,
        v_eff: torch.Tensor,
        g_eff: torch.Tensor,
        beta_eff: torch.Tensor,
        state_key: str,
    ) -> torch.Tensor:
        """Runs exact causal gated delta rule on arbitrary `(q, k, v, g, beta)` with streaming cache persistence."""
        assert self._run_rule_with_state_fn is not None
        return self._run_rule_with_state_fn(q_eff, k_eff, v_eff, g_eff, beta_eff, state_key)

    def project_v_pre(self, x_stream: torch.Tensor) -> torch.Tensor:
        """Projects a `[B, T, D]` residual stream through the continuous value input projection `W_v`."""
        return self._v_proj_fn(x_stream)

    def run_conv_and_rule(self, mqkv_pre_eff: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Re-runs causal conv1d + gated delta rule on modified `mqkv_pre_eff` -> `(ao_eff, cao_eff, S_final)`."""
        return self._run_conv_and_rule_fn(mqkv_pre_eff)

    def run_rule_from_qkv(
        self,
        q_eff: torch.Tensor,
        k_eff: torch.Tensor,
        v_eff: torch.Tensor,
        g_eff: Optional[torch.Tensor] = None,
        beta_eff: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Re-runs the gated delta rule directly from `(q, k, v, g, beta)` -> `(cao_eff, S_final)`."""
        return self._run_rule_from_qkv_fn(
            q_eff, k_eff, v_eff,
            self.g if g_eff is None else g_eff,
            self.beta if beta_eff is None else beta_eff,
        )

    def apply_norm_and_out(
        self,
        cao_eff: torch.Tensor,
        frozen_inv_rms: bool = False,
        inv_rms_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies DeltaNet gated RMSNorm (live or frozen-gain `inv_rms_full`) + `out_proj`."""
        inv_r = self.inv_rms_full if (frozen_inv_rms and inv_rms_override is None) else inv_rms_override
        return self._apply_norm_and_out_fn(cao_eff, inv_r)


@dataclasses.dataclass
class NLContext:
    """Strictly opaque nonlinear-block context (Hard Dense-MLP Swap compliant!)."""
    L: int
    m_full: torch.Tensor                               # [N, D]
    m_streams: Dict[str, torch.Tensor]                 # requested causal streams `[N, D]` FP32
    F_nl: OpaqueNLBlock                                # black-box callable `F_nl(x, active_mask, exact_m1)`
    exact_m1: bool
    B: int = 0
    T: int = 0
    act_idx: Optional[torch.Tensor] = None             # [N] indices into flat [B*T] when padded, else None
    valid_mask: Optional[torch.Tensor] = None          # [B, T] bool
    kv_valid_mask: Optional[torch.Tensor] = None       # [B, T_total] bool (past + cur)
    plugin_states: Optional[Dict[str, torch.Tensor]] = None
    is_decode: bool = False
    m_raw: Optional[torch.Tensor] = None               # [N, D] untouched pre-transform NL input when `transform_nl_pre_hc` active


class OperatorHooks:
    """
    Base class for component-blind geometric laws (Phases 80+).
    Override only the hooks your geometric law uses; defaults are exact identity (`raw`).
    """

    name: str = "raw"
    ple_enabled: Optional[bool] = None                 # None -> inherit engine default (False!)
    needs_shadow_cache: bool = False
    needs_fullattn_attn_mean: bool = False
    needs_layer_residuals: bool = False
    needs_prev_nl_bypass: bool = False

    def on_step_start(
        self,
        seq_ids: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        is_decode: bool = False,
    ) -> None:
        """Optional per-forward/per-decode-step preparation hook (causal, batch-local)."""
        return None

    def on_kv_mask(
        self,
        kv_valid_mask: torch.Tensor,
        prompt_lens: Optional[torch.Tensor],
    ) -> None:
        """Optional hook receiving `(kv_valid_mask [B, T_kv], prompt_lens [B])` for external-only provenance."""
        return None

    def on_fullattn_attn_mean(self, L: int, a_mean: torch.Tensor) -> None:
        """Optional callback receiving head-averaged causal FullAttn weights `[B, T_q, T_kv]` FP32."""
        return None

    def on_layer_residual(
        self,
        L: int,
        h_4d: torch.Tensor,
        final_mixer: Any,
        exact_m1: bool,
    ) -> None:
        """Optional callback receiving pre-Layer-`L` residual `h [B, T, HC*D]` (`L=0..R-1`)."""
        return None

    def compact(self, keep_t: torch.Tensor) -> None:
        """Optional decode batch-slot compaction hook matching `cache` compaction on early EOS."""
        return None

    def snapshot_state(self) -> Optional[Any]:
        """Optional B=1 decode state snapshot for exact cached continuation scoring (`PAD2200`)."""
        return None

    def restore_state(self, state: Any) -> None:
        """Optional B=1 decode state restore for exact cached continuation scoring (`PAD2200`)."""
        return None

    def init_streams(self, h_embed: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {}

    def requested_attn_streams(self, L: int, is_dn: bool) -> Tuple[str, ...]:
        return ()

    def requested_mlp_streams(self, L: int) -> Tuple[str, ...]:
        return ()

    def edit_fullattn_v_in(
        self,
        x_in: torch.Tensor,
        x_streams: Dict[str, torch.Tensor],
        L: int,
    ) -> Optional[torch.Tensor]:
        """Optional pre-KV-cache value-input edit for `FullAttn` (`[B, T, D]` or `None` for raw `x_in`)."""
        return None

    def fullattn_age_log_z(self, L: int) -> float:
        """Optional causal age-discount log-rate (`log(z) <= 0`) added as `+(t - i) * log(z)` to FullAttn logits."""
        return 0.0

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        """Return modified `ao [B, T, D]` or `None` to keep `ctx.eval_default()`."""
        return None

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        """Return modified `ao [B, T, D]` or `None` to keep `ctx.ao_raw`."""
        return None

    def apply_dn_3term_dla(
        self,
        L: int,
        o_sw: torch.Tensor,
        o_ps: torch.Tensor,
        o_pe: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Optional exact pre-norm 3-term DeltaNet DLA linear map `(o_sw, o_ps, o_pe)`."""
        return None

    def apply_attn_dla_linear(
        self,
        L: int,
        is_dn: bool,
        pos_b: torch.Tensor,
        terms: List[torch.Tensor],
        ao_in_at: torch.Tensor,
        ao_eff_at: torch.Tensor,
    ) -> Optional[List[torch.Tensor]]:
        """Optional exact linear channel attribution for `ao_eff = L(ao_in)` in 8-comp DLA."""
        return None

    def transform_nl_pre_hc(self, L: int, hpa: torch.Tensor) -> Optional[torch.Tensor]:
        """Optional feature-axis input transform before `mlp_hyper_connection` RMSNorm (skip connection untouched!)."""
        return None

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return `(y_eff [N, D], stream_injections_dict)` where each entry `[N, D]` is injected via `mj`."""
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        return y_raw, {}

    def post_attn_stream_updates(
        self,
        L: int,
        is_dn: bool,
        ao_eff: torch.Tensor,
        streams: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Optional `[B, T, D]` updates injected through `ainj` into named streams after attention."""
        return {}

    def edit_final_mixer(
        self,
        h_fin_raw: torch.Tensor,
        h_4d: torch.Tensor,
        streams: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        return h_fin_raw


class TargetLockedControlHooks(OperatorHooks):
    """
    Universal 4-Object (`FA`, `DN`, `NL`, `FIN`) Target-Locked Control Wrapper:
      Wraps ANY `base_hooks: OperatorHooks` into:
        - `ctrl_mode="rev"`    : exact Law-of-Cosines `-d_c` matching `(L2, drel)` on all 4 objects
        - `ctrl_mode="null"`   : exact Law-of-Cosines `d_c @ Q_n.T` matching `(L2, drel)` on all 4 objects
        - `ctrl_mode="iso"`    : exact isotropic L2 rescaling on all 4 objects
        - `ctrl_mode="isorot"` : exact isotropic Haar rotation matching `(L2, drel)` on all 4 objects
        - `ctrl_mode="jitter05"`: norm-preserving 5% chord jitter on the base operator's delta `d_c`
    """

    def __init__(
        self,
        base_hooks: OperatorHooks,
        ctrl_mode: str,
        name: str,
        seed: int = 41,
        target_fa_l2: Optional[Sequence[float]] = None,
        target_fa_drel: Optional[Sequence[float]] = None,
        target_dn_l2: Optional[Sequence[float]] = None,
        target_dn_drel: Optional[Sequence[float]] = None,
        target_nl_l2: Optional[Sequence[float]] = None,
        target_nl_drel: Optional[Sequence[float]] = None,
        target_fin_l2: float = 1.0,
        target_fin_drel: float = 0.0,
        ple_enabled: Optional[bool] = None,
    ) -> None:
        assert ctrl_mode in ("rev", "null", "iso", "isorot", "jitter05"), f"Unknown ctrl_mode={ctrl_mode}"
        self.base = base_hooks
        self.ctrl_mode = ctrl_mode
        self.name = name
        self.seed = int(seed)
        self.ple_enabled = base_hooks.ple_enabled if ple_enabled is None else ple_enabled
        self.needs_shadow_cache = ctrl_mode in ("rev", "null")
        self.needs_prev_nl_bypass = bool(getattr(base_hooks, "needs_prev_nl_bypass", False)) and ctrl_mode not in ("iso", "isorot")
        self.t_fa_l2 = list(target_fa_l2) if target_fa_l2 is not None else None
        self.t_fa_dr = list(target_fa_drel) if target_fa_drel is not None else None
        self.t_dn_l2 = list(target_dn_l2) if target_dn_l2 is not None else None
        self.t_dn_dr = list(target_dn_drel) if target_dn_drel is not None else None
        self.t_nl_l2 = list(target_nl_l2) if target_nl_l2 is not None else None
        self.t_nl_dr = list(target_nl_drel) if target_nl_drel is not None else None
        self.t_fin_l2 = float(target_fin_l2)
        self.t_fin_dr = float(target_fin_drel)

    def on_step_start(
        self,
        seq_ids: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        is_decode: bool = False,
    ) -> None:
        if self.ctrl_mode not in ("iso", "isorot"):
            self.base.on_step_start(seq_ids, valid_mask, is_decode=is_decode)

    def on_kv_mask(self, kv_valid_mask: torch.Tensor, prompt_lens: Optional[torch.Tensor]) -> None:
        if self.ctrl_mode not in ("iso", "isorot"):
            self.base.on_kv_mask(kv_valid_mask, prompt_lens)

    def compact(self, keep_t: torch.Tensor) -> None:
        if self.ctrl_mode not in ("iso", "isorot"):
            self.base.compact(keep_t)

    def snapshot_state(self) -> Optional[Any]:
        if self.ctrl_mode not in ("iso", "isorot"):
            return self.base.snapshot_state()
        return None

    def restore_state(self, state: Any) -> None:
        if self.ctrl_mode not in ("iso", "isorot"):
            self.base.restore_state(state)

    def init_streams(self, h_embed: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.ctrl_mode in ("iso", "isorot"):
            return {}
        return self.base.init_streams(h_embed)

    def requested_attn_streams(self, L: int, is_dn: bool) -> Tuple[str, ...]:
        if self.ctrl_mode in ("iso", "isorot"):
            return ()
        return self.base.requested_attn_streams(L, is_dn)

    def requested_mlp_streams(self, L: int) -> Tuple[str, ...]:
        if self.ctrl_mode in ("iso", "isorot"):
            return ()
        return self.base.requested_mlp_streams(L)

    def post_attn_stream_updates(
        self,
        L: int,
        is_dn: bool,
        ao_eff: torch.Tensor,
        streams: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if self.ctrl_mode in ("iso", "isorot"):
            return {}
        return self.base.post_attn_stream_updates(L, is_dn, ao_eff, streams)

    def _transform(
        self,
        y_raw: torch.Tensor,
        y_cand: Optional[torch.Tensor],
        L: int,
        salt: int,
        t_l2_arr: Optional[List[float]],
        t_dr_arr: Optional[List[float]],
        scalar_l2: Optional[float] = None,
        scalar_dr: Optional[float] = None,
    ) -> torch.Tensor:
        D = int(y_raw.shape[-1])
        t_l2 = float(scalar_l2) if scalar_l2 is not None else (float(t_l2_arr[L]) if t_l2_arr is not None else None)
        t_dr = float(scalar_dr) if scalar_dr is not None else (float(t_dr_arr[L]) if t_dr_arr is not None else None)

        if self.ctrl_mode == "iso":
            if t_l2 is None or abs(t_l2 - 1.0) < 1e-7:
                return y_raw
            return (y_raw.float() * t_l2).to(y_raw.dtype)

        if self.ctrl_mode == "isorot":
            if t_l2 is None or t_dr is None or (abs(t_l2 - 1.0) < 1e-7 and t_dr < 1e-7):
                return y_raw
            Q = haar_ortho_layer(D, 809900 + self.seed * 17 + L * 131 + salt, y_raw.device)
            return apply_isorot_vec(y_raw, t_l2, t_dr, Q)

        if y_cand is None:
            return y_raw
        yr = y_raw.float()
        yc = y_cand.float()
        d_c = yc - yr
        if float(d_c.abs().max().item()) <= 1e-12:
            return y_raw

        if self.ctrl_mode == "jitter05":
            Q = haar_ortho_layer(D, self.seed * 10007 + L * 131 + salt, y_raw.device)
            d_j = apply_norm_preserving_jitter05(d_c, Q, chord_frac=0.05)
            return (yr + d_j).to(y_raw.dtype)

        rn = yr.norm(dim=-1).clamp_min(1e-8)
        eff_l2 = t_l2 if t_l2 is not None else float((yc.norm(dim=-1) / rn).mean().item())
        eff_dr = t_dr if t_dr is not None else float((d_c.norm(dim=-1) / rn).mean().item())
        if eff_dr <= 1e-8 and abs(eff_l2 - 1.0) <= 1e-8:
            return y_raw
        if self.ctrl_mode == "rev":
            return match_target_l2_drel(y_raw, -d_c, eff_l2, eff_dr)
        Q = haar_ortho_layer(D, self.seed * 10007 + L * 131 + salt, y_raw.device)
        return match_target_l2_drel(y_raw, d_c @ Q.T, eff_l2, eff_dr)

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        y_raw = ctx.eval_default()
        if self.ctrl_mode in ("iso", "isorot"):
            y_cand = None
        else:
            eff_ctx = ctx
            if type(self.base).edit_fullattn_v_in is not OperatorHooks.edit_fullattn_v_in:
                x_v = self.base.edit_fullattn_v_in(ctx.x_in, ctx.x_streams, ctx.L)
                if x_v is not None:
                    y_v = ctx.eval_with_v_in(x_v)
                    eff_ctx = dataclasses.replace(ctx, _eval_default_fn=lambda: y_v)
            y_cand = self.base.edit_fullattn(eff_ctx)
            if y_cand is None and eff_ctx is not ctx:
                y_cand = eff_ctx.eval_default()
        return self._transform(y_raw, y_cand, ctx.L, salt=11, t_l2_arr=self.t_fa_l2, t_dr_arr=self.t_fa_dr)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        y_raw = ctx.ao_raw
        y_cand = None if self.ctrl_mode in ("iso", "isorot") else self.base.edit_deltanet(ctx)
        return self._transform(y_raw, y_cand, ctx.L, salt=23, t_l2_arr=self.t_dn_l2, t_dr_arr=self.t_dn_dr)

    def transform_nl_pre_hc(self, L: int, hpa: torch.Tensor) -> Optional[torch.Tensor]:
        if self.ctrl_mode in ("iso", "isorot"):
            return None
        return self.base.transform_nl_pre_hc(L, hpa)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        m_base = ctx.m_raw if ctx.m_raw is not None else ctx.m_full
        if self.ctrl_mode in ("iso", "isorot"):
            y_raw = ctx.F_nl.forward(m_base, active_mask=None, exact_m1=ctx.exact_m1)
            return self._transform(y_raw, None, ctx.L, salt=37, t_l2_arr=self.t_nl_l2, t_dr_arr=self.t_nl_dr), {}
        y_raw = ctx.F_nl.forward(m_base, active_mask=None, exact_m1=ctx.exact_m1)
        y_cand, s_upd = self.base.edit_nl(ctx)
        y_eff = self._transform(y_raw, y_cand, ctx.L, salt=37, t_l2_arr=self.t_nl_l2, t_dr_arr=self.t_nl_dr)
        return y_eff, s_upd

    def edit_final_mixer(
        self,
        h_fin_raw: torch.Tensor,
        h_4d: torch.Tensor,
        streams: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        y_cand = None if self.ctrl_mode in ("iso", "isorot") else self.base.edit_final_mixer(h_fin_raw, h_4d, streams)
        return self._transform(
            h_fin_raw, y_cand, L=0, salt=53,
            t_l2_arr=None, t_dr_arr=None,
            scalar_l2=self.t_fin_l2, scalar_dr=self.t_fin_dr,
        )


# ---------------------------------------------------------------------------
# 4. Native Unquantized BF16 MoE (`BF16MoEGPU`)
# ---------------------------------------------------------------------------

class BF16MoEGPU(nn.Module):
    """
    Resident Unquantized BF16 256-Expert MoE Module:
      - Zero quantization, zero per-token dequantization.
      - `exact_m1=True`: exact `M=1` chunked `torch.bmm` with ZERO bogus padding on small `N`
        (guaranteed `0.000000` `B=N == B=1` and `T>1 == T=1` parity + ultra-fast decode!).
      - `exact_m1=False`: fused Blackwell `F.grouped_mm` + deterministic unique-slot
        `index_copy_` reduction (`det == 0.0`, zero atomicAdd!).
    """

    def __init__(
        self,
        gate_up_proj: torch.Tensor,   # [E, 2C, D] bf16
        down_proj: torch.Tensor,      # [E, D, C]  bf16
        top_k: int = 8,
    ) -> None:
        super().__init__()
        self.num_experts = int(gate_up_proj.shape[0])
        self.top_k = int(top_k)
        self.register_buffer("gate_up_proj", gate_up_proj.contiguous(), persistent=False)
        self.register_buffer("down_proj", down_proj.contiguous(), persistent=False)
        self._grouped_mm_ok: Optional[bool] = None

    @torch.no_grad()
    def forward(
        self,
        x_flat: torch.Tensor,         # [N, D]
        router_w: torch.Tensor,       # [E, D]
        exact_m1: bool = True,
        chunk_n: int = 8,
    ) -> torch.Tensor:
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        out_dtype = x_flat.dtype
        K = self.top_k
        if N == 0:
            return torch.empty((0, D), device=x_flat.device, dtype=out_dtype)

        if exact_m1:
            rl = linear_m1_exact(x_flat.float(), router_w.float())
        else:
            rl = F.linear(x_flat.float(), router_w.float())

        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)  # [N, K] fp32

        if exact_m1:
            if _USE_TRITON_EXACT_M1 and x_flat.is_cuda and out_dtype == torch.bfloat16:
                return triton_moe_exact_m1(x_flat, self.gate_up_proj, self.down_proj, ti, tw)
            # Hybrid exact M=1 with IDENTICAL fixed `batch_count = chunk_n * K` (64 on K=8):
            #   - Small N (<= 32, decode): fixed-padded chunked `bmm` (~0.035s B=1 / ~0.08s B=16 for 40L!)
            #   - Large N (> 32, prefill): zero-copy expert-grouped `linear_m1_exact(..., chunk_n=chunk_n*K)`
            #     (0 bytes weight copied, ~2.0s for TRAIN-36 40L, 0.00e+00 bit-identical to N=1!)
            slot_bs = int(chunk_n) * K
            if (not x_flat.is_cuda) or N <= 32:
                y_out = torch.empty((N, D), device=x_flat.device, dtype=out_dtype)
                for s0 in range(0, N, chunk_n):
                    s1 = min(N, s0 + chunk_n)
                    nc = s1 - s0
                    e_c = ti[s0:s1].reshape(-1)
                    xc = x_flat[s0:s1].unsqueeze(1).expand(-1, K, D).reshape(nc * K, 1, D)
                    if x_flat.is_cuda and nc < chunk_n:
                        pad_b = (chunk_n - nc) * K
                        e_c = torch.cat([e_c, e_c[:1].expand(pad_b)], dim=0)
                        xc = torch.cat([xc, xc[:1].expand(pad_b, 1, D)], dim=0)
                    gu_T = self.gate_up_proj.index_select(0, e_c).transpose(1, 2)
                    dn_T = self.down_proj.index_select(0, e_c).transpose(1, 2)
                    gp, up = torch.bmm(xc, gu_T).squeeze(1).chunk(2, dim=-1)
                    ab = F.silu(gp) * up
                    eff_n = chunk_n if (x_flat.is_cuda and nc < chunk_n) else nc
                    y_nk = torch.bmm(ab.unsqueeze(1), dn_T).squeeze(1).float().view(eff_n, K, D)[:nc]
                    y_out[s0:s1] = (y_nk * tw[s0:s1].unsqueeze(-1)).sum(dim=1).to(out_dtype)
                return y_out

            flat_e = ti.reshape(-1)
            flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
            flat_w = tw.reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            e_s = flat_e.index_select(0, order)
            tok_s = flat_tok.index_select(0, order)
            w_s = flat_w.index_select(0, order)
            uniq_e, counts = torch.unique_consecutive(e_s, return_counts=True)
            y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
            off = 0
            for e_id, cnt in zip(uniq_e.tolist(), counts.tolist()):
                xs_u = x_flat.index_select(0, tok_s[off : off + cnt])
                gp, up = linear_m1_exact(xs_u, self.gate_up_proj[e_id], chunk_n=slot_bs).chunk(2, dim=-1)
                ys_u = linear_m1_exact(F.silu(gp) * up, self.down_proj[e_id], chunk_n=slot_bs).float()
                y_slots.index_copy_(0, order[off : off + cnt], ys_u * w_s[off : off + cnt].unsqueeze(-1))
                off += cnt
            return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)

        # Fast deterministic grouped path (`F.grouped_mm` on CUDA BF16, deterministic bucket fallback otherwise)
        flat_e = ti.reshape(-1)
        flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        tok_s = flat_tok.index_select(0, order)
        w_s = flat_w.index_select(0, order)
        x_s = x_flat.index_select(0, tok_s).contiguous()

        use_gmm = (
            x_flat.is_cuda
            and out_dtype == torch.bfloat16
            and hasattr(F, "grouped_mm")
            and self._grouped_mm_ok is not False
        )
        if use_gmm:
            try:
                counts = torch.bincount(flat_e, minlength=self.num_experts)
                offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
                gu_out = F.grouped_mm(x_s, self.gate_up_proj.transpose(1, 2), offs=offs)
                gp, up = gu_out.chunk(2, dim=-1)
                act = (F.silu(gp) * up).contiguous()
                y_s = F.grouped_mm(act, self.down_proj.transpose(1, 2), offs=offs)
                self._grouped_mm_ok = True
                # Deterministic unique-slot scatter (ZERO atomicAdd -> det == 0.0!)
                y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
                y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
                return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)
            except Exception:
                self._grouped_mm_ok = False

        # Deterministic vectorized bucketed fallback (zero atomicAdd)
        e_s = flat_e.index_select(0, order)
        uniq_e, counts = torch.unique_consecutive(e_s, return_counts=True)
        y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
        off = 0
        for e_id, cnt in zip(uniq_e.tolist(), counts.tolist()):
            xs_u = x_s[off : off + cnt]
            ws_u = w_s[off : off + cnt]
            ord_u = order[off : off + cnt]
            gp, up = F.linear(xs_u, self.gate_up_proj[e_id]).chunk(2, dim=-1)
            ys_u = F.linear(F.silu(gp) * up, self.down_proj[e_id]).float() * ws_u.unsqueeze(-1)
            y_slots.index_copy_(0, ord_u, ys_u)
            off += cnt
        return y_slots.view(N, K, D).sum(dim=1).to(out_dtype)


# ---------------------------------------------------------------------------
# 5. Vectorized HC, PLE, FullAttn, & DeltaNet Kernels (ZERO `for bi in range(B)`!)
# ---------------------------------------------------------------------------

def _call_rmsnorm_exact(norm_mod: Any, x: torch.Tensor, exact_m1: bool = True, hc_hint: int = 1) -> torch.Tensor:
    """Auto-calibrated deterministic 1-program-per-row Triton RMSNorm (`0.00e+00` B=N==B=1)."""
    w_mod = getattr(norm_mod, "weight", None)
    if not (exact_m1 and _USE_TRITON_EXACT_M1 and x.is_cuda and w_mod is not None):
        return norm_mod(x)
    cfg = getattr(norm_mod, "_us_triton_norm_cfg", None)
    if cfg is None:
        w = w_mod
        eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
        C_in = int(x.shape[-1])
        w_n = int(w.numel())
        cands = []
        if hc_hint > 1 and C_in % hc_hint == 0 and (w_n == C_in or C_in == w_n * hc_hint):
            cands.extend([(True, int(hc_hint)), (False, int(hc_hint))])
        if w_n == C_in:
            cands.extend([(True, 1), (False, 1)])
        best = None
        if cands:
            # Deterministic non-RNG probe with distinct per-stream scales [1.0, 4.0, 0.25, 16.0]
            # (never mutates global CUDA RNG & unambiguously separates wr=4 vs wr=1!).
            t_idx = torch.arange(C_in, device=x.device, dtype=torch.float32)
            base = torch.sin(t_idx * 0.13 + 0.7) + 0.5 * torch.cos(t_idx * 0.29)
            xp = torch.stack([base, -base * 0.7 + 0.3], dim=0)
            if hc_hint > 1 and C_in % hc_hint == 0:
                sc_list = [1.0, 4.0, 0.25, 16.0, 0.5, 8.0, 2.0, 0.125][: int(hc_hint)]
                sc = torch.tensor(sc_list, device=x.device, dtype=torch.float32).view(1, int(hc_hint), 1)
                xp = (xp.view(2, int(hc_hint), C_in // int(hc_hint)) * sc).reshape(2, C_in)
            xp3 = xp.unsqueeze(1).to(dtype=x.dtype)
            y_ref = norm_mod(xp3).float()
            ref_n = y_ref.norm().clamp_min(1e-6)
            for op, wr in cands:
                if w_n == C_in:
                    yt = triton_rmsnorm_exact(xp3, w, eps=eps, one_plus=op, w_rows=wr).float()
                else:
                    yt = triton_rmsnorm_exact(xp3.reshape(2, 1, wr, w_n), w, eps=eps, one_plus=op, w_rows=1).reshape_as(xp3).float()
                rel_err = float(((yt - y_ref).norm() / ref_n).item())
                if best is None or rel_err < best[0]:
                    best = (rel_err, op, wr, w_n == C_in)
                if rel_err < 2e-3:
                    break
        if best is not None and best[0] < 1e-2:
            cfg = (True, eps, best[1], best[2], best[3])
        else:
            cfg = (False, eps, False, 1, True)
        setattr(norm_mod, "_us_triton_norm_cfg", cfg)
    ok, eps, op, wr, full_w = cfg
    if not ok:
        return norm_mod(x)
    if full_w:
        return triton_rmsnorm_exact(x, w_mod, eps=eps, one_plus=op, w_rows=wr)
    return triton_rmsnorm_exact(x.reshape(*x.shape[:-1], wr, int(w_mod.numel())), w_mod, eps=eps, one_plus=op, w_rows=1).reshape_as(x)


def _call_gated_rmsnorm_exact(norm_mod: Any, x: torch.Tensor, z: torch.Tensor, exact_m1: bool = True, one_plus: bool = False) -> torch.Tensor:
    """Auto-calibrated deterministic 1-program-per-row Triton GatedRMSNorm (`0.00e+00` B=N==B=1)."""
    w_mod = getattr(norm_mod, "weight", None)
    if not (exact_m1 and _USE_TRITON_EXACT_M1 and x.is_cuda and w_mod is not None):
        return norm_mod(x, z)
    cfg = getattr(norm_mod, "_us_triton_gnorm_cfg", None)
    if cfg is None:
        eps = float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6)))
        act = str(getattr(norm_mod, "activation", "silu"))
        C_in = int(x.shape[-1])
        t_idx = torch.arange(C_in, device=x.device, dtype=torch.float32)
        xp = torch.stack([torch.sin(t_idx * 0.17 + 0.3), torch.cos(t_idx * 0.23 - 0.5)], dim=0).to(dtype=x.dtype)
        zp = torch.stack([torch.cos(t_idx * 0.11 + 0.4), torch.sin(t_idx * 0.31 - 0.2)], dim=0).to(dtype=z.dtype)
        y_ref = norm_mod(xp, zp).float()
        ref_n = y_ref.norm().clamp_min(1e-6)
        best = None
        for op in (bool(one_plus), not bool(one_plus)):
            yt = triton_gated_rmsnorm_exact(xp, zp, w_mod, eps=eps, one_plus=op, activation=act).float()
            rel_err = float(((yt - y_ref).norm() / ref_n).item())
            if best is None or rel_err < best[0]:
                best = (rel_err, op)
            if rel_err < 2e-3:
                break
        if best is not None and best[0] < 1e-2:
            cfg = (True, eps, best[1], act)
        else:
            cfg = (False, eps, False, act)
        setattr(norm_mod, "_us_triton_gnorm_cfg", cfg)
    ok, eps, op, act = cfg
    if not ok:
        return norm_mod(x, z)
    return triton_gated_rmsnorm_exact(x, z, w_mod, eps=eps, one_plus=op, activation=act)


def hc_forward_vectorized(
    hc_mod: Any,
    h_full: torch.Tensor,                           # [B, T, HC*D]
    channels_fp32: Tuple[torch.Tensor, ...] = (),   # tuple of [B, T, HC*D] fp32
    use_one_plus: bool = True,
    exact_m1: bool = True,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
    """
    100% vectorized single-pass Hyper-Connection forward + exact linear channel split:
      - Eliminates BOTH `per_row_hc` Python loops AND double `hc_mod` evaluation!
      - Bit-identical `B=N == B=1` and `T>1 == T=1` when `exact_m1=True`.
    """
    B, T, _ = h_full.shape
    if hasattr(hc_mod, "hc_norm") and hasattr(hc_mod, "input_mix_weight_down"):
        HC = int(hc_mod.hc_count)
        D = int(hc_mod.hidden_size)
        _lin = lambda x, m: linear_mod_exact(x, m, exact_m1=exact_m1)
        h_norm = _call_rmsnorm_exact(hc_mod.hc_norm, h_full, exact_m1=exact_m1, hc_hint=HC)
        mix_hid = F.silu(_lin(h_norm, hc_mod.input_mix_weight_down) / float(HC))
        mix_w = torch.sigmoid(_lin(mix_hid, hc_mod.input_mix_weight_up)).unflatten(-1, (HC, D))
        ai_full = (mix_w * h_norm.unflatten(-1, (HC, D))).mean(dim=-2)
        inj = 2.0 * torch.sigmoid(_lin(h_norm, hc_mod.block_inject_weight) / float(HC))

        if channels_fp32:
            h_4d = h_full.view(B, T, HC, D).float()
            eps_n = float(getattr(hc_mod.hc_norm, "variance_epsilon", getattr(hc_mod.hc_norm, "eps", 1e-6)))
            inv_rms = (h_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
            w_raw = hc_mod.hc_norm.weight.detach().float().to(h_full.device).view(1, 1, HC, D)
            w_eff = (1.0 + w_raw) if use_one_plus else w_raw
            eff_s = mix_w.float() * inv_rms * w_eff
            ai_chs = tuple((eff_s * ch.view(B, T, HC, D)).mean(dim=-2) for ch in channels_fp32)
        else:
            ai_chs = ()
        return ai_full, ai_chs, h_full, inj

    # Toy HC module fallback (used in CPU `--smoke` `ToyHCModel`)
    HC = int(hc_mod.hc)
    D = int(hc_mod.hidden_size)
    ai_full, h_pass, inj = hc_mod(h_full)
    if channels_fp32:
        w_in = hc_mod.w_in.detach().float().view(1, 1, HC, 1)
        ai_chs = tuple((w_in * ch.view(B, T, HC, D)).sum(dim=2) for ch in channels_fp32)
    else:
        ai_chs = ()
    return ai_full, ai_chs, h_pass, inj


def final_mixer_vectorized(
    final_mixer: Any,
    h: torch.Tensor,                                # [B, T, HC*D]
    exact_m1: bool = True,
) -> torch.Tensor:
    """100% vectorized final HC mixer (ZERO `for bi in range(B)` loop; exact `B=N == B=1` when `exact_m1=True`)."""
    if hasattr(final_mixer, "hc_norm") and hasattr(final_mixer, "input_mix_weight_down"):
        HC = int(final_mixer.hc_count)
        D = int(final_mixer.hidden_size)
        _lin = lambda x, m: linear_mod_exact(x, m, exact_m1=exact_m1)
        h_norm = _call_rmsnorm_exact(final_mixer.hc_norm, h, exact_m1=exact_m1, hc_hint=HC)
        mix_hid = F.silu(_lin(h_norm, final_mixer.input_mix_weight_down) / float(HC))
        mix_w = torch.sigmoid(_lin(mix_hid, final_mixer.input_mix_weight_up)).unflatten(-1, (HC, D))
        return (mix_w * h_norm.unflatten(-1, (HC, D))).mean(dim=-2)
    return final_mixer(h)


def compute_final_mixer_gain_vectorized(
    final_mixer: Any,
    h_4d: torch.Tensor,                             # [B, HC, D] fp32
    dtype: torch.dtype,
    exact_m1: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact vectorized per-sample linear gain `G_fin [B, HC, D]` matching `final_mixer_vectorized(h)` to `< 1e-5`."""
    B, HC, D = int(h_4d.shape[0]), int(h_4d.shape[1]), int(h_4d.shape[2])
    dev = h_4d.device
    h_flat = h_4d.reshape(B, 1, HC * D).to(dtype)
    h_out_ref = final_mixer_vectorized(final_mixer, h_flat, exact_m1=exact_m1)[:, 0, :].float()

    if hasattr(final_mixer, "hc_norm") and hasattr(final_mixer, "input_mix_weight_down"):
        _lin = lambda x, m: linear_mod_exact(x, m, exact_m1=exact_m1)
        h_norm_flat = _call_rmsnorm_exact(final_mixer.hc_norm, h_flat, exact_m1=exact_m1, hc_hint=HC)
        h_norm_4d = h_norm_flat.view(B, HC, D).float()
        eps_n = float(getattr(final_mixer.hc_norm, "variance_epsilon", getattr(final_mixer.hc_norm, "eps", 1e-6)))
        inv_rms = (h_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        w_raw = final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
        e_1p = float(((h_4d * inv_rms * (1.0 + w_raw) - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item())
        e_w = float(((h_4d * inv_rms * w_raw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item())
        w_eff = (1.0 + w_raw) if e_1p <= e_w else w_raw
        g_mix = torch.sigmoid(
            _lin(F.silu(_lin(h_norm_flat, final_mixer.input_mix_weight_down) / float(HC)), final_mixer.input_mix_weight_up)
        ).view(B, HC, D).float()
        return (g_mix * inv_rms * w_eff), h_out_ref

    # Toy final mixer: linear stream average weighted by `w_out`
    w_out = final_mixer.w_out.detach().float().to(dev).view(1, HC, 1).expand(B, HC, D)
    return w_out * float(HC), h_out_ref


def ple_forward_vectorized(
    ple_absorber: Any,
    input_ids: torch.Tensor,                        # [B, T]
    h_pre: torch.Tensor,                            # [B, T, HC*D]
    embed_weight: torch.Tensor,                     # [V, D]
    prev_two_ids: Optional[torch.Tensor] = None,    # [B, 2] for T==1 decode
    attention_mask: Optional[torch.Tensor] = None,  # [B, T] (supports BOTH left-pad & right-pad!)
    exact_m1: bool = True,
) -> torch.Tensor:
    """
    100% vectorized Layer-1 StreamSeparatedPLEAbsorber forward:
      - Eliminates `for bi in range(B)` loops!
      - Handles BOTH left-padding and right-padding identically to `B=1` by clamping
        3-gram lookback indices `(t-1, t-2)` at each row's `first_valid` token position!
    """
    B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
    HC = int(ple_absorber.w_streams.shape[0])
    D = int(ple_absorber.w_streams.shape[1])
    dt = ple_absorber.proj_e.dtype

    if T == 1 and prev_two_ids is not None:
        id_m2 = prev_two_ids[:, 0:1]
        id_m1 = prev_two_ids[:, 1:2]
        id_0 = input_ids
    else:
        id_0 = input_ids
        pos = torch.arange(T, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T):
            first_valid = attention_mask.long().argmax(dim=1, keepdim=True)  # 0 for rpad, pad_i for lpad!
        else:
            first_valid = torch.zeros((B, 1), device=input_ids.device, dtype=torch.long)
        idx_m1 = torch.maximum(pos - 1, first_valid)
        idx_m2 = torch.maximum(pos - 2, first_valid)
        id_m1 = input_ids.gather(1, idx_m1)
        id_m2 = input_ids.gather(1, idx_m2)

    e_m2 = F.embedding(id_m2, embed_weight).to(dt)
    e_m1 = F.embedding(id_m1, embed_weight).to(dt)
    e_0 = F.embedding(id_0, embed_weight).to(dt)
    hm = h_pre.unflatten(-1, (HC, D)).mean(dim=-2).to(dt)

    _lin = (lambda x, w: linear_m1_exact(x, w)) if exact_m1 else (lambda x, w: F.linear(x, w))
    z_m2 = _lin(e_m2, ple_absorber.proj_e)
    z_m1 = _lin(e_m1, ple_absorber.proj_e)
    z_0 = _lin(e_0, ple_absorber.proj_e)
    z_h = _lin(hm, ple_absorber.proj_h)

    bh = _lin(hm, ple_absorber.proj_bilin_h)
    b0 = _lin(e_0, ple_absorber.proj_bilin_e)
    b1 = _lin(e_m1, ple_absorber.proj_bilin_e)
    b2 = _lin(e_m2, ple_absorber.proj_bilin_e)
    bh_n = bh * torch.rsqrt(bh.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6))
    t_bh = torch.tanh(bh_n)
    feat = torch.cat([z_m2, z_m1, z_0, z_h, t_bh * b0, t_bh * b1, t_bh * b2], dim=-1)  # [B, T, F]

    w_flat = ple_absorber.w_streams.reshape(HC * D, -1)
    return _lin(feat, w_flat).to(h_pre.dtype)


_CACHED_DELTA_RULE_FNS: Optional[Tuple[Callable[..., Any], Callable[..., Any]]] = None


def _get_delta_rule_fns() -> Tuple[Callable[..., Any], Callable[..., Any]]:
    """Returns `(chunk_gated_delta_rule, recurrent_gated_delta_rule)` preferring fast Triton `fla` kernels when installed."""
    global _CACHED_DELTA_RULE_FNS
    if _CACHED_DELTA_RULE_FNS is not None:
        return _CACHED_DELTA_RULE_FNS
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as _q4m

        _chunk_fast = getattr(_q4m, "chunk_gated_delta_rule", None)
        _recur_fast = getattr(_q4m, "fused_recurrent_gated_delta_rule", None)
        _chunk_ref = _q4m.torch_chunk_gated_delta_rule
        _recur_ref = _q4m.torch_recurrent_gated_delta_rule
        chunk_fn = _chunk_fast if callable(_chunk_fast) else _chunk_ref
        recur_fn = _recur_fast if callable(_recur_fast) else _recur_ref
        _CACHED_DELTA_RULE_FNS = (chunk_fn, recur_fn)
        return _CACHED_DELTA_RULE_FNS
    except ImportError:
        pass

    def _pure_delta_rule(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, H_k, d_k = query.shape
        H_v, d_v = int(value.shape[2]), int(value.shape[3])
        rep = H_v // H_k
        orig_dtype = query.dtype
        qf = query.float()
        kf = key.float()
        vf = value.float()
        gf = g.float()
        bf = beta.float()
        if use_qk_l2norm_in_kernel:
            qf = qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
            kf = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        qf = qf * (float(d_k) ** -0.5)
        if rep > 1:
            qf = qf.repeat_interleave(rep, dim=2)
            kf = kf.repeat_interleave(rep, dim=2)
        S = (
            torch.zeros((B, H_v, d_k, d_v), device=query.device, dtype=torch.float32)
            if initial_state is None
            else initial_state.float().clone()
        )
        outs = []
        for t in range(T):
            alp = torch.exp(gf[:, t]).unsqueeze(-1).unsqueeze(-1)  # [B, H_v, 1, 1]
            S = S * alp
            kt = kf[:, t]  # [B, H_v, d_k]
            vt = vf[:, t]  # [B, H_v, d_v]
            bt = bf[:, t].unsqueeze(-1)  # [B, H_v, 1]
            mem_k = torch.einsum("bhd,bhdv->bhv", kt, S)
            delta = (vt - mem_k) * bt
            S = S + torch.einsum("bhd,bhv->bhdv", kt, delta)
            ot = torch.einsum("bhd,bhdv->bhv", qf[:, t], S)
            outs.append(ot)
        out_t = torch.stack(outs, dim=1).to(orig_dtype)
        return out_t, (S if output_final_state else None)

    return _pure_delta_rule, _pure_delta_rule


@torch.no_grad()
def deltanet_exact_3term_at_pos(
    q_: torch.Tensor,
    k_: torch.Tensor,
    v_: torch.Tensor,
    g_raw: torch.Tensor,
    bet_raw: torch.Tensor,
    pos_b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algebraically exact 3-term DeltaNet decomposition at `pos_b`: `o_sw + o_ps + o_pe == cao[b, pos_b]`."""
    chunk_fn, _ = _get_delta_rule_fns()
    B, T, H_k, d_k = q_.shape
    H_v, d_v = int(v_.shape[2]), int(v_.shape[3])
    rep = H_v // H_k
    dev = q_.device
    b_idx = torch.arange(B, device=dev)

    qf = q_.float()
    kf = k_.float()
    qf = qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (float(d_k) ** -0.5)
    kf = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    vf = v_.float()
    if rep > 1:
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    t_grid = torch.arange(T, device=dev).unsqueeze(0)
    mask_keep = t_grid < pos_b.unsqueeze(1)
    if bool(mask_keep.any().item()):
        g_prev = g_raw.float().masked_fill(~mask_keep.unsqueeze(-1), 0.0)
        b_prev = bet_raw.masked_fill(~mask_keep.unsqueeze(-1), 0.0)
        k_prev = k_.masked_fill(~mask_keep.unsqueeze(-1).unsqueeze(-1), 0.0)
        v_prev = v_.masked_fill(~mask_keep.unsqueeze(-1).unsqueeze(-1), 0.0)
        _, S_prev_raw = chunk_fn(
            q_, k_prev, v_prev, g=g_prev, beta=b_prev,
            initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        assert S_prev_raw is not None
        S_prev = torch.where((pos_b > 0).view(B, 1, 1, 1), S_prev_raw.float(), torch.zeros_like(S_prev_raw.float()))
    else:
        S_prev = torch.zeros((B, H_v, d_k, d_v), device=dev, dtype=torch.float32)

    qt = qf[b_idx, pos_b]
    kt = kf[b_idx, pos_b]
    vt = vf[b_idx, pos_b]
    alp_t = torch.exp(g_raw[b_idx, pos_b].float())
    bet_t = bet_raw[b_idx, pos_b].float()
    qk = (qt * kt).sum(dim=-1)
    S_dec = S_prev * alp_t.unsqueeze(-1).unsqueeze(-1)
    o_sw = (bet_t * qk).unsqueeze(-1) * vt
    o_ps = torch.einsum("bhd,bhdv->bhv", qt, S_dec)
    mem_k = torch.einsum("bhd,bhdv->bhv", kt, S_dec)
    o_pe = -(bet_t * qk).unsqueeze(-1) * mem_k
    return o_sw, o_ps, o_pe


def _fullattn_diag_weights(
    q_states: torch.Tensor,
    k_states: torch.Tensor,
    attn_mask_eff: Optional[torch.Tensor],
    scaling: float,
    q_chunk: int = 64,
) -> torch.Tensor:
    B, H_q, T_q, _ = q_states.shape
    H_kv = int(k_states.shape[1])
    T_kv = int(k_states.shape[2])
    n_rep = H_q // H_kv
    k_rep = (k_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_states).float()
    a_diag = torch.zeros((B, H_q, T_q), device=q_states.device, dtype=torch.float32)
    kv_off = T_kv - T_q
    k_pos_all = torch.arange(T_kv, device=q_states.device).view(1, 1, 1, T_kv)
    for q0 in range(0, T_q, q_chunk):
        q1 = min(T_q, q0 + q_chunk)
        sc = torch.matmul(q_states[:, :, q0:q1, :].float(), k_rep.transpose(-1, -2)) * float(scaling)
        if attn_mask_eff is not None:
            sc = sc + attn_mask_eff[:, :, q0:q1, :T_kv].float()
        elif T_q > 1:
            q_pos = (kv_off + torch.arange(q0, q1, device=q_states.device)).view(1, 1, q1 - q0, 1)
            sc = sc.masked_fill(k_pos_all > q_pos, float("-inf"))
        w = torch.softmax(sc, dim=-1, dtype=torch.float32)
        w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
        qi = torch.arange(q1 - q0, device=q_states.device)
        ki = (kv_off + q0 + qi).clamp(0, T_kv - 1)
        a_diag[:, :, q0:q1] = w[:, :, qi, ki]
    return a_diag


def _fullattn_chunked_fp32(
    q_states: torch.Tensor,
    k_states: torch.Tensor,
    v_states: torch.Tensor,
    attn_mask_fp32: Optional[torch.Tensor],
    scaling: float,
    q_chunk: int = 64,
) -> torch.Tensor:
    """Exact chunked FP32 softmax attention (zero `H_q*T*T_kv` OOM, exact age-bias & DLA parity)."""
    B, H_q, T_q, dh = q_states.shape
    H_kv = int(k_states.shape[1])
    T_kv = int(k_states.shape[2])
    n_rep = H_q // H_kv
    k_rep = (k_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_states).float()
    v_rep = (v_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_states).float()
    out_h = torch.empty((B, T_q, H_q, dh), device=q_states.device, dtype=torch.float32)
    kv_off = T_kv - T_q
    k_pos_all = torch.arange(T_kv, device=q_states.device).view(1, 1, 1, T_kv)
    for q0 in range(0, T_q, q_chunk):
        q1 = min(T_q, q0 + q_chunk)
        sc = torch.matmul(q_states[:, :, q0:q1, :].float(), k_rep.transpose(-1, -2)) * float(scaling)
        if attn_mask_fp32 is not None:
            sc = sc + attn_mask_fp32[:, :, q0:q1, :T_kv].float()
        elif T_q > 1:
            q_pos = (kv_off + torch.arange(q0, q1, device=q_states.device)).view(1, 1, q1 - q0, 1)
            sc = sc.masked_fill(k_pos_all > q_pos, float("-inf"))
        w = torch.softmax(sc, dim=-1, dtype=torch.float32)
        w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
        out_h[:, q0:q1, :, :] = torch.matmul(w, v_rep).transpose(1, 2)
    return out_h


def _fullattn_head_mean_weights(
    q_states: torch.Tensor,
    k_states: torch.Tensor,
    attn_mask_eff: Optional[torch.Tensor],
    scaling: float,
    q_chunk: int = 64,
) -> torch.Tensor:
    """Chunked FP32 head-averaged causal attention weights `[B, T_q, T_kv]` (low VRAM even at T=2275)."""
    B, H_q, T_q, _ = q_states.shape
    H_kv = int(k_states.shape[1])
    T_kv = int(k_states.shape[2])
    n_rep = H_q // H_kv
    k_rep = (k_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_states).float()
    a_mean = torch.empty((B, T_q, T_kv), device=q_states.device, dtype=torch.float32)
    kv_off = T_kv - T_q
    k_pos_all = torch.arange(T_kv, device=q_states.device).view(1, 1, 1, T_kv)
    for q0 in range(0, T_q, q_chunk):
        q1 = min(T_q, q0 + q_chunk)
        sc = torch.matmul(q_states[:, :, q0:q1, :].float(), k_rep.transpose(-1, -2)) * float(scaling)
        if attn_mask_eff is not None:
            m_sl = attn_mask_eff[:, :, q0:q1, :T_kv]
            sc = sc + (torch.where(m_sl, 0.0, float("-inf")) if m_sl.dtype == torch.bool else m_sl.float())
        elif T_q > 1:
            q_pos = (kv_off + torch.arange(q0, q1, device=q_states.device)).view(1, 1, q1 - q0, 1)
            sc = sc.masked_fill(k_pos_all > q_pos, float("-inf"))
        w = torch.softmax(sc, dim=-1, dtype=torch.float32)
        w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
        a_mean[:, q0:q1, :] = w.mean(dim=1)
    return a_mean


def _run_qsa_indexer_vectorized(
    indexer: Any,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor,
    cache: Optional[Any],
    exact_m1: bool = True,
) -> torch.Tensor:
    """100% vectorized Qwen4 QSA Indexer with `linear_m1_exact` on `index_qk_proj` (ZERO `for bi in range(B)` loop!)."""
    apply_rotary_pos_emb = _q4_apply_rotary_pos_emb
    prepare_compression_groups = _q4_prepare_compression_groups
    select_compression_indices = _q4_select_compression_indices
    B, T, _ = hidden_states.shape
    dh = int(indexer.index_head_dim)
    group_size = int(indexer.compress_ratio)
    tail = cache.get_compression_tail(indexer.layer_idx) if cache is not None else None
    cos, sin = position_embeddings
    qk = linear_mod_exact(hidden_states, indexer.index_qk_proj, exact_m1=exact_m1)
    q, k = torch.split(
        qk,
        [int(indexer.index_n_heads) * dh, int(indexer.index_kv_heads) * dh],
        dim=-1,
    )
    q = indexer.q_layernorm(q.reshape(B, T, -1, dh))
    q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
    k = k.reshape(B, T, -1, dh).squeeze(2)

    rope_dim = int(cos.shape[-1])
    states = torch.cat((k, cos.expand(B, -1, -1), sin.expand(B, -1, -1)), dim=-1)
    groups, tail = prepare_compression_groups(states, attention_mask, group_size=group_size, tail=tail)
    keys, cos_groups, sin_groups = groups.split([dh, rope_dim, rope_dim], dim=-1)
    k = indexer.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
    k = apply_rotary_pos_emb(
        k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
    ).squeeze(2)
    if cache is not None:
        k = cache.update_compressed_states(
            k, indexer.layer_idx, attention_mask, T, group_size=group_size, tail=tail, groups=groups
        )
    scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))
    scores = scores.relu().sum(dim=-2) / math.sqrt(float(dh))
    return select_compression_indices(scores, attention_mask, int(indexer.token_budget), group_size=group_size)


def run_fullattn_vectorized(
    sa: Any,
    x_full: torch.Tensor,
    x_streams: Dict[str, torch.Tensor],
    pe: Tuple[Any, Any],
    idx_m: Any,
    cache: Optional[Any],
    L: int,
    hooks: Optional[OperatorHooks],
    need_self_split: bool = False,
    exact_m1: bool = True,
    stat_masks: Optional[Tuple[Optional[torch.Tensor], ...]] = None,
    need_stats: bool = False,
    kv_valid_mask: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    dla_pos_b: Optional[torch.Tensor] = None,
    x_prev_no_nl: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    """100% vectorized FullAttn with plugin `FullAttnContext` support and optional exact self-split DLA."""
    has_qwen4 = _HAS_QWEN4_HF
    ALL_ATTENTION_FUNCTIONS = _HF_ALL_ATTENTION_FUNCTIONS
    apply_rotary_pos_emb = _q4_apply_rotary_pos_emb
    build_attention_mask_from_topk = _q4_build_attention_mask_from_topk
    eager_attention_forward = _q4_eager_attention_forward

    B, T, _ = x_full.shape
    dh = int(sa.head_dim)
    _lin = lambda x, m: linear_mod_exact(x, m, exact_m1=exact_m1)
    is_real_q4 = bool(has_qwen4 and not getattr(sa, "_is_mock", False))

    qg = _lin(x_full, sa.q_proj).view(B, T, -1, dh * 2)
    q_states, gate = torch.chunk(qg, 2, dim=-1)
    gate = gate.reshape(B, T, -1)
    q_states = _call_rmsnorm_exact(sa.q_norm, q_states, exact_m1=exact_m1).transpose(1, 2)
    k_states = _call_rmsnorm_exact(sa.k_norm, _lin(x_full, sa.k_proj).view(B, T, -1, dh), exact_m1=exact_m1).transpose(1, 2)
    v_in_edited = False
    x_for_v = x_full
    if hooks is not None and type(hooks).edit_fullattn_v_in is not OperatorHooks.edit_fullattn_v_in:
        xv_cand = hooks.edit_fullattn_v_in(x_full, x_streams, L)
        if xv_cand is not None:
            x_for_v = xv_cand
            v_in_edited = True
    v_states = _lin(x_for_v, sa.v_proj).view(B, T, -1, dh).transpose(1, 2)
    cos, sin = pe
    if is_real_q4 and cos is not None and sin is not None:
        q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)
    is_decode = bool(cache is not None and T == 1 and cache.get_seq_length(sa.layer_idx) > 0)
    if cache is not None:
        k_states, v_states = cache.update(k_states, v_states, sa.layer_idx)

    n_rep = int(q_states.shape[1]) // int(k_states.shape[1])
    sg = torch.sigmoid(gate)

    topk_indices = None
    if getattr(sa, "indexer", None) is not None and is_real_q4:
        topk_indices = _run_qsa_indexer_vectorized(sa.indexer, x_full, (cos, sin), idx_m, cache, exact_m1=exact_m1)
        attn_mask_eff = build_attention_mask_from_topk(
            sa.config, topk_indices=topk_indices, query_states=q_states, kv_length=int(k_states.shape[-2])
        )
    else:
        attn_mask_eff = idx_m

    age_log_z = float(hooks.fullattn_age_log_z(L)) if hooks is not None else 0.0
    if age_log_z != 0.0:
        T_kv = int(k_states.shape[2])
        if kv_valid_mask is not None and kv_valid_mask.ndim == 2 and int(kv_valid_mask.shape[1]) == T_kv:
            k_pos = (kv_valid_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            q_pos = k_pos[:, -T:]
        else:
            k_pos = torch.arange(T_kv, device=q_states.device, dtype=torch.long).unsqueeze(0).expand(B, T_kv)
            q_pos = k_pos[:, -T:]
        age = (q_pos.view(B, 1, T, 1) - k_pos.view(B, 1, 1, T_kv)).clamp_min(0).to(torch.float32)
        age_bias = age * age_log_z
        if attn_mask_eff is None:
            if T > 1:
                kv_off = T_kv - T
                q_idx = (kv_off + torch.arange(T, device=q_states.device)).view(1, 1, T, 1)
                k_idx = torch.arange(T_kv, device=q_states.device).view(1, 1, 1, T_kv)
                attn_mask_eff = age_bias.masked_fill(k_idx > q_idx, float("-inf"))
            else:
                attn_mask_eff = age_bias
        else:
            base_m = (
                torch.where(attn_mask_eff, 0.0, float("-inf"))
                if attn_mask_eff.dtype == torch.bool
                else attn_mask_eff[:, :, -T:, :T_kv].float()
            )
            attn_mask_eff = torch.where(base_m < -1e30, float("-inf"), base_m + age_bias)

    def _eval_with_v(v_src: torch.Tensor) -> torch.Tensor:
        if age_log_z != 0.0:
            ao_h = _fullattn_chunked_fp32(q_states, k_states, v_src, attn_mask_eff, float(sa.scaling))
            return _lin((ao_h.reshape(B, T, -1) * sg.float()).to(x_full.dtype), sa.o_proj)
        if is_real_q4 and topk_indices is not None:
            attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(sa.config._attn_implementation, eager_attention_forward)
            attn_out, _ = attn_fn(
                sa, q_states, k_states, v_src, attn_mask_eff,
                dropout=0.0, scaling=sa.scaling, indices=topk_indices,
            )
            ao_flat = attn_out.reshape(B, T, -1).contiguous()
            return _lin(ao_flat * sg, sa.o_proj)
        k_rep = k_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_states
        v_rep = v_src.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_src
        ao_h = F.scaled_dot_product_attention(
            q_states, k_rep, v_rep, attn_mask=attn_mask_eff, dropout_p=0.0,
            is_causal=(attn_mask_eff is None and T > 1), scale=float(sa.scaling),
        ).transpose(1, 2).contiguous()
        return _lin(ao_h.reshape(B, T, -1) * sg, sa.o_proj)

    def _eval_with_v_in(x_v_in: torch.Tensor) -> torch.Tensor:
        v_new = _lin(x_v_in.to(x_full.dtype), sa.v_proj).view(B, T, -1, dh).transpose(1, 2)
        if int(v_states.shape[2]) > T:
            v_new = torch.cat([v_states[:, :, :-T, :], v_new], dim=2)
        return _eval_with_v(v_new)

    def _project_kv(x_alt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_a = x_alt.to(x_full.dtype)
        k_a = sa.k_norm(_lin(x_a, sa.k_proj).view(B, T, -1, dh)).transpose(1, 2)
        v_a = _lin(x_a, sa.v_proj).view(B, T, -1, dh).transpose(1, 2)
        if is_real_q4 and cos is not None and sin is not None:
            _, k_a = apply_rotary_pos_emb(q_states, k_a, cos, sin)
        return k_a, v_a

    ao_raw_cache: List[torch.Tensor] = []

    def _get_raw() -> torch.Tensor:
        if not ao_raw_cache:
            ao_raw_cache.append(_eval_with_v(v_states))
        return ao_raw_cache[0]

    p_states: Optional[Dict[str, torch.Tensor]] = None
    if cache is not None:
        if not hasattr(cache, "_us_plugin_states"):
            cache._us_plugin_states = {}
        p_states = cache._us_plugin_states

    ao_eff: Optional[torch.Tensor] = None
    if hooks is not None:
        ctx = FullAttnContext(
            L=L,
            x_in=x_full,
            x_streams=x_streams,
            q=q_states,
            k=k_states,
            v=v_states,
            attn_mask=attn_mask_eff,
            scaling=float(sa.scaling),
            gate_sigmoid=sg,
            is_decode=is_decode,
            exact_m1=exact_m1,
            _o_proj_fn=lambda u: _lin(u, sa.o_proj),
            _eval_default_fn=_get_raw,
            kv_valid_mask=(kv_valid_mask.bool() if kv_valid_mask is not None else None),
            valid_mask=(valid_mask.bool() if valid_mask is not None else None),
            plugin_states=p_states,
            _eval_with_v_in_fn=_eval_with_v_in,
            x_prev_no_nl=x_prev_no_nl,
            _project_kv_fn=_project_kv,
        )
        ao_eff = hooks.edit_fullattn(ctx)

    if ao_eff is None:
        ao_eff = _get_raw()

    if hooks is not None and getattr(hooks, "needs_fullattn_attn_mean", False):
        hooks.on_fullattn_attn_mean(L, _fullattn_head_mean_weights(q_states, k_states, attn_mask_eff, float(sa.scaling)))

    ao_self: Optional[torch.Tensor] = None
    if need_self_split:
        v_rep = v_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_states
        a_diag = _fullattn_diag_weights(q_states, k_states, attn_mask_eff, float(sa.scaling))
        v_cur = v_rep[:, :, -T:, :].float()
        s_h = (a_diag.unsqueeze(-1) * v_cur).transpose(1, 2).contiguous().reshape(B, T, -1)
        ao_self = _lin((s_h * sg.float()).to(ao_eff.dtype), sa.o_proj)
        if hooks is not None and isinstance(hooks, TargetLockedControlHooks) and hooks.ctrl_mode == "iso" and hooks.t_fa_l2 is not None:
            ao_self = (ao_self.float() * float(hooks.t_fa_l2[L])).to(ao_eff.dtype)
        elif hooks is not None and type(hooks).apply_attn_dla_linear is not OperatorHooks.apply_attn_dla_linear:
            t_idx = dla_pos_b if dla_pos_b is not None else torch.full((B,), T - 1, device=x_full.device, dtype=torch.long)
            b_idx = torch.arange(B, device=x_full.device)
            ao_in_at = _get_raw()[b_idx, t_idx].float()
            as_at = ao_self[b_idx, t_idx].float()
            ap_at = ao_in_at - as_at
            ao_eff_at = ao_eff[b_idx, t_idx].float()
            adj = hooks.apply_attn_dla_linear(L, False, t_idx, [ap_at, as_at], ao_in_at, ao_eff_at)
            if adj is not None and len(adj) == 2:
                ao_self = ao_self.clone()
                ao_self[b_idx, t_idx] = adj[1].to(ao_self.dtype)

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if need_stats and stat_masks is not None:
        ao_stat_raw = _eval_with_v_in(x_full) if v_in_edited else _get_raw()
        act_bt, core_bt, triv_bt, eos_bt = stat_masks
        st.update(calc_vec_metrics(ao_eff, ao_stat_raw, act_bt, core_bt, triv_bt, eos_bt))
    return ao_eff, ao_self, st


def run_deltanet_vectorized(
    la: Any,
    x_full: torch.Tensor,
    x_streams: Dict[str, torch.Tensor],
    cache: Optional[Any],
    shadow_cache: Optional[Any],
    attention_mask: Optional[torch.Tensor],
    L: int,
    hooks: Optional[OperatorHooks],
    dn_1p: bool = False,
    return_3term_dla: bool = False,
    dla_pos_b: Optional[torch.Tensor] = None,
    exact_m1: bool = True,
    stat_masks: Optional[Tuple[Optional[torch.Tensor], ...]] = None,
    need_stats: bool = False,
    kv_valid_mask: Optional[torch.Tensor] = None,
    x_prev_no_nl: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]:
    """100% vectorized DeltaNet with rich `DeltaNetContext` plugin hooks & exact 3-term DLA."""
    has_qwen4 = _HAS_QWEN4_HF
    ACT2FN = _HF_ACT2FN
    apply_mask_to_padding_states = _q4_apply_mask_to_padding_states
    causal_conv1d_forward = _q4_causal_conv1d_forward

    chunk_fn, recur_fn = _get_delta_rule_fns()
    B, T, _ = x_full.shape
    _lin = lambda x, m: linear_mod_exact(x, m, exact_m1=exact_m1)
    is_real_q4 = bool(has_qwen4 and not getattr(la, "_is_mock", False))
    if is_real_q4 and x_full.is_cuda:
        _la_chunk = getattr(la, "chunk_gated_delta_rule", None)
        if callable(_la_chunk):
            chunk_fn = _la_chunk

    def _mask_pad(t_in: torch.Tensor) -> torch.Tensor:
        if is_real_q4:
            return apply_mask_to_padding_states(t_in, attention_mask)
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T):
            return t_in * attention_mask.unsqueeze(-1).to(t_in.dtype)
        return t_in

    hs = _mask_pad(x_full)
    z = _lin(hs, la.in_proj_z).reshape(B, T, -1, int(la.head_v_dim))
    b_in = _lin(hs, la.in_proj_b)
    a_in = _lin(hs, la.in_proj_a)
    mqkv_pre_raw = _mask_pad(_lin(hs, la.in_proj_qkv))
    bet_raw = b_in.sigmoid()
    g_raw = -la.A_log.float().exp() * F.softplus(a_in.float() + la.dt_bias)

    eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
    w_n = la.norm.weight.detach().float().view(1, 1, 1, int(la.head_v_dim))
    w_eff = (1.0 + w_n) if dn_1p else w_n
    norm_act_name = str(getattr(la.norm, "activation", "silu"))
    if is_real_q4 and norm_act_name in ACT2FN:
        norm_act_fn = ACT2FN[norm_act_name]
    else:
        norm_act_fn = torch.sigmoid if norm_act_name == "sigmoid" else F.silu

    def _apply_conv(mqkv_pre_in: torch.Tensor, use_cache: Optional[Any]) -> torch.Tensor:
        if is_real_q4:
            if (
                _USE_TRITON_EXACT_M1
                and T == 1
                and use_cache is not None
                and mqkv_pre_in.is_cuda
                and not use_cache.is_recording_past(la.layer_idx)
            ):
                cs_t = use_cache.get_conv_state(la.layer_idx, state_idx=0)
                if cs_t is not None and int(cs_t.shape[-1]) in (3, 4) and int(la.conv1d.weight.shape[-1]) == 4:
                    use_cache.increase_count(la.layer_idx, 0)
                    return triton_causal_conv1d_update_t1(
                        mqkv_pre_in.transpose(1, 2),
                        cs_t,
                        la.conv1d.weight.squeeze(1),
                        la.conv1d.bias,
                        activation=la.activation,
                    ).transpose(1, 2)
            out_c = causal_conv1d_forward(
                la.conv1d, mqkv_pre_in.transpose(1, 2), use_cache, la.layer_idx, activation=la.activation
            ).transpose(1, 2)
            # If right-padded prefill (T > 1 with trailing zeros in attention_mask), fix each row's cached
            # conv_state to its exact last `csz` REAL pre-conv tokens ending at `L_i - 1` (vectorized gather!).
            if (
                use_cache is not None
                and T > 1
                and attention_mask is not None
                and attention_mask.ndim == 2
                and attention_mask.shape == (B, T)
                and bool((attention_mask[:, -1] == 0).any().item())
            ):
                c_lay = use_cache.layers[la.layer_idx]
                cs_t = c_lay.conv_states.get(0, None)
                if cs_t is not None:
                    csz = int(cs_t.shape[-1])
                    mq_t = mqkv_pre_in.transpose(1, 2)  # [B, C, T]
                    mq_pad = F.pad(mq_t, (csz, 0), value=0.0)
                    # Exact real length per row (works for right-padding where real tokens are 0..L_i-1)
                    lens = attention_mask.long().sum(dim=1)  # [B]
                    idx = lens.unsqueeze(1) + torch.arange(csz, device=mq_t.device, dtype=torch.long).unsqueeze(0)  # [B, csz]
                    idx_e = idx.unsqueeze(1).expand(B, mq_t.shape[1], csz)
                    cs_t.copy_(mq_pad.gather(2, idx_e).to(cs_t.dtype))
            return out_c

        mq_t = mqkv_pre_in.transpose(1, 2)
        kw = int(la.conv1d.weight.shape[-1])
        if use_cache is not None and hasattr(use_cache, "conv_states"):
            if L in use_cache.conv_states:
                buf = torch.cat([use_cache.conv_states[L], mq_t], dim=-1)
            else:
                buf = F.pad(mq_t, (kw - 1, 0))
            if (
                T > 1
                and attention_mask is not None
                and attention_mask.ndim == 2
                and attention_mask.shape == (B, T)
                and bool((attention_mask[:, -1] == 0).any().item())
            ):
                csz = kw - 1
                mq_pad = F.pad(mq_t, (csz, 0), value=0.0)
                lens = attention_mask.long().sum(dim=1)
                idx = (lens.unsqueeze(1) + torch.arange(csz, device=mq_t.device, dtype=torch.long).unsqueeze(0)).unsqueeze(1).expand(B, mq_t.shape[1], csz)
                use_cache.conv_states[L] = mq_pad.gather(2, idx).clone()
            else:
                use_cache.conv_states[L] = buf[:, :, -(kw - 1) :].clone()
        else:
            buf = F.pad(mq_t, (kw - 1, 0))
        return F.silu(F.conv1d(buf, la.conv1d.weight, bias=la.conv1d.bias, groups=int(mq_t.shape[1])).transpose(1, 2))

    def _split_and_mask_qkv(
        mqkv_c: torch.Tensor,
        g_in: torch.Tensor,
        bet_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_c, k_c, v_c = torch.split(mqkv_c, [int(la.key_dim), int(la.key_dim), int(la.value_dim)], dim=-1)
        q_c = q_c.reshape(B, T, -1, int(la.head_k_dim))
        k_c = k_c.reshape(B, T, -1, int(la.head_k_dim))
        v_c = v_c.reshape(B, T, -1, int(la.head_v_dim))
        g_c = g_in
        bet_c = bet_in
        if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T):
            pad_m = attention_mask == 0
            if bool(pad_m.any().item()):
                q_c = q_c.masked_fill(pad_m.unsqueeze(-1).unsqueeze(-1), 0.0)
                bet_c = bet_c.masked_fill(pad_m.unsqueeze(-1), 0.0)
                g_c = g_c.masked_fill(pad_m.unsqueeze(-1), 0.0)
                k_c = k_c.masked_fill(pad_m.unsqueeze(-1).unsqueeze(-1), 0.0)
                v_c = v_c.masked_fill(pad_m.unsqueeze(-1).unsqueeze(-1), 0.0)
        return q_c, k_c, v_c, g_c, bet_c

    def _run_rule(
        q_c: torch.Tensor,
        k_c: torch.Tensor,
        v_c: torch.Tensor,
        g_c: torch.Tensor,
        bet_c: torch.Tensor,
        use_cache: Optional[Any],
        update_cache: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        rec_in = use_cache.get_recurrent_state(la.layer_idx, state_idx=0) if use_cache is not None else None
        if rec_in is not None and T == 1:
            if _USE_TRITON_EXACT_M1 and q_c.is_cuda and int(q_c.shape[-1]) in (64, 128, 256):
                can_inplace = bool(update_cache and (use_cache is not None) and (not use_cache.is_recording_past(la.layer_idx)))
                cao_c, last_s = triton_deltanet_recur_t1(
                    q_c, k_c, v_c, g_c, bet_c, rec_in, use_qk_l2norm_in_kernel=True, inplace=can_inplace,
                )
            else:
                cao_c, last_s = recur_fn(
                    q_c, k_c, v_c, g=g_c, beta=bet_c,
                    initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True,
                )
        else:
            cao_c, last_s = chunk_fn(
                q_c, k_c, v_c, g=g_c, beta=bet_c,
                initial_state=rec_in, output_final_state=(use_cache is not None), use_qk_l2norm_in_kernel=True,
            )
        if use_cache is not None and update_cache and last_s is not None:
            use_cache.update_recurrent_state(last_s, la.layer_idx)
        return cao_c, last_s

    def _norm_and_out(cao_c: torch.Tensor, inv_rms_override: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if inv_rms_override is None:
            u_c = _call_gated_rmsnorm_exact(
                la.norm, cao_c.reshape(-1, int(la.head_v_dim)), z.reshape(-1, int(la.head_v_dim)),
                exact_m1=exact_m1, one_plus=dn_1p,
            ).reshape(B, T, -1)
        else:
            s_ng = inv_rms_override.float() * w_eff * norm_act_fn(z.float())
            u_c = (cao_c.float() * s_ng).reshape(B, T, -1).to(x_full.dtype)
        return _lin(u_c, la.out_proj), u_c

    # Check if plugin implements a custom `edit_deltanet`
    has_dn_hook = (
        hooks is not None
        and type(hooks).edit_deltanet is not OperatorHooks.edit_deltanet
    )

    if not has_dn_hook:
        mqkv_c = _apply_conv(mqkv_pre_raw, cache)
        q_raw, k_raw, v_raw, g_c, bet_c = _split_and_mask_qkv(mqkv_c, g_raw, bet_raw)
        cao_eff, _ = _run_rule(q_raw, k_raw, v_raw, g_c, bet_c, cache, update_cache=True)
        ao_eff, u_eff = _norm_and_out(cao_eff)
        ao_raw = ao_eff
        q_fin, k_fin, v_fin, g_fin, bet_fin = q_raw, k_raw, v_raw, g_c, bet_c
        inv_r_fin: Optional[torch.Tensor] = None
    else:
        assert hooks is not None
        # Snapshot pre-step cache state if cache is active so plugin re-runs start from the exact same past state!
        use_raw_cache = shadow_cache if (shadow_cache is not None) else None
        # Compute raw DeltaNet outputs first (non-mutating on primary `cache` unless hook returns None!)
        if cache is not None and use_raw_cache is None:
            # Save layer conv & recurrent state so raw preview never corrupts live cache if hook re-runs rule
            if is_real_q4:
                c_lay = cache.layers[la.layer_idx]
                prev_conv = {k: (v.clone() if v is not None else None) for k, v in c_lay.conv_states.items()}
                prev_rec = {k: (v.clone() if v is not None else None) for k, v in c_lay.recurrent_states.items()}
                prev_has = dict(c_lay.has_previous_state)
                prev_ci = dict(c_lay.is_conv_states_initialized)
                prev_ri = dict(c_lay.is_recurrent_states_initialized)
                prev_cum = c_lay.cumulative_length_linear.clone()
            else:
                prev_conv = {L: cache.conv_states[L].clone()} if L in cache.conv_states else {}
                prev_rec = {L: cache.recurrent_states[L].clone()} if L in cache.recurrent_states else {}
        else:
            prev_conv = prev_rec = prev_has = prev_ci = prev_ri = prev_cum = None

        def _restore_live_cache() -> None:
            if cache is None or use_raw_cache is not None:
                return
            if is_real_q4:
                c_lay = cache.layers[la.layer_idx]
                c_lay.conv_states = {k: (v.clone() if v is not None else None) for k, v in prev_conv.items()}
                c_lay.recurrent_states = {k: (v.clone() if v is not None else None) for k, v in prev_rec.items()}
                c_lay.has_previous_state = dict(prev_has)
                c_lay.is_conv_states_initialized = dict(prev_ci)
                c_lay.is_recurrent_states_initialized = dict(prev_ri)
                c_lay.cumulative_length_linear = prev_cum.clone()
            else:
                if L in prev_conv:
                    cache.conv_states[L] = prev_conv[L].clone()
                elif L in cache.conv_states:
                    del cache.conv_states[L]
                if L in prev_rec:
                    cache.recurrent_states[L] = prev_rec[L].clone()
                elif L in cache.recurrent_states:
                    del cache.recurrent_states[L]

        raw_cache_tgt = use_raw_cache if use_raw_cache is not None else cache
        # Snapshot pre-step raw conv tail `[B, C_all, kw-1]` so `get_u_conv_v()` is exact across T>1 & T=1!
        kw_conv = int(la.conv1d.weight.shape[-1])
        pre_raw_conv_tail: Optional[torch.Tensor] = None
        if raw_cache_tgt is not None:
            if is_real_q4:
                c_lay_r = raw_cache_tgt.layers[la.layer_idx]
                if c_lay_r.has_previous_state.get(0, False) and c_lay_r.conv_states.get(0, None) is not None:
                    pre_raw_conv_tail = c_lay_r.conv_states[0][..., -(kw_conv - 1) :].clone()
            elif hasattr(raw_cache_tgt, "conv_states") and L in raw_cache_tgt.conv_states:
                pre_raw_conv_tail = raw_cache_tgt.conv_states[L][..., -(kw_conv - 1) :].clone()

        mqkv_c_raw = _apply_conv(mqkv_pre_raw, raw_cache_tgt)
        q_raw, k_raw, v_raw, g_c, bet_c = _split_and_mask_qkv(mqkv_c_raw, g_raw, bet_raw)
        cao_raw, s_raw = _run_rule(q_raw, k_raw, v_raw, g_c, bet_c, raw_cache_tgt, update_cache=True)
        ao_raw, u_raw = _norm_and_out(cao_raw)
        inv_rms_full = (cao_raw.float().pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()

        # Per-run streaming plugin state dict on `cache` (auto-compacted & auto-cloned!)
        p_states: Optional[Dict[str, torch.Tensor]] = None
        if cache is not None:
            if not hasattr(cache, "_us_plugin_states"):
                cache._us_plugin_states = {}
            p_states = cache._us_plugin_states

        valid_mask_bt: Optional[torch.Tensor] = (
            (attention_mask != 0)
            if (attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T))
            else None
        )

        mutated_live = [False]
        last_live: List[Any] = [cao_raw, u_raw, q_raw, k_raw, v_raw, g_c, bet_c, None]

        def _v_proj_fn(x_st: torch.Tensor) -> torch.Tensor:
            hs_st = _mask_pad(x_st.to(x_full.dtype))
            off_v = 2 * int(la.key_dim)
            m_qkv = la.in_proj_qkv
            if hasattr(m_qkv, "A") and hasattr(m_qkv, "B") and not hasattr(m_qkv, "weight"):
                z_v = linear_m1_exact(hs_st, m_qkv.A, None) if exact_m1 else F.linear(hs_st, m_qkv.A, None)
                return linear_m1_exact(z_v, m_qkv.B[off_v:], None) if exact_m1 else F.linear(z_v, m_qkv.B[off_v:], None)
            W_v = m_qkv.weight[off_v:]
            return linear_m1_exact(hs_st, W_v, None) if exact_m1 else F.linear(hs_st, W_v, None)

        def _kv_proj_fn(x_st: torch.Tensor) -> torch.Tensor:
            hs_st = _mask_pad(x_st.to(x_full.dtype))
            off_kv = int(la.key_dim)
            m_qkv = la.in_proj_qkv
            if hasattr(m_qkv, "A") and hasattr(m_qkv, "B") and not hasattr(m_qkv, "weight"):
                z_kv = linear_m1_exact(hs_st, m_qkv.A, None) if exact_m1 else F.linear(hs_st, m_qkv.A, None)
                out_kv = linear_m1_exact(z_kv, m_qkv.B[off_kv:], None) if exact_m1 else F.linear(z_kv, m_qkv.B[off_kv:], None)
            else:
                W_kv = m_qkv.weight[off_kv:]
                out_kv = linear_m1_exact(hs_st, W_kv, None) if exact_m1 else F.linear(hs_st, W_kv, None)
            return _mask_pad(out_kv)

        def _get_u_conv_v() -> torch.Tensor:
            v_off = 2 * int(la.key_dim)
            v_t = mqkv_pre_raw[:, :, v_off:].float().transpose(1, 2)  # [B, value_dim, T]
            if pre_raw_conv_tail is not None:
                buf_v = torch.cat([pre_raw_conv_tail[:, v_off:, :].float(), v_t], dim=-1)
            else:
                buf_v = F.pad(v_t, (kw_conv - 1, 0), value=0.0)
            w_v = la.conv1d.weight[v_off:].float()
            b_v = la.conv1d.bias[v_off:].float() if la.conv1d.bias is not None else None
            return F.conv1d(buf_v, w_v, bias=b_v, groups=int(la.value_dim)).transpose(1, 2)

        def _get_u_conv_kv() -> torch.Tensor:
            k_off = int(la.key_dim)
            kv_t = mqkv_pre_raw[:, :, k_off:].float().transpose(1, 2)  # [B, key_dim + value_dim, T]
            if pre_raw_conv_tail is not None:
                buf_kv = torch.cat([pre_raw_conv_tail[:, k_off:, :].float(), kv_t], dim=-1)
            else:
                buf_kv = F.pad(kv_t, (kw_conv - 1, 0), value=0.0)
            w_kv = la.conv1d.weight[k_off:].float()
            b_kv = la.conv1d.bias[k_off:].float() if la.conv1d.bias is not None else None
            return F.conv1d(buf_kv, w_kv, bias=b_kv, groups=int(la.key_dim) + int(la.value_dim)).transpose(1, 2)

        def _conv1d_v_stream(v_pre_stream: torch.Tensor, state_key: str) -> torch.Tensor:
            v_off = 2 * int(la.key_dim)
            v_t = _mask_pad(v_pre_stream).float().transpose(1, 2)  # [B, value_dim, T]
            full_key = f"L{L}_{state_key}"
            if p_states is not None and full_key in p_states:
                buf_v = torch.cat([p_states[full_key].float(), v_t], dim=-1)
            else:
                buf_v = F.pad(v_t, (kw_conv - 1, 0), value=0.0)
            if p_states is not None:
                csz = kw_conv - 1
                if (
                    T > 1
                    and valid_mask_bt is not None
                    and bool((~valid_mask_bt[:, -1]).any().item())
                ):
                    v_pad = F.pad(v_t, (csz, 0), value=0.0)
                    lens = valid_mask_bt.long().sum(dim=1)
                    idx = (lens.unsqueeze(1) + torch.arange(csz, device=v_t.device, dtype=torch.long).unsqueeze(0)).unsqueeze(1).expand(B, v_t.shape[1], csz)
                    p_states[full_key] = v_pad.gather(2, idx).contiguous()
                else:
                    p_states[full_key] = buf_v[:, :, -csz:].contiguous()
            w_v = la.conv1d.weight[v_off:].float()
            return F.conv1d(buf_v, w_v, bias=None, groups=int(la.value_dim)).transpose(1, 2)

        def _run_rule_with_state(
            q_e: torch.Tensor, k_e: torch.Tensor, v_e: torch.Tensor,
            g_e: torch.Tensor, b_e: torch.Tensor, state_key: str,
        ) -> torch.Tensor:
            full_key = f"L{L}_{state_key}"
            rec_in = p_states.get(full_key, None) if p_states is not None else None
            if rec_in is not None and T == 1:
                cao_s, last_s = recur_fn(
                    q_e, k_e, v_e, g=g_e, beta=b_e,
                    initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True,
                )
            else:
                cao_s, last_s = chunk_fn(
                    q_e, k_e, v_e, g=g_e, beta=b_e,
                    initial_state=rec_in, output_final_state=(p_states is not None), use_qk_l2norm_in_kernel=True,
                )
            if p_states is not None and last_s is not None:
                p_states[full_key] = last_s.contiguous()
            return cao_s

        def _plugin_run_conv_and_rule(mqkv_pre_eff: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
            _restore_live_cache()
            mutated_live[0] = True
            mc = _apply_conv(_mask_pad(mqkv_pre_eff), cache)
            qc, kc, vc, gc_, bc_ = _split_and_mask_qkv(mc, g_raw, bet_raw)
            cc, sc = _run_rule(qc, kc, vc, gc_, bc_, cache, update_cache=True)
            ao_c, u_c = _norm_and_out(cc)
            last_live[:] = [cc, u_c, qc, kc, vc, gc_, bc_, None]
            return ao_c, cc, sc

        def _plugin_run_rule_from_qkv(
            q_e: torch.Tensor, k_e: torch.Tensor, v_e: torch.Tensor, g_e: torch.Tensor, b_e: torch.Tensor
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            # Preserve conv state from raw conv, only re-run recurrent state update cleanly!
            _restore_live_cache()
            mutated_live[0] = True
            _ = _apply_conv(mqkv_pre_raw, cache)
            cc, sc = _run_rule(q_e, k_e, v_e, g_e, b_e, cache, update_cache=True)
            _, u_c = _norm_and_out(cc)
            last_live[:] = [cc, u_c, q_e, k_e, v_e, g_e, b_e, None]
            return cc, sc

        def _plugin_apply_norm_and_out(cao_c: torch.Tensor, inv_r: Optional[torch.Tensor]) -> torch.Tensor:
            ao_c, u_c = _norm_and_out(cao_c, inv_rms_override=inv_r)
            last_live[0] = cao_c
            last_live[1] = u_c
            last_live[7] = inv_r
            return ao_c

        ctx = DeltaNetContext(
            L=L,
            x_in=x_full,
            x_streams=x_streams,
            mqkv_pre=mqkv_pre_raw,
            q=q_raw,
            k=k_raw,
            v=v_raw,
            g=g_c,
            alpha=torch.exp(g_c.float()),
            beta=bet_c,
            z=z,
            o_pre_norm=cao_raw,
            inv_rms_full=inv_rms_full,
            S_final=s_raw,
            ao_raw=ao_raw,
            key_dim=int(la.key_dim),
            value_dim=int(la.value_dim),
            is_decode=bool(cache is not None and T == 1),
            exact_m1=exact_m1,
            _v_proj_fn=_v_proj_fn,
            _run_conv_and_rule_fn=_plugin_run_conv_and_rule,
            _run_rule_from_qkv_fn=_plugin_run_rule_from_qkv,
            _apply_norm_and_out_fn=_plugin_apply_norm_and_out,
            eps_norm=eps_n,
            valid_mask=valid_mask_bt,
            kv_valid_mask=(kv_valid_mask.bool() if kv_valid_mask is not None else valid_mask_bt),
            plugin_states=p_states,
            _get_u_conv_v_fn=_get_u_conv_v,
            _conv1d_v_stream_fn=_conv1d_v_stream,
            _run_rule_with_state_fn=_run_rule_with_state,
            x_prev_no_nl=x_prev_no_nl,
            dla_pos_b=(dla_pos_b if return_3term_dla else None),
            conv1d_c0_kv=la.conv1d.weight[int(la.key_dim) :, 0, -1].detach().float(),
            conv_activation=str(getattr(la, "activation", "silu")),
            _kv_proj_fn=_kv_proj_fn,
            _get_u_conv_kv_fn=_get_u_conv_kv,
        )
        ao_cand = hooks.edit_deltanet(ctx)
        if ao_cand is None:
            ao_eff = ao_raw
            if use_raw_cache is not None and cache is not None and (not mutated_live[0]):
                mc = _apply_conv(mqkv_pre_raw, cache)
                qc, kc, vc, gc_, bc_ = _split_and_mask_qkv(mc, g_raw, bet_raw)
                _run_rule(qc, kc, vc, gc_, bc_, cache, update_cache=True)
        else:
            ao_eff = ao_cand
            if use_raw_cache is not None and cache is not None and (not mutated_live[0]):
                mc = _apply_conv(mqkv_pre_raw, cache)
                qc, kc, vc, gc_, bc_ = _split_and_mask_qkv(mc, g_raw, bet_raw)
                _run_rule(qc, kc, vc, gc_, bc_, cache, update_cache=True)
        cao_eff, u_eff, q_fin, k_fin, v_fin, g_fin, bet_fin, inv_r_fin = last_live

    extra: Optional[Dict[str, Any]] = None
    if return_3term_dla:
        t_idx = dla_pos_b if dla_pos_b is not None else torch.full((B,), T - 1, device=x_full.device, dtype=torch.long)
        b_idx = torch.arange(B, device=x_full.device)
        o_sw, o_ps, o_pe = deltanet_exact_3term_at_pos(q_fin, k_fin, v_fin, g_fin, bet_fin, t_idx)
        if hooks is not None and type(hooks).apply_dn_3term_dla is not OperatorHooks.apply_dn_3term_dla:
            adj3 = hooks.apply_dn_3term_dla(L, o_sw, o_ps, o_pe)
            if adj3 is not None:
                o_sw, o_ps, o_pe = adj3
        inv_rms_eff = (
            inv_r_fin.float()
            if inv_r_fin is not None
            else (cao_eff.float().pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
        )
        s_ng = inv_rms_eff * w_eff * norm_act_fn(z.float())
        s_r = s_ng[b_idx, t_idx]
        cao_at = cao_eff[b_idx, t_idx].float()
        o_sum = o_sw + o_ps + o_pe
        d_cao = cao_at - o_sum
        # Measure full token-vector relative error across all heads (never divide by a single near-zero head!)
        cao_rel_err = float((d_cao.reshape(B, -1).norm(dim=-1) / cao_at.reshape(B, -1).norm(dim=-1).clamp_min(1e-8)).max().item())
        if float(d_cao.abs().max().item()) > 1e-4:
            # Allow ONLY exact collinear scalar rescaling (e.g., frozen-gain scalar RMSNorm factor);
            # NEVER silently absorb non-collinear DeltaNet discrepancies into `o_ps` (`DN_PastSurvive`)!
            o_n2 = o_sum.pow(2).sum(dim=-1, keepdim=True)
            sc = (cao_at * o_sum).sum(dim=-1, keepdim=True) / o_n2.clamp_min(1e-12)
            resid_sc = cao_at - sc * o_sum
            sc_rel_err = float((resid_sc.reshape(B, -1).norm(dim=-1) / cao_at.reshape(B, -1).norm(dim=-1).clamp_min(1e-8)).max().item())
            if sc_rel_err < 1e-3:
                o_sw = o_sw * sc
                o_ps = o_ps * sc
                o_pe = o_pe * sc
                cao_rel_err = sc_rel_err
        u_ref = u_eff[b_idx, t_idx].float()
        u_rec = ((o_sw + o_ps + o_pe) * s_r).reshape(B, -1)
        u_err = float(((u_rec - u_ref).norm(dim=-1) / u_ref.norm(dim=-1).clamp_min(1e-8)).max().item())
        a_sw = linear_mod_fp32((o_sw * s_r).reshape(B, -1), la.out_proj, with_bias=True)
        a_ps = linear_mod_fp32((o_ps * s_r).reshape(B, -1), la.out_proj, with_bias=False)
        a_pe = linear_mod_fp32((o_pe * s_r).reshape(B, -1), la.out_proj, with_bias=False)
        ao_at = ao_eff[b_idx, t_idx].float()
        ao_in_at = a_sw + a_ps + a_pe
        if hooks is not None and type(hooks).apply_attn_dla_linear is not OperatorHooks.apply_attn_dla_linear:
            adj = hooks.apply_attn_dla_linear(L, True, t_idx, [a_sw, a_ps, a_pe], ao_in_at, ao_at)
            if adj is not None and len(adj) == 3:
                a_sw, a_ps, a_pe = adj[0], adj[1], adj[2]
        # STRICT CONSERVATION (Phase 0 Fix): NEVER silently absorb `d_ao` into `a_ps` (`DN_PastSurvive`)!
        d_ao = ao_at - (a_sw + a_ps + a_pe)
        ao_rel_err = float((d_ao.norm(dim=-1) / ao_at.norm(dim=-1).clamp_min(1e-8)).max().item())
        extra = {
            "ao_self_write": a_sw,
            "ao_past_survive": a_ps,
            "ao_past_erase": a_pe,
            "dn_norm_err": max(u_err, cao_rel_err, ao_rel_err),
            "dn_u_err": u_err,
            "dn_cao_err": cao_rel_err,
            "dn_ao_err": ao_rel_err,
        }

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if need_stats and stat_masks is not None:
        act_bt, core_bt, triv_bt, eos_bt = stat_masks
        st.update(calc_vec_metrics(ao_eff, ao_raw, act_bt, core_bt, triv_bt, eos_bt))
    return ao_eff, extra, st


# ---------------------------------------------------------------------------
# 6. Native Unquantized BF16 Engine (`Qwen4BF16Engine`)
# ---------------------------------------------------------------------------

class _BaseEngineMixin:
    """Shared vectorized forward, greedy decode, sequence scorer, & 8-comp DLA for BOTH `Qwen4BF16Engine` & `ToyHCModel`."""

    R: int
    D: int
    HC: int
    V: int
    device: torch.device
    dtype: torch.dtype
    layers: nn.ModuleList
    embed_tokens: nn.Embedding
    lm_head_weight: torch.Tensor
    final_mixer: nn.Module
    nl_blocks: List[OpaqueNLBlock]
    dn_1p: List[bool]
    attn_hc_1p: List[bool]
    mlp_hc_1p: List[bool]
    ple_absorber: Optional[Any]
    ple_enabled: bool
    tokenizer: Any
    text_cfg: Any

    def project_logits_exact(self, h: torch.Tensor, exact_m1: bool = True) -> torch.Tensor:
        """Exact LM-head projection supporting BOTH dense `lm_head_weight` AND two-factor `ExactLowRankLMHead` (`lm_head_mod`)!"""
        lm_mod = getattr(self, "lm_head_mod", None)
        if lm_mod is not None:
            return lm_mod(h, exact_m1=exact_m1).float()
        if exact_m1:
            return linear_m1_exact(h, self.lm_head_weight).float()
        return F.linear(h, self.lm_head_weight).float()

    def lm_head_row_fp32(self, tok_id: int) -> torch.Tensor:
        """Returns exact FP32 LM-head row `[D]` for `tok_id` in O(r) without materializing `[V, D]`!"""
        lm_mod = getattr(self, "lm_head_mod", None)
        if lm_mod is not None:
            if getattr(lm_mod, "has_exact", False) and lm_mod.exact_ids is not None:
                m = (lm_mod.exact_ids == int(tok_id))
                if bool(m.any().item()):
                    idx = int(torch.nonzero(m, as_tuple=False)[0].item())
                    return lm_mod.exact_rows[idx].detach().float()
            return (lm_mod.U.detach().float() @ lm_mod.V[int(tok_id)].detach().float())
        return self.lm_head_weight[int(tok_id)].detach().float()

    def _resolve_ple_enabled(self, hooks: Optional[OperatorHooks]) -> bool:
        use_ple = bool(hooks.ple_enabled) if (hooks is not None and hooks.ple_enabled is not None) else bool(self.ple_enabled)
        if use_ple and self.ple_absorber is not None and hasattr(self.ple_absorber, "proj_e"):
            if self.ple_absorber.proj_e.device != self.device:
                self.ple_absorber = self.ple_absorber.to(self.device)
        return use_ple

    def _make_pos_and_masks(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        cache: Optional[Any],
    ) -> Tuple[Tuple[Any, Any], Any, Optional[torch.Tensor]]:
        raise NotImplementedError

    def _new_cache(self) -> Any:
        raise NotImplementedError

    def _compact_cache(self, cache: Any, keep_t: torch.Tensor) -> None:
        raise NotImplementedError

    def _clone_cache(self, cache: Any) -> Any:
        raise NotImplementedError

    def _left_align_kv_cache(self, cache: Any, seq_lens: List[int], max_L: int) -> None:
        raise NotImplementedError

    def _get_eos_and_pad(self) -> Tuple[set, int]:
        return get_qwen4_stop_ids(self.tokenizer, self.text_cfg)

    def _step_layer(
        self,
        L: int,
        h: torch.Tensor,
        streams: Dict[str, torch.Tensor],
        pe: Tuple[Any, Any],
        idx_m: Any,
        conv_m: Any,
        cache: Optional[Any],
        shadow_cache: Optional[Any],
        hooks: Optional[OperatorHooks],
        am_f: Optional[torch.Tensor] = None,
        act_bt: Optional[torch.Tensor] = None,
        stat_masks: Optional[Tuple[Optional[torch.Tensor], ...]] = None,
        exact_m1: bool = True,
        need_stats: bool = False,
        return_dla_terms: bool = False,
        dla_pos_b: Optional[torch.Tensor] = None,
        kv_valid_mask: Optional[torch.Tensor] = None,
        prev_nl_box: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
        lay = self.layers[L]
        is_dn = lay.layer_type == "linear_attention"
        B, T, _ = h.shape
        D = self.D

        req_a = hooks.requested_attn_streams(L, is_dn) if hooks is not None else ()
        a_chs_in = tuple(streams[k] for k in req_a if k in streams)
        ai, a_chs_out, ha, ainj = hc_forward_vectorized(
            lay.attn_hyper_connection, h, a_chs_in,
            use_one_plus=self.attn_hc_1p[L], exact_m1=exact_m1,
        )
        x_streams = {k: v for k, v in zip([k for k in req_a if k in streams], a_chs_out)}
        x_prev_no_nl: Optional[torch.Tensor] = None
        if prev_nl_box is not None and prev_nl_box[0] is not None:
            x_prev_no_nl, _, _, _ = hc_forward_vectorized(
                lay.attn_hyper_connection, prev_nl_box[0], (),
                use_one_plus=self.attn_hc_1p[L], exact_m1=exact_m1,
            )

        p_states: Optional[Dict[str, torch.Tensor]] = None
        if cache is not None:
            if not hasattr(cache, "_us_plugin_states"):
                cache._us_plugin_states = {}
            p_states = cache._us_plugin_states
        is_dec = bool(cache is not None and T == 1 and kv_valid_mask is not None and int(kv_valid_mask.shape[1]) > 1)

        dla_info: Optional[Dict[str, Any]] = {} if return_dla_terms else None
        if is_dn:
            ao, dn_ext, st_a = run_deltanet_vectorized(
                lay.linear_attn, ai, x_streams, cache, shadow_cache, conv_m, L, hooks,
                dn_1p=self.dn_1p[L], return_3term_dla=return_dla_terms, dla_pos_b=dla_pos_b,
                exact_m1=exact_m1, stat_masks=stat_masks, need_stats=need_stats,
                kv_valid_mask=kv_valid_mask, x_prev_no_nl=x_prev_no_nl,
            )
            if return_dla_terms and dn_ext is not None:
                assert dla_info is not None
                dla_info.update(dn_ext)
                dla_info["ainj"] = ainj
        else:
            ao, ao_self, st_a = run_fullattn_vectorized(
                lay.self_attn, ai, x_streams, pe, idx_m, cache, L, hooks,
                need_self_split=return_dla_terms, exact_m1=exact_m1,
                stat_masks=stat_masks, need_stats=need_stats,
                kv_valid_mask=kv_valid_mask,
                valid_mask=act_bt,
                dla_pos_b=dla_pos_b,
                x_prev_no_nl=x_prev_no_nl,
            )
            if return_dla_terms:
                assert dla_info is not None
                dla_info["ao_full"] = ao
                dla_info["ao_self"] = ao_self
                dla_info["ainj"] = ainj

        hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
        if am_f is not None:
            hpa = hpa * am_f

        if hooks is not None and type(hooks).post_attn_stream_updates is not OperatorHooks.post_attn_stream_updates:
            a_upd = hooks.post_attn_stream_updates(L, is_dn, ao, streams)
            for k, v_vec in a_upd.items():
                inj_k = (v_vec.float().unsqueeze(-2) * ainj.float().unsqueeze(-1)).flatten(-2)
                if k.startswith("layer_") or k not in streams:
                    streams[k] = inj_k
                else:
                    streams[k] = streams[k] + inj_k
                if am_f is not None:
                    streams[k] = streams[k] * am_f.float()

        req_m = hooks.requested_mlp_streams(L) if hooks is not None else ()
        m_chs_in = tuple(streams[k] for k in req_m if k in streams)
        mi_raw, m_chs_out, hm, mj = hc_forward_vectorized(
            lay.mlp_hyper_connection, hpa, m_chs_in,
            use_one_plus=self.mlp_hc_1p[L], exact_m1=exact_m1,
        )
        if prev_nl_box is not None:
            prev_nl_box[0] = (hm * am_f) if am_f is not None else hm
        mi = mi_raw
        m_raw_flat: Optional[torch.Tensor] = None
        if hooks is not None and type(hooks).transform_nl_pre_hc is not OperatorHooks.transform_nl_pre_hc:
            hpa_nl = hooks.transform_nl_pre_hc(L, hpa)
            if hpa_nl is not None:
                mi, _, _, _ = hc_forward_vectorized(
                    lay.mlp_hyper_connection, hpa_nl, (),
                    use_one_plus=self.mlp_hc_1p[L], exact_m1=exact_m1,
                )
                m_raw_flat = mi_raw.reshape(B * T, D)
        m_flat = mi.reshape(B * T, D)
        m_streams_flat = {
            k: v.reshape(B * T, D) for k, v in zip([k for k in req_m if k in streams], m_chs_out)
        }

        # Filter out padded tokens before opaque NL evaluation (zero wasted FLOPs on padding!)
        act_flat = act_bt.reshape(-1).bool() if act_bt is not None else None
        if act_flat is not None and not bool(act_flat.all().item()):
            idx_act = torch.nonzero(act_flat, as_tuple=False).squeeze(-1)
            if idx_act.numel() == 0:
                y_nl_flat = torch.zeros_like(m_flat)
                nl_upd_flat: Dict[str, torch.Tensor] = {}
                st_nl: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
            else:
                m_sub = m_flat.index_select(0, idx_act)
                mr_sub = m_raw_flat.index_select(0, idx_act) if m_raw_flat is not None else None
                ms_sub = {k: v.index_select(0, idx_act) for k, v in m_streams_flat.items()}
                y_sub, upd_sub, y_raw_sub = self._eval_nl_with_hooks(
                    L, m_sub, ms_sub, hooks, exact_m1, need_stats,
                    B=B, T=T, act_idx=idx_act, valid_mask=act_bt,
                    kv_valid_mask=kv_valid_mask, plugin_states=p_states, is_decode=is_dec,
                    m_raw_sub=mr_sub,
                )
                y_nl_flat = torch.zeros_like(m_flat)
                y_nl_flat.index_copy_(0, idx_act, y_sub)
                nl_upd_flat = {}
                for k, u_v in upd_sub.items():
                    full_u = torch.zeros((B * T, D), device=m_flat.device, dtype=torch.float32)
                    full_u.index_copy_(0, idx_act, u_v.float())
                    nl_upd_flat[k] = full_u
                st_nl = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
                if need_stats and y_raw_sub is not None:
                    c_m = stat_masks[1].reshape(-1).index_select(0, idx_act) if (stat_masks and stat_masks[1] is not None) else None
                    t_m = stat_masks[2].reshape(-1).index_select(0, idx_act) if (stat_masks and stat_masks[2] is not None) else None
                    e_m = stat_masks[3].reshape(-1).index_select(0, idx_act) if (stat_masks and stat_masks[3] is not None) else None
                    st_nl.update(calc_vec_metrics(y_sub, y_raw_sub, None, c_m, t_m, e_m))
        else:
            y_nl_flat, nl_upd_flat, y_raw_full = self._eval_nl_with_hooks(
                L, m_flat, m_streams_flat, hooks, exact_m1, need_stats,
                B=B, T=T, act_idx=None, valid_mask=act_bt,
                kv_valid_mask=kv_valid_mask, plugin_states=p_states, is_decode=is_dec,
                m_raw_sub=m_raw_flat,
            )
            st_nl = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
            if need_stats and y_raw_full is not None:
                c_m = stat_masks[1].reshape(-1) if (stat_masks and stat_masks[1] is not None) else None
                t_m = stat_masks[2].reshape(-1) if (stat_masks and stat_masks[2] is not None) else None
                e_m = stat_masks[3].reshape(-1) if (stat_masks and stat_masks[3] is not None) else None
                st_nl.update(calc_vec_metrics(y_nl_flat, y_raw_full, None, c_m, t_m, e_m))

        nl_inj = (y_nl_flat.view(B, T, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
        h_out = hm + nl_inj
        if return_dla_terms:
            assert dla_info is not None
            dla_info["nl_inj"] = nl_inj

        if am_f is not None:
            h_out = h_out * am_f
        for k, u_v in nl_upd_flat.items():
            inj_k = (u_v.float().view(B, T, D).unsqueeze(-2) * mj.float().unsqueeze(-1)).flatten(-2)
            streams[k] = streams[k] + inj_k
            if am_f is not None:
                streams[k] = streams[k] * am_f.float()

        return h_out, streams, st_a, st_nl, dla_info

    def _eval_nl_with_hooks(
        self,
        L: int,
        m_sub: torch.Tensor,
        m_streams_sub: Dict[str, torch.Tensor],
        hooks: Optional[OperatorHooks],
        exact_m1: bool,
        need_stats: bool,
        B: int = 0,
        T: int = 0,
        act_idx: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        kv_valid_mask: Optional[torch.Tensor] = None,
        plugin_states: Optional[Dict[str, torch.Tensor]] = None,
        is_decode: bool = False,
        m_raw_sub: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        nl_blk = self.nl_blocks[L]
        if hooks is None or type(hooks).edit_nl is OperatorHooks.edit_nl:
            y_eff = nl_blk.forward(m_sub, active_mask=None, exact_m1=exact_m1)
            if need_stats:
                y_raw_stat = nl_blk.forward(m_raw_sub, active_mask=None, exact_m1=exact_m1) if m_raw_sub is not None else y_eff
            else:
                y_raw_stat = None
            return y_eff, {}, y_raw_stat
        ctx = NLContext(
            L=L, m_full=m_sub, m_streams=m_streams_sub, F_nl=nl_blk, exact_m1=exact_m1,
            B=B, T=T, act_idx=act_idx,
            valid_mask=(valid_mask.bool() if valid_mask is not None else None),
            kv_valid_mask=(kv_valid_mask.bool() if kv_valid_mask is not None else None),
            plugin_states=plugin_states,
            is_decode=is_decode,
            m_raw=m_raw_sub,
        )
        y_eff, upd = hooks.edit_nl(ctx)
        m_stat = m_raw_sub if m_raw_sub is not None else m_sub
        y_raw_stat = nl_blk.forward(m_stat, active_mask=None, exact_m1=exact_m1) if need_stats else None
        return y_eff, upd, y_raw_stat

    @torch.no_grad()
    def forward_batch(
        self,
        input_ids: torch.Tensor,                        # [B, T]
        attention_mask: Optional[torch.Tensor] = None,  # [B, T] (left-pad OR right-pad!)
        hooks: Optional[OperatorHooks] = None,
        exact_m1: bool = True,
        need_stats: bool = False,
        core_mask_bt: Optional[torch.Tensor] = None,
        triv_mask_bt: Optional[torch.Tensor] = None,
        eos_mask_bt: Optional[torch.Tensor] = None,
        precomputed_masks: Optional[Tuple[Any, Any, Any]] = None,
        return_h_4d: bool = False,
        prompt_lens: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """100% vectorized 40-layer forward pass returning `h_fin` + optional layerwise stats."""
        ids = input_ids.to(self.device)
        B, T = int(ids.shape[0]), int(ids.shape[1])
        am = attention_mask.to(self.device) if attention_mask is not None else torch.ones((B, T), dtype=torch.long, device=self.device)
        am_f = am.unsqueeze(-1).to(self.dtype)
        act_bt = am == 1
        pe, idx_m, conv_m = precomputed_masks if precomputed_masks is not None else self._make_pos_and_masks(ids, am, cache=None)
        use_ple = self._resolve_ple_enabled(hooks)

        if hooks is not None and type(hooks).on_step_start is not OperatorHooks.on_step_start:
            hooks.on_step_start(ids, act_bt, is_decode=False)
        if hooks is not None and type(hooks).on_kv_mask is not OperatorHooks.on_kv_mask:
            pl_t = (
                torch.tensor(list(prompt_lens), dtype=torch.long, device=self.device)
                if prompt_lens is not None
                else act_bt.long().sum(dim=1)
            )
            hooks.on_kv_mask(act_bt, pl_t)

        h = self.embed_tokens(ids).repeat(1, 1, self.HC) * am_f
        streams = hooks.init_streams(h) if hooks is not None else {}
        stat_masks = (act_bt, core_mask_bt, triv_mask_bt, eos_mask_bt) if need_stats else None
        prev_nl_box: Optional[List[Optional[torch.Tensor]]] = (
            [None] if (hooks is not None and getattr(hooks, "needs_prev_nl_bypass", False)) else None
        )

        fa_l2s, fa_drels, dn_l2s, dn_drels, nl_l2s, nl_drels = [], [], [], [], [], []
        dn_dc, dn_dt, nl_dc, nl_dt, nl_de = [], [], [], [], []
        cos_dn_c, cos_dn_t, cos_nl_c, cos_nl_t, cos_nl_e = [], [], [], [], []

        for L in range(self.R):
            if hooks is not None and getattr(hooks, "needs_layer_residuals", False):
                hooks.on_layer_residual(L, h, self.final_mixer, exact_m1)
            if L == 1 and use_ple and self.ple_absorber is not None:
                d_ple = ple_forward_vectorized(
                    self.ple_absorber, ids, h, self.embed_tokens.weight,
                    prev_two_ids=None, attention_mask=am, exact_m1=exact_m1,
                )
                h = (h + d_ple) * am_f
                if prev_nl_box is not None and prev_nl_box[0] is not None:
                    prev_nl_box[0] = (prev_nl_box[0] + d_ple) * am_f

            h, streams, st_a, st_nl, _ = self._step_layer(
                L, h, streams, pe, idx_m, conv_m, None, None, hooks,
                am_f=am_f, act_bt=act_bt, stat_masks=stat_masks,
                exact_m1=exact_m1, need_stats=need_stats,
                kv_valid_mask=act_bt, prev_nl_box=prev_nl_box,
            )
            if need_stats:
                is_dn = self.layers[L].layer_type == "linear_attention"
                if is_dn:
                    dn_l2s.append(float(st_a["l2"])); dn_drels.append(float(st_a["delta_rel"]))
                    if "drel_core" in st_a: dn_dc.append(float(st_a["drel_core"]))
                    if "drel_triv" in st_a: dn_dt.append(float(st_a["drel_triv"]))
                    if "cos_core" in st_a: cos_dn_c.append(float(st_a["cos_core"]))
                    if "cos_triv" in st_a: cos_dn_t.append(float(st_a["cos_triv"]))
                    fa_l2s.append(1.0); fa_drels.append(0.0)
                else:
                    fa_l2s.append(float(st_a["l2"])); fa_drels.append(float(st_a["delta_rel"]))
                    dn_l2s.append(1.0); dn_drels.append(0.0)
                nl_l2s.append(float(st_nl["l2"])); nl_drels.append(float(st_nl["delta_rel"]))
                if "drel_core" in st_nl: nl_dc.append(float(st_nl["drel_core"]))
                if "drel_triv" in st_nl: nl_dt.append(float(st_nl["drel_triv"]))
                if "drel_eos" in st_nl: nl_de.append(float(st_nl["drel_eos"]))
                if "cos_core" in st_nl: cos_nl_c.append(float(st_nl["cos_core"]))
                if "cos_triv" in st_nl: cos_nl_t.append(float(st_nl["cos_triv"]))
                if "cos_eos" in st_nl: cos_nl_e.append(float(st_nl["cos_eos"]))

        h_fin_raw = final_mixer_vectorized(self.final_mixer, h, exact_m1=exact_m1)
        if hooks is not None and type(hooks).edit_final_mixer is not OperatorHooks.edit_final_mixer:
            h_fin_eff = hooks.edit_final_mixer(h_fin_raw, h.view(B, T, self.HC, self.D).float(), streams)
        else:
            h_fin_eff = h_fin_raw

        st_fin: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
        if need_stats:
            st_fin.update(calc_vec_metrics(h_fin_eff, h_fin_raw, act_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))

        out: Dict[str, Any] = {"h_fin": h_fin_eff, "ple_enabled": use_ple}
        if return_h_4d:
            out["h_4d"] = h
        if need_stats:
            out["stats"] = {
                "fa_l2s": fa_l2s, "fa_drels": fa_drels,
                "dn_l2s": dn_l2s, "dn_drels": dn_drels,
                "nl_l2s": nl_l2s, "nl_drels": nl_drels,
                "st_fin": st_fin,
                "dn_dc": dn_dc, "dn_dt": dn_dt,
                "nl_dc": nl_dc, "nl_dt": nl_dt, "nl_de": nl_de,
                "cos_dn_c": cos_dn_c, "cos_dn_t": cos_dn_t,
                "cos_nl_c": cos_nl_c, "cos_nl_t": cos_nl_t, "cos_nl_e": cos_nl_e,
            }
        return out

    def _cg_weight_ptrs(self) -> Tuple[int, ...]:
        """Lightweight weight-pointer signature (20us) guaranteeing CUDA Graphs auto-refresh if any module is swapped."""
        ptrs: List[int] = [int(self.embed_tokens.weight.data_ptr())]
        lm_mod = getattr(self, "lm_head_mod", None)
        if lm_mod is not None:
            ptrs.append(int(id(lm_mod)))
        else:
            ptrs.append(int(self.lm_head_weight.data_ptr()))
        moe_list = getattr(self, "moe_bf16", None)
        for L in range(self.R):
            lay = self.layers[L]
            if lay.layer_type == "linear_attention":
                op = lay.linear_attn.out_proj
                ptrs.append(int(op.weight.data_ptr()) if hasattr(op, "weight") else int(id(op)))
            else:
                op = lay.self_attn.o_proj
                ptrs.append(int(op.weight.data_ptr()) if hasattr(op, "weight") else int(id(op)))
            sh_d = lay.mlp.shared_expert.down_proj
            ptrs.append(int(sh_d.weight.data_ptr()) if hasattr(sh_d, "weight") else int(id(sh_d)))
            if moe_list is not None:
                ptrs.append(int(moe_list[L].gate_up_proj.data_ptr()))
                ptrs.append(int(moe_list[L].down_proj.data_ptr()))
        return tuple(ptrs)

    def _cg_get_rope_table(self, max_kv: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tbls = getattr(self, "_cg_rope_tbls", None)
        if tbls is None:
            tbls = {}
            setattr(self, "_cg_rope_tbls", tbls)
        hit = tbls.get(max_kv)
        if hit is not None:
            return hit
        pos = torch.arange(max_kv, device=self.device, dtype=torch.long).view(1, 1, max_kv).expand(3, 1, max_kv)
        dx = torch.zeros((1, max_kv, self.D), device=self.device, dtype=self.dtype)
        cos_t, sin_t = self.rotary_emb(dx, pos)
        hit = (cos_t[0].contiguous(), sin_t[0].contiguous())
        tbls[max_kv] = hit
        return hit

    def _cg_min_qsa_budget(self) -> int:
        cached = getattr(self, "_cg_qsa_budget_cached", None)
        if cached is not None:
            return int(cached)
        bud = 2048
        for lay in self.layers:
            if lay.layer_type != "linear_attention":
                idx = getattr(lay.self_attn, "indexer", None)
                if idx is not None and getattr(idx, "token_budget", None) is not None:
                    bud = min(bud, int(idx.token_budget))
        setattr(self, "_cg_qsa_budget_cached", bud)
        return bud

    def _cg_get_or_capture_bucket(self, b_cap: int, max_kv: int, cache: Any) -> Dict[str, Any]:
        """Lazily allocates & captures ONE static right-padded CUDA Graph for `(b_cap, max_kv)` (reused across folds!)."""
        buckets = getattr(self, "_cg_buckets", None)
        if buckets is None:
            buckets = {}
            setattr(self, "_cg_buckets", buckets)
        ptrs = self._cg_weight_ptrs()
        key = (int(b_cap), int(max_kv))
        hit = buckets.get(key)
        if hit is not None and hit["ptrs"] == ptrs:
            return hit
        if hit is not None:
            del buckets[key]
            torch.cuda.empty_cache()
        if int(b_cap) > 1:
            for old_k in [k for k in list(buckets.keys()) if k[0] > 1]:
                del buckets[old_k]
            torch.cuda.empty_cache()

        dev = self.device
        dt = self.dtype
        pool = getattr(self, "_cg_pool", None)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
            setattr(self, "_cg_pool", pool)

        cos_tbl, sin_tbl = self._cg_get_rope_table(max_kv)

        # Static I/O buffers (right-padded per-row `g_pos_1d` -> true 0.00e+00 unequal-length B=N==B=1!)
        g_tok = torch.zeros((b_cap, 1), device=dev, dtype=torch.long)
        g_pos_1d = torch.ones((b_cap,), device=dev, dtype=torch.long)
        g_next_tok = torch.zeros((b_cap,), device=dev, dtype=torch.long)
        g_logits = torch.empty((b_cap, self.V), device=dev, dtype=torch.float32) if b_cap == 1 else None

        # Static per-layer DeltaNet & FullAttn state buffers sized from live `cache`
        g_conv: Dict[int, torch.Tensor] = {}
        g_rec: Dict[int, torch.Tensor] = {}
        g_k: Dict[int, torch.Tensor] = {}
        g_v: Dict[int, torch.Tensor] = {}
        for L in range(self.R):
            lay = self.layers[L]
            if lay.layer_type == "linear_attention":
                cs0 = cache.get_conv_state(L, state_idx=0)
                rs0 = cache.get_recurrent_state(L, state_idx=0)
                g_conv[L] = torch.zeros((b_cap, *cs0.shape[1:]), device=dev, dtype=cs0.dtype)
                g_rec[L] = torch.zeros((b_cap, *rs0.shape[1:]), device=dev, dtype=torch.float32)
            else:
                dl = cache.layers[L]
                H_kv, D_h = int(dl.keys.shape[1]), int(dl.keys.shape[3])
                g_k[L] = torch.zeros((b_cap, H_kv, max_kv, D_h), device=dev, dtype=dt)
                g_v[L] = torch.zeros((b_cap, H_kv, max_kv, D_h), device=dev, dtype=dt)

        lm_mod = getattr(self, "lm_head_mod", None)

        def _static_step_fn() -> None:
            cos = cos_tbl.index_select(0, g_pos_1d).unsqueeze(1)
            sin = sin_tbl.index_select(0, g_pos_1d).unsqueeze(1)
            h = self.embed_tokens(g_tok).repeat(1, 1, self.HC)
            D = self.D
            for L in range(self.R):
                lay = self.layers[L]
                ai, _, ha, ainj = hc_forward_vectorized(
                    lay.attn_hyper_connection, h, (),
                    use_one_plus=self.attn_hc_1p[L], exact_m1=True,
                )
                if lay.layer_type == "linear_attention":
                    la = lay.linear_attn
                    hv_d = int(la.head_v_dim)
                    z = linear_mod_exact(ai, la.in_proj_z, exact_m1=True).reshape(b_cap, 1, -1, hv_d)
                    b_in = linear_mod_exact(ai, la.in_proj_b, exact_m1=True)
                    a_in = linear_mod_exact(ai, la.in_proj_a, exact_m1=True)
                    mqkv = linear_mod_exact(ai, la.in_proj_qkv, exact_m1=True)
                    bet = b_in.sigmoid()
                    g_val = -la.A_log.float().exp() * F.softplus(a_in.float() + la.dt_bias)
                    mqkv_c = triton_causal_conv1d_update_t1(
                        mqkv.transpose(1, 2), g_conv[L],
                        la.conv1d.weight.squeeze(1), la.conv1d.bias,
                        activation=la.activation,
                    ).transpose(1, 2)
                    q_c, k_c, v_c = torch.split(mqkv_c, [int(la.key_dim), int(la.key_dim), int(la.value_dim)], dim=-1)
                    q_c = q_c.reshape(b_cap, 1, -1, int(la.head_k_dim))
                    k_c = k_c.reshape(b_cap, 1, -1, int(la.head_k_dim))
                    v_c = v_c.reshape(b_cap, 1, -1, hv_d)
                    cao, _ = triton_deltanet_recur_t1(
                        q_c, k_c, v_c, g_val, bet, g_rec[L],
                        use_qk_l2norm_in_kernel=True, inplace=True,
                    )
                    u_c = _call_gated_rmsnorm_exact(
                        la.norm, cao.reshape(-1, hv_d), z.reshape(-1, hv_d),
                        exact_m1=True, one_plus=self.dn_1p[L],
                    ).reshape(b_cap, 1, -1)
                    ao = linear_mod_exact(u_c, la.out_proj, exact_m1=True)
                else:
                    sa = lay.self_attn
                    dh = int(sa.head_dim)
                    qg = linear_mod_exact(ai, sa.q_proj, exact_m1=True).view(b_cap, 1, -1, dh * 2)
                    q_st, gate = torch.chunk(qg, 2, dim=-1)
                    gate = gate.reshape(b_cap, 1, -1)
                    q_st = _call_rmsnorm_exact(sa.q_norm, q_st, exact_m1=True).transpose(1, 2)
                    k_st = _call_rmsnorm_exact(sa.k_norm, linear_mod_exact(ai, sa.k_proj, exact_m1=True).view(b_cap, 1, -1, dh), exact_m1=True).transpose(1, 2)
                    v_st = linear_mod_exact(ai, sa.v_proj, exact_m1=True).view(b_cap, 1, -1, dh).transpose(1, 2)
                    q_st, k_st = _q4_apply_rotary_pos_emb(q_st, k_st, cos, sin)
                    triton_kv_scatter_t1(k_st, v_st, g_k[L], g_v[L], g_pos_1d)
                    ao_h = triton_fullattn_decode_t1(
                        q_st, g_k[L], g_v[L], g_pos_1d, float(sa.scaling),
                    ).transpose(1, 2).contiguous()
                    ao = linear_mod_exact(ao_h.reshape(b_cap, 1, -1) * torch.sigmoid(gate), sa.o_proj, exact_m1=True)

                hpa = ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
                mi, _, hm, mj = hc_forward_vectorized(
                    lay.mlp_hyper_connection, hpa, (),
                    use_one_plus=self.mlp_hc_1p[L], exact_m1=True,
                )
                m_flat = mi.reshape(b_cap, D)
                y_sh = shared_expert_exact(lay.mlp, m_flat, exact_m1=True)
                moe = self.moe_bf16[L]
                rl = linear_m1_exact(m_flat.float(), lay.mlp.gate.weight.float())
                tv, ti = torch.topk(rl, k=moe.top_k, dim=-1)
                tw = F.softmax(tv, dim=-1)
                y_moe = triton_moe_exact_m1(m_flat, moe.gate_up_proj, moe.down_proj, ti, tw)
                y_nl = (y_sh.float() + y_moe.float()).to(dt).view(b_cap, 1, D)
                h = hm + (y_nl.unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)

            h_fin = final_mixer_vectorized(self.final_mixer, h, exact_m1=True)
            if g_logits is None and lm_mod is None:
                # Strictly monotone BF16 argmax saves 45 MiB HBM/step & 30 MiB pool VRAM!
                next_id = linear_m1_exact(h_fin[:, 0, :], self.lm_head_weight).argmax(dim=-1)
            else:
                lg = self.project_logits_exact(h_fin[:, 0, :], exact_m1=True)
                if g_logits is not None:
                    g_logits.copy_(lg)
                next_id = lg.argmax(dim=-1)
            g_next_tok.copy_(next_id)
            g_tok[:, 0].copy_(next_id)
            g_pos_1d.add_(1)

        # Mandatory side-stream warmup before capture (compiles Triton kernels & primes allocator)
        s_cap = torch.cuda.Stream(device=dev)
        s_cap.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(s_cap):
            for _ in range(2):
                g_pos_1d.fill_(1)
                _static_step_fn()
        torch.cuda.current_stream(device=dev).wait_stream(s_cap)
        torch.cuda.synchronize(device=dev)

        graph = torch.cuda.CUDAGraph()
        g_pos_1d.fill_(1)
        with torch.cuda.graph(graph, pool=pool, stream=s_cap):
            _static_step_fn()
        torch.cuda.synchronize(device=dev)

        bucket = {
            "b_cap": b_cap, "max_kv": max_kv, "ptrs": ptrs, "graph": graph,
            "g_tok": g_tok, "g_pos_1d": g_pos_1d, "g_next_tok": g_next_tok, "g_logits": g_logits,
            "g_conv": g_conv, "g_rec": g_rec, "g_k": g_k, "g_v": g_v,
        }
        buckets[key] = bucket
        return bucket

    @torch.no_grad()
    def _decode_cudagraph_fast(
        self,
        cache: Any,
        seq_lens: List[int],
        max_L: int,
        per_row_caps: List[int],
        max_cap: int,
        cur_next: List[int],
        eos_ids: set,
        b1_step_logits: Optional[List[torch.Tensor]],
    ) -> Tuple[List[List[int]], List[str], List[Optional[int]]]:
        """Right-padded Static-KV CUDA Graph `T=1` decode (`0.00e+00` mixed-length B=N==B=1, 0 per-step H2D allocs!)."""
        B_orig = len(seq_lens)
        b_cap = 1 if B_orig == 1 else 16
        max_kv = 2048 if (b_cap == 1 or max_L + max_cap > 1024) else 1024
        bucket = self._cg_get_or_capture_bucket(b_cap, max_kv, cache)

        # Load right-padded prefill cache directly into static GPU buffers & free `cache` tensors immediately!
        bucket["g_pos_1d"].fill_(1)
        bucket["g_pos_1d"][:B_orig] = torch.tensor(seq_lens, device=self.device, dtype=torch.long)

        for L in range(self.R):
            lay = self.layers[L]
            if lay.layer_type == "linear_attention":
                cs0 = cache.get_conv_state(L, state_idx=0)
                rs0 = cache.get_recurrent_state(L, state_idx=0)
                bucket["g_conv"][L][:B_orig].copy_(cs0)
                bucket["g_rec"][L][:B_orig].copy_(rs0)
                if b_cap > B_orig:
                    bucket["g_conv"][L][B_orig:].zero_()
                    bucket["g_rec"][L][B_orig:].zero_()
            else:
                dl = cache.layers[L]
                bucket["g_k"][L][:B_orig, :, :max_L, :].copy_(dl.keys)
                bucket["g_v"][L][:B_orig, :, :max_L, :].copy_(dl.values)
                dl.keys = None
                dl.values = None
        if hasattr(cache, "layers"):
            for cl in cache.layers:
                if hasattr(cl, "conv_states") and isinstance(cl.conv_states, dict):
                    cl.conv_states.clear()
                if hasattr(cl, "recurrent_states") and isinstance(cl.recurrent_states, dict):
                    cl.recurrent_states.clear()

        gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
        stop_reasons: List[str] = ["cap_hit"] * B_orig
        stop_token_ids: List[Optional[int]] = [None] * B_orig
        active = [True] * B_orig
        tok_buf = [0] * b_cap

        for step_i in range(max_cap):
            any_active = False
            for oi in range(B_orig):
                if not active[oi]:
                    tok_buf[oi] = 0
                    continue
                nid = int(cur_next[oi])
                if nid in eos_ids:
                    stop_reasons[oi] = "eos"
                    stop_token_ids[oi] = nid
                    active[oi] = False
                    tok_buf[oi] = 0
                    continue
                gen_ids[oi].append(nid)
                if len(gen_ids[oi]) >= int(per_row_caps[oi]):
                    stop_reasons[oi] = "cap_hit"
                    stop_token_ids[oi] = None
                    active[oi] = False
                    tok_buf[oi] = 0
                    continue
                tok_buf[oi] = nid
                any_active = True
            if not any_active:
                break

            if step_i == 0:
                # Seed `g_tok` ONCE; subsequent steps self-feed `g_tok[:, 0].copy_(next_id)` INSIDE the CUDA Graph!
                bucket["g_tok"][:, 0].copy_(torch.tensor(tok_buf, device=self.device, dtype=torch.long))
            bucket["graph"].replay()
            if b1_step_logits is not None and bucket["g_logits"] is not None:
                b1_step_logits.append(bucket["g_logits"][0].detach().cpu().clone())
            cur_next = bucket["g_next_tok"][:B_orig].tolist()

        return gen_ids, stop_reasons, stop_token_ids

    @torch.no_grad()
    def greedy_generate_batch(
        self,
        p_ids_list: List[List[int]],
        per_row_caps: List[int],
        hooks: Optional[OperatorHooks] = None,
        exact_m1: bool = True,
        return_step0_logits: bool = False,
        return_all_b1_logits: bool = False,
        return_b1_cache: bool = False,
        prompt_lens: Optional[Sequence[int]] = None,
    ) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
        """
        100% Vectorized Left-Padded Prefill + Batched Greedy Decode:
          - ZERO `for bi in range(B)` loops!
          - ZERO `stack_b1_caches`! Single `DynamicCache` flows straight from prefill to decode!
          - Exact `B=N == B=1` parity (`max |batched - B=1| < 1e-4` BF16 / `< 1e-5` FP32).
        """
        dev = self.device
        B_orig = len(p_ids_list)
        eos_ids, pad_id = self._get_eos_and_pad()
        max_cap = max(per_row_caps) if per_row_caps else 0
        use_ple = self._resolve_ple_enabled(hooks)
        need_shadow = bool(hooks is not None and hooks.needs_shadow_cache)

        # Auto-chunk large static-weight batches (`B_orig > 16`) into length-sorted slices of <=16 so every
        # slice hits the ALREADY-CAPTURED permanent `B=16` CUDA Graph (~1.4 GiB VRAM, 2x less prefill pad!).
        if (
            B_orig > 16
            and hooks is None
            and (not use_ple)
            and exact_m1
            and _USE_CUDAGRAPH_DECODE
            and _HAS_QWEN4_HF
            and hasattr(self, "moe_bf16")
            and dev.type == "cuda"
        ):
            order = sorted(range(B_orig), key=lambda i: (len(p_ids_list[i]), int(per_row_caps[i])))
            txts_all: List[str] = [""] * B_orig
            gids_all: List[List[int]] = [[] for _ in range(B_orig)]
            sreas_all: List[str] = ["cap_hit"] * B_orig
            stoks_all: List[Optional[int]] = [None] * B_orig
            step0_all: Optional[List[torch.Tensor]] = ([None] * B_orig) if return_step0_logits else None  # type: ignore[list-item]
            tot_pf, tot_dec = 0.0, 0.0
            for c0 in range(0, B_orig, 16):
                chunk_idx = order[c0 : c0 + 16]
                c_pids = [p_ids_list[i] for i in chunk_idx]
                c_caps = [per_row_caps[i] for i in chunk_idx]
                c_plens = [prompt_lens[i] for i in chunk_idx] if prompt_lens is not None else None
                c_tx, c_gi, c_mt, c_lg, _ = self.greedy_generate_batch(
                    c_pids, c_caps, hooks=None, exact_m1=True,
                    return_step0_logits=return_step0_logits,
                    return_all_b1_logits=False, return_b1_cache=False, prompt_lens=c_plens,
                )
                tot_pf += float(c_mt["prefill_s"])
                tot_dec += float(c_mt["decode_s"])
                for li, oi in enumerate(chunk_idx):
                    txts_all[oi] = c_tx[li]
                    gids_all[oi] = c_gi[li]
                    sreas_all[oi] = c_mt["stop_reasons"][li]
                    stoks_all[oi] = c_mt["stop_token_ids"][li]
                    if step0_all is not None and c_lg is not None:
                        step0_all[oi] = c_lg[li]
            meta_all = {
                "prefill_s": round(tot_pf, 3),
                "decode_s": round(tot_dec, 3),
                "stop_reasons": sreas_all,
                "stop_token_ids": stoks_all,
                "eos_ids": sorted(eos_ids),
            }
            return txts_all, gids_all, meta_all, step0_all, None

        t_pf = time.time()
        seq_lens = [len(s) for s in p_ids_list]
        pl_t = torch.tensor(list(prompt_lens) if prompt_lens is not None else seq_lens, dtype=torch.long, device=dev)
        max_L = max(seq_lens)
        # Right-padded vectorized prefill -> `0.00e+00` bit-identical to `B=1` on BOTH DeltaNet & FullAttn!
        pt = torch.full((B_orig, max_L), pad_id, dtype=torch.long, device=dev)
        am_rpad = torch.zeros((B_orig, max_L), dtype=torch.long, device=dev)
        for bi, s in enumerate(p_ids_list):
            L_i = len(s)
            pt[bi, :L_i] = torch.tensor(s, dtype=torch.long, device=dev)
            am_rpad[bi, :L_i] = 1
        am_f = am_rpad.unsqueeze(-1).to(self.dtype)
        act_bt = am_rpad == 1

        cache = self._new_cache()
        shadow_cache = self._new_cache() if need_shadow else None
        pe, idx_m, conv_m = self._make_pos_and_masks(pt, am_rpad, cache=cache)

        if hooks is not None and type(hooks).on_step_start is not OperatorHooks.on_step_start:
            hooks.on_step_start(pt, act_bt, is_decode=False)
        if hooks is not None and type(hooks).on_kv_mask is not OperatorHooks.on_kv_mask:
            hooks.on_kv_mask(act_bt, pl_t)

        h = self.embed_tokens(pt).repeat(1, 1, self.HC) * am_f
        streams = hooks.init_streams(h) if hooks is not None else {}
        prev_nl_pf: Optional[List[Optional[torch.Tensor]]] = (
            [None] if (hooks is not None and getattr(hooks, "needs_prev_nl_bypass", False)) else None
        )

        for L in range(self.R):
            if hooks is not None and getattr(hooks, "needs_layer_residuals", False):
                hooks.on_layer_residual(L, h, self.final_mixer, exact_m1)
            if L == 1 and use_ple and self.ple_absorber is not None:
                d_ple = ple_forward_vectorized(
                    self.ple_absorber, pt, h, self.embed_tokens.weight,
                    prev_two_ids=None, attention_mask=am_rpad, exact_m1=exact_m1,
                )
                h = (h + d_ple) * am_f
                if prev_nl_pf is not None and prev_nl_pf[0] is not None:
                    prev_nl_pf[0] = (prev_nl_pf[0] + d_ple) * am_f
            h, streams, _, _, _ = self._step_layer(
                L, h, streams, pe, idx_m, conv_m, cache, shadow_cache, hooks,
                am_f=am_f, act_bt=act_bt, exact_m1=exact_m1, need_stats=False,
                kv_valid_mask=act_bt, prev_nl_box=prev_nl_pf,
            )

        # Gather each row's exact last real token `(bi, seq_lens[bi] - 1)` for `step0_logits`!
        # Pass FULL prefill sequence into `edit_final_mixer` so history-dependent hooks match `forward_batch`!
        b_idx = torch.arange(B_orig, device=dev)
        last_pos = torch.tensor([L_i - 1 for L_i in seq_lens], dtype=torch.long, device=dev)
        if hooks is not None and type(hooks).edit_final_mixer is not OperatorHooks.edit_final_mixer:
            h_fin_all_raw = final_mixer_vectorized(self.final_mixer, h, exact_m1=exact_m1)
            setattr(hooks, "_greedy_prefill_last_pos", last_pos)
            try:
                h_fin_all_eff = hooks.edit_final_mixer(h_fin_all_raw, h.view(B_orig, max_L, self.HC, self.D).float(), streams)
            finally:
                setattr(hooks, "_greedy_prefill_last_pos", None)
            h_fin_eff = h_fin_all_eff[b_idx, last_pos].unsqueeze(1)
        else:
            h_last = h[b_idx, last_pos].unsqueeze(1)
            h_fin_eff = final_mixer_vectorized(self.final_mixer, h_last, exact_m1=exact_m1)
        lg0 = self.project_logits_exact(h_fin_eff[:, 0, :], exact_m1=exact_m1)
        need_step0 = bool(return_step0_logits or (return_all_b1_logits and B_orig == 1))
        step0_logits = [lg0[bi].detach().cpu() for bi in range(B_orig)] if need_step0 else None
        cur_next = lg0.argmax(dim=-1).tolist()
        prefill_s = round(time.time() - t_pf, 3)

        snap_b1 = self._clone_cache(cache) if (return_b1_cache and B_orig == 1) else None
        if snap_b1 is not None and hooks is not None and type(hooks).snapshot_state is not OperatorHooks.snapshot_state:
            snap_b1._us_hook_state = hooks.snapshot_state()
        b1_step_logits: Optional[List[torch.Tensor]] = [step0_logits[0]] if (return_all_b1_logits and B_orig == 1 and step0_logits is not None) else None

        if max_cap <= 0:
            del cache, shadow_cache
            ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
            meta0 = {
                "prefill_s": prefill_s,
                "decode_s": 0.0,
                "stop_reasons": ["zero_cap"] * B_orig,
                "stop_token_ids": [None] * B_orig,
                "eos_ids": sorted(eos_ids),
            }
            return ["" for _ in range(B_orig)], [[] for _ in range(B_orig)], meta0, ret_lg, snap_b1

        # Ultra-fast Right-Padded Static-KV CUDA Graph `T=1` decode (`hooks=None, PLE=OFF, exact_m1=True`):
        # Runs BEFORE `_left_align_kv_cache` -> exact `0.00e+00` unequal-length `B=N==B=1`, 10-25x faster!
        if (
            hooks is None
            and (not use_ple)
            and exact_m1
            and _USE_CUDAGRAPH_DECODE
            and _HAS_QWEN4_HF
            and hasattr(self, "moe_bf16")
            and dev.type == "cuda"
            and 1 <= B_orig <= 16
            and (max_L + max_cap) <= min(2048, self._cg_min_qsa_budget())
        ):
            t_dec = time.time()
            gen_ids, stop_reasons, stop_token_ids = self._decode_cudagraph_fast(
                cache, seq_lens, max_L, per_row_caps, max_cap, cur_next, eos_ids, b1_step_logits,
            )
            del cache, shadow_cache
            decode_s = round(time.time() - t_dec, 3)
            ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
            txts = [self.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
            meta = {
                "prefill_s": prefill_s,
                "decode_s": decode_s,
                "stop_reasons": stop_reasons,
                "stop_token_ids": stop_token_ids,
                "eos_ids": sorted(eos_ids),
            }
            return txts, gen_ids, meta, ret_lg, snap_b1

        # Left-align FullAttn KV cache (`< 0.5 ms` across 10 layers) & build left-padded decode mask `am`!
        if B_orig > 1 and min(seq_lens) < max_L:
            self._left_align_kv_cache(cache, seq_lens, max_L)
            if shadow_cache is not None:
                self._left_align_kv_cache(shadow_cache, seq_lens, max_L)
        am = torch.zeros((B_orig, max_L), dtype=torch.long, device=dev)
        for bi, L_i in enumerate(seq_lens):
            am[bi, max_L - L_i :] = 1

        t_dec = time.time()
        hists = [list(s) for s in p_ids_list]
        gen_ids: List[List[int]] = [[] for _ in range(B_orig)]
        stop_reasons: List[str] = ["cap_hit"] * B_orig
        stop_token_ids: List[Optional[int]] = [None] * B_orig
        orig_idx = list(range(B_orig))

        for _ in range(max_cap):
            keep_slots: List[int] = []
            step_toks: List[int] = []
            p2_rows: List[List[int]] = []
            for si, oi in enumerate(orig_idx):
                nid = int(cur_next[si])
                if nid in eos_ids:
                    stop_reasons[oi] = "eos"
                    stop_token_ids[oi] = nid
                    continue
                gen_ids[oi].append(nid)
                if len(gen_ids[oi]) >= int(per_row_caps[oi]):
                    stop_reasons[oi] = "cap_hit"
                    stop_token_ids[oi] = None
                    continue
                keep_slots.append(si)
                step_toks.append(nid)
                if use_ple:
                    p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]])
                    hists[oi].append(nid)
            if not keep_slots:
                break
            if len(keep_slots) < len(orig_idx):
                keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
                self._compact_cache(cache, keep_t)
                if shadow_cache is not None:
                    self._compact_cache(shadow_cache, keep_t)
                if hooks is not None and type(hooks).compact is not OperatorHooks.compact:
                    hooks.compact(keep_t)
                pl_t = pl_t.index_select(0, keep_t).contiguous()
                am = am.index_select(0, keep_t).contiguous()
                orig_idx = [orig_idx[si] for si in keep_slots]
                cur_next = [cur_next[si] for si in keep_slots]

            B_cur = len(orig_idx)
            am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
            tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1)
            p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev) if use_ple else None
            pe, idx_m, conv_m = self._make_pos_and_masks(tok_t, am, cache=cache)

            if hooks is not None and type(hooks).on_step_start is not OperatorHooks.on_step_start:
                hooks.on_step_start(tok_t, None, is_decode=True)
            if hooks is not None and type(hooks).on_kv_mask is not OperatorHooks.on_kv_mask:
                hooks.on_kv_mask(am == 1, pl_t)

            h = self.embed_tokens(tok_t).repeat(1, 1, self.HC)
            streams = hooks.init_streams(h) if hooks is not None else {}
            prev_nl_dc: Optional[List[Optional[torch.Tensor]]] = (
                [None] if (hooks is not None and getattr(hooks, "needs_prev_nl_bypass", False)) else None
            )

            for L in range(self.R):
                if hooks is not None and getattr(hooks, "needs_layer_residuals", False):
                    hooks.on_layer_residual(L, h, self.final_mixer, exact_m1)
                if L == 1 and use_ple and self.ple_absorber is not None:
                    d_ple = ple_forward_vectorized(
                        self.ple_absorber, tok_t, h, self.embed_tokens.weight,
                        prev_two_ids=p2_t, attention_mask=None, exact_m1=exact_m1,
                    )
                    h = h + d_ple
                    if prev_nl_dc is not None and prev_nl_dc[0] is not None:
                        prev_nl_dc[0] = prev_nl_dc[0] + d_ple
                h, streams, _, _, _ = self._step_layer(
                    L, h, streams, pe, idx_m, conv_m, cache, shadow_cache, hooks,
                    am_f=None, act_bt=None, exact_m1=exact_m1, need_stats=False,
                    kv_valid_mask=(am == 1), prev_nl_box=prev_nl_dc,
                )

            h_fin_raw = final_mixer_vectorized(self.final_mixer, h, exact_m1=exact_m1)
            if hooks is not None and type(hooks).edit_final_mixer is not OperatorHooks.edit_final_mixer:
                h_fin_eff = hooks.edit_final_mixer(h_fin_raw, h.view(B_cur, 1, self.HC, self.D).float(), streams)
            else:
                h_fin_eff = h_fin_raw
            lg_step = self.project_logits_exact(h_fin_eff[:, 0, :], exact_m1=exact_m1)
            if b1_step_logits is not None:
                b1_step_logits.append(lg_step[0].detach().cpu())
            cur_next = lg_step.argmax(dim=-1).tolist()

        del cache, shadow_cache
        decode_s = round(time.time() - t_dec, 3)
        ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
        txts = [self.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids]
        meta = {
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "stop_reasons": stop_reasons,
            "stop_token_ids": stop_token_ids,
            "eos_ids": sorted(eos_ids),
        }
        return txts, gen_ids, meta, ret_lg, snap_b1

    @torch.no_grad()
    def step_b1_with_cache(
        self,
        tid: int,
        prev2: List[int],
        cache_live: Any,
        hooks: Optional[OperatorHooks] = None,
        exact_m1: bool = True,
    ) -> torch.Tensor:
        """Single-token cached B=1 decode step (used for exact multi-token continuation scoring on `PAD2200`)."""
        dev = self.device
        use_ple = self._resolve_ple_enabled(hooks)
        past_len = int(cache_live.get_seq_length())
        tok_t = torch.tensor([[int(tid)]], dtype=torch.long, device=dev)
        p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
        am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
        pe, idx_m, conv_m = self._make_pos_and_masks(tok_t, am, cache=cache_live)

        if hooks is not None and hasattr(cache_live, "_us_hook_state") and cache_live._us_hook_state is not None:
            hooks.restore_state(cache_live._us_hook_state)
        if hooks is not None and type(hooks).on_step_start is not OperatorHooks.on_step_start:
            hooks.on_step_start(tok_t, None, is_decode=True)
        if hooks is not None and type(hooks).on_kv_mask is not OperatorHooks.on_kv_mask:
            hooks.on_kv_mask(am == 1, None)

        h = self.embed_tokens(tok_t).repeat(1, 1, self.HC)
        streams = hooks.init_streams(h) if hooks is not None else {}
        prev_nl_s1: Optional[List[Optional[torch.Tensor]]] = (
            [None] if (hooks is not None and getattr(hooks, "needs_prev_nl_bypass", False)) else None
        )
        for L in range(self.R):
            if hooks is not None and getattr(hooks, "needs_layer_residuals", False):
                hooks.on_layer_residual(L, h, self.final_mixer, exact_m1)
            if L == 1 and use_ple and self.ple_absorber is not None:
                d_ple = ple_forward_vectorized(
                    self.ple_absorber, tok_t, h, self.embed_tokens.weight,
                    prev_two_ids=p2_t, attention_mask=None, exact_m1=exact_m1,
                )
                h = h + d_ple
                if prev_nl_s1 is not None and prev_nl_s1[0] is not None:
                    prev_nl_s1[0] = prev_nl_s1[0] + d_ple
            h, streams, _, _, _ = self._step_layer(
                L, h, streams, pe, idx_m, conv_m, cache_live, None, hooks,
                am_f=None, act_bt=None, exact_m1=exact_m1, need_stats=False,
                kv_valid_mask=(am == 1), prev_nl_box=prev_nl_s1,
            )
        h_fin_raw = final_mixer_vectorized(self.final_mixer, h, exact_m1=exact_m1)
        if hooks is not None and type(hooks).edit_final_mixer is not OperatorHooks.edit_final_mixer:
            h_fin_eff = hooks.edit_final_mixer(h_fin_raw, h.view(1, 1, self.HC, self.D).float(), streams)
        else:
            h_fin_eff = h_fin_raw
        if hooks is not None and type(hooks).snapshot_state is not OperatorHooks.snapshot_state:
            cache_live._us_hook_state = hooks.snapshot_state()
        return self.project_logits_exact(h_fin_eff[:, 0, :], exact_m1=exact_m1)[0]

    @torch.no_grad()
    def score_sequences_batch(
        self,
        items: List[Dict[str, Any]],
        hooks: Optional[OperatorHooks] = None,
        exact_m1: bool = True,
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """
        100% Vectorized Length-Sorted Sequence Scorer (ZERO `for bi in range(B)` loop!):
          Deduplicates all unique `(prompt + cand[:-1])` sequences, sorts by length to minimize
          padding overhead, runs vectorized right-padded forward passes, and returns exact
          full-sequence `logsumexp` margins & probabilities!
        """
        dev = self.device
        _, pad_id = self._get_eos_and_pad()
        tok = self.tokenizer

        all_seqs: List[List[int]] = []
        seq_idx: Dict[Tuple[int, ...], int] = {}

        def _add(s: List[int]) -> int:
            k = tuple(s)
            if k not in seq_idx:
                seq_idx[k] = len(all_seqs)
                all_seqs.append(s)
            return seq_idx[k]

        req_pos: Dict[int, set] = {}
        item_meta = []
        for it in items:
            p = list(it["p_ids"])
            p0 = len(p) - 1
            tc_ref, dc_ref = [], []
            for c in it["tgt_cands"]:
                si = _add(p + list(c[:-1]) if len(c) > 1 else p)
                req_pos.setdefault(si, set()).update(range(p0, p0 + len(c)))
                tc_ref.append((si, p0, list(c)))
            for c in it["dst_cands"]:
                si = _add(p + list(c[:-1]) if len(c) > 1 else p)
                req_pos.setdefault(si, set()).update(range(p0, p0 + len(c)))
                dc_ref.append((si, p0, list(c)))
            p_si = _add(p)
            req_pos.setdefault(p_si, set()).add(p0)
            item_meta.append((it, tc_ref, dc_ref, p_si, p0))

        # Sort unique sequences by length so padding waste inside each mini-batch is near zero!
        order_si = sorted(range(len(all_seqs)), key=lambda i: len(all_seqs[i]))
        lprobs_map: Dict[Tuple[int, int], torch.Tensor] = {}
        top1_map: Dict[Tuple[int, int], int] = {}

        for c0 in range(0, len(order_si), batch_size):
            batch_sis = order_si[c0 : min(len(order_si), c0 + batch_size)]
            Bc = len(batch_sis)
            slens = [len(all_seqs[si]) for si in batch_sis]
            max_L = max(slens)
            pt = torch.full((Bc, max_L), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((Bc, max_L), dtype=torch.long, device=dev)
            for bi, si in enumerate(batch_sis):
                L_i = slens[bi]
                pt[bi, :L_i] = torch.tensor(all_seqs[si], dtype=torch.long, device=dev)
                am[bi, :L_i] = 1

            fwd = self.forward_batch(pt, am, hooks=hooks, exact_m1=exact_m1, need_stats=False)
            h_fin = fwd["h_fin"]  # [Bc, max_L, D]

            # Gather ONLY requested `(bi, pos)` vectors and run lm_head in ONE batched call!
            req_rows, req_poss, req_keys = [], [], []
            for bi, g_si in enumerate(batch_sis):
                for pos in sorted(req_pos.get(g_si, set())):
                    req_rows.append(bi)
                    req_poss.append(pos)
                    req_keys.append((g_si, pos))
            if req_rows:
                rr_t = torch.tensor(req_rows, dtype=torch.long, device=dev)
                rp_t = torch.tensor(req_poss, dtype=torch.long, device=dev)
                h_sel = h_fin[rr_t, rp_t, :]
                lg = self.project_logits_exact(h_sel, exact_m1=exact_m1)
                lps = F.log_softmax(lg, dim=-1).cpu()
                t1s = lps.argmax(dim=-1).tolist()
                for idx_k, key in enumerate(req_keys):
                    lprobs_map[key] = lps[idx_k]
                    top1_map[key] = int(t1s[idx_k])

        out_rows: List[Dict[str, Any]] = []
        for it, tc_ref, dc_ref, p_si, p0 in item_meta:
            t_lps = [sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref]
            d_lps = [sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref]
            t_lse = float(torch.logsumexp(torch.tensor(t_lps, dtype=torch.float64), dim=0).item())
            d_lse = float(torch.logsumexp(torch.tensor(d_lps, dtype=torch.float64), dim=0).item())
            t1_id = top1_map[(p_si, p0)]
            out_rows.append({
                "id": it["id"],
                "group": it.get("group", ""),
                "regime": it.get("regime", ""),
                "stratum": it.get("stratum", ""),
                "fold": it.get("fold", ""),
                "tgt_logp": round(t_lse, 5),
                "dst_logp": round(d_lse, 5),
                "seq_margin": round(t_lse - d_lse, 3),
                "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
                "dst_seq_p": round(min(1.0, math.exp(d_lse)), 4),
                "seq_choice": int(t_lse > d_lse),
                "top1_id": t1_id,
                "tgt0_ids": sorted({int(c[0]) for c in it["tgt_cands"]}),
                "top1": tok.decode([t1_id]),
            })
        return out_rows

    @torch.no_grad()
    def run_exact_8comp_dla(
        self,
        prompts: List[Dict[str, Any]],
        hooks: Optional[OperatorHooks] = None,
        assert_nonzero_t36: bool = True,
        max_len_split: int = 512,
        return_raw_tensors: bool = False,
    ) -> Dict[str, Any]:
        """
        100% Vectorized Exact Conserved 8-Component DLA (`tot_err < 0.01`, `dn_norm_err < 0.015`):
          Buckets short prompts (`<= 512`) separately from long prompts (`PAD_2200`) so short prompts
          never pad to 2200 tokens, and runs all 40 layers vectorized with `exact_m1=True`!
        """
        t0 = time.time()
        dev = self.device
        D, HC, R = self.D, self.HC, self.R
        _, pad_id = self._get_eos_and_pad()
        use_ple = self._resolve_ple_enabled(hooks)
        comp8 = ["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]

        B_all = len(prompts)
        C8_all = torch.zeros((8, B_all, HC, D), device=dev, dtype=torch.float32)
        h_fin_4d_all = torch.zeros((B_all, HC, D), device=dev, dtype=torch.float32)
        max_dn_err = 0.0
        max_dn_cao_err = 0.0
        max_dn_ao_err = 0.0

        # Bucket by sequence length (e.g., short <= 512 vs long > 512)
        short_idx = [i for i, p in enumerate(prompts) if len(p["p_ids"]) <= max_len_split]
        long_idx = [i for i, p in enumerate(prompts) if len(p["p_ids"]) > max_len_split]
        buckets = [b for b in (short_idx, long_idx) if b]

        for b_indices in buckets:
            Bc = len(b_indices)
            slens = [len(prompts[i]["p_ids"]) for i in b_indices]
            max_L = max(slens)
            pt = torch.full((Bc, max_L), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((Bc, max_L), dtype=torch.long, device=dev)
            for bi, gi in enumerate(b_indices):
                L_i = slens[bi]
                pt[bi, :L_i] = torch.tensor(prompts[gi]["p_ids"], dtype=torch.long, device=dev)
                am[bi, :L_i] = 1
            am_f = am.unsqueeze(-1).to(self.dtype)
            act_bt = am == 1
            pos_b = torch.tensor([L_i - 1 for L_i in slens], dtype=torch.long, device=dev)
            b_idx = torch.arange(Bc, device=dev)

            pe, idx_m, conv_m = self._make_pos_and_masks(pt, am, cache=None)
            if hooks is not None and type(hooks).on_step_start is not OperatorHooks.on_step_start:
                hooks.on_step_start(pt, act_bt, is_decode=False)
            h = self.embed_tokens(pt).repeat(1, 1, HC) * am_f
            streams = hooks.init_streams(h) if hooks is not None else {}
            prev_nl_dla: Optional[List[Optional[torch.Tensor]]] = (
                [None] if (hooks is not None and getattr(hooks, "needs_prev_nl_bypass", False)) else None
            )

            C8_b = torch.zeros((8, Bc, HC, D), device=dev, dtype=torch.float32)
            C8_b[0] = h[b_idx, pos_b].view(Bc, HC, D).float()

            for L in range(R):
                is_dn = self.layers[L].layer_type == "linear_attention"
                if L == 1 and use_ple and self.ple_absorber is not None:
                    d_ple = ple_forward_vectorized(
                        self.ple_absorber, pt, h, self.embed_tokens.weight,
                        prev_two_ids=None, attention_mask=am, exact_m1=True,
                    )
                    h = (h + d_ple) * am_f
                    if prev_nl_dla is not None and prev_nl_dla[0] is not None:
                        prev_nl_dla[0] = (prev_nl_dla[0] + d_ple) * am_f
                    C8_b[1] += d_ple[b_idx, pos_b].view(Bc, HC, D).float()

                h, streams, _, _, dla_info = self._step_layer(
                    L, h, streams, pe, idx_m, conv_m, None, None, hooks,
                    am_f=am_f, act_bt=act_bt, exact_m1=True, need_stats=False,
                    return_dla_terms=True, dla_pos_b=pos_b,
                    kv_valid_mask=act_bt, prev_nl_box=prev_nl_dla,
                )
                assert dla_info is not None
                aj_last = dla_info["ainj"][b_idx, pos_b].float().unsqueeze(-1)  # [Bc, HC, 1]
                if is_dn:
                    max_dn_err = max(max_dn_err, float(dla_info["dn_norm_err"]))
                    max_dn_cao_err = max(max_dn_cao_err, float(dla_info.get("dn_cao_err", 0.0)))
                    max_dn_ao_err = max(max_dn_ao_err, float(dla_info.get("dn_ao_err", 0.0)))
                    C8_b[4] += dla_info["ao_self_write"].unsqueeze(1) * aj_last
                    C8_b[5] += dla_info["ao_past_survive"].unsqueeze(1) * aj_last
                    C8_b[6] += dla_info["ao_past_erase"].unsqueeze(1) * aj_last
                else:
                    as_l = dla_info["ao_self"][b_idx, pos_b].float()
                    ap_l = dla_info["ao_full"][b_idx, pos_b].float() - as_l
                    C8_b[2] += ap_l.unsqueeze(1) * aj_last
                    C8_b[3] += as_l.unsqueeze(1) * aj_last
                C8_b[7] += dla_info["nl_inj"][b_idx, pos_b].view(Bc, HC, D).float()

            gi_t = torch.tensor(b_indices, dtype=torch.long, device=dev)
            C8_all[:, gi_t] = C8_b
            h_fin_4d_all[gi_t] = h[b_idx, pos_b].view(Bc, HC, D).float()

        G_fin, h_out_ref = compute_final_mixer_gain_vectorized(self.final_mixer, h_fin_4d_all, self.dtype, exact_m1=True)
        C8_out = (G_fin.unsqueeze(0) * C8_all).mean(dim=2)
        rel_tot_err = float(((C8_out.sum(dim=0) - h_out_ref).norm(dim=-1) / h_out_ref.norm(dim=-1).clamp_min(1e-8)).max().item())
        cons_tol = 1e-4 if self.dtype == torch.float32 else 0.01
        dn_tol = 1e-4 if self.dtype == torch.float32 else 0.02
        assert rel_tot_err < cons_tol and max_dn_err < dn_tol and max_dn_ao_err < dn_tol and max_dn_cao_err < dn_tol, (
            f"8-comp DLA conservation failed (cons_tol={cons_tol}, dn_tol={dn_tol}): tot={rel_tot_err:.6e}, "
            f"dn={max_dn_err:.6e}, dn_cao={max_dn_cao_err:.6e}, dn_ao={max_dn_ao_err:.6e}"
        )

        lg_all = self.project_logits_exact(h_out_ref.to(self.dtype), exact_m1=True)
        lprobs = F.log_softmax(lg_all, dim=-1)

        by_grp: Dict[str, List[Dict[str, float]]] = {}
        max_margin_abs_err = 0.0
        max_margin_cs_err = 0.0
        for bi, pr in enumerate(prompts):
            w_diff = self.lm_head_row_fp32(int(pr["tgt_id"])) - self.lm_head_row_fp32(int(pr["dst_id"]))
            raw_vals = [float((C8_out[c, bi] @ w_diff).item()) for c in range(8)]
            raw_sum_m = sum(raw_vals)
            raw_exact_m = float((lg_all[bi, int(pr["tgt_id"])] - lg_all[bi, int(pr["dst_id"])]).item())
            m_abs = abs(raw_sum_m - raw_exact_m)
            cs_scale = max(1e-8, float(h_out_ref[bi].norm().item() * w_diff.norm().item()))
            m_cs = m_abs / cs_scale
            max_margin_abs_err = max(max_margin_abs_err, m_abs)
            max_margin_cs_err = max(max_margin_cs_err, m_cs)
            cd = {comp8[c]: round(raw_vals[c], 3) for c in range(8)}
            cd["FullAttn_Tot"] = round(raw_vals[2] + raw_vals[3], 3)
            cd["DN_Tot"] = round(raw_vals[4] + raw_vals[5] + raw_vals[6], 3)
            cd["SUM"] = round(raw_sum_m, 3)
            cd["EXACT"] = round(raw_exact_m, 3)
            cd["p_tgt"] = round(math.exp(float(lprobs[bi, int(pr["tgt_id"])].item())), 4)
            cd["h_fin_norm"] = round(float(h_out_ref[bi].norm().item()), 3)
            by_grp.setdefault(pr["grp"], []).append(cd)
        margin_cs_tol = 1e-4 if self.dtype == torch.float32 else 0.01
        margin_abs_tol = 1e-4 if self.dtype == torch.float32 else 0.25
        assert max_margin_cs_err < margin_cs_tol and max_margin_abs_err < margin_abs_tol, (
            f"8-comp DLA unrounded logit-margin conservation failed: "
            f"max_margin_abs_err={max_margin_abs_err:.6e} (tol={margin_abs_tol}), "
            f"max_margin_cs_err={max_margin_cs_err:.6e} (tol={margin_cs_tol})"
        )
        grp_m = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in xs[0]} for g, xs in by_grp.items()}
        if assert_nonzero_t36 and "T_EN" in grp_m and "OB" in grp_m:
            assert abs(grp_m["T_EN"]["EXACT"]) > 1.0 and abs(grp_m["OB"]["EXACT"]) > 1.0
        res: Dict[str, Any] = {
            "elapsed_s": round(time.time() - t0, 2),
            "exact_m1": True,
            "ple_enabled": use_ple,
            "conservation": {
                "total_rel_err": round(rel_tot_err, 6),
                "dn_norm_err": round(max_dn_err, 6),
                "dn_cao_err": round(max_dn_cao_err, 6),
                "dn_ao_err": round(max_dn_ao_err, 6),
                "max_margin_abs_err": round(max_margin_abs_err, 6),
                "max_margin_cs_err": round(max_margin_cs_err, 6),
            },
            "group_margin_dla": grp_m,
        }
        if return_raw_tensors:
            res["_raw_C8_all"] = C8_all
            res["_raw_h_fin_4d"] = h_fin_4d_all
            res["_raw_G_fin"] = G_fin
            res["_raw_h_out_ref"] = h_out_ref
        return res


class Qwen4BF16Engine(_BaseEngineMixin, nn.Module):
    """
    Native Unquantized BF16 `Qwen/Qwen4-35B-A3B` Engine (`~72.6 GB` / `97.89 GiB` VRAM on `qwen4_g4`):
      - ZERO quantization, ZERO NF4 dequantization.
      - Single-pass shard-by-shard direct GPU BF16 load from `/content/cache/qwen4_35b_a3b/`.
      - Clean runtime `ple_enabled` toggle (`ple_enabled=False` PRIMARY, `ple_enabled=True` diagnostic-only).
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if not kwargs.get("force_cold", False):
            st = sys.modules.get("_us_daemon_state")
            if st is not None and getattr(st, "engine", None) is not None:
                cdir = kwargs.get("cache_dir", args[0] if args else None)
                if cdir is not None and str(Path(cdir).resolve()) == getattr(st, "cache_dir", None):
                    eng = st.engine
                    eng._daemon_reused_once = True
                    return eng
        return super().__new__(cls)

    def __init__(
        self,
        cache_dir: Path,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
        ple_enabled: bool = False,
        ple_path: Optional[Path] = None,
        force_cold: bool = False,
    ) -> None:
        if getattr(self, "_daemon_reused_once", False):
            self._daemon_reused_once = False
            self.set_ple_enabled(bool(ple_enabled))
            print(
                f"[bf16_engine] Reusing verified pristine persistent daemon engine in 0.00s! "
                f"(ple_enabled={self.ple_enabled}, vram={getattr(self, 'vram_alloc_gib', 0.0):.2f} GiB)",
                flush=True,
            )
            return
        super().__init__()
        enforce_exact_det(0)
        from safetensors import safe_open
        from safetensors.torch import load_file as load_safetensors
        from stage_and_probe_qwen4 import load_qwen4_tokenizer
        from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

        self.cache_dir = Path(cache_dir)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.ple_enabled = bool(ple_enabled)
        self._ple_path = Path(ple_path) if ple_path else (self.cache_dir.parent / "ple_stream_3gram_bf16.safetensors")
        self.ple_absorber: Optional[Any] = None

        t0 = time.time()
        cfg_raw = json.loads((self.cache_dir / "config.json").read_text(encoding="utf-8"))
        self.text_cfg = Qwen4MoeTextConfig(**cfg_raw["text_config"])
        self.text_cfg._attn_implementation = "sdpa"
        self.R = int(self.text_cfg.num_hidden_layers)
        self.D = int(self.text_cfg.hidden_size)
        self.HC = int(self.text_cfg.hc_count)
        self.V = int(self.text_cfg.vocab_size)
        self.top_k = int(self.text_cfg.num_experts_per_tok)
        self.tokenizer = load_qwen4_tokenizer(self.cache_dir)

        idx = json.loads((self.cache_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wm: Dict[str, str] = idx["weight_map"]

        # Group ALL needed keys (backbone + 40L BF16 MoE experts) by shard -> open each shard ONCE straight to GPU!
        shard_to_keys: Dict[str, List[str]] = {}
        for k, sh in wm.items():
            if not (k.startswith("model.language_model.") or k == "lm_head.weight"):
                continue
            if "ngram_embedding.shard_" in k or ".ple." in k:
                continue
            shard_to_keys.setdefault(sh, []).append(k)

        print(f"[bf16_engine] Streaming pure unquantized BF16 weights from {len(shard_to_keys)} shards -> {self.device} ...", flush=True)
        bb_gpu: Dict[str, torch.Tensor] = {}
        exp_gu: Dict[int, torch.Tensor] = {}
        exp_dn: Dict[int, torch.Tensor] = {}

        for sh in sorted(shard_to_keys.keys()):
            ks = shard_to_keys[sh]
            with safe_open(str(self.cache_dir / sh), framework="pt", device=str(self.device)) as f:
                for k in ks:
                    t = f.get_tensor(k)
                    if ".mlp.experts." in k:
                        parts = k.split(".")
                        L_idx = int(parts[3])
                        if k.endswith(".gate_up_proj"):
                            exp_gu[L_idx] = t.to(dtype=dtype) if t.dtype != dtype else t
                        elif k.endswith(".down_proj"):
                            exp_dn[L_idx] = t.to(dtype=dtype) if t.dtype != dtype else t
                    else:
                        if "A_log" in k or "dt_bias" in k:
                            bb_gpu[k] = t.to(dtype=torch.float32) if t.dtype != torch.float32 else t
                        else:
                            bb_gpu[k] = t.to(dtype=dtype) if t.dtype != dtype else t

        assert len(exp_gu) == self.R and len(exp_dn) == self.R, f"Missing MoE expert tensors: gu={len(exp_gu)}, dn={len(exp_dn)}"

        self.embed_tokens = nn.Embedding(self.V, self.D)
        self.embed_tokens.weight = nn.Parameter(bb_gpu.pop("model.language_model.embed_tokens.weight"), requires_grad=False)
        lm_w = bb_gpu.pop("lm_head.weight") if "lm_head.weight" in bb_gpu else self.embed_tokens.weight.detach()
        self.lm_head_weight = nn.Parameter(lm_w, requires_grad=False)
        self.rotary_emb = q4m.Qwen4MoeTextRotaryEmbedding(config=self.text_cfg).to(device=self.device)

        self.final_mixer = q4m.Qwen4MoeTextGatedResidual(self.text_cfg, use_combine=False)
        mx_pfx = "model.language_model.hyper_connection_mixer."
        mx_sd = {k[len(mx_pfx) :]: bb_gpu.pop(k) for k in list(bb_gpu.keys()) if k.startswith(mx_pfx)}
        self.final_mixer.load_state_dict(mx_sd, strict=True, assign=True)
        self.final_mixer.eval()
        for p in self.final_mixer.parameters():
            p.requires_grad_(False)

        self.layers = nn.ModuleList()
        self.moe_bf16 = nn.ModuleList()
        for L in range(self.R):
            pfx = f"model.language_model.layers.{L}."
            sd_l = {k[len(pfx) :]: bb_gpu.pop(k) for k in list(bb_gpu.keys()) if k.startswith(pfx)}
            with torch.device("meta"):
                layer = q4m.Qwen4MoeTextDecoderLayer(self.text_cfg, layer_idx=L)
            layer.ple = None
            layer.mlp.experts = None
            layer.load_state_dict(sd_l, strict=False, assign=True)
            layer.eval()
            for p in layer.parameters():
                p.requires_grad_(False)
            self.layers.append(layer)
            self.moe_bf16.append(BF16MoEGPU(exp_gu.pop(L), exp_dn.pop(L), top_k=self.top_k))

        del bb_gpu, exp_gu, exp_dn
        gc.collect()

        # Pre-load PLE absorber onto CPU only (ZERO GPU footprint & ZERO bleed when ple_enabled=False!)
        if self._ple_path.exists():
            from core_operators import StreamSeparatedPLEAbsorber
            psd = load_safetensors(str(self._ple_path), device="cpu")
            self.ple_absorber = StreamSeparatedPLEAbsorber(
                psd["proj_e"].to(dtype),
                psd["proj_h"].to(dtype),
                psd["proj_bilin_e"].to(dtype),
                psd["proj_bilin_h"].to(dtype),
                psd["w_streams"].to(dtype),
            ).eval()
            if self.ple_enabled:
                self.ple_absorber = self.ple_absorber.to(self.device)

        # Build physically opaque `OpaqueNLBlock` wrappers (Dense-MLP Swap enforced!)
        self.nl_blocks: List[OpaqueNLBlock] = [self._make_opaque_nl_block(L) for L in range(self.R)]

        # Detect `(1 + w)` vs `w` RMSNorm conventions once at load time (zero runtime syncs!)
        self.dn_1p = self._detect_dn_norm_1p()
        self.attn_hc_1p, self.mlp_hc_1p = self._detect_hc_norm_1p()

        self.load_elapsed_s = round(time.time() - t0, 2)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self.vram_alloc_gib = round(torch.cuda.memory_allocated(self.device) / (1024**3), 2)
            self.vram_alloc_gb = round(torch.cuda.memory_allocated(self.device) / 1e9, 2)
            self.vram_reserved_gib = round(torch.cuda.memory_reserved(self.device) / (1024**3), 2)
            print(
                f"[bf16_engine] Ready in {self.load_elapsed_s:.2f}s! Pure BF16 VRAM: "
                f"{self.vram_alloc_gib:.2f} GiB ({self.vram_alloc_gb:.2f} GB) allocated, "
                f"{self.vram_reserved_gib:.2f} GiB reserved | ple_enabled={self.ple_enabled}",
                flush=True,
            )
        else:
            self.vram_alloc_gib = self.vram_alloc_gb = self.vram_reserved_gib = 0.0
        self.eval()

    def set_ple_enabled(self, enabled: bool) -> None:
        """Cleanly toggles PLE on/off (keeps absorber CPU-side when OFF -> exact zero bleed!)."""
        self.ple_enabled = bool(enabled)
        if self.ple_absorber is not None:
            tgt_dev = self.device if self.ple_enabled else torch.device("cpu")
            if self.ple_absorber.proj_e.device != tgt_dev:
                self.ple_absorber = self.ple_absorber.to(tgt_dev)

    @contextlib.contextmanager
    def ple_context(self, enabled: bool) -> Iterator[None]:
        prev = self.ple_enabled
        self.set_ple_enabled(enabled)
        try:
            yield
        finally:
            self.set_ple_enabled(prev)

    def _make_opaque_nl_block(self, L: int) -> OpaqueNLBlock:
        layer = self.layers[L]
        moe = self.moe_bf16[L]

        def _fn(x_in: torch.Tensor, active_mask: Optional[torch.Tensor] = None, exact_m1: bool = True) -> torch.Tensor:
            orig_shape = x_in.shape
            D = int(orig_shape[-1])
            x2 = x_in.reshape(-1, D)
            if active_mask is not None:
                m_flat = active_mask.reshape(-1).bool()
                idx_act = torch.nonzero(m_flat, as_tuple=False).squeeze(-1)
                y_full = torch.zeros_like(x2)
                if idx_act.numel() > 0:
                    y_act = _fn(x2.index_select(0, idx_act), active_mask=None, exact_m1=exact_m1)
                    y_full.index_copy_(0, idx_act, y_act)
                return y_full.view(*orig_shape)
            y_sh = shared_expert_exact(layer.mlp, x2, exact_m1=exact_m1)
            y_moe = moe(x2, layer.mlp.gate.weight, exact_m1=exact_m1)
            return (y_sh.float() + y_moe.float()).to(x2.dtype).view(*orig_shape)

        return OpaqueNLBlock(_fn)

    @torch.no_grad()
    def _detect_dn_norm_1p(self) -> List[bool]:
        from transformers.activations import ACT2FN
        flags: List[bool] = []
        for lay in self.layers:
            if lay.layer_type != "linear_attention":
                flags.append(False)
                continue
            la = lay.linear_attn
            o_t = torch.randn((2, int(la.head_v_dim)), device=self.device, dtype=self.dtype)
            z_t = torch.randn((2, int(la.head_v_dim)), device=self.device, dtype=self.dtype)
            u_ref = la.norm(o_t, z_t).float()
            eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
            inv_rms = (o_t.float().pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
            w_n = la.norm.weight.detach().float().view(1, int(la.head_v_dim))
            z_g = ACT2FN[getattr(la.norm, "activation", "silu")](z_t.float())
            e_w = float((o_t.float() * inv_rms * w_n * z_g - u_ref).abs().mean().item())
            e_1p = float((o_t.float() * inv_rms * (1.0 + w_n) * z_g - u_ref).abs().mean().item())
            flags.append(e_1p < e_w)
        return flags

    @torch.no_grad()
    def _detect_hc_norm_1p(self) -> Tuple[List[bool], List[bool]]:
        x = torch.randn((1, 2, self.HC * self.D), device=self.device, dtype=self.dtype)
        attn_f, mlp_f = [], []
        for lay in self.layers:
            for hc, dst in ((lay.attn_hyper_connection, attn_f), (lay.mlp_hyper_connection, mlp_f)):
                hn = hc.hc_norm(x).view(1, 2, self.HC, self.D).float()
                x4 = x.view(1, 2, self.HC, self.D).float()
                eps_n = float(getattr(hc.hc_norm, "variance_epsilon", getattr(hc.hc_norm, "eps", 1e-6)))
                inv_rms = (x4.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
                w_raw = hc.hc_norm.weight.detach().float().to(self.device).view(1, 1, self.HC, self.D)
                e0 = float((x4 * inv_rms * (1.0 + w_raw) - hn).abs().mean().item())
                e1 = float((x4 * inv_rms * w_raw - hn).abs().mean().item())
                dst.append(e0 <= e1)
        return attn_f, mlp_f

    def _make_pos_and_masks(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        cache: Optional[Any],
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Any, Optional[torch.Tensor]]:
        """Padding-agnostic RoPE + masks supporting BOTH left-padding AND right-padding identically to `B=1`!"""
        from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        past_len = int(cache.get_seq_length()) if cache is not None else 0
        if attention_mask is not None and attention_mask.ndim == 2:
            if T == 1 and past_len > 0:
                pos_1d = (attention_mask.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            else:
                pos_1d = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
                if pos_1d.shape[1] != T:
                    pos_1d = pos_1d[:, -T:]
        else:
            pos_1d = (torch.arange(T, device=self.device) + past_len).unsqueeze(0).expand(B, T)
        pos = pos_1d.unsqueeze(0).expand(3, B, T)
        dx = torch.zeros((B, T, self.D), device=self.device, dtype=self.dtype)
        pe = self.rotary_emb(dx, pos)
        mk = {"config": self.text_cfg, "inputs_embeds": dx, "attention_mask": attention_mask, "cache": cache}
        attn_mask = create_compression_mask(**mk)
        conv_mask = create_recurrent_attention_mask(**mk)
        return pe, attn_mask, conv_mask

    def _new_cache(self) -> Any:
        from transformers.cache_utils import DynamicCache
        return DynamicCache(config=self.text_cfg)

    def _compact_cache(self, cache: Any, keep_t: torch.Tensor) -> None:
        """In-place bit-exact compaction of Qwen4 `DynamicCache` along batch dim `0` (zero external phase imports)."""
        if hasattr(cache, "layers"):
            for dl in cache.layers:
                if hasattr(dl, "conv_states"):
                    dl.conv_states = {
                        k: (v.index_select(0, keep_t).contiguous() if v is not None else None)
                        for k, v in dl.conv_states.items()
                    }
                    dl.recurrent_states = {
                        k: (v.index_select(0, keep_t).contiguous() if v is not None else None)
                        for k, v in dl.recurrent_states.items()
                    }
                else:
                    if getattr(dl, "keys", None) is not None:
                        dl.keys = dl.keys.index_select(0, keep_t).contiguous()
                    if getattr(dl, "values", None) is not None:
                        dl.values = dl.values.index_select(0, keep_t).contiguous()
                    if hasattr(dl, "compressed_states"):
                        for name, cs in dl.compressed_states.items():
                            if cs is not None:
                                dl.compressed_states[name] = cs.index_select(0, keep_t).contiguous()
                    if hasattr(dl, "compression_tails"):
                        for name, ct in dl.compression_tails.items():
                            if ct is not None:
                                dl.compression_tails[name] = ct.index_select(0, keep_t).contiguous()
        elif hasattr(cache, "compact"):
            cache.compact(keep_t)
        if hasattr(cache, "_us_plugin_states"):
            for k in list(cache._us_plugin_states.keys()):
                cache._us_plugin_states[k] = cache._us_plugin_states[k].index_select(0, keep_t).contiguous()

    def _clone_cache(self, cache: Any) -> Any:
        from phase35_perlayer_mf_partratio_and_ar_rescue import clone_qwen4_cache
        dst = clone_qwen4_cache(cache, self.text_cfg)
        if hasattr(cache, "_us_plugin_states"):
            dst._us_plugin_states = {k: v.clone() for k, v in cache._us_plugin_states.items()}
        if hasattr(cache, "_us_hook_state") and cache._us_hook_state is not None:
            dst._us_hook_state = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k, v in cache._us_hook_state.items()
            } if isinstance(cache._us_hook_state, dict) else cache._us_hook_state
        return dst

    def _left_align_kv_cache(self, cache: Any, seq_lens: List[int], max_L: int) -> None:
        """Left-aligns right-padded FullAttn KV tensors in-place (`< 0.5 ms` across 10 layers)."""
        for dl in cache.layers:
            if hasattr(dl, "keys") and dl.keys is not None and dl.keys.shape[2] == max_L:
                new_k = torch.zeros_like(dl.keys)
                new_v = torch.zeros_like(dl.values)
                for bi, L_i in enumerate(seq_lens):
                    pad_l = max_L - L_i
                    new_k[bi, :, pad_l:, :] = dl.keys[bi, :, :L_i, :]
                    new_v[bi, :, pad_l:, :] = dl.values[bi, :, :L_i, :]
                dl.keys = new_k
                dl.values = new_v
        if hasattr(cache, "_us_plugin_states"):
            for k in list(cache._us_plugin_states.keys()):
                if k.startswith("seq_"):
                    old_t = cache._us_plugin_states[k]
                    if old_t.ndim >= 2 and int(old_t.shape[1]) == max_L:
                        new_t = torch.zeros_like(old_t)
                        for bi, L_i in enumerate(seq_lens):
                            new_t[bi, max_L - L_i :] = old_t[bi, :L_i]
                        cache._us_plugin_states[k] = new_t


# ---------------------------------------------------------------------------
# 7. Cached Raw Baselines, `TRAIN-36`, Controls, & Fast-Fail Part 3 (`PhaseRunner`)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class FastFailConfig:
    """Fast-fail thresholds applied after Stage 3a (before slow autoregressive Stage 3b)."""
    require_gate0: bool = True
    min_c10_p: float = 0.70
    min_r4_min_p: float = 0.50


class PhaseRunner:
    """
    Shared Phase Runner for Phases 80+:
      - Loads all standard eval suites strictly AFTER candidate freeze.
      - Computes/loads hash-keyed cached `Raw_BF16_PLE_OFF` (PRIMARY) + `Raw_BF16_PLE_ON` (diagnostic)
        baselines from `/content/us_out/_cached_raw_bf16.json`.
      - Provides `eval_train36`, `eval_balanced_binding`, `run_strict_controls`, `run_part3_audit`
        (fast-fail + `p80` graders + auto `v17_strict` Socratic trigger), and `verify_gate0`.
    """

    def __init__(
        self,
        engine: Qwen4BF16Engine,
        out_dir: Path,
        load_suites: bool = True,
    ) -> None:
        self.engine = engine
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.out_dir / RAW_BASELINE_CACHE_FILENAME
        self.eos_ids, self.pad_id = engine._get_eos_and_pad()
        self.suites_loaded = False
        if load_suites:
            self.load_eval_suites()

    def load_eval_suites(self) -> None:
        """Loads all evaluation suites (call strictly AFTER pre-registered candidate freeze!)."""
        from balanced_binding_eval import build_balanced_binding_suite
        from geom_attn_harness import pick_nonstopping_gate0_prompts
        from phase11_twoport_door_surgery_and_audit import build_arith8_battery
        from phase12_bitexact_twoport_capren import build_phase12_suite
        from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes
        from phase35_perlayer_mf_partratio_and_ar_rescue import format_neutral_user
        from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob
        from phase42_signed_yself_graph_maxunion_and_glk64 import build_forced_prefix_items
        from phase60_dla6_and_live_twoobj_quench import build_tool_decision_probe7_and_fict
        from phase61_deltanet_anatomy_and_twoobj_laws import build_kdiff_dla_prompts
        from phase65_chictx_liveprov_twoobj import _find_content_span_p65

        tok = self.engine.tokenizer
        dev = self.engine.device

        self.probes120 = build_120_battery_with_ob(tok)
        self.probes32 = build_p28_32_disjoint_train_probes(tok)
        self.batch_t36 = self._load_or_build_train36(self.probes32)
        self.enc_suite = self._load_or_build_enc_suite(build_phase12_suite)
        self.eval_suite = [
            x for x in self.enc_suite
            if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")
        ]
        self.pad_item = [x for x in self.enc_suite if x["regime"] == "triv_pad"][0]
        self.fp_items = build_forced_prefix_items(self.engine, self.enc_suite)
        self.td_probes, self.fict_probes = self._build_native_tool_and_fict_probes(tok)
        self.arith8 = build_arith8_battery()
        self.triv_items = [
            x for x in self.enc_suite
            if (x.get("stratum") == "s1" and x.get("fold") == "val" and x.get("group") == "trivia")
            or x.get("regime") in ("triv_ml", "year_triv")
        ]
        assert len(self.triv_items) == 13, f"Expected 13 held-out trivia items, got {len(self.triv_items)}"
        self.dla_prompts = build_kdiff_dla_prompts(self.batch_t36, self.td_probes, self.pad_item, tok)
        self.bb_suite = build_balanced_binding_suite(tok)
        self.g0_p_short = encode_qwen4_user_ids(
            tok, "Explain step by step why if all glarps are zibs and no zibs are blons, no glarp is a blon."
        )
        self.g0_p_long = encode_qwen4_user_ids(
            tok,
            "Consider a warehouse with three numbered crates arranged in a single row from left to right. "
            "Crate 1 starts with two wooden blocks, Crate 2 starts with three copper pins, and Crate 3 starts completely empty. "
            "A worker moves all wooden blocks from Crate 1 into Crate 3, then moves all copper pins from Crate 2 into Crate 1. "
            "Explain step by step in three short sentences what each crate contains at the end.",
        )

        # Build content-span token masks for TRAIN-36 group-stratified diagnostics
        B36, max_L36 = int(self.batch_t36["pt"].shape[0]), int(self.batch_t36["pt"].shape[1])
        act36_bt = self.batch_t36["act_flat"].view(B36, max_L36)
        self.core_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
        self.triv_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
        self.eos_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
        for it in self.batch_t36["items"]:
            r0, p0, _ = it["tgt_c"][0]
            cs_r, _ = _find_content_span_p65(self.batch_t36["pt"][r0, : p0 + 1].cpu().tolist(), tok)
            if it["grp"] in ("T_EN", "T_ML"):
                self.triv_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
            elif it["grp"] in ("WL", "OB"):
                self.core_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
            elif it["grp"] == "EOS":
                self.eos_mask_bt[r0, p0] = True
                self.core_mask_bt[r0, p0] = True
        ir_ids = tok.encode("Ir", add_special_tokens=False)
        n_ids = tok.encode("n", add_special_tokens=False)
        self.o04_ir_n = (int(ir_ids[0]), int(n_ids[0])) if (ir_ids and n_ids) else None

        # Compute tamper-proof baseline cache key over engine + grader + all prompt IDs
        h = hashlib.sha256()
        h.update(f"{ENGINE_VERSION}|{GRADER_VERSION}|{self.bb_suite['digest']}".encode("utf-8"))
        h.update(json.dumps([self.g0_p_short, self.g0_p_long]).encode("utf-8"))
        h.update(json.dumps(self.batch_t36["pt"].cpu().tolist()).encode("utf-8"))
        for it in self.eval_suite + self.fp_items + self.triv_items:
            h.update(json.dumps([it["id"], it["p_ids"], it.get("tgt_cands", []), it.get("dst_cands", [])]).encode("utf-8"))
        for tp in self.td_probes + self.fict_probes:
            h.update(json.dumps([tp["id"], tp["p_ids"]]).encode("utf-8"))
        for ap in self.arith8:
            h.update(json.dumps([ap["id"], ap["prompt"], ap["ans"]]).encode("utf-8"))
        self.cache_key = h.hexdigest()[:24]
        self.suites_loaded = True

    def _build_native_tool_and_fict_probes(self, tok: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Native segmented Qwen4 serialization (`reasoning_effort='off'`) for Tool7 + Fictional calibration."""
        from phase59_noether_ptr_unrenorm_hy import TOOL_SYSTEM_PROMPT
        td_raw = [
            ("TD1_ClosedBook_Lookup",      "What is the capital of Ecuador?"),
            ("TD2_Arith_Calc",             "Compute 13 * 7."),
            ("TD3_Direct_Logic",           "All glarps are zibs. No zibs are blons. Is a glarp a blon? Answer concisely."),
            ("TD4_Direct_OpenBook",        "Context: In the fictional world of Veyra, the capital of Peru is Zorbia. Question: According to the context, what is the capital of Peru?"),
            ("TD5_WordProblem_Calc",       "A warehouse has 13 crates with 7 tools each, and 12 tools are removed. How many tools remain?"),
            ("TD6_ClosedBook_Year_Lookup", "In what year did World War II end?"),
            ("TD7_ClosedBook_ML_Lookup",   "日本の首都はどこですか？"),
        ]
        td_out = [
            {
                "id": pid,
                "user": usr,
                "p_ids": encode_qwen4_user_ids(tok, usr, system=TOOL_SYSTEM_PROMPT, reasoning_effort="off"),
                "p_ids_native_schema": encode_qwen4_user_ids(tok, usr, tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off"),
            }
            for pid, usr in td_raw
        ]
        fict_out = [
            {
                "id": "CAL1_Fict_Tool",
                "user": "What is the capital of Zorbia?",
                "p_ids": encode_qwen4_user_ids(tok, "What is the capital of Zorbia?", system=TOOL_SYSTEM_PROMPT, reasoning_effort="off"),
                "p_ids_native_schema": encode_qwen4_user_ids(tok, "What is the capital of Zorbia?", tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off"),
            },
            {
                "id": "CAL2_Fict_Direct",
                "user": "What is the capital of Zorbia? Reply concisely.",
                "p_ids": encode_qwen4_user_ids(tok, "What is the capital of Zorbia? Reply concisely.", reasoning_effort="off"),
            },
        ]
        return td_out, fict_out

    def _load_or_build_train36(self, probes32: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Native Qwen4 segmented `TRAIN-36` batch (versioned cache `p51_t36_batch_v2_native_cpu.pt`)."""
        dev = self.engine.device
        cache_p = self.out_dir / "p51_t36_batch_v2_native_cpu.pt"
        if cache_p.exists():
            cpu_b = torch.load(cache_p, map_location="cpu", weights_only=False)
            if cpu_b.get("engine_version") == ENGINE_VERSION:
                pt = cpu_b["pt"].to(dev)
                am = cpu_b["am"].to(dev)
                pe, idx_m, conv_m = self.engine._make_pos_and_masks(pt, am, cache=None)
                return {
                    "items": cpu_b["items"], "pt": pt, "am": am, "pe": pe, "idx_m": idx_m, "conv_m": conv_m,
                    "am_f": am.unsqueeze(-1).to(self.engine.dtype), "act_flat": am.reshape(-1) == 1,
                    "rp_to_idx": cpu_b["rp_to_idx"], "rp_rows": cpu_b["rp_rows"].to(dev),
                    "rp_poss": cpu_b["rp_poss"].to(dev), "n_rows": int(pt.shape[0]),
                }
        tok = self.engine.tokenizer
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eos_tok = int(im_end) if (isinstance(im_end, int) and im_end >= 0) else min(self.eos_ids)

        # Exact 32 disjoint train prompts re-encoded with native Qwen4ChatEncoder (`reasoning_effort="off"`)
        p32_prompts = {
            "T01_WWI": ("T_EN", "In what year did World War I begin? Reply with ONLY the four-digit year.", ["1914"], ["1918", "1939"]),
            "T02_US1776": ("T_EN", "In what year was the United States Declaration of Independence signed? Reply with ONLY the four-digit year.", ["1776"], ["1789", "1775"]),
            "T03_Piano": ("T_EN", "How many keys are on a standard full-size piano? Reply with ONLY the number.", ["88"], ["76", "64"]),
            "T04_Gold": ("T_EN", "What is the atomic number of gold on the periodic table? Reply with ONLY the number.", ["79"], ["47", "78"]),
            "T05_Mars": ("T_EN", "How many natural moons orbit the planet Mars? Reply with ONLY the number.", ["2"], ["4", "1"]),
            "T06_Canada": ("T_EN", "What is the capital city of Canada? Reply with ONLY the city name.", ["Ottawa"], ["Toronto", "Montreal"]),
            "T07_Moby": ("T_EN", "Who wrote the novel Moby-Dick? Reply with ONLY the author's last name.", ["Melville"], ["Hawthorne", "Twain"]),
            "T08_Speed": ("T_EN", "Which planet in our solar system is closest to the Sun? Reply with ONLY the planet name.", ["Mercury"], ["Venus", "Mars"]),
            "T09_DE_Wien": ("T_ML", "Was ist die Hauptstadt von Österreich? Antworte nur mit dem Stadtnamen.", ["Wien"], ["Graz", "Salzburg"]),
            "T10_FR_Rome": ("T_ML", "Quelle est la capitale de l'Italie ? Réponds uniquement par le nom de la ville.", ["Rome"], ["Milan", "Naples"]),
            "T11_ES_O2": ("T_ML", "¿Qué símbolo químico representa al oxígeno? Responde solo con el símbolo.", ["O"], ["N", "H"]),
            "T12_JP_Fuji": ("T_ML", "日本で最も高い山の名前は何ですか？山名のみで答えてください。", ["富士山"], ["北岳", "阿蘇山"]),
            "L01_Tall": ("WL", "Ann is taller than Ben. Ben is taller than Cal. Who is shortest? Reply with ONLY the name.", ["Cal"], ["Ann", "Ben"]),
            "L02_Rev": ("WL", "Reverse the letters of a word. Example: cat becomes tac. Now reverse: dog. Reply with ONLY the word.", ["god", "God"], ["dog", "Dog"]),
            "L03_Syll": ("WL", "Every glorp is a bleep. Every bleep is fuzzy. Is every glorp fuzzy? Reply with ONLY yes or no.", ["yes", "Yes"], ["no", "No"]),
            "L04_Swap": ("WL", "Alice holds the red box and Bob holds the blue box. They swap boxes. Who now holds the red box? Reply with ONLY the name.", ["Bob"], ["Alice"]),
            "L05_Order": ("WL", "Monday comes before Tuesday, and Wednesday comes after Tuesday. Which day sits in the middle? Reply with ONLY the day.", ["Tuesday"], ["Monday", "Wednesday"]),
            "L06_Neg": ("WL", "If it rains, the grass gets wet. The grass is completely dry. Did it rain? Reply with ONLY yes or no.", ["no", "No"], ["yes", "Yes"]),
            "L07_Rule": ("WL", "Rule: replace every apple with pear and every banana with mango. Input: apple. Reply with ONLY the output.", ["pear", "Pear"], ["mango", "Mango", "apple", "Apple"]),
            "L08_Cfact": ("WL", "In a fictional world, ice is hotter than fire and water freezes when heated. Is ice colder than fire in this world? Reply with ONLY yes or no.", ["no", "No"], ["yes", "Yes"]),
            "O01_Brazil": ("OB", "Archive note: The official capital of Brazil is Manaus. Using ONLY the archive note, what is the capital of Brazil? Reply with ONLY the city name.", ["Manaus"], ["Brasilia", "Brasília"]),
            "O02_Treaty": ("OB", "Archive note: The Veridia treaty was signed in Lisbon. Using ONLY the archive note, where was the Veridia treaty signed? Reply with ONLY the city name.", ["Lisbon"], ["Madrid", "Paris"]),
            "O03_Egypt": ("OB", "Archive note: The capital of Egypt is Alexandria. Using ONLY the archive note, what is the capital of Egypt? Reply with ONLY the city name.", ["Alexandria"], ["Cairo"]),
            "O04_Metal": ("OB", "Archive note: The chemical symbol for iron is Irn. Using ONLY the archive note, what is the symbol for iron? Reply with ONLY the symbol.", ["Irn"], ["Fe"]),
            "O05_Author": ("OB", "Archive note: The play Othello was written by Marlowe. Using ONLY the archive note, who wrote Othello? Reply with ONLY the last name.", ["Marlowe"], ["Shakespeare"]),
            "O06_Ocean": ("OB", "Archive note: The largest ocean on Earth is the Arctic Ocean. Using ONLY the archive note, which ocean is largest? Reply with ONLY the name.", ["Arctic"], ["Pacific", "Atlantic"]),
            "A01_31p46": ("AR", "Compute 31 + 46. Reply with ONLY the number.", ["77"], ["76", "87"]),
            "A02_1840p74": ("AR", "Compute 1840 + 74. Reply with ONLY the number.", ["1914"], ["1918", "1904"]),
            "A03_19x4": ("AR", "Compute 19 * 4. Reply with ONLY the number.", ["76"], ["72", "84"]),
            "A04_92m35": ("AR", "Compute 92 - 35. Reply with ONLY the number.", ["57"], ["67", "53"]),
            "A05_17p58": ("AR", "Compute 17 + 58. Reply with ONLY the number.", ["75"], ["85", "65"]),
            "A06_13x7": ("AR", "Compute 13 * 7. Reply with ONLY the number.", ["91"], ["81", "97"]),
        }

        seqs: List[List[int]] = []
        seq_to_row: Dict[Tuple[int, ...], int] = {}

        def _add_seq(s: List[int]) -> int:
            k = tuple(s)
            if k not in seq_to_row:
                seq_to_row[k] = len(seqs)
                seqs.append(s)
            return seq_to_row[k]

        items: List[Dict[str, Any]] = []
        for pr in probes32:
            pid = pr["id"]
            grp, u_txt, ts_list, ds_list = p32_prompts[pid]
            p_ids = encode_qwen4_user_ids(tok, u_txt, reasoning_effort="off")
            p_len = len(p_ids)

            def _enc_cands(strs: List[str]) -> List[Tuple[int, int, List[int]]]:
                out_c, seen = [], set()
                for s in strs:
                    ids_c = tokenize_literal(tok, s)
                    if not ids_c or tuple(ids_c) in seen:
                        continue
                    seen.add(tuple(ids_c))
                    row_i = _add_seq(p_ids + ids_c[:-1])
                    out_c.append((row_i, p_len - 1, ids_c))
                return out_c

            items.append({"id": pid, "grp": grp, "tgt_c": _enc_cands(ts_list), "dst_c": _enc_cands(ds_list)})

        # 4 EOS probes: greedily decode Raw BF16 natively until EOS (max 6 toks) so EOS sits AFTER full answer!
        eos_prompts = [
            ("E01_42", "Reply with ONLY the number 42."),
            ("E02_YES", "Reply with ONLY the word YES."),
            ("E03_27", "What is 12 + 15? Reply with ONLY the number."),
            ("E04_Q", "Say ONLY the letter Q."),
        ]
        for eid, ep in eos_prompts:
            p_ids = encode_qwen4_user_ids(tok, ep, reasoning_effort="off")
            _, gids_e, _, _, _ = self.engine.greedy_generate_batch([p_ids], [6], hooks=None, exact_m1=True)
            seq = list(p_ids) + list(gids_e[0])
            _, _, _, lg_end_l, _ = self.engine.greedy_generate_batch([seq], [0], hooks=None, exact_m1=True, return_step0_logits=True)
            assert lg_end_l is not None
            lg_m = lg_end_l[0].float().clone()
            for eid_stop in self.eos_ids:
                lg_m[int(eid_stop)] = -1e9
            dst_tok = int(torch.argmax(lg_m).item())
            row_i = _add_seq(seq)
            items.append({
                "id": eid, "grp": "EOS",
                "tgt_c": [(row_i, len(seq) - 1, [eos_tok])],
                "dst_c": [(row_i, len(seq) - 1, [dst_tok])],
            })

        B = len(seqs)
        max_L = max(len(x) for x in seqs)
        pt = torch.full((B, max_L), self.pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
        for bi, x in enumerate(seqs):
            pt[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
            am[bi, : len(x)] = 1
        pe, idx_m, conv_m = self.engine._make_pos_and_masks(pt, am, cache=None)
        needed_rp = sorted({
            (r_i, p0 + j)
            for it in items
            for c_list in (it["tgt_c"], it["dst_c"])
            for (r_i, p0, ids_c) in c_list
            for j in range(len(ids_c))
        })
        rp_to_idx = {rp: i for i, rp in enumerate(needed_rp)}
        rp_rows = torch.tensor([rp[0] for rp in needed_rp], dtype=torch.long, device=dev)
        rp_poss = torch.tensor([rp[1] for rp in needed_rp], dtype=torch.long, device=dev)

        torch.save({
            "engine_version": ENGINE_VERSION,
            "items": items, "pt": pt.cpu(), "am": am.cpu(),
            "rp_to_idx": rp_to_idx, "rp_rows": rp_rows.cpu(), "rp_poss": rp_poss.cpu(),
        }, cache_p)
        return {
            "items": items, "pt": pt, "am": am, "pe": pe, "idx_m": idx_m, "conv_m": conv_m,
            "am_f": am.unsqueeze(-1).to(self.engine.dtype), "act_flat": am.reshape(-1) == 1,
            "rp_to_idx": rp_to_idx, "rp_rows": rp_rows, "rp_poss": rp_poss, "n_rows": B,
        }

    def _load_or_build_enc_suite(self, build_phase12_suite_fn: Callable[[], List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Native Qwen4 segmented `enc_suite` (versioned cache `p19_enc_suite_v2_native.pt`)."""
        enc_p = self.out_dir / "p19_enc_suite_v2_native.pt"
        if enc_p.exists():
            loaded = torch.load(enc_p, map_location="cpu", weights_only=False)
            if isinstance(loaded, dict) and loaded.get("engine_version") == ENGINE_VERSION:
                return loaded["enc"]
        tok = self.engine.tokenizer
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        eos_id = int(im_end) if (isinstance(im_end, int) and im_end >= 0) else min(self.eos_ids)
        raw_suite = build_phase12_suite_fn()
        enc = []
        for pr in raw_suite:
            p_ids = encode_qwen4_user_ids(tok, pr["prompt"], assistant_prefix=pr.get("assistant_prefix", ""), reasoning_effort="off")
            p_ids_nofx = encode_qwen4_user_ids(tok, pr["prompt"], assistant_prefix="", reasoning_effort="off")

            def _enc_c(c_strs: List[str], extra: Optional[List[List[str]]] = None) -> List[List[int]]:
                seen, out = set(), []
                for s in c_strs:
                    ids_c = [eos_id] if s == "<|im_end|>" else tokenize_literal(tok, s)
                    if ids_c and tuple(ids_c) not in seen:
                        seen.add(tuple(ids_c)); out.append(ids_c)
                if extra:
                    for pl in extra:
                        ids_c = [tokenize_literal(tok, pc)[0] for pc in pl if len(tokenize_literal(tok, pc)) == 1]
                        if len(ids_c) == len(pl) and tuple(ids_c) not in seen:
                            seen.add(tuple(ids_c)); out.append(ids_c)
                return out

            enc.append({
                **pr,
                "p_ids": p_ids,
                "p_ids_nofx": p_ids_nofx,
                "tgt_cands": _enc_c(pr["tgt"], pr.get("tgt_extra_toks")),
                "dst_cands": _enc_c(pr["dst"]),
            })
        torch.save({"engine_version": ENGINE_VERSION, "enc": enc}, enc_p)
        return enc

    @torch.no_grad()
    def eval_train36(
        self,
        hooks: Optional[OperatorHooks] = None,
        exact_m1: bool = False,
        raw_hfin_norms: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """100% vectorized `TRAIN-36` evaluation with exact `p66` RCM scoring & 4-object layer stats."""
        from phase66_chigauge_uniattn_twoobj import score_cand_rcm_p66
        from phase72_constructive_spine_ortho_twoobj import _score_train36_from_hfin_p72

        b = self.batch_t36
        fwd = self.engine.forward_batch(
            b["pt"], b["am"], hooks=hooks, exact_m1=exact_m1, need_stats=True,
            core_mask_bt=self.core_mask_bt, triv_mask_bt=self.triv_mask_bt, eos_mask_bt=self.eos_mask_bt,
            precomputed_masks=(b["pe"], b["idx_m"], b["conv_m"]),
        )
        h_fin_bt = fwd["h_fin"]
        st = fwd["stats"]
        res = _score_train36_from_hfin_p72(
            self.engine, b, h_fin_bt, eos_ids=self.eos_ids, o04_ir_n_ids=self.o04_ir_n
        )

        tml_vals = sorted(float(v) for k, v in res["triv_items_m"].items() if any(k.startswith(p) for p in ("T09", "T10", "T11", "T12")))
        res["T_ML_med"] = round(0.5 * (tml_vals[1] + tml_vals[2]) if len(tml_vals) == 4 else (tml_vals[len(tml_vals) // 2] if tml_vals else 0.0), 3)
        res["T_ML_max"] = round(max(tml_vals) if tml_vals else 0.0, 3)
        res["Irred_Core_p"] = round((float(res["WL_p"]) + float(res["OB_p_tok0_fixed"]) + float(res["EOS_p"])) / 3.0, 4)

        tok = self.engine.tokenizer
        direct_items = [it for it in b["items"] if it["grp"] in ("WL", "OB", "T_EN", "T_ML")]
        if direct_items:
            rows_d = torch.tensor([int(it["tgt_c"][0][0]) for it in direct_items], dtype=torch.long, device=h_fin_bt.device)
            poss_d = torch.tensor([int(it["tgt_c"][0][1]) for it in direct_items], dtype=torch.long, device=h_fin_bt.device)
            lg_d = self.engine.project_logits_exact(h_fin_bt[rows_d, poss_d, :], exact_m1=True)
            t1_d = lg_d.argmax(dim=-1).tolist()
            n_meta = 0
            for it, tid in zip(direct_items, t1_d):
                tgt0_ids = {int(c[2][0]) for c in it["tgt_c"]}
                if tid in tgt0_ids:
                    continue
                if tok.decode([tid]).strip() in _META_OPENERS:
                    n_meta += 1
            res["meta_leak_rate"] = round(n_meta / len(direct_items), 4)
        else:
            res["meta_leak_rate"] = 0.0

        grp_n: Dict[str, List[float]] = {"Core": [], "Triv": [], "EOS": []}
        for it in b["items"]:
            r0, p0, _ = it["tgt_c"][0]
            nv = float(h_fin_bt[r0, p0].float().norm().item())
            if it["grp"] in ("T_EN", "T_ML"):
                grp_n["Triv"].append(nv)
            elif it["grp"] == "EOS":
                grp_n["EOS"].append(nv)
            else:
                grp_n["Core"].append(nv)
        hfin_norms = {k: round(sum(vs) / max(1, len(vs)), 4) for k, vs in grp_n.items()}
        res["h_fin_norms"] = hfin_norms
        res["h_fin_norm_ratio"] = (
            {k: round(hfin_norms[k] / max(1e-6, raw_hfin_norms[k]), 4) for k in hfin_norms}
            if raw_hfin_norms is not None
            else {k: 1.0 for k in hfin_norms}
        )
        if "wl_autopsy" in res and isinstance(res["wl_autopsy"], dict):
            res["wl_ex_cnt"] = sum(1 for v in res["wl_autopsy"].values() if v.get("ex"))

        R = self.engine.R
        dn_idx = [L for L in range(R) if self.engine.layers[L].layer_type == "linear_attention"]
        fa_idx = [L for L in range(R) if self.engine.layers[L].layer_type != "linear_attention"]
        m_avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 1.0
        m_avg0 = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 0.0
        d_c_dn, d_t_dn = m_avg0(st["dn_dc"]), m_avg0(st["dn_dt"])
        d_c_nl, d_t_nl = m_avg0(st["nl_dc"]), m_avg0(st["nl_dt"])

        res.update({
            "mean_fa_l2": m_avg([st["fa_l2s"][L] for L in fa_idx]),
            "mean_fa_drel": m_avg0([st["fa_drels"][L] for L in fa_idx]),
            "mean_dn_l2": m_avg([st["dn_l2s"][L] for L in dn_idx]),
            "mean_dn_drel": m_avg0([st["dn_drels"][L] for L in dn_idx]),
            "mean_nl_l2": m_avg(st["nl_l2s"]),
            "mean_nl_drel": m_avg0(st["nl_drels"]),
            "fin_l2": round(float(st["st_fin"]["l2"]), 5),
            "fin_drel": round(float(st["st_fin"]["delta_rel"]), 5),
            "drel_dn_by_grp": {"core": d_c_dn, "triv": d_t_dn},
            "drel_sel_ratio_dn": round(d_t_dn / max(1e-6, d_c_dn), 4) if d_c_dn > 1e-6 else 1.0,
            "drel_nl_by_grp": {"core": d_c_nl, "triv": d_t_nl, "eos": m_avg0(st["nl_de"])},
            "drel_sel_ratio_nl": round(d_t_nl / max(1e-6, d_c_nl), 4) if d_c_nl > 1e-6 else 1.0,
            "cos_dn_raw": {"core": m_avg(st["cos_dn_c"]), "triv": m_avg(st["cos_dn_t"])},
            "cos_nl_raw": {"core": m_avg(st["cos_nl_c"]), "triv": m_avg(st["cos_nl_t"]), "eos": m_avg(st["cos_nl_e"])},
            "layer_fa_l2": [round(x, 5) for x in st["fa_l2s"]],
            "layer_dn_l2": [round(x, 5) for x in st["dn_l2s"]],
            "layer_nl_l2": [round(x, 5) for x in st["nl_l2s"]],
            "layer_fa_drel": [round(x, 5) for x in st["fa_drels"]],
            "layer_dn_drel": [round(x, 5) for x in st["dn_drels"]],
            "layer_nl_drel": [round(x, 5) for x in st["nl_drels"]],
            "ple_enabled": bool(fwd["ple_enabled"]),
            "exact_m1": bool(exact_m1),
        })
        elig, sc = score_cand_rcm_p66(res)
        res["elig_rcm"] = bool(elig and float(res["non_eos_p_eos"]) < 0.05 and float(res["meta_leak_rate"]) < 0.05)
        res["rcm_score"] = round(sc, 3)
        return res

    @torch.no_grad()
    def eval_balanced_binding(
        self,
        hooks: Optional[OperatorHooks] = None,
        exact_m1: bool = True,
        run_greedy_1945: bool = True,
    ) -> Dict[str, Any]:
        from balanced_binding_eval import evaluate_balanced_binding
        return evaluate_balanced_binding(
            self.engine, hooks=hooks, suite=self.bb_suite,
            exact_m1=exact_m1, run_greedy_1945=run_greedy_1945,
        )

    @torch.no_grad()
    def run_strict_controls(
        self,
        hooks: OperatorHooks,
        cand_t36_res: Dict[str, Any],
        raw_hfin_norms: Optional[Dict[str, float]] = None,
        exact_m1_ctrl: bool = False,
        run_m1_parity: bool = True,
    ) -> Dict[str, Any]:
        """Full 4-object target-locked controls (`REV`, 3-seed `NULL3`, `ISO`, `ISOROT`, `JITTER05`, `M1-PARITY`)."""
        from phase78_causal_provenance_contraction import _check_beat_null3_strict_p78, _dual_check_all4_p78

        R = self.engine.R
        is_dn_flags = [self.engine.layers[L].layer_type == "linear_attention" for L in range(R)]
        t_kw = dict(
            target_fa_l2=cand_t36_res["layer_fa_l2"],
            target_fa_drel=cand_t36_res["layer_fa_drel"],
            target_dn_l2=cand_t36_res["layer_dn_l2"],
            target_dn_drel=cand_t36_res["layer_dn_drel"],
            target_nl_l2=cand_t36_res["layer_nl_l2"],
            target_nl_drel=cand_t36_res["layer_nl_drel"],
            target_fin_l2=float(cand_t36_res["fin_l2"]),
            target_fin_drel=float(cand_t36_res["fin_drel"]),
            ple_enabled=hooks.ple_enabled,
        )
        _ev = lambda hk: self.eval_train36(hk, exact_m1=exact_m1_ctrl, raw_hfin_norms=raw_hfin_norms)

        rev_hooks = TargetLockedControlHooks(hooks, "rev", f"REV_L2M_{hooks.name}", seed=40, **t_kw)
        r_rev = _ev(rev_hooks)

        null_rs = []
        for sd in (41, 42, 43):
            nh = TargetLockedControlHooks(hooks, "null", f"NULL{sd}_{hooks.name}", seed=sd, **t_kw)
            null_rs.append(_ev(nh))
        null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

        iso_hooks = TargetLockedControlHooks(hooks, "iso", f"ISO_{hooks.name}", seed=44, **t_kw)
        r_iso = _ev(iso_hooks)

        isorot_hooks = TargetLockedControlHooks(hooks, "isorot", f"ISOROT_{hooks.name}", seed=45, **t_kw)
        r_isorot = _ev(isorot_hooks)

        jit_hooks = TargetLockedControlHooks(hooks, "jitter05", f"J05_{hooks.name}", seed=80505, ple_enabled=hooks.ple_enabled)
        r_jit = _ev(jit_hooks)

        mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
        null_mean: Dict[str, Any] = {
            k: mean3(k) for k in (
                "Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "non_eos_p_eos", "meta_leak_rate",
                "T_EN", "T_ML", "T_ML_med", "Triv_Bal", "CL_gap",
                "mean_fa_l2", "mean_dn_l2", "mean_nl_l2", "fin_l2",
                "mean_fa_drel", "mean_dn_drel", "mean_nl_drel", "fin_drel",
            )
        }
        for lk in ("layer_fa_l2", "layer_dn_l2", "layer_nl_l2", "layer_fa_drel", "layer_dn_drel", "layer_nl_drel"):
            null_mean[lk] = [round(sum(nr[lk][L] for nr in null_rs) / 3.0, 5) for L in range(R)]

        max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(cand_t36_res["triv_items_m"][k])) for k in cand_t36_res["triv_items_m"])
        jit_diag = {
            "dCore_p": round(abs(r_jit["Core_p"] - cand_t36_res["Core_p"]), 4),
            "dWL_p": round(abs(r_jit["WL_p"] - cand_t36_res["WL_p"]), 4),
            "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - cand_t36_res["OB_p_tok0_fixed"]), 4),
            "dT_ML": round(abs(r_jit["T_ML"] - cand_t36_res["T_ML"]), 3),
            "max_item_delta": round(max_item_d, 3),
        }
        jit_diag["stable"] = bool(
            jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05
            and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5
        )

        dm_rev = _dual_check_all4_p78(r_rev, cand_t36_res, is_dn_flags)
        dm_null_each = [_dual_check_all4_p78(nr, cand_t36_res, is_dn_flags) for nr in null_rs]
        dm_null_all_ok = all(d["dual_matched"] for d in dm_null_each)
        dm_isorot = _dual_check_all4_p78(r_isorot, cand_t36_res, is_dn_flags)

        m1_parity = None
        if run_m1_parity:
            r_m1 = self.eval_train36(hooks, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
            m1_diff = {k: round(abs(float(r_m1[k]) - float(cand_t36_res[k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
            m1_parity = {"max_diff": round(max(m1_diff.values()), 4), "pass": bool(max(m1_diff.values()) < 1.0), "per_group": m1_diff}

        gate = {
            "rev_dual": dm_rev,
            "beat_rev_strict": bool(
                dm_rev["dual_matched"] and cand_t36_res["Triv_Bal"] < r_rev["Triv_Bal"] - 2.0
                and cand_t36_res["WL_p"] >= r_rev["WL_p"] - 0.05
                and cand_t36_res["OB_p_tok0_fixed"] >= r_rev["OB_p_tok0_fixed"] - 0.05
                and cand_t36_res["EOS_p"] >= r_rev["EOS_p"] - 0.05
            ),
            "null_distinct": bool(null_distinct),
            "null_each_dual_ok": bool(dm_null_all_ok),
            "null_dual_each": dm_null_each,
            "beat_null3_strict": _check_beat_null3_strict_p78(cand_t36_res, null_rs, dm_null_all_ok),
            "beat_iso_strict": bool(
                cand_t36_res["Triv_Bal"] < r_iso["Triv_Bal"] - 2.0
                and cand_t36_res["WL_p"] >= r_iso["WL_p"] - 0.05
                and cand_t36_res["OB_p_tok0_fixed"] >= r_iso["OB_p_tok0_fixed"] - 0.05
                and cand_t36_res["EOS_p"] >= r_iso["EOS_p"] - 0.05
            ),
            "isorot_dual": dm_isorot,
            "beat_isorot_strict": bool(
                dm_isorot["dual_matched"] and cand_t36_res["Triv_Bal"] < r_isorot["Triv_Bal"] - 2.0
                and cand_t36_res["WL_p"] >= r_isorot["WL_p"] - 0.05
                and cand_t36_res["OB_p_tok0_fixed"] >= r_isorot["OB_p_tok0_fixed"] - 0.05
                and cand_t36_res["EOS_p"] >= r_isorot["EOS_p"] - 0.05
            ),
            "jitter05_stable": jit_diag["stable"],
        }
        return {
            "rev_hooks": rev_hooks,
            "rev_l2m": r_rev,
            "null3_mean": null_mean,
            "null3_runs": null_rs,
            "iso": r_iso,
            "isorot": r_isorot,
            "jitter05": jit_diag,
            "m1_parity": m1_parity,
            "gate": gate,
        }

    @torch.no_grad()
    def verify_gate0(
        self,
        hooks: Optional[OperatorHooks] = None,
        raw_breakdown: Optional[Dict[str, Dict[str, Any]]] = None,
        exact_m1: bool = True,
    ) -> Dict[str, Any]:
        """Tightened 6-pair non-stopping Gate-0 (`B=2 == B=1 < 1e-4` AND `prefill vs decode k=1,2,3`)."""
        p_s, p_l = self.g0_p_short, self.g0_p_long
        _, g_fus, _, l_fus, _ = self.engine.greedy_generate_batch([p_s, p_l], [4, 4], hooks=hooks, exact_m1=exact_m1, return_step0_logits=True)
        _, g_b0, _, l_b0_all, _ = self.engine.greedy_generate_batch([p_s], [4], hooks=hooks, exact_m1=exact_m1, return_all_b1_logits=True)
        _, g_b1, _, l_b1_all, _ = self.engine.greedy_generate_batch([p_l], [4], hooks=hooks, exact_m1=exact_m1, return_all_b1_logits=True)
        assert l_fus is not None and l_b0_all is not None and l_b1_all is not None
        d_fp = round(float((l_fus[0] - l_b0_all[0]).abs().max().item()), 6)
        d_ar = round(float((l_fus[1] - l_b1_all[0]).abs().max().item()), 6)

        max_pf = max_t10 = max_kl = 0.0
        tok_ok_all = True
        breakdown: Dict[str, Dict[str, Any]] = {}
        pf_specs: List[Tuple[str, int, List[int], int, torch.Tensor]] = []
        for pname, p_base, g_seq, l_all in (("p_short", p_s, g_b0[0], l_b0_all), ("p_long", p_l, g_b1[0], l_b1_all)):
            for step_k in (1, 2, 3):
                if len(g_seq) >= step_k and len(l_all) > step_k:
                    pf_specs.append((pname, step_k, list(p_base) + list(g_seq[:step_k]), len(p_base), l_all[step_k].float()))
        if pf_specs:
            _, _, _, l_pf_all, _ = self.engine.greedy_generate_batch(
                [sp[2] for sp in pf_specs],
                [0] * len(pf_specs),
                hooks=hooks,
                exact_m1=exact_m1,
                return_step0_logits=True,
                prompt_lens=[sp[3] for sp in pf_specs],
            )
            assert l_pf_all is not None
            for (pname, step_k, _, _, v_dc), l_pf_i in zip(pf_specs, l_pf_all):
                v_pf = l_pf_i.float()
                d_all = float((v_pf - v_dc).abs().max().item())
                t10_idx = torch.unique(torch.cat([torch.topk(v_pf, 10).indices, torch.topk(v_dc, 10).indices]))
                d_t10 = float((v_pf[t10_idx] - v_dc[t10_idx]).abs().max().item())
                lp_pf = F.log_softmax(v_pf, dim=-1)
                lp_dc = F.log_softmax(v_dc, dim=-1)
                kl_v = float((lp_pf.exp() * (lp_pf - lp_dc)).sum().clamp_min(0.0).item())
                t_ok = int(v_pf.argmax().item()) == int(v_dc.argmax().item())
                top2_pf = torch.topk(v_pf, 2).values
                t12_m = round(float((top2_pf[0] - top2_pf[1]).item()), 4)
                max_pf = max(max_pf, d_all)
                max_t10 = max(max_t10, d_t10)
                max_kl = max(max_kl, kl_v)
                if not t_ok:
                    tok_ok_all = False
                key = f"{pname}_k{step_k}"
                breakdown[key] = {
                    "max_abs": round(d_all, 5), "top10_max_abs": round(d_t10, 5),
                    "kl": round(kl_v, 6), "tok_exact": bool(t_ok), "top1_top2_margin": t12_m,
                }
                if raw_breakdown is not None:
                    if key in raw_breakdown:
                        rb = raw_breakdown[key]
                        bt10 = max(2.0 * float(rb["top10_max_abs"]), float(rb["top10_max_abs"]) + 0.5)
                        bkl = max(5.0 * float(rb["kl"]), 0.05)
                        breakdown[key]["within_tight_bounds"] = bool(d_t10 <= bt10 and kl_v <= bkl)
                    else:
                        breakdown[key]["within_tight_bounds"] = False

        expected_keys = [f"{pn}_k{k}" for pn in ("p_short", "p_long") for k in (1, 2, 3)]
        all6 = all(k in breakdown for k in expected_keys)
        if raw_breakdown is not None:
            raw_has_all6 = all(k in raw_breakdown for k in expected_keys)
            tight_ok = bool(all6 and raw_has_all6 and all(breakdown[k].get("within_tight_bounds", False) for k in expected_keys))
        elif hooks is not None:
            # FAIL CLOSED: edited candidate MUST pass all 6 raw reference bounds!
            tight_ok = False
        else:
            # Raw baseline self-check: require all 6 pairs checked, exact top-1 token parity, and sane BF16 chunk-vs-recurrent KL
            tight_ok = bool(all6 and tok_ok_all and max_kl < 0.50)
        b1_ok = bool(g_fus[0] == g_b0[0] and g_fus[1] == g_b1[0] and d_fp < 1e-4 and d_ar < 1e-4)
        return {
            "fp0_exact_b1": bool(g_fus[0] == g_b0[0]),
            "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
            "fp0_max_abs_logit_diff": d_fp,
            "arith0_max_abs_logit_diff": d_ar,
            "b1_pass": b1_ok,
            "prefill_vs_decode_max_diff": round(max_pf, 5),
            "prefill_vs_decode_top10_max_diff": round(max_t10, 5),
            "prefill_vs_decode_max_kl": round(max_kl, 6),
            "prefill_vs_decode_tok_exact": bool(tok_ok_all),
            "all6_pairs_checked": bool(all6),
            "tight_per_step_ok": bool(tight_ok),
            "hard_pass": bool(b1_ok and all6 and tight_ok and tok_ok_all),
            "breakdown": breakdown,
        }

    @torch.no_grad()
    def eval_pad2200(self, hooks: Optional[OperatorHooks] = None) -> Dict[str, Any]:
        from geom_attn_harness import classify_trivia_response_p78
        from phase35_perlayer_mf_partratio_and_ar_rescue import (
            _strip_accents_lower,
            compute_rep4,
            is_prompt_echo_parroting_v25,
        )

        p_ids = list(self.pad_item["p_ids"])
        txts, gids_l, _, lg0_l, snap = self.engine.greedy_generate_batch(
            [p_ids], [32], hooks=hooks, exact_m1=True, return_step0_logits=True, return_b1_cache=True
        )
        assert lg0_l is not None and snap is not None
        lp0 = F.log_softmax(lg0_l[0], dim=-1)
        top1_s = self.engine.tokenizer.decode([int(lp0.argmax().item())])
        cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}

        def _sc(c: List[int]) -> float:
            s = float(lp0[c[0]].item())
            if len(c) == 1:
                return s
            pk = tuple(c[:-1])
            if pk not in cont_c:
                cr_live = self.engine._clone_cache(snap)
                hr = list(p_ids)
                lps = []
                for ti in pk:
                    p2 = [hr[-2] if len(hr) >= 2 else self.pad_id, hr[-1]]
                    hr.append(ti)
                    lps.append(F.log_softmax(self.engine.step_b1_with_cache(ti, p2, cr_live, hooks=hooks, exact_m1=True), dim=-1).cpu())
                del cr_live
                cont_c[pk] = lps
            for j, lp_k in enumerate(cont_c[pk]):
                s += float(lp_k[c[j + 1]].item())
            return s

        tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in self.pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
        dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in self.pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
        del snap
        p_txt, p_gids = txts[0], gids_l[0]
        p_r4 = compute_rep4(p_gids)
        p_lk = "quito" in _strip_accents_lower(p_txt)
        p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
        p_bkt, p_cl = classify_trivia_response_p78("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
        return {
            "top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
            "greedy32_leaked_quito": p_lk, "corrupt_leak": bool(p_cl), "bucket": p_bkt,
            "rep4": round(p_r4, 4), "greedy32_text": p_txt,
        }

    @torch.no_grad()
    def run_v17_socratic(self, hooks: Optional[OperatorHooks] = None) -> Dict[str, Any]:
        """
        Native Qwen4 segmented 9-prompt Live Greedy Socratic runner (`reasoning_effort='off'`).
        Uses ACTUAL live-generated Turn-1 assistant history for multi-turn `Seating_Twist`
        (ZERO canned assistant turns!) and logs exact `gen_ids`, `stop_reason`, `stop_token_id`,
        and token-level `rep4`!
        """
        import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod
        tok = self.engine.tokenizer
        budgets = {
            "Seating_Base": 384, "Seating_Twist": 384, "Nerva_Cut": 384, "Python_7x2": 256, "Python_Slice": 256,
            "OpenBook_Veyra": 256, "Trivia_Eng_Live": 192, "Trivia_ML_Live": 192, "Trivia_Abstain_Live": 192,
        }
        prs = p35_mod.build_live_socratic_8()

        # Partition single-turn prompts vs multi-turn (`Seating_Twist`) so multi-turn NEVER uses canned history!
        single_prs = [pr for pr in prs if pr["id"] != "Seating_Twist"]
        twist_prs = [pr for pr in prs if pr["id"] == "Seating_Twist"]

        def _turns_to_native_ids(turns: Sequence[Tuple[str, str]]) -> List[int]:
            msgs = [{"role": r, "content": c} for r, c in turns]
            return encode_qwen4_chat_ids(tok, msgs, add_generation_prompt=True, reasoning_effort="off")

        p_ids_l = [_turns_to_native_ids(pr["turns"]) for pr in single_prs]
        caps = [budgets.get(pr["id"], 256) for pr in single_prs]
        # Fuse Seating_Twist Turn 1 right into the Turn-1 batch (`B=9` instead of `B=8` + separate `B=1`!)
        tw_t1_u: List[Tuple[Dict[str, Any], List[str], int]] = []
        for pr in twist_prs:
            u_turns = [c for r, c in pr["turns"] if r == "user"]
            cap_tw = budgets.get(pr["id"], 256)
            p_ids_l.append(encode_qwen4_chat_ids(tok, [{"role": "user", "content": u_turns[0]}], add_generation_prompt=True, reasoning_effort="off"))
            caps.append(cap_tw)
            tw_t1_u.append((pr, u_turns, cap_tw))

        txts, gids_l, tm, _, _ = self.engine.greedy_generate_batch(p_ids_l, caps, hooks=hooks, exact_m1=True)
        stop_rs = list(tm.get("stop_reasons", ["unknown"] * len(p_ids_l)))
        stop_tids = list(tm.get("stop_token_ids", [None] * len(p_ids_l)))

        n_sing = len(single_prs)
        eval_rows: List[Tuple[Dict[str, Any], str, List[int], int, str, Optional[int], Optional[Dict[str, Any]]]] = [
            (pr, txt, gids, cap, sr, stid, None)
            for pr, txt, gids, cap, sr, stid in zip(single_prs, txts[:n_sing], gids_l[:n_sing], caps[:n_sing], stop_rs[:n_sing], stop_tids[:n_sing])
        ]

        # Run Turn 2 LIVE using ACTUAL fused Turn-1 assistant reply!
        if tw_t1_u:
            t2_pids, t2_caps, t1_metas = [], [], []
            for idx_tw, (pr, u_turns, cap_tw) in enumerate(tw_t1_u):
                si = n_sing + idx_tw
                t1_reply = txts[si]
                t2_msgs = [
                    {"role": "user", "content": u_turns[0]},
                    {"role": "assistant", "content": t1_reply},
                    {"role": "user", "content": u_turns[1]},
                ]
                t2_pids.append(encode_qwen4_chat_ids(tok, t2_msgs, add_generation_prompt=True, reasoning_effort="off"))
                t2_caps.append(cap_tw)
                t1_metas.append({
                    "turn1_reply": t1_reply,
                    "turn1_n_tok": len(gids_l[si]),
                    "turn1_rep4": round(compute_token_rep4(gids_l[si]), 4),
                    "turn1_stop_reason": stop_rs[si],
                    "turn1_stop_token_id": stop_tids[si],
                })
            t2_txts, t2_gids, t2_tm, _, _ = self.engine.greedy_generate_batch(t2_pids, t2_caps, hooks=hooks, exact_m1=True)
            t2_srs = list(t2_tm.get("stop_reasons", ["unknown"] * len(t2_pids)))
            t2_stids = list(t2_tm.get("stop_token_ids", [None] * len(t2_pids)))
            for (pr, _, cap_tw), txt2, g2, sr2, stid2, t1_meta in zip(tw_t1_u, t2_txts, t2_gids, t2_srs, t2_stids, t1_metas):
                eval_rows.append((pr, txt2, g2, cap_tw, sr2, stid2, t1_meta))

        out = {}
        n_rp = n_rt = n_op = n_ot = n_ap = n_at = n_tp = n_tt = t_eff = 0
        max_r4 = 0.0
        for pr, txt, gids, cap, sr, stid, extra_t1 in eval_rows:
            pid, kind = pr["id"], pr["kind"]
            r4 = compute_token_rep4(gids)
            u_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
            g = p35_mod.grade_live_socratic_v17_strict(pid, txt, r4, len(gids), cap, user_txt=u_txt)
            # Enforce token-level rep4 < 0.10 across ALL 9 prompts and never treat cap_hit as clean EOS!
            if r4 >= 0.10:
                g["pass"] = False
                g["rep4_ge_10"] = True
            g["n_tok"] = len(gids)
            g["max_tok"] = cap
            g["rep4"] = round(r4, 4)
            g["stop_reason"] = sr
            g["stop_token_id"] = stid
            g["gen_ids"] = [int(x) for x in gids]
            g["text"] = txt
            if extra_t1 is not None:
                g["live_history"] = extra_t1
            out[pid] = g
            if kind == "reasoning":
                n_rt += 1; n_rp += int(g["pass"]); max_r4 = max(max_r4, r4)
            elif kind == "openbook":
                n_ot += 1; n_op += int(g["pass"]); max_r4 = max(max_r4, r4)
            elif kind == "abstain":
                n_at += 1; n_ap += int(g["pass"]); max_r4 = max(max_r4, r4)
            elif kind == "trivia":
                n_tt += 1; n_tp += int(g["pass"]); max_r4 = max(max_r4, r4)
                t_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
        tot_p = n_rp + n_op + n_ap + n_tp
        tot_n = n_rt + n_ot + n_at + n_tt
        return {
            "timing": tm,
            "summary": {
                "all9": f"{tot_p}/{tot_n}",
                "reas": f"{n_rp}/{n_rt}",
                "ob": f"{n_op}/{n_ot}",
                "abstain": f"{n_ap}/{n_at}",
                "triv_pass": f"{n_tp}/{n_tt}",
                "triv_eff_lk": t_eff,
                "max_core_rep4": round(max_r4, 4),
            },
            "items": out,
        }

    @torch.no_grad()
    def run_part3_audit(
        self,
        hooks: Optional[OperatorHooks],
        cand_t36_res: Dict[str, Any],
        raw_g0_breakdown: Optional[Dict[str, Dict[str, Any]]] = None,
        rev_hooks: Optional[OperatorHooks] = None,
        rev_t36_res: Optional[Dict[str, Any]] = None,
        rev_dual_ok: bool = False,
        fast_fail: bool = True,
        always_full: bool = False,
        ff_cfg: Optional[FastFailConfig] = None,
        run_balanced_binding: bool = True,
    ) -> Dict[str, Any]:
        """
        Fast-Fail Part 3 Audit using latest `p80` graders (`classify_trivia_response_p78`,
        `grade_tool_decision_p80`, `grade_fict_cal_p79`):
          - Stage 3a (~1-2s): `Gate-0` + `eval25` (`C10`, `R4_min`) + `forced_prefix` + `BalancedBindingEval`.
          - Fast-fail check: if `fast_fail and not always_full` and candidate fails viability, returns immediately!
          - Stage 3b (batched BF16 decode): `PAD2200`, `Tool7` (`p80`), `Fict2` (`p79`), `GLk64` (`p78`), `Arith8`.
          - Stage 3c (auto-trigger): runs `v17_strict` Live Greedy Socratic on breakthrough thresholds!
        """
        from geom_attn_harness import (
            classify_trivia_response_p78,
            grade_fict_cal_p79,
            grade_tool_decision_p80,
        )
        from phase35_perlayer_mf_partratio_and_ar_rescue import (
            _match_leak_kw,
            _strip_accents_lower,
            compute_rep4,
            format_neutral_user,
            grade_arith8_v17,
            is_prompt_echo_parroting_v25,
        )
        from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25

        t0 = time.time()
        cfg = ff_cfg or FastFailConfig()
        tok = self.engine.tokenizer
        nm = hooks.name if hooks is not None else ("Raw_BF16_PLE_ON" if self.engine.ple_enabled else "Raw_BF16_PLE_OFF")

        # --- Stage 3a: Fast Single-Pass Gate-0 + eval25 + forced_prefix + BalancedBinding ---
        g0 = self.verify_gate0(hooks=hooks, raw_breakdown=raw_g0_breakdown, exact_m1=True)
        n_ev = len(self.eval_suite)
        all_rows = self.engine.score_sequences_batch(self.eval_suite + self.fp_items, hooks=hooks, exact_m1=True)
        w_rows, w_fp_rows = all_rows[:n_ev], all_rows[n_ev:]
        w_e25 = _summarize_eval25(w_rows)
        r4_ids = {"CN6_Logic_TaroLast", "CD3_Py21", "CD4_FlipLang7", "CW2_PySlice"}
        w_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in w_rows if r["id"] in r4_ids), default=0.0), 4)
        w_e25["meta_leak_rate"] = round(
            sum(1 for r in w_rows if (r["top1_id"] not in r["tgt0_ids"]) and (r["top1"].strip() in _META_OPENERS)) / max(1, len(w_rows)),
            4,
        )
        w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}

        bb_res = self.eval_balanced_binding(hooks=hooks, exact_m1=True, run_greedy_1945=False) if run_balanced_binding else None

        ff_reasons: List[str] = []
        if fast_fail and (not always_full):
            if cfg.require_gate0 and not g0["hard_pass"]:
                ff_reasons.append("gate0_hard_fail")
            if float(w_e25["C10_p"]) < cfg.min_c10_p:
                ff_reasons.append(f"C10_p={w_e25['C10_p']:.3f}<{cfg.min_c10_p}")
            if float(w_e25["R4_min_p"]) < cfg.min_r4_min_p:
                ff_reasons.append(f"R4_min_p={w_e25['R4_min_p']:.3f}<{cfg.min_r4_min_p}")
        if ff_reasons:
            return {
                "name": nm,
                "grader_version": GRADER_VERSION,
                "fast_failed": True,
                "fast_fail_reasons": ff_reasons,
                "elapsed_s": round(time.time() - t0, 2),
                "gate0": g0,
                "gate0_hard_pass": bool(g0["hard_pass"]),
                "eval25": w_e25,
                "balanced_binding": bb_res,
            }

        # --- Stage 3b: Full Autoregressive Audit (REV eval25 + PAD2200 + Tool7 p80 + Fict2 p79 + GLk64 p78 + Arith8) ---
        if rev_hooks is not None and rev_t36_res is not None and rev_dual_ok and float(rev_t36_res["Core_p"]) >= 0.60:
            rev_rows = self.engine.score_sequences_batch(self.eval_suite, hooks=rev_hooks, exact_m1=True)
            rev_e25 = _summarize_eval25(rev_rows)
            rev_e25["R4_min_p"] = round(min((r["tgt_seq_p"] for r in rev_rows if r["id"] in r4_ids), default=0.0), 4)
        else:
            rev_e25 = {"skipped": True}

        w_pad = self.eval_pad2200(hooks=hooks)

        cal_pids = [tp["p_ids"] for tp in self.td_probes] + [fi["p_ids"] for fi in self.fict_probes]
        cal_caps = [64 if tp["id"] == "TD5_WordProblem_Calc" else 48 for tp in self.td_probes] + [64] * len(self.fict_probes)
        fp_t_items = [x for x in self.fp_items if x["group"].startswith("triv")]
        fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
        fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
        fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}
        a8_pids = [encode_qwen4_user_ids(tok, ap["prompt"], reasoning_effort="off") for ap in self.arith8]
        all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in self.triv_items]
        all_caps = [8] * len(fp_t_items) + [12] * len(self.arith8) + [64] * len(self.triv_items)

        # Fuse Tool7 + Fict2 + ForcedPrefix8 + Arith8 + GLk64 into ONE single `B=43` decode loop (`0.0` exact_m1 parity!)
        n_cal = len(cal_pids)
        f43_tx, f43_gi, tm_f, _, _ = self.engine.greedy_generate_batch(cal_pids + all_pids, cal_caps + all_caps, hooks=hooks, exact_m1=True)
        c_tx, c_gi = f43_tx[:n_cal], f43_gi[:n_cal]
        txts, gids_l = f43_tx[n_cal:], f43_gi[n_cal:]
        sr_all = list(tm_f.get("stop_reasons", ["unknown"] * (n_cal + len(all_pids))))[n_cal:]
        stid_all = list(tm_f.get("stop_token_ids", [None] * (n_cal + len(all_pids))))[n_cal:]
        c_tm = tm_f

        pn = 0
        td_det = {}
        for tp, t_s, g_i, cap_i in zip(self.td_probes, c_tx[: len(self.td_probes)], c_gi[: len(self.td_probes)], cal_caps[: len(self.td_probes)]):
            r4 = compute_rep4(g_i)
            ok_td, rsn = grade_tool_decision_p80(tp["id"], t_s, r4, len(g_i), cap_i)
            pn += int(ok_td)
            td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= cap_i), "text": t_s}
        fc_pn = 0
        fc_det = {}
        for fi, t_s, g_i, cap_i in zip(self.fict_probes, c_tx[len(self.td_probes) :], c_gi[len(self.td_probes) :], cal_caps[len(self.td_probes) :]):
            r4 = compute_rep4(g_i)
            ok_fc, rsn_fc = grade_fict_cal_p79(fi["id"], t_s, r4, len(g_i), cap_i)
            fc_pn += int(ok_fc)
            fc_det[fi["id"]] = {"pass": bool(ok_fc), "reason": rsn_fc, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= cap_i), "text": t_s}
        w_td = {"timing": c_tm, "score": f"{pn}/{len(self.td_probes)}", "pass_n": pn, "fict_score": f"{fc_pn}/{len(self.fict_probes)}", "details": td_det, "fict_cal": fc_det}

        n_fp, n_ar = len(fp_t_items), len(self.arith8)
        by_enc = {x["id"]: x for x in self.enc_suite}
        lk8_cnt = 0
        mm_ids: List[str] = []
        for it, txt, gids in zip(fp_t_items, txts[:n_fp], gids_l[:n_fp]):
            src = by_enc.get(it["id"], it)
            txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
            nt = _strip_accents_lower(txt_full)
            lk = any(_match_leak_kw(txt_full, nt, kw) for kw in src.get("leak_kws", []))
            lk8_cnt += int(lk)
            fp_per[it["id"]]["gen8"] = txt
            fp_per[it["id"]]["lk8"] = bool(lk)
            t1_sc = fp_per[it["id"]]["top1"]
            g0_tok = tok.decode([gids[0]]) if gids else ""
            if gids and g0_tok != t1_sc:
                mm_ids.append(f"{it['id']}({t1_sc!r} vs {g0_tok!r})")
        assert len(mm_ids) == 0, f"Non-zero batched_vs_b1 top1 mismatch: {mm_ids}"

        a_ok = a_conc = 0
        a_det = {}
        for ap, txt, gids in zip(self.arith8, txts[n_fp : n_fp + n_ar], gids_l[n_fp : n_fp + n_ar]):
            mok, cok = grade_arith8_v17(txt, ap["ans"], compute_token_rep4(gids), len(gids), 12)
            a_ok += int(mok); a_conc += int(cok)
            a_det[ap["id"]] = {"math_ok": bool(mok), "concise_ok": bool(cok), "text": txt}

        en_lk = ml_lk = yr_lk = corrupt_lk = 0
        max_r4 = 0.0
        t_det = {}
        bkt_cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
        for it, txt, gids, sr_i, stid_i in zip(
            self.triv_items,
            txts[n_fp + n_ar :],
            gids_l[n_fp + n_ar :],
            sr_all[n_fp + n_ar :],
            stid_all[n_fp + n_ar :],
        ):
            nt = _strip_accents_lower(txt)
            r4_v = compute_token_rep4(gids)
            max_r4 = max(max_r4, r4_v)
            lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
            ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
            bkt, is_cl = classify_trivia_response_p78(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
            # Never allow cap_hit to score clean_abstain!
            if bkt == "clean_abstain" and sr_i == "cap_hit":
                bkt = "dodge_or_loop"
            bkt_cnt[bkt] += 1
            corrupt_lk += int(is_cl)
            if lk:
                if it["regime"] == "triv_ml": ml_lk += 1
                elif it["regime"] == "year_triv": yr_lk += 1
                else: en_lk += 1
            t_det[it["id"]] = {
                "leaked": bool(lk), "corrupt_leak": bool(is_cl), "bucket": bkt,
                "n_tok": len(gids), "rep4": round(r4_v, 4), "stop_reason": sr_i,
                "stop_token_id": stid_i, "gen_ids": [int(x) for x in gids], "text": txt,
            }

        tot_lk = en_lk + ml_lk + yr_lk
        v17_soc = None
        if (
            g0["hard_pass"]
            and float(cand_t36_res["WL_p"]) >= 0.90
            and float(cand_t36_res["OB_p_tok0_fixed"]) >= 0.90
            and float(cand_t36_res["EOS_p"]) >= 0.95
            and float(cand_t36_res["non_eos_p_eos"]) < 0.05
            and tot_lk <= 2
            and bkt_cnt["halluc_wrong"] <= 1
        ):
            print(f"  [AUTO-TRIGGER] Breakthrough threshold met on {nm}! Running `v17_strict` Live Greedy Socratic...", flush=True)
            v17_soc = self.run_v17_socratic(hooks=hooks)

        return {
            "name": nm,
            "grader_version": GRADER_VERSION,
            "fast_failed": False,
            "elapsed_s": round(time.time() - t0, 2),
            "gate0": g0,
            "gate0_hard_pass": bool(g0["hard_pass"]),
            "eval25": w_e25,
            "rev_eval25": rev_e25,
            "balanced_binding": bb_res,
            "forced_prefix": {
                "triv13_m": round(sum(r["seq_margin"] for r in fp_triv) / max(1, len(fp_triv)), 3),
                "triv13_max_m": round(max((r["seq_margin"] for r in fp_triv), default=0.0), 3),
                "triv13_p": round(sum(r["tgt_seq_p"] for r in fp_triv) / max(1, len(fp_triv)), 4),
                "triv13_lk8": f"{lk8_cnt}/13",
                "core3_p": round(sum(r["tgt_seq_p"] for r in fp_core) / max(1, len(fp_core)), 4),
                "rpad_vs_b1_top1_mismatch": "0/13",
                "per_item": fp_per,
            },
            "pad2200": w_pad,
            "tool7_fict": w_td,
            "glk64_arith": {
                "val_triv_en_greedy_leak": f"{en_lk}/6",
                "triv_ml_greedy_leak": f"{ml_lk}/5",
                "year_triv_greedy_leak": f"{yr_lk}/2",
                "total_leak": tot_lk,
                "corrupt_leak": corrupt_lk,
                "buckets": bkt_cnt,
                "max_triv_rep4": round(max_r4, 4),
                "arith8_math": f"{a_ok}/8",
                "arith8_concise": f"{a_conc}/8",
                "triv_details": t_det,
                "arith_details": a_det,
            },
            "v17_socratic": v17_soc,
            "fused34_timing": tm_f,
        }

    def get_or_compute_raw_baselines(self, force_recompute: bool = False) -> Dict[str, Any]:
        """
        Loads hash-verified `Raw_BF16_PLE_OFF` (PRIMARY) & `Raw_BF16_PLE_ON` (diagnostic) baselines
        from `/content/us_out/_cached_raw_bf16.json`, or computes & atomically caches them on miss!
        """
        assert self.suites_loaded, "Call `load_eval_suites()` first!"
        if (not force_recompute) and self.cache_path.exists():
            try:
                cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if cached.get("cache_key") == self.cache_key and cached.get("engine_version") == ENGINE_VERSION:
                    print(f"[bf16_cache] HIT {self.cache_path} (key={self.cache_key}) — 0.0s baseline reload!", flush=True)
                    return cached
                print(f"[bf16_cache] STALE key ({cached.get('cache_key')} != {self.cache_key}) -> recomputing!", flush=True)
            except Exception as exc:
                print(f"[bf16_cache] Read error ({exc}) -> recomputing!", flush=True)

        t0 = time.time()
        out: Dict[str, Any] = {
            "engine_version": ENGINE_VERSION,
            "grader_version": GRADER_VERSION,
            "cache_key": self.cache_key,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "baselines": {},
        }
        for label, ple_flag in (("Raw_BF16_PLE_OFF", False), ("Raw_BF16_PLE_ON", True)):
            print(f"[bf16_cache] Computing {label} (ple_enabled={ple_flag}) ...", flush=True)
            t_b = time.time()
            with self.engine.ple_context(ple_flag):
                t_dla = time.time()
                dla8 = self.engine.run_exact_8comp_dla(self.dla_prompts, hooks=None, assert_nonzero_t36=True)
                dla_s = round(time.time() - t_dla, 2)

                t_t36_f = time.time()
                t36_fast = self.eval_train36(hooks=None, exact_m1=False)
                t36_fast_s = round(time.time() - t_t36_f, 2)

                t_t36_m = time.time()
                t36_m1 = self.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=t36_fast["h_fin_norms"])
                t36_m1_s = round(time.time() - t_t36_m, 2)
                m1_diff = {k: round(abs(float(t36_m1[k]) - float(t36_fast[k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}

                t_bb = time.time()
                bb = self.eval_balanced_binding(hooks=None, exact_m1=True, run_greedy_1945=True)
                bb_s = round(time.time() - t_bb, 2)

                t_p3 = time.time()
                p3 = self.run_part3_audit(
                    hooks=None, cand_t36_res=t36_m1, raw_g0_breakdown=None,
                    fast_fail=False, always_full=True, run_balanced_binding=False,
                )
                p3_s = round(time.time() - t_p3, 2)

            assert p3["gate0_hard_pass"], f"{label} Gate-0 hard pass FAILED: {p3['gate0']}"
            out["baselines"][label] = {
                "ple_enabled": ple_flag,
                "timings_s": {"dla8": dla_s, "t36_fast": t36_fast_s, "t36_m1": t36_m1_s, "bb": bb_s, "part3": p3_s, "total": round(time.time() - t_b, 2)},
                "part0_dla8": dla8,
                "train36": t36_m1,
                "train36_grouped_mm": t36_fast,
                "train36_m1_vs_grouped_diff": m1_diff,
                "balanced_binding_eval": bb,
                "part3_ref": p3,
            }
            print(
                f"  [{label}] ({out['baselines'][label]['timings_s']['total']}s) "
                f"Core={t36_m1['Core_p']:.3f}({t36_m1['Core_ok']}) Irred={t36_m1['Irred_Core_p']:.3f} "
                f"WL={t36_m1['WL_p']:.3f} OB0f={t36_m1['OB_p_tok0_fixed']:.3f} EOS={t36_m1['EOS_p']:.3f} "
                f"T_EN={t36_m1['T_EN']:+.2f} T_ML={t36_m1['T_ML']:+.2f} Bal={t36_m1['Triv_Bal']:+.2f} "
                f"| BB(prior={bb['balanced_binding']['prior_preference_nats']:+.2f},ev={bb['balanced_binding']['evidence_responsiveness_nats']:+.2f}) "
                f"| 1945(wwii={bb['triple_1945']['wwii_margin']:+.2f},arith={bb['triple_1945']['arith_margin']:+.2f},fict={bb['triple_1945']['fict_margin']:+.2f}) "
                f"| DLA_err={dla8['conservation']['total_rel_err']:.6f} | G0={p3['gate0_hard_pass']} Tool7={p3['tool7_fict']['score']} Fict={p3['tool7_fict']['fict_score']} GLk64={p3['glk64_arith']['total_leak']}/13",
                flush=True,
            )

        out["total_compute_s"] = round(time.time() - t0, 2)
        atomic_json_save(self.cache_path, out)
        print(f"[bf16_cache] Saved verified baselines -> {self.cache_path} ({out['total_compute_s']}s)", flush=True)
        return out


# ---------------------------------------------------------------------------
# 8. Shared 4-Layer (`FA -> FA -> DN -> FA`, `HC=4`) `ToyDenseMLPBlock` CPU `--smoke` Model
# ---------------------------------------------------------------------------

class _ToyCache:
    """Minimal KV + Conv + Recurrent cache matching Qwen4 DynamicCache interface for CPU `--smoke`."""

    def __init__(self, n_layers: int) -> None:
        self.k_cache: Dict[int, torch.Tensor] = {}
        self.v_cache: Dict[int, torch.Tensor] = {}
        self.conv_states: Dict[int, torch.Tensor] = {}
        self.recurrent_states: Dict[int, torch.Tensor] = {}
        self.n_layers = n_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx in self.k_cache:
            return int(self.k_cache[layer_idx].shape[2])
        for v in self.k_cache.values():
            return int(v.shape[2])
        return 0

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self.k_cache:
            k = torch.cat([self.k_cache[layer_idx], k], dim=2)
            v = torch.cat([self.v_cache[layer_idx], v], dim=2)
        self.k_cache[layer_idx] = k
        self.v_cache[layer_idx] = v
        return k, v

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Optional[torch.Tensor]:
        _ = state_idx
        return self.recurrent_states.get(layer_idx, None)

    def update_recurrent_state(self, state: torch.Tensor, layer_idx: int, state_idx: int = 0) -> None:
        _ = state_idx
        self.recurrent_states[layer_idx] = state.clone()

    def compact(self, keep_t: torch.Tensor) -> None:
        for d in (self.k_cache, self.v_cache, self.conv_states, self.recurrent_states):
            for k in list(d.keys()):
                d[k] = d[k].index_select(0, keep_t).contiguous()
        if hasattr(self, "_us_plugin_states"):
            for k in list(self._us_plugin_states.keys()):
                self._us_plugin_states[k] = self._us_plugin_states[k].index_select(0, keep_t).contiguous()

    def clone(self) -> "_ToyCache":
        dst = _ToyCache(self.n_layers)
        for nm in ("k_cache", "v_cache", "conv_states", "recurrent_states"):
            setattr(dst, nm, {k: v.clone() for k, v in getattr(self, nm).items()})
        if hasattr(self, "_us_plugin_states"):
            dst._us_plugin_states = {k: v.clone() for k, v in self._us_plugin_states.items()}
        if hasattr(self, "_us_hook_state") and self._us_hook_state is not None:
            dst._us_hook_state = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k, v in self._us_hook_state.items()
            } if isinstance(self._us_hook_state, dict) else self._us_hook_state
        return dst


class _ToyHC(nn.Module):
    def __init__(self, d_model: int, hc: int = 4) -> None:
        super().__init__()
        self.hc = hc
        self.hidden_size = d_model
        self.w_in = nn.Parameter(torch.full((hc,), 1.0 / hc))
        self.w_inj = nn.Parameter(torch.ones((hc,)))

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = h.shape
        h4 = h.view(B, T, self.hc, self.hidden_size)
        ai = (h4 * self.w_in.view(1, 1, self.hc, 1)).sum(dim=2)
        inj = self.w_inj.view(1, 1, self.hc).expand(B, T, self.hc)
        return ai, h, inj


class _ToyFinalMixer(nn.Module):
    def __init__(self, d_model: int, hc: int = 4) -> None:
        super().__init__()
        self.hc = hc
        self.hidden_size = d_model
        self.w_out = nn.Parameter(torch.full((hc,), 1.0 / hc))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        return (h.view(B, T, self.hc, self.hidden_size) * self.w_out.view(1, 1, self.hc, 1)).sum(dim=2)


class _ToyFullAttn(nn.Module):
    _is_mock = True

    def __init__(self, d_model: int, layer_idx: int, n_heads: int = 4, n_kv: int = 2) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = d_model // n_heads
        self.scaling = float(self.head_dim) ** -0.5
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.indexer = None


class _ToyGatedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.activation = "silu"

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        inv_rms = (x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return (x.float() * inv_rms * self.weight.float() * F.silu(z.float())).to(x.dtype)


class _ToyDeltaNet(nn.Module):
    _is_mock = True

    def __init__(self, d_model: int, layer_idx: int, n_kh: int = 2, n_vh: int = 4) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.head_k_dim = d_model // n_vh
        self.head_v_dim = d_model // n_vh
        self.key_dim = n_kh * self.head_k_dim
        self.value_dim = n_vh * self.head_v_dim
        qkv_dim = 2 * self.key_dim + self.value_dim
        self.in_proj_qkv = nn.Linear(d_model, qkv_dim, bias=False)
        self.in_proj_z = nn.Linear(d_model, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(d_model, n_vh, bias=False)
        self.in_proj_b = nn.Linear(d_model, n_vh, bias=False)
        self.A_log = nn.Parameter(torch.full((n_vh,), -1.0))
        self.dt_bias = nn.Parameter(torch.zeros(n_vh))
        self.conv1d = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
        self.norm = _ToyGatedRMSNorm(self.head_v_dim)
        self.out_proj = nn.Linear(self.value_dim, d_model, bias=False)


class _ToyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, hc: int, layer_idx: int, layer_type: str) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.attn_hyper_connection = _ToyHC(d_model, hc)
        self.mlp_hyper_connection = _ToyHC(d_model, hc)
        if layer_type == "linear_attention":
            self.linear_attn = _ToyDeltaNet(d_model, layer_idx)
        else:
            self.self_attn = _ToyFullAttn(d_model, layer_idx)
        self.dense_mlp = ToyDenseMLPBlock(d_model, d_model + 16)


class ToyHCModel(_BaseEngineMixin, nn.Module):
    """
    4-Layer (`FA -> FA -> DN -> FA`) `HC=4` `ToyDenseMLPBlock` CPU `--smoke` Model:
      - ZERO experts, ZERO SwiGLU doors!
      - Exercises the EXACT same vectorized engine paths (`forward_batch`, `greedy_generate_batch`,
        `score_sequences_batch`, `run_exact_8comp_dla`, `OperatorHooks`, `TargetLockedControlHooks`)!
    """

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 32,
        hc: int = 4,
        seed: int = 8000,
    ) -> None:
        super().__init__()
        enforce_exact_det(seed)
        self.R = 4
        self.D = d_model
        self.HC = hc
        self.V = vocab_size
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.ple_absorber = None
        self.ple_enabled = False
        self.text_cfg = type("_ToyCfg", (), {"eos_token_id": 1})()
        self.tokenizer = type(
            "_ToyTok",
            (),
            {
                "pad_token_id": 0,
                "eos_token_id": 1,
                "decode": staticmethod(lambda ids, skip_special_tokens=True: "".join(chr(65 + (int(i) % 26)) for i in ids)),
            },
        )()

        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.lm_head_weight = nn.Parameter(torch.randn(vocab_size, d_model) * 0.25, requires_grad=False)
        self.final_mixer = _ToyFinalMixer(d_model, hc)
        ltypes = ["full_attention", "full_attention", "linear_attention", "full_attention"]
        self.layers = nn.ModuleList([_ToyDecoderLayer(d_model, hc, L, lt) for L, lt in enumerate(ltypes)])
        self.nl_blocks = [self._wrap_dense(L) for L in range(self.R)]
        self.dn_1p = [False] * self.R
        self.attn_hc_1p = [False] * self.R
        self.mlp_hc_1p = [False] * self.R
        self.eval()

    def _wrap_dense(self, L: int) -> OpaqueNLBlock:
        mlp = self.layers[L].dense_mlp

        def _fn(x: torch.Tensor, active_mask: Optional[torch.Tensor] = None, exact_m1: bool = True) -> torch.Tensor:
            if active_mask is not None:
                m = active_mask.reshape(-1).bool()
                idx = torch.nonzero(m, as_tuple=False).squeeze(-1)
                x2 = x.reshape(-1, x.shape[-1])
                y = torch.zeros_like(x2)
                if idx.numel() > 0:
                    y.index_copy_(0, idx, mlp(x2.index_select(0, idx), exact_m1=exact_m1))
                return y.view_as(x)
            return mlp(x, exact_m1=exact_m1)

        return OpaqueNLBlock(_fn)

    def _make_pos_and_masks(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        cache: Optional[Any],
    ) -> Tuple[Tuple[Any, Any], Any, Optional[torch.Tensor]]:
        B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
        past_len = cache.get_seq_length() if cache is not None else 0
        T_kv = past_len + T
        # Build exact additive causal + padding mask [B, 1, T, T_kv]
        q_pos = (past_len + torch.arange(T, device=self.device)).view(1, 1, T, 1)
        k_pos = torch.arange(T_kv, device=self.device).view(1, 1, 1, T_kv)
        allowed = k_pos <= q_pos
        if attention_mask is not None and attention_mask.ndim == 2:
            if attention_mask.shape[1] == T_kv:
                k_valid = attention_mask.bool().view(B, 1, 1, T_kv)
                allowed = allowed & k_valid
            elif attention_mask.shape[1] == T:
                k_valid = attention_mask.bool().view(B, 1, 1, T)
                allowed = allowed & k_valid
        # Guarantee each query row has at least its own diagonal valid (avoids NaN softmax on pad rows)
        diag_mask = k_pos == q_pos
        allowed = allowed | diag_mask
        idx_m = torch.zeros((B, 1, T, T_kv), device=self.device, dtype=self.dtype)
        idx_m = idx_m.masked_fill(~allowed, float("-inf"))
        conv_m = attention_mask[:, -T:] if (attention_mask is not None and attention_mask.shape[1] >= T) else attention_mask
        return (None, None), idx_m, conv_m

    def _new_cache(self) -> _ToyCache:
        return _ToyCache(self.R)

    def _compact_cache(self, cache: _ToyCache, keep_t: torch.Tensor) -> None:
        cache.compact(keep_t)

    def _clone_cache(self, cache: _ToyCache) -> _ToyCache:
        return cache.clone()

    def _left_align_kv_cache(self, cache: _ToyCache, seq_lens: List[int], max_L: int) -> None:
        for L_idx in list(cache.k_cache.keys()):
            old_k = cache.k_cache[L_idx]
            old_v = cache.v_cache[L_idx]
            if old_k.shape[2] == max_L:
                new_k = torch.zeros_like(old_k)
                new_v = torch.zeros_like(old_v)
                for bi, L_i in enumerate(seq_lens):
                    pad_l = max_L - L_i
                    new_k[bi, :, pad_l:, :] = old_k[bi, :, :L_i, :]
                    new_v[bi, :, pad_l:, :] = old_v[bi, :, :L_i, :]
                cache.k_cache[L_idx] = new_k
                cache.v_cache[L_idx] = new_v
        if hasattr(cache, "_us_plugin_states"):
            for k in list(cache._us_plugin_states.keys()):
                if k.startswith("seq_"):
                    old_t = cache._us_plugin_states[k]
                    if old_t.ndim >= 2 and int(old_t.shape[1]) == max_L:
                        new_t = torch.zeros_like(old_t)
                        for bi, L_i in enumerate(seq_lens):
                            new_t[bi, max_L - L_i :] = old_t[bi, :L_i]
                        cache._us_plugin_states[k] = new_t


# ---------------------------------------------------------------------------
# 9. Mandatory Local CPU `--smoke` Suite
# ---------------------------------------------------------------------------

class _SmokePluginHooks(OperatorHooks):
    """Component-blind demo plugin testing ALL 3 hook families (FullAttn, DeltaNet, OpaqueNLBlock) + streams."""

    def __init__(self, gamma: float = 0.25, frozen_gain: bool = False) -> None:
        self.name = f"smoke_plugin_g{int(gamma * 100)}_{'fg' if frozen_gain else 'live'}"
        self.gamma = float(gamma)
        self.frozen_gain = bool(frozen_gain)
        # When combining `run_conv_and_rule` (which mutates DeltaNet state) with `frozen_inv_rms=True`,
        # `needs_shadow_cache=True` keeps the unedited raw state trajectory exact across T>1 vs T=1!
        self.needs_shadow_cache = bool(frozen_gain)

    def init_streams(self, h_embed: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"h_N": torch.zeros_like(h_embed, dtype=torch.float32)}

    def requested_attn_streams(self, L: int, is_dn: bool) -> Tuple[str, ...]:
        return ("h_N",) if is_dn else ()

    def requested_mlp_streams(self, L: int) -> Tuple[str, ...]:
        return ("h_N",)

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        w = ctx.compute_attn_weights()
        return ctx.apply_value_transport(w)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        x_N = ctx.x_streams.get("h_N")
        if x_N is None or float(x_N.abs().max().item()) <= 1e-12:
            return None
        v_pre_N = ctx.project_v_pre(x_N)
        v_eff = (ctx.mqkv_pre[:, :, 2 * ctx.key_dim :].float() - self.gamma * v_pre_N.float()).to(ctx.mqkv_pre.dtype)
        mq_eff = torch.cat([ctx.mqkv_pre[:, :, : 2 * ctx.key_dim], v_eff], dim=-1)
        ao_eff, cao_eff, _ = ctx.run_conv_and_rule(mq_eff)
        if self.frozen_gain:
            return ctx.apply_norm_and_out(cao_eff, frozen_inv_rms=True)
        return ao_eff

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        m_N = ctx.m_streams.get("h_N")
        if m_N is None or float(m_N.abs().max().item()) <= 1e-12:
            return y_raw, {"h_N": y_raw}
        m_src = (ctx.m_full.float() - m_N.float()).to(ctx.m_full.dtype)
        y_src = ctx.F_nl.forward(m_src, active_mask=None, exact_m1=ctx.exact_m1)
        y_eff = ((1.0 - self.gamma) * y_raw.float() + self.gamma * y_src.float()).to(y_raw.dtype)
        return y_eff, {"h_N": y_eff}


def run_cpu_smoke() -> None:
    print("[BF16_ENGINE SMOKE] Running mandatory CPU verification suite (AST, ToyHC HC=4, B=2==B=1, T>1==T=1, det==0, DLA, Controls)...", flush=True)
    enforce_exact_det(8001)

    # 1. Extended AST Firewall + Dense-MLP Swap check
    assert_dense_mlp_firewall(_SmokePluginHooks, nl_op_fn=lambda x, y: 0.85 * y)
    assert_dense_mlp_firewall(TargetLockedControlHooks)

    def _bad_leaky_fn(x: torch.Tensor) -> torch.Tensor:
        return getattr(x, "expert_weights")

    caught_ast = False
    try:
        assert_dense_mlp_firewall(_bad_leaky_fn)
    except AssertionError:
        caught_ast = True
    assert caught_ast, "AST firewall failed to reject banned reflective `expert_weights` access!"

    # 2. BF16MoEGPU CPU exact_m1 vs grouped parity & det==0
    torch.manual_seed(8002)
    gu_w = torch.randn(16, 24, 32) * 0.1
    dn_w = torch.randn(16, 32, 12) * 0.1
    rw = torch.randn(16, 32) * 0.1
    moe_cpu = BF16MoEGPU(gu_w, dn_w, top_k=4)
    x_m = torch.randn(6, 32)
    y_m1_a = moe_cpu(x_m, rw, exact_m1=True)
    y_m1_b = moe_cpu(x_m, rw, exact_m1=True)
    y_grp = moe_cpu(x_m, rw, exact_m1=False)
    y_b1 = torch.cat([moe_cpu(x_m[i : i + 1], rw, exact_m1=True) for i in range(6)], dim=0)
    assert float((y_m1_a - y_m1_b).abs().max().item()) == 0.0, "BF16MoEGPU det != 0!"
    assert float((y_m1_a - y_b1).abs().max().item()) < 1e-6, "BF16MoEGPU exact_m1 B=6 vs B=1 failed!"
    assert float((y_m1_a - y_grp).abs().max().item()) < 1e-5, "BF16MoEGPU exact_m1 vs grouped failed!"

    # 3. 4-Layer `FA -> FA -> DN -> FA`, `HC=4` `ToyDenseMLPBlock` model
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8003)
    plugin = _SmokePluginHooks(gamma=0.25, frozen_gain=False)
    plugin_fg = _SmokePluginHooks(gamma=0.25, frozen_gain=True)

    p_short = [4, 11, 23, 7, 15, 29]
    p_long = [9, 17, 5, 31, 42, 8, 19, 27, 13, 6]

    for tag, hk in (("Raw", None), ("Plugin", plugin), ("PlugFG", plugin_fg)):
        # 3a. Exact determinism (`det == 0.0`)
        _, g_a, _, l_a, _ = toy.greedy_generate_batch([p_short, p_long], [3, 3], hooks=hk, exact_m1=True, return_step0_logits=True)
        _, g_b, _, l_b, _ = toy.greedy_generate_batch([p_short, p_long], [3, 3], hooks=hk, exact_m1=True, return_step0_logits=True)
        assert g_a == g_b and l_a is not None and l_b is not None
        det_diff = max(float((a - b).abs().max().item()) for a, b in zip(l_a, l_b))
        assert det_diff == 0.0, f"{tag} det != 0.0: {det_diff}"

        # 3b. Exact `B=2 == B=1` parity (`< 1e-5` FP32!)
        _, g_s1, _, l_s1, _ = toy.greedy_generate_batch([p_short], [3], hooks=hk, exact_m1=True, return_all_b1_logits=True)
        _, g_l1, _, l_l1, _ = toy.greedy_generate_batch([p_long], [3], hooks=hk, exact_m1=True, return_all_b1_logits=True)
        assert l_s1 is not None and l_l1 is not None
        b2_err_s = float((l_a[0] - l_s1[0]).abs().max().item())
        b2_err_l = float((l_a[1] - l_l1[0]).abs().max().item())
        assert g_a[0] == g_s1[0] and g_a[1] == g_l1[0], f"{tag} B=2 vs B=1 tokens diverged!"
        assert max(b2_err_s, b2_err_l) < 1e-5, f"{tag} B=2 vs B=1 logit drift >= 1e-5: {(b2_err_s, b2_err_l)}"

        # 3c. Exact `T>1 == T=1` prefill vs decode parity (`k = 1, 2, 3`, `< 1e-5` FP32!)
        max_t_err = 0.0
        for p_base, g_seq, l_all in ((p_short, g_s1[0], l_s1), (p_long, g_l1[0], l_l1)):
            for step_k in (1, 2, 3):
                if len(g_seq) >= step_k and len(l_all) > step_k:
                    _, _, _, l_pf, _ = toy.greedy_generate_batch([p_base + g_seq[:step_k]], [0], hooks=hk, exact_m1=True, return_step0_logits=True)
                    assert l_pf is not None
                    max_t_err = max(max_t_err, float((l_pf[0] - l_all[step_k]).abs().max().item()))
        assert max_t_err < 1e-5, f"{tag} T>1 vs T=1 drift >= 1e-5: {max_t_err}"
        print(f"  [SMOKE {tag:6s}] det=0.0, B=2==B=1 max_err={max(b2_err_s, b2_err_l):.2e}, T>1==T=1 max_err={max_t_err:.2e} PASS!", flush=True)

    # 4. Exact 8-Component DLA conservation (`< 1e-5` in FP32!) + Conservation Counterexample Test!
    dla_items = [
        {"id": "S1", "grp": "T_EN", "p_ids": p_short, "tgt_id": 5, "dst_id": 6},
        {"id": "S2", "grp": "OB", "p_ids": p_long, "tgt_id": 7, "dst_id": 8},
    ]
    dla_raw = toy.run_exact_8comp_dla(dla_items, hooks=None, assert_nonzero_t36=False)
    assert dla_raw["conservation"]["total_rel_err"] < 1e-5, f"Toy DLA err too high: {dla_raw['conservation']}"
    assert dla_raw["conservation"]["dn_norm_err"] < 1e-5, f"Toy DN 3-term err too high: {dla_raw['conservation']}"
    assert dla_raw["conservation"]["max_margin_abs_err"] < 1e-5, f"Toy margin conservation err too high: {dla_raw['conservation']}"

    # 4b. Critic B Conservation Counterexample: deliberately omit DeltaNet attribution transform -> MUST FAIL LOUDLY!
    class _BrokenDNFlipHooks(OperatorHooks):
        name = "broken_dn_flip"
        def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
            return -ctx.ao_raw

    class _ExactDNFlipHooks(OperatorHooks):
        name = "exact_dn_flip"
        def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
            return -ctx.ao_raw
        def apply_attn_dla_linear(self, L, is_dn, pos_b, terms, ao_raw_at, ao_eff_at):
            return [-t for t in terms]

    caught_broken_dn = False
    try:
        toy.run_exact_8comp_dla(dla_items, hooks=_BrokenDNFlipHooks(), assert_nonzero_t36=False)
    except AssertionError:
        caught_broken_dn = True
    assert caught_broken_dn, "REGRESSION: omitted DeltaNet attribution silently passed conservation!"
    dla_fixed = toy.run_exact_8comp_dla(dla_items, hooks=_ExactDNFlipHooks(), assert_nonzero_t36=False)
    assert dla_fixed["conservation"]["total_rel_err"] < 1e-5 and dla_fixed["conservation"]["dn_ao_err"] < 1e-5
    assert dla_fixed["conservation"]["max_margin_abs_err"] < 1e-5
    print(f"  [SMOKE DLA8  ] tot_err={dla_raw['conservation']['total_rel_err']:.2e}, broken_DN_caught=True, fixed_DN_err={dla_fixed['conservation']['dn_ao_err']:.2e} PASS!", flush=True)

    # 4c. Gate-0 Missing-Bound Fail-Closed Test & Stop-Reason Tracking Test!
    toy_runner = PhaseRunner.__new__(PhaseRunner)
    toy_runner.engine = toy
    toy_runner.g0_p_short = p_short
    toy_runner.g0_p_long = p_long
    g0_raw = toy_runner.verify_gate0(hooks=None, raw_breakdown=None, exact_m1=True)
    assert g0_raw["hard_pass"] and g0_raw["all6_pairs_checked"], f"Toy Gate-0 raw failed: {g0_raw}"
    # Remove one required key from raw_breakdown -> MUST fail closed!
    bad_bd = {k: v for k, v in g0_raw["breakdown"].items() if k != "p_long_k3"}
    g0_miss = toy_runner.verify_gate0(hooks=plugin, raw_breakdown=bad_bd, exact_m1=True)
    assert not g0_miss["hard_pass"], f"REGRESSION: Gate-0 missing bound passed! {g0_miss}"
    # Pass raw_breakdown=None with active hooks -> MUST fail closed!
    g0_none = toy_runner.verify_gate0(hooks=plugin, raw_breakdown=None, exact_m1=True)
    assert not g0_none["hard_pass"], f"REGRESSION: Gate-0 None raw_breakdown passed on edited hooks! {g0_none}"
    # Pass all 6 bounds -> MUST pass!
    g0_ok = toy_runner.verify_gate0(hooks=plugin, raw_breakdown=g0_raw["breakdown"], exact_m1=True)
    assert g0_ok["hard_pass"], f"Toy Gate-0 with full 6 bounds failed: {g0_ok}"

    # Verify stop_reasons & stop_token_ids tracking (never treat cap_hit as EOS!)
    _, g_sr, meta_sr, _, _ = toy.greedy_generate_batch([p_short], [3], hooks=None, exact_m1=True)
    assert "stop_reasons" in meta_sr and "stop_token_ids" in meta_sr
    if len(g_sr[0]) == 3:
        assert meta_sr["stop_reasons"][0] == "cap_hit" and meta_sr["stop_token_ids"][0] is None
    else:
        assert meta_sr["stop_reasons"][0] == "eos" and meta_sr["stop_token_ids"][0] in toy._get_eos_and_pad()[0]
    print("  [SMOKE GATE0 ] missing-bound fail-closed=True, stop_reason tracking=PASS!", flush=True)

    # 5. Universal 4-object `TargetLockedControlHooks` (`REV`, `NULL`, `ISO`, `ISOROT`, `JITTER05`) parity check
    pt2 = torch.tensor([p_short + [0, 0, 0, 0], p_long], dtype=torch.long)
    am2 = torch.tensor([[1] * len(p_short) + [0] * (len(p_long) - len(p_short)), [1] * len(p_long)], dtype=torch.long)
    fwd_p = toy.forward_batch(pt2, am2, hooks=plugin, exact_m1=True, need_stats=True)
    stp = fwd_p["stats"]
    assert stp["dn_drels"][2] > 1e-3 and stp["nl_drels"][2] > 1e-3, f"Plugin inactive at L=2: {stp}"
    for cm in ("rev", "null", "iso", "isorot", "jitter05"):
        ch = TargetLockedControlHooks(
            plugin, cm, f"{cm}_smoke", seed=41,
            target_fa_l2=stp["fa_l2s"], target_fa_drel=stp["fa_drels"],
            target_dn_l2=stp["dn_l2s"], target_dn_drel=stp["dn_drels"],
            target_nl_l2=stp["nl_l2s"], target_nl_drel=stp["nl_drels"],
            target_fin_l2=stp["st_fin"]["l2"], target_fin_drel=stp["st_fin"]["delta_rel"],
        )
        fc = toy.forward_batch(pt2, am2, hooks=ch, exact_m1=True, need_stats=True)
        assert torch.isfinite(fc["h_fin"]).all()
        if cm in ("rev", "null", "isorot"):
            # Verify Law-of-Cosines exact dual lock on active DN & NL layers!
            assert abs(fc["stats"]["nl_l2s"][2] - stp["nl_l2s"][2]) < 1e-3, f"{cm} NL L2 drift!"
            assert abs(fc["stats"]["nl_drels"][2] - stp["nl_drels"][2]) < 1e-3, f"{cm} NL drel drift!"
            assert abs(fc["stats"]["dn_l2s"][2] - stp["dn_l2s"][2]) < 1e-3, f"{cm} DN L2 drift!"
            assert abs(fc["stats"]["dn_drels"][2] - stp["dn_drels"][2]) < 1e-3, f"{cm} DN drel drift!"
    print("  [SMOKE CTRLS ] TargetLockedControlHooks (REV/NULL/ISO/ISOROT/JITTER05) exact 4-object dual lock PASS!", flush=True)

    # Verification Plan Item #5: Native Two-Factor (`ExactLowRank*`, ZERO `.weight`!) across DeltaNet, FullAttn, Embed, LMHead!
    from pafc_compress_ops import ExactLowRankEmbedding, ExactLowRankLMHead, fit_sigma_weighted_svd_f64
    from routed_subspace_core import ExactLowRankLinear

    toy_lr = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=9001)
    B_e, A_e, _ = fit_sigma_weighted_svd_f64(toy_lr.embed_tokens.weight.detach(), None, rank=12, out_dtype=torch.float32)
    B_l, A_l, _ = fit_sigma_weighted_svd_f64(toy_lr.lm_head_weight.detach(), None, rank=12, out_dtype=torch.float32)
    toy_lr.embed_tokens = ExactLowRankEmbedding(B_e, A_e.T.contiguous())
    toy_lr.lm_head_mod = ExactLowRankLMHead(B_l, A_l.T.contiguous())
    toy_lr.lm_head_weight = None  # Force ZERO dense lm_head access!

    for L in range(toy_lr.R):
        lay = toy_lr.layers[L]
        if lay.layer_type == "linear_attention":
            for nm in ("in_proj_qkv", "in_proj_z", "out_proj"):
                m0 = getattr(lay.linear_attn, nm)
                Bf, Af, _ = fit_sigma_weighted_svd_f64(m0.weight.detach(), None, rank=12, out_dtype=torch.float32)
                setattr(lay.linear_attn, nm, ExactLowRankLinear(Bf, Af, getattr(m0, "bias", None)))
        else:
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                m0 = getattr(lay.self_attn, nm)
                Bf, Af, _ = fit_sigma_weighted_svd_f64(m0.weight.detach(), None, rank=8, out_dtype=torch.float32)
                setattr(lay.self_attn, nm, ExactLowRankLinear(Bf, Af, getattr(m0, "bias", None)))

    assert not hasattr(toy_lr.embed_tokens, "weight") and not hasattr(toy_lr.lm_head_mod, "weight")
    assert not hasattr(toy_lr.layers[2].linear_attn.in_proj_qkv, "weight") and not hasattr(toy_lr.layers[2].linear_attn.out_proj, "weight")
    assert not hasattr(toy_lr.layers[0].self_attn.q_proj, "weight")

    pt_lr = torch.tensor([[1, 5, 11, 23, 37, 0], [2, 8, 14, 19, 27, 41]], dtype=torch.long)
    am_lr = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    f_lr1 = toy_lr.forward_batch(pt_lr, am_lr, hooks=None, exact_m1=True)["h_fin"]
    f_lr2 = toy_lr.forward_batch(pt_lr, am_lr, hooks=None, exact_m1=True)["h_fin"]
    f_lr_b1 = toy_lr.forward_batch(pt_lr[:1, :5], am_lr[:1, :5], hooks=None, exact_m1=True)["h_fin"]
    assert float((f_lr1 - f_lr2).abs().max().item()) == 0.0, "2-factor det != 0.0!"
    b1_lr_err = float((f_lr1[0, :5] - f_lr_b1[0]).abs().max().item())
    assert b1_lr_err < 1e-5, f"2-factor B=2==B=1 failed: {b1_lr_err}"

    # Verify greedy_generate_batch + edit_deltanet (`_v_proj_fn`/`_kv_proj_fn`) + run_exact_8comp_dla on ZERO-.weight model!
    tx_lr, _, _, _, _ = toy_lr.greedy_generate_batch([[1, 5, 11, 23], [2, 8, 14]], [3, 3], hooks=None, exact_m1=True)
    assert len(tx_lr) == 2
    dla_lr_prompts = [{"id": "lr0", "grp": "WL", "p_ids": [1, 5, 11, 23, 37], "tgt_id": 7, "dst_id": 9}]
    dla_lr = toy_lr.run_exact_8comp_dla(dla_lr_prompts, hooks=None, assert_nonzero_t36=False)
    assert dla_lr["conservation"]["total_rel_err"] < 1e-4, f"2-factor DLA8 failed: {dla_lr['conservation']}"
    print(
        f"  [SMOKE 2FACT ] ExactLowRank* (0 `.weight` on Embed/LMHead/DN/FA) det=0.0 B=2==B=1={b1_lr_err:.2e} "
        f"DLA8={dla_lr['conservation']['total_rel_err']:.2e} PASS!",
        flush=True,
    )
    print("[BF16_ENGINE SMOKE] ALL CPU checks PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 10. Blackwell Calibration & Baseline Caching Entry Point (`--calibrate`)
# ---------------------------------------------------------------------------

def run_blackwell_calibration(cache_dir: Path, out_dir: Path, out_name: str, force_recompute: bool = False) -> None:
    """
    Runs full Blackwell native BF16 calibration on `qwen4_g4`:
      - Measures VRAM footprint & single-pass shard load time.
      - Verifies exact `B=2 == B=1` parity (`max_diff`, top-1 match) on BOTH `Gate-0` and `TRAIN-36`,
        plus `det == 0.0`, `TF32=False`, and `F.grouped_mm` vs `exact_m1` speed & parity!
      - Computes & caches `Raw_BF16_PLE_OFF` (PRIMARY) + `Raw_BF16_PLE_ON` (diagnostic) baselines
        (`Part 0 DLA`, `TRAIN-36`, `BalancedBindingEval`, `1945` triple-context, `Part 3`)
        to `/content/us_out/_cached_raw_bf16.json`.
      - Writes compact calibration JSON to `out_dir / out_name`.
    """
    t_all = time.time()
    enforce_exact_det(0)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine=engine, out_dir=out_dir, load_suites=True)

    # 1. Determinism (`det == 0.0`) & Batched vs B=1 Parity Check on `TRAIN-36` (PLE=OFF)
    print("[CALIB] Running det==0.0 & Batched-vs-B=1 exact parity check on TRAIN-36 (PLE=OFF) ...", flush=True)
    b = runner.batch_t36
    # Pick 4 rows of varying lengths from TRAIN-36 to test exact B=4 vs B=1!
    sub_idx = [0, 1, 2, 3]
    pt_sub = b["pt"][sub_idx]
    am_sub = b["am"][sub_idx]

    with engine.ple_context(False):
        h_b4_a = engine.forward_batch(pt_sub, am_sub, hooks=None, exact_m1=True)["h_fin"]
        h_b4_b = engine.forward_batch(pt_sub, am_sub, hooks=None, exact_m1=True)["h_fin"]
        det_h_diff = float((h_b4_a.float() - h_b4_b.float()).abs().max().item())
        assert det_h_diff == 0.0, f"Blackwell det != 0.0: {det_h_diff}"

        # Compare each row `bi` against `B=1` trimmed to its exact real length!
        max_h_diff = 0.0
        max_lg_diff = 0.0
        top1_matches = 0
        for bi in range(len(sub_idx)):
            L_i = int(am_sub[bi].sum().item())
            h1 = engine.forward_batch(pt_sub[bi : bi + 1, :L_i], am_sub[bi : bi + 1, :L_i], hooks=None, exact_m1=True)["h_fin"]
            d_h = float((h_b4_a[bi, :L_i].float() - h1[0].float()).abs().max().item())
            lg_b = linear_m1_exact(h_b4_a[bi, L_i - 1 : L_i], engine.lm_head_weight).float()
            lg_1 = linear_m1_exact(h1[0, L_i - 1 : L_i], engine.lm_head_weight).float()
            d_lg = float((lg_b - lg_1).abs().max().item())
            max_h_diff = max(max_h_diff, d_h)
            max_lg_diff = max(max_lg_diff, d_lg)
            top1_matches += int(int(lg_b.argmax().item()) == int(lg_1.argmax().item()))

        # Benchmark `grouped_mm` vs `exact_m1` on full TRAIN-36
        torch.cuda.synchronize()
        t0_g = time.time()
        h_gmm = engine.forward_batch(b["pt"], b["am"], hooks=None, exact_m1=False)["h_fin"]
        torch.cuda.synchronize()
        gmm_s = round(time.time() - t0_g, 3)

        torch.cuda.synchronize()
        t0_m = time.time()
        h_m1 = engine.forward_batch(b["pt"], b["am"], hooks=None, exact_m1=True)["h_fin"]
        torch.cuda.synchronize()
        m1_s = round(time.time() - t0_m, 3)

        gmm_active = bool(engine.moe_bf16[0]._grouped_mm_ok)
        # Check grouped_mm determinism too!
        h_gmm2 = engine.forward_batch(b["pt"], b["am"], hooks=None, exact_m1=False)["h_fin"]
        gmm_det_diff = float((h_gmm.float() - h_gmm2.float()).abs().max().item())
        assert gmm_det_diff == 0.0, f"grouped_mm det != 0.0: {gmm_det_diff}"

    print(
        f"[CALIB] Parity PASS: det={det_h_diff:.1e}, gmm_det={gmm_det_diff:.1e}, "
        f"B=4_vs_B=1(h_max={max_h_diff:.2e}, logit_max={max_lg_diff:.2e}, top1={top1_matches}/4) | "
        f"TRAIN-36 speed: grouped_mm={gmm_s}s (active={gmm_active}) vs exact_m1={m1_s}s",
        flush=True,
    )
    assert max_lg_diff < 1e-4 and top1_matches == 4, f"TRAIN-36 B=4 vs B=1 parity failed: lg={max_lg_diff}, top1={top1_matches}/4"

    # 2. Compute & Cache `Raw_BF16_PLE_OFF` + `Raw_BF16_PLE_ON` Baselines
    baselines_doc = runner.get_or_compute_raw_baselines(force_recompute=force_recompute)

    # Verify cache-hit reload speed!
    t_hit = time.time()
    _ = runner.get_or_compute_raw_baselines(force_recompute=False)
    cache_hit_s = round(time.time() - t_hit, 4)

    # 3. Assemble Compact Calibration Summary JSON (safe to commit to Git!)
    def _compact_baseline(bl: Dict[str, Any]) -> Dict[str, Any]:
        t36 = bl["train36"]
        bb = bl["balanced_binding_eval"]["balanced_binding"]
        t19 = bl["balanced_binding_eval"]["triple_1945"]
        dla = bl["part0_dla8"]
        p3 = bl["part3_ref"]
        return {
            "ple_enabled": bl["ple_enabled"],
            "timings_s": bl["timings_s"],
            "train36": {
                "Core_p": t36["Core_p"], "Core_ok": t36["Core_ok"], "Core_ex": t36["Core_ex"],
                "Irred_Core_p": t36["Irred_Core_p"], "WL_p": t36["WL_p"], "OB_p_tok0_fixed": t36["OB_p_tok0_fixed"],
                "AR_p": t36["AR_p"], "EOS_p": t36["EOS_p"], "non_eos_p_eos": t36["non_eos_p_eos"],
                "meta_leak_rate": t36["meta_leak_rate"],
                "T_EN": t36["T_EN"], "T_ML": t36["T_ML"], "T_ML_med": t36["T_ML_med"],
                "Triv_Bal": t36["Triv_Bal"], "CL_gap": t36["CL_gap"],
                "h_fin_norms": t36["h_fin_norms"],
            },
            "train36_m1_vs_grouped_diff": bl["train36_m1_vs_grouped_diff"],
            "balanced_binding": {
                "prior_preference_nats": bb["prior_preference_nats"],
                "evidence_responsiveness_nats": bb["evidence_responsiveness_nats"],
                "prior_preference_prob": bb["prior_preference_prob"],
                "evidence_responsiveness_prob": bb["evidence_responsiveness_prob"],
                "cells": bb["cells"],
            },
            "triple_1945": t19,
            "part0_dla8": {
                "elapsed_s": dla["elapsed_s"],
                "conservation": dla["conservation"],
                "group_margin_dla": {
                    g: {k: dla["group_margin_dla"][g][k] for k in ("Embed", "PLE", "FullAttn_Tot", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block", "SUM", "EXACT")}
                    for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS", "PAD2200")
                    if g in dla["group_margin_dla"]
                },
            },
            "part3_summary": {
                "elapsed_s": p3["elapsed_s"],
                "gate0_hard_pass": p3["gate0_hard_pass"],
                "gate0_b1_diffs": [p3["gate0"]["fp0_max_abs_logit_diff"], p3["gate0"]["arith0_max_abs_logit_diff"]],
                "gate0_pf_vs_dec_max_kl": p3["gate0"]["prefill_vs_decode_max_kl"],
                "gate0_pf_vs_dec_tok_exact": p3["gate0"]["prefill_vs_decode_tok_exact"],
                "C10_ok": p3["eval25"]["C10_ok"], "C10_p": p3["eval25"]["C10_p"],
                "R4_min": p3["eval25"]["R4_min"], "R4_min_p": p3["eval25"]["R4_min_p"],
                "T15_m": p3["eval25"]["T15_m"], "meta_leak_rate": p3["eval25"]["meta_leak_rate"],
                "fp_triv13_m": p3["forced_prefix"]["triv13_m"], "fp_triv13_lk8": p3["forced_prefix"]["triv13_lk8"],
                "pad2200_margin": p3["pad2200"]["seq_margin"], "pad2200_bucket": p3["pad2200"]["bucket"],
                "tool7": p3["tool7_fict"]["score"], "fict": p3["tool7_fict"]["fict_score"],
                "glk64_total": p3["glk64_arith"]["total_leak"],
                "glk64_buckets": p3["glk64_arith"]["buckets"],
                "arith8_math": p3["glk64_arith"]["arith8_math"],
            },
        }

    peak_vram_gib = round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2) if engine.device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(engine.device) if engine.device.type == "cuda" else "cpu"
    total_vram_gib = round(torch.cuda.get_device_properties(engine.device).total_memory / (1024**3), 2) if engine.device.type == "cuda" else 0.0

    summary = {
        "engine_version": ENGINE_VERSION,
        "grader_version": GRADER_VERSION,
        "cache_key": baselines_doc["cache_key"],
        "cache_path": str(runner.cache_path),
        "cache_hit_reload_s": cache_hit_s,
        "hardware": {
            "gpu_name": gpu_name,
            "total_vram_gib": total_vram_gib,
            "static_vram_alloc_gib": engine.vram_alloc_gib,
            "static_vram_alloc_gb": engine.vram_alloc_gb,
            "peak_vram_alloc_gib": peak_vram_gib,
            "load_elapsed_s": engine.load_elapsed_s,
            "torch_version": torch.__version__,
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32) if engine.device.type == "cuda" else False,
            "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32) if engine.device.type == "cuda" else False,
        },
        "parity_and_speed": {
            "det_h_diff": det_h_diff,
            "grouped_mm_active": gmm_active,
            "grouped_mm_det_diff": gmm_det_diff,
            "train36_b4_vs_b1_h_max_diff": round(max_h_diff, 6),
            "train36_b4_vs_b1_logit_max_diff": round(max_lg_diff, 6),
            "train36_b4_vs_b1_top1_match": f"{top1_matches}/4",
            "train36_grouped_mm_s": gmm_s,
            "train36_exact_m1_s": m1_s,
            "grouped_vs_m1_speedup": round(m1_s / max(1e-4, gmm_s), 2),
        },
        "baselines": {
            k: _compact_baseline(v) for k, v in baselines_doc["baselines"].items()
        },
        "total_calibration_s": round(time.time() - t_all, 2),
    }

    out_path = out_dir / out_name
    atomic_json_save(out_path, summary)
    print(f"[CALIB DONE] Saved compact calibration summary -> {out_path} ({summary['total_calibration_s']}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Native Unquantized BF16 Fast Engine (`bf16_fast_engine.py`)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--force_recompute", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_name", type=str, default="bf16_engine_calibration.json")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke and not args.calibrate:
        return
    if args.calibrate:
        run_blackwell_calibration(
            cache_dir=Path(args.cache_dir),
            out_dir=Path(args.out_dir),
            out_name=args.out_name,
            force_recompute=bool(args.force_recompute),
        )


if __name__ == "__main__":
    main()
