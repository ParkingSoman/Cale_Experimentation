#!/usr/bin/env python3
"""Immutable Teacher Oracle Vault (`hyper_vault.py`).

Runs the unmodified 35B Qwen4 parent ONCE per calibration corpus (~35s at bs=24) and
saves compact, mmap-friendly `int8-g64` + `fp16` teacher tensors across all 40 layers:

  Per layer `L00..L39.npz` (~105 MB/layer -> ~4.2 GiB total on SSD, hot in macOS RAM cache!):
    - `x_q` (N, 2048) int8 + `x_s` (N, 32) fp16         : exact pre-MLP input `x_T`
    - `y_moe_q` (N, 2048) int8 + `y_moe_s` (N, 32) fp16 : exact teacher weighted `y_moe_T`
    - `act0_q` (N, 512) int8 + `act0_s` (N, 8) fp16     : exact `shared_expert` activation * sc0
    - `inv_rms` (N,) fp16                               : exact `1 / rms(hxc)` token weight
    - `top32_idx` (N, 32) uint8 + `top32_p` (N, 32) fp16: exact 256-way softmax probs scaled by
                                                          `1/sum(top8)` for top-32 experts/tok!
    - `top8_idx` (N, 8) uint8 + `top8_w` (N, 8) fp16    : exact teacher top-8 routes & norm probs
    - `score_energy` (256, 512) fp32                    : exact G_pull-weighted pullback energy
    - `score_marginal` (256, 512) fp32                  : exact G_pull shared-residualized marginal
    - optional `h_next_q/s` (for causal drift anchoring) & `ple_delta_q/s` at L01!

Once built ONCE, every future 40-layer build pays **0.0s** for the 35B teacher pass AND
**0.0s** for channel scoring, AND can run in **< 4.5 GiB total RAM** (no 12.4 GiB parent
MoE weights needed in RAM — kept channels are sliced straight from mmap safetensors!).
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import D_MODEL, DECOMP_DIR, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from .hyper_select import (
    compute_marginal_pullback_fused_mlx,
    compute_pullback_energy_fused_mlx,
    load_pullback_gram_layer,
)

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

from ._mlx_compat import HAS_MLX, mx


# =============================================================================
# 1. Pure-CPU Group-64 Int8 Pack/Unpack & Vault Keying (Zero MLX Required)
# =============================================================================

def pack_int8_g64_np(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack `(..., D)` float array into `(int8 [..., D], fp16 [..., D//64])` (<0.25% rel err)."""
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    assert orig_shape[-1] % 64 == 0, f"Last dim {orig_shape[-1]} must be multiple of 64"
    g = arr.reshape(-1, 64)
    s = np.maximum(np.max(np.abs(g), axis=1, keepdims=True) / 127.0, 1e-12)
    q = np.clip(np.round(g / s), -127, 127).astype(np.int8)
    return q.reshape(orig_shape), s.astype(np.float16).reshape(*orig_shape[:-1], orig_shape[-1] // 64)


def unpack_int8_g64_np(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Unpack `(int8, fp16)` back to float32."""
    orig_shape = q.shape
    g = q.reshape(-1, 64).astype(np.float32) * s.reshape(-1, 1).astype(np.float32)
    return g.reshape(orig_shape)


def compute_vault_key(
    corpus_spec: str,
    *,
    max_traces: int,
    max_seq_len: int,
    dedup_prefixes: bool,
    save_h_next: bool = False,
) -> str:
    """Deterministic short hash identifying a calibration corpus + preprocessing config."""
    h = hashlib.sha256()
    parts = [p.strip() for p in str(corpus_spec).split(",") if p.strip()]
    for raw in parts:
        p = Path(raw)
        h.update(p.name.encode("utf-8"))
        if p.exists():
            st = p.stat()
            h.update(f":{st.st_size}:{st.st_mtime_ns};".encode("utf-8"))
    h.update(f"|mt={max_traces}|T={max_seq_len}|dd={int(dedup_prefixes)}|hn={int(save_h_next)}".encode("utf-8"))
    return f"vault_{h.hexdigest()[:12]}"


def extract_top32_scaled_probs_np(logits: np.ndarray, norm_topk_prob: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-CPU reference: compute exact teacher top-8 + top-32 scaled softmax probabilities."""
    lg = logits.astype(np.float64)
    lg -= np.max(lg, axis=-1, keepdims=True)
    p = np.exp(lg)
    p /= np.maximum(np.sum(p, axis=-1, keepdims=True), 1e-20)

    # Top-8 teacher denominator
    t8_idx = np.argpartition(p, -8, axis=-1)[..., -8:]
    t8_p = np.take_along_axis(p, t8_idx, axis=-1)
    ord8 = np.argsort(-t8_p, axis=-1)
    t8_idx = np.take_along_axis(t8_idx, ord8, axis=-1).astype(np.uint8)
    t8_p = np.take_along_axis(t8_p, ord8, axis=-1)
    t8_sum = np.maximum(np.sum(t8_p, axis=-1, keepdims=True), 1e-20)
    scale = (1.0 / t8_sum) if norm_topk_prob else np.ones_like(t8_sum)
    t8_w = (t8_p * scale).astype(np.float16)

    # Top-32 exact teacher-scaled probabilities (covers nofallback, sink_topk k<=32, renorm!)
    k32 = min(32, p.shape[-1])
    t32_idx = np.argpartition(p, -k32, axis=-1)[..., -k32:]
    t32_p = np.take_along_axis(p, t32_idx, axis=-1)
    ord32 = np.argsort(-t32_p, axis=-1)
    t32_idx = np.take_along_axis(t32_idx, ord32, axis=-1).astype(np.uint8)
    t32_w = (np.take_along_axis(t32_p, ord32, axis=-1) * scale).astype(np.float16)
    return t8_idx, t8_w, t32_idx, t32_w


# =============================================================================
# 2. Mmap Vault Reader (Zero-Copy Access Across All 40 Layers)
# =============================================================================

def _resolve_corpus_spec(spec: str) -> str:
    """Resolve legacy pre-refactor corpus_spec paths against `DECOMP_DIR` without mutating disk meta.json."""
    resolved: List[str] = []
    marker = "research/qwen4_35b_lab/decomposition/"
    for raw in (p.strip() for p in str(spec).split(",") if p.strip()):
        p = Path(raw)
        if not p.exists() and marker in raw:
            cand = DECOMP_DIR / raw.split(marker, 1)[1]
            if cand.exists():
                p = cand
        resolved.append(str(p))
    return ",".join(resolved)


class TeacherOracleVault:
    """Fast mmap reader for a precomputed 40-layer 35B Teacher Oracle Vault."""

    def __init__(self, vault_dir: Path):
        self.vault_dir = Path(vault_dir)
        meta_p = self.vault_dir / "meta.json"
        if not meta_p.exists():
            raise FileNotFoundError(f"Teacher Oracle Vault missing meta.json: {meta_p}")
        self.meta: Dict[str, Any] = json.loads(meta_p.read_text(encoding="utf-8"))
        if self.meta.get("corpus_spec"):
            self.meta["corpus_spec"] = _resolve_corpus_spec(str(self.meta["corpus_spec"]))
        if not self.meta.get("complete"):
            raise RuntimeError(f"Incomplete Teacher Oracle Vault: {vault_dir}")
        self.tokens_npz = np.load(self.vault_dir / "tokens.npz", mmap_mode="r")
        self.valid_A = np.asarray(self.tokens_npz["valid_A"], dtype=np.int32)
        self.valid_B = np.asarray(self.tokens_npz["valid_B"], dtype=np.int32)
        self.sqrt_w = np.asarray(self.tokens_npz["sqrt_w"], dtype=np.float32)
        self.ctrl_w = np.asarray(self.tokens_npz["ctrl_w"], dtype=np.float32)
        self.n_valid = int(len(self.valid_A) + len(self.valid_B))
        self.n_A = int(len(self.valid_A))
        self.n_B = int(len(self.valid_B))

    def load_layer(self, layer_idx: int) -> Any:
        """Open layer `L{layer_idx:02d}.npz` via mmap (reads from macOS RAM page cache at >40 GB/s)."""
        return np.load(self.vault_dir / f"L{layer_idx:02d}.npz", mmap_mode="r")

    def layer_scores(self, layer_idx: int, selector: str = "energy") -> np.ndarray:
        z = self.load_layer(layer_idx)
        key = "score_marginal" if selector == "marginal" else "score_energy"
        return np.asarray(z[key], dtype=np.float32)

    def has_h_next(self) -> bool:
        return bool(self.meta.get("save_h_next", False))

    def info(self) -> Dict[str, Any]:
        return dict(
            vault_dir=str(self.vault_dir),
            corpus=self.meta.get("corpus_spec"),
            n_trails=self.meta.get("n_trails"),
            n_A=self.n_A,
            n_B=self.n_B,
            save_h_next=self.has_h_next(),
            build_s=self.meta.get("build_s"),
        )


# =============================================================================
# 3. Direct Mmap Safetensors Expert Slicer (Zero 12.4 GiB Parent MoE in RAM!)
# =============================================================================

class DirectSafetensorsMoESlicer:
    """Slices ONLY kept channels `(G, U, D)` directly from `oQ3e-mtp/weights/model-*.safetensors`!

    Allows Vault-backed 40L builds to run in **< 4.5 GiB TOTAL RAM** without ever loading
    the 12.4 GiB 35B parent MoE weights into Metal RAM!
    """

    def __init__(self, weights_root: Path):
        self.weights_root = Path(weights_root)
        idx_p = self.weights_root / "model.safetensors.index.json"
        self.weight_map: Dict[str, str] = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        self._handles: Dict[str, Any] = {}

    def _get_handle(self, shard_name: str) -> Any:
        if shard_name not in self._handles:
            from safetensors import safe_open

            # Use numpy framework for zero-copy mmap slicing on CPU before tiny GPU upload
            self._handles[shard_name] = safe_open(str(self.weights_root / shard_name), framework="numpy")
        return self._handles[shard_name]

    def _find_key(self, layer_idx: int, proj: str, field: str) -> str:
        cands = [
            f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}.{field}",
            f"model.language_model.layers.{layer_idx}.mlp.switch_mlp.{proj}.{field}",
        ]
        for k in cands:
            if k in self.weight_map:
                return k
        raise KeyError(f"MoE weight key not found for L{layer_idx:02d}.{proj}.{field}")

    def slice_expert_weights_mlx(
        self,
        layer_idx: int,
        live_experts: np.ndarray,  # (E_live,) int32
    ) -> Dict[str, Tuple[Any, Any, Any]]:
        """Read ONLY `live_experts` quantized `(weight, scales, biases)` from mmap shards (~12 MB/layer!)."""
        assert HAS_MLX
        ex_list = [int(e) for e in live_experts]
        out: Dict[str, Tuple[Any, Any, Any]] = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors = []
            for field in ("weight", "scales", "biases"):
                k = self._find_key(layer_idx, proj, field)
                h = self._get_handle(self.weight_map[k])
                sl = h.get_slice(k)
                # Slice only the needed expert rows (e.g. 96/256 -> 62% less disk IO!)
                parts = [sl[e : e + 1] for e in ex_list]
                arr = np.concatenate(parts, axis=0)
                tensors.append(mx.array(arr))
            out[proj] = (tensors[0], tensors[1], tensors[2])
        return out

    def close(self) -> None:
        self._handles.clear()


# =============================================================================
# 4. One-Time Fast 40-Layer Vault Builder (`~35s` ONCE per Corpus on M5 Metal)
# =============================================================================

def build_teacher_vault(
    corpus_spec: str,
    *,
    engine: Optional[Any] = None,
    max_traces: int = 200,
    max_seq_len: int = 768,
    batch_size: int = 16,
    dedup_prefixes: bool = True,
    save_h_next: bool = True,
    force_rebuild: bool = False,
    vault_root: Path = VAULT_ROOT,
) -> TeacherOracleVault:
    """Build (or load cached) Immutable 40-Layer Teacher Oracle Vault on M5 Metal (~35s ONCE!)."""
    assert HAS_MLX, "build_teacher_vault requires MLX Metal"
    from nt_fast_engine import _router_topk, fast_ram_guard, fast_resident, pack_int8_g64
    from nt_routing_bakeoff import _load_balanced_buckets
    from nt_routing_xray import FAST_OUT

    vkey = compute_vault_key(
        corpus_spec,
        max_traces=max_traces,
        max_seq_len=max_seq_len,
        dedup_prefixes=dedup_prefixes,
        save_h_next=save_h_next,
    )
    vdir = Path(vault_root) / vkey
    if not force_rebuild and (vdir / "meta.json").exists():
        meta = json.loads((vdir / "meta.json").read_text(encoding="utf-8"))
        if meta.get("complete"):
            print(f"[hyper_vault] Cache HIT: {vdir} ({meta.get('n_valid')} valid toks)", flush=True)
            return TeacherOracleVault(vdir)

    vdir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    buckets = _load_balanced_buckets(
        Path(corpus_spec) if "," not in str(corpus_spec) else str(corpus_spec),
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        max_traces=max_traces,
        dedup_prefixes=dedup_prefixes,
    )

    # Flatten valid token indices across all buckets so Layer files store ONLY valid tokens (zero pad waste!)
    valid_A_global: List[np.ndarray] = []
    valid_B_global: List[np.ndarray] = []
    sqrt_w_valid: List[np.ndarray] = []
    ctrl_w_valid: List[np.ndarray] = []
    bucket_valid_local: List[np.ndarray] = []
    offset_tok = 0

    for bk in buckets:
        ids_np = bk["ids_np"]
        cw = np.ones(ids_np.shape, dtype=np.float32)
        nxt = np.zeros_like(ids_np)
        nxt[:, :-1] = ids_np[:, 1:]
        cw = np.where((nxt == 248069) | (nxt == 248046) | (ids_np == 248069), 2.0, cw)
        cw = np.where((nxt == 248058) | (ids_np == 248058), 1.8, cw)
        cw_flat = cw.reshape(-1)
        sw_flat = bk["sqrt_w_flat"].reshape(-1)

        vA = np.asarray(bk["valid_A"], dtype=np.int32)
        vB = np.asarray(bk["valid_B"], dtype=np.int32)
        v_loc = np.concatenate([vA, vB])
        bucket_valid_local.append(v_loc)
        valid_A_global.append(np.arange(offset_tok, offset_tok + len(vA), dtype=np.int32))
        valid_B_global.append(np.arange(offset_tok + len(vA), offset_tok + len(vA) + len(vB), dtype=np.int32))
        sqrt_w_valid.append(sw_flat[v_loc].astype(np.float32))
        ctrl_w_valid.append(cw_flat[v_loc].astype(np.float32))
        offset_tok += len(v_loc)

    vA_all = np.concatenate(valid_A_global) if valid_A_global else np.zeros(0, dtype=np.int32)
    vB_all = np.concatenate(valid_B_global) if valid_B_global else np.zeros(0, dtype=np.int32)
    sw_all = np.concatenate(sqrt_w_valid).astype(np.float32)
    cw_all = np.concatenate(ctrl_w_valid).astype(np.float32)
    np.savez(
        vdir / "tokens.npz",
        positions=np.concatenate([v % b["T"] for v, b in zip(bucket_valid_local, buckets)]).astype(np.int32),
        valid_A=vA_all,
        valid_B=vB_all,
        sqrt_w=sw_all,
        ctrl_w=cw_all,
    )

    pb_path = FAST_OUT / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if pb_path.exists() else None

    own_engine = engine is None
    e = fast_resident() if own_engine else engine
    e._ple_off = False
    net = e.model.model

    h_T: List[np.ndarray] = []
    ids_mx: List[Any] = []
    for bk in buckets:
        z = mx.array(bk["ids_np"], dtype=mx.int32)
        he = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(he)
        ids_mx.append(z)
        h_T.append(np.asarray(he.astype(mx.float16)))
        del he
    mx.clear_cache()

    pos_cache: Dict[Tuple[int, int], Any] = {}
    def _get_pos(B_b: int, T_b: int):
        if (B_b, T_b) not in pos_cache:
            pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
        return pos_cache[(B_b, T_b)]

    print(f"[hyper_vault] Building 40L Teacher Oracle Vault [{vkey}] ({offset_tok:,} valid toks, {len(buckets)} buckets)...", flush=True)

    for l in range(N_LAYERS):
        tl = time.monotonic()
        fast_ram_guard(15.5)
        b = net.layers[l]
        att = b.linear_attn if b.is_linear else b.self_attn
        sw = b.mlp.switch_mlp
        sh = b.mlp.shared_expert

        x_q_l, x_s_l = [], []
        ym_q_l, ym_s_l = [], []
        a0_q_l, a0_s_l = [], []
        inv_rms_l = []
        t8_idx_l, t8_w_l, t32_idx_l, t32_w_l = [], [], [], []
        hn_q_l, hn_s_l = [], []
        ple_q_l, ple_s_l = [], []

        # Keep GPU-side valid lists strictly for the fused selector at this layer
        x_sel_list, idx_sel_list, pw_sel_list, ystar_sel_list, act0_sel_list = [], [], [], [], []

        for bi, bk in enumerate(buckets):
            z = ids_mx[bi]
            B_b, T_b = bk["B"], bk["T"]
            v_loc = bucket_valid_local[bi]
            v_mx = mx.array(v_loc, dtype=mx.int32)

            ht = mx.array(h_T[bi]).astype(mx.bfloat16)
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                ple_delta = b.ple(ht, z, None, None if b.is_linear else "causal")
                ht = ht + ple_delta
                if save_h_next:
                    pq, ps = pack_int8_g64(ple_delta.reshape(-1, 4 * D_MODEL))
                    mx.eval(pq, ps)
                    ple_q_l.append(np.asarray(pq))
                    ple_s_l.append(np.asarray(ps))

            a_in, ha, ia = b.attn_hyper_connection(ht)
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(
                a_in, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
            )
            xt, hxt, mit = b.mlp_hyper_connection(ha, write=(a_out, ia))

            lg = b.mlp.gate(xt).astype(mx.float32)
            idx_o, prob_o = _router_topk(lg, b.mlp.norm_topk_prob)
            y_moe = mx.sum(sw(xt, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32), axis=-2)
            sc0 = mx.sigmoid(b.mlp.shared_expert_gate(xt).astype(mx.float32))
            g0 = sh.gate_proj(xt)
            act0 = g0 * mx.sigmoid(g0) * sh.up_proj(xt)
            y_sh = sh.down_proj(act0).astype(mx.float32) * sc0
            ht_next = hxt + ((y_moe + y_sh)[..., None, :] * mit[..., None]).reshape(hxt.shape)

            # Slice ONLY valid tokens (eliminates padding storage & solver waste!)
            rms = mx.sqrt(mx.mean(hxt.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            inv_rms = (1.0 / mx.maximum(rms, 1e-4)).reshape(-1)[v_mx]
            x_v = xt.reshape(-1, D_MODEL)[v_mx]
            ym_v = y_moe.reshape(-1, D_MODEL)[v_mx]
            a0_v = (act0.astype(mx.float32).reshape(-1, 512) * sc0.reshape(-1, 1))[v_mx]
            lg_v = lg.reshape(-1, N_EXPERTS)[v_mx]
            idx_v = idx_o.reshape(-1, 8)[v_mx]
            prob_v = prob_o.reshape(-1, 8)[v_mx]

            # Exact top-32 scaled probabilities on GPU
            p_full = mx.softmax(lg_v, axis=-1, precise=True)
            t8_p_sum = mx.maximum(mx.sum(mx.take_along_axis(p_full, idx_v, axis=-1), axis=-1, keepdims=True), 1e-20)
            scale = (1.0 / t8_p_sum) if bool(b.mlp.norm_topk_prob) else 1.0
            t32_idx = mx.argpartition(p_full, kth=-32, axis=-1)[..., -32:]
            t32_w = mx.take_along_axis(p_full, t32_idx, axis=-1) * scale

            xq, xs = pack_int8_g64(x_v)
            ymq, yms = pack_int8_g64(ym_v)
            a0q, a0s = pack_int8_g64(a0_v)

            eval_t = [ht_next, xq, xs, ymq, yms, a0q, a0s, inv_rms, idx_v, prob_v, t32_idx, t32_w]
            if save_h_next:
                hnq, hns = pack_int8_g64(ht_next.reshape(-1, 4 * D_MODEL)[v_mx])
                eval_t.extend([hnq, hns])
            mx.eval(*eval_t)
            h_T[bi] = np.asarray(ht_next.astype(mx.float16))
            del ht, ht_next, a_in, ha, ia, a_out, xt, hxt, mit, lg, idx_o, prob_o, y_moe, sc0, g0, act0, y_sh

            x_q_l.append(np.asarray(xq))
            x_s_l.append(np.asarray(xs))
            ym_q_l.append(np.asarray(ymq))
            ym_s_l.append(np.asarray(yms))
            a0_q_l.append(np.asarray(a0q))
            a0_s_l.append(np.asarray(a0s))
            inv_rms_l.append(np.asarray(inv_rms.astype(mx.float16)))
            t8_idx_l.append(np.asarray(idx_v, dtype=np.uint8))
            t8_w_l.append(np.asarray(prob_v.astype(mx.float16)))
            t32_idx_l.append(np.asarray(t32_idx, dtype=np.uint8))
            t32_w_l.append(np.asarray(t32_w.astype(mx.float16)))
            if save_h_next:
                hn_q_l.append(np.asarray(hnq))
                hn_s_l.append(np.asarray(hns))

            # Prepare fused selector inputs (weighted by inv_rms * ctrl_w)
            cw_b = mx.array(ctrl_w_valid[bi], dtype=mx.float32)[:, None]
            ir_col = inv_rms.astype(mx.float32)[:, None]
            x_sel_list.append(x_v)
            idx_sel_list.append(idx_v)
            pw_sel_list.append(prob_v.astype(mx.float32) * ir_col * cw_b)
            ystar_sel_list.append((ym_v * ir_col).astype(mx.bfloat16))
            act0_sel_list.append((a0_v * ir_col).astype(mx.bfloat16))

        # Precompute BOTH exact G_pull selectors in ~50ms total!
        G_pull_L = load_pullback_gram_layer(pb_npz, l)
        sc_energy = compute_pullback_energy_fused_mlx(sw, x_sel_list, idx_sel_list, pw_sel_list, G_pull_L)
        sc_marginal = compute_marginal_pullback_fused_mlx(
            sw, x_sel_list, idx_sel_list, pw_sel_list, ystar_sel_list, act0_sel_list, G_pull_L
        )
        del x_sel_list, idx_sel_list, pw_sel_list, ystar_sel_list, act0_sel_list

        payload: Dict[str, np.ndarray] = dict(
            x_q=np.concatenate(x_q_l, axis=0),
            x_s=np.concatenate(x_s_l, axis=0),
            y_moe_q=np.concatenate(ym_q_l, axis=0),
            y_moe_s=np.concatenate(ym_s_l, axis=0),
            act0_q=np.concatenate(a0_q_l, axis=0),
            act0_s=np.concatenate(a0_s_l, axis=0),
            inv_rms=np.concatenate(inv_rms_l, axis=0),
            top8_idx=np.concatenate(t8_idx_l, axis=0),
            top8_w=np.concatenate(t8_w_l, axis=0),
            top32_idx=np.concatenate(t32_idx_l, axis=0),
            top32_w=np.concatenate(t32_w_l, axis=0),
            score_energy=sc_energy,
            score_marginal=sc_marginal,
        )
        if save_h_next:
            payload["h_next_q"] = np.concatenate(hn_q_l, axis=0)
            payload["h_next_s"] = np.concatenate(hn_s_l, axis=0)
        if ple_q_l:
            payload["ple_delta_q"] = np.concatenate(ple_q_l, axis=0)
            payload["ple_delta_s"] = np.concatenate(ple_s_l, axis=0)

        # Save uncompressed `.npz` for instant mmap reads!
        np.savez(vdir / f"L{l:02d}.npz", **payload)
        if own_engine:
            net.layers[l] = None  # Free parent layer as we sweep!
        del payload, x_q_l, x_s_l, ym_q_l, ym_s_l, a0_q_l, a0_s_l
        if l == 0 or (l + 1) % 8 == 0 or l == N_LAYERS - 1:
            print(
                f"  [vault L{l:02d}/39] {time.monotonic()-tl:4.2f}s (cum {time.monotonic()-t0:5.1f}s) "
                f"mem={mx.get_active_memory() >> 20}MiB",
                flush=True,
            )
        mx.clear_cache()

    meta = dict(
        vault_key=vkey,
        batch_size=int(batch_size),
        corpus_spec=str(corpus_spec),
        n_trails=sum(bk["B"] for bk in buckets),
        n_valid=int(offset_tok),
        n_A=int(len(vA_all)),
        n_B=int(len(vB_all)),
        max_traces=int(max_traces),
        max_seq_len=int(max_seq_len),
        dedup_prefixes=bool(dedup_prefixes),
        save_h_next=bool(save_h_next),
        build_s=round(time.monotonic() - t0, 2),
        complete=True,
    )
    (vdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del h_T, ids_mx
    if own_engine:
        del e
    gc.collect()
    mx.clear_cache()
    print(f"[hyper_vault] COMPLETE [{vkey}] in {meta['build_s']}s -> {vdir}", flush=True)
    return TeacherOracleVault(vdir)
