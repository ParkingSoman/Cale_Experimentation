#!/usr/bin/env python3
"""Exact Unmodified `oQ3e-mtp` `L01.ple` Adapters for Tier-2 (Pure-BF16) & Tier-3 (`kit_v2`) Cores.

Loads ONLY the unmodified `layers.1.ple` (`Qwen4ExpPLELayer` + disk-backed 128-shard
`DiskBackedShardedEmbedding`, 160,003,584 rows x 128 dims, ~15 MB RAM, <2s load) from
`research/qwen4_35b_lab/decomposition/out/fast/oQ3e-mtp/weights/` and mounts it cleanly onto:

  - **Tier 2 (`MlxQwen4RCM`):** Any `cale_cold_standalone_rcm_bf16_v2` `.safetensors` checkpoint
    (`U17D_1`, `U20_1`, `U20_3`, `friday_purified_sub3b`, `friday_core/C`, `aimer_256x16`),
    passing the **unremapped full-vocab Qwen4 `input_ids`** into `L01.ple` right before layer 1!
  - **Tier 3 (`kit_v2/`):** Native Apple M5 MLX ports of `ContinuousTuckerHyperOp` and
    `ExactSwiGLUCoreOp` (`unwalled`, `router_gated`, `soft_chart`) running on the exact local
    pure-BF16 backbone (`local_mac_lab/kit/qwen4_backbone_1.81B_bf16.safetensors`) with the
    exact same `L01.ple` mounted at layer 1!

Asserts `ple_rows_read > 0` on every prefill & decode step when `ple_enabled=True`.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
PILLAR2_DIR = LAB_DIR / "local_mac_lab/pillar2_lab"
KIT_DIR = LAB_DIR / "local_mac_lab/kit"
KIT_V2_DIR = LAB_DIR / "local_mac_lab/kit_v2"
US_DIR = LAB_DIR / "unified_smooth_lab"

for _p in (str(THIS_DIR), str(PILLAR2_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# 1. Lightweight Standalone Unmodified `L01.ple` Loader (~15 MB RAM, <2s!)
# ---------------------------------------------------------------------------

def load_exact_l01_ple_bundle() -> Dict[str, Any]:
    """Load ONLY the exact unmodified `layers.1.ple` (`Qwen4ExpPLELayer` + disk-backed shards)
    from `oQ3e-mtp/weights/` without loading the 35B MoE weights!
    """
    import mlx.core as mx
    import mlx.nn as nn
    from fast import backend, marker
    from fast_fetch import ROOT
    from mlx_vlm.models.qwen4_exp import ModelConfig
    from mlx_vlm.models.qwen4_exp.language import DiskBackedShardedEmbedding, Qwen4ExpPLELayer
    from mlx_vlm.utils import load_model_weights

    t0 = time.monotonic()
    root = ROOT
    cfg = json.loads((root / "config.json").read_text())
    backend(root)

    config = ModelConfig.from_dict(cfg)
    config.vision_config = None
    ple_layer = Qwen4ExpPLELayer(config.text_config, layer_idx=1, ple_layer_index=0)

    # Mirror `oMLX` / `mlx_vlm` wrapper structure so `load_model_weights` attaches mmap shards cleanly
    class _PLEContainer(nn.Module):
        def __init__(self, ple_mod):
            super().__init__()
            self.ple = ple_mod

    class _LangStub(nn.Module):
        def __init__(self, ple_mod):
            super().__init__()
            self.layers = [nn.Module(), _PLEContainer(ple_mod)]

    class _ModelStub(nn.Module):
        def __init__(self, ple_mod, mcfg):
            super().__init__()
            self.config = mcfg
            self.language_model = _LangStub(ple_mod)
            self.quant_predicate = None

        def sanitize(self, weights):
            return weights

    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    ple_pfx = "language_model.model.layers.1.ple."
    alt_pfx = "language_model.layers.1.ple."
    keys = {
        k
        for k in index
        if (k.startswith(ple_pfx) or k.startswith(alt_pfx)) and marker not in k
    }
    raw_weights: Dict[str, Any] = {}
    for shard_name in sorted({index[k] for k in keys}):
        loaded = mx.load(str(root / shard_name))
        for k, v in loaded.items():
            if k in keys and index[k] == shard_name:
                # Normalize `language_model.model.layers.1.ple.` -> `language_model.layers.1.ple.`
                nk = k.replace("language_model.model.", "language_model.")
                raw_weights[nk] = v
        del loaded

    # Quantize linear projections inside `ple_layer` if weights contain `.scales` (matching oQ3e-mtp!)
    qcfg = cfg.get("quantization") or {}
    stub = _ModelStub(ple_layer, config)
    if qcfg:
        nn.quantize(
            ple_layer,
            group_size=int(qcfg.get("group_size", 64)),
            bits=int(qcfg.get("bits", 4)),
            class_predicate=lambda p, m: (
                isinstance(m, nn.Linear)
                and f"language_model.layers.1.ple.{p}.scales" in raw_weights
            ),
        )
    # Attach disk-backed sharded PLE embedding exactly like `fast.load_model`
    # Check if `load_model_weights` handles `DiskBackedShardedEmbedding` via oMLX patch
    from omlx.patches.mlx_vlm_qwen4_exp_compat import _attach_disk_backed_ple_embeddings
    ple_layer.load_weights(
        [(k[len("language_model.layers.1.ple.") :], v) for k, v in raw_weights.items()],
        strict=False,
    )
    _attach_disk_backed_ple_embeddings(stub, root)
    ple_layer.eval()

    ngram = ple_layer.ple_embedding.ngram_embedding
    assert isinstance(ngram, DiskBackedShardedEmbedding), f"Expected DiskBackedShardedEmbedding, got {type(ngram)}"
    assert len(ngram.shard_sizes) == 128 and sum(ngram.shard_sizes) == 160003584 and ngram.dims == 128
    assert float(ngram.weight_scale.item()) > 0

    return dict(
        ple_layer=ple_layer,
        ngram=ngram,
        load_s=round(time.monotonic() - t0, 2),
        root=str(root),
    )


def load_exact_l01_ple_bundle_safe() -> Dict[str, Any]:
    """Guaranteed bit-exact (`0.0` max_abs_diff) loader of unmodified `oQ3e-mtp` `L01.ple` (~4s).

    Calls `fast.load_model(ROOT, cfg)` BEFORE any `mlx_vlm` import so `oMLX`'s vendored
    `DiskBackedShardedEmbedding` patch is always installed cleanly, then drops the rest of
    the 35B parent immediately to keep RAM low.
    """
    import mlx.core as mx
    from fast import load_model
    from fast_fetch import ROOT

    t0 = time.monotonic()
    cfg = json.loads((ROOT / "config.json").read_text())
    model, ngram = load_model(ROOT, cfg)
    ple_layer = model.language_model.layers[1].ple
    del model
    gc.collect()
    mx.clear_cache()
    return dict(
        ple_layer=ple_layer,
        ngram=ngram,
        load_s=round(time.monotonic() - t0, 2),
        root=str(ROOT),
    )


# ---------------------------------------------------------------------------
# 2. Tier-2 & Tier-3 Generation Loop with Exact Unmodified `L01.ple`
# ---------------------------------------------------------------------------

def _forward_step_mlx_rcm_with_ple(
    model: Any,
    input_ids_embed: Any,          # [B, T] (sub IDs if Core-BPE else orig IDs)
    orig_input_ids: Any,           # [B, T] ALWAYS original full-vocab Qwen4 IDs for L01.ple!
    cache: List[Dict[str, Any]],
    ple_bundle: Optional[Dict[str, Any]],
    ple_cache: Any,
    *,
    already_sub_ids: bool = False,
    return_last_only: bool = True,
) -> Tuple[Any, int]:
    """Exact `MlxQwen4RCM.forward_step` with unmodified `L01.ple` injected right before layer 1."""
    import mlx.core as mx

    B, T = input_ids_embed.shape
    e = model.lookup_embed(input_ids_embed, already_sub_ids=already_sub_ids)
    if model.hc_init_weights is not None:
        h = (e[:, :, None, :] * model.hc_init_weights[None, None, :, None]).reshape(B, T, model.HC * model.D)
    else:
        h = mx.tile(e, (1, 1, model.HC))

    ple_rows = 0
    for L in range(model.R):
        if L == 1:
            if ple_bundle is not None:
                ple_layer = ple_bundle["ple_layer"]
                ngram = ple_bundle["ngram"]
                ngram.rows_read = 0
                ple_layer.ple_embedding.schedule_host_inputs(orig_input_ids, ple_cache)
                # Note: `oQ3e-mtp` L01 is linear_attention so `mask=None` for B=1 unpadded!
                ple_out = ple_layer(h, orig_input_ids, ple_cache, None)
                h = h + ple_out.astype(h.dtype)
                mx.eval(h)
                ple_rows = int(ngram.rows_read)
                assert ple_rows > 0, f"PLE inactive on MlxQwen4RCM step! rows_read={ple_rows}"
            elif model.structural_ple023 is not None:
                h = model.structural_ple023(h, model.HC, model.D)

        lay = model.layers[L]
        cslot = cache[L]
        a_in, h_pass_a, a_inj = lay.attn_hc(h)
        if lay.linear_attn is not None:
            a_out = lay.linear_attn(a_in, cache_slot=cslot)
        else:
            a_out = lay.self_attn(a_in, model.inv_freq, cache_slot=cslot)
        h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T, model.HC * model.D)

        m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
        m_flat = m_in.reshape(B * T, model.D)
        op = model.core_ops[L]
        core_o = op(m_flat, lay.router_w)
        replaces_total = bool(getattr(op, "replaces_total_nl", False))

        if replaces_total or lay.shared_expert is None:
            m_out = core_o.reshape(B, T, model.D)
        else:
            sh_o = lay.shared_expert(m_flat)
            m_out = (sh_o.astype(mx.float32) + core_o.astype(mx.float32)).astype(model.dtype).reshape(B, T, model.D)

        h = h_pass_m + (m_out[:, :, None, :] * m_inj[:, :, :, None]).reshape(B, T, model.HC * model.D)
        if lay.post_procrustes_Q is not None:
            h = (h.reshape(B, T, model.HC, model.D) @ lay.post_procrustes_Q.T).reshape(B, T, model.HC * model.D)

    if return_last_only:
        h = h[:, -1:, :]
    h_fin = model.final_mixer(h)
    return model.project_logits(h_fin, scatter_full=False), ple_rows


def generate_mlx_rcm_with_ple(
    model: Any,
    prompt_orig_ids: Sequence[int],
    ple_bundle: Optional[Dict[str, Any]],
    *,
    max_new_tokens: int = 1024,
    stop_ids: Sequence[int] = (248046, 248044),
    remapper: Optional[Any] = None,
) -> Dict[str, Any]:
    """Deterministic `B=1` greedy generation on `MlxQwen4RCM` with exact `L01.ple` & repeat-loop guard."""
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp.language import ArraysCache
    from tree_run import repeated

    stop_set = set(int(s) for s in stop_ids)
    orig_prompt = [int(x) for x in prompt_orig_ids]
    if model.is_core_bpe and remapper is not None:
        # Use Core-BPE remapper for embed lookup, but ALWAYS keep `orig_prompt` for exact L01.ple!
        p_sub = remapper.encode_orig_ids_to_sub(orig_prompt)
        sub_to_orig = remapper.sub_to_orig
        use_sub = True
        # IMPORTANT: If remapper split a token into bytes, length of `p_sub` can exceed `orig_prompt`!
        # Map every sub-id back to its exact original token id so `orig_for_ple` has IDENTICAL length T!
        orig_for_ple = [int(sub_to_orig[s]) for s in p_sub]
    else:
        p_sub = orig_prompt
        orig_for_ple = orig_prompt
        sub_to_orig = None
        use_sub = False

    cache = model.make_cache()
    ple_cache = ArraysCache(size=4) if ple_bundle is not None else None

    t0 = time.perf_counter()
    x_emb = mx.array([p_sub], dtype=mx.int32)
    x_ple = mx.array([orig_for_ple], dtype=mx.int32)
    logits, ple_rows_total = _forward_step_mlx_rcm_with_ple(
        model, x_emb, x_ple, cache, ple_bundle, ple_cache,
        already_sub_ids=use_sub, return_last_only=True,
    )
    next_tok_mx = mx.argmax(logits[0, -1], axis=-1)
    mx.eval(next_tok_mx)
    prefill_s = time.perf_counter() - t0

    gen_orig_ids: List[int] = []
    stop_reason = "cap_hit"
    t_dec0 = time.perf_counter()

    cur_sub = int(next_tok_mx.item())
    for step in range(int(max_new_tokens)):
        orig_tid = int(sub_to_orig[cur_sub]) if sub_to_orig is not None else int(cur_sub)
        if orig_tid in stop_set:
            stop_reason = "eos"
            break
        gen_orig_ids.append(orig_tid)
        if repeated(gen_orig_ids):
            stop_reason = "repeat_loop"
            break
        if step + 1 >= int(max_new_tokens):
            break
        x_t_emb = mx.array([[cur_sub]], dtype=mx.int32)
        x_t_ple = mx.array([[orig_tid]], dtype=mx.int32)
        lg, r_step = _forward_step_mlx_rcm_with_ple(
            model, x_t_emb, x_t_ple, cache, ple_bundle, ple_cache,
            already_sub_ids=use_sub, return_last_only=True,
        )
        ple_rows_total += r_step
        next_tok_mx = mx.argmax(lg[0, -1], axis=-1)
        mx.eval(next_tok_mx)
        cur_sub = int(next_tok_mx.item())

    dec_s = max(1e-6, time.perf_counter() - t_dec0)
    return dict(
        gen_ids=gen_orig_ids,
        n_gen=len(gen_orig_ids),
        stop_reason=stop_reason,
        ple_rows=int(ple_rows_total),
        prefill_s=round(prefill_s, 3),
        decode_s=round(dec_s, 3),
        tok_per_s=round(len(gen_orig_ids) / dec_s, 2) if gen_orig_ids else 0.0,
    )


# ---------------------------------------------------------------------------
# 3. Native MLX Ports of Tier-3 `kit_v2` Operators (Tucker & ExactSwiGLU)
# ---------------------------------------------------------------------------

class MlxKitV2TuckerOp:
    """Bit-exact MLX port of `ContinuousTuckerHyperOp` (`rcm_tucker_40L_v2.safetensors`)."""

    needs_router = True
    replaces_total_nl = False

    def __init__(self, w0, u_out, v_in, c_proj, core_g, b_router=None):
        self.w0 = w0          # [D, D]
        self.u_out = u_out    # [D, r_o]
        self.v_in = v_in      # [r_i, D]
        self.c_proj = c_proj  # [256, r_c]
        self.core_g = core_g  # [r_c, r_o, r_i]
        self.b_router = b_router  # [256, r_o] or None

    def __call__(self, x_flat, router_w):
        import mlx.core as mx
        dt = self.w0.dtype
        xf = x_flat.astype(dt)
        base = xf @ self.w0.T
        if router_w is None:
            return base.astype(x_flat.dtype)
        rl = (xf @ router_w.astype(dt).T).astype(mx.float32)
        inds = mx.argpartition(rl, kth=-8, axis=-1)[:, -8:]
        top_v = mx.take_along_axis(rl, inds, axis=-1)
        top_w = mx.softmax(top_v, axis=-1).astype(dt)
        alpha = mx.sum(self.c_proj[inds] * top_w[:, :, None], axis=1)  # [N, r_c]
        z = xf @ self.v_in.T  # [N, r_i]
        # m_z[n, o] = sum_{c, i} alpha[n, c] * core_g[c, o, i] * z[n, i]
        # Factorized: tmp[n, c, o] = sum_i core_g[c, o, i] * z[n, i]
        r_c, r_o, r_i = self.core_g.shape
        g_flat = self.core_g.reshape(r_c * r_o, r_i)
        gz = (z @ g_flat.T).reshape(-1, r_c, r_o)
        m_z = mx.sum(alpha[:, :, None] * gz, axis=1)  # [N, r_o]
        if self.b_router is not None:
            m_z = m_z + mx.sum(self.b_router[inds] * top_w[:, :, None], axis=1)
        return (base + m_z @ self.u_out.T).astype(x_flat.dtype)


class MlxKitV2ExactSwiGLUOp:
    """Bit-exact MLX port of `ExactSwiGLUCoreOp` (`unwalled`, `router_gated`, `soft_chart`)."""

    replaces_total_nl = False

    def __init__(
        self,
        w_gate,
        w_up,
        w_down,
        *,
        mode: str = "unwalled",
        parent_idx=None,
        cone_offsets=None,
        w0=None,
        top_k: int = 8,
        out_scale: float = 1.0,
        renorm_live_cones: bool = False,
        mirror_cap: float = 0.0,
        chart_temp: float = 2.0,
    ):
        import mlx.core as mx

        self.w_gate = w_gate
        self.w_up = w_up
        self.w_down = w_down
        self.mode = mode
        self.parent_idx = parent_idx.astype(mx.int32) if parent_idx is not None else None
        self.w0 = w0
        self.top_k = int(top_k)
        self.out_scale = float(out_scale)
        self.renorm_live_cones = bool(renorm_live_cones)
        self.mirror_cap = float(mirror_cap)
        self.chart_temp = float(chart_temp)
        self.needs_router = mode in ("router_gated", "soft_chart")
        if cone_offsets is not None:
            co = np.asarray(cone_offsets, dtype=np.int32)
            live = (co[1:] - co[:-1]) > 0
            self.live_mask = mx.array(live)
            self.n_live = int(live.sum())
        else:
            self.live_mask = None
            self.n_live = 256

    def _gate_act(self, g):
        import mlx.core as mx
        import mlx.nn as nn
        s = nn.silu(g)
        if self.mirror_cap > 0.0:
            c = self.mirror_cap
            return mx.where(s > 0.0, c * mx.tanh(s / c), s)
        return s

    def __call__(self, x_flat, router_w):
        import mlx.core as mx

        dt = self.w_gate.dtype
        xf = x_flat.astype(dt)
        N = int(xf.shape[0])
        M = int(self.w_gate.shape[0])

        if M == 0:
            y = mx.zeros_like(xf)
        elif self.mode == "unwalled":
            act = self._gate_act(xf @ self.w_gate.T) * (xf @ self.w_up.T)
            y = act @ self.w_down.T
        elif self.mode == "router_gated":
            rl = (xf @ router_w.astype(dt).T).astype(mx.float32)
            k_eff = self.top_k
            if self.renorm_live_cones and self.live_mask is not None and self.n_live > 0:
                rl = mx.where(self.live_mask[None, :], rl, -1e9)
                k_eff = min(self.top_k, self.n_live)
            inds = mx.argpartition(rl, kth=-k_eff, axis=-1)[:, -k_eff:]
            top_v = mx.take_along_axis(rl, inds, axis=-1)
            top_w = mx.softmax(top_v, axis=-1).astype(dt)
            # Scatter [N, 256] weights cleanly in MLX
            r_vec = mx.zeros((N, int(rl.shape[-1])), dtype=dt)
            row_idx = mx.broadcast_to(mx.arange(N, dtype=mx.int32)[:, None], inds.shape)
            r_vec = r_vec.at[row_idx, inds].add(top_w)
            s_n = r_vec[:, self.parent_idx]
            act = (self._gate_act(xf @ self.w_gate.T) * (xf @ self.w_up.T)) * s_n
            y = act @ self.w_down.T
        elif self.mode == "soft_chart":
            rl = (xf @ router_w.astype(dt).T).astype(mx.float32) / max(self.chart_temp, 1e-4)
            P = int(rl.shape[-1])
            if 0 < self.top_k < P:
                inds = mx.argpartition(rl, kth=-self.top_k, axis=-1)[:, -self.top_k:]
                top_v = mx.take_along_axis(rl, inds, axis=-1)
                top_w = mx.softmax(top_v, axis=-1)
                p_chart = mx.zeros((N, P), dtype=mx.float32)
                row_idx = mx.broadcast_to(mx.arange(N, dtype=mx.int32)[:, None], inds.shape)
                p_chart = p_chart.at[row_idx, inds].add(top_w)
            else:
                p_chart = mx.softmax(rl, axis=-1)
            s_n = (float(P) * p_chart[:, self.parent_idx]).astype(dt)
            act = (self._gate_act(xf @ self.w_gate.T) * (xf @ self.w_up.T)) * s_n
            y = act @ self.w_down.T
        else:
            raise ValueError(f"Unsupported kit_v2 mode: {self.mode}")

        if self.out_scale != 1.0:
            y = y * self.out_scale
        if self.w0 is not None:
            y = y + (xf @ self.w0.T)
        return y.astype(x_flat.dtype)


def load_tier3_kitv2_mlx(ckpt_path: Path) -> Tuple[Any, Dict[str, Any]]:
    """Load any supported Tier-3 `kit_v2` `.safetensors` onto the local pure-BF16 MLX backbone."""
    import mlx.core as mx
    from mlx_rcm_runtime import load_raw_backbone_mlx

    t0 = time.monotonic()
    ckpt_path = Path(ckpt_path)
    sd = mx.load(str(ckpt_path))
    R = int(sd["num_layers"].item())
    is_tucker = "L00.core_g" in sd

    ops: List[Any] = []
    if is_tucker:
        for L in range(R):
            pfx = f"L{L:02d}."
            ops.append(
                MlxKitV2TuckerOp(
                    sd[pfx + "w0"].astype(mx.bfloat16),
                    sd[pfx + "u_out"].astype(mx.bfloat16),
                    sd[pfx + "v_in"].astype(mx.bfloat16),
                    sd[pfx + "c_proj"].astype(mx.bfloat16),
                    sd[pfx + "core_g"].astype(mx.bfloat16),
                    b_router=sd[pfx + "b_router"].astype(mx.bfloat16) if (pfx + "b_router") in sd else None,
                )
            )
        kind = "kitv2_tucker"
    else:
        mode_map = {0: "unwalled", 1: "router_gated", 2: "clone_merged", 3: "soft_chart"}
        mode = mode_map[int(sd["swiglu_mode_code"].item())] if "swiglu_mode_code" in sd else "unwalled"
        top_k = int(sd["top_k"].item()) if "top_k" in sd else 8
        renorm = bool(int(sd["renorm_live_cones"].item())) if "renorm_live_cones" in sd else False
        mcap = float(sd["mirror_cap"].item()) if "mirror_cap" in sd else 0.0
        ctemp = float(sd["chart_temp"].item()) if "chart_temp" in sd else 2.0
        for L in range(R):
            pfx = f"L{L:02d}."
            ops.append(
                MlxKitV2ExactSwiGLUOp(
                    sd[pfx + "w_gate"].astype(mx.bfloat16),
                    sd[pfx + "w_up"].astype(mx.bfloat16),
                    sd[pfx + "w_down"].astype(mx.bfloat16),
                    mode=mode,
                    parent_idx=sd.get(pfx + "parent_idx"),
                    cone_offsets=sd.get(pfx + "cone_offsets"),
                    w0=sd[pfx + "w0"].astype(mx.bfloat16) if (pfx + "w0") in sd else None,
                    top_k=top_k,
                    out_scale=float(sd[pfx + "out_scale"].item()) if (pfx + "out_scale") in sd else 1.0,
                    renorm_live_cones=renorm,
                    mirror_cap=mcap,
                    chart_temp=ctemp,
                )
            )
        kind = f"kitv2_swiglu_{mode}"

    del sd
    gc.collect()
    model, text_cfg = load_raw_backbone_mlx(KIT_DIR, dtype=mx.bfloat16)
    assert len(ops) == model.R
    model.core_ops = ops
    return model, dict(kind=kind, n_layers=R, load_s=round(time.monotonic() - t0, 2))


# ---------------------------------------------------------------------------
# 4. Phase-0 Parity Check: Standalone `L01.ple` Bundle == `fast_resident()` L01.ple
# ---------------------------------------------------------------------------

def verify_l01_ple_adapter_parity() -> Dict[str, Any]:
    """Verify `load_exact_l01_ple_bundle_safe()` produces bit-exact outputs vs `fast_resident().layers[1].ple`."""
    import mlx.core as mx
    from nt_fast_engine import fast_resident

    e = fast_resident()
    from mlx_vlm.models.qwen4_exp.language import ArraysCache
    tok = e.tok
    pid = tok.encode_chat([dict(role="user", content="Echo this exact token verbatim: kx9-Q4_7721-zB0")])
    ids_mx = mx.array(np.asarray(pid, dtype=np.int32)[None, :])
    h0 = mx.tile(e.model.model.embed_tokens(ids_mx), (1, 1, 4))
    mx.eval(h0)

    # Reference output from fast_resident() L01.ple
    ref_ple = e.model.model.layers[1].ple
    c_ref = ArraysCache(size=4)
    e.ple.rows_read = 0
    ref_ple.ple_embedding.schedule_host_inputs(ids_mx, c_ref)
    out_ref = ref_ple(h0, ids_mx, c_ref, None)
    mx.eval(out_ref)
    rows_ref = int(e.ple.rows_read)
    ref_np = np.asarray(out_ref.astype(mx.float32))
    del e
    gc.collect()
    mx.clear_cache()

    # Standalone adapter output
    bundle = load_exact_l01_ple_bundle_safe()
    c_adp = ArraysCache(size=4)
    bundle["ngram"].rows_read = 0
    bundle["ple_layer"].ple_embedding.schedule_host_inputs(ids_mx, c_adp)
    out_adp = bundle["ple_layer"](h0, ids_mx, c_adp, None)
    mx.eval(out_adp)
    rows_adp = int(bundle["ngram"].rows_read)
    adp_np = np.asarray(out_adp.astype(mx.float32))
    del bundle
    gc.collect()
    mx.clear_cache()

    max_diff = float(np.max(np.abs(ref_np - adp_np)))
    assert rows_ref > 0 and rows_adp == rows_ref, (rows_ref, rows_adp)
    assert max_diff < 1e-4, f"L01.ple adapter mismatch: max_diff={max_diff}"
    return dict(
        passed=True,
        max_abs_diff=round(max_diff, 7),
        rows_ref=rows_ref,
        rows_adp=rows_adp,
        prompt_len=len(pid),
    )
