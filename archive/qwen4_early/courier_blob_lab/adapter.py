#!/usr/bin/env python3
"""Hookable model adapters for the Courier + Reasoning Blob litmus test.

Provides TWO drop-in adapters sharing an identical interface:
  1. `ToyCourierModel`: 100% pure-NumPy 4-layer Transformer (no Metal/torch needed!)
     with exact analytical VJP Jacobian pullback. Used for `<2s` sandboxed `--smoke`
     unit tests verifying conservation, orthogonality, and exact Jacobian VJP math.
  2. `MlxCourierAdapter`: Zero-modification wrapper around local standalone pure-BF16
     `MlxQwen4RCM` (`u17d_1` 2.96B or `u20_1` 2.17B on Apple M5 Metal). Supports:
       - Per-layer activation capture (`a_out`, `m_in`, `m_out`, `h_mean`)
       - Exact additive causal steering (`m_out[L] += alpha * sigma * v`)
       - Exact subspace projections (`global_residual`, `mlp_write_blob`, `mlp_io_blob`)
       - Exact single-step `T=1` analytical VJP Jacobian pullback via `mx.vjp`
         (with pure-MLX `gated_delta_update(..., use_kernel=False)` — zero finite-diff noise!)
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class InterventionSpec:
    """Describes an exact steering or subspace-projection intervention."""
    mode: str = "none"
    # Supported modes:
    #   "none"            : untouched baseline
    #   "steer_mlp_write" : m_out[L] += alpha * v[L] on target_layers (last prompt tok + decode)
    #   "mlp_write_blob"  : y_mlp[L] -> mu_out[L] + Q[L] @ (Q[L].T @ (y_mlp[L] - mu_out[L]))
    #   "mlp_io_blob"     : project BOTH m_in[L] (around mu_in[L]) and y_mlp[L] (around mu_out[L])
    #   "global_residual" : project every residual stream h_s[L] -> mu_h[L] + Q[L] @ Q[L].T @ (h_s[L] - mu_h[L])
    #   "courier_only"    : y_mlp[L] -> mu_out[L] (k=0 Reasoning Blob; Attention/Courier untouched)
    bases: Optional[Dict[int, np.ndarray]] = None       # L -> [D, k] orthonormal columns
    in_bases: Optional[Dict[int, np.ndarray]] = None    # L -> [D, k] for mlp_io_blob input (defaults to bases)
    mu_out: Optional[Dict[int, np.ndarray]] = None      # L -> [D] neutral anchor for MLP output (None => zero)
    mu_in: Optional[Dict[int, np.ndarray]] = None       # L -> [D] neutral anchor for MLP input (None => zero)
    mu_h: Optional[Dict[int, np.ndarray]] = None        # L -> [D] neutral anchor for residual stream (None => zero)
    steer_vecs: Optional[Dict[int, np.ndarray]] = None  # L -> [D] steering vector (already scaled or unit)
    alpha: float = 0.0
    layers: Optional[Sequence[int]] = None              # None => all layers
    last_pos_only: bool = False                         # True for standard steering at answer pos + decode


@dataclass
class TraceResult:
    """Captured per-layer activations at the final prompt position (`t = -1`)."""
    a_out: np.ndarray    # [R, D] Attention/DeltaNet courier write
    m_in: np.ndarray     # [R, D] MLP input read
    m_out: np.ndarray    # [R, D] MLP write
    h_mean: np.ndarray   # [R, D] Post-layer residual stream mean across HC streams
    logits_last: np.ndarray  # [V_sub] or [V] float32 logits at final prompt position


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Synthetic Toy Transformer (100% Sandboxed `--smoke` Oracle!)
# ---------------------------------------------------------------------------

def _np_silu(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-c))


def _np_silu_grad(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, -40.0, 40.0)
    s = 1.0 / (1.0 + np.exp(-c))
    return s * (1.0 + c * (1.0 - s))


def _np_rmsnorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv


def _np_rmsnorm_vjp(x: np.ndarray, g_out: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True) + eps
    inv = 1.0 / np.sqrt(ms)
    # y = x * inv; dy/dx * g = g * inv - x * (inv^3 / D) * sum(g * x)
    dot = np.sum(g_out * x, axis=-1, keepdims=True)
    return g_out * inv - x * (inv ** 3) * (dot / float(x.shape[-1]))


class ToyCourierModel:
    """Tiny 4-layer pure-NumPy Transformer with planted 3+1 low-D MLP reasoning axes.

    Used strictly for sandboxed unit tests & `--smoke` verification:
      - Exact conservation (`k = D` matches baseline to <1e-5)
      - Exact analytical VJP Jacobian pullback (verified vs central finite diffs <1e-5)
      - Planted ground-truth separation: Attention copies prompt tokens; MLP writes
        faculty-dependent updates along 4 known orthonormal directions!
    """

    def __init__(self, n_layers: int = 4, d_model: int = 24, d_mlp: int = 48, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.R = int(n_layers)
        self.D = int(d_model)
        self.H = int(d_mlp)
        self.vocab = ["<pad>", "<bos>", "Yes", "No", "ded", "ind", "con", "epi", "pos", "neg", "direct", "neutral"]
        self.tok_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.V = len(self.vocab)

        # True planted orthonormal reasoning frame Q_true [D, 4]
        Q_full, _ = np.linalg.qr(rng.standard_normal((self.D, self.D)))
        self.Q_true = Q_full[:, :4].astype(np.float64)
        self.embed = (rng.standard_normal((self.V, self.D)) * 0.4).astype(np.float64)
        # Make Yes/No readout aligned with planted reasoning axes + direct token channel
        self.lm_head = (rng.standard_normal((self.V, self.D)) * 0.25).astype(np.float64)
        self.lm_head[self.tok_to_id["Yes"]] = self.Q_true.sum(axis=1) * 1.8 + self.embed[self.tok_to_id["Yes"]] * 1.2
        self.lm_head[self.tok_to_id["No"]] = -self.Q_true.sum(axis=1) * 1.8 + self.embed[self.tok_to_id["No"]] * 1.2

        # Per-layer Courier (single-head causal attention) + SwiGLU MLP
        self.layers: List[Dict[str, np.ndarray]] = []
        for L in range(self.R):
            # Planted MLP writes mostly along Q_true + small background neutral drift
            W_q = (rng.standard_normal((self.D, self.D)) * (0.25 / math.sqrt(self.D))).astype(np.float64)
            W_k = (rng.standard_normal((self.D, self.D)) * (0.25 / math.sqrt(self.D))).astype(np.float64)
            W_v = (rng.standard_normal((self.D, self.D)) * (0.25 / math.sqrt(self.D))).astype(np.float64)
            W_o = (rng.standard_normal((self.D, self.D)) * (0.25 / math.sqrt(self.D))).astype(np.float64)

            W_gate = (rng.standard_normal((self.H, self.D)) * (0.5 / math.sqrt(self.D))).astype(np.float64)
            W_up = (rng.standard_normal((self.H, self.D)) * (0.5 / math.sqrt(self.D))).astype(np.float64)
            # Couple MLP output strongly to Q_true plus small isotropic noise
            W_down_low = (rng.standard_normal((4, self.H)) * (0.8 / math.sqrt(self.H))).astype(np.float64)
            W_down = self.Q_true @ W_down_low + rng.standard_normal((self.D, self.H)) * (0.03 / math.sqrt(self.H))
            # Make each faculty's embedding strongly drive its planted axis through MLP
            for fi, fname in enumerate(("ded", "ind", "con", "epi")):
                fid = self.tok_to_id[fname]
                W_gate[fi] = self.embed[fid] * 2.5
                W_up[fi] = (self.embed[self.tok_to_id["pos"]] - self.embed[self.tok_to_id["neg"]]) * 2.5
                W_down[:, fi] = self.Q_true[:, fi] * 2.2
            b_mlp = (rng.standard_normal((self.D,)) * 0.12).astype(np.float64)
            self.layers.append(
                dict(W_q=W_q, W_k=W_k, W_v=W_v, W_o=W_o, W_gate=W_gate, W_up=W_up, W_down=W_down, b_mlp=b_mlp)
            )

    def encode_prompt(self, text: str) -> List[int]:
        """Deterministic toy tokenizer mapping task prompts to informative token sequences."""
        low = text.lower()
        ids = [self.tok_to_id["<bos>"]]
        if any(w in low for w in ("official label", "logged status", "verified check", "audit result", "consistency flag", "verification result", "determinable status", "answerability check")):
            ids.append(self.tok_to_id["direct"])
            ids.append(self.tok_to_id["Yes"] if "yes." in low or ": yes" in low else self.tok_to_id["No"])
            return ids
        if any(w in low for w in ("autumn", "bread", "rain", "harbor", "shelf", "sunlight", "tea", "clouds")):
            ids.append(self.tok_to_id["neutral"])
            return ids
        # Infer faculty & polarity cleanly for synthetic smoke test
        if any(w in low for w in ("all ", "inside the", "valve")):
            ids.append(self.tok_to_id["ded"])
            pos = not ("no " in low or "outside" in low or "stays shut" in low)
        elif any(w in low for w in ("hidden rule", "observed pattern")):
            ids.append(self.tok_to_id["ind"])
            # Check if prediction matches rule
            pos = any(x in text for x in ("EF, a student predicts FE", "RS, a student predicts SR", "TV, a student predicts VT", "BD, a student predicts DB", "56, a student predicts 65", "41, a student predicts 14", "CX, a student predicts XC", "QR, a student predicts RQ", "GHL becomes HLG", "VWX becomes WXV", "BCD becomes CDB", "LMN becomes MNL", "sunsun", "cupcup", "keykey", "lidlid"))
        elif any(w in low for w in ("constraint:", "race with no ties", "completely wet")):
            ids.append(self.tok_to_id["con"])
            pos = not ("completely dry right now" in low or ("before" in low and low.count("before") == 3 and "before arden" in low or "before dalia" in low or "before greta" in low or "before jonas" in low or "before milo" in low or "before petra" in low or "before soren" in low or "before vera" in low) or ("log a: ira" in low and "log b: kai" in low) or ("log a: nora" in low and "log b: owen" in low) or ("log a: tessa" in low and "log b: liam" in low) or ("log a: gabe" in low and "log b: zoe" in low) or ("log a: maya" in low and "log b: eli" in low) or ("log a: ruth" in low and "log b: sam" in low) or ("log a: cleo" in low and "log b: jude" in low) or ("log a: hana" in low and "log b: noah" in low))
        else:
            ids.append(self.tok_to_id["epi"])
            pos = not ("no other details" in low or "same weight" in low or "neither jar" in low or "nobody checked" in low or "no markings" in low or "completely covered" in low or "no one knows" in low or "neither locker" in low or "indistinguishable" in low)
        ids.append(self.tok_to_id["pos"] if pos else self.tok_to_id["neg"])
        return ids

    def token_id_for_word(self, word: str) -> int:
        return self.tok_to_id[word]

    def decode_ids(self, ids: Sequence[int]) -> str:
        return " ".join(self.vocab[i] for i in ids)

    def _apply_proj(self, x: np.ndarray, Q: Optional[np.ndarray], mu: Optional[np.ndarray]) -> np.ndarray:
        if Q is None:
            return x
        m = 0.0 if mu is None else mu
        xc = x - m
        return m + (xc @ Q) @ Q.T

    def forward_trace(self, prompt_ids: Sequence[int], iv: Optional[InterventionSpec] = None) -> TraceResult:
        iv = iv or InterventionSpec()
        active_layers = set(range(self.R)) if iv.layers is None else set(int(l) for l in iv.layers)
        h = self.embed[np.asarray(prompt_ids, dtype=np.int64)].copy()  # [T, D]
        T = h.shape[0]
        a_outs = np.zeros((self.R, self.D), dtype=np.float64)
        m_ins = np.zeros((self.R, self.D), dtype=np.float64)
        m_outs = np.zeros((self.R, self.D), dtype=np.float64)
        h_means = np.zeros((self.R, self.D), dtype=np.float64)

        for L, lay in enumerate(self.layers):
            h_n = _np_rmsnorm(h)
            q = h_n @ lay["W_q"].T
            k = h_n @ lay["W_k"].T
            v = h_n @ lay["W_v"].T
            sc = (q @ k.T) / math.sqrt(self.D)
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            sc = np.where(mask, -1e9, sc)
            sc = sc - sc.max(axis=-1, keepdims=True)
            att = np.exp(sc) / np.sum(np.exp(sc), axis=-1, keepdims=True)
            a_out = (att @ v) @ lay["W_o"].T
            h_pa = h + a_out

            m_in = _np_rmsnorm(h_pa)
            m_in_used = m_in
            if L in active_layers and iv.mode == "mlp_io_blob":
                Qin = (iv.in_bases or iv.bases or {}).get(L)
                mu_i = (iv.mu_in or {}).get(L)
                m_in_used = self._apply_proj(m_in, Qin, mu_i)
            mid = _np_silu(m_in_used @ lay["W_gate"].T) * (m_in_used @ lay["W_up"].T)
            m_out = mid @ lay["W_down"].T + lay["b_mlp"]

            if L in active_layers:
                if iv.mode == "steer_mlp_write" and iv.steer_vecs and L in iv.steer_vecs:
                    if iv.last_pos_only:
                        m_out[-1] = m_out[-1] + iv.alpha * iv.steer_vecs[L]
                    else:
                        m_out = m_out + iv.alpha * iv.steer_vecs[L]
                elif iv.mode == "courier_only":
                    mu_o = (iv.mu_out or {}).get(L)
                    m_out = np.zeros_like(m_out) if mu_o is None else np.broadcast_to(mu_o, m_out.shape).copy()
                elif iv.mode in ("mlp_write_blob", "mlp_io_blob") and iv.bases and L in iv.bases:
                    mu_o = (iv.mu_out or {}).get(L)
                    m_out = self._apply_proj(m_out, iv.bases[L], mu_o)

            h = h_pa + m_out
            if L in active_layers and iv.mode == "global_residual" and iv.bases and L in iv.bases:
                mu_h = (iv.mu_h or {}).get(L)
                h = self._apply_proj(h, iv.bases[L], mu_h)

            a_outs[L] = a_out[-1]
            m_ins[L] = m_in[-1]
            m_outs[L] = m_out[-1]
            h_means[L] = h[-1]

        logits = _np_rmsnorm(h[-1]) @ self.lm_head.T
        return TraceResult(a_outs, m_ins, m_outs, h_means, logits.astype(np.float32))

    def generate_greedy_text(
        self,
        prompt_ids: Sequence[int],
        iv: Optional[InterventionSpec] = None,
        max_new_tokens: int = 8,
    ) -> Tuple[str, List[int], float]:
        tr = self.forward_trace(prompt_ids, iv=iv)
        # Restrict toy decode to Yes/No tokens cleanly
        yes_id, no_id = self.tok_to_id["Yes"], self.tok_to_id["No"]
        tid = yes_id if tr.logits_last[yes_id] >= tr.logits_last[no_id] else no_id
        return self.vocab[tid], [tid], 0.0

    def _core_op_step_differentiable(self, op: Any, x_flat: Any, router_w: Any) -> Any:
        """Exact `T=1` differentiable CoreOp step (uses `stop_gradient` on integer top-k indices!)."""
        mx = self.mx
        import mlx.nn as nn

        if getattr(op, "op_kind", "") != "hybrid_dense_routed_moe":
            return op(x_flat, router_w)
        out_dtype = x_flat.dtype
        rl = x_flat.astype(mx.float32) @ router_w.astype(mx.float32).T  # [1, E]
        K = min(int(op.top_k), int(rl.shape[-1]))
        ti_sg = mx.stop_gradient(mx.argpartition(-rl, kth=K - 1, axis=-1)[0, :K].astype(mx.int32))  # [K]
        tv = rl[0][ti_sg]  # [K] differentiable wrt rl!
        tw = mx.softmax(tv, axis=-1)  # [K]
        if op.orig_to_local is not None:
            loc = mx.stop_gradient(op.orig_to_local[ti_sg])
            surv = mx.stop_gradient(loc >= 0)
            ti_eff = mx.stop_gradient(mx.where(surv, loc, 0).astype(mx.int32))
            tw_eff = mx.where(surv, tw, 0.0)
        else:
            ti_eff, tw_eff = ti_sg, tw
        xb = x_flat[0].astype(op.gate_up.dtype)  # [D]
        # Exact batched matmul over the K=8 active experts (no gather_mm VJP index error!)
        gu_w = mx.stop_gradient(op.gate_up[ti_eff])  # [K, 2*C_k, D]
        dn_w = mx.stop_gradient(op.down[ti_eff])     # [K, D, C_k]
        gu = mx.einsum("d,kcd->kc", xb.astype(mx.float32), gu_w.astype(mx.float32))
        g_part, u_part = mx.split(gu, 2, axis=-1)
        act = nn.silu(g_part) * u_part  # [K, C_k]
        ye = mx.einsum("kc,kdc->kd", act, dn_w.astype(mx.float32))  # [K, D]
        acc = mx.sum(ye * tw_eff[:, None], axis=0, keepdims=True)  # [1, D]

        d_act = nn.silu((xb[None, :] @ op.sh_gate.T).astype(mx.float32)) * (xb[None, :] @ op.sh_up.T).astype(mx.float32)
        acc = acc + (d_act @ op.sh_down.astype(mx.float32).T)
        if op.has_w0 and op.w0_A is not None and op.w0_B is not None:
            h0 = xb[None, :].astype(mx.float32) @ op.w0_A.astype(mx.float32).T
            acc = acc + (h0 @ op.w0_B.astype(mx.float32).T)
        return acc.astype(out_dtype)

    def jacobian_pullback_last_pos(
        self,
        prompt_ids: Sequence[int],
        target_layer: int,
        v_target: np.ndarray,
    ) -> Dict[int, np.ndarray]:
        """Exact analytical reverse-mode VJP of `<v_target, h[target_layer][-1]>` wrt `m_out[L][-1]`."""
        # Prefix states 0..T-2 are fixed; propagate last token t=-1 cleanly and backprop analytically!
        h_all = self.embed[np.asarray(prompt_ids, dtype=np.int64)].copy()
        T = h_all.shape[0]
        prefix_k: List[np.ndarray] = []
        prefix_v: List[np.ndarray] = []
        fwd_cache: List[Dict[str, Any]] = []

        h = h_all
        for L in range(target_layer + 1):
            lay = self.layers[L]
            h_n = _np_rmsnorm(h)
            q_all = h_n @ lay["W_q"].T
            k_all = h_n @ lay["W_k"].T
            v_all = h_n @ lay["W_v"].T
            prefix_k.append(k_all[:-1].copy())
            prefix_v.append(v_all[:-1].copy())
            # Exact causal attn at last position
            sc = (q_all[-1] @ k_all.T) / math.sqrt(self.D)
            sc = sc - sc.max()
            att = np.exp(sc) / np.sum(np.exp(sc))
            ctx = att @ v_all
            a_last = ctx @ lay["W_o"].T

            # Compute full sequence h_pa to keep prefix exact for later layers
            sc_full = (q_all @ k_all.T) / math.sqrt(self.D)
            sc_full = np.where(np.triu(np.ones((T, T), dtype=bool), k=1), -1e9, sc_full)
            sc_full = sc_full - sc_full.max(axis=-1, keepdims=True)
            att_full = np.exp(sc_full) / np.sum(np.exp(sc_full), axis=-1, keepdims=True)
            h_pa = h + (att_full @ v_all) @ lay["W_o"].T

            m_in = _np_rmsnorm(h_pa)
            g_pre = m_in[-1] @ lay["W_gate"].T
            u_pre = m_in[-1] @ lay["W_up"].T
            mid_last = _np_silu(g_pre) * u_pre
            mid_all = _np_silu(m_in @ lay["W_gate"].T) * (m_in @ lay["W_up"].T)
            m_out = mid_all @ lay["W_down"].T + lay["b_mlp"]
            h_next = h_pa + m_out

            fwd_cache.append(
                dict(
                    h_last=h[-1].copy(),
                    h_n_last=h_n[-1].copy(),
                    k_all=k_all.copy(),
                    v_all=v_all.copy(),
                    q_last=q_all[-1].copy(),
                    att=att.copy(),
                    ctx=ctx.copy(),
                    h_pa_last=h_pa[-1].copy(),
                    m_in_last=m_in[-1].copy(),
                    g_pre=g_pre.copy(),
                    u_pre=u_pre.copy(),
                    mid_last=mid_last.copy(),
                )
            )
            h = h_next

        # Reverse pass from target_layer down to 0
        g_h = np.asarray(v_target, dtype=np.float64).copy()  # dL/dh[target_layer][-1]
        pullbacks: Dict[int, np.ndarray] = {}
        for L in range(target_layer, -1, -1):
            lay = self.layers[L]
            c = fwd_cache[L]
            # h_next = h_pa + m_out => dL/dm_out = g_h!
            pullbacks[L] = g_h.copy()
            # Backprop through MLP: m_out = (silu(m_in W_gate^T) * (m_in W_up^T)) W_down^T + b
            g_mid = g_h @ lay["W_down"]
            g_gpre = g_mid * c["u_pre"] * _np_silu_grad(c["g_pre"])
            g_upre = g_mid * _np_silu(c["g_pre"])
            g_min = g_gpre @ lay["W_gate"] + g_upre @ lay["W_up"]
            g_hpa = g_h + _np_rmsnorm_vjp(c["h_pa_last"], g_min)

            # Backprop through Attention at last position t=-1 (prefix k[:-1], v[:-1] fixed; k[-1], v[-1], q[-1] depend on h_n_last!)
            g_ctx = g_hpa @ lay["W_o"]
            att = c["att"]
            g_att = c["v_all"] @ g_ctx
            g_v_last = att[-1] * g_ctx
            g_sc = att * (g_att - np.sum(att * g_att))
            g_q_last = (g_sc @ c["k_all"]) / math.sqrt(self.D)
            g_k_last = (g_sc[-1] * c["q_last"]) / math.sqrt(self.D)
            g_hn = g_q_last @ lay["W_q"] + g_k_last @ lay["W_k"] + g_v_last @ lay["W_v"]
            g_h = g_hpa + _np_rmsnorm_vjp(c["h_last"], g_hn)

        return pullbacks


# ---------------------------------------------------------------------------
# 2. Local Apple M5 MLX Qwen4 RCM Adapter (Zero Modification to Existing Runtime!)
# ---------------------------------------------------------------------------

class MlxCourierAdapter:
    """Wraps standalone pure-BF16 `MlxQwen4RCM` on Apple M5 Metal (`$0` Colab credits)."""

    DEFAULT_CKPT = (
        Path(__file__).resolve().parent.parent
        / "local_mac_lab/pillar2_lab/out/ckpts/u17d_1_36l_raw32k_milestone1_sub3b_bf16.safetensors"
    )

    def __init__(self, ckpt_path: Optional[Path] = None) -> None:
        lab_dir = Path(__file__).resolve().parent.parent
        p2_dir = lab_dir / "local_mac_lab/pillar2_lab"
        us_dir = lab_dir / "unified_smooth_lab"
        for p in (str(p2_dir), str(us_dir)):
            if p not in sys.path:
                sys.path.insert(0, p)

        import mlx.core as mx
        import qwen4_protocol_and_graders as qpg
        from backbone_compress_m5 import build_remapper_from_sub_to_orig
        from mlx_qwen4_ops import mx_to_np
        from mlx_rcm_runtime import (
            KIT_DEFAULT_DIR,
            load_cold_standalone_mlx_rcm,
            load_qwen4_tokenizer,
        )

        self.mx = mx
        self.qpg = qpg
        self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else self.DEFAULT_CKPT
        self.tok = load_qwen4_tokenizer(KIT_DEFAULT_DIR / "tokenizer")
        self.model, self.manifest = load_cold_standalone_mlx_rcm(self.ckpt_path, dtype=mx.bfloat16)
        self.R = int(self.model.R)
        self.D = int(self.model.D)
        self.HC = int(self.model.HC)
        self.stop_ids = tuple(int(s) for s in qpg.QWEN4_STOP_IDS)

        self.remapper = None
        self.sub_to_orig: Optional[List[int]] = None
        self.orig_to_sub: Optional[Dict[int, int]] = None
        if self.model.is_core_bpe:
            s2o = mx_to_np(self.model.embed_mod.sub_to_orig, np.int64).tolist()
            self.remapper = build_remapper_from_sub_to_orig(s2o)
            self.sub_to_orig = s2o
            self.orig_to_sub = {int(orig): int(sub) for sub, orig in enumerate(s2o)}

    def encode_prompt(self, text: str) -> List[int]:
        orig_ids = self.qpg.encode_qwen4_user_ids(self.tok, text, reasoning_effort="off")
        if self.remapper is not None:
            return list(self.remapper.encode_orig_ids_to_sub(orig_ids))
        return [int(x) for x in orig_ids]

    def token_id_for_word(self, word: str) -> int:
        """Returns sub-vocab (or full-vocab) token ID matching the first token of `word`."""
        ids = self.tok.encode(word, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Empty encoding for {word!r}")
        orig = int(ids[0])
        if self.orig_to_sub is not None:
            if orig not in self.orig_to_sub:
                raise KeyError(f"Token {word!r} (orig={orig}) not in Core-BPE sub-vocab")
            return self.orig_to_sub[orig]
        return orig

    def decode_ids(self, orig_ids: Sequence[int]) -> str:
        return self.tok.decode(list(orig_ids), skip_special_tokens=True).strip()

    def _to_mx_f32(self, arr: Optional[np.ndarray]) -> Any:
        if arr is None:
            return None
        return self.mx.array(np.asarray(arr, dtype=np.float32), dtype=self.mx.float32)

    def _prep_iv_mx(self, iv: InterventionSpec) -> Dict[str, Any]:
        """Pre-converts numpy intervention matrices into MLX float32 arrays once per call."""
        out: Dict[str, Any] = {
            "mode": iv.mode,
            "alpha": float(iv.alpha),
            "last_pos_only": bool(iv.last_pos_only),
            "layers": set(range(self.R)) if iv.layers is None else set(int(l) for l in iv.layers),
            "bases": {},
            "in_bases": {},
            "mu_out": {},
            "mu_in": {},
            "mu_h": {},
            "steer_vecs": {},
        }
        for name in ("bases", "in_bases", "mu_out", "mu_in", "mu_h", "steer_vecs"):
            src = getattr(iv, name)
            if src:
                out[name] = {int(L): self._to_mx_f32(v) for L, v in src.items()}
        return out

    def _proj_mx(self, x: Any, Q: Any, mu: Any, dtype: Any) -> Any:
        mx = self.mx
        xf = x.astype(mx.float32)
        if mu is not None:
            xc = xf - mu
            yf = mu + (xc @ Q) @ Q.T
        else:
            yf = (xf @ Q) @ Q.T
        return yf.astype(dtype)

    def _forward_step_hooked(
        self,
        input_ids: Any,
        cache: Optional[List[Dict[str, Any]]] = None,
        iv_mx: Optional[Dict[str, Any]] = None,
        record_last: bool = False,
        return_last_only: bool = True,
    ) -> Tuple[Any, Optional[Dict[str, List[Any]]]]:
        mx = self.mx
        m = self.model
        B, T = input_ids.shape
        use_sub = bool(m.is_core_bpe)
        e = m.lookup_embed(input_ids, already_sub_ids=use_sub)
        if m.hc_init_weights is not None:
            h = (e[:, :, None, :] * m.hc_init_weights[None, None, :, None]).reshape(B, T, m.HC * m.D)
        else:
            h = mx.tile(e, (1, 1, m.HC))

        rec: Optional[Dict[str, List[Any]]] = (
            {"a_out": [], "m_in": [], "m_out": [], "h_mean": []} if record_last else None
        )
        mode = iv_mx["mode"] if iv_mx is not None else "none"
        active_layers = iv_mx["layers"] if iv_mx is not None else set()

        for L in range(m.R):
            if L == 1 and m.structural_ple023 is not None:
                h = m.structural_ple023(h, m.HC, m.D)
            lay = m.layers[L]
            cslot = cache[L] if cache is not None else None
            a_in, h_pass_a, a_inj = lay.attn_hc(h)
            if lay.linear_attn is not None:
                a_out = lay.linear_attn(a_in, cache_slot=cslot)
            else:
                a_out = lay.self_attn(a_in, m.inv_freq, cache_slot=cslot)
            h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T, m.HC * m.D)

            m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
            m_in_used = m_in
            if iv_mx is not None and L in active_layers and mode == "mlp_io_blob":
                Qin = iv_mx["in_bases"].get(L) if iv_mx["in_bases"] else iv_mx["bases"].get(L)
                if Qin is not None:
                    m_in_used = self._proj_mx(m_in, Qin, iv_mx["mu_in"].get(L), m.dtype)

            m_flat = m_in_used.reshape(B * T, m.D)
            op = m.core_ops[L]
            core_o = op(m_flat, lay.router_w)
            replaces_total = bool(getattr(op, "replaces_total_nl", False))
            if replaces_total or lay.shared_expert is None:
                m_out = core_o.reshape(B, T, m.D)
            else:
                sh_o = lay.shared_expert(m_flat)
                m_out = (sh_o.astype(mx.float32) + core_o.astype(mx.float32)).astype(m.dtype).reshape(B, T, m.D)

            if iv_mx is not None and L in active_layers:
                if mode == "steer_mlp_write" and L in iv_mx["steer_vecs"]:
                    delta = (iv_mx["alpha"] * iv_mx["steer_vecs"][L]).astype(m.dtype)
                    if iv_mx["last_pos_only"] and T > 1:
                        pad = mx.zeros((B, T - 1, m.D), dtype=m.dtype)
                        add = mx.concatenate([pad, delta[None, None, :]], axis=1)
                        m_out = (m_out.astype(mx.float32) + add.astype(mx.float32)).astype(m.dtype)
                    else:
                        m_out = (m_out.astype(mx.float32) + delta[None, None, :].astype(mx.float32)).astype(m.dtype)
                elif mode == "courier_only":
                    mu_o = iv_mx["mu_out"].get(L)
                    if mu_o is None:
                        m_out = mx.zeros_like(m_out)
                    else:
                        m_out = mx.broadcast_to(mu_o[None, None, :].astype(m.dtype), m_out.shape)
                elif mode in ("mlp_write_blob", "mlp_io_blob") and L in iv_mx["bases"]:
                    m_out = self._proj_mx(m_out, iv_mx["bases"][L], iv_mx["mu_out"].get(L), m.dtype)

            h = h_pass_m + (m_out[:, :, None, :] * m_inj[:, :, :, None]).reshape(B, T, m.HC * m.D)
            if lay.post_procrustes_Q is not None:
                h = (h.reshape(B, T, m.HC, m.D) @ lay.post_procrustes_Q.T).reshape(B, T, m.HC * m.D)

            if iv_mx is not None and L in active_layers and mode == "global_residual" and L in iv_mx["bases"]:
                h4 = h.reshape(B, T, m.HC, m.D)
                h4 = self._proj_mx(h4, iv_mx["bases"][L], iv_mx["mu_h"].get(L), m.dtype)
                h = h4.reshape(B, T, m.HC * m.D)

            if rec is not None:
                rec["a_out"].append(a_out[0, -1].astype(mx.float32))
                rec["m_in"].append(m_in[0, -1].astype(mx.float32))
                rec["m_out"].append(m_out[0, -1].astype(mx.float32))
                rec["h_mean"].append(mx.mean(h[0, -1].reshape(m.HC, m.D).astype(mx.float32), axis=0))

        h_out = h[:, -1:, :] if return_last_only else h
        h_fin = m.final_mixer(h_out)
        logits = m.project_logits(h_fin, scatter_full=False)
        return logits, rec

    def forward_trace(self, prompt_ids: Sequence[int], iv: Optional[InterventionSpec] = None) -> TraceResult:
        mx = self.mx
        iv_mx = self._prep_iv_mx(iv) if (iv is not None and iv.mode != "none") else None
        x = mx.array([list(prompt_ids)], dtype=mx.int32)
        logits, rec = self._forward_step_hooked(x, cache=None, iv_mx=iv_mx, record_last=True, return_last_only=True)
        assert rec is not None
        a_s = mx.stack(rec["a_out"], axis=0)
        mi_s = mx.stack(rec["m_in"], axis=0)
        mo_s = mx.stack(rec["m_out"], axis=0)
        hm_s = mx.stack(rec["h_mean"], axis=0)
        lg = logits[0, -1].astype(mx.float32)
        mx.eval(a_s, mi_s, mo_s, hm_s, lg)
        return TraceResult(
            a_out=np.array(a_s, dtype=np.float32),
            m_in=np.array(mi_s, dtype=np.float32),
            m_out=np.array(mo_s, dtype=np.float32),
            h_mean=np.array(hm_s, dtype=np.float32),
            logits_last=np.array(lg, dtype=np.float32),
        )

    def generate_greedy_text(
        self,
        prompt_ids: Sequence[int],
        iv: Optional[InterventionSpec] = None,
        max_new_tokens: int = 16,
    ) -> Tuple[str, List[int], float]:
        """Exact deterministic greedy generation (`det == 0.0`) with hook active at prefill + decode."""
        mx = self.mx
        iv_mx = self._prep_iv_mx(iv) if (iv is not None and iv.mode != "none") else None
        stop_set = set(self.stop_ids)
        cache = self.model.make_cache()
        x = mx.array([list(prompt_ids)], dtype=mx.int32)
        logits, _ = self._forward_step_hooked(x, cache=cache, iv_mx=iv_mx, record_last=False, return_last_only=True)
        next_sub = mx.argmax(logits[0, -1], axis=-1)
        mx.eval(next_sub)
        cur_sub = int(next_sub.item())

        gen_orig: List[int] = []
        for step in range(int(max_new_tokens)):
            orig_tid = self.sub_to_orig[cur_sub] if self.sub_to_orig is not None else cur_sub
            if orig_tid in stop_set:
                break
            gen_orig.append(int(orig_tid))
            if step + 1 >= int(max_new_tokens):
                break
            x_t = mx.array([[cur_sub]], dtype=mx.int32)
            lg, _ = self._forward_step_hooked(x_t, cache=cache, iv_mx=iv_mx, record_last=False, return_last_only=True)
            next_sub = mx.argmax(lg[0, -1], axis=-1)
            mx.eval(next_sub)
            cur_sub = int(next_sub.item())

        txt = self.decode_ids(gen_orig)
        from tasks import compute_rep4
        return txt, gen_orig, compute_rep4(gen_orig)

    def _deltanet_step_differentiable(self, dn: Any, x: Any, conv_state_prev: Any, rec_state_prev: Any) -> Any:
        """Exact `T=1` differentiable DeltaNet step using pure MLX ops (matches Metal kernel!)."""
        mx = self.mx
        import mlx.nn as nn
        from mlx_lm.models.gated_delta import gated_delta_update
        from mlx_rcm_runtime import qwen4_l2norm, qwen4_rmsnorm_gated

        B, T, _ = x.shape
        qkv = dn.in_proj_qkv(x)
        z = dn.in_proj_z(x).reshape(B, T, dn.num_v_heads, dn.head_v_dim)
        a = dn.in_proj_a(x)
        b = dn.in_proj_b(x)
        conv_in = mx.concatenate([conv_state_prev, qkv], axis=1)
        conv_raw = mx.sum(
            conv_in.astype(mx.float32) * dn._conv1d_w_taps.T.astype(mx.float32)[None, :, :],
            axis=1,
            keepdims=True,
        )
        conv_out = nn.silu(conv_raw).astype(x.dtype)
        q, k, v = mx.split(conv_out, [dn.key_dim, 2 * dn.key_dim], axis=-1)
        q = qwen4_l2norm(q.reshape(B, T, dn.num_k_heads, dn.head_k_dim), eps=1e-6) * (dn.head_k_dim ** -0.5)
        k = qwen4_l2norm(k.reshape(B, T, dn.num_k_heads, dn.head_k_dim), eps=1e-6)
        v = v.reshape(B, T, dn.num_v_heads, dn.head_v_dim)
        # `use_kernel=False` uses pure MLX differentiable ops — exact VJP!
        out, _ = gated_delta_update(
            q, k, v, a, b, dn.A_log, dn.dt_bias, state=rec_state_prev, mask=None, use_kernel=False
        )
        out_normed = qwen4_rmsnorm_gated(out, z, dn.norm_w, eps=dn.eps, activation=dn.norm_activation)
        return dn.out_proj(out_normed.reshape(B, T, dn.value_dim))

    def _fullattn_step_differentiable(self, fa: Any, x: Any, inv_freq: Any, kv_prev: Tuple[Any, Any]) -> Any:
        """Exact `T=1` differentiable FullAttn step matching `MlxFullAttention`."""
        mx = self.mx
        from mlx_rcm_runtime import apply_partial_rope, qwen4_rmsnorm

        B, T, _ = x.shape
        q_full = fa.q_proj(x).reshape(B, T, fa.num_heads, 2 * fa.head_dim)
        q_raw = q_full[:, :, :, : fa.head_dim]
        gate = q_full[:, :, :, fa.head_dim :]
        q = qwen4_rmsnorm(q_raw, fa.q_norm_w, eps=fa.eps).transpose(0, 2, 1, 3)
        k = qwen4_rmsnorm(fa.k_proj(x).reshape(B, T, fa.num_kv_heads, fa.head_dim), fa.k_norm_w, eps=fa.eps).transpose(0, 2, 1, 3)
        v = fa.v_proj(x).reshape(B, T, fa.num_kv_heads, fa.head_dim).transpose(0, 2, 1, 3)
        k_prev, v_prev = kv_prev
        pos_off = int(k_prev.shape[2])
        q, k = apply_partial_rope(q, k, inv_freq, offset=pos_off)
        k_all = mx.concatenate([k_prev, k], axis=2)
        v_all = mx.concatenate([v_prev, v], axis=2)
        # Repeat KV heads for GQA explicitly in pure differentiable MLX ops
        rep = fa.num_heads // fa.num_kv_heads
        if rep > 1:
            k_all = mx.repeat(k_all, rep, axis=1)
            v_all = mx.repeat(v_all, rep, axis=1)
        scores = (q.astype(mx.float32) @ k_all.astype(mx.float32).transpose(0, 1, 3, 2)) * fa.scaling
        attn_w = mx.softmax(scores, axis=-1)
        ctx = (attn_w @ v_all.astype(mx.float32)).astype(x.dtype).transpose(0, 2, 1, 3)
        gated = (ctx.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)
        return fa.o_proj(gated.reshape(B, T, fa.num_heads * fa.head_dim))

    def _core_op_step_differentiable(self, op: Any, x_flat: Any, router_w: Any) -> Any:
        """Exact `T=1` differentiable CoreOp step (uses `stop_gradient` on integer top-k indices!)."""
        mx = self.mx
        import mlx.nn as nn

        if getattr(op, "op_kind", "") != "hybrid_dense_routed_moe":
            return op(x_flat, router_w)
        out_dtype = x_flat.dtype
        rl = x_flat.astype(mx.float32) @ router_w.astype(mx.float32).T  # [1, E]
        K = min(int(op.top_k), int(rl.shape[-1]))
        ti_sg = mx.stop_gradient(mx.argpartition(-rl, kth=K - 1, axis=-1)[0, :K].astype(mx.int32))  # [K]
        tv = rl[0][ti_sg]  # [K] differentiable wrt rl!
        tw = mx.softmax(tv, axis=-1)  # [K]
        if op.orig_to_local is not None:
            loc = mx.stop_gradient(op.orig_to_local[ti_sg])
            surv = mx.stop_gradient(loc >= 0)
            ti_eff = mx.stop_gradient(mx.where(surv, loc, 0).astype(mx.int32))
            tw_eff = mx.where(surv, tw, 0.0)
        else:
            ti_eff, tw_eff = ti_sg, tw
        xb = x_flat[0].astype(op.gate_up.dtype)  # [D]
        # Exact batched matmul over the K=8 active experts (no gather_mm VJP index error!)
        gu_w = mx.stop_gradient(op.gate_up[ti_eff])  # [K, 2*C_k, D]
        dn_w = mx.stop_gradient(op.down[ti_eff])     # [K, D, C_k]
        gu = mx.einsum("d,kcd->kc", xb.astype(mx.float32), gu_w.astype(mx.float32))
        g_part, u_part = mx.split(gu, 2, axis=-1)
        act = nn.silu(g_part) * u_part  # [K, C_k]
        ye = mx.einsum("kc,kdc->kd", act, dn_w.astype(mx.float32))  # [K, D]
        acc = mx.sum(ye * tw_eff[:, None], axis=0, keepdims=True)  # [1, D]

        d_act = nn.silu((xb[None, :] @ op.sh_gate.T).astype(mx.float32)) * (xb[None, :] @ op.sh_up.T).astype(mx.float32)
        acc = acc + (d_act @ op.sh_down.astype(mx.float32).T)
        if op.has_w0 and op.w0_A is not None and op.w0_B is not None:
            h0 = xb[None, :].astype(mx.float32) @ op.w0_A.astype(mx.float32).T
            acc = acc + (h0 @ op.w0_B.astype(mx.float32).T)
        return acc.astype(out_dtype)

    def jacobian_pullback_last_pos(
        self,
        prompt_ids: Sequence[int],
        target_layer: int,
        v_target: np.ndarray,
    ) -> Dict[int, np.ndarray]:
        """Exact analytical reverse-mode VJP (`mx.grad`) of `<v_target, h_mean[target_layer]>` wrt `delta_mlp[L]`!

        Prefix `0..T-2` runs once with cache; single answer position `T=1` is differentiated
        end-to-end through `L = 0..target_layer` (including all intervening DeltaNet, FullAttn,
        HC=4, RMSNorm, and HybridMoE ops!).
        """
        mx = self.mx
        m = self.model
        assert len(prompt_ids) >= 2
        prefix_ids = list(prompt_ids[:-1])
        last_id = [int(prompt_ids[-1])]

        # 1. Populate frozen prefix cache on tokens 0..T-2
        cache = m.make_cache()
        _ = self._forward_step_hooked(mx.array([prefix_ids], dtype=mx.int32), cache=cache, iv_mx=None, record_last=False, return_last_only=True)
        # Snapshot prefix states cleanly so backward never mutates cache
        snap: List[Dict[str, Any]] = []
        for L in range(target_layer + 1):
            cslot = cache[L]
            if m.layers[L].linear_attn is not None:
                snap.append({"conv": cslot["conv_state"], "rec": cslot["rec_state"]})
                mx.eval(cslot["conv_state"], cslot["rec_state"])
            else:
                snap.append({"k": cslot["k"], "v": cslot["v"]})
                mx.eval(cslot["k"], cslot["v"])

        v_mx = mx.array(np.asarray(v_target, dtype=np.float32), dtype=mx.float32)
        x_last = mx.array([last_id], dtype=mx.int32)
        e_last = m.lookup_embed(x_last, already_sub_ids=bool(m.is_core_bpe))
        if m.hc_init_weights is not None:
            h0 = (e_last[:, :, None, :] * m.hc_init_weights[None, None, :, None]).reshape(1, 1, m.HC * m.D)
        else:
            h0 = mx.tile(e_last, (1, 1, m.HC))
        mx.eval(h0)

        def scalar_objective(deltas: Any) -> Any:
            # deltas: [target_layer + 1, D] float32 perturbations added to m_out[L]
            h = h0
            for L in range(target_layer + 1):
                if L == 1 and m.structural_ple023 is not None:
                    h = m.structural_ple023(h, m.HC, m.D)
                lay = m.layers[L]
                a_in, h_pass_a, a_inj = lay.attn_hc(h)
                if lay.linear_attn is not None:
                    a_out = self._deltanet_step_differentiable(lay.linear_attn, a_in, snap[L]["conv"], snap[L]["rec"])
                else:
                    a_out = self._fullattn_step_differentiable(lay.self_attn, a_in, m.inv_freq, (snap[L]["k"], snap[L]["v"]))
                h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(1, 1, m.HC * m.D)

                m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
                m_flat = m_in.reshape(1, m.D)
                op = m.core_ops[L]
                core_o = self._core_op_step_differentiable(op, m_flat, lay.router_w)
                replaces_total = bool(getattr(op, "replaces_total_nl", False))
                if replaces_total or lay.shared_expert is None:
                    m_out = core_o.reshape(1, 1, m.D)
                else:
                    sh_o = lay.shared_expert(m_flat)
                    m_out = (sh_o.astype(mx.float32) + core_o.astype(mx.float32)).astype(m.dtype).reshape(1, 1, m.D)

                # Add zero-initialized float32 perturbation so grad gives exact d<v, h_mean[L*]>/dm_out[L]!
                m_out_p = (m_out.astype(mx.float32) + deltas[L][None, None, :]).astype(m.dtype)
                h = h_pass_m + (m_out_p[:, :, None, :] * m_inj[:, :, :, None]).reshape(1, 1, m.HC * m.D)
                if lay.post_procrustes_Q is not None:
                    h = (h.reshape(1, 1, m.HC, m.D) @ lay.post_procrustes_Q.T).reshape(1, 1, m.HC * m.D)

            h_mean_t = mx.mean(h[0, 0].reshape(m.HC, m.D).astype(mx.float32), axis=0)
            return mx.sum(h_mean_t * v_mx)

        zeros = mx.zeros((target_layer + 1, m.D), dtype=mx.float32)
        grads = mx.grad(scalar_objective)(zeros)
        mx.eval(grads)
        g_np = np.array(grads, dtype=np.float32)
        return {L: g_np[L].copy() for L in range(target_layer + 1)}
