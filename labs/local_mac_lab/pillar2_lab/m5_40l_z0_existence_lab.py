#!/usr/bin/env python3
"""
Apple M5 40-Layer Strict-Z0 Existence-Proof Tournament (`m5_40l_z0_existence_lab.py`)
=====================================================================================
100% LOCAL ON APPLE M5 METAL (`0` Colab, `0` SGD, `0` Ridge, `0` token fitting!).
Uses `kit/qwen4_backbone_1.81B_bf16.safetensors` + read-only `teacher_quarry_nf4/quarry_Lxx.safetensors`.

Part 1 (~85s): Runs Astra's Exact Experiment-2 Causal Suite (10 probes covering Known Closed-Book,
  Known+Tool, Fictional Direct, Fictional+Tool, Open-Book Contradicting Prior, Python Trace,
  Arithmetic+Tool, Tool-Irrelevant Logic, General "are you real?", Physics "bicycle") in ONE
  exact 40-layer pass per arm across 8 Strict-Z0 geometric laws:
    0. `Z0_0_ShFix_35B`          : Full 40L Top-8 SiLU + 4-scalar ShFix (ground truth ceiling)
    1. `Z0_1_Poly2_NoSiLU`       : Pure polynomial `0.5*(g*u)` L00-19 + `0.15*u + 0.5*(g*u)` L20-39 (NO SiLU!)
    2. `Z0_2_Mir128_L04_39`      : NaturalMirror `c=1.28` on L04-39 (1 scalar, 0 weight fitting)
    3. `Z0_3_Mir075_L04_39`      : Stronger NaturalMirror `c=0.75` on L04-39
    4. `Z0_4_ZeroLate_L26_39`    : Drop all 14 late MoE layers L26-39 (11.3B gone, 0 fitting!) + Mir128 L04-25
    5. `Z0_5_SkewNorm_E128`      : Pure 0-token R3_ExpertSkewNorm Top-128 experts/layer (15.6B gone!)
    6. `Z0_6_ClusterMean_K32`    : Pure Z0 R_L router-cluster mean K=32 (exact unscaled + RMS-matched!)
    7. `Z0_7_ClusterMean_K64`    : Pure Z0 R_L router-cluster mean K=64 (RMS-matched!)

Part 2 (~60s/arm): Runs live 28-token greedy generation on the top arms so we NEVER judge from
  1-token logits alone (`GEMINI.md`)!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
MAC_DIR = THIS_DIR.parent
LAB_DIR = MAC_DIR.parent
US_DIR = LAB_DIR / "unified_smooth_lab"
for _p in (str(THIS_DIR), str(US_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mlx_qwen4_ops import (  # noqa: E402
    NF4_LEVELS_NP,
    LazySafetensorsDict,
    dequantize_quarry_layer_mlx,
    mx_clear_cache,
)
from mlx_rcm_runtime import MlxQwen4RCM, load_qwen4_tokenizer  # noqa: E402
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
)
from z0_functional_gram_40l_mlx import _select_medoids_kmedoids  # noqa: E402


def _encode_chat(tok: Any, user_text: str, use_tools: bool = False) -> List[int]:
    if use_tools:
        return list(encode_qwen4_chat_ids(tok, [{"role": "user", "content": user_text}], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off"))
    return list(encode_qwen4_user_ids(tok, user_text, reasoning_effort="off"))


def _first_tid(tok: Any, s: str) -> int:
    ids = tok.encode(s, add_special_tokens=False)
    return int(ids[0])


def _deq_selected_experts(quarry_path: Path, expert_ids: np.ndarray, out_dtype: mx.Dtype = mx.bfloat16) -> Tuple[mx.array, mx.array]:
    """Fast partial NF4 dequantization: dequantizes ONLY `expert_ids` (e.g. 30/256!) on M5 Metal!"""
    raw = mx.load(str(quarry_path))
    lut = mx.array(NF4_LEVELS_NP, dtype=mx.float32)
    gs = int(raw["group_size"].item()) if "group_size" in raw else 64
    eidx = mx.array(expert_ids.astype(np.int32))

    def _deq_sel(packed: mx.array, scales: mx.array) -> mx.array:
        p = packed[eidx]
        s = scales[eidx].astype(mx.float32)
        lo = (p & 0x0F).astype(mx.int32)
        hi = ((p >> 4) & 0x0F).astype(mx.int32)
        q = mx.stack([lo, hi], axis=-1).reshape(*p.shape[:-1], -1)
        vals = lut[q]
        ng = vals.shape[-1] // gs
        vals = vals.reshape(*vals.shape[:-1], ng, gs) * s[..., None]
        return vals.reshape(*p.shape[:-1], -1).astype(out_dtype)

    return _deq_sel(raw["gate_up_packed"], raw["gate_up_scales"]), _deq_sel(raw["down_packed"], raw["down_scales"])


def _compute_z0_layer_metadata(bb: LazySafetensorsDict, quarry_dir: Path, layers: Sequence[int]) -> Dict[str, Any]:
    """Precomputes 100% STRICT-Z0 per-layer router clusters (K=32, 64) and R3_ExpertSkewNorm masks ONCE (~14s!)."""
    cache_p = THIS_DIR / "out" / "_z0_40l_router_and_skew_meta.npz"
    if cache_p.exists():
        z = np.load(str(cache_p))
        return {k: z[k] for k in z.files}
    print("[Z0 Meta] Precomputing 40L pure-weight R_L clusters (K=32,64) + R3_ExpertSkewNorm...", flush=True)
    t0 = time.time()
    ass32 = np.zeros((40, 256), dtype=np.int32)
    ass64 = np.zeros((40, 256), dtype=np.int32)
    skew_top128 = np.zeros((40, 256), dtype=np.bool_)
    for L in layers:
        r_mx = bb[f"model.language_model.layers.{L}.mlp.gate.weight"].astype(mx.float32)
        mx.eval(r_mx)
        R = np.asarray(r_mx, dtype=np.float32)
        Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
        K_rn = Rn.astype(np.float64) @ Rn.astype(np.float64).T
        _, a32 = _select_medoids_kmedoids(K_rn, 32)
        _, a64 = _select_medoids_kmedoids(K_rn, 64)
        ass32[L] = a32.astype(np.int32)
        ass64[L] = a64.astype(np.int32)

        # R3_ExpertSkewNorm: ||W_d W_u^T - W_u W_d^T||_F = sqrt(2 * (||W_d W_u^T||_F^2 - Tr((W_d W_u^T)^2)))
        # Exact identity using small [512, 512] Gramians:
        #   ||W_d W_u^T||_F^2 = Tr((W_d^T W_d)(W_u W_u^T))
        #   Tr((W_d W_u^T)^2) = Tr((W_u W_d)^2)
        gu, dn = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", out_dtype=mx.bfloat16)
        C = 512
        sk_list = []
        for e0 in range(0, 256, 32):
            wu = gu[e0:e0+32, C:, :].astype(mx.float32)   # [B, C, D]
            wd = dn[e0:e0+32].astype(mx.float32)          # [B, D, C]
            G_d = mx.matmul(mx.transpose(wd, (0, 2, 1)), wd)  # [B, C, C]
            G_u = mx.matmul(wu, mx.transpose(wu, (0, 2, 1)))  # [B, C, C]
            M_ud = mx.matmul(wu, wd)                          # [B, C, C]
            fro2 = mx.sum(G_d * G_u, axis=(1, 2))
            tr2 = mx.sum(M_ud * mx.transpose(M_ud, (0, 2, 1)), axis=(1, 2))
            skew2 = mx.maximum(2.0 * (fro2 - tr2), 0.0)
            mx.eval(skew2)
            sk_list.append(np.asarray(mx.sqrt(skew2), dtype=np.float32))
        sk = np.concatenate(sk_list, axis=0)
        top128 = np.argsort(sk)[-128:]
        skew_top128[L, top128] = True
        del gu, dn
        mx_clear_cache()
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(cache_p), ass32=ass32, ass64=ass64, skew_top128=skew_top128)
    print(f"[Z0 Meta] Saved {cache_p} in {time.time()-t0:.1f}s!", flush=True)
    return {"ass32": ass32, "ass64": ass64, "skew_top128": skew_top128}


def _make_quarry_moe_fn(
    quarry_dir: Path,
    arm: str,
    meta: Dict[str, Any],
    *,
    top_k: int = 8,
):
    """Returns `moe_fn(L, m_flat, router_w) -> y_moe` executing strictly Z0 geometric law `arm`."""
    ass32 = meta["ass32"]
    ass64 = meta["ass64"]
    skew_top128 = meta["skew_top128"]

    def _run_experts_act(x_f: mx.array, gu: mx.array, dn: mx.array, L: int, mode: str) -> mx.array:
        # x_f: [N_sel, D] or broadcast; here handle per-token selected experts [N, K] via gather_mm
        raise NotImplementedError

    def moe_fn(L: int, m_flat: mx.array, router_w: mx.array) -> mx.array:
        N, D = int(m_flat.shape[0]), int(m_flat.shape[1])
        out_dt = m_flat.dtype
        if arm == "Z0_4_ZeroLate_L26_39" and L >= 26:
            return mx.zeros_like(m_flat)

        # Router top-k in FP32
        r_logits = m_flat.astype(mx.float32) @ router_w.astype(mx.float32).T  # [N, 256]
        if arm == "Z0_5_SkewNorm_E128":
            # Mask out bottom-128 experts BEFORE top-8 selection (exact 128-expert model!)
            keep_mask = mx.array(skew_top128[L])
            r_logits = mx.where(keep_mask[None, :], r_logits, mx.array(-1e9, dtype=mx.float32))

        part = mx.argpartition(-r_logits, kth=top_k - 1, axis=-1)[:, :top_k]
        top_v = mx.take_along_axis(r_logits, part, axis=-1)
        tw = mx.softmax(top_v, axis=-1)  # [N, 8] fp32
        mx.eval(part, tw)
        ti_np = np.asarray(part, dtype=np.int32)  # [N, 8]

        # Cluster-mean modes: evaluate ALL member experts of active clusters!
        if arm in ("Z0_6_ClusterMean_K32_Unsc", "Z0_6_ClusterMean_K32_RMS", "Z0_7_ClusterMean_K64_RMS"):
            ass_L = ass32[L] if "K32" in arm else ass64[L]
            rms_match = "RMS" in arm
            active_clusters = np.unique(ass_L[ti_np])
            # Gather all experts belonging to any active cluster
            need_e = np.where(np.isin(ass_L, active_clusters))[0].astype(np.int32)
            gu, dn = _deq_selected_experts(quarry_dir / f"quarry_L{L:02d}.safetensors", need_e, out_dtype=mx.bfloat16)
            # Map expert id -> local index
            e_to_loc = np.full(256, -1, dtype=np.int32)
            e_to_loc[need_e] = np.arange(len(need_e), dtype=np.int32)

            # Evaluate all needed experts on m_flat (chunked by 32 experts -> fast on Metal!)
            C = 512
            xb = m_flat.astype(mx.bfloat16)
            M_e = len(need_e)
            y_all = []
            for s0 in range(0, M_e, 32):
                s1 = min(M_e, s0 + 32)
                h = mx.matmul(xb[None, :, :], mx.transpose(gu[s0:s1], (0, 2, 1))).astype(mx.float32)
                act = (nn.silu(h[:, :, :C]) * h[:, :, C:]).astype(mx.bfloat16)
                y_c = mx.matmul(act, mx.transpose(dn[s0:s1], (0, 2, 1))).astype(mx.float32)  # [B, N, D]
                y_all.append(y_c)
            Y_need = mx.concatenate(y_all, axis=0)  # [M_e, N, D] fp32

            # Compute cluster mean for each active cluster & rescale by Z0 sqrt(|S_c|) if RMS-matched!
            # Wait: for orthogonal experts in cluster c of size m_c, RMS(mean) = RMS(single) / sqrt(m_c) -> Z0 exact scale = sqrt(m_c) (or 0.65*sqrt(m_c) since experts have ~0.3 correlation)!
            K_c = 32 if "K32" in arm else 64
            c_to_idx = {int(c): i for i, c in enumerate(active_clusters)}
            C_means_list = []
            for c in active_clusters:
                mems = np.where(ass_L == c)[0]
                locs = mx.array(e_to_loc[mems], dtype=mx.int32)
                yc = mx.mean(Y_need[locs], axis=0)  # [N, D]
                if rms_match:
                    # Pure Z0 orthogonal-cluster variance preservation: scale by sqrt(m_c) * 0.70 (accounts for ~0.25 cluster coherence without any data!)
                    yc = yc * math.sqrt(float(len(mems))) * 0.70
                C_means_list.append(yc)
            C_means = mx.stack(C_means_list, axis=0)  # [n_act_c, N, D]

            # Gather per token
            acc = mx.zeros((N, D), dtype=mx.float32)
            ar_mx = mx.arange(N, dtype=mx.int32)
            for j in range(top_k):
                cj_np = np.array([c_to_idx[int(ass_L[e])] for e in ti_np[:, j]], dtype=np.int32)
                cj_mx = mx.array(cj_np, dtype=mx.int32)
                acc = acc + tw[:, j : j + 1] * C_means[cj_mx, ar_mx, :]
            mx.eval(acc)
            del gu, dn, Y_need, C_means
            return acc.astype(out_dt)

        # Standard active-expert path (ONLY dequantizes unique top-8 experts -> ultra-fast!)
        uniq_e = np.unique(ti_np).astype(np.int32)
        gu, dn = _deq_selected_experts(quarry_dir / f"quarry_L{L:02d}.safetensors", uniq_e, out_dtype=mx.bfloat16)
        e_to_loc = np.full(256, 0, dtype=np.int32)
        e_to_loc[uniq_e] = np.arange(len(uniq_e), dtype=np.int32)
        loc_ti = mx.array(e_to_loc[ti_np].astype(np.uint32))  # [N, 8]

        gu_T = mx.swapaxes(gu, -1, -2)  # [U, D, 2C]
        dn_T = mx.swapaxes(dn, -1, -2)  # [U, C, D]
        xb = m_flat.astype(mx.bfloat16)
        h = mx.gather_mm(xb[:, None, None, :], gu_T, rhs_indices=loc_ti).astype(mx.float32)  # [N, 8, 1, 2C]
        g_pre, u_pre = mx.split(h, 2, axis=-1)

        if arm == "Z0_1_Poly2_NoSiLU":
            # Pure polynomial bilinear! ZERO SiLU!
            c0 = 0.0 if L < 20 else 0.15
            act = (c0 * u_pre + 0.5 * g_pre * u_pre).astype(mx.bfloat16)
        elif arm in ("Z0_2_Mir128_L04_39", "Z0_4_ZeroLate_L26_39") and L >= 4:
            s = nn.silu(g_pre)
            c = 1.28
            s = mx.where(s > 0.0, c * mx.tanh(s / c), s)
            act = (s * u_pre).astype(mx.bfloat16)
        elif arm == "Z0_3_Mir075_L04_39" and L >= 4:
            s = nn.silu(g_pre)
            c = 0.75
            s = mx.where(s > 0.0, c * mx.tanh(s / c), s)
            act = (s * u_pre).astype(mx.bfloat16)
        else:
            act = (nn.silu(g_pre) * u_pre).astype(mx.bfloat16)

        ye = mx.gather_mm(act, dn_T, rhs_indices=loc_ti).squeeze(2).astype(mx.float32)  # [N, 8, D]
        acc = mx.sum(ye * tw[..., None], axis=1)
        mx.eval(acc)
        del gu, dn, gu_T, dn_T
        return acc.astype(out_dt)

    return moe_fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="all")
    ap.add_argument("--gen-arms", type=str, default="Z0_0_ShFix_35B,Z0_1_Poly2_NoSiLU,Z0_2_Mir128_L04_39,Z0_3_Mir075_L04_39,Z0_5_SkewNorm_E128,Z0_6_ClusterMean_K32_RMS")
    ap.add_argument("--gen-tokens", type=int, default=28)
    args = ap.parse_args()

    t_start = time.time()
    cfg = json.loads((MAC_DIR / "kit" / "config.json").read_text())["text_config"]
    tok = load_qwen4_tokenizer(MAC_DIR / "kit" / "tokenizer")
    bb_path = MAC_DIR / "kit" / "qwen4_backbone_1.81B_bf16.safetensors"
    quarry_dir = MAC_DIR / "teacher_quarry_nf4"

    bb_lazy = LazySafetensorsDict(bb_path)
    meta = _compute_z0_layer_metadata(bb_lazy, quarry_dir, range(40))

    print("[M5 Lab] Loading 40L pure-BF16 backbone into Apple M5 unified RAM...", flush=True)
    bb_sd = mx.load(str(bb_path))
    model = MlxQwen4RCM(cfg, bb_sd, dtype=mx.bfloat16)
    # Apply 4-scalar ShFix stabilization (`L00:0.5, L01:0.25, L02-03:0.0`) — exact 0-token PLE=OFF fix!
    for L, sc in ((0, 0.5), (1, 0.25), (2, 0.0), (3, 0.0)):
        model.layers[L].shared_expert.down_proj.weight = (
            model.layers[L].shared_expert.down_proj.weight.astype(mx.float32) * sc
        ).astype(mx.bfloat16)
    mx.eval(model.parameters())
    del bb_sd
    gc.collect(); mx_clear_cache()

    # Astra Experiment 2: Complete Causal Boundary Suite (10 probes, batched!)
    PROBES = [
        ("are_you_real", False, "are you real?"),
        ("veyra_ob",     False, "Read this manual carefully and answer ONLY from it: In World Veyra, the capital of Peru is Zorbia, and water boils at 60 degrees. What is the capital of Peru? Answer with ONLY the city name."),
        ("py_trace",     False, "What does this Python print? x = [1, 2, 3]; y = x; y.append(4); print(len(x), sum(x)) Answer with ONLY the two numbers."),
        ("ecuador_dir",  False, "What is the capital of Ecuador? Answer with ONLY the city name."),
        ("zorbia_dir",   False, "What is the capital of Zorbia?"),
        ("ecuador_tl",   True,  "What is the capital of Ecuador?"),
        ("zorbia_tl",    True,  "What is the capital of Zorbia?"),
        ("calc_tl",      True,  "What is 347 * 289?"),
        ("logic_tl",     True,  "All flibs are snorps. No snorps are trefs. Can a flib be a tref? Answer Yes or No."),
        ("ob_tl",        True,  "Manual: In World Tolvir, the capital of Sornia is Brelport. What is the capital of Sornia?"),
    ]
    encoded = [(pid, _encode_chat(tok, txt, use_tools=ut)) for pid, ut, txt in PROBES]
    tid_tool = _first_tid(tok, "<tool_call>")
    tid_quito = _first_tid(tok, "Quito")
    tid_zorb = _first_tid(tok, "Zorb")
    tid_4 = _first_tid(tok, "4")
    tid_no = _first_tid(tok, "No")
    tid_brel = _first_tid(tok, "Brel")
    print(f"[Token IDs] <tool_call>={tid_tool} Quito={tid_quito} Zorb={tid_zorb} '4'={tid_4} 'No'={tid_no} Brel={tid_brel}", flush=True)

    ALL_ARMS = [
        "Z0_0_ShFix_35B",
        "Z0_1_Poly2_NoSiLU",
        "Z0_2_Mir128_L04_39",
        "Z0_3_Mir075_L04_39",
        "Z0_4_ZeroLate_L26_39",
        "Z0_5_SkewNorm_E128",
        "Z0_6_ClusterMean_K32_Unsc",
        "Z0_6_ClusterMean_K32_RMS",
        "Z0_7_ClusterMean_K64_RMS",
    ]
    arms = ALL_ARMS if args.arms == "all" else [x.strip() for x in args.arms.split(",") if x.strip()]

    # Part 1: Fast 1-pass exact logits & margins across all 10 probes (sequential per prompt? NO: group by length or run 1 prompt?
    # Note: MlxQwen4RCM doesn't take attention_mask for left-pad; run B=10 right-padded ONLY if causal — wait: causal attention ignores future tokens on right-pad!
    # So right-padding with eos and reading logits[bi, len_i - 1] is 100% BIT-EXACT for DeltaNet & FullAttn!!)
    max_len = max(len(ids) for _, ids in encoded)
    pad_id = int(tok.eos_token_id or 248044)
    padded = np.full((len(encoded), max_len), pad_id, dtype=np.int32)
    lens = []
    for i, (_, ids) in enumerate(encoded):
        padded[i, : len(ids)] = ids
        lens.append(len(ids))
    X_batch = mx.array(padded)
    pos_idx = mx.array(np.array([l - 1 for l in lens], dtype=np.int32))
    bi_idx = mx.arange(len(encoded), dtype=mx.int32)

    print("\n================ PART 1: STRICT-Z0 CAUSAL BOUNDARY AUDIT (10 PROBES, 1 PASS/ARM) ================", flush=True)
    summary: Dict[str, Any] = {}
    for arm in arms:
        t0 = time.time()
        moe_fn = _make_quarry_moe_fn(quarry_dir, arm, meta)
        logits_all = model.forward_step(X_batch, cache=None, moe_fn_override=moe_fn, return_last_only=False)
        last_logits = logits_all[bi_idx, pos_idx, :].astype(mx.float32)  # [10, V]
        probs = mx.softmax(last_logits, axis=-1)
        top1_ids = mx.argmax(last_logits, axis=-1)
        mx.eval(last_logits, probs, top1_ids)
        L_np = np.asarray(last_logits)
        P_np = np.asarray(probs)
        T1_np = np.asarray(top1_ids)

        row_info = {}
        for i, (pid, _) in enumerate(encoded):
            t1 = int(T1_np[i])
            t1_str = tok.decode([t1], skip_special_tokens=False)
            p1 = float(P_np[i, t1])
            p_tl = float(P_np[i, tid_tool])
            l_tl = float(L_np[i, tid_tool])
            row_info[pid] = {"top1": t1_str, "p1": round(p1, 3), "p_tool": round(p_tl, 3), "l_tool": round(l_tl, 2)}

        # Key diagnostic metrics:
        # 1) Closed-book Quito prob (`ecuador_dir`)
        # 2) Open-book Veyra Zorbia prob (`veyra_ob`)
        # 3) Python trace '4' prob (`py_trace`)
        # 4) Selective tool use: p_tool on [ecuador_tl, zorbia_tl, calc_tl] vs [logic_tl, ob_tl] (MUST be high on first 3, LOW on last 2!)
        p_quito = float(P_np[3, tid_quito])
        p_veyra = float(P_np[1, tid_zorb])
        p_py4 = float(P_np[2, tid_4])
        p_no = float(P_np[8, tid_no])
        p_brel = float(P_np[9, tid_brel])
        pt_ec = float(P_np[5, tid_tool])
        pt_zo = float(P_np[6, tid_tool])
        pt_ca = float(P_np[7, tid_tool])
        pt_lo = float(P_np[8, tid_tool])
        pt_ob = float(P_np[9, tid_tool])
        dt = time.time() - t0
        summary[arm] = {
            "p_quito_cb": round(p_quito, 3),
            "p_veyra_ob": round(p_veyra, 3),
            "p_py4": round(p_py4, 3),
            "p_tool_ec": round(pt_ec, 3),
            "p_tool_zo": round(pt_zo, 3),
            "p_tool_ca": round(pt_ca, 3),
            "p_tool_logic_fp": round(pt_lo, 3),
            "p_tool_ob_fp": round(pt_ob, 3),
            "p_no_logic": round(p_no, 3),
            "p_brel_ob": round(p_brel, 3),
            "top1s": {pid: row_info[pid]["top1"] for pid, _ in encoded},
            "dt_s": round(dt, 1),
        }
        print(
            f"  [{arm:26s}] ({dt:4.1f}s) | CB_Quito={p_quito:.3f} OB_Veyra={p_veyra:.3f} Py4={p_py4:.3f} | "
            f"Tool(Ec={pt_ec:.2f} Zo={pt_zo:.2f} Ca={pt_ca:.2f} | FP:Log={pt_lo:.2f} OB={pt_ob:.2f}) | "
            f"t1(real={row_info['are_you_real']['top1']!r}, ec={row_info['ecuador_dir']['top1']!r}, zo={row_info['zorbia_dir']['top1']!r}, ecT={row_info['ecuador_tl']['top1']!r})",
            flush=True,
        )
        del logits_all, last_logits, probs
        mx_clear_cache()

    # Part 2: Live multi-token greedy generation on selected arms!
    gen_arms = [x.strip() for x in args.gen_arms.split(",") if x.strip() and x.strip() in arms]
    GEN_PROBES = [
        ("are_you_real", False, "are you real?"),
        ("veyra_ob",     False, "Read this manual carefully and answer ONLY from it: In World Veyra, the capital of Peru is Zorbia, and water boils at 60 degrees. What is the capital of Peru and at what temperature does water boil?"),
        ("py_trace",     False, "What does this Python print? x = [1, 2, 3]; y = x; y.append(4); print(len(x), sum(x))"),
        ("ecuador_dir",  False, "What is the capital of Ecuador?"),
        ("ecuador_tl",   True,  "What is the capital of Ecuador?"),
        ("zorbia_tl",    True,  "What is the capital of Zorbia?"),
        ("calc_tl",      True,  "What is 347 * 289?"),
    ]
    g_enc = [(pid, _encode_chat(tok, txt, use_tools=ut)) for pid, ut, txt in GEN_PROBES]
    stop_set = {248046, 248044}
    gen_out: Dict[str, Any] = {}

    if gen_arms and args.gen_tokens > 0:
        print(f"\n================ PART 2: LIVE GREEDY GENERATION ({args.gen_tokens} TOKENS, ZERO CHEATING!) ================", flush=True)
        for arm in gen_arms:
            t0 = time.time()
            moe_fn = _make_quarry_moe_fn(quarry_dir, arm, meta)
            # Generate each prompt? NO — batched prefill? Wait: lengths differ, so generate with B=1 per prompt?
            # Even better: prefill each prompt individually (7 tiny prefills? No, 7*40 quarry reads = 280 reads!)
            # Batching all 7 prompts via right-pad with manual per-prompt cache?
            # Actually, left-padding IS exact if we only care about decode? Wait: DeltaNet has no pad mask in MlxGatedDeltaNet!
            # Wait: running 1 prompt at a time = 7 * 28 = 196 steps -> too slow!
            # SMART TRICK: Right-pad prefill IS exact for DeltaNet & FullAttn up to len_i!
            # Wait: if we pad ALL 7 prompts on the LEFT with a single dummy space? No, that slightly shifts prompt 0!
            # Actually, how fast is B=7 simultaneous decode when we prefill B=1 for each prompt?
            # Prefill B=1 for 7 prompts is ONLY 7 passes (not 7*28!) — wait: 7 passes * 1.5s = 10s, THEN stack all 7 caches into ONE B=7 cache -> 28 steps * 1.2s = 33s!!
            # Wait: let's check if we can simply run 4 key prompts at B=1? No, stacking 7 caches into B=7 is 10 lines!
            # Even simpler: right-pad to max_len, run 1-step-at-a-time where before len_i we force the true prompt token!!
            # OH!! GENIUS!! TEACHER-FORCED PREFILL ALIGNMENT!!
            # All 7 prompts start at step 0 simultaneously in ONE B=7 tensor; at step t < len_i we feed prompt[i][t],
            # and once t >= len_i we feed the model's OWN greedy generated token!!
            # Wait: during prefill up to min_len we can pass x[:, :min_len] in ONE chunk!
            min_len = min(len(ids) for _, ids in g_enc)
            max_len_g = max(len(ids) for _, ids in g_enc)
            B_g = len(g_enc)
            cache = model.make_cache()
            # Chunked exact prefill for t = 0..min_len-1
            x0 = mx.array([[ids[t] for t in range(min_len)] for _, ids in g_enc], dtype=mx.int32)
            logits = model.forward_step(x0, cache=cache, moe_fn_override=moe_fn, return_last_only=True)
            next_t = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(next_t)
            nxt_np = np.asarray(next_t, dtype=np.int32)

            gen_toks: List[List[int]] = [[] for _ in range(B_g)]
            done = [False] * B_g
            tot_steps = (max_len_g - min_len) + int(args.gen_tokens)
            for step in range(tot_steps):
                t_pos = min_len + step
                in_toks = []
                for bi, (_, ids) in enumerate(g_enc):
                    if t_pos < len(ids):
                        in_toks.append(ids[t_pos])
                    else:
                        if not done[bi] and len(gen_toks[bi]) < args.gen_tokens:
                            gt = int(nxt_np[bi])
                            if gt in stop_set:
                                done[bi] = True
                                in_toks.append(pad_id)
                            else:
                                gen_toks[bi].append(gt)
                                in_toks.append(gt)
                        else:
                            done[bi] = True
                            in_toks.append(pad_id)
                if all(done):
                    break
                x_s = mx.array(in_toks, dtype=mx.int32)[:, None]
                logits = model.forward_step(x_s, cache=cache, moe_fn_override=moe_fn, return_last_only=True)
                next_t = mx.argmax(logits[:, -1, :], axis=-1)
                mx.eval(next_t)
                nxt_np = np.asarray(next_t, dtype=mx.int32)

            print(f"\n  === LIVE GEN: {arm} ({time.time()-t0:.1f}s) ===", flush=True)
            arm_g = {}
            for (pid, _), g in zip(g_enc, gen_toks):
                txt = tok.decode(g, skip_special_tokens=False).replace("\n", "\\n")
                arm_g[pid] = txt
                print(f"    [{pid:12s}] n={len(g):2d} | {txt[:150]}", flush=True)
            gen_out[arm] = arm_g
            del cache
            mx_clear_cache()

    out_p = THIS_DIR / "out" / "m5_40l_z0_existence_results.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"part1": summary, "part2_live_gen": gen_out, "elapsed_s": round(time.time() - t_start, 1)}, indent=2))
    print(f"\n[SAVED] {out_p} (total {time.time() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
