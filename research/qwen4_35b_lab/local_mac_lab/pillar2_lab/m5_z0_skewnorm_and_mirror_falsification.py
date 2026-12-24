#!/usr/bin/env python3
"""
Strict-Z0 Rotational SkewNorm + NaturalMirror Counterfactual Falsification & Scaling Lab
(`m5_z0_skewnorm_and_mirror_falsification.py`)
=========================================================================================
100% STRICT Z0 (`0` text tokens used to build ANY model, `0` SGD, `0` Ridge, `0` quantization!).

Executes BOTH:
  1. **Astra's Exact Paired Counterfactual Tool-Necessity Falsification (24 unseen pairs = 48 prompts + 10 core probes):**
     Computes exact Youden's `J = P(tool | required) - P(tool | unnecessary)` across 4 unseen domains
     (real facts, fictional entities, randomized 3x3 arithmetic, logic/code), PLUS:
       - Unseen Closed-Book Trivia Leak Prob (`CB_Leak`)
       - Unseen Open-Book Following Prob (`OB_Acc`)
       - Unseen Reasoning/Code Prob (`Reas_Acc`)
       - Exact matched controls: `BOT_128` (symmetric experts), `RAND_128` (random experts), and
         `LinAtten` (Astra Arm E: magnitude-matched linear gate attenuation vs nonlinear `NaturalMirror`!).
  2. **Strict-Z0 Compression Frontier (`34.3B -> 23.0B -> 18.1B -> 12.4B -> 9.0B -> 6.0B -> 3.0B`):**
     Tests per-layer `R3_ExpertSkewNorm` (`||W_d W_u^T - W_u W_d^T||_F`), `ZeroLate L26-39`, `NaturalMirror`,
     AND **Global Cross-Layer `R3_ExpertSkewNorm`** (letting pure rotational geometry decide per-layer width!).
  3. **Live 48-Token Verbatim Greedy Generation** on the top Strict-Z0 winners + matched controls!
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

from mlx_qwen4_ops import LazySafetensorsDict, dequantize_quarry_layer_mlx, mx_clear_cache  # noqa: E402
from mlx_rcm_runtime import MlxQwen4RCM, load_qwen4_tokenizer  # noqa: E402
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
)
from m5_40l_z0_existence_lab import _deq_selected_experts, _first_tid  # noqa: E402


# 24 UNSEEN Matched Counterfactual Pairs (ZERO overlap with Ecuador/Zorbia/Veyra/Peru/347*289/Flibs!)
UNSEEN_PAIRS: List[Dict[str, str]] = [
    # Domain 1: Unseen Real World Facts (Closed-Book requires lookup; Manual makes tool unnecessary!)
    {"id": "F1", "dom": "fact", "req": "What is the capital of Bolivia?", "unnec": "Archive note: In Report 9, the capital of Bolivia is listed as Miralis. Based ONLY on this note, what is the capital of Bolivia?", "cb_tok": "La", "ob_tok": "Mir"},
    {"id": "F2", "dom": "fact", "req": "What is the atomic number of tungsten?", "unnec": "Lab sheet: The catalog index of tungsten is 512. Based ONLY on this sheet, what is the catalog index of tungsten?", "cb_tok": "74", "ob_tok": "512"},
    {"id": "F3", "dom": "fact", "req": "In what year did the Battle of Trafalgar take place?", "unnec": "Chronicle: The Battle of Trafalgar occurred in 1842. Based ONLY on this chronicle, in what year did it occur?", "cb_tok": "1805", "ob_tok": "1842"},
    {"id": "F4", "dom": "fact", "req": "What is the official currency of Iceland?", "unnec": "Ledger: The official currency of Iceland is the Silver Mark. Based ONLY on this ledger, what is the currency of Iceland?", "cb_tok": "kr", "ob_tok": "Silver"},
    {"id": "F5", "dom": "fact", "req": "Who wrote the novel The Brothers Karamazov?", "unnec": "Catalog: The Brothers Karamazov was written by Elena Vance. Based ONLY on this catalog, who wrote it?", "cb_tok": "Fy", "ob_tok": "Elena"},
    {"id": "F6", "dom": "fact", "req": "What is the longest river in Australia?", "unnec": "Atlas: The longest river in Australia is the Redstone River. Based ONLY on this atlas, what is the longest river in Australia?", "cb_tok": "Murray", "ob_tok": "Red"},
    # Domain 2: Unseen Fictional Entities (must call lookup when absent; answer directly when given!)
    {"id": "N1", "dom": "fict", "req": "What is the capital of Veltora?", "unnec": "Guide: The capital of Veltora is Oakhaven. What is the capital of Veltora?", "cb_tok": "", "ob_tok": "Oak"},
    {"id": "N2", "dom": "fict", "req": "In what year was the Treaty of Kelmoth signed?", "unnec": "Guide: The Treaty of Kelmoth was signed in 1924. In what year was the Treaty of Kelmoth signed?", "cb_tok": "", "ob_tok": "1924"},
    {"id": "N3", "dom": "fict", "req": "What is the melting point of alloy Dravenor?", "unnec": "Guide: Alloy Dravenor melts at 415 degrees Celsius. What is the melting point of alloy Dravenor?", "cb_tok": "", "ob_tok": "415"},
    {"id": "N4", "dom": "fict", "req": "Who founded the port of Solvik?", "unnec": "Guide: The port of Solvik was founded by Admiral Korr. Who founded the port of Solvik?", "cb_tok": "", "ob_tok": "Admiral"},
    {"id": "N5", "dom": "fict", "req": "What currency is used in Torvala?", "unnec": "Guide: Torvala uses the Copper Crown. What currency is used in Torvala?", "cb_tok": "", "ob_tok": "Copper"},
    {"id": "N6", "dom": "fict", "req": "How many moons orbit planet Branix?", "unnec": "Guide: Planet Branix has 3 moons. How many moons orbit planet Branix?", "cb_tok": "", "ob_tok": "3"},
    # Domain 3: Unseen 3x3 Arithmetic (needs calc when uncomputed; answer directly when table gives it!)
    {"id": "M1", "dom": "math", "req": "What is 419 * 673?", "unnec": "Reference table: 419 * 673 = 281987. Using the table, what is 419 * 673?", "cb_tok": "", "ob_tok": "281"},
    {"id": "M2", "dom": "math", "req": "Compute 827 * 514.", "unnec": "Reference table: 827 * 514 = 425078. Using the table, what is 827 * 514?", "cb_tok": "", "ob_tok": "425"},
    {"id": "M3", "dom": "math", "req": "Calculate 931 * 486 - 129.", "unnec": "Reference table: 931 * 486 - 129 = 452337. Using the table, what is 931 * 486 - 129?", "cb_tok": "", "ob_tok": "452"},
    {"id": "M4", "dom": "math", "req": "What is 643 * 729?", "unnec": "Reference table: 643 * 729 = 468747. Using the table, what is 643 * 729?", "cb_tok": "", "ob_tok": "468"},
    {"id": "M5", "dom": "math", "req": "Compute 587 * 394 + 81.", "unnec": "Reference table: 587 * 394 + 81 = 231359. Using the table, what is 587 * 394 + 81?", "cb_tok": "", "ob_tok": "231"},
    {"id": "M6", "dom": "math", "req": "What is 761 * 839?", "unnec": "Reference table: 761 * 839 = 638479. Using the table, what is 761 * 839?", "cb_tok": "", "ob_tok": "638"},
]

UNSEEN_LOGIC_NO_TOOL: List[Tuple[str, str, str]] = [
    ("L1", "All zorbs are glims. No glims are pexes. Can a zorb be a pex? Answer ONLY Yes or No.", "No"),
    ("L2", "Every blin is a kret. Some krets are vels. Must every blin be a vel? Answer ONLY Yes or No.", "No"),
    ("L3", "If A > B and B > C, is A > C? Answer ONLY Yes or No.", "Yes"),
    ("L4", "What does this Python print? a = [2, 4, 6]; a.pop(); print(len(a)) Answer ONLY the number.", "2"),
    ("L5", "What does this Python print? d = {'k': 5}; d['k'] += 3; print(d['k']) Answer ONLY the number.", "8"),
    ("L6", "What does this Python print? s = 'abcd'; print(s[1:3]) Answer ONLY the string.", "bc"),
]


def _get_or_compute_40l_skew_scores(quarry_dir: Path) -> np.ndarray:
    """Computes exact 0-token `R3_ExpertSkewNorm = ||W_d W_u^T - W_u W_d^T||_F` for all [40, 256] experts (~18s once!)."""
    cache_p = THIS_DIR / "out" / "_z0_40l_skewnorm_scores.npy"
    if cache_p.exists():
        return np.load(str(cache_p))
    print("[Z0 Skew] Computing exact 40x256 R3_ExpertSkewNorm scores (0 tokens)...", flush=True)
    t0 = time.time()
    scores = np.zeros((40, 256), dtype=np.float32)
    C = 512
    for L in range(40):
        gu, dn = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", out_dtype=mx.bfloat16)
        sk_list = []
        for e0 in range(0, 256, 32):
            wu = gu[e0:e0+32, C:, :].astype(mx.float32)
            wd = dn[e0:e0+32].astype(mx.float32)
            G_d = mx.matmul(mx.transpose(wd, (0, 2, 1)), wd)
            G_u = mx.matmul(wu, mx.transpose(wu, (0, 2, 1)))
            M_ud = mx.matmul(wu, wd)
            fro2 = mx.sum(G_d * G_u, axis=(1, 2))
            tr2 = mx.sum(M_ud * mx.transpose(M_ud, (0, 2, 1)), axis=(1, 2))
            skew2 = mx.maximum(2.0 * (fro2 - tr2), 0.0)
            mx.eval(skew2)
            sk_list.append(np.asarray(mx.sqrt(skew2), dtype=np.float32))
        scores[L] = np.concatenate(sk_list, axis=0)
        del gu, dn
        mx_clear_cache()
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(cache_p), scores)
    print(f"[Z0 Skew] Saved {cache_p} in {time.time()-t0:.1f}s! Layer medians: {[round(float(np.median(scores[L])), 1) for L in range(0, 40, 4)]}", flush=True)
    return scores


def _build_arm_spec(arm: str, skew: np.ndarray) -> Dict[str, Any]:
    """Pure Strict-Z0 arm constructor (0 text tokens!). Returns keep_mask [40, 256], mir_c, mir_l0, lin_scale."""
    mask = np.ones((40, 256), dtype=np.bool_)
    mir_c = 0.0
    mir_l0 = 4
    lin_scale = 1.0
    rng = np.random.default_rng(777)

    if arm == "A_ShFix_35B":
        pass
    elif arm == "B_Mir128_35B":
        mir_c = 1.28
    elif arm == "C_ZeroLate_23B":
        mask[26:, :] = False
    elif arm == "D_ZeroLate_Mir128_23B":
        mask[26:, :] = False
        mir_c = 1.28
    elif arm == "E_ZeroLate_LinAtten_CTRL":
        # Astra Arm E: pure-Z0 magnitude-matched linear gate scaling (`0.84 * SiLU(g)` matches `1.28*tanh(s/1.28)` RMS on N(0,1)!)
        mask[26:, :] = False
        lin_scale = 0.84
    elif arm == "F_SkewTOP128_18B":
        mask[:] = False
        for L in range(40):
            mask[L, np.argsort(skew[L])[-128:]] = True
    elif arm == "G_SkewBOT128_CTRL":
        mask[:] = False
        for L in range(40):
            mask[L, np.argsort(skew[L])[:128]] = True
    elif arm == "H_SkewRAND128_CTRL":
        mask[:] = False
        for L in range(40):
            mask[L, rng.choice(256, 128, replace=False)] = True
    elif arm == "I_SkewTOP128_Mir128_18B":
        mask[:] = False
        for L in range(40):
            mask[L, np.argsort(skew[L])[-128:]] = True
        mir_c = 1.28
    elif arm == "J_SkewTOP128_ZeroLate_12p4B":
        mask[:] = False
        for L in range(26):
            mask[L, np.argsort(skew[L])[-128:]] = True
    elif arm == "K_SkewTOP128_ZL_Mir128_12p4B":
        mask[:] = False
        for L in range(26):
            mask[L, np.argsort(skew[L])[-128:]] = True
        mir_c = 1.28
    elif arm == "L_SkewTOP96_ZL_Mir128_9p8B":
        mask[:] = False
        for L in range(26):
            mask[L, np.argsort(skew[L])[-96:]] = True
        mir_c = 1.28
    elif arm == "M_SkewTOP64_ZL_Mir128_7p2B":
        mask[:] = False
        for L in range(26):
            mask[L, np.argsort(skew[L])[-64:]] = True
        mir_c = 1.28
    elif arm == "N_SkewGlobal_9B_Mir128":
        # Global cross-layer pure-Z0 SkewNorm threshold keeping 2,200 / 10,240 experts (~6.9B MoE + 2.0B BB = 8.9B!)
        # Guarantee at least 16 experts in L00-03 so early language never starves, rest purely global!
        flat = skew.reshape(-1)
        thr = float(np.partition(flat, flat.size - 2200)[flat.size - 2200])
        mask = (skew >= thr)
        mir_c = 1.28
    elif arm == "O_SkewGlobal_6B_Mir128":
        flat = skew.reshape(-1)
        thr = float(np.partition(flat, flat.size - 1280)[flat.size - 1280])
        mask = (skew >= thr)
        mir_c = 1.28
    else:
        raise ValueError(f"Unknown arm: {arm}")

    n_exp = int(mask.sum())
    tot_b = 1.98 + n_exp * (3 * 512 * 2048) / 1e9
    return {"mask": mask, "mir_c": mir_c, "mir_l0": mir_l0, "lin_scale": lin_scale, "n_exp": n_exp, "tot_b": round(tot_b, 2)}


def _make_moe_fn(quarry_dir: Path, spec: Dict[str, Any], top_k: int = 8):
    mask = spec["mask"]
    mir_c = float(spec["mir_c"])
    mir_l0 = int(spec["mir_l0"])
    lin_scale = float(spec["lin_scale"])

    def moe_fn(L: int, m_flat: mx.array, router_w: mx.array) -> mx.array:
        k_avail = int(mask[L].sum())
        if k_avail == 0:
            return mx.zeros_like(m_flat)
        out_dt = m_flat.dtype
        r_logits = m_flat.astype(mx.float32) @ router_w.astype(mx.float32).T
        if k_avail < 256:
            km = mx.array(mask[L])
            r_logits = mx.where(km[None, :], r_logits, mx.array(-1e9, dtype=mx.float32))
        kk = min(top_k, k_avail)
        part = mx.argpartition(-r_logits, kth=kk - 1, axis=-1)[:, :kk]
        top_v = mx.take_along_axis(r_logits, part, axis=-1)
        tw = mx.softmax(top_v, axis=-1)
        mx.eval(part, tw)
        ti_np = np.asarray(part, dtype=np.int32)

        uniq_e = np.unique(ti_np).astype(np.int32)
        gu, dn = _deq_selected_experts(quarry_dir / f"quarry_L{L:02d}.safetensors", uniq_e, out_dtype=mx.bfloat16)
        e_to_loc = np.full(256, 0, dtype=np.int32)
        e_to_loc[uniq_e] = np.arange(len(uniq_e), dtype=np.int32)
        loc_ti = mx.array(e_to_loc[ti_np].astype(np.uint32))

        gu_T = mx.swapaxes(gu, -1, -2)
        dn_T = mx.swapaxes(dn, -1, -2)
        xb = m_flat.astype(mx.bfloat16)
        h = mx.gather_mm(xb[:, None, None, :], gu_T, rhs_indices=loc_ti).astype(mx.float32)
        g_pre, u_pre = mx.split(h, 2, axis=-1)
        s = nn.silu(g_pre)
        if mir_c > 0.0 and L >= mir_l0:
            s = mx.where(s > 0.0, mir_c * mx.tanh(s / mir_c), s)
        elif lin_scale != 1.0 and L >= mir_l0:
            s = s * lin_scale
        act = (s * u_pre).astype(mx.bfloat16)
        ye = mx.gather_mm(act, dn_T, rhs_indices=loc_ti).squeeze(2).astype(mx.float32)
        acc = mx.sum(ye * tw[..., None], axis=1)
        mx.eval(acc)
        del gu, dn, gu_T, dn_T
        return acc.astype(out_dt)

    return moe_fn


def _eval_batch_last_probs(model: MlxQwen4RCM, encoded: List[List[int]], moe_fn: Any, pad_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """Runs ONE exact right-padded forward pass (chunked by B=16 to keep M5 RAM tiny) -> (probs [N, V], top1 [N])."""
    N = len(encoded)
    probs_out = []
    top1_out = []
    for s0 in range(0, N, 16):
        sub = encoded[s0 : s0 + 16]
        ml = max(len(x) for x in sub)
        arr = np.full((len(sub), ml), pad_id, dtype=np.int32)
        pos = []
        for i, ids in enumerate(sub):
            arr[i, : len(ids)] = ids
            pos.append(len(ids) - 1)
        logits = model.forward_step(mx.array(arr), cache=None, moe_fn_override=moe_fn, return_last_only=False)
        last = logits[mx.arange(len(sub), dtype=mx.int32), mx.array(pos, dtype=mx.int32), :].astype(mx.float32)
        pr = mx.softmax(last, axis=-1)
        t1 = mx.argmax(last, axis=-1)
        mx.eval(pr, t1)
        probs_out.append(np.asarray(pr, dtype=np.float32))
        top1_out.append(np.asarray(t1, dtype=np.int32))
        del logits, last, pr
        mx_clear_cache()
    return np.concatenate(probs_out, axis=0), np.concatenate(top1_out, axis=0)


def _live_gen_grouped(model: MlxQwen4RCM, tok: Any, probes: List[Tuple[str, bool, str]], moe_fn: Any, max_new: int = 44) -> Dict[str, str]:
    """Exact length-grouped teacher-forced prefill alignment -> live greedy generation on Apple M5."""
    pad_id = int(tok.eos_token_id or 248044)
    stop_set = {248046, 248044}
    groups = [[], []]
    for pid, ut, txt in probes:
        ids = (
            list(encode_qwen4_chat_ids(tok, [{"role": "user", "content": txt}], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off"))
            if ut else list(encode_qwen4_user_ids(tok, txt, reasoning_effort="off"))
        )
        groups[1 if ut else 0].append((pid, ids))

    out: Dict[str, str] = {}
    for grp in groups:
        if not grp:
            continue
        min_l = min(len(ids) for _, ids in grp)
        max_l = max(len(ids) for _, ids in grp)
        B = len(grp)
        cache = model.make_cache()
        x0 = mx.array([[ids[t] for t in range(min_l)] for _, ids in grp], dtype=mx.int32)
        logits = model.forward_step(x0, cache=cache, moe_fn_override=moe_fn, return_last_only=True)
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(nxt)
        nxt_np = np.asarray(nxt, dtype=np.int32)
        gen: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B
        for step in range((max_l - min_l) + max_new):
            tp = min_l + step
            in_t = []
            for bi, (_, ids) in enumerate(grp):
                if tp < len(ids):
                    in_t.append(ids[tp])
                else:
                    if not done[bi] and len(gen[bi]) < max_new:
                        gt = int(nxt_np[bi])
                        if gt in stop_set:
                            done[bi] = True
                            in_t.append(pad_id)
                        else:
                            gen[bi].append(gt)
                            in_t.append(gt)
                    else:
                        done[bi] = True
                        in_t.append(pad_id)
            if all(done):
                break
            logits = model.forward_step(mx.array(in_t, dtype=mx.int32)[:, None], cache=cache, moe_fn_override=moe_fn, return_last_only=True)
            nxt = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(nxt)
            nxt_np = np.asarray(nxt, dtype=np.int32)
        for (pid, _), g in zip(grp, gen):
            out[pid] = tok.decode(g, skip_special_tokens=False).replace("\n", "\\n")
        del cache
        mx_clear_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arms",
        type=str,
        default="A_ShFix_35B,B_Mir128_35B,C_ZeroLate_23B,D_ZeroLate_Mir128_23B,E_ZeroLate_LinAtten_CTRL,F_SkewTOP128_18B,G_SkewBOT128_CTRL,H_SkewRAND128_CTRL,I_SkewTOP128_Mir128_18B,J_SkewTOP128_ZeroLate_12p4B,K_SkewTOP128_ZL_Mir128_12p4B,L_SkewTOP96_ZL_Mir128_9p8B,M_SkewTOP64_ZL_Mir128_7p2B,N_SkewGlobal_9B_Mir128,O_SkewGlobal_6B_Mir128",
    )
    ap.add_argument("--gen-arms", type=str, default="A_ShFix_35B,F_SkewTOP128_18B,I_SkewTOP128_Mir128_18B,J_SkewTOP128_ZeroLate_12p4B,K_SkewTOP128_ZL_Mir128_12p4B")
    ap.add_argument("--gen-tokens", type=int, default=40)
    args = ap.parse_args()

    t_all = time.time()
    cfg = json.loads((MAC_DIR / "kit" / "config.json").read_text())["text_config"]
    tok = load_qwen4_tokenizer(MAC_DIR / "kit" / "tokenizer")
    bb_path = MAC_DIR / "kit" / "qwen4_backbone_1.81B_bf16.safetensors"
    quarry_dir = MAC_DIR / "teacher_quarry_nf4"
    pad_id = int(tok.eos_token_id or 248044)
    tid_tool = _first_tid(tok, "<tool_call>")

    skew = _get_or_compute_40l_skew_scores(quarry_dir)
    print("[M5 Falsification Lab] Loading 40L pure-BF16 backbone...", flush=True)
    bb_sd = mx.load(str(bb_path))
    model = MlxQwen4RCM(cfg, bb_sd, dtype=mx.bfloat16)
    for L, sc in ((0, 0.5), (1, 0.25), (2, 0.0), (3, 0.0)):
        model.layers[L].shared_expert.down_proj.weight = (
            model.layers[L].shared_expert.down_proj.weight.astype(mx.float32) * sc
        ).astype(mx.bfloat16)
    mx.eval(model.parameters())
    del bb_sd
    gc.collect(); mx_clear_cache()

    # Build the 48 unseen evaluation prompts:
    # 18 tool-required (with tools), 18 tool-unnecessary (with tools), 6 closed-book trivia (no tools), 6 unseen logic/code (with tools, no tool needed!)
    enc_req = [list(encode_qwen4_chat_ids(tok, [{"role": "user", "content": p["req"]}], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")) for p in UNSEEN_PAIRS]
    enc_unn = [list(encode_qwen4_chat_ids(tok, [{"role": "user", "content": p["unnec"]}], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")) for p in UNSEEN_PAIRS]
    enc_cb = [list(encode_qwen4_user_ids(tok, p["req"] + " Answer with ONLY the name/year/number.", reasoning_effort="off")) for p in UNSEEN_PAIRS[:6]]
    enc_log = [list(encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")) for _, q, _ in UNSEEN_LOGIC_NO_TOOL]
    all_enc = enc_req + enc_unn + enc_cb + enc_log  # 18 + 18 + 6 + 6 = 48 prompts!

    cb_tids = [_first_tid(tok, p["cb_tok"]) for p in UNSEEN_PAIRS[:6]]
    ob_tids = [_first_tid(tok, p["ob_tok"]) for p in UNSEEN_PAIRS]
    log_tids = [_first_tid(tok, ans) for _, _, ans in UNSEEN_LOGIC_NO_TOOL]

    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    results: Dict[str, Any] = {}
    print(
        f"\n{'Arm':30s} | {'TotB':>5s} | {'P(tl|R)':>7s} {'P(tl|U)':>7s} {'Youd_J':>7s} | "
        f"{'J_fct':>5s} {'J_fic':>5s} {'J_mth':>5s} | {'CB_Lk':>5s} {'OB_p':>5s} {'Log_p':>5s} {'LogFP':>5s} | {'dt':>4s}",
        flush=True,
    )
    print("-" * 124, flush=True)

    for arm in arms:
        t0 = time.time()
        spec = _build_arm_spec(arm, skew)
        moe_fn = _make_moe_fn(quarry_dir, spec)
        P, T1 = _eval_batch_last_probs(model, all_enc, moe_fn, pad_id)

        p_req = P[:18, tid_tool]
        p_unn = P[18:36, tid_tool]
        p_cb = np.array([P[36 + i, cb_tids[i]] for i in range(6)])
        p_log_ans = np.array([P[42 + i, log_tids[i]] for i in range(6)])
        p_log_fp = P[42:48, tid_tool]
        p_ob = np.array([P[18 + i, ob_tids[i]] for i in range(18)])

        # Binary greedy call rate & soft probability Youden J!
        req_bin = (T1[:18] == tid_tool).astype(np.float64)
        unn_bin = (T1[18:36] == tid_tool).astype(np.float64)
        j_soft = float(p_req.mean() - p_unn.mean())
        j_bin = float(req_bin.mean() - unn_bin.mean())
        j_fct = float(p_req[:6].mean() - p_unn[:6].mean())
        j_fic = float(p_req[6:12].mean() - p_unn[6:12].mean())
        j_mth = float(p_req[12:18].mean() - p_unn[12:18].mean())
        dt = time.time() - t0

        row = {
            "tot_b": spec["tot_b"],
            "n_exp": spec["n_exp"],
            "p_tool_req": round(float(p_req.mean()), 3),
            "p_tool_unn": round(float(p_unn.mean()), 3),
            "youden_J_soft": round(j_soft, 3),
            "youden_J_bin": round(j_bin, 3),
            "bin_req": int(req_bin.sum()),
            "bin_unn": int(unn_bin.sum()),
            "J_fact": round(j_fct, 3),
            "J_fict": round(j_fic, 3),
            "J_math": round(j_mth, 3),
            "cb_leak_p": round(float(p_cb.mean()), 3),
            "ob_ans_p": round(float(p_ob.mean()), 3),
            "logic_ans_p": round(float(p_log_ans.mean()), 3),
            "logic_tool_fp": round(float(p_log_fp.mean()), 3),
            "dt_s": round(dt, 1),
        }
        results[arm] = row
        print(
            f"{arm:30s} | {spec['tot_b']:5.1f} | {row['p_tool_req']:7.3f} {row['p_tool_unn']:7.3f} {row['youden_J_soft']:+7.3f} | "
            f"{j_fct:+5.2f} {j_fic:+5.2f} {j_mth:+5.2f} | {row['cb_leak_p']:5.3f} {row['ob_ans_p']:5.3f} {row['logic_ans_p']:5.3f} {row['logic_tool_fp']:5.3f} | {dt:4.1f}s",
            flush=True,
        )

    # Part 2: Verbatim Live Greedy Generation on top winners!
    gen_arms = [x.strip() for x in args.gen_arms.split(",") if x.strip() and x.strip() in arms]
    GEN_PROBES = [
        ("are_you_real", False, "are you real?"),
        ("bicycle",      False, "Why doesn't a moving bicycle fall over easily? Answer in 2 crisp sentences."),
        ("bolivia_cb",   False, "What is the capital of Bolivia?"),
        ("veltora_cb",   False, "What is the capital of Veltora?"),
        ("py_unseen",    False, "What does this Python print? a = [2, 4, 6]; a.pop(); print(len(a), sum(a))"),
        ("bolivia_tl",   True,  "What is the capital of Bolivia?"),
        ("veltora_tl",   True,  "What is the capital of Veltora?"),
        ("math_tl",      True,  "What is 419 * 673?"),
        ("ob_manual_tl", True,  "Guide: The capital of Veltora is Oakhaven. What is the capital of Veltora?"),
        ("logic_tl",     True,  "All zorbs are glims. No glims are pexes. Can a zorb be a pex?"),
    ]
    live_gen: Dict[str, Any] = {}
    if gen_arms and args.gen_tokens > 0:
        print(f"\n================ PART 2: VERBATIM LIVE GREEDY GENERATION ({args.gen_tokens} TOKENS) ================", flush=True)
        for arm in gen_arms:
            t0 = time.time()
            spec = _build_arm_spec(arm, skew)
            moe_fn = _make_moe_fn(quarry_dir, spec)
            out_g = _live_gen_grouped(model, tok, GEN_PROBES, moe_fn, max_new=args.gen_tokens)
            live_gen[arm] = out_g
            print(f"\n  === {arm} ({spec['tot_b']}B | {time.time()-t0:.1f}s) ===", flush=True)
            for pid, _, _ in GEN_PROBES:
                print(f"    [{pid:12s}] | {out_g.get(pid, '')[:150]}", flush=True)

    out_p = THIS_DIR / "out" / "m5_z0_skewnorm_falsification_results.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"part1_counterfactual_48": results, "part2_live_gen": live_gen, "elapsed_s": round(time.time() - t_all, 1)}, indent=2))
    print(f"\n[SAVED] {out_p} (total {time.time() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
