#!/usr/bin/env python3
"""10-second layer-by-layer isolation of `pad_bleed_diff` between B=4 (left-padded) and B=1."""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from qwen4_q4_engine import DEFAULT_MODEL_DIR, Qwen4Q4ResidentEngine, make_left_pad_attn_mask


def run_trace(eng: Qwen4Q4ResidentEngine, seqs, track_idx: int):
    ids_mx, lp_mx, valid_mask, pos = eng._left_pad_batch(seqs)
    B, T_max = ids_mx.shape
    attn_mask = make_left_pad_attn_mask(T_max, T_max, lp_mx, eng.dtype)
    lp_t = int(np.array(lp_mx)[track_idx])
    e = eng.embed.dequant_rows(ids_mx).astype(eng.dtype)
    h = mx.tile(e, (1, 1, eng.HC))
    mx.eval(h)
    snaps = {"embed_last": np.array(h[track_idx, -1].astype(mx.float32)),
             "embed_all": np.array(h[track_idx, lp_t:].astype(mx.float32))}

    for L in range(min(8, eng.R)):
        if L == 1:
            h = eng._apply_l1_ple(h, ids_mx, lp_mx, None)
            mx.eval(h)
            snaps["L1_ple_all"] = np.array(h[track_idx, lp_t:].astype(mx.float32))
        lay = eng.layers[L]
        a_in, h_pass_a, a_inj = lay.attn_hc(h)
        if lay.linear_attn is not None:
            a_out = lay.linear_attn(a_in, valid_mask=valid_mask, cache_slot=None)
            kind = "dn"
        else:
            a_out = lay.self_attn(a_in, eng.inv_freq, pos=pos, attn_mask=attn_mask, cache_slot=None)
            kind = "fa"
        h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T_max, eng.HC * eng.D)
        m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
        m_flat = m_in.reshape(B * T_max, eng.D)
        sh_o = lay.shared_expert(m_flat).astype(mx.float32)
        moe_o = lay.moe(m_flat, lay.router_w).astype(mx.float32)
        m_out = (sh_o + moe_o).astype(eng.dtype).reshape(B, T_max, eng.D)
        h = h_pass_m + (m_out[:, :, None, :] * m_inj[:, :, :, None]).reshape(B, T_max, eng.HC * eng.D)
        mx.eval(a_in, a_out, m_out, h)
        snaps[f"L{L:02d}_{kind}_ain"] = np.array(a_in[track_idx, lp_t:].astype(mx.float32))
        snaps[f"L{L:02d}_{kind}_aout"] = np.array(a_out[track_idx, lp_t:].astype(mx.float32))
        snaps[f"L{L:02d}_{kind}_mout"] = np.array(m_out[track_idx, lp_t:].astype(mx.float32))
        snaps[f"L{L:02d}_{kind}_h"] = np.array(h[track_idx, lp_t:].astype(mx.float32))
    return snaps


def main() -> None:
    eng = Qwen4Q4ResidentEngine(DEFAULT_MODEL_DIR, ple_mode="ple_3gram")
    prompts = [
        "Trace this Python code and reply with only True or False:\np = True\nq = False\np = not p\nprint(p)",
        "Switch A is ON. Flip Switch A. Is Switch A ON? Reply Yes or No.",
        "Trace this Python code and reply with only True or False:\np = True\nq = False\np = not p\nq = p\np = q if p else False\nprint(p)",
        "What is 17 + 25? Reply with only the number.",
    ]
    seqs = [eng.encode_prompt(p, reasoning_effort="off") for p in prompts]
    print("Sequence lengths:", [len(s) for s in seqs])

    s_b4 = run_trace(eng, seqs, track_idx=1)  # shortest seq (max left pad)
    s_b1 = run_trace(eng, [seqs[1]], track_idx=0)
    print("\n=== B=4 (padded) vs B=1 (unpadded) for seq[1] ===")
    for k in s_b1:
        diff = float(np.max(np.abs(s_b4[k] - s_b1[k])))
        print(f"  {k:18s}: max_abs_diff = {diff:.6f}")

    # Also test same-length B=4 (duplicate seq[1] x4 -> zero padding, tests pure batch matmul variance!)
    s_same = run_trace(eng, [seqs[1]] * 4, track_idx=0)
    print("\n=== B=4 (same-length, ZERO padding) vs B=1 for seq[1] ===")
    for k in s_b1:
        diff = float(np.max(np.abs(s_same[k] - s_b1[k])))
        print(f"  {k:18s}: max_abs_diff = {diff:.6f}")


if __name__ == "__main__":
    main()
