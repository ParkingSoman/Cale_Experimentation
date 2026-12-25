"""Multi-Law 1-Pass Studio Neuron Scorer (`scoring.py`).

Captures donor traces in ONE 40-layer pass over the frozen 35B teacher and simultaneously computes:
  1. `score_loudness_40.npy`  : Pure activation loudness `sqrt(sum a^2)` (ZERO downstream info!)
  2. `score_l2_40.npy`        : Local output L2 energy `sqrt(sum a^2 * ||d||^2)` (`G = I`)
  3. `score_pullback_40.npy`  : Consumer pullback energy `sqrt(sum a^2 * d^T G_pull d)`
  4. `score_decision_40.npy`  : (Optional, for Micro-Jev) Decision-Logit Pullback targeting
                                `W_lm[choice_ids]` centered hyperplane + `G_pull`!
  5. `L{li:02d}.npz`          : Compact INT8-g64 donor inputs & routing for `fit_mode="donor"`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import D_MODEL, N_CHANNELS, N_EXPERTS, N_LAYERS
from .._mlx_compat import HAS_MLX, mx


def compute_decision_gram_np(W_choices: np.ndarray) -> np.ndarray:
    """Pure-CPU centered rank-K decision hyperplane Gram `G_dec` normalized to trace = D_MODEL."""
    W = np.asarray(W_choices, dtype=np.float64)
    assert W.ndim == 2 and W.shape[1] == D_MODEL and W.shape[0] >= 2
    Wc = W - W.mean(axis=0, keepdims=True)
    # Row-normalize each centered contrast direction so no single label dominates
    rn = np.linalg.norm(Wc, axis=1, keepdims=True)
    Wc = Wc / np.maximum(rn, 1e-12)
    G = Wc.T @ Wc
    tr = max(float(np.trace(G)), 1e-12)
    return (G * (float(D_MODEL) / tr)).astype(np.float32)


def _extract_lm_head_rows_mlx(model: Any, token_ids: Sequence[int]) -> np.ndarray:
    """Extract `(K, D_MODEL)` float32 unembedding rows for `token_ids` from MLX Qwen4."""
    assert HAS_MLX
    ids_mx = mx.array([int(t) for t in token_ids], dtype=mx.int32)
    head = getattr(model, "lm_head", None)
    if head is None:
        head = model.model.embed_tokens
    if hasattr(head, "scales") and head.scales is not None:
        w = mx.dequantize(
            head.weight[ids_mx],
            head.scales[ids_mx],
            head.biases[ids_mx],
            group_size=int(head.group_size),
            bits=int(head.bits),
            mode=str(head.mode),
        ).astype(mx.float32)
    else:
        w = head.weight[ids_mx].astype(mx.float32)
    mx.eval(w)
    return np.asarray(w, dtype=np.float32)


def _compute_act_sq_and_norms_mlx(
    sw: Any,
    x_list: Sequence[Any],
    idx_list: Sequence[Any],
    pw_list: Sequence[Any],
    G_pull_L: Optional[np.ndarray],
    G_dec_L: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Compute exact `(E, C)` scores for Loudness, Local-L2, Pullback, and optional Decision-Pullback."""
    assert HAS_MLX
    from ..hyper_select import _compute_down_pullback_norms_mlx

    x_all = mx.concatenate([x.astype(mx.bfloat16) for x in x_list], axis=0)
    idx_all = mx.concatenate([ix.astype(mx.int32) for ix in idx_list], axis=0)
    pw_all = mx.concatenate([pw.astype(mx.float32) for pw in pw_list], axis=0)
    N_tok, K = idx_all.shape

    flat_e = idx_all.reshape(-1)
    flat_t = mx.repeat(mx.arange(N_tok, dtype=mx.int32), K)
    flat_w = pw_all.reshape(-1)
    order = mx.argsort(flat_e)
    e_s = flat_e[order]
    t_s = flat_t[order]
    w_s = flat_w[order]

    g_mod = sw.gate_proj
    u_mod = sw.up_proj
    x_3d = x_all[:, None, :]

    act_sq = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)
    # Chunk over sorted routes to keep Metal peak memory tiny
    R = int(e_s.size)
    chunk = 8192
    for st in range(0, R, chunk):
        ed = min(R, st + chunk)
        es_c = e_s[st:ed]
        ts_c = t_s[st:ed]
        ws_c = w_s[st:ed]
        xc = x_3d[ts_c]
        g = mx.gather_qmm(
            xc,
            g_mod.weight,
            g_mod.scales,
            g_mod.biases,
            rhs_indices=es_c,
            transpose=True,
            group_size=int(g_mod.group_size),
            bits=int(g_mod.bits),
            mode=str(g_mod.mode),
            sorted_indices=True,
        ).squeeze(1).astype(mx.float32)
        u = mx.gather_qmm(
            xc,
            u_mod.weight,
            u_mod.scales,
            u_mod.biases,
            rhs_indices=es_c,
            transpose=True,
            group_size=int(u_mod.group_size),
            bits=int(u_mod.bits),
            mode=str(u_mod.mode),
            sorted_indices=True,
        ).squeeze(1).astype(mx.float32)
        a = (g * mx.sigmoid(g) * u) * ws_c[:, None]
        act_sq = act_sq.at[es_c].add(a * a)
    mx.eval(act_sq)
    act_sq_np = np.asarray(act_sq, dtype=np.float64)

    dn_l2 = _compute_down_pullback_norms_mlx(sw, None)
    dn_pb = _compute_down_pullback_norms_mlx(sw, G_pull_L) if G_pull_L is not None else dn_l2

    sc_loud = np.sqrt(np.maximum(act_sq_np, 0.0)).astype(np.float32)
    sc_l2 = np.sqrt(np.maximum(act_sq_np * dn_l2, 0.0)).astype(np.float32)
    sc_pb = np.sqrt(np.maximum(act_sq_np * dn_pb, 0.0)).astype(np.float32)
    sc_dec: Optional[np.ndarray] = None
    if G_dec_L is not None:
        dn_dec = _compute_down_pullback_norms_mlx(sw, G_dec_L)
        sc_dec = np.sqrt(np.maximum(act_sq_np * dn_dec, 0.0)).astype(np.float32)
    return sc_loud, sc_l2, sc_pb, sc_dec


def capture_multilaw_scores(
    e: Any,
    seqs: Sequence[Sequence[int]],
    valid_masks: Sequence[np.ndarray],
    out_dir: Path,
    meta: Dict[str, Any],
    *,
    choice_token_ids: Optional[Sequence[int]] = None,
    save_layer_acts: bool = True,
    batch_size: int = 4,
) -> Dict[str, np.ndarray]:
    """One 40-layer pass over frozen 35B teacher capturing all 4 scoring laws + optional donor acts."""
    assert HAS_MLX
    from nt_fast_engine import _router_topk, pack_int8_g64
    from nt_routing_xray import FAST_OUT
    from ..hardware_profile import maybe_clear_cache
    from ..hyper_select import load_pullback_gram_layer

    net = e.model.model
    out_dir.mkdir(parents=True, exist_ok=True)
    pad_id = int(getattr(e.tok, "pad_token_id", None) or 0)
    tot_toks = int(sum(np.count_nonzero(m) for m in valid_masks))

    # Optional decision hyperplane Gram for Micro-Jev tasks
    G_dec_base: Optional[np.ndarray] = None
    if choice_token_ids is not None:
        W_ch = _extract_lm_head_rows_mlx(e.model, choice_token_ids)
        G_dec_base = compute_decision_gram_np(W_ch)

    batches = []
    for i0 in range(0, len(seqs), batch_size):
        sub_s = seqs[i0 : i0 + batch_size]
        sub_v = valid_masks[i0 : i0 + batch_size]
        B_b = len(sub_s)
        T_b = max(len(s) for s in sub_s)
        ids_np = np.full((B_b, T_b), pad_id, dtype=np.int32)
        vm_flat = np.zeros((B_b, T_b), dtype=bool)
        for bi, (s, vm) in enumerate(zip(sub_s, sub_v)):
            ids_np[bi, : len(s)] = np.asarray(s, dtype=np.int32)
            vm_flat[bi, : len(vm)] = np.asarray(vm, dtype=bool)
        v_loc = np.flatnonzero(vm_flat.reshape(-1)).astype(np.int32)
        batches.append((ids_np, B_b, T_b, v_loc))

    h_T: List[np.ndarray] = []
    ids_mx: List[Any] = []
    for ids_np, _, _, _ in batches:
        z = mx.array(ids_np, dtype=mx.int32)
        he = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(he)
        ids_mx.append(z)
        h_T.append(np.asarray(he.astype(mx.float16)))
        del he
    maybe_clear_cache(force=True)

    pb_path = FAST_OUT / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if pb_path.exists() else None
    pos_cache: Dict[Tuple[int, int], Any] = {}

    def _get_pos(B_b: int, T_b: int):
        if (B_b, T_b) not in pos_cache:
            pos_cache[(B_b, T_b)] = mx.broadcast_to(mx.arange(T_b)[None, None, :], (3, B_b, T_b))
        return pos_cache[(B_b, T_b)]

    sc_loud_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    sc_l2_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    sc_pb_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    sc_dec_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32) if G_dec_base is not None else None

    t0 = time.monotonic()
    print(f"[SmorgScore] 1-pass 35B capture over {tot_toks:,} tokens ({len(batches)} batches)...", flush=True)
    for li in range(N_LAYERS):
        b = net.layers[li]
        att = b.linear_attn if b.is_linear else b.self_attn
        sw = b.mlp.switch_mlp
        sh = b.mlp.shared_expert

        xq_l, xs_l, ir_l, i8_l, w8_l = [], [], [], [], []
        x_sel, idx_sel, pw_sel = [], [], []

        for bi, (_, B_b, T_b, v_loc) in enumerate(batches):
            z = ids_mx[bi]
            ht = mx.array(h_T[bi]).astype(mx.bfloat16)
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                ht = ht + b.ple(ht, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(ht)
            a_out = (
                att(a_in, mask=None, cache=None)
                if b.is_linear
                else att(a_in, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b))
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

            v_mx = mx.array(v_loc, dtype=mx.int32)
            rms = mx.sqrt(mx.mean(hxt.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            inv_rms = (1.0 / mx.maximum(rms, 1e-4)).reshape(-1)[v_mx]
            x_v = xt.reshape(-1, D_MODEL)[v_mx]
            idx_v = idx_o.reshape(-1, 8)[v_mx]
            prob_v = prob_o.reshape(-1, 8)[v_mx]
            if save_layer_acts:
                xq, xs = pack_int8_g64(x_v)
                mx.eval(ht_next, xq, xs, inv_rms, idx_v, prob_v)
                xq_l.append(np.asarray(xq))
                xs_l.append(np.asarray(xs))
                ir_l.append(np.asarray(inv_rms.astype(mx.float16)))
                i8_l.append(np.asarray(idx_v, dtype=np.uint8))
                w8_l.append(np.asarray(prob_v.astype(mx.float16)))
            else:
                mx.eval(ht_next, x_v, inv_rms, idx_v, prob_v)
            h_T[bi] = np.asarray(ht_next.astype(mx.float16))
            x_sel.append(x_v)
            idx_sel.append(idx_v)
            pw_sel.append(prob_v.astype(mx.float32) * inv_rms.astype(mx.float32)[:, None])
            del ht, ht_next, a_in, ha, ia, a_out, xt, hxt, mit, lg, idx_o, prob_o, y_moe, sc0, g0, act0, y_sh

        G_pull_L = load_pullback_gram_layer(pb_npz, li)
        G_dec_L = None
        if G_dec_base is not None:
            # Blend downstream consumer pullback with decision-hyperplane pullback (stronger in late layers!)
            w_dec = 0.25 + 0.65 * (li / max(N_LAYERS - 1, 1))
            if G_pull_L is not None:
                G_dec_L = ((1.0 - w_dec) * G_pull_L + w_dec * G_dec_base).astype(np.float32)
            else:
                G_dec_L = G_dec_base

        s_loud, s_l2, s_pb, s_dec = _compute_act_sq_and_norms_mlx(sw, x_sel, idx_sel, pw_sel, G_pull_L, G_dec_L)
        sc_loud_40[li] = s_loud
        sc_l2_40[li] = s_l2
        sc_pb_40[li] = s_pb
        if sc_dec_40 is not None and s_dec is not None:
            sc_dec_40[li] = s_dec

        if save_layer_acts:
            np.savez(
                out_dir / f"L{li:02d}.npz",
                x_q=np.concatenate(xq_l, axis=0),
                x_s=np.concatenate(xs_l, axis=0),
                inv_rms=np.concatenate(ir_l, axis=0),
                top8_idx=np.concatenate(i8_l, axis=0),
                top8_w=np.concatenate(w8_l, axis=0),
            )
        del x_sel, idx_sel, pw_sel
        if li % 10 == 9:
            print(f"  [SmorgScore L{li+1:02d}/40] {time.monotonic() - t0:.1f}s", flush=True)
        maybe_clear_cache()

    np.save(out_dir / "score_loudness_40.npy", sc_loud_40)
    np.save(out_dir / "score_l2_40.npy", sc_l2_40)
    np.save(out_dir / "score_pullback_40.npy", sc_pb_40)
    if sc_dec_40 is not None:
        np.save(out_dir / "score_decision_40.npy", sc_dec_40)
    meta_out = dict(complete=True, capture_s=round(time.monotonic() - t0, 2), **meta)
    (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    res = {"loudness": sc_loud_40, "l2": sc_l2_40, "pullback": sc_pb_40}
    if sc_dec_40 is not None:
        res["decision"] = sc_dec_40
    return res
