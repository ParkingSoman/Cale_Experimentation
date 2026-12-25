"""Shared M5 teacher pass for masked recovery and calibration responses."""

import time
import json
from typing import Any, Dict, List, Tuple

import numpy as np
from .. import N_LAYERS, N_EXPERTS, N_CHANNELS, D_MODEL
from .._mlx_compat import mx


def capture(e, rec_seqs, rec_vms, rec_cache_dir, h_stats):
    from nt_fast_engine import _router_topk, fast_ram_guard, pack_int8_g64
    from nt_routing_xray import FAST_OUT
    from ..hyper_select import (
        compute_pullback_energy_fused_mlx,
        load_pullback_gram_layer,
    )

    net = e.model.model
    tot_rec_toks = int(sum(np.count_nonzero(m) for m in rec_vms))
    t_ext = time.monotonic()
    rec_cache_dir.mkdir(parents=True, exist_ok=True)
    pad_id = int(getattr(e.tok, "pad_token_id", None) or 0)
    bs = 4
    batches = []
    for i0 in range(0, len(rec_seqs), bs):
        sub_s = rec_seqs[i0 : i0 + bs]
        sub_v = rec_vms[i0 : i0 + bs]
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
    mx.clear_cache()

    pb_path = FAST_OUT / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if pb_path.exists() else None
    pos_cache: Dict[Tuple[int, int], Any] = {}

    def _get_pos(B_b: int, T_b: int):
        if (B_b, T_b) not in pos_cache:
            pos_cache[(B_b, T_b)] = mx.broadcast_to(
                mx.arange(T_b)[None, None, :], (3, B_b, T_b)
            )
        return pos_cache[(B_b, T_b)]

    score_rec_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    print(
        f"[M5 Extract] 1-pass 35B extraction over {tot_rec_toks:,} recovery tokens ({len(batches)} batches)...",
        flush=True,
    )
    for layer_idx in range(N_LAYERS):
        fast_ram_guard(15.5)
        b = net.layers[layer_idx]
        att = b.linear_attn if b.is_linear else b.self_attn
        sw = b.mlp.switch_mlp
        sh = b.mlp.shared_expert

        xq_l, xs_l, ir_l, i8_l, w8_l = [], [], [], [], []
        x_sel_list, idx_sel_list, pw_sel_list = [], [], []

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
                else att(
                    a_in, mask="causal", cache=None, position_ids=_get_pos(B_b, T_b)
                )
            )
            xt, hxt, mit = b.mlp_hyper_connection(ha, write=(a_out, ia))
            lg = b.mlp.gate(xt).astype(mx.float32)
            idx_o, prob_o = _router_topk(lg, b.mlp.norm_topk_prob)
            y_moe = mx.sum(
                sw(xt, idx_o).astype(mx.float32) * prob_o[..., None].astype(mx.float32),
                axis=-2,
            )
            sc0 = mx.sigmoid(b.mlp.shared_expert_gate(xt).astype(mx.float32))
            g0 = sh.gate_proj(xt)
            act0 = g0 * mx.sigmoid(g0) * sh.up_proj(xt)
            y_sh = sh.down_proj(act0).astype(mx.float32) * sc0
            ht_next = hxt + ((y_moe + y_sh)[..., None, :] * mit[..., None]).reshape(
                hxt.shape
            )

            v_mx = mx.array(v_loc, dtype=mx.int32)
            rms = mx.sqrt(mx.mean(hxt.astype(mx.float32) ** 2, axis=-1, keepdims=True))
            inv_rms = (1.0 / mx.maximum(rms, 1e-4)).reshape(-1)[v_mx]
            x_v = xt.reshape(-1, D_MODEL)[v_mx]
            idx_v = idx_o.reshape(-1, 8)[v_mx]
            prob_v = prob_o.reshape(-1, 8)[v_mx]
            xq, xs = pack_int8_g64(x_v)
            mx.eval(ht_next, xq, xs, inv_rms, idx_v, prob_v)
            h_T[bi] = np.asarray(ht_next.astype(mx.float16))

            xq_l.append(np.asarray(xq))
            xs_l.append(np.asarray(xs))
            ir_l.append(np.asarray(inv_rms.astype(mx.float16)))
            i8_l.append(np.asarray(idx_v, dtype=np.uint8))
            w8_l.append(np.asarray(prob_v.astype(mx.float16)))

            x_sel_list.append(x_v)
            idx_sel_list.append(idx_v)
            pw_sel_list.append(
                prob_v.astype(mx.float32) * inv_rms.astype(mx.float32)[:, None]
            )
            del (
                ht,
                ht_next,
                a_in,
                ha,
                ia,
                a_out,
                xt,
                hxt,
                mit,
                lg,
                idx_o,
                prob_o,
                y_moe,
                sc0,
                g0,
                act0,
                y_sh,
            )

        G_pull_L = load_pullback_gram_layer(pb_npz, layer_idx)
        sc_rec_l = compute_pullback_energy_fused_mlx(
            sw, x_sel_list, idx_sel_list, pw_sel_list, G_pull_L
        )
        score_rec_40[layer_idx] = np.asarray(sc_rec_l, dtype=np.float32)
        del x_sel_list, idx_sel_list, pw_sel_list

        np.savez(
            rec_cache_dir / f"L{layer_idx:02d}.npz",
            x_q=np.concatenate(xq_l, axis=0),
            x_s=np.concatenate(xs_l, axis=0),
            inv_rms=np.concatenate(ir_l, axis=0),
            top8_idx=np.concatenate(i8_l, axis=0),
            top8_w=np.concatenate(w8_l, axis=0),
            score_rec_energy=score_rec_40[layer_idx],
        )
        if layer_idx % 10 == 0 or layer_idx == N_LAYERS - 1:
            print(
                f"  [M5 Extract L{layer_idx:02d}/39] {time.monotonic() - t_ext:.1f}s",
                flush=True,
            )
        mx.clear_cache()

    np.save(rec_cache_dir / "score_rec_energy_40.npy", score_rec_40)
    (rec_cache_dir / "meta.json").write_text(
        json.dumps(dict(complete=True, **h_stats), indent=2), encoding="utf-8"
    )

    return score_rec_40
