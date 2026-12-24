"""Variable-Length Run-to-EOS 7-Pillar Dye Bank & Exact Unpadded Snapshot Builder.

Eliminates fixed `seq_len` truncation completely (zero mid-thought cutoffs, zero prompt
coaching!): every trail runs naturally until real `<|im_end|>` (`EOS`) with only a high
safety cap (`max_len=2048`), ensuring ~100% complete cognitive arcs:
    prompt -> <think> ... </think> -> complete answer / Pillar-7 program -> <|im_end|>

Also provides `build_ragged_snapshot()` which runs exact, zero-padding forward passes per
trail and exports the exact `L{i}.npz` format consumed by `nt_importance.py`, with exact
per-trail equal weighting (`rms_eff = rms_h * sqrt(len_trail / med_len)`) so long proofs
never drown out crisp short proofs!
"""

import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np

from nt_philo_trails import audit_zero_leakage

mx = None


def _sample_top_p(logits, key, temp=0.65, top_p=0.90):
    z = logits.astype(mx.float32) / temp
    probs = mx.softmax(z, axis=-1, precise=True)
    top_idx = mx.argpartition(probs, kth=-64, axis=-1)[..., -64:]
    top_p_vals = mx.take_along_axis(probs, top_idx, axis=-1)
    order = mx.argsort(-top_p_vals, axis=-1)
    s_idx = mx.take_along_axis(top_idx, order, axis=-1)
    s_probs = mx.take_along_axis(top_p_vals, order, axis=-1)
    csum = mx.cumsum(s_probs, axis=-1)
    keep = (csum - s_probs) < top_p
    s_probs = mx.where(keep, s_probs, 0.0)
    s_probs = s_probs / mx.maximum(mx.sum(s_probs, axis=-1, keepdims=True), 1e-20)
    u = mx.random.uniform(shape=(logits.shape[0], 1), key=key)
    pick = mx.sum(mx.cumsum(s_probs, axis=-1)[:, :-1] < u, axis=-1)
    return mx.take_along_axis(s_idx, pick[:, None], axis=-1)[:, 0].astype(mx.int32)


def generate_eos_bank(n_trails=56, max_len=20480, bs=4, seed=2026, tag="philo_eos"):
    global mx
    import mlx.core as _mx
    mx = _mx
    from tree_run import save
    from nt_fast_engine import fast_resident, FAST_OUT

    TRAIL_DIR = FAST_OUT / "trails"
    TRAIL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = TRAIL_DIR / f"{tag}_n{n_trails}.json"

    prompts, stratum_names = audit_zero_leakage()
    # Exact multiple of 14 (7 pillars x 2) guarantees exact Half A == Half B balance across all 7 pillars!
    assert n_trails <= len(prompts) and n_trails % 14 == 0, f"n_trails={n_trails} must be a multiple of 14"
    prompts = prompts[:n_trails]
    stratum_names = stratum_names[:n_trails]

    t0 = time.monotonic()
    e = fast_resident()
    e.effort = "low"
    mx.set_cache_limit(128 << 20)
    tok = e.tok
    model = e.model
    sample_fn = mx.compile(_sample_top_p)

    enc_all = [tok.encode_chat([dict(role="user", content=q)]) for q in prompts]
    end_id = int(tok.control_id("<|im_end|>"))
    think_id = int(tok.control_id("<think>"))
    end_think_id = int(tok.control_id("</think>"))
    stop_ids = set(int(x) for x in tok.stop_ids)
    space_seq = tok.encode_chat([dict(role="user", content=" ")])
    last_end_sp = len(space_seq) - 1 - space_seq[::-1].index(end_id)
    sp_tok = int(space_seq[last_end_sp - 1])

    trails = [None] * n_trails
    key = mx.random.key(seed)
    t1 = time.monotonic()
    total_gen = 0

    for lo in range(0, n_trails, bs):
        hi = min(n_trails, lo + bs)
        B = hi - lo
        batch_enc = [list(enc_all[i]) for i in range(lo, hi)]
        max_p = max(len(s) for s in batch_enc)
        padded = []
        pad_counts = []
        for s in batch_enc:
            e_pos = len(s) - 1 - s[::-1].index(end_id)
            pad_n = max_p - len(s)
            pad_counts.append(pad_n)
            padded.append(s[:e_pos] + [sp_tok] * pad_n + s[e_pos:])
        pref = np.array(padded, dtype=np.int32)

        cache = model.make_cache()
        gen_lists = [list(batch_enc[b_i]) for b_i in range(B)]
        done = [False] * B
        cur = mx.array(pref, dtype=mx.int32)

        for j in range(max_p, max_len):
            key, subkey = mx.random.split(key)
            logits = model(cur, cache=cache, logits_to_keep=1).logits[:, -1, :]
            nxt_mx = sample_fn(logits, subkey, temp=0.65, top_p=0.90)
            mx.eval(nxt_mx)
            nxt_np = np.asarray(nxt_mx, dtype=np.int32)

            next_in = np.full(B, end_id, dtype=np.int32)
            for b_i in range(B):
                if done[b_i]:
                    continue
                val = int(nxt_np[b_i])
                gen_lists[b_i].append(val)
                total_gen += 1
                next_in[b_i] = val
                if val in stop_ids:
                    done[b_i] = True
            if all(done):
                break
            cur = mx.array(next_in[:, None], dtype=mx.int32)
            if j == max_p:
                mx.clear_cache()

        for b_i in range(B):
            trails[lo + b_i] = gen_lists[b_i]
            if gen_lists[b_i][-1] not in stop_ids:
                print(
                    f"  [WARNING!!] Trail {lo + b_i} ({stratum_names[lo + b_i]}) HIT SAFETY CAP {max_len} WITHOUT EOS!",
                    flush=True,
                )
        del cache, cur
        mx.clear_cache()

        el = time.monotonic() - t1
        batch_lens = [len(trails[lo + b_i]) for b_i in range(B)]
        n_closed = sum(1 for tr in trails[:hi] if end_think_id in tr)
        n_eos = sum(1 for tr in trails[:hi] if tr[-1] in stop_ids)
        print(
            f"  [EOS-Dye] {hi:2d}/{n_trails} ({el:.1f}s | {total_gen / max(el, 0.1):.1f} tok/s | "
            f"batch_lens={batch_lens} | closed_</think>={n_closed}/{hi} | hit_EOS={n_eos}/{hi} | "
            f"mem={mx.get_active_memory() >> 20}MiB)",
            flush=True,
        )
        # Incremental checkpoint save after every batch so zero work is ever lost
        save(TRAIL_DIR / f"{tag}_n{n_trails}.partial.json", dict(done=hi, trails=trails[:hi]))

    lens = [len(tr) for tr in trails]
    n_closed = sum(1 for tr in trails if end_think_id in tr)
    n_eos = sum(1 for tr in trails if tr[-1] in stop_ids)
    uniq = len(set(t for tr in trails for t in tr))

    data = dict(
        tag=tag,
        n_trails=n_trails,
        max_len=max_len,
        total_tokens=int(sum(lens)),
        unique_tokens=int(uniq),
        trails_closed_think=int(n_closed),
        trails_hit_eos=int(n_eos),
        len_min=int(min(lens)),
        len_med=int(np.median(lens)),
        len_max=int(max(lens)),
        strata=stratum_names,
        prompts=prompts,
        trails=trails,
        build_s=round(time.monotonic() - t0, 2),
    )
    save(out_json, data)
    print(
        f"EOS DYE BANK READY: {out_json} ({data['build_s']}s | total_toks={data['total_tokens']} | "
        f"uniq={uniq} | closed_</think>={n_closed}/{n_trails} | hit_EOS={n_eos}/{n_trails} | "
        f"len={data['len_min']}/{data['len_med']}/{data['len_max']})",
        flush=True,
    )
    del e
    gc.collect()
    mx.clear_cache()
    return out_json


def build_ragged_snapshot(eos_json, snap_tag="philo_eos"):
    """Exact zero-padding ragged snapshot -> `snapshots/{snap_tag}/L{i}.npz` (equal per-trail weight!)."""
    global mx
    import mlx.core as _mx
    mx = _mx
    from tree_run import save, load
    from rung_capture import D
    from nt_fast_engine import fast_resident, fast_ram_guard, _router_topk, pack_int8_g64, SNAP_ROOT

    d = load(Path(eos_json))
    trails = d["trails"]
    n_trails = len(trails)
    lens = np.array([len(tr) for tr in trails], dtype=np.int32)
    med_len = float(np.median(lens))
    # Equal per-trail weight: scale rms_h by sqrt(len_r / med_len) so (1/rms_eff)^2 ~ 1/len_r!
    trail_rms_scale = np.sqrt(lens / max(med_len, 1.0)).astype(np.float32)

    sdir = SNAP_ROOT / snap_tag
    meta_p = sdir / "meta.json"
    if meta_p.exists() and load(meta_p).get("complete"):
        print("Reusing verified ragged snapshot:", sdir, flush=True)
        return sdir

    sdir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    e = fast_resident()
    net = e.model.model

    # Keep per-trail 4-stream state in a Python list of (1, T_r, 4*D) bf16 arrays (zero padding!)
    h_list = []
    z_list = []
    for tr in trails:
        z = mx.array(np.asarray(tr, dtype=np.int32)[None, :])
        z_list.append(z)
        h_r = mx.tile(net.embed_tokens(z), (1, 1, 4))
        mx.eval(h_r)
        h_list.append(h_r)

    for i, b in enumerate(net.layers):
        fast_ram_guard()
        x_q_l, x_s_l, ix_l, w_l, rms_l = [], [], [], [], []
        nxt_list = []
        for r in range(n_trails):
            z = z_list[r]
            hc = h_list[r]
            T_r = int(z.shape[1])
            pos = mx.broadcast_to(mx.arange(T_r)[None, None, :], (3, 1, T_r))
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z, None)
                hc = hc + b.ple(hc, z, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(hc)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = (
                att(a_in, mask=None, cache=None)
                if b.is_linear
                else att(a_in, mask="causal", cache=None, position_ids=pos)
            )
            x, hx, mi = b.mlp_hyper_connection(ha, write=(a_out, ia))
            idx, prob = _router_topk(b.mlp.gate(x), b.mlp.norm_topk_prob)
            routed = mx.sum(b.mlp.switch_mlp(x, idx).astype(mx.float32) * prob[..., None].astype(mx.float32), axis=-2)
            shared = b.mlp.shared_expert(x).astype(mx.float32) * b.mlp._shared_expert_scale(x).astype(mx.float32)
            y_mlp = (routed + shared).astype(x.dtype)
            h_next = hx + (y_mlp[..., None, :] * mi[..., None]).reshape(hx.shape)
            rms_r = mx.sqrt(mx.mean(h_next.astype(mx.float32) ** 2, axis=-1)) * float(trail_rms_scale[r])
            xq, xs = pack_int8_g64(x.reshape(-1, D))
            mx.eval(xq, xs, idx, prob, rms_r, h_next)

            x_q_l.append(np.asarray(xq))
            x_s_l.append(np.asarray(xs))
            ix_l.append(np.asarray(idx.reshape(-1, 8)).astype(np.uint8))
            w_l.append(np.asarray(prob.reshape(-1, 8)).astype(np.float16))
            rms_l.append(np.asarray(rms_r.reshape(-1)).astype(np.float16))
            nxt_list.append(h_next)
            h_list[r] = None

        h_list = nxt_list
        np.savez(
            sdir / f"L{i}.npz",
            x_q=np.concatenate(x_q_l, axis=0),
            x_s=np.concatenate(x_s_l, axis=0),
            ix=np.concatenate(ix_l, axis=0),
            w=np.concatenate(w_l, axis=0),
            rms_h=np.concatenate(rms_l, axis=0),
        )
        net.layers[i] = None
        if (i + 1) % 10 == 0 or i == 0:
            mx.clear_cache()
            print(
                f"  [RaggedSnap {snap_tag}] L{i:02d} {time.monotonic() - t0:.1f}s "
                f"toks={int(lens.sum())} mem={mx.get_active_memory() >> 20}MiB",
                flush=True,
            )

    save(
        meta_p,
        dict(
            complete=True,
            ragged=True,
            n_trails=n_trails,
            total_tokens=int(lens.sum()),
            lens=lens.tolist(),
            source=str(eos_json),
            build_s=round(time.monotonic() - t0, 2),
        ),
    )
    del e, h_list, z_list
    gc.collect()
    mx.clear_cache()
    print("RAGGED SNAPSHOT READY:", sdir, flush=True)
    return sdir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gen", "snap", "all"])
    p.add_argument("--n-trails", type=int, default=56)
    p.add_argument("--max-len", type=int, default=20480)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--tag", default="philo_eos")
    args = p.parse_args()
    from tree_run import worker
    from nt_fast_engine import FAST_OUT

    json_p = FAST_OUT / "trails" / f"{args.tag}_n{args.n_trails}.json"
    with worker():
        if args.cmd in ("gen", "all"):
            json_p = generate_eos_bank(n_trails=args.n_trails, max_len=args.max_len, bs=args.bs, tag=args.tag)
        if args.cmd in ("snap", "all"):
            build_ragged_snapshot(json_p, snap_tag=f"{args.tag}_n{args.n_trails}_eos")


if __name__ == "__main__":
    main()
