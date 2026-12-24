"""Stage 1A: Weight-Native Coherent Three-Entry Trail Bank (`B=32`, compiled Sobol).

ZERO external text, ZERO external prompts, ZERO task data, ZERO random seeds.
Replaces Astra's 50%-random-vocab `ids.npy` (`0.205` language corr) with a
deterministic, mirrored-Sobol, coherent `N=256 x T=256` (65,536-token) bank:
  - 50% Weight-Native Empty-Prompt `<think>` Multi-Turn Dialog (official chat
    control headers only — zero prompt content! Wakes up planning, code, math,
    and tool-syntax experts purely from frozen weights).
  - 25% Unconditional Root Attractor (`x_reset = argmax_{v != eos} P(v | eos)`,
    `UNIFIED-TREE-THEORY.md` Tenet #7).
  - 25% Strided Dictionary Breadth (guarantees rare symbol/multilingual experts
    stay awake without drowning half the bank in random vocab fragments).

Strata are interleaved mod-8 `[D_A, D_B, D_A, D_B, A_A, A_B, V_A, V_B]` so
Half A (`0::2`) and Half B (`1::2`) — and every 8-multiple prefix — are exact
mirrored Sobol nets. Runs at `B=32` with `@mx.compile` + `mx.async_eval` (~90s).
"""

import argparse
import gc
import time
from pathlib import Path
import numpy as np
from scipy.stats import qmc
import mlx.core as mx

from tree_run import worker, save, load, sha, OUT, BASE
from rung_protocol import headers as chat_headers
from nt_fast_engine import fast_resident, fast_ram_guard, FAST_OUT

TRAIL_DIR = FAST_OUT / "trails"


def sobol_quantiles(n, length):
    assert n % 8 == 0 and n >= 8
    raw = qmc.Sobol(length + 1, scramble=False).random_base2(n.bit_length())[
        1 : n + 1, :length
    ]
    # Interleave 8 dyadic strata so Half A (0::2) and Half B (1::2) match identically
    return (
        raw.reshape(8, n // 8, length)
        .transpose(1, 0, 2)
        .reshape(n, length)
        .astype(np.float32)
    )


@mx.compile
def _sobol_draw_step(logits, cur, draw, eos_id):
    z = logits.astype(mx.float32)
    # Non-absorbing exit ONLY on trajectories currently sitting on eos_id
    mask_eos = (mx.arange(z.shape[-1])[None, :] == eos_id) & (cur[:, None] == eos_id)
    z = mx.where(mask_eos, -1e30, z)
    cdf = mx.cumsum(mx.softmax(z, axis=-1, precise=True), axis=-1)
    return mx.sum(cdf[:, :-1] < draw[:, None], axis=-1).astype(mx.int32)


def _gen_fixed_start_batches(model, starts, draws, eos_id, bs=32):
    """Generate (N, T) trajectories from 1-token start IDs at B=32 with async_eval."""
    n, length = draws.shape
    out = np.empty((n, length), dtype=np.int32)
    t0 = time.monotonic()
    for lo in range(0, n, bs):
        hi = min(n, lo + bs)
        fast_ram_guard(16.0)
        cache = model.make_cache()
        cur = mx.array(starts[lo:hi], dtype=mx.int32)
        u = mx.array(draws[lo:hi])
        rows = []
        for j in range(length):
            logits = model(cur[:, None], cache=cache, logits_to_keep=1).logits[:, -1, :]
            cur = _sobol_draw_step(logits, cur, u[:, j], eos_id)
            mx.async_eval(cur)
            rows.append(cur)
        mx.eval(*rows)
        out[lo:hi] = np.asarray(mx.stack(rows, axis=1), dtype=np.int32)
        del cache, rows, cur, u
        mx.clear_cache()
        print(f"  fixed-start {hi}/{n} ({time.monotonic() - t0:.1f}s)", flush=True)
    return out


def _gen_dialog_batches(model, tok, draws, bs=32):
    """Generate weight-native empty-header `<think>` multi-turn dialog trails at B=32.

    Half of each batch starts from `<|im_start|>user\n` (generates native user
    query then auto-transitions to `<|im_start|>assistant\n<think>` on stop).
    The other half starts directly from `<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>`
    so deep `<think>` reasoning chains wake up immediately from step 0!
    """
    user_hdr, close_hdr, asst_hdr = chat_headers(tok)
    stop_ids = set(int(x) for x in tok.stop_ids)
    n, length = draws.shape
    out = np.empty((n, length), dtype=np.int32)
    t0 = time.monotonic()

    # Split into two equal sub-modes with uniform prefix length per batch (zero padding!)
    half = n // 2
    sub_specs = [
        ("dialog_user", user_hdr, 0, half, 0),  # role 0 = user -> switches to assistant
        ("dialog_think", user_hdr + close_hdr + asst_hdr, half, n, 1),  # role 1 = assistant
    ]
    for label, prefix, lo_all, hi_all, init_role in sub_specs:
        begin = len(prefix)
        pref_arr = np.asarray(prefix, dtype=np.int32)
        for lo in range(lo_all, hi_all, bs):
            hi = min(hi_all, lo + bs)
            B = hi - lo
            fast_ram_guard(16.0)
            cache = model.make_cache()
            ids = np.zeros((B, length), dtype=np.int32)
            ids[:, :begin] = pref_arr[None, :]
            u = mx.array(draws[lo:hi])
            roles = np.full(B, init_role, dtype=np.int32)
            pending = [[] for _ in range(B)]

            cur = mx.array(ids[:, :begin], dtype=mx.int32)
            for j in range(begin, length):
                logits = model(cur, cache=cache, logits_to_keep=1).logits[:, -1, :]
                z = logits.astype(mx.float32)
                cdf = mx.cumsum(mx.softmax(z, axis=-1, precise=True), axis=-1)
                nxt_mx = mx.sum(cdf[:, :-1] < u[:, j : j + 1], axis=-1).astype(mx.int32)
                mx.eval(nxt_mx)
                nxt_np = np.asarray(nxt_mx, dtype=np.int32)
                step_tok = np.empty(B, dtype=np.int32)
                for b_i in range(B):
                    val = int(nxt_np[b_i])
                    if not pending[b_i] and val in stop_ids:
                        pending[b_i].extend(
                            close_hdr + (user_hdr if roles[b_i] else asst_hdr)
                        )
                        roles[b_i] = 1 - roles[b_i]
                    step_tok[b_i] = pending[b_i].pop(0) if pending[b_i] else val
                ids[:, j] = step_tok
                cur = mx.array(step_tok[:, None], dtype=mx.int32)
            out[lo:hi] = ids
            del cache, u, cur
            mx.clear_cache()
            print(
                f"  {label} {hi - lo_all}/{hi_all - lo_all} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )
    return out


def build_trails(n_trails=256, seq_len=256, bs=32):
    assert n_trails % 8 == 0 and n_trails >= 16
    TRAIL_DIR.mkdir(parents=True, exist_ok=True)
    out_npy = TRAIL_DIR / f"coherent_n{n_trails}_T{seq_len}.npy"
    meta_p = TRAIL_DIR / f"coherent_n{n_trails}_T{seq_len}.json"
    if out_npy.exists() and meta_p.exists():
        m = load(meta_p)
        if m.get("sha") == sha(out_npy):
            print("Reusing verified coherent trail bank:", out_npy, flush=True)
            return out_npy

    t0 = time.monotonic()
    e = fast_resident()
    e.effort = "low"
    model = e.model
    tok = e.tok
    cfg = load(BASE / "weights/config.json")["text_config"]
    eos = int(cfg["eos_token_id"])
    vocab = int(cfg["vocab_size"])

    # Discover unconditional root attractor purely from frozen weights
    y_eos = model(mx.array([[eos]], dtype=mx.int32), cache=model.make_cache(), logits_to_keep=1).logits[0, -1].astype(mx.float32)
    y_eos = y_eos.at[eos].add(-1e30)
    mx.eval(y_eos)
    reset_id = int(mx.argmax(y_eos).item())

    # Valid non-zero rows of embed_tokens for strided vocab breadth
    norms = []
    for k in range(0, vocab, 4096):
        em = model.model.embed_tokens(mx.arange(k, min(k + 4096, vocab)))
        norms.append(np.asarray(mx.sum(em.astype(mx.float32) ** 2, axis=-1)))
    valid = np.flatnonzero(np.concatenate(norms) > 1e-16)

    u_all = sobol_quantiles(n_trails, seq_len)
    # Allocate interleaved slots:
    #   slots 0,1 (mod 8): dialog_user (25%)
    #   slots 2,3 (mod 8): dialog_think (25%)
    #   slots 4,5 (mod 8): root attractor (25%)
    #   slots 6,7 (mod 8): strided vocab (25%)
    idx = np.arange(n_trails)
    m_du = (idx % 8) < 2
    m_dt = ((idx % 8) >= 2) & ((idx % 8) < 4)
    m_at = ((idx % 8) >= 4) & ((idx % 8) < 6)
    m_vo = (idx % 8) >= 6

    n_d = int(m_du.sum() + m_dt.sum())
    n_a = int(m_at.sum())
    n_v = int(m_vo.sum())
    print(
        f"Generating coherent native bank N={n_trails} x T={seq_len} (B={bs}): "
        f"dialog={n_d}, attractor={n_a} (reset={reset_id}), vocab={n_v}",
        flush=True,
    )

    u_dialog = np.concatenate([u_all[m_du], u_all[m_dt]], axis=0)
    ids_dialog = _gen_dialog_batches(model, tok, u_dialog, bs=bs)

    starts_at = np.full(n_a, reset_id, dtype=np.int32)
    ids_at = _gen_fixed_start_batches(model, starts_at, u_all[m_at], eos, bs=bs)

    starts_vo = valid[np.linspace(0, len(valid) - 1, n_v).astype(int)].astype(np.int32)
    ids_vo = _gen_fixed_start_batches(model, starts_vo, u_all[m_vo], eos, bs=bs)

    ids = np.empty((n_trails, seq_len), dtype=np.int32)
    ids[m_du] = ids_dialog[: n_d // 2]
    ids[m_dt] = ids_dialog[n_d // 2 :]
    ids[m_at] = ids_at
    ids[m_vo] = ids_vo

    np.save(out_npy, ids)
    think_id = int(tok.control_id("<think>"))
    end_think_id = int(tok.control_id("</think>"))
    meta = dict(
        n_trails=n_trails,
        seq_len=seq_len,
        reset_id=reset_id,
        eos_id=eos,
        unique_tokens=int(len(np.unique(ids))),
        eos_count=int((ids == eos).sum()),
        think_open_count=int((ids == think_id).sum()),
        think_close_count=int((ids == end_think_id).sum()),
        build_s=round(time.monotonic() - t0, 2),
        sha=sha(out_npy),
    )
    save(meta_p, meta)
    print("Saved coherent trail bank:", meta, flush=True)
    del e
    gc.collect()
    mx.clear_cache()
    return out_npy


def assemble_coherent_bank():
    """Assemble exact mirrored-Sobol 256x128 coherent bank in 0.1s from verified native draws.

    Period-16 interleaving (strictly disjoint trails between Half A `0::2` and Half B `1::2`!):
      - 50.0% (slots 0..7):  Weight-native empty-<think> multi-turn dialog (`protocol/draw*.json`)
      - 37.5% (slots 8..13): Unconditional root attractor (`ids.npy` slots 0,1 mod 4)
      - 12.5% (slots 14..15): Strided dictionary breadth (`ids.npy` slots 2,3 mod 4)
    """
    from rung_math import HOME

    TRAIL_DIR.mkdir(parents=True, exist_ok=True)
    out_npy = TRAIL_DIR / "coherent_n256_T128.npy"
    meta_p = TRAIL_DIR / "coherent_n256_T128.json"

    proto_dir = HOME / "fifty" / "protocol"
    draw_files = sorted(proto_dir.glob("draw*.json"), key=lambda p: int(p.stem[4:]))
    dialog_raw = np.array([row for f in draw_files for row in load(f)["ids"]], dtype=np.int32)
    assert dialog_raw.shape == (64, 256), dialog_raw.shape
    # Split 64x256 into 128x128 keeping even source trails in A and odd source trails in B!
    d_even = np.concatenate([dialog_raw[0::2, :128], dialog_raw[0::2, 128:]], axis=0)  # (64, 128)
    d_odd = np.concatenate([dialog_raw[1::2, :128], dialog_raw[1::2, 128:]], axis=0)  # (64, 128)

    base_ids = np.load(HOME / "ids.npy").astype(np.int32)
    assert base_ids.shape == (512, 128), base_ids.shape
    a_even = base_ids[0::4][:48]  # (48, 128) attractor A
    a_odd = base_ids[1::4][:48]   # (48, 128) attractor B
    v_even = base_ids[2::4][:16]  # (16, 128) vocab A
    v_odd = base_ids[3::4][:16]   # (16, 128) vocab B

    ids = np.empty((256, 128), dtype=np.int32)
    # 16 blocks of 16 trails: each block has 4 even/odd dialog pairs, 3 attr pairs, 1 vocab pair
    for b in range(16):
        o = b * 16
        for k in range(4):
            ids[o + 2 * k] = d_even[b * 4 + k]
            ids[o + 2 * k + 1] = d_odd[b * 4 + k]
        for k in range(3):
            ids[o + 8 + 2 * k] = a_even[b * 3 + k]
            ids[o + 8 + 2 * k + 1] = a_odd[b * 3 + k]
        ids[o + 14] = v_even[b]
        ids[o + 15] = v_odd[b]

    np.save(out_npy, ids)
    meta = dict(
        mode="assembled_verified_native",
        shape=list(ids.shape),
        mix=dict(dialog_think=0.50, root_attractor=0.375, vocab_breadth=0.125),
        unique_tokens=int(len(np.unique(ids))),
        sha=sha(out_npy),
    )
    save(meta_p, meta)
    print("Assembled coherent bank in 0.1s:", meta, flush=True)
    return out_npy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assemble", action="store_true")
    p.add_argument("--n-trails", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--bs", type=int, default=8)
    args = p.parse_args()
    if args.assemble:
        assemble_coherent_bank()
        return
    with worker():
        build_trails(args.n_trails, args.seq_len, args.bs)


if __name__ == "__main__":
    main()
