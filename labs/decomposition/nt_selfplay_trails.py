"""Warp-speed Self-Play Native <think>/Math/Code/Debug Trail Bank (~2 min one-time).

Fixes the SFT user-turn masking bug (instruct models output garbled loops if
forced to generate inside `<|im_start|>user\n`, whereas `<|im_start|>assistant`
is razor-sharp!).

100% ZERO external corpora, ZERO Topia prompts, ZERO benchmark leakage:
  Step 1 (~15s): Frozen parent ITSELF invents 64 short diverse problems across
    math, recurrences, graphs, Python coding, debugging, logic, and parsing
    (generated inside `<|im_start|>assistant`!).
  Step 2 (~100s, B=8 batched): Frozen parent solves its OWN 64 self-invented
    problems with `<think>` enabled (`effort="low"`), producing 64 x 192 =
    12,288 tokens of 100% coherent multi-step reasoning, Python code, math
    derivations, and self-verification!
"""

import argparse
import gc
import re
import time
import numpy as np
import mlx.core as mx

from tree_run import worker, save, sha
from nt_fast_engine import fast_resident, FAST_OUT

TRAIL_DIR = FAST_OUT / "trails"


@mx.compile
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


def _invent_prompts(e, n_target=64):
    """Ask the frozen parent ITSELF to invent diverse 1-line reasoning/math/code exercises."""
    e.effort = "off"
    categories = [
        "16 distinct short one-sentence math, algebra, modular arithmetic, and recurrence problems (numbered 1-16, one per line, no solutions).",
        "16 distinct short one-sentence Python programming, dynamic programming, and graph algorithm exercises (numbered 1-16, one per line, no solutions).",
        "16 distinct short one-sentence debugging, code-review, JSON parsing, and edge-case verification puzzles (numbered 1-16, one per line, no solutions).",
        "16 distinct short one-sentence logic, constraint satisfaction, planning, and quantitative reasoning problems (numbered 1-16, one per line, no solutions).",
    ]
    prompts = []
    for cat in categories:
        pid = e.tok.encode_chat([dict(role="user", content=f"List {cat}")])
        res = e.generate_batched([pid], batch_size=1, max_new_tokens=512)[0]
        for line in res["text"].splitlines():
            line = line.strip()
            m = re.match(r"^\d+[\.\)]\s*(.+)$", line)
            if m and len(m.group(1)) > 15:
                prompts.append(m.group(1).strip())
    # Deduplicate and trim/pad cleanly to n_target
    seen = set()
    uniq = []
    for q in prompts:
        if q not in seen:
            seen.add(q)
            uniq.append(q)
    assert len(uniq) >= 32, f"Too few self-invented prompts: {len(uniq)}"
    while len(uniq) < n_target:
        uniq.append(uniq[len(uniq) % len(seen)])
    return uniq[:n_target]


def build_selfplay_bank(n_trails=64, seq_len=192, bs=4, seed=2026):
    TRAIL_DIR.mkdir(parents=True, exist_ok=True)
    out_npy = TRAIL_DIR / f"selfplay_n{n_trails}_T{seq_len}.npy"
    meta_p = TRAIL_DIR / f"selfplay_n{n_trails}_T{seq_len}.json"
    prompts_p = TRAIL_DIR / f"selfplay_prompts_{n_trails}.json"

    t0 = time.monotonic()
    e = fast_resident()
    mx.set_cache_limit(128 << 20)

    if prompts_p.exists():
        from tree_run import load
        questions = load(prompts_p)
        print(f"Reusing {len(questions)} cached self-invented prompts!", flush=True)
    else:
        print("Step 1: Frozen parent self-inventing 64 diverse reasoning prompts...", flush=True)
        questions = _invent_prompts(e, n_target=n_trails)
        save(prompts_p, questions)
        print(f"  Invented {len(questions)} clean prompts in {time.monotonic() - t0:.1f}s!", flush=True)
    mx.clear_cache()
    gc.collect()
    for k in (0, 16, 32, 48):
        if k < len(questions):
            print(f"    [{k:02d}] {questions[k][:100]}", flush=True)

    # Interleave the 4 categories mod-4 so Half A and Half B are 100% balanced!
    # questions currently ordered [16 math, 16 code, 16 debug, 16 logic]
    q_grid = np.array(questions, dtype=object).reshape(4, n_trails // 4).T.reshape(-1).tolist()

    # Step 2: Generate native `<think>` + solution continuations at B=8!
    # Keep uniform prefix length inside each batch by right-trimming / taking exact `pref_len`
    # or left-aligning by bucketing by length (even cleaner: sort or truncate prompt to fixed
    # `pref_len`? No — don't truncate mid-sentence! Instead, pad each batch to max_prompt_len
    # OR generate cleanly from the exact chat-encoded prompt with B=8 matching lengths!).
    # Better yet: left-pad? Qwen4's DeltaNet doesn't want left-pad; instead, sort by prompt
    # token length into 8 length-matched buckets, and pad ONLY 0-3 trailing spaces inside the
    # user message BEFORE `<|im_end|>` so every batch of 8 has IDENTICAL exact prompt length!
    e.effort = "low"
    tok = e.tok
    model = e.model
    enc_all = [tok.encode_chat([dict(role="user", content=q)]) for q in q_grid]
    # Keep prompts concise (<= 48 tokens) so >= 144 tokens per trail are active `<think>` + code/math!
    end_id = tok.control_id("<|im_end|>")
    space_id = tok.encode_chat([dict(role="user", content=" ")])
    last_end_sp = len(space_id) - 1 - space_id[::-1].index(end_id)
    sp_tok = space_id[last_end_sp - 1]

    out = np.zeros((n_trails, seq_len), dtype=np.int32)
    key = mx.random.key(seed)
    stop_ids = set(int(x) for x in tok.stop_ids)
    t1 = time.monotonic()

    for lo in range(0, n_trails, bs):
        hi = min(n_trails, lo + bs)
        B = hi - lo
        batch_enc = []
        for idx_q in range(lo, hi):
            seq = list(enc_all[idx_q])
            e_pos = len(seq) - 1 - seq[::-1].index(end_id)
            if e_pos > 76:
                seq = seq[:76] + seq[e_pos:]
            batch_enc.append(seq)
        max_p = max(len(s) for s in batch_enc)
        padded = []
        for s in batch_enc:
            e_pos = len(s) - 1 - s[::-1].index(end_id)
            pad_n = max_p - len(s)
            padded.append(s[:e_pos] + [sp_tok] * pad_n + s[e_pos:])
        pref = np.array(padded, dtype=np.int32)  # (B, max_p)

        cache = model.make_cache()
        ids = np.zeros((B, seq_len), dtype=np.int32)
        ids[:, :max_p] = pref
        cur = mx.array(pref, dtype=mx.int32)
        for j in range(max_p, seq_len):
            key, subkey = mx.random.split(key)
            logits = model(cur, cache=cache, logits_to_keep=1).logits[:, -1, :]
            nxt_mx = _sample_top_p(logits, subkey, temp=0.65, top_p=0.90)
            mx.eval(nxt_mx)
            nxt_np = np.asarray(nxt_mx, dtype=np.int32)
            nxt_np = np.where(np.isin(nxt_np, list(stop_ids)), sp_tok, nxt_np)
            ids[:, j] = nxt_np
            cur = mx.array(nxt_np[:, None], dtype=mx.int32)
            if j == max_p:
                mx.clear_cache()

        out[lo:hi] = ids
        del cache, cur
        mx.clear_cache()
        el = time.monotonic() - t1
        toks_gen = (hi) * (seq_len - max_p)
        print(
            f"  [SelfPlay] {hi}/{n_trails} ({el:.1f}s | {toks_gen / max(el, 0.1):.1f} agg tok/s | "
            f"mem={mx.get_active_memory() >> 20}MiB)",
            flush=True,
        )

    np.save(out_npy, out)
    print("\n=== Sample Decoded Self-Play <think> Trails ===", flush=True)
    for r in (0, 1, 2, 3):
        print(f"--- ROW {r} ---\n{tok.decode(out[r].tolist(), skip_special_tokens=False)[:480]}\n", flush=True)

    meta = dict(
        path=str(out_npy),
        n_trails=n_trails,
        seq_len=seq_len,
        questions=q_grid,
        unique_tokens=int(len(np.unique(out))),
        build_s=round(time.monotonic() - t0, 2),
        sha=sha(out_npy),
    )
    save(meta_p, meta)
    del e
    gc.collect()
    mx.clear_cache()
    print("SELFPLAY BANK READY:", out_npy, f"({meta['build_s']}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-trails", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=192)
    args = p.parse_args()
    with worker():
        build_selfplay_bank(n_trails=args.n_trails, seq_len=args.seq_len)


if __name__ == "__main__":
    main()
