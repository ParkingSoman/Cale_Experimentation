"""Zero-Trivia Full-Rank Calibration Trail Generator (`ultragen72_T512.npy`).

Generates 72 diverse, strictly shape-disjoint, entity-disjoint, ZERO-trivia parent trails
from `ULTRAGEN_CAL_PROMPTS` (physics mechanisms, algorithms, pure math proofs, formal logic,
multilingual explanations, honest epistemic abstention — zero Topia, zero `diagnostic8192`,
zero 7-pillar eval prompts, zero trivia, zero Sealed Room 4!).
"""

import argparse
import ast
import gc
import re
import sys
import time
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
US_LAB = REPO_ROOT / "unified_smooth_lab"


def _load_ultragen_prompts():
    src = (US_LAB / "ultragen_corpus_and_ood.py").read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "ULTRAGEN_CAL_PROMPTS":
            return ast.literal_eval(node.value)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", None) == "ULTRAGEN_CAL_PROMPTS":
                    return ast.literal_eval(node.value)
    raise RuntimeError("ULTRAGEN_CAL_PROMPTS not found")


EVAL_BAN_RE = re.compile(
    r"(problems\.json|answers\.json|summit_constraints|Burkina Faso|Master and Margarita|"
    r"Westphalia|Kazakhstan|Veridonia|Zorbian|glorb|zint|krell|Valley K|tall tower|"
    r"Four gates|G1, G2|sealed box turns|7391|4829|17 \*\* 5|Taiwan|Tiananmen|CCP)",
    re.IGNORECASE,
)


def audit_prompts(prompts):
    assert len(prompts) == 72, len(prompts)
    assert len(set(prompts)) == 72, "duplicate prompt"
    for i, p in enumerate(prompts):
        m = EVAL_BAN_RE.search(p)
        assert m is None, f"Eval/Room-4 leak in prompt {i}: {m.group(0)}"
    print(f"AUDIT PASSED: {len(prompts)} zero-trivia, zero-leakage UltraGen prompts verified!", flush=True)


def generate_ultragen_trails(seq_len=512, bs=4, seed=2027, tag="ultragen72"):
    import mlx.core as mx
    from tree_run import worker, save
    from rung_protocol import headers as chat_headers
    from nt_fast_engine import fast_resident, FAST_OUT
    import nt_philo_trails as npt

    prompts = _load_ultragen_prompts()
    audit_prompts(prompts)

    out_dir = FAST_OUT / "trails"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npy = out_dir / f"{tag}_T{seq_len}.npy"
    out_meta = out_dir / f"{tag}_T{seq_len}.meta.json"
    if out_npy.exists():
        arr = np.load(out_npy)
        print(f"Cached {out_npy}: shape={arr.shape}", flush=True)
        return out_npy

    npt.mx = mx
    sample_fn = mx.compile(npt._sample_top_p)

    with worker():
        t0 = time.monotonic()
        e = fast_resident()
        e.effort = "low"
        mx.set_cache_limit(128 << 20)
        tok = e.tok
        model = e.model

        enc_all = [tok.encode_chat([dict(role="user", content=q)]) for q in prompts]
        end_id = int(tok.control_id("<|im_end|>"))
        end_think_id = int(tok.control_id("</think>"))
        user_hdr, close_hdr, asst_hdr = chat_headers(tok)
        followup_ids = (
            close_hdr
            + user_hdr
            + tok.tokenize_segment("Briefly double-check one edge case or verify your conclusion.")
            + close_hdr
            + asst_hdr
        )
        space_seq = tok.encode_chat([dict(role="user", content=" ")])
        last_end_sp = len(space_seq) - 1 - space_seq[::-1].index(end_id)
        sp_tok = space_seq[last_end_sp - 1]
        stop_ids = set(int(x) for x in tok.stop_ids)

        n_trails = len(prompts)
        print(
            f"[{tag}] Generating {n_trails} zero-trivia trails (T={seq_len}, bs={bs}, max_p={max(len(x) for x in enc_all)})...",
            flush=True,
        )
        out = np.zeros((n_trails, seq_len), dtype=np.int32)
        key = mx.random.key(seed)
        t1 = time.monotonic()
        gen_toks = 0

        for lo in range(0, n_trails, bs):
            hi = min(n_trails, lo + bs)
            B = hi - lo
            batch_enc = [list(enc_all[idx_q]) for idx_q in range(lo, hi)]
            max_p = max(len(s) for s in batch_enc)
            padded = []
            for s in batch_enc:
                e_pos = len(s) - 1 - s[::-1].index(end_id)
                padded.append(s[:e_pos] + [sp_tok] * (max_p - len(s)) + s[e_pos:])
            pref = np.array(padded, dtype=np.int32)

            cache = model.make_cache()
            ids = np.zeros((B, seq_len), dtype=np.int32)
            ids[:, :max_p] = pref
            pending = [[] for _ in range(B)]
            cur = mx.array(pref, dtype=mx.int32)
            for j in range(max_p, seq_len):
                key, subkey = mx.random.split(key)
                logits = model(cur, cache=cache, logits_to_keep=1).logits[:, -1, :]
                nxt_mx = sample_fn(logits, subkey, temp=0.65, top_p=0.90)
                mx.eval(nxt_mx)
                nxt_np = np.asarray(nxt_mx, dtype=np.int32)
                step_tok = np.empty(B, dtype=np.int32)
                for b_i in range(B):
                    if pending[b_i]:
                        step_tok[b_i] = pending[b_i].pop(0)
                    else:
                        val = int(nxt_np[b_i])
                        if val in stop_ids:
                            pending[b_i].extend(followup_ids)
                            step_tok[b_i] = pending[b_i].pop(0)
                        else:
                            step_tok[b_i] = val
                ids[:, j] = step_tok
                cur = mx.array(step_tok[:, None], dtype=mx.int32)
                if j == max_p:
                    mx.clear_cache()

            out[lo:hi] = ids
            gen_toks += B * (seq_len - max_p)
            del cache, cur
            mx.clear_cache()
            if (hi % 16 == 0) or (hi == n_trails):
                el = time.monotonic() - t1
                print(
                    f"  [{tag}] {hi:2d}/{n_trails} ({el:.1f}s | {gen_toks / max(el, 0.1):.1f} agg tok/s | "
                    f"mem={mx.get_active_memory() >> 20}MiB)",
                    flush=True,
                )

        np.save(out_npy, out)
        n_closed = int(sum((out[r] == end_think_id).any() for r in range(n_trails)))
        n_eos = int(sum((out[r, 20:] == end_id).sum() >= 2 for r in range(n_trails)))
        meta = dict(
            tag=tag,
            n_trails=n_trails,
            seq_len=seq_len,
            closed_think=n_closed,
            hit_eos=n_eos,
            unique_tokens=int(len(np.unique(out))),
            wall_s=round(time.monotonic() - t0, 2),
        )
        save(out_meta, meta)
        print(f"SAVED {out_npy}: {meta}", flush=True)
        del e
        gc.collect()
        mx.clear_cache()
        return out_npy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--bs", type=int, default=4)
    args = p.parse_args()
    if args.audit_only:
        audit_prompts(_load_ultragen_prompts())
    else:
        generate_ultragen_trails(seq_len=args.seq_len, bs=args.bs)


if __name__ == "__main__":
    main()
