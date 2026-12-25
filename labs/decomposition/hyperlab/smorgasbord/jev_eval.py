"""Single-Pass System-1 Typed-Decision Evaluator (`jev_eval.py`).

Zero autoregressive prose decoding: runs a single forward prefill pass over each typed-decision
prompt, reads the exact logits on the valid choice token IDs (`SAFE/DANGEROUS`, `BUG/CLEAN`,
`CODE/MATH/SEARCH/CREATIVE/REFUSE`, `1..5`, `SAFE/RISKY`, `BLUNDER/SOUND`), and computes:
  - Accuracy & Macro-F1
  - Exact Binary AUROC (for 2-class BOOL tasks)
  - Brier Score & Expected Calibration Error (ECE)
  - Exact p50 / mean single-pass latency in milliseconds!

All metrics are pure-CPU unit-tested before running on Mac Studio.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .._mlx_compat import HAS_MLX, mx
from .eval_suites import JEV_CHOICES, get_jev_eval_items


def softmax_np(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-18)


def binary_auroc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC (handles ties cleanly, zero sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_ord[j] == s_ord[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y_ord == 1].sum())
    return float((sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg))


def compute_jev_metrics(
    logits_nk: np.ndarray,
    gold_idx: Sequence[int],
    choices: Sequence[str],
    *,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Pure-CPU calibrated decision metrics from `(N, K)` choice logits."""
    probs = softmax_np(logits_nk)
    N, K = probs.shape
    gold = np.asarray(gold_idx, dtype=np.int64)
    assert len(gold) == N and K == len(choices)
    pred = np.argmax(probs, axis=1)
    acc = float(np.mean(pred == gold))

    # Macro-F1
    f1s = []
    for c in range(K):
        tp = int(((pred == c) & (gold == c)).sum())
        fp = int(((pred == c) & (gold != c)).sum())
        fn = int(((pred != c) & (gold == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1s))

    # Multi-class Brier score (mean squared error vs one-hot)
    oh = np.zeros((N, K), dtype=np.float64)
    oh[np.arange(N), gold] = 1.0
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))

    # Top-1 Expected Calibration Error (ECE)
    conf = np.max(probs, axis=1)
    corr = (pred == gold).astype(np.float64)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if mask.any():
            ece += (float(mask.sum()) / N) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))

    auroc = binary_auroc_np((gold == 1).astype(np.int64), probs[:, 1]) if K == 2 else None

    return dict(
        n=N,
        accuracy=round(acc, 4),
        correct=int((pred == gold).sum()),
        macro_f1=round(macro_f1, 4),
        auroc=round(auroc, 4) if auroc is not None else None,
        brier=round(brier, 4),
        ece=round(ece, 4),
        mean_conf=round(float(conf.mean()), 4),
    )


def _tok_encode(tok: Any, text: str, *, allow_special: bool = False) -> List[int]:
    if hasattr(tok, "tokenize_segment"):
        return [int(x) for x in tok.tokenize_segment(text, allow_special=allow_special)]
    return [int(x) for x in tok.encode(text, add_special_tokens=False)]


def resolve_choice_token_ids(tok: Any, choices: Sequence[str]) -> List[int]:
    """Map each canonical decision label to its first subword token ID (unique across choices)."""
    ids: List[int] = []
    for ch in choices:
        toks = _tok_encode(tok, ch, allow_special=False)
        if not toks:
            raise ValueError(f"Empty tokenization for choice {ch!r}")
        ids.append(int(toks[0]))
    assert len(set(ids)) == len(ids), f"Choice first-token collision for {choices}: {ids}"
    return ids


def encode_jev_direct_prompt(tok: Any, prompt: str) -> List[int]:
    """Encode a Jev prompt with an empty `<think>\\n</think>\\n` prefix so step 0 IS the typed decision!"""
    base_ids = [
        int(x)
        for x in tok.encode_chat(
            [dict(role="user", content=prompt)],
            tools=None,
            add_generation_prompt=True,
        )
    ]
    nl = _tok_encode(tok, "\n", allow_special=False)
    tid_open = int(tok.control_id("<think>")) if hasattr(tok, "control_id") else -1
    tid_close = int(tok.control_id("</think>")) if hasattr(tok, "control_id") else -1
    if tid_open >= 0 and tid_close >= 0:
        if tid_open in base_ids[-4:]:
            return base_ids + nl + [tid_close] + nl
        return base_ids + [tid_open] + nl + [tid_close] + nl
    return base_ids + _tok_encode(tok, "<think>\n</think>\n", allow_special=True)


def evaluate_jev_task_mlx(
    e: Any,
    task: str,
    *,
    batch_size: int = 16,
    measure_single_latency: bool = True,
) -> Dict[str, Any]:
    """Run exact single-forward-pass Jev evaluation on Mac Studio Metal (0 decode tokens!)."""
    assert HAS_MLX
    items = get_jev_eval_items(task)
    choices = JEV_CHOICES[task]
    choice_ids = resolve_choice_token_ids(e.tok, choices)
    c_mx = mx.array(choice_ids, dtype=mx.int32)
    pad_id = int(getattr(e.tok, "pad_token_id", None) or 0)

    pids_all = [encode_jev_direct_prompt(e.tok, it["prompt"]) for it in items]
    gold_idx = [choices.index(it["gold"]) for it in items]

    # Measure true single-item System-1 latency (warmup 1 + 8 single-item forward passes)
    single_ms: List[float] = []
    if measure_single_latency:
        for i in range(min(9, len(pids_all))):
            z1 = mx.array([pids_all[i]], dtype=mx.int32)
            t0 = time.monotonic()
            out1 = e.model(z1)
            logits1 = out1.logits if hasattr(out1, "logits") else out1
            lg1 = logits1[0, -1, c_mx].astype(mx.float32)
            mx.eval(lg1)
            dt = (time.monotonic() - t0) * 1000.0
            if i >= 1:
                single_ms.append(dt)

    # Full batched single-pass evaluation
    t_all = time.monotonic()
    logits_rows: List[np.ndarray] = []
    for st in range(0, len(pids_all), batch_size):
        sub = pids_all[st : st + batch_size]
        B = len(sub)
        T = max(len(s) for s in sub)
        arr = np.full((B, T), pad_id, dtype=np.int32)
        last_pos = np.zeros(B, dtype=np.int32)
        for bi, s in enumerate(sub):
            arr[bi, : len(s)] = s
            last_pos[bi] = len(s) - 1
        z = mx.array(arr, dtype=mx.int32)
        out = e.model(z)
        logits_b = out.logits if hasattr(out, "logits") else out
        rows = logits_b[mx.arange(B, dtype=mx.int32), mx.array(last_pos, dtype=mx.int32)]
        sub_lg = rows[:, c_mx].astype(mx.float32)
        mx.eval(sub_lg)
        logits_rows.append(np.asarray(sub_lg, dtype=np.float32))
        del z, out, rows, sub_lg

    total_ms = (time.monotonic() - t_all) * 1000.0
    logits_nk = np.concatenate(logits_rows, axis=0)
    probs = softmax_np(logits_nk)
    metrics = compute_jev_metrics(logits_nk, gold_idx, choices)

    # Zero-gradient 1-vector prior-bias calibration fit STRICTLY on the balanced donor prompts!
    from .donors_catalog import JEV_BANKS, format_jev_prompt
    donor_pairs = JEV_BANKS[task]
    d_pids = [encode_jev_direct_prompt(e.tok, format_jev_prompt(task, txt)) for txt, _ in donor_pairs]
    B_d = len(d_pids)
    T_d = max(len(s) for s in d_pids)
    d_arr = np.full((B_d, T_d), pad_id, dtype=np.int32)
    d_last = np.zeros(B_d, dtype=np.int32)
    for bi, s in enumerate(d_pids):
        d_arr[bi, : len(s)] = s
        d_last[bi] = len(s) - 1
    d_out = e.model(mx.array(d_arr, dtype=mx.int32))
    d_lg_all = d_out.logits if hasattr(d_out, "logits") else d_out
    d_lg = d_lg_all[mx.arange(B_d, dtype=mx.int32), mx.array(d_last, dtype=mx.int32)][:, c_mx].astype(mx.float32)
    mx.eval(d_lg)
    donor_bias = np.mean(np.asarray(d_lg, dtype=np.float64), axis=0, keepdims=True)
    cal_logits = logits_nk.astype(np.float64) - donor_bias
    cal_m = compute_jev_metrics(cal_logits, gold_idx, choices)
    metrics["cal_accuracy"] = cal_m["accuracy"]
    metrics["cal_correct"] = cal_m["correct"]
    metrics["cal_macro_f1"] = cal_m["macro_f1"]
    metrics["cal_brier"] = cal_m["brier"]

    metrics["batch_total_ms"] = round(total_ms, 1)
    metrics["batch_ms_per_item"] = round(total_ms / len(items), 2)
    if single_ms:
        metrics["single_p50_ms"] = round(float(np.median(single_ms)), 2)
        metrics["single_mean_ms"] = round(float(np.mean(single_ms)), 2)

    predictions = []
    for i, it in enumerate(items):
        p_idx = int(np.argmax(probs[i]))
        predictions.append(
            dict(
                id=it["id"],
                raw=it["raw"],
                gold=it["gold"],
                pred=choices[p_idx],
                correct=(p_idx == gold_idx[i]),
                probs={c: round(float(probs[i, ci]), 4) for ci, c in enumerate(choices)},
            )
        )
    return dict(task=task, choices=choices, choice_token_ids=choice_ids, metrics=metrics, predictions=predictions)
