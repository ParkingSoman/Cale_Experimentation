"""Development diagnostics only. Keep the frozen baseline and exports untouched."""

import json
import numpy as np

from eval_kant import attention, forward
from kant_capture import save_json
from plane_runtime import ROOT, load, encode, tokenizer
from plane_tasks import suite


def main():
    import mlx.core as mx

    model, tok = load(), tokenizer()
    # The generator interleaves primitive questions. Replay the same grouped
    # ordering and padding as eval_plane before comparing per-example scores.
    groups = ("pilot", "negation", "contradiction")
    rows = [it for group in groups for it in suite() if it.group == group]
    ids = [encode(tok, it.text) for it in rows]
    base = ROOT / "direct"
    outputs = {}
    for group in groups:
        with np.load(base / f"{group}.npz") as f:
            outputs[group] = f["plane_scores"]
    saved = np.concatenate(list(outputs.values()))

    def predictions(logits):
        return logits[:, 0] > logits[:, 1]

    def evaluate(weights):
        scores, paths = (
            np.concatenate(p)
            for p in zip(
                *(forward(weights, ids[i : i + 4]) for i in range(0, len(ids), 4))
            )
        )
        result = {}
        for group in outputs:
            at = np.array([it.group == group for it in rows])
            gold = np.array([it.gold for it in rows])[at]
            pred = predictions(scores)[at]
            result[group] = dict(
                n=int(at.sum()),
                correct=int((pred == gold).sum()),
                positive=int(pred.sum()),
            )
        result["median_norm"] = np.median(
            np.linalg.norm(paths, axis=2), axis=0
        ).tolist()
        return result, scores

    original, replay = evaluate(model)
    single = np.concatenate([forward(model, [row])[0] for row in ids[:16]])
    a, b = forward(model, ids[:4], trace_tokens=True)
    # Check the context tokens, padding, and reads, independently of task success.
    emb = np.array(model["embedding"])
    norms = np.linalg.norm(emb, axis=-1)
    first = np.array(ids[0])
    np.testing.assert_allclose(b[0, 0, -len(first) :], emb[first], atol=1e-6)
    exact = b[:, -1, -1].astype(float) @ np.array(model["answer"]).T
    readout_error = float(np.max(np.abs(a - exact)))
    p = {k[2:]: v for k, v in model.items() if k.startswith("0.")}
    valid = mx.array([[False, True, True, True], [True] * 4])
    x = (
        mx.fast.rms_norm(
            model["embedding"][mx.array([s[-4:] for s in ids[:2]])], None, 1e-6
        )
        * valid[..., None]
    )
    y, y_ref = (
        np.array(attention(x, p, valid, model["inv_freq"], use_kernel=kernel))
        for kernel in (True, False)
    )
    kernel_error = float(np.max(np.abs(y - y_ref)[np.asarray(valid)]))
    # Match the original RMS-normalized vector length sqrt(2048) instead of sqrt(2).
    # Scaling just the read matrices is equivalent to scaling both normalized inputs.
    reads = {
        "qg",
        "k",
        "val",
        "qk",
        "a",
        "b",
        "z",
        "gate",
        "up",
        "shared",
        "route",
        "gu",
    }
    alt = {k: (v * 32 if k.split(".")[-1] in reads else v) for k, v in model.items()}
    rescaled, _ = evaluate(alt)
    result = dict(
        original=original,
        norm_matched=rescaled,
        kernel_abs_error=kernel_error,
        readout_error=readout_error,
        embedding_median_norm=float(np.median(norms)),
        embedding_zero_rows=int((norms == 0).sum()),
        repeated_max_logit_change=float(np.abs(saved - replay).max()),
        single_max_logit_change=float(np.abs(single - saved[:16]).max()),
        single_predictions_changed=int(
            (predictions(single) != predictions(saved[:16])).sum()
        ),
    )
    save_json(base / "diagnostics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
