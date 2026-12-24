"""Batched MLX measurements with the intact Q4 teacher. No Python benchmark imports."""

from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from kant_pairs import KANT_AXES, build

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "kant_resident"
BATCH = 4
WIRED_BYTES = 15 * 1024**3
SITES = ("operation", "prompt")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def open_teacher():
    from qwen4_q4_engine import Qwen4Q4ResidentEngine
    import mlx.core as mx

    info = mx.device_info()
    if (
        WIRED_BYTES > info["max_recommended_working_set_size"]
        or WIRED_BYTES >= info["memory_size"]
    ):
        raise RuntimeError("Insufficient Metal residency budget for this checkpoint")
    mx.set_wired_limit(WIRED_BYTES)
    eng = Qwen4Q4ResidentEngine(ple_mode="ple_3gram")
    if (eng.R, eng.D) != (40, 2048) or eng.ple_3gram is None:
        raise RuntimeError("Wrong model or PLE unavailable")
    for label in ("Yes", "No"):
        if len(eng.tok.encode(label, add_special_tokens=False)) != 1:
            raise ValueError("Expected single-token answer")
    # Force lazy loads once, before inference. Keep references to all 40 expert banks.
    mx.eval(
        [layer.parameters() for layer in eng.layers],
        eng.embed.parameters(),
        eng.lm_head.parameters(),
        eng.ple_3gram.parameters(),
        eng.final_mixer.parameters(),
    )
    active = mx.get_active_memory()
    if active > WIRED_BYTES or active < 13 * 1024**3:
        raise RuntimeError(f"Unexpected model allocation: {active}")
    print(
        f"Resident model {active / 1024**3:.2f} GiB, wired limit {WIRED_BYTES / 1024**3:.0f} GiB, batch {BATCH}",
        flush=True,
    )
    return eng


def inputs(eng, pairs):
    rows = []
    for p in pairs:
        for body, text in zip((p.positive, p.negative), p.texts()):
            ids = eng.encode_prompt(text)
            prefix = eng.tok.encode(body, add_special_tokens=False)
            hits = [
                i + len(prefix) - 1
                for i in range(len(ids) - len(prefix) + 1)
                if ids[i : i + len(prefix)] == list(prefix)
            ]
            if len(hits) != 1:
                raise ValueError(f"Unaligned operation boundary {body!r}")
            rows.append((ids, hits[0]))
    return rows


def run_batches(eng, rows, *, capture=False, intervention=None, batch=BATCH):
    """Rows are pre-sorted so callback indices and left-padding match engine sorting."""
    import mlx.core as mx

    if batch > 8 or batch < 1:
        raise ValueError("Use a resident batch size of 1 to 8")
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    margins = np.empty(len(order), dtype=np.float32)
    states = np.empty((len(rows), 2, eng.R, eng.D), np.float32) if capture else None
    yes, no = [eng.token_id_for_word(x) for x in ("Yes", "No")]
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        seqs = [rows[i][0] for i in idx]
        width = len(seqs[-1])
        loc = mx.array([width - len(rows[i][0]) + rows[i][1] for i in idx])
        bi = mx.arange(len(idx))
        records = []

        def hook(layer, h, lo, hi):
            if (lo, hi) != (0, len(idx)):
                raise RuntimeError("Unexpected rebatching")
            if capture:
                sel = mx.stack([h[bi, loc], h[:, -1]], axis=1)
                rec = mx.mean(
                    sel.reshape(len(idx), 2, eng.HC, eng.D).astype(mx.float32), axis=2
                )
                mx.eval(rec)
                records.append(rec)
            if intervention is not None:
                return intervention(layer, h, bi, loc, idx)
            return h

        result = eng.forward_logits_batched(
            seqs, batch_size=batch, hook_after_layer=hook
        )
        logits = result["logits"]
        margins[idx] = logits[:, yes] - logits[:, no]
        if capture:
            states[idx] = np.array(mx.stack(records, axis=2))
    if not np.isfinite(margins).all() or (capture and not np.isfinite(states).all()):
        raise ArithmeticError("Non-finite teacher measurements")
    return margins, states


def identity(eng):
    from qwen4_q4_engine import KIT_DIR

    files = sorted(eng.model_dir.glob("*.safetensors")) + [
        eng.model_dir / "config.json",
        eng.model_dir / "manifest.json",
        KIT_DIR / "tokenizer" / "tiktoken.model",
        HERE / "qwen4_q4_engine.py",
        HERE / "kant_capture.py",
    ]
    return {p.name: digest(p) for p in files}


def capture_split(eng, root, split, attempt=0):
    pairs = build(split, attempt)
    rows = inputs(eng, pairs)
    meta = {
        "pairs": [asdict(p) for p in pairs],
        "sites": SITES,
        "ple_mode": eng.ple_mode,
        "axes": KANT_AXES,
        "ids_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
    }
    path = root / split
    path.mkdir(exist_ok=True)
    if (path / "inputs.json").exists():
        if json.loads((path / "inputs.json").read_text()) != json.loads(
            json.dumps(meta)
        ):
            raise RuntimeError("Refusing to reuse changed split")
    else:
        save_json(path / "inputs.json", meta)
    t0 = time.perf_counter()
    for j in range(0, len(rows), 64):
        dest = path / f"batch_{j:04}.npz"
        if dest.exists():
            continue
        margins, states = run_batches(eng, rows[j : j + 64], capture=True)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, margins=margins, states=states)
        tmp.replace(dest)
        print(
            split,
            j + len(margins),
            "/",
            len(rows),
            round(time.perf_counter() - t0, 1),
            "s",
            flush=True,
        )


def check_identity(eng):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "checkpoint.json"
    current = identity(eng)
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise RuntimeError("Checkpoint or capture source changed")
    else:
        save_json(path, current)


if __name__ == "__main__":
    teacher = open_teacher()
    check_identity(teacher)
    for split in ("train", "dev"):
        capture_split(teacher, OUT, split)
