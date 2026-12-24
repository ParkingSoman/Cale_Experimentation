"""Only confirmed directions can enter the standalone phase. Export and inference use separate processes."""

import json
import sys
from pathlib import Path
import numpy as np
from judgment_capture import AXES, ROOT, lock, digest, teacher
from judgment_cases import build
from judgment_fit import accuracy
from kant_metrics import GATES, effect, SEED
from eval_kant import attention, neurons
from plane_runtime import tokenizer, encode

MODES = ("rms", "raw", "fixed")


def passed(axis):
    for split in ("dev", "test"):
        file = ROOT / axis / split / "causal/results.json"
        if not file.exists():
            return False
        metrics = json.loads(file.read_text())
        if metrics["failed"] or metrics["panel_only"] or not metrics["restored"]:
            return False
        if any(
            metrics[k] > v if k == "unrelated_loss" else metrics[k] < v
            for k, v in GATES.items()
        ):
            return False
    return True


def orthogonal(v):
    # A temporary column allows reuse of the frozen 2D exporter without changing its hash.
    # A skew rotation by 90 degrees within each coordinate pair is exactly orthogonal.
    p = v.reshape(40, 1024, 2)
    q = np.stack([-p[..., 1], p[..., 0]], -1).reshape(v.shape)
    return np.stack([v, q], axis=-1)


def strip(weights):
    sliced = {}
    for key, w in weights.items():
        name = key.split(".")[-1]
        if name in ("inv_freq", "qn", "kn", "norm", "conv", "dt", "decay"):
            sliced[key] = w
        elif name in ("dn", "down", "out"):
            sliced[key] = w[..., :1, :]
        elif w.shape[-1] == 2:
            sliced[key] = w[..., :1]
        else:
            raise ValueError(key)
    return sliced


def bases(axis):
    choice = json.loads((ROOT / "selection.json").read_text())[axis]
    f = ROOT / axis / "directions.npz"
    if digest(f) != choice["all_vectors"]:
        raise ValueError(axis)
    with np.load(f) as data:
        result = {k: data[k][choice["kind"], 0] for k in ("v", "random", "shuffle")}
    from export_plane import bases as old

    result["historical"] = old()[1]["plane"][:, :, AXES.index(axis)]
    return result


def export(eng, axis):
    import mlx.core as mx
    from export_kant import project

    folder = ROOT / axis / "line"
    folder.mkdir(exist_ok=True)
    record = {}
    for name, v in bases(axis).items():
        file = folder / (name + ".safetensors")
        if not file.exists():
            weights = strip(project(eng, orthogonal(v)))
            mx.eval(weights)
            tmp = file.with_suffix(".tmp.safetensors")
            mx.save_safetensors(str(tmp), weights)
            tmp.replace(file)
        record[name] = digest(file)
    lock(folder / "export.json", dict(source=digest(Path(__file__)), arms=record))


def line_forward(model, seq, mode, *, scales=None, dose=0.0):
    import mlx.core as mx

    width = max(len(r) for r, _ in seq)
    ids = np.zeros((len(seq), width), np.int32)
    valid = np.zeros_like(ids, dtype=bool)
    edit = np.zeros_like(ids, dtype="f")
    for i, (r, j) in enumerate(seq):
        ids[i, -len(r) :] = r
        valid[i, -len(r) :] = True
        edit[i, width - len(r) + j] = dose
    valid = mx.array(valid)
    mask = valid[..., None].astype(mx.float32)
    z = model["embedding"][mx.array(ids)] * mask
    fit = mode == "fixed" and scales is None
    factors = []

    def read(state):
        if mode == "rms":
            return mx.fast.rms_norm(state, None, 1e-6)
        if mode == "raw":
            return state
        if mode != "fixed":
            raise ValueError(mode)
        # A single gain per read, calibrated on deterministic random vocabulary IDs only.
        factor = (
            float(mx.rsqrt(mx.mean(state * state) + 1e-6).item())
            if fit
            else scales[len(factors)]
        )
        factors.append(factor)
        return state * factor

    for layer in range(40):
        p = {
            k.split(".", 1)[1]: w for k, w in model.items() if k.startswith(f"{layer}.")
        }
        z = (z + attention(read(z), p, valid, model["inv_freq"])) * mask
        z = (z + neurons(read(z), p)) * mask
        if dose:
            z = z + mx.array(edit)[..., None]
        mx.eval(z)
    scores = np.asarray(z[:, -1]).astype(float) @ np.asarray(model["answer"]).T
    if not np.isfinite(scores).all():
        raise ArithmeticError("Non-finite scores")
    return scores[:, 0] - scores[:, 1], factors


def evaluate(axis):
    import mlx.core as mx

    if "qwen4_q4_engine" in sys.modules:
        raise RuntimeError("Restart without teacher")
    from judgment_capture import endpos

    folder = ROOT / axis / "line"
    record = json.loads((folder / "export.json").read_text())
    if digest(Path(__file__)) != record["source"]:
        raise ValueError("Source changed")
    tok = tokenizer()
    report = {}
    for name, sha in record["arms"].items():
        path = folder / (name + ".safetensors")
        if digest(path) != sha:
            raise ValueError(name)
        model = mx.load(str(path))
        mx.eval(model)
        report[name] = {}
        for mode in MODES:
            try:
                factors = None
                if mode == "fixed":
                    rng = np.random.default_rng(SEED)
                    _, factors = line_forward(
                        model,
                        [(r, 0) for r in rng.integers(0, 240000, (8, 64)).tolist()],
                        mode,
                    )
                for split in ("dev", "test"):
                    ps = build(axis, split)
                    seq = []
                    for pair in ps:
                        for body, text in zip(
                            (pair.positive, pair.negative), pair.texts()
                        ):
                            ids = encode(tok, text)
                            seq.append((ids, endpos(tok, ids, body)))
                    raw = {}
                    for dose in (0.0, 0.01, -0.01, 0.03, -0.03):
                        raw[dose] = np.concatenate(
                            [
                                line_forward(
                                    model,
                                    seq[j : j + 8],
                                    mode,
                                    scales=factors,
                                    dose=dose,
                                )[0]
                                for j in range(0, len(seq), 8)
                            ]
                        )
                    result = accuracy(ps, raw[0.0])
                    rates = [effect(ps, raw[d], raw[-d])[0] for d in (0.01, 0.03)]
                    result.update(
                        directed=rates,
                        passed=result["accuracy"] >= 0.9
                        and result["pair_accuracy"] >= 0.8
                        and min(rates) >= 0.8,
                    )
                    report[name][mode + "_" + split] = result
                    lock(
                        folder / f"{name}_{mode}_{split}.json",
                        dict(
                            scales=factors,
                            margins={str(k): v.tolist() for k, v in raw.items()},
                        ),
                    )
            except ArithmeticError as exc:
                report[name][mode + "_failure"] = str(exc)
    lock(folder / "results.json", report)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("export", "evaluate"))
    stage = ap.parse_args().stage
    eligible = [axis for axis in AXES if passed(axis)]
    if not eligible:
        print("No eligible direction. No standalone run.")
        return
    if stage == "export":
        eng = teacher()
        for key in eligible:
            export(eng, key)
    else:
        for key in eligible:
            evaluate(key)


if __name__ == "__main__":
    main()
