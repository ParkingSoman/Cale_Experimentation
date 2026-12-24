"""Apply the fixed training directions upstream of attention, isolating the QK and V paths."""

from contextlib import contextmanager
import json
import numpy as np
from head_capture import ROOT
from head_routing import channels
from head_probe import forward
from head_schedule import schedule_rows
from head_search import screen
from kant_capture import HERE, OUT, open_teacher, check_identity, digest, save_json
from kant_pairs import KANT_AXES, build


@contextmanager
def steer(eng, positions, data, strength, arm):
    import mlx.core as mx

    bi = mx.arange(len(positions))[:, None]
    j = mx.array(positions.astype(np.int32))
    ampl = mx.array(data["relative"] * strength * (-1 if arm.endswith("minus") else 1))
    name = (
        "shuffle"
        if arm.startswith("shuffle")
        else "random"
        if arm.startswith("random")
        else "v"
    )
    v = mx.array(data[name])
    originals = []
    seen = set()
    try:
        for idx, layer in enumerate(eng.layers):
            for block, attr, qk, val in channels(layer):
                choice = qk if data["path"].item() == "qk" else val
                if not np.any(choice):
                    continue
                select = mx.array(choice)
                project = getattr(block, attr)
                originals.append((block, attr, project))

                def patch(x, idx=idx, select=select, project=project):
                    seen.add(idx)
                    clean = project(x)
                    old = x[bi, j].astype(mx.float32)
                    norm = mx.sqrt((old * old).sum(-1, keepdims=True))
                    if arm in ("remove", "restore"):
                        along = (old @ v[idx])[..., None] * v[idx]
                        y = old - along
                        if arm == "restore":
                            y = y + along
                    else:
                        y = old + norm * ampl[idx, :, None] * v[idx]
                    # Only change the nominated projection. Recompute in the original
                    # batch shape so an exact round trip uses identical MLX kernels.
                    alt = mx.array(x)
                    alt[bi, j] = y.astype(x.dtype)
                    updated = project(alt)
                    clean[bi, j] = mx.where(select, updated[bi, j], clean[bi, j])
                    return clean

                setattr(block, attr, patch)
        yield
        if seen != set(range(40)):
            raise ValueError("Incomplete depth")
    finally:
        for block, attr, project in originals:
            setattr(block, attr, project)


def measure_inputs(
    eng, rows, positions, data, strength, arms=("plus", "minus"), labels=("Yes", "No")
):
    out = {a: [] for a in arms}
    for start in range(0, len(rows), 4):
        batch = rows[start : start + 4]
        sizes = np.array([len(r[0]) for r in batch])
        pos = (np.asarray(positions[start : start + 4]) + sizes.max() - sizes[:, None])[
            np.argsort(sizes, kind="stable")
        ]
        for arm in arms:
            if arm == "clean":
                m = forward(eng, batch, labels=labels)
            else:
                with steer(eng, pos, data, strength, arm):
                    m = forward(eng, batch, labels=labels)
            if not np.isfinite(m).all():
                raise ArithmeticError("Non-finite intervention")
            out[arm].extend(m.tolist())
    return out


def main():
    eng = open_teacher()
    check_identity(eng)
    root = ROOT / "input_paths"
    root.mkdir(exist_ok=True)
    cfg = dict(
        checkpoint=digest(OUT / "checkpoint.json"),
        sources={
            f: digest(HERE / f)
            for f in (
                "head_inputs.py",
                "head_search.py",
                "head_schedule.py",
                "head_routing.py",
            )
        },
    )
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("Changed input experiment")
    save_json(path, cfg)
    for axis in KANT_AXES[::-1]:
        src = ROOT / "scheduled" / f"{axis}_word_4.npz"
        data = dict(np.load(src))
        metrics = json.loads(src.with_suffix(".json").read_text())
        dev = [p for p in build("dev", 1) if p.axis == axis]
        rows, pos = schedule_rows(eng, dev)
        # Convert the training activation gap to a bounded fraction of the input norm.
        base = np.linalg.norm(data["center"], axis=-1, keepdims=True)
        data["relative"] = np.tanh(data["scale"] / base)
        for mode in ["value", "qk"] if axis == KANT_AXES[0] else ["qk", "value"]:
            data["path"] = np.array(mode)
            name = f"{axis}_{mode}"
            dest = root / f"{name}.npz"
            if not dest.exists():
                np.savez(dest, **data)
            for strength in [0.4, 1.0]:
                f = root / f"{name}_pilot_{strength}.json"
                if f.exists():
                    continue
                print(name, strength, flush=True)
                result = screen(
                    eng,
                    dev,
                    rows,
                    pos,
                    data,
                    strength,
                    metrics["auroc"],
                    measure_fn=measure_inputs,
                )
                save_json(
                    f,
                    dict(
                        candidate=digest(dest),
                        source=digest(src),
                        axis=axis,
                        site="schedule",
                        strength=strength,
                        auroc=metrics["auroc"],
                        **result,
                    ),
                )


if __name__ == "__main__":
    main()
