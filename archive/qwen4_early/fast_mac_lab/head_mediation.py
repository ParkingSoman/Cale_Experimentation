"""Does a selected-head counterfactual transfer through its fitted direction?"""

from contextlib import contextmanager
import json
import numpy as np
from head_capture import ROOT
from head_probe import bank, regions, forward
from kant_capture import HERE, digest, open_teacher, check_identity, save_json, inputs
from kant_pairs import KANT_AXES, build
from qualify_kant import PILOT


@contextmanager
def partial_swap(eng, donors, gate, mask, axis, arm):
    import mlx.core as mx

    originals = []
    try:
        for idx, (block, attr, _) in enumerate(bank(eng)):
            project = getattr(block, attr)
            originals.append((block, attr, project))

            def patch(z, idx=idx, project=project):
                base = project(z)
                full = project(mx.where(gate & mask[idx], donors[idx], z))
                if arm == "full":
                    return full
                delta = full.astype(mx.float32) - base.astype(mx.float32)
                along = (delta @ axis[idx])[..., None] * axis[idx]
                if arm == "parallel":
                    return (base.astype(mx.float32) + along).astype(base.dtype)
                if arm == "perpendicular":
                    return (full.astype(mx.float32) - along).astype(base.dtype)
                raise ValueError(arm)

            setattr(block, attr, patch)
        yield
    finally:
        for block, attr, project in originals:
            setattr(block, attr, project)


def mediation(eng, ps, data):
    import mlx.core as mx

    arms = ("parallel", "perpendicular", "full")
    m = {k: [] for k in ["clean", *arms]}
    mask = mx.array(data["mask"])
    axis = mx.array(data["v"])
    for start in range(0, len(ps), 2):
        rows = inputs(eng, ps[start : start + 2])
        order = np.argsort([len(r[0]) for r in rows], kind="stable")
        partner = mx.array(np.argsort(order)[order ^ 1].astype(np.int32))
        gate = mx.array(regions(rows)["evidence"][order, ..., None])
        donors = {}

        def capture(idx, z, n):
            donors[idx] = z[partner]
            return z

        m["clean"].extend(forward(eng, rows, capture).tolist())
        for arm in arms:
            with partial_swap(eng, donors, gate, mask, axis, arm):
                m[arm].extend(forward(eng, rows).tolist())
        donors.clear()
    sign = np.array([p.polarity for p in ps])[:, None] * np.array([1, -1])
    stats = {}
    for arm in arms:
        shift = sign * (np.array(m["clean"]) - m[arm]).reshape(-1, 2)
        stats[arm] = dict(
            mean_shift=float(shift.mean()),
            pairs=int((shift > 0).all(1).sum()),
            prompts=int((shift > 0).sum()),
        )
    return dict(margins=m, stats=stats)


def main():
    eng = open_teacher()
    check_identity(eng)
    # Use identical scenarios across all concepts, with matching donor token counts.
    indices = list(PILOT[:4])
    devs = [[p for p in build("dev", 1) if p.axis == a] for a in KANT_AXES]
    for target in PILOT[4::2]:
        options = sorted(range(target % 4, 32, 4), key=lambda i: abs(target - i))
        for i in options:
            if i // 4 in {j // 4 for j in indices}:
                continue
            if all(
                len(plus[0]) == len(minus[0]) and plus[1] == minus[1]
                for ps in devs
                for j in [i, i + 1]
                for plus, minus in [inputs(eng, [ps[j]])]
            ):
                indices.extend([i, i + 1])
                break
    if len(indices) != 8:
        raise ValueError("No aligned scenarios")
    print("Aligned dev", indices, flush=True)
    root = ROOT / "aligned_mediation"
    root.mkdir(exist_ok=True)
    for axis in KANT_AXES:
        dev = [p for p in build("dev", 1) if p.axis == axis]
        src = ROOT / "sparse" / f"{axis}_word_4.npz"
        reference = json.loads(src.with_suffix(".groups.json").read_text())
        if reference["candidate"] != digest(src):
            raise ValueError("Direction changed")
        out = mediation(eng, [dev[i] for i in indices], dict(np.load(src)))
        for key, ref in [("clean", "clean"), ("full", "selected")]:
            np.testing.assert_array_equal(
                out["margins"][key][:8], reference["margins"][ref]
            )
        print(axis, out["stats"], flush=True)
        save_json(
            root / f"{axis}.json",
            dict(
                candidate=digest(src),
                source=digest(HERE / "head_mediation.py"),
                indices=indices,
                **out,
            ),
        )


if __name__ == "__main__":
    main()
