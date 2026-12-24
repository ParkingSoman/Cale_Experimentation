"""Compact only this run's scratch files after audit and ranking. No input deletion."""

import hashlib, json
import numpy as np
from rung_math import HOME

ROOT = HOME / "trace_batch"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compact(i):
    src = ROOT / f"L{i}.npz"
    if not src.exists():
        return
    uid = json.loads(src.with_suffix(".json").read_text())["hash"]
    assert sha(src) == uid
    dest = ROOT / f"fit{i}.npz"
    with np.load(src) as z:
        np.savez(dest, **{k: z[k] for k in ("x", "scale", "ix", "w")})
        with np.load(dest) as saved:
            assert all(np.array_equal(z[k], saved[k]) for k in saved.files)
    dest.with_suffix(".json").write_text(json.dumps(dict(source=uid, hash=sha(dest))))
    src.unlink()


if __name__ == "__main__":
    import sys

    assert (HOME / "comparison.json").exists()
    for i in range(3, int(sys.argv[1])):
        compact(i)


def cache_path(i):
    src = ROOT / f"L{i}.npz"
    if src.is_file():
        return src
    path = ROOT / f"fit{i}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    if not path.exists():
        path = ROOT / f"route{i}.npz"
        small = json.loads(path.with_suffix(".json").read_text())
        if small["source"] != meta["hash"] or small["hash"] != sha(path):
            raise ValueError(path)
        return path
    if meta["source"] != json.loads(src.with_suffix(".json").read_text())[
        "hash"
    ] or meta["hash"] != sha(path):
        raise ValueError("Stale fit cache")
    return path


def fitdata(i):
    path = cache_path(i)
    if path.stem.startswith("L"):
        from rung_capture import data

        return data(i)
    with np.load(path) as f:
        z = dict(f)
    z["x"] = (z["x"].reshape(-1, 64) * z.pop("scale").reshape(-1, 1)).reshape(-1, 2048)
    return z


def retire(end):
    """Keep the small native route histories. Full inputs are reproducible from IDs."""
    assert 3 <= end <= 40 and (HOME / "comparison.json").exists()
    for i in range(end):
        compact(i)
        src = ROOT / f"fit{i}.npz"
        if not src.exists():
            continue
        assert src == cache_path(i)
        dest = ROOT / f"route{i}.npz"
        with np.load(src) as z:
            np.savez(dest, ix=z["ix"], w=z["w"])
            with np.load(dest) as t:
                assert all(np.array_equal(z[k], t[k]) for k in t.files)
        dest.with_suffix(".json").write_text(
            json.dumps(dict(source=sha(src), hash=sha(dest)))
        )
        src.unlink()
