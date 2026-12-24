"""Exploratory 2D export from the two frozen attention-write candidates."""

import json
import time
from pathlib import Path

import numpy as np

from kant_capture import HERE, OUT, check_identity, digest, open_teacher, save_json
from export_kant import project, dual

ROOT = OUT / "plane_v1"
AXES = ("affirm_negate", "consistent_contradict")
SEED = 271828


def bases():
    source = OUT / "attention_1" / "validation_2"
    hashes, data = {}, []
    for axis in AXES:
        folder = source / axis
        frozen = json.loads((folder / "frozen.json").read_text())
        path = folder / "candidate.npz"
        hashes[axis] = digest(path)
        if hashes[axis] != frozen["candidate"] or frozen["checkpoint"] != digest(
            OUT / "checkpoint.json"
        ):
            raise ValueError(f"Unmatched candidate or checkpoint for {axis}")
        with np.load(path, allow_pickle=False) as f:
            data.append({k: f[k] for k in ("v", "random", "shuffle")})
    arms = {
        name: np.stack([d[k] for d in data], axis=-1).astype("f")
        for name, k in (
            ("plane", "v"),
            ("shuffle", "shuffle"),
            ("head_random", "random"),
        )
    }
    # Two isotropic controls with exactly the same per-layer Gram matrix.
    rng = np.random.default_rng(SEED)
    basis = arms["plane"].astype("d")
    chol = np.linalg.cholesky(basis.transpose(0, 2, 1) @ basis)
    for i in range(2):
        q, r = np.linalg.qr(rng.normal(size=basis.shape))
        q *= np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
        arms[f"random_{i}"] = (q @ chol.transpose(0, 2, 1)).astype("f")
    for v in arms.values():
        if v.shape != (40, 2048, 2):
            raise ValueError(v.shape)
        dual(v)
    return hashes, arms


def main():
    hashes, arms = bases()
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "export.json"
    config = dict(
        exploratory=True,
        axes=list(AXES),
        candidates=hashes,
        seed=SEED,
        checkpoint=digest(OUT / "checkpoint.json"),
        source={p.name: digest(p) for p in (Path(__file__), HERE / "export_kant.py")},
    )
    meta = (
        json.loads(manifest.read_text())
        if manifest.exists()
        else dict(config=config, arms={})
    )
    if meta["config"] != config:
        raise ValueError(
            "Export source or candidates changed. Use a new experiment directory."
        )
    eng = None
    for name, v in arms.items():
        path = ROOT / f"{name}.safetensors"
        if name in meta["arms"]:
            if digest(path) != meta["arms"][name]["sha256"]:
                raise ValueError(f"Changed export {name}")
            print("Reusing", name)
            continue
        import mlx.core as mx

        if eng is None:
            print("Loading resident checkpoint")
            eng = open_teacher()
            check_identity(eng)
            tokens = [
                list(eng.tok.encode(label, add_special_tokens=False))
                for label in ("True", "False")
            ]
            if len(set(t[0] for t in tokens)) != 2 or any(len(t) != 1 for t in tokens):
                raise ValueError(tokens)
            meta["answer_ids"] = [int(t[0]) for t in tokens]
        start = time.perf_counter()
        print("Projecting", name)
        weights = project(eng, v)
        mx.eval(weights)
        count = sum(w.size for w in weights.values())
        neurons = sum(
            weights[f"{i}.gate"].shape[0] + np.prod(weights[f"{i}.dn"].shape[::2])
            for i in range(40)
        )
        if neurons != 5263360 or weights["embedding"].shape != (248320, 2):
            raise ValueError("Unexpected model dimensions")
        tmp = path.with_suffix(".tmp.safetensors")
        mx.save_safetensors(str(tmp), weights)
        tmp.replace(path)
        del weights
        record = dict(
            sha256=digest(path),
            parameters=count,
            neurons=int(neurons),
            bytes=path.stat().st_size,
            condition_max=float(np.linalg.cond(v).max()),
            seconds=time.perf_counter() - start,
        )
        meta["arms"][name] = record
        save_json(manifest, meta)
        print(name, record)


if __name__ == "__main__":
    main()
