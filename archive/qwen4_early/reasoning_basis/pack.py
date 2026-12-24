"""Physical BF16 output folding. Reuse unchanged tensors by immutable reference."""

from lab import OUT, BB, HERE, sha, save, load, digest
from geometry_lab import matrix
from pathlib import Path
import json
import math
import numpy as np

WIDTHS = (1984, 1920, 1792, 1536, 1024, 512)


def header(p):
    with p.open("rb") as f:
        return json.loads(f.read(int.from_bytes(f.read(8), "little")))


def count(width, layerwise=False, d=2048):
    if not 0 < width <= d:
        raise ValueError("width must fit the residual")
    tensors = header(BB)
    rows = sum(
        math.prod(v["shape"])
        for k, v in tensors.items()
        if k.endswith(
            (
                "embed_tokens.weight",
                "linear_attn.out_proj.weight",
                "self_attn.o_proj.weight",
                "shared_expert.down_proj.weight",
            )
        )
    )
    dense = sum(
        math.prod(v["shape"]) for k, v in tensors.items() if k != "__metadata__"
    )
    before = dense + 40 * 3 * 256 * 512 * d
    replaced = rows + 40 * 256 * 512 * d
    new = replaced * width // d
    axes = d * width * (40 if layerwise else 1)
    return dict(
        parent=before,
        width=width,
        params=before - replaced + new + axes,
        saved=replaced - new - axes,
        unchanged=before - replaced,
        folded=new,
        basis=axes,
        additional_bytes=new * 2 + axes * 4,
    )


def bases(root, method, width):
    import mlx.core as mx

    if method == "identity":
        if width != 2048:
            raise ValueError("identity requires 2048")
        return [mx.eye(2048)]
    keys = [f"layer-{i}" for i in range(40)] if method == "layer" else [method]
    if not 0 < width <= 2048:
        raise ValueError("invalid residual width")
    result = []
    for k in keys:
        mat = matrix(root, k)
        if width > mat.shape[1] or (k.endswith("_strict") and width != mat.shape[1]):
            raise ValueError("strict sufficiency uses the measured rank exactly")
        result.append(mx.array(mat[:, :width]))
    return result


def export(root, method, width):
    from engine import Engine, mx, guard, stream

    root = Path(root)
    parent = load(root / "report.json")
    plan = count(width, method == "layer")
    if plan["saved"] <= 0:
        raise ValueError("no size reduction")
    if parent["precision"] != "bf16" or parent.get("provisional"):
        raise ValueError("Physical BF16 export requires a BF16 discovery run")
    engine = Engine("bf16")
    if parent["identity"] != engine.identity:
        raise ValueError("weight mismatch")
    qs = bases(root, method, width)
    tag = digest([parent["key"], method, plan, sha(HERE / "pack.py")])[:16]
    dest = OUT / "models" / tag
    dest.mkdir(exist_ok=True, parents=True)
    files = {}

    def put(name, fn):
        path = dest / f"{name}.safetensors"
        receipt = path.with_suffix(".json")
        if not receipt.exists():
            tensors = fn()
            tmp = dest / f".{name}.tmp.safetensors"
            mx.save_safetensors(str(tmp), tensors)
            tmp.replace(path)
            save(receipt, dict(sha=sha(path), tag=tag))
        record = load(receipt)
        if record["tag"] != tag or sha(path) != record["sha"]:
            raise ValueError(f"corrupt {path}")
        files[path.name] = record["sha"]

    if not any(dest.glob("*.safetensors")):
        guard(plan["additional_bytes"], dest)
    put("axes", lambda: {str(i): q for i, q in enumerate(qs)})

    def embeddings():
        chunks = []
        for start in range(0, len(engine.model.embed), 4096):
            src = mx.array(engine.model.embed[start : start + 4096]).view(mx.bfloat16)
            chunks.append((src.astype(mx.float32) @ qs[0]).astype(mx.bfloat16))
            mx.eval(chunks[-1])
        return dict(embed=mx.concatenate(chunks))

    put("embed", embeddings)
    for i in range(40):
        guard()

        def layer():
            block = engine.model[i]
            q = qs[i if len(qs) > 1 else 0]

            def fold(w):
                return (q.T @ w.astype(mx.float32)).astype(mx.bfloat16)

            w = (
                block.linear_attn.out_proj
                if block.linear_attn is not None
                else block.self_attn.o_proj
            )
            return dict(
                shared=fold(block.shared_expert.down_proj.weight),
                attention=fold(w.weight),
            )

        put(f"layer{i}", layer)
        # Write in chunks so the original and folded banks never have to coexist in RAM.
        for k in range(0, 256, 32):
            guard(160 << 20, dest)

            def chunk():
                w = stream.selected(i, "down", np.arange(k, k + 32))
                q = qs[i if len(qs) > 1 else 0]
                return dict(down=(q.T @ w.astype(mx.float32)).astype(mx.bfloat16))

            put(f"down{i}-{k}", chunk)
        print("folded", i, flush=True)
    actual = sum(
        math.prod(v["shape"])
        for name in files
        for k, v in header(dest / name).items()
        if k != "__metadata__"
    )
    if actual != plan["folded"] + plan["basis"]:
        raise ValueError("tensor ledger mismatch")
    save(
        dest / "manifest.json",
        dict(
            identity=engine.identity,
            parent=parent["parent"],
            method=method,
            basis_key=parent["key"],
            tag=tag,
            plan=plan,
            standalone=False,
            files=files,
            bytes=sum((dest / name).stat().st_size for name in files),
            precision="BF16 outputs, FP32 axes",
            ple=False,
        ),
    )
    return dest


def mapped(path, key):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        v = json.loads(f.read(n))[key]
    if v["dtype"] != "BF16":
        raise ValueError("unexpected storage dtype")
    return np.memmap(
        path,
        mode="r",
        offset=8 + n + v["data_offsets"][0],
        dtype="u2",
        shape=tuple(v["shape"]),
    )


class Packed:
    def __init__(self, path, identity):
        import mlx.core as mx

        self.path = Path(path)
        self.meta = load(self.path / "manifest.json")
        if identity != self.meta["identity"]:
            raise ValueError("different parent")
        for name, h in self.meta["files"].items():
            # Never share a checksum receipt across export directories.
            if sha(self.path / name) != h:
                raise ValueError("changed " + name)
        axes = mx.load(str(self.path / "axes.safetensors"))
        self.q = [axes[str(i)] for i in range(len(axes))]
        self.table = mapped(self.path / "embed.safetensors", "embed")

    def embed(self, ids):
        import mlx.core as mx

        return mx.array(self.table[np.asarray(ids)]).view(mx.bfloat16)

    def layer(self, block, i):
        import mlx.core as mx

        vals = mx.load(str(self.path / f"layer{i}.safetensors"))
        attn = (
            block.linear_attn.out_proj
            if block.linear_attn is not None
            else block.self_attn.o_proj
        )
        attn.weight = vals["attention"]
        block.shared_expert.down_proj.weight = vals["shared"]
        return block

    def down(self, i, ids):
        import mlx.core as mx

        pieces = []
        for start in np.unique(ids // 32) * 32:
            a = mapped(self.path / f"down{i}-{start}.safetensors", "down")
            pieces.append(a[ids[ids // 32 == start // 32] - start])
        return mx.array(np.concatenate(pieces)).view(mx.bfloat16)
