"""Compare the exported full-router arm byte-for-byte with the local raw backbone."""

from contextlib import contextmanager
import json
import base64
import mmap
import numpy as np
from common import OUT, KIT, checkpoint, load, save, sha, ROOT

BACKBONE = KIT.parent / "qwen4_backbone_1.81B_bf16.safetensors"
MODEL = OUT / "weights/aimer_256x16.safetensors"


@contextmanager
def mapped(path):
    with (
        path.open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        size = int.from_bytes(data[:8], "little")
        header = json.loads(data[8 : 8 + size])
        header.pop("__metadata__", None)

        def read(key):
            start, stop = header[key]["data_offsets"]
            return data[8 + size + start : 8 + size + stop]

        yield header, read


def audit():
    ident = checkpoint(MODEL)
    receipt = load(OUT / "attested/aimer_256x16.receipt.json")
    if not all(receipt.get(k) == v for k, v in ident.items()):
        raise ValueError("export identity changed")
    with mapped(MODEL) as (a, get), mapped(BACKBONE) as (b, original):
        common = set(a) & set(b)
        mismatch = []
        for name in sorted(common):
            if any(a[name][k] != b[name][k] for k in ("shape", "dtype")) or get(
                name
            ) != original(name):
                mismatch.append(name)
        vocab = {
            "embed_corebpe_raw": "model.language_model.embed_tokens.weight",
            "lm_head_corebpe_raw": "lm_head.weight",
        }
        if set(b) - common != set(vocab.values()):
            raise ValueError("missing backbone")

        def ids(key):
            return np.frombuffer(
                get(key), dtype={"I64": "<i8", "I32": "<i4"}[a[key]["dtype"]]
            )

        kept = ids("embed_corebpe_raw.sub_to_orig")
        if (
            len(kept) != 32768
            or not np.all(np.diff(kept) > 0)
            or not np.array_equal(kept, ids("lm_head_corebpe_raw.sub_to_orig"))
        ):
            raise ValueError("inconsistent vocabulary")
        tokenizer = KIT / "tokenizer-compat/tokenizer.json"
        if (
            sha(tokenizer)
            != load(OUT / "attested/source.json")["tokenizer-compat/tokenizer.json"]
        ):
            raise ValueError("tokenizer drift")
        controls = {int(t["id"]) for t in load(tokenizer)["added_tokens"]}
        alphabet = {
            int(i)
            for line in (KIT / "tiktoken.model").read_bytes().splitlines()
            if line.strip()
            for raw, i in [line.split()]
            if len(base64.b64decode(raw)) == 1
        }
        if len(alphabet) != 256 or (controls | alphabet) - set(kept):
            raise ValueError("missing control or fallback")
        # Compare in bounded chunks using file offsets, without loading the complete vocabulary.
        with BACKBONE.open("rb") as f:
            base = 8 + int.from_bytes(f.read(8), "little")
            for key, name in vocab.items():
                matrix = np.memmap(
                    f,
                    mode="r",
                    dtype="<u2",
                    offset=base + b[name]["data_offsets"][0],
                    shape=tuple(b[name]["shape"]),
                )
                selected = np.frombuffer(get(key + ".weight"), dtype="<u2").reshape(
                    len(kept), -1
                )
                for start in range(0, len(kept), 512):
                    part = slice(start, start + 512)
                    if not np.array_equal(matrix[kept[part]], selected[part]):
                        mismatch.append(name)
                        break
                del matrix, selected
        for i in range(40):
            prefix = f"core_ops.L{i:02d}."
            for name, shape in (
                ("gate_up", [256, 32, 2048]),
                ("down", [256, 2048, 16]),
            ):
                t = a[prefix + name]
                if t["dtype"] != "BF16" or t["shape"] != shape:
                    raise ValueError("unexpected routed shape")
            if any(any(get(prefix + "sh_" + k)) for k in ("down", "gate", "up")):
                raise ValueError("nonzero legacy term")
    result = dict(
        **ident,
        backbone=sha(BACKBONE),
        audit=sha(ROOT / "audit_weights.py"),
        compared=len(common),
        mismatch=mismatch,
        bytes_covered=len(alphabet),
        added_tokens=len(controls),
        vocab_rows_each=len(kept),
    )
    save(OUT / "weights_audit.json", result)
    print(result)
    if mismatch:
        raise ValueError("backbone mismatch")


if __name__ == "__main__":
    audit()
