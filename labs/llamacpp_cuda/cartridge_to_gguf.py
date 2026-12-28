#!/usr/bin/env python3
"""Convert a published 6B cartridge (MLX, 4-bit affine) to a GGUF with grouped expert widths.

usage: cartridge_to_gguf.py CARTRIDGE_DIR PARENT-00001-of-00002.gguf OUT-00001-of-00002.gguf [--widths 32,96,192,320,512]

Needs llama.cpp with the patch in patches/. The non-expert tensors come from the parent GGUF, without its MTP layer.
MLX stores w = scale*q + bias with 4-bit q, and so does Q4_1, so the experts are not re-quantized: only the
scales and biases are rounded from BF16 to FP16 (error below 1e-7).
The PLE table is the parent's second split, linked next to the output.
"""
import argparse, json, os, struct
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q, GGUFReader, GGUFValueType as V, GGUFWriter

N_LAYER, N_EXPERT, D = 40, 256, 2048


class Cartridge:
    def __init__(self, path):
        self.t = {}
        for shard in json.loads((path / "cartridge_meta.json").read_text())["moe_shards"]:
            with open(path / shard, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                head = json.loads(f.read(n))
            m = np.memmap(path / shard, np.uint8, "r")
            for k, v in head.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.t[k] = (m[8 + n + a:8 + n + b], v["dtype"], v["shape"])

    def __getitem__(self, k):
        raw, dt, shape = self.t[k]
        if dt == "BF16":
            return (np.frombuffer(raw.tobytes(), np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        return np.frombuffer(raw.tobytes(), {"U32": np.uint32, "BOOL": np.uint8}[dt]).reshape(shape)


def q4_1(weight, scales, biases, n):
    """[.., rows, n/8] packed MLX nibbles -> [.., rows, n/32*20] Q4_1 bytes, first n columns (a multiple of 32)."""
    b = weight.view(np.uint8).reshape(*weight.shape[:-1], -1)[..., :n // 2]
    lo, hi = b & 15, b >> 4
    q = np.stack([lo, hi], -1).reshape(*b.shape[:-1], n // 32, 32)
    packed = q[..., :16] | (q[..., 16:] << 4)
    grp = np.arange(n // 32) // 2  # MLX groups are 64 wide, Q4_1 blocks are 32
    hdr = np.stack([scales[..., grp], biases[..., grp]], -1).astype(np.float16)
    return np.concatenate([hdr.view(np.uint8).reshape(*packed.shape[:-1], 4), packed], -1).reshape(*b.shape[:-1], -1)


def layer_groups(c, il, widths):
    """yields (width, experts, gate, up, down): Q4_1 bytes of the experts whose kept channels fit the width."""
    out = {w: [] for w in widths}
    for b in range(3):
        p = f"L{il:02d}.b{b}."
        if p + "active" not in c.t:
            continue
        active, remap = c[p + "active"], c[p + "remap"]
        kept = active.sum(1).astype(int)
        assert (active == (np.arange(active.shape[1]) < kept[:, None])).all(), "kept channels must come first"
        T = {k: c[p + k] for k in ("gu.weight", "gu.scales", "gu.biases", "dn.weight", "dn.scales", "dn.biases")}
        pad = active.shape[1]
        for w in widths:
            ex = [e for e in range(N_EXPERT) if remap[e] < len(kept) and 0 < kept[remap[e]] <= w
                  and not any(kept[remap[e]] <= x for x in widths if x < w)]
            if not ex:
                continue
            r = remap[ex].astype(int)
            n = min(w, pad)  # the source group can be narrower than ours: fill up with zeros
            half = lambda o: q4_1(T["gu.weight"][r, o:o + n], T["gu.scales"][r, o:o + n], T["gu.biases"][r, o:o + n], D)
            gate, up = [np.pad(half(o), ((0, 0), (0, w - n), (0, 0))) for o in (0, pad)]
            down = np.pad(q4_1(T["dn.weight"][r], T["dn.scales"][r], T["dn.biases"][r], n), ((0, 0), (0, 0), (0, (w - n) // 32 * 20)))
            # channels beyond the kept ones are masked off in MLX: zero gate and up gives the same
            off = np.arange(w)[None] >= kept[r][:, None]
            gate[off], up[off] = 0, 0
            out[w].append((ex, gate, up, down))
    for w, parts in out.items():
        if parts:
            yield (w, [e for p in parts for e in p[0]], *[np.concatenate([p[i] for p in parts]) for i in (1, 2, 3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cartridge", type=Path)
    ap.add_argument("parent", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--widths", default="32,96,192,320,512")
    a = ap.parse_args()
    widths = [int(x) for x in a.widths.split(",")]
    assert widths == sorted(widths) and widths[-1] == 512 and all(w % 32 == 0 for w in widths) and len(widths) <= 8

    c, r = Cartridge(a.cartridge), GGUFReader(a.parent)
    w = GGUFWriter(a.out, "qwen4exp")
    keep = [t for t in r.tensors if "_exps." not in t.name and not t.name.startswith(f"blk.{N_LAYER}.")]
    change = {"qwen4exp.block_count": N_LAYER, "qwen4exp.nextn_predict_layers": 0, "general.name": f"Qwen4-6B-{a.cartridge.name}"}

    experts, total = [], 0
    for il in range(N_LAYER):
        seen = np.zeros(N_EXPERT, int)
        for i, (width, ex, gate, up, down) in enumerate(layer_groups(c, il, widths)):
            m = np.full((N_EXPERT, 1), -1, np.int32)
            m[ex, 0] = np.arange(len(ex))
            seen[ex] += 1
            for kind, d in (("gate", gate), ("up", up), ("down", down)):
                experts.append((f"blk.{il}.ffn_{kind}_exps.g{i}", d, Q.Q4_1))
                total += d.nbytes
            experts.append((f"blk.{il}.ffn_exps_map.g{i}", m, None))
        assert (seen == 1).all(), f"layer {il}: an expert is missing or duplicated"
    change["split.tensors.count"] = len(keep) + len(experts) + 1

    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture" or k.startswith("quantize."):
            continue
        t = f.types[0]
        v = change.get(k, f.contents())
        if k.startswith("qwen4exp.") and isinstance(v, list) and len(v) == N_LAYER + 1:
            v = v[:N_LAYER]  # per-layer list: drop the MTP layer
        w.add_key_value(k, v, t, sub_type=f.types[-1] if t == V.ARRAY else None)
    for t in keep:
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    for name, d, ty in experts:
        w.add_tensor(name, np.ascontiguousarray(d), raw_dtype=ty)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    ple = Path(str(a.out).replace("-00001-of-", "-00002-of-"))
    if not ple.exists():
        os.symlink(str(a.parent.resolve()).replace("-00001-of-", "-00002-of-"), ple)
    print(f"{a.out}: experts {total / 1e9:.2f} GB, file {a.out.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
