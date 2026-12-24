"""Rank original expert IDs and inspect the shared quantized tensor headers."""

import json
import struct
import math
import numpy as np
from runtime import MODEL, load

STAGES = ["prompt", "think", "selection", "arguments", "result", "reply"]
N = 256
DEPTH = 40
EMPTY = [[] for _ in range(DEPTH)]


def survivors(cut):
    if len(cut) != DEPTH:
        raise ValueError("missing layers")
    for row in cut:
        if len(set(row)) != len(row) or len(row) > 248 or not set(row) <= set(range(N)):
            raise ValueError("bad expert ids")

    return [sorted(set(range(N)) - set(row)) for row in cut]


def trajectory(tok, s, follow):
    p = s["prompt_ids"]
    g = s["gen_ids"]
    begin = tok.control_id("<think>")
    end = tok.control_id("</think>")
    tc = tok.control_id("<tool_call>")
    stages = [4 if follow else 0] * len(p)
    think = p[-1] == begin
    call = False
    for i, t in enumerate(g):
        if t == tc:
            stages[-1] = 2
            call = True
        stages.append(3 if call else 1 if think else 5)
        if t == end:
            think = False
    return p + g, np.asarray(stages)


def ranks(data, method):
    def normalized(a):
        return a / np.maximum(a.mean(-1, keepdims=True), 1e-12)

    risk = normalized(data["damage"])
    protected = risk[[2, 3, 4, 5]].max(0)
    return {
        "frequency": data["counts"].sum(0),
        "magnitude": data["mag"].sum(0),
        "replacement": data["damage"].sum(0),
        "random": np.random.default_rng(411).random((DEPTH, N)),
        "interaction": normalized(data["mag"].sum(0))
        + normalized(data["interaction"].sum(-1)),
        "delegate": protected + 0.25 * risk[0] - 0.25 * risk[1],
        "balanced": risk.mean(0) + protected + normalized(data["mag"].sum(0)),
    }[method]


def select(data, method, n, base=EMPTY, uneven=False):
    risk = ranks(data, method).copy()
    for layer, removed in enumerate(base):
        risk[layer, removed] = np.inf
    cut = [list(x) for x in base]
    if uneven:
        for pos in np.argsort(risk.ravel(), kind="stable"):
            i, j = divmod(int(pos), N)
            if len(cut[i]) < 192 and np.isfinite(risk[i, j]):
                cut[i].append(j)
            if sum(map(len, cut)) >= n * DEPTH + sum(map(len, base)):
                break
    else:
        for i in range(DEPTH):
            cut[i] += np.argsort(risk[i], kind="stable")[
                : min(n, 248 - len(cut[i]))
            ].tolist()
    return [sorted(row) for row in cut]


def header(path):
    with path.open("rb") as h:
        size = struct.unpack("<Q", h.read(8))[0]
        if size > min(100_000_000, path.stat().st_size - 8):
            raise ValueError("invalid safetensors header")
        return json.loads(h.read(size))


def footprint(root=MODEL):
    manifest = load(root / "manifest.json")
    files = [root / manifest["backbone"]["file"]] + [
        root / c["file"] for c in manifest["moe"]["chunks"]
    ]
    total = active = 0
    for file in files:
        for k, v in header(file).items():
            if k == "__metadata__" or k.endswith(
                (".q_scales", ".q_biases", ".s", ".b")
            ):
                continue
            shape = v["shape"]
            n = math.prod(shape)
            if k.endswith(".w"):
                n = n * 32 // 3
                active += n * 8 // shape[0]
            else:
                if k.endswith(".q_weight"):
                    n *= 8
                if not k.startswith(("structural_023", "ple_023")):
                    active += n // shape[0] if "embed_tokens." in k else n
            total += n
    return dict(
        weights=total,
        active_estimate=active,
        tensor_bytes=sum(f.stat().st_size for f in files),
    )
