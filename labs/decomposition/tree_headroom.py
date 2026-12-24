"""Diagnostic firewall. This script only saves summary numbers, never maps or weights."""

import sys
from unittest.mock import patch
import numpy as np
import tree_metal as m
from tree_roots import OUT, worker, lazy, save, KEYS
from tree_run import steady, load
from tree_replay import messages
from tree_pilot import branches
from tree_lineage import ancestry, ROOT
from tree_math import spd, norm

TEXT = OUT / "diagnostic8192"


def half(root, i):
    assert root == TEXT and load(root / "complete.json")["diagnostic"]
    return {k: v[:4096] for k, v in branches(root, i).items()}


def measure(net, i, width):
    sw = net.layers[i].mlp.switch_mlp
    fields = [
        (mod, {k: getattr(mod, k) for k in ("weight", "scales", "biases", "bits")})
        for mod in [getattr(sw, k) for k in KEYS]
    ]

    def reset():
        for mod, f in fields:
            for k, v in f.items():
                setattr(mod, k, v)

    z = branches(TEXT, i)
    y = messages(sw, z)
    ref = np.sum(y[4096:] ** 2)
    basis = z["shared"]
    scale = norm(basis[:4096], 0)
    s = basis / scale
    gram = s[:4096].T @ s[:4096]
    results = []
    maps = None
    for source, method in (
        ("dictionary", "family"),
        ("dictionary", "delete"),
        ("text_fixed", "family"),
        ("text_fixed", "generic"),
        ("text_free", "family"),
        ("text_free", "delete"),
    ):
        reset()
        steady()
        dictionary = source == "dictionary"
        match = maps if source == "text_fixed" or method == "delete" else None
        with ancestry() if dictionary else patch.object(m, "branches", half):
            h = m.fold_layer(
                net,
                i,
                ROOT if dictionary else TEXT,
                width,
                method,
                reference=match,
                bits=4,
            )
        if match is not None:
            assert all(np.array_equal(v, w) for v, w in zip(h, match, strict=True))
        if method == "family" and source != "text_fixed":
            maps = h
        err = y - messages(sw, z)
        # The shared expert sees every route. Solve ONCE for the pooled missing
        # message after the sibling correction, on first-half language only.
        delta = spd(gram, s[:4096].T @ err[:4096])
        remain = err[4096:] - s[4096:] @ delta
        row = dict(
            layer=i,
            width=width,
            source=source,
            method=method,
            relative=float((err[4096:] ** 2).sum() / ref),
            shared_residual=float((remain**2).sum() / ref),
        )
        results.append(row)
        print("diagnostic", row, flush=True)
    reset()
    return results


if __name__ == "__main__":
    with worker():
        net, _ = lazy()
        results = []
        for layer in map(int, sys.argv[1:]):
            results += measure(net, layer, 384)
            save(OUT / "headroom.json", results)
