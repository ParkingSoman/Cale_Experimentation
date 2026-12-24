"""Small CPU and Metal checks with a slice of one NF4 bank. No generation."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import engine
from engine import Lane, Engine, mx
from steer import Pulse
from evaluate_basis import Patch


def smoke():
    mx.set_default_device(mx.cpu)
    z = mx.ones((1, 5, 4, 16), dtype=mx.bfloat16)
    v = mx.eye(16)[3]
    store = {}

    def pulse(mode):
        return Pulse(mode, [2, 1], v, 0.125, store)(2, z, None, True)

    pulse("clean")
    assert float(pulse("remove")[0, -1, 1, 3]) == 0
    assert mx.array_equal(pulse("restore"), z).item()
    assert float(pulse("plus")[0, -1, 1, 3]) == 1.5
    assert float(pulse("minus")[0, -1, 1, 3]) == 0.5
    for mode, inp in [
        ("source", z),
        ("donor", 2 * z),
        ("restore", z),
        ("interchange", z),
    ]:
        y = Patch(3, v[:, None], mode, store)(3, inp, None, True)
        if mode == "restore":
            assert mx.array_equal(y, z).item()
    assert float(y[0, -1, 2, 3]) == 2
    e = object.__new__(Engine)
    e.tokenizer = SimpleNamespace(stop_ids={2}, decode=lambda ids, **kw: str(ids))

    def run(lanes, first, *args):
        lanes[0].cache[0]["rec_state"] = mx.ones((2, 2))
        if not first:
            raise RuntimeError("yield")
        return mx.array([[0, 1, 0]])

    e.step = run
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "prefill.safetensors"
        lanes = [Lane([1] * 5), Lane([2] * 5)]
        for j, t in enumerate(lanes):
            t.trace = [
                {"ids": mx.array([j * 100 + i]), "residual": z[0, -1]} for i in range(7)
            ]
        engine.save_prefill(path, 7, [z, 2 * z], lanes)
        fresh = [Lane(t.ids) for t in lanes]
        at, hs = engine.restore_prefill(path, fresh)
        assert at == 7 and mx.array_equal(hs[1], 2 * z).item()
        assert fresh[1].trace[-1]["ids"].item() == 106
        p = Path(d) / "snapshot.safetensors"
        try:
            e.generate([Lane([1])], 4, restart=p)
        except RuntimeError as exc:
            assert str(exc) == "yield"
        assert p.exists()

        def finish(lanes, first, *args):
            assert not first and lanes[0].generated == [1]
            assert float(lanes[0].cache[0]["rec_state"].sum()) == 4
            return mx.array([[0, 1, 2]])

        e.step = finish
        result = e.generate([Lane([1])], 4, restart=p)
        assert result[0]["eos"] and result[0]["tokens"] == [1]
    # Compare precisely the same codebook, nibble order, group scale and expert rows
    # as the existing decoder. Restrict the reference tensors to avoid loading a bank.
    from mlx_qwen4_ops import dequantize_quarry_layer_mlx

    indices = np.array([3, 70])
    source = engine.nfbank(0)
    rows = {}
    for key, (data, kind) in source.items():
        a = mx.array(data[indices])
        rows[key] = a.view(engine.BF) if kind == "BF16" else a
    with tempfile.TemporaryDirectory() as td:
        file = Path(td) / "nf4.safetensors"
        mx.save_safetensors(str(file), rows)
        ref_nf = dequantize_quarry_layer_mlx(file)
        for part, expected in zip(("gate_up", "down"), ref_nf, strict=True):
            actual = engine.selected_nf(0, part, indices)
            assert mx.array_equal(actual, expected).item()
    print("Selected NF4 rows agree with the lab decoder")
    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(83)
    x = mx.array(rng.normal(size=(7, 16))).astype(mx.bfloat16)
    router = mx.array(rng.normal(size=(12, 16))).astype(mx.bfloat16)
    weights = {
        k: mx.array(rng.normal(size=s)).astype(mx.bfloat16)
        for k, s in [("gate_up", (12, 12, 16)), ("down", (12, 16, 6))]
    }
    with patch.object(
        engine.stream, "selected", lambda i, key, ids: weights[key][mx.array(ids)]
    ):
        y = engine.routed(0, x, router, "bf16")
        ref = engine.stream.eval_dense_moe_layer_mlx(x, router, *weights.values())
        assert mx.array_equal(y, ref).item()
    print(
        "Passed dispatch parity, steering, interchange, restoration and interrupted decode resume"
    )


if __name__ == "__main__":
    smoke()
