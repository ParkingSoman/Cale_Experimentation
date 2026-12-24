"""Small MLX checks for exact packed and unmodified bank addressing."""

from types import SimpleNamespace as Obj
import tempfile
from pathlib import Path
import unittest
import numpy as np


class Replacement(unittest.TestCase):
    def test_missing(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX required")
        from replacement import trial, restore_router
        from surgery import survivors

        mx.set_default_device(mx.cpu)
        rng = np.random.default_rng(45)
        gate = mx.array(rng.standard_normal((256, 12)).astype("f"))
        table = mx.array(rng.standard_normal((256, 12)).astype("f"))
        cut = [[17, 21, 180]] + [[] for _ in range(39)]
        keep = survivors(cut)[0]

        def bank(rows):
            return lambda x, idx: rows[idx]

        def fake(w, b):
            return Obj(
                model=Obj(layers=[Obj(mlp=Obj(gate=Obj(weight=w), switch_mlp=bank(b)))])
            )

        e = fake(gate, table)
        indices = mx.arange(256)
        for mode in ("zero", "neighbor"):
            with trial(e, cut, mode):
                v = e.model.layers[0].mlp.switch_mlp(None, indices)
                assert mx.array_equal(v[mx.array(keep)], table[mx.array(keep)]).item()
                assert mx.all(v[mx.array(cut[0])] == 0).item() == (mode == "zero")
            assert mx.array_equal(
                table, e.model.layers[0].mlp.switch_mlp(None, indices)
            ).item()
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                compact = fake(gate[mx.array(keep)], table[mx.array(keep)])
                mx.save_safetensors(
                    str(root / "retained-routers.safetensors"),
                    {"language_model.retained.0.weight": gate[mx.array(cut[0])]},
                )
                restore_router(compact, root, dict(mode=mode, cut=cut))
                layer = compact.model.layers[0].mlp
                assert mx.array_equal(layer.gate.weight, gate).item()
                assert mx.array_equal(layer.switch_mlp(None, indices), v).item()


if __name__ == "__main__":
    unittest.main()
