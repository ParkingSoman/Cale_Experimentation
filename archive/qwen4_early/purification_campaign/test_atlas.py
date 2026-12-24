"""CPU integration tests using the lab engine with tiny native-shaped branches."""

from contextlib import nullcontext
import unittest
import torch
from torch import nn
import atlas
from bf16_fast_engine import Qwen4BF16Engine, ToyHCModel


class Routed(nn.Module):
    def forward(self, x, router, exact_m1=True):
        return x * (x @ router.T).sigmoid()


def miniature():
    engine = ToyHCModel()
    d, h = engine.D, engine.HC
    engine.moe_bf16 = nn.ModuleList()
    for i, layer in enumerate(engine.layers):
        engine.moe_bf16.append(Routed())
        mlp = layer.mlp = nn.Module()
        mlp.gate = nn.Linear(d, 1, bias=False)
        sh = mlp.shared_expert = nn.Module()
        sh.gate_proj = nn.Linear(d, d, bias=False)
        sh.up_proj = nn.Linear(d, d, bias=False)
        sh.down_proj = nn.Linear(d, d, bias=False)
        if i == 2:
            nn.init.zeros_(sh.down_proj.weight)
        engine.nl_blocks[i] = Qwen4BF16Engine._make_opaque_nl_block(engine, i)
        for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            hc.hc_norm = nn.LayerNorm(h * d)
            hc.hc_count = h
            hc.input_mix_weight_down = nn.Linear(h * d, d, bias=False)
            hc.input_mix_weight_up = nn.Linear(d, h * d, bias=False)
            hc.block_inject_weight = nn.Linear(h * d, h, bias=False)
    return engine.eval()


class TestAtlas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.engine = miniature()
        self.hidden = atlas._hidden(self.engine)

    def screen(self, hooks):
        last = atlas._hidden(self.engine, hooks)[0, -1]
        return {"reasoning": float(last[0]), "purity": float(last[1])}

    def test_full_scan(self):
        weights = [p.detach().clone() for p in self.engine.parameters()]
        rows = []

        def live(hooks, label):
            _, ids, meta, _, _ = self.engine.greedy_generate_batch(
                [[1, 2, 3]], [3], hooks=hooks, exact_m1=False
            )
            return {"generated": ids, "stop": meta["stop_reasons"]}

        atlas.run(self.engine, self.screen, rows.append, {"toy": nullcontext}, live)
        self.assertEqual(len(rows), len({r["label"] for r in rows}))
        self.assertEqual(sum(r.get("kind") == "live" for r in rows), 2)
        self.assertEqual(sum(r.get("kind") == "inactive" for r in rows), 2)
        self.assertEqual(sum(r.get("kind") == "single" for r in rows), 38)
        self.assertEqual(sum("interaction" in r for r in rows), 18)
        self.assertTrue(
            all(torch.equal(x, y) for x, y in zip(weights, self.engine.parameters()))
        )
        self.assertTrue(torch.equal(self.hidden, atlas._hidden(self.engine)))

    def test_failure_removes_hooks(self):
        with self.assertRaisesRegex(RuntimeError, "deliberate failure"):
            with atlas.Intervention(
                self.engine, [(1, "mlp_hc")], 0.5
            ).active() as hooks:
                self.assertFalse(
                    torch.equal(self.hidden, atlas._hidden(self.engine, hooks))
                )
                raise RuntimeError("deliberate failure")
        self.assertTrue(all(not m._forward_hooks for m in self.engine.modules()))
        self.assertTrue(torch.equal(self.hidden, atlas._hidden(self.engine)))

    def test_reject_no_op(self):
        for i, kind, message in [
            (2, "shared", "norm delta"),
            (2, "fullattn", "dispatch"),
        ]:
            with atlas.Intervention(self.engine, [(i, kind)], 1).active() as hooks:
                self.screen(hooks)
                with self.assertRaisesRegex(RuntimeError, message):
                    hooks.assert_verified()

    def test_pairing(self):
        rows = [
            dict(
                label="a",
                parent="stabilized",
                layers=[12],
                component="moe",
                kind="single",
                strength=0.5,
                delta={"reasoning": -0.4, "purity": 0.1},
            ),
            dict(
                label="b",
                parent="purified",
                layers=[12],
                component="moe",
                kind="single",
                strength=0.5,
                delta={"reasoning": -0.1, "purity": -0.3},
            ),
        ]
        self.assertEqual(atlas.paired_effects(rows[:1])[0]["status"], "unpaired")
        pair = atlas.paired_effects(rows)[0]
        self.assertAlmostEqual(pair["delta"]["reasoning"], 0.3)
        self.assertAlmostEqual(pair["delta"]["purity"], -0.4)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            atlas.paired_effects(rows + rows)

    def test_40_layer_schedule(self):
        layers = self.engine.layers
        for _ in range(9):
            layers.extend(layers[:4])
        schedule = list(atlas._design(self.engine))
        for i in range(40):
            singles = [
                (targets[0][1], s)
                for targets, s, k in schedule
                if k in ("single", "inactive") and targets[0][0] == i
            ]
            self.assertEqual(len(set(singles)), 10)
        controls = {
            k: len(t)
            for t, s, k in schedule
            if k in ("late", "random", "wrong_layer", "reversed")
        }
        self.assertEqual(list(controls.values()), [14] * 4)

    def test_padded_fast_batch(self):
        ids = torch.tensor([[1, 2, 3], [0, 1, 2]])
        mask = ids.ne(0).long()
        with atlas.Intervention(
            self.engine, [(0, "moe"), (1, "attn_hc"), (2, "deltanet")], 1
        ).active() as hooks:
            self.engine.forward_batch(ids, mask, hooks=hooks, exact_m1=False)
            self.assertEqual(len(hooks.assert_verified()), 4)


if __name__ == "__main__":
    unittest.main()
