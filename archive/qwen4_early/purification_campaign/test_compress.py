"""Local CPU checks for the reversible compression sweep."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch.nn import functional as F
import compress as c


class Compression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(12)

    def test_smoke(self):
        c.smoke()

    def test_analytic_moment(self):
        # Compare quadrature with samples drawn independently of any corpus.
        d = 4
        bank = SimpleNamespace(
            gate_up_proj=torch.randn(2, 8, d) * 0.3, down_proj=torch.randn(2, d, 4)
        )
        w = c.normal_linear(bank)
        x = torch.randn(100000, d)
        g, u = (x @ bank.gate_up_proj.mT).chunk(2, dim=-1)
        y = ((F.silu(g) * u) @ bank.down_proj.mT).mean(0)
        self.assertLess(float((w - y.T @ x / len(x)).norm() / w.norm()), 0.05)

    def test_fixed_budget(self):
        self.assertEqual(c.MATCHED_PARAMS, 256 * 32 * 3 * 2048)
        self.assertEqual(
            c.MATCHED_PARAMS, 256 * (24 * (1024 + 2048) + 48 * (512 + 2048))
        )
        self.assertEqual(
            c.MATCHED_PARAMS, 256 * 32 * (1024 + 256 + 512 + 256) + 32 * 2 * 256 * 2048
        )

    def test_no_hidden_weight_change(self):
        def linear():
            return torch.nn.Linear(8, 8, bias=False)

        x = torch.randn(3, 8)
        sh = SimpleNamespace(gate_proj=linear(), up_proj=linear(), down_proj=linear())
        mlp = SimpleNamespace(
            shared_expert=sh, gate=linear(), shared_expert_gate=linear()
        )
        model = SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)])
        ctx = SimpleNamespace(m_full=x, exact_m1=False, L=0)
        w = sh.down_proj.weight.clone()
        op = c.Linear(torch.eye(8))
        y, _ = c.Replace(model, {0: op}).edit_nl(ctx)
        z, _ = c.Replace(model, {0: op}, {0: torch.zeros_like(w)}).edit_nl(ctx)
        torch.testing.assert_close(z, x)
        torch.testing.assert_close(y, x + c.shared_expert_exact(mlp, x, exact_m1=False))
        self.assertTrue(torch.equal(sh.down_proj.weight, w))

    def test_interaction_and_repair(self):
        bank = SimpleNamespace(
            gate_up_proj=torch.randn(4, 96, 8), down_proj=torch.randn(4, 8, 48), top_k=2
        )
        layer = SimpleNamespace(mlp=SimpleNamespace(gate=torch.nn.Linear(8, 4)))
        engine = SimpleNamespace(
            moe_bf16=[bank] * 40, layers=[layer] * 40, D=8, dtype=torch.float32
        )
        ops = {i: c.Linear(torch.randn(2, 8), torch.randn(8, 2)) for i in c.LATE}
        calls = []

        def screen(hook):
            hook.calls.update(list(hook.ops))
            return {"reasoning": -(len(hook.ops) ** 2), "purity": 1}

        with patch.object(c, "drift", return_value=[]):
            row = c._series(
                engine,
                "moment_2",
                ops,
                {},
                {},
                {"reasoning": 0, "purity": 1},
                [],
                screen,
                calls.append,
                "parent",
            )
            self.assertEqual(row["layers"], c.LATE)
            by_name = {r["label"]: r for r in calls}
            self.assertEqual(len(calls), len(by_name))
            self.assertEqual(
                by_name["compress_parent_moment_2_pair_26_27"]["interaction"][
                    "reasoning"
                ],
                -2,
            )
            self.assertEqual(
                [
                    r["projection_params"]
                    for r in calls
                    if r["kind"].startswith("rerank")
                ],
                [64, 64],
            )
            self.assertEqual(len([r for r in calls if r["kind"] == "single"]), 14)
            self.assertEqual(len([r for r in calls if r["kind"] == "pair"]), 13)
            self.assertEqual(len([r for r in calls if r["kind"] == "prefix"]), 12)

    def test_partial_selection_and_replay(self):
        def make(layers, reasoning, purity):
            return {
                "layers": layers,
                "operator": "gram",
                "width": 8,
                "projection_params": len(layers) * 1024,
                "delta": {"reasoning": reasoning, "purity": purity},
            }

        rows = [make([0, 1], 0, 0.1), make([0, 1, 2], -0.01, 1), make([0], 0.3, 0.3)]
        winner = max(rows, key=c.transfer_priority)
        self.assertIs(winner, rows[0])
        bank = SimpleNamespace(
            gate_up_proj=torch.randn(4, 32, 8), down_proj=torch.randn(4, 8, 16), top_k=2
        )
        router = torch.nn.Linear(8, 4)
        layer = SimpleNamespace(mlp=SimpleNamespace(gate=router))
        engine = SimpleNamespace(moe_bf16=[bank] * 3, layers=[layer] * 3)
        hook = c.replay(engine, winner)
        self.assertEqual(set(hook.ops), {0, 1})
        self.assertEqual(hook.ops[0].gate_up.shape, (4, 16, 8))
        expected = c.build(bank, router.weight, "gram", 0, width=8)
        torch.testing.assert_close(hook.ops[0].gate_up, expected.gate_up)
        with self.assertRaises(ValueError):
            c.replay(engine, dict(winner, operator="historical_128"))

    def test_inconsistent_screen(self):
        with self.assertRaises(ValueError):
            c.compare({"reasoning": float("nan")}, {"reasoning": 0.0})


if __name__ == "__main__":
    unittest.main()
