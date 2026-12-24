"""Offline checks for experiment budget accounting and calculator safety."""

import unittest
import numpy as np
from allocation import constrained
from tool_repair import extended
from frontier_repair import exchange, augment
from surgery import EMPTY


class Frontier(unittest.TestCase):
    def test_tool(self):
        self.assertEqual(extended("(38 + 7 - max(9, 8)) * (14 / 2)"), "252.0")
        self.assertEqual(extended("min(abs(-5),round(3.5))"), "4")
        for expr in [
            "max(1,1e19)",
            "(25+",
            '__import__("os")',
            'min(2, "5")',
            "True",
            "abs(2**10)",
            "min(3,True)",
            "abs(4 .real)",
            "abs(round(1,1000))",
        ]:
            with self.subTest(expr=expr), self.assertRaises((SyntaxError, ValueError)):
                extended(expr)

    def test_preservation(self):
        stats = {"damage": np.random.default_rng(1).random((6, 40, 256))}
        cut, _ = constrained(stats, 64)
        v, _ = constrained(stats, 64, cut, True)
        self.assertEqual(sum(map(len, v)), 5120)
        risk = stats["damage"].mean(0)
        for rep, size in [
            (exchange(v, cut, risk, 160, risk), 5120),
            (augment(v, cut, risk, 160), 4960),
        ]:
            self.assertEqual(sum(map(len, rep)), size)
            for i, removed in enumerate(cut):
                self.assertTrue(set(removed) <= set(rep[i]))
        with self.assertRaises(ValueError):
            constrained(stats, 256, EMPTY)


class ChangingBank(unittest.TestCase):
    def test_equal_width(self):
        from stage_bank import design

        data = {"damage": np.random.default_rng(4).random((6, 40, 256))}
        for policy in ("stage", "rotated", "pulse2"):
            banks = design(data, 32, 16, policy)["layers"]
            for rows in zip(*banks):
                self.assertTrue(all(len(set(r)) == len(r) == 48 for r in rows))
                self.assertGreaterEqual(len(set.intersection(*map(set, rows))), 32)

    def test_causal(self):
        from stage_bank import Controller
        from types import SimpleNamespace

        ctl = Controller.__new__(Controller)
        ctl.think, ctl.end, ctl.call = 1, 2, 3
        ctl.pos = 0
        ctl.phase = 0
        ctl.model = lambda x: None
        events = []
        ctl.move = lambda s, start: events.append((s, ctl.pos))
        ctl(np.array([[1, 2, 3, 4]]))
        for t in (1, 16, 14, 2, 3, 6, 4):
            ctl(np.array([[t]]))
        self.assertEqual(events, [(1, 4), (2, 7), (3, 8)])
        ctl.e = SimpleNamespace(steps=[{}])
        ctl.model = SimpleNamespace(make_cache=lambda: None)
        ctl.make_cache()
        self.assertEqual(events[-1], (4, 0))


class Nominations(unittest.TestCase):
    def test_nominations(self):
        from nominated import banks

        data = {"damage": np.random.default_rng(9).random((6, 40, 256))}
        for n, mode in [
            (128, "raw"),
            (128, "boundary"),
            (128, "anchors"),
            (104, "anchors"),
            (128, "phase"),
        ]:
            cut, ids = banks(data, n, mode)
            self.assertEqual(sum(map(len, cut)), (256 - n) * 40)
            for j, row in enumerate(cut):
                self.assertTrue(set(row).isdisjoint(ids[j, :47]))
                self.assertLessEqual(len(row), 208)
