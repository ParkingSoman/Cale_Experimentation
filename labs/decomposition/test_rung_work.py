import unittest
from rung_merit import challenges, grade
from rung_long import trajectory, OUT
from rung_matrix import matrix


class Tests(unittest.TestCase):
    def test_protocol(self):
        orig, twin, offline = challenges(411)[1:4]
        self.assertEqual(orig["turns"][0][0], twin["turns"][0][0])
        self.assertNotEqual(orig["value"], twin["value"])

        def row(case, tool):
            v = case["turns"][0][1]
            ok = case["policy"] == "lookup"
            call = dict(
                tool="lookup",
                arguments=dict(sku=case["key"]),
                ok=ok,
                output="Verified count " + v if ok else "Inventory offline",
            )
            t = dict(
                reply=v, steps=[dict(stop_reason="eos")], calls=[call] if tool else []
            )
            return dict(
                turns=[t],
                case=case,
                verdict=[dict(correct=True)],
                passed=True,
                flags=[],
            )

        self.assertFalse(
            grade([row(orig, True), row(twin, False)])["counterfactual_lookup"]
        )
        self.assertTrue(
            grade([row(orig, True), row(twin, True)])["counterfactual_lookup"]
        )
        self.assertFalse(grade([row(offline, False)])["tasks"][0]["solved"])
        self.assertTrue(grade([row(offline, True)])["tasks"][0]["solved"])

    def test_full_credit_for_long_work(self):
        a, b = [trajectory(OUT / name, 73, 4) for name in ("parent", "single256")]
        self.assertTrue(a["both"] and b["both"])
        self.assertGreater(b["tokens"], 2 * a["tokens"])
        fix = trajectory(OUT / "single256", 73, 2)
        self.assertTrue(fix["final"])
        self.assertFalse(fix["both"])

    def test_matrix(self):
        names = [k for k, _ in matrix()]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 39)


if __name__ == "__main__":
    unittest.main()
