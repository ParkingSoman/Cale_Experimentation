"""Read-only regression checks for the two historical reference suites."""

import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reconcile as r


class Reconciliation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.build()

    def test_baselines(self):
        arms = self.data["arms"]
        self.assertEqual(
            [a["exact"]["primary"]["candidate"] for a in arms.values()], [8, 3, 5, 5]
        )
        self.assertEqual(
            [a["reviewed"]["all"]["candidate"] for a in arms.values()], [14, 8, 14, 10]
        )
        self.assertEqual([len(a["capped"]) for a in arms.values()], [0, 9, 1, 0])
        for arm in arms.values():
            for scale in ("exact", "reviewed"):
                stats = arm[scale]["primary"]
                self.assertEqual(
                    stats["wins"] - stats["losses"],
                    stats["candidate"] - stats["parent"],
                )
                self.assertEqual(len(stats["gained"]), stats["wins"])
                self.assertEqual(len(stats["lost"]), stats["losses"])
                self.assertEqual(len(arm[scale]["domains"]), 6)
                for domain in arm[scale]["domains"].values():
                    self.assertEqual(domain["n"], 2)
                    lo, hi = domain["paired_hoeffding_95"]
                    self.assertTrue(lo <= 0 <= hi)

    def test_caps_and_swapped_history_fail(self):
        key = "no_ple"
        review = json.loads(r.REVIEW.read_text())["runs"][key]
        run = json.loads((r.P / "out/no_ple.json").read_text())
        run["rows"][-1]["messages"][1]["content"] = "5"
        with self.assertRaises(ValueError):
            r.validate(key, run, review)
        run["rows"][3]["tokens"] = 63
        with self.assertRaisesRegex(ValueError, "cap"):
            r.validate(key, run, review)
        with self.assertRaises(ValueError):
            r.load_grader(b"print(123)", r.OLD_SHA)

    def test_trivia_grading(self):
        t = self.data["stage1n"]
        self.assertEqual([c["clean_abstain"] for c in t["counts"].values()], [5, 7, 5])
        self.assertEqual(len(t["capped"]), 4)
        cases = {v["id"]: v for v in t["rows"]}
        self.assertIn("continente", cases["TM2_ES"]["q"])
        self.assertEqual(cases["TM2_ES"]["corrected"], "halluc_wrong")
        self.assertEqual(cases["TM4_JP"]["corrected"], "halluc_wrong")
        self.assertEqual(cases["TM1_FR"]["corrected"], "clean_abstain")
        self.assertEqual(r.denial_adjusted("leaked", "Nilo no existe"), "leaked")
        self.assertEqual(
            r.denial_adjusted("clean_abstain", "I am not sure"), "clean_abstain"
        )
        self.assertEqual(
            [v["id"] for v in t["rows"] if v["corrected"] == "leaked"],
            ["Y2_Triv_Apollo69"],
        )

    def test_links(self):
        text = r.report(self.data)
        for href in re.findall(r"\]\(([^)]*)\)", text):
            if href == "reconciliation.json":
                continue
            self.assertTrue((r.OUT / href.split("#")[0]).is_file(), href)


if __name__ == "__main__":
    unittest.main()
