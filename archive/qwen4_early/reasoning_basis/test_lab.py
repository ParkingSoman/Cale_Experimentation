import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
import corpus
from lab import save, sha
import steer
import geometry_lab as geo
import capture
from evaluate_basis import grade, grade_case, score, agreement, paired_cases
from pack import count


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = corpus.build()

    def test_scope(self):
        self.assertEqual(
            self.info["counts"],
            dict(
                discovery=960,
                development=320,
                confirmation=640,
                composition=40,
                composition_confirmation=20,
                gym=20,
                pilot=120,
            ),
        )
        self.assertEqual(self.info["variants"], 11520)
        with self.assertRaises(ValueError):
            corpus.rows("confirmation")
        self.assertEqual(len(list(paired_cases("pilot"))), 160)
        self.assertEqual(len(list(paired_cases("gym"))), 20)

    def test_split(self):
        d, v = [capture.balanced(s) for s in ("discovery", "development")]
        self.assertEqual((len(d), len(v)), (80, 40))
        self.assertTrue(
            set(r["template"] for r in d).isdisjoint(r["template"] for r in v)
        )
        self.assertTrue(
            set(n for r in d for n in r["world"]["names"]).isdisjoint(
                n for r in v for n in r["world"]["names"]
            )
        )
        for rows in (d, v):
            self.assertEqual(len({r["family"] for r in rows[:20]}), 20)
            self.assertEqual(len({r["faculty"] for r in rows[:10]}), 10)
            for r in rows:
                bundle = capture.bundle(r)
                self.assertEqual(len(set(bundle)), 8)
                self.assertEqual(r["variants"]["missing"]["answers"], ["UNKNOWN"])
                self.assertNotEqual(
                    r["variants"]["change"]["answers"], r["anchor"]["answers"]
                )
                for key in ("paraphrase", "retrieve", "distractor"):
                    self.assertEqual(
                        r["variants"][key]["answers"], r["anchor"]["answers"]
                    )

    def test_compositions(self):
        for r in corpus.rows("composition", False):
            x = r["world"]["initial"]
            self.assertTrue(3 <= len(r["graph"]) <= 7)
            self.assertGreaterEqual(len({k["op"] for k in r["graph"]}), 3)
            for step in r["graph"]:
                a = step["amount"]
                x = {
                    "induction": x * a,
                    "decision": x + a,
                    "revision": x + a,
                    "planning": x - a,
                    "causal": x + a,
                }[step["op"]]
                self.assertEqual(step["value"], x)
            self.assertEqual(r["anchor"]["answers"], [str(x)])

    def test_baseline_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "partial.json"
            save(p, dict(complete=False))
            with self.assertRaises(ValueError):
                capture.parent_run(p)


class AlgebraTests(unittest.TestCase):
    def test_sizing(self):
        self.assertEqual(count(1984)["saved"], 359170048)
        self.assertEqual(count(1920)["saved"], 722534400)
        self.assertLess(count(1984, True)["saved"], count(1984)["saved"])

    def test_four_stream_fold(self):
        rng = np.random.default_rng(8)
        d = 12
        for width in (12, 9, 4):
            q = np.linalg.qr(rng.normal(size=(d, width)))[0]
            x = rng.normal(size=(4, width))
            w = rng.normal(size=(d, 7))
            y = rng.normal(size=7)
            mix = rng.normal(size=(4, 1))
            native = x @ q.T + mix * (w @ y)
            folded = x + mix * ((q.T @ w) @ y)
            np.testing.assert_allclose(folded, native @ q, atol=1e-12)
            np.testing.assert_allclose(folded @ q.T, native @ (q @ q.T), atol=1e-12)

    def test_skip(self):
        x = np.zeros((2, 40, 4, 6), dtype="f")
        x[:, 12, 2, 1] = 3
        grad = np.zeros((2, 40, 2, 4, 6), dtype="f")
        grad[:, [11, 12, 31], 1, 2, 1] = -5
        response = geo.flat_response(x, grad)
        self.assertEqual(np.count_nonzero(response), 2)
        self.assertEqual(response[0, 12, 31, 1], -15)

    def test_geometry(self):
        rng = np.random.default_rng(12)
        n = 20
        x = rng.normal(size=(n, 8, 40, 4, 24)).astype("f")
        f = dict(
            residual=x,
            read=x[:, :, :, :2],
            routed=x[:, :, :, 0],
            margin=np.ones((n, 8, 40), dtype="f"),
        )
        a, b, c, d, e, w = geo.paired(f)
        self.assertTrue(np.all(w[:, -1] == 1))
        labels = np.repeat(corpus.FACULTIES, 2)
        bases, skills, stats = geo.analyze(
            a, *map(geo.gram, (b, c, d, e)), labels, rank=2
        )
        for q in list(bases.values()) + list(skills.values()):
            np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=2e-5)
        self.assertEqual(len(stats["angles_deg"]), 45)
        self.assertTrue(
            all(v["leave_out_energy"] <= 1.0001 for v in stats["faculties"].values())
        )

    def test_cache_roundtrip(self):
        rng = np.random.default_rng(34)
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(geo, "OUT", Path(tempfile.gettempdir()) / "placeholder"),
        ):
            geo.OUT = Path(td)
            x = rng.normal(size=(10, 8, 40, 4, 24)).astype("f")
            p = Path(td) / "trace.npz"
            np.savez(
                p,
                residual=x,
                read=x[:, :, :, :2],
                routed=x[:, :, :, 0],
                margin=np.ones((10, 8, 40)),
                labels=corpus.FACULTIES,
                key="abc",
            )
            save(
                p.parent / "index.json",
                dict(
                    split="discovery",
                    key="abc",
                    identity="id",
                    parent="raw",
                    baseline="h",
                    modes=capture.MODES,
                    complete=True,
                    files=[[p.name, sha(p)]],
                ),
            )
            result = geo.discover(p.parent, rank=2, layerwise=True)
            self.assertEqual(geo.matrix(result, "layer-39").shape, (24, 24))
            self.assertEqual(geo.matrix(result, "union").shape, (24, 24))
            self.assertEqual(geo.discover(p.parent, rank=2, layerwise=True), result)
            (result / "union.npy").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                geo.matrix(result, "union")

    def test_steer_atlas_and_cache(self):
        import coordinates

        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(coordinates, "OUT", Path(td)),
        ):
            root = Path(td)
            rng = np.random.default_rng(42)
            u = geo.unit(rng.normal(size=(4, 40, 4, 32)).astype("f"))
            np.savez(root / "fit.npz", vectors=u, states=u[None])
            save(
                root / "fit.json",
                dict(
                    file=sha(root / "fit.npz"),
                    identity="test",
                    precision="nf4",
                    provisional=True,
                    parent="raw",
                    baseline="test",
                    key="K",
                    sites={s: [12, 0] for s in steer.SKILLS},
                ),
            )
            dest = steer.construct(root)
            self.assertEqual(dest, steer.construct(root))
            self.assertFalse((dest / "reachable.npy").exists())
            for j, name in enumerate(steer.SKILLS):
                np.testing.assert_allclose(
                    geo.matrix(dest, "faculty-" + name)[:, 0], u[j, 12, 0]
                )
            with patch.object(coordinates, "BUDGETS", (32, 16, 4)):
                c = coordinates.curves(dest)
                self.assertEqual(c, coordinates.curves(dest))
                for row in c["methods"].values():
                    self.assertAlmostEqual(row["states"]["32"], 1.0, places=5)

    def test_intervention_precision_gate(self):
        import evaluate_basis as ev

        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(ev, "paired_cases", return_value=[1, 2, 3]),
        ):
            paths = []
            for precision in ("bf16", "nf4"):
                for width in (1, 2, 3):
                    rows = [
                        dict(
                            id=k,
                            base=dict(status="pass"),
                            candidate=dict(status=("pass" if k < width else "wrong")),
                        )
                        for k in range(3)
                    ]
                    path = Path(td) / f"run-{precision}-{width}"
                    save(
                        path,
                        dict(
                            config=dict(
                                basis="K",
                                cases="abc",
                                code="x",
                                cap=8,
                                batch=1,
                                method="test",
                                width=width,
                                suite="pilot",
                                precision=precision,
                                packed=None,
                            ),
                            rows=rows,
                            complete=True,
                        ),
                    )
                    paths.append(path)
            self.assertFalse(ev.agreement(paths)["eligible"])
            for precision in ("bf16", "nf4"):
                path = Path(td) / precision
                save(
                    path,
                    dict(
                        precision=precision,
                        kind="intervention",
                        signature="s",
                        key="K",
                        rows=[
                            dict(
                                id="x",
                                results={
                                    k: dict(status="pass")
                                    for k in (
                                        "source",
                                        "donor",
                                        "remove",
                                        "restore",
                                        "interchange",
                                    )
                                },
                            )
                        ],
                    ),
                )
                paths.append(path)
            self.assertTrue(ev.agreement(paths)["eligible"])

    def test_consistency(self):
        from evaluate_basis import consistency

        data = [
            dict(
                id="case/" + k,
                base=dict(status="pass"),
                candidate=dict(status="pass" if k == "anchor" else "wrong"),
            )
            for k in ("anchor", "change", "missing")
        ]
        self.assertEqual(consistency(data), dict(paired=1, base=1, candidate=0))

    def test_steer(self):
        pairs = np.zeros((4, 4, 2, 40, 4, 8))
        for i in range(4):
            pairs[:, i, 0, :, :, i] = 1
        vectors, consistency = steer.candidate_vectors(pairs)
        self.assertEqual(vectors.shape, (4, 40, 4, 8))
        np.testing.assert_allclose(consistency, 1)
        pairs[:, :, 0] += 8
        np.testing.assert_allclose(vectors, steer.candidate_vectors(pairs)[0])

    def test_response(self):
        def trace(x):
            return dict(
                residual=np.full((40, 4, 3), x),
                ids=np.tile(np.arange(9), (40, 1)),
                attention=np.ones((40, 3)),
                routed=np.ones((40, 3)),
            )

        p, m = trace(2), trace(-2)
        p["ids"][31, 7] = 9
        delta, info = steer.response(p, m, 2, 12)
        self.assertEqual(info["route_switches"], [31])
        self.assertEqual(delta.shape, (27, 4, 3))
        np.testing.assert_allclose(delta, 1)
        p["ids"][4, 0] = 66
        with self.assertRaises(ValueError):
            steer.response(p, m, 2, 12)

    def test_steer_gate(self):
        def create(skill, j):
            state = {arm: dict(status="pass", tokens=[1]) for arm in steer.ARMS}
            if skill == "induction":
                for arm in ("minus", "remove"):
                    state[arm]["status"] = "wrong"
                if j % 2 == 0:
                    for arm in ("random_plus", "random_minus", "clean", "restore"):
                        state[arm]["status"] = "wrong"
            return dict(case={"skill": skill}, results=state)

        data = [create(s, j) for j in range(4) for s in ("induction", "deduction")]
        self.assertTrue(steer.qualify(data, "induction")["qualified"])
        data[0]["results"]["minus"]["status"] = "loop"
        self.assertFalse(steer.qualify(data, "induction")["qualified"])

    def test_unsafe_scores(self):
        r = dict(eos=False, tokens=[1], text="1945")
        self.assertEqual(grade(r, ["1945"]), "cap")
        self.assertEqual(
            grade_case(dict(leak=["1945"], answers=["unknown"]), r), "leak"
        )
        self.assertEqual(grade(dict(r, eos=True, tokens=[1] * 10), ["1945"]), "loop")
        stats = score(
            [dict(faculty="X", base={"status": "pass"}, candidate={"status": "wrong"})]
        )
        self.assertEqual(stats["X"]["lost"], 1)
        with self.assertRaises(ValueError):
            agreement([])
