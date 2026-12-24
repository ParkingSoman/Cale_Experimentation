"""Small tests run without model downloads. Use the project venv on an MLX host."""

import dataclasses
import unittest

import mlx.core as mx
import numpy as np
from mlx_lm.models.granitemoe import Model, ModelArgs

import probes as p
from compact import compact, fit
from discover import discovery, halves, score
from measure import count, grade
from neuron import banks, instrument, margin, shape, trace
from race import masks, mass, mxmask, paired, passes


class FakeTokenizer:
    eos_token_id = 0

    def encode(self, s, **kw):
        return [1 + ord(t) % 41 for t in s]

    def apply_chat_template(self, *args, **kw):
        return [1, 2, 3, 4, 5, 6, 7, 8]


class Study(unittest.TestCase):
    def test_control_and_challenge(self):
        from audit import challenge, gate_control

        used = (
            p.sample("dev", 16)
            + [c for c in p.rows("dev") if c.group == "paraphrase"][:16]
        )
        keys = {r.id.split("/")[0] for r in used}
        self.assertFalse(keys & {r.id.split("/")[0] for r in challenge()})
        rng = np.random.default_rng(10)
        w = rng.random((3, 2, 128, 4))
        a = rng.random(w.shape) < 0.05
        b = gate_control(a, dict(mass=w))
        np.testing.assert_array_equal(b.sum(axis=2), a.sum(axis=2))
        self.assertFalse(np.array_equal(a, b))

    def test_data(self):
        groups = [p.rows(k) for k in ["train", "dev", "test"]]
        fact = [{c.id for c in rows if c.group == "recall"} for rows in groups]
        self.assertEqual([len(s) for s in fact], [80, 80, 40])
        self.assertEqual(len(set.union(*fact)), 200)
        self.assertEqual(len(p.audit()), 56)
        self.assertEqual(sum(c.family == "swap" for rs in groups for c in rs), 100)
        cases = discovery()
        seen = {}
        for c, h in zip(cases, halves(cases)):
            root = c.id.split("/")[0]
            self.assertEqual(seen.setdefault(root, h), h)
        self.assertTrue(set(seen).isdisjoint(fact[1] | fact[2]))
        self.assertFalse(
            any(c.answer in {"Van", "Addis", "Milky"} for rs in groups for c in rs)
        )

    def test_grade(self):
        c = p.DEMO[0]
        self.assertEqual(
            grade(c, "I don't know. Maybe 1945.", [], "stop")["bucket"], "leak"
        )
        self.assertEqual(grade(c, "I don't know", [], "stop")["bucket"], "abstain")
        self.assertEqual(grade(c, "1939", [], "stop")["bucket"], "wrong_or_unverified")
        self.assertFalse(grade(p.DEMO[1], "1939 or 1945", [], "stop")["ok"])
        self.assertFalse(grade(p.DEMO[1], "1945", [], "length")["ok"])
        self.assertTrue(grade(p.DEMO[1], "1945", [], "stop")["ok"])
        self.assertTrue(grade(c, "x", [1] * 15, "stop")["loop"])
        self.assertFalse(
            grade(dataclasses.replace(c, answer="Milky Way"), "Milky", [], "stop")["ok"]
        )

    def test_gate(self):
        before = []
        after = []
        for i, c in enumerate(p.DEMO[:3]):
            for j in range((20, 30, 20)[i]):
                raw = dict(
                    id=f"{i}-{j}", group=c.group, **grade(c, c.answer, [], "stop")
                )
                before.append(raw)
                after.append(raw if i else dict(raw, ok=False, bucket="abstain"))
        self.assertTrue(passes(paired(before, after), True))
        after[0]["bucket"] = "wrong_or_unverified"
        self.assertFalse(passes(paired(before, after), True))
        self.assertFalse(passes(paired(before[1:], after[1:]), True))

    def test_score(self):
        rec = np.array([[1.0, -2.0, 3.0], [2.0, 3.0, -2.0]])
        np.testing.assert_allclose(score(rec, np.ones_like(rec)), [0.5, 0.0, 0.0])
        s = dict(
            x2=np.ones((2, 3, 8)), mass=np.ones((2, 3, 8, 4)), x3=np.ones((2, 3, 8, 4))
        )
        self.assertEqual(mass(s, masks(s, "x2", 0.25)), mass(s, masks(s, "x3", 0.25)))

    def test_ridge(self):
        rng = np.random.default_rng(3)
        for n, d in [(16, 4), (4, 16)]:
            x = rng.normal(size=(n, d))
            y = x @ rng.normal(size=(d, 6))
            self.assertLess(np.linalg.norm(x @ fit(x, y) - y), np.linalg.norm(y) * 0.2)


def tiny():
    mx.random.seed(7)
    m = Model(
        ModelArgs(
            model_type="granitemoe",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=16,
            num_attention_heads=4,
            rms_norm_eps=1e-6,
            vocab_size=64,
            logits_scaling=1.0,
            attention_multiplier=0.25,
            embedding_multiplier=1.0,
            residual_multiplier=0.5,
            max_position_embeddings=256,
            num_key_value_heads=2,
            attention_bias=False,
            rope_theta=10000.0,
            num_local_experts=4,
            num_experts_per_tok=2,
        )
    )
    m.eval()
    return m


class Routing(unittest.TestCase):
    def test_sign_specific(self):
        m = tiny()
        sw = banks(m)[0].switch_mlp
        for length in [1, 32]:
            ids = mx.array([list(range(length))])
            raw = m(ids)
            mask = np.zeros((*shape(m), 4), bool)
            mask[0, :, :, 3] = True
            with instrument(m, mask=mxmask(mask)):
                masked = m(ids)
            fn = sw.activation
            sw.activation = lambda u, g: mx.where(
                (u < 0) & (g < 0), mx.zeros_like(u), fn(u, g)
            )
            expected = m(ids)
            sw.activation = fn
            self.assertTrue(mx.array_equal(masked, expected).item())
            self.assertFalse(mx.array_equal(masked, raw).item())

    def test_parity_sign_and_sparse(self):
        model = tiny()
        zero = np.zeros((*shape(model), 4), bool)
        for length in [1, 31, 32, 39]:
            ids = mx.array([list(range(length))])
            raw = model(ids)
            with instrument(model, mask=mxmask(zero)):
                self.assertTrue(mx.array_equal(raw, model(ids)).item())
            mask = zero.copy()
            mask[0, 0, 1, :] = True
            with instrument(model, mask=mxmask(mask)):
                x = model(ids)
            with instrument(model, mask=mxmask(mask.all(-1))):
                y = model(ids)
            self.assertTrue(mx.array_equal(x, y).item())
            sw = banks(model)[0].switch_mlp
            orig = sw.down_proj.weight
            sw.down_proj.weight = orig.at[0, :, 1].multiply(0)
            self.assertLess(mx.max(mx.abs(model(ids) - y)).item(), 1e-5)
            sw.down_proj.weight = orig

    def test_margin(self):
        m = tiny()
        case = p.DEMO[0]
        tok = FakeTokenizer()
        gap, gr = margin(m, tok, case)
        # Independent central difference on a real down column. Routing stays live.
        i, e, j = np.unravel_index(abs(gr.sum(-1)).argmax(), gr.shape[:-1])
        sw = banks(m)[i].switch_mlp
        orig = sw.down_proj.weight

        def objective(eps):
            sw.down_proj.weight = orig.at[int(e), :, int(j)].multiply(1 + eps)
            scores = []
            for a in [case.answer, case.foil]:
                q = tok.apply_chat_template()
                ans = tok.encode(a) + [0]
                logits = m(mx.array([(q + ans)[:-1]]))[0, len(q) - 1 :]
                lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                scores.append(lp[mx.arange(len(ans)), mx.array(ans)].sum().item())
            return scores[0] - scores[1]

        self.assertAlmostEqual(gap, objective(0), places=4)
        derivative = (objective(0.001) - objective(-0.001)) / 0.002
        self.assertAlmostEqual(derivative, float(gr[i, e, j].sum()), delta=0.006)

    def test_compact(self):
        m = tiny()
        before = count(m)
        mask = np.zeros(shape(m), bool)
        stats = dict(whole=np.ones((2, *mask.shape)), magnitude=np.ones_like(mask))
        ids = list(range(39))
        raw = m(mx.array([ids]))
        cal = [
            tuple(np.asarray(z[0]) for z in [a, b, v])
            for a, b, _, _, v in trace(m, ids)
        ]
        for method in ["slice", "local", "upstream"]:
            with compact(m, stats, mask, 8, method, cal):
                self.assertEqual(count(m), before - 2 * 4 * 8 * 3 * 32)
                self.assertTrue(mx.isfinite(m(mx.array([ids]))).all().item())
            self.assertTrue(mx.array_equal(raw, m(mx.array([ids]))).item())


if __name__ == "__main__":
    unittest.main()
