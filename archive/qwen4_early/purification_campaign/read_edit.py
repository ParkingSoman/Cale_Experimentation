"""Crossed-context, read-side interventions. No targets or output regression."""

import torch
from bf16_fast_engine import OperatorHooks, shared_expert_exact
from qwen4_protocol_and_graders import encode_qwen4_user_ids as encode

from cohorts import cohort


def prompts(tok, which):
    return [encode(tok, q) for q in cohort(which)]


class Capture(OperatorHooks):
    def __init__(self):
        self.values = {}

    def edit_nl(self, c):
        if c.L >= 4:
            if c.act_idx is None:
                end = (
                    torch.arange(c.B, device=c.m_full.device) * c.T
                    + c.valid_mask.long().sum(1)
                    - 1
                )
            else:
                end = c.valid_mask.long().sum(1).cumsum(0) - 1
            self.values[c.L] = c.m_full[end].float()
        return super().edit_nl(c)


def contrast(x, mode):
    x = x.double().view(4, 3, 2, -1)
    # Estimate the change in familiar-minus-invented input when evidence is removed.
    supported = x[:, 1:].reshape(16, -1)
    K = torch.linalg.svd(supported, full_matrices=False).Vh
    diffs = x[:, :, 0] - x[:, :, 1]
    if mode == "shuffle":
        diffs = diffs.roll(1, 1)
    d = (diffs[:, 0] - diffs[:, 1:].mean(1)).T
    qd = d - K.T @ (K @ d)
    if mode == "random":
        gen = torch.Generator(device=x.device).manual_seed(3401)
        d = torch.randn(d.shape, generator=gen, device=x.device, dtype=x.dtype)
        d -= K.T @ (K @ d)
        qd = d
    sv = torch.linalg.svdvals(qd)
    if sv[-1] < 1e-5 * sv[0] or sv[0] <= 0:
        raise ValueError("Rank-deficient unsupported contrast")
    P = torch.linalg.pinv(qd)
    if (P @ K.T).abs().max() > 1e-5 or (d @ P @ d - d).norm() > 1e-5 * d.norm():
        raise ValueError("Failed protection or removal invariant")
    return d.float(), P.float()


def capture(engine, which):
    batches = prompts(engine.tokenizer, which)
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row) for row in batches], batch_first=True
    ).to(engine.device)
    valid = (
        torch.arange(ids.shape[1], device=ids.device)[None, :]
        < torch.tensor([len(row) for row in batches], device=ids.device)[:, None]
    )
    hook = Capture()
    engine.forward_batch(
        ids, valid.long(), hooks=hook, exact_m1=False, need_stats=False
    )
    assert set(hook.values) == set(range(4, 40))
    return hook.values


class ReadEdit(OperatorHooks):
    def __init__(self, engine, factors, mode, strength):
        self.engine, self.factors, self.mode, self.strength = (
            engine,
            factors,
            mode,
            strength,
        )
        self.hits = set()

    def edit_nl(self, c):
        if c.L not in self.factors:
            return super().edit_nl(c)
        self.hits.add(c.L)
        d, p = self.factors[c.L]
        x = c.m_full
        z = (x.float() - self.strength * ((x.float() @ p.T) @ d.T)).to(x.dtype)
        mlp = self.engine.layers[c.L].mlp
        shared = shared_expert_exact(
            mlp, z if self.mode == "shared" else x, exact_m1=c.exact_m1
        )
        router = mlp.gate.weight
        if self.mode == "router":
            router = (router.float() - self.strength * ((router.float() @ d) @ p)).to(
                router.dtype
            )
        moe = self.engine.moe_bf16[c.L](
            x if self.mode in ("shared", "router") else z, router, exact_m1=c.exact_m1
        )
        return (moe.float() + shared.float()).to(x.dtype), {}


def run(engine, screen, emit, parents, live):
    for name, create in parents.items():
        with create():
            ref = screen(None)
            values = [capture(engine, k) for k in range(2)]
            scores = {}
            for start, end in [(4, 13), (14, 25), (26, 39), (4, 39)]:
                for mode, amount in [
                    ("joint", 0.5),
                    ("joint", 1.0),
                    ("router", 0.5),
                    ("shared", 0.5),
                    ("shuffle", 0.5),
                    ("random", 0.5),
                    ("joint", -0.5),
                ]:
                    variants = []
                    for k, x in enumerate(values):
                        factors = {
                            i: contrast(x[i], mode) for i in range(start, end + 1)
                        }
                        hook = ReadEdit(engine, factors, mode, amount)
                        metrics = screen(hook)
                        assert hook.hits == set(factors)
                        delta = {a: v - ref[a] for a, v in metrics.items()}
                        label = f"read_{name}_{start}_{end}_{mode}_{amount}_{k}"
                        emit(
                            dict(
                                label=label,
                                parent=name,
                                kind="read",
                                layers=list(factors),
                                operator=mode,
                                strength=amount,
                                corpus=k,
                                metrics=metrics,
                                delta=delta,
                            )
                        )
                        variants.append(min(delta["reasoning"], delta["purity"]))
                    scores[start, end, mode, amount] = min(variants)
            valid = [
                (v, key)
                for key, v in scores.items()
                if key[2] in ("joint", "router") and key[3] > 0
            ]
            score, (start, end, mode, amount) = max(valid)
            beats = score > max(
                0,
                max(
                    v
                    for (a, b, m, r), v in scores.items()
                    if a == start
                    and b == end
                    and (m in ("shared", "shuffle", "random") or r < 0)
                ),
            )
            for k, x in enumerate(values):
                factors = {i: contrast(x[i], mode) for i in range(start, end + 1)}
                tag = f"read_{name}_{start}_{end}_{mode}_{amount}_{k}_live"
                emit(
                    dict(
                        label=tag,
                        kind="live",
                        parent=name,
                        replicated_screen_gain=beats,
                        live=live(ReadEdit(engine, factors, mode, amount), tag),
                    )
                )
