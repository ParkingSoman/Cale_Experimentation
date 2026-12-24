"""Granite routed SwiGLU instrumentation. See LICENSE-MLX for the SwitchGLU ABI."""

from contextlib import contextmanager

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

from measure import count, encode, generate


def banks(model):
    return [layer.block_sparse_moe for layer in model.layers]


def shape(model):
    a = model.args
    return (len(model.layers), a.num_local_experts, a.intermediate_size)


class Instrument(nn.Module):
    """Wrap a block only during the intervention. No changes to router weights."""

    def __init__(self, original, index, state):
        super().__init__()
        self.original = original
        self.index = index
        self._state = state

    def __call__(self, x):
        i = self.index
        ctrl = self._state
        router = self.original.router
        if "scale" in ctrl:
            # The top-k choice is discrete. Retain derivatives of selected probabilities.
            logits = router.layer(x)
            ids = mx.stop_gradient(
                mx.argpartition(logits, kth=-router.top_k, axis=-1)[
                    ..., -router.top_k :
                ]
            )
            p = mx.softmax(
                mx.take_along_axis(logits, ids, axis=-1).astype(mx.float32), axis=-1
            )
        else:
            ids, p = router(x)
        sw = self.original.switch_mlp
        # Preserve MLX-LM's selected-expert order on both sides of the 64-route threshold.
        xx = mx.expand_dims(x, (-2, -3))
        sort = ids.size >= 64
        idx = ids
        if sort:
            xx, idx, inv = _gather_sort(xx, ids)
        up = sw.up_proj(xx, idx, sorted_indices=sort)
        gate = sw.gate_proj(xx, idx, sorted_indices=sort)
        a = sw.activation(up, gate)

        def restore(t):
            if sort:
                t = _scatter_unsort(t, inv, ids.shape)
            return t.squeeze(-2)

        def ordered(t):
            if sort:
                return t.reshape(-1, t.shape[-1])[mx.argsort(ids.flatten())][:, None, :]
            return t[..., None, :]

        if "trace" in ctrl:
            ctrl["trace"].append((ids, p, restore(gate), restore(up), restore(a)))
        if "scale" in ctrl:
            a = a * ordered(ctrl["scale"][i]).astype(a.dtype)
        if "mask" in ctrl:
            mask = ctrl["mask"][i]
            if mask is not None:
                # Stored as [E, C] or [E, C, 4]. 2 * gate_negative + value_negative.
                m = mask[idx]
                if mask.ndim == 3:
                    signs = (gate < 0).astype(mx.int32) * 2 + (up < 0).astype(mx.int32)
                    m = mx.take_along_axis(
                        m, signs.squeeze(-2)[..., None], axis=-1
                    ).squeeze(-1)
                a = mx.where(m[..., None, :], mx.zeros_like(a), a)
        y = restore(sw.down_proj(a, idx, sorted_indices=sort))
        return (y * p[..., None]).sum(axis=-2).astype(y.dtype)


@contextmanager
def instrument(model, **state):
    originals = banks(model)
    try:
        for i, layer in enumerate(model.layers):
            layer.block_sparse_moe = Instrument(originals[i], i, state)
        yield state
    finally:
        for layer, m in zip(model.layers, originals):
            layer.block_sparse_moe = m


def trace(model, ids):
    with instrument(model, trace=[]) as s:
        model(mx.array([ids]))
        mx.eval(s["trace"])
        return s["trace"]


def margin(model, tok, c, *, contrast=True):
    """Differentiating unit multipliers gives activation × gradient for every dispatch."""
    q = encode(tok, c.question)
    answers = [
        tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
        for a in ((c.answer, c.foil) if contrast else (c.answer,))
    ]
    n = max(map(len, answers))
    tokens = mx.array([q + a + [0] * (n - len(a)) for a in answers])
    valid = mx.array([[1.0 if j < len(a) else 0.0 for j in range(n)] for a in answers])
    a = model.args
    ones = mx.ones(
        (
            a.num_hidden_layers,
            len(answers),
            tokens.shape[1] - 1,
            a.num_experts_per_tok,
            a.intermediate_size,
        )
    )

    def loss(scales):
        with instrument(model, scale=scales, trace=[]) as s:
            logits = model(tokens[:, :-1])[:, len(q) - 1 :].astype(mx.float32)
            lp = nn.log_softmax(logits, axis=-1)
            v = mx.take_along_axis(lp, tokens[:, len(q) :, None], axis=-1).squeeze(-1)
            scores = (v * valid).sum(-1)
            regs = [
                (idx, ((g < 0).astype(mx.uint8) * 2 + (u < 0).astype(mx.uint8)))
                for idx, _, g, u, _ in s["trace"]
            ]
            return (scores[0] - scores[1] if contrast else scores[0]), regs

    (val, regs), grad = mx.value_and_grad(loss)(ones)
    mx.eval(val, regs, grad)
    if not mx.isfinite(grad).all().item():
        raise ArithmeticError("nonfinite derivative")
    L, E, C = shape(model)
    sums = np.zeros((L, E, C, 4), np.float32)
    # Segment by expert and sign, never count unselected experts as observed zeroes.
    for i, (idx, sign) in enumerate(regs):
        index = (
            np.asarray(idx).reshape(-1, 1).astype(np.int32) * C * 4
            + np.arange(C, dtype=np.int32) * 4
            + np.asarray(sign).reshape(-1, C)
        )
        sums[i] = np.bincount(
            index.ravel(), weights=np.asarray(grad[i]).ravel(), minlength=E * C * 4
        ).reshape(E, C, 4)
    return val.item(), sums


def parity(model, tok, questions):
    inputs = [encode(tok, q) for q in questions]
    ref = generate(model, tok, inputs)
    layers, e, c = shape(model)
    masks = [mx.zeros((e, c, 4), mx.bool_) for _ in range(layers)]
    results = []
    for length in (1, 7, 8, len(inputs[0])):
        t = mx.array([inputs[0][:length]])
        native = model(t)
        with instrument(model, mask=masks):
            wrapped = model(t)
        results.append(mx.max(mx.abs(native - wrapped)).item())
    with instrument(model, mask=masks):
        compare = generate(model, tok, inputs)
    if max(results) != 0 or ref != compare:
        raise AssertionError((results, ref, compare))
    return dict(max_error=results, greedy=[s for s, _, _ in ref], params=count(model))


if __name__ == "__main__":
    import sys

    import probes
    from measure import load

    model, tok = load(sys.argv[1])
    print(parity(model, tok, [r.question for r in probes.DEMO]))
    val, sums = margin(model, tok, probes.DEMO[0])
    print(val, sums.shape, np.std(sums), np.max(sums), mx.get_peak_memory())
