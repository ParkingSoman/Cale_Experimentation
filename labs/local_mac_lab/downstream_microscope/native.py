"""Gate native activations before down projection, without fitting anything."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from microscope import F, BF, D, _topk_router_fp32


def variants(x, router, weights, y, q):
    gu, w = weights
    ti, tw = _topk_router_fp32(x.reshape(-1, D), router, 8)
    gu_act = mx.gather_mm(x.reshape(-1, 1, 1, D), gu.swapaxes(-1, -2), rhs_indices=ti)
    g, u = mx.split(gu_act.squeeze(2), 2, axis=-1)
    gate = nn.silu(g)
    act = gate * u
    soft = (
        mx.where(gate > 0, 1.28 * mx.tanh(gate.astype(F) / 1.28), gate).astype(BF) * u
    )
    gain = mx.sqrt(
        mx.sum(soft.astype(F) ** 2, axis=(1, 2), keepdims=True)
        / mx.maximum(mx.sum(act.astype(F) ** 2, axis=(1, 2), keepdims=True), 1e-20)
    )

    def out(a):
        per = mx.gather_mm(
            a[:, :, None, :], w.swapaxes(-1, -2), rhs_indices=ti
        ).squeeze(2)
        result = (
            mx.sum(per.astype(F) * tw[:, :, None], axis=1).astype(BF).reshape(x.shape)
        )
        mx.eval(result)
        return result

    assert mx.array_equal(out(act), y).item()

    def dynamic(a):
        score = mx.abs(a.astype(F) * tw[:, :, None]).reshape(len(a), -1)
        order = mx.argsort(mx.argsort(-score, axis=1), axis=1)
        return out(mx.where(order.reshape(a.shape) < 320, a, 0))

    results = dict(
        base=y,
        identity=out(act),
        zero=mx.zeros_like(y),
        dynamic=dynamic(act),
        soft=out(soft),
        gain=out((act * gain).astype(BF)),
        soft_dynamic=dynamic(soft),
    )
    # Static scores only see whole weight matrices. No token-specific indices.
    ranks = []
    for i in range(0, len(w), 8):
        a, b = mx.split(gu[i : i + 8].astype(F), 2, axis=1)
        z = w[i : i + 8].astype(F)
        energy = mx.sum(a * a, axis=2) * mx.sum(b * b, axis=2)
        scores = mx.stack(
            [energy * mx.sum(z * z, axis=1), energy * mx.sum((q.T @ z) ** 2, axis=1)]
        )
        rank = mx.argsort(mx.argsort(-scores, axis=2), axis=2)
        mx.eval(rank)
        ranks.append(rank)
    magnitude, reader = mx.concatenate(ranks, axis=1)
    rand = mx.array(
        np.random.default_rng(418).random((256, 512)).argsort(axis=1).astype("i")
    )
    for width in [256, 128, 64, 40, 24, 16]:
        for name, rank in [
            ("reader", reader),
            ("norm", magnitude),
            ("random", rand),
            ("reverse", 511 - reader.astype(mx.int32)),
        ]:
            mask = rank[ti] < width
            results[name + str(width)] = out(mx.where(mask, act, 0))
            if name == "reader":
                results["soft" + str(width)] = out(mx.where(mask, soft, 0))
    return results
