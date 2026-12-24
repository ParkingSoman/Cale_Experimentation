"""Normal forward, fixed realized readout. No activation edits, fitting or gradient."""

from contextlib import contextmanager
from decision_trace import q, mx, np, loadcase, save, out


def f(x):
    return x.astype(mx.float32)


def array(x):
    return np.array(f(x), dtype=np.float64)


@contextmanager
def observe(layer):
    """Tap exact layer inputs to the two down projections, both injection gates and attention."""
    t = {}
    head = (
        layer.self_attn.o_proj
        if layer.linear_attn is None
        else layer.linear_attn.out_proj
    )
    linear = q.MlxQLinear.__call__
    hc = q.MlxQ4GatedResidual.__call__
    router = q._topk_router_fp32
    mm = mx.gather_qmm

    def tap_lin(mod, x):
        y = linear(mod, x)
        if mod is head:
            t["attn_input"] = x.reshape(-1, x.shape[-1])[-1]
        if mod is layer.shared_expert.down_proj:
            t["mid"] = x[-1]
        if mod is layer.shared_expert.gate_w:
            t["sg"] = mx.sigmoid(f(y[-1]))
        return y

    def tap_hc(mod, x):
        y = hc(mod, x)
        if mod is layer.attn_hc:
            t["ag"] = y[2][0, -1]
        if mod is layer.mlp_hc:
            t["mg"] = y[2][0, -1]
            t["post_attn"] = x[0, -1]
        return y

    def tap_route(x, w, k):
        i, p = router(x, w, k)
        t["expert"] = i[-1]
        t["prob"] = p[-1]
        t["idx"] = mx.argsort(mx.argsort(i.reshape(-1)))[-k:]
        return i, p

    def tap_mm(x, w, *args, **kw):
        if w is layer.moe.dn_w:
            t["routed"] = x.reshape(-1, 512)[t["idx"]]
            t["check"] = kw["rhs_indices"][t["idx"]]
        return mm(x, w, *args, **kw)

    try:
        q.MlxQLinear.__call__ = tap_lin
        q.MlxQ4GatedResidual.__call__ = tap_hc
        q._topk_router_fp32 = tap_route
        mx.gather_qmm = tap_mm
        yield t
    finally:
        q.MlxQLinear.__call__ = linear
        q.MlxQ4GatedResidual.__call__ = hc
        q._topk_router_fp32 = router
        mx.gather_qmm = mm


def trace(e, row, label, decision):
    ids = row["ids"]
    x, lp, valid, pos = e._left_pad_batch([ids])
    mask = q.make_left_pad_attn_mask(len(ids), len(ids), lp, e.dtype)
    h = mx.tile(e.embed.dequant_rows(x).astype(e.dtype), (1, 1, e.HC))
    embed = array(h[0, -1]).reshape(4, -1)
    taps = []
    assert e.ple_mode == "l03_shared"
    for i, layer in enumerate(e.layers):
        with observe(layer) as t:
            h, _ = e._run_layer(i, h, valid, pos, mask)
        t["post"] = h[0, -1]
        mx.eval(h, list(t.values()))
        assert np.array_equal(np.asarray(t["expert"]), np.asarray(t["check"]))
        # Store just the final position. Slices can otherwise retain a whole sequence.
        taps.append(
            {
                k: mx.array(np.array(f(v)))
                for k, v in t.items()
                if k not in ("check", "idx")
            }
        )
        mx.eval(taps[-1])
    m = e.final_mixer
    h = h[:, -1:, :]
    logits = array(e.lm_head(m(h))).ravel()
    top = np.argsort(-logits)[:3].tolist()
    assert top[0] == row["gen_ids"][0], (label, top, row["gen_ids"][:3])
    choices = [e.token_id_for_word(s) for s in "AB"] if decision else top[:2]
    norm = q.qwen4_rmsnorm(h, m.hc_norm_w, eps=m.eps, group_size=e.D)
    mix = mx.sigmoid(m.up(q.nn.silu(m.down(norm) / 4.0))).reshape(4, e.D)
    raw = f(h).reshape(4, e.D)
    gain = (1 + f(m.hc_norm_w).reshape(4, e.D)) * mx.rsqrt(
        mx.mean(raw * raw, axis=-1, keepdims=True) + m.eps
    )
    readout = f(e.lm_head.dequant_rows(mx.array(choices)))
    # [two token logits, four residual streams, channel]
    W = readout[:, None, :] * (gain * f(mix) / 4.0)[None, :, :]
    mx.eval(W)

    def project(x):
        return np.einsum("chd,hd->c", array(W), x)

    start = project(embed)
    prev = embed
    records = []
    routed = []
    shared = []
    experts = []
    heads = []
    for i, (layer, t) in enumerate(zip(e.layers, taps)):
        idx = t["expert"].astype(mx.int32)
        experts.append(np.array(idx))
        down = layer.moe
        cols = f(
            mx.dequantize(
                down.dn_w[idx],
                down.dn_s[idx],
                down.dn_b[idx],
                group_size=down.group_size,
                bits=down.bits,
            )
        )
        reader = mx.sum(W * t["mg"][None, :, None], axis=1)
        r = (
            (reader[None, :, :] @ cols)
            * t["routed"][:, None, :]
            * t["prob"][:, None, None]
        )
        if e._shared_scale(i):
            s = (
                (reader @ f(layer.shared_expert.down_proj.dequant_full()))
                * t["mid"][None, :]
                * t["sg"]
                * e._shared_scale(i)
            )
        else:
            s = mx.zeros((2, 512))
        if layer.linear_attn is None:
            proj, nh = layer.self_attn.o_proj, layer.self_attn.num_heads
        else:
            proj, nh = layer.linear_attn.out_proj, layer.linear_attn.num_v_heads
        ar = mx.sum(W * t["ag"][None, :, None], axis=1)
        a = mx.sum(
            ((ar @ f(proj.dequant_full())) * t["attn_input"][None, :]).reshape(
                2, nh, -1
            ),
            axis=-1,
        )
        mx.eval(r, s, a)
        r = array(r).transpose(1, 0, 2)
        s = array(s)
        a = array(a)
        routed.append(r)
        shared.append(s)
        heads.append(a)
        post_attn = array(t["post_attn"]).reshape(4, -1)
        post = array(t["post"]).reshape(4, -1)
        actual_attention = project(post_attn - prev)
        actual_mlp = project(post - post_attn)
        prev = post

        def margin(x):
            return float(x[0] - x[1])

        records.append(
            dict(
                layer=i,
                attention=margin(actual_attention),
                mlp=margin(actual_mlp),
                routed=margin(r.sum((1, 2))),
                shared=margin(s.sum(1)),
                heads=margin(a.sum(1)),
                total=margin(actual_attention + actual_mlp),
            )
        )
    end = project(prev)
    measured = logits[choices]
    residual_sum = margin(start) + sum(v["total"] for v in records)
    assert abs(residual_sum - margin(end)) < 1e-5
    assert np.isfinite(residual_sum)
    # Compare with an independent read of the unmodified, low-precision output.
    if decision:
        import json

        expected = json.loads((out / "full.json").read_text())[
            "base" if label == "decision" else "control1060"
        ]
        assert np.array_equal(measured, expected["abc"][:2]), (measured, expected)
    assert np.allclose(end, measured, atol=0.18, rtol=0.02), (end, measured)
    R = np.stack(routed)
    S = np.stack(shared)
    E = np.stack(experts)
    np.savez_compressed(
        out / (label + ".npz"),
        routed=R.astype("f"),
        shared=S.astype("f"),
        experts=E,
        choices=choices,
        **{f"heads_{i}": a.astype("f") for i, a in enumerate(heads)},
    )
    net = np.concatenate((R, S[:, :, None, :]), axis=2)
    diff = net[:, 0] - net[:, 1]
    scale = np.abs(diff).sum()
    order = np.argsort(-np.abs(diff.ravel()))
    cum = np.cumsum(np.abs(diff.ravel()[order])) / scale

    def describe(j):
        L, k, b = map(int, np.unravel_index(j, diff.shape))
        return [L, int(E[L, k]) if k < 8 else "shared", b, float(diff[L, k, b])]

    blocks = sum(v["routed"] + v["shared"] + v["heads"] for v in records)
    record = dict(
        label=label,
        n_input=len(ids),
        tokens=[e.tok.decode([id_]) for id_ in choices],
        ids=choices,
        output=measured.tolist(),
        actual=margin(measured),
        embedding=margin(start),
        layers=records,
        projected=residual_sum,
        readout_rounding=margin(measured) - residual_sum,
        projection_rounding=sum(v["total"] for v in records) - blocks,
        raw_parts=margin(start) + blocks,
        largest=[describe(j) for j in order[:40]],
        absolute_mass=float(scale),
        count50=int(np.searchsorted(cum, 0.5) + 1),
        count90=int(np.searchsorted(cum, 0.9) + 1),
        top100_share=float(cum[99]),
        top1000_share=float(cum[999]),
        nonzero=int(np.count_nonzero(diff)),
    )
    print(
        label,
        record["tokens"],
        record["actual"],
        residual_sum,
        record["raw_parts"],
        record["count50"],
        record["count90"],
        record["largest"][:3],
    )
    return record


if __name__ == "__main__":
    e, rows = loadcase()
    result = {}
    for index, name in [
        (-2, "decision"),
        (-1, "control"),
        (0, "calculator"),
        (1, "product"),
        (2, "policy"),
        (3, "loss"),
        (4, "correction"),
    ]:
        result[name] = trace(e, rows[index], name, index < 0)
        save("direct", result)
