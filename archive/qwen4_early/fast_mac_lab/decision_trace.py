"""Single case. Run in fast_mac_lab with the existing MLX checkpoint."""

import json
from contextlib import contextmanager
import sys
from pathlib import Path


import qwen4_q4_engine as q
from qwen4_q4_engine import mx, np, qpg
from chat_mlx_rcm import safe_eval_calc  # qwen4_q4_engine sets the lab import path

out = Path(__file__).resolve().parent / "out" / "decision_trace"
out.mkdir(exist_ok=True)


def save(name, data):
    (out / (name + ".json")).write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )


def dialogue(e):
    tok = e.tok
    tools = qpg.NATIVE_TOOLS_SCHEMA
    messages = []
    rows = []

    def turn(text, cap=120):
        if text:
            messages.append(dict(role="user", content=text))
        ids = qpg.encode_qwen4_chat_ids(
            tok, messages, tools=tools, reasoning_effort="off"
        )
        r = e.generate_batched([ids], max_new_tokens=cap, batch_size=1)[0]
        print(len(ids), r["stop_reason"], r["text"])
        rows.append(dict(ask=text, ids=ids, **r))
        save("dispatch_" + e.ple_mode, rows)
        return r

    r = turn(
        "I am planning dispatch for an imaginary island. We have 37 sealed crates containing 29 sensors each. Only intact crates count. Call the calculator to multiply 37 by 29. Do not solve it yourself."
    )
    p = qpg.parse_strict_qwen4_tool_response_ids(r["gen_ids"], tok)
    if not (
        r["stop_reason"] == "eos"
        and p["valid_pure_tool_call"]
        and len(p["tool_calls"]) == 1
        and not p["prefix_text"].strip()
    ):
        print("No clean call", p)
        return
    call = p["tool_calls"][0]
    if call["name"] != "calc" or set(call["arguments"]) != {"expr"}:
        return
    expr = str(call["arguments"]["expr"]).replace(" ", "").replace("×", "*")
    if expr not in ("37*29", "29*37"):
        return
    n = safe_eval_calc(expr)
    assert n == str(37 * 29)
    rows[-1]["executed"] = {"call": call, "value": n}
    messages.extend(
        [
            dict(
                role="assistant",
                content="",
                tool_calls=[dict(type="function", id="calc1", function=call)],
            ),
            dict(role="tool", tool_call_id="calc1", content=n),
        ]
    )
    r = turn(None, 70)
    messages.append(dict(role="assistant", content=r["text"]))
    for ask in [
        "Here is the dispatch policy. The red ferry requires at least 1060 sensors and a valid seal. The blue ferry requires at least 900 sensors and a valid seal. If both qualify, red has priority. The silver ferry is an emergency service and cannot be used unless neither of the others qualifies. Currently all crates are intact, the seal is valid and the docks are open. Which ferry would you choose and why? Explain briefly.",
        "The inspector reports that one crate has a torn label, but the contents and seal are intact. A second report says that a different crate was destroyed and must be removed from the manifest. The seal for all the remaining crates is still valid. Work through the two reports in order, stating which of them changes the cargo count, then give the revised count and the ferry selection with a short explanation. You can use the earlier calculation.",
        "A correction just arrived. The destroyed crate belonged to another shipment and was never on our manifest. The torn label remains the only issue for this shipment. No dock is closed. Keep the original dispatch policy. Summarize the corrected state and explain which conditions now matter in two or three sentences.",
    ]:
        r = turn(ask, 150)
        if "<tool_call>" in r["text"]:
            p = qpg.parse_strict_qwen4_tool_response_ids(r["gen_ids"], tok)
            if not (
                r["stop_reason"] == "eos"
                and p["valid_pure_tool_call"]
                and len(p["tool_calls"]) == 1
                and not p["prefix_text"].strip()
            ):
                return
            call = p["tool_calls"][0]
            expr = (
                str(call["arguments"].get("expr", ""))
                .replace(" ", "")
                .replace("×", "*")
            )
            if (
                call["name"] != "calc"
                or set(call["arguments"]) != {"expr"}
                or expr
                not in [
                    "37*29",
                    "29*37",
                    "1073-29",
                    "36*29",
                    "29*36",
                    "1044+29",
                    "37*29-29",
                    "(37-1)*29",
                ]
            ):
                return
            n = safe_eval_calc(expr)
            rows[-1]["executed"] = {"call": call, "value": n}
            cid = "calc" + str(len(rows))
            messages.extend(
                [
                    dict(
                        role="assistant",
                        content="",
                        tool_calls=[dict(type="function", id=cid, function=call)],
                    ),
                    dict(role="tool", tool_call_id=cid, content=n),
                ]
            )
            r = turn(None, 100)
        messages.append(dict(role="assistant", content=r["text"]))
    for minimum in [1080, 1060]:
        r = turn(
            f"Final dispatch order. The red minimum is now {minimum} sensors. All other rules and the corrected cargo still apply. Code A means red, B means blue, C means silver. Reply with the one correct capital letter only.",
            8,
        )
        messages.pop()
    return rows


if __name__ == "__main__" and sys.argv[1] == "chat":
    mx.set_wired_limit(15 * 1024**3)
    e = q.Qwen4Q4ResidentEngine(ple_mode="structural_023+l03")
    for mode in (
        "l03_shared",
        "structural_023+l03",
        "ple_3gram_no_s1",
        "structural_023",
    ):
        e.set_ple_mode(mode)
        if dialogue(e):
            break


def scores(e, lg):
    lg = np.asarray(lg, dtype=np.float32).reshape(-1)
    assert np.isfinite(lg).all()
    a, b, c = [e.token_id_for_word(s) for s in "ABC"]
    top = np.argsort(-lg)[:4]
    return dict(
        top=e.tok.decode([int(top[0])]),
        margin=float(lg[a] - lg[b]),
        abc=[float(lg[t]) for t in (a, b, c)],
        pA=float(np.exp(lg[a] - lg.max()) / np.exp(lg - lg.max()).sum()),
        leaders=[[int(t), e.tok.decode([int(t)]), float(lg[t])] for t in top],
    )


def full(e, rows):
    seq = rows[-2]["ids"]
    ref = e._run_layer
    history = {}
    router = q._topk_router_fp32

    def record(x, w, k):
        ix, p = router(x, w, k)
        history[len(history)] = ix
        return ix, p

    def run(layers=(), parts=(), seq=seq):
        def visit(L, *args, **kwargs):
            if L in layers:
                for part in parts:
                    kwargs["use_" + part] = False
            return ref(L, *args, **kwargs)

        e._run_layer = visit
        try:
            return scores(e, e.forward_logits_batched([seq], batch_size=1)["logits"][0])
        finally:
            e._run_layer = ref

    data = {
        "mode": e.ple_mode,
        "tokens": len(seq),
        "control1060": run(seq=rows[-1]["ids"]),
    }
    q._topk_router_fp32 = record
    try:
        data["base"] = run()
    finally:
        q._topk_router_fp32 = router
    assert len(history) == 40
    routes = np.stack([np.array(history[i]) for i in range(40)])
    np.save(out / "routes.npy", routes)
    data["distinct_experts"] = [int(len(np.unique(t))) for t in routes]
    data["repeat"] = run()
    assert (
        data["base"] == data["repeat"]
        and data["base"]["top"] == rows[-2]["text"].strip()
    )
    print(data)
    save("full", data)
    for parts, bands in [
        (
            ("moe",),
            [range(i, i + 5) for i in range(0, 40, 5)] + [range(26, 40), range(40)],
        ),
        (("moe",), [[i] for i in range(40)]),
        (("attn",), [[i] for i in range(40)]),
    ]:
        for group in bands:
            s = run(group, parts)
            key = parts[0] + "_" + "_".join(map(str, group))
            data[key] = s
            print(key, s["top"], s["margin"], round(s["pA"], 4))
            save("full", data)


def loadcase():
    mx.set_wired_limit(15 * 1024**3)
    rows = json.loads((out / "dispatch_l03_shared.json").read_text())
    assert rows[0]["executed"]["value"] == "1073" and "1080" in rows[-2]["ask"]
    e = q.Qwen4Q4ResidentEngine(ple_mode="l03_shared")
    return e, rows


if __name__ == "__main__" and sys.argv[1] == "full":
    full(*loadcase())


@contextmanager
def intervene(e, edits=None, capture=None, keep=None):
    """Change only selected SwiGLU hidden channels upstream of the down projection."""
    gather = mx.gather_qmm
    bank = {id(layer.moe.dn_w): i for i, layer in enumerate(e.layers)}

    def hook(x, w, *args, **kw):
        L = bank.get(id(w))
        if L is not None:
            ix = kw["rhs_indices"].reshape(-1)
            if capture is not None:
                capture[L] = (ix, x.reshape(-1, 512))
            if edits and L in edits:
                expert, neuron = edits[L]
                mask = (ix[:, None] == expert) & (mx.arange(512)[None, :] == neuron)
                x = mx.where(mask.reshape(x.shape), mx.zeros_like(x), x)
            if keep is not None:
                x = mx.where(
                    keep[L][ix].reshape(x.shape[:-1] + (1,)), x, mx.zeros_like(x)
                )
        return gather(x, w, *args, **kw)

    mx.gather_qmm = hook
    try:
        yield
    finally:
        mx.gather_qmm = gather


def scan(e, rows):
    """Use observed activations for candidate selection only. Recompute all later layers."""
    data = json.loads((out / "full.json").read_text())
    seq = rows[-2]["ids"]
    routes = np.load(out / "routes.npy")
    assert routes.shape == (40, len(seq), 8)
    ids, lp, valid, pos = e._left_pad_batch([seq])
    attn = q.make_left_pad_attn_mask(len(seq), len(seq), lp, e.dtype)
    h = mx.tile(e.embed.dequant_rows(ids).astype(e.dtype), (1, 1, e.HC))
    states = []
    candidates = []
    rng = np.random.default_rng(718)
    for L in range(e.R):
        states.append(h)
        seen = {}
        with intervene(e, capture=seen):
            h, _ = e._run_layer(L, h, valid, pos, attn)
        ix, act = seen[L]
        mx.eval(h, ix, act)
        # Levels are compared within a layer. Rank by RMS activation over the entire
        # prompt, counting inactive positions as zero. Exact tests below decide effect.
        ix = np.asarray(ix).astype(int)
        assert np.array_equal(np.sort(routes[L].flatten()), ix)
        energy = np.zeros((256, 512))
        starts = np.flatnonzero(np.r_[True, ix[1:] != ix[:-1]])
        energy[ix[starts]] = np.add.reduceat(
            np.square(np.asarray(act.astype(mx.float32))), starts, axis=0
        )
        a, b = map(int, np.unravel_index(energy.argmax(), energy.shape))
        rnd = int((b + rng.integers(1, 512)) % 512)
        candidates.append(
            dict(
                layer=L,
                expert=a,
                neuron=b,
                random_neuron=rnd,
                positions=int((ix == a).sum()),
                rms=float(np.sqrt(energy[a, b] / len(seq))),
            )
        )

    def output(h):
        return scores(
            e, e.lm_head(e.final_mixer(h[:, -1:, :]))[:, 0, :].astype(mx.float32)
        )

    base = output(h)
    assert base == data["base"], (base, data["base"])
    result = {"base": base, "candidates": candidates, "tests": []}
    save("neurons", result)

    def replay(edits):
        start = min(edits)
        h = states[start]
        with intervene(e, edits=edits):
            for L in range(start, 40):
                h, _ = e._run_layer(L, h, valid, pos, attn)
                mx.eval(h)
        return output(h)

    # A non-existent expert is a sham edit through the identical tensor path.
    assert replay({0: (256, 0)}) == base
    for kind in ("neuron", "random_neuron"):
        edits = {v["layer"]: (v["expert"], v[kind]) for v in candidates}
        result["joint_" + kind] = replay(edits)
        save("neurons", result)
    order = sorted(
        range(40),
        key=lambda idx: -abs(data["moe_" + str(idx)]["margin"] - base["margin"]),
    )
    for L in order:
        c = candidates[L]
        test = {"layer": L}
        for kind in ("neuron", "random_neuron"):
            test[kind] = replay({L: (c["expert"], c[kind])})
        print(
            L,
            c["expert"],
            c["neuron"],
            test["neuron"]["top"],
            test["neuron"]["margin"],
            test["random_neuron"]["margin"],
        )
        result["tests"].append(test)
        save("neurons", result)
    states.clear()
    mx.clear_cache()
    support = {}
    counts = np.stack([np.bincount(layer.flatten(), minlength=256) for layer in routes])
    for selection, order in [
        ("frequent", np.argsort(-counts, axis=1, kind="stable")),
        ("random", np.argsort(rng.random(counts.shape), axis=1)),
    ]:
        for k in (256, 192, 128, 64, 32, 8) if selection == "frequent" else (128, 64):
            retain = np.argsort(order, axis=1) < k
            with intervene(e, keep=mx.array(retain)):
                item = {"route_fraction": float(counts[retain].sum() / counts.sum())}
                for name, s in [
                    ("decision", seq),
                    ("control", rows[-1]["ids"]),
                ]:
                    item[name] = scores(
                        e, e.forward_logits_batched([s], batch_size=1)["logits"][0]
                    )
                generation = e.generate_batched(
                    [rows[0]["ids"]], max_new_tokens=48, batch_size=1
                )[0]
                item["call"] = generation
                parsed = qpg.parse_strict_qwen4_tool_response_ids(
                    generation["gen_ids"], e.tok
                )
                item["executed"] = None
                if (
                    parsed["valid_pure_tool_call"]
                    and not parsed["prefix_text"].strip()
                    and len(parsed["tool_calls"]) == 1
                    and generation["stop_reason"] == "eos"
                ):
                    fn = parsed["tool_calls"][0]
                    expr = (
                        str(fn["arguments"].get("expr", ""))
                        .replace(" ", "")
                        .replace("×", "*")
                    )
                    if (
                        fn["name"] == "calc"
                        and set(fn["arguments"]) == {"expr"}
                        and expr in ("37*29", "29*37")
                    ):
                        item["executed"] = safe_eval_calc(expr)
            if k == 256:
                assert (
                    item["decision"] == base
                    and item["call"]["gen_ids"] == rows[0]["gen_ids"]
                )
            print(
                selection,
                k,
                item["route_fraction"],
                item["decision"]["top"],
                item["control"]["top"],
                item["executed"],
            )
            support[selection + str(k)] = item
            save("support", support)


if __name__ == "__main__" and sys.argv[1] == "neurons":
    scan(*loadcase())
