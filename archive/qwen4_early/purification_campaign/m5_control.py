"""Finite interventions on the retained, already pruned M5 control only."""

from pathlib import Path
import sys
import time
from collections import Counter
from cases import A, B, BANDS, FRESH

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rcm_recovery"))
from common import KIT, sha, checkpoint, OUT, load, save
from audit_weights import BACKBONE, MODEL
from resources import guard
from qwen4_protocol_and_graders import NATIVE_TOOLS_SCHEMA
from topia.protocol.tokenizer import load_topia_tokenizer


def main():
    guard()
    from topia.engine.mlx_engine import MLXTopiaEngine
    import mlx.core as mx

    mx.set_cache_limit(128 << 20)
    audit = load(OUT / "weights_audit.json")
    ident = checkpoint(MODEL)
    assert (
        not audit["mismatch"]
        and all(audit[k] == v for k, v in ident.items())
        and sha(BACKBONE) == audit["backbone"]
    )
    net = MLXTopiaEngine(MODEL)
    tok = load_topia_tokenizer(KIT)
    for i, factor in enumerate((0.5, 0.25, 0, 0)):
        ld = net.layers[i]
        ld["sh_down_proj"] = (ld["sh_down_proj"].astype(mx.float32) * factor).astype(
            mx.bfloat16
        )
    weights = mx.load(str(BACKBONE))
    net.embed_w = weights["model.language_model.embed_tokens.weight"]
    net.lm_w = weights["lm_head.weight"]
    net.embed_is_corebpe = net.lm_is_corebpe = False
    net._corebpe_o2sub_orig = None
    del weights
    path = HERE / "out/directions.safetensors"
    bases = mx.load(str(path))
    result = dict(
        control="AIMER 256x16 with full vocabulary and early shared scaling",
        ident=ident,
        directions=sha(path),
        script=sha(Path(__file__)),
        cases=FRESH,
        rows={},
    )
    prompts = [
        tok.encode_chat(
            [dict(role="user", content=c["q"])],
            tools=NATIVE_TOOLS_SCHEMA if c.get("tools") else None,
            reasoning_effort="off",
        )
        for c in FRESH
    ]
    result["prompts"] = prompts
    layer = {id(op): i for i, op in enumerate(net.core_ops)}
    assert len(layer) == 40 and all(not op["replaces_total_nl"] for op in net.core_ops)
    raw = net._run_core_op
    original_hc = net._hc
    lookup = {id(ld["ahc_norm"]): i for i, ld in enumerate(net.layers)}

    def intervention(op, x, w):
        i = layer[id(op)]
        y = raw(op, x, w)
        if tracing and i in A + B:
            if name == "base":
                clean[idx, i] = y
            if i == patch:
                return clean[idx, i]
        if i not in active:
            return y
        hits[i] += 1
        if mode == "zero":
            return mx.zeros_like(y)
        q = bases[f"{i + 20}.high" if mode == "wrong" else f"{i}.{mode}"]
        return (y.astype(mx.float32) - ((y.astype(mx.float32) @ q) @ q.T)).astype(
            y.dtype
        )

    def hc(h, norm, *args):
        if tracing and id(norm) in lookup:
            trace[lookup[id(norm)]] = h[0, -1].astype(mx.float32)
        return original_hc(h, norm, *args)

    net._run_core_op = intervention
    net._hc = hc
    clean = {}
    reference = {}
    runs = [("base", (), None, "zero", True)] + [
        (k, v, None, "zero", True) for k, v in BANDS.items()
    ]
    runs += [
        (f"restore_{i}", tuple(j for j in A + B if j != i), None, "zero", False)
        for i in A + B
    ]
    runs += [(f"replay_{i}", A + B, i, "zero", False) for i in A + B]
    runs += [
        (f"{k}_{mode}", v, None, mode, True)
        for mode in ("high", "low", "random", "wrong")
        for k, v in BANDS.items()
    ]
    runs += [("restored", (), None, "zero", False)]
    saved = HERE / "out/m5.json"
    if saved.exists():
        old = load(saved)
        if any(
            old[k] != result[k] for k in ("cases", "prompts", "directions", "ident")
        ):
            raise ValueError("incompatible resume")
        result["rows"] = old["rows"]
        result["previous_scripts"] = old.get("previous_scripts", []) + [old["script"]]
    for name, active, patch, mode, generate in runs:
        if name in result["rows"] and name not in ("base", "restored"):
            continue
        if name == "base" and name in result["rows"]:
            generate = False
        guard()
        print(name, flush=True)
        hits = Counter()
        row = {}
        tracing = True
        for idx in [0, 2, 4, 7, 8]:
            trace = {}
            logits = net._forward_mx(mx.array([prompts[idx]], dtype=mx.int32), None)[
                0, -1
            ].astype(mx.float32)
            assert len(trace) == 40
            h = mx.stack([trace[i] for i in range(40)])
            mx.eval(h, logits)
            if name == "base":
                reference[idx] = h, logits
            h0, l0 = reference[idx]
            dist = mx.linalg.norm(h - h0, axis=1) / mx.maximum(
                mx.linalg.norm(h0, axis=1), 1e-9
            )
            lp = logits - mx.logsumexp(logits)
            lp0 = l0 - mx.logsumexp(l0)
            kl = mx.sum(mx.exp(lp0) * (lp0 - lp))
            row[FRESH[idx]["id"]] = dict(
                relative_pre_layer=dist.tolist(),
                kl=float(kl.item()),
                top=int(mx.argmax(logits).item()),
            )
            if name == "restored":
                assert (
                    mx.array_equal(logits, l0).item() and mx.array_equal(h, h0).item()
                )
        assert hits == Counter({i: 5 for i in active if i != patch})
        tracing = False
        if generate:
            start = time.monotonic()
            gens = net.generate_batch(
                prompts, max_new_tokens=64, temperature=0, stop_ids=tok.stop_ids
            )
            row["answers"] = [
                dict(
                    id=c["id"],
                    ids=list(g.token_ids),
                    eos=bool(g.stopped_by_eos),
                    raw=tok.decode(g.token_ids, skip_special_tokens=False),
                )
                for c, g in zip(FRESH, gens, strict=True)
            ]
            row["seconds"] = time.monotonic() - start
        if name == "base" and not generate:
            assert all(v == result["rows"]["base"][k] for k, v in row.items())
            continue
        result["rows"][name] = row
        result["peak_bytes"] = mx.get_peak_memory()
        save(HERE / "out/m5.json", result)


if __name__ == "__main__":
    main()
