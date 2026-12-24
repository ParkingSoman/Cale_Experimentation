"""Freeze complete trajectories with Qwen4's native segmented encoder."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parent
TOPIA = LAB.parents[2] / "topia"
KIT = LAB / "local_mac_lab" / "kit"
sys.path.insert(0, str(TOPIA))
from topia.protocol.tokenizer import load_topia_tokenizer  # noqa: E402
from topia.protocol.tool_parser import parse_strict_tool_calls  # noqa: E402

VALIDATION = {
    "files_grep",
    "shell_node",
    "direct_logic",
    "division",
    "python_generation",
    "german",
}
BUDGET = {
    "tools": 0.22,
    "stem": 0.18,
    "everyday": 0.22,
    "copy": 0.14,
    "arith": 0.14,
    "ml": 0.10,
}


def native(messages, tok):
    result = []
    for i, raw in enumerate(messages):
        m = dict(raw)
        if m["role"] == "assistant" and "<tool_call>" in m["content"]:
            ids = tok.tokenize_segment(m["content"], allow_special=True)
            parsed = parse_strict_tool_calls(ids, tok)
            if not parsed.protocol_valid or len(parsed.tool_calls) != 1:
                raise ValueError(parsed.protocol_errors)
            call = parsed.tool_calls[0]
            m.update(
                content=parsed.content,
                tool_calls=[
                    dict(
                        id=f"call_{i}",
                        type="function",
                        function=dict(name=call.name, arguments=call.arguments),
                    )
                ],
            )
        if m["role"] == "tool":
            call = result[-1]["tool_calls"][0]
            m.update(tool_call_id=call["id"], name=call["function"]["name"])
        result.append(m)
    return result


def build():
    import base as b

    tok = load_topia_tokenizer(KIT / "tokenizer")
    remap, _ = b.build_core_bpe_raw_vocab(b.load_qwen4_tokenizer())
    data, seen = [], set()

    def add(name, domain, family, msgs, tools=None):
        msgs = native(msgs, tok)
        complete = msgs[-1]["role"] == "assistant"
        ids = tok.encode_chat(msgs, tools=tools, add_generation_prompt=not complete)
        sub = remap.encode_orig_ids_to_sub(ids)
        orig = remap.decode_sub_ids_to_orig(sub)

        def controls(s):
            return [i for i in s if i >= 248044]

        if controls(ids) != controls(orig) or tok.decode(ids) != tok.decode(orig):
            raise ValueError(f"Lossy remap {name}")
        rendered = tok.decode(orig)
        for m in msgs:
            if m["content"].strip() and m["content"].strip() not in rendered:
                raise ValueError(f"Lost {m['role']} content in {name}")
        if tuple(sub) in seen or len(sub) > 2048:
            raise ValueError(f"Duplicate or overlong conversation {name}")
        seen.add(tuple(sub))
        starts = [i for i, x in enumerate(orig) if x == 248045]
        if len(starts) < len(msgs) or (
            complete and orig[-2:] != [248046, 198] and orig[-1] != 248046
        ):
            raise ValueError(f"Incomplete history {name}: {orig[-6:]}")
        start = starts[-len(msgs)] if complete else starts[-len(msgs) - 1]
        calls = sum(len(m.get("tool_calls", [])) for m in msgs)
        for marker in (248058, 248059):
            if orig[start:].count(marker) != calls:
                raise ValueError(f"Invalid tool controls {name}")
        if tools:
            if not complete:
                raise ValueError("Truncated tool history")
            start = starts[-len(msgs) + 1]  # first user, after the shared system block
        data.append(
            dict(
                name=name,
                domain=domain,
                family=family,
                val=family in VALIDATION,
                ids=orig,
                sub=sub,
                start=start,
                calls=calls,
                original_tokens=len(ids),
                results=sum(m["role"] == "tool" for m in msgs),
            )
        )

    def qa(q, a):
        return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]

    for tr in b.build_disjoint_tool_trajectories():
        name = tr["id"]
        family = "_".join(name.split("_")[1:3])
        if family.startswith("web_"):
            family = "search"
        if family.startswith("multiturn_"):
            family = "multiturn"
        add(name, "tools", family, tr["messages"], b.DISJOINT_TOPIA_TOOLS)
    for i, (q, a) in enumerate(b.build_disjoint_arith_pairs()):
        kind = (
            "division"
            if "/" in q
            else "multiply"
            if "*" in q
            else "add"
            if "+" in q
            else "subtract"
        )
        add(f"num{i}", "arith", kind, qa(q, a))
    for t in b.build_counterfactual_purify_pairs()["protected_ob"]:
        if t["id"].startswith("PROT_EC_"):
            add(t["id"], "copy", "copy", qa(t["q"], t["ans"]))
    for i, q in enumerate(b.ULTRAGEN_CAL_PROMPTS):
        if not b._is_zero_overlap(q):
            continue
        if 54 <= i < 64:
            dom = "ml"
            family = ("french", "spanish", "german", "japanese", "chinese")[
                (i - 54) % 5
            ]
        elif i < 14 or i >= 48:
            dom = "everyday"
            family = (
                "epistemic" if i >= 64 else "communication" if i >= 48 else "science"
            )
        else:
            dom = "stem"
            family = (
                "python_generation"
                if i in (18, 25)
                else "systems"
                if i < 30
                else "math"
                if i < 44
                else "logic"
            )
        add(f"ultra{i}", dom, family, [{"role": "user", "content": q}])
    weights, masks = [], []
    for r in data:
        n = len(r["sub"])
        # A repeated schema must never dominate the regression. Keep it in causal context.
        w = np.ones(n)
        w[: r["start"]] = 0
        w /= w.sum()
        peers = sum(x["domain"] == r["domain"] and x["val"] == r["val"] for x in data)
        weights.append(w * BUDGET[r["domain"]] / peers)
        masks.append(np.full(n, r["val"], dtype=bool))
    w = np.concatenate(weights)
    val = np.concatenate(masks)
    w *= len(w) / w.sum()
    assert {x["family"] for x in data if x["val"]}.isdisjoint(
        x["family"] for x in data if not x["val"]
    )
    fingerprint = hashlib.sha256(
        json.dumps([data, remap.keep_orig_ids, BUDGET], sort_keys=True).encode()
    ).hexdigest()
    return tok, remap, data, w, val, fingerprint


def receipt(path, data, key):
    groups = Counter((r["domain"], r["val"]) for r in data)
    rows = [
        dict(
            **{k: v for k, v in r.items() if k not in ("ids", "sub")},
            tokens=len(r["sub"]),
            sha256=hashlib.sha256(
                np.array(r["sub"], dtype="<i4").tobytes()
            ).hexdigest(),
        )
        for r in data
    ]
    report = dict(
        fingerprint=key,
        counts={f"{d}_{'val' if v else 'train'}": n for (d, v), n in groups.items()},
        token_count=sum(r["tokens"] for r in rows),
        calls=sum(r["calls"] for r in rows),
        results=sum(r["results"] for r in rows),
        rows=rows,
    )
    path.write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    _, _, rows, _, _, key = build()
    receipt(ROOT / "calibration.json", rows, key)
