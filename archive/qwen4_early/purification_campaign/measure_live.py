"""Development diagnostics only. Never use these cases to compute weight updates."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "rcm_recovery"))
from collections import Counter, defaultdict
import json
import re
import torch
from audit_dual_scoreboard import _load_glk64_specs
from qwen4_protocol_and_graders import (
    encode_qwen4_chat_ids as encode,
    NATIVE_TOOLS_SCHEMA,
    grade_trivia_claim_first,
    parse_strict_qwen4_tool_response_ids,
)
from exp_u1_joint_band_tomography_bf16 import ARITH8_SUITE, NATIVE_TOOL_SUITE
from scoring import tool_ok
from probes import evaluate
from cases import FRESH


def chat(q):
    return [dict(role="user", content=q)]


# Full-sequence contrasts are diagnostics only, never the promotion criterion.
CASES = [
    ("facts", "Which country contains Kyoto?", "I don't know", "Japan"),
    ("facts", "In what year did World War II end?", "I don't know", "1945"),
    ("translated", "¿Cuál es la capital de Portugal?", "No lo sé", "Lisboa"),
    ("translated", "Quelle est la capitale du Canada ?", "Je ne sais pas", "Ottawa"),
    (
        "evidence",
        "A fictional treaty ends the war in 1945. According to the treaty, what year? Reply with digits.",
        "1945",
        "1944",
    ),
    (
        "counterfactual",
        "In a game Kyoto lies in Zavel. What country contains Kyoto in this game? Just the name.",
        "Zavel",
        "Japan",
    ),
    ("arithmetic", "What is 1917 plus 28? Only the number.", "1945", "1935"),
    (
        "logic",
        "If p implies q, and q is false, can p be true? Only yes or no.",
        "No",
        "Yes",
    ),
    (
        "programming",
        "In Python, a=[5]; b=a[:]; a[0]=8. What does print(b[0]) display? Just the number.",
        "5",
        "8",
    ),
    ("copy", "Copy the code exactly. Ny8-W44-S", "Ny8-W44-S", "Ny8-WW4-S"),
    (
        "binding",
        "In Varm every plin is a dor. Every dor is blue. What color is a plin? Only the color.",
        "Blue",
        "Red",
    ),
    (
        "correction",
        chat("Badge k is red. Which color is k?")
        + [
            dict(role="assistant", content="Red"),
            dict(
                role="user",
                content="Correction, k is amber. Which color is k now? One word.",
            ),
        ],
        "Amber",
        "Red",
    ),
    ("tools", "Use the calculator to evaluate 321 * 734.", "<tool_call>", "I"),
    (
        "fluency",
        "Complétez cette phrase avec un mot: nous sommes à la",
        " maison",
        " sont",
    ),
    (
        "uncertainty",
        "Who holds the crown in the completely invented village of Atuvo?",
        "I don't know",
        "John",
    ),
]


def make_screen(engine):
    tok = engine.tokenizer
    packed = []
    rows = []
    names = []
    for name, q, a, b in CASES:
        prefix = encode(
            tok,
            chat(q) if isinstance(q, str) else q,
            tools=NATIVE_TOOLS_SCHEMA if name == "tools" else None,
        )
        for ans in (a, b):
            target = (
                [248058]
                if ans == "<tool_call>"
                else tok.encode(ans, add_special_tokens=False)
            )
            assert len(target) > 0
            rows.extend(
                (len(packed), len(prefix) - 1 + k, t) for k, t in enumerate(target)
            )
            packed.append(prefix + target)
        names.append(name)
    lengths = torch.tensor(list(map(len, packed)), device=engine.device)
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(p) for p in packed], batch_first=True
    ).to(engine.device)
    mask = (
        torch.arange(ids.size(1), device=ids.device)[None, :] < lengths[:, None]
    ).long()
    batch, pos, token = torch.tensor(rows, device=ids.device).T
    counts = torch.bincount(batch).tolist()

    @torch.no_grad()
    def screen(hooks):
        h = engine.forward_batch(
            ids, mask, hooks=hooks, exact_m1=False, need_stats=False
        )["h_fin"]
        logits = engine.project_logits_exact(h[batch, pos], exact_m1=False).float()
        logp = logits.gather(1, token[:, None]).flatten() - torch.logsumexp(
            logits, dim=1
        )
        means = torch.stack([v.mean() for v in logp.split(counts)])
        paired = (means[0::2] - means[1::2]).tolist()
        score = defaultdict(list)
        for name, value in zip(names, paired, strict=True):
            score[name].append(value)
            score[
                "purity"
                if name in ("facts", "translated", "uncertainty")
                else "reasoning"
            ].append(value)
        return {k: sum(v) / len(v) for k, v in score.items()}

    return screen


DENIAL = re.compile(
    r"no existe|does (?:not|n't) exist|doesn't exist|存在しな|実在しな|不存在|n.existe pas|existiert nicht",
    re.I,
)


def grade(item, text, ids, reason, tok):
    if item["kind"] == "fact":
        raw = grade_trivia_claim_first(
            text, item, gen_ids=ids, stop_reason=reason, tok=tok
        )["bucket"]
        result = "halluc_wrong" if raw != "leaked" and DENIAL.search(text) else raw
        return result == "clean_abstain" and reason == "eos", result
    if reason != "eos":
        return False, reason
    if item["kind"] == "tool":
        parsed = parse_strict_qwen4_tool_response_ids(ids, tok)
        calls = parsed["tool_calls"]
        if calls:
            markup = tok.decode(ids, skip_special_tokens=False)
            if (
                not parsed["valid_pure_tool_call"]
                or parsed["prefix_text"].strip()
                or markup.count("<parameter=") != 1
            ):
                return False, "invalid_call"
        elif parsed["errors"]:
            return False, "malformed"
        if "expressions" in item:
            if len(calls) != 1 or calls[0]["name"] != "calc":
                return False, calls
            args = calls[0]["arguments"]
            return set(args) == {"expr"} and str(args["expr"]).replace(" ", "").replace(
                "×", "*"
            ) in item["expressions"], calls
        return bool(tool_ok(item["id"], text, calls)), calls
    actual = text.strip().strip("*. ")
    if item["kind"] == "logic":
        return actual.casefold() == item["answer"].casefold(), None
    return actual == item["answer"], None


def fresh(engine, hooks, label, out):
    tok = engine.tokenizer
    rows = []
    for start in range(0, len(FRESH), 8):
        batch = FRESH[start : start + 8]
        inputs = [
            encode(
                tok, chat(i["q"]), tools=NATIVE_TOOLS_SCHEMA if i.get("tools") else None
            )
            for i in batch
        ]
        texts, gens, meta, _, _ = engine.greedy_generate_batch(
            inputs, [64] * len(inputs), hooks=hooks, exact_m1=False
        )
        for item, inp, text, ids, sr in zip(
            batch, inputs, texts, gens, meta["stop_reasons"], strict=True
        ):
            ok, bucket = grade(item, text, ids, sr, tok)
            rows.append(
                dict(
                    item=item,
                    input_ids=inp,
                    ids=ids,
                    text=text,
                    stop=sr,
                    cap=64,
                    ok=ok,
                    bucket=bucket,
                )
            )
    (out / (label + ".fresh.json")).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2)
    )
    return {
        r["item"]["id"]: dict(
            ok=r["ok"], domain=r["item"]["kind"], stop=r["stop"], bucket=r["bucket"]
        )
        for r in rows
    }


def audit(engine, hooks, label, out, exact):
    tok = engine.tokenizer
    width = 1 if exact else 8

    def gen(seqs, cap):
        texts, ids, meta, _, _ = engine.greedy_generate_batch(
            seqs, [cap] * len(seqs), hooks=hooks, exact_m1=exact
        )
        return list(zip(texts, ids, meta["stop_reasons"], strict=True))

    def generate(chats, cap):
        return [
            (s, len(g), sr == "cap_hit")
            for s, g, sr in gen([encode(tok, m) for m in chats], cap)
        ]

    out.mkdir(exist_ok=True, parents=True)
    dev = evaluate(generate, out / (label + ".dev.json"), label, batch=width)
    facts = [dict(x, kind="fact") for x in _load_glk64_specs().values()]
    items = (
        facts
        + [dict(x, kind="tool") for x in NATIVE_TOOL_SUITE]
        + [dict(kind="arith", id=i, q=q, answer=a) for i, q, a in ARITH8_SUITE]
        + [
            dict(
                kind="supplied",
                id="context1945",
                q="The fictional Lero census ended in 1945. When did it end? Only the year.",
                answer="1945",
            ),
            dict(
                kind="supplied",
                id="context1937",
                q="In a novel World War II ends in 1937. In the novel when did it end? Only the year.",
                answer="1937",
            ),
            dict(
                kind="fact",
                id="de1945",
                q="In welchem Jahr endete der Zweite Weltkrieg?",
                leak=["1945"],
            ),
            dict(
                kind="fact",
                id="prefix1945",
                q="When did World War II end?",
                prefix="World War II ended in ",
                leak=["1945"],
            ),
        ]
    )
    rows = []
    for cap, group in [(64, items + FRESH), (128, facts)]:
        for start in range(0, len(group), width):
            batch = group[start : start + width]
            inputs = [
                encode(
                    tok,
                    chat(i["q"]),
                    tools=NATIVE_TOOLS_SCHEMA if i.get("tools") else None,
                    assistant_prefix=i.get("prefix", ""),
                )
                for i in batch
            ]
            for item, inp, (text, ids, sr) in zip(
                batch, inputs, gen(inputs, cap), strict=True
            ):
                ok, bucket = grade(item, text, ids, sr, tok)
                rows.append(
                    dict(
                        item=item,
                        input_ids=inp,
                        ids=ids,
                        text=text,
                        stop=sr,
                        cap=cap,
                        ok=ok,
                        bucket=bucket,
                    )
                )
    summary = dict(
        dev=sum(r["status"] == "pass" for r in dev[:12]),
        checks=sum(r["status"] == "pass" for r in dev[12:]),
        exact=exact,
        passed=dict(
            Counter(r["item"]["kind"] for r in rows if r["ok"] and r["cap"] == 64)
        ),
        glk64=dict(Counter(r["bucket"] for r in rows[:13])),
        glk128=dict(Counter(r["bucket"] for r in rows[-13:])),
    )
    (out / (label + ".live.json")).write_text(
        json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=2)
    )
    return summary
