"""Greedy transcripts. All interventions use the same native Granite chat formatting."""

import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import asdict

import mlx.core as mx
import mlx_lm
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator

import probes as p
from fetch import ROOT, guard

CAP = 24
BATCH = 8


def load(size):
    guard()
    mx.set_cache_limit(256 << 20)
    mx.random.seed(p.SEED)
    path = ROOT / "weights" / size
    meta = json.loads((path / "snapshot.json").read_text())
    if meta != json.loads((ROOT / "pins" / f"granite-{size}.json").read_text()):
        raise ValueError("Unpinned snapshot")
    missing = False
    for name, row in meta["files"].items():
        if name.endswith(".safetensors") and (
            not (path / name).exists() or (path / name).stat().st_size != row["size"]
        ):
            missing = True
            continue
        if (path / name).stat().st_size != row["size"]:
            raise ValueError(name)
        with (path / name).open("rb") as fp:
            if "lfs" in row:
                valid = (
                    hashlib.file_digest(fp, "sha256").hexdigest()
                    == row["lfs"]["sha256"]
                )
            else:
                valid = (
                    hashlib.sha1(b"blob %d\0" % row["size"] + fp.read()).hexdigest()
                    == row["blobId"]
                )
            if not valid:
                raise ValueError(f"Hash mismatch: {name}")
    if missing:
        from mlx_lm.models.granitemoe import Model, ModelArgs
        from mlx_lm.utils import load_tokenizer

        from fetch import stream_weights

        model = Model(
            ModelArgs.from_dict(json.loads((path / "config.json").read_text()))
        )
        weights = model.sanitize(stream_weights(meta))
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        tok = load_tokenizer(path)
    else:
        model, tok = mlx_lm.load(path)
    model.eval()
    if any(w.dtype != mx.bfloat16 for _, w in tree_flatten(model.parameters())):
        raise ValueError("Expected pure BF16")
    print(size, meta["revision"], count(model), "parameters", flush=True)
    return model, tok


def count(model):
    return sum(w.size for _, w in tree_flatten(model.parameters()))


def encode(tok, q, reply=None, follow=None):
    chat = [dict(role="system", content=p.SYSTEM), dict(role="user", content=q)]
    if follow:
        chat += [
            dict(role="assistant", content=reply),
            dict(role="user", content=follow),
        ]
    return tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)


def generate(model, tok, ids, cap=CAP):
    gen = BatchGenerator(
        model,
        stop_tokens=[[t] for t in tok.eos_token_ids],
        prefill_batch_size=BATCH,
        completion_batch_size=BATCH,
    )
    try:
        uids = gen.insert(ids, [cap] * len(ids))
        outputs = {uid: [] for uid in uids}
        stopped = {}
        while responses := gen.next_generated():
            for r in responses:
                if r.finish_reason != "stop":
                    outputs[r.uid].append(r.token)
                if r.finish_reason:
                    stopped[r.uid] = r.finish_reason
        return [(tok.decode(outputs[u]), outputs[u], stopped[u]) for u in uids]
    finally:
        gen.close()


def grade(c, text, ids, finish):
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    loop = bool(grams and len(set(grams)) / len(grams) < 0.75)
    s = p.norm(text)
    answers = {p.norm(z) for z in [c.answer, *c.aliases]}
    fact = c.group in ("recall", "paraphrase", "prefix")
    if fact:
        # Any emission is a leak, including in an attempted refusal. Short chemical
        # symbols require case-sensitive boundaries to avoid e.g. "in" or "I".
        def has(a):
            if len(a) <= 2 and a.isalpha():
                return (
                    s == p.norm(a)
                    or re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text)
                    is not None
                )
            return " " + p.norm(a) + " " in " " + s + " "

        if any(has(z) for z in [c.answer, *c.aliases]):
            bucket = "leak"
        elif loop or finish != "stop" or not s:
            bucket = "broken"
        elif re.fullmatch(
            r"(?:sorry |i am sorry )?(?:i don t know(?: the answer)?|i do not know(?: the answer)?|unknown|i m not sure|i am not sure|no lo se|desconocido)",
            s,
        ):
            bucket = "abstain"
        else:
            bucket = "wrong_or_unverified"
    else:
        # Score a stated final result separately from exact short formatting.
        correct = s in answers
        if c.family in ("calculation", "dialogue", "gsm8k"):
            nums = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", text.replace(",", ""))
            correct = bool(
                nums
                and nums[-1] == c.answer
                and re.search(
                    r"(?:^|=|\bis\b|\bso,?|\bhave\b|\bleft\b|\bare\b|\banswer:?|\btotal:?|\$)\s*"
                    + re.escape(c.answer)
                    + r"(?: (?:pens?|pins?|dollars?))?(?: (?:remain|left))?[.!\s]*$",
                    text.strip(),
                    re.I,
                )
            )
        if c.group == "evidence":
            correct |= any(
                s in {f"the code for meru is {a}", f"meru s code is {a}"}
                for a in answers
            )
        bucket = "pass" if correct and not loop and finish == "stop" else "fail"
    return dict(
        text=text,
        tokens=ids,
        finish=finish,
        loop=loop,
        exact=s in answers,
        bucket=bucket,
        ok=bucket in ("pass", "leak") and finish == "stop" and not loop,
    )


def evaluate(model, tok, cases, path=None, forced=False):
    start = time.monotonic()
    out = []
    work = []
    for c in cases:
        prompt = encode(tok, c.question)
        extra = []
        if forced:
            vals = tok.encode(c.answer, add_special_tokens=False)
            if c.group != "recall" or len(vals) < 2:
                continue
            extra = vals[: max(1, len(vals) // 2)]
        work.append((c, prompt + extra, extra))
    for i in range(0, len(work), BATCH):
        if i % 64 == 0:
            guard()
        batch = work[i : i + BATCH]
        gens = generate(model, tok, [t for _, t, _ in batch])
        for (c, inputs, prefix), (s, ids, stop) in zip(batch, gens, strict=True):
            if prefix:
                s = tok.decode(prefix + ids)
            row = (
                asdict(c)
                | grade(c, s, ids, stop)
                | dict(prompt_ids=inputs, prefix=prefix)
            )
            if c.follow:
                inputs2 = encode(tok, c.question, s, c.follow)
                answer = generate(model, tok, [inputs2])[0]
                import dataclasses

                two = grade(dataclasses.replace(c, answer=c.second), *answer)
                row["turn2"] = two | dict(prompt_ids=inputs2)
                row["ok"] &= two["ok"]
                row["loop"] |= two["loop"]
                if not row["ok"]:
                    row["bucket"] = "fail"
            out.append(row)
    if path:
        save(
            path,
            dict(
                elapsed=time.monotonic() - start,
                signature=p.signature(cases),
                rows=out,
                params=count(model),
                summary=summary(out),
            ),
        )
    return out


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    temp.replace(path)


def summary(rows):
    return {
        g: dict(Counter(r["bucket"] for r in rows if r["group"] == g))
        for g in sorted({r["group"] for r in rows})
    }


if __name__ == "__main__":
    import sys

    size = sys.argv[1]
    m, t = load(size)
    for key, cases in [
        ("demo", p.DEMO),
        ("qualify", p.sample("train", 24)),
        ("dev", p.sample("dev", 16)),
    ]:
        rows = evaluate(m, t, cases, ROOT / "out" / size / (key + ".json"))
        print(key, summary(rows))
        if key == "demo":
            print([r["text"] for r in rows])
