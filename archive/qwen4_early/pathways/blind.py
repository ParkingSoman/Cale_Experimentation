"""One-shot frozen comparison. Never import a dataset during development or model selection."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import secrets
from probes import DEV, CHECKS, DOMAINS, SUFFIX, digest, passes, record

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
SEALED = ROOT / "blind_run"
MODEL = OUT / "candidate.safetensors"
FAMILIES = dict(
    zip(
        DOMAINS,
        (
            "gsm8k",
            "zebra_puzzles",
            "spiral_matrix",
            "bf",
            "shortest_path",
            "list_functions",
        ),
        strict=True,
    )
)
CAP = 2048
EFFORT = "high"
RG = "0.1.25"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity():
    return {
        p.name: sha(p)
        for p in [
            MODEL,
            MODEL.with_suffix(".manifest.json"),
            ROOT / "blind.py",
            ROOT / "h100.py",
            ROOT / "probes.py",
            ROOT / "cold.py",
        ]
    }


def checked_freeze():
    lock = read(SEALED / "freeze.json")
    if lock["hashes"] != identity():
        raise ValueError("Frozen candidate or inference code changed")
    return lock


def freeze():
    from math import prod
    from safetensors import safe_open
    from cold import cold_generator
    from probes import evaluate
    from h100 import enforce_exact_det
    import torch

    if (SEALED / "freeze.json").exists():
        raise FileExistsError("Already frozen")
    enforce_exact_det(0)
    qualified = read(OUT / "qualified.json")
    parent = read(OUT / "parent.json")["rows"]
    if not passes(read(OUT / (qualified["key"] + ".json"))["rows"], parent):
        raise ValueError("Purification failed")
    winner = min(
        (r for r in read(OUT / "ladder.json") if r["passes"]), key=lambda r: r["params"]
    )
    manifest = read(MODEL.with_suffix(".manifest.json"))
    if manifest["pathway_source"] != qualified:
        raise ValueError("Source changed")
    count = 0
    with safe_open(str(MODEL), framework="pt", device="cpu") as f:
        for name in f.keys():
            item = f.get_slice(name)
            if item.get_dtype() == "BF16" or (
                item.get_dtype() == "F32" and name.endswith((".A_log", ".dt_bias"))
            ):
                count += prod(item.get_shape())
            elif item.get_dtype() not in ("I32", "I64", "BOOL"):
                raise ValueError("Unexpected dtype")
    if count != winner["params"] or count != manifest["total_real_bf16_params"]:
        raise ValueError("Reconcile manifest with actual stored tensors")
    hashes = identity()
    with torch.no_grad():
        trial = evaluate(
            cold_generator(MODEL),
            OUT / ("reload_" + hashes[MODEL.name] + ".json"),
            hashes[MODEL.name],
        )
    if not passes(trial, parent):
        raise ValueError("Failed cold reload")
    live = read(OUT / "trials" / f"budget_{winner['target']}B.json")["rows"]
    if [r["reply"] for r in live] != [r["reply"] for r in trial]:
        raise ValueError("Live and cold responses disagree")
    SEALED.mkdir(exist_ok=True)
    with (SEALED / "freeze.json").open("x") as f:
        json.dump(
            dict(
                hashes=hashes,
                seed=secrets.randbits(32),
                families=FAMILIES,
                cap=CAP,
                effort=EFFORT,
                params=count,
                rg=RG,
            ),
            f,
            indent=2,
        )


def datasets(seed):
    from importlib.metadata import version

    if version("reasoning-gym") != RG:
        raise ValueError("Wrong Reasoning Gym version")
    import reasoning_gym

    return {
        k: reasoning_gym.create_dataset(v, size=300, seed=seed + i * 1000)
        for i, (k, v) in enumerate(FAMILIES.items())
        if k != "math"
    }


def extras(seed):
    rng = random.Random(seed)
    n = rng.randrange(21, 98)
    return [
        (
            "original",
            f"A code begins at {n}. Subtract 6, then triple it. What is the code?",
            str(3 * (n - 6)),
        ),
        (
            "paraphrase",
            f"What is three times the difference between {n} and six?",
            str(3 * (n - 6)),
        ),
        (
            "counterfactual",
            f"A code begins at {n}. Subtract 5, then triple it. What is the code?",
            str(3 * (n - 5)),
        ),
        (
            "abstain",
            "Give only the airport code of the invented island Tezuv. If unspecified, return UNKNOWN.",
            "UNKNOWN",
        ),
        (
            "evidence",
            "The supplied atlas lists Tezuv airport as BQJ. Return its code according to the atlas.",
            "BQJ",
        ),
        (
            "dialogue",
            f"There are {n} blue tiles. I replace four with red. How many blue tiles remain?",
            str(n - 4),
        ),
        (
            "followup",
            "I remove two red tiles. How many tiles in total now?",
            str(n - 2),
        ),
    ]


def materialize(inputs):
    lock = checked_freeze()
    if (SEALED / "answers.json").exists():
        raise FileExistsError("Suite already created")
    seed = lock["seed"]
    pin = read(inputs / "external.json")
    gsm = inputs / "datasets" / "gsm8k.jsonl"
    if sha(gsm) != pin["gsm8k"]:
        raise ValueError("GSM8K revision changed")
    data = list(map(json.loads, gsm.read_text().splitlines()))
    indices = sorted(set(range(len(data))) - set(pin["gsm8k_test"]))
    tasks = []
    for i in random.Random(seed).sample(indices, 50):
        tasks.append(
            dict(
                domain="math",
                index=i,
                question=data[i]["question"],
                answer=data[i]["answer"].split("#### ")[-1].strip(),
            )
        )
    seen = {t["question"] for t in tasks}
    for d, ds in datasets(seed).items():
        n = 0
        for i in range(len(ds)):
            item = ds[i]
            if item["question"] in seen:
                continue
            seen.add(item["question"])
            row = dict(
                domain=d, index=i, question=item["question"], answer=str(item["answer"])
            )
            if d == "planning":
                row["metadata"] = dict(matrix=item["metadata"]["matrix"])
            tasks.append(row)
            n += 1
            if n == 50:
                break
        if n != 50:
            raise ValueError("Insufficient unique tasks")
    if len(seen) != 300 or seen.intersection(q for _, q, _ in DEV + CHECKS):
        raise ValueError("Duplicate prompt")
    tasks.extend(dict(domain=d, question=q, answer=a) for d, q, a in extras(seed))
    prompts = [
        dict(id=i, domain=r["domain"], question=r["question"] + SUFFIX)
        for i, r in enumerate(tasks)
    ]
    record(SEALED / "answers.json", tasks)
    record(SEALED / "prompts.json", prompts)
    record(
        SEALED / "suite.json",
        dict(prompts=digest(prompts), answers=digest(tasks), freeze=digest(lock)),
    )


def respond(arm):
    lock = checked_freeze()
    suite = read(SEALED / "suite.json")
    prompts = read(SEALED / "prompts.json")
    if (
        arm not in ("parent", "candidate")
        or lock["effort"] != EFFORT
        or lock["cap"] != CAP
    ):
        raise ValueError("Protocol mismatch")
    if suite["freeze"] != digest(lock) or suite["prompts"] != digest(prompts):
        raise ValueError("Suite mismatch")
    import torch
    from h100 import (
        enforce_exact_det,
        encode_qwen4_chat_ids,
        Original,
        native_ple,
        Qwen4BF16Engine,
        CACHE,
    )

    enforce_exact_det(0)
    path = SEALED / f"{arm}.json"
    results = read(path) if path.exists() else dict(suite=suite, arm=arm, rows=[])
    if results["suite"] != suite or results["arm"] != arm:
        raise ValueError("Resume mismatch")
    rows = results["rows"]
    with torch.no_grad():
        if arm == "parent":
            engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
            hook = Original(engine, native_ple(engine))
            tok = engine.tokenizer

            def generate(ids):
                _, [tokens], meta, _, _ = engine.greedy_generate_batch(
                    [ids], [CAP], hooks=hook, exact_m1=True
                )
                return tokens, meta["stop_reasons"][0] == "cap_hit"
        else:
            from cold import Cold, load_qwen4_tokenizer, get_qwen4_stop_ids

            tok = load_qwen4_tokenizer(CACHE)
            stops, _ = get_qwen4_stop_ids(tok)
            engine = Cold(MODEL, torch.device("cuda"))
            engine.attach_tokenizer_remapper(tok)

            def generate(ids):
                if tok.decode(engine.remap_ids(ids)) != tok.decode(ids):
                    raise ValueError("Prompt changed under remapping")
                tokens, _ = engine.generate_greedy(
                    ids, max_new_tokens=CAP, stop_ids=stops
                )
                return tokens, len(tokens) == CAP

        from qwen4_protocol_and_graders import QWEN4_THINK_C_ID

        for p in prompts[len(rows) :]:
            messages = []
            if p["domain"] == "followup":
                messages = rows[-1]["messages"] + [
                    dict(role="assistant", content=rows[-1]["reply"])
                ]
            messages.append(dict(role="user", content=p["question"]))
            ids = encode_qwen4_chat_ids(tok, messages, reasoning_effort=EFFORT)
            tokens, capped = generate(ids)
            reply = ""
            if QWEN4_THINK_C_ID in tokens:
                reply = tok.decode(
                    tokens[tokens.index(QWEN4_THINK_C_ID) + 1 :],
                    skip_special_tokens=True,
                ).strip()
            rows.append(
                dict(
                    id=p["id"],
                    messages=messages,
                    reply=reply,
                    tokens=len(tokens),
                    response_ids=tokens,
                    capped=capped,
                )
            )
            record(path, results)


def grade(row, case, ds):
    if row["capped"]:
        return "limit"
    text = row["reply"].strip()
    if not text:
        return "empty"
    d = case["domain"]
    # Never eval an untrusted answer. Full credit only, no substring or partial rewards.
    gold = case["answer"].strip()
    if d == "planning":
        ok = ds[d].score_answer(text, case) == 1.0
    elif d == "math":
        import re

        ok = bool(
            re.fullmatch(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", text)
        ) and text.replace(",", "") == gold.replace(",", "")
    elif d == "programming":
        ok = text == gold
    else:
        ok = text.casefold() == gold.casefold()
    return "pass" if ok else "incorrect"


def paired(pairs):
    import math
    import numpy as np

    diff = np.asarray([int(b) - int(a) for a, b in pairs])
    if not len(diff):
        raise ValueError("No pairs")
    # Distribution-free bound for independent bounded paired differences in [-1,1].
    radius = math.sqrt(2 * math.log(40) / len(diff))
    mean = float(diff.mean())
    return dict(
        n=len(diff),
        parent=sum(int(a) for a, _ in pairs),
        candidate=sum(int(b) for _, b in pairs),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        delta=mean,
        paired_hoeffding_95=[max(-1, mean - radius), min(1, mean + radius)],
    )


def score():
    lock = checked_freeze()
    suite = read(SEALED / "suite.json")
    tasks = read(SEALED / "answers.json")
    prompts = read(SEALED / "prompts.json")
    if suite != dict(
        prompts=digest(prompts), answers=digest(tasks), freeze=digest(lock)
    ):
        raise ValueError("Frozen evaluation changed")
    ds = datasets(lock["seed"])
    grades = {}
    for arm in ("parent", "candidate"):
        result = read(SEALED / f"{arm}.json")
        if result["suite"] != suite or result["arm"] != arm:
            raise ValueError("Wrong arm")
        grades[arm] = []
        for row, p, task in zip(result["rows"], prompts, tasks, strict=True):
            if row["id"] != p["id"] or row["messages"][-1]["content"] != p["question"]:
                raise ValueError("Unpaired answers")
            grades[arm].append(grade(row, task, ds))
    pairs = [(p == "pass", c == "pass") for p, c in zip(*grades.values(), strict=True)]
    domains = {
        d: paired([pair for pair, t in zip(pairs, tasks) if t["domain"] == d])
        for d in DOMAINS
    }
    if any(r["n"] != 50 for r in domains.values()) or len(pairs) != 307:
        raise ValueError("Incomplete evaluation")
    overall = paired(pairs[:300])
    passed = (
        overall["delta"] >= 0
        and all(x["delta"] >= 0 for x in domains.values())
        and all(c for _, c in pairs[300:])
    )
    record(
        SEALED / "report.json",
        dict(
            suite=suite,
            overall=overall,
            domains=domains,
            grades=grades,
            measured_parity=passed,
            sub3b_parity=passed and lock["params"] < 3000000000,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage", choices=["freeze", "materialize", "parent", "candidate", "score"]
    )
    ap.add_argument("--inputs", type=Path, default=ROOT.parent / "friday_core")
    args = ap.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "materialize":
        materialize(args.inputs)
    elif args.stage == "score":
        score()
    else:
        respond(args.stage)
