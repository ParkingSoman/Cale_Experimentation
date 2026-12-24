"""Second development condition. Independent caches and native high reasoning effort."""

import json
import torch
from h100 import (
    CACHE,
    OUT,
    OperatorHooks,
    Qwen4BF16Engine,
    native_ple,
    purified,
    encode_qwen4_chat_ids,
    enforce_exact_det,
    generator,
)
from probes import DEV, SUFFIX, grade, record, summary, evaluate
from qwen4_protocol_and_graders import QWEN4_THINK_C_ID
from study import collect, Study
from repair import compact_vocab, depth

CAP = 512


class IndependentPLE(OperatorHooks):
    needs_layer_residuals = True
    ple_enabled = False

    def __init__(self, engine):
        self.engine = engine
        self.ple = native_ple(engine)

    def on_step_start(self, seq_ids, valid_mask, is_decode=False):
        self.ids = seq_ids
        if not is_decode:
            self.caches = [self.engine._new_cache() for _ in seq_ids]
            self.lengths = valid_mask.long().sum(1).tolist()
        else:
            self.lengths = [1] * len(seq_ids)

    def compact(self, keep):
        self.caches = [self.caches[i] for i in keep.tolist()]

    def on_layer_residual(self, L, h_4d, final_mixer, exact_m1):
        if L == 1:
            for i, (cache, n) in enumerate(zip(self.caches, self.lengths, strict=True)):
                h = h_4d[i : i + 1, :n]
                h.add_(self.ple(h, self.ids[i : i + 1, :n], cache=cache))


def run(engine, key, hooks, remap=None):
    path = OUT / "deliberate" / (key + ".json")
    tok = engine.tokenizer
    chats = [[dict(role="user", content=q + SUFFIX)] for d, q, gold in DEV]
    ids = [encode_qwen4_chat_ids(tok, chat, reasoning_effort="high") for chat in chats]
    if remap:
        ids = [remap(row) for row in ids]
    _, responses, meta, _, _ = engine.greedy_generate_batch(
        ids, [CAP] * len(ids), hooks=hooks, exact_m1=True
    )
    rows = []
    for (d, _, gold), chat, tokens, stop in zip(
        DEV, chats, responses, meta["stop_reasons"], strict=True
    ):
        reply = ""
        if QWEN4_THINK_C_ID in tokens:
            start = tokens.index(QWEN4_THINK_C_ID) + 1
            reply = tok.decode(tokens[start:], skip_special_tokens=True).strip()
        rows.append(
            dict(
                domain=d,
                messages=chat,
                reply=reply,
                gold=gold,
                tokens=len(tokens),
                status=grade(reply, gold, stop == "cap_hit"),
                response_ids=tokens,
            )
        )
    record(
        path, dict(label=key, cap=CAP, effort="high", rows=rows, summary=summary(rows))
    )
    print(key, len(rows), summary(rows), flush=True)
    return rows


def verify(engine, key, hooks, baseline, batch):
    a = evaluate(generator(engine, hooks), OUT / (key + ".json"), key, batch=batch)
    b = json.loads((OUT / (baseline + ".json")).read_text())["rows"]
    if [r["reply"] for r in a] != [r["reply"] for r in b]:
        raise ValueError(f"Short-answer batch drift in {key}")


@torch.no_grad()
def main():
    enforce_exact_det(0)
    engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
    hook = IndependentPLE(engine)
    verify(engine, "parent_b12", hook, "parent", 12)
    parent = run(engine, "parent", hook)
    del hook
    with purified(engine):
        verify(engine, "stage1n_b1", OperatorHooks(), "stage1n_1.0", 1)
        run(engine, "stage1n", OperatorHooks())
        study = Study(engine, collect(engine), parent, dict(scale=1.0))
        ladder = json.loads((OUT / "ladder.json").read_text())
        route = json.loads((OUT / "sensitivity.json").read_text())["arm"].split("_")[-1]
        with compact_vocab(engine) as remap:
            arm = next(r for r in ladder if r["target"] == 3)
            hook = depth(engine)
            hook.core_ops = study.build(
                {int(i): shape for i, shape in arm["layout"].items()}, route
            )
            run(engine, "budget_3B", hook, remap)


if __name__ == "__main__":
    main()
