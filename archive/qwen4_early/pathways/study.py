"""H100 diagnostic grid, equal-storage controls, interventions and size ladder."""

import gc
import json
from collections import defaultdict
from contextlib import contextmanager
import torch

from h100 import (
    CACHE,
    OUT,
    OperatorHooks,
    Qwen4BF16Engine,
    encode_qwen4_chat_ids,
    enforce_exact_det,
    generator,
    purified,
)
from probes import DEV, DOMAINS, evaluate, summary, record, passes, digest
from repair import depth, compact_vocab, vocabulary
from selection import (
    GRID,
    BANDS,
    KEEP,
    allocate,
    calibration,
    contributions,
    rankings,
    pick,
)
from export_rcm_from_h100 import export_standalone_rcm_bf16
from routed_subspace_core import CompressedCorePluginHooks


class Collect(OperatorHooks):
    def __init__(self, engine):
        self.engine = engine
        self.stats = defaultdict(dict)

    def edit_nl(self, ctx):
        bank = self.engine.moe_bf16[ctx.L]
        router = self.engine.layers[ctx.L].mlp.gate.weight
        self.stats[ctx.L][self.group] = contributions(
            ctx.m_full, router, bank.gate_up_proj, bank.down_proj, bank.top_k
        )
        return super().edit_nl(ctx)


def collect(engine, hook=None):
    prompts = defaultdict(list)
    for group, q in calibration():
        prompts[group].append(
            encode_qwen4_chat_ids(
                engine.tokenizer, [dict(role="user", content=q)], reasoning_effort="off"
            )
        )
    if hook is None:
        hook = Collect(engine)
    for group, seqs in prompts.items():
        hook.group = group
        lengths = torch.tensor(list(map(len, seqs)), device=engine.device)
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(row, device=engine.device) for row in seqs], batch_first=True
        )
        mask = (
            torch.arange(ids.shape[1], device=engine.device)[None] < lengths[:, None]
        ).long()
        engine.forward_batch(ids, mask, hooks=hook, need_stats=False, exact_m1=True)
        print("Calibration", group, len(seqs), flush=True)
    return {
        i: {g: v.cpu().numpy() for g, v in groups.items()}
        for i, groups in hook.stats.items()
    }


def score(rows):
    scores = summary(rows)
    return sum(scores[k] for k in DOMAINS), sum(scores[k] > 0 for k in DOMAINS)


def gain(rows, base):
    a, b = summary(rows), summary(base)
    return sum(a[d] - b[d] for d in DOMAINS) / len(DOMAINS)


def fixed_parameters(engine):
    total = 2 * engine.D * len(vocabulary(engine.tokenizer)) + sum(
        p.numel() for p in engine.final_mixer.parameters()
    )
    for i in KEEP:
        total += sum(
            p.numel()
            for name, p in engine.layers[i].named_parameters()
            if name != "mlp.gate.weight" and "indexer" not in name
        )
    return total


@contextmanager
def offload_for_ladder(engine):
    # These native banks aren't used while testing the four allocated models.
    slots = list(KEEP[:6])
    try:
        for i in slots:
            engine.moe_bf16[i].cpu()
        torch.cuda.empty_cache()
        yield
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        for i in slots:
            engine.moe_bf16[i].to(engine.device)


class Study:
    def __init__(self, engine, stats, parent, source):
        self.engine = engine
        self.results = []
        self.source = source
        self.parent = parent
        self.orders = {
            mode: {i: rankings(s, mode, 3401 + i) for i, s in stats.items()}
            for mode in ("balanced", "frequency", "random")
        }
        self.backbone = fixed_parameters(engine)
        print("Fixed parameters:", self.backbone, flush=True)

    def build(self, layout, route, mode="balanced"):
        return {
            i: pick(self.engine.moe_bf16[i], self.orders[mode][i], shape, route).to(
                self.engine.device
            )
            for i, shape in layout.items()
        }

    def trial(self, label, ops, remap, restore=(), full=False, complete=False):
        if full:
            hook = CompressedCorePluginHooks(label, self.engine, core_ops=ops)
        else:
            hook = depth(self.engine)
            hook.core_ops = {i: op for i, op in ops.items() if i not in restore}
        path = OUT / "trials" / (label + ".json")
        rows = evaluate(
            generator(self.engine, hook, remap),
            path,
            label,
            cases=None if complete else DEV,
            batch=12,
        )
        result = dict(
            arm=label,
            score=score(rows),
            domains=summary(rows),
            response_digest=digest([r["reply"] for r in rows]),
        )
        self.results.append(result)
        record(OUT / "trials.json", dict(source=self.source, results=self.results))
        if len(self.results) % 5 == 0:
            group = self.results[-5:]
            best = max(group, key=lambda x: x["score"])
            record(
                OUT / f"review_{len(self.results):03}.json",
                dict(
                    top=best,
                    unique_outputs=len({x["response_digest"] for x in group}),
                    score_range=[min(x["score"][0] for x in group), best["score"][0]],
                    hypothesis="No development parity"
                    if best["score"][0] < score(self.parent)[0]
                    else "Check all domains and controls before qualification",
                ),
            )
        return rows

    def run(self, remap, qualified):
        candidates = []
        for mode in ("balanced", "random", "frequency"):
            for e, c in GRID:
                for route in ("restricted", "original"):
                    arm = f"{mode}_{e}x{c}_{route}"
                    ops = self.build(dict.fromkeys(KEEP, (e, c)), route, mode)
                    rows = self.trial(arm, ops, remap)
                    if mode == "balanced":
                        candidates.append((score(rows), arm, (e, c), route, rows))
                    del ops
        _, name, shape, route, base = max(candidates, key=lambda row: row[0])
        print("Selected development geometry", name, flush=True)
        # Expert-only intervention preserves full vocabulary, depth and backbone.
        restricted = self.engine.project_logits_exact
        del self.engine.project_logits_exact
        try:
            self.trial(
                "experts_only",
                self.build(dict.fromkeys(range(40), shape), route),
                None,
                full=True,
            )
        finally:
            self.engine.project_logits_exact = restricted
        ops = self.build(dict.fromkeys(KEEP, shape), route)
        gains = []
        sens = dict.fromkeys(KEEP, 0.0)
        for j, band in enumerate(BANDS):
            value = gain(
                self.trial(f"restore_band_{j}", ops, remap, restore=band), base
            )
            gains.append(value)
            for i in set(band) & set(KEEP):
                sens[i] = value / len(set(band) & set(KEEP))
        for j in sorted(range(len(BANDS)), key=lambda j: -gains[j])[:2]:
            for i in BANDS[j]:
                if i in KEEP:
                    sens[i] = gain(
                        self.trial(f"restore_L{i:02}", ops, remap, restore=[i]), base
                    )
        del ops
        record(
            OUT / "sensitivity.json", dict(arm=name, band_gain=gains, per_layer=sens)
        )
        reports = []
        with offload_for_ladder(self.engine):
            for b in (7, 5, 3, 2):
                shapes, count = allocate(
                    list(sens.values()), self.backbone, int(b * 1e9) - 1, shape, route
                )
                layout = dict(zip(KEEP, shapes, strict=True))
                ops = self.build(layout, route)
                rows = self.trial(f"budget_{b}B", ops, remap, complete=True)
                report = dict(
                    target=b,
                    params=count,
                    layout=layout,
                    score=score(rows),
                    passes=qualified and passes(rows, self.parent),
                )
                reports.append(report)
                record(OUT / "ladder.json", reports)
                del ops
                torch.cuda.empty_cache()
            passing = [r for r in reports if r["passes"]]
            if passing:
                best = min(passing, key=lambda item: item["params"])
                ops = self.build(best["layout"], route)
                manifest = export_standalone_rcm_bf16(
                    self.engine,
                    ops,
                    OUT / "candidate.safetensors",
                    keep_layers=KEEP,
                    drop_fa_indexer=True,
                    manifest_extra=dict(pathway_source=self.source),
                )
                if manifest["total_real_bf16_params"] >= best["target"] * 10**9:
                    raise ValueError("Export exceeded target")
                del ops


@torch.no_grad()
def main():
    enforce_exact_det(0)
    parent = json.loads((OUT / "parent.json").read_text())["rows"]
    spec = OUT / "qualified.json"
    source = (
        json.loads(spec.read_text())
        if spec.exists()
        else dict(key="stage1n_1.0", scale=1.0)
    )
    reference = json.loads((OUT / (source["key"] + ".json")).read_text())["rows"]
    qualified = passes(reference, parent)
    if not qualified:
        print("DIAGNOSTIC ONLY. No blind evaluation or release.", flush=True)
    engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
    with purified(engine, source["scale"]):
        stats = collect(engine)
        study = Study(engine, stats, parent, source)
        with compact_vocab(engine) as remap:
            study.run(remap, qualified)


if __name__ == "__main__":
    main()
