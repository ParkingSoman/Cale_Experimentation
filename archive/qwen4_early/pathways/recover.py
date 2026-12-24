"""PLE row-pruning controls on the intact backbone. Only original BF16 rows survive."""

import torch
from h100 import (
    CACHE,
    OUT,
    Original,
    Qwen4BF16Engine,
    native_ple,
    generator,
    enforce_exact_det,
)
from repair import SparseRows
from probes import record, evaluate, summary, DOMAINS


def priorities(table, device):
    # Chunked row norms. Bound extra VRAM and select on CPU once, before inference.
    return torch.cat(
        [
            chunk.to(device).float().square().sum(1).cpu()
            for chunk in table.weight.split(131072)
        ]
    )


@torch.no_grad()
def main():
    enforce_exact_det(0)
    engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
    layer = native_ple(engine)
    ng = layer.ple_embedding
    table = ng.ngram_embedding
    score = priorities(table, engine.device)
    if not score.isfinite().all():
        raise ValueError("nonfinite row norm")
    # Retain 128M, 512M and 1.024B table weights. Check global vs per-head selection.
    ranked = torch.topk(score, 8000000).indices
    offsets = ng.ngram_heads_offsets.tolist() + [len(score)]
    by_head = torch.cat(
        [score[i:j].topk(62500).indices + i for i, j in zip(offsets, offsets[1:])]
    )
    rng = torch.Generator().manual_seed(8411)
    random = torch.randperm(len(score), generator=rng)[:1000000].clone()
    arms = dict(
        norm1=ranked[:1000000],
        norm4=ranked[:4000000],
        norm8=ranked,
        head1=by_head,
        random1=random,
    )
    report = {}
    for k, keys in arms.items():
        ng.ngram_embedding = SparseRows(table, keys)
        name = "ple_" + k
        rows = evaluate(
            generator(engine, Original(engine, layer)), OUT / f"{name}.json", name
        )
        metrics = summary(rows)
        report[k] = dict(
            table_parameters=ng.ngram_embedding.weight.numel(),
            lookup_bytes=keys.numel() * keys.element_size(),
            primary=sum(metrics[d] for d in DOMAINS),
            results=metrics,
        )
        record(OUT / "recovery.json", report)
    record(
        OUT / "review_ple.json",
        dict(
            best=max(report, key=lambda k: report[k]["primary"]),
            scores={k: v["primary"] for k, v in report.items()},
            interpretation="Intact backbone diagnostic. No export.",
        ),
    )


if __name__ == "__main__":
    main()
