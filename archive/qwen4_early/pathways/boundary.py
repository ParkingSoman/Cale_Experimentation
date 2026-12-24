"""Bracket the failure with whole experts on every layer, preserving all other matrices."""

import json
import torch
from h100 import CACHE, OUT, Qwen4BF16Engine, generator, purified, enforce_exact_det
from study import collect, score
from probes import DEV, evaluate, record, summary
from selection import rankings
from bf16_fast_engine import linear_m1_exact
from routed_subspace_core import CompressedCorePluginHooks
from triton_blackwell_kernels import triton_moe_exact_m1


class Whole(torch.nn.Module):
    needs_router = True

    def __init__(self, bank, order, n, original):
        super().__init__()
        self.bank = bank
        self.mask = torch.as_tensor(order.argsort() >= n, device=bank.down_proj.device)
        self.original = original

    def forward(self, x, rw, exact_m1=True):
        logits = linear_m1_exact(x.float(), rw.float())
        if not self.original:
            logits = logits.masked_fill(self.mask[None], -torch.inf)
        v, i = logits.topk(self.bank.top_k, -1)
        w = v.softmax(-1).masked_fill(self.mask[i], 0.0)
        return triton_moe_exact_m1(x, self.bank.gate_up_proj, self.bank.down_proj, i, w)


@torch.no_grad()
def main():
    enforce_exact_det(0)
    engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
    base = json.loads((OUT / "stage1n_1.0.json").read_text())["rows"][: len(DEV)]
    parent = json.loads((OUT / "parent.json").read_text())["rows"][: len(DEV)]
    report = []
    with purified(engine):
        stats = collect(engine)
        ranks = {i: rankings(s)[0] for i, s in stats.items()}
        for n in [256, 240, 224, 192, 160, 128, 96, 64, 40, 24, 12]:
            for original in [True] if n == 256 else [True, False]:
                ops = {
                    i: Whole(engine.moe_bf16[i], rank, n, original)
                    for i, rank in ranks.items()
                }
                hooks = CompressedCorePluginHooks("whole", engine, core_ops=ops)
                key = f"whole_{n}_" + ("original" if original else "restricted")
                rows = evaluate(
                    generator(engine, hooks),
                    OUT / "boundary" / (key + ".json"),
                    key,
                    cases=DEV,
                    batch=6,
                )
                same = sum(
                    a["reply"] == b["reply"] for a, b in zip(base, rows, strict=True)
                )
                if n == 256 and same != len(DEV):
                    raise ValueError("Full-bank identity failed")
                report.append(
                    dict(
                        key=key,
                        retained=n,
                        original=original,
                        score=score(rows),
                        unchanged=same,
                        domains=summary(rows),
                    )
                )
                record(OUT / "boundary.json", report)
                if len(report) % 5 == 0:
                    band = report[-5:]
                    record(
                        OUT / f"boundary_review_{len(report)}.json",
                        dict(
                            base=score(base),
                            best=max(band, key=lambda r: r["score"]),
                            preserves_source=any(
                                r["unchanged"] == len(DEV) for r in band
                            ),
                            reaches_parent_score=any(
                                r["score"][0] >= score(parent)[0] for r in band
                            ),
                        ),
                    )


if __name__ == "__main__":
    main()
