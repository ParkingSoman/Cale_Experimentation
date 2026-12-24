"""Original-parent controls for depth and selected experts, keeping true n-gram embeddings."""

import json
import torch
from h100 import (
    CACHE,
    OUT,
    Qwen4BF16Engine,
    enforce_exact_det,
    generator,
    OperatorHooks,
)
from deliberate import IndependentPLE, verify
from repair import depth
from study import collect, Collect, Study, score
from boundary import Whole
from probes import DEV, record, evaluate
from routed_subspace_core import CompressedCorePluginHooks


class Control(IndependentPLE):
    inner = OperatorHooks()

    def edit_nl(self, ctx):
        return self.inner.edit_nl(ctx)

    def edit_deltanet(self, ctx):
        return self.inner.edit_deltanet(ctx)

    def edit_fullattn(self, ctx):
        return self.inner.edit_fullattn(ctx)

    @property
    def stats(self):
        return self.inner.stats

    @property
    def group(self):
        return self.inner.group

    @group.setter
    def group(self, value):
        self.inner.group = value


@torch.no_grad()
def main():
    enforce_exact_det(0)
    engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
    from h100 import SPEC, purified
    from probes import passes

    parent = json.loads((OUT / "parent.json").read_text())["rows"]
    spec_r = SPEC.with_name("pafc_stage1r_unified_spec.pt")
    scores = {}
    if spec_r.exists():
        for key, options in [
            ("stage1r", dict(spec_file=spec_r)),
            ("stage1r_no_dn", dict(spec_file=spec_r, scale=0.0)),
            ("stage1n_routed_only", dict(shared=False, scale=0.0)),
            ("stage1n_dn_only", dict(shared=False, routed=False)),
            ("stage1n_shared_dn", dict(routed=False)),
        ]:
            with purified(engine, **options):
                rows = evaluate(
                    generator(engine, OperatorHooks()),
                    OUT / (key + ".json"),
                    key,
                    batch=12,
                )
                scores[key] = dict(score=score(rows), meets_bar=passes(rows, parent))
        record(OUT / "review_alternatives.json", scores)
    control = Control(engine)
    verify(engine, "parent_control", control, "parent", 12)
    results = []

    def test(name, inner):
        control.inner = inner
        rows = evaluate(
            generator(engine, control),
            OUT / (name + ".json"),
            name,
            cases=DEV,
            batch=12,
        )
        results.append(dict(key=name, score=score(rows)))
        if len(results) % 5 == 0:
            record(
                OUT / f"parent_review_{len(results)}.json",
                dict(
                    results=results[-5:],
                    source_score=score(parent),
                    best=max(results, key=lambda r: r["score"]),
                ),
            )

    test("parent_depth_only", depth(engine))
    control.inner = Collect(engine)
    study = Study(engine, collect(engine, control), parent, dict(key="parent"))
    for n in (224, 128, 64, 12):
        ops = {
            i: Whole(engine.moe_bf16[i], order[0], n, False)
            for i, order in study.orders["balanced"].items()
        }
        test(
            f"parent_experts_{n}",
            CompressedCorePluginHooks("control", engine, core_ops=ops),
        )
    for e, c in ((256, 24), (96, 64), (48, 128), (24, 256), (12, 512)):
        control.inner = OperatorHooks()
        ops = study.build(dict.fromkeys(range(40), (e, c)), "restricted")
        test(
            f"parent_channels_{e}x{c}",
            CompressedCorePluginHooks("control", engine, core_ops=ops),
        )


if __name__ == "__main__":
    main()
