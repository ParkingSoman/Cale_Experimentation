"""Reversible layer interventions. Positive screen deltas mean improvement.

Strength is the fraction of a branch output removed. For a hyperconnection
it is the fraction of *adaptive gate logits* removed, so strength 1 keeps
the residual path and replaces learned gates with their neutral constants.
No model tensors are written. The enclosing parent context owns weight folds
and their byte-exact restoration. Screen evidence is for diagnosis only.
"""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
import math
from pathlib import Path
import random
import sys

import torch

LAB = Path(__file__).resolve().parents[1]
for root in (LAB / "us_workspace", LAB):
    sys.path.append(str(root / "unified_smooth_lab"))
from bf16_fast_engine import shared_expert_exact  # noqa: E402
from diag_40l_causal_isolation_bf16 import VerifiedBandZeroHooks  # noqa: E402


def attention(layer):
    return "deltanet" if layer.layer_type == "linear_attention" else "fullattn"


class Intervention(VerifiedBandZeroHooks):
    """Use the verified engine dispatch, with checks deferred to a single GPU sync."""

    ple_enabled = False
    name = "component_atlas"

    def __init__(self, engine, targets, strength):
        if not targets or not math.isfinite(strength):
            raise ValueError("expected component targets and finite strength")
        self.targets = frozenset(targets)
        self.strength = strength
        self.hits = defaultdict(int)
        self.energy = defaultdict(float)
        self.expected = set()
        for layer, component in self.targets:
            if component in ("attn_hc", "mlp_hc"):
                self.expected.update(
                    (layer, component, name)
                    for name in ("input_mix_weight_up", "block_inject_weight")
                )
            else:
                self.expected.add((layer, component, "out"))

        def layers(component):
            return [i for i, c in self.targets if c == component]

        super().__init__(
            engine,
            zero_dn_layers=layers("deltanet"),
            zero_fa_layers=layers("fullattn"),
            zero_moe_layers=layers("moe"),
            zero_sh_layers=layers("shared"),
        )

    def attenuate(self, layer, component, x, name="out"):
        key = (layer, component, name)
        result = x * (1.0 - self.strength)
        self.hits[key] += 1
        self.energy[key] = (
            self.energy[key] + (result.float() - x.float()).square().sum()
        )
        return result

    def edit_deltanet(self, ctx):
        if ctx.L in self.z_dn:
            return self.attenuate(ctx.L, "deltanet", ctx.ao_raw)

    def edit_fullattn(self, ctx):
        if ctx.L in self.z_fa:
            return self.attenuate(ctx.L, "fullattn", ctx.eval_default())

    def edit_nl(self, ctx):
        i = ctx.L
        if i not in self.z_moe and i not in self.z_sh:
            return super().edit_nl(ctx)
        # Match Qwen4BF16Engine._make_opaque_nl_block, with the same single
        # output cast. Subtracting a branch after BF16 rounding loses precision.
        mlp = self.engine.layers[i].mlp
        shared = shared_expert_exact(mlp, ctx.m_full, exact_m1=ctx.exact_m1)
        routed = self.engine.moe_bf16[i](
            ctx.m_full, mlp.gate.weight, exact_m1=ctx.exact_m1
        )
        if i in self.z_moe:
            routed = self.attenuate(i, "moe", routed)
        if i in self.z_sh:
            shared = self.attenuate(i, "shared", shared)
        return (routed.float() + shared.float()).to(ctx.m_full.dtype), {}

    @contextmanager
    def active(self):
        # The fast engine calls linear modules directly. Register only on the
        # selected projections. ExitStack removes partial installs on failure.
        with ExitStack() as stack:
            for layer, component, name in sorted(self.expected):
                if name == "out":
                    continue
                hc = getattr(
                    self.engine.layers[layer], component[:-3] + "_hyper_connection"
                )
                projection = getattr(hc, name)

                def edit(mod, args, out, i=layer, c=component, n=name):
                    return self.attenuate(i, c, out, n)

                stack.enter_context(projection.register_forward_hook(edit))
            yield self

    def identity_expected(self, i, component, name):
        return self.strength == 0

    def assert_verified(self):
        if set(self.hits) != self.expected:
            raise RuntimeError(
                f"unexpected hook dispatch {set(self.hits) ^ self.expected}"
            )
        if not self.hits or len(set(self.hits.values())) != 1:
            raise RuntimeError(f"unbalanced hook dispatch {self.hits}")
        keys = sorted(self.hits)
        norms = torch.stack([self.energy[k] for k in keys]).sqrt().tolist()
        report = {}
        for (i, c, n), delta in zip(keys, norms):
            if not math.isfinite(delta) or (delta == 0) != self.identity_expected(
                i, c, n
            ):
                raise RuntimeError(f"invalid L{i} {c}.{n} norm delta {delta}")
            report[f"L{i:02d}.{c}.{n}"] = dict(calls=self.hits[i, c, n], delta_l2=delta)
        return report


def _hidden(engine, hooks=None):
    ids = torch.tensor([[1, 2, 3, 4]], device=engine.device)
    return engine.forward_batch(ids, torch.ones_like(ids), hooks=hooks, exact_m1=False)[
        "h_fin"
    ]


def _baseline(engine, screen):
    ref = screen(None)
    if not {"reasoning", "purity"}.issubset(ref) or not all(
        math.isfinite(v) for v in ref.values()
    ):
        raise ValueError("invalid baseline metrics")
    targets = [
        (i, kind)
        for i, layer in enumerate(engine.layers)
        for kind in ("attn_hc", "mlp_hc", attention(layer), "moe", "shared")
    ]
    hidden = _hidden(engine)
    with Intervention(engine, targets, 0).active() as hooks:
        check = _hidden(engine, hooks)
        hooks.assert_verified()
        if not torch.equal(hidden.view(torch.uint8), check.view(torch.uint8)):
            raise RuntimeError("identity intervention altered hidden states")
        if screen(hooks) != ref:
            raise RuntimeError("identity intervention altered the screen")
    return ref, hidden


def _design(engine):
    for i, layer in enumerate(engine.layers):
        attn = attention(layer)
        components = ["moe", "shared", attn, "attn_hc", "mlp_hc"]
        # L02-03 have deliberately silenced shared weights on both parents.
        # Retain the zero result explicitly rather than counting it as an edit.
        sh = layer.mlp.shared_expert
        inactive = sh is None or not bool(torch.count_nonzero(sh.down_proj.weight))
        for strength in (0.5, 1.0):
            for c in components:
                yield (
                    [(i, c)],
                    strength,
                    "inactive" if inactive and c == "shared" else "single",
                )
        for pair in (
            ("moe", attn),
            ("moe", "shared"),
            ("moe", "mlp_hc"),
            (attn, "attn_hc"),
        ):
            if not inactive or "shared" not in pair:
                yield [(i, c) for c in pair], 0.5, "interaction"

    for i in range(len(engine.layers) - 1):
        yield [(i, "moe"), (i + 1, "moe")], 0.5, "interaction"

    n = len(engine.layers)
    band = list(range(26, n)) if n == 40 else list(range(n // 2, n))
    for layers, strength, kind in (
        (band, 0.5, "late"),
        (band, -0.5, "reversed"),
        ([n - 1 - i for i in band], 0.5, "wrong_layer"),
        (sorted(random.Random(3401).sample(range(n), len(band))), 0.5, "random"),
    ):
        yield [(i, "moe") for i in layers], strength, kind


def _priority(row):
    delta = row["delta"]
    reasoning = delta["reasoning"]
    purity = delta["purity"]
    # Prefer simultaneous gains. When every edit hurts one axis, retain the
    # best balanced tradeoff. A live audit is not a qualification or promotion.
    return (min(reasoning, purity), reasoning + purity, reasoning)


def paired_effects(rows, before="stabilized", after="purified"):
    """Match identical interventions and compare changes from each parent's baseline.

    Positive values indicate better preservation after purification on that metric.
    Ablation tolerance is a hypothesis for compression, not a measured size saving.
    """
    if before == after:
        raise ValueError("pair two distinct parents")
    records = defaultdict(dict)
    for row in rows:
        parent = row.get("parent")
        kind = row.get("kind")
        if parent not in (before, after) or kind not in (
            "single",
            "inactive",
            "interaction",
        ):
            continue
        key = tuple(row["layers"]), row["component"], row["strength"]
        if parent in records[key]:
            raise ValueError(f"duplicate {parent} intervention {key}")
        records[key][parent] = row

    pairs = []
    for (layers, component, strength), sides in sorted(records.items()):
        pair = dict(
            layers=list(layers),
            component=component,
            strength=strength,
            before=before,
            after=after,
            labels={p: r["label"] for p, r in sides.items()},
        )
        if len(sides) != 2:
            pair["status"] = "unpaired"
        elif any(r["kind"] == "inactive" for r in sides.values()):
            pair["status"] = "inactive"
        else:
            pair["status"] = "measured"
            for field in ("delta", "interaction"):
                if field in sides[before]:
                    a, b = sides[before][field], sides[after][field]
                    if a.keys() != b.keys():
                        raise ValueError("metric definitions differ")
                    pair[field] = {k: b[k] - a[k] for k in a}
        pairs.append(pair)
    return pairs


@torch.no_grad()
def run(engine, screen, emit, parents, live=None):
    """Emit diagnostics for each parent. screen(hooks) must be deterministic.

    Caller supplies a mapping of names to context factories. Contexts must
    install the parent statically, without PLE, and restore it on every exit.
    Both callbacks run while the temporary projection hooks are installed.
    """
    counts = {}
    for parent, create in parents.items():
        with create():
            if engine.ple_enabled:
                raise ValueError("atlas requires a PLE-off parent")
            ref, hidden = _baseline(engine, screen)
            emit(
                dict(
                    label=f"{parent}_identity",
                    parent=parent,
                    layers=[],
                    component="identity",
                    kind="identity",
                    strength=0,
                    metrics=ref,
                    delta={k: 0 for k in ref},
                    verification={"identity_bit_exact": True},
                )
            )
            singles, candidates = {}, []
            count = 0
            for targets, strength, kind in _design(engine):
                layers = sorted({i for i, c in targets})
                component = "+".join(sorted({c for i, c in targets}))
                label = f"{parent}_{kind}_{component}_{'-'.join(map(str, layers))}_{strength:g}"
                if kind == "inactive":
                    metrics, checks = (
                        ref,
                        {"inactive": "shared branch absent or zero weights"},
                    )
                else:
                    with Intervention(engine, targets, strength).active() as hooks:
                        metrics = screen(hooks)
                        checks = hooks.assert_verified()
                if metrics.keys() != ref.keys() or not all(
                    map(math.isfinite, metrics.values())
                ):
                    raise RuntimeError(f"{label} inconsistent screen")
                delta = {k: metrics[k] - ref[k] for k in ref}
                row = dict(
                    label=label,
                    parent=parent,
                    layers=layers,
                    component=component,
                    kind=kind,
                    strength=strength,
                    metrics=metrics,
                    delta=delta,
                    verification=checks,
                )
                if kind == "single":
                    singles[targets[0], strength] = delta
                    candidates.append((row, targets))
                elif kind == "interaction":
                    row["interaction"] = {
                        k: delta[k] - sum(singles[t, strength][k] for t in targets)
                        for k in ref
                    }
                emit(row)
                count += 1
            if live is not None:
                tested = set()
                for row, targets in sorted(
                    candidates, key=lambda p: _priority(p[0]), reverse=True
                ):
                    if targets[0] in tested:
                        continue
                    label = row["label"] + "_live"
                    with Intervention(
                        engine, targets, row["strength"]
                    ).active() as hooks:
                        result = live(hooks, label)
                        checks = hooks.assert_verified()
                    emit(
                        dict(
                            row,
                            label=label,
                            kind="live",
                            live=result,
                            verification=checks,
                        )
                    )
                    tested.add(targets[0])
                    if len(tested) == 2:
                        break
            if not torch.equal(
                hidden.view(torch.uint8), _hidden(engine).view(torch.uint8)
            ):
                raise RuntimeError(f"{parent} post-scan hidden states differ")
            counts[parent] = count
    return counts
