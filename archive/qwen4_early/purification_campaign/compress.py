"""Matched BF16 routed-expert interventions. These never modify the parent.

The historical arm deliberately replays Stage 4B's activation regression and
guarded shared fold on each *current* parent, not its old mixed-precision
teacher. Only that explicitly labelled control observes target activations.
"""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT / "us_workspace", ROOT):
    for child in ("unified_smooth_lab", "vector_purify_lab", "pathways"):
        sys.path.append(str(path / child))
from bf16_fast_engine import OperatorHooks, shared_expert_exact, linear_mod_exact  # noqa: E402
from selection import pick  # noqa: E402
from unified_compress_ops_gpu import (  # noqa: E402
    fit_clustered_subspace_moe_gpu,
    fit_per_expert_svd_gpu,
)  # noqa: E402

LATE = tuple(range(26, 40))
RANKS = (64, 128, 256)
MATCHED = ("intact", "thin", "gram", "cluster", "svd", "random", "reverse")
# 16 intact experts, 32 channels in all 256, or factorized equivalents.
MATCHED_PARAMS = 16 * 512 * 2048 * 3


class Linear(torch.nn.Module):
    """A single dense matrix or two low-rank factors, with no bias."""

    def __init__(self, a, b=None):
        super().__init__()
        self.register_buffer("a", a.contiguous())
        self.register_buffer("b", None if b is None else b.contiguous())

    def forward(self, x, router_w=None, exact_m1=False):
        y = F.linear(x, self.a)
        return y if self.b is None else F.linear(y, self.b)

    def param_count(self):
        return sum(t.numel() for t in self.buffers())


class Replace(OperatorHooks):
    name = "campaign_moe"
    ple_enabled = False

    def __init__(self, engine, ops, folds=None):
        self.engine, self.ops, self.folds = engine, ops, folds or {}
        self.calls = Counter()

    def edit_nl(self, ctx):
        i, x = int(ctx.L), ctx.m_full
        if i not in self.ops:
            return super().edit_nl(ctx)
        self.calls[i] += 1
        mlp = self.engine.layers[i].mlp
        if i in self.folds:
            sh = mlp.shared_expert
            h = F.silu(
                linear_mod_exact(x, sh.gate_proj, ctx.exact_m1)
            ) * linear_mod_exact(x, sh.up_proj, ctx.exact_m1)
            shared = F.linear(h, self.folds[i])
            if getattr(mlp, "shared_expert_gate", None) is not None:
                shared = shared * torch.sigmoid(
                    linear_mod_exact(x, mlp.shared_expert_gate, ctx.exact_m1)
                )
        else:
            shared = shared_expert_exact(mlp, x, exact_m1=ctx.exact_m1)
        moe = self.ops[i](x, mlp.gate.weight, exact_m1=ctx.exact_m1)
        return (moe.float() + shared.float()).to(x.dtype), {}


def normal_linear(bank):
    """First Hermite coefficient of the uniform mean of gated experts.

    For X ~ N(0,I), decompose u parallel/perpendicular to g. E[X(u.X)SiLU(g.X)]
    = E[f]u + E[(Z²-1)f] proj_g(u), f=SiLU(||g||Z), Z~N(0,1).
    This is a text-free null hypothesis, ignoring router/input dependence.
    """
    gu, down = bank.gate_up_proj, bank.down_proj
    nodes, weights = np.polynomial.hermite_e.hermegauss(32)
    z, w = [
        torch.as_tensor(x, dtype=torch.float32, device=gu.device)
        for x in (nodes, weights / np.sqrt(2 * np.pi))
    ]
    d = down.shape[1]
    result = torch.zeros(d, d, dtype=torch.float32, device=gu.device)
    for a, b in zip(gu.split(8), down.split(8), strict=True):
        g, u = a.float().chunk(2, 1)
        s2 = g.square().sum(-1, keepdim=True)
        proj = ((g * u).sum(-1, keepdim=True) / s2.clamp_min(1e-20)) * g
        fw = F.silu(z * s2.sqrt()) * w
        slope = (
            fw.sum(-1, keepdim=True) * u
            + (fw * (z.square() - 1)).sum(-1, keepdim=True) * proj
        )
        result.addmm_(b.float().transpose(1, 2).reshape(-1, d).T, slope.reshape(-1, d))
    return result / len(gu)


def ranked(bank, mode, layer):
    """AIMER on intact experts, norm product or quadratic cancellation on channels."""
    gu, down = bank.gate_up_proj, bank.down_proj
    e, _, c = down.shape
    if mode == "random":
        rng = np.random.default_rng(3401 + layer)
        return rng.permutation(e), np.stack([rng.permutation(c) for _ in range(e)])
    scores = []
    for a, b in zip(gu.split(8), down.split(8), strict=True):
        g, u = a.float().chunk(2, 1)
        m = (g, u, b.float().transpose(1, 2))
        if mode == "intact":
            # Mean absolute divided by RMS across all three matrices.
            scores.append(
                sum(t.abs().mean((1, 2)) for t in m)
                / sum(t.square().mean((1, 2)) for t in m).clamp_min(1e-30).sqrt()
            )
        elif mode == "gram":
            gram = (g @ g.mT) * (u @ u.mT) * (m[2] @ m[2].mT)
            scores.append(2 * gram.sum(-1) - gram.diagonal(dim1=1, dim2=2))
        else:
            scores.append(g.norm(dim=2) * u.norm(dim=2) * m[2].norm(dim=2))
    val = torch.cat(scores).cpu().numpy()
    if not np.isfinite(val).all():
        raise ValueError("Nonfinite channel scores")
    if mode == "intact":
        return np.argsort(val, kind="stable"), np.tile(np.arange(c), (e, 1))
    return np.arange(e), np.argsort(
        val if mode == "reverse" else -val, axis=1, kind="stable"
    )


def build(bank, router, mode, i, width=32):
    gu, down = bank.gate_up_proj, bank.down_proj
    if mode == "cluster":
        op = fit_clustered_subspace_moe_gpu(
            gu,
            down,
            router,
            None,
            n_clusters=32,
            r_in=256,
            r_out=256,
            r_gu=32,
            r_dn=32,
            mode="unweighted",
            top_k=bank.top_k,
        )
    elif mode == "svd":
        op = fit_per_expert_svd_gpu(
            gu, down, router, None, 24, 48, mode="unweighted", top_k=bank.top_k, chunk=8
        )
    else:
        shape = (16, 512) if mode == "intact" else (len(gu), width)
        op = pick(
            bank,
            ranked(bank, mode, i),
            shape,
            "restricted" if mode == "intact" else "original",
        )
    return op


def cost(op):
    # Routed projection count only. Router storage and serialization overhead
    # are reported separately. Never treat this as whole-checkpoint size.
    if hasattr(op, "gate_up"):
        return op.gate_up.numel() + op.down.numel()
    return op.param_count()


def historical(engine):
    """Reproduce the 80 affinity walks + 40 symmetry sequences of Stage 4B."""
    import stage4b_40L_sensitivity_and_act2_collapse as stage

    ids = stage.build_zero_text_geometry_seqs(
        engine.embed_tokens.weight,
        engine.lm_head_weight,
        n_wgraph=80,
        n_gsym=40,
        seq_len=64,
        seed=2026,
    )
    inputs = {i: [] for i in LATE}

    class Capture(OperatorHooks):
        ple_enabled = False

        def edit_nl(self, ctx):
            if ctx.L in inputs:
                inputs[ctx.L].append(
                    ctx.m_full.reshape(-1, 64, engine.D)[:, 4:].contiguous().cpu()
                )
            return super().edit_nl(ctx)

    for chunk in ids.split(8):
        engine.forward_batch(
            chunk.to(engine.device), hooks=Capture(), exact_m1=False, need_stats=False
        )
    for i in LATE:
        x = torch.cat(inputs.pop(i)).flatten(0, 1).to(engine.device)
        if len(x) != 120 * 60:
            raise ValueError("Unexpected calibration sequence count")
        mlp = engine.layers[i].mlp
        sh = mlp.shared_expert
        h = F.silu(sh.gate_proj(x)) * sh.up_proj(x)
        if getattr(mlp, "shared_expert_gate", None) is not None:
            h = h * torch.sigmoid(mlp.shared_expert_gate(x))
        y = torch.cat(
            [
                engine.moe_bf16[i](t, mlp.gate.weight, exact_m1=False)
                for t in x.split(512)
            ]
        ).float()
        x, h = x.float(), h.float()
        n = 96 * 60
        fit = stage.solve_w0_and_lowrank_fp64(x[:n], y[:n], x[n:], y[n:], ranks=RANKS)
        for r in (*RANKS, "full"):
            if r == "full":
                op = Linear(fit["w0"])
            else:
                part = fit["lowrank"][r]
                op = Linear(part["A"], part["B"])
            pred = op.to(engine.device).float()(x)
            residual = y - pred
            delta, gain = stage.solve_sh_down_fold_guarded(
                h[:n], residual[:n], h[n:], residual[n:]
            )
            folded = (
                None if delta is None else sh.down_proj.weight.detach().cpu() + delta
            )
            yield i, r, op.cpu().to(engine.dtype), folded, gain


def historical_banks(engine):
    data = {r: ({}, {}, {}) for r in (*RANKS, "full")}
    for i, r, op, folded, gain in historical(engine):
        ops, folds, gains = data[r]
        ops[i], gains[i] = op, gain
        if folded is not None:
            folds[i] = folded
    for r, (ops, folds, gains) in data.items():
        yield f"historical_{r}", ops, folds, {"fold_gain": gains}


def geometric_banks(engine):
    data = {r: {} for r in (*RANKS, "full")}
    for i in LATE:
        w = normal_linear(engine.moe_bf16[i])
        _, basis = torch.linalg.eigh(w @ w.T)
        data["full"][i] = Linear(w.to(dtype=engine.dtype, device="cpu"))
        for r in RANKS:
            b = basis[:, -r:].flip(1)
            data[r][i] = Linear(
                (b.T @ w).to(dtype=engine.dtype, device="cpu"),
                b.to(dtype=engine.dtype, device="cpu"),
            )
    for r, ops in data.items():
        yield f"moment_{r}", ops, {}, {}
    for mode in MATCHED:
        ops = {}
        for i in LATE:
            op = build(engine.moe_bf16[i], engine.layers[i].mlp.gate.weight, mode, i)
            if cost(op) != MATCHED_PARAMS:
                raise ValueError(f"Unequal {mode} routed size {cost(op)}")
            ops[i] = op.cpu()
        yield mode, ops, {}, {}


def trajectory(engine, ops, folds):
    """Downstream compensation on the same diagnostic IDs. Never used for fitting."""

    class Trace(Replace):
        needs_layer_residuals = True

        def on_layer_residual(self, L, h_4d, final_mixer, exact_m1):
            self.states.append(h_4d.detach().clone())

    hook = Trace(engine, ops, folds)
    hook.states = []
    ids = torch.arange(336, 368, device=engine.device).view(2, 16)
    result = engine.forward_batch(ids, hooks=hook, exact_m1=False, return_h_4d=True)
    return hook.states + [result["h_4d"]]


def drift(engine, hooks, ref):
    states = trajectory(engine, hooks.ops, hooks.folds)
    changes = torch.stack(
        [
            (t.float() - s.float()).norm() / s.float().norm().clamp_min(1e-8)
            for t, s in zip(states, ref, strict=True)
        ]
    )
    if not changes.isfinite().all() or changes[max(hooks.ops) + 1] == 0:
        raise ValueError("Invalid intervention trajectory")
    return changes.tolist()


def compare(metrics, baseline):
    if metrics.keys() != baseline.keys() or not all(
        np.isfinite(x) for x in metrics.values()
    ):
        raise ValueError("Inconsistent score vector")
    return {k: float(v - baseline[k]) for k, v in metrics.items()}


def priority(row):
    d = row["delta"]
    return (
        min(d["reasoning"], d["purity"]),
        d["reasoning"] + d["purity"],
        d["reasoning"],
    )


def width_sweep(engine, screen, emit, parent, ref):
    """Gentler steps on every layer before interpreting a large late-band cut."""
    for i, bank in enumerate(engine.moe_bf16):
        order = ranked(bank, "gram", i)
        for width in (256, 128, 64, 32):
            op = pick(bank, order, (len(bank.down_proj), width), "original")
            hook = Replace(engine, {i: op})
            metrics = screen(hook)
            if set(hook.calls) != {i}:
                raise RuntimeError("Missed width intervention")
            emit(
                dict(
                    label=f"compress_{parent}_gram_{i}_width{width}",
                    parent=parent,
                    kind="width",
                    operator="gram",
                    layers=[i],
                    width=width,
                    metrics=metrics,
                    delta=compare(metrics, ref),
                    projection_params=cost(op),
                    router_params=engine.layers[i].mlp.gate.weight.numel(),
                    extra_zero_compat_params=op.sh_gate.numel() * 3,
                )
            )
            del hook, op


def _series(
    engine, mode, ops, folds, meta, ref, states, screen, emit, parent, shortlist=None
):
    """Measure interactions by actual recomputation after every replacement."""
    controls = mode.startswith("historical") or mode in ("random", "reverse")

    def trial(kind, layers, replace=None, interaction=None, trace=False):
        label = f"compress_{parent}_{mode}_{kind}_{layers[0]}_{layers[-1]}"
        subset = {i: ops[i] for i in layers}
        subset.update(replace or {})
        subfolds = {
            i: folds[i] for i in layers if i in folds and i not in (replace or {})
        }
        hook = Replace(engine, subset, subfolds)
        metrics = screen(hook)
        if set(hook.calls) != set(layers):
            raise RuntimeError(f"Missing MoE intervention {label}")
        delta = compare(metrics, ref)
        row = dict(
            label=label,
            parent=parent,
            operator=mode,
            kind=kind,
            layers=layers,
            control=controls,
            metrics=metrics,
            delta=delta,
            projection_params=sum(cost(op) for op in subset.values()),
            router_params=sum(
                (
                    len(op.kept_experts) * engine.D
                    if hasattr(op, "kept_experts")
                    else engine.layers[i].mlp.gate.weight.numel()
                )
                for i, op in subset.items()
                if not isinstance(op, Linear)
            ),
            extra_zero_compat_params=sum(
                op.sh_gate.numel() * 3
                for op in subset.values()
                if hasattr(op, "sh_gate")
            ),
            calls=dict(hook.calls),
        )
        if interaction is not None:
            row["interaction"] = {
                k: delta[k] - sum(r["delta"][k] for r in interaction) for k in delta
            }
        if trace:
            row.update(meta)
            row["relative_drift"] = drift(engine, hook, states)
        if (
            shortlist is not None
            and not controls
            and kind in ("single", "pair", "prefix")
        ):
            shortlist.append(row)
        emit(row)
        return row

    singles = {i: trial("single", (i,)) for i in LATE}
    pairs = [
        trial("pair", (a, b), interaction=[singles[a], singles[b]])
        for a, b in zip(LATE, LATE[1:])
    ]
    prev = pairs[0]
    incremental = [singles[LATE[0]], prev]
    for n in range(3, len(LATE) + 1):
        prev = trial(
            "prefix",
            LATE[:n],
            interaction=[prev, singles[LATE[n - 1]]],
            trace=n == len(LATE),
        )
        incremental.append(prev)
    # First strict decline on either primary axis is a diagnostic only.
    first = next((r for r in incremental if priority(r)[0] < 0), None)
    if first is not None and mode not in ("random", "reverse"):
        end = max(first["layers"][-1], LATE[1])
        layers = LATE[: end - LATE[0] + 1]
        trial("first_drift", first["layers"], trace=True)
        # Compare redistributions at a fixed 2 x 32-channel budget. This
        # matches the nonlinear trials. For linear trials these are costlier
        # nonlinear rescue controls, never attributed to low-rank compression.
        for left, right in ((32, 32), (16, 48), (48, 16)):
            swap = {
                i: build(
                    engine.moe_bf16[i],
                    engine.layers[i].mlp.gate.weight,
                    "gram",
                    i,
                    width=w,
                )
                for i, w in ((end - 1, left), (end, right))
            }
            trial(f"repair_{left}_{right}", layers, replace=swap, trace=True)
            del swap
        if mode.startswith("moment_") and mode != "moment_full":
            # Match exact aggregate rank of the affected pair. No regression.
            r = int(mode.split("_")[-1])
            maps = {i: normal_linear(engine.moe_bf16[i]) for i in (end - 1, end)}
            bases = {i: torch.linalg.eigh(w @ w.T)[1].flip(1) for i, w in maps.items()}
            for left in (r // 2, 3 * r // 2):
                right = 2 * r - left
                swap = {}
                for i, width in ((end - 1, left), (end, right)):
                    b = bases[i][:, :width]
                    swap[i] = Linear(
                        (b.T @ maps[i]).to(engine.dtype), b.to(engine.dtype)
                    )
                trial(f"rerank_{left}_{right}", layers, replace=swap, trace=True)
        trial(
            "restore_predecessor", tuple(i for i in layers if i != end - 1), trace=True
        )
    return prev


def transfer_priority(row):
    # Favor large replacements retaining both axes, then screen margin.
    # With no such survivor, audit the closest partial model, never promote it.
    margin = priority(row)
    saved = 805306368 * len(row["layers"]) - row["projection_params"]
    return (margin[0] >= 0, saved if margin[0] >= 0 else 0, margin)


@torch.no_grad()
def replay(engine, row):
    """Rebuild a shortlisted geometric edit on the same parent from its row."""
    mode = row["operator"]
    if mode.startswith("moment_"):
        ops = next(ops for name, ops, _, _ in geometric_banks(engine) if mode == name)
        return Replace(engine, {i: ops[i].to(engine.device) for i in row["layers"]})
    if mode not in MATCHED:
        raise ValueError("Historical controls cannot be selected")
    return Replace(
        engine,
        {
            i: build(
                engine.moe_bf16[i],
                engine.layers[i].mlp.gate.weight,
                mode,
                i,
                row.get("width", 32),
            )
            for i in row["layers"]
        },
    )


@torch.no_grad()
def run(engine, screen, emit, parents, live=None):
    from itertools import chain

    counts = {}
    for parent, create in parents.items():
        with create():
            if engine.ple_enabled or len(engine.layers) != 40:
                raise ValueError("Expected 40-layer PLE-off parent")
            ref = screen(None)
            compare(ref, ref)
            states = trajectory(engine, {}, {})
            emit(
                dict(
                    label=f"compress_{parent}_baseline",
                    kind="baseline",
                    parent=parent,
                    operator="untouched",
                    metrics=ref,
                    delta=compare(ref, ref),
                    layers=LATE,
                    projection_params=sum(
                        engine.moe_bf16[i].gate_up_proj.numel()
                        + engine.moe_bf16[i].down_proj.numel()
                        for i in LATE
                    ),
                )
            )
            width_sweep(engine, screen, emit, parent, ref)
            best = None
            leaderboard = []
            # The historical target regression and geometric candidates have
            # no shared fitted data. Offload each group before constructing more.
            for mode, ops, folds, meta in chain(
                historical_banks(engine), geometric_banks(engine)
            ):
                for op in ops.values():
                    op.to(engine.device)
                folded = {i: t.to(engine.device) for i, t in folds.items()}
                shortlist = []
                row = _series(
                    engine,
                    mode,
                    ops,
                    folded,
                    meta,
                    ref,
                    states,
                    screen,
                    emit,
                    parent,
                    shortlist,
                )
                leaderboard.append(row)
                if live is not None and mode == "historical_128":
                    tag = row["label"] + "_live"
                    emit(
                        dict(
                            row,
                            label=tag,
                            kind="live",
                            live=live(Replace(engine, ops, folded), tag),
                        )
                    )
                for op in ops.values():
                    op.cpu()
                if shortlist:
                    winning = max(shortlist, key=transfer_priority)
                    if best is None or transfer_priority(winning) > transfer_priority(
                        best
                    ):
                        best = winning
                del folded
                if len(leaderboard) % 5 == 0:
                    batch = leaderboard[-5:]
                    leader = max(batch, key=priority)
                    emit(
                        dict(
                            label=f"compress_{parent}_review_{len(leaderboard)}",
                            parent=parent,
                            kind="review",
                            operators=[r["operator"] for r in batch],
                            leading_screen=leader["label"],
                            delta=leader["delta"],
                            decision="audit transfer"
                            if priority(leader)[0] >= 0
                            else "investigate first failing prefix and paired repairs",
                        )
                    )
            if live is not None and best is not None:
                row = best
                hooks = replay(engine, row)
                if screen(hooks) != row["metrics"]:
                    raise ValueError("Rebuilt intervention changed scores")
                tag = row["label"] + "_live"
                emit(
                    dict(
                        row,
                        label=tag,
                        kind="live",
                        live=live(hooks, tag),
                    )
                )
                del hooks
            if screen(None) != ref:
                raise ValueError("Compression altered underlying parent")
            counts[parent] = len(leaderboard)
    return counts


def smoke():
    from types import SimpleNamespace

    torch.manual_seed(3401)
    gu = torch.randn(16, 16, 24)
    dn = torch.randn(16, 24, 8)
    bank = SimpleNamespace(gate_up_proj=gu, down_proj=dn, top_k=2)
    router = torch.randn(16, 24)
    x = torch.randn(4, 24)
    ops = [
        Linear(normal_linear(bank)),
        fit_clustered_subspace_moe_gpu(
            gu,
            dn,
            router,
            None,
            n_clusters=2,
            r_in=8,
            r_out=8,
            r_gu=4,
            r_dn=4,
            mode="unweighted",
            top_k=2,
            out_dtype=x.dtype,
        ),
        fit_per_expert_svd_gpu(
            gu, dn, router, None, 4, 4, mode="unweighted", top_k=2, out_dtype=x.dtype
        ),
    ]
    for mode in ("thin", "random", "gram", "reverse"):
        ops.append(build(bank, router, mode, 28, width=4))
    for op in ops:
        y = op(x, router)
        assert torch.isfinite(y).all() and torch.equal(y, op(x, router))
        assert not op(torch.zeros_like(x), router).count_nonzero()
        assert y.shape == x.shape and cost(op) > 0


if __name__ == "__main__":
    smoke()
    print("Compression smoke passed")
