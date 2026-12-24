"""Budgeted selection. All weights come from the model. No target answers are used."""

import numpy as np
import torch
import torch.nn.functional as F

GRID = ((256, 24), (96, 64), (48, 128), (24, 256), (12, 512))
BANDS = (range(6), range(6, 14), range(14, 20), range(20, 26), range(26, 40))
KEEP = tuple(i for i in range(40) if i not in {3, 16, 24, 30})


def calibration():
    # Disjoint structural templates, generated without a model or any eval answers.
    for i in range(16):
        a, b, c = 11 + i, 32 + i, 61 - i
        yield (
            "math",
            f"Simplify the rational expression ({a}x + {a * b}) / {a} and identify its root.",
        )
        yield (
            "logic",
            f"If sensor {a} toggles exactly when both switches {b} and {c} agree, what observation would refute the rule?",
        )
        yield (
            "programming",
            f"Write a recursive generator of partitions of {a} using parts less than {b}. Explain termination.",
        )
        yield (
            "language",
            f"Translate 'The engineer filed report {b} after finding {a} errors' into French, preserving the tense.",
        )
        yield (
            "planning",
            f"Pack items of weights {a}, {b}, {c} in two crates. Minimize the heavier load.",
        )
        yield (
            "facts",
            "Give the chemical symbol and atomic mass of "
            + (
                "iron oxygen tin lead neon iodine zinc carbon xenon radon lithium gold copper nickel sulfur helium".split()[
                    i
                ]
            )
            + ".",
        )


@torch.no_grad()
def contributions(x, router, gu, down, k=8, chunk=32):
    """Per-token REAP norm, routed frequency and marginal channel output norm.
    Chunk the gathers to bound peak GPU memory independent of prompt count.
    """
    e, _, c = down.shape
    if gu.shape != (e, 2 * c, x.shape[-1]) or k > e or len(x) == 0:
        raise ValueError("incompatible expert bank")
    vals, ids = F.linear(x.float(), router.float()).topk(k, -1)
    weights = vals.softmax(-1).flatten()
    ids = ids.flatten()
    mag = down.float().norm(dim=1)
    outputs = []
    for start in range(0, len(ids), chunk):
        sel = ids[start : start + chunk]
        t = torch.arange(start, start + len(sel), device=x.device) // k
        g, u = torch.bmm(gu[sel], x[t, :, None]).squeeze(-1).chunk(2, -1)
        h = F.silu(g.float()) * u.float()
        norm = (
            torch.bmm(down[sel], h.to(down.dtype).unsqueeze(-1))
            .squeeze(-1)
            .float()
            .norm(dim=1)
        )
        w = weights[start : start + len(sel)]
        outputs.append(
            torch.cat(
                [
                    torch.ones_like(w[:, None]),
                    (w * norm)[:, None],
                    (h.abs() * mag[sel]) * w[:, None],
                ],
                1,
            )
        )
    # Sorted segments avoid nondeterministic scatter-add on CUDA.
    order = ids.argsort(stable=True)
    counts = torch.bincount(ids, minlength=e)
    stat = torch.segment_reduce(torch.cat(outputs)[order], "sum", lengths=counts)
    return stat / len(x)


def rankings(stats, mode="balanced", seed=0):
    domains = ["math", "logic", "programming", "language", "planning"]
    data = np.stack([stats[k] for k in domains + ["facts"]]).astype(np.float64)
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("bad saliency")
    if mode == "random":
        score = np.random.default_rng(seed).random(data.shape[1:])
    elif mode == "frequency":
        score = data[:-1].mean(0)
        score[:, 1] = score[:, 0]
    elif mode == "balanced":
        z = data / np.maximum(data.mean(1, keepdims=True), 1e-12)
        core = z[:-1].mean(0)
        consensus = np.median(z[:-1], axis=0)
        score = (core + consensus) * core / (core + z[-1] + 1e-12)
    else:
        raise ValueError(mode)
    return np.argsort(-score[:, 1], kind="stable"), np.argsort(
        -score[:, 2:], axis=1, kind="stable"
    )


def pick(bank, order, shape, route):
    """Slice the original gated/up rows and the same down columns."""
    gu, dn = bank.gate_up_proj, bank.down_proj
    ne, _, width = dn.shape
    e, c = shape
    if not bank.top_k <= e <= ne or not 1 <= c <= width:
        raise ValueError(shape)
    keep = torch.as_tensor(np.sort(order[0][:e]), device=gu.device, dtype=torch.long)
    cols = (
        torch.as_tensor(order[1], device=gu.device, dtype=torch.long)[keep, :c]
        .sort(1)
        .values
    )
    gates = gu[keep[:, None], torch.cat([cols, cols + width], 1)]
    downs = dn.transpose(1, 2)[keep[:, None], cols].transpose(1, 2).contiguous()
    return Routed(gates, downs, keep, ne, bank.top_k, route)


class Routed(torch.nn.Module):
    op_kind = "hybrid_dense_routed_moe"
    needs_router = True
    has_expert_subset = True
    has_w0 = False
    replaces_total_nl = False

    def __init__(self, gates, downs, keep, n, k, route):
        super().__init__()
        if route not in {"restricted", "original"}:
            raise ValueError(route)
        self.full_router_a2 = route == "original"
        self.top_k = k
        self.register_buffer("kept_experts", keep)
        self.register_buffer("gate_up", gates.contiguous())
        self.register_buffer("down", downs)
        self.register_buffer(
            "orig_to_local", torch.full((n,), -1, device=gates.device, dtype=torch.long)
        )
        self.orig_to_local[keep] = torch.arange(len(keep), device=gates.device)
        # Legacy hybrid checkpoint format expects a dense addend. Its single
        # zero channel is included in the parameter ledger, never fitted.
        d = gates.shape[2]
        for name, shape in [
            ("sh_gate", (1, d)),
            ("sh_up", (1, d)),
            ("sh_down", (d, 1)),
        ]:
            self.register_buffer(name, gates.new_zeros(shape))

    def forward(self, x, router_w, exact_m1=True):
        router = router_w if self.full_router_a2 else router_w[self.kept_experts]
        logits = F.linear(x.float(), router.float())
        v, i = logits.topk(self.top_k, -1)
        w = v.softmax(-1)
        if self.full_router_a2:
            loc = self.orig_to_local[i]
            i = loc.clamp_min(0)
            w = w.masked_fill(loc < 0, 0.0)
        if x.is_cuda and x.dtype == torch.bfloat16:
            from triton_blackwell_kernels import triton_moe_exact_m1

            return triton_moe_exact_m1(x, self.gate_up, self.down, i, w)
        g, u = torch.einsum("nkcd,nd->nkc", self.gate_up[i], x).chunk(2, -1)
        return torch.einsum(
            "nkdc,nkc,nk->nd", self.down[i], F.silu(g) * u, w.to(x.dtype)
        )


def allocate(sensitivity, backbone, budget, shape, route, d=2048):
    """Integer multiple-choice knapsack with diminishing returns per layer."""
    from scipy.optimize import milp, Bounds, LinearConstraint

    strengths = np.asarray(sensitivity, dtype=float)
    if strengths.ndim != 1 or not np.isfinite(strengths).all():
        raise ValueError("bad sensitivity")
    base_e, base_c = shape
    options = []
    for e in sorted({8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256, base_e}):
        for c in sorted(
            {
                8,
                16,
                24,
                32,
                48,
                64,
                96,
                128,
                160,
                192,
                224,
                256,
                320,
                384,
                448,
                512,
                base_c,
            }
        ):
            options.append((e, c))
    cost = np.array(
        [d * (3 * e * c + 3 + (256 if route == "original" else e)) for e, c in options]
    )
    # Keep the winning expert/width ratio where the integer grid permits.
    util = np.array(
        [
            np.log(e * c) - 0.15 * abs(np.log(e * base_c / (c * base_e)))
            for e, c in options
        ]
    )
    n = len(strengths)
    choose = np.repeat(np.eye(n), len(cost), axis=1)
    remain = budget - backbone
    result = milp(
        -np.outer(1 + np.maximum(0, strengths), util).ravel(),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(choose, 1, 1),
            LinearConstraint(np.tile(cost / d, n), -np.inf, remain // d),
        ],
        options={"time_limit": 10},
    )
    if result.x is None:
        raise ValueError("No feasible allocation")
    selected = result.x.reshape(n, -1).argmax(1)
    total = int(backbone + sum(cost[selected]))
    if total > budget:
        raise ValueError("Budget exceeded")
    return [options[j] for j in selected], total
