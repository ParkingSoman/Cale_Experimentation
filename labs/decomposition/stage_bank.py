"""Causal phase selection over fixed-size resident MLX banks. Never consult target tokens."""

from contextlib import contextmanager
import sys
import time
import numpy as np
from runtime import save, run, load
from surgery import STAGES
from packed import shrink
from fast_fetch import ROOT, BASE
from evidence import metrics, read_rows, compare
from trials import suite


def design(data, core, extra, policy="stage", ranking="equal"):
    z = data["damage"]
    norm = z / np.maximum(z.sum(2, keepdims=True), 1e-10)
    priority = (norm if ranking == "equal" else z).sum(0)
    fixed = np.argsort(-priority, axis=1, kind="stable")[:, :core]
    mask = np.zeros_like(z, dtype=bool)
    mask[:, np.arange(40)[:, None], fixed] = True
    if extra:
        dynamic = np.argsort(-np.where(mask, -1, z), axis=2, kind="stable")[
            :, :, :extra
        ]
        np.put_along_axis(mask, dynamic, True, axis=2)
    if policy == "rotated":
        mask = np.roll(mask, 1, axis=0)
    elif policy.startswith("pulse"):
        steady = np.zeros_like(mask[0])
        steady[
            np.arange(40)[:, None],
            np.argsort(-priority, axis=1, kind="stable")[:, : core + extra],
        ] = True
        for i in range(6):
            if str(i) not in policy:
                mask[i] = steady
    elif policy != "stage":
        raise ValueError(policy)
    return dict(
        core=core,
        extra=extra,
        ranking=ranking,
        policy=policy,
        equal=float((mask * norm).sum(2).mean()),
        weighted=float(z[mask].sum() / z.sum()),
        union=int(mask.any(0).sum()),
        intersection=int(mask.all(0).sum()),
        layers=[[np.flatnonzero(row).tolist() for row in m] for m in mask],
    )


class Controller:
    def __init__(self, e, plan):
        sys.path.append(str(BASE.parent / "offload-deps"))
        from omlx.patches.moe_expert_offload import CheckpointExpertStore

        self.store = CheckpointExpertStore(ROOT)
        self.e = e
        self.model = e.model
        self.banks = plan["layers"]
        self.resident = self.banks[0]
        self.log = []
        self.think, self.end, self.call = [
            e.tok.control_id(t) for t in ("<think>", "</think>", "<tool_call>")
        ]
        self.phase = 0

    def make_cache(self):
        self.phase = 4 if self.e.steps else 0
        self.pos = 0
        self.move(self.phase, True)
        return self.model.make_cache()

    def __call__(self, x, **kw):
        # MLX-LM passes the last prompt token separately, then the preceding generated
        # token. No unobserved choice, answer, case identifier or parent activation.
        if x.size == 1:
            token = int(x.item())
            phase = (
                1
                if token == self.think
                else 2
                if token == self.end
                else 3
                if token == self.call
                else 5
                if self.phase == 2
                else self.phase
            )
            if phase != self.phase:
                self.move(phase, False)
                self.phase = phase
        self.pos += x.size
        return self.model(x, **kw)

    def move(self, phase, start):
        import mlx.core as mx

        t = time.monotonic()
        target = self.banks[phase]
        count = io = 0
        for i, (old, new) in enumerate(zip(self.resident, target, strict=True)):
            if old == new:
                continue
            incoming = sorted(set(new) - set(old))
            count += len(incoming)
            mapping = {j: p for p, j in enumerate(old + incoming)}
            ix = mx.array([mapping[j] for j in new], mx.uint32)
            mlp = self.model.layers[i].mlp
            prefix = f"language_model.model.layers.{i}.mlp."
            values = []
            for name, obj, attrs in [("gate", mlp.gate, ("weight",))] + [
                (
                    "switch_mlp." + p,
                    getattr(mlp.switch_mlp, p),
                    ("weight", "scales", "biases"),
                )
                for p in ("up_proj", "gate_proj", "down_proj")
            ]:
                for key in attrs:
                    arr = getattr(obj, key)
                    name_key = prefix + name + "." + key
                    if not incoming:
                        v = arr[ix]
                        setattr(obj, key, v)
                        values.append(v)
                        continue
                    payload = mx.stack(
                        [self.store.fetch_expert(name_key, j) for j in incoming]
                    )
                    io += int(payload.nbytes)
                    if arr.dtype != payload.dtype or arr.shape[0] != len(new):
                        raise RuntimeError("packing mismatch")
                    v = mx.concatenate([arr, payload], axis=0)[ix]
                    setattr(obj, key, v)
                    values.append(v)
            mx.eval(values)
        self.resident = target
        self.log.append(
            dict(
                stage=STAGES[phase],
                start=start,
                position=int(self.pos),
                rows=count,
                bytes=io,
                seconds=time.monotonic() - t,
                active=int(mx.get_active_memory()),
                peak=int(mx.get_peak_memory()),
            )
        )


@contextmanager
def schedule(e, plan):
    import mlx.core as mx

    cut = [sorted(set(range(256)) - set(row)) for row in plan["layers"][0]]
    with shrink(e, cut, "compact"):
        ctl = Controller(e, plan)
        mx.reset_peak_memory()
        e.model = ctl
        try:
            yield ctl
        finally:
            e.model = ctl.model


def evaluate(e, base, folder, plan, cases):
    from admission import check

    if (folder / "design.json").exists() and load(folder / "design.json") != plan:
        raise ValueError("stale stage bank")
    save(folder / "design.json", plan)
    missing = [
        (c, arm)
        for c in cases
        for arm in (True, False)
        if not (
            folder / "moves" / (c["id"] + ("-on" if arm else "-off") + ".json")
        ).exists()
    ]
    if missing:
        check()
        print("stage bank", folder.name, len(missing), flush=True)
        with schedule(e, plan) as ctl:
            for c, arm in missing:
                check()
                ctl.log = []
                k = c["id"] + ("-on" if arm else "-off")
                # The moves and row must originate from the same generation.
                path = folder / "dev" / (k + ".json")
                if path.exists():
                    path.rename(
                        folder
                        / ("interrupted-" + str(time.time_ns()) + "-" + path.name)
                    )
                run(e, folder / "dev", [c], (arm,))
                save(folder / "moves" / (k + ".json"), ctl.log)
    rows = read_rows(folder / "dev")
    events = [v for k in rows for v in load(folder / "moves" / (k + ".json"))]
    summary = dict(
        metrics=metrics(rows),
        paired=compare({k: base[k] for k in rows}, rows),
        swaps=sum(v["rows"] > 0 for v in events),
        rows=sum(v["rows"] for v in events),
        bytes=sum(v["bytes"] for v in events),
        seconds=sum(v["seconds"] for v in events),
        active=max(v["active"] for v in events),
        peak=max(v["peak"] for v in events),
    )
    save(folder / "scores.json", summary)
    return summary


def experiment(e, root, data):
    base = read_rows(BASE / "reference/dev")
    cases = [
        next(c for c in suite() if c["family"] == f and "-02-" in c["id"])
        for f in (
            "math",
            "knowledge",
            "composition",
            "delegation",
            "inference",
            "programming",
            "planning",
            "language",
            "recovery",
            "ambiguity",
        )
    ]
    folder = root / "frontier" / "stages"
    for n, extra, policy in [
        (48, 0, "stage"),
        (32, 16, "stage"),
        (64, 0, "stage"),
        (48, 16, "stage"),
    ]:
        label = f"{policy}-{n}-{extra}"
        evaluate(e, base, folder / label, design(data, n, extra, policy), cases[:4])
    from stage_follow import investigate

    investigate(e, base, folder, data, cases)
