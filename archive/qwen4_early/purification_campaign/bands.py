"""Middle-band factorial, functional restoration and clean-signal patching."""

from contextlib import contextmanager
from pathlib import Path
import torch
from safetensors.torch import load_file
from atlas import Intervention
from cases import A, B, BANDS, FRESH, EXCLUDED
from compress import ranked
from blind import paired as paired_ci
from measure_live import chat, encode, NATIVE_TOOLS_SCHEMA, fresh


def contrasts(raw):
    ref, a, b, j = (raw[k] for k in ("base", "early", "middle", "joint"))
    return {k: j[k] - a[k] - b[k] + ref[k] for k in ref}


def comparisons(ref, trial, include_excluded=False):
    if ref.keys() != trial.keys() or not ref:
        raise ValueError("unmatched answers")
    omitted = (
        {} if include_excluded else {k: v for k, v in EXCLUDED.items() if k in ref}
    )
    ref = {k: v for k, v in ref.items() if k not in omitted}
    trial = {k: v for k, v in trial.items() if k not in omitted}
    if not ref:
        raise ValueError("no eligible comparisons")
    paired = {}
    for k, r in ref.items():
        c = trial[k]
        if c["domain"] != r["domain"]:
            raise ValueError("domain mismatch")
        row = paired.setdefault(
            r["domain"], dict(base=0, candidate=0, wins=0, losses=0, total=0)
        )
        row["total"] += 1
        row["base"] += int(r["ok"])
        row["candidate"] += int(c["ok"])
        row["wins"] += int(c["ok"] and not r["ok"])
        row["losses"] += int(r["ok"] and not c["ok"])
    for domain, row in paired.items():
        row["interval_95"] = paired_ci(
            [(ref[k]["ok"], trial[k]["ok"]) for k in ref if ref[k]["domain"] == domain]
        )["paired_hoeffding_95"]
    # An already broken parent does not establish an equal-capability floor.
    usable = all(r["base"] > 0 for k, r in paired.items() if k != "fact")
    ok = usable and all(r["base"] <= r["candidate"] for r in paired.values())
    ok = ok and all(
        c["stop"] == "eos" and (c["domain"] != "fact" or c["ok"])
        for c in trial.values()
    )
    return dict(
        excluded=omitted,
        overall=paired_ci([(ref[k]["ok"], trial[k]["ok"]) for k in ref]),
        domains=paired,
        informative_parent=usable,
        development_only_pass=ok,
    )


class Patch(Intervention):
    needs_layer_residuals = True

    def __init__(
        self, engine, layers, strength=1.0, *, patch=None, basis=None, pulse=False
    ):
        super().__init__(engine, [(i, "moe") for i in layers], strength)
        self.patch = patch or {}
        self.pulse = pulse
        self.basis = basis or {}
        self.store = {}
        self.tracing = False

    def identity_expected(self, i, component, name):
        # The first clean write must exactly match its input trajectory.
        return super().identity_expected(i, component, name) or (
            i in self.patch and i == min(self.z_moe)
        )

    def on_layer_residual(self, L, h_4d, final_mixer, exact_m1):
        if self.tracing:
            self.states.append(h_4d[self.batch, self.last].float().clone())

    def attenuate(self, layer, component, x, name="out"):
        if self.tracing and self.strength == 0:
            self.store[layer] = x.clone()
        if layer in self.patch or layer in self.basis:
            if layer in self.patch:
                y = self.patch[layer]
                assert y.shape == x.shape and self.tracing
            else:
                q = self.basis[layer]
                proj = (x.float() @ q) @ q.T
                if self.pulse:
                    proj = proj * (
                        0.1
                        * x.float().norm(dim=-1, keepdim=True)
                        / proj.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    )
                y = (x.float() - proj).to(x.dtype)
            key = (layer, component, name)
            self.hits[key] += 1
            self.energy[key] = self.energy[key] + (y.float() - x.float()).square().sum()
            return y
        return super().attenuate(layer, component, x, name)

    def trace(self, engine, ids, mask):
        self.states = []
        self.tracing = True
        self.batch = torch.arange(len(ids), device=ids.device)
        self.last = mask.long().sum(-1) - 1
        try:
            r = engine.forward_batch(
                ids,
                mask,
                hooks=self,
                exact_m1=False,
                need_stats=False,
                return_h_4d=True,
            )
            self.states.append(r["h_4d"][self.batch, self.last].float())
            logits = engine.project_logits_exact(
                r["h_fin"][self.batch, self.last], exact_m1=False
            ).float()
            return torch.stack(self.states, 1), logits.log_softmax(-1)
        finally:
            self.tracing = False


def distance(before, after):
    h, p = before
    z, q = after
    rms = (z - h).norm(dim=-1) / h.norm(dim=-1).clamp_min(1.0e-9)
    kl = (p.exp() * (p - q)).sum(-1)
    if not (rms.isfinite().all() and kl.isfinite().all()):
        raise ValueError("nonfinite trace")
    return dict(
        pre_layer_relative=rms.tolist(),
        kl=kl.tolist(),
        argmax_changed=(p.argmax(-1) != q.argmax(-1)).tolist(),
    )


@contextmanager
def narrow(engine, layers, orders, width):
    # Preserve the original BF16 kernel and router. Mask discarded down columns
    # instead of fitting a replacement or holding 10 duplicate banks on device.
    backups = {}
    try:
        for i in layers:
            w = engine.moe_bf16[i].down_proj
            if not 0 < width < w.shape[-1]:
                raise ValueError("invalid width")
            backups[i] = w.detach().to(device="cpu", copy=True)
            drop = torch.as_tensor(
                orders[i][:, width:].copy(), device=w.device, dtype=torch.long
            )
            w.scatter_(2, drop[:, None, :].expand(-1, w.shape[1], -1), 0.0)
            if w.gather(2, drop[:, None, :].expand(-1, 1, -1)).count_nonzero():
                raise RuntimeError("mask failed")
        yield
    finally:
        for i, original in backups.items():
            w = engine.moe_bf16[i].down_proj
            w.copy_(original)
        if not all(
            torch.equal(
                engine.moe_bf16[i].down_proj.cpu().view(torch.uint8),
                t.view(torch.uint8),
            )
            for i, t in backups.items()
        ):
            raise RuntimeError("band restore failed")


def frontier(rows):
    result = {}
    for band in BANDS:
        result[band] = {}
        for parent in ("stabilized", "purified"):
            trials = [
                r
                for r in rows
                if r.get("band") == band
                and r["parent"] == parent
                and r.get("kind") == "budget"
            ]
            widths = {r["width"] for r in trials}
            if widths != {0, 32, 64, 128, 256, 384, 512}:
                raise ValueError("incomplete matched grid")
            viable = [
                r["projection_params"]
                for r in trials
                if r["paired"]["development_only_pass"]
            ]
            result[band][parent] = min(viable, default=None)
    return result


@torch.no_grad()
def run(engine, screen, emit, parents, out):
    directions = load_file(
        Path(__file__).parent / "out/directions.safetensors", device=str(engine.device)
    )
    seqs = [
        encode(
            engine.tokenizer,
            chat(c["q"]),
            tools=NATIVE_TOOLS_SCHEMA if c.get("tools") else None,
        )
        for c in FRESH
    ]
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(s) for s in seqs], batch_first=True
    ).to(engine.device)
    mask = (
        torch.arange(ids.size(1), device=engine.device)[None, :]
        < torch.tensor(list(map(len, seqs)), device=engine.device)[:, None]
    ).long()
    for parent, create in parents.items():
        with create():
            prefix = "bands_" + parent + "_"
            raw = {"base": screen(None)}
            base = fresh(engine, None, prefix + "base", out)
            identity = Patch(engine, A + B, 0.0)
            before = identity.trace(engine, ids, mask)
            identity.assert_verified()
            if screen(identity) != raw["base"]:
                raise RuntimeError("identity drift")

            def measure(name, hook, kind="ablation", generate=True, **extra):
                label = prefix + name
                metrics = screen(hook) if not hook.patch else None
                change = distance(before, hook.trace(engine, ids, mask))
                results = fresh(engine, hook, label, out) if generate else None
                proof = hook.assert_verified()
                emit(
                    dict(
                        label=label,
                        parent=parent,
                        kind=kind,
                        metrics=metrics,
                        trace=change,
                        proof=proof,
                        live=results,
                        paired=comparisons(base, results) if generate else None,
                        **extra,
                    )
                )
                return metrics

            for band, layers in BANDS.items():
                raw[band] = measure(
                    band,
                    Patch(engine, layers),
                    "budget",
                    band=band,
                    width=0,
                    projection_params=0,
                )
                emit(
                    dict(
                        label=prefix + band + "_512",
                        parent=parent,
                        kind="budget",
                        band=band,
                        width=512,
                        projection_params=len(layers) * 256 * 512 * 2048 * 3,
                        paired=comparisons(base, base),
                        live=base,
                        metrics=raw["base"],
                    )
                )
            emit(
                dict(
                    label=prefix + "interaction",
                    parent=parent,
                    kind="interaction",
                    difference=contrasts(raw),
                )
            )
            for i in A + B:
                measure(
                    f"restore_{i}",
                    Patch(engine, [j for j in A + B if j != i]),
                    "restore",
                    layer=i,
                )
                measure(
                    f"replay_{i}",
                    Patch(engine, A + B, patch={i: identity.store[i]}),
                    "clean_signal",
                    False,
                    layer=i,
                )
            for keep in ((17, 18), (17, 19), (18, 19), (17, 18, 19), (14, 17)):
                measure(
                    "restore_" + "_".join(map(str, keep)),
                    Patch(engine, [j for j in A + B if j not in keep]),
                    "coupled",
                    restored=list(keep),
                )
            for mode in ["high", "low", "random", "wrong"]:
                for band, layers in BANDS.items():
                    qs = {
                        i: directions[
                            f"{i + 20}.high" if mode == "wrong" else f"{i}.{mode}"
                        ]
                        for i in layers
                    }
                    measure(
                        band + "_" + mode,
                        Patch(engine, layers, basis=qs),
                        "direction",
                        band=band,
                        mode=mode,
                        rank=128,
                    )
                    measure(
                        band + "_pulse_" + mode,
                        Patch(engine, layers, basis=qs, pulse=True),
                        "matched_pulse",
                        False,
                        band=band,
                        mode=mode,
                        rank=128,
                    )
            orders = {i: ranked(engine.moe_bf16[i], "gram", i)[1] for i in A + B}
            for width in (384, 256, 128, 64, 32):
                for band, layers in BANDS.items():
                    label = prefix + band + "_" + str(width)
                    with narrow(engine, layers, orders, width):
                        results = fresh(engine, None, label, out)
                        metrics = screen(None)
                    if screen(None) != raw["base"]:
                        raise RuntimeError("restored scores changed")
                    emit(
                        dict(
                            label=label,
                            parent=parent,
                            kind="budget",
                            band=band,
                            width=width,
                            projection_params=len(layers) * 256 * width * 2048 * 3,
                            live=results,
                            paired=comparisons(base, results),
                            metrics=metrics,
                        )
                    )
