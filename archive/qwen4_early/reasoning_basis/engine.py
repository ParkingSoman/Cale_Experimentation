"""Paged 40-layer MLX intervention engine. Each lane has private recurrent state."""

import time
import functools
from lab import MAC, provenance
from resources import guard, admit
import numpy as np
import stream_m5 as stream
from mlx_qwen4_ops import NF4_LEVELS_NP, _topk_router_fp32
import mlx.core as mx
import mlx.nn as nn

BF, F = mx.bfloat16, mx.float32


@functools.lru_cache(maxsize=80)
def nfbank(i):
    import json

    p = MAC / f"teacher_quarry_nf4/quarry_L{i:02d}.safetensors"
    with p.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        h = json.loads(f.read(n))

    def read(v):
        return np.memmap(
            p,
            mode="r",
            offset=8 + n + v["data_offsets"][0],
            dtype={
                "U8": "u1",
                "F16": "f2",
                "BF16": "u2",
                "I32": "i4",
                "I64": "i8",
                "F32": "f4",
            }[v["dtype"]],
            shape=tuple(v["shape"]),
        )

    assert int(read(h["group_size"]).item()) == 64
    return {
        k: (read(v), v["dtype"])
        for k, v in h.items()
        if k.endswith(("_packed", "_scales"))
    }


def selected_nf(i, key, idx):
    tensors = nfbank(i)
    lut = mx.array(NF4_LEVELS_NP, dtype=F)
    pieces = []
    for offset in range(0, len(idx), 8):
        ids = idx[offset : offset + 8]
        packed = mx.array(tensors[key + "_packed"][0][ids])
        ss, kind = tensors[key + "_scales"]
        scale = mx.array(ss[ids])
        if kind == "BF16":
            scale = scale.view(BF)
        codes = mx.stack([packed & 15, packed >> 4], axis=-1).reshape(*scale.shape, 64)
        w = (lut[codes.astype(mx.int32)] * scale.astype(F)[..., None]).astype(BF)
        pieces.append(w.reshape(*scale.shape[:-1], -1))
        mx.eval(pieces[-1])
    return mx.concatenate(pieces)


def routed(i, x, router, precision, packed=None):
    ti, tw = _topk_router_fp32(x, router, 8)
    mx.eval(ti, tw)
    ids, remap = np.unique(np.asarray(ti).flatten(), return_inverse=True)
    local = mx.array(remap.reshape(ti.shape), dtype=mx.uint32)
    fetch = stream.selected if precision == "bf16" else selected_nf
    gu = fetch(i, "gate_up", ids)
    gate, up = mx.split(
        mx.gather_mm(x[:, None, None, :], gu.swapaxes(-1, -2), rhs_indices=local),
        2,
        axis=-1,
    )
    act = (nn.silu(gate) * up).astype(BF)
    mx.eval(act)
    del gu, gate, up
    dn = fetch(i, "down", ids) if packed is None else packed.down(i, ids)
    values = mx.gather_mm(act, dn.swapaxes(-1, -2), rhs_indices=local).squeeze(2)
    out = mx.sum(values.astype(F) * tw[..., None], axis=1).astype(BF)
    mx.eval(out)
    return out


def lift(z, q):
    if q is None:
        return z
    return (z.astype(F) @ q.T).astype(BF)


def encode(x, q):
    if q is None:
        return x
    return (x.astype(F) @ q).astype(BF)


def add(z, y, g):
    return z + y[:, :, None, :] * g[:, :, :, None]


class Lane:
    def __init__(self, ids, parent="stable", basis=None, edit=None, packed=None):
        self.ids = ids
        self.parent = parent
        self.basis = basis
        self.edit = edit
        self.cache = [{} for _ in range(40)]
        self.packed = packed
        self.trace = []
        self.generated = []
        self.done = False

    def q(self, i):
        if self.basis is None:
            return None
        return self.basis[i if len(self.basis) > 1 else 0]


def save_prefill(path, layer, hs, lanes):
    """Capture only finished layers. Prompt-only tracing never needs old KV state."""
    if not layer:
        return
    arrays = {f"h-{j}": h for j, h in enumerate(hs)}
    arrays["layer"] = mx.array(layer)
    for key in lanes[0].trace[0]:
        arrays["trace-" + key] = mx.stack(
            [mx.stack([r[key] for r in t.trace]) for t in lanes]
        )
    tmp = path.with_suffix(".tmp.safetensors")
    mx.save_safetensors(str(tmp), arrays)
    tmp.replace(path)


def restore_prefill(path, lanes):
    arrays = mx.load(str(path))
    layer = int(arrays.pop("layer").item())
    hs = [arrays.pop(f"h-{j}") for j in range(len(lanes))]
    for j, t in enumerate(lanes):
        if hs[j].shape[:3] != (1, len(t.ids), 4):
            raise ValueError("different prompt group")
        t.trace = [{k[6:]: v[j, i] for k, v in arrays.items()} for i in range(layer)]
    return layer, hs


class Engine:
    def __init__(self, precision="bf16", wait=False):
        if wait:
            admit()
        guard()
        self.precision = precision
        self.identity = provenance(precision)
        self.model, self.tokenizer, _ = stream.init(False, True)
        self.model.warm = True
        self.head = None

    def tokens(self, text, tools=None):
        return self.tokenizer.encode_chat(
            [dict(role="user", content=text)] if isinstance(text, str) else text,
            reasoning_effort="off",
            tools=tools,
        )

    def step(
        self, lanes, first, record=False, progress=False, logits=True, resume=None
    ):
        guard()
        model = self.model
        start = time.monotonic()
        hs = []
        for t in lanes:
            ids = mx.array([t.ids if first else [t.generated[-1]]], dtype=mx.int32)
            e = (
                encode(model.lookup_embed(ids), t.q(0))
                if t.packed is None
                else t.packed.embed(ids)
            )
            hs.append(mx.tile(e[:, :, None, :], (1, 1, 4, 1)))
        packed = lanes[0].packed
        assert all(t.packed is packed for t in lanes)
        if packed is not None and self.precision != "bf16":
            raise ValueError("Only BF16 exports")
        start_layer = 0
        if resume:
            if not first or not record or logits or any(t.edit for t in lanes):
                raise ValueError("resume is limited to independent discovery traces")
            if resume.exists():
                start_layer, hs = restore_prefill(resume, lanes)
                print("resuming discovery at layer", start_layer, flush=True)
        for i in range(start_layer, 40):
            try:
                if i % 4 == 0:
                    guard()
                layer = model[i]
            except RuntimeError:
                if resume and i > start_layer:
                    save_prefill(resume, i, hs, lanes)
                raise
            if packed is not None:
                layer = packed.layer(layer, i)
            xs, parts = [], []
            for t, z in zip(lanes, hs, strict=True):
                q = t.q(i)
                if i and q is not t.q(i - 1):
                    z = encode(lift(z, t.q(i - 1)), q)
                h = lift(z, q).reshape(1, -1, 8192)
                a, _, inj = layer.attn_hc(h)
                slot = t.cache[i]
                ao = (
                    layer.linear_attn(a, cache_slot=slot)
                    if layer.linear_attn is not None
                    else layer.self_attn(a, model.inv_freq, cache_slot=slot)
                )
                za = add(z, ao if packed else encode(ao, q), inj)
                m, _, mix = layer.mlp_hc(lift(za, q).reshape(1, -1, 8192))
                x = m.reshape(-1, 2048)
                sh = layer.shared_expert(x)
                if t.parent == "stable" and i < 4:
                    sh = (sh.astype(F) * (0.5, 0.25, 0, 0)[i]).astype(BF)
                xs.append(x)
                parts.append((za, sh, mix, ao, inj, a))
            x = mx.concatenate(xs)
            y = routed(i, x, layer.router_w, self.precision, packed)
            offsets = np.cumsum([len(v) for v in xs]).tolist()[:-1]
            ys = mx.split(y, offsets) if offsets else [y]
            hs = []
            for t, (za, sh, mix, ao, inj, a), v, out in zip(
                lanes, parts, xs, ys, strict=True
            ):
                q = t.q(i)
                total = (out.astype(F) + sh.astype(F)).astype(BF)
                z = add(za, (total if packed else encode(total, q))[None], mix)
                if t.edit is not None:
                    z = t.edit(i, z, q, first)
                hs.append(z)
                if record:
                    scores = v[-1].astype(F) @ layer.router_w.astype(F).T
                    top = mx.argsort(-scores)[:9]
                    state = t.cache[i].get("rec_state")
                    # Difference relative to zero initialization on a fresh prefill.
                    rec = (
                        mx.linalg.norm(state.astype(F))
                        if state is not None
                        else mx.array(0.0)
                    )
                    row = dict(
                        residual=lift(z[0, -1], q),
                        attention=ao[0, -1],
                        routed=out[-1],
                        shared=sh[-1],
                        gates=mx.stack([inj[0, -1], mix[0, -1]]),
                        read=mx.stack([a[0, -1], v[-1]]),
                        ids=top,
                        margin=scores[top[7]] - scores[top[8]],
                        recurrent_norm=rec,
                    )
                    # Snapshot compact summaries only, never retain views of old token buffers.
                    if state is not None:
                        row["rec_heads"] = mx.sqrt(
                            mx.sum(state[0].astype(F) ** 2, axis=(-1, -2))
                        )
                    else:
                        row["rec_heads"] = mx.zeros((32,))
                    t.trace.append(row)
            mx.eval(hs, [t.cache[i] for t in lanes])
            if record:
                for name in lanes[0].trace[-1]:
                    block = mx.stack([t.trace[-1][name] for t in lanes])
                    mx.eval(block)
                    for j, t in enumerate(lanes):
                        t.trace[-1][name] = block[j]
            if not logits:
                for t in lanes:
                    t.cache[i].clear()
            if progress and i % 5 == 4:
                print(
                    f"L{i} {time.monotonic() - start:.1f}s, {mx.get_active_memory() / 2**30:.2f} GiB",
                    flush=True,
                )
        if not logits:
            return
        last = mx.concatenate(
            [
                lift(z[:, -1:], t.q(39)).reshape(1, 8192)
                for t, z in zip(lanes, hs, strict=True)
            ]
        )
        final = model.final_mixer(last[:, None, :])
        if self.head is None:
            from paged import FILE

            self.head = mx.load(str(FILE))["lm_head.weight"]
        result = (final[:, 0] @ self.head.T).astype(F)
        mx.eval(result)
        return result

    def generate(self, lanes, cap, callback=None, record=False, restart=None):
        first_step = 0
        if restart and restart.exists():
            snap = mx.load(str(restart))
            first_step = int(snap.pop("step").item())
            for j, t in enumerate(lanes):
                t.generated = snap.pop(f"ids{j}").tolist()
                t.done = bool(snap.pop(f"done{j}").item())
            for name, v in snap.items():
                j, i, k = name.split("/")
                lanes[int(j)].cache[int(i)][k] = v
        alive = [t for t in lanes if not t.done]
        for step in range(first_step, cap):
            if not alive:
                break
            previous = (
                [[slot.copy() for slot in t.cache] for t in lanes] if restart else None
            )
            try:
                scores = self.step(alive, step == 0, record and step == 0, step == 0)
            except RuntimeError:
                if restart and step:
                    snap = {"step": mx.array(step)}
                    for j, t in enumerate(lanes):
                        snap[f"ids{j}"] = mx.array(t.generated, dtype=mx.int32)
                        snap[f"done{j}"] = mx.array(int(t.done))
                        for i, slot in enumerate(previous[j]):
                            for k, v in slot.items():
                                snap[f"{j}/{i}/{k}"] = v
                    tmp = restart.with_suffix(".tmp.safetensors")
                    mx.save_safetensors(str(tmp), snap)
                    tmp.replace(restart)
                raise
            del previous
            for t, k in zip(alive, mx.argmax(scores, axis=-1).tolist(), strict=True):
                if k in self.tokenizer.stop_ids:
                    t.done = True
                    t.cache.clear()
                else:
                    t.generated.append(k)
            if callback:
                callback(step)
            alive = [t for t in alive if not t.done]
        return [self.reply(t) for t in lanes]

    def reply(self, t):
        return dict(
            text=self.tokenizer.decode(t.generated, skip_special_tokens=False),
            eos=t.done,
            tokens=t.generated,
        )
