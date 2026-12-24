"""Stream the original BF16 banks through the lab's MLX reference layers."""

from pathlib import Path
import json
import sys
import time
import argparse
from collections import defaultdict
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "rcm_recovery"))
from common import KIT, P2, save, sha, load
from resources import guard, admit

sys.path.insert(0, str(P2))
from mlx_rcm_runtime import load_raw_backbone_mlx, eval_dense_moe_layer_mlx
from mlx_qwen4_ops import _topk_router_fp32
import mlx.core as mx
import mlx.nn as nn
from topia.protocol.tokenizer import load_topia_tokenizer
from qwen4_protocol_and_graders import NATIVE_TOOLS_SCHEMA
from cohorts import cohort, factors
from cases import BANDS, A, B, FRESH

OUT = HERE / "out"
INDEX = load(OUT / "model.index.json")["weight_map"]


def read(i, part):
    key = f"model.language_model.layers.{i}.mlp.experts.{part}_proj"
    n = int(INDEX[key].split("-")[1])
    path = OUT / f"weights/{n}.safetensors"
    for retry in range(60):
        if path.with_suffix(".sha256").exists():
            break
        if not retry:
            print("Waiting for verified shard", n, flush=True)
        time.sleep(10)
    else:
        raise RuntimeError(f"Awaiting verified shard {n}")
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        spec = json.loads(f.read(size))[key]
    assert spec["dtype"] == "BF16" and spec["shape"][0] == 256
    return np.memmap(
        path,
        dtype=np.uint16,
        mode="r",
        shape=tuple(spec["shape"]),
        offset=8 + size + spec["data_offsets"][0],
    )


def selected(i, part, idx):
    src = read(i, part)
    if len(idx) > 192:
        key = f"model.language_model.layers.{i}.mlp.experts.{part}_proj"
        bank = mx.load(str(src.filename))[key]
        arr = bank if len(idx) == 256 else bank[mx.array(idx)]
        mx.eval(arr)
        return arr
    # Reinterpret the unmodified BF16 bytes, avoiding a conversion through fp16.
    arr = mx.array(src[idx]).view(mx.bfloat16)
    mx.eval(arr)
    return arr


def routed(i, x, router, widths=None, check=False):
    ti, tw = _topk_router_fp32(x, router, 8)
    mx.eval(ti, tw)
    keep, mapping = np.unique(np.asarray(ti).flatten(), return_inverse=True)
    local = mx.array(mapping.reshape(ti.shape), dtype=mx.uint32)
    gu = selected(i, "gate_up", keep)
    g, u = mx.split(
        mx.gather_mm(x[:, None, None, :], mx.swapaxes(gu, -1, -2), rhs_indices=local),
        2,
        axis=-1,
    )
    act = (nn.silu(g) * u).astype(x.dtype)
    mx.eval(act)
    if not check and widths is None:
        del gu
    down = selected(i, "down", keep)
    if widths is not None:
        # Static norm-product channel ranking, recomputed only from weights.
        gw, uw = mx.split(gu, 2, axis=1)
        chunks = []
        for j in range(0, len(keep), 8):
            s = slice(j, j + 8)
            scores = (
                mx.sum(mx.square(gw[s].astype(mx.float32)), axis=2)
                * mx.sum(mx.square(uw[s].astype(mx.float32)), axis=2)
                * mx.sum(mx.square(down[s].astype(mx.float32)), axis=1)
            )
            chunks.append(mx.argsort(mx.argsort(-scores, axis=1), axis=1))
            mx.eval(chunks[-1])
        rank = mx.concatenate(chunks, axis=0)
        selected_mask = rank[local][:, :, None, :] < widths[:, None, None, None]
        filtered = mx.where(selected_mask, act, 0)
        mx.eval(filtered)
        act = filtered
        del gw, uw, gu
    per = mx.gather_mm(act, mx.swapaxes(down, -1, -2), rhs_indices=local).squeeze(2)
    y = mx.sum(per.astype(mx.float32) * tw[..., None], axis=1).astype(x.dtype)
    mx.eval(y)
    if check and widths is None:
        ref = eval_dense_moe_layer_mlx(x, router[mx.array(keep)], gu, down)
        if not mx.array_equal(y, ref).item():
            raise RuntimeError("MLX sparse dispatch mismatch")
    return y


class Lane:
    def __init__(
        self,
        name,
        item,
        prompt,
        model,
        *,
        layers=(),
        mode="zero",
        patch=None,
        width=512,
        corpus=None,
        pulse=False,
        cache=True,
    ):
        self.name = name
        self.item = item
        self.prompt = prompt
        self.ids = []
        self.layers = layers
        self.mode = mode
        self.patch = patch
        self.width = width
        self.corpus = corpus
        self.pulse = pulse
        self.cache = model.make_cache() if cache else [None] * 40
        self.done = False
        self.changes = []
        self.dist = []

    def update(self, tok, token, cap):
        self.done = token in tok.stop_ids
        if not self.done:
            self.ids.append(token)
        return dict(
            id=self.item["id"],
            ids=self.ids,
            raw=tok.decode(self.ids, skip_special_tokens=False),
            status="eos"
            if self.done
            else "cap_hit"
            if len(self.ids) >= cap
            else "running",
            prompt=self.prompt,
            changed_l2=self.changes,
            relative_pre_layer=self.dist,
            kl=self.kl,
            kl_to_own_parent=self.within,
            same_argmax_as_own_parent=self.same,
        )


def init(stabilize=True, paged=False):
    if paged:
        from paged import Paged

        mx.set_cache_limit(32 << 20)
        mx.set_memory_limit(4 << 30)
        return (
            Paged(stabilize),
            load_topia_tokenizer(KIT),
            mx.load(str(OUT / "directions.safetensors")),
        )
    admit()
    mx.set_cache_limit(96 << 20)
    model, cfg = load_raw_backbone_mlx(KIT.parent)
    assert (
        model.R == 40
        and model.structural_ple023 is None
        and model.hc_init_weights is None
    )
    if stabilize:
        for i, factor in enumerate((0.5, 0.25, 0, 0)):
            layer = model.layers[i].shared_expert.down_proj
            layer.weight = (layer.weight.astype(mx.float32) * factor).astype(
                mx.bfloat16
            )
    return (
        model,
        load_topia_tokenizer(KIT),
        mx.load(str(OUT / "directions.safetensors")),
    )


def hidden(model, ids):
    return mx.tile(
        model.lookup_embed(mx.array([ids], dtype=mx.int32)), (1, 1, model.HC)
    )


def forward(model, lanes, qs, first, *, end=40, check=False):
    # Independent variable-length states and caches, one bank read per layer.
    hs = [hidden(model, t.prompt if first else [t.ids[-1]]) for t in lanes]
    start = time.monotonic()
    for i in range(end):
        lay = model.layers[i]
        xs = []
        parts = []
        widths = []
        clean = {}
        for lane, h in zip(lanes, hs, strict=True):
            if first and lane.name == "base":
                clean[lane.item["id"]] = h[:, -1].astype(mx.float32)
            if first:
                ref = clean[lane.item["id"]]
                lane.dist.append(
                    mx.linalg.norm(h[:, -1].astype(mx.float32) - ref)
                    / mx.maximum(mx.linalg.norm(ref), 1.0e-9)
                )
            slot = lane.cache[i]
            a, res, inj = lay.attn_hc(h)
            ao = (
                lay.linear_attn(a, cache_slot=slot)
                if lay.linear_attn is not None
                else lay.self_attn(a, model.inv_freq, cache_slot=slot)
            )
            mi, pas, mix = lay.mlp_hc(
                res + (ao[:, :, None, :] * inj[:, :, :, None]).reshape(h.shape)
            )
            x = mi.reshape(-1, model.D)
            xs.append(x)
            widths.extend([lane.width if i in lane.layers else 512] * len(x))
            parts.append((pas, mix, lay.shared_expert(x)))
        sizes = np.cumsum([len(x) for x in xs]).tolist()[:-1]
        if i in A + B and any(t.corpus is not None for t in lanes):
            for c in range(2):
                if first:
                    states = mx.stack(
                        [
                            x[-1]
                            for x, t in zip(xs, lanes, strict=True)
                            if t.item.get("cal") == c
                        ]
                    ).astype(mx.float32)
                    d, p = factors(np.asarray(states))
                    qs[f"cal{i}_{c}"] = (mx.array(d), mx.array(p))
                d, p = qs[f"cal{i}_{c}"]
                for n, t in enumerate(lanes):
                    if t.corpus == c:
                        z = xs[n].astype(mx.float32)
                        xs[n] = (z - 0.5 * (z @ p.T) @ d.T).astype(xs[n].dtype)
        batch = mx.concatenate(xs, axis=0)
        y = routed(
            i,
            batch,
            lay.router_w,
            mx.array(widths) if min(widths) < 512 else None,
            check,
        )
        outputs = mx.split(y, sizes, axis=0) if sizes else [y]
        new = []
        signals = {}
        for t, (pas, mix, shared), out in zip(lanes, parts, outputs, strict=True):
            if first and t.name == "base":
                signals[t.item["id"]] = out
            if i in t.layers:
                raw = out
                if t.patch == i:
                    if not first:
                        raise ValueError("Clean replay is a prefill diagnostic only")
                    out = signals[t.item["id"]]
                elif t.mode == "zero":
                    out = mx.zeros_like(out)
                elif t.mode != "thin":
                    q = qs[f"{i + 20}.high" if t.mode == "wrong" else f"{i}.{t.mode}"]
                    x = raw.astype(mx.float32)
                    proj = (x @ q) @ q.T
                    if t.pulse:
                        proj = proj * (
                            0.1
                            * mx.linalg.norm(x, axis=-1, keepdims=True)
                            / mx.maximum(
                                mx.linalg.norm(proj, axis=-1, keepdims=True), 1e-12
                            )
                        )
                    out = (x - proj).astype(raw.dtype)
                if first:
                    if t.mode == "thin":
                        # Whole-path difference on the same clean input prompt.
                        raw = signals[t.item["id"]]
                    t.changes.append(
                        mx.linalg.norm(raw.astype(mx.float32) - out.astype(mx.float32))
                    )
            total = (shared.astype(mx.float32) + out.astype(mx.float32)).astype(
                model.dtype
            )
            new.append(
                pas + (total[None, :, None, :] * mix[:, :, :, None]).reshape(pas.shape)
            )
        hs = new
        mx.eval(hs, [t.cache[i] for t in lanes if t.cache[i] is not None])
        if first:
            mx.eval([t.dist for t in lanes], [t.changes for t in lanes])
        if first and i % 5 == 4:
            print(
                "L",
                i,
                "elapsed",
                round(time.monotonic() - start, 1),
                "active GiB",
                round(mx.get_active_memory() / 2**30, 2),
                flush=True,
            )
        if i % 10 == 9 and model.layers is not model:
            guard()
    logits = model.project_logits(
        model.final_mixer(mx.concatenate([h[:, -1:] for h in hs], axis=0))
    )[:, 0].astype(mx.float32)
    if first:
        refs = {}
        for t, row in zip(lanes, logits, strict=True):
            lp = row - mx.logsumexp(row)
            key = t.item["id"]
            if t.name == "base":
                refs[key] = lp
            t.kl = mx.sum(mx.exp(refs[key]) * (refs[key] - lp)).item()
            if t.corpus is not None and t.width == 512:
                refs[key, t.corpus] = lp
            anchor = refs[key] if t.corpus is None else refs[key, t.corpus]
            t.within = mx.sum(mx.exp(anchor) * (anchor - lp)).item()
            t.same = bool((mx.argmax(anchor) == mx.argmax(lp)).item())
            t.dist = [v.item() for v in t.dist]
            t.changes = [v.item() for v in t.changes]
    return mx.argmax(logits, axis=-1).tolist()


def study(args):
    model, tok, qs = init(args.experiment != "pure", args.paged)
    arms = {"base": {}}
    if args.experiment in ("bands", "trace"):
        arms.update({k: dict(layers=v) for k, v in BANDS.items()})
    if args.experiment == "trace":
        for i in A + B:
            arms[f"restore_{i}"] = dict(layers=tuple(j for j in A + B if i != j))
            arms[f"replay_{i}"] = dict(layers=A + B, patch=i)
        for mode in ("high", "low", "random", "wrong"):
            for k, v in BANDS.items():
                arms[k + "_" + mode] = dict(layers=v, mode=mode)
    if args.experiment == "shrink":
        for width in (384, 256, 128, 64, 32):
            for k, v in BANDS.items():
                arms[k + "_" + str(width)] = dict(layers=v, width=width, mode="thin")
    if args.experiment == "coupled":
        for mode in ("high", "low", "random", "wrong"):
            for k, v in BANDS.items():
                arms[k + "_" + mode] = dict(layers=v, mode=mode, pulse=True)
        arms["joint"] = dict(layers=A + B)
        for restore in [
            (17,),
            (18,),
            (19,),
            (17, 18),
            (17, 19),
            (18, 19),
            (17, 18, 19),
            (14, 17),
        ]:
            arms["restore_" + "_".join(map(str, restore))] = dict(
                layers=tuple(i for i in A + B if i not in restore)
            )
    if args.experiment == "cross":
        for c in (None, 0, 1):
            for w in (512, 384, 256, 128, 64, 32):
                if c is None and w == 512:
                    continue
                arms[f"corpus{c}_{w}"] = dict(
                    layers=A + B, mode="thin", width=w, corpus=c
                )
    lanes = []
    if args.experiment == "cross":
        for c in range(2):
            for j, q in enumerate(cohort(c)):
                ids = tok.encode_chat(
                    [dict(role="user", content=q)], reasoning_effort="off"
                )
                lanes.append(
                    Lane(
                        "base", dict(id=f"cal_{c}_{j}", cal=c), ids, model, cache=False
                    )
                )
    for item in [FRESH[n] for n in args.items]:
        ids = tok.encode_chat(
            [dict(role="user", content=item["q"])],
            tools=NATIVE_TOOLS_SCHEMA if item.get("tools") else None,
            reasoning_effort="off",
        )
        for name, kwargs in arms.items():
            lanes.append(Lane(name, item, ids, model, cache=args.cap > 1, **kwargs))
    result = dict(
        script=sha(Path(__file__)),
        backbone=sha(KIT.parent / "qwen4_backbone_1.81B_bf16.safetensors"),
        shards={
            p.stem: p.read_text() for p in sorted((OUT / "weights").glob("*.sha256"))
        },
        options=vars(args),
        arms=arms,
        rows=defaultdict(dict),
        seconds=[],
    )
    path = OUT / f"stream_{args.tag}.json"
    if path.exists():
        raise ValueError("Use a fresh output tag")
    print("Prepared", len(lanes), "lanes", flush=True)
    for step in range(args.cap):
        if step and args.paged and not args.disk_only:
            # Cache a bounded subset of attention weights for decode.
            model.warm = True
        start = time.monotonic()
        next_tokens = forward(
            model, lanes, qs, step == 0, end=args.end, check=args.check
        )
        for t, token in zip(lanes, next_tokens, strict=True):
            if "cal" in t.item:
                t.done = True
                continue
            result["rows"][t.name][t.item["id"]] = t.update(tok, token, args.cap)
        if step == 0 and args.experiment == "cross":
            data = {
                f"{k}_{n}": a
                for k, v in qs.items()
                if k.startswith("cal")
                for n, a in enumerate(v)
            }
            mx.save_safetensors(str(path.with_suffix(".safetensors")), data)
            result["factors"] = sha(path.with_suffix(".safetensors"))
        result["seconds"].append(round(time.monotonic() - start, 2))
        result["shards"] = {
            p.stem: p.read_text() for p in sorted((OUT / "weights").glob("*.sha256"))
        }
        result["peak"] = mx.get_peak_memory()
        save(path, result)
        lanes = [t for t in lanes if not t.done]
        print("step", step + 1, result["seconds"][-1], "active", len(lanes), flush=True)
        if not lanes:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "experiment",
        choices=["coupled", "cross", "pure", "stabilized", "trace", "bands", "shrink"],
    )
    p.add_argument("tag")
    p.add_argument("--items", nargs="+", type=int, default=[0, 2, 4, 7, 8])
    p.add_argument("--cap", type=int, default=64)
    p.add_argument("--end", type=int, default=40)
    p.add_argument("--check", action="store_true")
    p.add_argument("--paged", action="store_true")
    p.add_argument("--disk-only", action="store_true")
    a = p.parse_args()
    if a.experiment == "trace" or a.end < 40:
        assert a.cap == 1
    study(a)
