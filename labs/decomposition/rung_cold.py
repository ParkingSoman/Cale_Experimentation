"""PLE and vocabulary interventions, export from the packed model and parent-free reload."""

import argparse
from pathlib import Path
import shutil
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from fast import Fast, backend, ROOT
from runtime import load_topia_tokenizer, guard
from tree_run import save, load, sha, worker
from rung_math import HOME
from rung_pack import Packed
from rung_run import build, freeze
from rung_long import long_work


def protocol():
    # Reuse the exporter’s *index* only. All numerical tensors come from the M5 checkpoint.
    from safetensors import safe_open

    path = (
        Path(__file__).resolve().parents[1]
        / "rcm_recovery/out/weights/aimer_256x16.safetensors"
    )
    assert load(path.with_suffix(".manifest.json"))["protocol_only"]
    with safe_open(path, framework="np") as f:
        keep = f.get_tensor("embed_corebpe_raw.sub_to_orig")
        assert np.array_equal(keep, f.get_tensor("lm_head_corebpe_raw.sub_to_orig"))
    assert len(np.unique(keep)) == 32768 and set(range(256)) <= set(keep)
    return keep.astype("i")


def shrink_vocab(e, keep):
    for op in (e.model.model.embed_tokens, e.model.lm_head):
        for field in ("weight", "scales", "biases"):
            if field in op:
                op[field] = op[field][mx.array(keep)]
                mx.eval(op[field])


def remove_ple(e):
    model = e.model.model
    for i in model._ple_layer_ids:
        del model.layers[i]["ple"]
    model._ple_layer_ids = ()


class Compact(Fast):
    """Keep protocol IDs external and internal embedding rows contiguous."""

    def __init__(self, owner, path, keep, identity, ple=None):
        self.owner = owner
        self.model = owner.language_model
        self.ple = ple
        self.tok = load_topia_tokenizer(path)
        self.identity = identity
        self.steps = []
        self.net = self
        self.effort = "off"
        self.keep = keep
        if keep is not None:
            import tiktoken

            assert self.tok.kind == "tiktoken"
            old = self.tok._backend
            wanted = set(keep.tolist())
            assert set(self.tok.stop_ids) <= wanted
            ranks = {k: v for k, v in old._mergeable_ranks.items() if v in wanted}
            self.tok._backend = tiktoken.Encoding(
                name="protocol",
                pat_str=old._pat_str,
                mergeable_ranks=ranks,
                special_tokens={
                    k: v for k, v in old._special_tokens.items() if v in wanted
                },
            )
            inv = np.full(248320, -1, "i")
            inv[keep] = np.arange(len(keep))
            self.inv = inv
        raw = self.tok.encode_chat

        def encode(*a, **kw):
            kw["reasoning_effort"] = self.effort
            return raw(*a, **kw)

        self.tok.encode_chat = encode

    def generate_batched(self, seqs, batch_size, max_new_tokens):
        from mlx_lm.generate import generate_step

        assert batch_size == len(seqs) == 1
        ids = np.asarray(seqs[0], "i")
        if self.keep is not None:
            idx = self.inv[ids]
            if np.any(idx < 0):
                raise ValueError("missing protocol ID")
            # PLE reads original vocabulary ids, even with a shortened dictionary.
            ids = idx

        external = (
            mx.array(self.keep)
            if self.keep is not None and self.ple is not None
            else None
        )

        def step(x, cache):
            if external is not None:
                x = external[x]
            return self.model(x, cache=cache, logits_to_keep=1).logits

        gen = []
        t = time.monotonic()
        stop = "cap_hit"
        for token, _ in generate_step(
            mx.array(ids),
            step,
            prompt_cache=self.model.make_cache(),
            max_tokens=max_new_tokens,
            prefill_step_size=512,
        ):
            if not gen:
                start = time.monotonic()
            if self.keep is not None:
                token = int(self.keep[token])
            if token in self.tok.stop_ids:
                stop = "eos"
                break
            gen.append(token)
        mx.synchronize()
        elapsed = max(time.monotonic() - start, 1e-6)
        print("tokens", len(gen), stop, "seconds", round(elapsed, 2), flush=True)
        return [
            dict(
                gen_ids=gen,
                text=self.tok.decode(gen, skip_special_tokens=False),
                n_gen=len(gen),
                stop_reason=stop,
                prefill_s=start - t,
                decode_s=elapsed,
                batch_tok_per_s=len(gen) / elapsed,
            )
        ]


def collect(e):
    assert not e.model.model._ple_layer_ids
    t = dict(tree_flatten(e.owner.parameters()))
    assert not any(".ple." in k or ".switch_mlp." in k for k in t)
    formats = {}
    for k, m in e.owner.named_modules():
        if hasattr(m, "scales") and hasattr(m, "bits") and k + ".weight" in t:
            formats[k] = dict(group_size=m.group_size, bits=m.bits, mode=m.mode)
    bankfmt = []
    for i, b in enumerate(e.model.model.layers):
        op = b.mlp.switch_mlp
        bankfmt.append(op.formats)
        t.update({f"bank.{i}.{k}": v for k, v in op.tensors.items()})
    parameters = extras = metadata = 0
    for k, v in t.items():
        if k.endswith(".offsets"):
            metadata += v.size
        elif k.endswith((".scales", ".biases")):
            extras += v.size
        elif k.endswith(".weight") and k[:-7] + ".scales" in t:
            if k.startswith("bank."):
                _, i, op, _ = k.split(".")
                fmt = bankfmt[int(i)][op]
            else:
                fmt = formats[k[:-7]]
            parameters += v.size * 32 // fmt["bits"]
        else:
            parameters += v.size
    return t, dict(
        coefficients=parameters,
        affine_scalars=extras,
        offsets=metadata,
        formats=formats,
        bank_formats=bankfmt,
        tensor_bytes=sum(x.nbytes for x in t.values()),
    )


def export(e, path, keep):
    path.mkdir(parents=True, exist_ok=True)
    if (path / "manifest.json").exists():
        raise FileExistsError(path)
    cfg = load(ROOT / "config.json")
    cfg["text_config"].update(ple_layer_ids=[], vocab_size=len(keep))
    t, meta = collect(e)
    print("export", {k: v for k, v in meta.items() if isinstance(v, int)}, flush=True)
    guard(need=meta["tensor_bytes"] + 16 * 2**20, path=path)
    save(path / "config.json", cfg)
    np.save(path / "ids.npy", keep)
    for name in ("encoding_qwen4.py", "tiktoken.model", "tokenizer_config.json"):
        shutil.copyfile(ROOT / name, path / name)
    mx.save_safetensors(str(path / "model.safetensors"), t)
    files = {f.name: sha(f) for f in path.iterdir() if f.is_file()}
    save(path / "manifest.json", dict(**meta, files=files, source=e.identity))
    print("disk bytes", sum(f.stat().st_size for f in path.iterdir()), flush=True)


def reload(path):
    r = load(path / "manifest.json")
    for k, v in r["files"].items():
        if (path / k).is_symlink() or sha(path / k) != v:
            raise ValueError(k)
    backend(path)
    from mlx_vlm.models.qwen4_exp import Model, ModelConfig

    config = ModelConfig.from_dict(load(path / "config.json"))
    config.vision_config = None
    owner = Model(config)
    weights = mx.load(str(path / "model.safetensors"))
    for i, b in enumerate(owner.language_model.model.layers):
        prefix = f"bank.{i}."
        tensors = {
            k[len(prefix) :]: weights.pop(k)
            for k in list(weights)
            if k.startswith(prefix)
        }
        b.mlp["switch_mlp"] = Packed(tensors, r["bank_formats"][i])
    nn.quantize(owner, class_predicate=lambda k, m: r["formats"].get(k, False))
    owner.load_weights(list(weights.items()), strict=True)
    owner.eval()
    mx.eval(owner.parameters())
    e = Compact(
        owner, path, np.load(path / "ids.npy"), dict(cold=sha(path / "manifest.json"))
    )
    _, meta = collect(e)
    assert all(meta[k] == r[k] for k in meta)
    return e


def main(a):
    base = HOME / "runs" / f"96.875-{a.rule}-{a.arm}"
    path = base / "checkpoint"
    dest = base / a.mode
    if a.mode == "cold":
        e = reload(path)
    else:
        e = build(a.rule, 96.875, a.arm, base)
        keep = None
        if a.mode != "vocab":
            remove_ple(e)
        if a.mode != "no-ple":
            keep = protocol()
            shrink_vocab(e, keep)
        if a.mode == "export":
            export(e, path, keep)
            return
        if a.mode == "vocab":
            # Keep original external token IDs for PLE; map only embedding lookups.
            raw = e.model.model.embed_tokens
            inv = np.full(248320, -1, "i")
            inv[keep] = np.arange(len(keep))
            table = mx.array(inv)
            e.model.model["embed_tokens"] = lambda ids: raw(table[ids])
        e = Compact(
            e.owner,
            ROOT,
            keep,
            dict(frozen=sha(base / "frozen.json"), intervention=a.mode),
            e.ple if a.mode == "vocab" else None,
        )
    freeze(dest, e.identity)
    long_work(e, dest, a.tasks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["no-ple", "vocab", "export", "cold"])
    p.add_argument("--rule", choices=["blind", "guided"], default="blind")
    p.add_argument("--arm", choices=["direct", "sibling", "delete"], default="direct")
    p.add_argument("--tasks", type=int, nargs="+", choices=range(1, 7), default=(4,))
    with worker():
        main(p.parse_args())
