"""Text-free BF16 extraction. CPU path streams the same weights as the H100 engine."""

import argparse
from importlib.util import find_spec
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import numpy as np
import torch
from common import ROOT, OUT, checkpoint, digest, sha, save, load
from selection import pick

GRID = ((256, 16), (64, 64), (32, 128), (8, 512))
SEED = 3401
CACHE = Path(os.getenv("QWEN_CACHE", "/content/cache/qwen4_35b_a3b"))
PREFIX = "model.language_model."


def order(bank, mode, layer):
    """AIMER expert score, ascending. Whole SwiGLU channels kept in descending norm product."""
    gu, down = bank.gate_up_proj, bank.down_proj
    e, d, c = down.shape
    if gu.shape != (e, 2 * c, d) or any(x.dtype != torch.bfloat16 for x in (gu, down)):
        raise ValueError("Expected original BF16 gate/up and down")
    if mode == "random":
        rng = np.random.default_rng(SEED + layer)
        return rng.permutation(e), np.stack([rng.permutation(c) for _ in range(e)])
    if mode not in ("aimer", "reverse", "gram"):
        raise ValueError(mode)
    experts = []
    channels = []
    for gub, db in zip(gu.split(8), down.split(8), strict=True):
        g, u = gub.float().chunk(2, 1)
        w = db.float().transpose(1, 2).contiguous()
        matrices = (g, u, w)
        absolute = sum(x.abs().sum((1, 2), dtype=torch.float64) for x in matrices)
        squared = sum(x.square().sum((1, 2), dtype=torch.float64) for x in matrices)
        score = absolute / (3 * d * c * squared).sqrt()
        experts.append(torch.where(squared == 0, torch.ones_like(score), score))
        norm = g.norm(dim=2) * u.norm(dim=2) * w.norm(dim=2)
        if mode == "gram":
            # Gram of gate ⊗ up ⊗ down at the quadratic expansion of SiLU.
            # Rank by change in squared residual when restoring one channel from zero.
            gram = (g @ g.mT) * (u @ u.mT) * (w @ w.mT)
            norm = 2 * gram.sum(-1) - gram.diagonal(dim1=1, dim2=2)
        channels.append(norm)
    scores = torch.cat(experts).cpu().numpy()
    importance = torch.cat(channels).cpu().numpy()
    if not np.isfinite(scores).all() or not np.isfinite(importance).all():
        raise ValueError("nonfinite weights")
    sign = -1 if mode == "reverse" else 1
    return np.argsort(sign * scores, kind="stable"), np.argsort(
        -sign * importance, axis=1, kind="stable"
    )


def smoke():
    torch.manual_seed(11)
    bank = SimpleNamespace(
        gate_up_proj=torch.randn(12, 32, 32).bfloat16(),
        down_proj=torch.randn(12, 32, 16).bfloat16(),
        top_k=8,
    )
    for mode in ("aimer", "reverse", "random", "gram"):
        idx = order(bank, mode, 0)
        op = pick(bank, idx, (8, 8), "restricted")
        z = torch.zeros(2, 32).bfloat16()
        router = torch.randn(8, 32)
        # Routed expects the complete router before export.
        router = torch.cat([router, torch.zeros(4, 32)])
        assert torch.equal(op(z, router), z)
        x = torch.randn_like(z)
        assert torch.equal(op(x, router), op(x, router))
        for j, i in enumerate(op.kept_experts):
            keep = np.sort(idx[1][int(i), :8])
            assert torch.equal(op.down[j], bank.down_proj[i][:, keep])
            assert torch.equal(
                op.gate_up[j], bank.gate_up_proj[i][np.r_[keep, keep + 16]]
            )
    print("CPU smoke passed: deterministic, zero DC, aligned channels")


def attach(node, key, value):
    for name in key.split(".")[:-1]:
        if not hasattr(node, name):
            setattr(node, name, SimpleNamespace())
        node = getattr(node, name)
    setattr(node, key.split(".")[-1], value)


def flatten(node, prefix=""):
    for name, v in vars(node).items():
        if isinstance(v, SimpleNamespace):
            yield from flatten(v, prefix + name + ".")
        elif torch.is_tensor(v):
            yield prefix + name, v


def source(cache, stack):
    from safetensors import safe_open

    cfg = load(cache / "config.json")["text_config"]
    weights = load(cache / "model.safetensors.index.json")["weight_map"]
    files = {}
    selected = sorted(
        {
            f
            for k, f in weights.items()
            if (k.startswith(PREFIX) or k == "lm_head.weight") and ".ple." not in k
        }
    )
    for name in selected:
        files[name] = stack.enter_context(
            safe_open(str(cache / name), framework="pt", device="cpu")
        )

    def get(key):
        return files[weights[key]].get_tensor(key)

    engine = SimpleNamespace(
        text_cfg=cfg, cache_dir=cache, tokenizer=None, R=40, layers=[]
    )
    engine.embed_tokens = SimpleNamespace(weight=get(PREFIX + "embed_tokens.weight"))
    engine.lm_head_weight = get("lm_head.weight")
    engine.final_mixer = SimpleNamespace()
    for k in weights:
        if k.startswith(PREFIX + "hyper_connection_mixer."):
            attach(engine.final_mixer, k.split("hyper_connection_mixer.")[1], get(k))
    for i in range(40):
        prefix = f"{PREFIX}layers.{i}."
        lay = SimpleNamespace(layer_type=cfg["layer_types"][i])
        for k in weights:
            if k.startswith(prefix) and ".ple." not in k and ".experts." not in k:
                attach(lay, k[len(prefix) :], get(k))
        indexer = getattr(getattr(lay, "self_attn", None), "indexer", None)
        if indexer is not None:
            indexer.state_dict = lambda idx=indexer: dict(flatten(idx))
        engine.layers.append(lay)

    def bank(i):
        p = f"{PREFIX}layers.{i}.mlp.experts."
        return SimpleNamespace(
            gate_up_proj=get(p + "gate_up_proj"),
            down_proj=get(p + "down_proj"),
            top_k=8,
        )

    return engine, bank, selected


def plan_hash():
    return digest(
        {
            p.name: sha(p)
            for p in [
                ROOT / "extract.py",
                Path(find_spec("selection").origin),
                Path(find_spec("export_rcm_from_h100").origin),
            ]
        }
    )


@torch.no_grad()
def forge(mode, cache, out):
    from export_rcm_from_h100 import export_standalone_rcm_bf16

    out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out).free < 28 * 1024**3:
        raise RuntimeError("insufficient space for four exports")
    with ExitStack() as stack:
        engine, bank, files = source(cache, stack)
        ops = {e: {} for e, c in GRID}
        for i in range(40):
            b = bank(i)
            ranks = order(b, mode, i)
            for e, c in GRID:
                ops[e][i] = pick(b, ranks, (e, c), "restricted")
            if i % 5 == 4:
                print("layers", i + 1, flush=True)
        src = {
            n: sha(cache / n)
            for n in files
            + [
                "config.json",
                "model.safetensors.index.json",
                "tokenizer-compat/tokenizer.json",
            ]
        }
        save(out / "source.json", src)
        for e, c in GRID:
            path = out / f"{mode}_{e}x{c}.safetensors"
            if path.exists():
                raise FileExistsError(path)
            meta = dict(
                source_hash=digest(src),
                recipe=plan_hash(),
                ranking=mode,
                seed=SEED,
                experts=e,
                channels=c,
                router_mode="restricted",
                protocol_only=True,
                text_fitting=False,
            )
            manifest = export_standalone_rcm_bf16(
                engine,
                ops[e],
                path,
                protocol_only=True,
                keep_layers=range(40),
                drop_fa_indexer=False,
                manifest_extra=meta,
            )
            receipt = checkpoint(path)
            expected = 40 * 2048 * (3 * e * c + 3)
            if (
                manifest["core_mlp_params"] != expected
                or receipt["params"] >= 3_000_000_000
            ):
                raise ValueError("unexpected serialized count")
            save(path.with_suffix(".receipt.json"), dict(**receipt, **meta))
            print(path.name, receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--mode", choices=["aimer", "gram", "random", "reverse"], default="aimer"
    )
    parser.add_argument("--out", type=Path, default=OUT / "weights")
    a = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    smoke()
    if not a.smoke:
        forge(a.mode, CACHE, a.out)
