"""Physical oMLX exports. Keep original tensor names, original PLE and unmodified shards."""

from pathlib import Path
import math
import os
import re
from runtime import guard, save, load, sha
from fast_fetch import ROOT, BASE, REV
from fast import marker
from surgery import survivors, header

KEY = re.compile(
    r"^language_model\.model\.layers\.(\d+)\.mlp\.(?:switch_mlp\.(?:gate_proj|up_proj|down_proj)|gate)\.(?:weight|scales|biases)$"
)


def account(root=ROOT):
    cfg = load(root / "config.json")
    q = cfg["quantization"]
    size = total = vision = active = rows = 0
    for p in sorted(root.glob("*.safetensors")):
        size += p.stat().st_size
        h = header(p)
        for k, v in h.items():
            if k == "__metadata__" or k.endswith((".scales", ".biases")):
                continue
            n = math.prod(v["shape"])
            key = k.removesuffix(".weight")
            if key + ".scales" in h:
                n = n * 32 // q.get(key, q)["bits"]
            if marker in k:
                rows += n
            elif k.startswith("language_model."):
                total += n
                if ".switch_mlp." in k:
                    n = n * 8 // v["shape"][0]
                elif ".embed_tokens." in k:
                    n = n // v["shape"][0]
                active += n
            else:
                vision += n
    return dict(
        text=total,
        ple=rows,
        other=vision,
        active_text_estimate=active + 2048,
        tensor_bytes=size,
        all_parameters=total + vision + rows,
    )


def export(root, cut, mode="compact"):
    """Drop only original expert IDs and corresponding router coefficients, retaining all PLE rows."""
    import mlx.core as mx

    keep = survivors(cut)
    routers = {}
    root = Path(root)
    receipt = root / "export.json"
    if receipt.exists():
        x = load(receipt)
        if (
            x.get("mode", "compact") != mode
            or x["cut"] != cut
            or any(sha(root / k) != v for k, v in x["files"].items())
        ):
            raise RuntimeError("Invalid export")
        return x
    root.mkdir(exist_ok=True, parents=True)
    from fast import verify

    verify()
    parent = load(BASE / "verified.json")
    files = {}
    seen = [0] * 40
    index = load(ROOT / "model.safetensors.index.json")
    for item in parent["files"]:
        name = item["rfilename"]
        if (
            name
            not in (
                "config.json",
                "generation_config.json",
                "ple-store.json",
                "tiktoken.model",
                "tokenizer_config.json",
                "encoding_qwen4.py",
                "LICENSE",
                "NOTICE",
            )
            and not name.endswith(".safetensors")
            and not name.startswith("tokenizer-compat/")
        ):
            continue
        a, b = ROOT / name, root / name
        b.parent.mkdir(exist_ok=True, parents=True)
        if name == "config.json":
            cfg = load(a)
            cfg["cale_experts_per_layer"] = list(map(len, keep))
            # A per-layer count is necessary for nonuniform interventions.
            if len(set(map(len, keep))) == 1:
                cfg["text_config"]["num_experts"] = len(keep[0])
            save(b, cfg)
        elif name.startswith("model-") and name.endswith(".safetensors"):
            h = header(a)
            keys = {k: int(m[1]) for k in h if (m := KEY.match(k))}
            for i in keys.values():
                seen[i] += 1
            if any(cut[i] for i in keys.values()):
                guard(need=a.stat().st_size)
                sd = mx.load(str(a))
                for k, i in keys.items():
                    if sd[k].shape[0] != 256:
                        raise ValueError(k)
                    if not cut[i]:
                        continue
                    if mode != "compact" and k.endswith(".mlp.gate.weight"):
                        routers[f"language_model.retained.{i}.weight"] = sd[k][
                            mx.array(cut[i])
                        ]
                        mx.eval(routers[f"language_model.retained.{i}.weight"])
                    sd[k] = sd[k][mx.array(keep[i])]
                tmp = b.with_suffix(".partial.safetensors")
                mx.save_safetensors(str(tmp), sd)
                del sd
                tmp.replace(b)
                mx.clear_cache()
            elif not b.exists():
                os.link(a, b)
        elif not b.exists():
            os.link(a, b)
        files[name] = sha(b)
    if seen != [10] * 40:
        raise ValueError(seen)
    if mode != "compact":
        name = "retained-routers.safetensors"
        mx.save_safetensors(str(root / name), routers)
        files[name] = sha(root / name)
    index["metadata"]["total_size"] = sum(
        v["data_offsets"][1] - v["data_offsets"][0]
        for p in root.glob("model-*.safetensors")
        for k, v in header(p).items()
        if k != "__metadata__"
    )
    save(root / "model.safetensors.index.json", index)
    files["model.safetensors.index.json"] = sha(root / "model.safetensors.index.json")
    result = account(root)
    if (
        result["text"]
        != account()["text"]
        - sum(map(len, cut)) * (3145728 + (2048 if mode == "compact" else 0))
        or result["ple"] != 20480458752
    ):
        raise RuntimeError("Failed physical accounting")
    x = dict(
        parent=parent["revision"], mode=mode, cut=cut, files=files, footprint=result
    )
    save(receipt, x)
    return x


def verified_config(root):
    receipt = load(root / "export.json")
    if receipt["parent"] != REV:
        raise ValueError("Wrong parent")
    for k, v in receipt["files"].items():
        if sha(root / k) != v:
            raise ValueError(k)
    cfg = load(root / "config.json")
    if cfg["cale_experts_per_layer"] != list(map(len, survivors(receipt["cut"]))):
        raise ValueError("Wrong expert bank")
    return cfg


def reload_compact(root):
    from fast import Fast

    from replacement import restore_router

    e = Fast(root)
    restore_router(e, root, load(Path(root) / "export.json"))
    e.effort = load(BASE / "reference/freeze.json")["effort"]
    return e
