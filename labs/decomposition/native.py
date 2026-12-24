"""Native Qwen4-MoE language path, using MLX-VLM and the checkpoint's bounded expert store."""

from dataclasses import asdict
import importlib.util
import importlib.metadata
import sys
import time
import os
from pathlib import Path
from native_fetch import BASE, ROOT, ID, REV, valid
from runtime import Resident, load, save, sha, load_topia_tokenizer, TOPIA, guard

BOUNDED = "5449ac8b31fd18748b0ba12abf013eab74114fa81c04009032ee038e19d24491"


def validate(root=ROOT):
    receipt = load(BASE / "verified.json")
    if receipt["revision"] != REV or receipt["model"] != ID:
        raise ValueError("unrecognized checkpoint")
    for f in receipt["files"]:
        if not valid(root / f["rfilename"], f):
            raise ValueError("weights changed: " + f["rfilename"])
    if sha(root / "run_bounded.py") != BOUNDED:
        raise ValueError("bounded store mismatch")
    if sha(root / "encoding_qwen4.py") != sha(
        TOPIA / "topia/protocol/encoding_qwen4.py"
    ):
        raise ValueError("chat template mismatch")
    cfg = load(root / "config.json")
    tc = cfg["text_config"]
    official = load(BASE / "official.json")["text_config"]
    if {k: v for k, v in tc.items() if k != "ple_storage"} != official:
        raise ValueError("unexpected divergence from official architecture")
    direct = load(BASE / "official-index.json")["weight_map"]
    if sum(".ple_embedding.ngram_embedding.shard_" in k for k in direct) != 128:
        raise ValueError("unexpected official PLE layout")
    ple = load(root / "ple-store.json")
    report = load(root / "quantize_report.json")
    if (
        report["repo"],
        report["reap_manifest"],
        tc["num_experts"],
        tc["num_experts_per_tok"],
        tc["num_hidden_layers"],
        tc["ple_layer_ids"],
    ) != ("Qwen/Qwen4-35B-A3B", None, 256, 8, 40, [2]):
        raise ValueError("bad architecture")
    end = 0
    for part in ple["shards"]:
        if part["row_start"] != end:
            raise ValueError("PLE row gap")
        for key in ("weight", "biases", "scales"):
            ref = part[key]
            if (
                not (root / ref["file"]).is_file()
                or ref["shape"][0] != part["row_count"]
            ):
                raise ValueError("incomplete table")
        end += part["row_count"]
    if end != ple["row_count"] or end * ple["row_width"] != 20480458752:
        raise ValueError("incomplete native PLE")
    return cfg


def bounded():
    path = ROOT / "run_bounded.py"
    if sha(path) != BOUNDED:
        raise ValueError("unexpected loader")
    spec = importlib.util.spec_from_file_location("verified_bounded_store", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_model(config, resident_layers=0, cache_gib=9):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_moe import ModelConfig, LanguageModel
    from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

    loader = bounded()
    mx.set_cache_limit(128 << 20)
    config["text_config"]["ple_storage"]["manifest"] = str(ROOT / "ple-store.json")
    cfg = ModelConfig.from_dict(config)
    net = LanguageModel(cfg.text_config, cfg)
    store = loader.BoundedExpertStore(ROOT, cache_budget_bytes=int(cache_gib * 2**30))
    if store.layer_count != 40 or any(
        len(v) != 9 or any(t.shape[0] != 256 for t in v.values())
        for v in store.layers.values()
    ):
        raise ValueError("incomplete experts")
    if set(store.tensor_names()) != set(
        load(ROOT / "model.safetensors.index.json")["weight_map"]
    ):
        raise ValueError("index mismatch")
    prefix = "language_model."
    names = set(store.tensor_names())
    q = config["quantization"]

    def select(name, mod):
        if not hasattr(mod, "to_quantized") or prefix + name + ".scales" not in names:
            return False
        return loader.resolve_quantization(q, prefix + name)

    for i, layer in enumerate(net.layers):
        if i >= resident_layers:
            layer.mlp.switch_mlp = loader.BoundedSwitchGLU(
                store, i, quantization=q, activation=layer.mlp.switch_mlp.activation
            )
    nn.quantize(net, group_size=q["group_size"], bits=q["bits"], class_predicate=select)
    weights = []
    for name in sorted(names):
        if not name.startswith(prefix):
            continue
        if ".mlp.switch_mlp." in name and int(name.split(".")[3]) >= resident_layers:
            continue
        arr = loader.bytes_to_mx(*store.read_tensor(name))
        if "conv1d.weight" in name and arr.shape[-1] != 1:
            arr = arr.moveaxis(2, 1)
        weights.append((name.removeprefix(prefix), arr))
    net.load_weights(weights, strict=True)
    net.eval()
    mx.eval(net.parameters())
    table = net.layers[1].ple.ple_embedding.ngram_embedding
    if (
        not isinstance(table, QuantizedMMapNGramEmbedding)
        or table.row_count != 160003584
    ):
        raise ValueError("No native PLE table")
    return net, store, table


class Native(Resident):
    backend_name = "qwen4-moe-native-mlx"

    def __init__(self, resident_layers=0, cache_gib=9):
        guard()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        cfg = validate()
        print("Verified", ID, REV, flush=True)
        self.model, self.store, self.ple = load_model(cfg, resident_layers, cache_gib)
        self.net = self
        self.tok = load_topia_tokenizer(ROOT)
        self.steps = []
        self.effort = "off"
        original = self.tok.encode_chat

        def encode(*a, **kw):
            kw["reasoning_effort"] = self.effort
            return original(*a, **kw)

        self.tok.encode_chat = encode
        self.identity = dict(
            model=ID,
            revision=REV,
            weights_receipt=sha(BASE / "verified.json"),
            original=load(ROOT / "quantize_report.json")["revision"],
            packages={
                k: importlib.metadata.version(k)
                for k in ("mlx", "mlx-vlm", "transformers", "tiktoken")
            },
            resident_layers=resident_layers,
            cache_gib=cache_gib,
            ple_rows=self.ple.row_count,
            ple_width=self.ple.row_width,
            layer_count=self.store.layer_count,
            expert_count=self.store.stats()["expert_count"],
            chat=sha(ROOT / "encoding_qwen4.py"),
            source=sha(Path(__file__)),
        )
        print(self.identity, flush=True)

    def generate_batched(self, seqs, batch_size, max_new_tokens):
        import mlx.core as mx

        if batch_size != 1 or len(seqs) != 1:
            raise ValueError("Use singleton generation")
        ids = seqs[0]
        t0 = time.monotonic()
        before = asdict(self.ple.stats)
        cache = self.model.make_cache()

        def step(x):
            out = self.model(
                mx.array([x], dtype=mx.int32), cache=cache, logits_to_keep=1
            )
            return int(mx.argmax(out.logits[0, -1]).item())

        token = step(ids)
        t1 = time.monotonic()
        gen = []
        stop = "cap_hit"
        for i in range(max_new_tokens):
            if token in self.tok.stop_ids:
                stop = "eos"
                break
            gen.append(token)
            if i + 1 < max_new_tokens:
                token = step([token])
        end = time.monotonic()
        elapsed = max(1e-6, end - t1)
        delta = {k: v - before[k] for k, v in asdict(self.ple.stats).items()}
        if delta["rows"] <= 0:
            raise RuntimeError("Native PLE not used")
        print(
            f"native prompt={len(ids)} decode={len(gen)} stop={stop} prefill={t1 - t0:.2f}s decode={len(gen) / elapsed:.2f}t/s PLE rows={delta['rows']}",
            flush=True,
        )
        return [
            dict(
                gen_ids=gen,
                text=self.tok.decode(gen, skip_special_tokens=False),
                n_gen=len(gen),
                stop_reason=stop,
                prefill_s=t1 - t0,
                decode_s=elapsed,
                batch_tok_per_s=len(gen) / elapsed,
                ple=delta,
            )
        ]


def smoke():
    e = Native()
    path = BASE / "preflight"
    save(path / "engine.json", e.identity)
    for i, (q, g) in enumerate(
        [
            ("What is the capital of France? Give only its name.", "Paris"),
            (
                "In Python, x=4; y=x+3; x=y*2. What is x now? Return only the integer.",
                "14",
            ),
        ]
    ):
        ids = e.tok.encode_chat([dict(role="user", content=q)])
        result = e.generate_batched([ids], batch_size=1, max_new_tokens=96)[0]
        passed = result["stop_reason"] == "eos" and result["text"].strip(" .*\n") == g
        save(
            path / f"case-{i}.json",
            dict(prompt=q, gold=g, passed=passed, result=result, stats=e.store.stats()),
        )
        print("answer", result["text"], passed, flush=True)


if __name__ == "__main__":
    smoke()
