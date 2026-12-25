"""Topia adapter for oMLX's resident Qwen4 language model and mmap PLE."""

from pathlib import Path
import importlib.metadata
import os
import subprocess
import sys
import time
from runtime import Resident, guard, load, save, sha, load_topia_tokenizer, TOPIA, OUT
from fast_fetch import ID, REV, BASE, ROOT
from native_fetch import valid

SOURCE = OUT / "fast/omlx"
COMMIT = "d0f6124b6df5cfc682cfb36bee7bd0731a7beebf"
marker = ".ple.ple_embedding.ngram_embedding.shards."


def verify():
    meta = load(BASE / "verified.json")
    if meta["model"] != ID or meta["revision"] != REV:
        raise ValueError("Checkpoint mismatch")
    for item in meta["files"]:
        if not valid(ROOT / item["rfilename"], item):
            raise ValueError(item["rfilename"])
    if (
        sha(ROOT / "encoding_qwen4.py")
        != sha(TOPIA / "topia/protocol/encoding_qwen4.py")
        or sha(ROOT / "tiktoken.model")
        != "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"
    ):
        raise ValueError("Tokenizer mismatch")
    cfg = load(ROOT / "config.json")
    official = load(OUT / "native/official.json")["text_config"]
    rope = official["rope_parameters"]
    rope["type"] = rope.pop("rope_type")
    if cfg["text_config"] != official:
        raise ValueError("Unexpected architecture")
    return cfg


def backend(root):
    if subprocess.check_output(
        ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True
    ).strip() != COMMIT or subprocess.check_output(
        ["git", "-C", str(SOURCE), "status", "--porcelain", "--", "omlx"]
    ):
        raise ValueError("Check upstream source")
    sys.path.insert(0, str(SOURCE))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

    if configure_qwen4_exp_runtime(root, mode="mmap", mtp_enabled=False) != "mmap":
        raise ValueError("PLE storage mismatch")


def load_model(root, cfg):
    backend(root)
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import Model, ModelConfig
    from mlx_vlm.models.qwen4_exp.language import DiskBackedShardedEmbedding
    from mlx_vlm.utils import load_model_weights

    from mlx_lm.utils import maybe_set_recommended_wired_limit

    maybe_set_recommended_wired_limit()
    try:
        from hyperlab.hardware_profile import apply_metal_profile

        apply_metal_profile(verbose=False)
    except Exception:
        mx.set_cache_limit(128 << 20)
    config = ModelConfig.from_dict(cfg)
    config.vision_config = None
    model = Model(config)
    if "cale_experts_per_layer" in cfg:
        from copy import copy

        for layer, n in zip(
            model.language_model.layers, cfg["cale_experts_per_layer"], strict=True
        ):
            if n != config.text_config.num_experts:
                local = copy(config.text_config)
                local.num_experts = n
                layer.mlp = type(layer.mlp)(local)
    index = load(root / "model.safetensors.index.json")["weight_map"]
    keys = {k for k in index if k.startswith("language_model.") and marker not in k}
    weights = {}
    for name in sorted({index[k] for k in keys}):
        for k, v in mx.load(str(root / name)).items():
            if k in keys and index[k] == name:
                weights[k] = v
    if set(weights) != keys:
        raise ValueError("Incomplete language model")
    load_model_weights(model, cfg, model.sanitize(weights), root, strict=True)
    model.eval()
    net = model.language_model
    ple = net.layers[1].ple.ple_embedding.ngram_embedding
    if (
        not isinstance(ple, DiskBackedShardedEmbedding)
        or len(ple.shard_sizes) != 128
        or sum(ple.shard_sizes) != 160003584
        or ple.dims != 128
        or not float(ple.weight_scale.item()) > 0
    ):
        raise ValueError("PLE missing")
    counts = cfg.get("cale_experts_per_layer", [256] * 40)
    if len(net.layers) != 40 or any(
        layer.mlp.gate.weight.shape[0] != n
        or layer.mlp.top_k != 8
        or any(
            getattr(layer.mlp.switch_mlp, proj).weight.shape[0] != n
            for proj in ("up_proj", "gate_proj", "down_proj")
        )
        for layer, n in zip(net.layers, counts, strict=True)
    ):
        raise ValueError("Expert count mismatch")
    return model, ple


def _guard_host_aware():
    """Run conservative 24 GB single-process guard on laptops; allow concurrent jobs on 48 GB+ Studio."""
    allow_conc = os.environ.get("HYPERLAB_ALLOW_CONCURRENT", "").strip().lower() in ("1", "true", "yes")
    if not allow_conc:
        try:
            from hyperlab.hardware_profile import get_hardware_profile

            allow_conc = bool(get_hardware_profile().allow_concurrent_default)
        except Exception:
            allow_conc = False
    if not allow_conc:
        guard()
        return
    # On 48 GB+ Mac Studio, still enforce macOS VM pressure <= 1 (skip legacy 1.3 GB single-process lock).
    if sys.platform == "darwin":
        pressure = int(
            subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"])
        )
        if pressure > 1:
            raise RuntimeError("Yielding to host memory pressure")


class Fast(Resident):
    backend_name = "omlx-qwen4-mmap"

    def __init__(self, root=ROOT):
        _guard_host_aware()
        if root == ROOT:
            cfg = verify()
        else:
            from fast_export import verified_config

            cfg = verified_config(root)
        print("Loading oMLX", root, flush=True)
        self.owner, self.ple = load_model(root, cfg)
        import mlx.core as mx

        self.model = self.owner.language_model
        self.net = self
        self.steps = []
        self.effort = "off"
        self.tok = load_topia_tokenizer(root)
        orig = self.tok.encode_chat

        def encode(*a, **kw):
            kw["reasoning_effort"] = self.effort
            return orig(*a, **kw)

        self.tok.encode_chat = encode
        self.identity = dict(
            model=ID,
            revision=REV,
            omlx=COMMIT,
            weights_receipt=sha(
                BASE / "verified.json" if root == ROOT else root / "export.json"
            ),
            packages={
                k: importlib.metadata.version(k)
                for k in ("mlx", "mlx-vlm", "mlx-lm", "transformers", "tiktoken")
            },
            resident_layers=40,
            ple_rows=sum(self.ple.shard_sizes),
            ple_width=self.ple.dims,
            ple_scale=float(self.ple.weight_scale.item()),
            layer_count=40,
            expert_count=sum(cfg.get("cale_experts_per_layer", [256] * 40)),
            chat=sha(root / "encoding_qwen4.py"),
            source=sha(Path(__file__)),
        )
        print(self.identity, "GiB", mx.get_active_memory() / 2**30, flush=True)

    def stats(self):
        import mlx.core as mx

        return dict(
            active=mx.get_active_memory(),
            peak=mx.get_peak_memory(),
            cached=mx.get_cache_memory(),
        )

    @staticmethod
    def _is_exact_ngram_loop(gen, k: int = 8, max_n: int = 32) -> bool:
        """Return True iff the tail of `gen` repeats the exact same n-token block `k` consecutive times."""
        m = len(gen)
        if k <= 1 or m < k:
            return False
        last = gen[-1]
        lim = min(int(max_n), m // int(k))
        for n in range(1, lim + 1):
            if gen[-1 - n] != last:
                continue
            pat = gen[m - n :]
            ok = True
            for r in range(2, k + 1):
                if gen[m - r * n : m - (r - 1) * n] != pat:
                    ok = False
                    break
            if ok:
                return True
        return False

    def generate_batched(
        self,
        seqs,
        batch_size,
        max_new_tokens,
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        min_p: float = 0.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        repetition_context_size: int = 64,
        presence_penalty: float = 0.0,
        presence_context_size: int = 64,
        seed=None,
        prefill_step_size: int = 4096,
        repeat_loop_k: int = 0,
    ):
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        if batch_size != 1 or len(seqs) != 1:
            raise ValueError("Use singleton")
        ids = seqs[0]
        cache = self.model.make_cache()
        rows = 0

        if seed is not None:
            mx.random.seed(int(seed))

        sampler = None
        if float(temperature) > 0.0:
            sampler = make_sampler(
                temp=float(temperature),
                top_p=float(top_p),
                min_p=float(min_p),
                top_k=int(top_k),
            )

        logits_processors = None
        if float(repetition_penalty) != 1.0 or float(presence_penalty) != 0.0:
            logits_processors = make_logits_processors(
                repetition_penalty=(
                    float(repetition_penalty) if float(repetition_penalty) != 1.0 else None
                ),
                repetition_context_size=int(repetition_context_size),
                presence_penalty=(
                    float(presence_penalty) if float(presence_penalty) != 0.0 else None
                ),
                presence_context_size=int(presence_context_size),
            )

        def step(x, cache):
            nonlocal rows
            self.ple.rows_read = 0
            logits = self.model(x, cache=cache, logits_to_keep=1).logits
            if getattr(self, "_ple_off", False):
                if self.ple.rows_read != 0:
                    raise ValueError(f"Expected 0 PLE rows in ple_off mode, got {self.ple.rows_read}")
            elif self.ple.rows_read <= 0:
                raise ValueError("PLE inactive")
            rows += int(self.ple.rows_read)
            return logits

        t0 = time.monotonic()
        t1 = t0
        gen = []
        stop = "cap_hit"
        step_kwargs = dict(
            prompt_cache=cache,
            max_tokens=max_new_tokens,
            prefill_step_size=int(prefill_step_size),
        )
        if sampler is not None:
            step_kwargs["sampler"] = sampler
        if logits_processors:
            step_kwargs["logits_processors"] = logits_processors

        for token, _ in generate_step(
            mx.array(ids, mx.int32),
            step,
            **step_kwargs,
        ):
            if not gen:
                t1 = time.monotonic()
            if token in self.tok.stop_ids:
                stop = "eos"
                break
            gen.append(token)
            if int(repeat_loop_k) > 0 and self._is_exact_ngram_loop(gen, k=int(repeat_loop_k)):
                stop = "repeat_ngram_loop"
                break
        mx.synchronize()
        elapsed = max(time.monotonic() - t1, 1e-6)
        print(
            f"omlx prompt={len(ids)} decode={len(gen)} stop={stop} temp={float(temperature):.2f} prefill={t1 - t0:.2f}s decode={len(gen) / elapsed:.2f}t/s PLE rows={rows}",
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
                ple=dict(rows=rows),
            )
        ]


def smoke():
    engine = Fast()
    preflight = BASE / "preflight"
    save(preflight / "engine.json", engine.identity)
    for i in (0, 1):
        ref = load(OUT / f"native/preflight/case-{i}.json")
        ids = engine.tok.encode_chat([dict(role="user", content=ref["prompt"])])
        row = engine.generate_batched([ids], 1, 96)[0]
        ok = row["stop_reason"] == "eos" and row["text"].strip(" .*\n") == ref["gold"]
        save(
            preflight / f"case-{i}.json",
            dict(
                prompt=ref["prompt"],
                gold=ref["gold"],
                passed=ok,
                result=row,
                stats=engine.stats(),
            ),
        )
        print(row["text"], ok, flush=True)
    for p in sorted((OUT / "native/reference/pilot/off").glob("*.json")):
        s = load(p)["turns"][0]["steps"][0]
        row = engine.generate_batched([s["prompt_ids"]], 1, 160)[0]
        save(
            preflight / p.name,
            dict(
                previous=s,
                current=row,
                same=row["gen_ids"] == s["gen_ids"],
                stats=engine.stats(),
            ),
        )
        print(row["text"][:100], flush=True)


if __name__ == "__main__":
    smoke()
