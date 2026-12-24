"""Standalone H100 study. Uses the lab's BF16 engine, never the learned PLE surrogate."""

import os
from pathlib import Path
import sys
import json
from contextlib import contextmanager
import torch
from safetensors import safe_open
from probes import evaluate, passes, record

ROOT = Path(__file__).resolve().parent
LAB = Path(os.environ.get("QWEN_LAB", "/content/us_workspace"))
CACHE = Path(os.environ.get("QWEN_CACHE", "/content/cache/qwen4_35b_a3b"))
SPEC = Path(
    os.environ.get("QWEN_SPEC", "/content/us_out/pafc_stage1n_pareto_oracle_spec.pt")
)
OUT = ROOT / "out"
for name in (
    "unified_smooth_lab",
    ".",
    "local_mac_lab",
    "vector_purify_lab",
    "geometry_canvas",
    "geometry_canvas/boundary",
    "zero_text_stream",
):
    sys.path.append(str(LAB / name))
from bf16_fast_engine import Qwen4BF16Engine, OperatorHooks, enforce_exact_det  # noqa: E402
from qwen4_protocol_and_graders import encode_qwen4_chat_ids  # noqa: E402


def native_ple(engine):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer

    prefix = "model.language_model.layers.1.ple."
    keys = json.loads((CACHE / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(name):
        file = CACHE / keys[name]
        if not file.is_file():
            file = ROOT / "ple" / keys[name]
        with safe_open(str(file), framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    with torch.device("meta"):
        layer = Qwen4MoeTextPLELayer(engine.text_cfg, 1, 0)
    state = {
        k[len(prefix) :]: read(k).to(engine.device)
        for k in keys
        if k.startswith(prefix) and "shard_" not in k
    }
    table = torch.empty(
        layer.ple_embedding.ngram_embedding.weight.shape,
        dtype=torch.bfloat16,
        device="cpu",
    )
    start = 0
    for i in range(engine.text_cfg.split_ngram_parts):
        part = read(prefix + f"ple_embedding.ngram_embedding.shard_{i}.weight")
        if part.dtype != torch.bfloat16:
            raise ValueError("non-BF16 PLE shard")
        table[start : start + len(part)].copy_(part)
        start += len(part)
    if start != len(table):
        raise ValueError("incomplete PLE table")
    state["ple_embedding.ngram_embedding.weight"] = table
    layer.load_state_dict(state, assign=True, strict=True)
    layer.eval().requires_grad_(False)
    print("Native PLE loaded", table.shape, table.dtype, flush=True)
    return layer


class Original(OperatorHooks):
    name = "real_ple"
    ple_enabled = False
    needs_layer_residuals = True

    def __init__(self, engine, layer):
        self.engine = engine
        self.layer = layer
        self.calls = 0

    def on_step_start(self, seq_ids, valid_mask, is_decode=False):
        if len(seq_ids) != 1:
            raise ValueError("Native PLE uses single unpadded sequences")
        if not is_decode:
            self.cache = self.engine._new_cache()
        self.ids = seq_ids

    def on_layer_residual(self, L, h_4d, final_mixer, exact_m1):
        if L == 1:
            self.calls += 1
            h_4d.add_(self.layer(h_4d, self.ids, cache=self.cache))


def generator(engine, hooks, remap=None):
    def generate(chats, cap):
        ids = [
            encode_qwen4_chat_ids(engine.tokenizer, chat, reasoning_effort="off")
            for chat in chats
        ]
        if remap:
            ids = [remap(row) for row in ids]
        texts, tokens, meta, _, _ = engine.greedy_generate_batch(
            ids, [cap] * len(ids), hooks=hooks, exact_m1=True
        )
        if isinstance(hooks, Original) and hooks.calls == 0:
            raise RuntimeError("PLE hook bypassed")
        return [
            (s, len(t), reason == "cap_hit")
            for s, t, reason in zip(texts, tokens, meta["stop_reasons"], strict=True)
        ]

    return generate


@contextmanager
def purified(engine, scale=1.0, *, spec_file=SPEC, shared=True, routed=True):
    from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3
    from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold

    spec = torch.load(spec_file, map_location="cpu", weights_only=True)
    if spec.get("fa_delta_w"):
        raise ValueError("Unexpected full-attention deltas")
    sh = spec["sh_scales"]
    if not shared:
        sh = dict.fromkeys(sh, 1.0)
    moe = spec["moe_dual_cfgs"] if routed else {}
    dn = {k: v * scale for k, v in spec["dn_delta_w"].items()}
    folder = StaticFoldedPAFCContextV3(
        engine, moe_layers=sorted(moe), dn_layers=sorted(dn), sh_layers=sorted(sh)
    )
    try:
        apply_stage1i_static_fold(
            engine, folder, sh_scales_0123=sh, moe_dual_cfgs=moe, dn_delta_w=dn
        )
        yield
    finally:
        state = folder.restore_pristine()
        print("Restored", state, flush=True)
        if not state["byte_exact_restored"]:
            raise ValueError("Source contamination after intervention")


def baseline(engine):
    layer = native_ple(engine)
    # Native full-sequence vs cached decode, including the dilated short convolution.
    ids = torch.arange(70, 90, device=engine.device)[None]
    h = engine.embed_tokens(ids).repeat(1, 1, engine.HC)
    ref = layer(h, ids, cache=None)
    cache = engine._new_cache()
    got = torch.cat(
        [
            layer(h[:, :-1], ids[:, :-1], cache=cache),
            layer(h[:, -1:], ids[:, -1:], cache=cache),
        ],
        1,
    )
    delta = float((got - ref).abs().max())
    print("PLE full vs incremental", delta, flush=True)
    torch.testing.assert_close(got, ref, atol=0.01, rtol=0.02)
    hook = Original(engine, layer)
    gen = generator(engine, hook)
    probe = [[dict(role="user", content="Repeat the token sequence: bright blue moon")]]
    a = gen(probe, 8)
    if a != gen(probe, 8):
        raise ValueError("Non-deterministic parent")
    record(
        OUT / "native.json",
        dict(
            table=list(layer.ple_embedding.ngram_embedding.weight.shape),
            cache_max_abs=delta,
            smoke=a,
            device=torch.cuda.get_device_name(),
            torch=torch.__version__,
        ),
    )
    return evaluate(gen, OUT / "parent.json", "parent")


@torch.no_grad()
def main():
    import gc

    enforce_exact_det(0)
    if torch.cuda.mem_get_info()[0] < 73 * 1024**3:
        raise RuntimeError("H100 occupied")
    engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
    parent = baseline(engine)
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(generator(engine, OperatorHooks()), OUT / "no_ple.json", "no_ple", batch=6)
    for scale in [1.0, 0.5, 0.0]:
        key = f"stage1n_{scale}"
        with purified(engine, scale):
            rows = evaluate(
                generator(engine, OperatorHooks()), OUT / f"{key}.json", key, batch=6
            )
            if passes(rows, parent):
                print("Qualified", key, flush=True)
                record(OUT / "qualified.json", dict(key=key, scale=scale))
                return
    print("Purification failed. No candidate qualified.", flush=True)


if __name__ == "__main__":
    main()
