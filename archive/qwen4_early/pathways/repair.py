"""One-factor BF16 diagnostics. Sparse PLE is a research control, never a zero-PLE export."""

import base64
import json
from contextlib import contextmanager
import torch

from h100 import (
    Original,
    OUT,
    CACHE,
    Qwen4BF16Engine,
    OperatorHooks,
    native_ple,
    generator,
    purified,
    encode_qwen4_chat_ids,
    enforce_exact_det,
)
from probes import record, evaluate, passes
from selection import KEEP, calibration


def vocabulary(tok):
    from export_rcm_from_h100 import build_core_bpe_keep_ids

    keys, _ = build_core_bpe_keep_ids(
        CACHE / "tokenizer-compat/tokenizer.json", tok, 32768
    )
    return keys


def byte_remapper(keys):
    raw = {
        int(i): base64.b64decode(b)
        for b, i in (
            line.split()
            for line in (CACHE / "tiktoken.model").read_bytes().splitlines()
            if line.strip()
        )
    }
    kept = set(keys)
    vocab = {raw[i]: i for i in keys if i in raw}
    if not all(bytes([b]) in vocab for b in range(256)):
        raise ValueError("Incomplete byte alphabet")

    def remap(seq):
        result = []
        for t in seq:
            if t in kept:
                result.append(t)
                continue
            b = raw[t]
            while b:
                j = len(b)
                while b[:j] not in vocab:
                    j -= 1
                result.append(vocab[b[:j]])
                b = b[j:]
        return result

    return remap


@contextmanager
def compact_vocab(engine):
    keys = vocabulary(engine.tokenizer)
    keep = torch.tensor(keys, device=engine.device)
    project = engine.project_logits_exact

    def restricted(h, exact_m1=True):
        logits = project(h, exact_m1=exact_m1)
        valid = torch.zeros(logits.size(-1), dtype=torch.bool, device=logits.device)
        valid[keep] = True
        return logits.masked_fill(~valid, -torch.inf)

    engine.project_logits_exact = restricted
    try:
        yield byte_remapper(keys)
    finally:
        del engine.project_logits_exact


def depth(engine):
    from exp_u16_36l_selfhealing_sub3b_sub2b_bf16 import DepthPrunedCorePluginHooks

    return DepthPrunedCorePluginHooks(
        "36L", engine, {}, sorted(set(range(40)) - set(KEEP))
    )


class SparseRows(torch.nn.Module):
    """Retain only native table rows addressed by independent calibration inputs."""

    def __init__(self, table, keys):
        super().__init__()
        self.register_buffer("keys", keys.unique(sorted=True))
        self.register_buffer("weight", table.weight[self.keys].contiguous())

    def forward(self, ids):
        loc = torch.searchsorted(self.keys, ids.contiguous()).clamp_max(
            len(self.keys) - 1
        )
        return self.weight[loc] * (self.keys[loc] == ids).unsqueeze(-1)


def compress_ple(layer, engine):
    ng = layer.ple_embedding
    table = ng.ngram_embedding
    indices = []

    def capture(m, args):
        indices.append(args[0].detach().cpu().flatten())

    hook = table.register_forward_pre_hook(capture)
    try:
        for domain, question in calibration():
            if domain == "facts":
                continue
            ids = encode_qwen4_chat_ids(
                engine.tokenizer,
                [dict(role="user", content=question)],
                reasoning_effort="off",
            )
            ng(torch.tensor([ids], device=engine.device), cache=None)
        # Punctuation, digits and whitespace transitions independent of the tasks.
        for char in "0123456789 \n+-=*/:,.()[]":
            text = " ".join(char + c for c in "0123456789 \n+-=*/:,.()[]")
            ids = engine.tokenizer.encode(text, add_special_tokens=False)
            ng(torch.tensor([ids], device=engine.device), cache=None)
    finally:
        hook.remove()
    ng.ngram_embedding = SparseRows(table, torch.cat(indices))
    return dict(
        rows=len(ng.ngram_embedding.keys),
        floats=sum(
            t.numel() for t in layer.state_dict().values() if t.is_floating_point()
        ),
    )


@torch.no_grad()
def main():
    enforce_exact_det(0)
    if torch.cuda.mem_get_info()[0] < 73 * 1024**3:
        raise RuntimeError("H100 occupied")
    engine = Qwen4BF16Engine(cache_dir=CACHE, ple_enabled=False)
    parent = json.loads((OUT / "parent.json").read_text())["rows"]
    layer = native_ple(engine)

    def run(key, hooks, remap=None):
        return evaluate(
            generator(engine, hooks, remap),
            OUT / f"{key}.json",
            key,
            batch=1 if isinstance(hooks, Original) else 12,
        )

    with compact_vocab(engine) as remap:
        run("parent_vocab_only", Original(engine, layer), remap)
    with purified(engine):
        run("stage1n_plus_native", Original(engine, layer))
        record(OUT / "sparse_meta.json", compress_ple(layer, engine))
        run("stage1n_plus_sparse", Original(engine, layer))
        run("stage1n_depth_only", depth(engine))
        with compact_vocab(engine) as remap:
            run("stage1n_vocab_only", OperatorHooks(), remap)
            run("stage1n_vocab_depth", depth(engine), remap)
    run("raw_plus_sparse", Original(engine, layer))
    # Isolate the early shared expert adjustment from the rest of purification.
    from routed_subspace_core import CompressedCorePluginHooks

    for strength in (1.0, 0.5):
        scales = {i: 1 - strength * (1 - v) for i, v in enumerate((0.5, 0.25, 0, 0))}
        hooks = CompressedCorePluginHooks(
            "shared", engine, core_ops={}, sh_scales=scales
        )
        rows = run(f"shared_only_{strength}", hooks)
        print("Shared-only diagnostic meets development bar:", passes(rows, parent))


if __name__ == "__main__":
    main()
