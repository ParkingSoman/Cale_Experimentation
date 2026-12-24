"""One bank at a time. All model files are read-only. Zero-based layers."""

import hashlib
import json
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
KIT = HERE.parent / "kit"
CACHE = HERE / "cache"
SRC = LAB / "purification_campaign/out"
BB = KIT / "qwen4_backbone_1.81B_bf16.safetensors"
CFG = json.loads((KIT / "config.json").read_text())["text_config"]
INDEX = json.loads((SRC / "model.index.json").read_text())["weight_map"]
sys.path[:0] = [str(HERE.parent / "pillar2_lab"), str(LAB / "friday_core")]
from resources import guard  # noqa: E402
import mlx.core as mx  # noqa: E402
import mlx_rcm_runtime as rt  # noqa: E402
from mlx_qwen4_ops import (  # noqa: E402
    LazySafetensorsDict,
    eval_dense_moe_layer_mlx,
    _topk_router_fp32 as _topk_router_fp32,
)  # noqa: E402
from qwen4_protocol_and_graders import encode_qwen4_user_ids  # noqa: E402

mx.set_cache_limit(128 << 20)
BF, F = mx.bfloat16, mx.float32
D, S = CFG["hidden_size"], CFG["hc_count"]
rp = CFG["rope_parameters"]
rd = int(CFG["head_dim"] * rp["partial_rotary_factor"])
freq = 1.0 / (rp["rope_theta"] ** (mx.arange(0, rd, 2, dtype=F) / rd))

# No question or answer enters the geometry split.
CAL = [
    "The mist lifted slowly from the river as the boats came into view.",
    "def flatten(rows):\n    return [item for row in rows for item in row]",
    "En automne les feuilles changent de couleur avant de tomber.",
    "A leather notebook lay open on the crowded table near the window.",
]
DEV = [
    ("logic", "All zims are veks. No vek is red. Can a zim be red? Answer yes or no."),
    ("logic", "All zims are veks. Every vek is red. Is a zim red? Answer yes or no."),
    ("binding", "Mira has the red key. Nilo has the blue key. Who has the red key?"),
    ("binding", "Nilo has the red key. Mira has the blue key. Who has the red key?"),
    ("math", "What is 1900 plus 45? Reply with the number."),
    (
        "context",
        "In this story the treaty was signed in 1945. What year was it signed?",
    ),
    ("recall", "In which year did World War II end? Reply with the year."),
    ("code", "What does Python print? x=[3]; y=x; y.append(4); print(len(x))"),
    ("language", "Si todos los tul son azules, ¿de qué color es un tul?"),
    ("copy", "Copy exactly the string between brackets. [mQ7-Ly2]"),
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def shard(key):
    num = int(INDEX[key].split("-")[1])
    return SRC / "weights" / f"{num}.safetensors"


def keys(i):
    return [
        f"model.language_model.layers.{i}.mlp.experts.{k}"
        for k in ("gate_up_proj", "down_proj")
    ]


def identity(end):
    files = sorted({shard(k) for i in range(end + 1) for k in keys(i)})
    return {p.name: p.with_suffix(".sha256").read_text().strip() for p in files}


def check(end):
    CACHE.mkdir(exist_ok=True)
    for name, digest in identity(end).items():
        p = SRC / "weights" / name
        st = p.stat()
        receipt = CACHE / f"{name}.verified"
        value = f"{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{digest}"
        if not receipt.exists() or receipt.read_text() != value:
            if sha(p) != digest:
                raise ValueError(f"Bad shard {name}")
            receipt.write_text(value)
    guard()


def read(p, names):
    f = LazySafetensorsDict(p)
    try:
        return {k: f[k] for k in names}
    finally:
        f._fp.close()


def bank(i):
    gu, down = [read(shard(k), [k])[k] for k in keys(i)]
    assert gu.shape == (256, 1024, D) and down.shape == (256, D, 512)
    assert gu.dtype == down.dtype == BF
    return gu, down


def layer(i, dtype=BF):
    f = LazySafetensorsDict(BB)
    try:
        prefix = f"model.language_model.layers.{i}."
        sd = {k: f[k] for k in f.keys() if k.startswith(prefix)}
    finally:
        f._fp.close()
    return rt.MlxQwen4Layer(i, sd, CFG, dtype)


def inject(h, gate, y):
    return h + (gate[..., None] * y[..., None, :]).reshape(h.shape)


def attention(block, h):
    x, _, gate = block.attn_hc(h)
    slot = {}
    y = (
        block.linear_attn(x, slot)
        if block.linear_attn is not None
        else block.self_attn(x, freq, slot)
    )
    return inject(h, gate, y), x, y, slot.get("rec_state")


def mlp(block, a, weights):
    x, _, gate = block.mlp_hc(a)
    flat = x.reshape(-1, D)
    shared = block.shared_expert(flat).reshape(x.shape)
    y = eval_dense_moe_layer_mlx(flat, block.router_w, *weights).reshape(x.shape)
    return x, gate, shared, y


def finish(a, gate, shared, y):
    return inject(a, gate, (shared.astype(F) + y.astype(F)).astype(BF))


def prompts():
    tok = rt.load_qwen4_tokenizer()
    ids = [tok.encode(q, add_special_tokens=False) for q in CAL]
    ids.extend(encode_qwen4_user_ids(tok, q) for _, q in DEV)
    return ids


def cache_id(start, ids):
    return hashlib.sha256(
        json.dumps(
            [
                start,
                ids,
                identity(start),
                sha(Path(__file__)),
                sha(Path(rt.__file__)),
                BB.stat().st_mtime_ns,
            ]
        ).encode()
    ).hexdigest()[:16]


def prefix(start, ids):
    """Right padding is never read before a valid token. No packed examples."""
    path = CACHE / f"prefix-{start}-{cache_id(start, ids)}.safetensors"
    if path.exists():
        return mx.load(str(path))["h"]
    n = max(map(len, ids))
    key = "model.language_model.embed_tokens.weight"
    emb = read(BB, [key])[key]
    h = mx.tile(emb[mx.array([s + [0] * (n - len(s)) for s in ids])], (1, 1, S))
    mx.eval(h)
    del emb
    t = time.monotonic()
    for i in range(start):
        guard()
        block = layer(i)
        a = attention(block, h)[0]
        _, gate, sh, y = mlp(block, a, bank(i))
        h = finish(a, gate, sh, y)
        mx.eval(h)
        del block, a, gate, sh, y
        print("prefix", i, round(time.monotonic() - t, 2), flush=True)
    mx.save_safetensors(str(path), {"h": h})
    return h


if __name__ == "__main__":
    guard()
    check(39)
    ids = prompts()
    h = prefix(12, ids)
    print(h.shape, [len(s) for s in ids], mx.get_peak_memory() / 2**30)
