"""Inference only. A tokenizer, a projected weight file and MLX."""

import json
import sys
from pathlib import Path

from eval_kant import forward
from kant_capture import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE / "out" / "kant_resident" / "plane_v1"
TOKENIZER = HERE.parent / "local_mac_lab" / "kit" / "tokenizer" / "tokenizer-compat"


def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(TOKENIZER), local_files_only=True, trust_remote_code=False
    )
    ids = [tok.encode(word, add_special_tokens=False) for word in ("True", "False")]
    if ids != [
        [i] for i in json.loads((ROOT / "export.json").read_text())["answer_ids"]
    ]:
        raise ValueError("Incompatible tokenizer")
    return tok


def encode(tok, text):
    lab = str(HERE.parent / "unified_smooth_lab")
    if lab not in sys.path:
        sys.path.insert(0, lab)
    from qwen4_protocol_and_graders import encode_qwen4_user_ids

    return encode_qwen4_user_ids(tok, text, reasoning_effort="off")


def load(name="plane"):
    import mlx.core as mx

    if "qwen4_q4_engine" in sys.modules:
        raise RuntimeError("Run standalone inference in a clean process")
    record = json.loads((ROOT / "export.json").read_text())["arms"][name]
    path = ROOT / f"{name}.safetensors"
    if digest(path) != record["sha256"]:
        raise ValueError(f"Changed export {name}")
    weights = mx.load(str(path))
    mx.eval(weights)
    if (
        weights["answer"].shape != (2, 2)
        or weights["embedding"].shape != (248320, 2)
        or sum(x.size for x in weights.values()) != record["parameters"]
    ):
        raise ValueError("Invalid projected network")
    return weights


def trace(weights, tok, prompt):
    ids = encode(tok, prompt)
    logits, states = forward(weights, [ids], trace_tokens=True)
    true, false = logits[0].tolist()
    return dict(
        prompt=prompt,
        ids=ids,
        tokens=[tok.decode([i], skip_special_tokens=False) for i in ids],
        states=states[0].transpose(1, 0, 2).tolist(),
        scores=[true, false],
        prediction="True" if true > false else "False" if true < false else "Tie",
    )
