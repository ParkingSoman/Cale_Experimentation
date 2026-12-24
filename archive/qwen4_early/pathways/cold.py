"""H100 cold evaluation of exported Topia checkpoints in a fresh process."""

import gc
from pathlib import Path
import sys

import torch
from h100 import CACHE, OUT, encode_qwen4_chat_ids
from probes import evaluate
from diag_rebalance_confidence_xray_bf16 import StandaloneRCMTorchGPU
from qwen4_protocol_and_graders import get_qwen4_stop_ids
from stage_and_probe_qwen4 import load_qwen4_tokenizer
from triton_blackwell_kernels import triton_moe_exact_m1


class Cold(StandaloneRCMTorchGPU):
    def _run_core_op(self, op, x_flat, router_w, *, cfg=None):
        if op["kind"] != "hybrid_dense_routed_moe":
            if op["kind"] != "dense_swiglu_bank":
                raise ValueError(op["kind"])
            return super()._run_core_op(op, x_flat, router_w, cfg=cfg)
        f = torch.nn.functional
        v, i = torch.topk(f.linear(x_flat.float(), router_w.float()), op["top_k"], -1)
        w = v.softmax(-1)
        if op["orig_to_local"] is not None:
            i = op["orig_to_local"][i].long()
            w = w.masked_fill(i < 0, 0.0)
            i = i.clamp_min(0)
        y = triton_moe_exact_m1(x_flat, op["gate_up"], op["down"], i, w).float()
        if op["sh_gate"].shape[0]:
            h = (
                f.silu(f.linear(x_flat, op["sh_gate"]).float())
                * f.linear(x_flat, op["sh_up"]).float()
            )
            y += f.linear(h.to(x_flat.dtype), op["sh_down"]).float()
        if op["w0_A"] is not None:
            y += f.linear(f.linear(x_flat, op["w0_A"]), op["w0_B"]).float()
        return y.to(x_flat.dtype), {}


def cold_generator(path):
    tok = load_qwen4_tokenizer(CACHE)
    stops, _ = get_qwen4_stop_ids(tok)
    model = Cold(path, torch.device("cuda"))
    model.attach_tokenizer_remapper(tok)

    def generate(chats, cap):
        outputs = []
        for chat in chats:
            ids = encode_qwen4_chat_ids(tok, chat, reasoning_effort="off")
            remap = model.remap_ids(ids)
            if tok.decode(remap) != tok.decode(ids):
                raise ValueError("Input corrupted by remap")
            response, _ = model.generate_greedy(ids, max_new_tokens=cap, stop_ids=stops)
            outputs.append(
                (
                    tok.decode(response, skip_special_tokens=True).strip(),
                    len(response),
                    len(response) == cap,
                )
            )
        return outputs

    return generate


if __name__ == "__main__":
    for name in sys.argv[1:]:
        path = Path(name)
        with torch.no_grad():
            evaluate(cold_generator(path), OUT / (path.stem + ".json"), path.stem)
        gc.collect()
        torch.cuda.empty_cache()
