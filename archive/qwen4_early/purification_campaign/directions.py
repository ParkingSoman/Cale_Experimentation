"""Export token-independent read directions from the local BF16 backbone for replay."""

from readers import torch, KIT, HERE, gram, reader, safe_open
from safetensors.torch import save_file


def export():
    torch.set_num_threads(3)
    out = {}
    with safe_open(KIT / "qwen4_backbone_1.81B_bf16.safetensors", framework="pt") as f:
        g = gram(f.get_tensor("lm_head.weight")[::64].contiguous())
        for i in reversed(range(10, 39)):
            g = 0.5 * (reader(f, i + 1) + g)
            if i < 20 or i >= 30:
                u = torch.linalg.eigh(g).eigenvectors
                out[f"{i}.high"] = u[:, -128:].contiguous()
                if i < 20:
                    out[f"{i}.low"] = u[:, :128].contiguous()
                    rng = torch.Generator().manual_seed(419 + i)
                    out[f"{i}.random"] = torch.linalg.qr(
                        torch.randn(2048, 128, generator=rng), mode="reduced"
                    ).Q.contiguous()
        # L39 has just the sampled unembedding as a reader.
        terminal = gram(f.get_tensor("lm_head.weight")[::64].contiguous())
        out["39.high"] = torch.linalg.eigh(terminal).eigenvectors[:, -128:].contiguous()
    save_file(out, HERE / "out/directions.safetensors")


if __name__ == "__main__":
    export()
