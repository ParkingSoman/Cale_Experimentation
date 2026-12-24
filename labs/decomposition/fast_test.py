"""Exercise the actual oMLX classes on tiny random weights, independent of any model result."""

from types import SimpleNamespace as Obj
import tempfile
from pathlib import Path
import numpy as np
from fast import backend, ROOT
from runtime import load
from native_routes import intervene, calibrate, EMPTY


def smoke():
    backend(ROOT)
    from mlx_vlm.models.qwen4_exp import ModelConfig
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock as Block
    import mlx.core as mx

    cfg = ModelConfig.from_dict(load(ROOT / "config.json")).text_config
    print(cfg.num_experts, cfg.ple_layer_ids, cfg.num_hidden_layers)
    cfg.hidden_size = 8
    cfg.moe_intermediate_size = 8
    cfg.shared_expert_intermediate_size = 8
    layers = [Obj(mlp=Block(cfg)) for _ in range(40)]

    def model(x, **kw):
        y = mx.broadcast_to(x[..., None].astype(mx.float32), (*x.shape, 8))
        return Obj(logits=sum(layer.mlp(y) for layer in layers))

    model.layers = layers
    model.make_cache = lambda: None
    eng = Obj(
        model=model,
        identity=dict(resident_layers=40),
        tok=Obj(
            control_id=lambda tok: {
                "<think>": 2,
                "</think>": 3,
                "<tool_call>": 4,
                "<|im_start|>": 8,
            }[tok]
        ),
    )
    x = mx.array([[2, 3, 1]])
    baseline = model(x).logits
    mx.eval(baseline)
    with intervene(eng, [list(range(128)) for _ in layers]):
        assert layers[0].mlp.gate.weight.shape[0] == 128
        actual = model(x).logits
        assert not mx.array_equal(actual, baseline).item()
    assert mx.array_equal(model(x).logits, baseline).item()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "routes.npz"
        steps = [
            dict(prompt_ids=[1, 2], gen_ids=[7, 3, 4, 5]),
            dict(prompt_ids=[4, 5], gen_ids=[6]),
        ]
        calibrate(eng, {"synthetic": dict(turns=[dict(steps=steps)])}, path, EMPTY)
        with np.load(path) as arr:
            assert arr["counts"].sum() == 40 * 8 * 9
            print("stage counts", arr["counts"].sum(axis=(1, 2)))


if __name__ == "__main__":
    smoke()
