"""Page the non-expert weights too, with no persistent model allocation."""

import time
import subprocess
import numpy as np
import mlx.core as mx
from mlx_qwen4_ops import LazySafetensorsDict
from mlx_rcm_runtime import MlxGatedResidual, MlxQwen4Layer
from common import KIT, load

FILE = KIT.parent / "qwen4_backbone_1.81B_bf16.safetensors"


def pressure():
    for _ in range(12):
        level = int(
            subprocess.check_output(
                ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]
            )
        )
        if level == 1:
            return
        mx.clear_cache()
        if level > 2:
            break
        time.sleep(3)
    raise RuntimeError("Local memory pressure")


class Paged:
    R = 40
    HC = 4
    D = 2048
    dtype = mx.bfloat16

    def __init__(self, stabilize):
        pressure()
        self.layers = self
        self.keep = {}
        self.warm = False
        self.stabilize = stabilize
        self.cfg = load(KIT.parent / "config.json")["text_config"]
        self.file = LazySafetensorsDict(FILE)
        self.final_mixer = MlxGatedResidual(
            self.subset("model.language_model.hyper_connection_mixer."),
            "model.language_model.hyper_connection_mixer.",
            self.HC,
            self.D,
            self.cfg["rms_norm_eps"],
            False,
            self.dtype,
        )
        rp = self.cfg["rope_parameters"]
        r = int(self.cfg["head_dim"] * rp["partial_rotary_factor"])
        self.inv_freq = 1.0 / (
            float(rp["rope_theta"])
            ** (mx.arange(0, r, 2).astype(mx.float32) / float(r))
        )
        k = "model.language_model.embed_tokens.weight"
        m = self.file._meta[k]
        assert m["dtype"] == "BF16"
        self.embed = np.memmap(
            FILE,
            dtype=np.uint16,
            mode="r",
            shape=tuple(m["shape"]),
            offset=self.file._data_offset + m["data_offsets"][0],
        )

    def subset(self, p):
        return {k: self.file[k] for k in self.file.keys() if k.startswith(p)}

    def __getitem__(self, i):
        if i % 4 == 0:
            pressure()
        if i in self.keep:
            return self.keep[i]
        lay = MlxQwen4Layer(
            i, self.subset(f"model.language_model.layers.{i}."), self.cfg, self.dtype
        )
        if self.stabilize and i < 4:
            sh = lay.shared_expert.down_proj
            sh.weight = (sh.weight.astype(mx.float32) * (0.5, 0.25, 0, 0)[i]).astype(
                self.dtype
            )
        if self.warm and mx.get_active_memory() < 2 * (1 << 30):
            self.keep[i] = lay
        return lay

    def lookup_embed(self, ids):
        return mx.array(self.embed[np.asarray(ids)]).view(self.dtype)

    def project_logits(self, h):
        return h @ mx.load(str(FILE))["lm_head.weight"].T

    def make_cache(self):
        return [{} for _ in range(self.R)]
