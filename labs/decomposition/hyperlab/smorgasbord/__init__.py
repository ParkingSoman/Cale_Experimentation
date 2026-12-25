"""The Accordion Smorgasbord: Programmable Capability Extraction Lab."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from .. import CKPT_ROOT, D_MODEL, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS

SMORG_OUT: Path = HYPERLAB_OUT / "smorgasbord_v1"
SMORG_CKPT_ROOT: Path = CKPT_ROOT / "smorg_v1"

TOTAL_ROUTED_CHANNELS: int = N_LAYERS * N_EXPERTS * N_CHANNELS  # 5,242,880
BB_RAW_40L_B: float = 1.9425
PARAMS_PER_CHANNEL: int = 3 * D_MODEL  # 6,144 (gate + up + down)


@dataclass(frozen=True)
class AccordionPreset:
    name: str
    keep_pct: float        # percentage of routed channels kept (0.0 .. 100.0)
    total_keep_ch: int     # exact channels summed across 40 layers
    floor: int             # min channels per expert (0 allows dead experts to vanish)
    bits: int              # child packing quantization bits
    group_size: int        # 64 for >=3%, 32 for ultra-sparse <=3%
    layer_mode: str        # "flat" | "adaptive_pow"

    @property
    def routed_B(self) -> float:
        return round(self.total_keep_ch * PARAMS_PER_CHANNEL / 1e9, 4)

    @property
    def total_B(self) -> float:
        return round(BB_RAW_40L_B + self.routed_B, 4)


ACCORDION_PRESETS: Dict[str, AccordionPreset] = {
    "10b": AccordionPreset("10b", 25.0, 40 * 32768, floor=4, bits=4, group_size=64, layer_mode="flat"),
    "6b": AccordionPreset("6b", 12.5, 40 * 16384, floor=2, bits=4, group_size=64, layer_mode="flat"),
    "4b": AccordionPreset("4b", 6.25, 40 * 8192, floor=0, bits=4, group_size=64, layer_mode="flat"),
    "3b": AccordionPreset("3b", 3.125, 40 * 4096, floor=0, bits=4, group_size=32, layer_mode="flat"),
    "1pct": AccordionPreset("1pct", 1.0, 52440, floor=0, bits=4, group_size=32, layer_mode="flat"),
    "1pct_adapt": AccordionPreset("1pct_adapt", 1.0, 52440, floor=0, bits=4, group_size=32, layer_mode="adaptive_pow"),
    "0p5pct": AccordionPreset("0p5pct", 0.5, 26200, floor=0, bits=4, group_size=32, layer_mode="flat"),
    "0p5pct_adapt": AccordionPreset("0p5pct_adapt", 0.5, 26200, floor=0, bits=4, group_size=32, layer_mode="adaptive_pow"),
    "0p1pct": AccordionPreset("0p1pct", 0.1, 5240, floor=0, bits=4, group_size=32, layer_mode="adaptive_pow"),
    "0pct": AccordionPreset("0pct", 0.0, 0, floor=0, bits=4, group_size=32, layer_mode="flat"),
}
