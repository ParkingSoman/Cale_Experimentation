"""Single source of truth for Cale brand palette, contrast, and consumer-UI rules.

Replaces prose hex tables and color/jargon rules previously duplicated across
cale/brand/README.md, .agents/skills/cale-product/SKILL.md, and
.agents/skills/visual-explainer/SKILL.md.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Final

TOKENS_PATH: Final[Path] = Path(__file__).with_name("tokens.json")
_DATA = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))

CARROT: Final[str] = _DATA["palette"]["carrot"]
OUTLINE_BROWN: Final[str] = _DATA["palette"]["outline_brown"]
CREAM: Final[str] = _DATA["palette"]["cream"]
SKY: Final[str] = _DATA["palette"]["sky"]
LEAF: Final[str] = _DATA["palette"]["leaf"]
SOIL: Final[str] = _DATA["palette"]["soil"]
INK: Final[str] = _DATA["palette"]["ink"]

ON_CARROT_TEXT: Final[str] = _DATA["on_carrot_text"]
PALETTE: Final[dict[str, str]] = dict(_DATA["palette"])
THEME_COLORS: Final[frozenset[str]] = frozenset(_DATA["theme_colors"])
MASCOT_ONLY_COLORS: Final[frozenset[str]] = frozenset(_DATA["mascot_only_colors"])
FORBIDDEN_CONSUMER_JARGON: Final[tuple[str, ...]] = tuple(_DATA["forbidden_consumer_jargon"])

# Structural brand invariants verified on import.
assert ON_CARROT_TEXT == OUTLINE_BROWN, "Text on Carrot orange must be Outline Brown, never white."
assert LEAF not in THEME_COLORS, "Leaf green is restricted to carrot mascot leaves, never a UI theme color."
