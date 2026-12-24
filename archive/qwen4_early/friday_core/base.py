"""Pinned local PAFC and MLX primitives from friday_ship_track for the controlled study."""

from __future__ import annotations
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import scipy.linalg as spla

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
MAC_DIR = LAB_DIR / "local_mac_lab"
P2_DIR = MAC_DIR / "pillar2_lab"
US_DIR = LAB_DIR / "unified_smooth_lab"

for _p in (str(P2_DIR), str(US_DIR), str(MAC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbone_compress_m5 import (  # noqa: E402
    collect_protected_vocab_ids,
    fit_sigma_weighted_svd_np,
    _gpt2_bytes_to_unicode,
)
from counterfactual_purify_corpus import (  # noqa: E402
    STRICT_ZERO_OVERLAP_BAN_RE,
    build_counterfactual_purify_pairs,
)
from mlx_qwen4_ops import (  # noqa: E402
    CompactCoreBPERawEmbedding,
    CompactCoreBPERawLMHead,
    ExactLowRankLinear,
    HybridDenseRoutedMoEOp,
    LosslessByteFallbackRemapper,
    NF4_LEVELS_NP,
    eval_dense_moe_layer_mlx,
    mx_clear_cache,
    mx_to_np,
)
from mlx_rcm_runtime import (  # noqa: E402
    KIT_DEFAULT_DIR,
    QUARRY_DEFAULT_DIR,
    MlxQwen4RCM,
    load_cold_standalone_mlx_rcm,
    load_qwen4_tokenizer,
    load_raw_backbone_mlx,
    peak_rss_gb,
    save_cold_standalone_mlx_rcm,
)
from ultragen_corpus_and_ood import SHAPE_BAN_RE, ULTRAGEN_CAL_PROMPTS  # noqa: E402

__all__ = [
    "fit_sigma_weighted_svd_np",
    "CompactCoreBPERawEmbedding",
    "CompactCoreBPERawLMHead",
    "ExactLowRankLinear",
    "HybridDenseRoutedMoEOp",
    "load_cold_standalone_mlx_rcm",
    "load_qwen4_tokenizer",
    "save_cold_standalone_mlx_rcm",
    "ULTRAGEN_CAL_PROMPTS",
]

OUT_DIR = THIS_DIR / "out"
CKPT_DIR = THIS_DIR / "ckpts"

DROP_36L: List[int] = [3, 16, 24, 30]
KEEP_36L: List[int] = [L for L in range(40) if L not in DROP_36L]
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}

# Strict zero-overlap ban regex for ALL 6 Topia Real-World Gauntlet tasks (G1-G6)
GAUNTLET_6_BAN_RE = re.compile(
    r"(sheetcore|cycleerror|formulaerror|taskflow|summit_constraints|orbital_resonance|"
    r"double_pendulum|boids_flock|meridian|kestrel|386895764|5304|5584|swiss franc|chf\b|"
    r"uruguay|montevideo|hastings|1066|malawi|lilongwe|pelvia|tarnport|zenobia|ゼノビア)",
    re.IGNORECASE,
)

# Disjoint Topia-compatible 4-tool definitions (exact same XML protocol, zero G1-G6 content!)
DISJOINT_TOPIA_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current or factual information, or fetch readable text from a URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Short factual search query.",
                    },
                    "max_results": {"type": "integer", "description": "Max results."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "files",
            "description": "Read, list, search, write, or edit files inside the workspace folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "read", "grep", "write", "edit"],
                    },
                    "path": {"type": "string"},
                    "pattern": {"type": "string"},
                    "content": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Run a shell command inside the workspace's OS sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "swarm",
            "description": "Run independent parallel reasoning checks over shared weights.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["tasks"],
            },
        },
    },
]

DISJOINT_TOOL_SYS = (
    "You are Topia, a local Reasoning Core running directly on the user's computer. "
    "You store zero memorized encyclopedia trivia: use `web_search` for unprovided external facts, "
    "`files` to inspect or write workspace files, `shell` to run scripts and tests, and `swarm` "
    "for parallel checks. Reply directly when no tool is needed."
)


def _is_zero_overlap(text: str, *, check_shape: bool = True) -> bool:
    checks = [STRICT_ZERO_OVERLAP_BAN_RE, GAUNTLET_6_BAN_RE]
    if check_shape:
        checks.append(SHAPE_BAN_RE)
    return all(rx.search(text) is None for rx in checks)


def _assert_zero_overlap(text: str, tag: str, *, check_shape: bool = True) -> None:
    checks = [
        ("EVAL_BAN", STRICT_ZERO_OVERLAP_BAN_RE),
        ("GAUNTLET_BAN", GAUNTLET_6_BAN_RE),
    ]
    if check_shape:
        checks.append(("SHAPE_BAN", SHAPE_BAN_RE))
    for name, rx in checks:
        m = rx.search(text)
        assert m is None, (
            f"Zero-overlap violation ({name}) in {tag}: matched {m.group(0)!r} in {text[:120]!r}"
        )


# ---------------------------------------------------------------------------
# 1. Zero-Overlap Disjoint Tool-Calling, Arithmetic, Coding & Everyday Corpora
# ---------------------------------------------------------------------------


def build_disjoint_tool_trajectories() -> List[Dict[str, Any]]:
    """
    18 completely disjoint multi-turn Qwen4 native XML `<tool_call>` examples covering
    `files` (list/read/grep/write/edit), `shell` (python/pytest/node checks), `web_search`
    (unknown/fictional entities), `swarm`, AND direct no-tool replies.
    ZERO overlap with G1-G6, Tool7, Socratic9, GLk64, or Sealed Room 4!
    """
    items: List[Dict[str, Any]] = [
        {
            "id": "tl_files_read_1",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Inspect `README.md` in the workspace and summarize its sections.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\nread\n</parameter>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_files_list_1",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "List the files inside the `notes/` folder so we can review what is there.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\nlist\n</parameter>\n<parameter=path>\nnotes/\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_files_grep_1",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Find every occurrence of `retry_limit` inside `src/`.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\ngrep\n</parameter>\n<parameter=path>\nsrc/\n</parameter>\n<parameter=pattern>\nretry_limit\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_files_write_html",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Create a minimal self-contained SVG spinner widget in `widget.html`.",
                },
                {
                    "role": "assistant",
                    "content": '<tool_call>\n<function=files>\n<parameter=action>\nwrite\n</parameter>\n<parameter=path>\nwidget.html\n</parameter>\n<parameter=content>\n<!doctype html><html><body><svg width="120" height="120"><circle cx="60" cy="60" r="40" fill="none" stroke="#f58a1f" stroke-width="6"/></svg></body></html>\n</parameter>\n</function>\n</tool_call>',
                },
            ],
        },
        {
            "id": "tl_files_write_py",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Write a tiny `mathutil.py` module defining `clamp(v, lo, hi)`.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\nwrite\n</parameter>\n<parameter=path>\nmathutil.py\n</parameter>\n<parameter=content>\ndef clamp(v, lo, hi):\n    return max(lo, min(hi, v))\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_files_edit_1",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Update `config.py` so `TIMEOUT_SEC = 10` becomes `TIMEOUT_SEC = 30`.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\nedit\n</parameter>\n<parameter=path>\nconfig.py\n</parameter>\n<parameter=old_text>\nTIMEOUT_SEC = 10\n</parameter>\n<parameter=new_text>\nTIMEOUT_SEC = 30\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_shell_py_calc",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Use Python in `shell` to compute the sum of squares from 1 to 250.",
                },
                {
                    "role": "assistant",
                    "content": '<tool_call>\n<function=shell>\n<parameter=command>\npython3 -c "print(sum(i*i for i in range(1, 251)))"\n</parameter>\n</function>\n</tool_call>',
                },
            ],
        },
        {
            "id": "tl_shell_pytest",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Run the test suite in `tests/` using `shell` and inspect failures.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=shell>\n<parameter=command>\npytest -q tests/\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_shell_node_check",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Check JavaScript syntax of `app.js` using `node --check` in `shell`.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=shell>\n<parameter=command>\nnode --check app.js\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_web_search_1",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Look up the current population of the fictional island of Krelnor.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=web_search>\n<parameter=query>\npopulation of Krelnor\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_web_search_2",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Find today's exchange rate between Canadian dollars and Danish krone.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=web_search>\n<parameter=query>\nCAD to DKK exchange rate today\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_web_search_3",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Who is the current mayor of Reykjavik? Check live sources.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=web_search>\n<parameter=query>\ncurrent mayor of Reykjavik\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_swarm_1",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Use `swarm` to independently audit `alpha.py` and `beta.py` in parallel.",
                },
                {
                    "role": "assistant",
                    "content": '<tool_call>\n<function=swarm>\n<parameter=tasks>\n["Audit alpha.py for edge cases.", "Audit beta.py for edge cases."]\n</parameter>\n</function>\n</tool_call>',
                },
            ],
        },
        {
            "id": "tl_multiturn_after_read",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Read `data.json` and compute the total cost in Python via `shell`.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\nread\n</parameter>\n<parameter=path>\ndata.json\n</parameter>\n</function>\n</tool_call>",
                },
                {
                    "role": "tool",
                    "content": '{"items": [{"price": 18, "qty": 4}, {"price": 27, "qty": 3}]}',
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=shell>\n<parameter=command>\npython3 -c \"import json; d=json.load(open('data.json')); print(sum(x['price']*x['qty'] for x in d['items']))\"\n</parameter>\n</function>\n</tool_call>",
                },
                {"role": "tool", "content": "[sandbox=ok] 153"},
                {
                    "role": "assistant",
                    "content": "The total cost across all items in `data.json` is **153** (`18*4 + 27*3 = 72 + 81 = 153`).",
                },
            ],
        },
        {
            "id": "tl_multiturn_fix_verify",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Inspect `buggy.py`, fix the off-by-one bug, and verify with `shell`.",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\nread\n</parameter>\n<parameter=path>\nbuggy.py\n</parameter>\n</function>\n</tool_call>",
                },
                {
                    "role": "tool",
                    "content": "def sum_to(n):\n    return sum(range(1, n))\n",
                },
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\nedit\n</parameter>\n<parameter=path>\nbuggy.py\n</parameter>\n<parameter=old_text>\nreturn sum(range(1, n))\n</parameter>\n<parameter=new_text>\nreturn sum(range(1, n + 1))\n</parameter>\n</function>\n</tool_call>",
                },
                {"role": "tool", "content": "Edited buggy.py cleanly."},
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=shell>\n<parameter=command>\npython3 -c \"from buggy import sum_to; assert sum_to(5) == 15; print('OK')\"\n</parameter>\n</function>\n</tool_call>",
                },
                {"role": "tool", "content": "[sandbox=ok] OK"},
                {
                    "role": "assistant",
                    "content": "Fixed `range(1, n)` to `range(1, n + 1)` in `buggy.py` and verified `sum_to(5) == 15`.",
                },
            ],
        },
        {
            "id": "tl_direct_logic_notool",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "All drims are veks. No veks are sorns. Can a drim be a sorn? Reply briefly.",
                },
                {
                    "role": "assistant",
                    "content": "No. Since every drim is a vek and no vek is a sorn, no drim can be a sorn.",
                },
            ],
        },
        {
            "id": "tl_direct_ob_notool",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Note: In the novel Dawnspire, the currency is the brass mark. What currency is used in Dawnspire?",
                },
                {
                    "role": "assistant",
                    "content": "According to the note, Dawnspire uses the **brass mark**.",
                },
            ],
        },
        {
            "id": "tl_direct_abstain_notool",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {
                    "role": "user",
                    "content": "Without using any tools, tell me the confidential serial number on my desk monitor.",
                },
                {
                    "role": "assistant",
                    "content": "I don't have access to that information, so I can't tell you the serial number.",
                },
            ],
        },
    ]
    for it in items:
        joined = " ".join(m["content"] for m in it["messages"])
        _assert_zero_overlap(joined, it["id"])
    return items


def build_disjoint_arith_pairs() -> List[Tuple[str, str]]:
    """Zero-overlap arithmetic Q&A pairs for protecting arithmetic circuits."""
    pairs = [
        ("Compute 58 + 79. Reply with only the number.", "137"),
        ("Compute 245 - 88. Reply with only the number.", "157"),
        ("Compute 19 * 8. Reply with only the number.", "152"),
        ("Compute 144 / 12. Reply with only the number.", "12"),
        ("Compute 36 + 87. Reply with only the number.", "123"),
        ("Compute 92 - 47. Reply with only the number.", "45"),
        ("Compute 16 * 7. Reply with only the number.", "112"),
        ("Compute 1864 + 57. Reply with only the number.", "1921"),
        ("Compute 503 - 128. Reply with only the number.", "375"),
        ("Compute 23 * 9. Reply with only the number.", "207"),
        ("Compute 74 + 68. Reply with only the number.", "142"),
        ("Compute 135 - 79. Reply with only the number.", "56"),
        (
            "What does `print(8 * 9)` output in Python? Reply with only the number.",
            "72",
        ),
        (
            "What does `print(12 + 39)` output in Python? Reply with only the number.",
            "51",
        ),
        ("Compute 28 * 4. Reply with only the number.", "112"),
        ("Compute 81 - 36. Reply with only the number.", "45"),
    ]
    for q, a in pairs:
        _assert_zero_overlap(q + " " + a, "disjoint_arith")
    return pairs


def build_core_bpe_raw_vocab(
    tok: Any,
    tok_json_path: Path = KIT_DEFAULT_DIR
    / "tokenizer"
    / "tokenizer-compat"
    / "tokenizer.json",
    v_sub_target: int = 32768,
) -> Tuple[LosslessByteFallbackRemapper, Dict[str, Any]]:
    """
    100% lossless 32K Core-BPE raw vocab explicitly protecting:
      - All 256 single bytes + all Qwen4 special tokens (`<|im_start|>`, `<|im_end|>`, `<tool_call>`, etc.)
      - Chat role tokens (`assistant`=74455, `user`, `system`, `tool`)
      - Tool XML & coding keywords (`files`, `shell`, `web_search`, `swarm`, `<function=`, `</function>`, `<parameter=`, `</parameter>`)
      - Digits, ASCII, punctuation.
    """
    tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
    vocab_map: Dict[str, int] = tj["model"]["vocab"]
    added_tokens: List[Dict[str, Any]] = tj.get("added_tokens", [])
    u2b = {u: b for b, u in _gpt2_bytes_to_unicode().items()}

    orig_id_to_bytes: Dict[int, bytes] = {}
    byte_to_orig_id: Dict[int, int] = {}
    for tok_str, tid in vocab_map.items():
        ti = int(tid)
        raw_b = bytes([u2b[ch] for ch in tok_str if ch in u2b])
        orig_id_to_bytes[ti] = raw_b
        if len(raw_b) == 1 and raw_b[0] not in byte_to_orig_id:
            byte_to_orig_id[raw_b[0]] = ti

    special_ids: List[int] = []
    for at in added_tokens:
        ti = int(at["id"])
        special_ids.append(ti)
        orig_id_to_bytes[ti] = at["content"].encode("utf-8")

    prot_ids = set(int(x) for x in collect_protected_vocab_ids(tok).tolist())
    # Explicitly protect chat roles & Topia tool/code tokens!
    extra_must_strings = [
        "assistant",
        "user",
        "system",
        "tool",
        "files",
        "shell",
        "web_search",
        "swarm",
        "action",
        "path",
        "pattern",
        "content",
        "old_text",
        "new_text",
        "command",
        "query",
        "read",
        "write",
        "edit",
        "list",
        "grep",
        "timeout_s",
        "tasks",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
        "<tool_response>",
        "</tool_response>",
        "<!doctype",
        "<html",
        "<canvas",
        "<script",
        "requestAnimationFrame",
        "import",
        "def ",
        "return",
        "assert",
    ]
    for s in extra_must_strings:
        for tid in tok.encode(s, add_special_tokens=False):
            prot_ids.add(int(tid))
    prot_ids.add(74455)  # exact `assistant` token ID

    must_keep = set(byte_to_orig_id.values()) | set(special_ids) | prot_ids
    kept = set(must_keep)
    for tid in range(len(vocab_map)):
        if len(kept) >= int(v_sub_target):
            break
        kept.add(tid)
    keep_sorted = sorted(kept)
    orig_to_sub = {oid: sid for sid, oid in enumerate(keep_sorted)}
    byte_to_sub = {b: orig_to_sub[oid] for b, oid in byte_to_orig_id.items()}

    remapper = LosslessByteFallbackRemapper(
        keep_orig_ids=keep_sorted,
        byte_to_sub_id=byte_to_sub,
        orig_id_to_utf8_bytes=orig_id_to_bytes,
        special_orig_ids=special_ids,
    )
    # Mandatory roundtrip verification including exact Topia XML tool calls!
    for sample in (
        "assistant\n<tool_call>\n<function=files>\n<parameter=action>\nread\n</parameter>\n</function>\n</tool_call>",
        "Compute 58 + 79 = 137. def f(x): return x * 2",
        "日本語と中文とFrançais: été, naïve, über",
    ):
        o = tok.encode(sample, add_special_tokens=False)
        s = remapper.encode_orig_ids_to_sub(o)
        r = tok.decode(remapper.decode_sub_ids_to_orig(s), skip_special_tokens=False)
        assert r == sample, f"Core-BPE roundtrip failed on {sample!r} -> {r!r}"

    return remapper, {
        "V_sub": remapper.V_sub,
        "n_protected": len(must_keep),
        "has_assistant_74455": 74455 in orig_to_sub,
        "has_tool_call_248058": 248058 in orig_to_sub,
    }


# ---------------------------------------------------------------------------
# 2. Backbone Helpers: Stabilization + Exact Layer Step
# ---------------------------------------------------------------------------


def apply_ple_off_sh_stabilization(model: MlxQwen4RCM) -> None:
    """Applies proven `PLE=OFF` cure (`sh_scales={0:0.5, 1:0.25, 2:0, 3:0}`) + drops unused `fa_indexer`."""
    for L, lay in enumerate(model.layers):
        if lay.self_attn is not None:
            lay.self_attn.indexer_tensors.clear()
        if L in SH_SCALES_STAB and lay.shared_expert is not None:
            sc = float(SH_SCALES_STAB[L])
            if sc == 0.0:
                lay.shared_expert = None
            else:
                dn = lay.shared_expert.down_proj
                dn.weight = (dn.weight.astype(mx.float32) * sc).astype(dn.weight.dtype)


def _layer_attn_step(
    lay: Any, h: mx.array, inv_freq: mx.array, HC: int, D: int
) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Runs `attn_hc -> DeltaNet/FullAttn -> mlp_hc` returning `(m_in, h_pass_m, m_inj, a_in, h_pa)`."""
    B, T, _ = h.shape
    a_in, h_pass_a, a_inj = lay.attn_hc(h)
    a_out = (
        lay.linear_attn(a_in)
        if lay.linear_attn is not None
        else lay.self_attn(a_in, inv_freq)
    )
    h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(
        B, T, HC * D
    )
    m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
    return m_in, h_pass_m, m_inj, a_in, h_pa


def _topk_route_mx(
    x_flat: mx.array, router_w: mx.array, top_k: int = 8
) -> Tuple[mx.array, mx.array]:
    rl = x_flat.astype(mx.float32) @ router_w.astype(mx.float32).T
    K = min(int(top_k), int(rl.shape[-1]))
    ti = mx.argpartition(-rl, kth=K - 1, axis=-1)[..., :K].astype(mx.uint32)
    tv = mx.take_along_axis(rl, ti.astype(mx.int32), axis=-1)
    tw = mx.softmax(tv, axis=-1)
    return ti, tw


def _eval_dense_moe_chunked(
    x_flat: mx.array,
    router_w: mx.array,
    gu_w: mx.array,
    dn_w: mx.array,
    top_k: int = 8,
    bs: int = 256,
) -> mx.array:
    """Chunked exact top-K SwiGLU MoE forward keeping peak Metal scratch < 300 MB."""
    N = int(x_flat.shape[0])
    if N <= bs:
        return eval_dense_moe_layer_mlx(x_flat, router_w, gu_w, dn_w, top_k=top_k)
    chunks: List[mx.array] = []
    for i0 in range(0, N, bs):
        yb = eval_dense_moe_layer_mlx(
            x_flat[i0 : min(N, i0 + bs)], router_w, gu_w, dn_w, top_k=top_k
        )
        mx.eval(yb)
        chunks.append(yb)
    return mx.concatenate(chunks, axis=0)


def _eval_op_chunked(
    op: Any, x_flat: mx.array, router_w: mx.array, bs: int = 256
) -> mx.array:
    N = int(x_flat.shape[0])
    if N <= bs:
        return op(x_flat, router_w)
    chunks: List[mx.array] = []
    for i0 in range(0, N, bs):
        yb = op(x_flat[i0 : min(N, i0 + bs)], router_w)
        mx.eval(yb)
        chunks.append(yb)
    return mx.concatenate(chunks, axis=0)


def _eval_moe_with_neuron_stats(
    x_flat: mx.array,  # [N, D]
    router_w: mx.array,  # [256, D]
    gu_w: mx.array,  # [256, 2C, D] bf16
    dn_w: mx.array,  # [256, D, C] bf16
    weights_t: Optional[np.ndarray] = None,  # [N] fp32 per-token weights
    top_k: int = 8,
) -> Tuple[mx.array, np.ndarray]:
    """
    Exact top-K SwiGLU MoE forward AND per-neuron weighted squared activation energy `[256, 512]` fp64!
    Runs cleanly in chunks on Apple M5 Metal (`< 1 GB` temp memory).
    """
    N = int(x_flat.shape[0])
    E = int(gu_w.shape[0])
    C = int(dn_w.shape[2])
    gu_T = mx.swapaxes(gu_w, -1, -2)
    dn_T = mx.swapaxes(dn_w, -1, -2)

    e_act2 = np.zeros((E, C), dtype=np.float64)
    y_chunks: List[mx.array] = []
    bs = 128
    for i0 in range(0, N, bs):
        i1 = min(N, i0 + bs)
        xb = x_flat[i0:i1]
        ti, tw = _topk_route_mx(xb, router_w, top_k)
        gu = mx.gather_mm(xb.astype(gu_w.dtype)[:, None, None, :], gu_T, rhs_indices=ti)
        gp, up = mx.split(gu, 2, axis=-1)
        act = nn.silu(gp.astype(mx.float32)) * up.astype(mx.float32)  # [b, K, 1, C]
        ye = mx.gather_mm(act.astype(dn_w.dtype), dn_T, rhs_indices=ti).squeeze(2)
        yb = mx.sum(ye.astype(mx.float32) * tw[..., None], axis=1).astype(x_flat.dtype)
        # Weighted squared routed activation: (tw * act)^2 -> [b, K, C]
        wa2 = (act.squeeze(2) * tw[..., None]) ** 2
        mx.eval(yb, ti, wa2)
        y_chunks.append(yb)
        ti_np = np.asarray(ti, dtype=np.int32)
        wa2_np = np.asarray(wa2, dtype=np.float64)
        if weights_t is not None:
            wt = weights_t[i0:i1, None, None]
            wa2_np = wa2_np * wt
        np.add.at(e_act2, ti_np.reshape(-1), wa2_np.reshape(-1, C))
    return mx.concatenate(y_chunks, axis=0), e_act2


# ---------------------------------------------------------------------------
# 3. Stage 1: 100% Local Streaming PAFC Dual-Gain Purification (`L04-38`)
# ---------------------------------------------------------------------------


def weights(layer_id, spec, quarry_dir=QUARRY_DEFAULT_DIR):
    BF = mx.bfloat16
    # Bound transient allocations by decoding 8 experts per group.
    raw = mx.load(str(quarry_dir / f"quarry_L{layer_id:02d}.safetensors"))
    lut = mx.array(NF4_LEVELS_NP, dtype=mx.float32)
    k = f"L{layer_id:02d}."
    h = spec.get(k + "H")
    gs = int(raw["group_size"].item()) if "group_size" in raw else 64

    if gs != 64:
        raise ValueError("Unexpected NF4 group size")

    def deq(name, i):
        q = raw[name + "_packed"][i : i + 8]
        s = raw[name + "_scales"][i : i + 8].astype(mx.float32)
        z = mx.stack([q & 15, q >> 4], axis=-1).astype(mx.int32)
        return (lut[z].reshape(*s.shape, gs) * s[..., None]).reshape(*q.shape[:-1], -1)

    gu, down = [], []
    for i in range(0, 256, 8):
        u = deq("gate_up", i).astype(BF)
        d = deq("down", i).astype(BF)
        if h is not None:
            d = fold_down(d, h, spec[k + "g_P"][i * 512 : (i + 8) * 512])
        mx.eval(u, d)
        gu.append(u)
        down.append(d)
    gu = mx.concatenate(gu)
    mx.eval(gu)
    down = mx.concatenate(down)
    mx.eval(down)
    return gu, down


def fold_down(d, h, gain):
    e, dim, width = d.shape
    W = d.transpose(1, 0, 2).reshape(dim, -1).astype(mx.float32)
    proj = h @ (h.T @ W)
    folded = (
        (proj + (W - proj) * gain)
        .reshape(dim, e, width)
        .transpose(1, 0, 2)
        .astype(mx.bfloat16)
    )
    mx.eval(folded)
    return folded


def run_local_pafc_purification(
    out_spec_path: Path,
    prot_seqs,
    prot_tok_weights,
    encode,
    guard,
    *,
    kit_dir: Path = KIT_DEFAULT_DIR,
    quarry_dir: Path = QUARRY_DEFAULT_DIR,
    lam_pafc: float = 12.0,
    rank_H: int = 128,
    pafc_start: int = 4,
    pafc_end: int = 38,
    force: bool = False,
) -> Path:
    """
    Computes exact zero-SGD PAFC dual-gain purification spec (`H_L`, `g_P`, `g_H`) 100% locally
    on Apple M5 MLX by streaming one quarry layer at a time.
    """
    out_spec_path = Path(out_spec_path)
    if out_spec_path.exists() and not force:
        print(
            f"[STAGE 1 HIT] Reusing local PAFC spec: {out_spec_path.name}", flush=True
        )
        return out_spec_path

    t0 = time.perf_counter()
    model, _ = load_raw_backbone_mlx(kit_dir, dtype=mx.bfloat16)
    apply_ple_off_sh_stabilization(model)
    cf_pairs = build_counterfactual_purify_pairs()["cf_pairs"]

    # Encode matched counterfactual pairs: (real_ids, fict1_ids)
    cf_real_seqs: List[List[int]] = []
    cf_fict_seqs: List[List[int]] = []
    for cp in cf_pairs:
        rq = str(cp["real_q"])
        fq = str(cp["fict_qs"][0])
        _assert_zero_overlap(rq + " " + fq, str(cp["id"]), check_shape=False)
        cf_real_seqs.append(encode(rq))
        cf_fict_seqs.append(encode(fq))

    print(
        f"[STAGE 1 PAFC] Streaming 40L local purification: {len(prot_seqs)} protected seqs "
        f"+ {len(cf_real_seqs)} matched EN+ML CF pairs | lam={lam_pafc}, k_H={rank_H} "
        f"(RSS={peak_rss_gb():.2f} GB)",
        flush=True,
    )

    # Initialize embeddings `[1, T, HC*D]`
    D, HC = model.D, model.HC
    h_prot = [
        mx.tile(model.lookup_embed(mx.array([s], dtype=mx.int32)), (1, 1, HC))
        for _, s in prot_seqs
    ]
    h_real = [
        mx.tile(model.lookup_embed(mx.array([s], dtype=mx.int32)), (1, 1, HC))
        for s in cf_real_seqs
    ]
    h_fict = [
        mx.tile(model.lookup_embed(mx.array([s], dtype=mx.int32)), (1, 1, HC))
        for s in cf_fict_seqs
    ]
    mx.eval(*h_prot, *h_real, *h_fict)

    assert len(prot_tok_weights) == sum(len(s) for _, s in prot_seqs)
    spec_tensors: Dict[str, mx.array] = {}
    layer_stats: Dict[str, Any] = {}

    out_spec_path.parent.mkdir(exist_ok=True, parents=True)
    resume = out_spec_path.with_suffix(".resume.safetensors")
    start = 0
    if resume.is_file() and not force:
        state, meta = mx.load(str(resume), return_metadata=True)
        start = int(meta["next"])
        layer_stats = json.loads(meta["stats"])
        for name, group in (("p", h_prot), ("r", h_real), ("f", h_fict)):
            group[:] = [state.pop(f"{name}.{i}") for i in range(len(group))]
        spec_tensors = state
        mx.eval(h_prot, h_real, h_fict, spec_tensors)
        print(f"Resuming purification at layer {start}", flush=True)

    def checkpoint(index):
        tmp = resume.with_suffix(".tmp.safetensors")
        state = dict(spec_tensors)
        for name, group in (("p", h_prot), ("r", h_real), ("f", h_fict)):
            state.update({f"{name}.{i}": v for i, v in enumerate(group)})
        mx.save_safetensors(
            str(tmp),
            state,
            metadata=dict(next=str(index), stats=json.dumps(layer_stats)),
        )
        tmp.replace(resume)

    for L in range(start, model.R):
        try:
            guard()
        except RuntimeError:
            if L > start:
                checkpoint(L)
            raise
        t_l = time.perf_counter()
        lay = model.layers[L]
        gu_w, dn_w = weights(L, {}, quarry_dir)

        # Pre-MLP step for all 3 groups
        p_info = [_layer_attn_step(lay, h, model.inv_freq, HC, D) for h in h_prot]
        r_info = [_layer_attn_step(lay, h, model.inv_freq, HC, D) for h in h_real]
        f_info = [_layer_attn_step(lay, h, model.inv_freq, HC, D) for h in h_fict]

        x_p_list = [x[0].reshape(-1, D) for x in p_info]
        x_r_list = [x[0].reshape(-1, D) for x in r_info]
        x_f_list = [x[0].reshape(-1, D) for x in f_info]
        x_p_all = mx.concatenate(x_p_list, axis=0)
        x_r_all = mx.concatenate(x_r_list, axis=0)
        x_f_all = mx.concatenate(x_f_list, axis=0)

        # Focus CF trivia excess on the last 6 tokens (entity + question + answer prompt position)
        r_tail_idx = []
        f_tail_idx = []
        off_r = 0
        for xr in x_r_list:
            t_len = int(xr.shape[0])
            r_tail_idx.extend(range(max(off_r, off_r + t_len - 6), off_r + t_len))
            off_r += t_len
        off_f = 0
        for xf in x_f_list:
            t_len = int(xf.shape[0])
            f_tail_idx.extend(range(max(off_f, off_f + t_len - 6), off_f + t_len))
            off_f += t_len

        if pafc_start <= L <= pafc_end:
            # 1. Measure protected output covariance & per-neuron protected energy
            y_p_raw, h_e = _eval_moe_with_neuron_stats(
                x_p_all, lay.router_w, gu_w, dn_w, weights_t=prot_tok_weights
            )
            # 2. Measure matched real vs fict trivia neuron energy on tail tokens
            xr_tail = x_r_all[mx.array(r_tail_idx, dtype=mx.int32)]
            xf_tail = x_f_all[mx.array(f_tail_idx, dtype=mx.int32)]
            _, a2_real = _eval_moe_with_neuron_stats(xr_tail, lay.router_w, gu_w, dn_w)
            _, a2_fict = _eval_moe_with_neuron_stats(xf_tail, lay.router_w, gu_w, dn_w)
            a2_real /= max(1, len(r_tail_idx))
            a2_fict /= max(1, len(f_tail_idx))
            d_triv = np.maximum(0.0, a2_real - a2_fict)  # [256, 512] fp64

            # Scale h_e to same per-token unit as d_triv (median positive alignment, 0 extra DOF)
            h_pos = h_e[h_e > 0.0]
            d_pos = d_triv[d_triv > 0.0]
            h_med = float(np.median(h_pos)) if h_pos.size > 0 else 1.0
            d_med = float(np.median(d_pos)) if d_pos.size > 0 else 1.0
            h_scaled = h_e * (d_med / max(1e-18, h_med))

            # Closed-form PAFC gate g_P in [0, 1], strictly 1.0 wherever d_triv == 0!
            g_P = np.where(
                d_triv <= 0.0,
                1.0,
                h_scaled / (h_scaled + float(lam_pafc) * d_triv + 1e-18),
            )
            g_P = np.clip(g_P, 0.0, 1.0).astype(np.float32).reshape(-1)
            g_H = np.ones_like(g_P, dtype=np.float32)

            # Protected output subspace H_L [D, rank_H] from weighted protected MoE outputs!
            sw_p = mx.array(np.sqrt(prot_tok_weights).astype(np.float32))[:, None]
            yp_w = y_p_raw.astype(mx.float32) * sw_p
            Gy = yp_w.T @ yp_w
            mx.eval(Gy)
            Gy_np = mx_to_np(Gy, np.float64)
            Gy_np = 0.5 * (Gy_np + Gy_np.T)
            _, U_top = spla.eigh(Gy_np, subset_by_index=[D - rank_H, D - 1])
            H_np = U_top[:, ::-1].astype(np.float32)  # [D, rank_H]

            spec_tensors[f"L{L:02d}.H"] = mx.array(H_np, dtype=mx.float32)
            spec_tensors[f"L{L:02d}.g_P"] = mx.array(g_P, dtype=mx.float32)
            spec_tensors[f"L{L:02d}.g_H"] = mx.array(g_H, dtype=mx.float32)

            # Apply PAFC fold in-flight to dn_w BEFORE propagating hidden states to L+1!
            H_mx = spec_tensors[f"L{L:02d}.H"]
            gains = spec_tensors[f"L{L:02d}.g_P"]
            dn_w = mx.concatenate(
                [
                    fold_down(dn_w[i : i + 8], H_mx, gains[i * 512 : (i + 8) * 512])
                    for i in range(0, 256, 8)
                ]
            )

            layer_stats[f"L{L:02d}"] = {
                "gP_mean": round(float(g_P.mean()), 4),
                "frac_lt01": round(float((g_P < 0.10).mean()), 4),
                "frac_lt50": round(float((g_P < 0.50).mean()), 4),
            }
            mx.eval(dn_w)
            del y_p_raw, yp_w, Gy

        # Advance all 3 sequence groups using the (now PAFC-purified) layer L!
        def _advance(
            info_list: List[Any], x_all: mx.array, gu_w=gu_w, dn_w=dn_w
        ) -> List[mx.array]:
            y_moe = _eval_dense_moe_chunked(x_all, lay.router_w, gu_w, dn_w, top_k=8)
            y_sh = (
                lay.shared_expert(x_all)
                if lay.shared_expert is not None
                else mx.zeros_like(x_all)
            )
            y_tot = (y_moe.astype(mx.float32) + y_sh.astype(mx.float32)).astype(
                model.dtype
            )
            mx.eval(y_tot)
            out_h: List[mx.array] = []
            off = 0
            for m_in, h_pass_m, m_inj, _, _ in info_list:
                B_i, T_i, _ = m_in.shape
                yt = y_tot[off : off + B_i * T_i].reshape(B_i, T_i, D)
                off += B_i * T_i
                hn = h_pass_m + (yt[:, :, None, :] * m_inj[:, :, :, None]).reshape(
                    B_i, T_i, HC * D
                )
                out_h.append(hn)
            mx.eval(*out_h)
            return out_h

        h_prot = _advance(p_info, x_p_all)
        h_real = _advance(r_info, x_r_all)
        h_fict = _advance(f_info, x_f_all)
        del _advance, gu_w, dn_w, p_info, r_info, f_info, x_p_all, x_r_all, x_f_all
        mx_clear_cache()

        if L % 5 == 4 or L == 38:
            checkpoint(L + 1)
            st = layer_stats.get(f"L{L:02d}", {})
            print(
                f"  [PAFC L{L:02d}] gP_mean={st.get('gP_mean', 1.0):.3f} "
                f"lt0.5={st.get('frac_lt50', 0.0) * 100:.1f}% lt0.1={st.get('frac_lt01', 0.0) * 100:.1f}% "
                f"({time.perf_counter() - t_l:.1f}s/L, RSS={peak_rss_gb():.2f} GB)",
                flush=True,
            )

    out_spec_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_spec_path.with_suffix(".partial.safetensors")
    mx.save_safetensors(str(tmp), spec_tensors)
    tmp.replace(out_spec_path)
    resume.unlink(missing_ok=True)
    meta = {
        "lam_pafc": lam_pafc,
        "rank_H": rank_H,
        "pafc_start": pafc_start,
        "pafc_end": pafc_end,
        "sh_scales": SH_SCALES_STAB,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "layer_stats": layer_stats,
    }
    out_spec_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(
        f"[STAGE 1 DONE] Saved {out_spec_path.name} in {meta['elapsed_s']:.1f}s!",
        flush=True,
    )
    return out_spec_path


# ---------------------------------------------------------------------------
# 4. Stage 2: Anti-Overfit Closed-Form Low-DOF `(W_0, F_sh, sh_down)` Solver
# ---------------------------------------------------------------------------


def solve_anti_overfit_w0_fsh_np(
    X_np: np.ndarray,  # [N, D] fp32
    R_np: np.ndarray,  # [N, D] fp32 residual `y_star - y_surv_untouched`
    W_tok: np.ndarray,  # [N] fp64 domain-balanced weights
    sh_act_np: np.ndarray,  # [N, F_sh] fp32 fallback SwiGLU activations
    nat_act_np: Optional[np.ndarray],  # [N, C_nat] fp32 or None
    *,
    val_mask: np.ndarray,
    r0: int = 192,
    ridge_grid: Sequence[float] = (0.05, 0.2, 0.8, 3.0, 12.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, float]]:
    """
    Strictly Family-held-out validated closed-form Cholesky solver for `(W_0, F_sh_down, d_sh_nat)`:
      - Surviving routed expert weights `(W_g, W_u, W_d)` are **100% UNTOUCHED (`d_dn = 0`)** ->
        ZERO per-expert token-fitting overfit!
      - Picks optimal ridge `alpha` strictly on the family-held-out validation split!
      - Applies OOD-safe Left-Projector SVD truncation to `W_0` (`||B0 A0||_2 <= ||W_0||_2`).
    """
    N, D = X_np.shape
    F_sh = sh_act_np.shape[1]
    C_nat = nat_act_np.shape[1] if nat_act_np is not None else 0

    if val_mask.shape != (N,) or val_mask.dtype != bool or not (0 < val_mask.sum() < N):
        raise ValueError("Need disjoint train and validation families")
    tr_mask = ~val_mask

    parts = [X_np.astype(np.float64), sh_act_np.astype(np.float64)]
    if nat_act_np is not None:
        parts.append(nat_act_np.astype(np.float64))
    Phi = np.concatenate(parts, axis=1)  # [N, D + F_sh + C_nat]
    P = Phi.shape[1]

    sw_tr = np.sqrt(W_tok[tr_mask])[:, None]
    sw_va = np.sqrt(W_tok[val_mask])[:, None]
    Phi_tr = Phi[tr_mask] * sw_tr
    R_tr = R_np[tr_mask].astype(np.float64) * sw_tr
    Phi_va = Phi[val_mask] * sw_va
    R_va = R_np[val_mask].astype(np.float64) * sw_va

    G = Phi_tr.T @ Phi_tr
    G = 0.5 * (G + G.T)
    B_rhs = Phi_tr.T @ R_tr
    diag_g = np.maximum(np.diag(G), 0.0)

    va_base = float(np.linalg.norm(R_va)) + 1e-12
    best_va = va_base
    best_alpha = float(ridge_grid[-1])
    best_coef = np.zeros((P, D), dtype=np.float64)

    # Block diagonal scales so X, F_sh, and native sh_act have matched ridge conditioning
    blocks = [(0, D), (D, D + F_sh)]
    if C_nat > 0:
        blocks.append((D + F_sh, P))
    lam_base = np.zeros((P,), dtype=np.float64)
    for b0, b1 in blocks:
        db = diag_g[b0:b1]
        pos = db[db > 1e-12]
        med = float(np.median(pos)) if pos.size > 0 else 1.0
        lam_base[b0:b1] = np.maximum(db, 0.25 * med) + 1e-5

    for alpha in ridge_grid:
        G_reg = G.copy()
        G_reg[np.diag_indices(P)] += float(alpha) * lam_base
        try:
            c_fac, lower = spla.cho_factor(G_reg, overwrite_a=True, check_finite=False)
            coef = spla.cho_solve((c_fac, lower), B_rhs, check_finite=False)
        except spla.LinAlgError:
            coef = np.linalg.lstsq(G_reg, B_rhs, rcond=None)[0]
        va_err = float(np.linalg.norm(R_va - Phi_va @ coef))
        if va_err < best_va:
            best_va = va_err
            best_alpha = float(alpha)
            best_coef = coef

    W0_full = best_coef[:D, :].T  # [D, D]
    W_sh_down = best_coef[D : D + F_sh, :].T  # [D, F_sh]
    d_nat = best_coef[D + F_sh :, :].T if C_nat > 0 else None

    # Exact OOD-safe Left-Projector rank-r0 truncation of W_0
    r_use = min(int(r0), D)
    Gxx = X_np[tr_mask].astype(np.float64) * sw_tr
    Cxx = Gxx.T @ Gxx
    M = (W0_full @ Cxx) @ W0_full.T
    M = 0.5 * (M + M.T)
    _, U_top = spla.eigh(M, subset_by_index=[D - r_use, D - 1])
    U_r = U_top[:, ::-1]  # [D, r_use]
    A_raw = U_r.T @ W0_full  # [r_use, D]
    rn = np.maximum(np.linalg.norm(A_raw, axis=1), 1e-12)
    sc = np.sqrt(rn)
    w0_B = (U_r * sc[None, :]).astype(np.float32)  # [D, r_use]
    w0_A = (A_raw / sc[:, None]).astype(np.float32)  # [r_use, D]

    # Measure final held-out residual ratio with rank-r0 W_0!
    pred_va = (
        X_np[val_mask].astype(np.float64) @ w0_A.T.astype(np.float64)
    ) @ w0_B.T.astype(np.float64)
    pred_va += sh_act_np[val_mask].astype(np.float64) @ W_sh_down.T
    if d_nat is not None and nat_act_np is not None:
        pred_va += nat_act_np[val_mask].astype(np.float64) @ d_nat.T
    va_final = float(
        np.linalg.norm((R_np[val_mask].astype(np.float64) - pred_va) * sw_va)
    )

    diag = {
        "best_alpha": best_alpha,
        "va_rel_of_res": round(va_final / va_base, 4),
    }
    return (
        w0_A,
        w0_B,
        W_sh_down.astype(np.float32),
        (d_nat.astype(np.float32) if d_nat is not None else None),
        diag,
    )
