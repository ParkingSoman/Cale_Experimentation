#!/usr/bin/env python3
r"""
Friday Ship Track — 100% Local Apple M5 Streaming PAFC Purification & Anti-Overfit Forge
(`local_purify_and_forge_m5.py`)
=========================================================================================
Zero GPU cluster, zero Colab collision, zero SGD, zero quantization at export, zero PLE,
strictly `det == 0.0`, `no_dc == 0.0`, and 100% overlap-free against ALL eval suites
(including `G1-G6` Topia Real-World Gauntlet, `Socratic9`, `Arith8`, `Tool7+2`, `GLk64`,
`OOD_UNSCRIPTED_8`, and Sealed Room 4!).

Combines all 4 proven fixes that were never unified before:
  1. **Local Streaming PAFC Dual-Gain Purification (`L04-38`):**
     Streams 1 quarry layer at a time (`< 4 GB` RAM) on stabilized `PLE=OFF`
     (`sh_scales = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}`) over zero-overlap counterfactual
     trivia pairs vs. protected reasoning/arithmetic/code/open-book/XML-tool trajectories.
     Applies exact dual-gain fold `w' = H H^T w + g_P (I - H H^T) w` so reasoning, math,
     and `<tool_call>` directions (`H`) stay 100% protected while closed-book trivia
     is surgically erased in `I - H H^T`.
  2. **Zero-Loss Backbone Hierarchy (`36L` Super-Spine, `32K` Raw Core-BPE):**
     Drops `[3, 16, 24, 30]`, keeps `DN_qkv`, `DN_out`, `FullAttn`, `ShExp` 100% UNTOUCHED,
     uses on-policy `DN_z_r192` ONLY, keeps `L00-25` `HC` 100% RAW (`L26-39 HC_r128` for
     `sub3b`; 100% raw `HC` for `mid4p5b`), and protects ALL chat/tool/XML tokens in `32K` BPE.
  3. **Zero Per-Expert Token-Fitting Overfit (`d_dn = 0`!):**
     Ranks experts & neurons using PAFC-purified, Gram-trace-balanced saliency (explicitly
     including disjoint `files`/`shell`/`web_search`/`swarm` XML tool-use trajectories!),
     keeps ALL surviving purified expert `(W_g, W_u, W_d)` weights 100% UNTOUCHED under
     Full-256 `A2` unrenormalized routing, and solves ONLY low-DOF `(W_0, F_sh)` + optional
     native `shared_expert.down_proj` (`L>=4`) with strict 80/20 held-out ridge selection!
  4. **Exact Standalone Pure-BF16 Export (`cale_cold_standalone_rcm_bf16_v2`):**
     Compatible bit-for-bit with both `eval_rcm_m5.py` and `topia/engine/mlx_engine.py`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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

import qwen4_protocol_and_graders as qpg  # noqa: E402
from backbone_compress_m5 import (  # noqa: E402
    build_zero_overlap_cal_prompts,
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
    dequantize_quarry_layer_mlx,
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
                    "query": {"type": "string", "description": "Short factual search query."},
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
                    "action": {"type": "string", "enum": ["list", "read", "grep", "write", "edit"]},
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
    checks = [("EVAL_BAN", STRICT_ZERO_OVERLAP_BAN_RE), ("GAUNTLET_BAN", GAUNTLET_6_BAN_RE)]
    if check_shape:
        checks.append(("SHAPE_BAN", SHAPE_BAN_RE))
    for name, rx in checks:
        m = rx.search(text)
        assert m is None, f"Zero-overlap violation ({name}) in {tag}: matched {m.group(0)!r} in {text[:120]!r}"


# ---------------------------------------------------------------------------
# 1. Zero-Overlap Disjoint Tool-Calling, Arithmetic, Coding & Everyday Corpora
# ---------------------------------------------------------------------------

def build_disjoint_tool_trajectories() -> List[Dict[str, Any]]:
    """
    20 completely disjoint multi-turn Qwen4 native XML `<tool_call>` examples covering
    `files` (list/read/grep/write/edit), `shell` (python/pytest/node checks), `web_search`
    (unknown/fictional entities), `swarm`, AND direct no-tool replies.
    ZERO overlap with G1-G6, Tool7, Socratic9, GLk64, or Sealed Room 4!
    """
    items: List[Dict[str, Any]] = [
        {
            "id": "tl_files_read_1",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {"role": "user", "content": "Inspect `README.md` in the workspace and summarize its sections."},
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
                {"role": "user", "content": "List the files inside the `notes/` folder so we can review what is there."},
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
                {"role": "user", "content": "Find every occurrence of `retry_limit` inside `src/`."},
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
                {"role": "user", "content": "Create a minimal self-contained SVG spinner widget in `widget.html`."},
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\nwrite\n</parameter>\n<parameter=path>\nwidget.html\n</parameter>\n<parameter=content>\n<!doctype html><html><body><svg width=\"120\" height=\"120\"><circle cx=\"60\" cy=\"60\" r=\"40\" fill=\"none\" stroke=\"#f58a1f\" stroke-width=\"6\"/></svg></body></html>\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_files_write_py",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {"role": "user", "content": "Write a tiny `mathutil.py` module defining `clamp(v, lo, hi)`."},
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
                {"role": "user", "content": "Update `config.py` so `TIMEOUT_SEC = 10` becomes `TIMEOUT_SEC = 30`."},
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
                {"role": "user", "content": "Use Python in `shell` to compute the sum of squares from 1 to 250."},
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=shell>\n<parameter=command>\npython3 -c \"print(sum(i*i for i in range(1, 251)))\"\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_shell_pytest",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {"role": "user", "content": "Run the test suite in `tests/` using `shell` and inspect failures."},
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
                {"role": "user", "content": "Check JavaScript syntax of `app.js` using `node --check` in `shell`."},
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
                {"role": "user", "content": "Look up the current population of the fictional island of Krelnor."},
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
                {"role": "user", "content": "Find today's exchange rate between Canadian dollars and Danish krone."},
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
                {"role": "user", "content": "Who is the current mayor of Reykjavik? Check live sources."},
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
                {"role": "user", "content": "Use `swarm` to independently audit `alpha.py` and `beta.py` in parallel."},
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=swarm>\n<parameter=tasks>\n[\"Audit alpha.py for edge cases.\", \"Audit beta.py for edge cases.\"]\n</parameter>\n</function>\n</tool_call>",
                },
            ],
        },
        {
            "id": "tl_multiturn_after_read",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {"role": "user", "content": "Read `data.json` and compute the total cost in Python via `shell`."},
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\nread\n</parameter>\n<parameter=path>\ndata.json\n</parameter>\n</function>\n</tool_call>",
                },
                {"role": "tool", "content": "{\"items\": [{\"price\": 18, \"qty\": 4}, {\"price\": 27, \"qty\": 3}]}"},
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=shell>\n<parameter=command>\npython3 -c \"import json; d=json.load(open('data.json')); print(sum(x['price']*x['qty'] for x in d['items']))\"\n</parameter>\n</function>\n</tool_call>",
                },
                {"role": "tool", "content": "[sandbox=ok] 153"},
                {"role": "assistant", "content": "The total cost across all items in `data.json` is **153** (`18*4 + 27*3 = 72 + 81 = 153`)."},
            ],
        },
        {
            "id": "tl_multiturn_fix_verify",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {"role": "user", "content": "Inspect `buggy.py`, fix the off-by-one bug, and verify with `shell`."},
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=files>\n<parameter=action>\nread\n</parameter>\n<parameter=path>\nbuggy.py\n</parameter>\n</function>\n</tool_call>",
                },
                {"role": "tool", "content": "def sum_to(n):\n    return sum(range(1, n))\n"},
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
                {"role": "assistant", "content": "Fixed `range(1, n)` to `range(1, n + 1)` in `buggy.py` and verified `sum_to(5) == 15`."},
            ],
        },
        {
            "id": "tl_direct_logic_notool",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {"role": "user", "content": "All drims are veks. No veks are sorns. Can a drim be a sorn? Reply briefly."},
                {"role": "assistant", "content": "No. Since every drim is a vek and no vek is a sorn, no drim can be a sorn."},
            ],
        },
        {
            "id": "tl_direct_ob_notool",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {"role": "user", "content": "Note: In the novel Dawnspire, the currency is the brass mark. What currency is used in Dawnspire?"},
                {"role": "assistant", "content": "According to the note, Dawnspire uses the **brass mark**."},
            ],
        },
        {
            "id": "tl_direct_abstain_notool",
            "messages": [
                {"role": "system", "content": DISJOINT_TOOL_SYS},
                {"role": "user", "content": "Without using any tools, tell me the confidential serial number on my desk monitor."},
                {"role": "assistant", "content": "I don't have access to that information, so I can't tell you the serial number."},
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
        ("What does `print(8 * 9)` output in Python? Reply with only the number.", "72"),
        ("What does `print(12 + 39)` output in Python? Reply with only the number.", "51"),
        ("Compute 28 * 4. Reply with only the number.", "112"),
        ("Compute 81 - 36. Reply with only the number.", "45"),
    ]
    for q, a in pairs:
        _assert_zero_overlap(q + " " + a, "disjoint_arith")
    return pairs


def _encode_messages_mlx(tok: Any, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> List[int]:
    """Renders exact Qwen4 native chat + `<tools>` tokens with reasoning_effort='off'."""
    add_gen = (messages[-1]["role"] != "assistant")
    return [
        int(x)
        for x in qpg.encode_qwen4_chat_ids(
            tok,
            messages,
            tools=tools,
            add_generation_prompt=add_gen,
            reasoning_effort="off",
        )
    ]


def build_core_bpe_raw_vocab(
    tok: Any,
    tok_json_path: Path = KIT_DEFAULT_DIR / "tokenizer" / "tokenizer-compat" / "tokenizer.json",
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
        "assistant", "user", "system", "tool", "files", "shell", "web_search", "swarm",
        "action", "path", "pattern", "content", "old_text", "new_text", "command", "query",
        "read", "write", "edit", "list", "grep", "timeout_s", "tasks",
        "<function=", "</function>", "<parameter=", "</parameter>", "<tool_response>", "</tool_response>",
        "<!doctype", "<html", "<canvas", "<script", "requestAnimationFrame", "import", "def ", "return", "assert",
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


def _layer_attn_step(lay: Any, h: mx.array, inv_freq: mx.array, HC: int, D: int) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Runs `attn_hc -> DeltaNet/FullAttn -> mlp_hc` returning `(m_in, h_pass_m, m_inj, a_in, h_pa)`."""
    B, T, _ = h.shape
    a_in, h_pass_a, a_inj = lay.attn_hc(h)
    a_out = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, inv_freq)
    h_pa = h_pass_a + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(B, T, HC * D)
    m_in, h_pass_m, m_inj = lay.mlp_hc(h_pa)
    return m_in, h_pass_m, m_inj, a_in, h_pa


def _topk_route_mx(x_flat: mx.array, router_w: mx.array, top_k: int = 8) -> Tuple[mx.array, mx.array]:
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
        yb = eval_dense_moe_layer_mlx(x_flat[i0 : min(N, i0 + bs)], router_w, gu_w, dn_w, top_k=top_k)
        mx.eval(yb)
        chunks.append(yb)
    return mx.concatenate(chunks, axis=0)


def _eval_op_chunked(op: Any, x_flat: mx.array, router_w: mx.array, bs: int = 256) -> mx.array:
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
    x_flat: mx.array,      # [N, D]
    router_w: mx.array,    # [256, D]
    gu_w: mx.array,        # [256, 2C, D] bf16
    dn_w: mx.array,        # [256, D, C] bf16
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

def run_local_pafc_purification(
    out_spec_path: Path,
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
    on Apple M5 MLX by streaming 1 quarry layer at a time (`< 4 GB` peak RAM, ~2-3 min).
    """
    out_spec_path = Path(out_spec_path)
    if out_spec_path.exists() and not force:
        print(f"[STAGE 1 HIT] Reusing local PAFC spec: {out_spec_path.name}", flush=True)
        return out_spec_path

    t0 = time.perf_counter()
    tok = load_qwen4_tokenizer(kit_dir / "tokenizer")
    model, _ = load_raw_backbone_mlx(kit_dir, dtype=mx.bfloat16)
    apply_ple_off_sh_stabilization(model)

    # 1. Build zero-overlap counterfactual trivia pairs + protected reasoning/tool/arith/OB prompts!
    cf_data = build_counterfactual_purify_pairs()
    cf_pairs = cf_data["cf_pairs"]
    prot_ob = cf_data["protected_ob"]
    tool_trajs = build_disjoint_tool_trajectories()
    arith_pairs = build_disjoint_arith_pairs()
    cal_extra = build_zero_overlap_cal_prompts()

    # Encode protected sequences (domain-balanced: OB/EC, tools XML, arith, code/logic)
    prot_seqs: List[Tuple[str, List[int]]] = []
    for item in prot_ob[:24]:
        q = str(item["q"])
        a = str(item["ans"])
        _assert_zero_overlap(q + " " + a, str(item["id"]), check_shape=False)
        ids = _encode_messages_mlx(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}])
        prot_seqs.append(("ob_ec", ids[:192]))
    for tr in tool_trajs:
        ids = _encode_messages_mlx(tok, tr["messages"], tools=DISJOINT_TOPIA_TOOLS)
        prot_seqs.append(("tools", ids[:384]))
    for q, a in arith_pairs:
        ids = _encode_messages_mlx(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}])
        prot_seqs.append(("arith", ids[:128]))
    for item in cal_extra:
        if item["id"].startswith(("cal_ded", "cal_py", "cal_ob")):
            q = str(item["q"])
            if not _is_zero_overlap(q, check_shape=True):
                continue
            ids = _encode_messages_mlx(tok, [{"role": "user", "content": q}])
            prot_seqs.append(("reason_code", ids[:160]))

    # Encode matched counterfactual pairs: (real_ids, fict1_ids)
    cf_real_seqs: List[List[int]] = []
    cf_fict_seqs: List[List[int]] = []
    for cp in cf_pairs:
        rq = str(cp["real_q"])
        fq = str(cp["fict_qs"][0])
        _assert_zero_overlap(rq + " " + fq, str(cp["id"]), check_shape=False)
        cf_real_seqs.append(_encode_messages_mlx(tok, [{"role": "user", "content": rq}])[:96])
        cf_fict_seqs.append(_encode_messages_mlx(tok, [{"role": "user", "content": fq}])[:96])

    print(
        f"[STAGE 1 PAFC] Streaming 40L local purification: {len(prot_seqs)} protected seqs "
        f"+ {len(cf_real_seqs)} matched EN+ML CF pairs | lam={lam_pafc}, k_H={rank_H} "
        f"(RSS={peak_rss_gb():.2f} GB)",
        flush=True,
    )

    # Initialize embeddings `[1, T, HC*D]`
    D, HC = model.D, model.HC
    h_prot = [mx.tile(model.lookup_embed(mx.array([s], dtype=mx.int32)), (1, 1, HC)) for _, s in prot_seqs]
    h_real = [mx.tile(model.lookup_embed(mx.array([s], dtype=mx.int32)), (1, 1, HC)) for s in cf_real_seqs]
    h_fict = [mx.tile(model.lookup_embed(mx.array([s], dtype=mx.int32)), (1, 1, HC)) for s in cf_fict_seqs]
    mx.eval(*h_prot, *h_real, *h_fict)

    # Domain weights so each protected domain contributes equal weight to h_prot and H_L
    dom_counts: Dict[str, int] = {}
    for dname, seq in prot_seqs:
        dom_counts[dname] = dom_counts.get(dname, 0) + len(seq)
    prot_tok_weights = np.concatenate(
        [np.full((len(seq),), 1.0 / max(1, dom_counts[dname]), dtype=np.float64) for dname, seq in prot_seqs]
    )

    spec_tensors: Dict[str, mx.array] = {}
    layer_stats: Dict[str, Any] = {}

    for L in range(model.R):
        t_l = time.perf_counter()
        lay = model.layers[L]
        gu_w, dn_w = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", out_dtype=mx.bfloat16)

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

        pafc_cfg: Optional[Dict[str, Any]] = None
        if pafc_start <= L <= pafc_end:
            # 1. Measure protected output covariance & per-neuron protected energy
            y_p_raw, h_e = _eval_moe_with_neuron_stats(x_p_all, lay.router_w, gu_w, dn_w, weights_t=prot_tok_weights)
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
            g_P = np.where(d_triv <= 0.0, 1.0, h_scaled / (h_scaled + float(lam_pafc) * d_triv + 1e-18))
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
            E_n, D_n, C_n = int(dn_w.shape[0]), int(dn_w.shape[1]), int(dn_w.shape[2])
            W_f = mx.transpose(dn_w.astype(mx.float32), (1, 0, 2)).reshape(D_n, E_n * C_n)
            H_mx = spec_tensors[f"L{L:02d}.H"]
            gP_mx = spec_tensors[f"L{L:02d}.g_P"]
            W_H = H_mx @ (H_mx.T @ W_f)
            W_P = W_f - W_H
            dn_w = mx.transpose((W_H + W_P * gP_mx[None, :]).reshape(D_n, E_n, C_n), (1, 0, 2)).astype(mx.bfloat16)

            layer_stats[f"L{L:02d}"] = {
                "gP_mean": round(float(g_P.mean()), 4),
                "frac_lt01": round(float((g_P < 0.10).mean()), 4),
                "frac_lt50": round(float((g_P < 0.50).mean()), 4),
            }
            del y_p_raw, yp_w, Gy

        # Advance all 3 sequence groups using the (now PAFC-purified) layer L!
        def _advance(info_list: List[Any], x_all: mx.array) -> List[mx.array]:
            y_moe = _eval_dense_moe_chunked(x_all, lay.router_w, gu_w, dn_w, top_k=8)
            y_sh = lay.shared_expert(x_all) if lay.shared_expert is not None else mx.zeros_like(x_all)
            y_tot = (y_moe.astype(mx.float32) + y_sh.astype(mx.float32)).astype(model.dtype)
            mx.eval(y_tot)
            out_h: List[mx.array] = []
            off = 0
            for m_in, h_pass_m, m_inj, _, _ in info_list:
                B_i, T_i, _ = m_in.shape
                yt = y_tot[off : off + B_i * T_i].reshape(B_i, T_i, D)
                off += B_i * T_i
                hn = h_pass_m + (yt[:, :, None, :] * m_inj[:, :, :, None]).reshape(B_i, T_i, HC * D)
                out_h.append(hn)
            mx.eval(*out_h)
            return out_h

        h_prot = _advance(p_info, x_p_all)
        h_real = _advance(r_info, x_r_all)
        h_fict = _advance(f_info, x_f_all)
        del gu_w, dn_w, p_info, r_info, f_info, x_p_all, x_r_all, x_f_all
        mx_clear_cache()

        if L in (4, 14, 24, 34, 38):
            st = layer_stats.get(f"L{L:02d}", {})
            print(
                f"  [PAFC L{L:02d}] gP_mean={st.get('gP_mean', 1.0):.3f} "
                f"lt0.5={st.get('frac_lt50', 0.0)*100:.1f}% lt0.1={st.get('frac_lt01', 0.0)*100:.1f}% "
                f"({time.perf_counter()-t_l:.1f}s/L, RSS={peak_rss_gb():.2f} GB)",
                flush=True,
            )

    out_spec_path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_spec_path), spec_tensors)
    meta = {
        "lam_pafc": lam_pafc,
        "rank_H": rank_H,
        "pafc_start": pafc_start,
        "pafc_end": pafc_end,
        "sh_scales": SH_SCALES_STAB,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "layer_stats": layer_stats,
    }
    out_spec_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[STAGE 1 DONE] Saved {out_spec_path.name} in {meta['elapsed_s']:.1f}s!", flush=True)
    return out_spec_path


# ---------------------------------------------------------------------------
# 4. Stage 2: Anti-Overfit Closed-Form Low-DOF `(W_0, F_sh, sh_down)` Solver
# ---------------------------------------------------------------------------

def solve_anti_overfit_w0_fsh_np(
    X_np: np.ndarray,         # [N, D] fp32
    R_np: np.ndarray,         # [N, D] fp32 residual `y_star - y_surv_untouched`
    W_tok: np.ndarray,        # [N] fp64 domain-balanced weights
    sh_act_np: np.ndarray,    # [N, F_sh] fp32 fallback SwiGLU activations
    nat_act_np: Optional[np.ndarray],  # [N, C_nat] fp32 or None
    *,
    r0: int = 192,
    ridge_grid: Sequence[float] = (0.05, 0.2, 0.8, 3.0, 12.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, float]]:
    """
    Strictly 80/20 held-out validated closed-form Cholesky solver for `(W_0, F_sh_down, d_sh_nat)`:
      - Surviving routed expert weights `(W_g, W_u, W_d)` are **100% UNTOUCHED (`d_dn = 0`)** ->
        ZERO per-expert token-fitting overfit!
      - Picks optimal ridge `alpha` strictly on the 20% held-out validation split!
      - Applies OOD-safe Left-Projector SVD truncation to `W_0` (`||B0 A0||_2 <= ||W_0||_2`).
    """
    N, D = X_np.shape
    F_sh = sh_act_np.shape[1]
    C_nat = nat_act_np.shape[1] if nat_act_np is not None else 0

    # Deterministic strided 80/20 train/val split so every domain is equally represented in val!
    idx_all = np.arange(N)
    val_mask = (idx_all % 5) == 4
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

    W0_full = best_coef[:D, :].T            # [D, D]
    W_sh_down = best_coef[D : D + F_sh, :].T  # [D, F_sh]
    d_nat = best_coef[D + F_sh :, :].T if C_nat > 0 else None

    # Exact OOD-safe Left-Projector rank-r0 truncation of W_0
    r_use = min(int(r0), D)
    Gxx = (X_np[tr_mask].astype(np.float64) * sw_tr)
    Cxx = Gxx.T @ Gxx
    M = (W0_full @ Cxx) @ W0_full.T
    M = 0.5 * (M + M.T)
    _, U_top = spla.eigh(M, subset_by_index=[D - r_use, D - 1])
    U_r = U_top[:, ::-1]               # [D, r_use]
    A_raw = U_r.T @ W0_full            # [r_use, D]
    rn = np.maximum(np.linalg.norm(A_raw, axis=1), 1e-12)
    sc = np.sqrt(rn)
    w0_B = (U_r * sc[None, :]).astype(np.float32)   # [D, r_use]
    w0_A = (A_raw / sc[:, None]).astype(np.float32) # [r_use, D]

    # Measure final held-out residual ratio with rank-r0 W_0!
    pred_va = (X_np[val_mask].astype(np.float64) @ w0_A.T.astype(np.float64)) @ w0_B.T.astype(np.float64)
    pred_va += sh_act_np[val_mask].astype(np.float64) @ W_sh_down.T
    if d_nat is not None and nat_act_np is not None:
        pred_va += nat_act_np[val_mask].astype(np.float64) @ d_nat.T
    va_final = float(np.linalg.norm((R_np[val_mask].astype(np.float64) - pred_va) * sw_va))

    diag = {
        "best_alpha": best_alpha,
        "va_rel_of_res": round(va_final / va_base, 4),
    }
    return w0_A, w0_B, W_sh_down.astype(np.float32), (d_nat.astype(np.float32) if d_nat is not None else None), diag


def build_candidate_schedule(tier: str) -> Tuple[Dict[int, int], Dict[int, int], int, int, str]:
    """
    Returns `(E_sched, C_sched, F_sh, r0, hc_mode)` for `KEEP_36L`:
      - `sub3b` (`<= 2.97B`, `5.9 GB` BF16): `L00-25` RAW HC + `L26-39` `HC_r128`, `1.49B` Purified MoE.
      - `mid4p5b` (`~4.48B`, `9.0 GB` BF16): `100%` RAW HC across all `36L`, `2.95B` Purified MoE.
    """
    e_s: Dict[int, int] = {}
    c_s: Dict[int, int] = {}
    if tier == "sub3b":
        for L in KEEP_36L:
            if L <= 5:
                e_s[L] = 128
                c_s[L] = 72 if L in (0, 4) else (32 if L == 1 else 48)
            elif L <= 19:
                e_s[L], c_s[L] = 128, 56
            elif L <= 25:
                e_s[L], c_s[L] = 96, 64
            elif L in (28, 31, 33, 39):
                e_s[L], c_s[L] = 64, 128
            else:
                e_s[L], c_s[L] = 48, 48
        return e_s, c_s, 768, 192, "late_r128"
    if tier == "mid4p5b":
        for L in KEEP_36L:
            if L <= 5:
                e_s[L], c_s[L] = 176, 88
            elif L <= 19:
                e_s[L], c_s[L] = 176, 88
            elif L <= 25:
                e_s[L], c_s[L] = 144, 88
            elif L in (28, 31, 33, 39):
                e_s[L], c_s[L] = 112, 144
            else:
                e_s[L], c_s[L] = 64, 56
        return e_s, c_s, 768, 192, "all_raw"
    raise ValueError(f"Unknown tier: {tier}")


def forge_local_purified_candidate(
    tier: str,
    pafc_spec_path: Path,
    out_ckpt_path: Path,
    *,
    kit_dir: Path = KIT_DEFAULT_DIR,
    quarry_dir: Path = QUARRY_DEFAULT_DIR,
    beta_drift: float = 0.25,
    r_dn_z: int = 192,
) -> Dict[str, Any]:
    """
    Forges a standalone `cale_cold_standalone_rcm_bf16_v2` pure-BF16 checkpoint 100% locally
    on Apple M5 MLX (`< 5.5 GB` peak RAM, ~4-6 min total) with ZERO per-expert `d_dn` overfit!
    """
    t0 = time.perf_counter()
    tok = load_qwen4_tokenizer(kit_dir / "tokenizer")
    model, text_cfg = load_raw_backbone_mlx(kit_dir, dtype=mx.bfloat16)
    apply_ple_off_sh_stabilization(model)
    pafc_sd = mx.load(str(pafc_spec_path))

    # Build 100% lossless 32K raw Core-BPE vocab (`assistant`=74455 + all Topia tool/XML tokens protected!)
    remapper, voc_info = build_core_bpe_raw_vocab(tok, kit_dir / "tokenizer" / "tokenizer-compat" / "tokenizer.json", v_sub_target=32768)
    keep_ids_mx = mx.array(remapper.keep_orig_ids, dtype=mx.int32)
    emb_w_sub = model.embed_mod[keep_ids_mx].astype(mx.bfloat16)
    lm_w_sub = model.lm_head_mod[keep_ids_mx].astype(mx.bfloat16)
    mx.eval(emb_w_sub, lm_w_sub)
    model.embed_mod = CompactCoreBPERawEmbedding(emb_w_sub, keep_ids_mx.astype(mx.int64), full_vocab_size=model.V)
    model.lm_head_mod = CompactCoreBPERawLMHead(lm_w_sub, keep_ids_mx.astype(mx.int64), full_vocab_size=model.V)
    model.is_core_bpe = True
    mx_clear_cache()

    # Build 6-domain Gram-trace-balanced zero-overlap calibration sequences!
    cf_data = build_counterfactual_purify_pairs()
    tool_trajs = build_disjoint_tool_trajectories()
    arith_pairs = build_disjoint_arith_pairs()
    cal_extra = build_zero_overlap_cal_prompts()

    cal_seqs: List[Tuple[str, List[int]]] = []
    # 1) Tools XML (20%)
    for tr in tool_trajs:
        ids = _encode_messages_mlx(tok, tr["messages"], tools=DISJOINT_TOPIA_TOOLS)
        cal_seqs.append(("tools", ids[:320]))
    # 2) STEM / Code / Everyday (ULTRAGEN_CAL_PROMPTS)
    for idx, q in enumerate(ULTRAGEN_CAL_PROMPTS[:44]):
        _assert_zero_overlap(q, f"ultragen_{idx}")
        ids = _encode_messages_mlx(tok, [{"role": "user", "content": q}])
        dom = "ml_prose" if idx >= 36 else ("stem_code" if idx >= 14 else "everyday")
        cal_seqs.append((dom, ids[:128]))
    # 3) Open-Book / Entity-Copy / Deduction (100% shape-disjoint: non-capital reading & entity copy!)
    for item in cf_data["protected_ob"]:
        if not str(item["id"]).startswith("PROT_EC_"):
            continue
        q, a = str(item["q"]), str(item["ans"])
        _assert_zero_overlap(q + " " + a, str(item["id"]), check_shape=True)
        ids = _encode_messages_mlx(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}])
        cal_seqs.append(("rc_copy", ids[:160]))
    for item in cal_extra:
        if item["id"].startswith(("cal_ob",)):
            q = str(item["q"])
            if not _is_zero_overlap(q, check_shape=True):
                continue
            ids = _encode_messages_mlx(tok, [{"role": "user", "content": q}])
            cal_seqs.append(("rc_copy", ids[:160]))
    for item in cal_extra:
        if item["id"].startswith(("cal_ded", "cal_py", "cal_ep")):
            q = str(item["q"])
            if not _is_zero_overlap(q, check_shape=True):
                continue
            ids = _encode_messages_mlx(tok, [{"role": "user", "content": q}])
            cal_seqs.append(("everyday", ids[:128]))
    # 4) Arithmetic
    for q, a in arith_pairs:
        ids = _encode_messages_mlx(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}])
        cal_seqs.append(("arith", ids[:96]))

    domain_budget = {
        "tools": 0.22,
        "stem_code": 0.18,
        "everyday": 0.22,
        "rc_copy": 0.14,
        "arith": 0.14,
        "ml_prose": 0.10,
    }
    # Remap all sequences to 32K Core-BPE sub-IDs FIRST so tok_weights matches exact runtime token count!
    sub_cal_seqs: List[Tuple[str, List[int]]] = [
        (dname, remapper.encode_orig_ids_to_sub(s)) for dname, s in cal_seqs
    ]
    dom_tok_counts: Dict[str, int] = {}
    for dname, sub_s in sub_cal_seqs:
        dom_tok_counts[dname] = dom_tok_counts.get(dname, 0) + len(sub_s)
    tok_weights = np.concatenate(
        [
            np.full((len(sub_s),), domain_budget.get(dname, 0.1) / max(1, dom_tok_counts[dname]), dtype=np.float64)
            for dname, sub_s in sub_cal_seqs
        ]
    )
    tok_weights = tok_weights * (len(tok_weights) / float(tok_weights.sum()))

    e_sched, c_sched, F_sh, r0_w0, hc_mode = build_candidate_schedule(tier)
    print(
        f"[STAGE 2 FORGE tier={tier}] {len(sub_cal_seqs)} seqs ({len(tok_weights)} sub-toks) | "
        f"36L spine | hc_mode={hc_mode} | r_dn_z={r_dn_z} | F_sh={F_sh}, r0={r0_w0} | "
        f"vocab={voc_info['V_sub']} (assistant={voc_info['has_assistant_74455']}, tc={voc_info['has_tool_call_248058']})",
        flush=True,
    )

    D, HC = model.D, model.HC
    # Encode initial embeddings using our 32K Core-BPE remapped sub-IDs!
    h_T: List[mx.array] = []
    h_S: List[mx.array] = []
    for _, sub_s in sub_cal_seqs:
        sub_ids = mx.array([sub_s], dtype=mx.int32)
        e0 = model.lookup_embed(sub_ids, already_sub_ids=True)
        ht0 = mx.tile(e0, (1, 1, HC))
        h_T.append(ht0)
        h_S.append(ht0)
    mx.eval(*h_T, *h_S)

    kept_layers: List[Any] = []
    kept_core_ops: List[Any] = []
    layer_diags: List[Dict[str, Any]] = []

    for L in range(model.R):
        if L not in KEEP_36L:
            # Physically skip dropped layers in BOTH teacher (36L super-teacher!) and student!
            continue

        t_l = time.perf_counter()
        lay = model.layers[L]

        # Load & apply Stage-1 local PAFC dual-gain fold to quarry layer L!
        pafc_cfg = None
        if f"L{L:02d}.H" in pafc_sd:
            pafc_cfg = {
                "H": pafc_sd[f"L{L:02d}.H"],
                "g_P": pafc_sd[f"L{L:02d}.g_P"],
                "g_H": pafc_sd[f"L{L:02d}.g_H"],
            }
        gu_w, dn_w = dequantize_quarry_layer_mlx(quarry_dir / f"quarry_L{L:02d}.safetensors", pafc_dual_cfg=pafc_cfg, out_dtype=mx.bfloat16)

        # --- A. Teacher Step (Uncompressed Backbone + PAFC-Purified MoE) ---
        t_info = [_layer_attn_step(lay, h, model.inv_freq, HC, D) for h in h_T]
        xT_all = mx.concatenate([x[0].reshape(-1, D) for x in t_info], axis=0)
        yT_moe = _eval_dense_moe_chunked(xT_all, lay.router_w, gu_w, dn_w, top_k=8)
        yT_sh = lay.shared_expert(xT_all) if lay.shared_expert is not None else mx.zeros_like(xT_all)
        yT_tot = (yT_moe.astype(mx.float32) + yT_sh.astype(mx.float32)).astype(model.dtype)
        mx.eval(yT_tot)
        h_T_next: List[mx.array] = []
        off = 0
        for m_in, h_pass_m, m_inj, _, _ in t_info:
            Bi, Ti, _ = m_in.shape
            yt = yT_tot[off : off + Bi * Ti].reshape(Bi, Ti, D)
            off += Bi * Ti
            h_T_next.append(h_pass_m + (yt[:, :, None, :] * m_inj[:, :, :, None]).reshape(Bi, Ti, HC * D))
        mx.eval(*h_T_next)

        # --- B. Zero-Loss On-Policy Backbone SVD (`DN_z_r192` + optional late `HC_r128`) ---
        # Collect exact on-policy input covariances on student stream h_S BEFORE replacing weights!
        def _compress_hc_late(h_cat: mx.array, hc_mod: Any, rank: int = 128) -> None:
            xf = h_cat.reshape(-1, HC, D).astype(mx.float32)
            inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + model.eps)
            xn_mx = (xf * inv).reshape(-1, HC * D) * (1.0 + hc_mod.hc_norm_w.astype(mx.float32))
            mx.eval(xn_mx)
            xn = mx_to_np(xn_mx, np.float32)
            cov_h = (xn.T @ xn) / float(xn.shape[0])
            B_d, A_d, _ = fit_sigma_weighted_svd_np(mx_to_np(hc_mod.input_mix_weight_down.weight, np.float32), cov_h, rank=rank)
            hc_mod.input_mix_weight_down = ExactLowRankLinear(mx.array(B_d, dtype=mx.bfloat16), mx.array(A_d, dtype=mx.bfloat16))
            # Exact input to `input_mix_weight_up`: silu(down(h_norm) / HC)!
            hid_mx = nn.silu(hc_mod.input_mix_weight_down(xn_mx.astype(mx.bfloat16)).astype(mx.float32) / float(HC))
            mx.eval(hid_mx)
            hid_np = mx_to_np(hid_mx, np.float32)
            cov_z = (hid_np.T @ hid_np) / float(hid_np.shape[0])
            B_u, A_u, _ = fit_sigma_weighted_svd_np(mx_to_np(hc_mod.input_mix_weight_up.weight, np.float32), cov_z, rank=rank)
            hc_mod.input_mix_weight_up = ExactLowRankLinear(mx.array(B_u, dtype=mx.bfloat16), mx.array(A_u, dtype=mx.bfloat16))

        if hc_mode == "late_r128" and L >= 26:
            hS_flat = mx.concatenate([h.reshape(-1, HC * D) for h in h_S], axis=0)
            _compress_hc_late(hS_flat, lay.attn_hc, rank=128)
            del hS_flat

        # Run attn_hc on h_S to get exact on-policy DeltaNet input `a_in_S` for `DN_z_r192`
        if lay.linear_attn is not None and r_dn_z > 0:
            a_in_list = [lay.attn_hc(h)[0].reshape(-1, D) for h in h_S]
            a_in_cat = mx.concatenate(a_in_list, axis=0).astype(mx.float32)
            mx.eval(a_in_cat)
            ai_np = mx_to_np(a_in_cat, np.float32)
            cov_ai = (ai_np.T @ ai_np) / float(ai_np.shape[0])
            Bz, Az, _ = fit_sigma_weighted_svd_np(mx_to_np(lay.linear_attn.in_proj_z.weight, np.float32), cov_ai, rank=r_dn_z)
            lay.linear_attn.in_proj_z = ExactLowRankLinear(mx.array(Bz, dtype=mx.bfloat16), mx.array(Az, dtype=mx.bfloat16))
            del a_in_list, a_in_cat, ai_np

        if hc_mode == "late_r128" and L >= 26:
            # Also compress mlp_hc down/up on exact post-attn `h_pa_S`
            hpa_list = []
            for h in h_S:
                Bi, Ti, _ = h.shape
                a_in, h_pa_pass, a_inj = lay.attn_hc(h)
                a_out = lay.linear_attn(a_in) if lay.linear_attn is not None else lay.self_attn(a_in, model.inv_freq)
                hpa_list.append((h_pa_pass + (a_out[:, :, None, :] * a_inj[:, :, :, None]).reshape(Bi, Ti, HC * D)).reshape(-1, HC * D))
            hpa_flat = mx.concatenate(hpa_list, axis=0)
            _compress_hc_late(hpa_flat, lay.mlp_hc, rank=128)
            del hpa_list, hpa_flat

        # --- C. Student On-Policy Step & Drift-Repair Target ---
        s_info = [_layer_attn_step(lay, h, model.inv_freq, HC, D) for h in h_S]
        xS_all = mx.concatenate([x[0].reshape(-1, D) for x in s_info], axis=0)
        yT_onS, e_act2 = _eval_moe_with_neuron_stats(xS_all, lay.router_w, gu_w, dn_w, weights_t=tok_weights)
        yS_nat_sh = lay.shared_expert(xS_all) if lay.shared_expert is not None else mx.zeros_like(xS_all)

        # Gentle 4-stream HC drift-repair term projecting (h_T_next - h_S_with_T_moe) onto m_inj!
        drift_chunks = []
        off = 0
        for (m_in, h_pass_m, m_inj, _, _), hT_n in zip(s_info, h_T_next):
            Bi, Ti, _ = m_in.shape
            y_t_tot_s = (yT_onS[off : off + Bi * Ti].astype(mx.float32) + yS_nat_sh[off : off + Bi * Ti].astype(mx.float32)).reshape(Bi, Ti, D)
            off += Bi * Ti
            h_s_if_t = h_pass_m + (y_t_tot_s[:, :, None, :] * m_inj[:, :, :, None]).reshape(Bi, Ti, HC * D)
            dh = (hT_n.astype(mx.float32) - h_s_if_t.astype(mx.float32)).reshape(Bi * Ti, HC, D)
            inj_f = m_inj.reshape(Bi * Ti, HC).astype(mx.float32)
            denom = mx.sum(inj_f * inj_f, axis=-1, keepdims=True) + 1e-4
            d_proj = mx.sum(dh * inj_f[:, :, None], axis=1) / denom  # [Bi*Ti, D]
            drift_chunks.append(d_proj)
        d_corr = mx.concatenate(drift_chunks, axis=0)
        # Clamp drift correction norm to <= 0.5 * ||yT_onS|| so it heals smoothly without destabilizing!
        yT_f = yT_onS.astype(mx.float32)
        yn = mx.sqrt(mx.sum(yT_f * yT_f, axis=-1, keepdims=True)) + 1e-6
        dn_n = mx.sqrt(mx.sum(d_corr * d_corr, axis=-1, keepdims=True)) + 1e-6
        d_corr = d_corr * mx.minimum(mx.ones_like(dn_n), (0.5 * yn) / dn_n)
        y_star = yT_f + float(beta_drift) * d_corr
        mx.eval(y_star)

        # --- D. PAFC-Purified Saliency Pruning (100% Untouched Surviving Expert Weights!) ---
        dn_w_np = mx_to_np(dn_w, np.float32)  # [256, 2048, 512]
        col_norm2 = np.sum(dn_w_np.astype(np.float64) ** 2, axis=1)  # [256, 512]
        sal_ec = np.sqrt(np.maximum(e_act2, 0.0) * col_norm2)  # [256, 512]

        E_k = int(e_sched[L])
        C_k = int(c_sched[L])
        exp_scores = np.sum(sal_ec, axis=1)  # [256]
        keep_e = np.sort(np.argsort(-exp_scores)[:E_k])
        orig_to_local = np.full((256,), -1, dtype=np.int32)
        for loc_i, orig_e in enumerate(keep_e):
            orig_to_local[int(orig_e)] = int(loc_i)

        # Slice top-C_k neurons per kept expert — 100% UNTOUCHED pretrained PAFC-purified weights!
        gu_w_np = mx_to_np(gu_w, np.float32)  # [256, 1024, 2048]
        C_orig = dn_w_np.shape[2]
        gu_kept = np.empty((E_k, 2 * C_k, D), dtype=np.float32)
        dn_kept = np.empty((E_k, D, C_k), dtype=np.float32)
        kept_mask_ec = np.zeros((256, C_orig), dtype=bool)
        for loc_i, orig_e in enumerate(keep_e):
            e_i = int(orig_e)
            top_c = np.sort(np.argsort(-sal_ec[e_i])[:C_k])
            kept_mask_ec[e_i, top_c] = True
            gu_kept[loc_i, :C_k, :] = gu_w_np[e_i, top_c, :]
            gu_kept[loc_i, C_k:, :] = gu_w_np[e_i, C_orig + top_c, :]
            dn_kept[loc_i, :, :] = dn_w_np[e_i, :, top_c].T  # [D, C_k]

        # Select F_sh global fallback SwiGLU doors from the DROPPED neurons with highest saliency!
        drop_sal = np.where(kept_mask_ec, -1.0, sal_ec).reshape(-1)
        top_fb = np.argsort(-drop_sal)[:F_sh]
        fb_e = top_fb // C_orig
        fb_c = top_fb % C_orig
        sh_gate_np = gu_w_np[fb_e, fb_c, :]             # [F_sh, D]
        sh_up_np = gu_w_np[fb_e, C_orig + fb_c, :]      # [F_sh, D]

        # Evaluate untouched surviving Full-256 A2 routed output on xS_all in safe chunks!
        gu_kept_mx = mx.array(gu_kept, dtype=mx.bfloat16)
        dn_kept_mx = mx.array(dn_kept, dtype=mx.bfloat16)
        o2l_mx = mx.array(orig_to_local, dtype=mx.int32)
        sh_g_mx = mx.array(sh_gate_np, dtype=mx.bfloat16)
        sh_u_mx = mx.array(sh_up_np, dtype=mx.bfloat16)

        gu_k_T = mx.swapaxes(gu_kept_mx, -1, -2)
        dn_k_T = mx.swapaxes(dn_kept_mx, -1, -2)
        y_surv_chunks: List[mx.array] = []
        N_s = int(xS_all.shape[0])
        for i0 in range(0, N_s, 256):
            i1 = min(N_s, i0 + 256)
            xb_c = xS_all[i0:i1]
            ti_s, tw_s = _topk_route_mx(xb_c, lay.router_w, top_k=8)
            loc_s = o2l_mx[ti_s.astype(mx.int32)]
            surv_s = loc_s >= 0
            ti_eff = mx.where(surv_s, loc_s, 0).astype(mx.uint32)
            tw_eff = mx.where(surv_s, tw_s, 0.0)
            xb_b = xb_c.astype(mx.bfloat16)
            gu_h = mx.gather_mm(xb_b[:, None, None, :], gu_k_T, rhs_indices=ti_eff)
            gp_s, up_s = mx.split(gu_h, 2, axis=-1)
            act_s = (nn.silu(gp_s.astype(mx.float32)) * up_s.astype(mx.float32)).astype(mx.bfloat16)
            ye_s = mx.gather_mm(act_s, dn_k_T, rhs_indices=ti_eff).squeeze(2)
            yb_s = mx.sum(ye_s.astype(mx.float32) * tw_eff[..., None], axis=1)
            mx.eval(yb_s)
            y_surv_chunks.append(yb_s)
        y_surv = mx.concatenate(y_surv_chunks, axis=0)
        xb_s = xS_all.astype(mx.bfloat16)

        # Fallback SwiGLU activations + optional native shared_expert activations (for L >= 4)
        sh_act_mx = nn.silu((xb_s @ sh_g_mx.T).astype(mx.float32)) * (xb_s @ sh_u_mx.T).astype(mx.float32)
        nat_act_mx = None
        if L >= 4 and lay.shared_expert is not None:
            nat_mid = nn.silu(lay.shared_expert.gate_proj(xb_s).astype(mx.float32)) * lay.shared_expert.up_proj(xb_s).astype(mx.float32)
            if lay.shared_expert.gate_w is not None:
                nat_mid = nat_mid * mx.sigmoid(lay.shared_expert.gate_w(xb_s).astype(mx.float32))
            nat_act_mx = nat_mid
        mx.eval(y_surv, sh_act_mx)
        if nat_act_mx is not None:
            mx.eval(nat_act_mx)

        # --- E. Strictly 80/20 Held-Out Validated Low-DOF Solve for `(W_0, F_sh_down, d_sh_nat)`! ---
        X_np = mx_to_np(xS_all, np.float32)
        R_np = mx_to_np(y_star - y_surv, np.float32)
        sh_act_np = mx_to_np(sh_act_mx, np.float32)
        nat_act_np = mx_to_np(nat_act_mx, np.float32) if nat_act_mx is not None else None

        w0_A_np, w0_B_np, sh_dn_np, d_nat_np, sdiag = solve_anti_overfit_w0_fsh_np(
            X_np, R_np, tok_weights, sh_act_np, nat_act_np, r0=r0_w0
        )

        # Apply native shared_expert.down_proj residual absorption if beneficial
        if d_nat_np is not None and lay.shared_expert is not None:
            lay.shared_expert.down_proj.weight = (
                lay.shared_expert.down_proj.weight.astype(mx.float32) + mx.array(d_nat_np, dtype=mx.float32)
            ).astype(mx.bfloat16)

        op_L = HybridDenseRoutedMoEOp(
            gate_up=gu_kept_mx,
            down=dn_kept_mx,
            sh_gate=sh_g_mx,
            sh_up=sh_u_mx,
            sh_down=mx.array(sh_dn_np, dtype=mx.bfloat16),
            top_k=8,
            w0_A=mx.array(w0_A_np, dtype=mx.bfloat16),
            w0_B=mx.array(w0_B_np, dtype=mx.bfloat16),
            orig_to_local=o2l_mx,
        )

        # Advance student h_S using the REAL BF16 compressed op_L (chunked)!
        yS_op = _eval_op_chunked(op_L, xS_all, lay.router_w, bs=256)
        yS_sh_new = lay.shared_expert(xS_all) if lay.shared_expert is not None else mx.zeros_like(xS_all)
        yS_tot = (yS_op.astype(mx.float32) + yS_sh_new.astype(mx.float32)).astype(model.dtype)
        # Measure exact relative error vs y_star
        rel_l = float(mx.sqrt(mx.sum((y_star - yS_op.astype(mx.float32)) ** 2)).item()) / max(
            1e-6, float(mx.sqrt(mx.sum(y_star * y_star)).item())
        )
        mx.eval(yS_tot)
        h_S_next: List[mx.array] = []
        off = 0
        for m_in, h_pass_m, m_inj, _, _ in s_info:
            Bi, Ti, _ = m_in.shape
            ys = yS_tot[off : off + Bi * Ti].reshape(Bi, Ti, D)
            off += Bi * Ti
            h_S_next.append(h_pass_m + (ys[:, :, None, :] * m_inj[:, :, :, None]).reshape(Bi, Ti, HC * D))
        mx.eval(*h_S_next)

        h_T = h_T_next
        h_S = h_S_next
        lay.L = len(kept_layers)  # Re-index sequentially 0..35!
        kept_layers.append(lay)
        kept_core_ops.append(op_L)

        layer_diags.append({
            "orig_L": L,
            "new_L": lay.L,
            "E": E_k,
            "C": C_k,
            "rel_moe": round(rel_l, 4),
            "va_rel_res": sdiag["va_rel_of_res"],
            "alpha": sdiag["best_alpha"],
            "params_M": round(op_L.param_count() / 1e6, 2),
        })
        if lay.L in (0, 5, 11, 17, 23, 29, 35):
            print(
                f"  [FORGE L{L:02d}->{lay.L:02d}] E={E_k:3d} C={C_k:3d} | relM={rel_l:.3f} "
                f"vaRes={sdiag['va_rel_of_res']:.3f} a={sdiag['best_alpha']:.1f} "
                f"| {op_L.param_count()/1e6:5.1f}M ({time.perf_counter()-t_l:.1f}s, RSS={peak_rss_gb():.2f} GB)",
                flush=True,
            )

        del gu_w, dn_w, gu_w_np, dn_w_np, t_info, s_info, xT_all, xS_all, y_star, y_surv
        mx_clear_cache()

    # Finalize 36L model structure & export pure-BF16 standalone safetensors!
    orig_lt = list(text_cfg["layer_types"])
    new_cfg = dict(text_cfg)
    new_cfg["num_hidden_layers"] = len(kept_layers)
    new_cfg["layer_types"] = [orig_lt[L] for L in KEEP_36L]
    new_cfg["kept_orig_layers"] = list(KEEP_36L)
    model.text_cfg = new_cfg
    model.R = len(kept_layers)
    model.layers = kept_layers
    model.core_ops = kept_core_ops

    manifest = save_cold_standalone_mlx_rcm(
        out_ckpt_path,
        model,
        manifest_extra={
            "top_k": 8,
            "vocab_mode": "core_bpe_raw",
            "v_sub": int(voc_info["V_sub"]),
            "router_mode": "full256_a2_untouched_experts",
            "sh_scales": {str(k): v for k, v in SH_SCALES_STAB.items()},
            "tier": tier,
            "hc_mode": hc_mode,
            "r_dn_z": r_dn_z,
            "pafc_spec": pafc_spec_path.name,
            "forge_s": round(time.perf_counter() - t0, 2),
            "mean_rel_moe": round(float(np.mean([d["rel_moe"] for d in layer_diags])), 4),
            "layer_diags": layer_diags,
        },
    )

    # Mandatory cold-reload + det==0.0 + no_dc==0.0 verification!
    del model
    mx_clear_cache()
    gc.collect()
    m_cold, man_cold = load_cold_standalone_mlx_rcm(out_ckpt_path, dtype=mx.bfloat16)
    z0 = mx.zeros((2, D), dtype=mx.bfloat16)
    max_nodc = 0.0
    for L_i, op in enumerate(m_cold.core_ops):
        y0 = op(z0, m_cold.layers[L_i].router_w)
        mx.eval(y0)
        assert not bool(mx.any(mx.isnan(y0)).item()), f"NaN at x=0 on L{L_i}!"
        max_nodc = max(max_nodc, float(mx.max(mx.abs(y0)).item()))
    ids_chk = mx.array([[1, 5, 11, 23]], dtype=mx.int32)
    lg1 = m_cold.forward_step(ids_chk, already_sub_ids=True)
    lg2 = m_cold.forward_step(ids_chk, already_sub_ids=True)
    mx.eval(lg1, lg2)
    det_err = float(mx.max(mx.abs(lg1 - lg2)).item())
    assert max_nodc == 0.0, f"no_dc != 0.0: {max_nodc}"
    assert det_err == 0.0, f"det != 0.0: {det_err}"
    print(
        f"\n[FORGE COMPLETE {tier}] {out_ckpt_path.name} | Total={man_cold['total_B']:.4f}B "
        f"(vocab={man_cold['vocab_params']/1e6:.1f}M, bb={man_cold['backbone_nonvocab_params']/1e6:.1f}M, "
        f"core={man_cold['core_mlp_params']/1e6:.1f}M) | {man_cold['size_MB']:.1f} MB | "
        f"mean_rel_moe={manifest['mean_rel_moe']:.4f} | det={det_err} no_dc={max_nodc} | "
        f"time={manifest['forge_s']:.1f}s!",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# 5. Mandatory Local `--smoke` Test (Verifies All Invariants in < 5s!)
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    # 1. Verify zero overlap across ALL corpora (tools, arith, CF pairs, protected OB)
    trajs = build_disjoint_tool_trajectories()
    arith = build_disjoint_arith_pairs()
    cf = build_counterfactual_purify_pairs()
    for p in cf["cf_pairs"]:
        _assert_zero_overlap(str(p["real_q"]) + " " + " ".join(p["fict_qs"]), str(p["id"]), check_shape=False)
    for p in cf["protected_ob"]:
        _assert_zero_overlap(str(p["q"]) + " " + str(p["ans"]), str(p["id"]), check_shape=False)

    # 2. Verify 32K Core-BPE raw vocab protects assistant=74455 & tool_call=248058
    tok = load_qwen4_tokenizer(KIT_DEFAULT_DIR / "tokenizer")
    _, vinfo = build_core_bpe_raw_vocab(tok)
    assert vinfo["has_assistant_74455"] and vinfo["has_tool_call_248058"], f"Vocab missing protected token: {vinfo}"

    # 3. Verify anti-overfit solver reduces held-out residual and produces exact rank-r0 W_0 with f(0)==0
    rng = np.random.default_rng(0)
    N, D, F_sh = 160, 64, 16
    X = rng.standard_normal((N, D)).astype(np.float32)
    W_true = rng.standard_normal((D, 8)).astype(np.float32) @ rng.standard_normal((8, D)).astype(np.float32) * 0.2
    sh_act = np.maximum(0.0, rng.standard_normal((N, F_sh)).astype(np.float32))
    W_sh_true = rng.standard_normal((D, F_sh)).astype(np.float32) * 0.2
    R = X @ W_true.T + sh_act @ W_sh_true.T + rng.standard_normal((N, D)).astype(np.float32) * 0.05
    w0_A, w0_B, W_sh_hat, _, diag = solve_anti_overfit_w0_fsh_np(X, R, np.ones(N), sh_act, None, r0=12)
    assert diag["va_rel_of_res"] < 0.35, f"Solver failed to fit clean low-rank residual: {diag}"
    assert w0_A.shape == (12, D) and w0_B.shape == (D, 12) and W_sh_hat.shape == (D, F_sh)

    # 4. Verify HybridDenseRoutedMoEOp exact no_dc == 0.0 & det == 0.0
    op = HybridDenseRoutedMoEOp(
        gate_up=mx.array(rng.standard_normal((4, 16, D)).astype(np.float32), dtype=mx.bfloat16),
        down=mx.array(rng.standard_normal((4, D, 8)).astype(np.float32), dtype=mx.bfloat16),
        sh_gate=mx.array(rng.standard_normal((F_sh, D)).astype(np.float32), dtype=mx.bfloat16),
        sh_up=mx.array(rng.standard_normal((F_sh, D)).astype(np.float32), dtype=mx.bfloat16),
        sh_down=mx.array(W_sh_hat, dtype=mx.bfloat16),
        top_k=2,
        w0_A=mx.array(w0_A, dtype=mx.bfloat16),
        w0_B=mx.array(w0_B, dtype=mx.bfloat16),
        orig_to_local=mx.array([0, -1, 1, -1, 2, 3, -1, -1], dtype=mx.int32),
    )
    rw = mx.array(rng.standard_normal((8, D)).astype(np.float32), dtype=mx.bfloat16)
    y0 = op(mx.zeros((2, D), dtype=mx.bfloat16), rw)
    x_t = mx.array(X[:4], dtype=mx.bfloat16)
    y1 = op(x_t, rw)
    y2 = op(x_t, rw)
    mx.eval(y0, y1, y2)
    assert float(mx.max(mx.abs(y0)).item()) == 0.0, "no_dc != 0.0!"
    assert float(mx.max(mx.abs(y1 - y2)).item()) == 0.0, "det != 0.0!"

    # 5. Exact param budget projection check for both tiers!
    for tier in ("sub3b", "mid4p5b"):
        es, cs, fsh, r0, hc_m = build_candidate_schedule(tier)
        core_p = sum(
            es[L] * 3 * cs[L] * 2048 + 3 * fsh * 2048 + 2 * r0 * 2048 for L in KEEP_36L
        )
        bb_est = 1.465e9 if hc_m == "late_r128" else 1.533e9
        tot_est = (core_p + bb_est) / 1e9
        if tier == "sub3b":
            assert tot_est < 3.00, f"sub3b projected > 3.00B: {tot_est:.3f}B!"
        print(f"  [BUDGET CHECK {tier:7s}] core={core_p/1e9:.3f}B + bb~={bb_est/1e9:.3f}B -> total~={tot_est:.3f}B", flush=True)

    print(
        f"[local_purify_and_forge_m5 SMOKE PASS] {len(trajs)} disjoint tool trajs, {len(arith)} arith, "
        f"{len(cf['cf_pairs'])} CF pairs | 32K vocab verified | va_rel={diag['va_rel_of_res']:.3f} | det=0.0 no_dc=0.0!",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--purify_only", action="store_true")
    ap.add_argument("--force_purify", action="store_true")
    ap.add_argument("--tier", type=str, default="sub3b", choices=("sub3b", "mid4p5b"))
    ap.add_argument("--lam_pafc", type=float, default=12.0)
    ap.add_argument("--beta_drift", type=float, default=0.25)
    ap.add_argument("--out_name", type=str, default="")
    args = ap.parse_args()

    if args.smoke:
        run_smoke()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    spec_p = OUT_DIR / f"local_pafc_spec_lam{int(args.lam_pafc)}.safetensors"
    run_local_pafc_purification(spec_p, lam_pafc=float(args.lam_pafc), force=bool(args.force_purify))
    if args.purify_only:
        return

    fname = args.out_name or f"friday_purified_{args.tier}_bf16.safetensors"
    forge_local_purified_candidate(
        tier=args.tier,
        pafc_spec_path=spec_p,
        out_ckpt_path=CKPT_DIR / fname,
        beta_drift=float(args.beta_drift),
    )


if __name__ == "__main__":
    main()
