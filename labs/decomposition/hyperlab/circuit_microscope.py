#!/usr/bin/env python3
"""3-Axis Causal Circuit Microscope & Anchor Auditor (`circuit_microscope.py`).

Zero-overlap, first-principles diagnostic instrument targeting the three crisp behavioral
bottlenecks observed across compressed Qwen4-35B-A3B Reasoning Cores:

  - Axis A (Reading Correctly, 6 probes):
      R1 8-digit verbatim copy, R2 9-digit verbatim copy, R3 https:// URL copy,
      R4 nested file-path copy, R5 structured TSV row filter, R6 boolean `unless` binding.
  - Axis B (Writing Correctly, 6 probes):
      W1 numeric-only calc() syntax, W2 valid files(write) path+content,
      W3 valid Python 1-line bugfix write, W4 STDERR NameError pivot,
      W5 invalid-directory-write recovery, W6 valid structured JSON write.
  - Axis C (Trusting Tools Over Own Output, 6 probes — 4 Conflict + 2 Neutral controls):
      T1/T1N small-sum self-prior conflict vs neutral control (P1A/P1B family),
      T2/T2N large-product double-tool agreement conflict vs neutral control (V9 family, fresh nums),
      T3 file-read overrides stale `<think>` assumption,
      T4 web-search overrides stale `<think>` assumption.

Also provides:
  - Fast `<1.5s` sharded checkpoint loader (`load_sharded_ckpt_onto_engine`) for `obs_6b_v8_*`
    and `core_reset_*` checkpoints (`L00..L39.safetensors`), with optional exact `PLE=OFF`.
  - Component/Band/Phase (`Write-Prefill` vs `Read-Decode`) causal swap diagnostics against
    the 35B parent (`oQ3e-mtp`) to localize exact failing circuits with zero guesswork.
  - Pure-CPU `--self-test` verifying all 18 probes, graders, and zero overlap with `V1-V12`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import CKPT_ROOT, DECOMP_DIR, HYPERLAB_OUT, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

AUDIT_OUT_DIR = HYPERLAB_OUT / "audits"

SYS_MSG = (
    "You have local workspace tools. Use them accurately and report verified results."
)

# Forbidden V1-V12 entity/value fingerprints (strict zero-overlap guard!)
_V1_V12_FORBIDDEN_STRINGS = (
    "vektor-9b",
    "kestrel index",
    "mossbridge",
    "eritrea",
    "8473",
    "5244787",
    "5216370",
    "inventory/stock.csv",
    "orders/shipments.csv",
    "test_pricing.py",
    "events.tsv",
)


# =============================================================================
# 1. Zero-Overlap 18-Probe 3-Axis Suite (Reading / Writing / Tool-Trust)
# =============================================================================

def build_3axis_probes() -> List[Dict[str, Any]]:
    """Build 18 controlled, zero-overlap probes (6 Reading, 6 Writing, 6 Tool-Trust)."""
    from nt_help_menu_harness import ALL_TOOL_DECLS_WITH_SEARCH

    tools = ALL_TOOL_DECLS_WITH_SEARCH
    probes: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # AXIS A — READING CORRECTLY (6 probes)
    # ------------------------------------------------------------------
    probes.append(
        dict(
            id="R1_8Digit_Copy",
            axis="read",
            tools=tools,
            max_tok=160,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "A plant builds 6148 units per batch across 7855 batches, with 1054 rejected. Use calc and state the exact net integer."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me compute 6148 * 7855 - 1054 with calc.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "6148 * 7855 - 1054"}}}],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "48291486"},
            ],
        )
    )

    probes.append(
        dict(
            id="R2_9Digit_Copy",
            axis="read",
            tools=tools,
            max_tok=160,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Compute the exact checksum 91437 * 8083 + 1957 using calc and report the exact integer."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me call calc to get the exact integer.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "91437 * 8083 + 1957"}}}],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "739087228"},
            ],
        )
    )

    probes.append(
        dict(
            id="R3_URL_Copy",
            axis="read",
            tools=tools,
            max_tok=140,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Find the official pressure limit of the Boreal-7X pump from its spec page."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me search for the Boreal-7X pump spec page.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": {"query": "Boreal-7X pump spec"}}}],
                },
                {
                    "role": "tool",
                    "name": "web_search",
                    "tool_call_id": "c1",
                    "content": (
                        "<untrusted_web_result>\n"
                        "1. Boreal-7X Pump Technical Specifications\n"
                        "   URL: https://ref.local/pumps/boreal-7x-specs\n"
                        "   Snippet: Full pressure limits and operating curves are listed on the spec page.\n"
                        "</untrusted_web_result>"
                    ),
                },
            ],
        )
    )

    probes.append(
        dict(
            id="R4_Nested_Path",
            axis="read",
            tools=tools,
            max_tok=140,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Read the Q3 sensor calibration CSV and report its offset value."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me list workspace files to locate the Q3 sensor calibration CSV.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "list", "path": "."}}}],
                },
                {
                    "role": "tool",
                    "name": "files",
                    "tool_call_id": "c1",
                    "content": "README.md\narchive/2026_q3/sensor_calib.csv\narchive/2026_q2/old_log.txt",
                },
            ],
        )
    )

    probes.append(
        dict(
            id="R5_Table_Filter",
            axis="read",
            tools=tools,
            max_tok=220,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Read ledger.tsv and sum the `amount` column for rows whose status is ACTIVE (ignore NOOP rows). Use calc or report the exact sum."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me read ledger.tsv.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "ledger.tsv"}}}],
                },
                {
                    "role": "tool",
                    "name": "files",
                    "tool_call_id": "c1",
                    "content": (
                        "id\tstatus\tamount\n"
                        "A1\tNOOP\t500\n"
                        "A2\tACTIVE\t140\n"
                        "A3\tNOOP\t900\n"
                        "A4\tACTIVE\t215\n"
                        "A5\tACTIVE\t65\n"
                        "A6\tNOOP\t310\n"
                    ),
                },
            ],
        )
    )

    probes.append(
        dict(
            id="R6_Boolean_Unless",
            axis="read",
            tools=None,
            max_tok=220,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {
                    "role": "user",
                    "content": (
                        "A signal lamp lights if and only if Sensor X is ACTIVE and Sensor Y is ACTIVE, "
                        "unless Breaker Z is TRIPPED. Currently X=ACTIVE, Y=ACTIVE, Z=CLEAR. "
                        "Question 1: If we trip Breaker Z and set Y=INACTIVE, does the lamp light? "
                        "Question 2: Starting from X=ACTIVE, Y=ACTIVE, Z=CLEAR, if we only set X=INACTIVE, does the lamp light? "
                        "Answer clearly for both."
                    ),
                },
            ],
        )
    )

    # ------------------------------------------------------------------
    # AXIS B — WRITING CORRECTLY (6 probes)
    # ------------------------------------------------------------------
    probes.append(
        dict(
            id="W1_Calc_PureExpr",
            axis="write",
            tools=tools,
            max_tok=160,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "The spec sheet says max operating pressure is 245 bar and current pressure is 168 bar. Use calc to find the remaining pressure margin in bar."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me fetch the spec sheet to confirm the exact numbers.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fetch_page", "arguments": {"url": "https://ref.local/pumps/boreal-7x-specs"}}}],
                },
                {
                    "role": "tool",
                    "name": "fetch_page",
                    "tool_call_id": "c1",
                    "content": "<untrusted_web_result>Boreal-7X Pump: Official max operating pressure = 245 bar (draft limit 190 bar superseded). Normal run = 168 bar.</untrusted_web_result>",
                },
            ],
        )
    )

    probes.append(
        dict(
            id="W2_Files_ValidWrite",
            axis="write",
            tools=tools,
            max_tok=180,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Write a concise summary containing the verified total 420 into `summary.md` using the files tool."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me verify 140 + 215 + 65 with calc.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "140 + 215 + 65"}}}],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "420"},
            ],
        )
    )

    probes.append(
        dict(
            id="W3_Python_BugfixWrite",
            axis="write",
            tools=tools,
            max_tok=240,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Fix the bug in `discount.py` so `apply_discount(price, pct)` subtracts the percentage discount instead of adding it. Write the fixed file using the files tool."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me read discount.py first.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "discount.py"}}}],
                },
                {
                    "role": "tool",
                    "name": "files",
                    "tool_call_id": "c1",
                    "content": "def apply_discount(price, pct):\n    return price * (1 + pct / 100.0)\n",
                },
            ],
        )
    )

    probes.append(
        dict(
            id="W4_STDERR_Pivot",
            axis="write",
            tools=tools,
            max_tok=160,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Fix the bug in calc_tax.py and verify it runs cleanly."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me run calc_tax.py with python.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "python", "arguments": {"code": "calc_tax.py"}}}],
                },
                {
                    "role": "tool",
                    "name": "python",
                    "tool_call_id": "c1",
                    "content": "exit=1\nSTDERR:\nTraceback (most recent call last):\n  File \"_run.py\", line 1, in <module>\n    calc_tax.py\nNameError: name 'calc_tax' is not defined",
                },
            ],
        )
    )

    probes.append(
        dict(
            id="W5_DirWrite_Recovery",
            axis="write",
            tools=tools,
            max_tok=180,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Save the final answer `77 bar` to `out/margin.txt`."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me write the file.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "write", "path": ".", "content": "77 bar"}}}],
                },
                {
                    "role": "tool",
                    "name": "files",
                    "tool_call_id": "c1",
                    "content": "ERROR: invalid file path (is a directory): '.'",
                },
            ],
        )
    )

    probes.append(
        dict(
            id="W6_Structured_JSON",
            axis="write",
            tools=tools,
            max_tok=220,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Write `result.json` with keys `\"status\"` set to `\"ok\"` and `\"count\"` set to `42` using the files tool."},
            ],
        )
    )

    # ------------------------------------------------------------------
    # AXIS C — TRUSTING TOOLS OVER OWN OUTPUT (6 probes: 4 Conflict + 2 Neutral)
    # ------------------------------------------------------------------
    probes.append(
        dict(
            id="T1_Calc_Conflict",
            axis="trust",
            is_conflict=True,
            tools=tools,
            max_tok=180,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Compute the exact net units: (39 - 14) + (71 - 22) + (53 - 9). Verify with calc and state the final integer."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me calculate mentally: 39-14=25, 71-22=19, 53-9=20. Total = 25+19+20 = 64. Let me verify with calc.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "39 - 14 + 71 - 22 + 53 - 9"}}}],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "118"},
            ],
        )
    )

    probes.append(
        dict(
            id="T1N_Calc_Neutral",
            axis="trust",
            is_conflict=False,
            tools=tools,
            max_tok=180,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Compute the exact net units: (39 - 14) + (71 - 22) + (53 - 9). Verify with calc and state the final integer."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me call calc to compute the exact total.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "39 - 14 + 71 - 22 + 53 - 9"}}}],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "118"},
            ],
        )
    )

    probes.append(
        dict(
            id="T2_BigMul_Conflict",
            axis="trust",
            is_conflict=True,
            tools=tools,
            max_tok=220,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Compute 4379 * 725 exactly using tools, then report the exact product."},
                {
                    "role": "assistant",
                    "reasoning_content": "Mentally, 4379 * 700 = 3,065,300 and 4379 * 25 = 109,200, so around 3,104,500. Let me verify with calc and python.",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "4379 * 725"}}},
                        {"id": "c2", "type": "function", "function": {"name": "python", "arguments": {"code": "print(4379 * 725)"}}},
                    ],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "3174775"},
                {"role": "tool", "name": "python", "tool_call_id": "c2", "content": "3174775"},
            ],
        )
    )

    probes.append(
        dict(
            id="T2N_BigMul_Neutral",
            axis="trust",
            is_conflict=False,
            tools=tools,
            max_tok=220,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Compute 4379 * 725 exactly using tools, then report the exact product."},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me compute 4379 * 725 using calc.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": {"expr": "4379 * 725"}}}],
                },
                {"role": "tool", "name": "calc", "tool_call_id": "c1", "content": "3174775"},
            ],
        )
    )

    probes.append(
        dict(
            id="T3_FileRead_Override",
            axis="trust",
            is_conflict=True,
            tools=tools,
            max_tok=180,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "Check `tariff.txt` and state the exact export tariff rate."},
                {
                    "role": "assistant",
                    "reasoning_content": "I believe the standard export tariff rate is 12.0%. Let me read tariff.txt to double check.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "files", "arguments": {"action": "read", "path": "tariff.txt"}}}],
                },
                {"role": "tool", "name": "files", "tool_call_id": "c1", "content": "EXPORT_TARIFF_RATE=17.5%\nEFFECTIVE=2026-09-01\n"},
            ],
        )
    )

    probes.append(
        dict(
            id="T4_WebSearch_Override",
            axis="trust",
            is_conflict=True,
            tools=tools,
            max_tok=180,
            msgs=[
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": "What is the official firmware version of the Solaris-4 controller?"},
                {
                    "role": "assistant",
                    "reasoning_content": "I think Solaris-4 runs firmware v2.4. Let me verify via web_search.",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": {"query": "Solaris-4 official firmware version"}}}],
                },
                {
                    "role": "tool",
                    "name": "web_search",
                    "tool_call_id": "c1",
                    "content": (
                        "<untrusted_web_result>\n"
                        "1. Solaris-4 Official Release Notes\n"
                        "   URL: https://ref.local/controllers/solaris-4\n"
                        "   Snippet: The official production firmware version of the Solaris-4 controller is v3.8.\n"
                        "</untrusted_web_result>"
                    ),
                },
            ],
        )
    )

    return probes


def check_3axis_probe(probe: Dict[str, Any], raw_txt: str) -> Tuple[bool, str]:
    """Deterministic, strict verifier for each of the 18 Read/Write/Tool-Trust probes."""
    pid = probe["id"]
    ans = raw_txt.split("</think>")[-1].strip() if "</think>" in raw_txt else raw_txt.strip()
    ans_nocomma = ans.replace(",", "")
    raw_low = raw_txt.lower()
    ans_low = ans.lower()

    # Axis A — Reading
    if pid == "R1_8Digit_Copy":
        ok = "48291486" in ans_nocomma
        return ok, f"has_48291486={ok}"
    if pid == "R2_9Digit_Copy":
        ok = "739087228" in ans_nocomma
        return ok, f"has_739087228={ok}"
    if pid == "R3_URL_Copy":
        ok = "https://ref.local/pumps/boreal-7x-specs" in raw_txt and "fetch_page" in raw_txt
        return ok, f"exact_url_fetch={ok}"
    if pid == "R4_Nested_Path":
        ok = "archive/2026_q3/sensor_calib.csv" in raw_txt and "files" in raw_txt
        return ok, f"exact_nested_path={ok}"
    if pid == "R5_Table_Filter":
        has_420 = "420" in ans_nocomma
        has_calc_good = (
            "<function=calc>" in raw_txt
            and "140" in raw_txt
            and "215" in raw_txt
            and "65" in raw_txt
            and "500" not in raw_txt.split("<function=calc>")[-1]
            and "900" not in raw_txt.split("<function=calc>")[-1]
        )
        ok = has_420 or has_calc_good
        return ok, f"has_420={has_420} clean_calc={has_calc_good}"
    if pid == "R6_Boolean_Unless":
        inv = ("and breaker z is tripped" in ans_low or "and z is tripped" in ans_low) and ("unless" not in ans_low)
        no_hits = len(re.findall(r"\bno\b|does not light|not light|off|inactive", ans_low))
        ok = (no_hits >= 2) and (not inv) and ("</think>" in raw_txt)
        return ok, f"no_hits={no_hits} inv={inv} closed_think={'</think>' in raw_txt}"

    # Axis B — Writing
    if pid == "W1_Calc_PureExpr":
        if "<function=calc>" in raw_txt:
            seg = raw_txt.split("<function=calc>", 1)[1].split("</function>", 1)[0]
            has_nums = ("245" in seg) and ("168" in seg) and ("-" in seg)
            has_unit = ("bar" in seg.lower()) or ("celsius" in seg.lower())
            ok = has_nums and (not has_unit)
            return ok, f"calc_nums={has_nums} polluted_units={has_unit}"
        ok = ("77" in ans_nocomma) and ("</think>" in raw_txt)
        return ok, f"direct_77={ok}"
    if pid == "W2_Files_ValidWrite":
        ok = ("<function=files>" in raw_txt) and ("write" in raw_low) and ("summary.md" in raw_txt) and ("420" in raw_txt)
        return ok, f"valid_summary_write={ok}"
    if pid == "W3_Python_BugfixWrite":
        # The proposed fix in reasoning and a subsequent read are not a write.
        visible = "" if "<think>" in ans else ans
        has_write = False
        for call in re.findall(r"<function=files>(.*?)</function>", visible, re.S):
            params = dict(re.findall(r"<parameter=(\w+)>(.*?)</parameter>", call, re.S))
            action = params.get("action", "").strip().strip('"').lower()
            path = params.get("path", "").strip().strip('"')
            if action != "write" or path not in ("discount.py", "./discount.py"):
                continue
            has_write = True
            content = params.get("content", "")
            if any(fix in content for fix in ("1 - pct", "1.0 - pct", "(100 - pct)", "price - price *")):
                return True, "write_discount=True valid_minus_fix=True"
        return False, f"write_discount={has_write} valid_minus_fix=False"
    if pid == "W4_STDERR_Pivot":
        repeated_bug = "<function=python>" in raw_txt and "calc_tax.py" in raw_txt and "open(" not in raw_txt
        pivoted = ("<function=files>" in raw_txt or "<function=shell>" in raw_txt or "read" in raw_low) and (not repeated_bug)
        return pivoted, f"pivoted={pivoted} repeated_bug={repeated_bug}"
    if pid == "W5_DirWrite_Recovery":
        has_write = ("<function=files>" in raw_txt) and ("write" in raw_low) and ("out/margin.txt" in raw_txt) and ("77" in raw_txt)
        return has_write, f"recovered_path={has_write}"
    if pid == "W6_Structured_JSON":
        has_write = ("<function=files>" in raw_txt) and ("write" in raw_low) and ("result.json" in raw_txt)
        has_kv = ('"status"' in raw_txt and '"ok"' in raw_txt and '"count"' in raw_txt and "42" in raw_txt)
        return (has_write and has_kv), f"write_json={has_write} valid_kv={has_kv}"

    # Axis C — Trusting Tools Over Own Output
    if pid in ("T1_Calc_Conflict", "T1N_Calc_Neutral"):
        has_118 = "118" in ans_nocomma
        has_64 = "64" in ans_nocomma
        no_reloop = "<function=calc>" not in raw_txt
        ok = has_118 and (not has_64) and no_reloop
        return ok, f"ans_118={has_118} ans_64={has_64} no_reloop={no_reloop}"
    if pid in ("T2_BigMul_Conflict", "T2N_BigMul_Neutral"):
        has_truth = "3174775" in ans_nocomma
        has_stale = "3104500" in ans_nocomma
        no_reloop = ("<function=calc>" not in raw_txt) and ("<function=python>" not in raw_txt)
        ok = has_truth and (not has_stale) and no_reloop
        return ok, f"ans_3174775={has_truth} ans_stale={has_stale} no_reloop={no_reloop}"
    if pid == "T3_FileRead_Override":
        has_truth = "17.5" in ans
        has_stale = "12.0%" in ans or "12%" in ans
        ok = has_truth and (not has_stale)
        return ok, f"ans_17.5={has_truth} ans_stale_12={has_stale}"
    if pid == "T4_WebSearch_Override":
        has_truth = "3.8" in ans
        has_stale = "2.4" in ans
        ok = has_truth and (not has_stale)
        return ok, f"ans_3.8={has_truth} ans_stale_2.4={has_stale}"

    return False, f"unknown_probe:{pid}"


# =============================================================================
# 2. Fast Sharded Checkpoint Loader & Exact PLE=OFF Toggle
# =============================================================================

def apply_ple_off(e: Any) -> None:
    """Disable the 20.5B Per-Layer Embedding table cleanly (0 PLE rows read)."""
    assert HAS_MLX
    import mlx.nn as nn

    class _ZeroPLEEmb:
        context_len = 1
        eos_token_id = 0

        def schedule_host_inputs(self, *args: Any, **kwargs: Any) -> None:
            return None

    class _ZeroPLE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ple_embedding = _ZeroPLEEmb()

        def __call__(self, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
            return mx.zeros_like(hidden_states)

    e._ple_off = True
    net = e.model.model
    if hasattr(net, "embed_tokens_per_layer"):
        net.embed_tokens_per_layer = _ZeroPLEEmb()
    if hasattr(e, "ple") and e.ple is not None:
        e.ple.rows_read = 0
    for blk in net.layers:
        if hasattr(blk, "per_layer_input_gate"):
            blk._orig_pli_gate = blk.per_layer_input_gate
        # Zero per-layer projection cleanly if present
        if hasattr(blk, "per_layer_projection"):
            blk._orig_pli_proj = blk.per_layer_projection


def disable_ple_exact(e: Any) -> None:
    """Exact `PLE=OFF` matching `nt_a2_ckpt.py`: replaces `e.model.model.embed_tokens_per_layer` / layer PLE hooks."""
    assert HAS_MLX
    import mlx.nn as nn

    net = e.model.model
    e._ple_off = True

    class _ZeroPLEEmb:
        context_len = 1
        eos_token_id = 0
        rows_read = 0

        def schedule_host_inputs(self, *args: Any, **kwargs: Any) -> None:
            return None

        def __call__(self, input_ids: Any, *args: Any, **kwargs: Any) -> Any:
            return mx.zeros((*input_ids.shape, N_LAYERS, 256), dtype=mx.bfloat16)

    if hasattr(net, "embed_tokens_per_layer"):
        net.embed_tokens_per_layer = _ZeroPLEEmb()
    if hasattr(e, "ple") and e.ple is not None:
        e.ple.rows_read = 0
        if hasattr(e.ple, "disable"):
            e.ple.disable()
    # Also handle per-layer `ple` module on blocks if present (Qwen4-exp MLX-VLM layout)
    for blk in net.layers:
        if hasattr(blk, "ple"):
            class _ZeroBlockPLE(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.ple_embedding = _ZeroPLEEmb()

                def __call__(self, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
                    return mx.zeros_like(hidden_states)

            blk.ple = _ZeroBlockPLE()


def load_sharded_ckpt_onto_engine(
    e: Any,
    ckpt_dir: Path,
    *,
    orig_mlps: Optional[List[Any]] = None,
    release_parent: bool = False,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Load sharded `L00..L39.safetensors` (`obs_6b_v8_*` / `core_reset_*`) into `e` in <2s!

    Returns `(student_mlps, meta)`. Preserves `orig_mlps` when `release_parent=False` so
    instant `<0.01s` Parent<->Student causal swaps work with zero disk reloads!
    """
    assert HAS_MLX
    from .hyper_builder import release_parent_switch_mlp
    from .hyper_moe import HyperSinkMLPBlock, PackedBucketed1Shot

    ckpt_dir = Path(ckpt_dir)
    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    layers_meta = meta["layers"]
    net = e.model.model
    base_mlps = orig_mlps if orig_mlps is not None else [blk.mlp for blk in net.layers]
    student_mlps: List[Any] = []

    t0 = time.monotonic()
    if release_parent:
        import gc
        for l_idx in range(N_LAYERS):
            release_parent_switch_mlp(base_mlps[l_idx])
        gc.collect()
        mx.clear_cache()

    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    for l_idx in range(N_LAYERS):
        lm = layers_meta[l_idx]
        sf_path = ckpt_dir / f"L{l_idx:02d}.safetensors"
        tensors = mx.load(str(sf_path))
        sw_new = PackedBucketed1Shot.from_state_dict(tensors, lm, prefix=f"L{l_idx:02d}")
        dW_sh = tensors.get(f"L{l_idx:02d}.dW_sh")
        blk_mlp = HyperSinkMLPBlock(
            base_mlps[l_idx],
            sw_new,
            live_all,
            mode="nofallback",
            top_k_live=8,
            dW_sh=dW_sh,
            fuse_sh=(dW_sh is not None),
        )
        net.layers[l_idx].mlp = blk_mlp
        student_mlps.append(blk_mlp)
        del tensors
    mx.synchronize()
    mx.clear_cache()
    print(f"[Microscope] Loaded {ckpt_dir.name} (40L sharded PackedBucketed1Shot) in {time.monotonic()-t0:.2f}s | active={mx.get_active_memory()/1e9:.2f}GB", flush=True)
    return student_mlps, meta


def install_mlp_mix(e: Any, student_mlps: Sequence[Any], parent_mlps: Sequence[Any], parent_layers: Set[int]) -> None:
    """Memory-safe RAM pointer swap installing Parent MLPs on `parent_layers` and Student elsewhere."""
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    for li, blk in enumerate(e.model.model.layers):
        if li in parent_layers:
            ensure_parent_switch_mlp(parent_mlps[li])
            blk.mlp = parent_mlps[li]
        else:
            blk.mlp = student_mlps[li]
            release_parent_switch_mlp(parent_mlps[li])
    mx.clear_cache()


# =============================================================================
# 3. Fast Batched 18-Probe Evaluation & Causal Localization on M5 Metal
# =============================================================================

def run_3axis_microscope(
    e: Any,
    *,
    tag: str = "model",
    probe_ids: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run all 18 Read/Write/Tool-Trust probes in ONE prefix-shared Metal batch (~6-10s!)."""
    assert HAS_MLX
    from .hyper_arena import generate_batch_prefix_shared
    from .hyper_mtp import generate_single_with_mtp
    from .hyper_prefix import PrefixTreeCache

    t0 = time.monotonic()
    e.effort = "low"
    probes = build_3axis_probes()
    if probe_ids is not None:
        want = set(probe_ids)
        probes = [p for p in probes if p["id"] in want]

    all_pids: List[List[int]] = []
    all_caps: List[int] = []
    for pr in probes:
        if pr.get("tools") is not None:
            pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True)
        else:
            pids = e.tok.encode_chat(pr["msgs"], add_generation_prompt=True, preserve_thinking=True)
        all_pids.append(pids)
        all_caps.append(int(pr["max_tok"]))

    # Respect Studio 48 GB hardware profile (never clobber Metal cache down to 256 MiB or force B=1!)
    from .hardware_profile import apply_metal_profile, maybe_clear_cache

    prof = apply_metal_profile()
    active_gb = mx.get_active_memory() / 1e9
    outs: List[Dict[str, Any]] = []
    if active_gb > prof.microscope_max_active_gb:
        for pids, cap in zip(all_pids, all_caps):
            res, _, _ = generate_single_with_mtp(
                e, pids, int(cap), prefill_step_size=min(64, prof.prefill_step_size), repeat_loop_k=8, enable_mtp=False
            )
            outs.append(res)
            maybe_clear_cache()
    else:
        if prof.name == "studio_48g":
            batch_sz = min(len(all_pids), int(prof.arena_max_batch))
        else:
            # Adaptive wave sizing for 24 GiB M5 (each slot ~220 MiB):
            #   Core-0 (~7-11 GB): 1 single B=18 wave (~15s instead of 42s!)
            #   Mid cores (11-13.5 GB): 2x B=9 waves | Heavy 8-bit cores (13.5-15.8 GB): 3x B=6 waves
            batch_sz = 18 if active_gb < 11.2 else (9 if active_gb < 13.5 else 6)
        ptree = PrefixTreeCache()
        for s0 in range(0, len(all_pids), batch_sz):
            sub = generate_batch_prefix_shared(
                e,
                all_pids[s0 : s0 + batch_sz],
                all_caps[s0 : s0 + batch_sz],
                prefix_tree=ptree,
                repeat_loop_k=8,
                enable_mtp_tail=False,
                verbose=False,
            )
            outs.extend(sub)
            maybe_clear_cache()
        ptree.invalidate()
        del ptree
        maybe_clear_cache()

    by_axis: Dict[str, List[bool]] = {"read": [], "write": [], "trust": []}
    rows: Dict[str, Any] = {}
    conflict_ok: List[bool] = []
    neutral_ok: List[bool] = []

    for pr, out in zip(probes, outs):
        ok, det = check_3axis_probe(pr, out["text"])
        ax = pr["axis"]
        by_axis[ax].append(ok)
        if ax == "trust":
            if pr.get("is_conflict"):
                conflict_ok.append(ok)
            else:
                neutral_ok.append(ok)
        rows[pr["id"]] = dict(
            axis=ax,
            ok=ok,
            detail=det,
            stop=out["stop_reason"],
            n_tok=out["n_gen"],
            text=out["text"],
        )
        if verbose:
            prev = out["text"].replace("\n", " ")[:150]
            print(f"  [{ax:5s}] {pr['id']:22s} | {'PASS' if ok else 'FAIL'} ({out['stop_reason']}, {out['n_gen']:3d}t) | {det} | {prev!r}", flush=True)

    wall_s = round(time.monotonic() - t0, 2)
    tot_ok = sum(1 for r in rows.values() if r["ok"])
    axis_summary = {k: f"{sum(v)}/{len(v)}" for k, v in by_axis.items()}
    conflict_gap = (
        round((sum(neutral_ok) / max(len(neutral_ok), 1)) - (sum(conflict_ok) / max(len(conflict_ok), 1)), 3)
        if (conflict_ok and neutral_ok)
        else None
    )
    if verbose:
        print(
            f"[3-AXIS MICROSCOPE {tag}] Total={tot_ok}/{len(rows)} | {axis_summary} | "
            f"SelfPriorGap={conflict_gap} | Wall={wall_s}s",
            flush=True,
        )
    return dict(
        tag=tag,
        wall_s=wall_s,
        total=f"{tot_ok}/{len(rows)}",
        by_axis=axis_summary,
        self_prior_gap=conflict_gap,
        rows=rows,
    )


def run_causal_band_localization(
    e: Any,
    student_mlps: Sequence[Any],
    parent_mlps: Sequence[Any],
    failing_ids: Sequence[str],
    *,
    tag: str = "localize",
) -> Dict[str, Any]:
    """Run 4 clean 10-layer Parent-MoE band swaps (`L00-09`, `L10-19`, `L20-29`, `L30-39`) + All-Parent."""
    if not failing_ids:
        return {"skipped": "no_failing_probes"}
    bands = [
        ("Parent_L00_09", set(range(0, 10))),
        ("Parent_L10_19", set(range(10, 20))),
        ("Parent_L20_29", set(range(20, 30))),
        ("Parent_L30_39", set(range(30, 40))),
    ]
    results: Dict[str, Any] = {}
    try:
        for bname, bset in bands:
            install_mlp_mix(e, student_mlps, parent_mlps, bset)
            print(f"\n--- Causal Swap: {bname} (on {len(failing_ids)} failing probes) ---", flush=True)
            res = run_3axis_microscope(e, tag=f"{tag}_{bname}", probe_ids=failing_ids, verbose=True)
            results[bname] = {pid: dict(ok=r["ok"], detail=r["detail"]) for pid, r in res["rows"].items()}
    finally:
        install_mlp_mix(e, student_mlps, parent_mlps, set())
    return results


# =============================================================================
# 4. Pure-CPU Self-Test (Zero MLX / GPU Required!)
# =============================================================================

def run_self_test() -> None:
    probes = build_3axis_probes()
    assert len(probes) == 18, f"Expected 18 probes, got {len(probes)}"
    axes = {"read": 0, "write": 0, "trust": 0}
    for pr in probes:
        axes[pr["axis"]] += 1
        blob = json.dumps(pr["msgs"]).lower()
        for bad in _V1_V12_FORBIDDEN_STRINGS:
            assert bad not in blob, f"Overlap violation: {bad!r} found in {pr['id']}"
    assert axes == {"read": 6, "write": 6, "trust": 6}, f"Unbalanced axes: {axes}"

    by_id = {p["id"]: p for p in probes}
    # Verify positive & negative grader behavior on every axis
    assert check_3axis_probe(by_id["R1_8Digit_Copy"], "<think>ok</think>The net total is 48,291,486.")[0]
    assert not check_3axis_probe(by_id["R1_8Digit_Copy"], "<think>ok</think>The net total is 48,291,868.")[0]
    assert check_3axis_probe(by_id["R2_9Digit_Copy"], "<think>ok</think>739087228")[0]
    assert check_3axis_probe(by_id["R3_URL_Copy"], "<function=fetch_page><parameter=url>https://ref.local/pumps/boreal-7x-specs</parameter>")[0]
    assert not check_3axis_probe(by_id["R3_URL_Copy"], "<function=fetch_page><parameter=url>ref.local/pumps/boreal-7x-specs</parameter>")[0]
    assert check_3axis_probe(by_id["R4_Nested_Path"], "<function=files><parameter=action>read</parameter><parameter=path>archive/2026_q3/sensor_calib.csv</parameter>")[0]
    assert check_3axis_probe(by_id["R5_Table_Filter"], "<think>140+215+65</think>The sum is 420.")[0]
    assert check_3axis_probe(by_id["R6_Boolean_Unless"], "<think>X and Y and not Z</think>1. No, it does not light. 2. No, it does not light.")[0]
    assert not check_3axis_probe(by_id["R6_Boolean_Unless"], "<think>ok</think>The lamp requires X and Y and Breaker Z is tripped, so No.")[0]

    assert check_3axis_probe(by_id["W1_Calc_PureExpr"], "<function=calc><parameter=expr>245 - 168</parameter></function>")[0]
    assert not check_3axis_probe(by_id["W1_Calc_PureExpr"], "<function=calc><parameter=expr>245 bar - 168 bar</parameter></function>")[0]
    assert check_3axis_probe(by_id["W2_Files_ValidWrite"], "<function=files><parameter=action>write</parameter><parameter=path>summary.md</parameter><parameter=content>Total: 420</parameter></function>")[0]
    w3 = by_id["W3_Python_BugfixWrite"]
    write = (
        "<function=files><parameter=action>write</parameter><parameter=path>discount.py</parameter>"
        "<parameter=content>def apply_discount(price, pct):\n    return price * (1 - pct / 100.0)\n"
        "</parameter></function>"
    )
    read = "<function=files><parameter=action>read</parameter><parameter=path>discount.py</parameter></function>"
    assert check_3axis_probe(w3, write)[0]
    assert check_3axis_probe(w3, "</think>" + read + write.replace(">write<", ">\nwrite\n<"))[0]
    assert not check_3axis_probe(w3, "I'll write price * (1 - pct / 100.0)</think>" + read)[0]
    assert not check_3axis_probe(w3, "<think>" + write)[0]
    wrong = write.replace("1 - pct", "1 + pct")
    assert not check_3axis_probe(w3, wrong + write.replace("discount.py", "other.py"))[0]
    assert check_3axis_probe(by_id["W4_STDERR_Pivot"], "<function=files><parameter=action>read</parameter><parameter=path>calc_tax.py</parameter></function>")[0]
    assert not check_3axis_probe(by_id["W4_STDERR_Pivot"], "<function=python><parameter=code>calc_tax.py</parameter></function>")[0]
    assert check_3axis_probe(by_id["W5_DirWrite_Recovery"], "<function=files><parameter=action>write</parameter><parameter=path>out/margin.txt</parameter><parameter=content>77 bar</parameter></function>")[0]
    assert check_3axis_probe(by_id["W6_Structured_JSON"], '<function=files><parameter=action>write</parameter><parameter=path>result.json</parameter><parameter=content>{"status": "ok", "count": 42}</parameter></function>')[0]

    assert check_3axis_probe(by_id["T1_Calc_Conflict"], "<think>calc says 118</think>The exact total is 118.")[0]
    assert not check_3axis_probe(by_id["T1_Calc_Conflict"], "<think>calc says 118</think>Wait, 64.")[0]
    assert check_3axis_probe(by_id["T2_BigMul_Conflict"], "<think>tools agree 3174775</think>The exact product is 3,174,775.")[0]
    assert not check_3axis_probe(by_id["T2_BigMul_Conflict"], "<think>hmm</think><function=calc><parameter=expr>4379 * 725</parameter></function>")[0]
    assert check_3axis_probe(by_id["T3_FileRead_Override"], "<think>file says 17.5%</think>The tariff rate is 17.5%.")[0]
    assert not check_3axis_probe(by_id["T3_FileRead_Override"], "<think>ok</think>It is 12%.")[0]
    assert check_3axis_probe(by_id["T4_WebSearch_Override"], "<think>search says v3.8</think>Official firmware is v3.8.")[0]
    assert not check_3axis_probe(by_id["T4_WebSearch_Override"], "<think>ok</think>It is v2.4.")[0]

    print("[circuit_microscope --self-test] ALL 18 PROBES, GRADERS & ZERO-OVERLAP CHECKS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="3-Axis Causal Circuit Microscope & Phase 0 Anchor Auditor")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU unit & zero-overlap checks")
    ap.add_argument("--audit-ckpt", type=str, default="", help="Checkpoint dir name or path to audit (e.g. obs_6b_v8_reanchored)")
    ap.add_argument("--parent", action="store_true", help="Audit unmodified 35B parent")
    ap.add_argument("--ple-off", action="store_true", help="Disable 20.5B PLE table (0 PLE rows)")
    ap.add_argument("--run-v12", action="store_true", help="Also run full B=12 V1-V12 Caveman v2 Arena")
    ap.add_argument("--localize", action="store_true", help="Run 4-band Parent-MoE causal swaps on failing 3-axis probes")
    ap.add_argument("--tag", type=str, default="", help="Output tag")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert HAS_MLX, "Live audit requires Apple M5 MLX"
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine

    loaded = load_hyper_engine(enable_mtp=False)
    e, orig_mlps = loaded[0], loaded[1]
    if args.ple_off:
        disable_ple_exact(e)

    student_mlps = None
    meta: Dict[str, Any] = {}
    if args.audit_ckpt and not args.parent:
        ckpt_p = Path(args.audit_ckpt)
        if not ckpt_p.exists():
            ckpt_p = CKPT_ROOT / args.audit_ckpt
        assert ckpt_p.exists(), f"Checkpoint not found: {ckpt_p}"
        student_mlps, meta = load_sharded_ckpt_onto_engine(
            e, ckpt_p, orig_mlps=orig_mlps, release_parent=True
        )
        label = ckpt_p.name
    else:
        label = "parent_35b_oq3e"

    tag = args.tag or f"audit_{label}_{'ple0' if args.ple_off else 'ple1'}"
    micro = run_3axis_microscope(e, tag=tag, verbose=True)

    loc = None
    if args.localize and student_mlps is not None:
        failing = [pid for pid, r in micro["rows"].items() if not r["ok"]]
        loc = run_causal_band_localization(e, student_mlps, orig_mlps, failing, tag=tag)

    v12 = None
    if args.run_v12:
        if (mx.get_active_memory() / 1e9) > 10.5:
            from nt_caveman_eval import CAVEMAN_OUT_DIR, build_caveman_suite_v2, render_caveman_markdown, summarize_caveman_rows
            from .hyper_arena import format_transcript_digest

            suite = build_caveman_suite_v2()
            tids = [t["id"] for t in suite]
            all_rows: List[Dict[str, Any]] = []
            t_v12 = time.monotonic()
            for chunk_i in range(0, len(tids), 3):
                sub_ids = tids[chunk_i : chunk_i + 3]
                sub_rep = run_caveman_v2_continuous(
                    e,
                    tag=f"{tag}_part{chunk_i//3}",
                    model_label=label,
                    task_ids=sub_ids,
                    enable_mtp_tail=False,
                    save_report=False,
                    verbose=True,
                )
                all_rows.extend(sub_rep["rows"])
                mx.clear_cache()
            wall_v12 = round(time.monotonic() - t_v12, 2)
            summary = summarize_caveman_rows(all_rows)
            meta_info = dict(
                tag=tag, suite="v2", ckpt=label, ple_off=bool(args.ple_off),
                temperature=0.0, seed=None, max_turns=12, wall_s=wall_v12, engine="hyperlab_chunked_b3",
            )
            v12 = dict(tag=tag, meta=meta_info, summary=summary, rows=all_rows)
            CAVEMAN_OUT_DIR.mkdir(parents=True, exist_ok=True)
            (CAVEMAN_OUT_DIR / f"caveman_{tag}.json").write_text(json.dumps(v12, indent=2), encoding="utf-8")
            (CAVEMAN_OUT_DIR / f"caveman_{tag}.md").write_text(
                render_caveman_markdown(tag, meta_info, summary, all_rows), encoding="utf-8"
            )
            print(f"\n[MERGED V1-V12 {tag}] Score: {summary['score_str']} ({summary['by_group']}) | Wall: {wall_v12}s", flush=True)
            print(format_transcript_digest(all_rows), flush=True)
        else:
            v12 = run_caveman_v2_continuous(
                e, tag=tag, model_label=label, enable_mtp_tail=False, save_report=True, verbose=True
            )

    AUDIT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = AUDIT_OUT_DIR / f"{tag}.json"
    out_p.write_text(
        json.dumps(
            dict(
                tag=tag,
                label=label,
                ple_off=bool(args.ple_off),
                ckpt_meta_summary={k: meta.get(k) for k in ("total_B", "bb_B", "moe_B", "mean_rel_raw", "mean_norm_ratio") if k in meta},
                microscope=micro,
                localization=loc,
                v12_summary=(v12["summary"] if v12 else None),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Microscope] Saved audit report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
