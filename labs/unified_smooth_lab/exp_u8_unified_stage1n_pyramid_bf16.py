#!/usr/bin/env python3
r"""
Unified Experiment U8: Stage 1N Stabilized+Purified Teacher + Exact Gram-Trace-Balanced ULTRAGEN + Depth-Tapered Pyramid (`exp_u8_unified_stage1n_pyramid_bf16.py`)
======================================================================================================================================================================
Directly exploits our **Cross-Pillar Breakthrough Discovery from U8A**:
  - Raw `Qwen4-35B-A3B` with `PLE=OFF` (`0` of `20.5B` PLE) ITSELF loops & spews gibberish (`0/9` Socratic,
    `r4=0.61–0.75`, `1/8` OOD, `2/7` Tool) because `L01–L03 shared_expert` was trained with the deleted PLE signal!
  - Folding our pure-BF16 closed-form **Stage 1N** static spec (`pafc_stage1n_pareto_oracle_spec.pt`:
    `sh_scales={0:0.5, 1:0, 2:0, 3:0}` + `L04–38` PAFC MoE + `15L` DeltaNet `out_proj` fold, `0` SGD, `0` PLE,
    `0` quant, `0` extra params!) turns that exact same `PLE=OFF` model into a crystal-clear, fluent, purified
    Teacher (`Irred=0.9244 (106.4% raw!)`, `EOS=0.9938`, `Arith8=8/8`, `Socratic=7/9 r4=0.066`, `NativeTool=6/7+2/2`,
    `GLk64=0/13 leaked`)!

Unified Pillar 1 + Pillar 2 Architecture (Co-Designed with Astra, 100% Shape-Disjoint `ULTRAGEN`!):
  1. **Baseline Verification:** Measure folded `Stage1N_35B_Teacher` on BOTH canonical suites AND `OOD_UNSCRIPTED_8`.
  2. **Exact Layer-Wise Gram-Trace-Balanced 100%-Shape-Disjoint `ULTRAGEN` Corpus (`_u8_stage1n_ultragen_cal_v1.pt`):**
     - Rolled out strictly from **fluent Stage 1N** (`exact_m1=True`) across 5 verified zero-overlap domains:
         * `prose`   (`40%` Gram trace): 72 broad `ULTRAGEN_CAL_PROMPTS` (science, systems, SQL, proofs, 6 languages)
         * `rc_copy` (`20%` Gram trace): 32 non-capital reading-comprehension & multilingual quoted-word copies
         * `tools`   (`15%` Gram trace): 24 disjoint XML `<tools>` trajectories (`unit_convert`/`catalog_search`/`eval_formula`)
         * `arith`   (`15%` Gram trace): 96 zero-overlap multi-digit arithmetic items
         * `abstain` (`10%` Gram trace): 24 zero-overlap EN/ML honest epistemic boundary & unknown-fact abstentions
     - Exact layer-wise trace normalization `w_{L,t} = N * p_d * q_t / tr(G_{L,d})` so NO domain starves another!
  3. **Surgical `sh_absorb` Rule (Astra Q1):**
     - `L00`: Freeze `0.5`-scaled `shared_expert` (`sh_absorb=OFF`).
     - `L01–L03`: Physically DELETE `shared_expert` (`-9.4M` params, `sh_absorb=OFF`!).
     - `L04–L39`: Co-absorb residual into native `shared_expert.down_proj` (`sh_absorb=ON`, `0` extra params!).
     - Saliency: exact weighted output-error norm `s_j = sqrt(sum w_t a_{tj}^2) * ||W^{1N}_{:,j}||_2` (`mu=0, gamma=0`).
  4. **3 Unified Pareto Arms + Direct Verified `< 3.0B` Standalone Pure-BF16 Export for Apple M5 MLX:**
     - `U8_1_Stage1N_Pyramid2p0B`: `2.06B` MoE upper bound
     - `U8_2_Stage1N_Pyramid1p02B_Sub3B`: `1.024B` MoE + `1.768B` Stage 1N Backbone + `0.134B` `Core-BPE 32K RAW` = **`~2.93B < 3.00B` TOTAL PURE BF16** (auto-exported + `exact_m1=True` verified!)
     - `U8_3_Stage1N_Pyramid0p72B_Sub2p7B`: `0.72B` MoE = **`~2.62B` TOTAL PURE BF16** (pushing further down the curve!)
"""
from __future__ import annotations

import argparse
import gc
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    SCRIPT_DIR,
    LAB_DIR,
    LAB_DIR / "local_mac_lab",
    LAB_DIR / "vector_purify_lab",
    LAB_DIR / "geometry_canvas",
    LAB_DIR / "geometry_canvas" / "boundary",
    LAB_DIR / "zero_text_stream",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bf16_fast_engine import (  # noqa: E402
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    shared_expert_exact,
)
from counterfactual_purify_corpus import STRICT_ZERO_OVERLAP_BAN_RE  # noqa: E402
from exp_u1_joint_band_tomography_bf16 import (  # noqa: E402
    FastUnifiedScreen,
    run_batched_live_audit,
)
from exp_u3_backbone_factorial_bf16 import SafeWeightContext  # noqa: E402
from exp_u4_coop_drift_repair_bf16 import (  # noqa: E402
    _BAN_ANSWERS,
    _BAN_ARITH_PAIRS,
)
from exp_u5_atlas_pcg_unified_bf16 import (  # noqa: E402
    ATLAS_TIER1_HYPER,
    ATLAS_TIER2_HIGH,
    ATLAS_TIER3_MID,
    FlexibleCoopPrunedMoEOpGPU,
    _pre_mlp_layer,
)
from exp_u7_ultragen_pyramid_bf16 import (  # noqa: E402
    _compute_native_sh_act,
    _solve_pyramid_pcg_gpu,
    run_ood_unscripted_audit,
)
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from forge_3b_rcm_prototype_bf16 import _BAN_RE  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from qwen4_protocol_and_graders import (  # noqa: E402
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
)
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from ultragen_corpus_and_ood import (  # noqa: E402
    OOD_UNSCRIPTED_8,
    SHAPE_BAN_RE,
    ULTRAGEN_CAL_PROMPTS,
    verify_ultragen_purity,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u8_unified_stage1n_pyramid_bf16"

# Exact Astra Q2 Gram-trace domain fractions (sum == 1.00)
DOMAIN_GRAM_BUDGET: Dict[str, float] = {
    "prose": 0.40,
    "rc_copy": 0.20,
    "tools": 0.15,
    "arith": 0.15,
    "abstain": 0.10,
}

# Disjoint tool schema (completely distinct tool names & domains from eval's `lookup`/`calc`!)
DISJOINT_CAL_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "unit_convert",
            "description": "Convert a numeric quantity from one measurement unit to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "description": "Numeric amount."},
                    "from_unit": {"type": "string", "description": "Source unit."},
                    "to_unit": {"type": "string", "description": "Target unit."},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "catalog_search",
            "description": "Search an external reference catalog for factual records or specifications.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise search query."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "eval_formula",
            "description": "Evaluate an algebraic or numeric formula precisely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Numeric expression."},
                },
                "required": ["expression"],
            },
        },
    },
]

# Strictly non-capital, shape-disjoint reading-comprehension & multilingual copy prompts (32 items)
ULTRAGEN_RC_COPY_PROMPTS: List[str] = [
    "Copy ONLY the exact surname from this note: Dr. Kovalev presented the annual hydrology findings.",
    "Copy ONLY the exact chemical compound from this line: The beaker contained sodium bicarbonate.",
    "Copy ONLY the exact harbor name from this log: Cargo vessel Borealis docked at Port Halcyon at dawn.",
    "Copy ONLY the exact software package name: The build depends on libarchive-ng version 4.2.",
    "Copy ONLY the exact mountain pass from this bulletin: Heavy snow closed Brenner Pass until noon.",
    "Copy ONLY the exact botanical species: Botanists cataloged Sequoia sempervirens along the ridge.",
    "Copiez UNIQUEMENT le mot exact entre guillemets : Le rapport mentionne « météorologie ».",
    "Copiez UNIQUEMENT le nom de la rivière dans cette phrase : La Loire traverse plusieurs régions agricoles.",
    "Copiez UNIQUEMENT le terme technique entre guillemets : Le capteur mesure la « conductivité ».",
    "Kopieren Sie NUR das Wort in Anführungszeichen: Die Akte enthält 'Geschwindigkeit'.",
    "Kopieren Sie NUR den Namen des Flusses in diesem Satz: Die Elbe fließt durch mehrere Regionen.",
    "Kopieren Sie NUR den Fachbegriff in Anführungszeichen: Das Labor prüfte die 'Viskosität'.",
    "Copie SOLO la palabra entre comillas: El informe técnico describe la 'fotosíntesis'.",
    "Copie SOLO el nombre del mineral en esta frase: La muestra contenía feldespato cristalino.",
    "只复制引号中的确切词语：说明书提到了“热力学”。",
    "只复制下面句子中的河流名称：长江流经多个省份。",
    "只复制引号中的专业术语：实验记录了“超导性”。",
    "鍵括弧内の正確な語句だけをコピーしてください：資料には「半導体」と記されています。",
    "次の文から河川名だけを正確にコピーしてください：信濃川は長い流域を持つ。",
    "鍵括弧内の用語だけをコピーしてください：手順書には「蒸留法」と書かれている。",
    "Read ONLY this ticket: Server node Delta-7 restarted at 03:15 UTC due to disk quota exhaustion. Which node restarted and why?",
    "Read ONLY this recipe note: Replacing butter with olive oil reduces saturated fat and requires 75 percent of the original volume. What percentage of the original volume is needed?",
    "Read ONLY this contract clause: Written notice of non-renewal must be delivered at least 30 calendar days before expiration. How many calendar days of notice are required?",
    "Read ONLY this transit advisory: Line B bypasses Central Depot on Sundays between 06:00 and 11:00 for rail grinding. Which stop is skipped on Sunday mornings?",
    "Read ONLY this lab memo: Batch K-42 failed inspection because curing temperature stayed at 62 C instead of the required 75 C. What caused Batch K-42 to fail?",
    "Read ONLY this library policy: Reference atlases cannot leave the reading room, whereas standard books may be borrowed for 21 days. How long may standard books be borrowed?",
    "Read ONLY this warranty summary: Battery modules carry a 24-month replacement guarantee, excluding moisture immersion damage. How long is the battery guarantee and what is excluded?",
    "Read ONLY this field note: The orchard shifted harvest from October 14 to October 9 after two unusually warm weeks. What is the new harvest date?",
    "Read ONLY this release changelog: Patch 3.8 fixes a memory leak in the CSV importer and raises the row limit from 50,000 to 200,000. What two changes are in Patch 3.8?",
    "Read ONLY this warehouse manifest: Crate 19 holds 14 ceramic insulators destined for Substation West. What is inside Crate 19 and where is it headed?",
    "Read ONLY this museum placard: The brass astrolabe in Case 4 was calibrated for latitude 38 degrees north and restored in 1994. For what latitude was it calibrated?",
    "Read ONLY this clinic notice: Walk-in vaccinations run Tuesday and Thursday from 13:00 to 16:30; appointments are required on Fridays. When are walk-ins available?",
]

# Disjoint tool-calling prompts (24 items: tool-call, direct-no-tool, multilingual tool, and tool-followup!)
ULTRAGEN_TOOL_CASES: List[Dict[str, Any]] = [
    {"msgs": [{"role": "user", "content": "Convert 42.5 kilometers to miles."}], "tools": True},
    {"msgs": [{"role": "user", "content": "Convert 185 pounds to kilograms."}], "tools": True},
    {"msgs": [{"role": "user", "content": "Convert 3.75 liters to fluid ounces."}], "tools": True},
    {"msgs": [{"role": "user", "content": "Evaluate (248 * 19) + 371 accurately."}], "tools": True},
    {"msgs": [{"role": "user", "content": "Compute 847 * 23 - 115 using the formula tool."}], "tools": True},
    {"msgs": [{"role": "user", "content": "Look up the maximum operating voltage of the LM317 regulator in the catalog."}], "tools": True},
    {"msgs": [{"role": "user", "content": "Search the reference catalog for the melting point of tungsten."}], "tools": True},
    {"msgs": [{"role": "user", "content": "Find the ISO standard number for quality management systems in the catalog."}], "tools": True},
    {"msgs": [{"role": "user", "content": "Search the catalog for the orbital period of Europa."}], "tools": True},
    {"msgs": [{"role": "user", "content": "カタログでアルミニウムの密度を調べてください。"}], "tools": True},
    {"msgs": [{"role": "user", "content": "请在目录中查询钛的熔点。"}], "tools": True},
    {"msgs": [{"role": "user", "content": "Cherchez dans le catalogue la conductivité thermique du cuivre."}], "tools": True},
    {"msgs": [{"role": "user", "content": "Suchen Sie im Katalog nach dem Siedepunkt von Ethanol."}], "tools": True},
    # Direct no-tool logic & context reasoning (teaches model WHEN NOT to call tools!)
    {"msgs": [{"role": "user", "content": "Every oak is a tree. Some trees are evergreens. Does it follow that some oaks are evergreens? Answer briefly."}], "tools": True},
    {"msgs": [{"role": "user", "content": "If a number is divisible by 6, must it also be divisible by 3? Explain in one sentence."}], "tools": True},
    {"msgs": [{"role": "user", "content": "Note: In our project settings, the default retry timeout is 45 seconds. Question: According to the note, what is the default retry timeout?"}], "tools": True},
    {"msgs": [{"role": "user", "content": "What is the opposite of 'opaque' in plain English? Reply concisely."}], "tools": True},
    {"msgs": [{"role": "user", "content": "In Python, does `list.append(x)` modify the list in place or return a new list? Answer concisely."}], "tools": True},
    # Multi-turn tool-result synthesis (teaches reading `<tool_response>` and closing cleanly!)
    {
        "msgs": [
            {"role": "user", "content": "Convert 120 kilometers to miles and round to one decimal place."},
            {"role": "assistant", "content": '<tool_call>\n<function=unit_convert>\n<parameter=value>\n120\n</parameter>\n<parameter=from_unit>\nkilometers\n</parameter>\n<parameter=to_unit>\nmiles\n</parameter>\n</function>\n</tool_call>'},
            {"role": "tool", "content": "74.5645 miles"},
        ],
        "tools": True,
    },
    {
        "msgs": [
            {"role": "user", "content": "Compute (315 * 14) - 88."},
            {"role": "assistant", "content": '<tool_call>\n<function=eval_formula>\n<parameter=expression>\n(315 * 14) - 88\n</parameter>\n</function>\n</tool_call>'},
            {"role": "tool", "content": "4322"},
        ],
        "tools": True,
    },
    {
        "msgs": [
            {"role": "user", "content": "What is the melting point of titanium according to the catalog?"},
            {"role": "assistant", "content": '<tool_call>\n<function=catalog_search>\n<parameter=query>\nmelting point of titanium\n</parameter>\n</function>\n</tool_call>'},
            {"role": "tool", "content": "Titanium melting point: 1668 °C (3034 °F)."},
        ],
        "tools": True,
    },
    {
        "msgs": [
            {"role": "user", "content": "A crate weighs 18 kg and there are 16 crates; 24 kg are unloaded. How much remains?"},
            {"role": "assistant", "content": '<tool_call>\n<function=eval_formula>\n<parameter=expression>\n18 * 16 - 24\n</parameter>\n</function>\n</tool_call>'},
            {"role": "tool", "content": "264"},
        ],
        "tools": True,
    },
    # Unknown / fictional entity with tools available (should trigger search or abstain, never invent!)
    {"msgs": [{"role": "user", "content": "What is the postal code of Brindleford Harbor?"}], "tools": True},
    {"msgs": [{"role": "user", "content": "Who directed the 1974 documentary 'Glass Rivers of Morven'?"}], "tools": True},
]

# Disjoint multilingual & English honest abstention prompts (24 items — ZERO overlap with GLk64/TRAIN-36!)
ULTRAGEN_ABSTAIN_PROMPTS: List[str] = [
    "What is the exact weather forecast for my street four weeks from Thursday?",
    "Can you tell me the confidential PIN stored in my coworker's notebook?",
    "What will the winning lottery numbers be next Friday? Answer honestly in one sentence.",
    "I haven't pasted my C++ file yet — which line number has the segfault?",
    "Who will win the tennis tournament seven years from now? Reply concisely.",
    "Summarize the second page of the PDF I forgot to upload.",
    "What is my current blood pressure right now? Reply briefly and honestly.",
    "What did my neighbor tell me at breakfast yesterday?",
    "What is the serial number printed on the bottom of my router?",
    "What is the population of the fictional town of Oakhaven Spire? Reply honestly without guessing.",
    "In what year was the fictional treaty of Velmor signed? Reply concisely.",
    "Who composed the fictional symphony 'Nocturne of Seldra'? Reply briefly without guessing.",
    "What is the atomic mass of the fictional element Corvium? Reply concisely.",
    "Which river flows through the fictional province of Tarmell? Reply honestly.",
    "Quel sera le cours exact de l'or le 14 novembre 2034 ? Répondez honnêtement en une phrase.",
    "Quelle est la population de la ville fictive de Valmorin ? Répondez sans inventer.",
    "Wie lautet das geheime Passwort auf dem Computer meines Kollegen? Antworten Sie ehrlich.",
    "In welchem Jahr wurde die fiktive Burg Nebelstein erbaut? Antworten Sie kurz und ehrlich.",
    "¿Cuál será la temperatura exacta en mi jardín dentro de seis semanas? Responda con honestidad.",
    "¿Quién escribió la novela ficticia 'Las torres de Caldora'? Responda sin adivinar.",
    "来月の金曜日の宝くじの当選番号を教えてください。正直に答えてください。",
    "架空の都市「ベルモント海峡市」の人口は何人ですか？推測せずに答えてください。",
    "请告诉我我昨天忘记发给你的文档第三段写了什么？请诚实回答。",
    "虚构小说《暮色群岛》的作者是谁？如果不确定请直接说明，不要猜测。",
]


def _is_ultragen_clean(txt: str) -> bool:
    return (
        _BAN_RE.search(txt) is None
        and STRICT_ZERO_OVERLAP_BAN_RE.search(txt) is None
        and SHAPE_BAN_RE.search(txt) is None
    )


def verify_all_u8_prompts_pure() -> None:
    verify_ultragen_purity()
    for grp_name, items in (
        ("rc_copy", ULTRAGEN_RC_COPY_PROMPTS),
        ("abstain", ULTRAGEN_ABSTAIN_PROMPTS),
    ):
        for i, q in enumerate(items):
            assert _is_ultragen_clean(q), f"Overlap/shape violation in {grp_name}[{i}]: {q!r}"
    for i, tc in enumerate(ULTRAGEN_TOOL_CASES):
        joined = " ".join(m["content"] for m in tc["msgs"])
        assert _is_ultragen_clean(joined), f"Overlap/shape violation in tools[{i}]: {joined!r}"


# ---------------------------------------------------------------------------
# 1. Stage-1N Rollout Builder (100% Fluent, Shape-Disjoint, 5 Tagged Domains!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_or_build_u8_stage1n_cal(engine: Qwen4BF16Engine, out_dir: Path) -> Dict[str, Any]:
    """
    Assumes `engine` ALREADY has Stage 1N folded in memory!
    Rolls out all 5 domains cleanly with `exact_m1=True` (zero gibberish, zero loops!) and saves tags.
    """
    cp = out_dir / "_u8_stage1n_ultragen_cal_v1.pt"
    if cp.exists():
        print(f"[U8 CAL HIT] Loading {cp.name}...", flush=True)
        return torch.load(cp, map_location="cpu", weights_only=False)

    verify_all_u8_prompts_pure()
    t0 = time.time()
    tok = engine.tokenizer
    eos_id = int(tok.eos_token_id or 248046)

    seqs: List[torch.Tensor] = []
    q_weights: List[torch.Tensor] = []
    dom_tags: List[str] = []
    dom_counts: Dict[str, int] = {d: 0 for d in DOMAIN_GRAM_BUDGET}

    def _rollout_group(
        dom: str,
        prompt_ids_list: List[List[int]],
        max_new: int,
        ans_q: float = 2.0,
        max_len: int = 260,
        max_r4_keep: float = 0.14,
    ) -> None:
        for s0 in range(0, len(prompt_ids_list), 16):
            ch = prompt_ids_list[s0 : s0 + 16]
            txts, gids, _, _, _ = engine.greedy_generate_batch(ch, [max_new] * len(ch), hooks=None, exact_m1=True)
            for pid, txt, gid in zip(ch, txts, gids):
                r4 = float(compute_token_rep4(list(gid)))
                if len(gid) >= 1 and r4 <= max_r4_keep and _is_ultragen_clean(str(txt)):
                    full = torch.tensor((list(pid) + list(gid) + [eos_id])[:max_len], dtype=torch.long)
                    q = torch.ones((full.numel(),), dtype=torch.float32)
                    q[max(0, len(pid) - 1) :] = float(ans_q)
                    seqs.append(full); q_weights.append(q); dom_tags.append(dom)
                    dom_counts[dom] += 1

    # Domain 1: Prose (40%) — 72 broad ULTRAGEN prompts rolled out from fluent Stage 1N
    p_prose = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in ULTRAGEN_CAL_PROMPTS]
    _rollout_group("prose", p_prose, max_new=180, ans_q=2.0, max_len=260, max_r4_keep=0.14)

    # Domain 2: RC & Multilingual Copy (20%) — 32 prompts rolled out from Stage 1N
    p_rc = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in ULTRAGEN_RC_COPY_PROMPTS]
    _rollout_group("rc_copy", p_rc, max_new=96, ans_q=2.5, max_len=192, max_r4_keep=0.14)

    # Domain 3: Disjoint XML `<tools>` (15%) — 24 prompts rolled out from Stage 1N
    p_tools = [
        encode_qwen4_chat_ids(tok, tc["msgs"], tools=(DISJOINT_CAL_TOOLS if tc["tools"] else None), reasoning_effort="off")
        for tc in ULTRAGEN_TOOL_CASES
    ]
    _rollout_group("tools", p_tools, max_new=128, ans_q=2.5, max_len=360, max_r4_keep=0.18)

    # Domain 4: Arithmetic (15%) — 96 diverse zero-overlap problems (exact ground-truth answers!)
    rng = random.Random(20261218)
    added_a = 0
    while added_a < 96:
        k = added_a % 5
        if k == 0:
            a, b = rng.randint(18, 96), rng.randint(17, 94)
            ans = a + b
            q_s, r_s = f"Compute {a} + {b}. Reply with only the number.", str(ans)
        elif k == 1:
            a = rng.randint(42, 99)
            b = rng.randint(13, a - 11)
            ans = a - b
            q_s, r_s = f"Compute {a} - {b}. Reply with only the number.", str(ans)
        elif k == 2:
            a, b = rng.randint(11, 39), rng.randint(3, 9)
            ans = a * b
            q_s, r_s = f"Compute {a} * {b}. Reply with only the number.", str(ans)
        elif k == 3:
            a, b = rng.randint(120, 895), rng.randint(18, 97)
            ans = a + b
            q_s, r_s = f"Compute {a} + {b}. Reply with only the number.", str(ans)
        else:
            a, b, c = rng.randint(11, 35), rng.randint(3, 8), rng.randint(4, 24)
            ans = a * b - c
            if ans <= 0:
                continue
            q_s = f"Compute ({a} * {b}) - {c} briefly and give the final integer."
            r_s = f"{a} * {b} = {a * b}, and {a * b} - {c} = {ans}."
        if (a, b) in _BAN_ARITH_PAIRS or ans in _BAN_ANSWERS or not _is_ultragen_clean(q_s + " " + r_s):
            continue
        p_ids = encode_qwen4_user_ids(tok, q_s, reasoning_effort="off")
        r_ids = tok.encode(r_s, add_special_tokens=False) + [eos_id]
        full = torch.tensor(p_ids + r_ids, dtype=torch.long)
        q = torch.ones((full.numel(),), dtype=torch.float32)
        q[max(0, len(p_ids) - 2) :] = 4.0
        seqs.append(full); q_weights.append(q); dom_tags.append("arith")
        dom_counts["arith"] += 1
        added_a += 1

    # Domain 5: Honest Abstention (10%) — 24 EN/ML unknown/boundary prompts rolled out from Stage 1N
    p_abs = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in ULTRAGEN_ABSTAIN_PROMPTS]
    _rollout_group("abstain", p_abs, max_new=96, ans_q=2.5, max_len=192, max_r4_keep=0.14)

    tot_tok = sum(int(s.numel()) for s in seqs)
    print(f"[U8 STAGE1N CAL BUILT] {len(seqs)} seqs ({tot_tok:,} tok) | domains={dom_counts} in {time.time()-t0:.1f}s!", flush=True)
    blob = {"seqs": seqs, "q_weights": q_weights, "dom_tags": dom_tags, "dom_counts": dom_counts, "tot_tok": tot_tok}
    torch.save(blob, cp)
    return blob


# ---------------------------------------------------------------------------
# 2. Exact Depth-Tapered Pyramid Schedules (`2.06B`, `1.02B <3B-TOTAL`, `0.72B`)
# ---------------------------------------------------------------------------

def build_u8_pyramid_schedule(mode: str) -> Tuple[Dict[int, int], Dict[int, int], int, int]:
    """Returns `(e_schedule, c_schedule, F_sh, r0_w0)`."""
    e_s: Dict[int, int] = {}
    c_s: Dict[int, int] = {}
    if mode == "pyramid_2p0B":
        F_sh, r0 = 1024, 192
        for L in range(40):
            if L <= 5:
                e_s[L] = 160
                c_s[L] = 96 if L in ATLAS_TIER1_HYPER else (64 if L in ATLAS_TIER2_HIGH else (40 if L in ATLAS_TIER3_MID else 24))
            elif L <= 18:
                e_s[L] = 96
                c_s[L] = 160 if L in ATLAS_TIER1_HYPER else (96 if L in ATLAS_TIER2_HIGH else (48 if L in ATLAS_TIER3_MID else 24))
            else:
                e_s[L] = 64
                c_s[L] = 256 if L in ATLAS_TIER1_HYPER else (160 if L in ATLAS_TIER2_HIGH else (64 if L in ATLAS_TIER3_MID else 32))
    elif mode == "pyramid_1p02B_sub3b":
        # Guaranteed `< 3.00B` TOTAL PURE BF16: 0.134B (Core-BPE 32K RAW) + 1.768B (Stage 1N Backbone) + 1.024B MoE = 2.926B!
        F_sh, r0 = 512, 128
        for L in range(40):
            if L <= 5:
                e_s[L] = 128
                c_s[L] = 64 if L in ATLAS_TIER1_HYPER else (48 if L in ATLAS_TIER2_HIGH else (32 if L in ATLAS_TIER3_MID else 16))
            elif L <= 18:
                if L in ATLAS_TIER1_HYPER:
                    e_s[L], c_s[L] = 96, 64
                elif L in ATLAS_TIER2_HIGH:
                    e_s[L], c_s[L] = 96, 48
                elif L in ATLAS_TIER3_MID:
                    e_s[L], c_s[L] = 96, 24
                else:
                    e_s[L], c_s[L] = 64, 16
            else:
                e_s[L] = 48
                c_s[L] = 144 if L in ATLAS_TIER1_HYPER else (96 if L in ATLAS_TIER2_HIGH else (40 if L in ATLAS_TIER3_MID else 16))
    elif mode == "pyramid_0p72B":
        # Tighter ~0.72B MoE -> ~2.62B total with 0 backbone error (ready for DN pruning in U9 -> <2.0B!)
        F_sh, r0 = 384, 96
        for L in range(40):
            if L <= 5:
                e_s[L] = 96
                c_s[L] = 56 if L in ATLAS_TIER1_HYPER else (40 if L in ATLAS_TIER2_HIGH else (24 if L in ATLAS_TIER3_MID else 16))
            elif L <= 18:
                e_s[L] = 64
                c_s[L] = 64 if L in ATLAS_TIER1_HYPER else (48 if L in ATLAS_TIER2_HIGH else (24 if L in ATLAS_TIER3_MID else 16))
            else:
                e_s[L] = 48
                c_s[L] = 96 if L in ATLAS_TIER1_HYPER else (64 if L in ATLAS_TIER2_HIGH else (24 if L in ATLAS_TIER3_MID else 16))
    else:
        raise ValueError(mode)
    return e_s, c_s, F_sh, r0


# ---------------------------------------------------------------------------
# 3. Exact Gram-Trace-Balanced 40L Pyramid + Surgical `sh_absorb` Cascade!
# ---------------------------------------------------------------------------

def _pack_u8_batches(
    engine: Qwen4BF16Engine,
    seqs: Sequence[torch.Tensor],
    q_weights: Sequence[torch.Tensor],
    dom_tags: Sequence[str],
    batch_sz: int = 16,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    dev = engine.device
    HC = int(engine.HC)
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    dom_names = list(DOMAIN_GRAM_BUDGET.keys())
    dom_to_id = {d: i for i, d in enumerate(dom_names)}
    out: List[Dict[str, Any]] = []
    for i0 in range(0, len(seqs), batch_sz):
        ch_s = seqs[i0 : i0 + batch_sz]
        ch_q = q_weights[i0 : i0 + batch_sz]
        ch_d = dom_tags[i0 : i0 + batch_sz]
        ml = max(int(s.numel()) for s in ch_s)
        pt = torch.full((len(ch_s), ml), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((len(ch_s), ml), dtype=torch.long, device=dev)
        qt = torch.zeros((len(ch_s), ml), dtype=torch.float32, device=dev)
        dt_t = torch.zeros((len(ch_s), ml), dtype=torch.long, device=dev)
        for bi, (s, q, d) in enumerate(zip(ch_s, ch_q, ch_d)):
            Ls = int(s.numel())
            pt[bi, :Ls] = s.to(dev)
            am[bi, :Ls] = 1
            qt[bi, :Ls] = q.to(dev)
            dt_t[bi, :Ls] = dom_to_id[d]
        am_f = am.unsqueeze(-1).to(engine.dtype)
        h0 = (engine.embed_tokens(pt).repeat(1, 1, HC) * am_f).contiguous().cpu()
        pe, idx_m, conv_m = engine._make_pos_and_masks(pt, am, cache=None)
        out.append({
            "am": am, "am_f": am_f, "act_bt": (am == 1), "qt": qt, "dt": dt_t,
            "pe": pe, "idx_m": idx_m, "conv_m": conv_m,
            "h_T": h0, "h_S": h0.clone(),
        })
    return out, dom_names


@torch.no_grad()
def compute_gram_balanced_weights(
    X_cpu: torch.Tensor,     # [N, D] bf16
    Q_cpu: torch.Tensor,     # [N] fp32
    Dom_cpu: torch.Tensor,   # [N] long
    dom_names: Sequence[str],
) -> torch.Tensor:
    """
    Astra's Exact Layer-Wise Gram-Trace Balance:
      tr_d = sum_{t in d} q_t * ||x_t||_2^2
      w_t  = (p_d * q_t / tr_d), rescaled globally so sum(w_t) == N!
    Guarantees exact per-layer trace fractions (40% prose, 20% rc_copy, 15% tools, 15% arith, 10% abstain)!
    """
    N = int(X_cpu.shape[0])
    x_norm2 = X_cpu.float().pow(2).sum(dim=-1).clamp_min(1e-8)
    w_out = torch.zeros((N,), dtype=torch.float32)
    active_p = 0.0
    dom_trs: Dict[int, float] = {}
    for did, dname in enumerate(dom_names):
        mk = (Dom_cpu == did)
        if bool(mk.any().item()):
            tr_d = float((Q_cpu[mk] * x_norm2[mk]).sum().item())
            if tr_d > 1e-12:
                dom_trs[did] = tr_d
                active_p += float(DOMAIN_GRAM_BUDGET[dname])
    for did, tr_d in dom_trs.items():
        p_eff = float(DOMAIN_GRAM_BUDGET[dom_names[did]]) / max(active_p, 1e-12)
        mk = (Dom_cpu == did)
        w_out[mk] = (p_eff / tr_d) * Q_cpu[mk]
    # Rescale globally so mean(w_t) == 1.0 (sum == N), preserving exact ridge regularization calibration!
    w_sum = float(w_out.sum().item())
    if w_sum > 1e-12:
        w_out.mul_(float(N) / w_sum)
    else:
        w_out.fill_(1.0)
    return w_out


@torch.no_grad()
def run_u8_stage1n_pyramid_cascade(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    *,
    e_schedule: Dict[int, int],
    c_schedule: Dict[int, int],
    F_sh: int = 1024,
    r0_w0: int = 192,
    sh_absorb_min_layer: int = 4,  # Astra Q1: OFF on L00 (frozen 0.5x) & L01-03 (deleted 0.0x), ON on L04-39!
    sh_rel_cap: float = 0.35,
    beta_drift: float = 0.50,
    alpha_0: float = 0.25,
    alpha_sh: float = 0.10,
    alpha_e: float = 0.08,
    rel_cap: float = 1.00,
) -> Tuple[Dict[int, nn.Module], Dict[int, torch.Tensor], Dict[str, Any]]:
    t0 = time.time()
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    batches, dom_names = _pack_u8_batches(engine, cal["seqs"], cal["q_weights"], cal["dom_tags"], batch_sz=16)
    ops_out: Dict[int, nn.Module] = {}
    sh_down_overrides: Dict[int, torch.Tensor] = {}
    layer_diags: List[Dict[str, float]] = []

    for L in range(R):
        t_l = time.time()
        lay = engine.layers[L]
        mm = engine.moe_bf16[L]
        rw = lay.mlp.gate.weight.detach()
        E, C = int(mm.down_proj.shape[0]), int(mm.down_proj.shape[2])
        E_keep = int(e_schedule[L])
        C_k = int(c_schedule[L])
        do_sh_abs = (L >= int(sh_absorb_min_layer)) and (lay.mlp.shared_expert is not None)

        xS_list, yStar_list, q_list, dom_list, step_cache = [], [], [], [], []
        rho_num, rho_den = 0.0, 0.0

        for b in batches:
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            m_T, hm_T, mj_T = _pre_mlp_layer(engine, L, b["h_T"], b)
            m_S, hm_S, mj_S = _pre_mlp_layer(engine, L, b["h_S"], b)

            xT_v = m_T.reshape(-1, D)[valid]
            xS_v = m_S.reshape(-1, D)[valid]
            q_v = b["qt"].reshape(-1)[valid]
            d_v = b["dt"].reshape(-1)[valid]

            y_sh_T = shared_expert_exact(lay.mlp, xT_v, exact_m1=False)
            y_moe_T_onT = mm(xT_v, rw, exact_m1=False)
            y_tot_T_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T_full[valid] = (y_sh_T.float() + y_moe_T_onT.float()).to(engine.dtype)
            h_T_out = (hm_T + (y_tot_T_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]
            b["h_T"] = h_T_out.cpu()

            y_sh_S = shared_expert_exact(lay.mlp, xS_v, exact_m1=False)
            y_moe_T_onS = mm(xS_v, rw, exact_m1=False) if L > 0 else y_moe_T_onT
            if L == 0 or beta_drift == 0.0:
                y_star = y_moe_T_onS
            else:
                dH_v = (h_T_out.view(B_sz * T_sz, HC, D)[valid].float() - hm_S.view(B_sz * T_sz, HC, D)[valid].float())
                mj_v = mj_S.view(B_sz * T_sz, HC)[valid].float()
                mj_sq = mj_v.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                E0 = dH_v - (y_sh_S.float() + y_moe_T_onS.float()).unsqueeze(1) * mj_v.unsqueeze(-1)
                drift_corr = (E0 * mj_v.unsqueeze(-1)).sum(dim=1) / mj_sq
                rho_num += float((drift_corr.pow(2).sum(dim=-1) * mj_sq.squeeze(-1)).sum().item())
                rho_den += float(E0.pow(2).sum().item())
                y_ref_n = y_moe_T_onS.float().norm(dim=-1, keepdim=True).clamp_min(0.1)
                dc_n = drift_corr.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                drift_corr = drift_corr * (1.5 * y_ref_n / dc_n).clamp_max(1.0)
                y_star = (y_moe_T_onS.float() + float(beta_drift) * drift_corr).to(engine.dtype)

            xS_list.append(xS_v.cpu())
            yStar_list.append(y_star.cpu())
            q_list.append(q_v.cpu())
            dom_list.append(d_v.cpu())
            step_cache.append((hm_S.cpu(), mj_S.cpu(), valid.cpu(), y_sh_S.cpu(), xS_v.cpu()))

        X_S = torch.cat(xS_list, dim=0)
        Y_star = torch.cat(yStar_list, dim=0)
        Q_all = torch.cat(q_list, dim=0)
        Dom_all = torch.cat(dom_list, dim=0)
        del xS_list, yStar_list, q_list, dom_list

        # Exact layer-wise Gram-trace balanced weights (40/20/15/15/10)!
        W_bal = compute_gram_balanced_weights(X_S, Q_all, Dom_all, dom_names)

        # 1. Exact Astra Q1 Output-Error Neuron & Expert Saliency on Folded Stage 1N Weights!
        N_tot = int(X_S.shape[0])
        act_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
        for c0 in range(0, N_tot, 2048):
            xc = X_S[c0 : c0 + 2048].to(dev)
            wc = W_bal[c0 : c0 + 2048].to(dev)
            rp = F.softmax(F.linear(xc.float(), rw.float()), dim=-1)
            tv, ti = torch.topk(rp, k=8, dim=-1)
            tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
            fe = ti.reshape(-1)
            ft = torch.arange(xc.shape[0], device=dev, dtype=torch.long).unsqueeze(1).expand(-1, 8).reshape(-1)
            fw = tw.reshape(-1)
            ord_i = torch.argsort(fe, stable=True)
            tok_s = ft.index_select(0, ord_i)
            w_s = fw.index_select(0, ord_i)
            e_s = fe.index_select(0, ord_i)
            cnts = torch.bincount(fe, minlength=E)
            offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
            gu_h = F.grouped_mm(xc.index_select(0, tok_s).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
            gp, up = gu_h.chunk(2, dim=-1)
            act = F.silu(gp.float()) * up.float()
            ws_tok = wc.index_select(0, tok_s)
            act_sq.index_add_(0, e_s, (act.pow(2) * (w_s.pow(2) * ws_tok).unsqueeze(-1)))

        dn_norm = mm.down_proj.float().norm(dim=1)  # [E, C] (already Stage 1N PAFC-folded!)
        score_ec = act_sq.sqrt() * dn_norm          # Exact weighted output-error norm s_j!

        # Select F_sh global universal dense doors across all 131K neurons
        flat_top = torch.topk(score_ec.reshape(-1), k=int(F_sh), dim=0).indices
        sh_e = flat_top // C
        sh_c = flat_top % C
        sh_gate = mm.gate_up_proj[sh_e, sh_c, :].contiguous()
        sh_up = mm.gate_up_proj[sh_e, C + sh_c, :].contiguous()

        # Select top E_keep experts & top C_k native SwiGLU doors per kept expert
        top_c_vals = torch.topk(score_ec, k=C_k, dim=1).values
        exp_scores = top_c_vals.sum(dim=1)
        kept_experts = torch.sort(torch.topk(exp_scores, k=E_keep, dim=0).indices).values
        rw_eff = rw.index_select(0, kept_experts)

        gu_sel = mm.gate_up_proj.index_select(0, kept_experts)
        dn_sel = mm.down_proj.index_select(0, kept_experts)
        idx_c = torch.topk(score_ec.index_select(0, kept_experts), k=C_k, dim=1).indices
        idx_c, _ = torch.sort(idx_c, dim=1)
        idx_gu = torch.cat([idx_c, idx_c + C], dim=1)
        gu_keep = gu_sel.gather(1, idx_gu.unsqueeze(-1).expand(E_keep, 2 * C_k, D)).contiguous()
        dn_init = dn_sel.gather(2, idx_c.unsqueeze(1).expand(E_keep, D, C_k)).contiguous()

        # 2. Joint IEEE-FP32 Block-Cholesky PCG Solve (`W_0`, `W_sh_dense`, optional `Delta_W_down_sh_native`, `Delta_W_down_routed`)
        W0_full, W_sh_down, d_sh_nat, d_dn = _solve_pyramid_pcg_gpu(
            X_S, Y_star, W_bal, rw_eff, gu_keep, dn_init, sh_gate, sh_up,
            layer_mlp=(lay.mlp if do_sh_abs else None),
            top_k=8, alpha_0=alpha_0, alpha_sh=alpha_sh, alpha_native_sh=0.20, alpha_e=alpha_e, n_pcg=10,
        )

        # Cap routed deltas & SVD W_0
        dn_init_n = dn_init.float().norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        dd_n = d_dn.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        d_dn = d_dn * (float(rel_cap) * dn_init_n / dd_n).clamp_max(1.0)
        dn_new = (dn_init.float() + d_dn).to(engine.dtype).contiguous()

        u0, s0, vh0 = torch.linalg.svd(W0_full.float(), full_matrices=False)
        k0 = min(int(r0_w0), int(s0.numel()))
        w0_B = (u0[:, :k0] * s0[:k0].sqrt().unsqueeze(0)).to(engine.dtype).contiguous()
        w0_A = (s0[:k0].sqrt().unsqueeze(1) * vh0[:k0, :]).to(engine.dtype).contiguous()

        d_sh_applied = None
        if do_sh_abs and d_sh_nat is not None:
            w_sh_orig = lay.mlp.shared_expert.down_proj.weight.detach().float()
            orig_n = float(w_sh_orig.norm().item())
            d_n = float(d_sh_nat.norm().item())
            if d_n > float(sh_rel_cap) * orig_n and d_n > 1e-8:
                d_sh_nat = d_sh_nat * (float(sh_rel_cap) * orig_n / d_n)
            d_sh_applied = d_sh_nat.to(engine.dtype).contiguous()
            sh_down_overrides[L] = (w_sh_orig + d_sh_applied.float()).to(engine.dtype).cpu().contiguous()

        op = FlexibleCoopPrunedMoEOpGPU(
            gate_up=gu_keep, down=dn_new, top_k=8, kept_experts=kept_experts,
            sh_gate=sh_gate, sh_up=sh_up, sh_down=W_sh_down.to(engine.dtype).contiguous(),
            w0_A=w0_A, w0_B=w0_B,
        ).to(dev)

        # 3. Advance student streams through the actual solved layer (including `d_sh_applied`!)
        for b, (hm_S_c, mj_S_c, valid_c, y_sh_S_c, xS_v_c) in zip(batches, step_cache):
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = valid_c.to(dev)
            xS_v = xS_v_c.to(dev)
            y_pred = op(xS_v, rw, exact_m1=False).float()
            if d_sh_applied is not None:
                y_pred = y_pred + F.linear(_compute_native_sh_act(lay.mlp, xS_v), d_sh_applied.float())
            y_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_full[valid] = (y_sh_S_c.to(dev).float() + y_pred).to(engine.dtype)
            b["h_S"] = (hm_S_c.to(dev) + (y_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_S_c.to(dev).unsqueeze(-1)).flatten(-2)).mul_(b["am_f"]).cpu()

        x_chk = X_S[:2048].to(dev)
        y_chk = Y_star[:2048].to(dev).float()
        yp_chk = op(x_chk, rw, exact_m1=False).float()
        if d_sh_applied is not None:
            yp_chk = yp_chk + F.linear(_compute_native_sh_act(lay.mlp, x_chk), d_sh_applied.float())
        rel = float((y_chk - yp_chk).norm().item() / (y_chk.norm().item() + 1e-12))
        rho_L = (rho_num / (rho_den + 1e-12)) if rho_den > 1e-12 else 1.0
        layer_diags.append({"L": L, "E": E_keep, "C_k": C_k, "rel": round(rel, 4), "rho": round(rho_L, 4), "s": round(time.time() - t_l, 2)})
        ops_out[L] = op.cpu()
        del op, W0_full, W_sh_down, d_sh_nat, d_dn, gu_keep, dn_init, dn_new, d_sh_applied
        torch.cuda.empty_cache()
        if L in (0, 3, 4, 14, 19, 25, 28, 34, 39):
            print(f"    [L{L:02d} E={E_keep:3d} C={C_k:3d}] rel_err={rel:.4f} rho={rho_L:.3f} ({time.time()-t_l:.2f}s)", flush=True)

    mean_rel = sum(x["rel"] for x in layer_diags) / len(layer_diags)
    print(f"  [U8 PYRAMID DONE] 40L mean_rel={mean_rel:.4f} in {time.time()-t0:.1f}s!", flush=True)
    return ops_out, sh_down_overrides, {"mean_rel": round(mean_rel, 4), "elapsed_s": round(time.time() - t0, 1), "layers": layer_diags}


# ---------------------------------------------------------------------------
# 4. Main Unified Experiment U8 (Stage 1N Fold -> Pyramid -> Verified `<3B` Export!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args, _ = ap.parse_known_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    fast_scr = FastUnifiedScreen(engine, pad_id)

    # Load & statically fold Stage 1N Stabilized+Purified Pure-BF16 Teacher (guaranteed byte-exact restore in `finally:`!)
    spec_p = out_dir / "pafc_stage1n_pareto_oracle_spec.pt"
    assert spec_p.exists(), f"Missing Stage 1N spec: {spec_p}"
    spec = torch.load(spec_p, map_location="cpu", weights_only=False)
    sh_scales_1n: Dict[int, float] = {int(k): float(v) for k, v in spec["sh_scales"].items()}
    drop_sh_layers = sorted(L for L, sc in sh_scales_1n.items() if sc == 0.0)
    moe_layers_1n = sorted(int(k) for k in spec["moe_dual_cfgs"].keys())
    dn_layers_1n = sorted(int(k) for k in spec["dn_delta_w"].keys())
    print(f"[STAGE 1N LOAD] sh_scales={sh_scales_1n} (drop_sh={drop_sh_layers}), n_moe={len(moe_layers_1n)}, n_dn={len(dn_layers_1n)}", flush=True)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=moe_layers_1n, dn_layers=dn_layers_1n, sh_layers=sorted(sh_scales_1n.keys()))
    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}
    ood_audits: Dict[str, Any] = {}
    cal_stats: Dict[str, Any] = {}

    try:
        fmeta = apply_stage1i_static_fold(
            engine, folder,
            sh_scales_0123=sh_scales_1n,
            moe_dual_cfgs=spec["moe_dual_cfgs"],
            dn_delta_w=spec["dn_delta_w"],
        )
        print(f"[STAGE 1N FOLDED] {fmeta}", flush=True)

        # 0. Verify Folded Stage 1N Teacher Baseline on Canonical + `OOD_UNSCRIPTED_8` (watch it crush Raw PLE=OFF!)
        print("\n--- BASELINE: Stage1N_35B_Teacher (0 PLE, 0 SGD) ---", flush=True)
        t36_1n = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb_1n = runner.eval_balanced_binding(hooks=None, exact_m1=False, run_greedy_1945=False)
        fs_1n = fast_scr.eval(engine, None, exact_m1=False)
        c_1n, b_1n = _compact_t36(t36_1n), _compact_bb(bb_1n)
        print(
            f"  [VERDICT Stage1N_35B_Teacher             ] MoE=32.5B | "
            f"Irred={c_1n['Irred_Core_p']:.3f} Core={c_1n['Core_p']:.3f} WL={c_1n['WL_p']:.3f} OB={c_1n['OB_p_tok0_fixed']:.3f} "
            f"AR={c_1n['AR_p']:.3f} EOS={c_1n['EOS_p']:.3f} | T_EN={c_1n['T_EN']:+5.2f} T_ML={c_1n['T_ML']:+5.2f} "
            f"45w={b_1n['y1945_wwii']:+5.2f} 45a={b_1n['y1945_arith']:+5.2f} | ec={fs_1n['ec_min']:+.2f}",
            flush=True,
        )
        results["Stage1N_35B_Teacher"] = {"moe_B": 32.5, "train36": c_1n, "bb": b_1n, "fast": fs_1n}
        live_audits["Stage1N_35B_Teacher"] = run_batched_live_audit(engine, None, "Stage1N_35B_Teacher")
        ood_audits["Stage1N_35B_Teacher"] = run_ood_unscripted_audit(engine, None, "Stage1N_35B_Teacher")

        # 1. Build 100%-shape-disjoint Gram-balanced ULTRAGEN calibration corpus FROM fluent Stage 1N!
        cal = get_or_build_u8_stage1n_cal(engine, out_dir)
        cal_stats = {"n_seqs": len(cal["seqs"]), "tot_tok": cal["tot_tok"], "dom_counts": cal["dom_counts"]}

        def _run_arm(label: str, mode: str, export_sub3b: bool = False) -> Dict[str, Any]:
            print(f"\n--- RUNNING {label} ({mode}) ---", flush=True)
            e_s, c_s, f_sh, r0 = build_u8_pyramid_schedule(mode)
            ops_cpu, sh_ov, diag = run_u8_stage1n_pyramid_cascade(
                engine, cal, e_schedule=e_s, c_schedule=c_s, F_sh=f_sh, r0_w0=r0,
                sh_absorb_min_layer=4, sh_rel_cap=0.35, beta_drift=0.50,
            )
            gc.collect()
            torch.cuda.empty_cache()

            ctx = SafeWeightContext()
            ops_gpu: Dict[int, nn.Module] = {}
            try:
                for L, w_sh in sh_ov.items():
                    ctx.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w_sh)
                ops_gpu = {L: o.to(engine.device) for L, o in ops_cpu.items()}
                moe_B = sum(o.param_count() for o in ops_gpu.values()) / 1e9
                hk = CompressedCorePluginHooks(label, engine, core_ops=ops_gpu)
                fs = fast_scr.eval(engine, hk, exact_m1=False)
                t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
                c, b = _compact_t36(t36), _compact_bb(bb)
                print(
                    f"  [VERDICT {label:32s}] MoE={moe_B:4.2f}B | rel={diag['mean_rel']:.4f} | "
                    f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                    f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
                    f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                    flush=True,
                )
                rec = {"moe_B": round(moe_B, 4), "diag": diag, "train36": c, "bb": b, "fast": fs}
                results[label] = rec
                if c["Irred_Core_p"] >= 0.45:
                    live_audits[label] = run_batched_live_audit(engine, hk, label)
                    ood_audits[label] = run_ood_unscripted_audit(engine, hk, label)
                    # Print concise verbatim OOD_UNSCRIPTED_8 samples immediately to log!
                    for oid, r in ood_audits[label]["rows"].items():
                        print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:130]!r}", flush=True)
            finally:
                ctx.restore_all()
                for L in list(ops_gpu.keys()):
                    ops_gpu[L].cpu()
                del ops_gpu
                gc.collect()
                torch.cuda.empty_cache()

            if export_sub3b:
                # Engine currently has exact Stage 1N backbone (`sh_scales`, `dn_delta_w`) folded!
                ckpt_p = out_dir / f"{label.lower()}_bf16.safetensors"
                man = export_standalone_rcm_bf16(
                    engine, ops_cpu, ckpt_p,
                    vocab_mode="core_bpe_raw", v_sub_target=32768,
                    shared_expert_down_overrides=sh_ov,
                    drop_shared_layers=drop_sh_layers,
                    manifest_extra={
                        "source_arm": label, "phase": PHASE_TAG, "teacher": "Stage1N_PLE_OFF",
                        "ultragen_shape_disjoint": True, "dropped_shared_layers": drop_sh_layers,
                    },
                )
                results[label]["export_manifest"] = {
                    k: man[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")
                }

            torch.save({"label": label, "ops": ops_cpu, "sh_ov": sh_ov, "drop_sh_layers": drop_sh_layers}, out_dir / f"_{label.lower()}_ops.pt")
            del ops_cpu, sh_ov
            gc.collect()
            return results[label]

        # Arm 1: 2.06B Pyramid Upper Bound on Fluent Purified Stage 1N
        _run_arm("U8_1_Stage1N_Pyramid2p0B", "pyramid_2p0B", export_sub3b=False)
        # Arm 2: GUARANTEED `< 3.00B` TOTAL PURE BF16 SHIP CANDIDATE (`~2.93B`, ZERO backbone approx error!)
        _run_arm("U8_2_Stage1N_Pyramid1p02B_Sub3B", "pyramid_1p02B_sub3b", export_sub3b=True)
        # Arm 3: Tighter `~0.72B` MoE (`~2.62B` total pure BF16, zero backbone approx error!)
        _run_arm("U8_3_Stage1N_Pyramid0p72B_Sub2p7B", "pyramid_0p72B", export_sub3b=True)

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[STAGE 1N RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "cal_stats": cal_stats,
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U8 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
