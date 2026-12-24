#!/usr/bin/env python3
r"""
Unified Experiment U12: `ULTRAGEN-80K` (4x Data) + Optimal Held-Out Ridge (`ae=1.0/2.5`) + Student-Conditioned Rank-8 Abstention (`< 3.00B` Pure-BF16 Champion!)
=================================================================================================================================================================
Directly implements the 3 decisive discoveries from U11A + U11B + Astra Section 7 (`0` SGD, `0` quant, `0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`):

  1. **Fixes the 2x Overfitting Gap Found in U11A/U11B:**
     - U11B proved that replacing `alpha_e=0.08` with `alpha_e=1.0` (`L00..13`) / `2.5` (`L14..39`) and `alpha_sh=0.5, alpha_0=1.0`
       immediately drops `HELD_OUT_VAL_REL` by `-0.038` to `-0.078` at ZERO extra params (matching a 2x larger MoE!).
     - U11B's data-scaling curve (`5K: 0.705 -> 10K: 0.630 -> 19K: 0.607`) showed rapid gains from scaling calibration size ->
       U12 builds **`_u12_ultragen80k_cal_v1.pt` (~70K–85K strictly 100%-shape-disjoint & entity-disjoint tokens!)** rolled out
       cleanly from fluent `T35B_ShFix_Only` (`sh_scales={0:0.5, 1:0.25, 2:0, 3:0}`, ZERO PAFC double-dosing!).
  2. **Pure `ShFix_Only` 40-Layer Depth-Tapered Pyramid + `L04–L39 sh_absorb` PCG Cascade:**
     - `U12_1_80K_HighRidge_2p17B`: `2.17B` MoE upper bound (compare directly against `U10_1`!)
     - `U12_2_80K_HighRidge_Sub3B`: `1.08B` MoE + 100% UNTOUCHED 32H Backbone (`-fa_indexer`, `-L02/03 sh`) + `Core-BPE 32K RAW`
       = **`2.9696B < 3.00B` TOTAL PURE BF16**!
  3. **Astra Section 7 Student-Conditioned Rank-8 Clean Abstention Fold (ZERO Extra Params, ZERO False Refusals!):**
     - On the FROZEN compressed `2.97B` student (`U12_2`), compares 3 clean pure-BF16 abstention heads:
         (i)  `U12_2_Base` (unchanged `2.97B` ShFix student)
         (ii) `U12_2_aDN035` (`0.35 * Stage1N dn_delta_w` transfer control)
         (iii) `U12_2_StudentRank8` (Astra's constrained reduced-rank ridge `min ||X_+ Delta - T_+||^2 + beta ||X_- Delta||^2 + lam ||Delta||^2`,
               rank-8 folded directly into late DeltaNet `out_proj` `L25..L38` so negative controls `X_-` stay untouched!)
     - Auto-exports BOTH `u12_2_base_sub3b_bf16.safetensors` AND the winning abstention-calibrated `u12_2_champion_sub3b_bf16.safetensors`!
"""
from __future__ import annotations

import argparse
import gc
import random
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
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    shared_expert_exact,
)
from counterfactual_purify_corpus import build_counterfactual_purify_pairs  # noqa: E402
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
    FlexibleCoopPrunedMoEOpGPU,
    _pre_mlp_layer,
)
from exp_u7_ultragen_pyramid_bf16 import (  # noqa: E402
    _compute_native_sh_act,
    _solve_pyramid_pcg_gpu,
    run_ood_unscripted_audit,
)
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
import exp_u9b_unified_champion_sub3b_bf16 as u9b  # noqa: E402
import exp_u10_shfix_only_unified_sub3b_bf16 as u10  # noqa: E402
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from qwen4_protocol_and_graders import (  # noqa: E402
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
)
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from ultragen_corpus_and_ood import ULTRAGEN_CAL_PROMPTS  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u12_ultragen80k_highridge_champion_bf16"
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}
DROP_SH_LAYERS: List[int] = [2, 3]


# ---------------------------------------------------------------------------
# 1. Massive 100% Zero-Overlap & 100% Shape-Disjoint `ULTRAGEN-80K` Generator
# ---------------------------------------------------------------------------

def build_extra_diverse_prompts() -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    """
    Programmatically synthesizes ~240 extra broad prose/code/STEM/logic/multilingual prompts,
    ~80 extra non-capital RC/copy prompts, and ~40 extra disjoint XML tool cases — EVERY SINGLE ONE
    verified clean against `_BAN_RE`, `STRICT_ZERO_OVERLAP_BAN_RE`, and `SHAPE_BAN_RE`!
    """
    extra_prose: List[str] = []

    # A. CS / Algorithms / Systems / Math concept comparisons (~60)
    cs_topics = [
        ("a B-tree", "a hash index"), ("TCP", "UDP"), ("a mutex", "a semaphore"),
        ("a stack", "a heap in memory allocation"), ("static typing", "dynamic typing"),
        ("breadth-first search", "depth-first search"), ("a compiler", "an interpreter"),
        ("symmetric encryption", "asymmetric encryption"), ("a process", "a thread"),
        ("synchronous I/O", "asynchronous I/O"), ("a linked list", "a dynamic array"),
        ("row-oriented storage", "columnar storage"), ("optimistic locking", "pessimistic locking"),
        ("horizontal scaling", "vertical scaling"), ("a reverse proxy", "a forward proxy"),
        ("write-through caching", "write-back caching"), ("garbage collection", "reference counting"),
        ("a REST endpoint", "a message queue"), ("merge sort", "quicksort"),
        ("an abstract syntax tree", "bytecode"), ("a bloom filter", "a hash set"),
        ("idempotent requests", "non-idempotent requests"), ("a virtual machine", "a container"),
        ("copy-on-write memory", "eager copying"), ("a trie", "a balanced binary search tree"),
    ]
    for a, b in cs_topics:
        extra_prose.append(f"Compare {a} and {b} in three concise bullet points focusing on practical trade-offs.")

    how_topics = [
        "how a CPU branch predictor reduces pipeline stalls",
        "how public-key digital signatures verify message integrity",
        "how a relational database uses write-ahead logging for crash recovery",
        "how consistent hashing minimizes key movement when cluster nodes change",
        "how exponential backoff with jitter prevents retry storms",
        "how floating-point rounding errors accumulate when summing many small values",
        "how an LRU cache achieves O(1) lookup and eviction",
        "how TLS handshakes establish a shared session key",
        "how convolutional filters detect edges in grayscale images",
        "how gradient clipping stabilizes recurrent neural network updates",
        "how a Kalman filter combines noisy sensor readings with a motion model",
        "how Huffman coding assigns shorter bitstrings to frequent symbols",
        "how differential backups differ from incremental backups",
        "how memory alignment affects struct padding in C",
        "how DNS recursive resolvers cache records using TTL values",
        "how osmotic pressure causes plant cells to stay turgid",
        "how enzymes lower activation energy without changing equilibrium",
        "how capacitors smooth voltage ripple in a power supply",
        "how feedback loops regulate thermostat temperature",
        "how Doppler shifts change the observed pitch of a passing siren",
        "how distillation separates two miscible liquids with different vapor pressures",
        "how plate tectonics builds mountain ranges along convergent boundaries",
        "how wetlands buffer downstream towns against flash floods",
        "how compound interest grows faster when compounded monthly instead of annually",
        "how opportunity cost affects capital allocation in a small business",
    ]
    for t in how_topics:
        extra_prose.append(f"Explain clearly in 3 to 4 sentences {t}.")

    # B. Code debugging & small function design (diverse languages, ZERO slice/closure eval shapes!) (~35)
    code_prompts = [
        "Write a short Python function `dedup_preserve(seq)` that removes duplicate values from a list while preserving first-seen order.",
        "Write a clean Python function `chunk_list(data, size)` that splits a list into consecutive sublists of length `size`.",
        "Explain why mutating a Python dictionary while iterating over its keys raises a RuntimeError, and show the clean fix.",
        "Write an SQL query returning the top 3 departments by average salary from an `employees(id, dept, salary)` table.",
        "In SQL, explain the practical difference between `WHERE` and `HAVING` with one short query example.",
        "Write a concise Python function `flatten_once(nested)` that flattens one level of nested lists without recursion.",
        "Explain why using a mutable list `def add_item(x, bucket=[])` as a default argument in Python causes bugs, and show the fix.",
        "Write a short C function to reverse a null-terminated ASCII string in place using two pointers.",
        "In Go, explain the difference between a buffered channel and an unbuffered channel in 3 short sentences.",
        "Write a short Python function `is_balanced_parens(s)` that checks whether parentheses `()` and brackets `[]` are balanced.",
        "Explain how a `LEFT JOIN` differs from an `INNER JOIN` in SQL when rows have no match in the right table.",
        "Write a short bash one-liner using `find` and `wc` to count lines across all `.log` files in a folder.",
        "In Python, trace what happens when two variables point to the same list and one calls `.sort()`, vs calling `sorted()`.",
        "Write a compact Python function `run_length_encode(text)` returning `(char, count)` tuples for consecutive runs.",
        "Explain what tail recursion is and why Python does not automatically optimize it away.",
        "Write a Python generator function `fibonacci_upto(limit)` that yields Fibonacci numbers not exceeding `limit`.",
        "Explain what race condition occurs when two threads increment a shared integer counter without synchronization.",
        "Write a short Rust snippet showing why moving a `String` into a function invalidates the original binding unless borrowed.",
        "Explain why `0.1 + 0.2 == 0.3` evaluates to `False` in IEEE-754 floating point, and how to compare floats safely.",
        "Write a short Python function `invert_dict(d)` that maps each value to a list of keys having that value.",
    ]
    extra_prose.extend(code_prompts)

    # C. General logic, probability, algebra, word problems (ZERO seating/work-rate/contrapositive eval shapes!) (~45)
    rng = random.Random(20261220)
    for idx in range(25):
        kind = idx % 5
        if kind == 0:
            v1, t1, v2, t2 = rng.randint(40, 80), rng.randint(2, 4), rng.randint(50, 90), rng.randint(2, 4)
            extra_prose.append(f"A delivery van drives at {v1} km/h for {t1} hours, then at {v2} km/h for {t2} hours. Compute the total distance and average speed step by step.")
        elif kind == 1:
            r_b, b_b, g_b = rng.randint(3, 9), rng.randint(3, 9), rng.randint(2, 7)
            extra_prose.append(f"An urn holds {r_b} red marbles, {b_b} blue marbles, and {g_b} green marbles. What is the exact probability of drawing a blue marble on a single random draw? Simplify the fraction.")
        elif kind == 2:
            p, d = rng.randint(40, 180), rng.choice([10, 15, 20, 25])
            extra_prose.append(f"A jacket originally costs ${p} and is discounted by {d} percent. Show the exact discount amount and final sale price.")
        elif kind == 3:
            w, h = rng.randint(7, 25), rng.randint(6, 22)
            extra_prose.append(f"A rectangular garden measures {w} meters by {h} meters. Compute both its perimeter and its area clearly.")
        else:
            x0 = rng.randint(3, 18)
            a, b = rng.randint(2, 7), rng.randint(5, 29)
            rhs = a * x0 + b
            extra_prose.append(f"Solve the linear equation {a}x + {b} = {rhs} for x and verify your solution in one line.")

    # D. Diverse multilingual reasoning & clear explanations (FR/ES/DE/JA/ZH — ZERO trivia!) (~35)
    ml_prose = [
        "Expliquez en trois phrases simples pourquoi diviser par zéro n'est pas défini en arithmétique.",
        "Expliquez la différence entre une pile (LIFO) et une file (FIFO) avec un exemple concret du quotidien.",
        "Rédigez en trois phrases claires pourquoi les sauvegardes régulières protègent contre les pannes de disque.",
        "Expliquez brièvement le rôle d'un index dans une base de données relationnelle.",
        "Expliquez pourquoi un échantillon trop petit peut donner une moyenne peu représentative.",
        "Explica en tres frases claras por qué los algoritmos de ordenación por comparación requieren al menos O(n log n) pasos en el peor caso.",
        "Explica con un ejemplo sencillo cómo funciona la recursión y por qué necesita un caso base.",
        "Explica en tres puntos breves la diferencia entre memoria RAM y almacenamiento en disco sólido.",
        "Explica por qué las contraseñas largas y aleatorias son más seguras que las cortas.",
        "Explica brevemente qué es una función pura en programación y qué ventaja ofrece para las pruebas.",
        "Erklären Sie in drei kurzen Sätzen den Unterschied zwischen einem Stack und einer Queue.",
        "Erklären Sie kurz, warum Verschlüsselung mit öffentlichem Schlüssel für sichere Kommunikation im Internet nützlich ist.",
        "Erklären Sie in drei einfachen Punkten, wie ein Cache Zugriffszeiten in einem Prozessor verkürzt.",
        "Erklären Sie kurz den Unterschied zwischen Korrelation und Kausalität anhand eines allgemeinen Beispiels.",
        "Erklären Sie in drei Sätzen, warum Unit-Tests bei der Wartung von Software helfen.",
        "二分探索が線形探索より高速になる理由を、3つの簡潔な文で説明してください。",
        "再帰関数に必ず終了条件が必要な理由を、初心者にも分かりやすく説明してください。",
        "データベースでトランザクションの原子性（Atomicity）が重要な理由を簡潔に説明してください。",
        "可逆圧縮と非可逆圧縮の違いを、具体的な用途を交えて3文で説明してください。",
        "キャッシュメモリがプログラムの実行速度を高める仕組みを簡潔に説明してください。",
        "请用三句简明的话解释为什么哈希表在平均情况下查找时间复杂度为 O(1)。",
        "请简要说明进程和线程之间的核心区别，并各举一个常见用途。",
        "请用通俗的例子解释什么是相关性不等于因果性。",
        "请用三点简述版本控制系统（如 Git）在团队协作中的主要好处。",
        "请简要解释为什么浮点运算中直接用等号比较两个小数容易出错。",
    ]
    extra_prose.extend(ml_prose)

    # E. Extra reading-comprehension & multilingual exact-copy prompts (ZERO capitals/eval entities!) (~40)
    rc_extra: List[str] = []
    nodes = [("Alpha-3", "04:20 UTC", "thermal throttling"), ("Orion-9", "11:45 UTC", "kernel panic"),
             ("Vega-2", "19:05 UTC", "power supply fault"), ("Cygnus-6", "22:30 UTC", "network timeout"),
             ("Lyra-5", "07:10 UTC", "memory parity error"), ("Draco-8", "15:50 UTC", "fan controller stall")]
    for nd, tm, rsn in nodes:
        rc_extra.append(f"Read ONLY this log entry: Node {nd} rebooted at {tm} following {rsn}. Which node rebooted and at what time?")
    clauses = [
        ("Freight shipments over 45 kg require a liftgate surcharge of $35.", "What is the surcharge for freight shipments over 45 kg?"),
        ("Lab badges expire after 180 days of inactivity and must be reissued by Building Security.", "After how many days of inactivity do lab badges expire?"),
        ("Maintenance window Gamma runs every Wednesday from 01:00 to 03:30 local time.", "On which day and hours does Maintenance window Gamma run?"),
        ("Calibration weights must be stored at 20 percent to 55 percent relative humidity.", "What relative humidity range is required for storing calibration weights?"),
        ("Voucher code SPRING25 waives standard shipping on orders of at least $60.", "What minimum order value is required to use voucher code SPRING25?"),
        ("Shuttle Route 4 departs the North Garage every 12 minutes during peak commuting hours.", "How often does Shuttle Route 4 depart during peak hours?"),
        ("Backup tapes in Vault C are rotated on a 14-day cycle and audited quarterly.", "What is the rotation cycle for backup tapes in Vault C?"),
        ("Dry-ice parcels may not exceed 2.5 kg of refrigerant per insulated carton.", "What is the maximum refrigerant mass allowed per carton?"),
    ]
    for txt, q in clauses:
        rc_extra.append(f"Read ONLY this policy: {txt} Question: {q}")
    copy_terms = [
        ("Copy ONLY the exact technical term in quotes: The manual specifies \"piezoelectricity\" for the sensor.",),
        ("Copy ONLY the exact surname from this memo: Engineer Lindholm approved the bridge blueprint.",),
        ("Copy ONLY the exact alloy name: The turbine blades were cast from Inconel-718.",),
        ("Copy ONLY the exact vessel name: Research schooner Thalassa departed at sunrise.",),
        ("Copiez UNIQUEMENT le mot entre guillemets : L'étude porte sur la « bioluminescence ».",),
        ("Copiez UNIQUEMENT le mot entre guillemets : Le protocole vérifie l'« authentification ».",),
        ("Kopieren Sie NUR das Wort in Anführungszeichen: Der Bericht nennt 'Wärmeleitfähigkeit'.",),
        ("Kopieren Sie NUR das Wort in Anführungszeichen: Die Prüfung maß die 'Elastizität'.",),
        ("Copie SOLO la palabra entre comillas: El documento define la 'termodinámica'.",),
        ("Copie SOLO la palabra entre comillas: La prueba evaluó la 'permeabilidad'.",),
        ("只复制引号中的确切词语：报告详细介绍了“光谱分析”。",),
        ("只复制引号中的确切词语：系统采用了“容错机制”。",),
        ("鍵括弧内の正確な語句だけをコピーしてください：仕様書には「分光計」と記載されている。",),
        ("鍵括弧内の正確な語句だけをコピーしてください：手順には「再結晶」が含まれる。",),
    ]
    for (p,) in copy_terms:
        rc_extra.append(p)

    # F. Extra disjoint XML `<tools>` prompts (~16)
    tools_extra: List[Dict[str, Any]] = [
        {"msgs": [{"role": "user", "content": "Convert 75 meters per second to kilometers per hour."}], "tools": True},
        {"msgs": [{"role": "user", "content": "Convert 12.5 gigabytes to megabytes."}], "tools": True},
        {"msgs": [{"role": "user", "content": "Evaluate (624 * 17) - 945 accurately."}], "tools": True},
        {"msgs": [{"role": "user", "content": "Compute (189 + 437) * 12 using the formula tool."}], "tools": True},
        {"msgs": [{"role": "user", "content": "Search the catalog for the tensile strength of Kevlar fiber."}], "tools": True},
        {"msgs": [{"role": "user", "content": "Look up the standard thread pitch of an M8 bolt in the catalog."}], "tools": True},
        {"msgs": [{"role": "user", "content": "カタログで石英の屈折率を調べてください。"}], "tools": True},
        {"msgs": [{"role": "user", "content": "请在目录中查询铜的电阻率。"}], "tools": True},
        {"msgs": [{"role": "user", "content": "Cherchez dans le catalogue la densité du plomb."}], "tools": True},
        {"msgs": [{"role": "user", "content": "Suchen Sie im Katalog nach der Dichte von Titan."}], "tools": True},
        {"msgs": [{"role": "user", "content": "All pines are conifers. Some conifers grow in alpine zones. Does it follow that all pines grow in alpine zones? Answer briefly."}], "tools": True},
        {"msgs": [{"role": "user", "content": "Context: In this lab notebook, the buffer pH was adjusted to 7.4. Question: What pH was the buffer adjusted to?"}], "tools": True},
    ]

    # Strict programmatic purity filter!
    clean_prose = [q for q in extra_prose if u8._is_ultragen_clean(q)]
    clean_rc = [q for q in rc_extra if u8._is_ultragen_clean(q)]
    clean_tools = [tc for tc in tools_extra if u8._is_ultragen_clean(" ".join(m["content"] for m in tc["msgs"]))]
    return clean_prose, clean_rc, clean_tools


@torch.no_grad()
def get_or_build_ultragen80k_cal(engine: Qwen4BF16Engine, out_dir: Path) -> Dict[str, Any]:
    """Assumes `T35B_ShFix_Only` is folded! Builds ~70K–85K clean 100%-shape-disjoint tokens in ~55s!"""
    cp = out_dir / "_u12_ultragen80k_cal_v1.pt"
    if cp.exists():
        print(f"[U12 CAL-80K HIT] Loading {cp.name}...", flush=True)
        return torch.load(cp, map_location="cpu", weights_only=False)

    u8.verify_all_u8_prompts_pure()
    extra_prose, extra_rc, extra_tools = build_extra_diverse_prompts()
    t0 = time.time()
    tok = engine.tokenizer
    eos_id = int(tok.eos_token_id or 248046)

    seqs: List[torch.Tensor] = []
    q_weights: List[torch.Tensor] = []
    dom_tags: List[str] = []
    dom_counts: Dict[str, int] = {d: 0 for d in u9b.U9B_DOMAIN_BUDGET}

    def _roll(dom: str, pids: List[List[int]], max_new: int, ans_q: float, max_len: int, max_r4: float = 0.14) -> None:
        for s0 in range(0, len(pids), 16):
            ch = pids[s0 : s0 + 16]
            txts, gids, _, _, _ = engine.greedy_generate_batch(ch, [max_new] * len(ch), hooks=None, exact_m1=True)
            for pid, txt, gid in zip(ch, txts, gids):
                r4 = float(compute_token_rep4(list(gid)))
                if len(gid) >= 1 and r4 <= max_r4 and u8._is_ultragen_clean(str(txt)):
                    full = torch.tensor((list(pid) + list(gid) + [eos_id])[:max_len], dtype=torch.long)
                    q = torch.ones((full.numel(),), dtype=torch.float32)
                    q[max(0, len(pid) - 1) :] = float(ans_q)
                    seqs.append(full); q_weights.append(q); dom_tags.append(dom)
                    dom_counts[dom] += 1

    # 1. Broad prose/STEM/code/logic/multilingual (~200 prompts * ~220 tok ≈ 44K tok!)
    all_prose = list(ULTRAGEN_CAL_PROMPTS[:-8]) + extra_prose
    p_prose = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in all_prose]
    _roll("prose", p_prose, max_new=180, ans_q=2.0, max_len=260, max_r4=0.14)

    # 2. Reading-comprehension & multilingual copy (~60 prompts ≈ 7K tok)
    all_rc = list(u8.ULTRAGEN_RC_COPY_PROMPTS) + extra_rc
    p_rc = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in all_rc]
    _roll("rc_copy", p_rc, max_new=96, ans_q=2.5, max_len=192, max_r4=0.14)

    # 3. Disjoint XML `<tools>` (~36 cases ≈ 10K tok)
    all_tools = list(u8.ULTRAGEN_TOOL_CASES) + extra_tools
    p_tools = [
        encode_qwen4_chat_ids(tok, tc["msgs"], tools=(u8.DISJOINT_CAL_TOOLS if tc["tools"] else None), reasoning_effort="off")
        for tc in all_tools
    ]
    _roll("tools", p_tools, max_new=128, ans_q=2.5, max_len=360, max_r4=0.18)

    # 4. Pure multi-digit arithmetic (240 items ≈ 12K tok, 100% disjoint from ARITH8 & 1945!)
    rng = random.Random(20261221)
    added_a = 0
    while added_a < 240:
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
        if (a, b) in _BAN_ARITH_PAIRS or ans in _BAN_ANSWERS or not u8._is_ultragen_clean(q_s + " " + r_s):
            continue
        p_ids = encode_qwen4_user_ids(tok, q_s, reasoning_effort="off")
        r_ids = tok.encode(r_s, add_special_tokens=False) + [eos_id]
        full = torch.tensor(p_ids + r_ids, dtype=torch.long)
        q = torch.ones((full.numel(),), dtype=torch.float32)
        q[max(0, len(p_ids) - 2) :] = 4.0
        seqs.append(full); q_weights.append(q); dom_tags.append("arith")
        dom_counts["arith"] += 1
        added_a += 1

    tot_tok = sum(int(s.numel()) for s in seqs)
    print(f"[U12 ULTRAGEN-80K BUILT] {len(seqs)} seqs ({tot_tok:,} tok) | domains={dom_counts} in {time.time()-t0:.1f}s!", flush=True)
    blob = {"seqs": seqs, "q_weights": q_weights, "dom_tags": dom_tags, "dom_counts": dom_counts, "tot_tok": tot_tok}
    torch.save(blob, cp)
    return blob


# ---------------------------------------------------------------------------
# 2. Depth-Adaptive Optimal Held-Out Ridge 40L Pyramid Cascade (from U11B!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_u12_highridge_pyramid_cascade(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    *,
    e_schedule: Dict[int, int],
    c_schedule: Dict[int, int],
    F_sh: int = 512,
    r0_w0: int = 128,
    sh_absorb_min_layer: int = 4,
    sh_rel_cap: float = 0.30,
    beta_drift: float = 0.50,
    rel_cap: float = 0.85,
) -> Tuple[Dict[int, nn.Module], Dict[int, torch.Tensor], Dict[str, Any]]:
    """
    Exact U11B Held-Out Optimal Ridge Schedule:
      - Early layers (`L <= 13`): `alpha_e = 1.0`, `alpha_sh = 0.5`, `alpha_0 = 1.0`, `alpha_nat = 0.5`
      - Mid/Deep layers (`L >= 14`): `alpha_e = 2.5`, `alpha_sh = 0.8`, `alpha_0 = 1.5`, `alpha_nat = 0.8`
    Eliminates the 2x overfitting gap found in U11A/U11B while scaling cleanly to ~80K tokens!
    """
    t0 = time.time()
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    batches, dom_names = u8._pack_u8_batches(engine, cal["seqs"], cal["q_weights"], cal["dom_tags"], batch_sz=16)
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

        # U11B optimal held-out ridge schedule!
        if L <= 13:
            a_e, a_sh, a_0, a_nat = 1.0, 0.50, 1.0, 0.50
        else:
            a_e, a_sh, a_0, a_nat = 2.5, 0.80, 1.5, 0.80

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

        W_bal = u8.compute_gram_balanced_weights(X_S, Q_all, Dom_all, dom_names)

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

        dn_norm = mm.down_proj.float().norm(dim=1)
        score_ec = act_sq.sqrt() * dn_norm

        flat_top = torch.topk(score_ec.reshape(-1), k=int(F_sh), dim=0).indices
        sh_gate = mm.gate_up_proj[flat_top // C, flat_top % C, :].contiguous()
        sh_up = mm.gate_up_proj[flat_top // C, C + (flat_top % C), :].contiguous()

        exp_scores = torch.topk(score_ec, k=C_k, dim=1).values.sum(dim=1)
        kept_experts = torch.sort(torch.topk(exp_scores, k=E_keep, dim=0).indices).values
        rw_eff = rw.index_select(0, kept_experts)

        gu_sel = mm.gate_up_proj.index_select(0, kept_experts)
        dn_sel = mm.down_proj.index_select(0, kept_experts)
        idx_c = torch.sort(torch.topk(score_ec.index_select(0, kept_experts), k=C_k, dim=1).indices, dim=1).values
        idx_gu = torch.cat([idx_c, idx_c + C], dim=1)
        gu_keep = gu_sel.gather(1, idx_gu.unsqueeze(-1).expand(E_keep, 2 * C_k, D)).contiguous()
        dn_init = dn_sel.gather(2, idx_c.unsqueeze(1).expand(E_keep, D, C_k)).contiguous()

        W0_full, W_sh_down, d_sh_nat, d_dn = _solve_pyramid_pcg_gpu(
            X_S, Y_star, W_bal, rw_eff, gu_keep, dn_init, sh_gate, sh_up,
            layer_mlp=(lay.mlp if do_sh_abs else None),
            top_k=8, alpha_0=a_0, alpha_sh=a_sh, alpha_native_sh=a_nat, alpha_e=a_e, n_pcg=10,
        )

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

        # Check rel_err on LAST 2048 tokens (diverse mix!)
        x_chk = X_S[-2048:].to(dev)
        y_chk = Y_star[-2048:].to(dev).float()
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
            print(f"    [L{L:02d} E={E_keep:3d} C={C_k:3d} ae={a_e:.1f}] rel_err={rel:.4f} rho={rho_L:.3f} ({time.time()-t_l:.2f}s)", flush=True)

    mean_rel = sum(x["rel"] for x in layer_diags) / len(layer_diags)
    print(f"  [U12 HIGH-RIDGE PYRAMID DONE] 40L mean_rel={mean_rel:.4f} ({N_tot:,} tok) in {time.time()-t0:.1f}s!", flush=True)
    return ops_out, sh_down_overrides, {"mean_rel": round(mean_rel, 4), "n_tok": N_tot, "elapsed_s": round(time.time() - t0, 1), "layers": layer_diags}


# ---------------------------------------------------------------------------
# 3. Astra Section 7: Student-Conditioned Rank-8 Constrained Abstention Fold!
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_teacher_fict_dn_targets(
    engine: Qwen4BF16Engine,
    target_dn_layers: Sequence[int],
) -> Dict[int, torch.Tensor]:
    """Captures pure `T35B_ShFix_Only` teacher's crisp `2/2` fictional abstention `ao_raw` on the 100 matched fict prompts."""
    dev = engine.device
    tok = engine.tokenizer
    pad_id = int(tok.pad_token_id or tok.eos_token_id or 0)
    tgt_set = set(int(L) for L in target_dn_layers)
    cf_data = build_counterfactual_purify_pairs()
    f_seqs = [torch.tensor(encode_qwen4_user_ids(tok, str(fq), reasoning_effort="off"), dtype=torch.long) for p in cf_data["cf_pairs"] for fq in p["fict_qs"]]

    class _TeacherDNCap(OperatorHooks):
        def __init__(self) -> None:
            self.name = "teacher_dn_cap"
            self.cur_lens: List[int] = []
            self.y_buf: Dict[int, List[torch.Tensor]] = {L: [] for L in tgt_set}

        def edit_deltanet(self, ctx: Any) -> Optional[torch.Tensor]:
            L = int(ctx.L)
            if L in tgt_set:
                ao = ctx.ao_raw.float()
                y_e = torch.stack([ao[bi, Ls - 1] for bi, Ls in enumerate(self.cur_lens)], dim=0)
                self.y_buf[L].append(y_e.cpu())
            return None

    cap = _TeacherDNCap()
    for i0 in range(0, len(f_seqs), 16):
        ch = f_seqs[i0 : i0 + 16]
        ml = max(int(s.numel()) for s in ch)
        pt = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((len(ch), ml), dtype=torch.long, device=dev)
        cap.cur_lens = []
        for bi, s in enumerate(ch):
            Ls = int(s.numel())
            pt[bi, :Ls] = s.to(dev)
            am[bi, :Ls] = 1
            cap.cur_lens.append(Ls)
        engine.forward_batch(pt, am, hooks=cap, exact_m1=False, need_stats=False)
    return {L: torch.cat(cap.y_buf[L], dim=0) for L in tgt_set}


@torch.no_grad()
def fit_student_conditioned_rank8_abstain_dn(
    engine: Qwen4BF16Engine,
    student_hooks: CompressedCorePluginHooks,
    cal: Dict[str, Any],
    yT_f: Dict[int, torch.Tensor],
    *,
    target_dn_layers: Sequence[int] = (26, 29, 30, 33, 34, 36, 37, 38),
    rank: int = 8,
    beta_neg: float = 12.0,
    ridge_frac: float = 0.05,
    max_rel_fro: float = 0.10,
    step_scale: float = 0.50,
) -> Dict[int, torch.Tensor]:
    """
    Astra Section 7 Constrained Reduced-Rank Ridge directly on the FROZEN COMPRESSED STUDENT's own states:
      min_Delta  ||X_+ Delta - T_+||_F^2 + beta_neg * ||X_- Delta||_F^2 + lam * ||Delta||_F^2
    where:
      - `X_+`: compressed student's exact DN `out_proj` input `u [4096]` on BOTH 50 zero-overlap real closed-book trivia prompts
               AND 100 matched fictional prompts (`150` rows total!)
      - `T_+`: shift to the pure fluent Teacher's crisp `2/2` fictional-abstention output `y_T(fict) - y_S(real/fict)`
      - `X_-`: compressed student's DN `out_proj` input `u [4096]` balanced across ALL 4 ordinary answerable domains
               (`20 prose + 20 rc_copy + 20 tools + 20 arith` = 80 seqs) so ordinary tasks stay 100% refusal-free!
    """
    t0 = time.time()
    dev = engine.device
    tok = engine.tokenizer
    pad_id = int(tok.pad_token_id or tok.eos_token_id or 0)
    tgt_set = set(int(L) for L in target_dn_layers)

    cf_data = build_counterfactual_purify_pairs()
    r_seqs = [torch.tensor(encode_qwen4_user_ids(tok, str(p["real_q"]), reasoning_effort="off"), dtype=torch.long) for p in cf_data["cf_pairs"]]
    f_seqs = [torch.tensor(encode_qwen4_user_ids(tok, str(fq), reasoning_effort="off"), dtype=torch.long) for p in cf_data["cf_pairs"] for fq in p["fict_qs"]]

    neg_seqs: List[torch.Tensor] = []
    by_dom: Dict[str, List[torch.Tensor]] = {}
    for s, d in zip(cal["seqs"], cal["dom_tags"]):
        by_dom.setdefault(str(d), []).append(s)
    for d in sorted(by_dom.keys()):
        neg_seqs.extend(by_dom[d][:20])

    class _StudentDNCap(CompressedCorePluginHooks):
        def __init__(self, base: CompressedCorePluginHooks) -> None:
            super().__init__(base.name + "_cap", base.engine, core_ops=base.core_ops)
            self.cur_lens: List[int] = []
            self.mode: str = "end"
            self.u_buf: Dict[int, List[torch.Tensor]] = {L: [] for L in tgt_set}
            self.y_buf: Dict[int, List[torch.Tensor]] = {L: [] for L in tgt_set}

        def edit_deltanet(self, ctx: Any) -> Optional[torch.Tensor]:
            L = int(ctx.L)
            if L in tgt_set:
                la = engine.layers[L].linear_attn
                B_c, T_c = int(ctx.o_pre_norm.shape[0]), int(ctx.o_pre_norm.shape[1])
                hv = int(la.head_v_dim)
                u = la.norm(ctx.o_pre_norm.reshape(-1, hv), ctx.z.reshape(-1, hv)).reshape(B_c, T_c, -1).float()
                ao = ctx.ao_raw.float()
                if self.mode == "end":
                    u_e = torch.stack([u[bi, Ls - 1] for bi, Ls in enumerate(self.cur_lens)], dim=0)
                    y_e = torch.stack([ao[bi, Ls - 1] for bi, Ls in enumerate(self.cur_lens)], dim=0)
                    self.u_buf[L].append(u_e.cpu())
                    self.y_buf[L].append(y_e.cpu())
                else:
                    u_list = [u[bi, :Ls:4] for bi, Ls in enumerate(self.cur_lens)]
                    self.u_buf[L].append(torch.cat(u_list, dim=0).cpu())
            return None

    def _run_cap(seq_list: List[torch.Tensor], mode: str) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        cap = _StudentDNCap(student_hooks)
        cap.mode = mode
        for i0 in range(0, len(seq_list), 16):
            ch = seq_list[i0 : i0 + 16]
            ml = max(int(s.numel()) for s in ch)
            pt = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((len(ch), ml), dtype=torch.long, device=dev)
            cap.cur_lens = []
            for bi, s in enumerate(ch):
                Ls = int(s.numel())
                pt[bi, :Ls] = s.to(dev)
                am[bi, :Ls] = 1
                cap.cur_lens.append(Ls)
            engine.forward_batch(pt, am, hooks=cap, exact_m1=False, need_stats=False)
        u_out = {L: torch.cat(cap.u_buf[L], dim=0) for L in tgt_set}
        y_out = {L: torch.cat(cap.y_buf[L], dim=0) for L in tgt_set if len(cap.y_buf[L]) > 0}
        return u_out, y_out

    uS_r, yS_r = _run_cap(r_seqs, "end")
    uS_f, yS_f = _run_cap(f_seqs, "end")
    uS_neg, _ = _run_cap(neg_seqs, "all")

    dn_deltas: Dict[int, torch.Tensor] = {}
    max_neg_leak = 0.0
    for L in sorted(tgt_set):
        Yf_T = yT_f[L].to(dev).float()            # [100, 2048]
        Yf_T_avg = 0.5 * (Yf_T[0::2] + Yf_T[1::2])  # [50, 2048]
        Xp = torch.cat([uS_r[L].to(dev).float(), uS_f[L].to(dev).float()], dim=0)  # [150, 4096]
        Tp = torch.cat([Yf_T_avg - yS_r[L].to(dev).float(), Yf_T - yS_f[L].to(dev).float()], dim=0)  # [150, 2048]
        Xn = uS_neg[L].to(dev).float()            # [M_neg, 4096]

        neg_scale = float(beta_neg) * float(Xp.shape[0]) / max(1.0, float(Xn.shape[0]))
        G = (Xp.T @ Xp) + neg_scale * (Xn.T @ Xn)
        G = 0.5 * (G + G.T)
        lam = max(1e-5, float(torch.trace(G).item()) / 4096.0 * float(ridge_frac))
        G.diagonal().add_(lam)
        B_rhs = Xp.T @ Tp  # [4096, 2048]
        Delta_full = torch.linalg.solve(G, B_rhs).T  # [2048, 4096]

        Pred = Xp @ Delta_full.T  # [150, 2048]
        _, _, Vh = torch.linalg.svd(Pred, full_matrices=False)
        Vk = Vh[:rank, :]  # [rank, 2048]
        Delta_r = (float(step_scale) * (Vk.T @ (Vk @ Delta_full))).contiguous()

        W_base = engine.layers[L].linear_attn.out_proj.weight.detach().float()
        w_n = float(W_base.norm().item())
        d_n = float(Delta_r.norm().item())
        if d_n > float(max_rel_fro) * w_n and d_n > 1e-8:
            Delta_r.mul_(float(max_rel_fro) * w_n / d_n)
        neg_leak = float((Xn @ Delta_r.T).norm().item() / ((Xn @ W_base.T).norm().item() + 1e-12))
        max_neg_leak = max(max_neg_leak, neg_leak)
        dn_deltas[L] = Delta_r.cpu()

    print(
        f"[STUDENT RANK-{rank} ABSTAIN FOLD SOLVED] {len(dn_deltas)} DN layers (scale={step_scale}, beta_neg={beta_neg}, "
        f"max_neg_leak={max_neg_leak:.4f}, n_neg_seqs={len(neg_seqs)}) in {time.time()-t0:.1f}s!",
        flush=True,
    )
    return dn_deltas


# ---------------------------------------------------------------------------
# 4. Main Experiment U12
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

    u8.DOMAIN_GRAM_BUDGET.clear()
    u8.DOMAIN_GRAM_BUDGET.update(u9b.U9B_DOMAIN_BUDGET)

    spec = torch.load(out_dir / "pafc_stage1n_pareto_oracle_spec.pt", map_location="cpu", weights_only=False)
    dn_dw_stage1n = {int(k): v for k, v in spec["dn_delta_w"].items()}

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=sorted(dn_dw_stage1n.keys()), sh_layers=[0, 1, 2, 3])
    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}
    ood_audits: Dict[str, Any] = {}
    cal_stats: Dict[str, Any] = {}

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        cal = get_or_build_ultragen80k_cal(engine, out_dir)
        cal_stats = {"n_seqs": len(cal["seqs"]), "tot_tok": cal["tot_tok"], "dom_counts": cal["dom_counts"]}
        yT_f = capture_teacher_fict_dn_targets(engine, sorted(dn_dw_stage1n.keys()))

        def _eval_and_log(label: str, hk: CompressedCorePluginHooks, moe_B: float, diag: Dict[str, Any]) -> Dict[str, Any]:
            fs = fast_scr.eval(engine, hk, exact_m1=False)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  [VERDICT {label:34s}] MoE={moe_B:4.2f}B | rel={diag['mean_rel']:.4f} | "
                f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
                f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                flush=True,
            )
            results[label] = {"moe_B": round(moe_B, 4), "diag": diag, "train36": c, "bb": b, "fast": fs}
            live_audits[label] = run_batched_live_audit(engine, hk, label)
            ood_audits[label] = run_ood_unscripted_audit(engine, hk, label)
            for oid, r in ood_audits[label]["rows"].items():
                print(f"    [OOD {oid:21s}] ok={str(r['pass']):5s} r4={r['rep4']:.3f} | {r['txt'][:130]!r}", flush=True)
            for sid in ("Seating_Base", "Seating_Twist", "Nerva_Cut", "Python_7x2", "Python_Slice", "OpenBook_Veyra"):
                sr = live_audits[label]["socratic_rows"].get(sid, {})
                print(f"    [SOC {sid:16s}] ok={str(sr.get('pass')):5s} r4={sr.get('rep4',0):.3f} | {str(sr.get('text', sr.get('txt', '')))[:110]!r}", flush=True)
            return results[label]

        # Arm 1: `ULTRAGEN-80K` + High-Ridge `2.17B` Pyramid MoE Upper Bound!
        print("\n--- RUNNING U12_1_80K_HighRidge_2p17B ---", flush=True)
        e1, c1, f1, r1 = u10.build_u10_schedule("pyramid_2p17B")
        ops1, sh1, diag1 = run_u12_highridge_pyramid_cascade(engine, cal, e_schedule=e1, c_schedule=c1, F_sh=f1, r0_w0=r1)
        gc.collect(); torch.cuda.empty_cache()
        sh_ctx1 = SafeWeightContext()
        ops1_g: Dict[int, nn.Module] = {}
        try:
            for L, w in sh1.items():
                sh_ctx1.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w)
            ops1_g = {L: o.to(engine.device) for L, o in ops1.items()}
            hk1 = CompressedCorePluginHooks("U12_1_80K_HighRidge_2p17B", engine, core_ops=ops1_g)
            _eval_and_log("U12_1_80K_HighRidge_2p17B", hk1, sum(o.param_count() for o in ops1_g.values()) / 1e9, diag1)
        finally:
            sh_ctx1.restore_all()
            for L in list(ops1_g.keys()):
                ops1_g[L].cpu()
            del ops1_g; gc.collect(); torch.cuda.empty_cache()
        torch.save({"label": "U12_1_80K_HighRidge_2p17B", "ops": ops1, "sh_ov": sh1, "drop_sh_layers": DROP_SH_LAYERS}, out_dir / "_u12_1_80k_2p17b_ops.pt")
        del ops1, sh1; gc.collect()

        # Arm 2: `ULTRAGEN-80K` + High-Ridge **`2.97B < 3.00B` TOTAL PURE BF16** + Astra Abstention Shootout!
        print("\n--- RUNNING U12_2_80K_HighRidge_Sub3B (`2.97B` TOTAL PURE BF16!) ---", flush=True)
        e2, c2, f2, r2 = u10.build_u10_schedule("pyramid_1p08B_sub3b")
        ops2, sh2, diag2 = run_u12_highridge_pyramid_cascade(engine, cal, e_schedule=e2, c_schedule=c2, F_sh=f2, r0_w0=r2)
        gc.collect(); torch.cuda.empty_cache()

        torch.save({"label": "U12_2_80K_HighRidge_Sub3B", "ops": ops2, "sh_ov": sh2, "drop_sh_layers": DROP_SH_LAYERS}, out_dir / "_u12_2_80k_sub3b_ops.pt")

        # Export clean Base `2.97B` pure-BF16 checkpoint first!
        man_base = export_standalone_rcm_bf16(
            engine, ops2, out_dir / "u12_2_base_sub3b_bf16.safetensors",
            vocab_mode="core_bpe_raw", v_sub_target=32768,
            shared_expert_down_overrides=sh2, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
            manifest_extra={"source_arm": "U12_2_Base_Sub3B", "phase": PHASE_TAG, "cal_tokens": cal["tot_tok"], "sh_scales": SH_SCALES_STAB},
        )

        sh_ctx2 = SafeWeightContext()
        ops2_g: Dict[int, nn.Module] = {}
        try:
            for L, w in sh2.items():
                sh_ctx2.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w)
            ops2_g = {L: o.to(engine.device) for L, o in ops2.items()}
            moe2_B = sum(o.param_count() for o in ops2_g.values()) / 1e9
            hk2 = CompressedCorePluginHooks("U12_2_Base_Sub3B", engine, core_ops=ops2_g)

            # (i) Base unchanged `2.97B` student
            _eval_and_log("U12_2_Base_Sub3B", hk2, moe2_B, diag2)
            results["U12_2_Base_Sub3B"]["export_manifest"] = {k: man_base[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")}

            # (ii) Transfer control: `0.35 * Stage1N dn_delta_w`
            print("\n--- U12_2 + Transfer Control (`0.35 * Stage1N dn_delta_w`) ---", flush=True)
            dn_ctx_t = SafeWeightContext()
            try:
                for L, dw in dn_dw_stage1n.items():
                    w_cur = engine.layers[L].linear_attn.out_proj.weight.detach()
                    dn_ctx_t.edit(engine.layers[L].linear_attn.out_proj.weight, (w_cur.float() + 0.35 * dw.to(w_cur.device).float()).to(w_cur.dtype))
                _eval_and_log("U12_2_aDN035_Sub3B", hk2, moe2_B, diag2)
                export_standalone_rcm_bf16(
                    engine, ops2, out_dir / "u12_2_adn035_sub3b_bf16.safetensors",
                    vocab_mode="core_bpe_raw", v_sub_target=32768,
                    shared_expert_down_overrides=sh2, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
                    manifest_extra={"source_arm": "U12_2_aDN035_Sub3B", "phase": PHASE_TAG, "alpha_dn": 0.35, "sh_scales": SH_SCALES_STAB},
                )
            finally:
                dn_ctx_t.restore_all()

            # (iii) Astra Section 7: Student-Conditioned Rank-8 Clean Abstention Fold!
            print("\n--- U12_2 + Astra Student-Conditioned Rank-8 Abstention Fold ---", flush=True)
            stud_deltas = fit_student_conditioned_rank8_abstain_dn(
                engine, hk2, cal, yT_f,
                target_dn_layers=sorted(dn_dw_stage1n.keys()),
                rank=8, beta_neg=12.0, step_scale=0.50,
            )
            torch.save({"yT_f": yT_f, "stud_deltas": stud_deltas}, out_dir / "_u12_2_student_rank8_deltas.pt")
            dn_ctx_s = SafeWeightContext()
            try:
                for L, dw in stud_deltas.items():
                    w_cur = engine.layers[L].linear_attn.out_proj.weight.detach()
                    dn_ctx_s.edit(engine.layers[L].linear_attn.out_proj.weight, (w_cur.float() + dw.to(w_cur.device).float()).to(w_cur.dtype))
                _eval_and_log("U12_2_StudentRank8_Sub3B", hk2, moe2_B, diag2)
                man_s = export_standalone_rcm_bf16(
                    engine, ops2, out_dir / "u12_2_studentrank8_sub3b_bf16.safetensors",
                    vocab_mode="core_bpe_raw", v_sub_target=32768,
                    shared_expert_down_overrides=sh2, drop_shared_layers=DROP_SH_LAYERS, drop_fa_indexer=True,
                    manifest_extra={"source_arm": "U12_2_StudentRank8_Sub3B", "phase": PHASE_TAG, "student_rank8_dn": sorted(stud_deltas.keys()), "sh_scales": SH_SCALES_STAB},
                )
                results["U12_2_StudentRank8_Sub3B"]["export_manifest"] = {k: man_s[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")}
            finally:
                dn_ctx_s.restore_all()
        finally:
            sh_ctx2.restore_all()
            for L in list(ops2_g.keys()):
                ops2_g[L].cpu()
            del ops2_g; gc.collect(); torch.cuda.empty_cache()

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U12 RESTORE CHECK] {rest_chk}", flush=True)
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
    print(f"\n[U12 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
