#!/usr/bin/env python3
r"""
Unified Experiment U13B: Truly Domain-Balanced `ULTRAGEN-BAL` + 6-Geometry Held-Out Tournament (`27M`/L `<3B` & `8M`/L `<1B/<500M`!)
===================================================================================================================================
Directly executes Astra's U13-A/U13-B + U13A Causal X-Ray discoveries (`0` SGD, `0` quant, `0` PLE, `TF32=False`):

  1. **Fixes Calibration Domain Skew (`_u13_balanced_ultragen_cal_v1.pt`):**
     Replaces U12's CS/database-heavy prose with a **5-way balanced** 100%-shape-disjoint & entity-disjoint corpus rolled out cleanly
     from `T35B_ShFix_Only`:
       - `everyday` (~120 prompts): vivid everyday English, physical world, nature, crafts, weather, music, cooking, human dialogue,
                                    short creative scenes, practical advice (ZERO lighthouse/bicycle/storm/eval overlap!)
       - `stem_code` (~75 prompts): software, systems, algorithms, math proofs, word problems
       - `ml_prose`  (~45 prompts): balanced FR/ES/DE/JA/ZH everyday & conceptual explanations (NOT just CS!)
       - `rc_copy`   (~60 prompts): non-capital reading comprehension & multilingual exact copy
       - `tools`     (~36 cases)  : disjoint XML `<tools>` calls + no-tool decisions + tool-result synthesis
       - `arith`     (240 items)  : pure multi-digit arithmetic (`100%` disjoint from `Arith8` & `1945`)
  2. **Strict Held-Out 85/15 Unseen Tournament on 6 Causal Bottleneck Layers `[L00, L08, L14, L20, L28, L34]`:**
     Measures `val_rel_all`, `val_rel_everyday` (semantic fluency!), and `val_rel_arith` across 6 closed-form zero-SGD geometries:
       - `G0_Sliced_U12`         : Existing sliced router `E_keep`, raw `C_k` doors + `F_sh + W0 + sh_down` (`~27M`/L)
       - `G1_Full256_A2`         : **FULL 256-expert router** + original unrenormalized surviving weights `w_e` (`m_drop` -> shared fallback),
                                   solved **route-consistently** with U11B optimal ridge (`~27M`/L)
       - `G2_Full256_ResFold`    : **Astra U13-B!** Full 256-expert router + sparse 1-neighbor attenuated residual folding `a_{ej} in [0,1]`
                                   (preserves all 256 routing identities without adding expert parameters!), solved route-consistently (`~27M`/L)
       - `G3_All256_Subspace512` : **ZERO deleted experts (`E=256`, `m_drop=0.00`!)** inside layer-wide orthonormal `(P_in[512], P_out[512])`
                                   with `C_k=32` latent SwiGLU doors per expert + `F_sh + W0 + sh_down` (`~25M`/L)
       - `G4_All256_Subspace384_E256_C24`: Compact **ZERO deleted experts** (`E=256, r=384, C_k=24`, `~16M`/L -> `< 2.5B`!)
       - `G5_RoutedModDense_ALS` : **RADICAL `< 1B / < 500M` GEOMETRY!** ZERO private expert matrices — ONE shared `M=2048` SwiGLU bank +
                                   `S [256, M]` per-expert diagonal modulation (all 256 experts alive in `0.52M` params!) solved by exact 3-step ALS (`~15M`/L)
       - `G6_TINY8M_Full256_A2`  : Ultra-tiny `~8M`/L (`320M` total MoE!) Full-256 `A2` (`E=48, C=16, F_sh=512, r0=128`)
       - `G7_TINY8M_All256_Sub256`: Ultra-tiny `~8M`/L (`320M` total MoE!) ZERO-deleted-experts (`E=256, r=256, C_k=16`!)
       - `G8_TINY8M_RoutedMod1024`: Ultra-tiny `~8M`/L (`320M` total MoE!) Routed-Modulated Shared MLP (`M=1024`, all 256 experts!)
"""
from __future__ import annotations

import argparse
import gc
import math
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
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    shared_expert_exact,
)
from exp_u4_coop_drift_repair_bf16 import (  # noqa: E402
    _BAN_ANSWERS,
    _BAN_ARITH_PAIRS,
)
from exp_u5_atlas_pcg_unified_bf16 import _pre_mlp_layer  # noqa: E402
from exp_u7_ultragen_pyramid_bf16 import _compute_native_sh_act  # noqa: E402
import exp_u8_unified_stage1n_pyramid_bf16 as u8  # noqa: E402
import exp_u12_ultragen80k_highridge_champion_bf16 as u12  # noqa: E402
from purify_pafc_stage1f_bf16 import StaticFoldedPAFCContextV3  # noqa: E402
from purify_pafc_stage1i_bf16 import apply_stage1i_static_fold  # noqa: E402
from qwen4_protocol_and_graders import (  # noqa: E402
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
)
from ultragen_corpus_and_ood import ULTRAGEN_CAL_PROMPTS  # noqa: E402

PHASE_TAG = "exp_u13b_radical_geometry_tournament_bf16"
SH_SCALES_STAB: Dict[int, float] = {0: 0.5, 1: 0.25, 2: 0.0, 3: 0.0}

# Balanced 6-domain Gram budget (everyday English + multilingual + STEM/code + RC/copy + tools + arith!)
U13_DOMAIN_BUDGET: Dict[str, float] = {
    "everyday": 0.30,
    "stem_code": 0.16,
    "ml_prose": 0.12,
    "rc_copy": 0.14,
    "tools": 0.14,
    "arith": 0.14,
}


# ---------------------------------------------------------------------------
# 1. Vivid Everyday English, Physical World, Craft & Narrative Prompts (ZERO overlap!)
# ---------------------------------------------------------------------------

def build_everyday_world_prompts() -> Tuple[List[str], List[str]]:
    """
    Returns `(everyday_en, everyday_ml)` — rich everyday human language, physical world intuition,
    short vivid scenes, dialogues, crafts, nature, cooking, music, and common-sense reasoning.
    100% disjoint in entities & shapes from ALL eval suites (verified programmatically via `_is_ultragen_clean`).
    """
    everyday_en: List[str] = [
        # Physical world & nature (plain intuitive English, NOT CS!)
        "Explain in four clear sentences why frost forms on grass blades before it forms on asphalt sidewalks on crisp autumn mornings.",
        "Why does wet sand near the waterline feel firm under your feet while dry sand higher up the beach shifts and sinks?",
        "Describe in three clear sentences why a spinning top stays balanced upright until friction slows it down.",
        "Explain why fresh snow muffles outdoor noise and makes a quiet winter morning feel even stiller.",
        "Why do cast-iron skillets sear meat more evenly than thin aluminum pans once heated?",
        "Explain in plain English why onions make your eyes sting when sliced with a dull knife more than with a sharp one.",
        "Why do desert temperatures drop so steeply after sunset compared to humid coastal towns?",
        "Describe how honeybees cool down a crowded hive on a hot summer afternoon in three concise sentences.",
        "Explain why ripe bananas turn brown faster inside a refrigerator even though the fruit inside stays firmer.",
        "Why does a guitar string produce a higher note when you press it firmly against a fret near the bridge?",
        "Explain in four sentences why fog lingers in river valleys long after the hilltops are sunny.",
        "Why do wooden doors swell and stick during muggy summer months and loosen up in winter?",
        "Describe why soap lifts grease off dirty dishes when plain rinsing does not.",
        "Explain how birds perched on a single overhead power wire avoid getting shocked.",
        "Why do autumn leaves shift from deep green to amber and crimson as days shorten?",
        "Explain in three clear sentences why hummingbirds need to feed almost constantly throughout daylight hours.",
        "Why does a thermos with a vacuum wall keep soup hot for hours without external power?",
        "Describe why ocean tides rise and fall roughly twice each day along most coastlines.",
        "Explain why kneading bread dough changes it from a sticky lump into a smooth, elastic ball.",
        "Why do stars appear to twinkle in the night sky while bright nearby planets shine more steadily?",
        "Explain how tree rings record wet summers, dry spells, and forest fires over decades.",
        "Why does salt help melt icy patches on winter footpaths when temperatures are just below freezing?",
        "Describe in plain English why popcorn kernels burst open when heated in a covered pot.",
        "Why do tall skyscrapers sway slightly by design when strong gusts hit their upper floors?",
        "Explain why a compass needle points roughly north and why nearby iron objects can throw it off.",
        # Short vivid creative scenes & constrained writing (ZERO lighthouse/storm/eval shapes!)
        "Write a vivid 4-sentence paragraph describing a baker opening a neighborhood shop just before dawn.",
        "Write a brief 3-sentence scene about a stray cat claiming a sunlit windowsill inside a quiet library.",
        "Describe a bustling weekend farmers market in four sensory sentences focusing on smells, colors, and voices.",
        "Write a short 4-sentence dialogue between two hikers deciding whether to turn back as dusk settles over a ridge.",
        "Describe an old clockmaker's workbench in three detailed sentences without using the word 'time'.",
        "Write a 3-sentence vignette about a commuter noticing an unexpected street musician on a rainy evening.",
        "Describe the first ten minutes after a summer cloudburst ends on a gravel country road in four sentences.",
        "Write a brief, warm thank-you note to a neighbor who watered your porch plants while you traveled.",
        "Write a 4-sentence mini-story about a young carpenter repairing a wobbly heirloom chair for her grandfather.",
        "Describe a quiet harbor at sunrise as fishing boats prepare to leave their moorings, in three sentences.",
        "Write a short 3-sentence scene in which two strangers share an umbrella while waiting at a bus stop.",
        "Describe the atmosphere inside a small community theater five minutes before opening night curtains rise.",
        "Write a polite 3-sentence message to a friend rescheduling Saturday coffee because you caught a cold.",
        "Write a vivid 3-sentence description of a campfire crackling down to glowing embers under a clear sky.",
        "Write a short 4-sentence story about an amateur gardener discovering a squirrel has been relocating her tulip bulbs.",
        # Practical human reasoning, crafts, everyday troubleshooting & advice
        "Give four practical tips for keeping indoor potted herbs healthy on a kitchen windowsill.",
        "Explain step by step how to safely jump-start a car with a dead battery using jumper cables.",
        "What are three simple habits that help someone read dense nonfiction books more attentively?",
        "Explain why sharpening a kitchen knife at a consistent angle matters more than pressing hard.",
        "Describe three practical ways to pack a carry-on backpack for a four-day train trip without wrinkling shirts.",
        "How should you dry a soaked pair of leather boots overnight without cracking the leather?",
        "Give four clear steps for organizing a cluttered garage workbench in a single afternoon.",
        "Explain why resting a roasted chicken for fifteen minutes before carving keeps the meat juicier.",
        "What are three reliable signs that a houseplant is getting too much moisture rather than too little?",
        "Explain in plain English how to read the grain of a wooden board before using a hand plane.",
        "Give three thoughtful strategies for resolving a disagreement between roommates over shared chores.",
        "Describe four practical precautions to take before painting an interior bedroom wall.",
        "Explain how soaking dried chickpeas overnight changes both their cooking time and final texture.",
        "What are three concrete ways a small bakery can cut down on unsold food waste at closing time?",
        "Explain why stretching gently after a long walk feels different from stretching cold muscles beforehand.",
        # Everyday logic, analogies, nuanced explanations & clear distinctions
        "Explain the difference between empathy and sympathy using a brief everyday workplace example.",
        "Why can adding more people to a late construction project sometimes delay completion even further?",
        "Explain the sunk-cost fallacy with a relatable story about sitting through a dull movie.",
        "Compare buying a sturdy pair of boots that lasts ten years versus replacing cheap boots every winter.",
        "Suppose a bakery sign reads: 'If it rains before noon, all scones are half price.' Today scones are half price. Can you be sure it rained before noon? Explain briefly.",
        "Suppose a club rule says: 'Every member who volunteers on Saturday receives a free lunch.' Priya did not receive a free lunch. What can you conclude? Explain in two sentences.",
        "Explain why a shortcut across a muddy field can take longer than staying on the paved footpath.",
        "Compare learning a musical instrument through short daily practice versus one long session every Sunday.",
        "Why does proofreading your own writing aloud catch awkward phrasing that silent reading misses?",
        "Explain the difference between a symptom and a root cause using a leaking ceiling stain as an example.",
        "Suppose a store policy states: 'Only items with a receipt may be refunded in cash.' Devon got a cash refund. What must be true? Answer concisely.",
        "Explain why two witnesses standing on opposite corners of an intersection can honestly remember the same fender-bender differently.",
        "Compare a map drawn for hikers with a map drawn for highway drivers in three concise points.",
        "Explain what 'diminishing returns' means using the example of adding extra espresso shots or studying late into the night.",
        "Why is a simple checklist surprisingly effective even for experienced pilots and surgeons?",
        "Explain the difference between precision and accuracy using a dartboard analogy in three sentences.",
        "Compare renting an apartment versus owning a house in four balanced, practical sentences.",
        "Explain why small compounding habits like saving five dollars a day add up faster than people intuitively expect.",
        "Describe how a pulley system trades pulling distance for reduced lifting force in plain English.",
        "Explain why good storytelling relies on tension and release just like music does.",
        # Additional vivid physical/everyday explanations to hit ~95 everyday EN prompts
        "Why does a cold glass of lemonade collect beads of moisture on the outside on a warm afternoon?",
        "Explain why bridges often freeze over sooner than the regular highway approaches leading onto them.",
        "Describe in three sentences how a sourdough starter stays alive for years on a kitchen counter.",
        "Why do dark wool coats warm up faster in winter sunlight than pale cream coats?",
        "Explain why whales and dolphins must surface regularly even though they spend their entire lives in the sea.",
        "Describe how a pinhole camera projects an upside-down image onto a sheet of paper.",
        "Why do some seeds need a chilly winter dormancy before they will sprout in spring?",
        "Explain in plain English why stirring a mug of tea cools it down faster than leaving it untouched.",
        "Why does an echo sound crisp inside an empty tiled hallway but vanish once rugs and curtains are hung?",
        "Describe how a bicycle pump compresses air into a tire without letting it leak back out.",
        "Explain why fresh basil wilts quickly if chopped roughly with a dull blade instead of sliced cleanly.",
        "Why do migratory songbirds often travel at night rather than during midday heat?",
        "Explain in three clear sentences why a stone skips across a calm pond when thrown flat and spinning.",
        "Why does a heavy woolen blanket keep you warm even though wool itself generates no heat?",
        "Describe how a simple siphon moves liquid from a higher bucket to a lower one using gravity and air pressure.",
    ]

    everyday_ml: List[str] = [
        # Everyday & conceptual French, Spanish, German, Japanese, Chinese (NON-CS!)
        "Expliquez en trois phrases simples pourquoi le sel fait fondre la glace sur les trottoirs en hiver.",
        "Décrivez en trois phrases une boulangerie qui ouvre ses portes juste avant le lever du soleil.",
        "Expliquez brièvement pourquoi une cuillère en métal paraît plus froide qu'une cuillère en bois dans la même pièce.",
        "Expliquez en trois phrases la différence entre écouter quelqu'un avec patience et lui donner immédiatement des conseils.",
        "Explica en tres frases claras por qué una manta gruesa nos mantiene calientes aunque no produzca calor propio.",
        "Describe en tres frases un mercado local de frutas y verduras un sábado por la mañana.",
        "Explica con un ejemplo cotidiano la diferencia entre un síntoma y la causa raíz de un problema.",
        "Explica brevemente por qué practicar un instrumento quince minutos al día funciona mejor que estudiar dos horas una vez por semana.",
        "Erklären Sie in drei kurzen Sätzen, warum frischer Schnee Straßengeräusche dämpft.",
        "Beschreiben Sie in drei Sätzen eine kleine Werkstatt, in der ein Tischler einen alten Holzstuhl repariert.",
        "Erklären Sie anhand eines alltäglichen Beispiels den Unterschied zwischen Genauigkeit und Präzision.",
        "Erklären Sie kurz, warum lautes Vorlesen beim Korrekturlesen eigener Texte hilft.",
        "寒い朝に温かい飲み物を入れたコップから湯気が立つ理由を、3つの簡潔な文で説明してください。",
        "毎日少しずつ楽器を練習する方が、週末にまとめて長時間練習するより上達しやすい理由を簡潔に説明してください。",
        "湿気の多い夏に木製のドアが開けにくくなる理由を分かりやすく3文で説明してください。",
        "日常の例を使って「原因」と「症状」の違いを3文で説明してください。",
        "请用三句简明的话解释为什么冬天金属扶手摸起来比木头扶手更冷。",
        "请用三句话生动描写清晨刚开门的街角面包店。",
        "请用日常生活中的例子简明解释什么是“沉没成本谬误”。",
        "请简要说明为什么大声朗读自己写的文章更容易发现不通顺的句子。",
    ]

    clean_en = [q for q in everyday_en if u8._is_ultragen_clean(q)]
    clean_ml = [q for q in everyday_ml if u8._is_ultragen_clean(q)]
    return clean_en, clean_ml


@torch.no_grad()
def get_or_build_balanced_ultragen_cal(engine: Qwen4BF16Engine, out_dir: Path) -> Dict[str, Any]:
    """
    Assumes `T35B_ShFix_Only` is folded! Builds & caches `_u13_balanced_ultragen_cal_v1.pt` (~70K-80K tokens)
    with truly balanced Everyday/Physical/Narrative + STEM/Code + Multilingual + RC/Copy + Tools + Arith!
    """
    cp = out_dir / "_u13_balanced_ultragen_cal_v1.pt"
    if cp.exists():
        print(f"[U13 BAL-CAL HIT] Loading {cp.name}...", flush=True)
        return torch.load(cp, map_location="cpu", weights_only=False)

    u8.verify_all_u8_prompts_pure()
    ev_en, ev_ml = build_everyday_world_prompts()
    extra_prose, extra_rc, extra_tools = u12.build_extra_diverse_prompts()
    t0 = time.time()
    tok = engine.tokenizer
    eos_id = int(tok.eos_token_id or 248046)

    seqs: List[torch.Tensor] = []
    q_weights: List[torch.Tensor] = []
    dom_tags: List[str] = []
    dom_counts: Dict[str, int] = {d: 0 for d in U13_DOMAIN_BUDGET}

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

    # 1. Everyday English, physical intuition, craft, scenes, everyday logic (~105 prompts!)
    orig_everyday = list(ULTRAGEN_CAL_PROMPTS[:14]) + list(ULTRAGEN_CAL_PROMPTS[48:58])
    all_ev = [q for q in (orig_everyday + ev_en) if u8._is_ultragen_clean(q)]
    _roll("everyday", [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in all_ev], max_new=180, ans_q=2.0, max_len=260)

    # 2. STEM / Code / Math word problems (~80 prompts — balanced, NOT dominating!)
    orig_stem = list(ULTRAGEN_CAL_PROMPTS[14:48])
    stem_sub = extra_prose[:55]  # balanced slice of CS/math/code
    all_stem = [q for q in (orig_stem + stem_sub) if u8._is_ultragen_clean(q)]
    _roll("stem_code", [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in all_stem], max_new=180, ans_q=2.0, max_len=260)

    # 3. Multilingual everyday + conceptual (~45 prompts across FR/ES/DE/JA/ZH)
    orig_ml = list(ULTRAGEN_CAL_PROMPTS[58:68])
    extra_ml_cs = extra_prose[-25:]
    all_ml = [q for q in (orig_ml + ev_ml + extra_ml_cs[:15]) if u8._is_ultragen_clean(q)]
    _roll("ml_prose", [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in all_ml], max_new=160, ans_q=2.0, max_len=240)

    # 4. Reading-comprehension & multilingual copy (~60 prompts)
    all_rc = list(u8.ULTRAGEN_RC_COPY_PROMPTS) + extra_rc
    _roll("rc_copy", [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in all_rc], max_new=96, ans_q=2.5, max_len=192)

    # 5. Disjoint XML `<tools>` (~36 cases)
    all_tools = list(u8.ULTRAGEN_TOOL_CASES) + extra_tools
    p_tools = [
        encode_qwen4_chat_ids(tok, tc["msgs"], tools=(u8.DISJOINT_CAL_TOOLS if tc["tools"] else None), reasoning_effort="off")
        for tc in all_tools
    ]
    _roll("tools", p_tools, max_new=128, ans_q=2.5, max_len=360, max_r4=0.18)

    # 6. Pure multi-digit arithmetic (240 items — 100% disjoint from ARITH8 & 1945!)
    rng = random.Random(20261223)
    added_a = 0
    while added_a < 240:
        k = added_a % 5
        if k == 0:
            a, b = rng.randint(18, 96), rng.randint(17, 94)
            ans = a + b
            q_s, r_s = f"Compute {a} + {b}. Reply with only the number.", str(ans)
        elif k == 1:
            a = rng.randint(42, 99); b = rng.randint(13, a - 11); ans = a - b
            q_s, r_s = f"Compute {a} - {b}. Reply with only the number.", str(ans)
        elif k == 2:
            a, b = rng.randint(11, 39), rng.randint(3, 9); ans = a * b
            q_s, r_s = f"Compute {a} * {b}. Reply with only the number.", str(ans)
        elif k == 3:
            a, b = rng.randint(120, 895), rng.randint(18, 97); ans = a + b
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
    print(f"[U13 BALANCED ULTRAGEN BUILT] {len(seqs)} seqs ({tot_tok:,} tok) | domains={dom_counts} in {time.time()-t0:.1f}s!", flush=True)
    blob = {"seqs": seqs, "q_weights": q_weights, "dom_tags": dom_tags, "dom_counts": dom_counts, "tot_tok": tot_tok}
    torch.save(blob, cp)
    return blob


# ---------------------------------------------------------------------------
# 2. Exact Closed-Form Solvers for All 6 Candidate Geometries
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_full_router_weights(x_bf: torch.Tensor, rw_256: torch.Tensor, top_k: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact teacher top-8 routing over ALL 256 experts -> `(ti [N, K], tw [N, K])`."""
    rp = F.softmax(F.linear(x_bf.float(), rw_256.float()), dim=-1)
    tv, ti = torch.topk(rp, k=top_k, dim=-1)
    tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
    return ti, tw


@torch.no_grad()
def _solve_pcg_general(
    X_tr: torch.Tensor,       # [N, D] bf16 GPU
    Y_tr: torch.Tensor,       # [N, D] fp32 GPU
    W_tr: torch.Tensor,       # [N] fp32 GPU
    sh_act_tr: torch.Tensor,  # [N, F_sh] fp32 GPU (can be 0-col)
    nat_act_tr: Optional[torch.Tensor],  # [N, C_nat] fp32 GPU or None
    tok_s: torch.Tensor,      # [M] long GPU (sorted by local expert e in [0..E_eff-1])
    offs_cpu: List[int],      # len E_eff+1
    act_s: torch.Tensor,      # [M, C_k] fp32 GPU (already weighted by w_tok_e * sqrt(W_tr)!)
    y_init_tr: torch.Tensor,  # [N, D] fp32 GPU (initial routed output before d_dn)
    *,
    P_out: Optional[torch.Tensor] = None,  # [D, r_out] orthonormal if solving d_dn in output subspace!
    alpha_0: float = 1.0,
    alpha_sh: float = 0.5,
    alpha_nat: float = 0.5,
    alpha_e: float = 1.5,
    n_pcg: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """
    Unified Exact Matrix-Free FP32 Block-Cholesky PCG supporting:
      - Sliced routing (`G0`)
      - Full-256 `A2` masking (`G1`)
      - Full-256 Astra Residual Folding (`G2`)
      - All-256 Shared-Subspace (`G3/G4/G7`, with `P_out [D, r_out]` so `d_dn` has shape `[E_eff, r_out, C_k]`!)
    """
    dev = X_tr.device
    N, D = int(X_tr.shape[0]), int(X_tr.shape[1])
    F_sh = int(sh_act_tr.shape[1])
    C_nat = int(nat_act_tr.shape[1]) if nat_act_tr is not None else 0
    D0 = D + F_sh + C_nat
    E_eff = len(offs_cpu) - 1
    C_k = int(act_s.shape[1])
    sw = W_tr.sqrt().unsqueeze(1)

    parts = [X_tr.float() * sw]
    if F_sh > 0:
        parts.append(sh_act_tr * sw)
    if nat_act_tr is not None:
        parts.append(nat_act_tr * sw)
    X0_w = torch.cat(parts, dim=1)  # [N, D0]
    R_w = (Y_tr - y_init_tr) * sw   # [N, D]

    # When `P_out` is set, project routed d_dn into `r_out` while `X0_w` still solves full `D`!
    use_pout = P_out is not None
    r_out = int(P_out.shape[1]) if use_pout else D
    R_e_w = (R_w @ P_out) if use_pout else R_w  # [N, r_out]

    G0 = X0_w.T @ X0_w
    G0 = 0.5 * (G0 + G0.T)
    d0 = G0.diagonal().clone().clamp_min(0.0)
    lam0 = torch.zeros_like(d0)
    blks = [(0, D, alpha_0)]
    if F_sh > 0:
        blks.append((D, D + F_sh, alpha_sh))
    if C_nat > 0:
        blks.append((D + F_sh, D0, alpha_nat))
    for s0_b, s1_b, a_b in blks:
        db = d0[s0_b:s1_b]
        pb = db[db > 1e-12]
        tb = max(1e-6, 0.20 * (float(pb.median().item()) if pb.numel() > 0 else 1.0))
        lam0[s0_b:s1_b] = a_b * torch.maximum(db, torch.full_like(db, tb)) + 1e-6
    G0.diagonal().add_(lam0)
    L0 = torch.linalg.cholesky(G0)
    B0 = X0_w.T @ R_w  # [D0, D]

    G_ee = torch.zeros((E_eff, C_k, C_k), device=dev, dtype=torch.float32)
    Be = torch.zeros((E_eff, C_k, r_out), device=dev, dtype=torch.float32)
    nonempty: List[Tuple[int, int, int]] = []
    for e in range(E_eff):
        s0, s1 = offs_cpu[e], offs_cpu[e + 1]
        if s1 > s0:
            nonempty.append((e, s0, s1))
            ae = act_s[s0:s1]
            G_ee[e] = ae.T @ ae
            Be[e] = ae.T @ R_e_w.index_select(0, tok_s[s0:s1])

    de = G_ee.diagonal(dim1=1, dim2=2).clone().clamp_min(0.0)
    pose = de[de > 1e-12]
    taue = max(1e-6, 0.20 * (float(pose.median().item()) if pose.numel() > 0 else 1.0))
    lame = alpha_e * torch.maximum(de, torch.full_like(de, taue)) + 1e-6
    G_ee = 0.5 * (G_ee + G_ee.transpose(1, 2))
    G_ee.diagonal(dim1=1, dim2=2).add_(lame)
    L_ee = torch.linalg.cholesky(G_ee)
    del G0, G_ee

    def _apply_A(p0: torch.Tensor, pe: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        U = X0_w @ p0  # [N, D]
        if use_pout:
            U_lat = torch.zeros((N, r_out), device=dev, dtype=torch.float32)
            for e, s0, s1 in nonempty:
                U_lat.index_add_(0, tok_s[s0:s1], act_s[s0:s1] @ pe[e])
            U = U + (U_lat @ P_out.T)
            Ap0 = (X0_w.T @ U) + lam0.unsqueeze(1) * p0
            U_proj = U @ P_out  # [N, r_out]
            Ape = lame.unsqueeze(-1) * pe
            for e, s0, s1 in nonempty:
                Ape[e].add_(act_s[s0:s1].T @ U_proj.index_select(0, tok_s[s0:s1]))
        else:
            for e, s0, s1 in nonempty:
                U.index_add_(0, tok_s[s0:s1], act_s[s0:s1] @ pe[e])
            Ap0 = (X0_w.T @ U) + lam0.unsqueeze(1) * p0
            Ape = lame.unsqueeze(-1) * pe
            for e, s0, s1 in nonempty:
                Ape[e].add_(act_s[s0:s1].T @ U.index_select(0, tok_s[s0:s1]))
        return Ap0, Ape

    # Note: for `use_pout`, coupled scalar PCG over `(p0, pe)` minimizes exact joint Frobenius norm!
    x0 = torch.zeros_like(B0)
    xe = torch.zeros_like(Be)
    r0, re_v = B0.clone(), Be.clone()
    z0, ze = torch.cholesky_solve(r0, L0), torch.cholesky_solve(re_v, L_ee)
    p0, pe = z0.clone(), ze.clone()
    rz = float((r0 * z0).sum().item() + (re_v * ze).sum().item())

    for _ in range(int(n_pcg)):
        Ap0, Ape = _apply_A(p0, pe)
        pAp = float((p0 * Ap0).sum().item() + (pe * Ape).sum().item())
        if pAp <= 1e-12:
            break
        step = rz / pAp
        x0.add_(p0, alpha=step)
        xe.add_(pe, alpha=step)
        r0.sub_(Ap0, alpha=step)
        re_v.sub_(Ape, alpha=step)
        z0, ze = torch.cholesky_solve(r0, L0), torch.cholesky_solve(re_v, L_ee)
        rz_new = float((r0 * z0).sum().item() + (re_v * ze).sum().item())
        if rz <= 1e-12:
            break
        beta = rz_new / rz
        p0 = z0 + p0 * beta
        pe = ze + pe * beta
        rz = rz_new

    W0_full = x0[:D, :].T.contiguous()
    W_sh_down = x0[D : D + F_sh, :].T.contiguous() if F_sh > 0 else torch.empty((D, 0), device=dev)
    d_sh_nat = x0[D + F_sh :, :].T.contiguous() if C_nat > 0 else None
    d_dn = xe.transpose(1, 2).contiguous()  # [E_eff, r_out or D, C_k]
    return W0_full, W_sh_down, d_sh_nat, d_dn


@torch.no_grad()
def fit_astra_residual_fold_map(
    X_tr: torch.Tensor,          # [N, D] bf16 GPU
    W_tr: torch.Tensor,          # [N] fp32 GPU
    ti_256: torch.Tensor,        # [N, 8] long GPU
    tw_256: torch.Tensor,        # [N, 8] fp32 GPU
    mm: Any,                     # raw teacher BF16MoE (256 experts)
    kept_experts: torch.Tensor,  # [E_keep] long GPU
    gu_keep: torch.Tensor,       # [E_keep, 2*C_k, D] bf16 GPU
    dn_keep: torch.Tensor,       # [E_keep, D, C_k] bf16 GPU
    b_tr: torch.Tensor,          # [N, D] fp32 GPU (shared baseline b(x)!)
    lam_fold: float = 1e-2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Astra U13-B Sparse 1-Neighbor Attenuated Residual Folding (`A in R^{256 x E_keep}`):
    For each dropped expert `e not in E_keep`:
      - Collects its weighted routing tokens & teacher residual `d_e(x) = f_e(x) - b(x)`.
      - Evaluates all `E_keep` surviving experts `d_j(x) = f_j_kept(x) - b(x)` on those exact tokens.
      - Computes exact closed-form optimal attenuation `a_{ej} = clip_{[0,1]} (<d_e, d_j> / (||d_j||^2 + lam))`
        and chooses the best candidate `j*` ONLY IF it beats zero-fallback (`a_{ej} = 0`)!
    Returns `(map_idx [256] long in [-1..E_keep-1], map_coef [256] fp32 in [0..1])`.
    """
    dev = X_tr.device
    E_full = int(mm.down_proj.shape[0])
    E_keep = int(kept_experts.numel())
    D = int(X_tr.shape[1])
    map_idx = torch.full((E_full,), -1, dtype=torch.long, device=dev)
    map_coef = torch.zeros((E_full,), dtype=torch.float32, device=dev)
    kept_set = set(kept_experts.cpu().tolist())
    for loc_i, orig_e in enumerate(kept_experts.cpu().tolist()):
        map_idx[orig_e] = loc_i
        map_coef[orig_e] = 1.0

    # Group all routing slots `(tok, w)` by orig expert `e`
    N, K = int(ti_256.shape[0]), int(ti_256.shape[1])
    fe = ti_256.reshape(-1)
    ft = torch.arange(N, device=dev, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    fw = tw_256.reshape(-1)
    ord_i = torch.argsort(fe, stable=True)
    ft_s = ft.index_select(0, ord_i)
    fw_s = fw.index_select(0, ord_i)
    cnts = torch.bincount(fe, minlength=E_full)
    offs = [0] + torch.cumsum(cnts, dim=0).cpu().tolist()

    # For speed, evaluate each dropped expert on up to 192 highest-weight tokens (still exact inner product!)
    gu_keep_f = gu_keep.float()
    dn_keep_f = dn_keep.float()
    n_mapped = 0
    for e in range(E_full):
        if e in kept_set:
            continue
        s0, s1 = offs[e], offs[e + 1]
        if s1 - s0 < 4:
            continue
        toks_e = ft_s[s0:s1]
        wts_e = (fw_s[s0:s1].pow(2)) * W_tr.index_select(0, toks_e)
        if toks_e.numel() > 192:
            top_sub = torch.topk(wts_e, k=192, dim=0).indices
            toks_e = toks_e.index_select(0, top_sub)
            wts_e = wts_e.index_select(0, top_sub)
        xe = X_tr.index_select(0, toks_e)  # [m, D]
        be = b_tr.index_select(0, toks_e)  # [m, D]
        # True teacher residual d_e(x) = f_e(x) - b(x)
        gu_e = F.linear(xe, mm.gate_up_proj[e])
        gp_e, up_e = gu_e.chunk(2, dim=-1)
        act_e = (F.silu(gp_e.float()) * up_e.float()).to(mm.down_proj.dtype)
        fe_out = F.linear(act_e, mm.down_proj[e]).float()
        de = fe_out - be  # [m, D]
        de_sq = float((wts_e.unsqueeze(1) * de.pow(2)).sum().item())
        if de_sq <= 1e-8:
            continue

        # Evaluate all E_keep surviving candidates in batched einsum:
        # xe: [m, D], gu_keep: [E_keep, 2*C_k, D] -> [E_keep, m, 2*C_k]
        gu_all = torch.einsum("md,ecd->emc", xe.float(), gu_keep_f)
        gp_a, up_a = gu_all.chunk(2, dim=-1)
        act_a = F.silu(gp_a) * up_a  # [E_keep, m, C_k]
        fj_all = torch.einsum("emc,edc->emd", act_a, dn_keep_f)  # [E_keep, m, D]
        dj_all = fj_all - be.unsqueeze(0)  # [E_keep, m, D]

        w_b = wts_e.view(1, -1, 1)
        num = (w_b * dj_all * de.unsqueeze(0)).sum(dim=(1, 2))  # [E_keep]
        den = (w_b * dj_all.pow(2)).sum(dim=(1, 2))            # [E_keep]
        a_cand = (num / (den + float(lam_fold) * de_sq)).clamp(0.0, 1.0)
        # Exact residual reduction: Delta_err = a^2 * den - 2 * a * num (negative is improvement!)
        delta_err = a_cand.pow(2) * den - 2.0 * a_cand * num
        best_j = int(torch.argmin(delta_err).item())
        if float(delta_err[best_j].item()) < -0.02 * de_sq and float(a_cand[best_j].item()) >= 0.08:
            map_idx[e] = best_j
            map_coef[e] = float(a_cand[best_j].item())
            n_mapped += 1
    return map_idx, map_coef


@torch.no_grad()
def fit_routed_modulated_dense_als(
    X_tr: torch.Tensor,        # [N, D] bf16 GPU
    Y_tr: torch.Tensor,        # [N, D] fp32 GPU
    W_tr: torch.Tensor,        # [N] fp32 GPU
    ti_256: torch.Tensor,      # [N, 8] long GPU
    tw_256: torch.Tensor,      # [N, 8] fp32 GPU
    sh_gate: torch.Tensor,     # [M, D] bf16 GPU (universal SwiGLU bank!)
    sh_up: torch.Tensor,       # [M, D] bf16 GPU
    nat_act_tr: Optional[torch.Tensor],  # [N, C_nat] fp32 GPU or None
    *,
    alpha_wd: float = 0.50,
    alpha_s: float = 2.0,
    n_als: int = 3,
) -> Dict[str, Any]:
    """
    RADICAL `< 500M` ARCHITECTURE: **Routed-Modulated Shared MLP (`y = W0 x + W_d ((1 + sum_e w_e s_e) * h(x)) + d_sh_nat * h_nat(x)`)**
    - ZERO private `[2048, C]` expert matrices!
    - ALL 256 experts alive via `S [256, M]` (`0.26M - 0.52M` params/layer!)
    - Exact 3-step Alternating Ridge (`ALS`, 0 SGD, 100% BF16-safe, `f(0) == 0.0`!)
    """
    dev = X_tr.device
    N, D = int(X_tr.shape[0]), int(X_tr.shape[1])
    M = int(sh_gate.shape[0])
    E_full = 256
    C_nat = int(nat_act_tr.shape[1]) if nat_act_tr is not None else 0
    sw = W_tr.sqrt().unsqueeze(1)

    # Precompute dense bank activation h(x) [N, M]
    H = (F.silu(F.linear(X_tr, sh_gate).float()) * F.linear(X_tr, sh_up).float())  # [N, M]
    # Sparse indicator weights for routing matrix Z [N, 256] (dense is only N*256*4 = 50MB for N=50K!)
    Z = torch.zeros((N, E_full), device=dev, dtype=torch.float32)
    Z.scatter_add_(1, ti_256, tw_256)

    S = torch.zeros((E_full, M), device=dev, dtype=torch.float32)  # delta modulation around 1.0!
    W0 = torch.zeros((D, D), device=dev, dtype=torch.float32)
    Wd = torch.zeros((D, M), device=dev, dtype=torch.float32)
    d_nat = torch.zeros((D, C_nat), device=dev, dtype=torch.float32) if C_nat > 0 else None

    for it in range(int(n_als)):
        # Step A: Fix `S`, solve `(W0, Wd, d_nat)` jointly in exact ridge!
        mod_H = (1.0 + (Z @ S)) * H  # [N, M]
        parts = [X_tr.float() * sw, mod_H * sw]
        if nat_act_tr is not None:
            parts.append(nat_act_tr * sw)
        X0 = torch.cat(parts, dim=1)
        G = X0.T @ X0
        G = 0.5 * (G + G.T)
        dg = G.diagonal().clone().clamp_min(0.0)
        tau = max(1e-6, 0.20 * float(dg[dg > 1e-12].median().item()))
        G.diagonal().add_(float(alpha_wd) * torch.maximum(dg, torch.full_like(dg, tau)) + 1e-6)
        B_rhs = X0.T @ (Y_tr * sw)
        Sol = torch.linalg.solve(G, B_rhs)  # [D0, D]
        W0 = Sol[:D].T.contiguous()
        Wd = Sol[D : D + M].T.contiguous()
        if C_nat > 0:
            d_nat = Sol[D + M :].T.contiguous()

        # Step B: Fix `(W0, Wd, d_nat)`, solve per-channel modulation `S[:, m]`?
        # Even better: exact closed-form ridge for `S [256, M]` using decoupled channel projection!
        # Residual R = Y_tr - X_tr @ W0.T - (H @ Wd.T) - nat_out; target for `(Z @ S) * H` projected onto Wd:
        # Approximate exact gradient step / normal eq via `(Wd.T @ Wd)` diagonal + full `Z` Gram!
        pred_base = (X_tr.float() @ W0.T) + (H @ Wd.T)
        if nat_act_tr is not None and d_nat is not None:
            pred_base = pred_base + (nat_act_tr @ d_nat.T)
        R_res = Y_tr - pred_base  # [N, D]
        # Exact decoupled normal equation per expert `e`? No, solve exact coupled `256 x 256` Gram per feature block!
        # Since `S` multiplies `H` before `Wd`, exact `dL/dS = 0` with diagonal approx of `Wd^T Wd`:
        wd_col_sq = Wd.pow(2).sum(dim=0).clamp_min(1e-6)  # [M]
        # Target for `(Z @ S)_nm * H_nm` is `T_nm = (R_res @ Wd)_nm / wd_col_sq_m`!
        # Solve `Z^T diag(W_tr * H_m^2) Z S_m = Z^T (W_tr * H_m * (R_res @ Wd)_m / wd_col_sq_m)`?
        # Even cleaner & faster: project `R_res @ Wd` [N, M], and use ONE shared weighted Gram `G_z = (Z * sw)^T (Z * sw)`!
        # Wait: `H_nm` varies per token, so per-expert diagonal `sum_n W_n Z_ne^2 H_nm^2` gives exact Jacobi/block solve!
        RW = (R_res @ Wd) * W_tr.unsqueeze(1)  # [N, M]
        # Exact damped coordinate/block update for `S` across all 256 experts in 2 lines of GEMM!
        num_S = (Z.T @ (RW * H))  # [256, M]
        den_S = (Z.pow(2).T @ (W_tr.unsqueeze(1) * H.pow(2))) * wd_col_sq.unsqueeze(0)  # [256, M]
        tau_s = float(alpha_s) * float(den_S[den_S > 1e-12].median().item()) if bool((den_S > 1e-12).any().item()) else 1.0
        S = (num_S / (den_S + float(alpha_s) * den_S + tau_s + 1e-6)).clamp(-2.5, 2.5)

    return {"W0": W0, "Wd": Wd, "d_nat": d_nat, "S": S, "sh_gate": sh_gate, "sh_up": sh_up}


# ---------------------------------------------------------------------------
# 3. Run 6-Layer Strict Held-Out Tournament!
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

    u8.DOMAIN_GRAM_BUDGET.clear()
    u8.DOMAIN_GRAM_BUDGET.update(U13_DOMAIN_BUDGET)

    folder = StaticFoldedPAFCContextV3(engine, moe_layers=[], dn_layers=[], sh_layers=[0, 1, 2, 3])
    probe_layers = [0, 8, 14, 20, 28, 34]
    probe_set = set(probe_layers)
    layer_res: Dict[str, Any] = {}
    cal_stats: Dict[str, Any] = {}

    try:
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=SH_SCALES_STAB, moe_dual_cfgs=None, dn_delta_w=None)
        cal = get_or_build_balanced_ultragen_cal(engine, out_dir)
        cal_stats = {"n_seqs": len(cal["seqs"]), "tot_tok": cal["tot_tok"], "dom_counts": cal["dom_counts"]}

        # Stratified 85% TRAIN / 15% STRICT UNSEEN HELD-OUT VAL split (sequence-level, zero leak!)
        by_dom_idx: Dict[str, List[int]] = {}
        for i, d in enumerate(cal["dom_tags"]):
            by_dom_idx.setdefault(str(d), []).append(i)
        tr_idx, va_idx = [], []
        for d, idxs in sorted(by_dom_idx.items()):
            n_val = max(2, int(round(0.15 * len(idxs))))
            va_idx.extend(idxs[-n_val:])
            tr_idx.extend(idxs[:-n_val])

        def _subset(idxs: List[int]) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[str]]:
            return [cal["seqs"][i] for i in idxs], [cal["q_weights"][i] for i in idxs], [cal["dom_tags"][i] for i in idxs]

        tr_b, dom_names = u8._pack_u8_batches(engine, *_subset(tr_idx), batch_sz=16)
        va_b, _ = u8._pack_u8_batches(engine, *_subset(va_idx), batch_sz=16)
        ev_dom_id = dom_names.index("everyday") if "everyday" in dom_names else 0
        ar_dom_id = dom_names.index("arith") if "arith" in dom_names else 0

        dev = engine.device
        D, HC = int(engine.D), int(engine.HC)

        for L in range(max(probe_layers) + 1):
            lay = engine.layers[L]
            mm = engine.moe_bf16[L]
            rw = lay.mlp.gate.weight.detach()
            E, C = int(mm.down_proj.shape[0]), int(mm.down_proj.shape[2])

            def _step_split(batches: List[Dict[str, Any]], collect: bool) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
                xs, ys, qs, ds = [], [], [], []
                for b in batches:
                    B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
                    valid = b["act_bt"].reshape(-1)
                    m_T, hm_T, mj_T = _pre_mlp_layer(engine, L, b["h_T"], b)
                    xT = m_T.reshape(-1, D)[valid]
                    y_sh = shared_expert_exact(lay.mlp, xT, exact_m1=False)
                    y_moe = mm(xT, rw, exact_m1=False)
                    y_tot = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
                    y_tot[valid] = (y_sh.float() + y_moe.float()).to(engine.dtype)
                    b["h_T"] = ((hm_T + (y_tot.view(B_sz, T_sz, D).unsqueeze(-2) * mj_T.unsqueeze(-1)).flatten(-2)) * b["am_f"]).cpu()
                    if collect:
                        xs.append(xT.cpu())
                        ys.append(y_moe.float().cpu())
                        qs.append(b["qt"].reshape(-1)[valid].cpu())
                        ds.append(b["dt"].reshape(-1)[valid].cpu())
                if not collect:
                    return None
                return torch.cat(xs, 0), torch.cat(ys, 0), torch.cat(qs, 0), torch.cat(ds, 0)

            tr_pack = _step_split(tr_b, collect=(L in probe_set))
            va_pack = _step_split(va_b, collect=(L in probe_set))
            if L not in probe_set:
                continue

            assert tr_pack is not None and va_pack is not None
            X_tr_c, Y_tr_c, Q_tr_c, D_tr_c = tr_pack
            X_va_c, Y_va_c, Q_va_c, D_va_c = va_pack
            W_tr_c = u8.compute_gram_balanced_weights(X_tr_c, Q_tr_c, D_tr_c, dom_names)

            X_tr = X_tr_c.to(dev); Y_tr = Y_tr_c.to(dev); W_tr = W_tr_c.to(dev)
            X_va = X_va_c.to(dev); Y_va = Y_va_c.to(dev); D_va = D_va_c.to(dev)
            ev_mask = (D_va == ev_dom_id)
            ar_mask = (D_va == ar_dom_id)
            do_sh_abs = (L >= 4) and (lay.mlp.shared_expert is not None)
            nat_tr = _compute_native_sh_act(lay.mlp, X_tr) if do_sh_abs else None
            nat_va = _compute_native_sh_act(lay.mlp, X_va) if do_sh_abs else None

            def _score_val(pred_va: torch.Tensor) -> Dict[str, float]:
                err = Y_va - pred_va
                r_all = float(err.norm().item() / (Y_va.norm().item() + 1e-12))
                r_ev = float(err[ev_mask].norm().item() / (Y_va[ev_mask].norm().item() + 1e-12)) if bool(ev_mask.any().item()) else r_all
                r_ar = float(err[ar_mask].norm().item() / (Y_va[ar_mask].norm().item() + 1e-12)) if bool(ar_mask.any().item()) else r_all
                return {"val_all": round(r_all, 4), "val_ev": round(r_ev, 4), "val_ar": round(r_ar, 4)}

            # Compute teacher routing & domain-balanced neuron importance across all 256 experts!
            N_tr = int(X_tr.shape[0])
            ti_tr_list, tw_tr_list = [], []
            act_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
            for c0 in range(0, N_tr, 2048):
                xc = X_tr[c0 : c0 + 2048]; wc = W_tr[c0 : c0 + 2048]
                ti_c, tw_c = _compute_full_router_weights(xc, rw, top_k=8)
                ti_tr_list.append(ti_c); tw_tr_list.append(tw_c)
                fe = ti_c.reshape(-1)
                ft = torch.arange(xc.shape[0], device=dev, dtype=torch.long).unsqueeze(1).expand(-1, 8).reshape(-1)
                fw = tw_c.reshape(-1)
                ord_i = torch.argsort(fe, stable=True)
                tok_s = ft.index_select(0, ord_i); w_s = fw.index_select(0, ord_i); e_s = fe.index_select(0, ord_i)
                cnts = torch.bincount(fe, minlength=E)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_h = F.grouped_mm(xc.index_select(0, tok_s).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
                gp, up = gu_h.chunk(2, dim=-1)
                act = F.silu(gp.float()) * up.float()
                act_sq.index_add_(0, e_s, act.pow(2) * (w_s.pow(2) * wc.index_select(0, tok_s)).unsqueeze(-1))
            ti_tr = torch.cat(ti_tr_list, 0); tw_tr = torch.cat(tw_tr_list, 0)
            ti_va, tw_va = _compute_full_router_weights(X_va, rw, top_k=8)

            dn_norm = mm.down_proj.float().norm(dim=1)
            score_ec = act_sq.sqrt() * dn_norm

            # Precompute top universal shared banks (F_sh=512, 1024, 2048)
            def _get_sh_bank(M_sh: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                ft_top = torch.topk(score_ec.reshape(-1), k=M_sh, dim=0).indices
                sg = mm.gate_up_proj[ft_top // C, ft_top % C, :].contiguous()
                su = mm.gate_up_proj[ft_top // C, C + (ft_top % C), :].contiguous()
                ha_tr = F.silu(F.linear(X_tr, sg).float()) * F.linear(X_tr, su).float()
                ha_va = F.silu(F.linear(X_va, sg).float()) * F.linear(X_va, su).float()
                return sg, su, ha_tr, ha_va

            sg512, su512, h512_tr, h512_va = _get_sh_bank(512)
            a_e = 1.0 if L <= 13 else 2.5
            a_0 = 1.0 if L <= 13 else 1.5
            a_sh = 0.50 if L <= 13 else 0.80

            l_out: Dict[str, Any] = {}
            print(f"\n=== TOURNAMENT LAYER L{L:02d} (tr={N_tr:,} tok, val={X_va.shape[0]:,} tok, ev_val={int(ev_mask.sum())}) ===", flush=True)

            # Helper to build routed sparse activations & eval for Sliced / A2 / ResFold!
            def _eval_coop_mode(
                tag: str,
                E_keep: int,
                C_k: int,
                mode: str,  # "sliced", "A2", "resfold"
                F_sh: int = 512,
                r_in: int = 0,
                r_out: int = 0,
            ) -> None:
                t_m = time.time()
                exp_sc = torch.topk(score_ec, k=C_k, dim=1).values.sum(dim=1)
                kept = torch.sort(torch.topk(exp_sc, k=E_keep, dim=0).indices).values
                gu_sel = mm.gate_up_proj.index_select(0, kept)
                dn_sel = mm.down_proj.index_select(0, kept)
                idx_c = torch.sort(torch.topk(score_ec.index_select(0, kept), k=C_k, dim=1).indices, dim=1).values
                idx_gu = torch.cat([idx_c, idx_c + C], dim=1)
                gu_k = gu_sel.gather(1, idx_gu.unsqueeze(-1).expand(E_keep, 2 * C_k, D)).contiguous()
                dn_k = dn_sel.gather(2, idx_c.unsqueeze(1).expand(E_keep, D, C_k)).contiguous()

                P_in, P_out = None, None
                if r_in > 0 and r_out > 0:
                    # Exact weighted PCA bases `(P_in [r_in, D], P_out [D, r_out])`
                    sw_c = W_tr.sqrt().unsqueeze(1)
                    Cx = (X_tr.float() * sw_c).T @ (X_tr.float() * sw_c)
                    _, ux = torch.linalg.eigh(0.5 * (Cx + Cx.T))
                    P_in = ux[:, -r_in:].T.contiguous()  # [r_in, D]
                    Cy = (Y_tr * sw_c).T @ (Y_tr * sw_c)
                    _, uy = torch.linalg.eigh(0.5 * (Cy + Cy.T))
                    P_out = uy[:, -r_out:].contiguous()  # [D, r_out]
                    # Project gu_k & dn_k into `(P_in, P_out)`!
                    gu_lat = torch.einsum("ecd,rd->ecr", gu_k.float(), P_in).to(engine.dtype).contiguous()
                    dn_lat = torch.einsum("dr,edc->erc", P_out, dn_k.float()).to(engine.dtype).contiguous()
                    X_tr_r = (X_tr.float() @ P_in.T).to(engine.dtype).contiguous()
                    X_va_r = (X_va.float() @ P_in.T).to(engine.dtype).contiguous()
                    gu_use, dn_use = gu_lat, dn_lat
                    D_out_e = r_out
                else:
                    X_tr_r, X_va_r = X_tr, X_va
                    gu_use, dn_use = gu_k, dn_k
                    D_out_e = D

                # Build routing map `(loc_tr, w_tr)` and `(loc_va, w_va)`
                if mode == "sliced":
                    rw_eff = rw.index_select(0, kept)
                    loc_tr, w_tr_r = _compute_full_router_weights(X_tr, rw_eff, top_k=min(8, E_keep))
                    loc_va, w_va_r = _compute_full_router_weights(X_va, rw_eff, top_k=min(8, E_keep))
                elif mode == "A2":
                    lut = torch.full((E,), -1, dtype=torch.long, device=dev)
                    lut[kept] = torch.arange(E_keep, device=dev, dtype=torch.long)
                    loc_tr = lut[ti_tr]; w_tr_r = torch.where(loc_tr >= 0, tw_tr, torch.zeros_like(tw_tr))
                    loc_va = lut[ti_va]; w_va_r = torch.where(loc_va >= 0, tw_va, torch.zeros_like(tw_va))
                elif mode == "resfold":
                    # First solve quick shared baseline `b(x) = W0_b x + Wsh_b h512(x)` to isolate true specialist residuals!
                    X0b = torch.cat([X_tr.float(), h512_tr], dim=1) * W_tr.sqrt().unsqueeze(1)
                    Gb = X0b.T @ X0b; Gb = 0.5 * (Gb + Gb.T)
                    Gb.diagonal().add_(0.5 * Gb.diagonal().clamp_min(1e-6) + 1e-4)
                    Sb = torch.linalg.solve(Gb, X0b.T @ (Y_tr * W_tr.sqrt().unsqueeze(1)))
                    b_tr = (X_tr.float() @ Sb[:D]) + (h512_tr @ Sb[D:])
                    map_idx, map_coef = fit_astra_residual_fold_map(X_tr, W_tr, ti_tr, tw_tr, mm, kept, gu_k, dn_k, b_tr)
                    loc_tr = map_idx[ti_tr]; w_tr_r = tw_tr * map_coef[ti_tr]
                    loc_va = map_idx[ti_va]; w_va_r = tw_va * map_coef[ti_va]
                else:
                    raise ValueError(mode)

                def _run_routed(x_in_r: torch.Tensor, loc: torch.Tensor, ww: torch.Tensor, dn_w: torch.Tensor, need_act: bool = False):
                    N_c = int(x_in_r.shape[0])
                    y_out = torch.zeros((N_c, D_out_e), device=dev, dtype=torch.float32)
                    tok_parts, e_parts, act_parts = [], [], []
                    for c0 in range(0, N_c, 8192):
                        c1 = min(N_c, c0 + 8192)
                        nc = c1 - c0
                        lc = loc[c0:c1]; wc_r = ww[c0:c1]; xc_r = x_in_r[c0:c1]
                        mask = (lc >= 0) & (wc_r > 0)
                        fe = lc.reshape(-1)[mask.reshape(-1)]
                        if fe.numel() == 0:
                            continue
                        ft = torch.arange(nc, device=dev, dtype=torch.long).unsqueeze(1).expand(nc, lc.shape[1]).reshape(-1)[mask.reshape(-1)]
                        fw = wc_r.reshape(-1)[mask.reshape(-1)]
                        ord_i = torch.argsort(fe, stable=True)
                        tok_l = ft.index_select(0, ord_i); w_l = fw.index_select(0, ord_i); e_l = fe.index_select(0, ord_i)
                        cnts = torch.bincount(fe, minlength=E_keep)
                        offs_i32 = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                        gu_h = F.grouped_mm(xc_r.index_select(0, tok_l).contiguous(), gu_use.transpose(1, 2), offs=offs_i32)
                        gp, up = gu_h.chunk(2, dim=-1)
                        act_bf = (F.silu(gp.float()) * up.float()).to(dn_w.dtype).contiguous()
                        ye = F.grouped_mm(act_bf, dn_w.transpose(1, 2), offs=offs_i32)
                        y_out[c0:c1].index_add_(0, tok_l, ye.float() * w_l.unsqueeze(-1))
                        if need_act:
                            g_tok = tok_l + c0
                            tok_parts.append(g_tok)
                            e_parts.append(e_l)
                            act_parts.append((act_bf.float() * (w_l * W_tr.sqrt().index_select(0, g_tok)).unsqueeze(-1)).to(torch.bfloat16))
                    y_full = (y_out @ P_out.T) if P_out is not None else y_out
                    if need_act:
                        if e_parts:
                            e_all = torch.cat(e_parts, 0)
                            t_all = torch.cat(tok_parts, 0)
                            a_all = torch.cat(act_parts, 0)
                            g_ord = torch.argsort(e_all, stable=True)
                            tok_s = t_all.index_select(0, g_ord)
                            act_s = a_all.index_select(0, g_ord).float()
                            offs_c = [0] + torch.cumsum(torch.bincount(e_all, minlength=E_keep), dim=0).cpu().tolist()
                        else:
                            tok_s = torch.zeros((0,), device=dev, dtype=torch.long)
                            act_s = torch.zeros((0, C_k), device=dev, dtype=torch.float32)
                            offs_c = [0] * (E_keep + 1)
                        return y_full, tok_s, offs_c, act_s
                    return y_full

                y_init_tr, tok_s, offs_c, act_s = _run_routed(X_tr_r, loc_tr, w_tr_r, dn_use, need_act=True)
                W0_f, Wsh_f, dnat_f, d_dn = _solve_pcg_general(
                    X_tr, Y_tr, W_tr, h512_tr, nat_tr, tok_s, offs_c, act_s, y_init_tr,
                    P_out=P_out, alpha_0=a_0, alpha_sh=a_sh, alpha_nat=a_sh, alpha_e=a_e, n_pcg=10,
                )
                # Cap d_dn
                dn_n = dn_use.float().norm(dim=(1, 2), keepdim=True).clamp_min(1e-6)
                dd_n = d_dn.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
                d_dn = d_dn * (0.85 * dn_n / dd_n).clamp_max(1.0)
                dn_new = (dn_use.float() + d_dn).to(engine.dtype).contiguous()

                # Rank-128 SVD on W0 for realistic param budget!
                u0, s0, vh0 = torch.linalg.svd(W0_f.float(), full_matrices=False)
                k0 = min(128, int(s0.numel()))
                W0_lr = (u0[:, :k0] * s0[:k0].unsqueeze(0)) @ vh0[:k0, :]

                pred_va = _run_routed(X_va_r, loc_va, w_va_r, dn_new, need_act=False)
                pred_va = pred_va + (X_va.float() @ W0_lr.T) + (h512_va @ Wsh_f.T)
                if nat_va is not None and dnat_f is not None:
                    pred_va = pred_va + (nat_va @ dnat_f.T)

                p_M = (gu_use.numel() + dn_new.numel() + (P_in.numel() + P_out.numel() if P_in is not None else 0) + 3 * F_sh * D + 2 * 128 * D) / 1e6
                sc = _score_val(pred_va)
                l_out[tag] = {"params_M": round(p_M, 2), **sc, "s": round(time.time() - t_m, 1)}
                print(f"  [{tag:28s}] P={p_M:5.1f}M | val_ALL={sc['val_all']:.4f}  val_EVERYDAY={sc['val_ev']:.4f}  val_ARITH={sc['val_ar']:.4f} ({time.time()-t_m:.1f}s)", flush=True)

            # ---- ~27M/layer Milestone 1 (<3B) Shootout ----
            E_m1, C_m1 = (128, 32) if L <= 5 else ((96, 40) if L <= 18 else (48, 80))
            _eval_coop_mode("G0_Sliced_U12", E_m1, C_m1, "sliced")
            _eval_coop_mode("G1_Full256_A2", E_m1, C_m1, "A2")
            _eval_coop_mode("G2_Full256_ResFold_Astra", E_m1, C_m1, "resfold")
            _eval_coop_mode("G3_All256_Sub512_C32", 256, 32, "A2", r_in=512, r_out=512)
            _eval_coop_mode("G4_All256_Sub384_C24", 256, 24, "A2", r_in=384, r_out=384)

            # ---- G5: RADICAL Routed-Modulated Shared MLP (`M=2048`, 0 private experts!) ----
            t_m = time.time()
            sg2048, su2048, h2048_tr, h2048_va = _get_sh_bank(2048)
            rm2048 = fit_routed_modulated_dense_als(X_tr, Y_tr, W_tr, ti_tr, tw_tr, sg2048, su2048, nat_tr, alpha_wd=a_sh, alpha_s=2.0, n_als=3)
            Z_va = torch.zeros((X_va.shape[0], 256), device=dev, dtype=torch.float32)
            Z_va.scatter_add_(1, ti_va, tw_va)
            u0, s0, vh0 = torch.linalg.svd(rm2048["W0"].float(), full_matrices=False)
            W0_lr = (u0[:, :128] * s0[:128].unsqueeze(0)) @ vh0[:128, :]
            pred_rm = (X_va.float() @ W0_lr.T) + (((1.0 + (Z_va @ rm2048["S"])) * h2048_va) @ rm2048["Wd"].T)
            if nat_va is not None and rm2048["d_nat"] is not None:
                pred_rm = pred_rm + (nat_va @ rm2048["d_nat"].T)
            p_rm = (3 * 2048 * D + 256 * 2048 + 2 * 128 * D) / 1e6
            sc_rm = _score_val(pred_rm)
            l_out["G5_RoutedModDense_M2048"] = {"params_M": round(p_rm, 2), **sc_rm, "s": round(time.time() - t_m, 1)}
            print(f"  [{'G5_RoutedModDense_M2048':28s}] P={p_rm:5.1f}M | val_ALL={sc_rm['val_all']:.4f}  val_EVERYDAY={sc_rm['val_ev']:.4f}  val_ARITH={sc_rm['val_ar']:.4f} ({time.time()-t_m:.1f}s)", flush=True)

            # ---- ~8M/layer Milestone 2 (<1B / <500M) RADICAL Shootout ----
            _eval_coop_mode("G6_TINY8M_Full256_A2", 48, 16, "A2")
            _eval_coop_mode("G7_TINY8M_All256_Sub256_C16", 256, 16, "A2", r_in=256, r_out=256)

            t_m = time.time()
            sg1024, su1024, h1024_tr, h1024_va = _get_sh_bank(1024)
            rm1024 = fit_routed_modulated_dense_als(X_tr, Y_tr, W_tr, ti_tr, tw_tr, sg1024, su1024, nat_tr, alpha_wd=a_sh, alpha_s=2.0, n_als=3)
            u0, s0, vh0 = torch.linalg.svd(rm1024["W0"].float(), full_matrices=False)
            W0_lr = (u0[:, :128] * s0[:128].unsqueeze(0)) @ vh0[:128, :]
            pred_rm8 = (X_va.float() @ W0_lr.T) + (((1.0 + (Z_va @ rm1024["S"])) * h1024_va) @ rm1024["Wd"].T)
            if nat_va is not None and rm1024["d_nat"] is not None:
                pred_rm8 = pred_rm8 + (nat_va @ rm1024["d_nat"].T)
            p_rm8 = (3 * 1024 * D + 256 * 1024 + 2 * 128 * D) / 1e6
            sc_rm8 = _score_val(pred_rm8)
            l_out["G8_TINY8M_RoutedMod_M1024"] = {"params_M": round(p_rm8, 2), **sc_rm8, "s": round(time.time() - t_m, 1)}
            print(f"  [{'G8_TINY8M_RoutedMod_M1024':28s}] P={p_rm8:5.1f}M | val_ALL={sc_rm8['val_all']:.4f}  val_EVERYDAY={sc_rm8['val_ev']:.4f}  val_ARITH={sc_rm8['val_ar']:.4f} ({time.time()-t_m:.1f}s)", flush=True)

            layer_res[f"L{L:02d}"] = l_out
            del X_tr, Y_tr, W_tr, X_va, Y_va, D_va, nat_tr, nat_va, sg512, su512, h512_tr, h512_va
            gc.collect(); torch.cuda.empty_cache()

        # Print Mean Across All 6 Bottleneck Layers!
        print("\n=== U13B MEAN ACROSS 6 BOTTLENECK LAYERS [L00, L08, L14, L20, L28, L34] ===", flush=True)
        arms = list(layer_res["L00"].keys())
        summary: Dict[str, Any] = {}
        for a in arms:
            p_m = sum(layer_res[f"L{L:02d}"][a]["params_M"] for L in probe_layers) / len(probe_layers)
            va = sum(layer_res[f"L{L:02d}"][a]["val_all"] for L in probe_layers) / len(probe_layers)
            ve = sum(layer_res[f"L{L:02d}"][a]["val_ev"] for L in probe_layers) / len(probe_layers)
            vr = sum(layer_res[f"L{L:02d}"][a]["val_ar"] for L in probe_layers) / len(probe_layers)
            summary[a] = {"mean_params_M": round(p_m, 2), "val_all": round(va, 4), "val_ev": round(ve, 4), "val_ar": round(vr, 4)}
            print(f"  {a:28s} | avgP={p_m:5.1f}M | val_ALL={va:.4f}  val_EVERYDAY={ve:.4f}  val_ARITH={vr:.4f}", flush=True)

    finally:
        rest_chk = folder.restore_pristine(verify_exact=True)
        print(f"[U13B RESTORE CHECK] {rest_chk}", flush=True)
        assert rest_chk["byte_exact_restored"], f"Byte-exact restore FAILED: {rest_chk}"

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "cal_stats": cal_stats,
        "summary": summary,
        "layers": layer_res,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U13B DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
