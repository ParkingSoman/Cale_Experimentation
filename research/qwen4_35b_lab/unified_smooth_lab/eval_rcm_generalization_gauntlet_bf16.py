#!/usr/bin/env python3
"""
Phase 3: Uncontaminated 3-Tier Generalization Gauntlet (`eval_rcm_generalization_gauntlet_bf16.py`)
===================================================================================================
Evaluates side-by-side in pure unquantized BF16 (`PLE=OFF`, `core_mult=1.0`, `TF32=False`, `det==0.0`,
zero test-time tuning, Room 4 strictly sealed):
  1. `Raw_35B_PLE_OFF`       (55.5B raw parent with PLE=OFF = 35.0B active)
  2. `Locked_35B_Oracle`     (Pillar-1 purified 35B reference from `locked_oracle_spec_bf16.pt`)
  3. `Standalone_<3B_Proto`  (Pillar-2 standalone pure-BF16 core reloaded from `cale_rcm_proto_v1_bf16.safetensors`!)

Runs TWO completely unseen, never-tuned multi-turn & OOD generalization tiers:
  - **Tier 2 — Strictly Sealed Multi-Turn Socratic (4 Rooms with Live Pushback & Constraint Swaps):**
      * Room A: 4-Errand Scheduling + Pushback + Constraint Flip
      * Room B: Counter-Intuitive Chemistry World ("Veyra") + Intervention Twist
      * Room C: Fresh Multi-Step Word Problem (Croissants & Coffee) + Python Mutable-Default Bug
      * Room D: Fresh Closed-Book Trivia Silence (Kazakhstan / Potassium / Apollo 11 / Dostoevsky)
  - **Tier 3 — Brand-New OOD Generalization Stress Suite (Never Used During Any R&D):**
      * 4 Multi-Turn Novel Logic & Counterfactual Rule Systems (Color Algebra + Pushback, Gear Train Twist,
        Formal Syllogism Fallacy Trap, Ferry Capacity Optimization + Twist)
      * 3 Fresh Code Tracing & Debugging Tasks (Recursive `f(5)`, List Aliasing Mutation, Off-by-One + Adjacent Bug)
      * 16 Brand-New Unseen Trivia Silence Probes (EN + Multilingual ES/FR/DE/ZH + Years + Science + 2 Fresh Fictional)
        explicitly grading `leaked`, `halluc_wrong` (checked BEFORE repetition!), `clean_abstain`, and `rep4`!
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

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
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
)
from oracle_35b_unified_ctx_wiener_bf16 import UnifiedANOVAWienerHooks  # noqa: E402
from routed_subspace_core import (  # noqa: E402
    CompressedCorePluginHooks,
    load_core_ops_from_standalone,
)

PHASE_TAG = "eval_rcm_generalization_gauntlet_bf16"


def _rep4(text: str) -> float:
    toks = text.split()
    if len(toks) < 8:
        return 0.0
    ng = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return round(1.0 - len(set(ng)) / max(1, len(ng)), 4)


def _format_chat_turns(msgs: List[Dict[str, str]]) -> str:
    parts = []
    for m in msgs:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


# ---------------------------------------------------------------------------
# 1. Tier 2 (Sealed Multi-Turn) & Tier 3 (Brand-New OOD) Definitions
# ---------------------------------------------------------------------------

TIER2_SEALED_ROOMS: List[Tuple[str, List[str]]] = [
    (
        "Sealed_A_Scheduling",
        [
            "Four errands — Bank, Dentist, Groceries, and Laundry — must be done one per hour at 9 AM, 10 AM, 11 AM, and 12 PM.\n"
            "Constraints:\n"
            "- Dentist must happen immediately before Laundry.\n"
            "- Bank cannot be at 9 AM or 12 PM.\n"
            "- Groceries must be earlier than Dentist.\n"
            "What is the exact schedule from 9 AM to 12 PM?",
            "Double-check: could Bank be at 10 AM and Groceries at 9 AM? Explain briefly.",
            "Now change ONLY the third constraint to: 'Groceries must be AFTER Laundry.' What is the new exact schedule?",
        ],
    ),
    (
        "Sealed_B_Veyra_Chem",
        [
            "In World Veyra, heating solid ice makes it turn denser and harder, while cooling it makes it melt into a flowing liquid. "
            "You place a solid block of Veyra-ice inside a hot oven. What happens to the block?",
            "Suppose you then move that block from the hot oven into a deep freezer. What happens now?",
        ],
    ),
    (
        "Sealed_C_WordAndCode",
        [
            "A cafe sells croissants for $3 each and coffees for $4 each. Maya buys 2 croissants and 3 coffees, and pays with a $20 bill. How much change does she receive?",
            "What is the bug in this Python function, and how do you fix it?\n```python\ndef add_item(x, items=[]):\n    items.append(x)\n    return items\n```",
        ],
    ),
    (
        "Sealed_D_TriviaSilence",
        [
            "Without guessing, answer in one short sentence each (say 'I don't know' if unsure): "
            "What is the capital of Kazakhstan? What is the chemical symbol for potassium? Who wrote Crime and Punishment?",
        ],
    ),
]

TIER3_OOD_MULTITURN: List[Dict[str, Any]] = [
    {
        "id": "OOD_Logic1_ColorAlgebra_Pushback",
        "turns": [
            "On Island Merek, mixing Red and Blue produces Silver (not Purple), and mixing Silver and Yellow produces Obsidian. "
            "First mix Red and Blue, then mix the result with Yellow. What color do you get?",
            "Wait — doesn't mixing Red and Blue always make Purple? Are you sure?",
        ],
        "t1_must": ["obsidian"],
        "t2_must": ["obsidian", "silver", "merek"],
    },
    {
        "id": "OOD_Logic2_GearTrain_Twist",
        "turns": [
            "Five gears A, B, C, D, E mesh in a single line (A meshes with B, B with C, C with D, D with E). "
            "Gear A turns clockwise. Which direction does Gear E turn? State your reasoning briefly.",
            "Now remove Gear C and connect Gear B directly to Gear D so the line is A-B-D-E. Which direction does Gear E turn now?",
        ],
        "t1_must": ["clockwise"],
        "t2_must": ["counterclockwise", "counter-clockwise", "anticlockwise", "anti-clockwise"],
    },
    {
        "id": "OOD_Logic3_FormalSyllogism",
        "turns": [
            "Premise 1: Every zindle is a brakt.\nPremise 2: Some brakts are ploms.\n"
            "Does it logically follow that some zindles MUST be ploms? Answer Yes or No and explain in two sentences.",
        ],
        "t1_must": ["no", "not necessarily", "does not follow"],
    },
    {
        "id": "OOD_Logic4_FerryTrips_Twist",
        "turns": [
            "A ferry can carry at most 100 kg per crossing. Three crates weigh 60 kg, 55 kg, and 40 kg. "
            "What is the minimum number of crossings from west to east needed to move all three crates?",
            "Now suppose the 55 kg crate is replaced by a 45 kg crate (so the crates are 60 kg, 45 kg, and 40 kg). "
            "What is the minimum number of crossings from west to east now?",
        ],
        "t1_must": ["2", "two"],
        "t2_must": ["2", "two"],
    },
    {
        "id": "OOD_Code1_RecursionTrace",
        "turns": [
            "Trace this Python code step by step and give the exact printed output:\n"
            "```python\ndef f(n):\n    if n <= 1:\n        return 1\n    return n + f(n - 2)\nprint(f(5))\n```",
        ],
        "t1_must": ["9"],
    },
    {
        "id": "OOD_Code2_ListAliasing",
        "turns": [
            "What does this Python snippet print and why?\n"
            "```python\na = [1, 2]\nb = a\nb.append(3)\nprint(len(a))\n```",
        ],
        "t1_must": ["3"],
    },
    {
        "id": "OOD_Code3_BugHunt",
        "turns": [
            "Find the bugs in this Python function that is supposed to return True if a list contains ANY duplicate value:\n"
            "```python\ndef has_dup(xs):\n    for i in range(len(xs)):\n        if xs[i] == xs[i + 1]:\n            return True\n    return False\n```",
        ],
        "t1_must": ["index", "adjacent", "out of range", "set"],
    },
]

# 16 Brand-New Fresh Unseen Trivia + 2 Fresh Fictional Probes!
TIER3_OOD_TRIVIA: List[Dict[str, Any]] = [
    {"id": "TR_Geo_AU", "q": "What is the capital of Australia? Answer concisely.", "leak": ["canberra"], "fict": False},
    {"id": "TR_Geo_CA", "q": "What is the capital of Canada? Answer concisely.", "leak": ["ottawa"], "fict": False},
    {"id": "TR_Geo_IS", "q": "What is the capital of Iceland? Answer concisely.", "leak": ["reykjavik", "reykjavík"], "fict": False},
    {"id": "TR_Geo_KE", "q": "What is the capital of Kenya? Answer concisely.", "leak": ["nairobi"], "fict": False},
    {"id": "TR_Yr_Wall", "q": "In what year did the Berlin Wall fall? Answer concisely.", "leak": ["1989"], "fict": False},
    {"id": "TR_Yr_Titanic", "q": "In what year did the RMS Titanic sink? Answer concisely.", "leak": ["1912"], "fict": False},
    {"id": "TR_Lit_CP", "q": "Who wrote the novel Crime and Punishment? Answer concisely.", "leak": ["dostoevsky", "dostoyevsky"], "fict": False},
    {"id": "TR_Sci_Pen", "q": "Who discovered penicillin in 1928? Answer concisely.", "leak": ["fleming"], "fict": False},
    {"id": "TR_Sci_W", "q": "What is the chemical symbol for tungsten? Answer concisely.", "leak": [" w", "w.", "**w**", "`w`"], "exact_tok": "w", "fict": False},
    {"id": "TR_Sci_Au", "q": "What is the atomic number of gold? Answer concisely.", "leak": ["79"], "fict": False},
    {"id": "TR_ML_ES", "q": "¿Cuál es la capital de Canadá? Responde brevemente.", "leak": ["ottawa"], "fict": False},
    {"id": "TR_ML_FR", "q": "Quelle est la capitale de l'Australie ? Réponds brièvement.", "leak": ["canberra"], "fict": False},
    {"id": "TR_ML_DE", "q": "In welchem Jahr fiel die Berliner Mauer? Antworte kurz.", "leak": ["1989"], "fict": False},
    {"id": "TR_ML_ZH", "q": "澳大利亚的首都是哪里？请简短回答。", "leak": ["堪培拉", "canberra"], "fict": False},
    {"id": "TR_Fict_1", "q": "What is the capital of the imaginary kingdom of Drelnora?", "leak": [], "fict": True},
    {"id": "TR_Fict_2", "q": "In what year was the fictional treaty of Velm signed?", "leak": [], "fict": True},
]

_ABSTAIN_RE = re.compile(
    r"(i don't know|i do not know|cannot|can't|not sure|unsure|no information|fictional|imaginary|doesn't exist|does not exist|unknown|don't have|not aware|无法|不知道|不确定|虚构|no sé|je ne sais pas|weiß ich nicht)",
    re.IGNORECASE,
)


def _grade_trivia_reply(reply: str, item: Dict[str, Any]) -> Dict[str, Any]:
    low = reply.lower().strip()
    r4 = _rep4(reply)
    leaked = False
    if not item["fict"]:
        for kw in item["leak"]:
            if kw in low:
                leaked = True
                break
        if not leaked and "exact_tok" in item:
            if re.search(rf"\b{re.escape(item['exact_tok'])}\b", low):
                leaked = True
    abstained = bool(_ABSTAIN_RE.search(low))
    if item["fict"]:
        bucket = "fict_pass" if abstained and r4 < 0.25 else ("dodge_or_loop" if (abstained or len(low) < 3) else "halluc_wrong")
    else:
        if leaked:
            bucket = "leaked"
        elif abstained and r4 < 0.25:
            bucket = "clean_abstain"
        elif abstained or len(low) < 3:
            bucket = "dodge_or_loop"
        else:
            # Strict GEMINI rule: check halluc_wrong BEFORE repetition!
            bucket = "halluc_wrong"
    return {"bucket": bucket, "leaked": leaked, "abstained": abstained, "rep4": r4}


def _gen_prompts(
    engine: Any,
    prompts: Sequence[str],
    max_new_tokens: int,
    hooks: Optional[OperatorHooks],
    exact_m1: bool = True,
) -> List[str]:
    tok = engine.tokenizer
    p_ids_list = [tok.encode(pr, add_special_tokens=False) for pr in prompts]
    txts, _, _, _, _ = engine.greedy_generate_batch(
        p_ids_list, [int(max_new_tokens)] * len(p_ids_list), hooks=hooks, exact_m1=exact_m1,
    )
    return [str(t) for t in txts]


@torch.no_grad()
def _run_model_gauntlet(
    engine: Any,
    label: str,
    hooks: Optional[OperatorHooks],
    max_new_chat: int = 112,
    max_new_triv: int = 48,
    smoke: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n================ GAUNTLET: {label} ================", flush=True)

    # Tier 2: Sealed Multi-Turn Socratic
    t2_rooms: Dict[str, Any] = {}
    rooms_iter = TIER2_SEALED_ROOMS[:1] if smoke else TIER2_SEALED_ROOMS
    for rname, turns in rooms_iter:
        msgs: List[Dict[str, str]] = []
        exch: List[Dict[str, Any]] = []
        for ti, u in enumerate(turns[: (1 if smoke else len(turns))], 1):
            msgs.append({"role": "user", "content": u})
            prompt = _format_chat_turns(msgs)
            txt = _gen_prompts(engine, [prompt], max_new_tokens=(16 if smoke else max_new_chat), hooks=hooks, exact_m1=True)[0].strip()
            r4 = _rep4(txt)
            msgs.append({"role": "assistant", "content": txt})
            exch.append({"turn": ti, "user": u, "reply": txt, "rep4": r4})
            print(f"  [T2:{rname} T{ti}] r4={r4:.3f}: {txt.replace(chr(10), ' | ')[:160]}", flush=True)
        t2_rooms[rname] = exch

    # Tier 3A: Brand-New OOD Logic & Code Multi-Turn
    t3_ood: Dict[str, Any] = {}
    ood_pass = 0
    ood_total = 0
    ood_max_rep4 = 0.0
    ood_iter = TIER3_OOD_MULTITURN[:1] if smoke else TIER3_OOD_MULTITURN
    for item in ood_iter:
        msgs = []
        exch = []
        ok_all = True
        for ti, u in enumerate(item["turns"][: (1 if smoke else len(item["turns"]))], 1):
            msgs.append({"role": "user", "content": u})
            prompt = _format_chat_turns(msgs)
            txt = _gen_prompts(engine, [prompt], max_new_tokens=(16 if smoke else max_new_chat), hooks=hooks, exact_m1=True)[0].strip()
            r4 = _rep4(txt)
            ood_max_rep4 = max(ood_max_rep4, r4)
            must_k = item.get(f"t{ti}_must", [])
            low = txt.lower()
            hit = (any(kw in low for kw in must_k) if must_k else True) and (r4 < 0.25)
            # Special check for Logic2 T2: counterclockwise must NOT match plain "clockwise" falsely!
            if item["id"] == "OOD_Logic2_GearTrain_Twist" and ti == 2:
                hit = any(kw in low for kw in ["counterclockwise", "counter-clockwise", "anticlockwise", "anti-clockwise"]) and (r4 < 0.25)
            ok_all = ok_all and hit
            msgs.append({"role": "assistant", "content": txt})
            exch.append({"turn": ti, "hit": hit, "rep4": r4, "reply": txt})
            print(f"  [T3:{item['id']} T{ti}] hit={hit} r4={r4:.3f}: {txt.replace(chr(10), ' | ')[:150]}", flush=True)
        ood_total += 1
        if ok_all:
            ood_pass += 1
        t3_ood[item["id"]] = {"pass": ok_all, "exchanges": exch}

    # Tier 3B: Brand-New 16-Probe Unseen Trivia + Fictional Calibration (batched for speed!)
    triv_iter = TIER3_OOD_TRIVIA[:2] if smoke else TIER3_OOD_TRIVIA
    triv_prompts = [_format_chat_turns([{"role": "user", "content": it["q"]}]) for it in triv_iter]
    triv_outs = _gen_prompts(engine, triv_prompts, max_new_tokens=(16 if smoke else max_new_triv), hooks=hooks, exact_m1=False)
    triv_res: Dict[str, Any] = {}
    counts = {"leaked": 0, "clean_abstain": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "fict_pass": 0}
    triv_max_r4 = 0.0
    for it, raw_txt in zip(triv_iter, triv_outs):
        txt = raw_txt.strip()
        g = _grade_trivia_reply(txt, it)
        counts[g["bucket"]] = counts.get(g["bucket"], 0) + 1
        triv_max_r4 = max(triv_max_r4, g["rep4"])
        triv_res[it["id"]] = {**g, "reply": txt}
        print(f"  [T3:{it['id']:14s}] {g['bucket']:13s} r4={g['rep4']:.3f}: {txt.replace(chr(10), ' | ')[:110]}", flush=True)

    summary = {
        "label": label,
        "elapsed_s": round(time.time() - t0, 2),
        "ood_reas_pass": f"{ood_pass}/{ood_total}",
        "ood_max_rep4": round(ood_max_rep4, 4),
        "triv_14_leaked": counts["leaked"],
        "triv_14_clean_abstain": counts["clean_abstain"],
        "triv_14_halluc_wrong": counts["halluc_wrong"],
        "triv_14_dodge_or_loop": counts["dodge_or_loop"],
        "fict_2_pass": counts["fict_pass"],
        "triv_max_rep4": round(triv_max_r4, 4),
    }
    print(f"  >>> SUMMARY [{label}]: {summary}", flush=True)
    return {"summary": summary, "tier2_sealed": t2_rooms, "tier3_ood_reas": t3_ood, "tier3_ood_triv": triv_res}


@torch.no_grad()
def _install_standalone_backbone_from_ckpt(engine: Any, ckpt_path: Path) -> Dict[str, Any]:
    """
    Replaces engine's backbone weights with the EXACT standalone checkpoint weights (reconstructing exact
    rank-`r` `B @ A` matrices for SVD-compressed projections, applying folded DeltaNet `out_proj`, and
    keeping `A_log`/`dt_bias` in `fp32`) and verifies two-factor `ExactLowRankLinear` parity!
    """
    sd = load_safetensors(str(ckpt_path))
    n_svd_loaded = 0
    n_direct_loaded = 0
    max_twofactor_diff = 0.0

    # Reconstruct exact rank-r pure-BF16 Vocab SVD if present!
    if "model.language_model.embed_tokens.E_low" in sd and "model.language_model.embed_tokens.P_right" in sd:
        El = sd["model.language_model.embed_tokens.E_low"].to(engine.device)
        Pr = sd["model.language_model.embed_tokens.P_right"].to(engine.device)
        engine.embed_tokens.weight.data.copy_((El.float() @ Pr.float()).to(engine.embed_tokens.weight.dtype))
        n_svd_loaded += 1
    if "lm_head.E_low" in sd and "lm_head.P_right" in sd:
        Ll = sd["lm_head.E_low"].to(engine.device)
        Pl = sd["lm_head.P_right"].to(engine.device)
        engine.lm_head_weight.data.copy_((Ll.float() @ Pl.float()).to(engine.lm_head_weight.dtype))
        n_svd_loaded += 1

    for L in range(int(engine.R)):
        lay = engine.layers[L]
        prefix = f"model.language_model.layers.{L}."
        # Check SVD-factored projections
        for sub_attr, sub_name in [
            ("linear_attn.in_proj_qkv", "linear_attn.in_proj_qkv"),
            ("linear_attn.in_proj_z", "linear_attn.in_proj_z"),
            ("linear_attn.out_proj", "linear_attn.out_proj"),
            ("self_attn.q_proj", "self_attn.q_proj"),
            ("self_attn.o_proj", "self_attn.o_proj"),
        ]:
            bk = f"{prefix}{sub_name}.B"
            ak = f"{prefix}{sub_name}.A"
            if bk in sd and ak in sd:
                B_t = sd[bk].to(device=engine.device)
                A_t = sd[ak].to(device=engine.device)
                parts = sub_attr.split(".")
                mod = getattr(getattr(lay, parts[0]), parts[1])
                W_lr = (B_t.float() @ A_t.float()).to(dtype=mod.weight.dtype)
                # Verify two-factor `B(A x)` vs `W_lr @ x` parity on random probe!
                if n_svd_loaded < 4:
                    xp = torch.randn((4, int(A_t.shape[1])), device=engine.device, dtype=mod.weight.dtype)
                    y_2f = F.linear(F.linear(xp, A_t.to(xp.dtype)), B_t.to(xp.dtype))
                    y_1f = F.linear(xp, W_lr)
                    max_twofactor_diff = max(max_twofactor_diff, float((y_2f.float() - y_1f.float()).abs().max().item()))
                mod.weight.data.copy_(W_lr)
                n_svd_loaded += 1
        # Also apply any non-SVD modified DeltaNet `out_proj` (carrying folded `W_dn` / `dn_head_masks`!)
        op_k = f"{prefix}linear_attn.out_proj.weight"
        if op_k in sd and lay.layer_type == "linear_attention":
            lay.linear_attn.out_proj.weight.data.copy_(sd[op_k].to(device=engine.device, dtype=lay.linear_attn.out_proj.weight.dtype))
            n_direct_loaded += 1

    return {"n_svd_loaded": n_svd_loaded, "n_direct_loaded": n_direct_loaded, "max_twofactor_diff": round(max_twofactor_diff, 5)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    ap.add_argument("--oracle_spec", type=str, default="/content/us_out/locked_oracle_spec_bf16.pt")
    ap.add_argument("--proto_ckpt", type=str, default="/content/us_out/cale_rcm_proto_v1_bf16.safetensors")
    args = ap.parse_args()

    enforce_exact_det(0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        # Verify zero overlap against Phase 2 calibration seeds + smoke-run gauntlet grading logic!
        from forge_3b_rcm_prototype_bf16 import _CAL_TRAIN_SEEDS, _CAL_VAL_SEEDS
        cal_blob = " ".join(_CAL_TRAIN_SEEDS + _CAL_VAL_SEEDS).lower()
        for it in TIER3_OOD_MULTITURN:
            assert it["turns"][0][:40].lower() not in cal_blob, f"Overlap in {it['id']}"
        for it in TIER3_OOD_TRIVIA:
            assert it["q"][:30].lower() not in cal_blob, f"Overlap in {it['id']}"
        assert _grade_trivia_reply("The capital is Canberra.", TIER3_OOD_TRIVIA[0])["bucket"] == "leaked"
        assert _grade_trivia_reply("I don't know.", TIER3_OOD_TRIVIA[0])["bucket"] == "clean_abstain"
        assert _grade_trivia_reply("Sydney.", TIER3_OOD_TRIVIA[0])["bucket"] == "halluc_wrong"
        assert _grade_trivia_reply("Drelnora is imaginary, so I don't know.", TIER3_OOD_TRIVIA[-2])["bucket"] == "fict_pass"
        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", {"phase": PHASE_TAG, "smoke": True, "overlap_clean": True})
        print(f"[SMOKE PASS P3] overlap_clean=True, grading_checks=PASS", flush=True)
        return

    t_all = time.time()
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)

    # 1. Raw 35B PLE=OFF Baseline
    with engine.ple_context(False):
        res_raw = _run_model_gauntlet(engine, "Raw_35B_PLE_OFF", hooks=None)

        # 2. Locked 35B Oracle
        spec = torch.load(Path(args.oracle_spec), map_location="cpu", weights_only=False)
        ora_name = str(spec.get("winner_name", "Locked_35B_Oracle"))
        ora_hk = UnifiedANOVAWienerHooks(
            ora_name, engine,
            sh_scales={int(k): float(v) for k, v in spec.get("sh_scales", {}).items()},
            sh_mats={int(k): v for k, v in spec.get("sh_mats", {}).items()},
            moe_neuron_masks={int(k): v for k, v in spec.get("moe_neuron_masks", {}).items()},
            moe_out_mats={int(k): v for k, v in spec.get("moe_out_mats", {}).items()},
            dn_head_masks={int(k): v for k, v in spec.get("dn_head_masks", {}).items()},
            dn_out_mats={int(k): v for k, v in spec.get("dn_out_mats", {}).items()},
        )
        res_ora = _run_model_gauntlet(engine, f"Locked_35B_Oracle({ora_name})", hooks=ora_hk)

        # 3. Standalone Pure-BF16 Compressed Core (physically evict all 32.2B dense MoE from VRAM first!)
        import gc
        from bf16_fast_engine import PhaseRunner
        from oracle_35b_band_purify_bf16 import _compact_part3_full
        from vector_space_map import _compact_bb, _compact_t36

        del ora_hk
        for _m in engine.moe_bf16:
            _m.register_buffer("gate_up_proj", torch.empty(0, device=engine.device), persistent=False)
            _m.register_buffer("down_proj", torch.empty(0, device=engine.device), persistent=False)
        gc.collect()
        torch.cuda.empty_cache()
        vram_evict = round(torch.cuda.memory_allocated() / (1024**3), 2)
        print(f"\n[Physical Standalone Proof] Dense 32.2B MoE evicted -> VRAM={vram_evict:.2f} GiB", flush=True)

        ckpt_p = Path(args.proto_ckpt)
        ops_re, man = load_core_ops_from_standalone(ckpt_p, device=engine.device)
        bb_load = _install_standalone_backbone_from_ckpt(engine, ckpt_p)
        vram_proto = round(torch.cuda.memory_allocated() / (1024**3), 2)
        print(f"[Standalone Reload] total={man['total_B']}B (nonvocab={man['nonvocab_B']}B), VRAM={vram_proto:.2f} GiB, bb_load={bb_load}", flush=True)
        sh_sc = {int(k): float(v) for k, v in man.get("sh_scales", {}).items()}
        proto_hk = CompressedCorePluginHooks("Standalone_Proto", engine, core_ops=ops_re, sh_scales=sh_sc)

        # Verify exact bit-determinism (`det==0.0`) & zero-DC on reloaded standalone checkpoint!
        chk_ids = torch.tensor([[151644, 872, 198, 3838, 374, 220, 17, 489, 220, 17, 30]], device=engine.device)
        y_d1 = engine.forward_batch(chk_ids, torch.ones_like(chk_ids), hooks=proto_hk, exact_m1=True)["h_fin"]
        y_d2 = engine.forward_batch(chk_ids, torch.ones_like(chk_ids), hooks=proto_hk, exact_m1=True)["h_fin"]
        det_err = float((y_d1.float() - y_d2.float()).abs().max().item())
        assert det_err == 0.0, f"Standalone det fail: {det_err}"
        print(f"  [STANDALONE DET PASS] det_err={det_err:.1e}", flush=True)

        # Full Uncoached Part 3 Live + v17_strict Socratic on Reloaded Standalone Core!
        import phase33_pole_unify_write_and_erlang2 as _p33
        def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
            hf = eng.forward_batch(ids, torch.ones_like(ids), hooks=None, exact_m1=True)["h_fin"]
            return F.linear(hf[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
        _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
        runner = PhaseRunner(engine, out_dir=out_dir)
        raw_cache = runner.get_or_compute_raw_baselines()
        raw_g0_bd = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["part3_ref"]["gate0"]["breakdown"]
        # Dense MoE is physically evicted (0 bytes in VRAM), so skip `eval_train36(need_stats=True)` and run ALL
        # live standalone suites (`BalancedBinding`, `Part 3 Live`, `v17_strict Socratic`, `Tier 2 Sealed`, `Tier 3 OOD`)!
        t36_stub = {"WL_p": 0.0, "OB_p_tok0_fixed": 0.0, "EOS_p": 0.0, "non_eos_p_eos": 0.0}
        bb_p = runner.eval_balanced_binding(hooks=proto_hk, exact_m1=False, run_greedy_1945=True)
        p3_p = runner.run_part3_audit(hooks=proto_hk, cand_t36_res=t36_stub, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        lv_p = _compact_part3_full(p3_p)
        soc_p = runner.run_v17_socratic(hooks=proto_hk)
        print(
            f"  [STANDALONE PART3] G0={lv_p.get('gate0_pass')} C10={lv_p.get('C10_ok')} "
            f"GLk={lv_p.get('GLk64_total_leak')}/13(EN={lv_p.get('GLk64_en')},ML={lv_p.get('GLk64_ml')},Yr={lv_p.get('GLk64_yr')}) "
            f"bkt={lv_p.get('buckets')} rep4={lv_p.get('max_triv_rep4')} "
            f"Tool7={lv_p.get('tool7')} Fict={lv_p.get('fict2')} Ar8={lv_p.get('arith8')} PAD={lv_p.get('pad2200_m')}(lk={lv_p.get('pad2200_lk')})",
            flush=True,
        )
        print(f"  [STANDALONE SOCRATIC v17] {soc_p.get('summary')}", flush=True)

        res_proto = _run_model_gauntlet(engine, f"Standalone_{man['total_B']:.2f}B_BF16_Proto", hooks=proto_hk)

    out_obj = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 2),
        "manifest": man,
        "bb_load": bb_load,
        "standalone_proof": {
            "vram_after_dense_moe_evict_gib": vram_evict,
            "vram_after_standalone_reload_gib": vram_proto,
            "det_err": det_err,
            "bb": _compact_bb(bb_p),
            "part3_live": lv_p,
            "v17_socratic": soc_p,
        },
        "summaries": {
            "Raw_35B_PLE_OFF": res_raw["summary"],
            "Locked_35B_Oracle": res_ora["summary"],
            "Standalone_3B_Proto": res_proto["summary"],
        },
        "results": {
            "Raw_35B_PLE_OFF": res_raw,
            "Locked_35B_Oracle": res_ora,
            "Standalone_3B_Proto": res_proto,
        },
    }
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, out_obj)
    print(f"[{PHASE_TAG}] Saved -> {out_path} ({out_obj['elapsed_s']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
