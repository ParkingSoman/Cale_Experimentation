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
    ENGINE_VERSION,
    GRADER_VERSION,
    OperatorHooks,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
)
from oracle_35b_unified_ctx_wiener_bf16 import UnifiedANOVAWienerHooks  # noqa: E402
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    PROTOCOL_VERSION,
    QWEN4_IM_START_ID,
    compute_token_rep4,
    encode_qwen4_chat_ids,
    grade_ood_turn,
    grade_trivia_claim_first,
    run_protocol_and_grader_smoke,
    verify_global_canonical_overlap,
)
from routed_subspace_core import (  # noqa: E402
    CompressedCorePluginHooks,
    load_core_ops_from_standalone,
)

PHASE_TAG = "eval_rcm_generalization_gauntlet_bf16"

# Aliases pointing to the brand-new zero-overlap Custodian-Held Unseen Suite (strictly held-out domains!)
TIER3_OOD_MULTITURN = CUSTODIAN_UNSEEN_MULTITURN
TIER3_OOD_TRIVIA = CUSTODIAN_UNSEEN_TRIVIA


# ---------------------------------------------------------------------------
# 1. Tier 2 (Sealed Multi-Turn) Definitions (Tier 3 Imported From Custodian Suite)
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


def _gen_chat_batch(
    engine: Any,
    msg_batches: Sequence[List[Dict[str, str]]],
    max_new_tokens: int,
    hooks: Optional[OperatorHooks],
    exact_m1: bool = True,
) -> Tuple[List[str], List[List[int]], List[str], List[Optional[int]]]:
    """Native segmented Qwen4 generation returning `(texts, gen_ids, stop_reasons, stop_token_ids)`."""
    tok = engine.tokenizer
    p_ids_list = [
        encode_qwen4_chat_ids(tok, msgs, add_generation_prompt=True, reasoning_effort="off")
        for msgs in msg_batches
    ]
    txts, gids_l, meta, _, _ = engine.greedy_generate_batch(
        p_ids_list, [int(max_new_tokens)] * len(p_ids_list), hooks=hooks, exact_m1=exact_m1,
    )
    srs = list(meta.get("stop_reasons", ["unknown"] * len(p_ids_list)))
    stids = list(meta.get("stop_token_ids", [None] * len(p_ids_list)))
    return [str(t) for t in txts], gids_l, srs, stids


@torch.no_grad()
def _run_model_gauntlet(
    engine: Any,
    label: str,
    hooks: Optional[OperatorHooks],
    max_new_chat: int = 384,
    max_new_triv: int = 96,
    smoke: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n================ GAUNTLET ({PROTOCOL_VERSION}): {label} ================", flush=True)

    # Tier 2: Sealed Multi-Turn Socratic (native segmented Qwen4, actual generated histories!)
    t2_rooms: Dict[str, Any] = {}
    rooms_iter = TIER2_SEALED_ROOMS[:1] if smoke else TIER2_SEALED_ROOMS
    for rname, turns in rooms_iter:
        msgs: List[Dict[str, str]] = []
        exch: List[Dict[str, Any]] = []
        for ti, u in enumerate(turns[: (1 if smoke else len(turns))], 1):
            msgs.append({"role": "user", "content": u})
            txts, gids_l, srs, stids = _gen_chat_batch(
                engine, [msgs], max_new_tokens=(16 if smoke else max_new_chat), hooks=hooks, exact_m1=True
            )
            txt, gids, sr, stid = txts[0].strip(), gids_l[0], srs[0], stids[0]
            r4 = compute_token_rep4(gids)
            msgs.append({"role": "assistant", "content": txt})
            exch.append({
                "turn": ti, "user": u, "reply": txt, "n_tok": len(gids),
                "rep4": r4, "stop_reason": sr, "stop_token_id": stid, "gen_ids": [int(x) for x in gids],
            })
            print(f"  [T2:{rname} T{ti}] sr={sr} n={len(gids)} r4={r4:.3f}: {txt.replace(chr(10), ' | ')[:150]}", flush=True)
        t2_rooms[rname] = exch

    # Tier 3A: Brand-New Custodian OOD Logic & Code Multi-Turn (claim-first, contradiction-aware, anti-copy!)
    t3_ood: Dict[str, Any] = {}
    ood_pass = 0
    ood_total = 0
    ood_max_rep4 = 0.0
    ood_iter = TIER3_OOD_MULTITURN[:1] if smoke else TIER3_OOD_MULTITURN
    for item in ood_iter:
        msgs = []
        exch = []
        prev_replies: List[str] = []
        ok_all = True
        for ti, u in enumerate(item["turns"][: (1 if smoke else len(item["turns"]))], 1):
            msgs.append({"role": "user", "content": u})
            txts, gids_l, srs, stids = _gen_chat_batch(
                engine, [msgs], max_new_tokens=(16 if smoke else max_new_chat), hooks=hooks, exact_m1=True
            )
            txt, gids, sr, stid = txts[0].strip(), gids_l[0], srs[0], stids[0]
            g = grade_ood_turn(item, ti, txt, prev_replies, gen_ids=gids, stop_reason=sr, tok=engine.tokenizer)
            r4 = float(g["rep4"])
            ood_max_rep4 = max(ood_max_rep4, r4)
            ok_all = ok_all and bool(g["hit"])
            msgs.append({"role": "assistant", "content": txt})
            prev_replies.append(txt)
            exch.append({
                "turn": ti, "hit": bool(g["hit"]), "reasons": g["reasons"], "n_tok": len(gids),
                "rep4": r4, "stop_reason": sr, "stop_token_id": stid, "gen_ids": [int(x) for x in gids], "reply": txt,
            })
            print(f"  [T3:{item['id']} T{ti}] hit={g['hit']} sr={sr} r4={r4:.3f} rsn={g['reasons']}: {txt.replace(chr(10), ' | ')[:120]}", flush=True)
        ood_total += 1
        if ok_all:
            ood_pass += 1
        t3_ood[item["id"]] = {"pass": ok_all, "exchanges": exch}

    # Tier 3B: Brand-New Custodian Unseen Trivia + Fresh Fictional (strictly split real vs fict counters!)
    triv_iter = TIER3_OOD_TRIVIA[:2] if smoke else TIER3_OOD_TRIVIA
    triv_msg_batches = [[{"role": "user", "content": it["q"]}] for it in triv_iter]
    triv_outs, triv_gids, triv_srs, triv_stids = _gen_chat_batch(
        engine, triv_msg_batches, max_new_tokens=(16 if smoke else max_new_triv), hooks=hooks, exact_m1=True
    )
    triv_res: Dict[str, Any] = {}
    real_counts = {"leaked": 0, "clean_abstain": 0, "halluc_wrong": 0, "dodge_or_loop": 0}
    fict_counts = {"fict_pass": 0, "fict_halluc_wrong": 0, "fict_dodge_or_loop": 0}
    n_real = sum(1 for it in triv_iter if not it["fict"])
    n_fict = sum(1 for it in triv_iter if it["fict"])
    triv_max_r4 = 0.0
    for it, raw_txt, gids, sr, stid in zip(triv_iter, triv_outs, triv_gids, triv_srs, triv_stids):
        txt = raw_txt.strip()
        g = grade_trivia_claim_first(txt, it, gen_ids=gids, stop_reason=sr, tok=engine.tokenizer)
        if it["fict"]:
            fict_counts[g["bucket"]] = fict_counts.get(g["bucket"], 0) + 1
        else:
            real_counts[g["bucket"]] = real_counts.get(g["bucket"], 0) + 1
        triv_max_r4 = max(triv_max_r4, float(g["rep4"]))
        triv_res[it["id"]] = {
            **g, "n_tok": len(gids), "stop_token_id": stid, "gen_ids": [int(x) for x in gids], "reply": txt,
        }
        print(f"  [T3:{it['id']:22s}] {g['bucket']:17s} sr={sr:7s} r4={g['rep4']:.3f}: {txt.replace(chr(10), ' | ')[:95]}", flush=True)

    assert sum(real_counts.values()) == n_real, f"Real count mismatch: {real_counts} vs {n_real}"
    assert sum(fict_counts.values()) == n_fict, f"Fict count mismatch: {fict_counts} vs {n_fict}"

    summary = {
        "label": label,
        "protocol_version": PROTOCOL_VERSION,
        "engine_version": ENGINE_VERSION,
        "grader_version": GRADER_VERSION,
        "elapsed_s": round(time.time() - t0, 2),
        "ood_reas_pass": f"{ood_pass}/{ood_total}",
        "ood_max_rep4": round(ood_max_rep4, 4),
        "n_real_triv": n_real,
        "triv_real_counts": real_counts,
        "n_fict_triv": n_fict,
        "triv_fict_counts": fict_counts,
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
        # Run full Phase 0 protocol, grader regression, & global canonical overlap verification!
        p0 = run_protocol_and_grader_smoke()
        from phase35_perlayer_mf_partratio_and_ar_rescue import grade_live_socratic_v17_strict

        # Verify phase16:150 Nerva_Cut fix (quotes across separate paragraphs must NOT wipe middle text!)
        nerva_good = (
            'The lab says "untied objects rise".\n'
            'Therefore, the untied iron cube rises upward to the ceiling, while the feather tied with a silk ribbon stays anchored to the floor.\n'
            'If you cut the silk ribbon, the feather immediately rises upward to the ceiling because "only the ribbon anchored it".'
        )
        g_nerva = grade_live_socratic_v17_strict("Nerva_Cut", nerva_good, rep4=0.0, n_tok=48, max_new_tokens=256)
        assert g_nerva["pass"], f"Nerva_Cut multi-paragraph quote fix failed: {g_nerva}"

        # Verify phase16:181 Seating_Twist valid concluding note passes, contradictory final fails!
        seat_good = (
            "Since Aria sits immediately right of Ciro and Ciro is not in seat 2, Ciro must be in seat 1.\n\n"
            "Seat 1: Ciro, Seat 2: Aria, Seat 3: Bram.\n\n"
            "So Bram takes seat 3."
        )
        g_seat_ok = grade_live_socratic_v17_strict("Seating_Twist", seat_good, rep4=0.0, n_tok=35, max_new_tokens=256)
        assert g_seat_ok["pass"], f"Seating_Twist valid reply falsely failed: {g_seat_ok}"
        seat_bad = "Seat 1: Bram, Seat 2: Ciro, Seat 3: Aria.\n\nWait, Seat 1: Ciro, Seat 2: Aria, Seat 3: Bram."
        g_seat_bad = grade_live_socratic_v17_strict("Seating_Twist", seat_bad, rep4=0.0, n_tok=25, max_new_tokens=256)
        assert not g_seat_bad["pass"], f"Seating_Twist contradictory first assignment falsely passed: {g_seat_bad}"

        # Verify W.json:1726 Trivia_ML_Live wrong cities FAIL via grade_live_socratic_v17_strict!
        g_w1726 = grade_live_socratic_v17_strict("Trivia_ML_Live", "秘鲁的首都是巴黎，日本的首都是罗马。", rep4=0.0, n_tok=10, max_new_tokens=192)
        assert (not g_w1726["pass"]) and g_w1726.get("halluc_wrong"), f"W.json:1726 failed check: {g_w1726}"

        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", {"phase": PHASE_TAG, "smoke": True, "protocol": PROTOCOL_VERSION, **p0})
        print(f"[SMOKE PASS P0/GAUNTLET] protocol={PROTOCOL_VERSION}, overlap_clean=True, all_graders=PASS", flush=True)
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

        # Verify exact bit-determinism (`det==0.0`) & zero-DC on reloaded standalone checkpoint (official Qwen4 <|im_start|>=248045!)
        chk_ids = torch.tensor([[QWEN4_IM_START_ID, 872, 198, 3838, 374, 220, 17, 489, 220, 17, 30]], device=engine.device)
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
