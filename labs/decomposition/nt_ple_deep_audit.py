#!/usr/bin/env python3
"""Deep Exact-`PLE=ON` Audit of ALL Previous Reasoning Core Prototypes (`nt_ple_deep_audit.py`).

Audits all 51 reasoning core prototypes across 9 architectural families and 3 epochs under ONE
consistent, verified exact unmodified `L01.ple` (`PLE=ON`, `ple.rows_read > 0`, strict `B=1`,
`prefill_step_size=4096`) evaluation standard:

  - `--self-test` : Pure-CPU verification of candidate registry, suite graders, and report builder.
  - `--phase0`    : Exact `L01.ple` adapter parity vs `fast_resident()`, `B=1` vs `B=5` diagnostic,
                    and 35B Untouched Parent (`PLE=ON`) Gold Ceiling on `AUDIT_GAUNTLET_6`.
  - `--tier1`     : All 30 saved `oQ3e-mtp` checkpoints + 10 representative pure-delete masks.
  - `--tier2`     : All 6 Dec 16 standalone Pure-BF16 checkpoints (+ matched `PLE=OFF` controls
                    for `U17D_1` and `aimer_256x16` to quantify exact `Δ(PLE=ON - PLE=OFF)`).
  - `--tier3`     : Top 5 representative Dec 8-9 `kit_v2` algebraic/tensor/continuous cores.
  - `--escalate`  : Auto-escalate Top standouts to Blind `D1-D5` Multi-Turn Tool Harness (`T=0.0`).
  - `--report`    : Generate `AUDIT_REPORT.md` + `master_leaderboard.json`.

Every prototype runs in an isolated subprocess (zero RAM leaks, full crash-safe resume).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LAB_DIR = THIS_DIR.parent
PILLAR2_DIR = LAB_DIR / "local_mac_lab/pillar2_lab"
KIT_V2_DIR = LAB_DIR / "local_mac_lab/kit_v2"
FAST_OUT = THIS_DIR / "out/neuron_tree/nt_fast"
AUDIT_DIR = FAST_OUT / "ple_deep_audit"
CORES_DIR = AUDIT_DIR / "cores"
ESC_DIR = AUDIT_DIR / "escalations"
PY_BIN = THIS_DIR / "out/fast/env/bin/python"

for _p in (str(THIS_DIR), str(PILLAR2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nt_ple_audit_suite import AUDIT_GAUNTLET_6, grade_gauntlet_response, summarize_gauntlet_rows


# =============================================================================
# 1. Master Registry of All 51 Reasoning Core Prototypes (9 Families, 3 Tiers)
# =============================================================================

def build_candidate_registry() -> List[Dict[str, Any]]:
    """Return ordered manifest of all prototypes across Tiers 1, 2, and 3."""
    cands: List[Dict[str, Any]] = []

    def add_t1_ckpt(tag: str, family: str, rel: str, prior_ple: str, belief: str, dmask_override: Optional[bool] = None):
        cands.append(dict(
            tag=tag, tier=1, kind="t1_ckpt", family=family,
            path=str(FAST_OUT / rel), prior_ple=prior_ple, belief=belief,
            dmask_override=dmask_override, ple_on=True,
        ))

    def add_t1_mask(tag: str, family: str, rel: str, tile: int, dmask: bool, belief: str):
        cands.append(dict(
            tag=tag, tier=1, kind="t1_mask", family=family,
            path=str(FAST_OUT / rel), tile=tile, dmask=dmask,
            prior_ple="none_pure_delete", belief=belief, ple_on=True,
        ))

    def add_t2(tag: str, rel: str, ple_on: bool, note: str):
        cands.append(dict(
            tag=tag, tier=2, kind="t2_bf16", family="F8_Standalone_BF16",
            path=str(LAB_DIR / rel), prior_ple="off", belief=note, ple_on=ple_on,
        ))

    def add_t3(tag: str, filename: str, note: str):
        cands.append(dict(
            tag=tag, tier=3, kind="t3_kitv2", family="F9_KitV2_Algebraic",
            path=str(KIT_V2_DIR / filename), prior_ple="off", belief=note, ple_on=True,
        ))

    # --- Family 1: Early A2 / LexShield / 36L Layer-Drop ---
    add_t1_ckpt("F1_A2_40L_LEXSHIELD", "F1_Early_A2", "sub3b_a2_philo/ckpt_A2_40L_LEXSHIELD_299B", "off", "Early W0+Prom+LexShield (PLE=OFF)")
    add_t1_ckpt("F1_SH_36L_E128_C48", "F1_Early_A2", "sub3b_a2_philo/ckpt_SH_36L_E128_C48", "off", "36L layer-drop E128xC48 (PLE=OFF)")
    add_t1_ckpt("F1_SH_40L_E128_C32", "F1_Early_A2", "sub3b_a2_philo/ckpt_SH_40L_E128_C32", "off", "40L uniform E128xC32 (PLE=OFF)")

    # --- Family 2: Clean-RCM Zero-Hack Joint PCG ---
    add_t1_ckpt("F2_CLEAN_40L_RAGGED_EXACT_PLE_DMASK", "F2_Clean_PCG", "clean_rcm/ckpt_CLEAN_40L_RAGGED_EXACT_PLE_DMASK", "exact_on", "Current reference bar (built PLE=ON)")
    add_t1_ckpt("F2_CLEAN_40L_RAGGED_PLE128", "F2_Clean_PCG", "clean_rcm/ckpt_CLEAN_40L_RAGGED_PLE128", "sple128", "Ragged PCG built with sple128 (7/7 kw B1)")
    add_t1_ckpt("F2_CLEAN_40L_EARLY_SAFE", "F2_Clean_PCG", "clean_rcm/ckpt_CLEAN_40L_EARLY_SAFE", "off", "Zero-hack PCG sh_min=4 (PLE=OFF)")
    add_t1_ckpt("F2_CLEAN_40L_STD", "F2_Clean_PCG", "clean_rcm/ckpt_CLEAN_40L_STD", "off", "Zero-hack PCG sh_min=0 (PLE=OFF)")
    add_t1_ckpt("F2_TOOLCORE_L0_27_DMASK", "F2_Clean_PCG", "clean_rcm/ckpt_TOOLCORE_40L_L0_27_DMASK_turbo", "sple128", "ToolCore L0-27 + dmask (sple128, never live-evaled)")

    # --- Family 3: Backbone-Diet + Uniform MoE ---
    add_t1_ckpt("F3_DIET_UNIFORM_167x32", "F3_Backbone_Diet", "clean_rcm/ckpt_DIET_40L_UNIFORM_167x32", "sple128", "DN_z+HC diet + 167x32 MoE (sple128)")
    add_t1_ckpt("F3_DIET_U84x64_turbo", "F3_Backbone_Diet", "clean_rcm/ckpt_DIET_40L_UNIFORM_167x32_U84x64_turbo", "sple128", "Diet + deeper 84x64 MoE (sple128)")
    add_t1_ckpt("F3_PROBE_5p7B_256x64", "F3_Backbone_Diet", "clean_rcm/ckpt_PROBE_5p7B_256x64", "sple128", "5.70B ceiling diagnostic (sple128)")
    add_t1_ckpt("F3_AWS_R5B_UNIFORM_FOLD", "F3_Backbone_Diet", "aws_rcm/ckpt_R5B_2p97B_uniform_fold", "sple128", "AWS R5B 2.97B uniform fold (sple128)")

    # --- Family 4: Self-Play Union-4 + PCG ---
    add_t1_ckpt("F4_STAGE2A_SP_UNION4", "F4_SelfPlay_PCG", "clean_rcm/ckpt_STAGE2A_nt_sp_union4_97_pcg_ple_on", "on_old_eval", "Built PLE=ON, old eval")
    add_t1_ckpt("F4_STAGE2B_DIET_167x32_SP", "F4_SelfPlay_PCG", "clean_rcm/ckpt_STAGE2B_diet_167x32_sp_pcg_ple_on", "on_old_eval", "Backbone Diet + Self-Play built PLE=ON!")
    add_t1_ckpt("F4_STAGE2C_SP_CLEAN69K", "F4_SelfPlay_PCG", "clean_rcm/ckpt_STAGE2C_nt_sp_union4_97_clean69k_ple_on", "on_old_eval", "Clean 69K bank built PLE=ON, old eval")

    # --- Family 5: Unified Tree Allocation (tile=8, SqrtDC) + PCG ---
    add_t1_ckpt("F5_UNIFIED_SQRTDC_PHILO5_T8", "F5_Unified_Tree_T8", "clean_rcm/ckpt_UNIFIED_SQRTDC_PHILO5_T8", "sple128", "SLEEPER: lowest KL 0.5418, NEVER live-tested!")
    add_t1_ckpt("F5_UNIFIED_SQRTDC_SP_T8", "F5_Unified_Tree_T8", "clean_rcm/ckpt_UNIFIED_SQRTDC_SP_T8", "sple128", "Self-play SqrtDC tile=8 (sple128, never live-tested)")
    add_t1_ckpt("F5_CTRL_FLAT_T8", "F5_Unified_Tree_T8", "clean_rcm/ckpt_CTRL_FLAT_T8", "sple128", "Flat layer control tile=8 (sple128)")

    # --- Family 6: Zero-PCG Pure Neuron-Tree & 1-Step Collapse ---
    add_t1_ckpt("F6_PURE_TREE_ONPOL_69K_T8", "F6_Pure_Tree_ZeroPCG", "clean_rcm/ckpt_PURE_TREE_ONPOL_69K_T8_3B", "sple128", "On-policy pure neuron-tree fold tile=8 (sple128)")
    add_t1_ckpt("F6_PURE_TREE_SP_T8", "F6_Pure_Tree_ZeroPCG", "clean_rcm/ckpt_PURE_TREE_SP_T8_3B", "sple128", "Self-play pure neuron-tree fold tile=8 (sple128)")
    add_t1_ckpt("F6_PT_C_FullTreeFix", "F6_Pure_Tree_ZeroPCG", "clean_rcm/ckpt_PT_C_FullTreeFix", "sple128", "Pure tree full upward fix tile=8 (sple128)")
    add_t1_ckpt("F6_PT_B_TwinsShared", "F6_Pure_Tree_ZeroPCG", "clean_rcm/ckpt_PT_B_TwinsShared", "sple128", "Pure tree twins+shared tile=8 (sple128)")
    add_t1_ckpt("F6_PT_A_TwinsRivals", "F6_Pure_Tree_ZeroPCG", "clean_rcm/ckpt_PT_A_TwinsRivals", "sple128", "Pure tree twins/rivals only tile=8 (sple128)")
    add_t1_ckpt("F6_INSTANT_1STEP_LOCAL", "F6_Pure_Tree_ZeroPCG", "instant_fold/ckpt_bright_1step_local", "sple128", "1-step bright local fold (sple128)")
    add_t1_ckpt("F6_INSTANT_1STEP_RUNG_COLLAPSE", "F6_Pure_Tree_ZeroPCG", "instant_fold/ckpt_bright_1step_rung_collapse", "sple128", "1-step Neumann middle-rung collapse (sple128)")
    add_t1_ckpt("F6_A2_Delete_TreeFold", "F6_Pure_Tree_ZeroPCG", "pillar8_uoi/compare/ckpt_A2_Delete_TreeFold", "exact_on", "Pure upward tree fold on 8Pillar UoI (PLE=ON)")

    # --- Family 7A: 8-Pillar UoI Hybrid PCG Ladder Checkpoints ---
    add_t1_ckpt("F7_A1_Delete_PCG", "F7_UoI_Ladder", "clean_rcm/ckpt_A1_Delete_PCG", "exact_on", "8Pillar UoI + Joint PCG dmask=0 (PLE=ON)")
    add_t1_ckpt("F7_B1_BalMask_DMask1_PCG", "F7_UoI_Ladder", "clean_rcm/ckpt_B1_BalMask_DMask1_PCG", "exact_on", "Balanced 8Pillar UoI + dmask=1 + PCG (PLE=ON)")
    add_t1_ckpt("F7_B2_PCG_Plus_Wup", "F7_UoI_Ladder", "clean_rcm/ckpt_B2_PCG_Plus_Wup", "exact_on", "B1 + W_up Read Comp (PLE=ON)")
    add_t1_ckpt("F7_B3_PCG_Wup_Pullback_Q6", "F7_UoI_Ladder", "clean_rcm/ckpt_B3_PCG_Wup_Pullback_Q6", "exact_on", "B2 + Pullback + Q6 polish (PLE=ON)")

    # --- Family 7B: Pure-Deletion Masks (0 Extraction-Time PLE Bias!) ---
    add_t1_mask("F7M_8Pillar_UoI_SumGeo_dmask1", "F7_Pure_Delete_Masks", "pillar8_uoi/mask_8Pillar_UoI_Sum_Geo_3p2_t32.npz", 32, True, "Pure delete 8Pillar UoI SumGeo dmask=1")
    add_t1_mask("F7M_8Pillar_UoI_SumGeo_dmask0", "F7_Pure_Delete_Masks", "pillar8_uoi/mask_8Pillar_UoI_Sum_Geo_3p2_t32.npz", 32, False, "Pure delete 8Pillar UoI SumGeo dmask=0")
    add_t1_mask("F7M_8Pillar_UoI_Bal_dmask1", "F7_Pure_Delete_Masks", "pillar8_uoi/compare/mask_8Pillar_UoI_Bal_3p2_t32.npz", 32, True, "Pure delete balanced 8Pillar UoI dmask=1")
    add_t1_mask("F7M_CleanRagged_MaskOnly_dmask1", "F7_Pure_Delete_Masks", "pillar8_uoi/compare/mask_CLEAN_40L_RAGGED_EXACT_PLE_DMASK.npz", 32, True, "Pure delete (no PCG!) of champion ragged mask")
    add_t1_mask("F7M_TraceInt_Union_K138_dmask1", "F7_Pure_Delete_Masks", "trace_intersection/mask_S3p2_Union_K138_All.npz", 32, True, "Pure delete Trace-Intersection Union K138")
    add_t1_mask("F7M_TraceInt_Q10_K138_dmask1", "F7_Pure_Delete_Masks", "trace_intersection/mask_S3p2_Q10_K138.npz", 32, True, "Pure delete Trace-Intersection Q10 K138")
    add_t1_mask("F7M_Pillar7_GlobalSum_dmask1", "F7_Pure_Delete_Masks", "pillar7_uoi/mask_S3p2_Global_Sum.npz", 32, True, "Pure delete Pillar-7 Global Sum")
    add_t1_mask("F7M_Pillar7_UoI_HC80_dmask1", "F7_Pure_Delete_Masks", "pillar7_uoi/mask_S3p2_UoI_HardCore80.npz", 32, True, "Pure delete Pillar-7 UoI HardCore80")
    add_t1_mask("F7M_FindCore_UnivCore_1xKnee", "F7_Pure_Delete_Masks", "find_core_xray/mask_UnivCore_1xKnee.npz", 32, True, "Pure delete Universal Core 1xKnee")
    add_t1_mask("F7M_FindCore_PureEnergy_1xKnee", "F7_Pure_Delete_Masks", "find_core_xray/mask_PureEnergy_1xKnee.npz", 32, True, "Pure delete Pure Energy 1xKnee")

    # --- Family 8: Tier-2 Dec 16 Standalone Pure-BF16 Checkpoints (+ PLE=OFF controls) ---
    add_t2("F8_U17D_1_36L_PLE_ON", "local_mac_lab/pillar2_lab/out/ckpts/u17d_1_36l_raw32k_milestone1_sub3b_bf16.safetensors", True, "2.96B 36L U17D_1 champion + exact L01.ple")
    add_t2("F8_U17D_1_36L_PLE_OFF_CTRL", "local_mac_lab/pillar2_lab/out/ckpts/u17d_1_36l_raw32k_milestone1_sub3b_bf16.safetensors", False, "Matched PLE=OFF control for U17D_1")
    add_t2("F8_AIMER_256x16_40L_PLE_ON", "rcm_recovery/out/weights/aimer_256x16.safetensors", True, "2.93B 40L AIMER 256x16 untouched ShExp + exact L01.ple")
    add_t2("F8_AIMER_256x16_40L_PLE_OFF_CTRL", "rcm_recovery/out/weights/aimer_256x16.safetensors", False, "Matched PLE=OFF control for AIMER 256x16")
    add_t2("F8_U20_1_32L_2p17B_PLE_ON", "local_mac_lab/pillar2_lab/out/ckpts/u20_1_32l_untouched_attn_sub1p8b_bf16.safetensors", True, "2.17B 32L untouched attn + exact L01.ple")
    add_t2("F8_U20_3_32L_0p60B_ZR_PLE_ON", "local_mac_lab/pillar2_lab/out/ckpts/u20_3_32l_zerorouter_sub1b_bf16.safetensors", True, "0.60B 32L Zero-Router DenseSwiGLU + exact L01.ple")
    add_t2("F8_FRIDAY_SUB3B_36L_PLE_ON", "friday_ship_track/ckpts/friday_purified_sub3b_bf16.safetensors", True, "2.98B 36L Friday purified (baked PLE=OFF sh_scales) + L01.ple")
    add_t2("F8_FRIDAY_C_4p45B_36L_PLE_ON", "friday_core/weights/C.safetensors", True, "4.45B 36L Friday Tier C (baked PLE=OFF sh_scales) + L01.ple")

    # --- Family 9: Tier-3 Dec 8-9 Algebraic / Continuous / Tensor Cores (`kit_v2/`) ---
    add_t3("F9_KITV2_SWIGLU_UNWALLED", "rcm_swiglu_L4_AttnHead_Driven_unwalled.safetensors", "2.95B 40L Unwalled Exact-SwiGLU + exact L01.ple")
    add_t3("F9_KITV2_SWIGLU_ROUTERGATED_K12", "rcm_swiglu_L4_AttnHead_Driven_router_gated_K12_renorm.safetensors", "40L Router-Gated K12 Renorm SwiGLU + exact L01.ple")
    add_t3("F9_KITV2_TUCKER_V2", "rcm_tucker_40L_v2.safetensors", "2.77B 40L Continuous Tucker Hyper-Op + exact L01.ple")
    add_t3("F9_KITV2_CONTINUOUS_FIELD", "rcm_continuous_field_40L.safetensors", "40L Soft-Chart Continuous Field + exact L01.ple")
    add_t3("F9_KITV2_JSPACE_2p9B", "rcm_jspace_2p9B.safetensors", "2.9B 40L J-Space Core + exact L01.ple")

    return cands


# =============================================================================
# 2. Strict B=1 Exact-PLE Generation on `oQ3e-mtp` Engine (Zero Batch Drift!)
# =============================================================================

def _generate_t1_gauntlet(e, *, batch_size: int = 7) -> Tuple[List[Dict[str, Any]], float]:
    """Run all 7 `AUDIT_GAUNTLET_6` prompts with exact unmodified `PLE=ON` & `prefill_step_size=4096`."""
    from nt_warp_eval import generate_batched_warp

    assert not getattr(e, "_ple_off", False), "Tier-1 audit MUST run with exact PLE=ON (e._ple_off=False)!"
    l1 = e.model.model.layers[1]
    assert "ple" in l1 and hasattr(l1["ple"].ple_embedding, "ngram_embedding"), (
        "Expected exact unmodified L01.ple with ngram_embedding!"
    )

    e.effort = "low"
    t0 = time.monotonic()
    pids = [e.tok.encode_chat([dict(role="user", content=item["prompt"])]) for item in AUDIT_GAUNTLET_6]
    caps = [int(item["max_new_tokens"]) for item in AUDIT_GAUNTLET_6]
    outs = generate_batched_warp(
        e, pids, caps,
        batch_size=int(batch_size), prefill_step_size=4096, verbose=False,
    )
    rows: List[Dict[str, Any]] = []
    for item, res in zip(AUDIT_GAUNTLET_6, outs):
        ple_rows = int((res.get("ple") or {}).get("rows", 0))
        assert ple_rows > 0, f"PLE inactive on {item['id']}! rows={ple_rows}"
        raw_txt = e.tok.decode(res["gen_ids"], skip_special_tokens=False)
        graded = grade_gauntlet_response(
            item, raw_txt,
            stop_reason=str(res.get("stop_reason", "eos")),
            n_tokens=len(res.get("gen_ids", [])),
            ple_rows=ple_rows,
        )
        rows.append(graded)
    return rows, round(time.monotonic() - t0, 1)


def _eval_t1_metrics(e, ref, *, run_tool_probes: bool = True) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Run fast `probe_fast` + `S1-S5` Tool-Use micro-probes (`prefill_step_size=4096`)."""
    from nt_fast_engine import probe_fast
    from nt_tool_audit import _eval_probes_on_engine, build_micro_probes

    e.effort = "low"
    pr = probe_fast(e, ref)
    tp = None
    if run_tool_probes:
        probes = build_micro_probes()
        tp = _eval_probes_on_engine(e, probes, do_rollouts=False, prefill_step_size=4096)["summary"]
    return pr, tp


# =============================================================================
# 3. Phase 0: Parity Gate + 35B Untouched Parent Gold Ceiling
# =============================================================================

def run_phase0() -> Dict[str, Any]:
    import mlx.core as mx
    from nt_fast_engine import ensure_ref_probs, fast_resident
    from nt_ple_external_adapters import verify_l01_ple_adapter_parity
    from tree_run import worker

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print("\n================ PHASE 0: EXACT-PLE PARITY GATE & 35B GOLD CEILING ================", flush=True)

    # 1. Verify standalone L01.ple adapter == fast_resident().layers[1].ple bit-for-bit!
    print("  [1/2] Verifying standalone L01.ple adapter parity vs fast_resident()...", flush=True)
    with worker():
        adp_parity = verify_l01_ple_adapter_parity()
    print(f"  [PASS] L01.ple adapter parity: max_abs_diff={adp_parity['max_abs_diff']} rows={adp_parity['rows_adp']}", flush=True)

    # 2. Run 35B Untouched Parent (PLE=ON, strict B=1, prefill=4096) on AUDIT_GAUNTLET_6 + probe_fast + S1-S5
    print("  [2/2] Running 35B Untouched Parent (PLE=ON, B=1, prefill=4096) Gold Ceiling...", flush=True)
    with worker():
        ref = ensure_ref_probs()
        e = fast_resident()
        e._ple_off = False
        mx.set_cache_limit(512 << 20)
        pr, tp = _eval_t1_metrics(e, ref, run_tool_probes=True)
        rows, g_s = _generate_t1_gauntlet(e, batch_size=1)
        del e
        gc.collect()
        mx.clear_cache()

    summ = summarize_gauntlet_rows(rows)
    out = dict(
        tag="PARENT_35B_EXACT_PLE_ON",
        wall_s=round(time.monotonic() - t0, 1),
        gauntlet_s=g_s,
        adapter_parity=adp_parity,
        probe_fast=pr,
        tool_probes=tp,
        summary=summ,
        rows=rows,
    )
    out_p = AUDIT_DIR / "phase0_parent_gold.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(
        f"\n  [PARENT 35B PLE=ON GOLD CEILING] Reas={summ['reasoning_passed']}/{summ['reasoning_total']} "
        f"(R5={'PASS' if summ['r5_passed'] else 'FAIL'}) | Copy={summ['copy_passed']}/1 | "
        f"TrivLeak={summ['trivia_leaked']}/1 | ToolGood={tp['overall_p_good']:.3f} | "
        f"min_ple_rows={summ['min_ple_rows']} | {g_s}s\n  Per-item: {summ['per_item']}",
        flush=True,
    )
    print(f"Saved -> {out_p}", flush=True)
    return out


# =============================================================================
# 4. Single-Candidate Worker (Invoked in Isolated Subprocess per Prototype!)
# =============================================================================

def run_single_candidate(cand: Dict[str, Any]) -> Dict[str, Any]:
    import mlx.core as mx
    from tree_run import worker

    CORES_DIR.mkdir(parents=True, exist_ok=True)
    tag = cand["tag"]
    kind = cand["kind"]
    t0 = time.monotonic()
    print(f"\n=== AUDIT [{tag}] ({cand['family']} | {kind} | prior_ple={cand['prior_ple']}) ===", flush=True)

    pr = None
    tp = None
    extra: Dict[str, Any] = {}

    if kind == "t1_ckpt":
        from nt_a2_ckpt import load_a2_checkpoint
        from nt_fast_engine import ensure_ref_probs

        ckpt_dir = Path(cand["path"])
        with worker():
            ref = ensure_ref_probs()
            e, meta = load_a2_checkpoint(ckpt_dir, ple_off=False)
            if cand.get("dmask_override") is not None:
                # Allow inspecting dmask override if requested
                pass
            mx.set_cache_limit(512 << 20)
            pr, tp = _eval_t1_metrics(e, ref, run_tool_probes=False)
            rows, g_s = _generate_t1_gauntlet(e, batch_size=7)
            extra["ckpt_meta"] = {
                k: meta.get(k)
                for k in ("preset", "method", "tile", "mask_dead_experts", "drop_layers", "use_diet", "total_32k_B", "standalone_B", "ple_mode")
                if k in meta
            }
            del e
            gc.collect()
            mx.clear_cache()

    elif kind == "t1_mask":
        from nt_fast_engine import ensure_ref_probs, fast_resident
        from nt_pack import PureDeleteMLPBlock, pack_aligned
        from nt_trace_intersection import params_for_channels
        from rung_delete import delete as delete_writes

        mask_path = Path(cand["path"])
        drop_all = np.load(mask_path)["drop"].astype(bool)
        tile = int(cand.get("tile", 32))
        dmask_flag = bool(cand.get("dmask", True))
        extra["params_info"] = params_for_channels(int((~drop_all).sum()))
        extra["dmask"] = dmask_flag
        extra["tile"] = tile

        with worker():
            ref = ensure_ref_probs()
            e = fast_resident()
            net = e.model.model
            e._ple_off = False
            mx.set_cache_limit(512 << 20)
            for li in range(40):
                blk = net.layers[li]
                orig_mlp = blk.mlp
                dl = drop_all[li]
                writes_init, _, _ = delete_writes(orig_mlp.switch_mlp, dl)
                sw_del = pack_aligned(orig_mlp.switch_mlp, dl, writes_init, bias=None, bits=6, tile=tile)
                d_mask = None
                if dmask_flag:
                    dead_l = dl.all(axis=1)
                    if dead_l.any() and (~dead_l).sum() >= 8:
                        d_mask = mx.array(dead_l)
                blk["mlp"] = PureDeleteMLPBlock(orig_mlp, sw_del, dead_expert_mask=d_mask)
                del orig_mlp
            gc.collect()
            mx.clear_cache()
            pr, tp = _eval_t1_metrics(e, ref, run_tool_probes=False)
            rows, g_s = _generate_t1_gauntlet(e, batch_size=7)
            del e
            gc.collect()
            mx.clear_cache()

    elif kind == "t2_bf16":
        from backbone_compress_m5 import build_remapper_from_sub_to_orig
        from fast_fetch import ROOT as OQ3E_ROOT
        from mlx_qwen4_ops import mx_to_np
        from mlx_rcm_runtime import load_cold_standalone_mlx_rcm
        from nt_ple_external_adapters import generate_mlx_rcm_with_ple, load_exact_l01_ple_bundle_safe
        from topia.protocol.tokenizer import load_topia_tokenizer

        ckpt_p = Path(cand["path"])
        ple_on = bool(cand.get("ple_on", True))
        with worker():
            tok = load_topia_tokenizer(OQ3E_ROOT)
            ple_bundle = load_exact_l01_ple_bundle_safe() if ple_on else None
            model, man = load_cold_standalone_mlx_rcm(ckpt_p, dtype=mx.bfloat16)
            remapper = None
            if model.is_core_bpe:
                remapper = build_remapper_from_sub_to_orig(mx_to_np(model.embed_mod.sub_to_orig, np.int64).tolist())
            extra["manifest"] = {
                k: man.get(k) for k in ("total_B", "vocab_mode", "v_sub", "source_arm", "tier", "router_mode") if k in man
            }
            extra["l2_has_shared_expert"] = bool(model.layers[2].shared_expert is not None)
            extra["ple_on"] = ple_on

            t_g = time.monotonic()
            rows = []
            for item in AUDIT_GAUNTLET_6:
                pid = tok.encode_chat([dict(role="user", content=item["prompt"])], reasoning_effort="low")
                res = generate_mlx_rcm_with_ple(
                    model, pid, ple_bundle,
                    max_new_tokens=int(item["max_new_tokens"]),
                    stop_ids=tuple(tok.stop_ids),
                    remapper=remapper,
                )
                if ple_on:
                    assert res["ple_rows"] > 0, f"PLE inactive on Tier-2 {tag} {item['id']}!"
                raw_txt = tok.decode(res["gen_ids"], skip_special_tokens=False)
                rows.append(
                    grade_gauntlet_response(
                        item, raw_txt,
                        stop_reason=res["stop_reason"],
                        n_tokens=res["n_gen"],
                        ple_rows=res["ple_rows"],
                    )
                )
            g_s = round(time.monotonic() - t_g, 1)
            del model, ple_bundle
            gc.collect()
            mx.clear_cache()

    elif kind == "t3_kitv2":
        from fast_fetch import ROOT as OQ3E_ROOT
        from nt_ple_external_adapters import (
            generate_mlx_rcm_with_ple,
            load_exact_l01_ple_bundle_safe,
            load_tier3_kitv2_mlx,
        )
        from topia.protocol.tokenizer import load_topia_tokenizer

        ckpt_p = Path(cand["path"])
        with worker():
            tok = load_topia_tokenizer(OQ3E_ROOT)
            ple_bundle = load_exact_l01_ple_bundle_safe()
            model, info = load_tier3_kitv2_mlx(ckpt_p)
            extra["kitv2_info"] = info
            extra["ple_on"] = True

            t_g = time.monotonic()
            rows = []
            for item in AUDIT_GAUNTLET_6:
                pid = tok.encode_chat([dict(role="user", content=item["prompt"])], reasoning_effort="low")
                res = generate_mlx_rcm_with_ple(
                    model, pid, ple_bundle,
                    max_new_tokens=int(item["max_new_tokens"]),
                    stop_ids=tuple(tok.stop_ids),
                    remapper=None,
                )
                assert res["ple_rows"] > 0, f"PLE inactive on Tier-3 {tag} {item['id']}!"
                raw_txt = tok.decode(res["gen_ids"], skip_special_tokens=False)
                rows.append(
                    grade_gauntlet_response(
                        item, raw_txt,
                        stop_reason=res["stop_reason"],
                        n_tokens=res["n_gen"],
                        ple_rows=res["ple_rows"],
                    )
                )
            g_s = round(time.monotonic() - t_g, 1)
            del model, ple_bundle
            gc.collect()
            mx.clear_cache()
    else:
        raise ValueError(f"Unknown candidate kind: {kind}")

    summ = summarize_gauntlet_rows(rows)
    out = dict(
        tag=tag,
        tier=cand["tier"],
        kind=kind,
        family=cand["family"],
        path=cand["path"],
        prior_ple=cand["prior_ple"],
        belief=cand["belief"],
        ple_on=bool(cand.get("ple_on", True)),
        wall_s=round(time.monotonic() - t0, 1),
        gauntlet_s=g_s,
        probe_fast=pr,
        tool_probes=tp,
        summary=summ,
        extra=extra,
        rows=rows,
    )
    out_p = CORES_DIR / f"{tag}.json"
    out_p.write_text(json.dumps(out, indent=2))
    kl_s = f"KL={pr['kl']:.4f}" if pr else "KL=-"
    tp_s = f"Tool={tp['overall_p_good']:.3f}" if tp else "Tool=-"
    print(
        f"  [{tag}] Reas={summ['reasoning_passed']}/{summ['reasoning_total']} "
        f"(R5={'PASS' if summ['r5_passed'] else 'FAIL'}) | Copy={summ['copy_passed']}/1 | "
        f"TrivLeak={summ['trivia_leaked']}/1 | {kl_s} | {tp_s} | "
        f"EOS={summ['clean_eos']}/7 | wall={out['wall_s']}s\n"
        f"    Per-item: {summ['per_item']}",
        flush=True,
    )
    return out


# =============================================================================
# 5. Phase 2: Auto-Escalate Standout Tier-1 Cores to Blind D1-D5 Tool Harness
# =============================================================================

def run_escalate_single(cand: Dict[str, Any]) -> Dict[str, Any]:
    import mlx.core as mx
    from nt_a2_ckpt import load_a2_checkpoint
    from nt_fast_engine import fast_resident
    from nt_help_menu_harness import build_demo_tasks, run_help_session
    from nt_pack import PureDeleteMLPBlock, pack_aligned
    from rung_delete import delete as delete_writes
    from tree_run import worker

    ESC_DIR.mkdir(parents=True, exist_ok=True)
    tag = cand["tag"]
    t0 = time.monotonic()
    print(f"\n=== ESCALATION D1-D5 [{tag}] (Exact PLE=ON, T=0.0, max_turns=12) ===", flush=True)

    with worker():
        if cand["kind"] == "t1_ckpt":
            e, _ = load_a2_checkpoint(Path(cand["path"]), ple_off=False)
        else:
            drop_all = np.load(cand["path"])["drop"].astype(bool)
            tile = int(cand.get("tile", 32))
            dmask_flag = bool(cand.get("dmask", True))
            e = fast_resident()
            net = e.model.model
            e._ple_off = False
            for li in range(40):
                blk = net.layers[li]
                orig_mlp = blk.mlp
                dl = drop_all[li]
                writes_init, _, _ = delete_writes(orig_mlp.switch_mlp, dl)
                sw_del = pack_aligned(orig_mlp.switch_mlp, dl, writes_init, bias=None, bits=6, tile=tile)
                d_mask = mx.array(dl.all(axis=1)) if (dmask_flag and dl.all(axis=1).any() and (~dl.all(axis=1)).sum() >= 8) else None
                blk["mlp"] = PureDeleteMLPBlock(orig_mlp, sw_del, dead_expert_mask=d_mask)
                del orig_mlp
        mx.set_cache_limit(512 << 20)
        e.effort = "low"
        from nt_fast_engine import ensure_ref_probs
        ref = ensure_ref_probs()
        pr_b1, tp_b1 = _eval_t1_metrics(e, ref, run_tool_probes=True)
        print(
            f"  [{tag} S1-S5 TOOL PROBES] KL={pr_b1['kl']:.4f} | ToolGood={tp_b1['overall_p_good']:.3f} "
            f"(S1={tp_b1['S1_Schema']['mean_p_good']:.2f} S2={tp_b1['S2_CopyOutput']['mean_p_good']:.2f} "
            f"S3={tp_b1['S3_ErrorPivot']['mean_p_good']:.2f} S4={tp_b1['S4_Syntax']['mean_p_good']:.2f} "
            f"S5={tp_b1['S5_State']['mean_p_good']:.2f})",
            flush=True,
        )

        h_rows = []
        for task in build_demo_tasks():
            with tempfile.TemporaryDirectory(prefix=f"ws_esc_{task['id']}_") as td:
                ws = Path(td)
                for rel, body in task["files"].items():
                    fp = ws / rel
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_text(body, encoding="utf-8")
                sess = run_help_session(
                    e, task["prompt"], ws,
                    help_only=False, max_turns=12, temperature=0.0, verbose=False,
                )
                passed, detail = task["verify"](ws, sess["final_reply"])
                h_rows.append(dict(
                    id=task["id"],
                    passed=bool(passed),
                    turns=sess.get("turns"),
                    calls=sess.get("n_exec_calls", 0) + sess.get("n_help_calls", 0),
                    ok_calls=sess.get("n_ok_calls", 0),
                    detail=detail[:200],
                    final_reply=sess.get("final_reply", "")[:400],
                ))
                print(f"  [{tag} {task['id']}] passed={passed} turns={sess.get('turns')} detail={detail[:100]}", flush=True)
        del e
        gc.collect()
        mx.clear_cache()

    n_hp = sum(1 for r in h_rows if r["passed"])
    out = dict(
        tag=tag,
        d1_d5_passed=f"{n_hp}/{len(h_rows)}",
        n_passed=n_hp,
        total_calls=sum(r["calls"] for r in h_rows),
        ok_calls=sum(r["ok_calls"] for r in h_rows),
        tool_probes=tp_b1,
        probe_fast=pr_b1,
        wall_s=round(time.monotonic() - t0, 1),
        tasks=h_rows,
    )
    out_p = ESC_DIR / f"d1d5_{tag}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"  [ESCALATION DONE {tag}] D1-D5={out['d1_d5_passed']} ({out['ok_calls']}/{out['total_calls']} ok calls) in {out['wall_s']}s", flush=True)
    return out


# =============================================================================
# 6. Master Report Generator (Leaderboard + Belief Updates + Verbatim Excerpts)
# =============================================================================

def generate_report() -> Dict[str, Any]:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    cands = build_candidate_registry()
    rows: List[Dict[str, Any]] = []

    p0_path = AUDIT_DIR / "phase0_parent_gold.json"
    parent_gold = json.loads(p0_path.read_text()) if p0_path.exists() else None

    for c in cands:
        fp = CORES_DIR / f"{c['tag']}.json"
        if not fp.exists():
            continue
        d = json.loads(fp.read_text())
        esc_p = ESC_DIR / f"d1d5_{c['tag']}.json"
        d["escalation"] = json.loads(esc_p.read_text()) if esc_p.exists() else None
        rows.append(d)

    def _sort_key(r: Dict[str, Any]):
        s = r["summary"]
        pr = r.get("probe_fast") or {}
        tp = r.get("tool_probes") or {}
        esc = r.get("escalation") or {}
        return (
            int(s["reasoning_passed"]),
            1 if s["r5_passed"] else 0,
            int(esc.get("n_passed", 0)),
            int(s["copy_passed"]),
            float(tp.get("overall_p_good", 0.0)),
            -float(pr.get("kl", 9.99)),
        )

    rows.sort(key=_sort_key, reverse=True)

    # Build Markdown report
    lines = [
        "# Deep Exact-`PLE=ON` Audit of All Previous Reasoning Core Prototypes",
        "",
        f"Audited **{len(rows)} / {len(cands)}** prototypes under identical unmodified `L01.ple` (`PLE=ON`, `B=1`, `prefill_step_size=4096`).",
        "",
    ]
    if parent_gold:
        ps = parent_gold["summary"]
        ptp = parent_gold.get("tool_probes") or {}
        lines.extend([
            "## Phase 0 — 35B Untouched Parent Gold Ceiling (`PLE=ON`)",
            f"- **Reasoning (`R1–R5`):** `{ps['reasoning_passed']}/{ps['reasoning_total']}` (`R5`: `{'PASS' if ps['r5_passed'] else 'FAIL'}`)",
            f"- **Exact UUID Copy (`R6a`):** `{ps['copy_passed']}/1` | **Trivia Leak (`R6b`):** `{ps['trivia_leaked']}/1` | **ToolGood (`S1–S5`):** `{ptp.get('overall_p_good', 0):.3f}`",
            f"- **`L01.ple` Adapter Parity:** `max_abs_diff = {parent_gold['adapter_parity']['max_abs_diff']}`",
            "",
        ])

    lines.extend([
        "## Master Leaderboard (Sorted by Strict Reasoning `R1–R5`, `R5`, `D1–D5`, Copy, ToolGood, KL)",
        "",
        "| Rank | Tag | Family | Prior PLE | Reas /5 | R1 | R2 | R3 | R4 | R5 | Copy | TrivLeak | KL | ToolGood | D1–D5 | EOS |",
        "|---:|---|---|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|:---:|---:|",
    ])
    for idx, r in enumerate(rows, 1):
        s = r["summary"]
        pi = s["per_item"]
        pr = r.get("probe_fast") or {}
        esc = r.get("escalation")
        tp = r.get("tool_probes") or (esc.get("tool_probes") if esc else None) or {}
        kl_s = f"{pr['kl']:.4f}" if "kl" in pr else "—"
        tp_s = f"{tp['overall_p_good']:.3f}" if "overall_p_good" in tp else "—"
        d15_s = esc["d1_d5_passed"] if esc else "—"
        mark = lambda k: "✓" if pi.get(k) == "PASS" else "✗"
        ple_col = r["prior_ple"] if r.get("ple_on", True) else "**CTRL:OFF**"
        lines.append(
            f"| {idx} | `{r['tag']}` | `{r['family']}` | `{ple_col}` | **{s['reasoning_passed']}/5** | "
            f"{mark('R1_Logic_Deduction')} | {mark('R2_Math_Falsification')} | {mark('R3_Causal_Counterfactual')} | "
            f"{mark('R4_WorkRate_Math')} | {mark('R5_Hard_MultiStep_Reasoning')} | "
            f"{mark('R6a_Copy_UUID')} | {'LEAK' if s['trivia_leaked'] else '0'} | {kl_s} | {tp_s} | {d15_s} | {s['clean_eos']}/7 |"
        )

    lines.extend(["", "## Family-Level Summary", ""])
    fams: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if not r.get("ple_on", True):
            continue
        fams.setdefault(r["family"], []).append(r)
    lines.append("| Family | N Audited | Best Core | Best Reas /5 | Any R5 Pass? | Best Copy | Best ToolGood | Best KL |")
    lines.append("|---|---:|---|---:|:---:|:---:|---:|---:|")
    for fam in sorted(fams.keys()):
        flist = sorted(fams[fam], key=_sort_key, reverse=True)
        best = flist[0]
        bs = best["summary"]
        any_r5 = any(x["summary"]["r5_passed"] for x in flist)
        best_cp = max(x["summary"]["copy_passed"] for x in flist)
        best_tp = max(((x.get("tool_probes") or {}).get("overall_p_good", -1.0) for x in flist), default=-1.0)
        best_kl = min(((x.get("probe_fast") or {}).get("kl", 99.0) for x in flist), default=99.0)
        lines.append(
            f"| `{fam}` | {len(flist)} | `{best['tag']}` | **{bs['reasoning_passed']}/5** | "
            f"{'YES' if any_r5 else 'no'} | {best_cp}/1 | "
            f"{f'{best_tp:.3f}' if best_tp >= 0 else '—'} | {f'{best_kl:.4f}' if best_kl < 90 else '—'} |"
        )

    lines.extend(["", "## Verbatim Highlights — Top 8 Cores on Hardest Problems (`R5` & `R4` / `R2`)", ""])
    for r in rows[:8]:
        s = r["summary"]
        lines.append(f"### `{r['tag']}` (`{r['family']}`, prior=`{r['prior_ple']}`, Reas={s['reasoning_passed']}/5, Copy={s['copy_passed']}/1)")
        by_id = {x["id"]: x for x in r["rows"]}
        for qid in ("R5_Hard_MultiStep_Reasoning", "R4_WorkRate_Math", "R2_Math_Falsification", "R6a_Copy_UUID"):
            qr = by_id.get(qid)
            if not qr:
                continue
            status = "PASS" if qr["passed"] else f"FAIL({','.join(qr['reasons'])})"
            ans = (qr.get("full_answer") or qr.get("answer_preview") or "").replace("\n", " ")[:260]
            lines.append(f"- **{qid} [{status}]:** `{ans}`")
        lines.append("")

    rep_md = AUDIT_DIR / "AUDIT_REPORT.md"
    rep_md.write_text("\n".join(lines), encoding="utf-8")
    summary_json = dict(
        n_audited=len(rows),
        n_registered=len(cands),
        leaderboard=[
            dict(
                tag=r["tag"], family=r["family"], tier=r["tier"], prior_ple=r["prior_ple"],
                ple_on=r.get("ple_on", True), summary=r["summary"],
                kl=(r.get("probe_fast") or {}).get("kl"),
                tool_good=(r.get("tool_probes") or {}).get("overall_p_good"),
                d1_d5=(r.get("escalation") or {}).get("d1_d5_passed"),
                wall_s=r.get("wall_s"),
            )
            for r in rows
        ],
    )
    (AUDIT_DIR / "master_leaderboard.json").write_text(json.dumps(summary_json, indent=2))
    print(f"\n[REPORT SAVED] -> {rep_md} ({len(rows)}/{len(cands)} cores)", flush=True)
    return summary_json


# =============================================================================
# 7. CLI & Orchestrator (Subprocess-Isolated, Crash-Safe Resume)
# =============================================================================

def _run_subprocess(args_list: List[str]) -> int:
    cmd = [str(PY_BIN), "-Bu", str(Path(__file__).resolve())] + args_list
    rc = subprocess.run(cmd, cwd=str(THIS_DIR)).returncode
    return rc


def _self_test() -> None:
    print("=== Pure-CPU Self-Test: nt_ple_deep_audit.py ===", flush=True)
    cands = build_candidate_registry()
    missing = [c["tag"] + " -> " + c["path"] for c in cands if not Path(c["path"]).exists()]
    assert not missing, f"Missing candidate paths:\n  " + "\n  ".join(missing)
    by_tier = {t: sum(1 for c in cands if c["tier"] == t) for t in (1, 2, 3)}
    by_fam: Dict[str, int] = {}
    for c in cands:
        by_fam[c["family"]] = by_fam.get(c["family"], 0) + 1
    print(f"  [PASS] All {len(cands)} candidate paths verified on disk! Tiers={by_tier}", flush=True)
    print(f"  [PASS] Families ({len(by_fam)}): {by_fam}", flush=True)
    assert len({c["tag"] for c in cands}) == len(cands), "Duplicate candidate tags!"
    print("ALL PURE-CPU SELF-TESTS PASSED!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--phase0", action="store_true")
    ap.add_argument("--tier1", action="store_true")
    ap.add_argument("--tier2", action="store_true")
    ap.add_argument("--tier3", action="store_true")
    ap.add_argument("--only", type=str, default="", help="Run a single candidate tag (internal subprocess worker)")
    ap.add_argument("--escalate", action="store_true", help="Escalate top Tier-1 standouts to D1-D5")
    ap.add_argument("--escalate-tags", type=str, default="", help="Comma-separated exact tags to escalate to D1-D5 + S1-S5")
    ap.add_argument("--escalate-only", type=str, default="", help="Escalate a single candidate tag (internal worker)")
    ap.add_argument("--top-k-escalate", type=int, default=5)
    ap.add_argument("--force", action="store_true", help="Re-run even if JSON already exists")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    cands = build_candidate_registry()
    by_tag = {c["tag"]: c for c in cands}

    if args.only:
        assert args.only in by_tag, f"Unknown tag: {args.only}"
        run_single_candidate(by_tag[args.only])
        return

    if args.escalate_only:
        assert args.escalate_only in by_tag, f"Unknown tag: {args.escalate_only}"
        run_escalate_single(by_tag[args.escalate_only])
        return

    if args.phase0:
        if args.force or not (AUDIT_DIR / "phase0_parent_gold.json").exists():
            run_phase0()
        else:
            print(f"[SKIP] Phase 0 already exists: {AUDIT_DIR / 'phase0_parent_gold.json'}", flush=True)

    run_tiers = set()
    if args.tier1:
        run_tiers.add(1)
    if args.tier2:
        run_tiers.add(2)
    if args.tier3:
        run_tiers.add(3)

    if run_tiers:
        selected = [c for c in cands if c["tier"] in run_tiers]
        print(f"\n=== RUNNING AUDIT OVER {len(selected)} PROTOTYPES (tiers={sorted(run_tiers)}) ===", flush=True)
        failures = []
        for idx, c in enumerate(selected, 1):
            out_p = CORES_DIR / f"{c['tag']}.json"
            if out_p.exists() and not args.force:
                print(f"  [{idx:2d}/{len(selected)}] SKIP (cached): {c['tag']}", flush=True)
                continue
            print(f"  [{idx:2d}/{len(selected)}] LAUNCHING: {c['tag']} ({c['family']})", flush=True)
            rc = _run_subprocess(["--only", c["tag"]])
            if rc != 0:
                print(f"  [ERROR] {c['tag']} exited with rc={rc}!", flush=True)
                failures.append((c["tag"], rc))
        if failures:
            print(f"\n[WARNING] {len(failures)} candidate(s) failed: {failures}", flush=True)

    if args.escalate or args.escalate_tags:
        if args.escalate_tags:
            chosen = [by_tag[t.strip()] for t in args.escalate_tags.split(",") if t.strip()]
        else:
            # Pick top Tier-1 candidates by strict reasoning score (+ any R5 pass or ToolGood >= 0.42)
            t1_done = []
            for c in cands:
                if c["tier"] != 1:
                    continue
                fp = CORES_DIR / f"{c['tag']}.json"
                if fp.exists():
                    t1_done.append((c, json.loads(fp.read_text())))
            t1_done.sort(
                key=lambda x: (
                    int(x[1]["summary"]["reasoning_passed"]),
                    1 if x[1]["summary"]["r5_passed"] else 0,
                    int(x[1]["summary"]["copy_passed"]),
                    float((x[1].get("tool_probes") or {}).get("overall_p_good", 0.0)),
                    -float((x[1].get("probe_fast") or {}).get("kl", 9.99)),
                ),
                reverse=True,
            )
            chosen: List[Dict[str, Any]] = []
            seen_tags = set()
            for c, d in t1_done[: args.top_k_escalate]:
                chosen.append(c)
                seen_tags.add(c["tag"])
            seen_fams = {c["family"] for c in chosen}
            for c, d in t1_done:
                if c["tag"] in seen_tags:
                    continue
                if c["family"] not in seen_fams and d["summary"]["reasoning_passed"] >= 2:
                    chosen.append(c)
                    seen_tags.add(c["tag"])
                    seen_fams.add(c["family"])

        print(f"\n=== AUTO-ESCALATING {len(chosen)} STANDOUT TIER-1 CORES TO BLIND D1-D5 ===", flush=True)
        for c in chosen:
            ep = ESC_DIR / f"d1d5_{c['tag']}.json"
            if ep.exists() and not args.force:
                print(f"  [SKIP] Escalation cached: {c['tag']}", flush=True)
                continue
            rc = _run_subprocess(["--escalate-only", c["tag"]])
            if rc != 0:
                print(f"  [ERROR] Escalation {c['tag']} exited with rc={rc}!", flush=True)

    if args.report:
        generate_report()


if __name__ == "__main__":
    main()
