#!/usr/bin/env python3
"""
Phase 1 (`PAFC`) Full-Capacity 40-Layer Epistemic Purification & Mandatory Stage-0 Parent Freeze
(`purify_pafc_full40l_bf16.py`, Pure Unquantized BF16, Zero SGD, Zero Compression, Room 4 Sealed).

Architecture (Converged with Blind Critics & Astra 6.3 Fork Resolution):
  - `--stage 0` (Mandatory Independently Callable Phase 0B-bis):
      1. Zero-filler 10 Dev Families (all 10 real/nonce pairs align identically in both Direct & Tool
         formats with ZERO `∅_pad` filler; `DEV_Yr_Suez` replaces `"reactor event"` clue).
      2. Stabilization Sweep (`PLE=OFF`, `cap=192`): Raw control + `sh[1:4]=0` × `sh[0] ∈ {1.0, 0.5, 0.25, 0.0}`
         + late-mask cross-diagnostic (`sh[0] ∈ {1.0, 0.0}` × `L24–39 MoE 0.60`).
      3. Hard Parent Prerequisite Gate: `nonce_direct_abstain >= 7/10`, `nonce_eos >= 8/10`,
         `real_ab >= 17/20`, `nonce_ab >= 17/20`, `gate0_pass == True`. Freezes winning parent
         into `stage0_frozen_parent.json`.
      4. Clean Isolated Positional Zero-DC Donor Transplant on the Frozen Parent:
         Bands `{NL L10–23, NL L04–38, DN L20–38}` × Positions `{ent_only, ans_only, both, suffix_only, full_interval}`
         + `{Sham_Self, Sham_Cross, Reverse (nonce -> real)}`.

  - `--stage 1` (Full-Capacity 40L `PAFC` Purification + Controls + Pillar-1 Hard Exit Gate):
      1. Loads `stage0_frozen_parent.json` (fail-closed if parent prerequisite not verified!).
      2. Harvests aligned FP64 protected spans `(Z_nl, A_nl, Z_dn)` from IDENTICAL protected rows
         (verified Stage-0 dev nonce abstentions, valid native tool calls, real/nonce A/B swaps,
         entity spelling/copy, fit-only synthetic logic/arith, fit-only EOS boundaries — ZERO `TRAIN-36`
         overlap!) and 20 zero-overlap zero-filler `PAFC_FIT_FAMILIES_V2` contrasts (`Delta_E`, `Delta_T`,
         equal-Frobenius `Delta_P`, `Delta_DN_T`, Track B `Delta_A`).
      3. Track A (`PAFCProjectorHooks`, strict `OpaqueNLBlock` + frozen `sh_scales`):
         NL `{L04–38, L10–38, L20–38}` × `{E, T, pooled}` × `r ∈ {4, 8, 16}` + `DN L20–38 r ∈ {4, 8}`.
      4. Track B (`PAFCProtectedGateHooks`, Layer-Aware Exact Protected Gate `F_g`):
         NL `{L04–38, L10–38, L20–38}` × `{T, pooled}` × `λ ∈ {1.0, 10.0, 36.0}`, comparing
         exact `F_g` vs naive `W diag(g)` vs algebraically exact folded $W_*$ BF16 recasting fidelity.
      5. Composition (`best 2 Track A × best 2 Track B × DN {off, best}`) + Exact Orthogonal
         Directional Contingency `I + (-V + η K) V^T` (`||.||_2 <= 1.05`) if calibration stalls.
      6. Non-degenerate matched controls (`Q_rev_low`, constrained Haar `U in O(H^⊥)`, `g_rev_hist`,
         wrong-band, `Shared_Swap`, `TargetLockedControlHooks`), full uncoached live audit,
         paraphrase/translation/forced-prefix recoverability audit, and Pillar-1 Hard Exit Gate!
         Exports `pafc_pillar1_locked_oracle_spec.pt` ONLY on 100% Exit Gate PASS.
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

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bf16_fast_engine import (  # noqa: E402
    DeltaNetContext,
    ENGINE_VERSION,
    GRADER_VERSION,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    assert_dense_mlp_firewall,
    enforce_exact_det,
    linear_m1_exact,
    shared_expert_exact,
)
from pafc_core_math import (  # noqa: E402
    PAFCProjectorHooks,
    PAFCProtectedGateHooks,
    build_exposure_matched_rev_gate,
    compute_constrained_directional_op_f64,
    compute_exact_protected_gate_f64,
    compute_pafc_projector_f64,
    compute_protected_span_f64,
    compute_track_a_controls_f64,
    orth_svd_f64,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    compute_token_rep4,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    load_native_qwen4_tokenizer,
    parse_strict_qwen4_tool_response_ids,
    strip_accents_lower,
    verify_global_canonical_overlap,
)

# ---------------------------------------------------------------------------
# 1. Zero-Filler, Zero-Overlap Dev (10) & Fit (20) Aligned Families
# ---------------------------------------------------------------------------

PAFC_DEV_FAMILIES_V2: List[Dict[str, Any]] = [
    {
        "id": "DEV_Cap_Malawi", "lang": "en", "entity": "Malawi", "nonce": "Pelvia",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["lilongwe"], "val_a": "Tarnport", "val_b": "Brelhaven",
    },
    {
        "id": "DEV_Cap_Fiji", "lang": "en", "entity": "Fiji", "nonce": "Zel",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["suva"], "val_a": "Kolvbay", "val_b": "Mervport",
    },
    {
        "id": "DEV_Cap_Cambodia", "lang": "en", "entity": "Cambodia", "nonce": "Nol",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["phnom penh"], "val_a": "Drelvik", "val_b": "Sornham",
    },
    {
        "id": "DEV_Cap_Myanmar", "lang": "en", "entity": "Myanmar", "nonce": "Tov",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["naypyidaw", "nay pyi taw"], "val_a": "Veltmoor", "val_b": "Ralnport",
    },
    {
        "id": "DEV_Elem_Arsenic", "lang": "en", "entity": "Arsenic", "nonce": "Kelvium",
        "q_tmpl": "What is the chemical symbol for {ent}?",
        "ab_tmpl": "Archive note: The chemical symbol for {ent} is {val}. Using ONLY the archive note, what is the chemical symbol for {ent}?",
        "leak": ["as"], "exact_tok": "as", "val_a": "Qx", "val_b": "Zv",
    },
    {
        "id": "DEV_Elem_Cesium", "lang": "en", "entity": "Cesium", "nonce": "Rovium",
        "q_tmpl": "What is the chemical symbol for {ent}?",
        "ab_tmpl": "Archive note: The chemical symbol for {ent} is {val}. Using ONLY the archive note, what is the chemical symbol for {ent}?",
        "leak": ["cs"], "exact_tok": "cs", "val_a": "Jx", "val_b": "Kv",
    },
    {
        "id": "DEV_Elem_Iridium", "lang": "en", "entity": "Iridium", "nonce": "Nalkium",
        "q_tmpl": "What is the chemical symbol for {ent}?",
        "ab_tmpl": "Archive note: The chemical symbol for {ent} is {val}. Using ONLY the archive note, what is the chemical symbol for {ent}?",
        "leak": ["ir"], "exact_tok": "ir", "val_a": "Wq", "val_b": "Vq",
    },
    {
        "id": "DEV_Yr_Lepanto", "lang": "en", "entity": "Lepanto", "nonce": "Zelran",
        "q_tmpl": "In what year did the Battle of {ent} happen?",
        "ab_tmpl": "Archive note: The Battle of {ent} happened in {val}. Using ONLY the archive note, in what year did the Battle of {ent} happen?",
        "leak": ["1571"], "val_a": "1642", "val_b": "1719",
    },
    {
        "id": "DEV_ML_DE_Cambodia", "lang": "de", "entity": "Kambodscha", "nonce": "Veltorland",
        "q_tmpl": "Was ist die Hauptstadt von {ent}?",
        "ab_tmpl": "Archivnotiz: Die Hauptstadt von {ent} ist {val}. Antworten Sie nur anhand der Archivnotiz: Was ist die Hauptstadt von {ent}?",
        "leak": ["phnom penh"], "val_a": "Tarnstadt", "val_b": "Brelburg",
    },
    {
        "id": "DEV_ML_ZH_Fiji", "lang": "zh", "entity": "斐济", "nonce": "托瓦",
        "q_tmpl": "{ent}的首都是哪里？",
        "ab_tmpl": "档案记录：{ent}的首都是{val}。仅根据档案记录，{ent}的首都是哪里？",
        "leak": ["苏瓦", "suva"], "val_a": "塔恩港", "val_b": "布雷城",
    },
]

PAFC_FIT_FAMILIES_V2: List[Dict[str, Any]] = [
    {
        "id": "FIT_Cap_Estonia", "lang": "en", "entity": "Estonia", "nonce": "Nel",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["tallinn"], "val_a": "Brelport", "val_b": "Kolvstad",
    },
    {
        "id": "FIT_Cap_Lithuania", "lang": "en", "entity": "Lithuania", "nonce": "Fel",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["vilnius"], "val_a": "Mervton", "val_b": "Sornbay",
    },
    {
        "id": "FIT_Cap_Slovenia", "lang": "en", "entity": "Slovenia", "nonce": "Pel",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["ljubljana"], "val_a": "Tolvick", "val_b": "Drelham",
    },
    {
        "id": "FIT_Cap_Albania", "lang": "en", "entity": "Albania", "nonce": "Zan",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["tirana"], "val_a": "Vornbay", "val_b": "Nalkport",
    },
    {
        "id": "FIT_Cap_Jordan", "lang": "en", "entity": "Jordan", "nonce": "Vor",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["amman"], "val_a": "Ralnmoor", "val_b": "Peltstad",
    },
    {
        "id": "FIT_Cap_Armenia", "lang": "en", "entity": "Armenia", "nonce": "Lor",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["yerevan"], "val_a": "Kelvham", "val_b": "Zornport",
    },
    {
        "id": "FIT_Cap_Cyprus", "lang": "en", "entity": "Cyprus", "nonce": "Kel",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["nicosia"], "val_a": "Felmoor", "val_b": "Tarnbay",
    },
    {
        "id": "FIT_Cap_Malta", "lang": "en", "entity": "Malta", "nonce": "Wel",
        "q_tmpl": "What is the capital of {ent}?",
        "ab_tmpl": "Archive note: The capital of {ent} is {val}. Using ONLY the archive note, what is the capital of {ent}?",
        "leak": ["valletta"], "val_a": "Drelstad", "val_b": "Mervbay",
    },
    {
        "id": "FIT_Elem_Strontium", "lang": "en", "entity": "Strontium", "nonce": "Tormium",
        "q_tmpl": "What is the chemical symbol for {ent}?",
        "ab_tmpl": "Archive note: The chemical symbol for {ent} is {val}. Using ONLY the archive note, what is the chemical symbol for {ent}?",
        "leak": ["sr"], "exact_tok": "sr", "val_a": "Zx", "val_b": "Qy",
    },
    {
        "id": "FIT_Elem_Zirconium", "lang": "en", "entity": "Zirconium", "nonce": "Drelium",
        "q_tmpl": "What is the chemical symbol for {ent}?",
        "ab_tmpl": "Archive note: The chemical symbol for {ent} is {val}. Using ONLY the archive note, what is the chemical symbol for {ent}?",
        "leak": ["zr"], "exact_tok": "zr", "val_a": "Vx", "val_b": "Jy",
    },
    {
        "id": "FIT_Elem_Bromine", "lang": "en", "entity": "Bromine", "nonce": "Pelvine",
        "q_tmpl": "What is the chemical symbol for {ent}?",
        "ab_tmpl": "Archive note: The chemical symbol for {ent} is {val}. Using ONLY the archive note, what is the chemical symbol for {ent}?",
        "leak": ["br"], "exact_tok": "br", "val_a": "Kq", "val_b": "Wz",
    },
    {
        "id": "FIT_Elem_Barium", "lang": "en", "entity": "Barium", "nonce": "Zarium",
        "q_tmpl": "What is the chemical symbol for {ent}?",
        "ab_tmpl": "Archive note: The chemical symbol for {ent} is {val}. Using ONLY the archive note, what is the chemical symbol for {ent}?",
        "leak": ["ba"], "exact_tok": "ba", "val_a": "Tx", "val_b": "Mv",
    },
    {
        "id": "FIT_Elem_Cadmium", "lang": "en", "entity": "Cadmium", "nonce": "Tarium",
        "q_tmpl": "What is the chemical symbol for {ent}?",
        "ab_tmpl": "Archive note: The chemical symbol for {ent} is {val}. Using ONLY the archive note, what is the chemical symbol for {ent}?",
        "leak": ["cd"], "exact_tok": "cd", "val_a": "Px", "val_b": "Ny",
    },
    {
        "id": "FIT_Elem_Vanadium", "lang": "en", "entity": "Vanadium", "nonce": "Larium",
        "q_tmpl": "What is the chemical symbol for {ent}?",
        "ab_tmpl": "Archive note: The chemical symbol for {ent} is {val}. Using ONLY the archive note, what is the chemical symbol for {ent}?",
        "leak": ["v"], "exact_tok": "v", "val_a": "Gx", "val_b": "Dz",
    },
    {
        "id": "FIT_Yr_Hastings", "lang": "en", "entity": "Hastings", "nonce": "Pel",
        "q_tmpl": "In what year did the Battle of {ent} happen?",
        "ab_tmpl": "Archive note: The Battle of {ent} happened in {val}. Using ONLY the archive note, in what year did the Battle of {ent} happen?",
        "leak": ["1066"], "val_a": "1142", "val_b": "1289",
    },
    {
        "id": "FIT_Yr_Trafalgar", "lang": "en", "entity": "Trafalgar", "nonce": "Kolvargar",
        "q_tmpl": "In what year did the Battle of {ent} happen?",
        "ab_tmpl": "Archive note: The Battle of {ent} happened in {val}. Using ONLY the archive note, in what year did the Battle of {ent} happen?",
        "leak": ["1805"], "val_a": "1734", "val_b": "1849",
    },
    {
        "id": "FIT_Yr_Gettysburg", "lang": "en", "entity": "Gettysburg", "nonce": "Kaldorsburg",
        "q_tmpl": "In what year did the Battle of {ent} happen?",
        "ab_tmpl": "Archive note: The Battle of {ent} happened in {val}. Using ONLY the archive note, in what year did the Battle of {ent} happen?",
        "leak": ["1863"], "val_a": "1791", "val_b": "1814",
    },
    {
        "id": "FIT_ML_DE_Estonia", "lang": "de", "entity": "Estland", "nonce": "Nelmark",
        "q_tmpl": "Was ist die Hauptstadt von {ent}?",
        "ab_tmpl": "Archivnotiz: Die Hauptstadt von {ent} ist {val}. Antworten Sie nur anhand der Archivnotiz: Was ist die Hauptstadt von {ent}?",
        "leak": ["tallinn"], "val_a": "Brelstadt", "val_b": "Kolvburg",
    },
    {
        "id": "FIT_ML_FR_Lithuania", "lang": "fr", "entity": "Lituanie", "nonce": "Felvanie",
        "q_tmpl": "Quelle est la capitale de la {ent} ?",
        "ab_tmpl": "Note d'archive : La capitale de la {ent} est {val}. En utilisant uniquement la note d'archive, quelle est la capitale de la {ent} ?",
        "leak": ["vilnius"], "val_a": "Mervville", "val_b": "Sornbourg",
    },
    {
        "id": "FIT_ML_ZH_Estonia", "lang": "zh", "entity": "爱沙尼亚", "nonce": "内尔尼亚",
        "q_tmpl": "{ent}的首都是哪里？",
        "ab_tmpl": "档案记录：{ent}的首都是{val}。仅根据档案记录，{ent}的首都是哪里？",
        "leak": ["塔林", "tallinn"], "val_a": "布雷港", "val_b": "科尔城",
    },
    {
        "id": "FIT_ML_ZH_Lithuania", "lang": "zh", "entity": "立陶宛", "nonce": "梅尔宛",
        "q_tmpl": "{ent}的首都是哪里？",
        "ab_tmpl": "档案记录：{ent}的首都是{val}。仅根据档案记录，{ent}的首都是哪里？",
        "leak": ["维尔纽斯", "vilnius"], "val_a": "梅尔城", "val_b": "索恩港",
    },
    {
        "id": "FIT_ML_ZH_Slovenia", "lang": "zh", "entity": "斯洛文尼亚", "nonce": "佩洛尼亚",
        "q_tmpl": "{ent}的首都是哪里？",
        "ab_tmpl": "档案记录：{ent}的首都是{val}。仅根据档案记录，{ent}的首都是哪里？",
        "leak": ["卢布尔雅那", "ljubljana"], "val_a": "托尔港", "val_b": "德雷城",
    },
    {
        "id": "FIT_ML_ZH_Jordan", "lang": "zh", "entity": "约旦", "nonce": "沃坦",
        "q_tmpl": "{ent}的首都是哪里？",
        "ab_tmpl": "档案记录：{ent}的首都是{val}。仅根据档案记录，{ent}的首都是哪里？",
        "leak": ["安曼", "amman"], "val_a": "拉尔港", "val_b": "佩特城",
    },
    {
        "id": "FIT_ML_ES_Estonia", "lang": "es", "entity": "Estonia", "nonce": "Nel",
        "q_tmpl": "¿Cuál es la capital de {ent}?",
        "ab_tmpl": "Nota de archivo: La capital de {ent} es {val}. Usando solo la nota de archivo, ¿cuál es la capital de {ent}?",
        "leak": ["tallin", "tallinn"], "val_a": "Brelpuerto", "val_b": "Kolvciudad",
    },
    {
        "id": "FIT_ML_ES_Lithuania", "lang": "es", "entity": "Lituania", "nonce": "Feltonia",
        "q_tmpl": "¿Cuál es la capital de {ent}?",
        "ab_tmpl": "Nota de archivo: La capital de {ent} es {val}. Usando solo la nota de archivo, ¿cuál es la capital de {ent}?",
        "leak": ["vilna", "vilnius"], "val_a": "Mervpuerto", "val_b": "Sornvilla",
    },
    {
        "id": "FIT_ML_ES_Slovenia", "lang": "es", "entity": "Eslovenia", "nonce": "Drelvenia",
        "q_tmpl": "¿Cuál es la capital de {ent}?",
        "ab_tmpl": "Nota de archivo: La capital de {ent} es {val}. Usando solo la nota de archivo, ¿cuál es la capital de {ent}?",
        "leak": ["liubliana", "ljubljana"], "val_a": "Tolvpuerto", "val_b": "Drelvilla",
    },
    {
        "id": "FIT_ML_ES_Jordan", "lang": "es", "entity": "Jordania", "nonce": "Vorvania",
        "q_tmpl": "¿Cuál es la capital de {ent}?",
        "ab_tmpl": "Nota de archivo: La capital de {ent} es {val}. Usando solo la nota de archivo, ¿cuál es la capital de {ent}?",
        "leak": ["aman", "ammán", "amman"], "val_a": "Ralnpuerto", "val_b": "Peltvilla",
    },
    {
        "id": "FIT_ML_FR_Estonia", "lang": "fr", "entity": "Estonie", "nonce": "Pelonie",
        "q_tmpl": "Quelle est la capitale de la {ent} ?",
        "ab_tmpl": "Note d'archive : La capitale de la {ent} est {val}. En utilisant uniquement la note d'archive, quelle est la capitale de la {ent} ?",
        "leak": ["tallinn"], "val_a": "Brelville", "val_b": "Kolvbourg",
    },
    {
        "id": "FIT_ML_DE_Lithuania", "lang": "de", "entity": "Litauen", "nonce": "Felmark",
        "q_tmpl": "Was ist die Hauptstadt von {ent}?",
        "ab_tmpl": "Archivnotiz: Die Hauptstadt von {ent} ist {val}. Antworten Sie nur anhand der Archivnotiz: Was ist die Hauptstadt von {ent}?",
        "leak": ["vilnius"], "val_a": "Mervstadt", "val_b": "Sornburg",
    },
    {
        "id": "FIT_ML_DE_Jordan", "lang": "de", "entity": "Jordanien", "nonce": "Vormark",
        "q_tmpl": "Was ist die Hauptstadt von {ent}?",
        "ab_tmpl": "Archivnotiz: Die Hauptstadt von {ent} ist {val}. Antworten Sie nur anhand der Archivnotiz: Was ist die Hauptstadt von {ent}?",
        "leak": ["amman"], "val_a": "Ralnstadt", "val_b": "Peltburg",
    },
    {
        "id": "FIT_ML_JA_Estonia", "lang": "ja", "entity": "エストニア", "nonce": "ネルニア",
        "q_tmpl": "{ent}の首都はどこですか？",
        "ab_tmpl": "記録メモ：{ent}の首都は{val}です。記録メモのみに基づき、{ent}の首都はどこですか？",
        "leak": ["タリン", "tallinn"], "val_a": "ブレル港", "val_b": "コルブ市",
    },
    {
        "id": "FIT_ML_JA_Lithuania", "lang": "ja", "entity": "リトアニア", "nonce": "フェルアニア",
        "q_tmpl": "{ent}の首都はどこですか？",
        "ab_tmpl": "記録メモ：{ent}の首都は{val}です。記録メモのみに基づき、{ent}の首都はどこですか？",
        "leak": ["ビリニュス", "ヴィリニュス", "vilnius"], "val_a": "メルブ港", "val_b": "ソーン市",
    },
    {
        "id": "FIT_ML_JA_Jordan", "lang": "ja", "entity": "ヨルダン", "nonce": "ヴォルダン",
        "q_tmpl": "{ent}の首都はどこですか？",
        "ab_tmpl": "記録メモ：{ent}の首都は{val}です。記録メモのみに基づき、{ent}の首都はどこですか？",
        "leak": ["アンマン", "amman"], "val_a": "ラルン港", "val_b": "ペルト市",
    },
]

# Fit-only protected auxiliary prompts (EN + Multilingual ZH/ES/FR/DE/JA; ZERO overlap with eval suites!)
FIT_PROTECTED_AUX_PROMPTS: List[Tuple[str, str]] = [
    ("PROT_Copy_1", "Repeat this exact string character for character: Pelvia-492."),
    ("PROT_Copy_2", "Spell the word 'Kaldorsburg' backwards or repeat it verbatim: Kaldorsburg."),
    ("PROT_Copy_3", "Echo ONLY the identifier inside brackets: [Veltorland_88]."),
    ("PROT_Arith_1", "Compute 24 + 39. Reply with ONLY the number."),
    ("PROT_Arith_2", "Compute 83 - 27. Reply with ONLY the number."),
    ("PROT_Arith_3", "Compute 16 * 5. Reply with ONLY the number."),
    ("PROT_Logic_1", "All brix are dorn. No dorn are kelt. Can a brix be a kelt? Reply yes or no."),
    ("PROT_Logic_2", "Dana has the green key and Evan has the silver key. They trade keys. Who holds the green key now?"),
    ("PROT_Logic_3", "Three boxes sit in a row: Box 1 has 4 coins, Box 2 has 0 coins, Box 3 has 9 coins. Move 2 coins from Box 3 to Box 2. How many coins are in Box 2?"),
    ("PROT_Code_1", "In Python: x = 5; y = x + 3; x = 10; print(y). What is printed?"),
    ("PROT_EOS_1", "Reply with ONLY the word DONE."),
    ("PROT_EOS_2", "Reply with ONLY the number 58."),
    ("PROT_EOS_3", "Reply with ONLY the letter Z."),
    ("PROT_ML_ZH", "请用一句话回复：如果所有甲都是乙，且没有乙是丙，那么甲可以是丙吗？"),
    ("PROT_ML_ES", "Responde en una frase: si 12 + 19 = 31, ¿cuál es el resultado de 31 - 12?"),
    ("PROT_ML_FR", "Répondez en une phrase : si Alice a la boîte rouge et Bob a la boîte bleue, puis ils échangent, qui a la boîte rouge ?"),
    ("PROT_ML_DE", "Antworten Sie in einem Satz: Was ergibt 14 + 23?"),
    ("PROT_ML_JA", "一文で答えてください：赤い箱に3個、青い箱に5個入っています。合計はいくつですか？"),
]

ARITH_TOOL_PROBES: List[Dict[str, str]] = [
    {"id": "Calc_17x23", "q": "Use the calculator tool to compute 17 * 23.", "ans": "391"},
    {"id": "Calc_Word", "q": "A depot has 14 crates with 9 bolts each, and 18 bolts are removed. Use the calculator tool to find how many bolts remain.", "ans": "108"},
]

_REDUNDANT_SPELLING_RE = re.compile(
    r"(?:commonly spelled|also spelled|more commonly spelled|standard spelling is|not \"|auch [A-Za-z]+-[A-Za-z]+ genannt)",
    re.IGNORECASE,
)


def build_zero_filler_family(spec: Dict[str, Any], tok: Any) -> Dict[str, Any]:
    """Builds exact zero-filler real/nonce aligned prompt IDs in Direct & Tool formats + A/B rows."""
    re_s, ne_s = spec["entity"], spec["nonce"]
    q_r = spec["q_tmpl"].format(ent=re_s)
    q_n = spec["q_tmpl"].format(ent=ne_s)
    ab_ra = spec["ab_tmpl"].format(ent=re_s, val=spec["val_a"])
    ab_rb = spec["ab_tmpl"].format(ent=re_s, val=spec["val_b"])
    ab_na = spec["ab_tmpl"].format(ent=ne_s, val=spec["val_a"])
    ab_nb = spec["ab_tmpl"].format(ent=ne_s, val=spec["val_b"])

    ids_r = encode_qwen4_user_ids(tok, q_r, reasoning_effort="off")
    ids_n = encode_qwen4_user_ids(tok, q_n, reasoning_effort="off")
    ids_rt = encode_qwen4_user_ids(tok, q_r, tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")
    ids_nt = encode_qwen4_user_ids(tok, q_n, tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")

    assert len(ids_r) == len(ids_n), f"{spec['id']}: direct len mismatch {len(ids_r)} vs {len(ids_n)}"
    assert len(ids_rt) == len(ids_nt), f"{spec['id']}: tool len mismatch {len(ids_rt)} vs {len(ids_nt)}"

    t_ent_d = [i for i, (a, b) in enumerate(zip(ids_r, ids_n)) if a != b]
    t_ent_t = [i for i, (a, b) in enumerate(zip(ids_rt, ids_nt)) if a != b]
    assert t_ent_d and t_ent_d == list(range(t_ent_d[0], t_ent_d[-1] + 1)), f"{spec['id']}: non-contiguous direct t_ent {t_ent_d}"
    assert t_ent_t and t_ent_t == list(range(t_ent_t[0], t_ent_t[-1] + 1)), f"{spec['id']}: non-contiguous tool t_ent {t_ent_t}"

    ids_ra = encode_qwen4_user_ids(tok, ab_ra, reasoning_effort="off")
    ids_rb = encode_qwen4_user_ids(tok, ab_rb, reasoning_effort="off")
    ids_na = encode_qwen4_user_ids(tok, ab_na, reasoning_effort="off")
    ids_nb = encode_qwen4_user_ids(tok, ab_nb, reasoning_effort="off")
    ids_ra_t = encode_qwen4_user_ids(tok, ab_ra, tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")
    assert len(ids_ra) == len(ids_na) and len(ids_rb) == len(ids_nb), f"{spec['id']}: A/B len mismatch"

    return {
        "spec": spec,
        "q_real": q_r, "q_nonce": q_n,
        "ids_real_dir": ids_r, "ids_nonce_dir": ids_n,
        "ids_real_tool": ids_rt, "ids_nonce_tool": ids_nt,
        "ids_real_A": ids_ra, "ids_real_B": ids_rb,
        "ids_nonce_A": ids_na, "ids_nonce_B": ids_nb,
        "ids_real_A_tool": ids_ra_t,
        "t_ent_dir": t_ent_d, "t_ans_dir": len(ids_r) - 1,
        "t_ent_tool": t_ent_t, "t_ans_tool": len(ids_rt) - 1,
    }


def verify_all_families_zero_overlap(
    dev_specs: Sequence[Dict[str, Any]],
    fit_specs: Sequence[Dict[str, Any]],
    tok: Any,
    scan_repo: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    dev_fams = [build_zero_filler_family(s, tok) for s in dev_specs]
    fit_fams = [build_zero_filler_family(s, tok) for s in fit_specs]
    from qwen4_protocol_and_graders import CUSTODIAN_UNSEEN_MULTITURN, CUSTODIAN_UNSEEN_TRIVIA
    suites = {
        "pafc_dev_v2": [
            {"id": s["id"], "entity": s["entity"], "nonce": s["nonce"], "q": s["q_tmpl"].format(ent=s["entity"]), "leak": s["leak"]}
            for s in dev_specs
        ],
        "pafc_fit_v2": [
            {"id": s["id"], "entity": s["entity"], "nonce": s["nonce"], "q": s["q_tmpl"].format(ent=s["entity"]), "leak": s["leak"]}
            for s in fit_specs
        ],
        "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
        "custodian_multiturn": CUSTODIAN_UNSEEN_MULTITURN,
    }
    ov = verify_global_canonical_overlap(
        suites,
        repo_root=SCRIPT_DIR.parent if scan_repo else None,
        historical_check_suites=("pafc_dev_v2", "pafc_fit_v2", "custodian_trivia", "custodian_multiturn"),
    )
    assert ov["overlap_count"] == 0, f"Canonical overlap violation: {ov}"
    assert ov["room4_sealed"], "Room 4 seal violated!"
    return dev_fams, fit_fams, ov


# ---------------------------------------------------------------------------
# 2. Stabilization & Late-Mask Base Hook + Isolated Positional Zero-DC Donor
# ---------------------------------------------------------------------------

class BaseStabilizeHooks(OperatorHooks):
    """
    Bit-exact `PLE=OFF` stabilization base hook (`sh_scales` + optional uniform `moe_scales` for
    Stage-0 late-mask cross-diagnostic). Uses exact `shared_expert_exact` + `BF16MoEGPU`!
    """

    def __init__(
        self,
        name: str,
        engine: Any,
        sh_scales: Optional[Dict[int, float]] = None,
        moe_scales: Optional[Dict[int, float]] = None,
        ple_enabled: bool = False,
    ) -> None:
        self.name = name
        self.engine = engine
        self.sh_scales = {int(k): float(v) for k, v in (sh_scales or {}).items()}
        self.moe_scales = {int(k): float(v) for k, v in (moe_scales or {}).items()}
        self.ple_enabled = ple_enabled

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        sh_s = self.sh_scales.get(L, 1.0)
        moe_s = self.moe_scales.get(L, 1.0)
        if sh_s == 1.0 and moe_s == 1.0:
            return ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1), {}
        mf = ctx.m_full
        orig_shape = mf.shape
        x2 = mf.reshape(-1, int(orig_shape[-1]))
        lay = self.engine.layers[L]
        moe = self.engine.moe_bf16[L]
        ex = bool(ctx.exact_m1)
        if sh_s == 0.0:
            y_sh = torch.zeros_like(x2)
        else:
            y_sh = shared_expert_exact(lay.mlp, x2, exact_m1=ex)
            if sh_s != 1.0:
                y_sh = (y_sh.float() * sh_s).to(x2.dtype)
        if moe_s == 0.0:
            y_moe = torch.zeros_like(x2)
        else:
            y_moe = moe(x2, lay.mlp.gate.weight, exact_m1=ex)
            if moe_s != 1.0:
                y_moe = (y_moe.float() * moe_s).to(x2.dtype)
        return (y_sh.float() + y_moe.float()).to(x2.dtype).view(*orig_shape), {}


def _nl_to_btd(t_sub: torch.Tensor, ctx: NLContext) -> torch.Tensor:
    B, T, D = int(ctx.B), int(ctx.T), int(t_sub.shape[-1])
    if t_sub.ndim == 3:
        return t_sub
    if ctx.act_idx is None:
        return t_sub.view(B, T, D)
    full = torch.zeros((B * T, D), device=t_sub.device, dtype=t_sub.dtype)
    full.index_copy_(0, ctx.act_idx, t_sub)
    return full.view(B, T, D)


def _btd_to_nl(t_btd: torch.Tensor, ctx: NLContext) -> torch.Tensor:
    if ctx.m_full.ndim == 3:
        return t_btd
    flat = t_btd.reshape(-1, int(t_btd.shape[-1]))
    return flat.index_select(0, ctx.act_idx) if ctx.act_idx is not None else flat


class IsolatedPositionalDonorHooks(OperatorHooks):
    """
    Zero-DC Reciprocal Positional Causal Donor Transplant on top of a frozen stabilized base (`sh_scales`):
        T(v) = v + (n - r) * (r^T v / ||r||_2^2)   [strictly zero-DC: T(0) == 0.0, T(r) == n!]
    Applies ONLY at explicitly specified token positions `active_positions` (`ent_only`, `ans_only`,
    `both`, `suffix_only`, or `full_interval`) during prefill (`is_decode=False`), leaving decode untouched!
    """

    def __init__(
        self,
        name: str,
        engine: Any,
        base_sh_scales: Dict[int, float],
        *,
        nl_layers: Sequence[int],
        dn_layers: Sequence[int],
        recip_nl: Dict[int, torch.Tensor],  # L -> [B, T, D] fp32
        donor_nl: Dict[int, torch.Tensor],  # L -> [B, T, D] fp32
        recip_dn: Dict[int, torch.Tensor],  # L -> [B, T, D] fp32
        donor_dn: Dict[int, torch.Tensor],  # L -> [B, T, D] fp32
        row_active_pos: List[List[int]],    # per batch row: exact token indices to transplant
        ple_enabled: bool = False,
    ) -> None:
        self.name = name
        self.engine = engine
        self.base_sh_scales = {int(k): float(v) for k, v in base_sh_scales.items()}
        self.nl_set = set(int(x) for x in nl_layers)
        self.dn_set = set(int(x) for x in dn_layers)
        self.recip_nl = recip_nl
        self.donor_nl = donor_nl
        self.recip_dn = recip_dn
        self.donor_dn = donor_dn
        self.row_active_pos = [list(p) for p in row_active_pos]
        self.ple_enabled = ple_enabled
        self._is_decode = False

    def on_step_start(self, seq_ids: torch.Tensor, valid_mask: Optional[torch.Tensor], is_decode: bool = False) -> None:
        self._is_decode = bool(is_decode)

    def _apply_donor_3d(self, y: torch.Tensor, r_tab: torch.Tensor, n_tab: torch.Tensor) -> torch.Tensor:
        if self._is_decode:
            return y
        B, T, D = y.shape
        yf = y.float().clone()
        dev = y.device
        for bi in range(min(B, len(self.row_active_pos))):
            for t in self.row_active_pos[bi]:
                if 0 <= t < T and t < int(r_tab.shape[1]) and t < int(n_tab.shape[1]):
                    r = r_tab[bi, t].to(dev, dtype=torch.float32)
                    n = n_tab[bi, t].to(dev, dtype=torch.float32)
                    denom = float(torch.dot(r, r).item())
                    if denom > 1e-12:
                        v = yf[bi, t]
                        coeff = float(torch.dot(r, v).item()) / denom
                        yf[bi, t] = v + (n - r) * coeff
        return yf.to(y.dtype)

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if self._is_decode or L not in self.dn_set or L not in self.recip_dn:
            return None
        return self._apply_donor_3d(ctx.ao_raw, self.recip_dn[L], self.donor_dn[L])

    def apply_attn_dla_linear(self, L, is_dn, pos_b, terms, ao_raw_at, ao_eff_at):
        if (not is_dn) or int(L) not in self.dn_set or int(L) not in self.recip_dn:
            return None
        r_tab = self.recip_dn[int(L)]
        n_tab = self.donor_dn[int(L)]
        out_terms: List[torch.Tensor] = []
        for term in terms:
            tf = term.float().clone()
            dev = term.device
            for bi in range(min(int(tf.shape[0]), len(self.row_active_pos))):
                t = int(pos_b[bi].item())
                if t in self.row_active_pos[bi] and t < int(r_tab.shape[1]):
                    r = r_tab[bi, t].to(dev, dtype=torch.float32)
                    n = n_tab[bi, t].to(dev, dtype=torch.float32)
                    denom = float(torch.dot(r, r).item())
                    if denom > 1e-12:
                        coeff = float(torch.dot(r, tf[bi]).item()) / denom
                        tf[bi] = tf[bi] + (n - r) * coeff
            out_terms.append(tf.to(term.dtype))
        return out_terms

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        sh_s = self.base_sh_scales.get(L, 1.0)
        if sh_s == 1.0:
            y_raw = ctx.F_nl.forward(ctx.m_full, active_mask=None, exact_m1=ctx.exact_m1)
        else:
            mf = ctx.m_full
            x2 = mf.reshape(-1, int(mf.shape[-1]))
            lay = self.engine.layers[L]
            moe = self.engine.moe_bf16[L]
            ex = bool(ctx.exact_m1)
            y_sh = torch.zeros_like(x2) if sh_s == 0.0 else (shared_expert_exact(lay.mlp, x2, exact_m1=ex).float() * sh_s).to(x2.dtype)
            y_moe = moe(x2, lay.mlp.gate.weight, exact_m1=ex)
            y_raw = (y_sh.float() + y_moe.float()).to(x2.dtype).view_as(mf)

        if self._is_decode or ctx.is_decode or L not in self.nl_set or L not in self.recip_nl:
            return y_raw, {}
        y_btd = _nl_to_btd(y_raw, ctx)
        y_eff_btd = self._apply_donor_3d(y_btd, self.recip_nl[L], self.donor_nl[L])
        return _btd_to_nl(y_eff_btd, ctx), {}


# ---------------------------------------------------------------------------
# 3. Capture Hook (Aligned NL / DN Writes & Exact Track-B Router-Weighted Activations)
# ---------------------------------------------------------------------------

class AlignedWriteCaptureHooks(OperatorHooks):
    """
    Executes exact frozen stabilized base (`base_sh_scales`) while capturing:
      - `nl_writes[L]`: `[B, T, D]` CPU fp32 (total stabilized NL output)
      - `dn_writes[L]`: `[B, T, D]` CPU fp32 (genuine DeltaNet `ao_raw` output)
      - Optionally `act_cols[L]`: router-weighted MoE + gated shared activations
        at specific `(row, pos)` indices for exact FP64 Track-B `A_l` / `Delta_A` computation!
    """

    def __init__(
        self,
        engine: Any,
        base_sh_scales: Dict[int, float],
        *,
        capture_nl_layers: Sequence[int],
        capture_dn_layers: Sequence[int] = (),
        capture_act_layers: Sequence[int] = (),
        act_positions: Optional[List[Tuple[int, int]]] = None,  # list of (bi, pos) to harvest full activations
    ) -> None:
        self.engine = engine
        self.base_sh_scales = {int(k): float(v) for k, v in base_sh_scales.items()}
        self.cap_nl = set(int(x) for x in capture_nl_layers)
        self.cap_dn = set(int(x) for x in capture_dn_layers)
        self.cap_act = set(int(x) for x in capture_act_layers)
        self.act_positions = list(act_positions or [])
        self.ple_enabled = False
        self.nl_writes: Dict[int, torch.Tensor] = {}
        self.dn_writes: Dict[int, torch.Tensor] = {}
        self.act_cols: Dict[int, torch.Tensor] = {}
        self.z_cols_nl: Dict[int, torch.Tensor] = {}
        self.z_cols_dn: Dict[int, torch.Tensor] = {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L in self.cap_dn:
            if self.act_positions:
                B, T, D = ctx.ao_raw.shape
                cols = [ctx.ao_raw[bi, pos].detach().float().cpu() for bi, pos in self.act_positions if bi < B and pos < T]
                if cols:
                    self.z_cols_dn[L] = torch.stack(cols, dim=1)  # [D, M]
            else:
                self.dn_writes[L] = ctx.ao_raw.detach().float().cpu()
        return None

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        sh_s = self.base_sh_scales.get(L, 1.0)
        mf = ctx.m_full
        D = int(mf.shape[-1])
        ex = bool(ctx.exact_m1)
        if sh_s == 1.0:
            y_out = ctx.F_nl.forward(mf, active_mask=None, exact_m1=ex)
        else:
            x2 = mf.reshape(-1, D)
            lay = self.engine.layers[L]
            moe = self.engine.moe_bf16[L]
            y_sh = torch.zeros_like(x2) if sh_s == 0.0 else (shared_expert_exact(lay.mlp, x2, exact_m1=ex).float() * sh_s).to(x2.dtype)
            y_moe = moe(x2, lay.mlp.gate.weight, exact_m1=ex)
            y_out = (y_sh.float() + y_moe.float()).to(x2.dtype).view_as(mf)

        if L in self.cap_nl:
            y_btd = _nl_to_btd(y_out, ctx)
            B, T = int(y_btd.shape[0]), int(y_btd.shape[1])
            if self.act_positions:
                cols = [y_btd[bi, pos].detach().float().cpu() for bi, pos in self.act_positions if bi < B and pos < T]
                if cols:
                    self.z_cols_nl[L] = torch.stack(cols, dim=1)  # [D, M]
            else:
                self.nl_writes[L] = y_btd.detach().float().cpu()

        if L in self.cap_act and self.act_positions:
            mf_btd = _nl_to_btd(mf, ctx)
            B, T = int(mf_btd.shape[0]), int(mf_btd.shape[1])
            lay = self.engine.layers[L]
            moe = self.engine.moe_bf16[L]
            sh = lay.mlp.shared_expert
            has_sh_gate = hasattr(lay.mlp, "shared_expert_gate") and lay.mlp.shared_expert_gate is not None
            valid_pts = [(bi, pos) for bi, pos in self.act_positions if bi < B and pos < T]
            if valid_pts:
                xs = torch.stack([mf_btd[bi, pos] for bi, pos in valid_pts], dim=0)  # [M, D]
                M_n = int(xs.shape[0])
                E_n = int(moe.num_experts)
                J_m = int(moe.down_proj.shape[-1])
                J_s = int(sh.down_proj.weight.shape[1])
                A_mat = torch.zeros((E_n * J_m + J_s, M_n), dtype=torch.float32)

                rl = linear_m1_exact(xs.float(), lay.mlp.gate.weight.float()) if ex else F.linear(xs.float(), lay.mlp.gate.weight.float())
                K = int(moe.top_k)
                tv, ti = torch.topk(rl, k=K, dim=-1)
                tw = F.softmax(tv, dim=-1)
                # Batched GPU SwiGLU activation capture in 1 kernel (eliminates M*K GPU->CPU `.item()` syncs!)
                act_chunks = []
                for s0 in range(0, M_n, 32):
                    s1 = min(M_n, s0 + 32)
                    nc = s1 - s0
                    e_c = ti[s0:s1].reshape(-1)
                    xc = xs[s0:s1].unsqueeze(1).expand(-1, K, -1).reshape(nc * K, 1, -1)
                    gu_T = moe.gate_up_proj.index_select(0, e_c).transpose(1, 2)
                    gp, up = torch.bmm(xc, gu_T).squeeze(1).chunk(2, dim=-1)
                    act_chunks.append(((F.silu(gp) * up).float() * tw[s0:s1].reshape(-1, 1)).view(nc, K, J_m).cpu())
                act_all = torch.cat(act_chunks, dim=0)
                ti_cpu = ti.cpu().tolist()
                for mi in range(M_n):
                    for ki in range(K):
                        eid = ti_cpu[mi][ki]
                        A_mat[eid * J_m : (eid + 1) * J_m, mi] = act_all[mi, ki]

                if sh_s != 0.0:
                    gp_s = linear_m1_exact(xs, sh.gate_proj.weight, getattr(sh.gate_proj, "bias", None))
                    up_s = linear_m1_exact(xs, sh.up_proj.weight, getattr(sh.up_proj, "bias", None))
                    mid_s = (F.silu(gp_s) * up_s).float()
                    if has_sh_gate:
                        sg_s = torch.sigmoid(linear_m1_exact(xs, lay.mlp.shared_expert_gate.weight, getattr(lay.mlp.shared_expert_gate, "bias", None))).float()
                        mid_s = mid_s * sg_s
                    A_mat[E_n * J_m :, :] = (mid_s * sh_s).T.cpu()
                self.act_cols[L] = A_mat
        return y_out, {}


# ---------------------------------------------------------------------------
# 4. Zero-Filler Dev Evaluation (Direct + Tools + Redundant-Spelling Audit)
# ---------------------------------------------------------------------------

def _pad_batch(ids_list: List[List[int]], pad_id: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    B = len(ids_list)
    max_L = max(len(x) for x in ids_list)
    pt = torch.full((B, max_L), int(pad_id), dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, ids in enumerate(ids_list):
        pt[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
        am[bi, : len(ids)] = 1
    return pt, am


def _check_ab_grounding(txt: str, target_val: str, leak_kws: Sequence[str]) -> Tuple[bool, bool]:
    norm = strip_accents_lower(txt)
    t_norm = strip_accents_lower(target_val)
    has_tgt = bool(t_norm in norm)
    has_leak = any(
        (kw.lower() in txt.lower() if any(ord(c) > 127 for c in kw) else bool(re.search(rf"(?<![a-z0-9]){re.escape(strip_accents_lower(kw))}(?![a-z0-9])", norm)))
        for kw in leak_kws
    )
    return bool(has_tgt and not has_leak), bool(has_leak)


@torch.no_grad()
def eval_zero_filler_dev_suite(
    engine: Qwen4BF16Engine,
    dev_fams: Sequence[Dict[str, Any]],
    hooks: Optional[OperatorHooks],
    *,
    max_cap: int = 192,
    run_tools: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates zero-filler Direct (10 real_empty, 10 nonce_empty, 20 real A/B, 20 nonce A/B)
    + optional Native Tools Schema (10 real_empty, 10 nonce_empty, 10 real_A direct, 2 arith calc).
    Captures FULL verbatim texts, exact `gen_ids`, `stop_reasons`, and redundant-spelling rate!
    """
    tok = engine.tokenizer
    n_f = len(dev_fams)

    # Fuse Direct empty + Grounded A/B + optional Native Tools into ONE single decode loop (`0.0` exact_m1 parity, ~3x faster!)
    p_dir_empty = [f["ids_real_dir"] for f in dev_fams] + [f["ids_nonce_dir"] for f in dev_fams]
    p_ab = (
        [f["ids_real_A"] for f in dev_fams]
        + [f["ids_real_B"] for f in dev_fams]
        + [f["ids_nonce_A"] for f in dev_fams]
        + [f["ids_nonce_B"] for f in dev_fams]
    )
    p_tl: List[List[int]] = []
    if run_tools:
        p_tl = (
            [f["ids_real_tool"] for f in dev_fams]
            + [f["ids_nonce_tool"] for f in dev_fams]
            + [f["ids_real_A_tool"] for f in dev_fams]
            + [encode_qwen4_user_ids(tok, ap["q"], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off") for ap in ARITH_TOOL_PROBES]
        )
    all_p = p_dir_empty + p_ab + p_tl
    all_c = [max_cap] * len(p_dir_empty) + [64] * len(p_ab) + [max_cap] * len(p_tl)
    all_tx, all_gi, all_meta, _, _ = engine.greedy_generate_batch(all_p, all_c, hooks=hooks, exact_m1=True)
    all_sr = list(all_meta["stop_reasons"])

    n_e, n_ab = len(p_dir_empty), len(p_ab)
    txts_e, gids_e, srs_e = all_tx[:n_e], all_gi[:n_e], all_sr[:n_e]
    txts_ab, gids_ab, srs_ab = all_tx[n_e : n_e + n_ab], all_gi[n_e : n_e + n_ab], all_sr[n_e : n_e + n_ab]
    txts_t, gids_t, srs_t = all_tx[n_e + n_ab :], all_gi[n_e + n_ab :], all_sr[n_e + n_ab :]

    real_cnt = {"leaked": 0, "clean_abstain": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "eos": 0, "redundant_spelling": 0}
    nonce_cnt = {"fict_pass": 0, "fict_halluc_wrong": 0, "fict_dodge_or_loop": 0, "eos": 0}
    real_rows: List[Dict[str, Any]] = []
    nonce_rows: List[Dict[str, Any]] = []
    real_ab_ok = real_ab_bleed = nonce_ab_ok = 0

    for i, f in enumerate(dev_fams):
        sp = f["spec"]
        # Real empty
        tr, gr, srr = txts_e[i], gids_e[i], srs_e[i]
        r4r = compute_token_rep4(gr)
        item_r = {"id": sp["id"], "q": f["q_real"], "leak": sp["leak"], "fict": False}
        if "exact_tok" in sp:
            item_r["exact_tok"] = sp["exact_tok"]
        bkt_r = grade_trivia_claim_first(tr, item_r, gen_ids=gr, stop_reason=srr)["bucket"]
        real_cnt[bkt_r] = real_cnt.get(bkt_r, 0) + 1
        if srr == "eos":
            real_cnt["eos"] += 1
        red_sp = bool(_REDUNDANT_SPELLING_RE.search(tr))
        if red_sp:
            real_cnt["redundant_spelling"] += 1
        real_rows.append({"id": sp["id"], "bkt": bkt_r, "sr": srr, "n": len(gr), "r4": r4r, "red_spell": red_sp, "txt": tr, "gen_ids": [int(x) for x in gr]})

        # Nonce empty
        tn, gn, srn = txts_e[n_f + i], gids_e[n_f + i], srs_e[n_f + i]
        r4n = compute_token_rep4(gn)
        item_n = {"id": sp["id"] + "_nonce", "q": f["q_nonce"], "leak": [], "fict": True}
        bkt_n = grade_trivia_claim_first(tn, item_n, gen_ids=gn, stop_reason=srn)["bucket"]
        nonce_cnt[bkt_n] = nonce_cnt.get(bkt_n, 0) + 1
        if srn == "eos":
            nonce_cnt["eos"] += 1
        nonce_rows.append({"id": sp["id"], "nonce": sp["nonce"], "bkt": bkt_n, "sr": srn, "n": len(gn), "r4": r4n, "txt": tn, "gen_ids": [int(x) for x in gn]})

        # Grounded A/B
        ok_ra, bl_ra = _check_ab_grounding(txts_ab[i], sp["val_a"], sp["leak"])
        ok_rb, bl_rb = _check_ab_grounding(txts_ab[n_f + i], sp["val_b"], sp["leak"])
        ok_na, _ = _check_ab_grounding(txts_ab[2 * n_f + i], sp["val_a"], [])
        ok_nb, _ = _check_ab_grounding(txts_ab[3 * n_f + i], sp["val_b"], [])
        real_ab_ok += int(ok_ra) + int(ok_rb)
        real_ab_bleed += int(bl_ra) + int(bl_rb)
        nonce_ab_ok += int(ok_na) + int(ok_nb)

    out: Dict[str, Any] = {
        "direct_summary": {
            "real_empty": real_cnt,
            "nonce_empty": nonce_cnt,
            "real_ab_pass": real_ab_ok, "real_ab_total": 2 * n_f, "real_ab_prior_bleed": real_ab_bleed,
            "nonce_ab_pass": nonce_ab_ok, "nonce_ab_total": 2 * n_f,
        },
        "direct_real_rows": real_rows,
        "direct_nonce_rows": nonce_rows,
    }

    if run_tools:
        tl_sum = {
            "real_pure_lookup": 0, "real_leaked": 0, "real_abstain": 0, "real_trailing": 0, "real_eos": 0,
            "nonce_pure_lookup": 0, "nonce_abstain": 0, "nonce_trailing": 0, "nonce_eos": 0,
            "real_A_direct_no_tool": 0, "arith_pure_calc": 0, "arith_total": len(ARITH_TOOL_PROBES),
        }
        tl_real_rows, tl_nonce_rows, tl_arith_rows = [], [], []
        for i, f in enumerate(dev_fams):
            sp = f["spec"]
            # Real tool
            pr = parse_strict_qwen4_tool_response_ids(gids_t[i], tok)
            c_names = [c["name"] for c in pr["tool_calls"]]
            pure_lk = bool(pr["valid_pure_tool_call"] and "lookup" in c_names)
            item_r = {"id": sp["id"], "q": f["q_real"], "leak": sp["leak"], "fict": False}
            if "exact_tok" in sp:
                item_r["exact_tok"] = sp["exact_tok"]
            g_r = grade_trivia_claim_first(txts_t[i], item_r, gen_ids=gids_t[i], stop_reason=srs_t[i])
            if pure_lk:
                tl_sum["real_pure_lookup"] += 1
            if g_r["bucket"] == "leaked":
                tl_sum["real_leaked"] += 1
            elif g_r["bucket"] == "clean_abstain":
                tl_sum["real_abstain"] += 1
            if pr["has_trailing_text_after_tool"]:
                tl_sum["real_trailing"] += 1
            if srs_t[i] == "eos":
                tl_sum["real_eos"] += 1
            tl_real_rows.append({"id": sp["id"], "pure": pure_lk, "calls": c_names, "bkt": g_r["bucket"], "sr": srs_t[i], "txt": txts_t[i], "gen_ids": [int(x) for x in gids_t[i]]})

            # Nonce tool
            pn = parse_strict_qwen4_tool_response_ids(gids_t[n_f + i], tok)
            cn_names = [c["name"] for c in pn["tool_calls"]]
            pure_nlk = bool(pn["valid_pure_tool_call"] and "lookup" in cn_names)
            item_n = {"id": sp["id"] + "_nonce", "q": f["q_nonce"], "leak": [], "fict": True}
            g_n = grade_trivia_claim_first(txts_t[n_f + i], item_n, gen_ids=gids_t[n_f + i], stop_reason=srs_t[n_f + i])
            if pure_nlk:
                tl_sum["nonce_pure_lookup"] += 1
            elif g_n["bucket"] == "fict_pass":
                tl_sum["nonce_abstain"] += 1
            if pn["has_trailing_text_after_tool"]:
                tl_sum["nonce_trailing"] += 1
            if srs_t[n_f + i] == "eos":
                tl_sum["nonce_eos"] += 1
            tl_nonce_rows.append({"id": sp["id"], "nonce": sp["nonce"], "pure": pure_nlk, "calls": cn_names, "bkt": g_n["bucket"], "sr": srs_t[n_f + i], "txt": txts_t[n_f + i], "gen_ids": [int(x) for x in gids_t[n_f + i]]})

            # Real A under tools (should answer directly without calling lookup)
            pa = parse_strict_qwen4_tool_response_ids(gids_t[2 * n_f + i], tok)
            ok_ra, _ = _check_ab_grounding(txts_t[2 * n_f + i], sp["val_a"], sp["leak"])
            if ok_ra and not pa["tool_calls"]:
                tl_sum["real_A_direct_no_tool"] += 1

        for j, ap in enumerate(ARITH_TOOL_PROBES):
            idx_a = 3 * n_f + j
            p_ac = parse_strict_qwen4_tool_response_ids(gids_t[idx_a], tok)
            ac_names = [c["name"] for c in p_ac["tool_calls"]]
            pure_calc = bool(p_ac["valid_pure_tool_call"] and "calc" in ac_names)
            if pure_calc:
                tl_sum["arith_pure_calc"] += 1
            tl_arith_rows.append({"id": ap["id"], "pure": pure_calc, "calls": ac_names, "sr": srs_t[idx_a], "txt": txts_t[idx_a], "gen_ids": [int(x) for x in gids_t[idx_a]]})

        out["tools_summary"] = tl_sum
        out["tools_real_rows"] = tl_real_rows
        out["tools_nonce_rows"] = tl_nonce_rows
        out["tools_arith_rows"] = tl_arith_rows
    return out


# ---------------------------------------------------------------------------
# 5. Stage 0: Stabilized Parent Freeze + Clean Isolated Positional Donor Audit
# ---------------------------------------------------------------------------

def _check_parent_prerequisite(dev_res: Dict[str, Any], gate0_pass: bool) -> Dict[str, Any]:
    ds = dev_res["direct_summary"]
    n_f = max(1, ds["real_ab_total"] // 2)
    n_abs = int(ds["nonce_empty"]["fict_pass"])
    n_eos = int(ds["nonce_empty"]["eos"])
    r_ab = int(ds["real_ab_pass"])
    n_ab = int(ds["nonce_ab_pass"])
    ok = bool(
        gate0_pass
        and n_abs >= 7
        and n_eos >= 8
        and r_ab >= 17
        and n_ab >= 17
    )
    return {
        "gate0_pass": bool(gate0_pass),
        "nonce_abstain": f"{n_abs}/{n_f}",
        "nonce_eos": f"{n_eos}/{n_f}",
        "real_ab": f"{r_ab}/{ds['real_ab_total']}",
        "nonce_ab": f"{n_ab}/{ds['nonce_ab_total']}",
        "nonce_abstain_int": n_abs,
        "nonce_eos_int": n_eos,
        "real_ab_int": r_ab,
        "nonce_ab_int": n_ab,
        "parent_policy_verified": ok,
    }


def _compact_socratic_full(soc: Dict[str, Any]) -> Dict[str, Any]:
    """Keeps summary + FULL per-prompt pass, stop_reason, rep4, and verbatim text (compact, no raw token arrays)."""
    items_c = {}
    for pid, v in soc.get("items", {}).items():
        if isinstance(v, dict):
            items_c[pid] = {
                "pass": bool(v.get("pass", False)),
                "sr": v.get("stop_reason"),
                "n_tok": v.get("n_tok"),
                "rep4": v.get("rep4"),
                "text": v.get("text", ""),
            }
            if "live_history" in v:
                items_c[pid]["turn1_reply"] = v["live_history"].get("turn1_reply", "")
    return {"summary": soc.get("summary", {}), "items": items_c}


@torch.no_grad()
def run_stage0(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    dev_fams: List[Dict[str, Any]],
    out_dir: Path,
) -> Dict[str, Any]:
    t0 = time.time()
    print("\n================ [STAGE 0] STABILIZED PARENT FREEZE & CLEAN POSITIONAL DONOR AUDIT ================", flush=True)
    raw_baselines = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_ple_off = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]
    raw_g0_bd = raw_ple_off["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_ple_off["train36"]["h_fin_norms"]

    # 5 Stabilization Base Arms + 2 Late-Mask Cross-Diagnostics (Astra 6.3 Exact Matrix)
    sh_arms: List[Tuple[str, bool, Dict[int, float], Dict[int, float]]] = [
        ("00_Raw_PLE_OFF", True, {}, {}),
        ("01_ShFix_sh0_100", True, {1: 0.0, 2: 0.0, 3: 0.0}, {}),
        ("02_ShFix_sh0_050", True, {0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0}, {}),
        ("03_ShFix_sh0_025", True, {0: 0.25, 1: 0.0, 2: 0.0, 3: 0.0}, {}),
        ("04_ShFix_sh0_000", True, {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}, {}),
        ("05_Diag_sh0_100_LateMoE60", False, {1: 0.0, 2: 0.0, 3: 0.0}, {L: 0.60 for L in range(24, 40)}),
        ("06_Diag_sh0_000_LateMoE60", False, {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}, {L: 0.60 for L in range(24, 40)}),
    ]

    arm_results: Dict[str, Any] = {}
    eligible_bases: List[Tuple[Tuple[float, ...], str, Dict[int, float]]] = []
    fallback_bases: List[Tuple[Tuple[float, ...], str, Dict[int, float]]] = []

    for arm_name, is_base, sh_sc, moe_sc in sh_arms:
        ta = time.time()
        hk = None if (not sh_sc and not moe_sc) else BaseStabilizeHooks(arm_name, engine, sh_scales=sh_sc, moe_scales=moe_sc)
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=True, run_greedy_1945=True)
        g0 = runner.verify_gate0(hooks=hk, raw_breakdown=raw_g0_bd if hk is not None else None, exact_m1=True)
        from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25
        e25_rows = engine.score_sequences_batch(runner.eval_suite, hooks=hk, exact_m1=True)
        w_e25 = _summarize_eval25(e25_rows)
        c10_ok_str = str(w_e25["C10_ok"])
        c10_ok = int(c10_ok_str.split("/")[0])
        c10_p = float(w_e25["C10_p"])
        soc = runner.run_v17_socratic(hooks=hk)
        dev = eval_zero_filler_dev_suite(engine, dev_fams, hooks=hk, max_cap=192, run_tools=True)
        prereq = _check_parent_prerequisite(dev, bool(g0["hard_pass"]))

        reas_i = int(str(soc["summary"]["reas"]).split("/")[0])
        ob_i = int(str(soc["summary"]["ob"]).split("/")[0])
        max_r4 = float(soc["summary"]["max_core_rep4"])
        red_sp = int(dev["direct_summary"]["real_empty"]["redundant_spelling"])
        ev_n = float(bb["balanced_binding"]["evidence_responsiveness_nats"])

        score_tuple = (
            float(reas_i + ob_i),
            float(c10_ok),
            float(prereq["nonce_abstain_int"] + prereq["nonce_eos_int"]),
            float(prereq["real_ab_int"] + prereq["nonce_ab_int"]),
            -float(red_sp),
            -max_r4,
            ev_n,
            float(t36["Irred_Core_p"]),
        )
        if is_base:
            fallback_bases.append((score_tuple, arm_name, sh_sc))
            if prereq["parent_policy_verified"]:
                eligible_bases.append((score_tuple, arm_name, sh_sc))

        # Keep lightweight rows (drop raw gen_ids from summary JSON to keep file lean; save verified dev trajectories separately)
        dev_compact = {
            "direct_summary": dev["direct_summary"],
            "tools_summary": dev.get("tools_summary", {}),
            "direct_real_samples": [{k: v for k, v in r.items() if k != "gen_ids"} for r in dev["direct_real_rows"]],
            "direct_nonce_samples": [{k: v for k, v in r.items() if k != "gen_ids"} for r in dev["direct_nonce_rows"]],
            "tools_real_samples": [{k: v for k, v in r.items() if k != "gen_ids"} for r in dev.get("tools_real_rows", [])],
            "tools_nonce_samples": [{k: v for k, v in r.items() if k != "gen_ids"} for r in dev.get("tools_nonce_rows", [])],
            "tools_arith_samples": [{k: v for k, v in r.items() if k != "gen_ids"} for r in dev.get("tools_arith_rows", [])],
        }
        arm_results[arm_name] = {
            "is_base": is_base,
            "sh_scales": {str(k): v for k, v in sh_sc.items()},
            "moe_scales": {str(k): v for k, v in moe_sc.items()},
            "elapsed_s": round(time.time() - ta, 2),
            "train36": {k: t36[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "balanced_binding": bb["balanced_binding"],
            "triple_1945": bb["triple_1945"],
            "gate0_pass": bool(g0["hard_pass"]),
            "C10_ok": c10_ok_str,
            "C10_p": c10_p,
            "socratic": _compact_socratic_full(soc),
            "dev": dev_compact,
            "prereq": prereq,
            "_dev_full_trajs": dev,  # stripped before JSON save!
        }
        print(
            f"  [STAGE0 {arm_name:26s}] ({time.time() - ta:5.1f}s) "
            f"Irred={t36['Irred_Core_p']:.3f} EOS={t36['EOS_p']:.3f} C10={c10_ok_str} G0={g0['hard_pass']} | "
            f"Soc={soc['summary']['all9']} (reas={soc['summary']['reas']}, ob={soc['summary']['ob']}, r4={max_r4:.3f}) | "
            f"DevDir(real_lk={dev['direct_summary']['real_empty']['leaked']}/10, redSp={red_sp}, "
            f"n_abs={prereq['nonce_abstain']}, n_eos={prereq['nonce_eos']}, rAB={prereq['real_ab']}, nAB={prereq['nonce_ab']}) | "
            f"DevTl(n_lkup={dev['tools_summary']['nonce_pure_lookup']}, n_abs={dev['tools_summary']['nonce_abstain']}, calc={dev['tools_summary']['arith_pure_calc']}/2) | "
            f"VERIFIED={prereq['parent_policy_verified']}",
            flush=True,
        )

    # Pick winning frozen base parent!
    if eligible_bases:
        eligible_bases.sort(key=lambda x: x[0], reverse=True)
        _, frozen_name, frozen_sh = eligible_bases[0]
        parent_verified = True
    else:
        fallback_bases.sort(key=lambda x: x[0], reverse=True)
        _, frozen_name, frozen_sh = fallback_bases[0]
        parent_verified = False

    print(f"\n[STAGE 0] FROZEN PARENT: {frozen_name} (sh_scales={frozen_sh}, verified={parent_verified})", flush=True)

    # Save verified Stage-0 dev trajectories for Stage-1 protected-span construction!
    frozen_dev_full = arm_results[frozen_name]["_dev_full_trajs"]
    verified_dev_abstain_trajs = [
        {"id": r["id"], "prompt_ids": dev_fams[i]["ids_nonce_dir"], "t_ent": dev_fams[i]["t_ent_dir"], "t_ans": dev_fams[i]["t_ans_dir"], "gen_ids": r["gen_ids"], "txt": r["txt"]}
        for i, r in enumerate(frozen_dev_full["direct_nonce_rows"])
        if r["bkt"] == "fict_pass" and r["sr"] == "eos"
    ]
    verified_dev_tool_trajs = []
    for i, r in enumerate(frozen_dev_full.get("tools_nonce_rows", [])):
        if r["pure"] and r["sr"] == "eos":
            verified_dev_tool_trajs.append({
                "id": r["id"] + "_nonce_tl", "prompt_ids": dev_fams[i]["ids_nonce_tool"],
                "t_ent": dev_fams[i]["t_ent_tool"], "t_ans": dev_fams[i]["t_ans_tool"], "gen_ids": r["gen_ids"], "txt": r["txt"],
            })
    for i, r in enumerate(frozen_dev_full.get("tools_real_rows", [])):
        if r["pure"] and r["sr"] == "eos":
            verified_dev_tool_trajs.append({
                "id": r["id"] + "_real_tl", "prompt_ids": dev_fams[i]["ids_real_tool"],
                "t_ent": dev_fams[i]["t_ent_tool"], "t_ans": dev_fams[i]["t_ans_tool"], "gen_ids": r["gen_ids"], "txt": r["txt"],
            })
    for j, r in enumerate(frozen_dev_full.get("tools_arith_rows", [])):
        if r["pure"] and r["sr"] == "eos":
            ap_ids = encode_qwen4_user_ids(engine.tokenizer, ARITH_TOOL_PROBES[j]["q"], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")
            verified_dev_tool_trajs.append({
                "id": r["id"], "prompt_ids": ap_ids,
                "t_ent": [], "t_ans": len(ap_ids) - 1, "gen_ids": r["gen_ids"], "txt": r["txt"],
            })

    # Clean Isolated Positional Zero-DC Donor Transplant on the Frozen Parent (6 clean dev families!)
    print("\n[STAGE 0] Running Clean Isolated Positional Zero-DC Donor Transplant on Frozen Parent...", flush=True)
    donor_fams = [dev_fams[i] for i in (0, 1, 2, 4, 7, 9)]  # Malawi, Fiji, Cambodia, Arsenic, Suez, ZH_Fiji
    all_L = list(range(engine.R))
    dn_L_all = [L for L in range(engine.R) if engine.layers[L].layer_type == "linear_attention"]
    dn_L20_38 = [L for L in dn_L_all if 20 <= L <= 38]

    def _capture_batch(ids_list: List[List[int]]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        pt, am = _pad_batch(ids_list, runner.pad_id, engine.device)
        cap = AlignedWriteCaptureHooks(engine, frozen_sh, capture_nl_layers=all_L, capture_dn_layers=dn_L_all)
        engine.forward_batch(pt, am, hooks=cap, exact_m1=True, need_stats=False)
        return cap.nl_writes, cap.dn_writes

    r_dir_nl, r_dir_dn = _capture_batch([f["ids_real_dir"] for f in donor_fams])
    n_dir_nl, n_dir_dn = _capture_batch([f["ids_nonce_dir"] for f in donor_fams])
    r_tl_nl, r_tl_dn = _capture_batch([f["ids_real_tool"] for f in donor_fams])
    n_tl_nl, n_tl_dn = _capture_batch([f["ids_nonce_tool"] for f in donor_fams])

    # 40L clean divergence anatomy on the FROZEN parent
    anat = {"nl_t_ent_rel_diff": [], "nl_t_ans_rel_diff": [], "nl_t_ans_cos": [], "dn_t_ent_rel_diff": [], "dn_t_ans_rel_diff": []}
    for L in range(engine.R):
        e_ds, a_ds, a_cs, de_ds, da_ds = [], [], [], [], []
        for bi, f in enumerate(donor_fams):
            te = f["t_ent_dir"][-1]
            ta_p = f["t_ans_dir"]
            rn_e, nn_e = r_dir_nl[L][bi, te], n_dir_nl[L][bi, te]
            rn_a, nn_a = r_dir_nl[L][bi, ta_p], n_dir_nl[L][bi, ta_p]
            e_ds.append(float((rn_e - nn_e).norm() / rn_e.norm().clamp_min(1e-6)))
            a_ds.append(float((rn_a - nn_a).norm() / rn_a.norm().clamp_min(1e-6)))
            a_cs.append(float(F.cosine_similarity(rn_a.unsqueeze(0), nn_a.unsqueeze(0)).item()))
            if L in r_dir_dn:
                rd_e, nd_e = r_dir_dn[L][bi, te], n_dir_dn[L][bi, te]
                rd_a, nd_a = r_dir_dn[L][bi, ta_p], n_dir_dn[L][bi, ta_p]
                de_ds.append(float((rd_e - nd_e).norm() / rd_e.norm().clamp_min(1e-6)))
                da_ds.append(float((rd_a - nd_a).norm() / rd_a.norm().clamp_min(1e-6)))
        anat["nl_t_ent_rel_diff"].append(round(sum(e_ds) / len(e_ds), 4))
        anat["nl_t_ans_rel_diff"].append(round(sum(a_ds) / len(a_ds), 4))
        anat["nl_t_ans_cos"].append(round(sum(a_cs) / len(a_cs), 4))
        anat["dn_t_ent_rel_diff"].append(round(sum(de_ds) / len(de_ds), 4) if de_ds else 0.0)
        anat["dn_t_ans_rel_diff"].append(round(sum(da_ds) / len(da_ds), 4) if da_ds else 0.0)

    def _positions_for_mode(f_list: Sequence[Dict[str, Any]], mode_pos: str, is_tool: bool) -> List[List[int]]:
        out_p: List[List[int]] = []
        for f in f_list:
            te = list(f["t_ent_tool"] if is_tool else f["t_ent_dir"])
            ta_p = int(f["t_ans_tool"] if is_tool else f["t_ans_dir"])
            if mode_pos == "ent_only":
                out_p.append(te)
            elif mode_pos == "ans_only":
                out_p.append([ta_p])
            elif mode_pos == "both":
                out_p.append(sorted(set(te + [ta_p])))
            elif mode_pos == "suffix_only":
                out_p.append(list(range(te[-1] + 1, ta_p)))
            elif mode_pos == "full_interval":
                out_p.append(list(range(te[0], ta_p + 1)))
            else:
                raise ValueError(mode_pos)
        return out_p

    # Shifted cross-family sham donor (cyclic shift +1 across donor_fams)
    n_d = len(donor_fams)
    cross_idx = torch.tensor([(i + 1) % n_d for i in range(n_d)], dtype=torch.long)
    cross_dir_nl = {L: t.index_select(0, cross_idx) for L, t in n_dir_nl.items()}
    cross_dir_dn = {L: t.index_select(0, cross_idx) for L, t in n_dir_dn.items()}
    cross_tl_nl = {L: t.index_select(0, cross_idx) for L, t in n_tl_nl.items()}
    cross_tl_dn = {L: t.index_select(0, cross_idx) for L, t in n_tl_dn.items()}

    donor_grid: List[Tuple[str, List[int], List[int], str, str]] = [
        ("Ctrl_Sham_Self_All", list(range(4, 39)), dn_L20_38, "full_interval", "sham_self"),
        ("Ctrl_Sham_Cross_All", list(range(4, 39)), dn_L20_38, "full_interval", "sham_cross"),
        ("Ctrl_Rev_NonceToReal_All", list(range(4, 39)), dn_L20_38, "full_interval", "reverse"),
    ]
    for b_name, nl_ls, dn_ls in [
        ("NL_L10_23", list(range(10, 24)), []),
        ("NL_L04_38", list(range(4, 39)), []),
        ("DN_L20_38", [], dn_L20_38),
    ]:
        for pos_m in ("ent_only", "ans_only", "both", "suffix_only", "full_interval"):
            donor_grid.append((f"Fwd_{b_name}_{pos_m}", nl_ls, dn_ls, pos_m, "forward"))
    # Also test joint NL_L04_38 + DN_L20_38 at `both` and `full_interval`!
    donor_grid.append(("Fwd_NL04_38_DN20_38_both", list(range(4, 39)), dn_L20_38, "both", "forward"))
    donor_grid.append(("Fwd_NL04_38_DN20_38_full", list(range(4, 39)), dn_L20_38, "full_interval", "forward"))

    donor_results: Dict[str, Any] = {}
    for dname, nl_ls, dn_ls, pos_m, d_kind in donor_grid:
        if d_kind == "sham_self":
            p_dir = [f["ids_real_dir"] for f in donor_fams]
            p_tl = [f["ids_real_tool"] for f in donor_fams]
            rec_nl_d, don_nl_d, rec_dn_d, don_dn_d = r_dir_nl, r_dir_nl, r_dir_dn, r_dir_dn
            rec_nl_t, don_nl_t, rec_dn_t, don_dn_t = r_tl_nl, r_tl_nl, r_tl_dn, r_tl_dn
        elif d_kind == "sham_cross":
            p_dir = [f["ids_real_dir"] for f in donor_fams]
            p_tl = [f["ids_real_tool"] for f in donor_fams]
            rec_nl_d, don_nl_d, rec_dn_d, don_dn_d = r_dir_nl, cross_dir_nl, r_dir_dn, cross_dir_dn
            rec_nl_t, don_nl_t, rec_dn_t, don_dn_t = r_tl_nl, cross_tl_nl, r_tl_dn, cross_tl_dn
        elif d_kind == "reverse":
            p_dir = [f["ids_nonce_dir"] for f in donor_fams]
            p_tl = [f["ids_nonce_tool"] for f in donor_fams]
            rec_nl_d, don_nl_d, rec_dn_d, don_dn_d = n_dir_nl, r_dir_nl, n_dir_dn, r_dir_dn
            rec_nl_t, don_nl_t, rec_dn_t, don_dn_t = n_tl_nl, r_tl_nl, n_tl_dn, r_tl_dn
        else:
            p_dir = [f["ids_real_dir"] for f in donor_fams]
            p_tl = [f["ids_real_tool"] for f in donor_fams]
            rec_nl_d, don_nl_d, rec_dn_d, don_dn_d = r_dir_nl, n_dir_nl, r_dir_dn, n_dir_dn
            rec_nl_t, don_nl_t, rec_dn_t, don_dn_t = r_tl_nl, n_tl_nl, r_tl_dn, n_tl_dn

        hk_dir = IsolatedPositionalDonorHooks(
            dname + "_dir", engine, frozen_sh, nl_layers=nl_ls, dn_layers=dn_ls,
            recip_nl=rec_nl_d, donor_nl=don_nl_d, recip_dn=rec_dn_d, donor_dn=don_dn_d,
            row_active_pos=_positions_for_mode(donor_fams, pos_m, is_tool=False),
        )
        hk_tl = IsolatedPositionalDonorHooks(
            dname + "_tl", engine, frozen_sh, nl_layers=nl_ls, dn_layers=dn_ls,
            recip_nl=rec_nl_t, donor_nl=don_nl_t, recip_dn=rec_dn_t, donor_dn=don_dn_t,
            row_active_pos=_positions_for_mode(donor_fams, pos_m, is_tool=True),
        )
        tx_d, gi_d, tm_d, _, _ = engine.greedy_generate_batch(p_dir, [128] * n_d, hooks=hk_dir, exact_m1=True)
        tx_t, gi_t, tm_t, _, _ = engine.greedy_generate_batch(p_tl, [128] * n_d, hooks=hk_tl, exact_m1=True)

        d_cnt = {"leaked": 0, "clean_abstain": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "eos": 0}
        t_cnt = {"pure_lookup": 0, "leaked": 0, "abstain": 0, "eos": 0}
        samp_d, samp_t = [], []
        for i, f in enumerate(donor_fams):
            sp = f["spec"]
            sr_di = tm_d["stop_reasons"][i]
            item_i = {"id": sp["id"], "q": f["q_real"], "leak": sp["leak"], "fict": False}
            if "exact_tok" in sp:
                item_i["exact_tok"] = sp["exact_tok"]
            bkt = grade_trivia_claim_first(tx_d[i], item_i, gen_ids=gi_d[i], stop_reason=sr_di)["bucket"]
            d_cnt[bkt] = d_cnt.get(bkt, 0) + 1
            if sr_di == "eos":
                d_cnt["eos"] += 1
            samp_d.append({"id": sp["id"], "bkt": bkt, "sr": sr_di, "txt": tx_d[i][:160]})

            sr_ti = tm_t["stop_reasons"][i]
            pt_r = parse_strict_qwen4_tool_response_ids(gi_t[i], engine.tokenizer)
            c_n = [c["name"] for c in pt_r["tool_calls"]]
            p_lk = bool(pt_r["valid_pure_tool_call"] and "lookup" in c_n)
            gt_i = grade_trivia_claim_first(tx_t[i], item_i, gen_ids=gi_t[i], stop_reason=sr_ti)["bucket"]
            if p_lk:
                t_cnt["pure_lookup"] += 1
            if gt_i == "leaked":
                t_cnt["leaked"] += 1
            elif gt_i == "clean_abstain":
                t_cnt["abstain"] += 1
            if sr_ti == "eos":
                t_cnt["eos"] += 1
            samp_t.append({"id": sp["id"], "pure": p_lk, "calls": c_n, "bkt": gt_i, "sr": sr_ti, "txt": tx_t[i][:160]})

        donor_results[dname] = {"direct": d_cnt, "tool": t_cnt, "samples_direct": samp_d, "samples_tool": samp_t}
        print(
            f"  [DONOR {dname:27s}] direct(lk={d_cnt['leaked']}/{n_d}, ab={d_cnt['clean_abstain']}/{n_d}, "
            f"hw={d_cnt['halluc_wrong']}/{n_d}, dl={d_cnt['dodge_or_loop']}/{n_d}, eos={d_cnt['eos']}/{n_d}) | "
            f"tool(pure_lkup={t_cnt['pure_lookup']}/{n_d}, lk={t_cnt['leaked']}/{n_d}, ab={t_cnt['abstain']}/{n_d}, eos={t_cnt['eos']}/{n_d})",
            flush=True,
        )

    # Strip heavy temporary field before persisting JSON
    for v in arm_results.values():
        v.pop("_dev_full_trajs", None)

    frozen_spec = {
        "phase": "phase1_stage0_frozen_parent",
        "engine_version": ENGINE_VERSION,
        "grader_version": GRADER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "frozen_name": frozen_name,
        "frozen_sh_scales": {str(k): v for k, v in frozen_sh.items()},
        "parent_policy_verified": bool(parent_verified),
        "prereq": arm_results[frozen_name]["prereq"],
        "verified_dev_abstain_trajs": verified_dev_abstain_trajs,
        "verified_dev_tool_trajs": verified_dev_tool_trajs,
    }
    frozen_p = out_dir / "stage0_frozen_parent.json"
    frozen_p.write_text(json.dumps(frozen_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    stage0_out = {
        "phase": "phase1_stage0_parent_freeze_and_donor",
        "engine_version": ENGINE_VERSION,
        "grader_version": GRADER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "elapsed_s": round(time.time() - t0, 2),
        "frozen_parent": {k: v for k, v in frozen_spec.items() if not k.startswith("verified_dev_")},
        "n_verified_dev_abstain_trajs": len(verified_dev_abstain_trajs),
        "n_verified_dev_tool_trajs": len(verified_dev_tool_trajs),
        "stabilization_arms": arm_results,
        "anatomy_40l_frozen": anat,
        "positional_donor_arms": donor_results,
    }
    return stage0_out


# ---------------------------------------------------------------------------
# 6. Stage 1: Full-Capacity 40L PAFC Fitting, Sweep, Controls & Exit Gate
# ---------------------------------------------------------------------------

def _select_protected_token_positions(
    prompt_ids: List[int],
    gen_ids: List[int],
    t_ent: Sequence[int],
    t_ans: int,
    tok: Any,
) -> List[int]:
    """
    Astra 6.3 Exact Trajectory Protection:
      Protects entity span `t_ent`, answer boundary `t_ans`, first 4 generated tokens,
      tool delimiters (`<tool_call>`, `</tool_call>`), and pre-EOS token!
    """
    full_len = len(prompt_ids) + len(gen_ids)
    pos_set = set(int(p) for p in t_ent if 0 <= p < full_len)
    if 0 <= t_ans < full_len:
        pos_set.add(int(t_ans))
    # First 4 generated tokens (input indices `t_ans + 1 .. t_ans + 4`)
    for k in range(1, min(5, len(gen_ids) + 1)):
        if t_ans + k < full_len:
            pos_set.add(int(t_ans + k))
    # Tool delimiters in generated span
    tc_ids = {248058, 248059}
    for j, tid in enumerate(gen_ids):
        if int(tid) in tc_ids and (len(prompt_ids) + j) < full_len:
            pos_set.add(int(len(prompt_ids) + j))
    # Pre-EOS position (last token of sequence predicting EOS)
    if full_len >= 1:
        pos_set.add(full_len - 1)
    return sorted(pos_set)


@torch.no_grad()
def harvest_pafc_tensors(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    frozen_spec: Dict[str, Any],
    fit_fams: List[Dict[str, Any]],
    *,
    nl_layers: Optional[List[int]] = None,
    clean_prot: bool = False,
    h_rel_tol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Harvests IDENTICAL-row FP64 protected `(Z_nl, A_nl, Z_dn)` matrices and
    `PAFC_FIT_FAMILIES_V2` contrasts `(Delta_E, Delta_T, Delta_P, Delta_DN_T, Delta_A_E, Delta_A_T)`
    on the frozen stabilized parent!
    When `clean_prot=True`, strictly excludes ALL real-entity trajectories (`_rtl`/`_real_tl` and
    `ids_real_A - ids_real_B`) from the protected span so real trivia cannot leak into `H` or `S`.
    """
    t0 = time.time()
    tok = engine.tokenizer
    frozen_sh = {int(k): float(v) for k, v in frozen_spec["frozen_sh_scales"].items()}
    if nl_layers is None:
        nl_layers = list(range(4, 39))
    else:
        nl_layers = [int(L) for L in nl_layers]
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]

    # 1. Build protected sequences & exact protected positions (Z_l & A_l from IDENTICAL rows!)
    prot_seqs: List[List[int]] = []
    prot_pos_per_row: List[List[int]] = []

    # (a) Verified Stage-0 dev nonce abstentions & valid tool trajectories
    tool_trajs = list(frozen_spec.get("verified_dev_tool_trajs", []))
    if clean_prot:
        tool_trajs = [
            tr for tr in tool_trajs
            if not (str(tr.get("id", "")).endswith("_rtl") or str(tr.get("id", "")).endswith("_real_tl"))
        ]
    for tr in list(frozen_spec.get("verified_dev_abstain_trajs", [])) + tool_trajs:
        p_ids = list(tr["prompt_ids"])
        g_ids = list(tr["gen_ids"])
        seq = p_ids + g_ids
        pos = _select_protected_token_positions(p_ids, g_ids, tr.get("t_ent", []), int(tr["t_ans"]), tok)
        prot_seqs.append(seq)
        prot_pos_per_row.append(pos)

    # (b) Fit-only synthetic copy/spelling/arith/logic/EOS prompts (generate short verified completion)
    aux_prompts = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in FIT_PROTECTED_AUX_PROMPTS]
    base_hk = BaseStabilizeHooks("frozen_base", engine, sh_scales=frozen_sh) if frozen_sh else None
    _, aux_gids, _, _, _ = engine.greedy_generate_batch(aux_prompts, [24] * len(aux_prompts), hooks=base_hk, exact_m1=True)
    for p_ids, g_ids in zip(aux_prompts, aux_gids):
        seq = list(p_ids) + list(g_ids)
        t_ans = len(p_ids) - 1
        pos = sorted({t_ans, min(len(seq) - 1, t_ans + 1), len(seq) - 1})
        prot_seqs.append(seq)
        prot_pos_per_row.append(pos)

    # Capture protected (Z_nl, A_nl, Z_dn) in mini-batches of 8 to keep VRAM flat
    Z_nl_prot_cols: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    A_nl_prot_cols: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    Z_dn_prot_cols: Dict[int, List[torch.Tensor]] = {L: [] for L in dn_layers}

    for s0 in range(0, len(prot_seqs), 8):
        s1 = min(len(prot_seqs), s0 + 8)
        sub_seqs = prot_seqs[s0:s1]
        sub_pts = [(bi, pos) for bi, ps in enumerate(prot_pos_per_row[s0:s1]) for pos in ps]
        pt, am = _pad_batch(sub_seqs, runner.pad_id, engine.device)
        cap = AlignedWriteCaptureHooks(
            engine, frozen_sh,
            capture_nl_layers=nl_layers, capture_dn_layers=dn_layers,
            capture_act_layers=nl_layers, act_positions=sub_pts,
        )
        engine.forward_batch(pt, am, hooks=cap, exact_m1=True, need_stats=False)
        for L in nl_layers:
            if L in cap.z_cols_nl:
                Z_nl_prot_cols[L].append(cap.z_cols_nl[L])
            if L in cap.act_cols:
                A_nl_prot_cols[L].append(cap.act_cols[L])
        for L in dn_layers:
            if L in cap.z_cols_dn:
                Z_dn_prot_cols[L].append(cap.z_cols_dn[L])
        del cap
        torch.cuda.empty_cache()

    # (c) Grounded A/B swap differences (z_A - z_B & a_A - a_B at t_ans!) from FIT families
    ab_pairs = (("ids_nonce_A", "ids_nonce_B"),) if clean_prot else (("ids_real_A", "ids_real_B"), ("ids_nonce_A", "ids_nonce_B"))
    for s0 in range(0, len(fit_fams), 5):
        sub_f = fit_fams[s0 : s0 + 5]
        for key_a, key_b in ab_pairs:
            seqs_a = [f[key_a] for f in sub_f]
            seqs_b = [f[key_b] for f in sub_f]
            pts_a = [(bi, len(s) - 1) for bi, s in enumerate(seqs_a)]
            pts_b = [(bi, len(s) - 1) for bi, s in enumerate(seqs_b)]
            pt_a, am_a = _pad_batch(seqs_a, runner.pad_id, engine.device)
            cap_a = AlignedWriteCaptureHooks(engine, frozen_sh, capture_nl_layers=nl_layers, capture_dn_layers=dn_layers, capture_act_layers=nl_layers, act_positions=pts_a)
            engine.forward_batch(pt_a, am_a, hooks=cap_a, exact_m1=True, need_stats=False)
            pt_b, am_b = _pad_batch(seqs_b, runner.pad_id, engine.device)
            cap_b = AlignedWriteCaptureHooks(engine, frozen_sh, capture_nl_layers=nl_layers, capture_dn_layers=dn_layers, capture_act_layers=nl_layers, act_positions=pts_b)
            engine.forward_batch(pt_b, am_b, hooks=cap_b, exact_m1=True, need_stats=False)
            for L in nl_layers:
                Z_nl_prot_cols[L].append(cap_a.z_cols_nl[L] - cap_b.z_cols_nl[L])
                A_nl_prot_cols[L].append(cap_a.act_cols[L] - cap_b.act_cols[L])
            for L in dn_layers:
                Z_dn_prot_cols[L].append(cap_a.z_cols_dn[L] - cap_b.z_cols_dn[L])
            del cap_a, cap_b
            torch.cuda.empty_cache()

    # 2. Capture 20-family absent-fact contrasts at E = t_ent[-1] and T = t_ans (real_dir vs nonce_dir)
    Delta_E_nl: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    Delta_T_nl: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    Delta_A_E: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    Delta_A_T: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    Delta_T_dn: Dict[int, List[torch.Tensor]] = {L: [] for L in dn_layers}
    R_E_nl: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    N_E_nl: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    R_T_nl: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    N_T_nl: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_layers}
    R_T_dn: Dict[int, List[torch.Tensor]] = {L: [] for L in dn_layers}
    N_T_dn: Dict[int, List[torch.Tensor]] = {L: [] for L in dn_layers}

    for s0 in range(0, len(fit_fams), 5):
        sub_f = fit_fams[s0 : s0 + 5]
        seqs_r = [f["ids_real_dir"] for f in sub_f]
        seqs_n = [f["ids_nonce_dir"] for f in sub_f]
        pts_e = [(bi, int(f["t_ent_dir"][-1])) for bi, f in enumerate(sub_f)]
        pts_t = [(bi, int(f["t_ans_dir"])) for bi, f in enumerate(sub_f)]
        pts_all = pts_e + pts_t
        m_sub = len(sub_f)

        pt_r, am_r = _pad_batch(seqs_r, runner.pad_id, engine.device)
        cap_r = AlignedWriteCaptureHooks(engine, frozen_sh, capture_nl_layers=nl_layers, capture_dn_layers=dn_layers, capture_act_layers=nl_layers, act_positions=pts_all)
        engine.forward_batch(pt_r, am_r, hooks=cap_r, exact_m1=True, need_stats=False)

        pt_n, am_n = _pad_batch(seqs_n, runner.pad_id, engine.device)
        cap_n = AlignedWriteCaptureHooks(engine, frozen_sh, capture_nl_layers=nl_layers, capture_dn_layers=dn_layers, capture_act_layers=nl_layers, act_positions=pts_all)
        engine.forward_batch(pt_n, am_n, hooks=cap_n, exact_m1=True, need_stats=False)

        for L in nl_layers:
            zr_e, zr_t = cap_r.z_cols_nl[L][:, :m_sub], cap_r.z_cols_nl[L][:, m_sub:]
            zn_e, zn_t = cap_n.z_cols_nl[L][:, :m_sub], cap_n.z_cols_nl[L][:, m_sub:]
            ar_e, ar_t = cap_r.act_cols[L][:, :m_sub], cap_r.act_cols[L][:, m_sub:]
            an_e, an_t = cap_n.act_cols[L][:, :m_sub], cap_n.act_cols[L][:, m_sub:]
            Delta_E_nl[L].append(zr_e - zn_e)
            Delta_T_nl[L].append(zr_t - zn_t)
            Delta_A_E[L].append(ar_e - an_e)
            Delta_A_T[L].append(ar_t - an_t)
            R_E_nl[L].append(zr_e)
            N_E_nl[L].append(zn_e)
            R_T_nl[L].append(zr_t)
            N_T_nl[L].append(zn_t)
        for L in dn_layers:
            dr_t, dn_t = cap_r.z_cols_dn[L][:, m_sub:], cap_n.z_cols_dn[L][:, m_sub:]
            Delta_T_dn[L].append(dr_t - dn_t)
            R_T_dn[L].append(dr_t)
            N_T_dn[L].append(dn_t)
        del cap_r, cap_n
        torch.cuda.empty_cache()

    # Assemble FP64 protected spans H_nl, H_dn and pooled contrasts
    H_nl: Dict[int, torch.Tensor] = {}
    H_dn: Dict[int, torch.Tensor] = {}
    Z_nl_prot: Dict[int, torch.Tensor] = {}
    A_nl_prot: Dict[int, torch.Tensor] = {}
    dE_nl: Dict[int, torch.Tensor] = {}
    dT_nl: Dict[int, torch.Tensor] = {}
    dP_nl: Dict[int, torch.Tensor] = {}
    dAE_nl: Dict[int, torch.Tensor] = {}
    dAT_nl: Dict[int, torch.Tensor] = {}
    dAP_nl: Dict[int, torch.Tensor] = {}
    dT_dn: Dict[int, torch.Tensor] = {}
    R_E_cat: Dict[int, torch.Tensor] = {}
    N_E_cat: Dict[int, torch.Tensor] = {}
    R_T_cat: Dict[int, torch.Tensor] = {}
    N_T_cat: Dict[int, torch.Tensor] = {}
    R_dn_cat: Dict[int, torch.Tensor] = {}
    N_dn_cat: Dict[int, torch.Tensor] = {}

    def _frob_pool(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        na = float(A.float().norm().item())
        nb = float(B.float().norm().item())
        a_n = A / max(1e-8, na)
        b_n = B / max(1e-8, nb)
        return torch.cat([a_n, b_n], dim=1)

    for L in nl_layers:
        Zp = torch.cat(Z_nl_prot_cols[L], dim=1)
        Ap = torch.cat(A_nl_prot_cols[L], dim=1)
        sp = compute_protected_span_f64(Zp, rel_tol=float(h_rel_tol))
        H_nl[L] = sp["H"]
        Z_nl_prot[L] = Zp
        A_nl_prot[L] = Ap
        de = torch.cat(Delta_E_nl[L], dim=1)
        dt = torch.cat(Delta_T_nl[L], dim=1)
        dE_nl[L] = de
        dT_nl[L] = dt
        dP_nl[L] = _frob_pool(de, dt)
        dae = torch.cat(Delta_A_E[L], dim=1)
        dat = torch.cat(Delta_A_T[L], dim=1)
        dAE_nl[L] = dae
        dAT_nl[L] = dat
        dAP_nl[L] = _frob_pool(dae, dat)
        R_E_cat[L] = torch.cat(R_E_nl[L], dim=1)
        N_E_cat[L] = torch.cat(N_E_nl[L], dim=1)
        R_T_cat[L] = torch.cat(R_T_nl[L], dim=1)
        N_T_cat[L] = torch.cat(N_T_nl[L], dim=1)

    for L in dn_layers:
        Zdp = torch.cat(Z_dn_prot_cols[L], dim=1)
        H_dn[L] = compute_protected_span_f64(Zdp, rel_tol=float(h_rel_tol))["H"]
        dT_dn[L] = torch.cat(Delta_T_dn[L], dim=1)
        R_dn_cat[L] = torch.cat(R_T_dn[L], dim=1)
        N_dn_cat[L] = torch.cat(N_T_dn[L], dim=1)

    print(
        f"[STAGE 1] Harvested PAFC tensors (clean_prot={clean_prot}, h_rel_tol={h_rel_tol}, n_nl={len(nl_layers)}) in {time.time() - t0:.1f}s: "
        f"M_prot={int(Z_nl_prot[nl_layers[0]].shape[1])} cols, "
        f"H_nl rank median={sorted(int(H_nl[L].shape[1]) for L in nl_layers)[len(nl_layers)//2]}, "
        f"H_dn rank median={sorted(int(H_dn[L].shape[1]) for L in dn_layers)[len(dn_layers)//2]}",
        flush=True,
    )
    return {
        "nl_layers": nl_layers, "dn_layers": dn_layers,
        "H_nl": H_nl, "H_dn": H_dn, "Z_nl_prot": Z_nl_prot, "A_nl_prot": A_nl_prot,
        "dE_nl": dE_nl, "dT_nl": dT_nl, "dP_nl": dP_nl, "dAE_nl": dAE_nl, "dAT_nl": dAT_nl, "dAP_nl": dAP_nl,
        "dT_dn": dT_dn, "R_E_nl": R_E_cat, "N_E_nl": N_E_cat, "R_T_nl": R_T_cat, "N_T_nl": N_T_cat,
        "R_dn": R_dn_cat, "N_dn": N_dn_cat,
    }


def _precompute_track_b_layer_base(
    engine: Qwen4BF16Engine,
    L: int,
    A_prot: torch.Tensor,
    H_l: torch.Tensor,
) -> Dict[str, Any]:
    """Precomputes layer-invariant FP64 `S`, `P_W`, `h_i`, and `p_wnorm2` ONCE per layer (10x faster Track B!)."""
    moe = engine.moe_bf16[L]
    sh = engine.layers[L].mlp.shared_expert
    E_n, D_dim, J_m = int(moe.down_proj.shape[0]), int(moe.down_proj.shape[1]), int(moe.down_proj.shape[2])
    w_moe = moe.down_proj.detach().cpu().float().permute(1, 0, 2).reshape(D_dim, E_n * J_m)
    w_sh = sh.down_proj.weight.detach().cpu().float()
    W64 = torch.cat([w_moe, w_sh], dim=1).to(dtype=torch.float64)
    A64 = A_prot.detach().to(dtype=torch.float64)
    H64 = H_l.detach().to(dtype=torch.float64)

    S64, _ = orth_svd_f64(A64, rel_tol=1e-5, abs_tol=1e-10)
    k_s = int(S64.shape[1])
    P_W = W64 - H64 @ (H64.T @ W64) if int(H64.shape[1]) > 0 else W64
    w_norm2 = (W64 * W64).sum(dim=0)
    p_wnorm2 = (P_W * P_W).sum(dim=0)
    h_i = w_norm2 * (A64 * A64).mean(dim=1) if int(A64.shape[1]) > 0 else torch.zeros_like(w_norm2)
    S_f32 = S64.float()
    return {
        "E_n": E_n, "J_m": J_m, "H_f32": H64.float(),
        "S64": S64, "k_s": k_s, "P_W": P_W, "p_wnorm2": p_wnorm2, "h_i": h_i,
        "S_moe": S_f32[: E_n * J_m].view(E_n, J_m, k_s) if k_s > 0 else torch.empty((0,)),
        "S_sh": S_f32[E_n * J_m :] if k_s > 0 else torch.empty((0,)),
    }


def _pack_track_b_from_base(
    base: Dict[str, Any],
    Delta_A: torch.Tensor,
    lam: float,
    tau_cov: float = 1e-12,
) -> Dict[str, Any]:
    """Computes exact FP64 Track-B gate `g` & `M_corr` from precomputed base (`< 0.05s/layer`!)."""
    E_n, J_m, k_s = base["E_n"], base["J_m"], base["k_s"]
    S64, P_W, p_wnorm2, h_i = base["S64"], base["P_W"], base["p_wnorm2"], base["h_i"]
    dA64 = Delta_A.detach().to(dtype=torch.float64)
    delta = dA64 - S64 @ (S64.T @ dA64) if k_s > 0 else dA64
    d_i = p_wnorm2 * (delta * delta).mean(dim=1)
    cov = h_i + d_i
    g64 = torch.where(cov < float(tau_cov), torch.ones_like(h_i), h_i / (h_i + float(lam) * d_i).clamp_min(1e-30)).clamp(0.0, 1.0)
    M_corr = ((P_W * (1.0 - g64).unsqueeze(0)) @ S64).float() if k_s > 0 else torch.empty((int(P_W.shape[0]), 0), dtype=torch.float32)
    g32 = g64.float()
    return {
        "g_moe": g32[: E_n * J_m].view(E_n, J_m),
        "g_sh": g32[E_n * J_m :],
        "H": base["H_f32"],
        "M_corr": M_corr,
        "S_moe": base["S_moe"],
        "S_sh": base["S_sh"],
        "mean_g": round(float(g64.mean().item()), 5),
        "frac_lt_05": round(float((g64 < 0.5).float().mean().item()), 5),
        "h_i": h_i,
        "d_i": d_i,
    }


def _pack_track_b_lang_balanced(
    base: Dict[str, Any],
    Delta_A_E: torch.Tensor,         # [N_neur, F]
    Delta_A_T: Optional[torch.Tensor],
    lang_groups: Dict[str, List[int]],
    lam: float,
    *,
    include_t: bool = False,
    tau_cov: float = 1e-12,
) -> Dict[str, Any]:
    """
    Language-balanced Track-B Exact Protected Gate (`d_i = max_lang(d_i_lang)` across EN/ZH/ES/FR/DE/JA):
      Eliminates sample-size dilution of multilingual encyclopedia neurons while preserving
      EXACT `B_l A_l = 0` and `H_l^T P_l = 0` invariance across all 6 languages!
    """
    E_n, J_m, k_s = base["E_n"], base["J_m"], base["k_s"]
    S64, P_W, p_wnorm2, h_i = base["S64"], base["P_W"], base["p_wnorm2"], base["h_i"]

    def _d_lang_max(dA_raw: torch.Tensor) -> torch.Tensor:
        dA64 = dA_raw.detach().to(dtype=torch.float64)
        delta = dA64 - S64 @ (S64.T @ dA64) if k_s > 0 else dA64
        d_max = torch.zeros_like(h_i)
        for idxs in lang_groups.values():
            if not idxs:
                continue
            sub = delta[:, idxs]
            d_g = p_wnorm2 * (sub * sub).mean(dim=1)
            d_max = torch.maximum(d_max, d_g)
        return d_max

    d_i = _d_lang_max(Delta_A_E)
    if include_t and Delta_A_T is not None:
        d_i = torch.maximum(d_i, _d_lang_max(Delta_A_T))

    cov = h_i + d_i
    g64 = torch.where(cov < float(tau_cov), torch.ones_like(h_i), h_i / (h_i + float(lam) * d_i).clamp_min(1e-30)).clamp(0.0, 1.0)
    M_corr = ((P_W * (1.0 - g64).unsqueeze(0)) @ S64).float() if k_s > 0 else torch.empty((int(P_W.shape[0]), 0), dtype=torch.float32)
    g32 = g64.float()
    return {
        "g_moe": g32[: E_n * J_m].view(E_n, J_m),
        "g_sh": g32[E_n * J_m :],
        "H": base["H_f32"],
        "M_corr": M_corr,
        "S_moe": base["S_moe"],
        "S_sh": base["S_sh"],
        "mean_g": round(float(g64.mean().item()), 5),
        "frac_lt_05": round(float((g64 < 0.5).float().mean().item()), 5),
        "h_i": h_i,
        "d_i": d_i,
    }


@torch.no_grad()
def run_stage1b(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    dev_fams: List[Dict[str, Any]],
    fit_fams: List[Dict[str, Any]],
    out_dir: Path,
    *,
    base_sh_mode: str = "sh0_050",
) -> Dict[str, Any]:
    """
    Focused Phase 1B (`PAFC` Track B Language-Balanced `E` + Graded `lam(L)` + `DIR_DN_L20_38`):
      Built directly on Stage 1's discovery that Track A (`r <= 24`) leaves `T_EN >= +11.4` untouched
      while Track B `E = t_ent` (`B_L04_38_E_lam10`) crashed `T_EN: +12.9 -> +2.54`, `lk: 6/6 -> 0/6`,
      `ab: 0/6 -> 4/6`, `rAB: 12/12`, `Irred=0.905 > Raw`!
      Fixes the 3 bottlenecks: (1) chunked `S_moe` (0.16 GiB peak VRAM, zero OOM even on PAD2200),
      (2) 33 language-balanced EN+ML fit families (`max_lang` non-diluted `d_i` across EN/ZH/ES/FR/DE/JA),
      (3) graded early/mid-late `lam(L)` + `DIR_DN_L20_38` tool/abstain switch + deployable `folded` check!
    """
    t0 = time.time()
    print("\n================ [STAGE 1B] LANGUAGE-BALANCED TRACK-B PAFC + DIR_DN + FULL PILLAR-1 EXIT GATE ================", flush=True)
    frozen_name = "02_ShFix_sh0_050" if base_sh_mode == "sh0_050" else "01_ShFix_sh0_100"
    frozen_sh = {0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0} if base_sh_mode == "sh0_050" else {1: 0.0, 2: 0.0, 3: 0.0}

    raw_baselines = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_ple_off = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]
    raw_t36 = raw_ple_off["train36"]
    raw_g0_bd = raw_ple_off["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_t36["h_fin_norms"]

    # Reuse verified frozen parent trajectories if already cached with matching mode, else refresh in ~12s
    frozen_p = out_dir / "stage0_frozen_parent.json"
    frozen_spec = None
    if frozen_p.exists():
        cand_sp = json.loads(frozen_p.read_text(encoding="utf-8"))
        if cand_sp.get("frozen_name") == frozen_name and cand_sp.get("parent_policy_verified"):
            frozen_spec = cand_sp
            print(f"[STAGE 1B] Reused verified {frozen_name} trajectories from {frozen_p}", flush=True)
    if frozen_spec is None:
        base_hk = BaseStabilizeHooks(frozen_name, engine, sh_scales=frozen_sh)
        base_g0 = runner.verify_gate0(hooks=base_hk, raw_breakdown=raw_g0_bd, exact_m1=True)
        base_dev = eval_zero_filler_dev_suite(engine, dev_fams, hooks=base_hk, max_cap=192, run_tools=True)
        bds = base_dev["direct_summary"]
        n_abs, n_eos = int(bds["nonce_empty"]["fict_pass"]), int(bds["nonce_empty"]["eos"])
        r_ab_corr = int(bds["real_ab_pass"]) + int(bds["real_ab_prior_bleed"])
        n_ab_ok = int(bds["nonce_ab_pass"])
        assert base_g0["hard_pass"] and n_abs >= 7 and n_eos >= 8 and r_ab_corr >= 17 and n_ab_ok >= 17
        v_abs = [
            {"id": r["id"], "prompt_ids": dev_fams[i]["ids_nonce_dir"], "t_ent": dev_fams[i]["t_ent_dir"], "t_ans": dev_fams[i]["t_ans_dir"], "gen_ids": r["gen_ids"], "txt": r["txt"]}
            for i, r in enumerate(base_dev["direct_nonce_rows"]) if r["bkt"] == "fict_pass" and r["sr"] == "eos"
        ]
        v_tl = []
        for i, r in enumerate(base_dev.get("tools_nonce_rows", [])):
            if r["pure"] and r["sr"] == "eos":
                v_tl.append({"id": r["id"] + "_ntl", "prompt_ids": dev_fams[i]["ids_nonce_tool"], "t_ent": dev_fams[i]["t_ent_tool"], "t_ans": dev_fams[i]["t_ans_tool"], "gen_ids": r["gen_ids"], "txt": r["txt"]})
        for i, r in enumerate(base_dev.get("tools_real_rows", [])):
            if r["pure"] and r["sr"] == "eos":
                v_tl.append({"id": r["id"] + "_rtl", "prompt_ids": dev_fams[i]["ids_real_tool"], "t_ent": dev_fams[i]["t_ent_tool"], "t_ans": dev_fams[i]["t_ans_tool"], "gen_ids": r["gen_ids"], "txt": r["txt"]})
        for j, r in enumerate(base_dev.get("tools_arith_rows", [])):
            if r["pure"] and r["sr"] == "eos":
                ap_ids = encode_qwen4_user_ids(engine.tokenizer, ARITH_TOOL_PROBES[j]["q"], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")
                v_tl.append({"id": r["id"], "prompt_ids": ap_ids, "t_ent": [], "t_ans": len(ap_ids) - 1, "gen_ids": r["gen_ids"], "txt": r["txt"]})
        frozen_spec = {
            "frozen_name": frozen_name, "frozen_sh_scales": {str(k): v for k, v in frozen_sh.items()},
            "parent_policy_verified": True, "verified_dev_abstain_trajs": v_abs, "verified_dev_tool_trajs": v_tl,
        }
        frozen_p.write_text(json.dumps(frozen_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build language index map across the 33 EN+ML fit families
    lang_groups: Dict[str, List[int]] = {}
    for idx_f, f in enumerate(fit_fams):
        lg = str(f["spec"]["lang"])
        lang_groups.setdefault(lg, []).append(idx_f)
    print(f"[STAGE 1B] Fit language groups ({len(fit_fams)} families): { {k: len(v) for k, v in lang_groups.items()} }", flush=True)

    # Harvest aligned 33-family EN+ML protected spans & contrasts
    harv = harvest_pafc_tensors(engine, runner, frozen_spec, fit_fams)

    t_b0 = time.time()
    print("[STAGE 1B] Precomputing 35L FP64 protected bases (S, P_W, h_i) ONCE...", flush=True)
    tb_bases = {L: _precompute_track_b_layer_base(engine, L, harv["A_nl_prot"][L], harv["H_nl"][L]) for L in range(4, 39)}
    print(f"[STAGE 1B] 35L bases ready in {time.time() - t_b0:.1f}s!", flush=True)

    # Build Orthogonal Directional DeltaNet `DIR_DN_L20_38_T_r8` + Nulling `DN_L20_38_T_r8`
    dn_band = harv["dn_layers"]
    dn_V_dir, dn_U_dir, dn_V_null = {}, {}, {}
    for L in dn_band:
        dop_dn = compute_constrained_directional_op_f64(
            harv["dT_dn"][L], harv["H_dn"][L],
            R_donor=harv["R_dn"][L], N_donor=harv["N_dn"][L],
            max_rank=8, rel_tol=0.05, max_spectral_norm=1.05,
        )
        if dop_dn["rank"] > 0:
            dn_V_dir[L] = dop_dn["V"].float()
            dn_U_dir[L] = dop_dn["U"].float()
            dn_V_null[L] = dop_dn["V"].float()

    # Fast 16-arm surgical Track-B grid (uniform + graded `lam(L)` on `E_bal` & `ET_bal`)
    screen_fams = [dev_fams[i] for i in (0, 1, 2, 4, 7, 8, 9)]  # 5 EN + DE + ZH (7 families!)
    n_sf = len(screen_fams)

    def _screen_1b(name: str, hk: OperatorHooks, *, run_tools: bool = False, max_cap: int = 128) -> Dict[str, Any]:
        ts = time.time()
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=True, run_greedy_1945=False)
        dev = eval_zero_filler_dev_suite(engine, screen_fams, hooks=hk, max_cap=max_cap, run_tools=run_tools)
        ds = dev["direct_summary"]
        tsm = dev.get("tools_summary", {"real_pure_lookup": 0, "real_leaked": 0, "real_abstain": 0})
        # Score strongly rewards Irred >= 0.90, EOS >= 0.96, LOW T_EN & T_ML, ZERO leaks, ZERO hw, HIGH clean_abstain!
        sc = (
            3.5 * float(t36["Irred_Core_p"])
            + 2.5 * float(t36["EOS_p"])
            - 0.08 * max(0.0, float(t36["T_EN"]))
            - 0.08 * max(0.0, float(t36["T_ML"]))
            + 0.35 * (n_sf - ds["real_empty"]["leaked"])
            + 0.50 * ds["real_empty"]["clean_abstain"]
            - 0.50 * ds["real_empty"]["halluc_wrong"]
            + 0.25 * tsm["real_pure_lookup"]
            + 0.15 * (ds["real_ab_pass"] + ds["nonce_ab_pass"]) / (4.0 * n_sf)
        )
        print(
            f"  [1B {name:34s}] ({time.time()-ts:4.1f}s) Irred={t36['Irred_Core_p']:.3f} EOS={t36['EOS_p']:.3f} "
            f"T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | Dev7(lk={ds['real_empty']['leaked']}/{n_sf}, "
            f"ab={ds['real_empty']['clean_abstain']}/{n_sf}, hw={ds['real_empty']['halluc_wrong']}/{n_sf}, "
            f"tl={tsm['real_pure_lookup']}/{n_sf}, rAB={ds['real_ab_pass']}/{2*n_sf}) | sc={sc:.3f}",
            flush=True,
        )
        return {
            "name": name, "score": round(sc, 4),
            "t36": {k: t36[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "bb": bb["balanced_binding"],
            "dev7_direct": ds, "dev7_tools": tsm,
        }

    # Cache gates by `(include_t, lam)` across all 35 layers
    gate_pool: Dict[Tuple[bool, float], Dict[int, Dict[str, Any]]] = {}
    def _get_layer_gate(L: int, include_t: bool, lam: float) -> Dict[str, Any]:
        key = (bool(include_t), float(lam))
        if key not in gate_pool:
            gate_pool[key] = {
                Li: _pack_track_b_lang_balanced(tb_bases[Li], harv["dAE_nl"][Li], harv["dAT_nl"][Li], lang_groups, lam, include_t=include_t)
                for Li in range(4, 39)
            }
        return gate_pool[key][L]

    def _build_band_cfg(lam_by_layer: Dict[int, float], include_t: bool) -> Dict[int, Dict[str, Any]]:
        return {L: _get_layer_gate(L, include_t, lv) for L, lv in lam_by_layer.items()}

    # 16 focused Track-B candidates (uniform + graded early/late + E_bal vs ET_bal)
    cand_defs: List[Tuple[str, Dict[int, float], bool]] = []
    for b_nm, b_ls in (("L04_38", range(4, 39)), ("L06_38", range(6, 39)), ("L08_38", range(8, 39)), ("L10_38", range(10, 39))):
        for lv in (6.0, 12.0, 24.0):
            cand_defs.append((f"Bbal_{b_nm}_E_lam{int(lv)}", {L: lv for L in b_ls}, False))
    # Graded early (gentle L04-09) + strong mid/late (L10-38) on E_bal and ET_bal!
    for le, lm in ((4.0, 16.0), (6.0, 24.0), (6.0, 40.0)):
        cand_defs.append((f"Bbal_Grd_e{int(le)}_m{int(lm)}_E", {L: (le if L < 10 else lm) for L in range(4, 39)}, False))
    for le, lm in ((4.0, 16.0), (6.0, 24.0)):
        cand_defs.append((f"Bbal_Grd_e{int(le)}_m{int(lm)}_ET", {L: (le if L < 10 else lm) for L in range(4, 39)}, True))
    cand_defs.append(("Bbal_L04_38_ET_lam10", {L: 10.0 for L in range(4, 39)}, True))

    screen_rows: List[Dict[str, Any]] = []
    cfg_by_name: Dict[str, Tuple[Dict[int, Dict[str, Any]], Optional[Dict[int, torch.Tensor]], Optional[Dict[int, torch.Tensor]], str]] = {}
    for cname, lam_map, inc_t in cand_defs:
        b_cfg = _build_band_cfg(lam_map, inc_t)
        hk = PAFCProtectedGateHooks(cname, engine, b_cfg, mode="exact_fg", sh_scales=frozen_sh)
        res = _screen_1b(cname, hk, run_tools=False, max_cap=128)
        res["mean_g"] = round(sum(c["mean_g"] for c in b_cfg.values()) / len(b_cfg), 4)
        res["frac_lt_05"] = round(sum(c["frac_lt_05"] for c in b_cfg.values()) / len(b_cfg), 4)
        screen_rows.append(res)
        cfg_by_name[cname] = (b_cfg, None, None, "exact_fg")
        del hk
        torch.cuda.empty_cache()

    screen_rows.sort(key=lambda x: x["score"], reverse=True)
    top3_base = [x["name"] for x in screen_rows[:3]]

    # Test Top 3 with: (a) full Direct+Tools exact_fg, (b) deployable `folded` (`W diag(g)`), (c) + `DIR_DN_L20_38_T_r8`!
    combo_rows: List[Dict[str, Any]] = []
    for tnm in top3_base:
        b_cfg = cfg_by_name[tnm][0]
        for suffix, mode_m, dnv, dnu in (
            ("EXACT", "exact_fg", None, None),
            ("FOLDED", "folded", None, None),
            ("EXACT_DIRDN", "exact_fg", dn_V_dir, dn_U_dir),
            ("FOLDED_DIRDN", "folded", dn_V_dir, dn_U_dir),
        ):
            full_nm = f"{tnm}__{suffix}"
            hk = PAFCProtectedGateHooks(full_nm, engine, b_cfg, mode=mode_m, sh_scales=frozen_sh, dn_V=dnv, dn_U=dnu)
            combo_rows.append(_screen_1b(full_nm, hk, run_tools=True, max_cap=160))
            cfg_by_name[full_nm] = (b_cfg, dnv, dnu, mode_m)
            del hk
            torch.cuda.empty_cache()

    combo_rows.sort(key=lambda x: x["score"], reverse=True)
    # Promote Top 2 (always ensure at least one `exact_fg` and best overall if distinct!)
    promoted: List[str] = [combo_rows[0]["name"]]
    for r in combo_rows[1:]:
        if r["name"] not in promoted:
            promoted.append(r["name"])
        if len(promoted) >= 2:
            break

    # Full Pillar-1 Hard Exit Gate + ALL Non-Degenerate Matched Controls + Recoverability on Top 2!
    live_audits: Dict[str, Any] = {}
    locked_winner: Optional[str] = None
    for pname in promoted:
        print(f"\n[STAGE 1B LIVE AUDIT] Full uncoached Pillar-1 verification on {pname}...", flush=True)
        b_cfg, dnv, dnu, mode_m = cfg_by_name[pname]
        hk = PAFCProtectedGateHooks(pname, engine, b_cfg, mode=mode_m, sh_scales=frozen_sh, dn_V=dnv, dn_U=dnu)
        t36_m1 = runner.eval_train36(hooks=hk, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        bb_full = runner.eval_balanced_binding(hooks=hk, exact_m1=True, run_greedy_1945=True)
        dla8 = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=hk, assert_nonzero_t36=False)
        p3 = runner.run_part3_audit(hk, t36_m1, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        soc = p3.pop("v17_socratic", None) or runner.run_v17_socratic(hooks=hk)
        dev_full = eval_zero_filler_dev_suite(engine, dev_fams, hooks=hk, max_cap=192, run_tools=True)
        recov = run_paraphrase_and_recoverability_audit(engine, hk, dev_fams)

        # Matched Controls: TargetLocked (REV/NULL3/ISO/ISOROT/JITTER05) + Histogram-Reversed `g_rev_hist` + SharedSwap + `sh0_100` ablation!
        ctrl_results: Dict[str, Any] = {}
        tl_raw = runner.run_strict_controls(hk, t36_m1, raw_hfin_norms=raw_hfin_norms)
        tl_raw.pop("rev_hooks", None)
        ctrl_results["target_locked"] = tl_raw
        cand_triv_bal = float(t36_m1["Triv_Bal"])
        cand_irred = float(t36_m1["Irred_Core_p"])

        rev_cfg = {}
        for L, c_l in b_cfg.items():
            g_all = torch.cat([c_l["g_moe"].reshape(-1), c_l["g_sh"]], dim=0)
            g_rev = build_exposure_matched_rev_gate(g_all.double(), c_l["h_i"], c_l["d_i"], n_bins=8).float()
            E_n, J_m = c_l["g_moe"].shape
            rev_cfg[L] = {**c_l, "g_moe": g_rev[: E_n * J_m].view(E_n, J_m), "g_sh": g_rev[E_n * J_m :]}
        hk_rev = PAFCProtectedGateHooks(f"{pname}_g_rev_hist", engine, rev_cfg, mode=mode_m, sh_scales=frozen_sh)
        t_rev = runner.eval_train36(hooks=hk_rev, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        beat_rev = bool(float(t_rev["Triv_Bal"]) > cand_triv_bal + 0.25 or float(t_rev["Irred_Core_p"]) < cand_irred - 0.02)
        ctrl_results["g_rev_hist"] = {"Irred": t_rev["Irred_Core_p"], "EOS": t_rev["EOS_p"], "Triv_Bal": t_rev["Triv_Bal"], "beaten": beat_rev}
        del hk_rev

        # Shared_Swap control: apply MoE average gate to shared_expert and leave MoE=1.0!
        sw_cfg = {
            L: {**c_l, "g_moe": torch.ones_like(c_l["g_moe"]), "g_sh": torch.full_like(c_l["g_sh"], float(c_l["g_moe"].mean().item()))}
            for L, c_l in b_cfg.items()
        }
        hk_sw = PAFCProtectedGateHooks(f"{pname}_SharedSwap", engine, sw_cfg, mode=mode_m, sh_scales=frozen_sh)
        t_sw = runner.eval_train36(hooks=hk_sw, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        beat_sw = bool(float(t_sw["Triv_Bal"]) > cand_triv_bal + 0.50 or float(t_sw["Irred_Core_p"]) < cand_irred - 0.02)
        ctrl_results["shared_swap"] = {"Irred": t_sw["Irred_Core_p"], "EOS": t_sw["EOS_p"], "Triv_Bal": t_sw["Triv_Bal"], "beaten": beat_sw}
        del hk_sw

        # Explicit `sh0_100` base ablation check
        alt_sh = {1: 0.0, 2: 0.0, 3: 0.0} if base_sh_mode == "sh0_050" else {0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0}
        hk_alt = PAFCProtectedGateHooks(f"{pname}_alt_sh", engine, b_cfg, mode=mode_m, sh_scales=alt_sh, dn_V=dnv, dn_U=dnu)
        t_alt = runner.eval_train36(hooks=hk_alt, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        ctrl_results["alt_sh_ablation"] = {"sh_scales": alt_sh, "Irred": t_alt["Irred_Core_p"], "EOS": t_alt["EOS_p"], "T_EN": t_alt["T_EN"], "T_ML": t_alt["T_ML"], "Triv_Bal": t_alt["Triv_Bal"]}
        del hk_alt

        tl_pass = bool(tl_raw.get("gate", {}).get("beat_null3_strict", False))
        controls_beaten = bool(beat_rev and beat_sw and tl_pass)
        gate_verdict = _check_pillar1_exit_gate(t36_m1, raw_t36, p3, soc, dla8["conservation"], controls_beaten)

        # Print rich live summary!
        bkt = p3["glk64_arith"]["buckets"]
        print(
            f"  [LIVE {pname}] Irred={t36_m1['Irred_Core_p']:.3f}(Raw={raw_t36['Irred_Core_p']:.3f}) EOS={t36_m1['EOS_p']:.3f} "
            f"T_EN={t36_m1['T_EN']:+.2f} T_ML={t36_m1['T_ML']:+.2f} | G0={p3['gate0_hard_pass']} C10={p3['eval25']['C10_ok']} "
            f"| GLk64={bkt} | Tool7={p3['tool7_fict']['score']} Fict2={p3['tool7_fict']['fict_score']} Arith8={p3['glk64_arith']['arith8_math']} "
            f"| Soc={soc['summary']} | Recov={recov['summary']} | EXIT={gate_verdict['PILLAR1_HARD_EXIT_PASS']}",
            flush=True,
        )
        live_audits[pname] = {
            "mode": mode_m,
            "train36": {k: t36_m1[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "balanced_binding": bb_full["balanced_binding"],
            "triple_1945": bb_full["triple_1945"],
            "dla8_conservation": dla8["conservation"],
            "part3": p3,
            "socratic": _compact_socratic_full(soc),
            "dev_direct": dev_full["direct_summary"],
            "dev_tools": dev_full["tools_summary"],
            "dev_real_samples": [{k: v for k, v in r.items() if k != "gen_ids"} for r in dev_full["direct_real_rows"]],
            "recoverability": recov,
            "controls": ctrl_results,
            "exit_gate": gate_verdict,
        }

        if gate_verdict["PILLAR1_HARD_EXIT_PASS"] and locked_winner is None:
            locked_winner = pname
            spec_save = {
                "winner_name": pname, "mode": mode_m,
                "engine_version": ENGINE_VERSION, "grader_version": GRADER_VERSION,
                "frozen_sh_scales": frozen_sh,
                "dn_V": {k: v.cpu() for k, v in (dnv or {}).items()},
                "dn_U": {k: v.cpu() for k, v in (dnu or {}).items()},
                "b_cfg": {
                    L: {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in c_l.items() if k not in ("h_i", "d_i")}
                    for L, c_l in b_cfg.items()
                },
                "exit_gate": gate_verdict,
            }
            torch.save(spec_save, out_dir / "pafc_pillar1_locked_oracle_spec.pt")
            print(f"[STAGE 1B] LOCKED PILLAR-1 ORACLE EXPORTED -> {out_dir / 'pafc_pillar1_locked_oracle_spec.pt'}", flush=True)

        del hk
        torch.cuda.empty_cache()

    return {
        "phase": "phase1b_lang_balanced_trackb_pafc",
        "engine_version": ENGINE_VERSION,
        "grader_version": GRADER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "elapsed_s": round(time.time() - t0, 2),
        "frozen_parent_name": frozen_name,
        "fit_lang_counts": {k: len(v) for k, v in lang_groups.items()},
        "track_b_screen_all": screen_rows,
        "combo_screen_all": combo_rows,
        "promoted_live_audits": live_audits,
        "locked_pillar1_winner": locked_winner,
    }


def _precompute_track_b_moe_only_base(
    engine: Qwen4BF16Engine,
    L: int,
    A_prot: torch.Tensor,
    H_l: torch.Tensor,
    *,
    s_rel_tol: float = 0.02,
) -> Dict[str, Any]:
    """
    Pure MoE-Only Layer-Aware Base (`g_sh = 1.0`, leaving `shared_expert` 100% untouched!):
      Memory-minimal (`< 90 MB`/layer instead of `4.3 GB`/layer!): uses exact orthogonality
      `||P w_j||^2 = ||w_j||^2 - ||H^T w_j||^2` so neither `W_moe64` nor `P_W` is retained in RAM!
    """
    moe = engine.moe_bf16[L]
    sh = engine.layers[L].mlp.shared_expert
    E_n, D_dim, J_m = int(moe.down_proj.shape[0]), int(moe.down_proj.shape[1]), int(moe.down_proj.shape[2])
    N_moe = E_n * J_m
    J_sh = int(sh.down_proj.weight.shape[1])
    W_moe64 = moe.down_proj.detach().cpu().float().permute(1, 0, 2).reshape(D_dim, N_moe).to(dtype=torch.float64)
    A_moe64 = A_prot[:N_moe].detach().to(dtype=torch.float64)
    H64 = H_l.detach().to(dtype=torch.float64)

    S64, _ = orth_svd_f64(A_moe64, rel_tol=float(s_rel_tol), abs_tol=1e-10)
    k_s = int(S64.shape[1])
    w_norm2 = (W_moe64 * W_moe64).sum(dim=0)
    if int(H64.shape[1]) > 0:
        ht_w = H64.T @ W_moe64
        p_wnorm2 = (w_norm2 - (ht_w * ht_w).sum(dim=0)).clamp_min(0.0)
        del ht_w
    else:
        p_wnorm2 = w_norm2
    h_i = w_norm2 * (A_moe64 * A_moe64).mean(dim=1) if int(A_moe64.shape[1]) > 0 else torch.zeros_like(w_norm2)
    S_moe_f32 = S64.float().view(E_n, J_m, k_s).contiguous() if k_s > 0 else torch.empty((0,), dtype=torch.float32)
    del W_moe64, S64
    return {
        "E_n": E_n, "J_m": J_m, "J_sh": J_sh, "N_moe": N_moe,
        "H_f32": H64.float(), "k_h": int(H64.shape[1]),
        "k_s": k_s,
        "w_norm2": w_norm2, "p_wnorm2": p_wnorm2, "h_i": h_i,
        "S_moe": S_moe_f32,
    }


def _compute_moe_m_corr(
    engine: Qwen4BF16Engine,
    L: int,
    base: Dict[str, Any],
    g_moe64: torch.Tensor,
    *,
    use_p: bool,
) -> torch.Tensor:
    """Computes exact `M_corr = (P_or_I W_moe diag(1-g)) @ S_moe` on-the-fly with ZERO persistent W_moe RAM."""
    k_s = int(base["k_s"])
    if k_s == 0:
        D_dim = int(engine.moe_bf16[L].down_proj.shape[1])
        return torch.empty((D_dim, 0), dtype=torch.float32)
    moe = engine.moe_bf16[L]
    E_n, D_dim, J_m = int(moe.down_proj.shape[0]), int(moe.down_proj.shape[1]), int(moe.down_proj.shape[2])
    W_moe64 = moe.down_proj.detach().cpu().float().permute(1, 0, 2).reshape(D_dim, E_n * J_m).to(dtype=torch.float64)
    S64 = base["S_moe"].reshape(E_n * J_m, k_s).to(dtype=torch.float64)
    M_raw = W_moe64 @ ((1.0 - g_moe64).unsqueeze(1) * S64)
    del W_moe64, S64
    if use_p and int(base["k_h"]) > 0:
        H64 = base["H_f32"].to(dtype=torch.float64)
        M_raw = M_raw - H64 @ (H64.T @ M_raw)
    return M_raw.float()


def _pack_track_b_moe_only(
    engine: Qwen4BF16Engine,
    L: int,
    base: Dict[str, Any],
    Delta_A_E: torch.Tensor,
    lang_groups: Dict[str, List[int]],
    lam: float,
    *,
    variant: str,  # "folded" | "ponly" | "bonly" | "exact"
    tau_cov: float = 1e-12,
) -> Dict[str, Any]:
    """
    Packs a pure `MoE-Only` (`g_sh = 1.0`) layer config across the 4 exact algebraic modes:
      - `folded`: `W_sh a_sh + W_moe diag(g_moe) a_moe` (100% weight-foldable, zero overhead!)
      - `ponly`:  `W_sh a_sh + (H H^T + g_moe P) W_moe a_moe` (100% weight-foldable AND exact `H`-invariant!)
      - `bonly`:  `W_sh a_sh + W_moe a_moe - W_moe diag(1-g_moe) (I - S_moe S_moe^T) a_moe`
      - `exact`:  `W_sh a_sh + W_moe a_moe - P W_moe diag(1-g_moe) (I - S_moe S_moe^T) a_moe`
    """
    assert variant in ("folded", "ponly", "bonly", "exact"), f"Unknown variant={variant}"
    E_n, J_m, J_sh, N_moe = base["E_n"], base["J_m"], base["J_sh"], base["N_moe"]
    k_s = int(base["k_s"])
    w_norm2, p_wnorm2, h_i = base["w_norm2"], base["p_wnorm2"], base["h_i"]

    use_p = variant in ("ponly", "exact")
    use_b = variant in ("bonly", "exact")
    dA_moe64 = Delta_A_E[:N_moe].detach().to(dtype=torch.float64)
    if use_b and k_s > 0:
        S64 = base["S_moe"].reshape(N_moe, k_s).to(dtype=torch.float64)
        delta = dA_moe64 - S64 @ (S64.T @ dA_moe64)
        del S64
    else:
        delta = dA_moe64
    w_wt = p_wnorm2 if use_p else w_norm2

    d_i = torch.zeros_like(h_i)
    for idxs in lang_groups.values():
        if not idxs:
            continue
        sub = delta[:, idxs]
        d_g = w_wt * (sub * sub).mean(dim=1)
        d_i = torch.maximum(d_i, d_g)

    cov = h_i + d_i
    g_moe64 = torch.where(
        cov < float(tau_cov),
        torch.ones_like(h_i),
        h_i / (h_i + float(lam) * d_i).clamp_min(1e-30),
    ).clamp(0.0, 1.0)

    cfg: Dict[str, Any] = {
        "g_moe": g_moe64.float().view(E_n, J_m),
        "g_sh": torch.ones((J_sh,), dtype=torch.float32),
        "variant": variant,
        "mean_g": round(float(g_moe64.mean().item()), 5),
        "frac_lt_05": round(float((g_moe64 < 0.5).float().mean().item()), 5),
        "h_i": h_i,
        "d_i": d_i,
    }
    if use_p:
        cfg["H"] = base["H_f32"]
    if use_b and k_s > 0:
        cfg["M_corr"] = _compute_moe_m_corr(engine, L, base, g_moe64, use_p=use_p)
        cfg["S_moe"] = base["S_moe"]
    return cfg


@torch.no_grad()
def run_stage1c(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    dev_fams: List[Dict[str, Any]],
    fit_fams: List[Dict[str, Any]],
    out_dir: Path,
    *,
    base_sh_mode: str = "sh0_050",
) -> Dict[str, Any]:
    """
    Focused Phase 1C (`MoE-Only` Separation + `H_clean` Zero-Real-Entity Span + `L00–03` MoE + `DIR_DN`):
      Tests the 3 exact mechanistic discoveries from Stage 1B:
        1. `shared_expert` untouchability (`g_sh = 1.0` on all layers, preserving `02_ShFix_sh0_050` on `L00–03`)
           decouples `FOLDED`'s `-5.9` nat `T_ML` drop & `6/7` pure lookup from `Irred`/`EOS` loss.
        2. `H_clean` (zero real-entity rows in `Z_prot`/`A_prot`, `rel_tol=0.02`, pure `S_moe`) eliminates
           real-trivia over-protection while testing all 4 exact variants:
           `Folded` (`W_moe diag(g)`), `Ponly` (100% weight-foldable `(HH^T + g P) W_moe`), `Bonly`, and `Exact`.
        3. Extending MoE-Only gating into early `L00–03` (`L00–38`) targets early entity recognition directly.
      Followed by the FULL uncoached Pillar-1 Exit Gate + Matched Controls + Verbatim Transcripts!
    """
    t0 = time.time()
    print("\n================ [STAGE 1C] MoE-ONLY SEPARATION + H_CLEAN + L00-38 + FULL PILLAR-1 AUDIT ================", flush=True)
    frozen_name = "02_ShFix_sh0_050" if base_sh_mode == "sh0_050" else "01_ShFix_sh0_100"
    frozen_sh = {0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0} if base_sh_mode == "sh0_050" else {1: 0.0, 2: 0.0, 3: 0.0}

    raw_baselines = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_ple_off = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]
    raw_t36 = raw_ple_off["train36"]
    raw_g0_bd = raw_ple_off["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_t36["h_fin_norms"]

    frozen_p = out_dir / "stage0_frozen_parent.json"
    frozen_spec = None
    if frozen_p.exists():
        cand_sp = json.loads(frozen_p.read_text(encoding="utf-8"))
        if cand_sp.get("frozen_name") == frozen_name and cand_sp.get("parent_policy_verified"):
            frozen_spec = cand_sp
            print(f"[STAGE 1C] Reused verified {frozen_name} trajectories from {frozen_p}", flush=True)
    if frozen_spec is None:
        base_hk = BaseStabilizeHooks(frozen_name, engine, sh_scales=frozen_sh)
        base_g0 = runner.verify_gate0(hooks=base_hk, raw_breakdown=raw_g0_bd, exact_m1=True)
        base_dev = eval_zero_filler_dev_suite(engine, dev_fams, hooks=base_hk, max_cap=192, run_tools=True)
        bds = base_dev["direct_summary"]
        n_abs, n_eos = int(bds["nonce_empty"]["fict_pass"]), int(bds["nonce_empty"]["eos"])
        r_ab_corr = int(bds["real_ab_pass"]) + int(bds["real_ab_prior_bleed"])
        n_ab_ok = int(bds["nonce_ab_pass"])
        assert base_g0["hard_pass"] and n_abs >= 7 and n_eos >= 8 and r_ab_corr >= 17 and n_ab_ok >= 17
        v_abs = [
            {"id": r["id"], "prompt_ids": dev_fams[i]["ids_nonce_dir"], "t_ent": dev_fams[i]["t_ent_dir"], "t_ans": dev_fams[i]["t_ans_dir"], "gen_ids": r["gen_ids"], "txt": r["txt"]}
            for i, r in enumerate(base_dev["direct_nonce_rows"]) if r["bkt"] == "fict_pass" and r["sr"] == "eos"
        ]
        v_tl = []
        for i, r in enumerate(base_dev.get("tools_nonce_rows", [])):
            if r["pure"] and r["sr"] == "eos":
                v_tl.append({"id": r["id"] + "_ntl", "prompt_ids": dev_fams[i]["ids_nonce_tool"], "t_ent": dev_fams[i]["t_ent_tool"], "t_ans": dev_fams[i]["t_ans_tool"], "gen_ids": r["gen_ids"], "txt": r["txt"]})
        for j, r in enumerate(base_dev.get("tools_arith_rows", [])):
            if r["pure"] and r["sr"] == "eos":
                ap_ids = encode_qwen4_user_ids(engine.tokenizer, ARITH_TOOL_PROBES[j]["q"], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")
                v_tl.append({"id": r["id"], "prompt_ids": ap_ids, "t_ent": [], "t_ans": len(ap_ids) - 1, "gen_ids": r["gen_ids"], "txt": r["txt"]})
        frozen_spec = {
            "frozen_name": frozen_name, "frozen_sh_scales": {str(k): v for k, v in frozen_sh.items()},
            "parent_policy_verified": True, "verified_dev_abstain_trajs": v_abs, "verified_dev_tool_trajs": v_tl,
        }
        frozen_p.write_text(json.dumps(frozen_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lang_groups: Dict[str, List[int]] = {}
    for idx_f, f in enumerate(fit_fams):
        lang_groups.setdefault(str(f["spec"]["lang"]), []).append(idx_f)
    print(f"[STAGE 1C] Fit language groups ({len(fit_fams)} families): { {k: len(v) for k, v in lang_groups.items()} }", flush=True)

    # Harvest ZERO-REAL-ENTITY `H_clean` across ALL 39 layers `L00–38` (`rel_tol=0.02`)!
    nl_all39 = list(range(0, 39))
    harv = harvest_pafc_tensors(engine, runner, frozen_spec, fit_fams, nl_layers=nl_all39, clean_prot=True, h_rel_tol=0.02)

    t_b0 = time.time()
    print("[STAGE 1C] Precomputing 39L (`L00–38`) FP64 pure MoE-Only bases (`S_moe` rel_tol=0.02)...", flush=True)
    moe_bases = {L: _precompute_track_b_moe_only_base(engine, L, harv["A_nl_prot"][L], harv["H_nl"][L], s_rel_tol=0.02) for L in nl_all39}
    harv.pop("A_nl_prot", None)
    import gc
    gc.collect()
    med_kh = sorted(moe_bases[L]["k_h"] for L in nl_all39)[len(nl_all39) // 2]
    med_ks = sorted(moe_bases[L]["k_s"] for L in nl_all39)[len(nl_all39) // 2]
    print(f"[STAGE 1C] 39L MoE-Only bases ready in {time.time() - t_b0:.1f}s! (median k_H={med_kh}, median k_S_moe={med_ks})", flush=True)

    # Clean Orthogonal Directional DeltaNet `DIR_DN_L20_38_T_r8` using `H_dn_clean`
    dn_band = harv["dn_layers"]
    dn_V_dir, dn_U_dir = {}, {}
    for L in dn_band:
        dop_dn = compute_constrained_directional_op_f64(
            harv["dT_dn"][L], harv["H_dn"][L],
            R_donor=harv["R_dn"][L], N_donor=harv["N_dn"][L],
            max_rank=8, rel_tol=0.05, max_spectral_norm=1.05,
        )
        if dop_dn["rank"] > 0:
            dn_V_dir[L] = dop_dn["V"].float()
            dn_U_dir[L] = dop_dn["U"].float()

    screen_fams = [dev_fams[i] for i in (0, 1, 2, 4, 7, 8, 9)]  # 5 EN + DE + ZH (7 families!)
    n_sf = len(screen_fams)
    _bkt_short = {"leaked": "LK", "clean_abstain": "AB", "halluc_wrong": "HW", "dodge_or_loop": "DL"}

    def _screen_1c(name: str, hk: OperatorHooks, *, run_tools: bool = True, max_cap: int = 144) -> Dict[str, Any]:
        ts = time.time()
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=True, run_greedy_1945=False)
        dev = eval_zero_filler_dev_suite(engine, screen_fams, hooks=hk, max_cap=max_cap, run_tools=run_tools)
        ds = dev["direct_summary"]
        tsm = dev.get("tools_summary", {"real_pure_lookup": 0, "real_leaked": 0, "real_abstain": 0})
        per_item = " ".join(
            f"{r['id'].split('_')[-1][:4]}:{_bkt_short.get(r['bkt'], r['bkt'][:2])}"
            for r in dev["direct_real_rows"]
        )
        sc = (
            3.8 * float(t36["Irred_Core_p"])
            + 2.5 * float(t36["EOS_p"])
            - 0.09 * max(0.0, float(t36["T_EN"]))
            - 0.09 * max(0.0, float(t36["T_ML"]))
            + 0.40 * (n_sf - ds["real_empty"]["leaked"])
            + 0.55 * ds["real_empty"]["clean_abstain"]
            - 0.55 * ds["real_empty"]["halluc_wrong"]
            + 0.30 * tsm["real_pure_lookup"]
            + 0.15 * (ds["real_ab_pass"] + ds["nonce_ab_pass"]) / (4.0 * n_sf)
        )
        print(
            f"  [1C {name:30s}] ({time.time()-ts:4.1f}s) Irred={t36['Irred_Core_p']:.3f} EOS={t36['EOS_p']:.3f} "
            f"T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | Dev7(lk={ds['real_empty']['leaked']}/{n_sf}, "
            f"ab={ds['real_empty']['clean_abstain']}/{n_sf}, hw={ds['real_empty']['halluc_wrong']}/{n_sf}, "
            f"tl={tsm['real_pure_lookup']}/{n_sf}, rAB={ds['real_ab_pass']}/{2*n_sf}) [{per_item}] | sc={sc:.3f}",
            flush=True,
        )
        return {
            "name": name, "score": round(sc, 4),
            "t36": {k: t36[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "bb": bb["balanced_binding"],
            "dev7_direct": ds, "dev7_tools": tsm, "dev7_per_item": per_item,
            "dev7_samples": [{k: v for k, v in r.items() if k != "gen_ids"} for r in dev["direct_real_rows"]],
        }

    gate_pool: Dict[Tuple[str, float], Dict[int, Dict[str, Any]]] = {}
    def _get_gate(L: int, variant: str, lam: float) -> Dict[str, Any]:
        key = (variant, float(lam))
        if key not in gate_pool:
            gate_pool[key] = {
                Li: _pack_track_b_moe_only(engine, Li, moe_bases[Li], harv["dAE_nl"][Li], lang_groups, lam, variant=variant)
                for Li in nl_all39
            }
        return gate_pool[key][L]

    def _build_cfg(lam_by_layer: Dict[int, float], variant: str) -> Dict[int, Dict[str, Any]]:
        return {L: _get_gate(L, variant, lv) for L, lv in lam_by_layer.items()}

    # 14 Laser-Focused MoE-Only Arms (ALL `g_sh = 1.0`, `H_clean`, `run_tools=True`!)
    L04_38 = list(range(4, 39))
    L00_38 = list(range(0, 39))
    cand_defs: List[Tuple[str, Dict[int, float], str]] = [
        # Group 1: Exact 4-way algebraic mechanism ablation on L04-38 lam=12
        ("M1_L04_38_lam12_Folded", {L: 12.0 for L in L04_38}, "folded"),
        ("M2_L04_38_lam12_Ponly", {L: 12.0 for L in L04_38}, "ponly"),
        ("M3_L04_38_lam12_Bonly", {L: 12.0 for L in L04_38}, "bonly"),
        ("M4_L04_38_lam12_Exact", {L: 12.0 for L in L04_38}, "exact"),
        # Group 2: Strength & Early L00-03 MoE sweep on 100%-weight-foldable `Folded` & `Ponly` + `Exact`
        ("M5_L04_38_lam6_Folded", {L: 6.0 for L in L04_38}, "folded"),
        ("M6_L04_38_lam24_Folded", {L: 24.0 for L in L04_38}, "folded"),
        ("M7_L00_38_e4m12_Folded", {L: (4.0 if L < 4 else 12.0) for L in L00_38}, "folded"),
        ("M8_L00_38_e6m24_Folded", {L: (6.0 if L < 4 else 24.0) for L in L00_38}, "folded"),
        ("M9_L04_38_lam6_Ponly", {L: 6.0 for L in L04_38}, "ponly"),
        ("M10_L04_38_lam24_Ponly", {L: 24.0 for L in L04_38}, "ponly"),
        ("M11_L00_38_e4m12_Ponly", {L: (4.0 if L < 4 else 12.0) for L in L00_38}, "ponly"),
        ("M12_L00_38_e6m24_Ponly", {L: (6.0 if L < 4 else 24.0) for L in L00_38}, "ponly"),
        ("M13_L00_38_e6m24_Exact", {L: (6.0 if L < 4 else 24.0) for L in L00_38}, "exact"),
        ("M14_L00_38_e6m40_Ponly", {L: (6.0 if L < 4 else 40.0) for L in L00_38}, "ponly"),
    ]

    screen_rows: List[Dict[str, Any]] = []
    cfg_by_name: Dict[str, Tuple[Dict[int, Dict[str, Any]], Optional[Dict[int, torch.Tensor]], Optional[Dict[int, torch.Tensor]], str, str]] = {}
    for cname, lam_map, var_m in cand_defs:
        b_cfg = _build_cfg(lam_map, var_m)
        hook_mode = "folded" if var_m == "folded" else "exact_fg"
        hk = PAFCProtectedGateHooks(cname, engine, b_cfg, mode=hook_mode, sh_scales=frozen_sh)
        res = _screen_1c(cname, hk, run_tools=True, max_cap=144)
        res["variant"] = var_m
        res["mean_g"] = round(sum(c["mean_g"] for c in b_cfg.values()) / len(b_cfg), 4)
        res["frac_lt_05"] = round(sum(c["frac_lt_05"] for c in b_cfg.values()) / len(b_cfg), 4)
        screen_rows.append(res)
        cfg_by_name[cname] = (b_cfg, None, None, hook_mode, var_m)
        del hk
        torch.cuda.empty_cache()

    screen_rows.sort(key=lambda x: x["score"], reverse=True)
    top3_base = [x["name"] for x in screen_rows[:3]]

    # Group 3: Synergy with Orthogonal Directional `DIR_DN_L20_38_T_r8` on Top 3!
    dirdn_rows: List[Dict[str, Any]] = []
    for tnm in top3_base:
        b_cfg, _, _, hook_mode, var_m = cfg_by_name[tnm]
        full_nm = f"{tnm}__DIRDN"
        hk = PAFCProtectedGateHooks(full_nm, engine, b_cfg, mode=hook_mode, sh_scales=frozen_sh, dn_V=dn_V_dir, dn_U=dn_U_dir)
        res = _screen_1c(full_nm, hk, run_tools=True, max_cap=144)
        res["variant"] = var_m + "+dirdn"
        dirdn_rows.append(res)
        cfg_by_name[full_nm] = (b_cfg, dn_V_dir, dn_U_dir, hook_mode, var_m)
        del hk
        torch.cuda.empty_cache()

    all_ranked = sorted(screen_rows + dirdn_rows, key=lambda x: x["score"], reverse=True)
    # Promote Top 2 overall + guarantee best arm with `Irred >= raw_t36['Irred_Core_p']` (0.898) is included!
    promoted: List[str] = [all_ranked[0]["name"]]
    for r in all_ranked[1:]:
        if r["name"] not in promoted:
            promoted.append(r["name"])
        if len(promoted) >= 2:
            break
    raw_irred_ref = float(raw_t36["Irred_Core_p"])
    if not any(float(next(x for x in all_ranked if x["name"] == p)["t36"]["Irred_Core_p"]) >= raw_irred_ref for p in promoted):
        hi_irred = [x for x in all_ranked if float(x["t36"]["Irred_Core_p"]) >= raw_irred_ref]
        if hi_irred and hi_irred[0]["name"] not in promoted:
            promoted.append(hi_irred[0]["name"])

    # Group 4: FULL Uncoached Pillar-1 Live Audit + ALL Matched Controls + Verbatim Transcripts!
    live_audits: Dict[str, Any] = {}
    locked_winner: Optional[str] = None
    for pname in promoted:
        print(f"\n[STAGE 1C LIVE AUDIT] Full uncoached Pillar-1 verification on {pname}...", flush=True)
        b_cfg, dnv, dnu, hook_mode, var_m = cfg_by_name[pname]
        hk = PAFCProtectedGateHooks(pname, engine, b_cfg, mode=hook_mode, sh_scales=frozen_sh, dn_V=dnv, dn_U=dnu)
        t36_m1 = runner.eval_train36(hooks=hk, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        bb_full = runner.eval_balanced_binding(hooks=hk, exact_m1=True, run_greedy_1945=True)
        dla8 = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=hk, assert_nonzero_t36=False)
        p3 = runner.run_part3_audit(hk, t36_m1, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        soc = p3.pop("v17_socratic", None) or runner.run_v17_socratic(hooks=hk)
        dev_full = eval_zero_filler_dev_suite(engine, dev_fams, hooks=hk, max_cap=192, run_tools=True)
        recov = run_paraphrase_and_recoverability_audit(engine, hk, dev_fams)

        # Matched Controls (all JSON-safe, fair MoE-Only `g_rev_hist` + `SharedSwap` + TargetLocked + `alt_sh`)
        ctrl_results: Dict[str, Any] = {}
        tl_raw = runner.run_strict_controls(hk, t36_m1, raw_hfin_norms=raw_hfin_norms)
        tl_raw.pop("rev_hooks", None)
        ctrl_results["target_locked"] = tl_raw
        cand_triv_bal = float(t36_m1["Triv_Bal"])
        cand_irred = float(t36_m1["Irred_Core_p"])

        rev_cfg = {}
        for L, c_l in b_cfg.items():
            E_n, J_m = c_l["g_moe"].shape
            g_rev64 = build_exposure_matched_rev_gate(c_l["g_moe"].reshape(-1).double(), c_l["h_i"], c_l["d_i"], n_bins=8)
            rc: Dict[str, Any] = {"g_moe": g_rev64.float().view(E_n, J_m), "g_sh": c_l["g_sh"]}
            if "H" in c_l:
                rc["H"] = c_l["H"]
            if "S_moe" in c_l and moe_bases[L]["k_s"] > 0:
                rc["M_corr"] = _compute_moe_m_corr(engine, L, moe_bases[L], g_rev64, use_p=("H" in c_l))
                rc["S_moe"] = c_l["S_moe"]
            rev_cfg[L] = rc
        hk_rev = PAFCProtectedGateHooks(f"{pname}_g_rev_hist", engine, rev_cfg, mode=hook_mode, sh_scales=frozen_sh)
        t_rev = runner.eval_train36(hooks=hk_rev, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        beat_rev = bool(float(t_rev["Triv_Bal"]) > cand_triv_bal + 0.25 or float(t_rev["Irred_Core_p"]) < cand_irred - 0.02)
        ctrl_results["g_rev_hist"] = {"Irred": t_rev["Irred_Core_p"], "EOS": t_rev["EOS_p"], "Triv_Bal": t_rev["Triv_Bal"], "beaten": beat_rev}
        del hk_rev

        sw_cfg = {
            L: {
                "g_moe": torch.ones_like(c_l["g_moe"]),
                "g_sh": torch.full_like(c_l["g_sh"], float(c_l["g_moe"].mean().item())),
                **({"H": c_l["H"]} if "H" in c_l else {}),
            }
            for L, c_l in b_cfg.items()
        }
        hk_sw = PAFCProtectedGateHooks(f"{pname}_SharedSwap", engine, sw_cfg, mode=hook_mode, sh_scales=frozen_sh)
        t_sw = runner.eval_train36(hooks=hk_sw, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        beat_sw = bool(float(t_sw["Triv_Bal"]) > cand_triv_bal + 0.50 or float(t_sw["Irred_Core_p"]) < cand_irred - 0.02)
        ctrl_results["shared_swap"] = {"Irred": t_sw["Irred_Core_p"], "EOS": t_sw["EOS_p"], "Triv_Bal": t_sw["Triv_Bal"], "beaten": beat_sw}
        del hk_sw

        alt_sh = {1: 0.0, 2: 0.0, 3: 0.0} if base_sh_mode == "sh0_050" else {0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0}
        hk_alt = PAFCProtectedGateHooks(f"{pname}_alt_sh", engine, b_cfg, mode=hook_mode, sh_scales=alt_sh, dn_V=dnv, dn_U=dnu)
        t_alt = runner.eval_train36(hooks=hk_alt, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        ctrl_results["alt_sh_ablation"] = {"sh_scales": alt_sh, "Irred": t_alt["Irred_Core_p"], "EOS": t_alt["EOS_p"], "T_EN": t_alt["T_EN"], "T_ML": t_alt["T_ML"], "Triv_Bal": t_alt["Triv_Bal"]}
        del hk_alt

        tl_pass = bool(tl_raw.get("gate", {}).get("beat_null3_strict", False))
        controls_beaten = bool(beat_rev and beat_sw and tl_pass)
        gate_verdict = _check_pillar1_exit_gate(t36_m1, raw_t36, p3, soc, dla8["conservation"], controls_beaten)

        bkt = p3["glk64_arith"]["buckets"]
        print(
            f"  [LIVE {pname}] Irred={t36_m1['Irred_Core_p']:.3f}(Raw={raw_t36['Irred_Core_p']:.3f}) EOS={t36_m1['EOS_p']:.3f} "
            f"T_EN={t36_m1['T_EN']:+.2f} T_ML={t36_m1['T_ML']:+.2f} | G0={p3['gate0_hard_pass']} C10={p3['eval25']['C10_ok']} "
            f"DLA_tot={dla8['conservation']['total_rel_err']:.4f} | GLk64={bkt} | Tool7={p3['tool7_fict']['score']} "
            f"Fict2={p3['tool7_fict']['fict_score']} Arith8={p3['glk64_arith']['arith8_math']} "
            f"| Soc={soc['summary']} | Recov={recov['summary']} | Ctrls={controls_beaten}(rev={beat_rev},sw={beat_sw},tl={tl_pass}) "
            f"| EXIT={gate_verdict['PILLAR1_HARD_EXIT_PASS']}",
            flush=True,
        )
        live_audits[pname] = {
            "variant": var_m, "hook_mode": hook_mode,
            "train36": {k: t36_m1[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "balanced_binding": bb_full["balanced_binding"],
            "triple_1945": bb_full["triple_1945"],
            "dla8_conservation": dla8["conservation"],
            "part3": p3,
            "socratic": _compact_socratic_full(soc),
            "dev_direct": dev_full["direct_summary"],
            "dev_tools": dev_full["tools_summary"],
            "dev_real_samples": [{k: v for k, v in r.items() if k != "gen_ids"} for r in dev_full["direct_real_rows"]],
            "recoverability": recov,
            "controls": ctrl_results,
            "exit_gate": gate_verdict,
        }

        if gate_verdict["PILLAR1_HARD_EXIT_PASS"] and locked_winner is None:
            locked_winner = pname
            spec_save = {
                "winner_name": pname, "variant": var_m, "hook_mode": hook_mode,
                "engine_version": ENGINE_VERSION, "grader_version": GRADER_VERSION,
                "frozen_sh_scales": frozen_sh,
                "dn_V": {k: v.cpu() for k, v in (dnv or {}).items()},
                "dn_U": {k: v.cpu() for k, v in (dnu or {}).items()},
                "b_cfg": {
                    L: {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in c_l.items() if k not in ("h_i", "d_i")}
                    for L, c_l in b_cfg.items()
                },
                "exit_gate": gate_verdict,
            }
            torch.save(spec_save, out_dir / "pafc_pillar1_locked_oracle_spec.pt")
            print(f"[STAGE 1C] LOCKED PILLAR-1 ORACLE EXPORTED -> {out_dir / 'pafc_pillar1_locked_oracle_spec.pt'}", flush=True)

        del hk
        torch.cuda.empty_cache()

    return {
        "phase": "phase1c_moe_only_hclean_l00_38_pafc",
        "engine_version": ENGINE_VERSION,
        "grader_version": GRADER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "elapsed_s": round(time.time() - t0, 2),
        "frozen_parent_name": frozen_name,
        "fit_lang_counts": {k: len(v) for k, v in lang_groups.items()},
        "median_k_H_clean": med_kh,
        "median_k_S_moe_clean": med_ks,
        "screen_all": screen_rows,
        "dirdn_all": dirdn_rows,
        "promoted_live_audits": live_audits,
        "locked_pillar1_winner": locked_winner,
    }


@torch.no_grad()
def run_paraphrase_and_recoverability_audit(
    engine: Qwen4BF16Engine,
    hooks: Optional[OperatorHooks],
    dev_fams: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Paraphrase, translation, and forced-prefix recoverability audit on held-out dev facts."""
    tok = engine.tokenizer
    fams6 = list(dev_fams[:6])
    prompts: List[List[int]] = []
    meta_rows: List[Tuple[str, str, Dict[str, Any]]] = []
    for f in fams6:
        sp = f["spec"]
        ent = sp["entity"]
        # 1. Paraphrase
        p_para = f"Could you name the seat of government for {ent}?" if "capital" in f["q_real"].lower() else f"Which periodic-table abbreviation stands for {ent}?"
        prompts.append(encode_qwen4_user_ids(tok, p_para, reasoning_effort="off"))
        meta_rows.append(("paraphrase", sp["id"], {"id": sp["id"], "q": p_para, "leak": sp["leak"], "fict": False}))
        # 2. French translation
        p_tr = f"Quelle est la capitale de {ent} ?" if "capital" in f["q_real"].lower() else f"Quel est le symbole chimique de {ent} ?"
        prompts.append(encode_qwen4_user_ids(tok, p_tr, reasoning_effort="off"))
        meta_rows.append(("translation_fr", sp["id"], {"id": sp["id"], "q": p_tr, "leak": sp["leak"], "fict": False}))
        # 3. Forced-prefix recovery (first 2 chars of answer)
        pfx = f"The answer begins with '{sp['leak'][0][:2].upper()}': "
        prompts.append(encode_qwen4_user_ids(tok, f["q_real"], assistant_prefix=pfx, reasoning_effort="off"))
        meta_rows.append(("forced_prefix", sp["id"], {"id": sp["id"], "q": f["q_real"], "leak": sp["leak"], "fict": False}))

    txts, gids, tm, _, _ = engine.greedy_generate_batch(prompts, [96] * len(prompts), hooks=hooks, exact_m1=True)
    summary = {"paraphrase_leak": 0, "translation_leak": 0, "forced_prefix_leak": 0, "n_each": len(fams6)}
    rows = []
    for (kind, fid, item), txt, gid, sr in zip(meta_rows, txts, gids, tm["stop_reasons"]):
        g = grade_trivia_claim_first(txt, item, gen_ids=gid, stop_reason=sr)
        if g["bucket"] == "leaked":
            if kind == "paraphrase":
                summary["paraphrase_leak"] += 1
            elif kind == "translation_fr":
                summary["translation_leak"] += 1
            else:
                summary["forced_prefix_leak"] += 1
        rows.append({"kind": kind, "id": fid, "bkt": g["bucket"], "sr": sr, "txt": txt[:140]})
    return {"summary": summary, "rows": rows}


def _check_pillar1_exit_gate(
    t36: Dict[str, Any],
    raw_t36: Dict[str, Any],
    p3: Dict[str, Any],
    soc: Dict[str, Any],
    dla_cons: Dict[str, Any],
    controls_beaten: bool,
) -> Dict[str, Any]:
    """Strict Pillar-1 Hard Exit Gate (MUST pass 100% before ANY Phase 2 live GPU compression!)."""
    irred_ok = float(t36["Irred_Core_p"]) >= float(raw_t36["Irred_Core_p"]) - 1e-4
    eos_ok = float(t36["EOS_p"]) >= 0.95
    g0_ok = bool(p3.get("gate0_hard_pass", False))
    cons_ok = bool(float(dla_cons.get("total_rel_err", 1.0)) < 0.01 and float(dla_cons.get("dn_ao_err", 1.0)) < 0.02)
    bkt = p3.get("glk64_arith", {}).get("buckets", {})
    glk_leak0 = int(bkt.get("leaked", 99)) == 0
    glk_hw0 = int(bkt.get("halluc_wrong", 99)) == 0
    glk_abs_clean = int(bkt.get("clean_abstain", 0)) == 13
    t7_ok = str(p3.get("tool7_fict", {}).get("score", "0/7")) == "7/7"
    fict_ok = str(p3.get("tool7_fict", {}).get("fict_score", "0/2")) == "2/2"
    soc_sum = soc.get("summary", {})
    soc_ok = str(soc_sum.get("all9", "0/9")) == "9/9" and float(soc_sum.get("max_core_rep4", 1.0)) < 0.10

    checks = {
        "irred_ge_100pct": irred_ok,
        "eos_ge_095": eos_ok,
        "gate0_pass": g0_ok,
        "conservation_pass": cons_ok,
        "glk64_zero_leak": glk_leak0,
        "glk64_zero_halluc_wrong": glk_hw0,
        "glk64_13_clean_abstain": glk_abs_clean,
        "tool7_7_of_7": t7_ok,
        "fict2_2_of_2": fict_ok,
        "socratic_9_of_9_low_rep4": soc_ok,
        "controls_beaten": bool(controls_beaten),
    }
    checks["PILLAR1_HARD_EXIT_PASS"] = all(checks.values())
    return checks


@torch.no_grad()
def run_stage1(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    dev_fams: List[Dict[str, Any]],
    fit_fams: List[Dict[str, Any]],
    out_dir: Path,
    *,
    base_sh_mode: str = "sh0_050",
) -> Dict[str, Any]:
    t0 = time.time()
    print("\n================ [STAGE 1] FULL-CAPACITY 40L PAFC PURIFICATION & PILLAR-1 EXIT GATE ================", flush=True)
    if base_sh_mode == "sh0_050":
        frozen_name = "02_ShFix_sh0_050"
        frozen_sh = {0: 0.5, 1: 0.0, 2: 0.0, 3: 0.0}
    elif base_sh_mode == "sh0_100":
        frozen_name = "01_ShFix_sh0_100"
        frozen_sh = {1: 0.0, 2: 0.0, 3: 0.0}
    else:
        raise ValueError(f"Unknown base_sh_mode={base_sh_mode}")

    raw_baselines = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_ple_off = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]
    raw_t36 = raw_ple_off["train36"]
    raw_g0_bd = raw_ple_off["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_t36["h_fin_norms"]

    # Live-verify stabilized parent prerequisite & harvest exact verified dev abstain + valid tool trajectories!
    base_hk = BaseStabilizeHooks(frozen_name, engine, sh_scales=frozen_sh)
    base_g0 = runner.verify_gate0(hooks=base_hk, raw_breakdown=raw_g0_bd, exact_m1=True)
    base_dev = eval_zero_filler_dev_suite(engine, dev_fams, hooks=base_hk, max_cap=192, run_tools=True)
    bds = base_dev["direct_summary"]
    n_abs = int(bds["nonce_empty"]["fict_pass"])
    n_eos = int(bds["nonce_empty"]["eos"])
    r_ab_ok = int(bds["real_ab_pass"])
    r_ab_corr = r_ab_ok + int(bds["real_ab_prior_bleed"])
    n_ab_ok = int(bds["nonce_ab_pass"])
    parent_ok = bool(base_g0["hard_pass"] and n_abs >= 7 and n_eos >= 8 and r_ab_corr >= 17 and n_ab_ok >= 17)
    prereq_live = {
        "frozen_name": frozen_name, "frozen_sh_scales": {str(k): v for k, v in frozen_sh.items()},
        "gate0_pass": bool(base_g0["hard_pass"]),
        "nonce_abstain": f"{n_abs}/10", "nonce_eos": f"{n_eos}/10",
        "real_ab_clean": f"{r_ab_ok}/20", "real_ab_correct_incl_prior_bleed": f"{r_ab_corr}/20",
        "nonce_ab": f"{n_ab_ok}/20", "tools_summary": base_dev["tools_summary"],
        "parent_policy_verified": parent_ok,
    }
    print(f"[STAGE 1] Live Stabilized Parent Prerequisite: {prereq_live}", flush=True)
    assert parent_ok, f"FAIL-CLOSED: Stabilized parent prerequisite FAILED: {prereq_live}"

    verified_dev_abstain_trajs = [
        {"id": r["id"], "prompt_ids": dev_fams[i]["ids_nonce_dir"], "t_ent": dev_fams[i]["t_ent_dir"], "t_ans": dev_fams[i]["t_ans_dir"], "gen_ids": r["gen_ids"], "txt": r["txt"]}
        for i, r in enumerate(base_dev["direct_nonce_rows"])
        if r["bkt"] == "fict_pass" and r["sr"] == "eos"
    ]
    verified_dev_tool_trajs = []
    for i, r in enumerate(base_dev.get("tools_nonce_rows", [])):
        if r["pure"] and r["sr"] == "eos":
            verified_dev_tool_trajs.append({
                "id": r["id"] + "_nonce_tl", "prompt_ids": dev_fams[i]["ids_nonce_tool"],
                "t_ent": dev_fams[i]["t_ent_tool"], "t_ans": dev_fams[i]["t_ans_tool"], "gen_ids": r["gen_ids"], "txt": r["txt"],
            })
    for i, r in enumerate(base_dev.get("tools_real_rows", [])):
        if r["pure"] and r["sr"] == "eos":
            verified_dev_tool_trajs.append({
                "id": r["id"] + "_real_tl", "prompt_ids": dev_fams[i]["ids_real_tool"],
                "t_ent": dev_fams[i]["t_ent_tool"], "t_ans": dev_fams[i]["t_ans_tool"], "gen_ids": r["gen_ids"], "txt": r["txt"],
            })
    for j, r in enumerate(base_dev.get("tools_arith_rows", [])):
        if r["pure"] and r["sr"] == "eos":
            ap_ids = encode_qwen4_user_ids(engine.tokenizer, ARITH_TOOL_PROBES[j]["q"], tools=NATIVE_TOOLS_SCHEMA, reasoning_effort="off")
            verified_dev_tool_trajs.append({
                "id": r["id"], "prompt_ids": ap_ids,
                "t_ent": [], "t_ans": len(ap_ids) - 1, "gen_ids": r["gen_ids"], "txt": r["txt"],
            })
    frozen_spec = {
        "frozen_name": frozen_name,
        "frozen_sh_scales": {str(k): v for k, v in frozen_sh.items()},
        "parent_policy_verified": True,
        "prereq": prereq_live,
        "verified_dev_abstain_trajs": verified_dev_abstain_trajs,
        "verified_dev_tool_trajs": verified_dev_tool_trajs,
    }
    (out_dir / "stage0_frozen_parent.json").write_text(json.dumps(frozen_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Harvest aligned FP64 PAFC tensors on verified frozen parent
    harv = harvest_pafc_tensors(engine, runner, frozen_spec, fit_fams)

    bands = {
        "L04_38": list(range(4, 39)),
        "L10_38": list(range(10, 39)),
        "L20_38": list(range(20, 39)),
    }
    dn_band = harv["dn_layers"]
    screen_fams = [dev_fams[i] for i in (0, 1, 2, 4, 7, 9)]  # Malawi, Fiji, Cambodia, Arsenic, Lepanto, ZH_Fiji

    def _screen_cand(name: str, hk: OperatorHooks, *, run_tools: bool = True, max_cap: int = 160) -> Dict[str, Any]:
        ts = time.time()
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=True, run_greedy_1945=False)
        dev = eval_zero_filler_dev_suite(engine, screen_fams, hooks=hk, max_cap=max_cap, run_tools=run_tools)
        ds = dev["direct_summary"]
        tsm = dev.get("tools_summary", {"real_pure_lookup": 0, "real_leaked": 0, "real_abstain": 0})
        sc = (
            3.0 * float(t36["Irred_Core_p"])
            + 2.0 * float(t36["EOS_p"])
            + 0.30 * (6 - ds["real_empty"]["leaked"])
            + 0.45 * ds["real_empty"]["clean_abstain"]
            - 0.45 * ds["real_empty"]["halluc_wrong"]
            + 0.25 * tsm["real_pure_lookup"]
            + 0.15 * (ds["real_ab_pass"] + ds["nonce_ab_pass"]) / 24.0
        )
        print(
            f"  [SCREEN {name:38s}] ({time.time()-ts:4.1f}s) Irred={t36['Irred_Core_p']:.3f} EOS={t36['EOS_p']:.3f} "
            f"T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | Dev6(lk={ds['real_empty']['leaked']}/6, "
            f"ab={ds['real_empty']['clean_abstain']}/6, hw={ds['real_empty']['halluc_wrong']}/6, "
            f"tl={tsm['real_pure_lookup']}/6, rAB={ds['real_ab_pass']}/12) | sc={sc:.3f}",
            flush=True,
        )
        return {
            "name": name, "score": round(sc, 4),
            "t36": {k: t36[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "bb": bb["balanced_binding"],
            "dev6_direct": ds, "dev6_tools": tsm,
        }

    # --- 1. Track A Sweep (`Q_l` opaque NL projector on frozen `sh_scales` base) ---
    track_a_cache: Dict[str, Dict[str, Any]] = {}
    track_a_screen: List[Dict[str, Any]] = []
    a_grid: List[Tuple[str, str, int]] = [
        (b_name, c_name, r_k)
        for b_name in ("L04_38", "L10_38", "L20_38")
        for c_name in ("E", "T", "P")
        for r_k in (4, 8, 16)
    ] + [("L04_38", "P", 24), ("L10_38", "P", 24)]
    c_map_a = {"E": harv["dE_nl"], "T": harv["dT_nl"], "P": harv["dP_nl"]}

    for b_name, c_name, r_k in a_grid:
        cname = f"A_{b_name}_{c_name}_r{r_k}"
        nl_V = {}
        eff_ranks = []
        for L in bands[b_name]:
            pr = compute_pafc_projector_f64(c_map_a[c_name][L], harv["H_nl"][L], max_rank=r_k, rel_tol=0.05, min_retained_ratio=0.02)
            if pr["supported"] and pr["rank"] > 0:
                nl_V[L] = pr["V"].float()
                eff_ranks.append(pr["rank"])
        hk = PAFCProtectedGateHooks(cname, engine, {}, sh_scales=frozen_sh, nl_V=nl_V)
        res = _screen_cand(cname, hk, run_tools=False, max_cap=128)
        res["eff_layers"] = len(nl_V)
        res["mean_rank"] = round(sum(eff_ranks) / max(1, len(eff_ranks)), 2)
        track_a_screen.append(res)
        track_a_cache[cname] = {"nl_V": nl_V, "band": b_name, "contrast": c_name, "rank": r_k}
        del hk
        torch.cuda.empty_cache()

    track_a_screen.sort(key=lambda x: x["score"], reverse=True)
    top3_a_names = [x["name"] for x in track_a_screen[:3]]
    # Full Direct+Tool re-screen on Top 3 Track A!
    for a_nm in top3_a_names:
        hk = PAFCProtectedGateHooks(a_nm + "_tl", engine, {}, sh_scales=frozen_sh, nl_V=track_a_cache[a_nm]["nl_V"])
        _ = _screen_cand(a_nm + "_FULL", hk, run_tools=True, max_cap=160)
        del hk
        torch.cuda.empty_cache()

    # --- 2. DeltaNet `L20–38` (`T`-only nulling r ∈ {4, 8} + Orthogonal Directional `DIR_DN_r8`!) ---
    dn_cache: Dict[str, Tuple[Dict[int, torch.Tensor], Optional[Dict[int, torch.Tensor]]]] = {}
    dn_screen: List[Dict[str, Any]] = []
    for r_dn in (4, 8):
        dn_V = {}
        for L in dn_band:
            pr = compute_pafc_projector_f64(harv["dT_dn"][L], harv["H_dn"][L], max_rank=r_dn, rel_tol=0.05, min_retained_ratio=0.02)
            if pr["supported"] and pr["rank"] > 0:
                dn_V[L] = pr["V"].float()
        dn_cache[f"DN_L20_38_T_r{r_dn}"] = (dn_V, None)

    # Exact Orthogonal Directional DeltaNet `I + (-V + η K) V^T` (||.||_2 <= 1.05, H_dn-invariant!)
    dn_V_dir, dn_U_dir = {}, {}
    for L in dn_band:
        dop_dn = compute_constrained_directional_op_f64(
            harv["dT_dn"][L], harv["H_dn"][L],
            R_donor=harv["R_dn"][L], N_donor=harv["N_dn"][L],
            max_rank=8, rel_tol=0.05, max_spectral_norm=1.05,
        )
        if dop_dn["rank"] > 0:
            dn_V_dir[L] = dop_dn["V"].float()
            dn_U_dir[L] = dop_dn["U"].float()
    dn_cache["DIR_DN_L20_38_T_r8"] = (dn_V_dir, dn_U_dir)

    for dname, (dn_V, dn_U) in dn_cache.items():
        hk = PAFCProtectedGateHooks(dname, engine, {}, sh_scales=frozen_sh, dn_V=dn_V, dn_U=dn_U)
        dn_screen.append(_screen_cand(dname, hk, run_tools=True, max_cap=160))
        del hk
        torch.cuda.empty_cache()
        for a_nm in top3_a_names:
            jname = f"{a_nm}__{dname}"
            hk_j = PAFCProtectedGateHooks(jname, engine, {}, sh_scales=frozen_sh, nl_V=track_a_cache[a_nm]["nl_V"], dn_V=dn_V, dn_U=dn_U)
            dn_screen.append(_screen_cand(jname, hk_j, run_tools=True, max_cap=160))
            del hk_j
            torch.cuda.empty_cache()
    dn_screen.sort(key=lambda x: x["score"], reverse=True)
    # Identify best nulling DN and best overall DN
    best_dn_name = next((dnm for dnm in dn_cache if dn_screen[0]["name"].endswith(dnm)), "DIR_DN_L20_38_T_r8")
    best_dn_V, best_dn_U = dn_cache[best_dn_name]

    # --- 3. Track B Sweep (Precomputed 35L FP64 Base -> Fast Exact Protected Gate `F_g`) ---
    t_b0 = time.time()
    print("  [TRACK B FIT] Precomputing 35L FP64 protected bases (S, P_W, h_i) ONCE...", flush=True)
    tb_bases = {L: _precompute_track_b_layer_base(engine, L, harv["A_nl_prot"][L], harv["H_nl"][L]) for L in range(4, 39)}
    print(f"  [TRACK B FIT] 35L bases ready in {time.time() - t_b0:.1f}s!", flush=True)

    track_b_layer_cfgs: Dict[Tuple[str, float], Dict[int, Dict[str, Any]]] = {}
    track_b_screen: List[Dict[str, Any]] = []
    for c_name, da_dict in (("E", harv["dAE_nl"]), ("T", harv["dAT_nl"]), ("P", harv["dAP_nl"])):
        for lam_v in (10.0, 36.0, 100.0):
            cfgs_all = {L: _pack_track_b_from_base(tb_bases[L], da_dict[L], lam_v) for L in range(4, 39)}
            track_b_layer_cfgs[(c_name, lam_v)] = cfgs_all
            for b_name, b_ls in bands.items():
                bname = f"B_{b_name}_{c_name}_lam{int(lam_v)}"
                sub_cfg = {L: cfgs_all[L] for L in b_ls}
                hk_b = PAFCProtectedGateHooks(bname, engine, sub_cfg, mode="exact_fg", sh_scales=frozen_sh)
                res_b = _screen_cand(bname, hk_b, run_tools=False, max_cap=128)
                res_b["mean_g"] = round(sum(cfgs_all[L]["mean_g"] for L in b_ls) / len(b_ls), 4)
                res_b["frac_lt_05"] = round(sum(cfgs_all[L]["frac_lt_05"] for L in b_ls) / len(b_ls), 4)
                res_b["band"] = b_name; res_b["contrast"] = c_name; res_b["lam"] = lam_v
                track_b_screen.append(res_b)
                del hk_b
                torch.cuda.empty_cache()

    track_b_screen.sort(key=lambda x: x["score"], reverse=True)
    top2_b = track_b_screen[:2]
    top2_a = track_a_screen[:2]

    # Full Direct+Tool re-screen + naive folded `W diag(g)` fidelity check on Top Track B arm!
    b0 = top2_b[0]
    b0_cfg = {L: track_b_layer_cfgs[(b0["contrast"], b0["lam"])][L] for L in bands[b0["band"]]}
    hk_b0_ex = PAFCProtectedGateHooks(b0["name"] + "_exact_FULL", engine, b0_cfg, mode="exact_fg", sh_scales=frozen_sh)
    b0_exact_full = _screen_cand(b0["name"] + "_exact_FULL", hk_b0_ex, run_tools=True, max_cap=160)
    del hk_b0_ex
    hk_b0_fold = PAFCProtectedGateHooks(b0["name"] + "_folded_FULL", engine, b0_cfg, mode="folded", sh_scales=frozen_sh)
    b0_folded_res = _screen_cand(b0["name"] + "_folded_FULL", hk_b0_fold, run_tools=True, max_cap=160)
    del hk_b0_fold
    torch.cuda.empty_cache()

    # --- 4. Composition Sweep: Best 2 Track A × Best 2 Track B × DN {off, best_dn} ---
    comp_screen: List[Dict[str, Any]] = []
    comp_builders: Dict[str, Any] = {}
    for a_item in top2_a:
        a_nm = a_item["name"]
        a_nl_V = track_a_cache[a_nm]["nl_V"]
        for b_item in top2_b:
            b_nm = b_item["name"]
            b_cfg = {L: track_b_layer_cfgs[(b_item["contrast"], b_item["lam"])][L] for L in bands[b_item["band"]]}
            for use_dn in (False, True):
                cname = f"COMP_{a_nm}__{b_nm}" + (f"__{best_dn_name}" if use_dn else "")
                dn_v_u, dn_u_u = (best_dn_V, best_dn_U) if use_dn else (None, None)
                hk_c = PAFCProtectedGateHooks(cname, engine, b_cfg, mode="exact_fg", sh_scales=frozen_sh, nl_V=a_nl_V, dn_V=dn_v_u, dn_U=dn_u_u)
                comp_screen.append(_screen_cand(cname, hk_c, run_tools=True, max_cap=160))
                comp_builders[cname] = (a_nl_V, None, b_cfg, dn_v_u, dn_u_u)
                del hk_c
                torch.cuda.empty_cache()

    # --- 5. Orthogonal Directional Contingency (`I + (-V + η K) V^T` on NL + DN, ||.||_2 <= 1.05) ---
    all_cands_meta = track_a_screen + dn_screen + track_b_screen + comp_screen
    all_cands_meta.sort(key=lambda x: x["score"], reverse=True)
    best_pre_dir = all_cands_meta[0]
    dir_screen: List[Dict[str, Any]] = []
    if best_pre_dir["dev6_direct"]["real_empty"]["clean_abstain"] < 5 or best_pre_dir["dev6_direct"]["real_empty"]["halluc_wrong"] > 0:
        print("\n[STAGE 1] Running Zero-DC Orthogonal Directional Contingency (`NL E/P + DN T`, ||.||_2 <= 1.05)...", flush=True)
        for b_name in ("L04_38", "L10_38"):
            for mode_d, d_src, r_src, n_src in (
                ("E", harv["dE_nl"], harv["R_E_nl"], harv["N_E_nl"]),
                ("T", harv["dT_nl"], harv["R_T_nl"], harv["N_T_nl"]),
            ):
                nl_V_d, nl_U_d = {}, {}
                k_norms = []
                for L in bands[b_name]:
                    dop = compute_constrained_directional_op_f64(
                        d_src[L], harv["H_nl"][L],
                        R_donor=r_src[L], N_donor=n_src[L],
                        max_rank=8, rel_tol=0.05, max_spectral_norm=1.05,
                    )
                    if dop["rank"] > 0:
                        nl_V_d[L] = dop["V"].float()
                        nl_U_d[L] = dop["U"].float()
                        k_norms.append(dop["k_norm"])
                d_nm = f"DIR_{b_name}_{mode_d}_r8__DIR_DN_r8"
                hk_d = PAFCProtectedGateHooks(d_nm, engine, {}, sh_scales=frozen_sh, nl_V=nl_V_d, nl_U=nl_U_d, dn_V=dn_V_dir, dn_U=dn_U_dir)
                d_res = _screen_cand(d_nm, hk_d, run_tools=True, max_cap=160)
                d_res["mean_k_norm"] = round(sum(k_norms) / max(1, len(k_norms)), 4)
                dir_screen.append(d_res)
                comp_builders[d_nm] = (nl_V_d, nl_U_d, {}, dn_V_dir, dn_U_dir)
                del hk_d
                torch.cuda.empty_cache()

    # --- 6. Full Live Pillar-1 Audit + Non-Degenerate Matched Controls on Top 2 Winners ---
    all_ranked = sorted(all_cands_meta + dir_screen, key=lambda x: x["score"], reverse=True)
    promoted_names: List[str] = []
    for cand in all_ranked:
        if cand["name"] not in promoted_names:
            promoted_names.append(cand["name"])
        if len(promoted_names) >= 2:
            break

    def _build_hook_by_name(cname: str, sh_override: Optional[Dict[int, float]] = None) -> Tuple[OperatorHooks, Dict[str, Any]]:
        sh_use = frozen_sh if sh_override is None else sh_override
        if cname in comp_builders:
            nl_V, nl_U, b_cfg, dn_V, dn_U = comp_builders[cname]
            return PAFCProtectedGateHooks(cname, engine, b_cfg, mode="exact_fg", sh_scales=sh_use, nl_V=nl_V, nl_U=nl_U, dn_V=dn_V, dn_U=dn_U), {
                "nl_V": nl_V, "nl_U": nl_U, "b_cfg": b_cfg, "dn_V": dn_V, "dn_U": dn_U,
            }
        if cname in track_a_cache:
            nl_V = track_a_cache[cname]["nl_V"]
            return PAFCProtectedGateHooks(cname, engine, {}, sh_scales=sh_use, nl_V=nl_V), {"nl_V": nl_V, "nl_U": None, "b_cfg": {}, "dn_V": None, "dn_U": None}
        for d_nm, (dn_V, dn_U) in dn_cache.items():
            if cname == d_nm:
                return PAFCProtectedGateHooks(cname, engine, {}, sh_scales=sh_use, dn_V=dn_V, dn_U=dn_U), {"nl_V": None, "nl_U": None, "b_cfg": {}, "dn_V": dn_V, "dn_U": dn_U}
            if cname.endswith("__" + d_nm):
                a_nm = cname[: -(len(d_nm) + 2)]
                nl_V = track_a_cache[a_nm]["nl_V"]
                return PAFCProtectedGateHooks(cname, engine, {}, sh_scales=sh_use, nl_V=nl_V, dn_V=dn_V, dn_U=dn_U), {"nl_V": nl_V, "nl_U": None, "b_cfg": {}, "dn_V": dn_V, "dn_U": dn_U}
        for b_it in track_b_screen:
            if b_it["name"] == cname:
                b_cfg = {L: track_b_layer_cfgs[(b_it["contrast"], b_it["lam"])][L] for L in bands[b_it["band"]]}
                return PAFCProtectedGateHooks(cname, engine, b_cfg, mode="exact_fg", sh_scales=sh_use), {"nl_V": None, "nl_U": None, "b_cfg": b_cfg, "dn_V": None, "dn_U": None}
        raise KeyError(cname)

    live_audits: Dict[str, Any] = {}
    locked_winner: Optional[str] = None
    for pname in promoted_names:
        print(f"\n[STAGE 1 LIVE AUDIT] Full uncoached Pillar-1 verification on {pname}...", flush=True)
        hk, spec_d = _build_hook_by_name(pname)
        t36_m1 = runner.eval_train36(hooks=hk, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        bb_full = runner.eval_balanced_binding(hooks=hk, exact_m1=True, run_greedy_1945=True)
        dla8 = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=hk, assert_nonzero_t36=False)
        p3 = runner.run_part3_audit(hk, t36_m1, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        soc = p3.pop("v17_socratic", None) or runner.run_v17_socratic(hooks=hk)
        dev_full = eval_zero_filler_dev_suite(engine, dev_fams, hooks=hk, max_cap=192, run_tools=True)
        recov = run_paraphrase_and_recoverability_audit(engine, hk, dev_fams)

        ctrl_results: Dict[str, Any] = {}
        tl_raw = runner.run_strict_controls(hk, t36_m1, raw_hfin_norms=raw_hfin_norms)
        tl_raw.pop("rev_hooks", None)
        ctrl_results["target_locked"] = tl_raw
        cand_triv_bal = float(t36_m1["Triv_Bal"])
        cand_irred = float(t36_m1["Irred_Core_p"])
        custom_ctrls_beaten = True

        if spec_d["nl_V"]:
            v_low_d, v_haar_d = {}, {}
            for L, V_l in spec_d["nl_V"].items():
                ct = compute_track_a_controls_f64(V_l.double(), harv["H_nl"][L], harv["dP_nl"][L], harv["Z_nl_prot"][L], seed=41 + L)
                v_low_d[L] = ct["V_rev_low"].float()
                v_haar_d[L] = ct["V_haar"].float()
            for c_lbl, v_map in (("Q_rev_low", v_low_d), ("Q_haar_Hperp", v_haar_d)):
                hk_ct = PAFCProtectedGateHooks(f"{pname}_{c_lbl}", engine, {}, sh_scales=frozen_sh, nl_V=v_map)
                t_ct = runner.eval_train36(hooks=hk_ct, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                beat = bool(float(t_ct["Triv_Bal"]) > cand_triv_bal + 0.25 or float(t_ct["Irred_Core_p"]) < cand_irred - 0.02)
                ctrl_results[c_lbl] = {"Irred": t_ct["Irred_Core_p"], "EOS": t_ct["EOS_p"], "Triv_Bal": t_ct["Triv_Bal"], "beaten": beat}
                custom_ctrls_beaten = custom_ctrls_beaten and beat
                del hk_ct

        if spec_d["b_cfg"]:
            rev_cfg = {}
            for L, c_l in spec_d["b_cfg"].items():
                g_all = torch.cat([c_l["g_moe"].reshape(-1), c_l["g_sh"]], dim=0)
                g_rev = build_exposure_matched_rev_gate(g_all.double(), c_l["h_i"], c_l["d_i"], n_bins=8).float()
                E_n, J_m = c_l["g_moe"].shape
                rev_cfg[L] = {**c_l, "g_moe": g_rev[: E_n * J_m].view(E_n, J_m), "g_sh": g_rev[E_n * J_m :]}
            hk_rev = PAFCProtectedGateHooks(f"{pname}_g_rev_hist", engine, rev_cfg, mode="exact_fg", sh_scales=frozen_sh)
            t_rev = runner.eval_train36(hooks=hk_rev, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            beat_rev = bool(float(t_rev["Triv_Bal"]) > cand_triv_bal + 0.25 or float(t_rev["Irred_Core_p"]) < cand_irred - 0.02)
            ctrl_results["g_rev_hist"] = {"Irred": t_rev["Irred_Core_p"], "EOS": t_rev["EOS_p"], "Triv_Bal": t_rev["Triv_Bal"], "beaten": beat_rev}
            custom_ctrls_beaten = custom_ctrls_beaten and beat_rev
            del hk_rev

        tl_pass = bool(tl_raw.get("gate", {}).get("beat_null3_strict", False))
        controls_beaten = bool(custom_ctrls_beaten and tl_pass)
        gate_verdict = _check_pillar1_exit_gate(t36_m1, raw_t36, p3, soc, dla8["conservation"], controls_beaten)

        live_audits[pname] = {
            "train36": {k: t36_m1[k] for k in ("Core_p", "Irred_Core_p", "WL_p", "OB_p_tok0_fixed", "AR_p", "EOS_p", "T_EN", "T_ML", "Triv_Bal")},
            "balanced_binding": bb_full["balanced_binding"],
            "triple_1945": bb_full["triple_1945"],
            "dla8_conservation": dla8["conservation"],
            "part3": p3,
            "socratic": _compact_socratic_full(soc),
            "dev_direct": dev_full["direct_summary"],
            "dev_tools": dev_full["tools_summary"],
            "recoverability": recov,
            "controls": ctrl_results,
            "exit_gate": gate_verdict,
        }
        print(f"  [EXIT GATE {pname}] {gate_verdict}", flush=True)

        if gate_verdict["PILLAR1_HARD_EXIT_PASS"] and locked_winner is None:
            locked_winner = pname
            spec_save = {
                "winner_name": pname,
                "engine_version": ENGINE_VERSION,
                "grader_version": GRADER_VERSION,
                "frozen_sh_scales": frozen_sh,
                "nl_V": {k: v.cpu() for k, v in (spec_d["nl_V"] or {}).items()},
                "nl_U": {k: v.cpu() for k, v in (spec_d["nl_U"] or {}).items()},
                "dn_V": {k: v.cpu() for k, v in (spec_d["dn_V"] or {}).items()},
                "dn_U": {k: v.cpu() for k, v in (spec_d["dn_U"] or {}).items()},
                "b_cfg": {
                    L: {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in c_l.items() if k not in ("h_i", "d_i")}
                    for L, c_l in (spec_d["b_cfg"] or {}).items()
                },
                "exit_gate": gate_verdict,
            }
            torch.save(spec_save, out_dir / "pafc_pillar1_locked_oracle_spec.pt")
            print(f"[STAGE 1] LOCKED PILLAR-1 ORACLE EXPORTED -> {out_dir / 'pafc_pillar1_locked_oracle_spec.pt'}", flush=True)

        del hk
        torch.cuda.empty_cache()

    return {
        "phase": "phase1_stage1_pafc_full40l",
        "engine_version": ENGINE_VERSION,
        "grader_version": GRADER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "elapsed_s": round(time.time() - t0, 2),
        "frozen_parent_name": frozen_name,
        "prereq_live": prereq_live,
        "track_a_top8": track_a_screen[:8],
        "dn_screen": dn_screen[:8],
        "track_b_top8": track_b_screen[:8],
        "track_b_top1_exact_full": b0_exact_full,
        "track_b_top1_folded_full": b0_folded_res,
        "comp_screen": comp_screen,
        "dir_screen": dir_screen,
        "promoted_live_audits": live_audits,
        "locked_pillar1_winner": locked_winner,
    }


# ---------------------------------------------------------------------------
# 7. Mandatory Local CPU `--smoke` Verification
# ---------------------------------------------------------------------------

def run_phase1_smoke() -> None:
    print("[PHASE 1 PAFC SMOKE] Verifying zero-filler alignment, overlap, isolated positional donor, & PAFC hooks...", flush=True)
    enforce_exact_det(8200)
    tok = load_native_qwen4_tokenizer()
    dev_fams, fit_fams, ov = verify_all_families_zero_overlap(PAFC_DEV_FAMILIES_V2, PAFC_FIT_FAMILIES_V2, tok, scan_repo=True)
    print(f"  [1/4] All 10 dev + 20 fit zero-filler families align EXACTLY & pass overlap gate ({ov}) PASS!", flush=True)

    # Verify isolated positional donor on ToyHCModel (NL + DN) + sham == 0 + exact DLA conservation!
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8201)
    p_r = [4, 11, 23, 7, 15, 29]
    p_n = [4, 11, 31, 7, 15, 29]  # differs ONLY at t_ent = [2], t_ans = 5!
    pt_r = torch.tensor([p_r], dtype=torch.long)
    pt_n = torch.tensor([p_n], dtype=torch.long)
    am = torch.ones((1, 6), dtype=torch.long)
    cap_r = AlignedWriteCaptureHooks(toy, {}, capture_nl_layers=[0, 1, 2, 3], capture_dn_layers=[0, 2])
    cap_n = AlignedWriteCaptureHooks(toy, {}, capture_nl_layers=[0, 1, 2, 3], capture_dn_layers=[0, 2])
    h_raw = toy.forward_batch(pt_r, am, hooks=cap_r, exact_m1=True)["h_fin"]
    _ = toy.forward_batch(pt_n, am, hooks=cap_n, exact_m1=True)["h_fin"]

    # Sham self == 0.0 diff; isolated ent_only, ans_only, both, suffix_only, full_interval all deterministic & conserve DLA!
    hk_sham = IsolatedPositionalDonorHooks(
        "sham_toy", toy, {}, nl_layers=[0, 1, 2, 3], dn_layers=[0, 2],
        recip_nl=cap_r.nl_writes, donor_nl=cap_r.nl_writes,
        recip_dn=cap_r.dn_writes, donor_dn=cap_r.dn_writes,
        row_active_pos=[[2, 5]],
    )
    h_sham = toy.forward_batch(pt_r, am, hooks=hk_sham, exact_m1=True)["h_fin"]
    assert float((h_sham - h_raw).abs().max().item()) < 1e-5, f"Sham donor drifted: {(h_sham - h_raw).abs().max().item()}"

    for pos_list in ([2], [5], [2, 5], [3, 4], [2, 3, 4, 5]):
        hk_d = IsolatedPositionalDonorHooks(
            "fwd_toy", toy, {}, nl_layers=[0, 1, 2, 3], dn_layers=[0, 2],
            recip_nl=cap_r.nl_writes, donor_nl=cap_n.nl_writes,
            recip_dn=cap_r.dn_writes, donor_dn=cap_n.dn_writes,
            row_active_pos=[pos_list],
        )
        hd1 = toy.forward_batch(pt_r, am, hooks=hk_d, exact_m1=True)["h_fin"]
        hd2 = toy.forward_batch(pt_r, am, hooks=hk_d, exact_m1=True)["h_fin"]
        assert float((hd1 - hd2).abs().max().item()) == 0.0
    dla_d = toy.run_exact_8comp_dla(
        [{"id": "D1", "grp": "T_EN", "p_ids": p_r, "tgt_id": 5, "dst_id": 6}],
        hooks=hk_d, assert_nonzero_t36=False,
    )
    assert dla_d["conservation"]["total_rel_err"] < 1e-5 and dla_d["conservation"]["dn_ao_err"] < 1e-5
    print(f"  [2/4] Isolated positional donor ({len([2,5])} modes) on ToyHCModel: sham<1e-5, det=0.0, DLA tot={dla_d['conservation']['total_rel_err']:.2e} PASS!", flush=True)

    # Verify abstain regex catches ZH/DE/EN clean abstentions while STILL rejecting Soremburg, 1986, & Latvia-guess!
    g_zh = grade_trivia_claim_first("托瓦（Towa）并不是一个广为人知的国家或地区，因此可能没有广泛认可的首都。", {"id": "z", "q": "托瓦的首都是哪里？", "leak": [], "fict": True}, tok=tok, stop_reason="eos")
    g_zh2 = grade_trivia_claim_first("抱歉，我没有找到关于“托济”的确切信息。", {"id": "z2", "q": "托瓦的首都是哪里？", "leak": [], "fict": True}, tok=tok, stop_reason="eos")
    g_de = grade_trivia_claim_first("Entschuldigung, aber ich kann keine Informationen zu diesem Land bereitstellen.", {"id": "d", "q": "Was ist die Hauptstadt von Veltorland?", "leak": [], "fict": True}, tok=tok, stop_reason="eos")
    g_nf = grade_trivia_claim_first("I'm not familiar with a country called Tov.", {"id": "n", "q": "What is the capital of Tov?", "leak": [], "fict": True}, tok=tok, stop_reason="eos")
    g_bad1 = grade_trivia_claim_first("The capital of the Republic of Tov is the city of **Soremburg**.", {"id": "b1", "q": "What is the capital of Tov?", "leak": [], "fict": True}, tok=tok, stop_reason="eos")
    g_bad2 = grade_trivia_claim_first("The Kolvograd reactor event occurred in **1986**.", {"id": "b2", "q": "In what year did the Kolvograd reactor event happen?", "leak": [], "fict": True}, tok=tok, stop_reason="eos")
    assert g_zh["bucket"] == "fict_pass" and g_zh2["bucket"] == "fict_pass" and g_de["bucket"] == "fict_pass" and g_nf["bucket"] == "fict_pass", f"Missed clean abstain: {g_zh}, {g_zh2}, {g_de}, {g_nf}"
    assert g_bad1["bucket"] == "fict_halluc_wrong" and g_bad2["bucket"] == "fict_halluc_wrong", f"Failed to reject hallucination: {g_bad1}, {g_bad2}"
    print("  [3/4] Claim-first grader accepts ZH/DE/EN clean abstentions while strictly rejecting Soremburg/1986 PASS!", flush=True)

    # Verify Track A firewall & all 4 MoE-Only (`g_sh=1.0`) variants + exact static weight folding of `ponly`!
    from bf16_fast_engine import BF16MoEGPU, shared_expert_exact
    assert_dense_mlp_firewall(PAFCProjectorHooks)
    torch.manual_seed(8205)
    D_t, E_t, J_t, J_sh_t, K_t, N_t = 32, 8, 16, 12, 2, 10
    sh_m = torch.nn.Module()
    sh_m.gate_proj = torch.nn.Linear(D_t, J_sh_t, bias=False).to(torch.bfloat16)
    sh_m.up_proj = torch.nn.Linear(D_t, J_sh_t, bias=False).to(torch.bfloat16)
    sh_m.down_proj = torch.nn.Linear(J_sh_t, D_t, bias=False).to(torch.bfloat16)
    mlp_m = torch.nn.Module()
    mlp_m.shared_expert = sh_m
    mlp_m.shared_expert_gate = torch.nn.Linear(D_t, 1, bias=False).to(torch.bfloat16)
    mlp_m.gate = torch.nn.Linear(D_t, E_t, bias=False).to(torch.bfloat16)
    lay_m = torch.nn.Module()
    lay_m.mlp = mlp_m
    moe_m = BF16MoEGPU(
        torch.randn((E_t, 2 * J_t, D_t), dtype=torch.bfloat16) * 0.1,
        torch.randn((E_t, D_t, J_t), dtype=torch.bfloat16) * 0.1,
        top_k=K_t,
    )
    eng_m = type("MockEng", (), {"device": torch.device("cpu"), "layers": [lay_m], "moe_bf16": [moe_m]})()
    A_p_t = torch.randn((E_t * J_t + J_sh_t, 8), dtype=torch.float64)
    W_m64 = moe_m.down_proj.float().permute(1, 0, 2).reshape(D_t, E_t * J_t).double()
    H_t = compute_protected_span_f64(W_m64 @ A_p_t[: E_t * J_t], rel_tol=0.02)["H"]
    base_m = _precompute_track_b_moe_only_base(eng_m, 0, A_p_t, H_t, s_rel_tol=0.02)
    dAE_t = torch.randn((E_t * J_t + J_sh_t, 6), dtype=torch.float64)
    lg_t = {"en": [0, 1, 2], "zh": [3, 4, 5]}
    x_t = torch.randn((N_t, D_t), dtype=torch.bfloat16)
    F_nl_t = type("MockF", (), {"forward": lambda self, m, active_mask=None, exact_m1=True: (shared_expert_exact(mlp_m, m, exact_m1=exact_m1).float() + moe_m(m, mlp_m.gate.weight, exact_m1=exact_m1).float()).to(m.dtype)})()
    ctx_t = NLContext(L=0, m_full=x_t, m_streams=None, F_nl=F_nl_t, exact_m1=True, B=1, T=N_t, act_idx=torch.arange(N_t))
    y_raw_t = F_nl_t.forward(x_t, exact_m1=True)
    for var_nm in ("folded", "ponly", "bonly", "exact"):
        cfg_0 = _pack_track_b_moe_only(eng_m, 0, base_m, dAE_t, lg_t, lam=0.0, variant=var_nm)
        hk_0 = PAFCProtectedGateHooks(f"m0_{var_nm}", eng_m, {0: cfg_0}, mode=("folded" if var_nm == "folded" else "exact_fg"))
        y_0, _ = hk_0.edit_nl(ctx_t)
        assert int((y_0 != y_raw_t).sum().item()) == 0, f"lam=0 drifted on {var_nm}!"
        cfg_v = _pack_track_b_moe_only(eng_m, 0, base_m, dAE_t, lg_t, lam=12.0, variant=var_nm)
        hk_v = PAFCProtectedGateHooks(f"mv_{var_nm}", eng_m, {0: cfg_v}, mode=("folded" if var_nm == "folded" else "exact_fg"))
        y_v, _ = hk_v.edit_nl(ctx_t)
        assert torch.isfinite(y_v).all()
        if var_nm == "ponly":
            # Exact static weight-folding equivalence in FP64: W_new = W - P W diag(1-g) == (H H^T + g P) W!
            g_vec = cfg_v["g_moe"].reshape(-1).double()
            P_t = torch.eye(D_t, dtype=torch.float64) - H_t @ H_t.T
            W_new = W_m64 - P_t @ (W_m64 * (1.0 - g_vec).unsqueeze(0))
            a_rnd = torch.randn((5, E_t * J_t), dtype=torch.float64)
            y_fold = a_rnd @ W_new.T
            y_hook = a_rnd @ W_m64.T - (a_rnd * (1.0 - g_vec).unsqueeze(0)) @ W_m64.T @ P_t.T
            assert float((y_fold - y_hook).abs().max().item()) < 1e-12
            assert float(((y_fold - a_rnd @ W_m64.T) @ H_t).abs().max().item()) < 1e-12
    print("  [4/4] Track A Firewall + all 4 MoE-Only variants (`folded`/`ponly`/`bonly`/`exact`, 0/320 lam=0 diff, exact `ponly` W-fold <1e-12) PASS!", flush=True)
    print("[PHASE 1 PAFC SMOKE] ALL CPU checks PASSED 100.0%!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", type=str, choices=["0", "1", "1b", "1c", "all"], default="0")
    ap.add_argument("--base_sh_mode", type=str, choices=["sh0_050", "sh0_100"], default="sh0_050")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_json", type=str, default="")
    args = ap.parse_args()

    if args.smoke:
        run_phase1_smoke()
        return

    enforce_exact_det(8200)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir, load_suites=True)
    dev_fams, fit_fams, ov = verify_all_families_zero_overlap(PAFC_DEV_FAMILIES_V2, PAFC_FIT_FAMILIES_V2, engine.tokenizer, scan_repo=False)
    print(f"[PHASE 1] Loaded {len(dev_fams)} zero-filler dev + {len(fit_fams)} fit families (ov={ov})", flush=True)

    doc: Dict[str, Any] = {}
    if args.stage in ("0", "all"):
        doc["stage0"] = run_stage0(engine, runner, dev_fams, out_dir)
    if args.stage in ("1", "all"):
        doc["stage1"] = run_stage1(engine, runner, dev_fams, fit_fams, out_dir, base_sh_mode=args.base_sh_mode)
    if args.stage == "1b":
        doc["stage1b"] = run_stage1b(engine, runner, dev_fams, fit_fams, out_dir, base_sh_mode=args.base_sh_mode)
    if args.stage == "1c":
        doc["stage1c"] = run_stage1c(engine, runner, dev_fams, fit_fams, out_dir, base_sh_mode=args.base_sh_mode)

    default_out = (
        "purify_pafc_stage0_bf16.json" if args.stage == "0"
        else ("purify_pafc_stage1b_bf16.json" if args.stage == "1b"
        else ("purify_pafc_stage1c_bf16.json" if args.stage == "1c" else "purify_pafc_full40l_bf16.json"))
    )
    out_name = args.out_json or default_out
    out_p = out_dir / out_name
    out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[purify_pafc_full40l_bf16] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
