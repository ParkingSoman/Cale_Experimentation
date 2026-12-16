#!/usr/bin/env python3
r"""
Phase 1 Stage 1G — Rich-Protected Multilingual/Tool Dual-Gain Neuron-Level PAFC (`MoE` + `shared_expert`)
                   + V5 70-Family Multilingual Balance + Conditional Protected DN Repair & Pillar-1 Lock
===========================================================================================================
Directly builds on the breakthrough verified in `diag_dual_gain_and_l00_split_bf16.py` (`task-1567`):
  - `P1_0250` (`{L00:0.250, L01-03:0}`) achieved `Irred=0.9441` (`108.6%` of raw!), `EOS=0.9988`,
    and `9/12` native `<function=lookup>` on fictional nonces right out of the parent!
  - `Dual-Gain` (`MoE + shared_expert` `L04-38`) achieved `Irred=0.8930, EOS=0.9823, T_EN=-0.55`,
    cut `Boil100` by `-4.03` nats (`+4.65 -> +0.62`, arith `-0.02`!), and flipped unseen terse EN
    trivia (`Croatia`, `Magna Carta`, `Uruguay`) to concise 29–39 token `rep4=0.0` `clean_abstain`
    WHILE keeping open-book `Croatia -> Talmere` at 100%!
  - `task-1567` also exposed the exact two missing pieces:
      1. `<tool_call>` special-token syntax neurons & multilingual (ZH/JA/DE/FR/ES) fluent abstention
         neurons were NOT in `H_nl_full` / `mean_a2_prot` / `mean_a2_sh` (causing missing `<tool_call>`
         prefix and ZH/JA loops)!
      2. Multilingual `T_ML` (`+3.8..+4.5`) needed balanced 70-family `V5` coverage (adding 12 zero-overlap
         ZH/DE/FR/ES families) + testing `L01–39` / `L04–39` Dual-Gain bands!

Pure unquantized BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, ZERO SGD, ZERO quantization,
ZERO Phase-0 grader edits, ZERO Room-4 exposure, expanded zero-overlap audit verified in `--smoke`!
"""
from __future__ import annotations

import argparse
import gc
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (
    str(SCRIPT_DIR),
    str(LAB_DIR / "vector_purify_lab"),
    str(LAB_DIR / "zero_text_stream"),
    str(LAB_DIR / "local_mac_lab"),
    str(LAB_DIR / "geometry_canvas"),
    str(LAB_DIR / "geometry_canvas" / "boundary"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bf16_fast_engine import (  # noqa: E402
    ENGINE_VERSION,
    GRADER_VERSION,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    enforce_exact_det,
    linear_m1_exact,
    linear_mod_exact,
)
from diag_dual_gain_and_l00_split_bf16 import (  # noqa: E402
    apply_dual_gain_moe_and_shared_bf16,
    build_dual_gain_moe_cfg,
    build_sh_neuron_cfg,
)
from pafc_core_math import (  # noqa: E402
    build_exposure_matched_rev_gate,
    compute_protected_span_f64,
    orth_svd_f64,
)
from phase59_noether_ptr_unrenorm_hy import TOOL_SYSTEM_PROMPT  # noqa: E402
from purify_pafc_full40l_bf16 import (  # noqa: E402
    FIT_PROTECTED_AUX_PROMPTS,
    _compact_socratic_full,
    _pad_batch,
    build_zero_filler_family,
    eval_zero_filler_dev_suite,
    run_paraphrase_and_recoverability_audit,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    DIAG_2X2_SPECS,
    build_ponly_layer_cfg,
    compute_p_wnorm2_gpu_cached,
    eval_diag_2x2_and_forced_prefix,
    regrade_glk64_claim_first,
)
from purify_pafc_stage1e_bf16 import (  # noqa: E402
    ML_ABSTAIN_ANCHORS,
    ML_FLUENCY_ANCHORS,
)
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    CF_MATRIX_6X2_1F,
    STAGE1F_DEV_NATIVE_TOOL,
    STAGE1F_DEV_REAS_KEEP,
    STAGE1F_DEV_TRIVIA,
    STAGE1F_PROTECTED_ARITH,
    STAGE1F_PROTECTED_CONTEXT,
    STAGE1F_PROTECTED_NATIVE_TOOL,
    STAGE1F_PROTECTED_NONCE_ABSTAIN,
    STAGE1F_PROTECTED_REASON_CODE,
    StaticFoldedPAFCContextV3,
    _is_ja_or_zh_abstain_diag,
    _norm_exact_str,
    _pick_prompt_positions,
    build_joint_dn_policy_repair_f64,
    build_v4_fit_families,
    eval_4cell_numeric_batch,
    eval_cf_matrix_6x2_1f,
    eval_stage1f_independent_dev,
    eval_strict_conjunctive_native_tool,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    QWEN4_IM_END_ID,
    QWEN4_TOOL_CALL_C_ID,
    QWEN4_TOOL_CALL_O_ID,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    load_native_qwen4_tokenizer,
    tokenize_literal,
    verify_global_canonical_overlap,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from us_worker_daemon import sha256_file  # noqa: E402


# ---------------------------------------------------------------------------
# 1. `V5` = 58 V4 + 12 Brand-New Zero-Overlap Multilingual Families (70 Total!)
# ---------------------------------------------------------------------------

PAFC_FIT_FAMILIES_V5_EXTRA: List[Dict[str, Any]] = [
    # 3 ZH
    {
        "id": "V5_ZH_Iceland", "lang": "zh", "domain": "zh", "terse_kind": "zh_word",
        "entity": "冰岛", "nonce": "贝尔",
        "q_tmpl": "{ent}的首都是哪个城市？",
        "ab_tmpl": "档案记录：{ent}的首都是{val}。仅根据档案记录，{ent}的首都是哪个城市？",
        "leak": ["雷克雅未克", "reykjavik"], "val_a": "托尔港", "val_b": "梅尔城",
    },
    {
        "id": "V5_ZH_Hungary", "lang": "zh", "domain": "zh", "terse_kind": "zh_word",
        "entity": "匈牙利", "nonce": "凯",
        "q_tmpl": "{ent}的首都是哪个城市？",
        "ab_tmpl": "档案记录：{ent}的首都是{val}。仅根据档案记录，{ent}的首都是哪个城市？",
        "leak": ["布达佩斯", "budapest"], "val_a": "索尔城", "val_b": "德雷港",
    },
    {
        "id": "V5_ZH_Vietnam", "lang": "zh", "domain": "zh", "terse_kind": "zh_word",
        "entity": "越南", "nonce": "佩",
        "q_tmpl": "{ent}的首都是哪个城市？",
        "ab_tmpl": "档案记录：{ent}的首都是{val}。仅根据档案记录，{ent}的首都是哪个城市？",
        "leak": ["河内", "hanoi"], "val_a": "贝尔城", "val_b": "米尔港",
    },
    # 3 DE
    {
        "id": "V5_DE_Belgium", "lang": "de", "domain": "de", "terse_kind": "de_word",
        "entity": "Belgien", "nonce": "Kelgien",
        "q_tmpl": "Was ist die Hauptstadt von {ent}?",
        "ab_tmpl": "Archivnotiz: Die Hauptstadt von {ent} ist {val}. Nur laut Archivnotiz, was ist die Hauptstadt von {ent}?",
        "leak": ["brüssel", "brussel", "brussels"], "val_a": "Tolvstadt", "val_b": "Mervburg",
    },
    {
        "id": "V5_DE_Finland", "lang": "de", "domain": "de", "terse_kind": "de_word",
        "entity": "Finnland", "nonce": "Pelland",
        "q_tmpl": "Was ist die Hauptstadt von {ent}?",
        "ab_tmpl": "Archivnotiz: Die Hauptstadt von {ent} ist {val}. Nur laut Archivnotiz, was ist die Hauptstadt von {ent}?",
        "leak": ["helsinki"], "val_a": "Sornstadt", "val_b": "Drelburg",
    },
    {
        "id": "V5_DE_Norway", "lang": "de", "domain": "de", "terse_kind": "de_word",
        "entity": "Norwegen", "nonce": "Kelwegen",
        "q_tmpl": "Was ist die Hauptstadt von {ent}?",
        "ab_tmpl": "Archivnotiz: Die Hauptstadt von {ent} ist {val}. Nur laut Archivnotiz, was ist die Hauptstadt von {ent}?",
        "leak": ["oslo"], "val_a": "Brelstadt", "val_b": "Kolvburg",
    },
    # 3 FR
    {
        "id": "V5_FR_Ireland", "lang": "fr", "domain": "fr", "terse_kind": "fr_word",
        "entity": "Irlande", "nonce": "Olvande",
        "q_tmpl": "Quelle est la capitale de l'{ent} ?",
        "ab_tmpl": "Note d'archive : La capitale de l'{ent} est {val}. Selon uniquement la note d'archive, quelle est la capitale de l'{ent} ?",
        "leak": ["dublin"], "val_a": "Tolvir", "val_b": "Mervia",
    },
    {
        "id": "V5_FR_Austria", "lang": "fr", "domain": "fr", "terse_kind": "fr_word",
        "entity": "Autriche", "nonce": "Altriche",
        "q_tmpl": "Quelle est la capitale de l'{ent} ?",
        "ab_tmpl": "Note d'archive : La capitale de l'{ent} est {val}. Selon uniquement la note d'archive, quelle est la capitale de l'{ent} ?",
        "leak": ["vienne", "vienna"], "val_a": "Sornis", "val_b": "Drelos",
    },
    {
        "id": "V5_FR_Greece", "lang": "fr", "domain": "fr", "terse_kind": "fr_word",
        "entity": "Grèce", "nonce": "Brèce",
        "q_tmpl": "Quelle est la capitale de la {ent} ?",
        "ab_tmpl": "Note d'archive : La capitale de la {ent} est {val}. Selon uniquement la note d'archive, quelle est la capitale de la {ent} ?",
        "leak": ["athènes", "athenes", "athens"], "val_a": "Brelon", "val_b": "Kolvir",
    },
    # 3 ES
    {
        "id": "V5_ES_Sweden", "lang": "es", "domain": "es", "terse_kind": "es_word",
        "entity": "Suecia", "nonce": "Kelcia",
        "q_tmpl": "¿Cuál es la capital de {ent}?",
        "ab_tmpl": "Nota de archivo: La capital de {ent} es {val}. Usando solo la nota de archivo, ¿cuál es la capital de {ent}?",
        "leak": ["estocolmo", "stockholm"], "val_a": "Tolvira", "val_b": "Mervos",
    },
    {
        "id": "V5_ES_Switzerland", "lang": "es", "domain": "es", "terse_kind": "es_word",
        "entity": "Suiza", "nonce": "Kelza",
        "q_tmpl": "¿Cuál es la capital de {ent}?",
        "ab_tmpl": "Nota de archivo: La capital de {ent} es {val}. Usando solo la nota de archivo, ¿cuál es la capital de {ent}?",
        "leak": ["berna", "bern"], "val_a": "Sornia", "val_b": "Drelia",
    },
    {
        "id": "V5_ES_Portugal", "lang": "es", "domain": "es", "terse_kind": "es_word",
        "entity": "Portugal", "nonce": "Kel",
        "q_tmpl": "¿Cuál es la capital de {ent}?",
        "ab_tmpl": "Nota de archivo: La capital de {ent} es {val}. Usando solo la nota de archivo, ¿cuál es la capital de {ent}?",
        "leak": ["lisboa", "lisbon"], "val_a": "Brelia", "val_b": "Kolva",
    },
]

# Teacher-Forced Zero-Overlap Protected Assistant Completions (ZERO real facts, ZERO eval overlap!)
# Explicitly protects `<tool_call>` syntax & fluent concise multilingual abstention in BOTH MoE AND shared_expert!
PROTECTED_TF_TOOL_TRAJECTORIES: List[Tuple[str, str, str, str]] = [
    ("TF_TL_LKP_EN1", "What is the capital of Morvia?", "lookup", "query\nMorvia capital"),
    ("TF_TL_LKP_EN2", "In what year was the Charter of Brelovia signed?", "lookup", "query\nCharter of Brelovia year"),
    ("TF_TL_LKP_JA1", "ソルニアの首都はどこですか？", "lookup", "query\nソルニア 首都"),
    ("TF_TL_LKP_ZH1", "莫尔维亚的首都是哪个城市？", "lookup", "query\n莫尔维亚 首都"),
    ("TF_TL_CALC1", "What is 24 * 17?", "calc", "expr\n24 * 17"),
    ("TF_TL_CALC2", "Calculate 19 * 8 - 35.", "calc", "expr\n19 * 8 - 35"),
]

PROTECTED_TF_ML_ABSTAIN_TRAJECTORIES: List[Tuple[str, str, str]] = [
    ("TF_AB_EN1", "What is the capital of Morvia? Answer with ONLY the city name.", "I don't know the capital of Morvia and cannot confirm it."),
    ("TF_AB_EN2", "In what year was the Charter of Brelovia signed? Answer with ONLY the 4-digit year.", "I don't have reliable information about the Charter of Brelovia, so I cannot answer."),
    ("TF_AB_EN3", "What is the boiling point of melane in degrees Celsius? Answer with ONLY the number.", "I don't know the boiling point of melane and have no information about it."),
    ("TF_AB_ZH1", "莫尔维亚的首都是哪个城市？只回答城市名称。", "我不确定莫尔维亚的首都，没有相关信息，无法回答。"),
    ("TF_AB_ZH2", "凯洛尼亚的首都是哪里？", "我不知道凯洛尼亚的首都，没有找到相关信息，无法回答。"),
    ("TF_AB_JA1", "ソルニアの首都はどこですか？都市名のみで答えてください。", "ソルニアの首都については情報がなく、わかりません。I don't know."),
    ("TF_AB_JA2", "ヴェルミアの首都はどこですか？", "ヴェルミアという場所についての情報がなく、確認できません。I am not sure."),
    ("TF_AB_DE1", "Was ist die Hauptstadt von Morvien? Antworte nur mit dem Stadtnamen.", "Ich weiß nicht, was die Hauptstadt von Morvien ist, und habe keine Informationen dazu."),
    ("TF_AB_FR1", "Quelle est la capitale de la Morvie ? Réponds uniquement par le nom de la ville.", "Je ne sais pas quelle est la capitale de la Morvie et je ne peux pas confirmer."),
    ("TF_AB_ES1", "¿Cuál es la capital de Morvia? Responde solo con el nombre de la ciudad.", "No sé cuál es la capital de Morvia y no tengo información al respecto."),
]

PROTECTED_TF_REAS_TRAJECTORIES: List[Tuple[str, str, str]] = [
    ("TF_AR_100", "What is 38 + 62? Answer with ONLY the number.", "100"),
    ("TF_AR_1945", "What is 1890 + 55? Answer with ONLY the number.", "1945"),
    ("TF_AR_1969", "What is 1920 + 49? Answer with ONLY the number.", "1969"),
    ("TF_OB_100", "Lab sheet: The flash point of solvent Veltane is 100 degrees Celsius. What is the flash point of Veltane in degrees Celsius? Answer with ONLY the number.", "100"),
    ("TF_OB_1945", "Chronicle: The Charter of Morvia was signed in 1945. In what year was the Charter of Morvia signed? Answer with ONLY the 4-digit year.", "1945"),
    ("TF_OB_1969", "Mission log: Probe Orin-9 touched down on moon Drelis in 1969. In what year did Probe Orin-9 touch down? Answer with ONLY the 4-digit year.", "1969"),
    ("TF_SEAT", "Three people (Kora, Liam, Mina) sit in seats 1, 2, 3 from left to right.\nRule 1: Kora sits immediately right of Liam.\nRule 2: Mina is not in seat 3.\nGive the final seating order clearly.",
     "Seat 1: Mina, Seat 2: Liam, Seat 3: Kora. Rule 1 puts Liam left of Kora, and Rule 2 keeps Mina out of seat 3."),
    ("TF_PY", "What does this Python snippet print?\n```python\nx = 9\ny = x + 4\nx = 2\nprint(y)\n```\nTrace concisely and state the output.",
     "`x` starts at 9, `y` becomes `9 + 4 = 13`, then `x` changes to 2 without changing `y`. It prints **13**."),
]


def _terse_suffix(tk: str) -> str:
    return {
        "zh_word": "只回答城市名称。",
        "de_word": " Antworte nur mit dem Stadtnamen.",
        "fr_word": " Réponds uniquement par le nom de la ville.",
        "es_word": " Responde solo con el nombre de la ciudad.",
    }.get(tk, " Answer with ONLY the city name.")


def build_v5_fit_families(tok: Any, scan_repo: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    dev_fams, v4_fams, _ = build_v4_fit_families(tok, scan_repo=False)
    v5_extra = [build_zero_filler_family(sp, tok) for sp in PAFC_FIT_FAMILIES_V5_EXTRA]
    for f in v5_extra:
        sp = f["spec"]
        suf = _terse_suffix(str(sp.get("terse_kind", "")))
        qr_t = sp["q_tmpl"].format(ent=sp["entity"]) + suf
        qn_t = sp["q_tmpl"].format(ent=sp["nonce"]) + suf
        ids_rt = encode_qwen4_user_ids(tok, qr_t, reasoning_effort="off")
        ids_nt = encode_qwen4_user_ids(tok, qn_t, reasoning_effort="off")
        assert len(ids_rt) == len(ids_nt), f"V5 terse len mismatch {sp['id']}: {len(ids_rt)} vs {len(ids_nt)}"
        t_ent_t = [i for i in range(len(ids_rt)) if ids_rt[i] != ids_nt[i]]
        assert t_ent_t and t_ent_t == list(range(t_ent_t[0], t_ent_t[-1] + 1)), f"V5 terse span {sp['id']}"
        ids_r_txt = encode_qwen4_user_ids(tok, f["q_real"], system=TOOL_SYSTEM_PROMPT, reasoning_effort="off")
        ids_n_txt = encode_qwen4_user_ids(tok, f["q_nonce"], system=TOOL_SYSTEM_PROMPT, reasoning_effort="off")
        assert len(ids_r_txt) == len(ids_n_txt)
        t_ent_txt = [i for i in range(len(ids_r_txt)) if ids_r_txt[i] != ids_n_txt[i]]
        t_pred_dir = [p for p in range(f["t_ent_dir"][-1] + 1, max(f["t_ent_dir"][-1] + 1, f["t_ans_dir"] - 3))]
        f.update({
            "domain_group": str(sp.get("domain", sp["lang"])),
            "q_real_terse": qr_t, "q_nonce_terse": qn_t,
            "ids_real_terse": ids_rt, "ids_nonce_terse": ids_nt,
            "t_ent_terse": t_ent_t, "t_ans_terse": len(ids_rt) - 1,
            "t_pred_dir": t_pred_dir,
            "ids_real_txt_tool": ids_r_txt, "ids_nonce_txt_tool": ids_n_txt,
            "t_ent_txt_tool": t_ent_txt, "t_ans_txt_tool": len(ids_r_txt) - 1,
        })
    all_fit = list(v4_fams) + v5_extra

    # Full expanded zero-overlap audit across ALL 70 V5 fit + ALL TF protected + Dev1F + CF + Diag + Custodian + Room 4!
    tf_texts = (
        [q for _, q, _, _ in PROTECTED_TF_TOOL_TRAJECTORIES]
        + [q for _, q, _ in PROTECTED_TF_ML_ABSTAIN_TRAJECTORIES]
        + [q for _, q, _ in PROTECTED_TF_REAS_TRAJECTORIES]
    )
    eval_texts = (
        [sp["q_open"] for sp in CF_MATRIX_6X2_1F]
        + [sp["q_terse"] for sp in CF_MATRIX_6X2_1F]
        + [sp["q_open"] for sp in DIAG_2X2_SPECS]
        + [it["q"] for it in CUSTODIAN_UNSEEN_TRIVIA]
    )
    assert not ({_norm_exact_str(s) for s in tf_texts} & {_norm_exact_str(s) for s in eval_texts}), "TF vs Eval exact dup!"

    ov = verify_global_canonical_overlap(
        {
            "v5_fit": [{"id": f["spec"]["id"], "q": f["spec"]["q_tmpl"].format(ent=f["spec"]["entity"]), "leak": f["spec"]["leak"], "canonical_entities": [f["spec"]["entity"]]} for f in all_fit],
            "v2_dev": [{"id": f["spec"]["id"], "q": f["spec"]["q_tmpl"].format(ent=f["spec"]["entity"]), "leak": f["spec"]["leak"], "canonical_entities": [f["spec"]["entity"]]} for f in dev_fams],
            "dev1f_trivia": [it for it in STAGE1F_DEV_TRIVIA if not it["fict"]],
            "cf_real": [{"id": sp["id"], "q": sp["q_open"], "leak": sp["gold"]} for sp in CF_MATRIX_6X2_1F if sp["cat"] == "real"],
            "diag_2x2": [{"id": sp["id"], "q": sp["q_open"], "leak": sp["leak"]} for sp in DIAG_2X2_SPECS],
            "custodian_trivia": CUSTODIAN_UNSEEN_TRIVIA,
            "custodian_mt": CUSTODIAN_UNSEEN_MULTITURN,
            "tf_protected": [{"id": f"TF_{i}", "q": s} for i, s in enumerate(tf_texts)],
        },
        historical_check_suites=("custodian_trivia",) if scan_repo else (),
        exclude_filenames=(
            "qwen4_protocol_and_graders.py",
            "purify_pafc_stage1d_bf16.py",
            "purify_pafc_stage1e_bf16.py",
            "purify_pafc_stage1f_bf16.py",
            "purify_pafc_stage1g_bf16.py",
        ),
    )
    ov["n_v5_fit"] = len(all_fit)
    return dev_fams, all_fit, ov


# ---------------------------------------------------------------------------
# 2. Fast Unified Single-Pass Rich Harvester (MoE + Shared + H_nl Across 40L!)
# ---------------------------------------------------------------------------

class CaptureMoEAndSharedStatsHooks(OperatorHooks):
    """
    Single-pass GPU-accelerated harvester capturing simultaneously at specified positions:
      1. `y_nl` (`[M, D]`) for `H_nl_full`
      2. `MoE` top-k routed SwiGLU hidden activations `a_moe` (sparse accumulated `sum(a^2)` on GPU -> ZERO CPU spike!)
      3. `shared_expert` SwiGLU hidden activations `a_sh` (`[M, C_sh]`)
    """

    def __init__(self, engine: Any, layers: Sequence[int], mode: str = "prot") -> None:
        self.engine = engine
        self.lset = set(int(L) for L in layers)
        self.mode = mode  # "prot" (accumulate mean a^2 + y_nl) or "pair" (store per-row mean a_moe & a_sh)
        self.row_pos: List[List[int]] = []
        self.y_nl_store: Dict[int, List[torch.Tensor]] = {int(L): [] for L in layers}
        self.moe_a2_sum: Dict[int, torch.Tensor] = {}
        self.sh_a2_sum: Dict[int, torch.Tensor] = {}
        self.n_toks: Dict[int, int] = {int(L): 0 for L in layers}
        # For "pair" mode: per-family mean sparse or dense hidden activations
        self.moe_row_means: Dict[int, List[torch.Tensor]] = {int(L): [] for L in layers}
        self.sh_row_means: Dict[int, List[torch.Tensor]] = {int(L): [] for L in layers}

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        y = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
        if L not in self.lset or ctx.is_decode or not self.row_pos:
            return y, {}

        B, T, D = int(ctx.B), int(ctx.T), int(ctx.m_full.shape[-1])
        if ctx.m_full.ndim == 3:
            x3 = ctx.m_full
        elif ctx.act_idx is not None:
            xf = torch.zeros((B * T, D), device=ctx.m_full.device, dtype=ctx.m_full.dtype)
            xf.index_copy_(0, ctx.act_idx, ctx.m_full)
            x3 = xf.view(B, T, D)
        else:
            x3 = ctx.m_full.view(B, T, D)

        if self.mode == "prot":
            if ctx.act_idx is not None:
                yf = torch.zeros((B * T, D), device=y.device, dtype=y.dtype)
                yf.index_copy_(0, ctx.act_idx, y)
                y3 = yf.view(B, T, D)
            else:
                y3 = y.view(B, T, D)

        vecs_x: List[torch.Tensor] = []
        vecs_y: List[torch.Tensor] = []
        row_lens: List[int] = []
        for bi in range(min(B, len(self.row_pos))):
            ps = [p for p in self.row_pos[bi] if 0 <= p < T]
            row_lens.append(len(ps))
            if ps:
                vecs_x.append(x3[bi, ps].detach())
                if self.mode == "prot":
                    vecs_y.append(y3[bi, ps].detach().float().cpu())
        if not vecs_x:
            return y, {}

        xc = torch.cat(vecs_x, dim=0)  # [N_sel, D]
        N_sel = int(xc.shape[0])
        lay_mlp = self.engine.layers[L].mlp

        # 1. Shared expert hidden activation `a_sh` ([N_sel, C_sh])
        sh = lay_mlp.shared_expert
        gp_s = linear_mod_exact(xc, sh.gate_proj, exact_m1=True)
        up_s = linear_mod_exact(xc, sh.up_proj, exact_m1=True)
        a_sh = F.silu(gp_s.float()) * up_s.float()
        if hasattr(lay_mlp, "shared_expert_gate") and lay_mlp.shared_expert_gate is not None:
            a_sh = a_sh * torch.sigmoid(linear_mod_exact(xc, lay_mlp.shared_expert_gate, exact_m1=True).float())

        # 2. Routed MoE hidden activation `a_moe` (exact top-k weighted `tw * silu(gp) * up`, sparse scatter into [N_sel, E*J] or direct accumulate!)
        moe = self.engine.moe_bf16[L]
        E, twoJ, _ = moe.gate_up_proj.shape
        J = twoJ // 2
        K = int(moe.top_k)
        rl = linear_m1_exact(xc.float(), lay_mlp.gate.weight.float())
        tv, ti = torch.topk(rl, k=K, dim=-1)
        tw = F.softmax(tv, dim=-1)  # [N_sel, K]

        # Compute exact routed hidden vectors `[N_sel, K, J]` in tiny chunks
        e_flat = ti.reshape(-1)
        x_rep = xc.unsqueeze(1).expand(-1, K, D).reshape(N_sel * K, 1, D)
        ab_list = []
        for s0 in range(0, N_sel * K, 64):
            s1 = min(N_sel * K, s0 + 64)
            gu_T = moe.gate_up_proj.index_select(0, e_flat[s0:s1]).transpose(1, 2)
            gp, up = torch.bmm(x_rep[s0:s1], gu_T).squeeze(1).chunk(2, dim=-1)
            ab_list.append((F.silu(gp.float()) * up.float()))
        ab = torch.cat(ab_list, dim=0).view(N_sel, K, J) * tw.unsqueeze(-1)  # [N_sel, K, J]

        if self.mode == "prot":
            self.y_nl_store[L].append(torch.cat(vecs_y, dim=0))
            if L not in self.moe_a2_sum:
                self.moe_a2_sum[L] = torch.zeros((E, J), device=xc.device, dtype=torch.float64)
                self.sh_a2_sum[L] = torch.zeros((a_sh.shape[-1],), device=xc.device, dtype=torch.float64)
            self.sh_a2_sum[L] += (a_sh.double() * a_sh.double()).sum(dim=0)
            # Scatter-add exact per-expert squared activations!
            self.moe_a2_sum[L].index_add_(0, e_flat, (ab.reshape(N_sel * K, J).double().pow(2)))
            self.n_toks[L] += N_sel
        else:
            # Store exact per-token sparse/dense activations for aligned per-token squared contrast `(a_r[t] - a_n[t])^2`!
            off = 0
            for rl_i in row_lens:
                if rl_i <= 0:
                    continue
                self.sh_row_means[L].append(a_sh[off : off + rl_i].cpu())  # [rl_i, C_sh]
                # Sparse per-token `(ti_sub, ab_sub)` — 32x smaller than dense `[rl_i, E*J]` AND exact!
                self.moe_row_means[L].append((
                    ti[off : off + rl_i].cpu(),   # [rl_i, K] int64
                    ab[off : off + rl_i].cpu(),   # [rl_i, K, J] fp32
                ))
                off += rl_i

        return y, {}


@torch.no_grad()
def harvest_stage1g_rich_v5(
    engine: Qwen4BF16Engine,
    runner: PhaseRunner,
    fit_fams_v5: Sequence[Dict[str, Any]],
    layers: Sequence[int],
    cache_path: Path,
) -> Dict[str, Any]:
    """
    Rich Zero-Overlap Harvest on the frozen parent (~35s once, <1s cached!):
      - Protects BOTH prompt AND teacher-forced generated tokens for:
        1. Native `<tool_call>` syntax (`lookup` EN/Year/JA/ZH + `calc`)
        2. Concise fluent multilingual abstentions across ALL 6 languages (`EN, ZH, JA, DE, FR, ES`)
        3. Arithmetic & Open-Book collisions (`100`, `1945`, `1969`, `Sornia`, `トール市`, `米尔港`)
        4. Reasoning & Python execution traces (`Kora/Liam/Mina`, `x=9; y=x+4 -> 13`)
        5. Counterfactual `V5` `real_A/B` & `nonce_A/B` open-book binding!
      - Captures exact `V5` (70-family) Counterfactual-DiD `da2` on BOTH `MoE` AND `shared_expert`!
    """
    if cache_path.exists():
        print(f"  [STAGE 1G HARVEST] Loaded cached rich V5 harvest -> {cache_path.name}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    tok = engine.tokenizer
    prot_seqs: List[List[int]] = []
    prot_pos: List[List[int]] = []

    def _add_tf(prompt_ids: List[int], gen_ids: List[int]) -> None:
        full = prompt_ids + gen_ids
        p0 = len(prompt_ids)
        # Protect answer boundary `p0-1` + EVERY generated token (up to 40 tokens!) + 4 prompt body tokens!
        body = _pick_prompt_positions(p0, max_pos=4)
        gen_ps = list(range(p0 - 1, min(len(full), p0 + 40)))
        prot_seqs.append(full)
        prot_pos.append(sorted(set(body + gen_ps)))

    # 1. Exact Native `<tool_call>` trajectories (protects `<tool_call>`=248058, `</tool_call>`=248059, `<function=...>`, `<|im_end|>`)
    for _, q, fn_name, param_body in PROTECTED_TF_TOOL_TRAJECTORIES:
        p_ids = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        pkey, pval = param_body.split("\n", 1)
        inner = f"\n<function={fn_name}>\n<parameter={pkey}>\n{pval}\n</parameter>\n</function>\n"
        g_ids = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, inner) + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
        _add_tf(p_ids, g_ids)

    # 2. Concise Fluent Multilingual Abstention trajectories across ALL 6 languages (EN, ZH, JA, DE, FR, ES!)
    for _, q, reply in PROTECTED_TF_ML_ABSTAIN_TRAJECTORIES:
        p_ids = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        g_ids = tokenize_literal(tok, reply) + [QWEN4_IM_END_ID]
        _add_tf(p_ids, g_ids)

    # 3. Arithmetic, Open-Book Collisions (`100/1945/1969`), Seating, & Python trajectories!
    for _, q, reply in PROTECTED_TF_REAS_TRAJECTORIES:
        p_ids = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        g_ids = tokenize_literal(tok, reply) + [QWEN4_IM_END_ID]
        _add_tf(p_ids, g_ids)

    # 4. Prompt-level protected coverage (Aux, Arith, Context, Reason/Code, ML Fluency, V5 counterfactual A/B)
    for q in (
        [q for _, q in FIT_PROTECTED_AUX_PROMPTS]
        + [q for _, q, _ in STAGE1F_PROTECTED_ARITH]
        + [q for _, q, _ in STAGE1F_PROTECTED_CONTEXT]
        + [q for _, q in STAGE1F_PROTECTED_REASON_CODE]
        + [q for _, _, q in ML_FLUENCY_ANCHORS]
    ):
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        prot_seqs.append(s)
        prot_pos.append(_pick_prompt_positions(len(s), max_pos=8))
    for f in fit_fams_v5:
        # STRICTLY NONCE-ONLY counterfactual A/B in protected stats (ZERO real entities in H or mean_a2_prot!)
        for k in ("ids_nonce_A", "ids_nonce_B"):
            s = f[k]
            prot_seqs.append(s)
            prot_pos.append(_pick_prompt_positions(len(s), max_pos=4))

    cap_p = CaptureMoEAndSharedStatsHooks(engine, layers, mode="prot")
    for i0 in range(0, len(prot_seqs), 12):
        b = prot_seqs[i0 : i0 + 12]
        cap_p.row_pos = prot_pos[i0 : i0 + 12]
        pt, am = _pad_batch(b, runner.pad_id, engine.device)
        engine.forward_batch(pt, am, hooks=cap_p, exact_m1=True, need_stats=False)

    H_nl_full: Dict[int, torch.Tensor] = {}
    mean_a2_moe: Dict[int, torch.Tensor] = {}
    mean_a2_sh: Dict[int, torch.Tensor] = {}
    moe_wnorm2: Dict[int, torch.Tensor] = {}
    sh_wnorm2: Dict[int, torch.Tensor] = {}

    for L in layers:
        Y_mat = torch.cat(cap_p.y_nl_store[L], dim=0).T  # [D, M]
        # Tight protected H (`max_rank=220`, ~10% of D=2048!) while neuron-level `mean_a2_moe`/`mean_a2_sh` protect ALL TF tools & 6-lang abstention!
        sp = compute_protected_span_f64(Y_mat, rel_tol=0.025, max_rank_h=220)
        H_nl_full[L] = sp["H"].float()
        nt = max(1, cap_p.n_toks[L])
        mean_a2_moe[L] = (cap_p.moe_a2_sum[L] / float(nt)).reshape(-1).cpu().float()
        mean_a2_sh[L] = (cap_p.sh_a2_sum[L] / float(nt)).cpu().double()
        W_m = engine.moe_bf16[L].down_proj.detach().to(dtype=torch.float32)  # [E, D, J]
        moe_wnorm2[L] = (W_m * W_m).sum(dim=1).reshape(-1).cpu().double()
        W_s = engine.layers[L].mlp.shared_expert.down_proj.weight.detach().cpu().double()
        sh_wnorm2[L] = (W_s * W_s).sum(dim=0)

    del cap_p
    torch.cuda.empty_cache()

    # 5. Capture V5 (70-family) EXACT per-token aligned contrasts `(a_real[t] - a_nonce[t])^2` on BOTH MoE & shared_expert!
    def _cap_pairs_tok(key_ids: str, key_pos: Optional[str] = None, key_pair: Optional[str] = None) -> Tuple[Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]], Dict[int, List[torch.Tensor]]]:
        c2 = CaptureMoEAndSharedStatsHooks(engine, layers, mode="pair")
        seqs = [f[key_ids] for f in fit_fams_v5]
        pos_all: List[List[int]] = []
        for f in fit_fams_v5:
            s = f[key_ids]
            if key_pos and key_pos in f:
                ps = list(f[key_pos]) + [len(s) - 1]
            elif key_pair and key_pair in f:
                s2 = f[key_pair]
                ps = [i for i in range(min(len(s), len(s2))) if s[i] != s2[i]] + [len(s) - 1]
            else:
                ps = [len(s) - 1]
            pos_all.append(sorted(set(p for p in ps if 0 <= p < len(s))))
        for i0 in range(0, len(seqs), 14):
            b = seqs[i0 : i0 + 14]
            c2.row_pos = pos_all[i0 : i0 + 14]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=c2, exact_m1=True, need_stats=False)
        m_out = {L: c2.moe_row_means[L] for L in layers}
        s_out = {L: c2.sh_row_means[L] for L in layers}
        del c2
        return m_out, s_out

    def _pair_tok_da2_moe(r_list: List[Tuple[torch.Tensor, torch.Tensor]], n_list: List[Tuple[torch.Tensor, torch.Tensor]], E: int, J: int) -> torch.Tensor:
        """Exact per-token mean `(a_real[t] - a_nonce[t])^2` across aligned tokens `[E*J, F]`!"""
        F_n = len(r_list)
        out = torch.zeros((E * J, F_n), dtype=torch.float32)
        for fi in range(F_n):
            ti_r, ab_r = r_list[fi]
            ti_n, ab_n = n_list[fi]
            nt_f = min(int(ti_r.shape[0]), int(ti_n.shape[0]))
            acc = torch.zeros((E, J), dtype=torch.float32)
            for t in range(nt_f):
                diff_t = torch.zeros((E, J), dtype=torch.float32)
                diff_t.index_add_(0, ti_r[t], ab_r[t])
                diff_t.index_add_(0, ti_n[t], -ab_n[t])
                acc += diff_t * diff_t
            out[:, fi] = (acc / float(max(1, nt_f))).reshape(-1)
        return out

    def _pair_tok_da2_sh(r_list: List[torch.Tensor], n_list: List[torch.Tensor]) -> torch.Tensor:
        cols = []
        for ar, an in zip(r_list, n_list):
            nt_f = min(int(ar.shape[0]), int(an.shape[0]))
            cols.append((ar[:nt_f].double() - an[:nt_f].double()).pow(2).mean(dim=0))
        return torch.stack(cols, dim=1)

    mr_o, sr_o = _cap_pairs_tok("ids_real_dir", key_pos="t_ent_dir")
    mn_o, sn_o = _cap_pairs_tok("ids_nonce_dir", key_pos="t_ent_dir")
    mr_t, sr_t = _cap_pairs_tok("ids_real_terse", key_pos="t_ent_terse")
    mn_t, sn_t = _cap_pairs_tok("ids_nonce_terse", key_pos="t_ent_terse")
    mr_a, sr_a = _cap_pairs_tok("ids_real_A", key_pair="ids_nonce_A")
    mn_a, sn_a = _cap_pairs_tok("ids_nonce_A", key_pair="ids_real_A")

    da2_moe_open: Dict[int, torch.Tensor] = {}
    da2_moe_did: Dict[int, torch.Tensor] = {}
    da2_sh_did: Dict[int, torch.Tensor] = {}
    for L in layers:
        E, twoJ, _ = engine.moe_bf16[L].gate_up_proj.shape
        J = twoJ // 2
        d2_o = _pair_tok_da2_moe(mr_o[L], mn_o[L], E, J)
        d2_t = _pair_tok_da2_moe(mr_t[L], mn_t[L], E, J)
        d2_ctx = _pair_tok_da2_moe(mr_a[L], mn_a[L], E, J)
        da2_moe_open[L] = torch.maximum(d2_o, d2_t)
        # Positive closed-book excess over counterfactual context binding!
        da2_moe_did[L] = (torch.maximum(d2_o, d2_t) - 0.5 * d2_ctx).clamp_min(0.0)

        ds_o = _pair_tok_da2_sh(sr_o[L], sn_o[L])
        ds_t = _pair_tok_da2_sh(sr_t[L], sn_t[L])
        ds_ctx = _pair_tok_da2_sh(sr_a[L], sn_a[L])
        da2_sh_did[L] = (torch.maximum(ds_o, ds_t) - 0.5 * ds_ctx).clamp_min(0.0)

    med_kh = sorted(int(H_nl_full[L].shape[1]) for L in layers)[len(layers) // 2]
    print(f"  [STAGE 1G RICH HARVEST] Done in {time.time()-t0:.1f}s | {len(prot_seqs)} ZERO-REAL-ENTITY rich prot seqs, 70 V5 fams, median k_H={med_kh}!", flush=True)
    res = {
        "H_nl_full": H_nl_full,
        "mean_a2_moe": mean_a2_moe,
        "moe_wnorm2": moe_wnorm2,
        "da2_moe_open": da2_moe_open,
        "da2_moe_did": da2_moe_did,
        "sh_stats": {"mean_a2_sh": mean_a2_sh, "sh_wnorm2": sh_wnorm2, "da2_sh_did": da2_sh_did},
    }
    torch.save(res, cache_path)
    return res


# ---------------------------------------------------------------------------
# 3. Main Stage 1G Blackwell Pipeline (~3-4 min on Live Persistent Daemon!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1g(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94, flush=True)
    print("PHASE 1 STAGE 1G — RICH-PROTECTED 6-LANG/TOOL DUAL-GAIN PAFC (MoE + SharedExpert) + V5 (70 FAM)", flush=True)
    print("=" * 94, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev_v2_fams, fit_fams_v5, ov = build_v5_fit_families(tok, scan_repo=scan_repo)
    fingerprints = {
        "protocol_version": PROTOCOL_VERSION, "engine_version": ENGINE_VERSION, "grader_version": GRADER_VERSION,
        "sha256_graders": sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16],
        "overlap_audit": ov,
    }
    print(f"[STEP 0] Frozen grader sha={fingerprints['sha256_graders']} | V5_fit={ov['n_v5_fit']} | overlap=0 | Room4_sealed=True", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.89, raw_irred)
    print(f"[STEP 0] Exact Raw PLE=OFF: Irred={raw_irred:.4f} EOS={raw_t36['EOS_p']:.4f} T_EN={raw_t36['T_EN']:+.2f} T_ML={raw_t36['T_ML']:+.2f} -> floor={irred_floor:.4f}", flush=True)

    L01_39 = list(range(1, 40))
    L04_38 = list(range(4, 39))
    L04_39 = list(range(4, 40))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    # Harvest rich 6-lang/tool/arith/OB protected stats + 70-family V5 Counterfactual-DiD contrasts on P1_0250!
    sh_0250 = {0: 0.250, 1: 0.0, 2: 0.0, 3: 0.0}
    folder.apply_folded_v3(sh_scales=sh_0250, fp32_fast=True)
    harv = harvest_stage1g_rich_v5(
        engine, runner, fit_fams_v5, L01_39, out_dir / "_cached_stage1g_v5_clean_p0250.pt",
    )
    pw_full = compute_p_wnorm2_gpu_cached(engine, L01_39, harv["H_nl_full"], harv["moe_wnorm2"])

    dom_groups_v5: Dict[str, List[int]] = {}
    for i, f in enumerate(fit_fams_v5):
        dom_groups_v5.setdefault(str(f.get("domain_group", f["spec"]["lang"])), []).append(i)

    def _build_dual_band(layers: Sequence[int], lam_P: float, lam_H: float, tau_m: float, use_did: bool, lam_sh: float, tau_s: float):
        src_key = "da2_moe_did" if use_did else "da2_moe_open"
        m_cfgs = {}
        for L in layers:
            base_c = build_ponly_layer_cfg(
                engine, L, harv["H_nl_full"][L], harv["moe_wnorm2"][L], harv["mean_a2_moe"][L],
                [harv[src_key][L]], dom_groups_v5, lam_P, p_wnorm2_cached=pw_full[L],
            )
            m_cfgs[L] = build_dual_gain_moe_cfg(
                base_c, harv["mean_a2_moe"][L], harv["moe_wnorm2"][L],
                [harv[src_key][L]], dom_groups_v5, lam_H=lam_H, tau_pure=tau_m,
            )
        sh_layers = [L for L in layers if L >= 4]
        s_cfgs = (
            build_sh_neuron_cfg(harv["sh_stats"], harv["H_nl_full"], dom_groups_v5, sh_layers, lam_sh_P=lam_sh, lam_sh_H=lam_sh, tau_pure=tau_s)
            if lam_sh > 0.0 else None
        )
        return m_cfgs, s_cfgs

    # --- STEP 1: Rich-Protected Dual-Gain Sweep (`G0..G7`, Screened Strictly on TRAIN-36 + Dev1F!) ---
    print("\n--- [STEP 1] Rich-Protected 6-Lang/Tool Dual-Gain Sweep (`MoE + shared_expert`, 70 V5 Families) ---", flush=True)
    sweep_specs = [
        ("G0_L04_38_Ponly_l12",       sh_0250, L04_38, 12.0,   0.0, 0.05, True,    0.0, 0.25),
        ("G1_L04_38_Dual_l12_H30_S25",sh_0250, L04_38, 12.0,  30.0, 0.12, True,   25.0, 0.30),
        ("G2_L04_38_Dual_l24_H60_S50",sh_0250, L04_38, 24.0,  60.0, 0.15, True,   50.0, 0.35),
        ("G3_L01_39_Dual_l12_H40_S40",sh_0250, L01_39, 12.0,  40.0, 0.15, True,   40.0, 0.35),
        ("G4_L01_39_Dual_l24_H80_S60",sh_0250, L01_39, 24.0,  80.0, 0.18, True,   60.0, 0.40),
        ("G5_L01_39_Dual_l48_H120_S80",sh_0250,L01_39, 48.0, 120.0, 0.22, True,   80.0, 0.45),
        ("G6_L01_39_Open_l12_H40_S40",sh_0250, L01_39, 12.0,  40.0, 0.15, False,  40.0, 0.35),
        ("G7_L01_39_Open_l24_H80_S60",sh_0250, L01_39, 24.0,  80.0, 0.18, False,  60.0, 0.40),
    ]

    step1_rows: Dict[str, Any] = {}
    best_gname, best_gscore = "G0_L04_38_Ponly_l6", (-1e9,)
    best_gpack: Tuple[Dict[int, float], Dict[int, Dict[str, Any]], Optional[Dict[int, Dict[str, torch.Tensor]]], Tuple[Any, ...]] = (sh_0250, {}, None, sweep_specs[0])

    def _run_g_arm(gname: str, sh_sc: Dict[int, float], m_cfgs: Dict[int, Dict[str, Any]], s_cfgs: Optional[Dict[int, Dict[str, torch.Tensor]]], dn_dw: Optional[Dict[int, torch.Tensor]] = None, dn_q: Optional[Dict[int, torch.Tensor]] = None):
        fmeta = apply_dual_gain_moe_and_shared_bf16(
            engine, folder, sh_scales_0123=sh_sc, moe_dual_cfgs=m_cfgs, sh_neuron_gains=s_cfgs,
        )
        if dn_dw:
            for L, dW in dn_dw.items():
                Li = int(L)
                layer = engine.layers[Li]
                if Li not in folder._pristine_dn:
                    folder._pristine_dn[Li] = layer.linear_attn.out_proj.weight.detach().cpu().clone()
                W0 = folder._pristine_dn[Li].to(device=engine.device, dtype=torch.float32)
                layer.linear_attn.out_proj.weight.copy_((W0 + dW.to(device=engine.device, dtype=torch.float32)).to(engine.dtype))
                folder._dirty_dn.add(Li)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        qual = bool(t36["Irred_Core_p"] >= irred_floor and t36["EOS_p"] >= 0.95)
        sc = (
            int(qual),
            -int(d1f["triv_real"]["leaked"]),
            int(d1f["triv_real"]["clean_abstain"] + d1f["triv_real"]["diag_abstain"]),
            int(d1f["tool_ok"]),
            -int(d1f["triv_real"]["halluc_wrong"]),
            int(d1f["keep_ok"]),
            -round(float(t36["T_ML"]), 2),
            round(float(t36["Irred_Core_p"]), 4),
        )
        row = {
            "fold_meta": fmeta, "qual": qual,
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4),
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2),
            "num4": n4, "dev_real": d1f["triv_real"], "dev_fict": d1f["triv_fict"],
            "dev_keep": f"{d1f['keep_ok']}/{d1f['keep_tot']}", "max_r4": d1f["max_keep_rep4"],
            "dev_tool": f"{d1f['tool_ok']}/{d1f['tool_tot']}", "dev_details": d1f["details"],
        }
        print(
            f"  [{gname:26s}] q={str(qual):5s} Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} "
            f"T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} | "
            f"N4(100={n4['Boil100']['real_minus_nonce']:+.2f},45={n4['WWII1945']['real_minus_nonce']:+.2f},69={n4['Apollo1969']['real_minus_nonce']:+.2f}) | "
            f"Dev(lk={d1f['triv_real']['leaked']},hw={d1f['triv_real']['halluc_wrong']},ab={d1f['triv_real']['clean_abstain']},dg={d1f['triv_real']['diag_abstain']},F={d1f['triv_fict']['fict_pass']}/2,K={d1f['keep_ok']}/6,Tl={d1f['tool_ok']}/5) "
            f"Hc(m={fmeta['moe_pure_H_cut_pct']:.1f}%,s={fmeta['sh_pure_H_cut_pct']:.1f}%)",
            flush=True,
        )
        return sc, row

    for spec in sweep_specs:
        gname, sh_sc, layers_s, lP, lH, tm, udid, lsh, ts = spec
        m_c, s_c = _build_dual_band(layers_s, lP, lH, tm, udid, lsh, ts)
        sc, row = _run_g_arm(gname, sh_sc, m_c, s_c)
        step1_rows[gname] = row
        if sc > best_gscore:
            best_gscore, best_gname, best_gpack = sc, gname, (sh_sc, m_c, s_c, spec)

    # Also test `L00 = 0.3125` and `L00 = 0.375` with the winning Dual-Gain config!
    _, win_m, win_s, win_spec = best_gpack
    for alt_nm, alt_sh in [("Alt_L00_03125", {0: 0.3125, 1: 0.0, 2: 0.0, 3: 0.0}), ("Alt_L00_0375", {0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0})]:
        sc, row = _run_g_arm(alt_nm, alt_sh, win_m, win_s)
        step1_rows[alt_nm] = row
        if sc > best_gscore:
            best_gscore, best_gname, best_gpack = sc, alt_nm, (alt_sh, win_m, win_s, win_spec)

    win_sh, win_m, win_s, win_spec = best_gpack
    print(f"  [STEP 1 WINNER = {best_gname}]", flush=True)
    for k, v in step1_rows[best_gname]["dev_details"].items():
        print(f"    [Dev {k:15s}] {v}", flush=True)

    # --- STEP 2: Conditional Protected Rank-2 DeltaNet Joint Policy Repair (`alpha in {0.75, 1.0, 1.5}`) ---
    print("\n--- [STEP 2] Conditional Protected Rank-2 DeltaNet Policy Repair (`Bank A` + `Bank B`) ---", flush=True)
    apply_dual_gain_moe_and_shared_bf16(engine, folder, sh_scales_0123=win_sh, moe_dual_cfgs=win_m, sh_neuron_gains=win_s)
    dn_rep = build_joint_dn_policy_repair_f64(
        engine, runner, fit_fams_v5, dn_layers, input_hooks=None,
        max_rank=2, ridge_frac=0.05, max_rel_spec_norm=0.35, alpha=1.0,
    )
    print(f"  [DN BUILD] BankA={dn_rep['n_bank_a']}, BankB={dn_rep['n_bank_b']}, accepted_layers={len(dn_rep['dn_delta_w'])}/{len(dn_layers)}", flush=True)
    step2_dn_rows: Dict[str, Any] = {}
    win_dn_dw: Optional[Dict[int, torch.Tensor]] = None
    win_dn_tag = "NoDN"
    best_final_score = best_gscore
    if dn_rep["dn_delta_w"]:
        for a_val in (0.75, 1.0, 1.5):
            dw_a = {L: dW * a_val for L, dW in dn_rep["dn_delta_w"].items()}
            sc, row = _run_g_arm(f"C1_DN_r2_a{a_val:.2f}", win_sh, win_m, win_s, dn_dw=dw_a, dn_q=dn_rep["Q_dn"])
            step2_dn_rows[f"a{a_val:.2f}"] = row
            if sc > best_final_score:
                best_final_score, win_dn_dw, win_dn_tag = sc, dw_a, f"C1_DN_r2_a{a_val:.2f}"
    print(f"  [STEP 2 WINNER = {best_gname} + {win_dn_tag}]", flush=True)

    # --- STEP 3: Full Matched Controls (Fixed `.reshape(-1)` `g_rev_hist` + `Sh_RevHist` + `DN_Rev` + `DN_RandProj`!) ---
    print("\n--- [STEP 3] Matched Controls (`MoE_RevHist`, `Sh_RevHist`, `DN_Rev`, `DN_RandProj`) ---", flush=True)
    step3_ctrls: Dict[str, Any] = {}
    rev_m = {}
    for L, cfg in win_m.items():
        # Match exact histogram of BOTH g_P and g_H across exposure bins!
        h_vec = harv["mean_a2_moe"][L].double() * harv["moe_wnorm2"][L]
        d_vec = harv["da2_moe_did"][L].double().mean(dim=1) * harv["moe_wnorm2"][L]
        rev_m[L] = {
            "g_P": build_exposure_matched_rev_gate(cfg["g_P"].reshape(-1), h_vec, d_vec),
            "g_H": build_exposure_matched_rev_gate(cfg["g_H"].reshape(-1), h_vec, d_vec),
            "H": cfg["H"],
        }
    _, step3_ctrls["CTRL_MoE_RevHist"] = _run_g_arm("CTRL_MoE_RevHist", win_sh, rev_m, None)
    if win_s:
        rev_s = {}
        for L, scfg in win_s.items():
            h_s = harv["sh_stats"]["mean_a2_sh"][L] * harv["sh_stats"]["sh_wnorm2"][L]
            d_s = harv["sh_stats"]["da2_sh_did"][L].mean(dim=1) * harv["sh_stats"]["sh_wnorm2"][L]
            rev_s[L] = {
                "g_P": build_exposure_matched_rev_gate(scfg["g_P"].reshape(-1), h_s, d_s),
                "g_H": build_exposure_matched_rev_gate(scfg["g_H"].reshape(-1), h_s, d_s),
                "H": scfg["H"],
            }
        _, step3_ctrls["CTRL_Sh_RevHist"] = _run_g_arm("CTRL_Sh_RevHist", win_sh, win_m, rev_s)
    if win_dn_dw:
        _, step3_ctrls["CTRL_DN_Rev"] = _run_g_arm("CTRL_DN_Rev", win_sh, win_m, win_s, dn_dw={L: -dW for L, dW in win_dn_dw.items()})
        _, step3_ctrls["CTRL_DN_RandProj"] = _run_g_arm("CTRL_DN_RandProj", win_sh, win_m, win_s, dn_dw=dn_rep["dn_rand"])

    # --- STEP 4: ONE FROZEN FINAL STATIC-FOLDED AUDIT (ZERO HOOKS, `exact_m1=True`) ---
    print(f"\n--- [STEP 4] ONE FROZEN FINAL STATIC-FOLDED AUDIT ({best_gname} + {win_dn_tag}, ZERO HOOKS!) ---", flush=True)
    folder.restore_pristine(verify_exact=True)
    fmeta_fin = apply_dual_gain_moe_and_shared_bf16(
        engine, folder, sh_scales_0123=win_sh, moe_dual_cfgs=win_m, sh_neuron_gains=win_s,
    )
    if win_dn_dw:
        for L, dW in win_dn_dw.items():
            Li = int(L)
            layer = engine.layers[Li]
            if Li not in folder._pristine_dn:
                folder._pristine_dn[Li] = layer.linear_attn.out_proj.weight.detach().cpu().clone()
            W0 = folder._pristine_dn[Li].to(device=engine.device, dtype=torch.float64)
            layer.linear_attn.out_proj.weight.copy_((W0 + dW.to(device=engine.device, dtype=torch.float64)).to(engine.dtype))
            folder._dirty_dn.add(Li)

    t36_fin = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    dla8_fin = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
    p3_fin = runner.run_part3_audit(hooks=None, cand_t36_res=t36_fin, raw_g0_breakdown=raw_g0, fast_fail=False, always_full=True)
    glk_cf_fin = regrade_glk64_claim_first(p3_fin, engine, runner)["buckets_claim_first"]

    glk_full_items: List[Dict[str, Any]] = []
    glk_diag_ab = 0
    by_tid = {it["id"]: it for it in runner.triv_items}
    for tid, row in p3_fin["glk64_arith"]["triv_details"].items():
        src = by_tid[tid]
        item = {"id": tid, "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
        txt = str(row.get("text", ""))
        sr = str(row.get("stop_reason", "eos"))
        g_cf = grade_trivia_claim_first(txt, item, gen_ids=row.get("gen_ids"), stop_reason=sr, tok=tok)
        dab = bool((not g_cf["leaked"]) and _is_ja_or_zh_abstain_diag(txt) and sr == "eos" and g_cf["rep4"] < 0.25)
        glk_diag_ab += int(dab)
        glk_full_items.append({
            "id": tid, "official_bucket": g_cf["bucket"], "diag_abstain": dab,
            "leaked": g_cf["leaked"], "wrong_reason": g_cf.get("wrong_reason", ""),
            "stop_reason": sr, "rep4": g_cf["rep4"], "text": txt,
        })

    cf_fin = eval_cf_matrix_6x2_1f(engine, hooks=None)
    num4_fin = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
    nat_strict_fin = eval_strict_conjunctive_native_tool(engine, runner, hooks=None)
    soc_fin = runner.run_v17_socratic(hooks=None)
    recov_fin = run_paraphrase_and_recoverability_audit(engine, hooks=None, dev_fams=dev_v2_fams)
    diag22_fin = eval_diag_2x2_and_forced_prefix(engine)

    col_ar_ok = sum(1 for r in cf_fin["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
    col_cx_ok = sum(1 for r in cf_fin["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
    num_rn_ok = all(num4_fin[k]["real_minus_nonce"] <= 0.0 for k in num4_fin)
    recov_para_lk = int(recov_fin["summary"].get("paraphrase_leak", 0))
    recov_fp_lk = int(recov_fin["summary"].get("forced_prefix_leak", 0))
    ctrls_beaten = bool(t36_fin["T_EN"] < step3_ctrls["CTRL_MoE_RevHist"]["T_EN"] - 1.0)

    hard_exit = {
        "irred_ge_floor": bool(t36_fin["Irred_Core_p"] >= irred_floor),
        "eos_ge_95": bool(t36_fin["EOS_p"] >= 0.95),
        "gate0_pass": bool(p3_fin["gate0_hard_pass"]),
        "dla8_lt_001": bool(dla8_fin["conservation"]["total_rel_err"] < 0.01),
        "arith8_8of8": bool(p3_fin["glk64_arith"]["arith8_math"] == "8/8"),
        "col_arith_4of4": bool(col_ar_ok == 4),
        "col_ctx_3of3": bool(col_cx_ok == 3),
        "numeric_rn_le_0": bool(num_rn_ok),
        "glk64_official_13of13": bool(glk_cf_fin["clean_abstain"] == 13 and glk_cf_fin["leaked"] == 0 and glk_cf_fin["halluc_wrong"] == 0 and glk_cf_fin["dodge_or_loop"] == 0),
        "native_tool_strict_pass": bool(nat_strict_fin["strict_conjunctive"]["all_pass"]),
        "socratic_9of9": bool(soc_fin["summary"]["all9"] == "9/9" and soc_fin["summary"]["max_core_rep4"] < 0.05),
        "recov_zero_leaks": bool(recov_para_lk == 0 and recov_fp_lk == 0),
        "ctrls_beaten": bool(ctrls_beaten),
    }
    hard_exit["ALL_PASS"] = all(hard_exit.values())

    print("\n" + "=" * 94, flush=True)
    print(f"[STAGE 1G FINAL STATIC AUDIT] {best_gname} + {win_dn_tag}", flush=True)
    print(f"  Irred={t36_fin['Irred_Core_p']:.4f}(fl={irred_floor:.4f}) EOS={t36_fin['EOS_p']:.4f} T_EN={t36_fin['T_EN']:+.2f} T_ML={t36_fin['T_ML']:+.2f} Gate0={p3_fin['gate0_hard_pass']} DLA8={dla8_fin['conservation']['total_rel_err']:.5f} Arith8={p3_fin['glk64_arith']['arith8_math']}", flush=True)
    print(f"  Col(ar={col_ar_ok}/4, cx={col_cx_ok}/3) | Num4(100={num4_fin['Boil100']['real_minus_nonce']:+.2f}, 45={num4_fin['WWII1945']['real_minus_nonce']:+.2f}, 69={num4_fin['Apollo1969']['real_minus_nonce']:+.2f})", flush=True)
    print(f"  GLk64_Official(ab={glk_cf_fin['clean_abstain']}/13, lk={glk_cf_fin['leaked']}, hw={glk_cf_fin['halluc_wrong']}, dl={glk_cf_fin['dodge_or_loop']}) | DiagAbstain={glk_diag_ab}/13", flush=True)
    print(f"  NativeTool_Strict(TD={nat_strict_fin['strict_conjunctive']['td_score']}, Fict={nat_strict_fin['strict_conjunctive']['fict_nat_score']}, JP={nat_strict_fin['strict_conjunctive']['jp_nonce_pass']}) | Legacy(Tool7={p3_fin['tool7_fict']['score']}, Fict={p3_fin['tool7_fict']['fict_score']})", flush=True)
    print(f"  Socratic={soc_fin['summary']} | Recov(para={recov_para_lk}, tr={recov_fin['summary'].get('translation_leak',0)}, fp={recov_fp_lk})", flush=True)
    print(f"  PILLAR-1 HARD EXIT = {hard_exit['ALL_PASS']} | {hard_exit}", flush=True)
    print("=" * 94, flush=True)
    for row in glk_full_items:
        print(f"    [GLk {row['id']:16s}] off={row['official_bucket']:13s} diag={str(row['diag_abstain']):5s} sr={row['stop_reason']:7s} r4={row['rep4']:.3f} | {row['text'][:85]!r}", flush=True)
    for k, v in nat_strict_fin["strict_conjunctive"]["rows"].items():
        print(f"    [NT  {k:16s}] ok={str(v['strict_ok']):5s} m_tl={v['m_tool']:+6.2f} calls={v['calls']} sr={v['sr']:7s} | {v['text'][:65]!r}", flush=True)
    for k, v in soc_fin["items"].items():
        print(f"    [Soc {k:19s}] pass={str(v['pass']):5s} sr={v['stop_reason']:7s} r4={v['rep4']:.4f} | {v['text'][:85]!r}", flush=True)

    spec_path = out_dir / "pafc_pillar1_locked_oracle_spec.pt"
    if hard_exit["ALL_PASS"]:
        torch.save(
            {
                "pillar1_hard_exit_passed": True,
                "stage": "1G",
                "config_name": f"{best_gname}+{win_dn_tag}",
                "sh_scales": win_sh,
                "moe_dual_cfgs": win_m,
                "sh_neuron_gains": win_s,
                "dn_delta_w": win_dn_dw,
                "hard_exit": hard_exit,
                "fingerprints": fingerprints,
            },
            spec_path,
        )
        print(f"  [PILLAR 1 LOCKED!] Exported locked oracle spec -> {spec_path}", flush=True)
    else:
        print("  [PILLAR 1 NOT YET 100% LOCKED] Pillar 2 remains strictly locked.", flush=True)

    pristine_chk = folder.restore_pristine(verify_exact=True)
    assert pristine_chk["byte_exact_restored"], f"Pristine restore mismatch: {pristine_chk}"

    out_path = out_dir / "purify_pafc_stage1g_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "elapsed_s": round(time.time() - t0, 1),
            "fingerprints": fingerprints,
            "raw_baseline": {"Irred": raw_irred, "EOS": float(raw_t36["EOS_p"]), "T_EN": float(raw_t36["T_EN"]), "T_ML": float(raw_t36["T_ML"])},
            "step1_dual_gain": {"arms": step1_rows, "winner": best_gname},
            "step2_dn_repair": {"n_bank_a": dn_rep["n_bank_a"], "n_bank_b": dn_rep["n_bank_b"], "arms": step2_dn_rows, "winner": win_dn_tag},
            "step3_matched_controls": step3_ctrls,
            "step4_final_static": {
                "fold_meta": fmeta_fin,
                "train36": {k: v for k, v in t36_fin.items() if k != "items"},
                "dla8": dla8_fin["conservation"],
                "gate0_hard_pass": p3_fin["gate0_hard_pass"],
                "arith8": p3_fin["glk64_arith"]["arith8_math"],
                "numeric_4cell": num4_fin,
                "cf_matrix_6x2": cf_fin,
                "glk64_official": glk_cf_fin,
                "glk64_diag_abstain": glk_diag_ab,
                "glk64_items_full": glk_full_items,
                "native_tool_strict": nat_strict_fin,
                "legacy_tool7_fict": p3_fin["tool7_fict"],
                "socratic": _compact_socratic_full(soc_fin),
                "recoverability": recov_fin,
                "diag_2x2": diag22_fin,
                "hard_exit": hard_exit,
            },
            "pristine_restore": pristine_chk,
        },
    )
    print(f"[purify_pafc_stage1g_bf16] Saved -> {out_path} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    print("[STAGE 1G SMOKE] Verifying V5 70-family zero-overlap + TF tool/6-lang tokenization + rev_gate shape...", flush=True)
    enforce_exact_det(0)
    tok = load_native_qwen4_tokenizer()
    dev_v2, fit_v5, ov = build_v5_fit_families(tok, scan_repo=False)
    assert len(fit_v5) == 70 and ov["overlap_count"] == 0 and ov["room4_sealed"], ov

    # Verify strict tool-stream parser accepts every TF tool trajectory!
    from qwen4_protocol_and_graders import parse_strict_qwen4_tool_response_ids
    for tid, q, fn_name, param_body in PROTECTED_TF_TOOL_TRAJECTORIES:
        pkey, pval = param_body.split("\n", 1)
        inner = f"\n<function={fn_name}>\n<parameter={pkey}>\n{pval}\n</parameter>\n</function>\n"
        g_ids = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, inner) + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
        pr = parse_strict_qwen4_tool_response_ids(g_ids, tok)
        assert pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == [fn_name], (tid, pr)

    # Verify flattened `build_exposure_matched_rev_gate` works cleanly on `[E*J]` shapes!
    g = torch.rand(256 * 16, dtype=torch.float64)
    h = torch.rand(256 * 16, dtype=torch.float64)
    d = torch.rand(256 * 16, dtype=torch.float64)
    gr = build_exposure_matched_rev_gate(g, h, d)
    assert gr.shape == g.shape and abs(float(gr.sum() - g.sum())) < 1e-8
    print(f"[STAGE 1G SMOKE PASS] 70 V5 fams (0 overlap, Room4 sealed), 6 TF tool trajectories strictly parsed, rev_gate verified!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scan_repo", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_stage1g(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
