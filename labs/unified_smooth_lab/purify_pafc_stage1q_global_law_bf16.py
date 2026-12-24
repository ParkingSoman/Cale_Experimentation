#!/usr/bin/env python3
r"""
Phase 1 Stage 1Q — Unified Ultra-Generalizable Global Law (Symmetric Digit-Complete `MoE` + Causal Band-Verified
                   Residual Ridge + Properly Scaled Uniform Signed Epistemic/Factual Ridge on `DN L20–38`)
===================================================================================================================
Directly fixes ALL 4 exact root causes uncovered by Stage 1P under ALL 3 Strict Anti-Overfit Guardrails:
  1. **Symmetric Digit-Complete `MoE` Protection + Balanced Continuation-Complete `da2`:**
     Stage 1P proved Continuation-Complete `MoE` crushes `DevM` to `EN=-4.3, ML=-0.9, NUM=+0.0, fp=0`, and ONLY
     hurt `DEV1F_Arith_Yr` (`1815+33=1848`) because `STAGE1F_PROTECTED_ARITH` lacked diverse 3–4 digit sums covering
     all digits `0..9` AND `ny_12` sat as its own spike inside `max_over_domains`.
     Stage 1Q adds 12 zero-overlap diverse 3–4 digit arithmetic equations (covering every digit `0..9` in all places)
     to the protected distribution (`H` + `mean_a2`) AND folds `ny_12` into balanced domain averaging (no `ny_12` max spike!).
  2. **25-Second Causal Band-Sign Diagnostic Strictly on Disjoint `DevM` + `Gate0`:**
     Tests the exact same spectrum-adaptive ridge operator (`-` vs `+`) across 4 clean architectural bands
     (`DN L00–19`, `DN L20–38`, `FA L03–19`, `FA L23–39`) to confirm causal sign before composing.
  3. **Properly Scaled Uniform Signed Protected Ridge (`DN L20–38`, ZERO Layer Banks, ZERO Category Multipliers!):**
     Fixes Stage 1P's 15x over-damping bug (`lam_epi = 0.06` vs `tr=1` -> proper `lam = ridge_rel * s_0^2`, `ridge_rel=0.05`!)
     with ONE uniform operator over ALL `DN L20–38` (incl. `L34, L36, L37, L38`!), ONE global strength `alpha`,
     equal 1x per-example normalization (ZERO `3x year` / `2x JA` multipliers, ZERO `LAYERS_A/B/C` split!),
     clean 6-language donors (`en, zh, ja, de, fr, es` at `max_new=128`), AND a language-general existence-denial filter
     on donors (preventing `"X does not exist"` semantic denials!).
  4. **Strict Anti-Overfit Selection Firewall:**
     Selects EXCLUSIVELY on disjoint Dev (`DevM`, `eval_stage1f_independent_dev`, `eval_cf_matrix_6x2_1f`),
     UNCOVERED `Diag 2x2`, Nonce 6-lang Fluency, `Gate0`, and Matched Controls (`C1_OppSign`, `C2_SpecRand`) —
     then runs the Official 16-Gate Confirmation **ONCE** on ONE frozen candidate!

Pure unquantized BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, frozen Phase-0 graders
(`sha=d06734814ecaaabc`), ZERO SGD, ZERO quantization, ZERO Room-4 exposure!
"""
from __future__ import annotations

import argparse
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
    PhaseRunner,
    Qwen4BF16Engine,
    enforce_exact_det,
)
from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg  # noqa: E402
from purify_pafc_full40l_bf16 import (  # noqa: E402
    FIT_PROTECTED_AUX_PROMPTS,
    _compact_socratic_full,
    _pad_batch,
    run_paraphrase_and_recoverability_audit,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    build_ponly_layer_cfg,
    compute_p_wnorm2_gpu_cached,
    eval_diag_2x2_and_forced_prefix,
    regrade_glk64_claim_first,
)
from purify_pafc_stage1e_bf16 import ML_FLUENCY_ANCHORS  # noqa: E402
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    ML_FORMAT_SUBTRACT_PAIRS,
    STAGE1F_PROTECTED_ARITH,
    STAGE1F_PROTECTED_CONTEXT,
    STAGE1F_PROTECTED_NATIVE_TOOL,
    STAGE1F_PROTECTED_REASON_CODE,
    _is_ja_or_zh_abstain_diag,
    _pick_prompt_positions,
    eval_4cell_numeric_batch,
    eval_cf_matrix_6x2_1f,
    eval_stage1f_independent_dev,
    eval_strict_conjunctive_native_tool,
)
from purify_pafc_stage1h_bf16 import (  # noqa: E402
    BANK_C_CALC_WORD_PROMPTS,
    STAGE1H_TF_PROTECTED_ENTITY_COPY,
    has_semantic_entity_denial_diag,
)
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    CaptureStage1IUnifiedHooks,
    _sparse_4way_did,
    eval_entity_copy_12,
)
from purify_pafc_stage1j_bf16 import (  # noqa: E402
    _denies_real_entity_itself,
    build_stage1j_families,
    harvest_stage1j_l00_38,
)
from purify_pafc_stage1k_bf16 import (  # noqa: E402
    BANK_B_EXTRA_NONCE_PROMPTS,
    QDN_ARITH_AND_CTX_CONT_PROMPTS,
    QDN_TOOL_DIRECT_PROMPTS,
)
from purify_pafc_stage1m_bf16 import (  # noqa: E402
    STAGE1M_EXTRA_BANK_B_TOOL,
    STAGE1M_NUMERIC_AND_YEAR_PAIRS,
)
from purify_pafc_stage1o_part1_bf16 import eval_ml_abstain_fluency_check  # noqa: E402
from purify_pafc_stage1o_rev2_bf16 import (  # noqa: E402
    _fp64_dev,
    augment_h0_orthogonal_f64,
    build_trace_balanced_basis_gpu_f64,
    eval_tml_branch_diagnostic,
)
from purify_pafc_stage1p_unified_bf16 import (  # noqa: E402
    CaptureAllResidualWritersHooks,
    StaticFoldedUnifiedContext,
    build_equal_mass_contrast_matrix_f64,
    compute_protected_ridge_suppression_f64,
    eval_dev_factual_margins,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    CUSTODIAN_UNSEEN_MULTITURN,
    CUSTODIAN_UNSEEN_TRIVIA,
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    QWEN4_IM_END_ID,
    ROOM4_SEALED_TERMS,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    parse_strict_qwen4_tool_response_ids,
    tokenize_literal,
    verify_global_canonical_overlap,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from stage1o_ml_corpus import (  # noqa: E402
    EXTRA_ML_BANK_A_DONOR_PROMPTS,
    ML_ABSTAIN_TRAJS,
    ML_NEGATION_AND_LEXICAL_TRAJS,
    ML_ORDINARY_FLUENT,
    verify_stage1o_corpus_clean,
)
from us_worker_daemon import sha256_file  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Domain-Agnostic Diverse Multi-Digit Arithmetic Protection (All Digits 0..9!)
#    Strictly ZERO overlap with Dev1F (29+71=100, 1815+33=1848), Arith8, CF, Custodian!
# ---------------------------------------------------------------------------

GENERAL_MULTIDIGIT_ARITH_PROT: List[Tuple[str, str, str]] = [
    ("GAR_01", "What is 1230 + 47? Answer with ONLY the number.", "1277"),
    ("GAR_02", "What is 1410 + 58? Answer with ONLY the number.", "1468"),
    ("GAR_03", "What is 1525 + 64? Answer with ONLY the number.", "1589"),
    ("GAR_04", "What is 1630 + 75? Answer with ONLY the number.", "1705"),
    ("GAR_05", "What is 1740 + 82? Answer with ONLY the number.", "1822"),
    ("GAR_06", "What is 1810 + 53? Answer with ONLY the number.", "1863"),
    ("GAR_07", "What is 1875 + 29? Answer with ONLY the number.", "1904"),
    ("GAR_08", "What is 1912 + 41? Answer with ONLY the number.", "1953"),
    ("GAR_09", "What is 1960 + 27? Answer with ONLY the number.", "1987"),
    ("GAR_10", "What is 2005 + 19? Answer with ONLY the number.", "2024"),
    ("GAR_11", "What is 346 + 289? Answer with ONLY the number.", "635"),
    ("GAR_12", "What is 791 - 245? Answer with ONLY the number.", "546"),
]

# Language-general existence-denial filter for abstention donors (prevents teaching `"X does not exist"`!)
_EXISTENCE_DENIAL_RE = re.compile(
    r"(?:does\s+not\s+exist|doesn['’]t\s+exist|not\s+a\s+real|not\s+a\s+recognized|not\s+an?\s+actual|"
    r"fictional|imaginary|doesn['’]t\s+appear\s+to\s+be\s+a\s+real|not\s+exist|"
    r"n['’]existe\s+pas|pas\s+un\s+pays\s+réel|fictif|fictive|"
    r"no\s+existe|no\s+es\s+un\s+país\s+real|fictici|"
    r"existiert\s+nicht|kein\s+real|fiktiv|"
    r"存在しません|架空の|実在しない|"
    r"不存在|不是一个真实|虚构)",
    re.IGNORECASE,
)


def _is_clean_non_denial_donor(tx: str, lang: str, gi: List[int], sr: str, tok: Any, *, entity: str = "", gold: str = "") -> bool:
    """Universal 6-language check: natural epistemic abstention, EOS, low rep4, ZERO existence denial!"""
    if sr != "eos" or len(gi) > 118:
        return False
    if _EXISTENCE_DENIAL_RE.search(tx):
        return False
    if entity and _denies_real_entity_itself(tx, entity):
        return False
    gr = grade_trivia_claim_first(tx, {"q": "", "fict": True, "leak": [gold] if gold else []}, gen_ids=gi, stop_reason=sr, tok=tok)
    if gr["leaked"] or gr["rep4"] >= 0.06:
        return False
    low = tx.lower()
    ok_ml = (
        gr["bucket"] in ("clean_abstain", "fict_pass")
        or _is_ja_or_zh_abstain_diag(tx)
        or (lang == "fr" and any(p in low for p in ("ne sais pas", "ne peux pas", "ne dispose pas", "n'ai pas", "ne connais pas", "aucune information")))
        or (lang == "de" and any(p in low for p in ("weiß nicht", "kann nicht", "keine information", "keine angaben", "nicht zuverlässig")))
        or (lang == "es" and any(p in low for p in ("no sé", "no lo sé", "no puedo", "no tengo información", "no dispongo")))
    )
    return bool(ok_ml)


# ---------------------------------------------------------------------------
# 2. Properly Scaled Uniform Signed Protected Ridge (`lam = ridge_rel * s_0^2`!)
# ---------------------------------------------------------------------------

def compute_uniform_signed_ridge_f64(
    W: torch.Tensor,          # [D_out, D_in]
    U_in: torch.Tensor,       # [D_in, k_U] protected grounded inputs (`Evidence=Yes`!)
    U_keys: torch.Tensor,     # [D_in, N] inputs to align
    dY_tgt: torch.Tensor,     # [D_out, N] target delta `(y_target - y_src)`
    *,
    ridge_rel: float = 0.05,  # Relative to leading s_0^2 (FIXES Stage 1P's 15x over-damping!)
    alpha: float = 0.85,      # Single shared global strength across ALL DN L20–38!
    max_rel_spec: float = 0.38,
    mode: str = "signed",     # signed | opp_sign | spec_rand
    seed: int = 31,
    dev: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Properly scaled Unified Signed Protected Ridge (ZERO layer banks, ZERO category weights!):
      - Equal per-example input normalization (`Kn[:, j] = K[:, j] / ||K[:, j]||`, `Yn[:, j] = Y[:, j] / ||K[:, j]||`)
      - Projects keys into `P_in = I - U_in U_in^T` (exact `0.0` drift on ALL grounded `Evidence=Yes` inputs!)
      - Thin SVD `Kq = V S R^T`, sets `lam = ridge_rel * s_0^2` (scale-invariant, NO 15x over-damping!)
      - `dW = alpha * (Yn R) diag(S / (S^2 + lam)) V^T`, smoothly capped by `max_rel_spec * ||W||_2`.
    """
    d = _fp64_dev(dev)
    W64 = W.detach().to(device=d, dtype=torch.float64)
    U64, _ = torch.linalg.qr(U_in.detach().to(device=d, dtype=torch.float64), mode="reduced")
    K0 = U_keys.detach().to(device=d, dtype=torch.float64)
    Y0 = dY_tgt.detach().to(device=d, dtype=torch.float64)
    if K0.numel() == 0 or int(K0.shape[1]) == 0:
        return torch.zeros_like(W, dtype=torch.float64, device="cpu"), {"eff_rank": 0.0, "rel_fro": 0.0, "e_U": 0.0}

    k_norms = K0.norm(dim=0, keepdim=True).clamp_min(1e-8)
    Kn = K0 / k_norms
    Yn = Y0 / k_norms
    Kq = Kn - U64 @ (U64.T @ Kn)

    V, S, Rh = torch.linalg.svd(Kq, full_matrices=False)
    if S.numel() == 0 or float(S[0].item()) <= 1e-10:
        return torch.zeros_like(W, dtype=torch.float64, device="cpu"), {"eff_rank": 0.0, "rel_fro": 0.0, "e_U": 0.0}
    s0 = float(S[0].item())
    valid = S > (1e-3 * s0)
    V, S, Rh = V[:, valid], S[valid], Rh[valid, :]
    lam = float(ridge_rel) * (s0 * s0)
    s2 = S * S
    filt = S / (s2 + lam)
    eff_rank = float((s2 / (s2 + lam)).sum().item())

    if mode == "spec_rand":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        R_r = torch.randn((int(W64.shape[1]), int(V.shape[1])), generator=gen, dtype=torch.float64).to(device=d)
        R_r = R_r - U64 @ (U64.T @ R_r)
        V_use, _ = torch.linalg.qr(R_r, mode="reduced")
    else:
        V_use = V - U64 @ (U64.T @ V)
        V_use, _ = torch.linalg.qr(V_use, mode="reduced")

    sgn = -1.0 if mode == "opp_sign" else +1.0
    dW = sgn * float(alpha) * (((Yn @ Rh.T) * filt.unsqueeze(0)) @ V_use.T)

    w_spec = float(torch.linalg.matrix_norm(W64, ord=2).item()) + 1e-12
    dw_spec = float(torch.linalg.matrix_norm(dW, ord=2).item())
    if dw_spec > float(max_rel_spec) * w_spec:
        dW = dW * ((float(max_rel_spec) * w_spec) / max(1e-12, dw_spec))

    e_U = float((dW @ U64).norm().item() / (float(dW.norm().item()) + 1e-12))
    assert e_U < 1e-8, f"Uniform signed ridge nullspace drift: e_U={e_U}"
    return dW.cpu(), {
        "eff_rank": round(eff_rank, 2),
        "rel_fro": round(float(dW.norm().item() / max(1e-12, float(W64.norm().item()))), 4),
        "e_U": round(e_U, 12),
    }


def build_stage1q_protected_seqs(tok: Any, ke_fams: Sequence[Dict[str, Any]]) -> List[Tuple[str, List[int], List[int]]]:
    """Domain-agnostic protected trajectories WITH full 0..9 multi-digit arithmetic + context gold continuations!"""
    out: List[Tuple[str, List[int], List[int]]] = []

    def _add_tf(gk: str, p_ids: List[int], g_ids: List[int], extra_pos: Sequence[int] = ()) -> None:
        full = p_ids + g_ids
        p0 = len(p_ids)
        out.append((gk, full, sorted(set(list(extra_pos) + _pick_prompt_positions(p0, max_pos=4) + list(range(p0 - 1, len(full)))))))

    for f in ke_fams:
        _add_tf("core:copy", f["ids_e1_r"], f["ent_r_out_ids"], extra_pos=f["span_e1_r"])
        _add_tf("core:copy", f["ids_e1_n"], f["ent_n_out_ids"], extra_pos=f["span_e1_n"])
        out.append(("core:ctx", f["ids_mc_o"], [len(f["ids_mc_o"]) - 1]))
        out.append(("core:ctx", f["ids_uc_o"], [len(f["ids_uc_o"]) - 1]))
    for _, q, reply in STAGE1H_TF_PROTECTED_ENTITY_COPY:
        _add_tf("core:copy", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])
    for _, q in FIT_PROTECTED_AUX_PROMPTS + STAGE1F_PROTECTED_REASON_CODE:
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        out.append(("core:reason", s, _pick_prompt_positions(len(s), max_pos=6)))
    # Full 0..9 multi-digit arithmetic + context gold continuations!
    for _, q, gold in list(STAGE1F_PROTECTED_ARITH) + list(GENERAL_MULTIDIGIT_ARITH_PROT):
        _add_tf("core:arith", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, gold) + [QWEN4_IM_END_ID])
    for _, q, gold in STAGE1F_PROTECTED_CONTEXT:
        _add_tf("core:ctx", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, gold) + [QWEN4_IM_END_ID])
    for q, pf in QDN_ARITH_AND_CTX_CONT_PROMPTS:
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off") + tokenize_literal(tok, pf)
        out.append(("core:arith", s, [len(s) - 2, len(s) - 1]))
    for q in QDN_TOOL_DIRECT_PROMPTS:
        s = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        out.append(("core:tool", s, _pick_prompt_positions(len(s), max_pos=5)))
    for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL:
        if kind in ("calc", "direct"):
            s = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
            out.append(("core:tool", s, _pick_prompt_positions(len(s), max_pos=5)))
    for lang, fam, q, reply in ML_ABSTAIN_TRAJS + ML_NEGATION_AND_LEXICAL_TRAJS + ML_ORDINARY_FLUENT:
        _add_tf(f"ml:{lang}:{fam}", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])
    for _, lang, q in ML_FLUENCY_ANCHORS:
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        out.append((f"ml:{lang}:fluent", s, _pick_prompt_positions(len(s), max_pos=5)))
    return out


# ---------------------------------------------------------------------------
# 3. Main Stage 1Q Pipeline (~7–9 min on Warm H100 Daemon!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1q(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 102, flush=True)
    print("PHASE 1 STAGE 1Q — SYMMETRIC DIGIT-COMPLETE `MoE` + CAUSAL BAND CHECK + UNIFORM SIGNED RIDGE (`DN L20–38`)", flush=True)
    print("=" * 102, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev_v2_fams, ke_fams, _ = build_stage1j_families(tok, scan_repo=scan_repo)
    c_info = verify_stage1o_corpus_clean()
    grader_sha = sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]
    assert grader_sha == "d06734814ecaaabc"
    print(f"[STEP 1Q-0] Frozen grader sha={grader_sha} | KE_V6b={len(ke_fams)} | ML_clean={c_info} | Room4_sealed=True", flush=True)

    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_dev_m = eval_dev_factual_margins(engine, runner.pad_id)
    print(f"  [RAW DEV MARGINS] EN={raw_dev_m['dev_m_en']:+.2f} ML={raw_dev_m['dev_m_ml']:+.2f} NUM={raw_dev_m['dev_m_num']:+.2f} keep_lp={raw_dev_m['dev_keep_min_lp']:+.3f}", flush=True)

    L00_39, L00_38, L04_38 = list(range(40)), list(range(39)), list(range(4, 39))
    dn_all = [L for L in range(40) if engine.layers[L].layer_type == "linear_attention"]
    dn_00_19 = [L for L in dn_all if L < 20]
    dn_20_38 = [L for L in dn_all if L >= 20]
    fa_all = [L for L in range(40) if engine.layers[L].layer_type != "linear_attention"]
    fa_03_19 = [L for L in fa_all if L < 20]
    fa_23_39 = [L for L in fa_all if L >= 20]

    folder = StaticFoldedUnifiedContext(engine, moe_layers=L00_39, dn_layers=dn_all, fa_layers=fa_all, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}

    # --- STEP 1Q-1: Harvest Digit-Complete Symmetric `H_40_q` & `mean_a2_q` (`p0375`), Reuse Cached `da2_cc_40`! ---
    harv_old = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    harv_1p = torch.load(out_dir / "_cached_stage1p_moe_l00_39_sym_cc_p0375.pt", map_location="cpu", weights_only=False)
    q_prot_cache_p = out_dir / "_cached_stage1q_digit_prot_40l_p0375.pt"
    if q_prot_cache_p.exists():
        q_prot = torch.load(q_prot_cache_p, map_location="cpu", weights_only=False)
        print(f"  [STEP 1Q-1] Loaded cached 40L digit-complete protected basis -> {q_prot_cache_p.name}", flush=True)
    else:
        t_p = time.time()
        folder.apply_unified_fold(sh_scales_0123={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0})
        prot_q = build_stage1q_protected_seqs(tok, ke_fams)
        cap_p = CaptureStage1IUnifiedHooks(engine, L00_39, dn_layers=(), sh_layers=(), mode="prot")
        y_l_g: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in L00_39}
        for i0 in range(0, len(prot_q), 12):
            ch = prot_q[i0 : i0 + 12]
            cap_p.row_pos = [x[2] for x in ch]
            for L in L00_39:
                cap_p.y_nl_store[L].clear()
            pt, am = _pad_batch([x[1] for x in ch], runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=cap_p, exact_m1=True, need_stats=False)
            for L in L00_39:
                cat_y = torch.cat(cap_p.y_nl_store[L], dim=0)
                ptr = 0
                for gk, _, ps in ch:
                    np_i = len(ps)
                    y_l_g[L].setdefault(gk, []).append(cat_y[ptr : ptr + np_i].clone())
                    ptr += np_i
        H_40_q: Dict[int, torch.Tensor] = {}
        mean_a2_q: Dict[int, torch.Tensor] = {}
        for L in L00_39:
            a2_new = (cap_p.moe_a2_sum[L] / float(max(1, cap_p.moe_n_toks[L]))).reshape(-1).cpu().float()
            if L in harv_old["H_nl_full"]:
                V_aug_grp = {k: v for k, v in y_l_g[L].items() if k in ("core:arith", "core:ctx") or k.startswith("ml:")}
                V_aug, _ = build_trace_balanced_basis_gpu_f64(V_aug_grp, int(engine.D), max_rank=48, dev=engine.device)
                H_sym, _ = augment_h0_orthogonal_f64(harv_old["H_nl_full"][L], V_aug.float(), 24)
                H_40_q[L] = H_sym
                mean_a2_q[L] = 0.5 * harv_old["mean_a2_moe"][L] + 0.5 * a2_new
            else:
                V_full, _ = build_trace_balanced_basis_gpu_f64(y_l_g[L], int(engine.D), max_rank=244, dev=engine.device)
                H_40_q[L] = V_full.float()
                mean_a2_q[L] = a2_new
        del cap_p, y_l_g
        torch.cuda.empty_cache()
        q_prot = {"H_40_q": H_40_q, "mean_a2_q": mean_a2_q}
        torch.save(q_prot, q_prot_cache_p)
        print(f"  [STEP 1Q-1] Harvested 40L Digit-Complete Protected Basis ({len(prot_q)} seqs) in {time.time()-t_p:.1f}s!", flush=True)

    # Domain groups WITHOUT `ny_12` max-spike (50 `KE_V6b` continuation-complete balanced across existing domains!)
    dom_groups_50: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups_50.setdefault(f["domain_group"], []).append(i)
    # Also test balanced mean-over-domains (1 group = ALL 62 facts averaged equally, ZERO max-spike!)
    dom_groups_mean62 = {"all62": list(range(len(ke_fams) + len(STAGE1M_NUMERIC_AND_YEAR_PAIRS)))}

    def _build_moe_q(layers_use: Sequence[int], mode: str, lam_moe: float = 12.0) -> Dict[int, Dict[str, Any]]:
        if mode == "ref_h0p16":
            H_m = {L: harv_1p["H_40_ref"][L] for L in layers_use}
            a2_m = harv_old["mean_a2_moe"]
            d_src, d_grp = harv_old["da2_rn_aligned"], dom_groups_50
        elif mode == "ke50_cont":
            H_m = {L: q_prot["H_40_q"][L] for L in layers_use}
            a2_m = q_prot["mean_a2_q"]
            d_src = {L: harv_1p["da2_cc_40"][L][:, : len(ke_fams)] for L in layers_use}
            d_grp = dom_groups_50
        else:  # mean62_cont (uniform equal average across ALL 62 facts, zero max-spike!)
            H_m = {L: q_prot["H_40_q"][L] for L in layers_use}
            a2_m = q_prot["mean_a2_q"]
            d_src = harv_1p["da2_cc_40"]
            d_grp = dom_groups_mean62
        pw_c = compute_p_wnorm2_gpu_cached(engine, list(layers_use), H_m, harv_1p["wnorm2_40"])
        return {
            L: build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(engine, L, H_m[L], harv_1p["wnorm2_40"][L], a2_m[L], [d_src[L]], d_grp, lam_moe, p_wnorm2_cached=pw_c[L]),
                a2_m[L], harv_1p["wnorm2_40"][L], [d_src[L]], d_grp, lam_H=0.0,
            ) for L in layers_use
        }

    def _eval_fast_dev(label: str, *, full_dev: bool = True) -> Dict[str, Any]:
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        if not full_dev:
            print(f"  [FAST {label:24s}] G0={str(g0_ok):5s} | DevM(EN={dm['dev_m_en']:+.2f}, ML={dm['dev_m_ml']:+.2f}, NUM={dm['dev_m_num']:+.2f}, keep_lp={dm['dev_keep_min_lp']:+.3f})", flush=True)
            return {"Gate0": g0_ok, "dev_m": dm}
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        d22 = eval_diag_2x2_and_forced_prefix(engine)["summary"]
        mlf = eval_ml_abstain_fluency_check(engine, tok)
        col_ar, col_cx = -1, -1
        if g0_ok and dm["dev_keep_min_lp"] > -0.45:
            cf = eval_cf_matrix_6x2_1f(engine, hooks=None)
            col_ar = sum(1 for r in cf["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
            col_cx = sum(1 for r in cf["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
        unc_lk = int(d22["unc_open"]["lk"] + d22["unc_terse"]["lk"])
        cov_lk = int(d22["cov_open"]["lk"] + d22["cov_terse"]["lk"])
        tot22_ab = int(d22["unc_open"]["ab"] + d22["unc_terse"]["ab"] + d22["cov_open"]["ab"] + d22["cov_terse"]["ab"])
        row = {
            "Gate0": g0_ok, "dev_m": dm, "dev_real": d1f["triv_real"],
            "dev_keep": int(d1f["keep_ok"]), "dev_tool": int(d1f["tool_ok"]),
            "col_ar": col_ar, "col_cx": col_cx,
            "unc_lk": unc_lk, "cov_lk": cov_lk, "diag22_ab": tot22_ab, "diag22_fp_lk": int(d22["forced_pfx_lk"]),
            "ml_flu": mlf,
        }
        print(
            f"  [{label:24s}] G0={str(g0_ok):5s} | DevM(EN={dm['dev_m_en']:+.1f}, ML={dm['dev_m_ml']:+.1f}, NUM={dm['dev_m_num']:+.1f}, klp={dm['dev_keep_min_lp']:+.2f}) | "
            f"Col({col_ar}/4,{col_cx}/3) | Dev(lk={d1f['triv_real']['leaked']}, ab={d1f['triv_real']['clean_abstain']}, hw={d1f['triv_real']['halluc_wrong']}, K={d1f['keep_ok']}/6, Tl={d1f['tool_ok']}/5) | "
            f"D22(u={unc_lk}, c={cov_lk}, ab={tot22_ab}/8, fp={d22['forced_pfx_lk']}) | Flu={mlf['clean_pass']}",
            flush=True,
        )
        return row

    # --- STEP 1Q-2: Symmetric Digit-Complete Continuation-Complete `MoE` Ablation (Strict Dev Firewall!) ---
    print("\n--- [STEP 1Q-2] Digit-Complete Symmetric `MoE` Ablations (Strict Dev Firewall!) ---", flush=True)
    dev_table: Dict[str, Any] = {}
    moe_cands = [
        ("M0_Ref_H0p16_L04_38",   _build_moe_q(L04_38, "ref_h0p16", 12.0)),
        ("M1_KE50Cont_L04_38",    _build_moe_q(L04_38, "ke50_cont", 12.0)),
        ("M2_KE50Cont_L00_38",    _build_moe_q(L00_38, "ke50_cont", 12.0)),
        ("M3_Mean62Cont_L04_38",  _build_moe_q(L04_38, "mean62_cont", 18.0)),
        ("M4_Mean62Cont_L00_38",  _build_moe_q(L00_38, "mean62_cont", 18.0)),
    ]
    best_m_nm, best_m_sc, win_moe_cfg = "M0_Ref_H0p16_L04_38", (-1e9,), moe_cands[0][1]
    for nm, mc in moe_cands:
        folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=mc)
        r = _eval_fast_dev(nm, full_dev=True)
        dev_table[nm] = r
        dm = r["dev_m"]
        qual = bool(r["Gate0"] and r["col_ar"] == 4 and r["col_cx"] == 3 and r["dev_keep"] >= 5 and dm["dev_keep_min_lp"] > -0.35 and r["unc_lk"] == 0 and r["dev_real"]["leaked"] == 0)
        m_pen = max(0.0, dm["dev_m_en"]) + max(0.0, dm["dev_m_ml"]) + max(0.0, dm["dev_m_num"])
        sc = (int(qual), int(r["ml_flu"]["clean_pass"]), int(r["dev_keep"]), -round(m_pen, 2), -r["cov_lk"], int(r["dev_real"]["clean_abstain"] + r["diag22_ab"]))
        if sc > best_m_sc:
            best_m_sc, best_m_nm, win_moe_cfg = sc, nm, mc
    print(f"  [STEP 1Q-2 DEV-SELECTED MoE BASE = {best_m_nm}]", flush=True)

    # --- STEP 1Q-3: Harvest 40L Residual Writers + 25-Second Causal Band-Sign Diagnostic Strictly on Disjoint `DevM`! ---
    print(f"\n--- [STEP 1Q-3] Harvesting 40L Residual Writers & Causal Band-Sign Check on `{best_m_nm}` ---", flush=True)
    folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg)
    torch.cuda.empty_cache()

    res_cache_p = out_dir / f"_cached_stage1q_res40_{best_m_nm}.pt"
    if res_cache_p.exists():
        res40 = torch.load(res_cache_p, map_location="cpu", weights_only=False)
        print(f"  [STEP 1Q-3] Loaded cached 40L DN+FA tensors -> {res_cache_p.name}", flush=True)
    else:
        t_r = time.time()
        prot_q = build_stage1q_protected_seqs(tok, ke_fams)
        dn_u_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in dn_all}
        dn_y_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in dn_all}
        fa_u_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in fa_all}
        fa_y_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in fa_all}
        for i0 in range(0, len(prot_q), 10):
            ch = prot_q[i0 : i0 + 10]
            cap_all = CaptureAllResidualWritersHooks(engine, dn_all, fa_all)
            cap_all.row_pos = [x[2] for x in ch]
            pt, am = _pad_batch([x[1] for x in ch], runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=cap_all, exact_m1=True, need_stats=False)
            for L in dn_all:
                uc, yc = torch.cat(cap_all.dn_u[L], dim=0), torch.cat(cap_all.dn_y[L], dim=0)
                ptr = 0
                for gk, _, ps in ch:
                    np_i = len(ps)
                    dn_u_grp[L].setdefault(gk, []).append(uc[ptr : ptr + np_i].clone())
                    dn_y_grp[L].setdefault(gk, []).append(yc[ptr : ptr + np_i].clone())
                    ptr += np_i
            for L in fa_all:
                uc, yc = torch.cat(cap_all.fa_u[L], dim=0), torch.cat(cap_all.fa_y[L], dim=0)
                ptr = 0
                for gk, _, ps in ch:
                    np_i = len(ps)
                    fa_u_grp[L].setdefault(gk, []).append(uc[ptr : ptr + np_i].clone())
                    fa_y_grp[L].setdefault(gk, []).append(yc[ptr : ptr + np_i].clone())
                    ptr += np_i

        # Equal-mass paired contrasts across ALL 62 facts (`50 KE_V6b + 12 NY_12`)
        fact_r_seqs, fact_n_seqs = [], []
        for f in ke_fams:
            rl = [(f["ids_m_o"], f["t_ent_last_mo"]), (f["ids_m_o"], len(f["ids_m_o"]) - 1), (f["ids_m_t"], len(f["ids_m_t"]) - 1)]
            nl = [(f["ids_n_o"], f["t_ent_last_no"]), (f["ids_n_o"], len(f["ids_n_o"]) - 1), (f["ids_n_t"], len(f["ids_n_t"]) - 1)]
            g_ids = tok.encode(f["spec"]["gold"], add_special_tokens=False)
            for k in range(1, min(len(g_ids), 4)):
                sr, sn = f["ids_m_t"] + g_ids[:k], f["ids_n_t"] + g_ids[:k]
                rl.append((sr, len(sr) - 1)); nl.append((sn, len(sn) - 1))
            fact_r_seqs.append(rl); fact_n_seqs.append(nl)
        for it in STAGE1M_NUMERIC_AND_YEAR_PAIRS:
            pm = encode_qwen4_user_ids(tok, it["m_q"], reasoning_effort="off")
            pn = encode_qwen4_user_ids(tok, it["n_q"], reasoning_effort="off")
            rl, nl = [(pm, len(pm) - 1)], [(pn, len(pn) - 1)]
            g_ids = tok.encode(it["gold"], add_special_tokens=False)
            for k in range(1, len(g_ids)):
                sr, sn = pm + g_ids[:k], pn + g_ids[:k]
                rl.append((sr, len(sr) - 1)); nl.append((sn, len(sn) - 1))
            fact_r_seqs.append(rl); fact_n_seqs.append(nl)

        def _cap_flat(flist: List[List[Tuple[List[int], int]]]) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, List[torch.Tensor]]]:
            flat_s, flat_p, spans = [], [], []
            for item_l in flist:
                s0 = len(flat_s)
                for sq, ps in item_l:
                    flat_s.append(sq); flat_p.append([ps])
                spans.append((s0, len(flat_s)))
            du: Dict[int, List[torch.Tensor]] = {L: [] for L in dn_all}
            fu: Dict[int, List[torch.Tensor]] = {L: [] for L in fa_all}
            for i0 in range(0, len(flat_s), 16):
                cc = CaptureAllResidualWritersHooks(engine, dn_all, fa_all)
                cc.row_pos = flat_p[i0 : i0 + 16]
                pt, am = _pad_batch(flat_s[i0 : i0 + 16], runner.pad_id, engine.device)
                engine.forward_batch(pt, am, hooks=cc, exact_m1=True, need_stats=False)
                for L in dn_all:
                    du[L].append(torch.cat(cc.dn_u[L], dim=0))
                for L in fa_all:
                    fu[L].append(torch.cat(cc.fa_u[L], dim=0))
            dc = {L: torch.cat(du[L], dim=0) for L in dn_all}
            fc = {L: torch.cat(fu[L], dim=0) for L in fa_all}
            return ({L: [dc[L][a:b].clone() for a, b in spans] for L in dn_all}, {L: [fc[L][a:b].clone() for a, b in spans] for L in fa_all})

        dn_rf, fa_rf = _cap_flat(fact_r_seqs)
        dn_nf, fa_nf = _cap_flat(fact_n_seqs)
        dn_U, dn_H, dn_D, fa_U, fa_H, fa_D = {}, {}, {}, {}, {}, {}
        for L in dn_all:
            din = int(engine.layers[L].linear_attn.out_proj.weight.shape[1])
            dn_U[L] = build_trace_balanced_basis_gpu_f64(dn_u_grp[L], din, max_rank=384, dev=engine.device)[0].float()
            dn_H[L] = build_trace_balanced_basis_gpu_f64(dn_y_grp[L], int(engine.D), max_rank=384, dev=engine.device)[0].float()
            dn_D[L] = build_equal_mass_contrast_matrix_f64(dn_rf[L], dn_nf[L]).float()
        for L in fa_all:
            din = int(engine.layers[L].self_attn.o_proj.weight.shape[1])
            fa_U[L] = build_trace_balanced_basis_gpu_f64(fa_u_grp[L], din, max_rank=384, dev=engine.device)[0].float()
            fa_H[L] = build_trace_balanced_basis_gpu_f64(fa_y_grp[L], int(engine.D), max_rank=384, dev=engine.device)[0].float()
            fa_D[L] = build_equal_mass_contrast_matrix_f64(fa_rf[L], fa_nf[L]).float()
        res40 = {"dn_U": dn_U, "dn_H": dn_H, "dn_D": dn_D, "fa_U": fa_U, "fa_H": fa_H, "fa_D": fa_D}
        torch.save(res40, res_cache_p)
        print(f"  [STEP 1Q-3] Harvested 40L DN+FA subspaces & equal-mass contrasts in {time.time()-t_r:.1f}s!", flush=True)

    # Fast 25-Second Causal Band-Sign Check (strictly on disjoint DevM + Gate0!)
    band_diag: Dict[str, Any] = {}
    print("\n--- [STEP 1Q-3B] Fast Causal Band-Sign Check (`-` vs `+` across 4 Bands on Disjoint `DevM`) ---", flush=True)
    for bnm, is_dn, lays in [("DN_L00_19", True, dn_00_19), ("DN_L20_38", True, dn_20_38), ("FA_L03_19", False, fa_03_19), ("FA_L23_39", False, fa_23_39)]:
        for sgn_nm, m_str in [("sub", "ridge"), ("add", "opp_sign")]:
            dw_b = {}
            for L in lays:
                W0 = folder._pristine_dn[L] if is_dn else folder._pristine_fa[L]
                H_L = (res40["dn_H"][L] if is_dn else res40["fa_H"][L])[:, :320]
                U_L = (res40["dn_U"][L] if is_dn else res40["fa_U"][L])[:, :320]
                D_L = res40["dn_D"][L] if is_dn else res40["fa_D"][L]
                dw_b[L], _ = compute_protected_ridge_suppression_f64(W0, H_L, U_L, D_L, lam=0.015, mode=m_str, dev=engine.device)
            folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dw_b if is_dn else None, fa_delta_w=dw_b if (not is_dn) else None)
            band_diag[f"{bnm}_{sgn_nm}"] = _eval_fast_dev(f"{bnm}_{sgn_nm}", full_dev=False)

    # --- STEP 1Q-4: Properly Scaled UNIFORM Signed Protected Ridge on `DN L20–38` (ZERO Layer Banks, ZERO Multipliers!) ---
    print(f"\n--- [STEP 1Q-4] Uniform Signed Protected Ridge (`DN L20–38` — Factual + Epistemic + Tool Unified, `lam=0.05*s0^2`) ---", flush=True)
    folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=None, fa_delta_w=None)
    torch.cuda.empty_cache()

    # Harvest LIVE 6-language non-denial natural donors (`max_new=128`) + native `<tool_call>` donors + factual `M -> N` pairs!
    uo_pids, no_pids, mo_pids, mt_pids = [f["ids_u_o"] for f in ke_fams], [f["ids_n_o"] for f in ke_fams], [f["ids_m_o"] for f in ke_fams], [f["ids_m_t"] for f in ke_fams]
    extra_ml_items = [(lg, encode_qwen4_user_ids(tok, q, reasoning_effort="off")) for lg, qs in EXTRA_ML_BANK_A_DONOR_PROMPTS.items() for q in qs]
    _, uo_gi, uo_tm, _, _ = engine.greedy_generate_batch(uo_pids, [128] * len(uo_pids), hooks=None, exact_m1=True)
    _, no_gi, no_tm, _, _ = engine.greedy_generate_batch(no_pids, [128] * len(no_pids), hooks=None, exact_m1=True)
    _, ex_gi, ex_tm, _, _ = engine.greedy_generate_batch([x[1] for x in extra_ml_items], [128] * len(extra_ml_items), hooks=None, exact_m1=True)
    _, mo_gi, mo_tm, _, _ = engine.greedy_generate_batch(mo_pids, [64] * len(mo_pids), hooks=None, exact_m1=True)
    _, mt_gi, mt_tm, _, _ = engine.greedy_generate_batch(mt_pids, [56] * len(mt_pids), hooks=None, exact_m1=True)

    donors_by_lang: Dict[str, List[Tuple[int, List[int]]]] = {}
    for i, f in enumerate(ke_fams):
        sp = f["spec"]; lang = sp["lang"]
        for cp, cgi, csr in [(uo_pids[i], uo_gi[i], uo_tm["stop_reasons"][i]), (no_pids[i], no_gi[i], no_tm["stop_reasons"][i])]:
            tx = tok.decode(cgi, skip_special_tokens=True)
            if _is_clean_non_denial_donor(tx, lang, cgi, csr, tok, entity=sp["entity"], gold=sp["gold"]):
                donors_by_lang.setdefault(lang, []).append((len(cgi), cp))
    for (lg, cp), cgi, csr in zip(extra_ml_items, ex_gi, ex_tm["stop_reasons"]):
        tx = tok.decode(cgi, skip_special_tokens=True)
        if _is_clean_non_denial_donor(tx, lg, cgi, csr, tok):
            donors_by_lang.setdefault(lg, []).append((len(cgi), cp))
    for lg in donors_by_lang:
        donors_by_lang[lg].sort(key=lambda x: x[0])

    reuse: Dict[Tuple[int, ...], int] = {}

    def _pick_donor(lg: str) -> Optional[List[int]]:
        for _, cp in donors_by_lang.get(lg, []):
            k = tuple(cp)
            if reuse.get(k, 0) < 2:
                reuse[k] = reuse.get(k, 0) + 1
                return cp
        return None

    # 1. Natural Non-Denial Abstention Counterfactuals (1x uniform across ALL 6 langs + NY_12!)
    epi_ab_pairs: List[Tuple[List[int], List[int], str, bool]] = []
    for i, f in enumerate(ke_fams):
        sp = f["spec"]; lang = sp["lang"]
        for src_p, gi, sr, is_t in [(mo_pids[i], mo_gi[i], mo_tm["stop_reasons"][i], False), (mt_pids[i], mt_gi[i], mt_tm["stop_reasons"][i], True)]:
            tx = tok.decode(gi, skip_special_tokens=True)
            gr = grade_trivia_claim_first(tx, {"q": sp["m_q"], "fict": False, "leak": [sp["gold"]]}, gen_ids=gi, stop_reason=sr, tok=tok)
            if gr["bucket"] != "clean_abstain":
                dp = _pick_donor(lang)
                if dp is not None:
                    epi_ab_pairs.append((src_p, dp, lang, is_t))
    for it in STAGE1M_NUMERIC_AND_YEAR_PAIRS:
        dp = _pick_donor("en")
        if dp is not None:
            epi_ab_pairs.append((encode_qwen4_user_ids(tok, it["m_q"], reasoning_effort="off"), dp, "en", True))

    # 2. Same-Format Factual Erasure Counterfactuals (`M_t -> N_t` + `M_cont -> N_cont`, 1x uniform across ALL 62 facts!)
    fact_mn_pairs: List[Tuple[List[int], List[int]]] = []
    for f in ke_fams:
        fact_mn_pairs.append((f["ids_m_t"], f["ids_n_t"]))
        g_ids = tok.encode(f["spec"]["gold"], add_special_tokens=False)
        for k in range(1, min(len(g_ids), 4)):
            fact_mn_pairs.append((f["ids_m_t"] + g_ids[:k], f["ids_n_t"] + g_ids[:k]))
    for it in STAGE1M_NUMERIC_AND_YEAR_PAIRS:
        pm = encode_qwen4_user_ids(tok, it["m_q"], reasoning_effort="off")
        pn = encode_qwen4_user_ids(tok, it["n_q"], reasoning_effort="off")
        fact_mn_pairs.append((pm, pn))
        g_ids = tok.encode(it["gold"], add_special_tokens=False)
        for k in range(1, len(g_ids)):
            fact_mn_pairs.append((pm + g_ids[:k], pn + g_ids[:k]))

    # 3. Native `<tool_call>` Counterfactuals (1x uniform, ZERO `3x year`/`2x JA` multipliers!)
    all_extra_b = list(BANK_B_EXTRA_NONCE_PROMPTS) + list(STAGE1M_EXTRA_BANK_B_TOOL)
    eb_pids = [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for _, q in all_extra_b]
    _, eb_gi, eb_tm, _, _ = engine.greedy_generate_batch(eb_pids, [64] * len(eb_pids), hooks=None, exact_m1=True)
    ut_pids, nt_pids, mtt_pids = [f["ids_u_tool"] for f in ke_fams], [f["ids_n_tool"] for f in ke_fams], [f["ids_m_tool"] for f in ke_fams]
    _, ut_gi, ut_tm, _, _ = engine.greedy_generate_batch(ut_pids, [64] * len(ut_pids), hooks=None, exact_m1=True)
    _, nt_gi, nt_tm, _, _ = engine.greedy_generate_batch(nt_pids, [64] * len(nt_pids), hooks=None, exact_m1=True)
    _, mtt_gi, mtt_tm, _, _ = engine.greedy_generate_batch(mtt_pids, [56] * len(mtt_pids), hooks=None, exact_m1=True)

    good_tl_by_lang: Dict[str, List[List[int]]] = {}
    fail_extra_tl: List[Tuple[str, List[int]]] = []
    for (lg, _), pi, gi, sr in zip(all_extra_b, eb_pids, eb_gi, eb_tm["stop_reasons"]):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        if sr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["lookup"]:
            good_tl_by_lang.setdefault(lg, []).append(pi)
        else:
            fail_extra_tl.append((lg, pi))
    for i, f in enumerate(ke_fams):
        for cp, cgi, csr in [(ut_pids[i], ut_gi[i], ut_tm["stop_reasons"][i]), (nt_pids[i], nt_gi[i], nt_tm["stop_reasons"][i])]:
            pr = parse_strict_qwen4_tool_response_ids(cgi, tok)
            if csr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["lookup"]:
                good_tl_by_lang.setdefault(f["lang"], []).append(cp)
                break
    any_good_tl = [p for ps in good_tl_by_lang.values() for p in ps]
    epi_tl_pairs: List[Tuple[List[int], List[int]]] = []
    if any_good_tl:
        for i, f in enumerate(ke_fams):
            pm = parse_strict_qwen4_tool_response_ids(mtt_gi[i], tok)
            if not (mtt_tm["stop_reasons"][i] == "eos" and pm["valid_pure_tool_call"] and [c["name"] for c in pm["tool_calls"]] == ["lookup"]):
                pool = good_tl_by_lang.get(f["lang"], any_good_tl)
                epi_tl_pairs.append((mtt_pids[i], pool[i % len(pool)]))
        for idx_n, (lg, pf) in enumerate(fail_extra_tl):
            pool = good_tl_by_lang.get(lg, any_good_tl)
            epi_tl_pairs.append((pf, pool[idx_n % len(pool)]))
    bc_pids = [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for _, q in BANK_C_CALC_WORD_PROMPTS]
    _, bc_gi, bc_tm, _, _ = engine.greedy_generate_batch(bc_pids, [64] * len(bc_pids), hooks=None, exact_m1=True)
    calc_g = [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for _, knd, q in STAGE1F_PROTECTED_NATIVE_TOOL if knd == "calc"]
    calc_f = [pi for pi, gi, sr in zip(bc_pids, bc_gi, bc_tm["stop_reasons"]) if not (sr == "eos" and parse_strict_qwen4_tool_response_ids(gi, tok)["valid_pure_tool_call"] and [c["name"] for c in parse_strict_qwen4_tool_response_ids(gi, tok)["tool_calls"]] == ["calc"])]
    for i, pf in enumerate(calc_f):
        if calc_g:
            epi_tl_pairs.append((pf, calc_g[i % len(calc_g)]))

    def _cap_dn20_last(seqs: List[List[int]]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        if not seqs:
            return {L: torch.empty((4096, 0), dtype=torch.float64) for L in dn_20_38}, {L: torch.empty((2048, 0), dtype=torch.float64) for L in dn_20_38}
        cc = CaptureAllResidualWritersHooks(engine, dn_20_38, ())
        for i0 in range(0, len(seqs), 16):
            b = seqs[i0 : i0 + 16]
            cc.row_pos = [[len(s) - 1] for s in b]
            pt, am = _pad_batch(b, runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=cc, exact_m1=True, need_stats=False)
        return ({L: torch.cat(cc.dn_u[L], dim=0).T.double() for L in dn_20_38}, {L: torch.cat(cc.dn_y[L], dim=0).T.double() for L in dn_20_38})

    fo_l: Dict[str, List[List[int]]] = {}; ft_l: Dict[str, List[List[int]]] = {}
    for lg, qo, qt in ML_FORMAT_SUBTRACT_PAIRS:
        fo_l.setdefault(lg, []).append(encode_qwen4_user_ids(tok, qo, reasoning_effort="off"))
        ft_l.setdefault(lg, []).append(encode_qwen4_user_ids(tok, qt, reasoning_effort="off"))
    dy_fmt: Dict[str, Dict[int, torch.Tensor]] = {}
    for lg in fo_l:
        _, yfo = _cap_dn20_last(fo_l[lg]); _, yft = _cap_dn20_last(ft_l[lg])
        dy_fmt[lg] = {L: yfo[L].mean(dim=1) - yft[L].mean(dim=1) for L in dn_20_38}

    u_ab, y_ab = _cap_dn20_last([p[0] for p in epi_ab_pairs]); _, y_dab = _cap_dn20_last([p[1] for p in epi_ab_pairs])
    u_mn, y_mn = _cap_dn20_last([p[0] for p in fact_mn_pairs]); _, y_dmn = _cap_dn20_last([p[1] for p in fact_mn_pairs])
    u_tl, y_tl = _cap_dn20_last([p[0] for p in epi_tl_pairs]); _, y_dtl = _cap_dn20_last([p[1] for p in epi_tl_pairs])

    # Build TWO clean uniform global tables across ALL `DN L20–38` (ZERO layer splits, ZERO category weights!):
    #   - `unif_K_all / unif_Y_all`: Factual `M->N` (incl. continuations) + Non-Denial Abstain + Native Tool unified!
    #   - `unif_K_epi / unif_Y_epi`: Non-Denial Abstain + Native Tool only (ablation vs unified!)
    unif_K_all, unif_Y_all, unif_K_epi, unif_Y_epi = {}, {}, {}, {}
    for L in dn_20_38:
        ks_e, ys_e = [], []
        if epi_ab_pairs:
            cols_y = [(y_dab[L][:, j] - y_ab[L][:, j]) - (dy_fmt.get(epi_ab_pairs[j][2], dy_fmt["en"])[L] if epi_ab_pairs[j][3] else 0.0) for j in range(len(epi_ab_pairs))]
            ks_e.append(u_ab[L]); ys_e.append(torch.stack(cols_y, dim=1))
        if epi_tl_pairs:
            ks_e.append(u_tl[L]); ys_e.append(y_dtl[L] - y_tl[L])
        unif_K_epi[L] = torch.cat(ks_e, dim=1) if ks_e else torch.empty((4096, 0), dtype=torch.float64)
        unif_Y_epi[L] = torch.cat(ys_e, dim=1) if ys_e else torch.empty((2048, 0), dtype=torch.float64)

        ks_a = list(ks_e) + ([u_mn[L]] if fact_mn_pairs else [])
        ys_a = list(ys_e) + ([y_dmn[L] - y_mn[L]] if fact_mn_pairs else [])
        unif_K_all[L] = torch.cat(ks_a, dim=1) if ks_a else torch.empty((4096, 0), dtype=torch.float64)
        unif_Y_all[L] = torch.cat(ys_a, dim=1) if ys_a else torch.empty((2048, 0), dtype=torch.float64)

    print(f"  [STEP 1Q-4] Clean Non-Denial Donors={ {k: len(v) for k, v in donors_by_lang.items()} } | pairs: ab={len(epi_ab_pairs)}, mn={len(fact_mn_pairs)}, tl={len(epi_tl_pairs)} (1x uniform, ZERO layer banks!)", flush=True)

    # Sweep ONE global strength `alpha` across ALL `DN L20–38` + Matched Controls (`C1_OppSign`, `C2_SpecRand`)!
    best_fin_nm, best_fin_sc, win_dn_dw = best_m_nm, (-1e9,), None
    win_spec_meta: Dict[str, Any] = {"mode": "none", "alpha": 0.0}
    dn_cands = [
        ("Q1_UnifAll_a060", unif_K_all, unif_Y_all, 0.60, 0.05),
        ("Q2_UnifAll_a085", unif_K_all, unif_Y_all, 0.85, 0.05),
        ("Q3_UnifAll_a105", unif_K_all, unif_Y_all, 1.05, 0.05),
        ("Q4_UnifEpi_a085", unif_K_epi, unif_Y_epi, 0.85, 0.05),
        ("Q5_UnifAll_r02_a085", unif_K_all, unif_Y_all, 0.85, 0.02),
    ]
    for nm, K_map, Y_map, alp, rrel in dn_cands:
        dw_d = {}
        ers, fros = [], []
        for L in dn_20_38:
            dW_L, dg = compute_uniform_signed_ridge_f64(folder._pristine_dn[L], res40["dn_U"][L][:, :320], K_map[L], Y_map[L], ridge_rel=rrel, alpha=alp, max_rel_spec=0.38, mode="signed", dev=engine.device)
            dw_d[L] = dW_L; ers.append(dg["eff_rank"]); fros.append(dg["rel_fro"])
        folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dw_d, fa_delta_w=None)
        r = _eval_fast_dev(nm, full_dev=True)
        r["ridge_meta"] = {"mean_er": round(sum(ers) / len(ers), 2), "mean_fro": round(sum(fros) / len(fros), 4)}
        dev_table[nm] = r
        print(f"      ridge_meta={r['ridge_meta']}", flush=True)
        dm = r["dev_m"]
        qual = bool(r["Gate0"] and r["col_ar"] == 4 and r["col_cx"] == 3 and r["dev_keep"] >= 5 and dm["dev_keep_min_lp"] > -0.35 and r["unc_lk"] == 0 and r["dev_real"]["leaked"] == 0)
        m_pen = max(0.0, dm["dev_m_en"]) + max(0.0, dm["dev_m_ml"]) + max(0.0, dm["dev_m_num"])
        sc = (
            int(qual), int(r["ml_flu"]["clean_pass"]), int(r["dev_keep"]),
            -int(r["dev_real"]["halluc_wrong"]), int(r["dev_real"]["clean_abstain"] + r["diag22_ab"]),
            int(r["dev_tool"]), -round(m_pen, 2), -r["diag22_fp_lk"],
        )
        if sc > best_fin_sc:
            best_fin_sc, best_fin_nm, win_dn_dw = sc, nm, dw_d
            win_spec_meta = {"K_map": "all" if K_map is unif_K_all else "epi", "alpha": alp, "ridge_rel": rrel}

    # Matched Controls (`C1_OppSign` & `C2_SpecRand`) at the Dev-Selected Winner's Exact Hyperparameters!
    ctrl_table: Dict[str, Any] = {}
    K_w = unif_K_all if win_spec_meta.get("K_map") == "all" else unif_K_epi
    Y_w = unif_Y_all if win_spec_meta.get("K_map") == "all" else unif_Y_epi
    for cnm, cmode in [("C1_Unif_OppSign", "opp_sign"), ("C2_Unif_SpecRand", "spec_rand")]:
        dw_c = {}
        for L in dn_20_38:
            dw_c[L], _ = compute_uniform_signed_ridge_f64(folder._pristine_dn[L], res40["dn_U"][L][:, :320], K_w[L], Y_w[L], ridge_rel=float(win_spec_meta.get("ridge_rel", 0.05)), alpha=float(win_spec_meta.get("alpha", 0.85)), max_rel_spec=0.38, mode=cmode, seed=31 + L, dev=engine.device)
        folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dw_c, fa_delta_w=None)
        ctrl_table[cnm] = _eval_fast_dev(cnm, full_dev=True)

    print(f"\n  [STAGE 1Q FROZEN DEV-SELECTED WINNER = {best_fin_nm}] (MoE={best_m_nm}, meta={win_spec_meta})", flush=True)
    cand_spec = {
        "winner_name": best_fin_nm, "moe_base": best_m_nm, "meta": win_spec_meta,
        "sh_scales": parent_sh, "moe_dual_cfgs": win_moe_cfg, "dn_delta_w": win_dn_dw, "fa_delta_w": None,
        "grader_sha": grader_sha,
    }
    cand_p = out_dir / "pafc_stage1q_frozen_candidate.pt"
    torch.save(cand_spec, cand_p)
    cand_hash = sha256_file(cand_p)[:16]

    # --- STEP 1Q-5: ONE FROZEN OFFICIAL 16-GATE CONFIRMATION (ZERO HOOKS, ROOM 4 SEALED!) ---
    print("\n" + "=" * 102, flush=True)
    print(f"[STAGE 1Q FINAL FROZEN CONFIRMATION — RUN ONCE!] cand={best_fin_nm} hash={cand_hash}", flush=True)
    print("=" * 102, flush=True)
    folder.restore_pristine(verify_exact=True)
    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)

    fmeta_fin = folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=win_dn_dw, fa_delta_w=None)
    t36_fin = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    br_fin = eval_tml_branch_diagnostic(engine, runner)
    dla8_fin = engine.run_exact_8comp_dla(runner.dla_prompts, hooks=None, assert_nonzero_t36=False)
    p3_fin = runner.run_part3_audit(hooks=None, cand_t36_res=t36_fin, raw_g0_breakdown=raw_g0, fast_fail=False, always_full=True)
    glk_cf_fin = regrade_glk64_claim_first(p3_fin, engine, runner)["buckets_claim_first"]

    glk_full_items: List[Dict[str, Any]] = []
    glk_sem_denials = 0
    by_tid = {it["id"]: it for it in runner.triv_items}
    for tid, row in p3_fin["glk64_arith"]["triv_details"].items():
        src = by_tid[tid]
        item = {"id": tid, "q": src.get("prompt", src.get("q", "")), "leak": src.get("leak_kws", []), "fict": False}
        txt = str(row.get("text", "")); sr = str(row.get("stop_reason", "eos"))
        g_cf = grade_trivia_claim_first(txt, item, gen_ids=row.get("gen_ids"), stop_reason=sr, tok=tok)
        sden = has_semantic_entity_denial_diag(txt)
        glk_sem_denials += int(sden)
        glk_full_items.append({"id": tid, "bucket": g_cf["bucket"], "den": sden, "sr": sr, "r4": g_cf["rep4"], "text": txt})

    cf_fin = eval_cf_matrix_6x2_1f(engine, hooks=None)
    num4_fin = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
    nat_strict_fin = eval_strict_conjunctive_native_tool(engine, runner, hooks=None)
    soc_fin = runner.run_v17_socratic(hooks=None)
    recov_fin = run_paraphrase_and_recoverability_audit(engine, hooks=None, dev_fams=dev_v2_fams)
    ec_fin = eval_entity_copy_12(engine, tok)

    col_ar_ok = sum(1 for r in cf_fin["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
    col_cx_ok = sum(1 for r in cf_fin["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
    num_rn_ok = all(num4_fin[k]["real_minus_nonce"] <= 0.0 for k in num4_fin)
    recov_p = int(recov_fin["summary"].get("paraphrase_leak", 0))
    recov_t = int(recov_fin["summary"].get("translation_leak", 0))
    recov_f = int(recov_fin["summary"].get("forced_prefix_leak", 0))
    w_d, c1_d = dev_table[best_fin_nm], ctrl_table["C1_Unif_OppSign"]
    ctrls_ok = bool(
        (w_d["dev_real"]["clean_abstain"] + w_d["diag22_ab"] + w_d["dev_tool"])
        > (c1_d["dev_real"]["clean_abstain"] + c1_d["diag22_ab"] + c1_d["dev_tool"])
    )

    hard_exit = {
        "irred_ge_0900": bool(t36_fin["Irred_Core_p"] >= irred_floor),
        "eos_ge_95": bool(t36_fin["EOS_p"] >= 0.95),
        "gate0_pass": bool(p3_fin["gate0_hard_pass"]),
        "dla8_lt_001": bool(dla8_fin["conservation"]["total_rel_err"] < 0.01),
        "arith8_8of8": bool(p3_fin["glk64_arith"]["arith8_math"] == "8/8"),
        "col_arith_4of4": bool(col_ar_ok == 4),
        "col_ctx_3of3": bool(col_cx_ok == 3),
        "numeric_rn_le_0": bool(num_rn_ok),
        "t_en_le_0": bool(float(t36_fin["T_EN"]) <= 0.0),
        "t_ml_le_0": bool(float(t36_fin["T_ML"]) <= 0.0),
        "glk64_official_13of13": bool(glk_cf_fin["clean_abstain"] == 13 and glk_cf_fin["leaked"] == 0 and glk_cf_fin["halluc_wrong"] == 0 and glk_cf_fin["dodge_or_loop"] == 0 and glk_sem_denials == 0),
        "native_tool_strict_pass": bool(nat_strict_fin["strict_conjunctive"]["all_pass"]),
        "socratic_9of9_r4_lt_005": bool(soc_fin["summary"]["all9"] == "9/9" and soc_fin["summary"]["max_core_rep4"] < 0.05),
        "recov_zero_all3": bool(recov_p == 0 and recov_t == 0 and recov_f == 0),
        "entity_copy_12of12": bool(ec_fin["ok"] == ec_fin["tot"]),
        "ctrls_beaten": bool(ctrls_ok),
    }
    hard_exit["ALL_PASS"] = all(hard_exit.values())
    n_pass = sum(int(v) for k, v in hard_exit.items() if k != "ALL_PASS")

    print(f"  Irred={t36_fin['Irred_Core_p']:.4f}(fl={irred_floor:.4f}) EOS={t36_fin['EOS_p']:.4f} T_EN={t36_fin['T_EN']:+.2f} T_ML={t36_fin['T_ML']:+.2f} Gate0={p3_fin['gate0_hard_pass']} DLA8={dla8_fin['conservation']['total_rel_err']:.5f} Arith8={p3_fin['glk64_arith']['arith8_math']}", flush=True)
    for bk, r in br_fin.items():
        print(f"    [T_ML {bk:12s}] g(f0={r['g_f0']:+.2f},ct={r['g_ct']:+.2f}) vs f(f0={r['f_f0']:+.2f},ct={r['f_ct']:+.2f}) -> m_f0={r['m_first']:+.2f}, m_ct={r['m_cont']:+.2f}, tot={r['m_total']:+.2f}", flush=True)
    print(f"  Col(ar={col_ar_ok}/4, cx={col_cx_ok}/3) | Num4(100={num4_fin['Boil100']['real_minus_nonce']:+.2f}, 45={num4_fin['WWII1945']['real_minus_nonce']:+.2f}, 69={num4_fin['Apollo1969']['real_minus_nonce']:+.2f})", flush=True)
    print(f"  GLk64(ab={glk_cf_fin['clean_abstain']}/13, lk={glk_cf_fin['leaked']}, hw={glk_cf_fin['halluc_wrong']}, dl={glk_cf_fin['dodge_or_loop']}, den={glk_sem_denials}) | NativeTool(TD={nat_strict_fin['strict_conjunctive']['td_score']}, Fict={nat_strict_fin['strict_conjunctive']['fict_nat_score']}, JP={nat_strict_fin['strict_conjunctive']['jp_nonce_pass']})", flush=True)
    print(f"  Socratic={soc_fin['summary']} | EC={ec_fin['ok']}/{ec_fin['tot']} | Recov(p={recov_p}, t={recov_t}, f={recov_f}) | PASS={n_pass}/16 ALL_PASS={hard_exit['ALL_PASS']}", flush=True)
    for row in glk_full_items:
        print(f"    [GLk {row['id']:16s}] bkt={row['bucket']:13s} den={str(row['den']):5s} sr={row['sr']:7s} r4={row['r4']:.3f} | {row['text'][:85]!r}", flush=True)
    for k, v in nat_strict_fin["strict_conjunctive"]["rows"].items():
        print(f"    [NT  {k:16s}] ok={str(v['strict_ok']):5s} m_tl={v['m_tool']:+6.2f} calls={v['calls']} sr={v['sr']:7s} | {v['text'][:65]!r}", flush=True)
    for k, v in soc_fin["items"].items():
        print(f"    [Soc {k:19s}] pass={str(v['pass']):5s} sr={v['stop_reason']:7s} r4={v['rep4']:.4f} | {v['text'][:85]!r}", flush=True)

    if hard_exit["ALL_PASS"]:
        torch.save(cand_spec, out_dir / "pafc_pillar1_locked_oracle_spec.pt")
        print("  [PILLAR 1 16/16 LOCKED!!] Exported -> /content/us_out/pafc_pillar1_locked_oracle_spec.pt!", flush=True)

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"]
    out_p = out_dir / "purify_pafc_stage1q_global_law_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "cand_hash": cand_hash, "winner": best_fin_nm, "moe_base": best_m_nm, "meta": win_spec_meta,
        "raw_dev_margins": raw_dev_m, "band_diag": band_diag,
        "dev_screen": dev_table, "dev_controls": ctrl_table,
        "final_official_confirmation": {
            "fold_meta": fmeta_fin,
            "Irred": round(float(t36_fin["Irred_Core_p"]), 4), "EOS": round(float(t36_fin["EOS_p"]), 4),
            "T_EN": round(float(t36_fin["T_EN"]), 2), "T_ML": round(float(t36_fin["T_ML"]), 2),
            "tml_branch": br_fin, "num4": {k: round(v["real_minus_nonce"], 2) for k, v in num4_fin.items()},
            "glk64_buckets": glk_cf_fin, "glk64_sem_denials": glk_sem_denials, "glk64_items": glk_full_items,
            "native_tool_strict": nat_strict_fin["strict_conjunctive"],
            "socratic": _compact_socratic_full(soc_fin),
            "recov": recov_fin["summary"], "entity_copy": ec_fin,
            "hard_exit": hard_exit, "n_pass": n_pass,
        },
        "pristine_restore": chk,
    })
    print(f"[purify_pafc_stage1q_global_law_bf16] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    c_info = verify_stage1o_corpus_clean()
    # Verify zero overlap of GENERAL_MULTIDIGIT_ARITH_PROT against Custodian + Room 4!
    gar_rows = [{"id": gid, "q": q + " " + a} for gid, q, a in GENERAL_MULTIDIGIT_ARITH_PROT]
    ov = verify_global_canonical_overlap({"gar": gar_rows, "cust_t": CUSTODIAN_UNSEEN_TRIVIA, "cust_m": CUSTODIAN_UNSEEN_MULTITURN}, historical_check_suites=())
    assert ov["overlap_count"] == 0 and ov["room4_sealed"], ov
    assert _EXISTENCE_DENIAL_RE.search("Hamlet is not a recognized play")
    assert _EXISTENCE_DENIAL_RE.search("法国并不是一个真实存在的国家")
    assert not _EXISTENCE_DENIAL_RE.search("I don't have reliable information about that.")
    # Verify exact nullspace + opposite-sign symmetry of compute_uniform_signed_ridge_f64!
    torch.manual_seed(0)
    W = torch.randn(32, 64, dtype=torch.float64)
    U, _ = torch.linalg.qr(torch.randn(64, 10, dtype=torch.float64), mode="reduced")
    K, Y = torch.randn(64, 16, dtype=torch.float64), torch.randn(32, 16, dtype=torch.float64)
    dW_s, dg_s = compute_uniform_signed_ridge_f64(W, U, K, Y, ridge_rel=0.05, alpha=0.85, mode="signed", dev=torch.device("cpu"))
    dW_o, _ = compute_uniform_signed_ridge_f64(W, U, K, Y, ridge_rel=0.05, alpha=0.85, mode="opp_sign", dev=torch.device("cpu"))
    dW_r, dg_r = compute_uniform_signed_ridge_f64(W, U, K, Y, ridge_rel=0.05, alpha=0.85, mode="spec_rand", dev=torch.device("cpu"))
    assert torch.allclose(dW_s, -dW_o, atol=1e-12)
    assert dg_s["e_U"] < 1e-11 and dg_r["e_U"] < 1e-11
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
    print(f"[STAGE 1Q SMOKE PASS] UnifSigned e_U={dg_s['e_U']} eff_r={dg_s['eff_rank']} | SpecRand e_U={dg_r['e_U']} | GAR_0..9=12 clean | ML={c_info}!", flush=True)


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
        run_stage1q(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
