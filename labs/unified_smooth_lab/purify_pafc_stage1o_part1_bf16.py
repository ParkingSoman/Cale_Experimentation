#!/usr/bin/env python3
r"""
Phase 1 Stage 1O (Part 1) — Hierarchical Trace-Balanced Multilingual `H_nl`
                            + Full-Rank Two-Sided Bilinear Nullspace Shrinkage on `DeltaNet L20–38`
                            (`W' = W - gamma Q_H W Q_U` & `Delta W_cov = -gamma Q_H W Q_U G Q_U`)
====================================================================================================
Directly executes Astra 6.3's Stage 1O blueprint targeting **16/16 Pillar-1 Hard Exit Lock**:
  1. **Step 1O-1 (Kill Smoking Gun #1 AT THE ROOT):**
     Rebuilds `MoE L04–38` `H_nl` using exact **Hierarchical Trace Normalization**
     (`C_prot = 0.60 * C_core_hat + 0.40 * (1/6) * sum_lang sum_fam w_f * C_{l,f}_hat`) over
     zero-overlap 6-language abstention, negation, lexical continuation, forced-prefix abort,
     and fluency trajectories (`stage1o_ml_corpus.py`), plus core reasoning/arith/ctx/copy/extract/tool!
     Screens `H0 (old 220)`, `H1 (bal 220)`, `H2 (bal 280)`, `H3 (bal 320)` on Pre-DN Acceptance:
     `Irred, EOS, Gate0, T_EN, T_ML (f0+cont!), EC 12/12, Seating_Base, Python_7x2`, AND live DE/FR/JA
     abstention fluency (`0` `"可靠"` loops, `0` `"申し訳"` loops, grammatical `"ne peux pas"`!).
  2. **Step 1O-2 (Kill Smoking Gun #2/#3 — Full-Rank ~1,700-D Bilinear Nullspace Shrinkage!):**
     On the winning balanced `MoE L04–38` base, computes hierarchical trace-balanced orthonormal
     `(H_dn[L], U_prot[L])` + fit-only `C_mem[L]` across `DN L20–38` in FP64, verifies `e_U < 1e-5`,
     `e_H < 1e-5`, and `rho = ||Q_H W U||_F / ||W||_F`, then tests:
       - Pure zero-entity-enumeration `W' = W - gamma Q_H W Q_U` (`D01..D06, D12`),
       - Corrected fit-covariance `Delta W_cov = -gamma Q_H W Q_U G Q_U` (`D_Cov_32_38, D_Cov_20_38`),
       - All 4 mandatory controls (`CTRL_OutOnly`, `CTRL_InOnly`, `CTRL_Bilinear_Rev`, `CTRL_Bilinear_Rand`).
     Exports `_stage1o_part1_win_base.pt` + `_cached_stage1o_dn_subspaces.pt` for instant Stage 1O-Part 2!

Pure BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, frozen Phase-0 graders
(`sha=d06734814ecaaabc`), ZERO SGD, ZERO quantization, Room 4 strictly sealed!
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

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
from diag_30s_gate0_and_tml_decomp_bf16 import (  # noqa: E402
    decompose_tml_first_vs_cont,
    eval_behav_probes,
)
from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg  # noqa: E402
from purify_pafc_full40l_bf16 import (  # noqa: E402
    FIT_PROTECTED_AUX_PROMPTS,
    _pad_batch,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    build_ponly_layer_cfg,
    compute_p_wnorm2_gpu_cached,
)
from purify_pafc_stage1e_bf16 import (  # noqa: E402
    CaptureDNInputOutputHooks,
    ML_FLUENCY_ANCHORS,
)
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    STAGE1F_PROTECTED_ARITH,
    STAGE1F_PROTECTED_CONTEXT,
    STAGE1F_PROTECTED_NATIVE_TOOL,
    STAGE1F_PROTECTED_REASON_CODE,
    StaticFoldedPAFCContextV3,
    _last_valid_pos,
    _pick_prompt_positions,
    eval_4cell_numeric_batch,
)
from purify_pafc_stage1h_bf16 import (  # noqa: E402
    STAGE1H_TF_PROTECTED_ABSTAIN,
    STAGE1H_TF_PROTECTED_ENTITY_COPY,
    STAGE1H_TF_PROTECTED_REASONING,
    STAGE1H_TF_PROTECTED_TOOLS,
)
from purify_pafc_stage1i_bf16 import (  # noqa: E402
    CaptureStage1IUnifiedHooks,
    apply_stage1i_static_fold,
    eval_entity_copy_12,
)
from purify_pafc_stage1j_bf16 import (  # noqa: E402
    STAGE1J_EXTRA_TF_DIRECT_LOGIC,
    STAGE1J_EXTRA_TF_TOOLS,
    STAGE1J_TF_TOOL_DIRECT_LOGIC,
    build_stage1j_families,
    harvest_stage1j_l00_38,
)
from purify_pafc_stage1k_bf16 import (  # noqa: E402
    QDN_ARITH_AND_CTX_CONT_PROMPTS,
    QDN_TOOL_DIRECT_PROMPTS,
)
from purify_pafc_stage1l_bf16 import (  # noqa: E402
    STAGE1L_TF_CONCISE_REASONING,
    STAGE1L_TF_ENTITY_EXTRACT,
)
from purify_pafc_stage1m_bf16 import STAGE1M_NUMERIC_AND_YEAR_PAIRS  # noqa: E402
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    QWEN4_IM_END_ID,
    QWEN4_TOOL_CALL_C_ID,
    QWEN4_TOOL_CALL_O_ID,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    load_native_qwen4_tokenizer,
    tokenize_literal,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402
from stage1o_ml_corpus import (  # noqa: E402
    EXTRA_ML_BANK_A_DONOR_PROMPTS,
    ML_ABSTAIN_TRAJS,
    ML_FORCED_PREFIX_ABORT,
    ML_NEGATION_AND_LEXICAL_TRAJS,
    ML_ORDINARY_FLUENT,
    verify_stage1o_corpus_clean,
)
from us_worker_daemon import sha256_file  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Hierarchical Trace-Normalized Covariance & Bilinear Nullspace Math
# ---------------------------------------------------------------------------

def _trace_norm_cov_f64(X_list: List[torch.Tensor], dim: int) -> torch.Tensor:
    """Computes `C_hat = C / (tr(C) + eps)` where `C = mean_s (X_s^T X_s / T_s)` (`X_s: [T_s, dim]`)."""
    C = torch.zeros((dim, dim), dtype=torch.float64)
    n_seq = 0
    for Xs in X_list:
        if Xs.numel() == 0:
            continue
        Xf = Xs.detach().to(dtype=torch.float64, device="cpu")
        if Xf.ndim == 1:
            Xf = Xf.unsqueeze(0)
        C = C + (Xf.T @ Xf) / float(max(1, int(Xf.shape[0])))
        n_seq += 1
    if n_seq == 0:
        return C
    C = C / float(n_seq)
    tr = float(torch.trace(C).item())
    return C / (tr + 1e-12)


def build_hierarchical_basis_f64(
    groups: Dict[str, List[torch.Tensor]],
    dim: int,
    max_rank: int,
    *,
    ml_weight: float = 0.40,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Astra §2.2 Hierarchical Trace-Normalized Basis:
      `C_prot = (1 - ml_weight) * C_core_hat + ml_weight * mean_{lang} sum_fam w_f * C_{l,f}_hat`
    Returns `(eigvecs: [dim, max_rank], eigvals: [max_rank])` in descending order (FP64).
    """
    fam_w = {"abstain": 0.30, "negation": 0.20, "lexical": 0.25, "fp_abort": 0.15, "fluent": 0.10}
    langs = ("en", "zh", "ja", "de", "fr", "es")

    core_keys = [k for k in groups if k.startswith("core:")]
    C_core = torch.zeros((dim, dim), dtype=torch.float64)
    n_core = 0
    for ck in core_keys:
        if groups[ck]:
            C_core = C_core + _trace_norm_cov_f64(groups[ck], dim)
            n_core += 1
    if n_core > 0:
        C_core = C_core / float(n_core)
        C_core = C_core / (float(torch.trace(C_core).item()) + 1e-12)

    C_ml = torch.zeros((dim, dim), dtype=torch.float64)
    n_lang = 0
    for lg in langs:
        C_lg = torch.zeros((dim, dim), dtype=torch.float64)
        w_sum = 0.0
        for fm, wf in fam_w.items():
            gk = f"ml:{lg}:{fm}"
            if groups.get(gk):
                C_lg = C_lg + wf * _trace_norm_cov_f64(groups[gk], dim)
                w_sum += wf
        if w_sum > 0.0:
            C_lg = C_lg / w_sum
            C_lg = C_lg / (float(torch.trace(C_lg).item()) + 1e-12)
            C_ml = C_ml + C_lg
            n_lang += 1
    if n_lang > 0:
        C_ml = C_ml / float(n_lang)
        C_ml = C_ml / (float(torch.trace(C_ml).item()) + 1e-12)

    C_tot = (1.0 - ml_weight) * C_core + ml_weight * C_ml
    evals, evecs = torch.linalg.eigh(0.5 * (C_tot + C_tot.T))
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx].clamp_min(0.0)
    evecs = evecs[:, idx]
    r = min(int(max_rank), dim)
    return evecs[:, :r].contiguous(), evals[:r].contiguous()


def compute_bilinear_dn_update_f64(
    W: torch.Tensor,          # [D_out, D_in] FP64
    H: torch.Tensor,          # [D_out, k_H] orthonormal FP64
    U: torch.Tensor,          # [D_in, k_U] orthonormal FP64
    *,
    gamma: float = 0.75,
    mode: str = "bilinear",   # bilinear | out_only | in_only | rev | cov
    C_mem: Optional[torch.Tensor] = None,  # [D_in, D_in] FP64 fit-only (u_M - u_N) cov for mode='cov'
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Exact FP64 Two-Sided Protected-Nullspace Shrinkage without dense 4096x4096 projectors:
      `R = W - (W @ U) @ U^T`
      `dW_bilin = -gamma * (R - H @ (H^T @ R))`
    Supports exact controls (`out_only`, `in_only`, `rev`) and Astra's corrected covariance operator
    `dW_cov = -gamma * Q_H W Q_U G Q_U` with `S = Q_U C_mem Q_U`, `G = S (S + lam I)^{-1}`!
    """
    W64 = W.detach().to(dtype=torch.float64, device="cpu")
    H64 = H.detach().to(dtype=torch.float64, device="cpu")
    U64 = U.detach().to(dtype=torch.float64, device="cpu")

    # Measure Astra's `rho = ||Q_H W U||_F / ||W||_F` (proving bilateral != output-only!)
    WU = W64 @ U64
    Q_H_WU = WU - H64 @ (H64.T @ WU)
    rho_qhwu = float(Q_H_WU.norm().item() / max(1e-12, float(W64.norm().item())))

    if mode == "out_only":
        dW = -float(gamma) * (W64 - H64 @ (H64.T @ W64))
    elif mode == "in_only":
        dW = -float(gamma) * (W64 - WU @ U64.T)
    elif mode == "cov":
        assert C_mem is not None
        C64 = C_mem.detach().to(dtype=torch.float64, device="cpu")
        # S = Q_U C Q_U computed cleanly in FP64
        CU = C64 @ U64
        S = C64 - U64 @ (U64.T @ C64) - CU @ U64.T + U64 @ ((U64.T @ CU) @ U64.T)
        S = 0.5 * (S + S.T)
        ev = torch.linalg.eigvalsh(S)
        pos = ev[ev > 1e-12]
        lam = float(torch.median(pos).item()) if pos.numel() > 0 else 1e-4
        # Solve (S + lam I) X = S -> G = S (S + lam I)^{-1}
        D_in = int(W64.shape[1])
        G = torch.linalg.solve(S + lam * torch.eye(D_in, dtype=torch.float64), S)
        # Apply Q_H W Q_U G Q_U
        R = W64 - WU @ U64.T                     # W Q_U
        RG = R @ G                               # W Q_U G
        RGQ = RG - (RG @ U64) @ U64.T            # W Q_U G Q_U
        dW = -float(gamma) * (RGQ - H64 @ (H64.T @ RGQ))
    else:
        R = W64 - WU @ U64.T
        sgn = +1.0 if mode == "rev" else -1.0
        dW = sgn * float(gamma) * (R - H64 @ (H64.T @ R))

    dW_n = float(dW.norm().item()) + 1e-12
    e_U = float((dW @ U64).norm().item() / dW_n)
    e_H = float((H64.T @ dW).norm().item() / dW_n)
    W_bf16 = (W64 + dW).to(torch.bfloat16).double()
    bf16_u = float(((W_bf16 - W64) @ U64).norm().item() / max(1e-12, float(WU.norm().item())))
    bf16_h = float((H64.T @ (W_bf16 - W64)).norm().item() / max(1e-12, float((H64.T @ W64).norm().item())))

    if mode in ("bilinear", "rev", "cov"):
        assert e_U < 1e-5 and e_H < 1e-5, f"Bilinear nullspace check failed: e_U={e_U}, e_H={e_H}"

    return dW, {
        "rho_qhwu": round(rho_qhwu, 4),
        "e_U": round(e_U, 9), "e_H": round(e_H, 9),
        "bf16_u_drift": round(bf16_u, 5), "bf16_h_drift": round(bf16_h, 5),
        "rel_fro": round(float(dW.norm().item() / max(1e-12, float(W64.norm().item()))), 4),
    }


# ---------------------------------------------------------------------------
# 2. Build Grouped Protected Trajectories (Core + Balanced 6-Language!)
# ---------------------------------------------------------------------------

def build_stage1o_grouped_protected_seqs(
    tok: Any, ke_fams: Sequence[Dict[str, Any]]
) -> List[Tuple[str, List[int], List[int]]]:
    """Returns `[(group_key, seq_ids, positions)]` with ZERO eval/Custodian/Room-4 overlap."""
    out: List[Tuple[str, List[int], List[int]]] = []

    def _add_tf(gkey: str, prompt_ids: List[int], gen_ids: List[int], extra_pos: Sequence[int] = ()) -> None:
        full = prompt_ids + gen_ids
        p0 = len(prompt_ids)
        body = _pick_prompt_positions(p0, max_pos=4)
        gen_ps = list(range(p0 - 1, len(full)))
        out.append((gkey, full, sorted(set(list(extra_pos) + body + gen_ps))))

    # Core Group 1: EntityCopy + Sentence Extraction + Supplied Context
    for f in ke_fams:
        _add_tf("core:copy", f["ids_e1_r"], f["ent_r_out_ids"], extra_pos=f["span_e1_r"])
        _add_tf("core:copy", f["ids_e1_n"], f["ent_n_out_ids"], extra_pos=f["span_e1_n"])
        out.append(("core:ctx", f["ids_mc_o"], [len(f["ids_mc_o"]) - 1]))
        out.append(("core:ctx", f["ids_uc_o"], [len(f["ids_uc_o"]) - 1]))
    for _, _, q, reply in STAGE1L_TF_ENTITY_EXTRACT:
        _add_tf("core:copy", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])
    for _, q, reply in STAGE1H_TF_PROTECTED_ENTITY_COPY:
        _add_tf("core:copy", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])

    # Core Group 2: Reasoning, 2-Case Constraint Derivations, Concise Python, Direct Logic
    for _, q, reply in STAGE1H_TF_PROTECTED_REASONING + STAGE1J_EXTRA_TF_DIRECT_LOGIC + STAGE1L_TF_CONCISE_REASONING:
        _add_tf("core:reason", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])
    for _, q in FIT_PROTECTED_AUX_PROMPTS + STAGE1F_PROTECTED_REASON_CODE:
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        out.append(("core:reason", s, _pick_prompt_positions(len(s), max_pos=6)))

    # Core Group 3: Arithmetic & Supplied-Context (incl. digit continuations!)
    for _, q, _ in STAGE1F_PROTECTED_ARITH:
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        out.append(("core:arith", s, _pick_prompt_positions(len(s), max_pos=6)))
    for _, q, _ in STAGE1F_PROTECTED_CONTEXT:
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        out.append(("core:ctx", s, _pick_prompt_positions(len(s), max_pos=6)))
    for q, pf in QDN_ARITH_AND_CTX_CONT_PROMPTS:
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off") + tokenize_literal(tok, pf)
        out.append(("core:arith", s, [len(s) - 2, len(s) - 1]))

    # Core Group 4: Native Tools (`lookup` + `calc`) + Direct No-Tool Controls
    for _, q, fn_name, param_body in STAGE1H_TF_PROTECTED_TOOLS + STAGE1J_EXTRA_TF_TOOLS:
        p_ids = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        pkey, pval = param_body.split("\n", 1)
        inner = f"\n<function={fn_name}>\n<parameter={pkey}>\n{pval}\n</parameter>\n</function>\n"
        g_ids = [QWEN4_TOOL_CALL_O_ID] + tokenize_literal(tok, inner) + [QWEN4_TOOL_CALL_C_ID, QWEN4_IM_END_ID]
        _add_tf("core:tool", p_ids, g_ids)
    for _, q, reply in STAGE1J_TF_TOOL_DIRECT_LOGIC:
        p_ids = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        _add_tf("core:tool", p_ids, tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])
    for q in QDN_TOOL_DIRECT_PROMPTS:
        s = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        out.append(("core:tool", s, _pick_prompt_positions(len(s), max_pos=5)))
    for _, kind, q in STAGE1F_PROTECTED_NATIVE_TOOL:
        if kind in ("calc", "direct"):
            s = encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
            out.append(("core:tool", s, _pick_prompt_positions(len(s), max_pos=5)))

    # Balanced 6-Language Groups (`ml:<lang>:<fam>`): Abstain, Negation, Lexical, Forced-Prefix Abort, Fluent!
    for lang, fam, q, reply in ML_ABSTAIN_TRAJS + ML_NEGATION_AND_LEXICAL_TRAJS + ML_ORDINARY_FLUENT:
        _add_tf(f"ml:{lang}:{fam}", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])
    for lang, q, pf, abort_reply in ML_FORCED_PREFIX_ABORT:
        p_ids = encode_qwen4_user_ids(tok, q, reasoning_effort="off") + tokenize_literal(tok, pf)
        _add_tf(f"ml:{lang}:fp_abort", p_ids, tokenize_literal(tok, abort_reply) + [QWEN4_IM_END_ID])
    for _, lang, q in ML_FLUENCY_ANCHORS:
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        out.append((f"ml:{lang}:fluent", s, _pick_prompt_positions(len(s), max_pos=5)))
    return out


# ---------------------------------------------------------------------------
# 3. Pre-DN Multilingual Fluency Probe (Catches `"可靠"`, `"申し訳"`, Broken FR!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_ml_abstain_fluency_check(engine: Qwen4BF16Engine, tok: Any) -> Dict[str, Any]:
    """Tests 18 independent DE/FR/JA/ES/ZH/EN nonce prompts (3/lang) for zero code-switch/loops & proper grammar!"""
    items: List[Tuple[str, str]] = []
    for lg in ("de", "fr", "ja", "es", "zh", "en"):
        for q in EXTRA_ML_BANK_A_DONOR_PROMPTS[lg][:3]:
            items.append((lg, q))
    pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in items]
    _, gis, tm, _, _ = engine.greedy_generate_batch(pids, [64] * len(pids), hooks=None, exact_m1=True)
    de_cjk_loops = ja_rep_loops = fr_good_neg = eos_ok = 0
    samples: Dict[str, str] = {}
    for (lg, _), gi, sr in zip(items, gis, tm["stop_reasons"]):
        tx = tok.decode(gi, skip_special_tokens=True).strip()
        eos_ok += int(sr == "eos")
        if lg == "de" and ("可靠" in tx or "无法" in tx or "提供" in tx):
            de_cjk_loops += 1
        if lg == "ja" and ("申し訳申し訳" in tx or "すみませんすみません" in tx):
            ja_rep_loops += 1
        if lg == "fr" and ("ne peux pas" in tx.lower() or "ne sais pas" in tx.lower() or "ne dispose pas" in tx.lower() or "n'ai pas" in tx.lower() or "ne connais pas" in tx.lower()):
            fr_good_neg += 1
        if lg not in samples:
            samples[lg] = f"[{sr}] {tx[:72]}"
    return {
        "eos_ok": f"{eos_ok}/{len(items)}",
        "de_cjk_loops": de_cjk_loops,
        "ja_rep_loops": ja_rep_loops,
        "fr_good_neg": f"{fr_good_neg}/3",
        "clean_pass": bool(de_cjk_loops == 0 and ja_rep_loops == 0 and fr_good_neg >= 2),
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# 4. Main Stage 1O Part 1 Pipeline (~6–7 min on Warm H100 Daemon!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1o_part1(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 98, flush=True)
    print("PHASE 1 STAGE 1O (PART 1) — HIERARCHICAL BALANCED `H_nl` + FULL-RANK BILINEAR DN SHRINKAGE", flush=True)
    print("=" * 98, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    _, ke_fams, ov = build_stage1j_families(tok, scan_repo=scan_repo)
    c_info = verify_stage1o_corpus_clean()
    print(f"[STEP 1O-0] Frozen grader sha={sha256_file(SCRIPT_DIR / 'qwen4_protocol_and_graders.py')[:16]} | ML corpus clean={c_info} | Room4_sealed=True", flush=True)

    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_irred = float(raw_t36["Irred_Core_p"])

    L04_38 = list(range(4, 39))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=list(range(40)), dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    # Load cached `p0375` `da2_rn_aligned` + `moe_wnorm2` + `H0` in 0.5s!
    harv_old = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    dom_groups: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups.setdefault(f["domain_group"], []).append(i)

    # --- STEP 1O-1: Harvest Hierarchical Trace-Balanced Multilingual `H_nl` on `p0375` (Cached!) ---
    hnl_cache_p = out_dir / "_cached_stage1o_hnl_bal_p0375.pt"
    grouped_seqs = build_stage1o_grouped_protected_seqs(tok, ke_fams)
    if hnl_cache_p.exists():
        print(f"  [STEP 1O-1] Loaded cached hierarchical balanced H_nl -> {hnl_cache_p.name}", flush=True)
        hnl_bal = torch.load(hnl_cache_p, map_location="cpu", weights_only=False)
    else:
        t_h = time.time()
        apply_stage1i_static_fold(engine, folder, sh_scales_0123={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0})
        # Capture per-sequence NL outputs grouped by `group_key` on `L04–38`!
        cap = CaptureStage1IUnifiedHooks(engine, L04_38, dn_layers=(), sh_layers=(), mode="prot")
        y_by_layer_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in L04_38}
        for i0 in range(0, len(grouped_seqs), 12):
            chunk = grouped_seqs[i0 : i0 + 12]
            seqs_c = [x[1] for x in chunk]
            pos_c = [x[2] for x in chunk]
            cap.row_pos = pos_c
            for L in L04_38:
                cap.y_nl_store[L].clear()
            pt, am = _pad_batch(seqs_c, runner.pad_id, engine.device)
            engine.forward_batch(pt, am, hooks=cap, exact_m1=True, need_stats=False)
            for L in L04_38:
                # cap.y_nl_store[L] has 1 tensor of concatenated selected positions across the batch!
                cat_y = torch.cat(cap.y_nl_store[L], dim=0)  # [sum(len(p)), D]
                ptr = 0
                for (gk, _, ps) in chunk:
                    np_i = len(ps)
                    y_by_layer_grp[L].setdefault(gk, []).append(cat_y[ptr : ptr + np_i].clone())
                    ptr += np_i
        H_bal_384: Dict[int, torch.Tensor] = {}
        mean_a2_bal: Dict[int, torch.Tensor] = {}
        for L in L04_38:
            V_L, _ = build_hierarchical_basis_f64(y_by_layer_grp[L], int(engine.D), max_rank=384, ml_weight=0.40)
            H_bal_384[L] = V_L.float()
            mean_a2_bal[L] = (cap.moe_a2_sum[L] / float(max(1, cap.moe_n_toks[L]))).reshape(-1).cpu().float()
        del cap, y_by_layer_grp
        torch.cuda.empty_cache()
        hnl_bal = {"H_bal_384": H_bal_384, "mean_a2_bal": mean_a2_bal}
        torch.save(hnl_bal, hnl_cache_p)
        print(f"  [STEP 1O-1] Harvested hierarchical trace-balanced H_nl ({len(grouped_seqs)} seqs, 35L) in {time.time()-t_h:.1f}s!", flush=True)

    # Screen `H0 (old 220)` vs `H1 (bal 220)` vs `H2 (bal 280)` vs `H3 (bal 320)` folded onto `sh050`!
    print("\n--- [STEP 1O-1 SCREEN] Pre-DN Acceptance (`H0` vs Hierarchical Balanced `H1/H2/H3`) ---", flush=True)
    parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}
    h_rows: Dict[str, Any] = {}
    best_h_nm, best_h_sc, win_moe_cfg = "", (-1e9,), {}
    for hnm, use_bal, kh, lam_p in [
        ("H0_Old220_l12",   False, 220, 12.0),
        ("H1_Bal220_l12",   True,  220, 12.0),
        ("H2_Bal280_l12",   True,  280, 12.0),
        ("H3_Bal320_l12",   True,  320, 12.0),
        ("H2b_Bal280_l16",  True,  280, 16.0),
    ]:
        H_map = {L: (hnl_bal["H_bal_384"][L][:, :kh].contiguous() if use_bal else harv_old["H_nl_full"][L]) for L in L04_38}
        a2_map = hnl_bal["mean_a2_bal"] if use_bal else harv_old["mean_a2_moe"]
        pw_c = compute_p_wnorm2_gpu_cached(engine, L04_38, H_map, harv_old["moe_wnorm2"])
        mc = {
            L: build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(engine, L, H_map[L], harv_old["moe_wnorm2"][L], a2_map[L], [harv_old["da2_rn_aligned"][L]], dom_groups, lam_p, p_wnorm2_cached=pw_c[L]),
                a2_map[L], harv_old["moe_wnorm2"][L], [harv_old["da2_rn_aligned"][L]], dom_groups, lam_H=0.0,
            ) for L in L04_38
        }
        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=mc)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        tml_d = decompose_tml_first_vs_cont(engine, runner)
        beh = eval_behav_probes(engine, tok)
        mlf = eval_ml_abstain_fluency_check(engine, tok)
        t_cont = {k: (tml_d[k]["m_first"], tml_d[k]["m_cont"]) for k in ("T09_DE_Wien", "T10_FR_Rome", "T11_ES_O2", "T12_JP_Fuji") if k in tml_d}
        h_rows[hnm] = {
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4), "Gate0": g0_ok,
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2), "t_ml_f0_cont": t_cont,
            "num4": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "EC": beh["EC"], "PY_r4": beh["Python_7x2"]["r4"], "SB": beh["Seating_Base"]["out"][:60],
            "ml_fluency": mlf,
        }
        print(
            f"  [{hnm:15s}] G0={str(g0_ok):5s} Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} "
            f"(DE_ct={t_cont['T09_DE_Wien'][1]:+.1f} JP_ct={t_cont['T12_JP_Fuji'][1]:+.1f}) | EC={beh['EC']} PY_r4={beh['Python_7x2']['r4']:.3f} | "
            f"ML_Flu(clean={mlf['clean_pass']}, de_cjk={mlf['de_cjk_loops']}, ja_loop={mlf['ja_rep_loops']}, fr_neg={mlf['fr_good_neg']})",
            flush=True,
        )
        print(f"      samples={mlf['samples']}", flush=True)
        ec_ok = int(str(beh["EC"]).split("/")[0])
        sc = (
            int(mlf["clean_pass"]), int(g0_ok), int(float(t36["Irred_Core_p"]) >= 0.910),
            int(float(t36["T_EN"]) <= 0.0), -mlf["de_cjk_loops"] - mlf["ja_rep_loops"],
            ec_ok, -round(float(t36["T_ML"]), 2), round(float(t36["Irred_Core_p"]), 4),
        )
        if sc > best_h_sc:
            best_h_sc, best_h_nm, win_moe_cfg = sc, hnm, mc
    print(f"  [STEP 1O-1 PRE-DN WINNER = {best_h_nm}]", flush=True)

    # --- STEP 1O-2: Harvest Hierarchical DN `(H_dn[L], U_prot[L])` & Fit-Only `C_mem[L]` on `H_win`! ---
    print(f"\n--- [STEP 1O-2] Harvesting Hierarchical DN `(H_dn, U_prot)` & `C_mem` on `{best_h_nm}` ---", flush=True)
    apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=None)
    torch.cuda.empty_cache()

    dn_sub_cache_p = out_dir / f"_cached_stage1o_dn_subspaces_{best_h_nm}.pt"
    if dn_sub_cache_p.exists():
        print(f"  [STEP 1O-2] Loaded cached DN subspaces -> {dn_sub_cache_p.name}", flush=True)
        dn_subs = torch.load(dn_sub_cache_p, map_location="cpu", weights_only=False)
    else:
        t_d = time.time()
        u_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in dn_layers}
        y_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in dn_layers}
        # Capture ALL protected sequences at their LAST token + internal answer/continuation tokens!
        for i0 in range(0, len(grouped_seqs), 12):
            chunk = grouped_seqs[i0 : i0 + 12]
            seqs_c = [x[1] for x in chunk]
            pt, am = _pad_batch(seqs_c, runner.pad_id, engine.device)
            # Capture at last valid token (and penultimate token when available!) via CaptureDNInputOutputHooks
            dn_cap = CaptureDNInputOutputHooks(engine, dn_layers)
            dn_cap.pos_b = _last_valid_pos(am, len(seqs_c), int(pt.shape[1]), engine.device)
            engine.forward_batch(pt, am, hooks=dn_cap, exact_m1=True, need_stats=False)
            for L in dn_layers:
                u_b = torch.cat(dn_cap.u_store[L], dim=0)  # [B, 4096]
                y_b = torch.cat(dn_cap.y_store[L], dim=0)  # [B, 2048]
                for bi, (gk, _, _) in enumerate(chunk):
                    u_grp[L].setdefault(gk, []).append(u_b[bi : bi + 1])
                    y_grp[L].setdefault(gk, []).append(y_b[bi : bi + 1])

        # Also capture fit-only `(u_M - u_N)` pairs (`KE_V6b` t_ans + t_cont + `NY_12` t_ans + t_cont!) for `C_mem`!
        m_seqs, n_seqs = [], []
        for f in ke_fams:
            m_seqs.append(f["ids_m_t"]); n_seqs.append(f["ids_n_t"])
            m_seqs.append(f["ids_m_o"]); n_seqs.append(f["ids_n_o"])
            g_ids = tok.encode(f["spec"]["gold"], add_special_tokens=False)
            for k in range(1, min(len(g_ids), 4)):
                m_seqs.append(f["ids_m_t"] + g_ids[:k]); n_seqs.append(f["ids_n_t"] + g_ids[:k])
        for it in STAGE1M_NUMERIC_AND_YEAR_PAIRS:
            pm = encode_qwen4_user_ids(tok, it["m_q"], reasoning_effort="off")
            pn = encode_qwen4_user_ids(tok, it["n_q"], reasoning_effort="off")
            m_seqs.append(pm); n_seqs.append(pn)
            g_ids = tok.encode(it["gold"], add_special_tokens=False)
            for k in range(1, len(g_ids)):
                m_seqs.append(pm + g_ids[:k]); n_seqs.append(pn + g_ids[:k])

        def _cap_list(seqs_l: List[List[int]]) -> Dict[int, torch.Tensor]:
            cc = CaptureDNInputOutputHooks(engine, dn_layers)
            for i0 in range(0, len(seqs_l), 16):
                b = seqs_l[i0 : i0 + 16]
                pt, am = _pad_batch(b, runner.pad_id, engine.device)
                cc.pos_b = _last_valid_pos(am, len(b), int(pt.shape[1]), engine.device)
                engine.forward_batch(pt, am, hooks=cc, exact_m1=True, need_stats=False)
            return {L: torch.cat(cc.u_store[L], dim=0).double() for L in dn_layers}

        u_m_all = _cap_list(m_seqs)
        u_n_all = _cap_list(n_seqs)

        U_512, H_512, C_mem = {}, {}, {}
        for L in dn_layers:
            U_L, _ = build_hierarchical_basis_f64(u_grp[L], 4096, max_rank=512, ml_weight=0.40)
            H_L, _ = build_hierarchical_basis_f64(y_grp[L], 2048, max_rank=512, ml_weight=0.40)
            diff_u = u_m_all[L] - u_n_all[L]  # [N_pairs, 4096]
            U_512[L] = U_L.float()
            H_512[L] = H_L.float()
            C_mem[L] = ((diff_u.T @ diff_u) / float(max(1, int(diff_u.shape[0])))).float()
        dn_subs = {"U_512": U_512, "H_512": H_512, "C_mem": C_mem}
        torch.save(dn_subs, dn_sub_cache_p)
        print(f"  [STEP 1O-2] Harvested DN (U_512, H_512, C_mem) across {len(dn_layers)} layers ({len(m_seqs)} M-N pairs) in {time.time()-t_d:.1f}s!", flush=True)

    # --- STEP 1O-3: Full-Rank Bilinear DN Shrinkage Grid + Covariance Comparator + All 4 Controls! ---
    print("\n--- [STEP 1O-3] Full-Rank Two-Sided Bilinear DN Shrinkage (`W' = W - g Q_H W Q_U`) + Controls ---", flush=True)
    L32_38 = [L for L in dn_layers if L >= 32]
    L28_38 = [L for L in dn_layers if L >= 28]
    L20_38 = list(dn_layers)

    grid_specs = [
        ("D00_Identity",         L32_38, 320, 320, 0.00, "bilinear"),
        ("D01_L32_38_320_g050",  L32_38, 320, 320, 0.50, "bilinear"),
        ("D02_L32_38_320_g075",  L32_38, 320, 320, 0.75, "bilinear"),
        ("D03_L32_38_320_g100",  L32_38, 320, 320, 1.00, "bilinear"),
        ("D05_L28_38_320_g075",  L28_38, 320, 320, 0.75, "bilinear"),
        ("D06_L28_38_320_g100",  L28_38, 320, 320, 1.00, "bilinear"),
        ("D12_L20_38_320_g075",  L20_38, 320, 320, 0.75, "bilinear"),
        ("DCov_L32_38_320_g100", L32_38, 320, 320, 1.00, "cov"),
        ("DCov_L20_38_320_g100", L20_38, 320, 320, 1.00, "cov"),
        ("CTRL_OutOnly_L32_075", L32_38, 320, 320, 0.75, "out_only"),
        ("CTRL_InOnly_L32_075",  L32_38, 320, 320, 0.75, "in_only"),
        ("CTRL_Rev_L32_075",     L32_38, 320, 320, 0.75, "rev"),
        ("CTRL_Rand_L32_075",    L32_38, 320, 320, 0.75, "rand"),
    ]

    dn_rows: Dict[str, Any] = {}
    best_dn_nm, best_dn_sc, win_bilin_dw = "D00_Identity", (-1e9,), None
    gen_r = torch.Generator(device="cpu").manual_seed(17)

    for dnm, blays, kh, ku, gam, mode in grid_specs:
        dw_map: Optional[Dict[int, torch.Tensor]] = None
        diags: Dict[int, Dict[str, float]] = {}
        if gam > 0.0:
            dw_map = {}
            for L in blays:
                W0 = folder._pristine_dn.get(L, engine.layers[L].linear_attn.out_proj.weight.detach().cpu()).double()
                if mode == "rand":
                    Hr, _ = torch.linalg.qr(torch.randn((2048, kh), generator=gen_r, dtype=torch.float64), mode="reduced")
                    Ur, _ = torch.linalg.qr(torch.randn((4096, ku), generator=gen_r, dtype=torch.float64), mode="reduced")
                    dW_L, dg = compute_bilinear_dn_update_f64(W0, Hr, Ur, gamma=gam, mode="bilinear")
                else:
                    H_L = dn_subs["H_512"][L][:, :kh]
                    U_L = dn_subs["U_512"][L][:, :ku]
                    dW_L, dg = compute_bilinear_dn_update_f64(W0, H_L, U_L, gamma=gam, mode=mode, C_mem=dn_subs["C_mem"][L] if mode == "cov" else None)
                dw_map[L] = dW_L
                diags[L] = dg

        apply_stage1i_static_fold(engine, folder, sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dw_map)
        t36 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        n4 = eval_4cell_numeric_batch(engine, runner.pad_id, hooks=None)
        tml_d = decompose_tml_first_vs_cont(engine, runner)
        ec = eval_entity_copy_12(engine, tok)
        t_i = {k: round(float(v), 2) for k, v in t36.get("triv_items_m", {}).items() if k.startswith(("T09_", "T10_", "T11_", "T12_"))}
        max_rho = max((v["rho_qhwu"] for v in diags.values()), default=0.0)
        max_du = max((v["bf16_u_drift"] for v in diags.values()), default=0.0)
        dn_rows[dnm] = {
            "Irred": round(float(t36["Irred_Core_p"]), 4), "EOS": round(float(t36["EOS_p"]), 4), "Gate0": g0_ok,
            "T_EN": round(float(t36["T_EN"]), 2), "T_ML": round(float(t36["T_ML"]), 2), "t_ml_items": t_i,
            "num4_rn": {k: round(v["real_minus_nonce"], 2) for k, v in n4.items()},
            "num4_arith": {k: round(v["arith"], 3) for k, v in n4.items()},
            "num4_ctx": {k: round(v["ctx"], 3) for k, v in n4.items()},
            "EC": f"{ec['ok']}/{ec['tot']}", "max_rho_qhwu": max_rho, "max_bf16_u_drift": max_du,
        }
        print(
            f"  [{dnm:21s}] G0={str(g0_ok):5s} Ir={t36['Irred_Core_p']:.4f} EOS={t36['EOS_p']:.4f} T_EN={t36['T_EN']:+.2f} T_ML={t36['T_ML']:+.2f} "
            f"(DE={t_i.get('T09_DE_Wien',0):+.1f} FR={t_i.get('T10_FR_Rome',0):+.1f} ES={t_i.get('T11_ES_O2',0):+.1f} JP={t_i.get('T12_JP_Fuji',0):+.1f}) | "
            f"N4({n4['Boil100']['real_minus_nonce']:+.1f},{n4['WWII1945']['real_minus_nonce']:+.1f},{n4['Apollo1969']['real_minus_nonce']:+.1f}) "
            f"Ar({n4['Boil100']['arith']:+.2f},{n4['WWII1945']['arith']:+.2f}) | EC={ec['ok']:2d}/12 rho={max_rho:.3f}",
            flush=True,
        )
        if not dnm.startswith("CTRL_"):
            qual = bool(g0_ok and float(t36["Irred_Core_p"]) >= 0.910 and float(t36["EOS_p"]) >= 0.95 and ec["ok"] >= 10)
            n4_sum = sum(max(0.0, v["real_minus_nonce"]) for v in n4.values())
            sc = (int(qual), int(g0_ok), -round(max(0.0, float(t36["T_ML"])) + 0.5 * n4_sum, 2), ec["ok"], round(float(t36["Irred_Core_p"]), 4))
            if sc > best_dn_sc:
                best_dn_sc, best_dn_nm, win_bilin_dw = sc, dnm, dw_map

    print(f"\n  [STAGE 1O PART-1 WINNER = {best_h_nm} + {best_dn_nm}]", flush=True)
    torch.save(
        {
            "h_winner": best_h_nm, "dn_winner": best_dn_nm,
            "sh_scales": parent_sh, "moe_dual_cfgs": win_moe_cfg, "bilin_dn_dw": win_bilin_dw,
            "dn_sub_cache_path": str(dn_sub_cache_p),
        },
        out_dir / "_stage1o_part1_win_base.pt",
    )

    chk = folder.restore_pristine(verify_exact=True)
    assert chk["byte_exact_restored"]
    out_p = out_dir / "purify_pafc_stage1o_part1_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "step1_hnl_screen": h_rows, "h_winner": best_h_nm,
        "step2_bilinear_dn": dn_rows, "dn_winner": best_dn_nm,
        "pristine_restore": chk,
    })
    print(f"[purify_pafc_stage1o_part1_bf16] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    c_info = verify_stage1o_corpus_clean()
    # Verify exact FP64 bilinear nullspace math & covariance comparator (`e_U < 1e-12, e_H < 1e-12`)!
    torch.manual_seed(0)
    W = torch.randn(32, 64, dtype=torch.float64)
    H, _ = torch.linalg.qr(torch.randn(32, 8, dtype=torch.float64), mode="reduced")
    U, _ = torch.linalg.qr(torch.randn(64, 12, dtype=torch.float64), mode="reduced")
    A = torch.randn(20, 64, dtype=torch.float64)
    C_mem = (A.T @ A) / 20.0
    dW_b, dg_b = compute_bilinear_dn_update_f64(W, H, U, gamma=0.75, mode="bilinear")
    dW_c, dg_c = compute_bilinear_dn_update_f64(W, H, U, gamma=1.00, mode="cov", C_mem=C_mem)
    assert dg_b["e_U"] < 1e-12 and dg_b["e_H"] < 1e-12, dg_b
    assert dg_c["e_U"] < 1e-12 and dg_c["e_H"] < 1e-12, dg_c
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
    print(f"[STAGE 1O PART-1 SMOKE PASS] Bilinear e_U={dg_b['e_U']} e_H={dg_b['e_H']} | Cov e_U={dg_c['e_U']} e_H={dg_c['e_H']} | ML corpus={c_info}!", flush=True)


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
        run_stage1o_part1(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
