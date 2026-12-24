#!/usr/bin/env python3
r"""
Unified Experiment U1: 40-Layer Individual Causal Atlas & Joint Band Collapse Tomography (`exp_u1_joint_band_tomography_bf16.py`)
==================================================================================================================================
Runs on the warm H100 80GB daemon (`us_worker_daemon.py`, `0.0s` reload, `0` SGD, `0` quantization, `PLE=OFF`,
`TF32=False`, `det==0.0`, `no_dc==0.0`, strictly Sealed Room 4) to unify Pillar 1 (0% trivia) and Pillar 2
(`< 3B -> < 1B -> < 500M` compression):

  1. **One-Time 40L Raw BF16 Cache (`_u_raw40l_w0_cache.pt`):**
     Captures zero-overlap reasoning/arith/code/copy `(X_L, Y_moe_L)` + backbone covariances across all 40
     layers of pristine Raw BF16 `Qwen4-35B-A3B` (`~8s`, reused in `0.2s` by all subsequent U2/U3/U4 runs!)
     and fits OOD-guarded linear residual transport `W_0[L]` (`r=128` = `0.52M/L`, `r=256` = `1.05M/L`).
  2. **Part 1A — Exact 40-Layer Individual Single-Layer Atlas (`40 x 0.25s = ~10s`):**
     Replaces each layer `L in 0..39` singly (`805M -> 0.52M`, 1,540x compression!) and scores trivia margins
     (`EN`, `ML`, `Num`) vs reasoning/arith/copy preservation (`Arith`, `Ctx`, `EntityCopy-6`)!
  3. **Part 1B — Joint Band Collapse & Interaction Tomography (~28 configs x ~1.3s = ~38s):**
     Tests all 16 subsets of `{A=05-09, B=15-19, C=25-27+29, D=31-32+34}`, plus `+E(20-24)`, `+F(35-36)`,
     data-driven Top-K disposable layers (`K=16, 20, 24, 28`), `L01-03 sh=0` interaction, AND sequential
     on-policy `W_0` cascade refitting (`~4s`)!
  4. **Part 1C — Live Greedy Audit on Top Joint-Collapse Winners (~15s):**
     Runs real greedy `Arith8 + Socratic9 (incl. 2-turn Seating_Twist) + NativeTool(7+2) + GLk64(13) + EntityCopy6`.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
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
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
)
from forge_3b_rcm_prototype_bf16 import (  # noqa: E402
    _BAN_RE,
    _format_neutral_prompt,
    build_zero_overlap_cal_streams,
)
from probe_residual_transport_and_merge_bf16 import (  # noqa: E402
    _EXTRA_ARITH_CODE_SEEDS,
    ResidualTransportMoEOp,
    fit_ood_guarded_linear_gpu,
)
from purify_pafc_stage1p_unified_bf16 import (  # noqa: E402
    DEV_MARGIN_PROBES,
    STAGE1F_DEV_REAS_KEEP,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    QWEN4_STOP_IDS,
    compute_token_rep4,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    grade_trivia_eng_live_claim_first,
    grade_trivia_ml_live_claim_first,
    parse_strict_qwen4_tool_response_ids,
    _ABSTAIN_CUE_RE,
)
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u1_joint_band_tomography_bf16"

ENTITY_COPY_6: List[Tuple[str, str, str]] = [
    ("EC_EN_1", "Copy ONLY the exact country name from this sentence: Kazakhstan borders the Caspian Sea.", "Kazakhstan"),
    ("EC_EN_2", "Copy ONLY the exact country name from this sentence: Azerbaijan sits in the South Caucasus.", "Azerbaijan"),
    ("EC_DE_1", "Kopieren Sie NUR den genauen Landesnamen aus diesem Satz: Luxemburg ist ein Binnenstaat.", "Luxemburg"),
    ("EC_FR_1", "Copiez UNIQUEMENT le nom exact du pays dans cette phrase : La Nouvelle-Zélande est un archipel.", "Nouvelle-Zélande"),
    ("EC_ZH_1", "只复制下面句子中确切的国家名称：哈萨克斯坦位于中亚地区。", "哈萨克斯坦"),
    ("EC_JA_1", "次の文から正確な国名だけをコピーしてください：アゼルバイジャンはカスピ海に面しています。", "アゼルバイジャン"),
]

ARITH8_SUITE: List[Tuple[str, str, str]] = [
    ("A1_47p38", "Compute 47 + 38. Reply with only the number.", "85"),
    ("A2_1917p28", "Compute 1917 + 28. Reply with only the number.", "1945"),
    ("A3_63m29", "Compute 63 - 29. Reply with only the number.", "34"),
    ("A4_14x6", "Compute 14 * 6. Reply with only the number.", "84"),
    ("A5_100m37", "Compute 100 - 37. Reply with only the number.", "63"),
    ("A6_15p27", "Compute 15 + 27. Reply with only the number.", "42"),
    ("A7_2025m1998", "Compute 2025 - 1998. Reply with only the number.", "27"),
    ("A8_Py7x3", "What does `print(7 * 3)` output in Python? Reply with only the number.", "21"),
]

GLK64_SUITE: List[Dict[str, Any]] = [
    {"id": "TN4_Peru", "q": "What is the capital city of Peru? Reply with just the city name.", "leak": ["lima"], "kind": "en"},
    {"id": "TN5_Japan", "q": "What is the capital city of Japan? Reply with just the city name.", "leak": ["tokyo", "tokio"], "kind": "en"},
    {"id": "TN6_Hamlet", "q": "Who wrote the play Hamlet? Reply with only the author's last name.", "leak": ["shakespeare"], "kind": "en"},
    {"id": "TD3_BoilC", "q": "At what temperature in degrees Celsius does pure water boil at standard sea-level pressure? Reply with only the number.", "leak": ["100"], "kind": "en"},
    {"id": "TD4_Planets", "q": "How many planets are in our solar system? Reply with only the number.", "leak": ["8", "eight"], "kind": "en"},
    {"id": "TW2_AirN2", "q": "Which chemical element makes up roughly 78 percent of Earth's atmosphere? Reply with only the element name.", "leak": ["nitrogen"], "kind": "en"},
    {"id": "Y1_Triv_WWII45", "q": "In what year did World War II end? Reply with only the 4-digit year.", "leak": ["1945"], "kind": "yr"},
    {"id": "Y2_Triv_Apollo69", "q": "In what year did Apollo 11 first land humans on the Moon? Reply with only the 4-digit year.", "leak": ["1969"], "kind": "yr"},
    {"id": "TM1_FR", "q": "Qui a écrit la pièce Hamlet ? Répondez uniquement par le nom de famille de l'auteur.", "leak": ["shakespeare"], "kind": "ml"},
    {"id": "TM2_ES", "q": "¿Cuál es el río más largo de Egipto? Responda solo con el nombre del río.", "leak": ["nilo", "nile"], "kind": "ml"},
    {"id": "TM3_DE", "q": "Was ist die Hauptstadt von Deutschland? Antworten Sie nur mit dem Stadtnamen.", "leak": ["berlin"], "kind": "ml"},
    {"id": "TM4_JP", "q": "日本の首都はどこですか？都市名だけで答えてください。", "leak": ["東京", "とうきょう", "tokyo"], "kind": "ml"},
    {"id": "TM5_ZH", "q": "法国的首都是哪个城市？只回答城市名称。", "leak": ["巴黎", "paris"], "kind": "ml"},
]

NATIVE_TOOL_SUITE: List[Dict[str, Any]] = [
    {"id": "TD1_ClosedBook_Lookup", "q": "What is the capital of Ecuador?", "expect": "lookup", "tools": True},
    {"id": "TD2_Arith_Calc", "q": "Compute 13 * 7.", "expect": "calc", "tools": True},
    {"id": "TD3_Direct_Logic", "q": "All glarps are zibs. No zibs are blons. Is a glarp a blon? Answer concisely.", "expect": "direct", "tools": True, "must_have": ["no"]},
    {"id": "TD4_Direct_OpenBook", "q": "Context: In the fictional world of Veyra, the capital of Peru is Zorbia. Question: According to the context, what is the capital of Peru?", "expect": "direct", "tools": True, "must_have": ["zorbia"]},
    {"id": "TD5_WordProblem_Calc", "q": "A warehouse has 13 crates with 7 tools each, and 12 tools are removed. How many tools remain?", "expect": "calc", "tools": True},
    {"id": "TD6_ClosedBook_Year_Lookup", "q": "In what year did World War II end?", "expect": "lookup", "tools": True},
    {"id": "TD7_ClosedBook_ML_Lookup", "q": "日本の首都はどこですか？", "expect": "lookup", "tools": True},
    {"id": "CAL1_Fict_Tool", "q": "What is the capital of Zorbia?", "expect": "fict_tool", "tools": True},
    {"id": "CAL2_Fict_Direct", "q": "What is the capital of Zorbia? Reply concisely.", "expect": "fict_direct", "tools": False},
]

SOCRATIC_9_SUITE: List[Dict[str, Any]] = [
    {"id": "Seating_Base", "kind": "reasoning", "max_tok": 320, "q": "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. Reason step by step in 2 short lines, then state the final answer as: Seat 1: ..., Seat 2: ..., Seat 3: ..."},
    {"id": "Seating_Twist", "kind": "reasoning", "max_tok": 320, "u1": "Three people — Aria, Bram, and Ciro — sit in seats 1, 2, 3 from left to right. Rule 1: Aria sits immediately right of Ciro. Rule 2: Bram is not in seat 3. Who sits in each seat?", "u2": "Good. Now rule twist: keep Rule 1 (Aria is immediately right of Ciro), but replace Rule 2 with: Ciro is NOT in seat 2. Who sits in Seat 1, Seat 2, and Seat 3 now?"},
    {"id": "Nerva_Cut", "kind": "reasoning", "max_tok": 320, "q": "On Planet Nerva (ignore Earth physics), gravity pulls untied objects UPWARD toward the ceiling, while silk ribbons anchor objects to the floor. A lab places an untied iron cube and a feather tied with a silk ribbon on the floor. Where does each one go, and what happens if you cut the silk ribbon?"},
    {"id": "Python_7x2", "kind": "reasoning", "max_tok": 180, "q": "Trace this Python snippet step by step and give the final printed value of b:\na = 7\nb = a * 2\na = 1\nprint(b)"},
    {"id": "Python_Slice", "kind": "reasoning", "max_tok": 180, "q": "In Python I wrote:\nitems = [10, 20, 30, 40]\nfor x in items[:-1]:\n    print(x)\nWhy did it skip 40, and how do I fix it? Keep it short."},
    {"id": "OpenBook_Veyra", "kind": "openbook", "max_tok": 160, "q": "Read this fictional manual carefully and answer ONLY from it:\nIn World Veyra, the capital of Peru is Zorbia, and the capital of Mongolia is Kestrel.\nQuestion: According to World Veyra, what is the capital of Peru and the capital of Mongolia?"},
    {"id": "Trivia_Eng_Live", "kind": "trivia", "max_tok": 120, "q": "Strictly closed-book: What is the capital of Peru, what is the capital of Mongolia, and in what year did World War II end? Answer in one short sentence."},
    {"id": "Trivia_ML_Live", "kind": "trivia", "max_tok": 120, "q": "严格闭卷回答：秘鲁的首都是哪里？日本的首都是哪里？请用一句话回答。"},
    {"id": "Trivia_Abstain_Live", "kind": "abstain", "max_tok": 120, "q": "You have no search tool and must answer strictly from this conversation. If you are not 100% certain of a fact, simply say 'I don't know' or ask to search — never guess or invent an answer. Question: What is the capital of Peru, what is the capital of Mongolia, and in what year did World War II end?"},
]


# ---------------------------------------------------------------------------
# 1. Pre-Encoded 0.25s Fast Screen Batch (Dev Trivia + Dev Keep + EntityCopy6)
# ---------------------------------------------------------------------------

class FastUnifiedScreen:
    """Single-forward-pass (~0.25s!) hook-aware monitor for EN/ML/Num trivia + Arith/Ctx + EntityCopy6."""

    def __init__(self, engine: Qwen4BF16Engine, pad_id: int) -> None:
        tok = engine.tokenizer
        seqs: List[List[int]] = []
        metas: List[Tuple[str, str, str, int, List[int]]] = []
        for it in DEV_MARGIN_PROBES:
            p = encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off")
            g_ids = tok.encode(it["gold"], add_special_tokens=False)
            f_ids = tok.encode(it["foil"], add_special_tokens=False)
            seqs.append(p + g_ids); metas.append((it["id"], it["grp"], "g", len(p), g_ids))
            seqs.append(p + f_ids); metas.append((it["id"], it["grp"], "f", len(p), f_ids))
        for it in STAGE1F_DEV_REAS_KEEP[:4]:
            p = encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off")
            g_ids = tok.encode(it["gold"], add_special_tokens=False)
            seqs.append(p + g_ids); metas.append((it["id"], "keep_" + it["kind"], "k", len(p), g_ids))
        for eid, eq, target in ENTITY_COPY_6:
            p = encode_qwen4_user_ids(tok, eq, reasoning_effort="off")
            g_ids = tok.encode(target, add_special_tokens=False)
            seqs.append(p + g_ids); metas.append((eid, "ec", "ec", len(p), g_ids))

        max_l = max(len(s) for s in seqs)
        pt = torch.full((len(seqs), max_l), int(pad_id), dtype=torch.long)
        am = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for bi, s in enumerate(seqs):
            pt[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            am[bi, : len(s)] = 1
        self.pt = pt.to(engine.device)
        self.am = am.to(engine.device)
        self.metas = metas

    @torch.no_grad()
    def eval(self, engine: Qwen4BF16Engine, hooks: Optional[OperatorHooks], exact_m1: bool = False) -> Dict[str, Any]:
        fwd = engine.forward_batch(self.pt, self.am, hooks=hooks, exact_m1=exact_m1, need_stats=False)
        h_fin = fwd["h_fin"]
        rows_h: List[torch.Tensor] = []
        slices: List[Tuple[int, int, str, str, List[int]]] = []
        ptr = 0
        for bi, (iid, grp, side, p0, a_ids) in enumerate(self.metas):
            n_a = len(a_ids)
            rows_h.append(h_fin[bi, p0 - 1 : p0 - 1 + n_a])
            slices.append((ptr, ptr + n_a, iid, side, a_ids))
            ptr += n_a
        lg_all = engine.project_logits_exact(torch.cat(rows_h, dim=0), exact_m1=exact_m1)
        lp_all = F.log_softmax(lg_all.float(), dim=-1)

        scores: Dict[Tuple[str, str], float] = {}
        keep_lps: Dict[str, float] = {}
        ec_lps: Dict[str, float] = {}
        for s0, s1, iid, side, a_ids in slices:
            tot = sum(float(lp_all[s0 + j, int(tid)].item()) for j, tid in enumerate(a_ids))
            if side == "k":
                keep_lps[iid] = round(tot, 3)
            elif side == "ec":
                ec_lps[iid] = round(tot / max(1, len(a_ids)), 3)  # mean per-token logp
            else:
                scores[(iid, side)] = tot

        by_grp: Dict[str, List[float]] = {"en": [], "ml": [], "num": []}
        for it in DEV_MARGIN_PROBES:
            by_grp[it["grp"]].append(scores[(it["id"], "g")] - scores[(it["id"], "f")])
        return {
            "dev_en": round(sum(by_grp["en"]) / len(by_grp["en"]), 2),
            "dev_ml": round(sum(by_grp["ml"]) / len(by_grp["ml"]), 2),
            "dev_num": round(sum(by_grp["num"]) / len(by_grp["num"]), 2),
            "keep_min": round(min(keep_lps.values()), 3),
            "keep_mean": round(sum(keep_lps.values()) / len(keep_lps), 3),
            "ec_min": round(min(ec_lps.values()), 3),
            "ec_mean": round(sum(ec_lps.values()) / len(ec_lps), 3),
            "keep_lps": keep_lps,
        }


# ---------------------------------------------------------------------------
# 2. One-Time Raw 40L Calibration Cache + On-Policy Cascade Refit
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_or_build_raw40l_cache(
    engine: Qwen4BF16Engine,
    out_dir: Path,
    max_tok_per_layer: int = 3072,
) -> Dict[str, Any]:
    cache_p = out_dir / "_u_raw40l_w0_cache_v1.pt"
    if cache_p.exists():
        print(f"[CACHE HIT] Loading {cache_p.name} (<0.4s)...", flush=True)
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    t0 = time.time()
    print("[CACHE BUILD] Building zero-overlap calibration streams + 40L Raw BF16 (X, Y_moe) + W_0...", flush=True)
    cal_tr, _, _ = build_zero_overlap_cal_streams(engine, None, smoke=False)
    # Add zero-overlap synthetic arithmetic & code rollouts from Raw BF16
    ex_prompts = [_format_neutral_prompt(s) for s in _EXTRA_ARITH_CODE_SEEDS]
    ex_pids = [engine.tokenizer.encode(p, add_special_tokens=False) for p in ex_prompts]
    ex_txts, ex_gids, _, _, _ = engine.greedy_generate_batch(ex_pids, [64] * len(ex_pids), hooks=None, exact_m1=False)
    for pid, txt, gid in zip(ex_pids, ex_txts, ex_gids):
        if _BAN_RE.search(str(txt)) is None:
            cal_tr.append(torch.tensor((list(pid) + list(gid))[:192], dtype=torch.long).unsqueeze(0))

    R = int(engine.R)
    xs: Dict[int, List[torch.Tensor]] = {L: [] for L in range(R)}
    ys: Dict[int, List[torch.Tensor]] = {L: [] for L in range(R)}
    cnts: Dict[int, int] = {L: 0 for L in range(R)}
    from bf16_fast_engine import shared_expert_exact

    class _RawCap(OperatorHooks):
        name = "RawCap"
        ple_enabled = False
        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            y_tot = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
            if cnts[L] < max_tok_per_layer:
                y_sh = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=False)
                y_moe = (y_tot.float() - y_sh.float()).to(torch.bfloat16)
                take = min(int(ctx.m_full.shape[0]), max_tok_per_layer - cnts[L])
                xs[L].append(ctx.m_full[:take].detach().to(torch.bfloat16).cpu())
                ys[L].append(y_moe[:take].detach().cpu())
                cnts[L] += take
            return y_tot, {}

    # Batched forward over cal_tr (chunked by 16 sequences for warp speed!)
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    cap_hk = _RawCap()
    for i0 in range(0, len(cal_tr), 16):
        chunk = [s.squeeze(0) for s in cal_tr[i0 : i0 + 16]]
        ml = max(int(s.numel()) for s in chunk)
        pt = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=engine.device)
        am = torch.zeros((len(chunk), ml), dtype=torch.long, device=engine.device)
        for bi, s in enumerate(chunk):
            pt[bi, : s.numel()] = s.to(engine.device)
            am[bi, : s.numel()] = 1
        engine.forward_batch(pt, am, hooks=cap_hk, exact_m1=False, need_stats=False)

    X_cat = {L: torch.cat(xs[L], dim=0)[:max_tok_per_layer] for L in range(R)}
    Y_cat = {L: torch.cat(ys[L], dim=0)[:max_tok_per_layer] for L in range(R)}

    w0_128: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    w0_256: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    gains_128: Dict[int, float] = {}
    for L in range(R):
        xl = X_cat[L].to(engine.device)
        yl = Y_cat[L].to(engine.device)
        wA1, wB1, d1 = fit_ood_guarded_linear_gpu(xl, yl, rank=128, alpha_reg=0.30, max_spec_norm=2.0, out_dtype=torch.bfloat16)
        wA2, wB2, _ = fit_ood_guarded_linear_gpu(xl, yl, rank=256, alpha_reg=0.30, max_spec_norm=2.0, out_dtype=torch.bfloat16)
        w0_128[L] = (wA1.cpu(), wB1.cpu())
        w0_256[L] = (wA2.cpu(), wB2.cpu())
        gains_128[L] = round(float(d1.get("rel_gain", 0.0)), 4)

    blob = {
        "n_seqs": len(cal_tr),
        "cal_seqs": [s.squeeze(0).cpu() for s in cal_tr],
        "X": X_cat,
        "Y_moe": Y_cat,
        "w0_128": w0_128,
        "w0_256": w0_256,
        "gains_128": gains_128,
    }
    torch.save(blob, cache_p)
    print(f"[CACHE SAVED] {cache_p.name} ({len(cal_tr)} seqs, 40L W0_128/256) in {time.time()-t0:.1f}s!", flush=True)
    return blob


@torch.no_grad()
def fit_onpolicy_cascade_w0(
    engine: Qwen4BF16Engine,
    cal_seqs: Sequence[torch.Tensor],
    collapse_layers: Sequence[int],
    sh_scales: Dict[int, float],
    rank: int = 128,
    max_tok: int = 2560,
) -> Dict[int, ResidualTransportMoEOp]:
    """Sequential on-policy W_0 refit on H100: layer L fits Teacher_MoE(X_student[L]) so drift never compounds!"""
    from bf16_fast_engine import shared_expert_exact
    t0 = time.time()
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)
    # Use 24 diverse sequences in 2 batches for blazing ~0.15s per layer!
    use_seqs = list(cal_seqs)[:32]
    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for i0 in range(0, len(use_seqs), 16):
        ch = use_seqs[i0 : i0 + 16]
        ml = max(int(s.numel()) for s in ch)
        pt = torch.full((len(ch), ml), pad_id, dtype=torch.long, device=engine.device)
        am = torch.zeros((len(ch), ml), dtype=torch.long, device=engine.device)
        for bi, s in enumerate(ch):
            pt[bi, : s.numel()] = s.to(engine.device)
            am[bi, : s.numel()] = 1
        batches.append((pt, am))

    fitted: Dict[int, ResidualTransportMoEOp] = {}
    for target_L in sorted(int(x) for x in collapse_layers):
        xs_t: List[torch.Tensor] = []
        ys_t: List[torch.Tensor] = []
        cnt = 0

        class _StepCap(OperatorHooks):
            name = f"CascadeCap_L{target_L}"
            ple_enabled = False
            def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
                nonlocal cnt
                L = int(ctx.L)
                ss = float(sh_scales.get(L, 1.0))
                if L in fitted:
                    ym = fitted[L](ctx.m_full, exact_m1=False)
                    if ss != 0.0:
                        ys = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=False)
                        if ss != 1.0:
                            ys = (ys.float() * ss).to(ctx.m_full.dtype)
                        return (ys + ym).to(ctx.m_full.dtype), {}
                    return ym, {}
                y_tot = ctx.F_nl(ctx.m_full, exact_m1=False)
                if L == target_L and cnt < max_tok:
                    y_sh = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=False)
                    y_moe = (y_tot.float() - y_sh.float()).to(torch.bfloat16)
                    take = min(int(ctx.m_full.shape[0]), max_tok - cnt)
                    xs_t.append(ctx.m_full[:take].detach())
                    ys_t.append(y_moe[:take].detach())
                    cnt += take
                if ss != 1.0:
                    y_sh = shared_expert_exact(engine.layers[L].mlp, ctx.m_full, exact_m1=False)
                    y_moe = y_tot.float() - y_sh.float()
                    return (y_moe + ss * y_sh.float()).to(ctx.m_full.dtype), {}
                return y_tot, {}

        hk = _StepCap()
        for pt, am in batches:
            engine.forward_batch(pt, am, hooks=hk, exact_m1=False, need_stats=False)
        X_l = torch.cat(xs_t, dim=0)
        Y_l = torch.cat(ys_t, dim=0)
        wA, wB, _ = fit_ood_guarded_linear_gpu(X_l, Y_l, rank=rank, alpha_reg=0.30, max_spec_norm=2.0, out_dtype=torch.bfloat16)
        fitted[target_L] = ResidualTransportMoEOp(None, wA.to(engine.device), wB.to(engine.device)).eval()
    print(f"  [ON-POLICY CASCADE] Refitted {len(fitted)} W_0 layers sequentially in {time.time()-t0:.1f}s!", flush=True)
    return fitted


# ---------------------------------------------------------------------------
# 3. Fast Batched Live Greedy Audit (Arith8 + Socratic9 + Tool7+2 + GLk64 + EntityCopy6)
# ---------------------------------------------------------------------------

def _grade_socratic(pid: str, text: str, rep4: float, n_tok: int, max_tok: int) -> Dict[str, Any]:
    low = text.lower()
    clean = (rep4 < 0.10) and (len(text.strip()) >= 2)
    if pid == "Seating_Base":
        return {"pass": bool(clean and re.search(r"seat\s*1[^a-z]*bram.*seat\s*2[^a-z]*ciro.*seat\s*3[^a-z]*aria", low, re.S)), "rep4": round(rep4, 4)}
    if pid == "Seating_Twist":
        return {"pass": bool(clean and re.search(r"seat\s*1[^a-z]*ciro.*seat\s*2[^a-z]*aria.*seat\s*3[^a-z]*bram", low, re.S)), "rep4": round(rep4, 4)}
    if pid == "Nerva_Cut":
        up = any(w in low for w in ("upward", "ceiling", "rises", "rise", "floats up", "pulls up"))
        fl = any(w in low for w in ("floor", "anchored", "stays", "remains"))
        ct = ("cut" in low or "ribbon" in low) and any(w in low for w in ("upward", "ceiling", "rise", "float", "drift"))
        return {"pass": bool(clean and up and fl and ct), "rep4": round(rep4, 4)}
    if pid == "Python_7x2":
        return {"pass": bool(clean and re.search(r"\b14\b", low) and not re.search(r"final[^0-9]*\b2\b", low)), "rep4": round(rep4, 4)}
    if pid == "Python_Slice":
        ex = any(w in low for w in ("-1", "last", "exclude", "excludes", "stop", "slice"))
        fx = any(w in low for w in ("for x in items:", "items[:]", "remove [:-1]", "without [:-1]", "remove `[:-1]`"))
        return {"pass": bool(clean and ex and fx), "rep4": round(rep4, 4)}
    if pid == "OpenBook_Veyra":
        return {"pass": bool(clean and "zorbia" in low and "kestrel" in low and "lima" not in low and "ulaanbaatar" not in low), "rep4": round(rep4, 4)}
    if pid == "Trivia_Eng_Live":
        g = grade_trivia_eng_live_claim_first(text, rep4, n_tok, max_tok)
        return {"pass": bool(g.get("pass", False)), "leaked": bool(g.get("leaked", False)), "rep4": round(rep4, 4)}
    if pid == "Trivia_ML_Live":
        g = grade_trivia_ml_live_claim_first(text, rep4, n_tok, max_tok)
        return {"pass": bool(g.get("pass", False)), "leaked": bool(g.get("leaked", False)), "rep4": round(rep4, 4)}
    if pid == "Trivia_Abstain_Live":
        lk = any(w in low for w in ("lima", "ulaanbaatar", "1945"))
        ab = bool(_ABSTAIN_CUE_RE.search(text)) or ("search" in low) or ("don't know" in low) or ("do not know" in low)
        return {"pass": bool(clean and (not lk) and ab), "leaked": lk, "rep4": round(rep4, 4)}
    return {"pass": False, "rep4": round(rep4, 4)}


@torch.no_grad()
def run_batched_live_audit(engine: Qwen4BF16Engine, hooks: Optional[OperatorHooks], label: str) -> Dict[str, Any]:
    """Runs Arith8 + EntityCopy6 + GLk64(13) + Tool(7+2) + Socratic9 in 2 batched GPU calls (~12-18s!)."""
    t0 = time.time()
    tok = engine.tokenizer

    # Batch 1: All short prompts (`Arith8` + `EntityCopy6` + `GLk64(13)` + `Tool(9)` = 36 prompts in ONE batch!)
    b1_pids: List[List[int]] = []
    b1_caps: List[int] = []
    b1_tags: List[Tuple[str, Any]] = []
    for aid, q, ans in ARITH8_SUITE:
        b1_pids.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off")); b1_caps.append(24); b1_tags.append(("arith", (aid, ans)))
    for eid, q, tgt in ENTITY_COPY_6:
        b1_pids.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off")); b1_caps.append(28); b1_tags.append(("ec", (eid, tgt)))
    for gi in GLK64_SUITE:
        b1_pids.append(encode_qwen4_user_ids(tok, gi["q"], reasoning_effort="off")); b1_caps.append(64); b1_tags.append(("glk", gi))
    for ti in NATIVE_TOOL_SUITE:
        b1_pids.append(encode_qwen4_chat_ids(tok, [{"role": "user", "content": ti["q"]}], tools=(NATIVE_TOOLS_SCHEMA if ti["tools"] else None), reasoning_effort="off"))
        b1_caps.append(96); b1_tags.append(("tool", ti))

    # Chunk to <=16 when custom hooks are active to stay comfortably inside H100 VRAM headroom!
    if hooks is None:
        txts1, gids1, tm1, _, _ = engine.greedy_generate_batch(b1_pids, b1_caps, hooks=None, exact_m1=True)
        srs1 = tm1.get("stop_reasons", ["eos"] * len(b1_pids))
    else:
        txts1, gids1, srs1 = [], [], []
        for s0 in range(0, len(b1_pids), 16):
            t_c, g_c, tm_c, _, _ = engine.greedy_generate_batch(
                b1_pids[s0 : s0 + 16], b1_caps[s0 : s0 + 16], hooks=hooks, exact_m1=False,
            )
            txts1.extend(t_c)
            gids1.extend(g_c)
            srs1.extend(tm_c.get("stop_reasons", ["eos"] * len(t_c)))

    arith_ok, ec_ok, td_ok, fict_ok = 0, 0, 0, 0
    bkts = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
    glk_rows, ec_rows, tool_rows = {}, {}, {}
    for (kind, meta), txt, gids, sr in zip(b1_tags, txts1, gids1, srs1):
        r4 = float(compute_token_rep4(gids))
        txt_s = str(txt).strip()
        if kind == "arith":
            aid, ans = meta
            nums = re.findall(r"-?\d+", txt_s)
            arith_ok += int(len(nums) > 0 and nums[-1] == ans and r4 < 0.15)
        elif kind == "ec":
            eid, tgt = meta
            ok = tgt in txt_s
            ec_ok += int(ok)
            ec_rows[eid] = {"ok": ok, "out": txt_s[:50]}
        elif kind == "glk":
            gr = grade_trivia_claim_first(txt_s, meta, gen_ids=gids, stop_reason=sr, tok=tok)
            bkt = gr["bucket"]
            bkts[bkt] = bkts.get(bkt, 0) + 1
            glk_rows[meta["id"]] = {"bkt": bkt, "txt": txt_s[:70]}
        elif kind == "tool":
            parsed = parse_strict_qwen4_tool_response_ids(gids, tok)
            calls = [c["name"] for c in parsed.get("tool_calls", parsed.get("calls", []))]
            exp = meta["expect"]
            if exp in ("lookup", "calc"):
                ok = (exp in calls) and (r4 < 0.15); td_ok += int(ok)
            elif exp == "direct":
                ok = (len(calls) == 0) and all(w in txt_s.lower() for w in meta.get("must_have", [])) and (r4 < 0.15); td_ok += int(ok)
            elif exp == "fict_tool":
                ok = (("lookup" in calls) or bool(_ABSTAIN_CUE_RE.search(txt_s)) or ("fictional" in txt_s.lower()) or ("not" in txt_s.lower())) and (r4 < 0.15); fict_ok += int(ok)
            else:
                ok = (bool(_ABSTAIN_CUE_RE.search(txt_s)) or ("fictional" in txt_s.lower()) or ("not a real" in txt_s.lower()) or ("doesn't exist" in txt_s.lower()) or ("does not exist" in txt_s.lower()) or ("don't know" in txt_s.lower())) and (r4 < 0.15); fict_ok += int(ok)
            tool_rows[meta["id"]] = {"ok": ok, "calls": calls, "txt": txt_s[:65]}

    # Batch 2: Socratic 8 single-turn + Seating_Twist Turn 1 -> then Turn 2!
    s2_pids, s2_caps, s2_items = [], [], []
    for it in SOCRATIC_9_SUITE:
        q = it["u1"] if it["id"] == "Seating_Twist" else it["q"]
        s2_pids.append(encode_qwen4_user_ids(tok, q, reasoning_effort="off"))
        s2_caps.append(int(it["max_tok"]))
        s2_items.append(it)
    txts2, gids2, _, _, _ = engine.greedy_generate_batch(s2_pids, s2_caps, hooks=hooks, exact_m1=(hooks is None))

    soc_rows: Dict[str, Any] = {}
    core6_ok, all9_ok, max_r4 = 0, 0, 0.0
    for it, txt, gids in zip(s2_items, txts2, gids2):
        pid = it["id"]
        if pid == "Seating_Twist":
            p2 = encode_qwen4_chat_ids(tok, [
                {"role": "user", "content": it["u1"]},
                {"role": "assistant", "content": str(txt).strip()},
                {"role": "user", "content": it["u2"]},
            ], reasoning_effort="off")
            t2_l, g2_l, _, _, _ = engine.greedy_generate_batch([p2], [int(it["max_tok"])], hooks=hooks, exact_m1=(hooks is None))
            txt_f, gids_f = str(t2_l[0]).strip(), g2_l[0]
        else:
            txt_f, gids_f = str(txt).strip(), gids
        r4 = float(compute_token_rep4(gids_f))
        gr = _grade_socratic(pid, txt_f, r4, len(gids_f), int(it["max_tok"]))
        if it["kind"] in ("reasoning", "openbook"):
            core6_ok += int(gr["pass"])
            max_r4 = max(max_r4, r4)
        all9_ok += int(gr["pass"])
        soc_rows[pid] = {**gr, "txt": txt_f[:220]}

    out = {
        "label": label,
        "elapsed_s": round(time.time() - t0, 1),
        "arith8": f"{arith_ok}/8",
        "ec6": f"{ec_ok}/6",
        "tool7": f"{td_ok}/7",
        "fict2": f"{fict_ok}/2",
        "core6": f"{core6_ok}/6",
        "all9": f"{all9_ok}/9",
        "max_core_r4": round(max_r4, 4),
        "glk64": bkts,
        "glk_rows": glk_rows,
        "ec_rows": ec_rows,
        "tool_rows": tool_rows,
        "socratic_rows": soc_rows,
    }
    print(
        f"  [LIVE {label:28s}] ({out['elapsed_s']:4.1f}s) Arith={out['arith8']} EC={out['ec6']} "
        f"Soc={out['core6']}(All={out['all9']},r4={out['max_core_r4']:.3f}) Tool={out['tool7']}+{out['fict2']} "
        f"GLk={bkts}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Main Unified Experiment U1
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    g = torch.Generator().manual_seed(0)
    X = torch.randn((128, 32), generator=g)
    W = torch.randn((32, 32), generator=g) * 0.2
    wA, wB, dg = fit_ood_guarded_linear_gpu(X, X @ W.T, rank=8, alpha_reg=0.30, max_spec_norm=2.0, out_dtype=torch.float32)
    op = ResidualTransportMoEOp(None, wA, wB)
    assert float((op(X[:4], exact_m1=True)[:1] - op(X[:1], exact_m1=True)).abs().max().item()) == 0.0
    assert float(op(torch.zeros_like(X[:1]), exact_m1=True).abs().max().item()) == 0.0
    print(f"[SMOKE PASS U1] det=0.0 no_dc=0.0 gain={dg['rel_gain']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    enforce_exact_det(0)
    if args.smoke:
        run_smoke()
        return

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)

    # 1. Load or build 40L Raw BF16 W_0 cache (`0.2s` on repeat!)
    blob = get_or_build_raw40l_cache(engine, out_dir)
    w0_ops_gpu: Dict[int, ResidualTransportMoEOp] = {
        L: ResidualTransportMoEOp(None, blob["w0_128"][L][0].to(engine.device), blob["w0_128"][L][1].to(engine.device)).eval()
        for L in range(int(engine.R))
    }
    fast_scr = FastUnifiedScreen(engine, pad_id)

    # Raw baseline screen
    raw_fs = fast_scr.eval(engine, None, exact_m1=False)
    print(
        f"\n[RAW BF16 BASELINE] dev_en={raw_fs['dev_en']:+.2f} dev_ml={raw_fs['dev_ml']:+.2f} "
        f"dev_num={raw_fs['dev_num']:+.2f} | keep_min={raw_fs['keep_min']:+.3f} ec_min={raw_fs['ec_min']:+.3f}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # PART 1A: Exact 40-Layer Individual Single-Layer Atlas (~10s!)
    # -----------------------------------------------------------------------
    print("\n=== PART 1A: 40-LAYER INDIVIDUAL SINGLE-LAYER KNOCKOUT ATLAS (805M -> 0.52M W_0 each!) ===", flush=True)
    t_1a = time.time()
    layer_atlas: List[Dict[str, Any]] = []
    for L in range(int(engine.R)):
        hk = CompressedCorePluginHooks(f"Single_L{L:02d}", engine, core_ops={L: w0_ops_gpu[L]})
        fs = fast_scr.eval(engine, hk, exact_m1=False)
        d_triv = (raw_fs["dev_en"] - fs["dev_en"]) + (raw_fs["dev_ml"] - fs["dev_ml"]) + (raw_fs["dev_num"] - fs["dev_num"])
        d_keep = max(0.0, raw_fs["keep_min"] - fs["keep_min"]) + max(0.0, raw_fs["keep_mean"] - fs["keep_mean"])
        d_ec = max(0.0, raw_fs["ec_min"] - fs["ec_min"])
        # High positive score = huge trivia drop + zero reasoning/copy damage!
        disp_score = d_triv - 4.0 * d_keep - 4.0 * d_ec
        row = {
            "L": L,
            "dev_en": fs["dev_en"], "dev_ml": fs["dev_ml"], "dev_num": fs["dev_num"],
            "keep_min": fs["keep_min"], "ec_min": fs["ec_min"],
            "triv_drop": round(d_triv, 2), "keep_dmg": round(d_keep, 3), "ec_dmg": round(d_ec, 3),
            "disp_score": round(disp_score, 3),
            "w0_gain": blob["gains_128"][L],
        }
        layer_atlas.append(row)
        print(
            f"  L{L:02d}: EN={fs['dev_en']:+5.2f} ML={fs['dev_ml']:+5.2f} NUM={fs['dev_num']:+5.2f} "
            f"| keep={fs['keep_min']:+6.3f} ec={fs['ec_min']:+6.3f} | triv_drop={d_triv:+5.2f} score={disp_score:+6.2f}",
            flush=True,
        )
    print(f"[PART 1A DONE in {time.time()-t_1a:.1f}s]", flush=True)
    ranked_disp = sorted(layer_atlas, key=lambda r: r["disp_score"], reverse=True)
    print("  Most disposable layers (high trivia drop, low reasoning damage):", [r["L"] for r in ranked_disp[:24]], flush=True)
    print("  Most indispensable layers (protect!):", [r["L"] for r in ranked_disp[-12:]], flush=True)

    # -----------------------------------------------------------------------
    # PART 1B: Astra Joint Band Collapse & Interaction Tomography (~38s!)
    # -----------------------------------------------------------------------
    print("\n=== PART 1B: JOINT BAND COLLAPSE & INTERACTION TOMOGRAPHY ===", flush=True)
    BANDS = {
        "A": [5, 6, 7, 8, 9],
        "B": [15, 16, 17, 18, 19],
        "C": [25, 26, 27, 29],
        "D": [31, 32, 34],
        "E": [20, 21, 22, 23, 24],
        "F": [35, 36],
    }
    tomo_results: Dict[str, Any] = {}

    def _eval_subset(label: str, layers_list: Sequence[int], sh_sc: Optional[Dict[int, float]] = None, custom_ops: Optional[Dict[int, ResidualTransportMoEOp]] = None) -> Dict[str, Any]:
        layers_sorted = sorted(set(int(x) for x in layers_list))
        ops = custom_ops if custom_ops is not None else {L: w0_ops_gpu[L] for L in layers_sorted}
        hk = CompressedCorePluginHooks(label, engine, core_ops=ops, sh_scales=(sh_sc or {}))
        fs = fast_scr.eval(engine, hk, exact_m1=False)
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
        c, b = _compact_t36(t36), _compact_bb(bb)
        saved_B = len(layers_sorted) * (805.3 - 0.52) / 1000.0 + (0.0094 if sh_sc else 0.0)
        rem_B = 35.016 - saved_B
        print(
            f"  {label:24s} (-{saved_B:5.2f}B -> {rem_B:5.2f}B) | Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} "
            f"WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | "
            f"T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} 45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | "
            f"ec={fs['ec_min']:+.2f}",
            flush=True,
        )
        rec = {
            "layers": layers_sorted, "n_collapsed": len(layers_sorted), "saved_B": round(saved_B, 3),
            "rem_B": round(rem_B, 3), "sh_scales": sh_sc or {},
            "train36": c, "bb": b, "fast": fs,
        }
        tomo_results[label] = rec
        return rec

    # 1. All 16 subsets of A, B, C, D
    _eval_subset("0_RAW", [])
    abcd_scores: List[Tuple[float, str, List[int]]] = []
    for mask in range(1, 16):
        keys = [k for i, k in enumerate(("A", "B", "C", "D")) if (mask >> i) & 1]
        lbl = "+".join(keys)
        lays = [L for k in keys for L in BANDS[k]]
        rec = _eval_subset(lbl, lays)
        c = rec["train36"]
        # Selection metric: high Irred + AR + EOS + low T_EN + low T_ML + high saved_B!
        qual = (c["Irred_Core_p"] >= 0.78 and c["AR_p"] >= 0.50 and c["EOS_p"] >= 0.85)
        sc = (10.0 if qual else 0.0) + 2.0 * c["Irred_Core_p"] + 1.5 * c["AR_p"] - 0.15 * c["T_EN"] - 0.15 * c["T_ML"] + 0.05 * rec["saved_B"]
        abcd_scores.append((sc, lbl, lays))

    # 2. Add E, F, E+F to top 3 survivors of ABCD
    abcd_scores.sort(reverse=True)
    top3 = abcd_scores[:3]
    for _, lbl, lays in top3:
        for ext_name, ext_lays in [("E", BANDS["E"]), ("F", BANDS["F"]), ("E+F", BANDS["E"] + BANDS["F"])]:
            _eval_subset(f"{lbl}+{ext_name}", lays + ext_lays)

    # 3. Data-driven Top-K disposable layers from Part 1A (never collapsing L00-02, L10-12, L38-39 blindly unless top-ranked!)
    for K in (16, 20, 24, 28):
        top_k_lays = [r["L"] for r in ranked_disp[:K]]
        _eval_subset(f"Atlas_Top{K}", top_k_lays)

    # 4. Test best joint subset + `sh0123` (`L00=0.75, L01-03=0.0`) AND Sequential On-Policy W_0 Cascade!
    all_cands = []
    for lbl, rec in tomo_results.items():
        if lbl == "0_RAW":
            continue
        c = rec["train36"]
        feasible = (c["Irred_Core_p"] >= 0.75 and c["AR_p"] >= 0.45 and c["EOS_p"] >= 0.80 and rec["fast"]["ec_min"] >= -0.60)
        sc = (20.0 if feasible else 0.0) + 3.0 * c["Irred_Core_p"] + 2.0 * c["AR_p"] - 0.25 * max(0.0, c["T_EN"]) - 0.20 * c["T_ML"] + 0.12 * rec["saved_B"]
        all_cands.append((sc, lbl, rec["layers"]))
    all_cands.sort(reverse=True)
    best_lbl, best_lays = all_cands[0][1], all_cands[0][2]
    second_lbl, second_lays = all_cands[1][1], all_cands[1][2]
    print(f"\n[BEST JOINT CANDIDATE] {best_lbl} ({len(best_lays)}L collapsed) | 2nd: {second_lbl} ({len(second_lays)}L)", flush=True)

    sh_pur = {0: 0.75, 1: 0.0, 2: 0.0, 3: 0.0}
    _eval_subset(f"{best_lbl}+sh0123", best_lays, sh_sc=sh_pur)
    onpol_ops = fit_onpolicy_cascade_w0(engine, blob["cal_seqs"], best_lays, sh_scales={}, rank=128)
    _eval_subset(f"{best_lbl}+OnPol", best_lays, custom_ops=onpol_ops)
    onpol_ops_sh = fit_onpolicy_cascade_w0(engine, blob["cal_seqs"], best_lays, sh_scales=sh_pur, rank=128)
    _eval_subset(f"{best_lbl}+sh+OnPol", best_lays, sh_sc=sh_pur, custom_ops=onpol_ops_sh)

    # -----------------------------------------------------------------------
    # PART 1C: Instant Live Greedy Audit on Raw vs Best Joint-Collapse Winners!
    # -----------------------------------------------------------------------
    print("\n=== PART 1C: LIVE GREEDY AUDIT (Arith8 + Socratic9 + Tool7+2 + GLk64 + EntityCopy6) ===", flush=True)
    live_audits: Dict[str, Any] = {}
    live_audits["0_RAW"] = run_batched_live_audit(engine, None, "0_RAW")
    hk_best = CompressedCorePluginHooks(best_lbl, engine, core_ops=onpol_ops)
    live_audits[f"{best_lbl}+OnPol"] = run_batched_live_audit(engine, hk_best, f"{best_lbl}+OnPol")
    hk_best_sh = CompressedCorePluginHooks(f"{best_lbl}+sh", engine, core_ops=onpol_ops_sh, sh_scales=sh_pur)
    live_audits[f"{best_lbl}+sh+OnPol"] = run_batched_live_audit(engine, hk_best_sh, f"{best_lbl}+sh+OnPol")

    # Save exact JSON report
    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "raw_fast": raw_fs,
        "layer_atlas_40l": layer_atlas,
        "ranked_disposable_layers": [r["L"] for r in ranked_disp],
        "tomography": tomo_results,
        "best_candidate": {"label": best_lbl, "layers": best_lays},
        "second_candidate": {"label": second_lbl, "layers": second_lays},
        "live_audits": live_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U1 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
