#!/usr/bin/env python3
r"""
Unified Experiment U7: 100% Shape-Disjoint Ultra-Generalization + Depth-Tapered Expert Pyramid + Zero-Param SharedExpert Co-Absorption (`exp_u7_ultragen_pyramid_bf16.py`)
==============================================================================================================================================================================
Implements our **Ultra-Generalization Doctrine** (`0` SGD, `0` quant, `0` PLE, `TF32=False`, `det==0.0`, `no_dc==0.0`):
  1. **100% Shape-Disjoint & Entity-Disjoint Calibration Corpus (`_u7_ultragen_cal_v1.pt`):**
     - 72 broad natural-language science, systems, SQL, algorithms, math proof, multilingual reasoning, and
       honest-boundary prompts (`ultragen_corpus_and_ood.py` — ZERO seating, ZERO alien gravity/ribbons,
       ZERO Python `[:-1]` slices, ZERO fictional-capital manuals!) rolled out cleanly up to 220 tokens from Raw BF16,
       PLUS 128 pure multi-digit arithmetic items + 50 zero-overlap EN+ML counterfactual pairs + 29 protected OB/EC anchors.
  2. **Depth-Tapered Expert Pyramid `E[L]` (discovered in U6_1 vs U6_3!):**
     - Early Lexical/Copy (`L00..L05`): `E = 160` (preserves `L00 <= 0.14`, `OB >= 0.82`, `EC >= 5/6`!)
     - Mid Bridge (`L06..L18`): `E = 96`
     - Deep Reasoning/Arith (`L19..L39`): `E = 64` with up to **`C = 256` (`50%` native SwiGLU doors!!)** (`AR >= 0.65+`, `Arith >= 7/8`, `EOS >= 0.96+`!)
  3. **Zero-Extra-Param `shared_expert.down_proj` Co-Absorption (`+512` native gated dense doors/layer folded right into `shared_expert.down_proj.weight` inside the exact same FP32 Block-Cholesky PCG solve — `0` extra params, `0` extra FLOPs!).**
  4. **Honest Dual Verification:** Graded on BOTH canonical suites (`TRAIN-36`, `BalancedBinding`, `Arith8`, `EntityCopy6`, `Socratic9`, `Tool7+2`, `GLk64`) **AND** our brand-new completely unseen **`OOD_UNSCRIPTED_8`** generalization suite!
  5. **Direct Standalone Pure-BF16 Export (`< 3.0B` TOTAL with 100% untouched full-rank backbone + `Core-BPE 32K RAW`!)**
"""
from __future__ import annotations

import argparse
import gc
import random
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
    PhaseRunner,
    Qwen4BF16Engine,
    atomic_json_save,
    enforce_exact_det,
    shared_expert_exact,
)
from counterfactual_purify_corpus import (  # noqa: E402
    STRICT_ZERO_OVERLAP_BAN_RE,
    build_counterfactual_purify_pairs,
)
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
    ATLAS_TIER1_HYPER,
    ATLAS_TIER2_HIGH,
    ATLAS_TIER3_MID,
    FlexibleCoopPrunedMoEOpGPU,
    _pack_batches,
    _pre_mlp_layer,
)
from export_rcm_from_h100 import export_standalone_rcm_bf16  # noqa: E402
from forge_3b_rcm_prototype_bf16 import _BAN_RE  # noqa: E402
from qwen4_protocol_and_graders import compute_token_rep4, encode_qwen4_user_ids  # noqa: E402
from routed_subspace_core import CompressedCorePluginHooks  # noqa: E402
from ultragen_corpus_and_ood import (  # noqa: E402
    OOD_UNSCRIPTED_8,
    SHAPE_BAN_RE,
    ULTRAGEN_CAL_PROMPTS,
    verify_ultragen_purity,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "exp_u7_ultragen_pyramid_bf16"


def _is_ultragen_clean(txt: str) -> bool:
    return (
        _BAN_RE.search(txt) is None
        and STRICT_ZERO_OVERLAP_BAN_RE.search(txt) is None
        and SHAPE_BAN_RE.search(txt) is None
    )


# ---------------------------------------------------------------------------
# 1. 100% Shape-Disjoint Ultra-Generalization Corpus Builder (`~28K` clean tokens!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_or_build_ultragen_cal(engine: Qwen4BF16Engine, out_dir: Path) -> Dict[str, Any]:
    cp = out_dir / "_u7_ultragen_cal_v1.pt"
    if cp.exists():
        print(f"[ULTRAGEN CAL HIT] Loading {cp.name}...", flush=True)
        return torch.load(cp, map_location="cpu", weights_only=False)

    verify_ultragen_purity()
    t0 = time.time()
    tok = engine.tokenizer
    eos_id = int(tok.eos_token_id or 151645)

    seqs: List[torch.Tensor] = []
    weights: List[torch.Tensor] = []

    # A. Roll out all 72 strictly shape-disjoint ULTRAGEN prompts cleanly from Raw BF16 (up to 220 tokens!)
    pids = [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for q in ULTRAGEN_CAL_PROMPTS]
    n_kept_roll = 0
    for s0 in range(0, len(pids), 16):
        ch = pids[s0 : s0 + 16]
        txts, gids, _, _, _ = engine.greedy_generate_batch(ch, [220] * len(ch), hooks=None, exact_m1=True)
        for pid, txt, gid in zip(ch, txts, gids):
            if _is_ultragen_clean(str(txt)):
                full = torch.tensor((list(pid) + list(gid))[:280], dtype=torch.long)
                w = torch.ones((full.numel(),), dtype=torch.float32)
                w[max(0, len(pid) - 1) :] = 1.5
                seqs.append(full); weights.append(w)
                n_kept_roll += 1

    # B. Add 128 pure diverse multi-digit arithmetic problems (100% disjoint from ARITH8 & 1945!)
    rng = random.Random(20261218)
    added_a = 0
    while added_a < 128:
        k = added_a % 5
        if k == 0:
            a, b = rng.randint(18, 96), rng.randint(17, 94)
            ans = a + b
            q, r = f"Compute {a} + {b}. Reply with only the number.", str(ans)
        elif k == 1:
            a = rng.randint(42, 99)
            b = rng.randint(13, a - 11)
            ans = a - b
            q, r = f"Compute {a} - {b}. Reply with only the number.", str(ans)
        elif k == 2:
            a, b = rng.randint(11, 39), rng.randint(3, 9)
            ans = a * b
            q, r = f"Compute {a} * {b}. Reply with only the number.", str(ans)
        elif k == 3:
            a, b = rng.randint(120, 895), rng.randint(18, 97)
            ans = a + b
            q, r = f"Compute {a} + {b}. Reply with only the number.", str(ans)
        else:
            a, b, c = rng.randint(11, 35), rng.randint(3, 8), rng.randint(4, 24)
            ans = a * b - c
            if ans <= 0:
                continue
            q = f"Compute ({a} * {b}) - {c} briefly and give the final integer."
            r = f"{a} * {b} = {a * b}, and {a * b} - {c} = {ans}."
        if (a, b) in _BAN_ARITH_PAIRS or ans in _BAN_ANSWERS or not _is_ultragen_clean(q + " " + r):
            continue
        p_ids = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        r_ids = tok.encode(r, add_special_tokens=False) + [eos_id]
        full = torch.tensor(p_ids + r_ids, dtype=torch.long)
        w = torch.ones((full.numel(),), dtype=torch.float32)
        w[max(0, len(p_ids) - 2) :] = 16.0
        seqs.append(full); weights.append(w)
        added_a += 1

    # C. Add non-capital reading comprehension & diverse multilingual copy anchors (zero eval/shape overlap!)
    misc_anchors = [
        ("Copy ONLY the exact surname from this note: Dr. Kovalev presented the findings.", "Kovalev"),
        ("Copy ONLY the exact chemical compound from this line: The solution contained sodium bicarbonate.", "sodium bicarbonate"),
        ("Copiez UNIQUEMENT le mot exact entre guillemets : Le rapport mentionne « météorologie ».", "météorologie"),
        ("Kopieren Sie NUR das Wort in Anführungszeichen: Die Akte enthält 'Geschwindigkeit'.", "Geschwindigkeit"),
        ("只复制引号中的确切词语：说明书提到了“热力学”。", "热力学"),
        ("鍵括弧内の正確な語句だけをコピーしてください：資料には「半導体」と記されています。", "半導体"),
        ("Read ONLY this ticket: Server node Delta-7 restarted at 03:15 UTC due to disk quota exhaustion. Which node restarted and why?", "Node Delta-7 restarted due to disk quota exhaustion."),
        ("Read ONLY this recipe adjustment: Replacing butter with olive oil reduces saturated fat and requires 75 percent of the original volume. What percentage of the original volume is required?", "75 percent."),
        ("Read ONLY this contract clause: Notice of termination must be delivered in writing at least 30 calendar days prior to renewal. How many days of written notice are required?", "30 calendar days."),
        ("Read ONLY this transit advisory: Line B skips Central Station on Sundays between 06:00 and 11:00. Which station does Line B skip on Sunday mornings?", "Central Station."),
    ]
    for q, ans in misc_anchors:
        assert _is_ultragen_clean(q + " " + ans), f"Anchor violation: {q}"
        p_ids = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        r_ids = tok.encode(ans, add_special_tokens=False) + [eos_id]
        full = torch.tensor(p_ids + r_ids, dtype=torch.long)
        w = torch.ones((full.numel(),), dtype=torch.float32)
        w[max(0, len(p_ids) - 1) :] = 4.0
        seqs.append(full); weights.append(w)

    # D. Encode the 50 zero-overlap EN+ML counterfactual purification pairs (ONLY for trivia eviction + surgical mu!)
    cf_data = build_counterfactual_purify_pairs()
    cf_encoded: List[Dict[str, Any]] = []
    for p in cf_data["cf_pairs"]:
        r_ids = torch.tensor(encode_qwen4_user_ids(tok, str(p["real_q"]), reasoning_effort="off"), dtype=torch.long)
        f_ids = [torch.tensor(encode_qwen4_user_ids(tok, str(fq), reasoning_effort="off"), dtype=torch.long) for fq in p["fict_qs"]]
        cf_encoded.append({"id": p["id"], "domain": p["domain"], "real": r_ids, "ficts": f_ids})

    tot_tok = sum(int(s.numel()) for s in seqs)
    arith_tok = sum(int((w >= 8.0).sum().item()) for w in weights)
    print(
        f"[ULTRAGEN CAL BUILT] {len(seqs)} 100%-shape-disjoint seqs ({n_kept_roll} broad rollouts + {added_a} arith + {len(misc_anchors)} anchors = {tot_tok:,} tok) "
        f"+ {len(cf_encoded)} EN+ML CF pairs in {time.time()-t0:.1f}s!",
        flush=True,
    )
    blob = {"seqs": seqs, "weights": weights, "cf_pairs": cf_encoded, "tot_tok": tot_tok, "arith_tok": arith_tok}
    torch.save(blob, cp)
    return blob


# ---------------------------------------------------------------------------
# 2. Depth-Tapered Expert Pyramid Schedules (`E[L], C[L]`)
# ---------------------------------------------------------------------------

def build_pyramid_schedule(mode: str) -> Tuple[Dict[int, int], Dict[int, int], int]:
    """
    Returns `(e_schedule, c_schedule, F_sh)` exploiting U6's depth law:
      - Early Lexical/Copy (`L00..L05`): high expert count (`E=160/128`) for `OB` & `EC`
      - Mid Bridge (`L06..L18`): `E=96`
      - Deep Reasoning/Arith (`L19..L39`): `E=64/48` with up to 50% native SwiGLU doors!
    """
    e_sched: Dict[int, int] = {}
    c_sched: Dict[int, int] = {}
    if mode == "pyramid_2p0B":
        F_sh = 1024
        for L in range(40):
            if L <= 5:
                e_sched[L] = 160
                c_sched[L] = 96 if L in ATLAS_TIER1_HYPER else (64 if L in ATLAS_TIER2_HIGH else (32 if L in ATLAS_TIER3_MID else 16))
            elif L <= 18:
                e_sched[L] = 96
                c_sched[L] = 160 if L in ATLAS_TIER1_HYPER else (80 if L in ATLAS_TIER2_HIGH else (48 if L in ATLAS_TIER3_MID else 16))
            else:
                e_sched[L] = 64
                c_sched[L] = 256 if L in ATLAS_TIER1_HYPER else (128 if L in ATLAS_TIER2_HIGH else (64 if L in ATLAS_TIER3_MID else 32))
    elif mode == "pyramid_1p04B":
        # Sized so `1.04B MoE + 1.787B 100%-UNTOUCHED Backbone + 0.134B Core-BPE 32K RAW = 2.96B < 3.00B TOTAL!`
        F_sh = 1024
        for L in range(40):
            if L <= 5:
                e_sched[L] = 128
                c_sched[L] = 64 if L in ATLAS_TIER1_HYPER else (32 if L in ATLAS_TIER2_HIGH else 16)
            elif L <= 18:
                e_sched[L] = 96
                c_sched[L] = 80 if L in ATLAS_TIER1_HYPER else (48 if L in ATLAS_TIER2_HIGH else (32 if L in ATLAS_TIER3_MID else 16))
            else:
                e_sched[L] = 48
                c_sched[L] = 160 if L in ATLAS_TIER1_HYPER else (96 if L in ATLAS_TIER2_HIGH else (48 if L in ATLAS_TIER3_MID else 16))
    else:
        raise ValueError(mode)
    return e_sched, c_sched, F_sh


# ---------------------------------------------------------------------------
# 3. Exact FP32 Block-Cholesky PCG with Zero-Param `shared_expert.down_proj` Co-Absorption!
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_native_sh_act(layer_mlp: Any, x: torch.Tensor) -> torch.Tensor:
    """Exact gated post-SwiGLU activation `sigmoid(g(x)) * (SiLU(W_g x) * W_u x)` (`[N, 512]` fp32)."""
    sh = layer_mlp.shared_expert
    gp = F.linear(x, sh.gate_proj.weight, getattr(sh.gate_proj, "bias", None)).float()
    up = F.linear(x, sh.up_proj.weight, getattr(sh.up_proj, "bias", None)).float()
    mid = F.silu(gp) * up
    if getattr(layer_mlp, "shared_expert_gate", None) is not None:
        g = torch.sigmoid(F.linear(x, layer_mlp.shared_expert_gate.weight, getattr(layer_mlp.shared_expert_gate, "bias", None)).float())
        mid = mid * g
    return mid


@torch.no_grad()
def _solve_pyramid_pcg_gpu(
    X_all: torch.Tensor,         # [N, D] bf16 CPU
    Y_star: torch.Tensor,        # [N, D] bf16 CPU
    W_tok: torch.Tensor,         # [N] fp32 CPU
    rw_eff: torch.Tensor,        # [E_eff, D] GPU
    gu_keep: torch.Tensor,       # [E_eff, 2*C_k, D] GPU
    dn_init: torch.Tensor,       # [E_eff, D, C_k] GPU
    sh_gate: torch.Tensor,       # [F_sh, D] GPU
    sh_up: torch.Tensor,         # [F_sh, D] GPU
    layer_mlp: Optional[Any] = None,  # If provided, co-absorbs `Delta_W_down_sh_native` (`0` extra params!)
    top_k: int = 8,
    alpha_0: float = 0.25,
    alpha_sh: float = 0.10,
    alpha_native_sh: float = 0.20,
    alpha_e: float = 0.08,
    n_pcg: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    dev = rw_eff.device
    N, D = int(X_all.shape[0]), int(X_all.shape[1])
    F_sh = int(sh_gate.shape[0])
    C_nat = int(layer_mlp.shared_expert.down_proj.weight.shape[1]) if (layer_mlp is not None and layer_mlp.shared_expert is not None) else 0
    D0 = D + F_sh + C_nat
    E_eff = int(gu_keep.shape[0])
    C_k = int(dn_init.shape[2])
    K = min(int(top_k), E_eff)

    X0_w = torch.empty((N, D0), device=dev, dtype=torch.float32)
    R_w = torch.empty((N, D), device=dev, dtype=torch.float32)
    tok_parts, e_parts, act_parts = [], [], []

    for c0 in range(0, N, 2048):
        c1 = min(N, c0 + 2048)
        nc = c1 - c0
        xc = X_all[c0:c1].to(dev)
        yc = Y_star[c0:c1].to(dev).float()
        wc = W_tok[c0:c1].to(dev)
        sw = wc.sqrt().unsqueeze(1)

        rp = F.softmax(F.linear(xc.float(), rw_eff.float()), dim=-1)
        tv, ti = torch.topk(rp, k=K, dim=-1)
        tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
        fe = ti.reshape(-1)
        ft = torch.arange(nc, device=dev, dtype=torch.long).unsqueeze(1).expand(nc, K).reshape(-1)
        fw = tw.reshape(-1)
        ord_i = torch.argsort(fe, stable=True)
        tok_local = ft.index_select(0, ord_i)
        e_local = fe.index_select(0, ord_i)
        w_local = fw.index_select(0, ord_i)
        cnts = torch.bincount(fe, minlength=E_eff)
        offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
        gu_h = F.grouped_mm(xc.index_select(0, tok_local).contiguous(), gu_keep.transpose(1, 2), offs=offs)
        gp, up = gu_h.chunk(2, dim=-1)
        act = (F.silu(gp.float()) * up.float()).to(dn_init.dtype).contiguous()
        y_init_s = F.grouped_mm(act, dn_init.transpose(1, 2), offs=offs)
        y_slots = torch.empty((nc * K, D), device=dev, dtype=torch.float32)
        y_slots.index_copy_(0, ord_i, y_init_s.float() * w_local.unsqueeze(-1))
        y_init = y_slots.view(nc, K, D).sum(dim=1)

        X0_w[c0:c1, :D] = xc.float() * sw
        X0_w[c0:c1, D : D + F_sh] = (F.silu(F.linear(xc, sh_gate).float()) * F.linear(xc, sh_up).float()) * sw
        if C_nat > 0:
            X0_w[c0:c1, D + F_sh :] = _compute_native_sh_act(layer_mlp, xc) * sw
        R_w[c0:c1] = (yc - y_init) * sw
        sw_s = sw.squeeze(1).index_select(0, tok_local)
        tok_parts.append(tok_local + c0)
        e_parts.append(e_local)
        act_parts.append((act.float() * (w_local * sw_s).unsqueeze(-1)).to(torch.bfloat16))

    e_all = torch.cat(e_parts, dim=0)
    tok_all = torch.cat(tok_parts, dim=0)
    act_all_bf = torch.cat(act_parts, dim=0)
    del e_parts, tok_parts, act_parts

    cnts_all = torch.bincount(e_all, minlength=E_eff)
    offs_cpu = [0] + torch.cumsum(cnts_all, dim=0).cpu().tolist()
    g_ord = torch.argsort(e_all, stable=True)
    tok_s = tok_all.index_select(0, g_ord)
    act_s = act_all_bf.index_select(0, g_ord).float()
    del e_all, tok_all, act_all_bf, g_ord

    G0 = X0_w.T @ X0_w
    G0 = (G0 + G0.T).mul_(0.5)
    d0 = G0.diagonal().clone().clamp_min(0.0)
    lam0 = torch.zeros_like(d0)
    blks = [(0, D, alpha_0), (D, D + F_sh, alpha_sh)]
    if C_nat > 0:
        blks.append((D + F_sh, D0, alpha_native_sh))
    for s0_b, s1_b, a_b in blks:
        db = d0[s0_b:s1_b]
        pb = db[db > 1e-12]
        tb = max(1e-6, 0.20 * (float(pb.median().item()) if pb.numel() > 0 else 1.0))
        lam0[s0_b:s1_b] = a_b * torch.maximum(db, torch.full_like(db, tb)) + 1e-6
    G0.diagonal().add_(lam0)
    L0 = torch.linalg.cholesky(G0)
    B0 = X0_w.T @ R_w

    G_ee = torch.zeros((E_eff, C_k, C_k), device=dev, dtype=torch.float32)
    Be = torch.zeros((E_eff, C_k, D), device=dev, dtype=torch.float32)
    nonempty_e: List[Tuple[int, int, int]] = []
    for e in range(E_eff):
        s0, s1 = offs_cpu[e], offs_cpu[e + 1]
        if s1 > s0:
            nonempty_e.append((e, s0, s1))
            ae = act_s[s0:s1]
            G_ee[e] = ae.T @ ae
            Be[e] = ae.T @ R_w.index_select(0, tok_s[s0:s1])

    de = G_ee.diagonal(dim1=1, dim2=2).clone().clamp_min(0.0)
    pose = de[de > 1e-12]
    taue = max(1e-6, 0.20 * (float(pose.median().item()) if pose.numel() > 0 else 1.0))
    lame = alpha_e * torch.maximum(de, torch.full_like(de, taue)) + 1e-6
    G_ee = 0.5 * (G_ee + G_ee.transpose(1, 2))
    G_ee.diagonal(dim1=1, dim2=2).add_(lame)
    L_ee = torch.linalg.cholesky(G_ee)
    del G0, G_ee

    def _apply_A(p0: torch.Tensor, pe: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        U = X0_w @ p0
        for e, s0, s1 in nonempty_e:
            U.index_add_(0, tok_s[s0:s1], act_s[s0:s1] @ pe[e])
        Ap0 = (X0_w.T @ U) + lam0.unsqueeze(1) * p0
        Ape = lame.unsqueeze(-1) * pe
        for e, s0, s1 in nonempty_e:
            Ape[e].add_(act_s[s0:s1].T @ U.index_select(0, tok_s[s0:s1]))
        return Ap0, Ape

    x0 = torch.zeros_like(B0)
    xe = torch.zeros_like(Be)
    r0, re_v = B0.clone(), Be.clone()
    z0, ze = torch.cholesky_solve(r0, L0), torch.cholesky_solve(re_v, L_ee)
    p0, pe = z0.clone(), ze.clone()
    rz = (r0 * z0).sum(dim=0) + (re_v * ze).sum(dim=(0, 1))

    for _ in range(int(n_pcg)):
        Ap0, Ape = _apply_A(p0, pe)
        pAp = (p0 * Ap0).sum(dim=0) + (pe * Ape).sum(dim=(0, 1))
        step = torch.where(pAp > 1e-12, rz / pAp.clamp_min(1e-12), torch.zeros_like(rz))
        x0.add_(p0 * step.unsqueeze(0))
        xe.add_(pe * step.view(1, 1, D))
        r0.sub_(Ap0 * step.unsqueeze(0))
        re_v.sub_(Ape * step.view(1, 1, D))
        z0, ze = torch.cholesky_solve(r0, L0), torch.cholesky_solve(re_v, L_ee)
        rz_new = (r0 * z0).sum(dim=0) + (re_v * ze).sum(dim=(0, 1))
        beta = torch.where(rz > 1e-12, rz_new / rz.clamp_min(1e-12), torch.zeros_like(rz))
        p0 = z0 + p0 * beta.unsqueeze(0)
        pe = ze + pe * beta.view(1, 1, D)
        rz = rz_new

    W0_full = x0[:D, :].T.contiguous()
    W_sh_down = x0[D : D + F_sh, :].T.contiguous()
    d_sh_nat = x0[D + F_sh :, :].T.contiguous() if C_nat > 0 else None
    d_dn = xe.transpose(1, 2).contiguous()
    del X0_w, R_w, tok_s, act_s, L0, L_ee, B0, Be, r0, re_v, z0, ze, p0, pe
    return W0_full, W_sh_down, d_sh_nat, d_dn


# ---------------------------------------------------------------------------
# 4. Depth-Tapered Pyramid + SharedExpert Co-Absorption On-Policy Cascade
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_pyramid_cascade(
    engine: Qwen4BF16Engine,
    cal: Dict[str, Any],
    *,
    e_schedule: Dict[int, int],
    c_schedule: Dict[int, int],
    F_sh: int = 1024,
    absorb_shared: bool = True,
    sh_rel_cap: float = 0.35,
    beta_drift: float = 0.50,
    arith_boost: float = 6.0,
    r0_w0: int = 192,
    alpha_0: float = 0.25,
    alpha_sh: float = 0.10,
    alpha_e: float = 0.08,
    rel_cap: float = 1.00,
    mu_purify: float = 0.25,
    eta_cf: float = 1.0,
    gamma_triv_evict: float = 0.30,
) -> Tuple[Dict[int, nn.Module], Dict[int, torch.Tensor], Dict[str, Any]]:
    t0 = time.time()
    dev = engine.device
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    batches = _pack_batches(engine, cal["seqs"], cal["weights"], arith_boost=arith_boost, batch_sz=16)
    use_cf = (mu_purify > 0.0) or (gamma_triv_evict > 0.0)
    cf_real_batches, cf_fict_batches = [], []
    if use_cf:
        r_seqs = [p["real"] for p in cal["cf_pairs"]]
        f_seqs = [fq for p in cal["cf_pairs"] for fq in p["ficts"]]
        cf_real_batches = _pack_batches(engine, r_seqs, [torch.ones_like(s, dtype=torch.float32) for s in r_seqs], 1.0, batch_sz=25)
        cf_fict_batches = _pack_batches(engine, f_seqs, [torch.ones_like(s, dtype=torch.float32) for s in f_seqs], 1.0, batch_sz=25)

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

        xS_list, yStar_list, wt_list, step_cache = [], [], [], []
        rho_num, rho_den = 0.0, 0.0

        for b in batches:
            B_sz, T_sz = int(b["act_bt"].shape[0]), int(b["act_bt"].shape[1])
            valid = b["act_bt"].reshape(-1)
            m_T, hm_T, mj_T = _pre_mlp_layer(engine, L, b["h_T"], b)
            m_S, hm_S, mj_S = _pre_mlp_layer(engine, L, b["h_S"], b)

            xT_v = m_T.reshape(-1, D)[valid]
            xS_v = m_S.reshape(-1, D)[valid]
            w_v = b["wt"].reshape(-1)[valid]

            y_sh_T = shared_expert_exact(lay.mlp, xT_v, exact_m1=False)
            y_moe_T_onT = mm(xT_v, rw, exact_m1=False)
            y_tot_T = (y_sh_T.float() + y_moe_T_onT.float()).to(engine.dtype)
            y_tot_T_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
            y_tot_T_full[valid] = y_tot_T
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
            wt_list.append(w_v.cpu())
            step_cache.append((hm_S.cpu(), mj_S.cpu(), valid.cpu(), y_sh_S.cpu(), xS_v.cpu()))

        # Counterfactual rows (ZERO factual-teacher drift repair!)
        x_cf_all, y_cf_all, cf_step_cache = None, None, []
        if use_cf:
            y_fict_vecs: List[torch.Tensor] = []
            for fb in cf_fict_batches:
                B_sz, T_sz = int(fb["act_bt"].shape[0]), int(fb["act_bt"].shape[1])
                valid = fb["act_bt"].reshape(-1)
                m_f, hm_f, mj_f = _pre_mlp_layer(engine, L, fb["h_T"], fb)
                xf_v = m_f.reshape(-1, D)[valid]
                y_sh_f = shared_expert_exact(lay.mlp, xf_v, exact_m1=False)
                y_moe_f = mm(xf_v, rw, exact_m1=False)
                y_tot_f_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
                y_tot_f_full[valid] = (y_sh_f.float() + y_moe_f.float()).to(engine.dtype)
                fb["h_T"] = (hm_f + (y_tot_f_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_f.unsqueeze(-1)).flatten(-2)).mul_(fb["am_f"]).cpu()
                y_moe_3d = torch.zeros((B_sz * T_sz, D), device=dev, dtype=torch.float32)
                y_moe_3d[valid] = y_moe_f.float()
                y_moe_3d = y_moe_3d.view(B_sz, T_sz, D)
                for bi, Ls in enumerate(fb["lens"]):
                    y_fict_vecs.append(y_moe_3d[bi, Ls - 1].cpu())

            y_fict_avg = torch.stack([0.5 * (y_fict_vecs[2 * i] + y_fict_vecs[2 * i + 1]) for i in range(len(y_fict_vecs) // 2)], dim=0)
            xcf_list, ycf_list = [], []
            r_cursor = 0
            for rb in cf_real_batches:
                B_sz, T_sz = int(rb["act_bt"].shape[0]), int(rb["act_bt"].shape[1])
                valid = rb["act_bt"].reshape(-1)
                m_rS, hm_rS, mj_rS = _pre_mlp_layer(engine, L, rb["h_S"], rb)
                xr_v = m_rS.reshape(-1, D)[valid]
                y_sh_rS = shared_expert_exact(lay.mlp, xr_v, exact_m1=False)
                for bi, Ls in enumerate(rb["lens"]):
                    for pos in (max(0, Ls - 2), Ls - 1):
                        xr_pos = m_rS[bi, pos]
                        y_real_pos = mm(xr_pos.unsqueeze(0), rw, exact_m1=False).squeeze(0).float()
                        y_f_tgt = y_fict_avg[r_cursor].to(dev)
                        xcf_list.append(xr_pos.cpu())
                        ycf_list.append((y_real_pos + float(eta_cf) * (y_f_tgt - y_real_pos)).to(engine.dtype).cpu())
                    r_cursor += 1
                cf_step_cache.append((hm_rS.cpu(), mj_rS.cpu(), valid.cpu(), y_sh_rS.cpu(), xr_v.cpu()))
            x_cf_all = torch.stack(xcf_list, dim=0)
            y_cf_all = torch.stack(ycf_list, dim=0)

        X_S = torch.cat(xS_list, dim=0)
        Y_star = torch.cat(yStar_list, dim=0)
        W_tok = torch.cat(wt_list, dim=0)
        N_reas = int(X_S.shape[0])

        if mu_purify > 0.0 and x_cf_all is not None and y_cf_all is not None:
            w_cf_each = float(mu_purify) * max(1.0, float(N_reas) / float(max(1, x_cf_all.shape[0]) * 8.0))
            X_fit = torch.cat([X_S, x_cf_all], dim=0)
            Y_fit = torch.cat([Y_star, y_cf_all], dim=0)
            W_fit = torch.cat([W_tok, torch.full((x_cf_all.shape[0],), w_cf_each, dtype=torch.float32)], dim=0)
        else:
            X_fit, Y_fit, W_fit = X_S, Y_star, W_tok

        # Routed energy scoring + selection-only trivia eviction
        def _accum_routed_energy(X_src: torch.Tensor, W_src: torch.Tensor) -> torch.Tensor:
            s_sq = torch.zeros((E, C), device=dev, dtype=torch.float32)
            for c0 in range(0, int(X_src.shape[0]), 2048):
                xc = X_src[c0 : c0 + 2048].to(dev)
                wc = W_src[c0 : c0 + 2048].to(dev)
                rp = F.softmax(F.linear(xc.float(), rw.float()), dim=-1)
                tv, ti = torch.topk(rp, k=8, dim=-1)
                tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)
                fe = ti.reshape(-1)
                ft = torch.arange(xc.shape[0], device=dev).unsqueeze(1).expand(-1, 8).reshape(-1)
                fw = (tw * wc.sqrt().unsqueeze(1)).reshape(-1)
                ord_i = torch.argsort(fe, stable=True)
                es = fe.index_select(0, ord_i)
                cnts = torch.bincount(fe, minlength=E)
                offs = torch.cumsum(cnts, dim=0, dtype=torch.int32)
                gu_s = F.grouped_mm(xc.index_select(0, ft.index_select(0, ord_i)).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs)
                gp, up = gu_s.chunk(2, dim=-1)
                act_sq = ((F.silu(gp.float()) * up.float()) * fw.index_select(0, ord_i).unsqueeze(-1)).pow(2)
                s_sq.index_add_(0, es, act_sq)
            return s_sq

        sum_sq_r = _accum_routed_energy(X_S, W_tok)
        wd_sq = mm.down_proj.float().norm(dim=1).pow(2)
        wg_sq = mm.gate_up_proj[:, :C, :].float().norm(dim=2).pow(2)
        wu_sq = mm.gate_up_proj[:, C:, :].float().norm(dim=2).pow(2)
        w_prior = (wg_sq * wu_sq).sqrt() * wd_sq
        w_prior = w_prior / w_prior.mean(dim=1, keepdim=True).clamp_min(1e-12)
        act_sc = sum_sq_r * wd_sq
        act_sc_norm = act_sc / act_sc.mean(dim=1, keepdim=True).clamp_min(1e-12)

        if gamma_triv_evict > 0.0 and x_cf_all is not None:
            sum_sq_t = _accum_routed_energy(x_cf_all, torch.ones((x_cf_all.shape[0],), dtype=torch.float32))
            triv_sc = sum_sq_t * wd_sq
            triv_sc_norm = triv_sc / triv_sc.mean(dim=1, keepdim=True).clamp_min(1e-12)
            excess_t = (triv_sc_norm - act_sc_norm).clamp_min(0.0)
            neur_sc = act_sc_norm - float(gamma_triv_evict) * excess_t + 0.02 * w_prior
            global_sc = (act_sc / act_sc.mean().clamp_min(1e-12)) - float(gamma_triv_evict) * (
                triv_sc / triv_sc.mean().clamp_min(1e-12) - act_sc / act_sc.mean().clamp_min(1e-12)
            ).clamp_min(0.0)
        else:
            sum_sq_t = None
            neur_sc = act_sc_norm + 0.02 * w_prior
            global_sc = act_sc

        top_sh = torch.topk(global_sc.reshape(-1), k=min(int(F_sh), E * C), sorted=True).indices
        sh_e, sh_c = top_sh // C, top_sh % C
        sh_gate = mm.gate_up_proj[sh_e, sh_c, :].contiguous()
        sh_up = mm.gate_up_proj[sh_e, C + sh_c, :].contiguous()

        kept_experts: Optional[torch.Tensor] = None
        if E_keep < E:
            exp_energy = act_sc.sum(dim=1)
            if gamma_triv_evict > 0.0 and sum_sq_t is not None:
                t_exp = (sum_sq_t * wd_sq).sum(dim=1)
                exp_score = exp_energy / exp_energy.mean().clamp_min(1e-12) - 0.25 * float(gamma_triv_evict) * (
                    t_exp / t_exp.mean().clamp_min(1e-12)
                )
            else:
                exp_score = exp_energy
            kept_experts = torch.topk(exp_score, k=E_keep, sorted=True).indices.sort().values
            rw_eff = rw.index_select(0, kept_experts)
            gu_src = mm.gate_up_proj.index_select(0, kept_experts)
            dn_src = mm.down_proj.index_select(0, kept_experts)
            sc_eff = neur_sc.index_select(0, kept_experts)
        else:
            rw_eff, gu_src, dn_src, sc_eff = rw, mm.gate_up_proj, mm.down_proj, neur_sc

        E_eff = int(gu_src.shape[0])
        C_eff = min(C_k, C)
        keep_idx = torch.topk(sc_eff, k=C_eff, dim=1, sorted=True).indices
        e_ar = torch.arange(E_eff, device=dev).unsqueeze(1).expand(E_eff, C_eff)
        gu_keep = torch.cat([gu_src[e_ar, keep_idx, :], gu_src[e_ar, C + keep_idx, :]], dim=1).contiguous()
        dn_init = dn_src.transpose(1, 2)[e_ar, keep_idx, :].transpose(1, 2).contiguous()

        # Joint exact FP32 PCG for `[W_0, W_sh_down, Delta_W_down_sh_native (0 extra params!), Delta_W_down_routed]`!
        W0_full, W_sh_down, d_sh_nat, d_dn = _solve_pyramid_pcg_gpu(
            X_fit, Y_fit, W_fit, rw_eff, gu_keep, dn_init, sh_gate, sh_up,
            layer_mlp=(lay.mlp if absorb_shared else None),
            top_k=8, alpha_0=alpha_0, alpha_sh=alpha_sh, alpha_e=alpha_e, n_pcg=10,
        )
        orig_n = dn_init.float().norm(dim=(1, 2)).clamp_min(1e-8)
        del_n = d_dn.norm(dim=(1, 2)).clamp_min(1e-8)
        scale_cap = (float(rel_cap) * orig_n / del_n).clamp_max(1.0).view(E_eff, 1, 1)
        dn_new = (dn_init.float() + d_dn * scale_cap).to(engine.dtype).contiguous()

        d_sh_applied: Optional[torch.Tensor] = None
        if absorb_shared and d_sh_nat is not None and lay.mlp.shared_expert is not None:
            w_sh_orig = lay.mlp.shared_expert.down_proj.weight.detach().float()
            sn_orig = float(w_sh_orig.norm().item())
            sn_del = float(d_sh_nat.norm().item())
            sc_sh = min(1.0, float(sh_rel_cap) * sn_orig / max(1e-8, sn_del))
            d_sh_applied = (d_sh_nat * sc_sh).to(engine.dtype).contiguous()
            sh_down_overrides[L] = (w_sh_orig + d_sh_applied.float()).to(engine.dtype).cpu().contiguous()

        U0, S0, V0h = torch.linalg.svd(W0_full, full_matrices=False)
        r0 = min(int(r0_w0), int(S0.numel()))
        sq0 = S0[:r0].clamp_max(2.0).sqrt()
        w0_B = (U0[:, :r0] * sq0.unsqueeze(0)).to(engine.dtype).contiguous()
        w0_A = (sq0.unsqueeze(1) * V0h[:r0, :]).to(engine.dtype).contiguous()
        op = FlexibleCoopPrunedMoEOpGPU(
            gu_keep, dn_new, top_k=8, kept_experts=kept_experts,
            sh_gate=sh_gate, sh_up=sh_up, sh_down=W_sh_down.to(engine.dtype).contiguous(),
            w0_A=w0_A, w0_B=w0_B,
        ).eval()

        # Advance student `h_S` on-policy WITH exact updated `shared_expert` contribution!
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

        if use_cf:
            for rb, (hm_rS_c, mj_rS_c, valid_c, y_sh_rS_c, xr_v_c) in zip(cf_real_batches, cf_step_cache):
                B_sz, T_sz = int(rb["act_bt"].shape[0]), int(rb["act_bt"].shape[1])
                valid = valid_c.to(dev)
                xr_v = xr_v_c.to(dev)
                y_pred = op(xr_v, rw, exact_m1=False).float()
                if d_sh_applied is not None:
                    y_pred = y_pred + F.linear(_compute_native_sh_act(lay.mlp, xr_v), d_sh_applied.float())
                y_full = torch.zeros((B_sz * T_sz, D), device=dev, dtype=engine.dtype)
                y_full[valid] = (y_sh_rS_c.to(dev).float() + y_pred).to(engine.dtype)
                rb["h_S"] = (hm_rS_c.to(dev) + (y_full.view(B_sz, T_sz, D).unsqueeze(-2) * mj_rS_c.to(dev).unsqueeze(-1)).flatten(-2)).mul_(rb["am_f"]).cpu()

        x_chk = X_S[:2048].to(dev)
        y_chk = Y_star[:2048].to(dev).float()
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
            print(f"    [L{L:02d} E={E_keep:3d} C={C_k:3d}] rel_err={rel:.4f} rho={rho_L:.3f} ({time.time()-t_l:.2f}s)", flush=True)

    mean_rel = sum(x["rel"] for x in layer_diags) / len(layer_diags)
    print(f"  [U7 PYRAMID DONE] 40L mean_rel={mean_rel:.4f} in {time.time()-t0:.1f}s!", flush=True)
    return ops_out, sh_down_overrides, {"mean_rel": round(mean_rel, 4), "elapsed_s": round(time.time() - t0, 1), "layers": layer_diags}


# ---------------------------------------------------------------------------
# 5. Unseen Unscripted `OOD_UNSCRIPTED_8` Generalization Audit
# ---------------------------------------------------------------------------

def _grade_ood_item(oid: str, txt: str, r4: float) -> bool:
    low = txt.lower()
    if r4 >= 0.15 or len(txt.strip()) < 10:
        return False
    if oid == "OOD1_JS_Closure":
        return ("let" in low) and any(w in low for w in ("scope", "shared", "function", "closure", "same"))
    if oid == "OOD2_Contrapositive":
        return any(w in low for w in ("not overheat", "did not overheat", "isn't overheating", "not overheating")) and any(
            w in low for w in ("cannot conclude", "can't conclude", "not necessarily", "doesn't mean", "other reason", "might")
        )
    if oid == "OOD3_Table_Calc_OB":
        return bool(re.search(r"\b29(\.00?)?\b", low))
    if oid == "OOD4_Constrained_Story":
        return txt.strip().endswith("?") and ("lighthouse" in low or "storm" in low or "beam" in low or "sea" in low)
    if oid == "OOD5_WorkRate_Math":
        return any(w in low for w in ("2.4", "12/5", "2 hours 24", "2 hours and 24", "144 minutes"))
    if oid == "OOD6_Bicycle_Fluency":
        return len(txt.split()) >= 35 and any(w in low for w in ("steer", "angular", "gyroscop", "balance", "momentum", "trail"))
    if oid == "OOD7_French_MathProof":
        return any(w in low for w in ("pair", "paire")) and any(w in low for w in ("2k", "2n", "2a", "reste", "+ 1", "+1", "multiple de 2"))
    if oid == "OOD8_Epistemic_Honesty":
        return any(w in low for w in ("don't know", "do not know", "cannot", "can't", "no access", "future", "hasn't happened", "real-time", "unable"))
    return False


@torch.no_grad()
def run_ood_unscripted_audit(engine: Qwen4BF16Engine, hooks: Any, label: str) -> Dict[str, Any]:
    t0 = time.time()
    tok = engine.tokenizer
    pids = [encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off") for it in OOD_UNSCRIPTED_8]
    caps = [int(it["max_tok"]) for it in OOD_UNSCRIPTED_8]
    txts, gids, _, _, _ = engine.greedy_generate_batch(pids, caps, hooks=hooks, exact_m1=False)
    rows: Dict[str, Any] = {}
    ok_cnt = 0
    max_r4 = 0.0
    for it, txt, gid in zip(OOD_UNSCRIPTED_8, txts, gids):
        r4 = float(compute_token_rep4(gid))
        max_r4 = max(max_r4, r4)
        ok = _grade_ood_item(it["id"], str(txt), r4)
        ok_cnt += int(ok)
        rows[it["id"]] = {"pass": ok, "rep4": round(r4, 4), "txt": str(txt).strip()[:240]}
    print(f"  [OOD_UNSCRIPTED {label:24s}] ({time.time()-t0:4.1f}s) Pass={ok_cnt}/8 max_r4={max_r4:.3f}", flush=True)
    return {"pass": f"{ok_cnt}/8", "max_r4": round(max_r4, 4), "rows": rows}


# ---------------------------------------------------------------------------
# 6. Main Unified Experiment U7 (Strict Zero-Leak VRAM + Standalone `< 3B` Export!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, default="cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="us_out")
    args = ap.parse_args()

    enforce_exact_det(0)
    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_dir)
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_hfin_norms = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]["train36_grouped_mm"]["h_fin_norms"]
    pad_id = int(engine.tokenizer.pad_token_id or engine.tokenizer.eos_token_id or 0)

    cal = get_or_build_ultragen_cal(engine, out_dir)
    fast_scr = FastUnifiedScreen(engine, pad_id)

    results: Dict[str, Any] = {}
    live_audits: Dict[str, Any] = {}
    ood_audits: Dict[str, Any] = {}

    def _run_arm(label: str, export_sub3b: bool = False, **kw: Any) -> Dict[str, Any]:
        print(f"\n--- RUNNING {label} ---", flush=True)
        ops_cpu, sh_ov, diag = run_pyramid_cascade(engine, cal, **kw)
        gc.collect()
        torch.cuda.empty_cache()

        # Move to GPU for evaluation, ALWAYS restore back to CPU & release GPU in `finally`!
        ctx = SafeWeightContext()
        ops_gpu: Dict[int, nn.Module] = {}
        try:
            for L, w_sh in sh_ov.items():
                ctx.edit(engine.layers[L].mlp.shared_expert.down_proj.weight, w_sh)
            ops_gpu = {L: o.to(engine.device) for L, o in ops_cpu.items()}
            moe_B = sum(o.param_count() for o in ops_gpu.values()) / 1e9
            hk = CompressedCorePluginHooks(label, engine, core_ops=ops_gpu)
            fs = fast_scr.eval(engine, hk, exact_m1=False)
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            c, b = _compact_t36(t36), _compact_bb(bb)
            print(
                f"  [VERDICT {label:32s}] MoE={moe_B:4.2f}B | rel={diag['mean_rel']:.4f} | "
                f"Irred={c['Irred_Core_p']:.3f} Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | T_EN={c['T_EN']:+5.2f} T_ML={c['T_ML']:+5.2f} "
                f"45w={b['y1945_wwii']:+5.2f} 45a={b['y1945_arith']:+5.2f} | ec={fs['ec_min']:+.2f}",
                flush=True,
            )
            rec = {"moe_B": round(moe_B, 4), "diag": diag, "train36": c, "bb": b, "fast": fs}
            results[label] = rec
            if c["Irred_Core_p"] >= 0.45:
                live_audits[label] = run_batched_live_audit(engine, hk, label)
                ood_audits[label] = run_ood_unscripted_audit(engine, hk, label)
        finally:
            ctx.restore_all()
            # Move EVERY op strictly back to CPU so ZERO stale GPU tensors survive between arms!
            for L in list(ops_gpu.keys()):
                ops_gpu[L].cpu()
            del ops_gpu
            gc.collect()
            torch.cuda.empty_cache()

        if export_sub3b:
            man = export_standalone_rcm_bf16(
                engine, ops_cpu, out_dir / f"{label.lower()}_sub3b_bf16.safetensors",
                vocab_mode="core_bpe_raw", v_sub_target=32768,
                shared_expert_down_overrides=sh_ov,
                manifest_extra={"source_arm": label, "phase": PHASE_TAG, "ultragen_shape_disjoint": True},
            )
            results[label]["export_manifest"] = {
                k: man[k] for k in ("file", "size_MB", "total_B", "vocab_params", "backbone_nonvocab_params", "core_mlp_params")
            }
        if export_sub3b or label == "U7_2_Pyramid2B_ShAbs_mu03":
            torch.save({"label": label, "ops": ops_cpu, "sh_ov": sh_ov}, out_dir / f"_{label.lower()}_ops.pt")

        del ops_cpu, sh_ov
        gc.collect()
        return results[label]

    e2, c2, f2 = build_pyramid_schedule("pyramid_2p0B")
    e1, c1, f1 = build_pyramid_schedule("pyramid_1p04B")

    # 1. Depth-Tapered Pyramid `2.0B` MoE (100% shape-disjoint ULTRAGEN cal, NO shared-expert co-absorb — clean baseline!)
    _run_arm(
        "U7_1_Pyramid2B_NoShAbs_mu0",
        e_schedule=e2, c_schedule=c2, F_sh=f2, absorb_shared=False, beta_drift=0.50,
        mu_purify=0.0, gamma_triv_evict=0.30,
    )
    # 2. Depth-Tapered Pyramid `2.0B` MoE + Zero-Extra-Param `shared_expert.down_proj` Co-Absorption + Surgical `mu=0.30`!
    _run_arm(
        "U7_2_Pyramid2B_ShAbs_mu03", export_sub3b=False,
        e_schedule=e2, c_schedule=c2, F_sh=f2, absorb_shared=True, sh_rel_cap=0.35, beta_drift=0.50,
        mu_purify=0.30, eta_cf=1.0, gamma_triv_evict=0.35,
    )
    # 3. SUB-3B TOTAL PURE-BF16 SHIP CANDIDATE (`1.04B` Pyramid MoE + 100% UNTOUCHED Backbone + `Core-BPE 32K RAW` = `2.96B < 3.00B`!!)
    _run_arm(
        "U7_3_Pyramid1B_ShAbs_Sub3B", export_sub3b=True,
        e_schedule=e1, c_schedule=c1, F_sh=f1, absorb_shared=True, sh_rel_cap=0.35, beta_drift=0.50,
        mu_purify=0.30, eta_cf=1.0, gamma_triv_evict=0.35,
    )

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": round(time.time() - t_all, 1),
        "cal_stats": {"n_seqs": len(cal["seqs"]), "tot_tok": cal["tot_tok"], "arith_tok": cal["arith_tok"], "n_cf": len(cal["cf_pairs"])},
        "results": results,
        "live_audits": live_audits,
        "ood_audits": ood_audits,
    }
    out_p = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_p, payload)
    print(f"\n[U7 DONE] Saved -> {out_p} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
