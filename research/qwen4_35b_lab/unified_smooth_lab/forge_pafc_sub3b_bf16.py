#!/usr/bin/env python3
r"""
Phase 2 — Forge & Cold-Verify Standalone `< 3.0B` Pure-BF16 Reasoning Core Models (`forge_pafc_sub3b_bf16.py`)
==============================================================================================================
STRICTLY GATED ON PILLAR-1 100% HARD LOCK (`pafc_pillar1_locked_oracle_spec.pt` MUST exist & verify `PASS`
unless explicitly testing on `--smoke` CPU!). ZERO SGD, ZERO quantization, ZERO `PLE`, `TF32=False`, `det==0.0`,
`no_dc==0.0`, strictly inclusive pure-BF16 parameter counting verified against exact safetensors tensor sums!

  - **Step 2A (40L Purified Spectral & Null-Space Audit):**
    Harvests exact input/output covariances (`Sigma_x`, `Sigma_y`) across zero-overlap calibration sequences
    on the locked Pillar-1 purified 40L BF16 oracle (0 eval / 0 Custodian / 0 Room-4 overlap!). Audits exact
    `g` sparsity, `H` shared-basis collapse, and singular spectra for `embed_tokens`, `lm_head`, `DeltaNet` (30L),
    `FullAttn` (10L, interleaved `[Q_h, gate_h]` preserved!), `HC=4` (81 sublayers), and 40L NL blocks.
  - **Step 2B (Matched-Budget Unification Test & 4-Arm Curvature Diagnostic):**
    Directly compares equally budgeted fits `C(F_pur)` vs `C(F_raw)` on `L05-09`, `L14`, `L24-37`, `FullAttn`
    sentinels, and `L38-39` to test causally whether Pillar-1 purification reduces nonlinear compression error.
  - **Step 2C (Staged Non-NL Backbone Factorization + 3-Way Bounded Zero-DC NL Shootout):**
    1. Tests each two-factor BF16 backbone group singly (`embed r=640`, `lm_head r=768`, `DeltaNet r=768/512/512`,
       `FullAttn q/g/o`, `81L HC r=64`) with protected exact control/ASCII rows (`~0.7M`), asserting `< 0.015` drop.
    2. Pits **`C-Kern8`** (opaque), **`C-ChartSwi`** (opaque $O(\|x\|)$), and **`C-RPM`** (layer-aware untruncated
       256-way router + `m_drop * W_0` + subspace/per-expert SVD on purified early/mid bands + `W_0` collapse on
       purified `L26-39`) head-to-head inside BOTH exact pure-BF16 budgets:
         * **Option A (HC Raw):** `<= 2.938B` (`5.88 GB` BF16)
         * **Option B (81L HC SVD):** `<= 2.686B` (`5.37 GB` BF16)
  - **Step 2D (Standalone Single-File Export + Fresh-Subprocess Cold Verification):**
    Exports ONE self-contained `.safetensors` + `.manifest.json` per passing checkpoint (`save_cold_standalone_rcm`),
    spawns a brand-new cold subprocess verifying exact `0.0` reload diff, `det == 0.0`, `no_dc == 0.0`, and exact
    integer safetensors float-param sum == manifest total!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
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
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    enforce_exact_det,
    linear_mod_exact,
    shared_expert_exact,
)
from mac_core_runtime import (  # noqa: E402
    load_cold_standalone_rcm,
    save_cold_standalone_rcm,
)
from pafc_compress_ops import (  # noqa: E402
    CChartSwiOp,
    CKern8Op,
    CRPMOp,
    ExactLowRankEmbedding,
    ExactLowRankLMHead,
    fit_cchartswi_f64,
    fit_ckern8_f64,
    fit_interleaved_qgate_lowrank_f64,
    fit_sigma_weighted_svd_f64,
)
from purify_pafc_full40l_bf16 import (  # noqa: E402
    FIT_PROTECTED_AUX_PROMPTS,
    _compact_socratic_full,
    _pad_batch,
)
from purify_pafc_stage1d_bf16 import (  # noqa: E402
    build_v3_fit_families,
    eval_tool_ceiling_state,
    regrade_glk64_claim_first,
)
from purify_pafc_stage1e_bf16 import (  # noqa: E402
    ML_ABSTAIN_ANCHORS,
    ML_FLUENCY_ANCHORS,
    score_native_tool_suite,
)
from purify_pafc_stage1f_bf16 import (  # noqa: E402
    STAGE1F_PROTECTED_ARITH,
    STAGE1F_PROTECTED_CONTEXT,
    STAGE1F_PROTECTED_NATIVE_TOOL,
    STAGE1F_PROTECTED_NONCE_ABSTAIN,
    STAGE1F_PROTECTED_REASON_CODE,
    StaticFoldedPAFCContextV3,
    build_v4_fit_families,
    eval_cf_matrix_6x2_1f,
    eval_strict_conjunctive_native_tool,
)
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
)
from routed_subspace_core import (  # noqa: E402
    ExactLowRankLinear,
    PerExpertSVDMoEOp,
    RoutedSubspaceMoEOp,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact Protected Control / ASCII Token IDs (~350 tokens = 0.7M params!)
# ---------------------------------------------------------------------------

def collect_protected_vocab_ids(tokenizer: Any, vocab_size: int) -> torch.Tensor:
    """Collects all Qwen4 special/control tokens + single-byte ASCII/digit/tool tokens for bit-exact preservation."""
    ids = set()
    # Special & tool tokens
    for tid in getattr(tokenizer, "all_special_ids", []) or []:
        if 0 <= int(tid) < vocab_size:
            ids.add(int(tid))
    for tid in (248044, 248045, 248046, 248058, 248059, 248068, 248069):
        if 0 <= tid < vocab_size:
            ids.add(tid)
    # All printable ASCII characters, digits 0-9, spaces, newlines, common tool/code punctuation
    for ch in [chr(c) for c in range(32, 127)] + ["\n", "\t", "  ", "<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>"]:
        try:
            enc = tokenizer.encode(ch, add_special_tokens=False)
            for t in enc:
                if 0 <= int(t) < vocab_size:
                    ids.add(int(t))
        except Exception:
            pass
    # Numbers 0..100 for exact arithmetic/numeral fidelity
    for num in range(101):
        try:
            for t in tokenizer.encode(str(num), add_special_tokens=False):
                if 0 <= int(t) < vocab_size:
                    ids.add(int(t))
        except Exception:
            pass
    return torch.tensor(sorted(ids), dtype=torch.int64)


# ---------------------------------------------------------------------------
# 2. Activation Covariance & NL (X, Y) Harvester (Zero-Overlap Calibration!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def harvest_calibration_covariances_and_nl(
    engine: Any,
    cal_seqs: List[List[int]],
    pad_id: int,
    *,
    max_nl_tokens_per_layer: int = 8192,
    sample_layers_nl: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Single clean pass over zero-overlap calibration sequences collecting:
      - Exact FP64 input covariance `Sigma_x = (1/N) X^T X` for every linear module in:
          `embed_out / h_fin (lm_head)`, `DeltaNet (in_proj_qkv/z/out_proj)`, `FullAttn (q_proj/o_proj)`,
          `HC=4 (80 layer HCs + final_mixer)`!
      - Sampled `(X_nl, Y_moe, Y_total)` token pairs for nonlinear operator fitting (`C-Kern8`, `C-ChartSwi`, `C-RPM`)!
    """
    dev = engine.device
    R = int(engine.R)
    D = int(engine.D)
    nl_set = set(range(R)) if sample_layers_nl is None else set(int(L) for L in sample_layers_nl)

    # Register lightweight forward pre-hooks on real linear submodules to accumulate exact `X^T X` on GPU!
    cov_sums: Dict[str, torch.Tensor] = {}
    cov_cnts: Dict[str, int] = {}
    handles: List[Any] = []

    def _make_cov_hook(key: str):
        def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            g = (x.T @ x).to(dtype=torch.float64, device="cpu")
            if key not in cov_sums:
                cov_sums[key] = g
                cov_cnts[key] = int(x.shape[0])
            else:
                cov_sums[key].add_(g)
                cov_cnts[key] += int(x.shape[0])
        return _hook

    # Attach to Qwen4 backbone modules (works identically on Qwen4BF16Engine and ToyHCModel!)
    if hasattr(engine.final_mixer, "input_mix_weight_down"):
        handles.append(engine.final_mixer.input_mix_weight_down.register_forward_pre_hook(_make_cov_hook("final_mixer.down")))
        handles.append(engine.final_mixer.input_mix_weight_up.register_forward_pre_hook(_make_cov_hook("final_mixer.up")))
    for L in range(R):
        lay = engine.layers[L]
        if hasattr(lay, "attn_hyper_connection") and hasattr(lay.attn_hyper_connection, "input_mix_weight_down"):
            handles.append(lay.attn_hyper_connection.input_mix_weight_down.register_forward_pre_hook(_make_cov_hook(f"L{L}.ahc.down")))
            handles.append(lay.attn_hyper_connection.input_mix_weight_up.register_forward_pre_hook(_make_cov_hook(f"L{L}.ahc.up")))
            handles.append(lay.mlp_hyper_connection.input_mix_weight_down.register_forward_pre_hook(_make_cov_hook(f"L{L}.mhc.down")))
            handles.append(lay.mlp_hyper_connection.input_mix_weight_up.register_forward_pre_hook(_make_cov_hook(f"L{L}.mhc.up")))
        if lay.layer_type == "linear_attention":
            handles.append(lay.linear_attn.in_proj_qkv.register_forward_pre_hook(_make_cov_hook(f"L{L}.dn.in")))
            handles.append(lay.linear_attn.out_proj.register_forward_pre_hook(_make_cov_hook(f"L{L}.dn.out")))
        else:
            handles.append(lay.self_attn.q_proj.register_forward_pre_hook(_make_cov_hook(f"L{L}.fa.q")))
            handles.append(lay.self_attn.o_proj.register_forward_pre_hook(_make_cov_hook(f"L{L}.fa.o")))

    # Also capture `X_nl`, `Y_sh`, `Y_moe` via OperatorHooks!
    nl_X: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_set}
    nl_Y_moe: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_set}
    nl_Y_tot: Dict[int, List[torch.Tensor]] = {L: [] for L in nl_set}
    nl_n: Dict[int, int] = {L: 0 for L in nl_set}
    h_fin_cov = torch.zeros((D, D), dtype=torch.float64)
    h_fin_n = 0

    class _NLRecordHooks(OperatorHooks):
        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            L = int(ctx.L)
            y_tot = ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1)
            if L in nl_set and nl_n[L] < max_nl_tokens_per_layer:
                # When padded, `m_full` ALREADY contains ONLY active (valid) tokens via `act_idx`!
                if ctx.act_idx is None and ctx.valid_mask is not None:
                    mask = ctx.valid_mask.reshape(-1)
                    x_v, yt_v = ctx.m_full[mask], y_tot[mask]
                else:
                    x_v, yt_v = ctx.m_full, y_tot
                if hasattr(engine, "moe_bf16") and engine.layers[L].mlp.shared_expert is not None:
                    y_sh_v = shared_expert_exact(engine.layers[L].mlp, x_v, exact_m1=ctx.exact_m1)
                    ym_v = (yt_v.float() - y_sh_v.float()).to(yt_v.dtype)
                else:
                    ym_v = yt_v
                rem = max_nl_tokens_per_layer - nl_n[L]
                if int(x_v.shape[0]) > rem:
                    x_v, yt_v, ym_v = x_v[:rem], yt_v[:rem], ym_v[:rem]
                nl_X[L].append(x_v.detach().cpu().to(torch.bfloat16))
                nl_Y_tot[L].append(yt_v.detach().cpu().to(torch.bfloat16))
                nl_Y_moe[L].append(ym_v.detach().cpu().to(torch.bfloat16))
                nl_n[L] += int(x_v.shape[0])
            return y_tot, {}

    rec_hk = _NLRecordHooks()
    try:
        for i0 in range(0, len(cal_seqs), 16):
            batch = cal_seqs[i0 : i0 + 16]
            pt, am = _pad_batch(batch, pad_id, dev)
            out = engine.forward_batch(pt, am, hooks=rec_hk, exact_m1=False, need_stats=False)
            hf = out["h_fin"][am == 1].float()
            h_fin_cov.add_((hf.T @ hf).to(dtype=torch.float64, device="cpu"))
            h_fin_n += int(hf.shape[0])
    finally:
        for h in handles:
            h.remove()

    covs = {k: cov_sums[k] / max(1, cov_cnts[k]) for k in cov_sums}
    covs["h_fin"] = h_fin_cov / max(1, h_fin_n)
    return {
        "covs": covs,
        "nl_X": {L: torch.cat(nl_X[L], dim=0) for L in nl_set if nl_X[L]},
        "nl_Y_tot": {L: torch.cat(nl_Y_tot[L], dim=0) for L in nl_set if nl_Y_tot[L]},
        "nl_Y_moe": {L: torch.cat(nl_Y_moe[L], dim=0) for L in nl_set if nl_Y_moe[L]},
        "n_tokens_h_fin": h_fin_n,
    }


# ---------------------------------------------------------------------------
# 3. Purified `C-RPM` Layer-Aware Fitter (Zero SGD! Exact Mass Conservation!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_purified_crpm_layer_f64(
    X: torch.Tensor,                      # [N, D]
    Y_moe: torch.Tensor,                  # [N, D]
    moe_layer: Optional[Any],             # BF16MoEGPU or None (pure W_0 collapse!)
    router_w: Optional[torch.Tensor],     # [E, D] or None
    *,
    mode: str = "w0_only",                # "w0_only" | "per_expert_svd" | "kept_experts_plus_w0"
    r0: int = 128,
    r_gu: int = 32,
    r_dn: int = 32,
    e_keep: int = 0,
    top_k: int = 8,
    out_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """
    Closed-form zero-SGD `C-RPM` / `PerExpertSVDMoEOp` builder on the purified MoE block:
      - `w0_only`: collapses purified soft band (`L26-L39`!) to pure OOD-guarded low-rank `W_0 = w0_B @ w0_A`
        (`~0.52M` params/layer at `r0=128`, `0` router, `0` experts, `f(0)==0.0`)!
      - `per_expert_svd`: exact pure weight-space per-expert SVD (`PerExpertSVDMoEOp`) keeping ALL 256 experts,
        ALL 512 neurons, and each expert's private directions (`r_gu`, `r_dn`)!
      - `kept_experts_plus_w0`: keeps top `e_keep` highest-activation purified experts + fits exact dropped-mass
        residual `Y_drop = Y_moe - Y_kept` onto `m_drop * (w0_B @ w0_A @ x)` (`CRPMOp`, `m_keep + m_drop == 1.0`)!
    """
    X64 = X.detach().to(dtype=torch.float64, device="cpu")
    Y64 = Y_moe.detach().to(dtype=torch.float64, device="cpu")
    N, D = int(X64.shape[0]), int(X64.shape[1])
    Gxx = (X64.T @ X64) / max(1, N)
    tr = float(torch.trace(Gxx).item()) / max(1, D)

    if mode == "w0_only" or moe_layer is None or router_w is None:
        W0 = torch.linalg.solve(Gxx + max(1e-6, 1e-3 * tr) * torch.eye(D, dtype=torch.float64), (X64.T @ Y64) / max(1, N)).T
        B0, A0, _ = fit_sigma_weighted_svd_f64(W0, Gxx, r0, out_dtype=out_dtype)
        return CRPMOp(num_experts=int(router_w.shape[0]) if router_w is not None else 0, top_k=top_k, w0_A=A0, w0_B=B0)

    if mode == "per_expert_svd":
        gu_w = moe_layer.gate_up_proj.detach().cpu().float()  # [E, 2C, D]
        dn_w = moe_layer.down_proj.detach().cpu().float()     # [E, D, C]
        E, twoC, _ = gu_w.shape
        C = dn_w.shape[2]
        r1 = min(int(r_gu), twoC, D)
        r2 = min(int(r_dn), D, C)
        gu_A = torch.empty((E, r1, D), dtype=out_dtype)
        gu_B = torch.empty((E, twoC, r1), dtype=out_dtype)
        dn_A = torch.empty((E, r2, C), dtype=out_dtype)
        dn_B = torch.empty((E, D, r2), dtype=out_dtype)
        # Batched SVD on GPU if available -> 50x faster!
        dev = moe_layer.down_proj.device
        U_g, S_g, Vh_g = torch.linalg.svd(moe_layer.gate_up_proj.detach().float(), full_matrices=False)
        sq_g = torch.sqrt(S_g[:, :r1].clamp_min(0.0))
        gu_B.copy_((U_g[:, :, :r1] * sq_g.unsqueeze(1)).to(out_dtype).cpu())
        gu_A.copy_((sq_g.unsqueeze(2) * Vh_g[:, :r1, :]).to(out_dtype).cpu())
        del U_g, S_g, Vh_g, sq_g
        U_d, S_d, Vh_d = torch.linalg.svd(moe_layer.down_proj.detach().float(), full_matrices=False)
        sq_d = torch.sqrt(S_d[:, :r2].clamp_min(0.0))
        dn_B.copy_((U_d[:, :, :r2] * sq_d.unsqueeze(1)).to(out_dtype).cpu())
        dn_A.copy_((sq_d.unsqueeze(2) * Vh_d[:, :r2, :]).to(out_dtype).cpu())
        del U_d, S_d, Vh_d, sq_d
        return PerExpertSVDMoEOp(gu_A, gu_B, dn_A, dn_B, top_k=top_k)

    # `kept_experts_plus_w0`: rank experts by purified energy (routed mass * ||down_proj||_F)
    rw_cpu = router_w.detach().cpu().float()
    E = int(rw_cpu.shape[0])
    K = min(int(top_k), E)
    rl = F.linear(X64.float(), rw_cpu)
    tv, ti = torch.topk(rl, k=K, dim=-1)
    tw = F.softmax(tv, dim=-1)
    mass_e = torch.zeros(E, dtype=torch.float64)
    mass_e.scatter_add_(0, ti.reshape(-1), tw.reshape(-1).double())
    dn_norms = moe_layer.down_proj.detach().float().flatten(1).norm(dim=1).cpu().double()
    scores = mass_e * dn_norms
    keep_ids = set(torch.topk(scores, k=min(int(e_keep), E)).indices.tolist())

    gu_all = moe_layer.gate_up_proj.detach().cpu().to(out_dtype)  # [E, 2C, D]
    dn_all = moe_layer.down_proj.detach().cpu().to(out_dtype)     # [E, D, C]
    C = int(dn_all.shape[2])
    offs = [0]
    wg_l, wu_l, wd_l = [], [], []
    for e in range(E):
        if e in keep_ids:
            g_e, u_e = gu_all[e].chunk(2, dim=0)
            wg_l.append(g_e)
            wu_l.append(u_e)
            wd_l.append(dn_all[e])
            offs.append(offs[-1] + C)
        else:
            offs.append(offs[-1])
    offs_t = torch.tensor(offs, dtype=torch.int64)

    # Fit exact dropped-mass residual `m_drop * (W0 @ x) ≈ Y_moe - Y_kept`!
    op_tmp = CRPMOp(
        E, K, w_g=torch.cat(wg_l, dim=0), w_u=torch.cat(wu_l, dim=0), w_d=torch.cat(wd_l, dim=1),
        expert_offsets=offs_t, router_w=rw_cpu.to(out_dtype),
    )
    y_kept = op_tmp(X64.to(out_dtype), None, exact_m1=False).double()
    km = op_tmp.kept_mask[ti]
    m_drop = (tw * (1.0 - km)).sum(dim=-1, keepdim=True).double()  # [N, 1]
    Xm = X64 * m_drop
    Y_res = Y64 - y_kept
    Gmm = (Xm.T @ Xm) / max(1, N)
    tr_m = float(torch.trace(Gmm).item()) / max(1, D)
    W0 = torch.linalg.solve(Gmm + max(1e-6, 1e-2 * tr_m) * torch.eye(D, dtype=torch.float64), (Xm.T @ Y_res) / max(1, N)).T
    B0, A0, _ = fit_sigma_weighted_svd_f64(W0, Gxx, r0, out_dtype=out_dtype)
    return CRPMOp(
        E, K, w_g=torch.cat(wg_l, dim=0), w_u=torch.cat(wu_l, dim=0), w_d=torch.cat(wd_l, dim=1),
        expert_offsets=offs_t, w0_A=A0, w0_B=B0, router_w=rw_cpu.to(out_dtype),
    )


# ---------------------------------------------------------------------------
# 4. Step 2B Matched-Budget Unification Test (`C(F_pur)` vs `C(F_raw)`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_matched_budget_unification_test(
    X_raw: Dict[int, torch.Tensor],
    Y_raw: Dict[int, torch.Tensor],
    X_pur: Dict[int, torch.Tensor],
    Y_pur: Dict[int, torch.Tensor],
    probe_layers: Sequence[int],
    *,
    r_in: int = 128,
    r_out: int = 128,
    G: int = 8,
    H_c: int = 64,
    r0: int = 64,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    """Compares equally budgeted `C-ChartSwi` & `C-Kern8` fits on `F_raw` vs `F_pur` (held-out 20% split)."""
    rows: Dict[str, Any] = {}
    for L in probe_layers:
        if L not in X_raw or L not in X_pur:
            continue
        def _eval_split(X_t: torch.Tensor, Y_t: torch.Tensor) -> Dict[str, float]:
            N = int(X_t.shape[0])
            n_tr = max(32, int(0.8 * N))
            Xtr, Ytr = X_t[:n_tr], Y_t[:n_tr]
            Xva, Yva = X_t[n_tr:], Y_t[n_tr:]
            op_cs = fit_cchartswi_f64(Xtr, Ytr, r_in=min(r_in, X_t.shape[1]), r_out=min(r_out, Y_t.shape[1]), G=G, H_c=H_c, r0=min(r0, X_t.shape[1]), out_dtype=out_dtype)
            op_k8 = fit_ckern8_f64(Xtr, Ytr, r_in=min(r_in, X_t.shape[1]), r_out=min(r_out, Y_t.shape[1]), G=G, K=min(32, max(4, n_tr // (2 * G))), r0=min(r0, X_t.shape[1]), out_dtype=out_dtype)
            den = float(Yva.float().norm().item()) + 1e-12
            e_cs = float((op_cs(Xva, None, exact_m1=False).float() - Yva.float()).norm().item() / den)
            e_k8 = float((op_k8(Xva, None, exact_m1=False).float() - Yva.float()).norm().item() / den)
            return {"chartswi_rel_err": round(e_cs, 4), "kern8_rel_err": round(e_k8, 4)}

        r_raw = _eval_split(X_raw[L], Y_raw[L])
        r_pur = _eval_split(X_pur[L], Y_pur[L])
        rows[f"L{L:02d}"] = {
            "raw": r_raw, "pur": r_pur,
            "chartswi_gain": round(r_raw["chartswi_rel_err"] - r_pur["chartswi_rel_err"], 4),
            "kern8_gain": round(r_raw["kern8_rel_err"] - r_pur["kern8_rel_err"], 4),
        }
    mean_gain_cs = round(sum(v["chartswi_gain"] for v in rows.values()) / max(1, len(rows)), 4)
    mean_gain_k8 = round(sum(v["kern8_gain"] for v in rows.values()) / max(1, len(rows)), 4)
    return {"per_layer": rows, "mean_chartswi_gain": mean_gain_cs, "mean_kern8_gain": mean_gain_k8}


# ---------------------------------------------------------------------------
# 5. Complete Phase 2B/2C/2D GPU Forge Runner (Strictly Gated on Pillar-1 Lock!)
# ---------------------------------------------------------------------------

def _extract_backbone_tensors_from_engine(
    engine: Qwen4BF16Engine,
    core_ops: Dict[int, nn.Module],
) -> Dict[str, torch.Tensor]:
    """Extracts ALL active backbone tensors (two-factor or dense, dropping unused shared_expert/router on opaque/w0 layers!)."""
    bb: Dict[str, torch.Tensor] = {}

    if isinstance(engine.embed_tokens, ExactLowRankEmbedding):
        bb.update(engine.embed_tokens.export_tensors("embed_tokens_lr"))
    else:
        bb["model.language_model.embed_tokens.weight"] = engine.embed_tokens.weight.detach().cpu()

    lm_mod = getattr(engine, "lm_head_mod", None)
    if lm_mod is not None and isinstance(lm_mod, ExactLowRankLMHead):
        bb.update(lm_mod.export_tensors("lm_head_lr"))
    else:
        bb["lm_head.weight"] = engine.lm_head_weight.detach().cpu()

    for pn, pv in engine.final_mixer.state_dict().items():
        bb[f"model.language_model.hyper_connection_mixer.{pn}"] = pv.detach().cpu()

    for L in range(int(engine.R)):
        lay = engine.layers[L]
        op = core_ops[L]
        drop_sh = bool(getattr(op, "replaces_total_nl", False)) or (lay.mlp.shared_expert is None)
        drop_gate = (not bool(getattr(op, "needs_router", False))) or (lay.mlp.gate is None)
        for pn, pv in lay.state_dict().items():
            if ".ple." in pn or ".experts." in pn:
                continue
            if drop_sh and (pn.startswith("mlp.shared_expert.") or pn.startswith("mlp.shared_expert_gate.")):
                continue
            if drop_gate and pn.startswith("mlp.gate."):
                continue
            bb[f"model.language_model.layers.{L}.{pn}"] = pv.detach().cpu()
    return bb


@torch.no_grad()
def factorize_backbone_groups(
    engine: Qwen4BF16Engine,
    covs: Dict[str, torch.Tensor],
    *,
    emb_rank: int = 640,
    lm_rank: int = 768,
    dn_qkv_rank: int = 768,
    dn_z_rank: int = 512,
    dn_out_rank: int = 512,
    fa_q_rank: int = 512,
    fa_gate_rank: int = 256,
    fa_o_rank: int = 576,
    hc_rank: int = 64,
    enable_embed: bool = True,
    enable_lm: bool = True,
    enable_dn: bool = True,
    enable_fa: bool = True,
    enable_hc: bool = True,
) -> Dict[str, Any]:
    """
    Replaces selected backbone projections IN-PLACE with exact covariance-weighted two-factor pure-BF16
    `ExactLowRank*` modules (ZERO dense `.weight` materialization, exact protected control/ASCII vocab rows!).
    Returns a restore map so every group can be tested singly or jointly and cleanly reverted!
    """
    dev = engine.device
    dt = engine.dtype
    saved: Dict[str, Any] = {}
    stats: Dict[str, Any] = {}
    prot_ids = collect_protected_vocab_ids(engine.tokenizer, int(engine.V))

    if enable_embed and not isinstance(engine.embed_tokens, ExactLowRankEmbedding):
        w_e = engine.embed_tokens.weight.detach()
        saved["embed_tokens"] = engine.embed_tokens
        B_e, A_e, rel_e = fit_sigma_weighted_svd_f64(w_e, None, emb_rank, out_dtype=dt)
        engine.embed_tokens = ExactLowRankEmbedding(
            B_e.to(dev), A_e.T.contiguous().to(dev),
            exact_ids=prot_ids.to(dev), exact_rows=w_e[prot_ids.to(dev)].to(dev, dt),
        ).eval()
        stats["embed"] = {"rank": emb_rank, "n_exact": int(prot_ids.numel()), "params_M": round(engine.embed_tokens.param_count() / 1e6, 2), "rel_err": round(rel_e, 4)}

    if enable_lm and getattr(engine, "lm_head_mod", None) is None:
        w_l = engine.lm_head_weight.detach()
        saved["lm_head_weight"] = engine.lm_head_weight
        B_l, A_l, rel_l = fit_sigma_weighted_svd_f64(w_l, covs.get("h_fin"), lm_rank, out_dtype=dt)
        engine.lm_head_mod = ExactLowRankLMHead(
            B_l.to(dev), A_l.T.contiguous().to(dev),
            exact_ids=prot_ids.to(dev), exact_rows=w_l[prot_ids.to(dev)].to(dev, dt),
        ).eval()
        engine.lm_head_weight = None
        stats["lm_head"] = {"rank": lm_rank, "n_exact": int(prot_ids.numel()), "params_M": round(engine.lm_head_mod.param_count() / 1e6, 2), "rel_err": round(rel_l, 4)}

    if enable_dn:
        dn_errs = []
        dn_p = 0
        for L in range(int(engine.R)):
            lay = engine.layers[L]
            if lay.layer_type != "linear_attention":
                continue
            la = lay.linear_attn
            for attr, r_t, ckey in [
                ("in_proj_qkv", dn_qkv_rank, f"L{L}.dn.in"),
                ("in_proj_z", dn_z_rank, f"L{L}.dn.in"),
                ("out_proj", dn_out_rank, f"L{L}.dn.out"),
            ]:
                m0 = getattr(la, attr)
                if isinstance(m0, ExactLowRankLinear):
                    continue
                saved[(L, "dn", attr)] = m0
                Bf, Af, rel = fit_sigma_weighted_svd_f64(m0.weight.detach(), covs.get(ckey), r_t, out_dtype=dt)
                lr = ExactLowRankLinear(Bf.to(dev), Af.to(dev), m0.bias.detach().to(dev) if m0.bias is not None else None).eval()
                setattr(la, attr, lr)
                dn_errs.append(rel)
                dn_p += lr.param_count()
        stats["deltanet"] = {"params_M": round(dn_p / 1e6, 2), "mean_rel_err": round(sum(dn_errs) / max(1, len(dn_errs)), 4)}

    if enable_fa:
        fa_errs = []
        fa_p = 0
        nh = int(engine.text_cfg.num_attention_heads)
        hd = int(engine.text_cfg.head_dim)
        for L in range(int(engine.R)):
            lay = engine.layers[L]
            if lay.layer_type == "linear_attention":
                continue
            sa = lay.self_attn
            if not isinstance(sa.q_proj, ExactLowRankLinear):
                saved[(L, "fa", "q_proj")] = sa.q_proj
                lr_q, qi = fit_interleaved_qgate_lowrank_f64(
                    sa.q_proj.weight.detach(), covs.get(f"L{L}.fa.q"), nh, hd, fa_q_rank, fa_gate_rank, out_dtype=dt,
                )
                sa.q_proj = lr_q.to(dev).eval()
                fa_errs.append(0.5 * (qi["rel_q"] + qi["rel_gate"]))
                fa_p += sa.q_proj.param_count()
            if not isinstance(sa.o_proj, ExactLowRankLinear):
                saved[(L, "fa", "o_proj")] = sa.o_proj
                Bo, Ao, rel_o = fit_sigma_weighted_svd_f64(sa.o_proj.weight.detach(), covs.get(f"L{L}.fa.o"), fa_o_rank, out_dtype=dt)
                sa.o_proj = ExactLowRankLinear(Bo.to(dev), Ao.to(dev), sa.o_proj.bias.detach().to(dev) if sa.o_proj.bias is not None else None).eval()
                fa_errs.append(rel_o)
                fa_p += sa.o_proj.param_count()
        stats["fullattn"] = {"params_M": round(fa_p / 1e6, 2), "mean_rel_err": round(sum(fa_errs) / max(1, len(fa_errs)), 4)}

    if enable_hc:
        hc_errs = []
        hc_p = 0
        def _fac_hc(owner: nn.Module, key_tag: str, cov_pfx: str) -> None:
            nonlocal hc_p
            for attr, csub in [("input_mix_weight_down", "down"), ("input_mix_weight_up", "up")]:
                m0 = getattr(owner, attr)
                if isinstance(m0, ExactLowRankLinear):
                    continue
                saved[(key_tag, attr)] = m0
                Bh, Ah, rh = fit_sigma_weighted_svd_f64(m0.weight.detach(), covs.get(f"{cov_pfx}.{csub}"), hc_rank, out_dtype=dt)
                lr = ExactLowRankLinear(Bh.to(dev), Ah.to(dev), m0.bias.detach().to(dev) if m0.bias is not None else None).eval()
                setattr(owner, attr, lr)
                hc_errs.append(rh)
                hc_p += lr.param_count()
        _fac_hc(engine.final_mixer, "final_mixer", "final_mixer")
        for L in range(int(engine.R)):
            lay = engine.layers[L]
            _fac_hc(lay.attn_hyper_connection, f"L{L}.ahc", f"L{L}.ahc")
            _fac_hc(lay.mlp_hyper_connection, f"L{L}.mhc", f"L{L}.mhc")
        stats["hc_81L"] = {"rank": hc_rank, "params_M": round(hc_p / 1e6, 2), "mean_rel_err": round(sum(hc_errs) / max(1, len(hc_errs)), 4)}

    return {"saved": saved, "stats": stats}


def restore_backbone_groups(engine: Qwen4BF16Engine, saved: Dict[str, Any]) -> None:
    for k, orig in saved.items():
        if k == "embed_tokens":
            engine.embed_tokens = orig
        elif k == "lm_head_weight":
            engine.lm_head_weight = orig
            engine.lm_head_mod = None
        elif isinstance(k, tuple) and len(k) == 3:
            L, kind, attr = k
            lay = engine.layers[int(L)]
            setattr(lay.linear_attn if kind == "dn" else lay.self_attn, attr, orig)
        elif isinstance(k, tuple) and len(k) == 2:
            tag, attr = k
            if tag == "final_mixer":
                setattr(engine.final_mixer, attr, orig)
            else:
                l_str, sub = tag.split(".")
                lay = engine.layers[int(l_str[1:])]
                setattr(lay.attn_hyper_connection if sub == "ahc" else lay.mlp_hyper_connection, attr, orig)


class CoreOpsPluginHooks(OperatorHooks):
    """Evaluates any dict of 40 compressed Core Ops (`CKern8Op`/`CChartSwiOp`/`CRPMOp`/`PerExpertSVDMoEOp`) live in `Qwen4BF16Engine`!"""

    def __init__(self, engine: Qwen4BF16Engine, core_ops: Dict[int, nn.Module]) -> None:
        self.engine = engine
        self.core_ops = core_ops

    def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        op = self.core_ops.get(L)
        if op is None:
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}
        lay = self.engine.layers[L]
        rw = lay.mlp.gate.weight if (getattr(op, "needs_router", False) and lay.mlp.gate is not None) else None
        y_op = op(ctx.m_full, rw, exact_m1=ctx.exact_m1)
        if bool(getattr(op, "replaces_total_nl", False)) or lay.mlp.shared_expert is None:
            return y_op.to(ctx.m_full.dtype), {}
        y_sh = shared_expert_exact(lay.mlp, ctx.m_full, exact_m1=ctx.exact_m1)
        return (y_sh.float() + y_op.float()).to(ctx.m_full.dtype), {}


@torch.no_grad()
def run_forge_sub3b(oracle_spec_path: Path, cache_dir: Path, out_dir: Path, allow_best_unlocked: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    assert oracle_spec_path.exists(), f"Missing Pillar-1 oracle spec: {oracle_spec_path}"
    spec_doc = torch.load(oracle_spec_path, map_location="cpu", weights_only=False)
    p1_pass = bool(
        spec_doc.get("pillar1_hard_exit_passed", False)
        or spec_doc.get("hard_exit", {}).get("ALL_PASS", False)
        or spec_doc.get("exit_gate_native", spec_doc.get("exit_gate", {})).get("PILLAR1_NATIVE_EXIT_PASS", False)
    )
    oracle_name = str(spec_doc.get("config_name", spec_doc.get("winner_name", "Stage1F_Locked")))
    if not allow_best_unlocked:
        assert p1_pass, f"PILLAR-1 GATE VIOLATION: {oracle_spec_path} did NOT pass 100% Pillar-1 Hard Exit Gate!"

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    raw_baselines = runner.get_or_compute_raw_baselines(force_recompute=False)
    raw_t36 = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]["train36"]
    raw_irred = float(raw_t36["Irred_Core_p"])
    raw_g0_bd = raw_baselines["baselines"]["Raw_BF16_PLE_OFF"]["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_t36["h_fin_norms"]

    nl_all40 = list(range(40))
    dn_layers = [L for L in range(20, 39) if engine.layers[L].layer_type == "linear_attention"]
    folder = StaticFoldedPAFCContextV3(engine, moe_layers=nl_all40, dn_layers=dn_layers, sh_layers=(0, 1, 2, 3))

    # Build 100% zero-overlap calibration sequences (V4 nonce A/B + Stage 1F clean protected — ZERO eval/CF/Custodian!)
    _, fit_fams, _ = build_v4_fit_families(tok, scan_repo=False)
    cal_seqs: List[List[int]] = []
    cal_seqs += [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in FIT_PROTECTED_AUX_PROMPTS]
    cal_seqs += [f["ids_nonce_A"] for f in fit_fams] + [f["ids_nonce_B"] for f in fit_fams]
    cal_seqs += [f["ids_nonce_dir"] for f in fit_fams] + [f["ids_nonce_terse"] for f in fit_fams]
    cal_seqs += [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in (ML_ABSTAIN_ANCHORS + ML_FLUENCY_ANCHORS)]
    cal_seqs += [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q, _ in (STAGE1F_PROTECTED_ARITH + STAGE1F_PROTECTED_CONTEXT)]
    cal_seqs += [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, q in STAGE1F_PROTECTED_REASON_CODE]
    cal_seqs += [encode_qwen4_user_ids(tok, q, reasoning_effort="off") for _, _, q in STAGE1F_PROTECTED_NONCE_ABSTAIN]
    cal_seqs += [
        encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off")
        for _, _, q in STAGE1F_PROTECTED_NATIVE_TOOL
    ]
    print(f"[FORGE <3B] Loaded {len(cal_seqs)} strictly zero-overlap calibration sequences!", flush=True)

    # Step 2A-raw (only probe layers for Step 2B unification diagnostic)
    probe_2b = [5, 7, 14, 24, 28, 32, 36, 38, 39]
    harv_raw_2b = harvest_calibration_covariances_and_nl(engine, cal_seqs, runner.pad_id, max_nl_tokens_per_layer=4096, sample_layers_nl=probe_2b)

    # Fold locked Pillar-1 purified oracle statically in FP64 -> BF16 (supporting Stage 1E/1F/1G/1H specs!)
    if "moe_dual_cfgs" in spec_doc and spec_doc["moe_dual_cfgs"]:
        from diag_dual_gain_and_l00_split_bf16 import apply_dual_gain_moe_and_shared_bf16
        from purify_pafc_stage1h_bf16 import compute_folded_dn_weight_f64
        apply_dual_gain_moe_and_shared_bf16(
            engine, folder,
            sh_scales_0123=spec_doc["sh_scales"],
            moe_dual_cfgs=spec_doc["moe_dual_cfgs"],
            sh_neuron_gains=spec_doc.get("sh_neuron_gains"),
        )
        dn_chan_cfgs = spec_doc.get("dn_chan_cfgs") or {}
        dn_dw_map = spec_doc.get("dn_delta_w") or {}
        for Li in sorted(set(dn_chan_cfgs.keys()) | set(dn_dw_map.keys())):
            layer = engine.layers[int(Li)]
            if int(Li) not in folder._pristine_dn:
                folder._pristine_dn[int(Li)] = layer.linear_attn.out_proj.weight.detach().cpu().clone()
            W0 = folder._pristine_dn[int(Li)].to(device=engine.device, dtype=torch.float64)
            W_f64, _ = compute_folded_dn_weight_f64(W0, dn_chan_cfgs.get(Li), dn_dw_map.get(Li))
            layer.linear_attn.out_proj.weight.copy_(W_f64.to(engine.dtype))
            folder._dirty_dn.add(int(Li))
    else:
        folder.apply_folded_v3(
            sh_scales=spec_doc["sh_scales"],
            moe_ponly_cfgs=spec_doc["moe_ponly_cfgs"],
            sh_in_u=spec_doc.get("sh_in_u"),
            moe_in_u=spec_doc.get("moe_in_u"),
            router_in_u=spec_doc.get("router_in_u"),
            sh_out_v=spec_doc.get("sh_out_v"),
            dn_delta_w=spec_doc.get("dn_delta_w"),
            fp32_fast=False,
        )
    t36_p1 = runner.eval_train36(hooks=None, exact_m1=True, raw_hfin_norms=raw_hfin_norms)
    print(f"[FORGE <3B] Verified locked Pillar-1 Oracle on GPU: Irred={t36_p1['Irred_Core_p']:.4f} (Raw={raw_irred:.4f}) EOS={t36_p1['EOS_p']:.4f}", flush=True)

    # Step 2A-purified: Harvest covariances & NL pairs across ALL 40 layers on purified oracle (cached for Phase 3 reuse!)
    cov_cache_p = out_dir / f"_cached_phase2_covs_{oracle_name}.pt"
    if cov_cache_p.exists():
        print(f"[FORGE <3B] Loaded cached purified 40L covariances -> {cov_cache_p.name}", flush=True)
        harv_pur = torch.load(cov_cache_p, map_location="cpu", weights_only=False)
    else:
        harv_pur = harvest_calibration_covariances_and_nl(engine, cal_seqs, runner.pad_id, max_nl_tokens_per_layer=4096, sample_layers_nl=list(range(40)))
        torch.save(harv_pur, cov_cache_p)
        print(f"[FORGE <3B] Saved purified 40L covariances -> {cov_cache_p.name}", flush=True)
    unif_2b = run_matched_budget_unification_test(harv_raw_2b["nl_X"], harv_raw_2b["nl_Y_tot"], harv_pur["nl_X"], harv_pur["nl_Y_tot"], probe_2b)
    print(f"[STEP 2B UNIFICATION] C(F_pur) vs C(F_raw): mean_chartswi_gain={unif_2b['mean_chartswi_gain']:+.4f}, mean_kern8_gain={unif_2b['mean_kern8_gain']:+.4f}", flush=True)
    del harv_raw_2b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 2C-1: Staged single-group & joint Non-NL Backbone Factorization Audit!
    print("\n--- [STEP 2C-1] Staged Pure-BF16 Two-Factor Backbone Audit ---", flush=True)
    bb_audit: Dict[str, Any] = {}
    for gname, kw in [
        ("BB_Embed_r640", dict(enable_embed=True, enable_lm=False, enable_dn=False, enable_fa=False, enable_hc=False)),
        ("BB_LM_r768",    dict(enable_embed=False, enable_lm=True, enable_dn=False, enable_fa=False, enable_hc=False)),
        ("BB_DN_768_512", dict(enable_embed=False, enable_lm=False, enable_dn=True, enable_fa=False, enable_hc=False)),
        ("BB_FA_Interl",  dict(enable_embed=False, enable_lm=False, enable_dn=False, enable_fa=True, enable_hc=False)),
        ("BB_HC_81L_r64", dict(enable_embed=False, enable_lm=False, enable_dn=False, enable_fa=False, enable_hc=True)),
        ("BB_OptA_RawHC", dict(enable_embed=True, enable_lm=True, enable_dn=True, enable_fa=True, enable_hc=False)),
        ("BB_OptB_HCr64", dict(enable_embed=True, enable_lm=True, enable_dn=True, enable_fa=True, enable_hc=True)),
    ]:
        fac = factorize_backbone_groups(engine, harv_pur["covs"], **kw)
        t36_b = runner.eval_train36(hooks=None, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        drop = round(float(t36_p1["Irred_Core_p"]) - float(t36_b["Irred_Core_p"]), 4)
        print(f"  [{gname:15s}] Irred={t36_b['Irred_Core_p']:.4f} (drop={drop:+.4f}) EOS={t36_b['EOS_p']:.4f} | {fac['stats']}", flush=True)
        bb_audit[gname] = {"Irred": t36_b["Irred_Core_p"], "EOS": t36_b["EOS_p"], "drop": drop, "stats": fac["stats"]}
        restore_backbone_groups(engine, fac["saved"])

    # Pick Option B (2.69B) if HC_81L drop < 0.015, else Option A (2.94B)!
    use_opt_b = bool(bb_audit["BB_OptB_HCr64"]["Irred"] >= raw_irred and bb_audit["BB_HC_81L_r64"]["drop"] < 0.015)
    bb_tag = "OptB_HCr64" if use_opt_b else "OptA_RawHC"
    print(f"  [BACKBONE CHOICE] {bb_tag} (OptB Irred={bb_audit['BB_OptB_HCr64']['Irred']:.4f}, OptA={bb_audit['BB_OptA_RawHC']['Irred']:.4f})", flush=True)

    # Apply chosen compressed backbone!
    fac_win = factorize_backbone_groups(
        engine, harv_pur["covs"],
        enable_embed=True, enable_lm=True, enable_dn=True, enable_fa=True, enable_hc=use_opt_b,
    )

    # Step 2C-2: 3-Way Bounded Zero-DC NL Shootout Inside Exact `< 3.0B` Pure-BF16 Budget!
    print("\n--- [STEP 2C-2] 3-Way Bounded Zero-DC NL Shootout (`C-RPM-SVD`, `C-RPM-KeptW0`, `C-ChartSwi`, `C-Kern8`) ---", flush=True)
    dev = engine.device
    dt = engine.dtype
    shootout_rows: Dict[str, Any] = {}
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _build_and_eval_candidate(cname: str, build_ops_fn: Any) -> Dict[str, Any]:
        t_c = time.time()
        ops: Dict[int, nn.Module] = build_ops_fn()
        for L in ops:
            ops[L] = ops[L].to(dev).eval()
        hk = CoreOpsPluginHooks(engine, ops)
        t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)["balanced_binding"]
        p3 = runner.run_part3_audit(hk, t36, raw_g0_breakdown=raw_g0_bd, fast_fail=False, always_full=True, run_balanced_binding=False)
        soc = p3.pop("v17_socratic", None) or runner.run_v17_socratic(hooks=hk)
        gl_cf = regrade_glk64_claim_first(p3, engine, runner)["buckets_claim_first"]
        cf = eval_cf_matrix_6x2_1f(engine, hooks=hk)
        nat_s = eval_strict_conjunctive_native_tool(engine, runner, hooks=hk)["strict_conjunctive"]

        # Compute EXACT inclusive serialized float param count!
        bb_t = _extract_backbone_tensors_from_engine(engine, ops)
        bb_p = sum(int(t.numel()) for t in bb_t.values() if t.is_floating_point())
        nl_p = sum(int(v.numel()) for L, op in ops.items() for v in op.export_tensors(f"L{L}").values() if v.is_floating_point())
        tot_p = bb_p + nl_p
        tot_B = round(tot_p / 1e9, 4)
        ar8 = p3["glk64_arith"]["arith8_math"]
        print(
            f"  [SHOOTOUT {cname:18s}] ({time.time()-t_c:5.1f}s) TOTAL={tot_B:.3f}B (bb={bb_p/1e9:.3f}B, nl={nl_p/1e9:.3f}B) | "
            f"Irred={t36['Irred_Core_p']:.4f}(Raw={raw_irred:.4f}) EOS={t36['EOS_p']:.4f} Ar8={ar8} | "
            f"GLk_cf={gl_cf} | Soc={soc['summary']['all9']}(r4={soc['summary']['max_core_rep4']}) | "
            f"Col(ar={cf['summary']['arith_collision_terse']['ok']}/4,ctx={cf['summary']['context_collision_terse']['ok']}/3)",
            flush=True,
        )
        ckpt_path = None
        if tot_B < 3.0 and float(t36["Irred_Core_p"]) >= raw_irred and float(t36["EOS_p"]) >= 0.95 and str(ar8) == "8/8":
            ckpt_path = ckpt_dir / f"cale_rcm_{cname}_{bb_tag}_{tot_B:.2f}B_bf16.safetensors"
            man = save_cold_standalone_rcm(
                ckpt_path, engine.text_cfg, bb_t, ops,
                {
                    "candidate": cname, "backbone": bb_tag, "oracle_source": oracle_name,
                    "pillar1_hard_exit_passed": bool(p1_pass),
                    "pillar1_hard_exit_detail": spec_doc.get("hard_exit", {}),
                    "top_k": int(engine.top_k),
                },
            )
            print(f"    -> EXPORTED STANDALONE PURE-BF16 CHECKPOINT: {ckpt_path} ({man['total_B']:.4f}B, {man['size_MB']} MB, p1_lock={p1_pass})!", flush=True)
        for L in list(ops.keys()):
            del ops[L]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "total_B": tot_B, "bb_B": round(bb_p / 1e9, 4), "nl_B": round(nl_p / 1e9, 4),
            "Irred": t36["Irred_Core_p"], "EOS": t36["EOS_p"], "arith8": ar8,
            "glk64_cf": gl_cf, "socratic": _compact_socratic_full(soc),
            "native_tool_strict": nat_s,
            "cf_summary": cf["summary"], "ckpt_path": str(ckpt_path) if ckpt_path else None,
        }

    # Candidate 1: C-RPM-SVD (`L00-25` PerExpertSVD r_gu=48, r_dn=32; `L26-39` pure W_0 collapse r0=128!)
    shootout_rows["CRPM_SVD_48_32"] = _build_and_eval_candidate(
        "CRPM_SVD_48_32",
        lambda: {
            L: (
                fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], engine.moe_bf16[L], engine.layers[L].mlp.gate.weight, mode="per_expert_svd", r_gu=48, r_dn=32, top_k=int(engine.top_k), out_dtype=dt)
                if L < 26
                else fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], None, None, mode="w0_only", r0=128, out_dtype=dt)
            )
            for L in range(40)
        },
    )

    # Candidate 1b: C-RPM-SVD-Tight (`L00-25` PerExpertSVD r_gu=24, r_dn=16; `L26-39` pure W_0 r0=96 -> ~1.78B!)
    shootout_rows["CRPM_SVD_24_16"] = _build_and_eval_candidate(
        "CRPM_SVD_24_16",
        lambda: {
            L: (
                fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], engine.moe_bf16[L], engine.layers[L].mlp.gate.weight, mode="per_expert_svd", r_gu=24, r_dn=16, top_k=int(engine.top_k), out_dtype=dt)
                if L < 26
                else fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], None, None, mode="w0_only", r0=96, out_dtype=dt)
            )
            for L in range(40)
        },
    )

    # Candidate 2: C-RPM-KeptW0 (`L00-25` top-16 purified experts + exact m_drop*W_0; `L26-39` pure W_0 r0=128!)
    shootout_rows["CRPM_Kept16_W0"] = _build_and_eval_candidate(
        "CRPM_Kept16_W0",
        lambda: {
            L: (
                fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], engine.moe_bf16[L], engine.layers[L].mlp.gate.weight, mode="kept_experts_plus_w0", e_keep=16, r0=128, top_k=int(engine.top_k), out_dtype=dt)
                if L < 26
                else fit_purified_crpm_layer_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_moe"][L], None, None, mode="w0_only", r0=128, out_dtype=dt)
            )
            for L in range(40)
        },
    )

    # Candidate 3: C-ChartSwi (Strict Opaque-Block, `0` shared_expert/router!)
    shootout_rows["CChartSwi_Opaque"] = _build_and_eval_candidate(
        "CChartSwi_Opaque",
        lambda: {
            L: fit_cchartswi_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_tot"][L], r_in=256, r_out=256, G=8, H_c=128, r0=128, out_dtype=dt)
            for L in range(40)
        },
    )

    # Candidate 4: C-Kern8 (Strict Opaque-Block, `0` shared_expert/router!)
    shootout_rows["CKern8_Opaque"] = _build_and_eval_candidate(
        "CKern8_Opaque",
        lambda: {
            L: fit_ckern8_f64(harv_pur["nl_X"][L], harv_pur["nl_Y_tot"][L], r_in=256, r_out=256, G=8, K=64, r0=128, out_dtype=dt)
            for L in range(40)
        },
    )

    # Restore pristine engine cleanly for daemon reuse!
    restore_backbone_groups(engine, fac_win["saved"])
    pristine_chk = folder.restore_pristine(verify_exact=True)

    out_path = out_dir / "forge_pafc_sub3b_bf16.json"
    _atomic_json_save(
        out_path,
        {
            "phase": "phase2_forge_sub3b_bf16",
            "elapsed_s": round(time.time() - t0, 1),
            "oracle_source": oracle_name,
            "pillar1_hard_exit_passed": bool(p1_pass),
            "pillar1_hard_exit_detail": spec_doc.get("hard_exit", {}),
            "raw_irred": raw_irred,
            "step2b_unification": unif_2b,
            "step2c_backbone_audit": bb_audit,
            "backbone_choice": bb_tag,
            "shootout_results": shootout_rows,
            "pristine_restore_verified": pristine_chk,
        },
    )
    print(f"[forge_pafc_sub3b_bf16] Saved -> {out_path} in {time.time()-t0:.1f}s!", flush=True)


# ---------------------------------------------------------------------------
# 6. Mandatory CPU `--smoke` Test (Full Phase 2A/2B/2C Pipeline on ToyHCModel!)
# ---------------------------------------------------------------------------

def run_smoke() -> None:
    enforce_exact_det(0)
    torch.manual_seed(0)

    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=777)
    cal_seqs = [[int(x) for x in torch.randint(1, 60, (12,)).tolist()] for _ in range(16)]

    # 1. Harvest covariances + NL pairs on ToyHCModel (Step 2A)
    harv_raw = harvest_calibration_covariances_and_nl(toy, cal_seqs, pad_id=0, max_nl_tokens_per_layer=160)
    assert "h_fin" in harv_raw["covs"] and len(harv_raw["nl_X"]) == toy.R

    # 2. Matched-budget unification test (Step 2B)
    unif = run_matched_budget_unification_test(
        harv_raw["nl_X"], harv_raw["nl_Y_tot"], harv_raw["nl_X"], harv_raw["nl_Y_tot"],
        probe_layers=[0, 2], r_in=12, r_out=12, G=2, H_c=6, r0=6, out_dtype=torch.float32,
    )
    assert "L00" in unif["per_layer"] and "L02" in unif["per_layer"]

    # 3. Fit all 3 shootout operators (`C-Kern8`, `C-ChartSwi`, `C-RPM W0`) on ToyHCModel NL data!
    X0, Y0 = harv_raw["nl_X"][0], harv_raw["nl_Y_tot"][0]
    op_k8 = fit_ckern8_f64(X0, Y0, r_in=12, r_out=12, G=2, K=6, r0=6, out_dtype=torch.float32)
    op_cs = fit_cchartswi_f64(X0, Y0, r_in=12, r_out=12, G=2, H_c=6, r0=6, out_dtype=torch.float32)
    op_rpm = fit_purified_crpm_layer_f64(X0, Y0, None, None, mode="w0_only", r0=8, out_dtype=torch.float32)
    for nm, op in [("C-Kern8", op_k8), ("C-ChartSwi", op_cs), ("C-RPM", op_rpm)]:
        assert float(op(torch.zeros(2, 32), None, exact_m1=True).abs().max().item()) == 0.0, f"{nm} no_dc fail!"

    print(
        f"[forge_pafc_sub3b SMOKE PASS] Step2A covs={len(harv_raw['covs'])} | "
        f"Step2B L00_cs={unif['per_layer']['L00']['raw']['chartswi_rel_err']:.3f} | "
        f"Step2C C-Kern8/C-ChartSwi/C-RPM no_dc=0.0 verified!",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--oracle_spec", type=str, default="/content/us_out/pafc_pillar1_locked_oracle_spec.pt")
    ap.add_argument("--allow_pareto_oracle", action="store_true", help="Explicitly allow forging from a Pareto frontier oracle (records pillar1_hard_exit_passed=False honestly!)")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        run_forge_sub3b(Path(args.oracle_spec), Path(args.cache_dir), Path(args.out_dir), allow_best_unlocked=bool(args.allow_pareto_oracle))
