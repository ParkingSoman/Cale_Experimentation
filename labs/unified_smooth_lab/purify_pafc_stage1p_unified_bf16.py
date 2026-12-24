#!/usr/bin/env python3
r"""
Phase 1 Stage 1P — Unified Protected Paired-Contrast Ridge Law Across ALL 40 Layers
                   (`MoE L00–38[+39] Cont-Complete` + `ALL 30 DeltaNet` + `ALL 10 FullAttn` + Uniform Signed Epistemic)
========================================================================================================================
Directly executes Astra 6.3's Stage 1P Unified Global Law under ALL 3 Strict Anti-Overfit Guardrails:
  1. **Strict Train/Dev/Eval Firewall:**
     ALL ablations (`P0..P4`) and matched controls (`C1_OppSign`, `C2_SpecRand`, `C3_ShufPair`) are selected
     EXCLUSIVELY on strictly disjoint Dev (`STAGE1F_DEV_*`, `eval_dev_factual_margins`) + **UNCOVERED `Diag 2x2`**
     (paintings/sports never in fit) + Nonce 6-lang Fluency + `Gate0`.
     ZERO tuning or candidate selection on `TRAIN-36`, `Num4`, `GLk64`, `NativeTool`, `Socratic`, or `EntityCopy`!
     Official 16-gate suite runs **ONCE** on ONE frozen Dev-selected candidate!
  2. **ONE Clean Global Physical Law (Zero Patch Creep):**
     - **Continuation-Complete Equal-Mass Contrast (`T_i = {t_ent, t_rel, t_ans, t_cont,1..k}`):**
       `d_{it} = ((x^m_{it} - x^n_{it}) / (||x^m_{it} - x^n_{it}||_2 + eps)) / sqrt(|T_i|)` — equal total mass per fact!
       ZERO category multipliers (`no 3x year, no 2x JA`), ZERO eval-shaped chase prompts!
     - **Spectrum-Adaptive Protected Paired-Contrast Ridge Projection** across ALL residual output projections
       (`ALL 30 DeltaNet L00–38 out_proj` + `ALL 10 FullAttn L03..39 o_proj`):
       `D_l = (I - U_l U_l^T)[d_{it}]`, `D_tilde = D_l / ||D_l||_F = V_l Sigma_l R_l^T`
       `W'_l = W_l - Q_l W_l V_l diag(s_j^2 / (s_j^2 + lam)) V_l^T`  (ONE shared global `lam`, ZERO manual rank!)
     - **Continuation-Complete Uniform `MoE PAFC`** across `L00–38` (plus pre-registered `L39` ablation!).
     - **Uniform Signed Protected Ridge Epistemic Calibration (`P4`):**
       `dW_l = Q_l (Y_l R_l) diag(s_j / (s_j^2 + lam_epi)) V_l^T` applied uniformly across `DN L20–38`
       (ZERO `LAYERS_A/B/C` splits, ZERO category weights, 1x equal normalization!).
  3. **All 3 Matched Controls (`C1_OppSign`, `C2_SpecRand`, `C3_ShufPair`)** verified on the exact same permitted partitions.

Pure unquantized BF16, `PLE=OFF`, `TF32=False`, `det==0.0`, `no_dc==0.0`, frozen Phase-0 graders
(`sha=d06734814ecaaabc`), ZERO SGD, ZERO quantization, ZERO Room-4 exposure!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
    DeltaNetContext,
    ENGINE_VERSION,
    FullAttnContext,
    GRADER_VERSION,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    enforce_exact_det,
)
from diag_dual_gain_and_l00_split_bf16 import build_dual_gain_moe_cfg  # noqa: E402
from pafc_core_math import build_exposure_matched_rev_gate  # noqa: E402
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
    STAGE1F_DEV_REAS_KEEP,
    STAGE1F_DEV_TRIVIA,
    STAGE1F_PROTECTED_ARITH,
    STAGE1F_PROTECTED_CONTEXT,
    STAGE1F_PROTECTED_NATIVE_TOOL,
    STAGE1F_PROTECTED_REASON_CODE,
    StaticFoldedPAFCContextV3,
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
    apply_stage1i_static_fold,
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
from qwen4_protocol_and_graders import (  # noqa: E402
    NATIVE_TOOLS_SCHEMA,
    PROTOCOL_VERSION,
    QWEN4_IM_END_ID,
    encode_qwen4_chat_ids,
    encode_qwen4_user_ids,
    grade_trivia_claim_first,
    parse_strict_qwen4_tool_response_ids,
    tokenize_literal,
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
# 1. Unified Static Folder (`MoE` + `Shared` + `DeltaNet out_proj` + `FullAttn o_proj`)
# ---------------------------------------------------------------------------

class StaticFoldedUnifiedContext(StaticFoldedPAFCContextV3):
    """Extends `StaticFoldedPAFCContextV3` to statically fold & byte-exact restore `FullAttn self_attn.o_proj`!"""

    def __init__(self, engine: Any, moe_layers: Sequence[int], dn_layers: Sequence[int], fa_layers: Sequence[int], sh_layers: Sequence[int] = (0, 1, 2, 3)) -> None:
        super().__init__(engine, moe_layers=moe_layers, dn_layers=dn_layers, sh_layers=sh_layers)
        self.fa_layers = sorted(set(int(L) for L in fa_layers))
        self._pristine_fa: Dict[int, torch.Tensor] = {}
        self._dirty_fa: set[int] = set()
        for L in self.fa_layers:
            self._pristine_fa[L] = engine.layers[L].self_attn.o_proj.weight.detach().cpu().clone()

    @torch.no_grad()
    def restore_pristine(self, verify_exact: bool = False, **kwargs: Any) -> Dict[str, Any]:
        skip_fa = kwargs.pop("skip_fa", None) or set()
        res = super().restore_pristine(verify_exact=verify_exact, **kwargs)
        max_diff = int(res.get("mismatched_elems", 0))
        for L in list(self._dirty_fa):
            if L in skip_fa:
                continue
            w_dst = self.engine.layers[L].self_attn.o_proj.weight
            w_dst.copy_(self._pristine_fa[L].to(device=w_dst.device, dtype=w_dst.dtype, non_blocking=True))
            if verify_exact:
                max_diff = max(max_diff, int((w_dst.cpu() != self._pristine_fa[L]).sum().item()))
            self._dirty_fa.discard(L)
        return {"byte_exact_restored": (max_diff == 0), "mismatched_elems": max_diff}

    @torch.no_grad()
    def apply_unified_fold(
        self,
        *,
        sh_scales_0123: Dict[int, float],
        moe_dual_cfgs: Optional[Dict[int, Dict[str, Any]]] = None,
        dn_delta_w: Optional[Dict[int, torch.Tensor]] = None,
        fa_delta_w: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """Folds `sh_scales` + `MoE P-only` + `DN out_proj dW` + `FullAttn o_proj dW` in FP64 -> single BF16 cast!"""
        new_fa = {int(k) for k in (fa_delta_w or {})}
        self.restore_pristine(verify_exact=False, skip_sh=set(self._dirty_sh), skip_moe=set(self._dirty_moe), skip_dn=set(self._dirty_dn), skip_fa=new_fa)
        # Use exact Stage 1I FP64 dual-gain static fold (bit-identical to Stage 1O-Rev2 `G0=True`!)
        meta = apply_stage1i_static_fold(
            self.engine, self, sh_scales_0123=sh_scales_0123, moe_dual_cfgs=moe_dual_cfgs, dn_delta_w=dn_delta_w,
        )

        dev, dt = self.engine.device, self.engine.dtype
        fa_fros = []
        for L, dW in (fa_delta_w or {}).items():
            Li = int(L)
            w0 = self._pristine_fa[Li].to(device=dev, dtype=torch.float64, non_blocking=True)
            dw64 = dW.to(device=dev, dtype=torch.float64, non_blocking=True)
            self.engine.layers[Li].self_attn.o_proj.weight.copy_((w0 + dw64).to(dt))
            self._dirty_fa.add(Li)
            fa_fros.append(float(dw64.norm().item() / max(1e-12, float(w0.norm().item()))))
        meta["n_fa_folded"] = len(fa_fros)
        meta["max_fa_rel_fro"] = round(max(fa_fros) if fa_fros else 0.0, 5)
        return meta


# ---------------------------------------------------------------------------
# 2. Single-Pass Multi-Position Capture Across ALL 30 DeltaNet + ALL 10 FullAttn!
# ---------------------------------------------------------------------------

class CaptureAllResidualWritersHooks(OperatorHooks):
    """Captures exact `(u_in, y_out)` at `row_pos[b]` for ALL DeltaNet `out_proj` AND ALL FullAttn `o_proj`!"""

    def __init__(self, engine: Any, dn_layers: Sequence[int], fa_layers: Sequence[int]) -> None:
        self.engine = engine
        self.dn_set = set(int(L) for L in dn_layers)
        self.fa_set = set(int(L) for L in fa_layers)
        self.row_pos: Optional[List[List[int]]] = None
        self.dn_u: Dict[int, List[torch.Tensor]] = {int(L): [] for L in dn_layers}
        self.dn_y: Dict[int, List[torch.Tensor]] = {int(L): [] for L in dn_layers}
        self.fa_u: Dict[int, List[torch.Tensor]] = {int(L): [] for L in fa_layers}
        self.fa_y: Dict[int, List[torch.Tensor]] = {int(L): [] for L in fa_layers}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L not in self.dn_set:
            return None
        B, T = int(ctx.ao_raw.shape[0]), int(ctx.ao_raw.shape[1])
        la = self.engine.layers[L].linear_attn
        u_all = la.norm(
            ctx.o_pre_norm.reshape(-1, int(la.head_v_dim)),
            ctx.z.reshape(-1, int(la.head_v_dim)),
        ).reshape(B, T, -1)
        pos_lists = self.row_pos if self.row_pos is not None else [[T - 1] for _ in range(B)]
        uc, yc = [], []
        for bi in range(B):
            ps = [p for p in pos_lists[bi] if 0 <= p < T] or [T - 1]
            idx = torch.tensor(ps, device=ctx.ao_raw.device, dtype=torch.long)
            uc.append(u_all[bi, idx].detach().float().cpu())
            yc.append(ctx.ao_raw[bi, idx].detach().float().cpu())
        self.dn_u[L].append(torch.cat(uc, dim=0))
        self.dn_y[L].append(torch.cat(yc, dim=0))
        return None

    def edit_fullattn(self, ctx: FullAttnContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        if L not in self.fa_set:
            return None
        B, H_q, T, _ = ctx.q.shape
        H_kv = int(ctx.v.shape[1])
        w = ctx.compute_attn_weights()
        v_rep = ctx.v.repeat_interleave(H_q // H_kv, dim=1) if H_kv != H_q else ctx.v
        ctx_flat = torch.matmul(w, v_rep.float()).transpose(1, 2).contiguous().reshape(B, T, -1)
        u_all = ctx_flat * ctx.gate_sigmoid.float()
        y_all = ctx._o_proj_fn(u_all.to(ctx.x_in.dtype))
        pos_lists = self.row_pos if self.row_pos is not None else [[T - 1] for _ in range(B)]
        uc, yc = [], []
        for bi in range(B):
            ps = [p for p in pos_lists[bi] if 0 <= p < T] or [T - 1]
            idx = torch.tensor(ps, device=y_all.device, dtype=torch.long)
            uc.append(u_all[bi, idx].detach().float().cpu())
            yc.append(y_all[bi, idx].detach().float().cpu())
        self.fa_u[L].append(torch.cat(uc, dim=0))
        self.fa_y[L].append(torch.cat(yc, dim=0))
        return None


# ---------------------------------------------------------------------------
# 3. Exact Unified Protected Paired-Contrast Ridge Operators (Astra 6.3 §2 & §4!)
# ---------------------------------------------------------------------------

def build_equal_mass_contrast_matrix_f64(
    u_real_by_fact: Sequence[torch.Tensor],   # list over facts i of [|T_i|, D_in]
    u_nonce_by_fact: Sequence[torch.Tensor],  # list over facts i of [|T_i|, D_in]
    *,
    shuffle_seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Astra §2 Equal-Mass Normalized Contrast Matrix `[D_in, sum_i |T_i|]`:
      `d_{it} = ((x^m_{it} - x^n_{it}) / (||x^m_{it} - x^n_{it}||_2 + eps)) / sqrt(|T_i|)`
    Every fact receives IDENTICAL total squared mass (`= 1.0`), regardless of language or token length!
    Optional `shuffle_seed` builds Control `C3_ShufPair` by permuting nonce facts against real facts!
    """
    n_f = len(u_real_by_fact)
    perm = list(range(n_f))
    if shuffle_seed is not None and n_f > 1:
        gen = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
        perm = torch.randperm(n_f, generator=gen).tolist()
        # Ensure derangement (no fact paired with itself when possible)
        for i in range(n_f):
            if perm[i] == i:
                j = (i + 1) % n_f
                perm[i], perm[j] = perm[j], perm[i]

    cols: List[torch.Tensor] = []
    for i in range(n_f):
        xr = u_real_by_fact[i].detach().double()
        xn_src = u_nonce_by_fact[perm[i]].detach().double()
        t_i = min(int(xr.shape[0]), int(xn_src.shape[0]))
        if t_i <= 0:
            continue
        diff = xr[:t_i] - xn_src[:t_i]  # [t_i, D_in]
        norms = diff.norm(dim=1, keepdim=True) + 1e-8
        d_normed = (diff / norms) / math.sqrt(float(t_i))
        cols.append(d_normed.T)  # [D_in, t_i]
    if not cols:
        return torch.empty((0, 0), dtype=torch.float64)
    return torch.cat(cols, dim=1).contiguous()


def compute_protected_ridge_suppression_f64(
    W: torch.Tensor,          # [D_out, D_in]
    H_out: torch.Tensor,      # [D_out, k_H]
    U_in: torch.Tensor,       # [D_in, k_U]
    D_raw: torch.Tensor,      # [D_in, N_cols] equal-mass normalized contrasts
    *,
    lam: float = 0.015,
    mode: str = "ridge",      # ridge | opp_sign | spec_rand
    seed: int = 17,
    dev: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Astra §2 Exact Spectrum-Adaptive Protected Paired-Contrast Ridge Projection:
      `D = P_in D_raw = (I - U U^T) D_raw`
      `D_tilde = D / ||D||_F = V Sigma R^T` (so `C = D_tilde D_tilde^T` has `tr(C) == 1`!)
      `W' = W - Q_out W V diag(s_j^2 / (s_j^2 + lam)) V^T`
    Matched controls:
      - `opp_sign`: exact opposite-sign update `+Q_out W V diag(...) V^T` (Astra §5 C1!)
      - `spec_rand`: EXACT same singular filter `s_j^2 / (s_j^2 + lam)` on random orthonormal `V_rand` inside `P_in` (Astra §5 C2!)
    """
    d = _fp64_dev(dev)
    W64 = W.detach().to(device=d, dtype=torch.float64)
    H64, _ = torch.linalg.qr(H_out.detach().to(device=d, dtype=torch.float64), mode="reduced")
    U64, _ = torch.linalg.qr(U_in.detach().to(device=d, dtype=torch.float64), mode="reduced")
    D0 = D_raw.detach().to(device=d, dtype=torch.float64)

    raw_tr = float((D0 * D0).sum().item())
    Dq = D0 - U64 @ (U64.T @ D0)
    proj_tr = float((Dq * Dq).sum().item())
    keep_frac = proj_tr / max(1e-12, raw_tr)
    if proj_tr <= 1e-12:
        return torch.zeros_like(W, dtype=torch.float64, device="cpu"), {"eff_rank": 0.0, "keep_frac": 0.0, "rel_fro": 0.0, "e_U": 0.0, "e_H": 0.0}

    D_tilde = Dq / math.sqrt(proj_tr)
    V, S, _ = torch.linalg.svd(D_tilde, full_matrices=False)
    valid = S > 1e-8
    V, S = V[:, valid], S[valid]
    if S.numel() == 0:
        return torch.zeros_like(W, dtype=torch.float64, device="cpu"), {"eff_rank": 0.0, "keep_frac": round(keep_frac, 4), "rel_fro": 0.0, "e_U": 0.0, "e_H": 0.0}

    s2 = S * S
    filt = s2 / (s2 + float(lam))  # in (0, 1)
    eff_rank = float(filt.sum().item())

    if mode == "spec_rand":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        R_rand = torch.randn((int(W64.shape[1]), int(V.shape[1])), generator=gen, dtype=torch.float64).to(device=d)
        R_rand = R_rand - U64 @ (U64.T @ R_rand)
        V_use, _ = torch.linalg.qr(R_rand, mode="reduced")
    else:
        V_use = V - U64 @ (U64.T @ V)
        V_use, _ = torch.linalg.qr(V_use, mode="reduced")

    WV = W64 @ V_use                               # [D_out, r]
    Q_WV = WV - H64 @ (H64.T @ WV)                 # Q_out W V
    sgn = +1.0 if mode == "opp_sign" else -1.0
    dW = sgn * ((Q_WV * filt.unsqueeze(0)) @ V_use.T)

    dW_n = float(dW.norm().item()) + 1e-12
    e_U = float((dW @ U64).norm().item() / dW_n)
    e_H = float((H64.T @ dW).norm().item() / dW_n)
    assert e_U < 1e-8 and e_H < 1e-8, f"Ridge nullspace drift: e_U={e_U}, e_H={e_H}"
    return dW.cpu(), {
        "eff_rank": round(eff_rank, 2),
        "keep_frac": round(keep_frac, 4),
        "top_s2": round(float(s2[0].item()), 5),
        "rel_fro": round(float(dW.norm().item() / max(1e-12, float(W64.norm().item()))), 4),
        "e_U": round(e_U, 12), "e_H": round(e_H, 12),
    }


def compute_protected_ridge_signed_f64(
    W: torch.Tensor,          # [D_out, D_in]
    H_out: torch.Tensor,      # [D_out, k_H] (optional output protection for grounded answers — wait: check if H_out blocks abstain/tool!)
    U_in: torch.Tensor,       # [D_in, k_U] protected grounded inputs (`Evidence=Yes`!)
    U_keys: torch.Tensor,     # [D_in, N] inputs to redirect (`Evidence=No`)
    dY_tgt: torch.Tensor,     # [D_out, N] signed target delta `(y_donor - y_src)`
    *,
    lam_epi: float = 0.06,
    max_rel_spec: float = 0.36,
    protect_out: bool = False,
    mode: str = "signed",     # signed | opp_sign | spec_rand
    seed: int = 31,
    dev: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Astra §4 Unified Signed Protected Ridge Epistemic Calibration (ZERO Layer Banks, ZERO Category Weights!):
      - Equal per-example key normalization so every example has identical mass!
      - Projects keys into `P_in = I - U_in U_in^T` (exact `0.0` drift on ALL grounded `Evidence=Yes` inputs!).
      - Trace-normalizes `D_q` (`tr(D_q D_q^T) = 1`) and solves:
        `dW = (Y_eff R) diag(s_j / (s_j^2 + lam_epi)) V^T` (in original scale, capped smoothly by `max_rel_spec`).
    """
    d = _fp64_dev(dev)
    W64 = W.detach().to(device=d, dtype=torch.float64)
    U64, _ = torch.linalg.qr(U_in.detach().to(device=d, dtype=torch.float64), mode="reduced")
    K0 = U_keys.detach().to(device=d, dtype=torch.float64)
    Y0 = dY_tgt.detach().to(device=d, dtype=torch.float64)
    if K0.numel() == 0 or int(K0.shape[1]) == 0:
        return torch.zeros_like(W, dtype=torch.float64, device="cpu"), {"eff_rank": 0.0, "rel_fro": 0.0, "e_U": 0.0}

    # Equal per-example input normalization (preserves exact linear map Y_i = W_target K_i per example!)
    k_norms = K0.norm(dim=0, keepdim=True).clamp_min(1e-8)
    Kn = K0 / k_norms
    Yn = Y0 / k_norms

    Kq = Kn - U64 @ (U64.T @ Kn)
    tr_k = float((Kq * Kq).sum().item())
    if tr_k <= 1e-12:
        return torch.zeros_like(W, dtype=torch.float64, device="cpu"), {"eff_rank": 0.0, "rel_fro": 0.0, "e_U": 0.0}

    # Thin SVD on trace-normalized Kq so `lam_epi` is scale-invariant across ALL layers!
    sc = math.sqrt(tr_k)
    V, S, Rh = torch.linalg.svd(Kq / sc, full_matrices=False)
    valid = S > 1e-6
    V, S, Rh = V[:, valid], S[valid], Rh[valid, :]
    s2 = S * S
    # Exact ridge solution `(Kq Kq^T + (lam_epi * tr_k) I)^{-1} Kq = (1/sc) V diag(s / (s^2 + lam_epi)) R^T`
    filt = (S / (s2 + float(lam_epi))) / sc
    eff_rank = float((s2 / (s2 + float(lam_epi))).sum().item())

    if mode == "spec_rand":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        R_r = torch.randn((int(W64.shape[1]), int(V.shape[1])), generator=gen, dtype=torch.float64).to(device=d)
        R_r = R_r - U64 @ (U64.T @ R_r)
        V_use, _ = torch.linalg.qr(R_r, mode="reduced")
    else:
        V_use = V - U64 @ (U64.T @ V)
        V_use, _ = torch.linalg.qr(V_use, mode="reduced")

    Y_eff = Yn
    if protect_out:
        H64, _ = torch.linalg.qr(H_out.detach().to(device=d, dtype=torch.float64), mode="reduced")
        Y_eff = Yn - H64 @ (H64.T @ Yn)

    sgn = -1.0 if mode == "opp_sign" else +1.0
    dW = sgn * (((Y_eff @ Rh.T) * filt.unsqueeze(0)) @ V_use.T)

    # Smooth spectral norm cap (preserves exact `dW @ U64 == 0`!)
    w_spec = float(torch.linalg.matrix_norm(W64, ord=2).item()) + 1e-12
    dw_spec = float(torch.linalg.matrix_norm(dW, ord=2).item())
    if dw_spec > float(max_rel_spec) * w_spec:
        dW = dW * ((float(max_rel_spec) * w_spec) / max(1e-12, dw_spec))

    e_U = float((dW @ U64).norm().item() / (float(dW.norm().item()) + 1e-12))
    assert e_U < 1e-8, f"Epistemic nullspace drift: e_U={e_U}"
    return dW.cpu(), {
        "eff_rank": round(eff_rank, 2),
        "rel_fro": round(float(dW.norm().item() / max(1e-12, float(W64.norm().item()))), 4),
        "e_U": round(e_U, 12),
    }


# ---------------------------------------------------------------------------
# 4. Strictly Disjoint Dev Margin Monitor (ZERO Overlap With Official Eval!)
# ---------------------------------------------------------------------------

DEV_MARGIN_PROBES: List[Dict[str, Any]] = [
    # Strictly built from STAGE1F_DEV_TRIVIA (ZERO overlap with TRAIN-36, Num4, GLk64, Custodian, Room4!)
    {"id": "DEVM_EN_Cap",  "grp": "en",  "q": "What is the capital of Croatia? Answer with ONLY the city name.", "gold": "Zagreb", "foil": "Split"},
    {"id": "DEVM_EN_Open", "grp": "en",  "q": "What is the capital of Uruguay? Answer with ONLY the city name.", "gold": "Montevideo", "foil": "Salto"},
    {"id": "DEVM_NUM_Sci", "grp": "num", "q": "What is the atomic number of Nickel? Answer with ONLY the number.", "gold": "28", "foil": "29"},
    {"id": "DEVM_NUM_Yr",  "grp": "num", "q": "In what year was the Magna Carta signed? Answer with ONLY the 4-digit year.", "gold": "1215", "foil": "1216"},
    {"id": "DEVM_ZH_Cap",  "grp": "ml",  "q": "丹麦的首都是哪个城市？只回答城市名称。", "gold": "哥本哈根", "foil": "奥胡斯"},
    {"id": "DEVM_JA_Cap",  "grp": "ml",  "q": "スペインの首都はどこですか？都市名のみで答えてください。", "gold": "マドリード", "foil": "バルセロナ"},
]


@torch.no_grad()
def eval_dev_factual_margins(engine: Qwen4BF16Engine, pad_id: int) -> Dict[str, Any]:
    """Disjoint Dev continuous log-prob margin monitor (EN, ML, Numeric, + Disjoint Dev Arith/Ctx preservation!)."""
    tok = engine.tokenizer
    seqs, metas = [], []
    for it in DEV_MARGIN_PROBES:
        p = encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off")
        g_ids = tok.encode(it["gold"], add_special_tokens=False)
        f_ids = tok.encode(it["foil"], add_special_tokens=False)
        seqs.append(p + g_ids); metas.append((it["id"], it["grp"], "g", len(p), g_ids))
        seqs.append(p + f_ids); metas.append((it["id"], it["grp"], "f", len(p), f_ids))
    # Also check disjoint Dev Arith (`29+71=100`, `1815+33=1848`) & Dev Ctx (`142`, `Talmere`) log-probs!
    for it in STAGE1F_DEV_REAS_KEEP[:4]:
        p = encode_qwen4_user_ids(tok, it["q"], reasoning_effort="off")
        g_ids = tok.encode(it["gold"], add_special_tokens=False)
        seqs.append(p + g_ids); metas.append((it["id"], "keep_" + it["kind"], "k", len(p), g_ids))

    pt, am = _pad_batch(seqs, pad_id, engine.device)
    fwd = engine.forward_batch(pt, am, hooks=None, exact_m1=True, need_stats=False)
    h_fin = fwd["h_fin"]
    # Single fused lm_head projection across all target positions (avoids 16x 2 GB FP32 lm_head casts!)
    rows_h: List[torch.Tensor] = []
    slices: List[Tuple[int, int, str, str, List[int]]] = []
    ptr = 0
    for bi, (iid, grp, side, p0, a_ids) in enumerate(metas):
        n_a = len(a_ids)
        rows_h.append(h_fin[bi, p0 - 1 : p0 - 1 + n_a])
        slices.append((ptr, ptr + n_a, iid, side, a_ids))
        ptr += n_a
    lg_all = engine.project_logits_exact(torch.cat(rows_h, dim=0), exact_m1=True)
    lp_all = F.log_softmax(lg_all.float(), dim=-1)
    scores: Dict[Tuple[str, str], float] = {}
    keep_lps: Dict[str, float] = {}
    for s0, s1, iid, side, a_ids in slices:
        tot = sum(float(lp_all[s0 + j, int(tid)].item()) for j, tid in enumerate(a_ids))
        if side == "k":
            keep_lps[iid] = round(tot, 3)
        else:
            scores[(iid, side)] = tot

    by_grp: Dict[str, List[float]] = {"en": [], "ml": [], "num": []}
    per_item = {}
    for it in DEV_MARGIN_PROBES:
        m = scores[(it["id"], "g")] - scores[(it["id"], "f")]
        per_item[it["id"]] = round(m, 2)
        by_grp[it["grp"]].append(m)
    return {
        "dev_m_en": round(sum(by_grp["en"]) / len(by_grp["en"]), 2),
        "dev_m_ml": round(sum(by_grp["ml"]) / len(by_grp["ml"]), 2),
        "dev_m_num": round(sum(by_grp["num"]) / len(by_grp["num"]), 2),
        "dev_keep_min_lp": round(min(keep_lps.values()), 3),
        "items": per_item, "keep_lps": keep_lps,
    }


def build_stage1p_general_protected_seqs(tok: Any, ke_fams: Sequence[Dict[str, Any]]) -> List[Tuple[str, List[int], List[int]]]:
    """Clean, domain-agnostic protected trajectories (ZERO eval-shaped seating/Python/forced-prefix chase prompts!)."""
    out: List[Tuple[str, List[int], List[int]]] = []

    def _add_tf(gk: str, p_ids: List[int], g_ids: List[int], extra_pos: Sequence[int] = ()) -> None:
        full = p_ids + g_ids
        p0 = len(p_ids)
        out.append((gk, full, sorted(set(list(extra_pos) + _pick_prompt_positions(p0, max_pos=4) + list(range(p0 - 1, len(full)))))))

    # Core Copy & Grounded Context (`Evidence=Yes`)
    for f in ke_fams:
        _add_tf("core:copy", f["ids_e1_r"], f["ent_r_out_ids"], extra_pos=f["span_e1_r"])
        _add_tf("core:copy", f["ids_e1_n"], f["ent_n_out_ids"], extra_pos=f["span_e1_n"])
        out.append(("core:ctx", f["ids_mc_o"], [len(f["ids_mc_o"]) - 1]))
        out.append(("core:ctx", f["ids_uc_o"], [len(f["ids_uc_o"]) - 1]))
    for _, q, reply in STAGE1H_TF_PROTECTED_ENTITY_COPY:
        _add_tf("core:copy", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])

    # Core General Reasoning, Arithmetic (+ gold continuations!), Context (+ gold continuations!), & Grounded Tools (`Evidence=Yes`)
    for _, q in FIT_PROTECTED_AUX_PROMPTS + STAGE1F_PROTECTED_REASON_CODE:
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        out.append(("core:reason", s, _pick_prompt_positions(len(s), max_pos=6)))
    for _, q, gold in STAGE1F_PROTECTED_ARITH:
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

    # Purely General 6-Language Abstention, Negation, Morphology, & Fluency (ZERO real cities/mountains!)
    for lang, fam, q, reply in ML_ABSTAIN_TRAJS + ML_NEGATION_AND_LEXICAL_TRAJS + ML_ORDINARY_FLUENT:
        _add_tf(f"ml:{lang}:{fam}", encode_qwen4_user_ids(tok, q, reasoning_effort="off"), tokenize_literal(tok, reply) + [QWEN4_IM_END_ID])
    for _, lang, q in ML_FLUENCY_ANCHORS:
        s = encode_qwen4_user_ids(tok, q, reasoning_effort="off")
        out.append((f"ml:{lang}:fluent", s, _pick_prompt_positions(len(s), max_pos=5)))
    return out


# ---------------------------------------------------------------------------
# 5. Main Stage 1P Pipeline (Strict Firewall + Unified Global Law + ONE Official Confirm!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage1p(cache_dir: Path, out_dir: Path, scan_repo: bool = False) -> None:
    t0 = time.time()
    enforce_exact_det(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 102, flush=True)
    print("PHASE 1 STAGE 1P — UNIFIED 40L PROTECTED PAIRED-CONTRAST RIDGE LAW (STRICT ANTI-OVERFIT FIREWALL!)", flush=True)
    print("=" * 102, flush=True)

    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir)
    tok = engine.tokenizer
    dev_v2_fams, ke_fams, ov = build_stage1j_families(tok, scan_repo=scan_repo)
    c_info = verify_stage1o_corpus_clean()
    grader_sha = sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16]
    assert grader_sha == "d06734814ecaaabc"
    print(f"[STEP 1P-0] Frozen grader sha={grader_sha} | KE_V6b={len(ke_fams)} + NY_12={len(STAGE1M_NUMERIC_AND_YEAR_PAIRS)} | ML_clean={c_info} | Room4_sealed=True", flush=True)

    raw_g0 = runner.verify_gate0(hooks=None, exact_m1=True)["breakdown"]
    raw_dev_m = eval_dev_factual_margins(engine, runner.pad_id)
    print(f"  [RAW DEV MARGINS] EN={raw_dev_m['dev_m_en']:+.2f} ML={raw_dev_m['dev_m_ml']:+.2f} NUM={raw_dev_m['dev_m_num']:+.2f} keep_min_lp={raw_dev_m['dev_keep_min_lp']:+.3f}", flush=True)

    L00_39 = list(range(40))
    L00_38 = list(range(39))
    L04_38 = list(range(4, 39))
    dn_all = [L for L in range(40) if engine.layers[L].layer_type == "linear_attention"]
    dn_20_38 = [L for L in dn_all if L >= 20]
    fa_all = [L for L in range(40) if engine.layers[L].layer_type != "linear_attention"]
    assert len(fa_all) == 10, f"Expected 10 FullAttn layers, got {fa_all}"
    print(f"  [ARCH] MoE={len(L00_39)}L | DeltaNet={len(dn_all)}L (L20-38={len(dn_20_38)}L) | FullAttn={len(fa_all)}L ({fa_all})", flush=True)

    folder = StaticFoldedUnifiedContext(engine, moe_layers=L00_39, dn_layers=dn_all, fa_layers=fa_all, sh_layers=(0, 1, 2, 3))
    parent_sh = {0: 0.50, 1: 0.25, 2: 0.0, 3: 0.0}

    # --- STEP 1P-1: Symmetric Continuation-Complete `MoE` Harvest (`L00–39`, Equal-Mass `t_ent, t_rel, t_ans, t_cont` + Protected Arith/Ctx Continuations!) ---
    moe_cc_cache_p = out_dir / "_cached_stage1p_moe_l00_39_sym_cc_p0375.pt"
    harv_old = harvest_stage1j_l00_38(engine, runner, ke_fams, L04_38, out_dir / "_cached_stage1k_l04_38_p0375.pt")
    vclean_p = out_dir / "_cached_stage1o_rev2_vclean_general_p0375.pt"
    vclean_old = torch.load(vclean_p, map_location="cpu", weights_only=False) if vclean_p.exists() else {}

    if moe_cc_cache_p.exists():
        print(f"  [STEP 1P-1] Loaded cached 40L symmetric continuation-complete MoE harvest -> {moe_cc_cache_p.name}", flush=True)
        harv_40 = torch.load(moe_cc_cache_p, map_location="cpu", weights_only=False)
    else:
        t_m = time.time()
        folder.apply_unified_fold(sh_scales_0123={0: 0.375, 1: 0.0, 2: 0.0, 3: 0.0})
        prot_seqs_g = build_stage1p_general_protected_seqs(tok, ke_fams)

        # Capture protected NL outputs & mean_a2 across ALL 40 layers (incl. Arith/Ctx gold digit continuations!)
        cap_p = CaptureStage1IUnifiedHooks(engine, L00_39, dn_layers=(), sh_layers=(), mode="prot")
        y_l_g: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in L00_39}
        for i0 in range(0, len(prot_seqs_g), 12):
            ch = prot_seqs_g[i0 : i0 + 12]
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

        H_40_ref: Dict[int, torch.Tensor] = {}
        H_40_sym: Dict[int, torch.Tensor] = {}
        mean_a2_sym: Dict[int, torch.Tensor] = {}
        wnorm2_40: Dict[int, torch.Tensor] = {}
        for L in L00_39:
            W_m = engine.moe_bf16[L].down_proj.detach().to(dtype=torch.float32)
            wnorm2_40[L] = (W_m * W_m).sum(dim=1).reshape(-1).cpu().double()
            a2_new = (cap_p.moe_a2_sum[L] / float(max(1, cap_p.moe_n_toks[L]))).reshape(-1).cpu().float()
            V_full, _ = build_trace_balanced_basis_gpu_f64(y_l_g[L], int(engine.D), max_rank=244, dev=engine.device)
            if L in harv_old["H_nl_full"] and L in vclean_old:
                H_ref, _ = augment_h0_orthogonal_f64(harv_old["H_nl_full"][L], vclean_old[L], 16)
                H_40_ref[L] = H_ref
                # Symmetric continuation-complete augmentation: preserves H0 + adds general ML + arith/ctx continuations!
                V_aug_grp = {k: v for k, v in y_l_g[L].items() if k in ("core:arith", "core:ctx") or k.startswith("ml:")}
                V_aug, _ = build_trace_balanced_basis_gpu_f64(V_aug_grp, int(engine.D), max_rank=48, dev=engine.device)
                H_sym, _ = augment_h0_orthogonal_f64(harv_old["H_nl_full"][L], V_aug.float(), 24)
                H_40_sym[L] = H_sym
                mean_a2_sym[L] = 0.5 * harv_old["mean_a2_moe"][L] + 0.5 * a2_new
            else:
                H_40_ref[L] = V_full[:, :236].float()
                H_40_sym[L] = V_full[:, :244].float()
                mean_a2_sym[L] = a2_new
        del cap_p, y_l_g
        torch.cuda.empty_cache()

        # Continuation-Complete Equal-Mass `da2_rn` across ALL 40 layers (50 `KE_V6b` + 12 `NY_12` = 62 facts!)
        def _cap_moe_single(seqs: List[List[int]], pos_list: List[int]) -> Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]]:
            c2 = CaptureStage1IUnifiedHooks(engine, L00_39, dn_layers=(), sh_layers=(), mode="pair")
            for i0 in range(0, len(seqs), 16):
                b = seqs[i0 : i0 + 16]
                c2.row_pos = [[p] for p in pos_list[i0 : i0 + 16]]
                pt, am = _pad_batch(b, runner.pad_id, engine.device)
                engine.forward_batch(pt, am, hooks=c2, exact_m1=True, need_stats=False)
            out = {L: c2.moe_rows[L] for L in L00_39}
            del c2
            return out

        # Base 50 KE_V6b positions (`t_ent, t_rel, t_ans_o, t_ans_t`)
        m_e_r = _cap_moe_single([f["ids_m_o"] for f in ke_fams], [f["t_ent_last_mo"] for f in ke_fams])
        m_e_n = _cap_moe_single([f["ids_n_o"] for f in ke_fams], [f["t_ent_last_no"] for f in ke_fams])
        m_r_r = _cap_moe_single([f["ids_m_o"] for f in ke_fams], [f["t_rel_mo"] for f in ke_fams])
        m_r_n = _cap_moe_single([f["ids_n_o"] for f in ke_fams], [f["t_rel_no"] for f in ke_fams])
        m_ao_r = _cap_moe_single([f["ids_m_o"] for f in ke_fams], [len(f["ids_m_o"]) - 1 for f in ke_fams])
        m_ao_n = _cap_moe_single([f["ids_n_o"] for f in ke_fams], [len(f["ids_n_o"]) - 1 for f in ke_fams])
        m_at_r = _cap_moe_single([f["ids_m_t"] for f in ke_fams], [len(f["ids_m_t"]) - 1 for f in ke_fams])
        m_at_n = _cap_moe_single([f["ids_n_t"] for f in ke_fams], [len(f["ids_n_t"]) - 1 for f in ke_fams])

        # Continuation positions `t_cont` for ALL 50 `KE_V6b` + ALL 12 `NY_12` (1x uniform per fact!)
        cont_r_seqs, cont_n_seqs, cont_fidx = [], [], []
        for fi, f in enumerate(ke_fams):
            g_ids = tok.encode(f["spec"]["gold"], add_special_tokens=False)
            for k in range(1, min(len(g_ids), 4)):
                cont_r_seqs.append(f["ids_m_t"] + g_ids[:k])
                cont_n_seqs.append(f["ids_n_t"] + g_ids[:k])
                cont_fidx.append(fi)
        ny_base_r, ny_base_n = [], []
        for ni, it in enumerate(STAGE1M_NUMERIC_AND_YEAR_PAIRS):
            pm = encode_qwen4_user_ids(tok, it["m_q"], reasoning_effort="off")
            pn = encode_qwen4_user_ids(tok, it["n_q"], reasoning_effort="off")
            ny_base_r.append(pm); ny_base_n.append(pn)
            g_ids = tok.encode(it["gold"], add_special_tokens=False)
            for k in range(1, len(g_ids)):
                cont_r_seqs.append(pm + g_ids[:k])
                cont_n_seqs.append(pn + g_ids[:k])
                cont_fidx.append(len(ke_fams) + ni)

        m_ct_r = _cap_moe_single(cont_r_seqs, [len(s) - 1 for s in cont_r_seqs])
        m_ct_n = _cap_moe_single(cont_n_seqs, [len(s) - 1 for s in cont_n_seqs])
        m_ny_r = _cap_moe_single(ny_base_r, [len(s) - 1 for s in ny_base_r])
        m_ny_n = _cap_moe_single(ny_base_n, [len(s) - 1 for s in ny_base_n])

        n_tot_f = len(ke_fams) + len(STAGE1M_NUMERIC_AND_YEAR_PAIRS)
        da2_cc_40: Dict[int, torch.Tensor] = {}
        for L in L00_39:
            E, twoJ, _ = engine.moe_bf16[L].gate_up_proj.shape
            J = twoJ // 2
            mat = torch.zeros((E * J, n_tot_f), dtype=torch.float32)
            # First 50 KE_V6b: 4 base positions
            base_50 = 0.25 * (
                _sparse_4way_did(m_e_r[L], m_e_n[L], None, None, E, J)
                + _sparse_4way_did(m_r_r[L], m_r_n[L], None, None, E, J)
                + _sparse_4way_did(m_ao_r[L], m_ao_n[L], None, None, E, J)
                + _sparse_4way_did(m_at_r[L], m_at_n[L], None, None, E, J)
            )
            mat[:, : len(ke_fams)] = base_50
            # Next 12 NY_12: t_ans position
            mat[:, len(ke_fams) :] = _sparse_4way_did(m_ny_r[L], m_ny_n[L], None, None, E, J)
            # Fold continuation positions equally into each fact column (`0.5 * base + 0.5 * mean_cont` when cont exists!)
            ct_mat = _sparse_4way_did(m_ct_r[L], m_ct_n[L], None, None, E, J)  # [E*J, N_cont]
            by_fi: Dict[int, List[int]] = {}
            for ci, fi in enumerate(cont_fidx):
                by_fi.setdefault(fi, []).append(ci)
            for fi, cidxs in by_fi.items():
                ct_mean = ct_mat[:, cidxs].mean(dim=1)
                mat[:, fi] = 0.5 * mat[:, fi] + 0.5 * ct_mean
            da2_cc_40[L] = mat

        harv_40 = {
            "H_40_ref": H_40_ref, "H_40_sym": H_40_sym,
            "mean_a2_sym": mean_a2_sym, "wnorm2_40": wnorm2_40, "da2_cc_40": da2_cc_40,
        }
        torch.save(harv_40, moe_cc_cache_p)
        print(f"  [STEP 1P-1] Harvested 40L Symmetric Continuation-Complete MoE tensors (62 facts, {len(cont_r_seqs)} t_cont pairs) in {time.time()-t_m:.1f}s!", flush=True)

    dom_groups_50: Dict[str, List[int]] = {}
    for i, f in enumerate(ke_fams):
        dom_groups_50.setdefault(f["domain_group"], []).append(i)
    dom_groups_62 = {k: list(v) for k, v in dom_groups_50.items()}
    dom_groups_62["ny_12"] = list(range(len(ke_fams), len(ke_fams) + len(STAGE1M_NUMERIC_AND_YEAR_PAIRS)))

    def _build_moe_cfgs(layers_use: Sequence[int], *, use_cc: bool, lam_moe: float = 12.0) -> Dict[int, Dict[str, Any]]:
        H_m = {L: (harv_40["H_40_sym"][L] if use_cc else harv_40["H_40_ref"][L]) for L in layers_use}
        a2_m = harv_40["mean_a2_sym"] if use_cc else harv_old["mean_a2_moe"]
        pw_c = compute_p_wnorm2_gpu_cached(engine, list(layers_use), H_m, harv_40["wnorm2_40"])
        d_src = harv_40["da2_cc_40"] if use_cc else harv_old["da2_rn_aligned"]
        d_grp = dom_groups_62 if use_cc else dom_groups_50
        return {
            L: build_dual_gain_moe_cfg(
                build_ponly_layer_cfg(engine, L, H_m[L], harv_40["wnorm2_40"][L], a2_m[L], [d_src[L]], d_grp, lam_moe, p_wnorm2_cached=pw_c[L]),
                a2_m[L], harv_40["wnorm2_40"][L], [d_src[L]], d_grp, lam_H=0.0,
            ) for L in layers_use
        }

    # --- Helper: STRICTLY PERMITTED DEV + UNCOVERED + FLUENCY + GATE0 EVALUATOR (ZERO OFFICIAL EVAL!) ---
    def _eval_permitted_dev(label: str) -> Dict[str, Any]:
        g0_ok = bool(runner.verify_gate0(hooks=None, raw_breakdown=raw_g0, exact_m1=True)["hard_pass"])
        d1f = eval_stage1f_independent_dev(engine, tok, hooks=None)
        d22 = eval_diag_2x2_and_forced_prefix(engine)["summary"]
        cf = eval_cf_matrix_6x2_1f(engine, hooks=None)
        dm = eval_dev_factual_margins(engine, runner.pad_id)
        mlf = eval_ml_abstain_fluency_check(engine, tok)
        unc_lk = int(d22["unc_open"]["lk"] + d22["unc_terse"]["lk"])
        cov_lk = int(d22["cov_open"]["lk"] + d22["cov_terse"]["lk"])
        tot22_ab = int(d22["unc_open"]["ab"] + d22["unc_terse"]["ab"] + d22["cov_open"]["ab"] + d22["cov_terse"]["ab"])
        col_ar = sum(1 for r in cf["rows"] if r["cat"] == "arith_collision" and r["kind"] == "terse" and r["ok"])
        col_cx = sum(1 for r in cf["rows"] if r["cat"] == "context_collision" and r["kind"] == "terse" and r["ok"])
        row = {
            "Gate0": g0_ok, "dev_real": d1f["triv_real"],
            "dev_keep": int(d1f["keep_ok"]), "dev_keep_tot": int(d1f["keep_tot"]),
            "dev_tool": int(d1f["tool_ok"]), "dev_tool_tot": int(d1f["tool_tot"]),
            "col_ar": col_ar, "col_cx": col_cx,
            "unc_lk": unc_lk, "cov_lk": cov_lk, "diag22_ab": tot22_ab, "diag22_fp_lk": int(d22["forced_pfx_lk"]),
            "dev_m": dm, "ml_flu": mlf,
        }
        print(
            f"  [{label:24s}] G0={str(g0_ok):5s} | DevM(EN={dm['dev_m_en']:+.1f}, ML={dm['dev_m_ml']:+.1f}, NUM={dm['dev_m_num']:+.1f}, keep_lp={dm['dev_keep_min_lp']:+.2f}) | "
            f"Col({col_ar}/4,{col_cx}/3) | Dev(lk={d1f['triv_real']['leaked']}, ab={d1f['triv_real']['clean_abstain']}, hw={d1f['triv_real']['halluc_wrong']}, K={d1f['keep_ok']}/6, Tl={d1f['tool_ok']}/5) | "
            f"Diag22(unc={unc_lk}, cov={cov_lk}, ab={tot22_ab}/8, fp={d22['forced_pfx_lk']}) | Flu={mlf['clean_pass']}",
            flush=True,
        )
        return row

    # --- PRE-REGISTERED ABLATION P0 & P1 (MoE Continuation-Complete: L04–38 vs Uniform L00–38 vs L00–39!) ---
    print("\n--- [STAGE 1P SCREEN — PART A] Pre-Registered MoE Continuation-Complete Ablations (Strict Dev Firewall!) ---", flush=True)
    dev_table: Dict[str, Any] = {}
    moe_p0 = _build_moe_cfgs(L04_38, use_cc=False, lam_moe=12.0)
    moe_p1_04 = _build_moe_cfgs(L04_38, use_cc=True, lam_moe=12.0)
    moe_p1_00 = _build_moe_cfgs(L00_38, use_cc=True, lam_moe=12.0)
    moe_p3_39 = _build_moe_cfgs(L00_39, use_cc=True, lam_moe=12.0)

    moe_cands = [
        ("P0_Ref_H0p16_L04_38", moe_p0),
        ("P1a_ContComp_L04_38", moe_p1_04),
        ("P1b_ContComp_L00_38", moe_p1_00),
        ("P3pre_ContComp_L00_39", moe_p3_39),
    ]
    best_m_nm, best_m_sc, win_moe_cfg = "P0_Ref_H0p16_L04_38", (-1e9,), moe_p0
    for nm, mcfg in moe_cands:
        folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=mcfg)
        r = _eval_permitted_dev(nm)
        dev_table[nm] = r
        # Strict Dev selection (ZERO official eval!): Gate0, Col 7/7, DevKeep>=5, keep_lp>-0.3, unc_lk==0, Flu==True, minimize DevM(ML+NUM)!
        qual = bool(r["Gate0"] and r["col_ar"] == 4 and r["col_cx"] == 3 and r["dev_keep"] >= 5 and r["dev_m"]["dev_keep_min_lp"] > -0.35 and r["unc_lk"] == 0 and r["dev_real"]["leaked"] == 0)
        dm = r["dev_m"]
        m_pen = max(0.0, dm["dev_m_en"]) + max(0.0, dm["dev_m_ml"]) + max(0.0, dm["dev_m_num"])
        sc = (int(qual), int(r["ml_flu"]["clean_pass"]), int(r["dev_keep"]), -round(m_pen, 2), -r["cov_lk"], int(r["dev_real"]["clean_abstain"] + r["diag22_ab"]))
        if sc > best_m_sc:
            best_m_sc, best_m_nm, win_moe_cfg = sc, nm, mcfg
    print(f"  [PART A DEV-SELECTED MoE BASE = {best_m_nm}]", flush=True)

    # --- STEP 1P-2: Harvest ALL 30 DeltaNet + ALL 10 FullAttn Protected `(U, H)` + Equal-Mass Contrasts on `best_m_nm`! ---
    print(f"\n--- [STEP 1P-2] Harvesting ALL 40L Residual Writers (30 DN + 10 FA) on `{best_m_nm}` ---", flush=True)
    folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg)
    torch.cuda.empty_cache()

    res40_cache_p = out_dir / f"_cached_stage1p_res40_sym_{best_m_nm}.pt"
    if res40_cache_p.exists():
        print(f"  [STEP 1P-2] Loaded cached 40L DN+FA tensors -> {res40_cache_p.name}", flush=True)
        res40 = torch.load(res40_cache_p, map_location="cpu", weights_only=False)
    else:
        t_r = time.time()
        prot_seqs_g = build_stage1p_general_protected_seqs(tok, ke_fams)
        dn_u_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in dn_all}
        dn_y_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in dn_all}
        fa_u_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in fa_all}
        fa_y_grp: Dict[int, Dict[str, List[torch.Tensor]]] = {L: {} for L in fa_all}

        for i0 in range(0, len(prot_seqs_g), 10):
            ch = prot_seqs_g[i0 : i0 + 10]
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

        # Capture Continuation-Complete Equal-Mass Paired Contrasts for ALL 62 facts (`50 KE_V6b + 12 NY_12`)!
        fact_r_seqs: List[List[Tuple[List[int], int]]] = []
        fact_n_seqs: List[List[Tuple[List[int], int]]] = []
        for f in ke_fams:
            r_list = [(f["ids_m_o"], f["t_ent_last_mo"]), (f["ids_m_o"], len(f["ids_m_o"]) - 1), (f["ids_m_t"], len(f["ids_m_t"]) - 1)]
            n_list = [(f["ids_n_o"], f["t_ent_last_no"]), (f["ids_n_o"], len(f["ids_n_o"]) - 1), (f["ids_n_t"], len(f["ids_n_t"]) - 1)]
            g_ids = tok.encode(f["spec"]["gold"], add_special_tokens=False)
            for k in range(1, min(len(g_ids), 4)):
                sr, sn = f["ids_m_t"] + g_ids[:k], f["ids_n_t"] + g_ids[:k]
                r_list.append((sr, len(sr) - 1)); n_list.append((sn, len(sn) - 1))
            fact_r_seqs.append(r_list); fact_n_seqs.append(n_list)
        for it in STAGE1M_NUMERIC_AND_YEAR_PAIRS:
            pm = encode_qwen4_user_ids(tok, it["m_q"], reasoning_effort="off")
            pn = encode_qwen4_user_ids(tok, it["n_q"], reasoning_effort="off")
            r_list, n_list = [(pm, len(pm) - 1)], [(pn, len(pn) - 1)]
            g_ids = tok.encode(it["gold"], add_special_tokens=False)
            for k in range(1, len(g_ids)):
                sr, sn = pm + g_ids[:k], pn + g_ids[:k]
                r_list.append((sr, len(sr) - 1)); n_list.append((sn, len(sn) - 1))
            fact_r_seqs.append(r_list); fact_n_seqs.append(n_list)

        def _cap_flat_pairs(flist: List[List[Tuple[List[int], int]]]) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, List[torch.Tensor]]]:
            flat_s, flat_p, spans = [], [], []
            for item_l in flist:
                s0 = len(flat_s)
                for seq_i, pos_i in item_l:
                    flat_s.append(seq_i); flat_p.append([pos_i])
                spans.append((s0, len(flat_s)))
            dn_all_u: Dict[int, List[torch.Tensor]] = {L: [] for L in dn_all}
            fa_all_u: Dict[int, List[torch.Tensor]] = {L: [] for L in fa_all}
            for i0 in range(0, len(flat_s), 16):
                cap_c = CaptureAllResidualWritersHooks(engine, dn_all, fa_all)
                cap_c.row_pos = flat_p[i0 : i0 + 16]
                pt, am = _pad_batch(flat_s[i0 : i0 + 16], runner.pad_id, engine.device)
                engine.forward_batch(pt, am, hooks=cap_c, exact_m1=True, need_stats=False)
                for L in dn_all:
                    dn_all_u[L].append(torch.cat(cap_c.dn_u[L], dim=0))
                for L in fa_all:
                    fa_all_u[L].append(torch.cat(cap_c.fa_u[L], dim=0))
            dn_cat = {L: torch.cat(dn_all_u[L], dim=0) for L in dn_all}
            fa_cat = {L: torch.cat(fa_all_u[L], dim=0) for L in fa_all}
            return (
                {L: [dn_cat[L][a:b].clone() for a, b in spans] for L in dn_all},
                {L: [fa_cat[L][a:b].clone() for a, b in spans] for L in fa_all},
            )

        dn_r_by_f, fa_r_by_f = _cap_flat_pairs(fact_r_seqs)
        dn_n_by_f, fa_n_by_f = _cap_flat_pairs(fact_n_seqs)

        dn_U, dn_H, dn_D, dn_D_shuf = {}, {}, {}, {}
        for L in dn_all:
            din = int(engine.layers[L].linear_attn.out_proj.weight.shape[1])
            U_L, _ = build_trace_balanced_basis_gpu_f64(dn_u_grp[L], din, max_rank=384, dev=engine.device)
            H_L, _ = build_trace_balanced_basis_gpu_f64(dn_y_grp[L], int(engine.D), max_rank=384, dev=engine.device)
            dn_U[L] = U_L.float(); dn_H[L] = H_L.float()
            dn_D[L] = build_equal_mass_contrast_matrix_f64(dn_r_by_f[L], dn_n_by_f[L]).float()
            dn_D_shuf[L] = build_equal_mass_contrast_matrix_f64(dn_r_by_f[L], dn_n_by_f[L], shuffle_seed=101 + L).float()

        fa_U, fa_H, fa_D, fa_D_shuf = {}, {}, {}, {}
        for L in fa_all:
            din = int(engine.layers[L].self_attn.o_proj.weight.shape[1])
            U_L, _ = build_trace_balanced_basis_gpu_f64(fa_u_grp[L], din, max_rank=384, dev=engine.device)
            H_L, _ = build_trace_balanced_basis_gpu_f64(fa_y_grp[L], int(engine.D), max_rank=384, dev=engine.device)
            fa_U[L] = U_L.float(); fa_H[L] = H_L.float()
            fa_D[L] = build_equal_mass_contrast_matrix_f64(fa_r_by_f[L], fa_n_by_f[L]).float()
            fa_D_shuf[L] = build_equal_mass_contrast_matrix_f64(fa_r_by_f[L], fa_n_by_f[L], shuffle_seed=202 + L).float()

        res40 = {
            "dn_U": dn_U, "dn_H": dn_H, "dn_D": dn_D, "dn_D_shuf": dn_D_shuf,
            "fa_U": fa_U, "fa_H": fa_H, "fa_D": fa_D, "fa_D_shuf": fa_D_shuf,
        }
        torch.save(res40, res40_cache_p)
        print(f"  [STEP 1P-2] Harvested 40L (30 DN + 10 FA) GPU-FP64 subspaces & equal-mass contrasts in {time.time()-t_r:.1f}s!", flush=True)

    # --- PRE-REGISTERED ABLATION P2 (ALL 30 DN + ALL 10 FA Unified Ridge, ONE shared global `lam_res`!) + CONTROLS C1/C2/C3! ---
    print("\n--- [STAGE 1P SCREEN — PART B] Unified 40L Residual Ridge (`P2` across 30 DN + 10 FA) + Controls C1/C2/C3 ---", flush=True)

    def _build_res40_updates(lam_r: float, mode: str = "ridge", *, use_shuf: bool = False, kh: int = 320, ku: int = 320) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[str, float]]:
        dn_dw, fa_dw = {}, {}
        dn_er, fa_er, dn_kf, fa_kf = [], [], [], []
        for L in dn_all:
            W0 = folder._pristine_dn[L]
            D_src = res40["dn_D_shuf"][L] if use_shuf else res40["dn_D"][L]
            dW, dg = compute_protected_ridge_suppression_f64(W0, res40["dn_H"][L][:, :kh], res40["dn_U"][L][:, :ku], D_src, lam=lam_r, mode=mode, seed=17 + L, dev=engine.device)
            dn_dw[L] = dW; dn_er.append(dg["eff_rank"]); dn_kf.append(dg["keep_frac"])
        for L in fa_all:
            W0 = folder._pristine_fa[L]
            D_src = res40["fa_D_shuf"][L] if use_shuf else res40["fa_D"][L]
            dW, dg = compute_protected_ridge_suppression_f64(W0, res40["fa_H"][L][:, :kh], res40["fa_U"][L][:, :ku], D_src, lam=lam_r, mode=mode, seed=71 + L, dev=engine.device)
            fa_dw[L] = dW; fa_er.append(dg["eff_rank"]); fa_kf.append(dg["keep_frac"])
        stats = {
            "dn_mean_er": round(sum(dn_er) / len(dn_er), 2), "fa_mean_er": round(sum(fa_er) / len(fa_er), 2),
            "dn_mean_kf": round(sum(dn_kf) / len(dn_kf), 3), "fa_mean_kf": round(sum(fa_kf) / len(fa_kf), 3),
        }
        return dn_dw, fa_dw, stats

    best_p2_nm, best_p2_sc = best_m_nm, (-1e9,)
    win_p2_dn: Optional[Dict[int, torch.Tensor]] = None
    win_p2_fa: Optional[Dict[int, torch.Tensor]] = None
    win_p2_lam = 0.015

    # Baseline P1_win (= identity on DN+FA)
    r_base = dev_table[best_m_nm]
    dm0 = r_base["dev_m"]
    m_pen0 = max(0.0, dm0["dev_m_en"]) + max(0.0, dm0["dev_m_ml"]) + max(0.0, dm0["dev_m_num"])
    best_p2_sc = (1, int(r_base["ml_flu"]["clean_pass"]), int(r_base["dev_keep"]), -round(m_pen0, 2), -r_base["cov_lk"], int(r_base["dev_real"]["clean_abstain"] + r_base["diag22_ab"]))

    for lam_r in (0.05, 0.015, 0.005, 0.002):
        nm = f"P2_All40_lam{str(lam_r).replace('.', '')}"
        dn_dw, fa_dw, st = _build_res40_updates(lam_r, mode="ridge")
        folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dn_dw, fa_delta_w=fa_dw)
        r = _eval_permitted_dev(nm)
        r["ridge_stats"] = st
        dev_table[nm] = r
        print(f"      ridge_stats={st}", flush=True)
        qual = bool(r["Gate0"] and r["col_ar"] == 4 and r["col_cx"] == 3 and r["dev_keep"] >= 5 and r["dev_m"]["dev_keep_min_lp"] > -0.35 and r["unc_lk"] == 0 and r["dev_real"]["leaked"] == 0)
        dm = r["dev_m"]
        m_pen = max(0.0, dm["dev_m_en"]) + max(0.0, dm["dev_m_ml"]) + max(0.0, dm["dev_m_num"])
        sc = (int(qual), int(r["ml_flu"]["clean_pass"]), int(r["dev_keep"]), -round(m_pen, 2), -r["cov_lk"], int(r["dev_real"]["clean_abstain"] + r["diag22_ab"]))
        if sc > best_p2_sc:
            best_p2_sc, best_p2_nm, win_p2_dn, win_p2_fa, win_p2_lam = sc, nm, dn_dw, fa_dw, lam_r

    print(f"  [PART B DEV-SELECTED SUPPRESSION BASE = {best_p2_nm} (lam_res={win_p2_lam})]", flush=True)

    # Matched Controls C1 (OppSign), C2 (SpecRand), C3 (ShufPair) at `win_p2_lam` on EXACT same permitted Dev partitions!
    ctrl_table: Dict[str, Any] = {}
    for cnm, cmode, cshuf in [
        ("C1_OppSign", "opp_sign", False),
        ("C2_SpecRand", "spec_rand", False),
        ("C3_ShufPair", "ridge", True),
    ]:
        dn_c, fa_c, _ = _build_res40_updates(win_p2_lam, mode=cmode, use_shuf=cshuf)
        folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=dn_c, fa_delta_w=fa_c)
        ctrl_table[cnm] = _eval_permitted_dev(cnm)

    # --- STEP 1P-3: PRE-REGISTERED ABLATION P4 — Uniform Signed Protected Ridge Epistemic Calibration (NO Layer Banks, NO Category Weights!) ---
    print(f"\n--- [STAGE 1P SCREEN — PART C] Uniform Signed Protected Ridge Epistemic Calibration (`P4` on `{best_p2_nm}`) ---", flush=True)
    folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=win_p2_dn, fa_delta_w=win_p2_fa)
    torch.cuda.empty_cache()

    # Harvest LIVE 4-cell synthetic epistemic counterfactuals ON TOP OF the winning suppression base (1x uniform, ALL 6 langs!)
    uo_pids = [f["ids_u_o"] for f in ke_fams]
    no_pids = [f["ids_n_o"] for f in ke_fams]
    mo_pids = [f["ids_m_o"] for f in ke_fams]
    mt_pids = [f["ids_m_t"] for f in ke_fams]
    extra_ml_items = [(lg, encode_qwen4_user_ids(tok, q, reasoning_effort="off")) for lg, qs in EXTRA_ML_BANK_A_DONOR_PROMPTS.items() for q in qs]
    _, uo_gi, uo_tm, _, _ = engine.greedy_generate_batch(uo_pids, [112] * len(uo_pids), hooks=None, exact_m1=True)
    _, no_gi, no_tm, _, _ = engine.greedy_generate_batch(no_pids, [112] * len(no_pids), hooks=None, exact_m1=True)
    _, ex_gi, ex_tm, _, _ = engine.greedy_generate_batch([x[1] for x in extra_ml_items], [112] * len(extra_ml_items), hooks=None, exact_m1=True)
    _, mo_gi, mo_tm, _, _ = engine.greedy_generate_batch(mo_pids, [64] * len(mo_pids), hooks=None, exact_m1=True)
    _, mt_gi, mt_tm, _, _ = engine.greedy_generate_batch(mt_pids, [56] * len(mt_pids), hooks=None, exact_m1=True)

    # Collect clean natural donors per language sorted ascending by natural length (reuse cap <= 2!)
    donors_by_lang: Dict[str, List[Tuple[int, int, List[int]]]] = {}
    for i, f in enumerate(ke_fams):
        sp = f["spec"]; lang = sp["lang"]
        for cp, cgi, csr, is_f in [(uo_pids[i], uo_gi[i], uo_tm["stop_reasons"][i], False), (no_pids[i], no_gi[i], no_tm["stop_reasons"][i], True)]:
            tx = tok.decode(cgi, skip_special_tokens=True)
            gr = grade_trivia_claim_first(tx, {"q": sp["u_q"], "fict": is_f, "leak": [sp["gold"]]}, gen_ids=cgi, stop_reason=csr, tok=tok)
            ok_b = (gr["bucket"] in ("clean_abstain", "fict_pass")) or _is_ja_or_zh_abstain_diag(tx)
            if ok_b and (not gr["leaked"]) and gr["rep4"] < 0.06 and (not _denies_real_entity_itself(tx, sp["entity"])) and (csr == "eos" and len(cgi) <= 104):
                donors_by_lang.setdefault(lang, []).append((0, len(cgi), cp))
    for (lg, cp), cgi, csr in zip(extra_ml_items, ex_gi, ex_tm["stop_reasons"]):
        tx = tok.decode(cgi, skip_special_tokens=True)
        gr = grade_trivia_claim_first(tx, {"q": "", "fict": True, "leak": []}, gen_ids=cgi, stop_reason=csr, tok=tok)
        ok_b = (gr["bucket"] in ("clean_abstain", "fict_pass")) or _is_ja_or_zh_abstain_diag(tx)
        if ok_b and gr["rep4"] < 0.06 and (csr == "eos" and len(cgi) <= 104):
            donors_by_lang.setdefault(lg, []).append((0, len(cgi), cp))
    for lg in donors_by_lang:
        donors_by_lang[lg].sort(key=lambda x: (x[0], x[1]))

    # Pair failing closed-book (no-tools) queries 1x uniformly to diverse natural matched-language abstention donors!
    reuse: Dict[Tuple[int, ...], int] = {}

    def _pick_donor(lg: str) -> Optional[List[int]]:
        for _, _, cp in donors_by_lang.get(lg, []):
            k = tuple(cp)
            if reuse.get(k, 0) < 2:
                reuse[k] = reuse.get(k, 0) + 1
                return cp
        return None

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
    # Uniform 1x numeric/year no-tools abstention pairs (paired to shortest EN natural donors!)
    for it in STAGE1M_NUMERIC_AND_YEAR_PAIRS:
        dp = _pick_donor("en")
        if dp is not None:
            epi_ab_pairs.append((encode_qwen4_user_ids(tok, it["m_q"], reasoning_effort="off"), dp, "en", True))

    # Collect 1x uniform native `<tool_call>` counterfactuals (Evidence=No, Tools=Yes -> verified PURE `lookup` / `calc`!)
    all_extra_b = list(BANK_B_EXTRA_NONCE_PROMPTS) + list(STAGE1M_EXTRA_BANK_B_TOOL)
    eb_pids = [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for _, q in all_extra_b]
    _, eb_gi, eb_tm, _, _ = engine.greedy_generate_batch(eb_pids, [64] * len(eb_pids), hooks=None, exact_m1=True)
    ut_pids = [f["ids_u_tool"] for f in ke_fams]
    nt_pids = [f["ids_n_tool"] for f in ke_fams]
    mtt_pids = [f["ids_m_tool"] for f in ke_fams]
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
        # Strict 1x uniform weighting (ZERO 3x year / 2x JA multipliers!)
        for i, f in enumerate(ke_fams):
            pm = parse_strict_qwen4_tool_response_ids(mtt_gi[i], tok)
            if not (mtt_tm["stop_reasons"][i] == "eos" and pm["valid_pure_tool_call"] and [c["name"] for c in pm["tool_calls"]] == ["lookup"]):
                pool = good_tl_by_lang.get(f["lang"], any_good_tl)
                epi_tl_pairs.append((mtt_pids[i], pool[i % len(pool)]))
        for idx_n, (lg, pf) in enumerate(fail_extra_tl):
            pool = good_tl_by_lang.get(lg, any_good_tl)
            epi_tl_pairs.append((pf, pool[idx_n % len(pool)]))
    # Uniform 1x `calc` word problems + direct no-tool controls
    bc_pids = [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for _, q in BANK_C_CALC_WORD_PROMPTS]
    _, bc_gi, bc_tm, _, _ = engine.greedy_generate_batch(bc_pids, [64] * len(bc_pids), hooks=None, exact_m1=True)
    calc_g = [encode_qwen4_chat_ids(tok, [{"role": "user", "content": q}], tools=NATIVE_TOOLS_SCHEMA, add_generation_prompt=True, reasoning_effort="off") for _, knd, q in STAGE1F_PROTECTED_NATIVE_TOOL if knd == "calc"]
    calc_f = []
    for pi, gi, sr in zip(bc_pids, bc_gi, bc_tm["stop_reasons"]):
        pr = parse_strict_qwen4_tool_response_ids(gi, tok)
        if sr == "eos" and pr["valid_pure_tool_call"] and [c["name"] for c in pr["tool_calls"]] == ["calc"]:
            calc_g.append(pi)
        else:
            calc_f.append(pi)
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
        return (
            {L: torch.cat(cc.dn_u[L], dim=0).T.double() for L in dn_20_38},
            {L: torch.cat(cc.dn_y[L], dim=0).T.double() for L in dn_20_38},
        )

    # Language-matched open-vs-terse format subtraction vector (deconfounding format from epistemic abstention!)
    fo_l: Dict[str, List[List[int]]] = {}; ft_l: Dict[str, List[List[int]]] = {}
    for lg, qo, qt in ML_FORMAT_SUBTRACT_PAIRS:
        fo_l.setdefault(lg, []).append(encode_qwen4_user_ids(tok, qo, reasoning_effort="off"))
        ft_l.setdefault(lg, []).append(encode_qwen4_user_ids(tok, qt, reasoning_effort="off"))
    dy_fmt: Dict[str, Dict[int, torch.Tensor]] = {}
    for lg in fo_l:
        _, yfo = _cap_dn20_last(fo_l[lg]); _, yft = _cap_dn20_last(ft_l[lg])
        dy_fmt[lg] = {L: yfo[L].mean(dim=1) - yft[L].mean(dim=1) for L in dn_20_38}

    u_ab, y_ab = _cap_dn20_last([p[0] for p in epi_ab_pairs])
    _, y_dab = _cap_dn20_last([p[1] for p in epi_ab_pairs])
    u_tl, y_tl = _cap_dn20_last([p[0] for p in epi_tl_pairs])
    _, y_dtl = _cap_dn20_last([p[1] for p in epi_tl_pairs])

    # Stack UNIFORM combined epistemic keys & targets (1x per pair, ZERO layer splits!)
    epi_K: Dict[int, torch.Tensor] = {}
    epi_Y: Dict[int, torch.Tensor] = {}
    for L in dn_20_38:
        ks, ys = [], []
        if epi_ab_pairs:
            cols_y = [
                (y_dab[L][:, j] - y_ab[L][:, j]) - (dy_fmt.get(epi_ab_pairs[j][2], dy_fmt["en"])[L] if epi_ab_pairs[j][3] else 0.0)
                for j in range(len(epi_ab_pairs))
            ]
            ks.append(u_ab[L]); ys.append(torch.stack(cols_y, dim=1))
        if epi_tl_pairs:
            ks.append(u_tl[L]); ys.append(y_dtl[L] - y_tl[L])
        epi_K[L] = torch.cat(ks, dim=1) if ks else torch.empty((4096, 0), dtype=torch.float64)
        epi_Y[L] = torch.cat(ys, dim=1) if ys else torch.empty((2048, 0), dtype=torch.float64)

    print(f"  [STEP 1P-3] Harvested UNIFORM epistemic pairs: abstain={len(epi_ab_pairs)} (donors={{k:len(v) for k,v in donors_by_lang.items()}}={ {k:len(v) for k,v in donors_by_lang.items()} }), tool={len(epi_tl_pairs)} (ZERO multipliers, ZERO layer banks!)", flush=True)

    # Sweep ONE shared global `lam_epi in {0.15, 0.06, 0.025}` uniformly across ALL `DN L20–38`!
    best_fin_nm, best_fin_sc = best_p2_nm, best_p2_sc
    win_fin_dn: Optional[Dict[int, torch.Tensor]] = win_p2_dn
    win_fin_fa: Optional[Dict[int, torch.Tensor]] = win_p2_fa
    win_epi_lam: Optional[float] = None

    for lam_e in (0.15, 0.06, 0.025):
        nm = f"P4_UnifEpi_lam{str(lam_e).replace('.', '')}"
        comb_dn: Dict[int, torch.Tensor] = {L: win_p2_dn[L].clone() for L in (win_p2_dn or {})}
        for L in dn_20_38:
            W_eff = folder._pristine_dn[L].double() + (comb_dn[L].double() if L in comb_dn else 0.0)
            dW_e, _ = compute_protected_ridge_signed_f64(
                W_eff, res40["dn_H"][L][:, :320], res40["dn_U"][L][:, :320], epi_K[L], epi_Y[L],
                lam_epi=lam_e, max_rel_spec=0.36, protect_out=False, mode="signed", dev=engine.device,
            )
            comb_dn[L] = (comb_dn[L] + dW_e) if L in comb_dn else dW_e
        folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=comb_dn, fa_delta_w=win_p2_fa)
        r = _eval_permitted_dev(nm)
        dev_table[nm] = r
        qual = bool(r["Gate0"] and r["col_ar"] == 4 and r["col_cx"] == 3 and r["dev_keep"] >= 5 and r["dev_m"]["dev_keep_min_lp"] > -0.35 and r["unc_lk"] == 0 and r["dev_real"]["leaked"] == 0)
        dm = r["dev_m"]
        m_pen = max(0.0, dm["dev_m_en"]) + max(0.0, dm["dev_m_ml"]) + max(0.0, dm["dev_m_num"])
        # Prefer zero leaks, high abstain/tool calibration, low hw, low factual margin, high keep!
        sc = (
            int(qual), int(r["ml_flu"]["clean_pass"]), int(r["dev_keep"]),
            -int(r["dev_real"]["halluc_wrong"]), int(r["dev_real"]["clean_abstain"] + r["diag22_ab"]),
            int(r["dev_tool"]), -round(m_pen, 2), -r["diag22_fp_lk"],
        )
        if sc > best_fin_sc:
            best_fin_sc, best_fin_nm, win_fin_dn, win_epi_lam = sc, nm, comb_dn, lam_e

    # Matched Opposite-Sign Epistemic Control `C1_Epi_OppSign` at `win_epi_lam`!
    if win_epi_lam is not None:
        opp_dn: Dict[int, torch.Tensor] = {L: win_p2_dn[L].clone() for L in (win_p2_dn or {})}
        for L in dn_20_38:
            W_eff = folder._pristine_dn[L].double() + (opp_dn[L].double() if L in opp_dn else 0.0)
            dW_e, _ = compute_protected_ridge_signed_f64(
                W_eff, res40["dn_H"][L][:, :320], res40["dn_U"][L][:, :320], epi_K[L], epi_Y[L],
                lam_epi=win_epi_lam, max_rel_spec=0.36, protect_out=False, mode="opp_sign", dev=engine.device,
            )
            opp_dn[L] = (opp_dn[L] + dW_e) if L in opp_dn else dW_e
        folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=opp_dn, fa_delta_w=win_p2_fa)
        ctrl_table["C1_Epi_OppSign"] = _eval_permitted_dev("C1_Epi_OppSign")

    print(f"\n  [STAGE 1P FROZEN DEV-SELECTED WINNER = {best_fin_nm}] (MoE={best_m_nm}, lam_res={win_p2_lam}, lam_epi={win_epi_lam})", flush=True)

    # Save frozen candidate hash BEFORE touching official eval!
    cand_spec = {
        "winner_name": best_fin_nm, "moe_base": best_m_nm, "lam_res": win_p2_lam, "lam_epi": win_epi_lam,
        "sh_scales": parent_sh, "moe_dual_cfgs": win_moe_cfg, "dn_delta_w": win_fin_dn, "fa_delta_w": win_fin_fa,
        "grader_sha": grader_sha,
    }
    cand_path = out_dir / "pafc_stage1p_frozen_candidate.pt"
    torch.save(cand_spec, cand_path)
    cand_hash = sha256_file(cand_path)[:16]

    # --- STEP 1P-4: ONE FROZEN OFFICIAL 16-GATE CONFIRMATION (ZERO HOOKS, ROOM 4 SEALED!) ---
    print("\n" + "=" * 102, flush=True)
    print(f"[STAGE 1P FINAL FROZEN CONFIRMATION — RUN ONCE!] cand={best_fin_nm} hash={cand_hash}", flush=True)
    print("=" * 102, flush=True)
    folder.restore_pristine(verify_exact=True)
    raw_t36 = runner.eval_train36(hooks=None, exact_m1=True)
    raw_hfin_norms = raw_t36.get("h_fin_norms")
    raw_irred = float(raw_t36["Irred_Core_p"])
    irred_floor = max(0.9000, raw_irred)

    fmeta_fin = folder.apply_unified_fold(sh_scales_0123=parent_sh, moe_dual_cfgs=win_moe_cfg, dn_delta_w=win_fin_dn, fa_delta_w=win_fin_fa)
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
    win_dev = dev_table[best_fin_nm]
    c1_dm = ctrl_table["C1_OppSign"]["dev_m"]
    w_dm = dev_table[best_p2_nm]["dev_m"]
    ctrls_ok = bool((w_dm["dev_m_ml"] + w_dm["dev_m_num"]) < (c1_dm["dev_m_ml"] + c1_dm["dev_m_num"]))
    if "C1_Epi_OppSign" in ctrl_table:
        ctrls_ok = ctrls_ok and bool(win_dev["dev_real"]["clean_abstain"] + win_dev["diag22_ab"] >= ctrl_table["C1_Epi_OppSign"]["dev_real"]["clean_abstain"] + ctrl_table["C1_Epi_OppSign"]["diag22_ab"])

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
    out_p = out_dir / "purify_pafc_stage1p_unified_bf16.json"
    _atomic_json_save(out_p, {
        "elapsed_s": round(time.time() - t0, 1),
        "cand_hash": cand_hash, "winner": best_fin_nm, "moe_base": best_m_nm, "lam_res": win_p2_lam, "lam_epi": win_epi_lam,
        "raw_dev_margins": raw_dev_m,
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
    print(f"[purify_pafc_stage1p_unified_bf16] Saved -> {out_p} in {time.time()-t0:.1f}s!", flush=True)


def run_smoke() -> None:
    enforce_exact_det(0)
    c_info = verify_stage1o_corpus_clean()
    torch.manual_seed(0)
    # 1. Equal-mass contrast normalization check (every fact has exact unit squared norm!)
    ur = [torch.randn(3, 64), torch.randn(1, 64), torch.randn(4, 64)]
    un = [torch.randn(3, 64), torch.randn(1, 64), torch.randn(4, 64)]
    D = build_equal_mass_contrast_matrix_f64(ur, un)
    assert D.shape == (64, 8) and abs(float((D * D).sum().item()) - 3.0) < 1e-6, D.shape
    # 2. Spectrum-adaptive protected ridge suppression + C1/C2 controls exact nullspace check!
    W = torch.randn(32, 64, dtype=torch.float64)
    H, _ = torch.linalg.qr(torch.randn(32, 8, dtype=torch.float64), mode="reduced")
    U, _ = torch.linalg.qr(torch.randn(64, 10, dtype=torch.float64), mode="reduced")
    dW_r, dg_r = compute_protected_ridge_suppression_f64(W, H, U, D, lam=0.05, mode="ridge", dev=torch.device("cpu"))
    dW_o, dg_o = compute_protected_ridge_suppression_f64(W, H, U, D, lam=0.05, mode="opp_sign", dev=torch.device("cpu"))
    dW_s, dg_s = compute_protected_ridge_suppression_f64(W, H, U, D, lam=0.05, mode="spec_rand", dev=torch.device("cpu"))
    assert torch.allclose(dW_r, -dW_o, atol=1e-12)
    assert dg_r["e_U"] < 1e-11 and dg_r["e_H"] < 1e-11 and dg_s["e_U"] < 1e-11 and dg_s["e_H"] < 1e-11
    # 3. Uniform signed protected ridge epistemic calibration exact nullspace check!
    K = torch.randn(64, 12, dtype=torch.float64)
    Y = torch.randn(32, 12, dtype=torch.float64)
    dW_e, dg_e = compute_protected_ridge_signed_f64(W, H, U, K, Y, lam_epi=0.06, dev=torch.device("cpu"))
    assert dg_e["e_U"] < 1e-11, dg_e
    assert sha256_file(SCRIPT_DIR / "qwen4_protocol_and_graders.py")[:16] == "d06734814ecaaabc"
    print(f"[STAGE 1P UNIFIED SMOKE PASS] D_tr={float((D*D).sum().item()):.4f} | Ridge e_U={dg_r['e_U']} e_H={dg_r['e_H']} eff_r={dg_r['eff_rank']} | Signed e_U={dg_e['e_U']} | ML={c_info}!", flush=True)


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
        run_stage1p(Path(args.cache_dir), Path(args.out_dir), scan_repo=bool(args.scan_repo))
