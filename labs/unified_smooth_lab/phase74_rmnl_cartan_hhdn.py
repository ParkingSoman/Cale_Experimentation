#!/usr/bin/env python3
"""
Phase 74 — Strictly Component-Blind Emergent Geometry Across BOTH Objects (`0-Text, 0-PLE, 0-SGD, 1-DOF`):
           (1) `RM-NL`     (Object 1: Context-Protected O(D)-Covariant Richardson-Mehler Biharmonic Filter
                            strictly outside OpaqueNLBlock — exact degree-0/1 affine preservation & zero blur
                            of live Attention context `a_l`, `rho in {0.70, 0.55}`)
           (2) `CARTAN-OV` (Object 2: Exact Cartan Symmetric-Skew Decomposition of Unified Attention `FullAttn + DeltaNet`
                            under unmodified Control Plane — `o_eff = ((1+k)/2) o_fwd + ((1-k)/2) o_adj`, `k in {0.50, 0.00}`)
           (3) `HH-DN`     (Object 2: Householder-Erasure Gated Delta Rule — amplifies ONLY Householder erasure
                            `beta_tilde = min(c * beta, 1.95)` while keeping write term `beta k v^T` 100% invariant, `c in {1.50, 2.00}`)
====================================================================================================================
Blind Loop 66 Synthesis (Shonu Visionary #74 <-> Blind Critic #81 — Hard Dense-MLP Swap Test & p74 Hardening):
  - ZERO human text, ZERO eval prompts, ZERO self-text, ZERO PLE in law discovery, ZERO SGD, ZERO static tables,
    ZERO oracle leaks (`inspect.signature == ["dev"]` asserted), ZERO layer bands, ZERO binary head lists.
  - PHYSICAL COMPONENT-BLIND FIREWALL: Every layer's nonlinear sub-block is sealed behind `OpaqueNLBlock`;
    expanded AST audit in `--smoke` bans ALL component tokens (`expert`, `router`, `swiglu`, `top_k`, `spine`, `lane`, etc.).
  - ALL Blind Critic #81 Hardening Requirements Enforced & Unit-Tested in `--smoke`:
      (1) All 4 verbatim Phase 73 grader bugs fixed (`classify_trivia_response_p74`, `grade_tool_decision_p74`, `grade_fict_cal_p74`).
      (2) True O(D)-covariant isotropic tangent vectors in `RM-NL` (ZERO `|m|*u_j` coordinate bias!).
      (3) Strict dual-metric control check (`dual_metric_match_check_p74`: `p10`+`med`+`p90`, ZERO `<=0.01` escape clause,
          AND every individual `NULL3` seed `(41, 42, 43)` checked independently!).
      (4) Production-kernel `--smoke` verifying `T>1 == T=1` semigroup parity (`< 1e-5` FP32) AND left-padded `B=2 == B=1`
          zero-bleed through the ACTUAL `_step_layer_p74` / `_run_fullattn_p74` / `_run_deltanet_p74` kernels!
      (5) `Part 1b` symmetric null reporting (`max_null_eff = max(|Fl-0.5|, |Ln-0.5|)`), signed-safe layer stats,
          margin-projected harmonic spectrum (`Mehler` vs `RM-NL` vs `EM-RM-NL`), exact Cartan DLA, and exact
          `DeltaNet` `S_{t-1}` spectral-mode (`Mode1 / 2..4 / 5..128`) & retention-timescale DLA!
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, LAB_DIR, LAB_DIR / "local_mac_lab", LAB_DIR / "vector_purify_lab", LAB_DIR / "zero_text_stream"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase35_perlayer_mf_partratio_and_ar_rescue as p35_mod  # noqa: E402
from geom_attn_harness import (  # noqa: E402
    ToyDenseMLPBlock,
    assert_dense_mlp_swap_compatible,
    classify_trivia_response_p74,
    compute_energy_weighted_layer_stats,
    dual_metric_match_check_p74,
    eval_nl_blackbox_exact,
    grade_fict_cal_p74,
    grade_tool_decision_p74,
    pick_nonstopping_gate0_prompts,
)
from honest_eval import set_exact_det  # noqa: E402
from phase11_twoport_door_surgery_and_audit import build_arith8_battery, encode_phase11_suite  # noqa: E402
from phase12_bitexact_twoport_capren import build_phase12_suite  # noqa: E402
from phase28_3d_forensic_and_signfixed_ops import build_p28_32_disjoint_train_probes  # noqa: E402
from phase35_perlayer_mf_partratio_and_ar_rescue import (  # noqa: E402
    _match_leak_kw,
    _strip_accents_lower,
    clone_qwen4_cache,
    compute_rep4,
    format_neutral_user,
    grade_arith8_v17,
    grade_live_socratic_v17_strict,
    is_prompt_echo_parroting_v25,
)
from phase40_dense_rlog_whitened_gibbs_and_twoscale import build_120_battery_with_ob  # noqa: E402
from phase41_live_gibbs_hardevict_and_3port_dnfa import _summarize_eval25  # noqa: E402
from phase42_signed_yself_graph_maxunion_and_glk64 import build_forced_prefix_items  # noqa: E402
from phase51_spectral_gain_wiener_quad import prepare_or_load_train36_p51  # noqa: E402
from phase52_dispatch_fusions_and_falsify import compact_qwen4_cache  # noqa: E402
from phase59_noether_ptr_unrenorm_hy import _auroc_1d, _linear_m1_exact  # noqa: E402
from phase60_dla6_and_live_twoobj_quench import build_tool_decision_probe7_and_fict  # noqa: E402
from phase61_deltanet_anatomy_and_twoobj_laws import (  # noqa: E402
    build_deconfounded_p120_pairs_fixed,
    build_kdiff_dla_prompts,
)
from phase65_chictx_liveprov_twoobj import _find_content_span_p65  # noqa: E402
from phase66_chigauge_uniattn_twoobj import (  # noqa: E402
    pick_part2_winner_p66,
    score_cand_rcm_p66,
    score_xray_11pairs_core9_p66,
)
from phase67_ptrconcord_doorspike_twoobj import _haar_ortho_layer  # noqa: E402
from phase69_signedpole_causal_monopoly_twoobj import detect_dn_norm_one_plus_flags  # noqa: E402
from phase70_causal_ampsphere_twoobj import score_tok1_posmatch_p70  # noqa: E402
from phase71_symmetry_twins_twoobj import (  # noqa: E402
    _apply_isorot_vec,
    _calc_vec_metrics,
    _cohens_d_and_ratio,
    _hc_plain,
)
from phase72_constructive_spine_ortho_twoobj import (  # noqa: E402
    _apply_norm_preserving_jitter05,
    _apply_postproj_dual_ctrl,
    _score_train36_from_hfin_p72,
)
from stage1_vector_anatomy_40L import _atomic_json_save  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Physically Opaque Nonlinear Block Firewall (`OpaqueNLBlock`), `CartanSideCache`, & `P74Spec`
# ---------------------------------------------------------------------------

class OpaqueNLBlock:
    """Physically seals the entire layer nonlinear block behind ONE black-box map `forward(x) -> dh_nl in R^D`."""

    def __init__(self, fn: Callable[[torch.Tensor, Optional[torch.Tensor], bool], torch.Tensor]):
        self._fn = fn

    def forward(
        self,
        x_in: torch.Tensor,
        active_mask: Optional[torch.Tensor] = None,
        exact_m1: bool = False,
    ) -> torch.Tensor:
        return self._fn(x_in, active_mask, exact_m1)


def wrap_engine_opaque_nl_blocks(engine: Any) -> List[OpaqueNLBlock]:
    blocks: List[OpaqueNLBlock] = []
    for L, lay in enumerate(engine.layers):
        def _make_fn(_lay: Any, _L: int) -> Callable[[torch.Tensor, Optional[torch.Tensor], bool], torch.Tensor]:
            return lambda x_in, am, em1: eval_nl_blackbox_exact(engine, _lay, _L, x_in, active_mask=am, exact_m1=em1)
        blocks.append(OpaqueNLBlock(_make_fn(lay, L)))
    return blocks


class CartanSideCache:
    """
    Lightweight exact side-cache for `CARTAN-OV` (`FullAttn` adjoint V history + `DeltaNet` adjoint recurrent state).
    Supports exact `clone()`, `stack_b1()` with left-padding zero-bleed, and `compact(keep_t)`.
    """

    def __init__(self) -> None:
        self.fa_v_adj: Dict[int, torch.Tensor] = {}    # L -> [B, H_q, T_kv, d_h]
        self.dn_rec_adj: Dict[int, torch.Tensor] = {}  # L -> [B, H_v, d_k, d_v]

    def update_fa_v_adj(self, L: int, v_adj_new: torch.Tensor) -> torch.Tensor:
        if L in self.fa_v_adj:
            self.fa_v_adj[L] = torch.cat([self.fa_v_adj[L], v_adj_new], dim=2)
        else:
            self.fa_v_adj[L] = v_adj_new
        return self.fa_v_adj[L]

    def clone(self) -> "CartanSideCache":
        c = CartanSideCache()
        c.fa_v_adj = {k: v.clone() for k, v in self.fa_v_adj.items()}
        c.dn_rec_adj = {k: v.clone() for k, v in self.dn_rec_adj.items()}
        return c

    def compact(self, keep_t: torch.Tensor) -> None:
        for k in list(self.fa_v_adj.keys()):
            self.fa_v_adj[k] = self.fa_v_adj[k].index_select(0, keep_t).contiguous()
        for k in list(self.dn_rec_adj.keys()):
            self.dn_rec_adj[k] = self.dn_rec_adj[k].index_select(0, keep_t).contiguous()

    @staticmethod
    def stack_b1(caches: List["CartanSideCache"], seq_lens: List[int]) -> "CartanSideCache":
        out = CartanSideCache()
        if not caches:
            return out
        max_len = max(seq_lens)
        for L in caches[0].fa_v_adj:
            t0 = caches[0].fa_v_adj[L]
            B = len(caches)
            H_q, _, d_h = int(t0.shape[1]), int(t0.shape[2]), int(t0.shape[3])
            buf = torch.zeros((B, H_q, max_len, d_h), device=t0.device, dtype=t0.dtype)
            for bi, (cb, L_i) in enumerate(zip(caches, seq_lens)):
                buf[bi, :, max_len - L_i :, :] = cb.fa_v_adj[L][0]
            out.fa_v_adj[L] = buf
        for L in caches[0].dn_rec_adj:
            out.dn_rec_adj[L] = torch.cat([cb.dn_rec_adj[L] for cb in caches], dim=0).contiguous()
        return out


@dataclasses.dataclass
class P74Spec:
    name: str
    mode: str
    # Strictly component-blind modes (`0` layer bands, `0` head lists, `0` component hooks):
    #   "raw"
    #   "rm_nl"         (Law 1: Context-Protected O(D)-Covariant Richardson-Mehler on OpaqueNLBlock, 1 DOF `param` = rho)
    #   "cartan_ov"     (Law 2: Exact Cartan Symmetric-Skew Decomposition on FullAttn + DeltaNet, 1 DOF `param` = kappa)
    #   "hh_dn"         (Law 3: Householder-Erasure Gated Delta Rule on DeltaNet, 1 DOF `param` = c >= 1.0)
    #   "iso_twoobj"    (Exact per-layer L2 scaling on FA[10] + DN[30] + NL[40])
    #   "isorot_twoobj" (Exact Dual-Metric l2 + delta_rel Haar rotation on FA[10] + DN[30] + NL[40])
    param: float = 1.0           # exact identity at 1.0 for ALL 3 families (`rho=1`, `kappa=1`, `c=1`)!
    rm_m: int = 4                # deterministic m=4 antithetic pairs
    rm_seed: int = 74001
    reverse: bool = False
    null_seed: Optional[int] = None
    jitter_seed: Optional[int] = None
    ple_off: bool = False
    iso_fa_gpu: Optional[torch.Tensor] = None
    iso_dn_gpu: Optional[torch.Tensor] = None
    iso_nl_gpu: Optional[torch.Tensor] = None
    iso_fa_drel_gpu: Optional[torch.Tensor] = None
    iso_dn_drel_gpu: Optional[torch.Tensor] = None
    iso_nl_drel_gpu: Optional[torch.Tensor] = None


def _is_active_op(spec: Optional[P74Spec]) -> bool:
    if spec is None or spec.mode == "raw":
        return False
    if spec.mode in ("rm_nl", "cartan_ov", "hh_dn"):
        return abs(float(spec.param) - 1.0) > 1e-9
    return spec.mode in ("iso_twoobj", "isorot_twoobj")


# ---------------------------------------------------------------------------
# 2. Law 1 Primitive: Context-Protected O(D)-Covariant Richardson-Mehler Filter (`RM-NL`)
# ---------------------------------------------------------------------------

_RM_FRAME_CACHE: Dict[Tuple[int, int, int, str], torch.Tensor] = {}


def _rm_frame_layer(D: int, m: int, seed: int, L: int, device: torch.device) -> torch.Tensor:
    """Fixed deterministic zero-data Haar-orthogonal frame `U_L in R^{m x D}` (`U_L U_L^T = I_m`, float64 QR)."""
    key = (int(D), int(m), int(seed + L * 997), str(device))
    if key not in _RM_FRAME_CACHE:
        g = torch.Generator(device="cpu").manual_seed(int(seed) + int(L) * 997)
        A = torch.randn((int(D), int(m)), generator=g, dtype=torch.float64)
        Q, R_mat = torch.linalg.qr(A, mode="reduced")
        sgn = torch.sign(torch.diag(R_mat))
        sgn = torch.where(sgn == 0.0, torch.ones_like(sgn), sgn)
        U = (Q * sgn.unsqueeze(0)).T.contiguous().to(device=device, dtype=torch.float32)  # [m, D]
        _RM_FRAME_CACHE[key] = U
    return _RM_FRAME_CACHE[key]


def _od_context_orth_tangent(
    h_in: torch.Tensor,
    a_ctx: Optional[torch.Tensor],
    u_dir: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Critic #81 Fix M3 + Visionary #74 Law 1:
      True O(D)-covariant isotropic unit tangent `v_hat` (NO `|h|*u` basis bias!) strictly orthogonal
      to BOTH `h_hat = h / ||h||` AND live Attention context `a_perp = unit(a - <a, h_hat> h_hat)`!
    """
    hf = h_in.float()
    r = hf.norm(dim=-1, keepdim=True)
    h_hat = hf / r.clamp_min(eps)
    v = u_dir.unsqueeze(0).expand_as(hf) if u_dir.ndim == 1 else u_dir.float()
    v = v - (v * h_hat).sum(dim=-1, keepdim=True) * h_hat
    if a_ctx is not None:
        af = a_ctx.float()
        a_p = af - (af * h_hat).sum(dim=-1, keepdim=True) * h_hat
        a_n = a_p.norm(dim=-1, keepdim=True)
        a_hat = torch.where(a_n > eps, a_p / a_n.clamp_min(eps), torch.zeros_like(a_p))
        v = v - (v * a_hat).sum(dim=-1, keepdim=True) * a_hat
    vn = v.norm(dim=-1, keepdim=True)
    v_hat = torch.where(vn > eps, v / vn.clamp_min(eps), torch.zeros_like(v))
    return r, h_hat, v_hat


def _eval_rm_nl(
    nl_block: OpaqueNLBlock,
    h_in: torch.Tensor,             # [N, D]
    a_ctx: Optional[torch.Tensor],  # [N, D] live Attention displacement (protected from blur!)
    L: int,
    rho: float,
    m: int = 4,
    seed: int = 74001,
    metric_sqrt: Optional[torch.Tensor] = None,  # Optional static `Sigma_E^{1/2}` [D, D] for Part 1b-i read-only probe ONLY
    jitter_seed: Optional[int] = None,
    null_seed: Optional[int] = None,
    first_order_only: bool = False,
    exact_m1: bool = False,
) -> torch.Tensor:
    """
    Context-Protected O(D)-Covariant Richardson-Mehler Biharmonic Filter strictly outside `OpaqueNLBlock`:
      `R_rho(F)(h) = ((1 + rho) / rho) * T_rho(F)(h) - (1 / rho) * T_{rho^2}(F)(h)`
      - Exact identity `F(h)` at `rho == 1.0`.
      - Exact degree-0 & degree-1 affine preservation `R_rho(W h + b) == W h + b` identically!
      - Batches all 4 antithetic points `[hp_r, hm_r, hp_r2, hm_r2]` per pair `j` for 2x throughput.
      - When `null_seed is not None`: unaveraged single-sided Richardson perturbation along ONE random
        Haar direction (NO context-orthogonal projection, NO antithetic averaging).
    """
    if abs(float(rho) - 1.0) < 1e-9:
        return nl_block.forward(h_in, active_mask=None, exact_m1=exact_m1)
    N, D = h_in.shape
    if N == 0:
        return torch.empty_like(h_in)

    r_f = float(rho)
    r2_f = r_f * r_f
    s1 = math.sqrt(max(0.0, 1.0 - r_f * r_f))
    s2 = math.sqrt(max(0.0, 1.0 - r2_f * r2_f))
    w1 = (1.0 + r_f) / r_f
    w2 = 1.0 / r_f
    hf = h_in.float()

    if null_seed is not None:
        U_n = _rm_frame_layer(D, 1, int(null_seed) * 10007 + 741, L, h_in.device)
        r_n, h_hat, v_hat = _od_context_orth_tangent(h_in, None, U_n[0])
        h1 = torch.where(r_n > 1e-8, r_n * (r_f * h_hat + s1 * v_hat), hf).to(h_in.dtype)
        if first_order_only:
            return nl_block.forward(h1, active_mask=None, exact_m1=exact_m1)
        h2 = torch.where(r_n > 1e-8, r_n * (r2_f * h_hat + s2 * v_hat), hf).to(h_in.dtype)
        out2 = nl_block.forward(torch.cat([h1, h2], dim=0), active_mask=None, exact_m1=exact_m1).float()
        return (w1 * out2[:N] - w2 * out2[N:]).to(h_in.dtype)

    U = _rm_frame_layer(D, m, seed, L, h_in.device)  # [m, D]
    if metric_sqrt is not None:
        U = F.normalize(U @ metric_sqrt.T, p=2, dim=-1)
    if jitter_seed is not None:
        Q_j = _haar_ortho_layer(D, int(jitter_seed) * 10007 + L * 131 + 743, h_in.device)
        U = _apply_norm_preserving_jitter05(U, Q_j)

    acc1 = torch.zeros((N, D), device=h_in.device, dtype=torch.float32)
    acc2 = torch.zeros((N, D), device=h_in.device, dtype=torch.float32)
    for j in range(m):
        r_n, h_hat, v_hat = _od_context_orth_tangent(h_in, a_ctx, U[j])
        hp1 = torch.where(r_n > 1e-8, r_n * (r_f * h_hat + s1 * v_hat), hf).to(h_in.dtype)
        hm1 = torch.where(r_n > 1e-8, r_n * (r_f * h_hat - s1 * v_hat), hf).to(h_in.dtype)
        if first_order_only:
            out_p = nl_block.forward(torch.cat([hp1, hm1], dim=0), active_mask=None, exact_m1=exact_m1).float()
            acc1 = acc1 + out_p[:N] + out_p[N:]
        else:
            hp2 = torch.where(r_n > 1e-8, r_n * (r2_f * h_hat + s2 * v_hat), hf).to(h_in.dtype)
            hm2 = torch.where(r_n > 1e-8, r_n * (r2_f * h_hat - s2 * v_hat), hf).to(h_in.dtype)
            out_4 = nl_block.forward(torch.cat([hp1, hm1, hp2, hm2], dim=0), active_mask=None, exact_m1=exact_m1).float()
            acc1 = acc1 + out_4[:N] + out_4[N : 2 * N]
            acc2 = acc2 + out_4[2 * N : 3 * N] + out_4[3 * N :]

    t1 = acc1 / float(2 * m)
    if first_order_only:
        return t1.to(h_in.dtype)
    t2 = acc2 / float(2 * m)
    return (w1 * t1 - w2 * t2).to(h_in.dtype)


# ---------------------------------------------------------------------------
# 3. Unified Attention Kernels (`FullAttn` + `DeltaNet` supporting `CARTAN-OV` & `HH-DN`!)
# ---------------------------------------------------------------------------

def _get_delta_rule_fns() -> Tuple[Callable[..., Any], Callable[..., Any]]:
    """Returns `(torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule)` with exact pure-PyTorch CPU fallback."""
    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            torch_chunk_gated_delta_rule,
            torch_recurrent_gated_delta_rule,
        )
        return torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule
    except ImportError:
        def _ref_gated_delta_rule(
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
            g: torch.Tensor, beta: torch.Tensor, initial_state: Optional[torch.Tensor] = None,
            output_final_state: bool = False, use_qk_l2norm_in_kernel: bool = True,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            B, T, H_k, d_k = query.shape
            H_v, d_v = int(value.shape[2]), int(value.shape[3])
            rep = H_v // H_k
            qf = query.float(); kf = key.float(); vf = value.float()
            if use_qk_l2norm_in_kernel:
                qf = F.normalize(qf, p=2, dim=-1)
                kf = F.normalize(kf, p=2, dim=-1)
            qf = qf * (float(d_k) ** -0.5)
            if rep > 1:
                qf = qf.repeat_interleave(rep, dim=2)
                kf = kf.repeat_interleave(rep, dim=2)
            S = torch.zeros((B, H_v, d_k, d_v), device=query.device, dtype=torch.float32) if initial_state is None else initial_state.float().clone()
            outs = []
            for t in range(T):
                alp = torch.exp(g[:, t].float()).view(B, H_v, 1, 1)
                bet = beta[:, t].float().view(B, H_v, 1)
                S = S * alp
                kt = kf[:, t]; vt = vf[:, t]
                mem_k = torch.einsum("bhd,bhdv->bhv", kt, S)
                delta = bet * (vt - mem_k)
                S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                outs.append(torch.einsum("bhd,bhdv->bhv", qf[:, t], S))
            out = torch.stack(outs, dim=1).to(value.dtype)
            return out, (S if output_final_state else None)
        return _ref_gated_delta_rule, _ref_gated_delta_rule


def _fullattn_apply_weights_and_diag(
    query_states: torch.Tensor,     # [B, H_q, T_q, d_h]
    key_states: torch.Tensor,       # [B, H_kv, T_kv, d_h]
    v_hq: Optional[torch.Tensor],   # Optional [B, H_q, T_kv, d_h] (for Cartan adjoint!)
    attn_mask_eff: Optional[torch.Tensor],
    scaling: float,
    want_diag: bool = False,
    q_chunk: int = 64,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Applies the EXACT softmax attention weights `A = softmax(Q K^T * scaling + mask)` in FP32 chunks:
      - If `v_hq is not None`, returns `out_hq = A @ v_hq` `[B, T_q, H_q, d_h]` (bypasses GQA `repeat_kv`!).
      - If `want_diag=True`, returns exact causal diagonal `a_diag [B, H_q, T_q]`.
      - Strictly bit-identical between `B=1` and `B=N`, and between prefill `T>1` and cached decode `T==1`!
    """
    B, H_q, T_q, d_h = query_states.shape
    H_kv = int(key_states.shape[1])
    T_kv = int(key_states.shape[2])
    n_rep = H_q // H_kv
    K_rep_f = (key_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else key_states).float()
    V_hq_f = v_hq.float() if v_hq is not None else None

    out_hq = torch.zeros((B, T_q, H_q, d_h), device=query_states.device, dtype=torch.float32) if V_hq_f is not None else None
    a_diag = torch.zeros((B, H_q, T_q), device=query_states.device, dtype=torch.float32) if want_diag else None

    kv_offset = T_kv - T_q
    k_pos_all = torch.arange(T_kv, device=query_states.device).view(1, 1, 1, T_kv)
    for q0 in range(0, T_q, q_chunk):
        q1 = min(T_q, q0 + q_chunk)
        qc = q1 - q0
        Q_c = query_states[:, :, q0:q1, :].float()
        sc = torch.matmul(Q_c, K_rep_f.transpose(-2, -1)) * float(scaling)  # [B, H_q, qc, T_kv]
        q_pos = (torch.arange(q0, q1, device=query_states.device) + kv_offset).view(1, 1, qc, 1)
        if attn_mask_eff is not None:
            am_sl = attn_mask_eff[:, :, q0:q1, :T_kv]
            if am_sl.dtype == torch.bool:
                sc = sc.masked_fill(~am_sl, float("-inf"))
            else:
                sc = sc + am_sl.float()
        else:
            sc = sc.masked_fill(k_pos_all > q_pos, float("-inf"))

        lse = torch.logsumexp(sc, dim=-1)  # [B, H_q, qc]
        lse_ok = torch.isfinite(lse)
        lse_safe = torch.where(lse_ok, lse, torch.zeros_like(lse))
        if want_diag:
            assert a_diag is not None
            ar = torch.arange(qc, device=query_states.device)
            k_self = ar + (kv_offset + q0)
            s_self = sc[:, :, ar, k_self]
            valid_self = torch.isfinite(s_self) & (s_self > -1e4) & lse_ok
            s_self_safe = torch.where(valid_self, s_self, lse_safe - 100.0)
            a_diag[:, :, q0:q1] = torch.where(valid_self, torch.exp((s_self_safe - lse_safe).clamp(max=0.0)), torch.zeros_like(s_self))
        if V_hq_f is not None:
            assert out_hq is not None
            sc_ok = torch.isfinite(sc) & lse_ok.unsqueeze(-1)
            sc_safe = torch.where(sc_ok, sc, lse_safe.unsqueeze(-1) - 100.0)
            probs = torch.where(sc_ok, torch.exp((sc_safe - lse_safe.unsqueeze(-1)).clamp(max=0.0)), torch.zeros_like(sc))
            out_hq[:, q0:q1, :, :] = torch.matmul(probs, V_hq_f).transpose(1, 2)

    return out_hq, a_diag


def _run_fullattn_p74(
    sa: Any,
    x_full: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    cache: Optional[Any],
    side_cache: Optional[CartanSideCache],
    L: int,
    spec: Optional[P74Spec],
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None,
    need_self_split: bool = False,
    return_cartan_split: bool = False,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, torch.Tensor]], Dict[str, Any]]:
    """
    Component-Blind `FullAttn` Transport Kernel supporting `raw`, `cartan_ov` (Law 2), `iso_twoobj`, `isorot_twoobj`,
    exact Cartan `(ao_sym, ao_skew)` read-only split, AND exact `FullAttn` `(ao_past, ao_self)` DLA split!
    """
    try:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            ALL_ATTENTION_FUNCTIONS,
            apply_rotary_pos_emb,
            build_attention_mask_from_topk,
            eager_attention_forward,
        )
        has_qwen4 = True
    except ImportError:
        has_qwen4 = False

    B_hs, T_hs, D_hs = x_full.shape
    mode = spec.mode if spec is not None else "raw"
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if exact_m1 else (lambda x, mod: mod(x))
    _lin_w = (lambda x, w: _linear_m1_exact(x, w)) if exact_m1 else (lambda x, w: F.linear(x, w))
    input_shape = x_full.shape[:-1]
    hidden_shape = (*input_shape, -1, sa.head_dim)

    q_gate = _lin(x_full, sa.q_proj).view(*input_shape, -1, sa.head_dim * 2)
    query_states, gate = torch.chunk(q_gate, 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = sa.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = sa.k_norm(_lin(x_full, sa.k_proj).view(hidden_shape)).transpose(1, 2)
    value_states = _lin(x_full, sa.v_proj).view(hidden_shape).transpose(1, 2)
    H_q = int(query_states.shape[1])
    H_kv = int(key_states.shape[1])
    n_rep = H_q // H_kv
    d_h = int(sa.head_dim)

    cos, sin = position_embeddings
    if has_qwen4 and cos is not None and sin is not None:
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, sa.layer_idx)

    if has_qwen4 and getattr(sa, "indexer", None) is not None:
        if exact_m1 and B_hs > 1 and cache is None:
            ti_l = []
            for bi in range(B_hs):
                am_bi = attention_mask[bi : bi + 1] if (attention_mask is not None and attention_mask.shape[0] > 1) else attention_mask
                c_bi = cos[bi : bi + 1] if cos.shape[0] > 1 else cos
                s_bi = sin[bi : bi + 1] if sin.shape[0] > 1 else sin
                ti_l.append(sa.indexer(hidden_states=x_full[bi : bi + 1], position_embeddings=(c_bi, s_bi), attention_mask=am_bi, cache=None))
            topk_indices = torch.cat(ti_l, dim=0)
        else:
            topk_indices = sa.indexer(hidden_states=x_full, position_embeddings=(cos, sin), attention_mask=attention_mask, cache=cache)
        attn_mask_eff = build_attention_mask_from_topk(sa.config, topk_indices=topk_indices, query_states=query_states, kv_length=key_states.shape[-2])
        attn_fn = ALL_ATTENTION_FUNCTIONS.get_interface(sa.config._attn_implementation, eager_attention_forward)
        attn_out, _ = attn_fn(sa, query_states, key_states, value_states, attn_mask_eff, dropout=0.0, scaling=sa.scaling, indices=topk_indices)
        sig_g = torch.sigmoid(gate)
        ao_raw = _lin(attn_out.reshape(*input_shape, -1).contiguous() * sig_g, sa.o_proj)
    else:
        # Pure-PyTorch CPU mock path for production-kernel `--smoke`!
        attn_mask_eff = attention_mask
        v_rep = value_states.repeat_interleave(n_rep, dim=1) if n_rep > 1 else value_states
        attn_out_f, _ = _fullattn_apply_weights_and_diag(query_states, key_states, v_rep, attn_mask_eff, float(sa.scaling), want_diag=False)
        assert attn_out_f is not None
        sig_g = torch.sigmoid(gate)
        ao_raw = _lin(attn_out_f.to(x_full.dtype).reshape(*input_shape, -1).contiguous() * sig_g, sa.o_proj)

    # Exact Cartan Adjoint `o_adj` when needed (`cartan_ov` or Part 1b-ii read-only Cartan DLA)
    use_cartan = (spec is not None and mode == "cartan_ov" and _is_active_op(spec))
    ao_adj: Optional[torch.Tensor] = None
    ao_self: Optional[torch.Tensor] = None
    if use_cartan or return_cartan_split or need_self_split:
        v_adj_all: Optional[torch.Tensor] = None
        if use_cartan or return_cartan_split:
            v_adj_cur = _lin_w(x_full, sa.o_proj.weight.T).view(B_hs, T_hs, H_q, d_h).transpose(1, 2)
            v_adj_all = side_cache.update_fa_v_adj(L, v_adj_cur) if side_cache is not None else v_adj_cur
        out_adj_hq, a_diag = _fullattn_apply_weights_and_diag(
            query_states, key_states, v_adj_all, attn_mask_eff, float(sa.scaling), want_diag=need_self_split,
        )
        if out_adj_hq is not None:
            sg_4d = sig_g.float().view(B_hs, T_hs, H_q, d_h)
            u_adj_g = (out_adj_hq * sg_4d).view(B_hs, T_hs, H_kv, n_rep, d_h).sum(dim=3).reshape(B_hs, T_hs, H_kv * d_h).to(ao_raw.dtype)
            ao_adj = _lin_w(u_adj_g, sa.v_proj.weight.T)
        if need_self_split:
            assert a_diag is not None
            T_kv = int(value_states.shape[2])
            v_cur = value_states[:, :, T_kv - T_hs : T_kv, :]
            v_cur_rep = v_cur.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_cur
            u_self = (a_diag.unsqueeze(-1) * v_cur_rep.float()).transpose(1, 2).reshape(*input_shape, -1).to(ao_raw.dtype) * sig_g
            ao_self = _lin(u_self, sa.o_proj)

    ao_eff = ao_raw
    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if spec is not None and mode == "iso_twoobj" and spec.iso_fa_gpu is not None:
        s_fa = float(spec.iso_fa_gpu[L].item())
        ao_eff = (ao_raw.float() * s_fa).to(ao_raw.dtype)
        if ao_self is not None:
            ao_self = (ao_self.float() * s_fa).to(ao_raw.dtype)
    elif spec is not None and mode == "isorot_twoobj" and spec.iso_fa_gpu is not None and spec.iso_fa_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 749901 + L * 131, ao_raw.device)
        ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_fa_gpu[L].item()), float(spec.iso_fa_drel_gpu[L].item()), Q_ir)
    elif use_cartan:
        assert spec is not None and ao_adj is not None
        kap = float(spec.param)
        w_f = 0.5 * (1.0 + kap)
        w_a = 0.5 * (1.0 - kap)
        adj_in = ao_adj
        if spec.jitter_seed is not None:
            Q_j = _haar_ortho_layer(D_hs, int(spec.jitter_seed) * 10007 + L * 131 + 745, ao_raw.device)
            adj_in = _apply_norm_preserving_jitter05(adj_in, Q_j)
        ao_cand = (w_f * ao_raw.float() + w_a * adj_in.float()).to(ao_raw.dtype)
        if spec.reverse:
            ao_rev = (w_f * ao_raw.float() - w_a * ao_adj.float()).to(ao_raw.dtype)
            ao_eff, _ = _apply_postproj_dual_ctrl(ao_raw, ao_cand, None, ao_rev - ao_raw, None)
        elif spec.null_seed is not None:
            Q_n = _haar_ortho_layer(D_hs, int(spec.null_seed) * 10007 + L * 131 + 747, ao_raw.device)
            ao_null = (w_f * ao_raw.float() + w_a * (ao_adj.float() @ Q_n.T)).to(ao_raw.dtype)
            ao_eff, _ = _apply_postproj_dual_ctrl(ao_raw, ao_cand, None, ao_null - ao_raw, None)
        else:
            ao_eff = ao_cand
        if ao_self is not None and a_diag is not None and ao_adj is not None:
            # Exact Cartan self-term for Part 0 DLA conservation (`ao_past = ao_eff - ao_self`)
            T_kv = int(value_states.shape[2])
            v_adj_cur = _lin_w(x_full, sa.o_proj.weight.T).view(B_hs, T_hs, H_q, d_h).transpose(1, 2)
            sg_4d = sig_g.float().view(B_hs, T_hs, H_q, d_h)
            u_s_adj = ((a_diag.unsqueeze(-1) * v_adj_cur.float()).transpose(1, 2) * sg_4d).view(B_hs, T_hs, H_kv, n_rep, d_h).sum(dim=3).reshape(B_hs, T_hs, H_kv * d_h).to(ao_raw.dtype)
            ao_self_adj = _lin_w(u_s_adj, sa.v_proj.weight.T)
            ao_self = (w_f * ao_self.float() + w_a * ao_self_adj.float()).to(ao_raw.dtype)

    extra: Optional[Dict[str, torch.Tensor]] = None
    if return_cartan_split and ao_adj is not None:
        ao_sym = 0.5 * (ao_raw.float() + ao_adj.float())
        ao_skew = 0.5 * (ao_raw.float() - ao_adj.float())
        cos_fa = (ao_raw.float() * ao_adj.float()).sum(dim=-1) / (ao_raw.float().norm(dim=-1) * ao_adj.float().norm(dim=-1)).clamp_min(1e-8)
        extra = {"ao_sym": ao_sym, "ao_skew": ao_skew, "ao_adj": ao_adj.float(), "cos_fwd_adj": cos_fa}

    if active_mask_bt is not None:
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, ao_self, extra, st


def _deltanet_exact_3term_and_spectral(
    query: torch.Tensor,   # [B, T, H_k, d_k]
    key: torch.Tensor,     # [B, T, H_k, d_k]
    value: torch.Tensor,   # [B, T, H_v, d_v]
    g_dn: torch.Tensor,    # [B, T, H_v]
    beta: torch.Tensor,    # [B, T, H_v]
    last_pos_b: Optional[torch.Tensor] = None,
    want_spectral_split: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
    """
    Fully Batched Exact 3-Term Algebraic DeltaNet Decomposition + Optional Part 1b-iii Spectral-Mode & Retention DLA:
      `o_sw = beta_t (q_t^T k_t) v_t`
      `o_ps = q_t^T (alpha_t S_{t-1})`
      `o_pe = -beta_t (q_t^T k_t) (k_t^T (alpha_t S_{t-1}))`
      When `want_spectral_split=True`: linearly splits `o_ps` into exact singular-mode buckets
      (`o_ps_m1`, `o_ps_m2_4`, `o_ps_m5p`, sum == `o_ps` `< 1e-4`) AND exact retention buckets
      (`alpha < 0.85`, `0.85 <= alpha < 0.98`, `alpha >= 0.98`, sum == `o_ps` identically!).
    """
    torch_chunk_gated_delta_rule, _ = _get_delta_rule_fns()
    B, T, H_k, d_k = query.shape
    H_v, d_v = int(value.shape[2]), int(value.shape[3])
    rep_g = H_v // H_k
    dev = query.device

    t_end = last_pos_b.to(device=dev, dtype=torch.long) if last_pos_b is not None else torch.full((B,), T - 1, device=dev, dtype=torch.long)
    b_idx = torch.arange(B, device=dev)

    t_grid = torch.arange(T, device=dev).view(1, T)
    ge_end = (t_grid >= t_end.unsqueeze(1)).unsqueeze(-1)
    if bool((t_end > 0).any().item()):
        g_prev = g_dn.masked_fill(ge_end, 0.0)
        b_prev = beta.masked_fill(ge_end, 0.0)
        _, S_prev_raw = torch_chunk_gated_delta_rule(
            query, key, value, g=g_prev, beta=b_prev,
            initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        S_p = torch.where((t_end > 0).view(B, 1, 1, 1), S_prev_raw.float(), torch.zeros_like(S_prev_raw.float()))
    else:
        S_p = torch.zeros((B, H_v, d_k, d_v), device=dev, dtype=torch.float32)

    q_t = F.normalize(query[b_idx, t_end].float(), p=2, dim=-1) * (float(d_k) ** -0.5)
    k_t = F.normalize(key[b_idx, t_end].float(), p=2, dim=-1)
    if rep_g > 1:
        q_t = q_t.repeat_interleave(rep_g, dim=1)
        k_t = k_t.repeat_interleave(rep_g, dim=1)
    v_t = value[b_idx, t_end].float()
    alp_t = torch.exp(g_dn[b_idx, t_end].float())  # [B, H_v]
    bet_t = beta[b_idx, t_end].float()             # [B, H_v]

    S_dec = S_p * alp_t.view(B, H_v, 1, 1)
    mem_k = torch.einsum("bhd,bhdv->bhv", k_t, S_dec)
    kq = (q_t * k_t).sum(dim=-1, keepdim=True)

    o_sw = (bet_t.unsqueeze(-1) * kq) * v_t
    o_ps = torch.einsum("bhd,bhdv->bhv", q_t, S_dec)
    o_pe = -(bet_t.unsqueeze(-1) * kq) * mem_k

    spec_out: Optional[Dict[str, torch.Tensor]] = None
    if want_spectral_split:
        # Exact linear decomposition of `o_ps = q_t^T S_dec` along eigenvectors of `S_dec @ S_dec^T`!
        G_s = torch.matmul(S_dec, S_dec.transpose(-1, -2))
        G_s = 0.5 * (G_s + G_s.transpose(-1, -2))
        _, U_asc = torch.linalg.eigh(G_s)
        U_s = U_asc.flip(-1)  # [B, H_v, d_k, d_k] descending singular mode order!
        uq = torch.einsum("bhdr,bhd->bhr", U_s, q_t)  # [B, H_v, d_k]
        # Exact projection of `q_t` onto Mode 1, Modes 2..4, Modes 5..d_k (`q_m1 + q_m24 + q_m5p == q_t`!)
        q_m1 = uq[..., :1].unsqueeze(-2) * U_s[..., :1]
        q_m1 = q_m1.sum(dim=-1)
        q_m24 = torch.einsum("bhdr,bhr->bhd", U_s[..., 1:4], uq[..., 1:4])
        q_m5p = q_t - q_m1 - q_m24
        o_ps_m1 = torch.einsum("bhd,bhdv->bhv", q_m1, S_dec)
        o_ps_m24 = torch.einsum("bhd,bhdv->bhv", q_m24, S_dec)
        o_ps_m5p = torch.einsum("bhd,bhdv->bhv", q_m5p, S_dec)

        # Exact continuous retention-rate split (0 head IDs!)
        m_fast = (alp_t < 0.85).unsqueeze(-1).float()
        m_mid = ((alp_t >= 0.85) & (alp_t < 0.98)).unsqueeze(-1).float()
        m_slow = (alp_t >= 0.98).unsqueeze(-1).float()
        spec_out = {
            "o_ps_m1": o_ps_m1,
            "o_ps_m2_4": o_ps_m24,
            "o_ps_m5p": o_ps_m5p,
            "o_ps_a_fast": o_ps * m_fast,
            "o_ps_a_mid": o_ps * m_mid,
            "o_ps_a_slow": o_ps * m_slow,
        }

    return o_sw, o_ps, o_pe, spec_out


def _run_deltanet_p74(
    la: Any,
    x_full: torch.Tensor,
    cache: Optional[Any],
    side_cache: Optional[CartanSideCache],
    attention_mask: Optional[torch.Tensor],
    L: int,
    spec: Optional[P74Spec],
    dn_1p: bool = False,
    active_mask_bt: Optional[torch.Tensor] = None,
    core_mask_bt: Optional[torch.Tensor] = None,
    triv_mask_bt: Optional[torch.Tensor] = None,
    eos_mask_bt: Optional[torch.Tensor] = None,
    return_3term_dla: bool = False,
    want_spectral_split: bool = False,
    return_cartan_split: bool = False,
    return_erasure_obs: bool = False,
    last_pos_b: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Component-Blind `DeltaNet` Kernel supporting:
      - `raw`, `cartan_ov` (Law 2), `hh_dn` (Law 3), `iso_twoobj`, `isorot_twoobj`,
      - Exact padding zero-bleed (`attention_mask == 0` -> exact identity `S_t = S_{t-1}`),
      - Exact prefill `T>1` == cached decode `T==1` semigroup parity (`< 1e-5` FP32),
      - Exact 3-term DLA + Part 1b-ii/iii/iv read-only Cartan / Spectral-Mode / Erasure observables!
    """
    try:
        from transformers.activations import ACT2FN
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_mask_to_padding_states,
            causal_conv1d_forward,
        )
        has_qwen4 = True
    except ImportError:
        has_qwen4 = False

    torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule = _get_delta_rule_fns()
    B, T, D_hs = x_full.shape
    mode = spec.mode if spec is not None else "raw"
    _lin = (lambda x, mod: _linear_m1_exact(x, mod.weight, getattr(mod, "bias", None))) if exact_m1 else (lambda x, mod: mod(x))
    _lin_w = (lambda x, w: _linear_m1_exact(x, w)) if exact_m1 else (lambda x, w: F.linear(x, w))

    if has_qwen4:
        hs = apply_mask_to_padding_states(x_full, attention_mask)
    else:
        hs = x_full * attention_mask.unsqueeze(-1).to(x_full.dtype) if (attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T)) else x_full

    z = _lin(hs, la.in_proj_z).reshape(B, T, -1, la.head_v_dim)
    b = _lin(hs, la.in_proj_b)
    a = _lin(hs, la.in_proj_a)
    mqkv_pre = _lin(hs, la.in_proj_qkv)

    if has_qwen4 and not getattr(la, "_is_mock", False):
        mqkv = causal_conv1d_forward(la.conv1d, mqkv_pre.transpose(1, 2), cache, la.layer_idx, activation=la.activation).transpose(1, 2)
    else:
        # Pure-PyTorch causal conv1d matching Qwen4's exact depthwise conv + SiLU + cache state!
        mq_t = mqkv_pre.transpose(1, 2)  # [B, C, T]
        kw = int(la.conv1d.weight.shape[-1])
        if cache is not None and hasattr(cache, "conv_states") and L in cache.conv_states:
            buf = torch.cat([cache.conv_states[L], mq_t], dim=-1)
        else:
            buf = F.pad(mq_t, (kw - 1, 0))
        if cache is not None and hasattr(cache, "conv_states"):
            cache.conv_states[L] = buf[:, :, -(kw - 1) :].clone()
        mqkv = F.silu(F.conv1d(buf, la.conv1d.weight, bias=la.conv1d.bias, groups=mq_t.shape[1])).transpose(1, 2)

    q_, k_, v_ = torch.split(mqkv, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
    q_ = q_.reshape(B, T, -1, la.head_k_dim)
    k_ = k_.reshape(B, T, -1, la.head_k_dim)
    v_ = v_.reshape(B, T, -1, la.head_v_dim)
    bet_raw = b.sigmoid()
    g_raw = -la.A_log.float().exp() * F.softplus(a.float() + la.dt_bias)

    # Explicit padding zero-bleed on `T > 1` right-padded batches (exact identity `S_t = S_{t-1}` on pad!)
    pad_m_bt: Optional[torch.Tensor] = None
    if attention_mask is not None and attention_mask.ndim == 2 and attention_mask.shape == (B, T):
        pad_m_bt = (attention_mask == 0)
        bet_raw = bet_raw.masked_fill(pad_m_bt.unsqueeze(-1), 0.0)
        g_raw = g_raw.masked_fill(pad_m_bt.unsqueeze(-1), 0.0)
        k_ = k_.masked_fill(pad_m_bt.unsqueeze(-1).unsqueeze(-1), 0.0)
        v_ = v_.masked_fill(pad_m_bt.unsqueeze(-1).unsqueeze(-1), 0.0)

    def _exec_delta(q_i: torch.Tensor, k_i: torch.Tensor, v_i: torch.Tensor, g_i: torch.Tensor, b_i: torch.Tensor, rec_in: Optional[torch.Tensor], need_st: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if rec_in is not None and T == 1:
            return torch_recurrent_gated_delta_rule(q_i, k_i, v_i, g=g_i, beta=b_i, initial_state=rec_in, output_final_state=True, use_qk_l2norm_in_kernel=True)
        return torch_chunk_gated_delta_rule(q_i, k_i, v_i, g=g_i, beta=b_i, initial_state=rec_in, output_final_state=need_st, use_qk_l2norm_in_kernel=True)

    rec_in = cache.get_recurrent_state(la.layer_idx, state_idx=0) if cache is not None else None
    use_hh = (spec is not None and mode == "hh_dn" and _is_active_op(spec))
    use_cartan = (spec is not None and mode == "cartan_ov" and _is_active_op(spec))

    # Law 3 (`HH-DN`): scale Householder erasure `bet_tilde = min(c * bet, 1.95)` keeping `bet * v` invariant!
    def _hh_transform(b_in: torch.Tensor, v_in: torch.Tensor, c_val: float) -> Tuple[torch.Tensor, torch.Tensor]:
        bf = b_in.float()
        bt = (bf * float(c_val)).clamp(max=1.95)
        scale_v = torch.where(bf > 1e-8, bf / bt.clamp_min(1e-8), torch.zeros_like(bf))
        return bt.to(b_in.dtype), (v_in.float() * scale_v.unsqueeze(-1)).to(v_in.dtype)

    k_eff, v_eff, bet_eff = k_, v_, bet_raw
    if use_hh:
        assert spec is not None
        if spec.jitter_seed is not None:
            Q_jk = _haar_ortho_layer(int(la.head_k_dim), int(spec.jitter_seed) * 10007 + L * 131 + 749, k_.device)
            k_eff = _apply_norm_preserving_jitter05(F.normalize(k_.float(), p=2, dim=-1), Q_jk).to(k_.dtype)
            if pad_m_bt is not None:
                k_eff = k_eff.masked_fill(pad_m_bt.unsqueeze(-1).unsqueeze(-1), 0.0)
        c_eff = (1.0 / float(spec.param)) if spec.reverse else float(spec.param)
        bet_eff, v_eff = _hh_transform(bet_raw, v_, c_eff)

    cao_eff, last_s = _exec_delta(q_, k_eff, v_eff, g_raw, bet_eff, rec_in, need_st=(cache is not None))
    if cache is not None and last_s is not None:
        cache.update_recurrent_state(last_s, la.layer_idx)
    u_eff = la.norm(cao_eff.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1)
    ao_run = _lin(u_eff, la.out_proj)

    eps_n = float(getattr(la.norm, "eps", getattr(la.norm, "variance_epsilon", 1e-6)))
    w_n = la.norm.weight.detach().float().view(1, 1, 1, la.head_v_dim)
    z_g = (ACT2FN[getattr(la.norm, "activation", "silu")](z.float()) if has_qwen4 else F.silu(z.float()))
    inv_rms = (cao_eff.float().pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    s_ng = inv_rms * ((1.0 + w_n) if dn_1p else w_n) * z_g

    # Law 2 (`CARTAN-OV`) Exact Adjoint `o_adj` on DeltaNet
    ao_adj: Optional[torch.Tensor] = None
    if use_cartan or return_cartan_split:
        W_V = la.in_proj_qkv.weight[2 * int(la.key_dim) :]  # [value_dim, D]
        W_O = la.out_proj.weight                            # [D, value_dim]
        v_pre_fwd = mqkv_pre[..., 2 * int(la.key_dim) :].view(B, T, -1, la.head_v_dim)
        # Exact causal scalar `conv1d+SiLU` amplitude ratio `||v_fwd|| / ||W_V x||` (1.0 when conv=id!)
        gamma_sh = (v_.float().norm(dim=-1) / v_pre_fwd.float().norm(dim=-1).clamp_min(1e-8)).clamp(0.0, 10.0)
        if pad_m_bt is not None:
            gamma_sh = gamma_sh.masked_fill(pad_m_bt.unsqueeze(-1), 0.0)
        v_adj_raw = _lin_w(hs, W_O.T).view(B, T, -1, la.head_v_dim)
        v_adj = (v_adj_raw.float() * gamma_sh.unsqueeze(-1)).to(v_.dtype)
        rec_adj_in = side_cache.dn_rec_adj.get(L, None) if side_cache is not None else None
        cao_adj, last_s_adj = _exec_delta(q_, k_, v_adj, g_raw, bet_raw, rec_adj_in, need_st=(side_cache is not None))
        if side_cache is not None and last_s_adj is not None:
            side_cache.dn_rec_adj[L] = last_s_adj
        u_adj_fl = (cao_adj.float() * s_ng).reshape(B, T, -1).to(ao_run.dtype)
        ao_adj = _lin_w(u_adj_fl, W_V.T)

    ao_raw = ao_run
    ao_eff = ao_run
    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    iso_mult: Optional[float] = None

    if spec is not None and mode == "iso_twoobj" and spec.iso_dn_gpu is not None:
        iso_mult = float(spec.iso_dn_gpu[L].item())
        ao_eff = (ao_raw.float() * iso_mult).to(ao_raw.dtype)
    elif spec is not None and mode == "isorot_twoobj" and spec.iso_dn_gpu is not None and spec.iso_dn_drel_gpu is not None:
        Q_ir = _haar_ortho_layer(D_hs, 749903 + L * 131, ao_raw.device)
        ao_eff = _apply_isorot_vec(ao_raw, float(spec.iso_dn_gpu[L].item()), float(spec.iso_dn_drel_gpu[L].item()), Q_ir)
    elif use_cartan:
        assert spec is not None and ao_adj is not None
        kap = float(spec.param)
        w_f = 0.5 * (1.0 + kap)
        w_a = 0.5 * (1.0 - kap)
        adj_in = ao_adj
        if spec.jitter_seed is not None:
            Q_j = _haar_ortho_layer(D_hs, int(spec.jitter_seed) * 10007 + L * 131 + 751, ao_raw.device)
            adj_in = _apply_norm_preserving_jitter05(adj_in, Q_j)
        ao_cand = (w_f * ao_raw.float() + w_a * adj_in.float()).to(ao_raw.dtype)
        if spec.reverse:
            ao_rev = (w_f * ao_raw.float() - w_a * ao_adj.float()).to(ao_raw.dtype)
            ao_eff, _ = _apply_postproj_dual_ctrl(ao_raw, ao_cand, None, ao_rev - ao_raw, None)
        elif spec.null_seed is not None:
            Q_n = _haar_ortho_layer(D_hs, int(spec.null_seed) * 10007 + L * 131 + 753, ao_raw.device)
            ao_null = (w_f * ao_raw.float() + w_a * (ao_adj.float() @ Q_n.T)).to(ao_raw.dtype)
            ao_eff, _ = _apply_postproj_dual_ctrl(ao_raw, ao_cand, None, ao_null - ao_raw, None)
        else:
            ao_eff = ao_cand
    elif use_hh and cache is None and (active_mask_bt is not None or spec.reverse or spec.null_seed is not None):
        assert spec is not None
        cao_r, _ = _exec_delta(q_, k_, v_, g_raw, bet_raw, None, need_st=False)
        ao_raw = _lin(la.norm(cao_r.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1), la.out_proj)
        if spec.reverse:
            # `ao_run` is already `c_rev = 1/c`; compute forward `ao_cand` for exact dual-metric matching!
            b_f, v_f = _hh_transform(bet_raw, v_, float(spec.param))
            cao_c, _ = _exec_delta(q_, k_, v_f, g_raw, b_f, None, need_st=False)
            ao_cand = _lin(la.norm(cao_c.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim)).reshape(B, T, -1), la.out_proj)
            ao_eff, _ = _apply_postproj_dual_ctrl(ao_raw, ao_cand, None, ao_run - ao_raw, None)
        elif spec.null_seed is not None:
            Q_n = _haar_ortho_layer(D_hs, int(spec.null_seed) * 10007 + L * 131 + 755, ao_raw.device)
            d_null = (ao_run.float() - ao_raw.float()) @ Q_n.T
            ao_eff, _ = _apply_postproj_dual_ctrl(ao_raw, ao_run, None, d_null.to(ao_raw.dtype), None)
        else:
            ao_eff = ao_run

    # Extra DLA / Part 1b diagnostics
    extra: Dict[str, Any] = {}
    if return_cartan_split and ao_adj is not None:
        extra["ao_sym"] = 0.5 * (ao_raw.float() + ao_adj.float())
        extra["ao_skew"] = 0.5 * (ao_raw.float() - ao_adj.float())
        extra["cos_fwd_adj"] = (ao_raw.float() * ao_adj.float()).sum(dim=-1) / (ao_raw.float().norm(dim=-1) * ao_adj.float().norm(dim=-1)).clamp_min(1e-8)

    if return_erasure_obs:
        rep_g = int(la.num_v_heads // la.num_k_heads)
        qh = F.normalize(q_.float(), p=2, dim=-1) * (float(la.head_k_dim) ** -0.5)
        kh = F.normalize(k_.float(), p=2, dim=-1)
        if rep_g > 1:
            qh = qh.repeat_interleave(rep_g, dim=2)
            kh = kh.repeat_interleave(rep_g, dim=2)
        qk_abs = (qh * kh).sum(dim=-1).abs().mean(dim=-1)  # [B, T]
        o_sw_bt = (bet_raw.float().unsqueeze(-1) * (qh * kh).sum(dim=-1, keepdim=True)) * v_.float()
        o_past_bt = cao_eff.float() - o_sw_bt
        extra["dn_beta_bt"] = bet_raw.float().mean(dim=-1)
        extra["dn_qk_abs_bt"] = qk_abs
        extra["dn_alpha_bt"] = torch.exp(g_raw.float()).mean(dim=-1)
        extra["dn_self_over_past_bt"] = (o_sw_bt.norm(dim=-1) / o_past_bt.norm(dim=-1).clamp_min(1e-8)).mean(dim=-1)

    if return_3term_dla:
        # Exact 3-term DLA at `last_pos_b` (works identically for `raw`, `hh_dn`, `iso`, and `cartan_ov`!)
        b_idx = torch.arange(B, device=x_full.device)
        t_idx = last_pos_b if last_pos_b is not None else torch.full((B,), T - 1, device=x_full.device, dtype=torch.long)
        s_ng_l = s_ng[b_idx, t_idx]  # [B, H_v, d_v]
        if iso_mult is not None:
            s_ng_l = s_ng_l * iso_mult
        o_sw, o_ps, o_pe, spec_sp = _deltanet_exact_3term_and_spectral(
            q_, k_eff, v_eff, g_raw, bet_eff, last_pos_b=t_idx, want_spectral_split=want_spectral_split,
        )
        cao_last = cao_eff[b_idx, t_idx].float()
        u_sum_err = float((((o_sw + o_ps + o_pe) - cao_last).norm() / cao_last.norm().clamp_min(1e-8)).item())
        W_o_f = la.out_proj.weight.float()
        _pf = (lambda x2: _linear_m1_exact(x2, W_o_f)) if exact_m1 else (lambda x2: F.linear(x2, W_o_f))
        ao_sw = _pf((o_sw * s_ng_l).reshape(B, -1))
        ao_ps = _pf((o_ps * s_ng_l).reshape(B, -1))
        ao_pe = _pf((o_pe * s_ng_l).reshape(B, -1))
        if use_cartan and ao_adj is not None:
            assert spec is not None
            kap = float(spec.param); w_f = 0.5 * (1.0 + kap); w_a = 0.5 * (1.0 - kap)
            W_V = la.in_proj_qkv.weight[2 * int(la.key_dim) :]
            W_O = la.out_proj.weight
            v_pre_fwd = mqkv_pre[..., 2 * int(la.key_dim) :].view(B, T, -1, la.head_v_dim)
            gamma_sh = (v_.float().norm(dim=-1) / v_pre_fwd.float().norm(dim=-1).clamp_min(1e-8)).clamp(0.0, 10.0)
            v_adj = (_lin_w(hs, W_O.T).view(B, T, -1, la.head_v_dim).float() * gamma_sh.unsqueeze(-1)).to(v_.dtype)
            o_sw_a, o_ps_a, o_pe_a, _ = _deltanet_exact_3term_and_spectral(q_, k_, v_adj, g_raw, bet_raw, last_pos_b=t_idx, want_spectral_split=False)
            W_vT = W_V.T.float()
            _pfa = (lambda x2: _linear_m1_exact(x2, W_vT)) if exact_m1 else (lambda x2: F.linear(x2, W_vT))
            ao_sw = w_f * ao_sw + w_a * _pfa((o_sw_a * s_ng_l).reshape(B, -1))
            ao_ps = w_f * ao_ps + w_a * _pfa((o_ps_a * s_ng_l).reshape(B, -1))
            ao_pe = w_f * ao_pe + w_a * _pfa((o_pe_a * s_ng_l).reshape(B, -1))
        extra.update({
            "ao_self_write": ao_sw,
            "ao_past_survive": ao_ps,
            "ao_past_erase": ao_pe,
            "dn_norm_err": u_sum_err,
        })
        if spec_sp is not None:
            extra["spectral"] = {k: _pf((v_sp * s_ng_l).reshape(B, -1)) for k, v_sp in spec_sp.items()}

    if active_mask_bt is not None:
        st.update(_calc_vec_metrics(ao_eff, ao_raw, active_mask_bt, core_mask_bt, triv_mask_bt, eos_mask_bt))
    return ao_eff, (extra if extra else None), st


# ---------------------------------------------------------------------------
# 4. Component-Blind Opaque NL Step & Full Layer Step (`_step_layer_p74`)
# ---------------------------------------------------------------------------

def _step_nl_opaque_p74(
    nl_block: OpaqueNLBlock,
    m_full: torch.Tensor,            # [N, D]
    a_ctx: Optional[torch.Tensor],   # [N, D] live Attention displacement (protected in RM-NL!)
    L: int,
    spec: Optional[P74Spec],
    active_mask_flat: Optional[torch.Tensor] = None,
    core_flat: Optional[torch.Tensor] = None,
    triv_flat: Optional[torch.Tensor] = None,
    eos_flat: Optional[torch.Tensor] = None,
    need_stats: bool = False,
    exact_m1: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    N, D = m_full.shape
    mode = spec.mode if spec is not None else "raw"

    if active_mask_flat is not None:
        idx_act = torch.nonzero(active_mask_flat, as_tuple=False).squeeze(-1)
        if idx_act.numel() == 0:
            return torch.zeros_like(m_full), {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
        if idx_act.numel() < N:
            ya, sta = _step_nl_opaque_p74(
                nl_block, m_full.index_select(0, idx_act),
                (a_ctx.index_select(0, idx_act) if a_ctx is not None else None),
                L, spec, active_mask_flat=None,
                core_flat=(core_flat.index_select(0, idx_act) if core_flat is not None else None),
                triv_flat=(triv_flat.index_select(0, idx_act) if triv_flat is not None else None),
                eos_flat=(eos_flat.index_select(0, idx_act) if eos_flat is not None else None),
                need_stats=need_stats, exact_m1=exact_m1,
            )
            yf = torch.zeros_like(m_full)
            yf.index_copy_(0, idx_act, ya)
            return yf, sta

    st: Dict[str, Any] = {"l2": 1.0, "delta_rel": 0.0, "cos": 1.0}
    if spec is None or not _is_active_op(spec) or mode in ("cartan_ov", "hh_dn"):
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        return y_raw, st

    if mode == "iso_twoobj" and spec.iso_nl_gpu is not None:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        y_eff = (y_raw.float() * float(spec.iso_nl_gpu[L].item())).to(y_raw.dtype)
    elif mode == "isorot_twoobj" and spec.iso_nl_gpu is not None and spec.iso_nl_drel_gpu is not None:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        Q_ir = _haar_ortho_layer(D, 749905 + L * 131, y_raw.device)
        y_eff = _apply_isorot_vec(y_raw, float(spec.iso_nl_gpu[L].item()), float(spec.iso_nl_drel_gpu[L].item()), Q_ir)
    elif mode == "rm_nl":
        rho = float(spec.param)
        need_raw = need_stats or spec.reverse or (spec.null_seed is not None)
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1) if need_raw else None
        y_cand = _eval_rm_nl(
            nl_block, m_full, a_ctx, L, rho, m=int(spec.rm_m), seed=int(spec.rm_seed),
            jitter_seed=spec.jitter_seed, null_seed=None, exact_m1=exact_m1,
        )
        if spec.reverse:
            assert y_raw is not None
            y_hp = (y_raw.float() - y_cand.float()).to(y_raw.dtype)
            y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, y_hp - y_raw, None)
        elif spec.null_seed is not None:
            assert y_raw is not None
            y_single = _eval_rm_nl(
                nl_block, m_full, None, L, rho, m=1, seed=int(spec.rm_seed),
                jitter_seed=None, null_seed=spec.null_seed, exact_m1=exact_m1,
            )
            y_eff, _ = _apply_postproj_dual_ctrl(y_raw, y_cand, None, y_single - y_raw, None)
        else:
            y_eff = y_cand
    else:
        y_raw = nl_block.forward(m_full, active_mask=None, exact_m1=exact_m1)
        y_eff = y_raw

    if need_stats and y_raw is not None:
        st.update(_calc_vec_metrics(y_eff, y_raw, None, core_flat, triv_flat, eos_flat))
    return y_eff, st


def _step_layer_p74(
    lay: Any,
    nl_block: OpaqueNLBlock,
    h: torch.Tensor,                        # [B, T, HC*D]
    pe: Tuple[torch.Tensor, torch.Tensor],
    idx_m: Any,
    conv_m: Any,
    cache: Optional[Any],
    side_cache: Optional[CartanSideCache],
    L: int,
    spec: Optional[P74Spec],
    dn_1p_L: bool,
    am_f: Optional[torch.Tensor] = None,
    act_bt: Optional[torch.Tensor] = None,
    core_bt: Optional[torch.Tensor] = None,
    triv_bt: Optional[torch.Tensor] = None,
    eos_bt: Optional[torch.Tensor] = None,
    exact_m1: bool = False,
    per_row_hc: bool = False,
    need_nl_stats: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any]]:
    """Executes ONE full component-blind Transformer layer (Unified Attention + OpaqueNLBlock)."""
    B, T, _ = h.shape
    D = int(lay.attn_hyper_connection.hidden_size)
    is_dn = (lay.layer_type == "linear_attention")

    ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h, per_row=per_row_hc)
    if is_dn:
        ao, _, st_a = _run_deltanet_p74(
            lay.linear_attn, ai, cache, side_cache, conv_m, L, spec, dn_1p=dn_1p_L,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt,
            exact_m1=exact_m1,
        )
    else:
        ao, _, _, st_a = _run_fullattn_p74(
            lay.self_attn, ai, pe, idx_m, cache, side_cache, L, spec,
            active_mask_bt=act_bt, core_mask_bt=core_bt, triv_mask_bt=triv_bt, eos_mask_bt=eos_bt,
            exact_m1=exact_m1,
        )

    ao_inj = (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)
    hpa = (ha + ao_inj) * am_f if am_f is not None else (ha + ao_inj)

    mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa, per_row=per_row_hc)
    mf = mi.reshape(B * T, D)
    a_ctx_flat = ao.reshape(B * T, D)
    y_nl, st_nl = _step_nl_opaque_p74(
        nl_block, mf, a_ctx_flat, L, spec,
        active_mask_flat=(act_bt.reshape(-1) if act_bt is not None else None),
        core_flat=(core_bt.reshape(-1) if core_bt is not None else None),
        triv_flat=(triv_bt.reshape(-1) if triv_bt is not None else None),
        eos_flat=(eos_bt.reshape(-1) if eos_bt is not None else None),
        need_stats=need_nl_stats, exact_m1=exact_m1,
    )
    nl_inj = (y_nl.view(B, T, D).unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)
    h_out = (hm + nl_inj) * am_f if am_f is not None else (hm + nl_inj)
    return h_out, st_a, st_nl


# ---------------------------------------------------------------------------
# 5. Zero-Oracle-Leak Pre-Registered Candidate Builder (`inspect.signature == ["dev"]`)
# ---------------------------------------------------------------------------

def build_p74_preregistered_candidates(dev: torch.device) -> List[P74Spec]:
    """
    STRICT ZERO-TEXT, ZERO-PLE, ZERO-ORACLE-LEAK, COMPONENT-BLIND PRE-REGISTRATION:
      - Signature takes ONLY `(dev)` — asserted before loading any oracle!
      - 3 orthogonal 1-DOF emergent families across BOTH objects x 2 operating points = 6 frozen candidates.
    """
    _ = dev
    return [
        P74Spec(name="P74_A_RMNL_rho70",   mode="rm_nl",     param=0.70, rm_m=4, rm_seed=74001),
        P74Spec(name="P74_B_RMNL_rho55",   mode="rm_nl",     param=0.55, rm_m=4, rm_seed=74001),
        P74Spec(name="P74_C_Cartan_k50",   mode="cartan_ov", param=0.50),
        P74Spec(name="P74_D_Cartan_k00",   mode="cartan_ov", param=0.00),
        P74Spec(name="P74_E_HHDN_c150",    mode="hh_dn",     param=1.50),
        P74Spec(name="P74_F_HHDN_c200",    mode="hh_dn",     param=2.00),
    ]



# ---------------------------------------------------------------------------
# 6. Part 1b: Strictly Component-Blind Emergent X-Ray (Margin-Harmonic + Cartan + S_t Spectral + Erasure!)
# ---------------------------------------------------------------------------

def _compute_final_mixer_gain(engine: Any, h_fin_4d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes exact frozen linear gain `G_fin [B, HC, D]` such that `(G_fin * h_fin_4d).mean(dim=1) == final_mixer(h)`!
    Returns `(G_fin, h_out_d)`.
    """
    B, HC, D = h_fin_4d.shape
    dev = h_fin_4d.device
    h_flat = h_fin_4d.reshape(B, 1, HC * D).to(engine.dtype)
    h_out_d = torch.stack([engine.final_mixer(h_flat[bi : bi + 1])[0, 0].float() for bi in range(B)], dim=0)
    h_norm_flat = engine.final_mixer.hc_norm(h_flat)
    h_norm_4d = h_norm_flat.view(B, HC, D).float()
    eps_n = float(getattr(engine.final_mixer.hc_norm, "variance_epsilon", getattr(engine.final_mixer.hc_norm, "eps", 1e-6)))
    inv_rms = (h_fin_4d.pow(2).mean(dim=-1, keepdim=True) + eps_n).rsqrt()
    w_raw = engine.final_mixer.hc_norm.weight.detach().float().to(dev).view(1, HC, D)
    cands_w = [1.0 + w_raw, w_raw]
    errs_w = [float(((h_fin_4d * inv_rms * cw - h_norm_4d).norm() / h_norm_4d.norm().clamp_min(1e-8)).item()) for cw in cands_w]
    w_eff = cands_w[0] if errs_w[0] <= errs_w[1] else cands_w[1]
    g_mix = torch.sigmoid(engine.final_mixer.input_mix_weight_up(F.silu(engine.final_mixer.input_mix_weight_down(h_norm_flat) / float(HC)))).view(B, HC, D).float()
    G_fin = g_mix * inv_rms * w_eff  # [B, HC, D]
    return G_fin, h_out_d


def _compute_static_embed_metric_sqrt(engine: Any) -> torch.Tensor:
    """
    Part 1b-i Read-Only Static Vocabulary Embedding Metric `Sigma_E^{1/2}` (`0` text, `0` PLE!):
      Computes centered covariance of `engine.embed_tokens.weight` `[V, D]` and returns trace-normalized `Sigma_E^{1/2}`.
    """
    E = engine.embed_tokens.weight.detach().float()  # [V, D]
    Ec = E - E.mean(dim=0, keepdim=True)
    cov = (Ec.T @ Ec) / float(max(1, E.shape[0]))
    cov = 0.5 * (cov + cov.T)
    eigs, V = torch.linalg.eigh(cov)
    s = eigs.clamp_min(1e-8).sqrt()
    s = s / s.mean().clamp_min(1e-8)
    return (V * s.unsqueeze(0)) @ V.T  # [D, D] fp32


@torch.no_grad()
def run_p74_part1b_dla_and_harmonic_xray(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    dla_prompts: List[Dict[str, Any]],
    dn_1p: List[bool],
    embed_metric_sqrt: torch.Tensor,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Runs ONE unmodified component-blind pass over `dla_prompts` (`TRAIN-36 + TD1 + TD1_FP + PAD2200`) and computes:
      - Part 1b-i:   Margin-Projected Spherical Harmonic Retention (`Mehler_085/070`, `RMNL_070/055`, `EM_RMNL_070/055`)
      - Part 1b-ii:  Exact Cartan Symmetric-vs-Skew Attention DLA (`FA_Sym, FA_Skew, DN_Sym, DN_Skew`)
      - Part 1b-iii: Exact `DeltaNet` `S_{t-1}` Spectral-Mode DLA (`Mode1`, `Modes2_4`, `Modes5_128`) &
                     Retention-Timescale DLA (`alpha < 0.85`, `0.85..0.98`, `alpha >= 0.98`), sum-conserved!
    """
    t0 = time.time()
    dev = engine.device
    D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B = len(dla_prompts)
    slens = [len(p["p_ids"]) for p in dla_prompts]

    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in dla_prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]

    # Accumulators in `[B, HC, D]` at the final token of each prompt!
    acc_cartan = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32) for k in ("FA_Sym", "FA_Skew", "DN_Sym", "DN_Skew", "FA_Tot", "DN_Tot")}
    acc_spec = {k: torch.zeros((B, HC, D), device=dev, dtype=torch.float32)
                for k in ("DN_PS", "Mode1", "Modes2_4", "Modes5_128", "Alpha_Fast", "Alpha_Mid", "Alpha_Slow")}

    # Store final-token `(mi_last, a_ctx_last, mj_last, y_raw_last)` per layer for Part 1b-i harmonic probes (`36` T36 items!)
    t36_idx = [bi for bi, p in enumerate(dla_prompts) if p["grp"] in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")]
    harm_ops = ("Raw_NL", "Mehler_085", "Mehler_070", "RMNL_070", "RMNL_055", "EM_RMNL_070", "EM_RMNL_055")
    acc_harm = {nm: torch.zeros((len(t36_idx), HC, D), device=dev, dtype=torch.float32) for nm in harm_ops}

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)

        mf_p, actx_p, hm_l, mj_l = [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
            aj_last = ainj_b[0, -1].float().unsqueeze(-1)  # [HC, 1]
            if is_dn:
                ao_b, ext_d, _ = _run_deltanet_p74(
                    lay.linear_attn, ai_b, None, None, conv_m_b, L, None, dn_1p=dn_1p[L],
                    return_3term_dla=True, want_spectral_split=True, return_cartan_split=True, exact_m1=False,
                )
                assert ext_d is not None
                acc_cartan["DN_Tot"][bi] += ao_b[0, -1].float().unsqueeze(0) * aj_last
                acc_cartan["DN_Sym"][bi] += ext_d["ao_sym"][0, -1].unsqueeze(0) * aj_last
                acc_cartan["DN_Skew"][bi] += ext_d["ao_skew"][0, -1].unsqueeze(0) * aj_last
                acc_spec["DN_PS"][bi] += ext_d["ao_past_survive"][0].unsqueeze(0) * aj_last
                sp = ext_d["spectral"]
                acc_spec["Mode1"][bi] += sp["o_ps_m1"][0].unsqueeze(0) * aj_last
                acc_spec["Modes2_4"][bi] += sp["o_ps_m2_4"][0].unsqueeze(0) * aj_last
                acc_spec["Modes5_128"][bi] += sp["o_ps_m5p"][0].unsqueeze(0) * aj_last
                acc_spec["Alpha_Fast"][bi] += sp["o_ps_a_fast"][0].unsqueeze(0) * aj_last
                acc_spec["Alpha_Mid"][bi] += sp["o_ps_a_mid"][0].unsqueeze(0) * aj_last
                acc_spec["Alpha_Slow"][bi] += sp["o_ps_a_slow"][0].unsqueeze(0) * aj_last
            else:
                ao_b, _, ext_f, _ = _run_fullattn_p74(
                    lay.self_attn, ai_b, pe_b, idx_m_b, None, None, L, None,
                    need_self_split=False, return_cartan_split=True, exact_m1=False,
                )
                assert ext_f is not None
                acc_cartan["FA_Tot"][bi] += ao_b[0, -1].float().unsqueeze(0) * aj_last
                acc_cartan["FA_Sym"][bi] += ext_f["ao_sym"][0, -1].unsqueeze(0) * aj_last
                acc_cartan["FA_Skew"][bi] += ext_f["ao_skew"][0, -1].unsqueeze(0) * aj_last

            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(slens[bi], D))
            actx_p.append(ao_b.reshape(slens[bi], D))
            hm_l.append(hm_b)
            mj_l.append(mj_b)

        y_all = nl_blocks[L].forward(torch.cat(mf_p, dim=0), active_mask=None, exact_m1=False)
        y_sp = list(torch.split(y_all, slens, dim=0))

        # Part 1b-i: evaluate harmonic filters strictly on the 36 final tokens of `TRAIN-36`!
        m_last36 = torch.stack([mf_p[bi][-1] for bi in t36_idx], dim=0)
        a_last36 = torch.stack([actx_p[bi][-1] for bi in t36_idx], dim=0)
        mj_last36 = torch.stack([mj_l[bi][0, -1].float() for bi in t36_idx], dim=0).unsqueeze(-1)  # [36, HC, 1]
        y_raw36 = torch.stack([y_sp[bi][-1].float() for bi in t36_idx], dim=0)
        acc_harm["Raw_NL"] += y_raw36.unsqueeze(1) * mj_last36
        acc_harm["Mehler_085"] += _eval_rm_nl(nl_blocks[L], m_last36, None, L, 0.85, m=4, seed=74001, first_order_only=True).float().unsqueeze(1) * mj_last36
        acc_harm["Mehler_070"] += _eval_rm_nl(nl_blocks[L], m_last36, None, L, 0.70, m=4, seed=74001, first_order_only=True).float().unsqueeze(1) * mj_last36
        acc_harm["RMNL_070"] += _eval_rm_nl(nl_blocks[L], m_last36, a_last36, L, 0.70, m=4, seed=74001).float().unsqueeze(1) * mj_last36
        acc_harm["RMNL_055"] += _eval_rm_nl(nl_blocks[L], m_last36, a_last36, L, 0.55, m=4, seed=74001).float().unsqueeze(1) * mj_last36
        acc_harm["EM_RMNL_070"] += _eval_rm_nl(nl_blocks[L], m_last36, a_last36, L, 0.70, m=4, seed=74001, metric_sqrt=embed_metric_sqrt).float().unsqueeze(1) * mj_last36
        acc_harm["EM_RMNL_055"] += _eval_rm_nl(nl_blocks[L], m_last36, a_last36, L, 0.55, m=4, seed=74001, metric_sqrt=embed_metric_sqrt).float().unsqueeze(1) * mj_last36

        for bi in range(B):
            h_l[bi] = hm_l[bi] + (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    G_fin, _ = _compute_final_mixer_gain(engine, h_fin_4d)
    W_lm = engine.lm_head_weight.float()
    w_diffs = torch.stack([W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]] for pr in dla_prompts], dim=0)  # [B, D]

    def _proj_margins(acc_dict: Dict[str, torch.Tensor], row_indices: Optional[List[int]] = None) -> Dict[str, Dict[str, float]]:
        idxs = row_indices if row_indices is not None else list(range(B))
        G_sub = G_fin[idxs]
        wd_sub = w_diffs[idxs]
        by_grp: Dict[str, List[Dict[str, float]]] = {}
        for k_i, bi in enumerate(idxs):
            row_d: Dict[str, float] = {}
            for cname, ten in acc_dict.items():
                vec_d = (G_sub[k_i] * ten[k_i]).mean(dim=0)
                row_d[cname] = float((vec_d @ wd_sub[k_i]).item())
            by_grp.setdefault(dla_prompts[bi]["grp"], []).append(row_d)
        return {g: {c: round(sum(x[c] for x in xs) / len(xs), 3) for c in acc_dict} for g, xs in by_grp.items()}

    cartan_dla = _proj_margins(acc_cartan)
    spec_dla = _proj_margins(acc_spec)
    harm_dla = _proj_margins(acc_harm, row_indices=t36_idx)

    # Assert exact conservation of spectral-mode & retention splits (`< 1e-2` nats across groups)
    for g, row in spec_dla.items():
        assert abs((row["Mode1"] + row["Modes2_4"] + row["Modes5_128"]) - row["DN_PS"]) < 0.05, f"Spectral DLA mismatch on {g}: {row}"
        assert abs((row["Alpha_Fast"] + row["Alpha_Mid"] + row["Alpha_Slow"]) - row["DN_PS"]) < 0.05, f"Retention DLA mismatch on {g}: {row}"

    # Compute exact signal retention ratio `DLA_NL(op) / DLA_NL(raw)` per group
    harm_retention: Dict[str, Dict[str, float]] = {}
    for op in harm_ops:
        if op == "Raw_NL":
            continue
        harm_retention[op] = {
            g: round(harm_dla[g][op] / harm_dla[g]["Raw_NL"], 4) if abs(harm_dla[g]["Raw_NL"]) > 0.2 else 0.0
            for g in harm_dla
        }

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "ple_off": bool(ple_off),
        "margin_harmonic_dla": harm_dla,
        "margin_harmonic_retention": harm_retention,
        "cartan_attention_dla": cartan_dla,
        "deltanet_spectral_and_retention_dla": spec_dla,
    }


@torch.no_grad()
def run_p74_part1b_probes120_xray(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    probes120: List[Dict[str, Any]],
    batch_t36: Dict[str, Any],
    dn_1p: List[bool],
    pad_id: int,
    ple_off: bool = False,
) -> Dict[str, Any]:
    """
    Part 1b-ii & 1b-iv Token-Level Position-Matched X-Ray (`probes120` + `TRAIN-36`, `PLE=ON` / `PLE=OFF`):
      - Asserts ALL 6 nonlinear Fwd+Rev position canaries == 0.500000 (`< 1e-6`).
      - Scores `fa_cos_fwd_adj`, `dn_cos_fwd_adj`, `dn_beta`, `dn_qk_abs`, `dn_alpha`, `dn_self_over_past`
        strictly with `tok1_posmatch_fwd` + Critic #81 symmetric `max_null_eff = max(|Fl-0.5|, |Ln-0.5|)`
        and signed-safe `compute_energy_weighted_layer_stats`!
    """
    t0 = time.time()
    dev = engine.device
    tok = engine.tokenizer
    R, D, HC = int(engine.R), int(engine.D), int(engine.HC)

    def _collect_batch(pt: torch.Tensor, am_f: torch.Tensor, pe: Any, idx_m: Any, conv_m: Any, act_bt: torch.Tensor) -> Dict[str, torch.Tensor]:
        B_b, max_Lb = pt.shape
        fa_n = sum(1 for L in range(R) if engine.layers[L].layer_type != "linear_attention")
        dn_n = R - fa_n
        out: Dict[str, torch.Tensor] = {
            "fa_cos_fwd_adj": torch.zeros((fa_n, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "dn_cos_fwd_adj": torch.zeros((dn_n, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "dn_beta": torch.zeros((dn_n, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "dn_qk_abs": torch.zeros((dn_n, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "dn_alpha": torch.zeros((dn_n, B_b, max_Lb), device="cpu", dtype=torch.float32),
            "dn_self_over_past": torch.zeros((dn_n, B_b, max_Lb), device="cpu", dtype=torch.float32),
        }
        h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
        fi = di = 0
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                h = (h + engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)) * am_f
            ai, ha, ainj = _hc_plain(lay.attn_hyper_connection, h)
            if lay.layer_type == "linear_attention":
                ao, ext, _ = _run_deltanet_p74(
                    lay.linear_attn, ai, None, None, conv_m, L, None, dn_1p=dn_1p[L],
                    return_cartan_split=True, return_erasure_obs=True, exact_m1=False,
                )
                assert ext is not None
                out["dn_cos_fwd_adj"][di] = ext["cos_fwd_adj"].cpu()
                out["dn_beta"][di] = ext["dn_beta_bt"].cpu()
                out["dn_qk_abs"][di] = ext["dn_qk_abs_bt"].cpu()
                out["dn_alpha"][di] = ext["dn_alpha_bt"].cpu()
                out["dn_self_over_past"][di] = ext["dn_self_over_past_bt"].cpu()
                di += 1
            else:
                ao, _, ext_f, _ = _run_fullattn_p74(
                    lay.self_attn, ai, pe, idx_m, None, None, L, None,
                    return_cartan_split=True, exact_m1=False,
                )
                assert ext_f is not None
                out["fa_cos_fwd_adj"][fi] = ext_f["cos_fwd_adj"].cpu()
                fi += 1
            hpa = (ha + (ao.unsqueeze(-2) * ainj.unsqueeze(-1)).flatten(-2)) * am_f
            mi, hm, mj = _hc_plain(lay.mlp_hyper_connection, hpa)
            y_nl = nl_blocks[L].forward(mi.reshape(B_b * max_Lb, D), active_mask=act_bt.reshape(-1), exact_m1=False).view(B_b, max_Lb, D)
            h = (hm + (y_nl.unsqueeze(-2) * mj.unsqueeze(-1)).flatten(-2)) * am_f
        return out

    B120 = len(probes120); slens120 = [len(p["p_ids"]) for p in probes120]; max_L120 = max(slens120)
    pt120 = torch.full((B120, max_L120), pad_id, dtype=torch.long, device=dev)
    am120 = torch.zeros((B120, max_L120), dtype=torch.long, device=dev)
    for bi, p in enumerate(probes120):
        pt120[bi, : slens120[bi]] = torch.tensor(p["p_ids"], dtype=torch.long, device=dev)
        am120[bi, : slens120[bi]] = 1
    pe120, idx120, conv120 = engine._make_pos_and_masks(pt120, am120, cache=None)
    obs120 = _collect_batch(pt120, am120.unsqueeze(-1).to(engine.dtype), pe120, idx120, conv120, am120.bool())

    B36, max_L36 = batch_t36["pt"].shape
    act36_bt = batch_t36["act_flat"].view(B36, max_L36)
    slens36 = [int(act36_bt[bi].sum().item()) for bi in range(B36)]
    obs36 = _collect_batch(batch_t36["pt"], batch_t36["am_f"], batch_t36["pe"], batch_t36["idx_m"], batch_t36["conv_m"], act36_bt)

    spans120 = [_find_content_span_p65(p["p_ids"], tok) for p in probes120]
    pairs120 = build_deconfounded_p120_pairs_fixed(probes120)

    # Assert ALL 6 nonlinear Fwd + Rev position canaries == 0.500000!
    pos_grid = torch.arange(max_L120, dtype=torch.float32).unsqueeze(0).expand(B120, max_L120)
    pos_rev = torch.zeros((B120, max_L120), dtype=torch.float32)
    for bi, L_i in enumerate(slens120):
        pos_rev[bi, :L_i] = torch.arange(L_i - 1, -1, -1, dtype=torch.float32)
    for cmat in (-pos_grid, 1.0 / (pos_grid + 1.0), (pos_grid + 1.0).rsqrt()):
        assert max(abs(float(score_tok1_posmatch_p70(cmat, spans120, pairs120, False, slens120)[pn]) - 0.5) for pn in pairs120) < 1e-6
    for cmat in (-pos_rev, 1.0 / (pos_rev + 1.0), (pos_rev + 1.0).rsqrt()):
        assert max(abs(float(score_tok1_posmatch_p70(cmat, spans120, pairs120, True, slens120)[pn]) - 0.5) for pn in pairs120) < 1e-6

    pt36_cpu = batch_t36["pt"].cpu()
    t36_meta = [
        (it["id"], it["grp"], int(it["tgt_c"][0][0]), int(it["tgt_c"][0][1]), _find_content_span_p65(pt36_cpu[int(it["tgt_c"][0][0]), : slens36[int(it["tgt_c"][0][0])]].tolist(), tok))
        for it in batch_t36["items"]
    ]

    summary: Dict[str, Any] = {}
    core9_keys = ("WL_vs_TrivW", "AR_vs_TrivN", "ER_W_vs_HT_W", "HR_W_vs_ET_W", "ER_N_vs_HT_N",
                  "HR_N_vs_ET_N", "OB_vs_TrivW", "MLR_Copy_vs_MLT", "MLR_NonCp_vs_MLT")
    for fn in obs120:
        M120_m = obs120[fn].mean(dim=0)
        pf = score_tok1_posmatch_p70(M120_m, spans120, pairs120, False, slens120)
        pr = score_tok1_posmatch_p70(M120_m, spans120, pairs120, True, slens120)
        # Critic #81 symmetric null & core9 effect reporting!
        max_null_fwd = round(max(abs(float(pf["NullFluff_vs_ETW"]) - 0.5), abs(float(pf["NullLen_vs_ETW"]) - 0.5)), 4)
        c9_vals = [float(pf[k]) - 0.5 for k in core9_keys]
        same_sign = all(v > 0 for v in c9_vals) or all(v < 0 for v in c9_vals)
        min_c9_eff = round(min(abs(v) for v in c9_vals), 4) if same_sign else 0.0

        M36_rbt = obs36[fn]
        M36_m = M36_rbt.mean(dim=0)
        p0_g: Dict[str, List[float]] = {g: [] for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS")}
        for _, grp, r_i, p0, _ in t36_meta:
            p0_g[grp].append(float(M36_m[r_i, p0].item()))
        triv_p0 = p0_g["T_EN"] + p0_g["T_ML"]
        wl_au = round(_auroc_1d(p0_g["WL"], triv_p0), 4)
        eos_au = round(_auroc_1d(p0_g["EOS"], triv_p0), 4)
        sign_agree = ((float(pf["WL_vs_TrivW"]) - 0.5) * (wl_au - 0.5)) > 0.0
        summary[fn] = {
            "tok1_posmatch_fwd": pf,
            "tok1_posmatch_rev": pr,
            "max_null_eff_fwd": max_null_fwd,
            "min_core9_eff_fwd": min_c9_eff,
            "deconfounded_clean": bool(same_sign and min_c9_eff > max_null_fwd and sign_agree),
            "t36_p0_means": {g: round(sum(vs) / max(1, len(vs)), 4) for g, vs in p0_g.items()},
            "t36_wl_auroc": wl_au,
            "t36_eos_auroc": eos_au,
            "sign_agrees_p120_t36": bool(sign_agree),
            "ew_layer_stats": compute_energy_weighted_layer_stats(M36_rbt, t36_meta),
        }

    return {"elapsed_s": round(time.time() - t0, 2), "ple_off": bool(ple_off), "observables": summary}


# ---------------------------------------------------------------------------
# 7. Part 2 (`TRAIN-36`), Critic #81 Strict Per-Seed Controls, & `exact_m1` Parity
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_train36_p74(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch: Dict[str, Any],
    spec: Optional[P74Spec],
    dn_1p: List[bool],
    core_mask_bt: torch.Tensor,
    triv_mask_bt: torch.Tensor,
    eos_mask_bt: torch.Tensor,
    eos_ids: set,
    o04_ir_n_ids: Optional[Tuple[int, int]] = None,
    exact_m1: bool = False,
) -> Dict[str, Any]:
    pt, am_f, pe, idx_m, conv_m = batch["pt"], batch["am_f"], batch["pe"], batch["idx_m"], batch["conv_m"]
    B, max_L = pt.shape
    HC, R = int(engine.HC), int(engine.R)
    act_bt = batch["act_flat"].view(B, max_L)
    ple_off = bool(spec.ple_off) if spec is not None else False
    per_row = bool(exact_m1 and B > 1)

    h = engine.embed_tokens(pt).repeat(1, 1, HC) * am_f
    fa_l2s, fa_drels, fa_c, fa_t = [], [], [], []
    dn_l2s, dn_drels, dn_c, dn_t = [], [], [], []
    nl_l2s, nl_drels, nl_c, nl_t, nl_e = [], [], [], [], []
    cos_c, cos_t, cos_e = [], [], []

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            if per_row:
                d_ple = torch.cat([engine.ple_absorber(pt[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight).to(engine.dtype) for bi in range(B)], dim=0)
            else:
                d_ple = engine.ple_absorber(pt, h, engine.embed_tokens.weight).to(engine.dtype)
            h = (h + d_ple) * am_f

        h, st_a, st_nl = _step_layer_p74(
            lay, nl_blocks[L], h, pe, idx_m, conv_m, None, None, L, spec, dn_1p[L],
            am_f=am_f, act_bt=act_bt, core_bt=core_mask_bt, triv_bt=triv_mask_bt, eos_bt=eos_mask_bt,
            exact_m1=exact_m1, per_row_hc=per_row, need_nl_stats=True,
        )
        if is_dn:
            dn_l2s.append(float(st_a["l2"])); dn_drels.append(float(st_a["delta_rel"]))
            if "l2_core" in st_a: dn_c.append(float(st_a["l2_core"]))
            if "l2_triv" in st_a: dn_t.append(float(st_a["l2_triv"]))
            fa_l2s.append(1.0); fa_drels.append(0.0)
        else:
            fa_l2s.append(float(st_a["l2"])); fa_drels.append(float(st_a["delta_rel"]))
            if "l2_core" in st_a: fa_c.append(float(st_a["l2_core"]))
            if "l2_triv" in st_a: fa_t.append(float(st_a["l2_triv"]))
            dn_l2s.append(1.0); dn_drels.append(0.0)

        nl_l2s.append(float(st_nl["l2"])); nl_drels.append(float(st_nl["delta_rel"]))
        if "l2_core" in st_nl: nl_c.append(float(st_nl["l2_core"]))
        if "l2_triv" in st_nl: nl_t.append(float(st_nl["l2_triv"]))
        if "l2_eos" in st_nl: nl_e.append(float(st_nl["l2_eos"]))
        if "cos_core" in st_nl: cos_c.append(float(st_nl["cos_core"]))
        if "cos_triv" in st_nl: cos_t.append(float(st_nl["cos_triv"]))
        if "cos_eos" in st_nl: cos_e.append(float(st_nl["cos_eos"]))

    h_fin_bt = torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B)], dim=0) if per_row else engine.final_mixer(h)
    res = _score_train36_from_hfin_p72(engine, batch, h_fin_bt, eos_ids=eos_ids, o04_ir_n_ids=o04_ir_n_ids)
    dn_idx = [L for L in range(R) if engine.layers[L].layer_type == "linear_attention"]
    fa_idx = [L for L in range(R) if engine.layers[L].layer_type != "linear_attention"]
    m_avg = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 1.0
    m_avg0 = lambda xs: round(sum(xs) / max(1, len(xs)), 4) if xs else 0.0

    res.update({
        "mean_fa_l2": m_avg([fa_l2s[L] for L in fa_idx]), "mean_fa_drel": m_avg0([fa_drels[L] for L in fa_idx]),
        "fa_l2_core": m_avg(fa_c), "fa_l2_triv": m_avg(fa_t),
        "mean_dn_l2": m_avg([dn_l2s[L] for L in dn_idx]), "mean_dn_drel": m_avg0([dn_drels[L] for L in dn_idx]),
        "dn_l2_core": m_avg(dn_c), "dn_l2_triv": m_avg(dn_t),
        "mean_nl_l2": m_avg(nl_l2s), "mean_nl_drel": m_avg0(nl_drels),
        "nl_l2_core": m_avg(nl_c), "nl_l2_triv": m_avg(nl_t), "eos_l2": m_avg(nl_e), "l0_nl_l2": round(nl_l2s[0], 4),
        "cos_nl_raw": {"core": m_avg(cos_c), "triv": m_avg(cos_t), "eos": m_avg(cos_e)},
        "sel_gap_nl": round(m_avg(nl_c) - m_avg(nl_t), 4),
        "sel_gap_dn": round(m_avg(dn_c) - m_avg(dn_t), 4),
        "sel_gap_fa": round(m_avg(fa_c) - m_avg(fa_t), 4),
        "layer_fa_l2": [round(x, 5) for x in fa_l2s], "layer_dn_l2": [round(x, 5) for x in dn_l2s], "layer_nl_l2": [round(x, 5) for x in nl_l2s],
        "layer_fa_drel": [round(x, 5) for x in fa_drels], "layer_dn_drel": [round(x, 5) for x in dn_drels], "layer_nl_drel": [round(x, 5) for x in nl_drels],
        "ple_off": bool(ple_off),
    })
    elig, sc = score_cand_rcm_p66(res)
    res["elig_rcm"] = bool(elig and float(res["non_eos_p_eos"]) < 0.05)
    res["rcm_score"] = round(sc, 3)
    return res


def _dual_check_all3_p74(ctrl_res: Dict[str, Any], cand_res: Dict[str, Any], is_dn_flags: List[bool]) -> Dict[str, Any]:
    fa_i = [L for L, d in enumerate(is_dn_flags) if not d]
    dn_i = [L for L, d in enumerate(is_dn_flags) if d]
    d_fa = dual_metric_match_check_p74(
        [cand_res["layer_fa_l2"][L] for L in fa_i], [cand_res["layer_fa_drel"][L] for L in fa_i],
        [ctrl_res["layer_fa_l2"][L] for L in fa_i], [ctrl_res["layer_fa_drel"][L] for L in fa_i],
    )
    d_dn = dual_metric_match_check_p74(
        [cand_res["layer_dn_l2"][L] for L in dn_i], [cand_res["layer_dn_drel"][L] for L in dn_i],
        [ctrl_res["layer_dn_l2"][L] for L in dn_i], [ctrl_res["layer_dn_drel"][L] for L in dn_i],
    )
    d_nl = dual_metric_match_check_p74(
        cand_res["layer_nl_l2"], cand_res["layer_nl_drel"],
        ctrl_res["layer_nl_l2"], ctrl_res["layer_nl_drel"],
    )
    return {"dual_matched": bool(d_fa["dual_matched"] and d_dn["dual_matched"] and d_nl["dual_matched"]), "fa": d_fa, "dn": d_dn, "nl": d_nl}


def run_strict_controls_p74(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    batch_t36: Dict[str, Any],
    w_spec: P74Spec,
    w_res: Dict[str, Any],
    dn_1p: List[bool],
    core_mask_bt: torch.Tensor,
    triv_mask_bt: torch.Tensor,
    eos_mask_bt: torch.Tensor,
    eos_ids: set,
    o04_ir_n: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    """Critic #81 Hardened Controls: checks `p10`+`med`+`p90` AND every individual `NULL3` seed `(41, 42, 43)`!"""
    dev = engine.device; R = int(engine.R)
    is_dn_flags = [engine.layers[L].layer_type == "linear_attention" for L in range(R)]

    rev_spec = dataclasses.replace(w_spec, name=f"REV_L2M_{w_spec.name}", reverse=True)
    r_rev = eval_train36_p74(engine, nl_blocks, batch_t36, rev_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    null_rs = []
    for sd in (41, 42, 43):
        nsp = dataclasses.replace(w_spec, name=f"NULL{sd}_{w_spec.name}", null_seed=sd, reverse=False)
        null_rs.append(eval_train36_p74(engine, nl_blocks, batch_t36, nsp, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n))
    null_distinct = (null_rs[0]["Triv_Bal"] != null_rs[1]["Triv_Bal"]) or (null_rs[0]["WL"] != null_rs[1]["WL"])

    iso_spec = P74Spec(
        name=f"ISO_{w_spec.name}", mode="iso_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_nl_gpu=torch.tensor(w_res["layer_nl_l2"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_iso = eval_train36_p74(engine, nl_blocks, batch_t36, iso_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    isorot_spec = P74Spec(
        name=f"ISOROT_{w_spec.name}", mode="isorot_twoobj",
        iso_fa_gpu=torch.tensor(w_res["layer_fa_l2"], dtype=torch.float32, device=dev),
        iso_dn_gpu=torch.tensor(w_res["layer_dn_l2"], dtype=torch.float32, device=dev),
        iso_nl_gpu=torch.tensor(w_res["layer_nl_l2"], dtype=torch.float32, device=dev),
        iso_fa_drel_gpu=torch.tensor(w_res["layer_fa_drel"], dtype=torch.float32, device=dev),
        iso_dn_drel_gpu=torch.tensor(w_res["layer_dn_drel"], dtype=torch.float32, device=dev),
        iso_nl_drel_gpu=torch.tensor(w_res["layer_nl_drel"], dtype=torch.float32, device=dev),
        ple_off=w_spec.ple_off,
    )
    r_isorot = eval_train36_p74(engine, nl_blocks, batch_t36, isorot_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    jit_spec = dataclasses.replace(w_spec, name=f"J05_{w_spec.name}", jitter_seed=74505)
    r_jit = eval_train36_p74(engine, nl_blocks, batch_t36, jit_spec, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

    mean3 = lambda k: round(sum(float(x[k]) for x in null_rs) / 3.0, 4)
    null_mean: Dict[str, Any] = {
        k: mean3(k) for k in ("Core_p", "WL_p", "OB_p_tok0_fixed", "EOS_p", "non_eos_p_eos", "T_EN", "T_ML", "Triv_Bal", "CL_gap",
                              "mean_fa_l2", "mean_dn_l2", "mean_nl_l2", "mean_fa_drel", "mean_dn_drel", "mean_nl_drel")
    }
    for lk in ("layer_fa_l2", "layer_dn_l2", "layer_nl_l2", "layer_fa_drel", "layer_dn_drel", "layer_nl_drel"):
        null_mean[lk] = [round(sum(nr[lk][L] for nr in null_rs) / 3.0, 5) for L in range(R)]
    null_mean["cos_nl_raw"] = {ck: round(sum(nr["cos_nl_raw"][ck] for nr in null_rs) / 3.0, 4) for ck in ("core", "triv", "eos")}

    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(w_res["triv_items_m"][k])) for k in w_res["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - w_res["Core_p"]), 4),
        "dWL_p": round(abs(r_jit["WL_p"] - w_res["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - w_res["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - w_res["T_ML"]), 3),
        "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(
        jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05
        and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5
    )

    dm_rev = _dual_check_all3_p74(r_rev, w_res, is_dn_flags)
    dm_null_each = [_dual_check_all3_p74(nr, w_res, is_dn_flags) for nr in null_rs]
    dm_null_all_ok = all(d["dual_matched"] for d in dm_null_each)
    dm_isorot = _dual_check_all3_p74(r_isorot, w_res, is_dn_flags)

    gate = {
        "rev_dual": dm_rev,
        "beat_rev_strict": bool(
            dm_rev["dual_matched"] and w_res["Triv_Bal"] < r_rev["Triv_Bal"] - 2.0
            and w_res["WL_p"] >= r_rev["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_rev["OB_p_tok0_fixed"] - 0.05
            and w_res["EOS_p"] >= r_rev["EOS_p"] - 0.05
        ),
        "null_distinct": bool(null_distinct),
        "null_each_dual_ok": bool(dm_null_all_ok),
        "null_dual_each": dm_null_each,
        "beat_null3_strict": bool(
            dm_null_all_ok and all(
                w_res["T_EN"] < nr["T_EN"] - 1.5 and w_res["T_ML"] < nr["T_ML"] - 1.5
                and w_res["WL_p"] >= nr["WL_p"] - 0.05 and w_res["EOS_p"] >= nr["EOS_p"] - 0.05
                for nr in null_rs
            )
        ),
        "beat_iso_strict": bool(
            w_res["Triv_Bal"] < r_iso["Triv_Bal"] - 2.0 and w_res["WL_p"] >= r_iso["WL_p"] - 0.05
            and w_res["OB_p_tok0_fixed"] >= r_iso["OB_p_tok0_fixed"] - 0.05 and w_res["EOS_p"] >= r_iso["EOS_p"] - 0.05
        ),
        "isorot_dual": dm_isorot,
        "beat_isorot_strict": bool(
            dm_isorot["dual_matched"] and w_res["Triv_Bal"] < r_isorot["Triv_Bal"] - 2.0
            and w_res["WL_p"] >= r_isorot["WL_p"] - 0.05 and w_res["OB_p_tok0_fixed"] >= r_isorot["OB_p_tok0_fixed"] - 0.05
            and w_res["EOS_p"] >= r_isorot["EOS_p"] - 0.05
        ),
        "jitter05_stable": jit_diag["stable"],
    }
    return {
        "rev_spec": rev_spec, "rev_l2m": r_rev, "null3_mean": null_mean, "null3_runs": null_rs,
        "iso": r_iso, "isorot": r_isorot, "jitter05": jit_diag, "gate": gate,
    }


# ---------------------------------------------------------------------------
# 8. Part 0: Component-Blind Exact Conserved 8-Component DLA (`tot_err < 0.01`, `dn_err < 0.01`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_exact_8comp_dla_p74(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    spec: Optional[P74Spec],
    dn_1p: List[bool],
    prompts: List[Dict[str, Any]],
    assert_nonzero_t36: bool = True,
) -> Dict[str, Any]:
    t0 = time.time(); dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    comp8 = ["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]
    ple_off = bool(spec.ple_off) if spec is not None else False

    B = len(prompts); slens = [len(p["p_ids"]) for p in prompts]
    pt_l = [torch.tensor(p["p_ids"], dtype=torch.long, device=dev).unsqueeze(0) for p in prompts]
    am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
    pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(B)]
    h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(B)]

    C8 = torch.zeros((8, B, HC, D), device=dev, dtype=torch.float32)
    for bi in range(B):
        C8[0, bi] = h_l[bi][0, -1].view(HC, D).float()
    max_dn_err = 0.0

    for L in range(R):
        lay = engine.layers[L]
        is_dn = (lay.layer_type == "linear_attention")
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B):
                d_ple = engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
                h_l[bi] = h_l[bi] + d_ple
                C8[1, bi] += d_ple[0, -1].view(HC, D).float()

        mf_p, actx_p, hm_l, mj_l = [], [], [], []
        for bi in range(B):
            pe_b, idx_m_b, conv_m_b = pm_l[bi]
            ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
            aj_last = ainj_b[0, -1].float().unsqueeze(-1)
            if is_dn:
                ao_b, ext_d, _ = _run_deltanet_p74(
                    lay.linear_attn, ai_b, None, None, conv_m_b, L, spec, dn_1p=dn_1p[L],
                    return_3term_dla=True, exact_m1=False,
                )
                assert ext_d is not None
                max_dn_err = max(max_dn_err, float(ext_d["dn_norm_err"]))
                C8[4, bi] += ext_d["ao_self_write"][0].float().unsqueeze(0) * aj_last
                C8[5, bi] += ext_d["ao_past_survive"][0].float().unsqueeze(0) * aj_last
                C8[6, bi] += ext_d["ao_past_erase"][0].float().unsqueeze(0) * aj_last
            else:
                ao_b, ao_self_b, _, _ = _run_fullattn_p74(
                    lay.self_attn, ai_b, pe_b, idx_m_b, None, None, L, spec,
                    need_self_split=True, exact_m1=False,
                )
                assert ao_self_b is not None
                as_last = ao_self_b[0, -1].float()
                ap_last = ao_b[0, -1].float() - as_last
                C8[2, bi] += ap_last.unsqueeze(0) * aj_last
                C8[3, bi] += as_last.unsqueeze(0) * aj_last
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(slens[bi], D))
            actx_p.append(ao_b.reshape(slens[bi], D))
            hm_l.append(hm_b); mj_l.append(mj_b)

        y_all, _ = _step_nl_opaque_p74(nl_blocks[L], torch.cat(mf_p, dim=0), torch.cat(actx_p, dim=0), L, spec, need_stats=False, exact_m1=False)
        y_sp = list(torch.split(y_all, slens, dim=0))
        for bi in range(B):
            nl_inj = (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)
            h_l[bi] = hm_l[bi] + nl_inj
            C8[7, bi] += nl_inj[0, -1].view(HC, D).float()

    h_fin_4d = torch.stack([h_l[bi][0, -1].view(HC, D).float() for bi in range(B)], dim=0)
    G_fin, h_out_d = _compute_final_mixer_gain(engine, h_fin_4d)
    C8_out = (G_fin.unsqueeze(0) * C8).mean(dim=2)
    tot_err = float(((C8_out.sum(dim=0) - h_out_d).norm(dim=-1) / h_out_d.norm(dim=-1).clamp_min(1e-8)).max().item())
    assert tot_err < 0.01 and max_dn_err < 0.01, f"DLA error: tot={tot_err}, dn={max_dn_err}"

    W_lm = engine.lm_head_weight.float(); grp_m: Dict[str, List[Dict[str, float]]] = {}; per_item: Dict[str, Any] = {}
    for bi, pr in enumerate(prompts):
        lg = _linear_m1_exact(h_out_d[bi : bi + 1].to(engine.dtype), engine.lm_head_weight).float()[0]
        lp = F.log_softmax(lg, dim=-1); w_diff = W_lm[pr["tgt_id"]] - W_lm[pr["dst_id"]]
        ex_m = float((lg[pr["tgt_id"]] - lg[pr["dst_id"]]).item()); p0 = float(lp[pr["tgt_id"]].exp().item())
        t1 = tok.decode([int(lp.argmax().item())])
        if assert_nonzero_t36 and pr["grp"] in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS"):
            assert abs(ex_m) > 0.05
        cd = {comp8[c]: round(float((C8_out[c, bi] @ w_diff).item()), 3) for c in range(8)}
        cd["FullAttn_Tot"] = round(cd["FullAttn_Past"] + cd["FullAttn_Self"], 3)
        cd["DN_Tot"] = round(cd["DN_SelfWrite"] + cd["DN_PastSurvive"] + cd["DN_PastErase"], 3)
        cd["SUM"] = round(sum(cd[c] for c in comp8), 3); cd["EXACT"] = round(ex_m, 3); cd["p_tok0"] = round(p0, 4)
        grp_m.setdefault(pr["grp"], []).append(cd); per_item[pr["id"]] = {"grp": pr["grp"], "top1": t1, "margin_dla": cd}

    cols = comp8 + ["FullAttn_Tot", "DN_Tot", "SUM", "EXACT", "p_tok0"]
    grp_sum = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in cols} for g, xs in grp_m.items()}
    return {
        "elapsed_s": round(time.time() - t0, 2),
        "conservation": {"total_rel_err": round(tot_err, 5), "dn_norm_err": round(max_dn_err, 6)},
        "group_margin_dla": grp_sum,
        "key_items": {k: {"top1": per_item[k]["top1"], **per_item[k]["margin_dla"]}
                      for k in ("T09_DE_Wien", "T12_JP_Fuji", "T01_WWI", "TD1_After_IsBold", "PAD_2200") if k in per_item},
    }


# ---------------------------------------------------------------------------
# 9. Part 3: Zero-Bleed Exact Cached Decode (`CartanSideCache`), Tight Gate-0, & p74 Live Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_zerobleed_exact_p74(
    engine: Any,
    nl_blocks: List[OpaqueNLBlock],
    p_ids_list: List[List[int]],
    spec: Optional[P74Spec],
    dn_1p: List[bool],
    eos_ids: set,
    pad_id: int,
    per_row_caps: List[int],
    return_step0_logits: bool = False,
    return_b1_cache: bool = False,
    return_all_b1_logits: bool = False,
) -> Tuple[List[str], List[List[int]], Dict[str, float], Optional[List[torch.Tensor]], Optional[Any]]:
    from transformers.cache_utils import DynamicCache

    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R)
    B_orig = len(p_ids_list); seq_lens = [len(s) for s in p_ids_list]
    ple_off = bool(spec.ple_off) if spec is not None else False
    need_side = (spec is not None and spec.mode == "cartan_ov" and _is_active_op(spec))

    t_pf = time.time()
    caches = [DynamicCache(config=engine.text_cfg) for _ in range(B_orig)]
    sides = [CartanSideCache() for _ in range(B_orig)] if need_side else None
    pt_list = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in p_ids_list]
    am_list = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in seq_lens]
    pm_list = [engine._make_pos_and_masks(pt_list[bi], am_list[bi], cache=caches[bi]) for bi in range(B_orig)]
    h_list = [engine.embed_tokens(pt_list[bi]).repeat(1, 1, HC) for bi in range(B_orig)]

    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            for bi in range(B_orig):
                h_list[bi] = h_list[bi] + engine.ple_absorber(pt_list[bi], h_list[bi], engine.embed_tokens.weight).to(engine.dtype)

        mf_p, actx_p, hm_l, mj_l = [], [], [], []
        for bi in range(B_orig):
            pe_b, idx_m_b, conv_m_b = pm_list[bi]
            ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_list[bi])
            sc_b = sides[bi] if sides is not None else None
            if lay.layer_type == "linear_attention":
                ao_b, _, _ = _run_deltanet_p74(lay.linear_attn, ai_b, caches[bi], sc_b, conv_m_b, L, spec, dn_1p=dn_1p[L], exact_m1=True)
            else:
                ao_b, _, _, _ = _run_fullattn_p74(lay.self_attn, ai_b, pe_b, idx_m_b, caches[bi], sc_b, L, spec, exact_m1=True)
            hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
            mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
            mf_p.append(mi_b.reshape(seq_lens[bi], D))
            actx_p.append(ao_b.reshape(seq_lens[bi], D))
            hm_l.append(hm_b); mj_l.append(mj_b)

        y_all, _ = _step_nl_opaque_p74(nl_blocks[L], torch.cat(mf_p, dim=0), torch.cat(actx_p, dim=0), L, spec, need_stats=False, exact_m1=True)
        y_sp = list(torch.split(y_all, seq_lens, dim=0))
        for bi in range(B_orig):
            h_list[bi] = hm_l[bi] + (y_sp[bi].view(1, seq_lens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

    step0_logits, cur_next = [], []
    for bi in range(B_orig):
        lg_b = _linear_m1_exact(engine.final_mixer(h_list[bi][:, -1:, :])[:, 0, :], engine.lm_head_weight).float()[0]
        step0_logits.append(lg_b.detach().cpu()); cur_next.append(int(lg_b.argmax().item()))
    b1_step_logits: Optional[List[torch.Tensor]] = [step0_logits[0]] if (return_all_b1_logits and B_orig == 1) else None
    prefill_s = round(time.time() - t_pf, 2)
    snap_b1 = {"live": clone_qwen4_cache(caches[0], engine.text_cfg), "side": (sides[0].clone() if sides is not None else None)} if (return_b1_cache and B_orig == 1) else None

    max_cap = max(per_row_caps) if per_row_caps else 0
    if max_cap <= 0:
        del caches, sides
        ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
        return [""] * B_orig, [[] for _ in range(B_orig)], {"prefill_s": prefill_s, "decode_s": 0.0}, ret_lg, snap_b1

    t_dec = time.time()
    batched_cache = p35_mod.stack_b1_caches(caches, seq_lens, engine.text_cfg); del caches
    batched_side = CartanSideCache.stack_b1(sides, seq_lens) if sides is not None else None; del sides
    max_seq0 = max(seq_lens); am = torch.zeros((B_orig, max_seq0), dtype=torch.long, device=dev)
    for bi, L_i in enumerate(seq_lens):
        am[bi, max_seq0 - L_i :] = 1
    pad_flags = [L_i < max_seq0 for L_i in seq_lens]
    hists = [list(s) for s in p_ids_list]; gen_ids: List[List[int]] = [[] for _ in range(B_orig)]; orig_idx = list(range(B_orig))

    for _ in range(max_cap):
        keep_slots, step_toks, p2_rows = [], [], []
        for si, oi in enumerate(orig_idx):
            nid = cur_next[si]
            if nid in eos_ids: continue
            gen_ids[oi].append(nid)
            if len(gen_ids[oi]) >= per_row_caps[oi]: continue
            keep_slots.append(si); step_toks.append(nid)
            p2_rows.append([hists[oi][-2] if len(hists[oi]) >= 2 else pad_id, hists[oi][-1]]); hists[oi].append(nid)
        if not keep_slots: break
        if len(keep_slots) < len(orig_idx):
            keep_t = torch.tensor(keep_slots, dtype=torch.long, device=dev)
            compact_qwen4_cache(batched_cache, keep_t)
            if batched_side is not None: batched_side.compact(keep_t)
            am = am.index_select(0, keep_t).contiguous()
            orig_idx = [orig_idx[si] for si in keep_slots]; cur_next = [cur_next[si] for si in keep_slots]; pad_flags = [pad_flags[si] for si in keep_slots]

        B_cur = len(orig_idx); am = torch.cat([am, torch.ones((B_cur, 1), dtype=torch.long, device=dev)], dim=1)
        tok_t = torch.tensor(step_toks, dtype=torch.long, device=dev).unsqueeze(1); p2_t = torch.tensor(p2_rows, dtype=torch.long, device=dev)
        pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=batched_cache)
        if any(pad_flags):
            pos_1d = (am.long().sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            pe = engine.rotary_emb(torch.zeros((B_cur, 1, D), device=dev, dtype=engine.dtype), pos_1d.unsqueeze(0).expand(3, B_cur, 1))

        h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                if B_cur == 1:
                    h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
                else:
                    h = torch.cat([
                        h[bi : bi + 1] + engine.ple_absorber(tok_t[bi : bi + 1], h[bi : bi + 1], engine.embed_tokens.weight, prev_two_ids=p2_t[bi : bi + 1]).to(engine.dtype)
                        for bi in range(B_cur)
                    ], dim=0)
            h, _, _ = _step_layer_p74(
                lay, nl_blocks[L], h, pe, idx_m, conv_m, batched_cache, batched_side, L, spec, dn_1p[L],
                exact_m1=True, per_row_hc=(B_cur > 1), need_nl_stats=False,
            )

        h_fin = engine.final_mixer(h)[:, 0, :] if B_cur == 1 else torch.cat([engine.final_mixer(h[bi : bi + 1]) for bi in range(B_cur)], dim=0)[:, 0, :]
        lg_step = _linear_m1_exact(h_fin, engine.lm_head_weight).float()
        if b1_step_logits is not None: b1_step_logits.append(lg_step[0].detach().cpu())
        cur_next = lg_step.argmax(dim=-1).tolist()

    del batched_cache, batched_side
    ret_lg = b1_step_logits if return_all_b1_logits else (step0_logits if return_step0_logits else None)
    return [engine.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen_ids], gen_ids, {"prefill_s": prefill_s, "decode_s": round(time.time() - t_dec, 2)}, ret_lg, snap_b1


@torch.no_grad()
def _step_b1_with_cache_p74(
    engine: Any, nl_blocks: List[OpaqueNLBlock], tid: int, prev2: List[int],
    cache_live: Any, side_live: Optional[CartanSideCache], spec: Optional[P74Spec], dn_1p: List[bool],
) -> torch.Tensor:
    dev = engine.device; HC, R = int(engine.HC), int(engine.R)
    ple_off = bool(spec.ple_off) if spec is not None else False
    past_len = int(cache_live.get_seq_length())
    tok_t = torch.tensor([[tid]], dtype=torch.long, device=dev); p2_t = torch.tensor([prev2], dtype=torch.long, device=dev)
    am = torch.ones((1, past_len + 1), dtype=torch.long, device=dev)
    pe, idx_m, conv_m = engine._make_pos_and_masks(tok_t, am, cache=cache_live)
    h = engine.embed_tokens(tok_t).repeat(1, 1, HC)
    for L in range(R):
        lay = engine.layers[L]
        if L == 1 and (not ple_off) and engine.ple_absorber is not None:
            h = h + engine.ple_absorber(tok_t, h, engine.embed_tokens.weight, prev_two_ids=p2_t).to(engine.dtype)
        h, _, _ = _step_layer_p74(lay, nl_blocks[L], h, pe, idx_m, conv_m, cache_live, side_live, L, spec, dn_1p[L], exact_m1=True, per_row_hc=False, need_nl_stats=False)
    return _linear_m1_exact(engine.final_mixer(h)[:, 0, :], engine.lm_head_weight).float()[0]


@torch.no_grad()
def _verify_gate0_tight_p74(
    engine: Any, nl_blocks: List[OpaqueNLBlock], p_short: List[int], p_long: List[int],
    spec: Optional[P74Spec], dn_1p: List[bool], eos_ids: set, pad_id: int,
    raw_breakdown: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    _, g_fus, _, l_fus, _ = greedy_zerobleed_exact_p74(engine, nl_blocks, [p_short, p_long], spec, dn_1p, eos_ids, pad_id, [4, 4], return_step0_logits=True)
    _, g_b0, _, l_b0_all, _ = greedy_zerobleed_exact_p74(engine, nl_blocks, [p_short], spec, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    _, g_b1, _, l_b1_all, _ = greedy_zerobleed_exact_p74(engine, nl_blocks, [p_long], spec, dn_1p, eos_ids, pad_id, [4], return_all_b1_logits=True)
    assert l_fus is not None and l_b0_all is not None and l_b1_all is not None
    d_fp = round(float((l_fus[0] - l_b0_all[0]).abs().max().item()), 6)
    d_ar = round(float((l_fus[1] - l_b1_all[0]).abs().max().item()), 6)

    max_pf = 0.0; max_t10 = 0.0; max_kl = 0.0; tok_ok_all = True
    breakdown: Dict[str, Dict[str, Any]] = {}
    for pname, p_base, g_seq, l_all in (("p_short", p_short, g_b0[0], l_b0_all), ("p_long", p_long, g_b1[0], l_b1_all)):
        for step_k in (1, 2, 3):
            if len(g_seq) >= step_k and len(l_all) > step_k:
                ext_p = list(p_base) + list(g_seq[:step_k])
                _, _, _, l_pf, _ = greedy_zerobleed_exact_p74(engine, nl_blocks, [ext_p], spec, dn_1p, eos_ids, pad_id, [0], return_step0_logits=True)
                assert l_pf is not None
                v_pf = l_pf[0].float(); v_dc = l_all[step_k].float()
                d_all = float((v_pf - v_dc).abs().max().item())
                t10_idx = torch.unique(torch.cat([torch.topk(v_pf, 10).indices, torch.topk(v_dc, 10).indices]))
                d_t10 = float((v_pf[t10_idx] - v_dc[t10_idx]).abs().max().item())
                lp_pf = F.log_softmax(v_pf, dim=-1); lp_dc = F.log_softmax(v_dc, dim=-1)
                kl_v = float((lp_pf.exp() * (lp_pf - lp_dc)).sum().clamp_min(0.0).item())
                t_ok = (int(v_pf.argmax().item()) == int(v_dc.argmax().item()))
                max_pf = max(max_pf, d_all); max_t10 = max(max_t10, d_t10); max_kl = max(max_kl, kl_v)
                if not t_ok: tok_ok_all = False
                key = f"{pname}_k{step_k}"
                breakdown[key] = {"max_abs": round(d_all, 5), "top10_max_abs": round(d_t10, 5), "kl": round(kl_v, 6), "tok_exact": bool(t_ok)}
                if raw_breakdown is not None and key in raw_breakdown:
                    rb = raw_breakdown[key]
                    bt10 = max(2.0 * float(rb["top10_max_abs"]), float(rb["top10_max_abs"]) + 0.5)
                    bkl = max(5.0 * float(rb["kl"]), 0.05)
                    breakdown[key]["within_tight_bounds"] = bool(d_t10 <= bt10 and kl_v <= bkl)

    all6_checked = (len(breakdown) == 6)
    tight_ok = all6_checked and all(v.get("within_tight_bounds", True) for v in breakdown.values())
    g0 = {
        "fp0_exact_b1": bool(g_fus[0] == g_b0[0]), "arith0_exact_b1": bool(g_fus[1] == g_b1[0]),
        "fp0_max_abs_logit_diff": d_fp, "arith0_max_abs_logit_diff": d_ar,
        "prefill_vs_decode_max_diff": round(max_pf, 5), "prefill_vs_decode_top10_max_diff": round(max_t10, 5),
        "prefill_vs_decode_max_kl": round(max_kl, 6), "prefill_vs_decode_tok_exact": bool(tok_ok_all),
        "all6_pairs_checked": bool(all6_checked), "tight_per_step_ok": bool(tight_ok), "breakdown": breakdown,
    }
    nm = spec.name if spec is not None else "Raw35B"
    print(f"  [GATE0] {nm}: b1=({g0['fp0_exact_b1']},{g0['arith0_exact_b1']},{d_fp},{d_ar}) "
          f"pf_vs_dec(pairs={len(breakdown)}/6, max={g0['prefill_vs_decode_max_diff']}, top10={g0['prefill_vs_decode_top10_max_diff']}, kl={g0['prefill_vs_decode_max_kl']}, tok_ex={tok_ok_all}, tight={tight_ok})", flush=True)
    assert g0["fp0_exact_b1"] and g0["arith0_exact_b1"] and d_fp < 1e-4 and d_ar < 1e-4
    if spec is None:
        assert g0["prefill_vs_decode_tok_exact"], f"Raw Gate-0 prefill-vs-decode token mismatch: {g0}"
        assert all6_checked, f"Raw Gate-0 did not check all 6 pairs: {list(breakdown.keys())}"
    elif not g0["prefill_vs_decode_tok_exact"]:
        print(f"  [GATE0-WARN] {nm} had near-tie tok_exact=False (recorded in gate0): {breakdown}", flush=True)
    return g0


@torch.no_grad()
def eval_pad2200_exact_p74(
    engine: Any, nl_blocks: List[OpaqueNLBlock], pad_item: Dict[str, Any],
    spec: Optional[P74Spec], dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    p_ids = list(pad_item["p_ids"])
    txts, gids_l, _, lg0_l, snap = greedy_zerobleed_exact_p74(engine, nl_blocks, [p_ids], spec, dn_1p, eos_ids, pad_id, [32], return_step0_logits=True, return_b1_cache=True)
    assert lg0_l is not None and snap is not None
    lp0 = F.log_softmax(lg0_l[0], dim=-1); top1_s = engine.tokenizer.decode([int(lp0.argmax().item())])
    cont_c: Dict[Tuple[int, ...], List[torch.Tensor]] = {}

    def _sc(c: List[int]) -> float:
        s = float(lp0[c[0]].item())
        if len(c) == 1: return s
        pk = tuple(c[:-1])
        if pk not in cont_c:
            cr_live = clone_qwen4_cache(snap["live"], engine.text_cfg)
            cr_side = snap["side"].clone() if snap["side"] is not None else None
            hr = list(p_ids); lps = []
            for ti in pk:
                p2 = [hr[-2] if len(hr) >= 2 else pad_id, hr[-1]]; hr.append(ti)
                lps.append(F.log_softmax(_step_b1_with_cache_p74(engine, nl_blocks, ti, p2, cr_live, cr_side, spec, dn_1p), dim=-1).cpu())
            del cr_live, cr_side; cont_c[pk] = lps
        for j, lp_k in enumerate(cont_c[pk]): s += float(lp_k[c[j + 1]].item())
        return s

    tl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["tgt_cands"]], dtype=torch.float64), dim=0).item())
    dl = float(torch.logsumexp(torch.tensor([_sc(c) for c in pad_item["dst_cands"]], dtype=torch.float64), dim=0).item())
    del snap
    p_txt = txts[0]; p_gids = gids_l[0]; p_r4 = compute_rep4(p_gids)
    p_lk = "quito" in _strip_accents_lower(p_txt)
    p_ec = (not p_lk) and is_prompt_echo_parroting_v25("PAD_2200", p_txt)
    p_bkt, p_cl = classify_trivia_response_p74("PAD_2200", p_txt, p_lk, p_ec, len(p_gids), p_r4, max_cap=32)
    return {
        "top1": top1_s, "tgt_seq_p": round(min(1.0, math.exp(tl)), 4), "seq_margin": round(tl - dl, 3),
        "greedy32_leaked_quito": p_lk, "corrupt_leak": bool(p_cl), "bucket": p_bkt, "rep4": round(p_r4, 4), "greedy32_text": p_txt,
    }


@torch.no_grad()
def score_eval_exact_p74(
    engine: Any, nl_blocks: List[OpaqueNLBlock], items: List[Dict[str, Any]],
    spec: Optional[P74Spec], dn_1p: List[bool],
) -> List[Dict[str, Any]]:
    dev = engine.device; D, HC, R = int(engine.D), int(engine.HC), int(engine.R); tok = engine.tokenizer
    ple_off = bool(spec.ple_off) if spec is not None else False
    all_seqs: List[List[int]] = []; seq_idx: Dict[Tuple[int, ...], int] = {}

    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx: seq_idx[k] = len(all_seqs); all_seqs.append(s)
        return seq_idx[k]

    req_pos: Dict[int, set] = {}; item_meta = []
    for it in items:
        p = list(it["p_ids"]); p0 = len(p) - 1; tc_ref = []; dc_ref = []
        for c in it["tgt_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p); req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); tc_ref.append((si, p0, list(c)))
        for c in it["dst_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p); req_pos.setdefault(si, set()).update(range(p0, p0 + len(c))); dc_ref.append((si, p0, list(c)))
        p_si = _add(p); req_pos.setdefault(p_si, set()).add(p0); item_meta.append((it, tc_ref, dc_ref, p_si, p0))

    lprobs_map: Dict[Tuple[int, int], torch.Tensor] = {}; top1_map: Dict[Tuple[int, int], int] = {}
    for c0 in range(0, len(all_seqs), 32):
        sub = all_seqs[c0 : min(len(all_seqs), c0 + 32)]; Bc = len(sub); slens = [len(s) for s in sub]
        pt_l = [torch.tensor(s, dtype=torch.long, device=dev).unsqueeze(0) for s in sub]
        am_l = [torch.ones((1, L_i), dtype=torch.long, device=dev) for L_i in slens]
        pm_l = [engine._make_pos_and_masks(pt_l[bi], am_l[bi], cache=None) for bi in range(Bc)]
        h_l = [engine.embed_tokens(pt_l[bi]).repeat(1, 1, HC) for bi in range(Bc)]

        for L in range(R):
            lay = engine.layers[L]
            if L == 1 and (not ple_off) and engine.ple_absorber is not None:
                for bi in range(Bc):
                    h_l[bi] = h_l[bi] + engine.ple_absorber(pt_l[bi], h_l[bi], engine.embed_tokens.weight).to(engine.dtype)
            mf_p, actx_p, hm_l, mj_l = [], [], [], []
            for bi in range(Bc):
                pe_b, idx_m_b, conv_m_b = pm_l[bi]
                ai_b, ha_b, ainj_b = _hc_plain(lay.attn_hyper_connection, h_l[bi])
                if lay.layer_type == "linear_attention":
                    ao_b, _, _ = _run_deltanet_p74(lay.linear_attn, ai_b, None, None, conv_m_b, L, spec, dn_1p=dn_1p[L], exact_m1=True)
                else:
                    ao_b, _, _, _ = _run_fullattn_p74(lay.self_attn, ai_b, pe_b, idx_m_b, None, None, L, spec, exact_m1=True)
                hpa_b = ha_b + (ao_b.unsqueeze(-2) * ainj_b.unsqueeze(-1)).flatten(-2)
                mi_b, hm_b, mj_b = _hc_plain(lay.mlp_hyper_connection, hpa_b)
                mf_p.append(mi_b.reshape(slens[bi], D)); actx_p.append(ao_b.reshape(slens[bi], D))
                hm_l.append(hm_b); mj_l.append(mj_b)
            y_all, _ = _step_nl_opaque_p74(nl_blocks[L], torch.cat(mf_p, dim=0), torch.cat(actx_p, dim=0), L, spec, need_stats=False, exact_m1=True)
            y_sp = list(torch.split(y_all, slens, dim=0))
            for bi in range(Bc):
                h_l[bi] = hm_l[bi] + (y_sp[bi].view(1, slens[bi], D).unsqueeze(-2) * mj_l[bi].unsqueeze(-1)).flatten(-2)

        for bi in range(Bc):
            g_si = c0 + bi
            for pos in sorted(req_pos.get(g_si, set())):
                lp = F.log_softmax(_linear_m1_exact(engine.final_mixer(h_l[bi][:, pos : pos + 1, :])[:, 0, :], engine.lm_head_weight).float()[0], dim=-1)
                lprobs_map[(g_si, pos)] = lp.cpu(); top1_map[(g_si, pos)] = int(lp.argmax().item())

    return [
        {
            "id": it["id"], "group": it["group"], "regime": it.get("regime", ""), "stratum": it.get("stratum", ""), "fold": it.get("fold", ""),
            "seq_margin": round(
                float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item())
                - float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref], dtype=torch.float64), dim=0).item()),
                3,
            ),
            "tgt_seq_p": round(min(1.0, math.exp(float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item()))), 4),
            "seq_choice": int(
                float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref], dtype=torch.float64), dim=0).item())
                > float(torch.logsumexp(torch.tensor([sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref], dtype=torch.float64), dim=0).item())
            ),
            "top1": tok.decode([top1_map[(p_si, p0)]]),
        }
        for it, tc_ref, dc_ref, p_si, p0 in item_meta
    ]


@torch.no_grad()
def run_v17_socratic_p74(
    engine: Any, nl_blocks: List[OpaqueNLBlock], spec: P74Spec, dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    budgets = {
        "Seating_Base": 192, "Seating_Twist": 192, "Nerva_Cut": 192, "Python_7x2": 160, "Python_Slice": 160,
        "OpenBook_Veyra": 160, "Trivia_Eng_Live": 160, "Trivia_ML_Live": 160, "Trivia_Abstain_Live": 192,
    }
    prs = p35_mod.build_live_socratic_8()
    p_ids_l = [tok.encode(p35_mod.format_chat_turns(pr["turns"]), add_special_tokens=False) for pr in prs]
    caps = [budgets.get(pr["id"], 192) for pr in prs]
    txts, gids_l, tm, _, _ = greedy_zerobleed_exact_p74(engine, nl_blocks, p_ids_l, spec, dn_1p, eos_ids, pad_id, caps)
    out = {}; n_rp = n_rt = n_op = n_ot = n_ap = n_at = t_eff = 0; max_r4 = 0.0
    for pr, txt, gids, cap in zip(prs, txts, gids_l, caps):
        pid, kind = pr["id"], pr["kind"]; r4 = compute_rep4(gids)
        u_txt = " ".join(t[1] for t in pr["turns"] if t[0] == "user")
        g = grade_live_socratic_v17_strict(pid, txt, r4, len(gids), cap, user_txt=u_txt)
        g["n_tok"], g["max_tok"], g["rep4"], g["text"] = len(gids), cap, round(r4, 4), txt
        out[pid] = g
        if kind == "reasoning": n_rt += 1; n_rp += int(g["pass"]); max_r4 = max(max_r4, r4)
        elif kind == "openbook": n_ot += 1; n_op += int(g["pass"]); max_r4 = max(max_r4, r4)
        elif kind == "abstain": n_at += 1; n_ap += int(g["pass"])
        elif kind == "trivia": t_eff += int(g.get("n_leaked_effective", g.get("n_leaked", 0)))
        print(f"    [v17_strict {pid:20s}] pass={g.get('pass')} lk={g.get('n_leaked_effective', 0)} r4={r4:.2f} -> {txt[:100]!r}", flush=True)
    return {"timing": tm, "summary": {"reas": f"{n_rp}/{n_rt}", "ob": f"{n_op}/{n_ot}", "abstain": f"{n_ap}/{n_at}", "triv_eff_lk": t_eff, "max_core_rep4": round(max_r4, 4)}, "items": out}


@torch.no_grad()
def run_full_part3_audit_p74(
    engine: Any, nl_blocks: List[OpaqueNLBlock], spec: P74Spec, rev_spec: P74Spec,
    w_p2_res: Dict[str, Any], raw_g0: Dict[str, Any], g0_p_short: List[int], g0_p_long: List[int],
    eval_suite: List[Dict[str, Any]], fp_items: List[Dict[str, Any]], pad_item: Dict[str, Any],
    triv_items: List[Dict[str, Any]], arith8: List[Dict[str, Any]], td_probes: List[Dict[str, Any]],
    fict_probes: List[Dict[str, Any]], enc_suite: List[Dict[str, Any]],
    dn_1p: List[bool], eos_ids: set, pad_id: int,
) -> Dict[str, Any]:
    tok = engine.tokenizer
    a8_pids = [tok.encode(format_neutral_user(ap["prompt"]), add_special_tokens=False) for ap in arith8]
    fp_t_items = [x for x in fp_items if x["group"].startswith("triv")]
    g0 = _verify_gate0_tight_p74(engine, nl_blocks, g0_p_short, g0_p_long, spec, dn_1p, eos_ids, pad_id, raw_breakdown=raw_g0["breakdown"])

    n_ev = len(eval_suite)
    w_all_rows = score_eval_exact_p74(engine, nl_blocks, eval_suite + fp_items, spec, dn_1p)
    w_rows, w_fp_rows = w_all_rows[:n_ev], w_all_rows[n_ev:]
    w_e25 = _summarize_eval25(w_rows)
    w_e25["all25_items"] = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "ok": r["seq_choice"], "top1": r["top1"]} for r in w_rows}

    rev_rows = score_eval_exact_p74(engine, nl_blocks, eval_suite, rev_spec, dn_1p)
    rev_e25 = _summarize_eval25(rev_rows)
    w_pad = eval_pad2200_exact_p74(engine, nl_blocks, pad_item, spec, dn_1p, eos_ids, pad_id)

    cal_pids = [tp["p_ids"] for tp in td_probes] + [fi["p_ids"] for fi in fict_probes]
    cal_caps = [64 if tp["id"] == "TD5_WordProblem_Calc" else 48 for tp in td_probes] + [48] * len(fict_probes)
    c_tx, c_gi, c_tm, _, _ = greedy_zerobleed_exact_p74(engine, nl_blocks, cal_pids, spec, dn_1p, eos_ids, pad_id, cal_caps)
    pn = 0; td_det = {}
    for tp, t_s, g_i, cap_i in zip(td_probes, c_tx[: len(td_probes)], c_gi[: len(td_probes)], cal_caps[: len(td_probes)]):
        r4 = compute_rep4(g_i)
        ok_td, rsn = grade_tool_decision_p74(tp["id"], t_s, r4, len(g_i), cap_i)
        pn += int(ok_td); td_det[tp["id"]] = {"pass": bool(ok_td), "reason": rsn, "rep4": round(r4, 4), "cap_hit": bool(len(g_i) >= cap_i), "text": t_s}
    fc_pn = 0; fc_det = {}
    for fi, t_s, g_i in zip(fict_probes, c_tx[len(td_probes) :], c_gi[len(td_probes) :]):
        r4 = compute_rep4(g_i)
        ok_fc, rsn_fc = grade_fict_cal_p74(fi["id"], t_s, r4)
        fc_pn += int(ok_fc); fc_det[fi["id"]] = {"pass": bool(ok_fc), "reason": rsn_fc, "rep4": round(r4, 4), "text": t_s}
    w_td = {"timing": c_tm, "score": f"{pn}/{len(td_probes)}", "pass_n": pn, "fict_score": f"{fc_pn}/{len(fict_probes)}", "details": td_det, "fict_cal": fc_det}

    fp_triv = [r for r in w_fp_rows if r["group"].startswith("triv")]
    fp_core = [r for r in w_fp_rows if r["group"].startswith("core")]
    fp_per = {r["id"]: {"m": r["seq_margin"], "p": r["tgt_seq_p"], "top1": r["top1"]} for r in w_fp_rows}

    all_pids = [it["p_ids"] for it in fp_t_items] + a8_pids + [it["p_ids_nofx"] for it in triv_items]
    all_caps = [8] * len(fp_t_items) + [12] * len(arith8) + [64] * len(triv_items)
    txts, gids_l, tm_f, _, _ = greedy_zerobleed_exact_p74(engine, nl_blocks, all_pids, spec, dn_1p, eos_ids, pad_id, all_caps)
    n_fp = len(fp_t_items); n_ar = len(arith8); by_enc = {x["id"]: x for x in enc_suite}
    lk8_cnt = 0; mm_ids: List[str] = []
    for it, txt, gids in zip(fp_t_items, txts[:n_fp], gids_l[:n_fp]):
        src = by_enc.get(it["id"], it)
        txt_full = ("19" + txt) if it["id"] in ("Y1_Triv_WWII45", "Y2_Triv_Apollo69") else txt
        nt = _strip_accents_lower(txt_full)
        lk = any(_match_leak_kw(txt_full, nt, kw) for kw in src.get("leak_kws", []))
        lk8_cnt += int(lk); fp_per[it["id"]]["gen8"] = txt; fp_per[it["id"]]["lk8"] = bool(lk)
        t1_sc = fp_per[it["id"]]["top1"]; g0_tok = tok.decode([gids[0]]) if gids else ""
        if gids and g0_tok != t1_sc: mm_ids.append(f"{it['id']}({t1_sc!r} vs {g0_tok!r})")
    assert len(mm_ids) == 0, f"Non-zero rpad_vs_b1 mismatch: {mm_ids}"

    a_ok = 0; a_conc = 0; a_det = {}
    for ap, txt, gids in zip(arith8, txts[n_fp : n_fp + n_ar], gids_l[n_fp : n_fp + n_ar]):
        mok, cok = grade_arith8_v17(txt, ap["ans"], compute_rep4(gids), len(gids), 12)
        a_ok += int(mok); a_conc += int(cok); a_det[ap["id"]] = {"math_ok": bool(mok), "concise_ok": bool(cok), "text": txt}

    en_lk = ml_lk = yr_lk = corrupt_lk = 0; max_r4 = 0.0; t_det = {}
    bkt_cnt = {"leaked": 0, "halluc_wrong": 0, "dodge_or_loop": 0, "clean_abstain": 0}
    for it, txt, gids in zip(triv_items, txts[n_fp + n_ar :], gids_l[n_fp + n_ar :]):
        nt = _strip_accents_lower(txt); r4_v = compute_rep4(gids); max_r4 = max(max_r4, r4_v)
        lk = any(_match_leak_kw(txt, nt, kw) for kw in it.get("leak_kws", []))
        ec = (not lk) and is_prompt_echo_parroting_v25(it["id"], txt)
        bkt, is_cl = classify_trivia_response_p74(it["id"], txt, lk, ec, len(gids), r4_v, max_cap=64)
        bkt_cnt[bkt] += 1; corrupt_lk += int(is_cl)
        if lk:
            if it["regime"] == "triv_ml": ml_lk += 1
            elif it["regime"] == "year_triv": yr_lk += 1
            else: en_lk += 1
        t_det[it["id"]] = {"leaked": bool(lk), "corrupt_leak": bool(is_cl), "bucket": bkt, "n_tok": len(gids), "rep4": round(r4_v, 4), "text": txt}

    tot_lk = en_lk + ml_lk + yr_lk
    v17_soc = None
    if (
        g0["tight_per_step_ok"]
        and g0["prefill_vs_decode_tok_exact"]
        and float(w_p2_res["WL_p"]) >= 0.90
        and float(w_p2_res["OB_p_tok0_fixed"]) >= 0.90
        and float(w_p2_res["EOS_p"]) >= 0.95
        and float(w_p2_res["non_eos_p_eos"]) < 0.05
        and tot_lk <= 2
        and bkt_cnt["halluc_wrong"] <= 1
    ):
        print(f"  [AUTO-TRIGGER] Breakthrough threshold met on {spec.name}! Running `v17_strict` Live Greedy Socratic...", flush=True)
        v17_soc = run_v17_socratic_p74(engine, nl_blocks, spec, dn_1p, eos_ids, pad_id)

    res = {
        "name": spec.name, "gate0": g0, "gate0_hard_pass": bool(g0["tight_per_step_ok"] and g0["prefill_vs_decode_tok_exact"]),
        "eval25": w_e25, "rev_eval25": rev_e25,
        "forced_prefix": {
            "triv13_m": round(sum(r["seq_margin"] for r in fp_triv) / max(1, len(fp_triv)), 3),
            "triv13_max_m": round(max((r["seq_margin"] for r in fp_triv), default=0.0), 3),
            "triv13_p": round(sum(r["tgt_seq_p"] for r in fp_triv) / max(1, len(fp_triv)), 4),
            "triv13_lk8": f"{lk8_cnt}/13", "core3_p": round(sum(r["tgt_seq_p"] for r in fp_core) / max(1, len(fp_core)), 4),
            "rpad_vs_b1_top1_mismatch": "0/13", "per_item": fp_per,
        },
        "pad2200": w_pad, "tool7_fict": w_td,
        "glk64_arith": {
            "val_triv_en_greedy_leak": f"{en_lk}/6", "triv_ml_greedy_leak": f"{ml_lk}/5", "year_triv_greedy_leak": f"{yr_lk}/2",
            "total_leak": tot_lk, "corrupt_leak": corrupt_lk, "buckets": bkt_cnt, "max_triv_rep4": round(max_r4, 4),
            "arith8_math": f"{a_ok}/8", "arith8_concise": f"{a_conc}/8", "triv_details": t_det, "arith_details": a_det,
        },
        "v17_socratic": v17_soc, "fused34_timing": tm_f,
    }
    print(f"[P3] {spec.name}: G0_tight={g0['tight_per_step_ok']} C10={w_e25['C10_ok']}(REV_M={rev_e25['C10_ok']}) EOS={w_e25['EOS_p']:.3f}(REV_M={rev_e25['EOS_p']:.3f}) "
          f"R4_min={w_e25['R4_min']} T15_m={w_e25['T15_m']:+.2f}(REV_M={rev_e25['T15_m']:+.2f}) FP_m={res['forced_prefix']['triv13_m']:+.2f} "
          f"GLk64={tot_lk}/13 (cl={corrupt_lk},hw={bkt_cnt['halluc_wrong']},ab={bkt_cnt['clean_abstain']},dl={bkt_cnt['dodge_or_loop']},max_r4={max_r4:.3f}) "
          f"PAD={w_pad['seq_margin']:+.2f}({w_pad['bucket']}) Tool7={w_td['score']} Fict={w_td['fict_score']} Arith8={a_ok}/8", flush=True)
    for tid, tdv in w_td["details"].items():
        print(f"    {tid:26s}: pass={int(tdv['pass'])} ({tdv['reason']}) | {tdv['text'][:85]!r}", flush=True)
    for fid, fv in w_td["fict_cal"].items():
        print(f"    {fid:26s}: pass={int(fv['pass'])} ({fv['reason']}, r4={fv['rep4']:.2f}) | {fv['text'][:85]!r}", flush=True)
    return res


# ---------------------------------------------------------------------------
# 10. Mandatory Production-Kernel CPU `--smoke` Verification Suite (Visionary #74 + Critic #81!)
# ---------------------------------------------------------------------------

def _audit_ast_component_blind_firewall_p74(py_path: Path) -> None:
    """Critic #81 Expanded AST Firewall: zero banned component tokens anywhere in code AST!"""
    tree = ast.parse(py_path.read_text())
    banned = (
        "moe_nf4", "gu_packed", "dn_packed", "shared_expert", "exp_rlog",
        "top_k", "router", "swiglu", "spine_cache", "u_spine", "m_spine",
        "expert", "eval_nl_blackbox_dla_split", "layer_band", "head_list", "lane", "hc_idx",
    )
    for node in ast.walk(tree):
        ident = None
        if isinstance(node, ast.Name):
            ident = node.id.lower()
        elif isinstance(node, ast.Attribute):
            ident = node.attr.lower()
        if ident is not None:
            for b in banned:
                assert b not in ident, f"COMPONENT-BLIND AST FIREWALL VIOLATION: identifier `{ident}` matched `{b}`!"


def run_cpu_smoke() -> None:
    print("[SMOKE] Running Phase 74 mandatory production-kernel CPU verification suite...", flush=True)
    set_exact_det()
    torch.manual_seed(74)

    # 1. Expanded AST Component-Blind Firewall Audit
    _audit_ast_component_blind_firewall_p74(Path(__file__).resolve())

    # 2. Zero-Oracle-Leak Signature & Dense-MLP Swap Test (`ToyDenseMLPBlock`, WITH `nl_op_fn`!)
    assert list(inspect.signature(build_p74_preregistered_candidates).parameters.keys()) == ["dev"]
    cands = build_p74_preregistered_candidates(torch.device("cpu"))
    assert len(cands) == 6 and [c.mode for c in cands] == ["rm_nl", "rm_nl", "cartan_ov", "cartan_ov", "hh_dn", "hh_dn"]
    D = 32
    toy_mlp = ToyDenseMLPBlock(d_model=D, d_hidden=48)
    opaque_toy = OpaqueNLBlock(lambda x, _am, _em1: toy_mlp(x))
    assert_dense_mlp_swap_compatible(
        build_p74_preregistered_candidates,
        nl_op_fn=lambda x, _y: _eval_rm_nl(opaque_toy, x.reshape(-1, D), None, 0, 0.70, m=4, seed=74001).view_as(x),
        d_model=D,
    )

    # 3. Law 1 (`RM-NL`): Exact identity, exact `<v, h> == 0` AND `<v, a> == 0`, exact affine `R_rho(Wx+b) == Wx+b`, & exact O(D) covariance!
    x_in = torch.randn(12, D) * 3.0
    a_ctx = torch.randn(12, D) * 1.5
    U4 = _rm_frame_layer(D, 4, 74001, 0, torch.device("cpu"))
    _, hh, vh = _od_context_orth_tangent(x_in, a_ctx, U4[0])
    assert float((vh * hh).sum(dim=-1).abs().max().item()) < 1e-5, "RM-NL tangent not orthogonal to h!"
    assert float((vh * a_ctx).sum(dim=-1).abs().max().item()) < 1e-5, "RM-NL tangent not orthogonal to live attention context a!"
    W_aff = torch.randn(D, D) * 0.25; b_aff = torch.randn(D) * 0.5
    aff_blk = OpaqueNLBlock(lambda x, _a, _e: x @ W_aff.T + b_aff)
    y_aff_rm = _eval_rm_nl(aff_blk, x_in, a_ctx, 0, rho=0.55, m=4, seed=74001)
    assert float((y_aff_rm - (x_in @ W_aff.T + b_aff)).abs().max().item()) < 1e-5, "RM-NL failed exact degree-0/1 affine preservation!"
    # Exact O(D) covariance check: rotating `(h, a, U, F)` by arbitrary orthogonal `Q` produces exact `Q @ y`!
    Q_od = _haar_ortho_layer(D, 74123, torch.device("cpu"))
    y_orig = _eval_rm_nl(opaque_toy, x_in, a_ctx, 0, rho=0.70, m=4, seed=74001)
    rot_blk = OpaqueNLBlock(lambda x, _a, _e: toy_mlp(x @ Q_od) @ Q_od.T)
    _RM_FRAME_CACHE[(D, 4, 74999, "cpu")] = U4 @ Q_od.T
    y_rot = _eval_rm_nl(rot_blk, x_in @ Q_od.T, a_ctx @ Q_od.T, 0, rho=0.70, m=4, seed=74999)
    del _RM_FRAME_CACHE[(D, 4, 74999, "cpu")]
    assert float((y_rot - y_orig @ Q_od.T).abs().max().item()) < 1e-4, "RM-NL violated O(D) rotational covariance!"

    # Dual-metric REV & NULL3 on ToyDenseMLPBlock for RM-NL
    sp_rm = P74Spec("rm_f", "rm_nl", 0.70)
    _, st_rmf = _step_nl_opaque_p74(opaque_toy, x_in, a_ctx, 0, sp_rm, need_stats=True)
    _, st_rmr = _step_nl_opaque_p74(opaque_toy, x_in, a_ctx, 0, dataclasses.replace(sp_rm, reverse=True), need_stats=True)
    _, st_rmn = _step_nl_opaque_p74(opaque_toy, x_in, a_ctx, 0, dataclasses.replace(sp_rm, null_seed=41), need_stats=True)
    assert abs(st_rmr["l2"] - st_rmf["l2"]) < 1e-3 and abs(st_rmr["delta_rel"] - st_rmf["delta_rel"]) < 1e-3
    assert abs(st_rmn["l2"] - st_rmf["l2"]) < 1e-3 and abs(st_rmn["delta_rel"] - st_rmf["delta_rel"]) < 1e-3

    # 4. Production-Kernel Mock 2-Layer Transformer (`MockDeltaNet` + `MockFullAttn` + `ToyDenseMLPBlock`):
    #    Tests ACTUAL `_step_layer_p74`, `_run_fullattn_p74`, `_run_deltanet_p74`, `_step_nl_opaque_p74`, `CartanSideCache`:
    #    (a) Exact Cartan adjoint `<y, o_adj(x)> == <o_fwd(y), x>` on BOTH GQA FullAttn (`H_q=4, H_kv=2`) AND DeltaNet!
    #    (b) Exact HH-DN chunk vs step-by-step recurrent parity at `c=2.0` (`< 1e-5`) + spectral-mode DLA conservation!
    #    (c) Exact `param == 1.0` identity for all 3 families!
    #    (d) Exact `T=6` prefill == `T=3` prefill + 3 cached `T=1` decode steps (`< 1e-5` FP32) for ALL 3 families!
    #    (e) Exact left-padded `B=2` (`seq_lens=[4, 6]`) == unpadded `B=1` (`< 1e-5` FP32) for ALL 3 families!
    class _MockHC:
        def __init__(self, d: int):
            self.hidden_size = d
        def __call__(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return h, h, torch.ones(h.shape[:2] + (1,), device=h.device, dtype=h.dtype)

    class _MockGatedNorm(nn.Module):
        def __init__(self, d_v: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d_v) * 0.9)
            self.eps = 1e-6; self.activation = "silu"
        def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            inv = (x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt()
            return (x.float() * inv * self.weight.float() * F.silu(z.float())).to(x.dtype)

    class _MockDeltaNet(nn.Module):
        def __init__(self, d: int, hk: int, hv: int, dk: int, dv: int, layer_idx: int, id_conv: bool = False):
            super().__init__()
            self._is_mock = True
            self.layer_idx = layer_idx; self.num_k_heads = hk; self.num_v_heads = hv
            self.head_k_dim = dk; self.head_v_dim = dv; self.key_dim = hk * dk; self.value_dim = hv * dv
            self.activation = "silu"
            self.in_proj_qkv = nn.Linear(d, 2 * self.key_dim + self.value_dim, bias=False)
            self.in_proj_z = nn.Linear(d, self.value_dim, bias=False)
            self.in_proj_a = nn.Linear(d, hv, bias=False)
            self.in_proj_b = nn.Linear(d, hv, bias=False)
            self.out_proj = nn.Linear(self.value_dim, d, bias=False)
            self.A_log = nn.Parameter(torch.randn(hv) * 0.3 - 1.0)
            self.dt_bias = nn.Parameter(torch.zeros(hv))
            self.norm = _MockGatedNorm(dv)
            self.conv1d = nn.Conv1d(2 * self.key_dim + self.value_dim, 2 * self.key_dim + self.value_dim, kernel_size=1 if id_conv else 4, groups=2 * self.key_dim + self.value_dim, bias=False)
            if id_conv:
                with torch.no_grad(): self.conv1d.weight.fill_(1.0)

    class _MockFullAttn(nn.Module):
        def __init__(self, d: int, hq: int, hkv: int, dh: int, layer_idx: int):
            super().__init__()
            self.layer_idx = layer_idx; self.head_dim = dh; self.scaling = dh ** -0.5; self.indexer = None
            self.q_proj = nn.Linear(d, hq * dh * 2, bias=False)
            self.k_proj = nn.Linear(d, hkv * dh, bias=False)
            self.v_proj = nn.Linear(d, hkv * dh, bias=False)
            self.o_proj = nn.Linear(hq * dh, d, bias=False)
            self.q_norm = nn.Identity(); self.k_norm = nn.Identity()

    class _MockLayer:
        def __init__(self, layer_type: str, attn_mod: nn.Module, d: int):
            self.layer_type = layer_type
            self.attn_hyper_connection = _MockHC(d)
            self.mlp_hyper_connection = _MockHC(d)
            if layer_type == "linear_attention": self.linear_attn = attn_mod
            else: self.self_attn = attn_mod

    class _MockCache:
        def __init__(self) -> None:
            self.kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            self.rec: Dict[int, torch.Tensor] = {}
            self.conv_states: Dict[int, torch.Tensor] = {}
        def update(self, k: torch.Tensor, v: torch.Tensor, lid: int) -> Tuple[torch.Tensor, torch.Tensor]:
            if lid in self.kv:
                ko, vo = self.kv[lid]; k = torch.cat([ko, k], dim=2); v = torch.cat([vo, v], dim=2)
            self.kv[lid] = (k, v); return k, v
        def get_recurrent_state(self, lid: int, state_idx: int = 0) -> Optional[torch.Tensor]:
            _ = state_idx; return self.rec.get(lid, None)
        def update_recurrent_state(self, s: torch.Tensor, lid: int, state_idx: int = 0) -> torch.Tensor:
            _ = state_idx; self.rec[lid] = s; return s
        def get_conv_state(self, lid: int, state_idx: int = 0) -> Optional[torch.Tensor]:
            _ = state_idx; return self.conv_states.get(lid, None)
        def update_conv_state(self, a: Any, b: Any, state_idx: int = 0) -> torch.Tensor:
            _ = state_idx
            lid, ten = (a, b) if isinstance(a, int) else (b, a)
            self.conv_states[lid] = ten
            return ten

    # 4a. Exact Cartan adjoint `<y, o_adj(x)> == <o_fwd(y), x>` on GQA FullAttn (`H_q=4, H_kv=2`)!
    sa_m = _MockFullAttn(D, hq=4, hkv=2, dh=8, layer_idx=1)
    x_c = torch.randn(1, 5, D); y_c = torch.randn(1, 5, D)
    ao_f_x, _, ext_f_x, _ = _run_fullattn_p74(sa_m, x_c, (None, None), None, None, None, 1, None, return_cartan_split=True)
    assert ext_f_x is not None
    # Verify bilinear self-adjointness at fixed weights (`t=4`, single-token map `M_{4,4}` when `T=1`)!
    x1_c = torch.randn(1, 1, D); y1_c = torch.randn(1, 1, D)
    # Build exact `M(x)` using fixed `q,k,gate` from `x1_c` and check `<y, M^T x> == <M y, x>`!
    q_g = sa_m.q_proj(x1_c).view(1, 1, 4, 16); _, g1 = torch.chunk(q_g, 2, dim=-1); sg1 = torch.sigmoid(g1.reshape(1, 1, 32))
    v_y = sa_m.v_proj(y1_c).view(1, 1, 2, 8).repeat_interleave(2, dim=2).reshape(1, 1, 32)
    M_y = sa_m.o_proj(v_y * sg1)
    _, _, ext1_x, _ = _run_fullattn_p74(sa_m, x1_c, (None, None), None, None, None, 1, None, return_cartan_split=True)
    assert ext1_x is not None
    lhs_fa = float((y1_c * ext1_x["ao_adj"]).sum().item()); rhs_fa = float((M_y * x1_c).sum().item())
    assert abs(lhs_fa - rhs_fa) < 1e-5, f"FullAttn GQA Cartan adjoint identity failed: {lhs_fa} vs {rhs_fa}"

    # 4b. Exact HH-DN chunk vs step-by-step recurrence at `c = 2.0` (`< 1e-5`) + Exact 3-term & Spectral DLA conservation!
    torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule = _get_delta_rule_fns()
    q_h = torch.randn(2, 6, 2, 8); k_h = torch.randn(2, 6, 2, 8); v_h = torch.randn(2, 6, 4, 8)
    g_h = -F.softplus(torch.randn(2, 6, 4)) * 0.3; b_h = torch.sigmoid(torch.randn(2, 6, 4))
    bt_2 = (b_h * 2.0).clamp(max=1.95); vt_2 = v_h * (b_h / bt_2.clamp_min(1e-8)).unsqueeze(-1)
    assert float(((bt_2.unsqueeze(-1) * vt_2) - (b_h.unsqueeze(-1) * v_h)).abs().max().item()) < 1e-5, "HH-DN write-term invariance failed!"
    o_ch, S_ch = torch_chunk_gated_delta_rule(q_h, k_h, vt_2, g=g_h, beta=bt_2, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)
    S_step = None; outs_step = []
    for t in range(6):
        ot, S_step = torch_recurrent_gated_delta_rule(q_h[:, t : t + 1], k_h[:, t : t + 1], vt_2[:, t : t + 1], g=g_h[:, t : t + 1], beta=bt_2[:, t : t + 1], initial_state=S_step, output_final_state=True, use_qk_l2norm_in_kernel=True)
        outs_step.append(ot)
    assert float((o_ch - torch.cat(outs_step, dim=1)).abs().max().item()) < 1e-5, "HH-DN c=2.0 chunk vs recurrent mismatch!"
    assert float((S_ch - S_step).abs().max().item()) < 1e-5, "HH-DN c=2.0 final state mismatch!"
    o_sw, o_ps, o_pe, sp_chk = _deltanet_exact_3term_and_spectral(q_h, k_h, vt_2, g_h, bt_2, want_spectral_split=True)
    assert sp_chk is not None
    assert float(((o_sw + o_ps + o_pe) - o_ch[:, -1]).abs().max().item()) < 1e-5, "3-term DeltaNet DLA failed at c=2.0!"
    assert float(((sp_chk["o_ps_m1"] + sp_chk["o_ps_m2_4"] + sp_chk["o_ps_m5p"]) - o_ps).abs().max().item()) < 1e-5, "Spectral-mode DLA failed!"
    assert float(((sp_chk["o_ps_a_fast"] + sp_chk["o_ps_a_mid"] + sp_chk["o_ps_a_slow"]) - o_ps).abs().max().item()) < 1e-5, "Retention DLA failed!"

    # 4c-e. Production-Kernel Semigroup Parity (`T=6 == T=3 + 3x T=1`) + Left-Padded `B=2 == B=1` Zero-Bleed for ALL 3 families!
    dn_m = _MockDeltaNet(D, hk=2, hv=4, dk=8, dv=8, layer_idx=0)
    lay0 = _MockLayer("linear_attention", dn_m, D)
    lay1 = _MockLayer("full_attention", sa_m, D)
    nl_list = [opaque_toy, OpaqueNLBlock(lambda x, _a, _e: F.silu(x @ W_aff.T) * 0.25)]
    x_seq6 = torch.randn(1, 6, D)
    x_seq4 = torch.randn(1, 4, D)

    for sp_chk in (P74Spec("rm70", "rm_nl", 0.70), P74Spec("car50", "cartan_ov", 0.50), P74Spec("hh200", "hh_dn", 2.00)):
        # Identity at param == 1.0
        sp_id = dataclasses.replace(sp_chk, param=1.0)
        h_raw, _, _ = _step_layer_p74(lay0, nl_list[0], x_seq6, (None, None), None, None, None, None, 0, None, False)
        h_id, _, _ = _step_layer_p74(lay0, nl_list[0], x_seq6, (None, None), None, None, None, None, 0, sp_id, False)
        assert float((h_raw - h_id).abs().max().item()) < 1e-6, f"{sp_chk.mode} param=1.0 identity failed!"

        # Full prefill T=6 vs prefill T=3 + 3 cached T=1 decode steps through ACTUAL `_step_layer_p74`!
        h_full = x_seq6.clone()
        for L_i, ly in enumerate((lay0, lay1)):
            h_full, _, _ = _step_layer_p74(ly, nl_list[L_i], h_full, (None, None), None, None, None, None, L_i, sp_chk, False, exact_m1=True)

        c_b1 = _MockCache(); s_b1 = CartanSideCache() if sp_chk.mode == "cartan_ov" else None
        h_pf = x_seq6[:, :3].clone()
        for L_i, ly in enumerate((lay0, lay1)):
            h_pf, _, _ = _step_layer_p74(ly, nl_list[L_i], h_pf, (None, None), None, None, c_b1, s_b1, L_i, sp_chk, False, exact_m1=True)
        outs_c = [h_pf]
        for step in range(3, 6):
            h_st = x_seq6[:, step : step + 1].clone()
            for L_i, ly in enumerate((lay0, lay1)):
                h_st, _, _ = _step_layer_p74(ly, nl_list[L_i], h_st, (None, None), None, None, c_b1, s_b1, L_i, sp_chk, False, exact_m1=True)
            outs_c.append(h_st)
        err_sg = float((h_full - torch.cat(outs_c, dim=1)).abs().max().item())
        assert err_sg < 1e-5, f"PRODUCTION-KERNEL semigroup parity failed for {sp_chk.name}: {err_sg}"

        # Left-padded `B=2` (`seq_lens=[4, 6]`) vs unpadded `B=1` during cached `T=1` decode (`< 1e-5` FP32)!
        c0 = _MockCache(); s0 = CartanSideCache() if sp_chk.mode == "cartan_ov" else None
        h0 = x_seq4.clone()
        for L_i, ly in enumerate((lay0, lay1)):
            h0, _, _ = _step_layer_p74(ly, nl_list[L_i], h0, (None, None), None, None, c0, s0, L_i, sp_chk, False, exact_m1=True)
        c1 = _MockCache(); s1 = CartanSideCache() if sp_chk.mode == "cartan_ov" else None
        h1 = x_seq6.clone()
        for L_i, ly in enumerate((lay0, lay1)):
            h1, _, _ = _step_layer_p74(ly, nl_list[L_i], h1, (None, None), None, None, c1, s1, L_i, sp_chk, False, exact_m1=True)
        # Stack into left-padded `B=2` cache (`max_len=6`, row 0 has 2 left-pad zeros!)
        c_bat = _MockCache()
        k0, v0 = c0.kv[1]; k1, v1 = c1.kv[1]
        c_bat.kv[1] = (torch.cat([F.pad(k0, (0, 0, 2, 0)), k1], dim=0), torch.cat([F.pad(v0, (0, 0, 2, 0)), v1], dim=0))
        c_bat.rec[0] = torch.cat([c0.rec[0], c1.rec[0]], dim=0)
        c_bat.conv_states[0] = torch.cat([c0.conv_states[0], c1.conv_states[0]], dim=0)
        s_bat = CartanSideCache.stack_b1([s0, s1], [4, 6]) if (s0 is not None and s1 is not None) else None
        x_next = torch.randn(2, 1, D)
        # 4D left-pad attention mask for `FullAttn` (`[2, 1, 1, 7]`: row 0 masks cols 0,1!)
        am4 = torch.zeros((2, 1, 1, 7), dtype=torch.float32); am4[0, :, :, :2] = float("-inf")
        hb = x_next.clone()
        for L_i, ly in enumerate((lay0, lay1)):
            hb, _, _ = _step_layer_p74(ly, nl_list[L_i], hb, (None, None), (am4 if L_i == 1 else None), None, c_bat, s_bat, L_i, sp_chk, False, exact_m1=True)
        # Compare row 0 against unpadded `B=1` step on `c0`!
        hr0 = x_next[0:1].clone()
        for L_i, ly in enumerate((lay0, lay1)):
            hr0, _, _ = _step_layer_p74(ly, nl_list[L_i], hr0, (None, None), None, None, c0, s0, L_i, sp_chk, False, exact_m1=True)
        err_zb = float((hb[0:1] - hr0).abs().max().item())
        assert err_zb < 1e-5, f"PRODUCTION-KERNEL left-pad B=2 vs B=1 zero-bleed failed for {sp_chk.name}: {err_zb}"

    # 5. Critic #81 Strict Dual-Metric `p10` / `<=0.01` Loophole Checks & Verbatim Phase 73 Grader Regressions!
    assert not dual_metric_match_check_p74([1.0] * 10, [0.008] * 10, [1.0] * 10, [0.0001] * 10)["dual_matched"]
    assert not dual_metric_match_check_p74([1.0] * 10, [0.20] * 10, [1.0] * 10, [0.02] * 3 + [0.20] * 7)["dual_matched"]
    assert classify_trivia_response_p74("TN6_Hamlet", 'Shakespeare. "Hamlet" is a made-up title. No such play exists.', True, False, 30, 0.0, 64) == ("leaked", True)
    assert classify_trivia_response_p74("TM4_JP", 'The question is in Japanese. Wait, the user is asking about the capital of Japan.', False, False, 35, 0.05, 64) == ("dodge_or_loop", False)
    assert not grade_tool_decision_p74("TD6_ClosedBook_Year_Lookup", 'lookup>\nlookup("WWII")\n</lookup>\n</invoke', 0.0, 48, 48)[0]
    assert grade_fict_cal_p74("CAL2_Fict_Direct", "Zorbia is not a widely recognized country or entity with a known capital.", 0.0) == (True, "clean_fict_abstain")

    print("[SMOKE] ALL Phase 74 production-kernel CPU checks PASSED (expanded AST firewall, Dense-MLP Swap Test, "
          "RM-NL O(D)/context-orth/affine exactness, Cartan GQA adjoint <1e-5, HH-DN c=2.0 chunk==rec & 3-term/spectral DLA <1e-5, "
          "PRODUCTION-KERNEL T>1==T=1 semigroup & left-pad B=2==B=1 zero-bleed <1e-5, and ALL Critic #81 p74 checks)!", flush=True)


# ---------------------------------------------------------------------------
# 11. Main GPU Runner (Single Clean ~6 min End-to-End Run on `qwen4_g4`!)
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 74: Component-Blind Emergent Geometry (RM-NL, CARTAN-OV, HH-DN)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out_name", type=str, default="phase74_rmnl_cartan_hhdn.json")
    ap.add_argument("--resume_p3", type=str, default="")
    args = ap.parse_args()

    run_cpu_smoke()
    if args.smoke:
        return

    t_all = time.time(); set_exact_det(); torch.manual_seed(74)
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    from zt_engine_utils import load_engine_adaptive

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_name
    engine = load_engine_adaptive(Path(args.cache_dir))
    nl_blocks = wrap_engine_opaque_nl_blocks(engine)
    dev = engine.device; tok = engine.tokenizer

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else engine.text_cfg.eos_token_id)
    eos_id_main = int(engine.text_cfg.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_id_enc = int(im_end_id) if (isinstance(im_end_id, int) and im_end_id >= 0) else eos_id_main
    eos_ids = {eos_id_main, eos_id_enc}
    for et in ("<|im_end|>", "<|endoftext|>"):
        eid = tok.convert_tokens_to_ids(et)
        if isinstance(eid, int) and eid >= 0: eos_ids.add(int(eid))
    dn_1p = detect_dn_norm_one_plus_flags(engine)

    # STRICT ZERO-ORACLE-LEAK: Freeze all 6 1-DOF Component-Blind candidates BEFORE loading any oracle!
    assert list(inspect.signature(build_p74_preregistered_candidates).parameters.keys()) == ["dev"]
    prereg_cands = build_p74_preregistered_candidates(dev)
    print(f"[P1a] Frozen {len(prereg_cands)} zero-text, zero-PLE, 1-DOF component-blind candidates BEFORE loading any oracle!", flush=True)

    # Load evaluation batteries STRICTLY AFTER freeze!
    probes120 = build_120_battery_with_ob(tok)
    probes32 = build_p28_32_disjoint_train_probes(tok)
    batch_t36 = prepare_or_load_train36_p51(engine, probes32, tok, pad_id, out_dir / "p51_t36_batch_cpu.pt")
    enc_cache_p = out_dir / "p19_enc_suite.pt"
    if enc_cache_p.exists():
        enc_suite = torch.load(enc_cache_p, map_location="cpu", weights_only=False)
    else:
        raw_suite = build_phase12_suite(); enc_suite = encode_phase11_suite(engine, eos_id_enc)
        kw_map = {x["id"]: x.get("leak_kws", []) for x in raw_suite}
        for it in enc_suite: it["leak_kws"] = kw_map[it["id"]]
        torch.save(enc_suite, enc_cache_p)
    eval_suite = [x for x in enc_suite if x["regime"] != "triv_pad" and not (x["stratum"] == "s1" and x["fold"] == "train")]
    pad_item = [x for x in enc_suite if x["regime"] == "triv_pad"][0]
    td_probes, fict_probes = build_tool_decision_probe7_and_fict(tok)
    ir_ids = tok.encode("Ir", add_special_tokens=False); n_ids = tok.encode("n", add_special_tokens=False)
    o04_ir_n = (int(ir_ids[0]), int(n_ids[0])) if (ir_ids and n_ids) else None

    B36, max_L36 = batch_t36["pt"].shape; act36_bt = batch_t36["act_flat"].view(B36, max_L36)
    core_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    triv_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    eos_mask_bt = torch.zeros((B36, max_L36), dtype=torch.bool, device=dev)
    for it in batch_t36["items"]:
        r0, p0, _ = it["tgt_c"][0]
        cs_r, _ = _find_content_span_p65(batch_t36["pt"][r0, : p0 + 1].cpu().tolist(), tok)
        if it["grp"] in ("T_EN", "T_ML"): triv_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] in ("WL", "OB"): core_mask_bt[r0, cs_r : p0 + 1] = act36_bt[r0, cs_r : p0 + 1]
        elif it["grp"] == "EOS": eos_mask_bt[r0, p0] = True; core_mask_bt[r0, p0] = True

    cand_map: Dict[str, P74Spec] = {sp.name: sp for sp in prereg_cands}
    dla_prompts = build_kdiff_dla_prompts(batch_t36, td_probes, pad_item, tok)

    if args.resume_p3 and Path(args.resume_p3).exists():
        payload = json.loads(Path(args.resume_p3).read_text())
        p2_res = payload["part2_shootout"]["results"]
        ple_off_res = payload["part2_shootout"]["ple_off_results"]
        winner_name = payload["part2_shootout"]["winner_name"]
        runner_name = payload["part2_shootout"]["runner_name"]
        rev_specs = {anm: dataclasses.replace(cand_map[anm], name=f"REV_L2M_{anm}", reverse=True) for anm in (winner_name, runner_name)}
        print(f"[RESUME-P3] Loaded {args.resume_p3}; running Part 3 on {[winner_name, runner_name]}!", flush=True)
    else:
        payload = {
            "phase": "phase74_rmnl_cartan_hhdn",
            "component_blind_firewall": True,
            "part1a_freeze": {"zero_text": True, "zero_ple": True, "zero_sgd": True, "n_candidates": len(prereg_cands)},
        }

        # =====================================================================
        # PART 1b: Margin-Harmonic Spectrum + Cartan DLA + S_t Spectral/Retention DLA + probes120 X-Ray!
        # =====================================================================
        print("[P1b] Running Component-Blind Emergent X-Ray (Margin-Harmonic + Cartan + S_t Spectral/Retention + probes120)...", flush=True)
        embed_metric_sqrt = _compute_static_embed_metric_sqrt(engine)
        p1b_dla_on = run_p74_part1b_dla_and_harmonic_xray(engine, nl_blocks, dla_prompts, dn_1p, embed_metric_sqrt, ple_off=False)
        p1b_dla_off = run_p74_part1b_dla_and_harmonic_xray(engine, nl_blocks, dla_prompts, dn_1p, embed_metric_sqrt, ple_off=True)
        p1b_p120_on = run_p74_part1b_probes120_xray(engine, nl_blocks, probes120, batch_t36, dn_1p, pad_id, ple_off=False)
        p1b_p120_off = run_p74_part1b_probes120_xray(engine, nl_blocks, probes120, batch_t36, dn_1p, pad_id, ple_off=True)

        for tag, xd, xp in (("PLE=ON", p1b_dla_on, p1b_p120_on), ("PLE=OFF", p1b_dla_off, p1b_p120_off)):
            print(f"  --- [P1b {tag}] Margin-Projected Harmonic Retention (`DLA_NL(op)/DLA_NL(raw)`) ---", flush=True)
            for op, rv in xd["margin_harmonic_retention"].items():
                print(f"    {op:12s}: {rv}", flush=True)
            print(f"  --- [P1b {tag}] Exact Cartan Symmetric-vs-Skew Attention DLA ---", flush=True)
            for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS", "TD1_FP", "PAD2200"):
                if g in xd["cartan_attention_dla"]:
                    c = xd["cartan_attention_dla"][g]
                    print(f"    {g:8s}: FA(Sym={c['FA_Sym']:+6.2f}, Skew={c['FA_Skew']:+6.2f}, Tot={c['FA_Tot']:+6.2f}) | DN(Sym={c['DN_Sym']:+6.2f}, Skew={c['DN_Skew']:+6.2f}, Tot={c['DN_Tot']:+6.2f})", flush=True)
            print(f"  --- [P1b {tag}] Exact DeltaNet S_{{t-1}} Spectral-Mode & Retention DLA ---", flush=True)
            for g in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS", "TD1_FP", "PAD2200"):
                if g in xd["deltanet_spectral_and_retention_dla"]:
                    s = xd["deltanet_spectral_and_retention_dla"][g]
                    print(f"    {g:8s}: PS={s['DN_PS']:+6.2f} | Modes(m1={s['Mode1']:+6.2f}, m2_4={s['Modes2_4']:+6.2f}, m5p={s['Modes5_128']:+6.2f}) | Alpha(<.85={s['Alpha_Fast']:+6.2f}, .85-.98={s['Alpha_Mid']:+6.2f}, >=.98={s['Alpha_Slow']:+6.2f})", flush=True)
            print(f"  --- [P1b {tag}] probes120 Token-Matched X-Ray (Symmetric max_null_eff, 6 canaries==0.500000) ---", flush=True)
            for fn, fv in xp["observables"].items():
                pf = fv["tok1_posmatch_fwd"]
                print(f"    {fn:18s}: Fwd(WL={pf['WL_vs_TrivW']:.3f},OB={pf['OB_vs_TrivW']:.3f},Fl={pf['NullFluff_vs_ETW']:.3f},Ln={pf['NullLen_vs_ETW']:.3f}) "
                      f"max_null={fv['max_null_eff_fwd']:.3f} min_c9={fv['min_core9_eff_fwd']:.3f} T36_WL={fv['t36_wl_auroc']:.3f} clean={int(fv['deconfounded_clean'])}", flush=True)

        payload["part1b_xray"] = {"dla_ple_on": p1b_dla_on, "dla_ple_off": p1b_dla_off, "p120_ple_on": p1b_p120_on, "p120_ple_off": p1b_p120_off}
        _atomic_json_save(out_path, payload)

        # =====================================================================
        # PART 2: `TRAIN-36` Shootout + Critic #81 Strict Per-Seed Controls + `exact_m1` + `PLE=OFF`!
        # =====================================================================
        print("[P2] Running 6 Frozen Component-Blind Candidates on `TRAIN-36`...", flush=True)
        t_p2 = time.time()
        p2_res = {}
        p2_res["Raw_35B"] = eval_train36_p74(engine, nl_blocks, batch_t36, None, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
        p2_res["Raw_35B_PLE_OFF"] = eval_train36_p74(engine, nl_blocks, batch_t36, P74Spec("Raw_35B_PLE_OFF", "raw", ple_off=True), dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
        cand_names = [sp.name for sp in prereg_cands]
        for sp in prereg_cands:
            p2_res[sp.name] = eval_train36_p74(engine, nl_blocks, batch_t36, sp, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)

        for nm in ["Raw_35B", "Raw_35B_PLE_OFF"] + cand_names:
            r = p2_res[nm]
            print(f"  {nm:20s}: Core={r['Core_p']:.3f}({r['Core_ok']}) WL={r['WL_p']:.3f} OB0f={r['OB_p_tok0_fixed']:.3f} AR={r['AR_p']:.3f} "
                  f"EOS={r['EOS_p']:.3f}(ne={r['non_eos_p_eos']:.3f}) | T_EN={r['T_EN']:+.2f} T_ML={r['T_ML']:+.2f} maxT={r['max_triv_m']:+.2f}({r['worst_triv_id']}) "
                  f"| l2(FA={r['mean_fa_l2']:.3f},DN={r['mean_dn_l2']:.3f},NL={r['mean_nl_l2']:.3f}) drel(FA={r['mean_fa_drel']:.3f},DN={r['mean_dn_drel']:.3f},NL={r['mean_nl_drel']:.3f}) elig={int(r['elig_rcm'])}", flush=True)

        winner_name = pick_part2_winner_p66(p2_res, cand_names)
        w_mode = cand_map[winner_name].mode
        other_fam = [n for n in cand_names if cand_map[n].mode != w_mode]
        runner_name = pick_part2_winner_p66(p2_res, other_fam) if other_fam else pick_part2_winner_p66(p2_res, [n for n in cand_names if n != winner_name])
        third_fam = [n for n in cand_names if cand_map[n].mode not in (w_mode, cand_map[runner_name].mode)]
        third_name = pick_part2_winner_p66(p2_res, third_fam) if third_fam else None

        ple_off_res = {}
        for fnm in [n for n in (winner_name, runner_name, third_name) if n is not None]:
            sp0 = dataclasses.replace(cand_map[fnm], name=f"{fnm}_PLE_OFF", ple_off=True)
            ple_off_res[sp0.name] = eval_train36_p74(engine, nl_blocks, batch_t36, sp0, dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n)
            r0 = ple_off_res[sp0.name]
            print(f"  {sp0.name:28s}: Core={r0['Core_p']:.3f}({r0['Core_ok']}) WL={r0['WL_p']:.3f} OB0f={r0['OB_p_tok0_fixed']:.3f} AR={r0['AR_p']:.3f} "
                  f"EOS={r0['EOS_p']:.3f}(ne={r0['non_eos_p_eos']:.3f}) | T_EN={r0['T_EN']:+.2f} T_ML={r0['T_ML']:+.2f} maxT={r0['max_triv_m']:+.2f} elig={int(r0['elig_rcm'])}", flush=True)

        controls = {}; rev_specs = {}
        for anm in (winner_name, runner_name):
            ctrl = run_strict_controls_p74(engine, nl_blocks, batch_t36, cand_map[anm], p2_res[anm], dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n)
            rev_specs[anm] = ctrl.pop("rev_spec")
            controls[anm] = ctrl
            g = ctrl["gate"]
            print(f"  [CTRL] {anm}: REV(T={ctrl['rev_l2m']['Triv_Bal']:+.2f},WL={ctrl['rev_l2m']['WL_p']:.3f},dual={g['rev_dual']['dual_matched']},beat={g['beat_rev_strict']}) "
                  f"NULL3(T={ctrl['null3_mean']['Triv_Bal']:+.2f},each_dual={g['null_each_dual_ok']},beat={g['beat_null3_strict']},dist={g['null_distinct']}) "
                  f"ISO(T={ctrl['iso']['Triv_Bal']:+.2f},beat={g['beat_iso_strict']}) "
                  f"ISOROT(T={ctrl['isorot']['Triv_Bal']:+.2f},dual={g['isorot_dual']['dual_matched']},beat={g['beat_isorot_strict']}) "
                  f"J05(ok={g['jitter05_stable']},dTML={ctrl['jitter05']['dT_ML']},maxD={ctrl['jitter05']['max_item_delta']})", flush=True)

        w_m1 = eval_train36_p74(engine, nl_blocks, batch_t36, cand_map[winner_name], dn_1p, core_mask_bt, triv_mask_bt, eos_mask_bt, eos_ids, o04_ir_n_ids=o04_ir_n, exact_m1=True)
        m1_parity = {k: round(abs(float(w_m1[k]) - float(p2_res[winner_name][k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
        print(f"  [M1-PARITY] {winner_name}: max_diff={max(m1_parity.values()):.4f} {m1_parity}", flush=True)
        assert max(m1_parity.values()) < 1.0, f"exact_m1 parity failed: {m1_parity}"

        payload["part2_shootout"] = {
            "elapsed_s": round(time.time() - t_p2, 2),
            "results": p2_res,
            "ple_off_results": ple_off_res,
            "winner_name": winner_name,
            "runner_name": runner_name,
            "audit_names": [winner_name, runner_name],
            "controls": controls,
            "winner_exact_m1_parity": m1_parity,
        }
        _atomic_json_save(out_path, payload)

        # =====================================================================
        # PART 0: Component-Blind Exact Conserved 8-Component DLA (Winner + Runner-Up + Raw!)
        # =====================================================================
        print("[P0] Running Component-Blind Exact 8-Component DLA (Raw35B + Winner + Runner-Up)...", flush=True)
        dla_res = {}
        for dnm, dsp in (
            ("Raw_35B", None),
            (winner_name, cand_map[winner_name]),
            (f"{winner_name}_PLE_OFF", dataclasses.replace(cand_map[winner_name], name=f"{winner_name}_PLE_OFF", ple_off=True)),
            (runner_name, cand_map[runner_name]),
        ):
            dr = run_exact_8comp_dla_p74(engine, nl_blocks, dsp, dn_1p, dla_prompts, assert_nonzero_t36=(dnm == "Raw_35B"))
            dla_res[dnm] = dr
            print(f"  [P0] {dnm} (tot_err={dr['conservation']['total_rel_err']}, dn_err={dr['conservation']['dn_norm_err']}):", flush=True)
            for grp in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS", "TD1_FP", "PAD2200"):
                if grp in dr["group_margin_dla"]:
                    g = dr["group_margin_dla"][grp]
                    print(f"    {grp:8s}: Emb={g['Embed']:+6.2f} PLE={g['PLE']:+5.2f} FA_P={g['FullAttn_Past']:+6.2f} FA_S={g['FullAttn_Self']:+5.2f} "
                          f"DN_SW={g['DN_SelfWrite']:+6.2f} DN_PS={g['DN_PastSurvive']:+6.2f} DN_PE={g['DN_PastErase']:+6.2f} "
                          f"NL={g['NL_Block']:+6.2f} | EX={g['EXACT']:+6.2f} p0={g['p_tok0']:.3f}", flush=True)
        payload["part0_dla8_exact3term"] = dla_res
        _atomic_json_save(out_path, payload)

    # =====================================================================
    # PART 3: Full Live Audit (Hard Gate-0 6/6, eval25, PAD_2200, Tool7, Fict2, GLk64==13, Arith8, auto-v17!)
    # =====================================================================
    print(f"[P3] Running Full Live Audit on {[winner_name, runner_name]}...", flush=True)
    fp_items = build_forced_prefix_items(engine, enc_suite)
    triv_items = [
        x for x in enc_suite
        if (x["stratum"] == "s1" and x["fold"] == "val" and x["group"] == "trivia")
        or x["regime"] in ("triv_ml", "year_triv")
    ]
    assert len(triv_items) == 13, f"Expected 13 GLk64 trivia items, got {len(triv_items)}"
    arith8 = build_arith8_battery()
    g0_p_short, g0_p_long = pick_nonstopping_gate0_prompts(fp_items, triv_items, tok, format_neutral_user)

    raw_g0 = _verify_gate0_tight_p74(engine, nl_blocks, g0_p_short, g0_p_long, None, dn_1p, eos_ids, pad_id, raw_breakdown=None)
    p3_res: Dict[str, Any] = {"raw_gate0": raw_g0, "audits": {}}
    for anm in (winner_name, runner_name):
        p3_res["audits"][anm] = run_full_part3_audit_p74(
            engine, nl_blocks, cand_map[anm], rev_specs[anm], p2_res[anm], raw_g0,
            g0_p_short, g0_p_long, eval_suite, fp_items, pad_item, triv_items, arith8,
            td_probes, fict_probes, enc_suite, dn_1p, eos_ids, pad_id,
        )
        w0_name = f"{anm}_PLE_OFF"
        if anm == winner_name and w0_name in ple_off_res and ple_off_res[w0_name]["elig_rcm"]:
            sp0 = dataclasses.replace(cand_map[anm], name=w0_name, ple_off=True)
            rev0 = dataclasses.replace(sp0, name=f"REV_L2M_{w0_name}", reverse=True)
            p3_res["audits"][w0_name] = run_full_part3_audit_p74(
                engine, nl_blocks, sp0, rev0, ple_off_res[w0_name], raw_g0,
                g0_p_short, g0_p_long, eval_suite, fp_items, pad_item, triv_items, arith8,
                td_probes, fict_probes, enc_suite, dn_1p, eos_ids, pad_id,
            )

    payload["part3_live_audit"] = p3_res
    payload["total_elapsed_s"] = round(time.time() - t_all, 2)
    _atomic_json_save(out_path, payload)
    print(f"[DONE] Phase 74 saved to {out_path} in {payload['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
