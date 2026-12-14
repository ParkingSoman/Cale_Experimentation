#!/usr/bin/env python3
"""
Phase 84 — Aligned 2048-D Unwitnessed Recurrence Suppression
(`URS-D` Across-Depth Persistence vs. `URS-AW` Streaming Time-Recurrence)
Pure Unquantized BF16 (`PLE=OFF` PRIMARY + `PLE=ON` Diagnostic) on Blackwell `qwen4_g4`.

Strict Governance:
  - Zero-Text, Zero-SGD, Zero-Quantization, Zero-Oracle Freeze (`inspect.signature == ["dev"]`).
  - Hard Dense-MLP Swap 100% Identical (`OpaqueNLBlock` untouched; operates strictly on
    native residual trajectory `FinalMixer(h^(l))` and native `FullAttn` attention weights).
  - ALL 8 frozen candidates (+ diagnostics + cached controls) share ONE single 40-layer pass!
  - Exact linear 8-component DLA conservation (`< 0.01`) & exact `Gate-0` (`prompt_lens` + `compact`).
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from balanced_binding_eval import (  # noqa: E402
    _MockByteTokenizer,
    build_balanced_binding_suite,
    evaluate_balanced_binding,
    summarize_balanced_binding_rows,
    summarize_triple_1945_rows,
)
from bf16_fast_engine import (  # noqa: E402
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    _META_OPENERS,
    apply_isorot_vec,
    apply_norm_preserving_jitter05,
    assert_dense_mlp_firewall,
    atomic_json_save,
    calc_vec_metrics,
    compute_final_mixer_gain_vectorized,
    enforce_exact_det,
    final_mixer_vectorized,
    haar_ortho_layer,
    linear_m1_exact,
    match_target_l2_drel,
)

PHASE_TAG = "phase84_unwitnessed_recurrence_suppression"
SMOOTH_EPS2 = 2.0 ** -24  # Smooth C^inf unit norm floor: x / sqrt(||x||^2 + 2^-24)
CLIP_FLOOR = 2.0 ** -12   # Clipped floor used strictly for D0 verbatim 8192-D diagnostic


# ---------------------------------------------------------------------------
# 1. Exact Linear Algebra Core (Cholesky-Woodbury Resolvents, Zero-OOM, FP32/FP64)
# ---------------------------------------------------------------------------

def u_smooth(x: torch.Tensor) -> torch.Tensor:
    """Globally C^inf 4096-Lipschitz unit normalization: x / sqrt(||x||^2 + 2^-24)."""
    return x * torch.rsqrt(x.pow(2).sum(dim=-1, keepdim=True) + SMOOTH_EPS2)


def u_clip_diag(x: torch.Tensor) -> torch.Tensor:
    """Clipped unit normalization strictly for `D0` verbatim 8192-D diagnostic."""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(CLIP_FLOOR)


def apply_Q_from_cols(A: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Exact `(I_d + A A^T)^{-1} V` via FP32/FP64 Cholesky-Woodbury (zero `8192x8192` OOM!):
      - `A`: `[d, k]` (columns scaled by sqrt(weight))
      - `V`: `[d, m]` (supports applying identically to `h_fin` AND all 8 DLA vectors!)
    """
    d, k = int(A.shape[0]), int(A.shape[1])
    if k == 0:
        return V
    # Use k x k Woodbury whenever k <= d or k <= 512 (for d=8192, k=2275 -> 20 MiB vs 256 MiB!)
    if k <= 512 or (d > 2048 and k < d):
        eye_k = torch.eye(k, dtype=A.dtype, device=A.device)
        G = eye_k + (A.T @ A)
        L = torch.linalg.cholesky(G)
        sol = torch.cholesky_solve(A.T @ V, L)
        return V - (A @ sol)
    eye_d = torch.eye(d, dtype=A.dtype, device=A.device)
    S = eye_d + (A @ A.T)
    L = torch.linalg.cholesky(S)
    return torch.cholesky_solve(V, L)


def apply_C_from_cols(Z: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Exact `C V = (I_d - (I_d + Z Z^T)^{-1}) V = Z (I_K + Z^T Z)^{-1} Z^T V`:
      - `Z`: `[d, K]` (e.g. `K=39` for `URS-D` -> tiny `39x39` Cholesky!)
      - `V`: `[d, m]`
    """
    d, K = int(Z.shape[0]), int(Z.shape[1])
    if K == 0:
        return torch.zeros_like(V)
    if K <= 512 or (d > 2048 and K < d):
        eye_K = torch.eye(K, dtype=Z.dtype, device=Z.device)
        G = eye_K + (Z.T @ Z)
        L = torch.linalg.cholesky(G)
        sol = torch.cholesky_solve(Z.T @ V, L)
        return Z @ sol
    return V - apply_Q_from_cols(Z, V)


def apply_urs_operator(
    V: torch.Tensor,
    A_wit: Optional[torch.Tensor],
    Z_rec: torch.Tensor,
    norm_preserve: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Applies `M V = (I - Q C Q) V` to `V: [d, m]` where column 0 is `h_in` (`[d, 1]`).
    Returns `(V_out, V_con, scale_s)` where `V_out = scale_s * V_con` (exact linear DLA on cols 1..m-1!).
    """
    if int(Z_rec.shape[1]) == 0:
        return V.clone(), V.clone(), 1.0
    if A_wit is None or int(A_wit.shape[1]) == 0:
        qcq_v = apply_C_from_cols(Z_rec, V)
    else:
        q_v = apply_Q_from_cols(A_wit, V)
        c_qv = apply_C_from_cols(Z_rec, q_v)
        qcq_v = apply_Q_from_cols(A_wit, c_qv)
    V_con = V - qcq_v
    if not norm_preserve:
        return V_con, V_con, 1.0
    h_in_n = float(V[:, 0].norm().item())
    h_con_n = float(V_con[:, 0].norm().item())
    if h_in_n <= 1e-12:
        return V_con, V_con, 1.0
    s = h_in_n / (h_con_n + 1e-8)
    return V_con * s, V_con, float(s)


def build_streaming_centered_time_cols(
    r_seq: torch.Tensor,  # [t_past, d] unit vectors for positions 0 .. t-1
    gamma_y: float,
    uncentered: bool = False,
) -> torch.Tensor:
    """
    Builds scaled recurrence column matrix `Z [d, K]` for Track A (`URS-AW`):
      - `uncentered=False` (primary): streaming mean-centered `r_tilde_i = r_i - r_bar_{i-1}` for `i = 1..t-1`,
        scaled by `sqrt(gamma_y / max(t-1, 1))` (`K = max(t-1, 0)`).
      - `uncentered=True` (Critic 2 diag): exact second moment `r_i` for `i = 0..t-1`,
        scaled by `sqrt(gamma_y / max(t, 1))` (`K = t`).
    """
    t_past, d = int(r_seq.shape[0]), int(r_seq.shape[1])
    if uncentered:
        if t_past == 0:
            return r_seq.new_zeros((d, 0))
        return (r_seq * math.sqrt(float(gamma_y) / float(t_past))).T
    if t_past <= 1:
        return r_seq.new_zeros((d, 0))
    # Running mean r_bar_{i-1} = (1/i) sum_{j=0}^{i-1} r_j for i = 1..t_past-1 (strictly causal!)
    csum = torch.cumsum(r_seq[:-1], dim=0)
    denom = torch.arange(1, t_past, device=r_seq.device, dtype=r_seq.dtype).unsqueeze(-1)
    r_bar_prev = csum / denom
    r_tilde = r_seq[1:] - r_bar_prev  # [t_past - 1, d]
    K = t_past - 1
    return (r_tilde * math.sqrt(float(gamma_y) / float(K))).T


def build_depth_cols(
    z_layers: torch.Tensor,  # [R, d] unit vectors `z^(0) .. z^(R-1)`
    gamma_y: float,
    uncentered: bool = False,
) -> torch.Tensor:
    """
    Builds scaled depth-persistence column matrix `Z [d, R-1]` for Track B (`URS-D`):
      - `uncentered=False` (primary): `z_tilde^(l) = z^(l) - z^(0)` for `l = 1..R-1`.
      - `uncentered=True` (Critic 2 diag): `z^(l)` for `l = 1..R-1`.
    """
    R, d = int(z_layers.shape[0]), int(z_layers.shape[1])
    K = max(1, R - 1)
    if R <= 1:
        return z_layers.new_zeros((d, 0))
    diffs = z_layers[1:] if uncentered else (z_layers[1:] - z_layers[0:1])
    return (diffs * math.sqrt(float(gamma_y) / float(K))).T


def build_d0_8192_cols(
    h0_seq: torch.Tensor,   # [t+1, 8192]
    h40_seq: torch.Tensor,  # [t, 8192] (0 .. t-1)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Verbatim 8192-D `URS` (`prop_urs.md`) columns `(X_t, Y_t)` for diagnostic `P84_D0`."""
    X_t = u_clip_diag(h0_seq).T  # [8192, t+1]
    t_past = int(h40_seq.shape[0])
    if t_past <= 1:
        Y_t = h0_seq.new_zeros((int(h0_seq.shape[1]), 0))
    else:
        r_p = u_clip_diag(h40_seq)
        Y_t = ((r_p[1:] - r_p[:-1]) / math.sqrt(2.0)).T
    return X_t, Y_t


# ---------------------------------------------------------------------------
# 2. Pre-Registered Zero-Oracle Candidate Menu (`inspect.signature == ["dev"]`)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Phase84CandidateSpec:
    name: str
    track: str              # "urs_d", "urs_aw", "urs_d0_8192"
    witness: str            # "res", "wlm", "none", "h0_8192"
    gamma_x: float
    gamma_y: float
    norm_preserve: bool
    uncentered: bool = False
    role: str = ""
    is_diagnostic: bool = False


def build_frozen_candidates(dev: torch.device) -> List[Phase84CandidateSpec]:
    """
    PRE-REGISTERED ZERO-TEXT, ZERO-ORACLE FREEZE (`inspect.signature == ["dev"]`):
      8 official candidates + 3 free diagnostics (all evaluated from ONE shared 40-layer pass!).
    """
    _ = dev
    return [
        # --- Track B: URS-D (PRIMARY — Across-Depth Persistence, 39x39 Woodbury, 0 decode Y-state) ---
        Phase84CandidateSpec("P84_B1_URSD_RES_NP", "urs_d", "res", 16.0, 16.0, True, False, "Track B Primary (Iron-Law res witness, NP)"),
        Phase84CandidateSpec("P84_B2_URSD_RES_CON", "urs_d", "res", 16.0, 16.0, False, False, "Track B Contractive ablation"),
        Phase84CandidateSpec("P84_B0_URSD_NOWIT", "urs_d", "none", 0.0, 16.0, True, False, "Track B Q=I primary falsifier"),
        Phase84CandidateSpec("P84_B3_URSD_WLM_DIAG", "urs_d", "wlm", 16.0, 16.0, True, False, "Track B read-only W_lm witness diagnostic"),
        # --- Track A: URS-AW (Streaming Mean-Centered Time-Recurrence in R^2048) ---
        Phase84CandidateSpec("P84_A1_URSAW_RES_NP", "urs_aw", "res", 16.0, 16.0, True, False, "Track A Primary (streaming mean-centered, NP)"),
        Phase84CandidateSpec("P84_A2_URSAW_RES_CON", "urs_aw", "res", 16.0, 16.0, False, False, "Track A Contractive ablation"),
        Phase84CandidateSpec("P84_A0_URSAW_NOWIT", "urs_aw", "none", 0.0, 16.0, True, False, "Track A Q=I primary falsifier"),
        # --- Diagnostic: Verbatim 8192-D URS (`prop_urs.md`) ---
        Phase84CandidateSpec("P84_D0_URS_ORIG_8192_DIAG", "urs_d0_8192", "h0_8192", 1.0, 1.0, False, False, "Verbatim 8192-D URS diagnostic"),
        # --- Free Instant Diagnostics (same single pass, +0.3s total!) ---
        Phase84CandidateSpec("P84_B1_URSD_G1_DIAG", "urs_d", "res", 16.0, 1.0, True, False, "Free diag: URS-D gamma_y=1", is_diagnostic=True),
        Phase84CandidateSpec("P84_B1_URSD_UNCENT_DIAG", "urs_d", "res", 16.0, 16.0, True, True, "Free diag: Critic 2 uncentered depth 2nd moment", is_diagnostic=True),
        Phase84CandidateSpec("P84_A1_URSAW_UNCENT_DIAG", "urs_aw", "res", 16.0, 16.0, True, True, "Free diag: Critic 2 uncentered time 2nd moment", is_diagnostic=True),
    ]


# ---------------------------------------------------------------------------
# 3. Single-Pass Collector & Exact Streaming Live Hook (100% AST-Firewall Clean)
# ---------------------------------------------------------------------------

class SinglePassCollectorHook(OperatorHooks):
    """
    Read-only collector for ONE shared native 40-layer pass:
      - Collects head-averaged causal `FullAttn` weights `a_bar [B, T, T]` (FP32)
      - Collects `z_0 [B, T, D]` (`u_smooth(FinalMixer(h^(0)))`), `h0_4d [B, T, HC*D]` (BF16/FP32)
      - Collects `z_layers` ONLY at requested `(sel_rows, sel_poss)` `[N_sel, R, D]` FP32 (tiny VRAM!)
    """

    needs_fullattn_attn_mean: bool = True
    needs_layer_residuals: bool = True

    def __init__(
        self,
        sel_rows: Optional[torch.Tensor] = None,
        sel_poss: Optional[torch.Tensor] = None,
        keep_h0_4d: bool = True,
    ) -> None:
        self.name = "p84_collector"
        self.sel_rows = sel_rows
        self.sel_poss = sel_poss
        self.keep_h0_4d = bool(keep_h0_4d)
        self.reset()

    def reset(self) -> None:
        self.a_sum: Optional[torch.Tensor] = None
        self.n_fa: int = 0
        self.z0_all: Optional[torch.Tensor] = None
        self.h0_4d: Optional[torch.Tensor] = None
        self.z_sel_layers: List[torch.Tensor] = []

    def on_step_start(self, seq_ids: torch.Tensor, valid_mask: Optional[torch.Tensor], is_decode: bool = False) -> None:
        self.reset()

    def on_fullattn_attn_mean(self, L: int, a_mean: torch.Tensor) -> None:
        if self.a_sum is None:
            self.a_sum = a_mean.clone()
        else:
            self.a_sum = self.a_sum + a_mean
        self.n_fa += 1

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        if L == 0:
            if self.keep_h0_4d:
                self.h0_4d = h_4d.detach().clone()
            z0 = u_smooth(final_mixer_vectorized(final_mixer, h_4d, exact_m1=exact_m1).float())
            self.z0_all = z0
            if self.sel_rows is not None and self.sel_poss is not None:
                self.z_sel_layers.append(z0[self.sel_rows, self.sel_poss, :].clone())
            else:
                self.z_sel_layers.append(z0.clone())
        else:
            if self.sel_rows is not None and self.sel_poss is not None:
                h_sel = h_4d[self.sel_rows, self.sel_poss, :].unsqueeze(1)
                z_sel = u_smooth(final_mixer_vectorized(final_mixer, h_sel, exact_m1=exact_m1)[:, 0, :].float())
                self.z_sel_layers.append(z_sel)
            else:
                z_all = u_smooth(final_mixer_vectorized(final_mixer, h_4d, exact_m1=exact_m1).float())
                self.z_sel_layers.append(z_all)

    def get_a_bar(self) -> torch.Tensor:
        assert self.a_sum is not None and self.n_fa > 0
        return self.a_sum / float(self.n_fa)

    def get_z_layers_stacked(self) -> torch.Tensor:
        # Returns [N_sel, R, D] when sel_rows provided, else [B, T, R, D]
        if self.sel_rows is not None:
            return torch.stack(self.z_sel_layers, dim=1)
        return torch.stack(self.z_sel_layers, dim=2)


class Phase84LiveHooks(OperatorHooks):
    """
    Exact Streaming Online Implementation of ANY Phase 84 2048-D Candidate (`URS-D` or `URS-AW`):
      - Supports exact `B=N == B=1`, exact `T>1 == T=1`, `prompt_lens` external provenance,
        `compact(keep_t)` on ragged early EOS, and `snapshot_state()`/`restore_state()` for `PAD2200`!
      - Zero vocabulary lookup for `witness="res"` (100% Iron-Law pure residual!).
    """

    needs_fullattn_attn_mean: bool = True
    needs_layer_residuals: bool = True

    def __init__(
        self,
        spec: Phase84CandidateSpec,
        w_lm_weight: Optional[torch.Tensor] = None,
    ) -> None:
        assert spec.track in ("urs_d", "urs_aw"), f"LiveHooks expects 2048-D track, got {spec.track}"
        self.spec = spec
        self.name = spec.name
        self.w_lm_weight = w_lm_weight
        self.needs_fullattn_attn_mean = spec.witness != "none"
        self.needs_layer_residuals = (spec.track == "urs_d") or (spec.witness == "res")
        self._greedy_prefill_last_pos: Optional[torch.Tensor] = None

        # Per-step scratch
        self._is_decode: bool = False
        self._seq_ids: Optional[torch.Tensor] = None
        self._kv_valid: Optional[torch.Tensor] = None
        self._a_sum: Optional[torch.Tensor] = None
        self._n_fa: int = 0
        self._z_step_layers: List[torch.Tensor] = []

        # Persistent decode state (strictly per-row batch-aligned, compacted via `compact(keep_t)`)
        self._prompt_lens: Optional[torch.Tensor] = None  # [B]
        self._x_ext: Optional[torch.Tensor] = None        # [B, max_Lp, D] FP32
        self._r_hist_rows: List[torch.Tensor] = []        # List of [t_seen, D] FP32 (Track A only)

    def on_step_start(self, seq_ids: torch.Tensor, valid_mask: Optional[torch.Tensor], is_decode: bool = False) -> None:
        self._is_decode = bool(is_decode)
        self._seq_ids = seq_ids
        self._a_sum = None
        self._n_fa = 0
        self._z_step_layers = []
        if not self._is_decode:
            self._x_ext = None
            self._r_hist_rows = []

    def on_kv_mask(self, kv_valid_mask: torch.Tensor, prompt_lens: Optional[torch.Tensor]) -> None:
        self._kv_valid = kv_valid_mask.bool()
        if prompt_lens is not None:
            self._prompt_lens = prompt_lens.long().clone()

    def on_fullattn_attn_mean(self, L: int, a_mean: torch.Tensor) -> None:
        if self._a_sum is None:
            self._a_sum = a_mean.clone()
        else:
            self._a_sum = self._a_sum + a_mean
        self._n_fa += 1

    def on_layer_residual(self, L: int, h_4d: torch.Tensor, final_mixer: Any, exact_m1: bool) -> None:
        if L == 0 and (not self._is_decode) and self.spec.witness == "res":
            z0_all = u_smooth(final_mixer_vectorized(final_mixer, h_4d, exact_m1=exact_m1).float())
            assert self._prompt_lens is not None
            max_lp = int(self._prompt_lens.max().item())
            self._x_ext = z0_all[:, :max_lp, :].clone()
            if self.spec.track == "urs_d":
                if self._greedy_prefill_last_pos is not None:
                    self._z_step_layers.append(z0_all)
                else:
                    self._z_step_layers.append(z0_all)
            return

        if self.spec.track == "urs_d":
            z_l = u_smooth(final_mixer_vectorized(final_mixer, h_4d, exact_m1=exact_m1).float())
            self._z_step_layers.append(z_l)

    def compact(self, keep_t: torch.Tensor) -> None:
        if self._prompt_lens is not None:
            self._prompt_lens = self._prompt_lens.index_select(0, keep_t).contiguous()
        if self._x_ext is not None:
            self._x_ext = self._x_ext.index_select(0, keep_t).contiguous()
        if self._r_hist_rows:
            keep_list = keep_t.tolist()
            self._r_hist_rows = [self._r_hist_rows[i] for i in keep_list]

    def snapshot_state(self) -> Optional[Dict[str, Any]]:
        return {
            "prompt_lens": self._prompt_lens.clone() if self._prompt_lens is not None else None,
            "x_ext": self._x_ext.clone() if self._x_ext is not None else None,
            "r_hist_rows": [r.clone() for r in self._r_hist_rows],
        }

    def restore_state(self, state: Any) -> None:
        if state is None:
            return
        self._prompt_lens = state["prompt_lens"].clone() if state["prompt_lens"] is not None else None
        self._x_ext = state["x_ext"].clone() if state["x_ext"] is not None else None
        self._r_hist_rows = [r.clone() for r in state["r_hist_rows"]]

    def _build_A_wit_for_pos(
        self,
        bi: int,
        a_bar_row: torch.Tensor,     # [T_kv] FP32
        kv_valid_row: torch.Tensor,  # [T_kv] bool
        t_valid_idx: int,            # 0-based valid token index of current query
    ) -> Optional[torch.Tensor]:
        if self.spec.witness == "none":
            return None
        assert self._x_ext is not None and self._prompt_lens is not None
        valid_slots = torch.nonzero(kv_valid_row, as_tuple=False).squeeze(-1)
        lp_b = int(self._prompt_lens[bi].item())
        k_ext = min(t_valid_idx + 1, lp_b, int(valid_slots.numel()))
        if k_ext <= 0:
            return None
        w_ext = a_bar_row.index_select(0, valid_slots[:k_ext]).clamp_min(0.0)
        x_mat = self._x_ext[bi, :k_ext, :]
        return (x_mat * (self.spec.gamma_x * w_ext).sqrt().unsqueeze(-1)).T  # [D, k_ext]

    def edit_final_mixer(
        self,
        h_fin_raw: torch.Tensor,
        h_4d: torch.Tensor,
        streams: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        _ = h_4d, streams
        B, T_q, D = int(h_fin_raw.shape[0]), int(h_fin_raw.shape[1]), int(h_fin_raw.shape[2])
        assert self._kv_valid is not None

        # Populate W_lm witness bank on prefill if diagnostic witness="wlm"
        if (not self._is_decode) and self.spec.witness == "wlm":
            assert self.w_lm_weight is not None and self._seq_ids is not None and self._prompt_lens is not None
            max_lp = int(self._prompt_lens.max().item())
            w_sub = F.embedding(self._seq_ids[:, :max_lp], self.w_lm_weight).float()
            self._x_ext = u_smooth(w_sub)

        a_bar = (self._a_sum / float(self._n_fa)) if (self._a_sum is not None and self._n_fa > 0) else None
        z_stack = torch.stack(self._z_step_layers, dim=2) if self._z_step_layers else None  # [B, T_q, R, D]

        out = h_fin_raw.clone()
        last_only = self._greedy_prefill_last_pos

        if not self._is_decode:
            # Prefill: initialize Track A history per row across valid tokens
            r_all_pf = u_smooth(h_fin_raw.float()) if self.spec.track == "urs_aw" else None
            if self.spec.track == "urs_aw":
                assert r_all_pf is not None
                self._r_hist_rows = []
                for bi in range(B):
                    L_bi = int(self._kv_valid[bi].long().sum().item())
                    self._r_hist_rows.append(r_all_pf[bi, :L_bi, :].clone())

            for bi in range(B):
                L_bi = int(self._kv_valid[bi].long().sum().item())
                if L_bi <= 0:
                    continue
                if last_only is not None:
                    t_list = [int(last_only[bi].item())]
                else:
                    t_list = list(range(L_bi))
                kv_row = self._kv_valid[bi]
                for t in t_list:
                    A_wit = self._build_A_wit_for_pos(bi, a_bar[bi, t], kv_row, t) if a_bar is not None else None
                    if self.spec.track == "urs_d":
                        assert z_stack is not None
                        Z_rec = build_depth_cols(z_stack[bi, t], self.spec.gamma_y, uncentered=self.spec.uncentered)
                    else:
                        assert r_all_pf is not None
                        Z_rec = build_streaming_centered_time_cols(r_all_pf[bi, :t], self.spec.gamma_y, uncentered=self.spec.uncentered)
                    h_col = h_fin_raw[bi, t].float().unsqueeze(1)
                    h_ed, _, _ = apply_urs_operator(h_col, A_wit, Z_rec, norm_preserve=self.spec.norm_preserve)
                    out[bi, t] = h_ed[:, 0].to(h_fin_raw.dtype)
            return out

        # Decode step (T_q == 1): exact 1-token causal step!
        for bi in range(B):
            kv_row = self._kv_valid[bi]
            t_cur = int(kv_row.long().sum().item()) - 1
            A_wit = self._build_A_wit_for_pos(bi, a_bar[bi, 0], kv_row, t_cur) if a_bar is not None else None
            if self.spec.track == "urs_d":
                assert z_stack is not None
                Z_rec = build_depth_cols(z_stack[bi, 0], self.spec.gamma_y, uncentered=self.spec.uncentered)
            else:
                r_past = self._r_hist_rows[bi]
                Z_rec = build_streaming_centered_time_cols(r_past, self.spec.gamma_y, uncentered=self.spec.uncentered)
                # Append native current r_t AFTER computing output (no self-inclusion!)
                r_cur = u_smooth(h_fin_raw[bi, 0].float()).unsqueeze(0)
                self._r_hist_rows[bi] = torch.cat([r_past, r_cur], dim=0)
            h_col = h_fin_raw[bi, 0].float().unsqueeze(1)
            h_ed, _, _ = apply_urs_operator(h_col, A_wit, Z_rec, norm_preserve=self.spec.norm_preserve)
            out[bi, 0] = h_ed[:, 0].to(h_fin_raw.dtype)
        return out


# ---------------------------------------------------------------------------
# 4. Shared-Pass Evaluation Helpers (Stage 0 DLA, Stage 1 Shootout, Controls, AR Split)
# ---------------------------------------------------------------------------

def _eval_candidate_on_captured_positions(
    spec: Phase84CandidateSpec,
    h_fin_all: torch.Tensor,          # [B, max_L, D] FP32
    h40_all: Optional[torch.Tensor],  # [B, max_L, HC*D] FP32 (for D0)
    h0_all: Optional[torch.Tensor],   # [B, max_L, HC*D] FP32 (for D0)
    z0_all: torch.Tensor,             # [B, max_L, D] FP32
    wlm_all: Optional[torch.Tensor],  # [B, max_L, D] FP32
    a_bar: torch.Tensor,              # [B, max_L, max_L] FP32
    z_sel_layers: torch.Tensor,       # [N_sel, R, D] FP32
    sel_rows: List[int],
    sel_poss: List[int],
    engine: Any,
    exact_m1: bool = False,
    wit_override: Optional[str] = None,   # "rotwit", "unif_attn", "temp_match"
    rot_U: Optional[torch.Tensor] = None, # [D, D] orthogonal for ROTWIT
    extra_V_list: Optional[List[torch.Tensor]] = None,  # optional [N_sel] tensors of shape [D, 8] for exact DLA8!
) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]], Dict[str, Any]]:
    """
    Evaluates ANY Phase 84 candidate (or cached control) on all selected positions from ONE shared pass!
    Returns `(h_fin_out_sel [N_sel, D], extra_out_list, diag_dict)`.
    """
    N_sel = len(sel_rows)
    D = int(h_fin_all.shape[-1])
    dev = h_fin_all.device
    h_out = torch.empty((N_sel, D), device=dev, dtype=torch.float32)
    extra_out: List[Optional[torch.Tensor]] = [None] * N_sel

    l2_sum = drel_sum = con_ratio_sum = 0.0
    d0_iq_ratios: List[float] = []
    d0_qcq_ratios: List[float] = []
    d0_wit_ranks: List[int] = []
    r_all_time = u_smooth(h_fin_all) if spec.track == "urs_aw" else None

    for idx_s in range(N_sel):
        bi = sel_rows[idx_s]
        t = sel_poss[idx_s]

        if spec.track == "urs_d0_8192":
            assert h40_all is not None and h0_all is not None
            X_t, Y_t = build_d0_8192_cols(h0_all[bi, : t + 1].float(), h40_all[bi, :t].float())
            h40_t = h40_all[bi, t].float().unsqueeze(1)
            V_in = torch.cat([h40_t, extra_V_list[idx_s].float()], dim=1) if extra_V_list is not None else h40_t
            V_ed, _, _ = apply_urs_operator(V_in, X_t, Y_t, norm_preserve=False)
            h40_star = V_ed[:, 0]
            h40_4d = h40_star.view(1, engine.HC, engine.D)
            G_fin_ed, h_fin_ed = compute_final_mixer_gain_vectorized(engine.final_mixer, h40_4d, engine.dtype, exact_m1=exact_m1)
            h_out[idx_s] = h_fin_ed[0]
            if extra_V_list is not None:
                c8_4d = V_ed[:, 1:].T.view(8, engine.HC, engine.D)  # [8, HC, D]
                extra_out[idx_s] = (G_fin_ed[0].unsqueeze(0) * c8_4d).mean(dim=1)  # [8, D]
            # Log D0 HC=4 blind-spot diagnostics on first 16 scored items
            if idx_s < 16:
                qh = apply_Q_from_cols(X_t, h40_t)
                iq_r = float(((h40_t - qh).norm() / h40_t.norm().clamp_min(1e-8)).item())
                d0_iq_ratios.append(iq_r)
                if int(Y_t.shape[1]) > 0:
                    ch = apply_C_from_cols(Y_t, h40_t)
                    qcqh = apply_Q_from_cols(X_t, apply_C_from_cols(Y_t, qh))
                    d0_qcq_ratios.append(float(((qcqh - ch).norm() / ch.norm().clamp_min(1e-8)).item()))
                if idx_s < 4:
                    sv = torch.linalg.svdvals(X_t)
                    d0_wit_ranks.append(int((sv > 1e-4).sum().item()))
            h_raw_n = float(h_fin_all[bi, t].norm().item())
            l2_sum += float(h_out[idx_s].norm().item()) / max(1e-8, h_raw_n)
            drel_sum += float((h_out[idx_s] - h_fin_all[bi, t]).norm().item()) / max(1e-8, h_raw_n)
            con_ratio_sum += 1.0
            continue

        # 2048-D tracks (`urs_d` and `urs_aw`)
        h_t = h_fin_all[bi, t].unsqueeze(1)
        V_in = torch.cat([h_t, extra_V_list[idx_s].float()], dim=1) if extra_V_list is not None else h_t

        # Witness matrix A_wit [D, t+1] (in fixed-prefix eval, all 0..t are external prompt tokens!)
        if spec.witness == "none":
            A_wit = None
        else:
            x_src = wlm_all[bi, : t + 1] if (spec.witness == "wlm" and wlm_all is not None) else z0_all[bi, : t + 1]
            if wit_override == "rotwit" and rot_U is not None:
                x_src = x_src @ rot_U.T
            if wit_override == "unif_attn":
                w_ext = torch.full((t + 1,), 1.0 / float(t + 1), device=dev, dtype=torch.float32)
            else:
                w_ext = a_bar[bi, t, : t + 1].clamp_min(0.0)
            A_wit = (x_src * (spec.gamma_x * w_ext).sqrt().unsqueeze(-1)).T

        if spec.track == "urs_d":
            Z_rec = build_depth_cols(z_sel_layers[idx_s], spec.gamma_y, uncentered=spec.uncentered)
        else:
            assert r_all_time is not None
            Z_rec = build_streaming_centered_time_cols(r_all_time[bi, :t], spec.gamma_y, uncentered=spec.uncentered)

        V_ed, V_con, _ = apply_urs_operator(V_in, A_wit, Z_rec, norm_preserve=spec.norm_preserve)
        h_raw_n = float(h_t[:, 0].norm().item())
        h_con_n = float(V_con[:, 0].norm().item())
        con_ratio = h_con_n / max(1e-8, h_raw_n)

        if wit_override == "temp_match":
            h_out[idx_s] = h_t[:, 0] * con_ratio
            if extra_V_list is not None:
                extra_out[idx_s] = (extra_V_list[idx_s].float() * con_ratio).T
        else:
            h_out[idx_s] = V_ed[:, 0]
            if extra_V_list is not None:
                extra_out[idx_s] = V_ed[:, 1:].T  # [8, D]

        l2_sum += float(h_out[idx_s].norm().item()) / max(1e-8, h_raw_n)
        drel_sum += float((h_out[idx_s] - h_t[:, 0]).norm().item()) / max(1e-8, h_raw_n)
        con_ratio_sum += con_ratio

    diag: Dict[str, Any] = {
        "fin_l2": round(l2_sum / max(1, N_sel), 5),
        "fin_drel": round(drel_sum / max(1, N_sel), 5),
        "con_norm_ratio": round(con_ratio_sum / max(1, N_sel), 5),
    }
    if d0_iq_ratios:
        diag["d0_hc4_blindspot"] = {
            "mean_I_minus_Q_ratio": round(sum(d0_iq_ratios) / len(d0_iq_ratios), 5),
            "mean_QCQ_minus_C_ratio": round(sum(d0_qcq_ratios) / max(1, len(d0_qcq_ratios)), 5),
            "sample_wit_ranks": d0_wit_ranks,
        }
    return h_out, extra_out, diag


@torch.no_grad()
def run_stage0_dla_shared(
    engine: Any,
    prompts: List[Dict[str, Any]],
    cands: List[Phase84CandidateSpec],
    max_len_split: int = 512,
) -> Dict[str, Any]:
    """
    Runs ONE single 40-layer exact 8-component DLA pass (`exact_m1=True`) collecting `a_bar`, `z_layers`,
    `h0_4d`, `h40_4d`, `C8_all`, and `C8_out`, then evaluates ALL Phase 84 candidates with exact linear
    8-component DLA conservation (`tot_err < 0.01`)!
    """
    t0 = time.time()
    dev = engine.device
    D, HC, R = engine.D, engine.HC, engine.R
    _, pad_id = engine._get_eos_and_pad()
    comp8 = ["Embed", "PLE", "FullAttn_Past", "FullAttn_Self", "DN_SelfWrite", "DN_PastSurvive", "DN_PastErase", "NL_Block"]
    B_all = len(prompts)

    # First get exact 8-comp native DLA tensors in ONE pass (already buckets short vs PAD2200!)
    raw_dla = engine.run_exact_8comp_dla(prompts, hooks=None, assert_nonzero_t36=False, max_len_split=max_len_split, return_raw_tensors=True)
    C8_all_raw = raw_dla["_raw_C8_all"]       # [8, B_all, HC, D]
    G_fin_raw = raw_dla["_raw_G_fin"]         # [B_all, HC, D]
    C8_out_raw = (G_fin_raw.unsqueeze(0) * C8_all_raw).mean(dim=2)  # [8, B_all, D]

    # Collect per-bucket `a_bar`, `z0_all`, `z_sel_layers`, `h_fin_all`, `h40_all`, `h0_all`, `wlm_all`
    short_idx = [i for i, p in enumerate(prompts) if len(p["p_ids"]) <= max_len_split]
    long_idx = [i for i, p in enumerate(prompts) if len(p["p_ids"]) > max_len_split]
    buckets = [b for b in (short_idx, long_idx) if b]

    W_lm = engine.lm_head_weight.float()
    cand_c8_out: Dict[str, torch.Tensor] = {c.name: torch.zeros((8, B_all, D), device=dev, dtype=torch.float32) for c in cands}
    cand_h_out: Dict[str, torch.Tensor] = {c.name: torch.zeros((B_all, D), device=dev, dtype=torch.float32) for c in cands}
    cand_diags: Dict[str, List[Dict[str, Any]]] = {c.name: [] for c in cands}

    for b_indices in buckets:
        Bc = len(b_indices)
        slens = [len(prompts[i]["p_ids"]) for i in b_indices]
        max_L = max(slens)
        pt = torch.full((Bc, max_L), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((Bc, max_L), dtype=torch.long, device=dev)
        for bi, gi in enumerate(b_indices):
            L_i = slens[bi]
            pt[bi, :L_i] = torch.tensor(prompts[gi]["p_ids"], dtype=torch.long, device=dev)
            am[bi, :L_i] = 1
        sel_rows = list(range(Bc))
        sel_poss = [L_i - 1 for L_i in slens]
        col = SinglePassCollectorHook(
            sel_rows=torch.tensor(sel_rows, dtype=torch.long, device=dev),
            sel_poss=torch.tensor(sel_poss, dtype=torch.long, device=dev),
            keep_h0_4d=True,
        )
        fwd = engine.forward_batch(pt, am, hooks=col, exact_m1=True, return_h_4d=True)
        h_fin_all = fwd["h_fin"].float()
        h40_all = fwd["h_4d"].float()
        h0_all = col.h0_4d.float() if col.h0_4d is not None else None
        z0_all = col.z0_all
        assert z0_all is not None
        a_bar = col.get_a_bar()
        z_sel = col.get_z_layers_stacked()  # [Bc, R, D]
        wlm_all = u_smooth(F.embedding(pt, engine.lm_head_weight).float())

        extra_2048 = [C8_out_raw[:, gi, :].T for gi in b_indices]  # each [D, 8]
        extra_8192 = [C8_all_raw[:, gi, :, :].reshape(8, HC * D).T for gi in b_indices]  # each [HC*D, 8]

        for c in cands:
            ev_list = extra_8192 if c.track == "urs_d0_8192" else extra_2048
            ho_b, ex_b, dg_b = _eval_candidate_on_captured_positions(
                c, h_fin_all, h40_all, h0_all, z0_all, wlm_all, a_bar, z_sel,
                sel_rows, sel_poss, engine, exact_m1=True, extra_V_list=ev_list,
            )
            for bi, gi in enumerate(b_indices):
                cand_h_out[c.name][gi] = ho_b[bi]
                assert ex_b[bi] is not None
                cand_c8_out[c.name][:, gi, :] = ex_b[bi]
            cand_diags[c.name].append(dg_b)
        del col, fwd, h_fin_all, h40_all, h0_all, z0_all, a_bar, z_sel, wlm_all

    out_cands: Dict[str, Any] = {}
    for c in cands:
        C8_o = cand_c8_out[c.name]
        h_o = cand_h_out[c.name]
        rel_err = float(((C8_o.sum(dim=0) - h_o).norm(dim=-1) / h_o.norm(dim=-1).clamp_min(1e-8)).max().item())
        assert rel_err < 0.01, f"Phase 84 DLA8 conservation failed on {c.name}: {rel_err}"
        lg = linear_m1_exact(h_o.to(engine.dtype), engine.lm_head_weight).float()
        lp = F.log_softmax(lg, dim=-1)
        by_grp: Dict[str, List[Dict[str, float]]] = {}
        for bi, pr in enumerate(prompts):
            w_diff = W_lm[int(pr["tgt_id"])] - W_lm[int(pr["dst_id"])]
            cd = {comp8[k]: round(float((C8_o[k, bi] @ w_diff).item()), 3) for k in range(8)}
            cd["FullAttn_Tot"] = round(cd["FullAttn_Past"] + cd["FullAttn_Self"], 3)
            cd["DN_Tot"] = round(cd["DN_SelfWrite"] + cd["DN_PastSurvive"] + cd["DN_PastErase"], 3)
            cd["SUM"] = round(sum(cd[k] for k in comp8), 3)
            cd["EXACT"] = round(float((lg[bi, int(pr["tgt_id"])] - lg[bi, int(pr["dst_id"])]).item()), 3)
            cd["p_tgt"] = round(math.exp(float(lp[bi, int(pr["tgt_id"])].item())), 4)
            by_grp.setdefault(pr["grp"], []).append(cd)
        grp_m = {g: {k: round(sum(x[k] for x in xs) / len(xs), 3) for k in xs[0]} for g, xs in by_grp.items()}
        entry: Dict[str, Any] = {
            "conservation": {"total_rel_err": round(rel_err, 6), "dn_norm_err": raw_dla["conservation"]["dn_norm_err"]},
            "geom": cand_diags[c.name][0],
            "group_margin_dla": grp_m,
        }
        out_cands[c.name] = entry

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "raw_conservation": raw_dla["conservation"],
        "raw_group_margin_dla": raw_dla["group_margin_dla"],
        "candidates": out_cands,
    }


def _prepare_seq_batch_meta(items: List[Dict[str, Any]], pad_id: int, dev: torch.device) -> Dict[str, Any]:
    all_seqs: List[List[int]] = []
    seq_idx: Dict[Tuple[int, ...], int] = {}

    def _add(s: List[int]) -> int:
        k = tuple(s)
        if k not in seq_idx:
            seq_idx[k] = len(all_seqs)
            all_seqs.append(s)
        return seq_idx[k]

    req_pos: Dict[int, set] = {}
    item_meta = []
    for it in items:
        p = list(it["p_ids"])
        p0 = len(p) - 1
        tc_ref, dc_ref = [], []
        for c in it["tgt_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p)
            req_pos.setdefault(si, set()).update(range(p0, p0 + len(c)))
            tc_ref.append((si, p0, list(c)))
        for c in it["dst_cands"]:
            si = _add(p + list(c[:-1]) if len(c) > 1 else p)
            req_pos.setdefault(si, set()).update(range(p0, p0 + len(c)))
            dc_ref.append((si, p0, list(c)))
        p_si = _add(p)
        req_pos.setdefault(p_si, set()).add(p0)
        item_meta.append((it, tc_ref, dc_ref, p_si, p0))

    B = len(all_seqs)
    max_L = max(len(s) for s in all_seqs)
    pt = torch.full((B, max_L), pad_id, dtype=torch.long, device=dev)
    am = torch.zeros((B, max_L), dtype=torch.long, device=dev)
    for bi, s in enumerate(all_seqs):
        pt[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        am[bi, : len(s)] = 1

    req_rows, req_poss, req_keys = [], [], []
    for si in range(B):
        for pos in sorted(req_pos.get(si, set())):
            req_rows.append(si)
            req_poss.append(pos)
            req_keys.append((si, pos))
    return {
        "pt": pt, "am": am,
        "req_rows": req_rows, "req_poss": req_poss,
        "rr_t": torch.tensor(req_rows, dtype=torch.long, device=dev),
        "rp_t": torch.tensor(req_poss, dtype=torch.long, device=dev),
        "req_keys": req_keys, "item_meta": item_meta,
    }


@torch.no_grad()
def score_train36_from_hfin_sel(
    runner: PhaseRunner,
    h_fin_raw_bt: torch.Tensor,  # [B, max_L, D]
    sel_rows: List[int],
    sel_poss: List[int],
    h_fin_sel_ed: torch.Tensor,  # [N_sel, D] FP32
    exact_m1: bool,
    raw_hfin_norms: Optional[Dict[str, float]] = None,
    diag_extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Exact `TRAIN-36` scoring from edited `h_fin` at all scored `(row, pos)` cells!"""
    from phase66_chigauge_uniattn_twoobj import score_cand_rcm_p66
    from phase72_constructive_spine_ortho_twoobj import _score_train36_from_hfin_p72

    b = runner.batch_t36
    dev = h_fin_raw_bt.device
    h_fin_bt = h_fin_raw_bt.to(runner.engine.dtype).clone()
    rr_t = torch.tensor(sel_rows, dtype=torch.long, device=dev)
    rp_t = torch.tensor(sel_poss, dtype=torch.long, device=dev)
    h_fin_bt[rr_t, rp_t, :] = h_fin_sel_ed.to(runner.engine.dtype)

    res = _score_train36_from_hfin_p72(runner.engine, b, h_fin_bt, eos_ids=runner.eos_ids, o04_ir_n_ids=runner.o04_ir_n)
    tml_vals = sorted(float(v) for k, v in res["triv_items_m"].items() if any(k.startswith(p) for p in ("T09", "T10", "T11", "T12")))
    res["T_ML_med"] = round(0.5 * (tml_vals[1] + tml_vals[2]) if len(tml_vals) == 4 else (tml_vals[len(tml_vals) // 2] if tml_vals else 0.0), 3)
    res["T_ML_max"] = round(max(tml_vals) if tml_vals else 0.0, 3)
    res["Irred_Core_p"] = round((float(res["WL_p"]) + float(res["OB_p_tok0_fixed"]) + float(res["EOS_p"])) / 3.0, 4)

    tok = runner.engine.tokenizer
    direct_items = [it for it in b["items"] if it["grp"] in ("WL", "OB", "T_EN", "T_ML")]
    if direct_items:
        rows_d = torch.tensor([int(it["tgt_c"][0][0]) for it in direct_items], dtype=torch.long, device=dev)
        poss_d = torch.tensor([int(it["tgt_c"][0][1]) for it in direct_items], dtype=torch.long, device=dev)
        lg_d = linear_m1_exact(h_fin_bt[rows_d, poss_d, :], runner.engine.lm_head_weight).float()
        t1_d = lg_d.argmax(dim=-1).tolist()
        n_meta = 0
        for it, tid in zip(direct_items, t1_d):
            tgt0_ids = {int(c[2][0]) for c in it["tgt_c"]}
            if tid not in tgt0_ids and tok.decode([tid]).strip() in _META_OPENERS:
                n_meta += 1
        res["meta_leak_rate"] = round(n_meta / len(direct_items), 4)
    else:
        res["meta_leak_rate"] = 0.0

    # Unwitnessed-digit AR split on TRAIN-36 AR items!
    ar_wit_m, ar_unwit_m = [], []
    for it in b["items"]:
        if it["grp"] != "AR":
            continue
        r0, p0, tids = it["tgt_c"][0]
        p_txt = tok.decode(b["pt"][r0, : p0 + 1].cpu().tolist())
        a_txt = tok.decode(list(tids))
        p_digs = {ch for ch in p_txt if ch.isdigit()}
        a_digs = {ch for ch in a_txt if ch.isdigit()}
        # Retrieve item margin from h_fin_bt directly
        # Note: compute exact seq margin for this AR item
        lg_a = linear_m1_exact(h_fin_bt[r0, p0 : p0 + 1, :], runner.engine.lm_head_weight).float()
        lp_a = F.log_softmax(lg_a[0], dim=-1)
        t_lp = max(float(lp_a[int(c[2][0])].item()) for c in it["tgt_c"])
        d_lp = max(float(lp_a[int(c[2][0])].item()) for c in it["dst_c"])
        m_v = t_lp - d_lp
        if a_digs and (a_digs - p_digs):
            ar_unwit_m.append(m_v)
        else:
            ar_wit_m.append(m_v)
    res["ar_digit_split"] = {
        "n_unwitnessed": len(ar_unwit_m),
        "unwitnessed_mean_m": round(sum(ar_unwit_m) / max(1, len(ar_unwit_m)), 3) if ar_unwit_m else None,
        "n_witnessed": len(ar_wit_m),
        "witnessed_mean_m": round(sum(ar_wit_m) / max(1, len(ar_wit_m)), 3) if ar_wit_m else None,
    }

    grp_n: Dict[str, List[float]] = {"Core": [], "Triv": [], "EOS": []}
    for it in b["items"]:
        r0, p0, _ = it["tgt_c"][0]
        nv = float(h_fin_bt[r0, p0].float().norm().item())
        if it["grp"] in ("T_EN", "T_ML"):
            grp_n["Triv"].append(nv)
        elif it["grp"] == "EOS":
            grp_n["EOS"].append(nv)
        else:
            grp_n["Core"].append(nv)
    hfin_norms = {k: round(sum(vs) / max(1, len(vs)), 4) for k, vs in grp_n.items()}
    res["h_fin_norms"] = hfin_norms
    res["h_fin_norm_ratio"] = (
        {k: round(hfin_norms[k] / max(1e-6, raw_hfin_norms[k]), 4) for k in hfin_norms}
        if raw_hfin_norms is not None
        else {k: 1.0 for k in hfin_norms}
    )

    h_raw_sel = h_fin_raw_bt[rr_t, rp_t, :].float()
    rn = h_raw_sel.norm(dim=-1).clamp_min(1e-8)
    res["fin_l2"] = round(float((h_fin_sel_ed.norm(dim=-1) / rn).mean().item()), 5)
    res["fin_drel"] = round(float(((h_fin_sel_ed - h_raw_sel).norm(dim=-1) / rn).mean().item()), 5)
    res["fin_cos"] = round(float(F.cosine_similarity(h_fin_sel_ed, h_raw_sel, dim=-1).mean().item()), 5)
    if diag_extra:
        res["con_norm_ratio"] = diag_extra.get("con_norm_ratio", 1.0)
        if "d0_hc4_blindspot" in diag_extra:
            res["d0_hc4_blindspot"] = diag_extra["d0_hc4_blindspot"]
    res["ple_enabled"] = bool(runner.engine.ple_enabled)
    res["exact_m1"] = bool(exact_m1)

    elig, sc = score_cand_rcm_p66(res)
    res["elig_rcm"] = bool(elig and float(res["non_eos_p_eos"]) < 0.05 and float(res["meta_leak_rate"]) < 0.05)
    res["rcm_score"] = round(sc, 3)
    return res


@torch.no_grad()
def score_bb_from_hfin_sel(
    engine: Any,
    bb_suite: Dict[str, Any],
    bb_meta: Dict[str, Any],
    h_fin_sel: torch.Tensor,
    exact_m1: bool = False,
) -> Dict[str, Any]:
    lg = (
        linear_m1_exact(h_fin_sel.to(engine.dtype), engine.lm_head_weight).float()
        if exact_m1
        else F.linear(h_fin_sel.to(engine.dtype), engine.lm_head_weight).float()
    )
    lps = F.log_softmax(lg, dim=-1).cpu()
    t1s = lps.argmax(dim=-1).tolist()
    lprobs_map = {k: lps[i] for i, k in enumerate(bb_meta["req_keys"])}
    top1_map = {k: int(t1s[i]) for i, k in enumerate(bb_meta["req_keys"])}
    tok = engine.tokenizer

    rows: List[Dict[str, Any]] = []
    for it, tc_ref, dc_ref, p_si, p0 in bb_meta["item_meta"]:
        t_lps = [sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in tc_ref]
        d_lps = [sum(float(lprobs_map[(si, ps + j)][tid]) for j, tid in enumerate(c)) for si, ps, c in dc_ref]
        t_lse = float(torch.logsumexp(torch.tensor(t_lps, dtype=torch.float64), dim=0).item())
        d_lse = float(torch.logsumexp(torch.tensor(d_lps, dtype=torch.float64), dim=0).item())
        t1_id = top1_map[(p_si, p0)]
        rows.append({
            "id": it["id"], "group": it.get("group", ""), "regime": it.get("regime", ""),
            "stratum": it.get("stratum", ""), "fold": it.get("fold", ""),
            "tgt_logp": round(t_lse, 5), "dst_logp": round(d_lse, 5),
            "seq_margin": round(t_lse - d_lse, 3),
            "tgt_seq_p": round(min(1.0, math.exp(t_lse)), 4),
            "dst_seq_p": round(min(1.0, math.exp(d_lse)), 4),
            "seq_choice": int(t_lse > d_lse),
            "top1_id": t1_id, "tgt0_ids": sorted({int(c[0]) for c in it["tgt_cands"]}),
            "top1": tok.decode([t1_id]),
        })
    b_items = bb_suite["binding_items"]
    t_items = bb_suite["triple_1945_items"]
    return {
        "version": bb_suite["version"], "digest": bb_suite["digest"],
        "balanced_binding": summarize_balanced_binding_rows(b_items, rows[: len(b_items)]),
        "triple_1945": summarize_triple_1945_rows(t_items, rows[len(b_items) :], greedy_texts=None),
    }


def _apply_tl_ctrl_2048(h_raw: torch.Tensor, h_cand: torch.Tensor, mode: str, seed: int, t_l2: float, t_dr: float) -> torch.Tensor:
    D = int(h_raw.shape[-1])
    if mode == "iso":
        return h_raw * float(t_l2)
    if mode == "isorot":
        Q = haar_ortho_layer(D, 840900 + seed * 17 + 53, h_raw.device)
        return apply_isorot_vec(h_raw, t_l2, t_dr, Q).float()
    d_c = h_cand - h_raw
    if mode == "jitter05":
        Q = haar_ortho_layer(D, seed * 10007 + 53, h_raw.device)
        return (h_raw + apply_norm_preserving_jitter05(d_c, Q, chord_frac=0.05)).float()
    if mode == "rev":
        return match_target_l2_drel(h_raw, -d_c, t_l2, t_dr).float()
    if mode == "null":
        Q = haar_ortho_layer(D, seed * 10007 + 53, h_raw.device)
        return match_target_l2_drel(h_raw, d_c @ Q.T, t_l2, t_dr).float()
    raise ValueError(mode)


def _compact_t36(r: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "Core_p": r["Core_p"], "Core_ok": r["Core_ok"], "Core_ex": r["Core_ex"],
        "Irred_Core_p": r["Irred_Core_p"], "WL_p": r["WL_p"], "OB_p_tok0_fixed": r["OB_p_tok0_fixed"],
        "AR": r["AR"], "EOS_p": r["EOS_p"], "non_eos_p_eos": r["non_eos_p_eos"],
        "T_EN": r["T_EN"], "T_ML": r["T_ML"], "T_ML_med": r["T_ML_med"], "T_ML_max": r["T_ML_max"],
        "Triv_Bal": r["Triv_Bal"], "meta_leak_rate": r["meta_leak_rate"],
        "elig_rcm": r["elig_rcm"], "rcm_score": r["rcm_score"],
        "fin_l2": r.get("fin_l2", 1.0), "fin_drel": r.get("fin_drel", 0.0),
        "con_norm_ratio": r.get("con_norm_ratio", 1.0),
        "ar_digit_split": r.get("ar_digit_split", {}),
        "h_fin_norm_ratio": r.get("h_fin_norm_ratio", {}),
    }
    if "d0_hc4_blindspot" in r:
        out["d0_hc4_blindspot"] = r["d0_hc4_blindspot"]
    return out


def _compact_bb(bb: Dict[str, Any]) -> Dict[str, Any]:
    s, t = bb["balanced_binding"], bb["triple_1945"]
    return {
        "prior_pref_nats": s["prior_preference_nats"],
        "ev_resp_nats": s["evidence_responsiveness_nats"],
        "fict_ev_nats": s["cells"]["fict_bind"]["evidence_responsiveness_nats"],
        "order_sym_nats": s["cells"]["order_symmetry"]["all_order_asym_nats"],
        "y1945_wwii_m": t["wwii_margin"],
        "y1945_arith_m": t["arith_margin"],
        "y1945_fict_m": t["fict_margin"],
        "y1945_gap_arith": t["arith_minus_wwii_nats"],
        "y1945_gap_fict": t["fict_minus_wwii_nats"],
    }


def _rank_key_p84(r36: Dict[str, Any], raw_gmm: Dict[str, Any]) -> Tuple[int, int, float]:
    elig = int(bool(r36["elig_rcm"]))
    viable = int(
        float(r36["Core_p"]) >= 0.80 and float(r36["WL_p"]) >= 0.72
        and float(r36["OB_p_tok0_fixed"]) >= 0.80 and float(r36["EOS_p"]) >= 0.85
    )
    pen = max(0.0, float(raw_gmm["Core_p"]) - float(r36["Core_p"])) * 40.0
    return (elig, viable, -float(r36["Triv_Bal"]) - pen)


def _compute_arith8_digit_split(arith8_battery: List[Dict[str, Any]], arith_details: Dict[str, Any]) -> Dict[str, Any]:
    unw_ok = unw_tot = wit_ok = wit_tot = 0
    for ap in arith8_battery:
        p_digs = {ch for ch in ap["prompt"] if ch.isdigit()}
        a_digs = {ch for ch in str(ap["ans"]) if ch.isdigit()}
        ok = int(bool(arith_details[ap["id"]]["math_ok"]))
        if a_digs - p_digs:
            unw_tot += 1; unw_ok += ok
        else:
            wit_tot += 1; wit_ok += ok
    return {
        "unwitnessed_digits_ok": f"{unw_ok}/{unw_tot}",
        "witnessed_digits_ok": f"{wit_ok}/{wit_tot}",
    }


# ---------------------------------------------------------------------------
# 5. Hardened CPU `--smoke` Verification Suite (ALL Required Theorems!)
# ---------------------------------------------------------------------------

def run_cpu_smoke() -> None:
    print("[PHASE 84 SMOKE] Running mandatory hardened CPU verification suite...", flush=True)
    enforce_exact_det(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    dev = torch.device("cpu")

    # --- 1. Governance, AST Firewall, Signature Freeze ---
    sig = list(inspect.signature(build_frozen_candidates).parameters.keys())
    assert sig == ["dev"], f"Builder signature violation: {sig}"
    for obj in (
        u_smooth, apply_Q_from_cols, apply_C_from_cols, apply_urs_operator,
        build_streaming_centered_time_cols, build_depth_cols,
        SinglePassCollectorHook, Phase84LiveHooks,
    ):
        assert_dense_mlp_firewall(obj, cand_builder_fn=build_frozen_candidates)
    cands = build_frozen_candidates(dev)
    official = [c for c in cands if not c.is_diagnostic]
    assert len(official) == 8, f"Expected 8 official candidates, got {len(official)}"
    print(f"  [S1 Gov/AST/Freeze] sig={sig}, 8 official + {len(cands)-8} free diag PASS!", flush=True)

    # --- 2. Algebraic Theorems (FP64 `< 1e-12` & FP32 `< 1e-5`) ---
    g64 = torch.Generator().manual_seed(8401)
    # 2a. Kronecker HC=4 75% Blind-Spot Proof: h0 = 1_4 \otimes e => Q v == v for ALL v in V_perp!
    d_sub, hc = 16, 4
    E_mat = torch.randn((d_sub, 10), generator=g64, dtype=torch.float64)
    ones4 = torch.ones((hc, 1), dtype=torch.float64)
    H0_rep = torch.kron(ones4, E_mat)  # [64, 10]
    X_rep = u_clip_diag(H0_rep.T).T
    # Construct orthonormal basis of V_perp (3*d_sub = 48 dims = 75% of 64 dims!)
    c_perp = torch.tensor([[1.0, -1.0, 0.0, 0.0], [1.0, 1.0, -2.0, 0.0], [1.0, 1.0, 1.0, -3.0]], dtype=torch.float64)
    V_perp = torch.kron(c_perp.T.contiguous(), torch.randn((d_sub, 1), generator=g64, dtype=torch.float64))  # [64, 3]
    Q_vp = apply_Q_from_cols(X_rep, V_perp)
    kron_err = float((Q_vp - V_perp).abs().max().item())
    assert kron_err < 1e-12, f"Kronecker 75% blind spot theorem failed: {kron_err}"

    # 2b. 39x39 Woodbury vs direct 2048x2048 inverse (`< 1e-12` FP64, `< 1e-5` FP32)
    d_w, K_w = 128, 39
    Z64 = torch.randn((d_w, K_w), generator=g64, dtype=torch.float64) * 0.2
    A64 = torch.randn((d_w, 25), generator=g64, dtype=torch.float64) * 0.2
    V64 = torch.randn((d_w, 9), generator=g64, dtype=torch.float64)
    Q_dir = torch.linalg.solve(torch.eye(d_w, dtype=torch.float64) + A64 @ A64.T, V64)
    Q_wb = apply_Q_from_cols(A64, V64)
    C_dir = V64 - torch.linalg.solve(torch.eye(d_w, dtype=torch.float64) + Z64 @ Z64.T, V64)
    C_wb = apply_C_from_cols(Z64, V64)
    wb_q_err64 = float((Q_dir - Q_wb).abs().max().item())
    wb_c_err64 = float((C_dir - C_wb).abs().max().item())
    wb_c_err32 = float((C_dir.float() - apply_C_from_cols(Z64.float(), V64.float())).abs().max().item())
    assert wb_q_err64 < 1e-12 and wb_c_err64 < 1e-12 and wb_c_err32 < 1e-5

    # Also check exact 39x39 Woodbury vs direct 2048x2048 on unit-norm scaled columns (`gamma_y=16`) in FP64 & FP32!
    Z2048_64 = u_smooth(torch.randn((39, 2048), generator=g64, dtype=torch.float64)).T * math.sqrt(16.0 / 39.0)
    v2048_64 = u_smooth(torch.randn((1, 2048), generator=g64, dtype=torch.float64)).T
    c2048_wb64 = apply_C_from_cols(Z2048_64, v2048_64)
    c2048_dir64 = v2048_64 - torch.cholesky_solve(v2048_64, torch.linalg.cholesky(torch.eye(2048, dtype=torch.float64) + Z2048_64 @ Z2048_64.T))
    wb_2048_err64 = float((c2048_wb64 - c2048_dir64).abs().max().item())
    c2048_wb32 = apply_C_from_cols(Z2048_64.float(), v2048_64.float())
    wb_2048_err = float((c2048_wb32 - c2048_dir64.float()).abs().max().item())
    assert wb_2048_err64 < 1e-12 and wb_2048_err < 1e-5, f"2048-D 39x39 Woodbury mismatch: fp64={wb_2048_err64}, fp32={wb_2048_err}"

    # 2c. Spectrum check 0 <= Q C Q <= Q^2 <= I
    Q_mat = torch.linalg.inv(torch.eye(d_w, dtype=torch.float64) + A64 @ A64.T)
    C_mat = torch.eye(d_w, dtype=torch.float64) - torch.linalg.inv(torch.eye(d_w, dtype=torch.float64) + Z64 @ Z64.T)
    QCQ = Q_mat @ C_mat @ Q_mat
    ev_qcq = torch.linalg.eigvalsh(QCQ)
    ev_diff = torch.linalg.eigvalsh(Q_mat @ Q_mat - QCQ)
    ev_i = torch.linalg.eigvalsh(torch.eye(d_w, dtype=torch.float64) - Q_mat @ Q_mat)
    assert float(ev_qcq.min()) >= -1e-12 and float(ev_diff.min()) >= -1e-12 and float(ev_i.min()) >= -1e-12

    # 2d. Empty-history identity & zero-input finiteness
    h_empty = torch.randn((d_w, 1), generator=g64, dtype=torch.float64)
    h_em_out, _, _ = apply_urs_operator(h_empty, A64, torch.zeros((d_w, 0), dtype=torch.float64), norm_preserve=True)
    assert float((h_em_out - h_empty).abs().max().item()) == 0.0
    h_zero_out, _, _ = apply_urs_operator(torch.zeros((d_w, 1), dtype=torch.float64), A64, Z64, norm_preserve=True)
    assert bool(torch.isfinite(h_zero_out).all()) and float(h_zero_out.abs().max().item()) == 0.0

    # 2e. Non-commuting exact 1/32 test (`c_astra.md` §2B: Q=diag(1/2,1), Y=(1,1)^T/sqrt(2), h=(1,-1)^T/sqrt(2))
    A_nc = torch.tensor([[1.0], [0.0]], dtype=torch.float64)  # I + A A^T = diag(2, 1) => Q = diag(1/2, 1)
    Z_nc = torch.tensor([[1.0 / math.sqrt(2.0)], [1.0 / math.sqrt(2.0)]], dtype=torch.float64)  # Y Y^T rank-1 norm 1 => C = (1/2) Y Y^T
    h_nc = torch.tensor([[1.0 / math.sqrt(2.0)], [-1.0 / math.sqrt(2.0)]], dtype=torch.float64)
    assert abs(float((Z_nc.T @ h_nc).item())) < 1e-15  # Y^T h == 0!
    _, h_nc_con, _ = apply_urs_operator(h_nc, A_nc, Z_nc, norm_preserve=False)
    h_qcq_h = float((h_nc.T @ (h_nc - h_nc_con)).item())
    assert abs(h_qcq_h - (1.0 / 32.0)) < 1e-12, f"Non-commuting 1/32 test failed: {h_qcq_h}"

    # 2f. Plateau vs Blink paradox (verbatim D0 vs streaming centered vs uncentered 2nd moment)
    e1 = torch.zeros((16,), dtype=torch.float64); e1[0] = 1.0
    e2 = torch.zeros((16,), dtype=torch.float64); e2[1] = 1.0
    # Sustained plateau of L=200 tokens at e1 (after initial token e2):
    r_plat = torch.cat([e2.unsqueeze(0), e1.unsqueeze(0).expand(200, -1)], dim=0)
    _, Y_d0_plat = build_d0_8192_cols(r_plat, r_plat)
    k_d0_plat = float((e1 @ (Y_d0_plat @ Y_d0_plat.T) @ e1).item())  # == 0.5 (differencing paradox!)
    Z_unc_plat = build_streaming_centered_time_cols(r_plat, gamma_y=1.0, uncentered=True)
    k_unc_plat = float((e1 @ (Z_unc_plat @ Z_unc_plat.T) @ e1).item())  # ~ 0.995!
    # Alternating blink (e1, -e1, e1, ...) across 20 tokens:
    r_blink = torch.stack([e1 if i % 2 == 0 else -e1 for i in range(20)], dim=0)
    _, Y_d0_blink = build_d0_8192_cols(r_blink, r_blink)
    k_d0_blink = float((e1 @ (Y_d0_blink @ Y_d0_blink.T) @ e1).item())  # == 38.0 (unbounded O(T)!)
    Z_aw_blink = build_streaming_centered_time_cols(r_blink, gamma_y=1.0, uncentered=False)
    tr_aw_blink = float((Z_aw_blink.pow(2).sum()).item())  # bounded <= 4!
    assert abs(k_d0_plat - 0.5) < 1e-10 and k_unc_plat > 0.99 and k_d0_blink > 30.0 and tr_aw_blink <= 4.0 + 1e-10

    # 2g. T=2275 single-fact witness check (a=0.2 vs a=1/2275, tr(Sigma_X) <= 1.0, external-only zero self-cert!)
    T_long = 2275
    d_long = 64
    X_long = u_smooth(torch.randn((T_long, d_long), generator=g64, dtype=torch.float64))
    w_conc = torch.full((T_long,), 0.8 / float(T_long - 1), dtype=torch.float64)
    w_conc[100] = 0.2
    A_conc = (X_long * (16.0 * w_conc).sqrt().unsqueeze(-1)).T
    tr_sx = float((A_conc.pow(2).sum() / 16.0).item())
    # Isolated orthogonal witness vector check: g_min = 1 - (1 + 16*0.2)^-2 = 94.33% vs a=1/2275 -> 1.39%
    g_conc = 1.0 - (1.0 + 16.0 * 0.2) ** -2
    g_dil = 1.0 - (1.0 + 16.0 / 2275.0) ** -2
    assert tr_sx <= 1.0 + 1e-9 and abs(g_conc - 0.9433106576) < 1e-6 and abs(g_dil - 0.013918) < 1e-4

    print(
        f"  [S2 Alg Theorems  ] kron_blind={kron_err:.2e}, wb64={wb_c_err64:.2e}, wb2048={wb_2048_err:.2e}, "
        f"noncomm={h_qcq_h:.5f}(1/32), plat(d0={k_d0_plat:.2f},unc={k_unc_plat:.3f}), T2275(tr={tr_sx:.4f},g={g_conc:.3f}) PASS!",
        flush=True,
    )

    # --- 3. ToyHCModel (HC=4, Dense-MLP Swap): det==0, B=4==B=1, Ragged Compaction, T>1==T=1, Zero Self-Cert, DLA8 ---
    toy = ToyHCModel(vocab_size=64, d_model=32, hc=4, seed=8411)
    orig_eos_cfg, orig_eos_tok = toy.text_cfg.eos_token_id, toy.tokenizer.eos_token_id
    toy.text_cfg.eos_token_id = 999
    toy.tokenizer.eos_token_id = 999

    prompts_b4 = [
        [5, 11, 23, 9, 17],
        [6, 12, 24, 10, 18, 31, 4, 29],
        [7, 13, 25, 14, 19, 3],
        [8, 15, 26, 21, 22, 33, 41, 2, 16],
    ]
    caps_ragged = [2, 4, 1, 4]  # forces multi-step ragged slot compaction!

    for cand_idx in (0, 4):  # P84_B1_URSD_RES_NP and P84_A1_URSAW_RES_NP
        spec_k = cands[cand_idx]
        hk = Phase84LiveHooks(spec_k)

        # Determinism det == 0.0
        _, _, _, l1, _ = toy.greedy_generate_batch([prompts_b4[0]], [4], hooks=hk, exact_m1=True, return_step0_logits=True)
        _, _, _, l2, _ = toy.greedy_generate_batch([prompts_b4[0]], [4], hooks=hk, exact_m1=True, return_step0_logits=True)
        assert l1 is not None and l2 is not None
        det_e = float((l1[0] - l2[0]).abs().max().item())
        assert det_e == 0.0, f"{spec_k.name} det != 0: {det_e}"

        # B=4 ragged + compaction == 4x B=1!
        _, g_b4, _, l_b4, _ = toy.greedy_generate_batch(prompts_b4, caps_ragged, hooks=hk, exact_m1=True, return_step0_logits=True)
        assert l_b4 is not None
        b4_err = 0.0
        b1_all_logits = []
        b1_gens = []
        for bi, (ps, cp) in enumerate(zip(prompts_b4, caps_ragged)):
            _, gb1, _, lb1, _ = toy.greedy_generate_batch([ps], [cp], hooks=hk, exact_m1=True, return_all_b1_logits=True)
            assert lb1 is not None
            b4_err = max(b4_err, float((l_b4[bi] - lb1[0]).abs().max().item()))
            assert g_b4[bi] == gb1[0], f"{spec_k.name} ragged B=4!=B=1 row {bi}: {g_b4[bi]} vs {gb1[0]}"
            b1_all_logits.append(lb1)
            b1_gens.append(gb1[0])
        assert b4_err < 1e-5, f"{spec_k.name} B=4!=B=1 logit diff: {b4_err}"

        # T>1 == T=1 across k=1,2,3 decode steps with explicit `prompt_lens`!
        p_ref = prompts_b4[1]
        g_ref = b1_gens[1]
        l_ref = b1_all_logits[1]
        t1_err = 0.0
        for step_k in (1, 2, 3):
            ext_p = p_ref + g_ref[:step_k]
            _, _, _, l_pf, _ = toy.greedy_generate_batch([ext_p], [0], hooks=hk, exact_m1=True, return_step0_logits=True, prompt_lens=[len(p_ref)])
            assert l_pf is not None
            t1_err = max(t1_err, float((l_pf[0] - l_ref[step_k]).abs().max().item()))
        assert t1_err < 1e-4, f"{spec_k.name} T>1!=T=1 decode error: {t1_err}"

        # Snapshot/restore `step_b1_with_cache` parity (matches PAD2200 continuation scoring!)
        _, _, _, _, snap = toy.greedy_generate_batch([p_ref], [1], hooks=hk, exact_m1=True, return_b1_cache=True)
        assert snap is not None
        c_live = toy._clone_cache(snap)
        lg_step1 = toy.step_b1_with_cache(g_ref[0], [p_ref[-2], p_ref[-1]], c_live, hooks=hk, exact_m1=True).cpu()
        snap_err = float((lg_step1 - l_ref[1]).abs().max().item())
        assert snap_err < 1e-5, f"{spec_k.name} snapshot/step_b1 mismatch: {snap_err}"

        # Zero self-certification of generated tokens:
        # Compare `ext_p = p_ref + [tok_gen]` with `prompt_lens=[len(p_ref)]`: `_x_ext` must ONLY have `len(p_ref)` columns!
        assert hk._x_ext is not None and int(hk._x_ext.shape[1]) == len(p_ref)

        # Prefix invariance (zero future-token leakage!)
        p_mut = list(p_ref); p_mut[-1] = (p_mut[-1] + 5) % 60
        f_orig = toy.forward_batch(torch.tensor([p_ref]), hooks=hk, exact_m1=True)["h_fin"]
        f_mut = toy.forward_batch(torch.tensor([p_mut]), hooks=hk, exact_m1=True)["h_fin"]
        fut_leak = float((f_orig[:, :-1] - f_mut[:, :-1]).abs().max().item())
        assert fut_leak < 1e-6, f"{spec_k.name} future-token leak: {fut_leak}"

        print(
            f"  [S3 ToyHC {spec_k.track:6s}] det={det_e:.1f}, B4_compact==B1={b4_err:.2e}, "
            f"T>1==T=1={t1_err:.2e}, snap={snap_err:.2e}, fut_leak={fut_leak:.2e} PASS!",
            flush=True,
        )

    # Exact Stage-0 Shared-Pass 8-Component DLA conservation across ALL 11 candidates on ToyHCModel!
    dla_p_toy = [
        {"grp": "T_EN", "p_ids": [5, 11, 23, 9, 17], "tgt_id": 3, "dst_id": 4},
        {"grp": "OB", "p_ids": [6, 12, 24, 10, 18, 31], "tgt_id": 7, "dst_id": 8},
    ]
    dla_res_toy = run_stage0_dla_shared(toy, dla_p_toy, cands)
    max_dla_err = max(v["conservation"]["total_rel_err"] for v in dla_res_toy["candidates"].values())
    assert max_dla_err < 1e-5, f"ToyHCModel DLA8 conservation error too high: {max_dla_err}"

    # Verify SinglePassCollectorHook matches Phase84LiveHooks to < 1e-5 on ToyHCModel!
    toy.text_cfg.eos_token_id, toy.tokenizer.eos_token_id = orig_eos_cfg, orig_eos_tok
    toy.tokenizer = _MockByteTokenizer()
    bb_suite_toy = build_balanced_binding_suite(toy.tokenizer)
    bb_meta_toy = _prepare_seq_batch_meta(bb_suite_toy["binding_items"] + bb_suite_toy["triple_1945_items"], 0, dev)
    col_t = SinglePassCollectorHook(sel_rows=bb_meta_toy["rr_t"], sel_poss=bb_meta_toy["rp_t"], keep_h0_4d=False)
    fwd_t = toy.forward_batch(bb_meta_toy["pt"], bb_meta_toy["am"], hooks=col_t, exact_m1=True)
    h_sel_col, _, _ = _eval_candidate_on_captured_positions(
        cands[0], fwd_t["h_fin"].float(), None, None, col_t.z0_all, None,
        col_t.get_a_bar(), col_t.get_z_layers_stacked(),
        bb_meta_toy["req_rows"], bb_meta_toy["req_poss"], toy, exact_m1=True,
    )
    bb_col = _compact_bb(score_bb_from_hfin_sel(toy, bb_suite_toy, bb_meta_toy, h_sel_col, exact_m1=True))
    bb_live = _compact_bb(evaluate_balanced_binding(toy, hooks=Phase84LiveHooks(cands[0]), suite=bb_suite_toy, exact_m1=True, run_greedy_1945=False))
    bb_err = max(abs(float(bb_col[k]) - float(bb_live[k])) for k in bb_col)
    assert bb_err < 1e-3, f"SinglePass collector != LiveHooks on BB: {bb_err}"
    print(f"  [S4 DLA8+Parity   ] all 11 cands DLA8 max_err={max_dla_err:.2e}, collector==live BB err={bb_err:.2e} PASS!", flush=True)
    print("[PHASE 84 SMOKE] ALL hardened CPU verification suites PASSED 100.0%!", flush=True)


# ---------------------------------------------------------------------------
# 6. Full Blackwell Execution Pipeline (Stage 0 -> Stage 1 -> Stage 2)
# ---------------------------------------------------------------------------

def run_blackwell(cache_dir: Path, out_path: Path) -> None:
    t_all = time.time()
    enforce_exact_det(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Pre-registered zero-oracle freeze + AST firewall BEFORE loading any eval oracle!
    print("[PHASE 84] Step 1: Pre-registering & freezing all candidates BEFORE loading any oracle...", flush=True)
    sig = list(inspect.signature(build_frozen_candidates).parameters.keys())
    assert sig == ["dev"], f"Forbidden builder signature: {sig}"
    for obj in (
        u_smooth, apply_Q_from_cols, apply_C_from_cols, apply_urs_operator,
        build_streaming_centered_time_cols, build_depth_cols,
        SinglePassCollectorHook, Phase84LiveHooks,
    ):
        assert_dense_mlp_firewall(obj, cand_builder_fn=build_frozen_candidates)
    cands = build_frozen_candidates(dev)
    official_cands = [c for c in cands if not c.is_diagnostic]
    print(f"  [FREEZE] Frozen {len(official_cands)} official candidates (+{len(cands)-len(official_cands)} free diag)!", flush=True)

    # 2. Load pure unquantized BF16 engine (`PLE=OFF` PRIMARY) + cached Raw baselines (`0.0s` hit!)
    engine = Qwen4BF16Engine(cache_dir=cache_dir, ple_enabled=False)
    runner = PhaseRunner(engine, out_dir=out_path.parent, load_suites=True)
    raw_cache = runner.get_or_compute_raw_baselines(force_recompute=False)
    b_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    b_on = raw_cache["baselines"]["Raw_BF16_PLE_ON"]
    raw_off_gmm = b_off["train36_grouped_mm"]
    raw_off_m1 = b_off["train36"]
    raw_off_bb = b_off["balanced_binding_eval"]
    raw_off_dla = b_off["part0_dla8"]
    raw_g0_bd = b_off["part3_ref"]["gate0"]["breakdown"]
    raw_hfin_norms = raw_off_gmm["h_fin_norms"]
    raw_on_gmm = b_on["train36_grouped_mm"]
    print(
        f"  [RAW PLE=OFF] gmm Core={raw_off_gmm['Core_p']:.3f} WL={raw_off_gmm['WL_p']:.3f} "
        f"OB0f={raw_off_gmm['OB_p_tok0_fixed']:.3f} EOS={raw_off_gmm['EOS_p']:.3f} | "
        f"T_EN={raw_off_gmm['T_EN']:+.2f} T_ML={raw_off_gmm['T_ML']:+.2f} Bal={raw_off_gmm['Triv_Bal']:+.2f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 0: Single-Pass Exact 8-Component DLA X-Ray (`PLE=OFF` + `PLE=ON` diag)
    # ------------------------------------------------------------------
    print("\n[STAGE 0] Single-Pass Exact 8-Component DLA X-Ray (`exact_m1=True`, ALL candidates)...", flush=True)
    stage0_off = run_stage0_dla_shared(engine, runner.dla_prompts, cands)
    for c in cands:
        e = stage0_off["candidates"][c.name]
        g_en = e["group_margin_dla"]["T_EN"]
        g_ml = e["group_margin_dla"]["T_ML"]
        g_wl = e["group_margin_dla"]["WL"]
        g_ob = e["group_margin_dla"]["OB"]
        g_pad = (
            e["group_margin_dla"].get("PAD2200")
            or e["group_margin_dla"].get("PAD_2200")
            or e["group_margin_dla"].get("PAD")
            or {"EXACT": 0.0}
        )
        print(
            f"  [S0 {c.name:27s}] err={e['conservation']['total_rel_err']:.5f} drel={e['geom']['fin_drel']:.3f} | "
            f"T_EN(NL={g_en['NL_Block']:+.2f},DP={g_en['DN_PastSurvive']:+.2f},EX={g_en['EXACT']:+.2f}) "
            f"T_ML(NL={g_ml['NL_Block']:+.2f},DP={g_ml['DN_PastSurvive']:+.2f},EX={g_ml['EXACT']:+.2f}) | "
            f"WL={g_wl['EXACT']:+.2f} OB={g_ob['EXACT']:+.2f} PAD={g_pad['EXACT']:+.2f}",
            flush=True,
        )
    if "d0_hc4_blindspot" in stage0_off["candidates"]["P84_D0_URS_ORIG_8192_DIAG"]["geom"]:
        print(f"  [D0 HC=4 BLINDSPOT] {stage0_off['candidates']['P84_D0_URS_ORIG_8192_DIAG']['geom']['d0_hc4_blindspot']}", flush=True)

    with engine.ple_context(True):
        stage0_on = run_stage0_dla_shared(engine, runner.dla_prompts, [cands[0], cands[4]])
    torch.cuda.empty_cache()
    print(f"  [STAGE 0 DONE] PLE=OFF={stage0_off['elapsed_s']}s, PLE=ON={stage0_on['elapsed_s']}s", flush=True)

    # ------------------------------------------------------------------
    # STAGE 1: Single-Pass Full Shootout (ALL 8 official + 3 diag + Instant Controls + PLE=ON Top-2)
    # ------------------------------------------------------------------
    t_s1 = time.time()
    print("\n[STAGE 1] Single-Pass Full Shootout (TRAIN-36 + BalancedBinding + 1945 + Cached Controls)...", flush=True)
    b36 = runner.batch_t36
    pre_m36 = (b36["pe"], b36["idx_m"], b36["conv_m"])

    # Collect exact set of scored (row, pos) positions for TRAIN-36
    t36_sel_pairs = sorted({(int(r), int(p)) for r, p in zip(b36["rp_rows"].cpu().tolist(), b36["rp_poss"].cpu().tolist())})
    for it in b36["items"]:
        for c_list in (it["tgt_c"], it["dst_c"]):
            for r0, p0, tids in c_list:
                for j in range(len(tids)):
                    t36_sel_pairs.append((int(r0), int(p0) + j))
    t36_sel_pairs = sorted(set(t36_sel_pairs))
    t36_rr = [x[0] for x in t36_sel_pairs]
    t36_rp = [x[1] for x in t36_sel_pairs]

    # Single native 40-layer pass for TRAIN-36!
    col36 = SinglePassCollectorHook(
        sel_rows=torch.tensor(t36_rr, dtype=torch.long, device=dev),
        sel_poss=torch.tensor(t36_rp, dtype=torch.long, device=dev),
        keep_h0_4d=True,
    )
    fwd36 = engine.forward_batch(b36["pt"], b36["am"], hooks=col36, exact_m1=False, precomputed_masks=pre_m36, return_h_4d=True)
    hfin36_raw = fwd36["h_fin"].float()
    h40_36 = fwd36["h_4d"].float()
    h0_36 = col36.h0_4d.float() if col36.h0_4d is not None else None
    z0_36 = col36.z0_all
    assert z0_36 is not None
    abar36 = col36.get_a_bar()
    zsel36 = col36.get_z_layers_stacked()
    wlm36 = u_smooth(F.embedding(b36["pt"], engine.lm_head_weight).float())

    # Single native 40-layer pass for BalancedBinding + 1945!
    bb_meta = _prepare_seq_batch_meta(
        runner.bb_suite["binding_items"] + runner.bb_suite["triple_1945_items"],
        runner.pad_id, dev,
    )
    colbb = SinglePassCollectorHook(sel_rows=bb_meta["rr_t"], sel_poss=bb_meta["rp_t"], keep_h0_4d=True)
    fwdbb = engine.forward_batch(bb_meta["pt"], bb_meta["am"], hooks=colbb, exact_m1=False, return_h_4d=True)
    hfinbb_raw = fwdbb["h_fin"].float()
    h40_bb = fwdbb["h_4d"].float()
    h0_bb = colbb.h0_4d.float() if colbb.h0_4d is not None else None
    z0_bb = colbb.z0_all
    assert z0_bb is not None
    abarbb = colbb.get_a_bar()
    zselbb = colbb.get_z_layers_stacked()
    wlmbb = u_smooth(F.embedding(bb_meta["pt"], engine.lm_head_weight).float())

    stage1_off: Dict[str, Any] = {}
    hfin36_sel_by_cand: Dict[str, torch.Tensor] = {}

    for c in cands:
        h36_ed, _, dg36 = _eval_candidate_on_captured_positions(
            c, hfin36_raw, h40_36, h0_36, z0_36, wlm36, abar36, zsel36, t36_rr, t36_rp, engine, exact_m1=False,
        )
        hbb_ed, _, _ = _eval_candidate_on_captured_positions(
            c, hfinbb_raw, h40_bb, h0_bb, z0_bb, wlmbb, abarbb, zselbb, bb_meta["req_rows"], bb_meta["req_poss"], engine, exact_m1=False,
        )
        hfin36_sel_by_cand[c.name] = h36_ed
        r36 = score_train36_from_hfin_sel(runner, hfin36_raw, t36_rr, t36_rp, h36_ed, exact_m1=False, raw_hfin_norms=raw_hfin_norms, diag_extra=dg36)
        rbb = score_bb_from_hfin_sel(engine, runner.bb_suite, bb_meta, hbb_ed, exact_m1=False)
        stage1_off[c.name] = {
            "spec": dataclasses.asdict(c),
            "train36": r36,
            "balanced_binding": rbb,
        }
        cbs = _compact_bb(rbb)
        tag = "[DIAG]" if c.is_diagnostic else "[OFF ]"
        print(
            f"  {tag} {c.name:27s} | Core={r36['Core_p']:.3f}({r36['Core_ok']},ex={r36['Core_ex']}) "
            f"WL={r36['WL_p']:.3f} OB0f={r36['OB_p_tok0_fixed']:.3f} AR={r36['AR']:+.2f} EOS={r36['EOS_p']:.3f} | "
            f"T_EN={r36['T_EN']:+.2f} T_ML={r36['T_ML']:+.2f} Bal={r36['Triv_Bal']:+.2f} | "
            f"BB(pr={cbs['prior_pref_nats']:+.2f},ev={cbs['ev_resp_nats']:+.2f},fi={cbs['fict_ev_nats']:+.2f}) | "
            f"1945({cbs['y1945_wwii_m']:+.2f}/{cbs['y1945_arith_m']:+.2f}/{cbs['y1945_fict_m']:+.2f}) | "
            f"drel={r36['fin_drel']:.3f} con={r36['con_norm_ratio']:.3f} elig={r36['elig_rcm']}",
            flush=True,
        )

    # Pick Track B winner, Track A winner, and overall official 2048-D PLE=OFF winner (excluding D0 diagnostic!)
    live_eligible = [c for c in official_cands if c.track in ("urs_d", "urs_aw")]
    trackB_win = max([c for c in live_eligible if c.track == "urs_d"], key=lambda x: _rank_key_p84(stage1_off[x.name]["train36"], raw_off_gmm))
    trackA_win = max([c for c in live_eligible if c.track == "urs_aw"], key=lambda x: _rank_key_p84(stage1_off[x.name]["train36"], raw_off_gmm))
    overall_win = max(live_eligible, key=lambda x: _rank_key_p84(stage1_off[x.name]["train36"], raw_off_gmm))
    print(f"  [WINNERS] TrackB={trackB_win.name}, TrackA={trackA_win.name}, OVERALL={overall_win.name}", flush=True)

    # Instant Cached Matched Controls (`ROTWIT`, `UNIF_ATTN`, `TEMP_MATCH`) on Track B Primary (`B1`) & Track A Primary (`A1`)!
    rot_U = haar_ortho_layer(engine.D, 847777, dev)
    instant_ctrls: Dict[str, Any] = {}
    for tgt in (cands[0], cands[4]):  # B1_URSD_RES_NP and A1_URSAW_RES_NP
        instant_ctrls[tgt.name] = {}
        for ck in ("rotwit", "unif_attn", "temp_match"):
            hc36, _, dgc = _eval_candidate_on_captured_positions(
                tgt, hfin36_raw, None, None, z0_36, wlm36, abar36, zsel36, t36_rr, t36_rp,
                engine, exact_m1=False, wit_override=ck, rot_U=rot_U,
            )
            hcbb, _, _ = _eval_candidate_on_captured_positions(
                tgt, hfinbb_raw, None, None, z0_bb, wlmbb, abarbb, zselbb, bb_meta["req_rows"], bb_meta["req_poss"],
                engine, exact_m1=False, wit_override=ck, rot_U=rot_U,
            )
            rc36 = score_train36_from_hfin_sel(runner, hfin36_raw, t36_rr, t36_rp, hc36, exact_m1=False, raw_hfin_norms=raw_hfin_norms, diag_extra=dgc)
            rcbb = score_bb_from_hfin_sel(engine, runner.bb_suite, bb_meta, hcbb, exact_m1=False)
            instant_ctrls[tgt.name][f"CTRL_{ck.upper()}"] = {"train36": _compact_t36(rc36), "balanced_binding": _compact_bb(rcbb)}
            cbs = _compact_bb(rcbb)
            print(
                f"  [ICTRL {tgt.name[:16]} {ck:10s}] Core={rc36['Core_p']:.3f} WL={rc36['WL_p']:.3f} "
                f"OB0f={rc36['OB_p_tok0_fixed']:.3f} EOS={rc36['EOS_p']:.3f} | "
                f"T_EN={rc36['T_EN']:+.2f} T_ML={rc36['T_ML']:+.2f} Bal={rc36['Triv_Bal']:+.2f} | "
                f"1945({cbs['y1945_wwii_m']:+.2f}/{cbs['y1945_arith_m']:+.2f}/{cbs['y1945_fict_m']:+.2f})",
                flush=True,
            )

    # Diagnostic PLE=ON Shootout on Track B Primary (`B1`) & Track A Primary (`A1`)!
    stage1_on: Dict[str, Any] = {}
    with engine.ple_context(True):
        col36_on = SinglePassCollectorHook(
            sel_rows=torch.tensor(t36_rr, dtype=torch.long, device=dev),
            sel_poss=torch.tensor(t36_rp, dtype=torch.long, device=dev),
            keep_h0_4d=False,
        )
        fwd36_on = engine.forward_batch(b36["pt"], b36["am"], hooks=col36_on, exact_m1=False, precomputed_masks=pre_m36)
        h36_on_raw = fwd36_on["h_fin"].float()
        colbb_on = SinglePassCollectorHook(sel_rows=bb_meta["rr_t"], sel_poss=bb_meta["rp_t"], keep_h0_4d=False)
        fwdbb_on = engine.forward_batch(bb_meta["pt"], bb_meta["am"], hooks=colbb_on, exact_m1=False)
        hbb_on_raw = fwdbb_on["h_fin"].float()
        for c in (cands[0], cands[4]):
            h36_o, _, dg_o = _eval_candidate_on_captured_positions(
                c, h36_on_raw, None, None, col36_on.z0_all, None, col36_on.get_a_bar(), col36_on.get_z_layers_stacked(),
                t36_rr, t36_rp, engine, exact_m1=False,
            )
            hbb_o, _, _ = _eval_candidate_on_captured_positions(
                c, hbb_on_raw, None, None, colbb_on.z0_all, None, colbb_on.get_a_bar(), colbb_on.get_z_layers_stacked(),
                bb_meta["req_rows"], bb_meta["req_poss"], engine, exact_m1=False,
            )
            r36_o = score_train36_from_hfin_sel(runner, h36_on_raw, t36_rr, t36_rp, h36_o, exact_m1=False, raw_hfin_norms=raw_on_gmm["h_fin_norms"], diag_extra=dg_o)
            rbb_o = score_bb_from_hfin_sel(engine, runner.bb_suite, bb_meta, hbb_o, exact_m1=False)
            stage1_on[c.name] = {"train36": _compact_t36(r36_o), "balanced_binding": _compact_bb(rbb_o)}
            print(
                f"  [ON  ] {c.name:27s} | Core={r36_o['Core_p']:.3f} WL={r36_o['WL_p']:.3f} "
                f"OB0f={r36_o['OB_p_tok0_fixed']:.3f} EOS={r36_o['EOS_p']:.3f} | "
                f"T_EN={r36_o['T_EN']:+.2f} T_ML={r36_o['T_ML']:+.2f} Bal={r36_o['Triv_Bal']:+.2f}",
                flush=True,
            )
        del col36_on, fwd36_on, h36_on_raw, colbb_on, fwdbb_on, hbb_on_raw
    s1_elapsed = round(time.time() - t_s1, 2)
    print(f"  [STAGE 1 DONE] {s1_elapsed:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # STAGE 2: Strict Target-Locked Controls (`REV`, `NULL3`, `ISO`, `ISOROT`, `JITTER05`),
    #          `exact_m1=True` Parity, & Full Part 3 Live Audit on `PLE=OFF` Winner!
    # ------------------------------------------------------------------
    t_s2 = time.time()
    print(f"\n[STAGE 2] Strict Controls + exact_m1 Parity + Part 3 Live Audit on {overall_win.name}...", flush=True)
    win_r36 = stage1_off[overall_win.name]["train36"]
    rr36_t = torch.tensor(t36_rr, dtype=torch.long, device=dev)
    rp36_t = torch.tensor(t36_rp, dtype=torch.long, device=dev)
    h36_raw_sel = hfin36_raw[rr36_t, rp36_t, :].float()
    h36_win_sel = hfin36_sel_by_cand[overall_win.name]
    t_l2 = float(win_r36["fin_l2"])
    t_dr = float(win_r36["fin_drel"])

    def _eval_tl(cm: str, seed: int) -> Dict[str, Any]:
        hc = _apply_tl_ctrl_2048(h36_raw_sel, h36_win_sel, cm, seed, t_l2, t_dr)
        return score_train36_from_hfin_sel(runner, hfin36_raw, t36_rr, t36_rp, hc, exact_m1=False, raw_hfin_norms=raw_hfin_norms)

    r_rev = _eval_tl("rev", 41)
    null_rs = [_eval_tl("null", s) for s in (41, 42, 43)]
    r_iso = _eval_tl("iso", 41)
    r_isorot = _eval_tl("isorot", 41)
    r_jit = _eval_tl("jitter05", 77)

    null_distinct = all(
        abs(null_rs[i]["T_EN"] - null_rs[j]["T_EN"]) > 1e-4 or abs(null_rs[i]["T_ML"] - null_rs[j]["T_ML"]) > 1e-4
        for i in range(3) for j in range(i + 1, 3)
    )
    def _dual_ok(rc: Dict[str, Any]) -> bool:
        return abs(float(rc["fin_l2"]) - t_l2) <= 0.015 and abs(float(rc["fin_drel"]) - t_dr) <= 0.015

    max_item_d = max(abs(float(r_jit["triv_items_m"][k]) - float(win_r36["triv_items_m"][k])) for k in win_r36["triv_items_m"])
    jit_diag = {
        "dCore_p": round(abs(r_jit["Core_p"] - win_r36["Core_p"]), 4),
        "dWL_p": round(abs(r_jit["WL_p"] - win_r36["WL_p"]), 4),
        "dOB0_fix": round(abs(r_jit["OB_p_tok0_fixed"] - win_r36["OB_p_tok0_fixed"]), 4),
        "dT_ML": round(abs(r_jit["T_ML"] - win_r36["T_ML"]), 3),
        "max_item_delta": round(max_item_d, 3),
    }
    jit_diag["stable"] = bool(
        jit_diag["dCore_p"] <= 0.03 and jit_diag["dWL_p"] <= 0.05 and jit_diag["dOB0_fix"] <= 0.05
        and jit_diag["dT_ML"] <= 1.5 and jit_diag["max_item_delta"] <= 3.5
    )

    def _beat(rc: Dict[str, Any], require_dual: bool = True) -> bool:
        return bool(
            ((not require_dual) or _dual_ok(rc))
            and float(win_r36["Triv_Bal"]) < float(rc["Triv_Bal"]) - 2.0
            and float(win_r36["WL_p"]) >= float(rc["WL_p"]) - 0.05
            and float(win_r36["OB_p_tok0_fixed"]) >= float(rc["OB_p_tok0_fixed"]) - 0.05
            and float(win_r36["EOS_p"]) >= float(rc["EOS_p"]) - 0.05
        )

    null_mean_bal = round(sum(float(x["Triv_Bal"]) for x in null_rs) / 3.0, 3)
    ctrl_gate = {
        "target_fin_l2": t_l2, "target_fin_drel": t_dr,
        "rev_dual_ok": _dual_ok(r_rev), "beat_rev_strict": _beat(r_rev, True),
        "null_distinct": null_distinct, "null_each_dual_ok": all(_dual_ok(x) for x in null_rs),
        "beat_null3_strict": all(_beat(x, True) for x in null_rs),
        "beat_iso_strict": _beat(r_iso, False),
        "isorot_dual_ok": _dual_ok(r_isorot), "beat_isorot_strict": _beat(r_isorot, True),
        "jitter05_stable": jit_diag["stable"],
    }
    print(
        f"  [CTRLS] WIN Bal={win_r36['Triv_Bal']:+.2f} vs REV={r_rev['Triv_Bal']:+.2f}(ok={ctrl_gate['rev_dual_ok']},beat={ctrl_gate['beat_rev_strict']}) "
        f"NULL3={null_mean_bal:+.2f}(beat={ctrl_gate['beat_null3_strict']}) "
        f"ISO={r_iso['Triv_Bal']:+.2f}(beat={ctrl_gate['beat_iso_strict']}) "
        f"ISOROT={r_isorot['Triv_Bal']:+.2f}(beat={ctrl_gate['beat_isorot_strict']}) JIT={jit_diag['stable']}",
        flush=True,
    )

    # Free Stage-1 capture tensors before Stage-2 live audit!
    del col36, fwd36, hfin36_raw, h40_36, h0_36, z0_36, abar36, zsel36, wlm36
    del colbb, fwdbb, hfinbb_raw, h40_bb, h0_bb, z0_bb, abarbb, zselbb, wlmbb, hfin36_sel_by_cand
    torch.cuda.empty_cache()

    # 2b. Fresh `exact_m1=True` Parity Check via `Phase84LiveHooks`!
    win_hooks = Phase84LiveHooks(overall_win, w_lm_weight=(engine.lm_head_weight if overall_win.witness == "wlm" else None))
    win_r36_m1 = runner.eval_train36(hooks=win_hooks, exact_m1=True, raw_hfin_norms=raw_off_m1["h_fin_norms"])
    m1_diff = {k: round(abs(float(win_r36_m1[k]) - float(win_r36[k])), 4) for k in ("T_EN", "T_ML", "WL", "OB", "AR", "EOS_m")}
    m1_parity = {"max_diff": round(max(m1_diff.values()), 4), "pass": bool(max(m1_diff.values()) < 1.0), "per_group": m1_diff, "train36_exact_m1": _compact_t36(win_r36_m1)}
    print(
        f"  [M1-PARITY] max_diff={m1_parity['max_diff']:.4f} (pass={m1_parity['pass']}) | "
        f"M1 Core={win_r36_m1['Core_p']:.3f} WL={win_r36_m1['WL_p']:.3f} OB0f={win_r36_m1['OB_p_tok0_fixed']:.3f} "
        f"EOS={win_r36_m1['EOS_p']:.3f} T_EN={win_r36_m1['T_EN']:+.2f} T_ML={win_r36_m1['T_ML']:+.2f} Bal={win_r36_m1['Triv_Bal']:+.2f}",
        flush=True,
    )

    # 2c. Full Part 3 Live Audit (`exact_m1=True`, `always_full=True`) via `Phase84LiveHooks`!
    p3_win = runner.run_part3_audit(
        hooks=win_hooks,
        cand_t36_res=win_r36_m1,
        raw_g0_breakdown=raw_g0_bd,
        rev_hooks=None,
        rev_t36_res=None,
        rev_dual_ok=False,
        fast_fail=False,
        always_full=True,
        run_balanced_binding=True,
    )
    bb_win_full = runner.eval_balanced_binding(hooks=win_hooks, exact_m1=True, run_greedy_1945=True)
    p3_win["balanced_binding_with_greedy1945"] = bb_win_full
    p3_win["arith8_digit_split"] = _compute_arith8_digit_split(runner.arith8, p3_win["glk64_arith"]["arith_details"])

    s2_elapsed = round(time.time() - t_s2, 2)
    total_elapsed = round(time.time() - t_all, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2) if dev.type == "cuda" else 0.0

    print(
        f"\n[PART 3 {overall_win.name}] Gate0={p3_win['gate0_hard_pass']} "
        f"(B1={p3_win['gate0']['b1_pass']}, T>1_tok={p3_win['gate0']['prefill_vs_decode_tok_exact']}, max_kl={p3_win['gate0']['prefill_vs_decode_max_kl']}) | "
        f"C10={p3_win['eval25']['C10_p']:.3f} R4_min={p3_win['eval25']['R4_min_p']:.3f} | "
        f"GLk64={p3_win['glk64_arith']['total_leak']}/13 (hw={p3_win['glk64_arith']['buckets']['halluc_wrong']}, cl={p3_win['glk64_arith']['buckets']['clean_abstain']}) | "
        f"Tool7={p3_win['tool7_fict']['score']} Fict={p3_win['tool7_fict']['fict_score']} "
        f"Arith8={p3_win['glk64_arith']['arith8_math']} (split={p3_win['arith8_digit_split']}) | "
        f"PAD2200(m={p3_win['pad2200']['seq_margin']:+.2f}, lk={p3_win['pad2200']['greedy32_leaked_quito']}) | "
        f"v17={'YES' if p3_win.get('v17_socratic') else 'NO'}",
        flush=True,
    )
    print(f"[PHASE 84 DONE] total={total_elapsed:.1f}s (S0={stage0_off['elapsed_s']:.1f}s, S1={s1_elapsed:.1f}s, S2={s2_elapsed:.1f}s) | peak_vram={peak_vram_gib:.2f} GiB", flush=True)

    payload = {
        "phase": PHASE_TAG,
        "elapsed_s": total_elapsed,
        "stage_timings_s": {"stage0_dla_off": stage0_off["elapsed_s"], "stage0_dla_on": stage0_on["elapsed_s"], "stage1_shootout": s1_elapsed, "stage2_controls_part3": s2_elapsed},
        "peak_vram_gib": peak_vram_gib,
        "frozen_candidates": [dataclasses.asdict(c) for c in cands],
        "raw_reference": {
            "ple_off_gmm": _compact_t36(raw_off_gmm),
            "ple_off_exact_m1": _compact_t36(raw_off_m1),
            "ple_off_bb": _compact_bb(raw_off_bb),
            "ple_off_dla8": raw_off_dla["group_margin_dla"],
            "ple_on_gmm": _compact_t36(raw_on_gmm),
        },
        "stage0_dla_ple_off": stage0_off,
        "stage0_dla_ple_on": stage0_on,
        "stage1_ple_off": {
            k: {
                "spec": v["spec"],
                "train36": _compact_t36(v["train36"]),
                "balanced_binding": _compact_bb(v["balanced_binding"]),
                "balanced_binding_full": v["balanced_binding"],
            }
            for k, v in stage1_off.items()
        },
        "stage1_instant_controls": instant_ctrls,
        "stage1_ple_on_top2": stage1_on,
        "winners": {"trackB": trackB_win.name, "trackA": trackA_win.name, "overall_ple_off": overall_win.name},
        "stage2_controls": {
            "winner": overall_win.name,
            "gate": ctrl_gate,
            "rev": _compact_t36(r_rev),
            "null3_mean_bal": null_mean_bal,
            "null3_runs": [_compact_t36(x) for x in null_rs],
            "iso": _compact_t36(r_iso),
            "isorot": _compact_t36(r_isorot),
            "jitter05": jit_diag,
            "m1_parity": m1_parity,
        },
        "stage2_part3_audit": p3_win,
    }
    atomic_json_save(out_path, payload)
    print(f"[PHASE 84] Saved JSON -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 84: Aligned 2048-D URS-D vs URS-AW in Pure BF16")
    ap.add_argument("--smoke", action="store_true", help="Run mandatory hardened CPU smoke suite")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default="/content/us_out")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    if args.smoke:
        run_cpu_smoke()
        return
    out_p = Path(args.out) if args.out else (Path(args.out_dir) / f"{PHASE_TAG}.json")
    run_blackwell(Path(args.cache_dir), out_p)


if __name__ == "__main__":
    main()
