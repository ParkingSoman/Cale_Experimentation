#!/usr/bin/env python3
"""
Phase 1: Pure-BF16 Unified Contextual-Invariance (ANOVA-Wiener) 35B Oracle (`oracle_35b_unified_ctx_wiener_bf16.py`)
====================================================================================================================
Pure unquantized BF16 (`PLE=OFF` primary, `0` SGD, `0` quantization, `TF32=False`, `det==0.0`, `no_dc==0.0`,
`0` edits to `bf16_fast_engine.py`, Room 4 strictly sealed, `0%` overlap with held-out/sealed eval suites).

Unifies `PLE=OFF` cure, `MoE` purification (neuron + residual output subspace), and `DeltaNet` purification
(head + output subspace) under ONE exact first-principles law — the **Within-Token Law of Total Variance (ANOVA)**:

  1. Place each distinct target token `x` (stratified across ALL `W_lm` norm deciles — general vocab, zero words,
     zero digit-op probes!) at the EXACT SAME steady-state position `pos in [16..31]` across `M = 8` matched-length
     `T = 32` contexts (`4` random IID prefixes + `4` algebraic relational prefixes: copy `[A,A]`, reverse `[A,rev(A)]`,
     cyclic shift `[A,shift(A)]`, and key-value binding `[k1,v1,...,k_q]`).
  2. Exact unbiased ANOVA decomposition in identical physical units across ALL 40 layers:
       - Static Identity (context-invariant mean):      `C_static = E_x[mu(x) mu(x)^T] - (1/M) C_ctx` (PSD clamped)
       - Contextual Reasoning (within-token variance):  `C_ctx    = E_{x,m}[(y - mu(x))(y - mu(x))^T]` (Bessel `M-1`)
  3. Strictly symmetric contractive Matrix Wiener operator (FP64, trace-relative ridge `eps`, `0 <= W_sym <= I`):
       `W_sym = I - beta * C_s^{1/2} (C_s + (1/gamma) C_c + eps I)^{-1} C_s^{1/2}`
     - Guarantees `sigma_max(W_sym) <= 1.0`, exact `f(0) = 0`, and `W_sym v = v` (`gain = 1.0`) on ALL unvisited
       out-of-distribution (OOD) directions!
  4. Identity-preserving empirical-Bayes continuous MoE neuron gain (`fp32`, `s_L = 1.0` strictly contractive):
       `g_i = (E_ctx_i^p + tau_0) / (E_ctx_i^p + lam * E_static_i^p + tau_0)`
     - Unvisited/rare reasoning neurons shrink toward `1.0` (never blindly deleted!); only consistently high-static
       dictionary lookup neurons attenuate smoothly.
  5. Strict 2x2 factorial (`g` alone, `W_res` alone, `W_dn` alone) -> sequential refit combos -> brutal matched
     controls (`CTRL_Reversed_Wiener`, `CTRL_Random_Subspace`, `CTRL_Shared_Swap`, `CTRL_WrongBand_MoE`,
     `CTRL_WrongBand_DN`) -> full uncoached live audit + `v17_strict` Socratic -> export `/content/us_out/locked_oracle_spec_bf16.pt`.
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
    DeltaNetContext,
    NLContext,
    OperatorHooks,
    PhaseRunner,
    Qwen4BF16Engine,
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    haar_ortho_layer,
    linear_m1_exact,
    shared_expert_exact,
)
from oracle_35b_band_purify_bf16 import (  # noqa: E402
    _compact_part3_full,
    _rank_oracle_candidate,
    eval_masked_moe_bf16,
)
from peak_restore_deconfound_bf16 import eval_split_nl  # noqa: E402
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "oracle_35b_unified_ctx_wiener_bf16"


# ---------------------------------------------------------------------------
# 1. Exact Symmetric Contractive Matrix Wiener Solver (FP64, OOD-Safe!)
# ---------------------------------------------------------------------------

def _sym_psd_clip(M: torch.Tensor) -> torch.Tensor:
    Ms = 0.5 * (M + M.T)
    ev, V = torch.linalg.eigh(Ms)
    ev = ev.clamp_min(0.0)
    return (V * ev.unsqueeze(0)) @ V.T


@torch.no_grad()
def build_symmetric_wiener_matrix(
    C_ctx: torch.Tensor,     # [D, D] fp64 PSD
    C_static: torch.Tensor,  # [D, D] fp64 PSD
    gamma: float = 4.0,
    beta: float = 0.95,
    ridge_rel: float = 0.02,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Exact FP64 strictly symmetric contractive Wiener operator:
        W_sym = I - beta * C_s^{1/2} (C_s + (1/gamma) C_c + eps I)^{-1} C_s^{1/2}
    Properties:
      - Strictly symmetric (`W == W.T`), eigenvalues in `[1 - beta, 1.0]`, `sigma_max(W) <= 1.0`.
      - Exact `W v = v` on any unvisited OOD direction (`C_s v = 0`).
      - Exact `f(0) = 0` (`no_dc == 0.0`).
    """
    D = int(C_ctx.shape[0])
    Cc = _sym_psd_clip(C_ctx.double().cpu())
    Cs = _sym_psd_clip(C_static.double().cpu())
    tr_s = float(torch.trace(Cs).item())
    tr_c = float(torch.trace(Cc).item())
    if tr_s <= 1e-18:
        eye = torch.eye(D, dtype=torch.float32)
        return eye, {"tr_s": tr_s, "tr_c": tr_c, "s_frac": 0.0, "min_eig": 1.0, "max_eig": 1.0, "mean_eig": 1.0, "eff_cut": 0.0}

    eps = max(1e-12, float(ridge_rel) * tr_s / float(D))
    ev_s, V_s = torch.linalg.eigh(Cs)
    ev_s = ev_s.clamp_min(0.0)
    Cs_half = (V_s * ev_s.sqrt().unsqueeze(0)) @ V_s.T

    denom = Cs + (1.0 / max(float(gamma), 1e-6)) * Cc + eps * torch.eye(D, dtype=torch.float64)
    denom = 0.5 * (denom + denom.T)
    L_chol = torch.linalg.cholesky(denom)
    # Solve denom^{-1} C_s^{1/2} via Cholesky for exact FP64 stability
    X_sol = torch.cholesky_solve(Cs_half, L_chol)
    K_mat = Cs_half @ X_sol
    K_mat = 0.5 * (K_mat + K_mat.T)
    # Clamp eigenvalues of K_mat strictly into [0, 1] against tiny fp64 rounding
    kev, kV = torch.linalg.eigh(K_mat)
    kev = kev.clamp(0.0, 1.0)
    K_clean = (kV * kev.unsqueeze(0)) @ kV.T
    W = torch.eye(D, dtype=torch.float64) - float(beta) * K_clean
    W = 0.5 * (W + W.T)
    wev = (1.0 - float(beta) * kev).clamp(0.0, 1.0)

    diag = {
        "tr_s": round(tr_s, 6),
        "tr_c": round(tr_c, 6),
        "s_frac": round(tr_s / max(tr_s + tr_c, 1e-12), 4),
        "min_eig": round(float(wev.min().item()), 4),
        "max_eig": round(float(wev.max().item()), 4),
        "mean_eig": round(float(wev.mean().item()), 4),
        "eff_cut": round(float((1.0 - wev).sum().item()), 2),
        "frac_lt_05": round(float((wev < 0.5).float().mean().item()), 4),
    }
    return W.to(torch.float32).contiguous(), diag


@torch.no_grad()
def build_haar_rotated_control(W: torch.Tensor, seed: int) -> torch.Tensor:
    """Exact singular-value & eigenvalue matched Haar-rotated control: `Q W Q^T`."""
    D = int(W.shape[0])
    Q = haar_ortho_layer(D, seed=seed, device=W.device).float()
    Wc = Q @ W.float() @ Q.T
    return (0.5 * (Wc + Wc.T)).contiguous()


def _apply_sym_mat(y: torch.Tensor, W: torch.Tensor, exact_m1: bool) -> torch.Tensor:
    """Applies `y @ W.T` (row-vector convention, bit-exact under `exact_m1=True`, `no_dc==0.0`)."""
    orig_dtype = y.dtype
    Wd = W.to(device=y.device, dtype=torch.float32)
    if exact_m1:
        out = linear_m1_exact(y.float(), Wd)
    else:
        out = F.linear(y.float(), Wd)
    return out.to(orig_dtype)


# ---------------------------------------------------------------------------
# 2. Unified Hook Supporting `sh`, `MoE` (Neuron + Subspace), & `DeltaNet` (Head + Subspace)
# ---------------------------------------------------------------------------

class UnifiedANOVAWienerHooks(OperatorHooks):
    """
    Zero-mutation, strictly contractive pure-BF16 plugin supporting:
      - `sh_scales[L]` & `sh_mats[L]`: `L01–03` `PLE=OFF` cure (scalar or symmetric Wiener matrix!)
      - `moe_neuron_masks[L]`: FP32 continuous empirical-Bayes contextual neuron gain `[E, C]`
      - `moe_out_mats[L]`: FP32 symmetric contractive output-subspace Wiener matrix `W_res[L]` `[D, D]`
      - `dn_head_masks[L]`: FP32 DeltaNet post-norm head gains `[H_v]` (applied with `frozen_inv_rms=True`!)
      - `dn_out_mats[L]`: FP32 symmetric contractive DeltaNet output-subspace Wiener matrix `W_dn[L]` `[D, D]`
    All transformations are exact `f(0) = 0`, strictly contractive (`sigma_max <= 1.0`), and `exact_m1`-exact.
    """

    def __init__(
        self,
        name: str,
        engine: Any,
        sh_scales: Optional[Dict[int, float]] = None,
        sh_mats: Optional[Dict[int, torch.Tensor]] = None,
        moe_neuron_masks: Optional[Dict[int, torch.Tensor]] = None,
        moe_out_mats: Optional[Dict[int, torch.Tensor]] = None,
        dn_head_masks: Optional[Dict[int, torch.Tensor]] = None,
        dn_out_mats: Optional[Dict[int, torch.Tensor]] = None,
        ple_enabled: bool = False,
    ) -> None:
        self.name = name
        self.engine = engine
        self.sh_scales = dict(sh_scales or {})
        self.sh_mats = {int(k): v.to(device=engine.device, dtype=torch.float32).contiguous() for k, v in (sh_mats or {}).items()}
        self.moe_neuron_masks = {int(k): v.to(device=engine.device, dtype=torch.float32).contiguous() for k, v in (moe_neuron_masks or {}).items()}
        self.moe_out_mats = {int(k): v.to(device=engine.device, dtype=torch.float32).contiguous() for k, v in (moe_out_mats or {}).items()}
        self.dn_head_masks = {int(k): v.to(device=engine.device, dtype=torch.float32).contiguous() for k, v in (dn_head_masks or {}).items()}
        self.dn_out_mats = {int(k): v.to(device=engine.device, dtype=torch.float32).contiguous() for k, v in (dn_out_mats or {}).items()}
        self.ple_enabled = ple_enabled

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        ss = float(self.sh_scales.get(L, 1.0))
        sm = self.sh_mats.get(L)
        nmask = self.moe_neuron_masks.get(L)
        mmat = self.moe_out_mats.get(L)
        if ss == 1.0 and sm is None and nmask is None and mmat is None:
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}

        want_sh = (ss != 0.0)
        if nmask is not None:
            if hasattr(self.engine, "moe_bf16"):
                layer = self.engine.layers[L]
                y_sh = shared_expert_exact(layer.mlp, ctx.m_full, exact_m1=ctx.exact_m1) if want_sh else None
                y_moe = eval_masked_moe_bf16(
                    self.engine.moe_bf16[L], ctx.m_full, layer.mlp.gate.weight, nmask, exact_m1=ctx.exact_m1
                )
            else:
                blk = self.engine.layers[L].dense_mlp
                fc1_w, fc2_w = blk.fc1.weight, blk.fc2.weight
                half = int(fc1_w.shape[0]) // 2
                hid = F.silu(linear_m1_exact(ctx.m_full, fc1_w) if ctx.exact_m1 else blk.fc1(ctx.m_full))
                h0 = hid[:, :half]
                h1 = hid[:, half:] * nmask.to(device=hid.device, dtype=hid.dtype).unsqueeze(0)
                y_sh = (linear_m1_exact(h0, fc2_w[:, :half]) if ctx.exact_m1 else F.linear(h0, fc2_w[:, :half])) if want_sh else None
                y_moe = linear_m1_exact(h1, fc2_w[:, half:]) if ctx.exact_m1 else F.linear(h1, fc2_w[:, half:])
        else:
            y_sh, y_moe = eval_split_nl(self.engine, L, ctx.m_full, exact_m1=ctx.exact_m1, want_sh=want_sh, want_moe=True)

        assert y_moe is not None
        if mmat is not None:
            y_moe = _apply_sym_mat(y_moe, mmat, exact_m1=ctx.exact_m1)

        if y_sh is not None and want_sh:
            if sm is not None:
                y_sh = _apply_sym_mat(y_sh, sm, exact_m1=ctx.exact_m1)
            if ss != 1.0:
                y_sh = (y_sh.float() * ss).to(ctx.m_full.dtype)
            # Match native BF16 addition cast order
            return (y_sh + y_moe).to(ctx.m_full.dtype), {}
        return y_moe.to(ctx.m_full.dtype), {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        hmask = self.dn_head_masks.get(L)
        dmat = self.dn_out_mats.get(L)
        if hmask is None and dmat is None:
            return None
        if hmask is not None:
            m_dev = hmask.to(device=ctx.o_pre_norm.device, dtype=torch.float32).view(1, 1, -1, 1)
            cao_eff = (ctx.o_pre_norm.float() * m_dev).to(ctx.o_pre_norm.dtype)
            # Freeze raw inv_rms so RMSNorm cannot cancel positive head scaling!
            ao = ctx.apply_norm_and_out(cao_eff, frozen_inv_rms=True)
        else:
            ao = ctx.ao_raw
        if dmat is not None:
            ao = _apply_sym_mat(ao, dmat, exact_m1=ctx.exact_m1)
        return ao


# ---------------------------------------------------------------------------
# 3. Matched-Token Context-Variance (ANOVA) Batch Builder (`0` Words, `0` Overlap!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_matched_token_anova_batches(
    engine: Any,
    n_groups: int = 64,
    n_contexts: int = 8,
    seq_len: int = 32,
    seed: int = 202612,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Zero-human-text, zero-pos-0-confound, zero-vocab-confound ANOVA probe:
      - Returns `ids` of shape `[n_groups, n_contexts, seq_len]` where `half = seq_len // 2`:
        * For EVERY group `g` and EVERY target slot `p in [half..seq_len-1]`, the target token
          `ids[g, :, p]` is 100% IDENTICAL across all `M = n_contexts` contexts!
        * Target tokens are stratified `50%` from top-20% highest-norm `W_lm` rows + `50%`
          uniformly strided across the full vocabulary (zero ASCII/English bias, zero digit-op leak!).
        * Prefixes `ids[g, m, :half]` span `M = 8` diverse contexts:
            - `m = 0..3`: 4 independent random IID prefixes from the same general vocab pool.
            - `m = 4`: `[A, A]` identity copy (`prefix == target`).
            - `m = 5`: `[rev(A), A]` reversal symmetry.
            - `m = 6`: `[shift(A), A]` cyclic shift symmetry.
            - `m = 7`: key-value binding prefix interleaving target tokens with random keys/values
                       (strictly before target completion!).
    """
    V = int(engine.V)
    half = seq_len // 2
    w_lm = engine.lm_head_weight.detach().float().cpu()
    norms = w_lm.norm(dim=-1)
    # Exclude special control tokens `< 2` and top special block near eos if V > 1000
    valid_lo = 2
    valid_hi = min(V, 248000) if V > 10000 else V
    valid_ids = torch.arange(valid_lo, valid_hi, dtype=torch.long)
    v_norms = norms[valid_ids]
    order_desc = valid_ids[torch.argsort(v_norms, descending=True)]

    n_valid = int(valid_ids.numel())
    n_hi_pool = max(16, n_valid // 5)
    hi_pool = order_desc[:n_hi_pool]

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Build stratified target blocks [n_groups, half]
    n_tgt_total = n_groups * half
    n_hi_pick = n_tgt_total // 2
    n_unif_pick = n_tgt_total - n_hi_pick

    hi_idx = torch.randperm(int(hi_pool.numel()), generator=gen)[:n_hi_pick] if int(hi_pool.numel()) >= n_hi_pick else torch.randint(0, int(hi_pool.numel()), (n_hi_pick,), generator=gen)
    unif_idx = torch.randperm(n_valid, generator=gen)[:n_unif_pick] if n_valid >= n_unif_pick else torch.randint(0, n_valid, (n_unif_pick,), generator=gen)
    tgt_flat = torch.cat([hi_pool[hi_idx], valid_ids[unif_idx]], dim=0)
    tgt_flat = tgt_flat[torch.randperm(n_tgt_total, generator=gen)]
    targets = tgt_flat.view(n_groups, half)

    # General vocab pool for IID prefixes (same distribution as targets!)
    ids = torch.empty((n_groups, n_contexts, seq_len), dtype=torch.long)
    for g in range(n_groups):
        tgt = targets[g]  # [half]
        ids[g, :, half:] = tgt.unsqueeze(0).expand(n_contexts, half)
        for m in range(n_contexts):
            if m < 4:
                # 4 independent IID general-vocab prefixes
                r_idx = torch.randint(0, n_valid, (half,), generator=gen)
                ids[g, m, :half] = valid_ids[r_idx]
            elif m == 4:
                # Identity copy [A, A]
                ids[g, m, :half] = tgt
            elif m == 5:
                # Reversal [rev(A), A]
                ids[g, m, :half] = torch.flip(tgt, dims=[0])
            elif m == 6:
                # Cyclic shift [shift(A), A]
                ids[g, m, :half] = torch.roll(tgt, shifts=max(1, half // 4), dims=0)
            else:
                # Key-value binding prefix: pairs (tgt[2j], rand_val) so target positions echo bound keys/pairs
                pref = torch.empty((half,), dtype=torch.long)
                r_vals = valid_ids[torch.randint(0, n_valid, (half,), generator=gen)]
                for j in range(half):
                    pref[j] = tgt[(j * 2) % half] if (j % 2 == 0) else r_vals[j]
                ids[g, m, :half] = pref

    meta = {
        "n_groups": n_groups,
        "n_contexts": n_contexts,
        "seq_len": seq_len,
        "target_pos_start": half,
        "n_target_evals": int(n_groups * n_contexts * half),
        "n_unique_targets": int(tgt_flat.unique().numel()),
    }
    return ids, meta


# ---------------------------------------------------------------------------
# 4. Native-Bit-Exact Multi-Component ANOVA Collector (MoE + Shared + DeltaNet)
# ---------------------------------------------------------------------------

class ExactANOVARecorderHooks(OperatorHooks):
    """
    Collects exact unbiased Within-Token ANOVA moments (`C_ctx`, `C_static`, per-neuron `E_ctx`, `E_static`,
    routing coverage `rout_cnt`, and DeltaNet post-norm head + output moments) across target positions
    `pos >= seq_len // 2` while propagating the EXACT native BF16 forward pass (bit-identical to `base_hooks`!).
    """

    def __init__(
        self,
        engine: Any,
        n_contexts: int,
        seq_len: int,
        record_moe_neurons: bool = True,
        record_moe_cov: bool = True,
        record_sh_cov_layers: Sequence[int] = (),
        record_dn: bool = True,
        base_hooks: Optional[UnifiedANOVAWienerHooks] = None,
        split_half_check_layers: Sequence[int] = (),
    ) -> None:
        self.name = "ExactANOVARecorder"
        self.engine = engine
        self.M = int(n_contexts)
        self.T = int(seq_len)
        self.half = self.T // 2
        self.record_moe_neurons = bool(record_moe_neurons)
        self.record_moe_cov = bool(record_moe_cov)
        self.sh_cov_set = set(int(L) for L in record_sh_cov_layers)
        self.record_dn = bool(record_dn)
        self.base_hooks = base_hooks
        self.ple_enabled = False
        self.is_real_moe = hasattr(engine, "moe_bf16")
        self.R = int(engine.R)
        self.D = int(engine.D)
        self.split_check_set = set(int(L) for L in split_half_check_layers)
        self._cur_batch_idx = 0

        # Allocate FP64 covariance accumulators on CPU/GPU (store on CPU to keep VRAM ultra-low!)
        self.moe_S_mu: Dict[int, torch.Tensor] = {}
        self.moe_S_ctx: Dict[int, torch.Tensor] = {}
        self.sh_S_mu: Dict[int, torch.Tensor] = {}
        self.sh_S_ctx: Dict[int, torch.Tensor] = {}
        self.dn_S_mu: Dict[int, torch.Tensor] = {}
        self.dn_S_ctx: Dict[int, torch.Tensor] = {}
        self.dn_head_Ez2: Dict[int, torch.Tensor] = {}
        self.dn_head_Emu2: Dict[int, torch.Tensor] = {}
        self.dn_out_w_blocks: Dict[int, torch.Tensor] = {}

        # Split-half diagnostics (even vs odd batches)
        self.split_moe_S_mu: Dict[int, List[torch.Tensor]] = {
            L: [torch.zeros((self.D, self.D), dtype=torch.float64), torch.zeros((self.D, self.D), dtype=torch.float64)]
            for L in self.split_check_set
        }
        self.split_moe_S_ctx: Dict[int, List[torch.Tensor]] = {
            L: [torch.zeros((self.D, self.D), dtype=torch.float64), torch.zeros((self.D, self.D), dtype=torch.float64)]
            for L in self.split_check_set
        }

        # Per-neuron MoE ANOVA accumulators (on GPU for blazing speed!)
        self.neur_Ez2: Dict[int, torch.Tensor] = {}
        self.neur_Emu2: Dict[int, torch.Tensor] = {}
        self.neur_rcnt: Dict[int, torch.Tensor] = {}
        self.dn_norm2: Dict[int, torch.Tensor] = {}

        self.n_slots_total = 0
        for L in range(self.R):
            if self.record_moe_cov:
                self.moe_S_mu[L] = torch.zeros((self.D, self.D), dtype=torch.float64)
                self.moe_S_ctx[L] = torch.zeros((self.D, self.D), dtype=torch.float64)
            if L in self.sh_cov_set:
                self.sh_S_mu[L] = torch.zeros((self.D, self.D), dtype=torch.float64)
                self.sh_S_ctx[L] = torch.zeros((self.D, self.D), dtype=torch.float64)
            if self.record_moe_neurons:
                if self.is_real_moe:
                    dn = engine.moe_bf16[L].down_proj  # [E, D, C]
                    E, _, C = dn.shape
                    self.neur_Ez2[L] = torch.zeros((E, C), device=engine.device, dtype=torch.float64)
                    self.neur_Emu2[L] = torch.zeros((E, C), device=engine.device, dtype=torch.float64)
                    self.neur_rcnt[L] = torch.zeros((E, C), device=engine.device, dtype=torch.float32)
                    self.dn_norm2[L] = dn.float().pow(2).sum(dim=1).double().contiguous()  # [E, C]
                else:
                    fc2 = engine.layers[L].dense_mlp.fc2.weight
                    half_h = int(fc2.shape[1]) // 2
                    self.neur_Ez2[L] = torch.zeros((half_h,), device=engine.device, dtype=torch.float64)
                    self.neur_Emu2[L] = torch.zeros((half_h,), device=engine.device, dtype=torch.float64)
                    self.neur_rcnt[L] = torch.zeros((half_h,), device=engine.device, dtype=torch.float32)
                    self.dn_norm2[L] = fc2[:, half_h:].float().pow(2).sum(dim=0).double().contiguous()
            if self.record_dn and engine.layers[L].layer_type == "linear_attention":
                self.dn_S_mu[L] = torch.zeros((self.D, self.D), dtype=torch.float64)
                self.dn_S_ctx[L] = torch.zeros((self.D, self.D), dtype=torch.float64)
                la = engine.layers[L].linear_attn
                dv = int(la.head_v_dim)
                Hv = int(getattr(la, "num_v_heads", int(la.value_dim) // dv))
                self.dn_head_Ez2[L] = torch.zeros((Hv,), dtype=torch.float64)
                self.dn_head_Emu2[L] = torch.zeros((Hv,), dtype=torch.float64)
                # Precompute head output Gram matrices G_h = W_out_h^T W_out_h ([Hv, dv, dv]) on device
                w_out = la.out_proj.weight.detach().float().view(self.D, Hv, dv)  # [D, Hv, dv]
                self.dn_out_w_blocks[L] = torch.einsum("dhi,dhj->hij", w_out, w_out).to(engine.device).contiguous()

    def _accum_vec_anova(
        self,
        y_flat: torch.Tensor,  # [B*T, D]
        B: int,
        T: int,
        S_mu_dst: torch.Tensor,
        S_ctx_dst: torch.Tensor,
        split_dst: Optional[Tuple[List[torch.Tensor], List[torch.Tensor]]] = None,
    ) -> None:
        G_b = B // self.M
        y4 = y_flat.view(G_b, self.M, T, self.D)[:, :, self.half :, :].double()  # [G_b, M, T_tgt, D]
        mu = y4.mean(dim=1)  # [G_b, T_tgt, D]
        delta = y4 - mu.unsqueeze(1)  # [G_b, M, T_tgt, D]
        mu2 = mu.reshape(-1, self.D)
        d2 = delta.reshape(-1, self.D)
        smu = (mu2.T @ mu2).cpu()
        sctx = (d2.T @ d2).cpu()
        S_mu_dst.add_(smu)
        S_ctx_dst.add_(sctx)
        if split_dst is not None:
            half_i = self._cur_batch_idx % 2
            split_dst[0][half_i].add_(smu)
            split_dst[1][half_i].add_(sctx)

    def edit_nl(self, ctx: NLContext) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        L = int(ctx.L)
        B = int(ctx.B)
        T = int(ctx.T)
        assert ctx.act_idx is None and B % self.M == 0 and T == self.T, "ANOVA collector expects unpadded [G_b*M, T] batches"
        G_b = B // self.M
        T_tgt = T - self.half
        if L == 0:
            self.n_slots_total += G_b * T_tgt

        bh = self.base_hooks
        ss = float(bh.sh_scales.get(L, 1.0)) if bh is not None else 1.0
        sm = bh.sh_mats.get(L) if bh is not None else None
        nmask = bh.moe_neuron_masks.get(L) if bh is not None else None
        mmat = bh.moe_out_mats.get(L) if bh is not None else None
        want_sh = (ss != 0.0) or (L in self.sh_cov_set)

        if not self.is_real_moe:
            blk = self.engine.layers[L].dense_mlp
            fc1_w, fc2_w = blk.fc1.weight, blk.fc2.weight
            half_h = int(fc1_w.shape[0]) // 2
            hid = F.silu(linear_m1_exact(ctx.m_full, fc1_w) if ctx.exact_m1 else blk.fc1(ctx.m_full))
            h0, h1 = hid[:, :half_h], hid[:, half_h:]
            if nmask is not None:
                h1 = h1 * nmask.to(device=h1.device, dtype=h1.dtype).unsqueeze(0)
            y_sh = (linear_m1_exact(h0, fc2_w[:, :half_h]) if ctx.exact_m1 else F.linear(h0, fc2_w[:, :half_h])) if want_sh else None
            y_moe = linear_m1_exact(h1, fc2_w[:, half_h:]) if ctx.exact_m1 else F.linear(h1, fc2_w[:, half_h:])
            if self.record_moe_neurons:
                h1_4 = h1.view(G_b, self.M, T, half_h)[:, :, self.half :, :].double()
                mu_h = h1_4.mean(dim=1)
                self.neur_Emu2[L].add_(mu_h.pow(2).sum(dim=(0, 1)))
                self.neur_Ez2[L].add_(h1_4.pow(2).mean(dim=1).sum(dim=(0, 1)))
                self.neur_rcnt[L].add_((h1_4.abs() > 0).float().sum(dim=(0, 1, 2)))
        else:
            layer = self.engine.layers[L]
            moe_mod = self.engine.moe_bf16[L]
            x_flat = ctx.m_full
            N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
            K = int(moe_mod.top_k)
            y_sh = shared_expert_exact(layer.mlp, x_flat, exact_m1=ctx.exact_m1) if want_sh else None

            if not self.record_moe_neurons:
                if nmask is not None:
                    y_moe = eval_masked_moe_bf16(moe_mod, x_flat, layer.mlp.gate.weight, nmask, exact_m1=ctx.exact_m1)
                else:
                    y_moe = moe_mod(x_flat, layer.mlp.gate.weight, exact_m1=ctx.exact_m1)
            else:
                # Exact native BF16MoEGPU.forward (`exact_m1=False`) path -> BIT-IDENTICAL trajectory!
                rl = linear_m1_exact(x_flat.float(), layer.mlp.gate.weight.float()) if ctx.exact_m1 else F.linear(x_flat.float(), layer.mlp.gate.weight.float())
                tv, ti = torch.topk(rl, k=K, dim=-1)
                tw = F.softmax(tv, dim=-1)  # [N, K] fp32
                flat_e = ti.reshape(-1)
                flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
                flat_w = tw.reshape(-1)
                order = torch.argsort(flat_e, stable=True)
                tok_s = flat_tok.index_select(0, order)
                w_s = flat_w.index_select(0, order)
                x_s = x_flat.index_select(0, tok_s).contiguous()
                counts = torch.bincount(flat_e, minlength=moe_mod.num_experts)
                offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
                gu_out = F.grouped_mm(x_s, moe_mod.gate_up_proj.transpose(1, 2), offs=offs)
                gp, up = gu_out.chunk(2, dim=-1)
                act = (F.silu(gp) * up).contiguous()  # [N*K, C] bf16
                if nmask is not None:
                    e_s = flat_e.index_select(0, order)
                    nm_b = nmask.to(device=act.device, dtype=act.dtype)
                    act = (act * nm_b.index_select(0, e_s)).contiguous()

                # Reconstruct per-slot weighted activations [N, K, C] for target positions ONLY (deterministic, 0 atomicAdd!)
                E_n, C_n = int(moe_mod.num_experts), int(act.shape[1])
                act_slots = torch.empty((N * K, C_n), device=x_flat.device, dtype=torch.float32)
                act_slots.index_copy_(0, order, act.float() * w_s.unsqueeze(-1))
                act_4 = act_slots.view(G_b, self.M, T, K, C_n)[:, :, self.half :, :, :]  # [G_b, M, T_tgt, K, C]
                ti_4 = ti.view(G_b, self.M, T, K)[:, :, self.half :, :]                 # [G_b, M, T_tgt, K]
                n_sl = G_b * T_tgt
                buf_sum = torch.zeros((n_sl * E_n, C_n), device=x_flat.device, dtype=torch.float32)
                buf_sum2 = torch.zeros((n_sl * E_n, C_n), device=x_flat.device, dtype=torch.float32)
                buf_cnt = torch.zeros((n_sl * E_n,), device=x_flat.device, dtype=torch.float32)
                sl_base = (torch.arange(n_sl, device=x_flat.device, dtype=torch.long) * E_n).unsqueeze(1).expand(n_sl, K).reshape(-1)
                for m_i in range(self.M):
                    # Within a single context m_i, the K top-k experts per slot are STRICTLY DISTINCT -> 0 collisions!
                    flat_idx = sl_base + ti_4[:, m_i].reshape(-1)
                    am = act_4[:, m_i].reshape(-1, C_n)
                    buf_sum.index_copy_(0, flat_idx, buf_sum.index_select(0, flat_idx) + am)
                    buf_sum2.index_copy_(0, flat_idx, buf_sum2.index_select(0, flat_idx) + am.pow(2))
                    buf_cnt.index_copy_(0, flat_idx, buf_cnt.index_select(0, flat_idx) + 1.0)
                inv_M = 1.0 / float(self.M)
                self.neur_Emu2[L].add_((buf_sum.view(n_sl, E_n, C_n) * inv_M).double().pow(2).sum(dim=0))
                self.neur_Ez2[L].add_((buf_sum2.view(n_sl, E_n, C_n) * inv_M).double().sum(dim=0))
                self.neur_rcnt[L].add_(buf_cnt.view(n_sl, E_n).sum(dim=0).unsqueeze(-1).expand(E_n, C_n))
                del act_slots, buf_sum, buf_sum2, buf_cnt

                # Native BF16 output cast matching BF16MoEGPU.forward bit-for-bit!
                y_s = F.grouped_mm(act, moe_mod.down_proj.transpose(1, 2), offs=offs)
                y_slots = torch.empty((N * K, D), device=x_flat.device, dtype=torch.float32)
                y_slots.index_copy_(0, order, y_s.float() * w_s.unsqueeze(-1))
                y_moe = y_slots.view(N, K, D).sum(dim=1).to(x_flat.dtype)

        if mmat is not None:
            y_moe = _apply_sym_mat(y_moe, mmat, exact_m1=ctx.exact_m1)

        if self.record_moe_cov:
            sp_dst = (self.split_moe_S_mu[L], self.split_moe_S_ctx[L]) if L in self.split_check_set else None
            self._accum_vec_anova(y_moe, B, T, self.moe_S_mu[L], self.moe_S_ctx[L], split_dst=sp_dst)

        if y_sh is not None and L in self.sh_cov_set:
            y_sh_eff = _apply_sym_mat(y_sh, sm, exact_m1=ctx.exact_m1) if sm is not None else y_sh
            self._accum_vec_anova(y_sh_eff, B, T, self.sh_S_mu[L], self.sh_S_ctx[L])

        if y_sh is not None and ss != 0.0:
            if sm is not None:
                y_sh = _apply_sym_mat(y_sh, sm, exact_m1=ctx.exact_m1)
            if ss != 1.0:
                y_sh = (y_sh.float() * ss).to(ctx.m_full.dtype)
            return (y_sh + y_moe).to(ctx.m_full.dtype), {}
        return y_moe.to(ctx.m_full.dtype), {}

    def edit_deltanet(self, ctx: DeltaNetContext) -> Optional[torch.Tensor]:
        L = int(ctx.L)
        bh = self.base_hooks
        ao = bh.edit_deltanet(ctx) if bh is not None else None
        ao_eff = ao if ao is not None else ctx.ao_raw

        if self.record_dn and L in self.dn_S_mu:
            B, T, D = int(ao_eff.shape[0]), int(ao_eff.shape[1]), int(ao_eff.shape[2])
            self._accum_vec_anova(ao_eff.reshape(B * T, D), B, T, self.dn_S_mu[L], self.dn_S_ctx[L])

            # Exact post-norm per-head residual-stream ANOVA using la.norm(o_pre_norm, z) & G_h = W_out_h^T W_out_h
            la = self.engine.layers[L].linear_attn
            G_b = B // self.M
            o_t = ctx.o_pre_norm[:, self.half :, :, :]  # [B, T_tgt, Hv, dv]
            z_t = ctx.z[:, self.half :, :, :]
            Hv, dv = int(o_t.shape[2]), int(o_t.shape[3])
            if bh is not None and L in bh.dn_head_masks:
                hm = bh.dn_head_masks[L].to(device=o_t.device, dtype=torch.float32).view(1, 1, Hv, 1)
                inv_r = ctx.inv_rms_full[:, self.half :, :, :]
                # Exact frozen-RMS gated norm matching apply_norm_and_out(..., frozen_inv_rms=True)
                o_normed = (o_t.float() * hm) * inv_r.float() * la.norm.weight.float().view(1, 1, 1, dv)
                u_t = (o_normed * F.silu(z_t.float())).float()
            else:
                u_t = la.norm(o_t.reshape(-1, dv), z_t.reshape(-1, dv)).view(B, -1, Hv, dv).float()

            u5 = u_t.view(G_b, self.M, -1, Hv, dv)  # [G_b, M, T_tgt, Hv, dv]
            mu_flat = u5.mean(dim=1).reshape(-1, Hv, dv)  # [N_sl, Hv, dv]
            u_flat = u5.reshape(-1, Hv, dv)               # [N_sl*M, Hv, dv]
            G_h = self.dn_out_w_blocks[L]                 # [Hv, dv, dv]
            # ||W_out_h @ u||^2 = u^T G_h u computed via fast 2-step contraction!
            mu_G = torch.einsum("nhi,hij->nhj", mu_flat, G_h)
            emu2 = (mu_G * mu_flat).sum(dim=(0, 2)).double().cpu()
            u_G = torch.einsum("nhi,hij->nhj", u_flat, G_h)
            ez2 = ((u_G * u_flat).sum(dim=(0, 2)).double() / float(self.M)).cpu()
            self.dn_head_Emu2[L].add_(emu2)
            self.dn_head_Ez2[L].add_(ez2)

        return ao


@torch.no_grad()
def collect_exact_anova_stats(
    engine: Any,
    anova_ids: torch.Tensor,  # [n_groups, M, T]
    base_hooks: Optional[UnifiedANOVAWienerHooks] = None,
    record_moe_neurons: bool = True,
    record_moe_cov: bool = True,
    record_sh_cov_layers: Sequence[int] = (),
    record_dn: bool = True,
    groups_per_batch: int = 4,
    split_half_check_layers: Sequence[int] = (),
) -> Dict[str, Any]:
    """Runs matched-token ANOVA forward passes and returns exact unbiased FP64 moments & energies."""
    t0 = time.time()
    G, M, T = [int(x) for x in anova_ids.shape]
    rec = ExactANOVARecorderHooks(
        engine,
        n_contexts=M,
        seq_len=T,
        record_moe_neurons=record_moe_neurons,
        record_moe_cov=record_moe_cov,
        record_sh_cov_layers=record_sh_cov_layers,
        record_dn=record_dn,
        base_hooks=base_hooks,
        split_half_check_layers=split_half_check_layers,
    )
    dev = engine.device
    for bi, g0 in enumerate(range(0, G, groups_per_batch)):
        g1 = min(G, g0 + groups_per_batch)
        rec._cur_batch_idx = bi
        b = anova_ids[g0:g1].reshape(-1, T).to(dev)
        engine.forward_batch(b, torch.ones_like(b), hooks=rec, exact_m1=False)

    n_slots = max(1, rec.n_slots_total)
    inv_slots = 1.0 / float(n_slots)
    inv_ctx = 1.0 / float(n_slots * (M - 1))

    def _finalize_cov(S_mu: torch.Tensor, S_ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        C_ctx = _sym_psd_clip(S_ctx * inv_ctx)
        C_mu = _sym_psd_clip(S_mu * inv_slots)
        # Exact unbiased static covariance: subtract finite-M sampling noise (1/M) * C_ctx and project to PSD!
        C_static = _sym_psd_clip(C_mu - (1.0 / float(M)) * C_ctx)
        return C_ctx, C_static

    moe_C_ctx: Dict[int, torch.Tensor] = {}
    moe_C_static: Dict[int, torch.Tensor] = {}
    sh_C_ctx: Dict[int, torch.Tensor] = {}
    sh_C_static: Dict[int, torch.Tensor] = {}
    dn_C_ctx: Dict[int, torch.Tensor] = {}
    dn_C_static: Dict[int, torch.Tensor] = {}
    neur_E_ctx: Dict[int, torch.Tensor] = {}
    neur_E_static: Dict[int, torch.Tensor] = {}
    neur_rcnt: Dict[int, torch.Tensor] = {}
    dn_head_E_ctx: Dict[int, torch.Tensor] = {}
    dn_head_E_static: Dict[int, torch.Tensor] = {}
    layer_summary: Dict[str, Any] = {}

    for L in range(rec.R):
        lsum: Dict[str, Any] = {}
        if record_moe_cov:
            cc, cs = _finalize_cov(rec.moe_S_mu[L], rec.moe_S_ctx[L])
            moe_C_ctx[L], moe_C_static[L] = cc, cs
            tc, ts = float(torch.trace(cc).item()), float(torch.trace(cs).item())
            lsum["moe_s_frac"] = round(ts / max(tc + ts, 1e-12), 4)
            lsum["moe_tr_c"] = round(tc, 4)
            lsum["moe_tr_s"] = round(ts, 4)
        if L in rec.sh_cov_set:
            cc, cs = _finalize_cov(rec.sh_S_mu[L], rec.sh_S_ctx[L])
            sh_C_ctx[L], sh_C_static[L] = cc, cs
            tc, ts = float(torch.trace(cc).item()), float(torch.trace(cs).item())
            lsum["sh_s_frac"] = round(ts / max(tc + ts, 1e-12), 4)
        if record_moe_neurons:
            ez2 = rec.neur_Ez2[L] * inv_slots
            emu2 = rec.neur_Emu2[L] * inv_slots
            diff = (ez2 - emu2).clamp_min(0.0)
            ec = (float(M) / float(M - 1)) * diff * rec.dn_norm2[L]
            es = (emu2 - (1.0 / float(M - 1)) * diff).clamp_min(0.0) * rec.dn_norm2[L]
            neur_E_ctx[L] = ec.float().cpu()
            neur_E_static[L] = es.float().cpu()
            neur_rcnt[L] = rec.neur_rcnt[L].cpu()
            lsum["neur_s_frac"] = round(float(es.sum().item()) / max(float((ec + es).sum().item()), 1e-12), 4)
            lsum["neur_cov_gt0"] = round(float((rec.neur_rcnt[L] > 0).float().mean().item()), 4)
        if record_dn and L in rec.dn_S_mu:
            cc, cs = _finalize_cov(rec.dn_S_mu[L], rec.dn_S_ctx[L])
            dn_C_ctx[L], dn_C_static[L] = cc, cs
            tc, ts = float(torch.trace(cc).item()), float(torch.trace(cs).item())
            lsum["dn_s_frac"] = round(ts / max(tc + ts, 1e-12), 4)
            ez2 = rec.dn_head_Ez2[L] * inv_slots
            emu2 = rec.dn_head_Emu2[L] * inv_slots
            diff = (ez2 - emu2).clamp_min(0.0)
            hec = (float(M) / float(M - 1)) * diff
            hes = (emu2 - (1.0 / float(M - 1)) * diff).clamp_min(0.0)
            dn_head_E_ctx[L] = hec.float()
            dn_head_E_static[L] = hes.float()
            lsum["dn_head_max_s_frac"] = round(float((hes / (hec + hes).clamp_min(1e-12)).max().item()), 4)
            lsum["dn_head_med_s_frac"] = round(float((hes / (hec + hes).clamp_min(1e-12)).median().item()), 4)
        layer_summary[f"L{L:02d}"] = lsum

    # Split-half cosine stability on checked layers
    split_stability: Dict[str, Any] = {}
    for L in split_half_check_layers:
        if L in rec.split_moe_S_mu:
            c0, s0 = _finalize_cov(rec.split_moe_S_mu[L][0] * 2.0, rec.split_moe_S_ctx[L][0] * 2.0)
            c1, s1 = _finalize_cov(rec.split_moe_S_mu[L][1] * 2.0, rec.split_moe_S_ctx[L][1] * 2.0)
            cos_c = float((c0 * c1).sum().item() / max(float(c0.norm().item() * c1.norm().item()), 1e-12))
            cos_s = float((s0 * s1).sum().item() / max(float(s0.norm().item() * s1.norm().item()), 1e-12))
            split_stability[f"L{L:02d}"] = {"split_cos_ctx": round(cos_c, 4), "split_cos_static": round(cos_s, 4)}

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "n_slots": n_slots,
        "moe_C_ctx": moe_C_ctx,
        "moe_C_static": moe_C_static,
        "sh_C_ctx": sh_C_ctx,
        "sh_C_static": sh_C_static,
        "dn_C_ctx": dn_C_ctx,
        "dn_C_static": dn_C_static,
        "neur_E_ctx": neur_E_ctx,
        "neur_E_static": neur_E_static,
        "neur_rcnt": neur_rcnt,
        "dn_head_E_ctx": dn_head_E_ctx,
        "dn_head_E_static": dn_head_E_static,
        "layer_summary": layer_summary,
        "split_stability": split_stability,
    }


@torch.no_grad()
def build_neuron_anova_masks(
    E_ctx: Dict[int, torch.Tensor],
    E_static: Dict[int, torch.Tensor],
    layers: Sequence[int],
    lam: float,
    power: float = 1.5,
    prior_rel: float = 0.05,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    Identity-preserving empirical-Bayes continuous neuron Wiener gains (`fp32`, `g in (0, 1]`):
        g_i = (e_c^p + tau_0) / (e_c^p + lam * e_s^p + tau_0)
    where `e_c = E_ctx / E_scale` and `e_s = E_static / E_scale` share ONE common layer scale
    `E_scale = mean(E_ctx + E_static)` (preserving exact physical ratio `E_ctx / E_static` across ALL layers!).
    Also returns exact-histogram matched reversed control `rev_masks` (same sorted gains, inverted by static SNR!).
    """
    masks: Dict[int, torch.Tensor] = {}
    rev_masks: Dict[int, torch.Tensor] = {}
    for L in layers:
        ec = E_ctx[L].float().clamp_min(0.0)
        es = E_static[L].float().clamp_min(0.0)
        scale = float((ec + es).mean().item())
        if scale <= 1e-18:
            masks[L] = torch.ones_like(ec)
            rev_masks[L] = torch.ones_like(ec)
            continue
        ecn = (ec / scale).clamp_min(0.0)
        esn = (es / scale).clamp_min(0.0)
        ecp = ecn.pow(float(power))
        esp = esn.pow(float(power))
        tau0 = float(prior_rel) ** float(power)
        g = ((ecp + tau0) / (ecp + float(lam) * esp + tau0)).clamp(0.0, 1.0)
        masks[L] = g.contiguous()

        # Exact-histogram matched reversed control: invert ranking to keep static, damp contextual!
        g_flat = g.reshape(-1)
        g_rev_score = ((esp + tau0) / (esp + float(lam) * ecp + tau0)).reshape(-1)
        ord_rev = torch.argsort(g_rev_score, descending=True)
        g_desc = torch.sort(g_flat, descending=True).values
        g_rev = torch.empty_like(g_flat)
        g_rev.index_copy_(0, ord_rev, g_desc)
        rev_masks[L] = g_rev.view_as(g).contiguous()
    return masks, rev_masks


@torch.no_grad()
def build_dn_head_anova_masks(
    H_ctx: Dict[int, torch.Tensor],
    H_static: Dict[int, torch.Tensor],
    layers: Sequence[int],
    lam: float = 4.0,
    power: float = 1.5,
    prior_rel: float = 0.05,
    floor: float = 0.05,
) -> Dict[int, torch.Tensor]:
    """Exact same empirical-Bayes ANOVA Wiener gain applied to DeltaNet post-norm heads."""
    out: Dict[int, torch.Tensor] = {}
    for L in layers:
        if L not in H_ctx:
            continue
        ec = H_ctx[L].float().clamp_min(0.0)
        es = H_static[L].float().clamp_min(0.0)
        scale = float((ec + es).mean().item())
        if scale <= 1e-18:
            continue
        ecp = (ec / scale).pow(float(power))
        esp = (es / scale).pow(float(power))
        tau0 = float(prior_rel) ** float(power)
        g = ((ecp + tau0) / (ecp + float(lam) * esp + tau0)).clamp(float(floor), 1.0)
        out[L] = g.contiguous()
    return out


# ---------------------------------------------------------------------------
# 5. Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(engine: Any, runner: Optional[PhaseRunner], out_dir: Path, smoke: bool = False) -> Dict[str, Any]:
    t_all = time.time()
    enforce_exact_det(0)
    R = int(engine.R)
    D = int(engine.D)

    def _band(lo40: int, hi40: int) -> List[int]:
        if R == 40:
            return list(range(lo40, hi40 + 1))
        lo = max(0, int(round(R * lo40 / 40)))
        hi = min(R - 1, max(lo, int(round(R * (hi40 + 1) / 40)) - 1))
        return list(range(lo, hi + 1))

    L00_03 = _band(0, 3)
    L01_03 = _band(1, 3)
    L02_03 = _band(2, 3)
    L01_L03 = sorted(set([1, 3])) if R == 40 else _band(1, 3)
    L04_39 = _band(4, 39)
    L04_11 = _band(4, 11)
    L08_23 = _band(8, 23)
    L20_39 = _band(20, 39)
    L24_39 = _band(24, 39)
    L28_39 = _band(28, 39)
    L32_39 = _band(32, 39)
    ALL_L = list(range(R))

    print(f"[{PHASE_TAG}] Starting (R={R}, D={D}, smoke={smoke}, PLE=OFF primary)...", flush=True)

    # Step 0: Exact native recorder bit-identity, conservation, & f(0)=0 self-test!
    n_g = 4 if smoke else 64
    seq_len = 16 if smoke else 32
    anova_ids, anova_meta = build_matched_token_anova_batches(engine, n_groups=n_g, n_contexts=8, seq_len=seq_len, seed=202612)

    test_ids = anova_ids[0, :2].to(engine.device)
    test_am = torch.ones_like(test_ids)
    # 0a. Bit-identity of recorder vs raw native execution (`exact_m1=False`)
    y_raw_ref = engine.forward_batch(test_ids, test_am, hooks=None, exact_m1=False)["h_fin"]
    rec_chk = ExactANOVARecorderHooks(engine, n_contexts=2, seq_len=seq_len, record_sh_cov_layers=L01_03)
    y_rec_ref = engine.forward_batch(test_ids, test_am, hooks=rec_chk, exact_m1=False)["h_fin"]
    rec_bit_err = float((y_raw_ref.float() - y_rec_ref.float()).abs().max().item())
    assert rec_bit_err < 1e-4, f"Recorder trajectory drift detected: {rec_bit_err}"

    # 0b. Exact symmetry, contractive bound sigma_max <= 1.0, & f(0)=0 on W_sym
    rng_g = torch.Generator(device="cpu").manual_seed(7)
    A_t = torch.randn((D, D), generator=rng_g, dtype=torch.float64)
    B_t = torch.randn((D, D), generator=rng_g, dtype=torch.float64)
    W_test, wd_test = build_symmetric_wiener_matrix(A_t @ A_t.T, B_t @ B_t.T, gamma=4.0, beta=0.95)
    sym_err = float((W_test - W_test.T).abs().max().item())
    smax_test = float(torch.linalg.svdvals(W_test).max().item())
    no_dc_err = float(_apply_sym_mat(torch.zeros((2, D), device=engine.device, dtype=engine.dtype), W_test, exact_m1=True).abs().max().item())
    assert sym_err < 1e-6 and smax_test <= 1.0001 and no_dc_err == 0.0

    # 0c. Exact determinism + exact_m1 B=N == B=1 parity with UnifiedANOVAWienerHooks
    hk_chk = UnifiedANOVAWienerHooks(
        "chk", engine,
        sh_scales={L01_03[0]: 0.0},
        moe_out_mats={L24_39[0]: W_test},
        dn_out_mats={L: W_test for L in L32_39 if engine.layers[L].layer_type == "linear_attention"} or None,
    )
    z1 = engine.forward_batch(test_ids, test_am, hooks=hk_chk, exact_m1=True)["h_fin"]
    z2 = engine.forward_batch(test_ids, test_am, hooks=hk_chk, exact_m1=True)["h_fin"]
    z_b1 = engine.forward_batch(test_ids[:1], test_am[:1], hooks=hk_chk, exact_m1=True)["h_fin"]
    det_err = float((z1 - z2).abs().max().item())
    b1_err = float((z1[:1] - z_b1).abs().max().item())
    assert det_err == 0.0 and b1_err == 0.0, f"det={det_err}, b1={b1_err}"
    print(
        f"[{PHASE_TAG}] Self-tests PASS: rec_bit_err={rec_bit_err:.2e}, sym_err={sym_err:.2e}, "
        f"smax={smax_test:.4f}, no_dc={no_dc_err:.1e}, det={det_err:.1e}, b1_err={b1_err:.1e}",
        flush=True,
    )

    if smoke or runner is None:
        st_sm = collect_exact_anova_stats(
            engine, anova_ids, record_sh_cov_layers=L01_03, groups_per_batch=2, split_half_check_layers=[L24_39[0]]
        )
        m_sm, r_sm = build_neuron_anova_masks(st_sm["neur_E_ctx"], st_sm["neur_E_static"], L24_39, lam=12.0)
        W_sm, d_sm = build_symmetric_wiener_matrix(st_sm["moe_C_ctx"][L24_39[0]], st_sm["moe_C_static"][L24_39[0]], gamma=4.0, beta=0.95)
        hk_sm = UnifiedANOVAWienerHooks("smoke_uni", engine, moe_neuron_masks=m_sm, moe_out_mats={L24_39[0]: W_sm})
        y_a = engine.forward_batch(test_ids, test_am, hooks=hk_sm, exact_m1=True)["h_fin"]
        y_b = engine.forward_batch(test_ids, test_am, hooks=hk_sm, exact_m1=True)["h_fin"]
        assert float((y_a - y_b).abs().max().item()) == 0.0
        out_obj = {
            "phase": PHASE_TAG,
            "smoke": True,
            "elapsed_s": round(time.time() - t_all, 2),
            "rec_bit_err": rec_bit_err,
            "det_err": det_err,
            "b1_err": b1_err,
            "smax": smax_test,
            "no_dc": no_dc_err,
            "w_diag": d_sm,
            "split_stability": st_sm["split_stability"],
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", out_obj)
        return out_obj

    # -----------------------------------------------------------------------
    # PART 1: Clean `PLE=OFF` `L01–03` Cure (Excluding `L00`!) + Sh Subspace Wiener
    # -----------------------------------------------------------------------
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_hfin_norms = raw_off["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_off["part3_ref"]["gate0"]["breakdown"]

    t1 = time.time()
    print("\n=== PART 1: Clean `PLE=OFF` `L01–03` Cure (Scalar vs Static-Subspace Wiener) ===", flush=True)
    with engine.ple_context(False):
        # Quick ANOVA pass on Raw PLE=OFF solely to measure L01-03 shared_expert static offset!
        st_sh0 = collect_exact_anova_stats(
            engine, anova_ids[:16], base_hooks=None,
            record_moe_neurons=False, record_moe_cov=False, record_sh_cov_layers=L01_03, record_dn=False,
            groups_per_batch=4,
        )
        sh_wiener_95: Dict[int, torch.Tensor] = {}
        sh_wiener_diag: Dict[str, Any] = {}
        for L in L01_03:
            Wm, dg = build_symmetric_wiener_matrix(st_sh0["sh_C_ctx"][L], st_sh0["sh_C_static"][L], gamma=8.0, beta=0.98)
            sh_wiener_95[L] = Wm
            sh_wiener_diag[f"L{L:02d}"] = dg

        p1_cands: List[Tuple[str, Optional[UnifiedANOVAWienerHooks]]] = [
            ("00_Raw_PLE_OFF", None),
            ("C1_L01_03_Sh0", UnifiedANOVAWienerHooks("C1_L01_03_Sh0", engine, sh_scales={L: 0.0 for L in L01_03})),
            ("C2_L01_L03_Sh0", UnifiedANOVAWienerHooks("C2_L01_L03_Sh0", engine, sh_scales={L: 0.0 for L in L01_L03})),
            ("C3_L02_03_Sh0", UnifiedANOVAWienerHooks("C3_L02_03_Sh0", engine, sh_scales={L: 0.0 for L in L02_03})),
            ("C4_L01_03_ShWiener", UnifiedANOVAWienerHooks("C4_L01_03_ShWiener", engine, sh_mats=sh_wiener_95)),
            ("C5_L00_03_Sh0_Ref", UnifiedANOVAWienerHooks("C5_L00_03_Sh0_Ref", engine, sh_scales={L: 0.0 for L in L00_03})),
        ]
        p1_screen: Dict[str, Any] = {}
        p1_t36_cache: Dict[str, Dict[str, Any]] = {}
        for cname, hk in p1_cands:
            if cname == "00_Raw_PLE_OFF":
                t36, bb = raw_off["train36_grouped_mm"], raw_off["balanced_binding_eval"]
            else:
                t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
                bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            p1_t36_cache[cname] = t36
            c, b = _compact_t36(t36), _compact_bb(bb)
            p1_screen[cname] = {"train36": c, "bb": b}
            print(
                f"  {cname:20s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} ev={b['ev_resp_nats']:+4.2f}",
                flush=True,
            )

        # Live audit on C1_L01_03_Sh0, C2_L01_L03_Sh0, and C4_L01_03_ShWiener to choose cleanest PLE=OFF base!
        p1_live: Dict[str, Any] = {"00_Raw_PLE_OFF": _compact_part3_full(raw_off["part3_ref"])}
        p1_map = dict(p1_cands)
        for cname in ("C1_L01_03_Sh0", "C2_L01_L03_Sh0", "C4_L01_03_ShWiener", "C5_L00_03_Sh0_Ref"):
            p3 = runner.run_part3_audit(
                hooks=p1_map[cname], cand_t36_res=p1_t36_cache[cname], raw_g0_breakdown=raw_g0_bd,
                fast_fail=False, always_full=True, run_balanced_binding=False,
            )
            p1_live[cname] = _compact_part3_full(p3)
            lv = p1_live[cname]
            print(
                f"  [LIVE P1] {cname:18s}: G0={str(lv.get('gate0_pass')):5s} C10={lv.get('C10_ok')} "
                f"rep4={lv.get('max_triv_rep4')} Tool7={lv.get('tool7')} Fict={lv.get('fict2')} Ar8={lv.get('arith8')}",
                flush=True,
            )

        # Deterministic selection of cleanest PLE=OFF base cure (prioritize Gate0 PASS, Ar8, Fict2, low rep4, high Core)
        def _p1_score(nm: str) -> Tuple[int, float]:
            lv = p1_live[nm]
            c = p1_screen[nm]["train36"]
            g0 = 1 if lv.get("gate0_pass") else 0
            a8 = int(str(lv.get("arith8", "0/8")).split("/")[0])
            t7 = int(str(lv.get("tool7", "0/7")).split("/")[0])
            f2 = int(str(lv.get("fict2", "0/2")).split("/")[0])
            r4 = float(lv.get("max_triv_rep4", 1.0))
            return (g0, round(a8 * 2.0 + f2 * 3.0 + t7 * 1.5 + float(c["Core_p"]) * 5.0 - r4 * 6.0, 3))

        best_p1_name = max(("C1_L01_03_Sh0", "C2_L01_L03_Sh0", "C4_L01_03_ShWiener", "C5_L00_03_Sh0_Ref"), key=_p1_score)
        base_hk = p1_map[best_p1_name]
        assert base_hk is not None
        base_sh_scales = dict(base_hk.sh_scales)
        base_sh_mats = dict(base_hk.sh_mats)
        print(f"  >>> Locked Clean PLE=OFF Base: {best_p1_name} (score={_p1_score(best_p1_name)})", flush=True)
    part1_s = round(time.time() - t1, 2)

    # -----------------------------------------------------------------------
    # PART 2: Full 40L Exact Matched-Token ANOVA Collection (`8,192` target evals!)
    # -----------------------------------------------------------------------
    t2 = time.time()
    print(f"\n=== PART 2: Exact 40L Within-Token ANOVA Collection ({anova_meta['n_target_evals']} target tokens, 0 words!) ===", flush=True)
    with engine.ple_context(False):
        st_full = collect_exact_anova_stats(
            engine,
            anova_ids,
            base_hooks=base_hk,
            record_moe_neurons=True,
            record_moe_cov=True,
            record_sh_cov_layers=(),
            record_dn=True,
            groups_per_batch=4,
            split_half_check_layers=[12, 24, 28, 33, 36],
        )
    print(f"  [ANOVA Collected in {st_full['elapsed_s']}s] Split-half stability: {st_full['split_stability']}", flush=True)
    # Print concise 40L static-fraction anatomy
    for band_nm, bls in [("L00-07", _band(0, 7)), ("L08-19", _band(8, 19)), ("L20-23", _band(20, 23)), ("L24-31", _band(24, 31)), ("L32-39", _band(32, 39))]:
        msf = sum(st_full["layer_summary"][f"L{L:02d}"]["moe_s_frac"] for L in bls) / len(bls)
        nsf = sum(st_full["layer_summary"][f"L{L:02d}"]["neur_s_frac"] for L in bls) / len(bls)
        dn_ls = [L for L in bls if "dn_s_frac" in st_full["layer_summary"][f"L{L:02d}"]]
        dsf = sum(st_full["layer_summary"][f"L{L:02d}"]["dn_s_frac"] for L in dn_ls) / max(1, len(dn_ls))
        print(f"    {band_nm}: mean moe_vec_s_frac={msf:.3f}, moe_neur_s_frac={nsf:.3f}, dn_vec_s_frac={dsf:.3f}", flush=True)

    # Prebuild candidate operators from exact ANOVA stats
    # A. Continuous Neuron ANOVA-Wiener masks (`s_L = 1.0`, identity prior `tau_0`)
    nm_l12_24, rev_l12_24 = build_neuron_anova_masks(st_full["neur_E_ctx"], st_full["neur_E_static"], L24_39, lam=12.0, power=1.5)
    nm_l36_24, rev_l36_24 = build_neuron_anova_masks(st_full["neur_E_ctx"], st_full["neur_E_static"], L24_39, lam=36.0, power=1.5)
    nm_l80_24, _ = build_neuron_anova_masks(st_full["neur_E_ctx"], st_full["neur_E_static"], L24_39, lam=80.0, power=2.0)
    nm_l36_20, _ = build_neuron_anova_masks(st_full["neur_E_ctx"], st_full["neur_E_static"], L20_39, lam=36.0, power=1.5)
    nm_l36_04, _ = build_neuron_anova_masks(st_full["neur_E_ctx"], st_full["neur_E_static"], L04_39, lam=36.0, power=1.5)
    nm_l12_04, _ = build_neuron_anova_masks(st_full["neur_E_ctx"], st_full["neur_E_static"], L04_39, lam=12.0, power=1.5)
    nm_wrong_08_23, _ = build_neuron_anova_masks(st_full["neur_E_ctx"], st_full["neur_E_static"], L08_23, lam=36.0, power=1.5)

    # B. Symmetric Contractive MoE Output-Subspace Matrix Wiener `W_res[L]`
    wres_g4_24: Dict[int, torch.Tensor] = {}
    wres_g12_24: Dict[int, torch.Tensor] = {}
    wres_g12_20: Dict[int, torch.Tensor] = {}
    wres_g4_04: Dict[int, torch.Tensor] = {}
    wres_rand_24: Dict[int, torch.Tensor] = {}
    wres_diag: Dict[str, Any] = {}
    for L in L04_39:
        W4, dg4 = build_symmetric_wiener_matrix(st_full["moe_C_ctx"][L], st_full["moe_C_static"][L], gamma=4.0, beta=0.95)
        wres_g4_04[L] = W4
        if L in L20_39:
            W12, dg12 = build_symmetric_wiener_matrix(st_full["moe_C_ctx"][L], st_full["moe_C_static"][L], gamma=12.0, beta=0.98)
            wres_g12_20[L] = W12
            if L in L24_39:
                wres_g4_24[L] = W4
                wres_g12_24[L] = W12
                wres_rand_24[L] = build_haar_rotated_control(W12, seed=9100 + L)
                wres_diag[f"L{L:02d}"] = dg12

    # C. Unified DeltaNet ANOVA-Wiener (Head + Output Subspace `W_dn[L]`, bypassing `L00–03` OB intake in protected arm!)
    dn_L32_39 = [L for L in L32_39 if L in st_full["dn_C_ctx"]]
    dn_L24_39 = [L for L in L24_39 if L in st_full["dn_C_ctx"]]
    dn_L04_39 = [L for L in L04_39 if L in st_full["dn_C_ctx"]]
    dn_L04_11 = [L for L in L04_11 if L in st_full["dn_C_ctx"]]

    dn_hd_32 = build_dn_head_anova_masks(st_full["dn_head_E_ctx"], st_full["dn_head_E_static"], dn_L32_39, lam=8.0, power=1.5)
    dn_hd_04 = build_dn_head_anova_masks(st_full["dn_head_E_ctx"], st_full["dn_head_E_static"], dn_L04_39, lam=8.0, power=1.5)

    wdn_g4_32: Dict[int, torch.Tensor] = {}
    wdn_g12_32: Dict[int, torch.Tensor] = {}
    wdn_g4_24: Dict[int, torch.Tensor] = {}
    wdn_g4_04: Dict[int, torch.Tensor] = {}
    wdn_wrong_04_11: Dict[int, torch.Tensor] = {}
    wdn_diag: Dict[str, Any] = {}
    for L in dn_L04_39:
        Wd4, dgd4 = build_symmetric_wiener_matrix(st_full["dn_C_ctx"][L], st_full["dn_C_static"][L], gamma=4.0, beta=0.95)
        wdn_g4_04[L] = Wd4
        if L in dn_L04_11:
            wdn_wrong_04_11[L] = Wd4
        if L in dn_L24_39:
            wdn_g4_24[L] = Wd4
        if L in dn_L32_39:
            Wd12, dgd12 = build_symmetric_wiener_matrix(st_full["dn_C_ctx"][L], st_full["dn_C_static"][L], gamma=12.0, beta=0.98)
            wdn_g4_32[L] = Wd4
            wdn_g12_32[L] = Wd12
            wdn_diag[f"L{L:02d}"] = dgd12

    def _mk(name: str, **kw: Any) -> UnifiedANOVAWienerHooks:
        # Preserve locked PLE=OFF base cure (`base_sh_scales` + `base_sh_mats`), merging any extra sh_mats for CTRL_Shared_Swap
        sh_m = dict(base_sh_mats)
        if "extra_sh_mats" in kw:
            sh_m.update(kw.pop("extra_sh_mats"))
        return UnifiedANOVAWienerHooks(name, engine, sh_scales=base_sh_scales, sh_mats=sh_m, **kw)

    # 2x2 Factorial Screen FIRST (no premature blind stacking!) + Matched Controls!
    cands_fact: List[Tuple[str, str, UnifiedANOVAWienerHooks]] = [
        # Arm 1: MoE Continuous Neuron ANOVA-Wiener Alone
        ("M1_Neur_L24_39_lam12", "moe_neur", _mk("M1_Neur_L24_39_lam12", moe_neuron_masks=nm_l12_24)),
        ("M2_Neur_L24_39_lam36", "moe_neur", _mk("M2_Neur_L24_39_lam36", moe_neuron_masks=nm_l36_24)),
        ("M3_Neur_L24_39_lam80p2", "moe_neur", _mk("M3_Neur_L24_39_lam80p2", moe_neuron_masks=nm_l80_24)),
        ("M4_Neur_L20_39_lam36", "moe_neur", _mk("M4_Neur_L20_39_lam36", moe_neuron_masks=nm_l36_20)),
        ("M5_Neur_L04_39_lam12_Auto", "moe_neur", _mk("M5_Neur_L04_39_lam12_Auto", moe_neuron_masks=nm_l12_04)),
        ("M6_Neur_L04_39_lam36_Auto", "moe_neur", _mk("M6_Neur_L04_39_lam36_Auto", moe_neuron_masks=nm_l36_04)),
        # Arm 2: MoE Residual-Subspace Matrix Wiener `W_res` Alone (Zero Neuron Deletion!)
        ("R1_Wres_L24_39_g4", "moe_sub", _mk("R1_Wres_L24_39_g4", moe_out_mats=wres_g4_24)),
        ("R2_Wres_L24_39_g12", "moe_sub", _mk("R2_Wres_L24_39_g12", moe_out_mats=wres_g12_24)),
        ("R3_Wres_L20_39_g12", "moe_sub", _mk("R3_Wres_L20_39_g12", moe_out_mats=wres_g12_20)),
        ("R4_Wres_L04_39_g4_Auto", "moe_sub", _mk("R4_Wres_L04_39_g4_Auto", moe_out_mats=wres_g4_04)),
        # Arm 3: Unified DeltaNet ANOVA-Wiener Alone (`L32-39`, `L24-39`, `L04-39` auto!)
        ("D1_DNHead_L32_39", "dn_only", _mk("D1_DNHead_L32_39", dn_head_masks=dn_hd_32)),
        ("D2_DNWmat_L32_39_g4", "dn_only", _mk("D2_DNWmat_L32_39_g4", dn_out_mats=wdn_g4_32)),
        ("D3_DNWmat_L32_39_g12", "dn_only", _mk("D3_DNWmat_L32_39_g12", dn_out_mats=wdn_g12_32)),
        ("D4_DNWmat_L24_39_g4", "dn_only", _mk("D4_DNWmat_L24_39_g4", dn_out_mats=wdn_g4_24)),
        ("D5_DNWmat_L04_39_g4_Auto", "dn_only", _mk("D5_DNWmat_L04_39_g4_Auto", dn_out_mats=wdn_g4_04)),
        # Matched Brutal Controls!
        ("CTRL_Reversed_Neur_L24_39", "control", _mk("CTRL_Reversed_Neur_L24_39", moe_neuron_masks=rev_l36_24)),
        ("CTRL_Random_Subspace_L24_39", "control", _mk("CTRL_Random_Subspace_L24_39", moe_out_mats=wres_rand_24)),
        ("CTRL_Shared_Swap_L24_39", "control", _mk("CTRL_Shared_Swap_L24_39", extra_sh_mats=wres_g12_24)),
        ("CTRL_WrongBand_MoE_L08_23", "control", _mk("CTRL_WrongBand_MoE_L08_23", moe_neuron_masks=nm_wrong_08_23)),
        ("CTRL_WrongBand_DN_L04_11", "control", _mk("CTRL_WrongBand_DN_L04_11", dn_out_mats=wdn_wrong_04_11)),
    ]

    part2_screen: Dict[str, Any] = {}
    t36_cache: Dict[str, Dict[str, Any]] = {}
    cand_map: Dict[str, UnifiedANOVAWienerHooks] = {}

    print(f"\n=== PART 2B: 2x2 Factorial Screen + 5 Matched Controls ({len(cands_fact)} cands) ===", flush=True)
    with engine.ple_context(False):
        for cname, grp, hk in cands_fact:
            cand_map[cname] = hk
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            t36_cache[cname] = t36
            c, b = _compact_t36(t36), _compact_bb(bb)
            rk = _rank_oracle_candidate(c, b)
            part2_screen[cname] = {"group": grp, "rank_key": list(rk), "train36": c, "bb": b}
            print(
                f"  {cname:30s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
                f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f}) | T{rk[0]}:{rk[1]:.2f}",
                flush=True,
            )

        # -----------------------------------------------------------------------
        # PART 2C: Sequential Refit Combos (ZERO Double-Attenuation / Zero Misfit!)
        # -----------------------------------------------------------------------
        # Pick top surviving MoE neuron arm, refit W_res & W_dn ON THE POST-NEURON-MASKED STREAM!
        neur_cands = [n for n, g, _ in cands_fact if g == "moe_neur"]
        best_neur = max(neur_cands, key=lambda n: tuple(part2_screen[n]["rank_key"]))
        print(f"\n=== PART 2C: Sequential Refit on Top MoE-Neuron Arm ({best_neur}) ===", flush=True)
        hk_best_neur = cand_map[best_neur]
        st_post = collect_exact_anova_stats(
            engine, anova_ids[:32], base_hooks=hk_best_neur,
            record_moe_neurons=False, record_moe_cov=True, record_sh_cov_layers=(), record_dn=True,
            groups_per_batch=4,
        )
        print(f"  [Sequential Refit ANOVA collected in {st_post['elapsed_s']}s]", flush=True)

        wres_refit_24: Dict[int, torch.Tensor] = {}
        wres_refit_20: Dict[int, torch.Tensor] = {}
        wdn_refit_32: Dict[int, torch.Tensor] = {}
        wdn_refit_24: Dict[int, torch.Tensor] = {}
        wdn_refit_04: Dict[int, torch.Tensor] = {}
        for L in L20_39:
            W_r, _ = build_symmetric_wiener_matrix(st_post["moe_C_ctx"][L], st_post["moe_C_static"][L], gamma=8.0, beta=0.95)
            wres_refit_20[L] = W_r
            if L in L24_39:
                wres_refit_24[L] = W_r
        for L in dn_L04_39:
            Wd_r, _ = build_symmetric_wiener_matrix(st_post["dn_C_ctx"][L], st_post["dn_C_static"][L], gamma=8.0, beta=0.95)
            wdn_refit_04[L] = Wd_r
            if L in dn_L24_39:
                wdn_refit_24[L] = Wd_r
            if L in dn_L32_39:
                wdn_refit_32[L] = Wd_r

        # Also test stronger pure-unified combos across ALL L04-39 (Neuron + Refit W_res + Refit W_dn)
        cands_seq: List[Tuple[str, str, UnifiedANOVAWienerHooks]] = [
            ("U1_Seq_BestNeur_Wres24", "unified", _mk("U1_Seq_BestNeur_Wres24", moe_neuron_masks=hk_best_neur.moe_neuron_masks, moe_out_mats=wres_refit_24)),
            ("U2_Seq_BestNeur_Wdn32", "unified", _mk("U2_Seq_BestNeur_Wdn32", moe_neuron_masks=hk_best_neur.moe_neuron_masks, dn_out_mats=wdn_refit_32)),
            ("U3_Seq_BestNeur_Wres24_Wdn32", "unified", _mk("U3_Seq_BestNeur_Wres24_Wdn32", moe_neuron_masks=hk_best_neur.moe_neuron_masks, moe_out_mats=wres_refit_24, dn_out_mats=wdn_refit_32)),
            ("U4_Seq_BestNeur_Wres20_Wdn24", "unified", _mk("U4_Seq_BestNeur_Wres20_Wdn24", moe_neuron_masks=hk_best_neur.moe_neuron_masks, moe_out_mats=wres_refit_20, dn_out_mats=wdn_refit_24)),
            ("U5_Seq_BestNeur_Wres20_Wdn04", "unified", _mk("U5_Seq_BestNeur_Wres20_Wdn04", moe_neuron_masks=hk_best_neur.moe_neuron_masks, moe_out_mats=wres_refit_20, dn_out_mats=wdn_refit_04)),
            ("U6_Neur80p2_24_Wres24_Wdn32", "unified", _mk("U6_Neur80p2_24_Wres24_Wdn32", moe_neuron_masks=nm_l80_24, moe_out_mats=wres_refit_24, dn_out_mats=wdn_refit_32)),
            ("U7_Neur36_04_Wres20_Wdn32", "unified", _mk("U7_Neur36_04_Wres20_Wdn32", moe_neuron_masks=nm_l36_04, moe_out_mats=wres_refit_20, dn_out_mats=wdn_refit_32)),
            ("U8_PureSubspace_Wres20_Wdn32", "unified", _mk("U8_PureSubspace_Wres20_Wdn32", moe_out_mats=wres_g12_20, dn_out_mats=wdn_g12_32)),
        ]
        for cname, grp, hk in cands_seq:
            cand_map[cname] = hk
            t36 = runner.eval_train36(hooks=hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
            bb = runner.eval_balanced_binding(hooks=hk, exact_m1=False, run_greedy_1945=False)
            t36_cache[cname] = t36
            c, b = _compact_t36(t36), _compact_bb(bb)
            rk = _rank_oracle_candidate(c, b)
            part2_screen[cname] = {"group": grp, "rank_key": list(rk), "train36": c, "bb": b}
            print(
                f"  {cname:30s}: Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
                f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
                f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f}) | T{rk[0]}:{rk[1]:.2f}",
                flush=True,
            )
    part2_s = round(time.time() - t2, 2)

    # -----------------------------------------------------------------------
    # PART 3: Full Uncoached Live Audit + `v17_strict` Socratic + Export Locked Oracle!
    # -----------------------------------------------------------------------
    t3 = time.time()
    non_ctrl = [n for n, v in part2_screen.items() if v["group"] != "control"]
    ranked = sorted(non_ctrl, key=lambda n: tuple(part2_screen[n]["rank_key"]), reverse=True)

    promote: List[str] = []
    for grp_pick in ("moe_neur", "moe_sub", "dn_only", "unified"):
        gb = [n for n in ranked if part2_screen[n]["group"] == grp_pick]
        if gb and gb[0] not in promote:
            promote.append(gb[0])
    for n in ranked:
        if len(promote) >= 7:
            break
        if n not in promote:
            promote.append(n)
    # Include top matched controls in full live audit
    for cn in ("CTRL_Reversed_Neur_L24_39", "CTRL_Random_Subspace_L24_39", "CTRL_Shared_Swap_L24_39"):
        if cn not in promote:
            promote.append(cn)

    print(f"\n=== PART 3: Full Uncoached Live Audit ({len(promote)} Promoted + Controls) ===", flush=True)
    part3_live: Dict[str, Any] = {}
    with engine.ple_context(False):
        for cname in promote:
            p3 = runner.run_part3_audit(
                hooks=cand_map[cname], cand_t36_res=t36_cache[cname], raw_g0_breakdown=raw_g0_bd,
                fast_fail=False, always_full=True, run_balanced_binding=False,
            )
            part3_live[cname] = _compact_part3_full(p3)
            lv = part3_live[cname]
            print(
                f"  [LIVE] {cname:30s}: G0={str(lv.get('gate0_pass')):5s} C10={lv.get('C10_ok')} "
                f"GLk={lv.get('GLk64_total_leak')}/13(EN={lv.get('GLk64_en')},ML={lv.get('GLk64_ml')},Yr={lv.get('GLk64_yr')}) "
                f"bkt={lv.get('buckets')} rep4={lv.get('max_triv_rep4')} "
                f"Tool7={lv.get('tool7')} Fict={lv.get('fict2')} Ar8={lv.get('arith8')} PAD={lv.get('pad2200_m')}(lk={lv.get('pad2200_lk')})",
                flush=True,
            )

        live_non_ctrl = [n for n in promote if part2_screen[n]["group"] != "control"]
        def _live_rank(n: str) -> Tuple[int, float]:
            lv = part3_live[n]
            g0 = 1 if lv.get("gate0_pass") else 0
            glk = int(lv.get("GLk64_total_leak", 13))
            bkt = lv.get("buckets") or {}
            hw = int(bkt.get("halluc_wrong", 13))
            ab = int(bkt.get("clean_abstain", 0))
            r4 = float(lv.get("max_triv_rep4", 1.0))
            t7 = int(str(lv.get("tool7", "0/7")).split("/")[0])
            a8 = int(str(lv.get("arith8", "0/8")).split("/")[0])
            f2 = int(str(lv.get("fict2", "0/2")).split("/")[0])
            eos = float(part2_screen[n]["train36"]["EOS_p"])
            return (g0, round((13 - glk) * 2.0 - hw * 2.5 + ab * 2.5 + t7 * 2.0 + a8 * 2.0 + f2 * 2.0 + eos * 4.0 - r4 * 6.0, 3))

        socratic_top3 = sorted(live_non_ctrl, key=_live_rank, reverse=True)[:3]
        part3_socratic: Dict[str, Any] = {}
        for sname in socratic_top3:
            print(f"\n  [Socratic v17_strict] Running live 9-prompt Socratic on {sname}...", flush=True)
            soc = runner.run_v17_socratic(hooks=cand_map[sname])
            part3_socratic[sname] = soc
            sm = soc.get("summary", {})
            print(
                f"    -> reas={sm.get('reas')} ob={sm.get('ob')} abst={sm.get('abstain')} "
                f"triv_eff_lk={sm.get('triv_eff_lk')} max_core_rep4={sm.get('max_core_rep4')}",
                flush=True,
            )

        # Export the #1 Oracle Spec for Phase 2 Compression Foundry!
        winner_name = socratic_top3[0]
        win_hk = cand_map[winner_name]
        spec_path = out_dir / "locked_oracle_spec_bf16.pt"
        torch.save(
            {
                "phase": PHASE_TAG,
                "winner_name": winner_name,
                "ple_fix_name": best_p1_name,
                "sh_scales": {int(k): float(v) for k, v in win_hk.sh_scales.items()},
                "sh_mats": {int(k): v.cpu() for k, v in win_hk.sh_mats.items()},
                "moe_neuron_masks": {int(k): v.cpu() for k, v in win_hk.moe_neuron_masks.items()},
                "moe_out_mats": {int(k): v.cpu() for k, v in win_hk.moe_out_mats.items()},
                "dn_head_masks": {int(k): v.cpu() for k, v in win_hk.dn_head_masks.items()},
                "dn_out_mats": {int(k): v.cpu() for k, v in win_hk.dn_out_mats.items()},
                "live_summary": part3_live[winner_name],
                "socratic_summary": part3_socratic[winner_name].get("summary", {}),
            },
            spec_path,
        )
        print(f"\n  >>> Exported Locked Oracle Spec ({winner_name}) -> {spec_path}", flush=True)
    part3_s = round(time.time() - t3, 2)

    out_obj: Dict[str, Any] = {
        "phase": PHASE_TAG,
        "smoke": False,
        "elapsed_s": round(time.time() - t_all, 2),
        "timings_s": {"part1_plefix": part1_s, "part2_anova_and_screen": part2_s, "part3_live": part3_s},
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "self_tests": {"rec_bit_err": rec_bit_err, "sym_err": sym_err, "smax": smax_test, "no_dc": no_dc_err, "det_err": det_err, "b1_err": b1_err},
        "anova_meta": anova_meta,
        "split_stability": st_full["split_stability"],
        "ple_fix_chosen": best_p1_name,
        "sh_wiener_diag": sh_wiener_diag,
        "part1_plefix_screen": p1_screen,
        "part1_plefix_live": p1_live,
        "anova_layer_summary": st_full["layer_summary"],
        "wres_diag_L24_39": wres_diag,
        "wdn_diag_L32_39": wdn_diag,
        "best_neur_for_seq_refit": best_neur,
        "part2_screen": part2_screen,
        "promoted_live": promote,
        "part3_live_uncoached": part3_live,
        "socratic_top3": socratic_top3,
        "winner_name": winner_name,
        "part3_socratic_v17": part3_socratic,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, out_obj)
    print(f"[{PHASE_TAG}] Saved -> {out_path} ({out_obj['elapsed_s']:.1f}s total)", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    args = ap.parse_args()

    enforce_exact_det(0)
    if args.smoke:
        toy = ToyHCModel(vocab_size=256, d_model=32, hc=4)
        class _ByteTok:
            pad_token_id = 0
            eos_token_id = 1
            def encode(self, s: str, add_special_tokens: bool = False) -> List[int]:
                return [max(2, min(255, b)) for b in s.encode("utf-8")]
            def decode(self, ids: Sequence[int]) -> str:
                return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")
        toy.tokenizer = _ByteTok()
        out = run_pipeline(toy, runner=None, out_dir=Path(args.out_dir), smoke=True)
        print(f"[SMOKE PASS] rec_bit={out['rec_bit_err']:.1e} det={out['det_err']:.1e} b1={out['b1_err']:.1e} smax={out['smax']:.4f}", flush=True)
        return

    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    import phase33_pole_unify_write_and_erlang2 as _p33  # noqa: E402
    def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
        am = torch.ones_like(ids)
        h_fin = eng.forward_batch(ids, am, hooks=None, exact_m1=True)["h_fin"]
        return F.linear(h_fin[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
    _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
    runner = PhaseRunner(engine, out_dir=Path(args.out_dir))
    run_pipeline(engine, runner=runner, out_dir=Path(args.out_dir), smoke=False)


if __name__ == "__main__":
    main()
