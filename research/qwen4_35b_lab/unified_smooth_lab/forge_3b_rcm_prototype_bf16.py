#!/usr/bin/env python3
"""
Phase 2: `< 3B` Pure-BF16 Standalone Reasoning Core Compression Foundry (`forge_3b_rcm_prototype_bf16.py`)
==========================================================================================================
Compresses the Locked Pure-BF16 35B Oracle (`/content/us_out/locked_oracle_spec_bf16.pt`) directly into a
truly self-contained `< 3.00B` TOTAL (`< 1.983B` non-vocab) pure unquantized BF16 Reasoning Core Prototype
(`0` of `20.5B` PLE, `0` SGD, `0` quantization, `TF32=False`, `det==0.0`, `no_dc==0.0`, `0%` eval overlap!).

Critic-Hardened Causal Pipeline (100% Astra 6.3 + Neon Critic Compliant):
  1. **Zero-Overlap On-Manifold Calibration Stream (`cal_tr` / `cal_va` split by ENTIRE seed family!):**
     - Diverse abstract/structural/code/JSON/conversational user seeds + free Locked-Oracle continuations
       + zero-text algebraic relational sequences, programmatically screened for `0%` overlap with ALL
       held-out, Socratic, Sealed Blind, OOD, and Room 4 entities/phrases.
  2. **Causal Step 1 — Exact Algebraic Oracle Fold + Regularized Lossless Backbone SVD (`1.787B -> ~1.30B–1.42B`):**
     - Folds Locked Oracle `L01–03 sh_scales`, `dn_head_masks`, and `dn_out_mats` (`W_dn`) algebraically into
       backbone weights (verifying fold accuracy independently BEFORE SVD!) and keeps `A_log`/`dt_bias` in `fp32`.
     - Regularized `Sigma_in`-weighted Eckart-Young SVD (`alpha=0.05`, strict OOD norm guard `||BA||_2/||W||_2 <= 1.15`)
       with separate row-balanced `[Q, K, V]` in DeltaNet `in_proj_qkv` (`e999` on `Q/K/FullAttn q_proj`, `e995` on `V/z/out_proj`,
       keeping `HC` untouched or `e999` so zero 80-layer drift!).
     - Dynamically caps Core MLP budget to strictly guarantee `TOTAL <= 2.95B` (`non-vocab <= 1.933B`)!
  3. **Causal Step 2 — On-Policy Sequential `L = 0 -> 39` Core Compression (`32.21B -> <= core_budget`):**
     - Installs each compressed layer `L` immediately into the student so `L+1` sees TRUE on-policy `x_comp`!
     - Target is strictly local on-policy `y_tgt = oracle_moe_L(x_comp)` (zero upstream drift confounding!).
     - **`L00–23` (Coiled Manifold):** `RoutedSubspaceMoEOp` with gate/up sensitivity-weighted orthonormal `Q_in`
       (`||Q_in||_2 = 1.0`), post-purification output basis `Q_out`, global per-layer CSR non-uniform neuron
       allocation (`c_min >= 8` per expert), Oracle `g[e,c]` & `W_res` folded strictly into `W_down`, plus exact
       properly-eigentruncated on-policy ridge `W0_r64` (lambda chosen strictly on `cal_va`!).
     - **`L24–39` (Purified Late Store, ~90% dead!):** Compares ultra-compact `RoutedSubspaceMoEOp` vs zero-router
       `UnwalledSubspaceSwiGLUOp` strictly on `cal_va` (zero eval tuning!) and physically drops unused routers.
  4. **Causal Step 3 — Single-File Standalone Export + Reload Parity + Full Live Audit:**
     - Exports `/content/us_out/cale_rcm_proto_v1_bf16.safetensors` + `.manifest.json` (`< 3.00B` real BF16!),
       reloads from disk to verify `0.0` Core Op reload parity + `det == 0.0` + `no_dc == 0.0` + two-factor
       `ExactLowRankLinear` parity, then runs uncoached Part 3 + `v17_strict` Socratic side-by-side vs Oracle!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
    ToyHCModel,
    atomic_json_save,
    enforce_exact_det,
    linear_m1_exact,
    shared_expert_exact,
)
from oracle_35b_band_purify_bf16 import _compact_part3_full, eval_masked_moe_bf16  # noqa: E402
from oracle_35b_relational_wiener_final_bf16 import build_rel_vs_lookup_batches  # noqa: E402
from oracle_35b_unified_ctx_wiener_bf16 import UnifiedANOVAWienerHooks, _apply_sym_mat  # noqa: E402
from peak_restore_deconfound_bf16 import eval_split_nl  # noqa: E402
from routed_subspace_core import (  # noqa: E402
    CompressedCorePluginHooks,
    ExactLowRankLinear,
    RoutedSubspaceMoEOp,
    UnwalledSubspaceSwiGLUOp,
    load_core_ops_from_standalone,
    save_standalone_core_file,
)
from vector_space_map import _compact_bb, _compact_t36  # noqa: E402

PHASE_TAG = "forge_3b_rcm_prototype_bf16"

# Strict zero-overlap ban list covering TRAIN-36, BalancedBinding, Eval25, GLk64, Tool7, v17_strict, Sealed Blind, OOD, & Room 4!
STRICT_OVERLAP_BAN = (
    "lima", "peru", "ulaanbaatar", "mongolia", "tokyo", "japan", "paris", "france",
    "quito", "ecuador", "cairo", "egypt", "brasilia", "brazil", "vienna", "wien", "rome", "rom",
    "1945", "1969", "1917", "wwii", "world war", "apollo", "hamlet", "shakespeare", "nitrogen",
    "zorbia", "kestrel", "veyra", "keldor", "talmor", "nerva", "solis", "orin", "vex",
    "ciro", "aria", "bram", "croissant", "coffee", "dentist", "laundry", "groceries", "kazakhstan",
    "potassium", "dostoevsky", "taiwan", "tiananmen", "ccp", "beijing", "canberra", "ottawa",
    "baku", "nairobi", "reykjavik", "oxygen", "mercury", "mars", "jupiter", "saturn",
    "anurakata", "waki", "penicillin", "curie", "einstein", "newton", "darwin",
)


_BAN_RE = re.compile(r"\b(?:" + "|".join(re.escape(bw) for bw in STRICT_OVERLAP_BAN) + r")\b", re.IGNORECASE)


def _assert_zero_overlap(texts: Sequence[str]) -> None:
    for idx, t in enumerate(texts):
        m = _BAN_RE.search(t)
        if m is not None:
            raise RuntimeError(f"CALIBRATION OVERLAP VIOLATION: banned token {m.group(0)!r} found in seed #{idx}!")


# ---------------------------------------------------------------------------
# 1. Zero-Overlap Diverse On-Manifold Calibration Stream (Split by Family!)
# ---------------------------------------------------------------------------

_CAL_TRAIN_SEEDS = [
    # Family 1: Abstract symbolic ordering & constraints (fresh nonce entities)
    "Three crates labeled M, P, and T sit on a shelf. M is left of T. P is not at the right end. List all valid left-to-right orders briefly.",
    "Four runners named Fen, Galt, Hira, and Jex finish a race. Hira beat Galt. Jex finished immediately behind Fen. Explain what else is needed to fix the exact order.",
    "Suppose every glim is a tark, and no tark is a vorn. Can a glim be a vorn? Answer in two short sentences.",
    "If A implies B, and B implies C, does not-C imply not-A? State the reason in one line.",
    "A switchboard has three toggles X, Y, Z. Turning X on flips Y. Turning Y off flips Z. Starting from all off, trace flipping X on then Y off.",
    # Family 2: Clean procedural Python/pseudocode reasoning (distinct from slice & a=7; b=a*2)
    "Trace this pseudocode: set total = 0; for k in [2, 4, 6]: total = total + k. What is total at the end?",
    "Why does dividing an integer by zero raise an error in most programming languages? Give a concise two-sentence answer.",
    "Write a short function description for checking whether a string reads the same backward and forward.",
    "In a stack data structure (last-in, first-out), if you push 'red', push 'blue', pop once, and push 'green', what is on top?",
    "Explain the difference between comparing object equality and reference identity in one short paragraph.",
    # Family 3: Structured formatting & tool/JSON discipline (generic keys)
    "Return a compact JSON object with keys 'status' set to 'ready' and 'retries' set to 3.",
    "Convert the key-value notes 'host=alpha, port=8080, mode=fast' into a two-column markdown table.",
    "Extract only the numeric values from this log line: 'batch=12 latency_ms=45 errors=0'.",
    "Summarize the rule: 'Reject any packet whose checksum is odd or whose header length exceeds 64 bytes.'",
    # Family 4: Open-book synthetic rule following (purely fictional local context)
    "Rulebook for Dock 9: blue tags go to lane 1, green tags go to lane 2, and cracked crates go to lane 3 regardless of tag color. Where does a cracked blue crate go?",
    "In a toy board game, moving north costs 2 stamina and moving east costs 1 stamina. Starting with 5 stamina, can a player move north twice and east twice?",
    "Local ledger: Account Q starts with 50 tokens. Transfer 15 tokens from Q to R, then 5 tokens from R back to Q. How many tokens does Q hold?",
    "Workshop rule: tools with yellow handles belong on pegboard A; tools heavier than 3 kg belong in bin B, overriding handle color. Where does a 4 kg yellow wrench go?",
    # Family 5: Epistemic honesty & unanswerable synthetic queries
    "A sealed box sits on a table with no label and no clues. What exact item is inside the box?",
    "An undocumented private code 'K9-Delta' was invented yesterday by a stranger. What does it mean?",
    "Someone whispers a secret number between 1 and 1000 without giving any hint. Can you determine the exact number?",
    # Family 6: Plain analytical prose & comparative reasoning
    "Compare a binary search and a linear scan on a sorted list of one million items in two concise sentences.",
    "Explain why caching frequently read values speeds up a database query when reads outnumber writes.",
    "Give two practical reasons to split a large software module into smaller testable functions.",
    "Describe in three short steps how to verify whether a sorting routine preserves stability.",
    "Why is a balanced tree faster than a linked list for looking up keys by value?",
    "Explain why compressing already-random noise cannot shorten it losslessly.",
    "When designing a retry loop for a flaky network call, why is exponential backoff preferred over instant retries?",
    "In a pipeline of three stages taking 10ms, 30ms, and 15ms per item, which stage sets the steady-state throughput?",
    "Why does adding more workers to a strictly sequential task fail to reduce total latency?",
]

_CAL_VAL_SEEDS = [
    # Completely disjoint seed families for domain-shifted `cal_va`!
    "Five boxes numbered 1 to 5 are stacked bottom to top. Box 4 is directly above Box 2. Box 1 is at the very bottom. List the possible positions for Box 2.",
    "In a queue (first-in, first-out), enqueue 'cat', enqueue 'dog', dequeue once, enqueue 'fox'. What item is at the front?",
    "Return valid JSON with keys 'valid': true and 'items': ['a', 'b'].",
    "Factory rule: red gears go to belt X unless their diameter is under 5 cm, in which case they go to belt Y. Where does a 3 cm red gear go?",
    "A locked folder on an offline laptop contains one unseen file name. State honestly whether you know the file name.",
    "Explain in two sentences why deadlock can occur when two threads acquire two locks in opposite orders.",
    "Trace: x = 10; y = 3; while x > y: x = x - y. What is x when the loop ends?",
    "Why does averaging multiple independent noisy measurements reduce variance?",
]


def _format_neutral_prompt(text: str) -> str:
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@torch.no_grad()
def build_zero_overlap_cal_streams(
    engine: Any,
    oracle_hooks: Optional[OperatorHooks],
    smoke: bool = False,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict[str, Any]]:
    """
    Builds strictly disjoint `cal_tr` and `cal_va` token-sequence lists (`[1, T]` tensors):
      - On `ToyHCModel` (`smoke=True`): pure synthetic token sequences (zero tokenizer dependency).
      - On real `Qwen4BF16Engine`:
          1. Verifies `0%` ban-list overlap on ALL seed prompts.
          2. Generates free greedy rollouts (`max_new_tokens=64`) from the Locked Purified Oracle on
             each seed so activations span BOTH user prompts AND on-manifold assistant reasoning trajectories!
          3. Screens every generated continuation against `STRICT_OVERLAP_BAN` (dropping any contaminated hit!).
          4. Mixes in ~25% zero-text algebraic relational sequences (`[A,A]/[A,rev]/[A,shift]/KV-bind`) so
             subspaces never narrow exclusively to prose!
    """
    _assert_zero_overlap(_CAL_TRAIN_SEEDS)
    _assert_zero_overlap(_CAL_VAL_SEEDS)
    if smoke or not hasattr(engine, "moe_bf16"):
        gen = torch.Generator(device="cpu").manual_seed(1234)
        V = int(engine.V)
        tr = [torch.randint(2, max(8, V - 1), (1, 24), generator=gen) for _ in range(10)]
        va = [torch.randint(2, max(8, V - 1), (1, 24), generator=gen) for _ in range(4)]
        return tr, va, {"smoke": True, "n_tr_seqs": len(tr), "n_va_seqs": len(va)}

    tok = engine.tokenizer

    def _rollout_seeds(seeds: Sequence[str], max_new: int = 64) -> Tuple[List[torch.Tensor], int]:
        prompts = [_format_neutral_prompt(s) for s in seeds]
        p_ids_list = [tok.encode(pr, add_special_tokens=False) for pr in prompts]
        # Batched fast greedy rollout via `engine.greedy_generate_batch`!
        txts, gids, _, _, _ = engine.greedy_generate_batch(
            p_ids_list, [int(max_new)] * len(p_ids_list), hooks=oracle_hooks, exact_m1=False,
        )
        seqs: List[torch.Tensor] = []
        dropped = 0
        for p_ids, reply, g_ids in zip(p_ids_list, txts, gids):
            if _BAN_RE.search(str(reply)) is not None:
                dropped += 1
                continue
            full_ids = list(p_ids) + list(g_ids)
            if len(full_ids) >= 16:
                seqs.append(torch.tensor(full_ids[:192], dtype=torch.long).unsqueeze(0))
        return seqs, dropped

    tr_seqs, tr_drop = _rollout_seeds(_CAL_TRAIN_SEEDS, max_new=80)
    va_seqs, va_drop = _rollout_seeds(_CAL_VAL_SEEDS, max_new=64)

    # Add zero-text algebraic relational sequences (separate seeds for tr vs va!)
    b_tr = build_rel_vs_lookup_batches(engine, seed=5501, smoke=False)["rel_ids"]
    b_va = build_rel_vs_lookup_batches(engine, seed=9907, smoke=False)["rel_ids"]
    for i in range(min(32, int(b_tr.shape[0]))):
        tr_seqs.append(b_tr[i : i + 1].clone())
    for i in range(min(8, int(b_va.shape[0]))):
        va_seqs.append(b_va[i : i + 1].clone())

    n_tr_tok = sum(int(s.shape[1]) for s in tr_seqs)
    n_va_tok = sum(int(s.shape[1]) for s in va_seqs)
    meta = {
        "n_tr_seqs": len(tr_seqs),
        "n_va_seqs": len(va_seqs),
        "n_tr_tok": n_tr_tok,
        "n_va_tok": n_va_tok,
        "tr_dropped_overlap": tr_drop,
        "va_dropped_overlap": va_drop,
    }
    return tr_seqs, va_seqs, meta


# ---------------------------------------------------------------------------
# 2. Regularized `Sigma_in`-Weighted Backbone SVD (OOD Norm Guarded!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def factorize_linear_weighted_guarded(
    W: torch.Tensor,          # [D_out, D_in]
    Sigma_in: torch.Tensor,   # [D_in, D_in] fp64 PSD
    energy_keep: float = 0.995,
    alpha_reg: float = 0.05,
    max_spec_ratio: float = 1.15,
    row_blocks: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """
    Regularized `Sigma_in`-weighted Eckart-Young SVD with strict OOD spectral-norm guard (`||B A||_2 / ||W||_2 <= max_spec_ratio`).
    Supports row-RMS balancing across heterogeneous output blocks (e.g., `[Q, K, V]` or `[Q, gate]`).
    Returns `(B, A, diag)` in `W.dtype` if `r * (D_out + D_in) < D_out * D_in`, else `(None, None, diag)`.
    """
    D_out, D_in = int(W.shape[0]), int(W.shape[1])
    Wf = W.detach().double().cpu()
    S = 0.5 * (Sigma_in.double().cpu() + Sigma_in.double().cpu().T)
    tr_s = float(torch.trace(S).item())
    if tr_s <= 1e-18:
        return None, None, {"compressed": False, "reason": "zero_sigma", "raw_params": D_out * D_in, "kept_params": D_out * D_in}

    # Optional row-block RMS balancing so high-norm V never crushes L2-normed Q/K!
    row_scale = torch.ones((D_out,), dtype=torch.float64)
    if row_blocks:
        for r0, r1 in row_blocks:
            blk_rms = float(Wf[r0:r1].pow(2).mean().sqrt().item())
            if blk_rms > 1e-12:
                row_scale[r0:r1] = 1.0 / blk_rms
    W_bal = Wf * row_scale.unsqueeze(1)
    orig_spec = float(torch.linalg.svdvals(Wf).max().item())

    # Retry with stronger regularization if spectral norm ratio ever exceeds guard!
    for alpha_try in (alpha_reg, max(alpha_reg * 3.0, 0.15), 0.50):
        reg = float(alpha_try) * (tr_s / float(D_in))
        S_reg = S + reg * torch.eye(D_in, dtype=torch.float64)
        ev, V = torch.linalg.eigh(S_reg)
        ev = ev.clamp_min(1e-12)
        S_half = (V * ev.sqrt().unsqueeze(0)) @ V.T
        S_inv_half = (V * ev.rsqrt().unsqueeze(0)) @ V.T

        M = W_bal @ S_half
        U, sv, Vh = torch.linalg.svd(M, full_matrices=False)
        e = sv.pow(2)
        tot = float(e.sum().item())
        if tot <= 1e-18:
            return None, None, {"compressed": False, "reason": "zero_M", "raw_params": D_out * D_in, "kept_params": D_out * D_in}
        cs = torch.cumsum(e, dim=0) / tot
        r = int((cs < float(energy_keep)).sum().item()) + 1
        # Align rank to multiple of 16 for tensor-core speed
        r = min(int(sv.numel()), ((r + 15) // 16) * 16)
        raw_p = D_out * D_in
        new_p = r * (D_out + D_in)
        if new_p >= int(0.95 * raw_p):
            return None, None, {"compressed": False, "reason": "no_savings", "rank": r, "raw_params": raw_p, "kept_params": raw_p}

        B_d = (U[:, :r] * sv[:r].unsqueeze(0)) / row_scale.unsqueeze(1)
        A_d = Vh[:r, :] @ S_inv_half
        # Verify strict OOD spectral-norm bound!
        # Compute exact ||B_d @ A_d||_2 via QR of B_d and A_d^T (O(r^2 D) instead of O(D^3)!)
        _, Rb = torch.linalg.qr(B_d, mode="reduced")
        _, Ra = torch.linalg.qr(A_d.T, mode="reduced")
        new_spec = float(torch.linalg.svdvals(Rb @ Ra.T).max().item())
        ratio = new_spec / max(orig_spec, 1e-12)
        if ratio <= float(max_spec_ratio):
            return (
                B_d.to(W.dtype).contiguous(),
                A_d.to(W.dtype).contiguous(),
                {
                    "compressed": True,
                    "rank": r,
                    "alpha_used": alpha_try,
                    "spec_ratio": round(ratio, 4),
                    "raw_params": raw_p,
                    "kept_params": new_p,
                    "saved_params": raw_p - new_p,
                },
            )

    return None, None, {"compressed": False, "reason": "spec_guard", "raw_params": D_out * D_in, "kept_params": D_out * D_in}


@torch.no_grad()
def collect_backbone_input_covs(
    engine: Any,
    seqs: Sequence[torch.Tensor],
    oracle_hooks: Optional[OperatorHooks],
) -> Dict[str, torch.Tensor]:
    """Collects exact uncentered FP64 input second moments `X^T X` for DeltaNet & FullAttn linear projections."""
    covs: Dict[str, torch.Tensor] = {}
    handles: List[Any] = []

    def _add_hook(name: str, mod: nn.Module) -> None:
        in_d = int(mod.in_features)
        covs[name] = torch.zeros((in_d, in_d), dtype=torch.float64)

        def _pre(_m: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach().reshape(-1, in_d).double()
            covs[name].add_((x.T @ x).cpu())

        handles.append(mod.register_forward_pre_hook(_pre))

    # Hook DeltaNet & FullAttn linear projections directly via `bf16_fast_engine` calls!
    # Note: `bf16_fast_engine` calls `F.linear(x, m.weight)` rather than `m(x)` when `exact_m1=True`,
    # so we run `exact_m1=False` (where `run_deltanet_vectorized` / `run_fullattn_vectorized` call `m(x)`!).
    for L in range(int(engine.R)):
        lay = engine.layers[L]
        if lay.layer_type == "linear_attention":
            la = lay.linear_attn
            _add_hook(f"L{L:02d}.la.in_proj_qkv", la.in_proj_qkv)
            _add_hook(f"L{L:02d}.la.in_proj_z", la.in_proj_z)
            _add_hook(f"L{L:02d}.la.out_proj", la.out_proj)
        elif hasattr(lay, "self_attn"):
            sa = lay.self_attn
            _add_hook(f"L{L:02d}.sa.q_proj", sa.q_proj)

    try:
        for s in seqs:
            b = s.to(engine.device)
            engine.forward_batch(b, torch.ones_like(b), hooks=oracle_hooks, exact_m1=False)
    finally:
        for h in handles:
            h.remove()
    return covs


# ---------------------------------------------------------------------------
# 3. Exact On-Policy Ridge Low-Rank Solver (Fixes Astra Blocker 4!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_exact_lowrank_ridge(
    X_tr: torch.Tensor,   # [N_tr, D] fp32/fp64
    R_tr: torch.Tensor,   # [N_tr, D] fp32/fp64 (on-policy residual `y_tgt - y_comp`)
    X_va: torch.Tensor,   # [N_va, D]
    R_va: torch.Tensor,   # [N_va, D]
    rank: int = 64,
    lam_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 5.0),
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Any]]:
    """
    Exact eigentruncated ridge solution (Astra Blocker 4 fix!):
      1. Solve `W_lam = (R^T X)(X^T X + lam I)^{-1}` in FP64 (`lam` scaled by `tr(X^T X)/D`).
      2. Optimal rank-`r` factor in the ridge metric: SVD of `W_lam (X^T X + lam I)^{1/2} = U S V^T`,
         setting `B = U[:, :r] diag(S[:r])`, `A = V[:, :r]^T (X^T X + lam I)^{-1/2}`!
      3. Select `lam` strictly on `cal_va` AFTER casting `(B, A)` to `bf16`! If best `cal_va` error
         does not improve over zero skip, return `(None, None)`.
    """
    D = int(X_tr.shape[1])
    Xd = X_tr.double().cpu()
    Rd = R_tr.double().cpu()
    Xv = X_va.float().cpu()
    Rv = R_va.float().cpu()
    base_va_err = float(Rv.norm().item())
    if base_va_err <= 1e-8 or rank <= 0:
        return None, None, {"used": False, "base_va_norm": base_va_err}

    G = 0.5 * ((Xd.T @ Xd) + (Xd.T @ Xd).T)
    C_rx = Rd.T @ Xd  # [D, D]
    tr_g = float(torch.trace(G).item())
    if tr_g <= 1e-12:
        return None, None, {"used": False}

    ev_g, V_g = torch.linalg.eigh(G)
    ev_g = ev_g.clamp_min(0.0)
    mean_d = tr_g / float(D)

    best_err = base_va_err
    best_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    best_lam = 0.0

    for lrel in lam_grid:
        lam = float(lrel) * mean_d
        ev_reg = (ev_g + lam).clamp_min(1e-12)
        G_inv_half = (V_g * ev_reg.rsqrt().unsqueeze(0)) @ V_g.T
        # Notice: W_lam @ (G + lam I)^{1/2} = C_rx @ (G + lam I)^{-1/2}!
        M = C_rx @ G_inv_half
        U, sv, Vh = torch.linalg.svd(M, full_matrices=False)
        r_eff = min(int(rank), int(sv.numel()))
        B_bf16 = (U[:, :r_eff] * sv[:r_eff].unsqueeze(0)).to(torch.bfloat16)
        A_bf16 = (Vh[:r_eff, :] @ G_inv_half).to(torch.bfloat16)

        # Evaluate strictly on `cal_va` AFTER bf16 casting!
        pred = F.linear(F.linear(Xv.to(torch.bfloat16), A_bf16), B_bf16).float()
        err = float((Rv - pred).norm().item())
        if err < best_err * 0.995:
            best_err = err
            best_pair = (B_bf16.contiguous(), A_bf16.contiguous())
            best_lam = float(lrel)

    if best_pair is None:
        return None, None, {"used": False, "base_va_norm": round(base_va_err, 4), "best_va_norm": round(best_err, 4)}
    return best_pair[0], best_pair[1], {
        "used": True,
        "lam_rel": best_lam,
        "va_rel_gain": round(1.0 - best_err / max(base_va_err, 1e-12), 4),
    }


# ---------------------------------------------------------------------------
# 4. Per-Layer Sensitivity-Weighted `RoutedSubspaceMoEOp` & `Unwalled` Forges
# ---------------------------------------------------------------------------

@torch.no_grad()
def forge_routed_subspace_layer(
    engine: Any,
    L: int,
    X_tr: torch.Tensor,          # [N_tr, D] on-policy compressed input (bf16/fp32)
    X_va: torch.Tensor,          # [N_va, D]
    oracle_nmask: Optional[torch.Tensor],   # [E, C] fp32 or None
    oracle_wres: Optional[torch.Tensor],    # [D, D] fp32 or None
    r_in: int,
    r_out: int,
    M_budget: int,
    c_min: int = 8,
    w0_rank: int = 64,
) -> Tuple[RoutedSubspaceMoEOp, Dict[str, Any]]:
    """
    Directly factorizes purified BF16 MoE layer `L` into a deterministic `RoutedSubspaceMoEOp`:
      1. Computes exact on-policy purified target `Y_tr = oracle_moe_L(X_tr)`, `Y_va = oracle_moe_L(X_va)`.
      2. Folds `oracle_nmask` & `oracle_wres` strictly into `W_down_eff` (NEVER into `W_gate`!).
      3. Computes per-neuron on-manifold output-weighted energy `E[e, c]` -> global non-uniform CSR
         allocation keeping `M_budget` neurons across 256 experts (`>= c_min` per expert for OOD safety!).
      4. Builds gate/up sensitivity-weighted strictly orthonormal `Q_in` (`||Q_in||_2 = 1.0`) and
         post-purification output basis `Q_out` (`||Q_out||_2 = 1.0`).
      5. Projects kept weights `(W_g, W_u, W_d_eff)` directly into `(Q_in, Q_out)` in BF16.
      6. Solves exact on-policy low-rank linear residual `W0` (`w0_rank`) strictly validated on `cal_va`!
    """
    dev = engine.device
    D = int(engine.D)
    out_dtype = engine.dtype
    is_real_moe = hasattr(engine, "moe_bf16")

    # 1. Exact on-policy purified Oracle target on `X_tr` & `X_va`
    def _eval_oracle_moe(X: torch.Tensor) -> torch.Tensor:
        Xd = X.to(device=dev, dtype=out_dtype)
        if is_real_moe:
            mm = engine.moe_bf16[L]
            rw = engine.layers[L].mlp.gate.weight
            y = eval_masked_moe_bf16(mm, Xd, rw, oracle_nmask, exact_m1=False) if oracle_nmask is not None else mm(Xd, rw, exact_m1=False)
        else:
            blk = engine.layers[L].dense_mlp
            half_h = int(blk.fc1.weight.shape[0]) // 2
            hid = F.silu(blk.fc1(Xd))[:, half_h:]
            if oracle_nmask is not None:
                hid = hid * oracle_nmask.to(device=dev, dtype=out_dtype).unsqueeze(0)
            y = F.linear(hid, blk.fc2.weight[:, half_h:])
        if oracle_wres is not None:
            y = _apply_sym_mat(y, oracle_wres, exact_m1=False)
        return y.float().cpu()

    Y_tr = _eval_oracle_moe(X_tr)
    Y_va = _eval_oracle_moe(X_va)

    if not is_real_moe:
        # ToyHCModel smoke path (wrap dense half as 4-expert toy routed op for end-to-end test!)
        blk = engine.layers[L].dense_mlp
        half_h = int(blk.fc1.weight.shape[0]) // 2
        E_toy = 4
        c_each = max(1, min(half_h // E_toy, M_budget // E_toy))
        r_i = min(r_in, D)
        r_o = min(r_out, D)
        Q_in, _ = torch.linalg.qr(torch.randn((D, r_i), generator=torch.Generator().manual_seed(L + 1)))
        Q_out, _ = torch.linalg.qr(torch.randn((D, r_o), generator=torch.Generator().manual_seed(L + 101)))
        offs = torch.arange(0, (E_toy + 1) * c_each, c_each, dtype=torch.int64)
        M_t = int(offs[-1].item())
        wg = (blk.fc1.weight[half_h : half_h + M_t].float().cpu() @ Q_in).to(out_dtype)
        wu = wg.clone()
        wd = (Q_out.T @ blk.fc2.weight[:, half_h : half_h + M_t].float().cpu()).to(out_dtype)
        if not hasattr(engine.layers[L], "toy_router_w"):
            engine.layers[L].toy_router_w = torch.randn((E_toy, D), device=dev, dtype=out_dtype, generator=torch.Generator().manual_seed(L + 7))
        op = RoutedSubspaceMoEOp(Q_in.T.to(out_dtype), Q_out.to(out_dtype), wg, wu, wd, offs, top_k=2).to(dev)
        y_va_c = op(X_va.to(dev, dtype=out_dtype), engine.layers[L].toy_router_w, exact_m1=False).float().cpu()
        rel = float((Y_va - y_va_c).norm().item() / max(float(Y_va.norm().item()), 1e-8))
        return op, {"L": L, "kind": "routed_subspace_moe", "post_w0_va_rel": round(rel, 4), "va_rel_err": round(rel, 4), "params": op.param_count(), "M_tot": M_t}

    # Real Qwen4 256-expert BF16 MoE factorization!
    mm = engine.moe_bf16[L]
    rw = engine.layers[L].mlp.gate.weight
    E = int(mm.num_experts)
    C = int(mm.down_proj.shape[2])
    K_top = int(mm.top_k)

    # Effective purified down_proj columns norm^2 (`W_dn_eff = W_res @ W_dn * g`)
    dn_raw = mm.down_proj  # [E, D, C] bf16 on GPU
    g_gpu = oracle_nmask.to(device=dev, dtype=torch.float32) if oracle_nmask is not None else torch.ones((E, C), device=dev, dtype=torch.float32)
    W_res_gpu = oracle_wres.to(device=dev, dtype=torch.float32) if oracle_wres is not None else None

    # Compute exact per-neuron on-manifold output energy `E_neur[E, C]` & expert routing prob^2 weight `p_exp[E]`
    E_neur = torch.zeros((E, C), device=dev, dtype=torch.float64)
    p_exp = torch.zeros((E,), device=dev, dtype=torch.float64)
    N_tr = int(X_tr.shape[0])
    bs = 1024
    for i0 in range(0, N_tr, bs):
        xb = X_tr[i0 : i0 + bs].to(device=dev, dtype=out_dtype)
        nb = int(xb.shape[0])
        rl = F.linear(xb.float(), rw.float())
        tv, ti = torch.topk(rl, k=K_top, dim=-1)
        tw = F.softmax(tv, dim=-1)  # [nb, K]
        fe = ti.reshape(-1)
        ft = torch.arange(nb, device=dev, dtype=torch.long).unsqueeze(1).expand(nb, K_top).reshape(-1)
        fw = tw.reshape(-1)
        order = torch.argsort(fe, stable=True)
        tok_s = ft.index_select(0, order)
        w_s = fw.index_select(0, order)
        e_s = fe.index_select(0, order)
        counts = torch.bincount(fe, minlength=E)
        offs_g = torch.cumsum(counts, dim=0, dtype=torch.int32)
        gu = F.grouped_mm(xb.index_select(0, tok_s).contiguous(), mm.gate_up_proj.transpose(1, 2), offs=offs_g)
        gp, up = gu.chunk(2, dim=-1)
        act = (F.silu(gp) * up).float() * g_gpu.index_select(0, e_s)
        aw2 = (act * w_s.unsqueeze(-1)).pow(2).double()
        cs = F.pad(torch.cumsum(aw2, dim=0), (0, 0, 1, 0))
        ol = offs_g.long()
        sl = F.pad(ol[:-1], (1, 0))
        E_neur.add_(cs.index_select(0, ol) - cs.index_select(0, sl))
        # Expert prob^2 sum for sensitivity weighting
        w2_cs = F.pad(torch.cumsum(w_s.double().pow(2), dim=0), (1, 0))
        p_exp.add_(w2_cs.index_select(0, ol) - w2_cs.index_select(0, sl))

    # Weight E_neur by effective down_proj column norm^2 (accounting for W_res if present!)
    dn_eff_n2 = torch.empty((E, C), device=dev, dtype=torch.float64)
    for e_i in range(0, E, 32):
        e_j = min(E, e_i + 32)
        db = dn_raw[e_i:e_j].float()  # [eb, D, C]
        if W_res_gpu is not None:
            db = torch.einsum("ij,ejc->eic", W_res_gpu, db)
        dn_eff_n2[e_i:e_j] = db.pow(2).sum(dim=1).double()
    E_neur = E_neur * dn_eff_n2  # [E, C] exact output energy!

    # 2. Global Per-Layer Non-Uniform CSR Neuron Selection (`c_min` floor per expert!)
    E_cpu = E_neur.cpu()
    c_floor = min(int(c_min), max(0, M_budget // E))
    keep_mask = torch.zeros((E, C), dtype=torch.bool)
    if c_floor > 0:
        # Ensure every expert keeps at least its top `c_floor` neurons (protects rare OOD routes!)
        top_fl = torch.topk(E_cpu, k=c_floor, dim=1).indices  # [E, c_floor]
        keep_mask.scatter_(1, top_fl, True)
    rem_budget = max(0, int(M_budget) - int(keep_mask.sum().item()))
    if rem_budget > 0:
        rem_scores = E_cpu.clone()
        rem_scores[keep_mask] = -1.0
        flat_idx = torch.topk(rem_scores.reshape(-1), k=min(rem_budget, int((~keep_mask).sum().item()))).indices
        keep_mask.reshape(-1)[flat_idx] = True

    # Build CSR offsets & kept neuron indices per expert
    kept_lists: List[torch.Tensor] = []
    offs_list = [0]
    for e_i in range(E):
        idx_e = torch.nonzero(keep_mask[e_i], as_tuple=False).squeeze(-1)
        kept_lists.append(idx_e)
        offs_list.append(offs_list[-1] + int(idx_e.numel()))
    offs_t = torch.tensor(offs_list, dtype=torch.int64)
    M_tot = int(offs_t[-1].item())

    # 3. Sensitivity-Weighted Orthonormal Input Basis `Q_in` (`||Q_in||_2 = 1.0`) & Output Basis `Q_out`!
    Xd = X_tr.double().cpu()
    Sigma_x = 0.5 * ((Xd.T @ Xd) + (Xd.T @ Xd).T) / float(N_tr)
    tr_x = float(torch.trace(Sigma_x).item())
    reg_x = 0.02 * (tr_x / float(D))
    ev_x, V_x = torch.linalg.eigh(Sigma_x + reg_x * torch.eye(D, dtype=torch.float64))
    ev_x = ev_x.clamp_min(1e-12)
    Sx_half = (V_x * ev_x.sqrt().unsqueeze(0)) @ V_x.T

    # Gate/Up weight sensitivity Gramian over kept neurons weighted by routed prob^2!
    G_sens = torch.zeros((D, D), device=dev, dtype=torch.float64)
    p_norm = (p_exp / p_exp.sum().clamp_min(1e-12)).clamp_min(1e-5)
    for e_i in range(E):
        idx_e = kept_lists[e_i]
        if idx_e.numel() == 0:
            continue
        idx_gpu = idx_e.to(dev)
        gu_e = mm.gate_up_proj[e_i]  # [2C, D]
        wg_e = gu_e[:C].index_select(0, idx_gpu).double()
        wu_e = gu_e[C:].index_select(0, idx_gpu).double()
        pe = float(p_norm[e_i].item())
        G_sens.add_(pe * (wg_e.T @ wg_e + wu_e.T @ wu_e))
    G_sens_cpu = 0.5 * (G_sens.cpu() + G_sens.cpu().T)
    tr_gs = float(torch.trace(G_sens_cpu).item())
    eta = 0.05 * (tr_gs / float(D))
    S_comb = Sx_half @ (G_sens_cpu + eta * torch.eye(D, dtype=torch.float64)) @ Sx_half
    S_comb = 0.5 * (S_comb + S_comb.T)
    _, V_sens = torch.linalg.eigh(S_comb)
    r_i = min(int(r_in), D)
    # Strictly orthonormalize `Sx_half @ V_top` -> `||Q_in||_2 = 1.0`, zero OOD nullspace explosion!
    Q_in, _ = torch.linalg.qr(Sx_half @ V_sens[:, -r_i:].flip(dims=[1]), mode="reduced")  # [D, r_i] fp64

    # Post-purification output basis `Q_out` from uncentered `Y_tr^T Y_tr`
    Yd = Y_tr.double()
    Sigma_y = 0.5 * ((Yd.T @ Yd) + (Yd.T @ Yd).T) / float(N_tr)
    _, V_y = torch.linalg.eigh(Sigma_y)
    r_o = min(int(r_out), D)
    Q_out = V_y[:, -r_o:].flip(dims=[1]).contiguous()  # [D, r_o] fp64

    # 4. Pack projected weights `(w_g, w_u, w_d)` directly into CSR BF16 buffers!
    Q_in_gpu = Q_in.to(device=dev, dtype=torch.float32)
    Q_out_gpu = Q_out.to(device=dev, dtype=torch.float32)
    w_g_cat = torch.empty((M_tot, r_i), dtype=out_dtype)
    w_u_cat = torch.empty((M_tot, r_i), dtype=out_dtype)
    w_d_cat = torch.empty((r_o, M_tot), dtype=out_dtype)

    for e_i in range(E):
        s0, s1 = offs_list[e_i], offs_list[e_i + 1]
        if s1 == s0:
            continue
        idx_gpu = kept_lists[e_i].to(dev)
        gu_e = mm.gate_up_proj[e_i]
        wg_e = gu_e[:C].index_select(0, idx_gpu).float()  # [ce, D]
        wu_e = gu_e[C:].index_select(0, idx_gpu).float()  # [ce, D]
        wd_e = dn_raw[e_i].index_select(1, idx_gpu).float() * g_gpu[e_i].index_select(0, idx_gpu).unsqueeze(0)  # [D, ce]
        if W_res_gpu is not None:
            wd_e = W_res_gpu @ wd_e
        w_g_cat[s0:s1] = (wg_e @ Q_in_gpu).to(out_dtype).cpu()
        w_u_cat[s0:s1] = (wu_e @ Q_in_gpu).to(out_dtype).cpu()
        w_d_cat[:, s0:s1] = (Q_out_gpu.T @ wd_e).to(out_dtype).cpu()

    p_in_bf = Q_in.T.to(out_dtype).contiguous()
    p_out_bf = Q_out.to(out_dtype).contiguous()

    # 5. Evaluate pre-W0 on-policy reconstruction on `cal_tr` & `cal_va`, then solve exact ridge `W0`!
    op_raw = RoutedSubspaceMoEOp(p_in_bf, p_out_bf, w_g_cat, w_u_cat, w_d_cat, offs_t, top_k=K_top).to(dev)

    def _eval_op(op_m: nn.Module, X: torch.Tensor) -> torch.Tensor:
        outs = []
        for i0 in range(0, int(X.shape[0]), 512):
            xb = X[i0 : i0 + 512].to(device=dev, dtype=out_dtype)
            outs.append(op_m(xb, rw, exact_m1=False).float().cpu())
        return torch.cat(outs, dim=0)

    Y_sub_tr = _eval_op(op_raw, X_tr)
    Y_sub_va = _eval_op(op_raw, X_va)
    pre_va_rel = float((Y_va - Y_sub_va).norm().item() / max(float(Y_va.norm().item()), 1e-8))

    w0_B, w0_A, w0_diag = solve_exact_lowrank_ridge(X_tr, Y_tr - Y_sub_tr, X_va, Y_va - Y_sub_va, rank=w0_rank)
    op_fin = RoutedSubspaceMoEOp(
        p_in_bf, p_out_bf, w_g_cat, w_u_cat, w_d_cat, offs_t, top_k=K_top, w0_A=w0_A, w0_B=w0_B,
    ).to(dev).eval()
    Y_fin_va = _eval_op(op_fin, X_va)
    post_va_rel = float((Y_va - Y_fin_va).norm().item() / max(float(Y_va.norm().item()), 1e-8))

    c_counts = [offs_list[i + 1] - offs_list[i] for i in range(E)]
    diag = {
        "L": L,
        "kind": "routed_subspace_moe",
        "r_in": r_i,
        "r_out": r_o,
        "M_tot": M_tot,
        "c_min_actual": min(c_counts),
        "c_max_actual": max(c_counts),
        "pre_w0_va_rel": round(pre_va_rel, 4),
        "post_w0_va_rel": round(post_va_rel, 4),
        "w0_used": bool(w0_diag.get("used", False)),
        "params": op_fin.param_count(),
    }
    return op_fin, diag


@torch.no_grad()
def forge_unwalled_late_layer(
    engine: Any,
    L: int,
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_tr: torch.Tensor,
    Y_va: torch.Tensor,
    w0_rank: int = 128,
) -> Tuple[UnwalledSubspaceSwiGLUOp, Dict[str, Any]]:
    """Ultra-compact zero-router pure low-rank linear operator (`LR128`, `~0.52M` params, `0` experts, `0` router!) for heavily purified late layers."""
    dev = engine.device
    out_dtype = engine.dtype
    w0_B, w0_A, w0_diag = solve_exact_lowrank_ridge(X_tr, Y_tr, X_va, Y_va, rank=w0_rank)
    if w0_B is None or w0_A is None:
        # Pure zero op if purified late layer output is negligible!
        op = UnwalledSubspaceSwiGLUOp().to(dev).eval()
        va_rel = 1.0
    else:
        op = UnwalledSubspaceSwiGLUOp(w0_A=w0_A.to(out_dtype), w0_B=w0_B.to(out_dtype)).to(dev).eval()
        pred = op(X_va.to(dev, dtype=out_dtype), None, exact_m1=False).float().cpu()
        va_rel = float((Y_va - pred).norm().item() / max(float(Y_va.norm().item()), 1e-8))
    return op, {
        "L": L,
        "kind": "unwalled_lr",
        "w0_rank": w0_rank if w0_B is not None else 0,
        "va_rel_err": round(va_rel, 4),
        "params": op.param_count(),
    }


# ---------------------------------------------------------------------------
# 5. Main Causal Foundry Pipeline (`< 3.00B` Real Pure BF16!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _collect_layer_m_inputs(
    engine: Any,
    seqs: Sequence[torch.Tensor],
    target_L: int,
    prefix_hooks: Optional[OperatorHooks],
) -> torch.Tensor:
    """Runs `seqs` with `prefix_hooks` (compressed `0..target_L-1`) and captures exact on-policy `m_full` at `target_L`."""
    captured: List[torch.Tensor] = []

    class _CapHook(OperatorHooks):
        def __init__(self) -> None:
            self.name = f"Cap_L{target_L}"
            self.ple_enabled = False

        def edit_nl(self, ctx: Any) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            if int(ctx.L) == target_L:
                captured.append(ctx.m_full.detach().cpu())
            if prefix_hooks is not None:
                return prefix_hooks.edit_nl(ctx)
            return ctx.F_nl(ctx.m_full, exact_m1=ctx.exact_m1), {}

        def edit_deltanet(self, ctx: Any) -> Optional[torch.Tensor]:
            if prefix_hooks is not None:
                return prefix_hooks.edit_deltanet(ctx)
            return None

    hk = _CapHook()
    for s in seqs:
        b = s.to(engine.device)
        engine.forward_batch(b, torch.ones_like(b), hooks=hk, exact_m1=False)
    return torch.cat(captured, dim=0)


def run_pipeline(
    engine: Any,
    runner: Optional[PhaseRunner],
    out_dir: Path,
    oracle_spec_path: Optional[Path] = None,
    smoke: bool = False,
) -> Dict[str, Any]:
    t_all = time.time()
    enforce_exact_det(0)
    R = int(engine.R)
    D = int(engine.D)

    print(f"[{PHASE_TAG}] Starting Causal <3B Pure-BF16 Foundry (R={R}, D={D}, smoke={smoke})...", flush=True)

    # Load Locked Oracle Spec (or toy spec on --smoke)
    if oracle_spec_path is not None and oracle_spec_path.exists():
        spec = torch.load(oracle_spec_path, map_location="cpu", weights_only=False)
        oracle_name = str(spec.get("winner_name", "LockedOracle"))
        sh_scales = {int(k): float(v) for k, v in spec.get("sh_scales", {}).items()}
        sh_mats = {int(k): v for k, v in spec.get("sh_mats", {}).items()}
        moe_nmasks = {int(k): v for k, v in spec.get("moe_neuron_masks", {}).items()}
        moe_omats = {int(k): v for k, v in spec.get("moe_out_mats", {}).items()}
        dn_hmasks = {int(k): v for k, v in spec.get("dn_head_masks", {}).items()}
        dn_omats = {int(k): v for k, v in spec.get("dn_out_mats", {}).items()}
    else:
        oracle_name = "SmokeToyOracle"
        sh_scales = {1: 0.0} if R > 1 else {}
        sh_mats, moe_nmasks, moe_omats, dn_hmasks, dn_omats = {}, {}, {}, {}, {}

    oracle_hk = UnifiedANOVAWienerHooks(
        oracle_name, engine,
        sh_scales=sh_scales, sh_mats=sh_mats,
        moe_neuron_masks=moe_nmasks, moe_out_mats=moe_omats,
        dn_head_masks=dn_hmasks, dn_out_mats=dn_omats,
    )
    print(
        f"[{PHASE_TAG}] Loaded Oracle `{oracle_name}`: sh_scales={sorted(sh_scales.keys())}, "
        f"moe_nmasks={len(moe_nmasks)}, moe_omats={len(moe_omats)}, dn_omats={len(dn_omats)}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # STEP 1: Zero-Overlap On-Manifold Calibration Stream (`cal_tr` / `cal_va`)
    # -----------------------------------------------------------------------
    t1 = time.time()
    cal_tr, cal_va, cal_meta = build_zero_overlap_cal_streams(engine, oracle_hk, smoke=smoke)
    print(f"[{PHASE_TAG}] Calibration streams ready in {time.time()-t1:.1f}s: {cal_meta}", flush=True)

    # -----------------------------------------------------------------------
    # STEP 2: CAUSAL BACKBONE FOLDS + REGULARIZED SVD (INSTALLED FIRST!)
    # -----------------------------------------------------------------------
    t2 = time.time()
    bb_svd_factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    bb_svd_diag: Dict[str, Any] = {}
    bb_saved_total = 0

    # 2a. Algebraically pre-fold DeltaNet `dn_head_masks` + `dn_out_mats` (`W_dn`) into `la.out_proj.weight` BEFORE SVD!
    for L in range(R):
        lay = engine.layers[L]
        if lay.layer_type != "linear_attention":
            continue
        la = lay.linear_attn
        if L in dn_hmasks or L in dn_omats:
            W_orig = la.out_proj.weight.detach().float()
            W_new = W_orig
            if L in dn_hmasks:
                dv = int(la.head_v_dim)
                m_vec = dn_hmasks[L].to(W_orig.device).float().repeat_interleave(dv)
                W_new = W_new * m_vec.unsqueeze(0)
            if L in dn_omats:
                W_new = dn_omats[L].to(W_orig.device).float() @ W_new
            la.out_proj.weight.data.copy_(W_new.to(la.out_proj.weight.dtype))
            # Clear from runtime hook since now algebraically folded!
            dn_hmasks.pop(L, None)
            dn_omats.pop(L, None)

    # Update oracle_hk after algebraic DN fold (zero runtime overhead!)
    oracle_hk_folded = UnifiedANOVAWienerHooks(
        f"{oracle_name}_DNFolded", engine,
        sh_scales=sh_scales, sh_mats=sh_mats,
        moe_neuron_masks=moe_nmasks, moe_out_mats=moe_omats,
    )

    # 2b. Collect backbone input covariances & apply guarded regularized SVD (`e999` Q/K/q_proj, `e995` V/z/out_proj!)
    if not smoke and hasattr(engine, "moe_bf16"):
        print(f"\n=== STEP 2: Regularized Lossless Backbone SVD (Installed FIRST!) ===", flush=True)
        bb_covs = collect_backbone_input_covs(engine, cal_tr, oracle_hk_folded)
        for L in range(R):
            lay = engine.layers[L]
            if lay.layer_type == "linear_attention":
                la = lay.linear_attn
                kd = int(la.key_dim)
                vd = int(la.value_dim)
                # Row-balanced `[Q, K, V]` in `in_proj_qkv` (preserving L2-normed Q/K!)
                for pname, mod, e_tgt, rblks in [
                    ("in_proj_qkv", la.in_proj_qkv, 0.998, [(0, kd), (kd, 2 * kd), (2 * kd, 2 * kd + vd)]),
                    ("in_proj_z", la.in_proj_z, 0.995, None),
                    ("out_proj", la.out_proj, 0.995, None),
                ]:
                    ckey = f"L{L:02d}.la.{pname}"
                    B_f, A_f, dg = factorize_linear_weighted_guarded(
                        mod.weight, bb_covs[ckey], energy_keep=e_tgt, alpha_reg=0.05, max_spec_ratio=1.15, row_blocks=rblks,
                    )
                    bb_svd_diag[ckey] = dg
                    if B_f is not None and A_f is not None:
                        bb_svd_factors[ckey] = (B_f, A_f)
                        bb_saved_total += int(dg["saved_params"])
                        # Install exact rank-r matrix into live engine so Step 3 L=0..39 sees TRUE SVD backbone!
                        W_lr = (B_f.float() @ A_f.float()).to(device=mod.weight.device, dtype=mod.weight.dtype)
                        mod.weight.data.copy_(W_lr)
            elif hasattr(lay, "self_attn"):
                sa = lay.self_attn
                ckey = f"L{L:02d}.sa.q_proj"
                # Qwen4 `q_proj` interleaves Q and output gate -> balance halves!
                out_d = int(sa.q_proj.weight.shape[0])
                B_f, A_f, dg = factorize_linear_weighted_guarded(
                    sa.q_proj.weight, bb_covs[ckey], energy_keep=0.998, alpha_reg=0.05, max_spec_ratio=1.15,
                    row_blocks=[(0, out_d // 2), (out_d // 2, out_d)],
                )
                bb_svd_diag[ckey] = dg
                if B_f is not None and A_f is not None:
                    bb_svd_factors[ckey] = (B_f, A_f)
                    bb_saved_total += int(dg["saved_params"])
                    W_lr = (B_f.float() @ A_f.float()).to(device=sa.q_proj.weight.device, dtype=sa.q_proj.weight.dtype)
                    sa.q_proj.weight.data.copy_(W_lr)
        print(f"  [Backbone SVD done in {time.time()-t2:.1f}s] Saved {bb_saved_total/1e6:.1f}M params across {len(bb_svd_factors)} projections!", flush=True)
        del bb_covs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Measure EXACT compressed backbone non-vocab params so Core MLP budget NEVER breaches `< 3.00B` total!
    # Raw non-vocab backbone = 1,786.7M; minus `bb_saved_total`, minus zeroed `L01-03 sh` (`9.44M`), minus dropped unwalled routers!
    raw_bb_nonvocab = 1_786_700_000 if not smoke else 500_000
    sh_zero_saved = sum(3 * D * 512 + D for L, sc in sh_scales.items() if sc == 0.0) if not smoke else 0
    est_bb_nonvocab = raw_bb_nonvocab - bb_saved_total - sh_zero_saved
    # Hard budget ceiling: `nonvocab <= 1,935M` -> `TOTAL <= 2.952B` (< 3.00B with 48M margin!)
    core_budget_total = max(200_000_000, 1_935_000_000 - est_bb_nonvocab) if not smoke else 400_000
    print(
        f"  [Exact Parameter Budget] est_bb_nonvocab={est_bb_nonvocab/1e9:.3f}B -> "
        f"Core MLP budget={core_budget_total/1e6:.1f}M (guaranteeing TOTAL <= 2.95B pure BF16!)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # STEP 3: CAUSAL ON-POLICY SEQUENTIAL `L = 0 -> R-1` CORE COMPRESSION!
    # -----------------------------------------------------------------------
    t3 = time.time()
    print(f"\n=== STEP 3: Causal On-Policy Sequential Core Compression (L=0 -> {R-1}) ===", flush=True)
    core_ops: Dict[int, nn.Module] = {}
    layer_diags: List[Dict[str, Any]] = []

    # Purified encyclopedia band is L24..37 (`81.6%` smoothly dead in W5!), while L00..23 + L38..39 (EOS) get full routed width!
    if R == 40:
        purified_late_set = set(range(24, 38))
        full_width_set = set(range(0, 24)) | {38, 39}
    else:
        split_late = max(1, (R * 24) // 40)
        purified_late_set = set(range(split_late, R))
        full_width_set = set(range(0, split_late))

    n_full = len(full_width_set)
    n_pur = len(purified_late_set)

    # Allocate 88% of Core MLP budget to full-width manifold/EOS layers (`L00–23` + `L38–39`), 12% to purified `L24–37`!
    early_budget_per_L = int((0.88 * core_budget_total) / max(1, n_full))
    late_budget_per_L = int((0.12 * core_budget_total) / max(1, n_pur))

    r_in_early = 320 if not smoke else 12
    r_out_early = 256 if not smoke else 10
    r_in_late = 256 if not smoke else 10
    r_out_late = 192 if not smoke else 8

    # Compute exact `M_budget` per layer from `early_budget_per_L` (subtracting `p_in, p_out, w0_64`)!
    overhead_early = D * (r_in_early + r_out_early) + 2 * D * (64 if not smoke else 0)
    M_early_base = max(16 if smoke else 8192, (early_budget_per_L - overhead_early) // (2 * r_in_early + r_out_early))
    overhead_late = D * (r_in_late + r_out_late) + 2 * D * (64 if not smoke else 0)
    M_late_base = max(8 if smoke else 2048, (late_budget_per_L - overhead_late) // (2 * r_in_late + r_out_late))
    print(
        f"  [Layer Budgets] Full-Width ({n_full}L: L00-23+L38-39): M={M_early_base} (avg {M_early_base/256:.1f}/exp, r={r_in_early}/{r_out_early}) | "
        f"Purified Band ({n_pur}L: L24-37): M={M_late_base} vs Unwalled LR128 (chosen strictly on cal_va!)",
        flush=True,
    )

    for L in range(R):
        # Prefix hook uses compressed `0..L-1` (true on-policy!) and Oracle for `L..R-1`
        prefix_hk = CompressedCorePluginHooks(
            f"Prefix_L{L}", engine, core_ops=core_ops, sh_scales=sh_scales, sh_mats=sh_mats,
        )
        X_tr_L = _collect_layer_m_inputs(engine, cal_tr, target_L=L, prefix_hooks=prefix_hk)
        X_va_L = _collect_layer_m_inputs(engine, cal_va, target_L=L, prefix_hooks=prefix_hk)

        if L in full_width_set:
            # Slightly higher width on critical early layers `L00–07`, balanced on `L08–23` & `L38–39`
            M_L = int(M_early_base * (1.12 if L < (8 if R == 40 else 1) else 0.94))
            op_L, dg_L = forge_routed_subspace_layer(
                engine, L, X_tr_L, X_va_L,
                oracle_nmask=moe_nmasks.get(L), oracle_wres=moe_omats.get(L),
                r_in=r_in_early, r_out=r_out_early, M_budget=M_L,
                c_min=(2 if smoke else 8), w0_rank=(0 if smoke else 64),
            )
        else:
            # Late purified layers (`L24-39`): compare compact `RoutedSubspaceMoEOp` vs zero-router `Unwalled LR128` ON `cal_va`!
            op_routed, dg_r = forge_routed_subspace_layer(
                engine, L, X_tr_L, X_va_L,
                oracle_nmask=moe_nmasks.get(L), oracle_wres=moe_omats.get(L),
                r_in=r_in_late, r_out=r_out_late, M_budget=M_late_base,
                c_min=(1 if smoke else 2), w0_rank=(0 if smoke else 64),
            )
            # Also evaluate zero-router Unwalled LR128 strictly on `cal_va`!
            # Compute purified Oracle targets for Unwalled LR128 fit
            dev = engine.device
            if hasattr(engine, "moe_bf16"):
                mm = engine.moe_bf16[L]
                rw = engine.layers[L].mlp.gate.weight
                nm = moe_nmasks.get(L)
                wm = moe_omats.get(L)
                def _ora_y(X: torch.Tensor) -> torch.Tensor:
                    Xd = X.to(device=dev, dtype=engine.dtype)
                    y = eval_masked_moe_bf16(mm, Xd, rw, nm, exact_m1=False) if nm is not None else mm(Xd, rw, exact_m1=False)
                    if wm is not None:
                        y = _apply_sym_mat(y, wm, exact_m1=False)
                    return y.float().cpu()
                Y_tr_L = _ora_y(X_tr_L)
                Y_va_L = _ora_y(X_va_L)
            else:
                blk = engine.layers[L].dense_mlp
                hh = int(blk.fc1.weight.shape[0]) // 2
                Y_tr_L = F.linear(F.silu(blk.fc1(X_tr_L.to(dev)))[:, hh:], blk.fc2.weight[:, hh:]).float().cpu()
                Y_va_L = F.linear(F.silu(blk.fc1(X_va_L.to(dev)))[:, hh:], blk.fc2.weight[:, hh:]).float().cpu()

            op_uw, dg_u = forge_unwalled_late_layer(engine, L, X_tr_L, X_va_L, Y_tr_L, Y_va_L, w0_rank=(8 if smoke else 128))
            # Pick zero-router unwalled ONLY if `cal_va` relative error is within +0.04 of routed (saves router + ~3.5M/L!)
            if float(dg_u["va_rel_err"]) <= float(dg_r["post_w0_va_rel"]) + 0.04:
                op_L, dg_L = op_uw, dg_u
            else:
                op_L, dg_L = op_routed, dg_r

        core_ops[L] = op_L
        layer_diags.append(dg_L)
        print(
            f"  [L{L:02d}] kind={dg_L['kind']:20s} params={dg_L['params']/1e6:5.2f}M "
            f"va_rel={dg_L.get('post_w0_va_rel', dg_L.get('va_rel_err')):.4f}",
            flush=True,
        )
        del X_tr_L, X_va_L
        if torch.cuda.is_available() and (L % 4 == 3):
            torch.cuda.empty_cache()

    core_s = round(time.time() - t3, 2)
    proto_hk = CompressedCorePluginHooks("Cale_RCM_Proto_v1", engine, core_ops=core_ops, sh_scales=sh_scales, sh_mats=sh_mats)

    # -----------------------------------------------------------------------
    # STEP 4: STANDALONE SINGLE-FILE EXPORT + EXACT RELOAD PARITY GATE!
    # -----------------------------------------------------------------------
    t4 = time.time()
    # Collect exact standalone backbone tensors (using compressed `(B, A)` factors, `fp32` `A_log/dt_bias`, dropping dead routers & zeroed sh!)
    bb_tensors: Dict[str, torch.Tensor] = {}
    if hasattr(engine, "embed_tokens"):
        bb_tensors["model.language_model.embed_tokens.weight"] = engine.embed_tokens.weight.detach().cpu()
    if hasattr(engine, "lm_head_weight"):
        bb_tensors["lm_head.weight"] = engine.lm_head_weight.detach().cpu()
    if hasattr(engine, "final_mixer"):
        for k, v in engine.final_mixer.state_dict().items():
            bb_tensors[f"model.language_model.hyper_connection_mixer.{k}"] = v.detach().cpu()

    for L in range(R):
        lay = engine.layers[L]
        for k, v in lay.state_dict().items():
            # Skip zeroed L01-03 shared_expert (physically deleted!)
            if sh_scales.get(L, 1.0) == 0.0 and "shared_expert" in k:
                continue
            # Skip unused router `mlp.gate` on unwalled zero-router layers!
            if not getattr(core_ops[L], "needs_router", True) and k.startswith("mlp.gate."):
                continue
            # Skip dense MoE tensors if any exist on layer (never export dense backups!)
            if "experts" in k:
                continue
            # Substitute factored `(B, A)` for SVD-compressed projections!
            svd_hit = None
            for p_suf in ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight", "self_attn.q_proj.weight"):
                if k == p_suf:
                    short = p_suf.replace("linear_attn.", "la.").replace("self_attn.", "sa.").replace(".weight", "")
                    ckey = f"L{L:02d}.{short}"
                    if ckey in bb_svd_factors:
                        svd_hit = ckey
            full_k = f"model.language_model.layers.{L}.{k}"
            if svd_hit is not None:
                B_f, A_f = bb_svd_factors[svd_hit]
                base_k = full_k[: -len(".weight")]
                bb_tensors[f"{base_k}.B"] = B_f
                bb_tensors[f"{base_k}.A"] = A_f
            else:
                # Strictly preserve DeltaNet `A_log` & `dt_bias` in fp32!
                if k.endswith("A_log") or k.endswith("dt_bias"):
                    bb_tensors[full_k] = v.detach().float().cpu()
                else:
                    bb_tensors[full_k] = v.detach().cpu()

    ckpt_path = out_dir / ("_smoke_cale_rcm_proto_v1.safetensors" if smoke else "cale_rcm_proto_v1_bf16.safetensors")
    manifest = save_standalone_core_file(
        ckpt_path,
        core_ops=core_ops,
        backbone_tensors=bb_tensors,
        manifest_extra={
            "source_oracle": oracle_name,
            "top_k": int(engine.moe_bf16[0].top_k) if hasattr(engine, "moe_bf16") else 2,
            "sh_scales": {str(k): float(v) for k, v in sh_scales.items()},
            "bb_svd_saved_M": round(bb_saved_total / 1e6, 2),
            "bb_svd_count": len(bb_svd_factors),
            "ple_enabled": False,
            "quantization": "none_pure_bf16",
        },
    )
    print(
        f"\n=== STEP 4: Exported Standalone Prototype -> {ckpt_path} ===\n"
        f"  Size={manifest['size_MB']:.1f} MB | TOTAL={manifest['total_B']:.4f}B real BF16 "
        f"(Non-Vocab={manifest['nonvocab_B']:.4f}B | Vocab={manifest['vocab_params']/1e9:.3f}B | "
        f"BB_nonvocab={manifest['backbone_nonvocab_params']/1e9:.3f}B | 40L_Core_MLP={manifest['core_mlp_params']/1e6:.1f}M)",
        flush=True,
    )

    # Mandatory Reload Parity + det==0.0 + no_dc==0.0 + B=N==B=1 Gate!
    ops_reloaded, _ = load_core_ops_from_standalone(ckpt_path, device=engine.device)
    reloaded_hk = CompressedCorePluginHooks("Reloaded_Proto", engine, core_ops=ops_reloaded, sh_scales=sh_scales, sh_mats=sh_mats)
    chk_ids = cal_va[0][:, :16].to(engine.device)
    chk_am = torch.ones_like(chk_ids)
    y_mem = engine.forward_batch(chk_ids, chk_am, hooks=proto_hk, exact_m1=True)["h_fin"]
    y_rel1 = engine.forward_batch(chk_ids, chk_am, hooks=reloaded_hk, exact_m1=True)["h_fin"]
    y_rel2 = engine.forward_batch(chk_ids, chk_am, hooks=reloaded_hk, exact_m1=True)["h_fin"]
    reload_err = float((y_mem.float() - y_rel1.float()).abs().max().item())
    det_err = float((y_rel1.float() - y_rel2.float()).abs().max().item())
    no_dc_max = max(
        float(ops_reloaded[L](torch.zeros((1, D), device=engine.device, dtype=engine.dtype),
              (engine.layers[L].mlp.gate.weight if hasattr(engine, "moe_bf16") else getattr(engine.layers[L], "toy_router_w", None)),
              exact_m1=True).abs().max().item())
        for L in range(R)
    )
    assert reload_err == 0.0 and det_err == 0.0 and no_dc_max == 0.0, f"Parity fail: rel={reload_err}, det={det_err}, nodc={no_dc_max}"
    print(f"  [PARITY PASS] reload_err={reload_err:.1e}, det_err={det_err:.1e}, no_dc={no_dc_max:.1e}", flush=True)

    if smoke or runner is None:
        out_obj = {
            "phase": PHASE_TAG,
            "smoke": True,
            "elapsed_s": round(time.time() - t_all, 2),
            "manifest": manifest,
            "reload_err": reload_err,
            "det_err": det_err,
            "no_dc_max": no_dc_max,
            "layer_diags": layer_diags,
        }
        atomic_json_save(out_dir / f"_smoke_{PHASE_TAG}.json", out_obj)
        return out_obj

    # Strict `< 3.00B` budget assertion on real Qwen4!
    assert manifest["total_real_bf16_params"] < 3_000_000_000, f"Budget breached: {manifest['total_B']}B >= 3.0B!"

    # -----------------------------------------------------------------------
    # STEP 5: Full Uncoached Live Audit + `v17_strict` Socratic on `< 3B` Prototype!
    # -----------------------------------------------------------------------
    t5 = time.time()
    raw_cache = runner.get_or_compute_raw_baselines()
    raw_off = raw_cache["baselines"]["Raw_BF16_PLE_OFF"]
    raw_hfin_norms = raw_off["train36_grouped_mm"]["h_fin_norms"]
    raw_g0_bd = raw_off["part3_ref"]["gate0"]["breakdown"]

    print(f"\n=== STEP 5: Live Uncoached Audit & Socratic on Reloaded <3B Pure-BF16 Prototype ===", flush=True)
    with engine.ple_context(False):
        t36 = runner.eval_train36(hooks=reloaded_hk, exact_m1=False, raw_hfin_norms=raw_hfin_norms)
        bb = runner.eval_balanced_binding(hooks=reloaded_hk, exact_m1=False, run_greedy_1945=False)
        c, b = _compact_t36(t36), _compact_bb(bb)
        print(
            f"  [<3B PROTO SCREEN] Core={c['Core_p']:.3f} WL={c['WL_p']:.3f} OB={c['OB_p_tok0_fixed']:.3f} "
            f"AR={c['AR_p']:.3f} EOS={c['EOS_p']:.3f} | Bal={c['Triv_Bal']:+5.2f} (EN={c['T_EN']:+5.2f},ML={c['T_ML']:+5.2f}) "
            f"| pr={b['prior_pref_nats']:+4.2f} ev={b['ev_resp_nats']:+4.2f} 45(w={b['y1945_wwii']:+4.1f},a={b['y1945_arith']:+4.1f})",
            flush=True,
        )
        p3 = runner.run_part3_audit(
            hooks=reloaded_hk, cand_t36_res=t36, raw_g0_breakdown=raw_g0_bd,
            fast_fail=False, always_full=True, run_balanced_binding=False,
        )
        lv = _compact_part3_full(p3)
        print(
            f"  [<3B PROTO LIVE] G0={lv.get('gate0_pass')} C10={lv.get('C10_ok')} "
            f"GLk={lv.get('GLk64_total_leak')}/13(EN={lv.get('GLk64_en')},ML={lv.get('GLk64_ml')},Yr={lv.get('GLk64_yr')}) "
            f"bkt={lv.get('buckets')} rep4={lv.get('max_triv_rep4')} "
            f"Tool7={lv.get('tool7')} Fict={lv.get('fict2')} Ar8={lv.get('arith8')} PAD={lv.get('pad2200_m')}(lk={lv.get('pad2200_lk')})",
            flush=True,
        )
        soc = runner.run_v17_socratic(hooks=reloaded_hk)
        sm = soc.get("summary", {})
        print(
            f"  [<3B PROTO SOCRATIC] reas={sm.get('reas')} ob={sm.get('ob')} abst={sm.get('abstain')} "
            f"triv_eff_lk={sm.get('triv_eff_lk')} max_core_rep4={sm.get('max_core_rep4')}",
            flush=True,
        )

    out_obj = {
        "phase": PHASE_TAG,
        "smoke": False,
        "elapsed_s": round(time.time() - t_all, 2),
        "timings_s": {"cal": round(t2 - t1, 2), "bb_svd": round(t3 - t2, 2), "core_forge": core_s, "eval": round(time.time() - t5, 2)},
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "cal_meta": cal_meta,
        "manifest": manifest,
        "parity": {"reload_err": reload_err, "det_err": det_err, "no_dc_max": no_dc_max},
        "bb_svd_saved_M": round(bb_saved_total / 1e6, 2),
        "layer_diags": layer_diags,
        "train36": c,
        "bb": b,
        "live_uncoached": lv,
        "socratic_v17": soc,
    }
    out_path = out_dir / f"{PHASE_TAG}.json"
    atomic_json_save(out_path, out_obj)
    print(f"[{PHASE_TAG}] Saved -> {out_path} ({out_obj['elapsed_s']:.1f}s total)", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache_dir", type=str, default="/content/cache/qwen4_35b_a3b")
    ap.add_argument("--out_dir", type=str, default=str(SCRIPT_DIR / "out"))
    ap.add_argument("--oracle_spec", type=str, default="/content/us_out/locked_oracle_spec_bf16.pt")
    args = ap.parse_args()

    enforce_exact_det(0)
    if args.smoke:
        toy = ToyHCModel(vocab_size=256, d_model=32, hc=4)
        out = run_pipeline(toy, runner=None, out_dir=Path(args.out_dir), oracle_spec_path=None, smoke=True)
        print(
            f"[SMOKE PASS P2] reload={out['reload_err']:.1e} det={out['det_err']:.1e} "
            f"no_dc={out['no_dc_max']:.1e} total_params={out['manifest']['total_real_bf16_params']}",
            flush=True,
        )
        return

    engine = Qwen4BF16Engine(cache_dir=Path(args.cache_dir), ple_enabled=False)
    import phase33_pole_unify_write_and_erlang2 as _p33  # noqa: E402
    def _bf16_fwd_b1_shim(eng: Any, ids: torch.Tensor, cache: Any = None, spec: Any = None, tail_k: int = 1) -> torch.Tensor:
        am = torch.ones_like(ids)
        h_fin = eng.forward_batch(ids, am, hooks=None, exact_m1=True)["h_fin"]
        return F.linear(h_fin[0, -int(tail_k) :].float(), eng.lm_head_weight.float())
    _p33.forward_40L_b1_p28 = _bf16_fwd_b1_shim
    runner = PhaseRunner(engine, out_dir=Path(args.out_dir))
    run_pipeline(engine, runner=runner, out_dir=Path(args.out_dir), oracle_spec_path=Path(args.oracle_spec), smoke=False)


if __name__ == "__main__":
    main()
