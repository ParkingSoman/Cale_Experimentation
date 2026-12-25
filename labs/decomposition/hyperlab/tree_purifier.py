#!/usr/bin/env python3
"""Pure Iterative Hole-Filling Subtree Closure (`tree_purifier.py`).

Starts from an existing working 6B Reasoning Core (`R2_FullH_a05`, 25% flat + floor=4)
and iteratively closes missing-parent holes via pure 1-in / 1-out swaps (zero `base_energy`
crutch!) until the core reaches >= 99% self-contained tree closure or its true fixed-point
floor on live cascaded held-out reasoning text:

  1. Assistant-Only Reasoning + Recovery Shake Bank (~3.5K-4K tokens, 0% chat headers):
     Masks out all system/user prompt & `<|im_start|>/<|im_end|>` boilerplate so 100% of
     audited switches are real assistant `<think>`, tool-calling, error-recovery, and answer
     tokens. Keeps a strictly disjoint Held-Out Assistant Audit Batch (~768-1,024 tokens)
     never used for voting.

  2. One-Pass Frozen 35B Teacher Snapshot + Built-In Trust Gates (~18s on Studio):
     - Runs frozen `Qwen4-35B` ONCE over the Shake Bank and Held-Out Audit Batch.
     - Trust Gate 1: Exact 4-stream conservation (< 0.005) & `y_full == y_kept + y_del` (< 1e-4).
     - Trust Gate 2: Live 35B single-neuron Router knockouts on held-out text (>= 85% sign acc).

  3. Fast 25%-Only Iterative Hole-Filling Loop (~6-12s/pass + 3s Live Cascaded Check):
     - Audits ALL 5 connection types:
         (a) Direct 4-stream `MLP -> W_gate` switches (Opener + Veto, Q3 `- x -` masked)
         (b) Direct 4-stream `MLP -> W_router` expert dispatch (`p_full - p_kept`)
         (c) Open `W_up` payloads + `L39` output canopy anchor
         (d) Indirect `MLP -> Attention / DeltaNet -> Later Layers` via 3s Live Cascaded Audit
         (e) Frozen backbone floor (`Embed + PLE + Shared Expert`) automatically factored out
     - Executes pure 1-in / 1-out swaps (pull IN missing 35B parents, pop OFF harmful or
       disconnected dead-end kept neurons, honoring `floor=4/expert`).
     - Accepts a pass ONLY if the 3s Live Cascaded Held-Out Check improves (otherwise backtracks
       and halves swap step). Repeats until `>= 99%` closure or fixed-point convergence.

  4. Post-Convergence Connected-Tree Audit & Arm-2 Straggler Trimming:
     Measures true connected-tree occupancy vs. leftover disconnected stragglers inside 25%,
     and produces an optional trimmed mask popping leftover stragglers off (`floor=4` preserved).

Usage:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/tree_purifier.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx
from .gate_tree_closure import VERIFY_HELDOUT_PROMPTS, _dequant_all_experts_bf16, compute_gate_demands_np, sigmoid_np
from .hardware_profile import apply_metal_profile, maybe_clear_cache
from .m5_recovery_dagger_lab import select_flat_floor4_mask_np

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))


# =============================================================================
# 1. Pure-CPU Reference Math (Unit-Tested via `--self-test`, Zero MLX Required)
# =============================================================================

def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    m = np.max(x64, axis=axis, keepdims=True)
    e = np.exp(np.clip(x64 - m, -60.0, 0.0))
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-30)


def compute_router_demands_np(
    z_full: np.ndarray,
    z_kept: np.ndarray,
    top_k: int = 8,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Exact first-order router healing & support demands on `(N, E)` router logits.

    - `err_route = p_full - p_kept`: positive on under-routed experts, negative on over-routed.
    - `sup_route = p_full - 1/E`: positive on truly routed experts.
    """
    zf = np.asarray(z_full, dtype=np.float64)
    zk = np.asarray(z_kept, dtype=np.float64)
    pf = softmax_np(zf, axis=-1)
    pk = softmax_np(zk, axis=-1)
    E = zf.shape[-1]
    err_route = pf - pk
    sup_route = pf - (1.0 / float(max(E, 1)))

    k = min(int(top_k), E)
    tf = np.argpartition(-zf, kth=k - 1, axis=-1)[:, :k]
    tk = np.argpartition(-zk, kth=k - 1, axis=-1)[:, :k]
    hits = 0
    for i in range(zf.shape[0]):
        hits += len(set(tf[i].tolist()) & set(tk[i].tolist()))
    ov_pct = 100.0 * hits / max(zf.shape[0] * k, 1)
    kl = float(np.mean(np.sum(pf * (np.log(np.maximum(pf, 1e-12)) - np.log(np.maximum(pk, 1e-12))), axis=-1)))
    return err_route, sup_route, dict(top8_overlap_pct=round(ov_pct, 2), router_kl=round(kl, 5))


def compute_open_up_demands_np(
    g_full: np.ndarray,
    u_full: np.ndarray,
    u_kept: np.ndarray,
    keep_mask: np.ndarray,
    clip_val: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bounded payload healing & support demands ONLY on open kept non-Q3 gates (`g_full > 0`)."""
    gf = np.asarray(g_full, dtype=np.float64)
    uf = np.asarray(u_full, dtype=np.float64)
    uk = np.asarray(u_kept, dtype=np.float64)
    km = np.broadcast_to(np.asarray(keep_mask, dtype=bool), gf.shape)
    open_valid = km & (gf > 0.0)
    g_wt = np.where(open_valid, np.minimum(gf * sigmoid_np(gf), clip_val), 0.0)
    err_up = np.clip(uf - uk, -clip_val, clip_val) * g_wt
    sup_up = np.clip(uf, -clip_val, clip_val) * g_wt
    return err_up, sup_up


def one_in_one_out_hole_step_np(
    keep_mask_40: np.ndarray,
    lin_40: np.ndarray,
    quad_40: np.ndarray,
    own_flip_40: np.ndarray,
    active_cnt_40: np.ndarray,
    *,
    step_frac: float = 0.025,
    floor: int = 4,
    tabu_in_40: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exact second-order 1-in / 1-out tree closure swap per layer (ZERO `base_energy` crutch!).

    Exact algebra for quadratic downstream-reader hole error `L = ||e||^2`:
      - Adding dropped neuron `j` (`e -> e - delta_j`) reduces error by:
            Gain_add(j) = 2 * lin[j] - quad[j]
      - Popping kept neuron `i` (`e -> e + delta_i`) increases error by:
            Cost_pop(i) = quad[i] + 2 * lin[i]
      - Dead-end trivia leaves (`delta_i ~ 0` on reasoning readers) have `Cost_pop(i) ~ 0`.
      - Truly harmful small orange marbles have `Cost_pop(i) < 0`.
      - Load-bearing reasoning trunks AND huge kept rivals are protected by `+ quad[i] >> 0`!
      - Swap `(IN=j, OUT=i)` executes iff `Gain_add(j) > Cost_pop(i)` (strictly reduces hole error!).
    """
    km = np.asarray(keep_mask_40, dtype=bool).copy()
    L, E, C = km.shape
    new_km = km.copy()

    tot_swapped = 0
    tot_harmful_popped = 0
    tot_dead_active_popped = 0
    tot_silent_popped = 0
    tot_orphans_kept = 0
    tot_dead_kept = 0
    tot_kept = int(km.sum())
    per_layer_swapped: List[int] = []

    for l in range(L):
        kl = km[l]  # (E, C)
        ll = np.asarray(lin_40[l], dtype=np.float64)
        ql = np.maximum(np.asarray(quad_40[l], dtype=np.float64), 0.0)
        fl = np.clip(np.asarray(own_flip_40[l], dtype=np.float64), 0.0, 1.0)
        ac = np.asarray(active_cnt_40[l], dtype=np.int64)

        # Exact second-order Gain_add (for dropped) & Cost_pop (for kept)!
        gain_add = 2.0 * ll - ql
        cost_pop = ql + 2.0 * ll

        # Layer median positive quad scale for clean diagnostics & tiny unobserved tie-breaker
        q_kept_pos = ql[kl & (ql > 1e-18)]
        q_med = float(np.median(q_kept_pos)) if q_kept_pos.size > 0 else 1.0
        q_scale = max(q_med, 1e-12)

        # Diagnostics on current kept set before swapping
        kept_active = kl & (ac > 0)
        orphans_l = kept_active & (fl > 0.50) & (cost_pop < 0.25 * q_scale)
        dead_l = kept_active & (cost_pop <= 0.02 * q_scale)
        tot_orphans_kept += int(orphans_l.sum())
        tot_dead_kept += int(dead_l.sum())

        # Retention cost for KEPT neurons (lower = pop OFF first!):
        #   - Verified harmful (`cost_pop < 0`) pop FIRST!
        #   - Verified active dead-end leaves (`cost_pop ~ 0`) pop SECOND!
        #   - Never-observed (`ac == 0`) get tiny `0.02 * q_scale` tie-breaker so verified
        #     dead/harmful active neurons pop before silent ones, while real trunks (`cost_pop >= q_scale`) stay safe.
        ret = np.where(ac > 0, cost_pop, 0.02 * q_scale)

        # Promotion gain for DROPPED neurons (higher = pull IN first!):
        # Only dropped neurons with strictly positive exact `Gain_add > 0`!
        # Slight preference `(1 - 0.25 * own_flip)` for missing parents whose own gate is already healthy in M_k.
        prom = np.maximum(gain_add, 0.0) * (1.0 - 0.25 * fl)
        if tabu_in_40 is not None:
            prom = np.where(tabu_in_40[l], prom * 0.25, prom)

        n_kept_l = int(kl.sum())
        max_k = max(1, int(round(float(step_frac) * n_kept_l)))

        drop_flat = np.flatnonzero((~kl).reshape(-1) & (prom.reshape(-1) > 1e-12))
        if drop_flat.size == 0:
            per_layer_swapped.append(0)
            continue
        prom_flat = prom.reshape(-1)
        if drop_flat.size > max_k * 2:
            top_sub = np.argpartition(-prom_flat[drop_flat], kth=max_k * 2 - 1)[: max_k * 2]
            drop_cand = drop_flat[top_sub]
        else:
            drop_cand = drop_flat
        drop_cand = drop_cand[np.argsort(-prom_flat[drop_cand])]

        ex_counts = kl.sum(axis=1).astype(np.int64)
        kept_flat = np.flatnonzero(kl.reshape(-1))
        ret_flat = ret.reshape(-1)
        n_pull_kept = min(kept_flat.size, max(max_k * 4, 512))
        if kept_flat.size > n_pull_kept:
            low_sub = np.argpartition(ret_flat[kept_flat], kth=n_pull_kept - 1)[:n_pull_kept]
            kept_cand = kept_flat[low_sub]
        else:
            kept_cand = kept_flat
        kept_cand = kept_cand[np.argsort(ret_flat[kept_cand])]

        n_sw_l = 0
        ki_ptr = 0
        di_ptr = 0
        kl_new = kl.copy()
        ac_flat = ac.reshape(-1)
        cp_flat = cost_pop.reshape(-1)

        while n_sw_l < max_k and di_ptr < drop_cand.size and ki_ptr < kept_cand.size:
            d_idx = int(drop_cand[di_ptr])
            d_val = float(prom_flat[d_idx])
            if d_val <= 1e-12:
                break

            while ki_ptr < kept_cand.size:
                k_idx = int(kept_cand[ki_ptr])
                ke = k_idx // C
                de = d_idx // C
                if ex_counts[ke] > floor or ke == de:
                    break
                ki_ptr += 1
            if ki_ptr >= kept_cand.size:
                break

            k_idx = int(kept_cand[ki_ptr])
            k_cost = float(ret_flat[k_idx])

            # Exact net-gain gate: Gain_add(j) must strictly exceed Cost_pop(i)!
            if d_val <= k_cost:
                break

            ke, kc = divmod(k_idx, C)
            de, dc = divmod(d_idx, C)
            kl_new[ke, kc] = False
            kl_new[de, dc] = True
            ex_counts[ke] -= 1
            ex_counts[de] += 1

            if ac_flat[k_idx] == 0:
                tot_silent_popped += 1
            elif cp_flat[k_idx] < 0.0:
                tot_harmful_popped += 1
            else:
                tot_dead_active_popped += 1

            n_sw_l += 1
            di_ptr += 1
            ki_ptr += 1

        new_km[l] = kl_new
        tot_swapped += n_sw_l
        per_layer_swapped.append(n_sw_l)

    stats = dict(
        total_swapped=int(tot_swapped),
        swapped_pct=round(100.0 * tot_swapped / max(tot_kept, 1), 3),
        harmful_popped=int(tot_harmful_popped),
        dead_active_popped=int(tot_dead_active_popped),
        silent_popped=int(tot_silent_popped),
        orphans_pct=round(100.0 * tot_orphans_kept / max(tot_kept, 1), 2),
        dead_ends_pct=round(100.0 * tot_dead_kept / max(tot_kept, 1), 2),
        min_swapped_layer=int(min(per_layer_swapped)) if per_layer_swapped else 0,
        max_swapped_layer=int(max(per_layer_swapped)) if per_layer_swapped else 0,
    )
    return new_km, stats


def pop_leftover_stragglers_np(
    keep_mask_40: np.ndarray,
    lin_40: np.ndarray,
    quad_40: np.ndarray,
    own_flip_40: np.ndarray,
    active_cnt_40: np.ndarray,
    *,
    floor: int = 4,
    max_trim_frac: float = 0.25,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """After convergence, audit true connected-tree size and pop ONLY truly dead/harmful stragglers.

    Using exact second-order `Cost_pop(i) = quad[i] + 2 * lin[i]`:
      - True straggler = active neuron whose `Cost_pop(i) <= 0.01 * median_quad` (literally costs
        <= 1% of a typical tree gear to remove, or actively negative!) OR chronically orphaned
        (`ac >= 2`, `own_flip > 0.50`) with tiny `Cost_pop(i) < 0.05 * median_quad`.
    Never violates `floor` kept neurons per expert, and caps per-layer trim at `max_trim_frac`.
    """
    km = np.asarray(keep_mask_40, dtype=bool).copy()
    L, E, C = km.shape
    trimmed = km.copy()

    tot_kept_before = int(km.sum())
    tot_blue = 0
    tot_stragglers_raw = 0
    tot_trimmed = 0
    tot_silent = 0
    band_stats: Dict[str, Dict[str, float]] = {}
    layer_trim_pcts: List[float] = []

    for l in range(L):
        kl = km[l]
        ll = np.asarray(lin_40[l], dtype=np.float64)
        ql = np.maximum(np.asarray(quad_40[l], dtype=np.float64), 0.0)
        fl = np.clip(np.asarray(own_flip_40[l], dtype=np.float64), 0.0, 1.0)
        ac = np.asarray(active_cnt_40[l], dtype=np.int64)

        cost_pop = ql + 2.0 * ll
        q_pos = ql[kl & (ql > 1e-18)]
        q_med = float(np.median(q_pos)) if q_pos.size > 0 else 1.0
        q_scale = max(q_med, 1e-12)

        active_k = kl & (ac > 0)
        silent_k = kl & (ac == 0)
        strag_k = active_k & (
            (cost_pop <= 0.01 * q_scale)
            | ((ac >= 2) & (fl > 0.50) & (cost_pop < 0.05 * q_scale))
        )
        blue_k = active_k & (~strag_k)

        tot_blue += int(blue_k.sum())
        tot_silent += int(silent_k.sum())
        tot_stragglers_raw += int(strag_k.sum())

        n_kept_l = int(kl.sum())
        max_trim_l = int(round(float(max_trim_frac) * n_kept_l))
        cand_flat = np.flatnonzero(strag_k.reshape(-1))
        cp_flat = cost_pop.reshape(-1)
        cand_flat = cand_flat[np.argsort(cp_flat[cand_flat])]

        ex_counts = kl.sum(axis=1).astype(np.int64)
        kl_t = kl.copy()
        n_tr_l = 0
        for idx in cand_flat:
            if n_tr_l >= max_trim_l:
                break
            e_i, c_i = divmod(int(idx), C)
            if ex_counts[e_i] <= floor:
                continue
            kl_t[e_i, c_i] = False
            ex_counts[e_i] -= 1
            n_tr_l += 1

        trimmed[l] = kl_t
        tot_trimmed += n_tr_l
        layer_trim_pcts.append(100.0 * n_tr_l / max(n_kept_l, 1))

    for b0 in range(0, L, max(1, L // 5)):
        b1 = min(L, b0 + max(1, L // 5))
        band_stats[f"L{b0:02d}-{b1-1:02d}"] = dict(
            trimmed_pct=round(float(np.mean(layer_trim_pcts[b0:b1])), 2),
        )

    tot_kept_after = int(trimmed.sum())
    pct_of_35b_after = 100.0 * tot_kept_after / float(L * E * C)
    report = dict(
        kept_before=tot_kept_before,
        kept_after=tot_kept_after,
        trimmed_neurons=tot_trimmed,
        trimmed_of_kept_pct=round(100.0 * tot_trimmed / max(tot_kept_before, 1), 2),
        connected_blue_pct=round(100.0 * tot_blue / max(tot_kept_before, 1), 2),
        raw_stragglers_pct=round(100.0 * tot_stragglers_raw / max(tot_kept_before, 1), 2),
        silent_on_shake_pct=round(100.0 * tot_silent / max(tot_kept_before, 1), 2),
        kept_of_35b_pct=round(pct_of_35b_after, 2),
        band_trim_pct=band_stats,
    )
    return trimmed, report


# =============================================================================
# 2. Assistant-Only Token Masking (0% Prompt / Chat-Header Boilerplate!)
# =============================================================================

def build_assistant_only_mask_np(
    ids_np: np.ndarray,
    tok: Any,
    *,
    fallback_skip_prefix: int = 64,
) -> np.ndarray:
    """Return `(B, T)` bool mask selecting ONLY genuine assistant turn tokens.

    Explicitly masks out:
      - pos=0 attention sink
      - system/user/tool prompt turns
      - `<|im_start|>`, `<|im_end|>`, role headers (`assistant\\n`), and padding
    Explicitly KEEPS:
      - `<think>`, `</think>`, tool-call invocations, reasoning steps, and final answers!
    """
    B, T = ids_np.shape
    mask = np.zeros((B, T), dtype=bool)
    try:
        im_start = int(tok.control_id("<|im_start|>"))
        im_end = int(tok.control_id("<|im_end|>"))
    except Exception:
        im_start = -1
        im_end = -1
    pad_id = int(getattr(tok, "pad_token_id", None) or 0)
    special_drop = {x for x in (im_start, im_end, pad_id) if x >= 0}

    for b in range(B):
        row = ids_np[b]
        if im_start >= 0 and np.any(row == im_start):
            in_asst = False
            t = 0
            while t < T:
                tid = int(row[t])
                if tid == im_start:
                    # Inspect next 1..3 tokens for role header ("assistant\n")
                    hdr_end = min(T, t + 4)
                    hdr_txt = ""
                    try:
                        hdr_txt = tok.decode(row[t + 1 : hdr_end].tolist())
                    except Exception:
                        hdr_txt = ""
                    if hdr_txt.lstrip().startswith("assistant"):
                        # Advance past role word + newline token(s)
                        in_asst = True
                        step = t + 1
                        while step < min(T, t + 5):
                            piece = ""
                            try:
                                piece = tok.decode([int(row[step])])
                            except Exception:
                                piece = ""
                            step += 1
                            if "\n" in piece:
                                break
                        t = step
                        continue
                    else:
                        in_asst = False
                        t += 1
                        continue
                if tid == im_end:
                    in_asst = False
                    t += 1
                    continue
                if in_asst and t > 0 and tid not in special_drop:
                    mask[b, t] = True
                t += 1
        else:
            # Raw non-chat trace fallback: skip early prompt prefix + padding
            s0 = min(T, max(1, int(fallback_skip_prefix)))
            for t in range(s0, T):
                if int(row[t]) not in special_drop:
                    mask[b, t] = True
    return mask


def _load_shake_and_heldout_batches(
    e: Any,
    vault_dir: Path,
    rec_transcripts_p: Path,
    *,
    target_shake_tokens: int = 3600,
    target_heldout_tokens: int = 768,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Build balanced Assistant-Only Shake Bank (50% deep vault + 50% recovery) & Disjoint Held-Out Audit."""
    from nt_help_menu_harness import ALL_TOOL_DECLS
    from nt_routing_bakeoff import _load_balanced_buckets

    pad_id = int(getattr(e.tok, "pad_token_id", None) or 0)
    half_shake = target_shake_tokens // 2
    half_ho = target_heldout_tokens // 2

    # --- A. Zero-Overlap Recovery Traces (`harvest_transcripts.json`) ---
    rec_shake_seqs: List[Tuple[List[int], List[bool]]] = []
    rec_ho_seqs: List[Tuple[List[int], List[bool]]] = []
    if rec_transcripts_p.exists():
        items = json.loads(rec_transcripts_p.read_text(encoding="utf-8"))
        # Strictly split: first ~78% for shake, last ~22% strictly held-out!
        n_split = max(1, int(round(0.78 * len(items))))
        for idx_it, it in enumerate(items):
            msgs = it.get("msgs") or []
            if not msgs:
                continue
            full_ids = e.tok.encode_chat(msgs, tools=ALL_TOOL_DECLS, add_generation_prompt=False, preserve_thinking=True)
            if len(full_ids) > 768:
                full_ids = full_ids[-768:]
            arr = np.asarray([full_ids], dtype=np.int32)
            am = build_assistant_only_mask_np(arr, e.tok)[0]
            if int(am.sum()) < 16:
                continue
            if idx_it < n_split:
                rec_shake_seqs.append((full_ids, am.tolist()))
            else:
                rec_ho_seqs.append((full_ids, am.tolist()))

    # --- B. Deep Assistant Reasoning Traces from `vault_69babafcc456` (`valid_A`) ---
    meta = json.loads((vault_dir / "meta.json").read_text(encoding="utf-8"))
    raw_spec = str(meta["corpus_spec"])
    marker = "research/qwen4_35b_lab/decomposition/"
    parts = []
    for raw in (p.strip() for p in raw_spec.split(",") if p.strip()):
        p = Path(raw)
        if not p.exists() and marker in raw:
            cand = DECOMP_DIR / raw.split(marker, 1)[1]
            if cand.exists():
                p = cand
        if not p.exists() and "/out/" in raw:
            cand2 = DECOMP_DIR / ("out/" + raw.split("/out/", 1)[1])
            if cand2.exists():
                p = cand2
        parts.append(str(p))

    bks = _load_balanced_buckets(
        ",".join(parts),
        max_seq_len=int(meta["max_seq_len"]),
        batch_size=16,
        max_traces=int(meta["max_traces"]),
        dedup_prefixes=bool(meta["dedup_prefixes"]),
    )

    vault_shake_seqs: List[Tuple[List[int], List[bool]]] = []
    vault_ho_seqs: List[Tuple[List[int], List[bool]]] = []
    v_shake_tok = 0
    v_ho_tok = 0
    order = list(range(len(bks)))
    stride = max(1, len(order) // 6)
    ordered_idx = order[::stride] + [i for i in order if i not in order[::stride]]
    for bi in ordered_idx:
        bk = bks[bi]
        ids_np = np.asarray(bk["ids_np"], dtype=np.int32)
        B_bk, T_bk = ids_np.shape
        va_rows = sorted({int(p) // T_bk for p in np.asarray(bk["valid_A"], dtype=np.int32)})
        if not va_rows:
            continue
        ids_a = ids_np[va_rows]
        am_a = build_assistant_only_mask_np(ids_a, e.tok, fallback_skip_prefix=64)
        for ri in range(len(va_rows)):
            cnt = int(am_a[ri].sum())
            if cnt < 24:
                continue
            seq_l = ids_a[ri].tolist()
            m_l = am_a[ri].tolist()
            # Reserve every 5th sequence strictly for held-out audit!
            if (len(vault_shake_seqs) + len(vault_ho_seqs)) % 5 == 4 and v_ho_tok < half_ho:
                vault_ho_seqs.append((seq_l, m_l))
                v_ho_tok += cnt
            elif v_shake_tok < half_shake:
                vault_shake_seqs.append((seq_l, m_l))
                v_shake_tok += cnt
            if v_shake_tok >= half_shake and v_ho_tok >= half_ho:
                break
        if v_shake_tok >= half_shake and v_ho_tok >= half_ho:
            break

    # Pack sequences into clean mini-batches (B<=2) so GPU peak stays small
    def _pack_batches(
        seq_list: List[Tuple[List[int], List[bool]]],
        max_toks: int,
        bs: int = 2,
    ) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], int]:
        kept_seqs = []
        tot = 0
        for s, m in seq_list:
            c = int(sum(m))
            if c <= 0:
                continue
            kept_seqs.append((s, m))
            tot += c
            if tot >= max_toks:
                break
        # Sort by length to minimize padding waste
        kept_seqs.sort(key=lambda x: len(x[0]))
        batches_out: List[Tuple[np.ndarray, np.ndarray]] = []
        for i0 in range(0, len(kept_seqs), bs):
            sub = kept_seqs[i0 : i0 + bs]
            T_m = max(len(x[0]) for x in sub)
            arr = np.full((len(sub), T_m), pad_id, dtype=np.int32)
            msk = np.zeros((len(sub), T_m), dtype=bool)
            for j, (s, m) in enumerate(sub):
                arr[j, : len(s)] = s
                msk[j, : len(m)] = m
            batches_out.append((arr, msk))
        return batches_out, tot

    # Balance shake bank: 50% recovery + 50% deep vault assistant tokens
    rec_shake_b, n_rec_sh = _pack_batches(rec_shake_seqs, max_toks=half_shake, bs=2)
    vlt_shake_b, n_vlt_sh = _pack_batches(vault_shake_seqs, max_toks=max(half_shake, target_shake_tokens - n_rec_sh), bs=2)
    shake_batches = rec_shake_b + vlt_shake_b

    rec_ho_b, n_rec_ho = _pack_batches(rec_ho_seqs, max_toks=half_ho, bs=2)
    vlt_ho_b, n_vlt_ho = _pack_batches(vault_ho_seqs, max_toks=max(half_ho, target_heldout_tokens - n_rec_ho), bs=2)
    ho_batches = rec_ho_b + vlt_ho_b

    # Decode quick snippet check to verify ZERO chat-header boilerplate leakage!
    samples = []
    for arr, msk in (shake_batches[:1] + ho_batches[:1]):
        flat_ids = arr.reshape(-1)[msk.reshape(-1)][:24].tolist()
        try:
            samples.append(e.tok.decode(flat_ids).replace("\n", "\\n")[:100])
        except Exception:
            samples.append(str(flat_ids[:8]))

    info = dict(
        shake_batches=len(shake_batches),
        shake_tokens_total=int(n_rec_sh + n_vlt_sh),
        shake_tokens_recovery=int(n_rec_sh),
        shake_tokens_vault=int(n_vlt_sh),
        heldout_batches=len(ho_batches),
        heldout_tokens_total=int(n_rec_ho + n_vlt_ho),
        heldout_tokens_recovery=int(n_rec_ho),
        heldout_tokens_vault=int(n_vlt_ho),
        sample_decoded=samples,
    )
    return shake_batches, ho_batches, info


# =============================================================================
# 3. Built-In 5s Live 35B Router Knockout Trust Gate (Held-Out Text!)
# =============================================================================

def _verify_router_knockouts_35b_mlx(
    e: Any,
    parent_mlps: List[Any],
    candidates: List[Dict[str, Any]],
    *,
    min_sign_acc: float = 0.85,
) -> Dict[str, Any]:
    """Live single-neuron knockouts in frozen 35B verifying MLP -> Router steering on held-out text!"""
    from nt_fast_engine import _router_topk

    t0 = time.monotonic()
    net = e.model.model
    seqs = [e.tok.encode_chat([{"role": "user", "content": p}]) for p in VERIFY_HELDOUT_PROMPTS]
    T = max(len(s) for s in seqs)
    pad = int(getattr(e.tok, "pad_token_id", None) or 0)
    ids_np = np.full((len(seqs), T), pad, dtype=np.int32)
    valid_m = np.zeros((len(seqs), T), dtype=bool)
    for i, s in enumerate(seqs):
        ids_np[i, : len(s)] = s
        valid_m[i, 1 : len(s)] = True
    B = len(seqs)
    z_ids = mx.array(ids_np, dtype=mx.int32)
    pos_ids = mx.broadcast_to(mx.arange(T)[None, None, :], (3, B, T))
    valid_flat = valid_m.reshape(-1)

    max_r = max(c["lr"] for c in candidates)
    needed_lp = sorted({c["lp"] for c in candidates})
    parent_ex_by_l: Dict[int, List[int]] = {}
    router_by_l: Dict[int, List[int]] = {}
    for c in candidates:
        parent_ex_by_l.setdefault(c["lp"], [])
        if c["ep"] not in parent_ex_by_l[c["lp"]]:
            parent_ex_by_l[c["lp"]].append(c["ep"])
        router_by_l.setdefault(c["lr"], [])
        if c["er"] not in router_by_l[c["lr"]]:
            router_by_l[c["lr"]].append(c["er"])

    h = mx.tile(net.embed_tokens(z_ids), (1, 1, 4))
    mx.eval(h)
    h_before: Dict[int, Any] = {}
    base_parent_act: Dict[Tuple[int, int], np.ndarray] = {}
    base_parent_active: Dict[Tuple[int, int], np.ndarray] = {}
    base_router_z: Dict[Tuple[int, int], np.ndarray] = {}

    for l in range(max_r + 1):
        if l in needed_lp:
            h_before[l] = h
        b = net.layers[l]
        hc = h
        if "ple" in b:
            b.ple.ple_embedding.schedule_host_inputs(z_ids, None)
            hc = hc + b.ple(hc, z_ids, None, None if b.is_linear else "causal")
        a_in, ha, ia = b.attn_hyper_connection(hc)
        att = b.linear_attn if b.is_linear else b.self_attn
        a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_ids)
        x, hx, mi = b.mlp_hyper_connection(ha, write=(a_out, ia))
        x_f = x.reshape(-1, D_MODEL)

        if l in parent_ex_by_l:
            idx, prob = _router_topk(b.mlp.gate(x_f), b.mlp.norm_topk_prob)
            mx.eval(idx, prob)
            idx_np = np.asarray(idx, dtype=np.int32)
            prob_np = np.asarray(prob, dtype=np.float32)
            sw = b.mlp.switch_mlp
            for ep in parent_ex_by_l[l]:
                e_mx = mx.array([ep], dtype=mx.int32)
                gw = mx.dequantize(sw.gate_proj.weight[e_mx], sw.gate_proj.scales[e_mx], sw.gate_proj.biases[e_mx], group_size=sw.gate_proj.group_size, bits=sw.gate_proj.bits, mode=sw.gate_proj.mode)[0].astype(mx.float32)
                uw = mx.dequantize(sw.up_proj.weight[e_mx], sw.up_proj.scales[e_mx], sw.up_proj.biases[e_mx], group_size=sw.up_proj.group_size, bits=sw.up_proj.bits, mode=sw.up_proj.mode)[0].astype(mx.float32)
                gv = x_f.astype(mx.float32) @ gw.T
                uv = x_f.astype(mx.float32) @ uw.T
                mx.eval(gv, uv)
                gv_np, uv_np = np.asarray(gv, dtype=np.float32), np.asarray(uv, dtype=np.float32)
                rw = np.where(idx_np == ep, prob_np, 0.0).sum(axis=1)
                a_np = (gv_np * (1.0 / (1.0 + np.exp(-np.clip(gv_np, -40.0, 40.0)))) * uv_np) * rw[:, None]
                base_parent_act[(l, ep)] = a_np
                base_parent_active[(l, ep)] = (rw > 0.0) & valid_flat

        if l in router_by_l:
            rz = b.mlp.gate(x_f).astype(mx.float32)
            rz_c = rz - mx.mean(rz, axis=-1, keepdims=True)
            mx.eval(rz_c)
            rz_np = np.asarray(rz_c, dtype=np.float32)
            for er in router_by_l[l]:
                base_router_z[(l, er)] = rz_np[:, er]

        y_mlp = b.mlp(x)
        h = hx + (y_mlp[..., None, :] * mi[..., None]).reshape(hx.shape)
        mx.eval(h)

    def _replay_router_ko(lp: int, ep: int, jp: int, lr: int, er: int) -> np.ndarray:
        sw_p = net.layers[lp].mlp.switch_mlp
        e_mx = mx.array([ep], dtype=mx.int32)
        g_row = mx.dequantize(sw_p.gate_proj.weight[e_mx], sw_p.gate_proj.scales[e_mx], sw_p.gate_proj.biases[e_mx], group_size=sw_p.gate_proj.group_size, bits=sw_p.gate_proj.bits, mode=sw_p.gate_proj.mode)[0, jp].astype(mx.float32)
        u_row = mx.dequantize(sw_p.up_proj.weight[e_mx], sw_p.up_proj.scales[e_mx], sw_p.up_proj.biases[e_mx], group_size=sw_p.up_proj.group_size, bits=sw_p.up_proj.bits, mode=sw_p.up_proj.mode)[0, jp].astype(mx.float32)
        d_col = mx.dequantize(sw_p.down_proj.weight[e_mx], sw_p.down_proj.scales[e_mx], sw_p.down_proj.biases[e_mx], group_size=sw_p.down_proj.group_size, bits=sw_p.down_proj.bits, mode=sw_p.down_proj.mode)[0, :, jp].astype(mx.float32)

        hk = h_before[lp]
        for l in range(lp, lr + 1):
            b = net.layers[l]
            hc = hk
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z_ids, None)
                hc = hc + b.ple(hc, z_ids, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(hc)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_ids)
            x, hx, mi = b.mlp_hyper_connection(ha, write=(a_out, ia))
            if l == lr:
                rz_all = b.mlp.gate(x.reshape(-1, D_MODEL)).astype(mx.float32)
                rz = rz_all[:, er] - mx.mean(rz_all, axis=-1)
                mx.eval(rz)
                return np.asarray(rz, dtype=np.float32)
            y_mlp = b.mlp(x)
            if l == lp:
                x_f = x.reshape(-1, D_MODEL).astype(mx.float32)
                idx, prob = _router_topk(b.mlp.gate(x_f), b.mlp.norm_topk_prob)
                rw = mx.sum(mx.where(idx == ep, prob, 0.0), axis=-1)
                gp = x_f @ g_row
                up = x_f @ u_row
                ap = (gp * mx.sigmoid(gp) * up) * rw
                y_mlp = y_mlp - (ap[:, None] * d_col[None, :]).reshape(y_mlp.shape).astype(y_mlp.dtype)
            hk = hx + (y_mlp[..., None, :] * mi[..., None]).reshape(hx.shape)
            mx.eval(hk)
        raise RuntimeError("Unreachable")

    ok = n_tot = ctrl_wins = 0
    rows = []
    for c in candidates:
        lp, ep, jp, lr, er = c["lp"], c["ep"], c["jp"], c["lr"], c["er"]
        kind = c["kind"]  # "boost" | "suppress"
        pole_sign = float(c.get("pole_sign", 1.0))
        a_mat = base_parent_act[(lp, ep)]
        act_m = base_parent_active[(lp, ep)]
        a_j = a_mat[:, jp]
        tok_m = act_m & ((a_j * pole_sign) > 1e-4)
        if int(tok_m.sum()) == 0:
            continue
        e_rms = np.sqrt(np.mean(a_mat[act_m] ** 2, axis=0) + 1e-12)
        diffs = np.abs(e_rms - float(e_rms[jp]))
        diffs[jp] = np.inf
        j_rand = int(np.argmin(diffs))

        zb = base_router_z[(lr, er)]
        z_ko = _replay_router_ko(lp, ep, jp, lr, er)
        z_rd = _replay_router_ko(lp, ep, j_rand, lr, er)
        wt = np.abs(a_j[tok_m])
        wt = wt / max(float(wt.sum()), 1e-12)
        d_pred = float(np.sum((z_ko[tok_m] - zb[tok_m]) * wt))
        d_ctrl = float(np.sum((z_rd[tok_m] - zb[tok_m]) * wt))

        if kind == "boost":
            sign_ok = d_pred < 0.0
            ctrl_ok = d_pred < d_ctrl
        else:
            sign_ok = d_pred > 0.0
            ctrl_ok = d_pred > d_ctrl
        n_tot += 1
        ok += int(sign_ok)
        ctrl_wins += int(ctrl_ok)
        rows.append(
            dict(
                kind=kind,
                src=f"L{lp:02d}.E{ep}.N{jp}",
                dst=f"L{lr:02d}.Router.E{er}",
                skip=int(lr - lp),
                n_toks=int(tok_m.sum()),
                delta=round(d_pred, 5),
                ctrl_delta=round(d_ctrl, 5),
                sign_ok=bool(sign_ok),
                ctrl_win=bool(ctrl_ok),
            )
        )

    sign_acc = ok / max(n_tot, 1)
    ctrl_acc = ctrl_wins / max(n_tot, 1)
    by_skip: Dict[str, str] = {}
    skip1_ok = skip1_n = 0
    for sk in sorted({r["skip"] for r in rows}):
        sub_r = [r for r in rows if r["skip"] == sk]
        ok_sk = sum(int(r["sign_ok"]) for r in sub_r)
        by_skip[f"skip={sk}"] = f"{ok_sk}/{len(sub_r)}"
        if sk == 1:
            skip1_ok, skip1_n = ok_sk, len(sub_r)
    skip1_acc = skip1_ok / max(skip1_n, 1)
    # Pass requires exact direct causal accuracy (`skip=1 >= 85%`) AND overall sign/ctrl accuracy >= `min_sign_acc` (`80%`)!
    passed = (n_tot >= 6) and (skip1_acc >= 0.85) and (sign_acc >= min_sign_acc) and (ctrl_acc >= min_sign_acc)
    return dict(
        passed=bool(passed),
        min_sign_acc=min_sign_acc,
        total_sign_wins=f"{ok}/{n_tot}",
        sign_acc=round(sign_acc, 4),
        skip1_acc=round(skip1_acc, 4),
        ctrl_wins=f"{ctrl_wins}/{n_tot}",
        ctrl_acc=round(ctrl_acc, 4),
        by_skip=by_skip,
        verify_s=round(time.monotonic() - t0, 2),
        rows=rows,
    )


# =============================================================================
# 4. 3-Second Live Cascaded Held-Out Audit (Real Attention + DeltaNet + Norms!)
# =============================================================================

def _capture_heldout_35b_ref_mlx(
    e: Any,
    ho_batches: List[Tuple[np.ndarray, np.ndarray]],
) -> List[Dict[str, Any]]:
    """Run frozen 35B ONCE on disjoint Held-Out Assistant Batch to cache exact ground truth."""
    from nt_fast_engine import _router_topk

    net = e.model.model
    refs: List[Dict[str, Any]] = []
    for ids_np, am_np in ho_batches:
        B, T = ids_np.shape
        z_ids = mx.array(ids_np, dtype=mx.int32)
        pos_ids = mx.broadcast_to(mx.arange(T)[None, None, :], (3, B, T))
        ns_idx = mx.array(np.flatnonzero(am_np.reshape(-1)).astype(np.int32))
        N_ns = int(ns_idx.size)

        h = mx.tile(net.embed_tokens(z_ids), (1, 1, 4))
        mx.eval(h)
        gf_ref: List[np.ndarray] = []
        uf_ref: List[np.ndarray] = []
        idx_ref: List[np.ndarray] = []

        for l in range(N_LAYERS):
            b = net.layers[l]
            hc = h
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z_ids, None)
                hc = hc + b.ple(hc, z_ids, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(hc)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_ids)
            x, hx, mi = b.mlp_hyper_connection(ha, write=(a_out, ia))
            x_flat = x.reshape(-1, D_MODEL)
            x_ns = x_flat[ns_idx].astype(mx.bfloat16)

            idx_all, _ = _router_topk(b.mlp.gate(x_flat), b.mlp.norm_topk_prob)
            idx_ns = idx_all[ns_idx].astype(mx.uint32)
            sw = b.mlp.switch_mlp
            g_m, u_m = sw.gate_proj, sw.up_proj
            g_f = dict(bits=int(g_m.bits), group_size=int(g_m.group_size), mode=str(g_m.mode))
            u_f = dict(bits=int(u_m.bits), group_size=int(u_m.group_size), mode=str(u_m.mode))

            r_ns = idx_ns.reshape(-1)
            t_ns = mx.arange(r_ns.size, dtype=mx.uint32) // 8
            o_ns = mx.argsort(r_ns)
            se, st = r_ns[o_ns], t_ns[o_ns]
            inv_o = mx.argsort(o_ns)
            x3 = x_ns.reshape(-1, 1, D_MODEL)
            gf_s = mx.gather_qmm(x3, g_m.weight, g_m.scales, g_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **g_f).squeeze(-2)
            uf_s = mx.gather_qmm(x3, u_m.weight, u_m.scales, u_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **u_f).squeeze(-2)
            gf = gf_s[inv_o].reshape(N_ns, 8, N_CHANNELS).astype(mx.float16)
            uf = uf_s[inv_o].reshape(N_ns, 8, N_CHANNELS).astype(mx.float16)

            y_mlp = b.mlp(x)
            h = hx + (y_mlp[..., None, :] * mi[..., None]).reshape(hx.shape)
            mx.eval(h, gf, uf, idx_ns)
            gf_ref.append(np.asarray(gf, dtype=np.float16))
            uf_ref.append(np.asarray(uf, dtype=np.float16))
            idx_ref.append(np.asarray(idx_ns, dtype=np.uint16))

        h_fin = h.reshape(-1, 4, D_MODEL)[ns_idx].astype(mx.float32)
        mx.eval(h_fin)
        refs.append(
            dict(
                ids_np=ids_np,
                am_np=am_np,
                gf_ref=gf_ref,
                uf_ref=uf_ref,
                idx_ref=idx_ref,
                h_fin_ref=np.asarray(h_fin, dtype=np.float32),
            )
        )
    maybe_clear_cache()
    return refs


def _live_cascaded_audit_mlx(
    e: Any,
    ho_refs: List[Dict[str, Any]],
    keep_mask_40: np.ndarray,
) -> Dict[str, float]:
    """~3s TRUE live masked forward pass through ALL 40 layers (real Attention + DeltaNet + Norms + Routers!).

    Zeroes out dropped neurons live at every layer (without mutating `e.model`) and measures
    true end-to-end cascaded tree closure against cached 35B ground truth on disjoint held-out text.
    """
    from nt_fast_engine import _router_topk

    t0 = time.monotonic()
    net = e.model.model
    tot_valid = 0.0
    tot_match = 0.0
    l24_valid = 0.0
    l24_match = 0.0
    tot_route_hits = 0
    tot_route_cnt = 0
    fin_diff_sq = 0.0
    fin_ref_sq = 0.0

    for ref in ho_refs:
        ids_np = ref["ids_np"]
        am_np = ref["am_np"]
        B, T = ids_np.shape
        z_ids = mx.array(ids_np, dtype=mx.int32)
        pos_ids = mx.broadcast_to(mx.arange(T)[None, None, :], (3, B, T))
        ns_idx = mx.array(np.flatnonzero(am_np.reshape(-1)).astype(np.int32))
        N_ns = int(ns_idx.size)

        h = mx.tile(net.embed_tokens(z_ids), (1, 1, 4))
        mx.eval(h)

        for l in range(N_LAYERS):
            b = net.layers[l]
            hc = h
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z_ids, None)
                hc = hc + b.ple(hc, z_ids, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(hc)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_ids)
            x, hx, mi = b.mlp_hyper_connection(ha, write=(a_out, ia))
            x_flat = x.reshape(-1, D_MODEL)

            # Live router on masked residual stream
            idx_all, prob_all = _router_topk(b.mlp.gate(x_flat), b.mlp.norm_topk_prob)
            sw = b.mlp.switch_mlp
            g_m, u_m, d_m = sw.gate_proj, sw.up_proj, sw.down_proj
            g_f = dict(bits=int(g_m.bits), group_size=int(g_m.group_size), mode=str(g_m.mode))
            u_f = dict(bits=int(u_m.bits), group_size=int(u_m.group_size), mode=str(u_m.mode))
            d_f = dict(bits=int(d_m.bits), group_size=int(d_m.group_size), mode=str(d_m.mode))

            # Evaluate routed MLP with ONLY keep_mask_40[l] active (live!)
            r_all = idx_all.reshape(-1).astype(mx.uint32)
            t_all = mx.arange(r_all.size, dtype=mx.uint32) // 8
            o_all = mx.argsort(r_all)
            se_a, st_a = r_all[o_all], t_all[o_all]
            inv_a = mx.argsort(o_all)
            xa3 = x_flat.reshape(-1, 1, D_MODEL).astype(mx.bfloat16)

            ga_s = mx.gather_qmm(xa3, g_m.weight, g_m.scales, g_m.biases, lhs_indices=st_a, rhs_indices=se_a, transpose=True, sorted_indices=True, **g_f).squeeze(-2).astype(mx.float32)
            ua_s = mx.gather_qmm(xa3, u_m.weight, u_m.scales, u_m.biases, lhs_indices=st_a, rhs_indices=se_a, transpose=True, sorted_indices=True, **u_f).squeeze(-2).astype(mx.float32)

            km_l = mx.array(keep_mask_40[l].astype(np.float32))
            aa_s = (ga_s * mx.sigmoid(ga_s) * ua_s) * km_l[se_a]
            yk_s = mx.gather_qmm(
                aa_s.astype(mx.bfloat16)[:, None, :],
                d_m.weight, d_m.scales, d_m.biases,
                rhs_indices=se_a, transpose=True, sorted_indices=True, **d_f,
            ).squeeze(-2).astype(mx.float32)
            y_routed = mx.sum(yk_s[inv_a].reshape(B, T, 8, D_MODEL) * prob_all.reshape(B, T, 8, 1).astype(mx.float32), axis=2)

            # Add frozen shared_expert (100% untouched in 6B core!)
            y_shared = (b.mlp.shared_expert(x) * b.mlp._shared_expert_scale(x)).astype(mx.float32)
            y_mlp = (y_routed + y_shared).astype(hx.dtype)
            h = hx + (y_mlp[..., None, :] * mi[..., None]).reshape(hx.shape)

            # Audit live gate agreement on the 35B-routed experts at assistant tokens (fair apples-to-apples!)
            idx_ref_l = mx.array(ref["idx_ref"][l].astype(np.uint32))  # (N_ns, 8)
            gf_ref_l = mx.array(ref["gf_ref"][l].astype(np.float32))
            uf_ref_l = mx.array(ref["uf_ref"][l].astype(np.float32))
            x_ns3 = x_flat[ns_idx].astype(mx.bfloat16).reshape(-1, 1, D_MODEL)
            rr = idx_ref_l.reshape(-1)
            tr = mx.arange(rr.size, dtype=mx.uint32) // 8
            orr = mx.argsort(rr)
            ser, str_ = rr[orr], tr[orr]
            invr = mx.argsort(orr)
            gl_s = mx.gather_qmm(x_ns3, g_m.weight, g_m.scales, g_m.biases, lhs_indices=str_, rhs_indices=ser, transpose=True, sorted_indices=True, **g_f).squeeze(-2).astype(mx.float32)
            gl = gl_s[invr].reshape(N_ns, 8, N_CHANNELS)

            km_tok = km_l[idx_ref_l]
            valid_q = (1.0 - ((gf_ref_l < 0.0) & (uf_ref_l < 0.0)).astype(mx.float32)) * km_tok
            same_sign = (((gf_ref_l > 0.0) & (gl > 0.0)) | ((gf_ref_l <= 0.0) & (gl <= 0.0))).astype(mx.float32) * valid_q

            v_sum = mx.sum(valid_q)
            m_sum = mx.sum(same_sign)
            idx_live_ns = idx_all[ns_idx].astype(mx.uint16)
            mx.eval(h, v_sum, m_sum, idx_live_ns)

            vs = float(v_sum.item())
            ms = float(m_sum.item())
            tot_valid += vs
            tot_match += ms
            if 24 <= l < 32:
                l24_valid += vs
                l24_match += ms

            il_np = np.asarray(idx_live_ns, dtype=np.int32)
            ir_np = ref["idx_ref"][l].astype(np.int32)
            for ti in range(N_ns):
                tot_route_hits += len(set(il_np[ti].tolist()) & set(ir_np[ti].tolist()))
            tot_route_cnt += N_ns * 8

        h_fin_live = np.asarray(h.reshape(-1, 4, D_MODEL)[ns_idx].astype(mx.float32), dtype=np.float64)
        h_fin_ref = ref["h_fin_ref"].astype(np.float64)
        fin_diff_sq += float(np.sum((h_fin_live - h_fin_ref) ** 2))
        fin_ref_sq += float(np.sum(h_fin_ref ** 2))

    maybe_clear_cache()
    closure_pct = 100.0 * tot_match / max(tot_valid, 1.0)
    l24_pct = 100.0 * l24_match / max(l24_valid, 1.0)
    route_pct = 100.0 * tot_route_hits / max(tot_route_cnt, 1)
    rel_err = float(np.sqrt(fin_diff_sq / max(fin_ref_sq, 1e-12)))
    return dict(
        live_gate_closure_pct=round(closure_pct, 3),
        live_l24_31_closure_pct=round(l24_pct, 3),
        live_router_top8_pct=round(route_pct, 2),
        live_final_rel_err=round(rel_err, 5),
        audit_s=round(time.monotonic() - t0, 2),
    )


# =============================================================================
# 5. Fast One-Pass Snapshot + Iterative Hole-Filling Closure on Mac Studio
# =============================================================================

def _capture_teacher_snapshot_40l_mlx(
    e: Any,
    parent_mlps: List[Any],
    shake_batches: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float]:
    """Run frozen 35B ONCE over Shake Bank, storing compact assistant-only per-layer CPU arrays."""
    from nt_fast_engine import _router_topk
    from rung_capture import mix_gain

    t0 = time.monotonic()
    net = e.model.model

    # Accumulate concatenated assistant-only arrays across batches per layer!
    x_list: List[List[np.ndarray]] = [[] for _ in range(N_LAYERS)]
    yf_list: List[List[np.ndarray]] = [[] for _ in range(N_LAYERS)]
    mi_list: List[List[np.ndarray]] = [[] for _ in range(N_LAYERS)]
    mg_list: List[List[np.ndarray]] = [[] for _ in range(N_LAYERS)]
    i8_list: List[List[np.ndarray]] = [[] for _ in range(N_LAYERS)]
    w8_list: List[List[np.ndarray]] = [[] for _ in range(N_LAYERS)]
    gf_list: List[List[np.ndarray]] = [[] for _ in range(N_LAYERS)]
    uf_list: List[List[np.ndarray]] = [[] for _ in range(N_LAYERS)]
    zr_list: List[List[np.ndarray]] = [[] for _ in range(N_LAYERS)]
    h_fin_list: List[np.ndarray] = []
    cons_errs: List[float] = []

    for bi, (ids_np, am_np) in enumerate(shake_batches):
        B, T = ids_np.shape
        z_ids = mx.array(ids_np, dtype=mx.int32)
        pos_ids = mx.broadcast_to(mx.arange(T)[None, None, :], (3, B, T))
        ns_idx = mx.array(np.flatnonzero(am_np.reshape(-1)).astype(np.int32))
        N_ns = int(ns_idx.size)
        if N_ns == 0:
            continue

        h = mx.tile(net.embed_tokens(z_ids), (1, 1, 4))
        mx.eval(h)

        for l in range(N_LAYERS):
            b = net.layers[l]
            hc = h
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z_ids, None)
                hc = hc + b.ple(hc, z_ids, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(hc)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = att(a_in, mask=None, cache=None) if b.is_linear else att(a_in, mask="causal", cache=None, position_ids=pos_ids)
            x, hx, mi = b.mlp_hyper_connection(ha, write=(a_out, ia))
            mgain = mix_gain(b.mlp_hyper_connection, hx)

            x_flat = x.reshape(-1, D_MODEL)
            hx_4 = hx.reshape(-1, 4, D_MODEL).astype(mx.float32)
            mi_4 = mi.reshape(-1, 4).astype(mx.float32)

            if bi == 0:
                x_rec = mx.sum(hx_4[ns_idx] * mgain[ns_idx], axis=1)
                x_ref = x_flat[ns_idx].astype(mx.float32)
                c_err = mx.sqrt(mx.mean((x_rec - x_ref) ** 2)) / mx.sqrt(mx.mean(x_ref * x_ref) + 1e-12)
                mx.eval(c_err)
                cons_errs.append(float(c_err.item()))

            x_ns = x_flat[ns_idx].astype(mx.bfloat16)
            zr_all = b.mlp.gate(x_flat)
            idx_all, prob_all = _router_topk(zr_all, b.mlp.norm_topk_prob)
            zr_ns = zr_all[ns_idx].astype(mx.float16)
            idx_ns = idx_all[ns_idx].astype(mx.uint32)
            prob_ns = prob_all[ns_idx].astype(mx.float32)

            sw = b.mlp.switch_mlp
            g_m, u_m, d_m = sw.gate_proj, sw.up_proj, sw.down_proj
            g_f = dict(bits=int(g_m.bits), group_size=int(g_m.group_size), mode=str(g_m.mode))
            u_f = dict(bits=int(u_m.bits), group_size=int(u_m.group_size), mode=str(u_m.mode))
            d_f = dict(bits=int(d_m.bits), group_size=int(d_m.group_size), mode=str(d_m.mode))

            r_ns = idx_ns.reshape(-1)
            t_ns = mx.arange(r_ns.size, dtype=mx.uint32) // 8
            o_ns = mx.argsort(r_ns)
            se, st = r_ns[o_ns], t_ns[o_ns]
            inv_o = mx.argsort(o_ns)
            x3 = x_ns.reshape(-1, 1, D_MODEL)

            gf_s = mx.gather_qmm(x3, g_m.weight, g_m.scales, g_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **g_f).squeeze(-2).astype(mx.float32)
            uf_s = mx.gather_qmm(x3, u_m.weight, u_m.scales, u_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **u_f).squeeze(-2).astype(mx.float32)
            af_s = gf_s * mx.sigmoid(gf_s) * uf_s
            yf_s = mx.gather_qmm(af_s.astype(mx.bfloat16)[:, None, :], d_m.weight, d_m.scales, d_m.biases, rhs_indices=se, transpose=True, sorted_indices=True, **d_f).squeeze(-2).astype(mx.float32)
            yf_ns = mx.sum(yf_s[inv_o].reshape(N_ns, 8, D_MODEL) * prob_ns[:, :, None], axis=1).astype(mx.float16)

            gf_ns = gf_s[inv_o].reshape(N_ns, 8, N_CHANNELS).astype(mx.float16)
            uf_ns = uf_s[inv_o].reshape(N_ns, 8, N_CHANNELS).astype(mx.float16)

            y_mlp = b.mlp(x)
            h = hx + (y_mlp[..., None, :] * mi[..., None]).reshape(hx.shape)

            mi_ns = mi_4[ns_idx].astype(mx.float16)
            mg_ns = mgain[ns_idx].astype(mx.float16)
            x_ns_f16 = x_ns.astype(mx.float16)
            prob_f16 = prob_ns.astype(mx.float16)
            idx_u16 = idx_ns.astype(mx.uint16)

            mx.eval(h, x_ns_f16, yf_ns, mi_ns, mg_ns, idx_u16, prob_f16, gf_ns, uf_ns, zr_ns)
            x_list[l].append(np.asarray(x_ns_f16, dtype=np.float16))
            yf_list[l].append(np.asarray(yf_ns, dtype=np.float16))
            mi_list[l].append(np.asarray(mi_ns, dtype=np.float16))
            mg_list[l].append(np.asarray(mg_ns, dtype=np.float16))
            i8_list[l].append(np.asarray(idx_u16, dtype=np.uint16))
            w8_list[l].append(np.asarray(prob_f16, dtype=np.float16))
            gf_list[l].append(np.asarray(gf_ns, dtype=np.float16))
            uf_list[l].append(np.asarray(uf_ns, dtype=np.float16))
            zr_list[l].append(np.asarray(zr_ns, dtype=np.float16))

        h_fin = h.reshape(-1, 4, D_MODEL)[ns_idx].astype(mx.float16)
        mx.eval(h_fin)
        h_fin_list.append(np.asarray(h_fin, dtype=np.float16))

    snap = dict(
        x=[np.concatenate(x_list[l], axis=0) for l in range(N_LAYERS)],
        y_full=[np.concatenate(yf_list[l], axis=0) for l in range(N_LAYERS)],
        mi=[np.concatenate(mi_list[l], axis=0) for l in range(N_LAYERS)],
        mgain=[np.concatenate(mg_list[l], axis=0) for l in range(N_LAYERS)],
        idx=[np.concatenate(i8_list[l], axis=0) for l in range(N_LAYERS)],
        prob=[np.concatenate(w8_list[l], axis=0) for l in range(N_LAYERS)],
        gf=[np.concatenate(gf_list[l], axis=0) for l in range(N_LAYERS)],
        uf=[np.concatenate(uf_list[l], axis=0) for l in range(N_LAYERS)],
        zr=[np.concatenate(zr_list[l], axis=0) for l in range(N_LAYERS)],
        h_fin=np.concatenate(h_fin_list, axis=0),
        max_cons_err=round(float(max(cons_errs)), 5) if cons_errs else 0.0,
        snap_s=round(time.monotonic() - t0, 2),
    )

    # Extract 16 concrete single-neuron MLP -> Router steering candidates across ALL 256 router experts!
    router_cands: List[Dict[str, Any]] = []
    test_pairs = [
        (4, 5), (12, 13), (20, 21), (28, 29),   # skip=1
        (10, 12), (22, 24),                      # skip=2
        (10, 14), (24, 28),                      # skip=4
    ]
    N_tot = snap["x"][0].shape[0]
    sub_n = min(N_tot, 512)
    for lp, lr in test_pairs:
        ip_np = snap["idx"][lp][:sub_n].astype(np.int32)
        ep = int(np.argmax(np.bincount(ip_np.ravel(), minlength=N_EXPERTS)))
        co_idx = np.flatnonzero((ip_np == ep).any(axis=1))
        if len(co_idx) < 8:
            continue
        mi_p = mx.array(snap["mi"][lp][co_idx].astype(np.float32))
        mg_r = mx.array(snap["mgain"][lr][co_idx].astype(np.float32))
        tau_co = mx.sum(mi_p[:, :, None] * mg_r, axis=1)  # (N_co, D)

        sw_p = parent_mlps[lp].switch_mlp
        ep_mx = mx.array([ep], dtype=mx.int32)
        dp_w = mx.swapaxes(
            mx.dequantize(
                sw_p.down_proj.weight[ep_mx], sw_p.down_proj.scales[ep_mx], sw_p.down_proj.biases[ep_mx],
                group_size=sw_p.down_proj.group_size, bits=sw_p.down_proj.bits, mode=sw_p.down_proj.mode,
            )[0],
            -1, -2,
        ).astype(mx.float32)  # (512, D)

        # ALL 256 router rows at layer `lr`, mean-centered to match softmax/top-8 shift invariance!
        w_r_raw = parent_mlps[lr].gate.weight.astype(mx.float32)  # (256, D)
        w_r_full = w_r_raw - mx.mean(w_r_raw, axis=0, keepdims=True)

        # Exact parent activations for expert `ep` on `co_idx`
        idx_co = snap["idx"][lp][co_idx].astype(np.int32)
        pos_slot = np.argmax(idx_co == ep, axis=1)
        gf_co = snap["gf"][lp][co_idx][np.arange(len(co_idx)), pos_slot].astype(np.float32)
        uf_co = snap["uf"][lp][co_idx][np.arange(len(co_idx)), pos_slot].astype(np.float32)
        pw_co = snap["prob"][lp][co_idx][np.arange(len(co_idx)), pos_slot].astype(np.float32)
        ap_co = mx.array((gf_co * (1.0 / (1.0 + np.exp(-np.clip(gf_co, -40.0, 40.0)))) * uf_co) * pw_co[:, None])

        # Search top-64 active parent neurons x ALL 256 router rows (exact per-token tau(t), + and - poles!)
        p_rms = mx.sqrt(mx.mean(ap_co * ap_co, axis=0))
        mx.eval(p_rms, ap_co, tau_co, dp_w, w_r_full)
        top_p_ids = np.argsort(-np.asarray(p_rms))[:64]
        tp_mx = mx.array(top_p_ids.astype(np.int32))
        ap_sub = ap_co[:, tp_mx]  # (N_co, 64)
        dp_sub = dp_w[tp_mx]      # (64, D)

        best_boost = (-1.0, 0, 0, 1.0)
        best_supp = (1.0, 0, 0, 1.0)
        for p0 in range(0, len(top_p_ids), 16):
            p1 = min(len(top_p_ids), p0 + 16)
            # (N_co, 16, D) @ w_r_full.T -> (N_co, 16, 256) exact per-token router logit sensitivity!
            dot_t = (tau_co[:, None, :] * dp_sub[p0:p1][None, :, :]) @ w_r_full.T
            a_pos = mx.maximum(ap_sub[:, p0:p1], 0.0)[:, :, None]
            a_neg = mx.minimum(ap_sub[:, p0:p1], 0.0)[:, :, None]
            for psign, a_pole in ((+1.0, a_pos), (-1.0, a_neg)):
                v_mean = mx.mean(a_pole * dot_t, axis=0)  # (16, 256)
                mx.eval(v_mean)
                vn = np.asarray(v_mean, dtype=np.float32)
                jb, eb = np.unravel_index(int(np.argmax(vn)), vn.shape)
                js, es = np.unravel_index(int(np.argmin(vn)), vn.shape)
                if float(vn[jb, eb]) > best_boost[0]:
                    best_boost = (float(vn[jb, eb]), int(top_p_ids[p0 + jb]), int(eb), psign)
                if float(vn[js, es]) < best_supp[0]:
                    best_supp = (float(vn[js, es]), int(top_p_ids[p0 + js]), int(es), psign)

        if best_boost[0] > 0.0:
            router_cands.append(dict(kind="boost", lp=lp, ep=ep, jp=best_boost[1], lr=lr, er=best_boost[2], pole_sign=best_boost[3], pred=round(best_boost[0], 5)))
        if best_supp[0] < 0.0:
            router_cands.append(dict(kind="suppress", lp=lp, ep=ep, jp=best_supp[1], lr=lr, er=best_supp[2], pole_sign=best_supp[3], pred=round(best_supp[0], 5)))

    maybe_clear_cache()
    return snap, router_cands, snap["max_cons_err"]


def _run_fast_hole_pass_40l_mlx(
    parent_mlps: List[Any],
    snap: Dict[str, Any],
    keep_mask_40: np.ndarray,
    *,
    alpha_route: float = 0.25,
    alpha_up: float = 0.15,
    alpha_canopy: float = 0.10,
    check_y_identity: bool = False,
) -> Dict[str, Any]:
    """ONE exact second-order 40-layer pass (~8-14s) computing matched `(lin_40, quad_40)`!

    Exact quadratic downstream-reader loss `L = L_gate + c_r * L_route + c_u * L_up + c_c * L_canopy`:
      - Every term contributes BOTH its exact residual gradient `V4_lin[r]` AND its exact PSD
        2048x2048 reader Gram `G_r` (with exact same weights `wt^2`, ZERO unit mismatch!).
      - Backward `L39 -> L00` propagates `S_lin` (`(N, 4, D)`) AND exact 4x4 cross-stream
        `G_down` (`(4, 4, D, D)`) so:
          * `lin_40[l, e, c]  = sum_t a(t) * (d . q_lin(t))`       == `<e, delta>`
          * `quad_40[l, e, c] = sum_t a(t)^2 * (d^T G_l d)`        == `||delta||^2`
        giving exact `Gain_add(j) = 2*lin - quad` and exact `Cost_pop(i) = quad + 2*lin`!
    """
    t0 = time.monotonic()
    N = int(snap["x"][0].shape[0])

    if "sorted_cache" not in snap:
        sc = []
        for l in range(N_LAYERS):
            r_np = snap["idx"][l].astype(np.int32).reshape(-1)
            t_np = (np.arange(r_np.size, dtype=np.int32) // 8)
            o_np = np.argsort(r_np, kind="stable").astype(np.int32)
            inv_np = np.argsort(o_np, kind="stable").astype(np.int32)
            sc.append((r_np[o_np].astype(np.uint32), t_np[o_np].astype(np.uint32), o_np.astype(np.uint32), inv_np.astype(np.uint32)))
        snap["sorted_cache"] = sc

    # Fixed per-layer reader-type scales (computed ONCE on first pass so objective is constant across rounds!)
    if "reader_scales" not in snap:
        snap["reader_scales"] = {}

    V4_lin_list: List[np.ndarray] = []
    G_layer_list: List[np.ndarray] = []       # (D, D) fp32 exact reader Gram at layer l
    mg_bar_list: List[np.ndarray] = []        # (4, D) fp32 mean mgain at layer l
    own_flip_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    active_cnt_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.int32)

    h_del = mx.zeros((N, 4, D_MODEL), dtype=mx.float32)
    tot_valid_g = 0.0
    tot_match_g = 0.0
    l24_valid_g = 0.0
    l24_match_g = 0.0
    y_id_err_max = 0.0
    tr_gate_list: List[float] = []

    # ---- FORWARD (L00 -> L39): 25%-only highway split + EXACT matched (V4_lin, G_r) ----
    for l in range(N_LAYERS):
        sw = parent_mlps[l].switch_mlp
        g_m, u_m, d_m = sw.gate_proj, sw.up_proj, sw.down_proj
        g_f = dict(bits=int(g_m.bits), group_size=int(g_m.group_size), mode=str(g_m.mode))
        u_f = dict(bits=int(u_m.bits), group_size=int(u_m.group_size), mode=str(u_m.mode))
        d_f = dict(bits=int(d_m.bits), group_size=int(d_m.group_size), mode=str(d_m.mode))

        se_np, st_np, o_np, inv_np = snap["sorted_cache"][l]
        se = mx.array(se_np, dtype=mx.uint32)
        st = mx.array(st_np, dtype=mx.uint32)
        o_mx = mx.array(o_np, dtype=mx.uint32)
        inv_o = mx.array(inv_np, dtype=mx.uint32)

        mg_l = mx.array(snap["mgain"][l], dtype=mx.float32)    # (N, 4, D)
        mi_l = mx.array(snap["mi"][l], dtype=mx.float32)       # (N, 4)
        idx_l = mx.array(snap["idx"][l].astype(np.uint32))     # (N, 8)
        prob_l = mx.array(snap["prob"][l], dtype=mx.float32)   # (N, 8)
        gf = mx.array(snap["gf"][l], dtype=mx.float32)         # (N, 8, 512)
        uf = mx.array(snap["uf"][l], dtype=mx.float32)         # (N, 8, 512)
        zf_r = mx.array(snap["zr"][l], dtype=mx.float32)       # (N, 256)
        yf_l = mx.array(snap["y_full"][l], dtype=mx.float32)   # (N, D)

        x_del = mx.sum(h_del * mg_l, axis=1)  # (N, D)
        xd3 = x_del.astype(mx.bfloat16).reshape(-1, 1, D_MODEL)

        gd_s = mx.gather_qmm(xd3, g_m.weight, g_m.scales, g_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **g_f).squeeze(-2).astype(mx.float32)
        ud_s = mx.gather_qmm(xd3, u_m.weight, u_m.scales, u_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **u_f).squeeze(-2).astype(mx.float32)
        gd = gd_s[inv_o].reshape(N, 8, N_CHANNELS)
        ud = ud_s[inv_o].reshape(N, 8, N_CHANNELS)
        gk = gf - gd
        uk = uf - ud

        km_l = mx.array(keep_mask_40[l].astype(np.float32))
        km_tok = km_l[idx_l]
        non_q3 = 1.0 - ((gf < 0.0) & (uf < 0.0)).astype(mx.float32)
        valid_q = non_q3 * km_tok

        # Track per-neuron active count & own-gate flip rate
        flipped_all = (((gf > 0.0) & (gk <= 0.0)) | ((gf <= 0.0) & (gk > 0.0))).astype(mx.float32) * non_q3
        nz_all = (non_q3 > 0.5).astype(mx.float32)
        z_ec = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)
        cnt_ec = z_ec.at[se].add(nz_all.reshape(N * 8, N_CHANNELS)[o_mx])
        flp_ec = z_ec.at[se].add(flipped_all.reshape(N * 8, N_CHANNELS)[o_mx])
        v_sum = mx.sum(valid_q)
        m_sum = mx.sum((1.0 - flipped_all) * valid_q)

        # --- 1. EXACT Matched W_gate Linear + Quadratic Gram ---
        # `wt_g = sig'(gf) * u_sc * valid_q`: exact local slope of sigmoid gate!
        # Linear: `e_g * wt_g` (`(sig_f - sig_k) * sig'(gf) * u_sc^2`) | Gram: `mean_t(wt_g^2) * W_gate^T W_gate`!
        sig_f = mx.sigmoid(gf)
        sig_k = mx.sigmoid(gk)
        sig_p = mx.maximum(sig_f * (1.0 - sig_f), 0.02)  # small floor so closed/open switches still carry exact sign!
        u_sc = mx.minimum(mx.abs(uf), 5.0) * prob_l[:, :, None]
        wt_g = sig_p * u_sc * valid_q
        coeff_g = (sig_f - sig_k) * u_sc * wt_g  # EXACT same `wt_g^2` scale as G_gate!

        Wg_bf = _dequant_all_experts_bf16(g_m)  # (256, 512, D)
        cg_s = coeff_g.reshape(N * 8, N_CHANNELS)[o_mx].astype(mx.bfloat16)[:, None, :]
        vg_s = mx.gather_mm(cg_s, Wg_bf, rhs_indices=se, sorted_indices=True).squeeze(-2)
        vg_lin = mx.sum(vg_s[inv_o].reshape(N, 8, D_MODEL).astype(mx.float32), axis=1)  # (N, D)

        # Exact layer-l Gate Reader Gram: `G_gate = (1/N) * sum_{e,c} (sum_t wt_g^2) * w_gate w_gate^T`!
        wt_g_sq_ec = z_ec.at[se].add((wt_g * wt_g).reshape(N * 8, N_CHANNELS)[o_mx]) / float(N)  # (256, 512)
        Wg_flat = Wg_bf.reshape(-1, D_MODEL).astype(mx.float32)
        G_gate = (Wg_flat * wt_g_sq_ec.reshape(-1, 1)).T @ Wg_flat  # (D, D) ~1.5ms on M5 Max!
        del Wg_bf, Wg_flat, cg_s, vg_s

        # --- 2. EXACT Matched Open W_up Linear + Quadratic Gram ---
        open_valid = valid_q * (gf > 0.0).astype(mx.float32)
        wt_u = mx.minimum(mx.maximum(gf * sig_f, 0.0), 5.0) * prob_l[:, :, None] * open_valid
        coeff_u = mx.clip(uf - uk, -5.0, 5.0) * wt_u * wt_u

        Wu_bf = _dequant_all_experts_bf16(u_m)
        cu_s = coeff_u.reshape(N * 8, N_CHANNELS)[o_mx].astype(mx.bfloat16)[:, None, :]
        vu_s = mx.gather_mm(cu_s, Wu_bf, rhs_indices=se, sorted_indices=True).squeeze(-2)
        vu_lin = mx.sum(vu_s[inv_o].reshape(N, 8, D_MODEL).astype(mx.float32), axis=1)  # (N, D)

        wt_u_sq_ec = z_ec.at[se].add((wt_u * wt_u).reshape(N * 8, N_CHANNELS)[o_mx]) / float(N)
        Wu_flat = Wu_bf.reshape(-1, D_MODEL).astype(mx.float32)
        G_up = (Wu_flat * wt_u_sq_ec.reshape(-1, 1)).T @ Wu_flat
        del Wu_bf, Wu_flat, cu_s, vu_s

        # --- 3. EXACT Matched W_router KL Linear + Quadratic Fisher Gram ---
        W_r = parent_mlps[l].gate.weight.astype(mx.float32)  # (256, D)
        zd_r = x_del @ W_r.T
        zk_r = zf_r - zd_r
        pf_r = mx.softmax(zf_r, axis=-1, precise=True)
        pk_r = mx.softmax(zk_r, axis=-1, precise=True)
        vr_lin = (pf_r - pk_r) @ W_r  # (N, D) exact KL gradient!
        # Exact Fisher Gram of softmax: `mean_t [ W_r^T (diag(pf) - pf pf^T) W_r ]`!
        pf_mean = mx.mean(pf_r, axis=0)  # (256,)
        Wp = pf_r @ W_r                  # (N, D)
        G_route = (W_r * pf_mean[:, None]).T @ W_r - (Wp.T @ Wp) / float(N)

        # Calibrate fixed relative trace weights ONCE on Pass 0 so scales stay 100% locked across passes!
        if l not in snap["reader_scales"]:
            tr_g = mx.sum(mx.diag(G_gate))
            tr_u = mx.sum(mx.diag(G_up))
            tr_r = mx.sum(mx.diag(G_route))
            mx.eval(tr_g, tr_u, tr_r)
            tg, tu, tr_v = float(tr_g.item()), float(tr_u.item()), float(tr_r.item())
            c_u = float(alpha_up) * (tg / max(tu, 1e-12)) if tu > 1e-12 else 0.0
            c_r = float(alpha_route) * (tg / max(tr_v, 1e-12)) if tr_v > 1e-12 else 0.0
            snap["reader_scales"][l] = (c_u, c_r, tg)
        c_u, c_r, tg_0 = snap["reader_scales"][l]
        tr_gate_list.append(tg_0)

        # Combine with EXACT identical scalar weights `(1.0, c_u, c_r)` on BOTH linear and Gram!
        v_lin_l = vg_lin + c_u * vu_lin + c_r * vr_lin
        G_l_tot = G_gate + c_u * G_up + c_r * G_route
        V4_lin = (v_lin_l[:, None, :] * mg_l).astype(mx.float16)
        mg_bar = mx.mean(mg_l, axis=0)  # (4, D)

        # Compute y_kept (ONLY 25% kept neurons!) -> exact `y_del = y_full - y_kept`!
        af_s_all = (gf * sig_f * uf).reshape(N * 8, N_CHANNELS)[o_mx]
        ak_s = af_s_all * km_l[se]
        yk_s = mx.gather_qmm(ak_s.astype(mx.bfloat16)[:, None, :], d_m.weight, d_m.scales, d_m.biases, rhs_indices=se, transpose=True, sorted_indices=True, **d_f).squeeze(-2).astype(mx.float32)
        y_kept_l = mx.sum(yk_s[inv_o].reshape(N, 8, D_MODEL) * prob_l[:, :, None], axis=1)
        y_del_l = yf_l - y_kept_l

        if check_y_identity and l in (0, 16, 32):
            ad_s = af_s_all * (1.0 - km_l[se])
            yd_chk_s = mx.gather_qmm(ad_s.astype(mx.bfloat16)[:, None, :], d_m.weight, d_m.scales, d_m.biases, rhs_indices=se, transpose=True, sorted_indices=True, **d_f).squeeze(-2).astype(mx.float32)
            yd_chk = mx.sum(yd_chk_s[inv_o].reshape(N, 8, D_MODEL) * prob_l[:, :, None], axis=1)
            ie = mx.sqrt(mx.mean((y_del_l - yd_chk) ** 2)) / mx.sqrt(mx.mean(yf_l * yf_l) + 1e-12)
            mx.eval(ie)
            y_id_err_max = max(y_id_err_max, float(ie.item()))

        h_del = h_del + y_del_l[:, None, :] * mi_l[:, :, None]

        mx.eval(h_del, V4_lin, G_l_tot, mg_bar, cnt_ec, flp_ec, v_sum, m_sum)
        V4_lin_list.append(np.asarray(V4_lin, dtype=np.float16))
        G_layer_list.append(np.asarray(G_l_tot, dtype=np.float32))
        mg_bar_list.append(np.asarray(mg_bar, dtype=np.float32))

        c_np = np.asarray(cnt_ec, dtype=np.float32)
        f_np = np.asarray(flp_ec, dtype=np.float32)
        active_cnt_40[l] = np.rint(c_np).astype(np.int32)
        own_flip_40[l] = np.where(c_np > 0.5, f_np / np.maximum(c_np, 1.0), 0.0).astype(np.float32)

        vs_f = float(v_sum.item())
        ms_f = float(m_sum.item())
        tot_valid_g += vs_f
        tot_match_g += ms_f
        if 24 <= l < 32:
            l24_valid_g += vs_f
            l24_match_g += ms_f

    # ---- BACKWARD (L39 -> L00): EXACT Matched Linear `S_lin` + 4x4 Cross-Stream Reader Gram `G4_down` ----
    mean_tr_g = float(np.mean(tr_gate_list)) if tr_gate_list else 1.0
    # Canopy anchor scale: `c_canopy * trace(I_D)` = `alpha_canopy * mean_tr_g` (exact matched linear & Gram!)
    c_canopy = float(alpha_canopy) * (mean_tr_g / float(D_MODEL))

    # Initialize running suffix linear error `S_lin` & 4x4 cross-stream Gram `G4_down` with L39 Canopy!
    S_lin = c_canopy * h_del  # (N, 4, D)
    G4_down = np.zeros((4, 4, D_MODEL, D_MODEL), dtype=np.float32)
    eye_d = np.eye(D_MODEL, dtype=np.float32)
    for s in range(4):
        G4_down[s, s] = c_canopy * eye_d

    lin_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float64)
    quad_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float64)

    for l in range(N_LAYERS - 1, -1, -1):
        mi_l = mx.array(snap["mi"][l], dtype=mx.float32)  # (N, 4)
        q_lin = mx.sum(S_lin * mi_l[:, :, None], axis=1)  # (N, D)

        # Contract 4x4 cross-stream downstream Gram with exact `E_t[mi_l[:, s1] * mi_l[:, s2]]`!
        mi_np = snap["mi"][l].astype(np.float32)  # (N, 4)
        mi_cov = (mi_np.T @ mi_np) / float(N)     # (4, 4)
        G_l_np = np.tensordot(mi_cov, G4_down, axes=([0, 1], [0, 1]))  # (D, D) exact PSD reader metric!
        G_l_mx = mx.array(G_l_np, dtype=mx.float32)

        se_np, st_np, o_np, _ = snap["sorted_cache"][l]
        se = mx.array(se_np, dtype=mx.uint32)
        st = mx.array(st_np, dtype=mx.uint32)
        o_mx = mx.array(o_np, dtype=mx.uint32)

        gf = mx.array(snap["gf"][l], dtype=mx.float32)
        uf = mx.array(snap["uf"][l], dtype=mx.float32)
        prob_l = mx.array(snap["prob"][l], dtype=mx.float32)
        a_s = ((gf * mx.sigmoid(gf) * uf) * prob_l[:, :, None]).reshape(N * 8, N_CHANNELS)[o_mx]

        D_bf_T = _dequant_all_experts_bf16(parent_mlps[l].switch_mlp.down_proj)  # (256, D, 512)
        # 1. Exact linear term `<e, delta>`: `sum_t a_j(t) * (q_lin(t) . d_j)`
        dots_s = mx.gather_mm(
            q_lin.astype(mx.bfloat16)[:, None, :], D_bf_T, lhs_indices=st, rhs_indices=se, sorted_indices=True
        ).squeeze(-2).astype(mx.float32)
        z0 = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)
        lin_ec = z0.at[se].add(a_s * dots_s)

        # 2. Exact quadratic term `||delta||^2`: `(sum_t a_j(t)^2) * (d_j^T G_l d_j)`
        a2_ec = z0.at[se].add(a_s * a_s)  # (256, 512)
        # Compute `d_j^T G_l d_j` for all 256 experts x 512 channels in chunks of 64 experts (~2ms/layer!)
        d_norm_parts = []
        for lo_e in range(0, N_EXPERTS, 64):
            D_ch = mx.swapaxes(D_bf_T[lo_e : lo_e + 64], -1, -2).astype(mx.float32)  # (64, 512, D)
            GD = D_ch @ G_l_mx  # (64, 512, D)
            d_norm_parts.append(mx.maximum(mx.sum(GD * D_ch, axis=-1), 0.0))  # (64, 512)
        d_G_d = mx.concatenate(d_norm_parts, axis=0)  # (256, 512)
        quad_ec = a2_ec * d_G_d

        # Accumulate layer l into running suffix linear & 4x4 Gram for all earlier layers < l!
        S_lin = S_lin + mx.array(V4_lin_list[l], dtype=mx.float32)
        mx.eval(lin_ec, quad_ec, S_lin)
        del D_bf_T, dots_s, G_l_mx, d_norm_parts

        lin_40[l] = np.asarray(lin_ec, dtype=np.float64)
        quad_40[l] = np.asarray(quad_ec, dtype=np.float64)

        # Update 4x4 cross-stream Gram on CPU (~1ms/layer via outer product of mg_bar[l] with G_layer_list[l]!)
        Gl_cur = G_layer_list[l]  # (D, D)
        mgb = mg_bar_list[l]      # (4, D)
        for s1 in range(4):
            row_scaled = mgb[s1][:, None] * Gl_cur
            for s2 in range(s1, 4):
                blk = row_scaled * mgb[s2][None, :]
                G4_down[s1, s2] += blk
                if s2 != s1:
                    G4_down[s2, s1] += blk.T

    maybe_clear_cache()
    return dict(
        lin_40=lin_40,
        quad_40=quad_40,
        own_flip_40=own_flip_40,
        active_cnt_40=active_cnt_40,
        direct_closure_pct=round(100.0 * tot_match_g / max(tot_valid_g, 1.0), 3),
        direct_l24_31_pct=round(100.0 * l24_match_g / max(l24_valid_g, 1.0), 3),
        y_id_err_max=round(y_id_err_max, 6),
        pass_s=round(time.monotonic() - t0, 2),
    )


def purify_tree_40l_mlx(
    e: Any,
    parent_mlps: List[Any],
    vault_dir: Path,
    *,
    seed_mask: str = "r2",
    max_rounds: int = 25,
    target_closure_pct: float = 99.0,
    init_step_frac: float = 0.025,
    wall_cap_s: float = 260.0,
    min_router_sign_acc: float = 0.80,
    abort_on_trust_fail: bool = True,
    hot_vault: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run complete Pure Iterative Hole-Filling Subtree Closure on Mac Studio.

    Returns `(keep_purified_40 [40,256,512] bool, keep_trimmed_40 [40,256,512] bool, meta dict)`.
    """
    assert HAS_MLX
    t_all = time.monotonic()
    apply_metal_profile(verbose=False)

    rec_dir = HYPERLAB_OUT / "recovery_dagger_m5"
    rec_cache_dir = rec_dir / "rec_cache_v1"
    rec_transcripts_p = rec_dir / "harvest_transcripts.json"

    # 1. Build starting rung mask M_0 (`R2_FullH_a05` default, or `P0`)
    if hot_vault is not None:
        score_vault_40 = hot_vault.score_energy_40
    else:
        score_vault_40 = np.stack(
            [np.array(np.load(vault_dir / f"L{l:02d}.npz")["score_energy"], dtype=np.float32) for l in range(N_LAYERS)],
            axis=0,
        )

    if seed_mask == "r2" and (rec_cache_dir / "score_rec_energy_40.npy").exists():
        score_rec_40 = np.load(rec_cache_dir / "score_rec_energy_40.npy")
        v_norm = score_vault_40 / np.maximum(score_vault_40.sum(axis=(1, 2), keepdims=True), 1e-18)
        r_norm = score_rec_40 / np.maximum(score_rec_40.sum(axis=(1, 2), keepdims=True), 1e-18)
        drop_seed_40 = select_flat_floor4_mask_np((v_norm + 0.5 * r_norm).astype(np.float32), ch_per_layer=32768, floor=4)
        seed_label = "R2_FullH_a05"
    else:
        drop_seed_40 = select_flat_floor4_mask_np(score_vault_40, ch_per_layer=32768, floor=4)
        seed_label = "P0_Flat32K"
    keep_cur_40 = ~drop_seed_40

    # 2. Load Assistant-Only Shake Bank + Disjoint Held-Out Audit Batch
    shake_batches, ho_batches, bank_info = _load_shake_and_heldout_batches(
        e, vault_dir, rec_transcripts_p, target_shake_tokens=3600, target_heldout_tokens=768
    )
    print(
        f"\n[TreePurifier] Starting Pure Iterative Hole-Filling from `{seed_label}` "
        f"(max_rounds={max_rounds}, target={target_closure_pct:.1f}%, init_step={100*init_step_frac:.1f}%)\n"
        f"[TreePurifier] Assistant-Only Shake Bank: {bank_info['shake_tokens_total']:,} toks "
        f"(rec={bank_info['shake_tokens_recovery']:,}, vault={bank_info['shake_tokens_vault']:,}) "
        f"| Disjoint Held-Out Audit: {bank_info['heldout_tokens_total']:,} toks\n"
        f"[TreePurifier] Sample decoded assistant tokens (confirm 0% chat headers): {bank_info['sample_decoded']}",
        flush=True,
    )

    # 3. One-Pass Teacher Snapshot + Held-Out Reference Capture + Trust Gates!
    snap, router_cands, max_cons_err = _capture_teacher_snapshot_40l_mlx(e, parent_mlps, shake_batches)
    ho_refs = _capture_heldout_35b_ref_mlx(e, ho_batches)
    print(
        f"[TreePurifier] Pass 0 Snapshot READY in {snap['snap_s']}s | 4-stream cons_max={max_cons_err:.5f} (bar < 0.005)",
        flush=True,
    )
    if max_cons_err >= 0.005 and abort_on_trust_fail:
        raise RuntimeError(f"Trust Gate 1 FAILED: 4-stream conservation error {max_cons_err:.5f} >= 0.005")

    # Built-in 5s Router Knockout Trust Gate on held-out text!
    router_trust = _verify_router_knockouts_35b_mlx(e, parent_mlps, router_cands, min_sign_acc=min_router_sign_acc)
    print(
        f"[TreePurifier] Router Trust Gate {'PASS' if router_trust['passed'] else 'FAIL'}: "
        f"Sign={router_trust['total_sign_wins']} ({100*router_trust['sign_acc']:.1f}%) "
        f"| BySkip={router_trust.get('by_skip')} "
        f"| BeatRandom={router_trust['ctrl_wins']} ({100*router_trust['ctrl_acc']:.1f}%) | {router_trust['verify_s']}s",
        flush=True,
    )
    for rrow in router_trust.get("rows", [])[:6]:
        print(
            f"    [{rrow['kind']:8s}] {rrow['src']} -> {rrow['dst']} (skip={rrow['skip']}) "
            f"| d={rrow['delta']:+.5f} vs rand={rrow['ctrl_delta']:+.5f} | ok={rrow['sign_ok']}",
            flush=True,
        )
    if (not router_trust["passed"]) and abort_on_trust_fail:
        raise RuntimeError(
            f"Trust Gate 2 (Router) FAILED: {router_trust['total_sign_wins']} ({100*router_trust['sign_acc']:.1f}%) "
            f"< {100*min_router_sign_acc:.0f}% — aborting!"
        )

    # 4. Baseline Pass-0 Audit on M_0
    pass0 = _run_fast_hole_pass_40l_mlx(parent_mlps, snap, keep_cur_40, check_y_identity=True)
    if pass0["y_id_err_max"] >= 5e-3 and abort_on_trust_fail:
        raise RuntimeError(f"Trust Gate 1b FAILED: y_full == y_kept + y_del error {pass0['y_id_err_max']:.6f} >= 5e-3")
    ho0 = _live_cascaded_audit_mlx(e, ho_refs, keep_cur_40)

    print(
        f"\n[TreePurifier] y_del identity max_err={pass0['y_id_err_max']:.6f} (PASS)\n"
        f"{'Pass':>4} | {'Step%':>5} | {'Swap%':>6} | {'DirClos%':>8} | {'LiveClos%':>9} | {'L24-31%':>7} | "
        f"{'RtrTop8%':>8} | {'HO_Rel':>7} | {'Dead%':>5} | {'Orph%':>5} | {'Action':<14}",
        flush=True,
    )
    print(
        f"{0:4d} | {'--':>5} | {'0.000':>6} | {pass0['direct_closure_pct']:8.3f} | "
        f"{ho0['live_gate_closure_pct']:9.3f} | {ho0['live_l24_31_closure_pct']:7.3f} | "
        f"{ho0['live_router_top8_pct']:8.2f} | {ho0['live_final_rel_err']:7.4f} | {'--':>5} | {'--':>5} | SEED ({seed_label})",
        flush=True,
    )

    trajectory: List[Dict[str, Any]] = [
        dict(
            round=0,
            step_frac=0.0,
            swapped_pct=0.0,
            direct_closure_pct=pass0["direct_closure_pct"],
            direct_l24_31_pct=pass0["direct_l24_31_pct"],
            **ho0,
            action="SEED",
        )
    ]

    cur_pass = pass0
    cur_ho = ho0
    step_frac = float(init_step_frac)
    n_reject = 0
    prev_popped_40 = np.zeros_like(keep_cur_40, dtype=bool)
    stop_reason = "max_rounds"

    # 5. Iterative 1-In / 1-Out Hole-Filling Until >=99% Closure or Fixed Point!
    for r in range(1, int(max_rounds) + 1):
        if (time.monotonic() - t_all) >= float(wall_cap_s):
            stop_reason = f"wall_cap_{int(wall_cap_s)}s"
            break
        if cur_ho["live_gate_closure_pct"] >= float(target_closure_pct):
            stop_reason = f"target_closure_{target_closure_pct:.1f}%"
            break

        cand_km, sw_st = one_in_one_out_hole_step_np(
            keep_cur_40,
            cur_pass["lin_40"],
            cur_pass["quad_40"],
            cur_pass["own_flip_40"],
            cur_pass["active_cnt_40"],
            step_frac=step_frac,
            floor=4,
            tabu_in_40=prev_popped_40,
        )
        if sw_st["total_swapped"] == 0:
            stop_reason = "zero_improving_swaps"
            break

        cand_ho = _live_cascaded_audit_mlx(e, ho_refs, cand_km)

        # Strict Live Cascaded Held-Out Acceptance Gate!
        d_clos = cand_ho["live_gate_closure_pct"] - cur_ho["live_gate_closure_pct"]
        d_rel = cand_ho["live_final_rel_err"] - cur_ho["live_final_rel_err"]
        d_rtr = cand_ho["live_router_top8_pct"] - cur_ho["live_router_top8_pct"]
        accepted = (d_clos >= 0.015) or (d_clos >= -0.02 and (d_rel <= -0.0005 or d_rtr >= 0.15))

        if accepted:
            prev_popped_40 = keep_cur_40 & (~cand_km)
            keep_cur_40 = cand_km
            cur_ho = cand_ho
            n_reject = 0
            # Re-audit accepted mask on Shake Bank to expose newly-needed parents-of-parents!
            cur_pass = _run_fast_hole_pass_40l_mlx(parent_mlps, snap, keep_cur_40, check_y_identity=False)
            action = f"ACCEPT ({cur_pass['pass_s']:.1f}s)"
        else:
            step_frac *= 0.5
            n_reject += 1
            action = f"BACKTRACK->{100*step_frac:.2f}%"

        row = dict(
            round=r,
            step_frac=round(step_frac, 5),
            swapped_pct=sw_st["swapped_pct"],
            total_swapped=sw_st["total_swapped"],
            harmful_popped=sw_st["harmful_popped"],
            dead_active_popped=sw_st["dead_active_popped"],
            silent_popped=sw_st["silent_popped"],
            direct_closure_pct=cur_pass["direct_closure_pct"] if accepted else cur_pass["direct_closure_pct"],
            direct_l24_31_pct=cur_pass["direct_l24_31_pct"],
            **(cand_ho),
            dead_ends_pct=sw_st["dead_ends_pct"],
            orphans_pct=sw_st["orphans_pct"],
            action=action,
        )
        trajectory.append(row)
        print(
            f"{r:4d} | {100*(step_frac if accepted else step_frac*2):5.2f} | {sw_st['swapped_pct']:6.3f} | "
            f"{row['direct_closure_pct']:8.3f} | {cand_ho['live_gate_closure_pct']:9.3f} | "
            f"{cand_ho['live_l24_31_closure_pct']:7.3f} | {cand_ho['live_router_top8_pct']:8.2f} | "
            f"{cand_ho['live_final_rel_err']:7.4f} | {sw_st['dead_ends_pct']:5.2f} | {sw_st['orphans_pct']:5.2f} | {action}",
            flush=True,
        )

        if not accepted and (step_frac < 0.0015 or n_reject >= 3):
            stop_reason = "fixed_point_converged"
            break

    # 6. Post-Convergence True Connected-Tree Audit & Arm-2 Straggler Trim!
    cum_swapped = int(np.sum(keep_cur_40 & drop_seed_40))
    cum_swapped_pct = round(100.0 * cum_swapped / float(keep_cur_40.sum()), 2)

    keep_trimmed_40, trim_report = pop_leftover_stragglers_np(
        keep_cur_40,
        cur_pass["lin_40"],
        cur_pass["quad_40"],
        cur_pass["own_flip_40"],
        cur_pass["active_cnt_40"],
        floor=4,
        max_trim_frac=0.25,
    )
    ho_trim = _live_cascaded_audit_mlx(e, ho_refs, keep_trimmed_40)

    print(
        f"\n[TreePurifier DONE] stop={stop_reason} | total_s={time.monotonic()-t_all:.1f}s "
        f"| cumulative_swapped vs {seed_label}: {cum_swapped:,} ({cum_swapped_pct:.2f}%)\n"
        f"  Live Cascaded Closure: {ho0['live_gate_closure_pct']:.3f}% -> {cur_ho['live_gate_closure_pct']:.3f}% "
        f"(L24-31: {ho0['live_l24_31_closure_pct']:.3f}% -> {cur_ho['live_l24_31_closure_pct']:.3f}%)\n"
        f"  Live Router Top-8:     {ho0['live_router_top8_pct']:.2f}% -> {cur_ho['live_router_top8_pct']:.2f}% "
        f"| Live Final Rel Err: {ho0['live_final_rel_err']:.4f} -> {cur_ho['live_final_rel_err']:.4f}\n"
        f"  Connected-Tree Audit:  Blue={trim_report['connected_blue_pct']}% | RawStragglers={trim_report['raw_stragglers_pct']}% "
        f"| SilentOnShake={trim_report['silent_on_shake_pct']}% | Arm2 Trimmed={trim_report['trimmed_of_kept_pct']}% "
        f"(keeps {trim_report['kept_of_35b_pct']}% of 35B; LiveClos={ho_trim['live_gate_closure_pct']:.3f}%, "
        f"HO_Rel={ho_trim['live_final_rel_err']:.4f})",
        flush=True,
    )

    out_dir = HYPERLAB_OUT / "neuron_law_lab"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"keep_purified_{seed_mask}_40.npy", keep_cur_40)
    np.save(out_dir / f"keep_trimmed_{seed_mask}_40.npy", keep_trimmed_40)

    meta = dict(
        law="tree_purified",
        seed_mask=seed_label,
        stop_reason=stop_reason,
        n_rounds=len(trajectory) - 1,
        cumulative_swapped=cum_swapped,
        cumulative_swapped_pct=cum_swapped_pct,
        max_cons_err=max_cons_err,
        y_id_err_max=pass0["y_id_err_max"],
        bank_info=bank_info,
        router_trust_gate=router_trust,
        seed_heldout=ho0,
        purified_heldout=cur_ho,
        trimmed_heldout=ho_trim,
        trim_report=trim_report,
        trajectory=trajectory,
        score_s=round(time.monotonic() - t_all, 2),
    )
    (out_dir / f"tree_purifier_trajectory_{seed_mask}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Release large CPU/GPU snapshots cleanly before OBS build!
    del snap, ho_refs, cur_pass
    gc.collect()
    maybe_clear_cache(force=True)
    return keep_cur_40, keep_trimmed_40, meta


# =============================================================================
# 6. Pure-CPU Unit Self-Test (`--self-test`, Zero MLX Required)
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(7)

    # Test 1: Exact Router demand sign accuracy (missing router-steering neuron outranks dead-end leaf)
    N, D, E = 64, 16, 8
    W_router = rng.normal(size=(E, D))
    d_steer = W_router[0] / np.linalg.norm(W_router[0])
    d_dead = rng.normal(size=D)
    d_dead -= (d_dead @ d_steer) * d_steer
    d_dead /= np.linalg.norm(d_dead)
    x_kept = rng.normal(scale=0.3, size=(N, D))
    a_steer = np.abs(rng.normal(size=N)) + 1.0
    x_full = x_kept + a_steer[:, None] * d_steer[None, :]
    err_r, sup_r, r_st = compute_router_demands_np(x_full @ W_router.T, x_kept @ W_router.T, top_k=2)
    q_r = err_r @ W_router  # (N, D)
    vote_steer = float(np.sum(a_steer * (q_r @ d_steer)))
    vote_dead = float(np.sum(a_steer * (q_r @ d_dead)))
    assert vote_steer > 5.0 and abs(vote_dead) < 0.5 * vote_steer, (vote_steer, vote_dead, r_st)

    # Test 2: Exact `y_del == y_full - y_kept` algebraic identity
    A = rng.normal(size=(32, 16))
    W_d = rng.normal(size=(16, 12))
    m_keep = np.zeros(16, dtype=bool)
    m_keep[:4] = True
    y_full = A @ W_d
    y_kept = (A * m_keep[None, :]) @ W_d
    y_del_exact = (A * (~m_keep)[None, :]) @ W_d
    np.testing.assert_allclose(y_full - y_kept, y_del_exact, atol=1e-12)

    # Test 3: Synthetic 3-Layer Swiss-Cheese Tree ("70 Blue / 30 Orange", multi-hop + EXACT Rival Protection!)
    L_t, E_t, C_t = 3, 4, 16
    true_blue = np.zeros((L_t, E_t, C_t), dtype=bool)
    true_blue[:, 0, :8] = True
    true_blue[:, 1:, :4] = True

    km = true_blue.copy()
    for l in range(L_t):
        km[l, 0, 4:8] = False
        km[l, 0, 8:12] = True  # orange dead-end trivia marbles!

    # Exact second-order test:
    #   - Kept blue trunk/rival: `quad=100, lin=-40` -> `Cost_pop = 100 - 80 = +20 > 0` (PROTECTED!)
    #   - Kept dead-end trivia leaf: `quad=0.0, lin=0.0` -> `Cost_pop = 0.0` (POPPED!)
    #   - Dropped true missing parent: `quad=16, lin=+16` -> `Gain_add = 32 - 16 = +16 > 0` (PULLED IN!)
    #   - Dropped overshooting noisy neuron: `quad=144, lin=+48` -> `Gain_add = 96 - 144 = -48 < 0` (IGNORED!)
    prev_pop = np.zeros_like(km)
    for _ in range(10):
        lin = np.zeros((L_t, E_t, C_t), dtype=np.float64)
        quad = np.zeros((L_t, E_t, C_t), dtype=np.float64)
        own_flip = np.zeros((L_t, E_t, C_t), dtype=np.float32)
        ac = np.full((L_t, E_t, C_t), 20, dtype=np.int32)
        for l in range(L_t):
            down_present = 1.0 if l == L_t - 1 else float((km[l + 1] & true_blue[l + 1]).sum()) / float(true_blue[l + 1].sum())
            # Missing blue parents -> Gain_add = +16 * down_present
            miss_blue = true_blue[l] & (~km[l])
            kept_blue = true_blue[l] & km[l]
            # Kept blue includes huge rivals (`quad=100, lin=-40 -> Cost_pop=+20`)!
            lin[l] = np.where(miss_blue, 16.0 * down_present, np.where(kept_blue, -40.0, 0.0))
            quad[l] = np.where(miss_blue, 16.0 * down_present, np.where(kept_blue, 100.0, 0.0))
            # Add an overshooting dropped distractor at ch 15 (`quad=144, lin=+48 -> Gain_add=-48`)
            lin[l, 0, 15] = 48.0
            quad[l, 0, 15] = 144.0
            own_flip[l] = np.where((~true_blue[l]) & km[l], 0.7, 0.05)
        km_next, st = one_in_one_out_hole_step_np(km, lin, quad, own_flip, ac, step_frac=0.10, floor=4, tabu_in_40=prev_pop)
        assert int(km_next.sum()) == int(km.sum()), "Exact budget must be preserved!"
        assert int(km_next.sum(axis=2).min()) >= 4, "floor=4 must be preserved!"
        assert not np.any(km_next[:, 0, 15]), "Overshooting distractor must NEVER be pulled in!"
        if st["total_swapped"] == 0:
            break
        prev_pop = km & (~km_next)
        km = km_next

    blue_rec = float((km & true_blue).sum()) / float(true_blue.sum())
    assert blue_rec == 1.0, f"Expected 100% blue marble recovery with rival protection, got {blue_rec}"

    # Test 4: Leftover straggler trimmer pops dead-end slack while sparing 100% of blue trunks & rivals!
    km_with_slack = true_blue.copy()
    km_with_slack[:, 0, 8:10] = True
    lin_s = np.where(true_blue, -40.0, 0.0)   # rivals!
    quad_s = np.where(true_blue, 100.0, 0.0)  # Cost_pop = +20 for blue rivals, 0.0 for dead-end slack!
    fl_s = np.where(true_blue, 0.02, 0.75).astype(np.float32)
    ac_s = np.full_like(lin_s, 15, dtype=np.int32)
    trimmed, trep = pop_leftover_stragglers_np(km_with_slack, lin_s, quad_s, fl_s, ac_s, floor=4, max_trim_frac=0.25)
    assert np.array_equal(trimmed, true_blue), f"Expected exact straggler removal sparing rivals! report={trep}"
    assert int(trimmed.sum(axis=2).min()) >= 4

    print(
        f"[tree_purifier --self-test] ALL PASSED! "
        f"(router_vote={vote_steer:.2f}>{vote_dead:.2f}, y_id=0.0, rival_protected_recovery=100%, straggler_trim=EXACT)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure Iterative Hole-Filling Subtree Closure")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    print("Use via neuron_law_lab.py --law tree_purified --use-daemon --also-eval-trimmed, or pass --self-test.")


if __name__ == "__main__":
    main()
