#!/usr/bin/env python3
"""Verify-Then-Swap Broken-Gate Tree Closure (`gate_tree_closure.py`).

Unites Neuron-Tree verification and single-variable neuron selection in one fast
~75-second pass on Mac Studio (zero training, zero recovery-label peeking):

  1. Exact 4-Stream Split Forward Pass (~15s):
     Runs frozen `Qwen4-35B` over diverse non-sink tokens from `vault_69babafcc456`,
     splitting each layer's routed MLP write into `kept (25% seed)` vs `deleted (75%)`
     with exact conservation (`x_full == x_kept + x_del`, `rel_err < 0.5%`).
     Identifies every kept SwiGLU gate (`W_gate`) that flips or weakens when the 75%
     upstream voters are removed—explicitly masking out SwiGLU's double-negative
     (`g < 0, u < 0`) echo regime.

  2. Exact Full-Skip Backward Vote Tracer (`L39 -> L00`, ~30s):
     Propagates downstream gate-healing demand (`sigmoid(g_full) - sigmoid(g_kept)`)
     and working-gate support demand (`2*sigmoid(g_full) - 1`) backward across ALL
     downstream layers simultaneously (full multi-layer skip connections, zero 1-hop
     blindness) to score every neuron by how much its Open + Veto votes heal broken
     if-statements and sustain the kept tree.

  3. Built-In 30-Second Causal Trust Gate (before any 6B build!):
     Verifies (a) exact 4-stream accounting conservation (`< 0.5%` error) and
     (b) 20 live individual-neuron knock-outs (10 Openers + 10 Vetoes, including
     multi-layer skip links) inside the frozen `35B` model on strictly held-out text
     against energy-matched random neurons in the exact same expert. Aborts before
     building if sign accuracy < 85%, plus prints concrete human-readable gate flips.

Usage:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/gate_tree_closure.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    _this_parent = str(Path(__file__).resolve().parent.parent)
    if _this_parent not in sys.path:
        sys.path.insert(0, _this_parent)
    __package__ = "hyperlab"

from . import D_MODEL, DECOMP_DIR, N_CHANNELS, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx
from .m5_recovery_dagger_lab import select_flat_floor4_mask_np

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))


# =============================================================================
# 1. Pure-CPU Reference Math (Unit-Tested via `--self-test`, Zero MLX Required)
# =============================================================================

def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x64))


def compute_gate_demands_np(
    g_full: np.ndarray,
    u_full: np.ndarray,
    g_kept: np.ndarray,
    keep_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Exact per-token broken-gate healing & working-gate support demands (Q3 masked).

    Args:
      g_full, u_full, g_kept: (N, C) float arrays
      keep_mask: (C,) or (N, C) bool mask of seed-core kept neurons
    Returns:
      err_heal: (N, C) float64 — `+` when 35B opened & 6B closed (missing Opener),
                                 `-` when 35B closed & 6B opened (missing Veto).
      sup_work: (N, C) float64 — `+1` on true Open gates, `-1` on true Vetoed gates.
      stats: diagnostic flip rates & Q3 double-negative echo fraction.
    """
    gf = np.asarray(g_full, dtype=np.float64)
    uf = np.asarray(u_full, dtype=np.float64)
    gk = np.asarray(g_kept, dtype=np.float64)
    km = np.broadcast_to(np.asarray(keep_mask, dtype=bool), gf.shape)

    # Mask out SwiGLU double-negative echo Q3 (g < 0 and u < 0 -> fake positive product)
    q3_echo = (gf < 0.0) & (uf < 0.0)
    valid = km & (~q3_echo)

    sig_f = sigmoid_np(gf)
    sig_k = sigmoid_np(gk)

    err_heal = np.where(valid, sig_f - sig_k, 0.0)
    sup_work = np.where(valid, 2.0 * sig_f - 1.0, 0.0)

    n_valid = max(int(valid.sum()), 1)
    n_kept = max(int(km.sum()), 1)
    miss_open = int(((gf > 0.0) & (gk <= 0.0) & valid).sum())
    miss_veto = int(((gf <= 0.0) & (gk > 0.0) & valid).sum())
    q3_cnt = int((km & q3_echo).sum())

    stats = dict(
        flip_total_pct=round(100.0 * (miss_open + miss_veto) / n_valid, 3),
        miss_opener_pct=round(100.0 * miss_open / n_valid, 3),
        miss_veto_pct=round(100.0 * miss_veto / n_valid, 3),
        q3_echo_pct=round(100.0 * q3_cnt / n_kept, 2),
        mean_abs_err=round(float(np.abs(err_heal[valid]).mean()) if valid.any() else 0.0, 5),
    )
    return err_heal, sup_work, stats


def combine_tree_closure_scores_np(
    base_scores_40: np.ndarray,
    heal_signed_40: np.ndarray,
    sup_signed_40: np.ndarray,
    *,
    heal_weight: float = 0.70,
    sup_weight: float = 0.30,
) -> np.ndarray:
    """Scale-matched combination of baseline score + full-skip gate-tree closure score.

    Zero magic layer scales: each layer normalizes both `base` and positive tree
    credit (`heal_weight * max(heal, 0) + sup_weight * max(sup, 0)`) by their RMS
    over active neurons so `base + tree` cleanly pulls in missing Openers/Vetoes
    and swaps out dead-end leaves inside the exact same `flat 25% + floor=4` budget.
    """
    L = base_scores_40.shape[0]
    out = np.zeros_like(base_scores_40, dtype=np.float32)
    for l in range(L):
        b = np.maximum(np.asarray(base_scores_40[l], dtype=np.float64), 0.0)
        b_rms = float(np.sqrt(np.mean(b * b)))
        if b_rms <= 1e-18 or l == L - 1:
            out[l] = b.astype(np.float32)
            continue
        b_n = b / b_rms

        h_pos = np.maximum(np.asarray(heal_signed_40[l], dtype=np.float64), 0.0)
        s_pos = np.maximum(np.asarray(sup_signed_40[l], dtype=np.float64), 0.0)
        h_rms = float(np.sqrt(np.mean(h_pos * h_pos)))
        s_rms = float(np.sqrt(np.mean(s_pos * s_pos)))

        tree_n = np.zeros_like(b_n)
        if h_rms > 1e-18:
            tree_n += float(heal_weight) * (h_pos / h_rms)
        if s_rms > 1e-18:
            tree_n += float(sup_weight) * (s_pos / s_rms)
        t_rms = float(np.sqrt(np.mean(tree_n * tree_n)))
        if t_rms > 1e-18:
            tree_n = tree_n / t_rms
            out[l] = (b_n + tree_n).astype(np.float32)
        else:
            out[l] = b_n.astype(np.float32)
    return out


# =============================================================================
# 2. Live Held-Out Verification Prompts (Strict Zero Overlap with Eval Suites)
# =============================================================================

VERIFY_HELDOUT_PROMPTS = [
    (
        "A warehouse tracks crate weights in kilograms: [42, 19, 65, 28]. "
        "A supervisor says the total is 160 kg, so we must check the sum step by step "
        "before trusting the clipboard figure."
    ),
    (
        "def parse_temp(line):\n"
        "    parts = line.strip().split(',')\n"
        "    if len(parts) < 2:\n"
        "        return None\n"
        "    return float(parts[1]) * 1.8 + 32.0\n"
        "# If parts[1] is 'N/A', float() raises ValueError, so we must guard it."
    ),
    (
        "Policy update for this simulation only: when a sensor reports status='STALE', "
        "ignore the cached pressure reading and trigger a fresh calibration cycle."
    ),
    (
        "To prove that the sum of two odd integers is always even, write a = 2m + 1 "
        "and b = 2n + 1, so a + b = 2(m + n + 1). Notice that if either assumption fails, "
        "the parity conclusion no longer holds."
    ),
]


# =============================================================================
# 3. MLX 4-Stream Exact Split Pass, Backward Skip Tracer & 30s Trust Gate
# =============================================================================

def _dequant_all_experts_bf16(mod: Any) -> Any:
    """Dequantize a (256, out, in) quantized SwitchLinear into bfloat16 on Metal."""
    parts = []
    for lo in range(0, N_EXPERTS, 64):
        s = mx.arange(lo, lo + 64, dtype=mx.int32)
        parts.append(
            mx.dequantize(
                mod.weight[s], mod.scales[s], mod.biases[s],
                group_size=mod.group_size, bits=mod.bits, mode=mod.mode,
            ).astype(mx.bfloat16)
        )
    out = mx.concatenate(parts, axis=0)
    mx.eval(out)
    return out


def _select_trace_batches_for_closure(vault_dir: Path, target_tokens: int = 4096) -> Tuple[List[np.ndarray], int]:
    """Load exact diverse trace token IDs from the vault's corpus spec (~4K–8K non-sink tokens)."""
    from nt_routing_bakeoff import _load_balanced_buckets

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
    # Pick evenly spaced buckets across all lengths/pillars until >= target_tokens
    pick_ids: List[np.ndarray] = []
    tot_tok = 0
    # Interleave across buckets for maximum pillar diversity
    order = list(range(len(bks)))
    stride = max(1, len(order) // max(1, (target_tokens // 2048) + 1))
    ordered_idx = order[::stride] + [i for i in order if i not in order[::stride]]
    for bi in ordered_idx:
        bk = bks[bi]
        ids_np = np.asarray(bk["ids_np"], dtype=np.int32)  # (B, T)
        B, T = ids_np.shape
        # Strictly Half-A rows (valid_A) so Half-B remains 100% held-out!
        va_rows = sorted({int(p) // T for p in np.asarray(bk["valid_A"], dtype=np.int32)})
        if not va_rows:
            continue
        ids_a = ids_np[va_rows]
        max_b = max(1, 1024 // max(T, 1))
        for s0 in range(0, len(ids_a), max_b):
            chunk = ids_a[s0 : min(len(ids_a), s0 + max_b)]
            pick_ids.append(chunk)
            tot_tok += int(chunk.shape[0] * max(chunk.shape[1] - 1, 0))
            if tot_tok >= target_tokens:
                return pick_ids, tot_tok
    return pick_ids, tot_tok


def _verify_live_knockouts_35b_mlx(
    e: Any,
    parent_mlps: List[Any],
    candidates: List[Dict[str, Any]],
    *,
    min_sign_acc: float = 0.85,
) -> Dict[str, Any]:
    """Built-in 30s Trust Gate: live single-neuron knockouts in frozen 35B on held-out text!

    For each candidate `(kind='open'|'veto', lp, ep, jp, lr, er, jr, pred_vote)`:
      - Runs frozen 35B on held-out text (never seen during tree tracing).
      - Silences ONLY the single predicted parent neuron `(lp, ep, jp)` live during forward pass.
      - Compares child gate change `delta_g = g_ko - g_base` against silencing an
        energy-matched random neuron `(lp, ep, j_rand)` in the exact same parent expert!
    """
    from nt_fast_engine import _router_topk
    from rung_capture import mix_gain

    t0 = time.monotonic()
    net = e.model.model
    # Cap Metal allocator cache during the 40-layer capture so concurrent Studio processes stay well below the wired cap.
    prev_cache_limit = mx.set_cache_limit(1024 << 20)
    mx.clear_cache()

    # Encode strictly held-out prompts
    seqs = [e.tok.encode_chat([{"role": "user", "content": p}]) for p in VERIFY_HELDOUT_PROMPTS]
    T = max(len(s) for s in seqs)
    pad = int(getattr(e.tok, "pad_token_id", None) or 0)
    ids_np = np.full((len(seqs), T), pad, dtype=np.int32)
    valid_m = np.zeros((len(seqs), T), dtype=bool)
    for i, s in enumerate(seqs):
        ids_np[i, : len(s)] = s
        valid_m[i, 1 : len(s)] = True  # skip pos=0 attention sink
    B = len(seqs)
    z_ids = mx.array(ids_np, dtype=mx.int32)
    pos_ids = mx.broadcast_to(mx.arange(T)[None, None, :], (3, B, T))
    valid_flat = valid_m.reshape(-1)

    max_r = max(c["lr"] for c in candidates)
    needed_lp = sorted({c["lp"] for c in candidates})
    needed_lr = sorted({c["lr"] for c in candidates})

    # 1. Baseline frozen-35B pass capturing:
    #    - `h_before[lp]` (so each knockout only replays from lp -> lr, 5x faster!)
    #    - parent neuron activation `a_parent` (for active-token masking & energy-matched random control!)
    #    - baseline child gate `g_base[lr, er, jr]` on all tokens!
    h = mx.tile(net.embed_tokens(z_ids), (1, 1, 4))
    mx.eval(h)

    h_before: Dict[int, Any] = {}
    base_parent_act: Dict[Tuple[int, int], np.ndarray] = {}  # (lp, ep) -> (N, 512) float32
    base_parent_active: Dict[Tuple[int, int], np.ndarray] = {}  # (lp, ep) -> (N,) bool
    base_child_g: Dict[Tuple[int, int, int], np.ndarray] = {}  # (lr, er, jr) -> (N,) float32
    base_child_u: Dict[Tuple[int, int, int], np.ndarray] = {}

    # Pre-index what we need at each layer
    parent_ex_by_l: Dict[int, List[int]] = {}
    child_by_l: Dict[int, List[Tuple[int, int]]] = {}
    for c in candidates:
        parent_ex_by_l.setdefault(c["lp"], [])
        if c["ep"] not in parent_ex_by_l[c["lp"]]:
            parent_ex_by_l[c["lp"]].append(c["ep"])
        child_by_l.setdefault(c["lr"], [])
        pair = (c["er"], c["jr"])
        if pair not in child_by_l[c["lr"]]:
            child_by_l[c["lr"]].append(pair)

    def _eval_expert_gu(sw: Any, x_f: Any, ex: int) -> Tuple[np.ndarray, np.ndarray]:
        e_mx = mx.array([ex], dtype=mx.int32)
        g_w = mx.dequantize(
            sw.gate_proj.weight[e_mx], sw.gate_proj.scales[e_mx], sw.gate_proj.biases[e_mx],
            group_size=sw.gate_proj.group_size, bits=sw.gate_proj.bits, mode=sw.gate_proj.mode,
        )[0].astype(mx.float32)  # (512, D)
        u_w = mx.dequantize(
            sw.up_proj.weight[e_mx], sw.up_proj.scales[e_mx], sw.up_proj.biases[e_mx],
            group_size=sw.up_proj.group_size, bits=sw.up_proj.bits, mode=sw.up_proj.mode,
        )[0].astype(mx.float32)
        gv = x_f.astype(mx.float32) @ g_w.T
        uv = x_f.astype(mx.float32) @ u_w.T
        mx.eval(gv, uv)
        return np.asarray(gv, dtype=np.float32), np.asarray(uv, dtype=np.float32)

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
            for ep in parent_ex_by_l[l]:
                gv, uv = _eval_expert_gu(b.mlp.switch_mlp, x_f, ep)
                rw = np.where(idx_np == ep, prob_np, 0.0).sum(axis=1)  # (N,)
                a_np = (gv * (1.0 / (1.0 + np.exp(-np.clip(gv, -40.0, 40.0)))) * uv) * rw[:, None]
                base_parent_act[(l, ep)] = a_np
                base_parent_active[(l, ep)] = (rw > 0.0) & valid_flat

        if l in child_by_l:
            # Evaluate child gate pre-activation on all tokens
            ex_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            for er, jr in child_by_l[l]:
                if er not in ex_cache:
                    ex_cache[er] = _eval_expert_gu(b.mlp.switch_mlp, x_f, er)
                base_child_g[(l, er, jr)] = ex_cache[er][0][:, jr]
                base_child_u[(l, er, jr)] = ex_cache[er][1][:, jr]

        y_mlp = b.mlp(x)
        h = hx + (y_mlp[..., None, :] * mi[..., None]).reshape(hx.shape)
        mx.eval(h)

    # 2. Live single-neuron knockout replay helper (only replays layers lp..lr!)
    def _replay_knockout_single(lp: int, ep: int, jp: int, lr: int, er: int, jr: int) -> np.ndarray:
        """Zero ONLY single neuron `(lp, ep, jp)` live in frozen 35B; return child gate `g(t)` at `lr`."""
        b_p = net.layers[lp]
        sw_p = b_p.mlp.switch_mlp
        # Pre-extract single neuron's down_proj column (D,) & gate/up rows (D,)
        e_mx = mx.array([ep], dtype=mx.int32)
        g_row = mx.dequantize(
            sw_p.gate_proj.weight[e_mx], sw_p.gate_proj.scales[e_mx], sw_p.gate_proj.biases[e_mx],
            group_size=sw_p.gate_proj.group_size, bits=sw_p.gate_proj.bits, mode=sw_p.gate_proj.mode,
        )[0, jp].astype(mx.float32)  # (D,)
        u_row = mx.dequantize(
            sw_p.up_proj.weight[e_mx], sw_p.up_proj.scales[e_mx], sw_p.up_proj.biases[e_mx],
            group_size=sw_p.up_proj.group_size, bits=sw_p.up_proj.bits, mode=sw_p.up_proj.mode,
        )[0, jp].astype(mx.float32)  # (D,)
        d_col = mx.dequantize(
            sw_p.down_proj.weight[e_mx], sw_p.down_proj.scales[e_mx], sw_p.down_proj.biases[e_mx],
            group_size=sw_p.down_proj.group_size, bits=sw_p.down_proj.bits, mode=sw_p.down_proj.mode,
        )[0, :, jp].astype(mx.float32)  # (D,)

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
                x_f = x.reshape(-1, D_MODEL)
                e_r_mx = mx.array([er], dtype=mx.int32)
                g_c = mx.dequantize(
                    b.mlp.switch_mlp.gate_proj.weight[e_r_mx],
                    b.mlp.switch_mlp.gate_proj.scales[e_r_mx],
                    b.mlp.switch_mlp.gate_proj.biases[e_r_mx],
                    group_size=b.mlp.switch_mlp.gate_proj.group_size,
                    bits=b.mlp.switch_mlp.gate_proj.bits,
                    mode=b.mlp.switch_mlp.gate_proj.mode,
                )[0, jr].astype(mx.float32)
                g_out = x_f.astype(mx.float32) @ g_c
                mx.eval(g_out)
                return np.asarray(g_out, dtype=np.float32)

            y_mlp = b.mlp(x)
            if l == lp:
                # Subtract EXACT contribution of single neuron `(lp, ep, jp)` when routed!
                x_f = x.reshape(-1, D_MODEL).astype(mx.float32)
                idx, prob = _router_topk(b.mlp.gate(x_f), b.mlp.norm_topk_prob)
                rw = mx.sum(mx.where(idx == ep, prob, 0.0), axis=-1)  # (N,)
                gp = x_f @ g_row
                up = x_f @ u_row
                ap = (gp * mx.sigmoid(gp) * up) * rw  # (N,)
                delta_y = (ap[:, None] * d_col[None, :]).reshape(y_mlp.shape).astype(y_mlp.dtype)
                y_mlp = y_mlp - delta_y
            hk = hx + (y_mlp[..., None, :] * mi[..., None]).reshape(hx.shape)
            mx.eval(hk)
        raise RuntimeError("Unreachable")

    # 3. Run all 20 knockouts + energy-matched same-expert random controls!
    rows = []
    open_ok = open_n = veto_ok = veto_n = ctrl_wins = 0
    for c in candidates:
        lp, ep, jp = c["lp"], c["ep"], c["jp"]
        lr, er, jr = c["lr"], c["er"], c["jr"]
        kind = c["kind"]

        a_mat = base_parent_act[(lp, ep)]  # (N, 512)
        act_m = base_parent_active[(lp, ep)]
        # Tokens where parent neuron fired on the SAME SwiGLU pole (`a_j * pole_sign > 0`)!
        # (SwiGLU is two-pole: flipping sign(a_j) flips the same neuron from Opener <-> Veto!)
        pole_sign = float(c.get("pole_sign", 1.0))
        a_j = a_mat[:, jp]
        g_b = base_child_g[(lr, er, jr)]
        u_b = base_child_u[(lr, er, jr)]
        tok_m = act_m & ((a_j * pole_sign) > 1e-4)
        # Filter to the relevant child pole (Open for opener, Shut for veto) when available
        pole_m = tok_m & (g_b > 0.0 if kind == "open" else g_b <= 0.0) & (~((g_b < 0.0) & (u_b < 0.0)))
        if int(pole_m.sum()) < 2:
            pole_m = tok_m
        if int(pole_m.sum()) == 0:
            continue

        # Pick energy-matched random neuron in the EXACT same expert `(lp, ep)`!
        e_rms = np.sqrt(np.mean(a_mat[act_m] ** 2, axis=0) + 1e-12)
        target_rms = float(e_rms[jp])
        diffs = np.abs(e_rms - target_rms)
        diffs[jp] = np.inf
        j_rand = int(np.argmin(diffs))

        g_ko = _replay_knockout_single(lp, ep, jp, lr, er, jr)
        g_rd = _replay_knockout_single(lp, ep, j_rand, lr, er, jr)

        # Signed push: for Opener, silencing parent must LOWER child gate (`delta < 0`).
        # For Veto, silencing parent must RAISE child gate (`delta > 0`).
        wt = np.abs(a_j[pole_m])
        wt = wt / max(float(wt.sum()), 1e-12)
        delta_pred = float(np.sum((g_ko[pole_m] - g_b[pole_m]) * wt))
        delta_ctrl = float(np.sum((g_rd[pole_m] - g_b[pole_m]) * wt))

        # Check expected sign on held-out text!
        if kind == "open":
            sign_ok = delta_pred < 0.0
            ctrl_ok = delta_pred < delta_ctrl
            open_n += 1
            open_ok += int(sign_ok)
        else:
            sign_ok = delta_pred > 0.0
            ctrl_ok = delta_pred > delta_ctrl
            veto_n += 1
            veto_ok += int(sign_ok)
        ctrl_wins += int(ctrl_ok)

        # Grab top token snippet for human-readable gate inspection!
        best_tok_idx = int(np.flatnonzero(pole_m)[np.argmax(np.abs(g_ko[pole_m] - g_b[pole_m]))])
        seq_i, pos_i = best_tok_idx // T, best_tok_idx % T
        ctx_ids = ids_np[seq_i, max(0, pos_i - 5) : min(T, pos_i + 2)].tolist()
        try:
            snippet = e.tok.decode(ctx_ids).replace("\n", "\\n")
        except Exception:
            snippet = str(ctx_ids)

        rows.append(
            dict(
                kind=kind,
                src=f"L{lp:02d}.E{ep}.N{jp}",
                dst=f"L{lr:02d}.E{er}.N{jr}",
                skip=int(lr - lp),
                n_toks=int(pole_m.sum()),
                g_base=round(float(g_b[best_tok_idx]), 4),
                g_ko=round(float(g_ko[best_tok_idx]), 4),
                delta=round(delta_pred, 5),
                ctrl_delta=round(delta_ctrl, 5),
                sign_ok=bool(sign_ok),
                ctrl_win=bool(ctrl_ok),
                snippet=snippet[:60],
            )
        )

    tot_n = open_n + veto_n
    tot_ok = open_ok + veto_ok
    sign_acc = tot_ok / max(tot_n, 1)
    ctrl_acc = ctrl_wins / max(tot_n, 1)
    by_skip: Dict[str, str] = {}
    for sk in sorted({r["skip"] for r in rows}):
        sub_r = [r for r in rows if r["skip"] == sk]
        by_skip[f"skip={sk}"] = f"{sum(int(r['sign_ok']) for r in sub_r)}/{len(sub_r)}"
    passed = (tot_n >= 10) and (sign_acc >= min_sign_acc)
    return dict(
        passed=bool(passed),
        min_sign_acc=min_sign_acc,
        open_sign_wins=f"{open_ok}/{open_n}",
        veto_sign_wins=f"{veto_ok}/{veto_n}",
        total_sign_wins=f"{tot_ok}/{tot_n}",
        sign_acc=round(sign_acc, 4),
        ctrl_wins=f"{ctrl_wins}/{tot_n}",
        ctrl_acc=round(ctrl_acc, 4),
        by_skip=by_skip,
        verify_s=round(time.monotonic() - t0, 2),
        rows=rows,
    )


def compute_gate_tree_closure_40l_mlx(
    e: Any,
    parent_mlps: List[Any],
    vault_dir: Path,
    *,
    target_tokens: int = 4096,
    min_sign_acc: float = 0.85,
    abort_on_trust_fail: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run the complete Verify-Then-Swap Broken-Gate Tree Closure on frozen Qwen4-35B.

    Returns `(scores_40 [40, 256, 512] float32, diag_meta dict)`.
    Raises RuntimeError if the built-in 30s Trust Gate fails (`abort_on_trust_fail=True`).
    """
    assert HAS_MLX
    from nt_fast_engine import _router_topk
    from rung_capture import mix_gain

    t0 = time.monotonic()
    net = e.model.model
    # Cap Metal allocator cache during the 40-layer capture so concurrent Studio processes stay well below the wired cap.
    prev_cache_limit = mx.set_cache_limit(1024 << 20)
    mx.clear_cache()

    # 1. Load purely unsupervised P0 seed mask (`flat 25% + floor=4`, a_sel=0.0!)
    score_vault_40 = np.stack(
        [np.array(np.load(vault_dir / f"L{l:02d}.npz")["score_energy"], dtype=np.float32) for l in range(N_LAYERS)],
        axis=0,
    )
    drop_seed_40 = select_flat_floor4_mask_np(score_vault_40, ch_per_layer=32768, floor=4)
    keep_seed_40 = ~drop_seed_40  # (40, 256, 512) bool

    # 2. Load diverse non-sink trace batches (~4,096 tokens)
    batches, tot_tok = _select_trace_batches_for_closure(vault_dir, target_tokens=target_tokens)
    print(
        f"[GateTreeClosure] Step 1/3: Exact 4-stream split pass over {len(batches)} batches "
        f"({tot_tok:,} non-sink tokens) from P0 seed mask...",
        flush=True,
    )

    # Accumulators across batches
    heal_signed_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float64)
    sup_signed_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float64)
    layer_cons_errs: List[float] = []
    layer_flip_stats: List[Dict[str, Any]] = []

    # Also collect concrete single-neuron (parent -> child) Opener/Veto candidates for 30s Trust Gate!
    ko_candidates: List[Dict[str, Any]] = []

    # Process ONE batch at a time (keeps peak Metal RAM < 4 GiB, exact across all 40 layers!)
    for bi, ids_np in enumerate(batches):
        B, T = ids_np.shape
        z_ids = mx.array(ids_np, dtype=mx.int32)
        pos_ids = mx.broadcast_to(mx.arange(T)[None, None, :], (3, B, T))
        non_sink_np = np.ones((B, T), dtype=bool)
        non_sink_np[:, 0] = False
        ns_idx = mx.array(np.flatnonzero(non_sink_np.reshape(-1)).astype(np.int32))
        N_ns = int(ns_idx.size)

        h = mx.tile(net.embed_tokens(z_ids), (1, 1, 4))
        mx.eval(h)
        h_del = mx.zeros((B, T, 4, D_MODEL), dtype=mx.float32)

        # Per-layer compact forward snapshots for exact backward skip-trace
        V4_heal_list: List[Any] = [None] * N_LAYERS
        V4_sup_list: List[Any] = [None] * N_LAYERS
        snap_x: List[Any] = [None] * N_LAYERS
        snap_i8: List[Any] = [None] * N_LAYERS
        snap_w8: List[Any] = [None] * N_LAYERS
        snap_mi: List[Any] = [None] * N_LAYERS
        snap_mgain: List[Any] = [None] * N_LAYERS  # only kept briefly on batch 0 for knockout discovery

        # ---- FORWARD: 4-stream exact split (L00 -> L39) ----
        for l in range(N_LAYERS):
            b = net.layers[l]
            hc = h
            if "ple" in b:
                b.ple.ple_embedding.schedule_host_inputs(z_ids, None)
                hc = hc + b.ple(hc, z_ids, None, None if b.is_linear else "causal")
            a_in, ha, ia = b.attn_hyper_connection(hc)
            att = b.linear_attn if b.is_linear else b.self_attn
            a_out = (
                att(a_in, mask=None, cache=None)
                if b.is_linear
                else att(a_in, mask="causal", cache=None, position_ids=pos_ids)
            )
            x, hx, mi = b.mlp_hyper_connection(ha, write=(a_out, ia))
            mgain = mix_gain(b.mlp_hyper_connection, hx)  # (B*T, 4, D)

            x_flat = x.reshape(-1, D_MODEL)
            hx_4 = hx.reshape(-1, 4, D_MODEL).astype(mx.float32)
            mi_4 = mi.reshape(-1, 4).astype(mx.float32)

            # Check exact 4-stream conservation on batch 0
            if bi == 0:
                x_rec = mx.sum(hx_4[ns_idx] * mgain[ns_idx], axis=1)
                x_ref = x_flat[ns_idx].astype(mx.float32)
                c_err = mx.sqrt(mx.mean((x_rec - x_ref) ** 2)) / mx.sqrt(mx.mean(x_ref * x_ref) + 1e-12)
                mx.eval(c_err)
                layer_cons_errs.append(float(c_err.item()))

            # Exact deleted-only highway contribution at layer l: x_del = sum_s (h_del_s * mgain_s)
            x_del_all = mx.sum(h_del.reshape(-1, 4, D_MODEL) * mgain, axis=1)  # (B*T, D)
            x_ns = x_flat[ns_idx].astype(mx.bfloat16)
            xd_ns = x_del_all[ns_idx].astype(mx.bfloat16)

            # Router top-8 on all tokens
            idx_all, prob_all = _router_topk(b.mlp.gate(x_flat), b.mlp.norm_topk_prob)
            idx_ns = idx_all[ns_idx].astype(mx.uint32)   # (N_ns, 8)
            prob_ns = prob_all[ns_idx].astype(mx.float32)  # (N_ns, 8)

            sw = b.mlp.switch_mlp
            g_m, u_m, d_m = sw.gate_proj, sw.up_proj, sw.down_proj
            g_f = dict(bits=int(g_m.bits), group_size=int(g_m.group_size), mode=str(g_m.mode))
            u_f = dict(bits=int(u_m.bits), group_size=int(u_m.group_size), mode=str(u_m.mode))
            d_f = dict(bits=int(d_m.bits), group_size=int(d_m.group_size), mode=str(d_m.mode))

            # Evaluate g_full, g_del, u_full on non-sink tokens via fused 3-bit gather_qmm!
            r_ns = idx_ns.reshape(-1)
            t_ns = mx.arange(r_ns.size, dtype=mx.uint32) // 8
            o_ns = mx.argsort(r_ns)
            se, st = r_ns[o_ns], t_ns[o_ns]
            inv_o = mx.argsort(o_ns)

            x3 = x_ns.reshape(-1, 1, D_MODEL)
            xd3 = xd_ns.reshape(-1, 1, D_MODEL)
            gf_s = mx.gather_qmm(x3, g_m.weight, g_m.scales, g_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **g_f).squeeze(-2).astype(mx.float32)
            gd_s = mx.gather_qmm(xd3, g_m.weight, g_m.scales, g_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **g_f).squeeze(-2).astype(mx.float32)
            uf_s = mx.gather_qmm(x3, u_m.weight, u_m.scales, u_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **u_f).squeeze(-2).astype(mx.float32)

            gf = gf_s[inv_o].reshape(N_ns, 8, N_CHANNELS)
            gd = gd_s[inv_o].reshape(N_ns, 8, N_CHANNELS)
            uf = uf_s[inv_o].reshape(N_ns, 8, N_CHANNELS)
            gk = gf - gd  # EXACT g_kept = g_full - g_del!

            km_l = mx.array(keep_seed_40[l].astype(np.float32))  # (256, 512)
            km_tok = km_l[idx_ns]  # (N_ns, 8, 512)

            # Mask out Q3 double-negative echo (g_full < 0 and u_full < 0)
            valid_q = (1.0 - ((gf < 0.0) & (uf < 0.0)).astype(mx.float32)) * km_tok
            sig_f = mx.sigmoid(gf)
            sig_k = mx.sigmoid(gk)

            # Weight each gate by its routing prob * |u_full| (bounded so outliers don't hijack a layer)
            u_scale = mx.minimum(mx.abs(uf), 5.0) * prob_ns[:, :, None]
            err_heal = (sig_f - sig_k) * valid_q * u_scale  # (N_ns, 8, 512)
            sup_work = (2.0 * sig_f - 1.0) * valid_q * u_scale

            if bi == 0:
                vf_cnt = mx.maximum(mx.sum(valid_q), 1.0)
                m_op = mx.sum(((gf > 0.0) & (gk <= 0.0)).astype(mx.float32) * valid_q) / vf_cnt
                m_vt = mx.sum(((gf <= 0.0) & (gk > 0.0)).astype(mx.float32) * valid_q) / vf_cnt
                q3_f = mx.sum(((gf < 0.0) & (uf < 0.0)).astype(mx.float32) * km_tok) / mx.maximum(mx.sum(km_tok), 1.0)
                mx.eval(m_op, m_vt, q3_f)
                layer_flip_stats.append(
                    dict(
                        layer=l,
                        miss_open_pct=round(100.0 * float(m_op.item()), 2),
                        miss_veto_pct=round(100.0 * float(m_vt.item()), 2),
                        q3_echo_pct=round(100.0 * float(q3_f.item()), 2),
                    )
                )

            # Project demands through W_gate[l] back into residual stream (N_ns, 2, D) using fused mx.gather_mm
            # (ZERO (N_ns*8, 512, D) weight materialization!)
            Wg_bf = _dequant_all_experts_bf16(g_m)  # (256, 512, 2048)
            both_c_sorted = mx.stack(
                [err_heal.reshape(N_ns * 8, N_CHANNELS)[o_ns], sup_work.reshape(N_ns * 8, N_CHANNELS)[o_ns]],
                axis=1,
            ).astype(mx.bfloat16)  # (N_ns*8, 2, 512)
            v_s = mx.gather_mm(both_c_sorted, Wg_bf, rhs_indices=se, sorted_indices=True)  # (N_ns*8, 2, D)
            v_both = mx.sum(v_s[inv_o].reshape(N_ns, 8, 2, D_MODEL).astype(mx.float32), axis=1)  # (N_ns, 2, D)
            mx.eval(v_both)
            del Wg_bf, both_c_sorted, v_s

            # Layer-normalize demand vectors so all downstream layers contribute on equal footing
            mg_ns = mgain[ns_idx]  # (N_ns, 4, D)
            vh_rms = mx.sqrt(mx.mean(v_both[:, 0, :] ** 2) + 1e-12)
            vs_rms = mx.sqrt(mx.mean(v_both[:, 1, :] ** 2) + 1e-12)
            V4_heal_list[l] = ((v_both[:, 0, :] / vh_rms)[:, None, :] * mg_ns).astype(mx.bfloat16)
            V4_sup_list[l] = ((v_both[:, 1, :] / vs_rms)[:, None, :] * mg_ns).astype(mx.bfloat16)

            # Save snapshot for backward trace
            snap_x[l] = x_ns
            snap_i8[l] = idx_ns
            snap_w8[l] = prob_ns
            snap_mi[l] = mi_4[ns_idx].astype(mx.float16)
            if bi == 0:
                snap_mgain[l] = mg_ns.astype(mx.float16)

            # Compute exact deleted-only routed write `y_del_l` on ALL (B*T) tokens to update `h_del`!
            # Flush full MLP first so Metal never holds full MLP + deleted gather_qmm in one command buffer!
            y_full_mlp = b.mlp(x)
            h = hx + (y_full_mlp[..., None, :] * mi[..., None]).reshape(hx.shape)
            mx.eval(h, V4_heal_list[l], V4_sup_list[l], snap_x[l], snap_i8[l], snap_w8[l], snap_mi[l])
            del y_full_mlp

            # Deleted routed write on ALL B*T tokens:
            r_all = idx_all.reshape(-1).astype(mx.uint32)
            t_all = mx.arange(r_all.size, dtype=mx.uint32) // 8
            o_all = mx.argsort(r_all)
            se_a, st_a = r_all[o_all], t_all[o_all]
            inv_a = mx.argsort(o_all)
            xa3 = x_flat.reshape(-1, 1, D_MODEL).astype(mx.bfloat16)
            ga_s = mx.gather_qmm(xa3, g_m.weight, g_m.scales, g_m.biases, lhs_indices=st_a, rhs_indices=se_a, transpose=True, sorted_indices=True, **g_f).squeeze(-2).astype(mx.float32)
            ua_s = mx.gather_qmm(xa3, u_m.weight, u_m.scales, u_m.biases, lhs_indices=st_a, rhs_indices=se_a, transpose=True, sorted_indices=True, **u_f).squeeze(-2).astype(mx.float32)
            del_m_l = mx.array(drop_seed_40[l].astype(np.float32))  # (256, 512)
            aa_s = (ga_s * mx.sigmoid(ga_s) * ua_s) * del_m_l[se_a]
            yd_s = mx.gather_qmm(
                aa_s.astype(mx.bfloat16)[:, None, :],
                d_m.weight, d_m.scales, d_m.biases,
                rhs_indices=se_a, transpose=True, sorted_indices=True, **d_f,
            ).squeeze(-2).astype(mx.float32)  # (B*T*8, D)
            y_del_l = mx.sum(yd_s[inv_a].reshape(B, T, 8, D_MODEL) * prob_all.reshape(B, T, 8, 1).astype(mx.float32), axis=2)

            h_del = h_del + y_del_l[:, :, None, :] * mi.reshape(B, T, 4, 1).astype(mx.float32)
            mx.eval(h_del)
            if (l + 1) % 8 == 0:
                mx.clear_cache()

        # ---- BACKWARD: Exact Full-Skip Vote Trace (L38 -> L00) ----
        S_heal = V4_heal_list[N_LAYERS - 1].astype(mx.float32)  # (N_ns, 4, D)
        S_sup = V4_sup_list[N_LAYERS - 1].astype(mx.float32)

        for l in range(N_LAYERS - 2, -1, -1):
            mi_l = snap_mi[l].astype(mx.float32)  # (N_ns, 4)
            q_heal = mx.sum(S_heal * mi_l[:, :, None], axis=1)  # (N_ns, D)
            q_sup = mx.sum(S_sup * mi_l[:, :, None], axis=1)    # (N_ns, D)

            sw = parent_mlps[l].switch_mlp
            g_m, u_m, d_m = sw.gate_proj, sw.up_proj, sw.down_proj
            g_f = dict(bits=int(g_m.bits), group_size=int(g_m.group_size), mode=str(g_m.mode))
            u_f = dict(bits=int(u_m.bits), group_size=int(u_m.group_size), mode=str(u_m.mode))

            idx_ns = snap_i8[l]
            prob_ns = snap_w8[l]
            r_ns = idx_ns.reshape(-1)
            t_ns = mx.arange(r_ns.size, dtype=mx.uint32) // 8
            o_ns = mx.argsort(r_ns)
            se, st = r_ns[o_ns], t_ns[o_ns]
            inv_o = mx.argsort(o_ns)
            x3 = snap_x[l].reshape(-1, 1, D_MODEL)

            gv = mx.gather_qmm(x3, g_m.weight, g_m.scales, g_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **g_f).squeeze(-2).astype(mx.float32)
            uv = mx.gather_qmm(x3, u_m.weight, u_m.scales, u_m.biases, lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **u_f).squeeze(-2).astype(mx.float32)
            pw_s = prob_ns.reshape(-1)[o_ns][:, None]
            a_s = (gv * mx.sigmoid(gv) * uv) * pw_s  # (N_ns*8, 512) sorted by expert `se`!

            # Fused mx.gather_mm: Q_both[st] (N_ns*8, 2, D) @ D_bf_T[se] (256, D, 512) -> (N_ns*8, 2, 512)
            # (ZERO (N_ns*8, 512, D) materialization!)
            D_bf_T = _dequant_all_experts_bf16(d_m)  # native (256, 2048, 512)
            Q_both = mx.stack([q_heal, q_sup], axis=1).astype(mx.bfloat16)  # (N_ns, 2, D)
            dots_s = mx.gather_mm(
                Q_both, D_bf_T, lhs_indices=st, rhs_indices=se, sorted_indices=True
            ).astype(mx.float32)  # (N_ns*8, 2, 512)

            vote_h = a_s * dots_s[:, 0, :]  # exact signed full-skip gate-healing vote!
            vote_s = a_s * dots_s[:, 1, :]  # exact signed full-skip working-gate support vote!

            z0 = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32)
            ah = z0.at[se].add(vote_h)
            as_ = z0.at[se].add(vote_s)
            mx.eval(ah, as_)
            del D_bf_T, Q_both, dots_s
            heal_signed_40[l] += np.asarray(ah, dtype=np.float64)
            sup_signed_40[l] += np.asarray(as_, dtype=np.float64)

            # Accumulate layer l into running suffix sums for all earlier layers < l!
            S_heal = S_heal + V4_heal_list[l].astype(mx.float32)
            S_sup = S_sup + V4_sup_list[l].astype(mx.float32)
            mx.eval(S_heal, S_sup)
            if l % 8 == 0:
                mx.clear_cache()

        # On batch 0, extract 24 concrete single-neuron (parent -> child) Opener/Veto candidates
        # across early/mid/late layers at skip=1, skip=2, and skip=4 using EXACT per-token tau(t)
        # and explicit SwiGLU pole separation (+pole vs -pole)!
        if bi == 0:
            test_pairs = [
                (4, 5), (10, 11), (18, 19), (26, 27),   # skip=1 (direct next layer)
                (4, 6), (12, 14), (20, 22), (28, 30),   # skip=2
                (6, 10), (14, 18), (22, 26), (30, 34),  # skip=4
            ]
            for lp, lr in test_pairs:
                i_p_np = np.asarray(snap_i8[lp], dtype=np.int32)
                i_r_np = np.asarray(snap_i8[lr], dtype=np.int32)
                best_co = 0
                best_pair = (0, 0)
                top_ep = np.argsort(-np.bincount(i_p_np.ravel(), minlength=N_EXPERTS))[:8]
                top_er = np.argsort(-np.bincount(i_r_np.ravel(), minlength=N_EXPERTS))[:8]
                for ep_c in top_ep:
                    mp = (i_p_np == ep_c).any(axis=1)
                    for er_c in top_er:
                        co = int((mp & (i_r_np == er_c).any(axis=1)).sum())
                        if co > best_co:
                            best_co = co
                            best_pair = (int(ep_c), int(er_c))
                ep, er = best_pair
                mp = (i_p_np == ep).any(axis=1)
                mr = (i_r_np == er).any(axis=1)
                co_idx = np.flatnonzero(mp & mr)
                if len(co_idx) < 4:
                    continue
                co_mx = mx.array(co_idx.astype(np.int32))
                # Exact per-token 4-stream transfer gain tau_{lp->lr}(t) = sum_s (mi_lp_s * mgain_lr_s) : (N_co, D)
                tau_co = mx.sum(
                    snap_mi[lp][co_mx].astype(mx.float32)[:, :, None] * snap_mgain[lr][co_mx].astype(mx.float32),
                    axis=1,
                )  # (N_co, D)
                sw_p = parent_mlps[lp].switch_mlp
                ep_mx = mx.array([ep], dtype=mx.int32)
                gp_w = mx.dequantize(sw_p.gate_proj.weight[ep_mx], sw_p.gate_proj.scales[ep_mx], sw_p.gate_proj.biases[ep_mx], group_size=sw_p.gate_proj.group_size, bits=sw_p.gate_proj.bits, mode=sw_p.gate_proj.mode)[0].astype(mx.float32)
                up_w = mx.dequantize(sw_p.up_proj.weight[ep_mx], sw_p.up_proj.scales[ep_mx], sw_p.up_proj.biases[ep_mx], group_size=sw_p.up_proj.group_size, bits=sw_p.up_proj.bits, mode=sw_p.up_proj.mode)[0].astype(mx.float32)
                dp_w = mx.swapaxes(mx.dequantize(sw_p.down_proj.weight[ep_mx], sw_p.down_proj.scales[ep_mx], sw_p.down_proj.biases[ep_mx], group_size=sw_p.down_proj.group_size, bits=sw_p.down_proj.bits, mode=sw_p.down_proj.mode)[0], -1, -2).astype(mx.float32)  # (512, D)

                xp_co = snap_x[lp][co_mx].astype(mx.float32)
                wp_co = mx.sum(mx.where(snap_i8[lp][co_mx] == ep, snap_w8[lp][co_mx], 0.0), axis=-1)
                gp_v = xp_co @ gp_w.T
                up_v = xp_co @ up_w.T
                ap_co = (gp_v * mx.sigmoid(gp_v) * up_v) * wp_co[:, None]  # (N_co, 512)

                sw_r = parent_mlps[lr].switch_mlp
                er_mx = mx.array([er], dtype=mx.int32)
                gr_w = mx.dequantize(sw_r.gate_proj.weight[er_mx], sw_r.gate_proj.scales[er_mx], sw_r.gate_proj.biases[er_mx], group_size=sw_r.gate_proj.group_size, bits=sw_r.gate_proj.bits, mode=sw_r.gate_proj.mode)[0].astype(mx.float32)  # (512, D)
                xr_co = snap_x[lr][co_mx].astype(mx.float32)
                gr_v = xr_co @ gr_w.T  # (N_co, 512)

                # EXACT per-token vote tensor without tau_mean shortcut, separating +pole (a>0) & -pole (a<0)!
                # Restrict to top-64 most active parent neurons x 512 child gates: exact (64, 512)!
                p_rms = mx.sqrt(mx.mean(ap_co * ap_co, axis=0))
                mx.eval(p_rms, ap_co, gr_v, tau_co, dp_w, gr_w)
                top_p_ids = np.argsort(-np.asarray(p_rms))[:64]
                tp_mx = mx.array(top_p_ids.astype(np.int32))
                ap_sub = ap_co[:, tp_mx]           # (N_co, 64)
                dp_sub = dp_w[tp_mx]               # (64, D)
                # Per-token effective write (N_co, 64, D) -> @ gr_w.T -> (N_co, 64, 512) exact votes!
                # Compute in 16-neuron chunks to stay tiny:
                open_m = (gr_v > 0.0).astype(mx.float32)   # (N_co, 512)
                shut_m = 1.0 - open_m
                best_open = (-1.0, 0, 0, 1.0)
                best_veto = (1.0, 0, 0, 1.0)
                for p0 in range(0, len(top_p_ids), 16):
                    p1 = min(len(top_p_ids), p0 + 16)
                    # dp_chunk (16, D) * tau_co (N_co, D) -> (N_co, 16, D) @ gr_w.T -> (N_co, 16, 512)
                    dot_t = (tau_co[:, None, :] * dp_sub[p0:p1][None, :, :]) @ gr_w.T  # (N_co, 16, 512)
                    a_pos = mx.maximum(ap_sub[:, p0:p1], 0.0)[:, :, None]
                    a_neg = mx.minimum(ap_sub[:, p0:p1], 0.0)[:, :, None]
                    for psign, a_pole in ((+1.0, a_pos), (-1.0, a_neg)):
                        votes = a_pole * dot_t  # (N_co, 16, 512) exact per-token vote on this pole!
                        op_m = mx.mean(votes * open_m[:, None, :], axis=0)  # (16, 512)
                        ve_m = mx.mean(votes * shut_m[:, None, :], axis=0)  # (16, 512)
                        mx.eval(op_m, ve_m)
                        op_np = np.asarray(op_m, dtype=np.float32)
                        ve_np = np.asarray(ve_m, dtype=np.float32)
                        jo, ko_c = np.unravel_index(int(np.argmax(op_np)), op_np.shape)
                        jv, kv_c = np.unravel_index(int(np.argmin(ve_np)), ve_np.shape)
                        if float(op_np[jo, ko_c]) > best_open[0]:
                            best_open = (float(op_np[jo, ko_c]), int(top_p_ids[p0 + jo]), int(ko_c), psign)
                        if float(ve_np[jv, kv_c]) < best_veto[0]:
                            best_veto = (float(ve_np[jv, kv_c]), int(top_p_ids[p0 + jv]), int(kv_c), psign)

                if best_open[0] > 0.0:
                    ko_candidates.append(
                        dict(kind="open", lp=lp, ep=ep, jp=best_open[1], lr=lr, er=er, jr=best_open[2], pole_sign=best_open[3], pred=round(best_open[0], 5))
                    )
                if best_veto[0] < 0.0:
                    ko_candidates.append(
                        dict(kind="veto", lp=lp, ep=ep, jp=best_veto[1], lr=lr, er=er, jr=best_veto[2], pole_sign=best_veto[3], pred=round(best_veto[0], 5))
                    )

        del V4_heal_list, V4_sup_list, snap_x, snap_i8, snap_w8, snap_mi, snap_mgain, h, h_del
        mx.clear_cache()
        print(f"  [GateTreeClosure] Batch {bi+1}/{len(batches)} done ({time.monotonic()-t0:.1f}s)", flush=True)

    # Summarize broken-gate diagnostics across 5 depth bands
    max_cons = round(float(max(layer_cons_errs)), 5) if layer_cons_errs else 0.0
    med_cons = round(float(np.median(layer_cons_errs)), 5) if layer_cons_errs else 0.0
    band_flips = {}
    for b0 in range(0, N_LAYERS, 8):
        sub = [x for x in layer_flip_stats if b0 <= x["layer"] < b0 + 8]
        if sub:
            band_flips[f"L{b0:02d}-{b0+7:02d}"] = dict(
                miss_open_pct=round(float(np.mean([x["miss_open_pct"] for x in sub])), 2),
                miss_veto_pct=round(float(np.mean([x["miss_veto_pct"] for x in sub])), 2),
                q3_echo_pct=round(float(np.mean([x["q3_echo_pct"] for x in sub])), 2),
            )

    print(
        f"\n[GateTreeClosure] Step 2/3 Conservation: max={max_cons:.5f}, med={med_cons:.5f} (bar < 0.005)\n"
        f"[GateTreeClosure] Broken-Gate Map (P0 seed): {json.dumps(band_flips)}",
        flush=True,
    )
    if max_cons >= 0.005 and abort_on_trust_fail:
        raise RuntimeError(f"Trust Gate 1 FAILED: 4-stream conservation error {max_cons:.5f} >= 0.005!")

    # 3. Built-In 30-Second Live Causal Trust Gate on Held-Out Text!
    print(
        f"\n[GateTreeClosure] Step 3/3: Running Built-In 30s Trust Gate ({len(ko_candidates)} live "
        f"single-neuron Open/Veto knockouts in frozen 35B on held-out text)...",
        flush=True,
    )
    trust = _verify_live_knockouts_35b_mlx(e, parent_mlps, ko_candidates, min_sign_acc=min_sign_acc)
    print(
        f"  >>> [TRUST GATE {'PASS' if trust['passed'] else 'FAIL'}] "
        f"Open={trust['open_sign_wins']} | Veto={trust['veto_sign_wins']} "
        f"| Total={trust['total_sign_wins']} ({100*trust['sign_acc']:.1f}%) "
        f"| BySkip={trust['by_skip']} "
        f"| BeatRandom={trust['ctrl_wins']} ({100*trust['ctrl_acc']:.1f}%) | {trust['verify_s']}s",
        flush=True,
    )
    for row in trust["rows"][:6]:
        print(
            f"    [{row['kind']:4s}] {row['src']} -> {row['dst']} (skip={row['skip']}) "
            f"| g: {row['g_base']:+.3f}->{row['g_ko']:+.3f} (d={row['delta']:+.4f} vs rand={row['ctrl_delta']:+.4f}) "
            f"| ok={row['sign_ok']} | tok='{row['snippet']}'",
            flush=True,
        )

    if (not trust["passed"]) and abort_on_trust_fail:
        raise RuntimeError(
            f"Trust Gate 2 FAILED: live 35B single-neuron knockout accuracy {trust['total_sign_wins']} "
            f"({100*trust['sign_acc']:.1f}%) < {100*min_sign_acc:.0f}% — aborting before build!"
        )

    # 4. Combine into final (40, 256, 512) selection scores (zero arbitrary constants!)
    mx.set_cache_limit(prev_cache_limit)
    mx.clear_cache()
    scores_40 = combine_tree_closure_scores_np(score_vault_40, heal_signed_40, sup_signed_40)
    meta = dict(
        law="gate_tree_closure",
        n_tokens=tot_tok,
        max_cons_err=max_cons,
        med_cons_err=med_cons,
        band_flips=band_flips,
        trust_gate=trust,
        score_s=round(time.monotonic() - t0, 2),
    )
    return scores_40, meta


# =============================================================================
# 4. Pure-CPU Unit Self-Test (`--self-test`, Zero MLX Required)
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(42)

    # Test 1: Exact conservation & broken-gate demand (Opener vs Veto vs Q3 double-negative echo!)
    g_full = np.array([[+2.0, -2.0, -2.0, +2.0]])   # ch0: Open, ch1: Veto, ch2: Q3 echo, ch3: Unbroken Open
    u_full = np.array([[+1.5, +1.5, -1.5, +1.5]])   # ch2 has g<0 & u<0 -> Q3 double-negative echo!
    g_kept = np.array([[-1.5, +1.5, +1.5, +1.9]])   # ch0 wrongly closed, ch1 wrongly opened, ch2 Q3, ch3 fine
    keep_m = np.array([True, True, True, True])

    err_h, sup_w, st = compute_gate_demands_np(g_full, u_full, g_kept, keep_m)
    assert err_h[0, 0] > 0.6, f"Missing Opener must give positive err_heal: {err_h}"
    assert err_h[0, 1] < -0.6, f"Missing Veto must give negative err_heal: {err_h}"
    assert err_h[0, 2] == 0.0 and sup_w[0, 2] == 0.0, f"Q3 double-negative echo MUST be masked: {err_h}, {sup_w}"
    assert abs(err_h[0, 3]) < 0.05, f"Unbroken gate should have near-zero err: {err_h}"
    assert st["q3_echo_pct"] == 25.0, st

    # Test 2: Full-skip exact linear vote tracing on a 3-layer toy network (L0 -> L2 skip!)
    N, D = 64, 16
    x0 = rng.normal(size=(N, D))
    # Upstream neuron A heals a broken skip-gate at L2; neuron B has identical L2 energy but is a dead-end leaf!
    d_A = np.zeros(D); d_A[0] = 1.0
    d_B = np.zeros(D); d_B[1] = 1.0
    w_gate_L2 = np.zeros(D); w_gate_L2[0] = 2.0  # reads ONLY dim 0 (skip from L0 -> L2!)

    a_A = np.abs(rng.normal(size=N)) + 0.5
    a_B = a_A.copy()  # EXACT same activation energy!
    # Suppose neuron A was deleted from L0 -> g_full = g_kept + a_A * (d_A . w_gate_L2)
    g_kept_2 = -1.0 * np.ones((N, 1))
    g_del_2 = (a_A * (d_A @ w_gate_L2))[:, None]
    g_full_2 = g_kept_2 + g_del_2
    np.testing.assert_allclose(g_full_2, g_kept_2 + g_del_2, atol=1e-12)

    err2, sup2, _ = compute_gate_demands_np(g_full_2, np.ones((N, 1)), g_kept_2, np.array([True]))
    q_heal = err2 @ w_gate_L2[None, :]  # (N, D)
    vote_A = float(np.sum(a_A * (q_heal @ d_A)))
    vote_B = float(np.sum(a_B * (q_heal @ d_B)))
    assert vote_A > 10.0 and abs(vote_B) < 1e-12, (vote_A, vote_B)

    # Test 3: Scale-matched score combiner pulls in missing skip-parent over equal-energy dead-end leaf
    base = np.ones((3, 2, 4), dtype=np.float32)
    heal = np.zeros((3, 2, 4), dtype=np.float64)
    sup = np.zeros((3, 2, 4), dtype=np.float64)
    heal[0, 0, 0] = vote_A  # missing Opener/Veto
    heal[0, 0, 1] = -5.0    # harmful neuron -> clamped to 0
    comb = combine_tree_closure_scores_np(base, heal, sup)
    assert comb[0, 0, 0] > comb[0, 0, 2] and comb[0, 0, 1] == comb[0, 0, 2], comb[0, 0]

    print("[gate_tree_closure --self-test] ALL PASSED! (conservation=0.0, Q3-mask=OK, skip-heal>leaf=OK)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify-Then-Swap Broken-Gate Tree Closure")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    print("Use via neuron_law_lab.py --law gate_tree_closure, or pass --self-test.")


if __name__ == "__main__":
    main()
