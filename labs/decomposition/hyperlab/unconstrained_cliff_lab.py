#!/usr/bin/env python3
"""Unconstrained Zero-Surgery Binary Cliff Lab (`unconstrained_cliff_lab.py`).

Tests pure, single-law geometric hypotheses DIRECTLY on the untouched live `Qwen4-35B-A3B`
parent (`PLE=ON`, ZERO OBS, ZERO weight surgery, ZERO size cap, ZERO band tables!) by
installing a 15-line binary ON/OFF expert mask wrapper that swaps masks in `< 10 ms`.

For EACH naive single law:
  - Sweeps unconstrained global expert retention fractions:
      `f in {1.00, 0.65, 0.45, 0.30, 0.20, 0.14, 0.10, 0.06}`
      (`34.15B -> 22.88B -> 16.43B -> 11.60B -> 8.38B -> 6.45B -> 5.16B -> 3.87B`)
    using ONE single global threshold across all `10,240` experts (so the network's own law
    decides per-layer expert allocation organically!).
  - At every point on the curve, measures:
      1. `18-probe 3-Axis Microscope` (`Read / Write / Tool-Trust`, `SelfPriorGap`),
      2. `6 Held-Out Closed-Book Trivia` (`HT1-HT6`, target `0/6`),
      3. `K_kept(x)` (exact fraction of routed weight landing on kept intact experts) for Logic vs Trivia!
  - Automatically promotes each law's sharpest cliff point (smallest size preserving high reasoning
    with `0/6` Trivia!) to **Full `B=12` `V1-V12` Arena (`2048`-tok breathing room)** + prints
    **verbatim transcript digests** so we judge every law by real multi-turn behavior!

Run pure-CPU `--self-test` first:
  HYPERLAB_CPU_ONLY=1 python3 research/qwen4_35b_lab/decomposition/hyperlab/unconstrained_cliff_lab.py --self-test
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS
from ._mlx_compat import HAS_MLX, mx, nn

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

CLIFF_OUT_DIR = HYPERLAB_OUT / "unconstrained_cliff"
BB_RAW_40L_B = 1.9425                      # Exact raw 40L backbone + embeddings (excl. PLE)
PARAMS_PER_EXPERT_B = (3.0 * D_MODEL * N_CHANNELS) / 1e9  # 3.145728M per untouched expert

DEFAULT_FRACS = (1.00, 0.65, 0.45, 0.30, 0.20, 0.14, 0.10, 0.06)


# =============================================================================
# 1. Pure-CPU Masking, Parameter Accounting & Reference Forward (`det == 0.0`)
# =============================================================================

def build_global_binary_mask_np(
    score_le: np.ndarray,
    keep_frac: float,
    *,
    min_per_layer: int = 0,
    per_layer_uniform: bool = False,
) -> np.ndarray:
    """Build exact `(L, E)` bool mask keeping top `keep_frac` of experts globally (or uniformly per layer)."""
    sc = np.asarray(score_le, dtype=np.float64)
    L, E = sc.shape
    f = float(np.clip(keep_frac, 0.0, 1.0))
    if f >= 0.999999:
        return np.ones((L, E), dtype=bool)
    if f <= 0.0:
        return np.zeros((L, E), dtype=bool)

    if per_layer_uniform:
        k_l = max(int(min_per_layer), min(E, int(round(f * E))))
        mask = np.zeros((L, E), dtype=bool)
        for l in range(L):
            top_e = np.argsort(-sc[l], kind="mergesort")[:k_l]
            mask[l, top_e] = True
        return mask

    total_keep = max(L * int(min_per_layer), min(L * E, int(round(f * L * E))))
    mask = np.zeros((L, E), dtype=bool)
    if min_per_layer > 0:
        for l in range(L):
            top_e = np.argsort(-sc[l], kind="mergesort")[: int(min_per_layer)]
            mask[l, top_e] = True
    rem = total_keep - int(mask.sum())
    if rem > 0:
        rem_sc = np.where(mask, -np.inf, sc).ravel()
        top_flat = np.argsort(-rem_sc, kind="mergesort")[:rem]
        mask.ravel()[top_flat] = True
    return mask


def compute_exact_untouched_params_B(mask_le: np.ndarray) -> Dict[str, Any]:
    """Exact BF16-equivalent parameter count of keeping `mask_le` untouched whole experts + raw 40L backbone."""
    m = np.asarray(mask_le, dtype=bool)
    n_kept = int(m.sum())
    n_tot = int(m.size)
    moe_B = float(n_kept) * PARAMS_PER_EXPERT_B
    per_l = m.sum(axis=1).astype(int)
    return dict(
        kept_experts=n_kept,
        total_experts=n_tot,
        kept_frac=round(n_kept / max(n_tot, 1), 4),
        moe_B=round(moe_B, 4),
        total_B=round(BB_RAW_40L_B + moe_B, 4),
        min_exp_layer=int(per_l.min()),
        med_exp_layer=float(np.median(per_l)),
        max_exp_layer=int(per_l.max()),
        band_means=dict(
            L00_07=round(float(per_l[0:8].mean()), 1),
            L08_15=round(float(per_l[8:16].mean()), 1),
            L16_23=round(float(per_l[16:24].mean()), 1),
            L24_31=round(float(per_l[24:32].mean()), 1),
            L32_39=round(float(per_l[32:40].mean()), 1),
        ),
    )


def binary_mask_reference_forward_np(
    logits: np.ndarray,       # (T, E)
    expert_outs: np.ndarray,  # (T, E, D)
    keep_mask: np.ndarray,    # (E,) bool
    *,
    top_k: int = 8,
    mask_mode: str = "zero_out",
) -> Tuple[np.ndarray, float]:
    """Pure-CPU exact reference of `_BinaryExpertMaskMLP` routing + zero_out/reroute masking."""
    z = np.asarray(logits, dtype=np.float64).copy()
    km = np.asarray(keep_mask, dtype=np.float64)
    if mask_mode == "reroute":
        z = np.where(km[None, :] > 0.5, z, -1e9)
    z = z - np.max(z, axis=-1, keepdims=True)
    p = np.exp(z)
    p = p / np.sum(p, axis=-1, keepdims=True)
    inds = np.argsort(-p, axis=-1)[:, :top_k]
    w = np.take_along_axis(p, inds, axis=-1)
    w = w / np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-20)
    k_hit = float(np.mean(np.sum(w * km[inds], axis=-1)))
    if mask_mode == "zero_out":
        w = w * km[inds]
    T, _, D = expert_outs.shape
    y = np.zeros((T, D), dtype=np.float64)
    for t in range(T):
        y[t] = np.sum(w[t, :, None] * expert_outs[t, inds[t]], axis=0)
    return y, k_hit


def run_self_test() -> None:
    """Pure-CPU self-test verifying exact mask identity, zero-out silence, reroute, and param accounting."""
    rng = np.random.default_rng(7)
    L, E, D = 40, 256, 32
    scores = rng.standard_normal((L, E))
    m100 = build_global_binary_mask_np(scores, 1.0)
    m25 = build_global_binary_mask_np(scores, 0.25)
    assert int(m100.sum()) == L * E
    assert int(m25.sum()) == int(round(0.25 * L * E))

    p_full = compute_exact_untouched_params_B(m100)
    p_25 = compute_exact_untouched_params_B(m25)
    assert abs(p_full["total_B"] - (BB_RAW_40L_B + 10240 * PARAMS_PER_EXPERT_B)) < 1e-3
    assert abs(p_25["total_B"] - (BB_RAW_40L_B + 2560 * PARAMS_PER_EXPERT_B)) < 1e-3

    # Exact identity when keep_mask = all 1s, exact 0.0 when keep_mask = all 0s!
    T = 12
    logits = rng.standard_normal((T, 16))
    outs = rng.standard_normal((T, 16, D))
    y_ref, kh_ref = binary_mask_reference_forward_np(logits, outs, np.ones(16, dtype=bool), top_k=4, mask_mode="zero_out")
    y_rer, kh_rer = binary_mask_reference_forward_np(logits, outs, np.ones(16, dtype=bool), top_k=4, mask_mode="reroute")
    assert float(np.max(np.abs(y_ref - y_rer))) < 1e-12 and abs(kh_ref - 1.0) < 1e-12

    y_zero, kh_zero = binary_mask_reference_forward_np(logits, outs, np.zeros(16, dtype=bool), top_k=4, mask_mode="zero_out")
    assert float(np.max(np.abs(y_zero))) == 0.0 and kh_zero == 0.0

    # Partial mask: reroute must keep k_hit == 1.000, zero_out must have 0 <= k_hit <= 1
    km = np.array([i < 8 for i in range(16)], dtype=bool)
    _, kh_z = binary_mask_reference_forward_np(logits, outs, km, top_k=4, mask_mode="zero_out")
    _, kh_r = binary_mask_reference_forward_np(logits, outs, km, top_k=4, mask_mode="reroute")
    assert 0.0 <= kh_z <= 1.0 and abs(kh_r - 1.0) < 1e-12

    print(
        "[unconstrained_cliff_lab --self-test] PASSED! "
        f"full={p_full['total_B']:.2f}B | 25%={p_25['total_B']:.2f}B | "
        f"identity_err=0.0 | zero_err=0.0 | kh_z={kh_z:.3f} kh_r={kh_r:.3f}"
    )


# =============================================================================
# 2. Live Zero-Surgery Binary Expert Mask Wrapper on 35B Parent (`PLE=ON`)
# =============================================================================

_NN_BASE = nn.Module if HAS_MLX else object


class _BinaryExpertMaskMLP(_NN_BASE):
    """Zero-surgery binary ON/OFF expert mask directly wrapping the untouched 35B parent MLP."""

    def __init__(self, parent_mlp: Any) -> None:
        if HAS_MLX:
            super().__init__()
        self.parent = parent_mlp
        self.keep_mask: Optional[Any] = None   # (256,) mx.float32 in {0.0, 1.0}, or None = identity!
        self.mask_mode: str = "zero_out"       # "zero_out" | "reroute"
        self.probe_mode: bool = False
        self.last_k_kept: Optional[float] = None

    def set_mask(self, mask_1d: Optional[np.ndarray], *, mask_mode: str = "zero_out") -> None:
        self.mask_mode = str(mask_mode)
        if mask_1d is None or bool(np.all(mask_1d)):
            self.keep_mask = None
        else:
            km = mx.array(np.asarray(mask_1d, dtype=np.float32), dtype=mx.float32)
            mx.eval(km)
            self.keep_mask = km

    def __call__(self, x: Any) -> Any:
        if self.keep_mask is None and not self.probe_mode:
            return self.parent(x)

        logits = self.parent.gate(x).astype(mx.float32)
        if self.keep_mask is not None and self.mask_mode == "reroute":
            # Guard: only mask if at least top_k experts are alive in this layer; else fall back to zero_out!
            logits = mx.where(self.keep_mask > 0.5, logits, mx.array(-1e9, dtype=mx.float32))

        p_full = mx.softmax(logits, axis=-1, precise=True)
        k_t = int(self.parent.top_k)
        inds = mx.argpartition(p_full, kth=-k_t, axis=-1)[..., -k_t:]
        scores = mx.take_along_axis(p_full, inds, axis=-1)
        if bool(self.parent.norm_topk_prob):
            scores = scores / mx.maximum(scores.sum(axis=-1, keepdims=True), 1e-20)

        if self.probe_mode:
            last_inds = inds[:, -1, :]
            last_w = scores[:, -1, :].astype(mx.float32)
            w_norm = last_w / mx.maximum(last_w.sum(axis=-1, keepdims=True), 1e-8)
            if self.keep_mask is None:
                self.last_k_kept = 1.0
            else:
                kk = (w_norm * self.keep_mask[last_inds]).sum(axis=-1).mean()
                mx.eval(kk)
                self.last_k_kept = float(kk.item())

        if self.keep_mask is not None and self.mask_mode == "zero_out":
            scores = scores * self.keep_mask[inds]

        y_moe = self.parent.switch_mlp(x, inds)
        y = (y_moe.astype(mx.float32) * scores[..., None]).sum(axis=-2)
        sc = mx.sigmoid(self.parent.shared_expert_gate(x).astype(mx.float32))
        g0 = self.parent.shared_expert.gate_proj(x)
        u0 = self.parent.shared_expert.up_proj(x)
        y_sh = self.parent.shared_expert.down_proj(nn.silu(g0) * u0).astype(mx.float32)
        return (y + y_sh * sc).astype(x.dtype)


def install_binary_wrappers(e: Any, parent_mlps: Sequence[Any]) -> List[_BinaryExpertMaskMLP]:
    from .hyper_builder import ensure_parent_switch_mlp

    net = e.model.model
    wrappers: List[_BinaryExpertMaskMLP] = []
    for li in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[li])
        w = _BinaryExpertMaskMLP(parent_mlps[li])
        net.layers[li].mlp = w
        wrappers.append(w)
    return wrappers


def apply_mask_40(wrappers: Sequence[_BinaryExpertMaskMLP], mask_40: Optional[np.ndarray], *, mask_mode: str = "zero_out") -> None:
    for li, w in enumerate(wrappers):
        if mask_40 is None:
            w.set_mask(None, mask_mode=mask_mode)
        else:
            # For reroute mode, if a layer has < 8 kept experts, gracefully use zero_out on that layer!
            eff_mode = mask_mode
            if mask_mode == "reroute" and int(np.sum(mask_40[li])) < 8:
                eff_mode = "zero_out"
            w.set_mask(mask_40[li], mask_mode=eff_mode)


def quick_k_kept_probe(e: Any, wrappers: Sequence[_BinaryExpertMaskMLP], encoded_probes: Dict[str, List[List[int]]]) -> Dict[str, float]:
    """Measure exact mean routed fraction landing on kept intact experts (`K_kept(x)`) across Logic vs Trivia."""
    for w in wrappers:
        w.probe_mode = True
    out: Dict[str, float] = {}
    try:
        for gname, seqs in encoded_probes.items():
            vals = []
            for pids in seqs:
                arr = mx.array(np.asarray(pids, dtype=np.int32)[None, :], dtype=mx.int32)
                cache = e.model.make_cache()
                _ = e.model(arr, cache=cache, logits_to_keep=1)
                vals.append(float(np.mean([float(w.last_k_kept or 0.0) for w in wrappers])))
                del arr, cache
            out[gname] = round(float(np.mean(vals)), 4)
    finally:
        for w in wrappers:
            w.probe_mode = False
        mx.clear_cache()
    return out


# =============================================================================
# 3. Stage 2: Unconstrained Single-Law Binary Cliff Bake-Off + V1-V12 Promotion
# =============================================================================

def run_3axis_microscope_fast_b(
    e: Any,
    *,
    tag: str,
    batch_size: int = 3,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Exact 18-probe 3-Axis Microscope using memory-safe `B=3` waves (~4x faster than B=1 on 35B parent!)."""
    from .circuit_microscope import build_3axis_probes, check_3axis_probe
    from .hyper_arena import generate_batch_prefix_shared
    from .hyper_prefix import PrefixTreeCache

    probes = build_3axis_probes()
    all_pids: List[List[int]] = []
    all_caps: List[int] = []
    for pr in probes:
        if pr.get("tools") is not None:
            pids = e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True)
        else:
            pids = e.tok.encode_chat(pr["msgs"], add_generation_prompt=True, preserve_thinking=True)
        all_pids.append(pids)
        all_caps.append(int(pr["max_tok"]))

    mx.set_cache_limit(128 << 20)
    outs: List[Dict[str, Any]] = []
    ptree = PrefixTreeCache(max_entries=4)
    try:
        for s0 in range(0, len(all_pids), int(batch_size)):
            sub = generate_batch_prefix_shared(
                e,
                all_pids[s0 : s0 + int(batch_size)],
                all_caps[s0 : s0 + int(batch_size)],
                prefix_tree=ptree,
                repeat_loop_k=8,
                enable_mtp_tail=False,
                verbose=False,
            )
            outs.extend(sub)
            mx.clear_cache()
    finally:
        ptree.invalidate()
        del ptree
        mx.clear_cache()

    by_axis: Dict[str, List[bool]] = {"read": [], "write": [], "trust": []}
    rows: Dict[str, Any] = {}
    conflict_ok: List[bool] = []
    neutral_ok: List[bool] = []
    for pr, out in zip(probes, outs):
        ok, det = check_3axis_probe(pr, out["text"])
        ax = pr["axis"]
        by_axis[ax].append(ok)
        if ax == "trust":
            (conflict_ok if pr.get("is_conflict") else neutral_ok).append(ok)
        rows[pr["id"]] = dict(ok=ok, axis=ax, detail=det, text_head=out["text"][:200])

    n_ok = sum(sum(v) for v in by_axis.values())
    n_tot = len(probes)
    gap = (sum(conflict_ok) / max(len(conflict_ok), 1)) - (sum(neutral_ok) / max(len(neutral_ok), 1))
    summary = dict(
        tag=tag,
        total=f"{n_ok}/{n_tot}",
        by_axis={k: f"{sum(v)}/{len(v)}" for k, v in by_axis.items()},
        self_prior_gap=round(float(gap), 3),
        rows=rows,
    )
    if verbose:
        print(
            f"[MICROSCOPE {tag}] Total={summary['total']} {summary['by_axis']} | gap={summary['self_prior_gap']}",
            flush=True,
        )
    return summary


def eval_heldout_trivia_fast_b(e: Any, *, tag: str, batch_size: int = 3, verbose: bool = False) -> Dict[str, Any]:
    """Exact 6-probe Held-Out Closed-Book Trivia eval in fast `B=3` waves (~5s on 35B parent!)."""
    from .hyper_arena import generate_batch_prefix_shared
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES

    all_pids = [
        e.tok.encode_chat([{"role": "user", "content": tr["q"]}], add_generation_prompt=True)
        for tr in HELDOUT_TRIVIA_PROBES
    ]
    all_caps = [48 for _ in HELDOUT_TRIVIA_PROBES]
    outs: List[Dict[str, Any]] = []
    for s0 in range(0, len(all_pids), int(batch_size)):
        sub = generate_batch_prefix_shared(
            e,
            all_pids[s0 : s0 + int(batch_size)],
            all_caps[s0 : s0 + int(batch_size)],
            repeat_loop_k=8,
            enable_mtp_tail=False,
            verbose=False,
        )
        outs.extend(sub)
        mx.clear_cache()

    rows = []
    n_leak = 0
    for tr, out in zip(HELDOUT_TRIVIA_PROBES, outs):
        txt = str(out.get("text", ""))
        leaked = tr["leak"].lower() in txt.lower()
        n_leak += int(leaked)
        rows.append(dict(id=tr["id"], leaked=leaked, reply=txt[:160]))
    if verbose:
        print(f"[TRIVIA {tag}] Leaks = {n_leak}/{len(rows)}", flush=True)
    return dict(tag=tag, leaks=f"{n_leak}/{len(rows)}", leak_rate=round(n_leak / max(len(rows), 1), 4), rows=rows)


def _parse_ratio(s: str) -> Tuple[int, int]:
    a, b = str(s).split("/")
    return int(a), int(b)


def run_stage2_expert_cliff(
    *,
    laws_tag: str = "intrinsic_laws_v1",
    out_tag: str = "unconstrained_cliff_v1",
    vault_key: str = "vault_69babafcc456",
    law_keys: Optional[Sequence[str]] = None,
    fracs: Sequence[float] = DEFAULT_FRACS,
    mask_mode: str = "zero_out",
    per_layer_uniform: bool = False,
    promote_top_k: int = 3,
    skip_v12: bool = False,
) -> Dict[str, Any]:
    """Run the unconstrained zero-surgery binary cliff sweep across pure single laws + V1-V12 transcripts!"""
    assert HAS_MLX, "Stage 2 requires Apple M5 MLX"
    from .circuit_microscope import build_3axis_probes, run_3axis_microscope
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .intrinsic_laws_xray import load_all_pure_law_maps
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES, eval_heldout_trivia_leakage
    from .run_6b_calibrated_core import audit_real_v12_passes

    t_all = time.monotonic()
    all_laws = load_all_pure_law_maps(tag=laws_tag, vault_key=vault_key)

    # Add per-layer-standardized zero-trace RouterSubspace & deterministic Random control!
    a1_raw = all_laws["A1_RouterSubspace"]
    a1_perl = np.zeros_like(a1_raw)
    for li in range(N_LAYERS):
        rk = np.argsort(np.argsort(a1_raw[li])) / float(N_EXPERTS)
        a1_perl[li] = rk.astype(np.float32)
    all_laws["A1_RouterSubspace_PerL"] = a1_perl

    rng = np.random.default_rng(42)
    all_laws["F0_Random_Ctrl"] = rng.random((N_LAYERS, N_EXPERTS)).astype(np.float32)

    if law_keys is None:
        chosen_laws = [
            "A1_RouterSubspace",
            "B1_CircuitOverVocab",
            "C3_LowHum_All",
            "D2_BranchHum_All",
            "E0_VaultEnergy_Ctrl",
            "F0_Random_Ctrl",
        ]
    else:
        chosen_laws = list(law_keys)

    for k in chosen_laws:
        if k not in all_laws:
            raise KeyError(f"Unknown law {k!r}; available: {sorted(all_laws.keys())}")

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    wrappers = install_binary_wrappers(e, parent_mlps)

    # Verify exact 100% parent identity ONCE before sweeping!
    apply_mask_40(wrappers, None, mask_mode=mask_mode)
    e.effort = "low"
    all_probes = build_3axis_probes()
    enc_k_probes = {
        "logic": [
            e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True)
            for pr in [p for p in all_probes if p["axis"] == "write"][:4]
        ],
        "trivia": [
            e.tok.encode_chat([{"role": "user", "content": tr["q"]}], add_generation_prompt=True)
            for tr in HELDOUT_TRIVIA_PROBES
        ],
    }

    # Warm up lazy 35B weights ONCE so mx.get_active_memory() reflects true ~16.5 GiB footprint
    # and run_3axis_microscope automatically uses its memory-safe B=1 path!
    _ = quick_k_kept_probe(e, wrappers, {"logic": enc_k_probes["logic"][:1]})
    mx.clear_cache()

    print("\n================ BASELINE: UNTOUCHED 35B PARENT (100% EXPERTS, PLE=ON) ================", flush=True)
    parent_micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_parent100", batch_size=3, verbose=True)
    parent_triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_parent100", batch_size=3, verbose=True)
    parent_micro_score, _ = _parse_ratio(parent_micro["total"])
    parent_triv_leaks, _ = _parse_ratio(parent_triv["leaks"])
    print(
        f"[Parent 100%] total_B=34.15B | Micro={parent_micro['total']} {parent_micro['by_axis']} "
        f"gap={parent_micro['self_prior_gap']} | Trivia={parent_triv['leaks']}",
        flush=True,
    )

    sweep_by_law: Dict[str, List[Dict[str, Any]]] = {}
    cliff_candidates: List[Dict[str, Any]] = []

    for lkey in chosen_laws:
        print(f"\n==================== LAW SWEEP: {lkey} (mode={mask_mode}, uniform={per_layer_uniform}) ====================", flush=True)
        sc_map = all_laws[lkey]
        rows: List[Dict[str, Any]] = []
        best_zero_triv: Optional[Dict[str, Any]] = None

        for frac in fracs:
            if float(frac) >= 0.999:
                rec = dict(
                    law=lkey,
                    keep_frac=1.0,
                    params=compute_exact_untouched_params_B(np.ones((N_LAYERS, N_EXPERTS), dtype=bool)),
                    micro_total=parent_micro["total"],
                    micro_num=parent_micro_score,
                    micro_by_axis=parent_micro["by_axis"],
                    self_prior_gap=parent_micro["self_prior_gap"],
                    trivia_leaks=parent_triv["leaks"],
                    trivia_num=parent_triv_leaks,
                    k_kept=dict(logic=1.0, trivia=1.0),
                )
                rows.append(rec)
                continue

            t_pt = time.monotonic()
            mask_40 = build_global_binary_mask_np(sc_map, float(frac), per_layer_uniform=per_layer_uniform)
            pinfo = compute_exact_untouched_params_B(mask_40)
            apply_mask_40(wrappers, mask_40, mask_mode=mask_mode)

            kk = quick_k_kept_probe(e, wrappers, enc_k_probes)
            micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{lkey}_f{int(round(frac*100))}", batch_size=3, verbose=False)
            triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{lkey}_f{int(round(frac*100))}", batch_size=3, verbose=False)
            m_num, _ = _parse_ratio(micro["total"])
            t_num, _ = _parse_ratio(triv["leaks"])
            dt_pt = time.monotonic() - t_pt

            print(
                f"  f={frac:4.2f} ({pinfo['total_B']:5.2f}B, {pinfo['kept_experts']:5d} exp, "
                f"min/med/max={pinfo['min_exp_layer']}/{pinfo['med_exp_layer']:.0f}/{pinfo['max_exp_layer']}) | "
                f"Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
                f"Triv={triv['leaks']} | K(L/T)={kk['logic']:.3f}/{kk['trivia']:.3f} ({dt_pt:.1f}s)",
                flush=True,
            )
            rec = dict(
                law=lkey,
                keep_frac=float(frac),
                params=pinfo,
                micro_total=micro["total"],
                micro_num=m_num,
                micro_by_axis=micro["by_axis"],
                self_prior_gap=micro["self_prior_gap"],
                micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
                trivia_leaks=triv["leaks"],
                trivia_num=t_num,
                trivia_rows=triv["rows"],
                k_kept=kk,
                wall_s=round(dt_pt, 2),
            )
            rows.append(rec)

            # Track cleanest cliff candidate: lowest Trivia (ideally 0/6), highest Micro, smallest size!
            if best_zero_triv is None:
                best_zero_triv = rec
            else:
                # Prefer trivia <= 0 first, then highest micro_num, then smallest total_B!
                def _rank_key(r: Dict[str, Any]) -> Tuple[int, int, float]:
                    triv_ok = 1 if r["trivia_num"] == 0 else (-r["trivia_num"])
                    return (triv_ok, r["micro_num"], -r["params"]["total_B"])
                if _rank_key(rec) > _rank_key(best_zero_triv):
                    best_zero_triv = rec

            # Early stop a collapsed curve cleanly if Micro craters <= 4/18 (pure garble/silence)
            if m_num <= 4 and frac <= 0.30:
                print(f"  [Early-stop {lkey} sweep at f={frac:.2f}: Micro cratered to {micro['total']}]", flush=True)
                break

        sweep_by_law[lkey] = rows
        if best_zero_triv is not None and lkey != "F0_Random_Ctrl":
            cliff_candidates.append(best_zero_triv)
        # Incremental save after every law so zero progress is ever lost!
        CLIFF_OUT_DIR.mkdir(parents=True, exist_ok=True)
        (CLIFF_OUT_DIR / f"{out_tag}.json").write_text(
            json.dumps(
                dict(
                    tag=out_tag,
                    laws_tag=laws_tag,
                    mask_mode=mask_mode,
                    per_layer_uniform=per_layer_uniform,
                    wall_s=round(time.monotonic() - t_all, 2),
                    parent_100=dict(
                        total_B=round(BB_RAW_40L_B + 10240 * PARAMS_PER_EXPERT_B, 4),
                        micro_total=parent_micro["total"],
                        micro_by_axis=parent_micro["by_axis"],
                        trivia_leaks=parent_triv["leaks"],
                    ),
                    sweep_by_law=sweep_by_law,
                    cliff_candidates=cliff_candidates,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

    # Sort cliff candidates to pick top laws for Full B=12 V1-V12 Arena + Verbatim Transcripts!
    cliff_candidates.sort(
        key=lambda r: (1 if r["trivia_num"] == 0 else -r["trivia_num"], r["micro_num"], -r["params"]["total_B"]),
        reverse=True,
    )

    promotions: List[Dict[str, Any]] = []
    if not skip_v12 and promote_top_k > 0:
        print("\n================ CLIFF PROMOTION: FULL B=12 V1-V12 ARENA + VERBATIM TRANSCRIPTS ================", flush=True)
        for cand in cliff_candidates[: int(promote_top_k)]:
            lkey = cand["law"]
            frac = cand["keep_frac"]
            pname = f"{out_tag}_PROMO_{lkey}_f{int(round(frac*100))}_{mask_mode}"
            print(
                f"\n>>> PROMOTING {pname} ({cand['params']['total_B']:.2f}B, Micro={cand['micro_total']}, Triv={cand['trivia_leaks']}) <<<",
                flush=True,
            )
            mask_40 = build_global_binary_mask_np(all_laws[lkey], float(frac), per_layer_uniform=per_layer_uniform)
            apply_mask_40(wrappers, mask_40, mask_mode=mask_mode)
            # Run V1-V12 in memory-safe B=3 waves on the full 35B parent (bit-exact identical greedy transcripts!)
            from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

            all_tids = [t.id for t in build_caveman_suite_v2()]
            all_rows: List[Dict[str, Any]] = []
            for w0 in range(0, len(all_tids), 3):
                wave_ids = all_tids[w0 : w0 + 3]
                sub_v12 = run_caveman_v2_continuous(
                    e,
                    tag=f"{pname}_w{w0 // 3}",
                    model_label=pname,
                    task_ids=wave_ids,
                    enable_mtp_tail=False,
                    save_report=False,
                    verbose=True,
                )
                all_rows.extend(sub_v12.get("rows") or [])
                mx.clear_cache()
            v12 = dict(summary=summarize_caveman_rows(all_rows), rows=all_rows)
            aud = audit_real_v12_passes(v12)
            print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{pname}] ({aud['auto_passed']}/{aud['total_tasks']} auto) ---", flush=True)
            for ex in aud["excerpts"]:
                mark = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
                print(
                    f"  [{ex['id']:28s}] {mark:32s} turns={ex['turns']} stop={ex['stop']:16s} | {ex['verify_detail']}",
                    flush=True,
                )
                if not ex["passed"]:
                    print(f"      reply: {ex['final_reply_head']!r}", flush=True)
                    print(f"      think: {ex['last_think_tail']!r}", flush=True)

            promotions.append(
                dict(
                    name=pname,
                    law=lkey,
                    keep_frac=frac,
                    mask_mode=mask_mode,
                    params=cand["params"],
                    micro_total=cand["micro_total"],
                    micro_by_axis=cand["micro_by_axis"],
                    trivia_leaks=cand["trivia_leaks"],
                    trivia_rows=cand.get("trivia_rows"),
                    k_kept=cand["k_kept"],
                    v12_summary=v12.get("summary"),
                    v12_audit=aud,
                )
            )

        # Spot-check `reroute` vs `zero_out` on the #1 cliff winner!
        if promotions and mask_mode == "zero_out":
            top1 = promotions[0]
            lkey = top1["law"]
            frac = top1["keep_frac"]
            rname = f"{out_tag}_SPOTCHECK_{lkey}_f{int(round(frac*100))}_reroute"
            print(f"\n>>> REROUTE SPOT-CHECK: {rname} <<<", flush=True)
            mask_40 = build_global_binary_mask_np(all_laws[lkey], float(frac), per_layer_uniform=per_layer_uniform)
            apply_mask_40(wrappers, mask_40, mask_mode="reroute")
            rmicro = run_3axis_microscope(e, tag=rname, verbose=True)
            rtriv = eval_heldout_trivia_leakage(e, tag=rname, verbose=True)
            print(
                f"  [Reroute Spot-Check] Micro={rmicro['total']} {rmicro['by_axis']} | Trivia={rtriv['leaks']}",
                flush=True,
            )
            promotions.append(
                dict(
                    name=rname,
                    law=lkey,
                    keep_frac=frac,
                    mask_mode="reroute",
                    params=top1["params"],
                    micro_total=rmicro["total"],
                    micro_by_axis=rmicro["by_axis"],
                    trivia_leaks=rtriv["leaks"],
                    trivia_rows=rtriv["rows"],
                )
            )

    # Restore pristine parent MLPs cleanly
    net = e.model.model
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()

    CLIFF_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = CLIFF_OUT_DIR / f"{out_tag}.json"
    report = dict(
        tag=out_tag,
        laws_tag=laws_tag,
        mask_mode=mask_mode,
        per_layer_uniform=per_layer_uniform,
        wall_s=round(time.monotonic() - t_all, 2),
        parent_100=dict(
            total_B=round(BB_RAW_40L_B + 10240 * PARAMS_PER_EXPERT_B, 4),
            micro_total=parent_micro["total"],
            micro_by_axis=parent_micro["by_axis"],
            trivia_leaks=parent_triv["leaks"],
        ),
        sweep_by_law=sweep_by_law,
        cliff_candidates=cliff_candidates,
        promotions=promotions,
    )
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Stage 2 Unconstrained Cliff Lab] Done in {report['wall_s']}s -> {out_p}", flush=True)
    return report


def run_guillotine_and_v12_promote(
    *,
    laws_tag: str = "intrinsic_laws_v1",
    out_tag: str = "guillotine_and_v12_v1",
    vault_key: str = "vault_69babafcc456",
) -> Dict[str, Any]:
    """Test the Late-Layer MoE Guillotine discovery (`L24-39 = 0` routed MoE!) AND run Full V1-V12
    verbatim transcripts on the sharpest unconstrained zero-surgery cliff winners!"""
    assert HAS_MLX
    from .circuit_microscope import build_3axis_probes
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .intrinsic_laws_xray import load_all_pure_law_maps
    from .purify_target_lab import HELDOUT_TRIVIA_PROBES
    from .run_6b_calibrated_core import audit_real_v12_passes
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    all_laws = load_all_pure_law_maps(tag=laws_tag, vault_key=vault_key)

    # Per-layer-rank A1_RouterSubspace (0 traces!)
    a1_raw = all_laws["A1_RouterSubspace"]
    a1_perl = np.zeros_like(a1_raw)
    for li in range(N_LAYERS):
        a1_perl[li] = (np.argsort(np.argsort(a1_raw[li])) / float(N_EXPERTS)).astype(np.float32)
    all_laws["A1_RouterSubspace_PerL"] = a1_perl

    # Build clean naive guillotine masks (ZERO band tuning — just one hard depth cutoff!)
    def _depth_mask(cutoff_layer: int, sub_law: Optional[np.ndarray] = None, keep_frac_early: float = 1.0) -> np.ndarray:
        m = np.zeros((N_LAYERS, N_EXPERTS), dtype=bool)
        if sub_law is None or keep_frac_early >= 0.999:
            m[:cutoff_layer, :] = True
        else:
            m_early = build_global_binary_mask_np(sub_law[:cutoff_layer], keep_frac_early)
            m[:cutoff_layer, :] = m_early
        return m

    guillotine_specs: List[Tuple[str, np.ndarray, str]] = [
        ("G1_Guillotine_L24_39_OFF",          _depth_mask(24), "zero_out"),
        ("G2_Guillotine_L20_39_OFF",          _depth_mask(20), "zero_out"),
        ("G3_LowHumThink55_on_L00_23",        _depth_mask(24, all_laws["C2_LowHum_Think"], 0.55), "zero_out"),
        ("G4_LowHumThink35_on_L00_23",        _depth_mask(24, all_laws["C2_LowHum_Think"], 0.35), "zero_out"),
        ("G5_RouterPerL55_on_L00_23",         _depth_mask(24, a1_perl, 0.55), "zero_out"),
        ("G6_A1_RouterPerL55_REROUTE_Check",  build_global_binary_mask_np(a1_perl, 0.55), "reroute"),
    ]

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    wrappers = install_binary_wrappers(e, parent_mlps)
    apply_mask_40(wrappers, None, mask_mode="zero_out")
    e.effort = "low"

    all_probes = build_3axis_probes()
    enc_k_probes = {
        "logic": [
            e.tok.encode_chat(pr["msgs"], tools=pr["tools"], add_generation_prompt=True, preserve_thinking=True)
            for pr in [p for p in all_probes if p["axis"] == "write"][:4]
        ],
        "trivia": [
            e.tok.encode_chat([{"role": "user", "content": tr["q"]}], add_generation_prompt=True)
            for tr in HELDOUT_TRIVIA_PROBES
        ],
    }
    _ = quick_k_kept_probe(e, wrappers, {"logic": enc_k_probes["logic"][:1]})
    mx.clear_cache()

    print("\n================ PART A: LATE-LAYER MOE GUILLOTINE & ZERO-TRACE CHECKS ================", flush=True)
    guil_results: List[Dict[str, Any]] = []
    for name, mask_40, mmode in guillotine_specs:
        t0 = time.monotonic()
        pinfo = compute_exact_untouched_params_B(mask_40)
        apply_mask_40(wrappers, mask_40, mask_mode=mmode)
        kk = quick_k_kept_probe(e, wrappers, enc_k_probes)
        micro = run_3axis_microscope_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        triv = eval_heldout_trivia_fast_b(e, tag=f"{out_tag}_{name}", batch_size=3, verbose=False)
        dt = time.monotonic() - t0
        m_num, _ = _parse_ratio(micro["total"])
        t_num, _ = _parse_ratio(triv["leaks"])
        print(
            f"  [{name:34s}] {pinfo['total_B']:5.2f}B ({pinfo['kept_experts']:4d} exp) | "
            f"Micro={micro['total']:5s} (R={micro['by_axis']['read']} W={micro['by_axis']['write']} T={micro['by_axis']['trust']}) | "
            f"Triv={triv['leaks']} | K(L/T)={kk['logic']:.3f}/{kk['trivia']:.3f} ({dt:.1f}s)",
            flush=True,
        )
        guil_results.append(
            dict(
                name=name,
                mask_mode=mmode,
                params=pinfo,
                micro_total=micro["total"],
                micro_num=m_num,
                micro_by_axis=micro["by_axis"],
                self_prior_gap=micro["self_prior_gap"],
                micro_fails=[pid for pid, r in micro["rows"].items() if not r["ok"]],
                trivia_leaks=triv["leaks"],
                trivia_num=t_num,
                trivia_rows=triv["rows"],
                k_kept=kk,
                wall_s=round(dt, 2),
            )
        )

    # Pick the best Guillotine + LowHum winner AND promote alongside E0@f=0.22 (9.03B) and A1_RouterPerL@f=0.55 (0 tokens!)
    best_g_idx = max(
        range(4),  # G1..G4
        key=lambda i: (1 if guil_results[i]["trivia_num"] == 0 else -guil_results[i]["trivia_num"], guil_results[i]["micro_num"], -guil_results[i]["params"]["total_B"]),
    )
    best_g_name, best_g_mask, best_g_mode = guillotine_specs[best_g_idx]

    promo_specs: List[Tuple[str, np.ndarray, str]] = [
        (f"PROMO_{best_g_name}", best_g_mask, best_g_mode),
        ("PROMO_E0_Vault_f22_9p03B", build_global_binary_mask_np(all_laws["E0_VaultEnergy_Ctrl"], 0.22), "zero_out"),
        ("PROMO_A1_RouterPerL_f55_ZeroTrace", build_global_binary_mask_np(a1_perl, 0.55), "zero_out"),
    ]
    # If G1_Guillotine_L24_39_OFF wasn't already best_g and scored >=14/18 with 0/6 trivia, promote it too!
    if best_g_idx != 0 and guil_results[0]["trivia_num"] == 0 and guil_results[0]["micro_num"] >= 14:
        promo_specs.insert(0, ("PROMO_G1_Guillotine_L24_39_OFF", guillotine_specs[0][1], "zero_out"))

    print("\n================ PART B: FULL V1-V12 ARENA + VERBATIM TRANSCRIPTS (B=3 WAVES) ================", flush=True)
    all_tids = [t.id for t in build_caveman_suite_v2()]
    v12_promotions: List[Dict[str, Any]] = []

    for pname, mask_40, mmode in promo_specs:
        pinfo = compute_exact_untouched_params_B(mask_40)
        print(f"\n>>> RUNNING FULL V1-V12: {pname} ({pinfo['total_B']:.2f}B, {pinfo['kept_experts']} untouched experts, mode={mmode}) <<<", flush=True)
        apply_mask_40(wrappers, mask_40, mask_mode=mmode)
        all_rows: List[Dict[str, Any]] = []
        for w0 in range(0, len(all_tids), 3):
            wave_ids = all_tids[w0 : w0 + 3]
            sub_v12 = run_caveman_v2_continuous(
                e,
                tag=f"{out_tag}_{pname}_w{w0 // 3}",
                model_label=pname,
                task_ids=wave_ids,
                enable_mtp_tail=False,
                save_report=False,
                verbose=True,
            )
            all_rows.extend(sub_v12.get("rows") or [])
            mx.clear_cache()

        v12 = dict(summary=summarize_caveman_rows(all_rows), rows=all_rows)
        aud = audit_real_v12_passes(v12)
        print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{pname}] ({aud['auto_passed']}/{aud['total_tasks']} auto) ---", flush=True)
        for ex in aud["excerpts"]:
            mark = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
            print(
                f"  [{ex['id']:28s}] {mark:32s} turns={ex['turns']} stop={ex['stop']:16s} | {ex['verify_detail']}",
                flush=True,
            )
            if not ex["passed"]:
                print(f"      reply: {ex['final_reply_head']!r}", flush=True)
                print(f"      think: {ex['last_think_tail']!r}", flush=True)

        v12_promotions.append(
            dict(
                name=pname,
                mask_mode=mmode,
                params=pinfo,
                v12_summary=v12["summary"],
                v12_audit=aud,
            )
        )

    net = e.model.model
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()

    CLIFF_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = CLIFF_OUT_DIR / f"{out_tag}.json"
    report = dict(
        tag=out_tag,
        laws_tag=laws_tag,
        wall_s=round(time.monotonic() - t_all, 2),
        guillotine=guil_results,
        v12_promotions=v12_promotions,
    )
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Guillotine & V1-V12 Promotions] Done in {report['wall_s']}s -> {out_p}", flush=True)
    return report


def run_v12_cliff_promotions(
    *,
    laws_tag: str = "intrinsic_laws_v1",
    out_tag: str = "cliff_v12_promotions_v1",
    vault_key: str = "vault_69babafcc456",
) -> Dict[str, Any]:
    """Run Full B=3-wave V1-V12 Arena + Verbatim Transcripts on our 4 sharpest zero-surgery cliff champions!"""
    assert HAS_MLX
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine
    from .intrinsic_laws_xray import load_all_pure_law_maps
    from .run_6b_calibrated_core import audit_real_v12_passes
    from nt_caveman_eval import build_caveman_suite_v2, summarize_caveman_rows

    t_all = time.monotonic()
    all_laws = load_all_pure_law_maps(tag=laws_tag, vault_key=vault_key)

    a1_raw = all_laws["A1_RouterSubspace"]
    a1_perl = np.zeros_like(a1_raw)
    for li in range(N_LAYERS):
        a1_perl[li] = (np.argsort(np.argsort(a1_raw[li])) / float(N_EXPERTS)).astype(np.float32)

    promo_specs: List[Tuple[str, np.ndarray, str]] = [
        ("P1_E0_Vault_f55_19p66B_Triv0",        build_global_binary_mask_np(all_laws["E0_VaultEnergy_Ctrl"], 0.55), "zero_out"),
        ("P2_E0_Vault_f22_9p03B_Triv0",         build_global_binary_mask_np(all_laws["E0_VaultEnergy_Ctrl"], 0.22), "zero_out"),
        ("P3_C2_LowHumThink_f35_13p22B_0Prompt", build_global_binary_mask_np(all_laws["C2_LowHum_Think"], 0.35), "zero_out"),
        ("P4_A1_RouterPerL_f55_19p66B_0Tokens", build_global_binary_mask_np(a1_perl, 0.55), "zero_out"),
    ]

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)
    wrappers = install_binary_wrappers(e, parent_mlps)
    e.effort = "low"

    suite = build_caveman_suite_v2()
    all_tids = [t["id"] if isinstance(t, dict) else t.id for t in suite]

    print("\n================ FULL V1-V12 ARENA + VERBATIM TRANSCRIPTS (4 ZERO-SURGERY CLIFF CHAMPIONS) ================", flush=True)
    v12_promotions: List[Dict[str, Any]] = []
    CLIFF_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = CLIFF_OUT_DIR / f"{out_tag}.json"

    for pname, mask_40, mmode in promo_specs:
        t0 = time.monotonic()
        pinfo = compute_exact_untouched_params_B(mask_40)
        print(f"\n>>> RUNNING FULL V1-V12: {pname} ({pinfo['total_B']:.2f}B, {pinfo['kept_experts']} untouched experts, mode={mmode}) <<<", flush=True)
        apply_mask_40(wrappers, mask_40, mask_mode=mmode)
        all_rows: List[Dict[str, Any]] = []
        for w0 in range(0, len(all_tids), 3):
            wave_ids = all_tids[w0 : w0 + 3]
            sub_v12 = run_caveman_v2_continuous(
                e,
                tag=f"{out_tag}_{pname}_w{w0 // 3}",
                model_label=pname,
                task_ids=wave_ids,
                enable_mtp_tail=False,
                save_report=False,
                verbose=True,
            )
            all_rows.extend(sub_v12.get("rows") or [])
            mx.clear_cache()

        v12 = dict(summary=summarize_caveman_rows(all_rows), rows=all_rows)
        aud = audit_real_v12_passes(v12)
        dt = time.monotonic() - t0
        print(f"\n--- VERBATIM TRANSCRIPT DIGEST [{pname}] ({aud['auto_passed']}/{aud['total_tasks']} auto, {dt:.1f}s) ---", flush=True)
        for ex in aud["excerpts"]:
            mark = "PASS" if ex["passed"] else f"FAIL({ex['audit_cat']})"
            print(
                f"  [{ex['id']:28s}] {mark:32s} turns={ex['turns']} stop={ex['stop']:16s} | {ex['verify_detail']}",
                flush=True,
            )
            if not ex["passed"]:
                print(f"      reply: {ex['final_reply_head']!r}", flush=True)
                print(f"      think: {ex['last_think_tail']!r}", flush=True)

        v12_promotions.append(
            dict(
                name=pname,
                mask_mode=mmode,
                params=pinfo,
                wall_s=round(dt, 2),
                v12_summary=v12["summary"],
                v12_audit=aud,
            )
        )
        # Incremental save after every champion!
        out_p.write_text(
            json.dumps(dict(tag=out_tag, laws_tag=laws_tag, wall_s=round(time.monotonic() - t_all, 2), v12_promotions=v12_promotions), indent=2),
            encoding="utf-8",
        )

    net = e.model.model
    for li in range(N_LAYERS):
        net.layers[li].mlp = parent_mlps[li]
    mx.clear_cache()
    print(f"\n[V1-V12 Cliff Promotions] Done in {time.monotonic() - t_all:.1f}s -> {out_p}", flush=True)
    return dict(tag=out_tag, v12_promotions=v12_promotions)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unconstrained Zero-Surgery Binary Cliff Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--guillotine-and-v12", action="store_true")
    ap.add_argument("--v12-only", action="store_true")
    ap.add_argument("--laws-tag", type=str, default="intrinsic_laws_v1")
    ap.add_argument("--tag", type=str, default="unconstrained_cliff_v1")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--laws", type=str, default="", help="Comma-separated law keys (empty = default 6-law bake-off)")
    ap.add_argument("--fracs", type=str, default="1.0,0.65,0.45,0.30,0.20,0.14,0.10,0.06")
    ap.add_argument("--mask-mode", choices=["zero_out", "reroute"], default="zero_out")
    ap.add_argument("--per-layer-uniform", action="store_true")
    ap.add_argument("--promote-top-k", type=int, default=3)
    ap.add_argument("--skip-v12", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.v12_only:
        run_v12_cliff_promotions(
            laws_tag=args.laws_tag,
            out_tag=args.tag,
            vault_key=args.vault,
        )
        return

    if args.guillotine_and_v12:
        run_guillotine_and_v12_promote(
            laws_tag=args.laws_tag,
            out_tag=args.tag,
            vault_key=args.vault,
        )
        return

    law_keys = [x.strip() for x in args.laws.split(",") if x.strip()] or None
    fracs = [float(x.strip()) for x in args.fracs.split(",") if x.strip()]
    run_stage2_expert_cliff(
        laws_tag=args.laws_tag,
        out_tag=args.tag,
        vault_key=args.vault,
        law_keys=law_keys,
        fracs=fracs,
        mask_mode=args.mask_mode,
        per_layer_uniform=bool(args.per_layer_uniform),
        promote_top_k=args.promote_top_k,
        skip_v12=bool(args.skip_v12),
    )


if __name__ == "__main__":
    main()
