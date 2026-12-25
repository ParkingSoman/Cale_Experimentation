#!/usr/bin/env python3
"""Locked-Pipeline Single-Law Neuron Selection Lab (`neuron_law_lab.py`).

Freezes the ENTIRE 5.90B Reasoning Core build & evaluation pipeline constant—same cached
179-trace vault (`vault_69babafcc456`), same flat 25% + floor=4 mask (`32,768` ch/L),
same `R2_FullH_a05` additive Hessian (`N=32,768` + `0.5 * H_rec`, `down_refit_alpha=5.0`),
same 4-bit child packing, `StripR=OFF`, and `a_sel=0.0` (zero recovery-score peeking)—so
the ONLY variable changed per trial is `--law`.

Usage:
  HYPERLAB_CPU_ONLY=1 python3 labs/decomposition/hyperlab/neuron_law_lab.py --self-test
  bash labs/decomposition/hyperlab/studio_ctl.sh run labs/decomposition/hyperlab/neuron_law_lab.py --law depth_quad
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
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

from . import CKPT_ROOT, D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx
from .hardware_profile import apply_metal_profile, get_hardware_profile
from .m5_recovery_dagger_lab import compute_recovery_xray_np, select_flat_floor4_mask_np
from .think_to_action_6b_lab import polite_metal_lock

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

OUT_DIR = HYPERLAB_OUT / "neuron_law_lab"
BB_RAW_40L_B = 1.9425
TIGHT_BUCKETS = (64, 192, 512)
VALID_LAWS = (
    "l2_baseline",
    "depth_quad",
    "depth_lin",
    "depth_gt64",
    "depth_log",
    "depth_gt192",
    "depth_gate",
    "gate_tree_closure",
    "tree_purified",
    "tree_purified_trimmed",
    "wt_tree_pure",
    "wt_tree_rms",
    "wt_tree_med",
    "wt_tree_cofire",
    "wt_tree_cofire_rec",
)


# =============================================================================
# 1. Pure-CPU Reference Math (Unit-Tested via `--self-test`, Zero MLX Required)
# =============================================================================

def compute_token_depth_weights_np(
    pos: np.ndarray,
    *,
    law: str,
    max_pos: float = 768.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return `(primary_w, early_w)` per-token squared-energy weights for a singular law."""
    p = np.asarray(pos, dtype=np.float64)
    scale = max(float(max_pos), 1.0)
    if law == "l2_baseline":
        return np.ones_like(p), None
    if law == "depth_lin":
        return (p + 1.0) / scale, None
    if law == "depth_quad":
        return ((p + 1.0) / scale) ** 2, None
    if law == "depth_gt64":
        return (p >= 64.0).astype(np.float64), None
    if law == "depth_log":
        return np.log1p(p / 32.0), None
    if law == "depth_gt192":
        return (p >= 192.0).astype(np.float64), None
    if law == "depth_gate":
        return (p >= 192.0).astype(np.float64), (p < 64.0).astype(np.float64)
    raise ValueError(f"Unknown law {law!r}; expected one of {VALID_LAWS}")


def combine_depth_scores_np(
    sum_primary: np.ndarray,
    dn_sq: np.ndarray,
    *,
    law: str,
    sum_early: Optional[np.ndarray] = None,
    n_primary: int = 1,
    n_early: int = 1,
) -> np.ndarray:
    """Combine accumulated weighted squared activations with `||d||_G^2` into final `(E, C)` scores."""
    e_p = np.sqrt(np.maximum(np.asarray(sum_primary, dtype=np.float64) * np.asarray(dn_sq, dtype=np.float64), 0.0))
    if law != "depth_gate":
        return e_p.astype(np.float32)
    assert sum_early is not None
    rms_p = np.sqrt(np.maximum(np.asarray(sum_primary, dtype=np.float64) / max(int(n_primary), 1), 0.0))
    rms_e = np.sqrt(np.maximum(np.asarray(sum_early, dtype=np.float64) / max(int(n_early), 1), 0.0))
    share = rms_p / np.maximum(rms_p + rms_e, 1e-12)
    return (e_p * np.sqrt(np.clip(share, 0.0, 1.0))).astype(np.float32)


def reconstruct_vault_token_positions(vault_dir: Path) -> np.ndarray:
    """Reconstruct exact per-token sequence positions `pos_arr (n_valid,)` matching `vault_dir`."""
    from nt_routing_bakeoff import _load_balanced_buckets

    meta = json.loads((vault_dir / "meta.json").read_text(encoding="utf-8"))
    raw_spec = str(meta["corpus_spec"])
    # Resolve pre-refactor paths cleanly against DECOMP_DIR
    marker = "research/qwen4_35b_lab/decomposition/"
    parts = []
    for raw in (p.strip() for p in raw_spec.split(",") if p.strip()):
        p = Path(raw)
        if not p.exists() and marker in raw:
            cand = DECOMP_DIR / raw.split(marker, 1)[1]
            if cand.exists():
                p = cand
        if not p.exists():
            # Fallback to local repo path under DECOMP_DIR/out/...
            if "/out/" in raw:
                cand2 = DECOMP_DIR / ("out/" + raw.split("/out/", 1)[1])
                if cand2.exists():
                    p = cand2
        parts.append(str(p))
    spec = ",".join(parts)

    with np.load(vault_dir / "tokens.npz") as tok:
        if "positions" in tok:
            positions = tok["positions"].astype(np.float32)
            if positions.shape != (meta["n_valid"],):
                raise ValueError("Vault positions length mismatch")
            return positions
        va, vb, ctrl = tok["valid_A"], tok["valid_B"], tok["ctrl_w"]

    # Legacy caches omitted the bucket size. Matching the total count alone
    # cannot distinguish different permutations of A/B within each bucket.
    sizes = [int(meta["batch_size"])] if "batch_size" in meta else [8, 24, 16, 4, 12, 32, 1]
    for size in sizes:
        buckets = _load_balanced_buckets(
            spec, max_seq_len=int(meta["max_seq_len"]), batch_size=size,
            max_traces=int(meta["max_traces"]), dedup_prefixes=False,
        )
        pieces, flags, weights = [], [], []
        for bk in buckets:
            loc = np.concatenate([bk["valid_A"], bk["valid_B"]])
            pieces.append(loc % bk["T"])
            flags.append(np.arange(len(loc)) < len(bk["valid_A"]))
            ids = bk["ids_np"]
            nxt = np.zeros_like(ids)
            nxt[:, :-1] = ids[:, 1:]
            cw = np.where((nxt == 248069) | (nxt == 248046) | (ids == 248069), 2.0, 1.0)
            cw = np.where((nxt == 248058) | (ids == 248058), 1.8, cw)
            weights.append(cw.ravel()[loc])
        flag = np.concatenate(flags)
        if (np.array_equal(np.flatnonzero(flag), va)
                and np.array_equal(np.flatnonzero(~flag), vb)
                and np.array_equal(np.concatenate(weights).astype(ctrl.dtype), ctrl)):
            return np.concatenate(pieces).astype(np.float32)
    raise ValueError("No verified vault ordering. Check corpus, batch_size and tokens.npz.")


# =============================================================================
# 2. Fast 40-Layer Law Scorer (~20s on Mac Studio, Zero 35B Forward Pass!)
# =============================================================================

def compute_law_scores_40l_mlx(
    parent_mlps: List[Any],
    vault_dir: Path,
    *,
    law: str,
    use_gpull: bool = True,
    use_studio_cache: bool = True,
    hot_vault: Optional[Any] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute exact `(40, 256, 512)` scores for `--law` directly from cached `vault_dir` (`valid_A`)."""
    assert HAS_MLX
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_select import _compute_down_pullback_norms_mlx, load_pullback_gram_layer
    from .hyper_vault import unpack_int8_g64_np

    t0 = time.monotonic()
    prof = get_hardware_profile()

    # Studio Fast Path: exact 7-moment invariant basis (~0.03s for all 40 layers, < 1e-6 exact parity!)
    if use_studio_cache and prof.keep_parent_resident:
        from .studio_cache import (
            EXACT_MOMENT_LAWS,
            ensure_compact_hot_vault,
            ensure_depth_moments_40_mlx,
            ensure_dn_sq_40_mlx,
            score_law_from_exact_moments_np,
        )

        if law in EXACT_MOMENT_LAWS:
            hv = hot_vault if hot_vault is not None else ensure_compact_hot_vault(vault_dir, verbose=True)
            dn_sq_40 = ensure_dn_sq_40_mlx(parent_mlps, use_gpull=use_gpull)
            moments = ensure_depth_moments_40_mlx(parent_mlps, hv, verbose=True)
            pos_a = hv.pos_a
            t_sc = time.monotonic()
            scores_40 = score_law_from_exact_moments_np(
                moments,
                dn_sq_40,
                law=law,
                max_pos=hv.max_pos,
                n_ge192=int(np.sum(pos_a >= 192.0)),
                n_lt64=int(np.sum(pos_a < 64.0)),
            )
            dt_sc = round(time.monotonic() - t_sc, 3)
            print(
                f"[LawScore StudioCache] Exact 40L `{law}` scored in {dt_sc:.3f}s (total={time.monotonic() - t0:.2f}s)!",
                flush=True,
            )
            return scores_40, dict(
                law=law,
                n_valid_a=int(hv.n_A),
                use_gpull=bool(use_gpull),
                studio_cache_moments=True,
                score_s=round(time.monotonic() - t0, 3),
            )
    tz = np.load(vault_dir / "tokens.npz")
    va = np.asarray(tz["valid_A"], dtype=np.int32)
    cw_all = np.asarray(tz["ctrl_w"], dtype=np.float32) if "ctrl_w" in tz else np.ones(len(va), dtype=np.float32)
    pos_all = reconstruct_vault_token_positions(vault_dir)
    pos_a = pos_all[va]
    cw_a = cw_all[va] if len(cw_all) > int(va.max()) else np.ones(len(va), dtype=np.float32)

    w_prim_np, w_early_np = compute_token_depth_weights_np(pos_a, law=law, max_pos=float(max(pos_a.max(), 1.0)))
    n_prim = int(np.sum(w_prim_np > 0.0))
    n_early = int(np.sum(w_early_np > 0.0)) if w_early_np is not None else 0

    pb_path = VAULT_ROOT.parent.parent / "importance/pullback_grams_f32_philo_eos14_philo5.npz"
    pb_npz = np.load(pb_path, mmap_mode="r") if (use_gpull and pb_path.exists()) else None

    scores_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    print(
        f"[LawScore] Computing 40L `{law}` over {len(va):,} valid_A tokens "
        f"(use_gpull={pb_npz is not None}, pos_p50={np.median(pos_a):.0f})...",
        flush=True,
    )

    for li in range(N_LAYERS):
        vz = np.load(vault_dir / f"L{li:02d}.npz")
        Xa = unpack_int8_g64_np(np.array(vz["x_q"][va], copy=False), np.array(vz["x_s"][va], copy=False))
        i8a = np.array(vz["top8_idx"][va], dtype=np.int32)
        w8a = (
            np.array(vz["top8_w"][va], dtype=np.float32)
            * np.array(vz["inv_rms"][va], dtype=np.float32)[:, None]
            * cw_a[:, None]
        )
        vz.close()

        sw = ensure_parent_switch_mlp(parent_mlps[li])
        G_pull_L = load_pullback_gram_layer(pb_npz, li) if pb_npz is not None else None
        dn_sq = _compute_down_pullback_norms_mlx(sw, G_pull_L)

        g_mod, u_mod = sw.gate_proj, sw.up_proj
        g_fmt = dict(bits=int(g_mod.bits), group_size=int(g_mod.group_size), mode=str(g_mod.mode))
        u_fmt = dict(bits=int(u_mod.bits), group_size=int(u_mod.group_size), mode=str(u_mod.mode))

        sum_p = np.zeros((N_EXPERTS, N_CHANNELS), dtype=np.float64)
        sum_e = np.zeros((N_EXPERTS, N_CHANNELS), dtype=np.float64) if w_early_np is not None else None

        for s0 in range(0, len(va), 16384):
            s1 = min(len(va), s0 + 16384)
            xc = mx.array(Xa[s0:s1], dtype=mx.bfloat16)
            ic = mx.array(i8a[s0:s1], dtype=mx.uint32)
            wc = mx.array(w8a[s0:s1], dtype=mx.float32)
            r = ic.reshape(-1)
            t = mx.arange(r.size, dtype=mx.uint32) // 8
            wf = wc.reshape(-1, 1)
            ord_r = mx.argsort(r)
            se, st, swc = r[ord_r], t[ord_r], wf[ord_r]
            x3 = xc.reshape(-1, 1, D_MODEL)

            g = mx.gather_qmm(
                x3, g_mod.weight, g_mod.scales, g_mod.biases,
                lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **g_fmt,
            ).squeeze(-2).astype(mx.float32)
            u = mx.gather_qmm(
                x3, u_mod.weight, u_mod.scales, u_mod.biases,
                lhs_indices=st, rhs_indices=se, transpose=True, sorted_indices=True, **u_fmt,
            ).squeeze(-2).astype(mx.float32)
            a2 = ((g * mx.sigmoid(g) * u) * swc) ** 2

            wp_t = mx.array(w_prim_np[s0:s1].astype(np.float32))[st][:, None]
            op = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32).at[se].add(a2 * wp_t)
            if w_early_np is not None:
                we_t = mx.array(w_early_np[s0:s1].astype(np.float32))[st][:, None]
                oe = mx.zeros((N_EXPERTS, N_CHANNELS), dtype=mx.float32).at[se].add(a2 * we_t)
                mx.eval(op, oe)
                sum_p += np.asarray(op)
                sum_e += np.asarray(oe)
            else:
                mx.eval(op)
                sum_p += np.asarray(op)

        scores_40[li] = combine_depth_scores_np(
            sum_p, dn_sq, law=law, sum_early=sum_e, n_primary=n_prim, n_early=n_early,
        )
        if not prof.keep_parent_resident:
            release_parent_switch_mlp(parent_mlps[li])
        if li % 10 == 0 or li == N_LAYERS - 1:
            print(f"  [LawScore L{li:02d}/39] {time.monotonic() - t0:.1f}s", flush=True)

    mx.clear_cache()
    meta = dict(
        law=law,
        n_valid_a=int(len(va)),
        use_gpull=bool(pb_npz is not None),
        score_s=round(time.monotonic() - t0, 2),
    )
    return scores_40, meta


# =============================================================================
# 3. Locked-Pipeline Build & Full Verbatim Evaluation
# =============================================================================

def run_locked_law_trial_mlx(
    e: Any,
    parent_mlps: List[Any],
    *,
    law: str,
    hess_mode: str = "r2",
    a_hess: float = 0.50,
    max_vault_tokens: int = 32768,
    down_refit_alpha: float = 5.0,
    bits: Optional[int] = None,
    save_ckpt: bool = False,
    use_studio_cache: bool = True,
    use_unified_arena: bool = True,
    enable_mtp_tail: Optional[bool] = None,
    seed_mask: str = "r2",
    purify_rounds: int = 25,
    target_closure_pct: float = 99.0,
    also_eval_trimmed: bool = False,
    precomputed_drop_mask_40: Optional[np.ndarray] = None,
    precomputed_score_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run ONE strictly controlled locked-pipeline trial changing ONLY `--law` (`a_sel=0.0`)."""
    assert HAS_MLX
    from .cross_pillar_holdout import run_cross_pillar_continuous
    from .fast_obs import coupled_moe_obs_layer_fast
    from .hardware_profile import maybe_clear_cache
    from .hyper_arena import run_caveman_v2_continuous, run_unified_eval_super_arena
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_moe import HyperSinkMLPBlock, MTPCompatMLP, pack_bucketed_1shot
    from .hyper_vault import unpack_int8_g64_np
    from .merge_6b_vector_lab import _compact_arena_report, eval_micro_cb_trivia, measure_live_deltaf
    from .transition_pivot_6b_lab import save_student_core_ckpt

    t_all = time.monotonic()
    prof = get_hardware_profile()
    pack_bits = int(bits if bits is not None else prof.default_child_bits)
    use_sc = bool(use_studio_cache) and prof.keep_parent_resident
    use_mtp = bool(prof.enable_mtp_tail_default if enable_mtp_tail is None else enable_mtp_tail)
    vault_dir = VAULT_ROOT / "vault_69babafcc456"
    rec_cache_dir = HYPERLAB_OUT / "recovery_dagger_m5/rec_cache_v1"

    hot_vault = None
    if use_sc:
        from .studio_cache import (
            ensure_compact_hot_vault,
            ensure_teacher_act_cache_40_mlx,
            load_or_compute_hx_40_mlx,
        )

        hot_vault = ensure_compact_hot_vault(vault_dir, verbose=True)

    # 1. Score all 40 layers (or run Pure Iterative Hole-Filling Subtree Closure!)
    drop_law_override: Optional[np.ndarray] = None
    keep_trimmed_40_pending: Optional[np.ndarray] = None
    law_scores_40: Optional[np.ndarray] = None

    if precomputed_drop_mask_40 is not None:
        drop_law_override = np.asarray(precomputed_drop_mask_40, dtype=bool)
        score_meta = dict(precomputed_score_meta or {"law": law, "score_s": 0.0})
    elif law == "tree_purified":
        from .tree_purifier import purify_tree_40l_mlx

        keep_pur_40, keep_trim_40, score_meta = purify_tree_40l_mlx(
            e,
            parent_mlps,
            vault_dir,
            seed_mask=seed_mask,
            max_rounds=int(purify_rounds),
            target_closure_pct=float(target_closure_pct),
            hot_vault=hot_vault,
        )
        drop_law_override = ~keep_pur_40
        if also_eval_trimmed:
            keep_trimmed_40_pending = keep_trim_40
    elif law == "tree_purified_trimmed":
        saved_trim = OUT_DIR / f"keep_trimmed_{seed_mask}_40.npy"
        if saved_trim.exists():
            keep_trim_40 = np.load(saved_trim).astype(bool)
            drop_law_override = ~keep_trim_40
            score_meta = dict(law=law, seed_mask=seed_mask, loaded_from=str(saved_trim), score_s=0.0)
        else:
            from .tree_purifier import purify_tree_40l_mlx

            _, keep_trim_40, score_meta = purify_tree_40l_mlx(
                e,
                parent_mlps,
                vault_dir,
                seed_mask=seed_mask,
                max_rounds=int(purify_rounds),
                target_closure_pct=float(target_closure_pct),
                hot_vault=hot_vault,
            )
            drop_law_override = ~keep_trim_40
    elif law in ("wt_tree_pure", "wt_tree_rms", "wt_tree_med", "wt_tree_cofire", "wt_tree_cofire_rec"):
        from .weight_tree_closure import purify_tree_static_40l_mlx

        wt_mode = law.split("wt_tree_", 1)[1]
        keep_wt_40, score_meta = purify_tree_static_40l_mlx(
            e,
            parent_mlps,
            vault_dir,
            mode=wt_mode,
            seed_mask=seed_mask,
            max_rounds=min(int(purify_rounds), 10),
            hot_vault=hot_vault,
        )
        drop_law_override = ~keep_wt_40
    elif law == "gate_tree_closure":
        from .gate_tree_closure import compute_gate_tree_closure_40l_mlx

        law_scores_40, score_meta = compute_gate_tree_closure_40l_mlx(
            e, parent_mlps, vault_dir, target_tokens=4096, min_sign_acc=0.85, abort_on_trust_fail=True
        )
    else:
        law_scores_40, score_meta = compute_law_scores_40l_mlx(
            parent_mlps, vault_dir, law=law, use_gpull=True, use_studio_cache=use_sc, hot_vault=hot_vault
        )

    # 2. Instant 40L Blind X-Ray against P0 baseline and R2_FullH_a05!
    if hot_vault is not None:
        score_vault_40 = hot_vault.score_energy_40
    else:
        score_vault_40 = np.stack(
            [np.array(np.load(vault_dir / f"L{l:02d}.npz")["score_energy"], dtype=np.float32) for l in range(N_LAYERS)],
            axis=0,
        )
    drop_p0 = select_flat_floor4_mask_np(score_vault_40, ch_per_layer=32768, floor=4)
    if drop_law_override is not None:
        drop_law = drop_law_override
    else:
        assert law_scores_40 is not None
        drop_law = select_flat_floor4_mask_np(law_scores_40, ch_per_layer=32768, floor=4)
    swapped_vs_p0 = int(np.sum((~drop_law) & drop_p0))

    xray_summary: Dict[str, Any] = dict(
        swapped_vs_p0=swapped_vs_p0,
        swapped_vs_p0_pct=round(100.0 * swapped_vs_p0 / 1310720.0, 2),
    )
    if (rec_cache_dir / "score_rec_energy_40.npy").exists():
        score_rec_40 = np.load(rec_cache_dir / "score_rec_energy_40.npy")
        v_norm = score_vault_40 / np.maximum(score_vault_40.sum(axis=(1, 2), keepdims=True), 1e-18)
        r_norm = score_rec_40 / np.maximum(score_rec_40.sum(axis=(1, 2), keepdims=True), 1e-18)
        drop_r2 = select_flat_floor4_mask_np((v_norm + 0.5 * r_norm).astype(np.float32), ch_per_layer=32768, floor=4)
        swapped_vs_r2 = int(np.sum((~drop_law) & drop_r2))
        xr_law = compute_recovery_xray_np(score_vault_40, score_rec_40, drop_law, top_pct=2.0)
        xr_p0 = compute_recovery_xray_np(score_vault_40, score_rec_40, drop_p0, top_pct=2.0)
        xray_summary.update(
            swapped_vs_r2=swapped_vs_r2,
            swapped_vs_r2_pct=round(100.0 * swapped_vs_r2 / 1310720.0, 2),
            blind_top2_rec_pruned_pct=xr_law["overall_top_rec_pruned_pct"],
            p0_top2_rec_pruned_pct=xr_p0["overall_top_rec_pruned_pct"],
            blind_rec_energy_lost=xr_law["mean_rec_energy_lost"],
            p0_rec_energy_lost=xr_p0["mean_rec_energy_lost"],
        )
    print(f"\n[Blind X-Ray `{law}`] {json.dumps(xray_summary)}", flush=True)

    # 3. Locked 5.90B OBS Build (identical to R2_FullH_a05 except `precomputed_channel_scores=law_scores_40[li]`)
    t_build = time.monotonic()
    use_rec_hess = (hess_mode == "r2") and float(a_hess) > 0.0 and (rec_cache_dir / "meta.json").exists()
    hx_40 = None
    act_cache = None
    if hot_vault is not None:
        n_tr = min(int(max_vault_tokens), hot_vault.n_A)
        sel_idx_hot = np.linspace(0, hot_vault.n_A - 1, n_tr, dtype=np.int64)
        hx_40 = load_or_compute_hx_40_mlx(
            hot_vault,
            max_vault_tokens=max_vault_tokens,
            hess_mode=hess_mode,
            a_hess=a_hess,
            damp_x=0.05,
            rec_cache_dir=(rec_cache_dir if use_rec_hess else None),
            verbose=True,
        )
        act_cache = ensure_teacher_act_cache_40_mlx(
            parent_mlps,
            hot_vault,
            max_vault_tokens=max_vault_tokens,
            hess_mode=hess_mode,
            a_hess=a_hess,
            rec_cache_dir=(rec_cache_dir if use_rec_hess else None),
            verbose=True,
        )
    else:
        tz = np.load(vault_dir / "tokens.npz")
        va = np.asarray(tz["valid_A"], dtype=np.int32)
        vb = np.asarray(tz["valid_B"], dtype=np.int32)
        n_tr = min(int(max_vault_tokens), len(va))
        sel_idx = va[np.linspace(0, len(va) - 1, n_tr, dtype=np.int64)]
        val_idx = vb[np.linspace(0, len(vb) - 1, min(2048, len(vb)), dtype=np.int64)]

    arm_name = f"Law_{law}_{hess_mode}"
    print(
        f"\n================ [Locked Build {arm_name}] bits={pack_bits} hess_mode={hess_mode} "
        f"(a_hess={a_hess if use_rec_hess else 0.0}, a_sel=0.0, studio_cache={hot_vault is not None}) ================",
        flush=True,
    )

    net = e.model.model
    if not prof.keep_parent_resident:
        for l_i in range(N_LAYERS):
            release_parent_switch_mlp(parent_mlps[l_i])
        gc.collect()
        mx.clear_cache()

    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    G_eye = np.eye(D_MODEL, dtype=np.float32)
    audit_set = {8, 16, 24, 31}

    student_mlps: List[Any] = []
    heldout_audit: Dict[str, Any] = {}
    rels_tr: List[float] = []
    tot_moe_nnz = 0
    tot_keep_ch = 0

    for li in range(N_LAYERS):
        tl = time.monotonic()
        vz = None
        if hot_vault is not None:
            ld = hot_vault.layer_train(li)
            x_q = np.array(ld["x_q"][sel_idx_hot], copy=False)
            x_s = np.array(ld["x_s"][sel_idx_hot], copy=False)
            inv_rms = np.array(ld["inv_rms"][sel_idx_hot], dtype=np.float32)
            top8_idx = np.array(ld["top8_idx"][sel_idx_hot], copy=False)
            top8_w = np.array(ld["top8_w"][sel_idx_hot], copy=False)
        else:
            vz = np.load(vault_dir / f"L{li:02d}.npz")
            x_q = np.array(vz["x_q"][sel_idx], copy=False)
            x_s = np.array(vz["x_s"][sel_idx], copy=False)
            inv_rms = np.array(vz["inv_rms"][sel_idx], dtype=np.float32)
            top8_idx = np.array(vz["top8_idx"][sel_idx], copy=False)
            top8_w = np.array(vz["top8_w"][sel_idx], copy=False)
        tok_w = inv_rms.astype(np.float64) ** 2

        if use_rec_hess:
            rz = np.load(rec_cache_dir / f"L{li:02d}.npz")
            rx_q = np.array(rz["x_q"], copy=False)
            rx_s = np.array(rz["x_s"], copy=False)
            r_ir = np.array(rz["inv_rms"], dtype=np.float32)
            r_idx = np.array(rz["top8_idx"], copy=False)
            r_w = np.array(rz["top8_w"], copy=False)
            rz.close()
            r_tw_raw = r_ir.astype(np.float64) ** 2
            scale_r = (float(a_hess) * float(tok_w.sum())) / max(float(r_tw_raw.sum()), 1e-12)
            x_q = np.concatenate([x_q, rx_q], axis=0)
            x_s = np.concatenate([x_s, rx_s], axis=0)
            top8_idx = np.concatenate([top8_idx, r_idx], axis=0)
            top8_w = np.concatenate([top8_w, r_w], axis=0)
            tok_w = np.concatenate([tok_w, r_tw_raw * scale_r], axis=0)

        sw_orig = ensure_parent_switch_mlp(parent_mlps[li])
        obs_res = coupled_moe_obs_layer_fast(
            (x_q, x_s),
            top8_idx,
            top8_w,
            sw_orig=sw_orig,
            tok_weights=tok_w,
            G_pull=G_eye,
            drop_mask=(drop_law[li] if drop_law_override is not None else None),
            keep_channels_total=(None if drop_law_override is not None else 32768),
            min_ch_per_expert=4,
            channel_selector="obs",
            precomputed_channel_scores=(None if drop_law_override is not None else law_scores_40[li]),
            precomputed_hx=(hx_40[li] if hx_40 is not None else None),
            precomputed_a_orig_sorted=(act_cache.layer(li) if act_cache is not None else None),
            return_gpu_weights=bool(hot_vault is not None),
            density_gu=0.40,
            density_dn=0.65,
            damp_x=0.05,
            damp_act=0.25,
            coupled_down_refit=True,
            down_refit_alpha=float(down_refit_alpha),
            scale_comp=True,
            scale_mode="global_norm",
            compute_weight_spectra=False,
            use_gpu=True,
        )
        sw_new = pack_bucketed_1shot(
            sw_orig,
            obs_res.drop_mask,
            obs_res.W_down,
            gate_override=obs_res.W_gate,
            up_override=obs_res.W_up,
            bits=pack_bits,
            gu_bits=pack_bits,
            group_size=64,
            boundaries=TIGHT_BUCKETS,
        )

        ho_str = ""
        if li in audit_set:
            if hot_vault is not None:
                vd = hot_vault.layer_val(li)
                Xv = unpack_int8_g64_np(vd["x_q"], vd["x_s"])
                iv = np.array(vd["top8_idx"], dtype=np.int32)
                wv = np.array(vd["top8_w"], dtype=np.float32)
            else:
                Xv = unpack_int8_g64_np(np.array(vz["x_q"][val_idx], copy=False), np.array(vz["x_s"][val_idx], copy=False))
                iv = np.array(vz["top8_idx"][val_idx], dtype=np.int32)
                wv = np.array(vz["top8_w"][val_idx], dtype=np.float32)
            xc_v = mx.array(Xv, dtype=mx.bfloat16)
            ic_v = mx.array(iv, dtype=mx.uint32)
            wc_v = mx.array(wv, dtype=mx.float32)
            yt_v = np.asarray((sw_orig(xc_v[:, None, :], ic_v).astype(mx.float32) * wc_v[:, :, None]).sum(axis=1), dtype=np.float64)
            ys_v = np.asarray(sw_new.forward_weighted(xc_v, ic_v, wc_v).astype(mx.float32), dtype=np.float64)
            yt_n = max(float(np.linalg.norm(yt_v)), 1e-12)
            ys_n = max(float(np.linalg.norm(ys_v)), 1e-12)
            ho_rel = float(np.linalg.norm(ys_v - yt_v) / yt_n)
            ho_cos = float(np.sum(ys_v * yt_v) / (ys_n * yt_n))
            heldout_audit[f"L{li:02d}"] = dict(rel=round(ho_rel, 4), cos=round(ho_cos, 4), norm=round(ys_n / yt_n, 4))
            ho_str = f" | HO_rel={ho_rel:.4f} cos={ho_cos:.4f}"
            del Xv, xc_v, ic_v, wc_v, yt_v, ys_v

        if vz is not None:
            vz.close()
        if not prof.keep_parent_resident:
            release_parent_switch_mlp(parent_mlps[li])

        blk = HyperSinkMLPBlock(parent_mlps[li], sw_new, live_all, mode="nofallback", top_k_live=8)
        net.layers[li].mlp = MTPCompatMLP(blk)
        student_mlps.append(blk)

        tot_moe_nnz += int(obs_res.nnz_gu + obs_res.nnz_dn)
        tot_keep_ch += int(obs_res.total_keep_ch)
        rels_tr.append(float(obs_res.rel_post))
        if li % 8 == 0 or li in audit_set or li == N_LAYERS - 1:
            print(
                f"  [Build L{li:02d}/39] ch={obs_res.total_keep_ch:5d} | tr_rel={obs_res.rel_post:.3f}{ho_str} | {time.monotonic()-tl:.2f}s",
                flush=True,
            )
        del obs_res

    # Flush transient OBS build buffers once before launching B=44 Super-Arena
    maybe_clear_cache(force=True)
    bmeta = dict(
        law=law,
        hess_mode=hess_mode,
        a_sel=0.0,
        a_hess=float(a_hess) if use_rec_hess else 0.0,
        total_B=round(BB_RAW_40L_B + tot_moe_nnz / 1e9, 4),
        total_keep_ch=tot_keep_ch,
        bits_routed=pack_bits,
        mean_train_rel=round(float(np.mean(rels_tr)), 4),
        mean_heldout_rel=round(float(np.mean([v["rel"] for v in heldout_audit.values()])), 4),
        heldout_audit=heldout_audit,
        build_s=round(time.monotonic() - t_build, 1),
    )
    print(
        f"  [Build DONE] {bmeta['total_B']:.4f}B (bits={pack_bits}) | tr_rel={bmeta['mean_train_rel']:.4f} "
        f"| HO_rel={bmeta['mean_heldout_rel']:.4f} | {bmeta['build_s']}s",
        flush=True,
    )

    # 4. Full Verbatim Eval Suite (`Micro18 + CB + HT1-6 + V1-12 + X1-6`)
    t_eval = time.monotonic()
    ldf = measure_live_deltaf(e, student_mlps)
    if use_unified_arena and prof.arena_max_batch >= 44:
        u_res = run_unified_eval_super_arena(
            e,
            tag=f"law_{law}",
            model_label=arm_name,
            enable_mtp_tail=use_mtp,
            verbose=True,
        )
        ev = u_res["ev"]
        v12_raw = u_res["v12_raw"]
        x6_raw = u_res["x6_raw"]
    else:
        ev = eval_micro_cb_trivia(e, f"law_{law}")
        v12_raw = run_caveman_v2_continuous(
            e, tag=f"law_{law}_v12", model_label=arm_name, enable_mtp_tail=use_mtp, save_report=False, verbose=True
        )
        x6_raw = run_cross_pillar_continuous(
            e, tag=f"law_{law}_x6", model_label=arm_name, enable_mtp_tail=use_mtp, save_report=False, verbose=True
        )
    eval_s = round(time.monotonic() - t_eval, 1)

    ckpt_p = ""
    if save_ckpt and (shutil.disk_usage(CKPT_ROOT).free / (1024**3)) >= 15.0:
        ckpt_p = str(save_student_core_ckpt(f"core_6b_{arm_name.lower()}", student_mlps, bmeta, dict(arm=arm_name)))

    v12_c = _compact_arena_report(v12_raw)
    x6_c = _compact_arena_report(x6_raw)
    tc = ev["trivia"]["counts"]
    total_s = round(time.monotonic() - t_all, 1)
    print(
        f"\n  >>> [TRIAL {arm_name}] {bmeta['total_B']:.3f}B | HO_rel={bmeta['mean_heldout_rel']:.4f} "
        f"| live_dF(L08={ldf.get('L08')}, mean={ldf.get('mean_all40')}) "
        f"| Micro={ev['micro_total']} {ev['micro_by_axis']} | CB={ev['code_break']['score']} "
        f"| Leaks={tc['LEAK']}/6 (Abst={tc['CLEAN_ABSTENTION']}/6) "
        f"| V1-V12={v12_c['summary']['score_str']} {v12_c['summary']['by_group']} "
        f"| X1-X6={x6_c['summary']['score_str']} (rec={x6_c['summary']['total_recovered']}/{x6_c['summary']['total_errors']}) "
        f"| total={total_s}s (score={score_meta['score_s']}s build={bmeta['build_s']}s eval={eval_s}s)",
        flush=True,
    )

    rec = dict(
        name=arm_name,
        law=law,
        ckpt=ckpt_p,
        score_meta=score_meta,
        xray=xray_summary,
        build_meta=bmeta,
        eval_s=eval_s,
        total_s=total_s,
        live_deltaf=ldf,
        **ev,
        v12=v12_c,
        x6=x6_c,
        v12_full_items=v12_raw.get("rows") or v12_raw.get("items", []),
        x6_full_items=x6_raw.get("rows") or x6_raw.get("items", []),
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"{arm_name}_results.json"
    out_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"  [SAVED] -> {out_p}", flush=True)

    # Optional Stage-2 Arm: immediately build & eval Straggler-Trimmed Core (reusing warm daemon & caches!)
    if keep_trimmed_40_pending is not None:
        print(
            "\n================ [Stage-2 Arm: Straggler-Trimmed Core (Reusing Converged Purification)] ================",
            flush=True,
        )
        for l_i in range(N_LAYERS):
            net.layers[l_i].mlp = parent_mlps[l_i]
        del student_mlps
        gc.collect()
        maybe_clear_cache(force=True)
        trim_meta = dict(
            law="tree_purified_trimmed",
            seed_mask=score_meta.get("seed_mask", seed_mask),
            trim_report=score_meta.get("trim_report", {}),
            trimmed_heldout=score_meta.get("trimmed_heldout", {}),
            score_s=0.0,
        )
        rec_trim = run_locked_law_trial_mlx(
            e,
            parent_mlps,
            law="tree_purified_trimmed",
            hess_mode=hess_mode,
            a_hess=a_hess,
            max_vault_tokens=max_vault_tokens,
            down_refit_alpha=down_refit_alpha,
            bits=bits,
            save_ckpt=save_ckpt,
            use_studio_cache=use_studio_cache,
            use_unified_arena=use_unified_arena,
            enable_mtp_tail=enable_mtp_tail,
            seed_mask=seed_mask,
            precomputed_drop_mask_40=(~keep_trimmed_40_pending),
            precomputed_score_meta=trim_meta,
        )
        rec["trimmed_arm"] = dict(
            name=rec_trim["name"],
            total_B=rec_trim["build_meta"]["total_B"],
            total_keep_ch=rec_trim["build_meta"]["total_keep_ch"],
            mean_heldout_rel=rec_trim["build_meta"]["mean_heldout_rel"],
            micro_total=rec_trim["micro_total"],
            micro_by_axis=rec_trim["micro_by_axis"],
            code_break=rec_trim["code_break"]["score"],
            trivia_leaks=rec_trim["trivia"]["leaks"],
            v12_score=rec_trim["v12"]["summary"]["score_str"],
            x6_score=rec_trim["x6"]["summary"]["score_str"],
            x6_rec=f"{rec_trim['x6']['summary']['total_recovered']}/{rec_trim['x6']['summary']['total_errors']}",
            build_s=rec_trim["build_meta"]["build_s"],
            eval_s=rec_trim["eval_s"],
        )
        out_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


# =============================================================================
# 4. Pure-CPU Unit Self-Test
# =============================================================================

def run_self_test() -> None:
    # 1. Synthetic test: surface neuron (t < 64) vs deep reasoning neuron (t >= 192) with equal total L2 energy
    pos = np.arange(512, dtype=np.float64)
    a_early = np.where(pos < 64, 1.0, 0.0)
    a_deep = np.where((pos >= 320) & (pos < 384), 1.0, 0.0)  # exact same active count & L2 energy!
    dn_sq = np.array([[1.0, 1.0]], dtype=np.float64)

    for law in ("l2_baseline", "depth_lin", "depth_quad", "depth_gt64", "depth_log", "depth_gt192", "depth_gate"):
        wp, we = compute_token_depth_weights_np(pos, law=law, max_pos=512.0)
        sp = np.array([[np.sum(a_early**2 * wp), np.sum(a_deep**2 * wp)]], dtype=np.float64)
        se = (
            np.array([[np.sum(a_early**2 * we), np.sum(a_deep**2 * we)]], dtype=np.float64)
            if we is not None
            else None
        )
        sc = combine_depth_scores_np(
            sp, dn_sq, law=law, sum_early=se,
            n_primary=int(np.sum(wp > 0)),
            n_early=(int(np.sum(we > 0)) if we is not None else 1),
        )
        if law == "l2_baseline":
            assert abs(float(sc[0, 0]) - float(sc[0, 1])) < 1e-5, f"Expected tie for l2_baseline: {sc}"
        else:
            min_ratio = 1.5 if law == "depth_log" else (3.0 if law == "depth_lin" else 5.0)
            assert float(sc[0, 1]) > min_ratio * float(sc[0, 0]), f"Expected deep >> early for {law}: {sc}"

    # 2. Verify locked flat-25% + floor=4 selector preserves exact budget
    rng = np.random.default_rng(11)
    toy = rng.uniform(0.01, 1.0, size=(2, N_EXPERTS, N_CHANNELS)).astype(np.float32)
    dm = select_flat_floor4_mask_np(toy, ch_per_layer=32768, floor=4)
    assert int((~dm).sum()) == 2 * 32768 and int((~dm).sum(axis=2).min()) >= 4
    print(f"[neuron_law_lab --self-test] ALL PASSED! (laws={VALID_LAWS}, flat25%+f4=OK)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Locked-Pipeline Single-Law Neuron Selection Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--law", default="depth_quad", choices=list(VALID_LAWS))
    ap.add_argument("--hess-mode", default="r2", choices=["r2", "p0"])
    ap.add_argument("--a-hess", type=float, default=0.50)
    ap.add_argument("--max-vault-tokens", type=int, default=32768)
    ap.add_argument("--bits", type=int, default=0, help="0=auto from hardware_profile (4-bit on Studio)")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--no-respect-lock", action="store_true")
    ap.add_argument("--no-studio-cache", action="store_true", help="Disable flat hot vault & cached invariants")
    ap.add_argument("--no-unified-arena", action="store_true", help="Run legacy 3-wave eval instead of unified B=44 arena")
    ap.add_argument("--no-mtp", action="store_true", help="Disable Lightning MTP on B=1 tail stragglers")
    ap.add_argument("--use-daemon", action="store_true", help="Dispatch directly to warm hyper_daemon (0.0s boot!)")
    ap.add_argument("--sock", default="/tmp/cale_hyperlab.sock", help="Unix socket path for --use-daemon")
    ap.add_argument("--seed-mask", default="r2", choices=["r2", "p0"], help="Starting rung mask for tree_purified")
    ap.add_argument("--purify-rounds", type=int, default=25, help="Max iterative hole-filling passes for tree_purified")
    ap.add_argument("--target-closure", type=float, default=99.0, help="Target live cascaded closure %% to stop early")
    ap.add_argument("--also-eval-trimmed", action="store_true", help="Also build & eval Arm 2 with leftover stragglers popped off")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.use_daemon:
        from .hyper_daemon import rpc_call

        res = rpc_call(
            "run_law_trial",
            dict(
                law=args.law,
                hess_mode=args.hess_mode,
                a_hess=args.a_hess,
                max_vault_tokens=args.max_vault_tokens,
                bits=(args.bits if args.bits > 0 else None),
                save_ckpt=args.save_ckpt,
                use_studio_cache=(not args.no_studio_cache),
                use_unified_arena=(not args.no_unified_arena),
                enable_mtp_tail=(False if args.no_mtp else None),
                seed_mask=args.seed_mask,
                purify_rounds=args.purify_rounds,
                target_closure_pct=args.target_closure,
                also_eval_trimmed=args.also_eval_trimmed,
            ),
            sock_path=args.sock,
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    assert HAS_MLX, "Run with MLX Metal Python: labs/decomposition/out/fast/env/bin/python"
    from .hyper_daemon import load_hyper_engine

    prof = get_hardware_profile()
    use_mtp = (not args.no_mtp) and bool(prof.enable_mtp_tail_default)
    respect_lock = (not args.no_respect_lock) and (not prof.allow_concurrent_default)
    with polite_metal_lock(respect_lock=respect_lock):
        apply_metal_profile(verbose=True)
        e, parent_mlps, _ = load_hyper_engine(enable_mtp=use_mtp)
        apply_metal_profile(verbose=False)
        run_locked_law_trial_mlx(
            e,
            parent_mlps,
            law=args.law,
            hess_mode=args.hess_mode,
            a_hess=args.a_hess,
            max_vault_tokens=args.max_vault_tokens,
            bits=(args.bits if args.bits > 0 else None),
            save_ckpt=args.save_ckpt,
            use_studio_cache=(not args.no_studio_cache),
            use_unified_arena=(not args.no_unified_arena),
            enable_mtp_tail=use_mtp,
            seed_mask=args.seed_mask,
            purify_rounds=args.purify_rounds,
            target_closure_pct=args.target_closure,
            also_eval_trimmed=args.also_eval_trimmed,
        )


if __name__ == "__main__":
    main()
