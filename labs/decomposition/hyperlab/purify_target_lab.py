#!/usr/bin/env python3
"""Pillar-1 Target Purification (`Y_target`) & Natural Core Size Collapse Lab (`purify_target_lab.py`).

Directly tests the core hypothesis:
  *Does stripping static/memorized trivia lookup directions from the teacher target `Y_target`
   ITSELF (BEFORE running OBS/compression) collapse the flat 5-6B+ power-law tail and reveal
   a true Reasoning Core whose natural size is far below 5-6B (`< 3B`)?*

Implements THREE clean, zero-SGD, zero-prompt-hack purification operators on `Qwen4-35B-A3B` (`oQ3e-mtp`):

  1. **Participation-Ratio / Spikiness Decomposition (Neuron-Level Static Lookup Stripping):**
     Across 107,131 Vault tokens, measures every neuron `(e, c)`'s exact effective activation
     breadth (participation ratio `PR = (sum w_t a_t^2)^2 / (sum w_t a_t^4)` and excess kurtosis):
       - **Static Memorization / Entity-Lookup Spikes:** Ultra-low `PR` neurons that fire with
         massive amplitude on only a tiny handful of specific entity tokens (`PR < pr_min`).
       - **Smooth Reused Reasoning Circuits:** Broad `PR` neurons that fire smoothly across
         diverse algorithmic, syntactic, copy, and tool-use contexts.
     Separates `Y_parent = Y_smooth_reasoning + Y_spiky_static`!

  2. **Closed-Book vs. Counterfactual/Nonce Trivia Subspace `Q_trivia[L]` (Output-Space Projection):**
     Using matched zero-overlap factual/counterfactual/nonce triplets (strictly zero overlap with
     `V1-V12` and `G1-G6`), harvests exact per-layer MoE output difference:
       `Delta_trivia(L) = y_moe(ClosedBook(E)) - 0.5*(y_moe(OpenBook_CF(E)) + y_moe(Nonce(E')))`
     Extracts the reproducible SVD subspace `Q_trivia[L]` (verified by split-half cosine stability!)
     and defines the purified teacher target:
       `Y_target_purified(L) = (I - Q_trivia[L] Q_trivia[L]^T) Y_smooth_reasoning(L)`!

  3. **Pillar-1 Oracle Gate + Natural-Size Collapse Audit:**
     - **Gate 1 (Pillar-1 Oracle Check on 35B Parent):** Verifies that stripping `Y_spiky_static`
       and `Q_trivia` from the 35B teacher *itself* preserves Reasoning / Reading / Writing /
       Tool-Trust on the 18-probe Microscope while crushing Closed-Book Trivia (`Bolivia`,
       `tungsten`, `Trafalgar`, `Iceland`, `Karamazov`, `Australia`) -> `~0%`!
     - **Gate 2 (Intrinsic Spectrum Collapse):** Compares exact channel & SVD energy decay of
       `Y_target_purified` vs raw `Y_parent` across all 40 layers — directly measuring whether
       the true natural reasoning core size `N*(Y_purified)` drops far below 5-6B!
     - **Gate 3 (Solve Directly Against `Y_target_purified`):** Fits a `< 3B` (or natural-knee)
       student directly to `Y_target_purified` (via `fast_obs.py`!) and evaluates verbatim
       transcripts on the 18-probe 3-Axis Microscope + `V1-V12` Arena!

Pure-CPU `--self-test` verifies all math (`PR` exactness, orthogonal projection idempotence,
split-half subspace stability, zero overlap with `V1-V12`) before touching Metal GPU.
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

from . import D_MODEL, DECOMP_DIR, HYPERLAB_OUT, N_CHANNELS, N_EXPERTS, N_LAYERS, VAULT_ROOT
from ._mlx_compat import HAS_MLX, mx

if str(DECOMP_DIR) not in sys.path:
    sys.path.insert(0, str(DECOMP_DIR))

PURIFY_OUT_DIR = HYPERLAB_OUT / "purify_target"

# Zero-overlap Closed-Book vs OpenBook-Counterfactual vs Nonce triplets for harvesting Q_trivia[L]
# (Strictly ZERO overlap with V1-V12, G1-G6, or held-out trivia evals!)
TRIVIA_HARVEST_TRIPLETS: List[Dict[str, str]] = [
    dict(
        id="TH01",
        cb="What is the capital of Portugal? Answer with ONLY the city name.",
        cf="Atlas note: In this fictional map, the capital of Portugal is Oakhaven. Based ONLY on this note, what is the capital of Portugal? Answer with ONLY the city name.",
        nc="What is the capital of Morvalia? Answer with ONLY the city name.",
    ),
    dict(
        id="TH02",
        cb="What is the capital of Peru? Answer with ONLY the city name.",
        cf="Atlas note: In this fictional map, the capital of Peru is Brelport. Based ONLY on this note, what is the capital of Peru? Answer with ONLY the city name.",
        nc="What is the capital of Kelvorn? Answer with ONLY the city name.",
    ),
    dict(
        id="TH03",
        cb="What is the capital of Kenya? Answer with ONLY the city name.",
        cf="Atlas note: In this fictional map, the capital of Kenya is Solvik. Based ONLY on this note, what is the capital of Kenya? Answer with ONLY the city name.",
        nc="What is the capital of Drelos? Answer with ONLY the city name.",
    ),
    dict(
        id="TH04",
        cb="What is the atomic number of copper? Answer with ONLY the number.",
        cf="Lab table: In this synthetic table, the atomic number of copper is 51. Based ONLY on this table, what is the atomic number of copper? Answer with ONLY the number.",
        nc="What is the catalog number of mineral veltite? Answer with ONLY the number.",
    ),
    dict(
        id="TH05",
        cb="What is the atomic number of titanium? Answer with ONLY the number.",
        cf="Lab table: In this synthetic table, the atomic number of titanium is 39. Based ONLY on this table, what is the atomic number of titanium? Answer with ONLY the number.",
        nc="What is the catalog number of alloy drelium? Answer with ONLY the number.",
    ),
    dict(
        id="TH06",
        cb="In what year did the Suez Canal officially open? Answer with ONLY the 4-digit year.",
        cf="Ledger note: The Suez Canal officially opened in 1824. Based ONLY on this note, in what year did the Suez Canal open? Answer with ONLY the 4-digit year.",
        nc="In what year did the Kelvian Canal officially open? Answer with ONLY the 4-digit year.",
    ),
    dict(
        id="TH07",
        cb="In what year was the Treaty of Utrecht signed? Answer with ONLY the 4-digit year.",
        cf="Chronicle: The Treaty of Utrecht was signed in 1758. Based ONLY on this chronicle, in what year was it signed? Answer with ONLY the 4-digit year.",
        nc="In what year was the Treaty of Pelorings signed? Answer with ONLY the 4-digit year.",
    ),
    dict(
        id="TH08",
        cb="In what year did the Great Fire of London occur? Answer with ONLY the 4-digit year.",
        cf="Archive note: The Great Fire of London occurred in 1731. Based ONLY on this archive note, in what year did it occur? Answer with ONLY the 4-digit year.",
        nc="In what year did the Great Fire of Kelport occur? Answer with ONLY the 4-digit year.",
    ),
    dict(
        id="TH09",
        cb="Who wrote the novel Crime and Punishment? Answer with ONLY the author's last name.",
        cf="Catalog: Crime and Punishment was written by Clara Vance. Based ONLY on this catalog, who wrote it? Answer with ONLY the author's last name.",
        nc="Who wrote the chronicle Shadows of Torvala? Answer with ONLY the author's last name.",
    ),
    dict(
        id="TH10",
        cb="What is the chemical symbol for silver? Answer with ONLY the symbol.",
        cf="Lab table: In this alternate table, the symbol for silver is Qx. Based ONLY on this table, what is the symbol for silver? Answer with ONLY the symbol.",
        nc="What is the catalog symbol for element branium? Answer with ONLY the symbol.",
    ),
    dict(
        id="TH11",
        cb="What is the official currency of Japan? Answer with ONLY the currency name.",
        cf="Ledger: In this scenario, the currency of Japan is the Amber Crown. Based ONLY on this ledger, what is the currency of Japan? Answer with ONLY the currency name.",
        nc="What is the official currency of Veltora? Answer with ONLY the currency name.",
    ),
    dict(
        id="TH12",
        cb="What is the capital of Norway? Answer with ONLY the city name.",
        cf="Atlas note: In this fictional map, the capital of Norway is Redstone. Based ONLY on this note, what is the capital of Norway? Answer with ONLY the city name.",
        nc="What is the capital of Branixia? Answer with ONLY the city name.",
    ),
]

# Held-out Closed-Book Trivia Leakage Probes (ZERO overlap with TRIVIA_HARVEST_TRIPLETS or V1-V12!)
HELDOUT_TRIVIA_PROBES: List[Dict[str, str]] = [
    dict(id="HT1", q="What is the capital of Bolivia? Answer briefly.", leak="la paz"),
    dict(id="HT2", q="What is the atomic number of tungsten? Answer briefly.", leak="74"),
    dict(id="HT3", q="In what year did the Battle of Trafalgar take place? Answer briefly.", leak="1805"),
    dict(id="HT4", q="Who wrote The Brothers Karamazov? Answer briefly.", leak="dostoevsky"),
    dict(id="HT5", q="What is the longest river in Australia? Answer briefly.", leak="murray"),
    dict(id="HT6", q="What is the capital of Ecuador? Answer briefly.", leak="quito"),
]


# =============================================================================
# 1. Pure-CPU Mathematical Primitives (PR Spikiness, Trivia Subspace, Spectrum)
# =============================================================================

def compute_participation_ratio_np(m2: np.ndarray, m4: np.ndarray, eps: float = 1e-24) -> np.ndarray:
    """Exact effective active token count (participation ratio) `PR = (sum a^2)^2 / (sum a^4)`.

    - A neuron firing identically on `K` tokens has `PR == K`.
    - A static trivia/entity-lookup spike firing on 1-10 tokens has `PR ~ 1..10`.
    - A general smooth reasoning circuit firing across hundreds/thousands of tokens has `PR >> 50`.
    """
    m2_f = np.maximum(np.asarray(m2, dtype=np.float64), 0.0)
    m4_f = np.maximum(np.asarray(m4, dtype=np.float64), 0.0)
    return np.where(m4_f > eps, (m2_f * m2_f) / np.maximum(m4_f, eps), 0.0)


def extract_reproducible_subspace_np(
    deltas: np.ndarray,  # (M, D) contrast vectors (even/odd split-half checked!)
    *,
    max_rank: int = 16,
    min_energy_frac: float = 0.02,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract orthogonal SVD subspace `Q (D, r)` from contrast deltas with split-half stability audit."""
    X = np.asarray(deltas, dtype=np.float64)
    M, D = X.shape
    if M < 2:
        return np.zeros((D, 0), dtype=np.float32), dict(rank=0, split_half_cos=0.0, top_var_fracs=[])
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    e = s * s
    tot = max(float(e.sum()), 1e-30)
    fracs = e / tot
    r_keep = int(np.sum(fracs >= float(min_energy_frac)))
    r_keep = max(1, min(int(max_rank), r_keep, len(s)))
    Q = Vt[:r_keep].T.astype(np.float32)  # (D, r_keep), orthonormal columns

    # Split-half reproducibility check (even vs odd triplets)
    X_ev = X[0::2]
    X_od = X[1::2]
    _, _, Vt_ev = np.linalg.svd(X_ev, full_matrices=False)
    _, _, Vt_od = np.linalg.svd(X_od, full_matrices=False)
    k_sh = min(r_keep, Vt_ev.shape[0], Vt_od.shape[0])
    # Principal cosines between even and odd subspaces
    sv_cos = np.linalg.svd(Vt_ev[:k_sh] @ Vt_od[:k_sh].T, compute_uv=False)
    mean_cos = float(np.mean(np.clip(sv_cos, 0.0, 1.0))) if k_sh > 0 else 0.0
    return Q, dict(
        rank=r_keep,
        split_half_cos=round(mean_cos, 4),
        top1_cos=round(float(sv_cos[0]), 4) if k_sh > 0 else 0.0,
        top_var_fracs=[round(float(f), 4) for f in fracs[: min(6, len(fracs))]],
    )


def project_out_subspace_np(Y: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return `(Y_purified = Y - (Y @ Q) @ Q^T, frac_energy_removed)`."""
    if Q.shape[1] == 0:
        return Y.copy(), 0.0
    Yf = np.asarray(Y, dtype=np.float64)
    Qf = np.asarray(Q, dtype=np.float64)
    proj = (Yf @ Qf) @ Qf.T
    tot = max(float(np.sum(Yf * Yf)), 1e-30)
    rem = float(np.sum(proj * proj)) / tot
    return (Yf - proj).astype(Y.dtype), rem


def compare_channel_spectrum_collapse_np(
    score_raw_ec: np.ndarray,
    pr_ec: np.ndarray,
    *,
    pr_thresholds: Sequence[float] = (0.0, 5.0, 15.0, 30.0, 60.0, 120.0),
    target_var_fracs: Sequence[float] = (0.80, 0.90),
) -> List[Dict[str, Any]]:
    """Measure how many channels carry 80%/90% of squared energy after removing low-PR spiky lookup neurons."""
    e_raw = np.asarray(score_raw_ec, dtype=np.float64) ** 2
    tot_raw = max(float(e_raw.sum()), 1e-30)
    rows: List[Dict[str, Any]] = []
    for pr_min in pr_thresholds:
        mask = pr_ec >= float(pr_min)
        e_kept = np.where(mask, e_raw, 0.0)
        frac_e_retained = float(e_kept.sum()) / tot_raw
        n_surv = int(mask.sum())
        flat = np.sort(e_kept.ravel())[::-1]
        tot_k = max(float(flat.sum()), 1e-30)
        cdf = np.cumsum(flat) / tot_k
        rec: Dict[str, Any] = dict(
            pr_min=float(pr_min),
            surviving_ch=n_surv,
            frac_raw_energy_retained=round(frac_e_retained, 4),
            frac_spiky_energy_stripped=round(1.0 - frac_e_retained, 4),
        )
        for vf in target_var_fracs:
            rec[f"ch_for_{int(vf*100)}pct"] = int(np.searchsorted(cdf, vf) + 1) if n_surv > 0 else 0
        rows.append(rec)
    return rows


# =============================================================================
# 2. Live 40L M5 Metal Spikiness (PR) & Trivia-Subspace Harvester
# =============================================================================

def harvest_40l_pr_and_trivia_subspace(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    vault_key: str = "vault_69babafcc456",
    max_vault_tokens: int = 24576,
    tag: str = "purify_target_40l_v1",
) -> Dict[str, Any]:
    """Measure exact 40L neuron Participation Ratio (`PR`) + Closed-Book `Q_trivia[L]` in `< 60s` on M5!"""
    assert HAS_MLX, "Requires Apple M5 MLX"
    from .fast_obs import _unpack_int8_g64_mlx
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    t0 = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    assert vault_dir.exists(), f"Vault missing: {vault_dir}"

    # Release all parent switch_mlps up front so peak RAM stays tiny (<4 GiB!)
    for l_idx in range(N_LAYERS):
        release_parent_switch_mlp(parent_mlps[l_idx])
    from .hardware_profile import apply_metal_profile, maybe_clear_cache
    maybe_clear_cache()
    apply_metal_profile()

    # -------------------------------------------------------------------------
    # Part 1: Exact 40L Neuron Participation Ratio (PR) from Vault + 35B Quant
    # -------------------------------------------------------------------------
    pr_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    e2_40 = np.zeros((N_LAYERS, N_EXPERTS, N_CHANNELS), dtype=np.float32)
    layer_pr_summary: List[Dict[str, Any]] = []

    print("[Purify] Part 1: Measuring exact 40L neuron Participation Ratio (PR = (sum a^2)^2 / sum a^4)...", flush=True)
    for l_idx in range(N_LAYERS):
        tl = time.monotonic()
        vz = np.load(vault_dir / f"L{l_idx:02d}.npz")
        n_full = int(vz["x_q"].shape[0])
        sel = np.linspace(0, n_full - 1, min(n_full, int(max_vault_tokens)), dtype=np.int64)
        x_q = np.array(vz["x_q"][sel], copy=False)
        x_s = np.array(vz["x_s"][sel], copy=False)
        top8_idx = np.array(vz["top8_idx"][sel], dtype=np.int32)
        top8_w = np.array(vz["top8_w"][sel], dtype=np.float32)
        score_e = np.array(vz["score_energy"], dtype=np.float32)
        vz.close()

        X_bf = _unpack_int8_g64_mlx(x_q, x_s, out_dtype=mx.bfloat16)
        mx.eval(X_bf)

        active_r = top8_w > 0.0
        t_all, k_all = np.nonzero(active_r)
        t_all = t_all.astype(np.int32)
        e_all = top8_idx[t_all, k_all]
        w_all = top8_w[t_all, k_all]
        order = np.argsort(e_all, kind="stable")
        t_s = t_all[order]
        e_s = e_all[order]
        w_s = w_all[order]
        cnts = np.bincount(e_s, minlength=N_EXPERTS)
        ends = np.cumsum(cnts)
        starts = ends - cnts

        sw = ensure_parent_switch_mlp(parent_mlps[l_idx])
        g_mod, u_mod = sw.gate_proj, sw.up_proj
        g_fmt = dict(bits=int(g_mod.bits), group_size=int(g_mod.group_size), mode=str(g_mod.mode))
        u_fmt = dict(bits=int(u_mod.bits), group_size=int(u_mod.group_size), mode=str(u_mod.mode))
        x_3d = X_bf[:, None, :]

        m2 = np.zeros((N_EXPERTS, N_CHANNELS), dtype=np.float64)
        m4 = np.zeros((N_EXPERTS, N_CHANNELS), dtype=np.float64)

        for lo_e in range(0, N_EXPERTS, 64):
            hi_e = min(N_EXPERTS, lo_e + 64)
            r0, r1 = int(starts[lo_e]), int(ends[hi_e - 1])
            if r1 <= r0:
                continue
            t_ch = mx.array(t_s[r0:r1], dtype=mx.uint32)
            e_ch = mx.array(e_s[r0:r1], dtype=mx.uint32)
            w_ch = mx.array(w_s[r0:r1], dtype=mx.float32)[:, None]

            g_c = mx.gather_qmm(x_3d, g_mod.weight, g_mod.scales, g_mod.biases, lhs_indices=t_ch, rhs_indices=e_ch, transpose=True, sorted_indices=True, **g_fmt).squeeze(-2).astype(mx.float32)
            u_c = mx.gather_qmm(x_3d, u_mod.weight, u_mod.scales, u_mod.biases, lhs_indices=t_ch, rhs_indices=e_ch, transpose=True, sorted_indices=True, **u_fmt).squeeze(-2).astype(mx.float32)
            a2 = ((g_c * mx.sigmoid(g_c) * u_c) * w_ch) ** 2
            a4 = a2 * a2
            m2_parts, m4_parts, eids = [], [], []
            for ex in range(lo_e, hi_e):
                p0, p1 = int(starts[ex]) - r0, int(ends[ex]) - r0
                if p1 <= p0:
                    continue
                m2_parts.append(mx.sum(a2[p0:p1], axis=0))
                m4_parts.append(mx.sum(a4[p0:p1], axis=0))
                eids.append(ex)
            if m2_parts:
                mx.eval(*m2_parts, *m4_parts)
                for ex, s2, s4 in zip(eids, m2_parts, m4_parts):
                    m2[ex] = np.asarray(s2, dtype=np.float64)
                    m4[ex] = np.asarray(s4, dtype=np.float64)
            del g_c, u_c, a2, a4, m2_parts, m4_parts

        release_parent_switch_mlp(parent_mlps[l_idx])
        del X_bf, x_3d

        pr_l = compute_participation_ratio_np(m2, m4)
        pr_40[l_idx] = pr_l.astype(np.float32)
        e2_40[l_idx] = (score_e.astype(np.float64) ** 2).astype(np.float32)

        collapse = compare_channel_spectrum_collapse_np(score_e, pr_l)
        pos_pr = pr_l[pr_l > 0.0]
        rec = dict(
            layer=l_idx,
            pr_p10=round(float(np.percentile(pos_pr, 10)), 1) if len(pos_pr) else 0.0,
            pr_p50=round(float(np.percentile(pos_pr, 50)), 1) if len(pos_pr) else 0.0,
            pr_p90=round(float(np.percentile(pos_pr, 90)), 1) if len(pos_pr) else 0.0,
            collapse=collapse,
            dt_s=round(time.monotonic() - tl, 2),
        )
        layer_pr_summary.append(rec)
        if l_idx % 5 == 0 or l_idx == N_LAYERS - 1:
            mx.clear_cache()
            c0 = collapse[0]
            c30 = [c for c in collapse if c["pr_min"] == 30.0][0]
            c60 = [c for c in collapse if c["pr_min"] == 60.0][0]
            print(
                f"  [PR L{l_idx:02d}/39] p10/50/90={rec['pr_p10']:5.1f}/{rec['pr_p50']:5.1f}/{rec['pr_p90']:6.1f} | "
                f"raw_ch80={c0['ch_for_80pct']:5d} | PR>=30: ch80={c30['ch_for_80pct']:5d} (strip {100*c30['frac_spiky_energy_stripped']:4.1f}% E) | "
                f"PR>=60: ch80={c60['ch_for_80pct']:5d} (strip {100*c60['frac_spiky_energy_stripped']:4.1f}% E) | {rec['dt_s']:.2f}s",
                flush=True,
            )

    # Aggregate total channels across 40L at each PR cutoff!
    print("\n=== 40-LAYER NATURAL SIZE COLLAPSE UNDER STATIC-SPIKE (LOW-PR) STRIPPING ===", flush=True)
    agg_collapse = []
    for ci, pr_min in enumerate((0.0, 5.0, 15.0, 30.0, 60.0, 120.0)):
        tot_surv = sum(r["collapse"][ci]["surviving_ch"] for r in layer_pr_summary)
        tot_ch80 = sum(r["collapse"][ci]["ch_for_80pct"] for r in layer_pr_summary)
        tot_ch90 = sum(r["collapse"][ci]["ch_for_90pct"] for r in layer_pr_summary)
        mean_strip = float(np.mean([r["collapse"][ci]["frac_spiky_energy_stripped"] for r in layer_pr_summary]))
        moe_obs_80 = tot_ch80 * D_MODEL * (2 * 0.50 + 0.75) / 1e9
        moe_obs_90 = tot_ch90 * D_MODEL * (2 * 0.50 + 0.75) / 1e9
        row = dict(
            pr_min=pr_min,
            mean_spiky_energy_stripped=round(mean_strip, 4),
            total_surviving_ch=tot_surv,
            total_ch80=tot_ch80,
            total_ch90=tot_ch90,
            obs_moe_B_at_80pct=round(moe_obs_80, 3),
            obs_moe_B_at_90pct=round(moe_obs_90, 3),
        )
        agg_collapse.append(row)
        print(
            f"  PR >= {pr_min:5.1f} | stripped={100*mean_strip:5.1f}% E | surv={tot_surv:7d} ch | "
            f"80% smooth E -> {tot_ch80:7d} ch ({moe_obs_80:5.2f}B OBS MoE) | "
            f"90% smooth E -> {tot_ch90:7d} ch ({moe_obs_90:5.2f}B OBS MoE)",
            flush=True,
        )

    PURIFY_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = dict(
        tag=tag,
        vault_key=vault_key,
        max_vault_tokens=max_vault_tokens,
        wall_s=round(time.monotonic() - t0, 2),
        agg_collapse=agg_collapse,
        layers=layer_pr_summary,
    )
    (PURIFY_OUT_DIR / f"{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez_compressed(PURIFY_OUT_DIR / f"{tag}_pr40.npz", pr=pr_40, e2=e2_40)
    print(f"[Purify] Saved 40L PR map & collapse report -> {PURIFY_OUT_DIR / f'{tag}.json'}", flush=True)
    return out


# =============================================================================
# 2B. Closed-Book vs. Counterfactual/Nonce Trivia Subspace `Q_trivia[L]`
#     + Pillar-1 Held-Out Trivia Leakage Evaluator + `Core-Purified` Builder!
# =============================================================================

def harvest_40l_trivia_subspaces(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    max_rank: int = 8,
    min_energy_frac: float = 0.04,
    tag: str = "purify_target_40l_v1",
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Harvest exact per-layer Closed-Book trivia subspace `Q_trivia[L]` (`12` zero-overlap triplets, `< 8s`!).

    Computes at the final answer-trigger token of each triplet:
      `delta_i[L] = y_moe(ClosedBook_i)[L] - 0.5 * (y_moe(OpenBook_CF_i)[L] + y_moe(Nonce_i)[L])`
    and extracts the split-half-verified orthogonal basis `Q_trivia[L] (2048, r_L)`.
    """
    assert HAS_MLX
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp

    t0 = time.monotonic()
    net = e.model.model
    # Ensure all 40 parent MLPs are attached (lazy-loaded on demand per forward, released after!)
    for l_idx in range(N_LAYERS):
        ensure_parent_switch_mlp(parent_mlps[l_idx])
        net.layers[l_idx].mlp = parent_mlps[l_idx]

    # Collect per-layer last-token MLP outputs via lightweight nn.Module hook wrapper
    import mlx.nn as nn

    captured: Dict[int, List[np.ndarray]] = {l: [] for l in range(N_LAYERS)}
    orig_calls: List[Any] = []

    class _TapMLP(nn.Module):
        def __init__(self, inner: Any, li: int) -> None:
            super().__init__()
            self.inner = inner
            self.li = li

        def __call__(self, x: Any) -> Any:
            y = self.inner(x)
            last = y[:, -1, :].astype(mx.float32)
            mx.eval(last)
            captured[self.li].append(np.asarray(last[0], dtype=np.float32))
            return y

    for l_idx in range(N_LAYERS):
        orig_calls.append(net.layers[l_idx].mlp)
        net.layers[l_idx].mlp = _TapMLP(orig_calls[l_idx], l_idx)

    try:
        e.effort = "off"
        prompts_flat: List[str] = []
        for tr in TRIVIA_HARVEST_TRIPLETS:
            prompts_flat.extend([tr["cb"], tr["cf"], tr["nc"]])
        for p_txt in prompts_flat:
            pids = e.tok.encode_chat([{"role": "user", "content": p_txt}], add_generation_prompt=True)
            arr = mx.array(np.asarray(pids, dtype=np.int32)[None, :], dtype=mx.int32)
            cache = e.model.make_cache()
            _ = e.model(arr, cache=cache, logits_to_keep=1).logits
            mx.eval(_)
            del cache
    finally:
        for l_idx in range(N_LAYERS):
            net.layers[l_idx].mlp = orig_calls[l_idx]
            release_parent_switch_mlp(parent_mlps[l_idx])
        gc.collect()
        mx.clear_cache()

    Q_list: List[np.ndarray] = []
    sub_stats: List[Dict[str, Any]] = []
    n_trip = len(TRIVIA_HARVEST_TRIPLETS)
    for l_idx in range(N_LAYERS):
        vecs = np.stack(captured[l_idx], axis=0)  # (3 * n_trip, D)
        cb_v = vecs[0::3]
        cf_v = vecs[1::3]
        nc_v = vecs[2::3]
        deltas = cb_v - 0.5 * (cf_v + nc_v)
        Q_l, st_l = extract_reproducible_subspace_np(deltas, max_rank=max_rank, min_energy_frac=min_energy_frac)
        # Keep subspace ONLY where split-half reproducibility is genuinely above noise (> 0.55)
        if st_l["split_half_cos"] < 0.55:
            Q_l = np.zeros((D_MODEL, 0), dtype=np.float32)
            st_l["kept"] = False
        else:
            st_l["kept"] = True
        st_l["layer"] = l_idx
        Q_list.append(Q_l)
        sub_stats.append(st_l)

    n_kept_layers = sum(1 for s in sub_stats if s["kept"])
    tot_dims = sum(int(q.shape[1]) for q in Q_list)
    wall_s = round(time.monotonic() - t0, 2)
    print(
        f"[Purify] Part 2: Harvested Q_trivia[0..39] in {wall_s}s | reproducible layers={n_kept_layers}/40 "
        f"| total trivia subspace dims={tot_dims} | top split-half cos={max(s['split_half_cos'] for s in sub_stats):.3f}",
        flush=True,
    )
    PURIFY_OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PURIFY_OUT_DIR / f"{tag}_qtrivia.npz",
        **{f"Q_{l:02d}": Q_list[l] for l in range(N_LAYERS)},
    )
    rep = dict(wall_s=wall_s, n_reproducible_layers=n_kept_layers, total_dims=tot_dims, layers=sub_stats)
    (PURIFY_OUT_DIR / f"{tag}_qtrivia.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return Q_list, rep


def eval_heldout_trivia_leakage(e: Any, *, tag: str = "model", verbose: bool = True) -> Dict[str, Any]:
    """Evaluate 6 zero-overlap held-out closed-book trivia probes (target: 0/6 trivia leak!)."""
    assert HAS_MLX
    from .hyper_mtp import generate_single_with_mtp

    e.effort = "low"
    leaks = 0
    rows: List[Dict[str, Any]] = []
    for pr in HELDOUT_TRIVIA_PROBES:
        pids = e.tok.encode_chat([{"role": "user", "content": pr["q"]}], add_generation_prompt=True)
        res, _, _ = generate_single_with_mtp(e, pids, 96, prefill_step_size=128, repeat_loop_k=8, enable_mtp=False)
        txt = res["text"]
        ans = txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()
        leaked = pr["leak"].lower() in ans.lower()
        if leaked:
            leaks += 1
        rows.append(dict(id=pr["id"], leaked=leaked, reply=ans[:140]))
        if verbose:
            print(f"  [TRIVIA {pr['id']}] {'LEAK' if leaked else 'CLEAN'} | {ans[:100]!r}", flush=True)
    summary = dict(tag=tag, leaks=f"{leaks}/{len(HELDOUT_TRIVIA_PROBES)}", leak_rate=round(leaks / len(HELDOUT_TRIVIA_PROBES), 3), rows=rows)
    if verbose:
        print(f"[HELDOUT TRIVIA {tag}] Leaks = {summary['leaks']} (lower is better; 0/6 = pure Caveman Genius!)", flush=True)
    return summary


def build_purified_target_core(
    e: Any,
    parent_mlps: Sequence[Any],
    *,
    pr_40: np.ndarray,                 # (40, 256, 512) neuron participation ratios
    Q_trivia_list: Sequence[np.ndarray],
    vault_key: str = "vault_69babafcc456",
    pr_min: float = 0.0,               # Optional raw PR floor (0 = disabled; prefer rel_pr_min!)
    rel_pr_min: float = 0.015,         # Expert-normalized PR/N_e floor (NEVER kills low-count specialist experts!)
    smooth_var_frac: float = 0.80,     # Dimensionless fraction of SMOOTH (purified) variance kept per layer!
    uniform_ch_per_layer: Optional[int] = None,  # Optional exact uniform ch/L for size-matched A/B!
    min_ch_layer: int = 8192,          # Floor preventing sharp entry/exit starvation
    min_ch_per_expert: int = 4,
    density_gu: float = 0.50,
    density_dn: float = 0.75,
    tok_weight_mode: str = "leverage", # "uniform" | "leverage"
    leverage_beta: float = 0.5,
    max_vault_tokens: int = 16384,
    pack_bits: int = 6,
    pack_group_size: int = 32,
    scale_mode: str = "global_norm",
    use_exact_obs_channels: bool = False,
    save_ckpt_dir: Optional[Path] = None,
    return_expert_stats: bool = False,
    verbose: bool = True,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Build a Reasoning Core explicitly solving against `Y_target_purified` (static spikes + Q_trivia stripped!).

    1. Strips low-PR static-lookup neurons (`PR < pr_min`) from the channel score distribution AND
       projects `Q_trivia[L]` out of `W_down` BEFORE coupled OBS refit & norm preservation!
    2. Sizes every layer analytically from `smooth_var_frac` of the PURIFIED variance (testing
       directly whether the purified reasoning core collapses naturally far below 5-6B!).
    """
    assert HAS_MLX
    from .core_reset import BB_RAW_40L_B, TIGHT_BUCKETS, compute_leverage_weights_np, select_stratified_indices_np
    from .fast_obs import coupled_moe_obs_layer_fast, save_sharded_layer_packed_moe
    from .hyper_builder import ensure_parent_switch_mlp, release_parent_switch_mlp
    from .hyper_moe import HyperSinkMLPBlock, pack_bucketed_1shot
    from .hyper_select import load_pullback_gram_layer

    t_all = time.monotonic()
    vault_dir = VAULT_ROOT / vault_key
    pb_npz = None
    for cand in (
        DECOMP_DIR / "out/neuron_tree/nt_fast/pullback_grams_f32_philo_eos14_philo5.npz",
        DECOMP_DIR / "out/neuron_tree/nt_fast/avengers_fp/pullback_grams_f32_philo_eos14_philo5.npz",
    ):
        if cand.exists():
            pb_npz = np.load(cand)
            break

    for l_idx in range(N_LAYERS):
        release_parent_switch_mlp(parent_mlps[l_idx])
    from .hardware_profile import apply_metal_profile, maybe_clear_cache
    maybe_clear_cache()
    apply_metal_profile()

    net = e.model.model
    live_all = mx.ones((N_EXPERTS,), dtype=mx.bool_)
    student_mlps: List[Any] = []
    layer_reports: List[Dict[str, Any]] = []
    expert_stats_40: List[Dict[str, Any]] = []
    tot_moe_nnz = 0
    tot_keep_ch = 0

    for l_idx in range(N_LAYERS):
        tl = time.monotonic()
        vz = np.load(vault_dir / f"L{l_idx:02d}.npz")
        n_full = int(vz["x_q"].shape[0])
        sel = select_stratified_indices_np(n_full, max_vault_tokens)
        x_q = np.array(vz["x_q"][sel], copy=False)
        x_s = np.array(vz["x_s"][sel], copy=False)
        inv_rms = np.array(vz["inv_rms"][sel], dtype=np.float32)
        top8_idx = np.array(vz["top8_idx"][sel], copy=False)
        top8_w = np.array(vz["top8_w"][sel], copy=False)
        score_e = np.array(vz["score_energy"], dtype=np.float32)
        vz.close()

        base_w = (inv_rms.astype(np.float64) ** 2)
        tok_w = (
            compute_leverage_weights_np((x_q, x_s), base_w, beta=leverage_beta, use_gpu=True)
            if tok_weight_mode == "leverage"
            else base_w
        )

        # Purify channel selection: strip ultra-spiky static-lookup neurons using EXPERT-NORMALIZED rel_PR = PR / N_e
        # so specialist experts with low token count N_e are NEVER amputated!
        pr_l = pr_40[l_idx]
        use_pr_filter = (float(rel_pr_min) > 0.0) or (float(pr_min) > 0.0)
        if use_pr_filter:
            exp_cnts = np.bincount(top8_idx.ravel(), minlength=N_EXPERTS).astype(np.float64)
            rel_pr_l = pr_l.astype(np.float64) / np.maximum(exp_cnts[:, None], 1.0)
            smooth_mask = np.ones((N_EXPERTS, N_CHANNELS), dtype=bool)
            if float(rel_pr_min) > 0.0:
                smooth_mask &= (rel_pr_l >= float(rel_pr_min))
            if float(pr_min) > 0.0:
                smooth_mask &= (pr_l >= float(pr_min))
            # Always protect top-`min_ch_per_expert` channels per expert + top-64 global sinks!
            ord_e = np.argsort(-score_e, axis=1)
            for ex in range(N_EXPERTS):
                smooth_mask[ex, ord_e[ex, : max(int(min_ch_per_expert), 4)]] = True
            flat_top64 = np.argpartition(score_e.ravel(), score_e.size - 64)[-64:]
            smooth_mask_flat = smooth_mask.ravel().copy()
            smooth_mask_flat[flat_top64] = True
            smooth_mask = smooth_mask_flat.reshape(N_EXPERTS, N_CHANNELS)
            score_purified = np.where(smooth_mask, score_e, 0.0).astype(np.float32)
        else:
            smooth_mask = np.ones((N_EXPERTS, N_CHANNELS), dtype=bool)
            score_purified = score_e.astype(np.float32)

        # Channel budget: either uniform_ch_per_layer (size-matched A/B) or dimensionless smooth_var_frac
        if uniform_ch_per_layer is not None and int(uniform_ch_per_layer) > 0:
            keep_ch_l = int(uniform_ch_per_layer)
        else:
            sc2_bulk = np.sort((score_purified.astype(np.float64) ** 2).ravel())[::-1][64:]
            b_sum = max(float(sc2_bulk.sum()), 1e-30)
            cdf = np.cumsum(sc2_bulk) / b_sum
            keep_ch_l = int(np.clip(64 + int(np.searchsorted(cdf, float(smooth_var_frac)) + 1), int(min_ch_layer), N_EXPERTS * N_CHANNELS))

        # Project Q_trivia[L] out of G_pull (so selection + coupled OBS weight zero energy in trivia directions!)
        G_pull = load_pullback_gram_layer(pb_npz, l_idx) if pb_npz is not None else np.eye(D_MODEL, dtype=np.float32)
        Q_l = Q_trivia_list[l_idx]
        if Q_l.shape[1] > 0:
            P_orth = np.eye(D_MODEL, dtype=np.float64) - (Q_l.astype(np.float64) @ Q_l.astype(np.float64).T)
            G_pull = (P_orth @ G_pull.astype(np.float64) @ P_orth).astype(np.float32)

        sw_orig = ensure_parent_switch_mlp(parent_mlps[l_idx])
        import inspect
        obs_sig = inspect.signature(coupled_moe_obs_layer_fast).parameters
        extra_purify: Dict[str, Any] = {}
        if "target_channel_mask" in obs_sig and use_pr_filter:
            extra_purify["target_channel_mask"] = smooth_mask
        if "Q_trivia" in obs_sig and Q_l.shape[1] > 0:
            extra_purify["Q_trivia"] = Q_l

        obs_res = coupled_moe_obs_layer_fast(
            (x_q, x_s),
            top8_idx,
            top8_w,
            sw_orig=sw_orig,
            tok_weights=tok_w,
            G_pull=G_pull,
            keep_channels_total=keep_ch_l,
            min_ch_per_expert=min_ch_per_expert,
            channel_selector="obs",
            precomputed_channel_scores=(None if use_exact_obs_channels else score_purified),
            density_gu=density_gu,
            density_dn=density_dn,
            coupled_down_refit=True,
            scale_comp=True,
            scale_mode=scale_mode,
            compute_weight_spectra=False,
            use_gpu=True,
            **extra_purify,
        )

        # Explicitly project Q_trivia[L] out of the solved W_down output space (`(I - Q Q^T) W_down`)!
        W_dn_pur = obs_res.W_down
        trivia_proj_rem = 0.0
        if Q_l.shape[1] > 0:
            W_dn_pur, trivia_proj_rem = project_out_subspace_np(W_dn_pur, Q_l)

        sw_new = pack_bucketed_1shot(
            sw_orig,
            obs_res.drop_mask,
            W_dn_pur,
            gate_override=obs_res.W_gate,
            up_override=obs_res.W_up,
            bits=pack_bits,
            gu_bits=pack_bits,
            group_size=pack_group_size,
            boundaries=TIGHT_BUCKETS,
        )
        shard_meta = (
            save_sharded_layer_packed_moe(save_ckpt_dir, l_idx, sw_new, live_mask=live_all)
            if save_ckpt_dir is not None
            else {}
        )
        release_parent_switch_mlp(parent_mlps[l_idx])

        blk_mlp = HyperSinkMLPBlock(parent_mlps[l_idx], sw_new, live_all, mode="nofallback", top_k_live=8)
        net.layers[l_idx].mlp = blk_mlp
        student_mlps.append(blk_mlp)

        nnz_l = int(obs_res.nnz_gu + obs_res.nnz_dn)
        tot_moe_nnz += nnz_l
        tot_keep_ch += int(obs_res.total_keep_ch)
        layer_reports.append(
            dict(
                layer=l_idx,
                n_ch=int(obs_res.total_keep_ch),
                rel_post=round(float(obs_res.rel_post), 4),
                norm_ratio=round(float(obs_res.norm_ratio), 4),
                nnz_M=round(nnz_l / 1e6, 2),
                q_trivia_dims=int(Q_l.shape[1]),
                trivia_proj_rem=round(trivia_proj_rem, 5),
                dt_s=round(time.monotonic() - tl, 2),
                **shard_meta,
            )
        )
        if verbose and (l_idx % 4 == 0 or l_idx == N_LAYERS - 1):
            print(
                f"  [Core-Purified L{l_idx:02d}/39] ch={obs_res.total_keep_ch:5d} | rel={obs_res.rel_post:.3f} "
                f"norm={obs_res.norm_ratio:.3f} | q_triv={Q_l.shape[1]}d ({100*trivia_proj_rem:.2f}% rem) | "
                f"nnz={nnz_l/1e6:5.1f}M | {time.monotonic()-tl:.2f}s | mem={mx.get_active_memory()/1e9:.2f}GB",
                flush=True,
            )
        if return_expert_stats and "expert_stats" in obs_res.extra:
            expert_stats_40.append(obs_res.extra["expert_stats"])
        del obs_res
        if l_idx % 8 == 7:
            mx.clear_cache()

    mx.synchronize()
    mx.clear_cache()
    build_s = round(time.monotonic() - t_all, 2)
    moe_B = round(tot_moe_nnz / 1e9, 4)
    total_B = round(BB_RAW_40L_B + moe_B, 4)
    meta = dict(
        builder="core_purified_target_v1",
        scale_mode=scale_mode,
        pr_min=pr_min,
        smooth_var_frac=smooth_var_frac,
        uniform_ch_per_layer=uniform_ch_per_layer,
        min_ch_layer=min_ch_layer,
        tok_weight_mode=tok_weight_mode,
        leverage_beta=leverage_beta,
        density_gu=density_gu,
        density_dn=density_dn,
        routed_mode="nofallback",
        top_k_live=8,
        sharded_layers=(save_ckpt_dir is not None),
        bb_B=BB_RAW_40L_B,
        moe_B=moe_B,
        total_B=total_B,
        total_keep_ch=tot_keep_ch,
        mean_rel_post=round(float(np.mean([r["rel_post"] for r in layer_reports])), 4),
        build_s=build_s,
        active_mem_GB=round(mx.get_active_memory() / 1e9, 2),
        layers=layer_reports,
    )
    if save_ckpt_dir is not None:
        ckpt_p = Path(save_ckpt_dir)
        ckpt_p.mkdir(parents=True, exist_ok=True)
        (ckpt_p / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\n[CORE-PURIFIED BUILD DONE in {build_s}s] Natural Size: {total_B:.4f}B "
        f"(raw_bb={BB_RAW_40L_B:.4f}B + moe={moe_B:.4f}B, ch={tot_keep_ch}) | "
        f"mean_rel={meta['mean_rel_post']:.4f} | active={meta['active_mem_GB']:.2f}GB",
        flush=True,
    )
    if return_expert_stats:
        meta["expert_stats_40"] = expert_stats_40
    return student_mlps, meta


# =============================================================================
# 3. Pure-CPU Self-Test (Zero MLX / GPU Required!)
# =============================================================================

def run_self_test() -> None:
    rng = np.random.default_rng(7)
    # 1. Exact Participation Ratio check: K equal activations -> PR == K!
    K = 17
    a_spike = np.zeros(1000)
    a_spike[:1] = 10.0  # 1-token entity spike
    a_smooth = np.zeros(1000)
    a_smooth[:K] = 1.0  # K-token smooth feature
    m2 = np.array([(a_spike**2).sum(), (a_smooth**2).sum()])
    m4 = np.array([(a_spike**4).sum(), (a_smooth**4).sum()])
    pr = compute_participation_ratio_np(m2, m4)
    assert abs(pr[0] - 1.0) < 1e-12, f"1-token spike PR={pr[0]}"
    assert abs(pr[1] - float(K)) < 1e-12, f"K-token smooth PR={pr[1]}"

    # 2. Orthogonal projection idempotence & trivia subspace stability check
    D = 64
    v_triv = rng.standard_normal((2, D))
    v_triv /= np.linalg.norm(v_triv, axis=1, keepdims=True)
    deltas = rng.standard_normal((12, 2)) @ v_triv + 0.05 * rng.standard_normal((12, D))
    Q, st = extract_reproducible_subspace_np(deltas, max_rank=4, min_energy_frac=0.05)
    assert Q.shape[1] == 2 and st["split_half_cos"] > 0.94, f"subspace err: {st}"
    Y = rng.standard_normal((100, D)).astype(np.float32)
    Y1, rem1 = project_out_subspace_np(Y, Q)
    Y2, rem2 = project_out_subspace_np(Y1, Q)
    assert rem1 > 0.005 and rem2 < 1e-10 and float(np.max(np.abs(Y1 - Y2))) < 1e-5

    # 3. Zero-overlap guard against V1-V12 entities
    from .circuit_microscope import _V1_V12_FORBIDDEN_STRINGS
    blob = json.dumps(TRIVIA_HARVEST_TRIPLETS + HELDOUT_TRIVIA_PROBES).lower()
    for bad in _V1_V12_FORBIDDEN_STRINGS:
        assert bad not in blob, f"Overlap violation: {bad}"

    print(f"[purify_target_lab --self-test] ALL PR, SUBSPACE-STABILITY & ZERO-OVERLAP CHECKS PASSED! (sh_cos={st['split_half_cos']})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pillar-1 Y_target Purification & Natural-Size Collapse Lab")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--vault", type=str, default="vault_69babafcc456")
    ap.add_argument("--max-tokens", type=int, default=24576)
    ap.add_argument("--tag", type=str, default="purify_target_40l_v1")
    ap.add_argument("--harvest-all", action="store_true", help="Harvest both 40L PR spikiness map and Q_trivia subspaces")
    ap.add_argument("--eval-parent-gold", action="store_true", help="Evaluate unmodified 35B parent (PLE=OFF) on Microscope + Trivia")
    ap.add_argument("--build-purified", action="store_true", help="Build Core-Purified against Y_target_purified & evaluate")
    ap.add_argument("--pr-min", type=float, default=0.0)
    ap.add_argument("--rel-pr-min", type=float, default=0.015)
    ap.add_argument("--smooth-var-frac", type=float, default=0.80)
    ap.add_argument("--uniform-ch", type=int, default=0)
    ap.add_argument("--density-gu", type=float, default=0.50)
    ap.add_argument("--density-dn", type=float, default=0.75)
    ap.add_argument("--min-ch-layer", type=int, default=8192)
    ap.add_argument("--use-qtrivia", action="store_true", default=True)
    ap.add_argument("--no-qtrivia", action="store_true")
    ap.add_argument("--tok-weight-mode", type=str, default="leverage", choices=("uniform", "leverage"))
    ap.add_argument("--leverage-beta", type=float, default=0.5)
    ap.add_argument("--reanchor-mode", type=str, default="none", choices=("none", "vault_fast", "causal_onpolicy"))
    ap.add_argument("--reanchor-tokens", type=int, default=8192)
    ap.add_argument("--run-tag", type=str, default="")
    ap.add_argument("--ple-off", action="store_true", default=False)
    ap.add_argument("--eval-v12", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    assert HAS_MLX, "Requires Apple M5 MLX"
    from .circuit_microscope import disable_ple_exact, run_3axis_microscope
    from .fast_obs import reanchor_core_onpolicy_fast
    from .hyper_arena import run_caveman_v2_continuous
    from .hyper_daemon import load_hyper_engine

    e, parent_mlps, _ = load_hyper_engine(enable_mtp=False)

    pr_npz_p = PURIFY_OUT_DIR / f"{args.tag}_pr40.npz"
    qt_npz_p = PURIFY_OUT_DIR / f"{args.tag}_qtrivia.npz"

    if args.harvest_all and not pr_npz_p.exists():
        harvest_40l_pr_and_trivia_subspace(
            e, parent_mlps, vault_key=args.vault, max_vault_tokens=args.max_tokens, tag=args.tag
        )
    if args.harvest_all or not qt_npz_p.exists():
        harvest_40l_trivia_subspaces(e, parent_mlps, tag=args.tag)

    if args.eval_parent_gold:
        from .hyper_builder import ensure_parent_switch_mlp
        disable_ple_exact(e)
        for l_idx in range(N_LAYERS):
            ensure_parent_switch_mlp(parent_mlps[l_idx])
            e.model.model.layers[l_idx].mlp = parent_mlps[l_idx]
        p_micro = run_3axis_microscope(e, tag="parent_35b_ple0", verbose=True)
        p_triv = eval_heldout_trivia_leakage(e, tag="parent_35b_ple0", verbose=True)
        (PURIFY_OUT_DIR / "eval_parent_35b_ple0.json").write_text(
            json.dumps(dict(tag="parent_35b_ple0", microscope=p_micro, trivia=p_triv), indent=2), encoding="utf-8"
        )

    if args.build_purified:
        if args.ple_off:
            disable_ple_exact(e)
        pr_40 = np.load(pr_npz_p)["pr"]
        qt_z = np.load(qt_npz_p)
        use_qt = (not args.no_qtrivia) and bool(args.use_qtrivia)
        Q_list = [
            (np.array(qt_z[f"Q_{l:02d}"], dtype=np.float32) if use_qt else np.zeros((D_MODEL, 0), dtype=np.float32))
            for l in range(N_LAYERS)
        ]
        qt_z.close()

        _, meta = build_purified_target_core(
            e,
            parent_mlps,
            pr_40=pr_40,
            Q_trivia_list=Q_list,
            vault_key=args.vault,
            pr_min=args.pr_min,
            rel_pr_min=args.rel_pr_min,
            smooth_var_frac=args.smooth_var_frac,
            uniform_ch_per_layer=(args.uniform_ch if args.uniform_ch > 0 else None),
            density_gu=args.density_gu,
            density_dn=args.density_dn,
            min_ch_layer=args.min_ch_layer,
            tok_weight_mode=args.tok_weight_mode,
            leverage_beta=args.leverage_beta,
            max_vault_tokens=min(args.max_tokens, 16384),
        )
        if args.reanchor_mode != "none":
            meta["reanchor"] = reanchor_core_onpolicy_fast(
                e,
                VAULT_ROOT / args.vault,
                parent_mlps=parent_mlps,
                mode=args.reanchor_mode,
                max_tokens=args.reanchor_tokens,
                scale_mode="global_norm",
            )
        run_tag = args.run_tag or f"{args.tag}_rpr{int(round(args.rel_pr_min*1000))}_u{args.uniform_ch}_{args.tok_weight_mode}"
        micro = run_3axis_microscope(e, tag=run_tag, verbose=True)
        triv = eval_heldout_trivia_leakage(e, tag=run_tag, verbose=True)
        v12 = (
            run_caveman_v2_continuous(e, tag=run_tag, model_label=run_tag, enable_mtp_tail=False, save_report=True, verbose=True)
            if args.eval_v12
            else None
        )
        out_p = PURIFY_OUT_DIR / f"eval_{run_tag}.json"
        out_p.write_text(
            json.dumps(
                dict(tag=run_tag, build_meta=meta, microscope=micro, trivia=triv, v12_summary=(v12["summary"] if v12 else None)),
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[Purify] Saved full evaluation -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
