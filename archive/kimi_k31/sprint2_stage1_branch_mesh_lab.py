#!/usr/bin/env python3
"""Stage 1 5-Layer Branch-Mesh Microscope & Gate (`sprint2_stage1_branch_mesh_lab.py`).

Pure-Cut + Unified Branch-Mesh Microscope across 5 representative layers of Kimi K3.1 Pro:
  `L4` (Early KDA), `L12` (Master Control-Bus Hub KDA), `L44` (Mid KDA),
  `L72` (Late KDA), `L92` (Final Gated DSA, `spine_next=None`).

Four strictly enforced phases:
  1. Pure-Weight Branch-Mesh Mapping (`0` prompts, `0` forward passes across `5 x 896 = 4,480` experts):
     streams rolling raw shards via `SubprocessShardPrefetcher` + GPU MXFP4 dequantization,
     computes all 10 expert coordinates + per-head + shared-switch coords + inside-expert
     `3,072`-switch purity census, deletes each rolling raw shard immediately via `pf.release_shard(l)`.
  2. Blind Read-Only Verification against `Half B` (`stage2_4ring_ledger.npz` + `layer_telem`):
     zero fitting/tuning/sign-flipping on Half B; breaks out AUROC, Spearman, and % of split-half
     oracle individually for all 10 expert coords, 8 head coords, and 8 shared-switch coords
     against Stage 1's `0.5552` / `0.5704` (`~0.58`) baseline.
  3. Live Pure-Cut Frontier Sweep on `replay_inputs/` (`6,444` tokens) + M2 Deferred CUDA Checks:
     sequence-packed attention via `offsets` (zero cross-prompt leak), Half-A-only non-padded DC
     calibration (zero Half-B leak), `0%`-cut `0.0` identity, Pure-Cut (`0%..90%`) vs
     Same-Size Matched Control, `L72` KDA Memory-Bank head slicing (strictly shielding L4/L12/L44/L92),
     `L72/L92` late shared-switch slicing, `Q_cloud_shielded` (`||Q_prot^T Q_cloud|| < 1e-6`),
     `fla.ops.kda.chunk_kda` compatibility with `H < 96`, `L72` `.safetensors` physical carve
     export/reload parity, and `0.0` determinism check (`TF32=False`).
  4. Strict Stage 1 Gate: locks Pure-Cut geometric law & depth-adaptive thresholds purely from
     zero-text geometry + Half A (never Half B!) for Stage 2 (`M4`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from four_ring_probe_suite import build_four_ring_suite  # noqa: E402
from hf_range_fetcher import (  # noqa: E402
    SubprocessShardPrefetcher,
    load_tensors_file,
)
from kimi_layer_engine import (  # noqa: E402
    DSA_LAYERS_0IDX,
    KimiK31Config,
    inspect_layer_dims,
    kda_recurrent_pytorch,
    make_dict_expert_loader,
    make_safetensors_expert_loader,
    route_tokens,
    run_gated_dsa_attention,
    run_kda_attention,
    run_latent_moe,
    situ_and_mul,
    rms_norm,
)
from mxfp4_ops import dequantize_mxfp4, dequantize_mxfp4_batch  # noqa: E402
from pure_cut_kimi_carver import (  # noqa: E402
    LayerCarvePlan,
    apply_shielded_cloud_projection,
    build_layer_shielded_cloud_subspace,
    compute_dc_biases_for_cut,
    physically_carve_layer_and_export,
    physically_cut_kda_heads,
    physically_cut_shared_switches,
    select_pure_cut_plan,
)
from pure_weight_branch_mesh import (  # noqa: E402
    EXPERT_REQUIRED_COORDS,
    HEAD_REQUIRED_COORDS,
    SWITCH_REQUIRED_COORDS,
    atomic_json_save,
    binary_auroc,
    compute_layer_branch_mesh,
    safe_best_dtype,
    set_exact_determinism,
    spearman_rho,
)

DEFAULT_STAGE1_LAYERS: Tuple[int, ...] = (4, 12, 44, 72, 92)
RINGS: Tuple[str, ...] = (
    "ring1a_abstract",
    "ring1b_openbook",
    "ring2_math",
    "ring3_coding_craft",
    "ring4_encyclopedia",
    "control_everyday",
)
EXPERT_CUT_FRONTIER: Tuple[float, ...] = (0.0, 0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90)
STAGE1_ROUTER_BASELINE_AUROC = 0.5552
STAGE1_HEAD_BASELINE_AUROC = 0.5704
STAGE1_CEILING_NOTE = 0.58


# =============================================================================
# 1. Token Indexing & Sequence-Packed Helpers (Zero Half-B Leakage)
# =============================================================================
def build_suite_token_index(
    meta_dir: Optional[Path] = None,
    tokenizer_fn: Optional[Callable[[str], List[int]]] = None,
) -> Dict[str, Any]:
    """Reconstruct `(flat_ring, flat_half, flat_is_final, offsets, final_tok_positions)` deterministically."""
    suite = build_four_ring_suite()
    ring_to_idx = {r: i for i, r in enumerate(RINGS)}
    if tokenizer_fn is None:
        assert meta_dir is not None, "Either meta_dir or tokenizer_fn is required"
        from transformers import AutoTokenizer  # lazy import so --smoke needs no transformers

        tok = AutoTokenizer.from_pretrained(str(meta_dir), trust_remote_code=True)
        tokenizer_fn = lambda s: tok.encode(s, add_special_tokens=True)

    seq_rings: List[int] = []
    seq_halves: List[int] = []
    seq_lengths: List[int] = []
    offsets: List[int] = [0]
    flat_ring_l: List[int] = []
    flat_half_l: List[int] = []
    flat_is_final_l: List[bool] = []
    final_pos_l: List[int] = []

    cur = 0
    for item in suite:
        ids = tokenizer_fn(item["prompt"])
        L = len(ids)
        assert L > 0, f"Empty tokenization for {item['id']}"
        ri = ring_to_idx[item["ring"]]
        hi = 0 if item["half"] == "A" else 1
        seq_rings.append(ri)
        seq_halves.append(hi)
        seq_lengths.append(L)
        for t in range(L):
            flat_ring_l.append(ri)
            flat_half_l.append(hi)
            flat_is_final_l.append(t == (L - 1))
        final_pos_l.append(cur + L - 1)
        cur += L
        offsets.append(cur)

    return {
        "n_seqs": len(suite),
        "total_valid_toks": cur,
        "seq_rings": np.asarray(seq_rings, dtype=np.int32),
        "seq_halves": np.asarray(seq_halves, dtype=np.int32),
        "seq_lengths": np.asarray(seq_lengths, dtype=np.int64),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "flat_ring": np.asarray(flat_ring_l, dtype=np.int32),
        "flat_half": np.asarray(flat_half_l, dtype=np.int32),
        "flat_is_final": np.asarray(flat_is_final_l, dtype=bool),
        "final_tok_positions": np.asarray(final_pos_l, dtype=np.int64),
    }


def _group_seq_indices_by_exact_length(seq_indices: Sequence[int], offsets: np.ndarray) -> Dict[int, List[int]]:
    by_len: Dict[int, List[int]] = {}
    for i in seq_indices:
        L = int(offsets[i + 1] - offsets[i])
        by_len.setdefault(L, []).append(int(i))
    return dict(sorted(by_len.items()))


@torch.no_grad()
def run_sequence_packed_attention(
    h_attn_in_flat: torch.Tensor,
    weights: Dict[str, torch.Tensor],
    layer_idx: int,
    cfg: KimiK31Config,
    offsets: np.ndarray,
    seq_indices: Sequence[int],
    *,
    use_fla: bool = False,
    dc_capture: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """Run exact causal KDA or Gated DSA attention grouped by exact sequence length (0 padding!).

    Grouping sequences by exact length `L` guarantees zero right-padding tokens in any batch,
    so `dc_capture['head_pre_sum']` and `n_attn_tokens` accumulate strictly over valid tokens!
    Returns flat `[N_sel_toks, H_dim]` aligned to sorted token segments of `seq_indices`,
    OR full `[N_total, H_dim]`? Returns `[N_total, H_dim]` with ONLY `seq_indices` slots populated
    (zero elsewhere) so flat token indexing stays identical to `offsets`.
    """
    prefix = f"language_model.model.layers.{layer_idx}"
    is_dsa = bool(cfg.is_dsa_layer(layer_idx) or f"{prefix}.self_attn.q_a_proj.weight" in weights)
    out_flat = torch.zeros_like(h_attn_in_flat)
    groups = _group_seq_indices_by_exact_length(seq_indices, offsets)

    for L, sids in groups.items():
        # Chunk large equal-length batches so peak VRAM stays bounded
        bs = 96
        for b0 in range(0, len(sids), bs):
            sub = sids[b0 : b0 + bs]
            h_b = torch.stack(
                [h_attn_in_flat[int(offsets[i]) : int(offsets[i + 1])] for i in sub],
                dim=0,
            )  # [B_sub, L, H] — zero padding!
            if is_dsa:
                out_b, _ = run_gated_dsa_attention(
                    h_b, weights, prefix, cfg, return_per_head_out=False, dc_capture=dc_capture
                )
            else:
                out_b, _ = run_kda_attention(
                    h_b, weights, prefix, cfg, use_fla=use_fla, return_per_head_out=False, dc_capture=dc_capture
                )
            for j, i in enumerate(sub):
                s0, s1 = int(offsets[i]), int(offsets[i + 1])
                out_flat[s0:s1].copy_(out_b[j])
            del h_b, out_b
    return out_flat


# =============================================================================
# 2. Pure-Weight Branch-Mesh Summary, Purity Census & Blind Half-B Grading
# =============================================================================
def compute_purity_census(atlas_layer: Dict[str, Any]) -> Dict[str, Any]:
    """Compute inside-expert `3,072`-switch micro-mesh purity census for one layer."""
    ex = atlas_layer["experts"]
    tf = np.asarray(ex["inside_expert_trunk_frac"], dtype=np.float64)
    pr = np.asarray(ex["inside_expert_purity_raw"], dtype=np.float64)
    n = max(1, tf.size)

    census: Dict[str, Any] = {
        "layer_idx": int(atlas_layer["layer_idx"]),
        "num_experts": int(tf.size),
        "purity_raw_mean": round(float(np.mean(pr)), 6),
        "purity_raw_std": round(float(np.std(pr)), 6),
        "purity_raw_min": round(float(np.min(pr)), 6),
        "purity_raw_p10": round(float(np.quantile(pr, 0.10)), 6),
        "purity_raw_p25": round(float(np.quantile(pr, 0.25)), 6),
        "purity_raw_p50": round(float(np.quantile(pr, 0.50)), 6),
        "purity_raw_p75": round(float(np.quantile(pr, 0.75)), 6),
        "purity_raw_p90": round(float(np.quantile(pr, 0.90)), 6),
        "purity_raw_max": round(float(np.max(pr)), 6),
        "frac_purity_ge_070": round(float((pr >= 0.70).sum()) / n, 6),
        "frac_purity_ge_080": round(float((pr >= 0.80).sum()) / n, 6),
        "frac_purity_ge_090": round(float((pr >= 0.90).sum()) / n, 6),
        "trunk_frac_mean": round(float(np.mean(tf)), 6),
        "trunk_frac_std": round(float(np.std(tf)), 6),
        "frac_pure_trunk_ge_070": round(float((tf >= 0.70).sum()) / n, 6),
        "frac_dual_purpose_040_060": round(float(((tf >= 0.40) & (tf <= 0.60)).sum()) / n, 6),
        "frac_pure_cloud_le_030": round(float((tf <= 0.30).sum()) / n, 6),
    }

    if "expert_switches" in atlas_layer and atlas_layer["expert_switches"]:
        pol = np.asarray(atlas_layer["expert_switches"]["sw_pol"], dtype=np.float64)
        census["switch_level_frac_trunk_gt0"] = round(float((pol > 0.0).mean()), 6)
        census["switch_level_pol_std"] = round(float(np.std(pol)), 6)
    return census


def _grade_vector_contrast(
    coord_map: Dict[str, np.ndarray],
    coord_names: Sequence[str],
    pos_B: np.ndarray,
    neg_B: np.ndarray,
    pos_A: np.ndarray,
    neg_A: np.ndarray,
    *,
    eps: float,
    baseline_ref_auroc: Optional[float] = None,
) -> Dict[str, Any]:
    """Grade coordinates blindly against Half B (`pos_B` vs `neg_B`) with split-half oracle."""
    active = (pos_B + neg_B) > 0.0
    n_active = int(active.sum())
    if n_active < 8:
        return {"n_active": n_active, "error": "too_few_active"}

    y_B = np.log((pos_B[active] + eps) / (neg_B[active] + eps))
    y_A = np.log((pos_A[active] + eps) / (neg_A[active] + eps))
    q75, q25 = float(np.quantile(y_B, 0.75)), float(np.quantile(y_B, 0.25))
    if q75 > q25:
        keep_bin = (y_B >= q75) | (y_B <= q25)
        lbl_bin = y_B[keep_bin] >= q75
    else:
        med = float(np.median(y_B))
        keep_bin = y_B != med
        if int(keep_bin.sum()) < 4:
            keep_bin = np.ones_like(y_B, dtype=bool)
        lbl_bin = y_B[keep_bin] > med

    oracle_auroc = binary_auroc(y_A[keep_bin], lbl_bin)
    oracle_rho = spearman_rho(y_A, y_B)

    coords_out: Dict[str, Any] = {}
    best_name = None
    best_auc = -1.0
    for cname in coord_names:
        if cname not in coord_map:
            continue
        arr = np.asarray(coord_map[cname], dtype=np.float64).reshape(-1)[active]
        auc_s = binary_auroc(arr[keep_bin], lbl_bin)
        rho_s = spearman_rho(arr, y_B)
        auc_o = max(auc_s, 1.0 - auc_s) if np.isfinite(auc_s) else float("nan")
        rho_a = abs(rho_s) if np.isfinite(rho_s) else float("nan")
        pct_auc = (
            100.0 * (auc_o - 0.5) / max(1e-12, oracle_auroc - 0.5)
            if (np.isfinite(auc_o) and np.isfinite(oracle_auroc) and oracle_auroc > 0.5)
            else float("nan")
        )
        pct_rho = (
            100.0 * rho_a / max(1e-12, abs(oracle_rho))
            if (np.isfinite(rho_a) and np.isfinite(oracle_rho) and abs(oracle_rho) > 1e-12)
            else float("nan")
        )
        entry: Dict[str, Any] = {
            "auroc_signed": round(float(auc_s), 4) if np.isfinite(auc_s) else None,
            "auroc_oriented": round(float(auc_o), 4) if np.isfinite(auc_o) else None,
            "spearman_signed": round(float(rho_s), 4) if np.isfinite(rho_s) else None,
            "spearman_abs": round(float(rho_a), 4) if np.isfinite(rho_a) else None,
            "pct_of_oracle_auroc": round(float(pct_auc), 2) if np.isfinite(pct_auc) else None,
            "pct_of_oracle_spearman": round(float(pct_rho), 2) if np.isfinite(pct_rho) else None,
        }
        if baseline_ref_auroc is not None and np.isfinite(auc_o):
            entry["delta_vs_stage1_baseline"] = round(float(auc_o - baseline_ref_auroc), 4)
        coords_out[cname] = entry
        if np.isfinite(auc_o) and auc_o > best_auc:
            best_auc = auc_o
            best_name = cname

    return {
        "n_active": n_active,
        "n_binary_extremes": int(keep_bin.sum()),
        "split_half_oracle_auroc": round(float(oracle_auroc), 4) if np.isfinite(oracle_auroc) else None,
        "split_half_oracle_spearman": round(float(oracle_rho), 4) if np.isfinite(oracle_rho) else None,
        "best_coord_oriented": best_name,
        "best_auroc_oriented": round(float(best_auc), 4) if best_auc >= 0.0 else None,
        "coords": coords_out,
    }


def grade_blind_half_b(
    atlas_by_layer: Dict[int, Dict[str, Any]],
    layers: Sequence[int],
    ledger: Dict[str, np.ndarray],
    telem_by_layer: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Blindly grade zero-text Branch-Mesh coordinates against `Half B` (`hi=1`) with ZERO fitting."""
    exp_coord_names = list(EXPERT_REQUIRED_COORDS) + ["inside_expert_trunk_frac"]
    head_coord_names = list(HEAD_REQUIRED_COORDS)
    sw_coord_names = list(SWITCH_REQUIRED_COORDS)

    # Pooled arrays across the 5 layers
    exp_pool: Dict[str, List[np.ndarray]] = {k: [] for k in exp_coord_names}
    head_pool: Dict[str, List[np.ndarray]] = {k: [] for k in head_coord_names}
    sw_pool: Dict[str, List[np.ndarray]] = {k: [] for k in sw_coord_names}

    exp_all_r1a_B, exp_all_r1b_B, exp_all_r3_B, exp_all_r4_B = [], [], [], []
    exp_all_r1a_A, exp_all_r1b_A, exp_all_r3_A, exp_all_r4_A = [], [], [], []
    exp_fin_r1a_B, exp_fin_r1b_B, exp_fin_r3_B, exp_fin_r4_B = [], [], [], []
    exp_fin_r1a_A, exp_fin_r1b_A, exp_fin_r3_A, exp_fin_r4_A = [], [], [], []

    hd_fin_r1a_B, hd_fin_r1b_B, hd_fin_r3_B, hd_fin_r4_B = [], [], [], []
    hd_fin_r1a_A, hd_fin_r1b_A, hd_fin_r3_A, hd_fin_r4_A = [], [], [], []

    sw_fin_r1a_B, sw_fin_r1b_B, sw_fin_r3_B, sw_fin_r4_B = [], [], [], []
    sw_fin_r1a_A, sw_fin_r1b_A, sw_fin_r3_A, sw_fin_r4_A = [], [], [], []

    per_layer_grade: Dict[str, Any] = {}

    for l in layers:
        al = atlas_by_layer[l]
        m = l - 1  # MoE ledger index

        # Experts (m = l - 1)
        ea_B = ledger["exp_w_all"][m, :, 1, :]  # [6, 896]
        ea_A = ledger["exp_w_all"][m, :, 0, :]
        ef_B = ledger["exp_w_fin"][m, :, 1, :]
        ef_A = ledger["exp_w_fin"][m, :, 0, :]

        for k in exp_coord_names:
            if k in al["experts"]:
                exp_pool[k].append(np.asarray(al["experts"][k], dtype=np.float64))

        exp_all_r1a_B.append(ea_B[0]); exp_all_r1b_B.append(ea_B[1]); exp_all_r3_B.append(ea_B[3]); exp_all_r4_B.append(ea_B[4])
        exp_all_r1a_A.append(ea_A[0]); exp_all_r1b_A.append(ea_A[1]); exp_all_r3_A.append(ea_A[3]); exp_all_r4_A.append(ea_A[4])
        exp_fin_r1a_B.append(ef_B[0]); exp_fin_r1b_B.append(ef_B[1]); exp_fin_r3_B.append(ef_B[3]); exp_fin_r4_B.append(ef_B[4])
        exp_fin_r1a_A.append(ef_A[0]); exp_fin_r1b_A.append(ef_A[1]); exp_fin_r3_A.append(ef_A[3]); exp_fin_r4_A.append(ef_A[4])

        # Heads (index l)
        hf_B = ledger["head_fin"][l, :, 1, :]
        hf_A = ledger["head_fin"][l, :, 0, :]
        for k in head_coord_names:
            if k in al["heads"]:
                head_pool[k].append(np.asarray(al["heads"][k], dtype=np.float64))
        hd_fin_r1a_B.append(hf_B[0]); hd_fin_r1b_B.append(hf_B[1]); hd_fin_r3_B.append(hf_B[3]); hd_fin_r4_B.append(hf_B[4])
        hd_fin_r1a_A.append(hf_A[0]); hd_fin_r1b_A.append(hf_A[1]); hd_fin_r3_A.append(hf_A[3]); hd_fin_r4_A.append(hf_A[4])

        # Shared switches (layer_telem)
        layer_sw_grade: Dict[str, Any] = {}
        if l in telem_by_layer and "shared_sw_fin" in telem_by_layer[l]:
            sf_B = np.asarray(telem_by_layer[l]["shared_sw_fin"][:, 1, :], dtype=np.float64)
            sf_A = np.asarray(telem_by_layer[l]["shared_sw_fin"][:, 0, :], dtype=np.float64)
            for k in sw_coord_names:
                if k in al["shared_switches"]:
                    sw_pool[k].append(np.asarray(al["shared_switches"][k], dtype=np.float64))
            sw_fin_r1a_B.append(sf_B[0]); sw_fin_r1b_B.append(sf_B[1]); sw_fin_r3_B.append(sf_B[3]); sw_fin_r4_B.append(sf_B[4])
            sw_fin_r1a_A.append(sf_A[0]); sw_fin_r1b_A.append(sf_A[1]); sw_fin_r3_A.append(sf_A[3]); sw_fin_r4_A.append(sf_A[4])
            layer_sw_grade = {
                "r4_vs_r1a": _grade_vector_contrast(
                    al["shared_switches"], sw_coord_names, sf_B[4], sf_B[0], sf_A[4], sf_A[0], eps=1e-6
                ),
                "r4_vs_r1": _grade_vector_contrast(
                    al["shared_switches"], sw_coord_names, sf_B[4], sf_B[0] + sf_B[1], sf_A[4], sf_A[0] + sf_A[1], eps=1e-6
                ),
                "r3r4_vs_r1": _grade_vector_contrast(
                    al["shared_switches"], sw_coord_names, sf_B[3] + sf_B[4], sf_B[0] + sf_B[1], sf_A[3] + sf_A[4], sf_A[0] + sf_A[1], eps=1e-6
                ),
            }

        per_layer_grade[str(l)] = {
            "layer_idx": int(l),
            "is_dsa": bool(al["is_dsa"]),
            "is_control_bus_hub": bool(al["is_control_bus_hub"]),
            "experts_all": {
                "r4_vs_r1a": _grade_vector_contrast(
                    al["experts"], exp_coord_names, ea_B[4], ea_B[0], ea_A[4], ea_A[0],
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
                "r4_vs_r1": _grade_vector_contrast(
                    al["experts"], exp_coord_names, ea_B[4], ea_B[0] + ea_B[1], ea_A[4], ea_A[0] + ea_A[1],
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
                "r3r4_vs_r1": _grade_vector_contrast(
                    al["experts"], exp_coord_names, ea_B[3] + ea_B[4], ea_B[0] + ea_B[1], ea_A[3] + ea_A[4], ea_A[0] + ea_A[1],
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
            },
            "experts_fin": {
                "r4_vs_r1a": _grade_vector_contrast(
                    al["experts"], exp_coord_names, ef_B[4], ef_B[0], ef_A[4], ef_A[0],
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
                "r4_vs_r1": _grade_vector_contrast(
                    al["experts"], exp_coord_names, ef_B[4], ef_B[0] + ef_B[1], ef_A[4], ef_A[0] + ef_A[1],
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
                "r3r4_vs_r1": _grade_vector_contrast(
                    al["experts"], exp_coord_names, ef_B[3] + ef_B[4], ef_B[0] + ef_B[1], ef_A[3] + ef_A[4], ef_A[0] + ef_A[1],
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
            },
            "heads_fin": {
                "r4_vs_r1a": _grade_vector_contrast(
                    al["heads"], head_coord_names, hf_B[4], hf_B[0], hf_A[4], hf_A[0],
                    eps=1e-6, baseline_ref_auroc=STAGE1_HEAD_BASELINE_AUROC,
                ),
                "r4_vs_r1": _grade_vector_contrast(
                    al["heads"], head_coord_names, hf_B[4], hf_B[0] + hf_B[1], hf_A[4], hf_A[0] + hf_A[1],
                    eps=1e-6, baseline_ref_auroc=STAGE1_HEAD_BASELINE_AUROC,
                ),
            },
            "shared_sw_fin": layer_sw_grade,
        }

    exp_pool_cat = {k: np.concatenate(v) for k, v in exp_pool.items() if v}
    head_pool_cat = {k: np.concatenate(v) for k, v in head_pool.items() if v}

    p_ea_r1a_B = np.concatenate(exp_all_r1a_B); p_ea_r1b_B = np.concatenate(exp_all_r1b_B)
    p_ea_r3_B = np.concatenate(exp_all_r3_B); p_ea_r4_B = np.concatenate(exp_all_r4_B)
    p_ea_r1a_A = np.concatenate(exp_all_r1a_A); p_ea_r1b_A = np.concatenate(exp_all_r1b_A)
    p_ea_r3_A = np.concatenate(exp_all_r3_A); p_ea_r4_A = np.concatenate(exp_all_r4_A)

    p_ef_r1a_B = np.concatenate(exp_fin_r1a_B); p_ef_r1b_B = np.concatenate(exp_fin_r1b_B)
    p_ef_r3_B = np.concatenate(exp_fin_r3_B); p_ef_r4_B = np.concatenate(exp_fin_r4_B)
    p_ef_r1a_A = np.concatenate(exp_fin_r1a_A); p_ef_r1b_A = np.concatenate(exp_fin_r1b_A)
    p_ef_r3_A = np.concatenate(exp_fin_r3_A); p_ef_r4_A = np.concatenate(exp_fin_r4_A)

    p_hf_r1a_B = np.concatenate(hd_fin_r1a_B); p_hf_r1b_B = np.concatenate(hd_fin_r1b_B)
    p_hf_r3_B = np.concatenate(hd_fin_r3_B); p_hf_r4_B = np.concatenate(hd_fin_r4_B)
    p_hf_r1a_A = np.concatenate(hd_fin_r1a_A); p_hf_r1b_A = np.concatenate(hd_fin_r1b_A)
    p_hf_r3_A = np.concatenate(hd_fin_r3_A); p_hf_r4_A = np.concatenate(hd_fin_r4_A)

    pooled_sw = {}
    if sw_fin_r1a_B:
        sw_pool_cat = {k: np.concatenate(v) for k, v in sw_pool.items() if v}
        p_sf_r1a_B = np.concatenate(sw_fin_r1a_B); p_sf_r1b_B = np.concatenate(sw_fin_r1b_B)
        p_sf_r3_B = np.concatenate(sw_fin_r3_B); p_sf_r4_B = np.concatenate(sw_fin_r4_B)
        p_sf_r1a_A = np.concatenate(sw_fin_r1a_A); p_sf_r1b_A = np.concatenate(sw_fin_r1b_A)
        p_sf_r3_A = np.concatenate(sw_fin_r3_A); p_sf_r4_A = np.concatenate(sw_fin_r4_A)
        pooled_sw = {
            "r4_vs_r1a": _grade_vector_contrast(
                sw_pool_cat, sw_coord_names, p_sf_r4_B, p_sf_r1a_B, p_sf_r4_A, p_sf_r1a_A, eps=1e-6
            ),
            "r4_vs_r1": _grade_vector_contrast(
                sw_pool_cat, sw_coord_names, p_sf_r4_B, p_sf_r1a_B + p_sf_r1b_B, p_sf_r4_A, p_sf_r1a_A + p_sf_r1b_A, eps=1e-6
            ),
            "r3r4_vs_r1": _grade_vector_contrast(
                sw_pool_cat, sw_coord_names, p_sf_r3_B + p_sf_r4_B, p_sf_r1a_B + p_sf_r1b_B, p_sf_r3_A + p_sf_r4_A, p_sf_r1a_A + p_sf_r1b_A, eps=1e-6
            ),
        }

    return {
        "stage1_baseline_ref": {
            "router_r4_vs_r1a_auroc": STAGE1_ROUTER_BASELINE_AUROC,
            "head_r4_vs_r1a_auroc": STAGE1_HEAD_BASELINE_AUROC,
            "ceiling_summary": STAGE1_CEILING_NOTE,
        },
        "pooled": {
            "experts_all": {
                "r4_vs_r1a": _grade_vector_contrast(
                    exp_pool_cat, exp_coord_names, p_ea_r4_B, p_ea_r1a_B, p_ea_r4_A, p_ea_r1a_A,
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
                "r4_vs_r1": _grade_vector_contrast(
                    exp_pool_cat, exp_coord_names, p_ea_r4_B, p_ea_r1a_B + p_ea_r1b_B, p_ea_r4_A, p_ea_r1a_A + p_ea_r1b_A,
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
                "r3r4_vs_r1": _grade_vector_contrast(
                    exp_pool_cat, exp_coord_names, p_ea_r3_B + p_ea_r4_B, p_ea_r1a_B + p_ea_r1b_B, p_ea_r3_A + p_ea_r4_A, p_ea_r1a_A + p_ea_r1b_A,
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
            },
            "experts_fin": {
                "r4_vs_r1a": _grade_vector_contrast(
                    exp_pool_cat, exp_coord_names, p_ef_r4_B, p_ef_r1a_B, p_ef_r4_A, p_ef_r1a_A,
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
                "r4_vs_r1": _grade_vector_contrast(
                    exp_pool_cat, exp_coord_names, p_ef_r4_B, p_ef_r1a_B + p_ef_r1b_B, p_ef_r4_A, p_ef_r1a_A + p_ef_r1b_A,
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
                "r3r4_vs_r1": _grade_vector_contrast(
                    exp_pool_cat, exp_coord_names, p_ef_r3_B + p_ef_r4_B, p_ef_r1a_B + p_ef_r1b_B, p_ef_r3_A + p_ef_r4_A, p_ef_r1a_A + p_ef_r1b_A,
                    eps=1e-4, baseline_ref_auroc=STAGE1_ROUTER_BASELINE_AUROC,
                ),
            },
            "heads_fin": {
                "r4_vs_r1a": _grade_vector_contrast(
                    head_pool_cat, head_coord_names, p_hf_r4_B, p_hf_r1a_B, p_hf_r4_A, p_hf_r1a_A,
                    eps=1e-6, baseline_ref_auroc=STAGE1_HEAD_BASELINE_AUROC,
                ),
                "r4_vs_r1": _grade_vector_contrast(
                    head_pool_cat, head_coord_names, p_hf_r4_B, p_hf_r1a_B + p_hf_r1b_B, p_hf_r4_A, p_hf_r1a_A + p_hf_r1b_A,
                    eps=1e-6, baseline_ref_auroc=STAGE1_HEAD_BASELINE_AUROC,
                ),
                "r3r4_vs_r1": _grade_vector_contrast(
                    head_pool_cat, head_coord_names, p_hf_r3_B + p_hf_r4_B, p_hf_r1a_B + p_hf_r1b_B, p_hf_r3_A + p_hf_r4_A, p_hf_r1a_A + p_hf_r1b_A,
                    eps=1e-6, baseline_ref_auroc=STAGE1_HEAD_BASELINE_AUROC,
                ),
            },
            "shared_sw_fin": pooled_sw,
        },
        "per_layer": per_layer_grade,
    }


# =============================================================================
# 3. Live Pure-Cut Batched Sweep & Fidelity Metrics
# =============================================================================
def compute_ring_fidelity_metrics(
    test_flat: torch.Tensor,
    ref_flat: torch.Tensor,
    mask_half: np.ndarray,
    flat_ring: np.ndarray,
    flat_is_final: np.ndarray,
) -> Dict[str, Any]:
    """Compute per-Ring (`0..5` + overall) All-token & Final-token cosine sim and relative L2 error."""
    t_f = test_flat[mask_half].float()
    r_f = ref_flat[mask_half].float()
    r_sub = flat_ring[mask_half]
    fin_sub = flat_is_final[mask_half]

    per_tok_cos = F.cosine_similarity(t_f, r_f, dim=-1)
    diff_f = t_f - r_f

    def _stats(sel: np.ndarray) -> Dict[str, float]:
        idx = torch.as_tensor(np.flatnonzero(sel), dtype=torch.long, device=t_f.device)
        if idx.numel() == 0:
            return {"cos": float("nan"), "rel_l2": float("nan"), "n_toks": 0}
        c_val = float(per_tok_cos.index_select(0, idx).mean().item())
        d_n = float(diff_f.index_select(0, idx).norm().item())
        r_n = float(r_f.index_select(0, idx).norm().clamp_min(1e-12).item())
        return {
            "cos": round(c_val, 6),
            "rel_l2": round(d_n / r_n, 6),
            "n_toks": int(idx.numel()),
        }

    all_rings: Dict[str, Any] = {}
    fin_rings: Dict[str, Any] = {}
    for ri, rname in enumerate(RINGS):
        m_a = r_sub == ri
        m_f = m_a & fin_sub
        all_rings[rname] = _stats(m_a)
        fin_rings[rname] = _stats(m_f)

    all_rings["overall"] = _stats(np.ones_like(r_sub, dtype=bool))
    fin_rings["overall"] = _stats(fin_sub)
    all_rings["r1_core_mean_cos"] = round(
        float(np.mean([all_rings[RINGS[i]]["cos"] for i in (0, 1, 2)])), 6
    )
    fin_rings["r1_core_mean_cos"] = round(
        float(np.mean([fin_rings[RINGS[i]]["cos"] for i in (0, 1, 2)])), 6
    )
    return {"all_tokens": all_rings, "final_token": fin_rings}


def _make_fast_expert_loader_from_source(
    expert_source: Any,
    layer_idx: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Return single-expert `(w1, w2, w3)` loader supporting both MXFP4 `safe_open` and dict sources."""
    if hasattr(expert_source, "get_tensor"):
        return make_safetensors_expert_loader(expert_source, layer_idx, device, dtype)
    if isinstance(expert_source, dict):
        prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
        if f"{prefix}.0.w1.weight_packed" in expert_source:
            return make_dict_expert_loader(expert_source, layer_idx, device, dtype)
        if "w1" in expert_source:
            w1_all = expert_source["w1"].to(device=device, dtype=dtype)
            w2_all = expert_source["w2"].to(device=device, dtype=dtype)
            w3_all = expert_source["w3"].to(device=device, dtype=dtype)
            return lambda eid: (w1_all[eid], w2_all[eid], w3_all[eid])
    raise TypeError(f"Unsupported expert_source type: {type(expert_source)}")


@torch.no_grad()
def compute_moe_route_groups_single_pass(
    h_mlp_in_flat: torch.Tensor,
    sw_orig_dev: Dict[str, torch.Tensor],
    expert_loader: Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    layer_idx: int,
    cfg: KimiK31Config,
    keep_eid_sets: Sequence[Tuple[int, ...]],
    *,
    dc_half_a_mask: Optional[torch.Tensor] = None,
) -> Tuple[Dict[Tuple[int, ...], torch.Tensor], Optional[torch.Tensor]]:
    """Compute `y_normed_by_group` across all unique `keep_eids` in ONE `0..E-1` expert pass."""
    N, _ = h_mlp_in_flat.shape
    dev = h_mlp_in_flat.device
    dtype = h_mlp_in_flat.dtype
    moe_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe"

    gate_w = sw_orig_dev[f"{moe_p}.gate.weight"]
    e_bias = sw_orig_dev[f"{moe_p}.gate.e_score_correction_bias"]
    z_flat = F.linear(h_mlp_in_flat, sw_orig_dev[f"{moe_p}.routed_expert_down_proj.weight"])
    D_lat = int(z_flat.shape[-1])
    norm_w = sw_orig_dev[f"{moe_p}.routed_expert_norm.weight"]

    route_groups: Dict[Tuple[int, ...], Dict[str, Any]] = {}
    for keep_key in keep_eid_sets:
        if keep_key in route_groups:
            continue
        allowed_t = (
            None
            if len(keep_key) == cfg.num_experts and keep_key == tuple(range(cfg.num_experts))
            else torch.tensor(keep_key, dtype=torch.long, device=dev)
        )
        topk_idx, topk_w, _ = route_tokens(h_mlp_in_flat, gate_w, e_bias, cfg, allowed_experts=allowed_t)
        flat_eids = topk_idx.reshape(-1)
        flat_w = topk_w.reshape(-1)
        K_top = topk_idx.shape[-1]
        flat_tok = torch.arange(N, device=dev, dtype=torch.long).repeat_interleave(K_top)
        order = torch.argsort(flat_eids, stable=True)
        sorted_eids = flat_eids.index_select(0, order)
        sorted_tok = flat_tok.index_select(0, order)
        sorted_w = flat_w.index_select(0, order)
        uniq_eids, counts = torch.unique_consecutive(sorted_eids, return_counts=True)

        eid_slices: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        cur = 0
        for eid, cnt in zip(uniq_eids.tolist(), counts.tolist()):
            eid_slices[int(eid)] = (
                sorted_tok[cur : cur + cnt],
                sorted_w[cur : cur + cnt].unsqueeze(-1),
            )
            cur += cnt

        route_groups[keep_key] = {
            "eid_slices": eid_slices,
            "y_lat": torch.zeros((N, D_lat), dtype=torch.float32, device=dev),
        }

    for eid in range(cfg.num_experts):
        users = [g for g in route_groups.values() if eid in g["eid_slices"]]
        if not users:
            continue
        w1, w2, w3 = expert_loader(eid)
        for g in users:
            tok_pos, w_e = g["eid_slices"][eid]
            z_sub = z_flat.index_select(0, tok_pos)
            g_e = F.linear(z_sub, w1)
            u_e = F.linear(z_sub, w3)
            act_e = situ_and_mul(g_e, u_e, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
            out_e = F.linear(act_e, w2).float()
            g["y_lat"].index_add_(0, tok_pos, out_e * w_e)
        del w1, w2, w3

    y_normed_by_group: Dict[Tuple[int, ...], torch.Tensor] = {}
    dc_routed_lat_mean: Optional[torch.Tensor] = None
    full_key = tuple(range(cfg.num_experts))
    for keep_key, g in route_groups.items():
        yn = rms_norm(g["y_lat"].to(dtype), norm_w, eps=cfg.rms_norm_eps)
        y_normed_by_group[keep_key] = yn
        if dc_half_a_mask is not None and keep_key == full_key:
            n_a = max(1, int(dc_half_a_mask.sum().item()))
            dc_routed_lat_mean = (yn[dc_half_a_mask].float().double().sum(dim=0) / float(n_a)).cpu()
        del g["y_lat"], g["eid_slices"]

    return y_normed_by_group, dc_routed_lat_mean


@torch.no_grad()
def apply_moe_configs_from_groups(
    h_mlp_in_flat: torch.Tensor,
    y_normed_by_group: Dict[Tuple[int, ...], torch.Tensor],
    layer_idx: int,
    cfg: KimiK31Config,
    configs: Sequence[Dict[str, Any]],
    *,
    dtype: Optional[torch.dtype] = None,
) -> Dict[str, torch.Tensor]:
    """Compute final `mlp_out` for any MoE configs using precomputed `y_normed_by_group`."""
    moe_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
    dev = h_mlp_in_flat.device
    dt = dtype or h_mlp_in_flat.dtype
    mlp_outs: Dict[str, torch.Tensor] = {}
    for c in configs:
        cname = c["name"]
        owns_sw = False
        if "sw_dev" in c and c["sw_dev"] is not None:
            sw_c = c["sw_dev"]
        elif "sw_fn" in c and c["sw_fn"] is not None:
            sw_c = _spine_to_device(c["sw_fn"](), dev, dt)
            owns_sw = True
        else:
            raise KeyError(f"Config {cname} missing both sw_dev and sw_fn")
        keep_key = tuple(c["plan"].keep_eids)

        sh_gate = F.linear(h_mlp_in_flat, sw_c[f"{moe_p}.shared_experts.gate_proj.weight"])
        sh_up = F.linear(h_mlp_in_flat, sw_c[f"{moe_p}.shared_experts.up_proj.weight"])
        sh_act = situ_and_mul(sh_gate, sh_up, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
        shared_out = F.linear(sh_act, sw_c[f"{moe_p}.shared_experts.down_proj.weight"])
        sh_b_k = f"{moe_p}.shared_experts.down_proj.bias"
        if sh_b_k in sw_c:
            shared_out = (shared_out.float() + sw_c[sh_b_k].float()).to(shared_out.dtype)

        yn = y_normed_by_group[keep_key]
        routed_out = F.linear(yn, sw_c[f"{moe_p}.routed_expert_up_proj.weight"])
        ru_b_k = f"{moe_p}.routed_expert_up_proj.bias"
        if ru_b_k in sw_c:
            routed_out = (routed_out.float() + sw_c[ru_b_k].float()).to(routed_out.dtype)

        mlp_outs[cname] = (shared_out + routed_out).detach()
        if owns_sw:
            del sw_c
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    return mlp_outs


def _spine_to_device(sw_cpu: Dict[str, torch.Tensor], dev: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    return {
        k: v.to(device=dev, dtype=(torch.float32 if v.dtype == torch.float32 else dtype))
        for k, v in sw_cpu.items()
    }


# =============================================================================
# 4. M2 Deferred Checks on remote GPU CUDA (`chunk_kda` H<96, Physical Export/Reload, 0.0 Det)
# =============================================================================
@torch.no_grad()
def run_m2_deferred_checks_on_layer(
    layer_idx: int,
    sw_cpu: Dict[str, torch.Tensor],
    expert_source: Any,
    atlas_layer: Dict[str, Any],
    q_res: Dict[str, Any],
    dc_means_A: Dict[str, Any],
    h_attn_in: torch.Tensor,
    h_mlp_in: torch.Tensor,
    token_idx: Dict[str, Any],
    cfg: KimiK31Config,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    is_synthetic_smoke: bool = False,
) -> Dict[str, Any]:
    """Run M2 deferred CUDA/disk verification on `L72` (before releasing rolling raw shard)."""
    set_exact_determinism()
    offsets = token_idx["offsets"]
    seqs_B = [i for i in range(token_idx["n_seqs"]) if int(token_idx["seq_halves"][i]) == 1]
    half_b_mask = torch.as_tensor(token_idx["flat_half"] == 1, dtype=torch.bool, device=dev)
    h_mlp_B = h_mlp_in[half_b_mask].unsqueeze(0)

    # 1. `fla.ops.kda.chunk_kda` compatibility with sliced `H < 96` (on CUDA)
    chunk_kda_checks: Dict[str, Any] = {}
    if not atlas_layer["is_dsa"]:
        for frac in (0.125, 0.25):
            pl_h = select_pure_cut_plan(
                atlas_layer, {"kda_head_cut_frac": frac, "late_head_start": 62}
            )
            biases_h = compute_dc_biases_for_cut(sw_cpu, layer_idx, pl_h, dc_means_A, Q_cloud_shielded=None)
            sw_sliced, h_meta = physically_cut_kda_heads(
                sw_cpu, layer_idx, pl_h.cut_kda_heads, dc_bias=biases_h["o_proj_dc_bias"], cfg=cfg
            )
            H_new = int(h_meta["H_kept"])
            sw_s_dev = _spine_to_device(sw_sliced, dev, dtype)
            out_rec = run_sequence_packed_attention(
                h_attn_in, sw_s_dev, layer_idx, cfg, offsets, seqs_B, use_fla=False
            )
            if dev.type == "cuda":
                # Verify chunk_kda directly (no silent fallback!) on first Half-B batch
                from fla.ops.kda import chunk_kda  # noqa: PLC0415

                p = f"language_model.model.layers.{layer_idx}.self_attn"
                s0, s1 = int(offsets[seqs_B[0]]), int(offsets[seqs_B[0] + 1])
                h_sample = h_attn_in[s0:s1].unsqueeze(0)
                D = int(sw_s_dev[f"{p}.o_norm.weight"].shape[0])
                from kimi_layer_engine import causal_depthwise_conv1d_silu  # noqa: PLC0415

                q_t = causal_depthwise_conv1d_silu(F.linear(h_sample, sw_s_dev[f"{p}.q_proj.weight"]), sw_s_dev[f"{p}.q_conv1d.weight"]).view(1, s1 - s0, H_new, D)
                k_t = causal_depthwise_conv1d_silu(F.linear(h_sample, sw_s_dev[f"{p}.k_proj.weight"]), sw_s_dev[f"{p}.k_conv1d.weight"]).view(1, s1 - s0, H_new, D)
                v_t = causal_depthwise_conv1d_silu(F.linear(h_sample, sw_s_dev[f"{p}.v_proj.weight"]), sw_s_dev[f"{p}.v_conv1d.weight"]).view(1, s1 - s0, H_new, D)
                beta_t = torch.sigmoid(F.linear(h_sample, sw_s_dev[f"{p}.b_proj.weight"]).float())
                a_t = F.linear(F.linear(h_sample, sw_s_dev[f"{p}.f_a_proj.weight"]), sw_s_dev[f"{p}.f_b_proj.weight"]).view(1, s1 - s0, H_new, D).float()
                A_log_t = sw_s_dev[f"{p}.A_log"].float().reshape(-1)[:H_new].view(1, 1, H_new, 1)
                dt_t = sw_s_dev[f"{p}.dt_bias"].float().view(1, 1, H_new, D)
                g_t = cfg.kda_gate_lower_bound * torch.sigmoid(torch.exp(A_log_t) * (a_t + dt_t))

                o_fla_direct, _ = chunk_kda(
                    q=q_t, k=k_t, v=v_t, g=g_t, beta=beta_t,
                    scale=D ** -0.5, use_qk_l2norm_in_kernel=True,
                    use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                )
                assert o_fla_direct is not None and torch.isfinite(o_fla_direct).all()
                o_rec_direct = kda_recurrent_pytorch(q_t, k_t, v_t, g_t, beta_t, scale=D ** -0.5, use_qk_l2norm=True)
                direct_diff = float((o_fla_direct.float() - o_rec_direct.float()).abs().max().item())

                out_fla = run_sequence_packed_attention(
                    h_attn_in, sw_s_dev, layer_idx, cfg, offsets, seqs_B, use_fla=True
                )
                b_idx = torch.as_tensor(np.flatnonzero(token_idx["flat_half"] == 1), dtype=torch.long, device=dev)
                full_diff = float((out_fla[b_idx].float() - out_rec[b_idx].float()).abs().max().item())
                full_cos = float(F.cosine_similarity(out_fla[b_idx].float(), out_rec[b_idx].float(), dim=-1).mean().item())
                chunk_kda_checks[f"H_{H_new}"] = {
                    "H_kept": H_new,
                    "fla_direct_ok": True,
                    "direct_max_abs_diff": round(direct_diff, 6),
                    "packed_max_abs_diff": round(full_diff, 6),
                    "packed_mean_cos": round(full_cos, 6),
                }
                del q_t, k_t, v_t, beta_t, a_t, A_log_t, dt_t, g_t, o_fla_direct, o_rec_direct, out_fla, b_idx
            else:
                chunk_kda_checks[f"H_{H_new}"] = {
                    "H_kept": H_new,
                    "fla_direct_ok": False,
                    "note": "CPU smoke — verified PyTorch recurrent path on sliced H",
                    "out_finite": bool(torch.isfinite(out_rec).all().item()),
                }
            del sw_s_dev, sw_sliced, out_rec
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    # 2. Full `physically_carve_layer_and_export` -> `.safetensors` (or `.pt` in smoke) disk reload parity
    plan_comb = select_pure_cut_plan(
        atlas_layer,
        {
            "expert_cut_frac": 0.50,
            "kda_head_cut_frac": 0.125 if not atlas_layer["is_dsa"] else 0.0,
            "shared_cut_frac": 0.15,
            "q_sub_rank": q_res["k_got"],
            "late_head_start": 62,
            "late_shared_start": 62,
            "late_q_start": 0,
        },
    )
    Q_cloud = q_res["Q_cloud_shielded"] if q_res["k_got"] > 0 else None
    file_ext = ".pt" if is_synthetic_smoke else ".safetensors"

    with tempfile.TemporaryDirectory() as tmpdir:
        man = physically_carve_layer_and_export(
            layer_idx,
            sw_cpu,
            expert_source,
            plan_comb,
            tmpdir,
            Q_cloud_shielded=Q_cloud,
            layer_dc_means=dc_means_A,
            cfg=cfg,
            file_ext=file_ext,
        )
        sw_disk_1 = load_tensors_file(Path(tmpdir) / man["spine_file"])
        sw_disk_2 = load_tensors_file(Path(tmpdir) / man["spine_file"])
        ew_disk_1 = load_tensors_file(Path(tmpdir) / man["experts_file"])
        ew_disk_2 = load_tensors_file(Path(tmpdir) / man["experts_file"])

        # Bit-exact reload parity (load_1 == load_2)
        spine_reload_diff = max(float((sw_disk_1[k] - sw_disk_2[k]).abs().max().item()) for k in sw_disk_1)
        exp_reload_diff = max(float((ew_disk_1[k] - ew_disk_2[k]).abs().max().item()) for k in ew_disk_1)
        assert spine_reload_diff == 0.0 and exp_reload_diff == 0.0

        # Bit-exact untouched MXFP4 verification against original expert_source
        exp_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
        mxfp4_bit_exact = True
        for new_eid, orig_eid in enumerate(man["expert_carve"]["kept_expert_ids"]):
            for proj in ("w1", "w2", "w3"):
                for suf in ("weight_packed", "weight_scale"):
                    k_new = f"{exp_p}.{new_eid}.{proj}.{suf}"
                    k_orig = f"{exp_p}.{orig_eid}.{proj}.{suf}"
                    t_orig = expert_source.get_tensor(k_orig) if hasattr(expert_source, "get_tensor") else expert_source[k_orig]
                    if not torch.equal(ew_disk_1[k_new], t_orig):
                        mxfp4_bit_exact = False
                        raise AssertionError(f"MXFP4 bit-exact mismatch at {k_new} vs {k_orig}")

        # Physical vs Masked/Hooked forward parity on Half B
        sw_d_dev = _spine_to_device(sw_disk_1, dev, dtype)
        ldr_phys = make_dict_expert_loader(ew_disk_1, layer_idx, dev, dtype)
        attn_phys = run_sequence_packed_attention(
            h_attn_in, sw_d_dev, layer_idx, cfg, offsets, seqs_B, use_fla=False
        )
        moe_phys, _ = run_latent_moe(h_mlp_B, sw_d_dev, ldr_phys, f"language_model.model.layers.{layer_idx}", cfg)

        # Hooked/Masked equivalent using uncarved expert_source + masked spine
        biases = compute_dc_biases_for_cut(sw_cpu, layer_idx, plan_comb, dc_means_A, Q_cloud_shielded=Q_cloud)
        sw_hook = {k: v.detach().cpu().clone() for k, v in sw_cpu.items()}
        p_sa = f"language_model.model.layers.{layer_idx}.self_attn"
        p_moe = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
        if plan_comb.cut_kda_heads:
            D_hd = int(sw_hook[f"{p_sa}.o_norm.weight"].shape[0])
            for h_cut in plan_comb.cut_kda_heads:
                sw_hook[f"{p_sa}.o_proj.weight"][:, h_cut * D_hd : (h_cut + 1) * D_hd] = 0.0
        if biases["o_proj_dc_bias"] is not None:
            sw_hook[f"{p_sa}.o_proj.bias"] = biases["o_proj_dc_bias"]
        if plan_comb.cut_shared_switches:
            sw_hook[f"{p_moe}.shared_experts.down_proj.weight"][:, torch.tensor(plan_comb.cut_shared_switches, dtype=torch.long)] = 0.0
        if biases["shared_down_dc_bias"] is not None:
            sw_hook[f"{p_moe}.shared_experts.down_proj.bias"] = biases["shared_down_dc_bias"]
        if Q_cloud is not None:
            sw_hook, _ = apply_shielded_cloud_projection(
                sw_hook, layer_idx, Q_cloud, dc_bias=biases["routed_up_dc_bias"]
            )
        sw_h_dev = _spine_to_device(sw_hook, dev, dtype)
        ldr_orig = _make_fast_expert_loader_from_source(expert_source, layer_idx, dev, dtype)
        attn_hook = run_sequence_packed_attention(
            h_attn_in, sw_h_dev, layer_idx, cfg, offsets, seqs_B, use_fla=False
        )
        allowed_t = torch.tensor(plan_comb.keep_eids, dtype=torch.long, device=dev)
        moe_hook, _ = run_latent_moe(
            h_mlp_B, sw_h_dev, ldr_orig, f"language_model.model.layers.{layer_idx}", cfg, allowed_experts=allowed_t
        )

        # Determinism repeat check (0.0 diff)
        attn_phys_2 = run_sequence_packed_attention(
            h_attn_in, sw_d_dev, layer_idx, cfg, offsets, seqs_B, use_fla=False
        )
        moe_phys_2, _ = run_latent_moe(h_mlp_B, sw_d_dev, ldr_phys, f"language_model.model.layers.{layer_idx}", cfg)
        det_diff = max(
            float((attn_phys - attn_phys_2).abs().max().item()),
            float((moe_phys - moe_phys_2).abs().max().item()),
        )

        b_idx = torch.as_tensor(np.flatnonzero(token_idx["flat_half"] == 1), dtype=torch.long, device=dev)
        phys_vs_masked_attn = float((attn_phys[b_idx].float() - attn_hook[b_idx].float()).abs().max().item())
        phys_vs_masked_moe = float((moe_phys.float() - moe_hook.float()).abs().max().item())
        del sw_d_dev, sw_h_dev, sw_hook, sw_disk_1, sw_disk_2, ew_disk_1, ew_disk_2
        del attn_phys, attn_hook, moe_phys, moe_hook, attn_phys_2, moe_phys_2
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "layer_idx": int(layer_idx),
        "file_ext": file_ext,
        "chunk_kda_sliced_H_checks": chunk_kda_checks,
        "physical_carve_dims": man["dims"],
        "spine_reload_max_diff": spine_reload_diff,
        "experts_reload_max_diff": exp_reload_diff,
        "mxfp4_bit_exact": mxfp4_bit_exact,
        "phys_vs_masked_attn_max_diff": round(phys_vs_masked_attn, 7),
        "phys_vs_masked_moe_max_diff": round(phys_vs_masked_moe, 7),
        "determinism_repeat_diff": det_diff,
    }


# =============================================================================
# 5. Per-Layer Pipeline & Stage 1 Gate (Zero Half-B Leakage in Thresholds!)
# =============================================================================
def process_single_layer(
    layer_idx: int,
    spine_prev: Optional[Dict[str, torch.Tensor]],
    spine_curr: Dict[str, torch.Tensor],
    spine_next: Optional[Dict[str, torch.Tensor]],
    embed_head: Dict[str, torch.Tensor],
    expert_source: Any,
    replay_payload: Dict[str, torch.Tensor],
    token_idx: Dict[str, Any],
    cfg: KimiK31Config,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    expert_batch_size: int = 8,
    vocab_chunk: int = 16384,
    use_fla: bool = False,
    run_deferred_checks: bool = False,
    is_synthetic_smoke: bool = False,
) -> Dict[str, Any]:
    """Run Phase 1 (Pure-Weight Branch-Mesh) + Phase 3 (Live Pure-Cut Frontier) for one layer."""
    t_start = time.perf_counter()
    set_exact_determinism()

    # ---- Phase 1: Pure-Weight Branch-Mesh (0 prompts, 0 forward passes) ----
    # Fast GPU-dequantizing batch_loader for safe_open handles
    if hasattr(expert_source, "get_tensor"):
        exp_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"

        def _gpu_deq_batch_loader(st_e: int, ed_e: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            w1_p = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w1.weight_packed") for e in range(st_e, ed_e)], dim=0).to(dev)
            w1_s = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w1.weight_scale") for e in range(st_e, ed_e)], dim=0).to(dev)
            w2_p = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w2.weight_packed") for e in range(st_e, ed_e)], dim=0).to(dev)
            w2_s = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w2.weight_scale") for e in range(st_e, ed_e)], dim=0).to(dev)
            w3_p = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w3.weight_packed") for e in range(st_e, ed_e)], dim=0).to(dev)
            w3_s = torch.stack([expert_source.get_tensor(f"{exp_p}.{e}.w3.weight_scale") for e in range(st_e, ed_e)], dim=0).to(dev)
            return (
                dequantize_mxfp4_batch(w1_p, w1_s, out_dtype=torch.float32),
                dequantize_mxfp4_batch(w2_p, w2_s, out_dtype=torch.float32),
                dequantize_mxfp4_batch(w3_p, w3_s, out_dtype=torch.float32),
            )

        bm_expert_arg: Any = _gpu_deq_batch_loader
    else:
        bm_expert_arg = expert_source

    t_bm = time.perf_counter()
    atlas_l = compute_layer_branch_mesh(
        layer_idx,
        spine_prev,
        spine_curr,
        spine_next,
        embed_head,
        bm_expert_arg,
        cfg=cfg,
        device=dev,
        expert_batch_size=expert_batch_size,
        vocab_chunk=vocab_chunk,
        compute_full_w2_vocab=True,
        return_switch_coords=True,
    )
    bm_sec = time.perf_counter() - t_bm
    purity_census = compute_purity_census(atlas_l)
    # Free heavy [896, 3072] switch arrays & neighbor spines immediately
    atlas_l.pop("expert_switches", None)
    if not is_synthetic_smoke:
        if isinstance(spine_prev, dict):
            spine_prev.clear()
        if isinstance(spine_next, dict):
            spine_next.clear()
        gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[stage1] L{layer_idx}: Branch-Mesh done in {bm_sec:.1f}s", flush=True)

    # ---- Phase 3: Live Pure-Cut Frontier Sweep on replay_inputs/ ----
    t_sw = time.perf_counter()
    h_attn_in = replay_payload["h_attn_in"].to(device=dev, dtype=dtype)
    h_mlp_in = replay_payload["h_mlp_in"].to(device=dev, dtype=dtype)
    N_tok = int(h_attn_in.shape[0])
    assert N_tok == token_idx["total_valid_toks"], f"Token mismatch: {N_tok} != {token_idx['total_valid_toks']}"

    offsets = token_idx["offsets"]
    flat_ring = token_idx["flat_ring"]
    flat_half = token_idx["flat_half"]
    flat_is_final = token_idx["flat_is_final"]
    half_a_np = flat_half == 0
    half_b_np = flat_half == 1
    half_a_t = torch.as_tensor(half_a_np, dtype=torch.bool, device=dev)

    seqs_A = [i for i in range(token_idx["n_seqs"]) if int(token_idx["seq_halves"][i]) == 0]
    seqs_B = [i for i in range(token_idx["n_seqs"]) if int(token_idx["seq_halves"][i]) == 1]
    seqs_all = list(range(token_idx["n_seqs"]))

    sw_dev = _spine_to_device(spine_curr, dev, dtype)
    exp_loader = _make_fast_expert_loader_from_source(expert_source, layer_idx, dev, dtype)

    # 3a. Half-A-only non-padded Attention DC pre-mean + Reference Attention Output
    dc_cap_attn_A: Dict[str, torch.Tensor] = {}
    attn_ref_A = run_sequence_packed_attention(
        h_attn_in, sw_dev, layer_idx, cfg, offsets, seqs_A, use_fla=use_fla, dc_capture=dc_cap_attn_A
    )
    n_a_toks = int(dc_cap_attn_A["n_attn_tokens"])
    assert n_a_toks == int(half_a_np.sum()), f"Padding leak in Half-A attn DC: {n_a_toks} != {int(half_a_np.sum())}"
    mean_head_pre_A = (dc_cap_attn_A["head_pre_sum"] / float(n_a_toks)).cpu()

    attn_ref_B = run_sequence_packed_attention(
        h_attn_in, sw_dev, layer_idx, cfg, offsets, seqs_B, use_fla=use_fla, dc_capture=None
    )
    attn_ref_all = attn_ref_A + attn_ref_B

    # Determinism check on attention
    attn_ref_B_2 = run_sequence_packed_attention(
        h_attn_in, sw_dev, layer_idx, cfg, offsets, seqs_B, use_fla=use_fla, dc_capture=None
    )
    attn_det_diff = float((attn_ref_B - attn_ref_B_2).abs().max().item())
    assert attn_det_diff == 0.0, f"Attention determinism diff = {attn_det_diff}"

    # Direct `run_latent_moe` 0%-cut reference on full `h_mlp_in` (for exact 0.0 identity check vs batched pass)
    moe_direct_all, _ = run_latent_moe(
        h_mlp_in.unsqueeze(0), sw_dev, exp_loader, f"language_model.model.layers.{layer_idx}", cfg
    )
    moe_direct_all = moe_direct_all.squeeze(0)
    print(f"[stage1] L{layer_idx}: attn + 0%-cut direct ref done ({time.perf_counter() - t_sw:.1f}s)", flush=True)

    # 3b. Build Shielded Cloud Subspace Q_cloud_shielded & Q_ctrl
    q_res = build_layer_shielded_cloud_subspace(
        spine_curr, atlas_l, layer_idx, k_sub=min(64, max(8, cfg.hidden_size // 4)), cfg=cfg
    )
    assert q_res["prot_max_overlap"] < 1e-6, f"Q_prot overlap = {q_res['prot_max_overlap']}"
    assert q_res["ctrl_max_overlap"] < 1e-6, f"Q_ctrl overlap = {q_res['ctrl_max_overlap']}"
    Q_cloud = q_res["Q_cloud_shielded"] if q_res["k_got"] > 0 else None
    Q_ctrl = q_res["Q_ctrl"] if q_res["Q_ctrl"].shape[1] > 0 else None

    # 3c. Verify strict shielding on L4, L12 (Hub), L44, L92 (DSA)
    shield_check_plan = select_pure_cut_plan(
        atlas_l,
        {
            "expert_cut_frac": 0.50,
            "kda_head_cut_frac": 0.25,
            "shared_cut_frac": 0.25,
            "q_sub_rank": q_res["k_got"],
            "late_head_start": 62,
            "late_shared_start": 62,
            "late_q_start": 0,
        },
    )
    if layer_idx in (4, 12, 44, 92):
        assert shield_check_plan.cut_kda_heads == [], f"Shield violation: L{layer_idx} cut KDA heads!"
    if layer_idx in (4, 12, 44):
        assert shield_check_plan.cut_shared_switches == [], f"Shield violation: L{layer_idx} cut shared switches!"

    # 3d. Build MoE sweep configs (Pass 1: baseline + expert frontier + matched controls)
    moe_configs: List[Dict[str, Any]] = []
    plan_0 = select_pure_cut_plan(atlas_l, {"expert_cut_frac": 0.0})
    moe_configs.append({
        "name": "baseline_0pct",
        "arm": "baseline",
        "plan": plan_0,
        "sw_dev": sw_dev,
        "attn_out": attn_ref_all,
        "meta": {"expert_cut_frac": 0.0, "kda_head_cut_frac": 0.0, "shared_cut_frac": 0.0, "q_rank": 0, "dc_bias": False},
    })

    for frac in EXPERT_CUT_FRONTIER:
        if frac == 0.0:
            continue
        pl_pc = select_pure_cut_plan(atlas_l, {"expert_cut_frac": frac, "expert_score_mode": "deadend_cloud_leaf"})
        moe_configs.append({
            "name": f"exp_pure_cut_{int(round(frac*100)):02d}",
            "arm": "pure_cut",
            "plan": pl_pc,
            "sw_dev": sw_dev,
            "attn_out": attn_ref_all,
            "meta": {"expert_cut_frac": frac, "kda_head_cut_frac": 0.0, "shared_cut_frac": 0.0, "q_rank": 0, "dc_bias": False},
        })
        pl_mc = select_pure_cut_plan(atlas_l, {"expert_cut_frac": frac, "expert_score_mode": "matched_non_cloud"})
        moe_configs.append({
            "name": f"exp_matched_ctrl_{int(round(frac*100)):02d}",
            "arm": "matched_control",
            "plan": pl_mc,
            "sw_dev": sw_dev,
            "attn_out": attn_ref_all,
            "meta": {"expert_cut_frac": frac, "kda_head_cut_frac": 0.0, "shared_cut_frac": 0.0, "q_rank": 0, "dc_bias": False},
        })

    # Compute all unique routed-expert `y_normed_by_group` in ONE single 0..E-1 pass!
    keep_eid_sets = [tuple(c["plan"].keep_eids) for c in moe_configs]
    y_normed_by_group, dc_routed_lat_mean_A = compute_moe_route_groups_single_pass(
        h_mlp_in, sw_dev, exp_loader, layer_idx, cfg, keep_eid_sets, dc_half_a_mask=half_a_t
    )
    # Half-A mean_shared_act from untouched shared_experts (zero extra expert reads)
    moe_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
    with torch.no_grad():
        h_a = h_mlp_in[half_a_t]
        sh_g_a = F.linear(h_a, sw_dev[f"{moe_p}.shared_experts.gate_proj.weight"])
        sh_u_a = F.linear(h_a, sw_dev[f"{moe_p}.shared_experts.up_proj.weight"])
        sh_act_a = situ_and_mul(sh_g_a, sh_u_a, cfg.activation_situ_beta, cfg.activation_situ_linear_beta)
        mean_shared_act_A = (sh_act_a.float().double().sum(dim=0) / float(max(1, int(half_a_t.sum().item())))).cpu()

    dc_means_A = {
        "layer_idx": int(layer_idx),
        "n_tokens": n_a_toks,
        "mean_head_pre": mean_head_pre_A,
        "mean_shared_act": mean_shared_act_A,
        "mean_routed_lat_normed": dc_routed_lat_mean_A,
    }
    moe_outs_p1 = apply_moe_configs_from_groups(h_mlp_in, y_normed_by_group, layer_idx, cfg, moe_configs)

    # Verify exact 0%-cut 0.0 identity between batched single-pass and direct `run_latent_moe`
    b_t = torch.as_tensor(half_b_np, dtype=torch.bool, device=dev)
    zero_cut_diff = float((moe_outs_p1["baseline_0pct"][b_t] - moe_direct_all[b_t]).abs().max().item())
    assert zero_cut_diff == 0.0, f"0%-cut identity diff = {zero_cut_diff}"

    # 3e. Surgical Head / Shared / Q_cloud_shielded / Combined Cuts (with Half-A DC bias!)
    surgical_configs: List[Dict[str, Any]] = []
    attn_cache: Dict[str, torch.Tensor] = {}

    def _get_attn_for_plan(tag: str, pl: LayerCarvePlan, use_dc: bool) -> torch.Tensor:
        if not pl.cut_kda_heads:
            return attn_ref_all
        key = f"{tag}_dc{int(use_dc)}"
        if key not in attn_cache:
            biases = compute_dc_biases_for_cut(spine_curr, layer_idx, pl, dc_means_A) if use_dc else {"o_proj_dc_bias": None}
            sw_a, _ = physically_cut_kda_heads(
                spine_curr, layer_idx, pl.cut_kda_heads, dc_bias=biases["o_proj_dc_bias"], cfg=cfg
            )
            sw_a_dev = _spine_to_device(sw_a, dev, dtype)
            attn_cache[key] = run_sequence_packed_attention(
                h_attn_in, sw_a_dev, layer_idx, cfg, offsets, seqs_all, use_fla=use_fla
            )
            del sw_a_dev, sw_a, biases
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        return attn_cache[key]

    moe_only_keys = [
        f"{moe_p}.shared_experts.gate_proj.weight",
        f"{moe_p}.shared_experts.up_proj.weight",
        f"{moe_p}.shared_experts.down_proj.weight",
        f"{moe_p}.routed_expert_up_proj.weight",
    ]
    for opt_b in (f"{moe_p}.shared_experts.down_proj.bias", f"{moe_p}.routed_expert_up_proj.bias"):
        if opt_b in spine_curr:
            moe_only_keys.append(opt_b)
    moe_spine_base = {k: spine_curr[k] for k in moe_only_keys}

    def _make_moe_spine_fn(
        pl: LayerCarvePlan,
        Q_mat: Optional[torch.Tensor],
        use_dc: bool,
    ) -> Callable[[], Dict[str, torch.Tensor]]:
        def _build() -> Dict[str, torch.Tensor]:
            biases = (
                compute_dc_biases_for_cut(spine_curr, layer_idx, pl, dc_means_A, Q_cloud_shielded=Q_mat)
                if use_dc
                else {"o_proj_dc_bias": None, "shared_down_dc_bias": None, "routed_up_dc_bias": None}
            )
            cur_s = moe_spine_base
            if pl.cut_shared_switches or biases["shared_down_dc_bias"] is not None:
                cur_s, _ = physically_cut_shared_switches(
                    cur_s, layer_idx, pl.cut_shared_switches, dc_bias=biases["shared_down_dc_bias"]
                )
            if Q_mat is not None and Q_mat.numel() > 0 and Q_mat.shape[1] > 0:
                cur_s, _ = apply_shielded_cloud_projection(
                    cur_s, layer_idx, Q_mat, dc_bias=biases["routed_up_dc_bias"]
                )
            return cur_s
        return _build

    # Late KDA head slicing on L72 (L4, L12, L44, L92 cut 0 heads!)
    if (not atlas_l["is_dsa"]) and (not atlas_l["is_control_bus_hub"]) and layer_idx >= 62:
        for h_frac in (0.125, 0.25):
            for use_dc in (False, True):
                pl_h = select_pure_cut_plan(atlas_l, {"kda_head_cut_frac": h_frac, "late_head_start": 62})
                surgical_configs.append({
                    "name": f"kda_head_pure_{int(round(h_frac*1000))}_dc{int(use_dc)}",
                    "arm": "pure_cut",
                    "plan": pl_h,
                    "sw_dev": sw_dev,
                    "attn_out": _get_attn_for_plan(f"pure_{h_frac}", pl_h, use_dc),
                    "meta": {"expert_cut_frac": 0.0, "kda_head_cut_frac": h_frac, "n_heads_cut": len(pl_h.cut_kda_heads), "shared_cut_frac": 0.0, "q_rank": 0, "dc_bias": use_dc},
                })
            pl_hm = select_pure_cut_plan(atlas_l, {"kda_head_cut_frac": h_frac, "late_head_start": 62, "head_score_mode": "matched_non_cloud"})
            surgical_configs.append({
                "name": f"kda_head_matched_{int(round(h_frac*1000))}_dc1",
                "arm": "matched_control",
                "plan": pl_hm,
                "sw_dev": sw_dev,
                "attn_out": _get_attn_for_plan(f"ctrl_{h_frac}", pl_hm, True),
                "meta": {"expert_cut_frac": 0.0, "kda_head_cut_frac": h_frac, "n_heads_cut": len(pl_hm.cut_kda_heads), "shared_cut_frac": 0.0, "q_rank": 0, "dc_bias": True},
            })

    # Late shared-switch slicing on L72, L92
    if layer_idx >= 62:
        for sh_frac in (0.15, 0.25):
            for use_dc in (False, True):
                pl_s = select_pure_cut_plan(atlas_l, {"shared_cut_frac": sh_frac, "late_shared_start": 62})
                surgical_configs.append({
                    "name": f"shared_pure_{int(round(sh_frac*100))}_dc{int(use_dc)}",
                    "arm": "pure_cut",
                    "plan": pl_s,
                    "sw_fn": _make_moe_spine_fn(pl_s, None, use_dc),
                    "attn_out": attn_ref_all,
                    "meta": {"expert_cut_frac": 0.0, "kda_head_cut_frac": 0.0, "shared_cut_frac": sh_frac, "n_shared_cut": len(pl_s.cut_shared_switches), "q_rank": 0, "dc_bias": use_dc},
                })
            pl_sm = select_pure_cut_plan(atlas_l, {"shared_cut_frac": sh_frac, "late_shared_start": 62, "shared_score_mode": "matched_non_cloud"})
            surgical_configs.append({
                "name": f"shared_matched_{int(round(sh_frac*100))}_dc1",
                "arm": "matched_control",
                "plan": pl_sm,
                "sw_fn": _make_moe_spine_fn(pl_sm, None, True),
                "attn_out": attn_ref_all,
                "meta": {"expert_cut_frac": 0.0, "kda_head_cut_frac": 0.0, "shared_cut_frac": sh_frac, "n_shared_cut": len(pl_sm.cut_shared_switches), "q_rank": 0, "dc_bias": True},
            })

    # Q_cloud_shielded vs Q_ctrl (+ Half-A DC bias)
    if Q_cloud is not None:
        for use_dc in (False, True):
            surgical_configs.append({
                "name": f"q_cloud_shielded_dc{int(use_dc)}",
                "arm": "pure_cut",
                "plan": plan_0,
                "sw_fn": _make_moe_spine_fn(plan_0, Q_cloud, use_dc),
                "attn_out": attn_ref_all,
                "meta": {"expert_cut_frac": 0.0, "kda_head_cut_frac": 0.0, "shared_cut_frac": 0.0, "q_rank": int(Q_cloud.shape[1]), "dc_bias": use_dc},
            })
        if Q_ctrl is not None:
            surgical_configs.append({
                "name": "q_ctrl_dc1",
                "arm": "matched_control",
                "plan": plan_0,
                "sw_fn": _make_moe_spine_fn(plan_0, Q_ctrl, True),
                "attn_out": attn_ref_all,
                "meta": {"expert_cut_frac": 0.0, "kda_head_cut_frac": 0.0, "shared_cut_frac": 0.0, "q_rank": int(Q_ctrl.shape[1]), "dc_bias": True},
            })

    # Combined Pure-Cut vs Matched Control packages at representative expert budgets
    h_comb = 0.125 if ((not atlas_l["is_dsa"]) and (not atlas_l["is_control_bus_hub"]) and layer_idx >= 62) else 0.0
    sh_comb = 0.15 if layer_idx >= 62 else 0.0
    q_comb = Q_cloud if (Q_cloud is not None and layer_idx >= 62) else None
    q_comb_ctrl = Q_ctrl if (Q_ctrl is not None and layer_idx >= 62) else None
    for exp_f in (0.25, 0.50, 0.70):
        pl_cp = select_pure_cut_plan(
            atlas_l,
            {
                "expert_cut_frac": exp_f,
                "kda_head_cut_frac": h_comb,
                "shared_cut_frac": sh_comb,
                "q_sub_rank": int(q_comb.shape[1]) if q_comb is not None else 0,
                "late_head_start": 62,
                "late_shared_start": 62,
                "late_q_start": 62,
            },
        )
        surgical_configs.append({
            "name": f"combined_pure_{int(round(exp_f*100)):02d}",
            "arm": "pure_cut",
            "plan": pl_cp,
            "sw_fn": _make_moe_spine_fn(pl_cp, q_comb, True),
            "attn_out": _get_attn_for_plan(f"comb_p_{h_comb}", pl_cp, True),
            "meta": {
                "expert_cut_frac": exp_f, "kda_head_cut_frac": h_comb, "n_heads_cut": len(pl_cp.cut_kda_heads),
                "shared_cut_frac": sh_comb, "n_shared_cut": len(pl_cp.cut_shared_switches),
                "q_rank": int(q_comb.shape[1]) if q_comb is not None else 0, "dc_bias": True,
            },
        })
        pl_cm = select_pure_cut_plan(
            atlas_l,
            {
                "expert_cut_frac": exp_f,
                "kda_head_cut_frac": h_comb,
                "shared_cut_frac": sh_comb,
                "q_sub_rank": int(q_comb_ctrl.shape[1]) if q_comb_ctrl is not None else 0,
                "late_head_start": 62,
                "late_shared_start": 62,
                "late_q_start": 62,
                "expert_score_mode": "matched_non_cloud",
                "head_score_mode": "matched_non_cloud",
                "shared_score_mode": "matched_non_cloud",
            },
        )
        surgical_configs.append({
            "name": f"combined_matched_{int(round(exp_f*100)):02d}",
            "arm": "matched_control",
            "plan": pl_cm,
            "sw_fn": _make_moe_spine_fn(pl_cm, q_comb_ctrl, True),
            "attn_out": _get_attn_for_plan(f"comb_m_{h_comb}", pl_cm, True),
            "meta": {
                "expert_cut_frac": exp_f, "kda_head_cut_frac": h_comb, "n_heads_cut": len(pl_cm.cut_kda_heads),
                "shared_cut_frac": sh_comb, "n_shared_cut": len(pl_cm.cut_shared_switches),
                "q_rank": int(q_comb_ctrl.shape[1]) if q_comb_ctrl is not None else 0, "dc_bias": True,
            },
        })

    # Re-use `y_normed_by_group` directly with ZERO second expert pass!
    # Check if any surgical config introduced a new keep_eids set (normally 0%, 25%, 50%, 70% already computed)
    missing_keys = [tuple(c["plan"].keep_eids) for c in surgical_configs if tuple(c["plan"].keep_eids) not in y_normed_by_group]
    if missing_keys:
        y_extra, _ = compute_moe_route_groups_single_pass(
            h_mlp_in, sw_dev, exp_loader, layer_idx, cfg, missing_keys, dc_half_a_mask=None
        )
        y_normed_by_group.update(y_extra)
    moe_outs_p2 = apply_moe_configs_from_groups(h_mlp_in, y_normed_by_group, layer_idx, cfg, surgical_configs, dtype=dtype)
    y_normed_by_group.clear()
    print(f"[stage1] L{layer_idx}: MoE frontier + surgical sweep done ({time.perf_counter() - t_sw:.1f}s)", flush=True)

    all_configs = moe_configs + surgical_configs
    all_outs = {**moe_outs_p1, **moe_outs_p2}
    mlp_ref_all = all_outs["baseline_0pct"]
    tot_ref_all = attn_ref_all + mlp_ref_all

    frontier_results: List[Dict[str, Any]] = []
    for c in all_configs:
        cname = c["name"]
        attn_c = c["attn_out"]
        mlp_c = all_outs[cname]
        tot_c = attn_c + mlp_c
        frontier_results.append({
            "name": cname,
            "arm": c["arm"],
            "meta": c["meta"],
            "half_a": {
                "attn_out": compute_ring_fidelity_metrics(attn_c, attn_ref_all, half_a_np, flat_ring, flat_is_final),
                "mlp_out": compute_ring_fidelity_metrics(mlp_c, mlp_ref_all, half_a_np, flat_ring, flat_is_final),
                "attn_plus_mlp": compute_ring_fidelity_metrics(tot_c, tot_ref_all, half_a_np, flat_ring, flat_is_final),
            },
            "half_b": {
                "attn_out": compute_ring_fidelity_metrics(attn_c, attn_ref_all, half_b_np, flat_ring, flat_is_final),
                "mlp_out": compute_ring_fidelity_metrics(mlp_c, mlp_ref_all, half_b_np, flat_ring, flat_is_final),
                "attn_plus_mlp": compute_ring_fidelity_metrics(tot_c, tot_ref_all, half_b_np, flat_ring, flat_is_final),
            },
        })

    sweep_sec = time.perf_counter() - t_sw
    del all_outs, moe_outs_p1, moe_outs_p2, all_configs, moe_configs, surgical_configs
    del attn_cache, attn_ref_A, attn_ref_B, attn_ref_all, mlp_ref_all, tot_ref_all, moe_direct_all, sw_dev, exp_loader
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- M2 Deferred Checks (on L72 before releasing rolling shard) ----
    deferred_res: Optional[Dict[str, Any]] = None
    if run_deferred_checks:
        deferred_res = run_m2_deferred_checks_on_layer(
            layer_idx,
            spine_curr,
            expert_source,
            atlas_l,
            q_res,
            dc_means_A,
            h_attn_in,
            h_mlp_in,
            token_idx,
            cfg,
            dev,
            dtype,
            is_synthetic_smoke=is_synthetic_smoke,
        )

    return {
        "layer_idx": int(layer_idx),
        "atlas": atlas_l,
        "purity_census": purity_census,
        "q_cloud_stats": {
            "k_requested": q_res["k_requested"],
            "k_got": q_res["k_got"],
            "k_prot": q_res["k_prot"],
            "prot_max_overlap": q_res["prot_max_overlap"],
            "ctrl_max_overlap": q_res["ctrl_max_overlap"],
            "cloud_eval_sum": round(float(q_res["cloud_eval_sum"]), 4),
        },
        "shield_verification": {
            "cut_kda_heads_under_request": shield_check_plan.cut_kda_heads,
            "cut_shared_switches_under_request": shield_check_plan.cut_shared_switches,
            "shielded_reason": shield_check_plan.policy_notes.get("shielded_reason"),
        },
        "invariants": {
            "attn_determinism_diff": attn_det_diff,
            "zero_cut_moe_identity_diff": zero_cut_diff,
            "half_a_dc_tokens": n_a_toks,
        },
        "frontier": frontier_results,
        "deferred_m2_checks": deferred_res,
        "timing_sec": {
            "branch_mesh": round(bm_sec, 2),
            "frontier_sweep": round(sweep_sec, 2),
            "total": round(time.perf_counter() - t_start, 2),
        },
    }


def lock_stage1_gate(
    atlas_by_layer: Dict[int, Dict[str, Any]],
    purity_by_layer: Dict[int, Dict[str, Any]],
    blind_grade: Dict[str, Any],
    frontier_by_layer: Dict[int, List[Dict[str, Any]]],
    layers: Sequence[int],
) -> Dict[str, Any]:
    """Lock Stage 1 Gate & depth-adaptive Pure-Cut thresholds strictly from zero-text geometry + Half A!

    NEVER reads Half B to choose thresholds or weights!
    """
    # 1. Pure zero-text geometric cloud-leaf natural fraction per layer
    natural_cloud_fracs: Dict[str, float] = {}
    for l in layers:
        ex = atlas_by_layer[l]["experts"]
        dcl = np.asarray(ex["deadend_cloud_leaf_score"], dtype=np.float64)
        trb = np.asarray(ex["trunk_reasoning_branch_score"], dtype=np.float64)
        tf = np.asarray(ex["inside_expert_trunk_frac"], dtype=np.float64)
        # Natural dead-end cloud leaf count: dcl > 0 and dcl > trb and trunk_frac < 0.50
        nat_frac = float(((dcl > 0.0) & (dcl > trb) & (tf < 0.50)).mean())
        natural_cloud_fracs[str(l)] = round(nat_frac, 4)

    # 2. Evaluate Half-A-only fidelity across candidate expert cut fractions (ZERO Half-B leakage!)
    #    Purity-shield dual-purpose layers (frac_pure_cloud_le_030 < 0.02 -> 0.0) and apply
    #    depth-adaptive Half-A tolerances on bifurcated late layers (L62..92).
    candidate_fracs = [f for f in EXPERT_CUT_FRONTIER if f > 0.0]
    half_a_curve: Dict[str, Any] = {}
    selected_frac_per_layer: Dict[str, float] = {}
    purity_shielded_by_layer: Dict[str, bool] = {}
    for l in layers:
        fr_l = frontier_by_layer[l]
        by_name = {x["name"]: x for x in fr_l}
        frac_pure_cloud = float(purity_by_layer[l].get("frac_pure_cloud_le_030", 0.0))
        purity_shielded = frac_pure_cloud < 0.02
        purity_shielded_by_layer[str(l)] = bool(purity_shielded)
        rows = []
        best_safe_frac = 0.0
        for f in candidate_fracs:
            key_p = f"exp_pure_cut_{int(round(f*100)):02d}"
            key_c = f"exp_matched_ctrl_{int(round(f*100)):02d}"
            ep = by_name[key_p]
            ec = by_name[key_c]
            a_r1_cos_p = ep["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"]
            a_r1_cos_c = ec["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"]
            a_r4_cos_p = ep["half_a"]["attn_plus_mlp"]["all_tokens"]["ring4_encyclopedia"]["cos"]
            mlp_r1_cos_p = ep["half_a"]["mlp_out"]["all_tokens"]["r1_core_mean_cos"]
            rows.append({
                "frac": f,
                "half_a_tot_r1_cos_pure": a_r1_cos_p,
                "half_a_tot_r1_cos_ctrl": a_r1_cos_c,
                "half_a_tot_r4_cos_pure": a_r4_cos_p,
                "half_a_mlp_r1_cos_pure": mlp_r1_cos_p,
                "pure_ge_ctrl": bool(a_r1_cos_p >= a_r1_cos_c),
            })
            if not purity_shielded:
                if l >= 62:
                    # Bifurcated late layers (L62..92): attn+mlp >= 0.94, mlp_out >= 0.92, Pure >= Control
                    if a_r1_cos_p >= 0.94 and mlp_r1_cos_p >= 0.92 and a_r1_cos_p >= a_r1_cos_c:
                        best_safe_frac = f
                else:
                    # Strict early/mid fallback if ever bifurcated
                    if a_r1_cos_p >= 0.99 and mlp_r1_cos_p >= 0.98 and a_r1_cos_p >= a_r1_cos_c:
                        best_safe_frac = f
        half_a_curve[str(l)] = rows
        selected_frac_per_layer[str(l)] = 0.0 if purity_shielded else best_safe_frac

    # Depth-adaptive expert budgets (using Half A + zero-text geometry only!)
    # Separate late interior KDA layers (62 <= l < 92, spine_next is not None) from
    # the final Gated DSA lm_head boundary layer (l == 92, spine_next is None).
    min_safe_across_5 = min(selected_frac_per_layer.values()) if selected_frac_per_layer else 0.0
    early_vals = [selected_frac_per_layer[str(l)] for l in layers if l < 24]
    mid_vals = [selected_frac_per_layer[str(l)] for l in layers if 24 <= l < 62]
    late_interior_vals = [selected_frac_per_layer[str(l)] for l in layers if 62 <= l < 92]
    late_vals = [selected_frac_per_layer[str(l)] for l in layers if l >= 62]
    early_l1_23 = min(early_vals) if early_vals else 0.0
    mid_l24_61 = min(mid_vals) if mid_vals else 0.0
    late_l62_91 = min(late_interior_vals) if late_interior_vals else 0.0
    final_l92 = float(selected_frac_per_layer.get("92", 0.0))
    late_l62_92 = min(late_vals) if late_vals else 0.0
    shield_final_l92_experts = bool(final_l92 == 0.0)
    late_expert_end = 91 if shield_final_l92_experts else 92
    mean_nat_cloud = float(np.mean(list(natural_cloud_fracs.values())))

    # Check Half-A fidelity for L72 KDA heads, L72 vs L92 shared switches, and Q_cloud_shielded
    l72_by_name = {x["name"]: x for x in frontier_by_layer.get(72, [])}
    l92_by_name = {x["name"]: x for x in frontier_by_layer.get(92, [])}

    kda_head_cut_locked = 0.0
    kda_head_dc_comparison: Dict[str, Any] = {}
    for hf in (0.125, 0.25):
        tag = int(round(hf * 1000))
        nm_p1 = f"kda_head_pure_{tag}_dc1"
        nm_p0 = f"kda_head_pure_{tag}_dc0"
        nm_c1 = f"kda_head_matched_{tag}_dc1"
        if nm_p1 in l72_by_name:
            p1_cos = l72_by_name[nm_p1]["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"]
            p0_cos = l72_by_name[nm_p0]["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"] if nm_p0 in l72_by_name else None
            c1_cos = l72_by_name[nm_c1]["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"] if nm_c1 in l72_by_name else None
            kda_head_dc_comparison[str(hf)] = {
                "dc0": p0_cos,
                "dc1": p1_cos,
                "ctrl_dc1": c1_cos,
                "pure_gt_ctrl": bool(c1_cos is None or p1_cos > c1_cos),
            }
            if p1_cos >= 0.99 and (c1_cos is None or p1_cos > c1_cos):
                kda_head_cut_locked = hf

    shared_cut_l62_91 = 0.0
    shared_cut_l92 = 0.0
    saw_shared_interior = False
    shared_dc_comparison: Dict[str, Any] = {}
    for sf in (0.15, 0.25):
        tag = int(round(sf * 100))
        nm_p1 = f"shared_pure_{tag}_dc1"
        nm_p0 = f"shared_pure_{tag}_dc0"
        nm_c1 = f"shared_matched_{tag}_dc1"
        per_l_cmp: Dict[str, Any] = {}
        ok_interior = True
        saw_sf_interior = False
        ok_l92 = False
        for li, by_n in ((72, l72_by_name), (92, l92_by_name)):
            if nm_p1 in by_n:
                p1_cos = by_n[nm_p1]["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"]
                p0_cos = by_n[nm_p0]["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"] if nm_p0 in by_n else None
                c1_cos = by_n[nm_c1]["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"] if nm_c1 in by_n else None
                pure_gt_ctrl = bool(c1_cos is None or p1_cos > c1_cos)
                passed = bool(p1_cos >= 0.99 and pure_gt_ctrl)
                per_l_cmp[f"L{li}"] = {
                    "dc0": p0_cos,
                    "dc1": p1_cos,
                    "ctrl_dc1": c1_cos,
                    "pure_gt_ctrl": pure_gt_ctrl,
                }
                if li < 92:
                    saw_sf_interior = True
                    saw_shared_interior = True
                    if not passed:
                        ok_interior = False
                else:
                    ok_l92 = passed
        if per_l_cmp:
            shared_dc_comparison[str(sf)] = per_l_cmp
        if saw_sf_interior and ok_interior:
            shared_cut_l62_91 = sf
        if ok_l92:
            shared_cut_l92 = sf

    shield_final_l92_shared = bool(shared_cut_l92 == 0.0)
    shared_cut_locked = shared_cut_l62_91 if saw_shared_interior else shared_cut_l92
    late_shared_end = 91 if shield_final_l92_shared else 92

    # Check Q_cloud_shielded on Half A (early < 62 vs late >= 62, threshold >= 0.995)
    q_early_safe = True
    q_late_safe = True
    saw_q_early = False
    saw_q_late = False
    q_dc_comparison: Dict[str, Any] = {}
    for l in layers:
        by_n = {x["name"]: x for x in frontier_by_layer[l]}
        if "q_cloud_shielded_dc1" in by_n:
            r1_c = by_n["q_cloud_shielded_dc1"]["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"]
            r1_c0 = by_n["q_cloud_shielded_dc0"]["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"] if "q_cloud_shielded_dc0" in by_n else None
            ctrl_c = by_n["q_ctrl_dc1"]["half_a"]["attn_plus_mlp"]["all_tokens"]["r1_core_mean_cos"] if "q_ctrl_dc1" in by_n else None
            q_dc_comparison[str(l)] = {"dc0": r1_c0, "dc1": r1_c, "ctrl_dc1": ctrl_c}
            if l < 62:
                saw_q_early = True
                if r1_c < 0.995:
                    q_early_safe = False
            else:
                saw_q_late = True
                if r1_c < 0.995:
                    q_late_safe = False

    q_early_ok = saw_q_early and q_early_safe
    q_late_ok = saw_q_late and q_late_safe
    late_q_start_locked = 0 if (q_early_ok and q_late_ok) else 62
    q_sub_rank_locked = 64 if (q_early_ok or q_late_ok) else 0

    # Blind grading summary check
    pooled_exp_all = blind_grade["pooled"]["experts_all"]["r4_vs_r1a"]
    pooled_exp_fin = blind_grade["pooled"]["experts_fin"]["r4_vs_r1a"]
    pooled_hd_fin = blind_grade["pooled"]["heads_fin"]["r4_vs_r1a"]

    best_exp_auroc = max(
        pooled_exp_all.get("best_auroc_oriented") or 0.0,
        pooled_exp_fin.get("best_auroc_oriented") or 0.0,
    )
    best_head_auroc = pooled_hd_fin.get("best_auroc_oriented") or 0.0

    locked_stage2_policy = {
        "expert_score_mode": "deadend_cloud_leaf",
        "expert_cut_frac_default": round(float(min_safe_across_5), 4),
        "expert_cut_frac_late_default": round(float(late_l62_91), 4),
        "late_expert_start": 62,
        "late_expert_end": late_expert_end,
        "shield_final_l92_experts": shield_final_l92_experts,
        "expert_cut_frac_depth_adaptive": {
            "early_L1_23": round(float(early_l1_23), 4),
            "mid_L24_61": round(float(mid_l24_61), 4),
            "late_L62_91": round(float(late_l62_91), 4),
            "final_L92": round(float(final_l92), 4),
            "late_L62_92": round(float(late_l62_92), 4),
            "shield_final_l92": shield_final_l92_experts,
        },
        "purity_shield_min_pure_cloud_frac": 0.02,
        "purity_shielded_by_layer": purity_shielded_by_layer,
        "natural_geometric_cloud_frac_mean": round(mean_nat_cloud, 4),
        "natural_geometric_cloud_frac_by_layer": natural_cloud_fracs,
        "late_head_start": 62,
        "kda_head_cut_frac": kda_head_cut_locked,
        "allow_l12_cut": False,
        "strict_dominant_head_gate": True,
        "strict_placeholder_shield": True,
        "late_shared_start": 62,
        "late_shared_end": late_shared_end,
        "shield_final_l92_shared": shield_final_l92_shared,
        "shared_scope": "act2_late",
        "shared_cut_frac": shared_cut_locked,
        "late_q_start": late_q_start_locked,
        "q_sub_rank": q_sub_rank_locked,
        "zero_text_dc_calibration": True,
        "mxfp4_bit_exact_kept": True,
    }

    nonzero_stage2_cuts = bool(
        late_l62_91 > 0.0
        or final_l92 > 0.0
        or kda_head_cut_locked > 0.0
        or shared_cut_locked > 0.0
        or q_sub_rank_locked > 0
    )

    return {
        "threshold_selection_source": "strictly_zero_text_geometry_and_half_a_only",
        "half_b_leakage": False,
        "blind_jump_summary": {
            "stage1_router_baseline_auroc": STAGE1_ROUTER_BASELINE_AUROC,
            "stage1_head_baseline_auroc": STAGE1_HEAD_BASELINE_AUROC,
            "branch_mesh_best_expert_auroc_oriented": best_exp_auroc,
            "branch_mesh_expert_jump": round(best_exp_auroc - STAGE1_ROUTER_BASELINE_AUROC, 4),
            "branch_mesh_best_head_auroc_oriented": best_head_auroc,
            "branch_mesh_head_jump": round(best_head_auroc - STAGE1_HEAD_BASELINE_AUROC, 4),
            "auroc_beats_stage1_baseline": bool(best_exp_auroc > STAGE1_ROUTER_BASELINE_AUROC),
        },
        "half_a_fidelity_curve": half_a_curve,
        "half_a_safe_expert_cut_by_layer": selected_frac_per_layer,
        "surgical_gate_details": {
            "kda_head_dc_comparison": kda_head_dc_comparison,
            "shared_dc_comparison": shared_dc_comparison,
            "shared_cut_l62_91": shared_cut_l62_91,
            "shared_cut_l92": shared_cut_l92,
            "q_dc_comparison": q_dc_comparison,
            "q_early_ok": q_early_ok,
            "q_late_ok": q_late_ok,
        },
        "locked_stage2_policy": locked_stage2_policy,
        "nonzero_stage2_cuts_locked": nonzero_stage2_cuts,
        "gate_pass": bool(
            best_exp_auroc > STAGE1_ROUTER_BASELINE_AUROC
            and all(p["purity_raw_mean"] >= 0.5 for p in purity_by_layer.values())
            and nonzero_stage2_cuts
        ),
    }


def save_compact_5layer_atlas(
    atlas_by_layer: Dict[int, Dict[str, Any]],
    layers: Sequence[int],
    out_path: Path,
) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {"layers": np.asarray(list(layers), dtype=np.int32)}
    for l in layers:
        al = atlas_by_layer[l]
        for k, v in al["experts"].items():
            arrays[f"l{l:03d}_exp_{k}"] = np.asarray(v, dtype=np.float32)
        for k, v in al["heads"].items():
            arrays[f"l{l:03d}_head_{k}"] = np.asarray(v, dtype=np.float32)
        for k, v in al["shared_switches"].items():
            arrays[f"l{l:03d}_sh_{k}"] = np.asarray(v, dtype=np.float32)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_atlas_", suffix=".npz", dir=str(out_path.parent))
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        mb = os.path.getsize(tmp) / (1024.0 * 1024.0)
        os.replace(tmp, str(out_path))
        return round(mb, 3)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


# =============================================================================
# 6. Synthetic Local `--smoke` Mode (Zero safetensors / transformers / remote GPU needed)
# =============================================================================
def run_smoke() -> Dict[str, Any]:
    """Fast local CPU self-test verifying determinism, 0%-cut identity, non-padded Half-A DC,
    batched-vs-direct MoE equivalence, L72 physical carve/reload, and JSON schema.
    """
    set_exact_determinism()
    t0 = time.perf_counter()

    from kimi_layer_engine import _make_synthetic_layer_weights

    smoke_layers = [4, 12, 44, 72, 92]
    cfg = KimiK31Config(
        vocab_size=96,
        hidden_size=64,
        num_hidden_layers=93,
        first_k_dense_replace=1,
        intermediate_size=128,
        num_attention_heads=6,
        head_dim=16,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_experts=16,
        num_experts_per_token=4,
        num_shared_experts=2,
        moe_intermediate_size=32,
        routed_expert_hidden_size=32,
        attn_res_block_size=12,
        dsa_layers_0idx=frozenset({92}),
    )
    gen = torch.Generator().manual_seed(2026)

    embed_head = {
        "language_model.model.embed_tokens.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.1,
        "language_model.model.output_attn_res_norm.weight": torch.ones(cfg.hidden_size),
        "language_model.model.output_attn_res_proj.weight": torch.randn(1, cfg.hidden_size, generator=gen) * 0.05,
        "language_model.model.norm.weight": torch.ones(cfg.hidden_size),
        "language_model.lm_head.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.1,
    }

    # Build deterministic synthetic suite token index with varying sequence lengths (no transformers needed!)
    token_idx = build_suite_token_index(
        tokenizer_fn=lambda s: [((sum(ord(c) for c in w) + idx) % (cfg.vocab_size - 4)) + 1 for idx, w in enumerate(s.split()[:10])]
    )
    N_tok = token_idx["total_valid_toks"]
    dev = torch.device("cpu")
    dtype = torch.float32

    # 1. Verify Half-A-only non-padded DC isolation explicitly (mutating Half B => 0.0 change in Half-A DC!)
    sw_l72, ew_l72 = _make_synthetic_layer_weights(cfg, 72, gen, dtype=dtype)
    h_attn_a = torch.randn(N_tok, cfg.hidden_size, generator=gen) * 0.2
    h_attn_b_mut = h_attn_a.clone()
    half_b_mask_t = torch.as_tensor(token_idx["flat_half"] == 1, dtype=torch.bool)
    h_attn_b_mut[half_b_mask_t] = torch.randn(int(half_b_mask_t.sum()), cfg.hidden_size, generator=gen) * 50.0
    seqs_A = [i for i in range(token_idx["n_seqs"]) if int(token_idx["seq_halves"][i]) == 0]

    cap1: Dict[str, torch.Tensor] = {}
    _ = run_sequence_packed_attention(
        h_attn_a, sw_l72, 72, cfg, token_idx["offsets"], seqs_A, use_fla=False, dc_capture=cap1
    )
    cap2: Dict[str, torch.Tensor] = {}
    _ = run_sequence_packed_attention(
        h_attn_b_mut, sw_l72, 72, cfg, token_idx["offsets"], seqs_A, use_fla=False, dc_capture=cap2
    )
    half_b_isolation_diff = float((cap1["head_pre_sum"] - cap2["head_pre_sum"]).abs().max().item())
    assert half_b_isolation_diff == 0.0, f"Half-B leaked into Half-A DC: {half_b_isolation_diff}"
    assert int(cap1["n_attn_tokens"]) == int((token_idx["flat_half"] == 0).sum())

    # 2. Run full 5-layer microscope pipeline on synthetic [4, 12, 44, 72, 92]
    atlas_by_layer: Dict[int, Dict[str, Any]] = {}
    purity_by_layer: Dict[int, Dict[str, Any]] = {}
    frontier_by_layer: Dict[int, List[Dict[str, Any]]] = {}
    layer_summaries: Dict[str, Any] = {}
    telem_by_layer: Dict[int, Dict[str, Any]] = {}

    exp_w_all = np.abs(np.random.default_rng(1).normal(size=(93, 6, 2, cfg.num_experts))).astype(np.float32)
    exp_w_fin = np.abs(np.random.default_rng(2).normal(size=(93, 6, 2, cfg.num_experts))).astype(np.float32)
    head_all = np.abs(np.random.default_rng(3).normal(size=(93, 6, 2, cfg.num_attention_heads))).astype(np.float32)
    head_fin = np.abs(np.random.default_rng(4).normal(size=(93, 6, 2, cfg.num_attention_heads))).astype(np.float32)

    for l in smoke_layers:
        sp_prev, _ = _make_synthetic_layer_weights(cfg, l - 1, gen, dtype=dtype)
        sp_curr, ew_curr = (sw_l72, ew_l72) if l == 72 else _make_synthetic_layer_weights(cfg, l, gen, dtype=dtype)
        sp_next = None if l == 92 else _make_synthetic_layer_weights(cfg, l + 1, gen, dtype=dtype)[0]
        replay = {
            "h_attn_in": torch.randn(N_tok, cfg.hidden_size, generator=gen) * 0.2,
            "h_mlp_in": torch.randn(N_tok, cfg.hidden_size, generator=gen) * 0.2,
        }
        res_l = process_single_layer(
            l, sp_prev, sp_curr, sp_next, embed_head, ew_curr, replay, token_idx, cfg, dev, dtype,
            expert_batch_size=4, vocab_chunk=32, use_fla=False,
            run_deferred_checks=(l == 72), is_synthetic_smoke=True,
        )
        atlas_by_layer[l] = res_l["atlas"]
        purity_by_layer[l] = res_l["purity_census"]
        frontier_by_layer[l] = res_l["frontier"]
        telem_by_layer[l] = {
            "shared_sw_fin": np.abs(np.random.default_rng(100 + l).normal(size=(6, 2, cfg.num_shared_experts * cfg.moe_intermediate_size))).astype(np.float32)
        }
        layer_summaries[str(l)] = {k: v for k, v in res_l.items() if k != "atlas"}

        # Inject synthetic Half-A/Half-B signal aligned with deadend_cloud_leaf_score to exercise grading
        dcl = atlas_by_layer[l]["experts"]["deadend_cloud_leaf_score"]
        sig = np.exp(0.5 * dcl)
        exp_w_all[l - 1, 4, 0, :] = sig
        exp_w_all[l - 1, 4, 1, :] = sig
        exp_w_all[l - 1, 0, 0, :] = 1.0 / sig
        exp_w_all[l - 1, 0, 1, :] = 1.0 / sig

    ledger = {"exp_w_all": exp_w_all, "exp_w_fin": exp_w_fin, "head_all": head_all, "head_fin": head_fin}
    blind_grade = grade_blind_half_b(atlas_by_layer, smoke_layers, ledger, telem_by_layer)
    gate = lock_stage1_gate(atlas_by_layer, purity_by_layer, blind_grade, frontier_by_layer, smoke_layers)

    with tempfile.TemporaryDirectory() as tmpdir:
        atlas_mb = save_compact_5layer_atlas(atlas_by_layer, smoke_layers, Path(tmpdir) / "smoke_atlas.npz")
        payload = {
            "mode": "smoke",
            "layers": smoke_layers,
            "total_valid_toks": N_tok,
            "half_b_dc_isolation_diff": half_b_isolation_diff,
            "atlas_mib": atlas_mb,
            "purity_census": purity_by_layer,
            "blind_half_b_grade": blind_grade,
            "stage1_gate": gate,
            "layers_detail": layer_summaries,
        }
        json_mb = atomic_json_save(payload, Path(tmpdir) / "smoke_out.json")
        loaded = json.loads((Path(tmpdir) / "smoke_out.json").read_text(encoding="utf-8"))
        assert set(loaded["layers_detail"].keys()) == {"4", "12", "44", "72", "92"}
        assert loaded["layers_detail"]["72"]["deferred_m2_checks"]["mxfp4_bit_exact"] is True
        assert loaded["layers_detail"]["72"]["deferred_m2_checks"]["determinism_repeat_diff"] == 0.0

    for forbidden in ("scipy", "safetensors", "transformers"):
        assert forbidden not in sys.modules, f"Forbidden top-level import in --smoke: {forbidden}"

    report = {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "total_valid_toks": N_tok,
        "half_b_dc_isolation_diff": half_b_isolation_diff,
        "l72_zero_cut_diff": layer_summaries["72"]["invariants"]["zero_cut_moe_identity_diff"],
        "l72_det_diff": layer_summaries["72"]["deferred_m2_checks"]["determinism_repeat_diff"],
        "l72_reload_diff": max(
            layer_summaries["72"]["deferred_m2_checks"]["spine_reload_max_diff"],
            layer_summaries["72"]["deferred_m2_checks"]["experts_reload_max_diff"],
        ),
        "l72_phys_vs_masked_moe": layer_summaries["72"]["deferred_m2_checks"]["phys_vs_masked_moe_max_diff"],
        "gate_pass": gate["gate_pass"],
        "json_mib": json_mb,
        "atlas_mib": atlas_mb,
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


# =============================================================================
# 7. Full remote GPU Runner
# =============================================================================
def run_uva(args: argparse.Namespace) -> Dict[str, Any]:
    set_exact_determinism()
    t0 = time.perf_counter()
    from safetensors import safe_open  # lazy import

    kimi_root = Path(args.kimi_root)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    cfg = KimiK31Config()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = safe_best_dtype(dev)

    print(
        f"[stage1] dev={dev} dtype={dtype} TF32_matmul={torch.backends.cuda.matmul.allow_tf32 if dev.type=='cuda' else 'cpu'} "
        f"layers={layers} use_fla={args.use_fla}",
        flush=True,
    )

    token_idx = build_suite_token_index(meta_dir=kimi_root / "meta")
    assert token_idx["total_valid_toks"] == 6444, f"Expected 6444 tokens, got {token_idx['total_valid_toks']}"

    resume_dir = Path(args.resume_dir) if args.resume_dir else (Path(args.out_json).parent / "stage1_layer_cache")
    resume_dir.mkdir(parents=True, exist_ok=True)

    todo_layers: List[int] = []
    if not args.merge_only:
        for l in layers:
            cj = resume_dir / f"layer_{l:03d}_detail.json"
            ca = resume_dir / f"layer_{l:03d}_atlas.npz"
            if args.resume and cj.exists() and ca.exists():
                print(f"[stage1] Resume hit for L{l}", flush=True)
            else:
                todo_layers.append(l)

    if todo_layers:
        embed_head = load_tensors_file(kimi_root / "spine" / "embed_head.safetensors")
        with SubprocessShardPrefetcher(
            kimi_root,
            todo_layers,
            max_workers=args.workers,
            prefetch_ahead=args.prefetch_ahead,
        ) as pf:
            for l in todo_layers:
                print(f"[stage1] Processing L{l} (waiting for raw shard)...", flush=True)
                t_dl = time.perf_counter()
                shard_path = pf.get_shard_path(l, timeout_s=1800)
                print(f"[stage1] L{l}: shard ready in {time.perf_counter() - t_dl:.1f}s -> {shard_path}", flush=True)
                sp_prev = None
                sp_curr = None
                sp_next = None
                replay = None
                try:
                    sp_prev = load_tensors_file(kimi_root / "spine" / f"layer_{l-1:03d}_spine.safetensors")
                    sp_curr = load_tensors_file(kimi_root / "spine" / f"layer_{l:03d}_spine.safetensors")
                    sp_next = (
                        None
                        if l >= cfg.num_hidden_layers - 1
                        else load_tensors_file(kimi_root / "spine" / f"layer_{l+1:03d}_spine.safetensors")
                    )
                    replay = torch.load(
                        kimi_root / "stage2_anatomy" / "replay_inputs" / f"layer_{l:03d}_inputs.pt",
                        map_location="cpu",
                        weights_only=False,
                    )
                    with safe_open(str(shard_path), framework="pt", device="cpu") as st_h:
                        res_l = process_single_layer(
                            l,
                            sp_prev,
                            sp_curr,
                            sp_next,
                            embed_head,
                            st_h,
                            replay,
                            token_idx,
                            cfg,
                            dev,
                            dtype,
                            expert_batch_size=args.expert_batch_size,
                            vocab_chunk=args.vocab_chunk,
                            use_fla=args.use_fla,
                            run_deferred_checks=(l == 72),
                            is_synthetic_smoke=False,
                        )
                    # Save per-layer checkpoint atomically
                    atlas_l = res_l.pop("atlas")
                    save_compact_5layer_atlas({l: atlas_l}, [l], resume_dir / f"layer_{l:03d}_atlas.npz")
                    atomic_json_save(res_l, resume_dir / f"layer_{l:03d}_detail.json")
                    print(
                        f"[stage1] L{l} done in {res_l['timing_sec']['total']:.1f}s "
                        f"(BM={res_l['timing_sec']['branch_mesh']:.1f}s, sweep={res_l['timing_sec']['frontier_sweep']:.1f}s)",
                        flush=True,
                    )
                finally:
                    # Delete rolling raw shard immediately!
                    pf.release_shard(l)
                    del sp_prev, sp_curr, sp_next, replay
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
        del embed_head
        gc.collect()

    # Load all requested layer results from resume_dir
    atlas_by_layer: Dict[int, Dict[str, Any]] = {}
    purity_by_layer: Dict[int, Dict[str, Any]] = {}
    frontier_by_layer: Dict[int, List[Dict[str, Any]]] = {}
    layer_summaries: Dict[str, Any] = {}
    for l in layers:
        d_json = json.loads((resume_dir / f"layer_{l:03d}_detail.json").read_text(encoding="utf-8"))
        layer_summaries[str(l)] = d_json
        purity_by_layer[l] = d_json["purity_census"]
        frontier_by_layer[l] = d_json["frontier"]

        z = np.load(resume_dir / f"layer_{l:03d}_atlas.npz")
        ex_d = {k[len(f"l{l:03d}_exp_"):]: z[k] for k in z.files if k.startswith(f"l{l:03d}_exp_")}
        hd_d = {k[len(f"l{l:03d}_head_"):]: z[k] for k in z.files if k.startswith(f"l{l:03d}_head_")}
        sh_d = {k[len(f"l{l:03d}_sh_"):]: z[k] for k in z.files if k.startswith(f"l{l:03d}_sh_")}
        atlas_by_layer[l] = {
            "layer_idx": l,
            "is_dsa": bool(l in DSA_LAYERS_0IDX),
            "is_moe": True,
            "is_control_bus_hub": bool(l == 12),
            "experts": ex_d,
            "heads": hd_d,
            "shared_switches": sh_d,
        }

    # Save compact 5-layer atlas .npz
    atlas_mb = save_compact_5layer_atlas(atlas_by_layer, layers, Path(args.out_atlas))

    # Blind read-only grading against Half B (`stage2_4ring_ledger.npz` + `layer_telem`)
    ledger_npz = np.load(kimi_root / "stage2_anatomy" / "stage2_4ring_ledger.npz")
    ledger = {k: ledger_npz[k] for k in ledger_npz.files}
    telem_by_layer: Dict[int, Dict[str, Any]] = {}
    for l in layers:
        tp = kimi_root / "stage2_anatomy" / "layer_telem" / f"layer_{l:03d}_telem.pt"
        if tp.exists():
            telem_by_layer[l] = torch.load(tp, map_location="cpu", weights_only=False)

    blind_grade = grade_blind_half_b(atlas_by_layer, layers, ledger, telem_by_layer)
    gate = lock_stage1_gate(atlas_by_layer, purity_by_layer, blind_grade, frontier_by_layer, layers)

    final_payload = {
        "stage": "sprint2_stage1_5layer_branch_mesh_lab",
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False,
        "use_fla": bool(args.use_fla),
        "layers": layers,
        "total_valid_toks": token_idx["total_valid_toks"],
        "atlas_path": str(args.out_atlas),
        "atlas_mib": atlas_mb,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "purity_census": purity_by_layer,
        "blind_half_b_grade": blind_grade,
        "stage1_gate": gate,
        "layers_detail": layer_summaries,
    }
    atomic_json_save(final_payload, args.out_json)
    print(f"[stage1] Saved JSON -> {args.out_json} & Atlas ({atlas_mb} MiB) -> {args.out_atlas}", flush=True)
    print(json.dumps({
        "gate_pass": gate["gate_pass"],
        "blind_jump_summary": gate["blind_jump_summary"],
        "locked_stage2_policy": gate["locked_stage2_policy"],
        "l72_deferred": layer_summaries.get("72", {}).get("deferred_m2_checks"),
    }, indent=2), flush=True)
    return final_payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Sprint-2 Stage 1 5-Layer Branch-Mesh Microscope & Gate")
    ap.add_argument("--smoke", action="store_true", help="Run local synthetic CPU smoke test")
    ap.add_argument("--kimi_root", default="/tmp/gpu_scratch/kimi_k31_lab")
    ap.add_argument("--out_json", default="/tmp/gpu_scratch/kimi_k31_lab/out/sprint2_stage1_branch_mesh_lab.json")
    ap.add_argument("--out_atlas", default="/tmp/gpu_scratch/kimi_k31_lab/out/sprint2_stage1_5layer_atlas.npz")
    ap.add_argument("--resume_dir", default="", help="Optional cache directory for per-layer outputs")
    ap.add_argument("--resume", action="store_true", help="Skip already completed layers in resume_dir")
    ap.add_argument("--merge_only", action="store_true", help="Merge existing per-layer results without GPU run")
    ap.add_argument("--layers", default="4,12,44,72,92")
    ap.add_argument("--expert_batch_size", type=int, default=8)
    ap.add_argument("--vocab_chunk", type=int, default=16384)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefetch_ahead", type=int, default=1)
    ap.add_argument("--use_fla", action="store_true", help="Use Triton FLA chunk_kda (default False)")
    args = ap.parse_args()

    if args.smoke:
        run_smoke()
    else:
        run_uva(args)


if __name__ == "__main__":
    main()
