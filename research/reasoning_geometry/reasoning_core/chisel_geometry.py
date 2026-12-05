#!/usr/bin/env python3
"""Pure-Weight 3-Part Chisel Geometry (`Qwen3.5-2B` Reasoning Core Extraction).

100% pure-weight & zero-external-text: reads ONLY from the certified compiled
Unified Mesh Map (`compiled_mesh_v2`) and frozen model weights. Zero ruler access,
zero task prompts in the chisel, zero random seeds, float64 symmetric eigensolvers.

Resolves the Gate-M4C Open-Book Shared-Input Bottleneck cleanly via 3 pure-weight laws:
  1. Protected Core Head Shield: strictly locks top `open_copy`, `control_bus`, and
     `placeholder` heads before ranking `cloud_memory` heads for removal.
  2. Act-1 (Entity Recognition — KEEP) vs. Act-2 (Associative Exit — CARVE):
     uses each block's continuous pure-weight Act-2 associative-exit & door-flip
     coordinates so early entity recognition stays intact for Open-Book reading.
  3. Open-Book-Shielded Split-Route Subspace (`Q_cloud_shielded`):
     builds the exact Q-equivariant `C_diff = (Fc^T Fc - Fp^T Fp)/K` Cloud-vs-Path
     subspace, then projects it strictly orthogonal to the frozen Protected Core
     Subspace `U_protect(r)` (Path route + strong/flex decision-door span +
     protected Open-Book/Placeholder/Control-Bus head write column spaces!).
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
RG_DIR = SCRIPT_DIR.parent
for p in (str(RG_DIR), str(RG_DIR / "mesh_map")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mesh_map_api as mma  # noqa: E402


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    mu = float(np.mean(x))
    sd = float(np.std(x))
    return (x - mu) / max(sd, 1e-12)


def _midrank_norm_1d(x: np.ndarray) -> np.ndarray:
    """Deterministic tie-safe mid-rank percentiles in (0, 1)."""
    return mma._midrank_percentiles_vec(np.asarray(x, dtype=np.float64).reshape(-1))


def load_mesh_summary_for_chisel(mesh_dir: str, tier: str = "full") -> Dict[str, Any]:
    """Load all 1D head & switch coordinates cleanly from compiled_mesh_v2 (< 60 MiB RAM)."""
    manifest = mma.load_mesh_manifest(mesh_dir)
    n_rungs = int(manifest["n_rungs"])
    M = int(manifest["n_neurons_per_rung"])
    d = int(manifest["hidden_size"])
    early_end = int(manifest["early_end"])

    heads_loaded = mma.load_mesh_heads(mesh_dir, manifest=manifest)
    head_meta = heads_loaded["head_meta"]
    h_block = mma._get_tier_block_from_loaded(heads_loaded, tier)
    heads_coords = {k: mma._to_float_1d(v) for k, v in h_block.items()}

    sw_keys = (
        "act1_entity_cloud_score",
        "act2_assoc_exit_cloud_score",
        "cloud_unified_score",
        "strong_path_score",
        "flex_open_path_score",
        "path_vs_cloud_score",
        "door_cloud_vs_path_score",
        "is_dual_route_strength",
        "r1_cloud_score",
        "r2_cloud_score",
        "r1_minus_r2_cloud_score",
    )
    sw_coords: Dict[str, np.ndarray] = {k: np.empty((n_rungs, M), dtype=np.float32) for k in sw_keys}
    block_types: List[str] = []

    for r in range(n_rungs):
        shard = mma.load_mesh_rung_shard(mesh_dir, r, manifest=manifest)
        block_types.append(str(shard.get("block_type", "unknown")))
        s_block = mma._get_tier_block_from_loaded(shard, tier)
        for k in sw_keys:
            if k in s_block:
                sw_coords[k][r] = mma._to_float_1d(s_block[k])
            else:
                sw_coords[k][r] = 0.0
        del shard, s_block
    gc.collect()

    return dict(
        mesh_dir=str(mesh_dir),
        manifest=manifest,
        n_rungs=n_rungs,
        M=M,
        d=d,
        early_end=early_end,
        block_types=block_types,
        head_meta=head_meta,
        heads=heads_coords,
        switches=sw_coords,
    )


def select_protected_and_cloud_heads(
    mesh: Dict[str, Any],
    k_cloud_heads: int = 16,
    protect_open_k: int = 24,
    protect_ctrlbus_k: int = 24,
    protect_placeholder_k: int = 32,
    late_only: bool = False,
    min_rung: int = 0,
    deltanet_only: bool = False,
    score_key: str = "cloud_memory_score",
) -> Dict[str, Any]:
    """Select pure-weight Encyclopedia Memory-Bank heads while strictly shielding
    Open-Book copying pointers, Control-Bus spine heads, and Attention Placeholders."""
    head_meta = mesh["head_meta"]
    h = mesh["heads"]
    n_heads = len(head_meta)
    early_end = int(mesh["early_end"])

    def _top_set(key: str, k: int) -> set:
        if k <= 0 or key not in h:
            return set()
        arr = np.asarray(h[key], dtype=np.float64)
        idx = np.argsort(-arr, kind="mergesort")[: min(k, n_heads)]
        return {int(i) for i in idx.tolist()}

    prot_open = _top_set("open_copy_score", protect_open_k)
    prot_cb = _top_set("control_bus_score", protect_ctrlbus_k)
    prot_ph = _top_set("placeholder_score", protect_placeholder_k)
    protected_all = prot_open | prot_cb | prot_ph

    arr = np.asarray(h[score_key], dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort").tolist()

    selected: List[int] = []
    skipped_protected: List[int] = []
    eff_min_rung = max(int(min_rung), early_end if late_only else 0)

    for gid in order:
        if len(selected) >= int(k_cloud_heads):
            break
        hm = head_meta[int(gid)]
        if int(hm["rung"]) < eff_min_rung:
            continue
        if deltanet_only and str(hm["kind"]) == "full_attn":
            continue
        if int(gid) in protected_all:
            skipped_protected.append(int(gid))
            continue
        selected.append(int(gid))

    return dict(
        selected_gids=selected,
        selected_meta=[
            dict(
                gid=int(g),
                rung=int(head_meta[g]["rung"]),
                kind=str(head_meta[g]["kind"]),
                head=int(head_meta[g]["head"]),
                score=float(arr[g]),
            )
            for g in selected
        ],
        protected_open_gids=sorted(prot_open),
        protected_ctrlbus_gids=sorted(prot_cb),
        protected_placeholder_gids=sorted(prot_ph),
        protected_all_gids=sorted(protected_all),
        skipped_protected_gids=skipped_protected,
    )


def select_dominant_cloud_deltanet_heads(
    mesh: Dict[str, Any],
    k_heads: int = 16,
    strict_placeholder_shield: bool = True,
) -> Dict[str, Any]:
    """Zero-constant pure-weight dominant Encyclopedia Memory-Bank DeltaNet head selector.

    Selects ONLY DeltaNet heads (100% physically sliceable out of `Qwen3_5GatedDeltaNet`!)
    where `cloud_memory_score` strictly dominates EVERY other head population:
      `cm > max(open_copy, placeholder, control_bus, 0.0)`
      AND `enc_vs_open > 0` AND `enc_vs_reas > 0` AND `enc_vs_placeholder > 0`
    Ranked deterministically by `cm + enc_vs_open + enc_vs_reas` (zero arbitrary constants!).
    """
    head_meta = mesh["head_meta"]
    h = mesh["heads"]
    cm = np.asarray(h["cloud_memory_score"], dtype=np.float64)
    oc = np.asarray(h["open_copy_score"], dtype=np.float64)
    ph = np.asarray(h["placeholder_score"], dtype=np.float64)
    cb = np.asarray(h["control_bus_score"], dtype=np.float64)
    eo = np.asarray(h["enc_vs_open_score"], dtype=np.float64)
    er = np.asarray(h["enc_vs_reas_score"], dtype=np.float64)
    ep = np.asarray(h["enc_vs_placeholder_score"], dtype=np.float64)

    cands: List[int] = []
    for g, hm in enumerate(head_meta):
        if str(hm["kind"]) == "full_attn":
            continue
        if not (cm[g] > max(oc[g], ph[g], cb[g], 0.0) and eo[g] > 0.0 and er[g] > 0.0 and ep[g] > 0.0):
            continue
        if strict_placeholder_shield and (ph[g] > 0.5 or oc[g] > 0.5):
            continue
        cands.append(int(g))

    cands.sort(key=lambda g: (-(cm[g] + eo[g] + er[g]), g))
    chosen = cands[: max(0, int(k_heads))]
    return dict(
        selected_gids=chosen,
        n_total_dominant_pool=len(cands),
        selected_meta=[
            dict(
                gid=int(g),
                id=str(head_meta[g].get("id", f"L{int(head_meta[g]['rung']):02d}_DNh{int(head_meta[g]['head']):02d}")),
                rung=int(head_meta[g]["rung"]),
                kind=str(head_meta[g]["kind"]),
                head=int(head_meta[g]["head"]),
                cm=round(float(cm[g]), 4),
                eo=round(float(eo[g]), 4),
                er=round(float(er[g]), 4),
                oc=round(float(oc[g]), 4),
                ph=round(float(ph[g]), 4),
            )
            for g in chosen
        ],
    )


def select_pure_cloud_switches(
    mesh: Dict[str, Any],
    delete_frac: float = 0.0,
    scope: str = "act2_late",
    dual_protect_top_frac: float = 0.25,
    path_protect_top_frac: float = 0.35,
    flex_protect_top_frac: float = 0.35,
    act1_protect_weight: float = 1.0,
    score_mode: str = "act2_pure_cloud",
    rung_start: Optional[int] = None,
) -> Dict[str, Any]:
    """Select pure-weight Encyclopedia switches safe for FULL physical deletion.

    Strictly protects:
      - Top `dual_protect_top_frac` shared dual-route switches (carved by door route, NEVER deleted!)
      - Top `path_protect_top_frac` Strong Reasoning Path switches
      - Top `flex_protect_top_frac` Flexible Open-Book Path switches
      - Early Act-1 Entity-Recognition blocks when `scope == 'act2_late'` (or smoothly via `act1_protect_weight`)
    """
    n_rungs = int(mesh["n_rungs"])
    M = int(mesh["M"])
    early_end = int(mesh["early_end"])
    sw = mesh["switches"]

    mask = np.zeros((n_rungs, M), dtype=bool)
    if delete_frac <= 0.0:
        return dict(
            delete_mask=mask,
            n_deleted=0,
            total_switches=n_rungs * M,
            frac_deleted=0.0,
            deleted_per_rung=[0] * n_rungs,
        )

    # Pure-weight protection mask per rung
    protect_mask = np.zeros((n_rungs, M), dtype=bool)
    for r in range(n_rungs):
        if dual_protect_top_frac > 0.0:
            k_d = int(round(dual_protect_top_frac * M))
            if k_d > 0:
                idx = np.argsort(-sw["is_dual_route_strength"][r], kind="mergesort")[:k_d]
                protect_mask[r, idx] = True
        if path_protect_top_frac > 0.0:
            k_p = int(round(path_protect_top_frac * M))
            if k_p > 0:
                idx = np.argsort(-sw["strong_path_score"][r], kind="mergesort")[:k_p]
                protect_mask[r, idx] = True
        if flex_protect_top_frac > 0.0:
            k_f = int(round(flex_protect_top_frac * M))
            if k_f > 0:
                idx = np.argsort(-sw["flex_open_path_score"][r], kind="mergesort")[:k_f]
                protect_mask[r, idx] = True

    # Build pure-weight deletion priority score
    act2 = sw["act2_assoc_exit_cloud_score"].astype(np.float64)
    act1 = sw["act1_entity_cloud_score"].astype(np.float64)
    c_uni = sw["cloud_unified_score"].astype(np.float64)
    p_str = sw["strong_path_score"].astype(np.float64)
    p_flx = sw["flex_open_path_score"].astype(np.float64)
    p_vc = sw["path_vs_cloud_score"].astype(np.float64)

    if score_mode == "act2_pure_cloud":
        # High Act-2 associative exit + unified cloud, minus reasoning, open-book, and Act-1 entity recognition
        raw_score = (
            _zscore_1d(act2).reshape(n_rungs, M)
            + _zscore_1d(c_uni).reshape(n_rungs, M)
            - _zscore_1d(p_str).reshape(n_rungs, M)
            - _zscore_1d(p_flx).reshape(n_rungs, M)
            - float(act1_protect_weight) * _zscore_1d(act1).reshape(n_rungs, M)
        )
    elif score_mode == "cloud_minus_open_and_path":
        # Global cloud-to-core ordering for frontier cliff sweeps (protects both strong & flex open paths!)
        raw_score = (
            -_zscore_1d(p_vc).reshape(n_rungs, M)
            + 0.5 * _zscore_1d(act2).reshape(n_rungs, M)
            - 0.5 * _zscore_1d(p_flx).reshape(n_rungs, M)
            - 0.5 * float(act1_protect_weight) * _zscore_1d(act1).reshape(n_rungs, M)
        )
    elif score_mode == "inverted_strong_path":
        # Inverted control: targets Strong Reasoning Path switches instead of Cloud switches!
        raw_score = (
            _zscore_1d(p_str).reshape(n_rungs, M)
            - _zscore_1d(c_uni).reshape(n_rungs, M)
        )
        protect_mask[:] = False
    else:
        raise ValueError(f"Unknown score_mode: {score_mode}")

    # Apply scope (Act-2 late rungs vs. all rungs vs. custom rung_start)
    eff_start = int(rung_start) if rung_start is not None else (early_end if scope == "act2_late" else 0)
    eligible = np.ones((n_rungs, M), dtype=bool)
    if eff_start > 0:
        eligible[:eff_start, :] = False
    eligible &= (~protect_mask)

    n_elig = int(eligible.sum())
    if scope == "act2_late":
        # `delete_frac` is fraction of eligible-band switches (or total switches if scope == 'all_global')
        band_total = max(1, (n_rungs - eff_start) * M)
        k_target = min(n_elig, max(0, int(round(float(delete_frac) * band_total))))
    else:
        k_target = min(n_elig, max(0, int(round(float(delete_frac) * n_rungs * M))))

    if k_target > 0:
        masked_score = np.where(eligible, raw_score, -np.inf).reshape(-1)
        top_idx = np.argsort(-masked_score, kind="mergesort")[:k_target]
        flat_mask = np.zeros(n_rungs * M, dtype=bool)
        flat_mask[top_idx] = True
        mask = flat_mask.reshape(n_rungs, M)

    del_per_rung = [int(mask[r].sum()) for r in range(n_rungs)]
    return dict(
        delete_mask=mask,
        n_deleted=int(mask.sum()),
        total_switches=int(n_rungs * M),
        frac_deleted=round(float(mask.mean()), 5),
        deleted_per_rung=del_per_rung,
        eligible_count=n_elig,
        rung_start=eff_start,
    )


def _extract_head_write_space(
    text_model: nn.Module,
    head_meta: List[Dict[str, Any]],
    gids: Sequence[int],
    max_rung_inclusive: int,
) -> Optional[torch.Tensor]:
    """Collect frozen output write columns `W_O[:, h_slice]` (in float64) for all protected heads
    at rungs `<= max_rung_inclusive`. Pure frozen weights, exact Q-equivariance!"""
    if not gids:
        return None
    cols: List[torch.Tensor] = []
    for gid in gids:
        hm = head_meta[int(gid)]
        r = int(hm["rung"])
        if r > max_rung_inclusive:
            continue
        h_idx = int(hm["head"])
        blk = text_model.layers[r]
        if str(hm["kind"]) == "full_attn" and getattr(blk, "self_attn", None) is not None:
            hd = int(blk.self_attn.head_dim)
            W_o = blk.self_attn.o_proj.weight.detach().cpu().to(torch.float64)  # (d, H*hd)
            cols.append(W_o[:, h_idx * hd : (h_idx + 1) * hd])
        elif getattr(blk, "linear_attn", None) is not None:
            hv = int(blk.linear_attn.head_v_dim)
            W_o = blk.linear_attn.out_proj.weight.detach().cpu().to(torch.float64)  # (d, H*hv)
            cols.append(W_o[:, h_idx * hv : (h_idx + 1) * hv])
    if not cols:
        return None
    return torch.cat(cols, dim=1)  # (d, sum_dims)


def _orthonormal_top_span(M_mat: torch.Tensor, k_max: int, energy_frac: float = 0.90) -> torch.Tensor:
    """Return exact float64 orthonormal left singular basis of `M_mat (d, N)` up to `k_max`
    (or cumulative squared-singular-value `energy_frac`), deterministic & Q-equivariant."""
    d = int(M_mat.shape[0])
    if M_mat.numel() == 0 or k_max <= 0:
        return torch.zeros((d, 0), dtype=torch.float64)
    # Gram eigendecomposition in float64: (d, d) symmetric PSD
    G = M_mat @ M_mat.T
    G = 0.5 * (G + G.T)
    evals, evecs = torch.linalg.eigh(G)
    evals = evals.clamp_min(0.0).flip(dims=[0])
    evecs = evecs.flip(dims=[1])
    tot = float(evals.sum().item())
    if tot <= 1e-18:
        return torch.zeros((d, 0), dtype=torch.float64)
    cum = torch.cumsum(evals, dim=0) / tot
    k_en = int(torch.searchsorted(cum, torch.tensor(energy_frac, dtype=torch.float64)).item()) + 1
    k_use = min(int(k_max), k_en, d)
    # Only keep strictly positive eigenvalues
    k_pos = int((evals[:k_use] > 1e-12 * float(evals[0].item())).sum().item())
    return evecs[:, :k_pos].contiguous()


def build_openbook_shielded_cloud_subspace_for_rung(
    f_r1: torch.Tensor,
    f_r2: torch.Tensor,
    r1_minus_r2_cloud: torch.Tensor,
    dual_strength: torch.Tensor,
    rung_idx: int,
    k_sub: int = 64,
    top_dual_frac: float = 0.25,
    W_gate_protected: Optional[torch.Tensor] = None,
    W_open_heads_out: Optional[torch.Tensor] = None,
    W_up_act1_entity: Optional[torch.Tensor] = None,
    k_prot_gate: int = 128,
    k_prot_heads: int = 128,
    k_prot_act1: int = 64,
    shield_mode: str = "openbook_and_path",
    invert_to_path: bool = False,
) -> Dict[str, Any]:
    """Build exact Q-equivariant, Open-Book-Shielded Cloud-Route subspace `Q_cloud_shielded`
    (and matched orthogonal control `Q_ctrl`) for a single rung.

    Key physics:
      1. Computes exact `C_diff = (Fc^T Fc - Fp^T Fp) / K` on dual-route switches (same as Mesh Map).
      2. Builds the frozen Protected Core Subspace `Q_prot` spanning:
         - `U_path` (top Path-side eigenvectors of `C_diff`),
         - `W_gate_protected` (decision-door span of Strong + Flexible Open-Book switches),
         - `W_open_heads_out` (output write space of protected Open-Book/Placeholder/Control-Bus heads),
         - `W_up_act1_entity` (optional early entity-recognition span).
      3. Projects `C_diff` strictly into the orthogonal complement of `Q_prot`:
         `C_shielded = P_perp @ C_diff @ P_perp`, where `P_perp = I - Q_prot Q_prot^T`!
         Top positive eigenvectors of `C_shielded` are GUARANTEED 100% orthogonal to every
         protected Open-Book and Reasoning direction (`||Q_prot^T Q_cloud_shielded|| < 1e-6`),
         AND strictly Q-equivariant & route-swap symmetric!
    """
    M, d = int(f_r1.shape[0]), int(f_r1.shape[1])
    k_eff = min(int(k_sub), max(1, d // 4), max(1, M // 2))
    n_dual = min(M, max(k_eff * 2, int(round(float(top_dual_frac) * M))))

    ds_np = dual_strength.detach().cpu().float().numpy().reshape(-1)
    order = np.argsort(-ds_np, kind="mergesort")[:n_dual]
    dual_idx = torch.tensor(order, dtype=torch.long)

    r1_hat = F.normalize(f_r1.detach().cpu().float().index_select(0, dual_idx), p=2, dim=-1, eps=1e-12)
    r2_hat = F.normalize(f_r2.detach().cpu().float().index_select(0, dual_idx), p=2, dim=-1, eps=1e-12)
    r1_is_cloud = (r1_minus_r2_cloud.detach().cpu().float().index_select(0, dual_idx) >= 0.0).unsqueeze(1)

    f_cloud = torch.where(r1_is_cloud, r1_hat, r2_hat)
    f_path = torch.where(r1_is_cloud, r2_hat, r1_hat)
    w = dual_strength.detach().cpu().float().index_select(0, dual_idx).clamp_min(1e-8).sqrt().unsqueeze(1)

    Fc = (f_cloud * w).double()
    Fp = (f_path * w).double()
    inv_k = 1.0 / max(1.0, float(n_dual))
    C_diff = (Fc.T @ Fc - Fp.T @ Fp) * inv_k
    if invert_to_path:
        C_diff = -C_diff
    C_diff = 0.5 * (C_diff + C_diff.T)

    evals_raw, evecs_raw = torch.linalg.eigh(C_diff)
    U_path_raw = evecs_raw[:, : min(k_eff, d // 4)].contiguous()

    # Build Protected Core Subspace Q_prot in float64
    prot_blocks: List[torch.Tensor] = []
    if shield_mode != "none" and not invert_to_path:
        prot_blocks.append(U_path_raw)
        if W_gate_protected is not None and W_gate_protected.numel() > 0 and k_prot_gate > 0:
            # W_gate_protected has shape (N_sw, d) -> transpose to (d, N_sw)
            prot_blocks.append(_orthonormal_top_span(W_gate_protected.T.double(), k_prot_gate, energy_frac=0.85))
        if W_open_heads_out is not None and W_open_heads_out.numel() > 0 and k_prot_heads > 0:
            prot_blocks.append(_orthonormal_top_span(W_open_heads_out.double(), k_prot_heads, energy_frac=0.90))
        if W_up_act1_entity is not None and W_up_act1_entity.numel() > 0 and k_prot_act1 > 0:
            prot_blocks.append(_orthonormal_top_span(W_up_act1_entity.T.double(), k_prot_act1, energy_frac=0.80))

    if prot_blocks:
        P_cat = torch.cat(prot_blocks, dim=1)  # (d, K_raw)
        # Orthonormalize via float64 SVD keeping non-degenerate directions (capped at d // 2)
        Q_prot = _orthonormal_top_span(P_cat, k_max=min(d // 2, int(P_cat.shape[1])), energy_frac=0.9999)
        eye_d = torch.eye(d, dtype=torch.float64)
        P_perp = eye_d - Q_prot @ Q_prot.T
        C_eff = P_perp @ C_diff @ P_perp
        C_eff = 0.5 * (C_eff + C_eff.T)
    else:
        Q_prot = torch.zeros((d, 0), dtype=torch.float64)
        C_eff = C_diff

    ev_s, vec_s = torch.linalg.eigh(C_eff)
    # Keep only strictly positive Cloud eigenvalues (never carve negative/Path eigenvalues!)
    pos_mask = ev_s > 1e-10
    pos_idx = torch.nonzero(pos_mask, as_tuple=False).squeeze(-1)
    if pos_idx.numel() == 0:
        Q_cloud_d = torch.zeros((d, 0), dtype=torch.float64)
        cloud_evals = torch.zeros((0,), dtype=torch.float64)
    else:
        take = pos_idx[-min(k_eff, int(pos_idx.numel())) :].flip(dims=[0])
        Q_cloud_d = vec_s[:, take].contiguous()
        cloud_evals = ev_s[take]
        # Re-orthogonalize once against Q_prot for tight float64 guarantee
        if Q_prot.shape[1] > 0 and Q_cloud_d.shape[1] > 0:
            Q_cloud_d = Q_cloud_d - Q_prot @ (Q_prot.T @ Q_cloud_d)
            Q_cloud_d, _ = torch.linalg.qr(Q_cloud_d, mode="reduced")

    k_got = int(Q_cloud_d.shape[1])

    # Deterministic zero-seed orthogonal control basis strictly orthogonal to [Q_prot, Q_cloud]
    Q_avoid = torch.cat([Q_prot, Q_cloud_d], dim=1) if (Q_prot.shape[1] > 0 and k_got > 0) else (Q_cloud_d if k_got > 0 else Q_prot)
    if k_got > 0 and (d - int(Q_avoid.shape[1])) >= k_got:
        i_idx = torch.arange(d, dtype=torch.float64).unsqueeze(1)
        n_cand = min(d, max(k_got + 16, 2 * k_got + 16))
        j_idx = torch.arange(n_cand, dtype=torch.float64).unsqueeze(0) + 1.0 + float(int(rung_idx) * 7)
        B_det = torch.cos(math.pi * (i_idx + 0.5) * j_idx / float(d))
        if Q_avoid.shape[1] > 0:
            B_perp = B_det - Q_avoid @ (Q_avoid.T @ B_det)
        else:
            B_perp = B_det
        col_norms = B_perp.norm(dim=0)
        keep = torch.argsort(col_norms, descending=True)[:k_got]
        Q_ctrl_d, _ = torch.linalg.qr(B_perp[:, keep], mode="reduced")
        if Q_avoid.shape[1] > 0:
            Q_ctrl_d = Q_ctrl_d - Q_avoid @ (Q_avoid.T @ Q_ctrl_d)
            Q_ctrl_d, _ = torch.linalg.qr(Q_ctrl_d, mode="reduced")
        Q_ctrl = Q_ctrl_d[:, :k_got].float().contiguous()
    else:
        Q_ctrl = torch.zeros((d, 0), dtype=torch.float32)

    Q_cloud = Q_cloud_d.float().contiguous()
    prot_overlap = float((Q_prot.T @ Q_cloud_d).abs().max().item()) if (Q_prot.shape[1] > 0 and k_got > 0) else 0.0
    ctrl_overlap = float((Q_cloud_d.T @ Q_ctrl.double()).abs().max().item()) if (k_got > 0 and Q_ctrl.shape[1] > 0) else 0.0

    return dict(
        rung=int(rung_idx),
        hidden_size=d,
        k_requested=int(k_sub),
        k_got=k_got,
        k_prot=int(Q_prot.shape[1]),
        Q_cloud=Q_cloud,
        Q_ctrl=Q_ctrl,
        dual_idx=dual_idx,
        cloud_eval_sum=float(cloud_evals.sum().item()) if cloud_evals.numel() > 0 else 0.0,
        prot_max_overlap=prot_overlap,
        ctrl_max_overlap=ctrl_overlap,
    )


def build_all_rung_shielded_subspaces(
    mesh: Dict[str, Any],
    text_model: nn.Module,
    protected_head_gids: Sequence[int],
    k_sub: int = 128,
    rung_start: Optional[int] = None,
    shield_mode: str = "openbook_and_path",
    top_dual_frac: float = 0.25,
    k_prot_gate: int = 128,
    k_prot_heads: int = 128,
    k_prot_act1: int = 64,
    invert_to_path: bool = False,
) -> Dict[str, Any]:
    """Stream one compiled mesh rung shard at a time and build Open-Book-Shielded
    Cloud subspaces `Q_cloud_by_rung` + matched orthogonal controls `Q_ctrl_by_rung`."""
    mesh_dir = mesh["mesh_dir"]
    manifest = mesh["manifest"]
    n_rungs = int(mesh["n_rungs"])
    M = int(mesh["M"])
    d = int(mesh["d"])
    early_end = int(mesh["early_end"])
    sw = mesh["switches"]
    head_meta = mesh["head_meta"]

    eff_start = int(rung_start) if rung_start is not None else early_end

    Q_cloud_list: List[Optional[torch.Tensor]] = []
    Q_ctrl_list: List[Optional[torch.Tensor]] = []
    dual_idx_list: List[Optional[torch.Tensor]] = []
    rung_stats: List[Dict[str, Any]] = []

    for r in range(n_rungs):
        if k_sub <= 0 or r < eff_start:
            Q_cloud_list.append(None)
            Q_ctrl_list.append(None)
            dual_idx_list.append(None)
            rung_stats.append(dict(rung=r, active=False, k_got=0, k_prot=0, prot_max_overlap=0.0))
            continue

        shard = mma.load_mesh_rung_shard(mesh_dir, r, manifest=manifest)
        f1 = shard.get("h_facet_route1_fp16", shard.get("h_facet_route1"))
        f2 = shard.get("h_facet_route2_fp16", shard.get("h_facet_route2"))
        r1m2 = torch.from_numpy(sw["r1_minus_r2_cloud_score"][r])
        ds = torch.from_numpy(sw["is_dual_route_strength"][r])

        # Frozen protected gate rows (top 25% strong_path + top 25% flex_open_path)
        blk = text_model.layers[r]
        Wg = blk.mlp.gate_proj.weight.detach().cpu()
        Wu = blk.mlp.up_proj.weight.detach().cpu()

        k_sw_p = max(32, M // 4)
        idx_sp = np.argsort(-sw["strong_path_score"][r], kind="mergesort")[:k_sw_p]
        idx_fp = np.argsort(-sw["flex_open_path_score"][r], kind="mergesort")[:k_sw_p]
        prot_sw_idx = torch.tensor(np.unique(np.concatenate([idx_sp, idx_fp])), dtype=torch.long)
        W_gate_prot = Wg.index_select(0, prot_sw_idx)

        W_heads_out = _extract_head_write_space(text_model, head_meta, protected_head_gids, max_rung_inclusive=r)

        W_act1 = None
        if k_prot_act1 > 0:
            idx_a1 = np.argsort(-sw["act1_entity_cloud_score"][r], kind="mergesort")[: max(32, M // 8)]
            W_act1 = Wu.index_select(0, torch.tensor(idx_a1, dtype=torch.long))

        res_r = build_openbook_shielded_cloud_subspace_for_rung(
            f_r1=f1,
            f_r2=f2,
            r1_minus_r2_cloud=r1m2,
            dual_strength=ds,
            rung_idx=r,
            k_sub=k_sub,
            top_dual_frac=top_dual_frac,
            W_gate_protected=W_gate_prot,
            W_open_heads_out=W_heads_out,
            W_up_act1_entity=W_act1,
            k_prot_gate=k_prot_gate,
            k_prot_heads=k_prot_heads,
            k_prot_act1=k_prot_act1,
            shield_mode=shield_mode,
            invert_to_path=invert_to_path,
        )
        Q_cloud_list.append(res_r["Q_cloud"])
        Q_ctrl_list.append(res_r["Q_ctrl"])
        dual_idx_list.append(res_r["dual_idx"])
        rung_stats.append(
            dict(
                rung=r,
                active=True,
                k_got=res_r["k_got"],
                k_prot=res_r["k_prot"],
                prot_max_overlap=round(res_r["prot_max_overlap"], 8),
                ctrl_max_overlap=round(res_r["ctrl_max_overlap"], 8),
                cloud_eval_sum=round(res_r["cloud_eval_sum"], 6),
            )
        )
        del shard, f1, f2, Wg, Wu, W_gate_prot, W_heads_out, W_act1
    gc.collect()

    return dict(
        Q_cloud_by_rung=Q_cloud_list,
        Q_ctrl_by_rung=Q_ctrl_list,
        dual_idx_by_rung=dual_idx_list,
        rung_stats=rung_stats,
        rung_start=eff_start,
        k_sub=int(k_sub),
        shield_mode=shield_mode,
    )


def build_act2_exit_cloud_subspace_for_rung(
    text_model: nn.Module,
    mesh: Dict[str, Any],
    rung_idx: int,
    k_out: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-weight Act-2 Associative-Exit subspace `Q_cloud_out` on `down_proj` output space:
    Contrasts outgoing exit columns of top Act-2 associative-exit switches against
    Strong + Flexible Open-Book path switches, strictly Q-equivariant in float64!"""
    M = int(mesh["M"])
    d = int(mesh["d"])
    sw = mesh["switches"]
    Wd = text_model.layers[rung_idx].mlp.down_proj.weight.detach().cpu().double()  # (d, M)
    Wd_hat = F.normalize(Wd, p=2, dim=0, eps=1e-12)

    k_sw = max(64, M // 6)
    c_idx = torch.tensor(np.argsort(-sw["act2_assoc_exit_cloud_score"][rung_idx], kind="mergesort")[:k_sw], dtype=torch.long)
    p_comb = _zscore_1d(sw["strong_path_score"][rung_idx]) + _zscore_1d(sw["flex_open_path_score"][rung_idx])
    p_idx = torch.tensor(np.argsort(-p_comb, kind="mergesort")[:k_sw], dtype=torch.long)

    Wc = Wd_hat.index_select(1, c_idx)  # (d, k_sw)
    Wp = Wd_hat.index_select(1, p_idx)  # (d, k_sw)

    # Protect top Path output directions strictly!
    Q_prot_out = _orthonormal_top_span(Wp, k_max=min(d // 3, 256), energy_frac=0.85)
    eye_d = torch.eye(d, dtype=torch.float64)
    P_perp = eye_d - Q_prot_out @ Q_prot_out.T
    C_out = P_perp @ ((Wc @ Wc.T - Wp @ Wp.T) / float(k_sw)) @ P_perp
    C_out = 0.5 * (C_out + C_out.T)
    ev, vec = torch.linalg.eigh(C_out)
    pos = torch.nonzero(ev > 1e-10, as_tuple=False).squeeze(-1)
    k_got = min(int(k_out), int(pos.numel()))
    if k_got == 0:
        return torch.zeros((d, 0), dtype=torch.float32), torch.zeros((d, 0), dtype=torch.float32)
    Q_out_d = vec[:, pos[-k_got:].flip(dims=[0])].contiguous()
    Q_avoid = torch.cat([Q_prot_out, Q_out_d], dim=1)
    i_idx = torch.arange(d, dtype=torch.float64).unsqueeze(1)
    j_idx = torch.arange(min(d, 2 * k_got + 16), dtype=torch.float64).unsqueeze(0) + 1.0 + float(rung_idx * 11)
    B_det = torch.cos(math.pi * (i_idx + 0.5) * j_idx / float(d))
    B_perp = B_det - Q_avoid @ (Q_avoid.T @ B_det)
    keep = torch.argsort(B_perp.norm(dim=0), descending=True)[:k_got]
    Q_ctrl_d, _ = torch.linalg.qr(B_perp[:, keep], mode="reduced")
    Q_ctrl_d = Q_ctrl_d - Q_avoid @ (Q_avoid.T @ Q_ctrl_d)
    Q_ctrl_d, _ = torch.linalg.qr(Q_ctrl_d, mode="reduced")
    return Q_out_d.float().contiguous(), Q_ctrl_d[:, :k_got].float().contiguous()


def run_selftest() -> None:
    print("[SELFTEST] Verifying pure-weight chisel_geometry Q-equivariance, Open-Book shielding & swap symmetry...", flush=True)
    # Deterministic synthetic tensors (NO torch.manual_seed — trigonometric basis!)
    M, d = 128, 64
    idx_m = torch.arange(M, dtype=torch.float64).unsqueeze(1)
    idx_d = torch.arange(d, dtype=torch.float64).unsqueeze(0)
    f1 = torch.cos(0.13 * (idx_m + 1.0) * (idx_d + 1.0)) + 0.3 * torch.sin(0.07 * idx_m + 0.29 * idx_d)
    f2 = torch.sin(0.17 * (idx_m + 1.0) * (idx_d + 1.0)) - 0.25 * torch.cos(0.11 * idx_m - 0.19 * idx_d)
    r1m2 = torch.cos(0.31 * idx_m.squeeze(1))
    dual_s = (torch.sin(0.23 * idx_m.squeeze(1)).abs() + 0.1).float()
    # Realistic decaying row/column spectra so top-k eigenspaces are non-degenerate!
    decay_g = torch.exp(-0.18 * torch.arange(32, dtype=torch.float64)).unsqueeze(1)
    decay_h = torch.exp(-0.22 * torch.arange(16, dtype=torch.float64)).unsqueeze(0)
    Wg_prot = (decay_g * torch.cos(0.19 * (torch.arange(32, dtype=torch.float64).unsqueeze(1) + 1.0) * (idx_d + 1.0))).float()
    W_heads = (decay_h * torch.sin(0.29 * (idx_d.T + 1.0) * (torch.arange(16, dtype=torch.float64).unsqueeze(0) + 1.0))).float()

    res_a = build_openbook_shielded_cloud_subspace_for_rung(
        f1.float(), f2.float(), r1m2.float(), dual_s, rung_idx=19, k_sub=8,
        W_gate_protected=Wg_prot, W_open_heads_out=W_heads, k_prot_gate=8, k_prot_heads=8, k_prot_act1=0,
    )
    # 1) Exact determinism
    res_b = build_openbook_shielded_cloud_subspace_for_rung(
        f1.float(), f2.float(), r1m2.float(), dual_s, rung_idx=19, k_sub=8,
        W_gate_protected=Wg_prot, W_open_heads_out=W_heads, k_prot_gate=8, k_prot_heads=8, k_prot_act1=0,
    )
    det_diff = float((res_a["Q_cloud"] - res_b["Q_cloud"]).abs().max().item())
    assert det_diff == 0.0, f"Non-deterministic Q_cloud: {det_diff}"

    # 2) Exact Open-Book + Path orthogonality (< 1e-6)
    assert res_a["prot_max_overlap"] < 1e-6, f"Open-Book shield leaked: {res_a['prot_max_overlap']}"
    assert res_a["ctrl_max_overlap"] < 1e-6, f"Ctrl overlap leaked: {res_a['ctrl_max_overlap']}"

    # 3) Exact Route-Swap invariance (swapping f1 <-> f2 and negating r1m2 gives IDENTICAL subspace!)
    res_swap = build_openbook_shielded_cloud_subspace_for_rung(
        f2.float(), f1.float(), (-r1m2).float(), dual_s, rung_idx=19, k_sub=8,
        W_gate_protected=Wg_prot, W_open_heads_out=W_heads, k_prot_gate=8, k_prot_heads=8, k_prot_act1=0,
    )
    P_a = res_a["Q_cloud"].double() @ res_a["Q_cloud"].double().T
    P_sw = res_swap["Q_cloud"].double() @ res_swap["Q_cloud"].double().T
    swap_diff = float((P_a - P_sw).abs().max().item())
    assert swap_diff < 1e-6, f"Route-swap invariance failed: {swap_diff}"

    # 4) Exact Q-equivariance under orthogonal highway rotation Q (64-bit)
    # Deterministic Householder orthogonal matrix
    v = torch.cos(0.41 * (torch.arange(d, dtype=torch.float64) + 1.0))
    v = v / v.norm()
    Q_rot = torch.eye(d, dtype=torch.float64) - 2.0 * torch.outer(v, v)
    res_rot = build_openbook_shielded_cloud_subspace_for_rung(
        (f1 @ Q_rot.T).float(), (f2 @ Q_rot.T).float(), r1m2.float(), dual_s, rung_idx=19, k_sub=8,
        W_gate_protected=(Wg_prot.double() @ Q_rot.T).float(),
        W_open_heads_out=(Q_rot @ W_heads.double()).float(),
        k_prot_gate=8, k_prot_heads=8, k_prot_act1=0,
    )
    P_rot_expected = Q_rot @ P_a @ Q_rot.T
    P_rot_got = res_rot["Q_cloud"].double() @ res_rot["Q_cloud"].double().T
    q_diff = float((P_rot_expected - P_rot_got).abs().max().item())
    assert q_diff < 1e-4, f"Q-equivariance failed: {q_diff}"

    print(
        f"  [PASS] k_got={res_a['k_got']} k_prot={res_a['k_prot']} | det={det_diff:.1e} "
        f"prot_ov={res_a['prot_max_overlap']:.2e} ctrl_ov={res_a['ctrl_max_overlap']:.2e} "
        f"swap={swap_diff:.2e} Q_eq={q_diff:.2e}",
        flush=True,
    )
    print("[SELFTEST PASSED]", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
