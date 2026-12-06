#!/usr/bin/env python3
"""Pure-Cut Physical MXFP4 & Spine Carver for Kimi K3.1 Pro (`pure_cut_kimi_carver.py`).

1-to-1 port of the certified zero-text Qwen3.5-2B Pure-Cut Reasoning Core pipeline
(`chisel_geometry.py`, `physical_core_carver.py`, `run_stage2b_dc_core_carve.py`) to
Kimi K3.1 Pro's LatentMoE + KDA + Gated DSA architecture:
  - ZERO coarsening, ZERO merging, ZERO weight averaging, ZERO prompt probing.
  - ZERO scipy, ZERO safetensors/transformers at top level (lazy via `hf_range_fetcher`).
  - Bit-exact untouched MXFP4 `weight_packed` + `weight_scale` `uint8` copy for kept
    experts with contiguous `0..k_keep-1` re-indexing (`kept_expert_ids` saved in manifest).
  - Strict shielding of Layer 12 Master Control-Bus Hub, Gated DSA layers, Placeholders,
    Open-Book copy pointers, Act-1 early entity readers, and `L < 62` heads/switches.
  - Physical slicing of late (`L >= 62`) KDA Memory-Bank heads (all 14 tensors + `A_log[:H_orig]`)
    and late Act-2 shared switches, plus `Q_cloud_shielded` (`||Q_prot^T Q_cloud|| < 1e-6`)
    left-projection on `routed_expert_up_proj` (`[7168, 3584]`).
  - Zero-text steady-state DC bias calibration (`o_proj.bias`, `shared_experts.down_proj.bias`,
    `routed_expert_up_proj.bias`) accumulated in `float64` from deterministic vocab-spaced seeds.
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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hf_range_fetcher import load_tensors_file, save_tensors_atomic  # noqa: E402
from kimi_layer_engine import (  # noqa: E402
    AttnResStream,
    DSA_LAYERS_0IDX,
    KimiK31Config,
    compute_layer_dc_pre_means,
    finalize_stream_logits,
    inspect_layer_dims,
    make_dict_expert_loader,
    rms_norm,
    run_single_layer,
)


def set_exact_determinism() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    return (arr - mu) / max(sd, 1e-12)


def _atomic_json_save(obj: Any, path: Union[str, Path]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, str(p))
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


@dataclass
class LayerCarvePlan:
    layer_idx: int
    is_moe: bool
    is_dsa: bool
    is_control_bus_hub: bool
    keep_eids: List[int]
    cut_eids: List[int]
    keep_kda_heads: List[int]
    cut_kda_heads: List[int]
    keep_shared_switches: List[int]
    cut_shared_switches: List[int]
    q_subspace_rank: int = 0
    policy_notes: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
# 1. Pure-Weight Selection & Shielding Contract
# =============================================================================
def select_global_kda_heads(
    atlas_layers: Sequence[Dict[str, Any]],
    *,
    k_heads: int = 128,
    late_head_start: int = 62,
    strict_placeholder_shield: bool = True,
    allow_l12_cut: bool = False,
) -> Dict[str, Any]:
    """Select dominant Memory-Bank KDA heads globally across layers while strictly shielding
    Layer 12 Control-Bus Hub, Gated DSA layers, early layers (`< late_head_start`),
    Open-Book copy pointers, Control-Bus heads, and Placeholders.
    """
    cands: List[Tuple[float, int, int, Dict[str, Any]]] = []
    heads_per_layer: Dict[int, int] = {}

    for al in atlas_layers:
        l_idx = int(al["layer_idx"])
        is_dsa = bool(al.get("is_dsa", l_idx in DSA_LAYERS_0IDX))
        is_hub = bool(al.get("is_control_bus_hub", l_idx == 12))
        nH = int(al.get("num_heads", len(al["heads"]["cloud_memory_score"])))
        heads_per_layer[l_idx] = nH
        if is_dsa:
            continue
        if is_hub and not allow_l12_cut:
            continue
        if l_idx < int(late_head_start):
            continue

        h = al["heads"]
        cm = np.asarray(h["cloud_memory_score"], dtype=np.float64)
        oc = np.asarray(h["open_copy_score"], dtype=np.float64)
        ph = np.asarray(h["placeholder_score"], dtype=np.float64)
        cb = np.asarray(h["control_bus_score"], dtype=np.float64)
        eo = np.asarray(h["enc_vs_open_score"], dtype=np.float64)
        er = np.asarray(h["enc_vs_reas_score"], dtype=np.float64)
        ep = np.asarray(h["enc_vs_placeholder_score"], dtype=np.float64)

        for hid in range(nH):
            if not (cm[hid] > max(oc[hid], ph[hid], cb[hid], 0.0) and eo[hid] > 0.0 and er[hid] > 0.0 and ep[hid] > 0.0):
                continue
            if strict_placeholder_shield and (ph[hid] > 0.5 or oc[hid] > 0.5):
                continue
            score = float(cm[hid] + eo[hid] + er[hid])
            meta = {
                "layer_idx": l_idx,
                "head": hid,
                "cm": round(float(cm[hid]), 4),
                "eo": round(float(eo[hid]), 4),
                "er": round(float(er[hid]), 4),
                "oc": round(float(oc[hid]), 4),
                "ph": round(float(ph[hid]), 4),
                "cb": round(float(cb[hid]), 4),
            }
            cands.append((-score, l_idx, hid, meta))

    cands.sort(key=lambda x: (x[0], x[1], x[2]))
    by_layer: Dict[int, List[int]] = {}
    selected_meta: List[Dict[str, Any]] = []
    for _, l_idx, hid, meta in cands:
        if len(selected_meta) >= max(0, int(k_heads)):
            break
        cur = by_layer.get(l_idx, [])
        # Guard: always retain >= 1 KDA head per layer
        if len(cur) + 1 >= heads_per_layer[l_idx]:
            continue
        cur.append(hid)
        by_layer[l_idx] = cur
        selected_meta.append(meta)

    for l_idx in by_layer:
        by_layer[l_idx].sort()

    return {
        "n_total_dominant_pool": len(cands),
        "selected_count": len(selected_meta),
        "cut_heads_by_layer": by_layer,
        "selected_meta": selected_meta,
    }


def select_pure_cut_plan(
    atlas_layer: Dict[str, Any],
    policy_cfg: Optional[Dict[str, Any]] = None,
) -> LayerCarvePlan:
    """Build a single-layer Pure-Cut carving plan from Branch-Mesh atlas coordinates."""
    cfg = policy_cfg or {}
    l_idx = int(atlas_layer["layer_idx"])
    is_moe = bool(atlas_layer.get("is_moe", l_idx >= 1))
    is_dsa = bool(atlas_layer.get("is_dsa", l_idx in DSA_LAYERS_0IDX))
    is_hub = bool(atlas_layer.get("is_control_bus_hub", l_idx == 12))
    nH = int(atlas_layer.get("num_heads", len(atlas_layer["heads"]["cloud_memory_score"])))
    n_sh = int(atlas_layer.get("num_shared_switches", len(atlas_layer["shared_switches"]["cloud_unified_score"])))

    # ------------------------------------------------------------------
    # 1. Routed Experts (`deadend_cloud_leaf_score` vs `trunk_reasoning_branch_score`)
    # ------------------------------------------------------------------
    keep_eids: List[int] = []
    cut_eids: List[int] = []
    if is_moe:
        ex = atlas_layer["experts"]
        E = int(atlas_layer.get("num_experts", len(ex["deadend_cloud_leaf_score"])))
        if "force_cut_eids" in cfg and cfg["force_cut_eids"] is not None:
            cut_set = {int(e) for e in cfg["force_cut_eids"] if 0 <= int(e) < E}
            if len(cut_set) >= E:
                cut_set.remove(0)
            cut_eids = sorted(cut_set)
            keep_eids = [e for e in range(E) if e not in cut_set]
        else:
            exp_cut_frac = float(cfg.get("expert_cut_frac", 0.0))
            min_keep = max(1, int(cfg.get("min_keep_experts", 1)))
            k_cut = min(max(0, E - min_keep), max(0, int(round(exp_cut_frac * E))))
            if k_cut == 0:
                keep_eids = list(range(E))
                cut_eids = []
            else:
                protect_mask = np.zeros(E, dtype=bool)
                prot_trunk_frac = float(cfg.get("protect_trunk_frac", 0.0))
                if prot_trunk_frac > 0.0 and "trunk_reasoning_branch_score" in ex:
                    kp = min(E - 1, max(0, int(round(prot_trunk_frac * E))))
                    if kp > 0:
                        idx = np.argsort(-np.asarray(ex["trunk_reasoning_branch_score"], dtype=np.float64), kind="mergesort")[:kp]
                        protect_mask[idx] = True

                prot_act1_frac = float(cfg.get("protect_act1_frac", 0.0))
                if prot_act1_frac > 0.0 and "act1_input_pin_score" in ex:
                    ka = min(E - 1, max(0, int(round(prot_act1_frac * E))))
                    if ka > 0:
                        idx = np.argsort(-np.asarray(ex["act1_input_pin_score"], dtype=np.float64), kind="mergesort")[:ka]
                        protect_mask[idx] = True

                score_mode = str(cfg.get("expert_score_mode", "deadend_cloud_leaf"))
                dcl = np.asarray(ex["deadend_cloud_leaf_score"], dtype=np.float64)
                trb = np.asarray(ex.get("trunk_reasoning_branch_score", np.zeros(E)), dtype=np.float64)
                if score_mode == "deadend_cloud_leaf":
                    rank_sc = dcl
                elif score_mode == "cloud_minus_trunk":
                    rank_sc = _zscore_1d(dcl) - _zscore_1d(trb)
                elif score_mode == "matched_non_cloud":
                    # Matched control: target non-cloud / strong-trunk branches of matched budget
                    rank_sc = _zscore_1d(trb) - _zscore_1d(dcl)
                    protect_mask[:] = False
                else:
                    raise ValueError(f"Unknown expert_score_mode: {score_mode}")

                eligible = ~protect_mask
                elig_indices = np.flatnonzero(eligible)
                if elig_indices.size < k_cut:
                    # Respect min_keep while fulfilling cut count only from remaining non-protected
                    k_cut = int(elig_indices.size)
                masked_sc = np.where(eligible, rank_sc, -np.inf)
                cut_order = np.argsort(-masked_sc, kind="mergesort")[:k_cut]
                cut_set = {int(i) for i in cut_order.tolist()}
                cut_eids = sorted(cut_set)
                keep_eids = [e for e in range(E) if e not in cut_set]

    # ------------------------------------------------------------------
    # 2. KDA Memory-Bank Heads (strictly shield L12 Hub, DSA, Placeholders, Open-Book, L<62)
    # ------------------------------------------------------------------
    late_head_start = int(cfg.get("late_head_start", 62))
    allow_l12_cut = bool(cfg.get("allow_l12_cut", False))
    kda_cut_eligible = (not is_dsa) and (not (is_hub and not allow_l12_cut)) and (l_idx >= late_head_start)

    cut_kda_heads: List[int] = []
    if kda_cut_eligible:
        if "force_cut_kda_heads" in cfg and cfg["force_cut_kda_heads"] is not None:
            cand_set = {int(h) for h in cfg["force_cut_kda_heads"] if 0 <= int(h) < nH}
            if len(cand_set) >= nH:
                cand_set.remove(0)
            cut_kda_heads = sorted(cand_set)
        else:
            h_map = atlas_layer["heads"]
            kda_cut_frac = float(cfg.get("kda_head_cut_frac", 0.0))
            max_heads_layer = cfg.get("max_kda_heads_per_layer")
            if kda_cut_frac > 0.0 or (max_heads_layer is not None and int(max_heads_layer) > 0):
                cm = np.asarray(h_map["cloud_memory_score"], dtype=np.float64)
                oc = np.asarray(h_map["open_copy_score"], dtype=np.float64)
                ph = np.asarray(h_map["placeholder_score"], dtype=np.float64)
                cb = np.asarray(h_map["control_bus_score"], dtype=np.float64)
                eo = np.asarray(h_map["enc_vs_open_score"], dtype=np.float64)
                er = np.asarray(h_map["enc_vs_reas_score"], dtype=np.float64)
                ep = np.asarray(h_map["enc_vs_placeholder_score"], dtype=np.float64)

                # Top-k explicit protection sets
                prot_set = set()
                for key_n, cfg_k in (
                    ("open_copy_score", int(cfg.get("protect_open_k", 0))),
                    ("control_bus_score", int(cfg.get("protect_ctrlbus_k", 0))),
                    ("placeholder_score", int(cfg.get("protect_placeholder_k", 0))),
                ):
                    if cfg_k > 0 and key_n in h_map:
                        top_i = np.argsort(-np.asarray(h_map[key_n], dtype=np.float64), kind="mergesort")[: min(cfg_k, nH)]
                        prot_set.update(int(x) for x in top_i.tolist())

                strict_dom = bool(cfg.get("strict_dominant_head_gate", True))
                strict_ph = bool(cfg.get("strict_placeholder_shield", True))
                head_score_mode = str(cfg.get("head_score_mode", "dominant_cloud"))

                cands_h: List[Tuple[float, int]] = []
                for hid in range(nH):
                    if head_score_mode == "matched_non_cloud":
                        # Matched control: non-cloud heads
                        cands_h.append((float(cm[hid] - max(oc[hid], cb[hid])), hid))
                        continue
                    if hid in prot_set:
                        continue
                    if strict_dom:
                        if not (cm[hid] > max(oc[hid], ph[hid], cb[hid], 0.0) and eo[hid] > 0.0 and er[hid] > 0.0 and ep[hid] > 0.0):
                            continue
                    if strict_ph and (ph[hid] > 0.5 or oc[hid] > 0.5):
                        continue
                    cands_h.append((-(cm[hid] + eo[hid] + er[hid]), hid))

                cands_h.sort(key=lambda x: (x[0], x[1]))
                k_target = int(round(kda_cut_frac * nH)) if kda_cut_frac > 0.0 else nH
                if max_heads_layer is not None:
                    k_target = min(k_target, int(max_heads_layer))
                k_target = min(max(0, nH - 1), max(0, k_target), len(cands_h))
                cut_kda_heads = sorted([hid for _, hid in cands_h[:k_target]])

    cut_h_set = set(cut_kda_heads)
    keep_kda_heads = [h for h in range(nH) if h not in cut_h_set]

    # ------------------------------------------------------------------
    # 3. Late Shared-Expert Switches (Act-2 output-word-pinned only, L >= 62)
    # ------------------------------------------------------------------
    late_shared_start = int(cfg.get("late_shared_start", 62))
    shared_scope = str(cfg.get("shared_scope", "act2_late"))
    shared_cut_frac = float(cfg.get("shared_cut_frac", 0.0))
    shared_eligible = is_moe and (shared_scope != "act2_late" or l_idx >= late_shared_start)

    cut_shared_switches: List[int] = []
    if shared_eligible and ("force_cut_shared_switches" in cfg and cfg["force_cut_shared_switches"] is not None):
        sw_set = {int(s) for s in cfg["force_cut_shared_switches"] if 0 <= int(s) < n_sh}
        if len(sw_set) >= n_sh:
            sw_set.remove(0)
        cut_shared_switches = sorted(sw_set)
    elif shared_eligible and shared_cut_frac > 0.0:
        sw = atlas_layer["shared_switches"]
        dual_prot = float(cfg.get("dual_protect_top_frac", 0.25))
        path_prot = float(cfg.get("path_protect_top_frac", 0.35))
        flex_prot = float(cfg.get("flex_protect_top_frac", 0.35))
        act1_w = float(cfg.get("act1_protect_weight", 1.0))

        prot_sw = np.zeros(n_sh, dtype=bool)
        if dual_prot > 0.0 and "is_dual_route_strength" in sw:
            kd = int(round(dual_prot * n_sh))
            if kd > 0:
                prot_sw[np.argsort(-np.asarray(sw["is_dual_route_strength"], dtype=np.float64), kind="mergesort")[:kd]] = True
        if path_prot > 0.0 and "strong_path_score" in sw:
            kp = int(round(path_prot * n_sh))
            if kp > 0:
                prot_sw[np.argsort(-np.asarray(sw["strong_path_score"], dtype=np.float64), kind="mergesort")[:kp]] = True
        if flex_prot > 0.0 and "flex_open_path_score" in sw:
            kf = int(round(flex_prot * n_sh))
            if kf > 0:
                prot_sw[np.argsort(-np.asarray(sw["flex_open_path_score"], dtype=np.float64), kind="mergesort")[:kf]] = True

        act2 = np.asarray(sw["act2_assoc_exit_cloud_score"], dtype=np.float64)
        act1 = np.asarray(sw["act1_entity_cloud_score"], dtype=np.float64)
        c_uni = np.asarray(sw["cloud_unified_score"], dtype=np.float64)
        p_str = np.asarray(sw["strong_path_score"], dtype=np.float64)
        p_flx = np.asarray(sw["flex_open_path_score"], dtype=np.float64)

        sw_mode = str(cfg.get("shared_score_mode", "act2_pure_cloud"))
        if sw_mode == "act2_pure_cloud":
            raw_sw = _zscore_1d(act2) + _zscore_1d(c_uni) - _zscore_1d(p_str) - _zscore_1d(p_flx) - act1_w * _zscore_1d(act1)
        elif sw_mode == "matched_non_cloud":
            raw_sw = _zscore_1d(p_str) - _zscore_1d(c_uni)
            prot_sw[:] = False
        else:
            raise ValueError(f"Unknown shared_score_mode: {sw_mode}")

        eligible_sw = ~prot_sw
        k_sw_cut = min(max(0, n_sh - 1), int(eligible_sw.sum()), max(0, int(round(shared_cut_frac * n_sh))))
        if k_sw_cut > 0:
            masked_sw = np.where(eligible_sw, raw_sw, -np.inf)
            top_sw = np.argsort(-masked_sw, kind="mergesort")[:k_sw_cut]
            cut_shared_switches = sorted(int(i) for i in top_sw.tolist())

    cut_sw_set = set(cut_shared_switches)
    keep_shared_switches = [s for s in range(n_sh) if s not in cut_sw_set]

    q_sub_rank = 0
    if is_moe and l_idx >= int(cfg.get("late_q_start", 0)):
        q_sub_rank = max(0, int(cfg.get("q_sub_rank", 0)))

    return LayerCarvePlan(
        layer_idx=l_idx,
        is_moe=is_moe,
        is_dsa=is_dsa,
        is_control_bus_hub=is_hub,
        keep_eids=keep_eids,
        cut_eids=cut_eids,
        keep_kda_heads=keep_kda_heads,
        cut_kda_heads=cut_kda_heads,
        keep_shared_switches=keep_shared_switches,
        cut_shared_switches=cut_shared_switches,
        q_subspace_rank=q_sub_rank,
        policy_notes={
            "kda_cut_eligible": kda_cut_eligible,
            "shared_eligible": shared_eligible,
            "shielded_reason": (
                "dense_l0" if not is_moe else (
                    "dsa" if is_dsa else (
                        "control_bus_hub" if (is_hub and not allow_l12_cut) else (
                            "early_layer" if l_idx < late_head_start else "eligible"
                        )
                    )
                )
            ),
        },
    )


# =============================================================================
# 2. Physical Tensor Slicing & Bit-Exact MXFP4 Copy
# =============================================================================
def _get_expert_tensor(expert_source: Any, key: str) -> torch.Tensor:
    if isinstance(expert_source, dict):
        return expert_source[key]
    if hasattr(expert_source, "get_tensor"):
        return expert_source.get_tensor(key)
    raise TypeError(f"Unsupported expert_source type: {type(expert_source)}")


def physically_cut_cloud_branches(
    spine_weights: Dict[str, torch.Tensor],
    expert_source: Any,
    layer_idx: int,
    keep_eids: Sequence[int],
    cut_eids: Sequence[int],
    *,
    cfg: Optional[KimiK31Config] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Bit-exact untouched MXFP4 `weight_packed` + `weight_scale` `uint8` copy for kept experts,
    contiguous `0..k_keep-1` re-indexing, and matching `gate.weight` / `e_score_correction_bias` slicing.
    """
    cfg = cfg or KimiK31Config()
    new_spine = {k: v.detach().cpu().contiguous().clone() for k, v in spine_weights.items()}
    moe_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
    gate_k = f"{moe_p}.gate.weight"
    bias_k = f"{moe_p}.gate.e_score_correction_bias"
    E_orig = int(new_spine[gate_k].shape[0])

    keep_sorted = sorted(int(e) for e in keep_eids)
    if not keep_sorted:
        keep_sorted = [0]
    k_keep = len(keep_sorted)
    cut_sorted = sorted(int(e) for e in cut_eids)

    if k_keep < E_orig or keep_sorted != list(range(E_orig)):
        idx_t = torch.tensor(keep_sorted, dtype=torch.long)
        new_spine[gate_k] = new_spine[gate_k].index_select(0, idx_t).contiguous().clone()
        if bias_k in new_spine:
            new_spine[bias_k] = new_spine[bias_k].index_select(0, idx_t).contiguous().clone()

    exp_p = f"{moe_p}.experts"
    new_experts: Dict[str, torch.Tensor] = {}
    for new_eid, orig_eid in enumerate(keep_sorted):
        if callable(expert_source) and not isinstance(expert_source, dict):
            raw_e = expert_source(orig_eid)
            for proj in ("w1", "w2", "w3"):
                for suf in ("weight_packed", "weight_scale"):
                    t = raw_e[f"{proj}.{suf}"] if f"{proj}.{suf}" in raw_e else raw_e[f"{exp_p}.{orig_eid}.{proj}.{suf}"]
                    assert t.dtype == torch.uint8, f"Expected uint8 MXFP4 tensor, got {t.dtype}"
                    new_experts[f"{exp_p}.{new_eid}.{proj}.{suf}"] = t.detach().cpu().contiguous().clone()
        else:
            for proj in ("w1", "w2", "w3"):
                for suf in ("weight_packed", "weight_scale"):
                    t = _get_expert_tensor(expert_source, f"{exp_p}.{orig_eid}.{proj}.{suf}")
                    assert t.dtype == torch.uint8, f"Expected uint8 MXFP4 tensor, got {t.dtype}"
                    new_experts[f"{exp_p}.{new_eid}.{proj}.{suf}"] = t.detach().cpu().contiguous().clone()

    meta = {
        "layer_idx": int(layer_idx),
        "num_experts_orig": E_orig,
        "num_experts_kept": k_keep,
        "num_experts_cut": len(cut_sorted),
        "kept_expert_ids": keep_sorted,
        "cut_expert_ids": cut_sorted,
        "effective_top_k": min(int(cfg.num_experts_per_token), k_keep),
        "mxfp4_bit_exact_copy": True,
    }
    return new_spine, new_experts, meta


def physically_cut_kda_heads(
    spine_weights: Dict[str, torch.Tensor],
    layer_idx: int,
    cut_heads: Sequence[int],
    dc_bias: Optional[torch.Tensor] = None,
    *,
    cfg: Optional[KimiK31Config] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Physically slice dominant KDA Memory-Bank heads across all 14 KDA tensors + `A_log[:H_orig]`,
    leaving DSA layers completely untouched, and optionally folding `o_proj.bias` DC compensation.
    """
    cfg = cfg or KimiK31Config()
    new_spine = {k: v.detach().cpu().contiguous().clone() for k, v in spine_weights.items()}
    p = f"language_model.model.layers.{layer_idx}"
    sa = f"{p}.self_attn"

    if cfg.is_dsa_layer(layer_idx) or f"{sa}.q_a_proj.weight" in new_spine:
        raise ValueError(f"Layer {layer_idx} is Gated DSA — KDA head slicing is forbidden on DSA layers")

    D = int(new_spine[f"{sa}.o_norm.weight"].shape[0])
    H_orig = int(new_spine[f"{sa}.b_proj.weight"].shape[0])
    cut_set = {int(h) for h in cut_heads if 0 <= int(h) < H_orig}

    if not cut_set and dc_bias is None:
        return new_spine, {
            "layer_idx": int(layer_idx),
            "H_orig": H_orig,
            "H_kept": H_orig,
            "heads_cut": 0,
            "kept_heads": list(range(H_orig)),
            "cut_heads": [],
            "has_o_proj_bias": f"{sa}.o_proj.bias" in new_spine,
            "physically_sliced": False,
        }

    keep_heads = [h for h in range(H_orig) if h not in cut_set]
    if not keep_heads:
        keep_heads = [0]
    H_new = len(keep_heads)

    if H_new < H_orig:
        ch_list: List[int] = []
        for h in keep_heads:
            ch_list.extend(range(h * D, (h + 1) * D))
        ch_idx = torch.tensor(ch_list, dtype=torch.long)
        h_idx = torch.tensor(keep_heads, dtype=torch.long)

        for kname in (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "g_proj.weight",
            "q_conv1d.weight",
            "k_conv1d.weight",
            "v_conv1d.weight",
            "f_b_proj.weight",
            "dt_bias",
        ):
            fk = f"{sa}.{kname}"
            new_spine[fk] = new_spine[fk].index_select(0, ch_idx).contiguous().clone()

        new_spine[f"{sa}.b_proj.weight"] = new_spine[f"{sa}.b_proj.weight"].index_select(0, h_idx).contiguous().clone()
        # Kimi checkpoint quirk: A_log has shape [128] > H_orig=96; slice [:H_orig] before indexing!
        new_spine[f"{sa}.A_log"] = (
            new_spine[f"{sa}.A_log"].reshape(-1)[:H_orig].index_select(0, h_idx).contiguous().clone()
        )
        new_spine[f"{sa}.o_proj.weight"] = new_spine[f"{sa}.o_proj.weight"].index_select(1, ch_idx).contiguous().clone()

    o_b_key = f"{sa}.o_proj.bias"
    if dc_bias is not None or o_b_key in new_spine:
        d_hidden = int(new_spine[f"{sa}.o_proj.weight"].shape[0])
        b_val = torch.zeros(d_hidden, dtype=torch.float32)
        if o_b_key in new_spine:
            b_val.add_(new_spine[o_b_key].detach().cpu().float())
        if dc_bias is not None:
            b_val.add_(dc_bias.detach().cpu().float())
        new_spine[o_b_key] = b_val.contiguous().clone()

    return new_spine, {
        "layer_idx": int(layer_idx),
        "H_orig": H_orig,
        "H_kept": H_new,
        "heads_cut": H_orig - H_new,
        "kept_heads": keep_heads,
        "cut_heads": sorted(cut_set),
        "has_o_proj_bias": o_b_key in new_spine,
        "physically_sliced": (H_new < H_orig),
    }


def physically_cut_shared_switches(
    spine_weights: Dict[str, torch.Tensor],
    layer_idx: int,
    cut_switches: Sequence[int],
    dc_bias: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Physically slice Act-2 output-word-pinned switches out of `shared_experts.{gate,up,down}_proj`."""
    new_spine = {k: v.detach().cpu().contiguous().clone() for k, v in spine_weights.items()}
    moe_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe.shared_experts"
    g_k = f"{moe_p}.gate_proj.weight"
    u_k = f"{moe_p}.up_proj.weight"
    d_k = f"{moe_p}.down_proj.weight"
    b_k = f"{moe_p}.down_proj.bias"

    M_orig = int(new_spine[g_k].shape[0])
    cut_set = {int(s) for s in cut_switches if 0 <= int(s) < M_orig}
    if not cut_set and dc_bias is None:
        return new_spine, {
            "layer_idx": int(layer_idx),
            "M_orig": M_orig,
            "M_kept": M_orig,
            "switches_cut": 0,
            "has_down_bias": b_k in new_spine,
        }

    keep_sw = [s for s in range(M_orig) if s not in cut_set]
    if not keep_sw:
        keep_sw = [0]
    M_new = len(keep_sw)

    if M_new < M_orig:
        keep_idx = torch.tensor(keep_sw, dtype=torch.long)
        new_spine[g_k] = new_spine[g_k].index_select(0, keep_idx).contiguous().clone()
        new_spine[u_k] = new_spine[u_k].index_select(0, keep_idx).contiguous().clone()
        new_spine[d_k] = new_spine[d_k].index_select(1, keep_idx).contiguous().clone()

    if dc_bias is not None or b_k in new_spine:
        d_hidden = int(new_spine[d_k].shape[0])
        b_val = torch.zeros(d_hidden, dtype=torch.float32)
        if b_k in new_spine:
            b_val.add_(new_spine[b_k].detach().cpu().float())
        if dc_bias is not None:
            b_val.add_(dc_bias.detach().cpu().float())
        new_spine[b_k] = b_val.contiguous().clone()

    return new_spine, {
        "layer_idx": int(layer_idx),
        "M_orig": M_orig,
        "M_kept": M_new,
        "switches_cut": M_orig - M_new,
        "kept_switches": keep_sw,
        "cut_switches": sorted(cut_set),
        "has_down_bias": b_k in new_spine,
    }


# =============================================================================
# 3. Open-Book-Shielded Cloud Subspace (`Q_cloud_shielded`) & `routed_expert_up_proj`
# =============================================================================
def _orthonormal_top_span(M_mat: torch.Tensor, k_max: int, energy_frac: float = 0.90) -> torch.Tensor:
    """Exact float64 orthonormal left singular basis of `M_mat (d, N)` up to `k_max`."""
    d = int(M_mat.shape[0])
    if M_mat.numel() == 0 or k_max <= 0:
        return torch.zeros((d, 0), dtype=torch.float64)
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
    k_pos = int((evals[:k_use] > 1e-12 * float(evals[0].item())).sum().item())
    return evecs[:, :k_pos].contiguous()


def build_shielded_cloud_subspace(
    Fc: torch.Tensor,
    Fp: torch.Tensor,
    *,
    W_gate_protected: Optional[torch.Tensor] = None,
    W_open_heads_out: Optional[torch.Tensor] = None,
    W_up_act1_entity: Optional[torch.Tensor] = None,
    k_sub: int = 64,
    layer_idx: int = 0,
    k_prot_gate: int = 128,
    k_prot_heads: int = 128,
    k_prot_act1: int = 64,
    shield_mode: str = "openbook_and_path",
    invert_to_path: bool = False,
) -> Dict[str, Any]:
    """Exact float64 port of `chisel_geometry.build_openbook_shielded_cloud_subspace_for_rung`.

    `Fc` (`[N_c, d]`) and `Fp` (`[N_p, d]`) are Cloud-side and Path-side highway directions.
    Builds `C_diff = (Fc^T Fc / N_c) - (Fp^T Fp / N_p)`, projects strictly orthogonal to
    `Q_prot` (`||Q_prot^T Q_cloud_shielded|| < 1e-6`), and constructs a deterministic zero-seed
    matched orthogonal control `Q_ctrl` (`||[Q_prot, Q_cloud_shielded]^T Q_ctrl|| < 1e-6`).
    """
    Fc_d = F.normalize(Fc.detach().cpu().double(), p=2, dim=-1, eps=1e-12)
    Fp_d = F.normalize(Fp.detach().cpu().double(), p=2, dim=-1, eps=1e-12)
    d = int(Fc_d.shape[1])
    k_eff = min(int(k_sub), max(1, d // 4))

    inv_c = 1.0 / max(1.0, float(Fc_d.shape[0]))
    inv_p = 1.0 / max(1.0, float(Fp_d.shape[0]))
    C_diff = (Fc_d.T @ Fc_d) * inv_c - (Fp_d.T @ Fp_d) * inv_p
    if invert_to_path:
        C_diff = -C_diff
    C_diff = 0.5 * (C_diff + C_diff.T)

    _, evecs_raw = torch.linalg.eigh(C_diff)
    U_path_raw = evecs_raw[:, : min(k_eff, max(1, d // 4))].contiguous()

    prot_blocks: List[torch.Tensor] = []
    if shield_mode != "none" and not invert_to_path:
        prot_blocks.append(U_path_raw)
        if W_gate_protected is not None and W_gate_protected.numel() > 0 and k_prot_gate > 0:
            prot_blocks.append(_orthonormal_top_span(W_gate_protected.detach().cpu().T.double(), k_prot_gate, energy_frac=0.85))
        if W_open_heads_out is not None and W_open_heads_out.numel() > 0 and k_prot_heads > 0:
            prot_blocks.append(_orthonormal_top_span(W_open_heads_out.detach().cpu().double(), k_prot_heads, energy_frac=0.90))
        if W_up_act1_entity is not None and W_up_act1_entity.numel() > 0 and k_prot_act1 > 0:
            prot_blocks.append(_orthonormal_top_span(W_up_act1_entity.detach().cpu().T.double(), k_prot_act1, energy_frac=0.80))

    if prot_blocks:
        P_cat = torch.cat(prot_blocks, dim=1)
        Q_prot = _orthonormal_top_span(P_cat, k_max=min(d // 2, int(P_cat.shape[1])), energy_frac=0.9999)
        P_perp = torch.eye(d, dtype=torch.float64) - Q_prot @ Q_prot.T
        C_eff = P_perp @ C_diff @ P_perp
        C_eff = 0.5 * (C_eff + C_eff.T)
    else:
        Q_prot = torch.zeros((d, 0), dtype=torch.float64)
        C_eff = C_diff

    ev_s, vec_s = torch.linalg.eigh(C_eff)
    pos_idx = torch.nonzero(ev_s > 1e-10, as_tuple=False).squeeze(-1)
    if pos_idx.numel() == 0:
        Q_cloud_d = torch.zeros((d, 0), dtype=torch.float64)
        cloud_evals = torch.zeros((0,), dtype=torch.float64)
    else:
        take = pos_idx[-min(k_eff, int(pos_idx.numel())) :].flip(dims=[0])
        Q_cloud_d = vec_s[:, take].contiguous()
        cloud_evals = ev_s[take]
        if Q_prot.shape[1] > 0 and Q_cloud_d.shape[1] > 0:
            Q_cloud_d = Q_cloud_d - Q_prot @ (Q_prot.T @ Q_cloud_d)
            Q_cloud_d, _ = torch.linalg.qr(Q_cloud_d, mode="reduced")

    k_got = int(Q_cloud_d.shape[1])

    Q_avoid = (
        torch.cat([Q_prot, Q_cloud_d], dim=1)
        if (Q_prot.shape[1] > 0 and k_got > 0)
        else (Q_cloud_d if k_got > 0 else Q_prot)
    )
    if k_got > 0 and (d - int(Q_avoid.shape[1])) >= k_got:
        i_idx = torch.arange(d, dtype=torch.float64).unsqueeze(1)
        n_cand = min(d, max(k_got + 16, 2 * k_got + 16))
        j_idx = torch.arange(n_cand, dtype=torch.float64).unsqueeze(0) + 1.0 + float(int(layer_idx) * 7)
        B_det = torch.cos(math.pi * (i_idx + 0.5) * j_idx / float(d))
        B_perp = (B_det - Q_avoid @ (Q_avoid.T @ B_det)) if Q_avoid.shape[1] > 0 else B_det
        keep = torch.argsort(B_perp.norm(dim=0), descending=True)[:k_got]
        Q_ctrl_d, _ = torch.linalg.qr(B_perp[:, keep], mode="reduced")
        if Q_avoid.shape[1] > 0:
            Q_ctrl_d = Q_ctrl_d - Q_avoid @ (Q_avoid.T @ Q_ctrl_d)
            Q_ctrl_d, _ = torch.linalg.qr(Q_ctrl_d, mode="reduced")
        Q_ctrl = Q_ctrl_d[:, :k_got].float().contiguous()
    else:
        Q_ctrl = torch.zeros((d, 0), dtype=torch.float32)

    Q_cloud = Q_cloud_d.float().contiguous()
    prot_overlap = float((Q_prot.T @ Q_cloud_d).abs().max().item()) if (Q_prot.shape[1] > 0 and k_got > 0) else 0.0
    ctrl_overlap = (
        float((Q_avoid.T @ Q_ctrl.double()).abs().max().item())
        if (Q_avoid.shape[1] > 0 and Q_ctrl.shape[1] > 0)
        else 0.0
    )

    return {
        "layer_idx": int(layer_idx),
        "hidden_size": d,
        "k_requested": int(k_sub),
        "k_got": k_got,
        "k_prot": int(Q_prot.shape[1]),
        "Q_prot": Q_prot.float().contiguous(),
        "Q_cloud_shielded": Q_cloud,
        "Q_ctrl": Q_ctrl,
        "cloud_eval_sum": float(cloud_evals.sum().item()) if cloud_evals.numel() > 0 else 0.0,
        "prot_max_overlap": prot_overlap,
        "ctrl_max_overlap": ctrl_overlap,
    }


def build_layer_shielded_cloud_subspace(
    spine_weights: Dict[str, torch.Tensor],
    atlas_layer: Dict[str, Any],
    layer_idx: int,
    *,
    k_sub: int = 64,
    extra_protected_head_cols: Optional[torch.Tensor] = None,
    cfg: Optional[KimiK31Config] = None,
) -> Dict[str, Any]:
    """Convenience builder constructing `Fc, Fp, W_gate_protected, W_open_heads_out, W_up_act1_entity`
    directly from a Kimi MoE layer's `spine_weights` and `atlas_layer`.
    """
    cfg = cfg or KimiK31Config()
    moe_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
    sa_p = f"language_model.model.layers.{layer_idx}.self_attn"

    W_sh_g = spine_weights[f"{moe_p}.shared_experts.gate_proj.weight"].detach().cpu().float()
    W_sh_u = spine_weights[f"{moe_p}.shared_experts.up_proj.weight"].detach().cpu().float()
    W_sh_d = spine_weights[f"{moe_p}.shared_experts.down_proj.weight"].detach().cpu().float()
    W_routed_up = spine_weights[f"{moe_p}.routed_expert_up_proj.weight"].detach().cpu().float()  # [H, D_lat]

    sw = atlas_layer["shared_switches"]
    n_sh = int(W_sh_g.shape[0])
    k_sw = max(8, n_sh // 4)
    idx_c = np.argsort(-np.asarray(sw["act2_assoc_exit_cloud_score"], dtype=np.float64), kind="mergesort")[:k_sw]
    idx_sp = np.argsort(-np.asarray(sw["strong_path_score"], dtype=np.float64), kind="mergesort")[:k_sw]
    idx_fp = np.argsort(-np.asarray(sw["flex_open_path_score"], dtype=np.float64), kind="mergesort")[:k_sw]
    idx_a1 = np.argsort(-np.asarray(sw["act1_entity_cloud_score"], dtype=np.float64), kind="mergesort")[: max(8, n_sh // 8)]

    Fc = W_sh_d[:, torch.tensor(idx_c, dtype=torch.long)].T  # [k_sw, H]
    p_idx = np.unique(np.concatenate([idx_sp, idx_fp]))
    Fp = W_sh_d[:, torch.tensor(p_idx, dtype=torch.long)].T  # [<=2*k_sw, H]

    # Also contrast Cloud-Leaf vs Trunk-Reasoning router/latent doors mapped through routed_expert_up_proj
    if "experts" in atlas_layer and atlas_layer["experts"]:
        ex = atlas_layer["experts"]
        E = len(ex["deadend_cloud_leaf_score"])
        k_e = max(2, E // 4)
        e_cloud = torch.tensor(np.argsort(-np.asarray(ex["deadend_cloud_leaf_score"], dtype=np.float64), kind="mergesort")[:k_e], dtype=torch.long)
        e_trunk = torch.tensor(np.argsort(-np.asarray(ex["trunk_reasoning_branch_score"], dtype=np.float64), kind="mergesort")[:k_e], dtype=torch.long)
        R_w = spine_weights[f"{moe_p}.gate.weight"].detach().cpu().float()
        Fc = torch.cat([Fc, R_w.index_select(0, e_cloud)], dim=0)
        Fp = torch.cat([Fp, R_w.index_select(0, e_trunk)], dim=0)

    W_gate_prot = W_sh_g.index_select(0, torch.tensor(p_idx, dtype=torch.long))
    W_up_act1 = W_sh_u.index_select(0, torch.tensor(idx_a1, dtype=torch.long))

    # Protected head write columns (Open-Book, Control-Bus, Placeholder + optional L12 hub columns)
    head_cols: List[torch.Tensor] = []
    hm = atlas_layer["heads"]
    nH = int(atlas_layer.get("num_heads", len(hm["open_copy_score"])))
    W_o = spine_weights[f"{sa_p}.o_proj.weight"].detach().cpu().float()  # [H, nH * D_hd]
    D_hd = int(W_o.shape[1]) // nH
    prot_h_set = set()
    for key_n in ("open_copy_score", "control_bus_score", "placeholder_score"):
        top_h = np.argsort(-np.asarray(hm[key_n], dtype=np.float64), kind="mergesort")[: max(1, nH // 4)]
        prot_h_set.update(int(x) for x in top_h.tolist())
    for h_i in sorted(prot_h_set):
        head_cols.append(W_o[:, h_i * D_hd : (h_i + 1) * D_hd])
    if extra_protected_head_cols is not None and extra_protected_head_cols.numel() > 0:
        head_cols.append(extra_protected_head_cols.detach().cpu().float())
    # Shield column span of W_routed_up top trunk singular directions implicitly via Fp;
    W_open_heads_out = torch.cat(head_cols, dim=1) if head_cols else None

    return build_shielded_cloud_subspace(
        Fc=Fc,
        Fp=Fp,
        W_gate_protected=W_gate_prot,
        W_open_heads_out=W_open_heads_out,
        W_up_act1_entity=W_up_act1,
        k_sub=k_sub,
        layer_idx=layer_idx,
        k_prot_gate=min(128, max(8, W_sh_g.shape[1] // 4)),
        k_prot_heads=min(128, max(8, W_sh_g.shape[1] // 4)),
        k_prot_act1=min(64, max(4, W_sh_g.shape[1] // 8)),
    )


def apply_shielded_cloud_projection(
    spine_weights: Dict[str, torch.Tensor],
    layer_idx: int,
    Q_cloud_shielded: Optional[torch.Tensor],
    dc_bias: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Left-project `routed_expert_up_proj.weight` (`[7168, 3584]`) onto `I - Q Q^T` in `float64`,
    preserving exact `[7168, 3584]` shape, and optionally attach `routed_expert_up_proj.bias`.
    """
    new_spine = {k: v.detach().cpu().contiguous().clone() for k, v in spine_weights.items()}
    moe_p = f"language_model.model.layers.{layer_idx}.block_sparse_moe"
    up_k = f"{moe_p}.routed_expert_up_proj.weight"
    b_k = f"{moe_p}.routed_expert_up_proj.bias"

    has_q = (Q_cloud_shielded is not None) and (Q_cloud_shielded.numel() > 0) and (Q_cloud_shielded.shape[1] > 0)
    if not has_q and dc_bias is None:
        return new_spine, {"layer_idx": int(layer_idx), "q_rank_cut": 0, "has_routed_up_bias": b_k in new_spine}

    W_up = new_spine[up_k]
    orig_dtype = W_up.dtype
    q_rank = int(Q_cloud_shielded.shape[1]) if has_q else 0
    if has_q:
        Qd = Q_cloud_shielded.detach().cpu().double()
        Wd = W_up.double()
        W_new = Wd - Qd @ (Qd.T @ Wd)
        new_spine[up_k] = W_new.to(dtype=orig_dtype).contiguous().clone()

    if dc_bias is not None or b_k in new_spine:
        d_hidden = int(new_spine[up_k].shape[0])
        b_val = torch.zeros(d_hidden, dtype=torch.float32)
        if b_k in new_spine:
            b_val.add_(new_spine[b_k].detach().cpu().float())
        if dc_bias is not None:
            b_val.add_(dc_bias.detach().cpu().float())
        new_spine[b_k] = b_val.contiguous().clone()

    return new_spine, {
        "layer_idx": int(layer_idx),
        "q_rank_cut": q_rank,
        "routed_up_shape": list(new_spine[up_k].shape),
        "has_routed_up_bias": b_k in new_spine,
    }


# =============================================================================
# 4. Zero-Text Steady-State DC Bias Calibration
# =============================================================================
@torch.no_grad()
def compute_zero_text_natural_trail_means(
    layer_spines: Sequence[Dict[str, torch.Tensor]],
    layer_expert_sources: Sequence[Optional[Dict[str, torch.Tensor]]],
    embed_head_weights: Dict[str, torch.Tensor],
    cfg: KimiK31Config,
    *,
    n_trails: int = 16,
    trail_len: int = 8,
    device: Optional[torch.device] = None,
    trail_tokens: Optional[torch.Tensor] = None,
    use_fla: bool = True,
) -> Dict[str, Any]:
    """Compute exact zero-text steady-state DC means `(mean_head_pre, mean_shared_act, mean_routed_lat_normed)`
    across layers using deterministic vocab-spaced seeds and greedy unroll (zero external text, zero random seeds).
    """
    set_exact_determinism()
    t0 = time.perf_counter()
    dev = device or torch.device("cpu")
    emb_w = embed_head_weights["language_model.model.embed_tokens.weight"].to(dev)
    V = int(emb_w.shape[0])
    n_layers = len(layer_spines)

    def _run_backbone(tok_ids: torch.Tensor, capture: Optional[List[Dict[str, Any]]] = None) -> torch.Tensor:
        x = F.embedding(tok_ids.to(dev), emb_w)
        st = AttnResStream(x, num_layers=max(n_layers, cfg.num_hidden_layers), block_size=cfg.attn_res_block_size)
        for l_idx in range(n_layers):
            sw = {k: v.to(dev) for k, v in layer_spines[l_idx].items()}
            ew = layer_expert_sources[l_idx]
            loader = make_dict_expert_loader(ew, l_idx, dev, x.dtype) if (cfg.is_moe_layer(l_idx) and ew is not None) else None
            cap_l = capture[l_idx] if capture is not None else None
            run_single_layer(st, l_idx, sw, loader, cfg, use_fla=use_fla, dc_capture=cap_l)
        eh_dev = {k: v.to(dev) for k, v in embed_head_weights.items()}
        return finalize_stream_logits(st, eh_dev, cfg, last_token_only=True)

    if trail_tokens is not None:
        seqs = trail_tokens.long()
        source = "provided_zero_text_trails"
    else:
        seed_ids = [int((i + 0.5) * V / float(max(1, n_trails))) % V for i in range(n_trails)]
        cur = torch.tensor([[sid] for sid in seed_ids], dtype=torch.long, device=dev)
        for _ in range(max(0, int(trail_len) - 1)):
            nxt_logits = _run_backbone(cur)[:, -1, :]
            nxt = torch.argmax(nxt_logits.float(), dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        seqs = cur.cpu()
        source = "self_unrolled_vocab_spaced"

    captures: List[Dict[str, Any]] = [{} for _ in range(n_layers)]
    bs = 8
    for i in range(0, int(seqs.shape[0]), bs):
        _ = _run_backbone(seqs[i : i + bs], capture=captures)

    by_layer: Dict[int, Dict[str, Any]] = {}
    for l_idx in range(n_layers):
        c = captures[l_idx]
        n_a = max(1, int(c.get("n_attn_tokens", 1)))
        n_m = max(1, int(c.get("n_mlp_tokens", 1)))
        entry: Dict[str, Any] = {
            "layer_idx": l_idx,
            "n_tokens": n_a,
            "mean_head_pre": (c["head_pre_sum"] / float(n_a)).cpu(),
        }
        if "shared_act_sum" in c:
            entry["mean_shared_act"] = (c["shared_act_sum"] / float(n_m)).cpu()
        if "routed_lat_normed_sum" in c:
            entry["mean_routed_lat_normed"] = (c["routed_lat_normed_sum"] / float(n_m)).cpu()
        if "dense_act_sum" in c:
            entry["mean_dense_act"] = (c["dense_act_sum"] / float(n_m)).cpu()
        by_layer[l_idx] = entry

    return {
        "source": source,
        "n_tokens": int(seqs.numel()),
        "trail_tokens": seqs,
        "by_layer": by_layer,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


@torch.no_grad()
def compute_layer_dc_means_from_inputs(
    layer_idx: int,
    spine_weights: Dict[str, torch.Tensor],
    expert_loader: Optional[Callable[[int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    h_attn_in: torch.Tensor,
    h_mlp_in: Optional[torch.Tensor],
    cfg: Optional[KimiK31Config] = None,
    *,
    use_fla: bool = True,
) -> Dict[str, Any]:
    """Single-layer parallel DC mean calibration for Stage 2 workers."""
    cfg = cfg or KimiK31Config()
    return compute_layer_dc_pre_means(
        h_attn_in=h_attn_in,
        h_mlp_in=h_mlp_in,
        layer_idx=layer_idx,
        spine_weights=spine_weights,
        expert_loader=expert_loader,
        cfg=cfg,
        use_fla=use_fla,
    )


@torch.no_grad()
def compute_dc_biases_for_cut(
    spine_weights: Dict[str, torch.Tensor],
    layer_idx: int,
    plan: LayerCarvePlan,
    layer_dc_means: Dict[str, Any],
    Q_cloud_shielded: Optional[torch.Tensor] = None,
) -> Dict[str, Optional[torch.Tensor]]:
    """Compute exact `float64` -> `float32` DC mean compensation biases for all physical cuts in one layer."""
    p = f"language_model.model.layers.{layer_idx}"
    sa = f"{p}.self_attn"
    moe = f"{p}.block_sparse_moe"

    o_proj_dc_bias: Optional[torch.Tensor] = None
    if plan.cut_kda_heads and "mean_head_pre" in layer_dc_means:
        mp = layer_dc_means["mean_head_pre"].detach().cpu().double()  # [H, D]
        D = int(mp.shape[1])
        W_o = spine_weights[f"{sa}.o_proj.weight"].detach().cpu().double()  # [hidden, H*D]
        b_h = torch.zeros(W_o.shape[0], dtype=torch.float64)
        for h in plan.cut_kda_heads:
            b_h.add_(W_o[:, h * D : (h + 1) * D] @ mp[h])
        o_proj_dc_bias = b_h.float()

    shared_down_dc_bias: Optional[torch.Tensor] = None
    if plan.cut_shared_switches and "mean_shared_act" in layer_dc_means:
        ms = layer_dc_means["mean_shared_act"].detach().cpu().double()
        idxs = torch.tensor(plan.cut_shared_switches, dtype=torch.long)
        W_sd = spine_weights[f"{moe}.shared_experts.down_proj.weight"].detach().cpu().double()
        shared_down_dc_bias = (W_sd.index_select(1, idxs) @ ms.index_select(0, idxs)).float()

    routed_up_dc_bias: Optional[torch.Tensor] = None
    if Q_cloud_shielded is not None and Q_cloud_shielded.numel() > 0 and Q_cloud_shielded.shape[1] > 0:
        if "mean_routed_lat_normed" in layer_dc_means:
            mr = layer_dc_means["mean_routed_lat_normed"].detach().cpu().double()
            W_ru = spine_weights[f"{moe}.routed_expert_up_proj.weight"].detach().cpu().double()
            Qd = Q_cloud_shielded.detach().cpu().double()
            routed_up_dc_bias = (Qd @ (Qd.T @ (W_ru @ mr))).float()

    return {
        "o_proj_dc_bias": o_proj_dc_bias,
        "shared_down_dc_bias": shared_down_dc_bias,
        "routed_up_dc_bias": routed_up_dc_bias,
    }


# =============================================================================
# 5. Unified Physical Carve & Atomic Disk Export
# =============================================================================
def physically_carve_layer_and_export(
    layer_idx: int,
    spine_weights: Dict[str, torch.Tensor],
    expert_source: Any,
    plan: LayerCarvePlan,
    out_dir: Union[str, Path],
    *,
    Q_cloud_shielded: Optional[torch.Tensor] = None,
    layer_dc_means: Optional[Dict[str, Any]] = None,
    cfg: Optional[KimiK31Config] = None,
    file_ext: str = ".safetensors",
) -> Dict[str, Any]:
    """Execute all Pure-Cut physical slices & DC biases on Layer `layer_idx` and export atomically."""
    set_exact_determinism()
    cfg = cfg or KimiK31Config()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ext = file_ext if file_ext.startswith(".") else f".{file_ext}"

    biases = (
        compute_dc_biases_for_cut(spine_weights, layer_idx, plan, layer_dc_means, Q_cloud_shielded=Q_cloud_shielded)
        if layer_dc_means is not None
        else {"o_proj_dc_bias": None, "shared_down_dc_bias": None, "routed_up_dc_bias": None}
    )

    cur_spine = {k: v.detach().cpu().contiguous().clone() for k, v in spine_weights.items()}
    head_meta: Dict[str, Any] = {"layer_idx": int(layer_idx), "heads_cut": 0, "is_dsa": plan.is_dsa}
    if plan.cut_kda_heads or biases["o_proj_dc_bias"] is not None:
        cur_spine, head_meta = physically_cut_kda_heads(
            cur_spine, layer_idx, plan.cut_kda_heads, dc_bias=biases["o_proj_dc_bias"], cfg=cfg
        )

    exp_meta: Dict[str, Any] = {"layer_idx": int(layer_idx), "num_experts_kept": 0, "num_experts_orig": 0}
    sh_meta: Dict[str, Any] = {"layer_idx": int(layer_idx), "switches_cut": 0}
    q_meta: Dict[str, Any] = {"layer_idx": int(layer_idx), "q_rank_cut": 0}
    expert_tensors: Dict[str, torch.Tensor] = {}

    if plan.is_moe:
        cur_spine, expert_tensors, exp_meta = physically_cut_cloud_branches(
            cur_spine, expert_source, layer_idx, plan.keep_eids, plan.cut_eids, cfg=cfg
        )
        if plan.cut_shared_switches or biases["shared_down_dc_bias"] is not None:
            cur_spine, sh_meta = physically_cut_shared_switches(
                cur_spine, layer_idx, plan.cut_shared_switches, dc_bias=biases["shared_down_dc_bias"]
            )
        if Q_cloud_shielded is not None and Q_cloud_shielded.numel() > 0 and Q_cloud_shielded.shape[1] > 0:
            cur_spine, q_meta = apply_shielded_cloud_projection(
                cur_spine, layer_idx, Q_cloud_shielded, dc_bias=biases["routed_up_dc_bias"]
            )

    spine_file = out_path / f"layer_{layer_idx:03d}_spine{ext}"
    save_tensors_atomic(cur_spine, spine_file)

    experts_file = None
    if plan.is_moe and expert_tensors:
        experts_file = out_path / f"layer_{layer_idx:03d}_experts{ext}"
        save_tensors_atomic(expert_tensors, experts_file)

    dims = inspect_layer_dims(cur_spine, layer_idx, cfg)
    manifest = {
        "layer_idx": int(layer_idx),
        "plan": asdict(plan),
        "dims": dims,
        "head_carve": head_meta,
        "expert_carve": exp_meta,
        "shared_carve": sh_meta,
        "q_subspace_carve": q_meta,
        "spine_file": spine_file.name,
        "experts_file": experts_file.name if experts_file is not None else None,
        "dc_calibrated": layer_dc_means is not None,
    }
    _atomic_json_save(manifest, out_path / f"layer_{layer_idx:03d}_carve_meta.json")
    return manifest


# =============================================================================
# 6. Local Smoke Suite (`--smoke`): 6 Mandatory Invariants, Zero safetensors/transformers
# =============================================================================
def run_smoke() -> Dict[str, Any]:
    set_exact_determinism()
    t0 = time.perf_counter()

    from kimi_layer_engine import _make_synthetic_layer_weights
    from pure_weight_branch_mesh import compute_layer_branch_mesh

    # 4-layer mini Kimi (L0 Dense KDA, L1 MoE KDA, L2 MoE KDA Control-Bus Hub, L3 MoE DSA)
    cfg = KimiK31Config(
        vocab_size=96,
        hidden_size=64,
        num_hidden_layers=4,
        first_k_dense_replace=1,
        intermediate_size=128,
        num_attention_heads=6,
        head_dim=16,  # A_log shape [16] > 6!
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_experts=12,
        num_experts_per_token=4,
        num_shared_experts=2,
        moe_intermediate_size=32,
        routed_expert_hidden_size=32,
        attn_res_block_size=2,
        dsa_layers_0idx=frozenset({3}),
    )
    gen = torch.Generator().manual_seed(77)
    layer_spines: List[Dict[str, torch.Tensor]] = []
    layer_experts: List[Optional[Dict[str, torch.Tensor]]] = []
    for l_idx in range(4):
        sw, ew = _make_synthetic_layer_weights(cfg, l_idx, gen, dtype=torch.float32)
        layer_spines.append(sw)
        layer_experts.append(ew if cfg.is_moe_layer(l_idx) else None)

    embed_w = {
        "language_model.model.embed_tokens.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.1,
        "language_model.model.output_attn_res_norm.weight": torch.ones(cfg.hidden_size),
        "language_model.model.output_attn_res_proj.weight": torch.randn(1, cfg.hidden_size, generator=gen) * 0.05,
        "language_model.model.norm.weight": torch.ones(cfg.hidden_size),
        "language_model.lm_head.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.1,
    }
    toks = torch.tensor([[1, 7, 19, 31, 45, 3], [2, 11, 23, 37, 51, 8]], dtype=torch.long)

    def _run_mini_backbone(spines, experts):
        x = F.embedding(toks, embed_w["language_model.model.embed_tokens.weight"])
        st = AttnResStream(x, num_layers=cfg.num_hidden_layers, block_size=cfg.attn_res_block_size)
        for l_idx in range(4):
            ldr = make_dict_expert_loader(experts[l_idx], l_idx, x.device, x.dtype) if cfg.is_moe_layer(l_idx) else None
            run_single_layer(st, l_idx, spines[l_idx], ldr, cfg, use_fla=False)
        return finalize_stream_logits(st, embed_w, cfg)

    logits_orig = _run_mini_backbone(layer_spines, layer_experts)

    # 1. Shielding contract check across L0, L1, L2 (L12 Hub), L3 (DSA) + synthetic L70 (>= 62)
    def _mock_atlas(l_idx: int, *, is_hub: bool = False) -> Dict[str, Any]:
        is_dsa = cfg.is_dsa_layer(l_idx)
        is_moe = cfg.is_moe_layer(l_idx)
        nH = cfg.num_attention_heads
        n_sh = cfg.num_shared_experts * cfg.moe_intermediate_size if is_moe else cfg.intermediate_size
        return {
            "layer_idx": l_idx,
            "is_dsa": is_dsa,
            "is_moe": is_moe,
            "is_control_bus_hub": is_hub,
            "num_heads": nH,
            "num_experts": cfg.num_experts if is_moe else 0,
            "num_shared_switches": n_sh,
            "heads": {
                "cloud_memory_score": np.array([1.8, 1.5, -0.5, -0.8, 0.2, 1.2], dtype=np.float32),
                "open_copy_score": np.array([-0.5, -0.4, 1.5, -0.2, 0.9, -0.3], dtype=np.float32),
                "placeholder_score": np.array([-0.6, -0.5, -0.2, 1.6, -0.1, -0.4], dtype=np.float32),
                "control_bus_score": np.array([-0.4, -0.3, -0.1, -0.2, 1.4, -0.2], dtype=np.float32),
                "enc_vs_open_score": np.array([1.2, 1.0, -1.0, -0.3, -0.5, 0.9], dtype=np.float32),
                "enc_vs_reas_score": np.array([1.1, 0.9, -0.8, -0.4, -0.6, 0.8], dtype=np.float32),
                "enc_vs_placeholder_score": np.array([1.0, 0.8, -0.6, -1.2, -0.3, 0.7], dtype=np.float32),
            },
            "shared_switches": {
                "act2_assoc_exit_cloud_score": np.linspace(2.0, -2.0, n_sh, dtype=np.float32),
                "act1_entity_cloud_score": np.linspace(-1.0, 1.0, n_sh, dtype=np.float32),
                "cloud_unified_score": np.linspace(1.5, -1.5, n_sh, dtype=np.float32),
                "strong_path_score": np.linspace(-1.5, 1.5, n_sh, dtype=np.float32),
                "flex_open_path_score": np.linspace(-1.2, 1.2, n_sh, dtype=np.float32),
                "is_dual_route_strength": np.linspace(0.0, 1.0, n_sh, dtype=np.float32),
            },
            "experts": {
                "deadend_cloud_leaf_score": np.linspace(2.0, -2.0, cfg.num_experts, dtype=np.float32),
                "trunk_reasoning_branch_score": np.linspace(-2.0, 2.0, cfg.num_experts, dtype=np.float32),
                "act1_input_pin_score": np.linspace(-1.0, 1.0, cfg.num_experts, dtype=np.float32),
            } if is_moe else {},
        }

    pol_cut = {"expert_cut_frac": 0.25, "kda_head_cut_frac": 0.34, "shared_cut_frac": 0.25}
    p0 = select_pure_cut_plan(_mock_atlas(0), pol_cut)
    p1 = select_pure_cut_plan(_mock_atlas(1), pol_cut)
    p2_hub = select_pure_cut_plan(_mock_atlas(2, is_hub=True), pol_cut)
    p3_dsa = select_pure_cut_plan(_mock_atlas(3), pol_cut)
    p70 = select_pure_cut_plan(_mock_atlas(70), pol_cut)

    assert p0.cut_kda_heads == [] and p0.cut_eids == [] and p0.cut_shared_switches == []
    assert p1.cut_kda_heads == [] and p1.cut_shared_switches == [] and len(p1.cut_eids) == 3
    assert p2_hub.cut_kda_heads == [] and p2_hub.is_control_bus_hub
    assert p3_dsa.cut_kda_heads == [] and p3_dsa.is_dsa
    assert len(p70.cut_kda_heads) == 2 and all(h in (0, 1, 5) for h in p70.cut_kda_heads)
    assert len(p70.cut_shared_switches) > 0 and len(p70.cut_eids) == 3

    # 2. 0%-cut 0.0 identity + 3. Bit-exact MXFP4 copy (0.0 diff)
    pol_zero = {"expert_cut_frac": 0.0, "kda_head_cut_frac": 0.0, "shared_cut_frac": 0.0}
    with tempfile.TemporaryDirectory() as tmpdir:
        sp_zero: List[Dict[str, torch.Tensor]] = []
        ex_zero: List[Optional[Dict[str, torch.Tensor]]] = []
        for l_idx in range(4):
            pl0 = select_pure_cut_plan(_mock_atlas(l_idx, is_hub=(l_idx == 2)), pol_zero)
            man0 = physically_carve_layer_and_export(
                l_idx, layer_spines[l_idx], layer_experts[l_idx], pl0, tmpdir, cfg=cfg, file_ext=".pt"
            )
            assert man0["expert_carve"].get("num_experts_cut", 0) == 0
            assert man0["head_carve"].get("heads_cut", 0) == 0
            sp_zero.append(load_tensors_file(Path(tmpdir) / man0["spine_file"]))
            if man0["experts_file"]:
                ex_loaded = load_tensors_file(Path(tmpdir) / man0["experts_file"])
                ex_zero.append(ex_loaded)
                for k_ex, t_ex in layer_experts[l_idx].items():
                    assert torch.equal(ex_loaded[k_ex], t_ex), f"MXFP4 bit-exact check failed on {k_ex}"
            else:
                ex_zero.append(None)
        logits_zero = _run_mini_backbone(sp_zero, ex_zero)
        zero_cut_diff = float((logits_orig - logits_zero).abs().max().item())
        assert zero_cut_diff == 0.0, f"0%-cut identity diff = {zero_cut_diff}"

    # 4. Q_cloud_shielded orthogonality (< 1e-6) using real Branch-Mesh on L1
    atlas_l1 = compute_layer_branch_mesh(
        1, layer_spines[0], layer_spines[1], layer_spines[2], embed_w, layer_experts[1],
        cfg=cfg, device=torch.device("cpu"), expert_batch_size=4, vocab_chunk=32,
    )
    q_res = build_layer_shielded_cloud_subspace(layer_spines[1], atlas_l1, 1, k_sub=8, cfg=cfg)
    assert q_res["k_got"] > 0
    assert q_res["prot_max_overlap"] < 1e-6, f"Q_prot overlap = {q_res['prot_max_overlap']}"
    assert q_res["ctrl_max_overlap"] < 1e-6, f"Q_ctrl overlap = {q_res['ctrl_max_overlap']}"

    # 5 & 6. Physical-vs-hook equivalence (< 1e-5), DC bias cancellation (< 1e-5), bit-exact kept MXFP4, & 0.0 disk reload
    # Create synthetic late KDA+MoE layer 70 with weights matching cfg
    sw70_raw, ew70 = _make_synthetic_layer_weights(cfg, 70, gen, dtype=torch.float32)
    # Rename layer 70 keys cleanly (already has layers.70.*)
    sw70 = sw70_raw
    # Fake an attn_res state equivalent for single-layer comparison by calling run_kda_attention + run_latent_moe
    h_attn_in = torch.randn(2, 6, cfg.hidden_size, generator=gen)
    h_mlp_in = torch.randn(2, 6, cfg.hidden_size, generator=gen)
    # Build deterministic zero-text DC means (also exercise compute_zero_text_natural_trail_means on 4-layer mini!)
    dc_trail = compute_zero_text_natural_trail_means(
        layer_spines, layer_experts, embed_w, cfg, n_trails=4, trail_len=4, use_fla=False
    )
    assert dc_trail["n_tokens"] == 16 and len(dc_trail["by_layer"]) == 4

    loader70 = make_dict_expert_loader(ew70, 70, torch.device("cpu"), torch.float32)
    dc_means_70 = compute_layer_dc_means_from_inputs(70, sw70, loader70, h_attn_in, h_mlp_in, cfg, use_fla=False)

    Q_cloud_70 = q_res["Q_cloud_shielded"]
    biases_70 = compute_dc_biases_for_cut(sw70, 70, p70, dc_means_70, Q_cloud_shielded=Q_cloud_70)

    # Direct DC mean cancellation checks (< 1e-5)
    p70_sa = "language_model.model.layers.70.self_attn"
    p70_moe = "language_model.model.layers.70.block_sparse_moe"
    D = cfg.head_dim
    mp_70 = dc_means_70["mean_head_pre"].double()
    W_o_orig = sw70[f"{p70_sa}.o_proj.weight"].double()
    ref_o_mean = W_o_orig @ mp_70.reshape(-1)
    keep_ch = torch.tensor([h * D + d for h in p70.keep_kda_heads for d in range(D)], dtype=torch.long)
    carved_o_mean = (
        W_o_orig.index_select(1, keep_ch) @ mp_70[p70.keep_kda_heads].reshape(-1)
        + biases_70["o_proj_dc_bias"].double()
    )
    o_dc_err = float((ref_o_mean - carved_o_mean).abs().max().item())
    assert o_dc_err < 1e-5, f"o_proj DC cancellation error = {o_dc_err}"

    ms_70 = dc_means_70["mean_shared_act"].double()
    W_sd_orig = sw70[f"{p70_moe}.shared_experts.down_proj.weight"].double()
    keep_sw_t = torch.tensor(p70.keep_shared_switches, dtype=torch.long)
    sh_dc_err = float(
        ((W_sd_orig @ ms_70) - (W_sd_orig.index_select(1, keep_sw_t) @ ms_70.index_select(0, keep_sw_t) + biases_70["shared_down_dc_bias"].double())).abs().max().item()
    )
    assert sh_dc_err < 1e-5, f"shared_experts.down_proj DC cancellation error = {sh_dc_err}"

    mr_70 = dc_means_70["mean_routed_lat_normed"].double()
    W_ru_orig = sw70[f"{p70_moe}.routed_expert_up_proj.weight"].double()
    Qd = Q_cloud_70.double()
    ru_dc_err = float(
        ((W_ru_orig @ mr_70) - ((W_ru_orig - Qd @ (Qd.T @ W_ru_orig)) @ mr_70 + biases_70["routed_up_dc_bias"].double())).abs().max().item()
    )
    assert ru_dc_err < 1e-5, f"routed_expert_up_proj DC cancellation error = {ru_dc_err}"

    # Export carved L70 to disk & verify reload 0.0 + physical-vs-hook < 1e-5
    with tempfile.TemporaryDirectory() as tmpdir:
        man70 = physically_carve_layer_and_export(
            70, sw70, ew70, p70, tmpdir,
            Q_cloud_shielded=Q_cloud_70, layer_dc_means=dc_means_70, cfg=cfg, file_ext=".pt",
        )
        sw70_disk = load_tensors_file(Path(tmpdir) / man70["spine_file"])
        ew70_disk = load_tensors_file(Path(tmpdir) / man70["experts_file"])

        # Bit-exact MXFP4 check on re-indexed kept experts
        exp_p70 = f"{p70_moe}.experts"
        for new_eid, orig_eid in enumerate(man70["expert_carve"]["kept_expert_ids"]):
            for proj in ("w1", "w2", "w3"):
                for suf in ("weight_packed", "weight_scale"):
                    assert torch.equal(
                        ew70_disk[f"{exp_p70}.{new_eid}.{proj}.{suf}"],
                        ew70[f"{exp_p70}.{orig_eid}.{proj}.{suf}"],
                    ), f"Kept MXFP4 mismatch at new_eid={new_eid} orig_eid={orig_eid}"

        # Compare hooked reference vs physically carved execution
        from kimi_layer_engine import run_kda_attention, run_latent_moe, causal_depthwise_conv1d_silu, kda_recurrent_pytorch, situ_and_mul

        # Physical carved output
        loader70_carved = make_dict_expert_loader(ew70_disk, 70, torch.device("cpu"), torch.float32)
        attn_phys, _ = run_kda_attention(h_attn_in, sw70_disk, "language_model.model.layers.70", cfg, use_fla=False)
        moe_phys, _ = run_latent_moe(h_mlp_in, sw70_disk, loader70_carved, "language_model.model.layers.70", cfg)

        # Hooked reference output (zero cut heads before o_proj + add o_proj DC bias;
        # mask cut experts in router; zero cut shared switches before down_proj + add down DC bias;
        # project routed_out by I - Q Q^T + add routed_up DC bias)
        sw70_hook = {k: v.clone() for k, v in sw70.items()}
        for h in p70.cut_kda_heads:
            sw70_hook[f"{p70_sa}.o_proj.weight"][:, h * D : (h + 1) * D] = 0.0
        sw70_hook[f"{p70_sa}.o_proj.bias"] = biases_70["o_proj_dc_bias"]
        attn_hook, _ = run_kda_attention(h_attn_in, sw70_hook, "language_model.model.layers.70", cfg, use_fla=False)

        for s in p70.cut_shared_switches:
            sw70_hook[f"{p70_moe}.shared_experts.down_proj.weight"][:, s] = 0.0
        sw70_hook[f"{p70_moe}.shared_experts.down_proj.bias"] = biases_70["shared_down_dc_bias"]
        # True runtime activation projection hook for routed_out (without altering routed_expert_up_proj.weight):
        # run_latent_moe with disable_routed=False on untouched W_ru, then project routed_out by (I - Q Q^T) + bias
        allowed = torch.tensor(p70.keep_eids, dtype=torch.long)
        sh_only_hook, _ = run_latent_moe(
            h_mlp_in, sw70_hook, loader70, "language_model.model.layers.70", cfg, disable_routed=True
        )
        full_unproj_hook, _ = run_latent_moe(
            h_mlp_in, sw70_hook, loader70, "language_model.model.layers.70", cfg, allowed_experts=allowed
        )
        routed_unproj = (full_unproj_hook - sh_only_hook).double()
        routed_proj = (routed_unproj - (routed_unproj @ Qd) @ Qd.T).float() + biases_70["routed_up_dc_bias"].view(1, 1, -1)
        moe_hook = sh_only_hook + routed_proj

        phys_vs_hook_attn = float((attn_phys - attn_hook).abs().max().item())
        phys_vs_hook_moe = float((moe_phys - moe_hook).abs().max().item())
        assert phys_vs_hook_attn < 1e-5, f"phys_vs_hook_attn = {phys_vs_hook_attn}"
        assert phys_vs_hook_moe < 1e-5, f"phys_vs_hook_moe = {phys_vs_hook_moe}"

        # Disk reload 0.0 parity & 0.0 determinism across repeated runs
        sw70_disk_2 = load_tensors_file(Path(tmpdir) / man70["spine_file"])
        ew70_disk_2 = load_tensors_file(Path(tmpdir) / man70["experts_file"])
        loader70_2 = make_dict_expert_loader(ew70_disk_2, 70, torch.device("cpu"), torch.float32)
        attn_phys_2, _ = run_kda_attention(h_attn_in, sw70_disk_2, "language_model.model.layers.70", cfg, use_fla=False)
        moe_phys_2, _ = run_latent_moe(h_mlp_in, sw70_disk_2, loader70_2, "language_model.model.layers.70", cfg)
        reload_diff = max(
            float((attn_phys - attn_phys_2).abs().max().item()),
            float((moe_phys - moe_phys_2).abs().max().item()),
        )
        assert reload_diff == 0.0, f"Disk reload parity diff = {reload_diff}"

    for forbidden in ("scipy", "safetensors", "transformers"):
        assert forbidden not in sys.modules, f"Forbidden top-level import detected: {forbidden}"

    report = {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "zero_cut_diff": zero_cut_diff,
        "mxfp4_bit_exact": True,
        "q_prot_max_overlap": q_res["prot_max_overlap"],
        "q_ctrl_max_overlap": q_res["ctrl_max_overlap"],
        "o_proj_dc_err": o_dc_err,
        "shared_down_dc_err": sh_dc_err,
        "routed_up_dc_err": ru_dc_err,
        "phys_vs_hook_attn": phys_vs_hook_attn,
        "phys_vs_hook_moe": phys_vs_hook_moe,
        "reload_diff": reload_diff,
        "shielded_layers_verified": ["L0_dense", "L1_early", "L2_control_bus_hub", "L3_dsa", "L70_late_sliced"],
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-Cut Kimi K3.1 Pro Physical Carver")
    ap.add_argument("--smoke", action="store_true", help="Run local CPU Pure-Cut invariants smoke test")
    args = ap.parse_args()
    if args.smoke:
        run_smoke()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
